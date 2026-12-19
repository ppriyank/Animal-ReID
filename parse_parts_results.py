#!/usr/bin/env python
"""Parse part-attention results (attention vs ground-truth heatmaps) from Parts logs into a
Models x Parts table.

Logs are expected as  <MODEL>-<SEED>.txt  (e.g. Dv3-Parts-NoSmo-1244.txt), searched recursively
in --log_dir (default: ICCV-CSCI-Person-ReID/ucf_output/Parts). If every log has the same seed,
it is dropped from the row label.

Each evaluation block looks like
    Part attention vs ground-truth heatmaps [| part presence classifier] : Animal_Parts ----
    Part   # maps  Pointing  (chance)  Mass  AUC  CC  JS  No attn [| Acc present]
    Eyes   ...
    ...
    All / Part-mean ...
    [Part presence classifier table  (older logs: Accuracy column used as Acc)]
    Validation Results - Epoch: N ...
For every log the "final" block is chosen as:
  1. the test-mode evaluation (block followed by "==> EVAL: ..."), if any    [tag: T]
  2. else the block matching the final "Best Rank-1 X, Best Map Y" line,
     i.e. Part-mean Mass = X and Part-mean Pointing = Y                     [tag: B]
  3. else the last block seen (run still in progress)                        [tag: *]
Part-mean is computed from the per-part rows when a log does not print it.

No SOTA / existing works: per column, green = best and yellow = 2nd best (ties share a colour;
--no_second highlights the best only).
JS is lower-is-better; all other metrics are higher-is-better.

    python parse_parts_results.py
    python parse_parts_results.py --metrics Point Mass AUC CC JS Acc --groups Part-mean All
    python parse_parts_results.py --md --csv --tag
"""
import argparse
import csv
import fnmatch
import os
import re
import sys

PARTS = ["Eyes", "Mouth", "Ear", "Tail", "Legs", "Wings"]
SUMMARY = ["Part-mean", "All"]
# positional columns after "<name> <count>" in the attention table
ATT_COLS = ["Point", "Chance", "Mass", "AUC", "CC", "JS", "NoAttn"]
ALL_METRICS = ["Point", "Mass", "AUC", "CC", "JS", "NoAttn", "Acc"]
LOWER_BETTER = {"JS", "NoAttn"}
DECIMALS = {"CC": 3, "JS": 3}  # everything else is a percentage, 1 decimal
DEFAULT_METRICS = ["Point", "Mass", "CC", "JS"]


def head(m):
    """Metric name with its direction: ↑ = higher is better, ↓ = lower is better."""
    return m + ("↓" if m in LOWER_BETTER else "↑")
DEFAULT_GROUPS = PARTS + ["Part-mean"]

RE_ATT_HDR = re.compile(r"Part attention vs ground-truth heatmaps")
RE_PRES_HDR = re.compile(r"Part\s+# present")
RE_ROW = re.compile(r"^\S*:\s+(" + "|".join(PARTS + SUMMARY) + r")\s+(\d+)\s+(.*)$")
RE_NUM = re.compile(r"-?[\d.]+")
RE_END = re.compile(r"Validation Results")
RE_BEST = re.compile(r"Best Rank-1\s*([\d.]+)%,\s*Best Map\s*([\d.]+)%")
RE_EVAL = re.compile(r"==> EVAL:")
RE_SEED = re.compile(r"^(.*)-(\d{3,})$")


def similarity_key(name):
    norm = re.sub(r"[-_\s]+", "", name.lower())
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.findall(r"\d+|\D+", norm)]


def finish_block(rows):
    """Fill Part-mean (mean over parts) when the log did not print it."""
    parts = [rows[p] for p in PARTS if p in rows]
    if "Part-mean" not in rows and parts:
        rows["Part-mean"] = {m: sum(r[m] for r in parts if m in r) / sum(m in r for r in parts)
                             for m in ALL_METRICS if any(m in r for r in parts)}
    return rows


def parse_log(path):
    blocks, cur, mode = [], None, None   # mode: "att" | "pres" while inside a block
    eval_block, best = None, None
    with open(path, errors="ignore") as f:
        for line in f:
            if RE_ATT_HDR.search(line):
                cur, mode = {}, "att"
                continue
            if cur is not None:
                if RE_PRES_HDR.search(line):
                    mode = "pres"
                    continue
                m = RE_ROW.match(line.strip())
                if m:
                    name, rest = m.group(1), m.group(3)
                    if mode == "att":
                        left, _, right = rest.partition("|")
                        nums = [float(x) for x in RE_NUM.findall(left)]
                        row = dict(zip(ATT_COLS, nums))
                        row.pop("Chance", None)
                        acc = RE_NUM.findall(right)
                        if acc:
                            row["Acc"] = float(acc[0])
                        cur[name] = row
                    else:  # presence table: <# absent> Accuracy Recall+ ...
                        nums = [float(x) for x in RE_NUM.findall(rest)]
                        if len(nums) >= 2 and name in cur:
                            cur[name]["Acc"] = nums[1]
                    continue
                if RE_END.search(line):
                    blocks.append(finish_block(cur))
                    cur, mode = None, None
                    continue
            if RE_EVAL.search(line) and blocks:
                eval_block = blocks[-1]
            m = RE_BEST.search(line)
            if m:
                best = (float(m.group(1)), float(m.group(2)))

    if eval_block:
        return eval_block, "T"
    if best:
        for b in reversed(blocks):
            pm = b.get("Part-mean", {})
            if (round(pm.get("Mass", -1), 1), round(pm.get("Point", -1), 1)) == best:
                return b, "B"
    if blocks:
        return blocks[-1], "*"
    return None, None


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", nargs="+",
                    default=[os.path.join(here, "ICCV-CSCI-Person-ReID", "ucf_output", "Parts")],
                    help="one or more log folders, searched recursively")
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS, choices=ALL_METRICS,
                    help=f"metrics per group (default: {' '.join(DEFAULT_METRICS)})")
    ap.add_argument("--groups", nargs="+", default=DEFAULT_GROUPS, choices=PARTS + SUMMARY,
                    help=f"column groups (default: {' '.join(DEFAULT_GROUPS)})")
    ap.add_argument("--csv", nargs="?", const="", default=None,
                    help="write CSV (optional path, default: <log_dir>/../parts_table.csv)")
    ap.add_argument("--md", nargs="?", const="", default=None,
                    help="write markdown (optional path, default: <log_dir>/../parts_table.md)")
    ap.add_argument("--tag", action="store_true", help="show B/* source tags after the row name")
    ap.add_argument("--keep_seed", action="store_true", help="keep -<SEED> in row labels")
    ap.add_argument("--col_width", type=int, default=0, help="minimum width of each metric column")
    ap.add_argument("--models", nargs="+", default=None, metavar="NAME",
                    help="only compare these models (row labels as shown; shell-style wildcards "
                         "allowed, e.g. 'Dv3-Parts*'); colours are ranked among the selected rows only")
    ap.add_argument("--no_second", action="store_true",
                    help="only highlight the best value per column (no yellow/orange 2nd best)")
    args = ap.parse_args()
    METRICS, COLS = args.metrics, args.groups
    default_base = os.path.join(os.path.dirname(os.path.abspath(args.log_dir[0])), "parts_table")
    csv_path = (args.csv or default_base + ".csv") if args.csv is not None else None
    md_path = (args.md or default_base + ".md") if args.md is not None else None

    # ---- collect logs ----
    entries, skipped = [], []
    for log_dir in map(os.path.abspath, args.log_dir):
        if not os.path.isdir(log_dir):
            print(f"Warning: {log_dir} not found, skipped", file=sys.stderr)
            continue
        for root, dirs, files in os.walk(log_dir):
            dirs.sort()
            sub = os.path.relpath(root, log_dir)
            for fname in sorted(files):
                if fname.endswith(".txt"):
                    stem = os.path.splitext(fname)[0]
                    entries.append((stem if sub == "." else os.path.join(sub, stem),
                                    os.path.join(root, fname)))
    seeds = {(RE_SEED.match(n) or [None, None, None])[2] for n, _ in entries}
    strip_seed = not args.keep_seed and len(seeds) == 1 and None not in seeds

    table, tags, models = {}, {}, []
    for name, path in entries:
        res, tag = parse_log(path)
        if res is None:
            skipped.append(name)
            continue
        if strip_seed:
            name = RE_SEED.match(name).group(1)
        if name in tags:
            print(f"Warning: duplicate result for {name}, keeping {path}", file=sys.stderr)
        else:
            models.append(name)
        tags[name] = tag
        for g, row in res.items():
            table[(name, g)] = row
    if args.models:
        all_models = sorted(models, key=similarity_key)
        unmatched = [p for p in args.models if not any(fnmatch.fnmatchcase(m, p) for m in models)]
        if unmatched:
            print("Warning: --models matched nothing for: " + ", ".join(unmatched), file=sys.stderr)
        models = [m for m in models if any(fnmatch.fnmatchcase(m, p) for p in args.models)]
        keep = set(models)
        table = {k: v for k, v in table.items() if k[0] in keep}
        tags = {k: v for k, v in tags.items() if k in keep}
        if not models:
            sys.exit("No models left after --models filter. Available: " + ", ".join(all_models))
    models.sort(key=similarity_key)

    def val(model, g, m):
        return table.get((model, g), {}).get(m)

    def fmt(m, v, lead_zero=False):
        """Table text of a value; CC/JS drop the leading zero (0.898 -> .898) so every column
        is at most 4 characters wide and --col_width pads them all alike."""
        s = f"{v:.{DECIMALS.get(m, 1)}f}"
        return s if lead_zero or not s.startswith("0.") else s[1:]

    # ---- rank each (group, metric) column on the displayed value: 1 = best, 2 = 2nd ----
    rank = {}
    for g in COLS:
        for m in METRICS:
            vals = sorted({fmt(m, val(mo, g, m)) for mo in models if val(mo, g, m) is not None},
                          key=float, reverse=m not in LOWER_BETTER)
            for r, v in enumerate(vals[:1 if args.no_second else 2], 1):
                rank[(g, m, v)] = r

    def label(model):
        t = tags[model]
        return f"{model} ({t})" if args.tag and t != "T" else model

    # ---- CSV ----
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Model", "Source"] + [f"{g}/{m}" for g in COLS for m in METRICS])
            for model in models:
                w.writerow([model, tags[model]] + [
                    "" if val(model, g, m) is None else fmt(m, val(model, g, m), lead_zero=True)
                    for g in COLS for m in METRICS])

    # ---- terminal ----
    def to_terminal(color):
        ansi = {1: "\033[1;32m", 2: "\033[1;33m"}
        mw = [max([len(head(m)), args.col_width] + [len(fmt(m, r[m])) for r in table.values() if m in r])
              for m in METRICS]
        mod_w = max([len("Model")] + [len(label(m)) for m in models])
        sep = "│"
        grp_w = max([sum(mw) + len(sep) * (len(METRICS) - 1)] + [len(g) for g in COLS])

        def line(first, groups):
            return f"{first} ┃" + "┃".join(groups)

        def cell(model, g, i, m):
            v = val(model, g, m)
            if v is None:
                return "-".rjust(mw[i])
            txt = fmt(m, v)
            r = rank.get((g, m, txt))
            out = txt.rjust(mw[i])
            return out.replace(txt, f"{ansi[r]}{txt}\033[0m", 1) if color and r else out

        rule = lambda ch, cross: ch * (mod_w + 1) + cross + cross.join([ch * grp_w] * len(COLS))
        out = [
            line("Model".ljust(mod_w), [g.center(grp_w) for g in COLS]),
            line(" " * mod_w, [sep.join(head(m).rjust(w) for m, w in zip(METRICS, mw)).ljust(grp_w)
                               for _ in COLS]),
            rule("━", "╋"),
        ]
        for model in models:
            out.append(line(label(model).ljust(mod_w),
                            [(sep.join(cell(model, g, i, m) for i, m in enumerate(METRICS))
                              + " " * (grp_w - sum(mw) - len(sep) * (len(METRICS) - 1)))
                             for g in COLS]))
        out.append(rule("━", "┻"))
        legend = (("green = best per column" if args.no_second else "green = best, yellow = 2nd best per column")
                  if color else "ranked per column") + \
                 " (↑ = higher is better, ↓ = lower is better)"
        notes = ["", "(B) = best val epoch, no test run yet; (*) = run still in progress"] \
            if args.tag else []
        return "\n".join([legend, "", *out, *notes])

    # ---- markdown (VSCode preview, KaTeX colours) ----
    def to_md():
        colors = {1: "green", 2: "orange"}
        header = ["Model"]
        for g in COLS:
            header += ["┃"] + [f"{g} {head(m)}" if i == 0 else head(m) for i, m in enumerate(METRICS)]
        lines = ["| " + " | ".join(header) + " |",
                 "|:--|" + "|".join(":-:" for _ in range(len(header) - 1)) + "|"]
        for model in models:
            row = [label(model)]
            for g in COLS:
                row.append("┃")
                for m in METRICS:
                    v = val(model, g, m)
                    if v is None:
                        row.append("-")
                        continue
                    txt = fmt(m, v)
                    r = rank.get((g, m, txt))
                    row.append(f"$\\color{{{colors[r]}}}{{\\textbf{{{txt}}}}}$" if r else txt)
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join([("Green = best per column" if args.no_second else "Green = best, orange = 2nd best per column")
                          + " (↑ = higher is better, ↓ = lower is better).", "", *lines])

    print(to_terminal(sys.stdout.isatty()))
    if md_path:
        with open(md_path, "w") as f:
            f.write(to_md() + "\n")
        print(f"\nMarkdown written to {md_path}")
    if csv_path:
        print(f"CSV written to {csv_path}")
    if skipped:
        print("Skipped (no results): " + ", ".join(skipped), file=sys.stderr)


if __name__ == "__main__":
    main()


# cd ~/Animal-ReID/
# python parse_parts_results.py --tag --col_width=5 --metrics Mass CC JS --no_second
# python parse_parts_results.py --col_width=5 --no_second --metrics Mass CC JS --models Dv3-Parts-No-CE_Smo Dv3-Parts-No-CE_Smo_Div Dv3-Parts-No_PtScore_Smooth_CE_Sampled Dv3-Parts-NoSmo 
# python parse_parts_results.py --col_width=5 --no_second --metrics Mass CC JS --models Dv3-Parts-No-CE_Smo Dv3-Parts-No_PtScore_Smooth_CE_Sampled  

# python parse_parts_results.py --metrics Point Mass AUC CC JS Acc --groups Part-mean All
# python parse_parts_results.py --models Dv3-Parts-NoSmo 'Dv3-Parts-Sig*'   # compare selected models only

