#!/usr/bin/env python
"""Parse final ReID results from log files into a Models x Datasets table.

Log files are expected as  <DATASET>_<MODEL>-<SEED>.txt  (e.g. Amur-Tigers_Dv2_Image-1244.txt).
log_dir is searched recursively. Logs inside a subfolder (e.g. Done/Dinov3-B/...) are reported
under the subfolder name as the row label; if a subfolder holds several different models, the
row label becomes <subfolder>/<model>. Logs directly in log_dir use <MODEL> from the filename.
For every log the "final" number is chosen as:
  1. the last test-mode evaluation ("==> EVAL: ..."), if the log has one   [tag: T]
  2. else the validation block matching the final "Best Rank-1 X, Best Map Y" line [tag: B]
  3. else the last validation block seen (run still in progress)          [tag: *]

Re-run any time new logs appear:
    python parse_results.py                       # reads ../ucf_output/Done
    python parse_results.py --log_dir path/to/Done --csv out.csv
"""
import argparse
import csv
import os
import re
import sys

DATASETS = ["iPanda-50", "Amur-Tigers", "GZCD", "SealID_full", "Shark-Whale"]
# filename prefixes that map onto a canonical dataset name
DATASET_ALIASES = {"SealID": "SealID_full"}
METRICS = ["top1", "top5", "mAP", "mINP"]

RE_TOP = re.compile(r"top1:\s*([\d.]+)%.*?top5:\s*([\d.]+)%")
RE_MAP = re.compile(r"mAP:\s*([\d.]+)%")
RE_MINP = re.compile(r"mINP:\s*([\d.]+)%")
RE_BEST = re.compile(r"Best Rank-1\s*([\d.]+)%,\s*Best Map\s*([\d.]+)%")
RE_EVAL = re.compile(r"==> EVAL: Rank-1")


def split_name(fname):
    stem = os.path.splitext(fname)[0]
    names = {d: d for d in DATASETS}
    names.update(DATASET_ALIASES)
    for prefix in sorted(names, key=len, reverse=True):
        if stem.startswith(prefix + "_"):
            return names[prefix], stem[len(prefix) + 1:]
    return None, None


def parse_log(path):
    blocks, cur = [], None
    eval_block, best = None, None
    with open(path, errors="ignore") as f:
        for line in f:
            m = RE_TOP.search(line)
            if m:
                cur = {"top1": float(m.group(1)), "top5": float(m.group(2))}
                continue
            if cur is not None:
                m = RE_MAP.search(line)
                if m and "mAP" not in cur:
                    cur["mAP"] = float(m.group(1))
                    continue
                m = RE_MINP.search(line)
                if m and "mINP" not in cur:
                    cur["mINP"] = float(m.group(1))
                    blocks.append(cur)
                    cur = None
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
            if b["top1"] == best[0] and b["mAP"] == best[1]:
                return b, "B"
    if blocks:
        return blocks[-1], "*"
    return None, None


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", nargs="?", default=os.path.join(here, "..", "ucf_output", "Done"))
    ap.add_argument("--csv", default=None, help="CSV output path (default: <log_dir>/../results_table.csv)")
    ap.add_argument("--no-tag", action="store_true", help="hide T/B/* source tags")
    args = ap.parse_args()
    csv_path = args.csv or os.path.join(os.path.dirname(os.path.abspath(args.log_dir)), "results_table.csv")

    # ---- collect logs recursively, grouped by subfolder ----
    log_dir = os.path.abspath(args.log_dir)
    entries, skipped = [], []  # (subfolder, model, dataset, path)
    for root, dirs, files in os.walk(log_dir):
        dirs.sort()
        sub = os.path.relpath(root, log_dir)
        sub = "" if sub == "." else sub
        for fname in sorted(files):
            if not fname.endswith(".txt"):
                continue
            rel = os.path.join(sub, fname)
            ds, model = split_name(fname)
            if ds is None:
                skipped.append(rel)
                continue
            entries.append((sub, model, ds, os.path.join(root, fname)))

    sub_models = {}
    for sub, model, _, _ in entries:
        sub_models.setdefault(sub, set()).add(model)

    def label(sub, model):
        if not sub:
            return model
        return sub if len(sub_models[sub]) == 1 else f"{sub}/{model}"

    table, models = {}, []
    for sub, model, ds, path in entries:
        res, tag = parse_log(path)
        if res is None:
            skipped.append(os.path.relpath(path, log_dir))
            continue
        name = label(sub, model)
        if (name, ds) in table:
            print(f"Warning: duplicate result for {name} / {ds}, keeping {os.path.relpath(path, log_dir)}",
                  file=sys.stderr)
        if name not in models:
            models.append(name)
        table[(name, ds)] = (res, tag)

    # ---- CSV (one header row with dataset/metric pairs) ----
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model"] + [f"{d}/{m}" for d in DATASETS for m in METRICS])
        for model in models:
            row = [model]
            for d in DATASETS:
                res = table.get((model, d), (None, None))[0]
                row += [res[m] if res else "" for m in METRICS]
            w.writerow(row)

    # ---- rank each (dataset, metric) column: 1 = highest, 2 = second highest (ties share a rank) ----
    rank = {}
    for d in DATASETS:
        for m in METRICS:
            vals = sorted({round(table[(mo, d)][0][m], 1) for mo in models if (mo, d) in table}, reverse=True)
            for r, v in enumerate(vals[:2], 1):
                rank[(d, m, v)] = r

    def to_terminal(color):
        """Box-drawn table for the terminal: dataset names centred over their metric columns,
        '┃' between datasets, '│' between metrics, ANSI green/yellow for best/2nd best."""
        ansi = {1: "\033[1;32m", 2: "\033[1;33m"}
        has_tag = not args.no_tag and any(t != "T" for _, t in table.values())
        tag_w = 2 if has_tag else 0              # room for " B" / " *"
        # metric column widths: just wide enough for the name and the widest value
        mw = [max([len(m)] + [len(f"{res[m]:.1f}") for res, _ in table.values()]) for m in METRICS]
        mw[-1] += tag_w
        mod_w = max(len("Model"), *(len(m) for m in models))
        grp_w = sum(mw) + 3 * (len(METRICS) - 1)  # width of one dataset group
        grp_w = max(grp_w, *(len(d) for d in DATASETS))

        def group(cells):
            return " │ ".join(cells)

        def line(first, groups):
            return f" {first} ┃ " + " ┃ ".join(groups) + " "

        def cell(model, d, i, m):
            res, tag = table.get((model, d), (None, None))
            last = i == len(METRICS) - 1
            tw = tag_w if last else 0                # value right-aligned, tag left-aligned after it
            if res is None:
                return "-".rjust(mw[i] - tw - 2).ljust(mw[i])
            txt = f"{res[m]:.1f}"
            t = f" {tag}" if last and tag != "T" and not args.no_tag else ""
            plain = txt.rjust(mw[i] - tw) + t.ljust(tw)
            r = rank.get((d, m, round(res[m], 1)))
            if color and r:
                plain = plain.replace(txt, f"{ansi[r]}{txt}\033[0m", 1)
            return plain

        rule = lambda ch, cross: ch * (mod_w + 2) + cross + cross.join([ch * (grp_w + 2)] * len(DATASETS))
        out = [
            line("Model".ljust(mod_w), [d.center(grp_w) for d in DATASETS]),
            line(" " * mod_w, [group([m.rjust(w - (tag_w if j == len(METRICS) - 1 else 0)).ljust(w)
                                      for j, (m, w) in enumerate(zip(METRICS, mw))]).ljust(grp_w)
                               for _ in DATASETS]),
            rule("━", "╋"),
        ]
        for model in models:
            out.append(line(model.ljust(mod_w),
                            [group([cell(model, d, i, m) for i, m in enumerate(METRICS)]).ljust(grp_w)
                             for d in DATASETS]))
        legend = "green = best, yellow = 2nd best per column" if color else "ranked per column"
        return "\n".join([legend, "", *out, "",
                          "B = best val epoch, no test run yet; * = run still in progress; "
                          "no tag = test-mode EVAL"])


    def to_preview_md():
        """Pure-markdown table for VSCode preview: one header row (dataset name on its first
        metric column), a '┃' column between datasets, colours via KaTeX \\color."""
        colors = {1: "green", 2: "orange"}
        SEP = "┃"
        header = ["Model"]
        for d in DATASETS:
            header += [SEP] + [f"{d} {m}" if i == 0 else m for i, m in enumerate(METRICS)]
        lines = ["| " + " | ".join(header) + " |",
                 "|:--|" + "|".join(":-:" for _ in range(len(header) - 1)) + "|"]
        for model in models:
            row = [model]
            for d in DATASETS:
                res, tag = table.get((model, d), (None, None))
                row.append(SEP)
                for i, m in enumerate(METRICS):
                    if res is None:
                        row.append("-")
                        continue
                    txt = f"{res[m]:.1f}"
                    r = rank.get((d, m, round(res[m], 1)))
                    if r:
                        txt = f"$\\color{{{colors[r]}}}{{\\textbf{{{txt}}}}}$"
                    if i == len(METRICS) - 1 and tag != "T" and not args.no_tag:
                        txt += f" ({tag})"
                    row.append(txt)
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join([
            "Green = best, orange = 2nd best per column.", "",
            *lines, "",
            "(B) = best val epoch, no test run yet; (*) = run still in progress; no tag = test-mode EVAL",
        ])

    md = to_preview_md()
    print(to_terminal(sys.stdout.isatty()))
    md_path = os.path.splitext(csv_path)[0] + ".md"
    with open(md_path, "w") as f:
        f.write(md + "\n")
    print(f"\nMarkdown written to {md_path}")
    print(f"CSV written to {csv_path}")
    if skipped:
        print("Skipped (unknown dataset or no results): " + ", ".join(skipped), file=sys.stderr)


if __name__ == "__main__":
    main()



# cd ~/Animal-ReID/ICCV-CSCI-Person-ReID/
# python Script/parse_results.py --log_dir=ucf_output/Done/