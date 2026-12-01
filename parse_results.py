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

Test-mode logs written as  <DATASET>_<MODEL>-EVAL.txt  (e.g. TransReID's run.sh) are reported
under <MODEL> with tag T and supersede the matching training log <DATASET>_<MODEL>.txt.
Use --eval_only to ignore every log that is not an -EVAL log.

Re-run any time new logs appear:
    python parse_results.py                       # reads ../ucf_output/Done
    python parse_results.py --log_dir path/to/Done --csv out.csv --md   # also dump CSV / markdown
    python parse_results.py --log_dir ../../TransReID/ucf_output --eval_only   # TransReID test runs
    python parse_results.py --log_dir ucf_output/Done other/Done  # several dirs, one table

Existing works (baselines such as TransReID) are read from --existing_dir (default: ../TransReID/ucf_output,
-EVAL logs only). They are listed under SOTA, above the separator, and are not ranked.
"""
import argparse
import csv
import os
import re
import sys

DATASETS = ["iPanda-50", "Amur-Tigers", "GZCD", "SealID_full", "Shark-Whale", "Pigeons", "Dog"]
# filename prefixes that map onto a canonical dataset name
DATASET_ALIASES = {"SealID": "SealID_full"}
METRICS = ["top1", "top5", "mAP", "mINP"]
METRICS = ["top1", "mAP", "mINP"]

RE_TOP = re.compile(r"top1:\s*([\d.]+)%.*?top5:\s*([\d.]+)%")
RE_MAP = re.compile(r"mAP:\s*([\d.]+)%")
RE_MINP = re.compile(r"mINP:\s*([\d.]+)%")
RE_BEST = re.compile(r"Best Rank-1\s*([\d.]+)%,\s*Best Map\s*([\d.]+)%")
RE_EVAL = re.compile(r"==> EVAL: Rank-1")
EVAL_SUFFIX = "-EVAL"  # <DATASET>_<MODEL>-EVAL.txt = test-mode run of <MODEL>

# Published SOTA per dataset, values in SOTA_METRICS order. Shown as the first row, not ranked.
SOTA_METRICS = ["mAP", "top1", "mINP"]
SOTA = {
    "iPanda-50": [44.5, 93.1, 12.5],
    "Elephant": [30.4, 58.0, 9.3],
    "SealID_full": [51.5, 87.4, 14.4],
    "GZCD": [16.8, 27.4, 7.7],
    "Shark-Whale": [24.3, 68.4, 5.6],
    "Amur-Tigers": [66.3, 98.5, 33.4],
    "Pigeons": [73.8, 99.1, 19.8],
    "Giraffe": [49.1, 47.8, 40.2],
}
SOTA_ROW = "SOTA"
AVG = "Avg"        # extra column group: mean of each metric over the datasets a model has
PARTIAL = "†"      # marks an Avg computed over fewer than all datasets (not ranked)

def split_name(fname):
    stem = os.path.splitext(fname)[0]
    names = {d: d for d in DATASETS}
    names.update(DATASET_ALIASES)
    for prefix in sorted(names, key=len, reverse=True):
        if stem.startswith(prefix + "_"):
            return names[prefix], stem[len(prefix) + 1:]
    return None, None


def parse_log(path, test_mode=False):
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
    if test_mode:  # an -EVAL log only evaluates once, on the test set
        return (blocks[-1], "T") if blocks else (None, None)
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
    ap.add_argument("--log_dir", nargs="+", default=[os.path.join(here, "..", "ucf_output", "Done")],
                    help="one or more log folders, searched recursively")
    ap.add_argument("--eval_only", action="store_true",
                    help=f"only use test-mode logs named <DATASET>_<MODEL>{EVAL_SUFFIX}.txt")
    ap.add_argument("--existing_dir", nargs="*",
                    default=[os.path.join(here, "..", "..", "TransReID", "ucf_output")],
                    help=f"log folders of existing works, shown under SOTA and not ranked; only "
                         f"{EVAL_SUFFIX} logs are used (default: ../TransReID/ucf_output; "
                         f"pass the flag with no folder to disable)")
    ap.add_argument("--csv", nargs="?", const="", default=None,
                    help="write CSV (optional path, default: <log_dir>/../results_table.csv)")
    ap.add_argument("--md", nargs="?", const="", default=None,
                    help="write markdown (optional path, default: <log_dir>/../results_table.md)")
    ap.add_argument("--no_sota", action="store_true", help="hide the SOTA reference row")
    ap.add_argument("--tag", action="store_true", help="show B/* source tags next to mINP")
    ap.add_argument("--col_width", type=int, default=0,
                    help="minimum width of each metric column in the terminal table "
                         "(default 0 = as narrow as the contents allow)")
    args = ap.parse_args()
    args.no_tag = not args.tag
    default_base = os.path.join(os.path.dirname(os.path.abspath(args.log_dir[0])), "results_table")
    csv_path = (args.csv or default_base + ".csv") if args.csv is not None else None
    md_path = (args.md or default_base + ".md") if args.md is not None else None

    # ---- collect logs recursively, grouped by subfolder ----
    skipped = []

    def collect(log_dirs, eval_only):
        """Return [(subfolder, model, dataset, path, is_eval)] for all logs under log_dirs."""
        entries = []
        for log_dir in map(os.path.abspath, log_dirs):
            if not os.path.isdir(log_dir):
                print(f"Warning: {log_dir} not found, skipped", file=sys.stderr)
                continue
            for root, dirs, files in os.walk(log_dir):
                dirs.sort()
                sub = os.path.relpath(root, log_dir)
                sub = "" if sub == "." else sub
                found = []
                for fname in sorted(files):
                    if not fname.endswith(".txt"):
                        continue
                    ds, model = split_name(fname)
                    if ds is None:
                        skipped.append(os.path.join(sub, fname))
                        continue
                    is_eval = model.endswith(EVAL_SUFFIX)
                    if is_eval:
                        model = model[:-len(EVAL_SUFFIX)]
                    found.append((sub, model, ds, os.path.join(root, fname), is_eval))
                evals = {(e[1], e[2]) for e in found if e[4]}
                # an -EVAL log replaces the training log of the same model/dataset
                entries += [e for e in found if e[4] or (not eval_only and (e[1], e[2]) not in evals)]
        return entries

    def add_rows(entries, table, models):
        sub_models = {}
        for sub, model, *_ in entries:
            sub_models.setdefault(sub, set()).add(model)

        def label(sub, model):
            if not sub:
                return model
            return sub if len(sub_models[sub]) == 1 else f"{sub}/{model}"

        for sub, model, ds, path, is_eval in entries:
            res, tag = parse_log(path, test_mode=is_eval)
            if res is None:
                skipped.append(os.path.join(sub, os.path.basename(path)))
                continue
            name = label(sub, model)
            if (name, ds) in table:
                print(f"Warning: duplicate result for {name} / {ds}, keeping {path}",
                      file=sys.stderr)
            if name not in models:
                models.append(name)
            table[(name, ds)] = (res, tag)

    table, models, refs = {}, [], []
    add_rows(collect(args.existing_dir, eval_only=True), table, refs)
    add_rows(collect(args.log_dir, args.eval_only), table, models)
    models = [m for m in models if m not in refs]  # a name used by an existing work stays a reference row
    refs_set = set(refs)

    # ---- SOTA reference row (first row; only metrics that are reported) ----
    sota_ds = [] if args.no_sota else [d for d in DATASETS if d in SOTA]
    if sota_ds:
        refs.insert(0, SOTA_ROW)
        refs_set.add(SOTA_ROW)
        for d in sota_ds:
            table[(SOTA_ROW, d)] = (dict(zip(SOTA_METRICS, SOTA[d])), "T")
    last_ref = refs[-1] if refs and models else None  # separator goes after the reference rows
    models = refs + models

    def val(model, d, m):
        res = table.get((model, d), (None, None))[0]
        return None if res is None else res.get(m)

    # ---- overall average over datasets (Avg column group) ----
    partial = set()  # models whose Avg does not cover every dataset
    for model in models:
        avg = {}
        for m in METRICS:
            vs = [v for v in (val(model, d, m) for d in DATASETS) if v is not None]
            if vs:
                avg[m] = sum(vs) / len(vs)
                if len(vs) < len(DATASETS):
                    partial.add(model)
        if avg:
            table[(model, AVG)] = (avg, "T")
    COLS = DATASETS + [AVG]

    # ---- CSV (one header row with dataset/metric pairs) ----
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Model"] + [f"{d}/{m}" for d in COLS for m in METRICS] + ["Avg datasets"])
            for model in models:
                row = [model]
                for d in COLS:
                    v = [val(model, d, m) for m in METRICS]
                    row += ["" if x is None else (round(x, 2) if d == AVG else x) for x in v]
                row.append(sum(any(val(model, d, m) is not None for m in METRICS) for d in DATASETS))
                w.writerow(row)

    # ---- rank each (dataset, metric) column: 1 = highest, 2 = second highest (ties share a rank) ----
    rank = {}
    for d in COLS:
        for m in METRICS:
            vals = sorted({round(val(mo, d, m), 1) for mo in models
                           if mo not in refs_set and val(mo, d, m) is not None
                           and not (d == AVG and mo in partial)}, reverse=True)
            for r, v in enumerate(vals[:2], 1):
                rank[(d, m, v)] = r

    def to_terminal(color):
        """Box-drawn table for the terminal: dataset names centred over their metric columns,
        '┃' between datasets, '│' between metrics, ANSI green/yellow for best/2nd best."""
        ansi = {1: "\033[1;32m", 2: "\033[1;33m"}
        ansi_minp = {1: "\033[1;31m", 2: "\033[1;34m"}  # mINP: red = best, blue = 2nd
        has_tag = not args.no_tag and any(t != "T" for _, t in table.values())
        tag_w = 2 if has_tag else 0              # room for " B" / " *"
        mark_w = len(PARTIAL) if partial else 0   # room for the partial-Avg mark
        # metric column widths: just wide enough for the name and the widest value
        mw = [max([len(m)] + [len(f"{res[m]:.1f}") for res, _ in table.values() if m in res]) for m in METRICS]
        mw[-1] += tag_w
        mw = [w + mark_w for w in mw]
        mw = [max(w, args.col_width) for w in mw]  # widen to --col_width if requested
        mod_w = max(len("Model"), *(len(m) for m in models))
        sep = "│"                                 # between metrics (no padding, keeps table narrow)
        grp_w = sum(mw) + len(sep) * (len(METRICS) - 1)  # width of one dataset group
        grp_w = max(grp_w, *(len(d) for d in COLS))

        def group(cells):
            return sep.join(cells)

        def line(first, groups):
            return f"{first} ┃" + "┃".join(groups)

        def cell(model, d, i, m):
            res, tag = table.get((model, d), (None, None))
            last = i == len(METRICS) - 1
            tw = tag_w if last else 0                # value right-aligned, tag left-aligned after it
            if res is None or m not in res:
                return "-".rjust(mw[i] - tw - 2).ljust(mw[i])
            txt = f"{res[m]:.1f}"
            r = None if model in refs_set else rank.get((d, m, round(res[m], 1)))
            if d == AVG and model in partial:
                r = None
            t = f" {tag}" if last and tag != "T" and not args.no_tag else ""
            if d == AVG:  # Avg: mark partial averages instead of a source tag
                t = PARTIAL if model in partial else ""
                tw = mark_w
            plain = txt.rjust(mw[i] - tw) + t.ljust(tw)
            if color and r:
                c = ansi_minp[r] if m == "mINP" else ansi[r]
                plain = plain.replace(txt, f"{c}{txt}\033[0m", 1)
            return plain

        rule = lambda ch, cross: ch * (mod_w + 1) + cross + cross.join([ch * grp_w] * len(COLS))
        out = [
            line("Model".ljust(mod_w), [d.center(grp_w) for d in COLS]),
            line(" " * mod_w, [group([m.rjust(w - (tag_w if j == len(METRICS) - 1 else 0)).ljust(w)
                                      for j, (m, w) in enumerate(zip(METRICS, mw))])
                               + " " * (grp_w - (sum(mw) + len(sep) * (len(METRICS) - 1)))
                               for _ in COLS]),
            rule("━", "╋"),
        ]
        for model in models:
            out.append(line(model.ljust(mod_w),
                            [group([cell(model, d, i, m) for i, m in enumerate(METRICS)]).ljust(grp_w)
                             for d in COLS]))
            if model == last_ref:
                out.append(rule("─", "╂"))
        out.append(rule("━", "┻"))  # closing line after all models
        legend = ("green = best, yellow = 2nd best per column (mINP: red = best, blue = 2nd)"
                  if color else "ranked per column")
        notes = ["", "B = best val epoch, no test run yet; * = run still in progress; "
                     "no tag = test-mode EVAL"] if args.tag else []
        if partial:
            notes += ["", f"Avg = mean over datasets; {PARTIAL} = averaged over only the datasets "
                          f"the model has (not ranked)"]
        return "\n".join([legend, "", *out, *notes])


    def to_preview_md():
        """Pure-markdown table for VSCode preview: one header row (dataset name on its first
        metric column), a '┃' column between datasets, colours via KaTeX \\color."""
        colors = {1: "green", 2: "orange"}
        SEP = "┃"
        header = ["Model"]
        for d in COLS:
            header += [SEP] + [f"{d} {m}" if i == 0 else m for i, m in enumerate(METRICS)]
        lines = ["| " + " | ".join(header) + " |",
                 "|:--|" + "|".join(":-:" for _ in range(len(header) - 1)) + "|"]
        for model in models:
            row = [model]
            for d in COLS:
                res, tag = table.get((model, d), (None, None))
                row.append(SEP)
                for i, m in enumerate(METRICS):
                    if res is None or m not in res:
                        row.append("-")
                        continue
                    txt = f"{res[m]:.1f}"
                    if model in refs_set:
                        row.append(f"*{txt}*")
                        continue
                    r = rank.get((d, m, round(res[m], 1)))
                    if d == AVG and model in partial:
                        r, txt = None, txt + PARTIAL
                    if r:
                        c = {1: "red", 2: "blue"}[r] if m == "mINP" else colors[r]
                        txt = f"$\\color{{{c}}}{{\\textbf{{{txt}}}}}$"
                    if i == len(METRICS) - 1 and tag != "T" and not args.no_tag and d != AVG:
                        txt += f" ({tag})"
                    row.append(txt)
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join([
            "Green = best, orange = 2nd best per column (mINP: red = best, blue = 2nd).", "",
            *lines,
            *(["", "(B) = best val epoch, no test run yet; (*) = run still in progress; "
                   "no tag = test-mode EVAL"] if args.tag else []),
            *(["", f"Avg = mean over datasets; {PARTIAL} = averaged over only the datasets "
                   f"the model has (not ranked)."] if partial else []),
        ])

    print(to_terminal(sys.stdout.isatty()))
    if md_path:
        with open(md_path, "w") as f:
            f.write(to_preview_md() + "\n")
        print(f"\nMarkdown written to {md_path}")
    if csv_path:
        print(f"CSV written to {csv_path}")
    if skipped:
        print("Skipped (unknown dataset or no results): " + ", ".join(skipped), file=sys.stderr)


if __name__ == "__main__":
    main()



# cd ~/Animal-ReID/ICCV-CSCI-Person-ReID/
# python Script/parse_results.py --log_dir=ucf_output/Done/ --col_width=6
# python Script/parse_results.py --log_dir ucf_output/Done/ --existing_dir ../TransReID/ucf_output/ <other>/ucf_output/ --col_width=6
# python Script/parse_results.py --log_dir ucf_output/Done/ --existing_dir ../TransReID/ucf_output/ --col_width=6

# python parse_results.py --log_dir ICCV-CSCI-Person-ReID/ucf_output/Done/ --existing_dir /TransReID/ucf_output/ AdaFreq/ucf_output/ RotTrans/ucf_output/ --col_width=4




# dataset=Amur Tigers  train_ids=68  val_ids=7  test_ids=32  train_imgs=1307  val_imgs=107  test_imgs=473  missing_files=0
#   Animal_Pose: 27 of 4605 files share their bytes with another file; kept on one side
# dataset=Animal_Pose  train_ids=3223  test_ids=1382  train_imgs=4205  test_imgs=1869  missing_files=0
#     species=cat  train_ids=926  test_ids=398  train_imgs=1024  test_imgs=441  train_frac=0.699
#     species=cow  train_ids=375  test_ids=159  train_imgs=585  test_imgs=254  train_frac=0.702
#     species=dog  train_ids=1069  test_ids=460  train_imgs=1243  test_imgs=526  train_frac=0.699
#     species=horse  train_ids=506  test_ids=216  train_imgs=658  test_imgs=301  train_frac=0.701
#     species=sheep  train_ids=388  test_ids=166  train_imgs=695  test_imgs=347  train_frac=0.7
#   AnimalWeb: 5956 of 22451 files share their bytes with another file; kept on one side
# dataset=AnimalWeb  train_ids=15717  test_ids=6734  train_imgs=15717  test_imgs=6734  missing_files=0
#     350 species, train_frac 0.5 (kingpenguin) to 1.0 (beatingmongoose), target 0.7; full table in Datasets/AnimalWeb/species.csv
#   CUB-200-2011: 2 of 11788 files share their bytes with another file; kept on one side
# dataset=CUB-200-2011  train_ids=200  test_ids=200  train_imgs=8252  test_imgs=3536  missing_files=0
#   DogFLW: 12 of 4335 files share their bytes with another file; kept on one side
# dataset=DogFLW  train_ids=120  test_ids=120  train_imgs=3034  test_imgs=1301  missing_files=0
# dataset=GZCD  train_ids=400  val_ids=41  test_ids=189  train_imgs=4288  val_imgs=335  test_imgs=1314  missing_files=0
# dataset=iPanda-50  train_ids=32  val_ids=3  test_ids=15  train_imgs=3957  val_imgs=360  test_imgs=2557  missing_files=0
# dataset=Pigeons  train_ids=37  val_ids=4  test_ids=17  train_imgs=7872  val_imgs=1128  test_imgs=3671  missing_files=0
#   Petface_dog: 9480 of 275068 files share their bytes with another file; kept on one side
# dataset=Petface_dog  train_ids=45116  val_ids=5013  test_ids=21484  train_imgs=173207  val_imgs=19329  test_imgs=82532  missing_files=0
# dataset=SealID_full  train_ids=36  val_ids=4  test_ids=17  train_imgs=1236  val_imgs=254  test_imgs=590  missing_files=0
# dataset=whaleshark.coco  train_ids=342  val_ids=38  test_ids=163  train_imgs=5209  val_imgs=564  test_imgs=1920  missing_files=0
