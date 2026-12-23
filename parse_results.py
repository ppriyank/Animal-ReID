#!/usr/bin/env python
"""Parse final ReID results from log files into a Models x Datasets table.

Log files are expected as  <DATASET>_<MODEL>-<SEED>.txt  (e.g. Amur-Tigers_Dv2_Image-1244.txt)
or  <MODEL>-<DATASET>-<SEED>.txt  (e.g. Dv3-Parts-LoRA-Amur-Tigers-1244.txt).
log_dir is searched recursively. Logs inside a subfolder (e.g. Done/Dinov3-B/...) are reported
under the subfolder name as the row label; if a subfolder holds several different models, the
row label becomes <subfolder>/<model>. Logs directly in log_dir use <MODEL> from the filename.
Every folder inside a model's folder is a sub-run of that model: it gets its own row
("└ <folder>") right under the model's row, and --models <model> selects the model with all its
sub-runs. A model folder is either
  - a folder holding logs itself (e.g. Done/Dinov3-B/ with re-runs in Done/Dinov3-B/new_run/), or
  - a folder without logs whose name starts the model name of the logs in its subfolders
    (e.g. Done/Dv3-PEFT-Distill/B=8/Dv3-PEFT-Distill-B8-GZCD-1244.txt); it is shown as a header row
    without values. A folder without logs that does not match (e.g. Done/Baseline/) only groups models.
--fill_sub_runs (= --fill_new_run) fills the datasets missing from a sub-run row with the parent
model's results; --no_sub_runs (= --no_new_run) leaves out every sub-run of a model that has its own
logs (the variants under a header row are kept, there is no original run to fall back to).
--best_sub_runs adds a "└ best" row under every model that has sub-runs (new_run, B=8, B=48, ...):
per dataset it holds the result of the run (the model's own or one of its sub-runs) with the highest
--best_by metric (default top1; ties broken by the other metrics), and its Avg is taken over those.
--best_sub_runs only shows just that row ("<model> [best]") in place of the model and its sub-runs.
Every log in a subfolder must have the same name apart from the dataset (and -EVAL); folders that
mix names are listed in a warning. Long name pieces shared by many rows are shown as short forms
(SHORT_FORMS, explained in a footnote under the table); --full_names shows the full labels.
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
    python parse_results.py --exclude Dog Pigeons  # leave datasets out of the table and the Avg
    python parse_results.py --exclude_dir Old 'Dinov2*' Done/Tmp  # skip these subfolders while searching
    python parse_results.py --models TransReID 'Dv3*'  # compare selected models only
    python parse_results.py --no_second            # highlight only the best value per column
    python parse_results.py --best_sub_runs        # add a best-of-all-sub-runs row per model
    python parse_results.py --best_sub_runs only --best_by mAP   # one best row per model, chosen by mAP
    python parse_results.py --epochs 120           # warn about runs that stopped before epoch 120 (0 = off)

Existing works (baselines such as TransReID) are read from --existing_dir (default: ../TransReID/ucf_output).
As in log_dir, an -EVAL log is preferred; otherwise the training log is used. They are listed above the separator and ranked/coloured together with the new models.
"""
import argparse
import csv
import fnmatch
import os
import re
import sys

DATASETS = ["iPanda-50", "Amur-Tigers", "GZCD", "SealID_full", "Shark-Whale", "Pigeons", "Dog", "ELPephants"]
# filename prefixes that map onto a canonical dataset name
DATASET_ALIASES = {"SealID": "SealID_full", "Elephant": "ELPephants"}
METRICS = ["top1", "top5", "mAP", "mINP"]
METRICS = ["top1", "mAP", "mINP"]

RE_TOP = re.compile(r"top1:\s*([\d.]+)%.*?top5:\s*([\d.]+)%")
RE_MAP = re.compile(r"mAP:\s*([\d.]+)%")
RE_MINP = re.compile(r"mINP:\s*([\d.]+)%")
RE_BEST = re.compile(r"Best Rank-1\s*([\d.]+)%,\s*Best Map\s*([\d.]+)%")
RE_EVAL = re.compile(r"==> EVAL: Rank-1")
RE_TERMINATED = re.compile(r"\*\*\* TERMINATING\.\.\.")  # early stop: run counts as complete
RE_EPOCH = re.compile(r"Epoch(?:\[|:\s*)(\d+)")  # "Epoch[12] Iteration..." / "Validation Results - Epoch: 12"
# required epochs per model (shell-style pattern on the row label); others use --epochs
EPOCH_EXCEPTIONS = {"TransReID*": 120, "RotTrans*": 120, "AdaFreq*": 150}
# incomplete runs still shown for these datasets when the log comes from these repos (DINOv3/v2, EVA-02 ...)
INCOMPLETE_OK = {"Dog": ["ICCV-CSCI-Person-ReID"]}
EVAL_SUFFIX = "-EVAL"  # <DATASET>_<MODEL>-EVAL.txt = test-mode run of <MODEL>

# Published SOTA per dataset, values in SOTA_METRICS order. Shown as the first row, not ranked.
# SOTA_METRICS = ["mAP", "top1", "mINP"]
# SOTA = {
#     "iPanda-50": [44.5, 93.1, 12.5],
#     "ELPephants": [30.4, 58.0, 9.3],
#     "SealID_full": [51.5, 87.4, 14.4],
#     "GZCD": [16.8, 27.4, 7.7],
#     "Shark-Whale": [24.3, 68.4, 5.6],
#     "Amur-Tigers": [66.3, 98.5, 33.4],
#     "Pigeons": [73.8, 99.1, 19.8],
#     "Giraffe": [49.1, 47.8, 40.2],
# }
# SOTA_ROW = "SOTA"
SOTA_METRICS = None 
SOTA  =  {}
SOTA_ROW = None 
AVG = "Avg"        # extra column group: mean of each metric over the datasets a model has
PARTIAL = "†"      # marks an Avg computed over fewer than all datasets (not ranked)
SUB_RUNS = {}  # sub-run row label -> (parent model row label, label shown under the parent); filled in main()
BEST_ROWS = set()  # "<model> [best]" rows added by --best_sub_runs (sorted after the model's sub-runs)

# Short forms for long name pieces shared by many rows: (regex on the row label, short form, meaning).
# Applied to the row labels of the terminal table and the markdown (CSV and warnings keep full names);
# every short form that is used gets a footnote under the table. --full_names turns this off.
SHORT_FORMS = [
    (r"Dv3-Pts-No-CE_Smo|Dv3-Pt-NCE-Sm", "Dv3P",
     "Dv3-Pts-No-CE_Smo (= Dv3-Pt-NCE-Sm): DINOv3 parts model, no ID/CE loss and no part-KL smoothing "
     "(MODEL.ID_LOSS_WEIGHT 0, TRAIN.PART_KL_SMOOTH 0)"),
    (r"No_PtSc_Samp", "NPS",
     "No_PtSc_Samp: no part-score loss (TRAIN.PART_SCORE_WT 0) + part-ID sampler "
     "(DATA.SAMPLER softmax_triplet_parts_id)"),
]


def parent_of(name):
    """Row label of the model a sub-run row belongs to (the name itself for ordinary rows)."""
    return SUB_RUNS[name][0] if name in SUB_RUNS else name


def shorten(name):
    """name with every SHORT_FORMS piece replaced by its short form."""
    for pat, short, _ in SHORT_FORMS:
        name = re.sub(pat, short, name)
    return name


def row_key(name):
    """Sort key: similar names adjacent (spellings sharing a short form count as equal),
    a model's sub-run rows directly below the model."""
    return (similarity_key(shorten(parent_of(name))), name != parent_of(name), name in BEST_ROWS,
            similarity_key(SUB_RUNS[name][1] if name in SUB_RUNS else ""))

def similarity_key(name):
    """Sort key that puts near-identical model names next to each other: case and
    separators (-, _, space) are ignored, and numbers compare by value (B2 < B10)."""
    norm = re.sub(r"[-_\s]+", "", name.lower())
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.findall(r"\d+|\D+", norm)]


def split_name(fname):
    stem = os.path.splitext(fname)[0]
    names = {d: d for d in DATASETS}
    names.update(DATASET_ALIASES)
    by_len = sorted(names, key=len, reverse=True)
    # <DATASET>_<MODEL>-<SEED>
    for prefix in by_len:
        if stem.startswith(prefix + "_"):
            return names[prefix], stem[len(prefix) + 1:]
    # <MODEL>-<DATASET>-<SEED>  or  <MODEL>-<DATASET>  (model name = <MODEL>[-<SEED>])
    for ds in by_len:
        m = re.match(rf"^(.+)-{re.escape(ds)}(-.+)?$", stem)
        if m:
            return names[ds], m.group(1) + (m.group(2) or "")
    return None, None


def parse_log(path, test_mode=False):
    """Return (result, tag, max_epoch, terminated); max_epoch = highest training epoch in the log
    (None if none); terminated = the run was stopped early ("*** TERMINATING..." in the log)."""
    terminated = False
    with open(path, errors="ignore") as f:
        terminated = any(RE_TERMINATED.search(line) for line in f)
    res, tag, max_epoch = _parse_log(path, test_mode)
    return res, tag, max_epoch, terminated


def _parse_log(path, test_mode=False):
    blocks, cur = [], None
    eval_block, best = None, None
    max_epoch = None
    with open(path, errors="ignore") as f:
        for line in f:
            m = RE_EPOCH.search(line)
            if m:
                max_epoch = max(max_epoch or 0, int(m.group(1)))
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
        return eval_block, "T", max_epoch
    if test_mode:  # an -EVAL log only evaluates once, on the test set
        return ((blocks[-1], "T") if blocks else (None, None)) + (max_epoch,)
    if best:
        for b in reversed(blocks):
            if b["top1"] == best[0] and b["mAP"] == best[1]:
                return b, "B", max_epoch
    if blocks:
        return blocks[-1], "*", max_epoch
    return None, None, max_epoch


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", nargs="+", default=[os.path.join(here, "..", "ucf_output", "Done")],
                    help="one or more log folders, searched recursively")
    ap.add_argument("--eval_only", action="store_true",
                    help=f"only use test-mode logs named <DATASET>_<MODEL>{EVAL_SUFFIX}.txt")
    ap.add_argument("--existing_dir", nargs="*",
                    default=[os.path.join(here, "..", "..", "TransReID", "ucf_output")],
                    help=f"log folders of existing works, shown above the separator and ranked with the rest; "
                         f"{EVAL_SUFFIX} logs are preferred, training logs used otherwise "
                         f"(default: ../TransReID/ucf_output; pass the flag with no folder to disable)")
    ap.add_argument("--csv", nargs="?", const="", default=None,
                    help="write CSV (optional path, default: <log_dir>/../results_table.csv)")
    ap.add_argument("--md", nargs="?", const="", default=None,
                    help="write markdown (optional path, default: <log_dir>/../results_table.md)")
    ap.add_argument("--exclude", nargs="+", default=[], metavar="DATASET",
                    help=f"datasets to leave out of the table and the Avg (choices: {', '.join(DATASETS)})")
    ap.add_argument("--exclude_dir", nargs="+", default=[], metavar="FOLDER",
                    help="folders to skip (with everything inside) while searching --log_dir and "
                         "--existing_dir: a folder name ('Old'), a path relative to the searched dir "
                         "('Done/Tmp') or an absolute/cwd-relative path; shell-style wildcards allowed")
    ap.add_argument("--no_sota", action="store_true", help="hide the SOTA reference row")
    ap.add_argument("--tag", action="store_true", help="show B/* source tags next to mINP")
    ap.add_argument("--col_width", type=int, default=0,
                    help="minimum width of each metric column in the terminal table "
                         "(default 0 = as narrow as the contents allow)")
    ap.add_argument("--models", nargs="+", default=None, metavar="NAME",
                    help="only compare these models, existing works included (row labels as shown; "
                         "shell-style wildcards allowed, e.g. 'Dv3-Parts*'); colours are ranked among "
                         "the selected rows only. The SOTA row is controlled by --no_sota")
    ap.add_argument("--no_second", action="store_true",
                    help="only highlight the best value per column (no yellow/orange/magenta 2nd best)")
    ap.add_argument("--epochs", type=int, default=60,
                    help="warn about training logs that reached fewer epochs than this "
                         "(default 60; 0 disables the check; for an -EVAL log its training log is checked). "
                         "Models in EPOCH_EXCEPTIONS need more (TransReID*, RotTrans*: 120; AdaFreq*: 150). "
                         "Runs stopped early ('*** TERMINATING...' in the log) always count as complete")
    ap.add_argument("--keep_incomplete", action="store_true",
                    help="still report results of runs that did not reach their required epochs "
                         "(by default they are left out of the table, CSV and markdown)")
    ap.add_argument("--fill_sub_runs", "--fill_new_run", dest="fill_sub_runs", action="store_true",
                    help="fill the datasets a sub-run row (a folder inside a model's folder, e.g. new_run/) "
                         "has no result for with its parent model's results (shown dimmed / in italics), "
                         "so its Avg covers every dataset")
    ap.add_argument("--no_sub_runs", "--no_new_run", dest="no_sub_runs", action="store_true",
                    help="ignore every folder inside a model folder that holds logs itself: no sub-run "
                         "rows, only the original runs (variants under a header row are kept)")
    ap.add_argument("--best_sub_runs", nargs="?", const="add", default=None, choices=["add", "only"],
                    help="per model with sub-runs (new_run, B=8, ...), a row with the best result per "
                         "dataset over the model and all its sub-runs; 'only' shows just that row "
                         "in place of the model and its sub-runs")
    ap.add_argument("--best_by", default="top1", choices=METRICS,
                    help="metric that picks the best run per dataset for --best_sub_runs (default top1)")
    ap.add_argument("--full_names", action="store_true",
                    help="show full row labels (no SHORT_FORMS abbreviations / footnotes)")
    # argparse silently keeps only the last of a repeated option (e.g. a 2nd --existing_dir
    # replaces the first list), so refuse repeats instead
    seen = set()
    for tok in sys.argv[1:]:
        flag = tok.split("=", 1)[0]
        if flag.startswith("--"):
            if flag in seen:
                ap.error(f"{flag} given more than once; list all its values after a single {flag}")
            seen.add(flag)
    args = ap.parse_args()
    if args.no_sub_runs and args.fill_sub_runs:
        ap.error("--no_sub_runs and --fill_sub_runs cannot be used together")
    args.no_tag = not args.tag
    excluded = set()
    for name in args.exclude:
        ds = DATASET_ALIASES.get(name, name)
        if ds not in DATASETS:
            ap.error(f"--exclude: unknown dataset {name!r} (choices: {', '.join(DATASETS)})")
        excluded.add(ds)
    datasets = [d for d in DATASETS if d not in excluded]
    default_base = os.path.join(os.path.dirname(os.path.abspath(args.log_dir[0])), "results_table")
    csv_path = (args.csv or default_base + ".csv") if args.csv is not None else None
    md_path = (args.md or default_base + ".md") if args.md is not None else None

    exclude_abs = [os.path.abspath(p) for p in args.exclude_dir]

    def dir_excluded(path, rel):
        """True if folder `path` (`rel` = path relative to the searched log dir) matches --exclude_dir."""
        name = os.path.basename(path)
        return any(fnmatch.fnmatchcase(name, p) or fnmatch.fnmatchcase(rel, p.rstrip("/"))
                   for p in args.exclude_dir) or \
            any(fnmatch.fnmatchcase(path, p) for p in exclude_abs)

    # ---- collect logs recursively, grouped by subfolder ----
    skipped = []
    short_runs = []  # (row label, dataset, epochs reached or None, path)
    mixed_names = []  # (folder, {name without dataset: [files]}) for subfolders whose logs disagree

    def collect(log_dirs, eval_only):
        """Return [(subfolder, model, dataset, path, is_eval, train_path, parent_subfolder)] for all
        logs under log_dirs; parent_subfolder = the model folder the log's folder is a sub-run of, or None."""
        entries = []
        for log_dir in map(os.path.abspath, log_dirs):
            if not os.path.isdir(log_dir):
                print(f"Warning: {log_dir} not found, skipped", file=sys.stderr)
                continue
            if dir_excluded(log_dir, "."):
                continue
            log_models = {}  # subfolder -> model names of the logs directly in it (os.walk: parents first)

            def model_folder(sub, names):
                """Outermost ancestor of `sub` that is a model folder (see the module docstring), or None."""
                parts = sub.split(os.sep)
                for i in range(1, len(parts)):
                    anc = os.path.join(*parts[:i])
                    if log_models.get(anc) or (not log_models.get(anc) and names
                                               and all(m.startswith(parts[i - 1]) for m in names)):
                        return anc
                return None

            for root, dirs, files in os.walk(log_dir):
                sub = os.path.relpath(root, log_dir)
                sub = "" if sub == "." else sub
                dirs[:] = sorted(d for d in dirs
                                 if not dir_excluded(os.path.join(root, d), os.path.join(sub, d)))
                found, names = [], {}  # names: model name (filename minus dataset) -> files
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
                    names.setdefault(model, []).append(fname)
                    if ds in excluded:
                        continue
                    found.append((sub, model, ds, os.path.join(root, fname), is_eval))
                # every log in a model's subfolder must have the same name apart from the dataset
                # (and the -EVAL suffix); the top of log_dir may mix models on purpose
                if sub and len(names) > 1:
                    mixed_names.append((root, names))
                log_models[sub] = set(names)
                parent = model_folder(sub, names) if sub else None
                if args.no_sub_runs and sub and names:
                    dirs[:] = []  # a model folder with its own logs: its sub-runs are left out
                found = [e + (parent,) for e in found]
                evals = {(e[1], e[2]) for e in found if e[4]}
                train = {(e[1], e[2]): e[3] for e in found if not e[4]}
                # an -EVAL log replaces the training log of the same model/dataset; the training
                # log (if any) is kept as the last field so its epochs can still be checked
                entries += [e[:5] + (e[3] if not e[4] else train.get((e[1], e[2])), e[5]) for e in found
                            if e[4] or (not eval_only and (e[1], e[2]) not in evals)]
        return entries

    def add_rows(entries, table, models):
        sub_models = {}
        for sub, model, *_ in entries:
            sub_models.setdefault(sub, set()).add(model)

        def label(sub, model):
            if not sub:
                return model
            return sub if len(sub_models[sub]) == 1 else f"{sub}/{model}"

        def parent_label(psub, model):
            """Row label of model folder `psub` (its folder name if it has no logs of its own)."""
            ms = sub_models.get(psub, set())
            if model in ms or len(ms) == 1:
                return label(psub, model if model in ms else next(iter(ms)))
            return psub

        for sub, model, ds, path, is_eval, train_path, psub in entries:
            res, tag, max_epoch, terminated = parse_log(path, test_mode=is_eval)
            if res is None:
                skipped.append(os.path.join(sub, os.path.basename(path)))
                continue
            name = label(sub, model)
            if psub is not None:
                SUB_RUNS[name] = (parent_label(psub, model), name[len(psub) + 1:])
            need = next((n for pat, n in EPOCH_EXCEPTIONS.items() if fnmatch.fnmatchcase(name, pat)),
                        args.epochs)
            if is_eval:  # test-only log: check the matching training log instead, if there is one
                _, _, max_epoch, terminated = parse_log(train_path) if train_path else (None,) * 3 + (False,)
            # an early-stopped run ("*** TERMINATING...") is complete whatever epoch it reached
            if args.epochs and train_path and not terminated and (max_epoch is None or max_epoch < need):
                parts = os.path.abspath(train_path).split(os.sep)
                kept = any(repo in parts for repo in INCOMPLETE_OK.get(ds, []))
                short_runs.append((name, ds, max_epoch, need, train_path, kept))
                if max_epoch is not None and not args.keep_incomplete and not kept:
                    continue  # incomplete run: left out of the table (unverifiable ones are kept)
            if (name, ds) in table:
                print(f"Warning: duplicate result for {name} / {ds}, keeping {path}",
                      file=sys.stderr)
            if name not in models:
                models.append(name)
            table[(name, ds)] = (res, tag)

    table, models, refs = {}, [], []
    add_rows(collect(args.existing_dir, eval_only=False), table, refs)
    add_rows(collect(args.log_dir, args.eval_only), table, models)
    models = [m for m in models if m not in refs]  # a name used by an existing work stays a reference row
    # a model folder without logs of its own gets a header row (no values) above its sub-runs
    headers = set()
    for rows in (refs, models):
        for name in list(rows):
            p = parent_of(name)
            if p != name and p not in refs and p not in models:
                rows.append(p)
                headers.add(p)
    carried = set()  # (sub-run row, dataset) cells copied from the parent model (--fill_sub_runs)
    if args.fill_sub_runs:
        for name in refs + models:
            parent = parent_of(name)
            if parent == name:
                continue
            for d in datasets:
                if (name, d) not in table and (parent, d) in table:
                    table[(name, d)] = table[(parent, d)]
                    carried.add((name, d))
    best_src = {}  # (best row, dataset) -> label of the run its values come from
    if args.best_sub_runs:
        order = [args.best_by] + [m for m in METRICS if m != args.best_by]
        for rows in (refs, models):
            groups = {}  # parent model row -> its sub-run rows
            for name in rows:
                if parent_of(name) != name:
                    groups.setdefault(parent_of(name), []).append(name)
            for p, subs in groups.items():
                members = ([] if p in headers else [p]) + subs
                best = f"{p} [best]"
                for d in datasets:
                    cands = [n for n in members if (n, d) in table and (n, d) not in carried]
                    if not cands:
                        continue
                    n = max(cands, key=lambda n: tuple(table[(n, d)][0].get(m, float("-inf"))
                                                      for m in order))
                    table[(best, d)] = table[(n, d)]
                    best_src[(best, d)] = SUB_RUNS[n][1] if n in SUB_RUNS else "own"
                if not any((best, d) in table for d in datasets):
                    continue
                SUB_RUNS[best] = (p, "best")
                BEST_ROWS.add(best)
                if args.best_sub_runs == "only":
                    rows[:] = [r for r in rows if r != p and r not in subs]
                rows.append(best)
    if args.models:
        def selected(name):  # a model's sub-run rows follow the model
            return any(fnmatch.fnmatchcase(n, p) for p in args.models for n in {name, parent_of(name)})
        all_names = refs + sorted(models, key=row_key)
        unmatched = [p for p in args.models if not any(fnmatch.fnmatchcase(n, p) for n in all_names)]
        if unmatched:
            print("Warning: --models matched nothing for: " + ", ".join(unmatched), file=sys.stderr)
        refs[:] = [m for m in refs if selected(m)]
        models = [m for m in models if selected(m)]
        # a header row is only kept while some of its sub-runs are
        kept_parents = {parent_of(m) for m in refs + models if parent_of(m) != m}
        refs[:] = [m for m in refs if m not in headers or m in kept_parents]
        models = [m for m in models if m not in headers or m in kept_parents]
        if not refs and not models:
            sys.exit("No models left after --models filter. Available: " + ", ".join(all_names))
        keep = set(refs) | set(models)
        table = {k: v for k, v in table.items() if k[0] in keep}
    models.sort(key=row_key)  # similar names in adjacent rows (existing works keep their order)
    refs_set = set(refs)

    # ---- SOTA reference row (first row; only metrics that are reported) ----
    sota_ds = [] if args.no_sota else [d for d in datasets if d in SOTA]
    if sota_ds:
        refs.insert(0, SOTA_ROW)
        refs_set.add(SOTA_ROW)
        for d in sota_ds:
            table[(SOTA_ROW, d)] = (dict(zip(SOTA_METRICS, SOTA[d])), "T")
    last_ref = refs[-1] if refs and models else None  # separator goes after the reference rows
    models = refs + models
    # display label: sub-run rows sitting right under their model are shown as indented sub-rows
    disp, indented = {}, set()
    for i, m in enumerate(models):
        p, prev = parent_of(m), models[i - 1] if i else None
        if p != m and prev is not None and (prev == p or (prev in indented and parent_of(prev) == p)):
            indented.add(m)
            disp[m] = f"  └ {SUB_RUNS[m][1]}"
        else:
            disp[m] = m
    used_short = []  # (short form, meaning) of the SHORT_FORMS that appear in the table
    if not args.full_names:
        for pat, short, meaning in SHORT_FORMS:
            hit = False
            for m in models:
                new = re.sub(pat, short, disp[m])
                hit |= new != disp[m]
                disp[m] = new
            if hit:
                used_short.append((short, meaning))

    def val(model, d, m):
        res = table.get((model, d), (None, None))[0]
        return None if res is None else res.get(m)

    # ---- overall average over datasets (Avg column group) ----
    partial = set()  # models whose Avg does not cover every dataset
    for model in models:
        avg = {}
        for m in METRICS:
            vs = [v for v in (val(model, d, m) for d in datasets) if v is not None]
            if vs:
                avg[m] = sum(vs) / len(vs)
                if len(vs) < len(datasets):
                    partial.add(model)
        if avg:
            table[(model, AVG)] = (avg, "T")
    COLS = datasets + [AVG]

    # ---- CSV (one header row with dataset/metric pairs) ----
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Model"] + [f"{d}/{m}" for d in COLS for m in METRICS] + ["Avg datasets"])
            for model in models:
                if model in headers:
                    continue
                row = [model]
                for d in COLS:
                    v = [val(model, d, m) for m in METRICS]
                    row += ["" if x is None else (round(x, 2) if d == AVG else x) for x in v]
                row.append(sum(any(val(model, d, m) is not None for m in METRICS) for d in datasets))
                w.writerow(row)

    # ---- rank each (dataset, metric) column: 1 = highest, 2 = second highest (ties share a rank) ----
    rank = {}
    for d in COLS:
        for m in METRICS:
            vals = sorted({round(val(mo, d, m), 1) for mo in models
                           if val(mo, d, m) is not None
                           and not (d == AVG and mo in partial)}, reverse=True)
            for r, v in enumerate(vals[:1 if args.no_second else 2], 1):
                rank[(d, m, v)] = r

    # ---- best per column among new methods (rows not from existing works) ----
    new_best = {}
    for d in COLS:
        for m in METRICS:
            vs = [round(val(mo, d, m), 1) for mo in models
                  if mo not in refs_set and val(mo, d, m) is not None
                  and not (d == AVG and mo in partial)]
            if vs:
                new_best[(d, m)] = max(vs)

    def colour_rank(model, d, m, v):
        """1/2 = best/2nd overall, 'new' = best among new methods (not already 1/2), else None."""
        if d == AVG and model in partial:
            return None
        r = rank.get((d, m, round(v, 1)))
        if r:
            return r
        if model not in refs_set and new_best.get((d, m)) == round(v, 1):
            return "new"
        return None

    # where each best row's values come from (--best_sub_runs)
    best_lines = []
    shown_best = [m for m in models if m in BEST_ROWS]
    if shown_best:
        best_lines = [f"Best rows: per dataset the run with the highest {args.best_by} among the model "
                      f"and its sub-runs (own = the model's own logs):"]
        for m in shown_best:
            best_lines.append(f"  {m if args.full_names else shorten(m)}: " + ", ".join(
                f"{d} <- {best_src[(m, d)]}" for d in datasets if (m, d) in best_src))

    def to_terminal(color):
        """Box-drawn table for the terminal: dataset names centred over their metric columns,
        '┃' between datasets, '│' between metrics, ANSI green/yellow for best/2nd best."""
        ansi = {1: "\033[1;32m", 2: "\033[1;33m", "new": "\033[1;34m"}
        ansi_minp = {1: "\033[1;31m", 2: "\033[1;35m", "new": "\033[1;34m"}  # mINP: red = best, magenta = 2nd
        has_tag = not args.no_tag and any(t != "T" for _, t in table.values())
        tag_w = 2 if has_tag else 0              # room for " B" / " *"
        mark_w = len(PARTIAL) if partial else 0   # room for the partial-Avg mark
        # metric column widths: just wide enough for the name and the widest value
        mw = [max([len(m)] + [len(f"{res[m]:.1f}") for res, _ in table.values() if m in res]) for m in METRICS]
        mw[-1] += tag_w
        mw = [w + mark_w for w in mw]
        mw = [max(w, args.col_width) for w in mw]  # widen to --col_width if requested
        mod_w = max(len("Model"), *(len(disp[m]) for m in models))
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
            if model in headers:
                return " " * mw[i]
            if res is None or m not in res:
                return "-".rjust(mw[i] - tw - 2).ljust(mw[i])
            txt = f"{res[m]:.1f}"
            r = colour_rank(model, d, m, res[m])
            t = f" {tag}" if last and tag != "T" and not args.no_tag else ""
            if d == AVG:  # Avg: mark partial averages instead of a source tag
                t = PARTIAL if model in partial else ""
                tw = mark_w
            plain = txt.rjust(mw[i] - tw) + t.ljust(tw)
            if color and (r or (model, d) in carried):
                c = (ansi_minp[r] if m == "mINP" else ansi[r]) if r else ""
                if (model, d) in carried:
                    c += "\033[2m"  # dim: carried over from the parent model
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
            out.append(line(disp[model].ljust(mod_w),
                            [group([cell(model, d, i, m) for i, m in enumerate(METRICS)]).ljust(grp_w)
                             for d in COLS]))
            if model == last_ref:
                out.append(rule("─", "╂"))
        out.append(rule("━", "┻"))  # closing line after all models
        legend = (("green = best per column (mINP: red = best); " if args.no_second else
                   "green = best, yellow = 2nd best per column (mINP: red = best, magenta = 2nd); ")
                  + "blue = best among new methods"
                  if color else "ranked per column")
        notes = ["", "B = best val epoch, no test run yet; * = run still in progress; "
                     "no tag = test-mode EVAL"] if args.tag else []
        if partial:
            notes += ["", f"Avg = mean over datasets; {PARTIAL} = averaged over only the datasets "
                          f"the model has (not ranked)"]
        if carried:
            notes += ["", "Sub-runs (└): " + ("dimmed" if color else "some") +
                      " values are carried over from the parent model (--fill_sub_runs)"]
        if best_lines:
            notes += ["", *best_lines]
        if used_short:
            notes += [""] + [f"{short} = {meaning}" for short, meaning in used_short]
        return "\n".join([legend, "", *out, *notes])


    def to_preview_md():
        """Pure-markdown table for VSCode preview: one header row (dataset name on its first
        metric column), a '┃' column between datasets, colours via KaTeX \\color."""
        colors = {1: "green", 2: "orange", "new": "blue"}
        SEP = "┃"
        header = ["Model"]
        for d in COLS:
            header += [SEP] + [f"{d} {m}" if i == 0 else m for i, m in enumerate(METRICS)]
        lines = ["| " + " | ".join(header) + " |",
                 "|:--|" + "|".join(":-:" for _ in range(len(header) - 1)) + "|"]
        for model in models:
            row = [disp[model].replace(" ", "&nbsp;")]
            for d in COLS:
                res, tag = table.get((model, d), (None, None))
                row.append(SEP)
                for i, m in enumerate(METRICS):
                    if res is None or m not in res:
                        row.append("" if model in headers else "-")
                        continue
                    txt = f"{res[m]:.1f}"
                    r = colour_rank(model, d, m, res[m])
                    if d == AVG and model in partial:
                        txt += PARTIAL
                    if r:
                        c = {1: "red", 2: "magenta", "new": "blue"}[r] if m == "mINP" else colors[r]
                        body = f"\\textit{{{txt}}}" if (model, d) in carried else txt
                        txt = f"$\\color{{{c}}}{{\\textbf{{{body}}}}}$"
                    elif (model, d) in carried:
                        txt = f"*{txt}*"
                    if i == len(METRICS) - 1 and tag != "T" and not args.no_tag and d != AVG:
                        txt += f" ({tag})"
                    row.append(txt)
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join([
            ("Green = best per column (mINP: red = best); " if args.no_second else
             "Green = best, orange = 2nd best per column (mINP: red = best, magenta = 2nd); ")
            + "blue = best among new methods.", "",
            *lines,
            *(["", "(B) = best val epoch, no test run yet; (*) = run still in progress; "
                   "no tag = test-mode EVAL"] if args.tag else []),
            *(["", f"Avg = mean over datasets; {PARTIAL} = averaged over only the datasets "
                   f"the model has (not ranked)."] if partial else []),
            *(["", "*Italic* sub-run (└) values are carried over from the parent model."]
              if carried else []),
            *(["", best_lines[0], ""] + [f"- {l.strip()}" for l in best_lines[1:]] if best_lines else []),
            *([""] + [f"- **{short}** = {meaning}" for short, meaning in used_short]
              if used_short else []),
        ])

    print(to_terminal(sys.stdout.isatty()))
    if md_path:
        with open(md_path, "w") as f:
            f.write(to_preview_md() + "\n")
        print(f"\nMarkdown written to {md_path}")
    if csv_path:
        print(f"CSV written to {csv_path}")
    if args.models:
        short_runs = [r for r in short_runs if any(fnmatch.fnmatchcase(n, p) for p in args.models
                                                   for n in {r[0], parent_of(r[0])})]
    short_runs.sort(key=lambda r: (row_key(r[0]), r[1]))
    incomplete = [r for r in short_runs if r[2] is not None]
    unverified = [r for r in short_runs if r[2] is None]
    if incomplete:
        action = ("still shown (--keep_incomplete)" if args.keep_incomplete
                  else "left out of the table unless marked [kept]")
        print(f"\nWarning: {len(incomplete)} run(s) did not reach their required epochs "
              f"({args.epochs}; " + ", ".join(f"{p}: {n}" for p, n in EPOCH_EXCEPTIONS.items())
              + f"), {action}:", file=sys.stderr)
        for name, ds, ep, need, path, kept in incomplete:
            note = "  [kept]" if kept and not args.keep_incomplete else ""
            print(f"  {name} / {ds}: {ep}/{need} epochs{note}  ({path})", file=sys.stderr)
    if unverified:
        print(f"\nWarning: {len(unverified)} run(s) have no training epochs in the log "
              f"(test-only run?), cannot verify, still shown:", file=sys.stderr)
        for name, ds, ep, need, path, _ in unverified:
            print(f"  {name} / {ds}  ({path})", file=sys.stderr)
    if mixed_names:
        print(f"\nWarning: {len(mixed_names)} folder(s) hold logs whose names differ beyond the "
              f"dataset name (expected one model per folder):", file=sys.stderr)
        for folder, names in mixed_names:
            print(f"  {folder}", file=sys.stderr)
            for model, files in sorted(names.items(), key=lambda kv: -len(kv[1])):
                print(f"    {model}  ({len(files)} file(s): {', '.join(files)})", file=sys.stderr)
    if skipped:
        print("Skipped (unknown dataset or no results): " + ", ".join(skipped), file=sys.stderr)


if __name__ == "__main__":
    main()



# cd ~/Animal-ReID/
# python parse_results.py --no_second --log_dir ICCV-CSCI-Person-ReID/ucf_output/Done/ --existing_dir TransReID/ucf_output/Done/ AdaFreq/ucf_output/Done/ RotTrans/ucf_output/Done/ ICCV-CSCI-Person-ReID/ucf_output/Prev/ --col_width=2 --exclude Dog --exclude_dir Not_needed Old_parts --no_new_run
# python parse_results.py --no_second --log_dir ICCV-CSCI-Person-ReID/ucf_output/Done/ --col_width=7 --exclude Dog SealID_full Shark-Whale Pigeons --exclude_dir Not_needed/ --fill_new_run 
# python parse_results.py --no_second --log_dir ICCV-CSCI-Person-ReID/ucf_output/Done/ --existing_dir TransReID/ucf_output/Done/ AdaFreq/ucf_output/Done/ RotTrans/ucf_output/Done/ ICCV-CSCI-Person-ReID/ucf_output/Prev/  --col_width=7 --exclude Dog SealID_full Shark-Whale Pigeons --fill_new_run --exclude_dir Old_parts Not_needed --best_sub_runs only


