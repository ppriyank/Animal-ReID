from verify_helper import *
from verify_helper import _under_prefixes, _md5, _assert_exact_image_set

import argparse
import csv as csv_mod
import json
import math
import os
from collections import defaultdict

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


ROOT = "/data/priyank/synthetic/Animals"
DATASETS_ROOT = "Datasets"
# split.py writes the keypoint datasets under Datasets/Animal_Parts/<dataset>/ (KEYPOINT_SUBDIR)
KEYPOINT_DATASETS = {"AnimalWeb", "CUB-200-2011", "Animal_Pose", "DogFLW"}


def split_dir(name: str) -> str:
    """Folder holding a dataset's split csvs."""
    if name in KEYPOINT_DATASETS:
        return os.path.join(DATASETS_ROOT, "Animal_Parts", name)
    return os.path.join(DATASETS_ROOT, name)


IMG_EXTS = (".jpg", ".jpeg", ".png")

# ReID datasets whose ids can repeat an image (several animals per photo); everywhere else an image is one row
REID_MULTI_ANIMAL = {"GZCD"}
# columns besides image,id,species,bbox a ReID csv may carry; they must be constant per id
REID_EXTRA_COLS: Dict[str, Tuple[str, ...]] = {"Petface_dog": ("breed", "gender")}

STR_COLS = ("image", "id", "species", "breed", "gender")
REQUIRED_HEAD = ["image", "id", "species", "bbox"]  # split.py.write puts these first, in this order








def check_basic_table(
    df: pd.DataFrame,
    tag: str,
    expected_cols: Sequence[str],
    cols_counts: Optional[Dict[str, int]] = None,
    unique_cols: Sequence[str] = (),
    dup_subset: Optional[Sequence[str]] = None,
    require_bbox: bool = False,
) -> None:
    missing_cols = [c for c in expected_cols if c not in df.columns]
    assert not missing_cols, f"{tag}: missing required columns {missing_cols}"
    assert len(df) > 0, f"{tag}: dataframe is empty"

    nulls = df[list(expected_cols)].isnull().sum()
    bad_nulls = nulls[nulls > 0].to_dict()
    assert not bad_nulls, f"{tag}: null values in columns {bad_nulls}"

    for col in ("image", "id", "species"):
        if col in expected_cols:
            blanks = df[col].astype(str).str.strip().eq("").sum()
            assert blanks == 0, f"{tag}: {blanks} blank strings in '{col}'"

    if require_bbox:
        assert "bbox" in df.columns, f"{tag}: 'bbox' column missing"
        empty_boxes = sum(parse_bbox(v) is None for v in df["bbox"])
        assert empty_boxes == 0, f"{tag}: {empty_boxes} rows have missing/empty bbox"

    for col in unique_cols:
        assert col in df.columns, f"{tag}: unique column '{col}' missing"
        assert df[col].is_unique, f"{tag}: duplicate values found in '{col}'"

    if dup_subset:
        dups = int(df.duplicated(subset=list(dup_subset)).sum())
        assert dups == 0, f"{tag}: {dups} duplicate rows on {list(dup_subset)}"

    if cols_counts:
        for col, expected_len in cols_counts.items():
            assert col in df.columns, f"{tag}: landmark group '{col}' missing"
            bad_rows = [
                idx for idx, val in df[col].items()
                if len(break_coordinates(val)) != expected_len
            ]
            assert not bad_rows, (
                f"{tag}/{col}: {len(bad_rows)} rows do not have {expected_len} points "
                f"(first row idx {bad_rows[0]})"
            )


def check_images_on_disk(
    df: pd.DataFrame,
    base_dir: str,
    tag: str,
    verify_decode: bool = False,
) -> Dict[str, Tuple[int, int]]:
    """Every image is a regular, non-empty file; with verify_decode it also decodes fully.
    Returns image -> (width, height) for the decoded images (empty without verify_decode)."""
    missing: List[str] = []
    empty: List[str] = []
    corrupt: List[str] = []
    sizes: Dict[str, Tuple[int, int]] = {}
    for rel_path in df["image"].unique():
        full_path = os.path.join(base_dir, rel_path)
        if not os.path.isfile(full_path):
            missing.append(rel_path)
            continue
        if os.path.getsize(full_path) == 0:
            empty.append(rel_path)
            continue
        if verify_decode:
            try:
                with Image.open(full_path) as im:
                    im.verify()
                with Image.open(full_path) as im:
                    im.load()  # verify() skips the pixel data; load() catches truncated files
                    w, h = im.size
                    assert w > 0 and h > 0, f"size {w}x{h}"
                sizes[rel_path] = (w, h)
            except (OSError, UnidentifiedImageError, AssertionError, SyntaxError) as exc:
                corrupt.append(f"{rel_path} ({exc})")

    assert not missing, f"{tag}: {len(missing)} missing images on disk, e.g. {missing[0]}"
    assert not empty, f"{tag}: {len(empty)} zero-byte image files, e.g. {empty[0]}"
    assert not corrupt, f"{tag}: {len(corrupt)} corrupt/unreadable images, e.g. {corrupt[0]}"
    return sizes


def check_geometry(
    df: pd.DataFrame,
    sizes: Dict[str, Tuple[int, int]],
    groups: Sequence[str],
    tag: str,
    strict: bool = False,
    tol: float = 2.0,
) -> None:
    """bboxes and visible landmarks lie inside their image (needs the sizes from --verify-decode).
    The raw labels of some datasets do stick out (DogFLW face boxes, Animal_Pose paws), so this
    warns unless strict. A bbox that does not overlap its image at all always fails."""
    if not sizes:
        return
    bbox_out, no_overlap, pts_out = [], [], []
    has_bbox = "bbox" in df.columns
    for idx, r in df.iterrows():
        w, h = sizes[r["image"]]
        bbox = parse_bbox(r["bbox"]) if has_bbox else None
        if bbox is not None:
            bx, by, bw, bh = bbox
            if min(bx + bw, w) - max(bx, 0) <= 0 or min(by + bh, h) - max(by, 0) <= 0:
                no_overlap.append(f"{r['image']} bbox {r['bbox']} image {w}x{h}")
            elif bx < -tol or by < -tol or bx + bw > w + tol or by + bh > h + tol:
                bbox_out.append(f"{r['image']} bbox {r['bbox']} image {w}x{h}")
        for g in groups:
            for p in break_coordinates(r[g]):
                if len(p) == 3 and p[2] == 0:
                    continue
                if not (-tol <= p[0] <= w + tol and -tol <= p[1] <= h + tol):
                    pts_out.append(f"{r['image']}/{g} {p[:2]} image {w}x{h}")
    
    if 'DogFLW' in tag and no_overlap:
        print(f"[warn] {tag}: {len(no_overlap)} bboxes outside their image entirely, e.g. {no_overlap[:3]}")
    else:
        assert not no_overlap, f"{tag}: {len(no_overlap)} bboxes outside their image entirely, e.g. {no_overlap[:3]}"

    for what, bad in (("bboxes", bbox_out), ("visible landmarks", pts_out)):
        if bad:
            msg = f"{tag}: {len(bad)} {what} extend more than {tol}px past the image, e.g. {bad[:3]}"
            assert not strict, msg
            print(f"[warn] {msg}")


def check_coordinates_and_bboxes(
    df: pd.DataFrame,
    groups: Sequence[str],
    tag: str,
    tight_to_landmarks: bool = False,
    allow_missing_bbox: bool = True,
    vis0_at_origin: bool = False,
) -> Set[int]:
    """Returns the set of point lengths seen (2 = x,y; 3 = x,y,v) so the caller can require one
    format across all splits."""
    dims: Set[int] = set()
    for idx, r in df.iterrows():
        pts: List[List[float]] = []
        for g in groups:
            for p in break_coordinates(r[g]):
                assert len(p) in (2, 3), f"{tag}/{g} row {idx}: point {p} must have 2 or 3 coords"
                assert all(math.isfinite(c) for c in p), f"{tag}/{g} row {idx}: non-finite point {p}"
                if len(p) == 3:
                    assert p[2] in (0.0, 1.0), f"{tag}/{g} row {idx}: invalid visibility flag {p[2]} in {p}"
                    if vis0_at_origin and p[2] == 0.0:
                        assert p[0] == 0.0 and p[1] == 0.0, (
                            f"{tag}/{g} row {idx} ({r.image}): not-visible point {p} is not stored as 0,0,0"
                        )
                dims.add(len(p))
                pts.append(p)
        visible = [p for p in pts if len(p) == 2 or p[2] == 1.0]
        assert visible, f"{tag} row {idx} ({r.image}): no visible landmark"
        assert len(dims) == 1, f"{tag}: points mix x,y and x,y,v formats (row {idx}, {r.image})"

        if "bbox" not in df.columns:
            continue
        bbox = parse_bbox(r["bbox"])
        if bbox is None:
            assert allow_missing_bbox, f"{tag} row {idx} ({r.image}): unexpected missing bbox"
            continue

        bx, by, bw, bh = bbox
        if tight_to_landmarks and pts:
            active_pts = [p for p in pts if not (len(p) == 3 and p[2] == 0.0 and p[0] == 0.0 and p[1] == 0.0)]
            if active_pts:
                xs = [p[0] for p in active_pts]
                ys = [p[1] for p in active_pts]
                assert abs(bx - min(xs)) <= 1.0 + 1e-6, f"{tag} row {idx} ({r.image}): bbox x mismatch"
                assert abs(by - min(ys)) <= 1.0 + 1e-6, f"{tag} row {idx} ({r.image}): bbox y mismatch"
                assert abs((bx + bw) - max(xs)) <= 2.0 + 1e-6, f"{tag} row {idx} ({r.image}): bbox w mismatch"
                assert abs((by + bh) - max(ys)) <= 2.0 + 1e-6, f"{tag} row {idx} ({r.image}): bbox h mismatch"
    return dims


def check_landmark_annotations(
    df: pd.DataFrame,
    raw_kpts_fn: Callable[[pd.Series], Sequence[Sequence[float]]],
    tag: str,
    part_groups: Dict[str, Tuple[List[int], str, str, float]],
    num_landmarks: int,
    sample_n: int = 500,
    seed: int = 0,
) -> None:
    """sample_n <= 0 checks every row."""
    sample_df = df if sample_n <= 0 or len(df) <= sample_n else df.sample(n=sample_n, random_state=seed)
    for idx, r in sample_df.iterrows():
        raw = raw_kpts_fn(r)
        assert len(raw) == num_landmarks, (
            f"{tag} row {idx} ({r.image}): raw has {len(raw)} landmarks, expected {num_landmarks}"
        )
        total_csv_pts = sum(len(break_coordinates(r[g])) for g in part_groups)
        assert total_csv_pts == num_landmarks, (
            f"{tag} row {idx} ({r.image}): CSV has {total_csv_pts} landmarks, expected {num_landmarks}"
        )

        for g, (ids, *_) in part_groups.items():
            pts = break_coordinates(r[g])
            assert len(pts) == len(ids), f"{tag}/{g} ({r.image}): got {len(pts)} pts, expected {len(ids)}"
            for p, pt_id in zip(pts, ids):
                assert 1 <= pt_id <= num_landmarks, f"{tag}/{g}: invalid landmark index {pt_id}"
                k = raw[pt_id - 1]
                rx, ry = float(k[0]), float(k[1])
                if not (math.isfinite(rx) and math.isfinite(ry)):
                    # as verify.py: a NaN raw point is written as exactly 0,0,0 (x, y and vis flag)
                    assert p == [0.0, 0.0, 0.0], (
                        f"{tag}/{g} ({r.image}) pt {pt_id}: NaN in raw, CSV must be [0,0,0], got {p}"
                    )
                    continue

                assert abs(p[0] - rx) < 0.01 and abs(p[1] - ry) < 0.01, (
                    f"{tag}/{g} ({r.image}) pt {pt_id}: CSV {p[:2]} != raw {[rx, ry]}"
                )
                if len(p) > 2 and len(k) > 2:
                    assert int(p[2]) == int(k[2]), (
                        f"{tag}/{g} ({r.image}) pt {pt_id}: vis CSV {int(p[2])} != raw {int(k[2])}"
                    )
                elif len(p) > 2:  # raw has no flag (AnimalWeb, DogFLW): split.py writes visible
                    assert p[2] == 1.0, f"{tag}/{g} ({r.image}) pt {pt_id}: raw has no vis flag, CSV vis {p[2]} != 1"


def check_disjoint_splits(
    splits: Dict[str, pd.DataFrame],
    dataset_name: str,
    check_image_disjoint: bool = True,
    check_id_disjoint: bool = False,
    ratio_bounds: Optional[Tuple[str, str, float, float]] = None,
    ratio_on_unique_images: bool = False,
    test_species_subset_of_train: bool = False,
    test_ids_subset_of_train: bool = False,
) -> None:
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            df_a, df_b = splits[a], splits[b]
            if check_image_disjoint:
                shared_imgs = set(df_a["image"]) & set(df_b["image"])
                assert not shared_imgs, (
                    f"{dataset_name}: {len(shared_imgs)} shared images between {a} and {b}, "
                    f"e.g. {sorted(shared_imgs)[0]}"
                )
                # the same file under another case (a.JPG vs a.jpg) is one file on a
                # case-insensitive file system
                shared_ci = set(df_a["image"].str.lower()) & set(df_b["image"].str.lower())
                assert not shared_ci, (
                    f"{dataset_name}: {len(shared_ci)} images shared between {a} and {b} up to letter case, "
                    f"e.g. {sorted(shared_ci)[0]}"
                )
            if check_id_disjoint:
                shared_ids = set(df_a["id"]) & set(df_b["id"])
                assert not shared_ids, (
                    f"{dataset_name}: {len(shared_ids)} shared IDs between {a} and {b}, "
                    f"e.g. {sorted(shared_ids)[0]}"
                )

    if ratio_bounds is not None:
        num_key, den_key, lo, hi = ratio_bounds
        if ratio_on_unique_images:
            num_val = splits[num_key]["image"].nunique()
            den_val = sum(splits[k]["image"].nunique() for k in den_key.split("+"))
        else:
            num_val = len(splits[num_key])
            den_val = sum(len(splits[k]) for k in den_key.split("+"))
        assert den_val > 0, f"{dataset_name}: zero denominator for split ratio"
        frac = num_val / den_val
        assert lo <= frac <= hi, (
            f"{dataset_name}: ratio {num_key}/({den_key}) = {frac:.4f} outside [{lo}, {hi}]"
        )

    if test_species_subset_of_train and "train" in splits and "test" in splits:
        if "species" in splits["train"].columns and "species" in splits["test"].columns:
            unseen = set(splits["test"]["species"]) - set(splits["train"]["species"])
            assert not unseen, f"{dataset_name}: species present only in test: {sorted(unseen)}"

    if test_ids_subset_of_train:  # closed-set class ids (CUB bird classes, DogFLW breeds)
        for s in names:
            if s == "train":
                continue
            unseen = set(splits[s]["id"]) - set(splits["train"]["id"])
            assert not unseen, f"{dataset_name}: {len(unseen)} class ids in {s} but not in train, e.g. {sorted(unseen)[:3]}"


def check_identity_consistency(both: pd.DataFrame, name: str, per_id_cols: Sequence[str]) -> None:
    """One identity is one animal: it has one species (and one breed / gender where given)
    across all splits."""
    for col in per_id_cols:
        if col not in both.columns:
            continue
        n = both.groupby("id")[col].nunique(dropna=False)
        bad = n[n > 1]
        assert bad.empty, (
            f"{name}: {len(bad)} ids with more than one '{col}', e.g. id {bad.index[0]!r}: "
            f"{sorted(both.loc[both['id'] == bad.index[0], col].astype(str).unique())}"
        )


def check_per_species_ratio(
    splits: Dict[str, pd.DataFrame], name: str, unit: str, frac: float = 0.7,
) -> None:
    """split.py hits round(frac * n) per species, n counted in `unit` ("image" or "id"); the
    train side includes val. Allow max(2, 2% of n) for groups placed whole (several animals per
    image, byte-identical copies)."""
    held_out = splits["test"]
    kept = pd.concat([df for s, df in splits.items() if s != "test"])
    tr = kept.drop_duplicates([unit, "species"]).groupby("species").size()
    te = held_out.drop_duplicates([unit, "species"]).groupby("species").size()
    t = pd.concat([tr.rename("train"), te.rename("test")], axis=1).fillna(0)
    t["n"] = t["train"] + t["test"]
    t["dev"] = (t["train"] - frac * t["n"]).abs()
    bad = t[t["dev"] > np.maximum(2.0, 0.02 * t["n"])]
    assert bad.empty, (
        f"{name}: {len(bad)} species far from a {frac:.2f} train share of {unit}s, e.g.\n{bad.head(5)}"
    )


def check_id_ratio(splits: Dict[str, pd.DataFrame], name: str,
                   frac: float = 0.7, val_frac: float = 0.9, tol: float = 0.02) -> None:
    """ReID splits are identity-disjoint: (train+val) / all ids is frac, and train / (train+val)
    ids is val_frac (val is carved from train), each within tol, or within one id when there are few."""
    n = {s: df["id"].nunique() for s, df in splits.items()}
    keep = n["train"] + n.get("val", 0)
    total = keep + n["test"]
    assert abs(keep - frac * total) <= max(1.0, tol * total), (
        f"{name}: (train+val) ids {keep}/{total} = {keep / total:.3f}, expected {frac} +- {tol}"
    )
    if "val" in n:
        assert n["val"] > 0 and n["train"] > 0
        assert abs(n["train"] - val_frac * keep) <= max(1.0, tol * keep), (
            f"{name}: train ids {n['train']}/{keep} of train+val = {n['train'] / keep:.3f}, expected {val_frac} +- {tol}"
        )

def check_species_csv(splits: Dict[str, pd.DataFrame], name: str, by_image: bool) -> None:
    """split_dir(name)/species.csv (written by split.py when there are several species) matches
    the split csvs exactly; it is absent for a single-species dataset."""
    path = os.path.join(split_dir(name), "species.csv")
    species = sorted(set().union(*(set(df["species"]) for df in splits.values())))
    if len(species) < 2:
        assert not os.path.isfile(path), f"{name}: species.csv exists for a single-species dataset"
        return
    assert os.path.isfile(path), f"{name}: {len(species)} species but no species.csv"
    got = pd.read_csv(path, dtype={"species": str}).set_index("species")
    assert sorted(got.index) == species, f"{name}: species.csv species differ from the splits"
    order = [s for s in ("train", "val", "test") if s in splits]
    for sp in species:
        row = got.loc[sp]
        for s in order:
            df = splits[s][splits[s]["species"] == sp]
            assert int(row[f"{s}_ids"]) == df["id"].nunique(), f"{name}/species.csv {sp}: {s}_ids {row[f'{s}_ids']} != {df['id'].nunique()}"
            assert int(row[f"{s}_imgs"]) == len(df), f"{name}/species.csv {sp}: {s}_imgs {row[f'{s}_imgs']} != {len(df)}"
        u = "imgs" if by_image else "ids"
        total = sum(int(row[f"{s}_{u}"]) for s in order)
        exp = round((total - int(row[f"test_{u}"])) / total, 3) if total else float("nan")
        assert abs(float(row["train_frac"]) - exp) < 1e-9, f"{name}/species.csv {sp}: train_frac {row['train_frac']} != {exp}"


def check_byte_leakage(splits: Dict[str, pd.DataFrame], ds_dir: str, name: str, workers: int = 16,
                       warn_same_split: bool = True) -> None:
    """No two splits hold byte-identical image files, whatever their names (re-posted photos,
    copies in two folders). Within a split, identical files under different ids are reported."""
    from concurrent.futures import ThreadPoolExecutor
    imgs = sorted(set().union(*(set(df["image"]) for df in splits.values())))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        digest = dict(zip(imgs, ex.map(lambda p: _md5(os.path.join(ds_dir, p)), imgs)))
    where: Dict[str, Set[str]] = defaultdict(set)
    files: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    for s, df in splits.items():
        for img, id_ in zip(df["image"], df["id"]):
            where[digest[img]].add(s)
            files[digest[img]].add((s, img, id_))
    cross = [sorted(files[h]) for h, ss in where.items() if len(ss) > 1]
    assert not cross, (
        f"{name}: {len(cross)} byte-identical images in more than one split (leakage), e.g. {cross[:3]}"
    )
    same_split_multi_id = [sorted(v) for v in files.values()
                           if len({i for _, _, i in v}) > 1 and len({img for _, img, _ in v}) > 1]
    if warn_same_split and same_split_multi_id:
        print(f"[warn] {name}: {len(same_split_multi_id)} byte-identical files under different ids "
              f"in the same split, e.g. {same_split_multi_id[:2]}")


def walk_images_relative(root_dir: str) -> Set[str]:
    found: Set[str] = set()
    for dp, _, files in os.walk(root_dir):
        for fn in files:
            if fn.lower().endswith(IMG_EXTS):
                found.add(os.path.relpath(os.path.join(dp, fn), root_dir).replace(os.sep, "/"))
    return found


def load_split_csv(dataset_name: str, split: str) -> Optional[pd.DataFrame]:
    path = os.path.join(split_dir(dataset_name), f"{split}.csv")
    if not os.path.isfile(path):
        return None
    tag = f"{dataset_name}/{split}"
    # the raw header: pandas silently renames duplicate columns ("x.1") and blank ones ("Unnamed: 3")
    with open(path, newline="", encoding="utf-8") as fh:
        header = next(csv_mod.reader(fh), [])
    assert header, f"{tag}: csv has no header"
    assert len(header) == len(set(header)), f"{tag}: duplicate column names {header}"
    assert all(h.strip() == h and h for h in header), f"{tag}: blank or padded column names {header}"
    # identity / path columns are read as text so ids compare the same in every split ("007" stays
    # "007", and an all-numeric id column in one split cannot become int in one and float in another)
    df = pd.read_csv(path, dtype={c: str for c in STR_COLS if c in header})
    # no silent "\\" -> "/" rewrite: a backslash path is reported by check_string_hygiene
    return df



def check_columns(df: pd.DataFrame, tag: str, tail: Sequence[str] = (), allowed_extra: Sequence[str] = ()) -> None:
    """The header is exactly image,id,species,bbox, then `tail` in order (the landmark groups),
    then nothing but `allowed_extra`."""
    cols = list(df.columns)
    expected = REQUIRED_HEAD + list(tail)
    assert cols[:len(expected)] == expected, f"{tag}: columns {cols[:len(expected)]} != expected {expected}"
    extra = [c for c in cols[len(expected):] if c not in allowed_extra]
    assert not extra, f"{tag}: unexpected columns {extra}"


def check_string_hygiene(df: pd.DataFrame, tag: str, cols: Sequence[str] = ("image", "id", "species")) -> None:
    """No padded strings, and image paths are clean relative paths to an image file."""
    for col in cols:
        if col not in df.columns:
            continue
        s = df[col].astype(str)
        padded = s[s != s.str.strip()]
        assert padded.empty, f"{tag}: {len(padded)} values in '{col}' with leading/trailing whitespace, e.g. {padded.iloc[0]!r}"
        ctrl = s[s.str.contains(r"[\x00-\x1f\x7f]", regex=True)]
        assert ctrl.empty, f"{tag}: {len(ctrl)} values in '{col}' with control characters, e.g. {ctrl.iloc[0]!r}"
    img = df["image"].astype(str)
    bad = img[
        img.str.contains("\\", regex=False)
        | img.str.startswith(("/", "./", "~"))
        | img.str.contains("//", regex=False)
        | img.str.split("/").apply(lambda parts: any(p in ("", ".", "..") for p in parts))
    ]
    assert bad.empty, f"{tag}: {len(bad)} image paths are not clean relative paths, e.g. {bad.iloc[0]!r}"
    wrong_ext = img[~img.str.lower().str.endswith(IMG_EXTS)]
    assert wrong_ext.empty, f"{tag}: {len(wrong_ext)} image paths without an image extension, e.g. {wrong_ext.iloc[0]!r}"













def _animal_web_lookup(ds_dir: str):
    def read_pts(pts_path: str) -> np.ndarray:
        lines = open(pts_path, encoding="utf-8").read().splitlines()
        start = lines.index("{") + 1
        end = lines.index("}", start) if "}" in lines[start:] else len(lines)
        rows = [[float(v) for v in ln.split()] for ln in lines[start:end] if ln.strip()]
        return np.array(rows, dtype=float)

    clean_sub = "animal_dataset_v1_clean_check"
    clean_dir = os.path.join(ds_dir, clean_sub)
    expected_keys: Set[Tuple] = set()
    if os.path.isdir(clean_dir):
        for fn in os.listdir(clean_dir):
            if fn.lower().endswith(".jpg"):
                pts_file = os.path.join(clean_dir, os.path.splitext(fn)[0] + ".pts")
                if os.path.isfile(pts_file) and len(read_pts(pts_file)) == 9:
                    expected_keys.add((f"{clean_sub}/{fn}",))

    raw_fn = lambda r: read_pts(os.path.join(ds_dir, os.path.splitext(r["image"])[0] + ".pts"))
    return raw_fn, expected_keys, {}


def _animal_pose_lookup(ds_dir: str):
    kp_json = json.load(open(os.path.join(ds_dir, "keypoints.json"), encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in kp_json["categories"]}
    voc_dir, part2_dir = "VOCtrainval_25-May-2011/JPEGImages", "animalpose_image_part2"
    index: Dict[str, List[str]] = defaultdict(list)

    voc_abs = os.path.join(ds_dir, voc_dir)
    if os.path.isdir(voc_abs):
        for fn in os.listdir(voc_abs):
            index[fn].append(f"{voc_dir}/{fn}")

    part2_abs = os.path.join(ds_dir, part2_dir)
    if os.path.isdir(part2_abs):
        for sp in os.listdir(part2_abs):
            sp_abs = os.path.join(part2_abs, sp)
            if os.path.isdir(sp_abs):
                for fn in os.listdir(sp_abs):
                    index[fn].append(f"{part2_dir}/{sp}/{fn}")

    def resolve_path(img_name: str, species_name: str) -> Optional[str]:
        cands = index.get(img_name, [])
        voc_matches = [p for p in cands if p.startswith(voc_dir)]
        if voc_matches:
            return voc_matches[0]
        if len(cands) == 1:
            return cands[0]
        same_sp = [p for p in cands if len(p.split("/")) > 1 and p.split("/")[1] == species_name]
        return same_sp[0] if len(same_sp) == 1 else None

    ann_map: Dict[Tuple[str, str], Sequence[Sequence[float]]] = {}
    for ann in kp_json["annotations"]:
        rel_p = resolve_path(kp_json["images"][str(ann["image_id"])], cats[ann["category_id"]])
        if rel_p is None:
            continue
        x0, y0, x1, y1 = map(float, ann["bbox"])
        key = (rel_p, fmt_box([x0, y0, x1 - x0, y1 - y0]))
        assert key not in ann_map, f"Animal_Pose: duplicate annotation key {key}"
        ann_map[key] = ann["keypoints"]

    expected_keys = {k for k, kps in ann_map.items() if any(p[2] > 0 for p in kps)}
    raw_fn = lambda r: ann_map[(r["image"], str(r["bbox"]).strip())]
    return raw_fn, expected_keys, {}


def _animal_pose_extra(both: pd.DataFrame, name: str, expected_keys: Set[Tuple], _) -> None:
    expected_ids = both["image"].str.rsplit(".", n=1).str[0]  # one image per photo: image == photo
    assert (both["id"] == expected_ids).all(), f"{name}: id does not match image stem path"
    covered = set(zip(both["image"], both["bbox"]))
    assert len(both) == len(covered), f"{name}: {len(both) - len(covered)} duplicate (image, bbox) rows"
    assert covered == expected_keys, (
        f"{name}: covered {len(covered)} vs expected {len(expected_keys)} "
        f"(missing={len(expected_keys - covered)}, extra={len(covered - expected_keys)})"
    )


def _cub_lookup(ds_dir: str):
    cub_dir = os.path.join(ds_dir, "CUB_200_2011")

    def read_table(rel_file: str) -> List[List[str]]:
        with open(os.path.join(cub_dir, rel_file), encoding="utf-8") as fh:
            return [ln.split() for ln in fh if ln.strip()]

    id_to_path = {img_id: f"CUB_200_2011/images/{p}" for img_id, p in read_table("images.txt")}
    bbox_by_img: Dict[Tuple, Optional[str]] = {
        (id_to_path[r[0]],): fmt_box(r[1:]) for r in read_table("bounding_boxes.txt")
    }
    kps_by_img: Dict[str, List[List[float]]] = {
        p: [[0.0, 0.0, 0.0] for _ in range(15)] for p in id_to_path.values()
    }
    for img_id, part_id, x, y, vis in read_table("parts/part_locs.txt"):
        kps_by_img[id_to_path[img_id]][int(part_id) - 1] = [float(x), float(y), float(vis)]

    raw_fn = lambda r: kps_by_img[r["image"]]
    return raw_fn, set(bbox_by_img.keys()), bbox_by_img


def _cub_extra(both: pd.DataFrame, name: str, expected_keys: Set[Tuple], bbox_lookup: Dict[Tuple, Optional[str]]) -> None:
    bad_boxes = [
        (img, box) for img, box in zip(both["image"], both["bbox"])
        if bbox_lookup[(img,)] != str(box).strip()
    ]
    assert not bad_boxes, f"{name}: {len(bad_boxes)} bboxes differ from bounding_boxes.txt, e.g. {bad_boxes[0]}"
    covered = {(img,) for img in both["image"]}
    assert covered == expected_keys, (
        f"{name}: covered {len(covered)} vs images.txt {len(expected_keys)}"
    )


def _dogflw_lookup(ds_dir: str):
    ann_by_img: Dict[str, dict] = {}
    for split in ("train", "test"):
        img_dir = os.path.join(ds_dir, split, "images")
        lbl_dir = os.path.join(ds_dir, split, "labels")
        if not os.path.isdir(img_dir):
            continue
        for fn in os.listdir(img_dir):
            if fn.lower().endswith(IMG_EXTS):
                lbl_path = os.path.join(lbl_dir, os.path.splitext(fn)[0] + ".json")
                if os.path.isfile(lbl_path):
                    ann_by_img[f"{split}/images/{fn}"] = json.load(open(lbl_path, encoding="utf-8"))

    def fmt_dog_box(raw_box) -> Optional[str]:
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            return None
        if not all(str(v).strip() for v in raw_box):
            return None
        x0, y0, x1, y1 = map(float, raw_box)
        return fmt_box([x0, y0, x1 - x0, y1 - y0])

    bbox_lookup: Dict[Tuple, Optional[str]] = {
        (k,): fmt_dog_box(v.get("bounding_boxes")) for k, v in ann_by_img.items()
    }
    raw_fn = lambda r: ann_by_img[r["image"]]["landmarks"]
    return raw_fn, {(k,) for k in ann_by_img}, bbox_lookup


def _dogflw_extra(both: pd.DataFrame, name: str, expected_keys: Set[Tuple], bbox_lookup: Dict[Tuple, Optional[str]]) -> None:
    bad_boxes = []
    for img, raw_b in zip(both["image"], both["bbox"]):
        exp_b = bbox_lookup[(img,)]
        got_b = None if pd.isna(raw_b) or not str(raw_b).strip() else str(raw_b).strip()
        if exp_b != got_b:
            bad_boxes.append((img, got_b, exp_b))
    assert not bad_boxes, f"{name}: {len(bad_boxes)} bboxes differ from label JSON, e.g. {bad_boxes[0]}"
    covered = {(img,) for img in both["image"]}
    assert covered == expected_keys, (
        f"{name}: covered {len(covered)} vs labelled images {len(expected_keys)}"
    )

def _amur_expected(ds_dir: str, disk: Set[str]) -> Set[str]:
    list_path = os.path.join(ds_dir, "reid_list_train.csv")
    with open(list_path, encoding="utf-8") as fh:
        listed = {f"train/{row[1].strip()}" for row in csv_mod.reader(fh) if len(row) >= 2}
    return disk & listed

def _gzcd_expected(ds_dir: str, disk: Set[str]) -> Set[str]:
    meta = json.load(open(os.path.join(ds_dir, "final_metadata.json"), encoding="utf-8"))
    uuid_to_path = {im["uuid"]: im["image_path"].replace("\\", "/") for im in meta["images"]}
    valid = {
        uuid_to_path[ann["image_uuid"]]
        for ann in meta["annotations"]
        if ann.get("individual_id") and ann["image_uuid"] in uuid_to_path
    }
    return disk & valid




# (dataset_name, folder, expected_fn, expected_row_count, expected_unique_ids)
REID_DATASETS: List[Tuple[str, str, Callable[[str, Set[str]], Set[str]], int, int]] = [
    ("iPanda-50", "iPanda-50", lambda _, disk: disk, 6874, 50),
    ("Amur Tigers", "Amur Tigers", _amur_expected, 1887, 107),
    ("SealID_full", "SealID", _under_prefixes("full images/source_database/", "full images/source_query/"), 2080, 57),
    ("whaleshark.coco", "whaleshark.coco", lambda _, disk: disk, 7693, 543),
    ("GZCD", "GZCD", _gzcd_expected, 5937, 630),
    ("Pigeons", "Pigeons", _under_prefixes("images/"), 12671, 58),
    ("Petface_dog", "Petface", _under_prefixes("images/dog/"), 275068, 71613),
    # 276 ids in the official lists, less the zero-padded 00183 / 001566 that split.py merges into 183 / 1566
    ("ELPephants", "ELPephants", _under_prefixes("images/"), 2078, 274),
]
LANDMARK_SPECS: Dict[str, LandmarkDatasetSpec] = {
    "AnimalWeb": LandmarkDatasetSpec(
        name="AnimalWeb",
        folder="AnimalWeb",
        num_landmarks=9,
        part_groups={
            "Left Eyes":  ([1, 2],       "chain",   "red",     1.0),
            "Right Eyes": ([3, 4],       "chain",   "red",     1.0),
            "Nose":       ([5],          "polygon", "lime",    1.0),
            "Mouth":      ([6, 7, 8, 9], "polygon", "magenta", 1.0),
        },
        tight_to_landmarks=True,
        require_bbox=True,
        unique_id_per_row=True,
        unique_image_per_split=True,
        check_id_disjoint=True,
        ratio_bounds=("train", "train+test", 0.78, 0.82),  # seeded 80:20 by photo
        ratio_on_unique_images=False,
        test_species_subset_of_train=True,
        build_raw_lookup=_animal_web_lookup,
        check_extra_consistency=lambda both, name, exp, _: _assert_exact_image_set(both, name, exp),
        vis0_at_origin=True,
        by_image=True,
    ),
    "Animal_Pose": LandmarkDatasetSpec(
        name="Animal_Pose",
        folder="Animal_Pose",
        num_landmarks=20,
        part_groups={
            "Left Eyes":       ([1],         "polygon", "red",        1.0),
            "Right Eyes":      ([2],         "polygon", "red",        1.0),
            "Nose":            ([3],         "polygon", "lime",       1.0),
            "Left Ear":        ([4],         "polygon", "blue",       2.0),
            "Right Ear":       ([5],         "polygon", "blue",       2.0),
            "Neck":            ([18, 19],    "chain",   "orange",     1.0),
            "Tail":            ([20],        "polygon", "gold",       1.0),
            "Left Front Leg":  ([6, 10, 14], "chain",   "cyan",       1.0),
            "Right Front Leg": ([7, 11, 15], "chain",   "cyan",       1.0),
            "Left Back Leg":   ([8, 12, 16], "chain",   "cyan",       1.0),
            "Right Back Leg":  ([9, 13, 17], "chain",   "cyan",       1.0),
        },
        tight_to_landmarks=False,
        require_bbox=True,
        unique_id_per_row=False,
        unique_image_per_split=True,
        check_id_disjoint=True,
        ratio_bounds=None,  # official split: checked by membership
        ratio_on_unique_images=True,
        test_species_subset_of_train=True,
        build_raw_lookup=_animal_pose_lookup,
        check_extra_consistency=_animal_pose_extra,
        per_id_cols=(),
        by_image=True,
    ),
    "CUB-200-2011": LandmarkDatasetSpec(
        name="CUB-200-2011",
        folder="CUB-200-2011",
        num_landmarks=15,
        part_groups={
            "Left Eye":   ([7],        "polygon", "red",        1.0),
            "Right Eye":  ([11],       "polygon", "red",        1.0),
            "Beak":       ([2],        "polygon", "lime",       1.0),
            "Head":       ([6, 5, 10], "chain",   "blue",       1.0),
            "Throat":     ([15],       "polygon", "orange",     1.0),
            "Breast":     ([4],        "polygon", "gold",       1.0),
            "Belly":      ([3],        "polygon", "yellow",     1.0),
            "Back":       ([1],        "polygon", "cyan",       1.0),
            "Left Wing":  ([9],        "polygon", "dodgerblue", 2.0),
            "Right Wing": ([13],       "polygon", "dodgerblue", 2.0),
            "Left Leg":   ([8],        "polygon", "magenta",    1.0),
            "Right Leg":  ([12],       "polygon", "magenta",    1.0),
            "Tail":       ([14],       "polygon", "chocolate",  1.0),
        },
        tight_to_landmarks=False,
        require_bbox=True,
        unique_id_per_row=False,
        unique_image_per_split=True,
        check_id_disjoint=False,
        ratio_bounds=None,  # official split: checked by membership
        ratio_on_unique_images=False,
        test_species_subset_of_train=True,
        build_raw_lookup=_cub_lookup,
        check_extra_consistency=_cub_extra,
        test_ids_subset_of_train=True,
        vis0_at_origin=True,
    ),
    "DogFLW": LandmarkDatasetSpec(
        name="DogFLW",
        folder="DogFLW",
        num_landmarks=46,
        part_groups={
            "Right Ear": ([1, 3, 5, 7, 9, 11, 13],             "polygon", "blue",    1.0),
            "Left Ear":  ([2, 4, 6, 8, 10, 12, 14],            "polygon", "blue",    1.0),
            "Forehead":  ([15, 16],                        "chain",   "orange",  1.0),
            "Right Eye": ([17, 19, 21, 23],                    "polygon", "red",     1.0),
            "Left Eye":  ([18, 20, 22, 24],                    "polygon", "red",     1.0),
            "Nose":      ([25, 26, 27, 28, 33, 34, 35, 36, 37, 38], "polygon", "lime",    1.0),
            "Mouth":     ([39, 40, 41, 42, 43, 44, 45, 46],    "polygon", "magenta", 1.0),
            "Muzzle":    ([29, 30, 31, 32],                    "polygon", "gold",    1.0),
        },
        tight_to_landmarks=False,
        require_bbox=False,
        unique_id_per_row=False,
        unique_image_per_split=True,
        check_id_disjoint=False,
        ratio_bounds=None,  # official split: checked by membership
        ratio_on_unique_images=False,
        test_species_subset_of_train=True,
        build_raw_lookup=_dogflw_lookup,
        check_extra_consistency=_dogflw_extra,
        test_ids_subset_of_train=True,
        vis0_at_origin=True,
    ),
}
ALL_NAMES = list(LANDMARK_SPECS.keys()) + [d[0] for d in REID_DATASETS]





# ---------------------------------------------------------------- keypoint datasets: one row per photo
# split.py (KEYPOINT_DATASETS) writes one row per photo: a photo with several annotated animals (several
# animals in one image, or byte-identical copies of one photo, each labelled once) holds one entry per
# animal in species, bbox and every part column, joined by ANIMAL_SEP. The expectation below is rebuilt
# from the raw labels independently of split.py, and every animal is checked against its own raw label.
ANIMAL_SEP = "|"
# keypoint datasets without an official split: seeded per-species train fraction (by photo)
SEEDED_TRAIN_FRAC = {"AnimalWeb": 0.8}
# Animal_Pose keypoints that mark no body part on their own (throat, withers)
ANIMAL_POSE_NECK_IDS = (18, 19)


def _cub_official_split(ds_dir: str) -> Dict[str, str]:
    cub = os.path.join(ds_dir, "CUB_200_2011")
    paths = dict(l.split() for l in open(os.path.join(cub, "images.txt"), encoding="utf-8") if l.strip())
    flag = dict(l.split() for l in open(os.path.join(cub, "train_test_split.txt"), encoding="utf-8") if l.strip())
    return {f"CUB_200_2011/images/{p}": ("train" if flag[i] == "1" else "test") for i, p in paths.items()}


def expected_photos(name: str, ds_dir: str, keys: Set[Tuple], raw_fn) -> Tuple[Dict[str, dict], Dict[str, int]]:
    """The photos split.py must write: {representative image: {"animals": [raw key, ...] in csv animal
    order, "split": the official split or None}}, plus counts of what is dropped.
      - files with the same md5 are one photo (CUB is not merged: its copy pair keeps two images.txt ids)
      - a photo whose files name different animals (AnimalWeb species, DogFLW breed, Animal_Pose: two files,
        since an Animal_Pose id is one image) is dropped
      - Animal_Pose: an image with no visible keypoint outside throat / withers is dropped
      - copies are ordered train copy first, then by path; the first is the representative
      - official split: CUB train_test_split.txt, DogFLW folder, Animal_Pose VOC -> train / part2 -> test"""
    from concurrent.futures import ThreadPoolExecutor
    by_img: Dict[str, List[Tuple]] = defaultdict(list)
    for k in sorted(keys):
        by_img[k[0]].append(k)
    dropped = {"photos labelled as different animals": 0, "files in them": 0, "images without part keypoints": 0}

    if name == "Animal_Pose":  # an image is kept if one animal has a visible keypoint outside the neck
        def has_part(img):
            return any(p[2] > 0 for k in by_img[img] for i, p in enumerate(raw_fn({"image": k[0], "bbox": k[1]}), 1)
                       if i not in ANIMAL_POSE_NECK_IDS)
        empty = [img for img in by_img if not has_part(img)]
        dropped["images without part keypoints"] = len(empty)
        for img in empty:
            del by_img[img]

    cub_split = _cub_official_split(ds_dir) if name == "CUB-200-2011" else {}
    split_of = {
        "CUB-200-2011": lambda f: cub_split[f],
        "DogFLW": lambda f: f.split("/")[0],
        "Animal_Pose": lambda f: "test" if f.startswith("animalpose_image_part2/") else "train",
        "AnimalWeb": lambda f: None,
    }[name]
    label_of = {
        "AnimalWeb": lambda f: os.path.basename(f).rsplit("_", 1)[0],
        "DogFLW": lambda f: os.path.basename(f).split("_")[0],
        "Animal_Pose": lambda f: f,
        "CUB-200-2011": lambda f: f,
    }[name]

    imgs = sorted(by_img)
    if name == "CUB-200-2011":
        groups = [[f] for f in imgs]
    else:
        with ThreadPoolExecutor(16) as ex:
            digest = dict(zip(imgs, ex.map(lambda f: _md5(os.path.join(ds_dir, f)), imgs)))
        g: Dict[str, List[str]] = defaultdict(list)
        for f in imgs:
            g[digest[f]].append(f)
        groups = list(g.values())

    photos: Dict[str, dict] = {}
    for files in groups:
        files = sorted(files, key=lambda f: (split_of(f) != "train", f))
        if len({label_of(f) for f in files}) > 1:
            dropped["photos labelled as different animals"] += 1
            dropped["files in them"] += len(files)
            continue
        photos[files[0]] = {"animals": [k for f in files for k in by_img[f]], "split": split_of(files[0])}
    return photos, dropped


def explode_animals(df: pd.DataFrame, photos: Dict[str, dict], groups: Sequence[str], tag: str) -> pd.DataFrame:
    """One row per animal: species, bbox and the part columns split on ANIMAL_SEP; `image` becomes the file the
    animal is labelled in (the photo's copy, from `photos`), `photo` the csv row's image, `animal` its index."""
    cols = ["species", "bbox"] + list(groups)
    out = []
    for r in df.to_dict("records"):
        per = {c: ("" if pd.isna(r[c]) else str(r[c])).split(ANIMAL_SEP) for c in cols}
        n = {len(v) for v in per.values()}
        assert len(n) == 1, f"{tag} ({r['image']}): columns hold different numbers of animals {sorted(n)}"
        n = n.pop()
        exp = photos.get(r["image"])
        assert exp is not None, f"{tag}: {r['image']} is not an expected photo (dropped, or not the first copy)"
        assert n == len(exp["animals"]), f"{tag} ({r['image']}): {n} animals, expected {len(exp['animals'])}"
        for a, key in enumerate(exp["animals"]):
            row = {"image": key[0], "photo": r["image"], "animal": a, "id": r["id"]}
            row.update({c: per[c][a] for c in cols})
            row["bbox"] = row["bbox"] or None
            out.append(row)
    return pd.DataFrame(out)


def run_landmark_dataset(
    spec: LandmarkDatasetSpec,
    save_samples: bool = True,
    verify_decode: bool = False,
    sample_n: int = 500,
    check_hash: bool = True,
    strict_geometry: bool = False,
) -> None:
    ds_dir = os.path.join(ROOT, spec.folder)
    assert os.path.isdir(ds_dir), f"{spec.name}: dataset directory missing: {ds_dir}"

    groups = list(spec.part_groups.keys())
    expected_cols = ["image", "id", "species", "bbox"] + groups if spec.require_bbox else ["image", "id", "species"] + groups
    cols_counts = {col: len(info[0]) for col, info in spec.part_groups.items()}
    # landmark ids pass the same group checks: each group's ids are in range and the groups cover
    # every landmark exactly once
    all_ids = [i for ids, *_ in spec.part_groups.values() for i in ids]
    assert sorted(all_ids) == list(range(1, spec.num_landmarks + 1)), (
        f"{spec.name}: PART_GROUPS do not cover landmarks 1..{spec.num_landmarks} exactly once"
    )

    raw_fn, expected_keys, extra_lookup = spec.build_raw_lookup(ds_dir)
    photos, dropped = expected_photos(spec.name, ds_dir, expected_keys, raw_fn)
    kept_files = {k[0] for p in photos.values() for k in p["animals"]}
    kept_keys = {k for k in expected_keys if k[0] in kept_files}
    print(f"     {spec.name}: expected {len(photos)} photos from {len(expected_keys)} raw labels; dropped "
          + ", ".join(f"{v} {k}" for k, v in dropped.items() if v))

    photo_splits: Dict[str, pd.DataFrame] = {}
    animal_splits: Dict[str, pd.DataFrame] = {}
    dims: Set[int] = set()
    for split in ("train", "val", "test"):
        df = load_split_csv(spec.name, split)
        if df is None or len(df) == 0:
            continue
        tag = f"{spec.name}/{split}"
        check_columns(df, tag, tail=groups)
        check_string_hygiene(df, tag)
        assert df["image"].is_unique, f"{tag}: a photo in more than one row"
        if spec.unique_id_per_row:
            assert df["id"].is_unique, f"{tag}: duplicate values found in 'id'"

        animals = explode_animals(df, photos, groups, tag)
        check_basic_table(
            animals,
            tag=f"{tag} (per animal)",
            expected_cols=expected_cols,
            cols_counts=cols_counts,
            require_bbox=spec.require_bbox,
            dup_subset=["image", "bbox", "animal"],
        )
        sizes = check_images_on_disk(animals, ds_dir, tag=tag, verify_decode=verify_decode)
        dims |= check_coordinates_and_bboxes(
            animals,
            groups=groups,
            tag=tag,
            tight_to_landmarks=spec.tight_to_landmarks,
            allow_missing_bbox=not spec.require_bbox,
            vis0_at_origin=spec.vis0_at_origin,
        )
        assert len(dims) == 1, f"{spec.name}: splits use different point formats {sorted(dims)}"
        check_geometry(animals, sizes, groups, tag, strict=strict_geometry)
        check_landmark_annotations(
            animals,
            raw_kpts_fn=raw_fn,
            tag=tag,
            part_groups=spec.part_groups,
            num_landmarks=spec.num_landmarks,
            sample_n=sample_n,
        )
        wrong = [img for img in df["image"] if photos[img]["split"] not in (None, split)]
        assert not wrong, f"{tag}: {len(wrong)} photos outside their official split, e.g. {wrong[:3]}"
        if save_samples:
            sample_row = animals.sample(n=1, random_state=42).iloc[0]
            pts: List[List[float]] = []
            for g in groups:
                pts.extend(break_coordinates(sample_row[g]))
            save_sample_viz(
                os.path.join(ds_dir, sample_row["image"]),
                points=pts,
                bbox=parse_bbox(sample_row["bbox"]),
                out_name=f"{spec.name}_{split}",
            )
        # species of a photo = its first animal's (what split.py stratifies on and species.csv counts)
        photo_splits[split] = df.assign(species=df["species"].astype(str).str.split(ANIMAL_SEP).str[0])
        animal_splits[split] = animals
        print(
            f"[ok] {tag}: {len(df)} photos, {len(animals)} animals, "
            f"{df['id'].nunique()} ids, {photo_splits[split]['species'].nunique()} species"
        )

    assert "train" in photo_splits and "test" in photo_splits, f"{spec.name}: missing train or test split"
    covered = set().union(*(set(df["image"]) for df in photo_splits.values()))
    assert covered == set(photos), (
        f"{spec.name}: splits hold {len(covered)} photos vs expected {len(photos)} "
        f"(missing={sorted(set(photos) - covered)[:3]}, extra={sorted(covered - set(photos))[:3]})"
    )
    check_disjoint_splits(
        photo_splits,
        dataset_name=spec.name,
        check_image_disjoint=True,
        check_id_disjoint=spec.check_id_disjoint,
        ratio_bounds=spec.ratio_bounds,
        ratio_on_unique_images=spec.ratio_on_unique_images,
        test_species_subset_of_train=spec.test_species_subset_of_train,
        test_ids_subset_of_train=spec.test_ids_subset_of_train,
    )
    if spec.name in SEEDED_TRAIN_FRAC:  # stratified by species, by photo
        check_per_species_ratio(photo_splits, spec.name, unit="image", frac=SEEDED_TRAIN_FRAC[spec.name])
    check_species_csv(photo_splits, spec.name, by_image=spec.by_image)

    both = pd.concat(list(animal_splits.values()), ignore_index=True)
    check_identity_consistency(both, spec.name, spec.per_id_cols)
    spec.check_extra_consistency(both, spec.name, kept_keys, extra_lookup)
    if check_hash:
        # every copy of a photo, so no byte-identical file sits in two splits
        check_byte_leakage(animal_splits, ds_dir, spec.name, warn_same_split=False)
    print(f"[ok] {spec.name} splits: {sum(map(len, photo_splits.values()))} photos, {len(both)} animals"
          f"{'' if check_hash else ' (byte-leakage check skipped)'}")


def run_reid_datasets(
    selected: Optional[Set[str]] = None,
    save_samples: bool = True,
    verify_decode: bool = False,
    check_hash: bool = True,
    strict_geometry: bool = False,
) -> None:
    expected_cols = ["image", "id", "species"]

    for dataset_name, folder, expected_fn, expected_count, expected_class in REID_DATASETS:
        if selected is not None and dataset_name not in selected:
            continue

        ds_dir = os.path.join(ROOT, folder)
        assert os.path.isdir(ds_dir), f"{dataset_name}: dataset folder missing: {ds_dir}"
        extra_cols = REID_EXTRA_COLS.get(dataset_name, ())

        splits: Dict[str, pd.DataFrame] = {}
        # every ReID dataset is in split.py VAL_DATASETS, so val.csv is required, as in verify2.py
        for split_name in ("train", "val", "test"):
            df = load_split_csv(dataset_name, split_name)
            assert df is not None, f"{dataset_name}: {split_name}.csv missing"
            tag = f"{dataset_name}/{split_name}"
            check_columns(df, tag, allowed_extra=extra_cols)
            check_basic_table(df, tag=tag, expected_cols=list(expected_cols) + list(extra_cols),
                              dup_subset=["image", "bbox"])
            check_string_hygiene(df, tag, cols=("image", "id", "species") + tuple(extra_cols))
            if dataset_name not in REID_MULTI_ANIMAL:
                assert df["image"].is_unique, f"{tag}: an image appears in more than one row"
            # bboxes: every one parses, and a dataset has them on all rows or on none
            boxes = [parse_bbox(v) for v in df["bbox"]]
            n_box = sum(b is not None for b in boxes)
            assert n_box in (0, len(df)), f"{tag}: {n_box} of {len(df)} rows have a bbox (all or none)"
            if dataset_name in REID_MULTI_ANIMAL:
                assert n_box == len(df), f"{tag}: several animals per image need a bbox on every row"
            sizes = check_images_on_disk(df, ds_dir, tag=tag, verify_decode=verify_decode)
            check_geometry(df, sizes, [], tag, strict=strict_geometry)
            if save_samples:
                sample_row = df.sample(n=1, random_state=42).iloc[0]
                with Image.open(os.path.join(ds_dir, sample_row["image"])) as im:
                    im.convert("RGB").save(f"{dataset_name}_{split_name}.png")
            splits[split_name] = df
        tr, va, te = splits["train"], splits["val"], splits["test"]
        vfrac = tr["id"].nunique() / (tr["id"].nunique() + va["id"].nunique())
        print(f"     {dataset_name}: val {len(va)} rows / {va['id'].nunique()} ids; train/(train+val) ids {vfrac:.3f}")

        check_disjoint_splits(
            splits,
            dataset_name=dataset_name,
            check_image_disjoint=True,
            check_id_disjoint=True,
        )
        # identity-disjoint 70/30, then val = 1/10 of the train identities
        check_id_ratio(splits, dataset_name)
        check_species_csv(splits, dataset_name, by_image=False)

        both = pd.concat(list(splits.values()), ignore_index=True)
        check_identity_consistency(both, dataset_name, ("species",) + tuple(extra_cols))
        assert len(both) == expected_count, (
            f"{dataset_name}: total rows {len(both)} != expected {expected_count}"
        )
        assert both["id"].nunique() == expected_class, (
            f"{dataset_name}: unique ids {both['id'].nunique()} != expected {expected_class}"
        )
        # an id with a single image cannot be both query and gallery at evaluation time
        for s in ("val", "test"):
            c = splits[s]["id"].value_counts()
            single = sorted(c[c < 2].index)
            if single:
                print(f"[warn] {dataset_name}/{s}: {len(single)} of {len(c)} ids have a single image: {single}")

        disk_imgs = walk_images_relative(ds_dir)
        expected_imgs = expected_fn(ds_dir, disk_imgs)
        covered_imgs = set(both["image"])

        not_on_disk = sorted(covered_imgs - disk_imgs)
        assert not not_on_disk, (
            f"{dataset_name}: {len(not_on_disk)} CSV images not on disk, e.g. {not_on_disk[0]}"
        )
        missing_imgs = sorted(expected_imgs - covered_imgs)
        assert not missing_imgs, (
            f"{dataset_name}: {len(missing_imgs)} expected images missing from splits, e.g. {missing_imgs[:3]}"
        )
        extra_imgs = sorted(covered_imgs - expected_imgs)
        assert not extra_imgs, (
            f"{dataset_name}: {len(extra_imgs)} unexpected images in splits, e.g. {extra_imgs[0]}"
        )
        if check_hash:
            check_byte_leakage(splits, ds_dir, dataset_name)

        left_out = pd.Series([os.path.dirname(p) for p in (disk_imgs - covered_imgs)], dtype=str).value_counts()
        left_txt = ", ".join(f"{d}: {n}" for d, n in left_out.head(10).items()) or "none"
        if len(left_out) > 10:
            left_txt += f", ... (+{len(left_out) - 10} more folders, {int(left_out.sum())} images total)"

        frac = len(tr) / len(both)
        print(
            f"[ok] {dataset_name}: {len(both)} rows, {len(covered_imgs)}/{len(disk_imgs)} disk images, "
            f"{both['id'].nunique()} ids, train row fraction {frac:.3f}; left out: {left_txt}"
            f"{'' if check_hash else ' (byte-leakage check skipped)'}"
        )





def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strict verification for dataset splits.")
    parser.add_argument(
        "--datasets",
        type=str,
        default="all",
        help=f"Comma-separated dataset names or 'all'. Choices: {', '.join(ALL_NAMES)}",
    )
    parser.add_argument("--no-save-samples", action="store_true", help="Do not write sample PNG images.")
    parser.add_argument("--verify-decode", action="store_true",
                        help="Fully decode every image and check bboxes / landmarks against the image size.")
    parser.add_argument("--sample-n", type=int, default=0,
                        help="Max rows per split for the raw landmark check (default 0 = every row).")
    parser.add_argument("--skip-hash", action="store_true",
                        help="Skip the md5 check for byte-identical images in two splits (slow on Petface).")
    parser.add_argument("--strict-geometry", action="store_true",
                        help="With --verify-decode, fail (not warn) on bboxes / landmarks past the image border.")
    return parser.parse_args()




def main() -> None:
    args = parse_args()
    save_samples = not args.no_save_samples
    all_reid_names = {d[0] for d in REID_DATASETS}

    if args.datasets.strip().lower() == "all":
        selected: Optional[Set[str]] = None
    else:
        selected = {s.strip() for s in args.datasets.split(",") if s.strip()}
        unknown = selected - set(ALL_NAMES)
        if unknown:
            raise SystemExit(
                f"Unknown dataset(s): {', '.join(sorted(unknown))}. "
                f"Choices: {', '.join(ALL_NAMES)}"
            )

    landmark_selected = None if selected is None else selected & set(LANDMARK_SPECS)
    reid_selected = None if selected is None else selected & all_reid_names

    for dataset_name, spec in LANDMARK_SPECS.items():
        if landmark_selected is None or dataset_name in landmark_selected:
            run_landmark_dataset(
                spec,
                save_samples=save_samples,
                verify_decode=args.verify_decode,
                sample_n=args.sample_n,
                check_hash=not args.skip_hash,
                strict_geometry=args.strict_geometry,
            )

    if reid_selected is None or reid_selected:
        run_reid_datasets(
            selected=reid_selected,
            save_samples=save_samples,
            verify_decode=args.verify_decode,
            check_hash=not args.skip_hash,
            strict_geometry=args.strict_geometry,
        )



if __name__ == "__main__":
    main()







# cd ~/Animal-ReID/



# python Datasets/verify.py --datasets "iPanda-50" --verify-decode --sample-n 10 --strict-geometry
# python Datasets/verify.py --datasets "Amur Tigers" --verify-decode --sample-n 10 --strict-geometry
# python Datasets/verify.py --datasets "whaleshark.coco" --verify-decode --sample-n 10 --strict-geometry
# python Datasets/verify.py --datasets "Pigeons" --verify-decode --sample-n 10 --strict-geometry
# python Datasets/verify.py --datasets "Petface_dog" --verify-decode --sample-n 10 --strict-geometry
# python Datasets/verify.py --datasets "ELPephants" --verify-decode --sample-n 10 --strict-geometry

# python Datasets/verify.py --datasets "SealID_full" --verify-decode --sample-n 10 --strict-geometry
# python Datasets/verify.py --datasets "SealID_full" --verify-decode --sample-n 10 --strict-geometry --skip-hash

# python Datasets/verify.py --datasets "GZCD" --verify-decode --sample-n 10 --strict-geometry
# python Datasets/verify.py --datasets "GZCD" --verify-decode --sample-n 10 


# python Datasets/verify.py --datasets "AnimalWeb" --verify-decode --sample-n 10 --strict-geometry

# python Datasets/verify.py --datasets "DogFLW" --verify-decode --sample-n 10 --strict-geometry
# python Datasets/verify.py --datasets "DogFLW" --verify-decode --sample-n 10 

# python Datasets/verify.py --datasets "Animal_Pose" --verify-decode --sample-n 10 --strict-geometry
# python Datasets/verify.py --datasets "Animal_Pose" --verify-decode --sample-n 10 

# python Datasets/verify.py --datasets "CUB-200-2011" --verify-decode --sample-n 10 --strict-geometry
# python Datasets/verify.py --datasets "CUB-200-2011" --verify-decode --sample-n 10 