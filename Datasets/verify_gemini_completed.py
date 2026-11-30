import argparse
import csv as csv_mod
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, UnidentifiedImageError

ROOT = "/data/priyank/synthetic/Animals"
DATASETS_ROOT = "Datasets"
IMG_EXTS = (".jpg", ".jpeg", ".png")


def fmt_box(bbox: Sequence[float]) -> str:
    """x,y,w,h as split.py writes it: up to 2 decimals, trailing zeros dropped."""
    return ",".join(f"{round(float(v), 2) + 0.0:.2f}".rstrip("0").rstrip(".") for v in bbox)


def break_coordinates(raw_pts: str) -> List[List[float]]:
    if not isinstance(raw_pts, str) or not raw_pts.strip():
        raise ValueError(f"Empty or non-string coordinate field: {raw_pts!r}")
    out: List[List[float]] = []
    for item in raw_pts.split(";"):
        parts = [c.strip() for c in item.split(",")]
        if not parts or any(c == "" for c in parts):
            raise ValueError(f"Malformed coordinate token in {raw_pts!r}")
        out.append([float(c) for c in parts])
    return out


def parse_bbox(val) -> Optional[Tuple[float, float, float, float]]:
    if val is None or (isinstance(val, float) and math.isnan(val)) or pd.isna(val):
        return None
    s = str(val).strip()
    if not s:
        return None
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 4:
        raise AssertionError(f"BBox must have 4 comma-separated values, got {val!r}")
    bx, by, bw, bh = (float(x) for x in parts)
    for coord in (bx, by, bw, bh):
        assert math.isfinite(coord), f"Non-finite bbox component in {val!r}"
    assert bw >= 0 and bh >= 0, f"Negative bbox width/height in {val!r}"
    return (bx, by, bw, bh)


def save_sample_viz(
    img_path: str,
    points: List[List[float]],
    bbox: Optional[Tuple[float, float, float, float]] = None,
    out_name: str = "temp",
    radius: int = 4,
) -> None:
    with Image.open(img_path) as im:
        img = im.convert("RGB")
    w, h = img.size
    outside = [
        p for p in points
        if not (len(p) >= 3 and p[2] == 0)
        and not (-2 <= p[0] <= w + 2 and -2 <= p[1] <= h + 2)
    ]
    if outside:
        print(f"[warn] {out_name}: {len(outside)} landmarks outside {w}x{h} in {img_path}: {outside[:5]}")

    draw = ImageDraw.Draw(img)
    for pt in points:
        if len(pt) < 2:
            continue
        x, y = pt[0], pt[1]
        vis = pt[2] if len(pt) > 2 else 1
        if vis == 0 and x == 0 and y == 0:
            continue
        assert math.isfinite(x) and math.isfinite(y), f"Non-finite point {pt} in {out_name}"
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="red", outline="white")

    if bbox is not None:
        bx, by, bw, bh = bbox
        assert bw > 0 and bh > 0, f"Zero-area bbox {bbox} in {out_name}"
        draw.rectangle((bx, by, bx + bw, by + bh), outline="yellow", width=2)
        crop_box = (
            max(0, int(math.floor(bx - radius))),
            max(0, int(math.floor(by - radius))),
            min(w, int(math.ceil(bx + bw + radius))),
            min(h, int(math.ceil(by + bh + radius))),
        )
        if crop_box[2] > crop_box[0] and crop_box[3] > crop_box[1]:
            img = img.crop(crop_box)

    img.save(f"{out_name}.png")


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
) -> None:
    missing: List[str] = []
    corrupt: List[str] = []
    for rel_path in df["image"]:
        full_path = os.path.join(base_dir, rel_path)
        if not os.path.isfile(full_path):
            missing.append(rel_path)
            continue
        if verify_decode:
            try:
                with Image.open(full_path) as im:
                    im.verify()
                with Image.open(full_path) as im:
                    w, h = im.size
                    assert w > 0 and h > 0
            except (OSError, UnidentifiedImageError, AssertionError) as exc:
                corrupt.append(f"{rel_path} ({exc})")

    assert not missing, f"{tag}: {len(missing)} missing images on disk, e.g. {missing[0]}"
    assert not corrupt, f"{tag}: {len(corrupt)} corrupt/unreadable images, e.g. {corrupt[0]}"


def check_coordinates_and_bboxes(
    df: pd.DataFrame,
    groups: Sequence[str],
    tag: str,
    tight_to_landmarks: bool = False,
    allow_missing_bbox: bool = True,
) -> None:
    for idx, r in df.iterrows():
        pts: List[List[float]] = []
        for g in groups:
            for p in break_coordinates(r[g]):
                assert len(p) in (2, 3), f"{tag}/{g} row {idx}: point {p} must have 2 or 3 coords"
                assert all(math.isfinite(c) for c in p), f"{tag}/{g} row {idx}: non-finite point {p}"
                if len(p) == 3:
                    assert p[2] in (0.0, 1.0), f"{tag}/{g} row {idx}: invalid visibility flag {p[2]} in {p}"
                pts.append(p)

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


def check_landmark_annotations(
    df: pd.DataFrame,
    raw_kpts_fn: Callable[[pd.Series], Sequence[Sequence[float]]],
    tag: str,
    part_groups: Dict[str, Tuple[List[int], str, str, float]],
    num_landmarks: int,
    sample_n: int = 500,
    seed: int = 0,
) -> None:
    sample_df = df if len(df) <= sample_n else df.sample(n=sample_n, random_state=seed)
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
                    assert p[:2] == [0.0, 0.0], (
                        f"{tag}/{g} ({r.image}) pt {pt_id}: NaN raw expected [0,0], got {p[:2]}"
                    )
                    if len(p) > 2:
                        assert p[2] == 0.0, f"{tag}/{g} ({r.image}) pt {pt_id}: NaN raw expected vis=0, got {p[2]}"
                    continue

                assert abs(p[0] - rx) < 0.01 and abs(p[1] - ry) < 0.01, (
                    f"{tag}/{g} ({r.image}) pt {pt_id}: CSV {p[:2]} != raw {[rx, ry]}"
                )
                if len(p) > 2 and len(k) > 2:
                    assert int(p[2]) == int(k[2]), (
                        f"{tag}/{g} ({r.image}) pt {pt_id}: vis CSV {int(p[2])} != raw {int(k[2])}"
                    )


def check_disjoint_splits(
    splits: Dict[str, pd.DataFrame],
    dataset_name: str,
    check_image_disjoint: bool = True,
    check_id_disjoint: bool = False,
    ratio_bounds: Optional[Tuple[str, str, float, float]] = None,
    ratio_on_unique_images: bool = False,
    test_species_subset_of_train: bool = False,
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


def walk_images_relative(root_dir: str) -> Set[str]:
    found: Set[str] = set()
    for dp, _, files in os.walk(root_dir):
        for fn in files:
            if fn.lower().endswith(IMG_EXTS):
                found.add(os.path.relpath(os.path.join(dp, fn), root_dir).replace(os.sep, "/"))
    return found


def load_split_csv(dataset_name: str, split: str) -> Optional[pd.DataFrame]:
    path = os.path.join(DATASETS_ROOT, dataset_name, f"{split}.csv")
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    if "image" in df.columns:
        df["image"] = df["image"].astype(str).str.replace("\\", "/", regex=False)
    return df


@dataclass
class LandmarkDatasetSpec:
    name: str
    folder: str
    num_landmarks: int
    part_groups: Dict[str, Tuple[List[int], str, str, float]]
    tight_to_landmarks: bool
    require_bbox: bool
    unique_id_per_row: bool
    unique_image_per_split: bool
    check_id_disjoint: bool
    ratio_bounds: Optional[Tuple[str, str, float, float]]
    ratio_on_unique_images: bool
    test_species_subset_of_train: bool
    build_raw_lookup: Callable[[str], Tuple[Callable[[pd.Series], Sequence[Sequence[float]]], Set[Tuple], Dict[Tuple, Optional[str]]]]
    check_extra_consistency: Callable[[pd.DataFrame, str, Set[Tuple], Dict[Tuple, Optional[str]]], None]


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
    expected_ids = both["image"].str.rsplit(".", n=1).str[0]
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
        require_bbox=False,
        unique_id_per_row=True,
        unique_image_per_split=True,
        check_id_disjoint=False,
        ratio_bounds=("train", "train+test", 0.68, 0.72),
        ratio_on_unique_images=False,
        test_species_subset_of_train=True,
        build_raw_lookup=_animal_web_lookup,
        check_extra_consistency=lambda both, name, exp, _: _assert_exact_image_set(both, name, exp),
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
        unique_image_per_split=False,
        check_id_disjoint=False,
        ratio_bounds=("train", "train+test", 0.68, 0.72),
        ratio_on_unique_images=True,
        test_species_subset_of_train=True,
        build_raw_lookup=_animal_pose_lookup,
        check_extra_consistency=_animal_pose_extra,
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
        ratio_bounds=("train", "train+test", 0.68, 0.72),
        ratio_on_unique_images=False,
        test_species_subset_of_train=True,
        build_raw_lookup=_cub_lookup,
        check_extra_consistency=_cub_extra,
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
        ratio_bounds=("train", "train+test", 0.68, 0.72),
        ratio_on_unique_images=False,
        test_species_subset_of_train=True,
        build_raw_lookup=_dogflw_lookup,
        check_extra_consistency=_dogflw_extra,
    ),
}


def _assert_exact_image_set(both: pd.DataFrame, name: str, expected_keys: Set[Tuple]) -> None:
    covered = {(img,) for img in both["image"]}
    assert covered == expected_keys, (
        f"{name}: splits cover {len(covered)} images vs expected {len(expected_keys)} "
        f"(missing={len(expected_keys - covered)}, extra={len(covered - expected_keys)})"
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


def _under_prefixes(*prefixes: str) -> Callable[[str, Set[str]], Set[str]]:
    return lambda _, disk: {p for p in disk if p.startswith(prefixes)}


# (dataset_name, folder, expected_fn, expected_row_count, expected_unique_ids)
REID_DATASETS: List[Tuple[str, str, Callable[[str, Set[str]], Set[str]], int, int]] = [
    ("iPanda-50", "iPanda-50", lambda _, disk: disk, 6874, 50),
    ("Amur Tigers", "Amur Tigers", _amur_expected, 1887, 107),
    ("SealID_full", "SealID", _under_prefixes("full images/source_database/", "full images/source_query/"), 2080, 57),
    ("whaleshark.coco", "whaleshark.coco", lambda _, disk: disk, 7693, 543),
    ("GZCD", "GZCD", _gzcd_expected, 5937, 630),
    ("Pigeons", "Pigeons", _under_prefixes("images/"), 12671, 58),
    ("Petface_dog", "Petface", _under_prefixes("images/dog/"), 275068, 71613),
]


def run_landmark_dataset(
    spec: LandmarkDatasetSpec,
    save_samples: bool = True,
    verify_decode: bool = False,
    sample_n: int = 500,
) -> None:
    ds_dir = os.path.join(ROOT, spec.folder)
    assert os.path.isdir(ds_dir), f"{spec.name}: dataset directory missing: {ds_dir}"

    groups = list(spec.part_groups.keys())
    expected_cols = ["image", "id", "species", "bbox"] + groups if spec.require_bbox else ["image", "id", "species"] + groups
    cols_counts = {col: len(info[0]) for col, info in spec.part_groups.items()}
    unique_cols = ["image", "id"] if spec.unique_id_per_row else (["image"] if spec.unique_image_per_split else [])

    raw_fn, expected_keys, extra_lookup = spec.build_raw_lookup(ds_dir)

    loaded_splits: Dict[str, pd.DataFrame] = {}
    for split in ("train", "val", "test"):
        df = load_split_csv(spec.name, split)
        if df is None or len(df) == 0:
            continue
        tag = f"{spec.name}/{split}"
        check_basic_table(
            df,
            tag=tag,
            expected_cols=expected_cols,
            cols_counts=cols_counts,
            unique_cols=unique_cols,
            require_bbox=spec.require_bbox,
        )
        check_images_on_disk(df, ds_dir, tag=tag, verify_decode=verify_decode)
        check_coordinates_and_bboxes(
            df,
            groups=groups,
            tag=tag,
            tight_to_landmarks=spec.tight_to_landmarks,
            allow_missing_bbox=not spec.require_bbox,
        )
        check_landmark_annotations(
            df,
            raw_kpts_fn=raw_fn,
            tag=tag,
            part_groups=spec.part_groups,
            num_landmarks=spec.num_landmarks,
            sample_n=sample_n,
        )
        if save_samples:
            sample_row = df.sample(n=1, random_state=42).iloc[0]
            pts: List[List[float]] = []
            for g in groups:
                pts.extend(break_coordinates(sample_row[g]))
            bbox = parse_bbox(sample_row["bbox"]) if "bbox" in sample_row else None
            save_sample_viz(
                os.path.join(ds_dir, sample_row["image"]),
                points=pts,
                bbox=bbox,
                out_name=f"{spec.name}_{split}",
            )
        loaded_splits[split] = df
        print(
            f"[ok] {tag}: {len(df)} rows, {df['image'].nunique()} images, "
            f"{df['id'].nunique()} ids, {df['species'].nunique()} species"
        )

    assert "train" in loaded_splits and "test" in loaded_splits, f"{spec.name}: missing train or test split"
    check_disjoint_splits(
        loaded_splits,
        dataset_name=spec.name,
        # Every original landmark verifier requires train/test image disjointness.
        # Animal_Pose allows repeated image rows within a split, not across splits.
        check_image_disjoint=True,
        check_id_disjoint=spec.check_id_disjoint,
        ratio_bounds=spec.ratio_bounds,
        ratio_on_unique_images=spec.ratio_on_unique_images,
        test_species_subset_of_train=spec.test_species_subset_of_train,
    )

    both = pd.concat(list(loaded_splits.values()), ignore_index=True)
    spec.check_extra_consistency(both, spec.name, expected_keys, extra_lookup)


def run_reid_datasets(
    selected: Optional[Set[str]] = None,
    save_samples: bool = True,
    verify_decode: bool = False,
) -> None:
    expected_cols = ["image", "id", "species"]

    for dataset_name, folder, expected_fn, expected_count, expected_class in REID_DATASETS:
        if selected is not None and dataset_name not in selected:
            continue

        ds_dir = os.path.join(ROOT, folder)
        assert os.path.isdir(ds_dir), f"{dataset_name}: dataset folder missing: {ds_dir}"

        tr = load_split_csv(dataset_name, "train")
        te = load_split_csv(dataset_name, "test")
        assert tr is not None and te is not None, f"{dataset_name}: train.csv or test.csv missing"

        for split_name, df in (("train", tr), ("test", te)):
            tag = f"{dataset_name}/{split_name}"
            dup_subset = ["image", "bbox"] if "bbox" in df.columns else ["image"]
            check_basic_table(df, tag=tag, expected_cols=expected_cols, dup_subset=dup_subset)
            check_images_on_disk(df, ds_dir, tag=tag, verify_decode=verify_decode)
            if save_samples:
                sample_row = df.sample(n=1, random_state=42).iloc[0]
                with Image.open(os.path.join(ds_dir, sample_row["image"])) as im:
                    im.convert("RGB").save(f"{dataset_name}_{split_name}.png")

        splits: Dict[str, pd.DataFrame] = {"train": tr, "test": te}
        va = load_split_csv(dataset_name, "val")
        if va is not None and len(va) > 0:
            tag = f"{dataset_name}/val"
            dup_subset = ["image", "bbox"] if "bbox" in va.columns else ["image"]
            check_basic_table(va, tag=tag, expected_cols=expected_cols, dup_subset=dup_subset)
            check_images_on_disk(va, ds_dir, tag=tag, verify_decode=verify_decode)
            splits["val"] = va
            vfrac = len(set(tr["id"])) / (len(set(tr["id"])) + len(set(va["id"])))
            print(f"     {dataset_name}: val {len(va)} rows / {va['id'].nunique()} ids; train/(train+val) ids {vfrac:.3f}")

        check_disjoint_splits(
            splits,
            dataset_name=dataset_name,
            check_image_disjoint=True,
            check_id_disjoint=True,
        )

        both = pd.concat(list(splits.values()), ignore_index=True)
        assert len(both) == expected_count, (
            f"{dataset_name}: total rows {len(both)} != expected {expected_count}"
        )
        assert both["id"].nunique() == expected_class, (
            f"{dataset_name}: unique ids {both['id'].nunique()} != expected {expected_class}"
        )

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

        left_out = pd.Series([os.path.dirname(p) for p in (disk_imgs - covered_imgs)], dtype=str).value_counts()
        left_txt = ", ".join(f"{d}: {n}" for d, n in left_out.head(10).items()) or "none"
        if len(left_out) > 10:
            left_txt += f", ... (+{len(left_out) - 10} more folders, {int(left_out.sum())} images total)"

        frac = len(tr) / len(both)
        print(
            f"[ok] {dataset_name}: {len(both)} rows, {len(covered_imgs)}/{len(disk_imgs)} disk images, "
            f"{both['id'].nunique()} ids, train row fraction {frac:.3f}; left out: {left_txt}"
        )


def parse_args() -> argparse.Namespace:
    all_names = list(LANDMARK_SPECS.keys()) + [d[0] for d in REID_DATASETS]
    parser = argparse.ArgumentParser(description="Strict verification for dataset splits.")
    parser.add_argument(
        "--datasets",
        type=str,
        default="all",
        help=f"Comma-separated dataset names or 'all'. Choices: {', '.join(all_names)}",
    )
    parser.add_argument("--no-save-samples", action="store_true", help="Do not write sample PNG images.")
    parser.add_argument("--verify-decode", action="store_true", help="Decode and verify every image on disk.")
    parser.add_argument("--sample-n", type=int, default=500, help="Max rows per split for raw landmark check.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    save_samples = not args.no_save_samples
    all_reid_names = {d[0] for d in REID_DATASETS}

    if args.datasets.strip().lower() == "all":
        selected: Optional[Set[str]] = None
    else:
        selected = {s.strip() for s in args.datasets.split(",") if s.strip()}
        unknown = selected - set(all_names)
        if unknown:
            raise SystemExit(
                f"Unknown dataset(s): {', '.join(sorted(unknown))}. "
                f"Choices: {', '.join(all_names)}"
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
            )

    if reid_selected is None or reid_selected:
        run_reid_datasets(
            selected=reid_selected,
            save_samples=save_samples,
            verify_decode=args.verify_decode,
        )


if __name__ == "__main__":
    main()
