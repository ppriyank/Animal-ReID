from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import pandas as pd
from PIL import Image, ImageDraw, UnidentifiedImageError
import hashlib
import math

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
    # ids are classes shared by train and test (CUB bird classes, DogFLW breeds): every test id is in train
    test_ids_subset_of_train: bool = False
    # the raw format stores a not-visible point as 0,0 (CUB part_locs, NaN in AnimalWeb / DogFLW)
    vis0_at_origin: bool = False
    # columns that must be constant per id (an Animal_Pose id is an image, which can hold a cat and a dog)
    per_id_cols: Tuple[str, ...] = ("species",)
    # split.py DATASETS by_image flag: the split unit is the image (else the identity, id-disjoint)
    by_image: bool = True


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
        assert len(pt) >= 2
        x, y = pt[0], pt[1]
        vis = pt[2] if len(pt) > 2 else 1
        # if vis == 0 and x == 0 and y == 0:
            # continue
        if vis == 0:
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

def _assert_exact_image_set(both: pd.DataFrame, name: str, expected_keys: Set[Tuple]) -> None:
    covered = {(img,) for img in both["image"]}
    assert covered == expected_keys, (
        f"{name}: splits cover {len(covered)} images vs expected {len(expected_keys)} "
        f"(missing={len(expected_keys - covered)}, extra={len(covered - expected_keys)})"
    )

def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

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
    assert bw > 0 and bh > 0, f"Zero or negative bbox width/height in {val!r}"
    # the text is exactly what split.py.fmt_box writes (2 decimals, trailing zeros dropped), so it
    # can be used as a lookup key (Animal_Pose) and compared as a string (CUB, DogFLW)
    assert s == fmt_box((bx, by, bw, bh)), f"BBox {val!r} is not in split.py format ({fmt_box((bx, by, bw, bh))!r})"
    return (bx, by, bw, bh)


def _under_prefixes(*prefixes: str) -> Callable[[str, Set[str]], Set[str]]:
    return lambda _, disk: {p for p in disk if p.startswith(prefixes)}


