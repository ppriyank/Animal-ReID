"""Verify the Animal_Parts annotations (<dataset>/{train,test}.json + pids.json in this folder) with the
checks of Datasets/verify.py, imported as they are (verify.py is not modified), plus checks specific to
Animal_Parts (shapes, pid blocks, cam_ids, split rules, raw-label agreement).

    cd ~/Animal-ReID
    python Datasets/Animal_Parts/verify_animal_parts.py
    python Datasets/Animal_Parts/verify_animal_parts.py --datasets DogFLW --verify-decode --strict-geometry

From verify.py (per dataset and split): check_string_hygiene, check_basic_table, check_images_on_disk,
check_coordinates_and_bboxes, check_geometry, check_disjoint_splits, check_per_species_ratio (AnimalWeb),
check_identity_consistency, check_byte_leakage (per dataset and across all four), and its raw-label
readers (_animal_web_lookup, _animal_pose_lookup, _dogflw_lookup, _cub_lookup) for the raw comparison.
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # Datasets/, for verify.py and verify_helper.py
import verify as V  # noqa: E402
import split as S  # noqa: E402  (Animal_Pose photo exclusions and out-of-image keypoints)
from PIL import Image  # noqa: E402

DATASETS = ("AnimalWeb", "Animal_Pose", "DogFLW", "CUB-200-2011")
PARTS = ("Eyes", "Mouth", "Ear", "Tail", "Legs", "Wings")
KIND_MIN_PTS = {"point": 1, "chain": 2, "polygon": 3}

# Independent restatement of the part membership (1-based raw keypoint ids) the build must reproduce.
# Same table as README.md; a change to PART_GROUPS in Animals_ReID.py must be mirrored here.
EXPECTED_IDS = {
    "AnimalWeb":    {"Eyes": [1, 2, 3, 4], "Mouth": [5, 6, 7, 8, 9]},
    "Animal_Pose":  {"Eyes": [1, 2], "Mouth": [3], "Ear": [4, 5], "Tail": [20],
                     "Legs": [6, 10, 14, 7, 11, 15, 8, 12, 16, 9, 13, 17]},
    "DogFLW":       {"Ear": list(range(1, 15)), "Eyes": list(range(17, 25)),
                     "Mouth": [25, 26, 27, 28] + list(range(33, 47))},
    "CUB-200-2011": {"Eyes": [7, 11], "Mouth": [2], "Wings": [9, 13], "Legs": [8, 12], "Tail": [14]},
}
# official splits are checked by membership; AnimalWeb (no official split) by its per-species 80/20
SEEDED_TRAIN_FRAC = {"AnimalWeb": 0.8}


def load(ann_dir, name):
    return {s: json.load(open(os.path.join(ann_dir, name, f"{s}.json"))) for s in ("train", "test")}


def points(record, part):
    return [p for sh in record["parts"].get(part, []) for p in sh["pts"]]


def to_frame(rows):
    """verify.py shape: image (relative to the data root), id, species, + one 'x,y;x,y' column per part
    (None when the part has no visible point)."""
    df = pd.DataFrame({"image": [r["image"] for r in rows], "id": [str(r["pid"]) for r in rows],
                       "species": [r["species"] for r in rows], "cam_id": [r["cam_id"] for r in rows]})
    for part in PARTS:
        df[part] = [";".join(f"{x},{y}" for x, y in points(r, part)) or None for r in rows]
    return df


def check_shapes(rows, name, tag):
    """Every shape is well formed and every part present is one this dataset labels."""
    exp_parts = set(EXPECTED_IDS[name])
    for r in rows:
        assert r["dataset"] == name, f"{tag}: {r['image']} has dataset {r['dataset']!r}"
        assert set(r["parts"]) == exp_parts, f"{tag}: {r['image']} parts {sorted(r['parts'])} != {sorted(exp_parts)}"
        animals = set()
        for part, shapes in r["parts"].items():
            for sh in shapes:
                assert set(sh) == {"kind", "animal", "pts"}, f"{tag}: {r['image']}/{part} bad shape keys {sorted(sh)}"
                n = len(sh["pts"])
                assert sh["kind"] in KIND_MIN_PTS, f"{tag}: {r['image']}/{part} unknown kind {sh['kind']!r}"
                assert n >= KIND_MIN_PTS[sh["kind"]], f"{tag}: {r['image']}/{part} {sh['kind']} with {n} points"
                assert sh["kind"] != "point" or n == 1, f"{tag}: {r['image']}/{part} point shape with {n} points"
                assert all(len(p) == 2 and all(np.isfinite(p)) for p in sh["pts"]), \
                    f"{tag}: {r['image']}/{part} non-finite or malformed point in {sh['pts']}"
                animals.add(sh["animal"])
        # an animal whose labelled points all fall outside the six parts leaves a gap in the indices
        assert all(isinstance(a, int) and a >= 0 for a in animals), \
            f"{tag}: {r['image']} bad animal indices {sorted(animals)}"


def run_verify_checks(splits_rows, name, root, sizes_out, args):
    """The generic verify.py checks, per split."""
    frames = {}
    for split, rows in splits_rows.items():
        tag = f"Animal_Parts/{name}/{split}"
        df = to_frame(rows)
        V.check_string_hygiene(df, tag)
        V.check_basic_table(df, tag=tag, expected_cols=["image", "id", "species"], unique_cols=["image"])
        sizes = V.check_images_on_disk(df, root, tag=tag, verify_decode=args.verify_decode)
        sizes_out.update(sizes)

        # verify.py needs every listed group non-empty in a row: check rows grouped by which parts they have
        has = df[list(PARTS)].notna()
        empty = df[~has.any(axis=1)]
        if len(empty):
            print(f"[warn] {tag}: {len(empty)} samples with no visible point in any part "
                  f"(all-zero heatmaps), e.g. {empty['image'].iloc[0]}")
        for sig, sub in df[has.any(axis=1)].groupby(has.apply(tuple, axis=1)):
            groups = [p for p, on in zip(PARTS, sig) if on]
            V.check_coordinates_and_bboxes(sub, groups=groups, tag=tag)
            V.check_geometry(sub, sizes, groups, tag, strict=args.strict_geometry)
        frames[split] = df
        print(f"[ok] {tag}: {len(df)} images, {df['id'].nunique()} ids, {df['species'].nunique()} species")
    return frames


def check_splits(frames, name, root, args):
    V.check_disjoint_splits(
        frames, dataset_name=name,
        check_image_disjoint=True,
        check_id_disjoint=(name == "Animal_Pose"),         # an Animal_Pose pid is one image
        ratio_bounds=None,                                  # official splits: checked by membership below
        test_species_subset_of_train=(name != "Animal_Pose"),
        test_ids_subset_of_train=(name != "Animal_Pose"),   # species / breeds are closed-set classes
    )
    if name in SEEDED_TRAIN_FRAC:
        V.check_per_species_ratio(frames, name, unit="image", frac=SEEDED_TRAIN_FRAC[name])
    both = pd.concat(list(frames.values()), ignore_index=True)
    V.check_identity_consistency(both, name, ("species",))
    if not args.skip_hash:
        V.check_byte_leakage(frames, root, name, warn_same_split=True)


def check_official_split(splits_rows, name, root):
    got = {s: {r["image"] for r in rows} for s, rows in splits_rows.items()}
    ds = os.path.join(root, name)
    if name == "Animal_Pose":  # MMPose convention: VOC -> train, animalpose_image_part2 -> test
        for s, imgs in got.items():
            wrong = [i for i in imgs if ("/animalpose_image_part2/" in i) != (s == "test")]
            assert not wrong, f"{name}/{s}: {len(wrong)} images on the wrong side of the VOC / part2 split, e.g. {wrong[0]}"
    elif name == "DogFLW":     # official train/ and test/ folders
        for s, imgs in got.items():
            wrong = [i for i in imgs if not i.startswith(f"DogFLW/{s}/images/")]
            assert not wrong, f"{name}/{s}: {len(wrong)} images outside {s}/images, e.g. {wrong[0]}"
    elif name == "CUB-200-2011":  # train_test_split.txt
        cub = os.path.join(ds, "CUB_200_2011")
        paths = dict(l.split() for l in open(os.path.join(cub, "images.txt")) if l.strip())
        flag = dict(l.split() for l in open(os.path.join(cub, "train_test_split.txt")) if l.strip())
        exp = {"train": set(), "test": set()}
        for i, rel in paths.items():
            exp["train" if flag[i] == "1" else "test"].add(f"CUB-200-2011/CUB_200_2011/images/{rel}")
        for s in got:
            assert got[s] == exp[s], f"{name}/{s}: {len(got[s] ^ exp[s])} images differ from train_test_split.txt"
    print(f"[ok] Animal_Parts/{name}: split matches its source" +
          (" (seeded per-species 80/20)" if name in SEEDED_TRAIN_FRAC else ""))


def check_raw(splits_rows, name, root):
    """Every sample's points per part equal the raw labels (visible, finite points of the part's ids;
    for merged AnimalWeb photos the union over all copies), compared as multisets to 0.01 px."""
    ds = os.path.join(root, name)
    rows = [r for rs in splits_rows.values() for r in rs]
    rel = lambda img: img.split("/", 1)[1]  # data-root path -> dataset-folder path, as verify.py uses
    ids = EXPECTED_IDS[name]

    def visible(kpts, id_list, size=None):
        # size (W, H): also drop points more than S.ANIMAL_POSE_OUTSIDE_TOL px outside the image (Animal_Pose)
        out = []
        for i in id_list:
            k = kpts[i - 1]
            x, y = float(k[0]), float(k[1])
            if not (np.isfinite(x) and np.isfinite(y)) or (len(k) > 2 and float(k[2]) <= 0):
                continue
            if size is not None:
                (W, H), t = size, S.ANIMAL_POSE_OUTSIDE_TOL
                if not (-t <= x <= W + t and -t <= y <= H + t):
                    continue
            out.append((x, y))
        return out

    expected = {}  # image (data-root relative) -> {part: [(x, y), ...]}
    if name == "AnimalWeb":
        raw_fn, keys, _ = V._animal_web_lookup(ds)
        files = sorted(k[0] for k in keys)
        with ThreadPoolExecutor(16) as ex:
            digests = dict(zip(files, ex.map(lambda f: V._md5(os.path.join(ds, f)), files)))
        photos = defaultdict(list)
        for f in files:
            photos[digests[f]].append(f)
        species = lambda f: os.path.basename(f).rsplit("_", 1)[0]
        mixed = [g for g in photos.values() if len({species(f) for f in g}) > 1]
        for g in photos.values():
            if len({species(f) for f in g}) > 1:
                continue
            kp = [raw_fn({"image": f}) for f in g]
            expected[f"AnimalWeb/{min(g)}"] = {p: [pt for k in kp for pt in visible(k, i)] for p, i in ids.items()}
        print(f"[ok] Animal_Parts/AnimalWeb: {len(files)} raw files = {len(photos)} photos; "
              f"{len(mixed)} mixed-species photos excluded ({sum(map(len, mixed))} files)")
    elif name == "Animal_Pose":
        # verify.py's keys hold every (image, bbox) annotation with a visible keypoint. An Animal_Pose id is
        # the file path, so byte-identical copies under several names are labelled as different animals:
        # split.py (merge_photos) drops such photos whole, and so must the expected set
        raw_fn, keys, _ = V._animal_pose_lookup(ds)
        per_img = defaultdict(list)
        for img, bbox in keys:
            if img not in S.ANIMAL_POSE_EXCLUDE:  # left out whole by split.py
                per_img[img].append(raw_fn({"image": img, "bbox": bbox}))
        imgs = sorted(per_img)
        with ThreadPoolExecutor(16) as ex:
            digests = dict(zip(imgs, ex.map(lambda f: V._md5(os.path.join(ds, f)), imgs)))
        photos = defaultdict(list)
        for f in imgs:
            photos[digests[f]].append(f)
        copies = [g for g in photos.values() if len(g) > 1]
        n_empty = 0
        for g in photos.values():
            if len(g) > 1:  # stored under several file names: dropped by the split
                continue
            with Image.open(os.path.join(ds, g[0])) as im:
                size = im.size
            exp = {p: [pt for k in per_img[g[0]] for pt in visible(k, i, size)] for p, i in ids.items()}
            if any(exp.values()):  # the build drops photos with no visible point in any part
                expected[f"Animal_Pose/{g[0]}"] = exp
            else:
                n_empty += 1
        print(f"[ok] Animal_Parts/Animal_Pose: {len(imgs)} raw images with a visible keypoint = {len(photos)} photos; "
              f"{len(copies)} photos stored under several file names excluded ({sum(map(len, copies))} files), "
              f"{n_empty} without a point in any part")
    elif name == "DogFLW":
        # byte-identical copies: same breed -> one sample (train copy first, then by path) with every
        # copy's points; two breeds -> dropped
        raw_fn, keys, _ = V._dogflw_lookup(ds)
        files = sorted(k[0] for k in keys)
        with ThreadPoolExecutor(16) as ex:
            digests = dict(zip(files, ex.map(lambda f: V._md5(os.path.join(ds, f)), files)))
        photos = defaultdict(list)
        for f in files:
            photos[digests[f]].append(f)
        breed = lambda f: os.path.basename(f).split("_", 1)[0]
        n_mixed = 0
        for g in photos.values():
            if len({breed(f) for f in g}) > 1:
                n_mixed += 1
                continue
            rep = sorted(g, key=lambda f: (not f.startswith("train/"), f))[0]
            expected[f"DogFLW/{rep}"] = {p: [pt for f in g for pt in visible(raw_fn({"image": f}), i)]
                                         for p, i in ids.items()}
        print(f"[ok] Animal_Parts/DogFLW: {len(files)} raw files = {len(photos)} photos; "
              f"{n_mixed} photos with two breeds excluded")
    else:
        raw_fn, keys, _ = V._cub_lookup(ds)
        for (img,) in keys:
            expected[f"{name}/{img}"] = {p: visible(raw_fn({"image": img}), i) for p, i in ids.items()}

    got_imgs = {r["image"] for r in rows}
    missing = set(expected) - got_imgs
    extra = got_imgs - set(expected)
    # Animal_Pose: a raw image whose animals have no visible keypoint at all is not in verify.py's keys
    assert not extra, f"{name}: {len(extra)} samples not in the raw labels, e.g. {sorted(extra)[0]}"
    assert not missing, f"{name}: {len(missing)} raw-labelled images missing, e.g. {sorted(missing)[0]}"

    def same_multiset(a, b, tol=0.011):
        # match each stored point to an unused raw point within tol (stored values are rounded to 0.01,
        # so sorting both lists can pair points differently when two x values round to the same number)
        if len(a) != len(b):
            return False
        left = list(b)
        for p in a:
            j = next((j for j, q in enumerate(left) if abs(p[0] - q[0]) <= tol and abs(p[1] - q[1]) <= tol), None)
            if j is None:
                return False
            left.pop(j)
        return True

    bad = []
    for r in rows:
        for part in ids:
            a, b = points(r, part), expected[r["image"]][part]
            if not same_multiset(a, b):
                bad.append(f"{r['image']}/{part}: {len(a)} pts vs raw {len(b)}")
    assert not bad, f"{name}: {len(bad)} parts differ from the raw labels, e.g. {bad[:3]}"
    print(f"[ok] Animal_Parts/{name}: all {len(rows)} samples match the raw labels")


def check_global(all_rows, meta, ann_dir):
    """pids.json, pid blocks, cam_ids across the four datasets."""
    ranges = {k: tuple(v) for k, v in meta["pid_ranges"].items()}
    pid2name = [tuple(x) for x in meta["pid2name"]]
    assert list(ranges) == list(DATASETS), f"pid_ranges order {list(ranges)} != {list(DATASETS)}"
    nxt = 0
    for d, (lo, hi) in ranges.items():
        assert lo == nxt and hi >= lo, f"pid block of {d} {lo}-{hi} is not contiguous after {nxt - 1}"
        assert all(pid2name[p][0] == d for p in range(lo, hi + 1)), f"pid2name disagrees with the {d} block"
        nxt = hi + 1
    assert nxt == len(pid2name), f"pid blocks end at {nxt - 1}, pid2name has {len(pid2name)} entries"
    assert len(set(pid2name)) == len(pid2name), "duplicate (dataset, species) in pid2name"

    used = Counter()
    for (d, split), rows in all_rows.items():
        lo, hi = ranges[d]
        for r in rows:
            assert lo <= r["pid"] <= hi, f"{d}/{split}: {r['image']} pid {r['pid']} outside {lo}-{hi}"
            assert pid2name[r["pid"]] == (d, r["species"]), f"{d}/{split}: {r['image']} pid/species mismatch"
            used[r["pid"]] += 1
    unused = [p for p in range(len(pid2name)) if not used[p]]
    assert not unused, f"{len(unused)} pids in pids.json with no sample, e.g. {unused[:3]}"

    train = [r["cam_id"] for d in DATASETS for r in all_rows[(d, "train")]]
    test = [r["cam_id"] for d in DATASETS for r in all_rows[(d, "test")]]
    assert sorted(train) == list(range(len(train))), "train cam_ids are not 0..n_train-1"
    assert sorted(test) == list(range(len(train), len(train) + len(test))), "test cam_ids do not follow train"
    print(f"[ok] Animal_Parts: {len(pid2name)} pids in {len(ranges)} contiguous blocks "
          f"{ {d: f'{lo}-{hi}' for d, (lo, hi) in ranges.items()} }, "
          f"cam_ids unique 0-{len(train) + len(test) - 1}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=V.ROOT, help="raw data root (default: verify.py ROOT)")
    p.add_argument("--ann-dir", default=HERE, help="Animal_Parts annotation folder (default: this folder)")
    p.add_argument("--datasets", default="all", help=f"comma-separated subset of {', '.join(DATASETS)}")
    p.add_argument("--verify-decode", action="store_true", help="decode every image; enables the geometry check")
    p.add_argument("--strict-geometry", action="store_true", help="with --verify-decode, fail on points past the border")
    p.add_argument("--skip-hash", action="store_true", help="skip the md5 byte-leakage checks")
    p.add_argument("--save-samples", default=None, metavar="DIR",
                   help="write one sample PNG per dataset and split (verify_helper.save_sample_viz) to DIR")
    a = p.parse_args()

    names = DATASETS if a.datasets == "all" else tuple(s.strip() for s in a.datasets.split(","))
    unknown = set(names) - set(DATASETS)
    assert not unknown, f"unknown datasets {sorted(unknown)}; choices {DATASETS}"

    meta = json.load(open(os.path.join(a.ann_dir, "pids.json")))
    all_rows = {(d, s): rows for d in DATASETS for s, rows in load(a.ann_dir, d).items()}

    frames_all = {}
    for name in names:
        splits_rows = {s: all_rows[(name, s)] for s in ("train", "test")}
        for s, rows in splits_rows.items():
            check_shapes(rows, name, f"Animal_Parts/{name}/{s}")
        frames = run_verify_checks(splits_rows, name, a.root, {}, a)
        check_splits(frames, name, a.root, a)
        check_official_split(splits_rows, name, a.root)
        check_raw(splits_rows, name, a.root)
        if a.save_samples:
            os.makedirs(a.save_samples, exist_ok=True)
            for s, rows in splits_rows.items():
                r = rows[len(rows) // 2]
                pts = [list(pt) for part in r["parts"] for pt in points(r, part)]
                V.save_sample_viz(os.path.join(a.root, r["image"]), points=pts,
                                  out_name=os.path.join(a.save_samples, f"Animal_Parts_{name}_{s}"))
        for s, df in frames.items():
            frames_all.setdefault(s, []).append(df)
        print(f"[ok] Animal_Parts/{name}: verified")

    check_global(all_rows, meta, a.ann_dir)
    if not a.skip_hash and len(names) > 1:  # no photo shared between train and test across datasets either
        V.check_byte_leakage({s: pd.concat(v, ignore_index=True) for s, v in frames_all.items()},
                             a.root, "Animal_Parts (all datasets)", warn_same_split=True)
    print(f"[ok] Animal_Parts: all checks passed for {', '.join(names)}")


if __name__ == "__main__":
    main()
