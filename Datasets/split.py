"""Identity-disjoint 70/30 train/test splits for the ReID datasets under ROOT (image splits for the
keypoint datasets, see below).

70% of the identities go to train and 30% to test, with no identity in both.
In datasets with several species, the split is made per species so that each
species keeps the same 70/30 ratio.

Output:  ROOT/splits/<dataset>/{train,test}.csv (+ val.csv for VAL_DATASETS: 9:1 of train)  and  ROOT/splits/summary.csv
         (keypoint datasets: ROOT/splits/Animal_Parts/<dataset>/, see KEYPOINT_SUBDIR)
         (+ species.csv for datasets with several species: per-species ids, images and train_frac)
CSV columns: image (path relative to the dataset folder), id, species, bbox (x,y,w,h or empty)

Keypoint datasets (KEYPOINT_DATASETS: Animal_Pose, AnimalWeb, CUB-200-2011, DogFLW) are split by
IMAGE, one row per photo, with the dataset's official train/test split where there is one, else a
seeded 80:20 split within each species (KEYPOINT_TRAIN_FRAC). They add one column per PART_GROUPS
group of the matching VIZ_BODY_PARTS/<dataset>.py, holding "x,y,v;x,y,v;..." in the group's point
order (v = visibility, 0 = not annotated). A photo with several annotated animals holds them all in
one row: species, bbox and every part column carry one entry per animal, joined by "|" (ANIMAL_SEP),
in the same animal order.

    Animal_Pose     id = the image (no individual ids). All animals of an image are one row. No
                    official split: VOC images -> train, animalpose_image_part2 -> test (the MMPose
                    convention, ~79:21). Dropped: animals with no visible keypoint; images left with
                    no visible keypoint outside the throat / withers (4); photos stored under
                    several file names, i.e. labelled as different animals (13 photos, 27 files)
    AnimalWeb       id = the first copy's file stem, species from the file name. One .jpg copy per
                    annotated face: copies with the same bytes are one photo. No official split:
                    80:20 within each species. Dropped: photos labelled as two species (44)
    CUB-200-2011    id = bird class; official train_test_split.txt
    DogFLW          id = dog breed (the ImageNet synset in the file name); official train/ and test/
                    folders. Same-breed copies of a photo are merged (train copy first); photos
                    labelled as two breeds are dropped (3)


Identity used per dataset:
  Amur Tigers      tiger id from reid_list_train.csv (the test list has no ids, so it is skipped)
  (Only train has annotated iamges, with 3392 images, but annotations and id is only avail for 1892 images).  

  GZCD             individual_id (annotations without one are skipped)
  iPanda-50        panda folder
  Petface_dog      dog folder (all 71613 dogs; the official closed-set split is not used),
                   extra columns breed, gender
  Pigeons          pigeon id from Pigeons/annotations.csv (one image per box crop, 58 ids over 3 videos)
  SealID_full      seal class_id (full images only; the patches are not used)
  whaleshark.coco  annotation "name"
  ELPephants       elephant id from the official train.txt + val.txt (pooled: that split is closed-set, every
                   val elephant is also in train, so it is not used). Zero padding is dropped (00183 -> 183,
                   001566 -> 1566): the padded ids are the same elephants, with byte-identical photos

Byte-identical files (DEDUP_DATASETS): PetFace has the same photo re-posted under new dog ids, CUB
and ELPephants hold copies under a second name. Records whose image files have the same md5 are kept on one
side, like the animals of one image, so no photo lands in two splits. The other keypoint datasets
merge or drop such copies instead (MERGE_BY_PHOTO).
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

from PIL import Image

# Landmark_points / PART_GROUPS come from the VIZ_BODY_PARTS scripts so the splits stay in sync with them
_PARTS_VIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Animal_Parts", "VIZ_BODY_PARTS")
sys.path.insert(0, _PARTS_VIZ)  # the VIZ_BODY_PARTS scripts import their sibling utils.py


def _load_parts(fname):
    spec = importlib.util.spec_from_file_location(fname[:-3].replace("-", "_"), os.path.join(_PARTS_VIZ, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_aw = _load_parts("Animal_Web.py")
_ap = _load_parts("Animal-Pose.py")
_cub = _load_parts("CUB-200-2011.py")
_dog = _load_parts("DogFLW.py")

ROOT = "/data/priyank/synthetic/Animals"
TRAIN_FRAC = 0.7
IMG_EXT = (".jpg", ".jpeg", ".png")


# Each loader returns a list of dicts: {image, id, species, bbox[, one column per part group]}
def missing_id(id_):
    """True for an absent identity (None, NaN, empty or whitespace); str() would turn every such
    record into one shared id like "None" or "" and merge unrelated animals."""
    return id_ is None or (isinstance(id_, float) and math.isnan(id_)) or not str(id_).strip()


def fmt_num(v):
    """Up to 2 decimals, trailing zeros dropped: 12, 12.5, 12.34 (never "-0")."""
    return f"{round(float(v), 2) + 0.0:.2f}".rstrip("0").rstrip(".")


def fmt_box(bbox):
    """x,y,w,h kept to 2 decimals rather than whole pixels: rounding x and w separately moves the
    right edge by up to 1px and turns a side under 0.5px into 0. verify.py formats the same way."""
    return ",".join(fmt_num(v) for v in bbox)


def rec(image, id_, species="", bbox=None):
    """bbox is x, y, w, h. None when the identity is missing; the caller drops those records."""
    if missing_id(id_):
        return None
    id_ = str(id_).strip()
    return {"image": image, "id": id_, "species": species,
            "bbox": "" if bbox is None else fmt_box(bbox)}


def xyxy_to_xywh(b):
    """None when the box is missing (a few DogFLW labels hold ['', '', '', ''])."""
    if len(b) != 4 or not all(str(v).strip() for v in b):
        return None
    x0, y0, x1, y1 = map(float, b)
    return [x0, y0, x1 - x0, y1 - y0]


def add_parts(r, kpts, mod):
    """One column per PART_GROUPS group of `mod`: "x,y,v;x,y,v;..." in the group's point order.
    v is the visibility flag (0 = not annotated); points without a flag are visible.
    Non-finite points (NaN in two DogFLW labels) are written as 0,0,0: not annotated.
    A record dropped by rec (None) passes through."""
    if r is None:
        return None
    assert len(kpts) == len(mod.Landmark_points), (r["image"], len(kpts))
    for group, (ids, *_) in mod.PART_GROUPS.items():
        pts = []
        for i in ids:
            k = kpts[i - 1]
            v = int(k[2]) if len(k) > 2 else 1
            if not (math.isfinite(float(k[0])) and math.isfinite(float(k[1]))):
                pts.append("0.00,0.00,0")
                continue
            pts.append(f"{float(k[0]):.2f},{float(k[1]):.2f},{v}")
        r[group] = ";".join(pts)
    return r


def amur_tigers(d):
    with open(os.path.join(d, "reid_list_train.csv")) as f:
        return [rec(f"train/{img}", tid, "amur_tiger") for tid, img in csv.reader(f)]


def animal_pose_index(d):
    """Bare file name -> every relative path it is found at. keypoints.json holds bare names only,
    and a name is not guaranteed unique across the animalpose_image_part2/<species> folders, so all
    paths are kept rather than one folder per name (which let a later folder overwrite an earlier one)."""
    voc = "VOCtrainval_25-May-2011/JPEGImages"
    part2 = "animalpose_image_part2"
    index = defaultdict(list)
    for f in sorted(os.listdir(os.path.join(d, voc))):
        index[f].append(f"{voc}/{f}")
    for s in sorted(os.listdir(os.path.join(d, part2))):
        for f in sorted(os.listdir(os.path.join(d, part2, s))):
            index[f].append(f"{part2}/{s}/{f}")
    return index


def animal_pose_path(index, name, species):
    """The one relative path for an annotation: VOC first (as before), else the only candidate, else
    the candidate in the folder named after the annotation's species. None when absent or ambiguous."""
    paths = index.get(name, [])
    voc = [p for p in paths if p.startswith("VOCtrainval_25-May-2011/")]
    if voc:
        return voc[0]
    if len(paths) == 1:
        return paths[0]
    same = [p for p in paths if p.split("/")[1] == species]
    return same[0] if len(same) == 1 else None


# Animal_Pose keypoints that mark no body part on their own (throat, withers): an image whose only
# visible keypoints are these has nothing to localise, and is dropped with the unlabelled ones
ANIMAL_POSE_NECK_IDS = (18, 19)
# Animal_Pose visible keypoints more than this many px outside their image are labelling errors (e.g. Tail at
# x = 475 in a 360 px wide photo) and are dropped (v = 0)
ANIMAL_POSE_OUTSIDE_TOL = 2.0
# Animal_Pose photos left out whole: 2011_002938.jpg has the left dog's whole face (eyes, nose, ears) at one
# point outside the image
ANIMAL_POSE_EXCLUDE = {"VOCtrainval_25-May-2011/JPEGImages/2011_002938.jpg"}


def animal_pose(d):
    """One record per annotated animal (merged into one row per image by merge_photos).
    split = the MMPose convention: VOC -> train, animalpose_image_part2 -> test."""
    data = json.load(open(os.path.join(d, "keypoints.json")))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    index = animal_pose_index(d)
    out, ambiguous, labelled, n_outside, sizes = [], 0, set(), 0, {}
    for a in data["annotations"]:
        name = data["images"][str(a["image_id"])]
        sp = cats[a["category_id"]]
        path = animal_pose_path(index, name, sp)
        if path is None:
            ambiguous += len(index.get(name, [])) > 1
            continue
        if path in ANIMAL_POSE_EXCLUDE:
            continue
        labelled.add(path)
        if path not in sizes:
            with Image.open(os.path.join(d, path)) as im:
                sizes[path] = im.size
        W, H, t = *sizes[path], ANIMAL_POSE_OUTSIDE_TOL
        outside = [k[2] > 0 and not (-t <= k[0] <= W + t and -t <= k[1] <= H + t) for k in a["keypoints"]]
        n_outside += sum(outside)
        a["keypoints"] = [[k[0], k[1], 0] if o else k for k, o in zip(a["keypoints"], outside)]
        if not any(k[2] > 0 for k in a["keypoints"]):  # boxed but never labelled
            continue
        # id = the image (path without extension), so equal file names in two folders stay distinct
        r = rec(path, os.path.splitext(path)[0], sp, xyxy_to_xywh(a["bbox"]))  # json bbox is x0, y0, x1, y1
        r = add_parts(r, a["keypoints"], _ap)
        r["split"] = "test" if path.startswith("animalpose_image_part2/") else "train"
        r["_part_pt"] = any(k[2] > 0 for i, k in enumerate(a["keypoints"], 1) if i not in ANIMAL_POSE_NECK_IDS)
        out.append(r)
    if ambiguous:
        print(f"  Animal_Pose: skipped {ambiguous} annotations whose file name matches several folders")
    print(f"  Animal_Pose: excluded {len(ANIMAL_POSE_EXCLUDE)} photos, dropped {n_outside} visible keypoints more "
          f"than {ANIMAL_POSE_OUTSIDE_TOL:g} px outside their image")
    # an image is kept only if one of its animals has a visible keypoint outside the neck
    keep = defaultdict(bool)
    for r in out:
        keep[r["image"]] |= r.pop("_part_pt")
    n_kept = sum(keep.values())
    print(f"  Animal_Pose: dropped {len(labelled) - n_kept} of {len(labelled)} images with no visible keypoint "
          f"outside the throat / withers")
    return [r for r in out if keep[r["image"]]]


def animal_web(d):
    """One record per annotated face (one .pts per .jpg copy) with all 9 landmarks; id = the file stem.
    Copies of one photo are merged by merge_photos. No official split (split = None)."""
    sub = "animal_dataset_v1_clean_check"
    out = []
    for f in sorted(os.listdir(os.path.join(d, sub))):
        pts = os.path.join(d, sub, f[:-4] + ".pts")
        if not f.endswith(".jpg") or not os.path.isfile(pts):
            continue
        kpts = _aw.read_pts(pts)
        if len(kpts) != len(_aw.Landmark_points):
            continue
        x0, y0 = kpts.min(0)
        x1, y1 = kpts.max(0)
        r = rec(f"{sub}/{f}", f[:-4], f.rsplit("_", 1)[0], [x0, y0, x1 - x0, y1 - y0])
        r = add_parts(r, kpts, _aw)
        r["split"] = None
        out.append(r)
    return out


def cub(d):
    """One record per image; split = the official train_test_split.txt."""
    base = os.path.join(d, "CUB_200_2011")
    table = lambda n: [l.split() for l in open(os.path.join(base, n)) if l.strip()]
    bboxes = {r[0]: list(map(float, r[1:])) for r in table("bounding_boxes.txt")}  # x, y, w, h
    is_train = {i: f == "1" for i, f in table("train_test_split.txt")}
    parts = defaultdict(lambda: [[0.0, 0.0, 0] for _ in _cub.Landmark_points])
    for img_id, pid, x, y, v in table("parts/part_locs.txt"):
        parts[img_id][int(pid) - 1] = [float(x), float(y), int(v)]
    out = []
    for img_id, path in table("images.txt"):
        r = rec(f"CUB_200_2011/images/{path}", path.split("/")[0], "bird", bboxes[img_id])
        r = add_parts(r, parts[img_id], _cub)
        r["split"] = "train" if is_train[img_id] else "test"
        out.append(r)
    return out


def dogflw(d):
    """Images with a labels/<stem>.json (46 landmarks + face bbox); split = the official train/ and
    test/ folder. Copies of one photo are merged or dropped by merge_photos."""
    out = []
    for s in ("train", "test"):
        for f in sorted(os.listdir(os.path.join(d, s, "images"))):
            lbl = os.path.join(d, s, "labels", os.path.splitext(f)[0] + ".json")
            if not f.lower().endswith(IMG_EXT) or not os.path.isfile(lbl):
                continue
            j = json.load(open(lbl))
            r = rec(f"{s}/images/{f}", f.split("_")[0], "dog", xyxy_to_xywh(j["bounding_boxes"]))
            r = add_parts(r, j["landmarks"], _dog)
            r["split"] = s
            out.append(r)
    return out


ANIMAL_SEP = "|"  # joins the per-animal entries of species, bbox and the part columns in one row


def merge_photos(records, key, conflict, name):
    """One row per photo. Records are grouped by the md5 of their image file (key: path -> md5), so
    several animals of one image and byte-identical copies under other names are one photo.
    A photo whose records disagree on `conflict` (the column the pid comes from) is labelled as
    different animals and dropped whole. Otherwise the first record (the train copy first, then by
    path) gives image, id and split, and species, bbox and the part columns hold one entry per
    record joined by ANIMAL_SEP, in that order."""
    photos = defaultdict(list)
    for r in records:
        photos[key[r["image"]]].append(r)
    rows, n_conflict, n_conflict_files, n_copies = [], 0, 0, 0
    for recs in photos.values():
        recs = sorted(recs, key=lambda r: (r["split"] != "train", r["image"]))
        if len({r[conflict] for r in recs}) > 1:
            n_conflict += 1
            n_conflict_files += len({r["image"] for r in recs})
            continue
        n_copies += len({r["image"] for r in recs}) - 1
        row = dict(recs[0])
        for col in [c for c in row if c not in ("image", "id", "split")]:
            row[col] = ANIMAL_SEP.join(r[col] for r in recs)
        rows.append(row)
    print(f"  {name}: {len(records)} animals -> {len(rows)} photos; merged {n_copies} same-label copies, "
          f"dropped {n_conflict} photos labelled as different animals ({n_conflict_files} files)")
    return sorted(rows, key=lambda r: r["image"])


def head(value):
    """First animal's entry of a merged column (the species a photo's pid is named after)."""
    return value.split(ANIMAL_SEP)[0]


def gzcd(d):
    data = json.load(open(os.path.join(d, "final_metadata.json")))
    cats = {c["id"]: c["species"] for c in data["categories"]}
    paths = {im["uuid"]: im["image_path"] for im in data["images"]}
    out = []
    for a in data["annotations"]:
        iid = a.get("individual_id")
        if iid and a["image_uuid"] in paths:
            out.append(rec(paths[a["image_uuid"]], iid, cats[a["category_id"]], a["bbox"]))
    return out


def ipanda(d):
    base = "iPanda50-images"
    out = []
    for pid in sorted(os.listdir(os.path.join(d, base))):
        if not os.path.isdir(os.path.join(d, base, pid)):
            continue
        for f in sorted(os.listdir(os.path.join(d, base, pid))):
            if f.lower().endswith(IMG_EXT):
                out.append(rec(f"{base}/{pid}/{f}", pid, "giant_panda"))
    return out


def pigeons(d):
    """One crop per bounding box (built by Pigeons/prepare_pigeons.py); the image is already
    the crop, so no bbox. Ids are disjoint across the curb/ground/square videos."""
    with open(os.path.join(d, "annotations.csv")) as f:
        return [rec(r["path"], r["id"], "pigeon") for r in csv.DictReader(f)]


def petface_dog(d):
    """Every PetFace dog image, id = dog folder. The official lists (train.csv, reidentification.csv,
    val.txt, test.txt) are pooled only to enumerate the images; together they cover all of them.
    Breed and gender come from raw/annotations/dog.csv ("Name" = dog folder)."""
    with open(os.path.join(d, "raw/annotations/dog.csv")) as f:
        ann = {r["Name"]: r for r in csv.DictReader(f)}
    s = os.path.join(d, "raw/splits/dog")
    files = []
    for fname in ("train.csv", "reidentification.csv"):
        with open(os.path.join(s, fname)) as f:
            files += [r["filename"] for r in csv.DictReader(f)]
    for fname in ("val.txt", "test.txt"):
        with open(os.path.join(s, fname)) as f:
            files += [l.strip() for l in f if l.strip()]
    out = []
    for p in sorted(set(files)):
        dog = p.split("/")[1]
        x = rec(f"images/{p}", dog, "dog")
        if x is None:
            continue
        x["breed"], x["gender"] = ann[dog]["Breed"], ann[dog]["Gender"]
        out.append(x)
    return out


def sealid_full(d):
    out = []
    with open(os.path.join(d, "full images/annotation.csv")) as f:
        for r in csv.DictReader(f):
            out.append(rec(f"full images/source_{r['reid_split']}/{r['file']}", r["class_id"], "ringed_seal"))
    return out


def whaleshark(d):
    out = []
    for s in ("train", "val", "test"):
        data = json.load(open(os.path.join(d, f"annotations/instances_{s}2020.json")))
        files = {im["id"]: im["file_name"] for im in data["images"]}
        for a in data["annotations"]:
            out.append(rec(f"images/{s}2020/{files[a['image_id']]}", a["name"], "whale_shark", a["bbox"]))
    return out


def elpephants(d):
    """African forest elephants (Dzanga Bai). The official lists hold "<id>\t<file>" for every image;
    train.txt and val.txt are pooled. int() drops zero padding: 00183 / 183 and 001566 / 1566 are one
    elephant each (same name in the file, byte-identical photos)."""
    out = []
    for fname in ("train.txt", "val.txt"):
        with open(os.path.join(d, fname), encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                eid, img = line.rstrip("\r\n").split("\t")
                out.append(rec(f"images/{img}", str(int(eid)), "african_forest_elephant"))
    return out


def content_keys(d, records):
    """Image path -> md5 of the file's bytes, each file hashed once (in threads: PetFace has 275k).
    A missing file keys on its own path, so it is linked to nothing."""
    from concurrent.futures import ThreadPoolExecutor

    def md5(p):
        try:
            with open(os.path.join(d, p), "rb") as f:
                return hashlib.md5(f.read()).hexdigest()
        except FileNotFoundError:
            return "path:" + p

    paths = sorted({r["image"] for r in records})
    with ThreadPoolExecutor(16) as ex:
        return dict(zip(paths, ex.map(md5, paths)))


def split_ids(records, frac, seed, key=None):
    """Shuffle identities within each species and send the first `frac` of them to train.
    An id seen with several species (an Animal_Pose image holding a cat and a dog) is counted
    under the first one only, so all its records land on the same side.

    Ids that appear together in one image (GZCD images often hold several zebras) are linked,
    and each linked group goes wholly to one side so no image is in both train and test. Groups
    are taken largest first (shuffled among equal sizes) and a group goes to train when adding it
    brings the train id count closer to the target (summed over the species it touches), so a
    split can overshoot by less than it would otherwise undershoot; with one id per image this is
    exactly ids[:target].

    `key` (image path -> content hash, see content_keys) links ids whose image files are
    byte-identical as well, so a photo stored under two names cannot land on both sides."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first_in_image = {}
    for r in records:
        find(r["id"])
        a = first_in_image.setdefault(key[r["image"]] if key else r["image"], r["id"])
        ra, rb = find(a), find(r["id"])
        if ra != rb:
            parent[rb] = ra
    groups = defaultdict(set)
    for id_ in parent:
        groups[find(id_)].add(id_)

    first = {}
    for r in records:
        first.setdefault(r["id"], r["species"])
    by_species = defaultdict(set)
    for id_, sp in first.items():
        by_species[sp].add(id_)
    target = {sp: round(frac * len(ids)) for sp, ids in by_species.items()}
    # a group can span species (cat + dog in one Animal_Pose image), so the train count is kept per
    # species and a group goes to train if it lowers the total distance to target over the species
    # it touches
    count = {g: Counter(first[i] for i in members) for g, members in groups.items()}
    n = Counter()
    rng = random.Random(seed)
    train, placed = set(), set()
    for sp in sorted(by_species):
        ids = sorted(by_species[sp])
        rng.shuffle(ids)
        order = []
        for id_ in ids:
            g = find(id_)
            if g not in placed:
                placed.add(g)
                order.append(g)
        # big groups first, small ones then fine-tune the count (stable sort keeps the shuffle among equal sizes)
        order.sort(key=lambda g: -count[g][sp])
        for g in order:
            gap = lambda s, c: abs(n[s] + c - target[s])
            if sum(gap(s, c) for s, c in count[g].items()) < sum(gap(s, 0) for s in count[g]):
                train.update(groups[g])
                n.update(count[g])
    return train


def split_images(records, frac, seed, key=None):
    """Indices of the train records: shuffle images within each species, first `frac` to train.
    With `key` (image path -> content hash), records whose files are byte-identical form one unit
    (under the species of its first record) that goes wholly to one side; a unit goes to train when
    it brings the train count closer to the target. With single-record units this is exactly
    idx[:target], the same split as without `key`."""
    units = defaultdict(list)
    for i, r in enumerate(records):
        units[key[r["image"]] if key else i].append(i)
    by_species = defaultdict(list)
    for idx in units.values():
        by_species[records[idx[0]]["species"]].append(idx)
    rng = random.Random(seed)
    train = set()
    for sp in sorted(by_species):
        sp_units = by_species[sp]
        rng.shuffle(sp_units)
        target, n = round(frac * sum(map(len, sp_units))), 0
        for idx in sp_units:
            if abs(n + len(idx) - target) < abs(n - target):
                train.update(idx)
                n += len(idx)
    return train


def write(path, rows):
    fields = ["image", "id", "species", "bbox"]
    fields += [k for k in (rows[0] if rows else {}) if k not in fields]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def split_two(records, frac, seed, by_image, name, key=None):
    """(first, rest): `frac` of the images (by_image) or of the identities (id-disjoint) go first.
    `key` (image path -> content hash) keeps byte-identical files on one side."""
    if by_image:
        idx = split_images(records, frac, seed, key)
        a = [r for i, r in enumerate(records) if i in idx]
        b = [r for i, r in enumerate(records) if i not in idx]
    else:
        ids = split_ids(records, frac, seed, key)
        a = [r for r in records if r["id"] in ids]
        b = [r for r in records if r["id"] not in ids]
        assert not {r["id"] for r in a} & {r["id"] for r in b}
    assert not {r["image"] for r in a} & {r["image"] for r in b}, f"{name}: image in both splits"
    if key:
        assert not {key[r["image"]] for r in a} & {key[r["image"]] for r in b}, \
            f"{name}: identical file in both splits"
    return a, b


# datasets whose train split is further divided 9:1 into train / val (val.csv), same split rule as test
VAL_DATASETS = {"Petface_dog", "iPanda-50", "Amur Tigers", "SealID_full", "GZCD", "whaleshark.coco", "Pigeons",
                "ELPephants"}   
VAL_TRAIN_FRAC = 0.9

# datasets with byte-identical files under different names: those files are linked (see content_keys)
DEDUP_DATASETS = {"CUB-200-2011", "Petface_dog", "ELPephants"}

# keypoint datasets: split by image, one row per photo (see the module docstring)
KEYPOINT_DATASETS = {"Animal_Pose", "AnimalWeb", "CUB-200-2011", "DogFLW"}
KEYPOINT_SUBDIR = "Animal_Parts"  # their csvs go to <out>/Animal_Parts/<dataset>/
KEYPOINT_TRAIN_FRAC = 0.8  # per species, for a keypoint dataset without an official split
# keypoint datasets whose records are merged into one row per photo (merge_photos), with the column
# that names the animal: a photo whose records disagree on it is labelled as different animals
MERGE_BY_PHOTO = {"Animal_Pose": "id", "AnimalWeb": "species", "DogFLW": "id"}

# (output name, dataset folder, loader, split by image instead of by identity)
DATASETS = [
    ("Amur Tigers", "Amur Tigers", amur_tigers, False),
    ("Animal_Pose", "Animal_Pose", animal_pose, True),   # keypoint datasets: always by image,
    ("AnimalWeb", "AnimalWeb", animal_web, True),        # see KEYPOINT_DATASETS
    ("CUB-200-2011", "CUB-200-2011", cub, True),
    ("DogFLW", "DogFLW", dogflw, True),
    ("GZCD", "GZCD", gzcd, False),
    ("iPanda-50", "iPanda-50", ipanda, False),
    ("Pigeons", "Pigeons", pigeons, False),
    ("Petface_dog", "Petface", petface_dog, False),
    ("SealID_full", "SealID", sealid_full, False),
    ("whaleshark.coco", "whaleshark.coco", whaleshark, False),
    ("ELPephants", "ELPephants", elpephants, False),
]

def summary_row(name, parts, missing):
    row = {"dataset": name}
    for s, rows in parts.items():
        row[f"{s}_ids"] = len({r["id"] for r in rows})
    for s, rows in parts.items():
        row[f"{s}_imgs"] = len(rows)
    row["missing_files"] = missing
    return row


def species_rows(parts, by_image):
    """Per species: ids and images in each split, and train_frac = the share of that species'
    split unit (images when split by image, else identities) on the train side, val included since
    val is carved out of train; compare it with --frac. [] for a single-species dataset."""
    species = sorted({head(r["species"]) for rows in parts.values() for r in rows})
    if len(species) < 2:
        return []
    out = []
    for sp in species:
        row = {"species": sp}
        for s, rows in parts.items():
            row[f"{s}_ids"] = len({r["id"] for r in rows if head(r["species"]) == sp})
        for s, rows in parts.items():
            row[f"{s}_imgs"] = sum(head(r["species"]) == sp for r in rows)
        unit = "imgs" if by_image else "ids"
        total = sum(row[f"{s}_{unit}"] for s in parts)
        row["train_frac"] = round((total - row[f"test_{unit}"]) / total, 3) if total else ""
        out.append(row)
    return out


def report_species(path, name, rows, frac):
    """Write <dataset>/species.csv and print it (only the train_frac range when there are many)."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fracs = [r["train_frac"] for r in rows if r["train_frac"] != ""]
    if len(rows) <= 10:
        for r in rows:
            print("    " + "  ".join(f"{k}={v}" for k, v in r.items()))
    else:
        lo, hi = min(rows, key=lambda r: r["train_frac"]), max(rows, key=lambda r: r["train_frac"])
        print(f"    {len(rows)} species, train_frac {lo['train_frac']} ({lo['species']}) to "
              f"{hi['train_frac']} ({hi['species']}), target {frac}; full table in {path}")


def dataset_dir(out_root, name):
    """Output folder of a dataset: keypoint datasets go under <out_root>/KEYPOINT_SUBDIR/."""
    if name in KEYPOINT_DATASETS:
        return os.path.join(out_root, KEYPOINT_SUBDIR, name)
    return os.path.join(out_root, name)


def summary_from_disk(out_root, name, old_row):
    """Summary row for a dataset --only left alone, counted from its split csvs on disk so it cannot
    drift from them. missing_files needs the raw data, so it comes from the old row (empty if none).
    None when the dataset has no train/test csvs."""
    d = dataset_dir(out_root, name)
    parts = {}
    for s in ("train", "val", "test"):
        f = os.path.join(d, f"{s}.csv")
        if os.path.isfile(f):
            with open(f, newline="") as fh:
                parts[s] = list(csv.DictReader(fh))
    if "train" not in parts or "test" not in parts:
        return None
    return summary_row(name, parts, (old_row or {}).get("missing_files", ""))


def split_keypoints(records, key, seed, name):
    """{"train": rows, "test": rows} by image: the official split in each record's "split", or for a
    dataset without one (split None) KEYPOINT_TRAIN_FRAC of the images of every species to train."""
    official = {r["split"] is not None for r in records}
    assert len(official) == 1, f"{name}: official split on some records only"
    if official.pop():
        train = [r for r in records if r["split"] == "train"]
        test = [r for r in records if r["split"] == "test"]
        assert len(train) + len(test) == len(records), f"{name}: split other than train / test"
    else:
        # head(): the species of a merged photo is its first animal's
        idx = split_images([dict(r, species=head(r["species"])) for r in records], KEYPOINT_TRAIN_FRAC, seed)
        train = [r for i, r in enumerate(records) if i in idx]
        test = [r for i, r in enumerate(records) if i not in idx]
    for r in records:
        del r["split"]
    assert not {r["image"] for r in train} & {r["image"] for r in test}, f"{name}: image in both splits"
    assert not {key[r["image"]] for r in train} & {key[r["image"]] for r in test}, \
        f"{name}: identical file in both splits"
    return {"train": train, "test": test}


def finish(out_root, name, parts, missing, by_image, frac, summary):
    """Write dataset_dir(out_root, name)/{split}.csv and species.csv, add the summary row."""
    d = dataset_dir(out_root, name)
    os.makedirs(d, exist_ok=True)
    for s, rows in parts.items():
        write(os.path.join(d, f"{s}.csv"), rows)

    row = summary_row(name, parts, missing)
    summary.append(row)
    print("  ".join(f"{k}={v}" for k, v in row.items()))
    sp_path = os.path.join(d, "species.csv")
    sp_rows = species_rows(parts, by_image)
    if sp_rows:
        report_species(sp_path, name, sp_rows, frac)
    elif os.path.isfile(sp_path):  # now single-species: drop a stale table
        os.remove(sp_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=ROOT)
    p.add_argument("--out", default=None, help="default: <root>/splits")
    p.add_argument("--frac", type=float, default=TRAIN_FRAC)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--only", nargs="+", default=None, metavar="NAME",
                   help="regenerate only these datasets (output names); other summary rows are recounted "
                        "from their split csvs on disk")
    args = p.parse_args()
    out_root = args.out or os.path.join(args.root, "splits")
    names = [d[0] for d in DATASETS]
    assert not args.only or set(args.only) <= set(names), f"--only takes names from {names}"

    summary_path = os.path.join(out_root, "summary.csv")
    old = {}
    if args.only and os.path.isfile(summary_path):
        old = {r["dataset"]: r for r in csv.DictReader(open(summary_path))}

    summary, absent = [], []
    for name, folder, loader, by_image in DATASETS:
        if args.only and name not in args.only:
            row = summary_from_disk(out_root, name, old.get(name))
            if row is None:
                absent.append(name)
            else:
                summary.append(row)
            continue
        D = os.path.join(args.root, folder)
        records = loader(D)
        if name in KEYPOINT_DATASETS:
            records = [r for r in records if r is not None]
            key = content_keys(D, records)
            if name in MERGE_BY_PHOTO:
                records = merge_photos(records, key, MERGE_BY_PHOTO[name], name)
            parts = split_keypoints(records, key, args.seed, name)
            missing = sum(not os.path.isfile(os.path.join(D, r["image"])) for r in records)
            finish(out_root, name, parts, missing, True, KEYPOINT_TRAIN_FRAC, summary)
            continue
        no_id = sum(r is None for r in records)
        records = [r for r in records if r is not None]
        if no_id:
            print(f"  {name}: dropped {no_id} records with no identity")
        missing = sum(not os.path.isfile(os.path.join(D, r["image"])) for r in records)
        key = None
        if name in DEDUP_DATASETS:
            key = content_keys(D, records)
            shared = Counter(key.values())
            n_dup = sum(c for c in shared.values() if c > 1)
            print(f"  {name}: {n_dup} of {len(key)} files share their bytes with another file; kept on one side")
        train, test = split_two(records, args.frac, args.seed, by_image, name, key)
        parts = {"train": train}
        if name in VAL_DATASETS:  # carve val out of train the same way (test is unchanged)
            parts["train"], parts["val"] = split_two(train, VAL_TRAIN_FRAC, args.seed, by_image, name, key)
        parts["test"] = test

        finish(out_root, name, parts, missing, by_image, args.frac, summary)

    with open(summary_path, "w", newline="") as f:
        cols = ["dataset", "train_ids", "val_ids", "test_ids", "train_imgs", "val_imgs", "test_imgs", "missing_files"]
        w = csv.DictWriter(f, fieldnames=cols, restval="")  # val_* empty for datasets without a val split
        w.writeheader()
        w.writerows(summary)
    if absent:
        print(f"WARNING: summary.csv is incomplete: no split csvs in {out_root} for {', '.join(absent)}; "
              f"run without --only (or with --only {' '.join(absent)}) to generate them", file=sys.stderr)


if __name__ == "__main__":
    main()



# cd ~/Animal_ReID/
# python Datasets/split.py --out Datasets/ 
# python Datasets/split.py --out Datasets/ --only CUB-200-2011 DogFLW   # just these two
# python Datasets/split.py --out Datasets/ --only ELPephants
# python Datasets/split.py --out Datasets/ --only Animal_Pose AnimalWeb CUB-200-2011 DogFLW   # keypoint datasets -> Datasets/Animal_Parts/<dataset>/


