"""Identity-disjoint 70/30 train/test splits for the animal datasets under ROOT.

70% of the identities go to train and 30% to test, with no identity in both.
In datasets with several species, the split is made per species so that each
species keeps the same 70/30 ratio.

Output:  ROOT/splits/<dataset>/{train,test}.csv  and  ROOT/splits/summary.csv
CSV columns: image (path relative to the dataset folder), id, species, bbox (x,y,w,h or empty)
Keypoint datasets (Animal_Pose, AnimalWeb, CUB-200-2011, DogFLW) add one column per PART_GROUPS
group of the matching Parts_Viz/<dataset>.py, holding "x,y,v;x,y,v;..." in the group's point
order (v = visibility, 0 = not annotated).

Keypoints Dataset: 
    Animal_Pose     the image (no individual ids): one row per animal, but all animals of an image
                    go to the same split; animals with no visible keypoint are dropped
    AnimalWeb       no identity split: images are split 70/30 within each species
    CUB-200-2011    no identity split: images are split 70/30 (id column = bird class)
    DogFLW          no identity split: images are split 70/30 (id column = dog breed, the ImageNet
                    synset in the file name); the dataset's own train and test are pooled
  

Identity used per dataset:
  Amur Tigers      tiger id from reid_list_train.csv (the test list has no ids, so it is skipped)
  (Only train has annotated iamges, with 3392 images, but annotations and id is only avail for 1892 images).  

  GZCD             individual_id (annotations without one are skipped)
  iPanda-50        panda folder
  Petface_dog      dog folder (all 71613 dogs; the official closed-set split is not used),
                   extra columns breed, gender
  Pigeons          pigeon id from Pigeons/annotations.csv (one image per box crop, 58 ids over 3 videos)
  SealID           seal class_id; full images and patches are split separately
  whaleshark.coco  annotation "name"
"""
import argparse
import csv
import importlib.util
import json
import math
import os
import random
import sys
from collections import defaultdict

# Landmark_points / PART_GROUPS come from the Parts_Viz scripts so the splits stay in sync with them
_PARTS_VIZ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Parts_Viz")
sys.path.insert(0, _PARTS_VIZ)  # the Parts_Viz scripts import their sibling utils.py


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
def rec(image, id_, species="", bbox=None):
    """bbox is x, y, w, h."""
    return {"image": image, "id": str(id_), "species": species,
            "bbox": "" if bbox is None else ",".join(str(round(v)) for v in bbox)}


def xyxy_to_xywh(b):
    """None when the box is missing (a few DogFLW labels hold ['', '', '', ''])."""
    if len(b) != 4 or not all(str(v).strip() for v in b):
        return None
    x0, y0, x1, y1 = map(float, b)
    return [x0, y0, x1 - x0, y1 - y0]


def add_parts(r, kpts, mod):
    """One column per PART_GROUPS group of `mod`: "x,y,v;x,y,v;..." in the group's point order.
    v is the visibility flag (0 = not annotated); points without a flag are visible.
    Non-finite points (NaN in two DogFLW labels) are written as 0,0,0: not annotated."""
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


def animal_pose(d):
    data = json.load(open(os.path.join(d, "keypoints.json")))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    voc = set(os.listdir(os.path.join(d, "VOCtrainval_25-May-2011/JPEGImages")))
    part2 = {f: s for s in os.listdir(os.path.join(d, "animalpose_image_part2"))
             for f in os.listdir(os.path.join(d, "animalpose_image_part2", s))}
    out = []
    for a in data["annotations"]:
        name = data["images"][str(a["image_id"])]
        if name in voc:
            path = f"VOCtrainval_25-May-2011/JPEGImages/{name}"
        elif name in part2:
            path = f"animalpose_image_part2/{part2[name]}/{name}"
        else:
            continue
        if not any(k[2] > 0 for k in a["keypoints"]):  # boxed but never labelled
            continue
        sp = cats[a["category_id"]]
        r = rec(path, os.path.splitext(name)[0], sp, xyxy_to_xywh(a["bbox"]))  # json bbox is x0, y0, x1, y1
        out.append(add_parts(r, a["keypoints"], _ap))
    return out


def animal_web(d):
    """One record per image with all 9 landmarks; id is the image itself (no identity split)."""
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
        out.append(add_parts(r, kpts, _aw))
    return out


def cub(d):
    base = os.path.join(d, "CUB_200_2011")
    table = lambda n: [l.split() for l in open(os.path.join(base, n)) if l.strip()]
    bboxes = {r[0]: list(map(float, r[1:])) for r in table("bounding_boxes.txt")}  # x, y, w, h
    parts = defaultdict(lambda: [[0.0, 0.0, 0] for _ in _cub.Landmark_points])
    for img_id, pid, x, y, v in table("parts/part_locs.txt"):
        parts[img_id][int(pid) - 1] = [float(x), float(y), int(v)]
    out = []
    for img_id, path in table("images.txt"):
        r = rec(f"CUB_200_2011/images/{path}", path.split("/")[0], "bird", bboxes[img_id])
        out.append(add_parts(r, parts[img_id], _cub))
    return out


def dogflw(d):
    """Images with a labels/<stem>.json (46 landmarks + face bbox); train and test pooled."""
    out = []
    for s in ("train", "test"):
        for f in sorted(os.listdir(os.path.join(d, s, "images"))):
            lbl = os.path.join(d, s, "labels", os.path.splitext(f)[0] + ".json")
            if not f.lower().endswith(IMG_EXT) or not os.path.isfile(lbl):
                continue
            j = json.load(open(lbl))
            r = rec(f"{s}/images/{f}", f.split("_")[0], "dog", xyxy_to_xywh(j["bounding_boxes"]))
            out.append(add_parts(r, j["landmarks"], _dog))
    return out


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
        x["breed"], x["gender"] = ann[dog]["Breed"], ann[dog]["Gender"]
        out.append(x)
    return out


def sealid_full(d):
    out = []
    with open(os.path.join(d, "full images/annotation.csv")) as f:
        for r in csv.DictReader(f):
            out.append(rec(f"full images/source_{r['reid_split']}/{r['file']}", r["class_id"], "ringed_seal"))
    return out


def sealid_patches(d):
    out = []
    with open(os.path.join(d, "patches/annotation.csv")) as f:
        for r in csv.DictReader(f):
            out.append(rec(f"patches/source/{r['file']}", r["class_id"], "ringed_seal"))
    return out


def whaleshark(d):
    out = []
    for s in ("train", "val", "test"):
        data = json.load(open(os.path.join(d, f"annotations/instances_{s}2020.json")))
        files = {im["id"]: im["file_name"] for im in data["images"]}
        for a in data["annotations"]:
            out.append(rec(f"images/{s}2020/{files[a['image_id']]}", a["name"], "whale_shark", a["bbox"]))
    return out


def split_ids(records, frac, seed):
    """Shuffle identities within each species and send the first `frac` of them to train.
    An id seen with several species (an Animal_Pose image holding a cat and a dog) is counted
    under the first one only, so all its records land on the same side.

    Ids that appear together in one image (GZCD images often hold several zebras) are linked,
    and each linked group goes wholly to one side so no image is in both train and test. Groups
    are taken largest first (shuffled among equal sizes) and added to train while they fit under
    the target id count; with one id per image this is exactly ids[:target]."""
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
        a = first_in_image.setdefault(r["image"], r["id"])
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
    rng = random.Random(seed)
    train, placed = set(), set()
    for sp in sorted(by_species):
        ids = sorted(by_species[sp])
        rng.shuffle(ids)
        target = round(frac * len(ids))
        order = []
        for id_ in ids:
            g = find(id_)
            if g not in placed:
                placed.add(g)
                order.append(g)
        # big groups first so they still fit (stable sort keeps the shuffle among equal sizes)
        order.sort(key=lambda g: -len(groups[g] & by_species[sp]))
        n = 0
        for g in order:
            members = groups[g] & by_species[sp]
            if n + len(members) <= target:
                train.update(groups[g])
                n += len(members)
    return train


def split_images(records, frac, seed):
    """Indices of the train records: shuffle images within each species, first `frac` to train."""
    by_species = defaultdict(list)
    for i, r in enumerate(records):
        by_species[r["species"]].append(i)
    rng = random.Random(seed)
    train = set()
    for sp in sorted(by_species):
        idx = by_species[sp]
        rng.shuffle(idx)
        train.update(idx[:round(frac * len(idx))])
    return train


def write(path, rows):
    fields = ["image", "id", "species", "bbox"]
    fields += [k for k in (rows[0] if rows else {}) if k not in fields]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

# (output name, dataset folder, loader, split by image instead of by identity)
DATASETS = [
    ("Amur Tigers", "Amur Tigers", amur_tigers, False),
    ("Animal_Pose", "Animal_Pose", animal_pose, False),
    ("AnimalWeb", "AnimalWeb", animal_web, False),  # id is the image itself, so this is per image too
    ("CUB-200-2011", "CUB-200-2011", cub, True),
    ("DogFLW", "DogFLW", dogflw, True),
    ("GZCD", "GZCD", gzcd, False),
    ("iPanda-50", "iPanda-50", ipanda, False),
    ("Pigeons", "Pigeons", pigeons, False),
    ("Petface_dog", "Petface", petface_dog, False),
    ("SealID_full", "SealID", sealid_full, False),
    ("SealID_patches", "SealID", sealid_patches, False),
    ("whaleshark.coco", "whaleshark.coco", whaleshark, False),
]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=ROOT)
    p.add_argument("--out", default=None, help="default: <root>/splits")
    p.add_argument("--frac", type=float, default=TRAIN_FRAC)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--only", nargs="+", default=None, metavar="NAME",
                   help="regenerate only these datasets (output names); other summary rows are kept")
    args = p.parse_args()
    out_root = args.out or os.path.join(args.root, "splits")
    names = [d[0] for d in DATASETS]
    assert not args.only or set(args.only) <= set(names), f"--only takes names from {names}"

    summary_path = os.path.join(out_root, "summary.csv")
    old = {}
    if args.only and os.path.isfile(summary_path):
        old = {r["dataset"]: r for r in csv.DictReader(open(summary_path))}

    summary = []
    for name, folder, loader, by_image in DATASETS:
        if args.only and name not in args.only:
            if name in old:
                summary.append(old[name])
            continue
        D = os.path.join(args.root, folder)
        records = loader(D)
        missing = sum(not os.path.isfile(os.path.join(D, r["image"])) for r in records)
        if by_image:
            train_idx = split_images(records, args.frac, args.seed)
            train = [r for i, r in enumerate(records) if i in train_idx]
            test = [r for i, r in enumerate(records) if i not in train_idx]
        else:
            train_ids = split_ids(records, args.frac, args.seed)
            train = [r for r in records if r["id"] in train_ids]
            test = [r for r in records if r["id"] not in train_ids]
            assert not {r["id"] for r in train} & {r["id"] for r in test}
        assert not {r["image"] for r in train} & {r["image"] for r in test}, f"{name}: image in both splits"

        os.makedirs(os.path.join(out_root, name), exist_ok=True)
        write(os.path.join(out_root, name, "train.csv"), train)
        write(os.path.join(out_root, name, "test.csv"), test)

        row = {"dataset": name,
               "train_ids": len({r["id"] for r in train}), "test_ids": len({r["id"] for r in test}),
               "train_imgs": len(train), "test_imgs": len(test), "missing_files": missing}
        summary.append(row)
        print("  ".join(f"{k}={v}" for k, v in row.items()))

    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()



# cd ~/Animal_ReID/
# python Datasets/split.py --out Datasets/ 
# python Datasets/split.py --out Datasets/ --only CUB-200-2011 DogFLW   # just these two

# dataset=iPanda-50  train_ids=35  test_ids=15  train_imgs=4317  test_imgs=2557  missing_files=0
# dataset=Amur Tigers  train_ids=75  test_ids=32  train_imgs=1414  test_imgs=473  missing_files=0
# dataset=Animal_Pose  train_ids=3223  test_ids=1382  train_imgs=4205  test_imgs=1869  missing_files=0
# dataset=AnimalWeb  train_ids=245  test_ids=105  train_imgs=15765  test_imgs=6686  missing_files=0
# dataset=CUB-200-2011  train_ids=200  test_ids=200  train_imgs=8252  test_imgs=3536  missing_files=0
# dataset=DogFLW  train_ids=120  test_ids=120  train_imgs=3034  test_imgs=1301  missing_files=0
# dataset=GZCD  train_ids=441  test_ids=189  train_imgs=4623  test_imgs=1314  missing_files=0
# dataset=SealID_full  train_ids=40  test_ids=17  train_imgs=1490  test_imgs=590  missing_files=0
# dataset=SealID_patches  train_ids=43  test_ids=18  train_imgs=4223  test_imgs=2330  missing_files=0
# dataset=whaleshark.coco  train_ids=380  test_ids=163  train_imgs=5773  test_imgs=1920  missing_files=0