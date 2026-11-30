import pandas as pd
import os
import sys
import math
import importlib.util
from PIL import Image, ImageDraw
import numpy as np 


def fmt_box(bbox):
    """x,y,w,h as split.py writes it: up to 2 decimals, trailing zeros dropped (12, 12.5, 12.34)."""
    return ",".join(f"{round(float(v), 2) + 0.0:.2f}".rstrip("0").rstrip(".") for v in bbox)

ROOT = "/data/priyank/synthetic/Animals"
HERE = os.path.dirname(os.path.abspath(__file__))
ANIMAL_WEB = False
ANIMAL_POSE = False    
CUB_200_2011 = False 
DogFLW = False
OTHER=True 


def sample_load_image(path, points, box=None, radius = 4 , name='temp'):
    img = Image.open(path).convert("RGB")
    # landmarks lie inside the image; warn, do not fail: some annotations sit just off the border
    W, H = img.size
    outside = [p for p in points if not (-1 <= p[0] <= W + 1 and -1 <= p[1] <= H + 1)]
    if outside:
        print(f"[warn] {name}: {len(outside)} landmarks outside the {W}x{H} image {path}: {outside}")
    draw = ImageDraw.Draw(img)
    for x, y, *v in points:  # points may be x,y or x,y,v
        if v and v[0] == 0:  # not annotated: stored as 0,0
            continue
        # Bounding box: (left, top, right, bottom)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="red", outline="white")
    
    if box is not None:  # empty bbox (a few DogFLW labels have none): save the full image
        x,y,w,h = box
        img = img.crop((x - radius, y - radius, x + w + radius, y + h + radius))
    img.save(f"{name}.png")



def break_coordinates(points):
    points = points.split(";")
    points = [e.split(",") for e in points]
    points = [[float(x) for x in e] for e in points]
    return points

def verify_neg_coordinates(df, Groups, csv, wholeObject=False):
    # per row: every point is x,y (or x,y,v with v in {0,1}) and finite, and the bbox is
    # x,y,w,h with w,h >= 0 that matches the extent of all landmarks (rounded)
    for _, r in df.iterrows():
        pts = []
        for g in Groups:
            for p in break_coordinates(r[g]):
                assert len(p) in (2, 3) and all(math.isfinite(c) for c in p) \
                    and (len(p) == 2 or p[2] in (0, 1)), f"{csv}/{g}: malformed point {p} in {r.image}"
                pts.append(p)
        if not isinstance(r.bbox, str):  # empty bbox, allowed only where expected_cols leaves it out
            continue
        bx, by, bw, bh = [float(v) for v in r.bbox.split(",")]
        assert bw >= 0 and bh >= 0, f"{csv}: negative bbox {r.image}"
        if not wholeObject:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            assert abs(bx - min(xs)) <= 1 and abs(by - min(ys)) <= 1, f"{csv}: bbox origin {r.image}"
            assert abs(bx + bw - max(xs)) <= 2 and abs(by + bh - max(ys)) <= 2, f"{csv}: bbox size {r.image}"

def verify_match_annotations(df, raw_kpts, csv, part_groups, LANDMARK_POINTS, name, n=500):
    """CSV keypoints match the raw annotation, point by point, in PART_GROUPS order.
    raw_kpts(row) returns that row's raw keypoints: K x 2 (x, y) or K x 3 (x, y, v).
    When both sides carry a visibility flag, it must match too."""
    for _, r in df.sample(n=min(n, len(df)), random_state=0).iterrows():
        raw = raw_kpts(r)
        assert len(raw) == LANDMARK_POINTS, f"{csv}: {r.image} raw annotation has {len(raw)} points"
        n_csv = sum(len(break_coordinates(r[g])) for g in part_groups)
        assert n_csv == LANDMARK_POINTS, f"{csv}: {r.image} csv has {n_csv} points"
        for g, (ids, *_) in part_groups.items():
            pts = break_coordinates(r[g])
            assert len(pts) == len(ids), f"{csv}/{g}: {r.image} has {len(pts)} points, expected {len(ids)}"
            for p, i in zip(pts, ids):
                k = raw[i - 1]
                if not (math.isfinite(float(k[0])) and math.isfinite(float(k[1]))):  # NaN in the raw label
                    assert p == [0.0, 0.0, 0.0], f"{csv}/{g}: {r.image} point {i} is NaN in raw, csv has {p}"
                    continue
                assert abs(p[0] - float(k[0])) < 0.01 and abs(p[1] - float(k[1])) < 0.01, \
                    f"{csv}/{g}: {r.image} point {i} {p[:2]} differs from raw {list(k[:2])}"
                if len(p) > 2 and len(k) > 2:
                    assert int(p[2]) == int(k[2]), f"{csv}/{g}: {r.image} point {i} visibility differs"
    print(f"[ok] {name} {csv}: {len(df)} rows, {df.image.nunique()} images, {df.species.nunique()} species")


#### ANIMAL_WEB | ANIMAL_POSE | CUB_200_2011 | DogFLW
def validate(df, csv, cols_dict={}, expected_cols=None, AW_DIR=None, Groups=None, repeated_row=False ):
    for col , val in cols_dict.items():
        assert all(df[col].apply(lambda x: len(x.split(";")) == val,1))

    if not repeated_row:
        assert len(df.image.unique()) == len(df)
        assert len(df.id.unique()) == len(df), f"{csv}: duplicate ids"
    assert not df[expected_cols].isnull().any().any(), f"{csv}: empty cells"
    
    # all images (not just the sample) and their .pts files exist
    missing = [p for p in df.image if not os.path.isfile(os.path.join(AW_DIR, p))]
    assert not missing, f"{csv}: {len(missing)} missing images, e.g. {missing[0]}"
    
    sample_row = df.sample(n=1)
    path = os.path.join(AW_DIR, sample_row.image.item())
    assert os.path.exists(path)
    box = sample_row.bbox
    
    Points = []
    for col in Groups:
        Points += break_coordinates(sample_row[col].item())
    box = break_coordinates(box.item())[0] if isinstance(box.item(), str) else None
    sample_load_image(path, Points, box=box, name=csv)
        

#### OTHER
def validate2(df, csv, expected_cols=None, AW_DIR=None,):
    # one row per image, except GZCD: one row per animal, several animals per image
    # assert not df.duplicated(['image']).any(), f"{csv}: duplicate rows"
    assert not df.duplicated(['image', 'bbox']).any(), f"{csv}: duplicate rows"
    assert not df[expected_cols].isnull().any().any(), f"{csv}: empty cells"

    # all images (not just the sample) and their .pts files exist
    missing = [p for p in df.image if not os.path.isfile(os.path.join(AW_DIR, p))]
    assert not missing, f"{csv}: {len(missing)} missing images, e.g. {missing[0]}"
    
    sample_row = df.sample(n=1)
    path = os.path.join(AW_DIR, sample_row.image.item())
    assert os.path.exists(path)
    
    Image.open(path).convert("RGB").save(f"{csv}.png")
    
        


        


if ANIMAL_WEB:
    Groups = ["Left Eyes", "Right Eyes", "Nose", "Mouth"]
    expected_cols = ['image', 'id', 'species', 'bbox'] + Groups
    
    AW_DIR = os.path.join(ROOT, 'AnimalWeb')
    LANDMARK_POINTS = 9
    ### 9 Points
    PART_GROUPS = {
        "Left Eyes":  ([1, 2],       "chain",   "red",     1.0),
        "Right Eyes": ([3, 4],       "chain",   "red",     1.0),
        "Nose":       ([5],          "polygon", "lime",    1.0),
        "Mouth":       ([6, 7, 8, 9], "polygon", "magenta", 1.0),
    }

    def read_pts(path):
        lines = open(path).read().splitlines()
        start = lines.index("{") + 1
        end = lines.index("}", start) if "}" in lines[start:] else len(lines)
        return np.array([[float(v) for v in l.split()] for l in lines[start:end] if l.strip()])

    cols_dict= {'Left Eyes': 2, 'Right Eyes': 2, 'Mouth': 4 }
    # ---- train vs test ----
    tr = pd.read_csv('Datasets/AnimalWeb/train.csv')
    validate(tr, csv='train', cols_dict=cols_dict, expected_cols=expected_cols, AW_DIR=AW_DIR, Groups=Groups)
    verify_neg_coordinates(tr, Groups, csv='train')
    aw_raw = lambda r: read_pts(os.path.join(AW_DIR, r.image[:-4] + ".pts"))
    verify_match_annotations(tr, aw_raw, 'train', PART_GROUPS, LANDMARK_POINTS, 'AnimalWeb')

    te = pd.read_csv('Datasets/AnimalWeb/test.csv')
    validate(te, csv='test', cols_dict=cols_dict, expected_cols=expected_cols, AW_DIR=AW_DIR, Groups=Groups)
    verify_neg_coordinates(te, Groups, csv='test')
    verify_match_annotations(te, aw_raw, 'test', PART_GROUPS, LANDMARK_POINTS, 'AnimalWeb')

    # no image in both splits
    assert not set(tr.image) & set(te.image), "AnimalWeb: image in both train and test"
    # 70/30 ratio overall (allow +-2% for per-species rounding)
    frac = len(tr) / (len(tr) + len(te))
    assert 0.68 <= frac <= 0.72, f"AnimalWeb: train fraction {frac:.3f}"
    # test only has species that are also in train
    assert set(te.species) <= set(tr.species), "AnimalWeb: species only in test"

    # together the splits cover every image on disk that has a 9-point .pts file
    aw_dir = os.path.join(ROOT, 'AnimalWeb', 'animal_dataset_v1_clean_check')
    on_disk = {f"animal_dataset_v1_clean_check/{f}" for f in os.listdir(aw_dir)
               if f.endswith(".jpg") and os.path.isfile(os.path.join(aw_dir, f[:-4] + ".pts"))
               and len(read_pts(os.path.join(aw_dir, f[:-4] + ".pts"))) == LANDMARK_POINTS}
    covered = set(tr.image) | set(te.image)
    assert covered == on_disk, f"AnimalWeb: splits cover {len(covered)} images, disk has {len(on_disk)}"

    


if ANIMAL_POSE:
    AW_DIR = os.path.join(ROOT, 'Animal_Pose')
    LANDMARK_POINTS = 20
    
    Landmark_points = {
        1: 'Left Eye',
        2: 'Right Eye',
        3: 'Nose',
        4: 'Left Ear',
        5: 'Right Ear',

        6: 'Left Front Elbow',
        7: 'Right Front Elbow',
        8: 'Left Back Elbow',
        9: 'Right Back Elbow',

        10: 'Left Front Knee',
        11: 'Right Front Knee',
        12: 'Left Back Knee',
        13: 'Right Back Knee',

        14: 'Left Front Paw',
        15: 'Right Front Paw',
        16: 'Left Back Paw',
        17: 'Right Back Paw',

        18: 'Throat',
        19: 'Withers',
        20: 'Tail Base',
    }

    PART_GROUPS = {
        "Left Eyes":       ([1],          "polygon", "red",        1.0),
        "Right Eyes":      ([2],          "polygon", "red",        1.0),

        "Nose":            ([3],          "polygon", "lime",       1.0),

        "Left Ear":        ([4],          "polygon", "blue",       2.0),
        "Right Ear":       ([5],          "polygon", "blue",       2.0),

        "Neck":            ([18, 19],     "chain",   "orange",     1.0),
        "Tail":           ([20],          "polygon", "gold",       1.0),
        
        "Left Front Leg":  ([6, 10, 14],  "chain",   "cyan",       1.0),
        "Right Front Leg": ([7, 11, 15],  "chain",   "cyan",       1.0),
        "Left Back Leg":   ([8, 12, 16],  "chain",   "cyan",       1.0),
        "Right Back Leg":  ([9, 13, 17],  "chain",   "cyan",       1.0),
    }


    Groups = list(PART_GROUPS.keys())
    expected_cols = ['image', 'id', 'species', 'bbox'] + Groups
    cols_dict= {e : len(v[0]) for e,v in PART_GROUPS.items()}

    # raw keypoints per animal, keyed by (relative image path, bbox as written by split.py: x,y,w,h
    # to 2 decimals). keypoints.json holds bare file names, which are not guaranteed unique across
    # folders, so each is resolved to its full path the way split.animal_pose_path does it
    # an image can hold several animals; within one image the bboxes are unique
    import json
    from collections import defaultdict
    kp_json = json.load(open(os.path.join(AW_DIR, 'keypoints.json')))
    ap_cats = {c['id']: c['name'] for c in kp_json['categories']}
    voc_dir, part2_dir = 'VOCtrainval_25-May-2011/JPEGImages', 'animalpose_image_part2'
    ap_index = defaultdict(list)
    for f in os.listdir(os.path.join(AW_DIR, voc_dir)):
        ap_index[f].append(f"{voc_dir}/{f}")
    for sp in os.listdir(os.path.join(AW_DIR, part2_dir)):
        for f in os.listdir(os.path.join(AW_DIR, part2_dir, sp)):
            ap_index[f].append(f"{part2_dir}/{sp}/{f}")

    def ap_path(name, species):
        paths = ap_index.get(name, [])
        voc = [p for p in paths if p.startswith(voc_dir)]
        if voc:
            return voc[0]
        if len(paths) == 1:
            return paths[0]
        same = [p for p in paths if p.split('/')[1] == species]
        return same[0] if len(same) == 1 else None

    ap_ann = {}
    for a in kp_json['annotations']:
        path = ap_path(kp_json['images'][str(a['image_id'])], ap_cats[a['category_id']])
        if path is None:  # not on disk, or the name is ambiguous (split.py skips those too)
            continue
        x0, y0, x1, y1 = map(float, a['bbox'])  # json bbox is x0, y0, x1, y1
        key = (path, fmt_box([x0, y0, x1 - x0, y1 - y0]))
        assert key not in ap_ann, f"Animal_Pose: two annotations share {key}"
        ap_ann[key] = a['keypoints']
    ap_raw = lambda r: ap_ann[(r.image, r.bbox)]

    # ---- train vs test ----
    tr = pd.read_csv('Datasets/Animal_Pose/train.csv')
    validate(tr, csv='train', cols_dict=cols_dict, expected_cols=expected_cols, AW_DIR=AW_DIR, Groups=Groups, repeated_row=True)
    verify_neg_coordinates(tr, Groups, csv='train', wholeObject=True)
    verify_match_annotations(tr, ap_raw, 'train', PART_GROUPS, LANDMARK_POINTS, 'Animal_Pose')

    te = pd.read_csv('Datasets/Animal_Pose/test.csv')
    validate(te, csv='test', cols_dict=cols_dict, expected_cols=expected_cols, AW_DIR=AW_DIR, Groups= Groups, repeated_row=True)
    verify_neg_coordinates(te, Groups, csv='test', wholeObject=True)
    verify_match_annotations(te, ap_raw, 'test', PART_GROUPS, LANDMARK_POINTS, 'Animal_Pose')


    # no image in both splits (all animals of an image share one side)
    assert not set(tr.image) & set(te.image), "Animal_Pose: image in both train and test"
    # 70/30 ratio of images (the split is by image; allow +-2% for per-species rounding)
    frac = tr.image.nunique() / (tr.image.nunique() + te.image.nunique())
    assert 0.68 <= frac <= 0.72, f"Animal_Pose: train image fraction {frac:.3f}"
    # test only has species that are also in train
    assert set(te.species) <= set(tr.species), "Animal_Pose: species only in test"

    # together the splits hold every annotated animal whose image is on disk and that has at least
    # one visible keypoint, each exactly once (keyed by relative path + bbox, as in ap_ann; ap_ann
    # only holds annotations whose path resolved, i.e. whose image is on disk)
    expected = {k for k, kp in ap_ann.items() if any(p[2] > 0 for p in kp)}
    both = pd.concat([tr, te])
    # the id is the image path without extension, so equal file names in two folders stay distinct
    assert (both.id == both.image.str.rsplit('.', n=1).str[0]).all(), "Animal_Pose: id is not the image path"
    rows = list(zip(both.image, both.bbox))
    covered = set(rows)
    assert len(rows) == len(covered), f"Animal_Pose: {len(rows) - len(covered)} animals listed twice"
    assert covered == expected, (f"Animal_Pose: splits hold {len(covered)} animals, expected {len(expected)} "
                                 f"({len(expected - covered)} missing, {len(covered - expected)} extra)")
    print(f"[ok] Animal_Pose splits: {len(covered)} animals, {both.image.nunique()} images, "
          f"train image fraction {frac:.3f}")



if CUB_200_2011:
    AW_DIR = os.path.join(ROOT, 'CUB-200-2011')
    LANDMARK_POINTS = 15
    
    PART_GROUPS = {
        "Left Eye":   ([7],         "polygon", "red",        1.0),
        "Right Eye":  ([11],        "polygon", "red",        1.0),
        
        "Beak":       ([2],         "polygon", "lime",       1.0),
        "Head":       ([6, 5, 10],  "chain",   "blue",       1.0),

        "Throat":     ([15],        "polygon", "orange",     1.0),
        
        "Breast":     ([4],         "polygon", "gold",       1.0),
        
        "Belly":      ([3],         "polygon", "yellow",     1.0),
        
        "Back":       ([1],         "polygon", "cyan",       1.0),
        
        "Left Wing":  ([9],         "polygon", "dodgerblue", 2.0),
        "Right Wing": ([13],        "polygon", "dodgerblue", 2.0),

        "Left Leg":   ([8],         "polygon", "magenta",    1.0),
        "Right Leg":  ([12],        "polygon", "magenta",    1.0),

        "Tail":       ([14],        "polygon", "chocolate",  1.0),
    }


    Groups = list(PART_GROUPS.keys())
    expected_cols = ['image', 'id', 'species', 'bbox'] + Groups
    cols_dict= {e : len(v[0]) for e,v in PART_GROUPS.items()}

    # raw part locations per image, keyed by the csv image path (CUB has one bird per image):
    # parts/part_locs.txt rows are "<image id> <part id> x y visible"; not-visible parts are 0,0,0
    CUB_DIR = os.path.join(AW_DIR, 'CUB_200_2011')
    table = lambda n: [l.split() for l in open(os.path.join(CUB_DIR, n)) if l.strip()]
    cub_path = {i: f"CUB_200_2011/images/{p}" for i, p in table('images.txt')}
    cub_bbox = {cub_path[r[0]]: fmt_box(r[1:]) for r in table('bounding_boxes.txt')}  # x,y,w,h
    cub_ann = {p: [[0.0, 0.0, 0]] * LANDMARK_POINTS for p in cub_path.values()}
    for img_id, pid, x, y, v in table('parts/part_locs.txt'):
        kp = list(cub_ann[cub_path[img_id]])
        kp[int(pid) - 1] = [float(x), float(y), int(v)]
        cub_ann[cub_path[img_id]] = kp
    cub_raw = lambda r: cub_ann[r.image]

    # ---- train vs test ----
    # ids are bird classes (shared across images), so only the images must be unique
    tr = pd.read_csv('Datasets/CUB-200-2011/train.csv')
    validate(tr, csv='train', cols_dict=cols_dict, expected_cols=expected_cols, AW_DIR=AW_DIR, Groups=Groups, repeated_row=True)
    assert tr.image.is_unique, "CUB-200-2011 train: duplicate images"
    verify_neg_coordinates(tr, Groups, csv='train', wholeObject=True)
    verify_match_annotations(tr, cub_raw, 'train', PART_GROUPS, LANDMARK_POINTS, 'CUB-200-2011')

    te = pd.read_csv('Datasets/CUB-200-2011/test.csv')
    validate(te, csv='test', cols_dict=cols_dict, expected_cols=expected_cols, AW_DIR=AW_DIR, Groups=Groups, repeated_row=True)
    assert te.image.is_unique, "CUB-200-2011 test: duplicate images"
    verify_neg_coordinates(te, Groups, csv='test', wholeObject=True)
    verify_match_annotations(te, cub_raw, 'test', PART_GROUPS, LANDMARK_POINTS, 'CUB-200-2011')

    # no image in both splits
    assert not set(tr.image) & set(te.image), "CUB-200-2011: image in both train and test"
    # 70/30 ratio of images
    frac = len(tr) / (len(tr) + len(te))
    assert 0.68 <= frac <= 0.72, f"CUB-200-2011: train fraction {frac:.3f}"
    # every csv bbox is the image's bounding_boxes.txt entry (x,y,w,h to 2 decimals)
    both = pd.concat([tr, te])
    bad = [i for i, b in zip(both.image, both.bbox) if cub_bbox[i] != b]
    assert not bad, f"CUB-200-2011: {len(bad)} bboxes differ from bounding_boxes.txt, e.g. {bad[0]}"
    # together the splits cover every image in images.txt exactly once
    assert set(both.image) == set(cub_path.values()), \
        f"CUB-200-2011: splits cover {both.image.nunique()} images, images.txt has {len(cub_path)}"
    print(f"[ok] CUB-200-2011 splits: {len(both)} images, {both.id.nunique()} classes, "
          f"train fraction {frac:.3f}")

    
if DogFLW:
    AW_DIR = os.path.join(ROOT, 'DogFLW')
    LANDMARK_POINTS = 46
    
    PART_GROUPS = {
        "Right Ear": ([1, 3, 5, 7, 9, 11, 13],             "polygon", "blue",    1.0),
        "Left Ear":  ([2, 4, 6, 8, 10, 12, 14],            "polygon", "blue",    1.0),

        "Forehead":  ([15, 16],                        "chain",   "orange",  1.0),
        "Right Eye": ([17, 19, 21, 23],                    "polygon", "red",     1.0),
        "Left Eye":  ([18, 20, 22, 24],                    "polygon", "red",     1.0),
        "Nose":      ([25, 26, 27, 28, 33, 34, 35, 36, 37, 38], "polygon", "lime",    1.0),
        "Mouth":     ([39, 40, 41, 42, 43, 44, 45, 46],    "polygon", "magenta", 1.0),
        "Muzzle":    ([29, 30, 31, 32],                    "polygon", "gold",    1.0),
    }


    Groups = list(PART_GROUPS.keys())
    # bbox is left out: 3 labels hold ['', '', '', ''], so their bbox cell is empty (checked below)
    expected_cols = ['image', 'id', 'species'] + Groups
    cols_dict= {e : len(v[0]) for e,v in PART_GROUPS.items()}

    # raw landmarks + face bbox per image, keyed by the csv image path "<split>/images/<file>":
    # <split>/labels/<stem>.json holds 46 x,y landmarks (no visibility flag) and an x0,y0,x1,y1 box
    import json
    dog_ann = {}
    for split in ('train', 'test'):
        for f in os.listdir(os.path.join(AW_DIR, split, 'images')):
            lbl = os.path.join(AW_DIR, split, 'labels', os.path.splitext(f)[0] + '.json')
            if f.lower().endswith(('.jpg', '.jpeg', '.png')) and os.path.isfile(lbl):
                dog_ann[f"{split}/images/{f}"] = json.load(open(lbl))
    dog_raw = lambda r: dog_ann[r.image]['landmarks']

    def dog_bbox(b):
        """json x0,y0,x1,y1 -> csv "x,y,w,h" (2 decimals); None when the label has no box."""
        if len(b) != 4 or not all(str(v).strip() for v in b):
            return None
        x0, y0, x1, y1 = map(float, b)
        return fmt_box([x0, y0, x1 - x0, y1 - y0])

    # ---- train vs test ----
    # ids are dog breeds (shared across images), so only the images must be unique
    tr = pd.read_csv('Datasets/DogFLW/train.csv')
    validate(tr, csv='train', cols_dict=cols_dict, expected_cols=expected_cols, AW_DIR=AW_DIR, Groups=Groups, repeated_row=True)
    assert tr.image.is_unique, "DogFLW train: duplicate images"
    verify_neg_coordinates(tr, Groups, csv='train', wholeObject=True)  # face bbox: ears stick out of it
    verify_match_annotations(tr, dog_raw, 'train', PART_GROUPS, LANDMARK_POINTS, 'DogFLW')

    te = pd.read_csv('Datasets/DogFLW/test.csv')
    validate(te, csv='test', cols_dict=cols_dict, expected_cols=expected_cols, AW_DIR=AW_DIR, Groups=Groups, repeated_row=True)
    assert te.image.is_unique, "DogFLW test: duplicate images"
    verify_neg_coordinates(te, Groups, csv='test', wholeObject=True)
    verify_match_annotations(te, dog_raw, 'test', PART_GROUPS, LANDMARK_POINTS, 'DogFLW')

    # no image in both splits
    assert not set(tr.image) & set(te.image), "DogFLW: image in both train and test"
    # 70/30 ratio of images
    frac = len(tr) / (len(tr) + len(te))
    assert 0.68 <= frac <= 0.72, f"DogFLW: train fraction {frac:.3f}"
    # every csv bbox is the label's face box (empty exactly where the label has none)
    both = pd.concat([tr, te])
    bad = [i for i, b in zip(both.image, both.bbox)
           if dog_bbox(dog_ann[i]['bounding_boxes']) != (b if isinstance(b, str) else None)]
    assert not bad, f"DogFLW: {len(bad)} bboxes differ from the label json, e.g. {bad[0]}"
    # together the splits cover every image that has a label json, exactly once
    assert set(both.image) == set(dog_ann), \
        f"DogFLW: splits cover {both.image.nunique()} images, {len(dog_ann)} labelled images on disk"
    print(f"[ok] DogFLW splits: {len(both)} images ({both.bbox.isnull().sum()} without bbox), "
          f"{both.id.nunique()} breeds, train fraction {frac:.3f}")

    

if OTHER:
    import csv as csv_mod
    import json
    expected_cols=['image', 'id', 'species']
    IMG_EXT = ('.jpg', '.jpeg', '.png')

    def images_on_disk(D):
        """every jpg / jpeg / png under D (any case), as a path relative to D"""
        return {os.path.relpath(os.path.join(dp, f), D)
                for dp, _, fs in os.walk(D) for f in fs if f.lower().endswith(IMG_EXT)}

    # which images on disk the splits should hold; the rest are left out on purpose:
    #   Amur Tigers     only train/ images listed in reid_list_train.csv (others have no tiger id)
    #   GZCD            only images with at least one annotation that has an individual_id
    #   SealID_full     full images/source_*; patches and segmented copies belong elsewhere / unused
    #   iPanda-50, whaleshark.coco: everything
    def amur_expected(D, disk):
        listed = {f"train/{img}" for _, img in csv_mod.reader(open(os.path.join(D, 'reid_list_train.csv')))}
        return disk & listed

    def gzcd_expected(D, disk):
        meta = json.load(open(os.path.join(D, 'final_metadata.json')))
        paths = {im['uuid']: im['image_path'] for im in meta['images']}
        return disk & {paths[a['image_uuid']] for a in meta['annotations']
                       if a.get('individual_id') and a['image_uuid'] in paths}

    under = lambda *prefixes: (lambda D, disk: {p for p in disk if p.startswith(prefixes)})

    # (output name, dataset folder, expected images, ids can repeat images e.g. several animals per image)
    OTHER_DATASETS = [
        # https://github.com/iPandaDateset/iPanda-50
        ('iPanda-50',       'iPanda-50',       lambda D, disk: disk, 6874, 50),
        
        # https://cvwc2019.github.io/challenge.html
        # https://www.kaggle.com/datasets/quadeer15sh/amur-tiger-reidentification
        ('Amur Tigers',     'Amur Tigers',     amur_expected, 1887, 107),

        # https://doi.org/10.23729/0f4a3296-3b10-40c8-9ad3-0cf00a5a4a53
        ('SealID_full',     'SealID',          under('full images/source_database/', 'full images/source_query/'), 2080, 57),
        
        # https://lila.science/datasets/whale-shark-id
        # ('whaleshark.coco', 'whaleshark.coco', lambda D, disk: disk, 7888, 543 ),
        ('whaleshark.coco', 'whaleshark.coco', lambda D, disk: disk, 7693, 543 ),
        
        # https://huggingface.co/datasets/imageomics/GZCD/blob/main/README.md
        # 23 cateogries, 630 (valid) "individual_id / UUID"
        ('GZCD',            'GZCD',            gzcd_expected, 5937, 630),

        # https://github.com/LucyKuncheva/Animal-Identification-from-Video (crops from Pigeons/prepare_pigeons.py)
        # 61  - 3 (3 ids missing)
        ('Pigeons',         'Pigeons',         under('images/'), 12671, 58),

        # https://github.com/cvl-ut/PetFace (dog only; every image, 70/30 identity-disjoint like the rest)
        ('Petface_dog',     'Petface',         under('images/dog/'), 275068, 71613),
    ]
    
    for dataset, folder, expected_fn, expected_count, expected_class in OTHER_DATASETS:
        tr = pd.read_csv(f'Datasets/{dataset}/train.csv')
        te = pd.read_csv(f'Datasets/{dataset}/test.csv')

        AW_DIR = os.path.join(ROOT, folder)
        validate2(tr, csv=f'{dataset}_train', expected_cols=expected_cols, AW_DIR=AW_DIR)
        validate2(te, csv=f'{dataset}_test', expected_cols=expected_cols, AW_DIR=AW_DIR)

        # no id in both splits; an image in both is only possible with several animals per image
        assert not set(tr.id) & set(te.id), f"{dataset}: id in both train and test"
        shared = set(tr.image) & set(te.image)
        assert len(shared) == 0, f"{dataset}: {len(shared)} images in both train and tes; (different animals of the same image), e.g. {sorted(shared)[0]}"

        # optional val.csv (9:1 of the original train): disjoint from train and test, by id and by image
        val_path = f'Datasets/{dataset}/val.csv'
        va = pd.read_csv(val_path) if os.path.isfile(val_path) else tr.iloc[:0]
        if len(va):
            validate2(va, csv=f'{dataset}_val', expected_cols=expected_cols, AW_DIR=AW_DIR)
            for name, other in (('train', tr), ('test', te)):
                assert not set(va.id) & set(other.id), f"{dataset}: id in both val and {name}"
                assert not set(va.image) & set(other.image), f"{dataset}: image in both val and {name}"
            vfrac = len(set(tr.id)) / (len(set(tr.id)) + len(set(va.id)))
            print(f"     {dataset}: val {len(va)} images / {va.id.nunique()} ids; train share of train+val ids {vfrac:.3f}")

        # together the splits cover every image that should be there (see OTHER_DATASETS), all on disk
        both = pd.concat([tr, va, te])
        assert len(both) == expected_count, f"{dataset}: images ({len(both)}) doesnt match reported vals {expected_count}"
        assert both.id.nunique() == expected_class, f"{dataset}: images ({both.id.nunique()}) doesnt match reported vals {expected_class}#"

        disk = images_on_disk(AW_DIR)
        expected = expected_fn(AW_DIR, disk)
        covered = set(both.image)
        assert not covered - disk, f"{dataset}: {len(covered - disk)} csv images not on disk, e.g. {sorted(covered - disk)[0]}"
        missing = expected - covered
        assert not missing, f"{dataset}: {len(missing)} images not in the splits, e.g. {sorted(missing)[:3]}"
        assert covered <= expected, f"{dataset}: {len(covered - expected)} unexpected images, e.g. {sorted(covered - expected)[0]}"

        # what is on disk but left out on purpose, by folder
        left = pd.Series([os.path.dirname(p) for p in disk - covered], dtype=str).value_counts()
        left_txt = ", ".join(f"{d}: {n}" for d, n in left.head(10).items()) or "none"
        if len(left) > 10:  # PetFace leaves out ~25k verification-only dog folders
            left_txt += f", ... (+{len(left) - 10} more folders, {left.sum()} images in total)"
        frac = len(tr) / len(both)
        print(f"[ok] {dataset}: {len(both)} rows, {len(covered)}/{len(disk)} images on disk, "
              f"{both.id.nunique()} ids, train fraction {frac:.3f}; left out: {left_txt}")

    

        
        
            
        
        
    



# cd ~/Animal_ReID/
# python Datasets/verify.py