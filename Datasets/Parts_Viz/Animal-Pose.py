"""Animal-Pose dataset: 20 body keypoints + bbox (COCO-like keypoints.json).

For each sampled image two panels are drawn side by side:
  left  : image with keypoints labelled with names from `Landmark_points`, coloured by body part,
          plus the animal bounding box(es)
  right : per-body-part merged heatmaps (one colour per part) blended over the image

Images are looked up by file stem under the dataset root: the VOC part in
VOCtrainval_25-May-2011/JPEGImages/ and the rest in animalpose_image_part2/<class>/.
"""
import json
import os
from collections import defaultdict

from utils import draw_pair, get_args, pair_grid, sample, save_figure

DATASET = "Animal_Pose"
# https://arxiv.org/pdf/1908.05806v2
# https://sites.google.com/view/animal-pose/


### 20 Points (order of keypoints in keypoints.json)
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

# body part -> (1-based keypoint ids, heatmap shape, colour, sigma scale)
#   polygon : filled area spanned by the points
#   chain   : polyline through the points in the given order (limbs)
#   sigma scale : multiplier on the heatmap spread for this part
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

def main():
    a = get_args()
    root = os.path.join(a.root, DATASET)
    ann = json.load(open(os.path.join(root, "keypoints.json")))
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    assert len(ann["categories"][0]["keypoints"]) == len(Landmark_points)

    # index image files on disk by stem (json uses .jpg/.jpeg inconsistently)
    on_disk = {}
    for dp, dirs, fs in os.walk(root):
        # VOC: segmentation masks share stems with JPEGImages/*.jpg -> skip them
        dirs[:] = [d for d in dirs if not d.startswith("Segmentation")]
        for f in fs:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                on_disk[os.path.splitext(f)[0]] = os.path.join(dp, f)

    per_img = defaultdict(list)
    for an in ann["annotations"]:
        per_img[str(an["image_id"])].append(an)

    candidates = []
    for img_id, fname in ann["images"].items():
        path = on_disk.get(os.path.splitext(fname)[0])
        if path and per_img.get(img_id):
            candidates.append((path, per_img[img_id]))
    print(f"{len(candidates)} / {len(ann['images'])} annotated images found on disk")

    chosen = sample(candidates, a.n, a.seed)
    fig, pairs = pair_grid(len(chosen), a.cols)
    for (ax_img, ax_hm), (path, anns) in zip(pairs, chosen):
        instances = [(an["keypoints"], an["bbox"]) for an in anns]  # bbox is [x0, y0, x1, y1]
        cls = ",".join(sorted({cats[an["category_id"]] for an in anns}))
        draw_pair(ax_img, ax_hm, path, instances, Landmark_points, PART_GROUPS,
                  f"{os.path.basename(path)} [{cls}]", hm_title="body-part heatmap",
                  show_labels=not a.no_labels)

    save_figure(fig, os.path.join(a.out, "Animal-Pose.png"),
                "Animal-Pose (20 keypoints) - keypoints | body-part heatmaps", PART_GROUPS)


if __name__ == "__main__":
    main()
