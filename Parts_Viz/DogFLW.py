"""DogFLW: 46 dog facial landmarks + face bbox, labels/<stem>.json per image (train/test).

For each sampled image two panels are drawn side by side (cropped around the face):
  left  : image with landmarks labelled with names from `Landmark_points`, coloured by face part,
          plus the face bounding box
  right : per-face-part merged heatmaps (one colour per part) blended over the image
"""
import glob
import json
import os

from utils import draw_pair, get_args, pair_grid, sample, save_figure

DATASET = "DogFLW"
# https://github.com/martvelge/DogFLW/blob/main/README.md

### 46 Points (order of landmarks in labels/*.json)
# Names inferred from plotted indices: odd ids lie on the dog's right side (image left for a
# frontal face), even ids on the dog's left side.
Landmark_points = {
    1: 'Right Ear Base Inner',
    2: 'Left Ear Base Inner',
    3: 'Right Ear Inner Lower',
    4: 'Left Ear Inner Lower',
    5: 'Right Ear Inner Upper',
    6: 'Left Ear Inner Upper',
    7: 'Right Ear Tip',
    8: 'Left Ear Tip',
    9: 'Right Ear Outer Upper',
    10: 'Left Ear Outer Upper',
    11: 'Right Ear Outer Lower',
    12: 'Left Ear Outer Lower',
    13: 'Right Ear Base Outer',
    14: 'Left Ear Base Outer',

    15: 'Right Brow',
    16: 'Left Brow',

    17: 'Right Eye Inner',
    18: 'Left Eye Inner',
    19: 'Right Eye Outer',
    20: 'Left Eye Outer',
    21: 'Right Eye Top',
    22: 'Left Eye Top',
    23: 'Right Eye Bottom',
    24: 'Left Eye Bottom',

    25: 'Nose Bridge',
    
    26: 'Nose Top',
    27: 'Nose Top Right',
    28: 'Nose Top Left',
    29: 'Muzzle Top Right',
    30: 'Muzzle Top Left',
    31: 'Right Cheek',
    32: 'Left Cheek',
    33: 'Nose Center',
    34: 'Right Nostril',
    35: 'Left Nostril',
    36: 'Nose Bottom',
    37: 'Nose Side Right',
    38: 'Nose Side Left',

    39: 'Philtrum',
    40: 'Right Mouth Corner',
    41: 'Left Mouth Corner',
    42: 'Upper Lip',
    43: 'Chin',
    44: 'Lower Lip Right',
    45: 'Lower Lip Left',
    46: 'Lower Lip Center',
}

# face part -> (1-based landmark ids, heatmap shape, colour, sigma scale)
#   polygon : filled area spanned by the points
#   chain   : polyline through the points in the given order
#   sigma scale : multiplier on the heatmap spread for this part
# Earlier groups win where filled polygons overlap (e.g. Nose over Muzzle).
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


def main():
    a = get_args()
    root = os.path.join(a.root, DATASET)
    items = []
    for split in ("train", "test"):
        for lbl in sorted(glob.glob(os.path.join(root, split, "labels", "*.json"))):
            stem = os.path.splitext(os.path.basename(lbl))[0]
            imgs = glob.glob(os.path.join(root, split, "images", stem + ".*"))
            if imgs:
                items.append((split, imgs[0], lbl))
    print(f"{len(items)} annotated images")

    chosen = sample(items, a.n, a.seed)
    fig, pairs = pair_grid(len(chosen), a.cols, cell=(3.6, 3.4))
    for (ax_img, ax_hm), (split, img, lbl) in zip(pairs, chosen):
        d = json.load(open(lbl))
        assert len(d["landmarks"]) == len(Landmark_points), lbl
        bbox = list(map(float, d["bounding_boxes"]))  # x0, y0, x1, y1
        # crop around the face bbox extended to all landmarks (ear tips can stick out)
        draw_pair(ax_img, ax_hm, img, [(d["landmarks"], bbox)], Landmark_points, PART_GROUPS,
                  f"{os.path.basename(img)} [{split}]", crop=0.15, hm_title="face-part heatmap",
                  show_labels=not a.no_labels, point_size=10, fontsize=4)

    save_figure(fig, os.path.join(a.out, "DogFLW.png"),
                "DogFLW (46 facial landmarks) - landmarks | face-part heatmaps", PART_GROUPS,
                legend_ids=False, ncol=len(PART_GROUPS), bottom=0.04)


if __name__ == "__main__":
    main()
