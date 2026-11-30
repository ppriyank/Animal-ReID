"""AnimalWeb: 9 facial landmarks per image, stored as <name>.pts next to <name>.jpg.

For each sampled image two panels are drawn side by side:
  left  : image with landmarks, labelled with names from `Landmark_points`, coloured by part group
  right : per-part Gaussian heatmaps (one colour per group) blended over the image
"""
import glob
import os

import numpy as np

from utils import draw_pair, get_args, kpts_box, pair_grid, sample, save_figure

DATASET = "AnimalWeb"
# https://arxiv.org/pdf/1909.04951


### 9 Points
Landmark_points ={
    1: 'Left Eye Left',
    2: 'Left Eye Right',

    3: 'Right Eye Left',
    4: 'Right Eye Right',

    5: 'Nose Tip',

    6: 'Left Lip',
    7: 'Right Lip',
    8: 'Upper Lip',
    9: 'Lower Lip',
}

# part group -> (1-based landmark ids, heatmap shape, colour, sigma scale)
#   polygon : filled area spanned by the points
#   chain   : polyline through the points in the given order (eye = segment between its corners)
#   sigma scale : multiplier on the heatmap spread for this part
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


def main():
    a = get_args()
    root = os.path.join(a.root, DATASET, 'animal_dataset_v1_clean_check')
    pts_files = sorted(glob.glob(os.path.join(root, "*.pts")))
    pts_files = [p for p in pts_files if os.path.exists(p[:-4] + ".jpg")]
    print(f"{len(pts_files)} annotated images")

    chosen = sample(pts_files, a.n, a.seed)
    fig, pairs = pair_grid(len(chosen), a.cols, cell=(3.2, 3.4))
    for (ax_img, ax_hm), p in zip(pairs, chosen):
        kpts = read_pts(p)
        if len(kpts) != len(Landmark_points):
            print(f"[skip] {p}: {len(kpts)} points")
            ax_img.axis("off"), ax_hm.axis("off")
            continue
        species = os.path.basename(p).rsplit("_", 1)[0]
        # no bbox in AnimalWeb: use the landmark extent (sets sigma and the crop; faces are often
        # tiny in large images, so crop generously)
        draw_pair(ax_img, ax_hm, p[:-4] + ".jpg", [(kpts, kpts_box(kpts))], Landmark_points, PART_GROUPS,
                  f"{os.path.basename(p)[:-4]} [{species}]", sigma_frac=0.06, crop=1.0,
                  show_labels=not a.no_labels, show_bbox=False, point_size=20, fontsize=6,
                  label_color="white")

    save_figure(fig, os.path.join(a.out, "AnimalWeb.png"),
                "AnimalWeb (9 facial landmarks) - landmarks | part heatmaps", PART_GROUPS,
                ncol=len(PART_GROUPS), bottom=0.03)


if __name__ == "__main__":
    main()
