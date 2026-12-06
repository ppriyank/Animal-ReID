"""CUB-200-2011: 15 bird part locations (parts/part_locs.txt) + bbox.

For each sampled image two panels are drawn side by side:
  left  : image with part locations labelled with names from parts.txt, coloured by body part,
          plus the bird bounding box
  right : per-body-part merged heatmaps (one colour per part) blended over the image
"""
import os
from collections import defaultdict

from utils import draw_pair, get_args, pair_grid, sample, save_figure

DATASET = "CUB-200-2011"
# https://data.caltech.edu/records/65de6-vp158
# https://www.vision.caltech.edu/datasets/cub_200_2011/

### 15 Points (order of parts in parts/parts.txt)
Landmark_points = {
    1: 'Back',
    2: 'Beak',
    3: 'Belly',
    4: 'Breast',
    5: 'Crown',
    6: 'Forehead',
    7: 'Left Eye',
    8: 'Left Leg',
    9: 'Left Wing',
    10: 'Nape',
    11: 'Right Eye',
    12: 'Right Leg',
    13: 'Right Wing',
    14: 'Tail',
    15: 'Throat',
}

# body part -> (1-based part ids, heatmap shape, colour, sigma scale)
#   polygon : filled area spanned by the points
#   chain   : polyline through the points in the given order
#   sigma scale : multiplier on the heatmap spread for this part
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
def read_table(path):
    return [l.split() for l in open(path).read().splitlines() if l.strip()]


def main():
    a = get_args()
    root = os.path.join(a.root, DATASET, "CUB_200_2011")
    images = {i: p for i, p in read_table(os.path.join(root, "images.txt"))}
    bboxes = {}
    for r in read_table(os.path.join(root, "bounding_boxes.txt")):  # x, y, w, h -> x0, y0, x1, y1
        x, y, w, h = map(float, r[1:])
        bboxes[r[0]] = [x, y, x + w, y + h]
    names = [" ".join(r[1:]) for r in read_table(os.path.join(root, "parts", "parts.txt"))]
    assert len(names) == len(Landmark_points)

    parts = defaultdict(lambda: [[0.0, 0.0, 0]] * len(names))
    for img_id, pid, x, y, v in read_table(os.path.join(root, "parts", "part_locs.txt")):
        kp = list(parts[img_id])
        kp[int(pid) - 1] = [float(x), float(y), int(v)]
        parts[img_id] = kp
    print(f"{len(images)} images, {len(names)} parts")

    chosen = sample(images, a.n, a.seed)
    fig, pairs = pair_grid(len(chosen), a.cols)
    for (ax_img, ax_hm), img_id in zip(pairs, chosen):
        rel = images[img_id]
        cls = rel.split("/")[0].split(".", 1)[1].replace("_", " ")
        draw_pair(ax_img, ax_hm, os.path.join(root, "images", rel), [(parts[img_id], bboxes[img_id])],
                  Landmark_points, PART_GROUPS, f"{os.path.basename(rel)} [{cls}]",
                  hm_title="body-part heatmap", show_labels=not a.no_labels)

    save_figure(fig, os.path.join(a.out, "CUB-200-2011.png"),
                "CUB-200-2011 (15 parts) - part locations | body-part heatmaps", PART_GROUPS,
                ncol=5, bottom=0.06)


if __name__ == "__main__":
    main()
