"""Shared helpers for visualizing part / keypoint annotations.

Datasets handled by the sibling scripts:
    ANIMAL-POSE DATASET  -> Animal-Pose.py
    Animal Web           -> Animal_Web.py
    DogFLW               -> DogFLW.py
    CUB-200-2011         -> CUB-200-2011.py
"""
import argparse
import math
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Rectangle
from matplotlib.path import Path as MplPath
from PIL import Image

ROOT = "/data/priyank/synthetic/Animals"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def get_args(default_n=12):
    p = argparse.ArgumentParser(description="Visualize part annotations on random samples")
    p.add_argument("--root", default=ROOT, help="root folder holding all datasets")
    p.add_argument("--n", type=int, default=default_n, help="number of random images")
    p.add_argument("--seed", type=int, default=0, help="random seed (-1 = no seed)")
    p.add_argument("--cols", type=int, default=4, help="columns in the output grid")
    p.add_argument("--out", default=OUT_DIR, help="output folder")
    p.add_argument("--no-labels", action="store_true", help="do not write part names / indices")
    return p.parse_args()


def sample(items, n, seed):
    items = list(items)
    rng = random.Random(None if seed < 0 else seed)
    return rng.sample(items, min(n, len(items)))


# ---------------------------------------------------------------- part groups
# Each dataset script defines
#   Landmark_points : {1-based id: name}
#   PART_GROUPS     : {part name: (1-based ids, shape, colour, sigma scale)}
#       shape       : "polygon" (filled area spanned by the points) or "chain" (polyline in order)
#       sigma scale : multiplier on the heatmap spread for this part
# Instances are (kpts, bbox): kpts K x 2 or K x 3 (x, y[, visible]), bbox [x0, y0, x1, y1].

def point_colors(part_groups):
    """Colour each keypoint by the first group it belongs to."""
    colors = {}
    for ids, _, c, _ in part_groups.values():
        for i in ids:
            colors.setdefault(i, c)
    return colors


def as_kpts(kpts):
    """K x 3 float array (x, y, visible); points without a visibility flag are visible."""
    k = np.asarray(kpts, dtype=np.float32).reshape(len(kpts), -1)
    return k if k.shape[1] >= 3 else np.c_[k[:, :2], np.ones(len(k), np.float32)]


def kpts_box(kpts):
    """[x0, y0, x1, y1] spanned by the visible keypoints."""
    k = as_kpts(kpts)
    k = k[k[:, 2] > 0, :2]
    return np.r_[k.min(0), k.max(0)]


def crop_box(instances, img_size, pad=0.15, min_size=20):
    """Region holding every bbox and visible keypoint, padded by pad * its size (at least min_size)."""
    boxes = np.array([b for k, b in instances] + [kpts_box(k) for k, _ in instances], np.float32)
    x0, y0 = boxes[:, :2].min(0)
    x1, y1 = boxes[:, 2:].max(0)
    px, py = max(x1 - x0, min_size) * pad, max(y1 - y0, min_size) * pad
    W, H = img_size
    return (int(max(0, x0 - px)), int(max(0, y0 - py)),
            int(min(W, x1 + px)), int(min(H, y1 + py)))


def load_image(img_path, instances, crop=None):
    """Image as float H x W x 3 in [0, 1] plus instances shifted into it.
    crop: None for the full image, else the pad passed to crop_box."""
    img = Image.open(img_path).convert("RGB")
    instances = [(as_kpts(k), np.asarray(b, np.float32)) for k, b in instances]
    if crop is not None:
        x0, y0, x1, y1 = crop_box(instances, img.size, pad=crop)
        img = img.crop((x0, y0, x1, y1))
        instances = [(k - [x0, y0, 0], b - [x0, y0, x0, y0]) for k, b in instances]
    return np.asarray(img).astype(np.float32) / 255, instances


def ordered_outline(pts):
    """Polygon points sorted by angle around their centre and closed."""
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.vstack([pts, pts[:1]])


def draw_keypoints(ax, img, instances, landmark_points, part_groups, show_labels=True, show_bbox=True,
                   point_size=14, fontsize=5, label_color="black"):
    """Image with keypoints labelled by name, coloured by part, lines inside each part, bboxes."""
    colors = point_colors(part_groups)
    ax.imshow(img)
    for kpts, (x0, y0, x1, y1) in instances:
        if show_bbox:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="white", lw=0.8, ls="--"))
        for ids, kind, color, _ in part_groups.values():  # connect points inside each part
            pts = np.array([kpts[i - 1][:2] for i in ids if kpts[i - 1][2] > 0])
            if len(pts) > 1:
                if kind == "polygon" and len(pts) > 2:
                    pts = ordered_outline(pts)
                ax.plot(pts[:, 0], pts[:, 1], "-", color=color, lw=1, alpha=0.7)
        for i, name in landmark_points.items():
            x, y, v = kpts[i - 1]
            if v <= 0:
                continue
            c = colors[i]
            ax.scatter(x, y, s=point_size, color=c, edgecolors="white", linewidths=0.5, zorder=3)
            if show_labels:
                ax.annotate(name, (x, y), xytext=(2, -2), textcoords="offset points", fontsize=fontsize,
                            color=label_color, bbox=dict(facecolor=c, alpha=0.6, pad=0.4, lw=0), zorder=4)


# ---------------------------------------------------------------- part heatmaps
def seg_dist(xx, yy, p, q):
    """Distance from every pixel to segment p-q."""
    d = q - p
    t = np.clip(((xx - p[0]) * d[0] + (yy - p[1]) * d[1]) / max(d @ d, 1e-6), 0, 1)
    return np.hypot(xx - (p[0] + t * d[0]), yy - (p[1] + t * d[1]))


def shape_dist(xx, yy, pts, kind="auto"):
    """Distance from every pixel to the shape spanned by pts.

    kind: "chain"   -> polyline through pts in the given order (e.g. a leg)
          "polygon" -> filled polygon (points ordered by angle around their centre)
          "auto"    -> point (1), segment (2) or polygon (3+)
    """
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) == 1:
        return np.hypot(xx - pts[0, 0], yy - pts[0, 1])
    if kind == "chain" or len(pts) == 2:
        return np.min([seg_dist(xx, yy, pts[i], pts[i + 1]) for i in range(len(pts) - 1)], 0)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    dist = np.min([seg_dist(xx, yy, pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))], 0)
    inside = MplPath(pts).contains_points(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    dist[inside] = 0
    return dist


def gaussian_from_shape(xx, yy, pts, sigma, kind="auto"):
    return np.exp(-shape_dist(xx, yy, pts, kind) ** 2 / (2 * sigma ** 2))


def colorize_heatmaps(maps, colors):
    """maps: G x H x W in [0,1]; colors: G colours. Strongest group wins per pixel.
    Returns (rgb HxWx3, alpha HxW)."""
    maps = np.asarray(maps)
    rgb = np.array([to_rgb(c) for c in colors])
    return rgb[maps.argmax(0)], maps.max(0)


def overlay_heatmap(img, rgb, alpha, dim=0.5):
    """Blend coloured heatmap over a dimmed grayscale copy of img (float HxWx3 in [0,1])."""
    a = alpha[..., None]
    gray = img.mean(2, keepdims=True) * dim
    return np.clip(gray * (1 - a) + rgb * a, 0, 1)


def part_heatmaps(instances, shape, part_groups, sigma_frac):
    """One merged heatmap per part, max over all instances. Sigma scales with each instance's
    bbox diagonal (times the part's sigma scale). Missing keypoints (v=0) are dropped; a part
    with no visible points is empty, a polygon with < 3 visible points falls back to a chain.
    Returns G x H x W in [0, 1], in part_groups order."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    maps = np.zeros((len(part_groups), H, W), np.float32)
    for kpts, (bx0, by0, bx1, by1) in instances:
        sigma = max(2.0, sigma_frac * np.hypot(bx1 - bx0, by1 - by0))
        for g, (ids, kind, _, scale) in enumerate(part_groups.values()):
            pts = np.array([kpts[i - 1][:2] for i in ids if kpts[i - 1][2] > 0])
            if len(pts) == 0:
                continue
            k = kind if len(pts) >= 3 else "chain"
            maps[g] = np.maximum(maps[g], gaussian_from_shape(xx, yy, pts, sigma * scale, k))
    return maps


def draw_heatmap(ax, img, instances, part_groups, sigma_frac):
    maps = part_heatmaps(instances, img.shape[:2], part_groups, sigma_frac)
    rgb, alpha = colorize_heatmaps(maps, [c for _, _, c, _ in part_groups.values()])
    ax.imshow(overlay_heatmap(img, rgb, alpha))


def draw_pair(ax_img, ax_hm, img_path, instances, landmark_points, part_groups, title,
              sigma_frac=0.035, crop=None, hm_title="part heatmap", **kp_kw):
    """Left: keypoints with names (draw_keypoints, kp_kw). Right: part heatmaps.
    instances: list of (kpts, bbox [x0,y0,x1,y1]); crop: None or pad for crop_box."""
    img, instances = load_image(img_path, instances, crop)
    draw_keypoints(ax_img, img, instances, landmark_points, part_groups, **kp_kw)
    ax_img.set_title(title, fontsize=7)
    draw_heatmap(ax_hm, img, instances, part_groups, sigma_frac)
    ax_hm.set_title(hm_title, fontsize=7)
    for ax in (ax_img, ax_hm):
        ax.axis("off")


# ---------------------------------------------------------------- figure
def pair_grid(n, cols, cell=(3.6, 3.2)):
    """Figure with n (image, heatmap) pairs, cols // 2 pairs per row.
    Returns fig and the list of (ax_img, ax_hm) pairs; unused axes are hidden."""
    per_row = max(1, cols // 2)
    rows = max(1, math.ceil(n / per_row))
    fig, axes = plt.subplots(rows, 2 * per_row, figsize=(cell[0] * 2 * per_row, cell[1] * rows + 0.6))
    axes = np.atleast_2d(axes).reshape(rows, -1)
    for ax in axes.ravel()[2 * n:]:
        ax.axis("off")
    flat = axes.ravel()
    return fig, [(flat[2 * i], flat[2 * i + 1]) for i in range(n)]


def save_figure(fig, out_path, suptitle, part_groups, legend_ids=True, ncol=4, bottom=0.05):
    """Part-colour legend at the bottom, title, save to out_path."""
    handles = [Patch(color=c, label=f"{g} {ids}" if legend_ids else g)
               for g, (ids, _, c, _) in part_groups.items()]
    fig.legend(handles=handles, loc="lower center", ncol=ncol, fontsize=8, frameon=False)
    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=(0, bottom, 1, 0.97))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved -> {out_path}")
