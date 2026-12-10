"""Normal (default) sigma vs adaptive sigma part heatmaps, side by side, on given or random Animal_Parts images.

Per image two rows, columns image with the dataset's annotated keypoints (points / chains / polygon outlines,
coloured by part) | all parts (16 px grid, boxes: patches of mean >= 0.5) | one panel per part:
  normal    ImageDataset_Parts default rule: sigma = sigma_frac * the animal's keypoint extent (>= min_sigma)
            * part_radius / chain_radius, plus the 16 px patch floor (* = shape raised by the floor)
  adaptive  per-shape sigma224 of --sigma-file (part_sigma.json, rule adaptive_sigma.RECOMMENDED); images not in
            the json are computed with adaptive_sigma.image_sigmas (* = raised by the grid floor)
Both are drawn by the loader's own ImageDataset_Parts.generate_heatmap + transform_heatmap (Resize to 224 x 224),
so they are the training targets. Panel titles: sigma224 per shape (pixels of the 224 input), patches >= 0.5.

The image must be an Animal_Parts image (its annotations come from the dataset); it is matched by its path from
the source dataset folder on (e.g. AnimalWeb/...), so a copy under another root works too.

    python Datasets/Animal_Parts/VIZ_BODY_PARTS/sigma_compare.py \
        --image /data/priyank/synthetic/Animals/AnimalWeb/animal_dataset_v1_clean_check/africanpenguin_160.jpg
    python Datasets/Animal_Parts/VIZ_BODY_PARTS/sigma_compare.py --n 3 --source CUB-200-2011 --seed 1
Options: --image (repeatable), --n / --source / --seed (random picks when no --image), --no-zoom (whole 224
image instead of a zoom on the annotated parts), --part-crop M [--part-crop-min F] (preview the
loader's DATA.PART_CROP crop to the animal: sigmas recomputed on the crop, as the loader does), --out (default Datasets/Animal_Parts/sanity/sigma_compare.png).
"""
import argparse
import inspect
import json
import math
import os
import random
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.realpath(__file__))
AP = os.path.dirname(HERE)
sys.path.insert(0, AP)
import make_part_targets as M  # noqa: E402  (puts ICCV-CSCI-Person-ReID on sys.path)
import adaptive_sigma as AS  # noqa: E402

from data.dataset_loader import ImageDataset_Parts, viz_parts  # noqa: E402
from data.datasets.Animals_ReID import Animal_Parts  # noqa: E402

PARTS, COLORS, SIZE, P = M.PARTS, M.COLORS, M.SIZE, M.PATCH


def make_loader(sigmas=None):
    """An ImageDataset_Parts with only what generate_heatmap / transform_heatmap use, built without __init__
    (which loads a dataset and runs debug code); defaults read from __init__'s signature so they stay in step."""
    d = Animal_Parts
    sig = inspect.signature(ImageDataset_Parts.__init__).parameters
    ds = ImageDataset_Parts.__new__(ImageDataset_Parts)
    ds.parts = list(PARTS)
    ds.annotated_parts = {k: set(v) for k, v in d.PART_GROUPS.items()}
    ds.part_radius, ds.chain_radius = d.PART_RADIUS, d.CHAIN_RADIUS or {}
    for k in ("sigma_frac", "min_sigma", "min_patch_mean", "patch"):
        setattr(ds, k, sig[k].default)
    ds.out_size = SIZE
    ds.sigmas = sigmas
    ds.heatmap_transform = M.resize_tf()
    ds.part_crop, ds.part_crop_min, ds.part_crop_prob = 0.0, 0.0, 1.0
    return ds


def normal_sigmas(ds, parts, W, H, src):
    """{(part, k): (sigma224, floored)} of the default rule, as generate_heatmap computes it (sigma_file None)."""
    shapes = []
    for name, items in parts.items():
        for k, (kind, a, v) in enumerate(items):
            pts = np.asarray(v, np.float32).reshape(-1, 2)
            pts = pts[np.isfinite(pts).all(1)]
            if len(pts):
                shapes.append((name, k, kind, a, pts))
    extent = {}
    for _, _, _, a, pts in shapes:
        extent[a] = np.concatenate([extent[a], pts]) if a in extent else pts
    base = {a: max(ds.min_sigma, ds.sigma_frac * float(np.hypot(*np.ptp(p, 0)))) for a, p in extent.items()}
    radius, chain = ds.part_radius[src], ds.chain_radius.get(src, {})
    sx, sy = SIZE[1] / W, SIZE[0] / H
    sig = [base[a] * (chain[n] if kd == "chain" and n in chain else radius.get(n, 1.0)) for n, _, kd, a, _ in shapes]
    floor = [ds._floor_sigma(p, kd, s, sx, sy) if n in ds.parts else 0.0
             for (n, _, kd, _, p), s in zip(shapes, sig)]
    for name in {sh[0] for sh in shapes}:  # floor only on the part's shape needing the least (generate_heatmap)
        ks = [i for i, sh in enumerate(shapes) if sh[0] == name]
        keep = min(ks, key=lambda i: floor[i]) if all(floor[i] for i in ks) else None
        for i in ks:
            floor[i] = floor[i] if i == keep else 0.0
    scale = math.sqrt(sx * sy)
    return {(n, k): (max(s * scale, f), bool(f)) for (n, k, *_), s, f in zip(shapes, sig, floor)}


def heatmaps(ds, img, parts, path):
    maps = ds.generate_heatmap(img, parts, path)
    return ds.transform_heatmap(maps, 0, SIZE).numpy(), sorted(maps)


def zoom_box(parts, W, H, pad=0.35):
    pts = np.concatenate([AS.to_224(v, W, H) for items in parts.values() for _, _, v in items] or [np.zeros((0, 2))])
    if not len(pts):
        return None
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    c, half = (pts.min(0) + pts.max(0)) / 2, max(x1 - x0, y1 - y0) * (0.5 + pad) + 1.5 * P
    half = min(half, SIZE[0] / 2)
    c = np.clip(c, half - 0.5, SIZE[0] - 0.5 - half)
    return c[0] - half, c[0] + half, c[1] + half, c[1] - half  # xlim, ylim (y inverted)


def draw_annotations(ax, parts, W, H):
    """The dataset's annotated shapes at 224 px, coloured by part: points, chains (lines along the points), polygons
    (outline closed in the loader's angle order); vertices as dots. Parts outside PARTS in grey."""
    for name, items in parts.items():
        color = COLORS[PARTS.index(name)] if name in PARTS else "grey"
        for kind, _, v in items:
            pts = AS.to_224(v, W, H)
            if not len(pts):
                continue
            k = AS.effective_kind(kind, pts)
            if k == "chain":
                ax.plot(pts[:, 0], pts[:, 1], "-", color=color, lw=1.2, alpha=0.9)
            elif k == "polygon":
                o = AS.ordered(pts)
                o = np.vstack([o, o[:1]])
                ax.plot(o[:, 0], o[:, 1], "-", color=color, lw=1.2, alpha=0.9)
            ax.scatter(pts[:, 0], pts[:, 1], s=10, color=color, edgecolors="white", linewidths=0.4, zorder=3)


def draw_row(row, im, hm, drawn, sig, label, box):
    import matplotlib.pyplot as plt
    pm = hm.reshape(len(PARTS), SIZE[0] // P, P, SIZE[1] // P, P).mean((2, 4))
    row[0].imshow(im)
    row[0].set_title(label, fontsize=8, fontweight="bold")
    rgb, al = viz_parts.colorize_heatmaps(hm[drawn], [COLORS[c] for c in drawn]) if drawn else (im * 0, im[..., 0] * 0)
    row[1].imshow(viz_parts.overlay_heatmap(im, rgb, al))
    row[1].set_title(f"{label}: all parts", fontsize=7)
    for k in range(1, SIZE[0] // P):
        row[1].axhline(k * P - .5, color="w", lw=.3, alpha=.5)
        row[1].axvline(k * P - .5, color="w", lw=.3, alpha=.5)
    for c, name in enumerate(PARTS):
        ax = row[2 + c]
        if c not in drawn:
            ax.imshow(im * 0.35)
            ax.set_title(f"{name}: not drawn", fontsize=7)
            continue
        r1, a1 = viz_parts.colorize_heatmaps(hm[[c]], [COLORS[c]])
        ax.imshow(viz_parts.overlay_heatmap(im, r1, a1, dim=0.35))
        ys, xs = np.nonzero(pm[c] >= 0.5)
        for ax_ in (ax, row[1]):
            for y, x in zip(ys, xs):
                ax_.add_patch(plt.Rectangle((x * P - .5, y * P - .5), P, P, fill=False, ec=COLORS[c], lw=1.0))
        ss = [f"{s:.1f}" + ("*" if fl else "") for (n, _), (s, fl) in sorted(sig.items()) if n == name]
        ss = ",".join(ss[:5]) + ("..." if len(ss) > 5 else "")
        ax.set_title(f"{name}: {len(ys)} patches, max {pm[c].max():.2f}\nsigma224 {ss}", fontsize=7)
    for ax in row:
        ax.axis("off")
        if box:
            ax.set_xlim(box[0], box[1])
            ax.set_ylim(box[2], box[3])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", action="append", default=[], help="Animal_Parts image path (repeatable)")
    ap.add_argument("--n", type=int, default=2, help="random images when no --image")
    ap.add_argument("--source", choices=sorted(Animal_Parts.PART_GROUPS), help="random images from this dataset only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default=M.ROOT)
    ap.add_argument("--sigma-file", default=M.OUT_JSON, help="adaptive sigmas json ('' = compute every image)")
    ap.add_argument("--no-zoom", action="store_true", help="show the whole 224 image, not a zoom on the parts")
    ap.add_argument("--part-crop", type=float, default=0.0,
                    help="preview the loader's zoom (DATA.PART_CROP): crop to the keypoints + this margin; 0 = off")
    ap.add_argument("--part-crop-min", type=float, default=0.0, help="DATA.PART_CROP_MIN (with --part-crop)")
    ap.add_argument("--out", default=os.path.join(M.SANITY, "sigma_compare.png"))
    a = ap.parse_args()

    samples = {M.key_of(s[0]): (s[0], s[4]) for s in M.load_samples(a.root, 0)}
    if a.image:
        keys = []
        for p in a.image:
            try:
                k = M.key_of(p)
            except ValueError as e:
                sys.exit(f"{p}: {e}")
            if k not in samples:
                sys.exit(f"{p}: {k} is not an Animal_Parts sample (no part annotations for it)")
            keys.append(k)
    else:
        pool = sorted(k for k in samples if a.source is None or k.split("/")[0] == a.source)
        keys = random.Random(a.seed).sample(pool, min(a.n, len(pool)))

    sig_json = json.load(open(a.sigma_file))["images"] if a.sigma_file else {}
    normal = make_loader()
    fig, axes = plt.subplots(2 * len(keys), 2 + len(PARTS), figsize=(2.6 * (2 + len(PARTS)), 3.3 * 2 * len(keys)),
                             squeeze=False)
    for i, key in enumerate(keys):
        path, parts = samples[key]
        img = Image.open(path).convert("RGB")
        full = "{}x{}".format(*img.size)
        if a.part_crop:  # the loader's crop (ImageDataset_Parts.crop_to_parts); json sigmas are for the whole image
            normal.part_crop, normal.part_crop_min = a.part_crop, a.part_crop_min
            img, parts = normal.crop_to_parts(img, parts)
        W, H = img.size
        src = M.src_of(path)
        entry = (None if a.part_crop else sig_json.get(key)) or AS.image_sigmas(parts, W, H)
        fl = M.floored(parts, W, H, entry)
        ad_sig = {(n, k): (s, fl.get((n, k), False)) for n in PARTS if n in entry
                  for k, s in enumerate(entry[n]) if s}
        im = np.asarray(img.resize(SIZE[::-1], Image.BILINEAR)) / 255.0
        box = None if a.no_zoom else zoom_box(parts, W, H)
        hm_n, dr_n = heatmaps(normal, img, parts, path)
        hm_a, dr_a = heatmaps(make_loader({key: entry}), img, parts, path)
        where = "json" if key in sig_json and not a.part_crop else "computed"
        draw_row(axes[2 * i], im, hm_n, dr_n, normal_sigmas(normal, parts, W, H, src), "normal sigma", box)
        draw_row(axes[2 * i + 1], im, hm_a, dr_a, ad_sig, f"adaptive ({where})", box)
        for r in (2 * i, 2 * i + 1):
            draw_annotations(axes[r][0], parts, W, H)
        size = f"{full} -> crop {W}x{H}" if a.part_crop else full
        axes[2 * i][0].set_title(f"dataset keypoints | normal sigma\n{key[-46:]}\n{size}", fontsize=7)
        print(f"{key}: {W}x{H}, adaptive sigmas from {where}")
    fig.suptitle("Part heatmaps at the 224 x 224 input (16 px grid): normal (sigma_frac * animal extent, "
                 "* = patch floor) vs adaptive (part_sigma rule, * = grid floor)", fontsize=9)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=c, marker="o", lw=1.2) for c in COLORS], PARTS, loc="upper right",
               ncol=len(PARTS), fontsize=7, frameon=False)
    plt.tight_layout(h_pad=2.5, rect=(0, 0, 1, 0.985))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    plt.savefig(a.out, dpi=100)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()


# IMAGE=/data/priyank/synthetic/Animals/AnimalWeb/animal_dataset_v1_clean_check/africanpenguin_160.jpg
# python Datasets/Animal_Parts/VIZ_BODY_PARTS/sigma_compare.py --image $IMAGE

# python Datasets/Animal_Parts/VIZ_BODY_PARTS/sigma_compare.py --n 3 --source CUB-200-2011 --seed 1