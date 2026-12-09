"""Generate the body-part heatmap targets of Animal_Parts (AnimalWeb, Animal_Pose, DogFLW, CUB-200-2011; train + test):
the per-shape sigma json that training reads (DATA.PART_SIGMA_FILE) and the per-image heatmaps drawn from it.

Stages, in this order (--only runs one; default all):
  sigmas    adaptive_sigma.RECOMMENDED (adaptive size rule + 16 px grid floor) for every part shape of every sample
            -> --out-json (default Datasets/Animal_Parts/part_sigma.json), then verified: every sample present, no
            extra image, one value per item of parts[<part>] (the loader's k-indexing), a finite positive sigma
            exactly where the item has a finite point (null otherwise), 300 random entries recomputed identically.
              {"meta": {rule, rule_kw, grid_floor_kw, kappa, rho, n_images, created, ...},
               "images": {"<dataset>/<image path in the dataset>": {"W", "H", <part>: [sigma224 | null, ...]}}}
            sigma224 is in pixels of the 224 x 224 input; the loader draws sigma224 / sqrt(224 / W * 224 / H)
            in original pixels and then Resizes.
  heatmaps  deletes the old contents of --out-heatmaps (only if it holds a previous dump: meta.json), then writes
            what ImageDataset_Parts(sigma_file=--out-json) draws after the Resize (generate_heatmap +
            transform_heatmap), one file per image:
              <out-heatmaps>/<dataset>/<image path in the dataset minus extension>.npz
                heatmap (6, 224, 224) uint8 = round(255 * heatmap), channels in DATA.PARTS order
                drawn   (6,) bool, the channel has a drawn shape (False -> all-zero channel)
                size    (2,) int, the original image (W, H)
              <out-heatmaps>/meta.json: parts, size, sigma_file path and its meta, n_images, created
  check     over every npz: per dataset / part number of drawn channels, % with >= 1 16 px patch of mean >= 0.5
            (must be 100), drawn == the part has a shape with a finite point, undrawn channels all zero, npz count
            == samples; and on 50 random images per dataset the npz == 255 * the heatmap of
            ImageDataset_Parts(sigma_file, the config's test transform).__getitem__ bit for bit.
            -> printed and written to Datasets/Animal_Parts/sanity/sanity.txt
  viz       4 PNGs, Datasets/Animal_Parts/sanity/<dataset>.png: 4 images each, columns image | all parts with the
            14 x 14 grid (boxes: patches of mean >= 0.5) | one panel per part (sigma224 per shape, * = raised by
            the grid floor). Picks: Animal_Pose multi-animal + leg lines, DogFLW polygons, CUB images with the most
            floored shapes, AnimalWeb faces.

Run (36 cores, 32 workers, all 39680 samples): ~5 min in all (sigmas 20 s, heatmaps 4 min, check + viz 20 s).
    python Datasets/Animal_Parts/make_part_targets.py [--root /data/priyank/synthetic/Animals]
        [--out-json Datasets/Animal_Parts/part_sigma.json]
        [--out-heatmaps /data/priyank/synthetic/Animals/Animal_Parts_heatmaps]
        [--workers 32] [--only sigmas|heatmaps|check|viz] [--limit N  (first N samples per dataset, a quick test)]
Then train with DATA.PART_SIGMA_FILE <abs path of the json>.
"""
import argparse
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import adaptive_sigma as AS  # noqa: E402  (puts ICCV-CSCI-Person-ReID on sys.path)

import data.img_transforms as T  # noqa: E402
from config.defaults import _C  # noqa: E402
from data import build_img_transforms  # noqa: E402
from data.dataset_loader import ImageDataset_Parts, read_image, viz_parts  # noqa: E402
from data.datasets.Animals_ReID import Animal_Parts  # noqa: E402

ROOT = "/data/priyank/synthetic/Animals"
OUT_JSON = os.path.join(HERE, "part_sigma.json")
OUT_HEATMAPS = os.path.join(ROOT, "Animal_Parts_heatmaps")
SANITY = os.path.join(HERE, "sanity")
SIZE = (_C.DATA.IMG_HEIGHT, _C.DATA.IMG_WIDTH)
PARTS = list(_C.DATA.PARTS)
PATCH = AS.PATCH
assert SIZE == (AS.OUT, AS.OUT) and PARTS == AS.PARTS, "the json rule is defined for 224 x 224 and AS.PARTS"
COLORS = ["red", "lime", "blue", "orange", "cyan", "magenta"]

G = {}  # per worker


# ------------------------------------------------------------------ helpers
def make_ds(transform, sigma_file=None, dataset=()):
    d = Animal_Parts
    return ImageDataset_Parts(Parts=PARTS, dataset=list(dataset), transform=transform, sigma_file=sigma_file,
                              part_radius=d.PART_RADIUS, chain_radius=d.CHAIN_RADIUS,
                              annotated_parts={k: set(v) for k, v in d.PART_GROUPS.items()},
                              absent_parts=d.ABSENT_PARTS, aux_info=False, train=False)


def resize_tf():
    return T.Compose([T.Resize(SIZE), T.ToTensor()])


def init(sigma_file):
    logging.disable(logging.INFO)
    import torch
    torch.set_num_threads(1)
    G["ds"] = make_ds(resize_tf(), sigma_file)


_KEYER = SimpleNamespace(annotated_parts=Animal_Parts.PART_GROUPS)


def key_of(img_path):
    """"<dataset>/<image path in the dataset>", the loader's json key (ImageDataset_Parts.split_path)."""
    return ImageDataset_Parts.split_path(_KEYER, img_path)[1]


def src_of(img_path):
    return ImageDataset_Parts.split_path(_KEYER, img_path)[0]


def npz_path(out, key):
    return os.path.join(out, os.path.splitext(key)[0] + ".npz")


def has_shape(items):
    return any(np.isfinite(np.asarray(v, np.float64).reshape(-1, 2)).all(1).any() for _, _, v in items)


def load_samples(root, limit):
    logging.disable(logging.INFO)
    d = Animal_Parts(root=root)
    samples = d.train + d.test
    if limit:
        seen = {}
        samples = [s for s in samples if seen.setdefault(src_of(s[0]), []).append(1) or len(seen[src_of(s[0])]) <= limit]
    return samples


# ------------------------------------------------------------------ 1. sigmas
def sigma_job(item):
    img_path, parts = item
    with Image.open(img_path) as im:
        W, H = im.size
    return key_of(img_path), AS.image_sigmas(parts, W, H)


def stage_sigmas(a, samples, pool):
    t = time.time()
    items = [(p, parts) for p, _, _, _, parts in samples]
    out = dict(pool.imap(sigma_job, items, chunksize=16))
    assert len(out) == len(items), "duplicate image keys"
    meta = {"rule": "GridFloor(AdaptiveRule(**rule_kw), **grid_floor_kw)", "rule_kw": AS.REC_KW,
            "grid_floor_kw": AS.GRID_KW, "kappa": AS.ADAPTIVE.kappa, "rho": AS.ADAPTIVE.rho,
            "out_px": AS.OUT, "patch_px": PATCH, "parts": PARTS, "root": a.root, "n_images": len(out),
            "key": "<dataset>/<image path in the dataset>",
            "sigma_units": "pixels of the 224x224 input; sigma_orig = sigma224 / sqrt(224/W * 224/H)",
            "generator": "Datasets/Animal_Parts/make_part_targets.py (adaptive_sigma.RECOMMENDED)",
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = a.out_json + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"meta": meta, "images": out}, f, separators=(",", ":"))
    os.replace(tmp, a.out_json)
    print(f"[sigmas] wrote {a.out_json}: {len(out)} images in {time.time() - t:.0f}s, "
          f"{os.path.getsize(a.out_json) / 2 ** 20:.1f} MiB")
    verify_sigmas(a.out_json, samples, pool)


def verify_sigmas(path, samples, pool, n_recompute=300, seed=0):
    t = time.time()
    with open(path) as f:
        dump = json.load(f)
    images = dump["images"]
    assert dump["meta"]["n_images"] == len(images)
    keys = [key_of(p) for p, *_ in samples]
    missing = [k for k in keys if k not in images]
    assert not missing, f"{len(missing)} images missing, e.g. {missing[:3]}"
    extra = set(images) - set(keys)
    assert not extra, f"{len(extra)} images not in Animal_Parts (stale json?), e.g. {sorted(extra)[:3]}"
    n_shapes = n_null = 0
    vals = {p: [] for p in PARTS}
    for k, (p, _, _, _, parts) in zip(keys, samples):
        e = images[k]
        assert isinstance(e["W"], int) and isinstance(e["H"], int) and e["W"] > 0 and e["H"] > 0
        assert set(parts) <= set(PARTS), (p, set(parts) - set(PARTS))  # the loader looks up sig[name] for all
        assert set(e) - {"W", "H"} == set(parts), (p, set(e), set(parts))
        for name, items in parts.items():
            assert len(e[name]) == len(items), (p, name, len(e[name]), len(items))
            for (_, _, v), s in zip(items, e[name]):
                if np.isfinite(np.asarray(v, np.float64).reshape(-1, 2)).all(1).any():
                    assert s is not None and math.isfinite(s) and s > 0, (p, name, s)
                    vals[name].append(s)
                    n_shapes += 1
                else:
                    assert s is None, (p, name, s)
                    n_null += 1
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(samples), size=min(n_recompute, len(samples)), replace=False)
    for k, e in pool.map(sigma_job, [(samples[i][0], samples[i][4]) for i in idx]):
        assert e == images[k], f"recomputed entry differs for {k}"
    print(f"[sigmas] verify ok ({time.time() - t:.1f}s): {len(images)} images, {n_shapes} shapes with a sigma, "
          f"{n_null} items without a finite point (null, not drawn), {len(idx)} recomputed identically")
    print(f"  {'part':6s} {'n':>6s}  sigma224 med [p10, p90]   half-max disc (patches)")
    for name in PARTS:
        v = np.array(vals[name])
        if len(v):
            area = math.pi * (np.median(v) * AS.HALF) ** 2 / PATCH ** 2
            print(f"  {name:6s} {len(v):6d}  {np.median(v):6.2f} [{np.percentile(v, 10):5.2f}, "
                  f"{np.percentile(v, 90):5.2f}]   {area:5.2f}")


# ------------------------------------------------------------------ 2. heatmaps
def heatmap_job(job):
    img_path, parts, out = job
    ds = G["ds"]
    img = read_image(img_path)
    maps = ds.generate_heatmap(img, parts, img_path)
    hm = (ds.transform_heatmap(maps, 0, SIZE) * 255).round().byte().numpy()  # Resize + ToTensor: no randomness
    drawn = np.array([i in maps for i in range(len(PARTS))])
    path = npz_path(out, key_of(img_path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, heatmap=hm, drawn=drawn, size=np.array(img.size))
    return path


def clear_dir(out):
    """Delete the old dump in out (only a folder holding a previous dump's meta.json, or an empty one)."""
    if not os.path.isdir(out):
        return
    entries = os.listdir(out)
    if entries and "meta.json" not in entries:
        sys.exit(f"{out} is not empty and has no meta.json: not a previous heatmap dump, refusing to delete it")
    t = time.time()
    for e in entries:
        p = os.path.join(out, e)
        shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
    print(f"[heatmaps] deleted the old contents of {out} ({len(entries)} entries, {time.time() - t:.0f}s)")


def stage_heatmaps(a, samples, pool):
    clear_dir(a.out_heatmaps)
    os.makedirs(a.out_heatmaps, exist_ok=True)
    jobs = [(p, parts, a.out_heatmaps) for p, _, _, _, parts in samples]
    t = time.time()
    for i, _ in enumerate(pool.imap_unordered(heatmap_job, jobs, chunksize=16), 1):
        if i % 5000 == 0 or i == len(jobs):
            print(f"[heatmaps] {i}/{len(jobs)} images, {time.time() - t:.0f}s", flush=True)
    with open(a.out_json) as f:
        sig_meta = json.load(f)["meta"]
    meta = {"parts": PARTS, "size_hw": list(SIZE), "n_images": len(jobs),
            "sigma_file": os.path.abspath(a.out_json), "sigma_meta": sig_meta,
            "format": "heatmap (P, H, W) uint8 = round(255 * heatmap) after the Resize; drawn (P,) bool; size (W, H)",
            "generator": "Datasets/Animal_Parts/make_part_targets.py",
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(a.out_heatmaps, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[heatmaps] wrote {len(jobs)} npz + meta.json to {a.out_heatmaps}")


# ------------------------------------------------------------------ 3. check
def check_job(job):
    img_path, parts, out = job
    z = np.load(npz_path(out, key_of(img_path)))
    hm, drawn = z["heatmap"], z["drawn"]
    pm = hm.reshape(len(PARTS), SIZE[0] // PATCH, PATCH, SIZE[1] // PATCH, PATCH).mean((2, 4), dtype=np.float64) / 255
    rec = []
    for c, name in enumerate(PARTS):
        shp = has_shape(parts.get(name, []))
        rec.append((name, bool(drawn[c]), shp, float(pm[c].max()), int((pm[c] >= 0.5).sum()), bool(hm[c].any())))
    return src_of(img_path), key_of(img_path), rec


def exact_job(job):
    """npz == 255 * ImageDataset_Parts(sigma_file, test transform)[i] heatmap, bit for bit."""
    img_path, pid, camid, cid, parts, out = job
    ds = G["test"]
    ds.dataset = [(img_path, pid, camid, cid, parts)]
    meta = ds[0][5]
    ref = (meta["heatmap"] * 255).round().byte().numpy()
    z = np.load(npz_path(out, key_of(img_path)))
    return src_of(img_path), bool(np.array_equal(ref, z["heatmap"])), int(np.abs(ref.astype(int) - z["heatmap"]).max())


def init_check(sigma_file):
    init(sigma_file)
    _, test_tf = build_img_transforms(_C)
    G["test"] = make_ds(test_tf, sigma_file)


def stage_check(a, samples, n_exact=50, seed=0):
    t = time.time()
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    with Pool(a.workers, initializer=init_check, initargs=(a.out_json,)) as pool:
        recs = pool.map(check_job, [(p, parts, a.out_heatmaps) for p, _, _, _, parts in samples], chunksize=64)
        by_src = {}
        for s in samples:
            by_src.setdefault(src_of(s[0]), []).append(s)
        rng = random.Random(seed)
        pick = [s for src in sorted(by_src) for s in rng.sample(by_src[src], min(n_exact, len(by_src[src])))]
        exact = pool.map(exact_job, [(*s, a.out_heatmaps) for s in pick], chunksize=4)
    n_npz = sum(f.endswith(".npz") for _, _, fs in os.walk(a.out_heatmaps) for f in fs)
    say(f"Animal_Parts part targets sanity check ({time.strftime('%Y-%m-%d %H:%M:%S')})")
    say(f"sigma_file {os.path.abspath(a.out_json)}")
    say(f"heatmaps   {a.out_heatmaps}")
    say(f"npz files {n_npz} / samples {len(samples)}: {'OK' if n_npz == len(samples) else 'MISMATCH'}")
    say("")
    say(f"{'dataset':13s} {'part':6s} {'n drawn':>7s} {'%>=1 patch mean>=.5':>20s} {'med #patches':>12s} "
        f"{'med max mean':>12s} {'drawn!=has-shapes':>17s} {'nonzero undrawn':>15s}")
    ok = n_npz == len(samples)
    for src in sorted({s for s, _, _ in recs}):
        for c, name in enumerate(PARTS):
            rs = [rr[c] for s, _, rr in recs if s == src]
            d = [r for r in rs if r[1]]
            mism = sum(r[1] != r[2] for r in rs)
            nz = sum((not r[1]) and r[5] for r in rs)
            if not d and not mism and not nz:
                continue
            pct = 100.0 * sum(r[3] >= 0.5 for r in d) / len(d) if d else float("nan")
            ok &= pct == 100.0 and mism == 0 and nz == 0
            say(f"{src:13s} {name:6s} {len(d):7d} {pct:19.2f}% {np.median([r[4] for r in d]):12.0f} "
                f"{np.median([r[3] for r in d]):12.3f} {mism:17d} {nz:15d}")
    bad = [(k, r[0], r[3]) for s, k, rr in recs for r in rr if r[1] and r[3] < 0.5]
    for k, name, m in bad[:10]:
        say(f"  below 0.5: {k} {name} max patch mean {m:.3f}")
    mism = [(k, r[0]) for s, k, rr in recs for r in rr if r[1] != r[2]]
    for k, name in mism[:10]:
        say(f"  drawn != has-shapes: {k} {name}")
    say("")
    for src in sorted(by_src):
        e = [x for x in exact if x[0] == src]
        n_eq = sum(x[1] for x in e)
        ok &= n_eq == len(e)
        say(f"bit-exact vs ImageDataset_Parts(sigma_file, test transform): {src:13s} {n_eq}/{len(e)} "
            f"(max |diff| {max(x[2] for x in e)})")
    say("")
    say(f"ALL CHECKS {'PASSED' if ok else 'FAILED'} ({time.time() - t:.0f}s)")
    os.makedirs(SANITY, exist_ok=True)
    with open(os.path.join(SANITY, "sanity.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[check] wrote {os.path.join(SANITY, 'sanity.txt')}")
    return ok


# ------------------------------------------------------------------ 4. viz
def floored(parts, W, H, entry):
    """{(part, k): True if the json sigma is above the adaptive rule's (raised by the grid floor)}."""
    keyed, shapes = [], []
    for name, items in parts.items():
        for k, item in enumerate(items):
            s = AS.sample_shapes({name: [item]}, W, H)
            if s:
                keyed.append((name, k))
                shapes.extend(s)
    if not shapes:
        return {}
    base = AS.ADAPTIVE(shapes, W, H)
    return {nk: entry[nk[0]][nk[1]] > round(b, 4) + 1e-3 for nk, b in zip(keyed, base)}


def viz_score(job):
    img_path, parts, entry = job
    src = src_of(img_path)
    n_animals = len({a for items in parts.values() for _, a, v in items if has_shape([(None, a, v)])})
    legs = sum(kind == "chain" and has_shape([(kind, a, v)]) for kind, a, v in parts.get("Legs", []))
    if src == "Animal_Pose":
        return (min(n_animals, 3) * 100 + legs, n_animals > 1)
    if src == "CUB-200-2011":
        return (sum(floored(parts, entry["W"], entry["H"], entry).values()), None)
    return (0, None)


def pick_viz(src, items, scores, rng):
    """4 sample indices into items illustrating the dataset's rule effects."""
    idx = list(range(len(items)))
    if src == "Animal_Pose":  # 2 multi-animal images with legs, 2 single animals with the most leg lines
        multi = sorted([i for i in idx if scores[i][1]], key=lambda i: -scores[i][0])[:40]
        single = sorted([i for i in idx if not scores[i][1]], key=lambda i: -scores[i][0])[:40]
        return rng.sample(multi, 2) + rng.sample(single, 2)
    if src == "CUB-200-2011":  # most shapes raised by the grid floor (small birds / parts)
        top = sorted(idx, key=lambda i: -scores[i][0])[:40]
        return rng.sample(top, 4)
    return rng.sample(idx, 4)


def stage_viz(a, samples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = time.time()
    with open(a.out_json) as f:
        sig = json.load(f)["images"]
    os.makedirs(SANITY, exist_ok=True)
    rng = random.Random(0)
    by_src = {}
    for p, _, _, _, parts in samples:
        by_src.setdefault(src_of(p), []).append((p, parts))
    with Pool(a.workers) as pool:
        for src, items in sorted(by_src.items()):
            if src in ("Animal_Pose", "CUB-200-2011"):  # CUB: score a random 600 (the floor test is slow-ish)
                if src == "CUB-200-2011":
                    items = rng.sample(items, min(600, len(items)))
                scores = pool.map(viz_score, [(p, parts, sig[key_of(p)]) for p, parts in items], chunksize=8)
            else:
                scores = None
            chosen = [items[i] for i in pick_viz(src, items, scores, rng)]
            fig, axes = plt.subplots(len(chosen), 2 + len(PARTS), figsize=(2.6 * (2 + len(PARTS)), 2.9 * len(chosen)),
                                     squeeze=False)
            for row, (p, parts) in zip(axes, chosen):
                key = key_of(p)
                entry = sig[key]
                fl = floored(parts, entry["W"], entry["H"], entry)
                z = np.load(npz_path(a.out_heatmaps, key))
                hm = z["heatmap"].astype(np.float32) / 255
                pm = hm.reshape(len(PARTS), 14, 16, 14, 16).mean((2, 4))
                im = np.asarray(Image.open(p).convert("RGB").resize(SIZE[::-1], Image.BILINEAR)) / 255.0
                drawn = [c for c in range(len(PARTS)) if z["drawn"][c]]
                row[0].imshow(im)
                row[0].set_title(f"{key[-48:]}\n{entry['W']}x{entry['H']}", fontsize=6.5)
                rgb, al = viz_parts.colorize_heatmaps(hm[drawn], [COLORS[c] for c in drawn]) if drawn else (im * 0, im[..., 0] * 0)
                row[1].imshow(viz_parts.overlay_heatmap(im, rgb, al))
                row[1].set_title("all parts (boxes: patch mean >= 0.5)", fontsize=6.5)
                for k in range(1, 14):
                    row[1].axhline(k * 16 - .5, color="w", lw=.3, alpha=.5)
                    row[1].axvline(k * 16 - .5, color="w", lw=.3, alpha=.5)
                for c in range(len(PARTS)):
                    ax = row[2 + c]
                    name = PARTS[c]
                    if c not in drawn:
                        ax.imshow(im * 0.35)
                        ax.set_title(f"{name}: not drawn", fontsize=6.5)
                        continue
                    r1, a1 = viz_parts.colorize_heatmaps(hm[[c]], [COLORS[c]])
                    ax.imshow(viz_parts.overlay_heatmap(im, r1, a1, dim=0.35))
                    ys, xs = np.nonzero(pm[c] >= 0.5)
                    for ax_ in (ax, row[1]):
                        for y, x in zip(ys, xs):
                            ax_.add_patch(plt.Rectangle((x * 16 - .5, y * 16 - .5), 16, 16, fill=False,
                                                        ec=COLORS[c], lw=1.0))
                    ss = [f"{s:.1f}" + ("*" if fl.get((name, k)) else "") for k, s in enumerate(entry[name]) if s]
                    ss = ",".join(ss[:6]) + ("..." if len(ss) > 6 else "")
                    ax.set_title(f"{name}: {len(ys)} patches, max {pm[c].max():.2f}\nsigma224 {ss}", fontsize=6.5)
                for ax in row:
                    ax.axis("off")
            fig.suptitle(f"{src}: ImageDataset_Parts heatmaps from {os.path.basename(a.out_json)} (dumped npz), "
                         f"224 x 224, 16 px grid; * = sigma raised by the grid floor", fontsize=9)
            plt.tight_layout()
            out = os.path.join(SANITY, f"{src}.png")
            plt.savefig(out, dpi=90)
            plt.close(fig)
            print(f"[viz] wrote {out}")
    print(f"[viz] {time.time() - t:.0f}s")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out-json", default=OUT_JSON)
    ap.add_argument("--out-heatmaps", default=OUT_HEATMAPS)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--only", choices=["sigmas", "heatmaps", "check", "viz"])
    ap.add_argument("--limit", type=int, default=0, help="first N samples of each dataset only (a quick test)")
    a = ap.parse_args()
    a.out_json, a.out_heatmaps = os.path.abspath(a.out_json), os.path.abspath(a.out_heatmaps)
    stages = [a.only] if a.only else ["sigmas", "heatmaps", "check", "viz"]

    t0 = time.time()
    samples = load_samples(a.root, a.limit)
    print(f"{len(samples)} Animal_Parts samples (train + test), stages {stages}")
    if "sigmas" in stages:
        with Pool(a.workers, initializer=init, initargs=(None,)) as pool:
            stage_sigmas(a, samples, pool)
    if "heatmaps" in stages:
        with Pool(a.workers, initializer=init, initargs=(a.out_json,)) as pool:
            stage_heatmaps(a, samples, pool)
    ok = stage_check(a, samples) if "check" in stages else True
    if "viz" in stages:
        stage_viz(a, samples)
    print(f"done in {time.time() - t0:.0f}s; train with DATA.PART_SIGMA_FILE {a.out_json}")
    if not ok:
        sys.exit("sanity checks FAILED, see sanity/sanity.txt")


if __name__ == "__main__":
    main()
