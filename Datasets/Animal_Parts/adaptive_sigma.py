"""Adaptive heatmap sigma rule of the Animal_Parts part targets (the rule of part_sigma.json, DATA.PART_SIGMA_FILE).

Written by make_part_targets.py; read by ImageDataset_Parts (ICCV-CSCI-Person-ReID/data/dataset_loader.py), which
draws every shape in original pixels with sigma_orig = sigma224 / sqrt(224 / W * 224 / H) and then Resizes.

Geometry is measured at the 224 x 224 model input (14 x 14 patches of 16 px):
    pts224 = (pts + 0.5) * (224 / W, 224 / H) - 0.5        (the transform's Resize; crop / flip ignored)
RECOMMENDED = GridFloor(AdaptiveRule(**REC_KW), **GRID_KW):
    AdaptiveRule  per shape instance, a target region area from the part's own size (polygon area, chain length,
                  or the spacing to the animal's other landmarks for points), clipped to [1.5, 6] patches, grown
                  around the shape (Steiner area), capped so neighbouring parts do not swallow each other;
    GridFloor     raises a shape's sigma only if its own blob, drawn as the loader draws it, has no 16 px patch
                  with mean >= 0.53 at 224 px (where the shape falls on the patch grid matters).
image_sigmas() maps one Animal_Parts sample to its json entry (one sigma per item of parts[<part>], loader order).
The rule was developed and checked against the loader over all 39,680 images (see METHOD.md).
"""
import math
import os
import sys

import numpy as np
from matplotlib.path import Path as MplPath

HERE = os.path.dirname(os.path.realpath(__file__))
_CODE = os.path.join(HERE, "..", "..", "ICCV-CSCI-Person-ReID")
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)

from data.dataset_loader import viz_parts  # noqa: E402  (the loader's shape -> Gaussian code)

OUT = 224
PATCH = 16
PARTS = ["Eyes", "Mouth", "Ear", "Tail", "Legs", "Wings"]
HALF = math.sqrt(2 * math.log(2))  # half-max radius of a Gaussian = HALF * sigma (1.1774)


# ------------------------------------------------------------------ geometry (224 px)
def to_224(pts, W, H):
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    p = p[np.isfinite(p).all(1)]
    return (p + 0.5) * [OUT / W, OUT / H] - 0.5


def ordered(pts):
    c = pts.mean(0)
    return pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]


def poly_area_perim(pts):
    """Area / perimeter of the polygon as the loader fills it (vertices ordered by angle)."""
    if len(pts) < 3:
        return 0.0, 0.0
    o = ordered(pts)
    x, y = o[:, 0], o[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    perim = float(np.hypot(*(np.roll(o, -1, 0) - o).T).sum())
    return float(area), perim


def chain_length(pts):
    return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0


def effective_kind(kind, pts):
    if len(pts) == 1:
        return "point"
    if kind == "chain" or len(pts) == 2:
        return "chain"
    return "polygon"


def densify(kind, pts, step=1.0):
    """Points along the drawn shape (outline for polygons), ~step px apart."""
    k = effective_kind(kind, pts)
    if k == "point":
        return pts
    segs = list(zip(pts[:-1], pts[1:])) if k == "chain" else list(zip(ordered(pts), np.roll(ordered(pts), -1, 0)))
    out = [pts]
    for p, q in segs:
        n = max(int(np.hypot(*(q - p)) / step), 1)
        t = np.linspace(0, 1, n + 1)[:, None]
        out.append(p + t * (q - p))
    return np.concatenate(out)


def shape_distance(a, b):
    """Boundary-to-boundary distance between two shapes (kind, pts); 0 if one lies inside a polygon."""
    (ka, pa), (kb, pb) = a, b
    da, db = densify(ka, pa), densify(kb, pb)
    for (k, p), q in (((ka, pa), db), ((kb, pb), da)):
        if effective_kind(k, p) == "polygon" and MplPath(ordered(p)).contains_points(q).any():
            return 0.0
    d = np.sqrt(((da[:, None, :] - db[None, :, :]) ** 2).sum(-1))
    return float(d.min())


def sample_shapes(parts, W, H):
    """[(part, kind, animal, pts224, pts_orig)] of a sample, NaN points dropped, empty shapes dropped."""
    out = []
    for name, items in parts.items():
        if name not in PARTS:
            continue
        for kind, a, v in items:
            po = np.asarray(v, np.float64).reshape(-1, 2)
            po = po[np.isfinite(po).all(1)]
            if len(po):
                out.append((name, kind, a, to_224(po, W, H), po))
    return out


def geometry(shapes):
    """Per shape: dict with area/perim (as drawn), length, d_diff (nearest shape of a different part, any
    animal), nbrs (other-part shapes and their distances), d_any (nearest other shape of the same animal, any
    part incl. the other eye), extent (224 px diagonal of the animal's points)."""
    n = len(shapes)
    D = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = shape_distance((shapes[i][1], shapes[i][3]), (shapes[j][1], shapes[j][3]))
    ext = {}
    for _, _, a, p, _ in shapes:
        ext[a] = np.concatenate([ext[a], p]) if a in ext else p
    ext = {a: float(np.hypot(*np.ptp(p, 0))) for a, p in ext.items()}
    geo = []
    for i, (name, kind, a, p, _) in enumerate(shapes):
        k = effective_kind(kind, p)
        area, perim = poly_area_perim(p) if k == "polygon" else (0.0, 2 * chain_length(p) if k == "chain" else 0.0)
        diff = [D[i, j] for j in range(n) if shapes[j][0] != name]
        same_animal = [D[i, j] for j in range(n) if j != i and shapes[j][2] == a]
        geo.append(dict(kind=k, area=area, perim=perim, length=chain_length(p), extent=ext[a],
                        span=float(np.hypot(*np.ptp(p, 0))),
                        d_diff=min(diff) if diff else np.inf,
                        nbrs=[(j, D[i, j]) for j in range(n) if shapes[j][0] != name],
                        d_any=min(same_animal) if same_animal else np.inf))
    return geo


# ------------------------------------------------------------------ rule
# Part-size proxies of the adaptive rule (the area the part really covers in the image, A_part):
#   polygon -> its own filled area;
#   chain   -> RHO[part] * length^2 (AnimalWeb eye = 2 corners: an eye is ~0.4 L^2; a leg is a thin limb);
#   point   -> pi * (KAPPA[part] * d_any)^2 with d_any = distance to the nearest other shape of the same
#              animal (other eye, nose, ear, ...): the local landmark spacing is a size scale that does not
#              depend on whether the dataset annotates the face only or the whole body; when the animal
#              has a single shape, FALLBACK_FRAC * animal extent.
RHO = {"Eyes": 0.4, "Mouth": 0.3, "Ear": 0.4, "Tail": 0.15, "Legs": 0.12, "Wings": 0.3}
KAPPA = {"Eyes": 0.35, "Mouth": 0.35, "Ear": 0.45, "Tail": 0.4, "Legs": 0.4, "Wings": 0.6}


class AdaptiveRule:
    """sigma per shape instance at 224 px:
       1. target region area   T = clip((1 + beta) * A_part, T_min, T_max)              [px^2]
       2. half-max radius r: Steiner area of the shape grown by r equals T:
              pi r^2 + P r + A_geom = T   (A_geom / P: drawn area / perimeter; chain P = 2 L; point 0)
          -> a small part is grown to T_min; a big polygon gets only a thin halo
       3. proximity cap, cap="nn":   r <= max(gamma * d_diff, r_floor)  (d_diff: nearest shape of another part)
                         cap="pair": for every shape j of another part at distance d_ij, the two half-max
                                     regions may reach lam * d_ij together; each side gets its share in
                                     proportion to its own uncapped r:  r_i <= lam * d_ij * r_i / (r_i + r_j);
                                     never below min(r_i, r_floor)
       4. sigma = max(r / 1.1774, sigma_sharp)
    """

    def __init__(self, t_min=1.5, t_max=12.0, beta=0.3, gamma=0.5, r_floor=6.0, sigma_sharp=2.0,
                 point_proxy="nn", fallback_frac=0.08, kappa=None, rho=None, cap="nn", lam=1.0):
        self.t_min, self.t_max = t_min * PATCH ** 2, t_max * PATCH ** 2
        self.beta, self.gamma, self.r_floor, self.sigma_sharp = beta, gamma, r_floor, sigma_sharp
        self.point_proxy, self.fallback_frac, self.cap = point_proxy, fallback_frac, cap
        self.kappa, self.rho = {**KAPPA, **(kappa or {})}, {**RHO, **(rho or {})}
        self.lam = lam

    def part_area(self, part, g):
        if g["kind"] == "polygon":
            return g["area"]
        if g["kind"] == "chain":
            return self.rho.get(part, 0.3) * g["length"] ** 2
        if self.point_proxy == "nn" and np.isfinite(g["d_any"]):
            return math.pi * (self.kappa.get(part, 0.4) * g["d_any"]) ** 2
        return math.pi * (self.fallback_frac * g["extent"]) ** 2

    def size_radius(self, part, g):
        """Uncapped half-max radius (224 px) from the target-area rule (steps 1-2)."""
        T = min(max((1 + self.beta) * self.part_area(part, g), self.t_min), self.t_max)
        A, P = g["area"], g["perim"]
        rest = T - A
        return 0.0 if rest <= 0 else (-P + math.sqrt(P * P + 4 * math.pi * rest)) / (2 * math.pi)

    def radii(self, shapes, geo):
        r0 = [self.size_radius(s[0], g) for s, g in zip(shapes, geo)]
        out = []
        for i, g in enumerate(geo):
            r = r0[i]
            if self.cap == "nn" and np.isfinite(g["d_diff"]):
                r = min(r, max(self.gamma * g["d_diff"], self.r_floor))
            elif self.cap == "pair" and r > 0:
                lim = min([self.lam * d * r0[i] / (r0[i] + r0[j]) for j, d in g["nbrs"]] + [r])
                r = min(r, max(lim, self.r_floor))
            out.append(r)
        return out

    def __call__(self, shapes, W, H, src=None, geo=None):
        geo = geo if geo is not None else geometry(shapes)
        return [max(r / HALF, self.sigma_sharp) for r in self.radii(shapes, geo)]


class GridFloor:
    """sigma = max(base sigma, grid floor) per shape. The grid floor is the smallest sigma224 for which the shape's
    own blob, drawn as ImageDataset_Parts draws it (in original pixels with sigma_orig = sigma224 / sqrt(224 / W *
    224 / H), then resized to 224 x 224), has at least one 16 x 16 patch whose MEAN is >= target. It depends on
    where the shape falls on the 16 px grid: a point at a patch centre needs sigma ~5.5, one at a patch corner ~10.
    The blob is sampled at ss x ss points per 224 px pixel; target > 0.5 absorbs the resize spill and the uint8
    rounding. A shape that does not reach target by s_max (keypoints outside the image) gets s_max.
    Only shapes whose base sigma fails are touched (DogFLW polygons, Animal_Pose leg lines stay tight)."""

    def __init__(self, base, target=0.53, s_max=24.0, ss=2, tol=0.05):
        self.base, self.target, self.s_max, self.ss, self.tol = base, target, s_max, ss, tol

    def floor(self, kind, po, p224, W, H, s0):
        """Smallest sigma224 >= s0 that passes (s0 itself if it passes)."""
        lo = np.floor((p224.min(0) - PATCH) / PATCH).astype(int).clip(0, OUT // PATCH)
        hi = np.ceil((p224.max(0) + PATCH) / PATCH).astype(int).clip(0, OUT // PATCH)
        if (hi <= lo).any():  # shape far outside the image: nothing to fix
            return s0
        n = PATCH * self.ss
        e = [(np.arange(lo[i] * n, hi[i] * n) + 0.5) / self.ss for i in (0, 1)]  # 224 px edge coordinates
        yy, xx = np.meshgrid(e[1] * H / OUT - 0.5, e[0] * W / OUT - 0.5, indexing="ij")  # original pixel centres
        d2 = viz_parts.shape_dist(xx.astype(np.float32), yy.astype(np.float32), po.astype(np.float32), kind) ** 2
        scale = math.sqrt(OUT / W * OUT / H)
        ph, pw = hi[1] - lo[1], hi[0] - lo[0]

        def best(s):
            so = s / scale
            return np.exp(-d2 / (2 * so * so)).reshape(ph, n, pw, n).mean((1, 3)).max()

        if best(s0) >= self.target:
            return s0
        if best(self.s_max) < self.target:
            return self.s_max
        a, b = s0, self.s_max
        while b - a > self.tol:
            m = 0.5 * (a + b)
            a, b = (a, m) if best(m) >= self.target else (m, b)
        return b

    def __call__(self, shapes, W, H, src=None, geo=None):
        sig = self.base(shapes, W, H, src, geo=geo)
        return [self.floor(kind, po, p, W, H, s) for (_, kind, _, p, po), s in zip(shapes, sig)]


# target 1.5 patches, at most 6, pairwise distance budget lam = 1, conflict floor = a disc of 1.1 patches
# (r = 16 * sqrt(1.1 / pi) = 9.47 px, sigma 8.0 px), sharp floor 2 px; then the 16 px grid floor.
REC_KW = dict(t_min=1.5, t_max=6.0, beta=0.3, cap="pair", lam=1.0, r_floor=PATCH * math.sqrt(1.1 / math.pi),
              sigma_sharp=2.0, point_proxy="nn", fallback_frac=0.08, kappa={"Tail": 0.3, "Wings": 0.5})
GRID_KW = dict(target=0.53, s_max=24.0, ss=2)
ADAPTIVE = AdaptiveRule(**REC_KW)
RECOMMENDED = GridFloor(ADAPTIVE, **GRID_KW)


def image_sigmas(parts, W, H, rule=RECOMMENDED):
    """One Animal_Parts sample -> its part_sigma.json entry {"W", "H", <part>: [sigma224 or None, ...]}: one value
    per item of parts[<part>] in order (the loader's k-indexing), None for an item with no finite point."""
    keyed, shapes = [], []
    for name, items in parts.items():
        if name not in PARTS:
            continue
        for k, item in enumerate(items):
            s = sample_shapes({name: [item]}, W, H)
            if s:
                keyed.append((name, k))
                shapes.extend(s)
    entry = {"W": W, "H": H}
    for name, items in parts.items():
        if name in PARTS:
            entry[name] = [None] * len(items)
    if shapes:
        for (name, k), s in zip(keyed, rule(shapes, W, H, geo=geometry(shapes))):
            entry[name][k] = round(float(s), 4)
    return entry
