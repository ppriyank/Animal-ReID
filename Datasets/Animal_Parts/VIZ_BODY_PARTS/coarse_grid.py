"""One heatmap example per coarse animal group, a grid per dataset, drawn with the adaptive sigma rule.

Coarse groups: Animal_Pose its 5 species; DogFLW one group (dog), shown over a few breeds; CUB-200-2011 bird
families (by the last word of the class name, merged); AnimalWeb's 350 species mapped by keyword to ~30 groups
(COARSE_AW below). For each group the image with the most parts drawn and the largest annotated extent is chosen
(top 5, then a seeded random pick). Heatmaps are ImageDataset_Parts.generate_heatmap with sigma_file=part_sigma.json
(the training targets before the Resize), cropped to the animal (keypoint extent + margin).

    python Datasets/Animal_Parts/VIZ_BODY_PARTS/coarse_grid.py [--sigma-file ...] [--out Datasets/Animal_Parts/sanity]
-> sanity/coarse_<dataset>.png
"""
import argparse
import csv
import logging
import math
import os
import random
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.realpath(__file__))
AP = os.path.dirname(HERE)
sys.path.insert(0, AP)
import make_part_targets as M  # noqa: E402

from data.dataset_loader import read_image, viz_parts  # noqa: E402

PARTS, COLORS = M.PARTS, M.COLORS

# AnimalWeb species -> coarse group: first matching (group, keywords) wins; exact names in EXACT first.
EXACT = {
    "aardwolf": "hyena", "africanwilddog": "dog / canid", "dhole": "dog / canid", "dingo": "dog / canid",
    "colo": "primate", "colobus": "primate", "indri": "primate", "howler": "primate", "titi": "primate",
    "uakari": "primate", "muriqui": "primate", "potto": "primate", "tarsiers": "primate", "galagos": "primate",
    "bushbaby": "primate", "ayeaye": "primate", "lutung": "primate", "douclangur": "primate", "mangabey": "primate",
    "marmoset": "primate", "tamarin": "primate", "gibbons": "primate", "bonobo": "primate", "gorilla": "primate",
    "orangutan": "primate", "colo": "primate", "monte": "marsupial", "kultarr": "marsupial", "dunnart": "marsupial",
    "quokka": "marsupial", "quoll": "marsupial", "bilby": "marsupial", "bandicoot": "marsupial", "potoroo": "marsupial",
    "pademelon": "marsupial", "wallaroo": "marsupial", "koala": "marsupial", "wombat": "marsupial",
    "opossum": "marsupial", "possum": "marsupial", "tasmaniandevil": "marsupial",
    "liger": "big cat", "leopardcat": "small wild cat", "servalinegenet": "civet / genet / mongoose", "lionpd": "big cat", "jaguar": "big cat", "cheetah": "big cat", "cougar": "big cat",
    "jaguarundi": "small wild cat", "caracal": "small wild cat", "bobcat": "small wild cat", "ocelot": "small wild cat",
    "margay": "small wild cat", "oncilla": "small wild cat", "cservalserval": "small wild cat",
    "binturong": "civet / genet / mongoose", "cacomistle": "raccoon / kin", "ringtail": "raccoon / kin",
    "kinkajou": "raccoon / kin", "olingos": "raccoon / kin", "coatis": "raccoon / kin", "raccoon": "raccoon / kin",
    "redpanda": "raccoon / kin", "panda": "bear", "commonkusimanse": "civet / genet / mongoose",
    "wolverine": "mustelid", "badger": "mustelid", "weasel": "mustelid", "ferret": "mustelid",
    "walrus": "seal / walrus", "dugong": "other", "platypus": "other", "echidna": "other", "armadillo": "other",
    "anteater": "other", "aardvark": "other", "hedgehog": "other", "treeshrew": "other", "dassie": "other",
    "hyrax": "other", "caiman": "reptile", "gharial": "reptile",
    "boar": "pig", "babirusa": "pig", "collaredpeccary": "pig", "visayanwartypig": "pig", "commonwarthog": "pig",
    "hippopotamus": "rhino / hippo", "blackrhino": "rhino / hippo", "rhinoceros": "rhino / hippo",
    "giraffe": "giraffe", "zebra": "horse / equid", "zonkey": "horse / equid", "donkey": "horse / equid",
    "kiang": "horse / equid", "onager": "horse / equid", "wildass": "horse / equid",
    "camel": "camelid", "alpaca": "camelid", "guanaco": "camelid",
    "bison": "cattle / buffalo", "wisent": "cattle / buffalo", "yak": "cattle / buffalo", "zebu": "cattle / buffalo",
    "banteng": "cattle / buffalo", "anoa": "cattle / buffalo", "bull": "cattle / buffalo", "muskox": "cattle / buffalo",
    "feralcattle": "cattle / buffalo",
    "mouflon": "sheep / goat", "urial": "sheep / goat", "bharal": "sheep / goat", "chamois": "sheep / goat",
    "chinesegoral": "sheep / goat", "japaneseserow": "sheep / goat", "alpineibex": "sheep / goat",
    "elk": "deer", "wapiti": "deer", "caribou": "deer", "chital": "deer",
    "addax": "antelope", "bongo": "antelope", "bushbuck": "antelope", "blackbuck": "antelope", "dikdik": "antelope",
    "duiker": "antelope", "gerenuk": "antelope", "hartebeest": "antelope", "klipspringer": "antelope",
    "nilgai": "antelope", "oribi": "antelope", "oryx": "antelope", "reedbuck": "antelope", "suni": "antelope",
    "sharpesgrysbok": "antelope", "steinbucksteenbok": "antelope", "topi": "antelope", "waterbuck": "antelope",
    "wildebeest": "antelope", "roanantelope": "antelope",
    "beaver": "rodent", "agouti": "rodent", "capybara": "rodent", "chipmunk": "rodent", "coypu": "rodent",
    "degu": "rodent", "gerbil": "rodent", "gundi": "rodent", "guineapig": "rodent", "hamster": "rodent",
    "vole": "rodent", "woodchuck": "rodent", "patagonianmara": "rodent", "dormouse": "rodent",
    "jackrabbit": "rabbit / hare",
}
KEYWORDS = [  # applied in order after EXACT
    ("penguin", ["penguin"]),
    ("seal / walrus", ["seal", "sealion"]),
    ("hyena", ["hyena"]),
    ("dog / canid", ["dog", "wolf", "fox", "jackal", "malamute", "collie", "terrier", "shepherd", "husky",
                     "chihuahua", "dachshund", "dalmatian", "doberman", "bulldog", "pinscher", "schnauzer",
                     "retriever", "greatdane", "greyhound", "wolfhound", "komondor", "saluki", "chowchow",
                     "bullmastif"]),
    ("big cat", ["tiger", "leopard"]),
    ("domestic cat", ["domesticcat", "feralcat", "balinesecat"]),
    ("small wild cat", ["cat", "lynx", "serval"]),
    ("primate", ["monkey", "lemur", "lemar", "macaque", "baboon", "chimpanzee", "langur", "loris", "capuchin"]),
    ("civet / genet / mongoose", ["mongoose", "civet", "genet", "tangalunga"]),
    ("mustelid", ["otter"]),
    ("bear", ["bear"]),
    ("marsupial", ["kangaroo", "wallaby"]),
    ("rabbit / hare", ["rabbit", "hare"]),
    ("rodent", ["rat", "mouse", "squirrel"]),
    ("deer", ["deer", "muntjac"]),
    ("sheep / goat", ["sheep", "goat"]),
    ("cattle / buffalo", ["buffalo"]),
    ("horse / equid", ["horse"]),
]

# CUB-200-2011: last word of the class name -> coarse bird group
CUB_GROUPS = {
    "seabird": ["Albatross", "Auklet", "Cormorant", "Frigatebird", "Fulmar", "Guillemot", "Gull", "Jaeger",
                "Kittiwake", "Pelican", "Puffin", "Tern"],
    "waterfowl / diver": ["Grebe", "Loon", "Mallard", "Gadwall", "Merganser"],
    "warbler": ["Warbler", "Yellowthroat", "Redstart", "Ovenbird", "Waterthrush", "Chat"],
    "sparrow / bunting": ["Sparrow", "Bunting", "Junco", "Towhee"],
    "finch / grosbeak": ["Finch", "Goldfinch", "Grosbeak", "Cardinal"],
    "blackbird / oriole": ["Blackbird", "Oriole", "Cowbird", "Grackle", "Bobolink", "Meadowlark"],
    "flycatcher / kingbird": ["Flycatcher", "Kingbird", "Pewee", "Sayornis"],
    "woodpecker": ["Woodpecker", "Flicker"],
    "kingfisher": ["Kingfisher"],
    "hummingbird": ["Hummingbird", "Violetear"],
    "corvid": ["Jay", "Crow", "Raven", "Nutcracker"],
    "swallow": ["Swallow"],
    "wren": ["Wren"],
    "vireo": ["Vireo"],
    "cuckoo / roadrunner / ani": ["Cuckoo", "Geococcyx", "Ani"],
    "mimid / thrush-like": ["Catbird", "Mockingbird", "Thrasher"],
    "tanager": ["Tanager"],
    "waxwing / shrike / starling": ["Waxwing", "Shrike", "Starling"],
    "nightjar": ["Will", "Nighthawk"],
    "small songbird (other)": ["Creeper", "Nuthatch", "Pipit", "Lark", "Widow"],
}
CUB_MAP = {w: g for g, ws in CUB_GROUPS.items() for w in ws}


def coarse(src, species, pid):
    if src == "Animal_Pose":  # multi-animal images: "cat|dog"; keep single-species ones
        sp = set(species.split("|"))
        return sp.pop() if len(sp) == 1 else None
    if src == "DogFLW":
        return "dog"
    if src == "CUB-200-2011":
        return CUB_MAP.get(pid.split(".", 1)[1].split("_")[-1], "other bird")
    if species in EXACT:
        return EXACT[species]
    for g, kws in KEYWORDS:
        if any(k in species for k in kws):
            return g
    return "other"


def read_labels():
    lab = {}
    for src in ("AnimalWeb", "Animal_Pose", "DogFLW", "CUB-200-2011"):
        for split in ("train", "test"):
            with open(os.path.join(AP, src, f"{split}.csv")) as f:
                for r in csv.DictReader(f):
                    lab[f"{src}/{r['image']}"] = (r["species"], r["id"])
    return lab


def pts_of(parts):
    """{animal: (n, 2) finite keypoints}"""
    out = {}
    for items in parts.values():
        for _, a, v in items:
            v = np.asarray(v, np.float64).reshape(-1, 2)
            v = v[np.isfinite(v).all(1)]
            if len(v):
                out.setdefault(a, []).append(v)
    return {a: np.concatenate(v) for a, v in out.items()}


def score(parts, W, H):
    """(single animal, parts drawn, annotated extent in px): larger is a better example."""
    pa = pts_of(parts)
    if not pa:
        return None
    a = max(pa, key=lambda k: len(pa[k]))
    p = pa[a]
    ext = math.sqrt(max(np.ptp(p[:, 0]), 1) * max(np.ptp(p[:, 1]), 1))
    n_parts = sum(M.has_shape([it for it in items if it[1] == a]) for items in parts.values())
    return (len(pa) == 1, n_parts, min(ext, 400), a)


def crop_box(parts, animal, W, H, src):
    p = pts_of(parts)[animal]
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    m = 0.6 if src in ("AnimalWeb", "DogFLW") else 0.35
    w, h = max(x1 - x0, 24), max(y1 - y0, 24)
    s = max(w, h) * (1 + 2 * m)  # square crop
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = min(s, max(W, H))
    bx0 = int(np.clip(cx - s / 2, 0, max(W - s, 0)))
    by0 = int(np.clip(cy - s / 2, 0, max(H - s, 0)))
    return bx0, by0, int(min(bx0 + s, W)), int(min(by0 + s, H))


def render(job):
    p, parts, animal, src, sigma_file = job
    logging.disable(logging.INFO)
    ds = M.make_ds(M.resize_tf(), sigma_file)
    img = read_image(p)
    W, H = img.size
    maps = ds.generate_heatmap(img, parts, p)
    x0, y0, x1, y1 = crop_box(parts, animal, W, H, src)
    side = 256
    w, h = x1 - x0, y1 - y0  # keep the aspect: fit the longer side, pad the other with black
    tw, th = (side, max(1, round(side * h / w))) if w >= h else (max(1, round(side * w / h)), side)
    ox, oy = (side - tw) // 2, (side - th) // 2

    def fit(a, mode):
        out = np.zeros((side, side) + a.shape[2:], np.float32)
        r = Image.fromarray(a).resize((tw, th), mode)
        out[oy:oy + th, ox:ox + tw] = np.asarray(r, np.float32)
        return out

    im = fit(np.asarray(img.convert("RGB").crop((x0, y0, x1, y1))), Image.BILINEAR) / 255.0
    drawn = sorted(maps)
    hm = np.stack([fit(maps[c][y0:y1, x0:x1].astype(np.float32), Image.BILINEAR) for c in drawn]) \
        if drawn else np.zeros((0, side, side))
    return im, hm, drawn, (W, H)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=M.ROOT)
    ap.add_argument("--sigma-file", default=M.OUT_JSON)
    ap.add_argument("--out", default=M.SANITY)
    ap.add_argument("--dogflw-breeds", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    with open(a.sigma_file) as f:
        sig = json.load(f)["images"]
    lab = read_labels()
    samples = M.load_samples(a.root, 0)
    rng = random.Random(a.seed)

    groups = {}  # src -> group -> [(score, p, parts, species/pid)]
    for p, _, _, _, parts in samples:
        key = M.key_of(p)
        src = M.src_of(p)
        species, pid = lab[key]
        e = sig[key]
        s = score(parts, e["W"], e["H"])
        if s is None:
            continue
        g = coarse(src, species, pid)
        if g is None:
            continue
        if src == "DogFLW":
            g = pid  # one cell per breed, chosen below
        groups.setdefault(src, {}).setdefault(g, []).append((s, p, parts, species if src == "AnimalWeb" else pid))

    jobs, meta = [], []
    for src in sorted(groups):
        gs = groups[src]
        names = sorted(gs)
        if src == "DogFLW":
            names = rng.sample(names, min(a.dogflw_breeds, len(names)))
        for g in names:
            cand = sorted(gs[g], key=lambda x: x[0][:3], reverse=True)[:5]
            s, p, parts, sp = rng.choice(cand)
            jobs.append((p, parts, s[3], src, a.sigma_file))
            label = f"dog ({g})" if src == "DogFLW" else g
            meta.append((src, label, sp, len(gs[g]), sig[M.key_of(p)], parts, s[3]))

    with Pool(a.workers) as pool:
        out = pool.map(render, jobs, chunksize=1)

    os.makedirs(a.out, exist_ok=True)
    for src in sorted(groups):
        cells = [(m, o) for m, o in zip(meta, out) if m[0] == src]
        n = len(cells)
        cols = min(6, n)
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(2.7 * cols, 3.4 * rows + 0.6), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        used = set()
        for ax, ((_, label, sp, cnt, entry, parts, animal), (im, hm, drawn, (W, H))) in zip(axes.flat, cells):
            used |= set(drawn)
            if drawn:
                rgb, al = viz_parts.colorize_heatmaps(hm, [COLORS[c] for c in drawn])
                ax.imshow(viz_parts.overlay_heatmap(im, rgb, al))
            else:
                ax.imshow(im)
            ss = [s for name in PARTS for (_, an, _), s in zip(parts.get(name, []), entry.get(name, []))
                  if s and an == animal]
            sub = sp if src in ("AnimalWeb", "CUB-200-2011") else ""
            if src == "CUB-200-2011":
                sub = sp.split(".", 1)[1].replace("_", " ")
            rng_s = f"sigma224 {min(ss):.1f}-{max(ss):.1f}" if ss else ""
            ax.set_title(f"{label}  (n={cnt})\n{sub[:30]}\n{rng_s}, {W}x{H}", fontsize=7)
        handles = [Patch(color=COLORS[c], label=PARTS[c]) for c in sorted(used)]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
        what = "breed (coarse: dog)" if src == "DogFLW" else "coarse group"
        fig.suptitle(f"{src}: one image per {what}, {n} cells; adaptive-sigma heatmaps "
                     f"({os.path.basename(a.sigma_file)}), cropped to the animal", fontsize=9)
        plt.tight_layout(rect=(0, 0.03, 1, 0.97))
        path = os.path.join(a.out, f"coarse_{src}.png")
        plt.savefig(path, dpi=100)
        plt.close(fig)
        print(f"wrote {path} ({n} cells: {', '.join(c[0][1] for c in cells)})")


if __name__ == "__main__":
    main()
