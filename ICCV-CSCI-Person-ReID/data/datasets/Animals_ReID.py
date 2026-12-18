

import os
import re
import json
import glob
import h5py
import random
import math
import logging
import numpy as np
import os.path as osp
from scipy.io import loadmat
from tools.utils import mkdir_if_missing, write_json, read_json

from collections import defaultdict
import pandas as pd 


class BASE(object):
    def __init__(self, img_folder=None, retain_box=None, test_mode=None, **kwargs):
        self.retain_box = retain_box

        ann_root = self.process_root()
        ann_file = os.path.join(ann_root, 'Datasets', self.dataset)
        self.dataset_dir = osp.join(self.root, img_folder)

        train_ann = os.path.join(ann_file, 'train.csv')
        if test_mode:
            test_ann = os.path.join(ann_file, 'test.csv')
        else:
            test_ann = os.path.join(ann_file, 'val.csv')
        

        train, num_train_pids, num_train_imgs, num_train_clothes, pid2clothes = \
            self._process_dir(train_ann)

        test, num_test_pids, num_test_imgs, num_test_clothes, _ = \
            self._process_dir(test_ann)

        self.print_stats(num_train_pids, num_test_pids, num_train_imgs, num_test_imgs)

        self.train = train
        self.test = test
        
        self.num_train_pids = num_train_pids
        self.num_train_clothes = num_train_clothes
        self.num_test_imgs = num_test_imgs
        self.pid2clothes = pid2clothes
       
    def break_coordinates(self, point):
        if not isinstance(point, str):  # iPanda-50 / Amur Tigers / SealID have an all-NaN bbox column
            return None
        point = [float(e) for e in point.split(",")]
        return point

    def process_root(self):
        script_path = os.path.realpath(__file__)
        script_path = script_path.split("/")[:-4]
        return "/".join(script_path)

    def _process_dir(self, ann_file, num_clothes = 1):
        df = pd.read_csv(ann_file, )
        pid2label = {e: i for i,e in enumerate(df.id.unique())}
        cam2label = {e: i for i,e in enumerate(df.image.unique())}

        num_pids = len(pid2label)
        
        dataset = []
        images_info = []
        pid2clothes = np.zeros((num_pids, num_clothes))
        
        for image, pid, box in zip(df.image, df.id, df.bbox):
            cam_id = cam2label[image]    
            pid = pid2label[pid]
            img = os.path.join(self.dataset_dir, image)
            assert os.path.exists(img), f"Path Doesnt exist {img}"
            box = self.break_coordinates(box)
            dataset.append((img, pid, cam_id, 0, box))
            pid2clothes[pid, 0] = 1
    
        num_imgs = len(dataset)
        return dataset, num_pids, num_imgs, num_clothes, pid2clothes

    def print_stats(self, num_train_pids, num_test_pids, num_train_imgs, num_test_imgs):
        num_total_pids = num_train_pids + num_test_pids
        num_total_imgs = num_train_imgs + num_test_imgs
        num_total_clothes = 0

        logger = logging.getLogger('EVA-attribure')
        logger.info(f"=> {self.dataset} loaded")
        logger.info("Dataset statistics:")
        logger.info("  ----------------------------------------")
        logger.info("  subset   | # ids | # images | # clothes")
        logger.info("  ----------------------------------------")
        logger.info("  train    | {:5d} | {:8d} | {:9d}".format(num_train_pids, num_train_imgs, num_total_clothes))
        logger.info("  test     | {:5d} | {:8d} | {:9d}".format(num_test_pids, num_test_imgs, num_total_clothes))
        logger.info("  ----------------------------------------")
        logger.info("  total    | {:5d} | {:8d} | {:9d}".format(num_total_pids, num_total_imgs, num_total_clothes))
        logger.info("  ----------------------------------------")


    
    

class iPanda_50(BASE):
    def __init__(self, root='data', test_mode=None, **kwargs):
        self.root = root
        self.dataset = 'iPanda-50'
        super().__init__(img_folder=self.dataset, test_mode=test_mode)
        
class Amur_Tigers(BASE):
    def __init__(self, root='data', test_mode=None,  **kwargs):
        self.root = root
        self.dataset = 'Amur Tigers'
        super().__init__(img_folder=self.dataset, test_mode=test_mode)
        
class SealID_full(BASE):
    def __init__(self, root='data', test_mode=None,  **kwargs):
        self.root = root
        self.dataset = 'SealID_full'
        super().__init__(img_folder='SealID', test_mode=test_mode)


class GZCD(BASE):
    def __init__(self, root='data', test_mode=None, **kwargs):
        self.root = root
        self.dataset = 'GZCD'
        super().__init__(img_folder=self.dataset, retain_box=True, test_mode=test_mode)
                                
class Shark_Whale(BASE):
    def __init__(self, root='data', test_mode=None, **kwargs):
        self.root = root
        self.dataset = 'whaleshark.coco'
        super().__init__(img_folder=self.dataset, test_mode=test_mode)
                     
        
class Pigeons(BASE):
    def __init__(self, root='data', test_mode=None, **kwargs):
        self.root = root
        self.dataset = 'Pigeons'
        super().__init__(img_folder=self.dataset, test_mode=test_mode)
                     
class Petface_Dog(BASE):
    def __init__(self, root='data', test_mode=None, **kwargs):
        self.root = root
        self.dataset = 'Petface_dog'
        super().__init__(img_folder='Petface', test_mode=test_mode)
                     
class ELPephants(BASE):
    def __init__(self, root='data', test_mode=None, **kwargs):
        self.root = root
        self.dataset = 'ELPephants'
        super().__init__(img_folder=self.dataset, test_mode=test_mode)
                     
        




class Animal_Parts(object):
    """Body-part samples from the four keypoint datasets, read from their split csvs
    <repo>/Datasets/Animal_Parts/<dataset>/{train,test}.csv (written by Datasets/split.py; see Datasets/Animal_Parts/README.md).

    The csvs keep each dataset's own part columns (VIZ_BODY_PARTS PART_GROUPS, e.g. AnimalWeb "Left Eyes",
    "Right Eyes", "Nose", "Mouth"); the process_* method of each dataset groups them into the overall parts
    shared by all datasets (Eyes, Mouth, Ear, Tail, Legs, Wings) and names each photo's identity.
    One csv row is one photo; a photo with several animals holds one "|"-separated entry per animal.

    pids: every dataset gets its own contiguous block (in DATASETS order), so pids never overlap across
    datasets, and a pid is at the same level everywhere: a species / breed where the dataset labels one
    (AnimalWeb, DogFLW, CUB), else one individual animal (Animal_Pose: one photo). `datasets=[...]` loads a
    subset; pids keep their global values in self.test and in pid2name / pid_ranges.
    self.train holds training labels instead: the train pids relabelled 0 .. num_train_pids - 1, so test-only
    pids get no classifier output (self.train_label2pid[label] = global pid).

    self.train / self.test: (image_path, pid, cam_id, clothes_id=0, parts) with
        parts = {part: [(kind, animal, (n, 2) float32 array of (x, y)), ...]}: one entry per shape of the
        part ("point" / "chain" / "polygon", see group_parts); `animal` indexes the animal in the image.
        A part the source dataset labels but that is not visible maps to []; a part it never labels is absent.
    self.pid2name[pid] = (dataset, name); self.pid_ranges[dataset] = (first pid, last pid).
    """
    CSV_DIR = ("Datasets", "Animal_Parts")
    DATASETS = ("AnimalWeb", "Animal_Pose", "DogFLW", "CUB-200-2011")  # loading order = pid block order
    ANIMAL_SEP = "|"  # split.py ANIMAL_SEP: joins the per-animal entries of one photo

    # overall part -> [(shape kind, csv column), ...]: one shape per column, per animal
    PART_GROUPS = {
        "AnimalWeb": {
            "Eyes":  [("chain", "Left Eyes"), ("chain", "Right Eyes")],      # eye corners
            "Mouth": [("point", "Nose"), ("polygon", "Mouth")],              # nose tip, lips
        },
        "Animal_Pose": {                                                     # "Neck" (throat, withers) unused
            "Eyes":  [("point", "Left Eyes"), ("point", "Right Eyes")],
            "Mouth": [("point", "Nose")],
            "Ear":   [("point", "Left Ear"), ("point", "Right Ear")],        # ear bases
            "Tail":  [("point", "Tail")],                                    # tail base
            "Legs":  [("chain", "Left Front Leg"), ("chain", "Right Front Leg"),   # elbow -> knee -> paw
                      ("chain", "Left Back Leg"), ("chain", "Right Back Leg")],
        },
        "DogFLW": {                                                          # "Forehead", "Muzzle" unused
            "Ear":   [("polygon", "Right Ear"), ("polygon", "Left Ear")],    # ear outlines
            "Eyes":  [("polygon", "Right Eye"), ("polygon", "Left Eye")],
            "Mouth": [("polygon", "Nose"), ("polygon", "Mouth")],
        },
        "CUB-200-2011": {                                                    # head, body points unused
            "Eyes":  [("point", "Left Eye"), ("point", "Right Eye")],
            "Mouth": [("point", "Beak")],
            "Wings": [("point", "Left Wing"), ("point", "Right Wing")],
            "Legs":  [("point", "Left Leg"), ("point", "Right Leg")],
            "Tail":  [("point", "Tail")],
        },
    }

    # parts a source dataset never labels but that (some of) its images cannot show: {dataset: {part: (mode, names)}},
    # names = lowercase substrings of the image file name:
    #   ("all_but", names): no image of the dataset shows the part, except those matching names ((): none does)
    #   ("only", names):    only the images matching names cannot show it
    # Where the part cannot be shown its presence label is known to be 0, so ImageDataset_Parts counts it as
    # annotated there (presence_mask True, no shapes -> part_mask False -> presence label 0); elsewhere it stays
    # unknown and is left out of the presence loss. The Animal_Pose bird photos come from their VOC Annotations xml.
    # - Wings: Animal_Pose (cat, cow, dog, horse, sheep) and DogFLW (dogs) have none, but 17 Animal_Pose VOC
    #   photos also show a bird (VOC Annotations xml), so their Wings label is unknown. AnimalWeb's 350 species
    #   are mammals and two reptiles except 11 penguins (775 train / 193 test images); its file names are
    #   <species>_<n>.jpg, e.g. "emperorpenguin_12.jpg".
    # - Ear (external ears): none in CUB birds, nor in these AnimalWeb species: the true seals ("seal_" matches
    #   "harbourseal_3.jpg" but not the eared "californiansealion_3.jpg"), walrus, penguins, caiman, gharial,
    #   dugong, platypus, echidna.
    ABSENT_PARTS = {
        "Animal_Pose": {"Wings": ("all_but", (
            "2008_002150", "2008_004763", "2008_005601", "2008_007319", "2008_007486", "2009_003677",
            "2010_001715", "2010_002168", "2010_002955", "2010_003028", "2010_004431", "2010_005452",
            "2010_005993", "2011_000548", "2011_000834", "2011_002347", "2011_002464"))},
        "DogFLW":      {"Wings": ("all_but", ())},
        "AnimalWeb":   {"Wings": ("all_but", ("penguin",)),
                        "Ear":   ("only", ("seal_", "walrus_", "penguin_", "caiman_", "gharial_", "dugong_",
                                           "platypus_", "echidna_"))},
        "CUB-200-2011": {"Ear": ("all_but", ())},
    }

    # per source dataset, multiplier on the heatmap Gaussian sigma of each part (data/dataset_loader.py
    # ImageDataset_Parts: sigma = sigma_frac * the animal's keypoint extent (>= min_sigma) * PART_RADIUS[ds][part]).
    # Every dataset uses the original global multipliers (Eyes 2.0, Mouth 1.5,
    # Ear 2.0, Tail 1.5, Legs 1.5, Wings 2.5), which trained well (90% pointing at 7f918c7). The per-dataset
    # values tried after that (e.g. CUB Eyes 0.9) shrank CUB / Animal_Pose eye and beak regions below one
    # 16 px patch. The only exception is AnimalWeb: its extent is the face, so its Eyes / Mouth blobs were the
    # smallest of all (median sigma 3.4 / 2.6 px at 224 px with the original values); 4.5 brings them to about
    # 8 px, a region of ~2 patches. DogFLW is the other exception: its parts are outline polygons (ears, eyes,
    # nose / mouth) filled with 1 inside, so sigma is only the halo around the outline; with 2.0 / 1.5 (median
    # sigma ~12 px at 224) the ear blobs were several times the ear. 0.6 (median ~3.5 px) keeps a thin halo.
    # Parts still too small for one 16 px patch (DogFLW eyes, distant Animal_Pose / CUB heads) are raised by
    # the loader's patch floor (ImageDataset_Parts min_patch_mean), not here.
    # Only the default rule uses them: with DATA.PART_SIGMA_FILE (Datasets/Animal_Parts/part_sigma.json, rule in
    # Datasets/Animal_Parts/adaptive_sigma.py, written by Datasets/Animal_Parts/make_part_targets.py) they are unused.
    PART_RADIUS = {
        "AnimalWeb":    {"Eyes": 4.5, "Mouth": 4.5},
        "Animal_Pose":  {"Eyes": 2.0, "Mouth": 1.5, "Ear": 2.0, "Tail": 1.5, "Legs": 1.5},
        "DogFLW":       {"Eyes": 0.6, "Mouth": 0.6, "Ear": 0.6},
        "CUB-200-2011": {"Eyes": 2.0, "Mouth": 1.5, "Tail": 1.5, "Legs": 1.5, "Wings": 2.5},
    }

    # pid name of a csv row, per dataset (norm_name is applied after): AnimalWeb = species (file name
    # <species>_<n>.jpg, all the photo's faces are one species); Animal_Pose has no breed / identity labels,
    # so every photo is its own individual: first animal's category + file stem, e.g. "catca103"; DogFLW =
    # breed, the ImageNet synset in the file name ("dogn02085620"); CUB = class folder, number kept in front
    # so pids follow the official class order ("001.Black_footed_Albatross" -> "001blackfootedalbatross")
    PID_NAME = {
        "AnimalWeb":    lambda r: r["species"].split("|")[0],
        "Animal_Pose":  lambda r: r["species"].split("|")[0] + os.path.basename(r["id"]),
        "DogFLW":       lambda r: "dog" + r["id"],
        "CUB-200-2011": lambda r: r["id"],
    }

    # per source dataset, sigma multiplier for the "chain" shapes of a part, in place of PART_RADIUS: a chain
    # (Animal_Pose leg: elbow -> knee -> paw) is drawn as a line about one 16 px patch wide along the limb
    # instead of a blob. With PART_RADIUS Legs 1.5 sigma was ~0.29 x the leg length (median 12.6 px at 224),
    # so the >= 0.5 band was ~0.7 x the leg length wide and the four legs merged into one blob. Legs left as a
    # single point (only the paw visible; every CUB leg) keep PART_RADIUS.
    CHAIN_RADIUS = {
        "Animal_Pose": {"Legs": 0.75},
    }

    @staticmethod
    def process_root():
        # repo root (Animal-ReID/): 4 levels above this file
        return "/".join(os.path.realpath(__file__).split("/")[:-4])

    def __init__(self, root=None, datasets=None, **kwargs):
        datasets = list(datasets or self.DATASETS)
        unknown = set(datasets) - set(self.DATASETS)
        assert not unknown, f"unknown datasets {sorted(unknown)}; choices {self.DATASETS}"
        self._parse(root)  # all four, so pids and cam_ids are the same whatever subset is loaded

        keep = lambda samples: [e for e in samples if self.pid2name[e[1]][0] in datasets]
        self.train, self.test = keep(self.train), keep(self.test)
        for name in datasets:
            lo, hi = self.pid_ranges[name]
            self.print_stats(name, [e for e in self.train if lo <= e[1] <= hi],
                             [e for e in self.test if lo <= e[1] <= hi])
        self.print_stats("All datasets", self.train, self.test)

        # Training labels: the pids that occur in train, relabelled 0 .. num_train_pids - 1 (in global pid
        # order), so the classifier has one output per train identity and none for test-only pids (e.g. the
        # Animal_Pose test photos). Test samples keep their global pids: they are never classified.
        # train_label2pid[label] = global pid, so pid2name[train_label2pid[label]] still names a train label.
        self.train_label2pid = sorted({e[1] for e in self.train})
        pid2label = {pid: label for label, pid in enumerate(self.train_label2pid)}
        self.train = [(img, pid2label[pid], *rest) for img, pid, *rest in self.train]
        self.num_train_pids = len(self.train_label2pid)
        self.num_train_clothes = 1
        self.num_test_imgs = len(self.test)
        self.pid2clothes = None

    def _parse(self, root):
        self.train, self.test = [], []
        self.pid2name, self.pid_ranges = [], {}
        for name in self.DATASETS:
            splits = []
            for split in ("train", "test"):
                path = os.path.join(self.process_root(), *self.CSV_DIR, name, f"{split}.csv")
                assert os.path.isfile(path), (f"{path} not found; generate it with "
                                              f"`python Datasets/split.py --out Datasets/ --only {name}`")
                df = pd.read_csv(path, dtype=str, keep_default_na=False)
                # image paths in the csv are relative to the dataset folder under the data root
                splits.append([(os.path.join(root, name, img), n, parts)
                               for img, n, parts in self.group_parts(df, name)])
            train, test = self.assign_pids(name, *splits)
            self.train.extend(train)
            self.test.extend(test)

        # cam_id = a unique integer per image, 0 .. total images - 1 (train first, then test)
        n_train = len(self.train)
        self.train = [(img, pid, cam_id, 0, parts) for cam_id, (img, pid, parts) in enumerate(self.train)]
        self.test = [(img, pid, n_train + i, 0, parts) for i, (img, pid, parts) in enumerate(self.test)]

    def group_parts(self, df, dataset):
        """csv rows -> [(image relative to the dataset folder, pid name, parts)], parts = {part: [(kind,
        animal, (n, 2) float32 array of (x, y)), ...]} grouped by PART_GROUPS[dataset], one animal index per
        "|" entry, every part of the dataset present ([] if no visible shape). Points with v == 0 or non-finite
        coordinates are dropped; a shape left with fewer points degrades (polygon < 3 -> chain, 1 -> point)."""
        groups = self.PART_GROUPS[dataset]
        missing = {c for shapes in groups.values() for _, c in shapes} - set(df.columns)
        assert not missing, f"{dataset}: csv lacks the part columns {sorted(missing)}"
        out = []
        for r in df.to_dict("records"):
            n_animals = r["species"].count(self.ANIMAL_SEP) + 1
            parts = {part: [] for part in groups}
            for a in range(n_animals):
                for part, shapes in groups.items():
                    for kind, col in shapes:
                        cells = r[col].split(self.ANIMAL_SEP)
                        assert len(cells) == n_animals, f"{dataset}: {r['image']} {col} has {len(cells)} animals"
                        k = np.array(cells[a].replace(";", ",").split(","), dtype=np.float64).reshape(-1, 3)
                        k = k[np.isfinite(k[:, :2]).all(1) & (k[:, 2] > 0), :2].astype(np.float32)
                        if len(k):
                            kd = "point" if len(k) == 1 else "chain" if kind == "polygon" and len(k) < 3 else kind
                            parts[part].append((kd, a, k))
            out.append((r["image"], self.norm_name(self.PID_NAME[dataset](r)), parts))
        return out

    @staticmethod
    def norm_name(name):
        return re.sub(r"[^0-9a-z]", "", name.lower())  # "Black_footed_Albatross" -> "blackfootedalbatross"

    def assign_pids(self, dataset, train, test):
        # name -> pid for this dataset only: a new contiguous block after the pids already handed out
        names = sorted({n for _, n, _ in train + test})
        offset = len(self.pid2name)
        name2pid = {n: offset + i for i, n in enumerate(names)}
        self.pid2name.extend((dataset, n) for n in names)
        self.pid_ranges[dataset] = (offset, offset + len(names) - 1)
        if dataset == "Animal_Pose":  # one pid per photo: two photos must never share a name
            assert len(names) == len(train) + len(test), "Animal_Pose: two photos share a pid name"
        relabel = lambda samples: [(img, name2pid[n], parts) for img, n, parts in samples]
        return relabel(train), relabel(test)

    @classmethod
    def build_annotations(cls, root, out_dir, pids_path=None):
        """Export what Animal_Parts loads to <out_dir>/<dataset>/{train,test}.json + pids.json, the format
        Datasets/Animal_Parts/verify_animal_parts.py checks (--ann-dir out_dir). pids_path: also write
        pids.json there (the reference copy in Datasets/Animal_Parts/)."""
        self = cls.__new__(cls)
        self._parse(root)

        def rows(samples):
            return [{"image": os.path.relpath(img, root), "pid": pid, "cam_id": cam_id,
                     "dataset": self.pid2name[pid][0], "species": self.pid2name[pid][1],
                     "parts": {k: [{"kind": kind, "animal": animal,
                                    "pts": np.round(pts.astype(np.float64), 2).tolist()}
                                   for kind, animal, pts in v] for k, v in parts.items()}}
                    for img, pid, cam_id, _, parts in samples]

        for name in self.pid_ranges:
            os.makedirs(os.path.join(out_dir, name), exist_ok=True)
            for split, samples in (("train", self.train), ("test", self.test)):
                with open(os.path.join(out_dir, name, f"{split}.json"), "w") as f:
                    json.dump(rows([e for e in samples if self.pid2name[e[1]][0] == name]), f)
        for path in {os.path.join(out_dir, "pids.json"), pids_path} - {None}:
            with open(path, "w") as f:  # one pid per line, readable
                f.write('{\n"pid_ranges": ' + json.dumps(self.pid_ranges) + ',\n"pid2name": [\n')
                f.write(",\n".join(json.dumps(list(x)) for x in self.pid2name) + "\n]\n}\n")
        print(f"wrote {len(self.train)} train / {len(self.test)} test samples, "
              f"{len(self.pid2name)} pids to {out_dir}")
        return out_dir

    def print_stats(self, name, train, test):
        # works on (img, pid, cam_id, clothes_id, parts) samples
        def stats(samples):
            ids = {e[1] for e in samples}
            parts = {k for e in samples for k, v in e[-1].items() if len(v)}  # parts with >= 1 point
            return ids, parts

        train_ids, train_parts = stats(train)
        test_ids, test_parts = stats(test)

        logger = logging.getLogger('EVA-attribure')
        logger.info(f"=> {name} loaded")
        logger.info("Dataset statistics:")
        logger.info("  ------------------------------------------------")
        logger.info("  subset   | # ids | # images | # unique body parts")
        logger.info("  ------------------------------------------------")
        logger.info("  train    | {:5d} | {:8d} | {:9d}".format(len(train_ids), len(train), len(train_parts)))
        logger.info("  test     | {:5d} | {:8d} | {:9d}".format(len(test_ids), len(test), len(test_parts)))
        logger.info("  ------------------------------------------------")
        logger.info("  total    | {:5d} | {:8d} | {:9d}".format(len(train_ids | test_ids), len(train) + len(test),
                                                             len(train_parts | test_parts)))
        logger.info("  ------------------------------------------------")
