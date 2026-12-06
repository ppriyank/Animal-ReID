# Animal_Parts: body-part keypoints for part-token training

Body-part samples from four keypoint datasets: AnimalWeb, Animal-Pose, DogFLW and CUB-200-2011. Each sample
has a pid and its body parts stored as shapes (points, polylines, polygons).

All parsing, cleaning and splitting happens once, in `Datasets/split.py`, which writes the split csvs
`Datasets/Animal_Parts/<dataset>/{train,test}.csv` (one row per photo, with the dataset's own part columns).
`Animal_Parts` in `ICCV-CSCI-Person-ReID/data/datasets/Animals_ReID.py` reads those csvs (about 4 s): its
`process_*` method per dataset groups the official part columns into the shared parts below and assigns
the pids.

## Files

```
Datasets/
└── Animal_Parts/
    ├── <dataset>/{train,test}.csv (+ species.csv)  # split.py output: AnimalWeb, Animal_Pose, DogFLW, CUB-200-2011
    ├── pids.json               # reference copy of the pid table Animal_Parts builds: pid blocks + pid -> (dataset, name)
    ├── build_annotations.py    # exports what Animal_Parts loads to JSON (+ pids.json) for the verifier
    └── verify_animal_parts.py  # checks that export (uses Datasets/verify.py)
```

csv format: `image, id, species, bbox`, then one column per `PART_GROUPS` group of
`Datasets/VIZ_BODY_PARTS/<dataset>.py` holding `x,y,v;x,y,v;...` (v = visibility, 0 = not annotated).
A photo with several annotated animals is one row: `species`, `bbox` and every part column hold one entry
per animal, joined by `|`, in the same animal order.

`pids.json` holds `pid_ranges` (`{dataset: [first pid, last pid]}`) and `pid2name`
(`pid2name[pid] = [dataset, name]`). `Animal_Parts` computes the same table from the csvs at load time.

JSON export format (one record per image, written by `build_annotations.py`):

```json
{"image": "AnimalWeb/animal_dataset_v1_clean_check/aardvark_15.jpg",   // relative to the data root
 "pid": 0, "cam_id": 10, "dataset": "AnimalWeb", "species": "aardvark",
 "parts": {"Eyes":  [{"kind": "chain",   "animal": 0, "pts": [[x, y], [x, y]]},
                     {"kind": "chain",   "animal": 0, "pts": [[x, y], [x, y]]},
                     {"kind": "chain",   "animal": 1, "pts": [[x, y], [x, y]]}, ...],
           "Mouth": [{"kind": "point",   "animal": 0, "pts": [[x, y]]},
                     {"kind": "polygon", "animal": 0, "pts": [[x, y], [x, y], [x, y], [x, y]]}, ...]}}
```

Each part is a list of shapes, with coordinates in original-image pixels:

| `kind` | Meaning | Points |
|---|---|---|
| `point` | A single keypoint | 1 |
| `chain` | A polyline through the points in order, e.g. elbow → knee → paw | ≥ 2 |
| `polygon` | A filled region; the points are ordered by angle around their centre | ≥ 3 |

- **`animal`** says which animal in the image a shape belongs to. A photo can hold several animals.
- **Hidden points:** only visible, finite points are stored. A shape left with fewer points than its kind
  needs is downgraded (polygon → chain → point), and a shape with no visible point is dropped.
- **Part key missing:** this dataset never labels the part (AnimalWeb has no `Ear`, for example). Ignore
  it in the loss. `ImageDataset_Parts` sets `part_mask = False` for it.
- **Empty list `[]`:** the dataset labels the part, but it isn't visible in this image. Treat it as
  "not here".

`Animal_Parts(root, datasets=None)` (root = the raw data root) gives `self.train` / `self.test` as
`(abs image path, pid, cam_id, clothes_id=0, {part: [(kind, animal, (n, 2) float32 array), ...]})`.
It also provides `self.pid2name` and `self.pid_ranges`. `datasets=["DogFLW"]` loads a subset; pids keep
their global values in `self.test`. `self.train` holds training labels instead: only the pids seen in train,
relabelled `0 … num_train_pids − 1`, so test-only pids get no classifier output
(`self.train_label2pid[label]` gives the global pid back).

Grouping of the csv columns (`Animal_Parts.PART_GROUPS`, one shape per column and animal):

| Part | AnimalWeb | Animal-Pose | DogFLW | CUB |
|---|---|---|---|---|
| Eyes | Left Eyes, Right Eyes (chains) | Left Eyes, Right Eyes | Right Eye, Left Eye (polygons) | Left Eye, Right Eye |
| Mouth | Nose (point), Mouth (polygon) | Nose | Nose, Mouth (polygons) | Beak |
| Ear | – | Left Ear, Right Ear | Right Ear, Left Ear (polygons) | – |
| Tail | – | Tail | – | Tail |
| Legs | – | Left/Right Front/Back Leg (chains) | – | Left Leg, Right Leg |
| Wings | – | – | – | Left Wing, Right Wing |
| unused | – | Neck | Forehead, Muzzle | Head, Throat, Breast, Belly, Back |

## Rebuild and verify

```bash
cd ~/Animal-ReID
python Datasets/split.py --out Datasets/ --only Animal_Pose AnimalWeb CUB-200-2011 DogFLW            # ~16 s
python Datasets/Animal_Parts/build_annotations.py --out /tmp/animal_parts_json                       # ~12 s
python Datasets/Animal_Parts/verify_animal_parts.py --ann-dir /tmp/animal_parts_json                 # ~1 min
python Datasets/Animal_Parts/verify_animal_parts.py --ann-dir /tmp/animal_parts_json --verify-decode # ~3 min
```

`--root` (default `/data/priyank/synthetic/Animals`) is the folder that holds `AnimalWeb/`, `Animal_Pose/`,
`DogFLW/` and `CUB-200-2011/`. csv image paths are relative to the dataset folder in it.

Re-split after changing a `split.py` loader, a `VIZ_BODY_PARTS` `PART_GROUPS` definition or the split rules;
re-export and re-verify after changing `Animal_Parts.PART_GROUPS` or the pid rules. If you change part
membership, update `EXPECTED_IDS` in `verify_animal_parts.py` to match.

## Summary

| Dataset | pid means | pids | train imgs | test imgs | train / test pids | Parts |
|---|---|---|---|---|---|---|
| AnimalWeb | species | 0–349 (350) | 15,185 | 3,805 | 350 / 338 | Eyes, Mouth |
| Animal-Pose | one individual (one photo) | 350–4926 (4,577) | 3,604 | 973 | 3,604 / 973 | Eyes, Mouth, Ear, Tail, Legs |
| DogFLW | breed | 4927–5046 (120) | 3,847 | 479 | 120 / 120 | Eyes, Mouth, Ear |
| CUB-200-2011 | species | 5047–5246 (200) | 5,994 | 5,794 | 200 / 200 | Eyes, Mouth, Tail, Legs, Wings |
| **Total** | | **0–5246 (5,247)** | **28,630** | **11,051** | | 6 parts |

`cam_id` is a unique integer per image. It runs 0–28,629 over train, then 28,630–39,680 over test, in the
dataset order above.

## Pids

- **Same meaning in every dataset:** a pid is a species or breed where the dataset provides one.
  Otherwise it is one individual animal. A coarse category such as "dog" is never used as a pid.
- **No overlap:** each dataset gets its own contiguous block of pids, in the order AnimalWeb → Animal-Pose
  → DogFLW → CUB (`Animal_Parts.DATASETS`). The same name in two datasets gives two different pids
  (AnimalWeb `horse` ≠ an Animal-Pose horse).
- **Names are normalised:** lowercased, with only letters and digits kept. Within a block, pids are
  numbered in sorted name order.

| Dataset | pid source |
|---|---|
| AnimalWeb | Species from the file name `<species>_<n>.jpg`. |
| Animal-Pose | There are no breed or identity labels: VOC only says `dog` and the like, and the `part2` files are just numbered (`do100.jpeg`). Each photo is therefore its own individual. The name is `<first animal's category><file stem>`, e.g. `catca103`, `dog2007000528`. |
| DogFLW | Breed, from the ImageNet / Stanford Dogs synset in the file name (`n02085620_…`). It is stored as `dogn02085620`, because no synset-to-name table is available offline. |
| CUB-200-2011 | Species, from the class folder (`001.Black_footed_Albatross` → `001blackfootedalbatross`). The number is kept so the pids follow CUB's official class order: class *k* → pid 5046 + *k*. |

## Splits

| Dataset | Split | Source |
|---|---|---|
| AnimalWeb | Random 80/20 within every species, seed 0, done **per photo** | No split files are released. This follows the paper's "known species" protocol (Khan et al., Sec. 5, arXiv 1909.04951): *"randomly takes 80% images for training and the rest 20% for testing … from each specie"*. |
| Animal-Pose | Train = PASCAL VOC images; test = `animalpose_image_part2/` (79:21) | There is no official split. This is the MMPose convention, which `verify_animal_parts.py` checks. MMPose also divides the VOC part into train and val; here both go to train. |
| DogFLW | The dataset's own `train/` and `test/` folders | Official |
| CUB-200-2011 | `train_test_split.txt` | Official |

## Part groups and shapes

These are 1-based keypoint ids, as defined in each `process_*` loader. Left and right are merged into one
part (for example, `Eyes` covers both eyes), but each side is its own shape. A horizontal flip needs no
channel swap.

| Part | AnimalWeb (9 pts) | Animal-Pose (20 pts) | DogFLW (46 pts) | CUB (15 pts) |
|---|---|---|---|---|
| Eyes | chains [1,2], [3,4] (eye corners) | points 1, 2 | polygons [17,19,21,23], [18,20,22,24] | points 7, 11 |
| Mouth | point 5 (**nose tip**) + polygon [6–9] (lips) | point 3 (**nose**) | polygons [25–28, 33–38] (**nose**), [39–46] (mouth) | point 2 (**beak**) |
| Ear | – | points 4, 5 (ear bases) | polygons [1,3,…,13], [2,4,…,14] (ear outlines) | – |
| Tail | – | point 20 (tail base) | – | point 14 |
| Legs | – | chains [6,10,14], [7,11,15], [8,12,16], [9,13,17] (elbow → knee → paw) | – | points 8, 12 |
| Wings | – | – | – | points 9, 13 |

Keypoints left out of every group: Animal-Pose 18–19 (throat, withers); DogFLW 15–16 (brows) and 29–32
(muzzle, cheeks); CUB 1, 3–6, 10, 15 (back, belly, breast, crown, forehead, nape, throat).

**`Mouth` is not the same region across datasets.** It includes the nose in AnimalWeb, Animal-Pose and
DogFLW, and it is the beak in CUB.

## Heatmaps

`ImageDataset_Parts` in `data/dataset_loader.py` builds one channel per part. Each channel is the maximum,
over the part's shapes, of `exp(-d² / 2σ²)`, where `d` is each pixel's distance to the shape (0 inside a
polygon). This is the same approach as `VIZ_BODY_PARTS/utils.py`.

- **σ is set per animal:** 5% of that animal's keypoint extent, with a minimum of 4 px. Small and large
  animals in one photo each get their own σ.
- **Per-part multiplier:** `PART_RADIUS` multiplies σ per part, for example `{"Wings": 2.5}`.
- **Augmentation:** keypoints go through the same resize, crop and flip as the image
  (`geometric_transform`).
- **Debug views:** `overlay_keypoint` and `overlay_heatmap`.

## Data fixes applied by `split.py`

1. **AnimalWeb: multi-animal photos merged.** AnimalWeb labels one face per `.pts` file. A photo with
   several animals is stored as several byte-identical `.jpg` copies, one per face. 2,539 photos are
   affected, covering 5,956 faces. The copies are grouped by MD5 hash and become one sample, with one
   `animal` index per face.
2. **AnimalWeb: split per photo.** Splitting the copies separately had put 970 photos in both train and
   test.
3. **AnimalWeb: mixed-species photos dropped.** 44 photos are labelled as different species in different
   copies, e.g. `agouti_65` / `gerbil_126`. 22,451 annotation files become 18,990 photos holding 22,356
   faces.
4. **Animal-Pose: duplicate photos dropped.** 13 photos in `animalpose_image_part2` were annotated twice
   or three times under different file names (27 files, e.g. `ca103` = `ca118`), i.e. labelled as
   different animals (an Animal-Pose pid is one photo). All 27 files are dropped. The animals of one
   image file are merged into one row (852 multi-animal rows in train).
5. **Animal-Pose: samples without part points dropped.** 3 images whose every keypoint is invisible
   (`verify.py`'s reader skips those too), plus 1 with only throat and withers visible. None of them has
   a point in any part.
6. **DogFLW: duplicate photos.** 6 photos appear twice. 3 are labelled with two different breeds and are
   dropped; one of them sat in both the official train and test folders, e.g. `n02106166_4107` (test) =
   `n02106030_10021` (train). The other 3 are same-breed copies within train and are merged into one
   sample with two `animal` indices.
7. **DogFLW: NaN landmarks dropped.** Two label files contain `NaN` coordinates (28 points). Those points
   are removed and the rest of each face is kept. `generate_heatmap` also filters non-finite points as a
   safeguard.
8. **Animal-Pose and CUB: hidden points dropped.** Points with visibility `v == 0` are removed.

## Verification

`verify_animal_parts.py` passes on all four datasets. Its raw-label check leaves out the 13 Animal-Pose
photos stored under several file names (fix 4, 27 files), as the split does, and checks the other 4,577.
`Datasets/verify.py` checks the split csvs themselves and passes on all four
(`python Datasets/verify.py --datasets AnimalWeb,Animal_Pose,DogFLW,CUB-200-2011 --verify-decode`). It
rebuilds the expected photos from the raw labels on its own (md5 grouping, dropped photos, copy order,
official splits, AnimalWeb's per-species 80:20), splits every row into its animals, and checks each
animal's points, visibility flags and bbox against that animal's own raw label.

`verify_animal_parts.py` runs the checks from `Datasets/verify.py` on every dataset and split.
`verify.py` itself is imported unchanged:
- `check_string_hygiene`, `check_basic_table`, `check_images_on_disk`
- `check_coordinates_and_bboxes`, `check_geometry`
- `check_disjoint_splits`, `check_per_species_ratio` (AnimalWeb's 80/20)
- `check_identity_consistency`
- `check_byte_leakage`, per dataset and once across all four

It also runs checks specific to Animal_Parts:
- **Shapes:** every shape is well formed, and each dataset has exactly its expected parts.
- **Splits:** they match their source (VOC / `part2`, the DogFLW folders, `train_test_split.txt`).
- **Raw labels:** every sample's points equal the raw labels. Raw files are read with `verify.py`'s own
  readers, merged copies are compared as the union of their points, and coordinates must agree to 0.01 px.
  Animal-Pose photos stored under several file names are expected to be absent (fix 4).
- **pids and cam_ids:** pid blocks are contiguous and agree with `pid2name`, every pid has a sample, and
  `cam_id`s are unique.

**Known warning:** with `--verify-decode`, 16 Animal-Pose points lie a little outside their image (for
example, eyes at x = −52). That is in the raw labels, and `verify.py` treats it as a warning too.

## Caveats

- **Animal-Pose pids are one photo each.** The ID loss treats each photo as its own class, and triplet
  positives are augmented copies of the same image. A test photo never has a matching gallery image, so
  leave Animal-Pose out of ReID mAP / rank-1, or report it separately. Its test photos are still useful
  for checking part maps.
- **Animal-Pose photos with several categories:** a few photos show animals of different categories, e.g.
  a dog with a sheep. The pid name uses the first animal's category, and the shapes keep all animals.
- **AnimalWeb label granularity varies.** Some "species" are coarse (`domesticdog`, `domesticcat`, `bear`,
  `monkey`), while others are fine-grained breeds (`chihuahua`, `goldenretriever`). That comes from the
  dataset itself.
- **Some AnimalWeb species have no test images.** 12 species have too few photos for their 20% to round
  above zero, so test has 338 of the 350 species.
- **Dog breeds are not merged across datasets.** DogFLW breeds (`dogn…` synsets) and AnimalWeb breed names
  (`chihuahua`) get separate pids.
- **No individual identities in AnimalWeb, DogFLW or CUB.** These datasets label species or breed only.
  Two other datasets in this repo have both identities and part labels and could be added as further pid
  blocks: Amur Tigers (`reid_keypoints_*.json`, 15 keypoints) and iPanda-50 (`iPanda50-eyes-labels/`, eye
  annotations).
