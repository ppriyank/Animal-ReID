# Datasets: splits

Train / val / test splits for the animal re-identification (ReID) datasets and the body-part (keypoint) datasets.
Raw data lives in `/data/priyank/synthetic/Animals/<folder>`. The csvs here only list images and labels.

- `split.py` reads the raw annotations and writes every split csv and `summary.csv`.
- `verify.py` re-checks the csvs against the raw data and the split rules (see [Verification](#verification)).
- Body-part targets, heatmaps and sigma rules for the keypoint datasets: [Animal_Parts/README.md](Animal_Parts/README.md).

```bash
cd ~/Animal-ReID
python Datasets/split.py --out Datasets/                      # every dataset
python Datasets/split.py --out Datasets/ --only ELPephants    # one dataset; the other summary rows are recounted from disk
```

## Layout and csv format

```
Datasets/<dataset>/{train,val,test}.csv                ReID datasets
Datasets/Animal_Parts/<dataset>/{train,test}.csv       keypoint datasets (no val)
Datasets/.../species.csv                               only for datasets with several species
Datasets/summary.csv                                   ids and images per split, all datasets
```

| column | meaning |
|---|---|
| `image` | path relative to the dataset's raw folder |
| `id` | identity (ReID), or class / photo id for the keypoint datasets (see below) |
| `species` | species name |
| `bbox` | `x,y,w,h` in pixels (2 decimals), empty when the dataset has no boxes |
| extra | Petface_dog: `breed`, `gender`. Keypoint datasets: one column per body-part group, `x,y,v;x,y,v;...` (`v` = 0 means not annotated) |

`species.csv` gives, per species, ids and images in each split and `train_frac`, the share of the split unit
(ids for ReID, images for keypoint datasets) on the train side, val included.

## Split rules

### ReID datasets (Amur Tigers, GZCD, iPanda-50, Pigeons, Petface_dog, SealID_full, whaleshark.coco, ELPephants)

1. **Identity-disjoint.** No animal appears in two splits. The test identities are never seen in training. This is
   the open-set protocol that ReID evaluation needs: query and gallery come from animals the model never trained on.
2. **70 / 30 by identity, then 9:1 for val.** `round(0.7 n)` of the ids go to train+val and the rest to test (seed 0).
   Val is then 10% of the train+val ids. The ratio counts identities, not images, so image ratios vary
   (e.g. iPanda-50 test has 37% of the images, because its test pandas have more photos).
3. **Per species.** In a dataset with several species, each species is split 70/30 on its own.
4. **Linked ids stay together.** Ids that share a photo (GZCD: several zebras in one image) are put on one side.
5. **Byte-identical files stay together** (`DEDUP_DATASETS`: CUB-200-2011, Petface_dog, ELPephants). Files with the
   same md5 under different names or ids go to one side, so no photo is in two splits.
6. **Records without an identity are dropped.**

### Keypoint datasets (Animal_Pose, AnimalWeb, CUB-200-2011, DogFLW)

These train the body-part branch, not ReID. They are split **by image**, one row per photo (a photo with several
animals holds them all in one row, entries joined by `|`). The official train/test split is used where there is
one; otherwise 80:20 of the images within each species (seed 0). No val split. Details:
[Animal_Parts/README.md](Animal_Parts/README.md), [Animal_Parts/METHOD.md](Animal_Parts/METHOD.md).

## Official splits: used or not

The ReID datasets all ignore their official split and use the rule above. One protocol for every dataset (open-set,
70/30 + 9:1 by identity) keeps results comparable across datasets. Most official splits could not serve it anyway:

| dataset | official split | why it was not used |
|---|---|---|
| Amur Tigers | `reid_list_train.csv` / `reid_list_test.csv` | the test list has no identities (competition hold-out), so only the 1887 labelled train images are usable; they are re-split |
| GZCD | none | n/a |
| iPanda-50 | 5 folds `iPanda50-split/split{0..4}_{train,test}.txt` | closed-set: all 50 pandas are in both train and test of every fold |
| Pigeons | `annotations.csv` `split` column (from `training_testing_split/`) | closed-set: 41 pigeons are in both train and test; 846 crops are marked `unused` (test-half ids missing from train, removed by the authors) |
| Petface_dog | `train.csv` + `reidentification.csv`, `val.txt`, `test.txt` | `train.csv` / `reidentification.csv` are a closed-set ReID task on the same 46,755 dogs. `val.txt` / `test.txt` (7,175 / 17,683 dogs) are identity-disjoint from train, but split 65/10/25; re-split to 70/30 + 9:1 like the rest |
| SealID_full | `reid_split` = database / query | closed-set: all 57 seals are in both database and query |
| whaleshark.coco | `instances_{train,val,test}2020.json` | val and test are empty: all 7693 images are in train |
| ELPephants | `train.txt` / `val.txt` | closed-set: all 273 val elephants are also in train. The two files are pooled (their ids and file list are used) and re-split |

The keypoint datasets use their official split where there is one: CUB-200-2011 (`train_test_split.txt`) and DogFLW
(`train/`, `test/` folders). Animal_Pose has none; it follows the MMPose convention (VOC images to train,
`animalpose_image_part2` to test). AnimalWeb has none (seeded 80:20 per species).

## Assumptions per dataset

| dataset | raw folder | identity | assumptions / cleaning |
|---|---|---|---|
| Amur Tigers | `Amur Tigers` | tiger id in `reid_list_train.csv` | only the 1887 listed train images; the other train images and the whole test folder have no ids and are not used. No boxes |
| GZCD | `GZCD` | `individual_id` in `final_metadata.json` | annotations without `individual_id` are dropped; only Grevy's zebra annotations have one (5937 of 15341). Several zebras per image, so one row per box and every row has a bbox; ids sharing an image are kept on one side |
| iPanda-50 | `iPanda-50` | panda folder in `iPanda50-images/` | every image; eye labels not used |
| Pigeons | `Pigeons` | pigeon id in `annotations.csv` | one image per box crop (made by `Pigeons/prepare_pigeons.py`), so no bbox column value; all crops including the `unused` ones; ids are disjoint across the curb / ground / square videos |
| Petface_dog | `Petface` | dog folder | every dog image (the official lists pooled only to enumerate files); `breed`, `gender` from `raw/annotations/dog.csv`; the same photo re-posted under several dog ids is kept on one side |
| SealID_full | `SealID` | `class_id` | full images only (database + query); the 60x60 patches are not used |
| whaleshark.coco | `whaleshark.coco` | annotation `name` | one row per annotation, with its COCO bbox |
| ELPephants | `ELPephants` | id in `train.txt` / `val.txt` | African forest elephants (Dzanga Bai). Zero padding in ids is dropped: `00183` = `183` and `001566` = `1566` are the same elephants (same name in the file name, byte-identical photos), so 276 listed ids become 274. 20 pairs of byte-identical files (re-saved copies) are kept on one side. No boxes. Research-only license (`LICENSE.txt`) |
| Animal_Pose | `Animal_Pose` | the image (no individual ids) | see [Animal_Parts/README.md](Animal_Parts/README.md); animals with no visible keypoint and 13 photos stored under several names are dropped |
| AnimalWeb | `AnimalWeb` | the photo (first copy's file stem) | one row per photo (copies with the same bytes merged); 44 photos labelled as two species dropped |
| CUB-200-2011 | `CUB-200-2011` | bird class (200) | official split; closed-set by design (all classes in train and test) |
| DogFLW | `DogFLW` | dog breed (120) | official split; same-breed copies of a photo merged, 3 photos labelled as two breeds dropped |

## Split sizes

From `summary.csv`. Ids for the keypoint datasets are photos (Animal_Pose, AnimalWeb) or classes (CUB, DogFLW).

| dataset | train ids | val ids | test ids | train imgs | val imgs | test imgs | total imgs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Amur Tigers | 68 | 7 | 32 | 1,307 | 107 | 473 | 1,887 |
| GZCD | 400 | 41 | 189 | 4,288 | 335 | 1,314 | 5,937 |
| iPanda-50 | 32 | 3 | 15 | 3,957 | 360 | 2,557 | 6,874 |
| Pigeons | 37 | 4 | 17 | 7,872 | 1,128 | 3,671 | 12,671 |
| Petface_dog | 45,116 | 5,013 | 21,484 | 173,207 | 19,329 | 82,532 | 275,068 |
| SealID_full | 36 | 4 | 17 | 1,236 | 254 | 590 | 2,080 |
| whaleshark.coco | 342 | 38 | 163 | 5,209 | 564 | 1,920 | 7,693 |
| ELPephants | 173 | 19 | 82 | 1,297 | 153 | 628 | 2,078 |
| Animal_Pose | 3,603 | | 973 | 3,603 | | 973 | 4,576 |
| AnimalWeb | 15,185 | | 3,805 | 15,185 | | 3,805 | 18,990 |
| CUB-200-2011 | 200 | | 200 | 5,994 | | 5,794 | 11,788 |
| DogFLW | 120 | | 120 | 3,847 | | 479 | 4,326 |

"imgs" counts csv rows. They equal unique images everywhere except GZCD (rows are boxes): 2,661 / 237 / 1,095
unique train / val / test images, 3,993 in all.

## Detailed stats

Images per identity in each split (min / median / mean / max), and ids with a single image. A val or test id with
one image cannot be both query and gallery; `verify.py` warns about them.

### ReID datasets

| dataset | split | ids | rows | imgs/id min | median | mean | max | 1-image ids | bbox |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Amur Tigers | train | 68 | 1,307 | 10 | 12 | 19.2 | 98 | 0 | no |
| | val | 7 | 107 | 12 | 14 | 15.3 | 20 | 0 | |
| | test | 32 | 473 | 10 | 13 | 14.8 | 38 | 0 | |
| GZCD | train | 400 | 4,288 | 1 | 9 | 10.7 | 53 | 69 | every row |
| | val | 41 | 335 | 1 | 9 | 8.2 | 21 | 6 | |
| | test | 189 | 1,314 | 1 | 4 | 7.0 | 44 | 35 | |
| iPanda-50 | train | 32 | 3,957 | 50 | 97 | 123.7 | 261 | 0 | no |
| | val | 3 | 360 | 87 | 91 | 120.0 | 182 | 0 | |
| | test | 15 | 2,557 | 49 | 186 | 170.5 | 292 | 0 | |
| Pigeons | train | 37 | 7,872 | 15 | 225 | 212.8 | 441 | 0 | no (crops) |
| | val | 4 | 1,128 | 212 | 236.5 | 282.0 | 443 | 0 | |
| | test | 17 | 3,671 | 12 | 233 | 215.9 | 444 | 0 | |
| Petface_dog | train | 45,116 | 173,207 | 2 | 4 | 3.8 | 11 | 0 | no |
| | val | 5,013 | 19,329 | 2 | 4 | 3.9 | 8 | 0 | |
| | test | 21,484 | 82,532 | 2 | 4 | 3.8 | 11 | 0 | |
| SealID_full | train | 36 | 1,236 | 11 | 29 | 34.3 | 87 | 0 | no |
| | val | 4 | 254 | 26 | 47.5 | 63.5 | 133 | 0 | |
| | test | 17 | 590 | 14 | 26 | 34.7 | 68 | 0 | |
| whaleshark.coco | train | 342 | 5,209 | 1 | 8 | 15.2 | 154 | 25 | every row |
| | val | 38 | 564 | 1 | 9 | 14.8 | 136 | 1 | |
| | test | 163 | 1,920 | 1 | 7 | 11.8 | 93 | 5 | |
| ELPephants | train | 173 | 1,297 | 1 | 6 | 7.5 | 22 | 1 | no |
| | val | 19 | 153 | 1 | 8 | 8.1 | 20 | 1 | |
| | test | 82 | 628 | 2 | 7 | 7.7 | 22 | 0 | |

Species: one per dataset (`amur_tiger`, `grevy's zebra`, `giant_panda`, `pigeon`, `dog`, `ringed_seal`,
`whale_shark`, `african_forest_elephant`). Petface_dog covers 205 breeds in train, 124 in val, 172 in test.

### Keypoint datasets

| dataset | split | rows (photos) | ids | photos with several animals | species |
|---|---|---:|---:|---:|---|
| Animal_Pose | train | 3,603 | 3,603 | 851 | 5 (cat, cow, dog, horse, sheep) |
| | test | 973 | 973 | 0 | |
| AnimalWeb | train | 15,185 | 15,185 | 1,995 | 350 |
| | test | 3,805 | 3,805 | 500 | |
| CUB-200-2011 | train | 5,994 | 200 classes (29-30 imgs each) | 0 | bird |
| | test | 5,794 | 200 classes (11-30 imgs each) | 0 | |
| DogFLW | train | 3,847 | 120 breeds (13-60 imgs each) | 3 | dog |
| | test | 479 | 120 breeds (3-4 imgs each) | 0 | |

Animal_Pose per species (train / test photos): cat 1,099 / 177, cow 327 / 198, dog 1,307 / 200,
horse 519 / 200, sheep 351 / 198 (`Animal_Parts/Animal_Pose/species.csv`). AnimalWeb per species:
`Animal_Parts/AnimalWeb/species.csv`.

## Verification

`verify.py` checks, for every dataset: required columns and clean values; every image exists (and decodes, with
`--verify-decode`); boxes and keypoints lie inside the image; splits share no image and (ReID) no identity; the
70/30 and 9:1 id ratios; `species.csv` matches the splits; one species (and breed / gender) per id; the csvs cover
exactly the expected raw images and the expected number of rows and ids; no byte-identical file in two splits.

```bash
cd ~/Animal-ReID
python Datasets/verify.py --datasets "iPanda-50" --verify-decode --strict-geometry
python Datasets/verify.py --datasets "Petface_dog" --skip-hash    # md5 of 275k files is slow
```

Run from the repo root (`verify.py` reads `Datasets/...` relative to it). It writes one sample PNG per split into the
current folder unless `--no-save-samples` is given.
