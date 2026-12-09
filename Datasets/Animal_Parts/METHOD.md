# Animal_Parts: method

Four keypoint datasets are merged into one body-part dataset with 6 shared parts, one identity label per image,
and one dense heatmap target per part. Input resolution throughout: 224 x 224, ViT patch 16 px (14 x 14 grid).

## 1. Sources and identities

| Dataset | Labels used | Identity (pid) | pid name |
|---|---|---|---|
| AnimalWeb | 9 face landmarks per face (`.pts`) | species (350) | from file name `<species>_<n>.jpg` |
| Animal-Pose | 20 body keypoints per animal (`keypoints.json`) | one photo = one identity (no individual or breed labels) | first animal's category + file stem |
| DogFLW | 46 face landmarks per dog | breed = ImageNet synset in the file name (120) | `dog<synset>` |
| CUB-200-2011 | 15 part locations per bird | species (200) | class folder, e.g. `001blackfootedalbatross` |

- Names are lowercased, non-alphanumerics removed. Each dataset gets one contiguous pid block, in the order
  AnimalWeb, Animal-Pose, DogFLW, CUB; within a block pids follow sorted names. The same name in two datasets
  gives two pids.
- Training labels: the pids present in train, relabelled 0 ... 4,272 (4,273 classes). Test-only pids get no classifier output.
- Animal-Pose test photos are singleton identities with no gallery match, so they can serve part localisation but not ReID retrieval.

## 2. Splits and counts

Splits are by image (one row per photo, all its animals together), never by identity.

| Dataset | Split rule | pids (range) | train imgs | test imgs | train ids | test ids |
|---|---|---|---|---|---|---|
| AnimalWeb | none released: 80/20 per species, by photo, seed 0 | 350 (0-349) | 15,185 | 3,805 | 350 | 338 |
| Animal-Pose | none released: VOC images -> train, `animalpose_image_part2` -> test (MMPose convention) | 4,576 (350-4925) | 3,603 | 973 | 3,603 | 973 |
| DogFLW | official `train/` / `test/` folders | 120 (4926-5045) | 3,847 | 479 | 120 | 120 |
| CUB-200-2011 | official `train_test_split.txt` | 200 (5046-5245) | 5,994 | 5,794 | 200 | 200 |
| **Total** | | **5,246 (0-5245)** | **28,629** | **11,051** | 4,273 | 1,631 |

- AnimalWeb: per species the train target is round(0.8 n) photos (photo species = its first face's); per-species
  train fraction ranges 0.667-1.0; 12 species are too small to get a test photo (338 test species).
- Annotated animals: AnimalWeb 17,874 / 4,482 faces (train / test), Animal-Pose 5,071 / 973 animals
  (851 multi-animal train photos, test all single), DogFLW 3,850 / 479 annotation sets, CUB one bird per image.
- No photo (by MD5 of the file) occurs in both splits.

## 3. Cleaning

Photos are grouped by the MD5 of the image file (AnimalWeb, Animal-Pose, DogFLW). A group whose records disagree on
the identity label is dropped whole; otherwise it becomes one photo with one animal index per record.

| Dataset | Step | Count |
|---|---|---|
| AnimalWeb | raw: one `.jpg` copy per annotated face | 22,451 files |
| | photos whose copies carry two species (e.g. `agouti_65` = `gerbil_126`): dropped | 44 photos (95 files) |
| | byte-identical same-species copies merged into multi-face photos | 3,366 copies -> 2,495 multi-face photos |
| | result | 18,990 photos, 22,356 faces |
| Animal-Pose | raw | 6,117 animal annotations |
| | `2011_002938.jpg` excluded (one dog's whole face annotated at a single point outside the image) | 1 photo (2 animals) |
| | visible keypoints > 2 px outside the image set to invisible | 16 points |
| | animals with no visible keypoint dropped | 44 |
| | images with no visible keypoint outside throat / withers dropped | 4 (3 none visible, 1 neck only) |
| | photos annotated under 2-3 file names (e.g. `ca103` = `ca118`), each a different pid: dropped | 13 photos (27 files) |
| | result | 4,576 photos, 6,044 animals |
| DogFLW | raw | 4,335 labelled images |
| | byte-identical photos labelled as two breeds: dropped (one pair spans the official train / test) | 3 photos (6 files) |
| | byte-identical same-breed copies (the same face annotated twice): merged, both annotations kept as two animals | 3 photos |
| | NaN landmarks set to not annotated (rest of the face kept) | 32 points in 2 files |
| | result | 4,326 photos |
| CUB-200-2011 | invisible points (v = 0) dropped | 29,399 of 94,304 used points |
| | one byte-identical pair (`Pigeon_Guillemot_0018` / `_0081`) kept as two samples, both in train | 1 pair |

Animal-Pose: 46,619 of 108,792 used keypoint slots are invisible (v = 0) and dropped.
The exported samples are checked against the raw labels (coordinates within 0.01 px), the split sources, pid
blocks and MD5 leakage across splits and datasets; all checks pass.

## 4. Unified part taxonomy

Six parts: Eyes, Mouth, Ear, Tail, Legs, Wings. Left / right are separate shapes of one part (a horizontal flip
needs no channel swap). Keypoint ids are 1-based, per dataset.

| Part | AnimalWeb (9) | Animal-Pose (20) | DogFLW (46) | CUB (15) |
|---|---|---|---|---|
| Eyes | chains [1,2], [3,4] (eye corners) | points 1, 2 | polygons [17,19,21,23], [18,20,22,24] | points 7, 11 |
| Mouth | point 5 (nose tip) + polygon [6-9] (lips) | point 3 (nose) | polygons [25-28, 33-38] (nose), [39-46] (mouth) | point 2 (beak) |
| Ear | - | points 4, 5 (ear bases) | polygons [1,3,...,13], [2,4,...,14] (outlines) | - |
| Tail | - | point 20 (tail base) | - | point 14 |
| Legs | - | chains [6,10,14], [7,11,15], [8,12,16], [9,13,17] (elbow-knee-paw) | - | points 8, 12 |
| Wings | - | - | - | points 9, 13 |
| unused | - | 18, 19 (throat, withers) | 15-16 (brows), 29-32 (muzzle) | 1, 3-6, 10, 15 (back, belly, breast, crown, forehead, nape, throat) |

- Mouth includes the nose in the three mammal datasets and is the beak in CUB.
- Shape kinds: `point` (1 pt), `chain` (polyline in the listed order, >= 2 pts), `polygon` (filled, vertices
  ordered by angle around their centroid, >= 3 pts).
- Only visible, finite points are kept. A shape left with too few points is downgraded (polygon with 2 -> chain,
  any shape with 1 -> point); a shape with none is dropped. E.g. Animal-Pose Legs: 11,957 chains, 3,264 single points.
- Multi-animal photos: every shape carries its animal index; a part's target is the maximum over all shapes of all
  animals; size statistics (sections 7-8) are per animal.

## 5. Labels per image

- `part_mask[p]` (part visible): part p has >= 1 drawn shape and its heatmap peak after augmentation is >= 0.5.
  Cropped-out or fully erased parts are therefore negative.
- `presence_mask[p]` (presence label known): p is annotated by the source dataset, or the image cannot show it
  (`ABSENT_PARTS`, by dataset and file name). The presence loss uses label `part_mask` on these parts only.

| Source | Eyes | Mouth | Ear | Tail | Legs | Wings |
|---|---|---|---|---|---|---|
| AnimalWeb | ann. | ann. | 0 for earless species, else unknown | unknown | unknown | 0, except 11 penguin species: unknown |
| Animal-Pose | ann. | ann. | ann. | ann. | ann. | 0, except 17 VOC photos that also show a bird: unknown |
| DogFLW | ann. | ann. | ann. | unknown | unknown | 0 |
| CUB | ann. | ann. | 0 | ann. | ann. | ann. |

- AnimalWeb earless species (file name contains): `seal_` (true seals; not sea lions), `walrus_`, `penguin_`,
  `caiman_`, `gharial_`, `dugong_`, `platypus_`, `echidna_` (2,051 images). Penguins: 775 train / 193 test images.
- "ann." with no visible shape gives presence label 0.

## 6. Heatmap target

- Per shape: G(x) = exp(-d(x)^2 / 2 sigma^2), d = Euclidean distance to the shape (point, polyline, or polygon with
  d = 0 inside). Per part channel: maximum over its shapes. Drawn at the original image resolution (window of
  4 sigma around the shape), stored as uint8.
- Augmentation: the image transform (Resize 224 x 224, random crop, horizontal flip, RandomErasing) is replayed on
  the heatmaps with the same random seed, without Normalize; RandomErasing fills the heatmap with 0, so an erased
  part loses its target.
- sigma comes from the adaptive rule (section 7, used) or the default rule (section 8, baseline).

## 7. Adaptive sigma (used)

One sigma per shape instance, computed once for all 39,680 images and stored in 224-px units (sigma224). The loader
draws sigma_orig = sigma224 / sqrt((224/W)(224/H)). Geometry is measured at 224 px:
pts224 = (pts + 0.5)(224/W, 224/H) - 0.5 (crop / flip ignored).

1. Part size A_part: polygon -> its area; chain of length L -> rho_p L^2; point -> pi (kappa_p d)^2, d = distance
   to the nearest other shape of the same animal (any part); an animal with a single shape -> pi (0.08 x its
   keypoint-extent diagonal)^2.
2. Target area T = clip((1 + beta) A_part, T_min, T_max).
3. Half-max radius r from the Steiner area of the shape grown by r: pi r^2 + P r + A_geom = T (A_geom, P = drawn
   area and perimeter; chain P = 2L; point 0). r = 0 if A_geom >= T (large polygons get only the 2 px sigma floor).
4. Pairwise cap: for every shape j of another part (any animal) at boundary distance d_ij,
   r_i <= lambda d_ij r_i / (r_i + r_j) (radii from step 3), but not below r_floor:
   r_i = min(r_i, max(min_j cap_ij, r_floor)).
5. sigma = max(r / sqrt(2 ln 2), sigma_sharp).
6. Grid floor: if the shape's own blob, drawn as the loader draws it and resized to 224, has no 16 x 16 patch with
   mean >= 0.53, sigma is raised to the smallest value that gives one (bisection, tolerance 0.05, at most 24).

| Constant | Value |
|---|---|
| beta | 0.3 |
| T_min, T_max | 1.5, 6 patches (384, 1,536 px^2 at 224) |
| lambda (pairwise cap) | 1.0 |
| r_floor | 16 sqrt(1.1 / pi) = 9.47 px (a disc of 1.1 patches) |
| sigma_sharp | 2.0 px |
| point fallback | 0.08 x animal extent |
| grid floor | patch mean >= 0.53, sigma <= 24, 2 x 2 samples per pixel |

| Part | Eyes | Mouth | Ear | Tail | Legs | Wings |
|---|---|---|---|---|---|---|
| rho (chains) | 0.4 | 0.3 | 0.4 | 0.15 | 0.12 | 0.3 |
| kappa (points) | 0.35 | 0.35 | 0.45 | 0.3 | 0.4 | 0.5 |

Resulting targets at 224 px (Resize only; all 39,680 images): every drawn part channel has >= 1 patch with mean
>= 0.5; channels are drawn exactly where the part has a shape, undrawn channels are zero, and the stored targets
equal the training loader's output bit for bit (50 random images per dataset).

| Dataset | Part | channels drawn | >= 1 patch mean >= 0.5 | median # such patches | median peak patch mean |
|---|---|---|---|---|---|
| AnimalWeb | Eyes | 18,990 | 100% | 2 | 0.735 |
| AnimalWeb | Mouth | 18,990 | 100% | 2 | 0.763 |
| Animal-Pose | Eyes | 4,392 | 100% | 2 | 0.697 |
| Animal-Pose | Mouth | 4,379 | 100% | 1 | 0.664 |
| Animal-Pose | Ear | 4,416 | 100% | 3 | 0.733 |
| Animal-Pose | Tail | 2,337 | 100% | 2 | 0.739 |
| Animal-Pose | Legs | 3,918 | 100% | 6 | 0.758 |
| CUB-200-2011 | Eyes | 11,453 | 100% | 1 | 0.617 |
| CUB-200-2011 | Mouth | 11,745 | 100% | 1 | 0.614 |
| CUB-200-2011 | Tail | 10,961 | 100% | 3 | 0.813 |
| CUB-200-2011 | Legs | 9,721 | 100% | 3 | 0.771 |
| CUB-200-2011 | Wings | 11,459 | 100% | 6 | 0.871 |
| DogFLW | Eyes | 4,325 | 100% | 3 | 0.762 |
| DogFLW | Mouth | 4,325 | 100% | 3 | 0.876 |
| DogFLW | Ear | 4,326 | 100% | 5 | 0.944 |

## 8. Default rule (baseline)

sigma = max(4 px, 0.05 x the animal's keypoint-extent diagonal) x `PART_RADIUS` (AnimalWeb Eyes / Mouth 4.5;
Animal-Pose and CUB Eyes 2.0, Mouth 1.5, Ear 2.0, Tail 1.5, Legs 1.5, Wings 2.5; DogFLW 0.6), with Animal-Pose leg
chains at 0.75 (`CHAIN_RADIUS`) instead; plus a patch floor: a part channel none of whose shapes gives a 16 px patch
of mean >= 0.52 at 224 gets one extra isotropic blob on the shape that needs the smallest floor sigma.
