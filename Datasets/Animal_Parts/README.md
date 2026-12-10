# Animal_Parts

Body-part labels (Eyes, Mouth, Ear, Tail, Legs, Wings) for AnimalWeb, Animal-Pose, DogFLW and CUB-200-2011,
used by `Animal_Parts` / `ImageDataset_Parts` in `ICCV-CSCI-Person-ReID`. Method and numbers: [METHOD.md](METHOD.md).

## Scripts

- `../split.py` cleans the raw labels and writes `<dataset>/{train,test}.csv` (+ `species.csv` for AnimalWeb, Animal_Pose).
- `build_annotations.py` exports what `Animal_Parts` loads to JSON (+ rewrites `pids.json` here) for the verifier.
- `verify_animal_parts.py` checks that export against the raw labels and the split rules (uses `../verify.py`).
- `adaptive_sigma.py` is the per-shape heatmap sigma rule (library, not run on its own).
- `make_part_targets.py` writes `part_sigma.json`, the heatmap dump, and `sanity/` (`sanity.txt` + 4 PNGs).
- `VIZ_BODY_PARTS/<dataset>.py` defines each dataset's keypoint groups (`PART_GROUPS`, read by `split.py`)
  and draws keypoint / heatmap figures; `utils.py` holds the shape-to-Gaussian code the loader uses.
- `VIZ_BODY_PARTS/coarse_grid.py` draws one adaptive-sigma heatmap example per coarse animal group, one grid per dataset
  -> `sanity/coarse_<dataset>.png` (~25 s, run after `make_part_targets.py`).
- `VIZ_BODY_PARTS/sigma_compare.py` compares the normal (default) sigma rule with the adaptive one on given or random
  images: per image a `normal` row and an `adaptive` row, columns image with the dataset's annotated keypoints
  (points / chains / polygon outlines, coloured by part) | all parts on the 16 px grid (boxes: patches of mean >= 0.5)
  | one panel per part (sigma224 per shape, `*` = raised by the patch / grid floor). Heatmaps are the loader's own
  `generate_heatmap` + `transform_heatmap` at 224 x 224 (the training targets); adaptive sigmas come from
  `part_sigma.json`, or are computed (`adaptive_sigma.image_sigmas`) for images not in it / `--sigma-file ''`.
  `--image` must be an Animal_Parts image (annotations come from the dataset); it is matched from the dataset folder
  on (`AnimalWeb/...`), so a copy under another root works. `--image` is repeatable; without it `--n` random images
  (`--source <dataset>`, `--seed`); `--no-zoom` shows the whole image instead of a zoom on the parts;
  `--part-crop M [--part-crop-min F]` previews the loader's `DATA.PART_CROP` crop (sigmas recomputed on the crop)
  -> `sanity/sigma_compare.png` (`--out`, ~10 s).

## Run (from the repo root, data root `/data/priyank/synthetic/Animals`)

```bash
python Datasets/split.py --out Datasets/ --only Animal_Pose AnimalWeb CUB-200-2011 DogFLW     # ~16 s
python Datasets/Animal_Parts/build_annotations.py --out /tmp/animal_parts_json                # ~12 s
python Datasets/Animal_Parts/verify_animal_parts.py --ann-dir /tmp/animal_parts_json          # ~40 s (--verify-decode: ~3 min)
python Datasets/Animal_Parts/make_part_targets.py                                             # ~5 min, 32 workers
```

Normal vs adaptive sigma on one image (or `--n 3 --source CUB-200-2011` for random ones):

```bash
python Datasets/Animal_Parts/VIZ_BODY_PARTS/sigma_compare.py \
    --image /data/priyank/synthetic/Animals/AnimalWeb/animal_dataset_v1_clean_check/africanpenguin_160.jpg
```

Then train with `DATA.DATASET Animal_Parts DATA.PART_SIGMA_FILE /home/priyank/Animal-ReID/Datasets/Animal_Parts/part_sigma.json`
added to the `train.py` overrides (e.g. the `VAR` argument of `TRAIN` in `Script/train.sh`).
Without `DATA.PART_SIGMA_FILE` the loader uses the default sigma rule (METHOD.md, section 8).
Optional zoom on the animal: `DATA.PART_CROP M` crops each image to a square around all its annotated keypoints,
grown by M x the keypoint box on each side (`DATA.PART_CROP_MIN F`: side >= F x the shorter image side;
`DATA.PART_CROP_PROB p`: in train with probability p, always in eval). With `DATA.PART_SIGMA_FILE` the adaptive sigmas
of a cropped image are recomputed on the crop (same rule, ~5-25 ms per image); the default rule's `min_sigma` is in
original pixels, so on small crops its blobs get very large. See `CROP` in `Script/train.sh`.

## Outputs

| Output | Written by | Where |
|---|---|---|
| split csvs, `species.csv` | `split.py` | `Datasets/Animal_Parts/<dataset>/` (+ `Datasets/summary.csv`) |
| JSON export, `pids.json` | `build_annotations.py` | `--out` dir; `pids.json` also here |
| `part_sigma.json` (one sigma per shape, 224 px units) | `make_part_targets.py` | here (`--out-json`) |
| heatmaps: one `.npz` per image (`heatmap` 6x224x224 uint8, `drawn`, `size`) + `meta.json`, ~500 MB | `make_part_targets.py` | `/data/priyank/synthetic/Animals/Animal_Parts_heatmaps/<dataset>/...` (not yet read by training) |
| `sanity/sanity.txt`, `sanity/<dataset>.png` | `make_part_targets.py` | here |
| `sanity/sigma_compare.png` (normal vs adaptive sigma, with the annotated keypoints) | `VIZ_BODY_PARTS/sigma_compare.py` | here (`--out`) |

`make_part_targets.py --only sigmas|heatmaps|check|viz` runs one stage; `--limit N` is a quick test.
Re-run `make_part_targets.py` after any change to the csvs, `PART_GROUPS` or `adaptive_sigma.py`.
