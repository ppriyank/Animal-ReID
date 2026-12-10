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

## Run (from the repo root, data root `/data/priyank/synthetic/Animals`)

```bash
python Datasets/split.py --out Datasets/ --only Animal_Pose AnimalWeb CUB-200-2011 DogFLW     # ~16 s
python Datasets/Animal_Parts/build_annotations.py --out /tmp/animal_parts_json                # ~12 s
python Datasets/Animal_Parts/verify_animal_parts.py --ann-dir /tmp/animal_parts_json          # ~40 s (--verify-decode: ~3 min)
python Datasets/Animal_Parts/make_part_targets.py                                             # ~5 min, 32 workers
```

Then train with `DATA.DATASET Animal_Parts DATA.PART_SIGMA_FILE /home/priyank/Animal-ReID/Datasets/Animal_Parts/part_sigma.json`
added to the `train.py` overrides (e.g. the `VAR` argument of `TRAIN` in `Script/train.sh`).
Without `DATA.PART_SIGMA_FILE` the loader uses the default sigma rule (METHOD.md, section 8).

## Outputs

| Output | Written by | Where |
|---|---|---|
| split csvs, `species.csv` | `split.py` | `Datasets/Animal_Parts/<dataset>/` (+ `Datasets/summary.csv`) |
| JSON export, `pids.json` | `build_annotations.py` | `--out` dir; `pids.json` also here |
| `part_sigma.json` (one sigma per shape, 224 px units) | `make_part_targets.py` | here (`--out-json`) |
| heatmaps: one `.npz` per image (`heatmap` 6x224x224 uint8, `drawn`, `size`) + `meta.json`, ~500 MB | `make_part_targets.py` | `/data/priyank/synthetic/Animals/Animal_Parts_heatmaps/<dataset>/...` (not yet read by training) |
| `sanity/sanity.txt`, `sanity/<dataset>.png` | `make_part_targets.py` | here |

`make_part_targets.py --only sigmas|heatmaps|check|viz` runs one stage; `--limit N` is a quick test.
Re-run `make_part_targets.py` after any change to the csvs, `PART_GROUPS` or `adaptive_sigma.py`.
