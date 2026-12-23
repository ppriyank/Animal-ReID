#!/bin/bash
# Dataset-specific settings of the stage-2 ReID runs, sourced by Script/train.sh (after its cd into the repo).
# The train functions read these instead of each call listing its own parts and datasets.

# Parts (TRAIN.SELECT_PARTS) of each dataset: one python-literal list string (yacs literal_eval), names from DATA.PARTS
declare -A REID_PARTS=(
    # [iPanda-50]="['Eyes','Mouth','Ear','Tail','Legs']"
    [iPanda-50]="['Eyes','Mouth','Ear','Legs']"
    [Amur-Tigers]="['Eyes','Mouth','Ear','Tail','Legs']"
    [GZCD]="['Eyes','Mouth','Ear','Tail','Legs']"
    [ELPephants]="['Eyes','Mouth','Ear','Tail','Legs']"
    [SealID_full]="['Eyes','Mouth']"
    [Shark-Whale]="['Eyes','Mouth']"
    [Pigeons]="['Eyes','Mouth','Tail','Legs','Wings']"
)

# Datasets the part-based stage-2 runs train on (TRAIN_LORA, TRAIN_LORA_DISTILL, TRAIN_PARTS_ZOOM,
# TRAIN_LORA_PART_ERASE), in this order; each needs an entry in REID_PARTS
REID_DATASETS=("iPanda-50" "Amur-Tigers" "GZCD" "ELPephants")
REID_DATASETS=("iPanda-50" "Amur-Tigers" "GZCD" "ELPephants" "SealID_full" "Shark-Whale" "Pigeons")


# Datasets of the baseline ReID runs (TRAIN_BASELINE_REID; no parts)
BASELINE_DATASETS=("iPanda-50" "Amur-Tigers" "GZCD" "SealID_full" "Shark-Whale" "Pigeons" "ELPephants")

# Datasets REID_VIZ evaluates a stage-1 model on
VIZ_DATASETS=("iPanda-50" "Amur-Tigers" "GZCD" "SealID_full" "Shark-Whale" "Pigeons" "Dog" "ELPephants")

# FN ARGS...: FN ARGS... "<parts of D>" D for every D in REID_DATASETS (the per-dataset call of a TRAIN_* function)
RUN_PER_DATASET() {
    local fn=$1
    shift
    local D
    for D in "${REID_DATASETS[@]}"; do
        [[ -n ${REID_PARTS[$D]} ]] || { echo "RUN_PER_DATASET: no REID_PARTS entry for $D (Script/datasets.sh)"; return 1; }
        "$fn" "$@" "${REID_PARTS[$D]}" "$D"
    done
}
