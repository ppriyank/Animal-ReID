#!/usr/bin/env bash
# Visualize random samples for every dataset. Extra args are forwarded, e.g. ./run_all.sh --n 8 --seed 3
cd "$(dirname "$0")"
for s in Animal-Pose.py Animal_Web.py CUB-200-2011.py DogFLW.py; do
    python3 "$s" "$@"
done

# cd ~/Animal-ReID/
# conda activate pathak
# bash Datasets/VIZ_BODY_PARTS/run_all.sh


# python3 Datasets/VIZ_BODY_PARTS/Animal_Web.py
# 22451 annotated images

# python3 Datasets/VIZ_BODY_PARTS/Animal-Pose.py 
# 4608 / 4608 annotated images found on disk

# python3 Datasets/VIZ_BODY_PARTS/CUB-200-2011.py
# 11788 images, 15 parts

# python3 Datasets/VIZ_BODY_PARTS/DogFLW.py
# 4335 annotated images