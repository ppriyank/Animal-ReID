"""Export the Animal_Parts samples, as the training code loads them from the split csvs
Datasets/Animal_Parts/<dataset>/{train,test}.csv (data/datasets/Animals_ReID.py -> Animal_Parts), to the JSON layout
verify_animal_parts.py checks: <out>/<dataset>/{train,test}.json + <out>/pids.json. The pid table is also
written to pids.json next to this script, as the reference copy.

    python Datasets/split.py --out Datasets/ --only Animal_Pose AnimalWeb CUB-200-2011 DogFLW
    python Datasets/Animal_Parts/build_annotations.py --out /tmp/animal_parts_json
    python Datasets/Animal_Parts/verify_animal_parts.py --ann-dir /tmp/animal_parts_json

See README.md in this folder for the format, splits and pid ranges.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ICCV-CSCI-Person-ReID"))

from data.datasets.Animals_ReID import Animal_Parts  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="/data/priyank/synthetic/Animals",
                   help="folder holding AnimalWeb/, Animal_Pose/, DogFLW/, CUB-200-2011/")
    p.add_argument("--out", required=True, help="output folder for the JSON export (pass it as --ann-dir)")
    a = p.parse_args()
    Animal_Parts.build_annotations(a.root, a.out, pids_path=os.path.join(HERE, "pids.json"))


if __name__ == "__main__":
    main()
