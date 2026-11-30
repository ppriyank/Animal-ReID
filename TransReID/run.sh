




conda activate pathak
cd ~/Animal-ReID/TransReID/

ROOT=/data/priyank/synthetic/Animals
DATASET='iPanda-50'
DATASET='GZCD'
VIT=/home/priyank/Animal-ReID/jx_vit_base_p16_384-83fb41ba.pth



# train
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch --nproc_per_node=1 --master_port 12345 \
    train.py --config_file configs/VehicleID/vit_base.yml MODEL.DIST_TRAIN True \
    ANIMAL_MODE True DATASETS.NAMES $DATASET DATASETS.ROOT_DIR $ROOT MODEL.PRETRAIN_PATH $VIT \
    SOLVER.IMS_PER_BATCH 8 SOLVER.EVAL_PERIOD 1 


# test
python test.py --config_file configs/VehicleID/vit_base.yml MODEL.DIST_TRAIN False MODEL.DEVICE_ID "('0')"










items=("iPanda-50" "Amur-Tigers" "GZCD" "SealID_full" "Shark-Whale" "Pigeons" "Dog")
items=("GZCD" "SealID_full" "Shark-Whale" "Pigeons" "Dog")
NAME_TAG='Tran-ViT'

# ########## Train Vanilla Dinov3
for DATASET in "${items[@]}"; do
    echo "$DATASET"
    NAME="$DATASET"_$NAME_TAG

    # train
    CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch --nproc_per_node=1 --master_port 12345 \
        train.py --config_file configs/VehicleID/vit_base.yml MODEL.DIST_TRAIN True \
        ANIMAL_MODE True DATASETS.NAMES $DATASET DATASETS.ROOT_DIR $ROOT MODEL.PRETRAIN_PATH $VIT \
        SOLVER.IMS_PER_BATCH 8 SOLVER.EVAL_PERIOD 1 OUTPUT_DIR $NAME >> ucf_output/$NAME.txt    
done
