




conda activate pathak
cd ~/Animal-ReID/RotTrans/

ROOT=/data/priyank/synthetic/Animals
DATASET='iPanda-50'
VIT=/home/priyank/Animal-ReID/jx_vit_base_p16_384-83fb41ba.pth



# train
CONFIG=configs/VRAI/vit_transreid_stride_384.yml
# BASE_LR in the config (0.008) is tuned for IMS_PER_BATCH=32; linear-scale to batch 8: 0.008*8/32
LR=0.002
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.launch --nproc_per_node=1 --master_port 12345 \
    train.py --config_file $CONFIG MODEL.DIST_TRAIN True \
    ANIMAL_MODE True DATASETS.NAMES $DATASET DATASETS.ROOT_DIR $ROOT MODEL.PRETRAIN_PATH $VIT \
    SOLVER.IMS_PER_BATCH 8 SOLVER.BASE_LR $LR SOLVER.EVAL_PERIOD 1 



