# cd ~/Animal_ReID/AdaFreq
# python -m pip install -r requirements.txt
# python -m pip install bytecode


# https://arxiv.org/pdf/2410.06977

conda activate pathak
cd ~/Animal-ReID/AdaFreq/

ROOT=/data/priyank/synthetic/Animals
DATASET='iPanda-50'
VIT=/home/priyank/Animal-ReID/jx_vit_base_p16_384-83fb41ba.pth
NAME=AdaFreq_$DATASET
CONFIG=configs/ATRW/vit_transreid_stride.yml
# paper: BASE_LR 0.001 @ batch 32 (8 ids x 4 imgs)
LR=0.001
mkdir -p log/$NAME

# train  (MODEL.JPM True selects the AdaFreq model)
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.launch --nproc_per_node=1 --master_port 51119 \
   --use_env train.py --config_file $CONFIG \
   MODEL.DIST_TRAIN True DATASETS.NAMES $DATASET DATASETS.ROOT_DIR $ROOT ANIMAL_MODE True \
   MODEL.JPM True MODEL.PRETRAIN_PATH $VIT SOLVER.IMS_PER_BATCH 32 SOLVER.BASE_LR $LR SOLVER.EVAL_PERIOD 1 \
   OUTPUT_DIR log/$NAME > log/$NAME/train.txt 2>&1

# test
python test.py --config_file $CONFIG MODEL.DIST_TRAIN False MODEL.DEVICE_ID "('0')" \
   ANIMAL_MODE True MODEL.JPM True DATASETS.NAMES $DATASET DATASETS.ROOT_DIR $ROOT MODEL.PRETRAIN_PATH $VIT \
   TEST.WEIGHT log/$NAME/transformer_best.pth TEST_MODE True OUTPUT_DIR log/$NAME > log/$NAME/test.txt 2>&1
