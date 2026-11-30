

# cd ~/Animal-ReID/
# wget 'https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_384-83fb41ba.pth'


srun --pty --gres=gpu:2 --cpus-per-gpu=8 -C gmem32 bash 

conda activate pathak
cd ~/Animal-ReID/TransReID/
ROOT=/home/c3-0/datasets/Animals_ReID/
VIT=/home/ppriyank/Animal-ReID/jx_vit_base_p16_384-83fb41ba.pth
DATASET="iPanda-50"
DATASET="Dog"
LOG=10000





conda activate pathak
cd ~/Animal-ReID/TransReID/

ROOT=/data/priyank/synthetic/Animals
VIT=/home/priyank/Animal-ReID/jx_vit_base_p16_384-83fb41ba.pth
DATASET="iPanda-50"
DATASET="Dog"


items=("iPanda-50" "Amur-Tigers" "GZCD" "SealID_full" "Shark-Whale" "Pigeons" "Dog")
# items=("Dog")
NAME_TAG='Tran-ViT'
CONFIG=configs/VehicleID/vit_base.yml
# BASE_LR in the config (0.04) is tuned for IMS_PER_BATCH=224; linear-scale to batch 8: 0.04*8/224
LR=0.0014
LOG=100

# ########## Train Vanilla Dinov3
for DATASET in "${items[@]}"; do
    echo "$DATASET"
    NAME="$DATASET"_$NAME_TAG

    # Train
    CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.launch --nproc_per_node=1 --master_port 12345 \
        train.py --config_file $CONFIG MODEL.DIST_TRAIN True \
        ANIMAL_MODE True DATASETS.NAMES $DATASET DATASETS.ROOT_DIR $ROOT MODEL.PRETRAIN_PATH $VIT \
        SOLVER.IMS_PER_BATCH 8 SOLVER.BASE_LR $LR SOLVER.EVAL_PERIOD 1 SOLVER.LOG_PERIOD $LOG \
        OUTPUT_DIR Logs/$NAME >> ucf_output/$NAME.txt    

    # EVAL
    WT=Logs/$NAME/transformer_best.pth
    ls $WT 
    python test.py --config_file $CONFIG MODEL.DIST_TRAIN False \
        MODEL.DEVICE_ID "('0')" ANIMAL_MODE True DATASETS.NAMES $DATASET \
        DATASETS.ROOT_DIR $ROOT MODEL.PRETRAIN_PATH $VIT \
        TEST.WEIGHT $WT TEST_MODE True >> ucf_output/$NAME-EVAL.txt            
done



# rsync -a ~/Animal-ReID/jx_vit_base_p16_384-83fb41ba.pth ucf0:~/Animal-ReID/
        
        