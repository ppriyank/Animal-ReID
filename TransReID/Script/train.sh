#!/bin/bash

#SBATCH --job-name=T_10
#SBATCH --output=ucf_output/slurm-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu

#SBATCH -C gmem32
#SBATCH --gres=gpu:2
#SBATCH --mem-per-cpu=6G
#SBATCH -c8
#SBATCH --exclude=c4-3

####SBATCH -C gmemT48 --gres=gpu:turing:2
####SBATCH -p gpu --qos=day
###SBATCH -p gpu --qos=short
##################SBATCH -p gpu -c12 --qos=preempt 
################SBATCH -p gpu -c8 --qos=preempt --exclude=c1-2
################SBATCH --partition preempt
###############

# srun --pty --gres=gpu:2 --cpus-per-gpu=8 -C gmem32 bash 
# srun --pty --gres=gpu:2 --cpus-per-gpu=8 -C gmem48 bash 
# srun --pty --gres=gpu:2 --cpus-per-gpu=8 -C gmem48 --qos=preempt bash 
# srun --pty --gres=gpu:2 --qos=preempt --exclude=c3-4,c3-6,c2-0 -w c3-2 bash 
# srun --pty --gres=gpu:2 --mem-per-cpu=8G -c10 --qos=preempt --nodelist=c3-2 bash 
# srun --pty bash 

nvidia-smi
nvidia-smi -q | grep -i serial

source ~/.bashrc
CONDA_BASE=$(conda info --base) ; 
source $CONDA_BASE/etc/profile.d/conda.sh

echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,}
echo $SLURM_JOB_ID $SLURM_JOB_NODELIST
echo $CONDA_DEFAULT_ENV

cd ~/Animal-ReID/TransReID/
mkdir ucf_output
scontrol write batch_script $SLURM_JOB_ID
mv slurm-$SLURM_JOB_ID.sh ucf_output/
rsync -a ucf_output/slurm-$SLURM_JOB_ID.sh ucf2:~/Animal-ReID/TransReID/ucf_output/
echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,}

module load cuda/12.6 
# conda activate bert
conda activate pathak 
conda activate pathak2


GPUS=0,1

NUM_GPU=2
RUN_NO=1

ENV='nccl'
if [[ "$SLURM_JOB_NODELIST" == "c1-2" ]]; then
        echo " **** USING GLOOO ***** "
        ENV='gloo'
    fi


PORT=$((RANDOM % 55 + 12345))
while ss -tuln | grep -q ":$PORT"; do
  PORT=$((RANDOM % 55 + 12345))
done
echo "Free port found: $PORT"


export LANG=C.UTF-8
export LC_ALL=C.UTF-8
export PYTHONUTF8=1


#################### Animals ####################

ROOT=/home/c3-0/datasets/Animals_ReID/



########### deit 
BACKBONE=deit   # deit 
# DeiT-B distilled. NOTE: filename must contain 'distilled' -> load_param drops the dist token from pos_embed
VIT=/home/ppriyank/Animal-ReID/deit_base_distilled_patch16_224-df68dfff.pth
VIT_URL=https://dl.fbaipublicfiles.com/deit/deit_base_distilled_patch16_224-df68dfff.pth
CONFIG=configs/VehicleID/deit_transreid.yml
NAME_TAG='Tran-DeiT'
# wget -q -O $VIT $VIT_URL || { echo "Failed to download $VIT_URL"; rm -f $VIT; exit 1; }


# ########### vit 
# BACKBONE=vit
# VIT=/home/ppriyank/Animal-ReID/jx_vit_base_p16_384-83fb41ba.pth
# VIT_URL=https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_384-83fb41ba.pth
# CONFIG=configs/VehicleID/vit_transreid.yml
# NAME_TAG='Tran-ViT'
# # wget -q -O $VIT $VIT_URL || { echo "Failed to download $VIT_URL"; rm -f $VIT; exit 1; }



# 8 imgs/GPU (NUM_INSTANCE=4 -> 2 ids/GPU; triplet loss needs >=2 ids per GPU batch)
BATCH=$((8 * NUM_GPU))
# config BASE_LR / SOLVER.IMS_PER_BATCH are read from $CONFIG; linear-scale LR to BATCH
CFG_LR=$(awk '/^SOLVER:/{s=1} s && /BASE_LR:/{print $2; exit}' $CONFIG)
CFG_BS=$(awk '/^SOLVER:/{s=1} s && /IMS_PER_BATCH:/{print $2; exit}' $CONFIG)
LR=$(awk "BEGIN{print $CFG_LR * $BATCH / $CFG_BS}")
echo "CONFIG=$CONFIG (LR $CFG_LR @ $CFG_BS) -> BATCH=$BATCH LR=$LR"

items=("Dog")
LOG=10000


# items=("iPanda-50" "Amur-Tigers" "GZCD" "SealID_full" "Shark-Whale" "Pigeons" "ELPephants")
# items=("SealID_full")
# LOG=50

# ########## Train 
for DATASET in "${items[@]}"; do
    echo "$DATASET"
    NAME="$DATASET"_$NAME_TAG

    # Train
    CUDA_VISIBLE_DEVICES=$GPUS python -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
        train.py --config_file $CONFIG MODEL.DIST_TRAIN True \
        ANIMAL_MODE True DATASETS.NAMES $DATASET DATASETS.ROOT_DIR $ROOT MODEL.PRETRAIN_PATH $VIT \
        SOLVER.IMS_PER_BATCH $BATCH SOLVER.BASE_LR $LR SOLVER.EVAL_PERIOD 1 SOLVER.LOG_PERIOD $LOG \
        OUTPUT_DIR Logs/$NAME >> ucf_output/$NAME.txt    

    # EVAL
    WT=Logs/$NAME/transformer_best.pth
    ls $WT 
    python test.py --config_file $CONFIG MODEL.DIST_TRAIN False \
        MODEL.DEVICE_ID "('0')" ANIMAL_MODE True DATASETS.NAMES $DATASET \
        DATASETS.ROOT_DIR $ROOT MODEL.PRETRAIN_PATH $VIT \
        TEST.WEIGHT $WT TEST_MODE True >> ucf_output/$NAME-EVAL.txt            
done



# srun --pty bash 
rsync -a ~/Animal-ReID/TransReID/ucf_output/* ucf2:~/Animal-ReID/TransReID/ucf_output/




# cd ~/Animal-ReID/TransReID/
# sbatch Script/train.sh

