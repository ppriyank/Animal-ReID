#!/bin/bash

#SBATCH --job-name=M_49
#SBATCH --output=ucf_output/slurm-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu
#SBATCH -C gmem48 --gres=gpu:2 --mem-per-cpu=6G 
#SBATCH --cpus-per-gpu=8
###SBATCH -p gpu --qos=day

#####SBATCH -c8
####SBATCH -C gmemT48 --gres=gpu:turing:2
###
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

cd ~/Animal-ReID/ICCV-CSCI-Person-ReID/
mkdir -p ucf_output
scontrol write batch_script $SLURM_JOB_ID
mv slurm-$SLURM_JOB_ID.sh ucf_output/
rsync -a ucf_output/slurm-$SLURM_JOB_ID.sh ucf2:~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/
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
CONFIG=configs/ltcc_eva02_l_cloth.yml

DATASET="iPanda-50"
DATASET=Amur-Tigers
DATASET=GZCD
DATASET=SealID_full
DATASET=Shark-Whale
SEED=1244
# items=("iPanda-50" "Amur-Tigers" "GZCD" "SealID_full" "Shark-Whale" "Pigeons")
items=("iPanda-50" "Amur-Tigers" "SealID_full")
# items=("iPanda-50" "Amur-Tigers" "GZCD")
# items=("Pigeons" "Dog")

MODEL=dinov3_l_cloth
NAME_TAG=Dv3_Image

# MODEL=dinov3_h_cloth
# NAME_TAG=DH-v3_Image

# MODEL=dinov3_b_cloth
# NAME_TAG=Dv3-B-Image

# MODEL=dinov3_s_cloth
# NAME_TAG=Dv3-S-Image

# MODEL=dinov2_l_cloth
# NAME_TAG=Dv2_Image

# MODEL=dinov2_b_cloth
# NAME_TAG=Dv2-B-Image

# MODEL=dinov2_s_cloth
# NAME_TAG=Dv2-S-Image







########## Dino + Animal Parts (Pre-training)
DATASET=Animal_Parts
MODEL=dinov3_l_parts
TRAIN_step_FN=train_w_parts

BATCH=32                # images per GPU (global batch = BATCH * NUM_GPU)
NUM_INSTANCES=4         # images per identity in a batch -> BATCH/NUM_INSTANCES ids per GPU
WARMUP=5
# linear LR scaling: REF_LR was tuned for REF_BATCH global images (8 per GPU x 2 GPUs)
# REF_LR=2e-5
# REF_BATCH=16
# LR=$(awk -v lr=$REF_LR -v b=$BATCH -v g=$NUM_GPU -v r=$REF_BATCH 'BEGIN{printf "%.3e", lr*b*g/r}')
# (( BATCH % NUM_INSTANCES == 0 )) || { echo "BATCH ($BATCH) must be divisible by NUM_INSTANCES ($NUM_INSTANCES)"; exit 1; }
# echo "Global batch $((BATCH*NUM_GPU)) ($BATCH x $NUM_GPU GPUs) -> BASE_LR $LR, warmup $WARMUP epochs"
# SOLVER_ARGS="DATA.BATCH_SIZE $BATCH DATA.NUM_INSTANCES $NUM_INSTANCES SOLVER.BASE_LR $LR SOLVER.WARMUP_EPOCHS $WARMUP"
SOLVER_ARGS="DATA.BATCH_SIZE $BATCH DATA.NUM_INSTANCES $NUM_INSTANCES SOLVER.WARMUP_EPOCHS $WARMUP TRAIN.PART_DRAIN_WT 0.01"




###################### EVAL 
EVAL() {
    local NAME=$1
    local VAR=$2

    ### Eval 
    WT=Dump/$NAME-$SEED/"$MODEL"_best.pth   # training saves to Dump/<OUTPUT_DIR>     
    CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
        train.py --eval --resume --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
        AUG.RE_PROB 0.35 TRAIN_step_FN $TRAIN_step_FN \
        MODEL.NAME $MODEL $VAR \
        TEST.WEIGHT $WT OUTPUT_DIR $NAME-$SEED/eval SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME-$SEED.txt   
}

TRAIN() {
    local VAR=$1
    local NAME=$2

    ### Train (saves to Dump/$NAME-$SEED/"$MODEL"_best.pth)
    CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
        train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
        AUG.RE_PROB 0.35 TRAIN_step_FN $TRAIN_step_FN \
        MODEL.NAME $MODEL $SOLVER_ARGS $VAR \
        OUTPUT_DIR $NAME-$SEED SOLVER.SEED $SEED >> ucf_output/$NAME-$SEED.txt
    echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME-$SEED.txt
}

# ######### no KL loss    
# NAME=Dv3-Parts-NoKL
# TRAIN "TRAIN.PART_KL_WT 0.0 " $NAME
# EVAL $NAME 

# ######### no Focal Loss 
# NAME=Dv3-Parts-NoFocal
# TRAIN "TRAIN.PART_FOCAL_WT 0.0 " $NAME
# EVAL $NAME 
                
# ######### JS Div loss
# NAME=Dv3-Parts-JS
# TRAIN "TRAIN.JS_DIV True " $NAME
# EVAL $NAME 




# ######### vanilla
# NAME=Dv3-Parts 
# TRAIN "" $NAME
# EVAL $NAME

# ######### no diverse loss    
# NAME=Dv3-Parts-NoDiv
# TRAIN "TRAIN.PART_DIV_WT 0.0" $NAME
# EVAL $NAME

# ######### last 3 layers of mean attention 
# NAME=Dv3-Parts-3
# TRAIN "MODEL.TOP_K 3 " $NAME
# EVAL $NAME "MODEL.TOP_K 3 "
        
# ######### last 6 layers of mean attention 
# NAME=Dv3-Parts-6
# TRAIN "MODEL.TOP_K 6 " $NAME
# EVAL $NAME "MODEL.TOP_K 6 "

# ######### No Smoothing
# NAME=Dv3-Parts-NoSmo 
# TRAIN "TRAIN.PART_KL_SMOOTH 0.0 " $NAME
# EVAL $NAME 

# ######### No CE 
# NAME=Dv3-Parts-NoCE 
# TRAIN "MODEL.ID_LOSS_WEIGHT 0.0 " $NAME
# EVAL $NAME 

# ######### No CE - No smooth 
# NAME=Dv3-Parts-No-CE_Smo
# TRAIN "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 " $NAME
# EVAL $NAME 

# ######### No CE - No smooth - very small Diversity loss
# NAME=Dv3-Parts-No-CE_Smo_Div
# TRAIN "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 TRAIN.PART_DIV_WT 0.1 " $NAME
# EVAL $NAME 





# Diverse_Loss(atten)
# Whether feat + feat_parts.mean(1) helps ReID












# MODEL=dinov3_l_cloth
# NAME="$DATASET"_Dv3-LoRA_Image
# CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
#     train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
#     MODEL.NAME $MODEL MODEL.LORA True \
#     OUTPUT_DIR $NAME SOLVER.SEED $SEED >> ucf_output/$NAME-$SEED.txt    

# echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME-$SEED.txt    
# ########## EVAL (checkpoint is saved as <MODEL.NAME>_best.pth; MODEL.NAME must match to rebuild the same backbone)
# WT=Dump/$NAME/"$MODEL"_best.pth
# CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
#     train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
#     MODEL.NAME $MODEL MODEL.LORA True DATA.TEST_BATCH 10 \
#     TEST.WEIGHT $WT SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME-$SEED.txt   


# srun --pty bash 
rsync -a ucf_output/* ucf2:~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/




# cd ~/Animal-ReID/ICCV-CSCI-Person-ReID/
# sbatch Script/train.sh


# rsync -r /data/priyank/synthetic/Animals/Pigeons ucf0:/home/c3-0/datasets/Animals_ReID/
# rsync -r ~/Animal-ReID/Datasets/Pigeons ucf0:~/Animal-ReID/Datasets/
# https://github.com/LucyKuncheva/Animal-Identification-from-Video