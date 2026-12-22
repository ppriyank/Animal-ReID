#!/bin/bash

#SBATCH --job-name=M_203
#SBATCH --output=ucf_output/slurm-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu
#SBATCH -C gmem24 --gres=gpu:2 --mem-per-cpu=6G 
#SBATCH --cpus-per-gpu=8
#####SBATCH -p gpu --qos=day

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

BATCH=48                # images per GPU (global batch = BATCH * NUM_GPU)
NUM_INSTANCES=4         # images per identity in a batch -> BATCH/NUM_INSTANCES ids per GPU
WARMUP=5
LOG=200
# 4e-5 = LR of the 1-GPU run Dv3-Parts-2-1244. SGD + DDP (grads averaged) -> scaled linearly with NUM_GPU in TRAIN()
BASE_LR=4e-5
(( BATCH % NUM_INSTANCES == 0 )) || { echo "BATCH ($BATCH) must be divisible by NUM_INSTANCES ($NUM_INSTANCES)"; exit 1; }
SOLVER_ARGS="DATA.BATCH_SIZE $BATCH DATA.NUM_INSTANCES $NUM_INSTANCES SOLVER.WARMUP_EPOCHS $WARMUP TRAIN.PART_DRAIN_WT 0.01 SOLVER.LOG_PERIOD $LOG"

SIGMA=~/Animal-ReID/Datasets/Animal_Parts/part_sigma.json
CROP="DATA.PART_CROP 0.5 DATA.PART_CROP_MIN 0.0 DATA.PART_CROP_PROB 0.8"
# LoRA fine-tuning solver / adapter args: global (not local) so call sites can pass "$LORA_ARGS" in VAR
LORA_ARGS="SOLVER.OPTIMIZER_NAME AdamW SOLVER.BASE_LR 1e-4 SOLVER.WARMUP_LR 1e-6 SOLVER.WARMUP_EPOCHS 2 \
    SOLVER.WEIGHT_DECAY 0.01 SOLVER.WEIGHT_DECAY_BIAS 0.0 SOLVER.BIAS_LR_FACTOR 1 \
    MODEL.LORA_RANK 8 MODEL.LORA_ALPHA 16"

PEFT="MODEL.PARTS_PEFT True $LORA_ARGS SOLVER.WARMUP_EPOCHS $WARMUP"

# Stage-2 ReID fine-tuning batch (per GPU; global = x NUM_GPU), used by TRAIN_PARTS_LORA and TRAIN_BASELINE_REID.
# Config default is 8 / K=2 (4 ids per GPU). REID_TAG goes into the run name so these runs don't overwrite the
# Dump/ dirs of the batch-8 runs. Set REID_BATCH_ARGS="" and REID_TAG="" for the old setting.
REID_BATCH=48
REID_K=4
(( REID_BATCH % REID_K == 0 )) || { echo "REID_BATCH ($REID_BATCH) must be divisible by REID_K ($REID_K)"; exit 1; }
REID_BATCH_ARGS="DATA.BATCH_SIZE $REID_BATCH DATA.NUM_INSTANCES $REID_K"
REID_TAG=-B$REID_BATCH

MERGE_R1="MODEL.LORA_MERGE_INIT True MODEL.LORA_MERGE_ALPHA 16.0 MODEL.LORA_RANK 1 MODEL.LORA_ALPHA 2"


###################### EVAL 
EVAL() {
    local NAME=$1
    local VAR=$2

    ### Eval 
    WT=Dump/$NAME-$SEED/"$MODEL"_best.pth   # training saves to Dump/<OUTPUT_DIR>     
    CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
        train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
        AUG.RE_PROB 0.35 TRAIN_step_FN $TRAIN_step_FN \
        MODEL.NAME $MODEL $VAR \
        TEST.WEIGHT $WT OUTPUT_DIR $NAME-$SEED/eval SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME-$SEED.txt   
}

TRAIN() {
    local NAME=$1
    local VAR=$2
    
    # BASE_LR x NUM_GPU (linear, not scaled by BATCH). A SOLVER.BASE_LR in VAR still wins (it comes later on the command line).
    local LR=$(awk -v lr=$BASE_LR -v n=$NUM_GPU 'BEGIN{printf "%.3e", lr*n}')
    echo "Global batch $((BATCH*NUM_GPU)) ($BATCH x $NUM_GPU GPUs) -> BASE_LR $LR, warmup $WARMUP epochs" | tee -a ucf_output/$NAME-$SEED.txt

    ### Train (saves to Dump/$NAME-$SEED/"$MODEL"_best.pth)
    CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
        train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
        AUG.RE_PROB 0.35 TRAIN_step_FN $TRAIN_step_FN \
        MODEL.NAME $MODEL $SOLVER_ARGS SOLVER.BASE_LR $LR $VAR \
        OUTPUT_DIR $NAME-$SEED SOLVER.SEED $SEED >> ucf_output/$NAME-$SEED.txt
    echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME-$SEED.txt
}

TRAIN_BASELINE() {
    local NAME=$1
    local MODEL=$2
    local TRAIN_step_FN=$3
    local VAR=$4

    # BASE_LR x NUM_GPU (linear, not scaled by BATCH). A SOLVER.BASE_LR in VAR still wins (it comes later on the command line).
    local LR=$(awk -v lr=$BASE_LR -v n=$NUM_GPU 'BEGIN{printf "%.3e", lr*n}')
    echo "Global batch $((BATCH*NUM_GPU)) ($BATCH x $NUM_GPU GPUs) -> BASE_LR $LR, warmup $WARMUP epochs" | tee -a ucf_output/$NAME-$SEED.txt

    ### Train (saves to Dump/$NAME-$SEED/"$MODEL"_best.pth)
    ### Train (saves to Dump/$NAME-$SEED/"$MODEL"_best.pth)
    CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
        train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
        AUG.RE_PROB 0.35 TRAIN_step_FN $TRAIN_step_FN \
        MODEL.NAME $MODEL $SOLVER_ARGS SOLVER.BASE_LR $LR $VAR \
        OUTPUT_DIR $NAME-$SEED SOLVER.SEED $SEED >> ucf_output/$NAME-$SEED.txt
    echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME-$SEED.txt
}

REID_VIZ() {
    local NAME=$1
    local VAR=$2

    local DATASET   # the loop variable would otherwise overwrite the global DATASET (Animal_Parts) used by later EVAL / TRAIN calls
    local items=("iPanda-50" "Amur-Tigers" "GZCD" "SealID_full" "Shark-Whale" "Pigeons" "Dog" "ELPephants")
    for DATASET in "${items[@]}"; do
        echo "$DATASET"

        WT=Dump/$NAME-$SEED/"$MODEL"_best.pth   # training saves to Dump/<OUTPUT_DIR>     
        CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            AUG.RE_PROB 0.35 TRAIN_step_FN $TRAIN_step_FN TRAIN_DUMP True \
            MODEL.NAME $MODEL $VAR \
            TEST.WEIGHT $WT OUTPUT_DIR $NAME-$SEED/$DATASET SOLVER.SEED $SEED TEST.MODE True 
    done
}

### ReID Specific Parts Based LoRA
TRAIN_PARTS_LORA() {
    local NAME=$1
    local VAR=$2
    local ADD_NAME=$3
    local SPECIFIC_PARTS=$4   # one python-literal list string, e.g. "['Eyes','Mouth']" (yacs literal_eval)
    shift 4
    local items=("$@")        # remaining args = datasets

    
    local DATASET NAME_LOCAL   # keep the global DATASET (Animal_Parts) for later EVAL / TRAIN calls
    
    for DATASET in "${items[@]}"; do
        echo "$DATASET"
        NAME_LOCAL="$NAME"-$ADD_NAME$REID_TAG-$DATASET-$SEED

        BASE_WT=Dump/$NAME-$SEED/"$MODEL"_best.pth
        CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train.py --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            MODEL.NAME $MODEL MODEL.LORA True TEST.WEIGHT $BASE_WT $LORA_ARGS $REID_BATCH_ARGS $VAR TRAIN.SELECT_PARTS "$SPECIFIC_PARTS" \
            OUTPUT_DIR $NAME_LOCAL SOLVER.SEED $SEED >> ucf_output/$NAME_LOCAL.txt    

        echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME_LOCAL.txt
        WT=Dump/$NAME_LOCAL/"$MODEL"_best.pth
        CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            MODEL.NAME $MODEL MODEL.LORA True $LORA_ARGS $VAR TRAIN.SELECT_PARTS "$SPECIFIC_PARTS" \
            TEST.WEIGHT $WT OUTPUT_DIR $NAME_LOCAL/eval SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME_LOCAL.txt   
    done
}

TRAIN_LORA() {
    local NAME=$1
    local VAR=$2
    local ADD_NAME=$3
    
    TRAIN_PARTS_LORA "$NAME" "$VAR" "$ADD_NAME" "['Eyes','Mouth','Ear','Tail','Legs']"   "iPanda-50" "Amur-Tigers" "GZCD" "ELPephants" 
    # TRAIN_PARTS_LORA "$NAME" "$VAR" "$ADD_NAME" "['Eyes','Mouth']"                       "SealID_full" "Shark-Whale"
    # TRAIN_PARTS_LORA "$NAME" "$VAR" "$ADD_NAME" "['Eyes','Mouth','Tail','Legs','Wings']" "Pigeons"
}

TRAIN_BASELINE_REID() {
    local NAME=$1
    local MODEL=$2
    local ADD_NAME=$3
    local VAR=$4

    # BASE_LR x NUM_GPU (linear, not scaled by BATCH). A SOLVER.BASE_LR in VAR still wins (it comes later on the command line).
    local LR=$(awk -v lr=$BASE_LR -v n=$NUM_GPU 'BEGIN{printf "%.3e", lr*n}')
    echo "Global batch $((BATCH*NUM_GPU)) ($BATCH x $NUM_GPU GPUs) -> BASE_LR $LR, warmup $WARMUP epochs" | tee -a ucf_output/$NAME-$SEED.txt

    
    local DATASET NAME_LOCAL   # keep the global DATASET (Animal_Parts) for later EVAL / TRAIN calls
    
    local items=("iPanda-50" "Amur-Tigers" "GZCD" "SealID_full" "Shark-Whale" "Pigeons" "ELPephants")
    local LOG=50
    
    BASE_WT=Dump/$NAME-$SEED/"$MODEL"_best.pth   
    # ########## Train Vanilla Dinov3
    for DATASET in "${items[@]}"; do
        echo "$DATASET"
        NAME_LOCAL="$NAME"-$ADD_NAME$REID_TAG-$DATASET-$SEED

        CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train.py --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            MODEL.NAME $MODEL TEST.WEIGHT $BASE_WT $REID_BATCH_ARGS $VAR \
            OUTPUT_DIR $NAME_LOCAL SOLVER.SEED $SEED >> ucf_output/$NAME_LOCAL.txt    

        echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME_LOCAL.txt
        ########## EVAL (checkpoint is saved as <MODEL.NAME>_best.pth; MODEL.NAME must match to rebuild the same backbone)
        WT=Dump/$NAME_LOCAL/"$MODEL"_best.pth
        CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            MODEL.NAME $MODEL $VAR \
            TEST.WEIGHT $WT OUTPUT_DIR $NAME_LOCAL/eval SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME_LOCAL.txt   

    done
}




######### BASELINE (ONLY TRIPLET LOSS ) 
# MODEL=dinov3_l_cloth
# TRAIN_step_FN=None
# NAME=Dv3-No-CE_Pre
# TRAIN_BASELINE $NAME $MODEL $TRAIN_step_FN "MODEL.ID_LOSS_WEIGHT 0.0"
# EVAL $NAME
# TRAIN_BASELINE_REID $NAME $MODEL "E2E"
# TRAIN_BASELINE_REID $NAME $MODEL "LoRA+MLP+Norm" "MODEL.LORA True MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True $LORA_ARGS"
  

NAME=Dv3-Pts-No-CE_Smo-No_PtSc_Samp-Sigma-PEFT
# TRAIN $NAME "DATA.SAMPLER softmax_triplet_parts_id TRAIN.PART_SCORE_WT 0.0 TRAIN.PART_KL_SMOOTH 0.0 MODEL.ID_LOSS_WEIGHT 0.0 DATA.PART_SIGMA_FILE $SIGMA $PEFT"
# EVAL $NAME "DATA.PART_SIGMA_FILE $SIGMA $PEFT"
# REID_VIZ $NAME "$PEFT"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True MODEL.LORA_MERGE_INIT True" "MLP+Norm-Merge"

TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True $MERGE_R1" "MLP+Norm-Merge-R1"
TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG True" "Freeze-Reg"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG False" "Freeze"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG True MODEL.FREEZE_CLS_MASK True" "Freeze-Reg-Mask"



# ######### No CE + No Smooth 
NAME=Dv3-Pts-No-CE_Smo-Crop-PEFT
# TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 $CROP $PEFT"
# EVAL $NAME "$CROP $PEFT"
# REID_VIZ $NAME "$PEFT"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True MODEL.LORA_MERGE_INIT True" "MLP+Norm-Merge"

# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True $MERGE_R1" "MLP+Norm-Merge-R1"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG True" "Freeze-Reg"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG False" "Freeze"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG True MODEL.FREEZE_CLS_MASK True" "Freeze-Reg-Mask"


######### No CE - No smooth 
NAME=Dv3-Pts-No-CE_Smo-PEFT
# TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 $PEFT"
# EVAL $NAME "$PEFT"
# REID_VIZ $NAME "$PEFT"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True MODEL.LORA_MERGE_INIT True" "MLP+Norm-Merge"

# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True $MERGE_R1" "MLP+Norm-Merge-R1"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG True" "Freeze-Reg"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG False" "Freeze"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG True MODEL.FREEZE_CLS_MASK True" "Freeze-Reg-Mask"







# Distillation
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True SOLVER.BASE_LR 1e-3" "Freeze-LR1e-3"







# NAME=Dv3-Pts-No-CE_Smo-Sigma-Crop-PEFT
# TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 DATA.PART_SIGMA_FILE $SIGMA $CROP $PEFT"
# EVAL $NAME "DATA.PART_SIGMA_FILE $SIGMA $CROP $PEFT"
# REID_VIZ $NAME "$PEFT"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True MODEL.LORA_MERGE_INIT True" "MLP+Norm-Merge"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True $MERGE_R1" "MLP+Norm-Merge-R1"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG True" "Freeze-Reg"


# NAME=Dv3-Pts-No-CE_Smo-Sigma-PEFT
# TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 DATA.PART_SIGMA_FILE $SIGMA $PEFT"
# EVAL $NAME "DATA.PART_SIGMA_FILE $SIGMA $PEFT"
# REID_VIZ $NAME "$PEFT"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True MODEL.LORA_MERGE_INIT True" "MLP+Norm-Merge"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True $MERGE_R1" "MLP+Norm-Merge-R1"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG True" "Freeze-Reg"




# srun --pty --exclude=c1-0,c1-1 bash 
rsync -a ~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/* ucf2:~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/
rsync -r ~/Animal-ReID/ICCV-CSCI-Person-ReID/Dump/ ucf2:~/Animal-ReID/ICCV-CSCI-Person-ReID/Dump/
# rsync -a ucf0:~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/* ~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/
# rsync -r ucf0:~/Animal-ReID/ICCV-CSCI-Person-ReID/Dump/ ~/Animal-ReID/ICCV-CSCI-Person-ReID/Dump/




# cd ~/Animal-ReID/ICCV-CSCI-Person-ReID/
# sbatch Script/train.sh