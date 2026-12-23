#!/bin/bash

#SBATCH --job-name=M_218
#SBATCH --output=ucf_output/slurm-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu
#SBATCH -C gmem16 --gres=gpu:2 --mem-per-cpu=6G 
#SBATCH --cpus-per-gpu=8
#####SBATCH -p gpu --qos=day

#####SBATCH -c8
####SBATCH -C gmemT48 --gres=gpu:turing:2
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
LORA_SOLVER="SOLVER.OPTIMIZER_NAME AdamW SOLVER.BASE_LR 1e-4 SOLVER.WARMUP_LR 1e-6 \
    SOLVER.WEIGHT_DECAY 0.01 SOLVER.WEIGHT_DECAY_BIAS 0.0 SOLVER.BIAS_LR_FACTOR 1"   # AdamW; warmup length below
LORA_SIZE="MODEL.LORA_RANK 8 MODEL.LORA_ALPHA 16"     # the adapter: all an evaluation / a frozen teacher needs of LoRA
REID_SOLVER="$LORA_SOLVER SOLVER.WARMUP_EPOCHS 2"     # stage-2 (ReID) solver
LORA_ARGS="$REID_SOLVER $LORA_SIZE"

PEFT="MODEL.PARTS_PEFT True $LORA_SIZE $LORA_SOLVER"   # stage 1 (TRAIN): its $WARMUP warmup epochs come from SOLVER_ARGS

# Stage-2 ReID fine-tuning batch (per GPU; global = x NUM_GPU), used by TRAIN_PARTS_LORA and TRAIN_BASELINE_REID.
# 8 / K=2 (4 ids per GPU) = the config default and the setting of the best baseline (Baseline/Dv3_LoRA+MLP+Norm);
# the 48 / K=4 runs (-B48 in their names) were worse on test. REID_TAG goes into the run name so these runs don't
# overwrite the Dump/ dirs of earlier runs. Set REID_BATCH_ARGS="" and REID_TAG="" for the untagged old setting.
# LR: SOLVER.BASE_LR 1e-4 from LORA_ARGS (AdamW) = the LR of the B8 / K=2 baseline runs. The B48 runs used the same
# 1e-4 (never scaled with the batch), so going back to B8 / K=2 keeps 1e-4: same recipe as the best baseline.
REID_BATCH=8
REID_K=2
(( REID_BATCH % REID_K == 0 )) || { echo "REID_BATCH ($REID_BATCH) must be divisible by REID_K ($REID_K)"; exit 1; }
REID_BATCH_ARGS="DATA.BATCH_SIZE $REID_BATCH DATA.NUM_INSTANCES $REID_K"
REID_TAG=-B$REID_BATCH

MERGE_R1="MODEL.LORA_MERGE_INIT True MODEL.LORA_MERGE_ALPHA 16.0 MODEL.LORA_RANK 1 MODEL.LORA_ALPHA 2"
DISTILL_ARGS="MODEL.PARTS_DISTILL True TRAIN.DISTILL_WT 1.0 TRAIN.DISTILL_TEMP 1.0 TRAIN.DISTILL_PRESENCE_GATE True"

# ---- Localize, then zoom in (model/zoom_reid.py, train_distill.py TeacherViews; TRAIN_ZOOM below) ----
#   1. the frozen stage-1 part model of the run ($NAME's PEFT checkpoint) runs next to the student (train_distill.py
#      --teacher-opts, DATA.ZOOM_ONLINE): its part maps -> part boxes -> crops are made on the GPU for every batch, in
#      training AND at test time (the per-epoch evaluation and the --eval runs); nothing is pre-dumped;
#   2. a ~6M ReID student built like TransReID's JPM model, the part crops as its local branches: global image + one
#      zoomed crop per TRAIN.SELECT_PARTS part (each feature with its own bottleneck + ID classifier; loss 0.5 * global
#      + 0.5 * mean over the crops, ID + triplet; test: concat [global, crops / P]);
#   3. the part-erasing setting: random erasing off, 1-2 randomly sampled teacher parts erased from the global image
#      (training only). Controls: the same student on the global image only, with and without part erasing.
# Student: ~6M timm backbone; the solver and per-GPU batch ($REID_BATCH_ARGS: B8 / K=2) of the best ReID baseline.
BACKBONE=vit_tiny_patch16_224.augreg_in21k_ft_in1k    # 5.5M, 192-d; tiny_vit_5m_224.dist_in22k_ft_in1k: 5.1M, 320-d
# DATA.ZOOM_ONLINE_SIZE: the loader's image size the training crops are cut from. 224 = the test image size, so the
# training crops are made exactly as the test crops (cut from the 224 image and upsampled); 672 gave sharper training
# crops than the test ones
ZOOM_MODEL="MODEL.NAME zoom_reid MODEL.ZOOM_BACKBONE $BACKBONE DATA.ZOOM_ONLINE True DATA.ZOOM_ONLINE_SIZE 224"   # train + eval
# training: no random erasing in the loader (it would run before the teacher); it is applied per view after the crops
# are cut instead (AUG.VIEW_RE_PROB; 0 = off by default)
ZOOM="$ZOOM_MODEL $REID_SOLVER AUG.RE_PROB 0.0 AUG.VIEW_RE_PROB 0.5"   # + the stage-2 solver of LORA_ARGS (training)
# part erasing instead of random erasing (AUG.RE_PROB 0.5 by default). Any other model can use it too: train and evaluate
# it with train_distill.py --teacher-opts and "DATA.ZOOM_ONLINE True $PART_ERASE" (its evaluation needs no teacher).
PART_ERASE="AUG.RE_PROB 0.0 AUG.VIEW_RE_PROB 0.0 AUG.PART_ERASE_PROB 0.35 AUG.PART_ERASE_MAX 2"

# A "KEY VALUE ..." option list without its SOLVER.* pairs: a frozen teacher is built from its stage-1 run's options
# (TEACHER_VAR), whose solver does not apply to it. Values must not contain spaces.
NO_SOLVER() {
    local -a a out=()
    local i
    read -r -a a <<< "$1"
    for ((i = 0; i + 1 < ${#a[@]}; i += 2)); do [[ ${a[i]} == SOLVER.* ]] || out+=("${a[i]}" "${a[i+1]}"); done
    echo "${out[*]}"
}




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
            MODEL.NAME $MODEL MODEL.LORA True $LORA_SIZE $VAR TRAIN.SELECT_PARTS "$SPECIFIC_PARTS" \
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

    # stage-2 ReID batch (REID_BATCH_ARGS); the LR is the SOLVER.BASE_LR in VAR ($LORA_ARGS: 1e-4), not the stage-1 BASE_LR
    echo "ReID global batch $((REID_BATCH*NUM_GPU)) ($REID_BATCH x $NUM_GPU GPUs, K=$REID_K) -> SOLVER.BASE_LR from VAR" | tee -a ucf_output/$NAME-$SEED.txt


    local DATASET NAME_LOCAL   # keep the global DATASET (Animal_Parts) for later EVAL / TRAIN calls

    local items=("iPanda-50" "Amur-Tigers" "GZCD" "SealID_full" "Shark-Whale" "Pigeons" "ELPephants")
    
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



### ReID Specific Parts Based LoRA
TRAIN_PARTS_LORA_DISTILL() {
    local NAME=$1
    local VAR=$2
    local ADD_NAME=$3
    local TEACHER_VAR=$4      # the teacher's own options: those of its stage-1 run $NAME (as EVAL $NAME takes them)
    local SPECIFIC_PARTS=$5   # one python-literal list string, e.g. "['Eyes','Mouth']" (yacs literal_eval)
    shift 5
    local items=("$@")        # remaining args = datasets

    
    local DATASET NAME_LOCAL TEACHER_WT TEACHER_OPTS   # keep the global DATASET (Animal_Parts) for later EVAL / TRAIN calls

    # teacher = the trained stage-1 model of $NAME, built as EVAL $NAME builds it; every tensor from its checkpoint
    TEACHER_WT=Dump/$NAME-$SEED/"$MODEL"_best.pth
    TEACHER_OPTS="MODEL.NAME $MODEL $(NO_SOLVER "$TEACHER_VAR") TEST.WEIGHT $TEACHER_WT"
        
    for DATASET in "${items[@]}"; do
        echo "$DATASET"
        NAME_LOCAL="$NAME"-$ADD_NAME$REID_TAG-$DATASET-$SEED
        
        CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train_distill.py --config_file $CONFIG --teacher-opts "$TEACHER_OPTS" DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            MODEL.NAME $MODEL $LORA_ARGS $REID_BATCH_ARGS $DISTILL_ARGS $VAR TRAIN.SELECT_PARTS "$SPECIFIC_PARTS" \
            OUTPUT_DIR $NAME_LOCAL SOLVER.SEED $SEED SOLVER.LOG_PERIOD 50 >> ucf_output/$NAME_LOCAL.txt

        echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME_LOCAL.txt
        WT=Dump/$NAME_LOCAL/"$MODEL"_best.pth
        CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            MODEL.NAME $MODEL DATA.TEST_BATCH 10 $LORA_SIZE MODEL.PARTS_DISTILL True $VAR TRAIN.SELECT_PARTS "$SPECIFIC_PARTS" \
            TEST.WEIGHT $WT OUTPUT_DIR $NAME_LOCAL/eval SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME_LOCAL.txt   
    done
}

TRAIN_LORA_DISTILL() {   # NAME VAR ADD_NAME TEACHER_VAR (the teacher's stage-1 options)
    local NAME=$1
    local VAR=$2
    local ADD_NAME=$3
    local TEACHER_VAR=$4
    
    TRAIN_PARTS_LORA_DISTILL "$NAME" "$VAR" "$ADD_NAME" "$TEACHER_VAR" "['Eyes','Mouth','Ear','Tail','Legs']"   "iPanda-50" "Amur-Tigers" "GZCD" "ELPephants" 
    # TRAIN_PARTS_LORA "$NAME" "$VAR" "$ADD_NAME" "['Eyes','Mouth']"                       "SealID_full" "Shark-Whale"
    # TRAIN_PARTS_LORA "$NAME" "$VAR" "$ADD_NAME" "['Eyes','Mouth','Tail','Legs','Wings']" "Pigeons"
}

### Localize, then zoom in: zoom_reid student, the teacher's part crops (train and test) / part erasing made on the fly
TRAIN_ZOOM() {   # NAME VAR ADD_NAME TEACHER_VAR SPECIFIC_PARTS datasets...: train + test evals per dataset
    local NAME=$1
    local VAR=$2
    local ADD_NAME=$3
    local TEACHER_VAR=$4      # the teacher's own options: those of its stage-1 run $NAME (as EVAL $NAME takes them)
    local SPECIFIC_PARTS=$5   # one python-literal list string, e.g. "['Eyes','Mouth']": the parts that get a crop
    shift 5
    local items=("$@")        # remaining args = datasets

    local DATASET NAME_LOCAL TEACHER_WT TEACHER_OPTS EV   # keep the global DATASET (Animal_Parts) for later EVAL / TRAIN calls
    # teacher = the trained stage-1 model of $NAME, built as EVAL $NAME builds it; every tensor from its checkpoint
    TEACHER_WT=Dump/$NAME-$SEED/"$MODEL"_best.pth
    TEACHER_OPTS="MODEL.NAME $MODEL $(NO_SOLVER "$TEACHER_VAR") TEST.WEIGHT $TEACHER_WT"
    [[ -f $TEACHER_WT ]] || { echo "TRAIN_ZOOM: teacher checkpoint $TEACHER_WT not found"; return 1; }

    for DATASET in "${items[@]}"; do
        echo "$DATASET"
        NAME_LOCAL="$NAME"-$ADD_NAME$REID_TAG-$DATASET-$SEED

        ### Train (saves to Dump/$NAME_LOCAL/zoom_reid_best.pth)
        CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train_distill.py --config_file $CONFIG --teacher-opts "$TEACHER_OPTS" DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            $ZOOM $REID_BATCH_ARGS $VAR TRAIN.SELECT_PARTS "$SPECIFIC_PARTS" \
            OUTPUT_DIR $NAME_LOCAL SOLVER.SEED $SEED SOLVER.LOG_PERIOD 50 >> ucf_output/$NAME_LOCAL.txt
        echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME_LOCAL.txt

        ### Test eval (the teacher makes the test crops too); part boxes / views of 16 test images in <run>/eval/zoom_viz
        WT=Dump/$NAME_LOCAL/zoom_reid_best.pth
        CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train_distill.py --eval --resume --no-head --config_file $CONFIG --teacher-opts "$TEACHER_OPTS" DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            $ZOOM_MODEL $VAR TRAIN.SELECT_PARTS "$SPECIFIC_PARTS" DATA.TEST_BATCH 10 TEST.ZOOM_VIZ 16 \
            TEST.WEIGHT $WT OUTPUT_DIR $NAME_LOCAL/eval SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME_LOCAL.txt

        # the test features after the bottlenecks (default: before), in a .log (parse_results.py reads the .txt files)
        EV="MODEL.ZOOM_NECK_FEAT after"
        echo "==== $EV" >> ucf_output/$NAME_LOCAL-eval_variants.log
        CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train_distill.py --eval --resume --no-head --config_file $CONFIG --teacher-opts "$TEACHER_OPTS" DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            $ZOOM_MODEL $VAR TRAIN.SELECT_PARTS "$SPECIFIC_PARTS" DATA.TEST_BATCH 10 $EV \
            TEST.WEIGHT $WT OUTPUT_DIR $NAME_LOCAL/eval_variants SOLVER.SEED $SEED TEST.MODE True \
            2>&1 | grep -E "top1|mAP:|mINP|EVAL" >> ucf_output/$NAME_LOCAL-eval_variants.log
    done
}

TRAIN_PARTS_ZOOM() {   # NAME VAR ADD_NAME TEACHER_VAR (the teacher's stage-1 options)
    local NAME=$1
    local VAR=$2
    local ADD_NAME=$3
    local TEACHER_VAR=$4
    
    TRAIN_ZOOM "$NAME" "$VAR" "$ADD_NAME" "$TEACHER_VAR" "['Eyes','Mouth','Ear','Tail','Legs']"   "iPanda-50" "Amur-Tigers" "GZCD" "ELPephants" 
    # TRAIN_ZOOM "$NAME" "$VAR" "$ADD_NAME" "$TEACHER_VAR" "['Eyes','Mouth']"                       "SealID_full" "Shark-Whale"
    # TRAIN_ZOOM "$NAME" "$VAR" "$ADD_NAME" "$TEACHER_VAR" "['Eyes','Mouth','Tail','Legs','Wings']" "Pigeons"
}

### Part erasing only: the LoRA baseline student (dinov3_l_cloth: DINOv3-L + LoRA, no part tokens, on the hub weights;
### the LoRA options come in VAR, as in TRAIN_LORA_DISTILL), the teacher's part boxes erased from its training images on
### the fly; no zoom, no teacher at test time
TRAIN_PART_ERASE() {   # NAME VAR ADD_NAME TEACHER_VAR SPECIFIC_PARTS datasets...: train + test eval per dataset
    local NAME=$1
    local VAR=$2              # student options, train and eval, e.g. the LoRA flags (part erasing is added to the training only)
    local ADD_NAME=$3
    local TEACHER_VAR=$4      # the teacher's own options: those of its stage-1 run $NAME (as EVAL $NAME takes them)
    local SPECIFIC_PARTS=$5   # one python-literal list string, e.g. "['Eyes','Mouth']": the parts that may be erased
    shift 5
    local items=("$@")        # remaining args = datasets

    local DATASET NAME_LOCAL TEACHER_WT TEACHER_OPTS   # keep the global DATASET (Animal_Parts) for later EVAL / TRAIN calls
    local STUDENT=dinov3_l_cloth                       # the LoRA baseline's model (DinoV3_LoRA with MODEL.LORA)
    # teacher = the trained stage-1 model of $NAME, built as EVAL $NAME builds it; every tensor from its checkpoint
    TEACHER_WT=Dump/$NAME-$SEED/"$MODEL"_best.pth
    TEACHER_OPTS="MODEL.NAME $MODEL $(NO_SOLVER "$TEACHER_VAR") TEST.WEIGHT $TEACHER_WT"
    [[ -f $TEACHER_WT ]] || { echo "TRAIN_PART_ERASE: teacher checkpoint $TEACHER_WT not found"; return 1; }

    for DATASET in "${items[@]}"; do
        echo "$DATASET"
        NAME_LOCAL="$NAME"-$ADD_NAME$REID_TAG-$DATASET-$SEED

        ### Train (saves to Dump/$NAME_LOCAL/"$STUDENT"_best.pth)
        CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train_distill.py --config_file $CONFIG --teacher-opts "$TEACHER_OPTS" DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            MODEL.NAME $STUDENT $LORA_ARGS $REID_BATCH_ARGS DATA.ZOOM_ONLINE True $PART_ERASE $VAR TRAIN.SELECT_PARTS "$SPECIFIC_PARTS" \
            OUTPUT_DIR $NAME_LOCAL SOLVER.SEED $SEED SOLVER.LOG_PERIOD 50 >> ucf_output/$NAME_LOCAL.txt
        echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME_LOCAL.txt

        ### Test eval: the standard train.py evaluation (no crops, and part erasing is training only: no teacher)
        WT=Dump/$NAME_LOCAL/"$STUDENT"_best.pth
        CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            MODEL.NAME $STUDENT $LORA_SIZE $VAR \
            TEST.WEIGHT $WT OUTPUT_DIR $NAME_LOCAL/eval SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME_LOCAL.txt
    done
}

TRAIN_LORA_PART_ERASE() {   # NAME VAR ADD_NAME TEACHER_VAR (the teacher's stage-1 options)
    local NAME=$1
    local VAR=$2
    local ADD_NAME=$3
    local TEACHER_VAR=$4

    TRAIN_PART_ERASE "$NAME" "$VAR" "$ADD_NAME" "$TEACHER_VAR" "['Eyes','Mouth','Ear','Tail','Legs']"   "iPanda-50" "Amur-Tigers" "GZCD" "ELPephants"
    # TRAIN_PART_ERASE "$NAME" "$VAR" "$ADD_NAME" "$TEACHER_VAR" "['Eyes','Mouth']"                       "SealID_full" "Shark-Whale"
    # TRAIN_PART_ERASE "$NAME" "$VAR" "$ADD_NAME" "$TEACHER_VAR" "['Eyes','Mouth','Tail','Legs','Wings']" "Pigeons"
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

# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True $MERGE_R1" "MLP+Norm-Merge-R1"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG True" "Freeze-Reg"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG False" "Freeze"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG True MODEL.FREEZE_CLS_MASK True" "Freeze-Reg-Mask"

TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_PART_SCALE 0.0 MODEL.FREEZE_PART_SCALE_LR 10.0" "Freeze-Sc"
TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_PART_SCALE None" "Freeze-Cls"

# TRAIN_LORA_DISTILL $NAME "MODEL.LORA True MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "Distill" "$PEFT"

# localize, then zoom in: the tiny ViT student (5.5M) on the global image + the teacher's part crops, and its controls
# TRAIN_PARTS_ZOOM $NAME ""                                   "Zoom"             "$PEFT"   # global + 5 part crops = 6 features
# TRAIN_PARTS_ZOOM $NAME "$PART_ERASE"                        "PartErase"        "$PEFT"   # + random erasing off, part erasing on
# TRAIN_LORA_PART_ERASE $NAME "MODEL.LORA True MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "LoRA-PartErase" "$PEFT"    # random erasing with LoRA 




 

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
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_PART_SCALE 0.0 MODEL.FREEZE_PART_SCALE_LR 10.0" "Freeze-PtScale"

NAME=Dv3-Pts-No-CE_Smo-Sigma-Crop-PEFT
# TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 DATA.PART_SIGMA_FILE $SIGMA $CROP $PEFT"
# EVAL $NAME "DATA.PART_SIGMA_FILE $SIGMA $CROP $PEFT"
# REID_VIZ $NAME "$PEFT"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True MODEL.LORA_MERGE_INIT True" "MLP+Norm-Merge"

# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True $MERGE_R1" "MLP+Norm-Merge-R1"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG True" "Freeze-Reg"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG False" "Freeze"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_TRAIN_REG True MODEL.FREEZE_CLS_MASK True" "Freeze-Reg-Mask"
# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True MODEL.FREEZE_PART_SCALE 0.0 MODEL.FREEZE_PART_SCALE_LR 10.0" "Freeze-PtScale"






# TRAIN_LORA $NAME "MODEL.PARTS_FREEZE True MODEL.LORA_MERGE_INIT True SOLVER.BASE_LR 1e-3" "Freeze-LR1e-3"
# SOLVER.BASE_LR 1e-2
# "5. If you retrain stage 1
# The five parts miss the torso, which is where identity lives for striped or spotted species (tigers, zebras, seals). Animal-Pose has Withers, Throat, Tail Base and elbow/knee keypoints, and CUB has back, breast and belly, so a Torso part can be built from labels you already have. For species identified by flank pattern, also keep left and right separate."
# TRAIN_LORA_ZOOM $NAME "MODEL.ZOOM_PARTS False"             "Global"           "$PEFT"   # control: the global image only
# TRAIN_LORA_ZOOM $NAME "MODEL.ZOOM_PARTS False $PART_ERASE" "Global-PartErase" "$PEFT"   # control + part erasing
# part erasing only, with the LoRA student (DINOv3-L + LoRA+MLP+Norm), no zoom: compare with the LoRA+MLP+Norm baseline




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





### LoRA Based Training + Body parts, part attention distilled from the part-pretrained teacher
# Student: DinoV3_Parts_LoRA_Distill (MODEL.PARTS_DISTILL) = DinoV3_Parts_LoRA from the DINOv3 hub weights (no --resume,
# as the LoRA baseline above), LoRA+MLP+Norm + part tokens / presence trained on ReID (stage 2).
# Teacher (frozen): Script/train.sh NAME=Dv3-Pts-No-CE_Smo-No_PtSc_Samp-Sigma-PEFT (MODEL.PARTS_PEFT, seed 1244).




