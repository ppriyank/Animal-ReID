#!/bin/bash

#SBATCH --job-name=C_22
#SBATCH --output=ucf_output/slurm-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu

#SBATCH -C gmem48
#SBATCH --gres=gpu:2
#SBATCH --mem-per-cpu=8G
#SBATCH -c10
#SBATCH --exclude=c4-3
####SBATCH -p gpu --qos=day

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
mkdir ucf_output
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
SEED=1244

# full fine-tuning at batch 48 / GPU: same solver as Script/train.sh TRAIN (SGD from config/defaults.py),
# BASE_LR x NUM_GPU (linear: DDP averages the grads), 5 warmup epochs. Built after LOG so SOLVER.LOG_PERIOD gets it.
BATCH=48                # images per GPU (global batch = BATCH * NUM_GPU)
NUM_INSTANCES=4         # images per identity in a batch -> BATCH/NUM_INSTANCES ids per GPU
WARMUP=5
BASE_LR=4e-5
(( BATCH % NUM_INSTANCES == 0 )) || { echo "BATCH ($BATCH) must be divisible by NUM_INSTANCES ($NUM_INSTANCES)"; exit 1; }
LR=$(awk -v lr=$BASE_LR -v n=$NUM_GPU 'BEGIN{printf "%.3e", lr*n}')
SOLVER_ARGS="DATA.BATCH_SIZE $BATCH DATA.NUM_INSTANCES $NUM_INSTANCES SOLVER.WARMUP_EPOCHS $WARMUP SOLVER.BASE_LR $LR"
echo "Global batch $((BATCH*NUM_GPU)) ($BATCH x $NUM_GPU GPUs) -> BASE_LR $LR, warmup $WARMUP epochs"



items=("iPanda-50" "Amur-Tigers" "GZCD" "SealID_full" "Shark-Whale" "Pigeons" "ELPephants")
items=("iPanda-50" "Amur-Tigers" "GZCD" "ELPephants")
items=("SealID_full" "Shark-Whale" "Pigeons")
LOG=50

# items=("Dog")
# LOG=10000



# MODEL=eva02_img_extra_token
# NAME_TAG=CSCI
# COLOR=44

# # ########## Train Vanilla Dinov3
# for DATASET in "${items[@]}"; do
#     echo "$DATASET"
#     NAME="$DATASET"_"$NAME_TAG"-"$COLOR"

#     # #### COLOR (VARRY SEEDS)
#     CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
#         train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET MODEL.NAME $MODEL MODEL.DIST_TRAIN True ANIMAL_MODE True \
#         TRAIN.COLOR_ADV True DATA.DATASET_FIX 'color_adv' TRAIN.COLOR_PROFILE $COLOR SOLVER.SEED $SEED \
#         OUTPUT_DIR $NAME SOLVER.LOG_PERIOD $LOG >> ucf_output/$NAME-$SEED.txt

#     echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME-$SEED.txt    
#     ########## EVAL (checkpoint is saved as <MODEL.NAME>_best.pth; MODEL.NAME must match to rebuild the same backbone)
#     WT=Dump/$NAME/"$MODEL"_best.pth
#     CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
#         train.py --eval --resume --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
#         MODEL.NAME $MODEL DATA.TEST_BATCH 10 TRAIN.COLOR_PROFILE $COLOR \
#         TEST.WEIGHT $WT SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME-$SEED.txt   
# done





MODEL=dinov3_l_cloth
NAME_TAG=Dv3_Image

# MODEL=dinov2_l_cloth
# NAME_TAG=Dv2_Image


# # ########## Train Vanilla Dinov3
# for DATASET in "${items[@]}"; do
#     echo "$DATASET"
#     NAME="$DATASET"_$NAME_TAG

#     CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
#         train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
#         MODEL.NAME $MODEL $SOLVER_ARGS \
#         OUTPUT_DIR $NAME SOLVER.SEED $SEED SOLVER.LOG_PERIOD $LOG >> ucf_output/$NAME-$SEED.txt    

#     echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME-$SEED.txt    
#     ########## EVAL (checkpoint is saved as <MODEL.NAME>_best.pth; MODEL.NAME must match to rebuild the same backbone)
#     WT=Dump/$NAME/"$MODEL"_best.pth
#     CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
#         train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
#         MODEL.NAME $MODEL DATA.TEST_BATCH 10 \
#         TEST.WEIGHT $WT SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME-$SEED.txt   
# done


# # ########## Train EVA-L
# for DATASET in "${items[@]}"; do
#     echo "$DATASET"
#     NAME="$DATASET"_EVA-L
    
#     CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
#         train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
#         OUTPUT_DIR $NAME SOLVER.SEED $SEED SOLVER.LOG_PERIOD $LOG $SOLVER_ARGS >> ucf_output/$NAME-$SEED.txt    

#     echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME-$SEED.txt    
#     ########## EVAL 
#     WT=Dump/$NAME/eva02_l_cloth_best.pth
#     CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
#         train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
#         DATA.TEST_BATCH 10 \
#         TEST.WEIGHT $WT SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME-$SEED.txt   
# done





### LoRA Based Training
MODEL=dinov3_l_cloth
NAME_TAG=Dv3_LoRA+MLP+Norm
REID_LR=2e-4
REID_BATCH=8
REID_K=2
LORA_ARGS="SOLVER.OPTIMIZER_NAME AdamW SOLVER.BASE_LR $REID_LR SOLVER.WARMUP_LR 1e-6 SOLVER.WARMUP_EPOCHS 2 \
    SOLVER.WEIGHT_DECAY 0.01 SOLVER.WEIGHT_DECAY_BIAS 0.0 SOLVER.BIAS_LR_FACTOR 1 \
    MODEL.LORA_RANK 8 MODEL.LORA_ALPHA 16 MODEL.LORA True MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True"

for DATASET in "${items[@]}"; do
    echo "$DATASET"
    NAME="$DATASET"_$NAME_TAG

    CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
        train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
        MODEL.NAME $MODEL DATA.BATCH_SIZE $REID_BATCH DATA.NUM_INSTANCES $REID_K $LORA_ARGS \
        OUTPUT_DIR $NAME SOLVER.SEED $SEED SOLVER.LOG_PERIOD $LOG >> ucf_output/$NAME-$SEED.txt    

    echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME-$SEED.txt    
    ########## EVAL (checkpoint is saved as <MODEL.NAME>_best.pth; MODEL.NAME must match to rebuild the same backbone)
    WT=Dump/$NAME/"$MODEL"_best.pth
    CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
        train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
        MODEL.NAME $MODEL DATA.TEST_BATCH 10 $LORA_ARGS \
        TEST.WEIGHT $WT SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME-$SEED.txt
done






# srun --pty bash
rsync -a ucf_output/* ucf2:~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/




# cd ~/Animal-ReID/ICCV-CSCI-Person-ReID/
# sbatch Script/train_csci.sh

