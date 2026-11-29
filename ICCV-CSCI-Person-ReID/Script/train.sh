#!/bin/bash

#SBATCH --job-name=M_7
#SBATCH --output=ucf_output/slurm-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu

#SBATCH -C gmem48
#SBATCH --gres=gpu:2
#SBATCH --mem-per-cpu=8G
#SBATCH -c10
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

DATASET="iPanda-50"
DATASET=Amur-Tigers
DATASET=GZCD
DATASET=SealID_full
DATASET=Shark-Whale
SEED=1244
# items=("iPanda-50" "Amur-Tigers" "GZCD" "SealID_full" "Shark-Whale" "Pigeons")
items=("Pigeons")

MODEL=dinov3_l_cloth
NAME=Dv3_Image

# MODEL=dinov3_h_cloth
# NAME=DH-v3_Image

# MODEL=dinov3_s_cloth
# NAME=Dv3-S-Image

# MODEL=dinov3_b_cloth
# NAME=Dv3-B-Image

# MODEL=dinov2_l_cloth
# NAME=Dv2_Image

# MODEL=dinov2_b_cloth
# NAME=Dv2-B-Image

# MODEL=dinov2_s_cloth
# NAME_TAG=Dv2-S-Image


# ########## Train Vanilla Dinov3
for DATASET in "${items[@]}"; do
    echo "$DATASET"
    NAME="$DATASET"_$NAME_TAG

    CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
        train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
        MODEL.NAME $MODEL \
        OUTPUT_DIR $NAME SOLVER.SEED $SEED >> ucf_output/$NAME-$SEED.txt    

    echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME-$SEED.txt    
    ########## EVAL (checkpoint is saved as <MODEL.NAME>_best.pth; MODEL.NAME must match to rebuild the same backbone)
    WT=Dump/$NAME/"$MODEL"_best.pth
    CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
        train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
        MODEL.NAME $MODEL DATA.TEST_BATCH 10 \
        TEST.WEIGHT $WT SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME-$SEED.txt   
done


# ########## Train EVA-L
for DATASET in "${items[@]}"; do
    echo "$DATASET"
    NAME="$DATASET"_ONLY_IMG
    
    CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
        train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
        OUTPUT_DIR $NAME SOLVER.SEED $SEED >> ucf_output/$NAME-$SEED.txt    

    echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME-$SEED.txt    
    ########## EVAL (checkpoint is saved as <MODEL.NAME>_best.pth; MODEL.NAME must match to rebuild the same backbone)
    WT=Dump/$NAME/eva02_l_cloth_best.pth
    CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
        train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
        DATA.TEST_BATCH 10 \
        TEST.WEIGHT $WT SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME-$SEED.txt   
done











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



rsync -a ucf_output/* ucf2:~/Animal-ReID/ICCV-CSCI-Person-ReID/ucf_output/






# cd ~/Animal-ReID/ICCV-CSCI-Person-ReID/
# sbatch Script/train.sh


# rsync -r /data/priyank/synthetic/Animals/Pigeons ucf0:/home/c3-0/datasets/Animals_ReID/
# rsync -r ~/Animal-ReID/Datasets/Pigeons ucf0:~/Animal-ReID/Datasets/
# rsync -r ~/Animal-ReID/Datasets/Petface_dog ucf0:~/Animal-ReID/Datasets/
# rsync -r /data/priyank/synthetic/Animals/Petface ucf0:/home/c3-0/datasets/Animals_ReID/
# cp -r /data/priyank/synthetic/Animals/Petface/images/dog/000003 ./



# https://github.com/LucyKuncheva/Animal-Identification-from-Video