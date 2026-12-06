conda activate pathak
cd ~/Animal-ReID/ICCV-CSCI-Person-ReID/
NUM_GPU=1
PORT=12355
RUN_NO=1
ENV='nccl'


####### iPanda-50
ROOT=/data/priyank/synthetic/Animals
CONFIG=configs/ltcc_eva02_l_cloth.yml

DATASET="iPanda-50"
DATASET=Amur-Tigers
DATASET=GZCD
DATASET=SealID_full
DATASET=Shark-Whale
DATASET=Pigeons
DATASET=Dog




########## Train Vanilla 
SEED=1244
CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
    OUTPUT_DIR $DATASET"_ONLY_IMG" SOLVER.SEED $SEED 
    
########## Dino 
SEED=1244
CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
    MODEL.NAME 'dinov3_l_cloth' \
    OUTPUT_DIR $DATASET"_ONLY_IMG" SOLVER.SEED $SEED 
    
########## Dino + LoRA 
SEED=1244
CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
    MODEL.NAME 'dinov3_l_cloth' MODEL.LORA True \
    OUTPUT_DIR $DATASET"_ONLY_IMG" SOLVER.SEED $SEED 

########## CSCI 
MODEL=eva02_img_extra_token
NAME_TAG=CSCI
COLOR=44
SEED=1244
CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET MODEL.NAME $MODEL MODEL.DIST_TRAIN True ANIMAL_MODE True \
    TRAIN.COLOR_ADV True DATA.DATASET_FIX 'color_adv' TRAIN.COLOR_PROFILE $COLOR SOLVER.SEED $SEED \
    OUTPUT_DIR $NAME SOLVER.LOG_PERIOD $LOG 


########## Dino + Animal Parts (Pre-training)
DATASET=Animal_Parts
SEED=1244
MODEL=dinov3_l_parts
TRAIN_step_FN=train_w_parts
CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
    AUG.RE_PROB 0.35 TRAIN_step_FN $TRAIN_step_FN \
    MODEL.NAME $MODEL \
    OUTPUT_DIR $DATASET"_ONLY_IMG" SOLVER.SEED $SEED 
        
        
WT=Dump/Dv3-Parts-1244/dinov3_l_parts_best.pth
CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --eval --resume --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
    AUG.RE_PROB 0.35 TRAIN_step_FN $TRAIN_step_FN \
    MODEL.NAME $MODEL \
    TEST.WEIGHT $WT OUTPUT_DIR $NAME-$SEED/eval SOLVER.SEED $SEED TEST.MODE True 
    





























###############################################################################################
################################ # Training ABLATION ###################################################
##### TRADITIONAL SELF_ATTENTION 
##### Img + COLOR (Extra Token) [Traditional Unified Self-Attention]
SEED=1245
COLOR=5
CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET MODEL.NAME 'eva02_img_extra_token' \
    TRAIN.COLOR_ADV True DATA.DATASET_FIX 'color_adv' TRAIN.COLOR_PROFILE $COLOR SOLVER.SEED $SEED \
    MODEL.UNIFIED_DIST True >> outputs/"$DATASET"-CO-$COLOR-TRAD-SELF-ATTN-$SEED.txt


##### Masked SELF_ATTENTION 
##### Img + COLOR (Extra Token) [Masked Self-Attention]
SEED=1245
COLOR=5
CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET MODEL.NAME 'eva02_img_extra_token' \
    TRAIN.COLOR_ADV True DATA.DATASET_FIX 'color_adv' TRAIN.COLOR_PROFILE $COLOR SOLVER.SEED $SEED \
    MODEL.MASKED_SEP_ATTN True >> outputs/"$DATASET"-CO-$COLOR-MASK-SELF-ATTN-$SEED.txt
    
    

##### FEED COLORS 
##### Img + COLOR (Extra Token) [FEED COLORS]
SEED=1245
COLOR=5
CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET \
    TRAIN.COLOR_ADV True DATA.DATASET_FIX 'color_adv' TRAIN.COLOR_PROFILE $COLOR SOLVER.SEED $SEED \
    MODEL.NAME 'eva02_img_extra_token_feed' MODEL.ATT_AS_INPUT True >> outputs/"$DATASET"-CO-$COLOR-Feed.txt

    
##### GREY
SEED=1245
COLOR=5
CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET \
    SOLVER.SEED $SEED DATA.GREY_SCALE True >> outputs/"$DATASET"_img_GREY-$SEED.txt    



################################ # Testing ###################################################    
# Img STATS GFLOP AND NUMBER OF PARAMS  
CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --config_file $CONFIG DATA.ROOT $ROOT SOLVER.SEED $SEED TEST.MODE True \
    ANALYSIS_STATS True 
    
    
    
    












