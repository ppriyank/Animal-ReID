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
    
########## Dino 
SEED=1244
CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
    MODEL.NAME 'dinov3_l_cloth' MODEL.LORA True \
    OUTPUT_DIR $DATASET"_ONLY_IMG" SOLVER.SEED $SEED 

    
    
     

# MODEL.NAME 'eva02_img_extra_token' \    
# MODEL.UNIFIED_DIST True
    
########## EVAL
WT=Weights/eva02_l_cloth_best.pth
COLOR=44
CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
    DATA.TEST_BATCH 10 \
    TEST.WEIGHT $WT SOLVER.SEED $SEED TEST.MODE True \
    MODEL.NAME 'eva02_img_extra_token' TRAIN.COLOR_PROFILE $COLOR  
# EVA-attribure: Results ---------------------------------------------------
# EVA-attribure: top1:75.4%       |       top5:89.3%      |       top10:94.4%     |       top20:97.1%
# EVA-attribure: mAP:26.6%
# EVA-attribure: mINP: 8.2%
# EVA-attribure: -----------------------------------------------------------
# 51.5 87.4 14.4
 
 
 
 
 
 


rsync -r /data/priyank/synthetic/Animals/* ucf0:/home/c3-0/datasets/Animals_ReID/















# #### COLOR
SEED=1234
CUDA_VISIBLE_DEVICES=1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET MODEL.NAME 'eva02_img_extra_token' \
    TRAIN.COLOR_ADV True DATA.DATASET_FIX 'color_adv' TRAIN.COLOR_PROFILE $COLOR SOLVER.SEED $SEED \
    OUTPUT_DIR $DATASET+"_Co-$COLOR" >> outputs/"$DATASET"-CO-$COLOR-UCF2-RUN-$SEED-FINAL.txt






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
    
    
    
    












