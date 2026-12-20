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
    









########## Dino + Animal Parts (Pre-training)
GPUS=0
SEED=1244
DATASET=iPanda-50
MODEL=dinov3_l_parts
SIGMA=~/Animal-ReID/Datasets/Animal_Parts/part_sigma.json
CROP="DATA.PART_CROP 0.5 DATA.PART_CROP_MIN 0.0 DATA.PART_CROP_PROB 0.8"
LORA_ARGS="SOLVER.OPTIMIZER_NAME AdamW SOLVER.BASE_LR 1e-4 SOLVER.WARMUP_LR 1e-6 SOLVER.WARMUP_EPOCHS 2 \
    SOLVER.WEIGHT_DECAY 0.01 SOLVER.WEIGHT_DECAY_BIAS 0.0 SOLVER.BIAS_LR_FACTOR 1 \
    MODEL.LORA_RANK 8 MODEL.LORA_ALPHA 16"
SPECIFIC_PARTS="['Eyes','Mouth','Ear','Tail','Legs']"

NAME=Dv3-Pts-No-CE_Smo
ADD_NAME=MLP+Norm
VAR="MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True"


NAME_LOCAL="$NAME"-LoRA-$ADD_NAME-$DATASET-$SEED
WT=Dump/$NAME_LOCAL/"$MODEL"_best.pth
ls $WT
CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
    MODEL.NAME $MODEL MODEL.LORA True $LORA_ARGS $VAR TRAIN.SELECT_PARTS "$SPECIFIC_PARTS" \
    TEST.WEIGHT $WT OUTPUT_DIR $NAME_LOCAL/eval SOLVER.SEED $SEED TEST.MODE True 
    
    
# => Leave-one-out evaluation over 2557 test features                                                                                                                                                                                         
# => Computed DistMat with euclidean_distance (2557, 2557)                                                                                                                                                                                    
# EVA-attribure: Results : iPanda-50            ---------------------------------------------------                                                                                                                                           
# EVA-attribure: top1:91.1%       |       top5:97.8%      |       top10:99.1%     |       top20:99.4%                                                                                                                                         
# EVA-attribure: mAP:41.7%                                                                                                                                                                                                                    
# EVA-attribure: mINP: 11.0%                                                                                                                                                                                                                  
# EVA-attribure: ------------------------------------------------------------------------------------                                                                                                                                         
# EVA-attribure: Validation Results - Epoch: -1                                                                                                                                                                                               
# EVA-attribure.train: ==> EVAL: Rank-1 91.1%, Map 41.7% achieved     



NAME_LOCAL="$NAME"-LoRA-$ADD_NAME-$DATASET-$SEED
WT=Dump/$NAME_LOCAL/"$MODEL"_best.pth
ls $WT
CUDA_VISIBLE_DEVICES=$GPUS python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
    train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
    MODEL.NAME $MODEL MODEL.LORA True $LORA_ARGS $VAR TRAIN.SELECT_PARTS "$SPECIFIC_PARTS" \
    TEST.WEIGHT $WT OUTPUT_DIR $NAME_LOCAL/eval SOLVER.SEED $SEED TEST.MODE True TEST.PART_MATCH True TEST.PART_MATCH_WT 1.0
    

# EVA-attribure: Results : iPanda-50            ---------------------------------------------------
# EVA-attribure: top1:91.2%       |       top5:98.0%      |       top10:99.1%     |       top20:99.6%
# EVA-attribure: mAP:41.7%
# EVA-attribure: mINP: 11.3%
# EVA-attribure: ------------------------------------------------------------------------------------




    
    
    






ICCV-CSCI-Person-ReID/Dump/Dv3-Pts-No-CE_Smo-Crop-LoRA-MLP+Norm-iPanda-50-1244
ICCV-CSCI-Person-ReID/Dump/Dv3-Pts-No-CE_Smo-LoRA-MLP+-iPanda-50-1244
ICCV-CSCI-Person-ReID/Dump/Dv3-Pts-No-CE_Smo-LoRA-MLP+Norm-iPanda-50-1244
ICCV-CSCI-Person-ReID/Dump/Dv3-Pts-No-CE_Smo-No_PtSc_Samp-LoRA-MLP+Norm-iPanda-50-1244
ICCV-CSCI-Person-ReID/Dump/Dv3-Pts-No-CE_Smo-No_PtSc_Samp-Sigma-LoRA-MLP+Norm-iPanda-50-1244























