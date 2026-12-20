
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






###################### EVAL 
EVAL() {
    local NAME=$1
    local VAR=$2

    ### Eval 
    WT=Dump/$NAME-$SEED/"$MODEL"_best.pth   # training saves to Dump/<OUTPUT_DIR>     
    CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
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
    CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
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
    local items=("iPanda-50" "Amur-Tigers" "GZCD" "SealID_full" "Shark-Whale" "Pigeons" "Dog")
    for DATASET in "${items[@]}"; do
        echo "$DATASET"

        WT=Dump/$NAME-$SEED/"$MODEL"_best.pth   # training saves to Dump/<OUTPUT_DIR>     
        CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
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

    local LORA_ARGS="SOLVER.OPTIMIZER_NAME AdamW SOLVER.BASE_LR 1e-4 SOLVER.WARMUP_LR 1e-6 SOLVER.WARMUP_EPOCHS 2 \
        SOLVER.WEIGHT_DECAY 0.01 SOLVER.WEIGHT_DECAY_BIAS 0.0 SOLVER.BIAS_LR_FACTOR 1 \
        MODEL.LORA_RANK 8 MODEL.LORA_ALPHA 16"
    
    local DATASET NAME_LOCAL   # keep the global DATASET (Animal_Parts) for later EVAL / TRAIN calls
    
    for DATASET in "${items[@]}"; do
        echo "$DATASET"
        NAME_LOCAL="$NAME"-LoRA-$ADD_NAME-$DATASET-$SEED

        BASE_WT=Dump/$NAME-$SEED/"$MODEL"_best.pth   
        CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train.py --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            MODEL.NAME $MODEL MODEL.LORA True TEST.WEIGHT $BASE_WT $LORA_ARGS $VAR TRAIN.SELECT_PARTS "$SPECIFIC_PARTS" \
            OUTPUT_DIR $NAME_LOCAL SOLVER.SEED $SEED >> ucf_output/$NAME_LOCAL.txt    

        echo -e '\n\n' + "*"{,,,,,,,,,,,,,,,,} >> ucf_output/$NAME_LOCAL.txt
        WT=Dump/$NAME_LOCAL/"$MODEL"_best.pth
        CUDA_VISIBLE_DEVICES=0,1 python -W ignore -m torch.distributed.launch --nproc_per_node=$NUM_GPU --master_port $PORT \
            train.py --eval --resume --no-head --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
            MODEL.NAME $MODEL MODEL.LORA True $LORA_ARGS $VAR TRAIN.SELECT_PARTS "$SPECIFIC_PARTS" \
            TEST.WEIGHT $WT OUTPUT_DIR $NAME_LOCAL/eval SOLVER.SEED $SEED TEST.MODE True >> ucf_output/$NAME_LOCAL.txt   
    done
}

TRAIN_LORA() {
    local NAME=$1
    local VAR=$2
    local ADD_NAME=$3
    
    # args: NAME VAR ADD_NAME PARTS(list literal) DATASET...   (quoted so empty / multi-word VAR stays one arg)
    TRAIN_PARTS_LORA "$NAME" "$VAR" "$ADD_NAME" "['Eyes','Mouth','Ear','Tail','Legs']"   "iPanda-50" "Amur-Tigers" "GZCD"
    TRAIN_PARTS_LORA "$NAME" "$VAR" "$ADD_NAME" "['Eyes','Mouth']"                       "SealID_full" "Shark-Whale"
    TRAIN_PARTS_LORA "$NAME" "$VAR" "$ADD_NAME" "['Eyes','Mouth','Tail','Legs','Wings']" "Pigeons"
}




######### vanilla
NAME=Dv3-Parts 
TRAIN $NAME "" 
EVAL $NAME 
TRAIN_LORA $NAME "" 


######### no KL loss    
NAME=Dv3-Parts-NoKL
TRAIN $NAME "TRAIN.PART_KL_WT 0.0 " 
EVAL $NAME 

######### last 6 layers of mean attention 
NAME=Dv3-Parts-6
TRAIN $NAME "MODEL.TOP_K 6 " 
EVAL $NAME "MODEL.TOP_K 6 "

######### no Focal Loss 
NAME=Dv3-Parts-NoFocal
TRAIN $NAME "TRAIN.PART_FOCAL_WT 0.0 " 
EVAL $NAME 
           
######### last 3 layers of mean attention 
NAME=Dv3-Parts-3
TRAIN $NAME "MODEL.TOP_K 3 "
EVAL $NAME "MODEL.TOP_K 3 "
        
######### JS Div loss
NAME=Dv3-Parts-JS
TRAIN $NAME "TRAIN.JS_DIV True " 
EVAL $NAME 

######### no diverse loss    
NAME=Dv3-Parts-NoDiv
TRAIN $NAME "TRAIN.PART_DIV_WT 0.0"
EVAL $NAME

######### no drain loss    
NAME=Dv3-Parts-NoDrain
TRAIN $NAME "TRAIN.PART_DRAIN_WT 0.0"
EVAL $NAME


######### No CE 
NAME=Dv3-Parts-NoCE 
TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 " 
EVAL $NAME 
TRAIN_LORA $NAME "" 


######## Sampling 
NAME=Dv3-Parts-Sampled 
TRAIN $NAME "DATA.SAMPLER softmax_triplet_parts_id " 
EVAL $NAME
TRAIN_LORA $NAME "" 
TRAIN_LORA $NAME "MODEL.LORA_MLP True" "MLP+"
TRAIN_LORA $NAME "MODEL.LORA_TRAIN_NORMS True" "Norm+"

######## no parts score     
NAME=Dv3-Parts-No_PtScore
TRAIN $NAME "TRAIN.PART_SCORE_WT 0.0"
EVAL $NAME
TRAIN_LORA $NAME "" 
TRAIN_LORA $NAME "MODEL.LORA_MLP True" "MLP+"
TRAIN_LORA $NAME "MODEL.LORA_TRAIN_NORMS True" "Norm+"

######### no parts score + Sampling     
NAME=Dv3-Parts-No_PtScore_Sampled
TRAIN $NAME "DATA.SAMPLER softmax_triplet_parts_id TRAIN.PART_SCORE_WT 0.0 "
EVAL $NAME
TRAIN_LORA $NAME "" 
TRAIN_LORA $NAME "MODEL.LORA_MLP True" "MLP+"
TRAIN_LORA $NAME "MODEL.LORA_TRAIN_NORMS True" "Norm+"



######### No Smoothing
NAME=Dv3-Parts-NoSmo 
TRAIN $NAME "TRAIN.PART_KL_SMOOTH 0.0 "
EVAL $NAME 
TRAIN_LORA $NAME "" 
TRAIN_LORA $NAME "MODEL.LORA_MLP True" "MLP+"
TRAIN_LORA $NAME "MODEL.LORA_TRAIN_NORMS True" "Norm+"

# ######### no parts score + Sampling     
NAME=Dv3-Parts-No_PtScore_Smooth_CE_Sampled
TRAIN $NAME "DATA.SAMPLER softmax_triplet_parts_id TRAIN.PART_SCORE_WT 0.0 TRAIN.PART_KL_SMOOTH 0.0 MODEL.ID_LOSS_WEIGHT 0.0 "
EVAL $NAME

# ######### No CE - No smooth - very small Diversity loss
NAME=Dv3-Parts-No-CE_Smo_Div
TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 TRAIN.PART_DIV_WT 0.1 "
EVAL $NAME 
TRAIN_LORA $NAME ""

######### No CE - No smooth 
NAME=Dv3-Parts-No-CE_Smo
TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 "
EVAL $NAME 

######### No Smoothing
NAME=Dv3-Parts-NoSmo 
TRAIN $NAME "TRAIN.PART_KL_SMOOTH 0.0 "
EVAL $NAME 
TRAIN_LORA $NAME "" 
TRAIN_LORA $NAME "MODEL.LORA_MLP True" "MLP+"
TRAIN_LORA $NAME "MODEL.LORA_TRAIN_NORMS True" "Norm+"

# ######### No CE - No smooth - very small Diversity loss
NAME=Dv3-Parts-No-CE_Smo_Div
TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 TRAIN.PART_DIV_WT 0.1 "
EVAL $NAME 
TRAIN_LORA $NAME ""




######### vanilla + Crop + Sgima
NAME=Dv3-Parts-AdaSigma-Crop 
TRAIN $NAME "DATA.PART_SIGMA_FILE $SIGMA $CROP"
EVAL $NAME "DATA.PART_SIGMA_FILE $SIGMA $CROP"

######## Sampling + Crop + Sgima
NAME=Dv3-Parts-Sampled-AdaSigma-Crop  
TRAIN $NAME "DATA.SAMPLER softmax_triplet_parts_id DATA.PART_SIGMA_FILE $SIGMA $CROP" 
EVAL $NAME "DATA.PART_SIGMA_FILE $SIGMA $CROP"

######## no parts score + Crop + Sigma     
NAME=Dv3-Parts-No_PtScore-AdaSigma-Crop 
TRAIN $NAME "TRAIN.PART_SCORE_WT 0.0 DATA.PART_SIGMA_FILE $SIGMA $CROP"
EVAL $NAME "DATA.PART_SIGMA_FILE $SIGMA $CROP"

######### No Smoothing + Crop + Sigma 
NAME=Dv3-Parts-NoSmo-AdaSigma-Crop 
TRAIN $NAME "TRAIN.PART_KL_SMOOTH 0.0 DATA.PART_SIGMA_FILE $SIGMA $CROP"
EVAL $NAME "DATA.PART_SIGMA_FILE $SIGMA $CROP"

######### no parts score + Sampling + Crop + Sigma          
NAME=Dv3-Parts-No_PtScore_Sampled-AdaSigma-Crop 
TRAIN $NAME "DATA.SAMPLER softmax_triplet_parts_id TRAIN.PART_SCORE_WT 0.0 DATA.PART_SIGMA_FILE $SIGMA $CROP"
EVAL $NAME "DATA.PART_SIGMA_FILE $SIGMA $CROP"




NAME=Dv3-Pts-No-CE_Smo-No_PtSc_Samp-Sigma-Crop
TRAIN $NAME "DATA.SAMPLER softmax_triplet_parts_id TRAIN.PART_SCORE_WT 0.0 TRAIN.PART_KL_SMOOTH 0.0 MODEL.ID_LOSS_WEIGHT 0.0 DATA.PART_SIGMA_FILE $SIGMA $CROP"
EVAL $NAME "DATA.PART_SIGMA_FILE $SIGMA $CROP"
REID_VIZ $NAME 
TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
TRAIN_LORA $NAME "MODEL.LORA_MLP True" "MLP+"




# ######### No CE - No smooth 
NAME=Dv3-Pts-No-CE_Smo
TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 "
EVAL $NAME 
REID_VIZ $NAME 
TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
TRAIN_LORA $NAME "MODEL.LORA_MLP True" "MLP+"

NAME=Dv3-Pts-No-CE_Smo-Crop
TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 $CROP"
EVAL $NAME "$CROP"
REID_VIZ $NAME 
TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
TRAIN_LORA $NAME "MODEL.LORA_MLP True" "MLP+"

NAME=Dv3-Pts-No-CE_Smo-Sigma
TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 DATA.PART_SIGMA_FILE $SIGMA"
EVAL $NAME "DATA.PART_SIGMA_FILE $SIGMA"
REID_VIZ $NAME 
TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
TRAIN_LORA $NAME "MODEL.LORA_MLP True" "MLP+"


NAME=Dv3-Pts-No-CE_Smo-Sigma-Crop
TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 DATA.PART_SIGMA_FILE $SIGMA $CROP"
EVAL $NAME "DATA.PART_SIGMA_FILE $SIGMA $CROP"
REID_VIZ $NAME 
TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
TRAIN_LORA $NAME "MODEL.LORA_MLP True" "MLP+"





# ######### no parts score + Sampling     
NAME=Dv3-Pts-No-CE_Smo-No_PtSc_Samp
TRAIN $NAME "DATA.SAMPLER softmax_triplet_parts_id TRAIN.PART_SCORE_WT 0.0 TRAIN.PART_KL_SMOOTH 0.0 MODEL.ID_LOSS_WEIGHT 0.0 "
EVAL $NAME
REID_VIZ $NAME 
TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
TRAIN_LORA $NAME "MODEL.LORA_MLP True" "MLP+"


NAME=Dv3-Pts-No-CE_Smo-No_PtSc_Samp-Crop
TRAIN $NAME "DATA.SAMPLER softmax_triplet_parts_id TRAIN.PART_SCORE_WT 0.0 TRAIN.PART_KL_SMOOTH 0.0 MODEL.ID_LOSS_WEIGHT 0.0 $CROP"
EVAL $NAME "$CROP"
REID_VIZ $NAME 
TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
TRAIN_LORA $NAME "MODEL.LORA_MLP True" "MLP+"


NAME=Dv3-Pts-No-CE_Smo-No_PtSc_Samp-Sigma
TRAIN $NAME "DATA.SAMPLER softmax_triplet_parts_id TRAIN.PART_SCORE_WT 0.0 TRAIN.PART_KL_SMOOTH 0.0 MODEL.ID_LOSS_WEIGHT 0.0 DATA.PART_SIGMA_FILE $SIGMA"
EVAL $NAME "DATA.PART_SIGMA_FILE $SIGMA"
REID_VIZ $NAME 
TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"
TRAIN_LORA $NAME "MODEL.LORA_MLP True" "MLP+"




# # ######### No CE + No Smooth + NMS 
NAME=Dv3-Pts-No-CE_Smo-Crop+NMS 
TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 MODEL.PARTS_NMS True $CROP"
EVAL $NAME "$CROP"
REID_VIZ $NAME 
# TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"



# ######### No CE + No Smooth + NO CLS / REGISTER
NAME=Dv3-Pts-No-CE_Smo-Crop+NoCls+NoReg 
TRAIN $NAME "MODEL.ID_LOSS_WEIGHT 0.0 TRAIN.PART_KL_SMOOTH 0.0 MODEL.PARTS_NO_CLS True TRAIN.PART_DRAIN_WT 0.0 $CROP"
EVAL $NAME "$CROP"
REID_VIZ $NAME 
TRAIN_LORA $NAME "MODEL.LORA_MLP True MODEL.LORA_TRAIN_NORMS True" "MLP+Norm"


