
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
        train.py --eval --resume --config_file $CONFIG DATA.ROOT $ROOT DATA.DATASET $DATASET ANIMAL_MODE True \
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
