# cd ~/Animal_ReID/AdaFreq
# python -m pip install -r requirements.txt
# python -m pip install bytecode


# https://arxiv.org/pdf/2410.06977

conda activate pathak
cd ~/Animal-ReID/AdaFreq/

ROOT=/data/priyank/synthetic/Animals
DATASET='iPanda-50'
VIT=/home/priyank/Animal-ReID/jx_vit_base_p16_384-83fb41ba.pth
NAME=AdaFreq_$DATASET
mkdir -p log/$NAME

# train
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1  --master_port 51119 \
   --use_env train.py --config_file configs/ATRW/vit_transreid_stride.yml \
   MODEL.DIST_TRAIN True DATASETS.NAMES $DATASET DATASETS.ROOT_DIR $ROOT ANIMAL_MODE True \
   MODEL.JPM True MODEL.PRETRAIN_PATH $VIT OUTPUT_DIR log/$NAME > log/$NAME/train.txt 2>&1


# test
python ./Adafreq/test.py --config_file ./Adafreq/configs/ATRW/vit_transreid_stride.yml MODEL.DEVICE_ID "('2')"












