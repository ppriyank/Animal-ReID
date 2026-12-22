from yacs.config import CfgNode as CN

# -----------------------------------------------------------------------------
# Convention about Training / Test specific parameters
# -----------------------------------------------------------------------------
# Whenever an argument can be either used for training or for testing, the
# corresponding name will be post-fixed by a _TRAIN for a training parameter,

# -----------------------------------------------------------------------------
# Config definition
# -----------------------------------------------------------------------------

_C = CN()
# -----------------------------------------------------------------------------
# MODEL
# -----------------------------------------------------------------------------
_C.MODEL = CN()
# Using cuda or cpu for training
_C.MODEL.DEVICE = "cuda"
# Name of backbone
_C.MODEL.TYPE = 'eva02_cloth'
# Model name
_C.MODEL.NAME = 'eva02_l_cloth'


# If train loss include center loss, options: 'yes' or 'no'. Loss with center loss has different optimizer configuration
_C.MODEL.IF_WITH_CENTER = 'no'

_C.MODEL.ID_LOSS_TYPE = 'softmax'
_C.MODEL.ID_LOSS_WEIGHT = 1.0
_C.MODEL.TRIPLET_LOSS_WEIGHT = 1.0

_C.MODEL.METRIC_LOSS_TYPE = 'triplet'
# If train with multi-gpu ddp mode, options: 'True', 'False'
_C.MODEL.DIST_TRAIN = True 
# If train with soft triplet loss, options: 'True', 'False'
_C.MODEL.NO_MARGIN = True
# If train with label smooth, options: 'on', 'off'
_C.MODEL.IF_LABELSMOOTH = 'off'
# If train with arcface loss, options: 'True', 'False'
_C.MODEL.COS_LAYER = False
# Dimension of the attribute list
_C.MODEL.META_DIMS = []
_C.MODEL.CLOTH_XISHU = 3
# Add attributes in model, options: 'True', 'False'
_C.MODEL.ADD_META = True
# Mask cloth attributes, options: 'True', 'False'
_C.MODEL.MASK_META = False
# Add cloth embedding only, options: 'True', 'False'
_C.MODEL.CLOTH_ONLY = True 
# ID number of GPU
_C.MODEL.DEVICE_ID = '0'


_C.MODEL.TIM_DIM = 4
_C.MODEL.Joint = None
_C.MODEL.Adapter = None
_C.MODEL.MOTION_LOSS = None 
_C.MODEL.SPATIAL_AVG = None 
_C.MODEL.TEMPORAL_AVG = None 
_C.MODEL.TEMPORAL_AVG = None 
_C.MODEL.PRETRAIN = True   
_C.MODEL.EMBED_DIM = 1024  

_C.MODEL.EXTRA_DIM = 1024  
_C.MODEL.EXTRA_DISENTANGLE = None  
_C.MODEL.CLOTH_EMBED = None  
_C.MODEL.UNIFIED_DIST = None 
_C.MODEL.MASKED_SEP_ATTN = None 
_C.MODEL.ATT_AS_INPUT = None 
_C.MODEL.ATT_DIRECT = None 

_C.MODEL.RETURN_EARLY = None 

# -----------------------------------------------------------------------------
# Train settings
# -----------------------------------------------------------------------------
_C.TRAIN = CN()
_C.TRAIN.START_EPOCH = 1

_C.TRAIN.TRAIN_VIDEO = None
_C.TRAIN.E2E = True 
_C.TRAIN.DEBUG = None 

_C.TRAIN.TEACH1 = None 
_C.TRAIN.DIR_TEACH1 = None
_C.TRAIN.TEACH1_MODEL = None 
_C.TRAIN.TEACH1_MODEL_WT = None 
_C.TRAIN.TEACH_METHOD = None 
_C.TRAIN.TEACH_DATASET_FIX = None 
_C.TRAIN.TEACH1_NUMCLASSES = None 

_C.TRAIN.PAIR_MSE = None
_C.TRAIN.COLOR_ADV = None
_C.TRAIN.COLOR_LOSS = None
_C.TRAIN.POSE_ONLY = None
_C.TRAIN.POSE = None
_C.TRAIN.LAYER_DISESNTANGLE = None

_C.TRAIN.COLOR_PROFILE = None
_C.TRAIN.GENDER = None

_C.TRAIN.HYBRID = None
_C.TRAIN.TEACH1_LOAD_AS_IMG = None 

_C.TRAIN.CONT_ONLY = None
# -----------------------------------------------------------------------------
# Data settings
# -----------------------------------------------------------------------------
_C.DATA = CN()
# Batch size for a single GPU, could be overwritten by command line argument
_C.DATA.BATCH_SIZE = 8
# Dataset name
_C.DATA.DATASET = 'imagenet'
# Input image size
_C.DATA.IMG_HEIGHT = 224
_C.DATA.IMG_WIDTH = 224
# Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.
_C.DATA.PIN_MEMORY = True
# Number of data loading threads
_C.DATA.NUM_WORKERS = 4
# Data root
_C.DATA.ROOT = '../Data'
# Number of instances
_C.DATA.NUM_INSTANCES = 2 #8
# Batch size during testing
_C.DATA.TEST_BATCH = 128
# Data sampling strategy
_C.DATA.SAMPLER = 'softmax_triplet'   # also picks the loss in loss/make_loss.py
# Animal_Parts only: 'softmax_triplet_parts_id' trains with data.samplers.DistributedPartIdentitySampler (every
# batch covers every part in DATA.PARTS) instead of DistributedRandomIdentitySampler. Needs DATA.BATCH_SIZE a
# multiple of DATA.NUM_INSTANCES, with BATCH_SIZE / NUM_INSTANCES >= len(DATA.PARTS) (6 parts, K 4: 24, 28, 32, ...)
_C.DATA.PART_SAMPLER_MIN_PER_PART = 4   # target images per batch showing each part
# Extract data containing attributes during data processing, options: 'True', 'False'
_C.DATA.AUX_INFO = True
# Filename containing attributes
_C.DATA.META_DIR = 'PAR_PETA_105.txt'

_C.DATA.ADD_META = False
_C.DATA.MASK_META = False

_C.DATA.DENNIS_MODE = False

_C.DATA.F8 = None
_C.DATA.DATASET_FIX = None

_C.DATA.SAMPLING_PERCENTAGE = None 
_C.DATA.DATASET_SAMPLING_PERCENTAGE = None 
_C.DATA.RANDOM_FRAMES = None
_C.DATA.GREY_SCALE = None

# -----------------------------------------------------------------------------
# Augmentation settings
# -----------------------------------------------------------------------------
_C.AUG = CN()

# Random crop prob
_C.AUG.RC_PROB = 0.5
# Random erase prob
_C.AUG.RE_PROB = 0.5
# Random flip prob
_C.AUG.RF_PROB = 0.5

_C.AUG.TEMPORAL_SAMPLING_MODE = 'stride'
_C.AUG.SEQ_LEN = 8 
_C.AUG.SAMPLING_STRIDE = 4

# -----------------------------------------------------------------------------
# Testing settings
# -----------------------------------------------------------------------------
_C.TEST = CN()
# Whether to use center crop when testing
_C.TEST.CROP = True

# ---------------------------------------------------------------------------- #
# Solver
# ---------------------------------------------------------------------------- #
_C.SOLVER = CN()
# Name of optimizer
_C.SOLVER.OPTIMIZER_NAME = "SGD"
# Number of max epoches
_C.SOLVER.MAX_EPOCHS = 60
# Base learning rate
_C.SOLVER.BASE_LR = 2e-5
_C.SOLVER.WARMUP_LR = 7.8125e-07
# Whether using larger learning rate for fc layer
_C.SOLVER.LARGE_FC_LR = False
# Factor of learning bias
_C.SOLVER.BIAS_LR_FACTOR = 2
# Factor of learning bias
_C.SOLVER.SEED = 1234
# Momentum
_C.SOLVER.MOMENTUM = 0.9
# Margin of triplet loss
_C.SOLVER.MARGIN = 0.3
# Learning rate of SGD to learn the centers of center loss
_C.SOLVER.CENTER_LR = 0.5
# Balanced weight of center loss
_C.SOLVER.CENTER_LOSS_WEIGHT = 0.0005

# Settings of weight decay
_C.SOLVER.WEIGHT_DECAY = 0.05
_C.SOLVER.WEIGHT_DECAY_BIAS = 0.05
# max global grad norm (after AMP unscale) in train_w_parts; <= 0 disables clipping (norm still logged).
# Off by default: pre-clip norms are ~8-30, so a clip of 1.0 shrank every step 8-30x and the model barely trained
# (with SGD, weight decay is applied after the clip and dominated the update). If spikes need taming, use a
# spike-only value well above the logged mean norm (e.g. 50-100).
_C.SOLVER.CLIP_GRAD = 0.0

# decay rate of learning rate
_C.SOLVER.GAMMA = 0.1
# decay step of learning rate
_C.SOLVER.STEPS = (40, 60)
# warm up factor
_C.SOLVER.WARMUP_FACTOR = 0.01
#  warm up epochs
_C.SOLVER.WARMUP_EPOCHS = 20
# method of warm up, option: 'constant','linear'
_C.SOLVER.WARMUP_METHOD = "linear"

_C.SOLVER.COSINE_MARGIN = 0.5
_C.SOLVER.COSINE_SCALE = 30

# epoch number of saving checkpoints
_C.SOLVER.CHECKPOINT_PERIOD = 60
# iteration of display training log
_C.SOLVER.LOG_PERIOD = 100
# epoch number of validation
_C.SOLVER.EVAL_PERIOD = 1

# ---------------------------------------------------------------------------- #
# TEST
# ---------------------------------------------------------------------------- #

_C.TEST = CN()
# Path to trained model
_C.TEST.WEIGHT = ""
# Whether feature is nomalized before test, if yes, it is equivalent to cosine distance
_C.TEST.FEAT_NORM = 'yes'
# Test using images only
_C.TEST.TYPE = 'image_only'

_C.TEST.MODE= None 
_C.TEST.CONCAT_COLORS= None 
# Part-based matching (DinoV3_Parts_LoRA only): distance = d(cls_q, cls_g) + PART_MATCH_WT * presence-weighted mean over
# parts of d(part_q[p], part_g[p]) (eye to eye, mouth to mouth, ...). Each part is weighted by sigmoid(presence_q) *
# sigmoid(presence_g) (x TRAIN.SELECT_PARTS mask); the weight sum is clamped to >= 1, as in the training feature fusion,
# so the part term fades out when no part is visible in both images. False = the single fused feature (default).
_C.TEST.PART_MATCH = False
_C.TEST.PART_MATCH_WT = 1.0
# Model selection of a part model (dinov3_l_parts) on Animal_Parts: score = (SELECT_PART_WT * mass on part +
# SELECT_REID_WT * ReID metric) / (SELECT_PART_WT + SELECT_REID_WT), ReID = leave-one-out retrieval of the fused feature
# (cls + gated part tokens) on the Animal_Parts test split, metric SELECT_REID_METRIC ('mAP' or 'rank1'). Normalised by
# the weight sum (same ranking as the plain weighted sum) so the score stays in [0, 1] for the early-stop drop rule.
# SELECT_REID_WT 0 = part localisation only (the selection of the earlier part runs).
_C.TEST.SELECT_PART_WT = 1.0
_C.TEST.SELECT_REID_WT = 0.5
_C.TEST.SELECT_REID_METRIC = 'mAP'
# Best-checkpoint selection / early stopping on the ANIMAL_MODE ReID validation split (processor.evaluate_fn):
# score = (w_rank1 * Rank-1 + w_mAP * mAP + w_mINP * mINP) / sum(w), returned (and logged) in the Rank-1 slot.
# [] (default) = per-dataset weights from SELECT_WEIGHTS_BY_DATASET below, Rank-1 only [1, 0, 0] for other datasets
# (e.g. Dog). An explicit list (e.g. TEST.SELECT_WEIGHTS [1.0,0.5,0.5]) overrides the table for every dataset.
_C.TEST.SELECT_WEIGHTS = []
# [w_rank1, w_mAP, w_mINP] per DATA.DATASET, chosen from the per-epoch validation curves of the ucf_output logs:
# mINP only for Amur-Tigers (val Rank-1 saturated); mAP + mINP for Pigeons (val Rank-1 = 100%);
# mAP-weighted Rank-1/mAP/mINP elsewhere, incl. SealID_full (most robust epoch choice; val mINP predicts test poorly on
# SealID_full, val Rank-1 is the best test predictor on GZCD/ELPephants).
SELECT_WEIGHTS_BY_DATASET = {
    'Amur-Tigers': [0.0, 0.0, 1.0], 'SealID_full': [0.5, 1.0, 0.5],
    'Pigeons': [0.0, 1.0, 1.0],
    'iPanda-50': [0.5, 1.0, 0.5], 'GZCD': [0.5, 1.0, 0.5], 'Shark-Whale': [0.5, 1.0, 0.5], 'ELPephants': [0.5, 1.0, 0.5],
}
# ---------------------------------------------------------------------------- #
# Misc options
# ---------------------------------------------------------------------------- #
# Path to checkpoint and saved log of trained model
_C.OUTPUT_DIR = ""
_C.TENSORBOARD = None
_C.TAG = None
_C.TRAIN_DUMP = None
_C.GRAD_CAM = None
_C.ANALYSIS_STATS = None
_C.AUX_DUMP = None
_C.TRAIN_step_FN = None
_C.ANIMAL_MODE = None
_C.DATA.TIGHT_CROP = None
_C.MODEL.LORA = None
# LoRA (DinoV3_Parts_LoRA): rank per adapted matrix, alpha (update scaled by alpha / rank), dropout on the LoRA input,
# and LORA_MLP: also adapt the block MLP linears (fc1 / fc2), for the ablation (default: attention qkv + proj only)
_C.MODEL.LORA_RANK = 8
_C.MODEL.LORA_ALPHA = 16
_C.MODEL.LORA_DROPOUT = 0.0
_C.MODEL.LORA_MLP = False
# LoRA: also train every LayerNorm (block norm1 / norm2 too, not only the final norm / fc_norm)
_C.MODEL.LORA_TRAIN_NORMS = False
# Stage-2 init from a LoRA checkpoint (train.py --resume, TEST.WEIGHT): True = merge the checkpoint's LoRA into its
# frozen weights (W + alpha / r * B @ A) before loading, so stage 2 starts from the same function with a FRESH LoRA
# (B = 0) instead of continuing the stage-1 adapter. LayerNorms, cls / register / part tokens are loaded as they are.
# Training only (ignored with --eval: a trained stage-2 checkpoint is loaded as is). LORA_MERGE_ALPHA: the LORA_ALPHA
# the checkpoint was trained with (0 = MODEL.LORA_ALPHA); r is read from the checkpoint, so LORA_RANK may differ.
_C.MODEL.LORA_MERGE_INIT = False
_C.MODEL.LORA_MERGE_ALPHA = 0.0
# dinov3_l_parts part pretraining (Animal_Parts, train_w_parts) without overwriting the DINOv3 features: the backbone
# weights stay frozen; trained are LoRA on attention qkv / proj AND the MLP fc1 / fc2 (LORA_RANK / LORA_ALPHA), every
# LayerNorm, cls / register tokens, the part tokens, part presence classifiers, part scores and the head
# (= LoRA+MLP+Norm + the part parameters). Pass it to the stage-1 EVAL too (the checkpoint has LoRA weights); the ReID
# fine-tuning (MODEL.LORA) must use the same LORA_RANK with LORA_MLP True to load them.
_C.MODEL.PARTS_PEFT = False


_C.DATA.PARTS = ["Eyes", "Mouth", "Ear", "Tail", "Legs", "Wings"]
# optional per-shape heatmap sigmas (Datasets/Animal_Parts/part_sigma.json from Datasets/Animal_Parts/
# make_part_targets.py, rule Datasets/Animal_Parts/adaptive_sigma.py RECOMMENDED); "" = sigma_frac *
# animal extent * Animal_Parts.PART_RADIUS
_C.DATA.PART_SIGMA_FILE = ""
# optional zoom on the animal (Animal_Parts, ImageDataset_Parts.crop_to_parts) before the transform: square crop around
# all annotated keypoints, grown by PART_CROP of the keypoint box side on each side (0 = off: whole image), at least
# PART_CROP_MIN * the image's shorter side; in train applied with probability PART_CROP_PROB, in eval always.
# With PART_SIGMA_FILE the adaptive sigmas of a cropped image are recomputed (same rule) on the crop.
_C.DATA.PART_CROP = 0.0
_C.DATA.PART_CROP_MIN = 0.0
_C.DATA.PART_CROP_PROB = 1.0
# train_w_parts: weights of the part attention vs heatmap losses (loss/custom_loss.py)
_C.TRAIN.PART_KL_WT = 1.0     # Part_KL_Loss
_C.TRAIN.PART_FOCAL_WT = 1.0  # Part_Focal_Loss
_C.TRAIN.PART_DIV_WT = 1.0  # Part_Divergence Loss
_C.TRAIN.PART_DRAIN_WT = 1.0     # Part_Drain_Loss: visible part's attention leaking to cls / register tokens
_C.TRAIN.PART_PRESENCE_WT = 1.0  # BCE of the per-part presence classifiers (DinoV3_Parts) vs heatmap_exists
_C.TRAIN.PART_DRAIN_MASS = 0.5   # no drain penalty while at least this share of attention is on the patches
_C.MODEL.TOP_K = 1  


_C.TRAIN.JS_DIV = False  
_C.TRAIN.JS_KL_GRAD = 0.1  # JS_DIV only: adds 0.1 * grad KL so a saturated JS (map off the heatmap) still learns; 0 = plain JS
_C.TRAIN.PART_KL_SMOOTH = 0.2
# learnable per-part score (DinoV3_Parts.Parts_score) weighting Part_KL / Part_Focal per part:
# weight = (1 - sigmoid(score))^GAMMA, score trained towards the part's batch mass on part; better localised -> lower weight
_C.TRAIN.PART_SCORE_WT = 1.0     # weight of the score's own BCE loss; 0 = off (equal part weights)
_C.TRAIN.PART_SCORE_GAMMA = 2.0  # sharpness of the weighting; 0 = equal weights (score still trained)
_C.TRAIN.PART_SCORE_LR = 1e-2    # constant Adam lr of Parts_score (own optimizer, not grad-clipped)
_C.TRAIN.SELECT_PARTS = None 

_C.MODEL.PARTS_NMS = None 
_C.MODEL.PARTS_NO_CLS = None 

# ---- Stage-2 ReID fine-tuning of a MODEL.PARTS_PEFT checkpoint (MODEL.NAME dinov3_l_parts, TEST.WEIGHT = stage-1
# checkpoint, --resume --no-head, LORA_RANK / LORA_MLP True as in stage 1) ----
# PARTS_FREEZE: DinoV3_Parts_LoRA_Freeze, a plain DinoV3_Parts (no LoRA layers). Needs LORA_MERGE_INIT True for
# training: the stage-1 LoRA (alpha LORA_MERGE_ALPHA or LORA_ALPHA) is folded into the weights at load. Frozen: the
# merged weights, block LayerNorms, part tokens, presence classifiers. Trained: the cls token (= ReID token), the final
# norm, one identity-initialised residual projection (x + Wx + b) for cls and one per body part, and the ID head.
_C.MODEL.PARTS_FREEZE = False
# FREEZE_TRAIN_REG (PARTS_FREEZE only): also train the register tokens.
_C.MODEL.FREEZE_TRAIN_REG = False
# FREEZE_CLS_MASK (PARTS_FREEZE only): masked self-attention, the patch tokens attend to the patches, registers and
# part tokens (not to cls; with FREEZE_TRAIN_REG not to the registers either); cls still attends to every token.
_C.MODEL.FREEZE_CLS_MASK = False
