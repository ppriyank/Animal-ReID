import torch.nn.functional as F
from .softmax_loss import CrossEntropyLabelSmooth, LabelSmoothingCrossEntropy
from .triplet_loss import TripletLoss
from .center_loss import CenterLoss
import torch.nn as nn
import torch




def make_loss(cfg, num_classes):    # modified by gu
    sampler = cfg.DATALOADER.SAMPLER
    feat_dim = 2048
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)  # center loss
    l1loss = torch.nn.SmoothL1Loss()

    if 'triplet' in cfg.MODEL.METRIC_LOSS_TYPE:
        if cfg.MODEL.NO_MARGIN:
            triplet = TripletLoss()
            print("using soft triplet loss for training")
        else:
            triplet = TripletLoss(cfg.SOLVER.MARGIN)  # triplet loss
            print("using triplet loss with margin:{}".format(cfg.SOLVER.MARGIN))
    else:
        print('expected METRIC_LOSS_TYPE should be triplet'
              'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))

    if cfg.MODEL.IF_LABELSMOOTH == 'on':
        xent = CrossEntropyLabelSmooth(num_classes=num_classes)
        print("label smooth on, numclasses:", num_classes)

    if sampler == 'softmax':
        def loss_func(score, feat, target):
            return F.cross_entropy(score, target)

    elif cfg.DATALOADER.SAMPLER == 'softmax_triplet':
        def loss_func(score, feat, target):
            if cfg.MODEL.METRIC_LOSS_TYPE == 'triplet':
                # label smoothing only changes the ID-loss function; the AdaFreq structure is the same.
                # AdaFreq (training) returns score = [cls_score (c_o), cls_score_1 (c_h)] and
                # feat = [global_feat (c_o), high_feat (c_h), ori_part (B,Z+1,D), high_feat_1 (B,Z+1,D)].
                id_loss_fn = xent if cfg.MODEL.IF_LABELSMOOTH == 'on' else F.cross_entropy

                if isinstance(score, list):
                    # Paper Eq. 7: L_ID(c_o) + L_ID(c_h), equal weights
                    ID_LOSS = id_loss_fn(score[0], target) + id_loss_fn(score[1], target)
                else:
                    ID_LOSS = id_loss_fn(score, target)

                if isinstance(feat, list):
                    # Feature Equilibrium Loss (Eq. 8-9): smooth L1 between original and high-frequency
                    # patch tokens at the selected positions (CLS excluded), mean over tokens, sum over batch
                    L_F = F.smooth_l1_loss(feat[2][:, 1:], feat[3][:, 1:], reduction='none').mean(-1).mean(-1).sum()
                    # Paper Eq. 7 + Eq. 10: L_tri(c_o) + L_tri(c_h) + lambda * L_F, lambda = 0.1
                    TRI_LOSS = triplet(feat[0], target)[0] + triplet(feat[1], target)[0] + 0.1 * L_F
                else:
                    TRI_LOSS = triplet(feat, target)[0]

                return cfg.MODEL.ID_LOSS_WEIGHT * ID_LOSS + cfg.MODEL.TRIPLET_LOSS_WEIGHT * TRI_LOSS
            else:
                print('expected METRIC_LOSS_TYPE should be triplet'
                      'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))

    else:
        print('expected sampler should be softmax, triplet, softmax_triplet or softmax_triplet_center'
              'but got {}'.format(cfg.DATALOADER.SAMPLER))
    return loss_func, center_criterion
