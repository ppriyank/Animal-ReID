"""Localize, then zoom in: a light ReID model (~6M parameters) built like TransReID's JPM model
(TransReID/model/make_model.py, build_transformer_local), with the teacher's P part crops as its local branches.

A frozen part-pretrained teacher cuts the crops on the fly, in training and at test time (train_distill.py TeacherViews,
DATA.ZOOM_ONLINE): every image arrives as 1 + P views, view 0 the whole image and views 1..P the part crops
(P = TRAIN.SELECT_PARTS parts, all 6 by default: Eyes, Mouth, Ear, Tail, Legs, Wings).

    base: the timm ViT without its last block          every view          -> tokens
    b1:   copy of the last block + final norm           the whole image    -> global feature (cls token)
    b2:   another copy, shared by the crops             each part crop     -> one local feature (cls token)
    every feature: its own bottleneck (TransReID's BNNeck, LayerNorm or BatchNorm) + ID classifier

    train: [1 + P logits], [1 + P features], global first. loss/make_loss.py takes, as TransReID,
           0.5 * loss(global) + 0.5 * mean over the crops of loss(crop), for both the ID and the triplet loss.
    test:  concat [global, crop_1 / P, ..., crop_P / P], (B, (1 + P) * D), before or after the bottlenecks.

With no crops (MODEL.ZOOM_PARTS False) it is TransReID's global-only model (build_transformer).
"""
import copy

import timm
import torch
import torch.nn as nn



def part_names(cfg):
    """Parts of the zoom student (one crop each) and of part erasing: DATA.PARTS (de-duplicated, in order) filtered by
    TRAIN.SELECT_PARTS, the same list processor.evaluator_gen uses for TEST.PART_MATCH."""
    parts = list(dict.fromkeys(cfg.DATA.PARTS))
    if cfg.TRAIN.SELECT_PARTS:
        parts = [p for p in parts if p in cfg.TRAIN.SELECT_PARTS]
    return parts


def make_bottleneck(dim, norm):
    """TransReID's BNNeck, its shift frozen at 0; norm 'batchnorm' (as TransReID) or 'layernorm'."""
    bottleneck = nn.LayerNorm(dim) if norm == 'layernorm' else nn.BatchNorm1d(dim)
    bottleneck.bias.requires_grad_(False)
    return bottleneck


def make_classifier(dim, num_classes):
    """TransReID's ID classifier: no bias, weights ~ N(0, 0.001)."""
    classifier = nn.Linear(dim, num_classes, bias=False)
    nn.init.normal_(classifier.weight, std=0.001)
    return classifier


class ZoomReID(nn.Module):
    """Args:
        num_classes: number of training identities (the output size of every ID classifier).
        num_crops:   P, part crops per image; 0 = the whole image only.
        backbone:    timm ViT with a cls token (vit_tiny_patch16_224: 5.5M parameters, D = 192).
        pretrained:  start from the timm (ImageNet) weights.
        neck:        bottleneck norm, 'layernorm' or 'batchnorm' (TransReID).
        neck_feat:   test features from 'before' or 'after' the bottlenecks (TransReID's TEST.NECK_FEAT).
    """

    def __init__(self, num_classes, num_crops=6, backbone='vit_tiny_patch16_224.augreg_in21k_ft_in1k',
                 pretrained=True, neck='layernorm', neck_feat='before'):
        super().__init__()
        assert neck in ('layernorm', 'batchnorm'), f"neck must be 'layernorm' or 'batchnorm', got {neck!r}"
        assert neck_feat in ('before', 'after'), f"neck_feat must be 'before' or 'after', got {neck_feat!r}"
        self.num_crops = num_crops
        self.neck_feat = neck_feat

        vit = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        assert getattr(vit, 'cls_token', None) is not None, f"{backbone}: zoom_reid needs a timm ViT with a cls token"
        last_block = nn.Sequential(vit.blocks[-1], vit.norm)
        self.b1 = copy.deepcopy(last_block)                                   # whole image
        self.b2 = copy.deepcopy(last_block) if num_crops else None            # part crops (shared)
        vit.blocks, vit.norm = vit.blocks[:-1], nn.Identity()
        self.base = vit                                                       # every block but the last
        dim = vit.num_features

        self.bottlenecks = nn.ModuleList([make_bottleneck(dim, neck) for _ in range(1 + num_crops)])
        self.classifiers = nn.ModuleList([make_classifier(dim, num_classes) for _ in range(1 + num_crops)])

        total = sum(p.numel() for p in self.parameters()) / 1e6
        print(f"ZoomReID: {backbone}, whole image + {num_crops} crops, {dim}-d features, {neck} bottlenecks, "
              f"{total:.2f}M parameters")

    def forward(self, views, *unused):
        """views: (B, 1 + P, 3, H, W), or (B, 3, H, W) without crops (made from the loader's images by train_distill.py's
        TeacherViews, a forward pre-hook). unused: the extra argument the shared train / test loops pass (cloth id / 0)."""
        if views.dim() == 4:
            views = views.unsqueeze(1)
        B, V = views.shape[:2]
        assert V == 1 + self.num_crops, f"ZoomReID expects {1 + self.num_crops} views per image, got {V}"

        tokens = self.base.forward_features(views.flatten(0, 1))             # (B * V, 1 + N, D)
        tokens = tokens.view(B, V, *tokens.shape[1:])                        # (B, V, 1 + N, D)
        feats = [self.b1(tokens[:, 0])[:, 0]]                                # global: (B, D)
        if self.num_crops:
            crops = self.b2(tokens[:, 1:].flatten(0, 1))[:, 0]               # (B * P, D)
            feats += crops.view(B, self.num_crops, -1).unbind(1)             # + P x (B, D)
        neck_feats = [bottleneck(f) for bottleneck, f in zip(self.bottlenecks, feats)]

        if self.training:
            scores = [classifier(f) for classifier, f in zip(self.classifiers, neck_feats)]
            if not self.num_crops:
                return scores[0], feats[0]                                   # as build_transformer
            return scores, feats                                             # as build_transformer_local
        out = neck_feats if self.neck_feat == 'after' else feats
        return torch.cat([out[0]] + [f / self.num_crops for f in out[1:]], dim=1)

    def load_param(self, path, load_head=True):
        """Load a zoom_reid checkpoint (train.py --resume). load_head False skips the ID classifiers, whose size is
        the number of training identities. A key this model does not have is an error."""
        state = torch.load(path, map_location='cpu')
        state = state.get('state_dict', state)
        own = self.state_dict()
        loaded = 0
        for key, value in state.items():
            key = key[len('module.'):] if key.startswith('module.') else key
            if key.startswith('classifiers.') and not load_head:
                continue
            if key not in own:
                raise KeyError(f"{key} (from {path}) is not a ZoomReID parameter")
            own[key].copy_(value)
            loaded += 1
        print(f"Loaded {loaded}/{len(own)} tensors from {path}" + ("" if load_head else " (ID classifiers skipped)"))


def zoom_reid(config, num_classes, pretrained=True, **unused):
    """MODEL.NAME zoom_reid, built from:
        MODEL.ZOOM_PARTS      True: one crop per part of DATA.PARTS (filtered by TRAIN.SELECT_PARTS); False: none
        MODEL.ZOOM_BACKBONE   timm ViT name
        MODEL.ZOOM_NECK       'layernorm' or 'batchnorm'
        MODEL.ZOOM_NECK_FEAT  'before' or 'after'
    """
    assert not config.TEST.PART_MATCH, "zoom_reid returns one concatenated feature: TEST.PART_MATCH is not supported"
    num_crops = len(part_names(config)) if config.MODEL.ZOOM_PARTS else 0
    return ZoomReID(num_classes, num_crops=num_crops, backbone=config.MODEL.ZOOM_BACKBONE, pretrained=pretrained,
                    neck=config.MODEL.ZOOM_NECK, neck_feat=config.MODEL.ZOOM_NECK_FEAT)
