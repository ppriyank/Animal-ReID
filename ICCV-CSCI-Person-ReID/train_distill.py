"""Stage-2 ReID with part-attention distillation from an already trained part model (the teacher).

The same run as train.py (its set-up functions are imported from it) with a frozen teacher next to the student:
  student: built by train.py's setup_model from the usual options (MODEL.PARTS_DISTILL: DinoV3_Parts_LoRA_Distill,
           part tokens + LoRA on the DINOv3 hub weights);
  teacher: built the way train.py builds a model to evaluate it (--eval --resume --no-head): its own config is
           --config_file + --teacher-opts, the options of the teacher's own run (MODEL.NAME, its model options and
           TEST.WEIGHT, its checkpoint), then build_model + load_param. No config keys of its own.

    python -m torch.distributed.launch --nproc_per_node=N train_distill.py --config_file CONFIG \
        --teacher-opts "MODEL.NAME dinov3_l_parts MODEL.PARTS_PEFT True ... TEST.WEIGHT Dump/<run>/dinov3_l_parts_best.pth" \
        <student options, as for train.py>

loss = ReID (ID + triplet)
     + TRAIN.DISTILL_WT * T^2 * loss.custom_loss.Part_KL_Loss(student part attention / T, teacher part attention at T)
       = KL(teacher || student) of every part's attention over the image patches (T = TRAIN.DISTILL_TEMP, label
       smoothing TRAIN.DISTILL_KL_SMOOTH), part-balanced mean over the (image, part) pairs kept: the teacher sees the
       part (presence probability > 0.5, TRAIN.DISTILL_PRESENCE_GATE). The student has tokens for its
       TRAIN.SELECT_PARTS only, each distilled from the teacher's part of the same name

Localize, then zoom in / part erasing (DATA.ZOOM_ONLINE True): the teacher is not distilled but makes the student's
inputs on the fly, for every batch, in training AND at test time (TeacherViews, a forward pre-hook of the student; no part
maps on disk). The loader is the standard one (with zoom crops its training images are loaded at DATA.ZOOM_ONLINE_SIZE;
the test images are DATA.IMG_HEIGHT x IMG_WIDTH, 224 x 224, as for every model; pass AUG.RE_PROB 0.0 so that random
erasing does not hide parts from the teacher); on the GPU: teacher part maps on the global
view -> tight part boxes (map_boxes_torch) -> square crops (square_boxes_torch): the image replicated per part ->
[global, crop_1 .. crop_P] for the zoom student (MODEL.NAME zoom_reid; P = part_names(cfg), matched to the teacher's parts
by name; global only with MODEL.ZOOM_PARTS False), or the global view for any other student. Train: part erasing of the
global view (AUG.PART_ERASE_*: present parts by the teacher's presence).
Loss / eval: processor.do_train's default train step and evaluation (zoom_reid: loss/make_loss.py 0.5 global + 0.5
crop mean; test feature concat [global, crops / P]). Evaluate with train_distill.py --eval --teacher-opts too: the test
crops are made by the teacher (not needed without crops). TEST.ZOOM_VIZ N: boxes / views of N test images.
"""
import argparse
import logging
import math
import os.path as osp
import random
import shlex
import sys

import torch
import torch.nn.functional as F
from torch.cuda import amp

from config import cfg
from data import build_dataloader
from model import build_model
from loss.custom_loss import Part_KL_Loss
from processor.train_fn import default_img_loader_wo_aux, update_model, update_metric
from train import set_up_params, modify_params, set_up_dist, setup_logging, setup_model, add_additional_attributes
from utils.meter import AverageMeter
from tools.utils import save_tensor_as_image, overlay_heatmap, normalize
from model.zoom_reid import part_names

def pop_teacher_opts():
    """--teacher-opts "KEY VALUE ...": the teacher's config options, taken off the command line before train.py's
    parser (set_up_params) reads the rest."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--teacher-opts', default=None)
    known, rest = parser.parse_known_args()
    sys.argv = sys.argv[:1] + rest
    return shlex.split(known.teacher_opts) if known.teacher_opts else None


def build_teacher(teacher_cfg, logger):
    """The already trained teacher, built as train.py builds a model to evaluate it (--eval --resume --no-head), frozen."""
    teacher = build_model(teacher_cfg, 1, 1, print_params=False, teacher_mode=True )                # its ID head is neither loaded (load_head False) nor used
    logger.info(f"\n *** Teacher: {teacher_cfg.MODEL.NAME} from {teacher_cfg.TEST.WEIGHT} *** \n")
    teacher.load_param(teacher_cfg.TEST.WEIGHT, load_head=False)
    teacher.requires_grad_(False)
    return teacher.eval()


def teacher_part_targets(teacher_log_atten, temp=1.0):
    """Teacher part -> patch attention (B x P x h x w, log, from DinoV3_Parts.part_attention) as Part_KL_Loss heatmaps:
    renormalised over the patches at temperature temp (softmax of log / temp), same h x w grid as the student."""
    t = teacher_log_atten.float()
    return F.softmax(t.flatten(2) / temp, dim=-1).view_as(t)


######################## Localize, then zoom in: teacher views on the fly ########################
def map_boxes_torch(prob, mass=0.6):
    """prob (B, P, h, w), each map summing to 1 -> (B, P, 4) normalised [x0, y0, x1, y1]: bounding box of the smallest
    set of most-attended patches that holds `mass` of the map (a multi-modal map, e.g. two eyes or four legs, gets one
    box around all its modes)."""
    B, P, h, w = prob.shape
    p, order = prob.flatten(2).float().sort(-1, descending=True)
    keep_sorted = (p.cumsum(-1) - p) < mass                       # the first k patches, k = (cumsum < mass).sum() + 1
    keep = torch.zeros_like(keep_sorted).scatter(-1, order, keep_sorted).view(B, P, h, w)
    rows, cols = keep.any(-1), keep.any(-2)                       # B, P, h  /  B, P, w
    ar_h = torch.arange(h, device=prob.device)
    ar_w = torch.arange(w, device=prob.device)
    r0 = torch.where(rows, ar_h, h).amin(-1)
    r1 = torch.where(rows, ar_h, -1).amax(-1) + 1
    c0 = torch.where(cols, ar_w, w).amin(-1)
    c1 = torch.where(cols, ar_w, -1).amax(-1) + 1
    return torch.stack([c0 / w, r0 / h, c1 / w, r1 / h], dim=-1).float()


def square_boxes_torch(boxes, aspect, pad=0.25, min_side=0.2):
    """Normalised tight boxes (B, P, 4) -> normalised crop boxes: grown by pad x its side on each side, at least
    min_side x the shorter image side, made square in pixels (aspect (B,) = W / H of the image, 1 for the loader's) around its centre
    and shifted inside the image. A box longer than the shorter image side cannot be a square inside the image: it is
    clipped (and the crop is stretched by the resize)."""
    W = aspect.view(-1, 1)                                         # pixel units with H = 1
    x0, y0, x1, y1 = boxes[..., 0] * W, boxes[..., 1], boxes[..., 2] * W, boxes[..., 3]
    side = torch.maximum(x1 - x0, y1 - y0) * (1 + 2 * pad)
    side = torch.maximum(side, min_side * torch.minimum(W, torch.ones_like(W)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sw, sh = torch.minimum(side, W), side.clamp(max=1.0)
    left = torch.minimum((cx - sw / 2).clamp(min=0), W - sw)
    top = torch.minimum((cy - sh / 2).clamp(min=0), 1 - sh)
    return torch.stack([left / W, top, (left + sw) / W, top + sh], dim=-1)


class TeacherViews:
    """The student's inputs made by the frozen part teacher on the fly (DATA.ZOOM_ONLINE), for every batch, in training
    AND at test time (the per-epoch evaluation and --eval): a forward pre-hook of the student (hook), so the same code runs
    in processor.train_step and in processor.eval_animals.extract_img_feature.
    The loader is the standard one (transform_train / transform_test): (B, 3, S, S) images, S = DATA.ZOOM_ONLINE_SIZE for the
    zoom crops in training (sharper training crops; set by __main__), else DATA.IMG_HEIGHT x IMG_WIDTH; at test time always
    DATA.IMG_HEIGHT x IMG_WIDTH (224 x 224, the test input of every model). Every image is replicated at run time into
      zoom student (MODEL.NAME zoom_reid, MODEL.ZOOM_PARTS): (B, 1 + P, 3, H, W) views [global, crop of part 1 .. P];
      any other student (or MODEL.ZOOM_PARTS False):     (B, 3, H, W), the global view (part erasing in training).
    Rules:
      global view:   the loader's image resized to DATA.IMG_HEIGHT x IMG_WIDTH (as is when S = H x W); the teacher's input,
                     so its boxes are where the parts are in this (augmented, in training) image and in its crops;
      part boxes:    map_boxes_torch (DATA.ZOOM_BOX_MASS) of the teacher's part maps, P = part_names(cfg) matched to the
                     teacher's parts by name; crops square_boxes_torch (ZOOM_BOX_PAD / ZOOM_BOX_MIN, square in the image)
                     cut from the S x S image (224 x 224 at test time), every part (present or not), in training and
                     at test time;
      part erasing:  train: with AUG.PART_ERASE_PROB, 1 .. PART_ERASE_MAX present
                     (presence >= DATA.ZOOM_PRESENCE_THR) parts whose box grown by PART_ERASE_PAD covers at most
                     PART_ERASE_MAX_AREA of the image, filled with the RandomErasing value, after the teacher; in the
                     global view and in every crop, except the erased part's own crop (the part kept, the other erased
                     parts in it erased);
      augmentation:  the loader's transform_train (AUG.RC_PROB zoom-crop, AUG.RF_PROB flip, AUG.RE_PROB random erasing),
                     shared by the image's views; it runs before the teacher, so pass AUG.RE_PROB 0.0 to keep the parts
                     visible to it;
      diagnostics:   train, every SOLVER.LOG_PERIOD batches: the teacher's part-presence rate and the part-erasing rate;
                     test, TEST.ZOOM_VIZ: the boxes (thin: tight, thick: crop; present parts, name + presence) and the
                     views of the first N test images (rank 0) -> OUTPUT_DIR/zoom_viz.
    A plain object (not an nn.Module): the teacher is neither a submodule of the student nor in its checkpoint."""

    RE_VALUE = (0.4914, 0.4822, 0.4465)    # RandomErasing's fill (data/img_transforms.py), in the normalised image
    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    COLOURS = ['red', 'lime', 'yellow', 'blue', 'orange', 'magenta', 'cyan', 'white']

    def __init__(self, cfg, teacher, parts):
        self.teacher = teacher
        self.parts = list(parts)
        self.crops = cfg.MODEL.NAME == 'zoom_reid' and bool(cfg.MODEL.ZOOM_PARTS)   # only the zoom student takes crops
        self.out = (cfg.DATA.IMG_HEIGHT, cfg.DATA.IMG_WIDTH)
        self.box_mass, self.box_pad, self.box_min = cfg.DATA.ZOOM_BOX_MASS, cfg.DATA.ZOOM_BOX_PAD, cfg.DATA.ZOOM_BOX_MIN
        self.presence_thr = cfg.DATA.ZOOM_PRESENCE_THR
        self.erase_prob, self.erase_max = cfg.AUG.PART_ERASE_PROB, cfg.AUG.PART_ERASE_MAX
        self.erase_pad, self.erase_max_area = cfg.AUG.PART_ERASE_PAD, cfg.AUG.PART_ERASE_MAX_AREA
        self.view_re = None
        if cfg.AUG.VIEW_RE_PROB > 0:
            from data.img_transforms import RandomErasing
            self.view_re = RandomErasing(probability=cfg.AUG.VIEW_RE_PROB, mean=list(self.RE_VALUE))
        self.log_period = max(1, cfg.SOLVER.LOG_PERIOD)
        self.viz_left, self.viz_count = cfg.TEST.ZOOM_VIZ, 0
        self.viz_dir, self.viz_name = osp.join(cfg.OUTPUT_DIR, 'zoom_viz'), cfg.DATA.DATASET
        self.reset_stats()
        self.t_idx = None
        if teacher is not None:
            assert all(hasattr(teacher, a) for a in ('part_names', 'part_attention', 'Parts_presence')), \
                "the teacher must be a part model with presence classifiers (dinov3_l_parts, e.g. a MODEL.PARTS_PEFT checkpoint)"
            missing = [n for n in self.parts if n not in teacher.part_names]
            assert not missing, f"parts {missing} not in the teacher's parts {teacher.part_names}"
            self.t_idx = torch.tensor([teacher.part_names.index(n) for n in self.parts])

    def needs_teacher(self, train):
        return self.crops or (train and self.erase_prob > 0)

    def hook(self, module, args):
        """register_forward_pre_hook: the student's first input (the loader's images) -> the views; other inputs kept."""
        return (self(args[0], module.training),) + tuple(args[1:])

    def resize(self, img):
        """(B, 3, S, S) -> the global view (B, 3, H, W); as is when the loader already gives H x W."""
        if tuple(img.shape[-2:]) == tuple(self.out):
            return img
        return F.interpolate(img, size=self.out, mode='bilinear', align_corners=False, antialias=True)

    def teacher_boxes(self, glob):
        """glob (B, 3, H, W), the global view -> tight part boxes (B, P, 4) normalised, presence probabilities (B, P)."""
        teacher = self.teacher
        if next(teacher.parameters()).device != glob.device:
            teacher.to(glob.device)
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            t_x, t_atten = teacher.forward_features(glob)
            presence = teacher.part_presence(teacher.forward_part_heads(t_x))[:, self.t_idx].float().sigmoid()
        prob = teacher_part_targets(teacher.part_attention(t_atten)[:, self.t_idx])       # B, P, h, w (sums to 1)
        return map_boxes_torch(prob, self.box_mass), presence

    def erase_rects(self, boxes, presence):
        """Part erasing (train): per image, with AUG.PART_ERASE_PROB, 1 .. PART_ERASE_MAX present parts whose box grown by
        PART_ERASE_PAD covers at most PART_ERASE_MAX_AREA of the image -> {b: {p: normalised erase rect [x0, y0, x1, y1]}},
        the erased images only (the same rects for the global view and the crops)."""
        rects = {}
        boxes, presence = boxes.tolist(), presence.tolist()
        for b in range(len(boxes)):
            if random.random() >= self.erase_prob:
                continue
            candidates = {}
            for p, (x0, y0, x1, y1) in enumerate(boxes[b]):
                if presence[b][p] < self.presence_thr:
                    continue
                dx, dy = (x1 - x0) * self.erase_pad, (y1 - y0) * self.erase_pad
                e = (max(x0 - dx, 0.0), max(y0 - dy, 0.0), min(x1 + dx, 1.0), min(y1 + dy, 1.0))
                if (e[2] - e[0]) * (e[3] - e[1]) <= self.erase_max_area:
                    candidates[p] = e
            if candidates:
                chosen = random.sample(sorted(candidates), random.randint(1, min(self.erase_max, len(candidates))))
                rects[b] = {p: candidates[p] for p in chosen}
        return rects

    def fill_rects(self, img, rects):
        """The erase rects of erase_rects filled with the RandomErasing value in the (B, 3, S_h, S_w) normalised images,
        at any size S (a copy if anything is erased)."""
        if not rects:
            return img
        out = img.clone()
        S_h, S_w = img.shape[-2:]
        fill = torch.tensor(self.RE_VALUE, device=img.device, dtype=img.dtype).view(3, 1, 1)
        for b, parts in rects.items():
            for x0, y0, x1, y1 in parts.values():
                out[b, :, int(y0 * S_h):math.ceil(y1 * S_h), int(x0 * S_w):math.ceil(x1 * S_w)] = fill
        return out

    def erase_views(self, views):
        """AUG.VIEW_RE_PROB: RandomErasing on each (3, H, W) view of (B, V, 3, H, W) independently (own coin flip, own
        rectangle), on a copy (the global view may share memory with the loader's batch)."""
        views = views.clone()
        for v in views.flatten(0, 1):                                            # views of the copy: erased in place
            self.view_re(v)
        return views

    def roi(self, img, boxes):
        """Cut boxes (B, V, 4) normalised out of img (B, 3, S, S), resized to DATA.IMG_HEIGHT x IMG_WIDTH -> (B * V, 3, H, W)."""
        from torchvision.ops import roi_align
        B, V = boxes.shape[:2]
        S_h, S_w = img.shape[-2:]
        scale = torch.tensor([S_w, S_h, S_w, S_h], device=img.device, dtype=torch.float32)
        idx = torch.arange(B, device=img.device, dtype=torch.float32).repeat_interleave(V).unsqueeze(1)
        rois = torch.cat([idx, boxes.reshape(-1, 4).float() * scale], dim=1)
        # sampling_ratio -1: ceil(box / output) samples per output pixel, averaged (an anti-aliased resize)
        return roi_align(img.float(), rois, output_size=self.out, spatial_scale=1.0, sampling_ratio=-1, aligned=True)

    def reset_stats(self):
        self.stats = dict(batches=0, images=0, present=0, erased_images=0, erased_parts=0)

    def update_stats(self, presence, n_erased_img, n_erased_parts):
        """Train: the teacher's part-presence rate and the part-erasing rate, logged every SOLVER.LOG_PERIOD batches."""
        st = self.stats
        st['batches'] += 1
        st['images'] += presence.shape[0]
        st['present'] = st['present'] + (presence >= self.presence_thr).float().sum(0)     # P, on the GPU
        st['erased_images'] += n_erased_img
        st['erased_parts'] += n_erased_parts
        if st['batches'] % self.log_period:
            return
        n = st['images']
        msg = (f"Teacher views ({st['batches']} batches, {n} images): present (>= {self.presence_thr}): "
               + ", ".join(f"{name} {r / n:.0%}" for name, r in zip(self.parts, st['present'].tolist())))
        if self.erase_prob > 0:
            msg += (f"; part erasing: {st['erased_images'] / n:.0%} of the images, "
                    f"{st['erased_parts'] / max(st['erased_images'], 1):.1f} parts each")
        logging.getLogger("EVA-attribure.train").info(msg)
        self.reset_stats()

    def save_viz(self, img, boxes, crop_boxes, presence, views):
        """Test (TEST.ZOOM_VIZ): the loader's image with the tight part boxes (thin) and the square crop boxes (thick) of
        the present parts, name + presence; and the 1 + P views the student sees."""
        import os
        from PIL import ImageDraw
        import torchvision.transforms.functional as TF
        from torchvision.utils import save_image
        os.makedirs(self.viz_dir, exist_ok=True)
        mean = torch.tensor(self.MEAN, device=img.device).view(3, 1, 1)
        std = torch.tensor(self.STD, device=img.device).view(3, 1, 1)
        H, W = img.shape[-2:]
        n = min(self.viz_left, img.shape[0])
        for b in range(n):
            pil = TF.to_pil_image((img[b] * std + mean).clamp(0, 1).cpu())
            draw = ImageDraw.Draw(pil)
            lw = max(2, int(min(W, H) / 150))
            for p, name in enumerate(self.parts if boxes is not None else []):  # no teacher: the views only
                if presence[b, p] < self.presence_thr:
                    continue
                colour = self.COLOURS[p % len(self.COLOURS)]
                x0, y0, x1, y1 = boxes[b, p].tolist()
                draw.rectangle([x0 * W, y0 * H, x1 * W, y1 * H], outline=colour, width=max(1, lw // 2))
                if crop_boxes is not None:                                       # no zoom crops (part erasing only)
                    c0, c1, c2, c3 = crop_boxes[b, p].tolist()
                    draw.rectangle([c0 * W, c1 * H, c2 * W, c3 * H], outline=colour, width=lw)
                draw.text((x0 * W + 3, y0 * H + 3), f"{name} {float(presence[b, p]):.2f}", fill=colour)
            stem = osp.join(self.viz_dir, f"{self.viz_name}_{self.viz_count:03d}")
            pil.save(stem + ".jpg")
            save_image((views[b] * std + mean).clamp(0, 1), stem + "_views.jpg", nrow=views.shape[1])
            self.viz_count += 1
        self.viz_left -= n
        if self.viz_left <= 0:
            logging.getLogger("EVA-attribure").info(f"TEST.ZOOM_VIZ: part boxes / views of {self.viz_count} test images in {self.viz_dir}")

    @torch.no_grad()
    def __call__(self, x, train):
        assert x.dim() == 4 and x.shape[1] == 3, f"DATA.ZOOM_ONLINE expects the loader's (B, 3, S, S) images, got {tuple(x.shape)}"
        # save_tensor_as_image(x, "temp.png")
        
        img = x.float()
        B = img.shape[0]
        glob = self.resize(img)                                                  # global view = the teacher's input
        boxes = presence = None
        if self.needs_teacher(train):
            assert self.teacher is not None, "MODEL.ZOOM_PARTS / AUG.PART_ERASE_PROB need the teacher (--teacher-opts)"
            boxes, presence = self.teacher_boxes(glob)

        rects = {}                                                               # part erasing: {b: {p: rect}}
        if train and self.erase_prob > 0:
            rects = self.erase_rects(boxes, presence)
            glob = self.fill_rects(glob, rects)                                  # after the teacher has seen glob
        n_erased_img, n_erased_parts = len(rects), sum(len(r) for r in rects.values())
        views = glob.unsqueeze(1)                                                # B, 1, 3, H, W
        crop_boxes = None
        if self.crops:                                                           # the image replicated per part, cropped
            crop_boxes = square_boxes_torch(boxes, torch.ones(B, device=img.device), self.box_pad, self.box_min)
            # erased parts are erased in every crop (cut from the S x S image erased at its own size) except their own
            # crop, cut un-erased (other erased parts in it stay erased)
            crops = self.roi(self.fill_rects(img, rects), crop_boxes).view(B, -1, 3, *self.out)
            if rects:
                own = torch.zeros(B, crops.shape[1], dtype=torch.bool, device=img.device)
                for b, parts in rects.items():
                    own[b, list(parts)] = True
                for b, q in own.nonzero().tolist():
                    others = {p: r for p, r in rects[b].items() if p != q}
                    src = self.fill_rects(img[b:b + 1], {0: others}) if others else img[b:b + 1]
                    crops[b, q] = self.roi(src, crop_boxes[b:b + 1, q:q + 1])[0]
            views = torch.cat([views, crops], dim=1)
        if train and self.view_re is not None:                                   # random erasing, per view, after the views
            views = self.erase_views(views)

        self.viz_left = 4
        self.save_viz(x, boxes, crop_boxes, presence, views)
        import pdb
        pdb.set_trace()
                        
                
        if train:
            if presence is not None:
                self.update_stats(presence, n_erased_img, n_erased_parts)
        elif self.viz_left > 0 and crop_boxes is not None and \
                (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
            self.save_viz(img, boxes, crop_boxes, presence, views)
        return views if views.shape[1] > 1 else views[:, 0]                     # (B, 3, H, W) without crops


def train_distill(cfg, model, train_loader, optimizer, optimizer_center, loss_fn, scaler, loss_meter, acc_meter,
                  scheduler, epoch, teacher=None, train_writer=None, training_mode="image", center_criterion=None, **kwargs):
    """One epoch (processor.do_train's TRAIN_step_FN): ReID loss + part-attention distillation from the frozen teacher."""

    logger = logging.getLogger("EVA-attribure.train")
    net = model.module if hasattr(model, 'module') else model
    # the student has tokens for its TRAIN.SELECT_PARTS only: distil from the teacher's parts of the same names
    missing = [n for n in net.part_names if n not in teacher.part_names]
    assert not missing, f"student parts {missing} not in the teacher's parts {teacher.part_names}"
    t_idx = torch.tensor([teacher.part_names.index(n) for n in net.part_names])
    logger.info(f"Distilling parts {net.part_names} from teacher parts {t_idx.tolist()} of {teacher.part_names}")
    teacher.to(next(net.parameters()).device)
    meters = {'reid': AverageMeter(), 'distill': AverageMeter()}
    temp = cfg.TRAIN.DISTILL_TEMP

    # Part_KL_Loss renormalises the student map over the patches (log_softmax of log_atten / temp) and takes the
    # teacher map as its target heatmap: KL(teacher || student) at temperature temp
    part_kl = Part_KL_Loss(smoothing=cfg.TRAIN.DISTILL_KL_SMOOTH)

    model.train()
    for idx, data in enumerate(train_loader):
        samples, targets, clothes, meta, camids, text = default_img_loader_wo_aux(cfg, data)
        optimizer.zero_grad()
        optimizer_center.zero_grad()

        # image = samples 
        # H,W = image.shape[-2:]
        # save_tensor_as_image(image, "temp.png")
        
        with torch.no_grad(), amp.autocast(enabled=True):
            t_x, t_atten = teacher.forward_features(samples)

            # t_atten = teacher.part_attention(t_atten, do_logsum=False)
            # hm = F.interpolate(t_atten[0][:, t_idx].float().exp(), size=(H,W), mode='bilinear', align_corners=False)
            # save_tensor_as_image(overlay_heatmap(image, hm, torch.ones((image.shape[0], len(net.part_names))), norm="max", alpha=0.6, img_opacity=0.1), 'temp1.png')

            t_log_atten = teacher.part_attention(t_atten)[:, t_idx]                 # B, K, h, w: the student's parts
            t_target = teacher_part_targets(t_log_atten, temp)                       # sums to 1 per map
            part_mask = None                                                         # B, K bool: (image, part) distilled
            if cfg.TRAIN.DISTILL_PRESENCE_GATE:                                      # teacher sees the part (prob > 0.5)
                part_mask = teacher.part_presence(teacher.forward_part_heads(t_x))[:, t_idx] > 0
        
        
        with amp.autocast(enabled=True):
            score, feat, s_log_atten = model(samples)

        terms = {'reid': loss_fn(score, feat, targets, camids, training_mode=training_mode),
                 'distill': cfg.TRAIN.DISTILL_WT * temp ** 2 * part_kl(s_log_atten.float() / temp, t_target, part_mask)}
        loss = sum(terms.values())
        for k, v in terms.items():
            meters[k].update(v.detach(), samples.shape[0])

        update_model(cfg, loss, epoch, scaler, optimizer, center_criterion=center_criterion, optimizer_center=optimizer_center)
        update_metric(score, targets, loss, loss_meter, acc_meter, size=samples.shape[0])
        if (idx + 1) % cfg.SOLVER.LOG_PERIOD == 0:
            logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f} (ReID {:.3f}, Distill {:.4f}), Acc: {:.3f}, Base Lr: {:.2e}"
                        .format(epoch, idx + 1, len(train_loader), loss_meter.avg, float(meters['reid'].avg),
                                float(meters['distill'].avg), acc_meter.avg, scheduler._get_lr(epoch)[0]))
    return idx


if __name__ == '__main__':
    teacher_opts = pop_teacher_opts()
    teacher_cfg = cfg.clone()                 # the defaults: set_up_params merges the student's options into cfg
    args, cfg = set_up_params()
    online = bool(cfg.DATA.ZOOM_ONLINE)
    if online:
        # localize, then zoom in / part erasing: the teacher makes the student's inputs (TeacherViews), no distillation
        assert not cfg.MODEL.PARTS_DISTILL, "DATA.ZOOM_ONLINE together with MODEL.PARTS_DISTILL is not supported"
        # the teacher makes the zoom crops (train AND test) and the part-erase boxes (train)
        needs_teacher = (cfg.MODEL.NAME == 'zoom_reid' and bool(cfg.MODEL.ZOOM_PARTS)) or \
            (not args.eval and cfg.AUG.PART_ERASE_PROB > 0)
        assert teacher_opts or not needs_teacher, \
            "zoom crops (train and test) / AUG.PART_ERASE_PROB need the teacher: give its options with --teacher-opts"
        assert cfg.ANIMAL_MODE and cfg.DATA.DATASET != 'Animal_Parts', "DATA.ZOOM_ONLINE: animal ReID datasets only"
        assert not cfg.DATA.DATASET_FIX, "DATA.DATASET_FIX is not supported with DATA.ZOOM_ONLINE"
    else:
        assert not cfg.AUG.PART_ERASE_PROB > 0, "part erasing (AUG.PART_ERASE_PROB) needs DATA.ZOOM_ONLINE True"
        assert cfg.MODEL.PARTS_DISTILL, \
            "train_distill.py: MODEL.PARTS_DISTILL (part-attention distillation) or DATA.ZOOM_ONLINE (teacher views)"
        assert teacher_opts or args.eval, "train_distill.py trains with a teacher: give its options with --teacher-opts"
    assert not cfg.TRAIN_step_FN, "train_distill.py has its own train step (train_distill): leave TRAIN_step_FN unset"
    assert 'prcc' not in cfg.DATA.DATASET, "train_distill.py does not support prcc"
    if teacher_opts:
        if args.config_file:
            teacher_cfg.merge_from_file(args.config_file)
        teacher_cfg.merge_from_list(teacher_opts)
        teacher_cfg.MODEL.PRETRAIN = False    # every teacher tensor comes from its checkpoint (no hub download)
        teacher_cfg.freeze()

    cfg = modify_params(cfg, args)
    local_rank, dist_local_rank, output_dir = set_up_dist(cfg, args)
    logger = setup_logging(cfg, args, output_dir, dist_local_rank)
    logger.info("Teacher options (--teacher-opts): {}".format(teacher_opts))

    # test / validation images: DATA.IMG_HEIGHT x IMG_WIDTH (224 x 224) as for every other model, so that all models are
    # evaluated on the same inputs (the zoom crops at test time are cut from that image). Zoom crops in training only: the
    # training images are loaded at DATA.ZOOM_ONLINE_SIZE (the training crops are cut from them); the views stay at
    # DATA.IMG_HEIGHT x IMG_WIDTH (TeacherViews resizes the global view to it)
    trainloader, queryloader, galleryloader, dataset, train_sampler, val_loader = build_dataloader(cfg, local_rank=args.local_rank)
    train_size = (cfg.DATA.IMG_HEIGHT, cfg.DATA.IMG_WIDTH)
    if online and cfg.MODEL.NAME == 'zoom_reid' and cfg.MODEL.ZOOM_PARTS and not args.eval:
        loader_cfg = cfg.clone()
        loader_cfg.defrost()
        loader_cfg.DATA.IMG_HEIGHT = loader_cfg.DATA.IMG_WIDTH = cfg.DATA.ZOOM_ONLINE_SIZE
        loader_cfg.freeze()
        trainloader, _, _, _, train_sampler, _ = build_dataloader(loader_cfg, local_rank=args.local_rank)
        train_size = (cfg.DATA.ZOOM_ONLINE_SIZE, cfg.DATA.ZOOM_ONLINE_SIZE)
    model, loss_func, center_criterion, optimizer, optimizer_center, scheduler = setup_model(cfg, args, logger, dataset, )
    TRAIN_FN, kwargs = add_additional_attributes(cfg, args)
    if online:
        # default train step (processor.train_step) and evaluation; the pre-hook turns the loader's images into the
        # student's inputs in both, so the zoom crops are made at test time too
        teacher = build_teacher(teacher_cfg, logger) if needs_teacher else None
        views = TeacherViews(cfg, teacher, part_names(cfg))
        (model.module if hasattr(model, 'module') else model).register_forward_pre_hook(views.hook)
        logger.info(f"DATA.ZOOM_ONLINE: global view{f' + crops of {views.parts}' if views.crops else ' only'}"
                    f"{' (train and test)' if views.crops else ''}, part erasing {cfg.AUG.PART_ERASE_PROB} (train), "
                    f"teacher {'on' if teacher is not None else 'off'}; loader images {train_size[0]}x{train_size[1]} "
                    f"(train), {cfg.DATA.IMG_HEIGHT}x{cfg.DATA.IMG_WIDTH} (test)")
    elif not args.eval:
        kwargs.update(TRAIN_step_FN=train_distill, teacher=build_teacher(teacher_cfg, logger))

    TRAIN_FN(
        cfg, model, center_criterion, trainloader, optimizer, optimizer_center, scheduler,
        loss_func, args.local_rank, dataset,
        val_loader=val_loader, eval=args.eval, queryloader=queryloader, galleryloader=galleryloader, **kwargs
    )
