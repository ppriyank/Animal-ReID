import os
import time
import math
import datetime
import logging
import numpy as np
import torch
import torch.nn.functional as F
from torch import distributed as dist


from torchvision.utils import save_image 
from tools.utils import normalize, _dump_heatmaps, _dump_part_rows

@torch.no_grad()
def extract_img_feature(model, dataloader, device=None, cfg=None, evaluator=None ):
    clip_features, clip_pids, clip_camids = [], torch.tensor([]), torch.tensor([])
    indices = torch.tensor([])
    return_index = dataloader.dataset.return_index
    # print("=====", len(dataloader))
    for n_iter, data in enumerate(dataloader):
        imgs = data[0].to(device)
        pids = data[1].to(device)
        camids = data[2].to(device)
        # clothes_ids = data[3]
        # clothes_ids = data[4]
        # aux_info = data[5]
        # if return_index:
        #     indices = data[6]

        # save_image (normalize(imgs), "temp.png")
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                feat = model(imgs, 0)

        evaluator.update((feat, pids, camids))
    return 


def test_animals(cfg, model, val_loader, logger, device, epoch=None, rank_writer=None, mAP_writer=None, prefix=None, dump=None, evaluator=None):
    logger = logging.getLogger('EVA-attribure')
    since = time.time()
    model.eval()
    local_rank = dist.get_rank()
    torch.cuda.synchronize()
    output= logger.info

    ## All test Features
    # reset is required: the evaluator is reused every epoch and compute() trims to `length`,
    # so without it every epoch silently re-scores the epoch-1 features.
    evaluator.reset()
    extract_img_feature(model, val_loader, device=device, cfg=cfg, evaluator=evaluator)

    cmc, mAP, mINP, distmat, pids, _, qf, _ = evaluator.compute()

    if dist.get_rank() == 0:
        output(f"Results : {cfg.DATA.DATASET:20} ---------------------------------------------------")
        output(f"top1:{cmc[0]:.1%}\t|\ttop5:{cmc[4]:.1%}\t|\ttop10:{cmc[9]:.1%}\t|\ttop20:{cmc[19]:.1%}")
        output(f"mAP:{mAP:.1%}")
        output(f"mINP: {mINP:.1%}")
        output("------------------------------------------------------------------------------------")
    
    
    logger.info("Validation Results - Epoch: {}".format(epoch))
    rank1 = cmc[0]
    if rank_writer:
        rank_writer.add_scalar('rank1', rank1, epoch)
        mAP_writer.add_scalar('mAP', mAP, epoch)
    torch.cuda.empty_cache()
    return rank1, mAP, mINP







HEATMAP_METRICS = ("pointing", "chance", "mass_on_part", "auc", "cc", "js", "no_attention")


def heatmap_metrics(atten, heatmap, part_mask, region_thr=0.5, eps=1e-8):
    """Per-map quality of part attention against the ground-truth part heatmaps, on the attention's patch grid.

    atten (B, P, h, w) part-token -> patch attention; heatmap (B, P, H, W) in [0, 1]; part_mask (B, P).
    A map is scored if part_mask is True and its heatmap is not blank (an invisible part has no location).
    Part region: patches whose max-pooled heatmap is >= region_thr * the map's peak.
    Returns {metric: (B, P) tensor}, NaN where the metric is undefined, and the (B, P) valid mask:
        pointing      1 if the most attended patch lies in the part region            (higher is better);
                      with tied maxima, the share of the tied patches in the region (expected hit rate)
        chance        fraction of patches in the region: pointing rate of random attention
        mass_on_part  share of the attention that falls in the region                 (higher)
        auc           ROC-AUC of attention ranking region patches above the rest       (higher, 0.5 = chance)
        cc            Pearson correlation of attention and the area-pooled heatmap     (higher)
        js            Jensen-Shannon divergence of the two maps as distributions      (lower, max log 2)
        no_attention  1 if the attention map has no positive mass                      (should be 0)
    A map with no attention mass is scored as a failure, not dropped (dropping it would reward a model
    whose attention collapses): pointing 0, mass_on_part 0, auc 0.5 (no ranking), js log 2 (no
    distribution to compare), cc undefined (NaN).
    """
    atten, heatmap = atten.float(), heatmap.float().to(atten.device)
    a = atten.flatten(2).clamp(min=0)                                          # B, P, N
    y_max = F.adaptive_max_pool2d(heatmap, atten.shape[-2:]).flatten(2)        # B, P, N
    y_avg = F.adaptive_avg_pool2d(heatmap, atten.shape[-2:]).flatten(2)
    peak = y_max.amax(-1, keepdim=True)
    valid = peak.squeeze(-1) > 0
    if part_mask is not None:
        valid = valid & part_mask.to(device=atten.device, dtype=torch.bool)
    region = (y_max >= region_thr * peak) & (peak > 0)
    N = a.shape[-1]
    n_pos = region.sum(-1).float()
    n_neg = N - n_pos
    nan = torch.full_like(n_pos, float("nan"))

    mass = a.sum(-1)
    has_mass = mass > eps                                                     # B, P
    m = {}
    # expected hit rate over all tied maxima (argmax would always pick the first tied patch)
    top = a == a.amax(-1, keepdim=True)
    m["pointing"] = (top & region).sum(-1).float() / top.sum(-1).float()
    m["chance"] = n_pos / N
    p = a / mass.unsqueeze(-1).clamp(min=eps)
    m["mass_on_part"] = (p * region).sum(-1)
    # AUC = P(attention of a region patch > attention of an outside patch), from the rank sum (ties -> average)
    ranks = _average_ranks(a)
    auc = (ranks * region).sum(-1) - n_pos * (n_pos + 1) / 2
    m["auc"] = torch.where((n_pos > 0) & (n_neg > 0), auc / (n_pos * n_neg).clamp(min=1), nan)
    ac, yc = a - a.mean(-1, keepdim=True), y_avg - y_avg.mean(-1, keepdim=True)
    den = ac.norm(dim=-1) * yc.norm(dim=-1)
    m["cc"] = torch.where(den > eps, (ac * yc).sum(-1) / den.clamp(min=eps), nan)
    t = y_avg / y_avg.sum(-1, keepdim=True).clamp(min=eps)
    mid = 0.5 * (t + p)
    kl = lambda u, v: (u * (u.clamp(min=eps).log() - v.clamp(min=eps).log())).sum(-1)
    m["js"] = 0.5 * (kl(t, mid) + kl(p, mid))
    # no attention mass: explicit failure scores (see docstring)
    fail = {"pointing": 0.0, "mass_on_part": 0.0, "auc": 0.5, "cc": float("nan"), "js": math.log(2)}
    for k, v in fail.items():
        m[k] = torch.where(has_mass, m[k], torch.full_like(m[k], v))
    m["no_attention"] = (~has_mass).float()
    for k in m:
        m[k] = torch.where(valid, m[k], nan)
    return m, valid


def _average_ranks(x):
    """1-based ranks along the last dim, ties given their average rank."""
    order = x.argsort(-1)
    ranks = torch.empty_like(x)
    ranks.scatter_(-1, order, torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype).expand_as(x))
    # average ranks over ties (attention maps can have exact ties, e.g. underflow to 0 in fp16)
    eq = x.unsqueeze(-1) == x.unsqueeze(-2)                                     # B, P, N, N
    return (eq.float() @ ranks.unsqueeze(-1)).squeeze(-1) / eq.sum(-1).float()


@torch.no_grad()
def extract_img_heatmaps(model, dataloader, device=None, cfg=None, evaluator=None, dump=None, dump_every=30):
    """Runs the model (eval mode returns part attention, B x P x h x w) over the test set and accumulates
    heatmap_metrics per part. Returns sums / counts of shape (P, len(HEATMAP_METRICS)), all-reduced over
    ranks, the presence-classifier confusion counts (P, 4) = [TP, FN, FP, TN] (prediction: logit > 0, target:
    heatmap_exists = meta['part_mask'], counted where meta['presence_mask']), and the dataset's part names. dump: base path of the pngs showing ground truth vs attention
    (rank 0): one every `dump_every` batches of this rank, saved as <dump>_batch<index>.png."""
    parts = list(dataloader.dataset.parts)
    sums = torch.zeros(len(parts), len(HEATMAP_METRICS), device=device, dtype=torch.float64)
    counts = torch.zeros_like(sums)
    presence_cm = torch.zeros(len(parts), 4, device=device, dtype=torch.float64)   # TP, FN, FP, TN per part
    
    for n_iter, data in enumerate(dataloader):
        imgs = data[0].to(device)
        meta = data[5]
        heatmap = meta['heatmap'].to(device, non_blocking=True)
        heatmap_exists = meta['part_mask'].to(device, non_blocking=True)
        presence_mask = meta['presence_mask'].to(device, non_blocking=True).bool()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            atten, parts_presence = model(imgs)
        
        m, valid = heatmap_metrics(atten, heatmap, heatmap_exists)
        for j, k in enumerate(HEATMAP_METRICS):
            ok = ~torch.isnan(m[k])
            sums[:, j] += torch.nan_to_num(m[k]).sum(0).double()
            counts[:, j] += ok.sum(0).double()

        # per-part presence classifier vs the presence label, only where the label is known (presence_mask)
        pred, gt, k = parts_presence.float() > 0, heatmap_exists.bool(), presence_mask
        presence_cm += torch.stack([(k & pred & gt).sum(0), (k & ~pred & gt).sum(0),
                                    (k & pred & ~gt).sum(0), (k & ~pred & ~gt).sum(0)], dim=1).double()

        # one png every `dump_every` batches (rank 0 only), first n images of the batch
        if dump and (not dist.is_initialized() or dist.get_rank() == 0) and n_iter % dump_every == 0:
            base, ext = os.path.splitext(dump)
            _dump_heatmaps(imgs, atten, heatmap, heatmap_exists, f"{base}_batch{n_iter}{ext or '.png'}",
                           part_names=parts, presence_logits=parts_presence, presence=heatmap_exists,
                           presence_mask=presence_mask)

    if dist.is_initialized():
        dist.all_reduce(sums)
        dist.all_reduce(counts)
        dist.all_reduce(presence_cm)
    return sums, counts, presence_cm, parts

@torch.no_grad()
def extract_img_heatmaps_no_eval(model, dataloader, device=None, cfg=None, dump=None, n_batches=4, n_rows=5):
    """Part attention on a dataset without part labels (e.g. a ReID test set), rank 0 only: the first n_batches
    batches, one png per batch, <dump>_batch<i>.png, with n_rows images of the batch (spread evenly) as rows:
    the image, then each part's attention map (title: part name + model presence %)."""
    if not dump or (dist.is_initialized() and dist.get_rank() != 0):
        return
    parts = list(cfg.DATA.PARTS) if cfg is not None else None
    base, ext = os.path.splitext(dump)
    for counter, data in enumerate(dataloader):
        if counter >= n_batches:
            break
        imgs = data[0].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            atten, parts_presence = model(imgs)                                 # B, P, h, w ; B, P
        _dump_part_rows(imgs, atten, f"{base}_batch{counter}{ext or '.png'}", n=n_rows,
                        part_names=parts, presence_logits=parts_presence)


def test_key_points_animals(cfg, model, val_loader, logger, device, epoch=None, rank_writer=None, mAP_writer=None, prefix=None, dump=None, evaluator=None, no_eval=None ):
    """Quality of the part attention maps against the ground-truth part heatmaps on the test split.
    Returns (mass on part, pointing), each the part-balanced mean (mean over the maps of each part, then the plain
    mean over the parts that have maps, so Eyes / Mouth, ~54% of the maps, do not dominate), in [0, 1] or NaN when
    undefined, in the places evaluate_fn expects (rank1, mAP): model selection / early stopping use the mass on
    part, which unlike pointing / AUC drops when the attention spreads over the image."""
    logger = logging.getLogger('EVA-attribure')
    since = time.time()
    model.eval()
    torch.cuda.synchronize()
    output = logger.info

    dump_path, dump_every = None, None 
    if dump:
        dump_path = os.path.join(cfg.OUTPUT_DIR, f"heatmaps_epoch{epoch}.png")
        dump_every = max(1, len(val_loader) // 4)

    if no_eval:
        # visualisation only (no metrics): returns NaN in place of (rank1, mAP)
        extract_img_heatmaps_no_eval(model, val_loader, device=device, cfg=cfg, dump=dump_path)
        return float("nan"), float("nan")
    sums, counts, presence, parts = extract_img_heatmaps(model, val_loader, device=device, cfg=cfg, dump=dump_path, dump_every=dump_every)
    # NaN where a metric has no defined value (e.g. AUC when the part region covers every patch), never 0
    nan = torch.tensor(float("nan"), dtype=sums.dtype, device=sums.device)
    per_part = torch.where(counts > 0, sums / counts.clamp(min=1), nan).cpu()
    tot_s, tot_c = sums.sum(0), counts.sum(0)
    overall = torch.where(tot_c > 0, tot_s / tot_c.clamp(min=1), nan).cpu()     # over all scored maps
    n_maps = counts[:, HEATMAP_METRICS.index("chance")].long().cpu()          # chance is defined for every scored map
    # part-balanced: plain mean over the parts of the per-part means (parts with no defined value left out)
    part_mean = torch.nanmean(per_part, dim=0)

    if not dist.is_initialized() or dist.get_rank() == 0:
        # one row per part: attention vs ground-truth heatmap | presence classifier accuracy on the present maps
        # (share of the maps where the part is present that the classifier calls present: logit > 0)
        col = {"pointing": "Pointing", "chance": "(chance)", "mass_on_part": "Mass-Part",
               "auc": "AUC", "cc": "CC", "js": "JS (low)", "no_attention": "No attn"}
        w = lambda h: max(len(h), 6) + 2                                    # column width: header + 2 spaces
        fmt = lambda v, k: (f"{'-':>{w(col[k])}}" if math.isnan(v) else
                            (f"{v:>{w(col[k])}.3f}" if k in ("cc", "js") else f"{v:>{w(col[k])}.1%}"))
        acc_h = "Acc present"
        acc_fmt = lambda v: f"{'-':>{w(acc_h)}}" if math.isnan(v) else f"{v:>{w(acc_h)}.1%}"
        acc_present = lambda c: c[0].item() / (c[0] + c[1]).item() if (c[0] + c[1]) > 0 else float("nan")  # TP / (TP + FN)

        def row(name, n, hm, acc):
            return (f"{name:10}{n:>8}" + "".join(fmt(hm[j].item(), k) for j, k in enumerate(HEATMAP_METRICS))
                    + " |" + acc_fmt(acc))

        output(f"Part attention vs ground-truth heatmaps | part presence classifier : {cfg.DATA.DATASET} ------------------")
        output(f"{'Part':10}{'# maps':>8}" + "".join(f"{col[k]:>{w(col[k])}}" for k in HEATMAP_METRICS) + " |" + f"{acc_h:>{w(acc_h)}}")
        accs = [acc_present(presence[i]) for i in range(len(parts))]
        for i, name in enumerate(parts):
            output(row(name, int(n_maps[i]), per_part[i], accs[i]))
        output(row("All", int(n_maps.sum()), overall, acc_present(presence.sum(0))))
        # part-balanced: plain mean over the parts (NaN parts left out)
        valid_accs = [a for a in accs if not math.isnan(a)]
        output(row("Part-mean", int(n_maps.sum()), part_mean, sum(valid_accs) / len(valid_accs) if valid_accs else float("nan")))
        output(f"time {time.time() - since:.0f}s ------------------------------------------------------------------------------------")

    # NaN if undefined: eval_step's comparisons (rank1 > best, rank1 + drop < best) are False for NaN, so an
    # undefined score is never taken as the best epoch and never triggers early stopping
    mass = part_mean[HEATMAP_METRICS.index("mass_on_part")].item()
    pointing = part_mean[HEATMAP_METRICS.index("pointing")].item()
    logger.info("Validation Results - Epoch: {} | model selection: mass on part (part-mean) {:.1%}, "
                "pointing (part-mean) {:.1%}".format(epoch, mass, pointing))
    if rank_writer:
        rank_writer.add_scalar('mass_on_part', mass, epoch)
        mAP_writer.add_scalar('pointing_game', pointing, epoch)
    torch.cuda.empty_cache()
    return mass, pointing





def test_parts_and_reid(cfg, model, val_loader, logger, device, epoch=None, rank_writer=None, mAP_writer=None, dump=None, evaluator=None):
    """Model selection of a part model on Animal_Parts: part localisation AND ReID.
    score = (TEST.SELECT_PART_WT * mass on part + TEST.SELECT_REID_WT * ReID) / (sum of the weights), ReID = the
    TEST.SELECT_REID_METRIC ('mAP' / 'rank1') of leave-one-out retrieval with the fused feature (cls + gated part
    tokens, DinoV3_Parts.eval_reid) on the same test split. Returns (score, ReID mAP) in the places evaluate_fn
    expects (rank1, mAP): eval_step selects / early-stops on the score. NaN if either half is undefined."""
    logger = logging.getLogger('EVA-attribure')
    mass, pointing = test_key_points_animals(cfg, model, val_loader, logger, device, epoch, rank_writer, mAP_writer,
                                             dump=dump, evaluator=evaluator)
    net = model.module if hasattr(model, 'module') else model
    net.eval_reid = True
    try:
        rank1, mAP, _ = test_animals(cfg, model, val_loader, logger, device, epoch, evaluator=evaluator)
    finally:
        net.eval_reid = False
    metric = str(cfg.TEST.SELECT_REID_METRIC).lower()
    assert metric in ("map", "rank1"), f"TEST.SELECT_REID_METRIC must be 'mAP' or 'rank1', got {cfg.TEST.SELECT_REID_METRIC}"
    reid = mAP if metric == "map" else rank1
    w_part, w_reid = float(cfg.TEST.SELECT_PART_WT), float(cfg.TEST.SELECT_REID_WT)
    score = (w_part * mass + w_reid * float(reid)) / (w_part + w_reid)
    logger.info("Validation Results - Epoch: {} | model selection score {:.1%} = ({:g} x mass on part {:.1%} + "
                "{:g} x ReID {} {:.1%}) / {:g}  [pointing {:.1%}, ReID rank1 {:.1%}, mAP {:.1%}]".format(
                    epoch, score, w_part, mass, w_reid, cfg.TEST.SELECT_REID_METRIC, float(reid), w_part + w_reid,
                    pointing, float(rank1), float(mAP)))
    if rank_writer:
        rank_writer.add_scalar('selection_score', score, epoch)
        mAP_writer.add_scalar('reid_mAP', float(mAP), epoch)
    return score, float(mAP)
