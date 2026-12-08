
import torch 
import torch.nn as nn
import torch.nn.functional as F


from loss.custom_loss import _part_means

def part_score_weights(part_score, gamma=1.0, min_weight=1e-3):
    """Loss weights from DinoV3_Parts.Parts_score logits (P,): sigmoid(score) estimates how well a part is
    localised (high = well localised), weight = max((1 - sigmoid(score))^gamma, min_weight), so well-localised
    parts get less weight and badly localised ones more; min_weight is the floor on the final weight.
    gamma = 0 gives equal weights. No gradient."""
    s = torch.sigmoid(part_score.detach().float())
    return (1 - s).pow(gamma).clamp(min=min_weight)



@torch.no_grad()
def part_pointing(atten, heatmap, part_mask=None, region_thr=0.5, eps=1e-8):
    """Per-part pointing hit rate of a batch, as in processor.eval_animals.heatmap_metrics: a map hits if its
    most attended patch lies in the part region (max-pooled heatmap >= region_thr * its peak); tied maxima
    count as the share of the tied patches in the region; a map with no attention mass is a miss.
    atten (B, P, h, w), heatmap (B, P, H, W), part_mask (B, P). Returns hit rate (P,) and present (P,) bool
    (part labelled and visible in at least one sample). Size-independent, unlike the loss values."""
    a = atten.detach().float().flatten(2).clamp(min=0)                                   # B, P, N
    y = F.adaptive_max_pool2d(heatmap.float().to(a.device), atten.shape[-2:]).flatten(2)
    peak = y.amax(-1, keepdim=True)
    valid = peak.squeeze(-1) > 0
    if part_mask is not None:
        valid = valid & part_mask.to(device=a.device, dtype=torch.bool)
    region = (y >= region_thr * peak) & (peak > 0)
    top = a == a.amax(-1, keepdim=True)
    hit = (top & region).sum(-1).float() / top.sum(-1).float()
    hit = torch.where(a.sum(-1) > eps, hit, torch.zeros_like(hit))                     # no attention: miss
    return _part_means(torch.where(valid, hit, torch.zeros_like(hit)), valid)



@torch.no_grad()
def part_mass(atten, heatmap, part_mask=None, region_thr=0.5, eps=1e-8):
    """Per-part 'mass on part' of a batch, as processor.eval_animals.heatmap_metrics: the share of a map's patch
    attention that falls in the part region (max-pooled heatmap >= region_thr * its peak). Unlike pointing it
    falls when the attention spreads over the image, even if the peak is right. A map with no attention mass
    scores 0. atten (B, P, h, w) attention probabilities (need not sum to 1: renormalised over the patches),
    heatmap (B, P, H, W), part_mask (B, P). Returns mean mass (P,) over the valid maps of each part and
    present (P,) bool (part labelled and visible in at least one sample)."""
    a = atten.detach().float().flatten(2).clamp(min=0)                                   # B, P, N
    y = F.adaptive_max_pool2d(heatmap.float().to(a.device), atten.shape[-2:]).flatten(2)
    peak = y.amax(-1, keepdim=True)
    valid = peak.squeeze(-1) > 0
    if part_mask is not None:
        valid = valid & part_mask.to(device=a.device, dtype=torch.bool)
    region = (y >= region_thr * peak) & (peak > 0)
    total = a.sum(-1)
    mass = (a * region).sum(-1) / total.clamp(min=eps)
    mass = torch.where(total > eps, mass, torch.zeros_like(mass))                       # no attention: 0
    return _part_means(torch.where(valid, mass, torch.zeros_like(mass)), valid)
