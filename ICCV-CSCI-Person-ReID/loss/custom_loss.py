import math
import torch 
import torch.nn as nn 

from torch.nn import functional as F
from tools.utils import rearrange
import torch.distributed as dist 




class Motion_loss(nn.Module):
    
    def __init__(self, debug=None):
        super(Motion_loss, self).__init__()
        self.debug = debug

    def forward(self, x):
        # x --> B , T, C
        # for i in range(x.shape[1]):x[:,i] = x[:,i] * 0 + i
        # x[:,0] = x[:,0] * 0 + 0
        # x[:,1] = x[:,1] * 0 + 1 
        delta = 1
        shifted_left = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        # shifted_left[0,:,0] tensor([0., 0., 1., 2., 3., 4., 5., 6.], device='cuda:0', grad_fn=<SelectBackward0>)

        shifted_right = torch.cat([x[:, 1:], x[:, -1:]], dim=1)
        # tensor([1., 2., 3., 4., 5., 6., 7., 7.], device='cuda:0', grad_fn=<SelectBackward0>)

        # shifted_left = torch.cat([x[:, -1][:,None,:], x[:, :-1]], dim=1) # t=3 | t = 0,1,2   ==> 3,0,1,2
        # shifted_left[0,:,0] tensor([3., 0., 1., 2.], device='cuda:0', grad_fn=<SelectBackward0>)
        
        # shifted_right = torch.cat([x[:, 1:], x[:, 0][:,None,:]], dim=1) # t=1,2,3 | t = 3  ==> 1 2 3 3
        # shifted_right[0,:,0] tensor([1., 2., 3., 0.], device='cuda:0', grad_fn=<SelectBackward0>)
        
        # Compute central difference derivative
        central_diff = torch.abs(shifted_right - shifted_left) / 2.0
        # C = torch.mean(torch.mean(torch.mean(central_diff, 1),1))
        C = central_diff.mean(1).mean(1).mean()
        
        # V = torch.mean(torch.mean(b, 1))
        V = x.var(1).mean(1).mean()
        
        L = C+V
        loss = 1/(L+delta)
        if self.debug:print(f" Loss : {loss.item()} C: {C.item()} V: {V.item()}")
        return loss


class KL_Loss():
    def __init__(self,tau=0.8, lambda1=0.64):
        self.tau = tau
        self.lambda1 = lambda1
        
    def single_element_loss(self, teacher, student, reduction=None):
        distillation_loss = F.kl_div(
            F.log_softmax(student / self.tau, dim=-1),
            F.log_softmax(teacher / self.tau, dim=-1),
            reduction=reduction, log_target=True ) * (self.tau * self.tau) / student.numel()
        return self.lambda1 * distillation_loss

    def __call__(self, teacher, student, reduction="sum", **misc):
        return self.single_element_loss(teacher, student, reduction=reduction)
        
class MSE():
    def __init__(self, mode="l2", use_square=True, mean=True):
        self.use_square = use_square
        self.mode = mode
        if mode == None:
            self.mode = "l2"
        self.mean = mean

    def __call__(self, x, y):
        x = F.normalize(x, p=2, dim=-1)
        y = F.normalize(y, p=2, dim=-1)
        if self.mode == "l2":
            diff = x - y 
            diff = (diff ** 2).sum(-1)
            if self.mean:
                if self.use_square:
                    return diff.mean()
                else:
                    return (diff ** 0.5).mean()    
            else:
                if self.use_square:
                    return diff
                else:
                    return (diff ** 0.5)
        elif self.mode == "cosine":
            cosine = x * y 
            cosine = (cosine).sum(-1)
            diff = 1 - cosine
            if self.mean:
                return diff.mean()    
            else:
                return diff

class Cosine_Disentangle():
    def __init__(self, ):
        self.cosine_product = nn.CosineSimilarity(-1)
        self.rectifier = nn.ReLU() 

    def __call__(self, x, y):
        # x.y --> 0 ==> x || y  90, perpendicular
        loss = self.cosine_product(x, y)
        loss = loss.abs().mean()
        # loss = self.rectifier(loss).mean()
        return loss 
        

class Cosine_Similarity():
    def __init__(self, ):
        self.cosine_product = nn.CosineSimilarity(-1)
        self.rectifier = nn.ReLU() 

    def __call__(self, x, y):
        # x.y --> 0 ==> x || y  90, perpendicular
        loss = self.cosine_product(x, y)
        loss = (1 - loss.abs()).mean()
        # loss = self.rectifier(loss).mean()
        return loss 
        

            
class Diverse_Loss(nn.Module):
    r"""Part diversity loss of PAT.
    Li et al., "Diverse Part Discovery: Occluded Person Re-identification with
    Part-Aware Transformer", CVPR 2021 (arXiv:2106.04095), Sec. 3.2, Eq. (11):

        L_div = 1 / (K (K - 1)) * sum_{i=1..K} sum_{j=1..K, j != i}
                    < f_i , f_j > / ( ||f_i||_2 * ||f_j||_2 )

    i.e. the mean *signed* cosine similarity over all ordered pairs (i, j),
    i != j, of the K part features. It is added to the total loss with weight 1
    (Eq. (13): L_PAT = L_En + L_div + L_dis). Range: [-1/(K-1), 1]; 1 when all
    parts are identical, 0 when they are mutually orthogonal.

    Args:
        eps: lower bound on the L2 norm used in normalisation.
        reduction: "mean" (average of the per-sample losses) or "none"
            (per-sample losses, shape (B,)).

    forward(x, mask=None):
        x:    (B, K, D) part vectors, or (K, D) for one shared set (e.g. the
              learnable prototypes), or (B, K, *spatial) such as (B, P, H, W)
              part attention maps, which are flattened to (B, K, H*W).
        mask: optional bool (B, K) (or (K,)) marking valid parts. Pairs that
              involve an invalid part are excluded and each sample is averaged
              over its own valid pairs; samples with no valid pair are ignored
              by the "mean" reduction (and give 0 with "none"). With mask=None
              this is exactly Eq. (11). K = 1 (no pairs) gives 0.
    Computed in float32 with autocast disabled, so it is AMP safe.
    """

    def __init__(self, eps=1e-8, reduction="mean"):
        super(Diverse_Loss, self).__init__()
        assert reduction in ("mean", "none")
        self.eps = eps
        self.reduction = reduction

    def forward(self, x, mask=None):
        if x.ndim == 2:
            x = x.unsqueeze(0)                     # (K, D): one shared set
        elif x.ndim > 3:
            x = x.flatten(2)
        B, K, D = x.shape

        with torch.autocast(device_type=x.device.type, enabled=False):
            x = F.normalize(x.float(), p=2, dim=-1, eps=self.eps)
            sim = torch.bmm(x, x.transpose(1, 2))  # (B, K, K) cosine similarities

            pair_mask = ~torch.eye(K, dtype=torch.bool, device=x.device).unsqueeze(0)  # i != j
            if mask is not None:
                mask = mask.to(device=x.device, dtype=torch.bool).expand(B, K)
                pair_mask = pair_mask & mask.unsqueeze(2) & mask.unsqueeze(1)
            pair_mask = pair_mask.expand(B, K, K)

            n_pairs = pair_mask.sum(dim=(1, 2))  # K(K-1) when unmasked
            per_sample = (sim * pair_mask).sum(dim=(1, 2)) / n_pairs.clamp(min=1)

            if self.reduction == "none":
                return per_sample
            valid = (n_pairs > 0).float()
            return (per_sample * valid).sum() / valid.sum().clamp(min=1)




def _part_valid(heatmap, part_mask):
    """(B, P) bool: part annotated (part_mask / heatmap_exists) and its heatmap has some mass. An annotated
    but invisible part (all-zero heatmap, e.g. cropped out or fully erased by RandomErasing) gives no
    location to match and is left out."""
    valid = heatmap.flatten(2).amax(-1) > 0
    if part_mask is not None:
        valid = valid & part_mask.to(device=heatmap.device, dtype=torch.bool)
    return valid


# > 0 in float32 (smallest normal ~1.2e-38): floor for log of the (constant) target distribution
_TINY = 1e-30

# floor on log attention: exp(-1e4) is 0 like exp(-inf), but finite, so no inf - inf / 0 * inf = NaN
_LOG_FLOOR = -1e4

def _log_patch_dist(log_atten, valid):
    """log_atten (B, P, h, w): log of the part-token rows of the softmax attention, patch columns only
    (DinoV3_Parts train output), so exp of a row sums to the mass on the patches (<= 1; the rest went to
    cls / register / part tokens).
    Returns log p (B, P, N), p = attention renormalised over the patches, and log mass (B, P).
    Everything stays in log space (logsumexp), so a map whose softmax underflowed to exactly 0 on every
    patch (collapsed onto the prefix tokens) still has a finite log p / log mass and a non-zero gradient to
    the attention logits; working on probabilities, d/d logit = p * (...) = 0 there.
    valid (B, P) bool (_part_valid): the maps of invalid parts are replaced by 0 before any math, so a
    non-finite value there (e.g. fp16 overflow) cannot turn into a NaN gradient (the losses mask invalid parts
    with where(), but 0 * NaN = NaN in backward). Valid maps are floored at _LOG_FLOOR, so -inf on a patch
    gives 0 attention there instead of inf / NaN; the floor's gradient is 0 only below -1e4, which
    log_softmax of finite logits does not reach in practice. A NaN in a valid map still propagates (and
    GradScaler skips that step)."""
    L = log_atten.float().flatten(2).clamp(min=_LOG_FLOOR)
    L = torch.where(valid.to(L.device).unsqueeze(-1), L, torch.zeros_like(L))
    log_mass = torch.logsumexp(L, dim=-1)
    return L - log_mass.unsqueeze(-1), log_mass


def _part_means(per_part, valid):
    # (B, P) loss -> mean over the valid samples of each part (P,) and which parts have one (P,) bool
    valid = valid.float()
    n = valid.sum(0)                                                        # P: valid samples per part
    return (per_part * valid).sum(0) / n.clamp(min=1), n > 0


def _masked_mean(per_part, valid, part_weight=None):
    # part-balanced mean of a (B, P) loss: mean over the valid samples of each part, then over the parts with at
    # least one valid sample, so a part counts the same however often it is labelled (Eyes / Mouth appear ~2x as
    # often as Tail / Legs / Wings). 0 (still in the graph) when nothing is valid.
    # part_weight (P,), optional (e.g. part_score_weights): renormalised to mean 1 over the parts present, so it
    # moves weight between parts without changing the loss scale. No gradient flows into it.
    part_mean, present = _part_means(per_part, valid)
    present = present.float()
    w = present
    if part_weight is not None:
        w = part_weight.detach().to(part_mean) * present
        w = w * present.sum() / w.sum().clamp(min=1e-12)
    return (w * part_mean).sum() / present.sum().clamp(min=1)




class Part_Score_Loss(nn.Module):
    r"""Trains DinoV3_Parts.Parts_score to predict how well each part is localised.

    part_score (P,) logits; target (P,) in [0, 1], the batch pointing hit rate of each part (part_pointing);
    present (P,) bool. A better-localised part has a higher
    target, so sigmoid(score) rises and part_score_weights lowers that part's weight. BCE with logits, mean
    over the parts present in the batch; the target is detached, so only the score learns here.
    The target is clamped to [target_clamp, 1 - target_clamp]: a part hit in every batch (target 1) would
    otherwise push its logit up without bound, its weight to ~0, and take thousands of steps to come back.
    """

    def __init__(self, target_clamp=0.05):
        super().__init__()
        self.target_clamp = target_clamp

    def forward(self, part_score, target, present):
        with torch.autocast(device_type=part_score.device.type, enabled=False):
            target = target.detach().float().clamp(self.target_clamp, 1 - self.target_clamp).expand_as(part_score)
            bce = F.binary_cross_entropy_with_logits(part_score.float(), target, reduction='none')
            present = present.float().expand_as(part_score)
            return (bce * present).sum() / present.sum().clamp(min=1)


class Part_KL_Loss(nn.Module):
    r"""Label-smoothed KL divergence between a part's heatmap and its attention over the patches.

    log_atten (B, P, h, w): log part-token -> patch attention (DinoV3_Parts train output); heatmap (B, P, H, W)
    in [0, 1], pooled to (h, w) by area. Per valid part:
        p = atten / sum(atten),  atten = exp(log_atten)          (distribution over the h*w patches)
        t = (1 - smoothing) * heatmap / sum(heatmap) + smoothing / (h*w)
        L = KL(t || p) = sum_i t_i (log t_i - log p_i)
    KL(target || attention) is mass covering: the cost of a patch is weighted by its target t_i, so attention
    missing from the heatmap is penalised strongly (log p_i -> -inf), while attention on patches outside it
    only costs through the small uniform share `smoothing / (h*w)`.

    Jensen_Shannon_div=True uses the Jensen-Shannon divergence instead:
        M = (t + p) / 2,   L = JS(t, p) = 1/2 KL(t || M) + 1/2 KL(p || M)        in [0, log 2]
    It is symmetric and bounded: attention far off the heatmap costs at most log 2 instead of growing
    without bound, but attention on patches outside the heatmap is penalised as much as missing ones
    (the KL default is the asymmetric, lenient-outside choice).
    Being bounded, JS saturates: once the map has (almost) no mass on the heatmap patches its gradient goes
    to 0 (as in the original GAN loss), so a confidently wrong part is never pulled back. js_kl_grad adds
    js_kl_grad * grad KL(t || p) to the gradient (straight-through: + js_kl_grad * (KL - KL.detach())), which
    does not vanish there; the returned value stays the JS, bounded and comparable across runs. 0 = plain JS.

    log p is computed in log space (_log_patch_dist), so a sharp map on the wrong patch, or one whose softmax
    underflowed to 0 on every patch, still gets a gradient. The map is renormalised over the patches, so this loss ignores how much attention leaks to
    the prefix tokens: Part_Drain_Loss handles that.
    Part-balanced mean (_masked_mean, optionally weighted by part_weight (P,)) over valid parts
    (_part_valid: part_mask True and a non-empty heatmap). float32, autocast off.
    """

    def __init__(self, smoothing=0.2, eps=1e-8, Jensen_Shannon_div=None, js_kl_grad=0.1):
        super().__init__()
        assert 0 <= smoothing < 1 and js_kl_grad >= 0
        self.smoothing = smoothing
        self.eps = eps                # only for normalising the (constant) target
        self.Jensen_Shannon_div = Jensen_Shannon_div
        self.js_kl_grad = js_kl_grad

    def forward(self, log_atten, heatmap, part_mask=None, part_weight=None):
        with torch.autocast(device_type=log_atten.device.type, enabled=False):
            # log_atten: B, P, h, w (patch grid)  ||  heatmap: B, P, 224, 224 -> area-pooled to h, w
            heatmap = heatmap.float().to(log_atten.device)
            hm = F.adaptive_avg_pool2d(heatmap, log_atten.shape[-2:]).flatten(2)      # B, P, N
            valid = _part_valid(heatmap, part_mask)
            log_p, _ = _log_patch_dist(log_atten, valid)                               # B, P, N
            N = log_p.shape[-1]
            T = hm / hm.sum(-1, keepdim=True).clamp(min=self.eps)
            T = (1 - self.smoothing) * T + self.smoothing / N
            log_t = T.clamp(min=_TINY).log()           # target: no gradient, 0 * log(_TINY) = 0
            kl = (T * (log_t - log_p)).sum(-1)                                      # KL(T || P)
            if self.Jensen_Shannon_div:
                # JS(T, P) = 1/2 KL(T || M) + 1/2 KL(P || M),  M = (T + P) / 2;  bounded in [0, log 2]
                log_m = torch.logaddexp(log_t, log_p) - math.log(2)
                div = 0.5 * ((T * (log_t - log_m)).sum(-1) + (log_p.exp() * (log_p - log_m)).sum(-1))
                if self.js_kl_grad:
                    # value = JS, gradient = grad JS + js_kl_grad * grad KL (non-saturating)
                    div = div + self.js_kl_grad * (kl - kl.detach())
            else:
                div = kl
            # where() (not just a 0 weight) keeps NaN / inf of excluded maps out of the gradient
            div = torch.where(valid, div, torch.zeros_like(div))
            return _masked_mean(div, valid, part_weight)


class Part_Focal_Loss(nn.Module):
    r"""Soft-target focal loss on each patch: the heatmap patches must score high, the rest are only
    lightly pushed down.

    log_atten (B, P, h, w) (log attention, DinoV3_Parts train output) is turned into a per-patch score
    relative to uniform attention (atten = exp(log_atten)):
        r = atten * h*w / sum(atten),   p = r / (1 + r) = sigmoid(log r)
    so uniform attention gives p = 0.5, a patch holding a large share of the part's attention goes to 1
    and an ignored patch to 0. heatmap (B, P, H, W) is max-pooled to (h, w): y = 1 on a patch holding the
    part's peak. Per patch, with y as a soft positive weight (CornerNet / CenterNet penalty-reduced focal loss):
        pos = - y * (1 - p)^gamma * log(p)
        neg = - neg_weight * (1 - y)^beta * p^gamma * log(1 - p)
    summed over patches and divided by sum(y). neg_weight (0.1) keeps attention outside the heatmap cheap,
    (1 - y)^beta spares patches near the part, and p^gamma ignores patches already attended to little.
    log p and log(1 - p) are logsigmoid(+-log r), with log r from _log_patch_dist (log space), so a heatmap
    patch the map ignores still gets a gradient, even where its attention underflowed to 0. Renormalised over the patches: leakage to the prefix
    tokens is Part_Drain_Loss's job.
    Part-balanced mean (_masked_mean, optionally weighted by part_weight (P,)) over valid parts
    (_part_valid: part_mask True and a non-empty heatmap). float32, autocast off.
    """

    def __init__(self, gamma=2.0, beta=4.0, neg_weight=0.1):
        super().__init__()
        self.gamma, self.beta, self.neg_weight = gamma, beta, neg_weight

    def forward(self, log_atten, heatmap, part_mask=None, part_weight=None):
        with torch.autocast(device_type=log_atten.device.type, enabled=False):
            heatmap = heatmap.float().to(log_atten.device)
            y = F.adaptive_max_pool2d(heatmap, log_atten.shape[-2:]).flatten(2).clamp(0, 1)   # B, P, N
            valid = _part_valid(heatmap, part_mask)
            log_p, _ = _log_patch_dist(log_atten, valid)
            z = log_p + math.log(log_p.shape[-1])                  # log r, 0 = uniform
            pos = -y * torch.sigmoid(-z).pow(self.gamma) * F.logsigmoid(z)
            neg = -self.neg_weight * (1 - y).pow(self.beta) * torch.sigmoid(z).pow(self.gamma) * F.logsigmoid(-z)
            loss = (pos + neg).sum(-1) / y.sum(-1).clamp(min=1)                            # B, P
            loss = torch.where(valid, loss, torch.zeros_like(loss))
            return _masked_mean(loss, valid, part_weight)


class Part_Drain_Loss(nn.Module):
    r"""Penalises a visible part whose token sends its attention to the prefix tokens (cls / registers /
    other part tokens) instead of the patches. KL / focal renormalise the map over the patches, so they
    cannot see this, and a part token can otherwise settle on an attention sink.

    log mass = logsumexp of log_atten (B, P, h, w) over the patches (mass <= 1). Per valid part (_part_valid):
        L = relu(log(min_mass) - log(mass))
    0 while at least `min_mass` of the attention is on the patches, then -log(mass) up to a constant: the
    gradient on the logits is the prefix share, so it does not vanish when nearly all mass has drained.
    log mass comes from the logits (log space), so this holds even when the patch softmax underflowed to 0;
    computed as log(sum(atten)) it would be log(0 + tiny) with a zero gradient.
    Parts that are absent or not labelled are free to use the sink. Part-balanced mean (_masked_mean).
    float32, autocast off.
    """

    def __init__(self, min_mass=0.5):
        super().__init__()
        assert 0 < min_mass <= 1
        self.log_min_mass = math.log(min_mass)

    def forward(self, log_atten, heatmap, part_mask=None):
        with torch.autocast(device_type=log_atten.device.type, enabled=False):
            valid = _part_valid(heatmap.to(log_atten.device), part_mask)
            _, log_mass = _log_patch_dist(log_atten, valid)                            # B, P
            loss = F.relu(self.log_min_mass - log_mass)
            loss = torch.where(valid, loss, torch.zeros_like(loss))
            return _masked_mean(loss, valid)
