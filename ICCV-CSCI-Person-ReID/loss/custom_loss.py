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
            return 0 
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




def _part_valid(heatmap, part_mask, atten_mass=None, min_mass=None):
    """(B, P) bool: part annotated (part_mask / heatmap_exists) and its heatmap has some mass. An annotated
    but invisible part (all-zero heatmap) gives no location to match and is left out.
    With atten_mass (B, P), the attention's mass on the patches: maps with mass <= min_mass are left out
    too. Normalising such a map is not a distribution: its gradient vanishes under the eps clamps (KL,
    focal) or explodes as 1 / eps (JS). Returns (valid, no_mass), no_mass = annotated parts dropped for it."""
    valid = heatmap.flatten(2).amax(-1) > 0
    if part_mask is not None:
        valid = valid & part_mask.to(device=heatmap.device, dtype=torch.bool)
    if atten_mass is None:
        return valid
    no_mass = valid & ~(atten_mass > min_mass)
    return valid & ~no_mass, no_mass


def _masked_mean(per_part, valid):
    # mean over valid (sample, part) pairs; 0 (still in the graph) when none is valid
    valid = valid.float()
    return (per_part * valid).sum() / valid.sum().clamp(min=1)


class Part_KL_Loss(nn.Module):
    r"""Label-smoothed KL divergence between a part's heatmap and its attention over the patches.

    atten (B, P, h, w): part-token -> patch attention (DinoV3_Parts); heatmap (B, P, H, W) in [0, 1], pooled
    to (h, w) by area. Per valid part:
        p = atten / sum(atten)                                  (distribution over the h*w patches)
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

    A large `smoothing` (0.2) keeps the target very soft. Mean over valid parts: part_mask (heatmap_exists) True,
    a non-empty heatmap, and attention mass on the patches > min_mass (see _part_valid; count in n_no_mass).
    Computed in float32 with autocast off.
    """

    def __init__(self, smoothing=0.2, eps=1e-8, Jensen_Shannon_div=None, min_mass=1e-6):
        super().__init__()
        assert 0 <= smoothing < 1
        self.smoothing = smoothing
        self.eps = eps
        self.min_mass = min_mass      # attention maps with less mass on the patches are left out
        self.n_no_mass = 0            # annotated parts left out for that in the last call (for logging)
        self.Jensen_Shannon_div = Jensen_Shannon_div

    def forward(self, atten, heatmap, part_mask=None):
        with torch.autocast(device_type=atten.device.type, enabled=False):
            # atten :; B, P, 14, 14  heatmap : B, P, 224, 224
            atten, heatmap = atten.float(), heatmap.float().to(atten.device)
            # hm :; heatmap (B, P, 224, 224) --> heatmap (B, P, 14, 14)
            hm = F.adaptive_avg_pool2d(heatmap, atten.shape[-2:]).flatten(2)      # B, P, N
            A = atten.flatten(2).clamp(min=0)                                     # B, P, N  
            N = A.shape[-1]
            mass = A.sum(-1)                                                       # B, P
            P = A / mass.unsqueeze(-1).clamp(min=self.eps)
            T = hm / hm.sum(-1, keepdim=True).clamp(min=self.eps)
            T = (1 - self.smoothing) * T + self.smoothing / N                    
            if self.Jensen_Shannon_div:
                # JS(T, P) = 1/2 KL(T || M) + 1/2 KL(P || M),  M = (T + P) / 2;  bounded in [0, log 2]
                M = 0.5 * (T + P)
                div = 0.5 * (self._kl(T, M) + self._kl(P, M))
            else:
                div = self._kl(T, P)                                                    # KL(T || P)
            valid, no_mass = _part_valid(heatmap, part_mask, mass, self.min_mass)
            self.n_no_mass = int(no_mass.sum())
            # where() (not just a 0 weight) keeps NaN / inf of excluded maps out of the gradient
            return _masked_mean(torch.where(valid, div, torch.zeros_like(div)), valid)

    def _kl(self, a, b):
        # KL(a || b) over the last dim -> B, P. a * log(clamp(a)) gives 0 * log 0 = 0 with a finite gradient
        # (torch.xlogy has an infinite one at 0; attention can underflow to exactly 0 in fp16)
        return (a * (a.clamp(min=self.eps).log() - b.clamp(min=self.eps).log())).sum(-1)


class Part_Focal_Loss(nn.Module):
    r"""Soft-target focal loss on each patch: the heatmap patches must score high, the rest are only
    lightly pushed down.

    atten (B, P, h, w) is turned into a per-patch score relative to uniform attention:
        r = atten * h*w / sum(atten),   p = r / (1 + r)
    so uniform attention gives p = 0.5, a patch holding a large share of the part's attention goes to 1
    and an ignored patch to 0. heatmap (B, P, H, W) is max-pooled to (h, w): y = 1 on a patch holding the
    part's peak. Per patch, with y as a soft positive weight (CornerNet / CenterNet penalty-reduced focal loss):
        pos = - y * (1 - p)^gamma * log(p)
        neg = - neg_weight * (1 - y)^beta * p^gamma * log(1 - p)
    summed over patches and divided by sum(y). neg_weight (0.1) keeps attention outside the heatmap cheap,
    (1 - y)^beta spares patches near the part, and p^gamma ignores patches already attended to little.
    Mean over valid parts: part_mask (heatmap_exists) True, a non-empty heatmap, and attention mass on the
    patches > min_mass (see _part_valid; count in n_no_mass). float32, autocast off.
    """

    def __init__(self, gamma=2.0, beta=4.0, neg_weight=0.1, eps=1e-6, min_mass=1e-6):
        super().__init__()
        self.gamma, self.beta, self.neg_weight, self.eps = gamma, beta, neg_weight, eps
        self.min_mass = min_mass      # attention maps with less mass on the patches are left out
        self.n_no_mass = 0            # annotated parts left out for that in the last call (for logging)

    def forward(self, atten, heatmap, part_mask=None):
        with torch.autocast(device_type=atten.device.type, enabled=False):
            atten, heatmap = atten.float(), heatmap.float().to(atten.device)
            y = F.adaptive_max_pool2d(heatmap, atten.shape[-2:]).flatten(2).clamp(0, 1)   # B, P, N
            A = atten.flatten(2).clamp(min=0)
            mass = A.sum(-1)                                                       # B, P
            R = A * A.shape[-1] / mass.unsqueeze(-1).clamp(min=self.eps)                 # 1 = uniform
            P = (R / (1 + R)).clamp(self.eps, 1 - self.eps)
            pos = -y * (1 - P).pow(self.gamma) * P.log()
            neg = -self.neg_weight * (1 - y).pow(self.beta) * P.pow(self.gamma) * (1 - P).log()
            loss = (pos + neg).sum(-1) / y.sum(-1).clamp(min=1)                            # B, P
            valid, no_mass = _part_valid(heatmap, part_mask, mass, self.min_mass)
            self.n_no_mass = int(no_mass.sum())
            return _masked_mean(torch.where(valid, loss, torch.zeros_like(loss)), valid)
