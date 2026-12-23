# ---------------------------------------------------------------------------
# DINOv3 backbone (https://arxiv.org/abs/2508.10104)
# Self-contained port of timm's Eva-based DINOv3 (timm>=1.0.20), so it works with
# the installed timm. Parameter names match the timm-hosted HF checkpoints
# (timm/vit_*_patch16_dinov3.lvd1689m) exactly, so every checkpoint tensor loads.
# ---------------------------------------------------------------------------

from functools import partial
from typing import Callable, Optional, Tuple, Union
import random 
import math 

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from einops import rearrange, repeat


from timm.layers import Mlp, SwiGLU, DropPath, trunc_normal_, resample_abs_pos_embed, to_2tuple
from timm.models.registry import register_model
from model.utils import pooling

from tools.utils import save_tensor_as_image, overlay_heatmap, normalize

__all__ = ['DinoV3']


def _rope_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope_half(x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
    sin_emb, cos_emb = emb.chunk(2, -1)
    return x * cos_emb + _rope_rotate_half(x) * sin_emb


class RotaryEmbeddingDinoV3(nn.Module):
    """DINOv3 RoPE: 0.5-centred coords normalised per axis to [-1, 1], periods = temperature ** (2i / (dim/2)),
    'rotate-half' layout. Numerically matches timm.layers.RotaryEmbeddingDinoV3 (no train-time coord augs)."""

    def __init__(self, dim: int, temperature: float = 100.0):
        super().__init__()
        self.dim = dim
        n = dim // 4
        exponents = 2.0 * torch.arange(n, dtype=torch.float32) / (dim // 2)
        self.register_buffer('periods', temperature ** exponents, persistent=False)
        self._cache = {}

    def get_embed(self, H: int, W: int) -> torch.Tensor:
        key = (H, W, self.periods.device)
        emb = self._cache.get(key)
        if emb is None:
            device = self.periods.device
            coords_h = torch.arange(0.5, H, device=device, dtype=torch.float32) / H
            coords_w = torch.arange(0.5, W, device=device, dtype=torch.float32) / W
            coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'), dim=-1).flatten(0, 1)
            coords = 2.0 * coords - 1.0                                          # (HW, 2)
            angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]
            angles = angles.flatten(1).tile(2)                                   # (HW, dim)
            emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)      # (HW, 2*dim)
            self._cache[key] = emb
        return emb


class DinoV3PatchEmbed(nn.Module):
    def __init__(self, patch_size=16, in_chans=3, embed_dim=1024):
        super().__init__()
        self.patch_size = to_2tuple(patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)                      # B C H W
        H, W = x.shape[-2:]
        return x.flatten(2).transpose(1, 2), H, W



# Efficient implementation equivalent to the following:
def scaled_dot_product_attention(query, key, value, dropout_p=0.0, scale=None) -> torch.Tensor:
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    attn_weight = query @ key.transpose(-2, -1) * scale_factor
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    return attn_weight @ value, attn_weight.mean(1)


class DinoV3Attention(nn.Module):
    MASK_LOGIT = -1e9   # logit of a masked key in log_prefix_attention (exp -> exactly 0)

    def __init__(self, dim, num_heads, qkv_bias=False, attn_drop=0., proj_drop=0., num_prefix_tokens=5, return_atten=None):
        super().__init__()
        self.num_heads = num_heads
        self.num_prefix_tokens = num_prefix_tokens
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            # DINOv3 keeps the k bias fixed at zero
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.register_buffer('k_bias', torch.zeros(dim), persistent=False)
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = self.k_bias = self.v_bias = None
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.return_atten = return_atten

    

    def log_prefix_attention(self, q, k, attn_mask=None):
        """Log of the head-mean attention of the prefix-token queries (cls / registers / part tokens) over all
        tokens: B x num_prefix_tokens x N, float32, without dropout. Same logits as scaled_dot_product_attention
        (computed in fp32 here), but log_softmax instead of softmax: the softmax underflows to exactly 0 (~100 below the row max) and a 0
        has no gradient, so a part map collapsed onto the prefix tokens could not be pulled back by the part
        losses; in log space it stays finite and so does its gradient. Only the prefix rows are computed."""
        npt = self.num_prefix_tokens
        # fp32 even under autocast (only npt rows, cheap): fp16 q @ k^T can overflow to inf -> NaN in log_softmax
        with torch.autocast(device_type=q.device.type, enabled=False):
            logits = (q[:, :, :npt].float() * (1 / math.sqrt(q.size(-1)))) @ k.float().transpose(-2, -1)  # B, H, npt, N
            if attn_mask is not None:
                # finite fill, not -inf: logsumexp over heads of an all -inf column gives NaN in backward
                logits = logits.masked_fill(~attn_mask[:npt], self.MASK_LOGIT)
            log_attn = torch.log_softmax(logits, dim=-1)
        return torch.logsumexp(log_attn, dim=1) - math.log(log_attn.shape[1])       # log mean over heads

    def forward(self, x, rope=None, attn_mask=None):
        """attn_mask: optional N x N bool, True = query (row) may attend to key (column)."""
        B, N, C = x.shape
        qkv = self.qkv(x)  # module call so LoRA-wrapped qkv (MergedLinear) contributes its update
        if self.q_bias is not None:
            qkv = qkv + torch.cat((self.q_bias, self.k_bias, self.v_bias))
        q, k, v = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        if rope is not None:
            npt = self.num_prefix_tokens
            q = torch.cat([q[:, :, :npt], _apply_rope_half(q[:, :, npt:], rope)], dim=2).type_as(v)
            k = torch.cat([k[:, :, :npt], _apply_rope_half(k[:, :, npt:], rope)], dim=2).type_as(v)
        
        drop = self.attn_drop if self.training else 0.

        if self.return_atten:  
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop)
            # explicit softmax(QK^T) so the weights can be returned
            # x, _ = scaled_dot_product_attention(q, k, v, dropout_p=drop)
            # returned in log space (see log_prefix_attention), prefix-token rows only
            attn_weight = self.log_prefix_attention(q, k, attn_mask)
        else:                  
            # fused kernel, attention weights not materialised          
            x, attn_weight = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop), None

        x = x.transpose(1, 2).reshape(B, N, C)
        if self.return_atten:
            return self.proj_drop(self.proj(x)), attn_weight
        return self.proj_drop(self.proj(x))


class DinoV3Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, proj_drop=0., attn_drop=0.,
                 drop_path=0., init_values=1e-5, norm_layer=None, num_prefix_tokens=5, swiglu_mlp=False, return_atten=None):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = DinoV3Attention(dim, num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop,
                                    proj_drop=proj_drop, num_prefix_tokens=num_prefix_tokens, return_atten=return_atten)
        self.gamma_1 = nn.Parameter(init_values * torch.ones(dim))
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        hidden = int(dim * mlp_ratio)
        if swiglu_mlp:
            # ViT-S+/H+ use SwiGLU with separate gate/x projections (fc1_g / fc1_x), hidden aligned to 8
            hidden = hidden + (-hidden % 8)
            self.mlp = SwiGLU(in_features=dim, hidden_features=hidden, act_layer=nn.SiLU, drop=proj_drop)
        else:
            self.mlp = Mlp(in_features=dim, hidden_features=hidden, act_layer=nn.GELU, drop=proj_drop)
        self.gamma_2 = nn.Parameter(init_values * torch.ones(dim))
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.return_atten = return_atten

    def forward(self, x, rope=None, attn_mask=None):
        out = self.attn(self.norm1(x), rope=rope, attn_mask=attn_mask)
        if self.return_atten:
            out, attn_weight = out
        x = x + self.drop_path1(self.gamma_1 * out)
        x = x + self.drop_path2(self.gamma_2 * self.mlp(self.norm2(x)))
        if self.return_atten:
            return x, attn_weight
        return x


class DinoV3(nn.Module):
    """DINOv3 ViT with the same ReID interface as `Eva` (forward(x, cloth_id) -> (cls_score, feat) in train,
    feat in eval). Accepts any input resolution divisible by the patch size (RoPE is computed per grid)."""

    def __init__(
            self,
            patch_size: int = 16,
            in_chans: int = 3,
            num_classes: int = 1000,
            global_pool: str = 'token',
            embed_dim: int = 1024,
            depth: int = 24,
            num_heads: int = 16,
            mlp_ratio: float = 4.,
            qkv_bias: bool = False,
            num_reg_tokens: int = 4,
            swiglu_mlp: bool = False,
            init_values: float = 1e-5,
            rope_temperature: float = 100.,
            drop_rate: float = 0.,
            proj_drop_rate: float = 0.,
            attn_drop_rate: float = 0.,
            drop_path_rate: float = 0.,
            spatial_avg=None,
            config=None,
            new_params=None, 
            return_atten=None, 
            num_head_tokens = 0, 
            **kwargs,  # absorbs Eva-only args from build_model (cloth, cloth_xishu, img_size, ...)
        ):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-5)
        self.num_classes = num_classes
        self.global_pool = global_pool
        self.num_features = self.embed_dim = embed_dim
        self.num_prefix_tokens = 1 + num_reg_tokens + num_head_tokens
        self.grad_checkpointing = False
        self.return_atten = return_atten

        self.patch_embed = DinoV3PatchEmbed(patch_size, in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.reg_token = nn.Parameter(torch.zeros(1, num_reg_tokens, embed_dim)) if num_reg_tokens else None
        self.rope = RotaryEmbeddingDinoV3(embed_dim // num_heads, temperature=rope_temperature)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            DinoV3Block(embed_dim, num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, proj_drop=proj_drop_rate,
                        attn_drop=attn_drop_rate, drop_path=dpr[i], init_values=init_values,
                        norm_layer=norm_layer, num_prefix_tokens=self.num_prefix_tokens, swiglu_mlp=swiglu_mlp, return_atten=return_atten)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

        self.spatial_avg = spatial_avg
        head_dim = embed_dim
        if spatial_avg:
            head_dim = embed_dim * 2
            self.spatial_pool = pooling.MaxAvgPooling()
            self.fc_norm = norm_layer(head_dim)
        else:
            self.fc_norm = nn.Identity()
        self.head_drop = nn.Dropout(drop_rate)
        self.head = nn.Linear(head_dim, num_classes) if num_classes > 0 else nn.Identity()
        if isinstance(self.head, nn.Linear):
            trunc_normal_(self.head.weight, std=.02)
            nn.init.zeros_(self.head.bias)

        self.student_mode = None
        self.teacher_mode = None
        self.ignore_list = []
        self.new_params = new_params
        if config is not None and not config.MODEL.CLOTH_EMBED:
            self.ignore_list.append("cloth_embed")

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'cls_token', 'reg_token'}

    @torch.jit.ignore
    def no_optimizer(self):
        """Parameter names make_optimizer leaves out: updated by their own optimizer elsewhere."""
        return set()

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.grad_checkpointing = enable

    @torch.jit.ignore
    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=None):
        self.num_classes = num_classes
        if global_pool is not None:
            self.global_pool = global_pool
        in_dim = self.embed_dim * 2 if self.spatial_avg else self.embed_dim
        self.head = nn.Linear(in_dim, num_classes) if num_classes > 0 else nn.Identity()

    def prefix_tokens(self, B):
        """Tokens placed before the patch tokens (no RoPE): [cls, reg...]. Subclasses append their own."""
        to_cat = [self.cls_token.expand(B, -1, -1)]
        if self.reg_token is not None:
            to_cat.append(self.reg_token.expand(B, -1, -1))
        return to_cat

    def attention_mask(self, N, device):
        """N x N bool attention mask (True = may attend) shared by every block, or None (full attention)."""
        return None

    def forward_features(self, x, cloth_id=None):
        x, H, W = self.patch_embed(x)
        self._grid = (H, W)
        x = torch.cat(self.prefix_tokens(x.shape[0]) + [x], dim=1)
        rope = self.rope.get_embed(H, W)
        attn_mask = self.attention_mask(x.shape[1], x.device)

        Atten = []  # attention weights of the blocks built with return_atten
        for blk in self.blocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                out = checkpoint(blk, x, rope, attn_mask, use_reentrant=False)
            else:
                out = blk(x, rope=rope, attn_mask=attn_mask)
            if blk.return_atten:
                x, atten = out
                Atten.append(atten)
            else:
                x = out

        x = self.final_norm(x)
        if self.return_atten:
            return x, Atten
        return x

    def final_norm(self, x):
        return self.norm(x)

    def forward_head(self, x, pre_logits: bool = False):
        if self.global_pool:
            x = x[:, self.num_prefix_tokens:].mean(dim=1) if self.global_pool == 'avg' else x[:, 0]
        x = self.fc_norm(x)
        x = self.head_drop(x)
        return x if pre_logits else self.head(x)

    def forward_spatial_head(self, x, pre_logits: bool = False):
        H, W = self._grid
        x = rearrange(x[:, self.num_prefix_tokens:], "B (H W) C -> B C H W", H=H, W=W)
        x = rearrange(self.spatial_pool(x), "B C 1 1 -> B C")
        x = self.fc_norm(x)
        return self.head_drop(x)

    def forward(self, x, cloth_id=None):
        x = self.forward_features(x, cloth_id)
        if self.spatial_avg:
            feat = self.forward_spatial_head(x, pre_logits=True)  
        else:
            feat = self.forward_head(x, pre_logits=True)
        if not self.training:
            return feat
        return self.head(feat), feat

    def _print_trainable_params(self):
        for name, param in self.named_parameters():
            if param.requires_grad:
                print (" === " , name, param.data.shape)
            

    def load_pretrained_dinov3(self, hf_hub_id: str):
        """Load the timm-hosted DINOv3 checkpoint. Strict: every checkpoint tensor must be consumed and the only
        parameters allowed to stay un-initialised from it are the new ReID classifier / fc_norm."""
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        state_dict = load_file(hf_hub_download(hf_hub_id, filename='model.safetensors'))
        own = self.state_dict()
        bad_shape = [k for k, v in state_dict.items() if k in own and own[k].shape != v.shape]
        if bad_shape:
            raise RuntimeError(f'DINOv3 shape mismatch for: {bad_shape}')
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if self.new_params:
            missing = [e for e in missing if not any(tag in e for tag in self.new_params)]
        new_params = [k for k in missing if not (k.startswith('head.') or k.startswith('fc_norm.'))]
        if unexpected or new_params:
            raise RuntimeError(f'DINOv3 weights not fully loaded. unexpected={unexpected} missing={new_params}')
        print(f'Loaded DINOv3 pretrained weights from {hf_hub_id}: {len(state_dict)}/{len(state_dict)} tensors '
              f'(newly initialised: {missing})')

    def load_param(self, trained_path, load_head=True):
        param_dict = torch.load(trained_path, map_location='cpu')
        for i in param_dict:
            param_key = i.replace('module.', '')
            if param_key in self.ignore_list: continue
            if 'head' in i and (not load_head):
                continue
            self.state_dict()[param_key].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))


class DinoV3_LoRA(DinoV3):
    TRAINABLE = ('head.', 'norm.', 'fc_norm.', 'cls_token', 'reg_token')   # name prefixes trained besides LoRA

    def __init__(self, lora_rank=8, lora_alpha=16, lora_dropout=0.0, lora_mlp=False, qkv_bias=False, train_norms=False, **kwargs):
        super().__init__(qkv_bias=qkv_bias, new_params=['lora'], **kwargs)

        from model.utils.lora import MergedLinear, Linear
        lora = dict(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout, merge_weights=False)

        for name, param in self.named_parameters():
            param.requires_grad = name.startswith(self.TRAINABLE)
        
        if train_norms:   # every LayerNorm (incl. block norm1 / norm2), on top of the trainable prefixes
            for m in self.modules():
                if isinstance(m, nn.LayerNorm):
                    m.requires_grad_(True)

        # LoRA layers freeze their own weight / bias: only lora_A / lora_B train
        for blk in self.blocks:
            # qkv bias (if any) lives in attn.q_bias / attn.v_bias, so the fused linear has none
            blk.attn.qkv = MergedLinear(self.embed_dim, self.embed_dim * 3, enable_lora=[True, True, True],
                                        bias=False, **lora)
            blk.attn.proj = Linear(self.embed_dim, self.embed_dim, **lora)
            if lora_mlp:
                for child, m in list(blk.mlp.named_children()):
                    if isinstance(m, nn.Linear):
                        setattr(blk.mlp, child, Linear(m.in_features, m.out_features, bias=m.bias is not None, **lora))
        self._print_trainable_params()



# Refine and last K layers  :: https://arxiv.org/pdf/2203.02891 
# Diversity loss : https://arxiv.org/pdf/2106.04095
# Label smooth attention segmentation loss : https://openaccess.thecvf.com/content/WACV2023/papers/Somers_Body_Part-Based_Representation_Learning_for_Occluded_Person_Re-Identification_WACV_2023_paper.pdf

# Class token (D = H x Q) to predict heatmap https://arxiv.org/pdf/2104.03516
# Eye 2 Eye Triplet loss : PFD (Wang et al., AAAI 2022)

# heatmap weighted sum in class token
# soft loss as parts labels are noisy
# All parts cross entropy verall 
# cros sanimal parts similarity 
class DinoV3_Parts(DinoV3):
    """DINOv3 + one learnable token per body part: tokens [cls, reg x R, part x P, patches].

    Part attention (part_attention): part token -> patch attention, mean over heads and the last `top_k_atten` blocks.
    Parts_score (P,): learnable logit per part; sigmoid(Parts_score) is trained (loss.custom_loss.Part_Score_Loss)
        towards the part's mass on part, and part_score_weights turns it into the per-part weight of every part
        loss (well localised -> high score -> low weight). Updated by its own Adam (part_score_optimizer).
    Parts_presence: one binary classifier per part on its part token, logit of "part present in the image"
        (trained with BCE against heatmap_exists = meta['part_mask'], masked by meta['presence_mask']).
    ReID feature (fuse_parts): cls + part_scale x presence-gated mean of the part features (no normalisation).
    part_scale (MODEL.PART_SCALE): weight of the part term. 1 = the parts added as they are (default); None = no part
    term, the cls feature alone. part_scale_lr (MODEL.PART_SCALE_LR): None = that weight is fixed (default); a number =
    it is learned, the parameter reid_part_scale starting at part_scale, with LR part_scale_lr x SOLVER.BASE_LR (via
    lr_scale / make_optimizer) and no weight decay. Only a learned weight is a parameter (and a checkpoint key).

    train: (cls_score, feat, part_feats, part_log_atten, part_score, part_presence_logits)
    eval: (part_atten = exp(part_log_atten), part_presence_logits); the ReID feature with eval_reid

    parts_no_cls (MODEL.PARTS_NO_CLS): masked self-attention (every block), each part token attends like a cls
    token to itself and the patches only: not to cls, registers or the other part tokens. cls / registers /
    patches still attend to the part tokens. A part map's patch mass is 1 - its self-attention share, so
    Part_Drain_Loss now only penalises a part that attends mostly to itself.
    """
    def __init__(self, Parts=None, top_k_atten=1, parts_score_lr=1e-2, parts_no_cls=None, part_scale=1.0,
                 part_scale_lr=None, **kwargs):
        assert Parts, "DinoV3_Parts needs the list of part names (cfg.DATA.PARTS)"
        assert part_scale is not None or part_scale_lr is None, \
            "MODEL.PART_SCALE_LR learns the part weight from MODEL.PART_SCALE: set it to a number, not None"
        part_names = list(dict.fromkeys(Parts))  # drop duplicates, keep order: same as ImageDataset_Parts
        super().__init__(new_params=['Parts', 'reid_part_scale', 'parts_norm'], return_atten=True,
                         num_head_tokens=len(part_names), **kwargs)
        # weight of the part term: None (no parts), a fixed number, or a parameter learned from it (part_scale_lr set)
        self.part_scale_lr = part_scale_lr
        self.reid_part_scale = None if part_scale is None else float(part_scale)
        if part_scale_lr is not None:
            self.reid_part_scale = nn.Parameter(torch.tensor(self.reid_part_scale))

        self.part_names = part_names
        self.num_parts = len(part_names)
        self.part_start = self.num_prefix_tokens - self.num_parts   # index of the first part token
        self.Parts = nn.Parameter(torch.zeros(1, self.num_parts, self.embed_dim))
        trunc_normal_(self.Parts, std=.02)
        self.Parts_score = nn.Parameter(torch.zeros(self.num_parts))   # 0 logits = score 0.5 = equal weights
        self.Parts_presence = nn.ModuleList([nn.Linear(self.embed_dim, 1) for _ in range(self.num_parts)])
        self.parts_norm = nn.ModuleList([nn.LayerNorm(self.embed_dim) for _ in range(self.num_parts)])  # one per part token

        # only the last top_k_atten blocks return their (prefix-row) attention
        self.top_k_atten = max(1, min(top_k_atten, len(self.blocks)))
        for i, blk in enumerate(self.blocks):
            blk.return_atten = blk.attn.return_atten = i >= len(self.blocks) - self.top_k_atten

        self.parts_score(parts_score_lr)
        self.parts_no_cls = bool(parts_no_cls)
        # eval only: True -> forward returns the fused ReID feature (as in training) instead of the part attention;
        # set by processor.eval_animals.test_parts_and_reid for the ReID half of the Animal_Parts model selection
        self.eval_reid = False

    def attention_mask(self, N, device):
        if not self.parts_no_cls:
            return super().attention_mask(N, device)
        ps, npt = self.part_start, self.num_prefix_tokens
        mask = torch.ones(N, N, dtype=torch.bool, device=device)
        mask[ps:npt, :npt] = False      # part queries x every prefix key (cls, registers, part tokens) ...
        idx = torch.arange(ps, npt, device=device)
        mask[idx, idx] = True           # ... except itself
        return mask

    def parts_score(self, parts_score_lr):
        self.part_score_optimizer = torch.optim.Adam([self.Parts_score], lr=parts_score_lr)

    @torch.jit.ignore
    def no_weight_decay(self):
        skip = set(super().no_weight_decay()) | {'Parts'}
        if self.part_scale_lr is not None:
            skip.add('reid_part_scale')   # decay would pull the part weight back to 0 (cls-only)
        return skip

    @torch.jit.ignore
    def lr_scale(self):
        """Per-parameter LR factors (x SOLVER.BASE_LR) applied by make_optimizer. With AdamW a parameter moves about one
        LR per step and a stage-2 run has only ~5k-15k steps (B8/K2, 60 epochs, cosine 1e-4 -> 1e-5): at x1
        reid_part_scale could not reach the weight 1 of the plain fusion, hence MODEL.PART_SCALE_LR."""
        return {'reid_part_scale': float(self.part_scale_lr)} if self.part_scale_lr is not None else {}

    @torch.jit.ignore
    def no_optimizer(self):
        # Parts_score has its own Adam in processor.train_fn.train_w_parts
        return set(super().no_optimizer()) | {'Parts_score'}

    def prefix_tokens(self, B):
        return super().prefix_tokens(B) + [self.Parts.expand(B, -1, -1)]

    def part_attention(self, Atten, do_logsum=True):
        """Log attention from part tokens to patch tokens -> B x P x H x W: log of the head- and block-mean
        softmax rows (exp of a row sums to <= 1, the rest is on the prefix tokens). Atten holds log weights of
        the prefix rows (DinoV3Attention.log_prefix_attention), averaged here in log space so nothing underflows to 0."""
        H, W = self._grid
        ps, npt = self.part_start, self.num_prefix_tokens
        L = torch.stack([at[:, ps:npt, npt:] for at in Atten], dim=0)   # top_k_layers, B, Parts, HW
        if do_logsum:
            L = torch.logsumexp(L.float(), dim=0) - math.log(L.shape[0])  # B, P, HW: log mean over blocks
        # return rearrange(L, "B P (H W) -> B P H W", H=H, W=W)
        return rearrange(L, "... (H W) -> ... H W", H=H, W=W)

    def load_pretrained_dinov3(self, hf_hub_id: str):
        super().load_pretrained_dinov3(hf_hub_id)
        for ln in self.parts_norm:   # not in the hub checkpoint: start from its final norm
            ln.load_state_dict(self.norm.state_dict())

    def final_norm(self, x):
        """self.norm on cls / registers / patches, parts_norm[p] (instead of self.norm) on part token p."""
        ps, npt = self.part_start, self.num_prefix_tokens
        parts = torch.stack([ln(x[:, ps + p]) for p, ln in enumerate(self.parts_norm)], dim=1)
        return torch.cat([self.norm(x[:, :ps]), parts, self.norm(x[:, npt:])], dim=1)

    def forward_part_heads(self, x):
        """Part features B x P x D: the part tokens, through the same fc_norm / head_drop as the cls feature."""
        return self.head_drop(self.fc_norm(x[:, self.part_start:self.num_prefix_tokens]))

    def part_presence(self, parts):
        """parts: B x P x D part features -> B x P presence logits (one independent classifier per part)."""
        return torch.cat([clf(parts[:, p]) for p, clf in enumerate(self.Parts_presence)], dim=1)

    def reid_feat(self, x):
        """Global (pre-logits) feature of the backbone output, as in DinoV3.forward."""
        return self.forward_spatial_head(x, pre_logits=True) if self.spatial_avg else self.forward_head(x, pre_logits=True)

    @staticmethod
    def part_gate(presence_logits, valid=None):
        """B x P x 1 fusion weights: detached presence probabilities, x the (P,) mask of the allowed parts."""
        gate = presence_logits.detach().float().sigmoid()
        if valid is not None:
            gate = gate * valid
        return gate.unsqueeze(-1)

    def fuse_parts(self, feat, parts, gate):
        """ReID feature: cls + reid_part_scale x presence-weighted mean of the parts, no normalisation (the unit-norm
        fusion shrank the feature ~20x and cost 10-19 test Rank-1 on iPanda-50). Divided by the total gate, not P, so
        absent parts (gate ~0) do not dilute the present ones; clamp(min=1) lets the part term fade out when (almost)
        no part is present. reid_part_scale None: the cls feature alone."""
        if self.reid_part_scale is None:
            return feat
        part = (parts * gate).sum(1) / gate.sum(1).clamp(min=1.0)
        return feat + self.reid_part_scale * part

    def forward(self, x, cloth_id=None):
        x, Atten = self.forward_features(x, cloth_id)
        Parts_log_attention = self.part_attention(Atten)               # B, P, H, W (log)
        parts = self.forward_part_heads(x)
        presence_logits = self.part_presence(parts)                     # B, P
        feat = self.reid_feat(x)

        if not self.training and not self.eval_reid:
            return Parts_log_attention.exp(), presence_logits           # attention probabilities
        feat = self.fuse_parts(feat, parts, self.part_gate(presence_logits))
        if not self.training:      # eval_reid: the ReID feature the triplet loss is trained on
            return feat
        # train: log attention, so the part losses keep a gradient where the softmax underflows to 0;
        # Parts_score returned through forward (clone: in the graph) so DDP (find_unused_parameters=True) sees it as used
        return self.head(feat), feat, parts, Parts_log_attention, self.Parts_score.clone(), presence_logits


class DinoV3_Parts_NMS(DinoV3_Parts):
    """DinoV3_Parts with non-maximum suppression across parts on the part -> patch attention maps.

    Each patch is kept only in the map of the part that attends to it the most (argmax over parts, ties -> lowest
    part index, so every patch has exactly one owner); on every other part it is set to NMS_LOG_FLOOR (log space,
    exp -> 0). Compared in log space after the block mean: same argmax as on the probabilities.

    The owner mask has no gradient: a part gets no gradient on the patches it lost, so the losses on its map only
    move the patches it owns. NMS_LOG_FLOOR equals loss.custom_loss._LOG_FLOOR, so the floor stays finite
    (no inf / NaN in the losses or in their backward).
    """
    NMS_LOG_FLOOR = -1e4

    def part_attention(self, Atten):
        L = super().part_attention(Atten)                                       # B, P, H, W (log)
        with torch.no_grad():
            owner = L.argmax(dim=1, keepdim=True)                               # B, 1, H, W: winning part per patch
            keep = torch.arange(L.shape[1], device=L.device).view(1, -1, 1, 1) == owner   # B, P, H, W
        return torch.where(keep, L, torch.full_like(L, self.NMS_LOG_FLOOR))


class DinoV3_Parts_LoRA(DinoV3_Parts):
    """DinoV3_Parts with frozen DINOv3 weights: only LoRA (attention qkv / proj, + MLP fc1 / fc2 with lora_mlp),
    the TRAINABLE prefixes (as DinoV3_LoRA) and (train_norms) every LayerNorm are trained.

    train_parts=False (ReID fine-tuning, MODEL.LORA): part tokens / presence classifiers / part scores frozen, forward
        returns the ReID output only (fused feature over the specific_parts = TRAIN.SELECT_PARTS, all if None).
        TEST.PART_MATCH: eval returns [cls feat | part feats | part gates] packed, for part-to-part matching.
    train_parts=True (MODEL.PARTS_PEFT, parameter-efficient part pretraining on Animal_Parts with train_w_parts):
        part tokens, presence classifiers and part scores trained too, forward is DinoV3_Parts.forward.
        The checkpoint (incl. lora_A / lora_B) loads into the ReID fine-tuning model as long as LORA_RANK and
        LORA_MLP match."""
    TRAINABLE = DinoV3_LoRA.TRAINABLE + ('parts_norm.',)   # name prefixes trained besides LoRA
    PART_PARAMS = ('Parts',)            # Parts, Parts_score, Parts_presence.*

    def __init__(self, lora_rank=8, lora_alpha=16, lora_dropout=0.0, lora_mlp=False, qkv_bias=False, specific_parts=None,
                 train_norms=False, train_parts=False, print_params=True, teacher_mode=None, **kwargs):
        super().__init__(qkv_bias=qkv_bias, **kwargs)

        self.teacher_mode = teacher_mode
        self.new_params = list(self.new_params or []) + ['lora']   # lora keys are not in the hub checkpoint
        self.reid_output = not train_parts
        cfg = kwargs.get('config')
        self.part_match = bool(cfg is not None and cfg.TEST.PART_MATCH)

        # (P,) mask of the parts kept in the ReID feature; a buffer so .cuda() / DDP move it with the model,
        # non-persistent so checkpoints (base parts weights, saved LoRA weights) load without a missing / unexpected key
        valid = None
        if specific_parts:
            unknown = set(specific_parts) - set(self.part_names)
            assert not unknown, f"TRAIN.SELECT_PARTS {sorted(unknown)} not in model parts {self.part_names}"
            valid = torch.tensor([float(e in specific_parts) for e in self.part_names])
        self.register_buffer('valid', valid, persistent=False)

        trainable = self.TRAINABLE + (self.PART_PARAMS if train_parts else ())
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith(trainable)
        if isinstance(self.reid_part_scale, nn.Parameter):   # MODEL.PART_SCALE_LR: the part weight is learned
            self.reid_part_scale.requires_grad_(True)
        if train_norms:   # every LayerNorm (incl. block norm1 / norm2), on top of the trainable prefixes
            for m in self.modules():
                if isinstance(m, nn.LayerNorm):
                    m.requires_grad_(True)

        # same adapters as DinoV3_LoRA; LoRA layers freeze their own weight / bias: only lora_A / lora_B train
        from model.utils.lora import MergedLinear, Linear
        lora = dict(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout, merge_weights=False)
        for blk in self.blocks:
            blk.attn.qkv = MergedLinear(self.embed_dim, self.embed_dim * 3, enable_lora=[True, True, True],
                                        bias=False, **lora)
            blk.attn.proj = Linear(self.embed_dim, self.embed_dim, **lora)
            if lora_mlp:
                for child, m in list(blk.mlp.named_children()):
                    if isinstance(m, nn.Linear):
                        setattr(blk.mlp, child, Linear(m.in_features, m.out_features, bias=m.bias is not None, **lora))
        if print_params:
            self._print_trainable_params()

    def forward(self, x, cloth_id=None):
        if not self.reid_output:
            return super().forward(x, cloth_id)
        x, _ = self.forward_features(x, cloth_id)
        parts = self.forward_part_heads(x)
        gate = self.part_gate(self.part_presence(parts), self.valid)   # B, P, 1
        feat = self.reid_feat(x)
        if self.part_match and not self.training:
            # one flat B x (D + K*D + K) tensor over the K = TRAIN.SELECT_PARTS parts (all P if None), so the evaluator's
            # update / all_gather / padding trim work unchanged; unpacked by Datasets/metrics.unpack_part_feats
            if self.valid is not None:
                keep = self.valid.nonzero(as_tuple=True)[0]
                parts, gate = parts[:, keep], gate[:, keep]
            return torch.cat([feat.float(), parts.float().flatten(1), gate.squeeze(-1)], dim=1)
        feat = self.fuse_parts(feat, parts, gate)
        if not self.training:
            return feat
        return self.head(feat), feat


class DinoV3_Parts_LoRA_Distill(DinoV3_Parts_LoRA):
    """Student for part-attention distillation (MODEL.PARTS_DISTILL, trained by train_distill.py).

    DinoV3_Parts_LoRA without the part scores (Parts_score) and the part presence classifiers (Parts_presence), and
    with part tokens for the TRAIN.SELECT_PARTS parts only (in DATA.PARTS order; all DATA.PARTS if None). Started from
    the DINOv3 hub weights like the LoRA baseline: frozen DINOv3, trained LoRA (+ MLP / LayerNorms with LORA_MLP /
    LORA_TRAIN_NORMS), the TRAINABLE prefixes and the part tokens (fresh). Their attention on the patches is distilled
    from the same-named parts of a frozen part-pretrained teacher (a MODEL.PARTS_PEFT checkpoint with all the parts,
    train_distill.py --teacher-opts).

    ReID feature: fuse_parts with a uniform gate (mean over the part features).
    train: (cls_score, feat, part_log_atten B x K x h x w), K = number of selected parts
    eval: feat; TEST.PART_MATCH: [cls feat | K part feats | K gates (= 1)] packed, as DinoV3_Parts_LoRA."""

    def __init__(self, Parts=None, specific_parts=None, **kwargs):
        assert Parts, "DinoV3_Parts_LoRA_Distill needs the list of part names (cfg.DATA.PARTS)"
        part_names = list(dict.fromkeys(Parts))
        if specific_parts:
            unknown = set(specific_parts) - set(part_names)
            assert not unknown, f"TRAIN.SELECT_PARTS {sorted(unknown)} not in DATA.PARTS {part_names}"
            part_names = [n for n in part_names if n in specific_parts]
        kwargs['train_parts'] = True        # part tokens trainable
        # only the selected parts get a token: every part of the model is used, so no `valid` mask (None)
        super().__init__(Parts=part_names, specific_parts=None, print_params=False, **kwargs)
        self.reid_output = True
        del self.Parts_score, self.Parts_presence
        self.part_score_optimizer = None
        self._print_trainable_params()

    @torch.jit.ignore
    def no_optimizer(self):
        return set()                        # no Parts_score: nothing has its own optimizer

    def part_presence(self, parts):
        raise NotImplementedError("DinoV3_Parts_LoRA_Distill has no part presence classifiers")

    def forward(self, x, cloth_id=None):
        x, Atten = self.forward_features(x, cloth_id)
        parts = self.forward_part_heads(x)                                  # B, K, D
        gate = parts.new_ones(*parts.shape[:2], 1, dtype=torch.float32)     # B, K, 1: uniform
        feat = self.reid_feat(x)
        if self.part_match and not self.training:
            return torch.cat([feat.float(), parts.float().flatten(1), gate.squeeze(-1)], dim=1)
        feat = self.fuse_parts(feat, parts, gate)
        if not self.training:
            return feat
        return self.head(feat), feat, self.part_attention(Atten)


class ReIDProj(nn.Module):
    """Residual projection into the ReID space: x + fc(x). fc starts at zero, so it starts as the identity."""
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, dim)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return x + self.fc(x)


class DinoV3_Parts_LoRA_Freeze(DinoV3_Parts):
    """Stage-2 ReID (MODEL.PARTS_FREEZE) on a frozen part-pretrained model (MODEL.PARTS_PEFT checkpoint). No LoRA layers:
    load_param folds the checkpoint's LoRA into the weights (alpha LORA_MERGE_ALPHA or LORA_ALPHA).
    Trained: cls_token, final norm, reid_proj_cls, reid_proj_parts (one projection per TRAIN.SELECT_PARTS part),
    head, and reg_token with train_reg (MODEL.FREEZE_TRAIN_REG). Parts outside TRAIN.SELECT_PARTS are dropped.
    ReID feature: fuse_parts(proj(cls), proj(parts), gate); TEST.PART_MATCH: [cls | K parts | K gates].
    No new parameter name contains 'head' (load_param(load_head=False) skips those keys).

    patch_no_cls (MODEL.FREEZE_CLS_MASK): masked self-attention (every block): the patch queries attend to the patches,
    registers and part tokens but not to cls (nor to the registers with train_reg). The cls query still attends to
    every token; register / part-token rows are unchanged (still MODEL.PARTS_NO_CLS if set).

    Part weight: MODEL.PART_SCALE / PART_SCALE_LR (DinoV3_Parts); PART_SCALE None = the cls feature proj(cls) alone,
    the part projections then frozen at their identity init (still packed for TEST.PART_MATCH)."""
    def __init__(self, train_reg=False, specific_parts=None, patch_no_cls=False, **kwargs):
        for k in ('lora_rank', 'lora_alpha', 'lora_dropout', 'lora_mlp', 'train_norms', 'train_parts'):
            kwargs.pop(k, None)   # args of the shared parts factory that this model does not use
        super().__init__(**kwargs)
        cfg = kwargs['config']
        self.part_match = bool(cfg.TEST.PART_MATCH)
        self.merge_alpha = cfg.MODEL.LORA_MERGE_ALPHA or cfg.MODEL.LORA_ALPHA   # alpha of the stage-1 LoRA
        assert not set(specific_parts or []) - set(self.part_names), f"TRAIN.SELECT_PARTS not in {self.part_names}"
        self.keep_parts = [p for p, n in enumerate(self.part_names) if not specific_parts or n in specific_parts]
        self.patch_no_cls = bool(patch_no_cls)
        self.train_reg = bool(train_reg)

        self.new_params = list(self.new_params or []) + ['reid_']   # not in the hub checkpoint
        self.reid_proj_cls = ReIDProj(self.embed_dim)
        self.reid_proj_parts = nn.ModuleList([ReIDProj(self.embed_dim) for _ in self.keep_parts])

        trainable = ('cls_token', 'norm.', 'parts_norm.', 'reid_', 'head.') + (('reg_token',) if train_reg else ())
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith(trainable)
        if self.reid_part_scale is None:   # no part term: the part projections are not used, keep them frozen
            self.reid_proj_parts.requires_grad_(False)
        self._print_trainable_params()

    def attention_mask(self, N, device):
        mask = super().attention_mask(N, device)   # MODEL.PARTS_NO_CLS mask of the part rows, or None
        if not self.patch_no_cls:
            return mask
        npt = self.num_prefix_tokens
        if mask is None:
            mask = torch.ones(N, N, dtype=torch.bool, device=device)
        mask[npt:, 0] = False     # patch queries -> patches, registers, part tokens (not cls)
        if self.train_reg:
            mask[npt:, 1:self.part_start] = False   # trained registers: patch queries do not attend to them either
        return mask

    @torch.jit.ignore
    def no_weight_decay(self):   # 2-D projection biases: undecayed like 1-D biases
        return set(super().no_weight_decay()) | {'reid_proj_cls.bias', 'reid_proj_parts.bias'}

    def load_param(self, trained_path, load_head=True):
        from model.utils.lora import load_param_merged
        load_param_merged(self, trained_path, self.merge_alpha, load_head=load_head)

    def debug(self, x):
        image = x
        H,W = image.shape[-2:]
        save_tensor_as_image(image, "temp.png")
        x, atten = self.forward_features(x, None )
        atten = self.part_attention(atten, do_logsum=False)
        parts = torch.ones((x.shape[0], self.num_parts - 1))
        hm = F.interpolate(atten[0][:,:-1].float().exp(), size=(H,W), mode='bilinear', align_corners=False)
        save_tensor_as_image(overlay_heatmap(image, hm, parts, norm="max", alpha=0.6, img_opacity=0.1), 'temp1.png')

    def forward(self, x, cloth_id=None):
        # self.debug(x)
        x, _ = self.forward_features(x, cloth_id)
        parts = self.forward_part_heads(x)                                       # B, P, D
        
        gate = self.part_gate(self.part_presence(parts)[:, self.keep_parts])     # B, K, 1
        parts = parts[:, self.keep_parts]                                        # B, K, D
        parts = torch.stack([proj(parts[:, i]) for i, proj in enumerate(self.reid_proj_parts)], dim=1)
        
        feat = self.reid_proj_cls(self.reid_feat(x))                             # B, D
        if self.part_match and not self.training:
            # packed as before, without reid_part_scale: the evaluator L2-normalises cls and every part on its own
            # (a scale on the parts would cancel) and weights the part distances by TEST.PART_MATCH_WT instead; set
            # that to the part weight (MODEL.PART_SCALE or the learned reid_part_scale) to match the fused feature
            return torch.cat([feat.float(), parts.float().flatten(1), gate.squeeze(-1)], dim=1)
        feat = self.fuse_parts(feat, parts, gate)       # PART_SCALE None: cls only
        if not self.training:
            return feat
        return self.head(feat), feat


def _create_dinov3(hf_hub_id, pretrained=True, use_loRA=None, by_parts=None, parts_nms_mode=None, parts_freeze=None,
                   train_reg=False, patch_no_cls=False, parts_distill=False, part_scale=1.0, part_scale_lr=None,
                   **kwargs):
    if by_parts:
        # no LoRA variant of the NMS model yet: fail instead of silently training without LoRA
        assert not (parts_nms_mode and use_loRA), "MODEL.PARTS_NMS with MODEL.LORA is not implemented"
        if parts_distill:
            model = DinoV3_Parts_LoRA_Distill(part_scale=part_scale, part_scale_lr=part_scale_lr, **kwargs)
        elif parts_freeze:
            model = DinoV3_Parts_LoRA_Freeze(train_reg=train_reg, patch_no_cls=patch_no_cls, part_scale=part_scale,
                                             part_scale_lr=part_scale_lr, **kwargs)
        elif parts_nms_mode:
            model = DinoV3_Parts_NMS(part_scale=part_scale, part_scale_lr=part_scale_lr, **kwargs)
        elif use_loRA:
            model = DinoV3_Parts_LoRA(part_scale=part_scale, part_scale_lr=part_scale_lr, **kwargs)
        else:
            model = DinoV3_Parts(part_scale=part_scale, part_scale_lr=part_scale_lr, **kwargs)

    elif use_loRA:
        # the *_cloth factories do not pass the LoRA settings: take them from the config, as the parts factory does
        cfg = kwargs.get('config')
        if cfg is not None:
            kwargs.setdefault('lora_rank', cfg.MODEL.LORA_RANK)
            kwargs.setdefault('lora_alpha', cfg.MODEL.LORA_ALPHA)
            kwargs.setdefault('lora_dropout', cfg.MODEL.LORA_DROPOUT)
            kwargs.setdefault('lora_mlp', cfg.MODEL.LORA_MLP)
            kwargs.setdefault('train_norms', cfg.MODEL.LORA_TRAIN_NORMS)
        model = DinoV3_LoRA(**kwargs)
    else:
        model = DinoV3(**kwargs)
    if pretrained:
        model.load_pretrained_dinov3(hf_hub_id)
    return model


@register_model
def dinov3_hplus_patch16_cloth(pretrained=True, **kwargs) -> DinoV3:
    """ DINOv3 ViT-H+/16 (LVD-1689M, 840M params) -- strongest distilled DINOv3 (only the 7B teacher is larger) """
    kwargs.setdefault('global_pool', 'token')
    return _create_dinov3('timm/vit_huge_plus_patch16_dinov3.lvd1689m', pretrained=pretrained,
                          embed_dim=1280, depth=32, num_heads=20, swiglu_mlp=True, **kwargs)


@register_model
def dinov3_large_patch16_cloth(pretrained=True, **kwargs) -> DinoV3:
    """ DINOv3 ViT-L/16 (LVD-1689M), CLS-token pooling, ImageNet mean/std """
    kwargs.setdefault('global_pool', 'token')
    return _create_dinov3('timm/vit_large_patch16_dinov3.lvd1689m', pretrained=pretrained,
                          embed_dim=1024, depth=24, num_heads=16, **kwargs)


@register_model
def dinov3_base_patch16_cloth(pretrained=True, **kwargs) -> DinoV3:
    """ DINOv3 ViT-B/16 (LVD-1689M) """
    kwargs.setdefault('global_pool', 'token')
    return _create_dinov3('timm/vit_base_patch16_dinov3.lvd1689m', pretrained=pretrained,
                          embed_dim=768, depth=12, num_heads=12, **kwargs)


@register_model
def dinov3_small_patch16_cloth(pretrained=True, **kwargs) -> DinoV3:
    """ DINOv3 ViT-S/16 (LVD-1689M) """
    kwargs.setdefault('global_pool', 'token')
    return _create_dinov3('timm/vit_small_patch16_dinov3.lvd1689m', pretrained=pretrained,
                          embed_dim=384, depth=12, num_heads=6, **kwargs)



@register_model
def dinov3_large_patch16_parts(pretrained=True, **kwargs) -> DinoV3:
    """ DINOv3 ViT-L/16 (LVD-1689M), CLS-token pooling, ImageNet mean/std """
    Parts = kwargs['config'].DATA.PARTS
    top_k_atten = kwargs['config'].MODEL.TOP_K 
    parts_score_lr = kwargs['config'].TRAIN.PART_SCORE_LR
    parts_nms_mode = kwargs['config'].MODEL.PARTS_NMS 
    parts_no_cls = kwargs['config'].MODEL.PARTS_NO_CLS

    # MODEL.PARTS_PEFT: parameter-efficient part pretraining = LoRA (attention, + MLP with MODEL.LORA_MLP) + (with
    # MODEL.LORA_TRAIN_NORMS) every LayerNorm + cls / register + part tokens / presence / scores + head trained, DINOv3
    # weights frozen (DinoV3_Parts_LoRA, train_parts=True)
    parts_peft = bool(kwargs['config'].MODEL.PARTS_PEFT)
    lora_mlp = kwargs['config'].MODEL.LORA_MLP
    train_norms = kwargs['config'].MODEL.LORA_TRAIN_NORMS
    if parts_peft:
        kwargs['use_loRA'] = True

    # MODEL.PARTS_FREEZE: stage-2 ReID on a frozen, LoRA-merged stage-1 model (DinoV3_Parts_LoRA_Freeze, no LoRA layers)
    cfg = kwargs['config']
    parts_freeze = bool(cfg.MODEL.PARTS_FREEZE)
    assert not (parts_freeze and parts_peft), "MODEL.PARTS_FREEZE excludes MODEL.PARTS_PEFT"
    assert not (parts_freeze and parts_nms_mode), "MODEL.PARTS_FREEZE excludes MODEL.PARTS_NMS"
    assert parts_freeze or not cfg.MODEL.FREEZE_CLS_MASK, "MODEL.FREEZE_CLS_MASK needs MODEL.PARTS_FREEZE"

    # MODEL.PARTS_DISTILL: ReID student with part tokens + LoRA from the hub weights (DinoV3_Parts_LoRA_Distill)
    parts_distill = bool(cfg.MODEL.PARTS_DISTILL)
    assert not (parts_distill and (parts_peft or parts_freeze or parts_nms_mode)), \
        "MODEL.PARTS_DISTILL excludes MODEL.PARTS_PEFT / PARTS_FREEZE / PARTS_NMS"

    kwargs.setdefault('global_pool', 'token')

    return _create_dinov3('timm/vit_large_patch16_dinov3.lvd1689m', pretrained=pretrained,
                          embed_dim=1024, depth=24, num_heads=16, 
                          by_parts=True, Parts=Parts, top_k_atten=top_k_atten, 
                          parts_score_lr=parts_score_lr,
                          lora_rank=kwargs['config'].MODEL.LORA_RANK, lora_alpha=kwargs['config'].MODEL.LORA_ALPHA,
                          lora_dropout=kwargs['config'].MODEL.LORA_DROPOUT, lora_mlp=lora_mlp,
                          specific_parts=kwargs['config'].TRAIN.SELECT_PARTS, train_norms=train_norms,
                          train_parts=parts_peft,
                          parts_nms_mode=parts_nms_mode, parts_no_cls=parts_no_cls,
                          parts_freeze=parts_freeze, train_reg=bool(cfg.MODEL.FREEZE_TRAIN_REG),
                          patch_no_cls=bool(cfg.MODEL.FREEZE_CLS_MASK), parts_distill=parts_distill,
                          part_scale=cfg.MODEL.PART_SCALE,
                          part_scale_lr=cfg.MODEL.PART_SCALE_LR,

                          **kwargs)


