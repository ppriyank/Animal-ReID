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
    return attn_weight @ value, attn_weight


class DinoV3Attention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=False, attn_drop=0., proj_drop=0., num_prefix_tokens=5, use_scaled_dot_product=True, return_atten=None):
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
        self.use_scaled_dot_product = use_scaled_dot_product
        self.return_atten = return_atten

    def forward(self, x, rope=None):
        B, N, C = x.shape
        qkv = self.qkv(x)  # module call so LoRA-wrapped qkv (MergedLinear) contributes its update
        if self.q_bias is not None:
            qkv = qkv + torch.cat((self.q_bias, self.k_bias, self.v_bias))
        q, k, v = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        if rope is not None:
            npt = self.num_prefix_tokens
            q = torch.cat([q[:, :, :npt], _apply_rope_half(q[:, :, npt:], rope)], dim=2).type_as(v)
            k = torch.cat([k[:, :, :npt], _apply_rope_half(k[:, :, npt:], rope)], dim=2).type_as(v)
        
        if use_scaled_dot_product:
            x, attn_weight = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.)
        else:
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.)
        x = x.transpose(1, 2).reshape(B, N, C)
        if return_atten:
            return self.proj_drop(self.proj(x)), attn_weight
        else:
            return self.proj_drop(self.proj(x))


class DinoV3Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, proj_drop=0., attn_drop=0.,
                 drop_path=0., init_values=1e-5, norm_layer=None, num_prefix_tokens=5, swiglu_mlp=False, use_scaled_dot_product=True, return_atten=None):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = DinoV3Attention(dim, num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop,
                                    proj_drop=proj_drop, num_prefix_tokens=num_prefix_tokens, use_scaled_dot_product=use_scaled_dot_product)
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

    def forward(self, x, rope=None):
        ATTEN = self.attn(self.norm1(x), rope=rope)
        if self.return_atten:
            ATTEN, ATTEN_WT = ATTEN
        x = x + self.drop_path1(self.gamma_1 * ATTEN )
        x = x + self.drop_path2(self.gamma_2 * self.mlp(self.norm2(x)))
        return x, ATTEN_WT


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
            use_scaled_dot_product=True,
            return_atten=None, 
            **kwargs,  # absorbs Eva-only args from build_model (cloth, cloth_xishu, img_size, ...)
        ):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-5)
        self.num_classes = num_classes
        self.global_pool = global_pool
        self.num_features = self.embed_dim = embed_dim
        self.num_prefix_tokens = 1 + num_reg_tokens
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
                        norm_layer=norm_layer, num_prefix_tokens=self.num_prefix_tokens, swiglu_mlp=swiglu_mlp, use_scaled_dot_product=use_scaled_dot_product, return_atten=return_atten)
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

    def forward_features(self, x, cloth_id=None):
        x, H, W = self.patch_embed(x)
        self._grid = (H, W)
        to_cat = [self.cls_token.expand(x.shape[0], -1, -1)]
        if self.reg_token is not None:
            to_cat.append(self.reg_token.expand(x.shape[0], -1, -1))
        x = torch.cat(to_cat + [x], dim=1)
        rope = self.rope.get_embed(H, W)

        if self.return_atten:
            Atten = []
        for blk in self.blocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                if self.return_atten:
                    x, atten = checkpoint(blk, x, rope, use_reentrant=False)
                    Atten.append(atten)
                else:
                    x = checkpoint(blk, x, rope, use_reentrant=False)
            else:
                if self.return_atten:
                    x, atten = blk(x, rope=rope)
                    Atten.append(atten)
                else:
                    x = blk(x, rope=rope)
        
        if self.return_atten:
            return self.norm(x), Atten
        else:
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
    def __init__(self, lora_rank=1, qkv_bias=False, **kwargs):
        super().__init__(qkv_bias=qkv_bias, new_params=['lora'], **kwargs)
        from model.utils.lora import MergedLinear , Linear
        
        for name, param in self.named_parameters():
            if 'head' in name: continue 
            if "norm" in name:continue 
            param.requires_grad = False
        
        for i in range(len(self.blocks)):
            # 3 means query , key, value 
            # qkv bias (if any) lives in attn.q_bias / attn.v_bias, so the fused linear has none
            # merge_weights=False: weights are never folded in on .eval(), so saved checkpoints hold the
            # pretrained weight + separate lora_A/B and reloading never applies the delta twice
            self.blocks[i].attn.qkv = MergedLinear(self.embed_dim, self.embed_dim * 3, r=lora_rank, enable_lora=[True, True, True], bias=False, merge_weights=False)
            # d_value == dim (output dim happens to be transformer dim)
            self.blocks[i].attn.proj = Linear(self.embed_dim, self.embed_dim, r=lora_rank, merge_weights=False)
        self._print_trainable_params()
        




# Refine and last K layers  :: https://arxiv.org/pdf/2203.02891 
# Class token (D = H x Q) to predict heatmap https://arxiv.org/pdf/2104.03516
# Label smooth attention segmentation loss : https://openaccess.thecvf.com/content/WACV2023/papers/Somers_Body_Part-Based_Representation_Learning_for_Occluded_Person_Re-Identification_WACV_2023_paper.pdf
# Eye 2 Eye Triplet loss : PFD (Wang et al., AAAI 2022)
# Diversity loss : https://arxiv.org/pdf/2106.04095


# KL divergence to map gaussian heat map and self-attention 
# use labels as what parts are visible 
# diversity loss among body parts 

# heatmap weighted sum in class token
# soft loss as parts labels are noisy
# All parts cross entropy verall 
# cros sanimal parts similarity 
        
class DinoV3_Parts(DinoV3):
    def __init__(self, Parts=None, top_k_atten = 1, **kwargs):
        super().__init__(new_params=None, use_scaled_dot_product=False, return_atten=True, **kwargs)

        self.top_k_atten = top_k_atten
        self.num_prefix_tokens += len(Parts)

        self.Parts = []
        for parts in range(len(Parts)):
            token = nn.Parameter(torch.zeros(1, 1, self.num_features))
            self.Parts.append(token)
        self.Parts = nn.ParameterList = ([token])
        
    @torch.jit.ignore
    def no_weight_decay(self):
        default_tokens = super().no_weight_decay()
        new_tokens = {
            'cls_eye_token', 
            'cls_ear_token', 
            'cls_mouth_node_token', 
            'cls_leg_token',
            'cls_tail_token',
            'cls_wing_token',
            }
        no_weight_decay.add(new_tokens)
        return no_weight_decay
        

    def forward_features(self, x, cloth_id=None):
        x, H, W = self.patch_embed(x)
        self._grid = (H, W)
        to_cat = [self.cls_token.expand(x.shape[0], -1, -1)]
        for part in self.Parts:
            to_cat.append(part.expand(x.shape[0], -1, -1), ) 

        if self.reg_token is not None:
            to_cat.append(self.reg_token.expand(x.shape[0], -1, -1))
        x = torch.cat(to_cat + [x], dim=1)
        rope = self.rope.get_embed(H, W)

        if self.return_atten:
            Atten = []
        for blk in self.blocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                if self.return_atten:
                    x, atten = checkpoint(blk, x, rope, use_reentrant=False)
                    Atten.append(atten)
                else:
                    x = checkpoint(blk, x, rope, use_reentrant=False)
            else:
                if self.return_atten:
                    x, atten = blk(x, rope=rope)
                    Atten.append(atten)
                else:
                    x = blk(x, rope=rope)
        
        if self.return_atten:
            return self.norm(x), Atten
        else:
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
        x, atten = self.forward_features(x, cloth_id)
        import pdb
        pdb.set_trace()
        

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





def _create_dinov3(hf_hub_id, pretrained=True, use_loRA=None, by_parts=None, **kwargs):
    if by_parts:
        model = DinoV3_Parts(**kwargs)
    elif use_loRA:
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
    kwargs.setdefault('global_pool', 'token')
    return _create_dinov3('timm/vit_large_patch16_dinov3.lvd1689m', pretrained=pretrained,
                          embed_dim=1024, depth=24, num_heads=16, by_parts=True, Parts=Parts, **kwargs)


