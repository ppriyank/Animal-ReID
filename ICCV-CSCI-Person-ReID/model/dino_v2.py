# ---------------------------------------------------------------------------
# DINOv2 backbone (https://arxiv.org/abs/2304.07193, registers: https://arxiv.org/abs/2309.16588)
# Thin ReID wrapper around timm's VisionTransformer, which natively implements DINOv2 and hosts the official
# Meta weights (timm/vit_*_patch14[_reg4]_dinov2.lvd142m). Same interface as `DinoV3` / `Eva`:
# forward(x, cloth_id) -> (cls_score, feat) in train mode, feat in eval mode.
# ---------------------------------------------------------------------------

import torch
import torch.nn as nn
import timm
from einops import rearrange
from timm.layers import trunc_normal_
from timm.models.registry import register_model

from model.utils import pooling


__all__ = ['DinoV2']


class DinoV2(nn.Module):
    def __init__(
            self,
            timm_name: str,
            pretrained: bool = True,
            num_classes: int = 1000,
            global_pool: str = 'token',
            drop_rate: float = 0.,
            drop_path_rate: float = 0.,
            spatial_avg=None,
            config=None,
            img_size=None,
            **kwargs,  # absorbs Eva-only args from build_model (cloth, cloth_xishu, ...)
        ):
        super().__init__()
        if img_size is None and config is not None:
            img_size = (config.DATA.IMG_HEIGHT, config.DATA.IMG_WIDTH)
        # pos_embed (37x37 @ 518px) is resampled to `img_size` once at load time; dynamic_img_size additionally
        # lets any other resolution through (pos_embed interpolated on the fly).
        self.backbone = timm.create_model(
            timm_name, pretrained=pretrained, num_classes=0, global_pool='',
            img_size=img_size or 224, dynamic_img_size=True, drop_path_rate=drop_path_rate)
        if pretrained:
            print(f'Loaded DINOv2 pretrained weights: timm/{timm_name}')

        self.num_classes = num_classes
        self.global_pool = global_pool
        self.num_features = self.embed_dim = self.backbone.embed_dim
        self.num_prefix_tokens = self.backbone.num_prefix_tokens  # cls + registers
        self.patch_size = self.backbone.patch_embed.patch_size

        self.spatial_avg = spatial_avg
        head_dim = self.embed_dim
        if spatial_avg:
            head_dim = self.embed_dim * 2
            self.spatial_pool = pooling.MaxAvgPooling()
            self.fc_norm = nn.LayerNorm(head_dim, eps=1e-6)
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
        if config is not None and not config.MODEL.CLOTH_EMBED:
            self.ignore_list.append("cloth_embed")

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'backbone.' + k for k in self.backbone.no_weight_decay()}

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.backbone.set_grad_checkpointing(enable)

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
        self._grid = (x.shape[-2] // self.patch_size[0], x.shape[-1] // self.patch_size[1])
        return self.backbone.forward_features(x)  # (B, prefix + H*W, C), final LayerNorm applied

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

    def load_param(self, trained_path, load_head=True):
        param_dict = torch.load(trained_path, map_location='cpu')
        own = self.state_dict()
        for i in param_dict:
            param_key = i.replace('module.', '')
            if param_key in self.ignore_list: continue
            if 'head' in i and (not load_head):
                continue
            own[param_key].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))


def _create_dinov2(timm_name, pretrained=True, **kwargs):
    kwargs.setdefault('global_pool', 'token')
    return DinoV2(timm_name, pretrained=pretrained, **kwargs)


# Register variants (+4 register tokens) are used by default: they fix the high-norm artifact tokens of
# DINOv2 and are equal or better on every downstream task reported in the registers paper.
@register_model
def dinov2_giant_patch14_reg4_cloth(pretrained=True, **kwargs) -> DinoV2:
    """ DINOv2 ViT-g/14 + 4 registers (1.1B) -- strongest DINOv2 """
    return _create_dinov2('vit_giant_patch14_reg4_dinov2.lvd142m', pretrained=pretrained, **kwargs)


@register_model
def dinov2_large_patch14_reg4_cloth(pretrained=True, **kwargs) -> DinoV2:
    """ DINOv2 ViT-L/14 + 4 registers (300M) """
    return _create_dinov2('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=pretrained, **kwargs)


@register_model
def dinov2_base_patch14_reg4_cloth(pretrained=True, **kwargs) -> DinoV2:
    """ DINOv2 ViT-B/14 + 4 registers (86M) """
    return _create_dinov2('vit_base_patch14_reg4_dinov2.lvd142m', pretrained=pretrained, **kwargs)


@register_model
def dinov2_small_patch14_reg4_cloth(pretrained=True, **kwargs) -> DinoV2:
    """ DINOv2 ViT-S/14 + 4 registers (21M) """
    return _create_dinov2('vit_small_patch14_reg4_dinov2.lvd142m', pretrained=pretrained, **kwargs)


@register_model
def dinov2_large_patch14_cloth(pretrained=True, **kwargs) -> DinoV2:
    """ DINOv2 ViT-L/14, original (no registers) """
    return _create_dinov2('vit_large_patch14_dinov2.lvd142m', pretrained=pretrained, **kwargs)
