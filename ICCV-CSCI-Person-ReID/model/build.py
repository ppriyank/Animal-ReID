from .eva_meta import eva02_large_patch14_clip_224_meta,eva02_base_patch16_clip_224_meta
from .eva_meta_clothid import eva02_large_patch14_clip_224_meta_cloth
from .eva_cloth_embed import *
from .dino_v3 import dinov3_hplus_patch16_cloth, dinov3_large_patch16_cloth, dinov3_base_patch16_cloth, dinov3_small_patch16_cloth, dinov3_large_patch16_parts
from .dino_v2 import (dinov2_giant_patch14_reg4_cloth, dinov2_large_patch14_reg4_cloth, dinov2_base_patch14_reg4_cloth,
                      dinov2_small_patch14_reg4_cloth, dinov2_large_patch14_cloth)
from .eva_cloth_vid import eva02_brute_3D

from .ez_eval_cloth_vid import ez_eva02_vid
from .ez_eva_custom import *
from .zoom_reid import zoom_reid

__factory = {
    'eva02_meta_b_meta': eva02_base_patch16_clip_224_meta,
    'eva02_l_meta': eva02_large_patch14_clip_224_meta,
    'eva02_meta_cloth_l':eva02_large_patch14_clip_224_meta_cloth,
    'eva02_l_cloth':eva02_large_patch14_clip_224_cloth,
    
    'eva02_l_noclip':eva02_large_patch14_224_cloth, 
    'eva02_base_cloth':eva02_base_cloth, 

    'dinov3_h_cloth': dinov3_hplus_patch16_cloth,
    'dinov3_l_cloth': dinov3_large_patch16_cloth,
    'dinov3_b_cloth': dinov3_base_patch16_cloth,
    'dinov3_s_cloth': dinov3_small_patch16_cloth,

    'dinov3_l_parts': dinov3_large_patch16_parts,
    'zoom_reid': zoom_reid,   # light student on the global image + teacher part crops (model/zoom_reid.py)

    'dinov2_g_cloth': dinov2_giant_patch14_reg4_cloth,
    'dinov2_l_cloth': dinov2_large_patch14_reg4_cloth,
    'dinov2_b_cloth': dinov2_base_patch14_reg4_cloth,
    'dinov2_s_cloth': dinov2_small_patch14_reg4_cloth,
    'dinov2_l_noreg_cloth': dinov2_large_patch14_cloth,
    

    'eva02_vid_TA': eva02_vid_TA,
    'eva02_brute_3D': eva02_brute_3D, 
    'ez_eva02_vid': ez_eva02_vid, 
    ## IMAGE 
    'eva02_img_extra_token': eva02_img_extra_token, 
    'eva02_img_extra_token_attribute' : eva02_img_extra_token_attribute, 
    'eva02_img_extra_token_feed': eva02_img_extra_token_feed, 
    'eva02_img_extra_token_CL' : eva02_img_extra_token_CL, 
    'eva02_img_extra_token_base': eva02_img_extra_token_base, 

    'eva02_img_no_token_color_mse': eva02_img_no_token_color_mse, 
    'eva02_img_no_token_color_mse_project_reid': eva02_img_no_token_color_mse_project_reid, 
    
    ## VIDEO
    'ez_eva02_vid_hybrid': ez_eva02_vid_hybrid,
    'ez_eva02_vid_hybrid_extra': ez_eva02_vid_hybrid_extra, 
    
    'EZ_Eva_T1_vid': EZ_Eva_T1_vid, 
    'Eva_img_ST': Eva_img_ST, 

}

def build_model(config, num_classes, cloth_num, **args):
    model_type = config.MODEL.TYPE
    # config.MODEL.NAME :: 'eva02_l_cloth' , model_type == False
    pretrained = True 
    if not config.MODEL.PRETRAIN:
        print(" \n\n LOADING W/O PRETRAINING .... \n\n")
        pretrained = False 

    # import pdb
    # pdb.set_trace()
    # use_loRA

    if 'vid' in config.MODEL.NAME:
        kwargs = dict(tim_dim=config.MODEL.TIM_DIM, e2e_train=config.TRAIN.E2E, joint=config.MODEL.Joint, spatial_avg=config.MODEL.SPATIAL_AVG, temporal_avg=config.MODEL.TEMPORAL_AVG)
        model = __factory[config.MODEL.NAME](config=config, pretrained=pretrained, num_classes=num_classes, cloth=cloth_num, cloth_xishu=config.MODEL.CLOTH_XISHU, **kwargs)
    elif 'dinov' in config.MODEL.NAME:
        model = __factory[config.MODEL.NAME](config=config, pretrained=pretrained, num_classes=num_classes,cloth=cloth_num,cloth_xishu=config.MODEL.CLOTH_XISHU, spatial_avg=config.MODEL.SPATIAL_AVG, use_loRA=config.MODEL.LORA, **args)
    elif model_type == 'eva02_meta_cloth':
        model = __factory[config.MODEL.NAME](config=config, pretrained=pretrained, num_classes=num_classes, meta_dims=config.MODEL.META_DIMS,cloth=cloth_num,cloth_xishu=config.MODEL.CLOTH_XISHU, **args)
    else:
        model = __factory[config.MODEL.NAME](config=config, pretrained=pretrained, num_classes=num_classes,cloth=cloth_num,cloth_xishu=config.MODEL.CLOTH_XISHU, spatial_avg=config.MODEL.SPATIAL_AVG)
    return model
