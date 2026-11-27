import time
import datetime
import logging
import numpy as np
import torch
import torch.nn.functional as F
from torch import distributed as dist


from torchvision.utils import save_image 
from tools.utils import normalize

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


