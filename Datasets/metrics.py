import torch
import numpy as np
import os
from utils.reranking import re_ranking
import csv


def euclidean_distance(qf, gf):
    m = qf.shape[0]
    n = gf.shape[0]
    dist_mat = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n) + \
               torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    dist_mat.addmm_(1, -2, qf, gf.t())
    return dist_mat.cpu().numpy()

def cosine_similarity(qf, gf):
    epsilon = 0.00001
    dist_mat = qf.mm(gf.t())
    qf_norm = torch.norm(qf, p=2, dim=1, keepdim=True)  # mx1
    gf_norm = torch.norm(gf, p=2, dim=1, keepdim=True)  # nx1
    qg_normdot = qf_norm.mm(gf_norm.t())

    dist_mat = dist_mat.mul(1 / qg_normdot).cpu().numpy()
    dist_mat = np.clip(dist_mat, -1 + epsilon, 1 - epsilon)
    dist_mat = np.arccos(dist_mat)
    return dist_mat



def eval_func(distmat, q_pids, g_pids, q_camids, g_camids,  max_rank=50, exclude_self=False):
    """Evaluation with market1501 metric
        Key: for each query identity, its gallery images from the same camera view are discarded.

        exclude_self: set True when query set == gallery set (leave-one-out, N x N distmat).
                      Row i's own sample (column i) is removed from its ranking, so each
                      query is matched against the remaining N-1 samples.
        """
    num_q, num_g = distmat.shape
    # distmat g
    #    q    1 3 2 4
    #         4 1 2 3
    if exclude_self:
        assert num_q == num_g, "exclude_self requires a square (N x N) distmat"
        num_g -= 1  # every query's gallery is the other N-1 samples
    if num_g < max_rank:
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(num_g))

    indices = np.argsort(distmat, axis=1)
    if exclude_self:
        # drop the query's own index from each row -> (N, N-1)
        self_mask = indices != np.arange(num_q)[:, None]
        indices = indices[self_mask].reshape(num_q, num_q - 1)


    # compute cmc curve for each query
    all_cmc = []
    all_AP = []
    all_INP = []

    num_valid_q = 0.  # number of valid query
    for q_idx in range(num_q):
        # get query pid and camid
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]

        # remove gallery samples that have the same pid and camid with query
        order = indices[q_idx]  # select one row
        if exclude_self:
            # Animal ReID leave-one-out: camid = source photo (Animals_ReID.py, cam2label).
            # Never compare a query with anything cropped from the same photo, whatever its id
            # (GZCD has several boxes per photo). Other datasets have one row per photo, so
            # this only drops self, which is already excluded above.
            remove = (g_camids[order] == q_camid)
        else:
            remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        keep = np.invert(remove)
        matches = (g_pids[order] == q_pid).astype(np.int32)
        # compute cmc curve
        # binary vector, positions with value 1 are correct matches
        raw_cmc = matches[keep]
        if not np.any(raw_cmc):
            # this condition is true when query identity does not appear in gallery
            continue

        cmc = raw_cmc.cumsum()
        pos_idx = np.where(raw_cmc == 1)
        max_pos_idx = np.max(pos_idx)


        inp = cmc[max_pos_idx] / (max_pos_idx + 1.0)
        all_INP.append(inp)

        cmc[cmc > 1] = 1

        all_cmc.append(cmc[:max_rank])
        num_valid_q += 1.




        # compute average precision
        # reference: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Average_precision
        num_rel = raw_cmc.sum()
        tmp_cmc = raw_cmc.cumsum()
        #tmp_cmc = [x / (i + 1.) for i, x in enumerate(tmp_cmc)]
        y = np.arange(1, tmp_cmc.shape[0] + 1) * 1.0
        tmp_cmc = tmp_cmc / y
        tmp_cmc = np.asarray(tmp_cmc) * raw_cmc
        AP = tmp_cmc.sum() / num_rel
        all_AP.append(AP)

    assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    all_cmc = np.asarray(all_cmc).astype(np.float32)
    all_cmc = all_cmc.sum(0) / num_valid_q
    mAP = np.mean(all_AP)

    mINP = np.mean(all_INP)

    return all_cmc, mAP, mINP




def _gather_all(tensors, num_total_examples=None):
    """all_gather across ranks (no-op when not distributed), then trim sampler padding."""
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return [t[:num_total_examples] if num_total_examples else t for t in tensors]
    outputs = []
    for tensor in tensors:
        tensor = tensor.cuda()
        gathered = [tensor.clone() for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, tensor)
        out = torch.cat(gathered, dim=0).cpu()
        outputs.append(out[:num_total_examples] if num_total_examples else out)
    return outputs


class R1_mAP_Aniamls_eval():
    """
    leave_one_out=True : all N test features are used; each one in turn is the query and
                         the other N-1 are the gallery (num_query is ignored).
    leave_one_out=False: classic split, first num_query feats = query, rest = gallery.
    """
    def __init__(self, num_query=None, max_rank=50, feat_norm=True, reranking=False, leave_one_out=True, length=None):
        super(R1_mAP_Aniamls_eval, self).__init__()
        if not leave_one_out:
            assert num_query is not None, "num_query is required when leave_one_out=False"
        self.num_query = num_query
        self.max_rank = max_rank
        self.feat_norm = feat_norm
        self.reranking = reranking
        self.leave_one_out = leave_one_out
        self.length = length  # total #samples; used to drop DistributedSampler padding
        self.mINP = None
        self.reset()

    def reset(self):
        self.feats = []
        self.pids = []
        self.camids = []

    def update(self, output):  # called once for each batch
        feat, pid, camid = output[:3]  # ignore optional clothes_id
        self.feats.append(feat.detach().cpu())
        self.pids.append(torch.as_tensor(pid).cpu())
        self.camids.append(torch.as_tensor(camid).cpu())

    def compute(self):  # called after each epoch
        feats = torch.cat(self.feats, dim=0)
        pids = torch.cat(self.pids, dim=0)
        camids = torch.cat(self.camids, dim=0)
        feats, pids, camids = _gather_all([feats, pids, camids], self.length)
        if self.feat_norm:
            print("The test feature is normalized")
            feats = torch.nn.functional.normalize(feats, dim=1, p=2)  # along channel
        pids = pids.numpy()
        camids = camids.numpy()

        if self.leave_one_out:
            # every sample is a query; gallery = all samples (self is excluded in eval_func)
            print('=> Leave-one-out evaluation over {} test features'.format(feats.shape[0]))
            qf, q_pids, q_camids = feats, pids, camids
            gf, g_pids, g_camids = feats, pids, camids
        else:
            # query
            qf = feats[:self.num_query]
            q_pids = pids[:self.num_query]
            q_camids = camids[:self.num_query]

            # gallery
            gf = feats[self.num_query:]
            g_pids = pids[self.num_query:]
            g_camids = camids[self.num_query:]
        
        if self.reranking:
            print('=> Enter reranking')
            # distmat = re_ranking(qf, gf, k1=20, k2=6, lambda_value=0.3)
            distmat = re_ranking(qf, gf, k1=50, k2=15, lambda_value=0.3)

        else:
            print('=> Computing DistMat with euclidean_distance')
            distmat = euclidean_distance(qf, gf)
        cmc, mAP, mINP = eval_func(distmat, q_pids, g_pids, q_camids, g_camids,
                                   max_rank=self.max_rank, exclude_self=self.leave_one_out)

        self.mINP = mINP
        # same 7-tuple as utils.metrics.R1_mAP_eval in ICCV-CSCI-Person-ReID; mINP is in self.mINP
        return cmc, mAP, mINP, distmat, pids, camids, qf, gf

