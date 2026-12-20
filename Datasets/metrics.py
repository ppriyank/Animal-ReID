import torch
import numpy as np
import os
from utils.reranking import re_ranking
import csv


def euclidean_distance(qf, gf):
    m = qf.shape[0]
    n = gf.shape[0]
    # dist_mat = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n) + \
            #    torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    # dist_mat.addmm_(1, -2, qf, gf.t())
    # return dist_mat.cpu().numpy()

    return torch.cdist(qf, gf, p=2).cpu().numpy()
    


def cosine_similarity(qf, gf, eps = 1e-7):
    
    qf = torch.nn.functional.normalize(qf, p=2, dim=1, eps=eps)
    gf = torch.nn.functional.normalize(gf, p=2, dim=1, eps=eps)

    similarity = qf.mm(gf.t())
    similarity = similarity.clamp(-1 + eps, 1 - eps)

    dist_mat = torch.acos(similarity)

    return dist_mat.cpu().numpy()


def unpack_part_feats(feats, num_parts, feat_norm=True):
    """feats: N x (D + P*D + P) packed by DinoV3_Parts_LoRA with TEST.PART_MATCH = [cls | parts | gates]
    -> cls N x D, parts N x P x D, gates N x P. feat_norm L2-normalises cls and every part separately."""
    P = num_parts
    F = feats.shape[1]
    assert (F - P) % (P + 1) == 0, \
        f"part-match feature of width {F} is not D + {P}*D + {P}: the model must be DinoV3_Parts_LoRA with TEST.PART_MATCH True"
    D = (F - P) // (P + 1)
    feats = feats.float()
    cls, parts, gates = feats[:, :D], feats[:, D:D + P * D].reshape(-1, P, D), feats[:, D + P * D:]
    if feat_norm:
        cls = torch.nn.functional.normalize(cls, dim=1, p=2)
        parts = torch.nn.functional.normalize(parts, dim=2, p=2)
    return cls, parts, gates


def part_match_distance(q, g, weight=1.0):
    """q, g: (cls, parts, gates) from unpack_part_feats (on the same device) -> Q x G distance:
    d(cls_q, cls_g) + weight * sum_p w_p d(part_q[p], part_g[p]) / max(1, sum_p w_p),   w_p = gate_q[p] * gate_g[p].
    The clamp (as in the training feature fusion) fades the part term out when no part is visible in both images."""
    q_cls, q_parts, q_gate = q
    g_cls, g_parts, g_gate = g
    d = torch.cdist(q_cls, g_cls)
    num = torch.zeros_like(d)
    den = torch.zeros_like(d)

    for p in range(q_parts.shape[1]):
        w = q_gate[:, p, None] * g_gate[None, :, p]
        num += w * torch.cdist(q_parts[:, p], g_parts[:, p])
        den += w
    return d + weight * num / den.clamp(min=1.0)


def part_match_distmat(qf, gf, num_parts, weight=1.0, feat_norm=True, chunk_size=1024):
    """Dense Q x G numpy distmat of part_match_distance, computed on the GPU in query chunks."""
    device = torch.device('cuda', torch.cuda.current_device()) if torch.cuda.is_available() else torch.device('cpu')
    g = [t.to(device) for t in unpack_part_feats(gf, num_parts, feat_norm)]
    out = []
    for s in range(0, qf.shape[0], chunk_size):
        q = [t.to(device) for t in unpack_part_feats(qf[s:s + chunk_size], num_parts, feat_norm)]
        out.append(part_match_distance(q, g, weight).cpu())
    return torch.cat(out, dim=0).numpy()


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
        cmc = cmc[:max_rank]
        if len(cmc) < max_rank:
            cmc = np.pad( cmc, (0, max_rank - len(cmc)), mode='edge')            
        all_cmc.append(cmc)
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
    def __init__(self, num_query=None, max_rank=50, feat_norm=True, reranking=False, leave_one_out=True, length=None,
                 part_match=None):
        super(R1_mAP_Aniamls_eval, self).__init__()
        # part_match: None (one feature per image) or dict(num_parts=P, weight=w): packed [cls | parts | gates]
        # features scored with part_match_distance (cls distance + w * part-to-part distance)
        self.part_match = part_match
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
        if self.feat_norm and not self.part_match:   # part_match normalises cls and each part on its own
            print("The test feature is normalized")
            feats = torch.nn.functional.normalize(feats, dim=1, p=2)  # along channel
        pids = pids.numpy()
        camids = camids.numpy()

        if self.leave_one_out:
            assert self.reranking is False, "Reanking is not established"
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
            assert not self.part_match, "Re-ranking with part matching is not implemented"
            print('=> Enter reranking')
            # distmat = re_ranking(qf, gf, k1=20, k2=6, lambda_value=0.3)
            distmat = re_ranking(qf, gf, k1=50, k2=15, lambda_value=0.3)

        elif self.part_match:
            distmat = part_match_distmat(qf, gf, self.part_match['num_parts'], self.part_match['weight'], self.feat_norm)
            print('=> Computed DistMat with part matching (cls + {} x parts)'.format(self.part_match['weight']), distmat.shape)
        else:
            distmat = euclidean_distance(qf, gf)
            print('=> Computed DistMat with euclidean_distance', distmat.shape)
            
        cmc, mAP, mINP = eval_func(distmat, q_pids, g_pids, q_camids, g_camids,
                                   max_rank=self.max_rank, exclude_self=self.leave_one_out)

        self.mINP = mINP
        # same 7-tuple as utils.metrics.R1_mAP_eval in ICCV-CSCI-Person-ReID; mINP is in self.mINP
        self.reset()
        return cmc, mAP, mINP, distmat, pids, camids, qf, gf





# ------------------------------------------------------------------------------------------
# Memory-safe leave-one-out evaluation for very large test sets (Petface "Dog": ~82k images).
#
# R1_mAP_Aniamls_eval builds the full N x N distmat on the CPU (82673^2 float32 = 27 GB) and
# then np.argsort's it (int64 = 55 GB). That happens on every rank, so the job gets OOM-killed.
# This version handles `chunk_size` queries at a time on the GPU. It keeps only the running sums
# of CMC/AP/INP and never builds the full distmat. Queries are split across DDP ranks and the
# sums are all-reduced, so every rank gets the same result.
# The metric definitions are the same as eval_func(), so the numbers are directly comparable.
# ------------------------------------------------------------------------------------------

@torch.no_grad()
def eval_func_chunked(qf, gf, q_pids, g_pids, q_camids, g_camids, max_rank=50, exclude_self=False,
                      q_index=None, chunk_size=512, device=None, part_match=None, feat_norm=True):
    """Returns UNNORMALISED sums: (cmc_sum[max_rank], AP_sum, INP_sum, num_valid_q).

    q_index: column of each query inside the gallery (needed for exclude_self when qf is a
             slice of gf, e.g. one rank's share of the queries).
    """
    device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    if part_match:   # packed [cls | parts | gates]: unpack the gallery once, each query chunk in the loop
        g_unpacked = [t.to(device) for t in unpack_part_feats(gf, part_match['num_parts'], feat_norm)]
    else:
        gf = gf.to(device, torch.float32)
    g_pids = torch.as_tensor(g_pids, device=device)
    g_camids = torch.as_tensor(g_camids, device=device)
    q_pids = torch.as_tensor(q_pids, device=device)
    q_camids = torch.as_tensor(q_camids, device=device)
    num_q, num_g = qf.shape[0], gf.shape[0]
    if exclude_self:
        q_index = torch.arange(num_q, device=device) if q_index is None else torch.as_tensor(q_index, device=device)
    eff_g = num_g - 1 if exclude_self else num_g
    if eff_g < max_rank:
        max_rank = eff_g
        print("Note: number of gallery samples is quite small, got {}".format(eff_g))

    ranks = torch.arange(1, num_g + 1, device=device, dtype=torch.float32)  # 1-based positions
    cmc_sum = torch.zeros(max_rank, dtype=torch.float64, device=device)
    ap_sum = torch.zeros((), dtype=torch.float64, device=device)
    inp_sum = torch.zeros((), dtype=torch.float64, device=device)
    n_valid = torch.zeros((), dtype=torch.float64, device=device)

    for s in range(0, num_q, chunk_size):
        e = min(s + chunk_size, num_q)
        B = e - s
        if part_match:
            q_unpacked = [t.to(device) for t in unpack_part_feats(qf[s:e], part_match['num_parts'], feat_norm)]
            d = part_match_distance(q_unpacked, g_unpacked, part_match['weight'])  # (B, G)
            del q_unpacked
        else:
            d = torch.cdist(qf[s:e].to(device, torch.float32), gf)              # (B, G)
        same_pid = q_pids[s:e, None] == g_pids[None, :]
        # removed from the ranking: same pid & same cam (market1501 rule), plus self
        invalid = same_pid & (q_camids[s:e, None] == g_camids[None, :])
        if exclude_self:
            invalid[torch.arange(B, device=device), q_index[s:e]] = True
        # removed items go to the end. Kept items keep their relative order, so their ranks
        # are 1..K, the same as compacting with matches[keep] in eval_func.
        d.masked_fill_(invalid, float('inf'))
        order = d.argsort(dim=1)
        del d
        raw = torch.gather(same_pid & ~invalid, 1, order)                         # (B, G) bool
        del order, same_pid, invalid

        num_rel = raw.sum(1)
        valid = num_rel > 0          # query identity has no other image in the gallery -> skipped
        if not bool(valid.any()):
            continue
        raw = raw[valid].float()
        num_rel = num_rel[valid].float()
        cum = raw.cumsum(1)

        cmc_sum += (cum[:, :max_rank] > 0).sum(0).double()
        ap_sum += ((cum / ranks) * raw).sum(1).div(num_rel).sum().double()
        last_pos = (raw * ranks).amax(1)                                          # 1-based
        inp_sum += (num_rel / last_pos).sum().double()
        n_valid += valid.sum().double()
        del raw, cum

    return cmc_sum, ap_sum, inp_sum, n_valid


class R1_mAP_Animals_eval_chunked(R1_mAP_Aniamls_eval):
    """Drop-in replacement for R1_mAP_Aniamls_eval for huge test sets (Dog).
    compute() returns the same 8-tuple, but distmat is None because it is never built."""
    def __init__(self, *args, chunk_size=512, **kwargs):
        super(R1_mAP_Animals_eval_chunked, self).__init__(*args, **kwargs)
        assert not self.reranking, "Re-ranking needs the full distmat; not supported in chunked eval"
        self.chunk_size = chunk_size

    def compute(self):
        import torch.distributed as dist
        feats = torch.cat(self.feats, dim=0)
        pids = torch.cat(self.pids, dim=0)
        camids = torch.cat(self.camids, dim=0)
        feats, pids, camids = _gather_all([feats, pids, camids], self.length)
        feats = feats.float()
        if self.feat_norm and not self.part_match:   # part_match normalises cls and each part on its own
            print("The test feature is normalized")
            feats = torch.nn.functional.normalize(feats, dim=1, p=2)

        distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
        device = torch.device('cuda', torch.cuda.current_device()) if torch.cuda.is_available() else torch.device('cpu')

        if self.leave_one_out:
            print('=> [chunked] Leave-one-out evaluation over {} test features'.format(feats.shape[0]))
            gf, g_pids, g_camids = feats, pids, camids
            all_q = torch.arange(feats.shape[0])
        else:
            gf, g_pids, g_camids = feats[self.num_query:], pids[self.num_query:], camids[self.num_query:]
            all_q = torch.arange(self.num_query)

        # this rank's share of the queries
        my_q = torch.tensor_split(all_q, world)[rank]
        q_src = feats if self.leave_one_out else feats[:self.num_query]
        q_pid_src = pids if self.leave_one_out else pids[:self.num_query]
        q_cam_src = camids if self.leave_one_out else camids[:self.num_query]

        cmc_sum, ap_sum, inp_sum, n_valid = eval_func_chunked(
            q_src[my_q], gf, q_pid_src[my_q], g_pids, q_cam_src[my_q], g_camids,
            max_rank=self.max_rank, exclude_self=self.leave_one_out,
            q_index=my_q if self.leave_one_out else None,
            chunk_size=self.chunk_size, device=device, part_match=self.part_match, feat_norm=self.feat_norm)

        stats = torch.cat([cmc_sum, ap_sum.view(1), inp_sum.view(1), n_valid.view(1)])
        if distributed:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        stats = stats.cpu().numpy()
        cmc_sum, ap_sum, inp_sum, n_valid = stats[:-3], stats[-3], stats[-2], stats[-1]
        assert n_valid > 0, "Error: all query identities do not appear in gallery"
        print('=> [chunked] Evaluated {} valid queries'.format(int(n_valid)))

        cmc = (cmc_sum / n_valid).astype(np.float32)
        mAP = float(ap_sum / n_valid)
        mINP = float(inp_sum / n_valid)
        self.mINP = mINP
        torch.cuda.empty_cache()
        self.reset()
        return cmc, mAP, mINP, None, pids.numpy(), camids.numpy(), q_src, gf


# datasets whose test set is too large for the dense N x N evaluator
LARGE_ANIMAL_DATASETS = {'Dog'}

def build_animal_evaluator(dataset_name, **kwargs):
    if dataset_name in LARGE_ANIMAL_DATASETS:
        print('=> Using memory-safe chunked evaluator for {}'.format(dataset_name))
        return R1_mAP_Animals_eval_chunked(**kwargs)
    return R1_mAP_Aniamls_eval(**kwargs)
