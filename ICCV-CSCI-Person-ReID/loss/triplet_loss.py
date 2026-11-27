import torch
from torch import nn


def normalize(x, axis=-1):
    """Normalizing to unit length along the specified dimension.
    Args:
      x: pytorch Variable
    Returns:
      x: pytorch Variable, same shape as input
    """
    x = 1. * x / (torch.norm(x, 2, axis, keepdim=True).expand_as(x) + 1e-12)
    return x


def euclidean_dist(x, y):
    """
    Args:
      x: pytorch Variable, with shape [m, d]
      y: pytorch Variable, with shape [n, d]
    Returns:
      dist: pytorch Variable, with shape [m, n]
    """
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    dist = xx + yy
    dist = dist - 2 * torch.matmul(x, y.t())
    # dist.addmm_(1, -2, x, y.t())
    dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability
    return dist


def cosine_dist(x, y):
    """
    Args:
      x: pytorch Variable, with shape [m, d]
      y: pytorch Variable, with shape [n, d]
    Returns:
      dist: pytorch Variable, with shape [m, n]
    """
    m, n = x.size(0), y.size(0)
    x_norm = torch.pow(x, 2).sum(1, keepdim=True).sqrt().expand(m, n)
    y_norm = torch.pow(y, 2).sum(1, keepdim=True).sqrt().expand(n, m).t()
    xy_intersection = torch.mm(x, y.t())
    dist = xy_intersection/(x_norm * y_norm)
    dist = (1. - dist) / 2
    return dist


def hard_example_mining(dist_mat, labels, return_inds=False):

    assert dist_mat.ndim == 2
    assert dist_mat.size(0) == dist_mat.size(1)

    N = dist_mat.size(0)

    # Pairwise identity masks
    is_pos = labels[:, None].eq(labels[None, :])
    is_neg = ~is_pos

    # Exclude self-matches
    is_pos.fill_diagonal_(False)

    # Anchors that have at least one positive AND one negative in the batch.
    # The identity sampler can occasionally produce a batch where all samples
    # share one ID (no negatives) -- those anchors are dropped, not asserted on.
    valid = is_pos.any(dim=1) & is_neg.any(dim=1)

    # Hardest positive and negative mining
    dist_ap, p_inds = dist_mat.masked_fill(
        ~is_pos, float('-inf')
    ).max(dim=1)

    dist_an, n_inds = dist_mat.masked_fill(
        ~is_neg, float('inf')
    ).min(dim=1)

    dist_ap, dist_an = dist_ap[valid], dist_an[valid]

    if return_inds:
        return dist_ap, dist_an, p_inds[valid], n_inds[valid]

    return dist_ap, dist_an


class TripletLoss(object):
    """
    Triplet loss using HARDER example mining,
    modified based on original triplet loss using hard example mining
    """

    def __init__(self, margin=None, hard_factor=0.0):
        self.margin = margin
        self.hard_factor = hard_factor
        if margin is not None:
            self.ranking_loss = nn.MarginRankingLoss(margin=margin)
        else:
            self.ranking_loss = nn.SoftMarginLoss()

    def __call__(self, global_feat, labels, normalize_feature=False):
        if normalize_feature:
            global_feat = normalize(global_feat, axis=-1)
        dist_mat = euclidean_dist(global_feat, global_feat)
        dist_ap, dist_an = hard_example_mining(dist_mat, labels)

        if dist_ap.numel() == 0:
            # No anchor has both a positive and a negative (e.g. single-ID batch).
            # Return a zero loss that stays attached to the graph so DDP/AMP are happy.
            zero = global_feat.sum() * 0.0
            return zero, dist_ap, dist_an

        dist_ap *=(1.0 + self.hard_factor)
        dist_an *= (1.0 - self.hard_factor)

        y = dist_an.new().resize_as_(dist_an).fill_(1)
        if self.margin is not None:
            loss = self.ranking_loss(dist_an, dist_ap, y)
        else:
            loss = self.ranking_loss(dist_an - dist_ap, y)
        return loss, dist_ap, dist_an


