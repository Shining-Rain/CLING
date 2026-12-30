import torch
import torch.nn as nn
from torch.autograd import Function
from psd2.utils import comm
import functools
import torch.nn.functional as F
from psd2.config import configurable


def _lb_feat_update(lookup_table, labeled_feats, labeled_ids, labeled_mms, do_norm):
    for indx, label in enumerate(labeled_ids):
        if labeled_mms[indx] < 1:
            lookup_table[label] = (
                labeled_mms[indx] * lookup_table[label]
                + (1 - labeled_mms[indx]) * labeled_feats[indx]
            )
            if do_norm:
                # A zero feature or an exactly opposing update can cancel the row.
                lookup_table[label] = F.normalize(lookup_table[label], dim=0, eps=1e-6)


@torch.no_grad()
def _ulb_feat_update(queue, tail, unlabeled_feats, length):
    """Enqueue anonymous features during backward. The tail is the next free row."""
    capacity, count = queue.shape[0], unlabeled_feats.shape[0]
    if count == 0 or capacity == 0:
        return
    start = int(tail.item())
    next_tail = (start + count) % capacity
    if count > capacity:
        # Only the last turn survives, but advance by the original batch size.
        unlabeled_feats = unlabeled_feats[-capacity:]
        start, count = next_tail, capacity
    first = min(count, capacity - start)
    queue[start:start + first, :length].copy_(unlabeled_feats[:first, :length])
    if first < count:
        queue[:count - first, :length].copy_(unlabeled_feats[first:, :length])
    # Commit in place so the registered buffer and checkpoint keep the new offset.
    tail.fill_(next_tail)


def _update_table_sync(lookup_table, pid_labels, features, momentums, feat_update_func):
    labeled_mask = pid_labels > -1
    labeled_feats = features[labeled_mask]
    labeled_ids = pid_labels[labeled_mask]
    labeled_mms = momentums[labeled_mask]
    labeled_tuple = (labeled_feats, labeled_ids, labeled_mms)
    comm.synchronize()
    all_labeled_tuples = comm.all_gather(labeled_tuple)
    all_labeled_feats = []
    all_labeled_ids = []
    all_labeled_mms = []
    for feats, ids, mms in all_labeled_tuples:
        if feats.shape[0] == 0:
            continue
        all_labeled_feats.append(feats.to(labeled_feats.device))
        all_labeled_ids.append(ids.to(labeled_ids.device))
        all_labeled_mms.append(mms.to(labeled_mms.device))
    if len(all_labeled_feats) > 0:
        cat_labeled_feats = torch.cat(all_labeled_feats, dim=0)
        cat_labeled_ids = torch.cat(all_labeled_ids, dim=0)
        cat_labeled_mms = torch.cat(all_labeled_mms, dim=0)
        feat_update_func(
            lookup_table, cat_labeled_feats, cat_labeled_ids, cat_labeled_mms
        )


def _update_table_usync(
    lookup_table, pid_labels, features, momentums, feat_update_func
):
    labeled_mask = pid_labels > -1
    labeled_feats = features[labeled_mask]
    labeled_ids = pid_labels[labeled_mask]
    labeled_mms = momentums[labeled_mask]
    feat_update_func(lookup_table, labeled_feats, labeled_ids, labeled_mms)


def _update_queue_sync(queue, tail, pid_labels, features, uplen):
    unlabeled_mask = pid_labels == -1
    unlabeled_feats = features[unlabeled_mask]
    comm.synchronize()
    all_unlabeled_feats = comm.all_gather(unlabeled_feats)
    all_unlabeled_feats = [
        feats.to(unlabeled_feats.device)
        for feats in all_unlabeled_feats
        if feats.shape[0] > 0
    ]
    if len(all_unlabeled_feats) > 0:
        all_unlabeled_feats = torch.cat(all_unlabeled_feats, dim=0)
        _ulb_feat_update(queue, tail, all_unlabeled_feats, uplen)


def _update_queue_usync(queue, tail, pid_labels, features, uplen):
    unlabeled_mask = pid_labels == -1
    unlabeled_feats = features[unlabeled_mask]
    if unlabeled_feats.shape[0] > 0:
        _ulb_feat_update(queue, tail, unlabeled_feats, uplen)


def _match_memory(ctx, features, pid_labels, memory):
    # Image and text losses share the live memory. Their backward passes update
    # it in sequence, but each Jacobian must use the values from its own forward.
    snapshot = memory.detach().to(dtype=features.dtype, copy=True)
    ctx.save_for_backward(features, pid_labels, snapshot)
    return features.mm(snapshot.t())


def _matching_backward(ctx, grad_output):
    features, pid_labels, snapshot = ctx.saved_tensors
    grad_feats = None
    if ctx.needs_input_grad[0]:
        # With autocast the forward matmul may use a lower precision than storage.
        grad_feats = grad_output.mm(snapshot.to(grad_output.dtype)).to(features.dtype)
    return features, pid_labels, grad_feats


class LabeledMatching(Function):
    @staticmethod
    def forward(ctx, features, pid_labels, lookup_table, momentum):
        ctx.lookup_table = lookup_table
        ctx.momentum = momentum
        return _match_memory(ctx, features, pid_labels, lookup_table)

    @staticmethod
    def backward(ctx, grad_output):
        features, pid_labels, grad_feats = _matching_backward(ctx, grad_output)
        lookup_table = ctx.lookup_table
        momentum = ctx.momentum

        _update_table_sync(
            lookup_table,
            pid_labels,
            features,
            momentum,
            feat_update_func=functools.partial(_lb_feat_update, do_norm=False),
        )
        return grad_feats, None, None, None


class LabeledMatchingUsync(LabeledMatching):
    @staticmethod
    def backward(ctx, grad_output):
        features, pid_labels, grad_feats = _matching_backward(ctx, grad_output)
        lookup_table = ctx.lookup_table
        momentum = ctx.momentum

        _update_table_usync(
            lookup_table,
            pid_labels,
            features,
            momentum,
            feat_update_func=functools.partial(_lb_feat_update, do_norm=False),
        )
        return grad_feats, None, None, None


class LabeledMatchingNorm(LabeledMatching):
    @staticmethod
    def backward(ctx, grad_output):
        features, pid_labels, grad_feats = _matching_backward(ctx, grad_output)
        lookup_table = ctx.lookup_table
        momentum = ctx.momentum

        _update_table_sync(
            lookup_table,
            pid_labels,
            features,
            momentum,
            feat_update_func=functools.partial(_lb_feat_update, do_norm=True),
        )
        return grad_feats, None, None, None


class LabeledMatchingNormUsync(LabeledMatching):
    @staticmethod
    def backward(ctx, grad_output):
        features, pid_labels, grad_feats = _matching_backward(ctx, grad_output)
        lookup_table = ctx.lookup_table
        momentum = ctx.momentum

        _update_table_usync(
            lookup_table,
            pid_labels,
            features,
            momentum,
            feat_update_func=functools.partial(_lb_feat_update, do_norm=True),
        )
        return grad_feats, None, None, None


class LabeledMatchingLayer(nn.Module):
    """
    Labeled matching of OIM loss function.
    """

    def __init__(self, num_persons=5532, feat_len=256, sync=True):
        """
        Args:
            num_persons (int): Number of labeled persons.
            feat_len (int): Length of the feature extracted by the network.
        """
        super(LabeledMatchingLayer, self).__init__()
        self.register_buffer("lookup_table", torch.zeros(num_persons, feat_len))
        self.sync = sync

    def _scores_sync(self, features, pids, mms):
        return LabeledMatching.apply(features, pids, self.lookup_table, mms)

    def _scores_usync(self, features, pids, mms):
        return LabeledMatchingUsync.apply(features, pids, self.lookup_table, mms)

    @property
    def weight(self):
        return self.lookup_table

    def forward(self, features, pid_labels, momentums=None):
        """
        Args:
            features (Tensor[N, feat_len]): Features of the proposals.
            pid_labels (Tensor[N]): Ground-truth person IDs of the proposals.

        Returns:
            scores (Tensor[N, num_persons]): Labeled matching scores, namely the similarities
                                             between proposals and labeled persons.
        """
        if momentums is None:
                n_feats = features.shape[0]
                momentums = features.new_zeros(n_feats) + 0.5
        if self.sync:
                scores = self._scores_sync(features, pid_labels, momentums)
        else:
                scores = self._scores_usync(features, pid_labels, momentums)

        return scores
    def scores(self, features):
        return features.mm(self.lookup_table.t())


class LabeledMatchingLayerNorm(LabeledMatchingLayer):
    """
    Labeled matching of OIM loss function.
    """

    def _scores_sync(self, features, pids, mms):
        return LabeledMatchingNorm.apply(features, pids, self.lookup_table, mms)

    def _scores_usync(self, features, pids, mms):
        return LabeledMatchingNormUsync.apply(features, pids, self.lookup_table, mms)


class UnlabeledMatching(Function):
    @staticmethod
    def forward(ctx, features, pid_labels, queue, tail):
        ctx.queue = queue
        ctx.tail = tail
        return _match_memory(ctx, features, pid_labels, queue)

    @staticmethod
    def backward(ctx, grad_output):
        features, pid_labels, grad_feats = _matching_backward(ctx, grad_output)
        queue = ctx.queue
        tail = ctx.tail

        _update_queue_sync(queue, tail, pid_labels, features, 64)
        return grad_feats, None, None, None


class UnlabeledMatchingUsync(UnlabeledMatching):
    @staticmethod
    def backward(ctx, grad_output):
        features, pid_labels, grad_feats = _matching_backward(ctx, grad_output)
        queue = ctx.queue
        tail = ctx.tail

        _update_queue_usync(queue, tail, pid_labels, features, 64)
        return grad_feats, None, None, None


class UnlabeledMatchingLayer(nn.Module):
    """
    Unlabeled matching of OIM loss function.
    """

    def __init__(self, queue_size=5000, feat_len=256, sync=True):
        """
        Args:
            queue_size (int): Size of the queue saving the features of unlabeled persons.
            feat_len (int): Length of the feature extracted by the network.
        """
        super(UnlabeledMatchingLayer, self).__init__()
        self.register_buffer("queue", torch.zeros(queue_size, feat_len))
        self.register_buffer("tail", torch.tensor([0]))
        self.sync = sync

    def _scores_sync(self, features, pids):
        return UnlabeledMatching.apply(features, pids, self.queue, self.tail)

    def _scores_usync(self, features, pids):
        return UnlabeledMatchingUsync.apply(features, pids, self.queue, self.tail)

    def forward(self, features, pid_labels):
        """
        Args:
            features (Tensor[N, feat_len]): Features of the proposals.
            pid_labels (Tensor[N]): Ground-truth person IDs of the proposals.

        Returns:
            scores (Tensor[N, queue_size]): Unlabeled matching scores, namely the similarities
                                            between proposals and unlabeled persons.
        """
        if self.sync:
                scores = self._scores_sync(features, pid_labels)
        else:
                scores = self._scores_usync(features, pid_labels)
        return scores
    def scores(self, features):
        return features.mm(self.queue.t())


class UnlabeledMatchingFull(UnlabeledMatching):
    @staticmethod
    def backward(ctx, grad_output):
        features, pid_labels, grad_feats = _matching_backward(ctx, grad_output)
        queue = ctx.queue
        tail = ctx.tail

        _update_queue_sync(queue, tail, pid_labels, features, features.shape[1])
        return grad_feats, None, None, None


class UnlabeledMatchingFullUsync(UnlabeledMatching):
    @staticmethod
    def backward(ctx, grad_output):
        features, pid_labels, grad_feats = _matching_backward(ctx, grad_output)
        queue = ctx.queue
        tail = ctx.tail

        _update_queue_usync(queue, tail, pid_labels, features, features.shape[1])
        return grad_feats, None, None, None

    def _scores_sync(self, features, pids):
        return UnlabeledMatchingFull.apply(features, pids, self.queue, self.tail)

    def _scores_usync(self, features, pids):
        return UnlabeledMatchingFullUsync.apply(features, pids, self.queue, self.tail)


class UnlabeledMatchingFullLayer(UnlabeledMatchingLayer):
    def _scores_sync(self, features, pids):
        return UnlabeledMatchingFull.apply(features, pids, self.queue, self.tail)

    def _scores_usync(self, features, pids):
        return UnlabeledMatchingFullUsync.apply(features, pids, self.queue, self.tail)


layers_map = {
    "lb_norm": LabeledMatchingLayerNorm,
    "ulb_full": UnlabeledMatchingFullLayer,
}


class OIMLoss(nn.Module):
    @configurable
    def __init__(
        self,
        lb_layer,
        ulb_layer,
        lb_factor,
        ulb_factor,
        num_lb,
        num_ulb,
        feat_len,
        do_normalize=True,
        sync=True,
        use_focal=True,
        focal_alpha=1,
        focal_gamma=2,
        loss_weight=1.0,
    ):
        super().__init__()
        self.lb_layer = layers_map[lb_layer](num_lb, feat_len, sync)
        if num_ulb == 0:
            self.ulb_layer = None
        else:
            self.ulb_layer = layers_map[ulb_layer](num_ulb, feat_len, sync)
        self.lb_factor = lb_factor
        self.ulb_factor = ulb_factor
        self.use_focal = use_focal
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.do_normalize = do_normalize
        self.loss_weight = loss_weight

    @classmethod
    def from_config(cls, cfg):
        loss_cfg = cfg.PERSON_SEARCH.REID.LOSS
        assert hasattr(loss_cfg, "OIM")
        oim_cfg = loss_cfg.OIM
        ret = {
            "lb_layer": oim_cfg.LB_LAYER,
            "ulb_layer": oim_cfg.ULB_LAYER,
            "lb_factor": oim_cfg.LB_FACTOR,
            "ulb_factor": oim_cfg.ULB_FACTOR,
            "num_lb": oim_cfg.NUM_LB,
            "num_ulb": oim_cfg.LEN_ULB,
            "feat_len": oim_cfg.FEAT_DIM,
            "do_normalize": oim_cfg.NORM_FEAT,
            "sync": oim_cfg.SYNC_MEMORY,
            "loss_weight": oim_cfg.LOSS_WEIGHT,
            "use_focal": True,
            "focal_alpha": 1.0,
            "focal_gamma": 2.0,
        }
        return ret

    def forward(self, pfeats, pids, lb_mms=None,return_scores=False):
            pos_mask = pids > -2
            pfeats = pfeats[pos_mask]
            pids = pids[pos_mask]
            if lb_mms is not None:
                lb_mms = lb_mms[pos_mask]
            if pfeats.dtype in (torch.float16, torch.bfloat16):
                pfeats = pfeats.float()
            if self.do_normalize:
                # A directionless feature has no cosine gradient. Dividing its
                # gradient by a tiny epsilon would overflow a half-precision input.
                norm = pfeats.norm(dim=-1, keepdim=True)
                pfeats = (pfeats / norm.clamp_min(1e-12)).masked_fill(norm == 0, 0.)
            lb_matching_scores = self.lb_layer(pfeats, pids, lb_mms) * self.lb_factor
            if self.ulb_layer:
                ulb_matching_scores = self.ulb_layer(pfeats, pids) * self.ulb_factor
                matching_scores = torch.cat(
                    (lb_matching_scores, ulb_matching_scores), dim=1
                )
            else:
                matching_scores = lb_matching_scores
            pid_labels = pids.clone()
            pid_labels[pid_labels == -2] = -1
            n_lb_feats = (pid_labels > -1).sum()
            if n_lb_feats == 0:
                loss_oim = matching_scores.sum() * 0.0
            else:
                if self.use_focal:
                    log_p = F.log_softmax(matching_scores, dim=1)
                    focal_p_i = (
                        self.focal_alpha * (1 - log_p.exp()) ** self.focal_gamma * log_p
                    )
                    loss_oim = F.nll_loss(
                        focal_p_i, pid_labels, reduction="none", ignore_index=-1
                    )
                else:
                    loss_oim = F.cross_entropy(
                        matching_scores, pid_labels, reduction="none", ignore_index=-1
                    )
            comm.synchronize()
            all_num_lb = comm.all_gather(n_lb_feats)
            num_lb = sum([num.to("cpu") for num in all_num_lb])
            num_lb = torch.clamp(num_lb / comm.get_world_size(), min=1).item()
            loss_val = loss_oim.sum() / num_lb
            ret={"loss_oim": loss_val * self.loss_weight}
            if return_scores:
                ret["match_scores"]=matching_scores
            return ret
