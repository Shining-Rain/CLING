import copy
from collections import OrderedDict
from typing import List
import psd2.utils.comm as comm
import torch
import torch.nn.functional as F
import logging
from .evaluator import DatasetEvaluator
import itertools
import os
import numpy as np
import math

from .paper_ranking import (
    blend_scores, gallery_graph_fields, gallery_model_signature, paper_image_scores,
)

logger = logging.getLogger(__name__)


def _load_torch_payload(path):
    """Load saved gallery evidence on CPU across PyTorch versions."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class QueryEvaluator(DatasetEvaluator):
    strict_base = False

    def __init__(
        self,
        dataset_name,
        distributed,
        output_dir,
        s_threds=[0.05, 0.2, 0.5, 0.7],
        lambda_g=0.2,
        lambda_r=0.0,
        paper_rank_mix=0.0,
        paper_lambda_g=0.2,
        paper_lambda_r=0.05,
        paper_strict_iou=True,
        paper_additive=False,
        strict_base=False,
    ) -> None:
        self._distributed = distributed
        self._output_dir = output_dir
        self.dataset_name = dataset_name

        self._cpu_device = torch.device("cpu")
        self._logger = logging.getLogger(__name__)
        inf_rts = _load_torch_payload(
            os.path.join(
                self._output_dir,
                "_gallery_gt_inf.pt"
                if "GT" not in self.dataset_name
                else "_gallery_gt_infgt.pt",
            ),
        )
        self.paper_rank_mix = float(paper_rank_mix)
        self.strict_base = bool(strict_base)
        if self.strict_base != ("strict_base_model_signature" in inf_rts):
            raise ValueError("Gallery cache and query scoring mode differ. Run the matching gallery split first.")
        self.paper_additive = bool(paper_additive)
        self.paper_lambda_g = float(paper_lambda_g)
        self.paper_lambda_r = float(paper_lambda_r)
        self.paper_strict_iou = bool(paper_strict_iou)
        if not 0 <= self.paper_rank_mix <= 1:
            raise ValueError("PAPER_RANK_MIX must be in [0, 1].")
        self.paper_graph = None
        signature_key = "strict_base_model_signature" if self.strict_base else "paper_model_signature"
        self._gallery_model_signature = inf_rts.get(signature_key)
        self.gts = inf_rts["gts"]
        self.infs = inf_rts["infs"]
        self.gtfs = inf_rts["gt_fnames"]
        self.topks = [1, 5, 10]
        self.det_score_thresh = s_threds
        self.ignore_cam_id = False
        self.lambda_g = float(lambda_g)
        self.lambda_r = float(lambda_r)
        self._relation_weight = 1.0
        self._transport_steps = 8
        self._transport_epsilon = 0.07
        self._topk_confusers = 16
        self.aps = {st: [] for st in self.det_score_thresh}
        self.accs = {st: [] for st in self.det_score_thresh}


    @property
    def needs_legacy_scores(self):
        return not self.strict_base and (self.paper_rank_mix != 1.0 or self.paper_additive)

    def bind_model(self, model):
        if self.paper_rank_mix or self.strict_base:
            if self._gallery_model_signature != gallery_model_signature(model):
                raise ValueError("Gallery cache weights differ. Run the matching gallery split first.")
        if self.paper_rank_mix:
            self.paper_graph = getattr(model, "module", model).paper_graph

    def reset(self):
        self.aps = {st: [] for st in self.det_score_thresh}
        self.accs = {st: [] for st in self.det_score_thresh}

    def _prepare_struct_nodes(self, nodes):
        if nodes is None or nodes.numel() == 0:
            return None
        norm = F.normalize(nodes, dim=-1).float()
        return {"norm": norm}

    def _prepare_query_struct(self, q_nodes_a, q_nodes_r):
        return {
            "a": self._prepare_struct_nodes(q_nodes_a),
            "r": self._prepare_struct_nodes(q_nodes_r),
        }

    def _build_gallery_entry(self, img_id, score_thred):
        img_save_all = self.infs[img_id]
        if isinstance(img_save_all, dict):
            scores = img_save_all["scores"].view(-1)
            boxes = img_save_all["boxes"]
            keep = scores >= score_thred
            if boxes.numel() == 0:
                det = boxes.new_zeros((0, 5))
            else:
                det = torch.cat([boxes[keep], scores[keep].unsqueeze(1)], dim=-1)
            feats = img_save_all["reid_feats"][keep]
            nodes_a = img_save_all.get("graph_nodes_a", None)
            nodes_r = img_save_all.get("graph_nodes_r", None)
            if nodes_a is not None:
                nodes_a = nodes_a[keep]
            if nodes_r is not None:
                nodes_r = nodes_r[keep]
            residual_evidence = img_save_all.get("residual_evidence", None)
            if residual_evidence is not None:
                residual_evidence = residual_evidence[keep]
            instance_bound_nodes = img_save_all.get("instance_bound_visual_nodes", None)
            instance_bound_reliability = img_save_all.get("instance_bound_visual_reliability", None)
            if instance_bound_nodes is not None:
                instance_bound_nodes = instance_bound_nodes[keep]
            if instance_bound_reliability is not None:
                instance_bound_reliability = instance_bound_reliability[keep]
        else:
            keep = img_save_all[:, 4] >= score_thred
            filtered = img_save_all[keep]
            det = filtered[:, :5]
            feats = filtered[:, 5:]
            nodes_a = None
            nodes_r = None
            residual_evidence = None
            instance_bound_nodes = None
            instance_bound_reliability = None
        entry = {
            "det": det,
            "feat": feats,
            "nodes_a": nodes_a,
            "nodes_r": nodes_r,
            "residual_evidence": residual_evidence,
            "instance_bound_visual_nodes": instance_bound_nodes,
            "instance_bound_visual_reliability": instance_bound_reliability,
            "struct_a": None,
            "struct_r": None,
        }
        if self.paper_rank_mix:
            entry["paper_visual"] = gallery_graph_fields(img_save_all, keep)
        entry["struct_a"] = self._prepare_struct_nodes(nodes_a)
        entry["struct_r"] = self._prepare_struct_nodes(nodes_r)
        return entry

    def _get_gallery_entry(self, img_id, score_thred):
        return self._build_gallery_entry(img_id, score_thred)

    def _get_gallery_dets(self, img_id, score_thred):
        return self._get_gallery_entry(img_id, score_thred)["det"]

    def _get_gallery_feats(self, img_id, score_thred):
        return self._get_gallery_entry(img_id, score_thred)["feat"]

    def _get_gallery_nodes(self, img_id, score_thred):
        entry = self._get_gallery_entry(img_id, score_thred)
        return entry["nodes_a"], entry["nodes_r"]

    @staticmethod
    def _normalize_query_feat(feat_q):
        if feat_q.ndim > 1:
            return feat_q.view(-1)
        return feat_q

    @staticmethod
    def _extract_query_nodes(pred_instances):
        if pred_instances.has("graph_nodes_a") and pred_instances.has("graph_nodes_r"):
            q_nodes_a = pred_instances.graph_nodes_a
            q_nodes_r = pred_instances.graph_nodes_r
            if q_nodes_a.ndim == 3 and q_nodes_a.shape[0] == 1:
                q_nodes_a = q_nodes_a[0]
            if q_nodes_r.ndim == 3 and q_nodes_r.shape[0] == 1:
                q_nodes_r = q_nodes_r[0]
            return q_nodes_a, q_nodes_r
        return None, None

    @staticmethod
    def _extract_query_residual_evidence(pred_instances):
        if pred_instances.has("residual_evidence"):
            evidence = pred_instances.residual_evidence
            if evidence.ndim == 2 and evidence.shape[0] == 1:
                evidence = evidence[0]
            return evidence.view(-1)
        return None

    @staticmethod
    def _extract_query_instance_bound(pred_instances):
        keys = (
            "instance_bound_text_nodes",
            "instance_bound_text_mask",
            "instance_bound_text_edge_mask",
            "instance_bound_edge_types",
        )
        if not all(pred_instances.has(key) for key in keys):
            return None
        nodes = pred_instances.instance_bound_text_nodes
        mask = pred_instances.instance_bound_text_mask
        edge_mask = pred_instances.instance_bound_text_edge_mask
        edge_types = pred_instances.instance_bound_edge_types
        if nodes.ndim == 3 and nodes.shape[0] == 1:
            nodes = nodes[0]
        if mask.ndim == 2 and mask.shape[0] == 1:
            mask = mask[0]
        if edge_mask.ndim == 3 and edge_mask.shape[0] == 1:
            edge_mask = edge_mask[0]
        return {
            "nodes": nodes,
            "mask": mask,
            "edge_mask": edge_mask,
            "edge_types": edge_types,
        }

    def _sinkhorn_transport(self, cost: torch.Tensor):
        eps = self._transport_epsilon
        logK = -cost / eps
        log_row = torch.full((cost.shape[0],), -math.log(cost.shape[0]), device=cost.device, dtype=cost.dtype)
        log_col = torch.full((cost.shape[1],), -math.log(cost.shape[1]), device=cost.device, dtype=cost.dtype)
        u = torch.zeros_like(log_row)
        v = torch.zeros_like(log_col)
        for _ in range(self._transport_steps):
            u = log_row - torch.logsumexp(logK + v.unsqueeze(0), dim=1)
            v = log_col - torch.logsumexp(logK + u.unsqueeze(1), dim=0)
        return torch.exp(logK + u.unsqueeze(1) + v.unsqueeze(0))

    def _structured_transport_cost(self, src_nodes: torch.Tensor, tgt_nodes: torch.Tensor):
        if src_nodes is None or tgt_nodes is None or src_nodes.numel() == 0 or tgt_nodes.numel() == 0:
            return None
        src = F.normalize(src_nodes, dim=-1).float()
        tgt = F.normalize(tgt_nodes, dim=-1).float()
        cost = 1.0 - torch.matmul(src, tgt.t()).clamp(-1.0, 1.0)
        P = self._sinkhorn_transport(cost)
        return (P * cost).sum()

    def _sinkhorn_transport_batched(self, cost: torch.Tensor):
        eps = self._transport_epsilon
        logK = -cost / eps
        log_row = torch.full((cost.shape[0], cost.shape[1]), -math.log(cost.shape[1]), device=cost.device, dtype=cost.dtype)
        log_col = torch.full((cost.shape[0], cost.shape[2]), -math.log(cost.shape[2]), device=cost.device, dtype=cost.dtype)
        u = torch.zeros_like(log_row)
        v = torch.zeros_like(log_col)
        for _ in range(self._transport_steps):
            u = log_row - torch.logsumexp(logK + v.unsqueeze(1), dim=2)
            v = log_col - torch.logsumexp(logK + u.unsqueeze(2), dim=1)
        return torch.exp(logK + u.unsqueeze(2) + v.unsqueeze(1))

    def _structured_transport_cost_many(self, src_nodes: torch.Tensor, tgt_nodes: torch.Tensor):
        if src_nodes is None or tgt_nodes is None or src_nodes.numel() == 0 or tgt_nodes.numel() == 0:
            return None
        if tgt_nodes.ndim == 2:
            tgt_nodes = tgt_nodes.unsqueeze(0)
        src = F.normalize(src_nodes, dim=-1).float()
        tgt = F.normalize(tgt_nodes, dim=-1).float()
        cost = 1.0 - torch.einsum("mc,bnc->bmn", src, tgt).clamp(-1.0, 1.0)
        P = self._sinkhorn_transport_batched(cost)
        return (P * cost).sum(dim=(1, 2))

    def _struct_scores_many(self, q_nodes_a, q_nodes_r, g_nodes_a, g_nodes_r):
        cost_a = self._structured_transport_cost_many(q_nodes_a, g_nodes_a)
        cost_r = self._structured_transport_cost_many(q_nodes_r, g_nodes_r)
        if cost_a is None and cost_r is None:
            return None
        ref = g_nodes_a if g_nodes_a is not None else g_nodes_r
        bsz = ref.shape[0] if ref.ndim == 3 else 1
        total_cost = torch.zeros((bsz,), device=ref.device, dtype=torch.float32)
        if cost_a is not None:
            total_cost = total_cost + cost_a
        if cost_r is not None:
            total_cost = total_cost + self._relation_weight * cost_r
        return -total_cost

    def _structured_transport_cost_many_prepared(self, src_struct, tgt_struct):
        if src_struct is None or tgt_struct is None:
            return None
        src = src_struct["norm"]
        tgt = tgt_struct["norm"]
        if src is None or tgt is None or src.numel() == 0 or tgt.numel() == 0:
            return None
        if tgt.ndim == 2:
            tgt = tgt.unsqueeze(0)
        cost = 1.0 - torch.einsum("mc,bnc->bmn", src, tgt).clamp(-1.0, 1.0)
        P = self._sinkhorn_transport_batched(cost)
        return (P * cost).sum(dim=(1, 2))

    def _struct_scores_many_prepared(self, query_struct, gallery_entry):
        if query_struct is None:
            return None
        cost_a = self._structured_transport_cost_many_prepared(
            query_struct.get("a"), gallery_entry.get("struct_a")
        )
        cost_r = self._structured_transport_cost_many_prepared(
            query_struct.get("r"), gallery_entry.get("struct_r")
        )
        if cost_a is None and cost_r is None:
            return None
        ref = gallery_entry.get("nodes_a", None)
        if ref is None:
            ref = gallery_entry.get("nodes_r", None)
        bsz = ref.shape[0] if ref is not None and ref.ndim == 3 else 1
        device = ref.device if ref is not None else cost_a.device if cost_a is not None else cost_r.device
        total_cost = torch.zeros((bsz,), device=device, dtype=torch.float32)
        if cost_a is not None:
            total_cost = total_cost + cost_a
        if cost_r is not None:
            total_cost = total_cost + self._relation_weight * cost_r
        return -total_cost

    def _structured_transport_cost_batch_prepared(self, src_struct, tgt_struct):
        if src_struct is None or tgt_struct is None:
            return None
        src = src_struct["norm"]
        tgt = tgt_struct["norm"]
        if src is None or tgt is None or src.numel() == 0 or tgt.numel() == 0:
            return None
        if src.ndim == 2:
            src = src.unsqueeze(0)
        if tgt.ndim == 2:
            tgt = tgt.unsqueeze(0)
        q_count, g_count = src.shape[0], tgt.shape[0]
        cost = 1.0 - torch.einsum("qmc,gnc->qgmn", src, tgt).clamp(-1.0, 1.0)
        flat_cost = cost.reshape(q_count * g_count, cost.shape[-2], cost.shape[-1])
        P = self._sinkhorn_transport_batched(flat_cost).view_as(cost)
        return (P * cost).sum(dim=(2, 3))

    def _struct_scores_batch_prepared(self, query_struct_batch, gallery_entry):
        if query_struct_batch is None:
            return None
        cost_a = self._structured_transport_cost_batch_prepared(
            query_struct_batch.get("a"), gallery_entry.get("struct_a")
        )
        cost_r = self._structured_transport_cost_batch_prepared(
            query_struct_batch.get("r"), gallery_entry.get("struct_r")
        )
        if cost_a is None and cost_r is None:
            return None
        ref = cost_a if cost_a is not None else cost_r
        total_cost = torch.zeros_like(ref, dtype=torch.float32)
        if cost_a is not None:
            total_cost = total_cost + cost_a
        if cost_r is not None:
            total_cost = total_cost + self._relation_weight * cost_r
        return -total_cost

    def _struct_score(self, q_nodes_a, q_nodes_r, g_nodes_a, g_nodes_r):
        scores = self._struct_scores_many(q_nodes_a, q_nodes_r, g_nodes_a, g_nodes_r)
        if scores is None:
            return None
        return scores.view(-1)[0]

    @staticmethod
    def _residual_evidence_from_nodes(nodes_a, nodes_r):
        if nodes_a is None or nodes_r is None:
            return None
        if nodes_a.numel() == 0 or nodes_r.numel() == 0:
            return None
        if nodes_a.ndim == 2:
            evidence = 0.5 * (nodes_a.mean(dim=0) + nodes_r.mean(dim=0))
        elif nodes_a.ndim == 3:
            evidence = 0.5 * (nodes_a.mean(dim=1) + nodes_r.mean(dim=1))
        else:
            return None
        return F.normalize(evidence.float(), dim=-1)

    def _resolve_residual_evidence(
        self,
        q_nodes_a,
        q_nodes_r,
        g_nodes_a,
        g_nodes_r,
        q_residual_evidence=None,
        g_residual_evidence=None,
    ):
        if q_residual_evidence is not None and g_residual_evidence is not None:
            q_e = q_residual_evidence
            if q_e.ndim == 2 and q_e.shape[0] == 1:
                q_e = q_e[0]
            g_e = g_residual_evidence
            if g_e.ndim == 1:
                g_e = g_e.view(1, -1)
            if q_e.numel() > 0 and g_e.numel() > 0 and q_e.shape[-1] == g_e.shape[-1]:
                return F.normalize(q_e.float().view(-1), dim=0), F.normalize(g_e.float(), dim=-1)

        q_e = self._residual_evidence_from_nodes(q_nodes_a, q_nodes_r)
        g_e = self._residual_evidence_from_nodes(g_nodes_a, g_nodes_r)
        if q_e is None or g_e is None:
            return None, None
        if q_e.ndim != 1:
            q_e = q_e.view(-1)
        if g_e.ndim == 1:
            g_e = g_e.view(1, -1)
        if q_e.shape[-1] != g_e.shape[-1]:
            return None, None
        return q_e, g_e

    def _residual_evidence_score_from_evidence(self, q_evidence, g_evidence, base_scores=None):
        if q_evidence is None or g_evidence is None or g_evidence.numel() == 0:
            return None
        q_e = F.normalize(q_evidence.float().view(-1), dim=0)
        g_e = g_evidence.float()
        if g_e.ndim == 1:
            g_e = g_e.view(1, -1)
        if q_e.shape[-1] != g_e.shape[-1]:
            return None
        g_e = F.normalize(g_e, dim=-1)
        if base_scores is not None and base_scores.numel() == g_e.shape[0]:
            topk = min(self._topk_confusers, g_e.shape[0])
            cand_idx = torch.topk(base_scores.to(g_e.device), k=topk, largest=True).indices
            common_source = g_e[cand_idx]
        else:
            common_source = g_e
        common = F.normalize(common_source.mean(dim=0, keepdim=True), dim=-1)
        q_res = F.normalize(q_e.view(1, -1) - (q_e.view(1, -1) * common).sum(dim=-1, keepdim=True) * common, dim=-1)
        shared = (g_e * common).sum(dim=-1, keepdim=True) * common
        g_res = F.normalize(g_e - shared, dim=-1)
        return torch.matmul(g_res, q_res.view(-1))

    def _residual_evidence_score(
        self,
        q_nodes_a,
        q_nodes_r,
        g_nodes_a,
        g_nodes_r,
        base_scores=None,
        q_residual_evidence=None,
        g_residual_evidence=None,
    ):
        q_e, g_e = self._resolve_residual_evidence(
            q_nodes_a,
            q_nodes_r,
            g_nodes_a,
            g_nodes_r,
            q_residual_evidence=q_residual_evidence,
            g_residual_evidence=g_residual_evidence,
        )
        return self._residual_evidence_score_from_evidence(q_e, g_e, base_scores=base_scores)

    def _compute_match_scores(
        self,
        feat_q,
        feat_g,
        q_nodes_a=None,
        q_nodes_r=None,
        g_nodes_a=None,
        g_nodes_r=None,
        q_residual_evidence=None,
        g_residual_evidence=None,
    ):
        if feat_g.numel() == 0:
            return feat_g.new_zeros((0,))
        qv = self._normalize_query_feat(feat_q)
        sim_rec = torch.mm(feat_g, qv[:, None]).squeeze(1)
        if self.strict_base:
            return sim_rec
        scores = sim_rec

        if (
            q_nodes_a is not None
            and q_nodes_r is not None
            and g_nodes_a is not None
            and g_nodes_r is not None
        ):
            struct_scores = self._struct_scores_many(q_nodes_a, q_nodes_r, g_nodes_a, g_nodes_r)
            if struct_scores is not None:
                scores = scores + self.lambda_g * struct_scores.to(
                    device=sim_rec.device, dtype=sim_rec.dtype
                )
        residual_scores = self._residual_evidence_score(
            q_nodes_a,
            q_nodes_r,
            g_nodes_a,
            g_nodes_r,
            base_scores=sim_rec,
            q_residual_evidence=q_residual_evidence,
            g_residual_evidence=g_residual_evidence,
        )
        if residual_scores is not None:
            scores = scores + self.lambda_r * residual_scores.to(
                device=sim_rec.device, dtype=sim_rec.dtype
            )
        return scores

    def _compute_match_scores_from_entry(
        self,
        feat_q,
        gallery_entry,
        q_nodes_a=None,
        q_nodes_r=None,
        q_struct=None,
        q_residual_evidence=None,
        q_instance_bound=None,
        paper_query=None,
    ):
        feat_g = gallery_entry["feat"]
        if feat_g.numel() == 0:
            return feat_g.new_zeros((0,))
        qv = self._normalize_query_feat(feat_q)
        sim_rec = torch.mm(feat_g, qv[:, None]).squeeze(1)
        if self.strict_base:
            return sim_rec
        paper = None
        if self.paper_rank_mix:
            if paper_query is None or self.paper_graph is None:
                raise ValueError("Paper ranking requires the current model and its text graph.")
            paper = paper_image_scores(
                self.paper_graph, paper_query, gallery_entry["paper_visual"], sim_rec,
                self.paper_lambda_g, self.paper_lambda_r, include_base=not self.paper_additive,
            )
            if self.paper_rank_mix == 1.0 and not self.paper_additive:
                return paper
        scores = sim_rec
        if (
            q_nodes_a is not None
            and q_nodes_r is not None
            and gallery_entry.get("nodes_a") is not None
            and gallery_entry.get("nodes_r") is not None
        ):
            if q_struct is None:
                q_struct = self._prepare_query_struct(q_nodes_a, q_nodes_r)
            struct_scores = self._struct_scores_many_prepared(q_struct, gallery_entry)
            if struct_scores is not None:
                scores = scores + self.lambda_g * struct_scores.to(
                    device=sim_rec.device, dtype=sim_rec.dtype
                )
        residual_scores = self._residual_evidence_score(
            q_nodes_a,
            q_nodes_r,
            gallery_entry.get("nodes_a"),
            gallery_entry.get("nodes_r"),
            base_scores=sim_rec,
            q_residual_evidence=q_residual_evidence,
            g_residual_evidence=gallery_entry.get("residual_evidence"),
        )
        if residual_scores is not None:
            scores = scores + self.lambda_r * residual_scores.to(
                device=sim_rec.device, dtype=sim_rec.dtype
            )
        if paper is not None:
            return blend_scores(scores, paper, self.paper_rank_mix, additive=self.paper_additive)
        return scores

    def _get_gt_boxs(self, img_id):
        return self.gts[img_id][:, :4]

    def _get_gt_ids(self, img_id):
        return self.gts[img_id][:, 4].long()

    def process(self, inputs, outputs):
        raise NotImplementedError

    def evaluate(self):
        if self._distributed:
            comm.synchronize()
            aps_all = comm.gather(self.aps, dst=0)
            accs_all = comm.gather(self.accs, dst=0)

            if not comm.is_main_process():
                return {}
            aps = {}
            accs = {}
            for dst in self.det_score_thresh:
                aps[dst] = list(itertools.chain(*[ap[dst] for ap in aps_all]))
                accs[dst] = list(itertools.chain(*[acc[dst] for acc in accs_all]))

        else:
            aps = self.aps
            accs = self.accs
        search_result = OrderedDict()
        search_result["search"] = {}

        for dst in self.det_score_thresh:
            logger.info("Search eval_{:.2f} on {} queries. ".format(dst, len(aps[dst])))
            search_result["search"][f"num_queries_{dst:.2f}"] = len(aps[dst])
            search_result["search"][f"num_gallery_images_{dst:.2f}"] = len(self.infs)
            mAP = np.mean(aps[dst])
            search_result["search"].update({"mAP_{:.2f}".format(dst): mAP})
            acc = np.mean(np.array(accs[dst]), axis=0)
            for i, v in enumerate(acc.tolist()):
                k = self.topks[i]
                search_result["search"].update({"top{:2d}_{:.2f}".format(k, dst): v})


        return copy.deepcopy(search_result)

    def _get_query_gallery_gts(self, query_dict):
        raise NotImplementedError
