from .gallery_index import GalleryIndex, collate_records, evaluation_device
from .paper_ranking import PaperGalleryIndex, query_graph_fields, retrieval_iou_threshold
from .query_evaluator import QueryEvaluator
from .prw_query_eval import append_multiview_metrics
from psd2.structures import Boxes, BoxMode, pairwise_iou
import torch
import os
import logging
import numpy as np
from torchvision.ops.boxes import box_iou
from sklearn.metrics import average_precision_score
import re
import time
from functools import lru_cache
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _get_img_cid(img_id):
    cn = re.match(r"c(\d+)s.*", img_id)
    cn = int(cn.groups()[0])
    return cn


def _ap_and_acc(y_true, y_score, count_tps, count_gts, topks):
    if count_gts <= 0:
        recall_rate = 0.0
    else:
        recall_rate = count_tps * 1.0 / count_gts
    ap = (
        0
        if count_tps == 0
        else average_precision_score(y_true, y_score) * recall_rate
    )
    inds = np.argsort(y_score)[::-1]
    y_true = y_true[inds]
    acc = [min(1, int(y_true[:k].sum())) for k in topks]
    return ap, acc


class _FastPrwGalleryIndex(GalleryIndex):
    def __init__(self, eval_ref, gallery_imgs, score_thred):
        super().__init__(eval_ref, (item["image_id"] for item in gallery_imgs), score_thred)
        self.image_to_pos = {name: pos for pos, name in enumerate(self.image_ids)}
        self.image_to_cid = {name: _get_img_cid(name) for name in self.image_ids}
        counts = [self.image_to_slice[name][1] - self.image_to_slice[name][0] for name in self.image_ids]
        image_positions = torch.arange(len(self.image_ids), dtype=torch.long)
        cameras = torch.tensor([self.image_to_cid[name] for name in self.image_ids], dtype=torch.long)
        self.det_img_pos = image_positions.repeat_interleave(torch.tensor(counts, dtype=torch.long))
        self.det_cid = cameras[self.det_img_pos]

    def to(self, device):
        super().to(device)
        self.det_img_pos = self.det_img_pos.to(device, non_blocking=True)
        self.det_cid = self.det_cid.to(device, non_blocking=True)
        return self

    def _residual_scores_for_slices(self, eval_ref, sim, q_nodes_a, q_nodes_r, q_residual_evidence):
        raw_q_evidence = eval_ref._residual_evidence_from_nodes(q_nodes_a, q_nodes_r)
        if q_residual_evidence is None and raw_q_evidence is None:
            return None
        residual_scores = torch.zeros_like(sim)
        has_scores = False
        for start, end in self.image_to_slice.values():
            if end <= start:
                continue
            g_evidence = self._residual_gallery_evidence(eval_ref, start, end)
            if g_evidence is not None:
                g_evidence = g_evidence.to(
                    device=sim.device,
                    dtype=sim.dtype,
                    non_blocking=True,
                )
            q_evidence = q_residual_evidence if self.residual_evidence is not None else raw_q_evidence
            if q_evidence is None:
                q_evidence = raw_q_evidence if raw_q_evidence is not None else q_residual_evidence
            if q_evidence is not None:
                q_evidence = q_evidence.to(
                    device=sim.device,
                    dtype=sim.dtype,
                    non_blocking=True,
                )
            scores = eval_ref._residual_evidence_score_from_evidence(
                q_evidence,
                g_evidence,
                base_scores=sim[start:end],
            )
            if scores is None:
                continue
            residual_scores[start:end] = scores.to(device=sim.device, dtype=sim.dtype)
            has_scores = True
        return residual_scores if has_scores else None


class _FastPrwSearchEvaluator:
    def __init__(self, eval_inputs, eval_ref):
        self.eval_inputs = eval_inputs
        self.eval_ref = eval_ref
        self.chunk_size = 8192
        self.query_batch_size = 16
        self.device = evaluation_device()
        self.gallery_imgs = []
        self.pid_to_query_gts = {}
        for gt_img_id, gt_img_label in self.eval_ref.gts.items():
            gt_boxes_t = gt_img_label[:, :4]
            gt_ids = gt_img_label[:, 4].long()
            self.gallery_imgs.append(
                {
                    "image_id": gt_img_id,
                    "boxes_t": gt_boxes_t,
                    "ids": gt_ids,
                }
            )
            for pid in gt_ids.unique().tolist():
                pid = int(pid)
                if pid < 0:
                    continue
                self.pid_to_query_gts.setdefault(pid, {})[gt_img_id] = gt_boxes_t[
                    gt_ids == pid
                ].view(-1, 4)

    def _get_query_components(self, q_gt_instances, q_pred_instances, dst):
        q_imgid = q_gt_instances.image_id
        q_box = q_gt_instances.org_gt_boxes
        if q_pred_instances.has("reid_feats"):
            feat_q = q_pred_instances.reid_feats
            q_nodes_a, q_nodes_r = self.eval_ref._extract_query_nodes(q_pred_instances)
            q_residual_evidence = self.eval_ref._extract_query_residual_evidence(q_pred_instances)
            return feat_q, q_nodes_a, q_nodes_r, q_residual_evidence

        query_img_boxes_t = self.eval_ref._get_gallery_dets(q_imgid, dst)[:, :4]
        query_img_feats = self.eval_ref._get_gallery_feats(q_imgid, dst)
        query_img_nodes_a, query_img_nodes_r = self.eval_ref._get_gallery_nodes(
            q_imgid, dst
        )
        query_img_residual_evidence = self.eval_ref._get_gallery_entry(q_imgid, dst).get("residual_evidence")
        if query_img_boxes_t.shape[0] == 0:
            logger.warning("Undetected query person in {} !".format(q_imgid))
            return None, None, None, None

        ious = pairwise_iou(q_box, Boxes(query_img_boxes_t, BoxMode.XYXY_ABS))
        max_iou, nmax = torch.max(ious, dim=1)
        if max_iou < 0.4:
            logger.warning(
                "Low-quality {} query person detected in {} !".format(
                    max_iou.item(), q_imgid
                )
            )
        nmax = nmax.item()
        q_nodes_a = query_img_nodes_a[nmax] if query_img_nodes_a is not None else None
        q_nodes_r = query_img_nodes_r[nmax] if query_img_nodes_r is not None else None
        q_residual_evidence = query_img_residual_evidence[nmax] if query_img_residual_evidence is not None else None
        return query_img_feats[nmax], q_nodes_a, q_nodes_r, q_residual_evidence

    def _collect_batched_query_records(self, total_queries):
        if self.query_batch_size <= 1:
            return None

        records = []
        for inputs in self.eval_inputs:
            for q_gt_instances, q_pred_instances in inputs:
                if not q_pred_instances.has("reid_feats"):
                    return None

                q_imgid = q_gt_instances.image_id
                q_pid = q_gt_instances.gt_pids
                q_pid_val = int(q_pid.view(-1)[0].item())
                q_nodes_a, q_nodes_r = self.eval_ref._extract_query_nodes(
                    q_pred_instances
                )
                q_struct = self.eval_ref._prepare_query_struct(q_nodes_a, q_nodes_r)
                q_residual_evidence = self.eval_ref._extract_query_residual_evidence(q_pred_instances)
                if q_nodes_a is None or q_nodes_r is None or q_struct is None:
                    return None
                if q_residual_evidence is None:
                    if q_nodes_a is None or q_nodes_r is None:
                        return None
                    q_residual_evidence = self.eval_ref._residual_evidence_from_nodes(q_nodes_a, q_nodes_r)
                    if q_residual_evidence is None:
                        return None
                records.append(
                    {
                        "q_pred_instances": q_pred_instances,
                        "q_imgid": q_imgid,
                        "q_pid_val": q_pid_val,
                        "q_cid": _get_img_cid(q_imgid),
                        "query_gts": self.pid_to_query_gts.get(q_pid_val, {}),
                        "feat_q": q_pred_instances.reid_feats,
                        "q_nodes_a": q_nodes_a,
                        "q_nodes_r": q_nodes_r,
                        "q_struct": q_struct,
                        "q_residual_evidence": q_residual_evidence,
                    }
                )
        if len(records) != total_queries:
            return None
        return records

    def _count_query_gts(self, query_gts, q_imgid, q_cid, gallery_index):
        count_gts = 0
        count_gts_mlv = 0
        for gallery_imname in query_gts.keys():
            if gallery_imname == q_imgid:
                continue
            count_gts += 1
            g_cid = gallery_index.image_to_cid.get(gallery_imname, _get_img_cid(gallery_imname))
            if g_cid != q_cid:
                count_gts_mlv += 1
        return count_gts, count_gts_mlv

    def _label_matches(self, gallery_index, scores, query_gts, q_imgid, q_cid):
        device = scores.device
        labels = torch.zeros((gallery_index.num_dets,), dtype=torch.uint8, device=device)
        count_tps = 0
        count_tps_mlv = 0

        for gallery_imname, gt in query_gts.items():
            if gallery_imname == q_imgid:
                continue
            start, end = gallery_index.image_to_slice.get(gallery_imname, (0, 0))
            if end <= start:
                continue
            gt = gt.view(-1, 4).to(device, non_blocking=True)
            wh = gt[:, 2:4] - gt[:, 0:2]
            iou_thresh = retrieval_iou_threshold(wh, self.eval_ref.paper_strict_iou)
            det = gallery_index.det[start:end, :4]
            ious = box_iou(det, gt)
            if ious.numel() == 0:
                continue
            matched = (ious >= iou_thresh.view(1, -1)).any(dim=1).nonzero().flatten()
            if matched.numel() == 0:
                continue

            local_scores = scores[start:end][matched]
            best_local = matched[torch.argmax(local_scores)].item()
            labels[start + best_local] = 1
            count_tps += 1
            g_cid = gallery_index.image_to_cid.get(gallery_imname, _get_img_cid(gallery_imname))
            if q_cid != g_cid:
                count_tps_mlv += 1
        return labels, count_tps, count_tps_mlv

    def _append_query_metrics(self, gallery_index, scores, record, aps, accs, aps_mlv, accs_mlv):
        if self.eval_ref.paper_rank_mix:
            if not hasattr(gallery_index, "paper"):
                gallery_index.paper = PaperGalleryIndex(self.eval_ref, gallery_index)
            pred = record["q_pred_instances"]
            scores = gallery_index.paper.match(
                self.eval_ref, gallery_index, query_graph_fields(pred), pred.reid_feats, scores
            )
        q_imgid = record["q_imgid"]
        q_cid = record["q_cid"]
        query_gts = record["query_gts"]
        labels, count_tps, count_tps_mlv = self._label_matches(
            gallery_index, scores, query_gts, q_imgid, q_cid
        )
        count_gts, count_gts_mlv = self._count_query_gts(
            query_gts, q_imgid, q_cid, gallery_index
        )

        q_pos = gallery_index.image_to_pos.get(q_imgid, None)
        if q_pos is None:
            valid_mask = torch.ones(
                (gallery_index.num_dets,),
                dtype=torch.bool,
                device=gallery_index.det_img_pos.device,
            )
        else:
            valid_mask = gallery_index.det_img_pos != q_pos

        y_score = scores[valid_mask].detach().cpu().numpy()
        y_true = labels[valid_mask].detach().cpu().numpy()
        ap, acc = _ap_and_acc(
            y_true,
            y_score,
            count_tps,
            count_gts,
            self.eval_ref.topks,
        )
        aps[gallery_index.score_thred].append(ap)
        accs[gallery_index.score_thred].append(acc)

        mlv_mask = valid_mask & (gallery_index.det_cid != q_cid)
        y_score_mlv = scores[mlv_mask].detach().cpu().numpy()
        y_true_mlv = labels[mlv_mask].detach().cpu().numpy()
        ap_mlv, acc_mlv = _ap_and_acc(
            y_true_mlv,
            y_score_mlv,
            count_tps_mlv,
            count_gts_mlv,
            self.eval_ref.topks,
        )
        aps_mlv[gallery_index.score_thred].append(ap_mlv)
        accs_mlv[gallery_index.score_thred].append(acc_mlv)

    def _evaluate_batched_records(self, records, gallery_index, aps, accs, aps_mlv, accs_mlv):
        scored = gallery_index.query_scores(self.eval_ref, records, self.query_batch_size, self.chunk_size)
        for record, scores in tqdm(scored, total=len(records)):
            self._append_query_metrics(gallery_index, scores, record, aps, accs, aps_mlv, accs_mlv)

    def evaluate(self, aps, accs, aps_mlv, accs_mlv):
        total_queries = sum(len(batch_inputs) for batch_inputs in self.eval_inputs)
        with torch.inference_mode():
            self._evaluate_impl(total_queries, aps, accs, aps_mlv, accs_mlv)

    def _evaluate_impl(self, total_queries, aps, accs, aps_mlv, accs_mlv):
        batched_records = self._collect_batched_query_records(total_queries)
        if batched_records is not None:
            logger.info(
                "Fast PRW query batching enabled: batch_size={} lambda_g={:.3f} lambda_r={:.3f}".format(
                    self.query_batch_size,
                    self.eval_ref.lambda_g,
                    self.eval_ref.lambda_r,
                )
            )
        for dst in self.eval_ref.det_score_thresh:
            build_start = time.perf_counter()
            gallery_index = _FastPrwGalleryIndex(self.eval_ref, self.gallery_imgs, dst).to(
                self.device
            )
            if self.eval_ref.needs_legacy_scores and gallery_index.num_dets > 0 and not gallery_index.struct_supported:
                raise RuntimeError("fast PRW evaluator found missing graph-node entries")
            logger.info(
                "Fast PRW eval_{:.2f}: indexed {} detections from {} gallery images on {} in {:.2f}s".format(
                    dst,
                    gallery_index.num_dets,
                    len(gallery_index.image_ids),
                    self.device,
                    time.perf_counter() - build_start,
                )
            )

            if batched_records is not None:
                self._evaluate_batched_records(
                    batched_records, gallery_index, aps, accs, aps_mlv, accs_mlv
                )
                continue

            with tqdm(total=total_queries) as pbar:
                for inputs in self.eval_inputs:
                    for q_gt_instances, q_pred_instances in inputs:
                        q_imgid = q_gt_instances.image_id
                        q_pid = q_gt_instances.gt_pids
                        q_pid_val = int(q_pid.view(-1)[0].item())
                        q_cid = _get_img_cid(q_imgid)
                        query_gts = self.pid_to_query_gts.get(q_pid_val, {})

                        feat_q, q_nodes_a, q_nodes_r, q_residual_evidence = self._get_query_components(
                            q_gt_instances, q_pred_instances, dst
                        )
                        if feat_q is None:
                            pbar.update(1)
                            continue

                        q_struct = self.eval_ref._prepare_query_struct(
                            q_nodes_a, q_nodes_r
                        )
                        record = {
                            "q_pred_instances": q_pred_instances,
                            "q_imgid": q_imgid,
                            "q_pid_val": q_pid_val,
                            "q_cid": q_cid,
                            "query_gts": query_gts,
                        }
                        scores = gallery_index.compute_scores(
                            self.eval_ref,
                            feat_q,
                            q_nodes_a,
                            q_nodes_r,
                            q_struct,
                            q_residual_evidence,
                            self.chunk_size,
                        )
                        self._append_query_metrics(
                            gallery_index, scores, record, aps, accs, aps_mlv, accs_mlv
                        )
                        pbar.update(1)


class PrwQueryEvaluatorP(QueryEvaluator):
    def __init__(self, *args, **kws):
        super().__init__(*args, **kws)
        self.aps_mlv = {st: [] for st in self.det_score_thresh}
        self.accs_mlv = {st: [] for st in self.det_score_thresh}
        self.inf_results = []

    def reset(self):
        super().reset()
        self.inf_results.clear()
        self.aps_mlv = {st: [] for st in self.det_score_thresh}
        self.accs_mlv = {st: [] for st in self.det_score_thresh}

    def process(self, inputs, outputs):
        """
        Args:
            inputs:
                a batch of
                { "query":
                    {
                        "image": augmented image tensor
                        "instances": an Instances object with attrs
                            {
                                image_size: hw (int, int)
                                file_name: full path string
                                image_id: filename string
                                gt_boxes: Boxes (1 , 4)
                                gt_classes: tensor full with 0s
                                gt_pids: person identity tensor (1,)
                                org_img_size: hw before augmentation (int, int)
                                org_gt_boxes: Boxes before augmentation
                            }
                    }
                }
            outputs:
                a batch of instances with attrs
                {
                    reid_feats: tensor (1,pfeat_dim)
                }
                or
                a batch of empty instances
        """
        save_inputs = []
        for item_in, inst_pred in zip(inputs, outputs):
            q_gt_instances = item_in["query"]["instances"].to(self._cpu_device)
            q_pred_instances = inst_pred.to(self._cpu_device)
            save_inputs.append((q_gt_instances, q_pred_instances))
        self.inf_results.append(save_inputs)

    def evaluate(self):
        logger.info("Fast vectorized evaluating on {}:".format(self.dataset_name))
        try:
            _FastPrwSearchEvaluator(self.inf_results, self).evaluate(
                self.aps, self.accs, self.aps_mlv, self.accs_mlv
            )
        except RuntimeError as exc:
            if self.paper_rank_mix or self.strict_base:
                raise
            logger.warning(
                "Fast PRW evaluator unavailable ({}). Falling back to legacy evaluator.".format(
                    exc
                )
            )
            self._legacy_evaluate()
        return append_multiview_metrics(self, super().evaluate())

    def _legacy_evaluate(self):
        eval_dataset = EvaluatorDataset(self.inf_results, self)
        eval_worker = DataLoader(
            eval_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=int(os.getenv("EVAL_NUM_WORKERS", "12")),
            persistent_workers=int(os.getenv("EVAL_NUM_WORKERS", "12")) > 0 and os.getenv("EVAL_PERSISTENT_WORKERS", "0").lower() in {"1", "true", "yes", "on"},
            collate_fn=collate_records,
        )
        logger.info("Parallel evaluating on {}:".format(self.dataset_name))
        with tqdm(total=len(eval_worker)) as pbar:
            for b_rst in eval_worker:
                (
                    rst_aps,
                    rst_accs,
                    rst_aps_mlv,
                    rst_accs_mlv,
                ) = b_rst[0]
                for st in self.det_score_thresh:
                    self.aps[st].extend(rst_aps[st])
                    self.accs[st].extend(rst_accs[st])
                    self.aps_mlv[st].extend(rst_aps_mlv[st])
                    self.accs_mlv[st].extend(rst_accs_mlv[st])
                pbar.update(1)



class EvaluatorDataset(Dataset):
    def __init__(self, eval_inputs, eval_ref):
        self.eval_inputs = eval_inputs
        self.eval_ref = eval_ref
        self.gallery_imgs = []
        self.pid_to_query_gts = {}
        for gt_img_id, gt_img_label in self.eval_ref.gts.items():
            gt_boxes_t = gt_img_label[:, :4]
            gt_ids = gt_img_label[:, 4].long()
            self.gallery_imgs.append(
                {
                    "image_id": gt_img_id,
                    "boxes_t": gt_boxes_t,
                    "ids": gt_ids,
                }
            )
            for pid in gt_ids.unique().tolist():
                pid = int(pid)
                if pid < 0:
                    continue
                self.pid_to_query_gts.setdefault(pid, {})[gt_img_id] = gt_boxes_t[
                    gt_ids == pid
                ].view(-1, 4)

    def __len__(self):
        return len(self.eval_inputs)

    def __getitem__(self, idx):
        inputs = self.eval_inputs[idx]
        rst_aps_mlv = {st: [] for st in self.eval_ref.det_score_thresh}
        rst_accs_mlv = {st: [] for st in self.eval_ref.det_score_thresh}
        rst_aps = {st: [] for st in self.eval_ref.det_score_thresh}
        rst_accs = {st: [] for st in self.eval_ref.det_score_thresh}
        for bi, in_dict in enumerate(inputs):
            q_gt_instances, q_pred_instances = in_dict
            q_imgid = q_gt_instances.image_id
            q_pid = q_gt_instances.gt_pids
            q_pid_val = int(q_pid.view(-1)[0].item())
            q_box = q_gt_instances.org_gt_boxes
            q_cid = _get_img_cid(q_imgid)
            y_trues = {dst: [] for dst in self.eval_ref.det_score_thresh}
            y_scores = {dst: [] for dst in self.eval_ref.det_score_thresh}
            count_gts = {dst: 0 for dst in self.eval_ref.det_score_thresh}
            count_tps = {dst: 0 for dst in self.eval_ref.det_score_thresh}
            y_trues_mlv = {dst: [] for dst in self.eval_ref.det_score_thresh}
            y_scores_mlv = {dst: [] for dst in self.eval_ref.det_score_thresh}
            count_gts_mlv = {dst: 0 for dst in self.eval_ref.det_score_thresh}
            count_tps_mlv = {dst: 0 for dst in self.eval_ref.det_score_thresh}
            gallery_imgs = self.gallery_imgs
            query_gts = self.pid_to_query_gts.get(q_pid_val, {})

            for dst in self.eval_ref.det_score_thresh:
                if q_pred_instances.has("reid_feats"):
                    feat_q = q_pred_instances.reid_feats
                    q_nodes_a, q_nodes_r = self.eval_ref._extract_query_nodes(q_pred_instances)
                    q_residual_evidence = self.eval_ref._extract_query_residual_evidence(q_pred_instances)
                    q_instance_bound = self.eval_ref._extract_query_instance_bound(q_pred_instances)
                else:
                    (
                        query_img_boxes_t,
                        query_img_feats,
                    ) = self.eval_ref._get_gallery_dets(q_imgid, dst)[
                        :, :4
                    ], self.eval_ref._get_gallery_feats(
                        q_imgid, dst
                    )
                    query_img_nodes_a, query_img_nodes_r = self.eval_ref._get_gallery_nodes(q_imgid, dst)
                    query_img_residual_evidence = self.eval_ref._get_gallery_entry(q_imgid, dst).get("residual_evidence")
                    if query_img_boxes_t.shape[0] == 0:
                        logger.warning(
                            "Undetected query person in {} !".format(q_imgid)
                        )
                        continue
                    else:
                        ious = pairwise_iou(
                            q_box, Boxes(query_img_boxes_t, BoxMode.XYXY_ABS)
                        )
                        max_iou, nmax = torch.max(ious, dim=1)
                        if max_iou < 0.4:
                            logger.warning(
                                "Low-quality {} query person detected in {} !".format(
                                    max_iou.item(), q_imgid
                                )
                            )
                        feat_q = query_img_feats[nmax.item()]
                        q_nodes_a = (
                            query_img_nodes_a[nmax.item()] if query_img_nodes_a is not None else None
                        )
                        q_nodes_r = (
                            query_img_nodes_r[nmax.item()] if query_img_nodes_r is not None else None
                        )
                        q_residual_evidence = (
                            query_img_residual_evidence[nmax.item()] if query_img_residual_evidence is not None else None
                        )
                        q_instance_bound = None
                q_struct = self.eval_ref._prepare_query_struct(q_nodes_a, q_nodes_r)

                name2sim = {}
                for item in gallery_imgs:
                    gallery_imname = item["image_id"]
                    if gallery_imname == q_imgid:
                        continue
                    g_cid = _get_img_cid(gallery_imname)
                    count_gts[dst] += gallery_imname in query_gts
                    if g_cid != q_cid:
                        count_gts_mlv[dst] += gallery_imname in query_gts
                    if gallery_imname not in self.eval_ref.infs:
                        continue
                    if gallery_imname in name2sim:
                        continue
                    gallery_entry = self.eval_ref._get_gallery_entry(gallery_imname, dst)
                    det = gallery_entry["det"]
                    if det.shape[0] == 0:
                        continue
                    sim = self.eval_ref._compute_match_scores_from_entry(
                        feat_q, gallery_entry, q_nodes_a, q_nodes_r, q_struct, q_residual_evidence, q_instance_bound
                    )
                    name2sim[gallery_imname] = sim

                    label = torch.zeros(sim.shape[0], dtype=torch.int)
                    if gallery_imname in query_gts:
                        gt = query_gts[gallery_imname].view(-1, 4)
                        wh = gt[:, 2:4] - gt[:, 0:2]
                        iou_thresh = retrieval_iou_threshold(wh, self.eval_ref.paper_strict_iou)
                        inds = torch.argsort(sim, descending=True)
                        sim = sim[inds]
                        det = det[inds]
                        ious = box_iou(det[:, :4], gt)
                        if ious.numel() > 0:
                            matched = (ious >= iou_thresh.view(1, -1)).any(dim=1).nonzero().flatten()
                            if matched.numel() > 0:
                                label[matched[0]] = 1
                                count_tps[dst] += 1
                                if q_cid != g_cid:
                                    count_tps_mlv[dst] += 1
                    y_trues[dst].extend(label.tolist())
                    y_scores[dst].extend(sim.tolist())
                    if g_cid != q_cid:
                        y_trues_mlv[dst].extend(label.tolist())
                        y_scores_mlv[dst].extend(sim.tolist())


                y_score = np.asarray(y_scores[dst])
                y_true = np.asarray(y_trues[dst])
                assert count_tps[dst] <= count_gts[dst]
                recall_rate = count_tps[dst] * 1.0 / count_gts[dst]
                ap = (
                    0
                    if count_tps[dst] == 0
                    else average_precision_score(y_true, y_score) * recall_rate
                )
                rst_aps[dst].append(ap)
                inds = np.argsort(y_score)[::-1]
                y_score = y_score[inds]
                y_true = y_true[inds]
                rst_accs[dst].append(
                    [min(1, sum(y_true[:k])) for k in self.eval_ref.topks]
                )
                y_score_mlv = np.asarray(y_scores_mlv[dst])
                y_true_mlv = np.asarray(y_trues_mlv[dst])
                assert count_tps_mlv[dst] <= count_gts_mlv[dst]
                recall_rate_mlv = count_tps_mlv[dst] * 1.0 / count_gts_mlv[dst]
                ap_mlv = (
                    0
                    if count_tps_mlv[dst] == 0
                    else average_precision_score(y_true_mlv, y_score_mlv)
                    * recall_rate_mlv
                )

                rst_aps_mlv[dst].append(ap_mlv)
                inds_mlv = np.argsort(y_score_mlv)[::-1]
                y_score_mlv = y_score_mlv[inds_mlv]
                y_true_mlv = y_true_mlv[inds_mlv]
                rst_accs_mlv[dst].append(
                    [min(1, sum(y_true_mlv[:k])) for k in self.eval_ref.topks]
                )
        return (
            rst_aps,
            rst_accs,
            rst_aps_mlv,
            rst_accs_mlv,

        )
