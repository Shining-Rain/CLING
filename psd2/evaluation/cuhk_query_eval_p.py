from .gallery_index import GalleryIndex, collate_records, evaluation_device
from .paper_ranking import PaperGalleryIndex, query_graph_fields, retrieval_iou_threshold
import logging
import os
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset
from torchvision.ops.boxes import box_iou
from tqdm import tqdm

from psd2.structures import BoxMode, Boxes, pairwise_iou
from psd2.data.cuhk_protocol import CuhkGallery, iter_gallery_items

from .query_evaluator import QueryEvaluator

logger = logging.getLogger(__name__)


def _env_flag(name, default=False):
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_int(name, default=0):
    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _ap_and_acc(y_true, y_score, count_tps, count_gts, topks):
    recall_rate = (count_tps * 1.0 / count_gts) if count_gts > 0 else 0.0
    if count_tps == 0 or y_true.size == 0:
        ap = 0
    else:
        ap = average_precision_score(y_true, y_score) * recall_rate
    if y_true.size == 0:
        return ap, [0 for _ in topks]
    inds = np.argsort(y_score)[::-1]
    y_true = y_true[inds]
    acc = [min(1, int(y_true[:k].sum())) for k in topks]
    return ap, acc


class _FastCuhkGalleryIndex(GalleryIndex):
    """CUHK gallery index, also used by the historical checkpoint loader."""


class _FastCuhkSearchEvaluator:
    def __init__(self, eval_inputs, eval_ref):
        self.eval_inputs = eval_inputs
        self.eval_ref = eval_ref
        self.chunk_size = 8192
        self.query_batch_size = 16
        self.device = evaluation_device()
        self.query_records = []
        self.gallery_image_ids = []
        self._prepare_query_records()

    def _prepare_query_records(self):
        gallery_seen = set()
        for inputs in self.eval_inputs:
            for q_gt_instances, g_gt_instances_list, q_pred_instances in inputs:
                if isinstance(g_gt_instances_list, CuhkGallery):
                    if not self.gallery_image_ids:
                        self.gallery_image_ids = list(self.eval_ref.infs)
                    gallery_items = g_gt_instances_list
                else:
                    gallery_items = list(iter_gallery_items(g_gt_instances_list))
                    for gallery_imname, _ in gallery_items:
                        if gallery_imname not in gallery_seen:
                            gallery_seen.add(gallery_imname)
                            self.gallery_image_ids.append(gallery_imname)
                self.query_records.append(
                    {
                        "q_gt_instances": q_gt_instances,
                        "q_pred_instances": q_pred_instances,
                        "gallery_items": gallery_items,
                    }
                )

    def _get_query_components(self, record, dst):
        q_gt_instances = record["q_gt_instances"]
        q_pred_instances = record["q_pred_instances"]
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
        if max_iou.item() < 0.4:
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

    def _collect_batched_query_records(self):
        if self.query_batch_size <= 1:
            return None

        records = []
        for record in self.query_records:
            q_pred_instances = record["q_pred_instances"]
            if not q_pred_instances.has("reid_feats"):
                return None
            q_nodes_a, q_nodes_r = self.eval_ref._extract_query_nodes(q_pred_instances)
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
            batched_record = dict(record)
            batched_record["feat_q"] = q_pred_instances.reid_feats
            batched_record["q_nodes_a"] = q_nodes_a
            batched_record["q_nodes_r"] = q_nodes_r
            batched_record["q_struct"] = q_struct
            batched_record["q_residual_evidence"] = q_residual_evidence
            records.append(batched_record)
        return records

    def _append_query_metrics(self, gallery_index, scores, record, dst, aps, accs):
        gallery_items = record["gallery_items"]
        if self.eval_ref.paper_rank_mix:
            if not hasattr(gallery_index, "paper"):
                gallery_index.paper = PaperGalleryIndex(self.eval_ref, gallery_index)
            pred = record["q_pred_instances"]
            if self.eval_ref.paper_rank_mix == 1.0 and not self.eval_ref.paper_additive:
                names = (name.decode() for name in gallery_items.names) if isinstance(
                    gallery_items, CuhkGallery) else (name for name, _ in gallery_items)
                scores = gallery_index.paper.match_subset(
                    self.eval_ref, gallery_index, query_graph_fields(pred), pred.reid_feats, names
                )
            else:
                scores = gallery_index.paper.match(
                    self.eval_ref, gallery_index, query_graph_fields(pred), pred.reid_feats, scores
                )
        y_scores = []
        y_trues = []
        count_gts = 0
        count_tps = 0
        seen_gallery = set()

        items = gallery_items.items() if isinstance(gallery_items, CuhkGallery) else gallery_items
        for gallery_imname, gt_boxes in items:
            count_gts += int(len(gt_boxes) > 0)
            if gallery_imname in seen_gallery:
                continue
            seen_gallery.add(gallery_imname)

            start, end = gallery_index.image_to_slice.get(gallery_imname, (0, 0))
            if end <= start:
                continue

            sim = scores[start:end]
            label = torch.zeros((end - start,), dtype=torch.uint8, device=sim.device)
            if len(gt_boxes) > 0:
                hw = gt_boxes.get_sizes().squeeze(0)
                iou_thresh = retrieval_iou_threshold(hw, self.eval_ref.paper_strict_iou)[0]
                det = gallery_index.det[start:end, :4]
                ious = box_iou(det, gt_boxes.tensor.to(det.device, non_blocking=True))
                if ious.numel() > 0:
                    matched = (
                        ious.max(dim=1).values >= float(iou_thresh)
                    ).nonzero().flatten()
                    if matched.numel() > 0:
                        best_local = matched[torch.argmax(sim[matched])].item()
                        label[best_local] = 1
                        count_tps += 1

            y_trues.extend(label.tolist())
            y_scores.extend(sim.tolist())

        y_score = np.asarray(y_scores)
        y_true = np.asarray(y_trues)
        assert count_tps <= count_gts
        ap, acc = _ap_and_acc(y_true, y_score, count_tps, count_gts, self.eval_ref.topks)
        aps[dst].append(ap)
        accs[dst].append(acc)

    def _evaluate_batched_records(self, records, gallery_index, dst, aps, accs):
        scored = gallery_index.query_scores(self.eval_ref, records, self.query_batch_size, self.chunk_size)
        for record, scores in tqdm(scored, total=len(records)):
            self._append_query_metrics(gallery_index, scores, record, dst, aps, accs)

    def evaluate(self, aps, accs):
        total_queries = len(self.query_records)
        batched_records = self._collect_batched_query_records()
        if batched_records is not None:
            logger.info(
                "Fast CUHK query batching enabled: batch_size={} lambda_g={:.3f} lambda_r={:.3f}".format(
                    self.query_batch_size, self.eval_ref.lambda_g, self.eval_ref.lambda_r
                )
            )

        with torch.inference_mode():
            for dst in self.eval_ref.det_score_thresh:
                build_start = time.perf_counter()
                gallery_index = _FastCuhkGalleryIndex(
                    self.eval_ref, self.gallery_image_ids, dst
                ).to(self.device)
                if self.eval_ref.needs_legacy_scores and gallery_index.num_dets > 0 and not gallery_index.struct_supported:
                    raise RuntimeError(
                        "fast CUHK evaluator found missing graph-node entries"
                    )
                logger.info(
                    "Fast CUHK eval_{:.2f}: indexed {} detections from {} gallery images on {} in {:.2f}s".format(
                        dst,
                        gallery_index.num_dets,
                        len(gallery_index.image_ids),
                        self.device,
                        time.perf_counter() - build_start,
                    )
                )

                if (self.eval_ref.paper_rank_mix == 1.0 and not self.eval_ref.paper_additive
                        and all(r["q_pred_instances"].has("reid_feats") for r in self.query_records)):
                    for record in tqdm(self.query_records):
                        self._append_query_metrics(gallery_index, None, record, dst, aps, accs)
                    continue
                if batched_records is not None:
                    self._evaluate_batched_records(
                        batched_records, gallery_index, dst, aps, accs
                    )
                    continue

                with tqdm(total=total_queries) as pbar:
                    for record in self.query_records:
                        feat_q, q_nodes_a, q_nodes_r, q_residual_evidence = self._get_query_components(
                            record, dst
                        )
                        if feat_q is None:
                            pbar.update(1)
                            continue
                        q_struct = self.eval_ref._prepare_query_struct(
                            q_nodes_a, q_nodes_r
                        )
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
                            gallery_index, scores, record, dst, aps, accs
                        )
                        pbar.update(1)


class CuhkQueryEvaluatorP(QueryEvaluator):
    def __init__(self, *args, **kws) -> None:
        super().__init__(*args, **kws)
        self.inf_results = []

    def reset(self):
        super().reset()
        self.inf_results.clear()

    def process(self, inputs, outputs):
        """
        Args:
            inputs:
                a batch of
                {
                    "query":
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
                    "gallery": a list of Instances objects
                    [
                        Instances object with attr:
                            file_name,
                            image_id,
                            gt_boxes: (1,4) box of the true positive
                            gt_pids: (1,) query pid
                        ...
                    ]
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
            g_gt_instances = item_in["gallery"]
            if not isinstance(g_gt_instances, CuhkGallery):
                g_gt_instances = [inst.to(self._cpu_device) for inst in g_gt_instances]
            q_pred_instances = inst_pred.to(self._cpu_device)
            save_inputs.append((q_gt_instances, g_gt_instances, q_pred_instances))
        self.inf_results.append(save_inputs)

    def evaluate(self):
        logger.info("Fast vectorized evaluating on {}:".format(self.dataset_name))
        try:
            _FastCuhkSearchEvaluator(self.inf_results, self).evaluate(
                self.aps, self.accs
            )
        except RuntimeError as exc:
            if self.paper_rank_mix or self.strict_base:
                raise
            logger.warning(
                "Fast CUHK evaluator unavailable ({}). Falling back to legacy evaluator.".format(
                    exc
                )
            )
            self._legacy_evaluate()
        return super().evaluate()

    def _legacy_evaluate(self):
        eval_dataset = EvaluatorDataset(self.inf_results, self)
        num_workers = max(0, _env_int("EVAL_NUM_WORKERS", 0))
        persistent_workers = num_workers > 0 and _env_flag(
            "EVAL_PERSISTENT_WORKERS", False
        )
        eval_worker = DataLoader(
            eval_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=num_workers,
            persistent_workers=persistent_workers,
            collate_fn=collate_records,
        )
        logger.info("Parallel evaluating on {}:".format(self.dataset_name))
        with tqdm(total=len(eval_worker)) as pbar:
            for b_rst in eval_worker:
                rst_aps, rst_accs = b_rst[0]
                for st in self.det_score_thresh:
                    self.aps[st].extend(rst_aps[st])
                    self.accs[st].extend(rst_accs[st])
                pbar.update(1)


class EvaluatorDataset(Dataset):
    def __init__(self, eval_inputs, eval_wref):
        self.eval_inputs = eval_inputs
        self.eval_ref = eval_wref

    def __len__(self):
        return len(self.eval_inputs)

    def __getitem__(self, idx):
        inputs = self.eval_inputs[idx]
        rst_aps = {st: [] for st in self.eval_ref.det_score_thresh}
        rst_accs = {st: [] for st in self.eval_ref.det_score_thresh}
        for in_dict in inputs:
            q_gt_instances, g_gt_instances_list, q_pred_instances = in_dict
            q_imgid = q_gt_instances.image_id
            q_box = q_gt_instances.org_gt_boxes
            y_trues = {dst: [] for dst in self.eval_ref.det_score_thresh}
            y_scores = {dst: [] for dst in self.eval_ref.det_score_thresh}
            count_gts = {dst: 0 for dst in self.eval_ref.det_score_thresh}
            count_tps = {dst: 0 for dst in self.eval_ref.det_score_thresh}
            for dst in self.eval_ref.det_score_thresh:
                if q_pred_instances.has("reid_feats"):
                    feat_q = q_pred_instances.reid_feats
                    q_nodes_a, q_nodes_r = self.eval_ref._extract_query_nodes(
                        q_pred_instances
                    )
                    q_residual_evidence = self.eval_ref._extract_query_residual_evidence(q_pred_instances)
                    q_instance_bound = self.eval_ref._extract_query_instance_bound(q_pred_instances)
                else:
                    query_img_boxes_t = self.eval_ref._get_gallery_dets(q_imgid, dst)[
                        :, :4
                    ]
                    query_img_feats = self.eval_ref._get_gallery_feats(q_imgid, dst)
                    query_img_nodes_a, query_img_nodes_r = self.eval_ref._get_gallery_nodes(
                        q_imgid, dst
                    )
                    query_img_residual_evidence = self.eval_ref._get_gallery_entry(q_imgid, dst).get("residual_evidence")
                    if query_img_boxes_t.shape[0] == 0:
                        logger.warning(
                            "Undetected query person in {} !".format(q_imgid)
                        )
                        continue
                    ious = pairwise_iou(
                        q_box, Boxes(query_img_boxes_t, BoxMode.XYXY_ABS)
                    )
                    max_iou, nmax = torch.max(ious, dim=1)
                    if max_iou.item() < 0.4:
                        logger.warning(
                            "Low-quality {} query person detected in {} !".format(
                                max_iou.item(), q_imgid
                            )
                        )
                    feat_q = query_img_feats[nmax.item()]
                    q_nodes_a = (
                        query_img_nodes_a[nmax.item()]
                        if query_img_nodes_a is not None
                        else None
                    )
                    q_nodes_r = (
                        query_img_nodes_r[nmax.item()]
                        if query_img_nodes_r is not None
                        else None
                    )
                    q_residual_evidence = (
                        query_img_residual_evidence[nmax.item()] if query_img_residual_evidence is not None else None
                    )
                    q_instance_bound = None
                q_struct = self.eval_ref._prepare_query_struct(q_nodes_a, q_nodes_r)

                name2sim = {}
                for gallery_imname, gt_boxes in iter_gallery_items(g_gt_instances_list):
                    count_gts[dst] += len(gt_boxes) > 0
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
                    if len(gt_boxes) > 0:
                        hw = gt_boxes.get_sizes().squeeze(0)
                        iou_thresh = retrieval_iou_threshold(hw, self.eval_ref.paper_strict_iou)[0]
                        inds = torch.argsort(sim, descending=True)
                        sim = sim[inds]
                        det = det[inds]
                        ious = box_iou(det[:, :4], gt_boxes.tensor)
                        if ious.numel() > 0:
                            matched = (
                                ious.max(dim=1).values >= iou_thresh
                            ).nonzero().flatten()
                            if matched.numel() > 0:
                                label[matched[0]] = 1
                                count_tps[dst] += 1
                    y_trues[dst].extend(label.tolist())
                    y_scores[dst].extend(sim.tolist())

                y_score = np.asarray(y_scores[dst])
                y_true = np.asarray(y_trues[dst])
                assert count_tps[dst] <= count_gts[dst]
                recall_rate = (
                    count_tps[dst] * 1.0 / count_gts[dst] if count_gts[dst] > 0 else 0.0
                )
                ap = (
                    0
                    if count_tps[dst] == 0
                    else average_precision_score(y_true, y_score) * recall_rate
                )
                rst_aps[dst].append(ap)
                inds = np.argsort(y_score)[::-1]
                y_true_o = y_true[inds]
                rst_accs[dst].append(
                    [min(1, sum(y_true_o[:k])) for k in self.eval_ref.topks]
                )

        return rst_aps, rst_accs
