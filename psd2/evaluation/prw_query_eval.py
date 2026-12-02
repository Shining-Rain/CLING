from .paper_ranking import query_graph_fields, retrieval_iou_threshold
from .query_evaluator import QueryEvaluator
from copy import copy
import psd2.utils.comm as comm
import torch
import logging
import itertools
import numpy as np
from torchvision.ops.boxes import box_iou
from sklearn.metrics import average_precision_score
import copy
import re
from functools import lru_cache
from psd2.structures import Boxes, BoxMode, pairwise_iou

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _get_img_cid(img_id):
    cn = re.match(r"c(\d+)s.*", img_id)
    cn = int(cn.groups()[0])
    return cn


class PrwQueryEvaluator(QueryEvaluator):
    def __init__(
        self,
        dataset_name,
        distributed,
        output_dir,
        s_threds=[0.05, 0.2, 0.5, 0.7],
        **kwargs,
    ):
        super().__init__(
            dataset_name, distributed, output_dir, s_threds, **kwargs
        )
        self.aps_mlv = {st: [] for st in self.det_score_thresh}
        self.accs_mlv = {st: [] for st in self.det_score_thresh}
        self.gallery_imgs = []
        self.pid_to_query_gts = {}
        for gt_img_id, gt_img_label in self.gts.items():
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

    def reset(self):
        super().reset()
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

        for bi, in_dict in enumerate(inputs):
            query_dict = in_dict["query"]
            q_instances = query_dict["instances"].to(self._cpu_device)
            q_imgid = q_instances.image_id
            q_pid = q_instances.gt_pids
            q_pid_val = int(q_pid.view(-1)[0].item())
            q_box = q_instances.org_gt_boxes
            q_cid = _get_img_cid(q_imgid)
            y_trues = {dst: [] for dst in self.det_score_thresh}
            y_scores = {dst: [] for dst in self.det_score_thresh}
            count_gts = {dst: 0 for dst in self.det_score_thresh}
            count_tps = {dst: 0 for dst in self.det_score_thresh}
            y_trues_mlv = {dst: [] for dst in self.det_score_thresh}
            y_scores_mlv = {dst: [] for dst in self.det_score_thresh}
            count_gts_mlv = {dst: 0 for dst in self.det_score_thresh}
            count_tps_mlv = {dst: 0 for dst in self.det_score_thresh}
            gallery_imgs = self.gallery_imgs
            query_gts = self.pid_to_query_gts.get(q_pid_val, {})

            for dst in self.det_score_thresh:
                pred_instances = outputs[bi].to(self._cpu_device)
                paper_query = query_graph_fields(pred_instances) if self.paper_rank_mix else None
                if pred_instances.has("reid_feats"):
                    feat_q = pred_instances.reid_feats
                    q_nodes_a, q_nodes_r = self._extract_query_nodes(pred_instances)
                    q_residual_evidence = self._extract_query_residual_evidence(pred_instances)
                    q_instance_bound = self._extract_query_instance_bound(pred_instances)
                else:
                    query_img_boxes_t, query_img_feats = self._get_gallery_dets(
                        q_imgid, dst
                    )[:, :4], self._get_gallery_feats(q_imgid, dst)
                    query_img_nodes_a, query_img_nodes_r = self._get_gallery_nodes(q_imgid, dst)
                    query_img_residual_evidence = self._get_gallery_entry(q_imgid, dst).get("residual_evidence")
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
                q_struct = self._prepare_query_struct(q_nodes_a, q_nodes_r)

                name2sim = {}
                for item in gallery_imgs:
                    gallery_imname = item["image_id"]
                    if gallery_imname == q_imgid:
                        continue
                    g_cid = _get_img_cid(gallery_imname)
                    count_gts[dst] += gallery_imname in query_gts
                    if g_cid != q_cid:
                        count_gts_mlv[dst] += gallery_imname in query_gts
                    if gallery_imname not in self.infs:
                        if self.paper_rank_mix:
                            raise ValueError(f"Paper gallery is missing image {gallery_imname!r}.")
                        continue
                    if gallery_imname in name2sim:
                        continue
                    gallery_entry = self._get_gallery_entry(gallery_imname, dst)
                    det = gallery_entry["det"]
                    if det.shape[0] == 0:
                        continue
                    sim = self._compute_match_scores_from_entry(
                        feat_q, gallery_entry, q_nodes_a, q_nodes_r, q_struct, q_residual_evidence, q_instance_bound, paper_query
                    )
                    name2sim[gallery_imname] = sim

                    label = torch.zeros(sim.shape[0], dtype=torch.int)
                    if gallery_imname in query_gts:
                        gt = query_gts[gallery_imname].view(-1, 4)
                        wh = gt[:, 2:4] - gt[:, 0:2]
                        iou_thresh = retrieval_iou_threshold(wh, self.paper_strict_iou)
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
                self.aps[dst].append(ap)
                inds = np.argsort(y_score)[::-1]
                y_score = y_score[inds]
                y_true = y_true[inds]
                self.accs[dst].append([min(1, sum(y_true[:k])) for k in self.topks])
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
                self.aps_mlv[dst].append(ap_mlv)
                inds_mlv = np.argsort(y_score_mlv)[::-1]
                y_score_mlv = y_score_mlv[inds_mlv]
                y_true_mlv = y_true_mlv[inds_mlv]
                self.accs_mlv[dst].append(
                    [min(1, sum(y_true_mlv[:k])) for k in self.topks]
                )

    def evaluate(self):
        return append_multiview_metrics(self, super().evaluate())


def append_multiview_metrics(evaluator, mix_eval_results):
    if evaluator._distributed:
        comm.synchronize()
        aps_all = comm.gather(evaluator.aps_mlv, dst=0)
        accs_all = comm.gather(evaluator.accs_mlv, dst=0)
        if not comm.is_main_process():
            return {}
        aps = {}
        accs = {}
        for dst in evaluator.det_score_thresh:
            aps[dst] = list(itertools.chain(*[ap[dst] for ap in aps_all]))
            accs[dst] = list(itertools.chain(*[acc[dst] for acc in accs_all]))
    else:
        aps = evaluator.aps_mlv
        accs = evaluator.accs_mlv

    for dst in evaluator.det_score_thresh:
        logger.info(
            "Multi-view Search eval_{:.2f} on {} queries. ".format(
                dst, len(aps[dst])
            )
        )
        mAP = np.mean(aps[dst])
        mix_eval_results["search"].update({"mAP_{:.2f}_mlv".format(dst): mAP})
        acc = np.mean(accs[dst], axis=0)
        for i, v in enumerate(acc.tolist()):
            k = evaluator.topks[i]
            mix_eval_results["search"].update(
                {"top{:2d}_{:.2f}_mlv".format(k, dst): v}
            )
    return copy.deepcopy(mix_eval_results)
