from .paper_ranking import query_graph_fields, retrieval_iou_threshold
import torch
import logging

import numpy as np
from torchvision.ops.boxes import box_iou
from sklearn.metrics import average_precision_score

import logging
from .query_evaluator import QueryEvaluator
from psd2.structures import Boxes, BoxMode, pairwise_iou
from psd2.data.cuhk_protocol import iter_gallery_items

logger = logging.getLogger(__name__)


class CuhkQueryEvaluator(QueryEvaluator):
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
                    "gallery":
                    {
                        "instances_list": a gallery of Instances objects
                        [
                            Instances object with attr:
                                file_name,
                                image_id,
                                gt_boxes: (1,4) box of the true positive
                                gt_pids: (1,) query pid
                            ...
                        ]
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
            g_instances_list = in_dict["gallery"]
            q_imgid = q_instances.image_id
            q_pid = q_instances.gt_pids
            q_box = q_instances.org_gt_boxes
            y_trues = {dst: [] for dst in self.det_score_thresh}
            y_scores = {dst: [] for dst in self.det_score_thresh}
            count_gts = {dst: 0 for dst in self.det_score_thresh}
            count_tps = {dst: 0 for dst in self.det_score_thresh}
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


                for gallery_imname, gt_boxes in iter_gallery_items(g_instances_list):
                    count_gts[dst] += len(gt_boxes) > 0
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
                    if len(gt_boxes) > 0:
                        hw = gt_boxes.get_sizes().squeeze(0)
                        iou_thresh = retrieval_iou_threshold(hw, self.paper_strict_iou)[0]
                        inds = torch.argsort(sim, descending=True)
                        sim = sim[inds]
                        det = det[inds]
                        ious = box_iou(det[:, :4], gt_boxes.tensor)
                        if ious.numel() > 0:
                            matched = (ious.max(dim=1).values >= iou_thresh).nonzero().flatten()
                            if matched.numel() > 0:
                                label[matched[0]] = 1
                                count_tps[dst] += 1

                    y_trues[dst].extend(label.tolist())
                    y_scores[dst].extend(sim.tolist())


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
                y_true_o = y_true[inds]
                self.accs[dst].append([min(1, sum(y_true_o[:k])) for k in self.topks])
