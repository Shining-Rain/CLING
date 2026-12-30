"""CLING training and label-free text-based person search."""

import copy
import itertools
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.utils.checkpoint as ckpt
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torch.nn import init

from psd2.config.config import configurable
from psd2.layers import FrozenBatchNorm2d, ShapeSpec, batched_nms, nonzero_tuple
from psd2.layers.mem_matching_losses import OIMLoss
from psd2.modeling.extend.clip_model import (
    build_CLIP_from_openai_pretrained,
)
from psd2.modeling.id_assign import build_id_assigner
from psd2.modeling.meta_arch.build import META_ARCH_REGISTRY
from psd2.modeling.proposal_generator import build_proposal_generator
from psd2.modeling.roi_heads.fast_rcnn import FastRCNNOutputLayers
from psd2.modeling.roi_heads.roi_heads import Res5ROIHeads, add_ground_truth_to_proposals
from psd2.structures import Boxes, ImageList, Instances, pairwise_iou
from psd2.utils import comm
from psd2.utils.events import get_event_storage

from .method import PaperGraph, mean_query_losses, ranking_losses, ranking_scores
from .spatial import RuleBasedSpatialJitter


class FullImageTextPersonSearch(nn.Module):
    @configurable
    def __init__(self, size_div, pix_mean, pix_std):
        nn.Module.__init__(self)

        self.register_buffer("pixel_mean", torch.Tensor(pix_mean).view(-1, 1, 1))
        self.register_buffer("pixel_std", torch.Tensor(pix_std).view(-1, 1, 1))
        assert (
            self.pixel_mean.shape == self.pixel_std.shape
        ), f"{self.pixel_mean} and {self.pixel_std} have different shapes!"
        self.size_div=size_div

    @property
    def device(self):
        return self.pixel_mean.device

    @classmethod
    def from_config(cls, cfg):
        return {
            "size_div": cfg.INPUT.SIZE_DIVISIBILITY,
            "pix_mean": cfg.MODEL.PIXEL_MEAN,
            "pix_std": cfg.MODEL.PIXEL_STD,
        }

    def preprocess_input(self, input_list):
        images = []
        for in_dict in input_list:
            image = in_dict["image"].to(self.device, non_blocking=True)
            image = (image - self.pixel_mean) / self.pixel_std
            images.append(image)
        images = ImageList.from_tensors(images, self.size_div)
        return images

    def forward(self, input_list):
        if not self.training:
            return self.forward_search(input_list)
        images = self.preprocess_input(input_list)
        targets = [item["instances"].to(self.device, non_blocking=True) for item in input_list]
        return self.forward_train(images, targets)


@contextmanager
def _temporary_bn_buffers(layers):
    """Recompute with batch statistics but update the real running buffers only once."""
    saved = []
    try:
        for layer in layers:
            for key in ("running_mean", "running_var", "num_batches_tracked"):
                buffer = getattr(layer, key)
                if buffer is not None:
                    saved.append((layer, key, buffer))
                    setattr(layer, key, buffer.clone())
        yield
    finally:
        for layer, key, buffer in saved:
            setattr(layer, key, buffer)


def _maybe_checkpoint(function, *args, enabled=True):
    if not enabled:
        return function(*args)
    if isinstance(function, nn.Module):
        layers = [m for m in function.modules()
                  if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.training and m.track_running_stats]
        if layers:
            return ckpt.checkpoint(function, *args, use_reentrant=False,
                                   context_fn=lambda: (nullcontext(), _temporary_bn_buffers(layers)))
    return ckpt.checkpoint(function, *args, use_reentrant=False)


def _stack_tokens_to_device(tokens, device):
    return torch.stack(tokens).to(device, non_blocking=True)


def _retrieval_neck(neck, embedding):
    """Apply the retrieval neck using running statistics for BatchNorm."""
    if isinstance(neck, nn.BatchNorm1d):
        return F.batch_norm(embedding, neck.running_mean, neck.running_var,
                            neck.weight, neck.bias, training=False, eps=neck.eps)
    return neck(embedding)


def _gallery_res5(res5, grid, fixed_buffers=None):
    """Apply the gallery RoI transform without updating detector BatchNorm twice."""
    training_norms = [layer for layer in res5.modules()
                      if isinstance(layer, nn.modules.batchnorm._BatchNorm) and layer.training]
    for layer in training_norms:
        layer.training = False
    try:
        if fixed_buffers is not None:
            # Base-detector backward can recompute BN. Checkpoint the selected RoIs
            # against exactly the running statistics used on their forward pass.
            return torch.func.functional_call(res5, fixed_buffers, (grid,))
        return res5(grid)
    finally:
        for layer in training_norms:
            layer.training = True


@torch.no_grad()
def _paper_supervised_ids(matcher, detections, targets):
    """Apply the detector's foreground matcher *after* C is fixed, with no resampling."""
    ids = targets.gt_pids.new_full((len(detections),), -2)
    if len(detections) and len(targets.gt_boxes):
        matched, labels = matcher(pairwise_iou(targets.gt_boxes, detections.pred_boxes))
        foreground = labels == 1
        ids[foreground] = targets.gt_pids[matched[foreground]]
    return ids


def _encode_text_zero_dropout_unique(clip_model, text_tensor, use_ckpt=False):
    def encode(tensor):
        return _maybe_checkpoint(
            lambda ids: clip_model.encode_text_zero_dropout(ids, ckpt=False),
            tensor,
            enabled=use_ckpt,
        )

    if text_tensor.shape[0] <= 1:
        return encode(text_tensor)
    unique_text, inverse = torch.unique(text_tensor, dim=0, return_inverse=True)
    if unique_text.shape[0] == text_tensor.shape[0]:
        return encode(text_tensor)

    unique_feats = encode(unique_text)
    return unique_feats.index_select(0, inverse)


class CLINGPipeline(FullImageTextPersonSearch):
    """Build the person-search backbone, detector, and graph modules."""

    @configurable
    def __init__(
            self,
            clip_model,
            freeze_at_stage2,
            proposal_generator,
            roi_heads,
            id_assigner,
            bn_neck,
            oim_loss,
            cws,
            paper_options,
            *args,
            **kws,
    ) -> None:
        super().__init__(*args, **kws)
        self.use_grad_checkpoint = True
        self.clip_model = clip_model
        self.proposal_generator = proposal_generator
        self.roi_heads = roi_heads
        self.id_assigner = id_assigner
        self.bn_neck = bn_neck
        self.bn_neck_text = copy.deepcopy(bn_neck)
        self.oim_loss = oim_loss
        self.cws = cws
        self.metric_write_period = 1
        self.paper_lambda_cic_loss = paper_options.LAMBDA_CIC
        self.paper_lambda_res_loss = paper_options.LAMBDA_RES
        self.paper_lambda_cal_loss = paper_options.LAMBDA_CAL
        self.legacy_loss_ramp = paper_options.LEGACY_LOSS_RAMP
        self.paper_residual_topk = paper_options.TOPK_CONFUSERS
        self.paper_residual_temperature = paper_options.RESIDUAL_TEMPERATURE
        self.paper_calibration_temperature = paper_options.CALIBRATION_TEMPERATURE
        self.paper_confuser_beta = paper_options.CONFUSER_BETA
        self.paper_lambda_g = paper_options.PAPER_LAMBDA_G
        self.paper_lambda_r = paper_options.PAPER_LAMBDA_R
        text_dim = self.clip_model.text_projection.shape[1]

        self.paper_graph = PaperGraph(
            text_dim=text_dim,
            roi_dim=1024,
            cue_structure_mix=paper_options.PAPER_CUE_STRUCTURE_MIX,
        )
        for p in self.clip_model.visual.layer4.parameters():
            p.requires_grad = False
        visual_encoder = self.clip_model.visual
        if freeze_at_stage2:
            for m in [visual_encoder.conv1, visual_encoder.conv2, visual_encoder.conv3, visual_encoder.layer1]:
                for p in m.parameters():
                    p.requires_grad = False
            visual_encoder.bn1 = convert_frozen_bn(visual_encoder.bn1)
            visual_encoder.bn2 = convert_frozen_bn(visual_encoder.bn2)
            visual_encoder.bn3 = convert_frozen_bn(visual_encoder.bn3)
            visual_encoder.layer1 = convert_frozen_bn(visual_encoder.layer1)

    @classmethod
    def from_config(cls, cfg):
        ret = super().from_config(cfg)
        clip_model, _ = build_CLIP_from_openai_pretrained(cfg.PERSON_SEARCH.DET.CLIP.NAME,
                                                          cfg.PERSON_SEARCH.DET.CLIP.IMG_SIZE,
                                                          cfg.PERSON_SEARCH.DET.CLIP.STRIDE,
                                                          text_dropout=cfg.PERSON_SEARCH.DET.CLIP.TEXT_DROPOUT,
                                                          frozen_stem=cfg.PERSON_SEARCH.DET.CLIP.FROZEN_STEM)
        out_feature_strides = {"res2": 4, "res3": 8, "res4": 16, "res5": 32}
        out_feature_channels = {"res2": 256, "res3": 512, "res4": 1024, "res5": 2048}
        res_output_shape = {
            name: ShapeSpec(
                channels=out_feature_channels[name],
                stride=out_feature_strides[name],
            )
            for name in ["res2", "res3", "res4", "res5"]
        }
        roi_feat_spatial = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION
        roi_feat_spatial = [roi_feat_spatial[0] // 2, roi_feat_spatial[1] // 2]
        with torch.no_grad():
            pos = clip_model.visual.attnpool.positional_embedding
            cls_pos = pos[0]
            spatial_size = round(pos[1:].shape[0] ** 0.5)
            img_pos = pos[1:].reshape(spatial_size, spatial_size, -1).permute(2, 0, 1)
            img_pos = F.interpolate(img_pos[None], size=roi_feat_spatial, mode='bicubic', align_corners=False)[0]
            img_pos = img_pos.permute(1, 2, 0)
            clip_model.visual.attnpool.positional_embedding = nn.Parameter(
                torch.cat([cls_pos[None], img_pos.flatten(0, 1)]))
        if cfg.PERSON_SEARCH.DET.CLIP.FROZEN_BN:
            clip_model.visual = convert_frozen_bn(clip_model.visual)
        ret["clip_model"] = clip_model
        ret["freeze_at_stage2"] = cfg.PERSON_SEARCH.DET.CLIP.FREEZE_AT_STAGE2
        ret["proposal_generator"] = build_proposal_generator(cfg, res_output_shape)
        res5 = copy.deepcopy(clip_model.visual.layer4)
        ret["roi_heads"] = ClipRes5ROIHeadsPs(cfg, res5, res_output_shape)
        ret["roi_heads"].metric_write_period = 1
        ret["id_assigner"] = build_id_assigner(cfg)
        feat_dim = cfg.PERSON_SEARCH.REID.MODEL.EMB_DIM
        with_bn_neck = cfg.PERSON_SEARCH.REID.MODEL.BN_NECK
        if with_bn_neck:
            bn_neck = nn.BatchNorm1d(feat_dim)
            init.normal_(bn_neck.weight, std=0.01)
            init.constant_(bn_neck.bias, 0)
        else:
            bn_neck = nn.Identity()
        ret["bn_neck"] = bn_neck
        ret["oim_loss"] = OIMLoss(cfg)
        ret["cws"] = cfg.PERSON_SEARCH.REID.CWS
        paper_cfg = cfg.PERSON_SEARCH.REID.CLING
        ret["paper_options"] = paper_cfg
        return ret

    def backbone(self, x):
        visual_encoder = self.clip_model.visual

        def stem(x):
            for conv, bn in [(visual_encoder.conv1, visual_encoder.bn1), (visual_encoder.conv2, visual_encoder.bn2),
                             (visual_encoder.conv3, visual_encoder.bn3)]:
                x = visual_encoder.relu(bn(conv(x)))
            x = visual_encoder.avgpool(x)
            return x

        x = stem(x)
        use_ckpt = self.training and self.use_grad_checkpoint
        x = _maybe_checkpoint(visual_encoder.layer1, x, enabled=(use_ckpt and not visual_encoder.stem_frozen))
        x = _maybe_checkpoint(visual_encoder.layer2, x, enabled=use_ckpt)
        x = _maybe_checkpoint(visual_encoder.layer3, x, enabled=use_ckpt)
        return {"res4": x}

    def encode_query_embeddings(self, text):
        """Encode text in the shared retrieval space."""
        text_feats = self.clip_model.encode_text(text)
        text_feats = text_feats[torch.arange(text_feats.shape[0]), text.argmax(dim=-1)]
        text_feats = self.bn_neck_text(text_feats)
        return text_feats

    def _paper_gallery_detections(self, features, proposals, *, need_roi_grad):
        """Detect C without GT, returning kept proposal features for global similarity.

        RoI regression changes the box coordinates. Global retrieval uses the original
        proposal features, and the graph pools separately at the final detected boxes.
        """
        head = self.roi_heads
        predictor = head.box_predictor
        feature = features["res4"]
        detections, retained_features = [], []
        fixed_buffers = ({name: value.detach().clone() for name, value in head.res5.named_buffers()}
                         if need_roi_grad else None)

        def selected_res5(grid):
            return _gallery_res5(head.res5, grid, fixed_buffers)

        for index, proposal in enumerate(proposals):
            fmap = feature[index:index + 1]
            boxes = proposal.proposal_boxes
            with torch.no_grad():
                all_logits, all_deltas, saved_features = [], [], []
                # Chunk the gallery's full set of proposals before the expensive res5.
                # Detections are filtered together so chunking never changes NMS.
                for start in range(0, max(1, len(boxes)), 32):
                    grid = head.pooler([fmap], [boxes[start:start + 32]])
                    roi = _gallery_res5(head.res5, grid)
                    logits, deltas = predictor(head.box_embedding(roi))
                    all_logits.append(logits)
                    all_deltas.append(deltas)
                    if not need_roi_grad:
                        saved_features.append(roi)
                predictions = (torch.cat(all_logits), torch.cat(all_deltas))
                raw, source_rows = predictor.decode_candidates(predictions, [proposal], return_indices=True)
                raw = raw[0]
                valid = ((raw.pred_scores >= predictor.test_score_thresh)
                         & raw.pred_boxes.nonempty()).nonzero().flatten()
                kept = batched_nms(raw.pred_boxes.tensor[valid], raw.pred_scores[valid],
                                   raw.pred_classes[valid], predictor.test_nms_thresh)
                if predictor.test_topk_per_image >= 0:
                    kept = kept[:predictor.test_topk_per_image]
                rows = valid[kept]
                detections.append(raw[rows])
                proposal_rows = source_rows[0][rows]
            if need_roi_grad and len(proposal_rows):
                grid = head.pooler([fmap], [boxes[proposal_rows]])
                retained_features.append(_maybe_checkpoint(selected_res5, grid))
            elif need_roi_grad:
                retained_features.append(roi[:0])
            else:
                retained_features.append(torch.cat(saved_features)[proposal_rows])
        return detections, retained_features

    def encode_gallery_embeddings(self, roi_feats):
        """Encode gallery RoIs for retrieval."""
        return self.clip_model.visual.attnpool(roi_feats)

    def _query_features(self, tokens):
        # The checkpoint must also disable dropout during recomputation.
        encoded = _encode_text_zero_dropout_unique(
            self.clip_model, tokens, use_ckpt=self.training and self.use_grad_checkpoint
        )
        graph = self.paper_graph.encode_text(encoded, tokens)
        eot = encoded[torch.arange(len(tokens), device=tokens.device), tokens.argmax(dim=-1)]
        query = {
            "graph": graph,
            "cue": self.paper_graph.query_cues(graph),
            "embedding": F.normalize(_retrieval_neck(self.bn_neck_text, eot), dim=-1),
        }
        return query, encoded

    def _candidate_features(self, fmap, det, roi):
        grid = self.roi_heads.pooler([fmap], [det.pred_boxes])
        graph = self.paper_graph.encode_visual(grid)
        global_roi = _retrieval_neck(self.bn_neck, self.encode_gallery_embeddings(roi))
        gallery = {
            "graph": graph,
            "cue": self.paper_graph.visual_cues(graph),
            "embedding": F.normalize(global_roi, dim=-1),
            "boxes": det.pred_boxes.tensor,
            "detection_scores": det.pred_scores.detach(),
        }
        return gallery, grid

    def _baseline_scores(self, query, gallery):
        sim = query["embedding"] @ gallery["embedding"].t()
        if self.cws:
            sim = sim * gallery["detection_scores"].view(1, -1)
        return sim

    @torch.no_grad()
    def encode_queries(self, tokens):
        """Encode one or more tokenized descriptions, independent of the gallery."""
        if self.training:
            raise RuntimeError("Call model.eval() before search.")
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        if tokens.ndim != 2 or not tokens.size(0) or tokens.size(1) != self.clip_model.context_length:
            raise ValueError("Expected CLIP token IDs shaped [77] or [Q, 77] with Q > 0.")
        return self._query_features(tokens.to(self.device))[0]

    @torch.no_grad()
    def encode_gallery(self, input_list):
        """Build a separate candidate set for each input image without annotations."""
        if self.training:
            raise RuntimeError("Call model.eval() before search.")
        gallery = []
        # Keep padding and detector batch size independent of the other gallery images.
        for item in input_list:
            images = self.preprocess_input([item])
            features = self.backbone(images.tensor)
            _, _, proposals = self.proposal_generator(images, features)
            (det,), (roi,) = self._paper_gallery_detections(features, proposals, need_roi_grad=False)
            if len(det):
                scene, _ = self._candidate_features(features["res4"], det, roi)
            else:
                scene = {"boxes": det.pred_boxes.tensor, "detection_scores": det.pred_scores}
            gallery.append(scene)
        return gallery

    @torch.no_grad()
    def rank_gallery(self, queries, gallery):
        """Rank every detection in one scene independently for each query by Eq. (13)."""
        if self.training:
            raise RuntimeError("Call model.eval() before search.")
        if len(gallery["boxes"]):
            sim = self._baseline_scores(queries, gallery)
            graph = self.paper_graph.score_matrix(queries["graph"], gallery["graph"])[0]
            _, residual, fused = ranking_scores(
                sim, graph, queries["cue"], gallery["cue"], self.paper_lambda_g, self.paper_lambda_r
            )
        else:
            sim = graph = residual = fused = gallery["boxes"].new_empty((len(queries["cue"]), 0))
        order = fused.argsort(dim=1, descending=True, stable=True)
        return {
            "boxes": gallery["boxes"][order],
            "detection_scores": gallery["detection_scores"][order],
            "baseline_scores": sim.gather(1, order),
            "graph_scores": graph.gather(1, order),
            "residual_scores": residual.gather(1, order),
            "scores": fused.gather(1, order),
        }

    @torch.no_grad()
    def forward_search(self, input_list):
        """Rank images with tokens. Image-only inputs yield reusable gallery features."""
        gallery = self.encode_gallery(input_list)
        return [
            self.rank_gallery(self.encode_queries(item["tokens"]), scene) if "tokens" in item else scene
            for item, scene in zip(input_list, gallery)
        ]


@META_ARCH_REGISTRY.register()
class CLING(CLINGPipeline):
    """Continuous instance-level contrastive learning model."""

    @configurable
    def __init__(self, *args, **kws) -> None:
        super().__init__(*args, **kws)
        self.minimum_mask_regions = 1
        self.maximum_mask_regions = 4
        self.minimum_exchange_regions = 4
        self.maximum_exchange_regions = 8
        embed_dim = self.clip_model.text_projection.shape[1]
        self.candidate_context_transformer = CandidateContextTransformer(
            width=embed_dim,
            layers=4,
            heads=embed_dim // 64,
        )
        scale = self.candidate_context_transformer.width ** -0.5
        self.context_output_norm = nn.LayerNorm(embed_dim)
        proj_std = scale * ((2 * self.candidate_context_transformer.layers) ** -0.5)
        attn_std = scale
        fc_std = (2 * self.candidate_context_transformer.width) ** -0.5
        for block in self.candidate_context_transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)
        embed_dim = self.clip_model.text_projection.shape[1] * 2
        self.reconstruction_norm = nn.LayerNorm(embed_dim // 2)
        self.reconstruction_head = nn.Linear(embed_dim // 2, embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        init.trunc_normal_(self.mask_token, std=0.02)
        self.masked_token_ratio = 0.5
        self.reconstruction_loss_weight = 1.0
        self.consistency_smoothing_ratio = 0.1

    @classmethod
    def from_config(cls, cfg):
        ret = super().from_config(cfg)
        out_feature_strides = {"res2": 4, "res3": 8, "res4": 16, "res5": 16}
        out_feature_channels = {"res2": 256, "res3": 512, "res4": 1024, "res5": 2048}
        res_output_shape = {
            name: ShapeSpec(
                channels=out_feature_channels[name],
                stride=out_feature_strides[name],
            )
            for name in ["res2", "res3", "res4", "res5"]
        }
        prev_head = ret["roi_heads"]
        res5 = copy.deepcopy(prev_head.res5)
        head = ClipRes5ROIHeadsPsSpatial(cfg, res5, res_output_shape)
        head.use_grad_checkpoint = True
        head.metric_write_period = 1
        ret["roi_heads"] = head
        return ret

    def cross_modal_alignment(self, query, key, value, with_ckpt=False):
        """Apply the four-layer cross-modal transformer."""
        query = query.permute(1, 0, 2)
        key = key.permute(1, 0, 2)
        value = value.permute(1, 0, 2)
        x = self.candidate_context_transformer(
            query,
            key,
            value,
            with_ckpt=(with_ckpt and self.use_grad_checkpoint),
        )
        x = x.permute(1, 0, 2)
        x = self.context_output_norm(x)
        return x

    def _exchange_candidate_context(self, roi_tokens, attn):
        """Exchange low-saliency context between attention-matched candidates."""
        if roi_tokens.shape[0] <= 1:
            return roi_tokens
        attn_cost = ((attn.unsqueeze(1) - attn.unsqueeze(0)) ** 2).sum(-1)
        diag = torch.arange(attn.shape[0], device=attn_cost.device)
        large = 1e4 if attn_cost.dtype in (torch.float16, torch.bfloat16) else 1e10
        attn_cost[diag, diag] = attn_cost.new_tensor(large)
        # Match RoIs by the distance between their visual attention maps.
        _, match_col_np = linear_sum_assignment(attn_cost.detach().cpu().numpy())
        match_col = torch.as_tensor(match_col_np, device=roi_tokens.device, dtype=torch.long)
        perm_tokens = roi_tokens[match_col]
        sort_attn_idxs = torch.argsort(attn, dim=-1)
        num_mix_tokens = torch.randint(
            self.minimum_exchange_regions,
            self.maximum_exchange_regions + 1,
            (roi_tokens.shape[0],),
            device=roi_tokens.device,
        ).clamp(1, attn.shape[1])
        keep_mask = torch.ones_like(attn)
        thresh_rank = (num_mix_tokens - 1).view(-1, 1)
        thresh_idx = sort_attn_idxs.gather(1, thresh_rank)
        t_attn_value = attn.gather(1, thresh_idx)
        keep_mask[attn <= t_attn_value] = 0.
        keep_mask = keep_mask.unsqueeze(2)
        roi_tokens = keep_mask * roi_tokens + (1 - keep_mask) * perm_tokens
        return roi_tokens

    def encode_candidate_embeddings(self, roi_feats, roi_ids_uni_ulb):
        """Return original, context-exchanged, and masked visual embeddings."""
        org_lembs = self.encode_gallery_embeddings(roi_feats)
        all_tokens = roi_feats.flatten(2, 3).permute(0, 2, 1).contiguous()
        attn_mask = torch.zeros((all_tokens.shape[0], all_tokens.shape[1] + 1, all_tokens.shape[1] + 1),
                                dtype=all_tokens.dtype, device=all_tokens.device)
        with torch.no_grad():
            x = all_tokens
            x = x.transpose(0, 1)
            x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)
            x = x + self.clip_model.visual.attnpool.positional_embedding[:, None, :].to(x.dtype)
            n_heads = self.clip_model.visual.attnpool.num_heads
            _, x_attn = F.multi_head_attention_forward(
                query=x, key=x, value=x,
                embed_dim_to_check=x.shape[-1],
                num_heads=n_heads,
                q_proj_weight=self.clip_model.visual.attnpool.q_proj.weight,
                k_proj_weight=self.clip_model.visual.attnpool.k_proj.weight,
                v_proj_weight=self.clip_model.visual.attnpool.v_proj.weight,
                in_proj_weight=None,
                in_proj_bias=torch.cat(
                    [self.clip_model.visual.attnpool.q_proj.bias, self.clip_model.visual.attnpool.k_proj.bias,
                     self.clip_model.visual.attnpool.v_proj.bias]),
                bias_k=None,
                bias_v=None,
                add_zero_attn=False,
                dropout_p=0,
                out_proj_weight=self.clip_model.visual.attnpool.c_proj.weight,
                out_proj_bias=self.clip_model.visual.attnpool.c_proj.bias,
                use_separate_proj_weight=True,
                training=self.clip_model.visual.attnpool.training,
                need_weights=True,
            )
            x_attn = x_attn[:, 0, 1:]
        all_tokens_ech = self._exchange_candidate_context(all_tokens, x_attn)

        def inner_forward(x, attn_mask):
            x = x.transpose(0, 1)
            x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)
            x = x + self.clip_model.visual.attnpool.positional_embedding[:, None, :].to(x.dtype)
            n_heads = self.clip_model.visual.attnpool.num_heads
            if attn_mask is not None:
                attn_mask_head = attn_mask.unsqueeze(1).repeat(1, n_heads, 1, 1).flatten(0, 1)
            else:
                attn_mask_head = None
            x, _ = F.multi_head_attention_forward(
                query=x, key=x, value=x,
                embed_dim_to_check=x.shape[-1],
                num_heads=n_heads,
                q_proj_weight=self.clip_model.visual.attnpool.q_proj.weight,
                k_proj_weight=self.clip_model.visual.attnpool.k_proj.weight,
                v_proj_weight=self.clip_model.visual.attnpool.v_proj.weight,
                in_proj_weight=None,
                in_proj_bias=torch.cat(
                    [self.clip_model.visual.attnpool.q_proj.bias, self.clip_model.visual.attnpool.k_proj.bias,
                     self.clip_model.visual.attnpool.v_proj.bias]),
                bias_k=None,
                bias_v=None,
                add_zero_attn=False,
                dropout_p=0,
                out_proj_weight=self.clip_model.visual.attnpool.c_proj.weight,
                out_proj_bias=self.clip_model.visual.attnpool.c_proj.bias,
                use_separate_proj_weight=True,
                training=self.clip_model.visual.attnpool.training,
                need_weights=False,
                attn_mask=attn_mask_head,
            )
            return x

        img_feats_ech = inner_forward(all_tokens_ech, None)
        embs_ech = img_feats_ech[0]
        # Mask high-attention visual positions for the third embedding.
        sort_attn_idxs = torch.argsort(x_attn, dim=-1)
        num_mask_tokens = torch.randint(
            self.minimum_mask_regions,
            self.maximum_mask_regions + 1,
            (all_tokens.shape[0],),
            device=all_tokens.device,
        ).clamp(1, x_attn.shape[1])
        thresh_rank = (x_attn.shape[1] - num_mask_tokens).view(-1, 1)
        thresh_idx = sort_attn_idxs.gather(1, thresh_rank)
        t_attn_value = x_attn.gather(1, thresh_idx)
        remove_mask = (x_attn >= t_attn_value).unsqueeze(1).expand(-1, attn_mask.shape[1], -1)
        attn_mask[:, :, 1:].masked_fill_(remove_mask, float("-inf"))
        img_feats_rm = inner_forward(all_tokens, attn_mask)
        embs_rm = img_feats_rm[0]
        return torch.cat([org_lembs, embs_ech, embs_rm], dim=0), torch.cat(
            [roi_ids_uni_ulb, roi_ids_uni_ulb, roi_ids_uni_ulb], dim=0)

    def mask_visual_tokens(self, all_tokens):
        """Mask visual tokens for the fixed base reconstruction objective."""
        B, L, C = all_tokens.shape
        if not hasattr(self, "_masking_step"):
            self._masking_step = 0
        self._masking_step += 1
        start_ratio = max(0.1, 0.5 * float(self.masked_token_ratio))
        warmup_steps = 1000.0
        p = min(1.0, float(self._masking_step) / warmup_steps)
        ratio_eff = start_ratio + (float(self.masked_token_ratio) - start_ratio) * p
        k = max(1, int(round(ratio_eff * L)))
        with torch.no_grad():
            token_magnitude = torch.norm(all_tokens, dim=2)
            expanded_mask_token = self.mask_token.expand(B, L, -1)
            mask_distance = torch.norm(all_tokens - expanded_mask_token, dim=2)

            def _norm_per_sample(x):
                xmin = x.amin(dim=1, keepdim=True)
                xmax = x.amax(dim=1, keepdim=True)
                return (x - xmin) / (xmax - xmin + 1e-6)

            magnitude_score = _norm_per_sample(token_magnitude)
            distance_score = _norm_per_sample(mask_distance)
            scores = 0.5 * (magnitude_score + distance_score)
            topk_idx = torch.topk(scores, k=k, dim=1, largest=True, sorted=False).indices
            masking_w = torch.zeros(B, L, 1, device=all_tokens.device, dtype=all_tokens.dtype)
            masking_w.scatter_(1, topk_idx.unsqueeze(-1), 1.0)
        mask_tokens = self.mask_token.expand(B, L, -1)
        masked_tokens = all_tokens * (1 - masking_w) + mask_tokens * masking_w

        def inner_forward(x):
            x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)
            x = x + self.clip_model.visual.attnpool.positional_embedding[:, None, :].to(x.dtype)
            x, _ = F.multi_head_attention_forward(
                query=x, key=x, value=x,
                embed_dim_to_check=x.shape[-1],
                num_heads=self.clip_model.visual.attnpool.num_heads,
                q_proj_weight=self.clip_model.visual.attnpool.q_proj.weight,
                k_proj_weight=self.clip_model.visual.attnpool.k_proj.weight,
                v_proj_weight=self.clip_model.visual.attnpool.v_proj.weight,
                in_proj_weight=None,
                in_proj_bias=torch.cat(
                    [self.clip_model.visual.attnpool.q_proj.bias, self.clip_model.visual.attnpool.k_proj.bias,
                     self.clip_model.visual.attnpool.v_proj.bias]),
                bias_k=None,
                bias_v=None,
                add_zero_attn=False,
                dropout_p=0,
                out_proj_weight=self.clip_model.visual.attnpool.c_proj.weight,
                out_proj_bias=self.clip_model.visual.attnpool.c_proj.bias,
                use_separate_proj_weight=True,
                training=self.clip_model.visual.attnpool.training,
                need_weights=False
            )
            return x

        img_feats = _maybe_checkpoint(inner_forward, masked_tokens.transpose(0, 1), enabled=(self.training and self.use_grad_checkpoint))
        _, feats = img_feats[0], img_feats[1:]
        return feats.transpose(0, 1), masked_tokens

    def _instance_consistency_weights(self, feats: torch.Tensor, pids: torch.Tensor, eps: float = 1e-8):
        """Give more weight to samples closer to their identity prototype."""
        if feats.numel() == 0:
            return torch.zeros(feats.size(0), device=feats.device, dtype=feats.dtype)

        feats_norm = F.normalize(feats, dim=-1)
        unique_pids = torch.unique(pids)
        centers = []
        for pid in unique_pids:
            mask = (pids == pid)
            centers.append(feats_norm[mask].mean(dim=0, keepdim=True))
        centers = torch.cat(centers, dim=0)
        pid_to_index = {int(pid.item()): idx for idx, pid in enumerate(unique_pids)}

        center_feats = torch.stack(
            [centers[pid_to_index[int(pid.item())]] for pid in pids],
            dim=0
        )

        cos_sim = (feats_norm * center_feats).sum(dim=-1)
        dist = 1.0 - cos_sim
        dist_min = dist.min()
        dist_max = dist.max()
        dist_norm = (dist - dist_min) / (dist_max - dist_min + eps)
        weights = torch.exp(-dist_norm)
        return weights

    def _stabilize_instance_weights(self, weights: torch.Tensor):
        """Smooth consistency weights toward a uniform distribution."""
        if weights.numel() == 0:
            return weights
        ratio = float(self.consistency_smoothing_ratio)
        if ratio >= 1.0:
            return weights
        if ratio <= 0.0:
            return weights.new_full(weights.shape, 1.0 / weights.numel())
        eps = 1e-8
        weights = weights.clamp(min=eps)
        weights = weights.pow(ratio)
        return weights / (weights.sum() + eps)

    def masked_image_modeling_loss(self, i_features, tokens, pids: Optional[torch.Tensor] = None):
        """Compute text-guided reconstruction loss over all visual token positions.

        When identities are available, weight each sample by its identity consistency.
        """
        masked_i_features, masked_org_features = self.mask_visual_tokens(i_features)
        text_tensor = _stack_tokens_to_device(tokens, self.device)
        text_feats = _encode_text_zero_dropout_unique(
            self.clip_model, text_tensor, use_ckpt=self.use_grad_checkpoint
        )
        rec_i_features = self.cross_modal_alignment(
            masked_i_features,
            text_feats,
            text_feats,
            with_ckpt=self.use_grad_checkpoint,
        )
        rec_i_features = self.reconstruction_head(
            self.reconstruction_norm(rec_i_features)
        )
        tgt_i_features = i_features.detach()

        if (pids is None) or (pids.numel() == 0):
            l2_dist = F.mse_loss(rec_i_features, tgt_i_features, reduction="mean")
            return {"loss_mim": l2_dist * self.reconstruction_loss_weight}

        per_sample_loss = (rec_i_features - tgt_i_features).pow(2).mean(dim=(1, 2))

        global_feats = tgt_i_features.mean(dim=1)
        weights = self._instance_consistency_weights(global_feats, pids.to(tgt_i_features.device))
        weights = weights.to(per_sample_loss.device)
        eps = 1e-8
        weights = weights / (weights.sum() + eps)
        weights = self._stabilize_instance_weights(weights)

        loss_weighted = (per_sample_loss * weights).sum()
        return {"loss_mim": loss_weighted * self.reconstruction_loss_weight}

    def weighted_similarity_distribution_loss(
            self,
            features1,
            features2,
            pid1,
            pid2,
            logit_scale,
            w1: Optional[torch.Tensor] = None,
            w2: Optional[torch.Tensor] = None,
            epsilon: float = 1e-8,
    ):
        """Weight image and text samples in the similarity distribution loss."""
        if features1.numel() == 0 or features2.numel() == 0:
            return features1.new_tensor(0.0)

        pid1 = pid1.to(device=features1.device)
        pid2 = pid2.to(device=features2.device)
        pid_match = pid1.view(-1, 1).eq(pid2.view(1, -1))
        keep_mask1 = pid_match.any(dim=1)
        keep_mask2 = pid_match.any(dim=0)
        features1 = features1[keep_mask1]
        pid1 = pid1[keep_mask1]
        features2 = features2[keep_mask2]
        pid2 = pid2[keep_mask2]
        if w1 is not None:
            w1 = w1[keep_mask1]
        if w2 is not None:
            w2 = w2[keep_mask2]

        if features1.numel() == 0 or features2.numel() == 0:
            return features1.new_tensor(0.0)

        pid1 = pid1.reshape((features1.shape[0], 1))
        pid2 = pid2.reshape((features2.shape[0], 1))
        pid_dist = pid1 - pid2.t()
        labels_1_2 = (pid_dist == 0).float()
        labels_2_1 = labels_1_2.t()

        f1_norm = F.normalize(features1, dim=1, eps=epsilon)
        f2_norm = F.normalize(features2, dim=1, eps=epsilon)
        f2f1_cosine_theta = f2_norm @ f1_norm.t()
        f1f2_cosine_theta = f2f1_cosine_theta.t()
        f2_proj_f1 = logit_scale * f2f1_cosine_theta
        f1_proj_f2 = logit_scale * f1f2_cosine_theta

        labels_1_2_distribute = labels_1_2 / (labels_1_2.sum(dim=1, keepdim=True) + epsilon)
        labels_2_1_distribute = labels_2_1 / (labels_2_1.sum(dim=1, keepdim=True) + epsilon)

        f1f2_pred = F.softmax(f1_proj_f2, dim=1)
        f1f2_loss = f1f2_pred * (
                F.log_softmax(f1_proj_f2, dim=1) - torch.log(labels_1_2_distribute + epsilon)
        )
        f2f1_pred = F.softmax(f2_proj_f1, dim=1)
        f2f1_loss = f2f1_pred * (
                F.log_softmax(f2_proj_f1, dim=1) - torch.log(labels_2_1_distribute + epsilon)
        )

        loss1_per = torch.sum(f1f2_loss, dim=1)
        loss2_per = torch.sum(f2f1_loss, dim=1)

        if w1 is not None:
            w1 = w1.to(loss1_per.device)
            w1 = w1 / (w1.sum() + epsilon)
            w1 = self._stabilize_instance_weights(w1)
            loss1 = (loss1_per * w1).sum()
        else:
            loss1 = loss1_per.mean()

        if w2 is not None:
            w2 = w2.to(loss2_per.device)
            w2 = w2 / (w2.sum() + epsilon)
            w2 = self._stabilize_instance_weights(w2)
            loss2 = (loss2_per * w2).sum()
        else:
            loss2 = loss2_per.mean()

        return loss1 + loss2

    def _ramp_factor(self, start_iter: int, ramp_iters: int) -> float:
        storage = get_event_storage()
        if storage is None:
            return 1.0
        cur_iter = int(getattr(storage, "iter", 0))
        start = int(start_iter)
        ramp = int(ramp_iters)
        if ramp <= 0:
            return 1.0 if cur_iter >= start else 0.0
        if cur_iter <= start:
            return 0.0
        if cur_iter >= start + ramp:
            return 1.0
        return float(cur_iter - start) / float(ramp)

    def _paper_scales(self):
        """Eq. (15) uses constant coefficients unless the old schedule is requested."""
        cic, cal = self.paper_lambda_cic_loss, self.paper_lambda_cal_loss
        if self.legacy_loss_ramp:
            cic *= self._ramp_factor(0, 2000)
            cal *= self._ramp_factor(12000, 1000)
        return {"cic": cic, "res": self.paper_lambda_res_loss, "cal": cal}

    def _paper_training_losses(self, features, candidates, assigned, gt_instances, roi_features):
        """Contrast B's labeled identities and estimate direction/calibration over all of C."""
        groups = {"cic": [], "res": [], "cal": []}
        scales = self._paper_scales()
        for im, (det, ids, gt, roi) in enumerate(zip(candidates, assigned, gt_instances, roi_features)):
            if ids.numel() < 2:
                continue
            supervised = ids >= 0
            known_ids = ids[supervised]
            texts, owners = [], []
            for pid, descriptions in zip(gt.gt_pids.tolist(), gt.descriptions):
                if pid >= 0 and descriptions and (known_ids == pid).any() and (known_ids != pid).any():
                    texts.extend(descriptions)
                    owners.extend([pid] * len(descriptions))
            if not texts:
                continue

            gallery, grid = self._candidate_features(features["res4"][im:im+1], det, roi)
            tokens = _stack_tokens_to_device(texts, self.device)
            queries, encoded = self._query_features(tokens)
            has_active_role = queries["graph"]["mask"].any(dim=1)
            sim = self._baseline_scores(queries, gallery)
            graph_scores = self.paper_graph.score_matrix(queries["graph"], gallery["graph"])[0]
            if scales["cic"]:
                prototype_visual = {name: values[supervised] for name, values in gallery["graph"].items()}
                with torch.no_grad():
                    kappa = (self.paper_graph.prototype_keys_text(encoded, tokens)
                             @ self.paper_graph.prototype_keys_visual(grid[supervised]).t())
            for row, pid in enumerate(owners):
                if scales["cic"]:
                    query = {name: value[row:row+1] for name, value in queries["graph"].items()}
                    proto = self.paper_graph.prototype_loss(query, prototype_visual, known_ids, pid, kappa[row])
                    if proto is not None:
                        groups["cic"].append(proto)
                terms = ranking_losses(sim[row], graph_scores[row], queries["cue"][row], gallery["cue"], ids == pid,
                                       self.paper_lambda_g, self.paper_lambda_r, calibrate=bool(scales["cal"]),
                                       has_active_role=has_active_role[row],
                                       supervised_mask=supervised, residual_topk=self.paper_residual_topk,
                                       residual_temperature=self.paper_residual_temperature,
                                       calibration_temperature=self.paper_calibration_temperature,
                                       confuser_beta=self.paper_confuser_beta)
                for name, term in terms.items():
                    if term is not None:
                        groups[name].append(term)

        zero = roi_features[0].new_zeros((), requires_grad=True)
        means = mean_query_losses(groups, zero)
        return {"loss_paper_" + name: mean * scales[name]
                for name, mean in means.items()}

    def forward_train(self, image_list, gt_instances):
        for gt in gt_instances:
            if len(gt.descriptions) != len(gt.gt_pids):
                raise ValueError("Expected one description list per person ID. Use [] for boxes without text.")
        features = self.backbone(image_list.tensor)
        proposals, proposal_losses, gallery_proposals = self.proposal_generator(
            image_list, features, gt_instances
        )
        # Fix C before GT sampling/jitter can change the detector's running statistics.
        cal_active = bool(self._paper_scales()["cal"])
        gallery_detections, gallery_roi = self._paper_gallery_detections(
            features, gallery_proposals, need_roi_grad=cal_active and torch.is_grad_enabled())
        pred_instances, box_features, losses, pos_match_indices = self.roi_heads(
            image_list, features, proposals, gt_instances
        )
        losses.update(proposal_losses)
        next_pse_ulbs = 100000
        pse_gt_pids = []
        for inst in gt_instances:
            pse_gt_pids_i = inst.gt_pids.clone()
            ulb_mask = pse_gt_pids_i == -1
            num_ulb = int(ulb_mask.sum().item())
            if num_ulb > 0:
                pse_gt_pids_i[ulb_mask] = torch.arange(
                    next_pse_ulbs,
                    next_pse_ulbs + num_ulb,
                    device=pse_gt_pids_i.device,
                    dtype=pse_gt_pids_i.dtype,
                )
                next_pse_ulbs += num_ulb
            pse_gt_pids.append(pse_gt_pids_i)
        assign_ids_per_img = self.id_assigner(
            [inst.pred_boxes.tensor for inst in pred_instances],
            [inst.pred_scores for inst in pred_instances],
            [inst.gt_boxes.tensor for inst in gt_instances],
            pse_gt_pids,
            match_indices=pos_match_indices,
        )
        paper_ids = [_paper_supervised_ids(self.roi_heads.proposal_matcher, det, gt)
                     for det, gt in zip(gallery_detections, gt_instances)]
        paper_losses = self._paper_training_losses(
            features, gallery_detections, paper_ids, gt_instances, gallery_roi)
        assign_ids = torch.cat(assign_ids_per_img)
        pos_mask = assign_ids > -2
        box_features = box_features[pos_mask]
        assign_ids = assign_ids[pos_mask]
        box_embs, assign_ids = self.encode_candidate_embeddings(box_features, assign_ids)
        box_feats = box_features.flatten(2, 3).permute(2, 0, 1).contiguous()
        box_embs = self.bn_neck(box_embs)
        assign_ids[assign_ids >= 1e5] = -1
        reid_loss = self.oim_loss(box_embs, assign_ids)
        for k, v in reid_loss.items():
            losses[k] = v * 0.5
        img_features = []
        dense_text_tokens = []
        text_tokens = []
        text_pids = []
        num_ps_per_img = [(ids > -2).nonzero().shape[0] for ids in assign_ids_per_img]
        roi_p_ids_per_img = [ids[ids > -2] for ids in assign_ids_per_img]
        box_features_per_img = torch.split(box_feats.permute(1, 0, 2).contiguous(), num_ps_per_img)
        mim_pids = []

        for img_rois, roi_ids, img_gt in zip(box_features_per_img, roi_p_ids_per_img, gt_instances):
            gt_ids = img_gt.gt_pids
            gt_tokens = img_gt.descriptions
            for pid, p_tokens in zip(gt_ids, gt_tokens):
                if pid > -1 and p_tokens:
                    num_desc = len(p_tokens)
                    text_tokens.extend(p_tokens)
                    text_pids.extend([pid] * num_desc)
                    id_feats = img_rois[roi_ids == pid]
                    if id_feats.numel() > 0:
                        ex_id_feats = id_feats.unsqueeze(1).expand(-1, num_desc, -1, -1).flatten(0, 1)
                        ex_text_tokens = list(itertools.chain(*([p_tokens] * id_feats.shape[0])))
                        img_features.append(ex_id_feats)
                        dense_text_tokens.extend(ex_text_tokens)
                        mim_pids.extend([pid] * ex_id_feats.shape[0])

        if len(img_features) == 0:
            losses["loss_mim"] = torch.tensor(0., device=self.device)
        else:
            roi_feats = torch.cat(img_features)
            mim_pids_tensor = torch.stack(mim_pids).to(device=self.device, dtype=assign_ids.dtype)
            losses.update(
                self.masked_image_modeling_loss(
                    roi_feats,
                    dense_text_tokens,
                    mim_pids_tensor,
                )
            )
        losses.update(paper_losses)

        if len(text_pids) == 0:
            losses["loss_oim_text"] = torch.tensor(0., device=self.device)
            if comm.get_world_size() > 1:
                # Text OIM gathers label counts even on a rank with no descriptions.
                empty_text = box_embs.new_empty((0, box_embs.size(-1)), requires_grad=True)
                losses["loss_oim_text"] = self.oim_loss(empty_text, assign_ids[:0])["loss_oim"] * 0.5
            losses["loss_sdm"] = torch.tensor(0., device=self.device)
        else:
            text_pids = torch.stack(text_pids).to(self.device, non_blocking=True)
            text_embs = self.encode_query_embeddings(_stack_tokens_to_device(text_tokens, self.device))
            reid_loss_text = self.oim_loss(text_embs, text_pids)
            for k, v in reid_loss_text.items():
                losses[k + "_text"] = v * 0.5

            lb_mask = assign_ids > -1
            lb_box_embs = box_embs[lb_mask]
            lb_assign_ids = assign_ids[lb_mask]

            if lb_box_embs.numel() > 0:
                img_weights = self._instance_consistency_weights(lb_box_embs.detach(), lb_assign_ids)
                txt_weights = self._instance_consistency_weights(text_embs.detach(), text_pids)
                losses["loss_sdm"] = self.weighted_similarity_distribution_loss(
                    lb_box_embs, text_embs, lb_assign_ids, text_pids, 1 / 0.02, img_weights, txt_weights
                )
            else:
                losses["loss_sdm"] = lb_box_embs.new_zeros(())

        return losses


class ClipRes5ROIHeadsPs(Res5ROIHeads):
    def _shared_roi_transform(self, features: List[torch.Tensor], boxes: List[Boxes]):
        x = self.pooler(features, boxes)
        use_ckpt = self.training and getattr(self, "use_grad_checkpoint", True)
        return _maybe_checkpoint(self.res5, x, enabled=use_ckpt)

    @classmethod
    def from_config(cls, cfg, res5, input_shape):
        ret = super().from_config(cfg, input_shape)
        ret["box_predictor"] = (
            FastRCNNOutputLayersPs(
                cfg, ShapeSpec(channels=2048, height=1, width=1)
            )
        )
        ret["res5"] = res5
        return ret

    @classmethod
    def _build_res5_block(cls, cfg):
        return nn.Identity(), 2048

    def _sample_proposals(
            self,
            matched_idxs: torch.Tensor,
            matched_labels: torch.Tensor,
            gt_classes: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_gts = gt_classes.numel()
        has_gt = num_gts > 0
        if has_gt:
            gt_classes = gt_classes[matched_idxs]
            gt_classes[matched_labels == 0] = self.num_classes
            gt_classes[matched_labels == -1] = -1
        else:
            gt_classes = torch.zeros_like(matched_idxs) + self.num_classes
        sampled_fg_idxs, sampled_bg_idxs = subsample_labels_with_gt(
            gt_classes,
            self.batch_size_per_image,
            self.positive_fraction,
            self.num_classes,
            num_gts
        )
        sampled_idxs = torch.cat([sampled_fg_idxs, sampled_bg_idxs], dim=0)
        return sampled_idxs, gt_classes[sampled_idxs]

    @torch.no_grad()
    def label_and_sample_proposals(
            self, proposals: List[Instances], targets: List[Instances]
    ) -> List[Instances]:
        proposals = add_ground_truth_to_proposals(targets, proposals)
        proposals_with_gt = []
        num_fg_samples = []
        num_bg_samples = []
        pos_match_indices = []
        storage = get_event_storage()
        metric_period = max(1, int(getattr(self, "metric_write_period", 1)))
        do_metrics = storage is not None and (
            metric_period <= 1 or int(getattr(storage, "iter", 0)) % metric_period == 0
        )
        for proposals_per_image, targets_per_image in zip(proposals, targets):
            has_gt = len(targets_per_image) > 0
            match_quality_matrix = pairwise_iou(
                targets_per_image.gt_boxes, proposals_per_image.proposal_boxes
            )
            matched_idxs, matched_labels = self.proposal_matcher(match_quality_matrix)
            sampled_idxs, gt_classes = self._sample_proposals(
                matched_idxs, matched_labels, targets_per_image.gt_classes
            )
            proposals_per_image = proposals_per_image[sampled_idxs]
            proposals_per_image.gt_classes = gt_classes
            src_idxs = torch.arange(
                0,
                len(proposals_per_image),
                dtype=torch.int64,
                device=match_quality_matrix.device,
            )
            tgt_idxs = matched_idxs[sampled_idxs]
            pos_mask = gt_classes < self.num_classes
            src_idxs = src_idxs[pos_mask]
            tgt_idxs = tgt_idxs[pos_mask]
            pos_match_indices.append((src_idxs, tgt_idxs))
            if has_gt:
                sampled_targets = matched_idxs[sampled_idxs]
                for (trg_name, trg_value) in targets_per_image.get_fields().items():
                    if trg_name.startswith("gt_") and not proposals_per_image.has(
                            trg_name
                    ):
                        proposals_per_image.set(trg_name, trg_value[sampled_targets])
            if do_metrics:
                num_bg = int((gt_classes == self.num_classes).sum().item())
                num_bg_samples.append(num_bg)
                num_fg_samples.append(gt_classes.numel() - num_bg)
            proposals_with_gt.append(proposals_per_image)
        if do_metrics:
            storage.put_scalar("roi_head/num_fg_samples", np.mean(num_fg_samples))
            storage.put_scalar("roi_head/num_bg_samples", np.mean(num_bg_samples))
        return proposals_with_gt, pos_match_indices

    def box_embedding(self, box_features):
        return box_features.mean(dim=[2, 3])

class FastRCNNOutputLayersPs(FastRCNNOutputLayers):
    def decode_candidates(
            self, predictions: Tuple[torch.Tensor, torch.Tensor], proposals: List[Instances],
            *, return_indices=False,
    ):
        all_boxes = self.predict_boxes(predictions, proposals)
        all_scores = self.predict_probs(predictions, proposals)
        image_shapes = [x.image_size for x in proposals]
        results, source_rows = [], []
        for scores, boxes, image_shape in zip(all_scores, all_boxes, image_shapes):
            valid_mask = torch.isfinite(boxes).all(dim=1) & torch.isfinite(scores).all(
                dim=1
            )
            if not valid_mask.all():
                boxes = boxes[valid_mask]
                scores = scores[valid_mask]
            scores = scores[:, :-1]
            num_bbox_reg_classes = boxes.shape[1] // 4
            boxes = Boxes(boxes.reshape(-1, 4))
            boxes.clip(image_shape)
            boxes = boxes.tensor.view(-1, num_bbox_reg_classes, 4)
            filter_mask = scores >= 0.0
            filter_inds = filter_mask.nonzero()
            if return_indices:
                source_rows.append(valid_mask.nonzero().flatten()[filter_inds[:, 0]])
            if num_bbox_reg_classes == 1:
                boxes = boxes[filter_inds[:, 0], 0]
            else:
                boxes = boxes[filter_mask]
            scores = scores[filter_mask]
            result = Instances(image_shape)
            result.pred_boxes = Boxes(boxes)
            result.pred_scores = scores
            result.pred_classes = filter_inds[:, 1]
            results.append(result)
        return (results, source_rows) if return_indices else results


class ClipRes5ROIHeadsPsSpatial(ClipRes5ROIHeadsPs):
    @configurable
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._spatial_evidence = RuleBasedSpatialJitter()

    def forward(
            self,
            images: ImageList,
            features: Dict[str, torch.Tensor],
            proposals: List[Instances],
            targets: List[Instances],
    ):
        del images
        assert targets
        proposals, pos_match_indices = self.label_and_sample_proposals(
            proposals, targets
        )
        for i, gts_i in enumerate(targets):
            gt_boxes = gts_i.gt_boxes.tensor
            H, W = gts_i.image_size
            aug_boxes = self._spatial_evidence.apply(gt_boxes, (H, W))
            aug_match_idxs = torch.arange(gt_boxes.size(0), device=gt_boxes.device)
            num_aug = aug_boxes.shape[0]
            num_prev = proposals[i].proposal_boxes.tensor.shape[0]
            proposals[i].proposal_boxes.tensor = torch.cat([proposals[i].proposal_boxes.tensor, aug_boxes])
            proposals[i].objectness_logits = torch.cat([proposals[i].objectness_logits,
                                                        torch.ones(num_aug, device=aug_boxes.device)])
            proposals[i].gt_classes = torch.cat([proposals[i].gt_classes,
                                                 gts_i.gt_classes[aug_match_idxs]])
            p_gt_boxes = proposals[i].gt_boxes.tensor
            aug_gt_boxes = gts_i.gt_boxes.tensor[aug_match_idxs]
            proposals[i].gt_boxes.tensor = torch.cat([p_gt_boxes, aug_gt_boxes])
            proposals[i].gt_pids = torch.cat([proposals[i].gt_pids, gts_i.gt_pids[aug_match_idxs]])
            src_idxs = torch.cat([pos_match_indices[i][0],
                                  torch.arange(num_aug, device=aug_boxes.device) + num_prev])
            tgt_idxs = torch.cat([pos_match_indices[i][1], aug_match_idxs])
            pos_match_indices[i] = (src_idxs, tgt_idxs)
        del targets
        proposal_boxes = [x.proposal_boxes for x in proposals]
        box_features = self._shared_roi_transform(
            [features[f] for f in self.in_features], proposal_boxes
        )
        box_embs = self.box_embedding(box_features)
        predictions = self.box_predictor(box_embs)
        losses = self.box_predictor.losses(predictions, proposals)
        with torch.no_grad():
            pred_instances = self.box_predictor.decode_candidates(
                predictions, proposals
            )
        del features
        return (
            pred_instances,
            box_features,
            losses,
            pos_match_indices,
        )


class CandidateContextTransformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.ModuleList(
            [CandidateContextBlock(width, heads, attn_mask) for _ in range(layers)])
        self.pos_q = None
        self.pos_k = None

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, with_ckpt=False, return_inter=False,
                attn_mask=None):
        inter_out = []
        if self.pos_q is not None:
            q = q + self.pos_q.unsqueeze(1)
        if with_ckpt:
            for blk in self.resblocks:
                if self.pos_k is not None:
                    k = k + self.pos_k.unsqueeze(1)
                q = _maybe_checkpoint(blk, q, k, v, attn_mask, enabled=True)
                if return_inter:
                    inter_out.append(q)
        else:
            for blk in self.resblocks:
                if self.pos_k is not None:
                    k = k + self.pos_k.unsqueeze(1)
                q = blk(q, k, v, attn_mask)
                if return_inter:
                    inter_out.append(q)
        if return_inter:
            q = inter_out
        return q


class CandidateContextBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", nn.GELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = nn.LayerNorm(d_model)
        self.attn_mask = attn_mask

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_amsk=None):
        q = q + self.attn(self.ln_1(q), k, v, need_weights=False, attn_mask=attn_amsk)[0]
        q = q + self.mlp(self.ln_2(q))
        return q


def subsample_labels_with_gt(
        labels: torch.Tensor, num_samples: int, positive_fraction: float, bg_label: int, num_gts: int
):
    positive = nonzero_tuple((labels != -1) & (labels != bg_label))[0]
    negative = nonzero_tuple(labels == bg_label)[0]
    num_pos = int(num_samples * positive_fraction)
    # Reserve all appended GT rows even when they exceed the foreground quota.
    num_pos = max(num_gts, min(positive.numel(), num_pos))
    num_neg = max(0, num_samples - num_pos)
    num_neg = min(negative.numel(), num_neg)
    gt_indices = torch.arange(0, num_gts, device=positive.device) + positive.numel() - num_gts
    perm1 = torch.randperm(positive.numel() - num_gts, device=positive.device)[:num_pos - num_gts]
    perm1 = torch.cat([perm1, gt_indices])
    perm2 = torch.randperm(negative.numel(), device=negative.device)[:num_neg]
    pos_idx = positive[perm1]
    neg_idx = negative[perm2]
    return pos_idx, neg_idx


def convert_frozen_bn(module):
    module_output = module
    if isinstance(module, nn.BatchNorm2d):
        module_output = FrozenBatchNorm2d(module.num_features, module.eps)
        module_output.weight = module.weight.data
        module_output.bias = module.bias.data
        module_output.running_mean = module.running_mean
        module_output.running_var = module.running_var
    for name, child in module.named_children():
        module_output.add_module(name, convert_frozen_bn(child))
    del module
    return module_output
