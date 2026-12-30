"""Rule-guided bounding-box augmentation for CLING."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch


Tensor = torch.Tensor

@dataclass
class RuleConfig:
    iou_alpha: float = 0.45
    s_min_px: float = 24.0
    curriculum_warmup: int = 3
    max_shift_ratio: float = 0.25
    min_scale: float = 0.80
    max_scale: float = 1.10
    tiny_eps: float = 1e-9
    curriculum_target_max: float = 0.6


class RuleBasedSpatialJitter:
    def __init__(self, cfg: RuleConfig = RuleConfig(), device: Optional[torch.device] = None):
        self.cfg = cfg
        self.device = device

    @staticmethod
    def _to_tensor(x: Union[Tensor, torch.Size, Tuple, list], device=None, dtype=torch.float32) -> Tensor:
        if isinstance(x, Tensor):
            return x.to(device=device, dtype=dtype)
        return torch.as_tensor(x, device=device, dtype=dtype)

    @staticmethod
    def _box_xyxy_to_xywh(boxes: Tensor) -> Tensor:
        x1, y1, x2, y2 = boxes.unbind(-1)
        return torch.stack([(x1 + x2) * 0.5, (y1 + y2) * 0.5, (x2 - x1).clamp(min=0), (y2 - y1).clamp(min=0)], dim=-1)

    @staticmethod
    def _box_xywh_to_xyxy(boxes: Tensor) -> Tensor:
        cx, cy, w, h = boxes.unbind(-1)
        x1 = cx - 0.5 * w
        y1 = cy - 0.5 * h
        x2 = cx + 0.5 * w
        y2 = cy + 0.5 * h
        return torch.stack([x1, y1, x2, y2], dim=-1)

    @staticmethod
    def _clip_boxes_xyxy(boxes: Tensor, H: int, W: int) -> Tensor:
        if boxes.numel() == 0:
            return boxes.reshape(-1, 4)
        x1, y1, x2, y2 = boxes.unbind(-1)
        x1 = x1.clamp(0, W)
        y1 = y1.clamp(0, H)
        x2 = x2.clamp(0, W)
        y2 = y2.clamp(0, H)
        x2 = torch.maximum(x2, x1 + 1.0)
        y2 = torch.maximum(y2, y1 + 1.0)
        x2 = x2.clamp(0, W)
        y2 = y2.clamp(0, H)
        x1 = torch.minimum(x1, x2 - 1.0)
        y1 = torch.minimum(y1, y2 - 1.0)
        return torch.stack([x1, y1, x2, y2], dim=-1)

    @staticmethod
    def _box_iou_aligned(boxes1: Tensor, boxes2: Tensor) -> Tensor:
        x11, y11, x12, y12 = boxes1.unbind(-1)
        x21, y21, x22, y22 = boxes2.unbind(-1)
        inter_x1 = torch.maximum(x11, x21)
        inter_y1 = torch.maximum(y11, y21)
        inter_x2 = torch.minimum(x12, x22)
        inter_y2 = torch.minimum(y12, y22)
        inter_w = (inter_x2 - inter_x1).clamp(min=0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0)
        inter = inter_w * inter_h
        area1 = (x12 - x11).clamp(min=0) * (y12 - y11).clamp(min=0)
        area2 = (x22 - x21).clamp(min=0) * (y22 - y21).clamp(min=0)
        union = (area1 + area2 - inter).clamp(min=1e-12)
        return inter / union

    def _gen_candidates(self, boxes_xywh: Tensor) -> Tensor:
        """Generate translated and scaled boxes in xyxy coordinates with shape [N, K, 4]."""
        N = boxes_xywh.shape[0]
        device = boxes_xywh.device
        cx, cy, w, h = boxes_xywh.unbind(-1)
        heavy_frac = self.cfg.max_shift_ratio
        dx_heavy_card = torch.stack([
            -heavy_frac * w,
            heavy_frac * w,
            torch.zeros_like(w),
            torch.zeros_like(w)
        ], dim=1)
        dy_heavy_card = torch.stack([
            torch.zeros_like(h),
            torch.zeros_like(h),
            -heavy_frac * h,
            heavy_frac * h
        ], dim=1)
        target_iou = self.cfg.iou_alpha
        frac_diag_val = 1.0 - (2 * target_iou / (1 + target_iou)) ** 0.5
        frac_diag = torch.tensor(float(frac_diag_val), device=device, dtype=torch.float32)
        dx_heavy_diag = torch.stack([
            -frac_diag * w,
            frac_diag * w,
            -frac_diag * w,
            frac_diag * w
        ], dim=1)
        dy_heavy_diag = torch.stack([
            -frac_diag * h,
            -frac_diag * h,
            frac_diag * h,
            frac_diag * h
        ], dim=1)
        s_down = self.cfg.min_scale
        s_up = self.cfg.max_scale
        w_scaled_down = (w * s_down).clamp(min=2.0)
        h_scaled_down = (h * s_down).clamp(min=2.0)
        w_scaled_up = (w * s_up).clamp(min=2.0)
        h_scaled_up = (h * s_up).clamp(min=2.0)
        cx_scaled = cx
        cy_scaled = cy
        cx_all = torch.cat([
            cx.unsqueeze(1) + dx_heavy_card,
            cx.unsqueeze(1) + dx_heavy_diag,
            torch.stack([cx_scaled, cx_scaled], dim=1)
        ], dim=1)
        cy_all = torch.cat([
            cy.unsqueeze(1) + dy_heavy_card,
            cy.unsqueeze(1) + dy_heavy_diag,
            torch.stack([cy_scaled, cy_scaled], dim=1)
        ], dim=1)
        w_all = torch.cat([
            w.unsqueeze(1).expand(-1, dx_heavy_card.shape[1]),
            w.unsqueeze(1).expand(-1, dx_heavy_diag.shape[1]),
            torch.stack([w_scaled_down, w_scaled_up], dim=1)
        ], dim=1)
        h_all = torch.cat([
            h.unsqueeze(1).expand(-1, dy_heavy_card.shape[1]),
            h.unsqueeze(1).expand(-1, dy_heavy_diag.shape[1]),
            torch.stack([h_scaled_down, h_scaled_up], dim=1)
        ], dim=1)
        boxes_new_xywh = torch.stack([cx_all, cy_all, w_all, h_all], dim=-1)
        boxes_new_xyxy = self._box_xywh_to_xyxy(boxes_new_xywh.view(-1, 4)).view(N, -1, 4)
        return boxes_new_xyxy

    @torch.no_grad()
    def apply(self, boxes_xyxy: Tensor, image_size: Tuple[int, int]) -> Tensor:
        # Select one jittered box per input using its IoU with the original box.
        curri_coef = 1.0 / self.cfg.curriculum_warmup
        device = boxes_xyxy.device if isinstance(boxes_xyxy, Tensor) else self.device
        boxes = self._to_tensor(boxes_xyxy, device=device, dtype=torch.float32)
        H, W = int(image_size[0]), int(image_size[1])

        boxes_xywh = self._box_xyxy_to_xywh(boxes)
        cand = self._gen_candidates(boxes_xywh)
        N, K, _ = cand.shape

        cand = self._clip_boxes_xyxy(cand.view(-1, 4), H, W).view(N, K, 4)

        iou = self._box_iou_aligned(boxes.unsqueeze(1).expand_as(cand).reshape(-1, 4), cand.view(-1, 4)).view(N, K)

        severity = (1.0 - iou).clamp(min=0.0, max=1.0)
        target = min(curri_coef, 1.0) * self.cfg.curriculum_target_max
        target = torch.tensor(target, device=device, dtype=severity.dtype)
        mu_real = 1.0 - (severity - target).abs() / (target + self.cfg.tiny_eps)
        mu_real = mu_real.clamp(min=0.0, max=1.0)

        w0 = (boxes[:, 2] - boxes[:, 0]).clamp(min=1.0)
        h0 = (boxes[:, 3] - boxes[:, 1]).clamp(min=1.0)
        min_edge = torch.minimum(w0, h0)
        mask_small = (min_edge < self.cfg.s_min_px).float().unsqueeze(1)
        mu_stab = (1.0 - mask_small) * curri_coef + self.cfg.tiny_eps

        best_idx = (mu_real * mu_stab).argmax(dim=1)
        gather_idx = best_idx.view(N, 1, 1).expand(N, 1, 4)
        new_boxes = cand.gather(dim=1, index=gather_idx).squeeze(1)
        return new_boxes
