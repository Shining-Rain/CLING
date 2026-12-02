"""Rule-guided and random bounding-box augmentation for CLING."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F


Tensor = torch.Tensor

@dataclass
class RuleConfig:
    v_min: float = 0.55
    v_max: float = 0.90
    iou_alpha: float = 0.45
    iou_beta: float = 0.85

    v_low: float = 0.35
    s_min_px: float = 24.0
    curriculum_warmup: int = 3

    num_candidates: int = 8
    max_shift_ratio: float = 0.25
    min_scale: float = 0.80
    max_scale: float = 1.10

    coverage_eps: float = 1e-6
    tiny_eps: float = 1e-9

    clip_boxes: bool = True

    enable_saliency_module: bool = True
    enable_ring_penalty: bool = True
    enable_occlusion_module: bool = True
    curriculum_target_max: float = 0.6


class RuleBasedSpatialJitter:
    # ICON Sec. 4.2 (Rule-Guided Spatial Intervention): replaces random jittering with
    # the adversarial-yet-valid selection described in the paper so detectors learn
    # invariance to geometric shortcuts.
    """
    规则化 Spatial Scope：
      - 规则1关键覆盖: 最大化显著/注意力覆盖下降 ΔC = C(B) - C(B')；
      - 规则2现实强度: 可见率 v 与 IoU 位于合理带内（三角窗/高斯窗打分）；
      - 规则3稳定上限/课程: 极小目标/低可见不做强扰动；训练早期偏向轻扰动，后期逐步放宽。
    输出：选择综合分数 J 最高的候选作为本次偏移/缩放结果，替代随机。
    """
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

    @staticmethod
    def _tri_window(x: Tensor, low: float, high: float, eps: float = 1e-12) -> Tensor:
        """
        三角窗：在区间中心得分最高（1），到两边线性衰减；区间外得分降为 ~0。
        """
        center = (low + high) * 0.5
        half = max(high - low, eps) * 0.5
        score = 1.0 - (x - center).abs() / (half + eps)
        return score.clamp(min=0.0, max=1.0)

    def _coverage(self, attn: Tensor, boxes: Tensor) -> Tensor:
        """
        计算显著/注意力覆盖度之和（将 attn 在框内积分）。
        attn: (H, W) 或 (N, H, W)；boxes: (N, 4) xyxy
        若 attn 为 (H,W)，则对所有样本共用该图。
        """
        if attn is None:
            H = int(boxes[..., 1::2].max().item()) + 2
            W = int(boxes[..., 0::2].max().item()) + 2
            attn = torch.ones((H, W), device=boxes.device)
        if attn.dim() == 2:
            attn = attn.unsqueeze(0)
        N = boxes.shape[0]
        if attn.shape[0] == 1:
            attn = attn.expand(N, -1, -1)
        H_img, W_img = attn.shape[-2:]
        x1, y1, x2, y2 = boxes.unbind(-1)
        x1 = x1.long().clamp(0, W_img - 1)
        y1 = y1.long().clamp(0, H_img - 1)
        x2 = x2.long().clamp(1, W_img)
        y2 = y2.long().clamp(1, H_img)
        cov = []
        for i in range(N):
            cov.append(attn[i, y1[i]:y2[i], x1[i]:x2[i]].sum())
        return torch.stack(cov)

    def _visibility(self, boxes_orig: Tensor, boxes_new: Tensor) -> Tensor:
        """
        粗略可见率 v：用新框与原框的重叠面积 / 原框面积 近似（无显式可见性标注时的保守替代）。
        """
        x11, y11, x12, y12 = boxes_orig.unbind(-1)
        x21, y21, x22, y22 = boxes_new.unbind(-1)
        inter_x1 = torch.maximum(x11, x21)
        inter_y1 = torch.maximum(y11, y21)
        inter_x2 = torch.minimum(x12, x22)
        inter_y2 = torch.minimum(y12, y22)
        inter_w = (inter_x2 - inter_x1).clamp(min=0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0)
        inter = inter_w * inter_h
        area1 = (x12 - x11).clamp(min=1e-12) * (y12 - y11).clamp(min=1e-12)
        return (inter / area1).clamp(min=0.0, max=1.0)

    @staticmethod
    def _ol_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
        """
        遮挡水平感知指标：计算两个框在宽度和高度方向的重叠比例，取较小者作为遮挡水平 s_ol。
        输入: boxes1, boxes2 均为 (N,4) xyxy 格式，逐元素配对。
        输出: (N,) 的遮挡水平 s_ol（值在0~1，越接近0.7越理想）。
        """
        x11, y11, x12, y12 = boxes1.unbind(-1)
        x21, y21, x22, y22 = boxes2.unbind(-1)
        inter_x1 = torch.maximum(x11, x21)
        inter_y1 = torch.maximum(y11, y21)
        inter_x2 = torch.minimum(x12, x22)
        inter_y2 = torch.minimum(y12, y22)
        inter_w = (inter_x2 - inter_x1).clamp(min=0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0)
        w1 = (x12 - x11).clamp(min=1e-9)
        h1 = (y12 - y11).clamp(min=1e-9)
        overlap_w = inter_w / w1
        overlap_h = inter_h / h1
        s_ol = torch.minimum(overlap_w, overlap_h)
        return s_ol.clamp(min=0.0, max=1.0)

    def _ring_cov_change(self, attn: Tensor, boxes_orig: Tensor, boxes_new: Tensor) -> Tensor:
        """
        显著性环带惩罚：计算新框相对原框在前景外环带的显著性变化，鼓励保留前景、抑制背景扩张。
        返回每个新框的惩罚系数（0~1），值越低表示引入的背景显著性越多、应降低评分。
        """
        cov_orig = self._coverage(attn, boxes_orig)
        cov_new = self._coverage(attn, boxes_new)
        x11, y11, x12, y12 = boxes_orig.unbind(-1)
        x21, y21, x22, y22 = boxes_new.unbind(-1)
        inter_x1 = torch.maximum(x11, x21)
        inter_y1 = torch.maximum(y11, y21)
        inter_x2 = torch.minimum(x12, x22)
        inter_y2 = torch.minimum(y12, y22)
        inter_boxes = torch.stack([inter_x1, inter_y1, inter_x2, inter_y2], dim=-1)
        cov_inter = self._coverage(attn, inter_boxes)
        lost_cov = (cov_orig - cov_inter).clamp(min=0.0)
        outer_cov = (cov_new - cov_inter).clamp(min=0.0)
        penalty = lost_cov / (lost_cov + outer_cov + self.cfg.tiny_eps)
        return penalty.clamp(min=0.0, max=1.0)

    def _gen_candidates(self, boxes_xywh: Tensor) -> Tensor:
        """
        依据配置为每个框生成少量确定性候选（平移 + 缩放），覆盖轻/中/重遮挡强度档位。
        输入：xywh (N,4)；输出：xyxy (N,K,4)
        """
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

    def apply(
        self,
        boxes_xyxy: Tensor,
        image_size: Tuple[int, int],
        attn_map: Optional[Union[Tensor, list]] = None,
        epoch: int = 0,
        visibility_mask: Optional[Tensor] = None
    ) -> Tuple[Tensor, Dict[str, Any]]:
        """
        参数：
          - boxes_xyxy: (N,4)，原始目标框（xyxy, float）
          - image_size: (H, W)
          - attn_map: (N,H,W) 或 (H,W) 或 None（注意力/显著图；None 则退化为面积）
          - epoch: 当前训练轮，用于课程调度
          - visibility_mask: (N,H,W) 可选；若提供，则用其在框内均值近似可见率
        返回：
          - new_boxes: (N,4) 规则选优的扰动后框
          - info: 统计信息字典（覆盖下降/IoU/可见率/选择索引等），便于日志与可解释分析
        """
        device = boxes_xyxy.device if isinstance(boxes_xyxy, Tensor) else self.device
        boxes = self._to_tensor(boxes_xyxy, device=device, dtype=torch.float32)
        H, W = int(image_size[0]), int(image_size[1])

        curri_coef = 1.0 if epoch >= self.cfg.curriculum_warmup else float(epoch + 1) / max(self.cfg.curriculum_warmup, 1)

        boxes_xywh = self._box_xyxy_to_xywh(boxes)
        cand = self._gen_candidates(boxes_xywh)
        N, K, _ = cand.shape

        if self.cfg.clip_boxes:
            cand = self._clip_boxes_xyxy(cand.view(-1, 4), H, W).view(N, K, 4)

        iou = self._box_iou_aligned(boxes.unsqueeze(1).expand_as(cand).reshape(-1, 4), cand.view(-1, 4)).view(N, K)

        attn = None
        delta_cov: Tensor
        cand_flat = cand.view(-1, 4)
        total = cand_flat.shape[0]
        chunk = max(1, total // 8)
        if self.cfg.enable_saliency_module:
            if attn_map is None:
                attn = torch.ones((N, H, W), device=device)
            else:
                if isinstance(attn_map, list):
                    attn = torch.stack([self._to_tensor(a, device=device) for a in attn_map], dim=0)
                else:
                    a = self._to_tensor(attn_map, device=device)
                    if a.dim() == 2:
                        attn = a.unsqueeze(0).expand(N, -1, -1)
                    elif a.dim() == 3:
                        if a.shape[0] == 1:
                            attn = a.expand(N, -1, -1)
                        else:
                            attn = a
                    else:
                        raise ValueError("attn_map must be (H,W) or (N,H,W)")
                attn = (attn - attn.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[0]) + self.cfg.tiny_eps
                attn = attn / (attn.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0] + self.cfg.tiny_eps)

            cov_orig = self._coverage(attn, boxes)
            cov_new_list = []
            for start in range(0, total, chunk):
                end = min(start + chunk, total)
                boxes_part = cand_flat[start:end]
                owners = torch.arange(start, end, device=device) // K
                attn_part = attn[owners]
                cov_new_list.append(self._coverage(attn_part, boxes_part))
            cov_new = torch.cat(cov_new_list, dim=0).view(N, K)
            delta_cov = (cov_orig.unsqueeze(1) - cov_new).clamp(min=0.0)
        else:
            delta_cov = torch.ones((N, K), device=device)

        v_approx = self._visibility(boxes.unsqueeze(1).expand_as(cand).reshape(-1, 4), cand.view(-1, 4)).view(N, K)

        if self.cfg.enable_occlusion_module:
            s_ol = self._ol_iou(boxes.unsqueeze(1).expand_as(cand).reshape(-1, 4), cand.view(-1, 4)).view(N, K)
            mu_real = self._tri_window(v_approx, self.cfg.v_min, self.cfg.v_max) * \
                      self._tri_window(iou, self.cfg.iou_alpha, self.cfg.iou_beta) * \
                      self._tri_window(s_ol, 0.4, 1.0)
        else:
            severity = (1.0 - iou).clamp(min=0.0, max=1.0)
            target = min(curri_coef, 1.0) * self.cfg.curriculum_target_max
            target = torch.tensor(target, device=device, dtype=severity.dtype)
            mu_real = 1.0 - (severity - target).abs() / (target + self.cfg.tiny_eps)
            mu_real = mu_real.clamp(min=0.0, max=1.0)

        w0 = (boxes[:, 2] - boxes[:, 0]).clamp(min=1.0)
        h0 = (boxes[:, 3] - boxes[:, 1]).clamp(min=1.0)
        min_edge = torch.minimum(w0, h0)
        mask_small = (min_edge < self.cfg.s_min_px).float().unsqueeze(1)
        v_orig = torch.ones((N, 1), device=device)
        mu_stab = (1.0 - mask_small) * curri_coef + self.cfg.tiny_eps

        if self.cfg.enable_saliency_module and self.cfg.enable_ring_penalty:
            orig_flat = boxes.unsqueeze(1).expand_as(cand).reshape(-1, 4)
            attn_flat = attn if attn.shape[0] == N*K else attn.repeat_interleave(K, dim=0)
            mu_ring_list = []
            for i in range(0, orig_flat.shape[0], chunk):
                part_orig = orig_flat[i:i+chunk]
                part_new = cand_flat[i:i+chunk]
                part_attn = attn_flat[i:i+chunk] if attn_flat.shape[0] == orig_flat.shape[0] else attn_flat
                mu_ring_list.append(self._ring_cov_change(part_attn, part_orig, part_new))
            mu_ring = torch.cat(mu_ring_list, dim=0).view(N, K)
        else:
            mu_ring = torch.ones((N, K), device=device)

        J = delta_cov * mu_real * mu_stab * mu_ring
        best_idx = torch.argmax(J, dim=1)
        gather_idx = best_idx.view(N, 1, 1).expand(N, 1, 4)
        new_boxes = cand.gather(dim=1, index=gather_idx).squeeze(1)

        info = {
            "best_idx": best_idx.detach(),
            "delta_cov": delta_cov.gather(1, best_idx.view(-1, 1)).squeeze(1).detach(),
            "mu_real": mu_real.gather(1, best_idx.view(-1, 1)).squeeze(1).detach(),
            "mu_stab": mu_stab.squeeze(1).detach(),
            "iou": iou.gather(1, best_idx.view(-1, 1)).squeeze(1).detach(),
            "v_approx": v_approx.gather(1, best_idx.view(-1, 1)).squeeze(1).detach()
        }

        return new_boxes, info


def perturb_boxes(
    boxes_xyxy: Tensor,
    image_size: Tuple[int, int],
    attn_map: Optional[Union[Tensor, list]] = None,
    epoch: int = 0,
    cfg: RuleConfig = RuleConfig()
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    规则化 Spatial 扰动的便捷入口。
    """
    jitter = RuleBasedSpatialJitter(cfg=cfg, device=boxes_xyxy.device)
    return jitter.apply(boxes_xyxy, image_size=image_size, attn_map=attn_map, epoch=epoch)


@dataclass
class RandomConfig:
    lambda1: float = 0.40
    lambda2: float = 0.20
    n: int = 3

    clip_boxes: bool = True


def _to_tensor(x: Union[Tensor, Tuple, list], device=None, dtype=torch.float32) -> Tensor:
    if isinstance(x, Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


def _xyxy_to_xywh(boxes: Tensor) -> Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack([(x1 + x2) * 0.5, (y1 + y2) * 0.5, (x2 - x1).clamp(min=0), (y2 - y1).clamp(min=0)], dim=-1)


def _xywh_to_xyxy(boxes: Tensor) -> Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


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


def _cat_unique_xyxy(a: Tensor, b: Tensor) -> Tensor:
    """
    合并两组 proposals，去重（近似）：小数按 1e-3 量化再 unique。
    """
    if a.numel() == 0:
        return b
    if b.numel() == 0:
        return a
    ab = torch.cat([a, b], dim=0)
    q = torch.round(ab * 1000.0).to(torch.int64)
    uniq = torch.unique(q, dim=0)
    return (uniq.to(torch.float32) / 1000.0).to(ab.device)


def _random_jitter_boxes(
    gt_boxes_xyxy: Tensor,
    image_size: Tuple[int, int],
    cfg: RandomConfig
) -> Tensor:
    """
    按论文设定对每个 GT 框生成 n 个“平移+缩放”的扰动候选，并裁剪到图像边界。
    返回形状：(N*n, 4) xyxy
    """
    device = gt_boxes_xyxy.device
    H, W = int(image_size[0]), int(image_size[1])
    N = gt_boxes_xyxy.shape[0]
    if N == 0:
        return gt_boxes_xyxy.new_zeros((0, 4))

    boxes_wh = _xyxy_to_xywh(gt_boxes_xyxy)
    cx, cy, w, h = boxes_wh.unbind(-1)

    max_dx = cfg.lambda1 * (w * 0.5)
    max_dy = cfg.lambda1 * (h * 0.5)
    K = cfg.n
    dx = (torch.rand(N, K, device=device) * 2.0 - 1.0) * max_dx.unsqueeze(1)
    dy = (torch.rand(N, K, device=device) * 2.0 - 1.0) * max_dy.unsqueeze(1)

    s = (1.0 - cfg.lambda2) + torch.rand(N, K, device=device) * (2.0 * cfg.lambda2)
    w_new = (w.unsqueeze(1) * s).clamp(min=2.0)
    h_new = (h.unsqueeze(1) * s).clamp(min=2.0)

    cx_new = cx.unsqueeze(1) + dx
    cy_new = cy.unsqueeze(1) + dy
    boxes_new_xywh = torch.stack([cx_new, cy_new, w_new, h_new], dim=-1)
    boxes_new_xyxy = _xywh_to_xyxy(boxes_new_xywh.view(-1, 4)).view(N, K, 4)

    boxes_new_xyxy = boxes_new_xyxy.view(-1, 4)
    if cfg.clip_boxes:
        boxes_new_xyxy = _clip_boxes_xyxy(boxes_new_xyxy, H, W)
    return boxes_new_xyxy


class SpatialEvidenceAugmentor(nn.Module):
    """Rule-guided spatial evidence augmentation for proposal construction."""

    def __init__(
        self,
        mode: str = "random",
        random_cfg: Optional[RandomConfig] = None,
        rule_cfg: Optional[RuleConfig] = None,
    ):
        super().__init__()
        assert mode in {"random", "rule"}, "mode 必须是 'random' 或 'rule'"
        self.mode = mode
        self.random_cfg = random_cfg or RandomConfig()
        self.rule_cfg = rule_cfg or RuleConfig()
        self.rule_jitter = RuleBasedSpatialJitter(cfg=self.rule_cfg)

    @torch.no_grad()
    def apply(
        self,
        gt_boxes: Tensor,
        rpn_props: Optional[Tensor],
        image_size: Tuple[int, int],
        epoch: int = 0,
        attn_map: Optional[Union[Tensor, list]] = None,
    ) -> Tuple[Tensor, Dict[str, Any]]:
        """
        返回：
          merged_props: (P,4) 合并后的 proposals（扰动 GT + 原 RPN）
          info:         统计字典（含规则模式下的覆盖下降/IoU/可见率等）
        """
        device = gt_boxes.device
        H, W = int(image_size[0]), int(image_size[1])
        info: Dict[str, Any] = {"mode": self.mode}

        if self.mode == "random":
            jit = _random_jitter_boxes(gt_boxes, image_size=(H, W), cfg=self.random_cfg)
            if rpn_props is None or rpn_props.numel() == 0:
                merged = jit
            else:
                merged = _cat_unique_xyxy(jit, rpn_props)
            info.update({
                "num_gt": gt_boxes.shape[0],
                "num_jitter": jit.shape[0],
                "num_rpn": 0 if (rpn_props is None) else rpn_props.shape[0],
                "num_merged": merged.shape[0],
                "lambda1": self.random_cfg.lambda1,
                "lambda2": self.random_cfg.lambda2,
                "n": self.random_cfg.n,
            })
            return merged, info

        else:
            new_boxes, rule_info = self.rule_jitter.apply(
                boxes_xyxy=gt_boxes,
                image_size=(H, W),
                attn_map=attn_map,
                epoch=epoch,
                visibility_mask=None,
            )
            props = new_boxes

            if rpn_props is None or rpn_props.numel() == 0:
                merged = props
            else:
                merged = _cat_unique_xyxy(props, rpn_props)

            info.update({
                "num_gt": gt_boxes.shape[0],
                "num_rule_props": props.shape[0],
                "num_rpn": 0 if (rpn_props is None) else rpn_props.shape[0],
                "num_merged": merged.shape[0],
                "rule": {
                    "best_idx": rule_info.get("best_idx", torch.tensor([])),
                    "delta_cov": rule_info.get("delta_cov", torch.tensor([])),
                    "mu_real": rule_info.get("mu_real", torch.tensor([])),
                    "mu_stab": rule_info.get("mu_stab", torch.tensor([])),
                    "iou": rule_info.get("iou", torch.tensor([])),
                    "v_approx": rule_info.get("v_approx", torch.tensor([])),
                },
                "rule_cfg": self.rule_cfg.__dict__,
            })
            return merged, info
