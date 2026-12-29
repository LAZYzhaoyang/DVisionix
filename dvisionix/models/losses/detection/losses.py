# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 检测组合损失：GridDetectionLoss（单阶段网格检测器默认损失）。
"""检测组合损失：GridDetectionLoss（单阶段网格检测器默认损失）。

GridDetectionLoss 内部使用 GridAssigner 做目标分配，再由
objectness(BCE) / box(L1) / cls(CE) 三支损失组合而成，返回 dict 供 Task 与日志使用。
"""

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from ....registry import LOSSES
from ...layers.anchors import AnchorGenerator, bbox2delta
from ...postprocess import box_iou
from ..base import BaseLoss, _batch_mean
from .assigner import ATSSAssigner, FCOSAssigner, GridAssigner, MaxIoUAssigner, TaskAlignedAssigner
from .box_loss import GIoULoss
from .matcher import HungarianMatcher


def _resolve_reg_weights(
    giou_weight: Optional[float],
    l1_weight: Optional[float],
) -> Tuple[float, float]:
    """解析框回归的 GIoU / L1 权重（默认只算 GIoU）。

    v1.1 起用显式权重替换 v1.0.0 的 ``use_giou`` 布尔开关；该开关已在 v2.0.1 移除
    （它会把「GIoU / L1 二选一」和额外 L1 混在一起，见 ADR-0009 的 D6）。
    与同文件 ``DETRLoss`` 的 ``bbox_weight`` / ``giou_weight`` 约定保持一致。
    """
    return (
        1.0 if giou_weight is None else float(giou_weight),
        0.0 if l1_weight is None else float(l1_weight),
    )


@LOSSES.register()
@LOSSES.register(name="objectness")
class ObjectnessLoss(BaseLoss):
    """Objectness BCE-with-logits 损失。"""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, **kwargs) -> torch.Tensor:
        """objectness 二分类损失。"""
        return F.binary_cross_entropy_with_logits(logits, targets)


@LOSSES.register()
@LOSSES.register(name="grid_detection")
class GridDetectionLoss(BaseLoss):
    """单阶段网格检测损失（配合 GridAssigner 使用；DetectionTask 默认损失）。

    Args:
        num_classes: 类别数。
        obj_weight / box_weight / cls_weight: 三支损失权重。
    """

    def __init__(
        self,
        num_classes: int,
        obj_weight: float = 1.0,
        box_weight: float = 5.0,
        cls_weight: float = 1.0,
        weight: float = 1.0,
    ):
        super().__init__(weight)
        self.num_classes = num_classes
        self.obj_weight = float(obj_weight)
        self.box_weight = float(box_weight)
        self.cls_weight = float(cls_weight)
        self.assigner = GridAssigner(num_classes)

    def forward(
        self,
        preds: torch.Tensor,
        batch: Dict[str, Any],
        image_hw: Optional[tuple] = None,
        device: Optional[torch.device] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """网格检测损失：objectness + 框回归 + 类别。"""
        if device is None:
            device = preds.device
        if image_hw is None:
            raise ValueError("GridDetectionLoss requires image_hw=(H, W)")

        obj_target, box_target, cls_target, num_pos = self.assigner(
            preds.shape, batch["boxes"], batch["labels"], image_hw, device
        )

        obj_logits = preds[:, 0, :, :]
        box_pred = torch.sigmoid(preds[:, 1:5, :, :])
        cls_logits = preds[:, 5:, :, :]

        obj_loss = F.binary_cross_entropy_with_logits(obj_logits, obj_target)

        pos_mask = obj_target > 0.5
        if pos_mask.sum() > 0:
            pm = pos_mask.unsqueeze(1).expand_as(box_pred)
            box_loss = F.l1_loss(box_pred[pm], box_target[pm])
            cls_perm = cls_logits.permute(0, 2, 3, 1)[pos_mask]
            cls_loss = F.cross_entropy(cls_perm, cls_target[pos_mask])
            cls_acc = (cls_perm.argmax(dim=1) == cls_target[pos_mask]).float().mean()
        else:
            box_loss = box_pred.sum() * 0.0
            cls_loss = cls_logits.sum() * 0.0
            cls_acc = torch.tensor(0.0, device=device)

        total = self.obj_weight * obj_loss + self.box_weight * box_loss + self.cls_weight * cls_loss
        return {
            "loss": total,
            "obj_loss": obj_loss,
            "box_loss": box_loss,
            "cls_loss": cls_loss,
            "cls_acc": cls_acc,
        }


@LOSSES.register()
@LOSSES.register(name="sigmoid_focal")
class SigmoidFocalLoss(BaseLoss):
    """BCE 版 Focal Loss（RetinaNet / FCOS 分类分支）。

    targets 为 0/1 one-hot（与 logits 同形状）。
    """

    def __init__(
        self, weight: float = 1.0, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"
    ):
        super().__init__(weight)
        self.alpha = alpha
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, **kwargs) -> torch.Tensor:
        """Sigmoid + Focal 分类损失。"""
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        mod = (1 - p_t).pow(self.gamma)
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            mod = mod * alpha_t
        loss = mod * ce
        return loss.mean() if self.reduction == "mean" else loss.sum()


@LOSSES.register()
@LOSSES.register(name="fcos_detection")
class FCOSDetectionLoss(BaseLoss):
    """FCOS 检测损失：Focal(cls) + GIoU/L1(reg) + BCE(center-ness)。

    Args:
        strides: 每层特征图相对输入的步长。
        scales: 每层正样本的**边长**区间（``max(gw, gh)``，左闭右开），透传给
            ``FCOSAssigner``；默认值与 FCOS 官方 ``scale_ranges``（stride
            ``(8,16,32,64,128)``）的边长语义等价。
        center_sampling / center_sample_radius: 中心采样开关与半径系数，透传
            ``FCOSAssigner``。
    """

    def __init__(
        self,
        num_classes: int,
        strides=(8, 16, 32, 64, 128),
        scales=(0.0, 64.0, 128.0, 256.0, 512.0, 1e10),
        center_sampling: bool = True,
        center_sample_radius: float = 1.5,
        cls_weight: float = 1.0,
        reg_weight: float = 1.0,
        center_weight: float = 1.0,
        giou_weight: Optional[float] = None,
        l1_weight: Optional[float] = None,
        weight: float = 1.0,
    ):
        super().__init__(weight)
        self.num_classes = num_classes
        self.strides = list(strides)
        self.assigner = FCOSAssigner(
            num_classes,
            strides=strides,
            scales=scales,
            center_sampling=center_sampling,
            center_sample_radius=center_sample_radius,
        )
        self.cls_weight = float(cls_weight)
        self.reg_weight = float(reg_weight)
        self.center_weight = float(center_weight)
        self.giou_weight, self.l1_weight = _resolve_reg_weights(giou_weight, l1_weight)
        self.focal = SigmoidFocalLoss()
        self.giou = GIoULoss()

    def _locations(self, h: int, w: int, stride: int, device):
        ys = (torch.arange(h, device=device) + 0.5) * stride
        xs = (torch.arange(w, device=device) + 0.5) * stride
        cx, cy = torch.meshgrid(xs, ys, indexing="xy")
        return torch.stack([cx.reshape(-1), cy.reshape(-1)], dim=1)

    def forward(
        self,
        preds,
        batch,
        image_hw=None,
        device=None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """FCOS 损失：类别 + centerness + 框回归。"""
        if device is None:
            device = preds["cls"][0].device
        if image_hw is None:
            raise ValueError("FCOSDetectionLoss requires image_hw=(H, W)")

        cls_outs, reg_outs, center_outs = preds["cls"], preds["reg"], preds["center"]
        feature_shapes = [(o.shape[2], o.shape[3]) for o in cls_outs]
        total_cls = torch.tensor(0.0, device=device)
        total_reg = torch.tensor(0.0, device=device)
        total_center = torch.tensor(0.0, device=device)
        num_pos = 0
        num_cls_terms = 0

        for b in range(len(batch["boxes"])):
            boxes = batch["boxes"][b].to(device).float()
            labels_gt = batch["labels"][b].to(device).long()
            assigned = self.assigner.assign(feature_shapes, boxes, labels_gt, image_hw)

            for lvl, stride in enumerate(self.strides):
                cls_l = cls_outs[lvl][b]
                reg_l = reg_outs[lvl][b]
                cen_l = center_outs[lvl][b]

                cls_flat = cls_l.reshape(self.num_classes, -1).t()
                reg_flat = reg_l.reshape(4, -1).t()
                cen_flat = cen_l.reshape(-1)

                lbl, box_t, reg_t, cnt_t = assigned[lvl]
                cls_target = torch.zeros_like(cls_flat)
                pos = lbl > 0
                if pos.any():
                    cls_target[pos, lbl[pos] - 1] = 1.0

                total_cls = total_cls + self.focal(cls_flat, cls_target)
                num_cls_terms += 1

                if pos.any():
                    n_pos = int(pos.sum())
                    num_pos += n_pos
                    locs = self._locations(cls_l.shape[1], cls_l.shape[2], stride, device)
                    pred_ltrb = torch.exp(reg_flat[pos].clamp(min=-8, max=8)) * stride
                    pred_boxes = torch.stack(
                        [
                            locs[pos, 0] - pred_ltrb[:, 0],
                            locs[pos, 1] - pred_ltrb[:, 1],
                            locs[pos, 0] + pred_ltrb[:, 2],
                            locs[pos, 1] + pred_ltrb[:, 3],
                        ],
                        dim=1,
                    )
                    # 各分量先乘回正样本数还原成"和"，循环结束后统一除以总正样本数，
                    # 使回归/中心度损失成为**跨正样本的真实均值**，
                    # 不再随 batch size 与层数漂移（ADR-0009 的 D7）。
                    if self.giou_weight > 0.0:
                        total_reg = (
                            total_reg + self.giou_weight * self.giou(pred_boxes, box_t[pos]) * n_pos
                        )
                    if self.l1_weight > 0.0:
                        total_reg = (
                            total_reg
                            + self.l1_weight * F.l1_loss(reg_flat[pos], reg_t[pos]) * n_pos
                        )
                    total_center = (
                        total_center
                        + F.binary_cross_entropy_with_logits(cen_flat[pos], cnt_t[pos]) * n_pos
                    )

        # 归一化：cls 取所有 (图, 层) 项的均值；reg / center 取所有正样本的均值。
        # 空目标时 num_pos == 0，分子也是 0，max(...,1) 保证不产生 NaN。
        total_cls = total_cls / max(num_cls_terms, 1)
        total_reg = total_reg / max(num_pos, 1)
        total_center = total_center / max(num_pos, 1)

        total = (
            self.cls_weight * total_cls
            + self.reg_weight * total_reg
            + self.center_weight * total_center
        )
        return {
            "loss": total,
            "cls_loss": total_cls,
            "reg_loss": total_reg,
            "center_loss": total_center,
            "num_pos": torch.tensor(num_pos, dtype=torch.float32, device=device),
        }


@LOSSES.register()
@LOSSES.register(name="retinanet_detection")
class RetinaNetLoss(BaseLoss):
    """RetinaNet 检测损失：SigmoidFocal(cls) + SmoothL1(reg)。

    Args:
        assigner: 'max_iou'（默认）或 'atss'。
    """

    def __init__(
        self,
        num_classes: int,
        strides=(8, 16, 32, 64, 128),
        base_sizes=(32, 64, 128, 256, 512),
        assigner: str = "max_iou",
        pos_iou_thr: float = 0.5,
        neg_iou_thr: float = 0.4,
        topk: int = 9,
        cls_weight: float = 1.0,
        reg_weight: float = 1.0,
        weight: float = 1.0,
    ):
        super().__init__(weight)
        self.num_classes = num_classes
        self.strides = list(strides)
        self.anchor_gen = AnchorGenerator(strides=strides, base_sizes=base_sizes)
        if assigner == "max_iou":
            self.assigner = MaxIoUAssigner(num_classes, pos_iou_thr, neg_iou_thr)
            self._atss = False
        elif assigner == "atss":
            self.assigner = ATSSAssigner(
                num_classes, num_anchors=self.anchor_gen.num_anchors, topk=topk
            )
            self._atss = True
        else:
            raise ValueError(f"未知 assigner: {assigner!r}（可选 max_iou / atss）")
        self.cls_weight = float(cls_weight)
        self.reg_weight = float(reg_weight)
        self.focal = SigmoidFocalLoss()

    def forward(
        self, preds, batch, image_hw=None, device=None, **kwargs
    ) -> Dict[str, torch.Tensor]:
        """RetinaNet 损失：focal 分类 + L1 框回归。"""
        if device is None:
            device = preds["cls"][0].device
        if image_hw is None:
            raise ValueError("RetinaNetLoss requires image_hw=(H, W)")

        cls_outs, reg_outs = preds["cls"], preds["reg"]
        anchors_per_level = self.anchor_gen.grid_anchors(cls_outs)
        anchors_flat = torch.cat(anchors_per_level, dim=0)
        total_cls = torch.tensor(0.0, device=device)
        total_reg = torch.tensor(0.0, device=device)
        num_pos = 0
        num_cls_terms = 0

        for b in range(len(batch["boxes"])):
            boxes = batch["boxes"][b].to(device).float()
            labels_gt = batch["labels"][b].to(device).long()
            if self._atss:
                labels, bbox_t = self.assigner.assign(
                    anchors_per_level, boxes, labels_gt, self.strides, image_hw
                )
            else:
                labels, bbox_t = self.assigner.assign(anchors_flat, boxes, labels_gt, image_hw)

            for lvl in range(len(self.strides)):
                A = self.anchor_gen.num_anchors
                cls_l = cls_outs[lvl][b]
                reg_l = reg_outs[lvl][b]
                _, h, w = cls_l.shape
                n_loc = h * w

                cls_flat = (
                    cls_l.reshape(A, self.num_classes, h, w)
                    .permute(2, 3, 0, 1)
                    .reshape(-1, self.num_classes)
                )
                reg_flat = reg_l.reshape(A, 4, h, w).permute(2, 3, 0, 1).reshape(-1, 4)

                start = sum(a.shape[0] for a in anchors_per_level[:lvl])
                end = start + n_loc * A
                lbl = labels[start:end]
                anchors_l = anchors_per_level[lvl]

                cls_target = torch.zeros_like(cls_flat)
                pos = lbl > 0
                if pos.any():
                    cls_target[pos, lbl[pos] - 1] = 1.0
                    delta_t = bbox2delta(anchors_l[pos], bbox_t[start:end][pos])
                    n_pos = int(pos.sum())
                    total_reg = total_reg + F.smooth_l1_loss(reg_flat[pos], delta_t) * n_pos
                    num_pos += n_pos

                total_cls = total_cls + self.focal(cls_flat, cls_target)
                num_cls_terms += 1

        # 归一化：cls 取所有 (图, 层) 项的均值；reg 取所有正样本的均值。
        # 此前二者都是"逐项均值的累加"，使 loss 与 batch_size × 层数成正比 ——
        # 等效学习率随 batch size 漂移，val_loss 在 batch 之间也不可比
        # （FCOS / YOLO 在 D7 已按同一口径修正）。
        total_cls = total_cls / max(num_cls_terms, 1)
        total_reg = total_reg / max(num_pos, 1)

        total = self.cls_weight * total_cls + self.reg_weight * total_reg
        return {
            "loss": total,
            "cls_loss": total_cls,
            "reg_loss": total_reg,
            "num_pos": torch.tensor(num_pos, dtype=torch.float32, device=device),
        }


@LOSSES.register()
@LOSSES.register(name="yolo_detection")
class YOLOLoss(BaseLoss):
    """YOLOv8 风格损失：SigmoidFocal(cls) + GIoU/L1(reg)，TaskAlignedAssigner 分配。"""

    def __init__(
        self,
        num_classes: int,
        strides=(8, 16, 32),
        topk: int = 13,
        cls_weight: float = 1.0,
        reg_weight: float = 1.0,
        giou_weight: Optional[float] = None,
        l1_weight: Optional[float] = None,
        weight: float = 1.0,
    ):
        super().__init__(weight)
        self.num_classes = num_classes
        self.strides = list(strides)
        self.assigner = TaskAlignedAssigner(num_classes, topk=topk)
        self.cls_weight = float(cls_weight)
        self.reg_weight = float(reg_weight)
        self.giou_weight, self.l1_weight = _resolve_reg_weights(giou_weight, l1_weight)
        self.focal = SigmoidFocalLoss()
        self.giou = GIoULoss()

    def _locations(self, h, w, stride, device):
        ys = (torch.arange(h, device=device) + 0.5) * stride
        xs = (torch.arange(w, device=device) + 0.5) * stride
        cx, cy = torch.meshgrid(xs, ys, indexing="xy")
        return torch.stack([cx.reshape(-1), cy.reshape(-1)], dim=1)

    def forward(
        self, preds, batch, image_hw=None, device=None, **kwargs
    ) -> Dict[str, torch.Tensor]:
        """YOLO 损失：BCE 类别 + 框回归（TaskAlignedAssigner 匹配）。"""
        if device is None:
            device = preds["cls"][0].device
        if image_hw is None:
            raise ValueError("YOLOLoss requires image_hw=(H, W)")

        cls_outs, reg_outs = preds["cls"], preds["reg"]
        total_cls = torch.tensor(0.0, device=device)
        total_reg = torch.tensor(0.0, device=device)
        num_pos = 0
        num_cls_terms = 0

        for b in range(len(batch["boxes"])):
            boxes = batch["boxes"][b].to(device).float()
            labels_gt = batch["labels"][b].to(device).long()

            pred_boxes_l, pred_scores_l, centers_l = [], [], []
            for lvl, stride in enumerate(self.strides):
                cls_l = cls_outs[lvl][b]
                reg_l = reg_outs[lvl][b]
                c, h, w = cls_l.shape
                locs = self._locations(h, w, stride, device)
                centers_l.append(locs)
                ltrb = reg_l.reshape(4, -1).t() * stride
                pred_boxes = torch.stack(
                    [
                        locs[:, 0] - ltrb[:, 0],
                        locs[:, 1] - ltrb[:, 1],
                        locs[:, 0] + ltrb[:, 2],
                        locs[:, 1] + ltrb[:, 3],
                    ],
                    dim=1,
                )
                pred_boxes_l.append(pred_boxes)
                pred_scores_l.append(cls_l.reshape(c, -1).t())

            labels_l, bbox_t_l = self.assigner.assign(
                pred_boxes_l, pred_scores_l, centers_l, self.strides, boxes, labels_gt
            )

            for lvl, stride in enumerate(self.strides):
                cls_flat = cls_outs[lvl][b].reshape(self.num_classes, -1).t()
                reg_flat = reg_outs[lvl][b].reshape(4, -1).t()
                lbl = labels_l[lvl]
                box_t = bbox_t_l[lvl]

                cls_target = torch.zeros_like(cls_flat)
                pos = lbl > 0
                if pos.any():
                    cls_target[pos, lbl[pos] - 1] = 1.0
                total_cls = total_cls + self.focal(cls_flat, cls_target)
                num_cls_terms += 1

                if pos.any():
                    n_pos = int(pos.sum())
                    num_pos += n_pos
                    locs = centers_l[lvl][pos]
                    ltrb_t = torch.stack(
                        [
                            locs[:, 0] - box_t[pos, 0],
                            locs[:, 1] - box_t[pos, 1],
                            box_t[pos, 2] - locs[:, 0],
                            box_t[pos, 3] - locs[:, 1],
                        ],
                        dim=1,
                    ).clamp(min=0)
                    pred_boxes = pred_boxes_l[lvl][pos]
                    # 同 FCOS：先乘回正样本数还原成"和"，循环末尾统一除以总正样本数，
                    # 使回归损失成为跨正样本的真实均值，不随 batch size / 层数漂移（D7）。
                    if self.giou_weight > 0.0:
                        total_reg = (
                            total_reg + self.giou_weight * self.giou(pred_boxes, box_t[pos]) * n_pos
                        )
                    if self.l1_weight > 0.0:
                        total_reg = (
                            total_reg
                            + self.l1_weight * F.l1_loss(reg_flat[pos], ltrb_t / stride) * n_pos
                        )

        total_cls = total_cls / max(num_cls_terms, 1)
        total_reg = total_reg / max(num_pos, 1)

        total = self.cls_weight * total_cls + self.reg_weight * total_reg
        return {
            "loss": total,
            "cls_loss": total_cls,
            "reg_loss": total_reg,
            "num_pos": torch.tensor(num_pos, dtype=torch.float32, device=device),
        }


@LOSSES.register()
@LOSSES.register(name="detr_detection")
class DETRLoss(BaseLoss):
    """DETR set-based 损失：匈牙利匹配 + CE(cls) + L1 + GIoU(box)。

    每张图独立匹配/求均值后，对 batch 图像数取均值（``BUG-015``）；``loss`` 与各子项
    同一归一化口径，不随 batch size 线性增长。
    """

    def __init__(
        self,
        num_classes: int,
        cost_class: float = 1.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        cls_weight: float = 1.0,
        bbox_weight: float = 5.0,
        giou_weight: float = 2.0,
        weight: float = 1.0,
    ):
        super().__init__(weight)
        self.num_classes = num_classes
        self.matcher = HungarianMatcher(cost_class, cost_bbox, cost_giou)
        self.cls_weight = float(cls_weight)
        self.bbox_weight = float(bbox_weight)
        self.giou_weight = float(giou_weight)
        self.giou = GIoULoss()

    @staticmethod
    def _xywh_norm_to_px(boxes, img_w, img_h):
        x, y, w, h = boxes.unbind(dim=-1)
        x1 = (x - w / 2) * img_w
        y1 = (y - h / 2) * img_h
        x2 = (x + w / 2) * img_w
        y2 = (y + h / 2) * img_h
        return torch.stack([x1, y1, x2, y2], dim=-1)

    @staticmethod
    def _px_to_xywh_norm(boxes, img_w, img_h):
        x1, y1, x2, y2 = boxes.unbind(dim=-1)
        cx = ((x1 + x2) / 2) / img_w
        cy = ((y1 + y2) / 2) / img_h
        w = (x2 - x1) / img_w
        h = (y2 - y1) / img_h
        return torch.stack([cx, cy, w, h], dim=-1)

    def forward(
        self, preds, batch, image_hw=None, device=None, **kwargs
    ) -> Dict[str, torch.Tensor]:
        """DETR set 损失：匈牙利匹配 + CE + L1 + GIoU。"""
        if device is None:
            device = preds["logits"].device
        if image_hw is None:
            raise ValueError("DETRLoss requires image_hw=(H, W)")
        img_h, img_w = image_hw
        logits, boxes = preds["logits"], preds["boxes"]

        total_cls = torch.tensor(0.0, device=device)
        total_l1 = torch.tensor(0.0, device=device)
        total_giou = torch.tensor(0.0, device=device)

        for b in range(len(batch["boxes"])):
            gt_boxes = batch["boxes"][b].to(device).float()
            gt_labels = batch["labels"][b].to(device).long()
            pred_logits = logits[b]
            pred_boxes = boxes[b]
            q = pred_logits.shape[0]

            if gt_boxes.numel() > 0:
                pred_idx, gt_idx = self.matcher(
                    pred_logits,
                    pred_boxes,
                    self._px_to_xywh_norm(gt_boxes, img_w, img_h),
                    gt_labels,
                )
            else:
                pred_idx = gt_idx = torch.empty((0,), dtype=torch.long, device=device)

            targets = torch.full((q,), self.num_classes, dtype=torch.long, device=device)
            if gt_idx.numel() > 0:
                targets[pred_idx] = gt_labels[gt_idx]
            total_cls = total_cls + F.cross_entropy(pred_logits, targets)

            if gt_idx.numel() > 0:
                pb = pred_boxes[pred_idx]
                gb = self._px_to_xywh_norm(gt_boxes, img_w, img_h)[gt_idx]
                total_l1 = total_l1 + F.l1_loss(pb, gb)
                pb_px = self._xywh_norm_to_px(pb, img_w, img_h)
                total_giou = total_giou + self.giou(pb_px, gt_boxes[gt_idx])

        # 逐图 CE / L1 / GIoU 已各自在本图内取均值，再对图像数取均值（`BUG-015`）：
        # 旧实现直接累加 → loss 与 batch size 成正比。
        num_images = len(batch["boxes"])
        total_cls = _batch_mean(total_cls, num_images)
        total_l1 = _batch_mean(total_l1, num_images)
        total_giou = _batch_mean(total_giou, num_images)

        total = (
            self.cls_weight * total_cls
            + self.bbox_weight * total_l1
            + self.giou_weight * total_giou
        )
        return {
            "loss": total,
            "cls_loss": total_cls,
            "l1_loss": total_l1,
            "giou_loss": total_giou,
        }


@LOSSES.register()
@LOSSES.register(name="yolo_v10_detection")
class OneToOneYOLOLoss(BaseLoss):
    """YOLOv10 风格 one-to-one 损失：每个 GT 只匹配一个最高质量预测（cls_score * IoU），
    推理无需 NMS。分类用 BCE（软目标），框回归用 GIoU。"""

    def __init__(
        self,
        num_classes: int,
        strides=(8, 16, 32),
        cls_weight: float = 1.0,
        reg_weight: float = 1.0,
        weight: float = 1.0,
    ):
        super().__init__(weight)
        self.num_classes = num_classes
        self.strides = list(strides)
        self.cls_weight = float(cls_weight)
        self.reg_weight = float(reg_weight)
        self.giou = GIoULoss()

    def _locations(self, h, w, stride, device):
        ys = (torch.arange(h, device=device) + 0.5) * stride
        xs = (torch.arange(w, device=device) + 0.5) * stride
        cx, cy = torch.meshgrid(xs, ys, indexing="xy")
        return torch.stack([cx.reshape(-1), cy.reshape(-1)], dim=1)

    def forward(self, preds, batch, image_hw=None, device=None, **kwargs) -> dict:
        """YOLOv10 one-to-one 损失：每 GT 仅匹配一个最高质量预测。"""
        if device is None:
            device = preds["cls"][0].device
        cls_outs, reg_outs = preds["cls"], preds["reg"]
        total_cls = torch.tensor(0.0, device=device)
        total_reg = torch.tensor(0.0, device=device)

        for b in range(len(batch["boxes"])):
            gt_boxes = batch["boxes"][b].to(device).float()
            gt_labels = batch["labels"][b].to(device).long()
            if gt_boxes.numel() == 0:
                continue
            pred_boxes_all, pred_scores_all, centers_all = [], [], []
            for lvl, stride in enumerate(self.strides):
                cls_l = cls_outs[lvl][b]
                reg_l = reg_outs[lvl][b]
                c, h, w = cls_l.shape
                locs = self._locations(h, w, stride, device)
                centers_all.append(locs)
                ltrb = reg_l.reshape(4, -1).t() * stride
                pred_boxes = torch.stack(
                    [
                        locs[:, 0] - ltrb[:, 0],
                        locs[:, 1] - ltrb[:, 1],
                        locs[:, 0] + ltrb[:, 2],
                        locs[:, 1] + ltrb[:, 3],
                    ],
                    dim=1,
                )
                pred_boxes_all.append(pred_boxes)
                pred_scores_all.append(cls_l.reshape(c, -1).t())
            pred_boxes_all = torch.cat(pred_boxes_all, dim=0)  # (N, 4)
            pred_scores_all = torch.cat(pred_scores_all, dim=0)  # (N, C)

            iou_matrix = box_iou(pred_boxes_all, gt_boxes)  # (N, M)
            cls_score = pred_scores_all.sigmoid()[:, gt_labels]  # (N, M)
            quality = cls_score * iou_matrix

            N, M = quality.shape
            cls_target = torch.zeros(N, self.num_classes, device=device)
            box_target = torch.zeros(N, 4, device=device)
            pos_mask = torch.zeros(N, dtype=torch.bool, device=device)
            matched_gt = torch.zeros(M, dtype=torch.bool, device=device)
            cand = quality.clone()
            for _ in range(min(N, M)):
                if not cand.any():
                    break
                flat = cand.argmax()
                p, g = flat // M, flat % M
                if quality[p, g] <= 0:
                    break
                cls_target[p, gt_labels[g]] = 1.0
                box_target[p] = gt_boxes[g]
                pos_mask[p] = True
                matched_gt[g] = True
                cand[:, g] = -1.0
                cand[p, :] = -1.0  # 每个预测只用一个 GT

            total_cls = (
                total_cls
                + F.binary_cross_entropy_with_logits(pred_scores_all, cls_target, reduction="none")
                .sum(dim=1)
                .mean()
            )
            if pos_mask.any():
                total_reg = (
                    total_reg + self.giou(pred_boxes_all[pos_mask], box_target[pos_mask]).mean()
                )

        # 逐图 BCE / GIoU 已在本图内取均值，再对图像数取均值（`BUG-015`）。
        num_images = len(batch["boxes"])
        total_cls = _batch_mean(total_cls, num_images)
        total_reg = _batch_mean(total_reg, num_images)
        total = self.cls_weight * total_cls + self.reg_weight * total_reg
        return {"loss": total, "cls_loss": total_cls, "giou_loss": total_reg}


@LOSSES.register()
@LOSSES.register(name="centernet_detection")
class CenterNetLoss(BaseLoss):
    """CenterNet 损失：penalty-reduced Focal（热图）+ L1（宽高 / 偏移，仅中心点）。

    公式按官方 CenterNet（``CenterNetFocalLoss`` / ``RegLoss``）：

    - 负样本 focal 权重为 ``(1-hm)^4``（旧实现多乘一个 ``(1-hm)`` → ``(1-hm)^5``，
      对应 `BUG-019` 的根因）；
    - 热图 focal 按该图正样本数 ``num_pos`` 归一化（不是全图 mean）；
    - ``wh`` / ``offset`` 的 L1 只统计正中心、按该图正样本元素取均值；
    - 每张图归一化后再对 batch 图像数取均值（`BUG-015`），保证 loss 不随 batch size
      线性增长；某图无正样本时该图贡献 0（不产生 NaN），整批无正样本时 loss=0
      且保持计算图连通（空 GT 是合法输入）。
    """

    def __init__(
        self,
        num_classes: int,
        stride: int = 4,
        hm_weight: float = 1.0,
        wh_weight: float = 0.1,
        offset_weight: float = 1.0,
        weight: float = 1.0,
    ):
        super().__init__(weight)
        self.num_classes = num_classes
        self.stride = int(stride)
        self.hm_weight = float(hm_weight)
        self.wh_weight = float(wh_weight)
        self.offset_weight = float(offset_weight)

    def _build_targets(self, boxes, labels, H, W, device):
        hm = torch.zeros((self.num_classes, H, W), device=device)
        wh = torch.zeros((2, H, W), device=device)
        offset = torch.zeros((2, H, W), device=device)
        reg_mask = torch.zeros((H, W), dtype=torch.bool, device=device)
        for box, lb in zip(boxes, labels):
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2
            bw = (box[2] - box[0]).clamp(min=1.0)
            bh = (box[3] - box[1]).clamp(min=1.0)
            cx_s, cy_s = cx / self.stride, cy / self.stride
            ix, iy = int(cx_s), int(cy_s)
            if not (0 <= ix < W and 0 <= iy < H):
                continue
            radius = max(1, int(max(bw, bh) / self.stride / 6.0))
            sigma = radius / 3.0
            y0, y1 = max(0, iy - radius), min(H - 1, iy + radius)
            x0, x1 = max(0, ix - radius), min(W - 1, ix + radius)
            ys = torch.arange(y0, y1 + 1, device=device).float()
            xs = torch.arange(x0, x1 + 1, device=device).float()
            gy = torch.exp(-((ys - cy_s) ** 2) / (2 * sigma * sigma))
            gx = torch.exp(-((xs - cx_s) ** 2) / (2 * sigma * sigma))
            gauss = torch.outer(gy, gx)  # (y_range, x_range)
            hm[lb, y0 : y1 + 1, x0 : x1 + 1] = torch.maximum(
                hm[lb, y0 : y1 + 1, x0 : x1 + 1], gauss
            )
            hm[lb, iy, ix] = 1.0
            wh[:, iy, ix] = torch.tensor([bw, bh], device=device)
            offset[:, iy, ix] = torch.tensor([cx_s - ix, cy_s - iy], device=device)
            reg_mask[iy, ix] = True
        return hm, wh, offset, reg_mask

    def forward(self, preds, batch, image_hw=None, device=None, **kwargs) -> dict:
        """CenterNet 损失：热图 focal + 宽高 L1 + 偏移 L1。"""
        if device is None:
            device = preds["heatmap"].device
        hm_pred = preds["heatmap"]
        wh_pred = preds["wh"]
        off_pred = preds["offset"]
        B, C, H, W = hm_pred.shape
        num_images = len(batch["boxes"])
        total_hm = torch.tensor(0.0, device=device)
        total_wh = torch.tensor(0.0, device=device)
        total_off = torch.tensor(0.0, device=device)
        has_positive = False

        for b in range(num_images):
            boxes = batch["boxes"][b].to(device).float()
            labels = batch["labels"][b].to(device).long()
            hm_t, wh_t, off_t, reg_mask = self._build_targets(boxes, labels, H, W, device)

            # 先升到 fp32 再 sigmoid/clamp：fp16 的 sigmoid 在 logit ≥ 8.32 时饱和到
            # 恰好 1.0，而 fp16 里 1-1e-4 也舍入为 1.0，clamp 上界失效 → (1-pred).log() = -inf。
            pred = hm_pred[b].float().sigmoid().clamp(1e-4, 1 - 1e-4)
            pos = hm_t.eq(1).float()
            # 官方 focal：负项权重 = (1-hm)^4（高斯峰值附近权重更小），不是 (1-hm)^5。
            neg_weight = (1.0 - hm_t) ** 4
            pos_loss = pos * (1 - pred) ** 2 * pred.log()
            neg_loss = neg_weight * pred**2 * (1 - pred).log()
            num_pos = int(pos.sum().item())
            if num_pos > 0:
                has_positive = True
                # 按该图正样本数归一化（官方 sum/num_pos）：前景极稀疏时不被全图 mean 稀释。
                total_hm = total_hm + -(pos_loss + neg_loss).sum() / num_pos
            # num_pos == 0：该图没有前景中心，热图 focal 缺少归一化分母，贡献 0（不产生 NaN）。

            if reg_mask.any():
                # RegLoss 口径：sum(L1) / num_pos 正样本元素数 == F.l1_loss 的逐元素均值。
                total_wh = total_wh + F.l1_loss(wh_pred[b][:, reg_mask], wh_t[:, reg_mask])
                total_off = total_off + F.l1_loss(off_pred[b][:, reg_mask], off_t[:, reg_mask])

        if not has_positive:
            # 整批（或空 batch）无正样本：loss 恒为 0，但必须保持计算图连通以便 backward
            # （否则 head 的 wh/off 参数在该 batch 上完全无梯度，DDP 下会触发未使用参数）。
            zero = 0.0
            total_hm = total_hm + hm_pred.float().sum() * zero
            total_wh = total_wh + wh_pred.float().sum() * zero
            total_off = total_off + off_pred.float().sum() * zero

        # 逐图已按 num_pos 归一化，再对 batch 图像数取均值（`BUG-015`）。
        total_hm = _batch_mean(total_hm, num_images)
        total_wh = _batch_mean(total_wh, num_images)
        total_off = _batch_mean(total_off, num_images)
        total = (
            self.hm_weight * total_hm + self.wh_weight * total_wh + self.offset_weight * total_off
        )
        return {
            "loss": total,
            "hm_loss": total_hm,
            "wh_loss": total_wh,
            "offset_loss": total_off,
        }


@LOSSES.register()
@LOSSES.register(name="yolo_v9_detection")
class YOLOv9Loss(BaseLoss):
    """YOLOv9-lite 损失：主头 YOLOLoss + PGI 辅助头损失（aux_weight 加权，仅训练）。

    ``aux_strides`` 是 PGI 辅助头监督用的真实特征 stride，必须与检测器
    ``YOLOv9Detector.aux_strides`` 一致；``tools/train.py`` 在装配期校验
    （`BUG-011`），不一致直接抛 ``ConfigError``，防止辅助监督位置再次错位。
    """

    def __init__(
        self,
        num_classes: int,
        strides=(8, 16, 32),
        aux_strides=(4, 8),
        aux_weight: float = 0.25,
        topk: int = 13,
        weight: float = 1.0,
    ):
        super().__init__(weight)
        self.strides = list(strides)
        #: PGI 辅助头作用特征层的 stride（供训练入口与检测器 aux_strides 对齐校验）
        self.aux_strides = list(aux_strides)
        self.main = YOLOLoss(num_classes=num_classes, strides=strides, topk=topk)
        self.aux = YOLOLoss(num_classes=num_classes, strides=aux_strides, topk=topk)
        self.aux_weight = float(aux_weight)

    def forward(self, preds, batch, image_hw=None, device=None, **kwargs) -> dict:
        """YOLOv9 损失：主/辅头辅助监督 + 框回归。"""
        main_out = self.main(
            {"cls": preds["cls"], "reg": preds["reg"]},
            batch,
            image_hw=image_hw,
            device=device,
        )
        if preds.get("aux_cls") is not None:
            aux_out = self.aux(
                {"cls": preds["aux_cls"], "reg": preds["aux_reg"]},
                batch,
                image_hw=image_hw,
                device=device,
            )
            main_out["loss"] = main_out["loss"] + self.aux_weight * aux_out["loss"]
            main_out["aux_cls_loss"] = aux_out["cls_loss"]
            main_out["aux_reg_loss"] = aux_out["reg_loss"]
        return main_out


@LOSSES.register()
@LOSSES.register(name="dino_detection")
class DINOLoss(BaseLoss):
    """DINO-lite 损失：主头 DETRLoss + 去噪分支损失（对比去噪：正样本参与分类+框回归，负样本仅分类）。

    look-forward-twice（lft=True，默认）：主分支匈牙利匹配基于最后一层预测；各解码器层
    的框回归损失使用「下一层」的细化框（最后一层用自身），使中间层获得一步前瞻监督。
    需要模型输出 ``intermediate_boxes``（逐层累积框），否则自动回退为单层 DETRLoss。
    """

    def __init__(
        self,
        num_classes: int,
        cost_class: float = 1.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        dn_weight: float = 1.0,
        lft: bool = True,
        layer_weights=None,
        weight: float = 1.0,
    ):
        super().__init__(weight)
        self.num_classes = num_classes
        self.main = DETRLoss(
            num_classes, cost_class=cost_class, cost_bbox=cost_bbox, cost_giou=cost_giou
        )
        self.dn_weight = float(dn_weight)
        self.lft = bool(lft)
        self.layer_weights = (
            [float(w) for w in layer_weights] if layer_weights is not None else None
        )

    def forward(self, preds, batch, image_hw=None, device=None, **kwargs) -> dict:
        """DINO 损失：主头（look-forward-twice）+ 去噪分支。"""
        if device is None:
            device = preds["logits"].device
        intermediate = preds.get("intermediate_boxes")
        if self.lft and intermediate is not None and len(intermediate) > 1:
            main_out = self._main_lft(preds, batch, image_hw, device, intermediate)
        else:
            main_out = self.main(preds, batch, image_hw=image_hw, device=device)
        if "dn_logits" not in preds:
            return main_out
        dn_logits = preds["dn_logits"]
        dn_boxes = preds["dn_boxes"]
        cls_t = preds["dn_cls_target"]
        box_t = preds["dn_box_target"]
        pos = preds["dn_positive_mask"]
        valid = preds["dn_valid"]
        img_h, img_w = image_hw
        B, N, _ = dn_logits.shape
        total_cls = torch.tensor(0.0, device=device)
        total_l1 = torch.tensor(0.0, device=device)
        total_giou = torch.tensor(0.0, device=device)
        for b in range(B):
            keep = valid[b]
            if not keep.any():
                continue
            logits = dn_logits[b][keep]
            targets = cls_t[b][keep]
            total_cls = total_cls + F.cross_entropy(logits, targets)
            p_mask = pos[b][keep]
            if p_mask.any():
                pb = dn_boxes[b][keep][p_mask]
                gb = box_t[b][keep][p_mask]
                # 归一化框 -> 像素。去噪分支的框与主分支同为 **cxcywh**（见
                # layers/detr_denoising.py 的 "归一化框 cxcywh" 与 dino.py 的
                # (dn_box_t + dn_delta).sigmoid()），必须复用主分支的 _xywh_norm_to_px。
                # 旧写法 x1 = x*W、x2 = (x+w)*W 把中心当左上角，框位置随自身尺寸偏移，
                # 使 DN 分支的 GIoU 不再平移不变。
                pb_px = self.main._xywh_norm_to_px(pb, img_w, img_h)
                gb_px = self.main._xywh_norm_to_px(gb, img_w, img_h)
                total_l1 = total_l1 + F.l1_loss(pb, gb)
                total_giou = total_giou + GIoULoss()(pb_px, gb_px)
        # 去噪分支同样逐图累加，必须与主分支一样按 batch 图像数取均值（`BUG-015`）。
        total_cls = _batch_mean(total_cls, B)
        total_l1 = _batch_mean(total_l1, B)
        total_giou = _batch_mean(total_giou, B)
        # 三个分量都用主分支的权重：旧写法 giou 项漏乘 giou_weight（主分支默认 2.0），
        # 使去噪分支的 GIoU 与主分支不同权，dn_weight 的实际含义被扭曲。
        dn_loss = (
            self.main.cls_weight * total_cls
            + self.main.bbox_weight * total_l1
            + self.main.giou_weight * total_giou
        )
        main_out["loss"] = main_out["loss"] + self.dn_weight * dn_loss
        main_out["dn_cls_loss"] = total_cls
        main_out["dn_l1_loss"] = total_l1
        return main_out

    def _main_lft(self, preds, batch, image_hw, device, intermediate) -> dict:
        """look-forward-twice 主分支：匹配基于最后一层，各层框损失用下一层细化框。"""
        img_h, img_w = image_hw
        logits, last_boxes = preds["logits"], preds["boxes"]
        num_layers = len(intermediate)
        weights = self.layer_weights or [1.0] * num_layers
        if len(weights) != num_layers:
            raise ValueError(f"layer_weights 长度 {len(weights)} 与解码器层数 {num_layers} 不一致")

        total_cls = torch.tensor(0.0, device=device)
        total_l1 = torch.tensor(0.0, device=device)
        total_giou = torch.tensor(0.0, device=device)

        for b in range(len(batch["boxes"])):
            gt_boxes = batch["boxes"][b].to(device).float()
            gt_labels = batch["labels"][b].to(device).long()
            pred_logits, pred_boxes = logits[b], last_boxes[b]
            q = pred_logits.shape[0]

            if gt_boxes.numel() > 0:
                pred_idx, gt_idx = self.main.matcher(
                    pred_logits,
                    pred_boxes,
                    self.main._px_to_xywh_norm(gt_boxes, img_w, img_h),
                    gt_labels,
                )
            else:
                pred_idx = gt_idx = torch.empty((0,), dtype=torch.long, device=device)

            targets = torch.full((q,), self.num_classes, dtype=torch.long, device=device)
            if gt_idx.numel() > 0:
                targets[pred_idx] = gt_labels[gt_idx]
            total_cls = total_cls + F.cross_entropy(pred_logits, targets)

            if gt_idx.numel() > 0:
                gb_norm = self.main._px_to_xywh_norm(gt_boxes, img_w, img_h)[gt_idx]
                gt_px = gt_boxes[gt_idx]
                for i, boxes_i in enumerate(intermediate):
                    boxes_use = intermediate[i + 1] if i + 1 < num_layers else boxes_i
                    w = weights[i]
                    pb = boxes_use[b][pred_idx]
                    total_l1 = total_l1 + w * F.l1_loss(pb, gb_norm)
                    pb_px = self.main._xywh_norm_to_px(pb, img_w, img_h)
                    total_giou = total_giou + w * self.main.giou(pb_px, gt_px)

        # 与 DETRLoss 一致：逐图累加后按 batch 图像数取均值（`BUG-015`）。
        num_images = len(batch["boxes"])
        total_cls = _batch_mean(total_cls, num_images)
        total_l1 = _batch_mean(total_l1, num_images)
        total_giou = _batch_mean(total_giou, num_images)
        total = (
            self.main.cls_weight * total_cls
            + self.main.bbox_weight * total_l1
            + self.main.giou_weight * total_giou
        )
        return {
            "loss": total,
            "cls_loss": total_cls,
            "l1_loss": total_l1,
            "giou_loss": total_giou,
        }


__all__ = [
    "ObjectnessLoss",
    "GridDetectionLoss",
    "SigmoidFocalLoss",
    "FCOSDetectionLoss",
    "RetinaNetLoss",
    "YOLOLoss",
    "DETRLoss",
    "OneToOneYOLOLoss",
    "CenterNetLoss",
    "YOLOv9Loss",
    "DINOLoss",
]
