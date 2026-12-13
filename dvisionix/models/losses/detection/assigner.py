# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 检测目标分配器（assigner）。
"""检测目标分配器（assigner）。

正负样本匹配逻辑与 Loss 解耦：assigner 只负责把 GT 框分配到网格单元，
产出 objectness / box / class 目标张量；损失组件消费这些目标。
"""

from typing import List, Tuple

import torch


class GridAssigner:
    """中心点网格分配器（配合 GridDetectionModel / GridDetectionLoss 使用）。

    规则：GT 框中心落入的网格单元为正样本；一个单元允许多个 GT（后写覆盖）。
    """

    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes

    def __call__(
        self,
        pred_shape: Tuple[int, int, int, int],
        boxes_list: List[torch.Tensor],
        labels_list: List[torch.Tensor],
        image_hw: Tuple[int, int],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """生成网格目标。

        Returns:
            (obj_target, box_target, cls_target, num_pos)
            - obj_target: (B, GH, GW) float，1 表示正样本
            - box_target: (B, 4, GH, GW) float，归一化 [cx, cy, w, h]
            - cls_target: (B, GH, GW) long，-1 表示负样本
        """
        _, _, grid_h, grid_w = pred_shape
        img_h, img_w = image_hw

        obj_target = torch.zeros((len(boxes_list), grid_h, grid_w), device=device)
        box_target = torch.zeros((len(boxes_list), 4, grid_h, grid_w), device=device)
        cls_target = torch.full(
            (len(boxes_list), grid_h, grid_w), -1, dtype=torch.long, device=device
        )

        num_pos = 0
        for b in range(len(boxes_list)):
            boxes = boxes_list[b].to(device).float()
            labels = labels_list[b].to(device).long()
            for k in range(boxes.shape[0]):
                x1, y1, x2, y2 = boxes[k]
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                bw = (x2 - x1).clamp(min=1e-6)
                bh = (y2 - y1).clamp(min=1e-6)
                gx = int((cx / img_w * grid_w).clamp(0, grid_w - 1).item())
                gy = int((cy / img_h * grid_h).clamp(0, grid_h - 1).item())
                obj_target[b, gy, gx] = 1.0
                box_target[b, 0, gy, gx] = cx / img_w
                box_target[b, 1, gy, gx] = cy / img_h
                box_target[b, 2, gy, gx] = bw / img_w
                box_target[b, 3, gy, gx] = bh / img_h
                cls_target[b, gy, gx] = labels[k]
                num_pos += 1

        return obj_target, box_target, cls_target, num_pos


def _box_iou_matrix(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """两组框的 IoU 矩阵：boxes1 (N,4) x boxes2 (M,4) -> (N,M)。"""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter + 1e-8
    return inter / union


class FCOSAssigner:
    """FCOS 目标分配器（中心采样 + 尺度约束 + 至少一个正样本回退）。

    标签语义：-1 忽略，0 背景，1..num_classes 为类别（class c -> c+1）。

    ``scales`` 是**边长**区间（不是面积）：第 lvl 层只接收
    ``scales[lvl] <= max(gw, gh) < scales[lvl + 1]`` 的 GT（左闭右开）。这与 FCOS 官方
    ``scale_ranges`` 的边长语义等价：默认 ``(0, 64, 128, 256, 512, 1e10)`` 对应官方
    strides ``(8, 16, 32, 64, 128)`` 的 ``[0, 64], [64, 128], [128, 256], [256, 512],
    [512, INF)`` 区间；``configs/detection/fcos_synthetic.yaml`` 的
    ``(0, 32, 64, 128, 256, 1e9)`` 对应 strides ``(4, 8, 16, 32)`` 的官方区间。

    ``min_pos > 0`` 时提供**全局**回退：仅当某个 GT 在**所有层**都没有正样本时，在全部层
    的**框内**且**未被其它 GT 占用**的 anchor 中选距离 GT 中心最近的一个作为正样本
    （回退的 log 距离只对 inside 候选计算，不会出现框外极端负目标，也不会覆盖其它 GT）。
    """

    def __init__(
        self,
        num_classes: int,
        strides=(8, 16, 32, 64, 128),
        scales=(0.0, 64.0, 128.0, 256.0, 512.0, 1e10),
        center_sampling: bool = True,
        center_sample_radius: float = 1.5,
        min_pos: int = 1,
    ):
        self.num_classes = num_classes
        self.strides = list(strides)
        self.scales = list(scales)
        self.center_sampling = center_sampling
        self.center_sample_radius = center_sample_radius
        self.min_pos = min_pos

    @staticmethod
    def _level_centers(h: int, w: int, stride: int, device):
        """某层特征图的 anchor 中心（像素 xy，半像素偏移与 FCOS 官方一致）。"""
        ys = (torch.arange(h, device=device) + 0.5) * stride
        xs = (torch.arange(w, device=device) + 0.5) * stride
        cx, cy = torch.meshgrid(xs, ys, indexing="xy")
        return torch.stack([cx.reshape(-1), cy.reshape(-1)], dim=1)

    def assign(self, feature_shapes, gt_boxes: torch.Tensor, gt_labels: torch.Tensor, image_hw):
        """为单张图生成各层目标。

        Args:
            feature_shapes: 每层 (H, W) 列表。
            gt_boxes: (M, 4) 像素 xyxy。
            gt_labels: (M,) 类别索引。
            image_hw: (H, W) 模型输入尺寸。

        Returns:
            每层 (labels, bbox_targets, reg_targets, centerness)：
            - labels: (N,) long（-1 已被替换为 0 背景）
            - bbox_targets: (N, 4) 像素 xyxy
            - reg_targets: (N, 4) log(距离/stride)
            - centerness: (N,)
        """
        device = gt_boxes.device if gt_boxes.numel() else gt_labels.device
        gt_boxes = gt_boxes.to(device).float()
        gt_labels = gt_labels.to(device).long()
        num_gt = gt_boxes.shape[0]
        centers_by_level = [
            self._level_centers(h, w, self.strides[lvl], device)
            for lvl, (h, w) in enumerate(feature_shapes)
        ]

        results = []
        assigned_by_level = []
        for lvl, (h, w) in enumerate(feature_shapes):
            stride = self.strides[lvl]
            centers = centers_by_level[lvl]
            labels = torch.full((h * w,), -1, dtype=torch.long, device=device)
            bbox_targets = torch.zeros((h * w, 4), device=device)
            reg_targets = torch.zeros((h * w, 4), device=device)
            centerness = torch.zeros((h * w,), device=device)
            # 内部记录每个 anchor 被哪个 GT 占用（类别可能重复，不能用 labels 区分）。
            assigned_gt = torch.full((h * w,), -1, dtype=torch.long, device=device)

            if num_gt == 0:
                labels[:] = 0
                results.append((labels, bbox_targets, reg_targets, centerness))
                assigned_by_level.append(assigned_gt)
                continue

            side_min, side_max = self.scales[lvl], self.scales[lvl + 1]
            for j in range(num_gt):
                x1, y1, x2, y2 = gt_boxes[j].unbind()
                gw, gh = x2 - x1, y2 - y1
                if float(gw) <= 0 or float(gh) <= 0:
                    continue
                # scales 是**边长**语义（与 FCOS 官方 scale_ranges 等价），不是面积。
                side = torch.maximum(gw, gh)
                if not (side_min <= side < side_max):
                    continue

                dist = torch.stack(
                    [
                        centers[:, 0] - x1,
                        centers[:, 1] - y1,
                        x2 - centers[:, 0],
                        y2 - centers[:, 1],
                    ],
                    dim=1,
                )  # (N,4) ltrb 像素距离
                inside = (dist > 0).all(dim=1)

                if self.center_sampling:
                    radius = self.center_sample_radius * stride
                    gcx, gcy = (x1 + x2) / 2, (y1 + y2) / 2
                    center_ok = (
                        (centers[:, 0] >= gcx - radius)
                        & (centers[:, 0] <= gcx + radius)
                        & (centers[:, 1] >= gcy - radius)
                        & (centers[:, 1] <= gcy + radius)
                    )
                    candidate = inside & center_ok
                else:
                    candidate = inside

                if not candidate.any():
                    continue
                labels[candidate] = gt_labels[j] + 1
                assigned_gt[candidate] = j
                bbox_targets[candidate] = gt_boxes[j]
                reg_targets[candidate] = torch.log(dist[candidate] / stride + 1e-8)
                lrtb = dist[candidate].clamp(min=0)
                min_lr = torch.min(lrtb[:, 0], lrtb[:, 2])
                max_lr = torch.max(lrtb[:, 0], lrtb[:, 2])
                min_tb = torch.min(lrtb[:, 1], lrtb[:, 3])
                max_tb = torch.max(lrtb[:, 1], lrtb[:, 3])
                centerness[candidate] = torch.sqrt(min_lr * min_tb / (max_lr * max_tb + 1e-8))

            results.append((labels, bbox_targets, reg_targets, centerness))
            assigned_by_level.append(assigned_gt)

        if self.min_pos > 0 and num_gt > 0:
            self._assign_min_pos(
                results, assigned_by_level, centers_by_level, feature_shapes, gt_boxes, gt_labels
            )

        # 未被分配（且未参与回退）的 anchor 是背景；回退后统一把 -1 转成 0。
        final = []
        for labels, bbox_targets, reg_targets, centerness in results:
            labels = labels.clone()
            labels[labels == -1] = 0
            final.append((labels, bbox_targets, reg_targets, centerness))
        return final

    def _assign_min_pos(
        self,
        results,
        assigned_by_level,
        centers_by_level,
        feature_shapes,
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
    ) -> None:
        """全局 min_pos 回退：仅给「所有层都没有正样本」的 GT 补 1 个框内空位 anchor。

        候选限制为 ``inside & 未被占用``（``assigned_by_level < 0``），因此
        - 不会覆盖其它 GT 已分配的正样本；
        - ``dist > 0`` 恒成立，``log(dist / stride)`` 不会出现框外 clamp 产生的极端负目标。
        """
        for j in range(gt_boxes.shape[0]):
            has_pos = any(
                bool((assigned_by_level[lvl] == j).any()) for lvl in range(len(feature_shapes))
            )
            if has_pos:
                continue
            x1, y1, x2, y2 = gt_boxes[j].unbind()
            if float(x2 - x1) <= 0 or float(y2 - y1) <= 0:
                continue
            gcx, gcy = (x1 + x2) / 2, (y1 + y2) / 2
            best = None  # (dist2, lvl, anchor_idx, ltrb 距离)
            for lvl, (h, w) in enumerate(feature_shapes):
                centers = centers_by_level[lvl]
                free = assigned_by_level[lvl] < 0
                dist = torch.stack(
                    [
                        centers[:, 0] - x1,
                        centers[:, 1] - y1,
                        x2 - centers[:, 0],
                        y2 - centers[:, 1],
                    ],
                    dim=1,
                )
                candidate = (dist > 0).all(dim=1) & free
                if not candidate.any():
                    continue
                dist2 = (centers[:, 0] - gcx) ** 2 + (centers[:, 1] - gcy) ** 2
                dist2 = torch.where(candidate, dist2, torch.full_like(dist2, float("inf")))
                idx = int(dist2.argmin().item())
                best_dist2 = float(dist2[idx])
                if best is None or best_dist2 < best[0]:
                    best = (best_dist2, lvl, idx, dist[idx])
            if best is None:
                # 该 GT 在所有层的框内都没有空位（例如小于所有 stride 的极小框）：
                # 宁可没有正样本，也不覆盖其它 GT / 制造框外极端目标。
                continue
            _, lvl, idx, dist = best
            stride = self.strides[lvl]
            labels, bbox_targets, reg_targets, centerness = results[lvl]
            labels[idx] = gt_labels[j] + 1
            assigned_by_level[lvl][idx] = j
            bbox_targets[idx] = gt_boxes[j]
            reg_targets[idx] = torch.log(dist / stride + 1e-8)
            min_lr = torch.min(dist[0], dist[2])
            max_lr = torch.max(dist[0], dist[2])
            min_tb = torch.min(dist[1], dist[3])
            max_tb = torch.max(dist[1], dist[3])
            centerness[idx] = torch.sqrt(min_lr * min_tb / (max_lr * max_tb + 1e-8))


class MaxIoUAssigner:
    """RetinaNet 默认分配器：按最大 IoU 分配 anchor（>=pos 正样本，<neg 负样本，中间忽略）。"""

    def __init__(self, num_classes: int, pos_iou_thr: float = 0.5, neg_iou_thr: float = 0.4):
        self.num_classes = num_classes
        self.pos_iou_thr = pos_iou_thr
        self.neg_iou_thr = neg_iou_thr

    def assign(
        self, anchors: torch.Tensor, gt_boxes: torch.Tensor, gt_labels: torch.Tensor, image_hw
    ):
        """anchors: (N, 4) 全部层展平。

        Returns:
            (labels (N,) [-1,0..C], bbox_targets (N,4) 像素 xyxy)
        """
        img_h, img_w = image_hw
        device = anchors.device
        n = anchors.shape[0]
        labels = torch.full((n,), -1, dtype=torch.long, device=device)
        bbox_targets = torch.zeros_like(anchors)

        if gt_boxes.numel() == 0:
            labels[:] = 0
            return labels, bbox_targets

        gt_boxes = gt_boxes.to(device).float()
        gt_labels = gt_labels.to(device).long()
        iou = _box_iou_matrix(anchors, gt_boxes)
        max_iou, argmax_gt = iou.max(dim=1)
        inside = (
            (anchors[:, 0] >= 0)
            & (anchors[:, 1] >= 0)
            & (anchors[:, 2] <= img_w)
            & (anchors[:, 3] <= img_h)
        )
        labels[max_iou < self.neg_iou_thr] = 0
        pos = (max_iou >= self.pos_iou_thr) & inside
        labels[pos] = gt_labels[argmax_gt[pos]] + 1
        bbox_targets[pos] = gt_boxes[argmax_gt[pos]]

        # 每个 gt 至少分配一个最佳 anchor
        best_per_gt = iou.max(dim=0).indices
        labels[best_per_gt] = gt_labels + 1
        bbox_targets[best_per_gt] = gt_boxes

        labels[labels == -1] = 0
        return labels, bbox_targets


class ATSSAssigner:
    """自适应训练样本选择（ATSS）：按中心距离每层取 top-k，IoU mean+std 阈值选正样本。"""

    def __init__(self, num_classes: int, num_anchors: int = 9, topk: int = 9):
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.topk = topk

    def assign(
        self, anchors_per_level, gt_boxes: torch.Tensor, gt_labels: torch.Tensor, strides, image_hw
    ):
        """anchors_per_level: 每层 (Ni, 4)。

        Returns:
            (labels (N,) [-1,0..C], bbox_targets (N,4) 像素 xyxy)
        """
        device = anchors_per_level[0].device
        all_anchors = torch.cat(anchors_per_level, dim=0)
        n = all_anchors.shape[0]
        labels = torch.zeros((n,), dtype=torch.long, device=device)
        bbox_targets = torch.zeros_like(all_anchors)

        if gt_boxes.numel() == 0:
            return labels, bbox_targets

        gt_boxes = gt_boxes.to(device).float()
        gt_labels = gt_labels.to(device).long()
        acx = (all_anchors[:, 0] + all_anchors[:, 2]) / 2
        acy = (all_anchors[:, 1] + all_anchors[:, 3]) / 2
        iou_all = _box_iou_matrix(all_anchors, gt_boxes)  # (N, M)

        cand = torch.zeros((n,), dtype=torch.bool, device=device)
        starts = [0]
        for a in anchors_per_level:
            starts.append(starts[-1] + a.shape[0])

        for j in range(gt_boxes.shape[0]):
            gcx = (gt_boxes[j, 0] + gt_boxes[j, 2]) / 2
            gcy = (gt_boxes[j, 1] + gt_boxes[j, 3]) / 2
            dist = (acx - gcx) ** 2 + (acy - gcy) ** 2
            level_cand = torch.zeros((n,), dtype=torch.bool, device=device)
            for lvl, stride in enumerate(strides):
                s, e = starts[lvl], starts[lvl + 1]
                cnt = e - s
                k = min(self.topk, cnt)
                if k <= 0:
                    continue
                topk_idx = dist[s:e].topk(k, largest=False).indices + s
                level_cand[topk_idx] = True
            if not level_cand.any():
                continue
            iou_cand = iou_all[level_cand, j]
            thr = iou_cand.mean() + iou_cand.std()
            cand |= level_cand & (iou_all[:, j] >= thr)

        if cand.any():
            best_gt = iou_all[cand].argmax(dim=1)
            labels[cand] = gt_labels[best_gt] + 1
            bbox_targets[cand] = gt_boxes[best_gt]

        labels[labels == 0] = 0  # 未选中的为背景
        return labels, bbox_targets


class TaskAlignedAssigner:
    """YOLOv8 风格任务对齐分配器。

    对齐度量 = sigmoid(cls)^alpha * IoU(pred_box, gt)^beta；按每个 gt 取 top-k 正样本，
    冲突时保留对齐度量最大的 gt。
    """

    def __init__(self, num_classes: int, topk: int = 13, alpha: float = 0.5, beta: float = 6.0):
        self.num_classes = num_classes
        self.topk = topk
        self.alpha = alpha
        self.beta = beta

    def assign(self, pred_boxes, pred_scores, centers, strides, gt_boxes, gt_labels):
        """每层预测框/分数/位置中心 -> (labels_per_level, bbox_targets_per_level)。

        pred_boxes / pred_scores / centers: 每层 list。
        labels 语义：0 背景，1..num_classes 为类别（class c -> c+1）。
        """
        device = pred_boxes[0].device
        starts = [0]
        for pb in pred_boxes:
            starts.append(starts[-1] + pb.shape[0])
        n = starts[-1]
        labels_all = torch.zeros((n,), dtype=torch.long, device=device)
        bbox_t_all = torch.zeros((n, 4), device=device)
        ranges = list(zip(starts, starts[1:]))

        if gt_boxes.numel() == 0:
            return (
                [labels_all[s:e] for s, e in ranges],
                [bbox_t_all[s:e] for s, e in ranges],
            )

        all_boxes = torch.cat(pred_boxes, dim=0)
        all_scores = torch.cat(pred_scores, dim=0)
        all_centers = torch.cat(centers, dim=0)
        best_align = torch.zeros((n,), device=device)

        for j in range(gt_boxes.shape[0]):
            box = gt_boxes[j]
            inside = (
                (all_centers[:, 0] >= box[0])
                & (all_centers[:, 0] <= box[2])
                & (all_centers[:, 1] >= box[1])
                & (all_centers[:, 1] <= box[3])
            )
            iou = _box_iou_matrix(all_boxes, box[None])[:, 0]
            cls_score = torch.sigmoid(all_scores[:, gt_labels[j]])
            align = (cls_score**self.alpha) * (iou**self.beta)
            align = torch.where(inside & (iou > 0), align, torch.full_like(align, -1e9))

            k = min(self.topk, int((inside & (iou > 0)).sum().item()))
            if k <= 0:
                continue
            topk_idx = align.topk(k).indices
            top_align = align[topk_idx]
            update = top_align > best_align[topk_idx]
            for idx, flag in zip(topk_idx.tolist(), update.tolist()):
                if flag:
                    best_align[idx] = align[idx]
                    labels_all[idx] = gt_labels[j] + 1
                    bbox_t_all[idx] = box

        return (
            [labels_all[s:e] for s, e in ranges],
            [bbox_t_all[s:e] for s, e in ranges],
        )


__all__ = ["GridAssigner", "FCOSAssigner", "MaxIoUAssigner", "ATSSAssigner", "TaskAlignedAssigner"]
