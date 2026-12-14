# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 分割任务的原子指标。
"""分割任务的原子指标。

提供可自由组合的分割指标：MeanIoU / PixelAccuracy / DiceScore。
三者都基于混淆矩阵累积，遵循 BaseMetric 的 update/compute/reset 接口。

口径（``BUG-014``）：

- ``ignore_index`` 在 ``update`` 阶段过滤 target 像素（如 DVX 的 void=255）；
- ``exclude_classes`` / ``exclude_background`` 是**报告口径**过滤器：被排除的类不参与
  指标聚合。``MeanIoU`` / ``DiceScore`` 只把被排除类从「逐类均值」中剔除（其余类别的
  TP/FP/FN 仍按完整混淆矩阵计算，因此把前景像素预测成背景等错误仍会被惩罚）；
  ``PixelAccuracy`` 是像素级标量，改为忽略被排除类的 **GT 像素**。两者默认都不排除，
  保持历史行为；``per_class=True`` 时被排除类的位置返回 ``nan``（避免调用方把占位 0
  误读为真实 IoU）。背景类约定为 0 号类（``SEGMENTATION_BACKGROUND_CLASS``）。
"""

from collections.abc import Sequence
from typing import Dict, Optional

import numpy as np
import torch

from ..registry import METRICS
from .base import BaseMetric


def _normalize_excluded_classes(
    exclude_classes: Optional[Sequence[int]], num_classes: int
) -> tuple[int, ...]:
    """校验并规范化 ``exclude_classes``（去重、升序、拒绝越界/非整数）。"""
    if exclude_classes is None:
        return ()
    if isinstance(exclude_classes, (str, bytes, bytearray)):
        raise ValueError(
            "exclude_classes 必须是整数序列（当前为字符串）；"
            "例如 exclude_classes=(0,) 表示排除 0 号背景类"
        )
    try:
        raw = tuple(exclude_classes)
    except TypeError as exc:
        raise ValueError(
            f"exclude_classes 必须是整数序列（当前为 {type(exclude_classes).__name__}）"
        ) from exc
    excluded: list[int] = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"exclude_classes 中的类别 id 必须是整数（当前为 {value!r}）")
        class_id = int(value)
        if not 0 <= class_id < num_classes:
            raise ValueError(
                f"exclude_classes 中的类别 id 越界: {class_id}"
                f"（num_classes={num_classes}，合法范围 [0, {num_classes - 1}]）"
            )
        if class_id not in excluded:
            excluded.append(class_id)
    return tuple(sorted(excluded))


class _SegConfusionMetric(BaseMetric):
    """基于混淆矩阵的分割指标基类。

    Args:
        num_classes: 类别数。
        ignore_index: 忽略的标签值（如 255）；在 ``update`` 阶段从 target 中过滤。
        per_class: 为 True 时 compute 返回每类值列表，否则返回均值标量。
        name: 指标名称。
        exclude_classes: 不参与指标聚合的类别 id 序列（仅关键字参数，默认空）。
            ``MeanIoU`` / ``DiceScore`` 只把这些类从逐类均值中剔除，
            ``PixelAccuracy`` 忽略这些类的 GT 像素；默认不排除，保持历史行为。
        exclude_background: 为 True 时等价于把 0 号类（DVX 的 ``__background__``）
            加进 ``exclude_classes``（便捷参数，默认 False）。
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: Optional[int] = 255,
        per_class: bool = False,
        name: str = "metric",
        *,
        exclude_classes: Optional[Sequence[int]] = (),
        exclude_background: bool = False,
    ):
        if not isinstance(exclude_background, bool):
            raise ValueError(f"exclude_background 必须是布尔值（当前为 {exclude_background!r}）")
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.per_class = per_class
        self.exclude_classes = _normalize_excluded_classes(exclude_classes, num_classes)
        self.exclude_background = exclude_background
        excluded = set(self.exclude_classes)
        if exclude_background:
            excluded.add(0)
        #: 最终生效的被排除类（``exclude_classes`` ∪ 背景类），升序元组
        self.excluded_classes: tuple[int, ...] = tuple(sorted(excluded))
        super().__init__(name)

    def reset(self) -> None:
        """重置分割指标状态。"""
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """累积一批分割预测与目标。"""
        preds_np = logits.argmax(dim=1).cpu().numpy().flatten()
        targets_np = targets.cpu().numpy().flatten()

        if self.ignore_index is not None:
            keep = targets_np != self.ignore_index
            preds_np, targets_np = preds_np[keep], targets_np[keep]

        keep = (targets_np >= 0) & (targets_np < self.num_classes)
        preds_np, targets_np = preds_np[keep], targets_np[keep]

        hist = np.bincount(
            self.num_classes * targets_np.astype(np.int64) + preds_np.astype(np.int64),
            minlength=self.num_classes**2,
        ).reshape(self.num_classes, self.num_classes)
        self.confusion_matrix += hist

    def _excluded_mask(self) -> np.ndarray:
        """返回 ``(num_classes,)`` 布尔掩码：True 表示该类不参与指标聚合。"""
        mask = np.zeros(self.num_classes, dtype=bool)
        if self.excluded_classes:
            mask[list(self.excluded_classes)] = True
        return mask

    def _pixel_confusion(self) -> np.ndarray:
        """像素级指标（PixelAccuracy）用的混淆矩阵：被排除类的 GT 行清零。"""
        cm = self.confusion_matrix
        if not self.excluded_classes:
            return cm
        filtered = cm.astype(np.float64, copy=True)
        filtered[list(self.excluded_classes), :] = 0.0
        return filtered


@METRICS.register()
@METRICS.register(name="mean_iou")
class MeanIoU(_SegConfusionMetric):
    """平均交并比（mIoU）。

    ``exclude_classes`` / ``exclude_background`` 只把被排除类从逐类均值中剔除；
    其余类别的 IoU 仍按完整混淆矩阵计算（预测成被排除类会作为该类的 FP/FN 计入）。
    ``per_class=True`` 时被排除类返回 ``nan``。
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: Optional[int] = 255,
        per_class: bool = False,
        name: str = "mIoU",
        *,
        exclude_classes: Optional[Sequence[int]] = (),
        exclude_background: bool = False,
    ):
        super().__init__(
            num_classes,
            ignore_index,
            per_class,
            name,
            exclude_classes=exclude_classes,
            exclude_background=exclude_background,
        )

    def compute(self):
        """返回当前分割指标值（标量或逐类列表）。"""
        cm = self.confusion_matrix
        intersection = np.diag(cm).astype(np.float64)
        union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
        valid = union > 0
        iou = np.zeros(self.num_classes, dtype=np.float64)
        iou[valid] = intersection[valid] / union[valid]
        excluded = self._excluded_mask()
        if self.per_class:
            iou[excluded] = np.nan
            return iou.tolist()
        valid = valid & ~excluded
        return float(iou[valid].mean()) if np.any(valid) else 0.0


@METRICS.register()
@METRICS.register(name="pixel_accuracy")
class PixelAccuracy(_SegConfusionMetric):
    """像素准确率。

    ``exclude_classes`` / ``exclude_background`` 语义：被排除类的 GT 像素不参与
    准确率（等价于把这些标签当作额外的 ignore）；其它 GT 像素预测成被排除类仍算错。
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: Optional[int] = 255,
        name: str = "pixel_accuracy",
        *,
        exclude_classes: Optional[Sequence[int]] = (),
        exclude_background: bool = False,
    ):
        super().__init__(
            num_classes,
            ignore_index,
            per_class=False,
            name=name,
            exclude_classes=exclude_classes,
            exclude_background=exclude_background,
        )

    def compute(self) -> float:
        """返回当前分割指标值。"""
        cm = self._pixel_confusion()
        total = cm.sum()
        correct = np.diag(cm).sum()
        return float(correct / total) if total > 0 else 0.0


@METRICS.register()
@METRICS.register(name="dice_score")
class DiceScore(_SegConfusionMetric):
    """Dice 系数（等价于 F1，逐类后取均值）。

    ``exclude_classes`` / ``exclude_background`` 语义与 ``MeanIoU`` 一致：只从逐类均值
    中剔除被排除类，``per_class=True`` 时被排除类返回 ``nan``。
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: Optional[int] = 255,
        per_class: bool = False,
        name: str = "dice",
        *,
        exclude_classes: Optional[Sequence[int]] = (),
        exclude_background: bool = False,
    ):
        super().__init__(
            num_classes,
            ignore_index,
            per_class,
            name,
            exclude_classes=exclude_classes,
            exclude_background=exclude_background,
        )

    def compute(self):
        """返回当前分割指标值（标量或逐类列表）。"""
        cm = self.confusion_matrix
        intersection = np.diag(cm).astype(np.float64)
        denom = cm.sum(axis=1) + cm.sum(axis=0)
        valid = denom > 0
        dice = np.zeros(self.num_classes, dtype=np.float64)
        dice[valid] = 2 * intersection[valid] / denom[valid]
        excluded = self._excluded_mask()
        if self.per_class:
            dice[excluded] = np.nan
            return dice.tolist()
        valid = valid & ~excluded
        return float(dice[valid].mean()) if np.any(valid) else 0.0


__all__ = ["MeanIoU", "PixelAccuracy", "DiceScore"]


def mask_iou(pred: "np.ndarray", target: "np.ndarray") -> float:
    """二值 mask IoU（旧实现的单对工具函数，保留以兼容外部调用）。

    ``MaskAveragePrecision`` 已改为在 ``update`` 阶段按 (图, 类别) 用包围盒粗筛 +
    交集区域局部逻辑与一次性计算 IoU 矩阵（``BUG-039``），不再逐阈值调用本函数；
    数值口径（``inter / (union + 1e-8)``）保持不变。
    """
    inter = float(np.logical_and(pred, target).sum())
    union = float(np.logical_or(pred, target).sum())
    return inter / (union + 1e-8)


def _to_bool_mask_2d(mask: np.ndarray) -> np.ndarray:
    """``mask > 0.5`` 并去掉前导单例维（兼容旧调用方传入的 ``(1, H, W)`` 掩码）。

    旧 ``mask_iou`` 依赖 numpy 广播兼容 ``(H, W)`` 与 ``(1, H, W)`` 混用；这里显式
    规整为二维布尔掩码，保证围盒推导与数值口径都与旧实现一致。
    """
    m = mask > 0.5
    while m.ndim > 2 and m.shape[0] == 1:
        m = m[0]
    return m


def _mask_bbox(mask: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """布尔掩码的紧致包围盒 ``(y0, x0, y1, x1)``；空掩码返回 ``None``。"""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    return int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1


def _compact_mask(mask: np.ndarray):
    """把单个掩码压成 ``(shape, area, bbox, crop)``；空掩码的 bbox/crop 为 ``None``。

    ``crop`` 是裁剪到紧致包围盒的连续 bool 数组（仅 ``(h_bbox, w_bbox)``），
    避免为整幅图常驻 bool 掩码（``BUG-039``）。
    """
    m = _to_bool_mask_2d(mask)
    if m.ndim != 2:
        raise ValueError(
            f"MaskAveragePrecision: 掩码须为二维 (H, W)（或前导单例维），当前 shape={m.shape}"
        )
    bbox = _mask_bbox(m)
    if bbox is None:
        return m.shape, 0, None, None
    y0, x0, y1, x1 = bbox
    crop = np.ascontiguousarray(m[y0:y1, x0:x1])
    return m.shape, int(crop.sum()), bbox, crop


@METRICS.register()
@METRICS.register(name="mask_ap")
class MaskAveragePrecision(BaseMetric):
    """COCO 风格 mask mAP（按类别、IoU 阈值 0.5:0.95，101-point 插值）。

    update(pred_masks, pred_scores, pred_labels, target_masks, target_labels)
    - pred_masks: List[Tensor(N_i, H, W) bool/0-1]（每张图）
    - target_masks: List[Tensor(M_i, H, W) bool/0-1]

    性能/内存口径（``BUG-039``）：
    - ``update`` 时就按 (图, 类别) 将 (P, G) 两两 IoU 计算**一次**并缓存为
      ``_iou_matrices[(class, image_id)]``，只保留轻量记录（``image_id`` / ``score`` /
      ``row`` 或 ``col``），**不常驻全分辨率 bool 掩码**；``compute`` 中全部 IoU 阈值
      （含 ``mask_mAP_50`` / ``mask_mAP_75`` 的额外调用）复用同一矩阵；
    - 逐对 IoU 先用紧致包围盒粗筛（不相交直接 0），再只在包围盒交集区域做逻辑与，
      避免全图级中间张量；
    - IoU 公式与原 ``mask_iou`` 完全一致（``inter / (union + 1e-8)``），匹配与 AP 聚合
      顺序不变，因此数值结果与旧实现一致。
    """

    def __init__(self, num_classes, iou_thresholds=None, recall_thresholds=None, name="mask_ap"):
        self.num_classes = num_classes
        self.iou_thresholds = (
            iou_thresholds if iou_thresholds is not None else np.linspace(0.5, 0.95, 10).tolist()
        )
        self.recall_thresholds = (
            recall_thresholds
            if recall_thresholds is not None
            else np.linspace(0, 1.0, 101).tolist()
        )
        super().__init__(name)

    def reset(self):
        """重置分割指标状态。"""
        self.detections = {c: [] for c in range(self.num_classes)}
        self.annotations = {c: [] for c in range(self.num_classes)}
        #: (class_id, image_id) -> (P, G) float64 IoU 矩阵
        self._iou_matrices = {}
        self.image_id = 0
        #: 可观测计数：矩阵构建次数 / 全部候选对数 / 实际做交集运算的对数（粗筛跳过）
        self._iou_matrix_calls = 0
        self._iou_pairs_total = 0
        self._iou_pairs_evaluated = 0

    def _compute_iou_matrix(self, p_masks, g_masks) -> np.ndarray:
        """计算 (P, G) mask IoU 矩阵：包围盒粗筛 + 仅裁剪包围盒的局部逻辑与。

        Args:
            p_masks: 预测掩码列表（bool 或 0-1，可带前导单例维），每项 ``(H, W)``。
            g_masks: 真值掩码列表（同形状要求）。

        先逐个掩码压缩为「紧致包围盒 + 裁剪 bool 小图」，不在内存里常驻全分辨率
        bool 掩码；再对每对 (pred, gt)：包围盒不相交直接 0，否则只在包围盒交集区域
        做逻辑与。数值与 ``mask_iou`` 完全一致：
        ``union = area_p + area_g - inter``，``iou = inter / (union + 1e-8)``。
        """
        p_count, g_count = len(p_masks), len(g_masks)
        iou = np.zeros((p_count, g_count), dtype=np.float64)
        self._iou_matrix_calls += 1
        self._iou_pairs_total += p_count * g_count
        if p_count == 0 or g_count == 0:
            return iou

        p_records = [_compact_mask(m) for m in p_masks]
        g_records = [_compact_mask(m) for m in g_masks]
        expected_shape = p_records[0][0]
        for shape, _, _, _ in p_records + g_records:
            if shape != expected_shape:
                raise ValueError(
                    "MaskAveragePrecision: 预测掩码与目标掩码须为同尺寸二维掩码（当前 pred "
                    f"{p_records[0][0]} / target {g_records[0][0]}）；"
                    "请像 evaluate_mask_ap 那样先把 GT 对齐到预测分辨率"
                )

        for pi, (_, area_p, bp, crop_p) in enumerate(p_records):
            if bp is None or area_p == 0:
                continue
            py0, px0, py1, px1 = bp
            for gi, (_, area_g, bg, crop_g) in enumerate(g_records):
                if bg is None or area_g == 0:
                    continue
                gy0, gx0, gy1, gx1 = bg
                # 包围盒粗筛：不相交则 IoU 必为 0（跳过交集运算）
                if py1 <= gy0 or gy1 <= py0 or px1 <= gx0 or gx1 <= px0:
                    continue
                self._iou_pairs_evaluated += 1
                iy0, ix0 = max(py0, gy0), max(px0, gx0)
                iy1, ix1 = min(py1, gy1), min(px1, gx1)
                inter = int(
                    np.logical_and(
                        crop_p[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0],
                        crop_g[iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0],
                    ).sum()
                )
                union = area_p + area_g - inter
                if union > 0:
                    iou[pi, gi] = inter / (union + 1e-8)
        return iou

    def update(self, pred_masks, pred_scores, pred_labels, target_masks, target_labels):
        """累积一批分割预测与目标（逐 (图, 类别) 一次性缓存 IoU 矩阵）。"""
        for i in range(len(pred_masks)):
            img_id = self.image_id
            self.image_id += 1
            pm = pred_masks[i].detach().cpu().numpy()
            ps = pred_scores[i].detach().cpu().numpy()
            pl = pred_labels[i].detach().cpu().numpy()
            tm = target_masks[i].detach().cpu().numpy()
            tl = target_labels[i].detach().cpu().numpy()

            # 按类别分组（只保留合法标签；掩码在 _compute_iou_matrix 内按需压缩）
            preds_by_class: Dict[int, list] = {}
            for m, s, lb in zip(pm, ps, pl):
                c = int(lb)
                if 0 <= c < self.num_classes:
                    preds_by_class.setdefault(c, []).append((float(s), m))
            anns_by_class: Dict[int, list] = {}
            for m, lb in zip(tm, tl):
                c = int(lb)
                if 0 <= c < self.num_classes:
                    anns_by_class.setdefault(c, []).append(m)

            # 标注记录：col 即该图该类别内的标注序号（与 IoU 矩阵列对齐）
            for c, ann_masks in anns_by_class.items():
                self.annotations[c].extend(
                    {"image_id": img_id, "col": j} for j in range(len(ann_masks))
                )
            # 预测记录 + 一次性 IoU 矩阵（仅当该图该类别同时有预测与标注）
            for c, pred_items in preds_by_class.items():
                ann_masks = anns_by_class.get(c, [])
                if ann_masks:
                    iou = self._compute_iou_matrix([m for _, m in pred_items], ann_masks)
                    self._iou_matrices[(c, img_id)] = iou
                for row, (score, _) in enumerate(pred_items):
                    self.detections[c].append({"image_id": img_id, "score": score, "row": row})

    def compute(self):
        """返回当前分割指标值（所有 IoU 阈值复用缓存的 IoU 矩阵）。"""
        # 去重收集本次 compute 需要的阈值：iou_thresholds + 固定报告的 0.5 / 0.75
        needed = []
        for t in list(self.iou_thresholds) + [0.5, 0.75]:
            if t not in needed:
                needed.append(t)
        per_threshold_aps = {t: [] for t in needed}
        for c in range(self.num_classes):
            if len(self.annotations[c]) == 0:
                continue
            for t in needed:
                per_threshold_aps[t].append(self._ap_at_iou(c, t))
        aps = [
            np.mean([per_threshold_aps[t][idx] for t in self.iou_thresholds])
            for idx in range(len(per_threshold_aps[needed[0]]))
        ]
        map_50 = per_threshold_aps[0.5]
        map_75 = per_threshold_aps[0.75]
        return {
            "mask_mAP": float(np.mean(aps)) if aps else 0.0,
            "mask_mAP_50": float(np.mean(map_50)) if map_50 else 0.0,
            "mask_mAP_75": float(np.mean(map_75)) if map_75 else 0.0,
        }

    def _ap_at_iou(self, c, iou_thr):
        dets = sorted(self.detections[c], key=lambda x: x["score"], reverse=True)
        if not dets:
            return 0.0
        # 每次 AP 评估重置匹配状态；标注顺序即 IoU 矩阵列顺序
        anns_by_img: Dict[int, list] = {}
        for ann in self.annotations[c]:
            anns_by_img.setdefault(ann["image_id"], []).append(False)
        tp, fp = np.zeros(len(dets)), np.zeros(len(dets))
        for i, det in enumerate(dets):
            img_id = det["image_id"]
            cands = anns_by_img.get(img_id)
            if not cands:
                fp[i] = 1
                continue
            ious = self._iou_matrices.get((c, img_id))
            if ious is None:
                fp[i] = 1
                continue
            row = ious[det["row"]]
            best, best_idx = -1.0, -1
            for j in range(len(cands)):
                if cands[j]:
                    continue
                iou_val = float(row[j])
                if iou_val > best:
                    best, best_idx = iou_val, j
            if best >= iou_thr and best_idx >= 0:
                tp[i] = 1
                cands[best_idx] = True
            else:
                fp[i] = 1
        n_anns = sum(len(v) for v in anns_by_img.values())
        recall = np.cumsum(tp) / (n_anns + 1e-8)
        precision = np.cumsum(tp) / (np.cumsum(tp) + np.cumsum(fp) + 1e-8)
        ap = 0.0
        for r in self.recall_thresholds:
            m = recall >= r
            ap += float(np.max(precision[m])) if m.any() else 0.0
        return ap / len(self.recall_thresholds)
