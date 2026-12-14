# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-039 回归测试：MaskAveragePrecision 缓存 IoU 矩阵 + 包围盒粗筛。
"""BUG-039 回归测试：MaskAveragePrecision 的 IoU 矩阵缓存、包围盒粗筛与数值一致性。

修复前 ``MaskAveragePrecision``：

- ``update`` 为每个检测/标注常驻**全分辨率** bool 掩码（512×512×80 约 40MB）；
- ``compute`` 对每个 IoU 阈值（默认 10 档 + ``mask_mAP_50`` / ``mask_mAP_75`` 的两次
  额外调用 = 12 次）都重新遍历检测并做全图 ``mask_iou``（``logical_and`` +
  ``logical_or``），同一对 (pred, gt) 的 IoU 被重复计算十余次。

修复后：``update`` 内按 (图, 类别) 用「紧致包围盒 + 裁剪到包围盒的 bool 小图」一次性
计算 (P, G) IoU 矩阵（包围盒不相交的对直接 0，不做交集运算），只保留矩阵与
``image_id`` / ``score`` / ``row`` / ``col`` 轻量记录；``compute`` 的全部阈值复用同一
矩阵。IoU 公式与旧实现逐位一致（``inter / (union + 1e-8)``），匹配遍历顺序不变，因此
AP 数值与旧实现一致。

本文件包含：

1. 以修复前实现（``LegacyMaskAveragePrecision``）为参考的数值一致性测试（多图多实例、
   空预测、空 GT、边界 IoU、自定义阈值、前导单例维、越界标签过滤）；
2. 可观测断言： ``_compute_iou_matrix`` 每 (图, 类别) 只调用一次、阈值复用、
   包围盒粗筛计数、不常驻全分辨率掩码；
3. ``@pytest.mark.slow`` 基准（4 图 × 20 实例 × 512²）：耗时 ≤ 修复前 1/5、峰值/常驻
   内存下降，并核对基准样例上数值与旧实现一致。
"""

import time
import tracemalloc

import numpy as np
import pytest
import torch

from dvisionix.metrics import MaskAveragePrecision
from dvisionix.metrics.segmentation import mask_iou

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# 修复前参考实现（原样保留，作为数值基准与性能基准）
# ---------------------------------------------------------------------------


def _legacy_mask_iou(pred, target):
    inter = float(np.logical_and(pred, target).sum())
    union = float(np.logical_or(pred, target).sum())
    return inter / (union + 1e-8)


class LegacyMaskAveragePrecision:
    """修复前实现：逐检测存全分辨率 bool 掩码 + 每个 IoU 阈值全量重算。"""

    def __init__(self, num_classes, iou_thresholds=None, recall_thresholds=None):
        self.num_classes = num_classes
        self.iou_thresholds = (
            iou_thresholds if iou_thresholds is not None else np.linspace(0.5, 0.95, 10).tolist()
        )
        self.recall_thresholds = (
            recall_thresholds
            if recall_thresholds is not None
            else np.linspace(0, 1.0, 101).tolist()
        )
        self.reset()

    def reset(self):
        self.detections = {c: [] for c in range(self.num_classes)}
        self.annotations = {c: [] for c in range(self.num_classes)}
        self.image_id = 0

    def update(self, pred_masks, pred_scores, pred_labels, target_masks, target_labels):
        for i in range(len(pred_masks)):
            img_id = self.image_id
            self.image_id += 1
            pm = pred_masks[i].detach().cpu().numpy()
            ps = pred_scores[i].detach().cpu().numpy()
            pl = pred_labels[i].detach().cpu().numpy()
            for m, s, lb in zip(pm, ps, pl):
                c = int(lb)
                if 0 <= c < self.num_classes:
                    self.detections[c].append(
                        {"image_id": img_id, "mask": m > 0.5, "score": float(s)}
                    )
            tm = target_masks[i].detach().cpu().numpy()
            tl = target_labels[i].detach().cpu().numpy()
            for m, lb in zip(tm, tl):
                c = int(lb)
                if 0 <= c < self.num_classes:
                    self.annotations[c].append(
                        {"image_id": img_id, "mask": m > 0.5, "matched": False}
                    )

    def compute(self):
        aps = []
        for c in range(self.num_classes):
            if len(self.annotations[c]) == 0:
                continue
            aps.append(np.mean([self._ap_at_iou(c, t) for t in self.iou_thresholds]))
        return {
            "mask_mAP": float(np.mean(aps)) if aps else 0.0,
            "mask_mAP_50": self._map_at(0.5),
            "mask_mAP_75": self._map_at(0.75),
        }

    def _ap_at_iou(self, c, iou_thr):
        dets = sorted(self.detections[c], key=lambda x: x["score"], reverse=True)
        if not dets:
            return 0.0
        anns_by_img = {}
        for ann in self.annotations[c]:
            anns_by_img.setdefault(ann["image_id"], []).append(
                {"mask": ann["mask"], "matched": False}
            )
        tp, fp = np.zeros(len(dets)), np.zeros(len(dets))
        for i, det in enumerate(dets):
            cands = anns_by_img.get(det["image_id"], [])
            best, best_idx = -1, -1
            for j, ann in enumerate(cands):
                if ann["matched"]:
                    continue
                iou = _legacy_mask_iou(det["mask"], ann["mask"])
                if iou > best:
                    best, best_idx = iou, j
            if best >= iou_thr and best_idx >= 0:
                tp[i] = 1
                cands[best_idx]["matched"] = True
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

    def _map_at(self, iou_thr):
        aps = [
            self._ap_at_iou(c, iou_thr)
            for c in range(self.num_classes)
            if len(self.annotations[c]) > 0
        ]
        return float(np.mean(aps)) if aps else 0.0


# ---------------------------------------------------------------------------
# 构造辅助
# ---------------------------------------------------------------------------


def _empty_batch(h, w):
    return (
        torch.zeros((0, h, w), dtype=torch.bool),
        torch.zeros(0),
        torch.zeros(0, dtype=torch.long),
    )


def _overlap_pair(rng, h, w, num_classes=2, n_instances=4):
    """构造 pred/gt 成对的随机矩形实例（有重叠、有 IoU 差异、有标签互换）。"""
    pred_masks, pred_scores, pred_labels = [], [], []
    gt_masks, gt_labels = [], []
    for _ in range(n_instances):
        bh = int(rng.integers(4, max(5, h // 2)))
        bw = int(rng.integers(4, max(5, w // 2)))
        y0 = int(rng.integers(0, max(1, h - bh)))
        x0 = int(rng.integers(0, max(1, w - bw)))
        g = np.zeros((h, w), dtype=bool)
        g[y0 : y0 + bh, x0 : x0 + bw] = True
        dy = int(rng.integers(-2, 3))
        dx = int(rng.integers(-2, 3))
        p = np.zeros((h, w), dtype=bool)
        py0, px0 = max(0, y0 + dy), max(0, x0 + dx)
        p[py0 : min(h, py0 + bh), px0 : min(w, px0 + bw)] = True
        c = int(rng.integers(0, num_classes))
        gt_masks.append(g)
        gt_labels.append(c)
        pred_masks.append(p)
        pred_labels.append(c if rng.random() < 0.85 else int(rng.integers(0, num_classes)))
        pred_scores.append(float(rng.choice([0.95, 0.8, 0.6, 0.6, 0.4])))
    if not pred_masks:
        return _empty_batch(h, w), (
            torch.zeros((0, h, w), dtype=torch.bool),
            torch.zeros(0, dtype=torch.long),
        )
    return (
        (
            torch.from_numpy(np.stack(pred_masks)),
            torch.tensor(pred_scores),
            torch.tensor(pred_labels, dtype=torch.long),
        ),
        (
            torch.from_numpy(np.stack(gt_masks)),
            torch.tensor(gt_labels, dtype=torch.long),
        ),
    )


def _two_class_batch(h=16, w=16):
    """每图 4 个互不重叠实例（类 0/1 各 2 个），pred 与 gt 形状略有差异。"""
    pred_masks, pred_scores, pred_labels = [], [], []
    gt_masks, gt_labels = [], []
    cells = [
        (0, 0, 6, 0, 6),
        (0, 0, 6, 8, 14),
        (1, 8, 14, 0, 6),
        (1, 8, 14, 8, 14),
    ]
    for idx, (c, y0, y1, x0, x1) in enumerate(cells):
        g = np.zeros((h, w), dtype=bool)
        g[y0:y1, x0:x1] = True
        p = np.zeros((h, w), dtype=bool)
        p[y0:y1, x0 : x1 - 1] = True
        gt_masks.append(torch.from_numpy(g))
        gt_labels.append(c)
        pred_masks.append(torch.from_numpy(p))
        pred_labels.append(c)
        pred_scores.append(0.9 - 0.05 * idx)
    return (
        (
            torch.stack(pred_masks),
            torch.tensor(pred_scores),
            torch.tensor(pred_labels, dtype=torch.long),
        ),
        (torch.stack(gt_masks), torch.tensor(gt_labels, dtype=torch.long)),
    )


def _run_metric(metric, batches):
    for pred, gt in batches:
        metric.update([pred[0]], [pred[1]], [pred[2]], [gt[0]], [gt[1]])
    return metric.compute()


def _assert_same(left, right, label=""):
    assert set(left) == set(right) == {"mask_mAP", "mask_mAP_50", "mask_mAP_75"}
    for key in left:
        assert left[key] == pytest.approx(right[key], abs=1e-12), f"{label} {key}"


def _iter_arrays(obj, seen=None):
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _iter_arrays(value, seen)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _iter_arrays(value, seen)


# ---------------------------------------------------------------------------
# 数值一致性：新旧参考对拍
# ---------------------------------------------------------------------------


class TestParityWithLegacy:
    @pytest.mark.parametrize("seed", range(5))
    def test_matches_legacy_random_multi_image(self, seed):
        rng = np.random.default_rng(seed)
        batches = []
        sizes = [(16, 16), (20, 24), (24, 16), (18, 18)]
        for idx, (h, w) in enumerate(sizes):
            if idx == 3:
                pred, gt = _overlap_pair(rng, h, w, num_classes=2, n_instances=0)
            else:
                pred, gt = _overlap_pair(
                    rng, h, w, num_classes=2, n_instances=int(rng.integers(2, 6))
                )
            batches.append((pred, gt))
        legacy = _run_metric(LegacyMaskAveragePrecision(2), batches)
        got = _run_metric(MaskAveragePrecision(2), batches)
        _assert_same(got, legacy, f"seed={seed}")
        # 非平凡：至少有一个匹配上的 TP，mAP_50 > 0。
        assert got["mask_mAP_50"] > 0.0

    def test_multi_image_single_update_call(self):
        rng = np.random.default_rng(11)
        batches = [_overlap_pair(rng, 16, 16, num_classes=2, n_instances=4) for _ in range(3)]
        preds = [p for p, _ in batches]
        gts = [g for _, g in batches]
        legacy = LegacyMaskAveragePrecision(2)
        legacy.update(
            [p[0] for p in preds],
            [p[1] for p in preds],
            [p[2] for p in preds],
            [g[0] for g in gts],
            [g[1] for g in gts],
        )
        got = MaskAveragePrecision(2)
        got.update(
            [p[0] for p in preds],
            [p[1] for p in preds],
            [p[2] for p in preds],
            [g[0] for g in gts],
            [g[1] for g in gts],
        )
        _assert_same(got.compute(), legacy.compute())

    def test_empty_predictions_and_empty_targets(self):
        h, w = 12, 12
        pred_empty = _empty_batch(h, w)
        gt_empty = (
            torch.zeros((0, h, w), dtype=torch.bool),
            torch.zeros(0, dtype=torch.long),
        )
        mask = np.zeros((h, w), dtype=bool)
        mask[2:6, 2:6] = True
        pred_one = (
            torch.from_numpy(mask[None]),
            torch.tensor([0.9]),
            torch.tensor([0], dtype=torch.long),
        )
        gt_one = (torch.from_numpy(mask[None]), torch.tensor([0], dtype=torch.long))

        cases = {
            "empty_both": (pred_empty, gt_empty),
            "no_preds_has_gt": (pred_empty, gt_one),
            "has_preds_no_gt": (pred_one, gt_empty),
            "perfect": (pred_one, gt_one),
        }
        for name, batch in cases.items():
            legacy = _run_metric(LegacyMaskAveragePrecision(2), [batch])
            got = _run_metric(MaskAveragePrecision(2), [batch])
            _assert_same(got, legacy, name)
            assert all(0.0 <= value <= 1.0 for value in got.values()), name
            if name in ("empty_both", "no_preds_has_gt", "has_preds_no_gt"):
                assert got == {"mask_mAP": 0.0, "mask_mAP_50": 0.0, "mask_mAP_75": 0.0}
            if name == "perfect":
                # AP 分子/分母沿用旧实现的 +1e-8 口径，完全匹配时约 0.990099（> 0.99）
                assert got["mask_mAP_50"] > 0.99

        # 未 update 直接 compute：与旧实现一致（全 0）。
        _assert_same(MaskAveragePrecision(2).compute(), LegacyMaskAveragePrecision(2).compute())

    def test_iou_boundary_exactly_half_parity(self):
        # pred 2x2 ⊂ gt 2x4 → 理论 IoU=0.5；旧口径分母带 +1e-8 → 略小于 0.5，
        # 在阈值 0.5 处不匹配（FP/FN）。新旧实现必须逐位一致。
        p = torch.zeros((1, 4, 8), dtype=torch.bool)
        p[0, 0:2, 0:2] = True
        g = torch.zeros((1, 4, 8), dtype=torch.bool)
        g[0, 0:2, 0:4] = True
        iou = mask_iou(p[0].numpy(), g[0].numpy())
        assert 0.499999 < iou < 0.5

        metric = MaskAveragePrecision(num_classes=1)
        matrix = metric._compute_iou_matrix([p[0].numpy()], [g[0].numpy()])
        assert matrix[0, 0] == iou

        batch = (
            (p, torch.tensor([0.9]), torch.tensor([0], dtype=torch.long)),
            (g, torch.tensor([0], dtype=torch.long)),
        )
        legacy = _run_metric(LegacyMaskAveragePrecision(1), [batch])
        got = _run_metric(MaskAveragePrecision(1), [batch])
        _assert_same(got, legacy, "boundary=0.5")
        assert got["mask_mAP_50"] == 0.0

    def test_custom_thresholds_parity(self):
        rng = np.random.default_rng(21)
        batches = [_overlap_pair(rng, 16, 16, num_classes=2, n_instances=4) for _ in range(2)]
        kwargs = dict(
            iou_thresholds=[0.3, 0.5, 0.75, 0.9],
            recall_thresholds=[0.0, 0.25, 0.5, 0.75, 1.0],
        )
        legacy = _run_metric(LegacyMaskAveragePrecision(2, **kwargs), batches)
        got = _run_metric(MaskAveragePrecision(2, **kwargs), batches)
        _assert_same(got, legacy, "custom thresholds")

        # iou_thresholds 不含 0.75：mask_mAP_75 仍须单独计算且与旧实现一致。
        kwargs2 = dict(iou_thresholds=[0.5, 0.6], recall_thresholds=[0.0, 0.5, 1.0])
        legacy2 = _run_metric(LegacyMaskAveragePrecision(2, **kwargs2), batches)
        got2 = _run_metric(MaskAveragePrecision(2, **kwargs2), batches)
        _assert_same(got2, legacy2, "thresholds without 0.75")

    @pytest.mark.parametrize("variant", ["target_singleton", "both_singleton"])
    def test_leading_singleton_mask_dims_parity(self, variant):
        # evaluate_mask_ap / MaskFormerTask 会传入 (1, H, W) 目标掩码（旧实现靠 numpy
        # 广播兼容）；新实现显式 squeeze 前导单例维，数值须与旧实现一致。
        rng = np.random.default_rng(31)
        pred, gt = _overlap_pair(rng, 16, 16, num_classes=2, n_instances=4)
        pm = pred[0].unsqueeze(1) if variant == "both_singleton" else pred[0]
        gm = gt[0].unsqueeze(1)
        batches = [((pm, pred[1], pred[2]), (gm, gt[1]))]
        legacy = _run_metric(LegacyMaskAveragePrecision(2), batches)
        got = _run_metric(MaskAveragePrecision(2), batches)
        _assert_same(got, legacy, variant)

    def test_out_of_range_labels_filtered_like_legacy(self):
        rng = np.random.default_rng(41)
        pred, gt = _overlap_pair(rng, 16, 16, num_classes=2, n_instances=3)
        # 追加越界/负标签预测：旧实现静默过滤（0 <= c < num_classes），新实现保持。
        extra_mask = torch.zeros((1, 16, 16), dtype=torch.bool)
        extra_mask[0, 12:15, 12:15] = True
        pred_bad = (
            torch.cat([pred[0], extra_mask, extra_mask]),
            torch.cat([pred[1], torch.tensor([0.99, 0.98])]),
            torch.cat([pred[2], torch.tensor([2, -1], dtype=torch.long)]),
        )
        batches = [(pred_bad, gt)]
        legacy = _run_metric(LegacyMaskAveragePrecision(2), batches)
        got = _run_metric(MaskAveragePrecision(2), batches)
        _assert_same(got, legacy, "out-of-range labels")

    def test_repeated_compute_is_deterministic(self):
        rng = np.random.default_rng(51)
        batches = [_overlap_pair(rng, 16, 16, num_classes=2, n_instances=4)]
        metric = MaskAveragePrecision(2)
        for pred, gt in batches:
            metric.update([pred[0]], [pred[1]], [pred[2]], [gt[0]], [gt[1]])
        first = metric.compute()
        second = metric.compute()
        assert first == second
        legacy = _run_metric(LegacyMaskAveragePrecision(2), batches)
        _assert_same(first, legacy)


# ---------------------------------------------------------------------------
# 可观测断言：IoU 只算一次、阈值复用、包围盒粗筛、不常驻全分辨率掩码
# ---------------------------------------------------------------------------


class TestCachingObservability:
    def test_iou_matrix_computed_once_and_reused_across_thresholds(self, monkeypatch):
        # 2 图 × 2 类，每类每图 2 pred + 2 gt：应恰好构建 4 个 (P,G) 矩阵。
        batches = [_two_class_batch(), _two_class_batch()]
        calls = []
        original = MaskAveragePrecision._compute_iou_matrix

        def spy(self, p_masks, g_masks):
            calls.append((len(p_masks), len(g_masks)))
            return original(self, p_masks, g_masks)

        monkeypatch.setattr(MaskAveragePrecision, "_compute_iou_matrix", spy)

        metric = MaskAveragePrecision(num_classes=2)
        for pred, gt in batches:
            metric.update([pred[0]], [pred[1]], [pred[2]], [gt[0]], [gt[1]])
        assert calls == [(2, 2), (2, 2), (2, 2), (2, 2)]
        assert metric._iou_matrix_calls == 4
        assert metric._iou_pairs_total == 16  # 4 组 × 2×2

        # 修复前会对每个 IoU 阈值重算；修复后 compute（含 10 档 + 0.5/0.75）
        # 不再调用 IoU 计算，也不调用旧 mask_iou。
        def _boom(*args, **kwargs):  # pragma: no cover - 命中即失败
            raise AssertionError("compute 不应重新计算 IoU（应复用缓存矩阵）")

        monkeypatch.setattr("dvisionix.metrics.segmentation.mask_iou", _boom)
        result = metric.compute()
        assert len(calls) == 4
        assert metric._iou_matrix_calls == 4
        assert set(result) == {"mask_mAP", "mask_mAP_50", "mask_mAP_75"}
        metric.compute()
        assert len(calls) == 4

        # 12 挡自定义阈值与 10 挡默认阈值都不增加矩阵构建次数。
        calls_before = len(calls)
        many = MaskAveragePrecision(
            num_classes=2, iou_thresholds=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
        )
        for pred, gt in batches:
            many.update([pred[0]], [pred[1]], [pred[2]], [gt[0]], [gt[1]])
        assert len(calls) - calls_before == 4
        assert many._iou_matrix_calls == 4
        many.compute()
        assert many._iou_matrix_calls == 4
        assert len(calls) - calls_before == 4

    def test_bbox_prefilter_skips_disjoint_pairs_and_matches_mask_iou(self):
        metric = MaskAveragePrecision(num_classes=1)
        h = w = 16
        p1 = np.zeros((h, w), dtype=bool)
        p1[0:4, 0:4] = True
        p2 = np.zeros((h, w), dtype=bool)
        p2[10:14, 10:14] = True
        g1 = np.zeros((h, w), dtype=bool)
        g1[1:5, 1:5] = True
        # g2 与 p1/p2 的包围盒都不相交
        g2 = np.zeros((h, w), dtype=bool)
        g2[10:12, 0:2] = True

        matrix = metric._compute_iou_matrix([p1, p2], [g1, g2])
        assert metric._iou_pairs_total == 4
        # p1-g1 相交；p2-g2: p2 行 10:14，g2 行 10:12、列 0:2 vs p2 列 10:14 → 不相交
        # p1-g2、p2-g1 也不相交 → 只有 1 对进入交集运算。
        assert metric._iou_pairs_evaluated == 1
        for i, p in enumerate([p1, p2]):
            for j, g in enumerate([g1, g2]):
                assert matrix[i, j] == _legacy_mask_iou(p, g)

        # 全部包围盒不相交：粗暴筛掉全部对，矩阵全 0。
        metric2 = MaskAveragePrecision(num_classes=1)
        disjoint = metric2._compute_iou_matrix([p1, p2], [g2, g2])
        assert metric2._iou_pairs_evaluated == 0
        assert np.array_equal(disjoint, np.zeros((2, 2)))

    def test_no_full_resolution_masks_retained(self):
        batches = [_two_class_batch(), _two_class_batch()]
        metric = MaskAveragePrecision(num_classes=2)
        for pred, gt in batches:
            metric.update([pred[0]], [pred[1]], [pred[2]], [gt[0]], [gt[1]])

        arrays = list(_iter_arrays(metric.__dict__))
        assert arrays, "应缓存 (P,G) IoU 矩阵"
        assert all(a.dtype == np.float64 for a in arrays)
        # 仅保留 2×2 的 IoU 矩阵（4 组），不存在 16×16 全分辨率 bool 掩码。
        assert len(arrays) == 4
        assert all(a.shape == (2, 2) for a in arrays)
        total_bytes = sum(a.nbytes for a in arrays)
        assert total_bytes == 4 * 2 * 2 * 8

        for c in range(2):
            for det in metric.detections[c]:
                assert set(det) == {"image_id", "score", "row"}
            for ann in metric.annotations[c]:
                assert set(ann) == {"image_id", "col"}


# ---------------------------------------------------------------------------
# 性能/内存基准（slow）
# ---------------------------------------------------------------------------


def _benchmark_inputs(n_images=4, n_instances=20, size=512, num_classes=2):
    """4 图 × 20 实例 × 512² 的高分辨率多实例 mask 输入（pred 与 gt 错位 5px）。"""

    def make_batch(shift, seed):
        rng = np.random.default_rng(seed)
        masks, labels, scores = [], [], []
        for k in range(n_instances):
            m = np.zeros((size, size), dtype=bool)
            gy, gx = divmod(k, 5)
            h, w = size // 4, size // 5
            y0 = gy * h + 10 + shift
            x0 = gx * w + 10 + shift
            y1 = min(y0 + h - 20, size)
            x1 = min(x0 + w - 20, size)
            m[y0:y1, x0:x1] = True
            masks.append(torch.from_numpy(m))
            labels.append(k % num_classes)
            scores.append(float(rng.uniform(0.3, 0.99)))
        return torch.stack(masks), torch.tensor(scores), torch.tensor(labels)

    preds = [make_batch(0, i) for i in range(n_images)]
    gts = [make_batch(5, 100 + i) for i in range(n_images)]
    return [(preds[i], gts[i]) for i in range(n_images)]


def _time_run(metric_cls, batches):
    start = time.perf_counter()
    metric = metric_cls(num_classes=2)
    for pred, gt in batches:
        metric.update([pred[0]], [pred[1]], [pred[2]], [gt[0]], [gt[1]])
    result = metric.compute()
    return time.perf_counter() - start, result


def _memory_run(metric_cls, batches):
    tracemalloc.start()
    try:
        metric = metric_cls(num_classes=2)
        for pred, gt in batches:
            metric.update([pred[0]], [pred[1]], [pred[2]], [gt[0]], [gt[1]])
        metric.compute()
        # 采样时 metric 仍存活（常驻状态计入 current）
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return current, peak


@pytest.mark.slow
def test_benchmark_speedup_and_memory_4x20x512():
    """4 图 × 20 实例 × 512²：修复后耗时 ≤ 修复前 1/5，内存显著下降。"""
    batches = _benchmark_inputs()

    legacy_time, legacy_result = _time_run(LegacyMaskAveragePrecision, batches)
    new_time, new_result = _time_run(MaskAveragePrecision, batches)
    assert set(new_result) == set(legacy_result)
    for key in legacy_result:
        assert new_result[key] == pytest.approx(legacy_result[key], abs=1e-12), key

    legacy_current, legacy_peak = _memory_run(LegacyMaskAveragePrecision, batches)
    new_current, new_peak = _memory_run(MaskAveragePrecision, batches)

    speedup = legacy_time / new_time if new_time > 0 else float("inf")
    print(
        "\n[MaskAP benchmark 4x20x512] "
        f"legacy={legacy_time:.3f}s new={new_time:.3f}s speedup={speedup:.1f}x; "
        f"legacy mem current={legacy_current / 1e6:.2f}MB peak={legacy_peak / 1e6:.2f}MB; "
        f"new mem current={new_current / 1e6:.2f}MB peak={new_peak / 1e6:.2f}MB"
    )
    assert speedup >= 5.0, f"耗时仅加速 {speedup:.1f}x（要求 ≥5x）"
    assert (
        new_current <= legacy_current / 5.0
    ), f"常驻内存 {new_current / 1e6:.2f}MB 未降到旧实现 {legacy_current / 1e6:.2f}MB 的 1/5"
    assert (
        new_peak <= legacy_peak / 5.0
    ), f"峰值内存 {new_peak / 1e6:.2f}MB 未降到旧实现 {legacy_peak / 1e6:.2f}MB 的 1/5"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
