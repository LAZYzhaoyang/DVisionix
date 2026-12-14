# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-038 回归测试：全景匹配边界严格 IoU>0.5 + SQ 聚合对齐 COCO 口径。
"""BUG-038 回归测试：PanopticQuality 匹配边界与 SQ 聚合口径。

修复前的问题（``dvisionix/metrics/panoptic.py``）：

1. 匹配条件写成 ``iou >= 0.5``（定义要求严格 ``> 0.5``）→ 边界 IoU=0.5 的预测被计为
   TP，PQ / SQ / RQ 全部偏乐观；
2. 总体 SQ 只对 ``TP > 0`` 的类别做宏平均，跳过「有 FP/FN 但 TP=0」的类别；COCO
   panopticapi 的 ``pq_average`` 对「有 GT 或预测的类别」（``TP+FP+FN>0``）统一取宏
   平均，其中 ``TP=0`` 的类 ``SQ_c=0`` 且仍进入分母。

本文件用 IoU 精确可控的矩形 id 图手算 PQ / SQ / RQ 并与 COCO 风格参考实现（按
``pq_compute_single_core`` 的逐像素交集 + ``pq_average`` 公式，忽略越界类别 id 作为
背景填充）对拍。修复前：边界用例会多算 TP；多类含零 TP 类用例的 SQ 会偏高。
"""

from collections import defaultdict

import numpy as np
import pytest
import torch

from dvisionix.metrics import PanopticQuality

ID_SCALE = 1000
#: 类别 9：>= num_categories 时被指标忽略，用作画布填充（模拟未标注/void 背景）
FILLER = 9 * ID_SCALE


def _canvas(shape, fill=FILLER):
    return np.full(shape, fill, dtype=np.int64)


def _rect(ids, y0, y1, x0, x1, value):
    ids[y0:y1, x0:x1] = value
    return ids


def _run(preds, gts, num_categories):
    metric = PanopticQuality(num_categories=num_categories, id_scale=ID_SCALE)
    for pred, gt in zip(preds, gts):
        metric.update(torch.from_numpy(pred), torch.from_numpy(gt))
    return metric.compute()


def _coco_reference_pq(pairs, num_categories, id_scale=ID_SCALE):
    """COCO panopticapi 口径的朴素参考实现（逐像素交集 + ``pq_average``）。

    对应 ``panopticapi/evaluation.py`` 的 ``pq_compute_single_core``（无 crowd / void
    的简化：``category_id >= num_categories`` 的像素视为不参与统计的背景）与
    ``pq_average``：

    - 同类别同图、``IoU > 0.5`` 的 (pred, gt) 段对计 TP 并累加 IoU；
    - 未匹配的 GT 计 FN、未匹配的 pred 计 FP；
    - 仅对 ``TP + FP + FN > 0`` 的类别取宏平均，``TP=0`` 的类 ``SQ_c=0`` 但仍计入
      分母。
    """
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    iou_sum = defaultdict(float)
    present = set()

    for pred, gt in pairs:
        pred_ids, pred_counts = np.unique(pred, return_counts=True)
        gt_ids, gt_counts = np.unique(gt, return_counts=True)
        pred_area = dict(zip(pred_ids.tolist(), pred_counts.tolist()))
        gt_area = dict(zip(gt_ids.tolist(), gt_counts.tolist()))
        pred_cat = {i: i // id_scale for i in pred_area}
        gt_cat = {i: i // id_scale for i in gt_area}
        pred_in = {i for i, c in pred_cat.items() if 0 <= c < num_categories}
        gt_in = {i for i, c in gt_cat.items() if 0 <= c < num_categories}
        present |= {pred_cat[i] for i in pred_in} | {gt_cat[i] for i in gt_in}

        inter_map = {}
        for g, p in zip(gt.ravel().tolist(), pred.ravel().tolist()):
            inter_map[(g, p)] = inter_map.get((g, p), 0) + 1

        matched_gt, matched_pred = set(), set()
        for (g, p), inter in inter_map.items():
            if g not in gt_in or p not in pred_in:
                continue
            if gt_cat[g] != pred_cat[p]:
                continue
            union = pred_area[p] + gt_area[g] - inter
            iou = inter / union if union > 0 else 0.0
            if iou > 0.5:
                c = gt_cat[g]
                tp[c] += 1
                iou_sum[c] += iou
                matched_gt.add(g)
                matched_pred.add(p)
        for g in gt_in:
            if g not in matched_gt:
                fn[gt_cat[g]] += 1
        for p in pred_in:
            if p not in matched_pred:
                fp[pred_cat[p]] += 1

    cats = sorted(c for c in present if tp[c] + fp[c] + fn[c] > 0)
    if not cats:
        return {"PQ": 0.0, "SQ": 0.0, "RQ": 0.0}
    pq = sq = rq = 0.0
    for c in cats:
        denom = tp[c] + 0.5 * fp[c] + 0.5 * fn[c]
        pq += iou_sum[c] / denom
        rq += tp[c] / denom
        sq += iou_sum[c] / tp[c] if tp[c] > 0 else 0.0
    n = float(len(cats))
    return {"PQ": float(pq / n), "SQ": float(sq / n), "RQ": float(rq / n)}


def _random_panoptic(rng, size=32, n_instances=7, n_categories=3):
    """随机放置矩形实例（含越界类别填充背景），返回 (pred, gt) 的 id 图对列表。"""

    def build(dy, dx):
        ids = _canvas((size, size))
        for k in range(n_instances):
            cat = k % n_categories
            h = int(rng.integers(size // 8, size // 3))
            w = int(rng.integers(size // 8, size // 3))
            y0 = int(rng.integers(0, max(1, size - h)))
            x0 = int(rng.integers(0, max(1, size - w)))
            y1 = min(y0 + h + dy, size)
            x1 = min(x0 + w + dx, size)
            ids[y0:y1, x0:x1] = cat * ID_SCALE + (k + 1)
        return ids

    return build(2, 2), build(0, 0)


class TestMatchingBoundary:
    """匹配必须严格 IoU > 0.5；边界 IoU=0.5 计入 FP/FN。"""

    def test_iou_exactly_half_is_not_tp(self):
        # pred: 左 2x2 = 4 px (id=1)、右 2x2 = 4 px (id=2)；gt: 整幅 2x4 = 8 px (id=1)。
        # 两个 pred 段与唯一 GT 段的 IoU 都恰好 = 4 / (4 + 8 - 4) = 0.5。
        pred = _canvas((2, 4), fill=0)
        _rect(pred, 0, 2, 0, 2, 1)
        _rect(pred, 0, 2, 2, 4, 2)
        gt = _canvas((2, 4), fill=0)
        _rect(gt, 0, 2, 0, 4, 1)

        metric = PanopticQuality(num_categories=1, id_scale=ID_SCALE)
        iou = metric._iou_matrix([pred == 1, pred == 2], [gt == 1])
        assert iou[0, 0] == pytest.approx(0.5, abs=1e-12)
        assert iou[1, 0] == pytest.approx(0.5, abs=1e-12)

        metric.update(torch.from_numpy(pred), torch.from_numpy(gt))
        result = metric.compute()
        # 严格 > 0.5：TP=0、FP=2、FN=1 → 三项全 0。
        # 修复前（>= 0.5）会匹配 1 个 TP：PQ=1/3、SQ=0.5、RQ=2/3。
        assert result == pytest.approx({"PQ": 0.0, "SQ": 0.0, "RQ": 0.0}, abs=1e-12)

    def test_iou_above_half_is_tp(self):
        # 两对实例 IoU 均为 2/3 > 0.5：pred1(4 px) ⊂ gt1(6 px)；gt2(4 px) ⊂ pred2(6 px)。
        pred = _canvas((2, 5), fill=0)
        _rect(pred, 0, 2, 0, 2, 1)  # 4 px
        _rect(pred, 0, 2, 2, 5, 2)  # 6 px
        gt = _canvas((2, 5), fill=0)
        _rect(gt, 0, 2, 0, 3, 1)  # 6 px
        _rect(gt, 0, 2, 3, 5, 2)  # 4 px

        result = _run([pred], [gt], num_categories=1)
        # cat0：TP=2、FP=0、FN=0，iou_sum=2/3+2/3=4/3 → PQ=SQ=(4/3)/2=2/3，RQ=1。
        assert result["PQ"] == pytest.approx(2 / 3, abs=1e-12)
        assert result["SQ"] == pytest.approx(2 / 3, abs=1e-12)
        assert result["RQ"] == pytest.approx(1.0, abs=1e-12)


class TestHandCalculatedPQ:
    """手算样例：多个 TP/FP/FN + 零 TP 类别计入 SQ 宏平均分母。"""

    @staticmethod
    def _pair():
        # 图 1（4x10）：类别 0 一个 TP(IoU=0.8) + 一个 FP；类别 1 一个 TP(IoU=0.6)。
        pred1 = _canvas((4, 10))
        _rect(pred1, 0, 2, 0, 4, 1)  # cat0 inst1：8 px
        _rect(pred1, 0, 2, 4, 5, 2)  # cat0 inst2：2 px（与 gt cat0 交集 2 → IoU 0.2 → FP）
        _rect(pred1, 2, 4, 2, 10, 1001)  # cat1 inst1：16 px
        gt1 = _canvas((4, 10))
        _rect(gt1, 0, 2, 0, 5, 1)  # cat0 inst1：10 px
        _rect(gt1, 2, 4, 0, 8, 1001)  # cat1 inst1：16 px

        # 图 2（2x6）：类别 0 只有 GT（FN=1）；类别 1 只有 pred（FP=1）；类别 2 只有 pred（FP=1）。
        pred2 = _canvas((2, 6))
        _rect(pred2, 0, 2, 0, 2, 1001)  # cat1 FP
        _rect(pred2, 0, 2, 2, 4, 2001)  # cat2 FP
        gt2 = _canvas((2, 6))
        _rect(gt2, 0, 2, 0, 3, 1)  # cat0 FN
        return [(pred1, gt1), (pred2, gt2)]

    def test_pq_sq_rq_hand_calculated(self):
        pairs = self._pair()
        result = _run([p for p, _ in pairs], [g for _, g in pairs], num_categories=3)

        # 逐类统计（手算）：
        #   cat0: TP=1, FP=1, FN=1, iou_sum=0.8 → denom=2.0
        #         PQ=0.8/2=0.4, SQ=0.8, RQ=1/2=0.5
        #   cat1: TP=1, FP=1, FN=0, iou_sum=0.6 → denom=1.5
        #         PQ=0.6/1.5=0.4, SQ=0.6, RQ=1/1.5=2/3
        #   cat2: TP=0, FP=1, FN=0, iou_sum=0.0 → denom=0.5
        #         PQ=0, SQ=0（仍进入 SQ 宏平均分母）, RQ=0
        # 仅对有 GT 或预测的 3 个类别平均：
        #   PQ = (0.4 + 0.4 + 0) / 3
        #   SQ = (0.8 + 0.6 + 0) / 3
        #   RQ = (0.5 + 2/3 + 0) / 3
        assert result["PQ"] == pytest.approx(0.8 / 3, abs=1e-12)
        assert result["SQ"] == pytest.approx(1.4 / 3, abs=1e-12)
        assert result["RQ"] == pytest.approx((0.5 + 2.0 / 3.0) / 3, abs=1e-12)

    def test_sq_includes_zero_tp_category(self):
        """修复前 SQ 只对 TP>0 的类别平均（(0.8+0.6)/2=0.7）；修复后应为 1.4/3。"""
        pairs = self._pair()
        result = _run([p for p, _ in pairs], [g for _, g in pairs], num_categories=3)
        assert result["SQ"] == pytest.approx(1.4 / 3, abs=1e-12)
        assert result["SQ"] != pytest.approx(0.7, abs=1e-9)

    def test_absent_categories_are_not_averaged(self):
        """num_categories 中从未出现的类别不进入 PQ/SQ/RQ 宏平均。"""
        pred = _canvas((2, 4), fill=0)
        _rect(pred, 0, 2, 0, 4, 1)
        gt = pred.copy()
        result = _run([pred], [gt], num_categories=5)
        assert result == pytest.approx({"PQ": 1.0, "SQ": 1.0, "RQ": 1.0}, abs=1e-12)


class TestMultipleTP:
    def test_iou_sum_over_tp_for_multiple_tps(self):
        # 两图同类各一个 TP：图 1 IoU = 0.8；图 2 pred 右移 1 列，IoU = 8/12 = 2/3。
        pred1 = _canvas((2, 6))
        _rect(pred1, 0, 2, 0, 4, 1)  # 8 px
        gt1 = _canvas((2, 6))
        _rect(gt1, 0, 2, 0, 5, 1)  # 10 px

        pred2 = _canvas((2, 6))
        _rect(pred2, 0, 2, 1, 6, 1)  # 10 px
        gt2 = _canvas((2, 6))
        _rect(gt2, 0, 2, 0, 5, 1)  # 10 px

        result = _run([pred1, pred2], [gt1, gt2], num_categories=1)
        # cat0: TP=2, FP=0, FN=0, iou_sum = 4/5 + 2/3 = 22/15
        # SQ = (22/15)/2 = 11/15；PQ = SQ * RQ = 11/15；RQ = 1。
        assert result["SQ"] == pytest.approx(11 / 15, abs=1e-12)
        assert result["PQ"] == pytest.approx(11 / 15, abs=1e-12)
        assert result["RQ"] == pytest.approx(1.0, abs=1e-12)

    def test_matches_coco_reference_random(self):
        for seed in range(8):
            rng = np.random.default_rng(seed)
            pairs = [_random_panoptic(rng) for _ in range(2)]
            got = _run([p for p, _ in pairs], [g for _, g in pairs], num_categories=3)
            expected = _coco_reference_pq(pairs, num_categories=3)
            for key in ("PQ", "SQ", "RQ"):
                assert got[key] == pytest.approx(
                    expected[key], abs=1e-12
                ), f"seed={seed} {key}: {got[key]} != {expected[key]}"

    def test_matches_coco_reference_boundary_pairs(self):
        # 边界/正常/未匹配混合样例（手算 + 与 COCO 参考对拍）：
        # 图 4x8，类别 0：pred1(4 px) vs gt1(8 px) IoU=0.5 边界 → 不匹配（FP/FN）；
        # pred2(8 px, 列 4:8) vs gt2(6 px, 列 5:8) → IoU=6/8=0.75 匹配（TP）。
        # 类别 1：pred(8 px, 列 0:4) vs gt(8 px, 列 1:5) → IoU=6/10=0.6 匹配（TP）。
        pred = _canvas((4, 8))
        _rect(pred, 0, 2, 0, 2, 1)  # cat0 inst1：4 px
        _rect(pred, 0, 2, 4, 8, 2)  # cat0 inst2：8 px
        _rect(pred, 2, 4, 0, 4, 1001)  # cat1 inst1：8 px
        gt = _canvas((4, 8))
        _rect(gt, 0, 2, 0, 4, 1)  # cat0 inst1：8 px
        _rect(gt, 0, 2, 5, 8, 2)  # cat0 inst2：6 px
        _rect(gt, 2, 4, 1, 5, 1001)  # cat1 inst1：8 px

        pairs = [(pred, gt)]
        got = _run([pred], [gt], num_categories=2)
        expected = _coco_reference_pq(pairs, num_categories=2)
        for key in ("PQ", "SQ", "RQ"):
            assert got[key] == pytest.approx(expected[key], abs=1e-12)
        # 手算：
        #   cat0: TP=1 (0.75), FP=1, FN=1 → denom=2.0, PQ=0.375, SQ=0.75, RQ=0.5
        #   cat1: TP=1 (0.6), FP=0, FN=0 → denom=1.0, PQ=0.6, SQ=0.6, RQ=1.0
        #   PQ=(0.375+0.6)/2=0.4875, SQ=(0.75+0.6)/2=0.675, RQ=(0.5+1)/2=0.75
        assert got["PQ"] == pytest.approx(0.4875, abs=1e-12)
        assert got["SQ"] == pytest.approx(0.675, abs=1e-12)
        assert got["RQ"] == pytest.approx(0.75, abs=1e-12)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
