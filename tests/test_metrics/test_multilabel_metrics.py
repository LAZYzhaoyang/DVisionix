# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-041 回归测试：多标签专用指标 + multi_label 任务拒绝单标签指标。
"""BUG-041 回归测试：多标签专用指标与 ``MultiLabelTask`` 指标兼容性校验。

修复前的问题：

- ``MultiLabelTask`` 的 targets 是 ``(B, K)`` 多热矩阵，但任务未提供默认指标，且允许
  配置单标签分类指标（``accuracy`` / ``precision`` / ``recall`` / ``f1_score`` /
  ``top_k_accuracy`` / ``classification_metrics``）—— ``Accuracy`` 取 argmax 后与
  ``(B, K)`` 广播错算或抛形状错误，``Precision`` 构造混淆矩阵索引时越界/抛
  ``IndexError``；
- 没有多标签专用的 precision / recall / per-class AP 指标。

修复后：

- 新增 ``MultiLabelAccuracy``（exact-match / subset 与 hamming）、
  ``MultiLabelPrecision`` / ``MultiLabelRecall`` / ``MultiLabelF1Score``
  （micro / macro / weighted / none）、``MultiLabelAveragePrecision``（逐类 AP 与宏平均
  mAP），注册到 ``METRICS`` 并提供 ``multi_label`` 预设（``get_preset_metrics`` /
  ``MultiLabelMetrics``）；
- ``MultiLabelTask`` 未配置 metrics 时默认使用多标签预设；显式配置内置单标签/非多标签
  指标时在**构建期**抛 ``ConfigError`` 并列出可用多标签指标。

本文件用手算样例锁定数值（含全 0 预测、全 1 预测、部分命中、全 0 标签、未定义类），
并通过 Trainer 1 epoch 验证默认指标可产出合理日志键。
"""

import math

import pytest
import torch
from torch.utils.data import DataLoader

from dvisionix.errors import ConfigError
from dvisionix.metrics import (
    BaseMetric,
    MetricCollection,
    MultiLabelAccuracy,
    MultiLabelAveragePrecision,
    MultiLabelF1Score,
    MultiLabelMetrics,
    MultiLabelPrecision,
    MultiLabelRecall,
    build_metric,
    get_preset_metrics,
)
from dvisionix.registry import METRICS
from dvisionix.training import MultiLabelTask, Trainer, build_task
from tests.fixtures.isolated_models import IsolatedSimpleCNN

pytestmark = pytest.mark.unit


def _logits_from_preds(preds):
    """0/1 预测矩阵 -> 确定性 logits（±10，sigmoid 后远离 0.5 阈值）。"""
    arr = torch.tensor(preds, dtype=torch.float32)
    return torch.where(arr > 0.5, torch.full_like(arr, 10.0), torch.full_like(arr, -10.0))


# 手算样例（K=4，标签 3 从未出现）：
#   preds / targets
#   [1,0,0,0] / [1,0,0,0]   -> 样本 0 完全命中；class0 TP
#   [1,1,0,0] / [1,0,0,0]   -> class0 TP；class1 FP
#   [0,0,1,0] / [0,1,1,0]   -> class1 FN；class2 TP
#   [0,1,1,0] / [0,1,0,0]   -> class1 TP；class2 FP
# 逐类：c0 TP=2 FP=0 FN=0；c1 TP=1 FP=1 FN=1；c2 TP=1 FP=1 FN=0；c3 全 0（不活跃）
SAMPLE_PREDS = [
    [1, 0, 0, 0],
    [1, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 1, 1, 0],
]
SAMPLE_TARGETS = [
    [1, 0, 0, 0],
    [1, 0, 0, 0],
    [0, 1, 1, 0],
    [0, 1, 0, 0],
]


class TestMultiLabelAccuracy:
    def test_exact_match_hand_calculated(self):
        # 4 个样本中仅样本 0 的 4 个标签全部正确 → exact-match = 1/4。
        m = MultiLabelAccuracy(num_classes=4)
        m.update(_logits_from_preds(SAMPLE_PREDS), torch.tensor(SAMPLE_TARGETS))
        assert m.compute() == pytest.approx(0.25, abs=1e-12)

    def test_hamming_hand_calculated(self):
        # 逐标签命中：4 + 3 + 3 + 3 = 13 / 16。
        m = MultiLabelAccuracy(num_classes=4, mode="hamming")
        m.update(_logits_from_preds(SAMPLE_PREDS), torch.tensor(SAMPLE_TARGETS))
        assert m.compute() == pytest.approx(13 / 16, abs=1e-12)

    def test_subset_alias_for_exact(self):
        m = MultiLabelAccuracy(num_classes=4, mode="subset")
        assert m.mode == "exact"
        m.update(_logits_from_preds(SAMPLE_PREDS), torch.tensor(SAMPLE_TARGETS))
        assert m.compute() == pytest.approx(0.25, abs=1e-12)

    def test_all_zero_and_all_one_predictions(self):
        targets = torch.tensor([[0, 0, 0], [1, 1, 0]], dtype=torch.float32)
        # 全 0 预测：样本 0 完全正确（target 也全 0），样本 1 错 → exact = 1/2。
        zeros = torch.full_like(targets, -10.0)
        m = MultiLabelAccuracy(num_classes=3)
        m.update(zeros, targets)
        assert m.compute() == pytest.approx(0.5, abs=1e-12)
        h = MultiLabelAccuracy(num_classes=3, mode="hamming")
        h.update(zeros, targets)
        # 逐位：样本 0 全对 3；样本 1 target 2 个正例 → 对 1 个（第 3 位） → 4/6。
        assert h.compute() == pytest.approx(4 / 6, abs=1e-12)

        # 全 1 预测：样本 0 全错（target 全 0），样本 1 的 2 个正例命中、1 个负例错 → exact=0。
        ones = torch.full_like(targets, 10.0)
        m1 = MultiLabelAccuracy(num_classes=3)
        m1.update(ones, targets)
        assert m1.compute() == 0.0
        h1 = MultiLabelAccuracy(num_classes=3, mode="hamming")
        h1.update(ones, targets)
        # 样本 0 三位全错；样本 1 两位对（正例）+ 一位错 → 2/6。
        assert h1.compute() == pytest.approx(2 / 6, abs=1e-12)

    def test_accumulation_across_batches(self):
        logits = _logits_from_preds(SAMPLE_PREDS)
        targets = torch.tensor(SAMPLE_TARGETS)
        single = MultiLabelAccuracy(num_classes=4)
        single.update(logits, targets)
        split = MultiLabelAccuracy(num_classes=4)
        split.update(logits[:2], targets[:2])
        split.update(logits[2:], targets[2:])
        assert split.compute() == pytest.approx(single.compute(), abs=1e-12)

    def test_from_logits_false_and_custom_threshold(self):
        # 概率输入 + 阈值 0.65：[[0.6,0.4],[0.7,0.2]] -> preds [[0,0],[1,0]]。
        probs = torch.tensor([[0.6, 0.4], [0.7, 0.2]], dtype=torch.float32)
        targets = torch.tensor([[1, 0], [1, 1]], dtype=torch.float32)
        m = MultiLabelAccuracy(num_classes=2, threshold=0.65, from_logits=False, mode="hamming")
        m.update(probs, targets)
        # 逐位命中：样本 0 第二位对（1/2），样本 1 第一位对（1/2）→ 2/4。
        assert m.compute() == pytest.approx(0.5, abs=1e-12)

    def test_empty_state_and_empty_batch(self):
        m = MultiLabelAccuracy(num_classes=3)
        assert m.compute() == 0.0
        m.update(torch.zeros(0, 3), torch.zeros(0, 3))
        assert m.compute() == 0.0

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="mode"):
            MultiLabelAccuracy(mode="unknown")


class TestMultiLabelPrecisionRecallF1:
    """手算样例：c0 TP=2 FP=0 FN=0；c1 TP=1 FP=1 FN=1；c2 TP=1 FP=1 FN=0；c3 不活跃。"""

    logits = _logits_from_preds(SAMPLE_PREDS)
    targets = torch.tensor(SAMPLE_TARGETS)

    @pytest.mark.parametrize(
        "metric_cls,kind,macro,micro,weighted,none",
        [
            (
                MultiLabelPrecision,
                "precision",
                2 / 3,
                2 / 3,
                0.7,
                [1.0, 0.5, 0.5, 0.0],
            ),
            (
                MultiLabelRecall,
                "recall",
                5 / 6,
                4 / 5,
                4 / 5,
                [1.0, 0.5, 1.0, 0.0],
            ),
            (
                MultiLabelF1Score,
                "f1",
                13 / 18,
                8 / 11,
                11 / 15,
                [1.0, 0.5, 2 / 3, 0.0],
            ),
        ],
    )
    def test_all_averages_hand_calculated(self, metric_cls, kind, macro, micro, weighted, none):
        for average, expected in (
            ("macro", macro),
            ("micro", micro),
            ("weighted", weighted),
        ):
            m = metric_cls(num_classes=4, average=average)
            m.update(self.logits, self.targets)
            assert m.compute() == pytest.approx(expected, abs=1e-12), (kind, average)

        m_none = metric_cls(num_classes=4, average="none")
        m_none.update(self.logits, self.targets)
        got_none = m_none.compute()
        assert isinstance(got_none, list) and len(got_none) == 4
        assert got_none == pytest.approx(none, abs=1e-12), (kind, "none")

    def test_accumulation_across_batches(self):
        for metric_cls in (MultiLabelPrecision, MultiLabelRecall, MultiLabelF1Score):
            single = metric_cls(num_classes=4, average="macro")
            single.update(self.logits, self.targets)
            split = metric_cls(num_classes=4, average="macro")
            split.update(self.logits[:2], self.targets[:2])
            split.update(self.logits[2:], self.targets[2:])
            assert split.compute() == pytest.approx(single.compute(), abs=1e-12)

    def test_all_zero_predictions(self):
        # 全 0 预测、targets 含正例：所有活跃类 TP=0 → P/R/F1 全 0。
        zeros = torch.full_like(self.targets, -10.0)
        for metric_cls in (MultiLabelPrecision, MultiLabelRecall, MultiLabelF1Score):
            for average in ("micro", "macro", "weighted"):
                m = metric_cls(num_classes=4, average=average)
                m.update(zeros, self.targets)
                assert m.compute() == 0.0, (metric_cls.__name__, average)
            m_none = metric_cls(num_classes=4, average="none")
            m_none.update(zeros, self.targets)
            assert m_none.compute() == [0.0, 0.0, 0.0, 0.0]

    def test_all_zero_targets(self):
        # 全 0 targets：与全 0 预测一致时 precision/recall 无正例 → 0（无活跃类）。
        zeros = torch.zeros_like(self.targets)
        for metric_cls in (MultiLabelPrecision, MultiLabelRecall, MultiLabelF1Score):
            m = metric_cls(num_classes=4, average="macro")
            m.update(zeros, zeros)
            assert m.compute() == 0.0

    @pytest.mark.parametrize(
        "metric_cls,expected_macro,expected_micro,expected_weighted,expected_none",
        [
            # 全 1 预测（K=4）：c0 TP2 FP2；c1 TP2 FP2；c2 TP1 FP3；c3 FP4（活跃、TP=0）。
            # 注意 c3 从未出现在 GT 中，但被全 1 预测命中 → FP=4 成为活跃标签，
            # 进入 macro / weighted（weighted 权重 support=0 故不贡献数值）。
            (
                MultiLabelPrecision,
                5 / 16,
                5 / 16,
                9 / 20,
                [0.5, 0.5, 0.25, 0.0],
            ),
            (MultiLabelRecall, 3 / 4, 1.0, 1.0, [1.0, 1.0, 1.0, 0.0]),
            (
                MultiLabelF1Score,
                13 / 30,
                10 / 21,
                46 / 75,
                [2 / 3, 2 / 3, 2 / 5, 0.0],
            ),
        ],
    )
    def test_all_one_predictions(
        self,
        metric_cls,
        expected_macro,
        expected_micro,
        expected_weighted,
        expected_none,
    ):
        ones = torch.full_like(self.targets, 10.0)
        for average, expected in (
            ("macro", expected_macro),
            ("micro", expected_micro),
            ("weighted", expected_weighted),
        ):
            m = metric_cls(num_classes=4, average=average)
            m.update(ones, self.targets)
            assert m.compute() == pytest.approx(expected, abs=1e-12)
        m_none = metric_cls(num_classes=4, average="none")
        m_none.update(ones, self.targets)
        assert m_none.compute() == pytest.approx(expected_none, abs=1e-12)

    def test_from_logits_false_matches_logits_path(self):
        # 概率与等价的 logit 输入结果一致（ranking / 阈值都只依赖概率）。
        probs = torch.tensor(
            [[0.9, 0.1, 0.2], [0.4, 0.7, 0.3], [0.1, 0.2, 0.8]], dtype=torch.float32
        )
        targets = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=torch.float32)
        logits = torch.logit(probs)
        for metric_cls in (MultiLabelPrecision, MultiLabelRecall, MultiLabelF1Score):
            from_probs = metric_cls(num_classes=3, from_logits=False)
            from_probs.update(probs, targets)
            from_logits = metric_cls(num_classes=3, from_logits=True)
            from_logits.update(logits, targets)
            assert from_logits.compute() == pytest.approx(from_probs.compute(), abs=1e-12)

    def test_empty_state_and_fixed_classes_per_class(self):
        m = MultiLabelPrecision(num_classes=3, average="none")
        assert m.compute() == [0.0, 0.0, 0.0]
        m.update(torch.zeros(0, 3), torch.zeros(0, 3))
        assert m.compute() == [0.0, 0.0, 0.0]
        for metric_cls in (MultiLabelPrecision, MultiLabelRecall, MultiLabelF1Score):
            dynamic = metric_cls(num_classes=None)
            assert dynamic.compute() == 0.0
            dynamic.update(torch.zeros(0, 3), torch.zeros(0, 3))
            assert dynamic.compute() == 0.0

    def test_invalid_average_and_threshold_raise(self):
        for metric_cls in (MultiLabelPrecision, MultiLabelRecall, MultiLabelF1Score):
            with pytest.raises(ValueError, match="average"):
                metric_cls(num_classes=3, average="bad")
        with pytest.raises(ValueError, match="threshold"):
            MultiLabelPrecision(threshold=1.5)
        with pytest.raises(ValueError, match="from_logits"):
            MultiLabelPrecision(from_logits="yes")


class TestMultiLabelAveragePrecision:
    """手算样例：class0 排序 TP,FP,TP → AP=253/303；class1 排序 FP,FP,TP → AP=1/3。"""

    # from_logits=False：直接给概率（分数）
    scores = torch.tensor([[0.9, 0.2], [0.8, 0.9], [0.7, 0.8]], dtype=torch.float32)
    targets = torch.tensor([[1, 1], [0, 0], [1, 0]], dtype=torch.float32)

    def test_macro_and_per_class_hand_calculated(self):
        # class0: scores [0.9,0.8,0.7], labels [1,0,1] → recall [0.5,0.5,1.0]，
        #         precision [1,0.5,2/3]；101 点插值：51 个阈值取 1.0，50 个取 2/3：
        #         AP0 = (51 + 50*(2/3)) / 101 = 253/303。
        # class1: scores [0.2,0.9,0.8], labels [1,0,0] → TP 排最后，precision 恒 1/3；
        #         AP1 = 1/3。
        # mAP = (253/303 + 1/3) / 2 = 59/101。
        macro = MultiLabelAveragePrecision(num_classes=2, average="macro", from_logits=False)
        macro.update(self.scores, self.targets)
        assert macro.compute() == pytest.approx(59 / 101, abs=1e-12)

        per_class = MultiLabelAveragePrecision(num_classes=2, average="none", from_logits=False)
        per_class.update(self.scores, self.targets)
        assert per_class.compute() == pytest.approx([253 / 303, 1 / 3], abs=1e-12)

    def test_custom_recall_thresholds_hand_calculated(self):
        # recall_thresholds=[0, 0.5, 1.0]：
        # class0: 2 个阈值取 1.0，1 个取 2/3 → AP0 = 8/9；
        # class1: 每个阈值都取 1/3 → AP1 = 1/3；
        # mAP = (8/9 + 1/3)/2 = 11/18。
        m = MultiLabelAveragePrecision(
            num_classes=2,
            from_logits=False,
            recall_thresholds=[0.0, 0.5, 1.0],
        )
        m.update(self.scores, self.targets)
        assert m.compute() == pytest.approx(11 / 18, abs=1e-12)

    def test_from_logits_path_matches_probability_path(self):
        logits = torch.logit(self.scores)
        from_logits = MultiLabelAveragePrecision(num_classes=2, from_logits=True)
        from_logits.update(logits, self.targets)
        from_probs = MultiLabelAveragePrecision(num_classes=2, from_logits=False)
        from_probs.update(self.scores, self.targets)
        assert from_logits.compute() == pytest.approx(from_probs.compute(), abs=1e-12)

    def test_class_without_positive_gt_is_excluded_or_nan(self):
        # K=3；class2 在整个评估集没有正样本 GT：
        # class0 scores [0.9,0.1], labels [1,0] → AP=1.0；
        # class1 scores [0.8,0.7], labels [0,1] → 排序 FP,TP：precision [0,0.5]，
        #        recall [0,1] → 101 个阈值都取 0.5 → AP=0.5；
        # macro 只平均有正样本的 class0/class1 → (1.0+0.5)/2 = 0.75；
        # average="none" 返回 [1.0, 0.5, nan]。
        scores = torch.tensor([[0.9, 0.8, 0.1], [0.1, 0.7, 0.2]], dtype=torch.float32)
        targets = torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=torch.float32)
        macro = MultiLabelAveragePrecision(num_classes=3, average="macro", from_logits=False)
        macro.update(scores, targets)
        assert macro.compute() == pytest.approx(0.75, abs=1e-12)

        per_class = MultiLabelAveragePrecision(num_classes=3, average="none", from_logits=False)
        per_class.update(scores, targets)
        got = per_class.compute()
        assert got[0] == pytest.approx(1.0, abs=1e-12)
        assert got[1] == pytest.approx(0.5, abs=1e-12)
        assert math.isnan(got[2])

    def test_all_classes_without_positive_gt(self):
        scores = torch.tensor([[0.9, 0.2], [0.8, 0.1]], dtype=torch.float32)
        targets = torch.zeros_like(scores)
        macro = MultiLabelAveragePrecision(num_classes=2, average="macro", from_logits=False)
        macro.update(scores, targets)
        assert macro.compute() == 0.0
        per_class = MultiLabelAveragePrecision(num_classes=2, average="none", from_logits=False)
        per_class.update(scores, targets)
        got = per_class.compute()
        assert len(got) == 2 and all(math.isnan(v) for v in got)

    def test_empty_state_and_empty_batch(self):
        assert MultiLabelAveragePrecision(num_classes=2).compute() == 0.0
        assert MultiLabelAveragePrecision(num_classes=2, average="none").compute() == [
            0.0,
            0.0,
        ]
        m = MultiLabelAveragePrecision(num_classes=2)
        m.update(torch.zeros(0, 2), torch.zeros(0, 2))
        assert m.compute() == 0.0
        assert MultiLabelAveragePrecision(num_classes=None).compute() == 0.0

    def test_invalid_average_raises(self):
        with pytest.raises(ValueError, match="average"):
            MultiLabelAveragePrecision(num_classes=2, average="micro")


class TestShapeValidation:
    """多标签指标必须拒绝单标签形状/尺寸不一致输入并给出明确错误。"""

    def test_1d_targets_rejected_with_clear_message(self):
        logits = torch.randn(4, 3)
        targets = torch.tensor([0, 1, 2, 0])
        with pytest.raises(ValueError, match=r"\(B, K\)") as excinfo:
            MultiLabelAccuracy(num_classes=3).update(logits, targets)
        assert "多热" in str(excinfo.value)

    @pytest.mark.parametrize(
        "metric_cls",
        [
            MultiLabelAccuracy,
            MultiLabelPrecision,
            MultiLabelRecall,
            MultiLabelF1Score,
            MultiLabelAveragePrecision,
        ],
    )
    def test_mismatched_shapes_rejected(self, metric_cls):
        logits = torch.randn(4, 3)
        targets = torch.zeros(4, 4)
        with pytest.raises(ValueError, match="形状必须一致"):
            metric_cls(num_classes=3).update(logits, targets)

    def test_fixed_num_classes_mismatch_rejected(self):
        with pytest.raises(ValueError, match="K=4"):
            MultiLabelPrecision(num_classes=3).update(torch.randn(2, 4), torch.zeros(2, 4))

    def test_dynamic_num_classes_mismatch_rejected(self):
        m = MultiLabelPrecision(num_classes=None)
        m.update(torch.randn(2, 3), torch.zeros(2, 3))
        with pytest.raises(ValueError, match="不一致"):
            m.update(torch.randn(2, 4), torch.zeros(2, 4))

    def test_dynamic_num_classes_inferred(self):
        m = MultiLabelF1Score(num_classes=None, average="none")
        assert m.compute() == 0.0
        m.update(_logits_from_preds(SAMPLE_PREDS), torch.tensor(SAMPLE_TARGETS))
        assert m.compute() == pytest.approx([1.0, 0.5, 2 / 3, 0.0], abs=1e-12)

    @pytest.mark.parametrize(
        "kwargs",
        [{"num_classes": 0}, {"num_classes": -1}, {"num_classes": "3"}],
    )
    def test_invalid_num_classes_raises(self, kwargs):
        with pytest.raises(ValueError, match="num_classes"):
            MultiLabelAccuracy(**kwargs)


class TestPresetAndRegistry:
    def test_registered_names(self):
        for name in (
            "multi_label_accuracy",
            "multi_label_precision",
            "multi_label_recall",
            "multi_label_f1",
            "multi_label_map",
            "multi_label_metrics",
            "MultiLabelAccuracy",
            "MultiLabelPrecision",
            "MultiLabelRecall",
            "MultiLabelF1Score",
            "MultiLabelAveragePrecision",
            "MultiLabelMetrics",
        ):
            assert name in METRICS, name

    def test_build_metric_registry(self):
        assert isinstance(
            build_metric({"type": "multi_label_accuracy", "num_classes": 3}),
            MultiLabelAccuracy,
        )
        assert isinstance(
            build_metric({"type": "multi_label_precision", "average": "micro"}),
            MultiLabelPrecision,
        )
        assert isinstance(build_metric({"type": "multi_label_recall"}), MultiLabelRecall)
        assert isinstance(
            build_metric({"type": "multi_label_f1", "num_classes": 3}),
            MultiLabelF1Score,
        )
        assert isinstance(
            build_metric({"type": "multi_label_map", "average": "none"}),
            MultiLabelAveragePrecision,
        )
        preset = build_metric({"type": "multi_label_metrics", "num_classes": 3})
        assert isinstance(preset, MultiLabelMetrics)

    def test_get_preset_metrics(self):
        logits = _logits_from_preds(SAMPLE_PREDS)
        targets = torch.tensor(SAMPLE_TARGETS)
        mc = get_preset_metrics("multi_label", num_classes=4)
        assert isinstance(mc, MetricCollection)
        assert [m.name for m in mc] == [
            "ml_accuracy",
            "ml_precision",
            "ml_recall",
            "ml_f1",
            "ml_map",
        ]
        mc.update(logits, targets)
        result = mc.compute()
        assert set(result) == {
            "ml_accuracy",
            "ml_precision",
            "ml_recall",
            "ml_f1",
            "ml_map",
        }
        assert result["ml_accuracy"] == pytest.approx(0.25, abs=1e-12)
        assert result["ml_precision"] == pytest.approx(2 / 3, abs=1e-12)
        assert result["ml_recall"] == pytest.approx(5 / 6, abs=1e-12)
        assert result["ml_f1"] == pytest.approx(13 / 18, abs=1e-12)
        assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in result.values())

    def test_preset_class_and_metric_collection_backcompat(self):
        logits = _logits_from_preds(SAMPLE_PREDS)
        targets = torch.tensor(SAMPLE_TARGETS)
        preset = MultiLabelMetrics(num_classes=4)
        preset.update(logits, targets)
        result = preset.compute()
        assert result["ml_accuracy"] == pytest.approx(0.25, abs=1e-12)
        assert set(result) == {"ml_accuracy", "ml_precision", "ml_recall", "ml_f1", "ml_map"}

        mc = MetricCollection(task_type="multi_label", num_classes=4)
        mc.update(logits, targets)
        assert set(mc.compute()) == set(result)

    def test_preset_average_and_threshold_forwarded(self):
        logits = _logits_from_preds(SAMPLE_PREDS)
        targets = torch.tensor(SAMPLE_TARGETS)
        mc = get_preset_metrics("multi_label", num_classes=4, average="micro")
        mc.update(logits, targets)
        result = mc.compute()
        assert result["ml_precision"] == pytest.approx(2 / 3, abs=1e-12)
        assert result["ml_recall"] == pytest.approx(4 / 5, abs=1e-12)
        assert result["ml_f1"] == pytest.approx(8 / 11, abs=1e-12)


# ---------------------------------------------------------------------------
# MultiLabelTask：默认指标 + 构建期拒绝单标签指标
# ---------------------------------------------------------------------------


class TestMultiLabelTaskMetrics:
    def test_default_metrics_are_multilabel_preset(self):
        task = MultiLabelTask(num_classes=4)
        assert task.metrics is not None
        assert [m.name for m in task.metrics] == [
            "ml_accuracy",
            "ml_precision",
            "ml_recall",
            "ml_f1",
            "ml_map",
        ]
        assert all(
            isinstance(
                m,
                (
                    MultiLabelAccuracy,
                    MultiLabelPrecision,
                    MultiLabelRecall,
                    MultiLabelF1Score,
                    MultiLabelAveragePrecision,
                ),
            )
            for m in task.metrics
        )

    @pytest.mark.parametrize(
        "metrics",
        [
            "accuracy",
            "top_k_accuracy",
            "f1_score",
            {"type": "precision", "num_classes": 4},
            {"type": "recall", "num_classes": 4},
            [{"type": "accuracy"}],
            {"accuracy": {}},
            {"type": "classification_metrics", "num_classes": 4},
            {"type": "mean_iou", "num_classes": 4},
            {"type": "map", "num_classes": 4},
            [{"type": "multi_label_precision"}, {"type": "accuracy"}],
        ],
    )
    def test_single_label_metrics_rejected_at_build(self, metrics):
        """修复前构造成功（随后在 update 时错算/IndexError）；修复后构建期抛 ConfigError。"""
        with pytest.raises(ConfigError) as excinfo:
            MultiLabelTask(num_classes=4, metrics=metrics)
        message = str(excinfo.value)
        assert "MultiLabelTask 不支持" in message
        # hint 列出可用多标签指标
        assert "multi_label_precision" in message
        assert "multi_label_map" in message
        assert excinfo.value.hint and "多标签" in excinfo.value.hint

    def test_build_task_rejects_single_label_metric(self):
        with pytest.raises(ConfigError, match="MultiLabelTask 不支持"):
            build_task({"type": "MultiLabelTask", "num_classes": 4, "metrics": "accuracy"})

    def test_explicit_multilabel_metrics_allowed(self):
        task = MultiLabelTask(
            num_classes=4,
            metrics=[
                {"type": "multi_label_precision", "average": "none"},
                {"type": "multi_label_map", "average": "none"},
                {"type": "multi_label_accuracy", "mode": "hamming"},
            ],
        )
        assert [m.name for m in task.metrics] == [
            "ml_precision",
            "ml_map",
            "ml_accuracy",
        ]

    def test_multilabel_preset_metric_allowed(self):
        task = MultiLabelTask(
            num_classes=4, metrics={"type": "multi_label_metrics", "num_classes": 4}
        )
        assert len(task.metrics) == 1
        preset = list(task.metrics)[0]
        assert isinstance(preset, MultiLabelMetrics)
        logits = _logits_from_preds(SAMPLE_PREDS)
        targets = torch.tensor(SAMPLE_TARGETS)
        task.metrics.update(logits, targets)
        result = task.metrics.compute()
        assert result["ml_accuracy"] == pytest.approx(0.25, abs=1e-12)
        assert set(result) == {
            "ml_accuracy",
            "ml_precision",
            "ml_recall",
            "ml_f1",
            "ml_map",
        }

    def test_custom_metric_allowed(self):
        class CustomMultiLabelMetric(BaseMetric):
            """用户自定义多标签指标（接收 (B, K) 多热 targets）。"""

            def __init__(self):
                super().__init__("custom_ml")

            def reset(self):
                self.seen = 0

            def update(self, logits, targets):
                self.seen += int(targets.shape[0])

            def compute(self):
                return float(self.seen)

        task = MultiLabelTask(num_classes=3, metrics=[CustomMultiLabelMetric()])
        assert [m.name for m in task.metrics] == ["custom_ml"]
        task.metrics.update(torch.randn(2, 3), torch.zeros(2, 3))
        assert task.metrics.compute()["custom_ml"] == 2.0

    def test_empty_metrics_list_allowed(self):
        task = MultiLabelTask(num_classes=3, metrics=[])
        assert task.metrics is not None and len(task.metrics) == 0

    def test_pre_fix_single_label_metric_breaks_on_multi_hot_targets(self):
        """对照：单标签指标直接吃 (B, K) 多热 targets 会 IndexError 或静默错算。

        仅用于说明为何必须构建期拒绝（直接调用原子指标，不经过 MultiLabelTask）。
        """
        from dvisionix.metrics import Accuracy, Precision

        # B=4, C=3：Precision 在 2D 多热 targets 上索引混淆矩阵 → IndexError；
        # Accuracy 的 (B,) 预测与 (B, K) 目标广播失败 → RuntimeError。
        logits_4x3 = torch.tensor(
            [
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 2.0],
                [2.0, 0.0, 0.0],
            ]
        )
        targets_4x3 = torch.zeros(4, 3, dtype=torch.float32)
        with pytest.raises(IndexError):
            Precision(num_classes=3).update(logits_4x3, targets_4x3)
        with pytest.raises(RuntimeError):
            Accuracy().update(logits_4x3, targets_4x3)

        # B=C=3 时 Accuracy 不报错但静默错算：真实 exact-match=1.0，单标签 metrics 得 1/3。
        logits_3x3 = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
        targets_3x3 = torch.eye(3, dtype=torch.float32)
        accuracy = Accuracy()
        accuracy.update(logits_3x3, targets_3x3)
        assert accuracy.compute() == pytest.approx(1 / 3, abs=1e-6)


class _MultiLabelDS(torch.utils.data.Dataset):
    def __init__(self, n: int = 12, num_classes: int = 4):
        gen = torch.Generator().manual_seed(0)
        self.images = torch.randn(n, 3, 32, 32, generator=gen)
        self.labels = torch.randint(0, 2, (n, num_classes), generator=gen).float()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"image": self.images[i], "label": self.labels[i]}


@pytest.mark.integration
def test_trainer_one_epoch_produces_multilabel_metrics():
    """默认多标签指标可与 Trainer 训练 1 epoch 并产出合理 val 指标。"""
    loader = DataLoader(_MultiLabelDS(), batch_size=4)
    model = IsolatedSimpleCNN(num_classes=4)
    task = MultiLabelTask(num_classes=4)
    trainer = Trainer(task, loader, loader, max_epochs=1, device="cpu", log_interval=999)
    result = trainer.fit(model)
    history = result["history"]
    assert len(history) == 1
    for key in (
        "val_ml_accuracy",
        "val_ml_precision",
        "val_ml_recall",
        "val_ml_f1",
        "val_ml_map",
    ):
        assert key in history[0], f"缺少 {key}；已有键：{sorted(history[0])}"
        value = float(history[0][key])
        assert math.isfinite(value) and 0.0 <= value <= 1.0, (key, value)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
