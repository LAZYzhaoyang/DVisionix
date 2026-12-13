# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-037 回归测试：分类指标 num_classes=None 时跨 batch 动态扩展类空间。
"""BUG-037 回归测试：分类指标 ``num_classes=None`` 时类空间随 batch 动态扩展。

修复前的行为（`docs/todo/bugs.md` BUG-037）：

``_ConfusionMatrixMetric`` 在 ``num_classes=None`` 时只按**首个 batch**见到的最大标签
推断并**固定**矩阵尺寸；后续 batch 出现更大标签时：

- 若预测类也越界 → ``np.bincount`` 的索引超出 ``num_classes**2`` → reshape 抛
  ``ValueError``（训练中途崩溃）；
- 若只有标签越界 → 被 ``valid`` 掩码**静默过滤**，样本丢失但指标照常返回（静默错算）。

修复后（二选一，本实现取「扩展」以保持训练不中断）：

- ``num_classes=None``：矩阵随 ``max(label, pred)`` 动态扩展（旧计数保留、新增行列补 0），
  整个生命周期只告警一次；
- ``num_classes`` 显式给定：越界标签/预测 → 明确 ``ValueError``（不静默过滤）；
- 负标签（ignore 约定）仍按历史语义过滤。
"""

import warnings

import numpy as np
import pytest
import torch

from dvisionix.metrics import F1Score, Precision, Recall

# 动态扩展类空间会按设计发一次 UserWarning；专门断言告警的用例用 catch_warnings 覆盖，
# 其余用例静默它，避免污染全量测试的 warnings 摘要。
pytestmark = pytest.mark.filterwarnings("ignore:.*类空间.*:UserWarning")


def _logits(preds, num_logits_classes=None):
    """构造 argmax == preds 的 logits。"""
    num_classes = num_logits_classes or (max(preds) + 1)
    logits = torch.zeros(len(preds), num_classes)
    for row, pred in enumerate(preds):
        logits[row, pred] = 10.0
    return logits


def _update_batches(metric):
    """三个 batch：标签空间 2 → 3 → 5 逐步扩大（预测始终落在旧类空间内）。

    修复前：b2/b3 的越界标签被 ``valid`` 静默过滤，矩阵停在 2×2、样本丢失。
    """
    # b1：2 类，2 个样本（对角正确）
    metric.update(_logits([0, 1]), torch.tensor([0, 1]))
    # b2：标签 2 首次出现；预测仍为 0/1 → 修复前被静默丢弃
    metric.update(_logits([0, 1]), torch.tensor([2, 0]))
    # b3：标签 4 首次出现；预测仍为 0/1
    metric.update(_logits([1, 0]), torch.tensor([4, 1]))


class TestDynamicClassSpace:
    @pytest.mark.unit
    def test_confusion_matrix_grows_across_batches(self):
        """``num_classes=None`` 时必须扩矩阵到最大类+1，并保留旧计数。"""
        metric = Precision(num_classes=None)
        _update_batches(metric)

        assert metric.num_classes == 5
        assert metric.confusion_matrix.shape == (5, 5)
        # 6 个样本全部计入（修复前越界标签被静默丢弃 → 只有 3 个）
        assert int(metric.confusion_matrix.sum()) == 6

        expected = np.zeros((5, 5), dtype=np.int64)
        expected[0, 0] = 1  # b1: pred 0 / target 0
        expected[1, 1] = 1  # b1: pred 1 / target 1
        expected[2, 0] = 1  # b2: pred 0 / target 2
        expected[0, 1] = 1  # b2: pred 1 / target 0
        expected[4, 1] = 1  # b3: pred 1 / target 4
        expected[1, 0] = 1  # b3: pred 0 / target 1
        np.testing.assert_array_equal(metric.confusion_matrix, expected)

    @pytest.mark.unit
    def test_compute_uses_full_grown_class_space(self):
        """扩矩阵后 compute 必须基于全部类计算（宏平均分母 = 最大类+1）。"""
        # 混淆矩阵（[真实类, 预测类]）:
        #   row0=[1,1,0,0,0]  row1=[1,1,0,0,0]  row2=[1,0,0,0,0]
        #   row3=[0,0,0,0,0]  row4=[0,1,0,0,0]
        f1 = F1Score(num_classes=None, average="macro")
        _update_batches(f1)
        # 逐类 F1：class0=0.4、class1=0.4、class2/3/4=0 → macro=0.8/5
        assert f1.compute() == pytest.approx(0.8 / 5.0, abs=1e-6)

        precision = Precision(num_classes=None, average="macro")
        _update_batches(precision)
        # 逐类 precision：class0=1/3、class1=1/3、其余 0 → macro=2/15
        assert precision.compute() == pytest.approx(2.0 / 15.0, abs=1e-6)

        recall = Recall(num_classes=None, average="macro")
        _update_batches(recall)
        # 逐类 recall：1/2、1/2、0、0、0 → macro
        assert recall.compute() == pytest.approx(0.2, abs=1e-6)

    @pytest.mark.unit
    def test_growth_warns_only_once(self):
        """类空间扩展只告警一次，避免逐 batch 刷屏。"""
        metric = Precision(num_classes=None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _update_batches(metric)
        growth_warnings = [w for w in caught if "类空间" in str(w.message)]
        assert len(growth_warnings) == 1, [str(w.message) for w in caught]
        assert "num_classes=None" in str(growth_warnings[0].message)

    @pytest.mark.unit
    def test_prediction_class_also_grows_matrix(self):
        """只有预测类别（标签未出现）也必须扩矩阵，否则 bincount 越界崩溃。"""
        metric = Precision(num_classes=None)
        metric.update(_logits([2]), torch.tensor([0]))
        assert metric.num_classes == 3
        assert metric.confusion_matrix.shape == (3, 3)
        assert metric.confusion_matrix[0, 2] == 1

    @pytest.mark.unit
    def test_reset_keeps_grown_class_space_and_clears_counts(self):
        """reset 后保留已扩展的类空间并清零计数（epoch 间复用同一尺寸）。"""
        metric = Precision(num_classes=None)
        _update_batches(metric)
        metric.reset()
        assert metric.confusion_matrix.shape == (5, 5)
        assert int(metric.confusion_matrix.sum()) == 0
        # 清零后更新小 batch 仍按已扩展的 5 类空间累计
        metric.update(_logits([0]), torch.tensor([0]))
        assert metric.confusion_matrix.shape == (5, 5)
        assert metric.confusion_matrix[0, 0] == 1

    @pytest.mark.unit
    def test_negative_targets_are_still_filtered(self):
        """负标签（ignore 约定）按历史语义过滤，不触发越界错误。"""
        metric = Precision(num_classes=3)
        metric.update(_logits([0, 1]), torch.tensor([0, -1]))
        assert metric.confusion_matrix.sum() == 1
        assert metric.confusion_matrix[0, 0] == 1


class TestExplicitNumClassesValidation:
    @pytest.mark.unit
    def test_out_of_range_target_raises_value_error(self):
        """``num_classes`` 显式给定 + 越界标签 → 明确 ValueError（不静默过滤）。"""
        metric = Precision(num_classes=2)
        with pytest.raises(ValueError, match="越界标签"):
            metric.update(_logits([0]), torch.tensor([5]))

    @pytest.mark.unit
    def test_out_of_range_target_error_explains_num_classes(self):
        """错误信息必须点明 num_classes 与越界值，便于定位类别数配置错误。"""
        metric = F1Score(num_classes=2)
        with pytest.raises(ValueError) as excinfo:
            metric.update(_logits([0, 1]), torch.tensor([0, 5]))
        message = str(excinfo.value)
        assert "num_classes=2" in message
        assert "5" in message

    @pytest.mark.unit
    def test_out_of_range_prediction_raises_value_error(self):
        """``num_classes`` 显式给定 + 预测类数超出 → 明确 ValueError（不 reshape 崩）。"""
        metric = Precision(num_classes=2)
        with pytest.raises(ValueError, match="越界预测"):
            metric.update(_logits([2]), torch.tensor([0]))

    @pytest.mark.unit
    def test_all_metrics_share_boundary_semantics(self):
        """Precision / Recall / F1Score 都是同一混淆矩阵基类，行为一致。"""
        for cls in (Precision, Recall, F1Score):
            with pytest.raises(ValueError, match="越界标签"):
                cls(num_classes=2).update(_logits([0]), torch.tensor([2]))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
