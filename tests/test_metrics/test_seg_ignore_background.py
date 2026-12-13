# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-014 回归测试：分割指标支持排除背景类（exclude_classes / exclude_background）。
"""BUG-014 回归测试：分割指标排除背景类与 ignore_index 口径。

修复前 ``MeanIoU`` / ``PixelAccuracy`` 没有排除背景类选项，``__background__``（0 号类）
计入 mIoU → 背景占比高时指标偏乐观；``ignore_index`` 只过滤 target，测试锁定其行为。

本文件锁定的口径：

- ``ignore_index``：``update`` 阶段过滤 target 像素（void 不参与任何指标）；
- ``exclude_classes`` / ``exclude_background``：默认空 / False（向后兼容）。被排除类：
  - ``MeanIoU`` / ``DiceScore`` 只从逐类均值中剔除，其它类别的 IoU/Dice 仍按完整
    混淆矩阵计算（把前景预测成背景等错误仍被惩罚）；
  - ``PixelAccuracy`` 忽略被排除类的 GT 像素（等价于额外的 ignore）；
  - ``per_class=True`` 时被排除类返回 ``nan``；
- ``MeanIoU / PixelAccuracy / DiceScore / get_preset_metrics / SegmentationMetrics /
  MetricCollection / SegmentationTask`` 全链路透传该参数。

受控混淆矩阵（``num_classes=3``，GT 行 / 预测列）::

    gt\\pred   0  1  2
        0     2  1  0
        1     1  2  0
        2     0  0  2

逐类 IoU = [0.5, 0.5, 1.0]，mIoU（含背景）= 2/3；排除背景 = (0.5+1.0)/2 = 0.75。
逐类 Dice = [2/3, 2/3, 1.0]；排除背景 = (2/3+1.0)/2 = 5/6。
像素准确率 = 6/8 = 0.75；排除 0 号类 GT 后 = 4/5 = 0.8。
"""

import math

import pytest
import torch

from dvisionix.metrics import (
    DiceScore,
    MeanIoU,
    MetricCollection,
    PixelAccuracy,
    SegmentationMetrics,
    get_preset_metrics,
)

pytestmark = pytest.mark.unit

NUM_CLASSES = 3
TARGET = torch.tensor([[[0, 0, 1, 1], [0, 2, 2, 1]]])
PRED = torch.tensor([[[0, 0, 1, 1], [1, 2, 2, 0]]])
#: 额外一整行 void 像素（ignore_index=255），去除后与上面的受控混淆矩阵完全一致
TARGET_WITH_VOID = torch.tensor([[[0, 0, 1, 1], [0, 2, 2, 1], [255, 255, 255, 255]]])
PRED_WITH_VOID = torch.tensor([[[0, 0, 1, 1], [1, 2, 2, 0], [0, 0, 0, 0]]])


def _hard_logits(pred: torch.Tensor, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """按预测图构造 one-hot 硬 logits：argmax 与 ``pred`` 完全一致。"""
    onehot = torch.nn.functional.one_hot(pred, num_classes).float()  # (B,H,W,C)
    return onehot.permute(0, 3, 1, 2) * 10.0


def _run(metric, target=TARGET, pred=PRED):
    metric.update(_hard_logits(pred), target)
    return metric.compute()


# ---------------------------------------------------------------------------
# MeanIoU
# ---------------------------------------------------------------------------


class TestMeanIoUBackground:
    def test_default_includes_background(self):
        assert _run(MeanIoU(num_classes=NUM_CLASSES)) == pytest.approx(2.0 / 3.0)

    def test_exclude_background_foreground_only(self):
        value = _run(MeanIoU(num_classes=NUM_CLASSES, exclude_background=True))
        assert value == pytest.approx(0.75)

    def test_exclude_classes_zero_equals_exclude_background(self):
        value = _run(MeanIoU(num_classes=NUM_CLASSES, exclude_classes=(0,)))
        assert value == pytest.approx(0.75)
        assert value == pytest.approx(
            _run(MeanIoU(num_classes=NUM_CLASSES, exclude_background=True))
        )

    def test_exclude_classes_multiple(self):
        # 再排除 2 号类 → 只剩 1 号类，IoU=0.5
        assert _run(MeanIoU(num_classes=NUM_CLASSES, exclude_classes=(0, 2))) == pytest.approx(0.5)

    def test_per_class_excluded_positions_are_nan(self):
        values = _run(MeanIoU(num_classes=NUM_CLASSES, per_class=True, exclude_background=True))
        assert isinstance(values, list) and len(values) == NUM_CLASSES
        assert math.isnan(values[0])
        assert values[1] == pytest.approx(0.5)
        assert values[2] == pytest.approx(1.0)

    def test_per_class_default_has_no_nan(self):
        values = _run(MeanIoU(num_classes=NUM_CLASSES, per_class=True))
        assert all(not math.isnan(v) for v in values)
        assert values[0] == pytest.approx(0.5)

    def test_all_classes_excluded_returns_zero(self):
        metric = MeanIoU(num_classes=NUM_CLASSES, exclude_classes=(0, 1, 2))
        assert _run(metric) == 0.0

    def test_void_pixels_do_not_affect_value(self):
        baseline = _run(MeanIoU(num_classes=NUM_CLASSES, ignore_index=255))
        with_void = _run(
            MeanIoU(num_classes=NUM_CLASSES, ignore_index=255),
            target=TARGET_WITH_VOID,
            pred=PRED_WITH_VOID,
        )
        assert with_void == pytest.approx(baseline)

    def test_void_and_exclude_background_combined(self):
        metric = MeanIoU(num_classes=NUM_CLASSES, ignore_index=255, exclude_background=True)
        assert _run(metric, target=TARGET_WITH_VOID, pred=PRED_WITH_VOID) == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# DiceScore
# ---------------------------------------------------------------------------


class TestDiceBackground:
    def test_default_includes_background(self):
        assert _run(DiceScore(num_classes=NUM_CLASSES)) == pytest.approx(7.0 / 9.0)

    def test_exclude_background_foreground_only(self):
        assert _run(DiceScore(num_classes=NUM_CLASSES, exclude_background=True)) == pytest.approx(
            5.0 / 6.0
        )

    def test_per_class_excluded_is_nan(self):
        values = _run(DiceScore(num_classes=NUM_CLASSES, per_class=True, exclude_classes=(0,)))
        assert math.isnan(values[0])
        assert values[1] == pytest.approx(2.0 / 3.0)
        assert values[2] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# PixelAccuracy
# ---------------------------------------------------------------------------


class TestPixelAccuracyBackground:
    def test_default_includes_background(self):
        assert _run(PixelAccuracy(num_classes=NUM_CLASSES)) == pytest.approx(0.75)

    def test_exclude_background_ignores_background_gt(self):
        # 保留 5 个 GT 非背景像素，其中 4 个预测正确 → 0.8
        value = _run(PixelAccuracy(num_classes=NUM_CLASSES, exclude_background=True))
        assert value == pytest.approx(0.8)

    def test_exclude_classes_zero_equals_exclude_background(self):
        assert _run(PixelAccuracy(num_classes=NUM_CLASSES, exclude_classes=(0,))) == pytest.approx(
            _run(PixelAccuracy(num_classes=NUM_CLASSES, exclude_background=True))
        )

    def test_void_pixels_do_not_affect_value(self):
        baseline = _run(PixelAccuracy(num_classes=NUM_CLASSES))
        with_void = _run(
            PixelAccuracy(num_classes=NUM_CLASSES),
            target=TARGET_WITH_VOID,
            pred=PRED_WITH_VOID,
        )
        assert with_void == pytest.approx(baseline)

    def test_all_classes_excluded_returns_zero(self):
        metric = PixelAccuracy(num_classes=NUM_CLASSES, exclude_classes=(0, 1, 2))
        assert _run(metric) == 0.0


# ---------------------------------------------------------------------------
# 参数校验
# ---------------------------------------------------------------------------


class TestExcludeParameterValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"exclude_classes": (0, 3)},
            {"exclude_classes": (-1,)},
            {"exclude_classes": (True,)},
            {"exclude_classes": ("0",)},
            {"exclude_classes": 0},
            {"exclude_background": 1},
            {"exclude_background": "yes"},
        ],
    )
    def test_invalid_exclude_arguments_raise(self, kwargs):
        with pytest.raises(ValueError):
            MeanIoU(num_classes=NUM_CLASSES, **kwargs)

    def test_duplicate_classes_are_deduplicated(self):
        metric = MeanIoU(num_classes=NUM_CLASSES, exclude_classes=(0, 0))
        assert metric.excluded_classes == (0,)
        assert _run(metric) == pytest.approx(0.75)

    def test_excluded_classes_property_merges_background(self):
        metric = MeanIoU(num_classes=NUM_CLASSES, exclude_classes=(2,), exclude_background=True)
        assert metric.excluded_classes == (0, 2)


# ---------------------------------------------------------------------------
# 预设 / 配置透传 / 任务装配
# ---------------------------------------------------------------------------


class TestPresetWiring:
    def test_get_preset_metrics_passes_exclude(self):
        preset = get_preset_metrics(
            "segmentation", NUM_CLASSES, ignore_index=255, exclude_background=True
        )
        preset.update(_hard_logits(PRED), TARGET)
        result = preset.compute()
        assert result["mIoU"] == pytest.approx(0.75)
        assert result["pixel_accuracy"] == pytest.approx(0.8)

    def test_get_preset_metrics_default_unchanged(self):
        preset = get_preset_metrics("segmentation", NUM_CLASSES)
        preset.update(_hard_logits(PRED), TARGET)
        result = preset.compute()
        assert result["mIoU"] == pytest.approx(2.0 / 3.0)
        assert result["pixel_accuracy"] == pytest.approx(0.75)

    def test_segmentation_metrics_preset_class(self):
        metrics = SegmentationMetrics(num_classes=NUM_CLASSES, exclude_background=True)
        metrics.update(_hard_logits(PRED), TARGET)
        result = metrics.compute()
        assert result["mIoU"] == pytest.approx(0.75)
        assert result["pixel_accuracy"] == pytest.approx(0.8)

    def test_metric_collection_passes_exclude(self):
        collection = MetricCollection(
            task_type="segmentation", num_classes=NUM_CLASSES, exclude_background=True
        )
        collection.update(_hard_logits(PRED), TARGET)
        result = collection.compute()
        assert result["mIoU"] == pytest.approx(0.75)

    def test_registry_config_build(self):
        from dvisionix.registry import METRICS

        metric = METRICS.build(
            {
                "type": "mean_iou",
                "num_classes": NUM_CLASSES,
                "exclude_background": True,
            }
        )
        assert isinstance(metric, MeanIoU)
        assert metric.excluded_classes == (0,)
        metric.update(_hard_logits(PRED), TARGET)
        assert metric.compute() == pytest.approx(0.75)

    def test_segmentation_task_consumes_exclude_background(self):
        from dvisionix.training import SegmentationTask

        task = SegmentationTask(num_classes=NUM_CLASSES, exclude_background=True)
        assert task.exclude_background is True
        task.metrics.update(_hard_logits(PRED), TARGET)
        result = task.metrics.compute()
        assert result["mIoU"] == pytest.approx(0.75)
        assert result["pixel_accuracy"] == pytest.approx(0.8)

    def test_segmentation_task_default_keeps_background(self):
        from dvisionix.training import SegmentationTask

        task = SegmentationTask(num_classes=NUM_CLASSES)
        assert task.exclude_background is False
        task.metrics.update(_hard_logits(PRED), TARGET)
        assert task.metrics.compute()["mIoU"] == pytest.approx(2.0 / 3.0)

    def test_build_task_config_accepts_exclude_background(self):
        from dvisionix.training import SegmentationTask, build_task

        task = build_task(
            {
                "type": "SegmentationTask",
                "num_classes": NUM_CLASSES,
                "exclude_background": True,
            }
        )
        assert isinstance(task, SegmentationTask)
        assert task.exclude_background is True
