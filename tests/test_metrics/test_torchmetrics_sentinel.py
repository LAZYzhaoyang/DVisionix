# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-040 回归测试：torchmetrics 后端 -1 哨兵 / nan / inf 清洗。
"""BUG-040 回归测试：torchmetrics mAP 后端的 -1 哨兵与空预测处理。

修复前 ``MeanAveragePrecision(use_torchmetrics=True).compute()`` 直接把
``torchmetrics.detection.MeanAveragePrecision`` 的原始结果透传：在「无 GT / 无预测 /
空图 / 未 update」时 torchmetrics（本机 1.9.0 实测）返回 ``-1.0`` 哨兵，导致
``mAP = mAP_50 = mAP_75 = -1`` 写进指标/日志/best 判据（监控 mAP 的 best 选择被污染）。

修复后 ``compute`` 统一经 ``sanitize_torchmetrics_map`` 做**版本无关**清洗：
- 负值（如 -1 哨兵）→ ``0.0``，原因 ``negative_sentinel``；
- nan / ±inf / 键缺失 / 不可转 float → ``0.0``，原因 ``non_finite``；
- 大于 1 → 裁剪为 ``1.0``，原因 ``above_one``；
- ``[0, 1]`` 内正常值原样保留。

被清洗的键与原因记录在 ``metric.last_sanitized`` 并 `warnings.warn` 一次（含 BUG-040），
返回键名 ``{"mAP", "mAP_50", "mAP_75"}`` 与既有契约完全兼容。核心清洗 helper 与
fake backend 用例不依赖 torchmetrics；真实后端的空预测/空 GT 用例用
``pytest.importorskip`` 保护。
"""

import math
import warnings

import pytest
import torch

from dvisionix.metrics import MeanAveragePrecision
from dvisionix.metrics.detection import sanitize_torchmetrics_map

pytestmark = pytest.mark.unit


class _FakeTorchMetric:
    """最小 torchmetrics 后端替身：compute 返回受控原始结果。"""

    def __init__(self, raw):
        self.raw = raw
        self.reset_count = 0
        self.update_count = 0

    def reset(self):
        self.reset_count += 1

    def update(self, preds, targets):
        self.update_count += 1

    def compute(self):
        return dict(self.raw)


def _metric_with_fake_backend(raw):
    """不依赖 torchmetrics 安装：用 fake 后端走 `use_torchmetrics` 分支。"""
    metric = MeanAveragePrecision(num_classes=2)
    metric.use_torchmetrics = True
    metric._torch_metric = _FakeTorchMetric(raw)
    return metric


def _empty_det_inputs():
    empty_box = torch.zeros((0, 4))
    empty_score = torch.zeros(0)
    empty_label = torch.zeros(0, dtype=torch.long)
    return ([empty_box], [empty_score], [empty_label], [empty_box], [empty_label])


def _real_torchmetrics_metric(num_classes=2):
    pytest.importorskip("torchmetrics")
    metric = MeanAveragePrecision(num_classes=num_classes, use_torchmetrics=True)
    if metric._torch_metric is None:  # pragma: no cover - torchmetrics 可导入但 detection 不可用
        pytest.skip("torchmetrics[detection] 不可用，仅验证 helper 与 fake 后端")
    return metric


# ---------------------------------------------------------------------------
# 核心清洗 helper（不依赖 torchmetrics）
# ---------------------------------------------------------------------------


class TestSanitizeHelper:
    def test_negative_sentinel_maps_to_zero(self):
        values, issues = sanitize_torchmetrics_map({"map": -1.0, "map_50": -1.0, "map_75": -1.0})
        assert values == {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}
        assert issues == {
            "mAP": "negative_sentinel",
            "mAP_50": "negative_sentinel",
            "mAP_75": "negative_sentinel",
        }

    def test_other_negative_values_also_map_to_zero(self):
        values, issues = sanitize_torchmetrics_map({"map": -0.5, "map_50": 0.0, "map_75": -1e-9})
        assert values == {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}
        assert issues == {"mAP": "negative_sentinel", "mAP_75": "negative_sentinel"}

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_maps_to_zero(self, bad):
        values, issues = sanitize_torchmetrics_map({"map": bad, "map_50": 0.25, "map_75": bad})
        assert values == {"mAP": 0.0, "mAP_50": 0.25, "mAP_75": 0.0}
        assert issues == {"mAP": "non_finite", "mAP_75": "non_finite"}
        assert all(math.isfinite(v) for v in values.values())

    def test_above_one_is_clamped(self):
        values, issues = sanitize_torchmetrics_map({"map": 1.5, "map_50": 1.0, "map_75": 0.0})
        assert values == {"mAP": 1.0, "mAP_50": 1.0, "mAP_75": 0.0}
        assert issues == {"mAP": "above_one"}

    def test_valid_values_unchanged_and_no_issues(self):
        raw = {"map": 0.0, "map_50": 0.5, "map_75": 1.0}
        values, issues = sanitize_torchmetrics_map(raw)
        assert values == {"mAP": 0.0, "mAP_50": 0.5, "mAP_75": 1.0}
        assert issues == {}

    def test_missing_or_unconvertible_values_are_safe(self):
        values, issues = sanitize_torchmetrics_map(
            {"map": None, "map_50": "not-a-number", "map_75": 0.75}
        )
        assert values == {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.75}
        assert issues == {"mAP": "non_finite", "mAP_50": "non_finite"}
        values, issues = sanitize_torchmetrics_map({})
        assert values == {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}
        assert set(issues) == {"mAP", "mAP_50", "mAP_75"}


# ---------------------------------------------------------------------------
# 版本无关：fake 后端走真实 metric 的 compute 分支
# ---------------------------------------------------------------------------


class TestFakeBackendGuard:
    def test_negative_sentinel_is_sanitized_and_recorded(self):
        metric = _metric_with_fake_backend({"map": -1.0, "map_50": -1.0, "map_75": -1.0})
        with pytest.warns(UserWarning, match="BUG-040"):
            result = metric.compute()
        assert result == {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}
        assert metric.last_sanitized == {
            "mAP": "negative_sentinel",
            "mAP_50": "negative_sentinel",
            "mAP_75": "negative_sentinel",
        }
        assert all(0.0 <= v <= 1.0 for v in result.values())

    def test_mixed_sentinel_nan_and_above_one(self):
        metric = _metric_with_fake_backend({"map": -1.0, "map_50": float("nan"), "map_75": 1.25})
        with pytest.warns(UserWarning, match="BUG-040"):
            result = metric.compute()
        assert result == {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 1.0}
        assert metric.last_sanitized == {
            "mAP": "negative_sentinel",
            "mAP_50": "non_finite",
            "mAP_75": "above_one",
        }

    def test_valid_result_no_warning_no_issues(self):
        metric = _metric_with_fake_backend({"map": 0.42, "map_50": 0.6, "map_75": 0.3})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = metric.compute()
        assert result == {"mAP": 0.42, "mAP_50": 0.6, "mAP_75": 0.3}
        assert metric.last_sanitized == {}
        assert not [w for w in caught if "BUG-040" in str(w.message)]

    def test_warning_emitted_once_but_last_sanitized_updated_each_compute(self):
        metric = _metric_with_fake_backend({"map": -1.0, "map_50": -1.0, "map_75": -1.0})
        with pytest.warns(UserWarning, match="BUG-040"):
            first = metric.compute()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            second = metric.compute()
        assert first == second == {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}
        assert not [w for w in caught if "BUG-040" in str(w.message)]
        assert set(metric.last_sanitized) == {"mAP", "mAP_50", "mAP_75"}

    def test_reset_clears_last_sanitized(self):
        metric = _metric_with_fake_backend({"map": -1.0, "map_50": -1.0, "map_75": -1.0})
        with pytest.warns(UserWarning, match="BUG-040"):
            metric.compute()
        assert metric.last_sanitized
        metric.reset()
        assert metric.last_sanitized == {}


# ---------------------------------------------------------------------------
# 真实 torchmetrics 后端：空预测 / 空 GT / 空匹配（修复前复现 -1）
# ---------------------------------------------------------------------------


class TestActualTorchmetricsEmptyCases:
    def test_empty_predictions_and_empty_gt_return_zero(self):
        """修复前 torchmetrics 1.9.0 在此用例返回 -1.0；修复后映射为 0.0。"""
        metric = _real_torchmetrics_metric()
        metric.update(*_empty_det_inputs())
        with pytest.warns(UserWarning, match="BUG-040"):
            result = metric.compute()
        assert set(result) == {"mAP", "mAP_50", "mAP_75"}
        assert result == {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}
        assert all(0.0 <= v <= 1.0 and math.isfinite(v) for v in result.values())
        assert metric.last_sanitized == {
            "mAP": "negative_sentinel",
            "mAP_50": "negative_sentinel",
            "mAP_75": "negative_sentinel",
        }

    def test_predictions_without_gt_return_zero(self):
        """有预测但整批无 GT：torchmetrics 返回 -1.0 哨兵 → 修复后 0.0。"""
        metric = _real_torchmetrics_metric()
        box = torch.tensor([[10.0, 10.0, 50.0, 50.0]])
        metric.update(
            [box],
            [torch.tensor([0.9])],
            [torch.tensor([0], dtype=torch.long)],
            [torch.zeros((0, 4))],
            [torch.zeros(0, dtype=torch.long)],
        )
        with pytest.warns(UserWarning, match="BUG-040"):
            result = metric.compute()
        assert result == {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}
        assert all(0.0 <= v <= 1.0 for v in result.values())
        assert set(metric.last_sanitized) == {"mAP", "mAP_50", "mAP_75"}

    def test_no_predictions_with_gt_is_already_zero_without_sentinel(self):
        metric = _real_torchmetrics_metric()
        box = torch.tensor([[10.0, 10.0, 50.0, 50.0]])
        metric.update(
            [torch.zeros((0, 4))],
            [torch.zeros(0)],
            [torch.zeros(0, dtype=torch.long)],
            [box],
            [torch.tensor([0], dtype=torch.long)],
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = metric.compute()
        assert result == {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}
        assert metric.last_sanitized == {}
        assert not [w for w in caught if "BUG-040" in str(w.message)]

    def test_prediction_without_match_is_zero_without_sentinel(self):
        metric = _real_torchmetrics_metric()
        pred_box = torch.tensor([[100.0, 100.0, 150.0, 150.0]])
        gt_box = torch.tensor([[10.0, 10.0, 50.0, 50.0]])
        metric.update(
            [pred_box],
            [torch.tensor([0.9])],
            [torch.tensor([0], dtype=torch.long)],
            [gt_box],
            [torch.tensor([0], dtype=torch.long)],
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = metric.compute()
        assert result == {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}
        assert metric.last_sanitized == {}
        assert not [w for w in caught if "BUG-040" in str(w.message)]

    def test_perfect_match_unchanged(self):
        metric = _real_torchmetrics_metric()
        box = torch.tensor([[10.0, 10.0, 50.0, 50.0]])
        metric.update(
            [box],
            [torch.tensor([0.9])],
            [torch.tensor([0], dtype=torch.long)],
            [box],
            [torch.tensor([0], dtype=torch.long)],
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = metric.compute()
        assert result["mAP"] == pytest.approx(1.0, abs=1e-6)
        assert result["mAP_50"] == pytest.approx(1.0, abs=1e-6)
        assert result["mAP_75"] == pytest.approx(1.0, abs=1e-6)
        assert metric.last_sanitized == {}
        assert not [w for w in caught if "BUG-040" in str(w.message)]

    def test_compute_before_update_returns_non_negative(self):
        """未 update 直接 compute：torchmetrics 返回 -1 哨兵 → 修复后 0.0。"""
        metric = _real_torchmetrics_metric()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = metric.compute()
        assert result == {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}
        assert all(0.0 <= v <= 1.0 for v in result.values())
        assert any("BUG-040" in str(w.message) for w in caught)
        assert set(metric.last_sanitized) == {"mAP", "mAP_50", "mAP_75"}

    def test_builtin_backend_empty_case_unchanged(self):
        """内置后端不经过哨兵清洗逻辑，空输入仍返回 0.0 且不产生 BUG-040 告警。"""
        metric = MeanAveragePrecision(num_classes=2)
        assert metric.use_torchmetrics is False
        metric.update(*_empty_det_inputs())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = metric.compute()
        assert result == {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}
        assert metric.last_sanitized == {}
        assert not [w for w in caught if "BUG-040" in str(w.message)]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
