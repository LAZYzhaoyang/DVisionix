# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-046 回归测试：verify 样本数校验与 output_path_map 使用最终输出名。
"""BUG-046 回归测试：``verify(num_samples<1)`` 假通过 + 自定义输出名映射错位。

修复前的问题：

- ``ONNXExporter.verify(..., num_samples=0)``：``for sample_idx in range(0)`` 不执行，
  ``all_passed`` 保持 True，返回 ``VerifyReport(passed=True)`` —— 0 样本「校验通过」
  是假通过，调用方会误以为数值一致；
- ``export(output_names=["logits", "boxes"])``：ONNX 图的实际输出名已改成自定义名，
  但 ``result.extra["output_path_map"]`` / metadata 的 ``output_path_map`` /
  ``dvisionix_export`` 仍按**默认展平名**（如 ``{"cls": "cls", "box_main": "box.main"}``）
  生成，键与 ONNX 输出名错位，部署端按映射回溯输出会找不到或对错栈。

修复后：

- ``verify`` 入口校验 ``num_samples`` 必须是正整数（``>= 1``）；``0`` / 负数 / 非整数
  （含 bool、浮点、字符串）直接抛 ``ValueError``；
- ``export`` 在最终 ``output_names`` 确定后重映射 ``output_path_map``：
  ``{最终输出名: 人类可读访问路径}``；默认（未传 ``output_names``）行为不变；
- 同一映射同时写入 ``result.extra``、ONNX metadata ``output_path_map`` 与
  ``dvisionix_export`` 完整结果，三处一致；``verify`` 报告的逐输出名使用最终输出名。
"""

import json
import os

import pytest
import torch.nn as nn

from dvisionix.export import ONNXExporter
from tests.fixtures.isolated_models import IsolatedSimpleCNN

try:
    import onnx  # noqa: F401

    HAS_ONNX = True
except ImportError:  # pragma: no cover - 可选依赖
    HAS_ONNX = False

try:
    import onnxruntime  # noqa: F401

    HAS_ORT = True
except ImportError:  # pragma: no cover - 可选依赖
    HAS_ORT = False

pytestmark = pytest.mark.unit


class _NestedTwoOutputModel(nn.Module):
    """输出默认展平名为 ``["cls", "box_main"]`` 的模型（与自定义输出名不同）。

    刻意让默认名（cls / box_main）与自定义 ``["logits", "boxes"]`` 不一致，用来暴露
    ``output_path_map`` 使用默认展平名而非最终输出名的错位问题。
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)

    def forward(self, x):
        feat = self.conv(x)
        return {
            "cls": feat.mean(dim=(2, 3)),
            "box": {"main": feat.flatten(2).mean(-1)},
        }


class _TwoFlatOutputModel(nn.Module):
    """输出默认展平名恰好为 ``["logits", "boxes"]`` 的模型（默认名回归用）。"""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)

    def forward(self, x):
        feat = self.conv(x)
        return {"logits": feat.mean(dim=(2, 3)), "boxes": feat.flatten(2).mean(-1)}


def _export(tmp_path, model, name="model.onnx", input_shape=(3, 16, 16), **kwargs):
    """导出模型并返回 ``(exporter, result, path)``。"""
    path = os.path.join(str(tmp_path), name)
    exporter = ONNXExporter(model, input_shape=input_shape)
    result = exporter.export(path, **kwargs)
    return exporter, result, path


def _metadata_props(path):
    """读取 ONNX metadata_props（需要 onnx）。"""
    import onnx

    model = onnx.load(path)
    return {prop.key: prop.value for prop in model.metadata_props}


# ---------------------------------------------------------------------------
# 1. verify 样本数校验：num_samples < 1 / 非整数 -> ValueError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_samples",
    [0, -1, -5, 1.5, 2.0, "3", None, True, False],
    ids=["zero", "neg1", "neg5", "float", "float_int", "str", "none", "true", "false"],
)
def test_verify_rejects_invalid_num_samples(tmp_path, num_samples):
    """verify 入口必须拒绝 num_samples<1 及非整数值，而不是静默假通过。"""
    pytest.importorskip("onnx")
    exporter, _result, path = _export(
        tmp_path, IsolatedSimpleCNN(num_classes=3), "verify_invalid.onnx", input_shape=(3, 32, 32)
    )

    with pytest.raises(ValueError, match="num_samples"):
        exporter.verify(path, num_samples=num_samples)


def test_verify_zero_samples_does_not_report_passed(tmp_path):
    """回归锁定：修复前 verify(num_samples=0) 返回 passed=True，修复后必须抛错。"""
    pytest.importorskip("onnx")
    exporter, _result, path = _export(
        tmp_path, IsolatedSimpleCNN(num_classes=3), "verify_zero.onnx", input_shape=(3, 32, 32)
    )

    with pytest.raises(ValueError, match="num_samples"):
        exporter.verify(path, num_samples=0)


@pytest.mark.skipif(not HAS_ORT, reason="onnxruntime 未安装")
def test_verify_accepts_positive_int_samples(tmp_path):
    """合法正整数 num_samples 仍正常校验（回归）。"""
    exporter, result, _path = _export(
        tmp_path, IsolatedSimpleCNN(num_classes=3), "verify_ok.onnx", input_shape=(3, 32, 32)
    )

    report = exporter.verify(result, num_samples=2)

    assert report.passed is True
    assert report.max_abs_diff is not None


# ---------------------------------------------------------------------------
# 2. output_path_map 使用最终输出名
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ONNX, reason="onnx 未安装")
def test_output_path_map_uses_custom_output_names(tmp_path):
    """自定义 output_names 时，映射键必须是最终输出名且与 ONNX 输出一致。"""
    exporter, result, path = _export(
        tmp_path,
        _NestedTwoOutputModel(),
        "custom_names.onnx",
        output_names=["logits", "boxes"],
    )

    expected_map = {"logits": "cls", "boxes": "box.main"}
    assert result.output_names == ["logits", "boxes"]
    assert result.extra["output_path_map"] == expected_map

    onnx_model = onnx.load(path)
    assert [output.name for output in onnx_model.graph.output] == ["logits", "boxes"]

    props = _metadata_props(path)
    assert json.loads(props["output_path_map"]) == expected_map
    embedded = json.loads(props["dvisionix_export"])
    assert embedded["output_names"] == ["logits", "boxes"]
    assert embedded["extra"]["output_path_map"] == expected_map


@pytest.mark.skipif(not HAS_ONNX, reason="onnx 未安装")
def test_output_path_map_default_names_unchanged(tmp_path):
    """未传 output_names 时沿用默认展平名（历史行为不变）。"""
    exporter, result, path = _export(tmp_path, _NestedTwoOutputModel(), "default_names.onnx")

    expected_map = {"cls": "cls", "box_main": "box.main"}
    assert result.output_names == ["cls", "box_main"]
    assert result.extra["output_path_map"] == expected_map

    onnx_model = onnx.load(path)
    assert [output.name for output in onnx_model.graph.output] == ["cls", "box_main"]
    props = _metadata_props(path)
    assert json.loads(props["output_path_map"]) == expected_map
    embedded = json.loads(props["dvisionix_export"])
    assert embedded["extra"]["output_path_map"] == expected_map


@pytest.mark.skipif(not HAS_ONNX, reason="onnx 未安装")
def test_flat_output_names_match_default_and_custom(tmp_path):
    """默认名与自定义名一致时（logits/boxes）映射值仍指向原始访问路径。"""
    _exporter, result, _path = _export(tmp_path, _TwoFlatOutputModel(), "flat_default.onnx")
    assert result.output_names == ["logits", "boxes"]
    assert result.extra["output_path_map"] == {"logits": "logits", "boxes": "boxes"}


@pytest.mark.skipif(not HAS_ONNX, reason="onnx 未安装")
def test_output_names_count_mismatch_still_raises(tmp_path):
    """自定义 output_names 数量不匹配时仍抛 ValueError（回归）。"""
    exporter = ONNXExporter(_NestedTwoOutputModel(), input_shape=(3, 16, 16))
    path = os.path.join(str(tmp_path), "bad_names.onnx")
    with pytest.raises(ValueError, match="output_names"):
        exporter.export(path, output_names=["only_one"])


@pytest.mark.skipif(not HAS_ORT, reason="onnxruntime 未安装")
@pytest.mark.skipif(not HAS_ONNX, reason="onnx 未安装")
def test_verify_after_custom_output_names_reports_final_names(tmp_path):
    """自定义输出名导出后 verify 通过，逐输出名报告最终输出名且回填误差。"""
    exporter, result, _path = _export(
        tmp_path,
        _NestedTwoOutputModel(),
        "custom_verify.onnx",
        output_names=["logits", "boxes"],
    )

    report = exporter.verify(result, num_samples=2)

    assert report.passed is True
    assert [item["name"] for item in report.outputs] == ["logits", "boxes"]
    assert result.parity_max_abs_diff is not None


@pytest.mark.skipif(not HAS_ONNX, reason="onnx 未安装")
def test_output_path_map_remap_preserves_order(tmp_path):
    """重映射按输出展平顺序一一对应，不依赖字典巧合。"""
    _exporter, result, _path = _export(
        tmp_path,
        _NestedTwoOutputModel(),
        "order.onnx",
        output_names=["out_b", "out_a"],
    )

    # 第一个输出对应默认 "cls"（路径 "cls"），第二个对应 "box_main"（路径 "box.main"）。
    assert result.extra["output_path_map"] == {"out_b": "cls", "out_a": "box.main"}


@pytest.mark.skipif(not HAS_ONNX, reason="onnx 未安装")
def test_export_result_sidecar_roundtrip_with_custom_names(tmp_path):
    """保存/加载 sidecar 后 output_path_map 与最终输出名保持一致。"""
    from dvisionix.export import ExportResult

    _exporter, result, _path = _export(
        tmp_path,
        _NestedTwoOutputModel(),
        "roundtrip.onnx",
        output_names=["logits", "boxes"],
    )
    sidecar = os.path.join(str(tmp_path), "roundtrip.onnx.json")
    result.save(sidecar)
    restored = ExportResult.load(sidecar)

    assert restored.output_names == ["logits", "boxes"]
    assert restored.extra["output_path_map"] == {"logits": "cls", "boxes": "box.main"}
