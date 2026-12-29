# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-053 回归测试：导出错误抛 ExportError 并可被 DVisionixError 统一捕获。
"""BUG-053 回归测试：导出模块 ``ExportError`` 接线。

背景：``ExportError`` 定义后从未被 raise；实际导出/校验失败抛出的都是
torch/onnxruntime 的裸异常（或零散 ``ValueError``），调用方无法统一捕获。

修复后的契约（保持既有已测试异常契约兼容）：

- 导出执行失败（``torch.onnx.export`` 抛错）→ ``ExportError``（`from exc` 保留原因，
  且仍兼容 ``RuntimeError`` 捕获）；
- ``verify`` 加载损坏/不存在的 ONNX、或 PyTorch 与 ONNX 输出数量不一致 →
  ``ExportError``；
- sidecar 读写失败（``ExportResult.save`` / ``ExportResult.load``）→ ``ExportError``；
- 参数/结构校验仍保留既有类型：``build_exporter`` 未注册格式 → ``ConfigError``；
  ``backend``/``dynamic_axes``/``output_names``/``num_samples`` 等非法参数 →
  ``ValueError``；``_flatten_outputs`` 非法叶子/无 Tensor → ``TypeError``/``ValueError``；
  TensorRT 占位 → ``NotImplementedError``；
- 所有领域导出错误均可被 ``except DVisionixError`` 捕获。
"""

import os

import pytest
import torch

from dvisionix.errors import ConfigError, DVisionixError, ExportError
from dvisionix.export import ONNXExporter, build_exporter
from dvisionix.export import onnx_exporter as onnx_exporter_module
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


def test_export_error_is_dvisionix_error_and_catchable():
    error = ExportError("导出失败", hint="检查模型可追踪性")
    assert isinstance(error, DVisionixError)
    assert str(error) == "导出失败\n提示：检查模型可追踪性"

    caught = None
    try:
        raise ExportError("boom", hint="retry")
    except DVisionixError as exc:
        caught = exc
    assert isinstance(caught, ExportError)


def test_export_runtime_failure_wrapped_in_export_error(tmp_path, monkeypatch):
    """``torch.onnx.export`` 执行失败 → ExportError（保留原因链与 RuntimeError 兼容）。"""
    exporter = ONNXExporter(IsolatedSimpleCNN(num_classes=3), input_shape=(3, 32, 32))

    def _boom(*args, **kwargs):
        raise RuntimeError("torch-export-boom")

    monkeypatch.setattr(torch.onnx, "export", _boom)

    with pytest.raises(ExportError) as excinfo:
        exporter.export(str(tmp_path / "model.onnx"))

    error = excinfo.value
    assert isinstance(error, DVisionixError)
    assert isinstance(error, RuntimeError)  # 兼容既有按 RuntimeError 捕获的调用方/测试
    assert "torch-export-boom" in str(error)
    assert isinstance(error.__cause__, RuntimeError)
    assert error.hint and ("模型" in error.hint or "导出" in error.hint)


def test_export_runtime_failure_catchable_as_dvisionix_error(tmp_path, monkeypatch):
    """调用方 ``except DVisionixError`` 可统一兜底导出失败。"""
    exporter = ONNXExporter(IsolatedSimpleCNN(num_classes=4), input_shape=(3, 32, 32))

    def _boom(*args, **kwargs):
        raise ValueError("内部导出错误")

    monkeypatch.setattr(torch.onnx, "export", _boom)

    with pytest.raises(DVisionixError) as excinfo:
        exporter.export(str(tmp_path / "model.onnx"))
    assert isinstance(excinfo.value, ExportError)
    assert "内部导出错误" in str(excinfo.value)


@pytest.mark.skipif(not HAS_ORT, reason="onnxruntime 未安装")
def test_verify_corrupt_onnx_raises_export_error(tmp_path):
    """verify 无法加载损坏/非法 ONNX 文件 → ExportError（而不是裸 onnxruntime 异常）。"""
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"this is not an onnx model")
    exporter = ONNXExporter(IsolatedSimpleCNN(num_classes=3), input_shape=(3, 32, 32))

    with pytest.raises(ExportError) as excinfo:
        exporter.verify(str(bad))

    error = excinfo.value
    assert isinstance(error, DVisionixError)
    assert "校验失败" in str(error) or "无法加载" in str(error)
    assert "bad.onnx" in str(error)
    assert error.hint and ("导出" in error.hint or "ONNX" in error.hint)
    assert isinstance(error.__cause__, Exception)


@pytest.mark.skipif(not HAS_ORT, reason="onnxruntime 未安装")
def test_verify_output_count_mismatch_raises_export_error(tmp_path, monkeypatch):
    """PyTorch 与 ONNX 输出数量不一致属于校验失败 → ExportError。"""
    exporter = ONNXExporter(IsolatedSimpleCNN(num_classes=3), input_shape=(3, 32, 32))
    path = str(tmp_path / "ok.onnx")
    exporter.export(path)

    real_flatten = onnx_exporter_module._flatten_outputs

    def _extra_output(outputs):
        tensors, names, paths = real_flatten(outputs)
        return tensors + [tensors[0]], names + ["extra"], {**paths, "extra": "extra"}

    monkeypatch.setattr(onnx_exporter_module, "_flatten_outputs", _extra_output)
    with pytest.raises(ExportError, match="输出数量不一致") as excinfo:
        exporter.verify(path)
    assert isinstance(excinfo.value, DVisionixError)
    assert excinfo.value.hint


# ---------------------------------------------------------------------------
# sidecar 读写失败：ExportError（export/base.py 的接入点）
# ---------------------------------------------------------------------------


def test_export_result_save_failure_raises_export_error(tmp_path):
    """sidecar 写盘失败（父路径是文件）→ ExportError。"""
    from dvisionix.export import ExportResult

    result = ExportResult(
        path="m.onnx",
        format="onnx",
        input_names=["input"],
        input_shapes=[[1, 3, 8, 8]],
        output_names=["output"],
    )
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(ExportError) as excinfo:
        result.save(str(blocker / "m.onnx.json"))
    assert isinstance(excinfo.value, DVisionixError)
    assert "sidecar" in str(excinfo.value)
    assert excinfo.value.hint


def test_export_result_load_failures_raise_export_error(tmp_path):
    """sidecar 不存在 / 非法 JSON / 结构非法 → ExportError（且保留 from 原因）。"""
    from dvisionix.export import ExportResult

    with pytest.raises(ExportError, match="不存在") as missing:
        ExportResult.load(str(tmp_path / "nope.json"))
    assert isinstance(missing.value.__cause__, FileNotFoundError)

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    with pytest.raises(ExportError, match="不是合法 JSON"):
        ExportResult.load(str(corrupt))

    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text("{}", encoding="utf-8")
    with pytest.raises(ExportError, match="结构非法") as excinfo:
        ExportResult.load(str(incomplete))
    assert isinstance(excinfo.value.__cause__, KeyError)
    assert "重新导出" in (excinfo.value.hint or "")


def test_export_result_from_dict_keeps_documented_type_errors():
    """``ExportResult.from_dict`` 本身仍按文档抛 TypeError/KeyError（不改成 ExportError）。"""
    from dvisionix.export import ExportResult

    with pytest.raises(TypeError):
        ExportResult.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        ExportResult.from_dict({})


# ---------------------------------------------------------------------------
# 兼容性：既有已测试异常契约保持不变
# ---------------------------------------------------------------------------


def test_build_exporter_unknown_format_keeps_config_error():
    """未注册格式是配置选择错误：保留 ConfigError（现契约 + 测试锁定），仍可统一捕获。"""
    with pytest.raises(ConfigError) as excinfo:
        build_exporter("not-a-format", IsolatedSimpleCNN(num_classes=4))
    assert isinstance(excinfo.value, DVisionixError)
    assert "onnx" in str(excinfo.value)


def test_tensorrt_placeholder_keeps_not_implemented_error(tmp_path):
    exporter = build_exporter("tensorrt", IsolatedSimpleCNN(num_classes=4))
    with pytest.raises(NotImplementedError, match="TensorRT"):
        exporter.export(os.path.join(str(tmp_path), "model.trt"))


def test_parameter_validation_keeps_value_error(tmp_path):
    """参数校验类错误仍为 ValueError（不改成 ExportError，避免破坏既有测试契约）。"""
    exporter = ONNXExporter(IsolatedSimpleCNN(num_classes=3), input_shape=(3, 32, 32))
    with pytest.raises(ValueError, match="backend"):
        exporter.export(str(tmp_path / "a.onnx"), backend="nope")
    with pytest.raises(ValueError, match="dynamic_axes"):
        exporter.export(str(tmp_path / "b.onnx"), backend="dynamo", dynamic_batch=True)
    with pytest.raises(ValueError, match="num_samples"):
        exporter.verify(str(tmp_path / "a.onnx"), num_samples=0)


@pytest.mark.skipif(not (HAS_ONNX and HAS_ORT), reason="需要 onnx 与 onnxruntime")
def test_verify_success_still_returns_report(tmp_path):
    """正常导出 + verify 仍返回 VerifyReport（ExportError 不误伤成功路径）。"""
    from dvisionix.export import VerifyReport

    exporter = ONNXExporter(IsolatedSimpleCNN(num_classes=3), input_shape=(3, 32, 32))
    result = exporter.export(str(tmp_path / "ok.onnx"))
    report = exporter.verify(result, num_samples=1)
    assert isinstance(report, VerifyReport)
    assert report.passed is True
