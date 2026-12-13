# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-042 回归测试：dynamo 导出前后临时切 eval、恢复训练态与 BN 统计。
"""BUG-042 回归测试：dynamo 导出的 eval 切换与状态恢复。

契约 ``docs/contracts/08-export.md`` C-EXP-05/C-EXP-06 规定：导出器构造期**不**切
eval，真正的临时切换必须发生在 ``export`` 内并在 ``finally`` 恢复。修复前 dynamo
分支没有包 ``_temporary_eval``，训练态的 BatchNorm（batch 统计）与 Dropout 会被写进
ONNX，导致导出的 ONNX 输出与 PyTorch ``eval()`` 输出不一致，且调用方模型在导出后
可能被留在非预期状态。
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from dvisionix.export import ONNXExporter

#: dynamo 后端可选依赖；缺失时整组用例跳过（契约 C-EXP-06）
pytest.importorskip("onnxscript")
#: 数值比对需要 onnxruntime
pytest.importorskip("onnxruntime")
import onnxruntime as ort  # noqa: E402


class _BNModel(nn.Module):
    """Conv-BN-ReLU-Dropout 小模型：训练态与评估态输出必然不同。"""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.dropout = nn.Dropout(p=0.5)
        self.fc = nn.Linear(8 * 8 * 8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """训练态专属缩放 -> Conv -> BN -> ReLU -> Dropout -> FC。

        ``self.training`` 分支刻意保留：torch 2.14 的 dynamo 导出会把 BatchNorm /
        Dropout 的训练语义在翻译阶段归一化为推理语义，只看这两个算子无法稳定暴露
        「导出时模型处于训练态」；显式依赖 ``self.training`` 的分支会把导出模式直接
        刻进 ONNX 计算图，使回归测试不依赖具体 torch 版本的算子翻译行为。
        """
        if self.training:
            x = x * 2.0
        x = self.dropout(torch.relu(self.bn(self.conv(x))))
        return self.fc(x.flatten(1))


def _make_trained_model() -> _BNModel:
    """构造 running stats 已偏离默认值的模型，并保持 ``training=True``。"""
    torch.manual_seed(0)
    model = _BNModel()
    model.train()
    for _ in range(2):
        # 刻意使用均值/方差远离 (0, 1) 的 batch，让 BN running stats 非默认。
        model(torch.randn(8, 3, 8, 8) * 2.0 + 1.0)
    return model


def _dummy_input() -> torch.Tensor:
    """确定性 dummy 输入（与训练 batch 分布不同）。"""
    torch.manual_seed(1234)
    return torch.randn(1, 3, 8, 8)


def test_dynamo_export_restores_training_and_bn_running_stats(tmp_path):
    """导出后 ``model.training`` 与 BN running stats 必须原样恢复。"""
    model = _make_trained_model()
    running_mean = model.bn.running_mean.clone()
    running_var = model.bn.running_var.clone()
    assert model.training is True
    assert not torch.allclose(running_mean, torch.zeros_like(running_mean))

    exporter = ONNXExporter(model, dummy_inputs=_dummy_input(), device="cpu")
    exporter.export(str(tmp_path / "model.onnx"), backend="dynamo")

    assert model.training is True
    assert torch.equal(model.bn.running_mean, running_mean)
    assert torch.equal(model.bn.running_var, running_var)


def test_dynamo_onnx_output_matches_pytorch_eval(tmp_path):
    """修复前：训练态 BN/Dropout 写进 ONNX，与 PyTorch eval 输出不一致。"""
    model = _make_trained_model()
    dummy = _dummy_input()
    path = str(tmp_path / "model.onnx")
    exporter = ONNXExporter(model, dummy_inputs=dummy, device="cpu")
    exporter.export(path, backend="dynamo")

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    onnx_out = session.run(None, {session.get_inputs()[0].name: dummy.numpy()})[0]

    model.eval()
    with torch.no_grad():
        torch_out = model(dummy).numpy()

    max_abs_diff = float(np.abs(onnx_out - torch_out).max())
    assert np.allclose(onnx_out, torch_out, rtol=1e-3, atol=1e-5), (
        f"ONNX 输出与 PyTorch eval 不一致：max_abs_diff={max_abs_diff:.3e}"
        "（dynamo 导出必须临时切到 eval）"
    )
    # verify 内部用 eval 参考输出比对，修复前同样会失败。
    assert exporter.verify(path)


def test_dynamo_export_switches_to_eval_and_restores_on_failure(tmp_path, monkeypatch):
    """异常路径：导出期间处于 eval，异常后仍恢复原训练态（``finally`` 语义）。"""
    model = _make_trained_model()
    observed = {}

    def _failing_export(export_model, *args, **kwargs):
        observed["training"] = export_model.training
        raise RuntimeError("boom")

    monkeypatch.setattr(torch.onnx, "export", _failing_export)
    exporter = ONNXExporter(model, dummy_inputs=_dummy_input(), device="cpu")
    with pytest.raises(RuntimeError, match="boom"):
        exporter.export(str(tmp_path / "broken.onnx"), backend="dynamo")

    assert observed["training"] is False
    assert model.training is True
