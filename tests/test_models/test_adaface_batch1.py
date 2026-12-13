# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-025 回归：AdaFace 在 batch=1 时 std 无偏估计产生 NaN，margin/logits/梯度全污染。
"""BUG-025 回归：AdaFace 在 batch=1 时不能出现 NaN。

历史缺陷：``Adaptive margin`` 用 ``norms.std()``（默认无偏估计）。batch_size=1 时
自由度 N-1=0，PyTorch 返回 NaN → ``m_adapt`` NaN → margin 后的 logits、loss、梯度
全部 NaN（末尾不足一个 batch、小数据集、单样本推理都会踩到）。

修复约定：
- ``N >= 2`` 保持无偏 std（与官方 AdaFace 公式一致，数值对拍）；
- ``N < 2`` 时 std 取常数 0（等价于「无法估计批内方差」），margin 退化为常数
  ``m * sigmoid(0) = 0.5m``，输出有限；
- 零方差（N>=2 但范数全相等）同样安全：分子恒 0，分母 ``std + eps`` 不除零。
"""

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from dvisionix.models.heads import AdaFaceHead

pytestmark = pytest.mark.unit

IN_CHANNELS = 16
NUM_CLASSES = 5


def _head(**overrides) -> AdaFaceHead:
    kwargs = dict(in_channels=IN_CHANNELS, num_classes=NUM_CLASSES, s=30.0, m=0.4, t=1.0)
    kwargs.update(overrides)
    return AdaFaceHead(**kwargs)


def _features(batch: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, IN_CHANNELS, generator=generator)


def _reference_adaface(weight, features, labels, s=30.0, m=0.4, t=1.0):
    """测试内官方 AdaFace 公式参考实现（N>=2 用无偏 std；N<2 用 std=0 回退）。"""
    weight_norm = F.normalize(weight, dim=1)
    feature_norm = F.normalize(features, dim=1)
    cos = (feature_norm @ weight_norm.t()).clamp(-1.0 + 1e-4, 1.0 - 1e-4)
    norms = features.norm(dim=1).clamp(min=1e-6)
    if norms.numel() >= 2:
        std = norms.std()
    else:
        std = torch.zeros((), dtype=norms.dtype, device=norms.device)
    margin = m * torch.sigmoid((norms - norms.mean()) / (std + 1e-6) * t)
    theta = torch.acos(cos)
    one_hot = F.one_hot(labels, num_classes=weight.shape[0]).to(cos.dtype)
    target_cos = torch.cos(theta + margin[:, None] * one_hot)
    return (cos * (1 - one_hot) + target_cos * one_hot) * s


def _assert_finite_tensor(tensor, what: str) -> None:
    assert torch.isfinite(tensor).all(), f"{what} 出现 NaN/Inf：{tensor}"


# ---------------------------------------------------------------------------
# BUG-025 核心：batch=1 前向 + 反向无 NaN
# ---------------------------------------------------------------------------
def test_batch_one_forward_and_backward_is_finite():
    """batch=1 训练态前向/反向：logits、loss、参数与输入梯度都必须有限（修复前 NaN）。"""
    torch.manual_seed(0)
    head = _head().train()
    features = _features(1).requires_grad_(True)

    logits = head(features, labels=torch.tensor([2]))
    _assert_finite_tensor(logits, "batch=1 logits")

    loss = logits.sum()
    loss.backward()
    _assert_finite_tensor(features.grad, "batch=1 输入梯度")
    _assert_finite_tensor(head.weight.grad, "batch=1 分类头权重梯度")
    assert float(features.grad.abs().sum()) > 0.0, "batch=1 的输入梯度不应全零"


def test_batch_one_without_labels_is_finite():
    """batch=1 且无 labels（推理路径）本来就不走 margin，也必须保持有限。"""
    head = _head().eval()
    logits = head(_features(1))
    _assert_finite_tensor(logits, "batch=1 无 labels 的 logits")
    assert logits.shape == (1, NUM_CLASSES)


def test_batch_one_matches_reference_fallback():
    """batch=1 的 margin 回退语义：std=0 → m_adapt = 0.5m（与参考实现一致）。"""
    torch.manual_seed(3)
    head = _head().train()
    features = _features(1, seed=3)
    labels = torch.tensor([1])

    with torch.no_grad():
        logits = head(features, labels=labels)
        reference = _reference_adaface(
            head.weight.detach(), features, labels, s=head.s, m=head.m, t=head.t
        )
    assert torch.allclose(
        logits, reference, atol=1e-5, rtol=0.0
    ), f"batch=1 回退结果与参考实现不一致：\n{logits}\n{reference}"


# ---------------------------------------------------------------------------
# N>=2 与官方公式对拍（无偏 std 语义保持不变）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("batch", [2, 4, 16])
def test_batch_ge2_matches_official_reference(batch):
    """N>=2 必须与官方 AdaFace 公式（无偏 std）对拍，修复不得改变原语义。"""
    torch.manual_seed(7)
    head = _head().train()
    features = _features(batch, seed=7)
    labels = torch.arange(batch) % NUM_CLASSES

    with torch.no_grad():
        logits = head(features, labels=labels)
        reference = _reference_adaface(
            head.weight.detach(), features, labels, s=head.s, m=head.m, t=head.t
        )
    assert torch.allclose(logits, reference, atol=1e-5, rtol=0.0), (
        f"batch={batch} 与官方公式不一致：max diff=" f"{(logits - reference).abs().max().item()}"
    )


def test_zero_variance_norms_is_finite():
    """N>=2 但所有特征范数相同（std=0）：margin 退化但仍必须有限，不得除零。"""
    torch.manual_seed(11)
    head = _head().train()
    base = F.normalize(_features(1, seed=11), dim=1)
    features = base.repeat(2, 1).requires_grad_(True)
    labels = torch.tensor([0, 3])

    logits = head(features, labels=labels)
    _assert_finite_tensor(logits, "零方差 batch 的 logits")
    logits.sum().backward()
    _assert_finite_tensor(features.grad, "零方差 batch 的输入梯度")


# ---------------------------------------------------------------------------
# AMP（autocast fp16）路径：半精度下 acos/clamp 余量保护必须仍然有效
# ---------------------------------------------------------------------------
def test_batch_one_under_amp_autocast_is_finite():
    """autocast(fp16) + batch=1：cos 的 clamp 余量与 std 回退都要保证前向/反向有限。"""
    torch.manual_seed(13)
    head = _head().train()
    features = _features(1, seed=13).requires_grad_(True)

    with torch.autocast(device_type="cpu", dtype=torch.float16):
        logits = head(features, labels=torch.tensor([0]))
    _assert_finite_tensor(logits.float(), "autocast batch=1 logits")
    logits.float().sum().backward()
    _assert_finite_tensor(features.grad, "autocast batch=1 输入梯度")
    _assert_finite_tensor(head.weight.grad, "autocast batch=1 权重梯度")


# ---------------------------------------------------------------------------
# 任务级集成：分类任务 batch=1 训练步（真实触发路径：末尾 batch / 小数据集）
# ---------------------------------------------------------------------------
_STAGES = [
    {"type": "conv_norm_act", "in_channels": 3, "out_channels": 8, "stride": 2},
    {"type": "conv_norm_act", "in_channels": 8, "out_channels": 16, "stride": 2},
]


def test_classification_task_batch_one_step_is_finite():
    """ClassificationTask 在最后只剩 1 个样本时的训练步：loss 与梯度必须有限。"""
    from dvisionix.models import build_model
    from dvisionix.training import ClassificationTask

    torch.manual_seed(17)
    model = build_model(
        {
            "type": "linear_classifier",
            "num_classes": NUM_CLASSES,
            "backbone": {"type": "sequential_backbone", "stages": _STAGES},
            "head": {"type": "adaface_head", "num_classes": NUM_CLASSES},
        }
    )
    model.train()
    task = ClassificationTask(num_classes=NUM_CLASSES)
    batch = {"image": torch.randn(1, 3, 32, 32), "label": torch.tensor([4])}

    result = task.training_step(model, batch, torch.device("cpu"))
    loss = result["loss"]
    assert torch.isfinite(loss), f"batch=1 训练步 loss 非有限：{loss}"
    loss.backward()

    bad_grads = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and (param.grad is None or not torch.isfinite(param.grad).all())
    ]
    assert bad_grads == [], f"batch=1 训练步出现 None/NaN 梯度：{bad_grads}"
