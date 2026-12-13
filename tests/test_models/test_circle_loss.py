# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-020 回归测试：CircleLoss 按官方公式（归一化余弦 + detach 的自适应 alpha）。
"""BUG-020 回归测试：``CircleLoss`` 对齐官方 Circle Loss（Sun et al. 2020）。

修复前的根因（``dvisionix/models/losses/classification.py::CircleLoss``）：

1. 用 ``s = max(|logits|.max(), 1)`` 启发式「猜」输入缩放再相除当余弦相似度，
   而不是由调用方声明 ``scale`` 或校验输入本身就是余弦相似度 —— ``30*cos`` 这类
   head 输出会被错误还原（只有 ``max|cos|=1`` 时才碰巧对）；
2. ``alpha_p``/``alpha_n`` 未 ``detach`` —— 自适应 margin 系数被梯度回传污染；
3. 正负项各自 ``softplus`` 再相加，而官方公式是 ``softplus(logsumexp(负) +
   logsumexp(正))``（Eq.4）；且正类被当作相似度 0 的伪负类参与 ``logsumexp``。

本文件锁定修复后的语义：

1. 与测试内独立的官方公式参考实现数值对拍（1e-6）；
2. ``alpha`` 为 detach 的常数（``requires_grad is False``），对输入的梯度与
   「alpha 当常数」的参考实现一致（旧实现 alpha 参与梯度，必然对不上）；
3. 输入契约：``logits`` 是余弦相似度（``scale=None``，越界报错）；head 输出的
   ``s*cos`` 必须显式传 ``scale=s``；``scale`` 与输入缩放的组合不改变损失；
4. ``CircleLossHead`` 的 cos 由归一化特征/类中心计算：特征整体缩放不改变 loss。
"""

import pytest
import torch
import torch.nn.functional as F

from dvisionix.models import CircleLossHead
from dvisionix.models.losses import CircleLoss

pytestmark = pytest.mark.unit

GAMMA = 80.0
MARGIN = 0.25
N, C = 6, 5


def _make_cos(seed=0):
    """构造 [-1, 1] 内的受控余弦相似度矩阵（随机后归一化到单位行、再夹到余弦范围）。"""
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(N, C, generator=g)
    cos = raw / raw.norm(dim=1, keepdim=True)
    return cos.clamp(-1.0, 1.0)


def _make_targets(seed=0):
    g = torch.Generator().manual_seed(seed + 1)
    return torch.randint(0, C, (N,), generator=g)


def _official_circle_loss(cos, targets, gamma=GAMMA, margin=MARGIN):
    """测试内独立参考实现：官方 Circle Loss Eq.4（单正类分类用法）。

    L = softplus( logsumexp_n(gamma * alpha_n * (cos_n - delta_n))
                  + logsumexp_p(-gamma * alpha_p * (cos_p - delta_p)) )
    alpha_p = relu(1 + m - cos_p).detach()，alpha_n = relu(cos_n + m).detach()；
    delta_p = 1 - m，delta_n = m。负类集合排除正类（正类相似度不是负样本）。
    """
    one_hot = F.one_hot(targets, num_classes=cos.shape[1]).to(cos.dtype)
    cos_p = (cos * one_hot).sum(dim=1)
    alpha_p = ((1.0 + margin) - cos_p).clamp_min(min=0.0).detach() * gamma
    alpha_n = (cos + margin).clamp_min(min=0.0).detach() * gamma
    logit_p = -alpha_p * (cos_p - (1.0 - margin))
    logit_n = alpha_n * (cos - margin)
    logit_n = logit_n.masked_fill(one_hot.bool(), float("-inf"))
    return F.softplus(torch.logsumexp(logit_n, dim=1) + logit_p).mean()


def _circle_alpha_terms(loss_fn, cos, targets):
    """取模块内部 detach 后的 alpha_p / alpha_n（用于断言其为常数）。"""
    one_hot = F.one_hot(targets, num_classes=cos.shape[1]).to(cos.dtype)
    return loss_fn._alpha_terms(cos, one_hot)


# ---------------------------------------------------------------------------
# 1. 与官方公式对拍
# ---------------------------------------------------------------------------


def test_circle_loss_matches_official_formula():
    cos = _make_cos()
    targets = _make_targets()
    loss = CircleLoss()(cos, targets)
    expected = _official_circle_loss(cos, targets)
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(("gamma", "margin"), [(80.0, 0.25), (256.0, 0.4), (1.0, 0.0)])
def test_circle_loss_matches_official_formula_with_hyperparams(gamma, margin):
    cos = _make_cos(seed=3)
    targets = _make_targets(seed=3)
    loss = CircleLoss(gamma=gamma, margin=margin)(cos, targets)
    expected = _official_circle_loss(cos, targets, gamma=gamma, margin=margin)
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-6)


def test_circle_loss_removes_positive_class_from_negatives():
    """正类不能被当作相似度 0 的负类参与 logsumexp（官方负类集合排除正类）。

    用很小的 ``gamma`` 放大相对差异（此时各负类 logit 接近 0，多一个伪负类会把
    ``logsumexp`` 从 ``log(C-1)`` 抬到约 ``log(C)``）。
    """
    gamma = 0.01
    cos = _make_cos(seed=5)
    targets = _make_targets(seed=5)
    loss = CircleLoss(gamma=gamma)(cos, targets)

    # 手工构造「错误地」把正类当相似度 0 的负类参与 logsumexp 的实现，二者必须不同
    one_hot = F.one_hot(targets, num_classes=C).to(cos.dtype)
    cos_p = (cos * one_hot).sum(dim=1)
    alpha_p = ((1.0 + MARGIN) - cos_p).clamp_min(min=0.0).detach() * gamma
    alpha_n = ((cos * (1.0 - one_hot)) + MARGIN).clamp_min(min=0.0).detach() * gamma
    logit_p = -alpha_p * (cos_p - (1.0 - MARGIN))
    logit_n = alpha_n * (cos * (1.0 - one_hot) - MARGIN)
    buggy = F.softplus(torch.logsumexp(logit_n, dim=1) + logit_p).mean()
    assert torch.isfinite(buggy)
    assert not torch.allclose(loss, buggy, rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------------------
# 2. alpha 是 detach 的常数
# ---------------------------------------------------------------------------


def test_circle_loss_alpha_is_detached_constant():
    cos = _make_cos(seed=7).requires_grad_(True)
    targets = _make_targets(seed=7)
    _, alpha_p, alpha_n = _circle_alpha_terms(CircleLoss(), cos, targets)
    assert alpha_p.requires_grad is False
    assert alpha_n.requires_grad is False
    # 数值上也等价于官方公式的 relu 形式
    one_hot = F.one_hot(targets, num_classes=C).to(cos.dtype)
    cos_p = (cos * one_hot).sum(dim=1).detach()
    expected_p = ((1.0 + MARGIN) - cos_p).clamp_min(min=0.0) * GAMMA
    expected_n = (cos.detach() + MARGIN).clamp_min(min=0.0) * GAMMA
    torch.testing.assert_close(alpha_p, expected_p, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(alpha_n, expected_n, rtol=1e-6, atol=1e-6)


def test_circle_loss_gradient_matches_reference_with_detached_alpha():
    """对输入的梯度必须与「alpha 当常数」的参考实现一致（旧实现 alpha 参与反传）。"""
    cos = _make_cos(seed=11).requires_grad_(True)
    targets = _make_targets(seed=11)
    loss = CircleLoss()(cos, targets)
    loss.backward()
    grad_impl = cos.grad.detach().clone()

    cos2 = cos.detach().clone().requires_grad_(True)
    ref = _official_circle_loss(cos2, targets)
    ref.backward()
    torch.testing.assert_close(grad_impl, cos2.grad, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. 输入契约：归一化余弦 / 显式 scale，不做 max(|logits|) 启发式
# ---------------------------------------------------------------------------


def test_circle_loss_accepts_cosine_similarity_input():
    cos = _make_cos()
    targets = _make_targets()
    loss = CircleLoss()(cos, targets)
    assert torch.isfinite(loss).all()


def test_circle_loss_rejects_non_cosine_input_without_scale():
    """不传 scale 却把 30*cos 当余弦输入 → 必须明确报错，而不是静默启发式缩放。"""
    cos = _make_cos()
    targets = _make_targets()
    with pytest.raises(ValueError, match="scale"):
        CircleLoss()(30.0 * cos, targets)


def test_circle_loss_scale_removes_input_scaling_explicitly():
    """head 输出 s*cos 必须传 scale=s 才能还原 cos；显式缩放组合不改变 loss。"""
    cos = _make_cos()
    targets = _make_targets()
    base = CircleLoss()(cos, targets)

    for scale in (1.0, 7.5, 30.0):
        scaled = CircleLoss(scale=scale)(scale * cos, targets)
        torch.testing.assert_close(scaled, base, rtol=1e-6, atol=1e-6)

    for bad in (0.0, -3.0):
        with pytest.raises(ValueError, match="scale"):
            CircleLoss(scale=bad)


# ---------------------------------------------------------------------------
# 4. cos 由归一化特征计算（CircleLossHead：特征/类中心 L2 归一化）
# ---------------------------------------------------------------------------


def test_circle_head_normalizes_features_so_scale_does_not_change_loss():
    torch.manual_seed(0)
    head = CircleLossHead(in_channels=8, num_classes=C, s=30.0).eval()
    loss_fn = CircleLoss(scale=30.0)
    x = torch.randn(N, 8)
    targets = _make_targets()

    with torch.no_grad():
        logits = head(x)
        loss = loss_fn(logits, targets)
        # 特征整体放大/缩小都不改变归一化余弦 → 不改变 loss
        for factor in (0.1, 10.0):
            loss_scaled = loss_fn(head(factor * x), targets)
            torch.testing.assert_close(loss_scaled, loss, rtol=1e-6, atol=1e-6)
        # 类中心整体缩放同样不改变 loss
        head_scaled = CircleLossHead(in_channels=8, num_classes=C, s=30.0)
        head_scaled.load_state_dict(head.state_dict())
        with torch.no_grad():
            head_scaled.weight.mul_(4.0)
        torch.testing.assert_close(loss_fn(head_scaled(x), targets), loss, rtol=1e-6, atol=1e-6)

    # head 输出 = s*cos，范围确认（供调用方选择 scale）
    assert float(logits.abs().max()) <= 30.0 + 1e-3


def test_circle_head_and_loss_end_to_end_decreases():
    torch.manual_seed(0)
    head = CircleLossHead(in_channels=8, num_classes=C, s=30.0)
    loss_fn = CircleLoss(scale=30.0)
    opt = torch.optim.Adam(list(head.parameters()), lr=1e-2)
    x = torch.randn(N, 8)
    targets = _make_targets()

    first = last = None
    for _ in range(15):
        opt.zero_grad()
        loss = loss_fn(head(x), targets)
        loss.backward()
        opt.step()
        if first is None:
            first = loss.item()
        last = loss.item()
    assert last < first
