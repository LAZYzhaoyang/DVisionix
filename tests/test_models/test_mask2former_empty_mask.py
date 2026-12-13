# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-026 回归：Mask2Former 全背景 mask 的 -inf 注意力掩码产生 NaN。
"""BUG-026 回归：全背景 mask 的 query 不得产生 NaN。

历史缺陷：mask attention 把「上一轮 sigmoid > 0.5」当作可见位置，背景位置加
``-inf``。若某个 query 的预测掩码全为背景（训练早期、全背景 query 很常见），整行
都是 ``-inf`` → softmax 分母为 0 → NaN → loss 与权重被污染。

修复约定（``_build_attn_mask`` 的 docstring 同步写明）：

- 部分背景的 query 保持原语义（只有预测前景位置可见）；
- 某一层整行全背景的 query，在该层回退为**无 mask 注意力**（该层所有位置可见）；
- 全部层都全背景时整行掩码恒 0，等价于「不传 attn_mask」，输出与不做 mask 约束
  完全一致且有限。
"""

import pytest

torch = pytest.importorskip("torch")

from dvisionix.models.heads.segmentation.mask2former import (
    Mask2FormerHead,
    _build_attn_mask,
    _MaskAttentionDecoderLayer,
)

pytestmark = pytest.mark.unit

IN_CHANNELS = (16, 32, 64)
LEVEL_HW = ((16, 16), (8, 8), (4, 4))
FINEST_HW = LEVEL_HW[0]
NEG_INF = float("-inf")


def _head(**overrides) -> Mask2FormerHead:
    kwargs = dict(
        in_channels_list=list(IN_CHANNELS),
        num_classes=3,
        d_model=16,
        num_queries=6,
        num_decoder_layers=2,
        num_heads=2,
        dropout=0.0,
    )
    kwargs.update(overrides)
    return Mask2FormerHead(**kwargs)


def _feats(batch: int = 2, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    return [
        torch.randn(batch, channels, h, w, generator=generator)
        for channels, (h, w) in zip(IN_CHANNELS, LEVEL_HW)
    ]


def _assert_finite(tensor, what: str) -> None:
    assert torch.isfinite(tensor).all(), f"{what} 出现 NaN/Inf"


# ---------------------------------------------------------------------------
# 1. 掩码构造语义（单元级）
# ---------------------------------------------------------------------------
def test_attn_mask_falls_back_for_all_background_query():
    """全背景 query 整行不得是 -inf；部分背景 query 保留屏蔽；全前景 query 全可见。"""
    mask_logits = torch.full((1, 3, 4, 4), -10.0)
    mask_logits[0, 1, 0:2, 0:2] = 10.0  # 部分前景
    mask_logits[0, 2] = 10.0  # 全前景

    attn_mask = _build_attn_mask(mask_logits, [(4, 4), (2, 2)])

    assert attn_mask.shape == (1, 3, 4 * 4 + 2 * 2), "多尺度掩码应按 memory 拼接顺序展开"
    masked = attn_mask == NEG_INF

    # 全背景 query：每一层都回退为无 mask → 整行可见（修复前整行 -inf → softmax NaN）
    assert not masked[0, 0].any(), "全背景 query 的整行掩码仍全为 -inf，softmax 会 NaN（BUG-026）"
    _assert_finite(attn_mask[0, 0], "全背景 query 的回退掩码")

    # 部分前景 query：前景可见、背景屏蔽（原语义不变）
    assert masked[0, 1].any(), "部分前景 query 的背景位置应保留 -inf 屏蔽"
    assert (~masked[0, 1]).any(), "部分前景 query 的前景位置应可见"
    assert masked[0, 1].sum() < masked[0, 1].numel(), "部分前景 query 不应整行被屏蔽"

    # 全前景 query：所有位置可见
    assert not masked[0, 2].any(), "全前景 query 的掩码应全部为 0"


def test_all_background_decoder_layer_matches_no_mask_path():
    """整行全背景时解码层输出必须与「不传 attn_mask」逐元素一致。"""
    torch.manual_seed(0)
    layer = _MaskAttentionDecoderLayer(d_model=16, num_heads=2, dim_feedforward=32, dropout=0.0)
    layer.eval()

    batch, num_queries = 2, 3
    level_hw = [(4, 4), (2, 2)]
    memory = torch.randn(batch, sum(h * w for h, w in level_hw), 16)
    tgt = torch.randn(batch, num_queries, 16)
    query = torch.randn(batch, num_queries, 16)
    all_background_logits = torch.full((batch, num_queries, 4, 4), -10.0)

    with torch.no_grad():
        out_no_mask = layer(tgt, query, memory, level_hw, None)
        out_fallback = layer(tgt, query, memory, level_hw, all_background_logits)

    _assert_finite(out_fallback, "全背景 mask 的解码层输出")
    assert torch.allclose(
        out_no_mask, out_fallback, atol=1e-6, rtol=0.0
    ), "全背景 query 的回退语义应与「不传 attn_mask」等价"


# ---------------------------------------------------------------------------
# 2. 整模型：全背景 query 输出无 NaN（修复前 NaN）
# ---------------------------------------------------------------------------
def test_full_model_all_background_queries_is_finite():
    """把 mask_embed 置零 → 所有 query 的 mask logits 恰为 0 → 全背景，输出必须有限。"""
    torch.manual_seed(0)
    head = _head()
    head.eval()
    with torch.no_grad():
        head.mask_embed.weight.zero_()
        head.mask_embed.bias.zero_()
        preds = head(_feats())

    for key, tensor in preds.items():
        _assert_finite(tensor, f"全背景 query 的 {key}")

    # 该场景下掩码恰好全部回退：掩码矩阵应全 0（等价不传 attn_mask）
    zero_logits = torch.zeros(2, head.num_queries, *FINEST_HW)
    attn_mask = _build_attn_mask(zero_logits, list(LEVEL_HW))
    assert torch.equal(attn_mask, torch.zeros_like(attn_mask)), "全背景 query 的掩码应全部回退为 0"


def test_full_model_all_background_queries_backward_is_finite():
    """全背景 query 的反向也必须有限（NaN 会经 softmax 污染所有解码器权重梯度）。"""
    torch.manual_seed(0)
    head = _head()
    head.train()
    with torch.no_grad():
        head.mask_embed.weight.zero_()
        head.mask_embed.bias.zero_()

    preds = head(_feats())
    loss = sum(tensor.pow(2).sum() for tensor in preds.values())
    loss.backward()
    _assert_finite(loss.detach(), "全背景 query 的 loss")
    bad = [
        name
        for name, param in head.named_parameters()
        if param.grad is not None and not torch.isfinite(param.grad).all()
    ]
    assert bad == [], f"全背景 query 的反向出现 NaN/Inf 梯度：{bad}"


# ---------------------------------------------------------------------------
# 3. 整模型：全背景 / 部分前景 / 全前景 query 混合
# ---------------------------------------------------------------------------
def test_full_model_mixed_mask_queries_is_finite(monkeypatch):
    """混合场景（全背景 + 部分前景 + 全前景 query）前向/反向均有限。"""
    torch.manual_seed(1)
    head = _head()
    head.train()

    batch = 2
    crafted = torch.full((batch, head.num_queries, *FINEST_HW), -10.0)
    crafted[:, 1, 4:12, 4:12] = 10.0  # 部分前景
    crafted[:, 2] = 10.0  # 全前景
    # 其余 query 保持全背景

    monkeypatch.setattr(head, "_predict_masks", lambda mask_embeds, feats_ms: crafted)

    preds = head(_feats(batch=batch))
    for key, tensor in preds.items():
        _assert_finite(tensor, f"混合 mask 场景的 {key}")

    loss = sum(tensor.pow(2).sum() for tensor in preds.values())
    loss.backward()
    bad = [
        name
        for name, param in head.named_parameters()
        if param.grad is not None and not torch.isfinite(param.grad).all()
    ]
    assert bad == [], f"混合 mask 场景的反向出现 NaN/Inf 梯度：{bad}"
