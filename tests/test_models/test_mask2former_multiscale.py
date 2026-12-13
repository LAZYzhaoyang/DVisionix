# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-024 回归：Mask2Former 头必须使用 PixelDecoder 的全部特征层（消除死参数）。
"""BUG-024 回归：Mask2Former 头必须消费 PixelDecoder 的全部特征层。

历史缺陷：``Mask2FormerHead.forward`` 只取 ``feats_ms[0]``（最精细层）做 flatten
memory 与 mask 预测，PixelDecoder 里其余层的 ``fpn.*`` 卷积从不参与前向 —— 这些
参数没有梯度（死参数）。单卡训练只是白算参数，多卡 DDP 在默认
``find_unused_parameters=False`` 时第二个迭代直接抛「unused parameters」中断。

修复后：全部层同时进入交叉注意力 memory 与逐层 mask 预测（各层 logits 双线性
上采样到最细分辨率后求均值），PixelDecoder 的每个参数都参与损失；输出契约
（``pred_logits`` / ``pred_masks`` / ``semantic_logits`` 的分辨率与键）保持不变，
state_dict 也没有新增参数。
"""

import pytest

torch = pytest.importorskip("torch")

from dvisionix.models.heads.segmentation.mask2former import Mask2FormerHead

pytestmark = pytest.mark.unit

#: 三层骨干特征：通道逐层翻倍、分辨率逐层减半（最精细在前，与 PixelDecoder 输入一致）。
IN_CHANNELS = (16, 32, 64)
LEVEL_HW = ((16, 16), (8, 8), (4, 4))


def _head(**overrides) -> Mask2FormerHead:
    """构造小号 Mask2Former 头（dropout=0 保证前向确定，便于断言可复现）。"""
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
    """确定性多尺度特征：[(B,16,16,16), (B,32,8,8), (B,64,4,4)]。"""
    generator = torch.Generator().manual_seed(seed)
    return [
        torch.randn(batch, channels, h, w, generator=generator)
        for channels, (h, w) in zip(IN_CHANNELS, LEVEL_HW)
    ]


def _loss_on_outputs(preds):
    """所有输出都参与的标量损失，用于把梯度送到 head 的每条参数路径。"""
    return (
        preds["pred_logits"].pow(2).sum()
        + preds["pred_masks"].pow(2).sum()
        + preds["semantic_logits"].pow(2).sum()
    )


def test_pixel_decoder_returns_all_levels():
    """PixelDecoder 的输出是「最精细在前」的完整多尺度列表（修复的输入前提）。"""
    head = _head()
    with torch.no_grad():
        feats_ms = head.pixel_decoder(_feats())
    assert isinstance(feats_ms, list), f"PixelDecoder 应返回列表，实际 {type(feats_ms)}"
    assert len(feats_ms) == len(IN_CHANNELS)
    assert [tuple(f.shape[-2:]) for f in feats_ms] == list(LEVEL_HW)
    assert [f.shape[1] for f in feats_ms] == [head.d_model] * len(IN_CHANNELS)


def test_all_pixel_decoder_parameters_receive_gradients():
    """BUG-024 核心断言：PixelDecoder 的每个参数都参与损失并拿到非零梯度。

    修复前：``fpn.1.*`` / ``fpn.2.*``（非最细层）从不参与前向 → ``grad is None``；
    多卡 DDP 随后报 unused parameters。修复后：全部参数有有限、非零梯度。
    """
    torch.manual_seed(0)
    head = _head()
    head.train()
    feats = _feats()
    for feat in feats:
        feat.requires_grad_(True)

    preds = head(feats)
    _loss_on_outputs(preds).backward()

    missing = []
    for name, param in head.pixel_decoder.named_parameters():
        if param.grad is None:
            missing.append(f"{name}: grad=None")
        elif not torch.isfinite(param.grad).all():
            missing.append(f"{name}: grad 非有限")
        elif float(param.grad.abs().sum()) == 0.0:
            missing.append(f"{name}: grad 全零")
    assert missing == [], "PixelDecoder 存在未参与损失的参数（BUG-024）：" + "; ".join(missing)

    # 反向证明「全部特征层都被消费」：每一层输入特征的梯度也必须非空。
    for level, feat in enumerate(feats):
        assert feat.grad is not None, f"第 {level} 层输入特征没有梯度，说明该层未被使用"
        assert torch.isfinite(feat.grad).all(), f"第 {level} 层输入特征梯度非有限"
        assert float(feat.grad.abs().sum()) > 0.0, f"第 {level} 层输入特征梯度全零"


def test_every_pixel_decoder_level_affects_output():
    """行为断言：PixelDecoder 的每一层输出都必须进入 head 前向。

    把真实 PixelDecoder 的输出列表里**某一层**加扰动、其余层（含最细层）保持原值后
    重新前向：输出必须变化。修复前 head 只取 ``feats_ms[0]``，非最细层被完全丢弃 →
    输出逐元素相同（BUG-024）。不能靠扰动**输入**特征判别：PixelDecoder 的自顶向下
    融合会让粗层输入影响最细层输出，修复前扰动输入同样会改变结果。
    """
    torch.manual_seed(0)
    head = _head()
    head.eval()
    feats = _feats()
    with torch.no_grad():
        feats_ms = head.pixel_decoder(feats)
        base = head(feats)

    original_decoder = head.pixel_decoder
    for level in range(len(feats_ms)):
        head.pixel_decoder = _PerturbedPixelDecoder(feats_ms, level)
        try:
            with torch.no_grad():
                out = head(feats)
        finally:
            head.pixel_decoder = original_decoder

        assert not torch.allclose(
            out["pred_masks"], base["pred_masks"]
        ), f"只扰动第 {level} 层 PixelDecoder 输出后 pred_masks 不变，该层未被消费（BUG-024）"
        assert not torch.allclose(
            out["semantic_logits"], base["semantic_logits"]
        ), f"只扰动第 {level} 层 PixelDecoder 输出后 semantic_logits 不变，该层未被消费（BUG-024）"


class _PerturbedPixelDecoder(torch.nn.Module):
    """把真实 PixelDecoder 的输出列表中某一层加扰动，其余层保持原值。

    用于断言 head 前向真的消费了该层输出（nn.Module 的子模块不能替换成普通函数，
    因此用很小的 Module 包装）。
    """

    def __init__(self, feats_ms, level: int):
        super().__init__()
        self.feats_ms = [feat.detach() for feat in feats_ms]
        self.level = int(level)

    def forward(self, feats):
        perturbed = [feat.clone() for feat in self.feats_ms]
        perturbed[self.level] = perturbed[self.level] + 0.5
        return perturbed


def test_output_contract_uses_finest_resolution():
    """输出契约不变：mask/semantic 仍以最精细特征分辨率为准（下游 loss/decode 依赖）。"""
    head = _head()
    with torch.no_grad():
        preds = head(_feats())
    batch, finest_hw = 2, LEVEL_HW[0]
    assert set(preds.keys()) == {"pred_logits", "pred_masks", "semantic_logits"}
    assert preds["pred_logits"].shape == (batch, head.num_queries, head.num_classes + 1)
    assert preds["pred_masks"].shape == (batch, head.num_queries, *finest_hw)
    assert preds["semantic_logits"].shape == (batch, head.num_classes, *finest_hw)
    for tensor in preds.values():
        assert torch.isfinite(tensor).all(), "输出出现 NaN/Inf"


def test_semantic_mode_returns_finest_map():
    """非 full 模式（语义分割）仍返回 (B,C,H,W)，行为与修复前一致。"""
    head = _head(output_mode="semantic")
    with torch.no_grad():
        semantic = head(_feats())
    assert isinstance(semantic, torch.Tensor)
    assert semantic.shape == (2, head.num_classes, *LEVEL_HW[0])
    assert torch.isfinite(semantic).all()


def test_single_level_input_still_works():
    """单层输入（改回退路径）不能崩：仍返回 full 模式 dict。"""
    head = _head(in_channels_list=[32])
    with torch.no_grad():
        preds = head([torch.randn(1, 32, 8, 8)])
    assert preds["pred_masks"].shape == (1, head.num_queries, 8, 8)
    assert torch.isfinite(preds["pred_masks"]).all()
