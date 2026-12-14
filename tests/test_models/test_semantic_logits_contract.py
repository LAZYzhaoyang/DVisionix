# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-027 回归：MaskFormer/Mask2Former `semantic_logits` 统一为语义概率图。
"""BUG-027 回归：MaskFormer / Mask2Former ``semantic_logits`` 统一为语义概率图。

官方 MaskFormer / Mask2Former 的语义分数是
``score_c = sum_q softmax(pred_logits)[..., :C]_{q,c} * sigmoid(pred_masks[q])``。
多个 query 预测同一类时单类分数可超过 1、逐像素各类之和也一般不为 1；因此本库把
``semantic_logits`` 统一为**按像素类别归一化后的概率图**
（``p_c = score_c / sum_c' score_c'``，值域 ``[0, 1]``、同一像素各类之和为 1），
其 argmax 与官方未归一化分数完全等价（`BUG-027`）。

修复前：``MaskFormerHead`` 用未 sigmoid 的 ``pred_masks`` 做加权和 → ``semantic``
可越界、与 ``Mask2FormerHead`` 不一致；下游 ``SegmentationPredictor`` 的 full 分支
又对语义输出做 ``softmax``，``panoptic_decode`` 与缺失字段时的回退重建口径也不一致。

修复后：两个头在 ``full`` / ``semantic`` 两种模式下都返回同一语义概率图；
``pred_logits`` / ``pred_masks`` 仍保持原始 logits 语义；predictor 的 ``mask`` 取该
概率图的 argmax，``return_probs`` 直接使用该类别概率分布（不再套 softmax），fallback
重建与 ``panoptic_decode`` 的语义口径一致。
"""

import numpy as np
import pytest
import torch

from dvisionix.inference import PreprocessMeta
from dvisionix.inference.predictors import (
    SegmentationPredictor,
    _full_semantic_logits,
)
from dvisionix.models.heads.segmentation.mask2former import Mask2FormerHead
from dvisionix.models.heads.segmentation.maskformer import MaskFormerHead
from dvisionix.training.evaluation import panoptic_decode

pytestmark = pytest.mark.unit

NUM_CLASSES = 3
NUM_QUERIES = 4
D_MODEL = 16
IN_CHANNELS = (8, 16, 32)
LEVEL_HW = ((8, 8), (4, 4), (2, 2))
OUTPUT_HW = LEVEL_HW[0]


def _feats(batch: int = 1, seed: int = 0):
    """确定性多尺度特征：[(B,8,8,8), (B,16,4,4), (B,32,2,2)]。"""
    generator = torch.Generator().manual_seed(seed)
    return [
        torch.randn(batch, channels, h, w, generator=generator)
        for channels, (h, w) in zip(IN_CHANNELS, LEVEL_HW)
    ]


def _maskformer_head(output_mode: str = "full", num_classes: int = NUM_CLASSES, seed: int = 0):
    torch.manual_seed(seed)
    return MaskFormerHead(
        in_channels_list=list(IN_CHANNELS),
        num_classes=num_classes,
        d_model=D_MODEL,
        num_queries=NUM_QUERIES,
        num_decoder_layers=2,
        num_heads=2,
        output_mode=output_mode,
    )


def _mask2former_head(output_mode: str = "full", num_classes: int = NUM_CLASSES, seed: int = 0):
    torch.manual_seed(seed)
    return Mask2FormerHead(
        in_channels_list=list(IN_CHANNELS),
        num_classes=num_classes,
        d_model=D_MODEL,
        num_queries=NUM_QUERIES,
        num_decoder_layers=2,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.0,
        output_mode=output_mode,
    )


HEAD_NAMES = ("maskformer", "mask2former")


def _make_head(name: str, output_mode: str = "full", seed: int = 0):
    """按名字构造头（每个测试独立实例，避免参数被前序测试零化影响）。"""
    if name == "maskformer":
        return _maskformer_head(output_mode=output_mode, seed=seed)
    return _mask2former_head(output_mode=output_mode, seed=seed)


def _heads(output_mode: str = "full"):
    return [(name, _make_head(name, output_mode)) for name in HEAD_NAMES]


def _reference_semantic(preds: dict, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """按官方公式手算语义分数，再按像素类别归一化（独立参考实现）。"""
    probs = torch.softmax(preds["pred_logits"].float(), dim=-1)[..., :num_classes]
    masks = preds["pred_masks"].float().sigmoid()
    raw = torch.einsum("bqc,bqhw->bchw", probs, masks)
    total = raw.sum(dim=1, keepdim=True)
    uniform = torch.full_like(raw, 1.0 / num_classes)
    return torch.where(total > 0, raw / total.clamp_min(torch.finfo(raw.dtype).tiny), uniform)


def _zero_all_parameters(module: torch.nn.Module) -> torch.nn.Module:
    """零化全部参数并切 eval：前向输出可完全手算（零 logits / 零 mask）。"""
    with torch.no_grad():
        for param in module.parameters():
            param.zero_()
    module.eval()
    return module


class _NoDecodeModel(torch.nn.Module):
    """无 ``decode`` 的最小模型壳，让 predictor 走 ``maskformer_decode`` 回退。"""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - 仅占位
        return x


def _predictor(**kwargs) -> SegmentationPredictor:
    return SegmentationPredictor(
        _NoDecodeModel(),
        "segmentation",
        device="cpu",
        image_size=OUTPUT_HW[0],
        **kwargs,
    )


def _same_size_meta() -> PreprocessMeta:
    return PreprocessMeta(
        original_size=OUTPUT_HW,
        processed_size=OUTPUT_HW,
        scale=(1.0, 1.0),
    )


# ---------------------------------------------------------------------------
# 头输出：值域 / 手算参考 / 两个头一致
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", HEAD_NAMES)
def test_semantic_logits_range_and_manual_reference(name):
    """两个头的 ``semantic_logits`` 都在 [0,1]，且等于官方公式的手算参考。"""
    head = _make_head(name).eval()
    with torch.no_grad():
        preds = head(_feats(seed=0))

    assert set(preds.keys()) == {"pred_logits", "pred_masks", "semantic_logits"}
    semantic = preds["semantic_logits"]
    assert semantic.shape == (1, NUM_CLASSES, *OUTPUT_HW)
    assert torch.isfinite(semantic).all(), f"{name}: semantic_logits 出现 NaN/Inf"
    assert float(semantic.min()) >= 0.0, f"{name}: semantic_logits 出现负值 {semantic.min()}"
    assert float(semantic.max()) <= 1.0, f"{name}: semantic_logits 超过 1（{semantic.max()}）"

    reference = _reference_semantic(preds)
    torch.testing.assert_close(semantic, reference, atol=1e-6, rtol=1e-5)

    # 概率图定义：值域 [0,1]，同一像素各类之和为 1（按像素类别归一化）。
    class_sum = semantic.sum(dim=1)
    torch.testing.assert_close(class_sum, torch.ones_like(class_sum), atol=1e-5, rtol=0.0)


def test_zeroed_heads_produce_same_hand_calculated_probability_map():
    """零参数头可手算：class_logits=0、mask logits=0 → 每类概率 1/C。

    零参数时每 query 各类 logits=0 → ``P(class=c)=1/(C+1)``（含背景）、
    ``sigmoid(mask)=0.5`` → 官方语义分数每类 ``Q * 0.5 / (C+1)``（相等），
    按像素类别归一化后每类为 ``1/C``。修复前 MaskFormer 对未 sigmoid 的 0 做
    加权和得到 0，Mask2Former 得到未归一化的 0.5；修复后两者都应为 ``1/C = 1/3``。
    """

    expected_value = 1.0 / NUM_CLASSES
    for name, head in _heads():
        _zero_all_parameters(head)
        with torch.no_grad():
            preds = head(_feats(seed=0))
        # pred_logits / pred_masks 语义不变：仍是未过 sigmoid/softmax 的原始 logits（全 0）。
        assert int(torch.count_nonzero(preds["pred_logits"])) == 0, f"{name}: pred_logits 被改动"
        assert int(torch.count_nonzero(preds["pred_masks"])) == 0, f"{name}: pred_masks 被改动"
        expected = torch.full((1, NUM_CLASSES, *OUTPUT_HW), expected_value)
        torch.testing.assert_close(
            preds["semantic_logits"],
            expected,
            atol=1e-6,
            rtol=0.0,
            msg=f"{name}: 零参数头的语义概率图应等于 1/C={expected_value}",
        )


@pytest.mark.parametrize("name", HEAD_NAMES)
def test_semantic_output_mode_returns_same_probability_map(name):
    """非 full 模式（semantic）与 full 模式的 ``semantic_logits`` 是同一概率图。"""
    full_head = _make_head(name, output_mode="full", seed=0).eval()
    semantic_head = _make_head(name, output_mode="semantic", seed=0).eval()
    feats = _feats(seed=1)
    with torch.no_grad():
        preds = full_head(feats)
        output = semantic_head(feats)

    assert isinstance(output, torch.Tensor)
    assert output.shape == (1, NUM_CLASSES, *OUTPUT_HW)
    reference = _reference_semantic(preds)
    torch.testing.assert_close(output, reference, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(preds["semantic_logits"], output, atol=0.0, rtol=0.0)
    assert float(output.min()) >= 0.0 and float(output.max()) <= 1.0


# ---------------------------------------------------------------------------
# 下游消费点：predictor / panoptic_decode 与回退重建口径一致
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", HEAD_NAMES)
def test_full_semantic_fallback_matches_head_probability_map(name):
    """缺失 ``semantic_logits`` 时的回退重建必须与头输出完全一致（BUG-027 核心）。"""
    head = _make_head(name).eval()
    with torch.no_grad():
        preds = head(_feats(seed=3))

    explicit = _full_semantic_logits(preds)
    stripped = {key: value for key, value in preds.items() if key != "semantic_logits"}
    fallback = _full_semantic_logits(stripped)

    torch.testing.assert_close(
        explicit,
        fallback,
        atol=1e-6,
        rtol=1e-5,
        msg=f"{name}: 显式 semantic_logits 与概率回退不一致",
    )
    torch.testing.assert_close(
        explicit, _reference_semantic(preds), atol=1e-6, rtol=1e-5, msg=f"{name}: 不是官方概率公式"
    )


@pytest.mark.parametrize("name", HEAD_NAMES)
def test_predictor_full_path_mask_and_probs_follow_probability_semantics(name):
    """full 模式推理：mask = 概率图 argmax；return_probs = 类别维归一化（不是 softmax）。"""
    head = _make_head(name).eval()
    with torch.no_grad():
        preds = head(_feats(seed=3))

    predictor = _predictor(return_probs=True, score_threshold=1.1)
    meta = _same_size_meta()
    result = predictor._postprocess(preds, meta, OUTPUT_HW)

    reference = _reference_semantic(preds)
    expected_mask = reference.argmax(dim=1)[0].numpy().astype(np.int64)
    np.testing.assert_array_equal(result.mask, expected_mask)

    probs = result.meta["probs"]
    assert probs.shape == (NUM_CLASSES, *OUTPUT_HW) and probs.dtype == np.float32
    expected_probs = reference[0].numpy()
    np.testing.assert_allclose(probs, expected_probs, atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(probs.sum(axis=0), 1.0, atol=1e-5)
    # 修复前 full 分支对语义图再做 softmax：与「概率图按类别归一化」不是同一分布。
    softmax_probs = torch.softmax(reference, dim=1)[0].numpy()
    assert not np.allclose(
        probs, softmax_probs, atol=1e-2
    ), f"{name}: meta['probs'] 仍是对语义图做 softmax（BUG-027）"


def test_predictor_normalizes_semantic_probability_map_for_return_probs():
    """受控语义概率图：``meta['probs']`` 是类别维归一化（各像素和 1），与 softmax 区分。"""
    semantic = torch.zeros(1, NUM_CLASSES, *OUTPUT_HW)
    semantic[0, 0, :4, :] = 0.8
    semantic[0, 1, 4:, :] = 0.6
    semantic[0, 2, :, :] = 0.1
    preds = {
        "pred_logits": torch.zeros(1, 1, NUM_CLASSES + 1),
        "pred_masks": torch.zeros(1, 1, *OUTPUT_HW),
        "semantic_logits": semantic,
    }
    predictor = _predictor(return_probs=True, score_threshold=1.1)
    result = predictor._postprocess(preds, _same_size_meta(), OUTPUT_HW)

    expected_probs = (semantic / semantic.sum(dim=1, keepdim=True))[0].numpy()
    np.testing.assert_allclose(result.meta["probs"], expected_probs, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(result.meta["probs"].sum(axis=0), 1.0, atol=1e-6)
    np.testing.assert_array_equal(result.mask, semantic.argmax(dim=1)[0].numpy())
    assert not np.allclose(
        result.meta["probs"], torch.softmax(semantic, dim=1)[0].numpy(), atol=1e-2
    )


def test_panoptic_decode_uses_probability_semantic_formula():
    """受控样例：概率口径 argmax 与旧「未 sigmoid 加权和」口径 argmax 不同。

    query0 对类 0 概率高、mask logit=+5；query1 对类 1 概率高、mask logit=+2.5。
    未 sigmoid 加权和：类 0 约 4.5 > 类 1 约 3.0 → 旧口径选类 0；
    概率公式：类 1 约 1.02 > 类 0 约 0.89 → 新口径应选类 1。
    """
    pred_logits = torch.tensor(
        [[[2.0, 0.0, -50.0, -50.0], [-50.0, 5.0, -50.0, -50.0]]], dtype=torch.float32
    )
    pred_masks = torch.tensor([[[[5.0]], [[2.5]]]], dtype=torch.float32)
    preds = {"pred_logits": pred_logits, "pred_masks": pred_masks}

    reference = _reference_semantic(preds)
    assert reference.argmax(dim=1).item() == 1, "构造样例未构成概率/原始 logits 口径区分度"

    image_hw = (1, 1)
    pan_fallback = panoptic_decode(preds, image_hw, NUM_CLASSES, score_threshold=1.5)
    assert pan_fallback[0].item() == 1 * 1000

    explicit = {**preds, "semantic_logits": reference}
    pan_explicit = panoptic_decode(explicit, image_hw, NUM_CLASSES, score_threshold=1.5)
    assert pan_explicit[0].item() == 1 * 1000


@pytest.mark.parametrize("name", HEAD_NAMES)
def test_panoptic_decode_explicit_matches_fallback(name):
    """真实头输出：``panoptic_decode`` 用显式 ``semantic_logits`` 与回退重建结果一致。"""
    head = _make_head(name).eval()
    with torch.no_grad():
        preds = head(_feats(seed=5))

    explicit = panoptic_decode(preds, OUTPUT_HW, NUM_CLASSES, score_threshold=1.5)
    stripped = {key: value for key, value in preds.items() if key != "semantic_logits"}
    fallback = panoptic_decode(stripped, OUTPUT_HW, NUM_CLASSES, score_threshold=1.5)

    assert explicit[0].shape == (*OUTPUT_HW,) and explicit[0].dtype == torch.int64
    assert torch.equal(explicit[0], fallback[0]), (
        f"{name}: panoptic_decode 的显式 semantic_logits 与概率回退不一致（BUG-027）；"
        f"例如 {int((explicit[0] != fallback[0]).sum())} 个像素类别不同"
    )
