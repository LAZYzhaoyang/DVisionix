# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-044 回归测试：MaskFormer/Mask2Former full 模式 dict 输出经 Predictor 推理。
"""BUG-044 回归测试：MaskFormer / Mask2Former full 模式（dict 输出）的推理链路。

修复前 ``SegmentationPredictor`` 无条件把模型输出当张量做 ``argmax``：MaskFormer
``output_mode="full"`` 返回 ``{"pred_logits", "pred_masks", "semantic_logits"}`` 时直接
``AttributeError: 'dict' object has no attribute 'float'/'argmax'``，``tools/infer.py``
的实例/全景分割推理不可用。

修复后 dict 输出走模型 ``decode``（``maskformer_decode``）：实例框/分数/标签从解码后的
逐实例掩码得到，语义类别图由 ``semantic_logits`` 还原，二者都按 ``PreprocessMeta``
（含 letterbox offset）反变换回原图。
"""

import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from dvisionix.inference import PreprocessMeta
from dvisionix.inference.predictors import SegmentationPredictor
from dvisionix.inference.results import Results
from dvisionix.models import build_model

NUM_CLASSES = 3
IMAGE_SIZE = 64
#: 多尺度骨干（3 个 stride=2 stage -> 特征图分辨率为输入的 1/2、1/4、1/8）
BACKBONE = {
    "type": "sequential_backbone",
    "stages": [
        {"type": "conv_norm_act", "in_channels": 3, "out_channels": 16, "stride": 2},
        {"type": "conv_norm_act", "in_channels": 16, "out_channels": 32, "stride": 2},
        {"type": "conv_norm_act", "in_channels": 32, "out_channels": 64, "stride": 2},
    ],
    "features_only": True,
}


def _image(height: int = 37, width: int = 53, seed: int = 0) -> np.ndarray:
    """构造确定性的 uint8 RGB(HWC) 测试图像。"""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def _maskformer_model(output_mode: str = "full", num_classes: int = NUM_CLASSES):
    """构建轻量 MaskFormerHead 分割模型（``full`` 模式输出 dict + decode）。"""
    torch.manual_seed(0)
    return build_model(
        {
            "type": "segmentation_model",
            "num_classes": num_classes,
            "backbone": BACKBONE,
            "head": {
                "type": "maskformer_head",
                "num_classes": num_classes,
                "d_model": 32,
                "num_queries": 8,
                "output_mode": output_mode,
            },
        }
    )


def _make_predictor(model, **kwargs) -> SegmentationPredictor:
    return SegmentationPredictor(
        model,
        "segmentation",
        device="cpu",
        image_size=IMAGE_SIZE,
        **kwargs,
    )


def _assert_instance_fields(result: Results, orig_hw=(37, 53)) -> None:
    """断言 Results 的实例字段（boxes/scores/labels）形状/类型/范围一致。"""
    assert result.boxes is not None and result.boxes.ndim == 2 and result.boxes.shape[1] == 4
    assert result.boxes.dtype == np.float32
    assert result.scores is not None and result.labels is not None
    assert result.scores.shape == result.labels.shape == (len(result.boxes),)
    assert result.labels.dtype == np.int64
    height, width = orig_hw
    if result.boxes.size:
        assert (result.boxes[:, [0, 2]] >= 0).all()
        assert (result.boxes[:, [0, 2]] <= width - 1).all()
        assert (result.boxes[:, [1, 3]] >= 0).all()
        assert (result.boxes[:, [1, 3]] <= height - 1).all()
        assert (result.labels >= 0).all() and (result.labels < NUM_CLASSES).all()


class _RawFullModel(nn.Module):
    """无 ``decode`` 的自定义 full 模式模型（验证 ``maskformer_decode`` 回退路径）。

    前向输出 dict，掩码分辨率为输入的 1/8；查询 0 = 左上四分之一（类别 1），
    查询 1 = 左下四分之一（类别 2），其余为背景。
    """

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> dict:
        batch, _channels, height, width = x.shape
        mask_h, mask_w = max(height // 8, 1), max(width // 8, 1)
        pred_masks = torch.full((batch, 2, mask_h, mask_w), -10.0)
        pred_masks[:, 0, : mask_h // 2, : mask_w // 2] = 10.0
        pred_masks[:, 1, mask_h // 2 :, : mask_w // 2] = 10.0
        # (B, Q=2, C+1=4)：查询 0 -> 类别 1，查询 1 -> 类别 2，背景 logit 很低
        pred_logits = torch.tensor(
            [[[0.0, 10.0, 0.0, -10.0], [0.0, 0.0, 10.0, -10.0]]],
            dtype=torch.float32,
        ).expand(batch, -1, -1)
        return {"pred_logits": pred_logits, "pred_masks": pred_masks}


class _ForwardWrapper(nn.Module):
    """模拟 DDP / torch.compile：只代理前向，不转发 ``decode`` 等自定义方法。"""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def test_full_model_predict_returns_results():
    """full 模式真实模型推理：修复前 dict 输出被当张量 argmax 直接 AttributeError。"""
    model = _maskformer_model()
    result = _make_predictor(model).predict(_image())

    assert isinstance(result, Results)
    assert result.task_type == "segmentation"
    assert result.orig_size == (37, 53)
    assert result.mask is not None
    assert result.mask.shape == (37, 53)
    assert result.mask.dtype == np.int64
    assert set(np.unique(result.mask)).issubset(set(range(NUM_CLASSES)))
    _assert_instance_fields(result)
    # Results 必须可 JSON 序列化（CLI 落盘路径）
    payload = result.to_dict()
    assert json.loads(json.dumps(payload, ensure_ascii=False))["task_type"] == "segmentation"


def test_full_model_predict_uses_model_decode():
    """dict 输出必须走模型自己的 ``decode``（而不是硬编码后处理）。"""
    model = _maskformer_model()
    calls: dict = {}
    real_decode = model.decode

    def tracking_decode(preds, image_hw, **kwargs):
        calls["count"] = calls.get("count", 0) + 1
        calls["kwargs"] = dict(kwargs)
        return real_decode(preds, image_hw, **kwargs)

    model.decode = tracking_decode  # 实例属性遮蔽类方法，模拟可观测的 decode
    result = _make_predictor(model, score_threshold=0.2, mask_threshold=0.4).predict(_image())

    assert calls["count"] == 1
    assert calls["kwargs"]["score_threshold"] == 0.2
    assert calls["kwargs"]["mask_threshold"] == 0.4
    assert isinstance(result, Results)


def test_wrapped_model_decode_is_unwrapped():
    """DDP / compile 包装层不转发自定义方法：先剥包装再 ``decode``（DR-MODEL-03）。"""
    inner = _maskformer_model()
    result = _make_predictor(_ForwardWrapper(inner)).predict(_image())
    assert isinstance(result, Results)
    assert result.mask.shape == (37, 53)


def test_full_output_without_decode_falls_back_to_maskformer_decode():
    """没有 ``decode`` 的自定义 full 模型退回共享契约解码器 ``maskformer_decode``。"""
    model = _RawFullModel()
    result = _make_predictor(model).predict(_image())

    assert isinstance(result, Results)
    assert result.mask.shape == (37, 53) and result.mask.dtype == np.int64
    _assert_instance_fields(result)
    # 两个查询各有一个实例（左上 / 左下四分之一），包围盒应非空
    assert result.boxes.shape == (2, 4)
    np.testing.assert_allclose(result.scores, [1.0, 1.0], atol=1e-3)
    assert result.labels.tolist() == [1, 2]
    # 左上四分之一：原图 (37,53) 的 x≈[0, 26]、y≈[0, 18.5]
    top_left = result.boxes[result.labels.tolist().index(1)]
    assert top_left[0] == pytest.approx(0, abs=1.0) and top_left[1] == pytest.approx(0, abs=1.0)
    assert top_left[2] == pytest.approx(53 / 2, abs=1.0)
    assert top_left[3] == pytest.approx(37 / 2, abs=1.0)
    # 语义类别图：类别 1 在左上、类别 2 在左下
    mask = result.mask
    assert mask[5, 5] == 1
    assert mask[30, 5] == 2


def _controlled_full_preds() -> dict:
    """构造受控 dict 输出（掩码分辨率 = 网络输入分辨率，便于手算反变换）。"""
    # 网络输入 64x64；查询 0 的实例掩码 = 行 7:27、列 6:31（字母盒内的内容区域）
    pred_masks = torch.full((1, 2, 64, 64), -10.0)
    pred_masks[0, 0, 7:27, 6:31] = 10.0
    pred_logits = torch.tensor(
        [[[0.0, 10.0, 0.0, -10.0], [10.0, 0.0, 0.0, -10.0]]], dtype=torch.float32
    )
    semantic = torch.full((1, 3, 64, 64), -10.0)
    semantic[0, 1, 7:27, 6:31] = 10.0
    semantic[0, 0, 0:7, :] = 10.0
    semantic[0, 2, 27:, :] = 10.0
    return {"pred_logits": pred_logits, "pred_masks": pred_masks, "semantic_logits": semantic}


def test_dict_output_with_letterbox_meta_inverts_boxes_and_mask():
    """dict 输出的实例框/语义 mask 必须参与 letterbox offset 反变换（BUG-043 协同）。"""
    model = _RawFullModel()  # 只用其 decode 回退；preds 由受控 dict 提供
    predictor = _make_predictor(model)
    meta = PreprocessMeta(
        original_size=(40, 50),
        processed_size=(64, 64),
        scale=(1.0, 1.0),
        pad_left=6,
        pad_top=7,
    )
    result = predictor._postprocess(_controlled_full_preds(), meta, (64, 64))

    # 实例框：掩码坐标 == 网络输入坐标 -> 先减 (pad_left, pad_top)，scale=1
    assert result.boxes.shape == (1, 4)
    np.testing.assert_allclose(result.boxes[0], [0.0, 0.0, 25.0, 20.0], atol=1.0)
    assert result.labels.tolist() == [1]
    # 语义 mask：类别 1 区域同样回到原图内容坐标，padding 行/列不应混入
    assert result.mask.shape == (40, 50)
    assert result.mask[0, 0] == 1  # 原图内容内（processed 行 7、列 6）
    assert result.mask[39, 49] == 2  # 内容底部（processed 行 27+）


def test_full_model_return_probs_writes_original_size_probs():
    """``return_probs=True`` 时 dict 路径也输出原图尺寸的 softmax 概率。"""
    model = _maskformer_model()
    result = _make_predictor(model, return_probs=True).predict(_image())
    probs = result.meta.get("probs")
    assert probs is not None
    assert probs.shape == (NUM_CLASSES, 37, 53)
    assert probs.dtype == np.float32
    np.testing.assert_allclose(probs.sum(axis=0), 1.0, atol=1e-5)


def test_full_model_empty_instances_keep_shapes():
    """高阈值过滤掉全部实例时仍返回合法的空实例字段（不是 None）。"""
    model = _maskformer_model()
    result = _make_predictor(model, score_threshold=1.1).predict(_image())
    assert result.boxes.shape == (0, 4)
    assert result.scores.shape == (0,)
    assert result.labels.shape == (0,)
    assert result.mask.shape == (37, 53)


def test_semantic_output_mode_still_uses_tensor_path():
    """非 full 模式（张量语义 logits）路径保持原行为：argmax + nearest 回原图。"""
    model = _maskformer_model(output_mode="semantic")
    predictor = _make_predictor(model)
    result = predictor.predict(_image())
    assert isinstance(result, Results)
    assert result.mask.shape == (37, 53) and result.mask.dtype == np.int64
    assert result.boxes is None and result.scores is None and result.labels is None


def test_unrecognized_dict_output_raises_inference_error():
    """无法识别的 dict 输出给出领域异常，而不是裸 AttributeError/KeyError。"""
    from dvisionix.errors import InferenceError

    predictor = _make_predictor(_RawFullModel())
    meta = PreprocessMeta(original_size=(37, 53), processed_size=(64, 64), scale=(2.0, 1.0))
    with pytest.raises(InferenceError, match="pred_logits"):
        predictor._postprocess({"foo": torch.zeros(1)}, meta, (64, 64))
