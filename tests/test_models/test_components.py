# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 模型组件化架构测试：backbone / neck / head 组件与构建入口。
"""模型组件化架构测试：backbone / neck / head 组件与构建入口。"""

import pytest

torch = pytest.importorskip("torch")

from dvisionix.models import HEADS, MODELS, NECKS, build_head, build_model, build_neck


def test_fpn_build_and_forward():
    fpn = build_neck({"type": "fpn", "in_channels": [64, 128, 256], "out_channels": 64})
    feats = [torch.randn(1, c, 32 // (2**i), 32 // (2**i)) for i, c in enumerate([64, 128, 256])]
    out = fpn(feats)
    assert len(out) == 3
    assert all(o.shape[1] == 64 for o in out)


def test_heads_shapes():
    cls_head = build_head({"type": "cls_head", "in_channels": 16, "num_classes": 5})
    assert cls_head(torch.randn(2, 16)).shape == (2, 5)

    seg_head = build_head(
        {"type": "seg_head", "in_channels": 16, "num_classes": 4, "output_size": [8, 8]}
    )
    assert seg_head(torch.randn(2, 16, 4, 4)).shape == (2, 4, 8, 8)

    det_head = build_head(
        {"type": "yolo_head", "in_channels_list": [16], "num_classes": 3, "strides": [8]}
    )
    out = det_head([torch.randn(2, 16, 4, 4)])
    assert out["cls"][0].shape == (2, 3, 4, 4)
    assert out["reg"][0].shape == (2, 4, 4, 4)


def test_registries_contain_components():
    assert "fpn" in NECKS
    assert "cls_head" in HEADS
    assert "seg_head" in HEADS
    assert "yolo_head" in HEADS
    # 生产内置模型/头保留；已退出的 Toy 注册不再存在
    assert "linear_classifier" in MODELS and "segmentation_model" in MODELS
    assert "fcos" in MODELS and "yolo" in MODELS
    assert "det_head" not in HEADS and "DetHead" not in HEADS
    for key in (
        "simple_cnn",
        "SimpleCNN",
        "simple_segmentation",
        "SimpleSegmentationModel",
        "grid_detection",
        "GridDetectionModel",
    ):
        assert key not in MODELS


def test_default_models_build_and_forward():
    """生产默认配置中的模型可通过注册表构建并在 CPU 上前向。"""
    from dvisionix.config import Config

    cls_model = build_model(Config.from_default("classification").model.to_dict())
    assert cls_model(torch.randn(2, 3, 32, 32)).shape == (2, 10)

    det_model = build_model(Config.from_default("detection").model.to_dict())
    out = det_model(torch.randn(2, 3, 64, 64))
    assert isinstance(out, dict) and len(out["cls"]) == 4
    assert out["cls"][0].shape[:2] == (2, 3)

    seg_model = build_model(Config.from_default("segmentation").model.to_dict())
    assert seg_model(torch.randn(2, 3, 64, 64)).shape == (2, 19, 64, 64)


def test_base_model_contract():
    from dvisionix.models.base import TASK_TYPES, BaseModel

    assert "classification" in TASK_TYPES
    with pytest.raises(ValueError):
        BaseModel(task_type="not_a_task")
