# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-023 回归：多尺度检测头必须声明 input_style；strides 与特征层数构建期校验。
"""BUG-023 回归：多尺度检测头 input_style 声明 + strides/层数一致性构建期校验。

历史缺陷：

- FCOS / YOLO 系 / RetinaNet 头消费多尺度特征列表却未声明 ``input_style``，装配器按
  单尺度注入 ``in_channels``（FPN 统一通道时能跑、否则通道不匹配崩溃）；
- 检测器不校验 ``len(head.strides) == len(feats)``：strides 多则 decode/损失索引越界，
  少则多余的预测层被静默丢弃（``DR-MODEL-04``）。

修复后：所有多尺度检测头显式声明 ``input_style = "multi_scale"``；装配器注入
``in_channels_list``；检测器构建期对层数不一致抛 :class:`ConfigError`。
"""

import inspect
import os

import pytest

torch = pytest.importorskip("torch")

from dvisionix.config import Config
from dvisionix.errors import ConfigError
from dvisionix.models import build_model
from dvisionix.registry import HEADS

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DETECTION_CONFIGS_ROOT = os.path.join(ROOT, "configs", "detection")

#: 消费多尺度特征列表的检测头（注册名）。
MULTI_SCALE_DETECTION_HEADS = [
    "fcos_head",
    "yolo_head",
    "yolo_v10_head",
    "retinanet_head",
    "deformable_detr_head",
    "dino_head",
    "rtdetr_head",
    "rtdetr_full_head",
]

#: 单尺度检测头（不应被改成 multi_scale）。
SINGLE_SCALE_DETECTION_HEADS = [
    "detr_head",
    "centernet_head",
]

STAGES = [
    {"type": "conv_norm_act", "in_channels": 3, "out_channels": 16, "stride": 2},
    {"type": "conv_norm_act", "in_channels": 16, "out_channels": 32, "stride": 2},
    {"type": "conv_norm_act", "in_channels": 32, "out_channels": 64, "stride": 2},
]
BACKBONE = {"type": "sequential_backbone", "stages": STAGES, "features_only": True}
NECK = {"type": "fpn", "out_channels": 32}
MATCHING_STRIDES = [2, 4, 8]


def _fcos_cfg(strides):
    return {
        "type": "fcos",
        "num_classes": 3,
        "backbone": dict(BACKBONE),
        "neck": dict(NECK),
        "head": {"type": "fcos_head", "num_classes": 3, "strides": list(strides)},
    }


def _yolo_cfg(strides, detector="yolo", head="yolo_head"):
    return {
        "type": detector,
        "num_classes": 3,
        "backbone": dict(BACKBONE),
        "neck": dict(NECK),
        "head": {"type": head, "num_classes": 3, "strides": list(strides)},
    }


# ---------- 1. 头声明 ----------


@pytest.mark.unit
@pytest.mark.parametrize("name", MULTI_SCALE_DETECTION_HEADS)
def test_multi_scale_detection_heads_declare_input_style(name):
    """所有消费多尺度特征的检测头必须显式声明 input_style="multi_scale"。"""
    assert name in HEADS, f"{name} 未注册"
    head_cls = HEADS.get(name)
    assert (
        getattr(head_cls, "input_style", "single_scale") == "multi_scale"
    ), f"{name} 消费多尺度特征列表却未声明 input_style='multi_scale'（DR-MODEL-04）"
    params = inspect.signature(head_cls.__init__).parameters
    assert "in_channels_list" in params, f"{name} 构造签名必须支持装配器注入的 in_channels_list"


@pytest.mark.unit
@pytest.mark.parametrize("name", SINGLE_SCALE_DETECTION_HEADS)
def test_single_scale_detection_heads_stay_single_scale(name):
    """单尺度检测头（取最后一层）不得被误标为 multi_scale。"""
    assert name in HEADS, f"{name} 未注册"
    head_cls = HEADS.get(name)
    assert getattr(head_cls, "input_style", "single_scale") != "multi_scale"
    # 单尺度头仍接受 in_channels（装配器注入最后一层通道数）
    assert "in_channels" in inspect.signature(head_cls.__init__).parameters


# ---------- 2. 装配器注入 in_channels_list ----------


@pytest.mark.unit
@pytest.mark.parametrize(
    "detector,head,head_extra,extra",
    [
        ("fcos", "fcos_head", {"strides": MATCHING_STRIDES}, {}),
        ("yolo", "yolo_head", {"strides": MATCHING_STRIDES}, {}),
        ("yolo_v10", "yolo_v10_head", {"strides": MATCHING_STRIDES}, {}),
        (
            "retinanet",
            "retinanet_head",
            {"num_anchors": 9},
            {"strides": MATCHING_STRIDES, "base_sizes": [8, 16, 32]},
        ),
    ],
)
def test_assembler_injects_in_channels_list(detector, head, head_extra, extra):
    """多尺度头由装配器注入 in_channels_list（FPN 统一通道折叠为等长列表）。"""
    cfg = {
        "type": detector,
        "num_classes": 3,
        "backbone": dict(BACKBONE),
        "neck": dict(NECK),
        "head": {"type": head, "num_classes": 3, **head_extra},
        **extra,
    }
    model = build_model(cfg)
    assert model.head.input_style == "multi_scale"
    assert model.head.in_channels_list == [32, 32, 32]
    assert model.head.in_channels == 32
    assert model.num_feature_levels == 3
    preds = model(torch.randn(1, 3, 64, 64))
    assert "cls" in preds and len(preds["cls"]) == 3


# ---------- 3. strides 与特征层数不一致 -> 构建期 ConfigError ----------


@pytest.mark.unit
@pytest.mark.parametrize("strides", [[2, 4], [2, 4, 8, 16]])
def test_fcos_strides_count_mismatch_raises(strides):
    """FCOS：strides 少则静默丢层、多则越界 -> 构建期必须报 ConfigError。"""
    with pytest.raises(ConfigError) as excinfo:
        build_model(_fcos_cfg(strides))
    message = str(excinfo.value)
    assert "strides" in message and "3" in message
    assert "提示" in message


@pytest.mark.unit
@pytest.mark.parametrize("strides", [[2, 4], [2, 4, 8, 16]])
def test_yolo_strides_count_mismatch_raises(strides):
    """YOLO：strides 与特征层数不一致 -> ConfigError。"""
    with pytest.raises(ConfigError, match="strides"):
        build_model(_yolo_cfg(strides))


@pytest.mark.unit
@pytest.mark.parametrize("strides", [[2, 4], [2, 4, 8, 16]])
def test_yolo_v10_strides_count_mismatch_raises(strides):
    """NMS-free YOLO：strides 与特征层数不一致 -> ConfigError（不得静默丢层）。"""
    with pytest.raises(ConfigError, match="strides"):
        build_model(_yolo_cfg(strides, detector="yolo_v10", head="yolo_v10_head"))


@pytest.mark.unit
@pytest.mark.parametrize("strides", [[2, 4], [2, 4, 8, 16]])
def test_retinanet_strides_count_mismatch_raises(strides):
    """RetinaNet：检测器 strides（anchor 生成器）与特征层数不一致 -> ConfigError。"""
    with pytest.raises(ConfigError, match="strides"):
        build_model(
            {
                "type": "retinanet",
                "num_classes": 3,
                "backbone": dict(BACKBONE),
                "neck": dict(NECK),
                "head": {"type": "retinanet_head", "num_classes": 3, "num_anchors": 9},
                "strides": list(strides),
                "base_sizes": [8, 16, 32, 64][: len(strides)],
            }
        )


@pytest.mark.unit
def test_yolov9_strides_count_mismatch_raises():
    """YOLOv9 主头：strides 与 neck 输出层数不一致 -> ConfigError。"""
    stages = [
        {"type": "conv_norm_act", "in_channels": 3, "out_channels": 16, "stride": 4},
        {"type": "conv_norm_act", "in_channels": 16, "out_channels": 32, "stride": 2},
        {"type": "conv_norm_act", "in_channels": 32, "out_channels": 64, "stride": 2},
        {"type": "conv_norm_act", "in_channels": 64, "out_channels": 128, "stride": 2},
    ]
    with pytest.raises(ConfigError, match="strides"):
        build_model(
            {
                "type": "yolo_v9",
                "num_classes": 3,
                "backbone": {
                    "type": "sequential_backbone",
                    "stages": stages,
                    "features_only": True,
                },
                "neck": {"type": "panet", "out_channels": 32},
                "head": {"type": "yolo_head", "num_classes": 3, "strides": [4, 8, 16]},
            }
        )


@pytest.mark.unit
def test_yolov9_main_head_gets_in_channels_list():
    """YOLOv9 主头同样按 input_style 注入 in_channels_list（aux 头保持单层注入）。"""
    stages = [
        {"type": "conv_norm_act", "in_channels": 3, "out_channels": 16, "stride": 4},
        {"type": "conv_norm_act", "in_channels": 16, "out_channels": 32, "stride": 2},
        {"type": "conv_norm_act", "in_channels": 32, "out_channels": 64, "stride": 2},
        {"type": "conv_norm_act", "in_channels": 64, "out_channels": 128, "stride": 2},
    ]
    model = build_model(
        {
            "type": "yolo_v9",
            "num_classes": 3,
            "backbone": {"type": "sequential_backbone", "stages": stages, "features_only": True},
            "neck": {"type": "panet", "out_channels": 32},
            "head": {"type": "yolo_head", "num_classes": 3, "strides": [4, 8, 16, 32]},
            "aux_head": {"type": "yolo_head", "num_classes": 3},
            "aux_stage_index": 1,
        }
    )
    assert model.head.input_style == "multi_scale"
    assert model.head.in_channels_list == [32, 32, 32, 32]
    assert model.num_feature_levels == 4
    # aux 头消费单层特征：仍走 in_channels 注入，不得破坏 BUG-011 的 aux stride 逻辑
    assert model.aux_head.in_channels == 32
    assert model.aux_strides == [8]


# ---------- 4. in_channels_list 解析校验 ----------


@pytest.mark.unit
@pytest.mark.parametrize(
    "head_name,extra",
    [
        ("fcos_head", {"strides": [2, 4, 8]}),
        ("yolo_head", {"strides": [2, 4, 8]}),
        ("retinanet_head", {"num_anchors": 9}),
    ],
)
def test_non_uniform_in_channels_list_raises(head_name, extra):
    """各层通道不一致：该头逐层共享卷积权重 -> 构建期 ConfigError（不再形状崩溃）。"""
    with pytest.raises(ConfigError) as excinfo:
        HEADS.build(
            {
                "type": head_name,
                "num_classes": 3,
                "in_channels_list": [32, 64, 32],
                **extra,
            }
        )
    assert "通道" in str(excinfo.value)
    assert "提示" in str(excinfo.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    "head_name,extra",
    [
        ("fcos_head", {"strides": [2, 4, 8]}),
        ("yolo_head", {"strides": [2, 4, 8]}),
        ("retinanet_head", {"num_anchors": 9}),
    ],
)
def test_empty_or_conflicting_channels_raise(head_name, extra):
    """空 in_channels_list / 与 in_channels 冲突 -> ConfigError。"""
    with pytest.raises(ConfigError):
        HEADS.build({"type": head_name, "num_classes": 3, "in_channels_list": [], **extra})
    with pytest.raises(ConfigError):
        HEADS.build(
            {
                "type": head_name,
                "num_classes": 3,
                "in_channels": 64,
                "in_channels_list": [32, 32, 32],
                **extra,
            }
        )


# ---------- 5. 官方检测配置构建回归（E2E 门禁的快速子集） ----------


def _official_detection_configs():
    return sorted(
        name
        for name in os.listdir(DETECTION_CONFIGS_ROOT)
        if name.endswith(".yaml") and name != "demo_synthetic.yaml"
    )


@pytest.mark.integration
@pytest.mark.parametrize("filename", _official_detection_configs())
def test_official_detection_config_builds_with_consistent_strides(filename):
    """官方检测配置：可构建；声明 strides 的头必须与特征层数一致（E2E 门禁的快速子代理）。"""
    cfg = Config.from_yaml(os.path.join(DETECTION_CONFIGS_ROOT, filename))
    model = build_model(cfg.model.to_dict())
    head = model.head
    if getattr(type(head), "input_style", "single_scale") == "multi_scale":
        assert head.in_channels_list is not None
    strides = getattr(head, "strides", None)
    if strides is not None:
        assert len(strides) == model.num_feature_levels
    # 前向可跑（不训练，验证形状装配）
    model.eval()
    with torch.no_grad():
        preds = model(torch.randn(1, 3, 64, 64))
    assert isinstance(preds, dict)
