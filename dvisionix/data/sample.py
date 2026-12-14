# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 数据样本（Sample）契约。
"""数据样本（Sample）契约。

整个 data 模块对样本字段名/类型/约定做了统一定义，所有 dataset / transform / collate
都遵循此契约，避免历史中 ``boxes`` vs ``bboxes``、``label`` vs ``labels`` 之类的混乱。

约定：
- ``image``：必填。numpy uint8 (H, W, C) BGR 或 RGB（详见 ImageMode），或文件路径 str，
  或已加载的 torch.Tensor (C, H, W)。
- ``label``：分类任务标签，int。
- ``boxes``：检测任务边界框，numpy float32 (N, 4) [x1, y1, x2, y2]（xyxy 绝对坐标）。
- ``labels``：检测任务类别，numpy int64 (N,)。
- ``mask``：分割任务掩码，numpy int64 (H, W)。
- ``meta``：可选 dict，存原始路径/尺寸/缩放比等元信息（dataset 内部透传，训练循环不消费）。
- 其余字段（如 ``keypoints``）可由自定义任务自由扩展，transform 应当按字段缺失则不处理。
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, List

#: ImageNet 归一化均值（RGB 顺序）；训练 / 导出 / 推理默认归一化参数的唯一来源
IMAGENET_MEAN = (0.485, 0.456, 0.406)
#: ImageNet 归一化标准差（RGB 顺序）
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageMode(str, Enum):
    """图像色彩约定，dataset 输出与 transform 默认按此约定工作。"""

    RGB = "rgb"
    BGR = "bgr"


class Sample(dict):
    """样本字典——基于 ``dict`` 的轻量包装，便于 IDE 提示与字段校验。

    支持以 ``sample.image`` 或 ``sample["image"]`` 两种方式访问。

    字段名拼写检查：``unknown_keys()`` 返回不在契约内的字段名。
    ``BaseDataset`` 会为每个未知字段名**只告警一次**，用于捕捉
    ``bboxes`` / ``label`` vs ``labels`` 这类拼写错误。
    自定义字段请加进 ``EXTENDED_KEYS``，或忽略该告警。
    """

    #: 契约字段（见模块 docstring）
    KNOWN_KEYS: List[str] = ["image", "label", "boxes", "labels", "mask", "meta"]
    #: 内置任务 / 评估流程会消费的扩展字段，不触发告警
    EXTENDED_KEYS: List[str] = [
        "image1",
        "image2",
        "panoptic",
        "instance_masks",
        "instance_labels",
        "depth",
        "keypoints",
        "task",
    ]
    #: 兼容 v1.0.0 的私有命名
    _KNOWN_KEYS: List[str] = KNOWN_KEYS

    def __getattr__(self, key: str) -> Any:
        if key.startswith("_") or key not in self:
            raise AttributeError(key)
        return self[key]

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def unknown_keys(self) -> List[str]:
        """返回不在契约内的字段名（忽略以下划线开头的内部字段）。"""
        known = set(self.KNOWN_KEYS) | set(self.EXTENDED_KEYS)
        return [str(k) for k in self if not str(k).startswith("_") and k not in known]


@dataclass
class ImageInfo:
    """图像相关元信息。"""

    height: int
    width: int
    channels: int = 3
    mode: ImageMode = ImageMode.RGB


@dataclass
class NormalizationSpec:
    """图像归一化参数（ImageNet 默认值）。"""

    mean: tuple = IMAGENET_MEAN
    std: tuple = IMAGENET_STD
    scale: float = 1.0 / 255.0  # 像素除以此值（默认 1/255 把 uint8 -> [0,1]）
