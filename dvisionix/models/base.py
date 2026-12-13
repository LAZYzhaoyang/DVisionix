# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 模型基类与任务类型契约。
"""模型基类与任务类型契约。

教学模型（SimpleCNN / SimpleSegmentationModel / GridDetectionModel）已迁移到
``dvisionix.models.toy``，本文件只保留 ``BaseModel`` 契约与组件装配共享工具
（如多尺度头 ``in_channels_list`` 解析，`DR-MODEL-04`）。
"""

from typing import ClassVar, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..errors import ConfigError

# 合法任务类型集合，用于校验 BaseModel.task_type
TASK_TYPES = {"classification", "detection", "segmentation"}


class BaseModel(nn.Module):
    """所有模型的基类。

    契约:
        - ``forward`` 只返回 **原始预测**（logits / raw 张量 / dict），不包含 NMS / decode
          等后处理；后处理统一放在 ``dvisionix.models.postprocess`` 或独立解码器中。
        - ``task_type`` 应取 ``TASK_TYPES`` 之一。
        - ``supported_tasks`` 可声明模型支持的任务能力集合（P2-1）；默认空元组表示
          "未显式声明，由 ``task_type`` 推导"。
        - 可选实现 ``init_weights`` 做权重初始化，``from_config`` 支持配置化构建。

    提供 freeze/unfreeze、参数统计、设备查询等通用能力。
    """

    #: 模型支持的任务能力集合（如 ``("classification",)``）。
    #: 默认空元组表示"由 ``task_type`` 推导"；多任务模型可显式声明多个能力。
    supported_tasks: ClassVar[tuple[str, ...]] = ()

    #: 模型任务类型；子类可直接声明为类属性（如 ``task_type = "detection"``），
    #: 也可在构造时通过 ``super().__init__(task_type=...)`` 传入。
    task_type: Optional[str] = None

    def __init__(self, task_type: Optional[str] = None):
        super().__init__()
        if task_type is not None:
            if task_type not in TASK_TYPES:
                raise ValueError(
                    f"Invalid task_type {task_type!r}, expected one of {sorted(TASK_TYPES)}"
                )
            self.task_type = task_type
        # 未显式传参时**不写实例属性**：否则 None 会覆盖子类的类属性声明，
        # 使 model_task_types() 读不到能力（自定义模型常用 "task_type = ..." 写法）。

    def forward(self, x, **kwargs):
        """前向传播，子类必须实现，只返回原始预测。"""
        raise NotImplementedError

    def init_weights(self):
        """权重初始化钩子，子类可覆盖。默认不做额外处理。"""
        return None

    @classmethod
    def from_config(cls, cfg):
        """从配置字典构建模型。子类可覆盖以定制构建逻辑。"""
        return cls(**dict(cfg))

    def count_parameters(self) -> int:
        """统计可训练参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze(self) -> None:
        """冻结所有参数"""
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze(self) -> None:
        """解冻所有参数"""
        for param in self.parameters():
            param.requires_grad = True

    def get_device(self) -> torch.device:
        """获取模型所在的设备。

        无参数模型（例如只由 buffer 或纯函数构成的模型）不会让 ``next(...)`` 抛
        ``StopIteration``：先看参数、再看 buffer，都没有则返回 CPU。
        """
        for param in self.parameters():
            return param.device
        for buffer in self.buffers():
            return buffer.device
        return torch.device("cpu")


def model_task_types(model: nn.Module) -> tuple[str, ...]:
    """返回模型声明的任务能力。

    取值优先级（契约 P2-1）：

    1. ``model.supported_tasks``（实例或类属性）非空 → 直接使用；
    2. 实例/类的 ``task_type`` 非空 → 包装成单元素元组；
    3. 两者都没有 → 空元组 ``()``。

    空能力表示"模型没有声明任何完整任务能力"（例如 ``FeatureBackboneBase`` 这类
    非任务模型），由调用方（``training.contract``）决定如何报错。

    Args:
        model: 待查询的模型（``nn.Module`` 即可，不要求继承 ``BaseModel``）。

    Returns:
        模型声明的任务能力元组；未声明时为空元组。
    """
    supported = getattr(model, "supported_tasks", ())
    if isinstance(supported, str):
        # 容错：误写成字符串时按单个能力处理，避免 tuple("classification") 拆成字符
        supported = (supported,)
    if supported:
        return tuple(str(item) for item in supported)

    task_type = getattr(model, "task_type", None)
    if task_type:
        return (str(task_type),)
    return ()


def resolve_multi_scale_in_channels(
    in_channels: Optional[int],
    in_channels_list: Optional[Sequence[int]],
    *,
    owner: str,
) -> Tuple[int, Optional[List[int]]]:
    """解析多尺度头的输入通道声明（`DR-MODEL-04` 装配契约）。

    装配器对声明 ``input_style="multi_scale"`` 的头注入 ``in_channels_list``
    （每层通道），本函数把它折叠成该头内部共享卷积使用的统一通道数；同时兼容
    历史/单测里直接构造头时传入的 ``in_channels``（统一通道）。

    Args:
        in_channels: 兼容旧构造方式的统一通道数；与 ``in_channels_list`` 不能冲突。
        in_channels_list: 装配器注入的逐层通道列表。
        owner: 报错时使用的组件名（如 ``FCOSHead``）。

    Returns:
        ``(统一通道数, 逐层通道列表或 None)``；走兼容 ``in_channels`` 时列表为 ``None``。

    Raises:
        ConfigError: 两者都缺失、列表为空、列表非等宽、或两者取值冲突。
    """
    if in_channels_list is not None:
        channels = [int(c) for c in in_channels_list]
        if not channels:
            raise ConfigError(
                f"{owner}: in_channels_list 不能为空",
                hint="多尺度头需要每一层特征通道；请检查 backbone.out_indices / "
                "neck.num_outs 与装配器注入的 in_channels_list",
            )
        if in_channels is not None and any(int(in_channels) != c for c in channels):
            raise ConfigError(
                f"{owner}: in_channels={int(in_channels)} 与 in_channels_list={channels} 冲突",
                hint="多尺度头由装配器自动注入 in_channels_list，不要再显式配置 "
                "in_channels；单测直接构造时可只传 in_channels",
            )
        unique = sorted(set(channels))
        if len(unique) > 1:
            raise ConfigError(
                f"{owner}: 各层输入通道不一致 {channels}，该头逐层共享卷积权重，无法直接消费",
                hint="请使用 FPN/PANet 并把 out_channels 设为 int 统一各层通道"
                "（DR-MODEL-04 / DR-MODEL-06），或改用逐层 1x1 投影的检测头",
            )
        return channels[0], channels
    if in_channels is None:
        raise ConfigError(
            f"{owner}: 需要 in_channels 或 in_channels_list",
            hint="多尺度头由装配器注入 in_channels_list；直接构造时传统一 in_channels",
        )
    return int(in_channels), None


__all__ = [
    "BaseModel",
    "TASK_TYPES",
    "model_task_types",
    "resolve_multi_scale_in_channels",
]
