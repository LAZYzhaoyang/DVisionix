# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: YOLOv8 风格解耦检测头（YOLOHead，anchor-free）。
"""YOLOv8 风格解耦检测头（YOLOHead，anchor-free）。"""

from typing import Optional, Sequence

import torch
import torch.nn as nn

from ....errors import ConfigError
from ....registry import HEADS
from ...base import BaseModel, resolve_multi_scale_in_channels


@HEADS.register()
@HEADS.register(name="yolo_head")
class YOLOHead(BaseModel):
    """YOLOv8 风格解耦头：cls 分支 + reg 分支（ltrb 距离，除以 stride 归一化）。

    输入：FPN/PANet 特征列表；输出 dict：
    - cls: 每层 (B, num_classes, H, W)
    - reg: 每层 (B, 4, H, W)  # ltrb / stride

    多尺度装配契约（`DR-MODEL-04`）：类属性 ``input_style="multi_scale"``，装配器注入
    ``in_channels_list``；头内逐层共享卷积权重，要求各层通道一致（由 FPN/PANet 的
    ``out_channels`` 统一）。仍兼容直接构造时传 ``in_channels``（统一通道）。
    """

    input_style = "multi_scale"  # 多尺度输入（装配器注入 in_channels_list）

    def __init__(
        self,
        in_channels: Optional[int] = None,
        num_classes: Optional[int] = None,
        strides: Sequence[int] = (8, 16, 32),
        num_convs: int = 2,
        in_channels_list: Optional[Sequence[int]] = None,
    ):
        super().__init__(task_type="detection")
        in_channels, in_channels_list = resolve_multi_scale_in_channels(
            in_channels, in_channels_list, owner=type(self).__name__
        )
        if num_classes is None:
            raise ConfigError(
                f"{type(self).__name__} 需要 num_classes",
                hint="检测头的 num_classes 通常由 model.num_classes / head.num_classes 注入",
            )
        self.in_channels = in_channels
        self.in_channels_list = in_channels_list
        self.num_classes = num_classes
        self.strides = list(strides)

        def _convs():
            layers = []
            cin = in_channels
            for _ in range(num_convs):
                layers += [
                    nn.Conv2d(cin, in_channels, 3, padding=1),
                    nn.BatchNorm2d(in_channels),
                    nn.SiLU(inplace=True),
                ]
                cin = in_channels
            return nn.Sequential(*layers)

        self.cls_convs = _convs()
        self.reg_convs = _convs()
        self.cls_out = nn.Conv2d(in_channels, num_classes, 1)
        self.reg_out = nn.Conv2d(in_channels, 4, 1)

    def forward(self, feats):
        """YOLOHead 前向：特征列表 -> {cls, reg} 每层预测。"""
        if isinstance(feats, torch.Tensor):
            feats = [feats]
        cls_outs, reg_outs = [], []
        for feat in feats:
            cls_outs.append(self.cls_out(self.cls_convs(feat)))
            reg_outs.append(self.reg_out(self.reg_convs(feat)))
        return {"cls": cls_outs, "reg": reg_outs}


__all__ = ["YOLOHead"]
