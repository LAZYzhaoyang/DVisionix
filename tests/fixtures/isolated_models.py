# -*- coding: utf-8 -*-
# 用途: 测试专用模型/头夹具（隔离注册，不随包发布）。
"""测试专用的隔离模型/头夹具（AC-08 / ADR-0016）。

这些类只服务测试：与 ``dvisionix.models.toy`` 注册名相互独立，注册键以
``isolated_`` 前缀命名，由 ``tests/conftest.py`` 的 autouse fixture 在每个用例
内临时注册并在用例结束（含失败）时移除。

约束：

- 不导入 ``dvisionix.models.toy``；实现复制自测试所需的模型结构，测试因此不再
  依赖正式库里的 toy 注册；
- 只在测试进程内注册，不修改正式注册表里的既有键，不进入打包产物（位于 ``tests/``）；
- 子进程 / DDP worker 需要显式调用 :func:`isolated_model_registry`；
- 清理只移除本模块自己注册的对象，避免误删同名正式注册。
"""

from contextlib import contextmanager
from typing import Iterator, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dvisionix.errors import RegistryError
from dvisionix.models.base import BaseModel
from dvisionix.models.postprocess import batched_nms
from dvisionix.registry import HEADS, MODELS, Registry

#: 测试夹具注册的模型键（不与正式注册名共用）。
ISOLATED_MODEL_KEYS: Tuple[str, ...] = (
    "isolated_simple_cnn",
    "isolated_simple_segmentation",
    "isolated_grid_detection",
)

#: 测试夹具注册的头键。
ISOLATED_HEAD_KEYS: Tuple[str, ...] = ("isolated_det_head",)

__all__ = [
    "IsolatedSimpleCNN",
    "IsolatedSimpleSegmentationModel",
    "IsolatedGridDetectionModel",
    "IsolatedDetHead",
    "ISOLATED_MODEL_KEYS",
    "ISOLATED_HEAD_KEYS",
    "register_isolated_models",
    "unregister_isolated_models",
    "isolated_model_registry",
]


class IsolatedSimpleCNN(BaseModel):
    """测试专用分类 CNN（结构与数量级对齐常见 32x32 小图用例）。"""

    def __init__(self, num_classes: int = 10, in_channels: int = 3, **kwargs):
        super().__init__()
        self.task_type = "classification"
        self.num_classes = num_classes

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """前向：x -> logits (B, num_classes)。"""
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)


class IsolatedSimpleSegmentationModel(BaseModel):
    """测试专用全卷积分割模型（输出与输入同尺寸）。"""

    def __init__(self, num_classes: int = 21, in_channels: int = 3, **kwargs):
        super().__init__()
        self.task_type = "segmentation"
        self.num_classes = num_classes

        self.encoder1 = self._make_block(in_channels, 64)
        self.encoder2 = self._make_block(64, 128)
        self.encoder3 = self._make_block(128, 256)

        self.decoder3 = self._make_block(256, 128)
        self.decoder2 = self._make_block(128, 64)
        self.decoder1 = self._make_block(64, 32)

        self.final_conv = nn.Conv2d(32, num_classes, kernel_size=1)

    def _make_block(self, in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """前向：x -> logits (B, num_classes, H, W)。"""
        input_size = x.shape[2:]

        x1 = F.max_pool2d(self.encoder1(x), 2)
        x2 = F.max_pool2d(self.encoder2(x1), 2)
        x3 = F.max_pool2d(self.encoder3(x2), 2)

        x = F.interpolate(self.decoder3(x3), scale_factor=2, mode="bilinear", align_corners=True)
        x = F.interpolate(self.decoder2(x), scale_factor=2, mode="bilinear", align_corners=True)
        x = F.interpolate(self.decoder1(x), scale_factor=2, mode="bilinear", align_corners=True)

        if x.shape[2:] != input_size:
            x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=True)
        return self.final_conv(x)


class IsolatedGridDetectionModel(BaseModel):
    """测试专用单阶段网格检测器（骨干 stride 8，中心点分配）。"""

    def __init__(self, num_classes: int = 3, in_channels: int = 3, width: int = 64, **kwargs):
        super().__init__()
        self.task_type = "detection"
        self.num_classes = num_classes
        self.out_channels = 5 + num_classes

        def block(cin, cout):
            """卷积块：Conv2d + BN + ReLU + MaxPool2d。"""
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.backbone = nn.Sequential(
            block(in_channels, width),
            block(width, width * 2),
            block(width * 2, width * 4),
        )
        self.head = nn.Conv2d(width * 4, self.out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """前向：x -> 网格预测 (B, 5+num_classes, H, W)。"""
        return self.head(self.backbone(x))

    @torch.no_grad()
    def decode(
        self,
        preds: torch.Tensor,
        image_hw,
        score_threshold: float = 0.3,
        iou_threshold: float = 0.5,
        max_detections: int = 100,
    ):
        """网格输出 -> (boxes_list, scores_list, labels_list)（含 NMS）。"""
        B, C, GH, GW = preds.shape
        img_h, img_w = image_hw

        obj = torch.sigmoid(preds[:, 0, :, :])
        box = torch.sigmoid(preds[:, 1:5, :, :])
        cls_prob = torch.softmax(preds[:, 5:, :, :], dim=1)

        boxes_list, scores_list, labels_list = [], [], []
        for b in range(B):
            cx = box[b, 0] * img_w
            cy = box[b, 1] * img_h
            bw = box[b, 2] * img_w
            bh = box[b, 3] * img_h
            x1 = (cx - bw / 2).flatten()
            y1 = (cy - bh / 2).flatten()
            x2 = (cx + bw / 2).flatten()
            y2 = (cy + bh / 2).flatten()
            boxes = torch.stack([x1, y1, x2, y2], dim=1)

            cls_conf, cls_idx = cls_prob[b].max(dim=0)
            scores = (obj[b] * cls_conf).flatten()
            labels = cls_idx.flatten()

            keep_mask = scores >= score_threshold
            boxes, scores, labels = boxes[keep_mask], scores[keep_mask], labels[keep_mask]

            if boxes.numel() > 0:
                boxes[:, 0::2] = boxes[:, 0::2].clamp(0, img_w)
                boxes[:, 1::2] = boxes[:, 1::2].clamp(0, img_h)
                keep = batched_nms(boxes, scores, labels, iou_threshold)
                keep = keep[:max_detections]
                boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

            boxes_list.append(boxes)
            scores_list.append(scores)
            labels_list.append(labels)

        return boxes_list, scores_list, labels_list


class IsolatedDetHead(BaseModel):
    """测试专用网格检测头：每像素输出 objectness(1) + box(4) + 类别(num_classes)。"""

    def __init__(self, in_channels, num_classes):
        super().__init__(task_type="detection")
        self.num_classes = num_classes
        self.out_channels = 5 + num_classes
        self.conv = nn.Conv2d(in_channels, self.out_channels, kernel_size=1)

    def forward(self, x):
        """前向：x -> 网格预测 (B, 5+num_classes, H, W)。"""
        if isinstance(x, (list, tuple)):
            x = x[-1]
        return self.conv(x)


_MODEL_SPECS = (
    ("isolated_simple_cnn", IsolatedSimpleCNN),
    ("isolated_simple_segmentation", IsolatedSimpleSegmentationModel),
    ("isolated_grid_detection", IsolatedGridDetectionModel),
)
_HEAD_SPECS = (("isolated_det_head", IsolatedDetHead),)

_REGISTRATION_SPECS = ((MODELS, _MODEL_SPECS), (HEADS, _HEAD_SPECS))


def _remove(entries) -> None:
    """移除给定注册条目；只删当前仍指向夹具对象的键。"""
    for registry, name, cls in entries:
        if registry._registry.get(name) is cls:  # noqa: SLF001 - Registry 无公开注销 API
            registry._registry.pop(name, None)  # noqa: SLF001


def register_isolated_models() -> Tuple[Tuple[Registry, str, type], ...]:
    """临时注册测试夹具；任一注册失败时回滚已添加的条目。

    Returns:
        本次调用实际新增的 ``(registry, key, cls)`` 列表。已存在同一夹具对象时
        视为幂等（便于嵌套使用），不重复登记，也不在退出时移除。
    """
    added = []
    try:
        for registry, specs in _REGISTRATION_SPECS:
            for name, cls in specs:
                existing = registry._registry.get(name)  # noqa: SLF001
                if existing is cls:
                    continue
                if existing is not None:
                    raise RegistryError(
                        f'"{name}" is already registered in registry "{registry.name}".',
                        hint="测试夹具名与现有注册冲突，请更换独立的夹具注册名",
                    )
                registry.register(cls, name=name)
                added.append((registry, name, cls))
    except BaseException:
        _remove(added)
        raise
    return tuple(added)


def unregister_isolated_models(entries=None) -> None:
    """移除夹具注册；传入 ``entries`` 时只处理该次 ``register`` 返回的条目。

    只清理仍指向夹具对象的键。无参数时清理全部夹具键（兼容既有调用）；
    conftest 传入 ownership token，避免误删外部预注册的同对象夹具键。
    """
    if entries is None:
        entries = [
            (registry, name, cls) for registry, specs in _REGISTRATION_SPECS for name, cls in specs
        ]
    _remove(entries)


@contextmanager
def isolated_model_registry() -> Iterator[None]:
    """在作用域内注册夹具，退出时（含异常）只移除本作用域新增的条目。"""
    added = register_isolated_models()
    try:
        yield
    finally:
        unregister_isolated_models(added)
