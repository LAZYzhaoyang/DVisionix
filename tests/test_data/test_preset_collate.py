# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 公开数据集预设 collate_fn 继承回归测试（BUG-008 / DR-BOX-09）。
"""公开数据集预设 collate_fn 继承回归测试（BUG-008 / DR-BOX-09）。

``BaseDataset.__init__`` 曾无条件执行 ``self.collate_fn = collate_fn``（默认 None），
实例属性遮蔽了子类类级的 ``staticmethod(detection_collate/segmentation_collate)``，
``tools/train.py`` 的 ``getattr(ds, "collate_fn", None)`` 拿到 None → 检测/分割首个
batch 走 PyTorch 默认 collate，遇到变长 boxes / mask 直接崩溃。

本文件锁定：

- 子类未显式传 ``collate_fn`` 时，实例回退到类级 collate（staticmethod 可调用）；
- 显式传入的 ``collate_fn`` 优先级最高；
- 检测/分割预设实例的 ``collate_fn`` 非 None，且 DataLoader 能取到一个 batch；
- 基类/分类任务默认仍为 None（使用 PyTorch 默认 collate）。
"""

import os
import sys

import pytest
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dvisionix.data import BaseDataset, detection_collate, segmentation_collate
from dvisionix.data.presets import CityscapesDataset, CocoDetectionDataset


def _custom_collate(batch):
    """合成一个可辨识的类级 collate，便于断言回退的是类属性。"""
    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "custom": True,
    }


class _StaticCollateDataset(BaseDataset):
    """类级 ``staticmethod`` collate（与检测/分割预设的写法一致）。"""

    collate_fn = staticmethod(_custom_collate)


def _image_samples(count=2):
    return [{"image": torch.randn(3, 8, 8), "label": 0} for _ in range(count)]


# ---------------------------------------------------------------------------
# 类级 collate 继承
# ---------------------------------------------------------------------------


class TestClassLevelCollate:
    def test_subclass_class_level_collate_survives_without_explicit_arg(self):
        ds = _StaticCollateDataset(samples=_image_samples())
        assert ds.collate_fn is not None
        assert callable(ds.collate_fn)
        # staticmethod 描述符必须已被解析为函数本身
        assert ds.collate_fn is _custom_collate

        batch = ds.collate_fn([ds[0], ds[1]])
        assert batch["custom"] is True
        assert batch["image"].shape == (2, 3, 8, 8)

    def test_explicit_collate_has_priority_over_class_attribute(self):
        def sentinel(batch):
            return {"sentinel": True}

        ds = _StaticCollateDataset(samples=_image_samples(), collate_fn=sentinel)
        assert ds.collate_fn is sentinel
        assert ds.collate_fn([ds[0]]) == {"sentinel": True}

    def test_base_dataset_without_collate_stays_none(self):
        ds = BaseDataset(samples=_image_samples())
        assert ds.collate_fn is None

    def test_base_dataset_explicit_collate_callable(self):
        ds = BaseDataset(samples=_image_samples(), collate_fn=_custom_collate)
        assert ds.collate_fn is _custom_collate


# ---------------------------------------------------------------------------
# 检测/分割预设：类级 collate 生效且能真正 collate 一个 batch
# ---------------------------------------------------------------------------


class TestDetectionPresetCollate:
    @pytest.fixture()
    def coco_dataset(self, tmp_path, monkeypatch):
        """绕过 pycocotools/标注文件，直接给样本；boxes 变长以暴露默认 collate。"""

        def _fake_build_samples(self, annotation_file):
            boxes = [
                torch.tensor([[0.0, 0.0, 4.0, 4.0]]),
                torch.tensor([[0.0, 0.0, 8.0, 8.0], [1.0, 1.0, 2.0, 2.0]]),
            ]
            labels = [torch.tensor([0]), torch.tensor([0, 1])]
            return [
                {"image": torch.randn(3, 8, 8), "boxes": box, "labels": label}
                for box, label in zip(boxes, labels)
            ]

        monkeypatch.setattr(CocoDetectionDataset, "_build_samples", _fake_build_samples)
        return CocoDetectionDataset(str(tmp_path), train=True)

    def test_detection_preset_exposes_collate(self, coco_dataset):
        ds = coco_dataset
        assert ds.collate_fn is not None
        assert callable(ds.collate_fn)
        assert ds.collate_fn is detection_collate

        batch = ds.collate_fn([ds[0], ds[1]])
        assert batch["image"].shape == (2, 3, 8, 8)
        assert isinstance(batch["boxes"], list) and len(batch["boxes"]) == 2
        assert isinstance(batch["labels"], list) and len(batch["labels"]) == 2

    def test_detection_preset_dataloader_yields_batch(self, coco_dataset):
        loader = DataLoader(
            coco_dataset, batch_size=2, shuffle=False, collate_fn=coco_dataset.collate_fn
        )
        batch = next(iter(loader))
        assert batch["image"].shape == (2, 3, 8, 8)
        assert len(batch["boxes"]) == 2
        # 变长 boxes 必须保持 list，不能被默认 collate 堆成张量
        assert not isinstance(batch["boxes"], torch.Tensor)


class TestSegmentationPresetCollate:
    @pytest.fixture()
    def cityscapes_dataset(self, tmp_path, monkeypatch):
        def _fake_build_samples(self, root, split):
            return [
                {"image": torch.randn(3, 8, 8), "mask": torch.zeros(8, 8, dtype=torch.long)},
                {"image": torch.randn(3, 8, 8), "mask": torch.ones(8, 8, dtype=torch.long)},
            ]

        monkeypatch.setattr(CityscapesDataset, "_build_samples", _fake_build_samples)
        return CityscapesDataset(str(tmp_path), train=True)

    def test_segmentation_preset_exposes_collate(self, cityscapes_dataset):
        ds = cityscapes_dataset
        assert ds.collate_fn is not None
        assert callable(ds.collate_fn)
        assert ds.collate_fn is segmentation_collate

    def test_segmentation_preset_dataloader_yields_mask(self, cityscapes_dataset):
        loader = DataLoader(
            cityscapes_dataset,
            batch_size=2,
            shuffle=False,
            collate_fn=cityscapes_dataset.collate_fn,
        )
        batch = next(iter(loader))
        assert batch["image"].shape == (2, 3, 8, 8)
        assert batch["mask"].shape == (2, 8, 8)
        assert batch["mask"].dtype == torch.long
