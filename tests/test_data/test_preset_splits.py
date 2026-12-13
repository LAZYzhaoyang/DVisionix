# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 公开数据集预设 train/split 语义回归测试（BUG-007 / DR-DATA-10）。
"""公开数据集预设 train/split 语义回归测试（BUG-007 / DR-DATA-10）。

公开数据集预设此前忽略 ``train`` 参数：``build_data`` 给 train/val 各构造一份，
但两次都落到同一个 split（通常是 train）→ 验证集含训练样本（数据泄漏）。

本文件锁定统一语义：

- 显式 ``split``（或 VOC 的 ``image_set``）优先；
- 否则由 ``train`` 推导：``True -> train``、``False -> val``；
- 两者缺省时按 ``train``（保持旧行为）；
- ``tools/train.py::build_data`` 对预设传 ``train=True/False``，**禁止**再传
  ``data.split`` / ``data.image_set``（否则自动推导失效 → 直接报 ConfigError）；
- 扁平 ImageFolder（无 split 子目录）只允许训练侧使用，验证侧必须报错而不是同源。
"""

import os
import sys
import types

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dvisionix.config import Config
from dvisionix.data.presets import (
    ADE20KDataset,
    CityscapesDataset,
    CocoDetectionDataset,
    ImageFolderDataset,
    VOCDetectionDataset,
    VOCSegmentationDataset,
)
from dvisionix.errors import ConfigError
from dvisionix.training import build_task

IMAGE_SIZE = 32


def _write_img(path: str, size=(IMAGE_SIZE, IMAGE_SIZE)) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
    cv2.imwrite(path, img)
    return path


def _write_dummy(path: str) -> str:
    """AD... 预设构造期只列目录/判断文件存在，不需要真实图片内容。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(b"\x89PNG\r\n")
    return path


def _make_imagefolder_root(root: str, train_count: int = 2, val_count: int = 1) -> None:
    for index in range(train_count):
        _write_img(os.path.join(root, "train", "classA", f"train_{index}.png"))
    for index in range(val_count):
        _write_img(os.path.join(root, "val", "classA", f"val_{index}.png"))


# ---------------------------------------------------------------------------
# ImageFolder：真正按 train/split 取不同目录
# ---------------------------------------------------------------------------


class TestImageFolderSplit:
    def test_train_false_uses_val_directory(self, tmp_path):
        root = str(tmp_path)
        _make_imagefolder_root(root, train_count=2, val_count=1)

        train_ds = ImageFolderDataset(root, train=True)
        val_ds = ImageFolderDataset(root, train=False)

        assert len(train_ds) == 2
        assert len(val_ds) == 1
        train_images = {sample["image"] for sample in train_ds.samples}
        val_images = {sample["image"] for sample in val_ds.samples}
        assert train_images.isdisjoint(val_images)
        assert all(os.sep + "train" + os.sep in path for path in train_images)
        assert all(os.sep + "val" + os.sep in path for path in val_images)
        assert train_ds.split == "train" and val_ds.split == "val"

    def test_explicit_split_has_priority_over_train(self, tmp_path):
        root = str(tmp_path)
        _make_imagefolder_root(root, train_count=2, val_count=1)

        # train=False 但显式 split="train"：显式参数优先
        ds = ImageFolderDataset(root, train=False, split="train")
        assert ds.split == "train"
        assert len(ds) == 2

    def test_registry_construction_forwards_train(self, tmp_path):
        from dvisionix.data import build_dataset

        root = str(tmp_path)
        _make_imagefolder_root(root, train_count=3, val_count=1)
        train_ds = build_dataset({"type": "imagefolder", "root": root, "train": True})
        val_ds = build_dataset({"type": "imagefolder", "root": root, "train": False})
        assert len(train_ds) == 3
        assert len(val_ds) == 1

    def test_missing_val_split_raises_instead_of_falling_back(self, tmp_path):
        root = str(tmp_path)
        # 只有 train 切片目录：val 侧绝不能静默回退到 root（否则同源泄漏）
        _write_img(os.path.join(root, "train", "classA", "a.png"))

        with pytest.raises(FileNotFoundError, match="val"):
            ImageFolderDataset(root, train=False)

    def test_flat_layout_train_only_backward_compatible(self, tmp_path):
        root = str(tmp_path)
        _write_img(os.path.join(root, "classA", "a.png"))

        ds = ImageFolderDataset(root)  # 旧用法：扁平 root/class/img
        assert len(ds) == 1
        assert ds.split == "train"

        with pytest.raises(FileNotFoundError, match="val"):
            ImageFolderDataset(root, train=False)


# ---------------------------------------------------------------------------
# COCO：train=False -> instances_val{year}.json
# ---------------------------------------------------------------------------


class TestCocoSplit:
    @pytest.fixture()
    def recorded(self, monkeypatch):
        seen = []

        def _fake_build_samples(self, annotation_file):
            seen.append(annotation_file)
            return [
                {
                    "image": "x.jpg",
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "labels": np.zeros((0,), dtype=np.int64),
                }
            ]

        monkeypatch.setattr(CocoDetectionDataset, "_build_samples", _fake_build_samples)
        return seen

    def test_train_false_reads_val_annotations(self, tmp_path, recorded):
        root = str(tmp_path)
        CocoDetectionDataset(root, train=True)
        CocoDetectionDataset(root, train=False)

        assert recorded[0].endswith("instances_train2017.json")
        assert recorded[1].endswith("instances_val2017.json")
        assert recorded[0] != recorded[1]

    def test_explicit_split_wins(self, tmp_path, recorded):
        root = str(tmp_path)
        ds = CocoDetectionDataset(root, train=True, split="val")
        assert ds.split == "val"
        assert recorded[0].endswith("instances_val2017.json")

    def test_default_is_train_for_backward_compatibility(self, tmp_path, recorded):
        CocoDetectionDataset(str(tmp_path))
        assert recorded[0].endswith("instances_train2017.json")


# ---------------------------------------------------------------------------
# VOC 检测：train=False -> image_set="val"
# ---------------------------------------------------------------------------


class TestVOCDetectionSplit:
    @pytest.fixture()
    def recorded(self, monkeypatch):
        seen = []

        class _FakeVOCDetection:
            def __init__(self, root, year, image_set, download=False):
                seen.append(image_set)

            def __iter__(self):
                return iter([])

            def __len__(self):
                return 0

        monkeypatch.setattr("torchvision.datasets.VOCDetection", _FakeVOCDetection)
        return seen

    def test_train_false_uses_val_image_set(self, tmp_path, recorded):
        VOCDetectionDataset(str(tmp_path), train=True)
        VOCDetectionDataset(str(tmp_path), train=False)

        assert recorded == ["train", "val"]
        assert recorded[0] != recorded[1]

    def test_explicit_image_set_wins(self, tmp_path, recorded):
        ds = VOCDetectionDataset(str(tmp_path), train=False, image_set="train")
        assert ds.split == "train"
        assert recorded == ["train"]


# ---------------------------------------------------------------------------
# VOC 分割：train=False -> image_set="val"
# ---------------------------------------------------------------------------


class TestVOCSegmentationSplit:
    @pytest.fixture()
    def recorded(self, monkeypatch):
        seen = []
        image = types.SimpleNamespace(filename="a.jpg")
        mask = types.SimpleNamespace(filename="a.png")

        class _FakeVOCSegmentation:
            def __init__(self, root, year, image_set, download=False):
                seen.append(image_set)

            def __iter__(self):
                return iter([(image, mask)])

            def __len__(self):
                return 1

        monkeypatch.setattr("torchvision.datasets.VOCSegmentation", _FakeVOCSegmentation)
        return seen

    def test_train_false_uses_val_image_set(self, tmp_path, recorded):
        VOCSegmentationDataset(str(tmp_path), train=True)
        VOCSegmentationDataset(str(tmp_path), train=False)
        assert recorded == ["train", "val"]


# ---------------------------------------------------------------------------
# Cityscapes / ADE20K：split 目录真正不同
# ---------------------------------------------------------------------------


class TestCityscapesSplit:
    @pytest.fixture()
    def recorded(self, monkeypatch):
        seen = []

        def _fake_build_samples(self, root, split):
            seen.append(split)
            return [{"image": "x.png", "mask": "y.png"}]

        monkeypatch.setattr(CityscapesDataset, "_build_samples", _fake_build_samples)
        return seen

    def test_train_false_uses_val_split(self, tmp_path, recorded):
        train_ds = CityscapesDataset(str(tmp_path), train=True)
        val_ds = CityscapesDataset(str(tmp_path), train=False)

        assert recorded == ["train", "val"]
        assert train_ds.split != val_ds.split

    def test_explicit_split_wins(self, tmp_path, recorded):
        ds = CityscapesDataset(str(tmp_path), train=False, split="test")
        assert ds.split == "test"
        assert recorded == ["test"]


class TestADE20KSplit:
    def test_train_and_val_read_different_directories(self, tmp_path):
        root = str(tmp_path)
        for index in range(2):
            _write_dummy(os.path.join(root, "images", "train", f"ADE_train_{index}.jpg"))
            _write_dummy(os.path.join(root, "annotations", "train", f"ADE_train_{index}.png"))
        _write_dummy(os.path.join(root, "images", "val", "ADE_val_000.jpg"))
        _write_dummy(os.path.join(root, "annotations", "val", "ADE_val_000.png"))

        train_ds = ADE20KDataset(root, train=True)
        val_ds = ADE20KDataset(root, train=False)

        assert len(train_ds) == 2
        assert len(val_ds) == 1
        train_images = {sample["image"] for sample in train_ds.samples}
        val_images = {sample["image"] for sample in val_ds.samples}
        assert train_images.isdisjoint(val_images)
        assert train_ds.split == "train" and val_ds.split == "val"


# ---------------------------------------------------------------------------
# build_data：train/val 必须真正不同源；显式 data.split 直接报错
# ---------------------------------------------------------------------------


class TestBuildDataPresetSplits:
    @staticmethod
    def _make_cfg(tmp_path, **data_overrides):
        from dvisionix.data.presets import ImageFolderDataset as _ImageFolder  # noqa: F401

        data = {"dataset": "imagefolder", "root": str(tmp_path), "image_size": IMAGE_SIZE}
        data.update(data_overrides)
        return Config(
            {
                "task_type": "classification",
                "model": {"num_classes": 1},
                "data": data,
                "training": {"num_epochs": 1, "batch_size": 1, "num_workers": 0},
            }
        )

    def test_train_val_loaders_use_disjoint_samples(self, tmp_path):
        from tools import train as train_tool

        _make_imagefolder_root(str(tmp_path), train_count=3, val_count=1)
        cfg = self._make_cfg(tmp_path)
        task = build_task({"type": "ClassificationTask", "num_classes": 1})

        train_loader, val_loader = train_tool.build_data(cfg, task)

        assert len(train_loader.dataset) == 3
        assert len(val_loader.dataset) == 1
        train_images = {sample["image"] for sample in train_loader.dataset.samples}
        val_images = {sample["image"] for sample in val_loader.dataset.samples}
        assert train_images.isdisjoint(val_images)

        # 端到端 DataLoader：分类默认 collate 能取到一个 batch
        train_batch = next(iter(train_loader))
        val_batch = next(iter(val_loader))
        assert train_batch["image"].shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
        assert val_batch["image"].shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)

    @pytest.mark.parametrize("key", ["split", "image_set"])
    def test_explicit_split_in_data_config_raises(self, tmp_path, key):
        from tools import train as train_tool

        _make_imagefolder_root(str(tmp_path), train_count=1, val_count=1)
        cfg = self._make_cfg(tmp_path, **{key: "train"})
        task = build_task({"type": "ClassificationTask", "num_classes": 1})

        with pytest.raises(ConfigError, match=key):
            train_tool.build_data(cfg, task)
