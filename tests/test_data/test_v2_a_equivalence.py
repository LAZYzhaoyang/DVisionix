# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-D v2 公开视图四类真实装配（分类/检测/语义分割/多任务）。
"""Public v2 DVXDataset four-class assembly tests (post single switch).

The pre-switch v1↔v2 comparison is preserved as out-of-repository baseline
evidence; after the single v2 switch these tests exercise the **public shared
library** directly (``load_spec``/``DVXDataset`` + Task transforms +
DataLoader/collate) with deterministic tmp_path fixtures.
"""

from __future__ import annotations

import json
import random

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from dvisionix.data import DVXDataset, load_spec
from dvisionix.training import (
    ClassificationTask,
    DetectionTask,
    MultiTaskClassificationTask,
    SegmentationTask,
)

pytestmark = pytest.mark.unit

IMAGE_SIZE = 8


def _write_image(path, size=(16, 12), color=(10, 20, 30)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def _write_yaml(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _write_labelme(path, shapes, *, width=16, height=12):
    path.with_suffix(".json").write_text(
        json.dumps(
            {"imageWidth": width, "imageHeight": height, "shapes": shapes},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _rect(label, x1, y1, x2, y2):
    return {"label": label, "shape_type": "rectangle", "points": [[x1, y1], [x2, y2]]}


def _poly(label, points):
    return {"label": label, "shape_type": "polygon", "points": points}


def _classification_spec(tmp_path):
    root = tmp_path / "data"
    for class_index, class_name in enumerate(("cat", "dog")):
        for index in range(4):
            _write_image(
                root / class_name / f"{class_name}_{index}.jpg",
                color=(class_index * 80 + index, 20, 30),
            )
    return _write_yaml(
        tmp_path / "v2.yaml",
        {
            "version": 2,
            "name": "cls",
            "root": "data",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "classes": ["cat", "dog"],
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.5, "val": 0.5},
                "seed": 42,
            },
        },
    )


def _detection_spec(tmp_path):
    root = tmp_path / "data"
    rows = {
        "A": [_rect("cat", 1, 1, 10, 8), _rect("dog", 3, 2, 7, 9)],
        "B": [_rect("dog", 2, 2, 9, 7)],
        "C": [],
        "D": [_rect("cat", 1, 2, 8, 9)],
        "E": [_rect("cat", 2, 1, 9, 9), _rect("cat", 4, 4, 6, 6)],
        "F": [],
    }
    for index, (name, shapes) in enumerate(rows.items()):
        path = root / f"{name}.jpg"
        _write_image(path, color=(index * 30, 20, 30))
        _write_labelme(path, shapes)
    return _write_yaml(
        tmp_path / "v2.yaml",
        {
            "version": 2,
            "name": "det",
            "root": "data",
            "source": {
                "format": "labelme",
                "layout": "labelme",
                "labelme": {"shape_types": ["rectangle"]},
            },
            "media": {"type": "image"},
            "semantics": {"annotations": ["box"]},
            "classes": ["cat", "dog"],
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.67, "val": 0.33},
                "seed": 42,
                "stratify": "none",
            },
        },
    )


def _segmentation_spec(tmp_path):
    root = tmp_path / "data"
    base = [[1, 1], [10, 1], [10, 8], [1, 8]]
    other = [[5, 3], [12, 3], [12, 10], [5, 10]]
    void = [[6, 4], [8, 4], [8, 6], [6, 6]]
    fixtures = {
        "s1": [_poly("cat", base), _poly("dog", other), _poly("__ignore__", void)],
        "s2": [_poly("dog", base), _poly("cat", other)],
        "s3": [],
        "s4": [_poly("cat", base), _poly("__ignore__", void)],
        "s5": [_poly("__background__", base), _poly("cat", other)],
        "s6": [_poly("dog", other), _poly("cat", base), _poly("__ignore__", void)],
    }
    for index, (name, shapes) in enumerate(fixtures.items()):
        path = root / f"{name}.jpg"
        _write_image(path, color=(index * 25, 30, 40))
        _write_labelme(path, shapes)
    return _write_yaml(
        tmp_path / "v2.yaml",
        {
            "version": 2,
            "name": "seg",
            "root": "data",
            "source": {
                "format": "labelme",
                "layout": "labelme",
                "labelme": {"shape_types": ["polygon"]},
            },
            "media": {"type": "image"},
            "semantics": {"annotations": ["polygon"], "ignore_index": 200},
            "classes": ["__background__", "cat", "dog"],
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.67, "val": 0.33},
                "seed": 42,
                "stratify": "none",
            },
        },
    )


def _multi_task_spec(tmp_path):
    root = tmp_path / "data"
    for task_index, task in enumerate(("licence", "logo")):
        for class_index, class_name in enumerate(("a", "b")):
            for index in range(2):
                _write_image(
                    root / task / class_name / f"{class_name}_{index}.jpg",
                    color=(task_index * 70 + class_index * 30 + index, 40, 50),
                )
    task_payload = [
        {"name": "licence", "path": "licence", "classes": ["a", "b"]},
        {"name": "logo", "path": "logo", "classes": ["a", "b"]},
    ]
    return _write_yaml(
        tmp_path / "v2.yaml",
        {
            "version": 2,
            "name": "mt",
            "root": "data",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "tasks": task_payload,
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.5, "val": 0.5},
                "seed": 42,
            },
        },
    )


def _seed_all(seed: int = 11) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def test_classification_public_view_assembly(tmp_path):
    spec_path = _classification_spec(tmp_path)
    spec = load_spec(spec_path)
    assert spec.classes == ("cat", "dog")
    for split in ("train", "val"):
        dataset = DVXDataset(spec_path, split=split)
        assert dataset.data_type == "classification"
        assert dataset.classes == ["cat", "dog"]
        assert dataset.num_classes == 2
        assert dataset.task_names is None
        assert dataset.ignore_index == 255
        assert dataset.split_result.version == 2
        assert len(dataset.refs) == len(dataset) == 4
        assert [ref.label for ref in dataset.refs] == [
            record.class_id for record in dataset.records
        ]
        transforms = ClassificationTask.build_transforms(train=False, image_size=IMAGE_SIZE)
        dataset.transforms = transforms
        loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=None)
        _seed_all()
        batch = next(iter(loader))
        assert batch["image"].shape == (2, 3, IMAGE_SIZE, IMAGE_SIZE)
        assert batch["image"].dtype == torch.float32
        assert batch["label"].shape == (2,)
        assert batch["label"].dtype == torch.long


def test_detection_public_view_assembly(tmp_path):
    spec_path = _detection_spec(tmp_path)
    dataset = DVXDataset(spec_path, split="train")
    assert dataset.data_type == "detection"
    assert dataset.num_classes == 2
    assert dataset.collate_fn is not None
    by_id = {ref.rel_path.rsplit(".", 1)[0]: ref for ref in dataset.refs}
    for sample_id in dataset.sample_ids:
        ref = by_id[sample_id]
        sample = dataset[dataset.sample_ids.index(sample_id)]
        np.testing.assert_array_equal(
            np.asarray(sample["boxes"], dtype=np.float32),
            np.asarray(ref.boxes, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(sample["labels"], dtype=np.int64),
            np.asarray(ref.labels, dtype=np.int64),
        )
    empty_negative = next(record for record in dataset.records if record.sample_id in {"C", "F"})
    assert empty_negative.annotations == ()
    transforms = DetectionTask.build_transforms(train=False, image_size=IMAGE_SIZE)
    dataset.transforms = transforms
    loader = DataLoader(
        dataset, batch_size=2, shuffle=False, collate_fn=getattr(dataset, "collate_fn", None)
    )
    _seed_all()
    batch = next(iter(loader))
    assert batch["image"].shape == (2, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert isinstance(batch["boxes"], list) and len(batch["boxes"]) == 2
    assert isinstance(batch["labels"], list) and len(batch["labels"]) == 2


def test_segmentation_public_view_assembly(tmp_path):
    spec_path = _segmentation_spec(tmp_path)
    dataset = DVXDataset(spec_path, split="train")
    assert dataset.data_type == "segmentation"
    assert dataset.num_classes == 3
    assert dataset.ignore_index == 200
    assert dataset.collate_fn is not None
    for index in range(len(dataset)):
        sample = dataset[index]
        mask = np.asarray(sample["mask"])
        assert mask.dtype == np.int64
        assert mask.shape == (12, 16)
        assert set(np.unique(mask).tolist()) <= {0, 1, 2, 200}
    # empty shapes => all background; void-only sample => background + ignore_index
    by_id = {ref.rel_path.rsplit(".", 1)[0]: ref for ref in dataset.refs}
    for sample_id, ref in by_id.items():
        sample = dataset[dataset.sample_ids.index(sample_id)]
        mask = np.asarray(sample["mask"])
        if ref.segments == [] and ref.ignore_segments is None:
            assert mask.sum() == 0
        if ref.segments == [] and ref.ignore_segments:
            assert set(np.unique(mask).tolist()) == {0, 200}
    transforms = SegmentationTask.build_transforms(train=False, image_size=IMAGE_SIZE)
    dataset.transforms = transforms
    loader = DataLoader(
        dataset, batch_size=2, shuffle=False, collate_fn=getattr(dataset, "collate_fn", None)
    )
    _seed_all()
    batch = next(iter(loader))
    assert batch["image"].shape == (2, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert batch["mask"].shape == (2, IMAGE_SIZE, IMAGE_SIZE)
    assert batch["mask"].dtype == torch.long


def test_multi_task_public_view_assembly(tmp_path):
    spec_path = _multi_task_spec(tmp_path)
    for split in ("train", "val"):
        for task in ("licence", "logo", None):
            dataset = DVXDataset(spec_path, split=split, task=task)
            assert dataset.data_type == "multi_task_classification"
            assert dataset.classes is None and dataset.num_classes is None
            assert dataset.task_names == ["licence", "logo"]
            assert dataset.task_num_classes == {"licence": 2, "logo": 2}
            if task is not None:
                assert {ref.task for ref in dataset.refs} == {task}
            assert [ref.label for ref in dataset.refs] == [
                record.class_id for record in dataset.records
            ]
            transforms = MultiTaskClassificationTask.build_transforms(
                train=False, image_size=IMAGE_SIZE
            )
            dataset.transforms = transforms
            loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=None)
            _seed_all()
            batch = next(iter(loader))
            assert batch["image"].shape[1:] == (3, IMAGE_SIZE, IMAGE_SIZE)
            assert isinstance(batch["task"], list)
            assert all(isinstance(name, str) for name in batch["task"])
            assert len(batch["task"]) == batch["label"].shape[0]
