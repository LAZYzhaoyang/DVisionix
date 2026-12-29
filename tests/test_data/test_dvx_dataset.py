# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 公开 DVXDataset（属性/refs/split_result/样本字段/任务过滤/DataLoader）。
"""Public DVXDataset tests (v2; replaces v1 C-DATA-11 property/split tests)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from dvisionix.data import DVXDataset, load_spec
from dvisionix.data.base import BaseDataset
from dvisionix.data.spec import (
    PartitionManifest,
    SampleRef,
    generate_partition_manifest,
)
from dvisionix.data.transforms import (
    BoxesToTensor,
    LabelToTensor,
    MaskToTensor,
    ToTensor,
    TransformPipeline,
)
from dvisionix.errors import (
    AnnotationError,
    DatasetSpecError,
    SplitError,
)
from tests.test_data._v2_helpers import write_image, write_yaml

pytestmark = pytest.mark.unit


def _write_labelme(path, shapes, *, width=16, height=12):
    path.with_suffix(".json").write_text(
        json.dumps({"imageWidth": width, "imageHeight": height, "shapes": shapes}),
        encoding="utf-8",
    )


def _folder_classes(tmp_path, *, per_class=4, classes=("cat", "dog")):
    root = tmp_path / "data"
    for class_index, class_name in enumerate(classes):
        for index in range(per_class):
            write_image(
                root / class_name / f"{class_name}_{index}.jpg",
                size=(16, 12),
                color=(class_index * 50 + index, 10, 20),
            )
    return write_yaml(
        tmp_path / "dvx.yaml",
        {
            "version": 2,
            "name": "cls",
            "root": "data",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "classes": list(classes),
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
        "a": [{"label": "cat", "shape_type": "rectangle", "points": [[1, 1], [8, 6]]}],
        "b": [],
    }
    for index, (name, shapes) in enumerate(rows.items()):
        path = root / f"{name}.jpg"
        write_image(path, size=(16, 12), color=(index * 40, 10, 10))
        _write_labelme(path, shapes)
    return write_yaml(
        tmp_path / "dvx.yaml",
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
                "ratios": {"train": 1.0},
                "seed": 42,
                "stratify": "none",
            },
        },
    )


def _segmentation_spec(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path, size=(16, 12))
    _write_labelme(
        path,
        [
            {"label": "cat", "shape_type": "polygon", "points": [[1, 1], [10, 1], [10, 8], [1, 8]]},
            {
                "label": "__ignore__",
                "shape_type": "polygon",
                "points": [[4, 3], [7, 3], [7, 6], [4, 6]],
            },
        ],
    )
    return write_yaml(
        tmp_path / "dvx.yaml",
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
            "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 42},
        },
    )


def _multitask_spec(tmp_path):
    root = tmp_path / "data"
    tasks = [
        {"name": "licence", "path": "licence", "classes": ["a", "b"]},
        {"name": "logo", "path": "logo", "classes": ["a"]},
    ]
    for task, classes in (("licence", ["a", "b"]), ("logo", ["a"])):
        for class_name in classes:
            for index in range(2):
                write_image(root / task / class_name / f"{class_name}_{index}.jpg")
    return write_yaml(
        tmp_path / "dvx.yaml",
        {
            "version": 2,
            "name": "mt",
            "root": "data",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "tasks": tasks,
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.5, "val": 0.5},
                "seed": 42,
            },
        },
    )


# ---------------------------------------------------------------------------
# properties / spec input
# ---------------------------------------------------------------------------


def test_classification_properties(tmp_path):
    spec_path = _folder_classes(tmp_path)
    dataset = DVXDataset(spec_path)
    assert isinstance(dataset, BaseDataset)
    assert dataset.split == "train"
    assert dataset.data_type == "classification"
    assert dataset.classes == ["cat", "dog"]
    assert dataset.task_names is None
    assert dataset.num_classes == 2
    assert dataset.task_num_classes is None
    assert dataset.ignore_index == 255
    assert dataset.task_type == "classification"
    assert isinstance(dataset.split_result, PartitionManifest)
    assert dataset.split_result.version == 2 and dataset.split_result.seed == 42
    assert len(dataset.refs) == len(dataset) == 4
    assert all(ref.task is None for ref in dataset.refs)
    assert all(isinstance(ref, SampleRef) for ref in dataset.refs)


def test_multitask_properties(tmp_path):
    dataset = DVXDataset(_multitask_spec(tmp_path))
    assert dataset.data_type == "multi_task_classification"
    assert dataset.task_names == ["licence", "logo"]
    assert dataset.classes is None and dataset.num_classes is None
    assert dataset.task_num_classes == {"licence": 2, "logo": 1}
    assert {ref.task for ref in dataset.refs} == {"licence", "logo"}
    assert len(dataset.refs) == len(dataset)


def test_detection_and_segmentation_properties(tmp_path, tmp_path_factory):
    det = DVXDataset(_detection_spec(tmp_path))
    assert det.data_type == "detection" and det.classes == ["cat", "dog"]
    assert det.num_classes == 2 and det.collate_fn is not None
    assert len(det.refs) == len(det) == 2
    seg_dir = tmp_path_factory.mktemp("segcase")
    seg = DVXDataset(_segmentation_spec(seg_dir))
    assert seg.data_type == "segmentation"
    assert seg.classes == ["__background__", "cat", "dog"]
    assert seg.num_classes == 3 and seg.ignore_index == 200
    assert seg.collate_fn is not None


def test_properties_are_read_only_and_copies(tmp_path):
    dataset = DVXDataset(_folder_classes(tmp_path))
    for name in (
        "spec",
        "split",
        "data_type",
        "classes",
        "task_names",
        "num_classes",
        "refs",
        "split_result",
    ):
        with pytest.raises(AttributeError):
            setattr(dataset, name, None)
    dataset.refs.clear()
    dataset.classes.append("bird")
    assert len(dataset.refs) == len(dataset) == 4 and dataset.classes == ["cat", "dog"]


def test_construct_from_path_object_and_loaded_spec(tmp_path):
    spec_path = _folder_classes(tmp_path)
    spec = load_spec(spec_path)
    from_path = DVXDataset(spec_path)
    from_obj = DVXDataset(spec)
    assert from_path.refs == from_obj.refs
    assert from_obj.spec is spec
    with pytest.raises(DatasetSpecError):
        DVXDataset(object())


def test_missing_split_config_unknown_split_and_empty_split_name(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "a.jpg")
    spec = write_yaml(
        tmp_path / "nosplit.yaml",
        {
            "version": 2,
            "name": "x",
            "root": "data",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "classes": ["cat"],
        },
    )
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec, split="train")
    assert "没有 split" in str(excinfo.value)
    spec2 = _folder_classes(tmp_path)
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec2, split="test")
    assert "没有 split" in str(excinfo.value)
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec2, split="")
    assert "非空" in str(excinfo.value)


def test_empty_dataset_scan_raises(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    spec = write_yaml(
        tmp_path / "empty.yaml",
        {
            "version": 2,
            "name": "x",
            "root": "data",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "classes": ["cat"],
        },
    )
    with pytest.raises(AnnotationError) as excinfo:
        DVXDataset(spec)
    assert "未产生任何样本" in str(excinfo.value)


# ---------------------------------------------------------------------------
# sample content
# ---------------------------------------------------------------------------


def test_classification_sample_and_transform_pipeline(tmp_path):
    dataset = DVXDataset(_folder_classes(tmp_path))
    sample = dataset[0]
    assert isinstance(sample["image"], np.ndarray)
    assert isinstance(sample["label"], int)
    pipeline = TransformPipeline([ToTensor(keys=("image",)), LabelToTensor()])
    dataset.transforms = pipeline
    transformed = dataset[0]
    assert isinstance(transformed["image"], torch.Tensor)
    assert transformed["image"].shape == (3, 12, 16)
    assert isinstance(transformed["label"], torch.Tensor)


def test_detection_sample_boxes_and_empty_negative(tmp_path):
    dataset = DVXDataset(_detection_spec(tmp_path))
    paths = [ref.rel_path for ref in dataset.refs]
    positive_index = next(i for i, name in enumerate(paths) if name.startswith("a"))
    sample = dataset[positive_index]
    assert sample["boxes"].dtype == np.float32 and sample["boxes"].shape == (1, 4)
    np.testing.assert_allclose(sample["boxes"][0], [1, 1, 8, 6])
    assert sample["labels"].dtype == np.int64 and sample["labels"].tolist() == [0]
    negative_index = next(i for i, name in enumerate(paths) if name.startswith("b"))
    neg_sample = dataset[negative_index]
    assert neg_sample["boxes"].shape == (0, 4) and neg_sample["labels"].shape == (0,)


def test_segmentation_sample_mask_values_shape_dtype(tmp_path):
    dataset = DVXDataset(_segmentation_spec(tmp_path))
    sample = dataset[0]
    mask = sample["mask"]
    assert isinstance(mask, np.ndarray) and mask.dtype == np.int64 and mask.shape == (12, 16)
    assert set(np.unique(mask).tolist()) == {0, 1, 200}
    assert mask[4, 5] == 200 and mask[2, 2] == 1
    again = dataset[0]["mask"]
    assert again is not mask
    np.testing.assert_array_equal(mask, again)


def test_multitask_sample_and_task_filter(tmp_path):
    dataset = DVXDataset(_multitask_spec(tmp_path))
    sample = dataset[0]
    assert isinstance(sample["task"], str) and isinstance(sample["label"], int)
    licence = DVXDataset(_multitask_spec(tmp_path), task="licence")
    assert {ref.task for ref in licence.refs} == {"licence"}
    logo = DVXDataset(_multitask_spec(tmp_path), task="logo")
    assert {ref.task for ref in logo.refs} == {"logo"}
    with pytest.raises(DatasetSpecError) as excinfo:
        DVXDataset(_multitask_spec(tmp_path), task="unknown")
    assert "未知任务" in str(excinfo.value)
    with pytest.raises(DatasetSpecError) as excinfo:
        DVXDataset(_folder_classes(tmp_path), task="cat")
    assert "仅 multi_task_classification" in str(excinfo.value)


# ---------------------------------------------------------------------------
# DataLoader / split_result
# ---------------------------------------------------------------------------


def test_dataloaders_for_four_classes(tmp_path, tmp_path_factory):
    cls = DVXDataset(_folder_classes(tmp_path))
    cls.transforms = TransformPipeline([ToTensor(keys=("image",)), LabelToTensor()])
    batch = next(iter(DataLoader(cls, batch_size=2, shuffle=False)))
    assert batch["image"].shape == (2, 3, 12, 16) and batch["label"].shape == (2,)
    det = DVXDataset(_detection_spec(tmp_path_factory.mktemp("det")))
    det.transforms = TransformPipeline([ToTensor(keys=("image",)), BoxesToTensor()])
    batch = next(iter(DataLoader(det, batch_size=1, collate_fn=det.collate_fn)))
    assert batch["image"].shape == (1, 3, 12, 16) and isinstance(batch["boxes"], list)
    seg = DVXDataset(_segmentation_spec(tmp_path_factory.mktemp("seg")))
    seg.transforms = TransformPipeline([ToTensor(keys=("image",)), MaskToTensor()])
    batch = next(iter(DataLoader(seg, batch_size=1, collate_fn=seg.collate_fn)))
    assert batch["mask"].shape == (1, 12, 16) and batch["mask"].dtype == torch.long
    mt = DVXDataset(_multitask_spec(tmp_path_factory.mktemp("mt")))
    mt.transforms = TransformPipeline([ToTensor(keys=("image",)), LabelToTensor()])
    batch = next(iter(DataLoader(mt, batch_size=2, shuffle=False)))
    assert batch["image"].shape[1:] == (3, 6, 8)
    assert isinstance(batch["task"], list) and len(batch["task"]) == 2


def test_explicit_split_result_used_directly_and_not_recomputed(tmp_path):
    spec_path = _folder_classes(tmp_path)
    manifest = generate_partition_manifest(
        spec_path,
        {
            "train": ["cat/cat_0", "dog/dog_0"],
            "val": ["cat/cat_1", "dog/dog_1", "cat/cat_2", "dog/dog_2", "cat/cat_3", "dog/dog_3"],
        },
        seed=11,
    )
    dataset = DVXDataset(spec_path, split="train", split_result=manifest)
    assert dataset.sample_ids == ("cat/cat_0", "dog/dog_0")
    assert dataset.split_result == manifest
    assert dataset.split_result.seed == 11
    assert [ref.rel_path for ref in dataset.refs] == ["cat/cat_0.jpg", "dog/dog_0.jpg"]
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec_path, split="train", split_result={"train": ["cat/cat_0"]})
    assert "PartitionManifest" in str(excinfo.value)


def test_split_result_validation_rejects_tampered_stale_and_old(tmp_path):
    spec_path = _folder_classes(tmp_path)
    manifest = generate_partition_manifest(
        spec_path,
        {
            "train": ["cat/cat_0", "dog/dog_0"],
            "val": ["cat/cat_1", "dog/dog_1", "cat/cat_2", "dog/dog_2", "cat/cat_3", "dog/dog_3"],
        },
    )
    import dataclasses

    tampered = dataclasses.replace(
        manifest,
        splits={
            "train": ("cat/cat_1", "dog/dog_0"),
            "val": ("cat/cat_0", "dog/dog_1", "cat/cat_2", "dog/dog_2", "cat/cat_3", "dog/dog_3"),
        },
    )
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec_path, split="train", split_result=tampered)
    assert "partition_fingerprint" in str(excinfo.value)
    (tmp_path / "data" / "cat" / "cat_0.jpg").write_bytes(
        (tmp_path / "data" / "cat" / "cat_0.jpg").read_bytes() + b"\x00"
    )
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec_path, split="train", split_result=manifest)
    assert "source_fingerprint" in str(excinfo.value)

    class Old:
        splits = {"train": [0], "val": [1]}

    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec_path, split="train", split_result=Old())
    assert "PartitionManifest" in str(excinfo.value)
