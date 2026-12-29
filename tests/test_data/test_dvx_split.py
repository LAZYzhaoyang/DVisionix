# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 切分语义（group_ratio/source/manifest）与旧 list/SplitResult 拒读。
"""v2 split tests: ratio/stratify/group_by, source dir_map, manifest, old-format rejection."""

from __future__ import annotations

import json

import pytest
import yaml

from dvisionix.data.spec import build_v2_dataset, generate_partition_manifest, load_spec
from dvisionix.data.spec.v2 import PartitionManifest
from dvisionix.errors import DatasetSpecError, SplitError
from tests.test_data._v2_helpers import write_image, write_yaml

pytestmark = pytest.mark.unit


def _folder_payload(*, splits=None, classes=("cat", "dog"), tasks=None, **extra):
    payload = {
        "version": 2,
        "name": "split_demo",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
    }
    if tasks is not None:
        payload["tasks"] = tasks
    else:
        payload["classes"] = list(classes)
    if splits is not None:
        payload["splits"] = splits
    payload.update(extra)
    return payload


def _make_classes(root, *, per_class=4, classes=("cat", "dog")):
    for class_name in classes:
        for index in range(per_class):
            write_image(root / class_name / f"{class_name}_{index}.jpg")


def _ratio(ratios, **extra):
    return {"type": "group_ratio", "ratios": ratios, "seed": 42, **extra}


def test_group_ratio_basic_counts_and_determinism(tmp_path):
    _make_classes(tmp_path / "data")
    spec = write_yaml(
        tmp_path / "v2.yaml", _folder_payload(splits=_ratio({"train": 0.5, "val": 0.5}))
    )
    first = build_v2_dataset(spec)
    second = build_v2_dataset(spec)
    assert first.splits == second.splits
    assert {k: len(v) for k, v in first.splits.items()} == {"train": 4, "val": 4}
    assert first.available_splits == ("train", "val")
    assert first.report["splits"]["parameters"]["type"] == "group_ratio"
    assert first.report["splits"]["seed"] == 42
    assert first.split_manifest is not None
    assert first.split_manifest.partition_fingerprint == first.fingerprints.splits


def test_group_ratio_different_seed_changes_assignment(tmp_path):
    _make_classes(tmp_path / "data")
    spec = write_yaml(
        tmp_path / "v2.yaml", _folder_payload(splits=_ratio({"train": 0.5, "val": 0.5}))
    )
    a = build_v2_dataset(spec)
    other = yaml.safe_load((tmp_path / "v2.yaml").read_text(encoding="utf-8"))
    other["splits"]["seed"] = 7
    b = build_v2_dataset(write_yaml(tmp_path / "seed7.yaml", other))
    assert a.splits != b.splits
    assert a.fingerprints.splits != b.fingerprints.splits


def test_group_ratio_stratified_class_counts(tmp_path):
    root = tmp_path / "data"
    _make_classes(root, per_class=6)
    spec = write_yaml(
        tmp_path / "v2.yaml",
        _folder_payload(splits=_ratio({"train": 0.5, "val": 0.25, "test": 0.25}, stratify="class")),
    )
    dataset = build_v2_dataset(spec)
    by_id = dataset.records_by_id()
    for split, ids in dataset.splits.items():
        counts = {0: 0, 1: 0}
        for sample_id in ids:
            counts[by_id[sample_id].class_id] += 1
        assert counts == {0: len(ids) // 2, 1: len(ids) // 2}


def test_group_ratio_multitask_stratified(tmp_path):
    root = tmp_path / "data"
    tasks = [
        {"name": "licence", "path": "licence", "classes": ["a", "b"]},
        {"name": "logo", "path": "logo", "classes": ["a", "b"]},
    ]
    for task in ("licence", "logo"):
        for cls in ("a", "b"):
            for index in range(3):
                write_image(root / task / cls / f"{cls}_{index}.jpg")
    spec = write_yaml(
        tmp_path / "v2.yaml",
        _folder_payload(tasks=tasks, splits=_ratio({"train": 0.5, "val": 0.5}, stratify="class")),
    )
    dataset = build_v2_dataset(spec)
    assert {k: len(v) for k, v in dataset.splits.items()} == {"train": 8, "val": 4}
    by_id = dataset.records_by_id()
    counts = {}
    for sample_id in dataset.splits["train"]:
        key = (by_id[sample_id].task, by_id[sample_id].class_id)
        counts[key] = counts.get(key, 0) + 1
    assert all(count == 2 for count in counts.values()) and len(counts) == 4


def test_group_ratio_rejects_empty_required_split(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "a.jpg")
    write_image(root / "cat" / "b.jpg")
    spec = write_yaml(
        tmp_path / "v2.yaml",
        _folder_payload(
            classes=("cat",),
            splits=_ratio({"train": 0.5, "val": 0.5}, stratify="none", group_by="dir"),
        ),
    )
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec)
    assert "非空" in str(excinfo.value)


def test_group_ratio_too_few_samples_for_three_way(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "a.jpg")
    spec = write_yaml(
        tmp_path / "v2.yaml",
        _folder_payload(
            classes=("cat",),
            splits=_ratio({"train": 0.5, "val": 0.25, "test": 0.25}, stratify="none"),
        ),
    )
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec)
    assert "非空" in str(excinfo.value)


def test_group_ratio_segmentation_stratify_warns(tmp_path):
    root = tmp_path / "data"
    for name in ("a", "b"):
        path = root / f"{name}.jpg"
        write_image(path, size=(16, 12))
        path.with_suffix(".json").write_text(
            json.dumps({"imageWidth": 16, "imageHeight": 12, "shapes": []}),
            encoding="utf-8",
        )
    spec = write_yaml(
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
            "semantics": {"annotations": ["polygon"]},
            "classes": ["__background__", "cat"],
            "splits": _ratio({"train": 1.0}, stratify="class"),
        },
    )
    dataset = build_v2_dataset(spec)
    assert any(item.code == "stratify_unlabeled" for item in dataset.warnings)


def _dir_payload(dir_map, **extra):
    return _folder_payload(splits={"type": "source", "dir_map": dir_map, **extra})


def test_source_dir_map_basic_longest_and_empty(tmp_path):
    root = tmp_path / "data"
    for split in ("train", "val"):
        for cls in ("cat", "dog"):
            write_image(root / "slices" / split / cls / f"{split}_{cls}.jpg")
    spec = write_yaml(
        tmp_path / "v2.yaml",
        _dir_payload({"train": "slices/train", "val": "slices/val"}),
    )
    dataset = build_v2_dataset(spec)
    assert sorted(dataset.splits["train"]) == [
        "slices/train/cat/train_cat",
        "slices/train/dog/train_dog",
    ]
    assert sorted(dataset.splits["val"]) == [
        "slices/val/cat/val_cat",
        "slices/val/dog/val_dog",
    ]
    assert dataset.split_manifest.seed is None
    spec2 = write_yaml(
        tmp_path / "v2b.yaml",
        _dir_payload({"train": "slices/train", "val": "slices/val", "test": "slices/test"}),
    )
    dataset2 = build_v2_dataset(spec2)
    assert dataset2.splits["test"] == ()
    assert any(item.code == "empty_split" for item in dataset2.warnings)


def test_source_dir_map_multitask_relative_to_task_path(tmp_path):
    root = tmp_path / "data"
    tasks = [
        {"name": "licence", "path": "licence", "classes": ["x"]},
        {"name": "logo", "path": "logo", "classes": ["x"]},
    ]
    for task in ("licence", "logo"):
        for split in ("train", "val"):
            write_image(root / task / "slices" / split / "x" / f"{task}_{split}.jpg")
    spec = write_yaml(
        tmp_path / "v2.yaml",
        _folder_payload(
            tasks=tasks,
            splits={"type": "source", "dir_map": {"train": "slices/train", "val": "slices/val"}},
        ),
    )
    dataset = build_v2_dataset(spec)
    assert sorted(dataset.splits["train"]) == [
        "licence/slices/train/x/licence_train",
        "logo/slices/train/x/logo_train",
    ]


def test_source_dir_map_uncovered_unknown_and_bad_paths(tmp_path):
    root = tmp_path / "data"
    write_image(root / "all" / "cat" / "a.jpg")
    bad_specs = [
        ({"train": "absent", "val": "absent2"}, "未被 dir_map 覆盖"),
    ]
    for index, (dir_map, expected) in enumerate(bad_specs):
        spec = write_yaml(tmp_path / f"bad_{index}.yaml", _dir_payload(dir_map))
        with pytest.raises(SplitError) as excinfo:
            build_v2_dataset(spec)
        assert expected in str(excinfo.value)
    for index, (dir_map, expected) in enumerate(
        [
            ({"val": "v"}, "train"),
            ({"train": "/abs"}, "相对"),
            ({"train": "../x"}, "逃逸"),
            ({"train": "x", "dev": "y"}, "非法切分名"),
        ]
    ):
        spec = write_yaml(tmp_path / f"schema_bad_{index}.yaml", _dir_payload(dir_map))
        with pytest.raises(DatasetSpecError) as excinfo:
            load_spec(spec)
        assert expected in str(excinfo.value)


def test_manifest_generated_round_trip_and_staleness(tmp_path):
    root = tmp_path / "data"
    _make_classes(root)
    spec = write_yaml(
        tmp_path / "v2.yaml",
        _folder_payload(splits={"type": "manifest", "path": "splits.json"}),
    )
    manifest = generate_partition_manifest(
        spec,
        {
            "train": ["cat/cat_0", "dog/dog_0", "cat/cat_1", "dog/dog_1"],
            "val": ["cat/cat_2", "dog/dog_2", "cat/cat_3", "dog/dog_3"],
        },
        seed=5,
    )
    assert isinstance(manifest, PartitionManifest)
    write_yaml(tmp_path / "splits.json", manifest.to_dict())
    dataset = build_v2_dataset(spec)
    assert {k: sorted(v) for k, v in dataset.splits.items()} == {
        "train": ["cat/cat_0", "cat/cat_1", "dog/dog_0", "dog/dog_1"],
        "val": ["cat/cat_2", "cat/cat_3", "dog/dog_2", "dog/dog_3"],
    }
    assert dataset.split_manifest == manifest
    # stale: media content changes
    (root / "cat" / "cat_0.jpg").write_bytes((root / "cat" / "cat_0.jpg").read_bytes() + b"\x00")
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec)
    assert "陈旧" in str(excinfo.value)


@pytest.mark.parametrize(
    "payload,expected",
    [
        (
            {
                "train": ["cat/cat_0"],
                "val": [
                    "cat/cat_1",
                    "dog/dog_0",
                    "dog/dog_1",
                    "cat/cat_2",
                    "cat/cat_3",
                    "dog/dog_2",
                    "dog/dog_3",
                ],
            },
            "结构不合法",
        ),
        (
            {
                "version": 1,
                "source_fingerprint": "sha256:" + "0" * 64,
                "partition_fingerprint": "sha256:" + "0" * 64,
                "seed": None,
                "isolate": {"identity": True, "group": True, "media_hash": False},
                "splits": {"train": []},
            },
            "version",
        ),
        ({"version": 2}, "结构不合法"),
    ],
)
def test_manifest_bad_structures_rejected(tmp_path, payload, expected):
    _make_classes(tmp_path / "data")
    spec = write_yaml(
        tmp_path / "v2.yaml",
        _folder_payload(splits={"type": "manifest", "path": "splits.json"}),
    )
    write_yaml(tmp_path / "splits.json", payload)
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec)
    assert expected in str(excinfo.value)


def test_manifest_bare_mapping_v1_keys_and_missing_file_rejected(tmp_path):
    _make_classes(tmp_path / "data")
    spec = write_yaml(
        tmp_path / "v2.yaml",
        _folder_payload(splits={"type": "manifest", "path": "splits.json"}),
    )
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec)
    assert "不存在" in str(excinfo.value)
    write_yaml(tmp_path / "splits.json", {"train": ["cat/cat_0"], "val": ["dog/dog_0"]})
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec)
    assert "结构不合法" in str(excinfo.value) and "裸 mapping" in str(excinfo.value)


def test_v1_split_config_and_old_split_file_rejected(tmp_path):
    _make_classes(tmp_path / "data")
    v1 = write_yaml(
        tmp_path / "v1.yaml",
        {
            "version": 1,
            "data_type": "classification",
            "layout": "folder_per_class",
            "root": "data",
            "classes": ["cat", "dog"],
            "splits": {"mode": "list", "list_file": "old_split.json"},
        },
    )
    with pytest.raises(DatasetSpecError):
        load_spec(v1)
    # v1 SplitResult-shaped JSON is rejected as a v2 manifest
    spec = write_yaml(
        tmp_path / "v2.yaml",
        _folder_payload(splits={"type": "manifest", "path": "splits.json"}),
    )
    write_yaml(
        tmp_path / "splits.json",
        {"splits": {"train": [0, 2], "val": [1, 3]}, "stats": {}, "mode": "ratio", "seed": 42},
    )
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec)
    assert "结构不合法" in str(excinfo.value) and "v1" in str(excinfo.value)
