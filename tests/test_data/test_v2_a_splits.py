# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-D task-12 阶段 A：批准切分语义（分层/分组/来源目录）与明确拒绝。
"""Synthetic v2 split semantics tests (public v2 split behavior)."""

from __future__ import annotations

import json

import pytest

from dvisionix.data.spec.v2 import (
    build_v2_dataset,
    generate_partition_manifest,
    load_v2_spec,
)
from dvisionix.errors import DatasetSpecError, SplitError
from tests.test_data._v2_helpers import write_image, write_jsonl, write_yaml

pytestmark = pytest.mark.unit


def _write_grouped_tree(root):
    for group in range(4):
        for frame in range(3):
            name = f"2026-01-01_10-{group:02d}-00_1_CCD1.1 ({frame})"
            for class_name, color in (("cat", (group, frame, 0)), ("dog", (group, frame, 1))):
                write_image(root / class_name / f"{name}.jpg", color=color)


def _classification_spec(tmp_path, *, splits):
    return write_yaml(
        tmp_path / "v2.yaml",
        {
            "version": 2,
            "name": "grouped",
            "root": "data",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "classes": ["cat", "dog"],
            "splits": splits,
        },
    )


def _split_membership(spec_path):
    dataset = build_v2_dataset(spec_path)
    ids = [sample_id for split in dataset.splits.values() for sample_id in split]
    assert sorted(ids) == sorted(dataset.sample_ids)
    assert len(ids) == len(set(ids))
    return dataset


@pytest.mark.parametrize(
    "extra,ratios,expected_counts",
    [
        (
            {"stratify": "class"},
            {"train": 0.5, "val": 0.25, "test": 0.25},
            {"train": 12, "val": 6, "test": 6},
        ),
        (
            {"stratify": "class", "group_by": "filename"},
            {"train": 0.5, "val": 0.25, "test": 0.25},
            {"train": 12, "val": 6, "test": 6},
        ),
        (
            {"stratify": "none", "group_by": "dir"},
            {"train": 0.5, "val": 0.5},
            {"train": 12, "val": 12},
        ),
        (
            {
                "stratify": "class",
                "group_by": "filename",
                "group_regex": r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})",
            },
            {"train": 0.5, "val": 0.25, "test": 0.25},
            {"train": 12, "val": 6, "test": 6},
        ),
    ],
    ids=["stratify", "filename_group", "dir_group", "regex_group"],
)
def test_group_ratio_split_semantics(tmp_path, extra, ratios, expected_counts):
    _write_grouped_tree(tmp_path / "data")
    spec = _classification_spec(
        tmp_path,
        splits={"type": "group_ratio", "ratios": ratios, "seed": 7, **extra},
    )
    dataset = _split_membership(spec)
    assert {name: len(ids) for name, ids in dataset.splits.items()} == expected_counts
    again = build_v2_dataset(spec)
    assert again.splits == dataset.splits
    if extra.get("group_by") is not None:
        groups = dataset.report["splits"]["groups"]
        assert groups["cross_split"] == 0
        assert groups["mode"] == extra["group_by"]
        assert set(groups["per_split"]) == set(dataset.splits)
        if extra["group_by"] == "dir":
            assert groups["groups"] == 2
        else:
            assert groups["groups"] == 4
    elif extra.get("stratify") == "class":
        # per-class stratification: each class contributes its quota per split
        by_id = dataset.records_by_id()
        for split, ids in dataset.splits.items():
            counts = {0: 0, 1: 0}
            for sample_id in ids:
                counts[by_id[sample_id].class_id] += 1
            assert sum(counts.values()) == len(ids)


def test_group_ratio_seed_determinism_and_meta_grouping(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for index in range(8):
        write_image(root / f"img_{index}.jpg", color=(index * 20, 10, 10))
    rows = [
        {
            "sample_id": f"s{index}",
            "media": {"uri": f"img_{index}.jpg"},
            "class": index % 2,
            "attributes": {"session": f"session-{index // 4}"},
        }
        for index in range(8)
    ]
    write_jsonl(tmp_path / "records.jsonl", rows)
    payload = {
        "version": 2,
        "name": "meta_group",
        "root": "data",
        "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "classes": ["cat", "dog"],
        "fields": {"session": {"type": "str"}},
        "splits": {
            "type": "group_ratio",
            "ratios": {"train": 0.5, "val": 0.5},
            "seed": 42,
            "stratify": "none",
            "group_by": "meta",
            "group_regex": "session",
        },
    }
    spec = write_yaml(tmp_path / "meta.yaml", payload)
    first = build_v2_dataset(spec)
    second = build_v2_dataset(spec)
    assert first.splits == second.splits
    assert first.splits["train"] and first.splits["val"]
    assert first.report["splits"]["groups"]["groups"] == 2
    assert first.report["splits"]["groups"]["cross_split"] == 0
    groups: dict[str, set[str]] = {}
    for split, ids in first.splits.items():
        for sample_id in ids:
            session = rows[int(sample_id[1:])]["attributes"]["session"]
            groups.setdefault(session, set()).add(split)
    assert all(len(splits) == 1 for splits in groups.values())

    # Missing field declaration / missing per-record attribute are explicit errors.
    bad = dict(payload)
    bad["fields"] = {}
    with pytest.raises(DatasetSpecError) as excinfo:
        load_v2_spec(write_yaml(tmp_path / "bad_field.yaml", bad))
    assert "fields" in str(excinfo.value)
    rows[0].pop("attributes")
    write_jsonl(tmp_path / "records.jsonl", rows)
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec)
    assert "session" in str(excinfo.value)


def test_group_ratio_rejects_unsatisfiable_partitions_without_moving_samples(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for index in range(4):
        write_image(root / f"img_{index}.jpg", color=(index, 2, 3))
    write_jsonl(
        tmp_path / "records.jsonl",
        [
            {
                "sample_id": f"s{index}",
                "media": {"uri": f"img_{index}.jpg"},
                "identity": {"namespace": "ns", "id": f"id{index // 2}"},
            }
            for index in range(4)
        ],
    )
    base = {
        "version": 2,
        "name": "identity_ratio",
        "root": "data",
        "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["identity"]},
        "identities": {"namespace": "ns"},
    }
    iso = {
        "version": 2,
        "name": "iso",
        "root": "data",
        "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "classes": ["cat", "dog"],
    }
    # 2 identity units cannot provide 3 non-empty splits
    payload = dict(base)
    payload["splits"] = {
        "type": "group_ratio",
        "ratios": {"train": 0.5, "val": 0.25, "test": 0.25},
        "seed": 42,
    }
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(write_yaml(tmp_path / "three.yaml", payload))
    assert "隔离单元数" in str(excinfo.value)

    # A single group cannot satisfy train+val; v2 rejects instead of moving it to train.
    write_jsonl(
        tmp_path / "records.jsonl",
        [
            {"sample_id": f"s{index}", "media": {"uri": f"img_{index}.jpg"}, "class": 0}
            for index in range(4)
        ],
    )
    payload = dict(iso)
    payload["splits"] = {
        "type": "group_ratio",
        "ratios": {"train": 0.5, "val": 0.5},
        "seed": 42,
        "stratify": "none",
        "group_by": "dir",
    }
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(write_yaml(tmp_path / "one_group.yaml", payload))
    assert "非空" in str(excinfo.value)


def test_detection_and_segmentation_stratify_warning(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.jpg")
    write_image(root / "b.jpg")
    (root / "a.json").write_text(
        json.dumps(
            {
                "imageWidth": 8,
                "imageHeight": 6,
                "shapes": [
                    {
                        "label": "cat",
                        "shape_type": "polygon",
                        "points": [[1, 1], [5, 1], [5, 4], [1, 4]],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (root / "b.json").write_text(
        json.dumps({"imageWidth": 8, "imageHeight": 6, "shapes": []}),
        encoding="utf-8",
    )
    payload = {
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
        "splits": {
            "type": "group_ratio",
            "ratios": {"train": 0.5, "val": 0.5},
            "seed": 42,
            "stratify": "class",
        },
    }
    dataset = build_v2_dataset(write_yaml(tmp_path / "seg.yaml", payload))
    assert any(item.code == "stratify_unlabeled" for item in dataset.warnings)
    assert sorted(dataset.splits) == ["train", "val"]


def test_source_dir_map_assigns_and_reports_audit(tmp_path):
    root = tmp_path / "data"
    for split in ("train", "val"):
        for class_name in ("cat", "dog"):
            write_image(
                root / "train_data" / split / class_name / f"{split}_{class_name}.jpg",
                color=(len(split), sum(map(ord, class_name)), 3),
            )
    v2 = write_yaml(
        tmp_path / "v2.yaml",
        {
            "version": 2,
            "name": "dir_map",
            "root": "data",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "classes": ["cat", "dog"],
            "splits": {
                "type": "source",
                "dir_map": {"train": "train_data/train", "val": "train_data/val"},
                "group_by": "dir",
            },
        },
    )
    dataset = build_v2_dataset(v2)
    assert sorted(dataset.splits["train"]) == [
        "train_data/train/cat/train_cat",
        "train_data/train/dog/train_dog",
    ]
    assert sorted(dataset.splits["val"]) == [
        "train_data/val/cat/val_cat",
        "train_data/val/dog/val_dog",
    ]
    groups = dataset.report["splits"]["groups"]
    assert groups["mode"] == "dir"
    # assignment is source-given; group crossing is audit-only (v1 dir/list intent)
    assert groups["cross_split"] == 0
    payload = load_v2_spec(v2)
    assert payload.splits.dir_map == {
        "train": "train_data/train",
        "val": "train_data/val",
    }

    # Multi-task dir_map strips each task.path before matching.
    mt_root = tmp_path / "mtdir"
    mt_payload = {
        "version": 2,
        "name": "mt_dir",
        "root": "mtdir",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "tasks": [
            {"name": "licence", "path": "licence", "classes": ["x"]},
            {"name": "logo", "path": "logo", "classes": ["x"]},
        ],
        "splits": {
            "type": "source",
            "dir_map": {"train": "slices/train", "val": "slices/val"},
        },
    }
    for task in ("licence", "logo"):
        for split in ("train", "val"):
            write_image(mt_root / task / "slices" / split / "x" / f"{task}_{split}.jpg")
    mt_spec = write_yaml(tmp_path / "mt_dir.yaml", mt_payload)
    mt_dataset = build_v2_dataset(mt_spec)
    assert sorted(mt_dataset.splits["train"]) == [
        "licence/slices/train/x/licence_train",
        "logo/slices/train/x/logo_train",
    ]
    assert sorted(mt_dataset.splits["val"]) == [
        "licence/slices/val/x/licence_val",
        "logo/slices/val/x/logo_val",
    ]


def test_dir_map_audit_warns_on_group_crossing_and_rejects_bad_paths(tmp_path):
    root = tmp_path / "data"
    for split in ("train", "val"):
        for index in range(2):
            write_image(root / "all" / f"{split}_{index}.jpg")
    payload = {
        "version": 2,
        "name": "audit",
        "root": "data",
        "source": {"format": "folder", "layout": "flat"},
        "media": {"type": "image"},
        "semantics": {"annotations": []},
        "splits": {
            "type": "source",
            "dir_map": {"train": "all"},
            "group_by": "filename",
        },
    }
    # All files share the "all" dir group but split assignment is source-given.
    spec = write_yaml(tmp_path / "audit.yaml", payload)
    dataset = build_v2_dataset(spec)
    assert sorted(dataset.splits["train"]) == [
        "all/train_0",
        "all/train_1",
        "all/val_0",
        "all/val_1",
    ]

    bad_cases = [
        ({"type": "source"}, "dir_map"),
        (
            {"type": "source", "dir_map": {"val": "v"}},
            "train",
        ),
        (
            {"type": "source", "dir_map": {"train": "/abs"}},
            "相对目录",
        ),
        (
            {"type": "source", "dir_map": {"train": "../escape"}},
            "逃逸",
        ),
        (
            {"type": "source", "dir_map": {"train": "x", "dev": "y"}},
            "非法切分名",
        ),
    ]
    for index, (splits, expected) in enumerate(bad_cases):
        bad = dict(payload)
        bad["splits"] = splits
        spec = write_yaml(tmp_path / f"bad_{index}.yaml", bad)
        with pytest.raises(DatasetSpecError) as excinfo:
            load_v2_spec(spec)
        assert expected in str(excinfo.value)

    # unmatched sample is rejected
    source_root = tmp_path / "unmatched"
    write_image(source_root / "outside" / "o.jpg")
    bad = dict(payload)
    bad["root"] = "unmatched"
    bad["splits"] = {"type": "source", "dir_map": {"train": "inside", "val": "v"}}
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(write_yaml(tmp_path / "unmatched.yaml", bad))
    assert "未被 dir_map 覆盖" in str(excinfo.value)


def test_manifest_group_audit_and_group_options_validation(tmp_path):
    root = tmp_path / "data"
    for class_name in ("cat", "dog"):
        for index in range(2):
            write_image(root / class_name / f"{index}.jpg")
    base = {
        "version": 2,
        "name": "manifest_audit",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "classes": ["cat", "dog"],
        "splits": {
            "type": "manifest",
            "path": "splits.json",
            "group_by": "dir",
        },
    }
    spec = write_yaml(tmp_path / "manifest.yaml", base)
    manifest = generate_partition_manifest(
        spec,
        {"train": ["cat/0", "dog/0"], "val": ["cat/1", "dog/1"]},
    )
    write_yaml(tmp_path / "splits.json", manifest.to_dict())
    dataset = build_v2_dataset(spec)
    assert dataset.report["splits"]["groups"]["cross_split"] == 2
    warning = next(item for item in dataset.warnings if item.code == "group_cross_split_audit")
    assert "仅审计" in warning.message

    bad_cases = [
        (
            {"type": "group_ratio", "ratios": {"train": 1.0}, "group_regex": "^(a)"},
            "group_by",
        ),
        (
            {"type": "group_ratio", "ratios": {"train": 1.0}, "group_by": "bucket"},
            "group_by",
        ),
        (
            {
                "type": "group_ratio",
                "ratios": {"train": 1.0},
                "group_by": "filename",
                "group_regex": "(",
            },
            "正则",
        ),
        (
            {"type": "group_ratio", "ratios": {"train": 1.0}, "stratify": "label"},
            "stratify",
        ),
        (
            {"type": "source", "dir_map": {"train": "."}, "stratify": "class"},
            "未知字段",
        ),
    ]
    for index, (splits, expected) in enumerate(bad_cases):
        bad = dict(base)
        bad["splits"] = splits
        with pytest.raises(DatasetSpecError) as excinfo:
            load_v2_spec(write_yaml(tmp_path / f"bad_{index}.yaml", bad))
        assert expected in str(excinfo.value)
