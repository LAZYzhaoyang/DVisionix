# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-D task-12 阶段 A：folder 路由多任务、任务内类表、CSV/JSONL 与训练属性。
"""Synthetic v2 routed multi-task tests (task-12 phase A, v2-only)."""

from __future__ import annotations

import json

import pytest
import yaml

from dvisionix.data.spec.v2 import (
    V2DatasetView,
    build_v2_dataset,
    convert_v2_dataset,
    load_v2_spec,
)
from dvisionix.errors import AnnotationError, DatasetSpecError, TaskDataMismatchError
from dvisionix.training import (
    ClassificationTask,
    DetectionTask,
    MultiTaskClassificationTask,
)
from dvisionix.training.contract import check_batch_fields, check_task_data
from tests.test_data._v2_helpers import tree_hashes, write_image, write_jsonl, write_yaml

pytestmark = pytest.mark.unit

TASKS = [
    {"name": "licence", "path": "licence", "classes": ["a", "b"]},
    {"name": "logo", "path": "logo", "classes": ["a", "b", "c"]},
]


def _write_multi_task_tree(tmp_path):
    root = tmp_path / "data"
    for task, classes in (("licence", ["a", "b"]), ("logo", ["a", "b", "c"])):
        for class_index, class_name in enumerate(classes):
            for index in range(2):
                write_image(
                    root / task / class_name / f"{class_name}_{index}.jpg",
                    color=(len(task) * 20 + class_index * 30 + index, 30, 40),
                )
    return root


def _mt_spec(tmp_path, *, name="mt.yaml"):
    payload = {
        "version": 2,
        "name": "mt",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "tasks": TASKS,
        "splits": {
            "type": "group_ratio",
            "ratios": {"train": 0.5, "val": 0.5},
            "seed": 42,
        },
    }
    return write_yaml(tmp_path / name, payload)


def test_folder_tasks_route_labels_and_training_attributes(tmp_path):
    root = _write_multi_task_tree(tmp_path)
    before = tree_hashes(root)
    spec = _mt_spec(tmp_path)
    dataset = build_v2_dataset(spec)
    assert dataset.data_type == "multi_task_classification"
    assert dataset.task_names == ("licence", "logo")
    assert dataset.task_num_classes == {"licence": 2, "logo": 3}
    assert dataset.classes == ()
    assert tree_hashes(root) == before
    by_id = dataset.records_by_id()
    assert by_id["licence/a/a_0"].task == "licence"
    assert by_id["licence/a/a_0"].class_id == 0
    assert by_id["licence/b/b_1"].class_id == 1
    assert by_id["logo/c/c_0"].class_id == 2
    counts = dataset.report["source"]["counts"]
    assert counts["task_counts"] == {"licence": 4, "logo": 6}
    assert counts["class_counts"] == {
        "licence:a": 2,
        "licence:b": 2,
        "logo:a": 2,
        "logo:b": 2,
        "logo:c": 2,
    }
    assert dataset.report["parameters"]["tasks"] == TASKS

    for task in (None, "licence", "logo"):
        view = V2DatasetView(spec, split="train", task=task)
        assert view.data_type == "multi_task_classification"
        assert view.classes is None and view.num_classes is None
        assert view.task_names == ["licence", "logo"]
        assert view.task_num_classes == {"licence": 2, "logo": 3}
        if task is not None:
            assert {record.task for record in view.records} == {task}
        sample = view[0]
        assert sample["task"] in {"licence", "logo"}
        assert isinstance(sample["label"], int)
        check_task_data(MultiTaskClassificationTask(num_classes={"licence": 2, "logo": 3}), view)
        check_batch_fields(
            MultiTaskClassificationTask(num_classes={"licence": 2, "logo": 3}), sample
        )
    assert view.sample_ids == tuple(record.sample_id for record in view.records)


def test_folder_recursive_false_scans_one_class_level(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "x.jpg")
    write_image(root / "cat" / "sub" / "y.jpg")
    write_image(root / "dog" / "z.jpg")
    payload = {
        "version": 2,
        "name": "cls",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class", "recursive": False},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "classes": ["cat", "dog"],
        "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 1},
    }
    nonrecursive = build_v2_dataset(write_yaml(tmp_path / "nonrecursive.yaml", payload))
    assert nonrecursive.sample_ids == ("cat/x", "dog/z")
    payload["source"]["recursive"] = True
    recursive = build_v2_dataset(write_yaml(tmp_path / "recursive.yaml", payload))
    assert recursive.sample_ids == ("cat/sub/y", "cat/x", "dog/z")


def test_tasks_view_matches_task_contracts_and_rejects_mismatch(tmp_path):
    _write_multi_task_tree(tmp_path)
    spec = _mt_spec(tmp_path)
    view = V2DatasetView(spec, split="train")
    with pytest.raises(TaskDataMismatchError):
        check_task_data(ClassificationTask(num_classes=2), view)
    assert view.ignore_index == 255
    cls_root = tmp_path / "clsdata"
    for class_name in ("x", "y"):
        for index in range(2):
            write_image(cls_root / class_name / f"{class_name}_{index}.jpg")
    cls_spec = write_yaml(
        tmp_path / "cls.yaml",
        {
            "version": 2,
            "name": "cls",
            "root": "clsdata",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "classes": ["x", "y"],
            "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 1},
        },
    )
    cls_view = V2DatasetView(cls_spec, split="train")
    assert cls_view.data_type == "classification"
    with pytest.raises(TaskDataMismatchError):
        # folder per_class with a single class table is classification, not detection
        check_task_data(DetectionTask(num_classes=2), cls_view)


def test_tasks_schema_mutual_exclusion_and_source_rules(tmp_path):
    _write_multi_task_tree(tmp_path)
    base = {
        "version": 2,
        "name": "mt",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "tasks": TASKS,
    }
    cases = [
        ("both_classes", lambda p: p.__setitem__("classes", ["x"])),
        ("empty_tasks", lambda p: p.__setitem__("tasks", [])),
        ("flat_layout", lambda p: p["source"].__setitem__("layout", "flat")),
        (
            "yolo_source",
            lambda p: (
                p.__setitem__(
                    "source",
                    {
                        "format": "yolo",
                        "layout": "split_dirs",
                        "images": "images",
                        "labels": "labels",
                        "class_map": {0: "a"},
                    },
                ),
                p.__setitem__("semantics", {"annotations": ["box"]}),
                p.__setitem__("splits", {"type": "source"}),
                p.__setitem__("classes", ["a"]),
            ),
        ),
        ("duplicate_task", lambda p: p["tasks"].append(dict(TASKS[0]))),
        ("empty_task_classes", lambda p: p["tasks"][0].__setitem__("classes", [])),
        ("absolute_task_path", lambda p: p["tasks"][0].__setitem__("path", "/abs")),
        (
            "task_without_class_semantics",
            lambda p: p["semantics"].__setitem__("annotations", []),
        ),
    ]
    for name, mutate in cases:
        payload = json.loads(json.dumps(base))
        mutate(payload)
        spec = write_yaml(tmp_path / f"{name}.yaml", payload)
        with pytest.raises(DatasetSpecError):
            load_v2_spec(spec)

    # folder flat + tasks was mutated above only in a copy; ensure the real
    # base still loads when the task tree exists.
    spec = write_yaml(tmp_path / "ok.yaml", json.loads(json.dumps(base)))
    assert [task.name for task in load_v2_spec(spec).tasks] == ["licence", "logo"]
    assert build_v2_dataset(spec).task_names == ("licence", "logo")

    missing = {
        **base,
        "root": "missing_root",
    }
    (tmp_path / "missing_root" / "licence").mkdir(parents=True)
    missing["tasks"] = [dict(TASKS[0], path="licence"), dict(TASKS[1], path="nope")]
    missing_spec = write_yaml(tmp_path / "missing_dir.yaml", missing)
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(missing_spec)
    assert "任务类别根目录" in str(excinfo.value)


def test_tasks_csv_and_jsonl_sources_map_per_task_classes(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for index, name in enumerate(("a", "b", "c", "d")):
        write_image(root / f"{name}.jpg", color=(index * 40, 10, 20))
    write_csv = tmp_path / "table.csv"
    write_csv.write_text(
        "sample_id,media_uri,task,class_name\n"
        "s1,a.jpg,licence,a\n"
        "s2,b.jpg,licence,b\n"
        "s3,c.jpg,logo,b\n"
        "s4,d.jpg,logo,c\n"
        "s5,a.jpg,logo,a\n",
        encoding="utf-8",
    )
    tasks = [
        {"name": "licence", "path": "licence", "classes": ["a", "b"]},
        {"name": "logo", "path": "logo", "classes": ["a", "b", "c"]},
    ]
    csv_spec = write_yaml(
        tmp_path / "csv.yaml",
        {
            "version": 2,
            "name": "mt_csv",
            "root": "data",
            "source": {"format": "csv", "layout": "table", "table": "table.csv"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "tasks": tasks,
            "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 1},
        },
    )
    dataset = build_v2_dataset(csv_spec)
    by_id = dataset.records_by_id()
    assert {sid: (by_id[sid].task, by_id[sid].class_id) for sid in by_id} == {
        "s1": ("licence", 0),
        "s2": ("licence", 1),
        "s3": ("logo", 1),
        "s4": ("logo", 2),
        "s5": ("logo", 0),
    }

    write_jsonl(
        tmp_path / "records.jsonl",
        [
            {"sample_id": "s1", "media": {"uri": "a.jpg"}, "task": "licence", "class": 1},
            {"sample_id": "s2", "media": {"uri": "b.jpg"}, "task": "logo", "class": 2},
            {"sample_id": "s3", "media": {"uri": "c.jpg"}, "task": "logo", "class": 1},
        ],
    )
    jsonl_spec = write_yaml(
        tmp_path / "jsonl.yaml",
        {
            "version": 2,
            "name": "mt_jsonl",
            "root": "data",
            "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "tasks": tasks,
        },
    )
    jsonl = build_v2_dataset(jsonl_spec)
    assert [(r.sample_id, r.task, r.class_id) for r in jsonl.records] == [
        ("s1", "licence", 1),
        ("s2", "logo", 2),
        ("s3", "logo", 1),
    ]
    assert jsonl.fingerprints.source != dataset.fingerprints.source

    # JSONL task/level validation errors are visible.
    bad_cases = [
        ([{"sample_id": "s1", "media": {"uri": "a.jpg"}, "class": 0}], "task"),
        (
            [{"sample_id": "s1", "media": {"uri": "a.jpg"}, "task": "nope", "class": 0}],
            "未知任务",
        ),
        (
            [{"sample_id": "s1", "media": {"uri": "a.jpg"}, "task": "licence", "class": 2}],
            "越界",
        ),
        (
            [{"sample_id": "s1", "media": {"uri": "a.jpg"}, "task": "licence"}],
            "缺少",
        ),
    ]
    for index, (rows, expected) in enumerate(bad_cases):
        write_jsonl(tmp_path / "records.jsonl", rows)
        with pytest.raises(AnnotationError) as excinfo:
            build_v2_dataset(jsonl_spec)
        assert expected in str(excinfo.value), (index, str(excinfo.value))


def test_tasks_writer_round_trip_and_fingerprint(tmp_path):
    _write_multi_task_tree(tmp_path)
    spec = _mt_spec(tmp_path)
    direct = build_v2_dataset(spec)
    copy = convert_v2_dataset(spec, tmp_path / "out_copy", mode="copy")
    reference = convert_v2_dataset(spec, tmp_path / "out_ref", mode="reference")
    assert direct.fingerprints == copy.fingerprints == reference.fingerprints
    for result in (copy, reference):
        reloaded = build_v2_dataset(result.spec_path)
        assert reloaded.fingerprints == direct.fingerprints
        assert reloaded.task_names == ("licence", "logo")
        assert reloaded.task_num_classes == {"licence": 2, "logo": 3}
        assert [record.to_dict() for record in reloaded.records] == [
            record.to_dict() for record in direct.records
        ]
        view = V2DatasetView(result.spec_path, split="train", task="logo")
        assert {record.task for record in view.records} == {"logo"}
    out_spec = yaml.safe_load(
        (tmp_path / "out_copy" / "dvx_dataset.yaml").read_text(encoding="utf-8")
    )
    assert out_spec["tasks"] == TASKS
    assert "classes" not in out_spec

    # Task table content is bound to the logical source fingerprint; a task
    # path-only change on a JSONL-routed dataset is layout metadata and stays out.
    rows = [
        {"sample_id": "s1", "media": {"uri": "a.jpg"}, "task": "licence", "class": 1},
        {"sample_id": "s2", "media": {"uri": "b.jpg"}, "task": "logo", "class": 2},
    ]
    write_jsonl(tmp_path / "records.jsonl", rows)
    flat_media = tmp_path / "flatdata"
    write_image(flat_media / "a.jpg")
    write_image(flat_media / "b.jpg")
    payload = {
        "version": 2,
        "name": "mt_jsonl",
        "root": "flatdata",
        "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "tasks": [
            {"name": "licence", "path": "licence", "classes": ["a", "b"]},
            {"name": "logo", "path": "logo", "classes": ["a", "b", "c"]},
        ],
    }
    first = build_v2_dataset(write_yaml(tmp_path / "first.yaml", payload))
    changed_classes = json.loads(json.dumps(payload))
    changed_classes["tasks"][1]["classes"] = ["a", "c", "b"]
    second = build_v2_dataset(write_yaml(tmp_path / "second.yaml", changed_classes))
    assert first.fingerprints.source != second.fingerprints.source
    changed_path = json.loads(json.dumps(payload))
    changed_path["tasks"][1]["path"] = "other-logo"
    third = build_v2_dataset(write_yaml(tmp_path / "third.yaml", changed_path))
    assert third.fingerprints.source == first.fingerprints.source
