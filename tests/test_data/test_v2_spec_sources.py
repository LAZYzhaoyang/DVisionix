# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 专项：严格版本/路径、folder/CSV/JSONL/YOLO 适配与三态关系。
"""Synthetic v2 tests (task-11): strict schema, sources and relations."""

from __future__ import annotations

import copy
import shutil

import pytest

from dvisionix.data.spec import load_spec
from dvisionix.data.spec.v2 import (
    audit_v2_dataset,
    build_v2_dataset,
    load_v2_spec,
)
from dvisionix.errors import AnnotationError, DatasetSpecError
from tests.test_data._v2_helpers import tree_hashes, write_image, write_jsonl, write_yaml

pytestmark = pytest.mark.unit


def _v1_payload(root: str = "data") -> dict:
    return {
        "version": 1,
        "data_type": "classification",
        "layout": "folder_per_class",
        "root": root,
        "classes": ["cat", "dog"],
    }


def _flat_payload(root: str = "data") -> dict:
    return {
        "version": 2,
        "name": "flat_demo",
        "root": root,
        "source": {"format": "folder", "layout": "flat"},
        "media": {"type": "image"},
        "semantics": {"annotations": []},
    }


def _write_flat_spec(tmp_path, payload: dict):
    return write_yaml(tmp_path / "dvx_dataset.yaml", payload)


def test_public_v2_loader_rejects_v1_and_accepts_v2(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "a.png")
    write_image(root / "dog" / "b.png")
    v1_path = write_yaml(tmp_path / "v1.yaml", _v1_payload())
    v2_path = _write_flat_spec(tmp_path, _flat_payload())

    # The single public loader only accepts version: 2; v1 is rejected in place
    # (no v1 reader, dispatch, fallback or migration).
    for loader in (load_spec, load_v2_spec):
        with pytest.raises(DatasetSpecError) as excinfo:
            loader(str(v1_path))
        assert "version" in str(excinfo.value)
        assert "v1" in str(excinfo.value)
    assert load_spec(str(v2_path)).name == "flat_demo"
    assert load_v2_spec(v2_path).name == "flat_demo"


@pytest.mark.parametrize(
    "version_value",
    [None, 1, 3, "2", True, 2.0],
)
def test_v2_rejects_missing_or_non_v2_version(tmp_path, version_value):
    payload = _flat_payload()
    if version_value is None:
        payload.pop("version")
    else:
        payload["version"] = version_value
    path = write_yaml(tmp_path / "dvx_dataset.yaml", payload)
    with pytest.raises(DatasetSpecError) as excinfo:
        load_v2_spec(path)
    assert "version" in str(excinfo.value)


@pytest.mark.parametrize(
    "legacy_key,legacy_value",
    [
        ("data_type", "classification"),
        ("layout", "folder_per_class"),
        ("parse", {}),
        ("seg_mode", "semantic"),
        ("ignore_index", 255),
    ],
)
def test_v2_rejects_mixed_v1_top_keys(tmp_path, legacy_key, legacy_value):
    payload = _flat_payload()
    payload[legacy_key] = legacy_value
    path = write_yaml(tmp_path / "dvx_dataset.yaml", payload)
    with pytest.raises(DatasetSpecError) as excinfo:
        load_v2_spec(path)
    assert legacy_key in str(excinfo.value)


def test_v2_rejects_unknown_and_unsupported_fields(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.png")
    base = _flat_payload()
    cases = [
        ("unknown_top", lambda p: p.__setitem__("mystery", 1)),
        ("video", lambda p: p["media"].__setitem__("type", "video")),
        (
            "labelme_without_options",
            lambda p: p["source"].update({"format": "labelme", "layout": "labelme"}),
        ),
        (
            "bad_folder_layout",
            lambda p: p["source"].__setitem__("layout", "unknown"),
        ),
        (
            "mask",
            lambda p: p["semantics"].__setitem__("annotations", ["mask"]),
        ),
        (
            "bad_relation",
            lambda p: p["semantics"].__setitem__("relations", ["unknown_pair"]),
        ),
        (
            "bad_field_type",
            lambda p: p.__setitem__("fields", {"x": {"type": "list"}}),
        ),
        (
            "identity_without_identity_config",
            lambda p: (p["semantics"].__setitem__("annotations", ["identity"]),),
        ),
        (
            "unknown_class_semantics_without_classes",
            lambda p: (
                p["source"].update({"layout": "per_class"}),
                p["semantics"].__setitem__("annotations", ["class"]),
            ),
        ),
    ]
    for name, mutate in cases:
        payload = copy.deepcopy(base)
        mutate(payload)
        path = write_yaml(tmp_path / f"{name}.yaml", payload)
        with pytest.raises(DatasetSpecError):
            load_v2_spec(path)


def test_v2_rejects_path_escape_and_symlinks(tmp_path):
    data = tmp_path / "data"
    write_image(data / "a.png")
    outside = tmp_path / "outside.png"
    write_image(outside)
    outside_manifest = tmp_path / "outside.jsonl"
    write_jsonl(outside_manifest, [{"sample_id": "a", "media": {"uri": "a.png"}}])

    spec_dir = tmp_path / "spec"
    spec_dir.mkdir()
    (spec_dir / "dvx_dataset.yaml").write_text(
        "version: 2\nname: x\nroot: ../data\n"
        "source: {format: jsonl, layout: manifest, manifest: ../outside.jsonl}\n"
        "media: {type: image}\nsemantics: {annotations: []}\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetSpecError):
        load_v2_spec(spec_dir / "dvx_dataset.yaml")

    (spec_dir / "link.jsonl").symlink_to(outside_manifest)
    write_yaml(
        spec_dir / "link.yaml",
        {
            "version": 2,
            "name": "link",
            "root": "../data",
            "source": {"format": "jsonl", "layout": "manifest", "manifest": "link.jsonl"},
            "media": {"type": "image"},
            "semantics": {"annotations": []},
        },
    )
    with pytest.raises(DatasetSpecError):
        load_v2_spec(spec_dir / "link.yaml")

    payload = _flat_payload(root="../data")
    payload["root"] = str(data)
    path = write_yaml(tmp_path / "abs.yaml", payload)
    with pytest.raises(DatasetSpecError):
        load_v2_spec(path)

    link_image = data / "link.png"
    link_image.symlink_to(outside)
    path = _write_flat_spec(tmp_path, _flat_payload())
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(path)
    assert "逃逸" in str(excinfo.value)

    link_image.unlink()
    write_jsonl(
        tmp_path / "escape.jsonl",
        [
            {"sample_id": "x", "media": {"uri": "../outside.png"}},
        ],
    )
    write_yaml(
        tmp_path / "escape.yaml",
        {
            "version": 2,
            "name": "escape",
            "root": "data",
            "source": {"format": "jsonl", "layout": "manifest", "manifest": "escape.jsonl"},
            "media": {"type": "image"},
            "semantics": {"annotations": []},
        },
    )
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(tmp_path / "escape.yaml")
    assert ".." in str(excinfo.value) or "逃逸" in str(excinfo.value)


def test_folder_per_class_and_flat_adaptation(tmp_path):
    root = tmp_path / "data"
    write_image(root / "zeta" / "a.png", size=(8, 6), color=(10, 20, 30))
    write_image(root / "alpha" / "b.jpg", size=(7, 5), color=(40, 50, 60))
    (root / "alpha" / "notes.txt").write_text("skip", encoding="utf-8")
    write_image(root / "alpha" / ".hidden.png")

    payload = {
        "version": 2,
        "name": "per_class",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "classes": ["zeta", "alpha"],
    }
    spec_path = write_yaml(tmp_path / "per_class.yaml", payload)
    dataset = build_v2_dataset(spec_path)
    assert dataset.sample_ids == ("alpha/b", "zeta/a")
    by_id = dataset.records_by_id()
    assert by_id["zeta/a"].class_id == 0
    assert by_id["alpha/b"].class_id == 1
    assert by_id["zeta/a"].media.width == 8
    assert by_id["zeta/a"].media.height == 6
    assert by_id["alpha/b"].media.uri == "alpha/b.jpg"
    assert dataset.report["source"]["counts"]["skipped_non_image_files"] == 1
    assert dataset.report["source"]["counts"]["skipped_hidden_entries"] == 1

    flat_root = tmp_path / "flat"
    write_image(flat_root / "sub" / "a.png")
    write_image(flat_root / "b.jpg")
    (flat_root / "README.txt").write_text("x", encoding="utf-8")
    flat_spec = write_yaml(
        tmp_path / "flat.yaml",
        {
            "version": 2,
            "name": "flat",
            "root": "flat",
            "source": {"format": "folder", "layout": "flat"},
            "media": {"type": "image"},
            "semantics": {"annotations": []},
        },
    )
    flat_dataset = build_v2_dataset(flat_spec)
    assert flat_dataset.sample_ids == ("b", "sub/a")
    assert all(record.class_id is None for record in flat_dataset.records)
    assert flat_dataset.records_by_id()["b"].annotations is None


def test_folder_per_class_rejects_duplicate_stem_and_ignores_unclassified_images(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "a.png")
    write_image(root / "cat" / "a.jpg")
    payload = {
        "version": 2,
        "name": "dup",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "classes": ["cat"],
    }
    path = write_yaml(tmp_path / "dup.yaml", payload)
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(path)
    assert "重复 sample_id" in str(excinfo.value)

    shutil.rmtree(root)
    write_image(root / "cat" / "ok.jpg")
    write_image(root / "loose.png")
    write_image(root / "junk" / "other.jpg")
    path = write_yaml(tmp_path / "loose.yaml", payload)
    dataset = build_v2_dataset(path)
    # v1 folder intent: root-loose and non-class images are ignored, valid
    # samples are preserved, and each ignored category is visible as KPI/diagnostic.
    assert dataset.sample_ids == ("cat/ok",)
    counts = dataset.report["source"]["counts"]
    assert counts["skipped_root_loose_images"] == 1
    assert counts["skipped_unclassified_images"] == 1
    codes = {item.code for item in dataset.warnings}
    assert {"folder_root_loose_images", "folder_unclassified_images"} <= codes

    # A dataset with ONLY unclassified images still fails as an empty dataset,
    # never as "success" with zero samples.
    shutil.rmtree(root)
    write_image(root / "loose.png")
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(path)
    assert "未产生任何样本" in str(excinfo.value)


def test_csv_minimal_and_declared_columns(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.png", size=(10, 8))
    write_image(root / "b.png", size=(9, 7))
    write_yaml(
        tmp_path / "dvx_dataset.yaml",
        {
            "version": 2,
            "name": "csv_min",
            "root": "data",
            "source": {"format": "csv", "layout": "table", "table": "records.csv"},
            "media": {"type": "image"},
            "semantics": {"annotations": []},
        },
    )
    (tmp_path / "records.csv").write_text(
        "sample_id,media_uri\nb,b.png\na,a.png\n", encoding="utf-8"
    )
    dataset = build_v2_dataset(tmp_path / "dvx_dataset.yaml")
    assert dataset.sample_ids == ("a", "b")
    assert all(record.class_id is None and record.identity is None for record in dataset.records)

    write_yaml(
        tmp_path / "rich.yaml",
        {
            "version": 2,
            "name": "csv_rich",
            "root": "data",
            "source": {"format": "csv", "layout": "table", "table": "rich.csv"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class", "identity"]},
            "classes": ["cat", "dog"],
            "identities": {"namespace": "animals"},
            "fields": {
                "view_index": {"type": "int", "min": 0, "max": 10},
                "side": {"type": "str", "enum": ["left", "right"]},
            },
        },
    )
    (tmp_path / "rich.csv").write_text(
        "sample_id,media_uri,class_name,identity_namespace,identity_id,view_index,side\n"
        "a,a.png,cat,animals,A,3,left\n"
        "b,b.png,dog,,,4,right\n",
        encoding="utf-8",
    )
    rich = build_v2_dataset(tmp_path / "rich.yaml")
    by_id = rich.records_by_id()
    assert by_id["a"].class_id == 0
    assert by_id["a"].identity is not None and by_id["a"].identity.id == "A"
    assert by_id["a"].attributes == {"side": "left", "view_index": 3}
    assert by_id["b"].identity is None
    assert by_id["b"].class_id == 1
    assert by_id["b"].attributes == {"side": "right", "view_index": 4}

    bad_cases = [
        ("unknown_col", "sample_id,media_uri,extra\na,a.png,x\n", "未知列"),
        ("dup_id", "sample_id,media_uri\na,a.png\na,b.png\n", "重复 sample_id"),
        ("missing_req", "sample_id\na\n", "最小列"),
    ]
    for name, text, expected in bad_cases:
        table = tmp_path / f"{name}.csv"
        table.write_text(text, encoding="utf-8")
        spec = write_yaml(
            tmp_path / f"{name}.yaml",
            {
                "version": 2,
                "name": name,
                "root": "data",
                "source": {"format": "csv", "layout": "table", "table": table.name},
                "media": {"type": "image"},
                "semantics": {"annotations": []},
            },
        )
        with pytest.raises(AnnotationError) as excinfo:
            build_v2_dataset(spec)
        assert expected in str(excinfo.value)

    bad_field = tmp_path / "bad_field.csv"
    bad_field.write_text(
        "sample_id,media_uri,class_name,identity_namespace,identity_id,view_index,side\n"
        "a,a.png,cat,animals,A,99,left\n",
        encoding="utf-8",
    )
    spec = write_yaml(
        tmp_path / "bad_field.yaml",
        {
            "version": 2,
            "name": "bad_field",
            "root": "data",
            "source": {"format": "csv", "layout": "table", "table": "bad_field.csv"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class", "identity"]},
            "classes": ["cat", "dog"],
            "identities": {"namespace": "animals"},
            "fields": {
                "view_index": {"type": "int", "min": 0, "max": 10},
                "side": {"type": "str", "enum": ["left", "right"]},
            },
        },
    )
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec)
    assert "大于最大值" in str(excinfo.value)


def test_jsonl_manifest_fields_groups_and_box_annotations(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.png", size=(10, 8))
    write_image(root / "b.png", size=(10, 8), color=(0, 255, 0))
    rows = [
        {
            "sample_id": "a",
            "media": {"uri": "a.png"},
            "identity": {"namespace": "ns", "id": "obj1"},
            "groups": ["g2", "g1"],
            "class": 0,
            "attributes": {"view_index": 1, "side": "left"},
            "annotations": [{"type": "box", "class": 1, "box": [1, 2, 5, 6]}],
        },
        {
            "sample_id": "b",
            "media": {"uri": "b.png", "width": 10, "height": 8},
            "identity": {"namespace": "ns", "id": "obj2"},
            "annotations": [],
        },
    ]
    write_jsonl(tmp_path / "records.jsonl", rows)
    spec_path = write_yaml(
        tmp_path / "dvx_dataset.yaml",
        {
            "version": 2,
            "name": "jsonl_boxes",
            "root": "data",
            "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["identity", "class", "box"]},
            "classes": ["cat", "dog"],
            "identities": {"namespace": "ns"},
            "fields": {
                "view_index": {"type": "int", "min": 0, "max": 10},
                "side": {"type": "str", "enum": ["left", "right"]},
            },
        },
    )
    dataset = build_v2_dataset(spec_path)
    by_id = dataset.records_by_id()
    assert by_id["a"].groups == ("g1", "g2")
    assert by_id["a"].identity.id == "obj1"
    assert by_id["a"].class_id == 0
    assert by_id["a"].attributes == {"side": "left", "view_index": 1}
    assert by_id["a"].annotations is not None and len(by_id["a"].annotations) == 1
    assert by_id["a"].annotations[0].xyxy == (1.0, 2.0, 5.0, 6.0)
    assert by_id["b"].annotations == ()
    assert by_id["b"].class_id is None

    source_hash_before = tree_hashes(root)
    audit = audit_v2_dataset(spec_path)
    assert audit.ok is True and audit.errors == ()
    assert audit.report["counts"]["record_class_counts"] == {"cat": 1}
    assert audit.report["counts"]["box_class_counts"] == {"dog": 1}
    assert tree_hashes(root) == source_hash_before


def test_jsonl_invalid_records_are_visible(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.png", size=(10, 8))
    base_spec = {
        "version": 2,
        "name": "bad_jsonl",
        "root": "data",
        "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["identity", "class", "box"]},
        "classes": ["cat", "dog"],
        "identities": {"namespace": "ns"},
        "fields": {"view_index": {"type": "int", "min": 0, "max": 10}},
    }
    good_row = {
        "sample_id": "a",
        "media": {"uri": "a.png"},
        "identity": {"namespace": "ns", "id": "obj1"},
        "class": 0,
        "annotations": [{"type": "box", "class": 0, "box": [1, 1, 5, 5]}],
        "attributes": {"view_index": 1},
    }
    cases = [
        ("unknown_key", {**good_row, "mystery": 1}),
        ("unknown_attribute", {**good_row, "attributes": {"mystery": 1}}),
        ("bad_attribute_range", {**good_row, "attributes": {"view_index": 99}}),
        ("bad_identity_namespace", {**good_row, "identity": {"namespace": "other", "id": "x"}}),
        ("missing_box_list", {k: v for k, v in good_row.items() if k != "annotations"}),
        ("bad_box_type", {**good_row, "annotations": [{"type": "polygon", "class": 0}]}),
        (
            "bad_box_bounds",
            {**good_row, "annotations": [{"type": "box", "class": 0, "box": [1, 1, 99, 5]}]},
        ),
    ]
    for name, row in cases:
        write_jsonl(tmp_path / "records.jsonl", [row])
        path = write_yaml(tmp_path / f"{name}.yaml", base_spec)
        with pytest.raises(AnnotationError):
            build_v2_dataset(path)

    write_jsonl(
        tmp_path / "records.jsonl",
        [good_row, {**good_row, "sample_id": "a"}],
    )
    path = write_yaml(tmp_path / "dup.yaml", base_spec)
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(path)
    assert "重复 sample_id" in str(excinfo.value)


def _yolo_spec(
    tmp_path,
    *,
    class_map: dict,
    semantics: list[str] | None = None,
    classes: list[str] | None = None,
) -> object:
    payload = {
        "version": 2,
        "name": "yolo_demo",
        "root": "data",
        "source": {
            "format": "yolo",
            "layout": "split_dirs",
            "images": "images",
            "labels": "labels",
            "class_map": class_map,
        },
        "media": {"type": "image"},
        "semantics": {"annotations": semantics or ["box"]},
        "classes": classes or ["test_a", "test_b"],
        "splits": {"type": "source"},
    }
    return write_yaml(tmp_path / "dvx_dataset.yaml", payload)


def _write_yolo_base(tmp_path):
    root = tmp_path / "data"
    write_image(root / "images" / "train" / "one.jpg", size=(8, 6))
    write_image(root / "images" / "train" / "empty.jpg", size=(8, 6), color=(0, 255, 0))
    write_image(root / "images" / "val" / "two.jpg", size=(8, 6), color=(0, 0, 255))
    labels = root / "labels" / "train"
    labels.mkdir(parents=True)
    (labels / "one.txt").write_text("0 0.5 0.5 0.5 0.5\n7 0.25 0.25 0.25 0.25\n", encoding="utf-8")
    (labels / "empty.txt").write_text("", encoding="utf-8")
    val_labels = root / "labels" / "val"
    val_labels.mkdir(parents=True)
    (val_labels / "two.txt").write_text("7 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    return root


def test_yolo_boxes_empty_labels_and_source_splits(tmp_path):
    _write_yolo_base(tmp_path)
    spec_path = _yolo_spec(tmp_path, class_map={0: "test_a", 7: "test_b"})
    dataset = build_v2_dataset(spec_path)
    assert dataset.sample_ids == ("train/empty", "train/one", "val/two")
    assert dataset.available_splits == ("train", "val")
    assert dataset.splits == {
        "train": ("train/empty", "train/one"),
        "val": ("val/two",),
    }
    one = dataset.records_by_id()["train/one"]
    assert [box.class_id for box in one.annotations] == [0, 1]
    assert one.annotations[0].xyxy == pytest.approx((2.0, 1.5, 6.0, 4.5))
    assert dataset.records_by_id()["train/empty"].annotations == ()
    counts = dataset.report["source"]["counts"]
    assert counts["boxes"] == 3
    assert counts["empty_label_files"] == 1
    assert counts["splits"] == {"train": 2, "val": 1}
    split_report = dataset.report["splits"]
    assert split_report["version"] == 2
    assert split_report["seed"] is None
    assert split_report["isolate"] == {
        "identity": True,
        "group": True,
        "media_hash": False,
    }
    assert split_report["source_fingerprint"] == dataset.fingerprints.source
    assert split_report["partition_fingerprint"] == dataset.fingerprints.splits
    assert dataset.split_manifest is not None
    assert split_report["manifest"] == dataset.split_manifest.to_dict()

    orphan = tmp_path / "data" / "labels" / "train" / "orphan.txt"
    orphan.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    dataset = build_v2_dataset(spec_path)
    assert any(item.code == "orphan_label_file" for item in dataset.warnings)


@pytest.mark.parametrize(
    "label_text,expected",
    [
        ("0 0.5 0.5 0.5 0.5 0.1\n", "5 列"),
        ("0 0.5 0.5 0.5\n", "5 列"),
        ("x 0.5 0.5 0.5 0.5\n", "类别"),
        ("99 0.5 0.5 0.5 0.5\n", "class_map"),
        ("0 x 0.5 0.5 0.5\n", "非数字"),
        ("0 0.5 0.5 0.0 0.5\n", "宽/高"),
        ("0 1.2 0.5 0.2 0.2\n", "归一化"),
        ("0 0.9 0.5 0.4 0.4\n", "越界"),
    ],
)
def test_yolo_rejects_bad_label_rows(tmp_path, label_text, expected):
    _write_yolo_base(tmp_path)
    (tmp_path / "data" / "labels" / "train" / "one.txt").write_text(label_text, encoding="utf-8")
    spec_path = _yolo_spec(tmp_path, class_map={0: "test_a", 7: "test_b"})
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec_path)
    assert expected in str(excinfo.value)


def test_yolo_missing_label_file_is_not_an_empty_negative(tmp_path):
    _write_yolo_base(tmp_path)
    (tmp_path / "data" / "labels" / "train" / "empty.txt").unlink()
    spec_path = _yolo_spec(tmp_path, class_map={0: "test_a", 7: "test_b"})
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec_path)
    assert "缺少 YOLO 标签" in str(excinfo.value)

    bad_spec = _yolo_spec(tmp_path, class_map={0: "unknown_class"})
    with pytest.raises(DatasetSpecError):
        build_v2_dataset(bad_spec)


def _relations_dataset(tmp_path, relation_lines: list[str], **spec_extra):
    root = tmp_path / "data"
    write_image(root / "a.png")
    write_image(root / "b.png", color=(0, 255, 0))
    write_image(root / "c.png", color=(0, 0, 255))
    rows = [
        {
            "sample_id": sid,
            "media": {"uri": f"{sid}.png"},
            "identity": {"namespace": "ns", "id": sid},
        }
        for sid in ("a", "b", "c")
    ]
    write_jsonl(tmp_path / "records.jsonl", rows)
    (tmp_path / "relations.jsonl").write_text("".join(relation_lines), encoding="utf-8")
    payload = {
        "version": 2,
        "name": "relations",
        "root": "data",
        "source": {
            "format": "jsonl",
            "layout": "manifest",
            "manifest": "records.jsonl",
            "relations": "relations.jsonl",
        },
        "media": {"type": "image"},
        "semantics": {
            "annotations": ["identity"],
            "relations": ["positive_pair", "negative_pair", "ignore_pair"],
        },
        "identities": {"namespace": "ns"},
    }
    payload.update(spec_extra)
    return write_yaml(tmp_path / "dvx_dataset.yaml", payload)


def test_relation_tristate_valid_and_sorted(tmp_path):
    spec_path = _relations_dataset(
        tmp_path,
        [
            '{"type":"positive_pair","left":"b","right":"a"}\n',
            '{"type":"negative_pair","left":"a","right":"c"}\n',
            '{"type":"ignore_pair","left":"c","right":"b"}\n',
        ],
    )
    dataset = build_v2_dataset(spec_path)
    assert [(r.kind, r.left, r.right) for r in dataset.relations] == [
        ("positive_pair", "a", "b"),
        ("negative_pair", "a", "c"),
        ("ignore_pair", "b", "c"),
    ]
    assert dataset.report["counts"]["relations"] == 3


@pytest.mark.parametrize(
    "lines,expected",
    [
        (['{"type":"positive_pair","left":"a","right":"ghost"}\n'], "悬空"),
        (
            [
                '{"type":"positive_pair","left":"a","right":"b"}\n',
                '{"type":"positive_pair","left":"b","right":"a"}\n',
            ],
            "重复",
        ),
        (
            [
                '{"type":"positive_pair","left":"a","right":"b"}\n',
                '{"type":"negative_pair","left":"b","right":"a"}\n',
            ],
            "冲突",
        ),
        (['{"type":"positive_pair","left":"a","right":"a"}\n'], "同一 sample_id"),
        (['{"type":"positive_pair","left":"a","right":"b","extra":1}\n'], "未知字段"),
        (['{"type":"unknown_pair","left":"a","right":"b"}\n'], "非法"),
    ],
)
def test_relation_conflicts_dangling_and_unknown(tmp_path, lines, expected):
    spec_path = _relations_dataset(tmp_path, lines)
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec_path)
    assert expected in str(excinfo.value)


def test_audit_reports_errors_without_raising(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.png")
    (root / "a.png").write_bytes(b"not an image")
    spec_path = write_yaml(tmp_path / "dvx_dataset.yaml", _flat_payload())
    report = audit_v2_dataset(spec_path)
    assert report.ok is False
    assert len(report.errors) == 1
    assert report.errors[0].code == "annotation_error"
    assert "无法解析图像" in report.errors[0].message
