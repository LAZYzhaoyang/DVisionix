# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-D v2 公开视图：folder KPI、源原生 meta 分组、refs/split_result（切换后）。
"""Parity tests for legacy-valid inputs and the public v2 view API.

Post-switch version: no v1 reader is imported; expected results are checked
directly against the v2 public API (``load_spec``/``DVXDataset``).
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from dvisionix.data import DVXDataset, load_spec
from dvisionix.data.spec import (
    IsolationPolicy,
    PartitionManifest,
    SampleRef,
    generate_partition_manifest,
)
from dvisionix.data.spec.v2 import convert_v2_dataset
from dvisionix.data.spec.v2.splits import _group_keys_for
from dvisionix.errors import AnnotationError, DatasetSpecError, SplitError
from tests.test_data._v2_helpers import tree_hashes, write_image, write_jsonl, write_yaml

pytestmark = pytest.mark.unit


def _write_labelme(path, shapes, *, width=16, height=12):
    path.with_suffix(".json").write_text(
        json.dumps(
            {"imageWidth": width, "imageHeight": height, "shapes": shapes},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _rect(label, x1, y1, x2, y2, **extra):
    shape = {"label": label, "shape_type": "rectangle", "points": [[x1, y1], [x2, y2]]}
    shape.update(extra)
    return shape


def _poly(label, points):
    return {"label": label, "shape_type": "polygon", "points": points}


def _v2_classification_spec(tmp_path, *, splits=None, name="v2.yaml"):
    payload = {
        "version": 2,
        "name": "cls",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "classes": ["cat", "dog"],
    }
    if splits is not None:
        payload["splits"] = splits
    return write_yaml(tmp_path / name, payload)


# ---------------------------------------------------------------------------
# folder loose/non-class images: ignored like v1, visible as KPI/diagnostics
# ---------------------------------------------------------------------------


def test_folder_loose_and_nonclass_images_ignored_with_kpi_single(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "a.jpg")
    write_image(root / "cat" / "sub" / "nested.jpg")
    write_image(root / "dog" / "b.jpg")
    write_image(root / "loose.jpg")
    write_image(root / "junk" / "c.jpg")
    write_image(root / "train_data" / "train" / "d.jpg")
    write_image(root / "train_data" / "cat" / "e.jpg")
    spec = _v2_classification_spec(
        tmp_path,
        splits={"type": "group_ratio", "ratios": {"train": 0.5, "val": 0.5}, "seed": 42},
    )
    dataset = DVXDataset(spec, split="train")
    assert dataset.canonical.sample_ids == (
        "cat/a",
        "cat/sub/nested",
        "dog/b",
        "train_data/cat/e",
    )
    assert "loose" not in dataset.canonical.sample_ids
    assert "junk/c" not in dataset.canonical.sample_ids
    assert "train_data/train/d" not in dataset.canonical.sample_ids
    counts = dataset.canonical.report["source"]["counts"]
    assert counts["skipped_root_loose_images"] == 1
    assert counts["skipped_unclassified_images"] == 2
    quality = dataset.canonical.report["quality"]
    assert quality["ignored_root_loose_images"] == 1
    assert quality["ignored_unclassified_images"] == 2
    codes = {item.code for item in dataset.canonical.warnings}
    assert {"folder_root_loose_images", "folder_unclassified_images"} <= codes
    assert dataset.canonical.native_meta == {
        "cat/a": {"class_name": "cat"},
        "cat/sub/nested": {"class_name": "cat"},
        "dog/b": {"class_name": "dog"},
        "train_data/cat/e": {"class_name": "cat"},
    }
    # truly invalid input remains strict: duplicate stems inside a class dir
    write_image(root / "cat" / "a.png")
    with pytest.raises(AnnotationError):
        load_spec(spec) and DVXDataset(spec, split="train")


def test_folder_tasks_root_loose_and_unclassified_kpi(tmp_path):
    root = tmp_path / "data"
    write_image(root / "licence" / "a" / "ok.jpg")
    write_image(root / "licence" / "a" / "ok2.jpg")
    write_image(root / "licence" / "loose.jpg")
    write_image(root / "licence" / "bad" / "x.jpg")
    write_image(root / "logo" / "b" / "ok.jpg")
    write_image(root / "logo" / "b" / "ok2.jpg")
    write_image(root / "stray.jpg")
    write_image(root / "other" / "stray2.jpg")
    tasks = [
        {"name": "licence", "path": "licence", "classes": ["a", "b"]},
        {"name": "logo", "path": "logo", "classes": ["a", "b"]},
    ]
    spec = write_yaml(
        tmp_path / "v2.yaml",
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
    dataset = DVXDataset(spec, split="train").canonical
    assert list(dataset.sample_ids) == [
        "licence/a/ok",
        "licence/a/ok2",
        "logo/b/ok",
        "logo/b/ok2",
    ]
    counts = dataset.report["source"]["counts"]
    assert counts["skipped_root_loose_images"] == 2
    assert counts["skipped_unclassified_images"] == 2
    assert counts["skipped_unclassified_images_by_task"] == {"licence": 2, "logo": 0}
    quality = dataset.report["quality"]
    assert quality["ignored_root_loose_images"] == 2
    assert quality["ignored_unclassified_images_by_task"] == {"licence": 2, "logo": 0}
    assert dataset.native_meta == {
        "licence/a/ok": {"class_name": "a"},
        "licence/a/ok2": {"class_name": "a"},
        "logo/b/ok": {"class_name": "b"},
        "logo/b/ok2": {"class_name": "b"},
    }


# ---------------------------------------------------------------------------
# group_by=meta: source-native metadata, attributes fallback and conflicts
# ---------------------------------------------------------------------------


def test_group_by_meta_class_name_groups_and_three_way(tmp_path):
    root = tmp_path / "data"
    for class_index, class_name in enumerate(("cat", "dog")):
        for index in range(3):
            write_image(
                root / class_name / f"{class_name}_{index}.jpg",
                color=(class_index * 80 + index, 20, 30),
            )
    spec = _v2_classification_spec(
        tmp_path,
        splits={
            "type": "group_ratio",
            "ratios": {"train": 0.67, "val": 0.33},
            "seed": 42,
            "stratify": "none",
            "group_by": "meta",
            "group_regex": "class_name",
        },
    )
    direct = DVXDataset(spec, split="train").canonical
    groups = direct.report["splits"]["groups"]
    assert groups["mode"] == "meta"
    assert groups["groups"] == 2 and groups["cross_split"] == 0
    assert groups["per_split"] == {"train": 1, "val": 1}
    # classes are kept whole: dog train, cat val (seed 42 deterministic)
    assert all(sample_id.startswith("dog/") for sample_id in direct.splits["train"])
    assert all(sample_id.startswith("cat/") for sample_id in direct.splits["val"])
    assert DVXDataset(spec, split="train").canonical.splits == direct.splits

    before = tree_hashes(root)
    reference = convert_v2_dataset(spec, tmp_path / "out_ref", mode="reference")
    copy = convert_v2_dataset(spec, tmp_path / "out_copy", mode="copy")
    assert tree_hashes(root) == before
    assert direct.fingerprints == reference.fingerprints == copy.fingerprints
    for result in (reference, copy):
        reloaded = DVXDataset(result.spec_path, split="train").canonical
        assert {k: sorted(v) for k, v in reloaded.splits.items()} == {
            k: sorted(v) for k, v in direct.splits.items()
        }
        assert reloaded.native_meta == {}
        manifest = json.loads(
            (
                tmp_path / ("out_ref" if result.mode == "reference" else "out_copy") / "splits.json"
            ).read_text(encoding="utf-8")
        )
        assert manifest["partition_fingerprint"] == direct.fingerprints.splits
        assert manifest["source_fingerprint"] == direct.fingerprints.source


def test_group_by_meta_labelme_diagnostics_and_invalid(tmp_path):
    root = tmp_path / "data"
    fixtures = {
        "A": [_rect("cat", 1, 1, 8, 8), _poly("cat", [[1, 1], [4, 1], [4, 4]])],
        "B": [_rect("cat", 2, 2, 9, 9)],
        "C": [_rect("cat", 2, 2, 9, 9), _poly("dog", [[1, 1], [4, 1], [4, 4]])],
        "D": [_rect("cat", 2, 2, 9, 9)],
        "E": [_rect("dog", 2, 2, 9, 9)],
        "F": [
            _rect("dog", 2, 2, 9, 9),
            _rect("dog", 3, 3, 8, 8),
            _poly("dog", [[1, 1], [4, 1], [4, 4]]),
        ],
    }
    for index, (name, shapes) in enumerate(fixtures.items()):
        path = root / f"{name}.jpg"
        write_image(path, size=(16, 12), color=(index * 30, 10, 20))
        _write_labelme(path, shapes)
    payload = {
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
            "group_by": "meta",
            "group_regex": "skipped_shapes",
        },
    }
    spec = write_yaml(tmp_path / "v2.yaml", payload)
    direct = DVXDataset(spec, split="train").canonical
    assert sorted(meta["skipped_shapes"] for meta in direct.native_meta.values()) == [
        0,
        0,
        0,
        1,
        1,
        1,
    ]
    assert direct.report["splits"]["groups"]["groups"] == 2
    assert direct.report["splits"]["groups"]["cross_split"] == 0
    # groups {A,C,F} and {B,D,E} stay whole across splits
    by_group = {"A": "1", "C": "1", "F": "1", "B": "0", "D": "0", "E": "0"}
    for split, ids in direct.splits.items():
        for sample_id in ids:
            assert by_group[sample_id] in {"0", "1"}
    assert set(direct.splits["train"]) in (
        {"A", "C", "F"},
        {"B", "D", "E"},
    ) or set(
        direct.splits["val"]
    ) in ({"A", "C", "F"}, {"B", "D", "E"})
    assert len(direct.splits["train"]) == 3 and len(direct.splits["val"]) == 3

    # invalid native value: image_size_mismatch is None/dict
    bad = json.loads(json.dumps(payload))
    bad["splits"]["group_regex"] = "image_size_mismatch"
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(write_yaml(tmp_path / "bad_native.yaml", bad), split="train")
    assert "不能作为 group 键" in str(excinfo.value)
    # missing native/fields key
    bad["splits"]["group_regex"] = "session"
    with pytest.raises(DatasetSpecError) as excinfo:
        load_spec(str(write_yaml(tmp_path / "missing_meta.yaml", bad)))
    assert "源原生元数据" in str(excinfo.value)

    reference = convert_v2_dataset(spec, tmp_path / "det_ref", mode="reference")
    copy = convert_v2_dataset(spec, tmp_path / "det_copy", mode="copy")
    assert direct.fingerprints == reference.fingerprints == copy.fingerprints
    for result in (reference, copy):
        reloaded = DVXDataset(result.spec_path, split="train").canonical
        assert {k: sorted(v) for k, v in reloaded.splits.items()} == {
            k: sorted(v) for k, v in direct.splits.items()
        }
        assert reloaded.native_meta == {}


def test_group_by_meta_attributes_fallback_and_native_precedence(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for index in range(4):
        write_image(root / f"img_{index}.jpg")
    write_jsonl(
        tmp_path / "records.jsonl",
        [
            {
                "sample_id": f"s{index}",
                "media": {"uri": f"img_{index}.jpg"},
                "class": 0,
                "attributes": {"session": f"attr-{index // 2}"},
            }
            for index in range(4)
        ],
    )
    spec = write_yaml(
        tmp_path / "attrs.yaml",
        {
            "version": 2,
            "name": "attrs",
            "root": "data",
            "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "classes": ["cat"],
            "fields": {"session": {"type": "str"}},
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.5, "val": 0.5},
                "seed": 42,
                "stratify": "none",
                "group_by": "meta",
                "group_regex": "session",
            },
        },
    )
    dataset = DVXDataset(spec, split="train").canonical
    assert dataset.splits["train"] and dataset.splits["val"]
    assert dataset.report["splits"]["groups"]["groups"] == 2
    records = list(dataset.records)
    loaded_spec = dataset.spec
    synthetic = [
        dataclasses.replace(record, attributes={"session": "attr-value"}) for record in records
    ]
    native = {
        record.sample_id: {"session": f"native-{index % 2}"} for index, record in enumerate(records)
    }
    keys, warnings = _group_keys_for(
        loaded_spec,
        synthetic,
        mode="meta",
        regex="session",
        native_meta=native,
    )
    assert keys == {f"s{index}": f"native-{index % 2}" for index in range(4)}
    assert any(item.code == "meta_group_native_priority" for item in warnings)
    assert all(record.attributes["session"] == "attr-value" for record in synthetic)
    partial_native = {"s0": {"session": "native"}}
    keys, warnings = _group_keys_for(
        loaded_spec, synthetic, mode="meta", regex="session", native_meta=partial_native
    )
    assert keys["s0"] == "native" and keys["s1"] == "attr-value"
    assert any(item.code == "meta_group_native_priority" for item in warnings)
    no_attributes = [dataclasses.replace(record, attributes={}) for record in records]
    with pytest.raises(SplitError) as excinfo:
        _group_keys_for(loaded_spec, no_attributes, mode="meta", regex="session")
    assert "均无" in str(excinfo.value)
    invalid_native = {record.sample_id: {"session": None} for record in records}
    with pytest.raises(SplitError) as excinfo:
        _group_keys_for(
            loaded_spec,
            synthetic,
            mode="meta",
            regex="session",
            native_meta=invalid_native,
        )
    assert "不能作为 group 键" in str(excinfo.value)


# ---------------------------------------------------------------------------
# refs / split_result / supplied manifest
# ---------------------------------------------------------------------------


def test_refs_projection_fields_and_task_filter(tmp_path):
    root = tmp_path / "data"
    for class_index, class_name in enumerate(("cat", "dog")):
        for index in range(3):
            write_image(
                root / class_name / f"{class_name}_{index}.jpg",
                color=(class_index * 60 + index, 0, 0),
            )
    spec = _v2_classification_spec(
        tmp_path,
        splits={"type": "group_ratio", "ratios": {"train": 0.5, "val": 0.5}, "seed": 42},
    )
    view = DVXDataset(spec, split="train")
    refs = view.refs
    assert len(refs) == len(view)
    assert all(isinstance(ref, SampleRef) for ref in refs)
    assert [ref.rel_path for ref in refs] == [record.media.uri for record in view.records]
    assert [ref.label for ref in refs] == [record.class_id for record in view.records]
    assert [ref.task for ref in refs] == [None for _ in refs]
    for ref, record in zip(refs, view.records):
        assert ref.image_path.endswith(record.media.uri)
        assert ref.image_size == (record.media.height, record.media.width)
        assert ref.meta == view.canonical.native_meta.get(record.sample_id, {})
        assert ref.boxes is None and ref.segments is None and ref.ann_path is None
    view.refs.clear()
    assert len(view.refs) == len(view)
    with pytest.raises(AttributeError):
        view.refs = []
    with pytest.raises(AttributeError):
        view.split_result = None

    # labelme direct retains native meta/ann_path/boxes; converted JSONL does not
    det_root = tmp_path / "detdata"
    for index, name in enumerate(("a", "b", "c")):
        path = det_root / f"{name}.jpg"
        write_image(path, size=(16, 12), color=(index * 30, 5, 5))
        _write_labelme(path, [_rect("cat", 1, 1, 8, 8)])
    det_spec = write_yaml(
        tmp_path / "det.yaml",
        {
            "version": 2,
            "name": "det",
            "root": "detdata",
            "source": {
                "format": "labelme",
                "layout": "labelme",
                "labelme": {"shape_types": ["rectangle"]},
            },
            "media": {"type": "image"},
            "semantics": {"annotations": ["box"]},
            "classes": ["cat"],
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.67, "val": 0.33},
                "seed": 42,
                "stratify": "none",
            },
        },
    )
    det_view = DVXDataset(det_spec, split="train")
    det_ref = det_view.refs[0]
    assert det_ref.meta == {
        "skipped_shapes": 0,
        "shape_count": 1,
        "ignore_segment_count": 0,
        "image_data_present": False,
        "pseudo_total": 0,
        "pseudo_dropped": 0,
        "image_size_mismatch": None,
    }
    assert det_ref.ann_path is not None and det_ref.ann_path.endswith(".json")
    assert det_ref.boxes is not None and det_ref.boxes.shape == (1, 4)
    copy = convert_v2_dataset(det_spec, tmp_path / "det_copy", mode="copy")
    copied_ref = DVXDataset(copy.spec_path, split="train").refs[0]
    assert copied_ref.meta == {}
    assert copied_ref.ann_path is None
    np.testing.assert_array_equal(copied_ref.boxes, det_ref.boxes)

    # multi-task task filter
    mt_root = tmp_path / "mtdata"
    for task in ("licence", "logo"):
        for index in range(2):
            write_image(mt_root / task / "a" / f"a_{index}.jpg")
    mt_spec = write_yaml(
        tmp_path / "mt.yaml",
        {
            "version": 2,
            "name": "mt",
            "root": "mtdata",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "tasks": [
                {"name": "licence", "path": "licence", "classes": ["a"]},
                {"name": "logo", "path": "logo", "classes": ["a"]},
            ],
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.5, "val": 0.5},
                "seed": 42,
            },
        },
    )
    logo_view = DVXDataset(mt_spec, split="train", task="logo")
    assert {ref.task for ref in logo_view.refs} == {"logo"}
    assert [ref.task for ref in logo_view.refs] == [record.task for record in logo_view.records]


def test_split_result_property_and_supplied_manifest_no_recompute(tmp_path):
    root = tmp_path / "data"
    for class_name in ("cat", "dog"):
        for index in range(2):
            write_image(root / class_name / f"{index}.jpg")
    spec = _v2_classification_spec(
        tmp_path,
        splits={"type": "group_ratio", "ratios": {"train": 0.5, "val": 0.5}, "seed": 42},
    )
    dataset = DVXDataset(spec, split="train").canonical
    view = DVXDataset(spec, split="train")
    manifest = view.split_result
    assert isinstance(manifest, PartitionManifest)
    assert manifest == dataset.split_manifest
    assert manifest.source_fingerprint == view.fingerprints.source
    assert manifest.partition_fingerprint == view.fingerprints.splits
    assert manifest.seed == 42
    assert manifest.isolate.to_dict() == {
        "identity": True,
        "group": True,
        "media_hash": False,
    }
    assert list(manifest.splits["train"]) == list(view.sample_ids)

    custom = {"train": ["cat/0", "dog/1"], "val": ["cat/1", "dog/0"]}
    supplied = generate_partition_manifest(spec, custom, seed=7)
    supplied_view = DVXDataset(spec, split="train", split_result=supplied)
    assert supplied_view.split_result == supplied
    assert supplied_view.sample_ids == ("cat/0", "dog/1")
    assert supplied_view.split_result.seed == 7
    assert supplied_view.refs[0].rel_path == "cat/0.jpg"

    no_splits_spec = _v2_classification_spec(tmp_path, splits=None, name="no_splits.yaml")
    assert DVXDataset(no_splits_spec, split="train", split_result=supplied).sample_ids == (
        "cat/0",
        "dog/1",
    )
    with pytest.raises(SplitError):
        DVXDataset(no_splits_spec, split="train")

    missing_manifest_spec = _v2_classification_spec(
        tmp_path,
        splits={"type": "manifest", "path": "does-not-exist.json"},
        name="missing_manifest.yaml",
    )
    with pytest.raises(SplitError):
        DVXDataset(missing_manifest_spec, split="train")
    assert DVXDataset(missing_manifest_spec, split="train", split_result=supplied).sample_ids == (
        "cat/0",
        "dog/1",
    )

    one = tmp_path / "one"
    for index in range(2):
        write_image(one / "cat" / f"x{index}.jpg")
    infeasible = write_yaml(
        tmp_path / "infeasible.yaml",
        {
            "version": 2,
            "name": "one",
            "root": "one",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "classes": ["cat"],
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.5, "val": 0.5},
                "seed": 42,
                "stratify": "none",
                "group_by": "dir",
            },
        },
    )
    with pytest.raises(SplitError):
        DVXDataset(infeasible, split="train")
    infeasible_manifest = generate_partition_manifest(
        infeasible, {"train": ["cat/x0"], "val": ["cat/x1"]}
    )
    assert DVXDataset(infeasible, split="train", split_result=infeasible_manifest).sample_ids == (
        "cat/x0",
    )


def test_supplied_manifest_rejects_old_objects_bare_maps_and_stale(tmp_path):
    root = tmp_path / "data"
    for class_name in ("cat", "dog"):
        for index in range(2):
            write_image(root / class_name / f"{index}.jpg")
    spec = _v2_classification_spec(
        tmp_path,
        splits={"type": "group_ratio", "ratios": {"train": 0.5, "val": 0.5}, "seed": 42},
    )
    manifest = generate_partition_manifest(
        spec, {"train": ["cat/0", "dog/1"], "val": ["cat/1", "dog/0"]}
    )

    class RetiredSplitResult:
        splits = {"train": [0, 3], "val": [1, 2]}
        mode = "ratio"
        seed = 42

    rejected = [
        ("retired SplitResult", RetiredSplitResult()),
        ("bare mapping", {"train": ["cat/0", "dog/1"], "val": ["cat/1", "dog/0"]}),
        ("index list", [[0, 3], [1, 2]]),
        ("object", object()),
        ("string", "splits.json"),
    ]
    for label, value in rejected:
        with pytest.raises(SplitError) as excinfo:
            DVXDataset(spec, split="train", split_result=value)
        message = str(excinfo.value)
        assert "PartitionManifest" in message, label
        assert "v1 SplitResult" in message or "SplitResult" in message
        assert "不迁移" in message or "不读取" in message

    tampered = dataclasses.replace(
        manifest,
        splits={"train": ("cat/0",), "val": ("cat/1", "dog/0", "dog/1")},
    )
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec, split="train", split_result=tampered)
    assert "partition_fingerprint" in str(excinfo.value)

    missing = dataclasses.replace(manifest, splits={"train": ("cat/0", "dog/1"), "val": ("cat/1",)})
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec, split="train", split_result=missing)
    assert "未覆盖" in str(excinfo.value)
    unknown = dataclasses.replace(
        manifest,
        splits={"train": ("cat/0", "dog/1", "ghost"), "val": ("cat/1", "dog/0")},
    )
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec, split="train", split_result=unknown)
    assert "未知 sample_id" in str(excinfo.value)

    image = root / "cat" / "0.jpg"
    image.write_bytes(image.read_bytes() + b"\x00")
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec, split="train", split_result=manifest)
    assert "source_fingerprint" in str(excinfo.value)
    assert "陈旧" in str(excinfo.value)

    one_split = generate_partition_manifest(spec, {"train": ["cat/0", "cat/1", "dog/0", "dog/1"]})
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec, split="val", split_result=one_split)
    assert "没有 split" in str(excinfo.value)


def test_supplied_manifest_validates_isolation(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for index in range(4):
        write_image(root / f"img_{index}.jpg")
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
    spec = write_yaml(
        tmp_path / "identity.yaml",
        {
            "version": 2,
            "name": "identity",
            "root": "data",
            "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["identity"]},
            "identities": {"namespace": "ns"},
        },
    )
    allowed = generate_partition_manifest(
        spec,
        {"train": ["s0", "s2"], "val": ["s1", "s3"]},
        isolate={"identity": False, "group": False, "media_hash": False},
    )
    view = DVXDataset(spec, split="train", split_result=allowed)
    assert view.sample_ids == ("s0", "s2")
    assert any(item.code == "identity_cross_split_allowed" for item in view.canonical.warnings)
    strict = dataclasses.replace(allowed, isolate=IsolationPolicy())
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec, split="train", split_result=strict)
    assert "身份跨基础分区泄露" in str(excinfo.value) or "身份跨基础分区泄漏" in str(excinfo.value)


def test_v1_spec_rejected_by_public_entry(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "a.jpg")
    v1 = write_yaml(
        tmp_path / "v1.yaml",
        {
            "version": 1,
            "data_type": "classification",
            "layout": "folder_per_class",
            "root": "data",
            "classes": ["cat"],
        },
    )
    with pytest.raises(DatasetSpecError):
        load_spec(v1)
    with pytest.raises(DatasetSpecError):
        DVXDataset(v1, split="train")
