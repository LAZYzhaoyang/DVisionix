# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: v2 切分指纹绑定（唯一 manifest / PartitionManifest）与旧下标切分退出。
"""v2 fingerprint-bound split tests (replaces v1 SplitResult/sample-fingerprint intent)."""

from __future__ import annotations

import dataclasses
import json
from collections import Counter

import pytest

from dvisionix.data import DVXDataset
from dvisionix.data.spec import (
    PartitionManifest,
    build_v2_dataset,
    generate_partition_manifest,
    load_spec,
)
from dvisionix.data.spec.v2.splits import (
    _stratify_key,
    _unlabeled_stratify_warnings,
)
from dvisionix.errors import AnnotationError, DatasetSpecError, SplitError
from tests.test_data._v2_helpers import write_image, write_jsonl, write_yaml

pytestmark = pytest.mark.unit


def _spec(tmp_path, *, splits=None, classes=("cat", "dog")):
    payload = {
        "version": 2,
        "name": "fp",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "classes": list(classes),
    }
    if splits is not None:
        payload["splits"] = splits
    return write_yaml(tmp_path / "v2.yaml", payload)


def _tree(root, *, n=2, classes=("cat", "dog")):
    for class_name in classes:
        for index in range(n):
            write_image(root / class_name / f"{class_name}_{index}.jpg")


def test_generate_manifest_binds_source_and_partition(tmp_path):
    root = tmp_path / "data"
    _tree(root)
    spec = _spec(tmp_path)
    splits = {"train": ["cat/cat_0", "dog/dog_0"], "val": ["cat/cat_1", "dog/dog_1"]}
    first = generate_partition_manifest(spec, splits)
    second = generate_partition_manifest(spec, splits)
    assert isinstance(first, PartitionManifest)
    assert first == second
    assert first.version == 2 and first.seed is None
    assert first.isolate.to_dict() == {"identity": True, "group": True, "media_hash": False}
    # partition fingerprint depends only on membership; seed does not change it
    seeded = generate_partition_manifest(spec, splits, seed=17)
    assert seeded.partition_fingerprint == first.partition_fingerprint
    assert seeded.source_fingerprint == first.source_fingerprint
    assert seeded.seed == 17
    # different membership -> different partition fingerprint
    other = generate_partition_manifest(
        spec, {"train": ["cat/cat_0", "dog/dog_1"], "val": ["cat/cat_1", "dog/dog_0"]}
    )
    assert other.partition_fingerprint != first.partition_fingerprint
    assert other.source_fingerprint == first.source_fingerprint


def test_added_deleted_renamed_sample_and_media_change_change_source_fp(tmp_path):
    root = tmp_path / "data"
    _tree(root)
    spec = _spec(tmp_path)
    base = generate_partition_manifest(
        spec, {"train": ["cat/cat_0", "dog/dog_0"], "val": ["cat/cat_1", "dog/dog_1"]}
    )
    # media content change
    path = root / "cat" / "cat_0.jpg"
    original = path.read_bytes()
    path.write_bytes(original + b"\x00")
    changed = generate_partition_manifest(
        spec, {"train": ["cat/cat_0", "dog/dog_0"], "val": ["cat/cat_1", "dog/dog_1"]}
    )
    assert changed.source_fingerprint != base.source_fingerprint
    assert changed.partition_fingerprint == base.partition_fingerprint
    path.write_bytes(original)
    # add sample
    write_image(root / "cat" / "cat_2.jpg")
    added = generate_partition_manifest(
        spec,
        {
            "train": ["cat/cat_0", "dog/dog_0"],
            "val": ["cat/cat_1", "dog/dog_1", "cat/cat_2"],
        },
    )
    assert added.source_fingerprint != base.source_fingerprint
    (root / "cat" / "cat_2.jpg").unlink()
    # rename sample (media URI/sample id changes)
    (root / "dog" / "dog_1.jpg").rename(root / "dog" / "renamed.jpg")
    renamed = generate_partition_manifest(
        spec, {"train": ["cat/cat_0", "dog/dog_0"], "val": ["cat/cat_1", "dog/renamed"]}
    )
    assert renamed.source_fingerprint != base.source_fingerprint


def test_manifest_file_round_trip_and_staleness(tmp_path):
    root = tmp_path / "data"
    _tree(root)
    spec = _spec(tmp_path, splits={"type": "manifest", "path": "splits.json"})
    manifest = generate_partition_manifest(
        spec, {"train": ["cat/cat_0", "dog/dog_0"], "val": ["cat/cat_1", "dog/dog_1"]}
    )
    write_yaml(tmp_path / "splits.json", manifest.to_dict())
    dataset = build_v2_dataset(spec)
    assert dataset.split_manifest == manifest
    assert dataset.report["splits"]["source_fingerprint"] == manifest.source_fingerprint
    # annotation/class-order/media changes make the manifest stale
    (root / "cat" / "cat_0.jpg").write_bytes((root / "cat" / "cat_0.jpg").read_bytes() + b"\x00")
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec)
    assert "陈旧" in str(excinfo.value) or "source_fingerprint" in str(excinfo.value)
    # class reorder also changes source fingerprint
    write_yaml(tmp_path / "splits.json", manifest.to_dict())
    reordered = _spec(
        tmp_path, splits={"type": "manifest", "path": "splits.json"}, classes=("dog", "cat")
    )
    with pytest.raises(SplitError):
        build_v2_dataset(reordered)


@pytest.mark.parametrize(
    "mutate,expected",
    [
        (lambda m: dataclasses.replace(m, version=1), "version"),
        (lambda m: dataclasses.replace(m, source_fingerprint="bad"), "source_fingerprint"),
        (
            lambda m: dataclasses.replace(m, partition_fingerprint="sha256:" + "0" * 64),
            "partition_fingerprint",
        ),
        (lambda m: dataclasses.replace(m, seed="x"), "seed"),
        (lambda m: dataclasses.replace(m, splits={"train": ("cat/cat_0",)}), "未覆盖"),
    ],
)
def test_supplied_manifest_validation(tmp_path, mutate, expected):
    root = tmp_path / "data"
    _tree(root)
    spec = _spec(tmp_path)
    manifest = generate_partition_manifest(
        spec, {"train": ["cat/cat_0", "dog/dog_0"], "val": ["cat/cat_1", "dog/dog_1"]}
    )
    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec, split="train", split_result=mutate(manifest))
    assert expected in str(excinfo.value)


def test_added_or_deleted_sample_invalidates_supplied_manifest(tmp_path):
    root = tmp_path / "data"
    _tree(root)
    spec = _spec(tmp_path)
    manifest = generate_partition_manifest(
        spec, {"train": ["cat/cat_0", "dog/dog_0"], "val": ["cat/cat_1", "dog/dog_1"]}
    )
    write_image(root / "cat" / "cat_extra.jpg")
    with pytest.raises(SplitError):
        DVXDataset(spec, split="train", split_result=manifest)
    (root / "cat" / "cat_extra.jpg").unlink()
    (root / "dog" / "dog_1.jpg").unlink()
    with pytest.raises(SplitError):
        DVXDataset(spec, split="train", split_result=manifest)


def test_legacy_split_result_and_old_split_file_rejected(tmp_path):
    root = tmp_path / "data"
    _tree(root)
    spec = _spec(tmp_path, splits={"type": "manifest", "path": "splits.json"})
    # v1 SplitResult-shaped file: bare index mapping / legacy keys
    write_yaml(
        tmp_path / "splits.json", {"splits": {"train": [0, 2], "val": [1, 3]}, "mode": "ratio"}
    )
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec)
    assert "结构不合法" in str(excinfo.value) and "v1" in str(excinfo.value)
    # legacy list_file spec is not accepted by the v2 loader
    v1 = write_yaml(
        tmp_path / "v1.yaml",
        {
            "version": 1,
            "data_type": "classification",
            "layout": "folder_per_class",
            "root": "data",
            "classes": ["cat", "dog"],
            "splits": {"mode": "list", "list_file": "old.json"},
        },
    )
    with pytest.raises(DatasetSpecError):
        load_spec(v1)

    # old SplitResult-like object passed to split_result is rejected
    class OldSplitResult:
        splits = {"train": [0, 2], "val": [1, 3]}
        mode = "ratio"
        seed = 42

    with pytest.raises(SplitError) as excinfo:
        DVXDataset(
            _spec(
                tmp_path,
                splits={"type": "group_ratio", "ratios": {"train": 0.5, "val": 0.5}, "seed": 42},
            ),
            split="train",
            split_result=OldSplitResult(),
        )
    assert "PartitionManifest" in str(excinfo.value)


def test_detection_and_segmentation_stratify_semantics(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path, size=(16, 12))
    (root / "a.json").write_text(
        json.dumps(
            {
                "imageWidth": 16,
                "imageHeight": 12,
                "shapes": [
                    {"label": "cat", "shape_type": "rectangle", "points": [[1, 1], [8, 8]]},
                    {"label": "cat", "shape_type": "rectangle", "points": [[2, 2], [6, 6]]},
                    {"label": "dog", "shape_type": "rectangle", "points": [[3, 3], [7, 7]]},
                ],
            }
        ),
        encoding="utf-8",
    )
    write_image(root / "b.jpg", size=(16, 12))
    (root / "b.json").write_text(
        json.dumps(
            {
                "imageWidth": 16,
                "imageHeight": 12,
                "shapes": [{"label": "dog", "shape_type": "rectangle", "points": [[1, 1], [8, 8]]}],
            }
        ),
        encoding="utf-8",
    )
    det_spec = write_yaml(
        tmp_path / "det.yaml",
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
                "stratify": "class",
            },
        },
    )
    dataset = build_v2_dataset(det_spec)
    assert dataset.splits["train"] == ("a", "b")
    assert not any(item.code == "stratify_unlabeled" for item in dataset.warnings)


# ---------------------------------------------------------------------------
# 检测 stratify: class：主类 + 框数分箱（v2 严格公开 fixture）
# ---------------------------------------------------------------------------


def _rect(label, x1, y1, x2, y2):
    return {"label": label, "shape_type": "rectangle", "points": [[x1, y1], [x2, y2]]}


def _write_det_sample(root, rel_path, shapes, *, color=(10, 20, 30)):
    path = root / rel_path
    write_image(path, size=(16, 12), color=color)
    path.with_suffix(".json").write_text(
        json.dumps({"imageWidth": 16, "imageHeight": 12, "shapes": shapes}),
        encoding="utf-8",
    )
    return path


def _detection_spec(
    tmp_path,
    *,
    name="det.yaml",
    stratify="class",
    group_by=None,
    ratios=None,
    with_splits=True,
):
    payload = {
        "version": 2,
        "name": "det_stratify",
        "root": "data",
        "source": {
            "format": "labelme",
            "layout": "labelme",
            "labelme": {"shape_types": ["rectangle"]},
        },
        "media": {"type": "image"},
        "semantics": {"annotations": ["box"]},
        "classes": ["a", "b"],
    }
    if with_splits:
        splits = {
            "type": "group_ratio",
            "ratios": ratios or {"train": 0.8, "val": 0.2},
            "seed": 42,
            "stratify": stratify,
        }
        if group_by is not None:
            splits["group_by"] = group_by
        payload["splits"] = splits
    return write_yaml(tmp_path / name, payload)


def test_detection_stratify_class_balances_primary_class_and_box_count(tmp_path):
    """v2 公开 fixture：检测按主类 + 框数分箱，空标注单独成组。"""
    root = tmp_path / "data"
    for index in range(40):
        _write_det_sample(
            root,
            f"single_{index:03d}.png",
            [_rect("a", 1, 1, 8, 6)],
            color=(index, 10, 20),
        )
    for index in range(20):
        shapes = [_rect("b", 1 + step, 1 + step, 6 + step, 5 + step) for step in range(5)]
        _write_det_sample(
            root,
            f"multi_{index:03d}.png",
            shapes,
            color=(100 + index, 30, 40),
        )
    for index in range(10):
        _write_det_sample(
            root,
            f"empty_{index:03d}.png",
            [],
            color=(200 + index, 50, 60),
        )

    stratified = build_v2_dataset(
        _detection_spec(tmp_path, name="det_class.yaml", stratify="class")
    )
    unstratified = build_v2_dataset(
        _detection_spec(tmp_path, name="det_none.yaml", stratify="none")
    )
    # 不再与 none 相同（修复前退化为常量键，二者逐位相等）。
    assert stratified.splits != unstratified.splits
    # 检测报告不产出分类 per_class 口径。
    assert "per_class" not in stratified.report["splits"]

    def _split_strata(dataset):
        counts = {split: {"single": 0, "multi": 0, "empty": 0} for split in dataset.splits}
        for split, ids in dataset.splits.items():
            for sample_id in ids:
                prefix = sample_id.split("_", 1)[0]
                counts[split][prefix] += 1
        return counts

    assert _split_strata(stratified) == {
        "train": {"single": 32, "multi": 16, "empty": 8},
        "val": {"single": 8, "multi": 4, "empty": 2},
    }

    def _mean_boxes(dataset, split):
        by_id = dataset.records_by_id()
        ids = dataset.splits[split]
        return sum(len(by_id[sample_id].annotations or ()) for sample_id in ids) / len(ids)

    assert _mean_boxes(stratified, "train") == pytest.approx(2.0)
    assert _mean_boxes(stratified, "val") == pytest.approx(2.0)
    assert not any(item.code == "stratify_unlabeled" for item in stratified.warnings)


def test_detection_stratify_class_majority_class_wins(tmp_path):
    """主类取框数最多的类别；同票取较小类别 id；框数按 4+ 分箱。"""
    root = tmp_path / "data"
    fixtures = {
        "majority": ["b", "a", "b"],  # 主类 1，3 框
        "tie_ab": ["a", "b"],  # 同票 → 取 0
        "tie_ba": ["b", "a"],  # 顺序反转仍同票 → 取 0
        "cap": ["b"] * 6,  # 6 框归入 4+ 分箱
    }
    for index, (name, labels) in enumerate(fixtures.items()):
        shapes = [
            _rect(label, 1 + step, 1 + step, 6 + step, 5 + step)
            for step, label in enumerate(labels)
        ]
        _write_det_sample(root, f"{name}.png", shapes, color=(index * 40, 10, 20))
    dataset = build_v2_dataset(_detection_spec(tmp_path, name="det_keys.yaml", with_splits=False))
    by_id = dataset.records_by_id()
    assert _stratify_key(dataset.spec, by_id["majority"]) == ("det", 1, 3)
    assert _stratify_key(dataset.spec, by_id["tie_ab"]) == ("det", 0, 2)
    assert _stratify_key(dataset.spec, by_id["tie_ba"]) == ("det", 0, 2)
    assert _stratify_key(dataset.spec, by_id["cap"]) == ("det", 1, 4)


def test_detection_stratify_without_labels_contract_and_strict_negative(tmp_path):
    """严格 v2 下：缺标注检测样本拒绝；空标注是 __empty__ 分箱；公开 warning 适用分割空标注。"""
    root = tmp_path / "data"
    _write_det_sample(root, "ok.png", [_rect("a", 1, 1, 8, 6)])
    det_spec = load_spec(_detection_spec(tmp_path, name="det.yaml", with_splits=False))

    # 底层 warning 文案契约（detection 的 __unlabeled__ 键）；显式空标注不在此列。
    messages = _unlabeled_stratify_warnings(det_spec, ["__unlabeled__"])
    assert len(messages) == 1
    assert "detection" in messages[0] and "__unlabeled__" in messages[0]
    assert _unlabeled_stratify_warnings(det_spec, [("det", "__empty__", 0)]) == []

    # 严格公开负例：检测记录缺 annotations 直接拒绝，不静默降级为 __unlabeled__。
    jsonl_root = tmp_path / "jsonl"
    write_image(jsonl_root / "a.png", size=(16, 12))
    write_jsonl(tmp_path / "records.jsonl", [{"sample_id": "a", "media": {"uri": "a.png"}}])
    missing_payload = {
        "version": 2,
        "name": "missing_annotations",
        "root": "jsonl",
        "source": {
            "format": "jsonl",
            "layout": "manifest",
            "manifest": "records.jsonl",
        },
        "media": {"type": "image"},
        "semantics": {"annotations": ["box"]},
        "classes": ["a", "b"],
    }
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(write_yaml(tmp_path / "missing_annotations.yaml", missing_payload))
    assert "缺失" in str(excinfo.value) and "显式列表" in str(excinfo.value)

    # 公开适用的空标注 warning 路径：语义分割无类别标签 → __unlabeled__；与 none 等价。
    seg_root = tmp_path / "segdata"
    for index in range(2):
        path = seg_root / f"empty_{index}.png"
        write_image(path, size=(16, 12), color=(index, 20, 30))
        path.with_suffix(".json").write_text(
            json.dumps({"imageWidth": 16, "imageHeight": 12, "shapes": []}),
            encoding="utf-8",
        )

    def _seg_spec(stratify):
        return write_yaml(
            tmp_path / f"seg_{stratify}.yaml",
            {
                "version": 2,
                "name": "seg_unlabeled",
                "root": "segdata",
                "source": {
                    "format": "labelme",
                    "layout": "labelme",
                    "labelme": {"shape_types": ["polygon"]},
                },
                "media": {"type": "image"},
                "semantics": {"annotations": ["polygon"], "ignore_index": 255},
                "classes": ["__background__", "cat"],
                "splits": {
                    "type": "group_ratio",
                    "ratios": {"train": 0.5, "val": 0.5},
                    "seed": 42,
                    "stratify": stratify,
                },
            },
        )

    seg_stratified = build_v2_dataset(_seg_spec("class"))
    seg_unstratified = build_v2_dataset(_seg_spec("none"))
    assert seg_stratified.splits == seg_unstratified.splits
    assert any(
        item.code == "stratify_unlabeled" and "segmentation" in item.message
        for item in seg_stratified.warnings
    )


def test_detection_grouped_stratify_uses_box_keys(tmp_path):
    """group_by + 检测 stratify：整组不跨 split，按主类/框数配额均衡，比例保持 80/20。"""
    root = tmp_path / "data"
    for group in range(20):
        primary = "b" if group % 2 else "a"
        shapes = [_rect(primary, 1 + step, 1 + step, 6 + step, 5 + step) for step in range(3)]
        for index in range(5):
            _write_det_sample(
                root,
                f"g{group:02d}/img_{index:02d}.png",
                shapes,
                color=(group * 5 + index, 10, 20),
            )

    spec_path = _detection_spec(tmp_path, name="det_group.yaml", stratify="class", group_by="dir")
    dataset = build_v2_dataset(spec_path)
    assert {name: len(ids) for name, ids in dataset.splits.items()} == {
        "train": 80,
        "val": 20,
    }
    groups = dataset.report["splits"]["groups"]
    assert groups["mode"] == "dir"
    assert groups["groups"] == 20
    assert groups["cross_split"] == 0

    seen = {}
    for split, ids in dataset.splits.items():
        for sample_id in ids:
            group = sample_id.split("/", 1)[0]
            assert group not in seen or seen[group] == split
            seen[group] = split
    assert len(seen) == 20

    by_id = dataset.records_by_id()

    def _primary(sample_id):
        counts = Counter(annotation.class_id for annotation in by_id[sample_id].annotations)
        return min(counts, key=lambda class_id: (-counts[class_id], class_id))

    assert Counter(_primary(sid) for sid in dataset.splits["val"]) == {0: 10, 1: 10}
    assert Counter(_primary(sid) for sid in dataset.splits["train"]) == {0: 40, 1: 40}
