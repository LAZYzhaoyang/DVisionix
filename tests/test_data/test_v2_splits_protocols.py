# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 专项：严格切分/隔离、Query/Gallery 正例与分母报告。
"""Synthetic v2 tests (task-11): splits and retrieval protocol."""

from __future__ import annotations

import copy
import shutil

import pytest
import yaml

from dvisionix.data.spec.v2 import (
    build_v2_dataset,
    generate_partition_manifest,
    load_v2_spec,
)
from dvisionix.errors import AnnotationError, SplitError
from tests.test_data._v2_helpers import (
    write_image,
    write_jsonl,
    write_yaml,
)

pytestmark = pytest.mark.unit


def _write_case(
    tmp_path,
    rows,
    *,
    splits=None,
    relation_types=(),
    relations=(),
    protocol=None,
    manifest_seed=None,
    manifest_isolate=None,
    name="case",
):
    root = tmp_path / "data"
    for index, row in enumerate(rows):
        target = root / row["media"]["uri"]
        if not target.exists():
            write_image(
                target,
                size=(8, 6),
                color=((index + 1) * 37 % 256, (index + 2) * 53 % 256, (index + 3) * 71 % 256),
            )
    write_jsonl(tmp_path / "records.jsonl", rows)
    source = {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"}
    if relation_types:
        source["relations"] = "relations.jsonl"
        write_jsonl(tmp_path / "relations.jsonl", relations)
    payload = {
        "version": 2,
        "name": name,
        "root": "data",
        "source": source,
        "media": {"type": "image"},
        "semantics": {
            "annotations": ["identity"],
            "relations": list(relation_types),
        },
        "identities": {"namespace": "ns"},
    }
    if splits is not None:
        payload["splits"] = {"type": "manifest", "path": "splits.json"}
    if protocol is not None:
        payload["protocols"] = {"retrieval": protocol}
    spec_path = write_yaml(tmp_path / "dvx_dataset.yaml", payload)
    if splits is not None:
        manifest = generate_partition_manifest(
            spec_path,
            splits,
            seed=manifest_seed,
            isolate=manifest_isolate,
        )
        write_yaml(tmp_path / "splits.json", manifest.to_dict())
    return spec_path


def _manifest_dict(tmp_path):
    return yaml.safe_load((tmp_path / "splits.json").read_text(encoding="utf-8"))


def _set_manifest_isolate(tmp_path, **flags):
    manifest = _manifest_dict(tmp_path)
    manifest["isolate"].update(flags)
    write_yaml(tmp_path / "splits.json", manifest)


def _rows(*sample_ids, identities=None):
    rows = []
    for sample_id in sample_ids:
        identity_id = sample_id if identities is None else identities[sample_id]
        row = {
            "sample_id": sample_id,
            "media": {"uri": f"{sample_id}.png"},
        }
        if identity_id is not None:
            row["identity"] = {"namespace": "ns", "id": identity_id}
        rows.append(row)
    return rows


def test_manifest_split_coverage_overlap_and_empty_split(tmp_path):
    rows = _rows("a", "b", "c", "d")
    spec_path = _write_case(
        tmp_path,
        rows,
        splits={"train": ["b", "a"], "val": ["c"], "test": ["d"]},
    )
    dataset = build_v2_dataset(spec_path)
    assert dataset.splits == {
        "train": ("a", "b"),
        "val": ("c",),
        "test": ("d",),
    }
    assert dataset.available_splits == ("train", "val", "test")

    empty_manifest = generate_partition_manifest(
        spec_path,
        {"train": ["a", "b"], "val": ["c", "d"], "test": []},
    )
    write_yaml(tmp_path / "splits.json", empty_manifest.to_dict())
    empty = build_v2_dataset(spec_path)
    assert empty.splits == {
        "train": ("a", "b"),
        "val": ("c", "d"),
        "test": (),
    }
    assert empty.available_splits == ("train", "val")
    assert empty.report["quality"]["empty_splits"] == ["test"]
    assert any(item.code == "empty_split" for item in empty.warnings)


def test_manifest_split_structure_and_fingerprint_errors(tmp_path):
    spec_path = _write_case(
        tmp_path,
        _rows("a", "b", "c", "d"),
        splits={"train": ["a", "b"], "val": ["c", "d"]},
    )
    base = _manifest_dict(tmp_path)
    cases = [
        (
            "overlap",
            lambda m: m.update(splits={"train": ["a", "b"], "val": ["b", "c"], "test": ["d"]}),
            "重叠",
        ),
        ("missing", lambda m: m.update(splits={"train": ["a", "b"], "val": ["c"]}), "未覆盖"),
        (
            "unknown_id",
            lambda m: m.update(splits={"train": ["a", "b"], "val": ["c", "d", "ghost"]}),
            "未知 sample_id",
        ),
        (
            "unknown_split",
            lambda m: m.update(splits={"train": ["a", "b"], "val": ["c", "d"], "dev": []}),
            "未知分区名",
        ),
        (
            "string_list",
            lambda m: m.update(splits={"train": "a,b", "val": ["c", "d"]}),
            "字符串列表",
        ),
        (
            "dup_in_split",
            lambda m: m.update(splits={"train": ["a", "a", "b"], "val": ["c", "d"]}),
            "重复",
        ),
        ("empty_splits", lambda m: m.update(splits={}), "为空"),
        ("missing_version", lambda m: m.pop("version"), "结构不合法"),
        ("wrong_version", lambda m: m.update(version=1), "version 必须是整数 2"),
        ("missing_isolate", lambda m: m.pop("isolate"), "结构不合法"),
        ("bad_seed", lambda m: m.update(seed="42"), "seed 必须是整数或 null"),
        (
            "bad_isolate_bool",
            lambda m: m["isolate"].update(identity="yes"),
            "isolate.identity 必须是布尔值",
        ),
        (
            "bad_partition_fp",
            lambda m: m.update(partition_fingerprint="sha256:" + "0" * 64),
            "partition_fingerprint",
        ),
        (
            "bad_source_fp",
            lambda m: m.update(source_fingerprint="sha256:" + "0" * 64),
            "source_fingerprint",
        ),
        (
            "malformed_partition_fp",
            lambda m: m.update(partition_fingerprint="not-a-fingerprint"),
            "partition_fingerprint 必须是",
        ),
    ]
    for name, mutate, expected in cases:
        manifest = copy.deepcopy(base)
        mutate(manifest)
        write_yaml(tmp_path / "splits.json", manifest)
        with pytest.raises(SplitError) as excinfo:
            build_v2_dataset(spec_path)
        assert expected in str(excinfo.value), name
    write_yaml(tmp_path / "splits.json", base)
    assert build_v2_dataset(spec_path).splits == {
        "train": ("a", "b"),
        "val": ("c", "d"),
    }


def test_manifest_rejects_bare_mapping_and_v1_split_result(tmp_path):
    spec_path = _write_case(
        tmp_path,
        _rows("a", "b", "c", "d"),
        splits={"train": ["a", "b"], "val": ["c", "d"]},
    )
    write_yaml(tmp_path / "splits.json", {"train": ["a", "b"], "val": ["c", "d"]})
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec_path)
    message = str(excinfo.value)
    assert "结构不合法" in message
    assert "裸 mapping" in message

    write_yaml(
        tmp_path / "splits.json",
        {"splits": {"train": [0], "val": [1]}, "stats": {}, "mode": "list", "seed": None},
    )
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec_path)
    assert "结构不合法" in str(excinfo.value)
    assert "v1" in str(excinfo.value)

    (tmp_path / "splits.json").write_text("[]\n", encoding="utf-8")
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec_path)
    assert "顶层必须是" in str(excinfo.value)


def test_manifest_split_rejects_missing_file(tmp_path):
    spec_path = _write_case(tmp_path, _rows("a", "b"), splits={"train": ["a"], "val": ["b"]})
    (tmp_path / "splits.json").unlink()
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec_path)
    assert "切分清单不存在" in str(excinfo.value)


def test_identity_and_group_leakage_rejected_within_each_split(tmp_path):
    rows = _rows("a1", "a2", "b1", "b2", identities={"a1": "A", "a2": "A", "b1": "B", "b2": "B"})
    spec_path = _write_case(
        tmp_path,
        rows,
        splits={"train": ["a1", "b1"], "val": ["a2", "b2"]},
        manifest_isolate={"identity": False, "group": False, "media_hash": False},
    )
    allowed = build_v2_dataset(spec_path)
    assert any(item.code == "identity_cross_split_allowed" for item in allowed.warnings)
    assert allowed.report["splits"]["isolate"] == {
        "identity": False,
        "group": False,
        "media_hash": False,
    }
    _set_manifest_isolate(tmp_path, identity=True)
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec_path)
    assert "身份跨基础分区" in str(excinfo.value)

    group_rows = [
        {
            "sample_id": sid,
            "media": {"uri": f"{sid}.png"},
            "identity": {"namespace": "ns", "id": identity},
            "groups": groups,
        }
        for sid, identity, groups in [
            ("g1", "I1", ["shared_group"]),
            ("g2", "I2", ["shared_group"]),
            ("h1", "I3", []),
            ("h2", "I4", []),
        ]
    ]
    spec_path = _write_case(
        tmp_path,
        group_rows,
        splits={"train": ["g1", "h1"], "val": ["g2", "h2"]},
        manifest_isolate={"identity": False, "group": False, "media_hash": False},
    )
    allowed = build_v2_dataset(spec_path)
    assert any(item.code == "group_cross_split_allowed" for item in allowed.warnings)
    _set_manifest_isolate(tmp_path, group=True)
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec_path)
    assert "组跨基础分区" in str(excinfo.value)

    # Same identity is legal inside one evaluation split (Query/Gallery positives).
    legal_rows = _rows("a1", "a2", "b1", identities={"a1": "A", "a2": "A", "b1": "B"})
    spec_path = _write_case(
        tmp_path,
        legal_rows,
        splits={"train": ["b1"], "test": ["a1", "a2"]},
    )
    dataset = build_v2_dataset(spec_path)
    assert dataset.available_splits == ("train", "test")


def test_media_duplicates_report_by_default_and_reject_when_strict(tmp_path):
    rows = _rows("x1", "y1", "z1", identities={"x1": "X", "y1": "Y", "z1": "Z"})
    root = tmp_path / "data"
    # Pre-create so the helper keeps the duplicate byte content.
    root.mkdir()
    write_image(root / "x1.png", color=(1, 2, 3))
    shutil.copyfile(root / "x1.png", root / "y1.png")
    write_image(root / "z1.png", color=(9, 8, 7))
    spec_path = _write_case(
        tmp_path,
        rows,
        splits={"train": ["x1"], "val": ["y1"], "test": ["z1"]},
    )
    dataset = build_v2_dataset(spec_path)
    quality = dataset.report["quality"]
    assert quality["media_duplicate_groups"] == 1
    assert quality["media_duplicate_cross_split_groups"] == 1
    codes = {item.code for item in dataset.warnings}
    assert "media_content_duplicate" in codes
    assert "media_content_duplicate_cross_split" in codes

    # The manifest was generated with media_hash=false and accepted; flipping the
    # declared rule to true without rebuilding must be caught by actual isolation.
    _set_manifest_isolate(tmp_path, identity=True, group=True, media_hash=True)
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec_path)
    assert "严格媒体内容隔离失败" in str(excinfo.value)

    # Duplicate bytes within one split are not cross-base-split contamination.
    (tmp_path / "splits.json").unlink()
    inside_spec = _write_case(
        tmp_path,
        rows,
        splits={"train": ["z1"], "test": ["x1", "y1"]},
        manifest_isolate={"identity": True, "group": True, "media_hash": True},
    )
    inside = build_v2_dataset(inside_spec)
    assert inside.report["quality"]["media_duplicate_groups"] == 1
    assert inside.report["quality"]["media_duplicate_cross_split_groups"] == 0


def test_group_ratio_is_deterministic_and_keeps_units_whole(tmp_path):
    rows = []
    for identity in ("A", "B", "C", "D"):
        for view in (0, 1):
            sample_id = f"{identity.lower()}{view}"
            rows.append(
                {
                    "sample_id": sample_id,
                    "media": {"uri": f"{sample_id}.png"},
                    "identity": {"namespace": "ns", "id": identity},
                    "groups": [f"group-{identity}"],
                }
            )
    _write_case(tmp_path, rows, name="group_ratio")
    raw = {
        "version": 2,
        "name": "group_ratio",
        "root": "data",
        "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["identity"]},
        "identities": {"namespace": "ns"},
        "splits": {
            "type": "group_ratio",
            "ratios": {"train": 0.5, "val": 0.25, "test": 0.25},
            "seed": 42,
        },
    }
    spec2 = write_yaml(tmp_path / "group_ratio.yaml", raw)
    first = build_v2_dataset(spec2)
    second = build_v2_dataset(spec2)
    assert first.splits == second.splits
    assert first.report["splits"]["counts"]["splits"] == {
        "train": 4,
        "val": 2,
        "test": 2,
    }
    assert first.available_splits == ("train", "val", "test")
    assert first.report["splits"]["version"] == 2
    assert first.report["splits"]["seed"] == 42
    assert first.report["splits"]["isolate"] == {
        "identity": True,
        "group": True,
        "media_hash": False,
    }
    assert first.report["splits"]["source_fingerprint"] == first.fingerprints.source
    assert first.report["splits"]["partition_fingerprint"] == first.fingerprints.splits
    assert first.split_manifest is not None
    assert first.report["splits"]["manifest"] == first.split_manifest.to_dict()
    for identity in ("A", "B", "C", "D"):
        splits_for_identity = {
            split
            for split, ids in first.splits.items()
            if any(sample_id.startswith(identity.lower()) for sample_id in ids)
        }
        assert len(splits_for_identity) == 1
        assert splits_for_identity <= set(first.available_splits)
    assert first.report["splits"]["parameters"]["seed"] == 42

    # Three positive-ratio splits cannot be satisfied by two isolated components.
    two_components = rows[:4]
    spec3 = write_yaml(
        tmp_path / "impossible.yaml",
        {
            **raw,
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.5, "val": 0.25, "test": 0.25},
                "seed": 7,
            },
        },
    )
    write_jsonl(tmp_path / "records.jsonl", two_components)
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec3)
    assert "少于" in str(excinfo.value)


def test_group_ratio_media_hash_unions_identical_content(tmp_path):
    rows = [
        {
            "sample_id": "a",
            "media": {"uri": "a.png"},
            "identity": {"namespace": "ns", "id": "A"},
        },
        {
            "sample_id": "b",
            "media": {"uri": "b.png"},
            "identity": {"namespace": "ns", "id": "B"},
        },
        {
            "sample_id": "c",
            "media": {"uri": "c.png"},
            "identity": {"namespace": "ns", "id": "C"},
        },
        {
            "sample_id": "d",
            "media": {"uri": "d.png"},
            "identity": {"namespace": "ns", "id": "D"},
        },
        {
            "sample_id": "e",
            "media": {"uri": "e.png"},
            "identity": {"namespace": "ns", "id": "E"},
        },
    ]
    root = tmp_path / "data"
    root.mkdir()
    write_image(root / "a.png", color=(1, 2, 3))
    shutil.copyfile(root / "a.png", root / "b.png")
    for index, name in enumerate(("c", "d", "e")):
        write_image(root / f"{name}.png", color=(index + 10, index + 20, index + 30))
    write_jsonl(tmp_path / "records.jsonl", rows)
    spec = write_yaml(
        tmp_path / "media_hash.yaml",
        {
            "version": 2,
            "name": "media_hash",
            "root": "data",
            "source": {
                "format": "jsonl",
                "layout": "manifest",
                "manifest": "records.jsonl",
            },
            "media": {"type": "image"},
            "semantics": {"annotations": ["identity"]},
            "identities": {"namespace": "ns"},
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.5, "val": 0.5},
                "media_hash": True,
                "seed": 3,
            },
        },
    )
    dataset = build_v2_dataset(spec)
    assert ("train" if "a" in dataset.splits["train"] else "val") == (
        "train" if "b" in dataset.splits["train"] else "val"
    )
    assert dataset.report["quality"]["media_duplicate_cross_split_groups"] == 0


def test_yolo_source_splits_reject_unknown_split_dir(tmp_path):
    root = tmp_path / "data"
    write_image(root / "images" / "train" / "a.png")
    write_image(root / "images" / "dev" / "b.png")
    (root / "labels" / "train").mkdir(parents=True)
    (root / "labels" / "dev").mkdir(parents=True)
    (root / "labels" / "train" / "a.txt").write_text("", encoding="utf-8")
    (root / "labels" / "dev" / "b.txt").write_text("", encoding="utf-8")
    spec = write_yaml(
        tmp_path / "dvx_dataset.yaml",
        {
            "version": 2,
            "name": "bad_splits",
            "root": "data",
            "source": {
                "format": "yolo",
                "layout": "split_dirs",
                "class_map": {0: "test_a"},
            },
            "media": {"type": "image"},
            "semantics": {"annotations": ["box"]},
            "classes": ["test_a"],
            "splits": {"type": "source"},
        },
    )
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec)
    assert "未知 split 目录" in str(excinfo.value)


def _protocol_base(tmp_path, rows, splits, query_ids, gallery_ids):
    write_jsonl(tmp_path / "query.jsonl", [{"sample_id": i} for i in query_ids])
    write_jsonl(tmp_path / "gallery.jsonl", [{"sample_id": i} for i in gallery_ids])
    protocol = {
        "query": "query.jsonl",
        "gallery": "gallery.jsonl",
        "positive_rule": "same_identity",
        "exclude_self": True,
        "eval_split": "test",
        "no_positive": "report",
    }
    return _write_case(tmp_path, rows, splits=splits, protocol=protocol)


def test_retrieval_no_positive_and_uncomputable_denominator(tmp_path):
    rows = _rows(
        "t1",
        "a1",
        "a2",
        "b1",
        "u1",
        identities={"t1": "T", "a1": "A", "a2": "A", "b1": "B", "u1": None},
    )
    spec_path = _protocol_base(
        tmp_path,
        rows,
        splits={"train": ["t1"], "test": ["a1", "a2", "b1", "u1"]},
        query_ids=["b1", "u1", "a1"],
        gallery_ids=["a2", "a1"],
    )
    dataset = build_v2_dataset(spec_path)
    protocol = dataset.retrieval
    assert protocol is not None
    report = protocol.report
    assert report["query_count"] == 3
    assert report["effective_query_count"] == 2
    assert report["uncomputable_query_count"] == 1
    assert report["positive_query_count"] == 1
    assert report["no_positive_query_ids"] == ["b1"]
    assert report["uncomputable_query_ids"] == ["u1"]
    assert report["gallery_without_identity_ids"] == []
    assert report["self_excluded_count"] == 1
    assert report["denominator"] == {
        "declared_queries": 3,
        "uncomputable_excluded": 1,
        "effective": 2,
        "no_positive_retained": 1,
    }
    codes = {item.code for item in dataset.warnings}
    assert {"no_positive_query", "uncomputable_query"} <= codes
    assert dataset.fingerprints.protocols == dataset.data_semantics.protocols_fingerprint


def test_retrieval_pair_relation_corrections_keep_denominator(tmp_path):
    rows = _rows(
        "a1",
        "a2",
        "b1",
        "c1",
        "c2",
        identities={"a1": "A", "a2": "A", "b1": "B", "c1": "C", "c2": "C"},
    )
    write_jsonl(
        tmp_path / "query.jsonl",
        [{"sample_id": sample_id} for sample_id in ("a1", "b1", "c1")],
    )
    write_jsonl(
        tmp_path / "gallery.jsonl",
        [{"sample_id": sample_id} for sample_id in ("a2", "c2", "c1")],
    )
    relations = [
        {"type": "negative_pair", "left": "a1", "right": "a2"},
        {"type": "positive_pair", "left": "a1", "right": "c2"},
        {"type": "positive_pair", "left": "b1", "right": "c1"},
        {"type": "ignore_pair", "left": "c1", "right": "c2"},
    ]
    spec_path = _write_case(
        tmp_path,
        rows,
        splits={"test": ["a1", "a2", "b1", "c1", "c2"]},
        relation_types=("positive_pair", "negative_pair", "ignore_pair"),
        relations=relations,
        protocol={
            "query": "query.jsonl",
            "gallery": "gallery.jsonl",
            "positive_rule": "same_identity",
            "exclude_self": True,
            "eval_split": "test",
            "no_positive": "report",
            "pair_relations": True,
        },
    )
    dataset = build_v2_dataset(spec_path)
    report = dataset.retrieval.report
    assert report["query_count"] == 3
    assert report["effective_query_count"] == 3
    assert report["no_positive_query_ids"] == ["c1"]
    assert report["positive_query_count"] == 2
    assert report["self_excluded_count"] == 1
    assert report["pair_relation_report"]["enabled"] is True
    assert report["pair_relation_report"]["applicable_pairs"] == {
        "positive_pair": 2,
        "negative_pair": 1,
        "ignore_pair": 1,
    }
    assert report["pair_relation_report"]["corrections"] == {
        "positive_added": 2,
        "negative_removed": 1,
        "ignore_removed": 1,
    }
    assert report["denominator"]["effective"] == 3
    assert report["denominator"]["no_positive_retained"] == 1


@pytest.mark.parametrize(
    "mutate,expected",
    [
        (lambda p: p.update({"query": "missing.jsonl"}), "文件不存在"),
        (lambda p: p.update({"query": "bad"}), "JSON"),
        (lambda p: p.update({"gallery": "empty.jsonl"}), "为空"),
        (lambda p: p.update({"gallery": "noid.jsonl"}), "未知 sample_id"),
        (lambda p: p.update({"query": "dup.jsonl"}), "重复"),
        (lambda p: p.update({"query": "train.jsonl"}), "跨基础分区"),
    ],
)
def test_retrieval_rejects_bad_query_gallery(tmp_path, mutate, expected):
    rows = _rows(
        "a1",
        "a2",
        "b1",
        "t1",
        identities={"a1": "A", "a2": "A", "b1": "B", "t1": "T"},
    )
    spec_path = _protocol_base(
        tmp_path,
        rows,
        splits={"train": ["t1"], "test": ["a1", "a2", "b1"]},
        query_ids=["a1"],
        gallery_ids=["a2", "b1"],
    )
    write_jsonl(tmp_path / "bad", [{"sample_id": "a1"}])
    (tmp_path / "bad").write_text("not json\n", encoding="utf-8")
    write_jsonl(tmp_path / "empty.jsonl", [])
    write_jsonl(tmp_path / "noid.jsonl", [{"sample_id": "ghost"}])
    write_jsonl(
        tmp_path / "dup.jsonl",
        [{"sample_id": "a1"}, {"sample_id": "a1"}],
    )
    write_jsonl(tmp_path / "train.jsonl", [{"sample_id": "t1"}])
    payload = {
        "query": "query.jsonl",
        "gallery": "gallery.jsonl",
        "positive_rule": "same_identity",
        "exclude_self": True,
        "eval_split": "test",
        "no_positive": "report",
    }
    mutate(payload)
    protocol = dict(payload)
    # Rewrite the spec's protocol block with the mutated file names.
    spec_payload = load_v2_spec(spec_path)
    raw = {
        "version": 2,
        "name": "bad_protocol",
        "root": "data",
        "source": {
            "format": "jsonl",
            "layout": "manifest",
            "manifest": "records.jsonl",
        },
        "media": {"type": "image"},
        "semantics": {"annotations": ["identity"]},
        "identities": {"namespace": "ns"},
        "splits": {"type": "manifest", "path": "splits.json"},
        "protocols": {"retrieval": protocol},
    }
    new_spec = write_yaml(tmp_path / "bad_protocol.yaml", raw)
    assert spec_payload.name == "case"
    with pytest.raises((AnnotationError, SplitError)) as excinfo:
        build_v2_dataset(new_spec)
    assert expected in str(excinfo.value)
