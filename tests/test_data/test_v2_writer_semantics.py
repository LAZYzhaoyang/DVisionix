# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 专项：三路保真、输出/报告路径保护、指纹敏感性与只读接缝。
"""Synthetic v2 tests (task-11): writer fidelity and fingerprints."""

from __future__ import annotations

import copy
import json
from dataclasses import FrozenInstanceError

import pytest
import yaml

from dvisionix.data.spec.v2 import (
    DataSemantics,
    audit_v2_dataset,
    build_v2_dataset,
    convert_v2_dataset,
    generate_partition_manifest,
    load_v2_spec,
)
from dvisionix.errors import DatasetError
from tests.test_data._v2_helpers import (
    tree_hashes,
    write_image,
    write_jsonl,
    write_yaml,
)

pytestmark = pytest.mark.unit


def _rich_case(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for name, color in (
        ("a1", (10, 20, 30)),
        ("a2", (40, 50, 60)),
        ("b1", (70, 80, 90)),
        ("c1", (100, 110, 120)),
        ("c2", (130, 140, 150)),
    ):
        write_image(root / f"{name}.png", size=(10, 8), color=color)
    rows = [
        {
            "sample_id": "a1",
            "media": {"uri": "a1.png"},
            "identity": {"namespace": "ns", "id": "A"},
            "groups": ["gA"],
            "class": 0,
            "attributes": {"view_index": 1, "side": "left"},
            "annotations": [{"type": "box", "class": 1, "box": [1, 1, 5, 5]}],
        },
        {
            "sample_id": "a2",
            "media": {"uri": "a2.png"},
            "identity": {"namespace": "ns", "id": "A"},
            "groups": ["gA"],
            "class": 1,
            "attributes": {"view_index": 2, "side": "right"},
            "annotations": [],
        },
        {
            "sample_id": "b1",
            "media": {"uri": "b1.png"},
            "identity": {"namespace": "ns", "id": "B"},
            "groups": ["gB"],
            "class": 0,
            "attributes": {"view_index": 1, "side": "left"},
            "annotations": [{"type": "box", "class": 0, "box": [2, 2, 8, 6]}],
        },
        {
            "sample_id": "c1",
            "media": {"uri": "c1.png"},
            "identity": {"namespace": "ns", "id": "C"},
            "groups": ["gC"],
            "class": 1,
            "attributes": {"view_index": 3, "side": "left"},
            "annotations": [],
        },
        {
            "sample_id": "c2",
            "media": {"uri": "c2.png"},
            "identity": {"namespace": "ns", "id": "C"},
            "groups": ["gC"],
            "class": 0,
            "attributes": {"view_index": 4, "side": "right"},
            "annotations": [],
        },
    ]
    write_jsonl(tmp_path / "records.jsonl", rows)
    write_jsonl(
        tmp_path / "relations.jsonl",
        [
            {"type": "negative_pair", "left": "a1", "right": "a2"},
            {"type": "positive_pair", "left": "a1", "right": "c2"},
            {"type": "ignore_pair", "left": "c1", "right": "c2"},
        ],
    )
    write_jsonl(tmp_path / "query.jsonl", [{"sample_id": "a1"}, {"sample_id": "c1"}])
    write_jsonl(tmp_path / "gallery.jsonl", [{"sample_id": "a2"}, {"sample_id": "c2"}])
    spec_path = write_yaml(
        tmp_path / "dvx_dataset.yaml",
        {
            "version": 2,
            "name": "rich",
            "root": "data",
            "source": {
                "format": "jsonl",
                "layout": "manifest",
                "manifest": "records.jsonl",
                "relations": "relations.jsonl",
            },
            "media": {"type": "image"},
            "semantics": {
                "annotations": ["class", "identity", "box"],
                "relations": ["positive_pair", "negative_pair", "ignore_pair"],
            },
            "classes": ["cat", "dog"],
            "identities": {"namespace": "ns"},
            "fields": {
                "view_index": {"type": "int", "min": 0, "max": 10},
                "side": {"type": "str", "enum": ["left", "right"]},
            },
            "splits": {"type": "manifest", "path": "splits.json"},
            "protocols": {
                "retrieval": {
                    "query": "query.jsonl",
                    "gallery": "gallery.jsonl",
                    "positive_rule": "same_identity",
                    "exclude_self": True,
                    "eval_split": "test",
                    "no_positive": "report",
                    "pair_relations": True,
                }
            },
            "provenance": {"origin": "synthetic-test"},
        },
    )
    manifest = generate_partition_manifest(
        spec_path,
        {"train": ["b1"], "test": ["a1", "a2", "c1", "c2"]},
    )
    write_yaml(tmp_path / "splits.json", manifest.to_dict())
    return spec_path, root


def _simple_case(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    write_image(root / "a.png")
    write_image(root / "b.png", color=(0, 255, 0))
    write_jsonl(
        tmp_path / "records.jsonl",
        [
            {"sample_id": "a", "media": {"uri": "a.png"}},
            {"sample_id": "b", "media": {"uri": "b.png"}},
        ],
    )
    spec_path = write_yaml(
        tmp_path / "dvx_dataset.yaml",
        {
            "version": 2,
            "name": "simple",
            "root": "data",
            "source": {
                "format": "jsonl",
                "layout": "manifest",
                "manifest": "records.jsonl",
            },
            "media": {"type": "image"},
            "semantics": {"annotations": []},
        },
    )
    return spec_path, root


def test_reference_copy_direct_three_way_fidelity(tmp_path):
    spec_path, root = _rich_case(tmp_path)
    source_before = tree_hashes(root)
    direct = build_v2_dataset(spec_path)
    ref = convert_v2_dataset(
        spec_path,
        tmp_path / "out_ref",
        mode="reference",
        report_path=tmp_path / "ref-report.json",
    )
    copy_result = convert_v2_dataset(
        spec_path,
        tmp_path / "out_copy",
        mode="copy",
        report_path=tmp_path / "copy-report.json",
    )
    assert tree_hashes(root) == source_before
    assert not (tmp_path / "out_ref" / "data").exists()
    assert (tmp_path / "out_copy" / "data" / "a1.png").is_file()

    ref_ds = build_v2_dataset(ref.spec_path)
    copy_ds = build_v2_dataset(copy_result.spec_path)
    assert direct.fingerprints == ref_ds.fingerprints == copy_ds.fingerprints
    assert direct.fingerprints.source == direct.split_manifest.source_fingerprint
    assert direct.fingerprints.splits == direct.split_manifest.partition_fingerprint
    assert direct.fingerprints.dataset == direct.data_semantics.dataset_fingerprint
    assert direct.split_manifest is not None
    assert direct.split_manifest == ref_ds.split_manifest == copy_ds.split_manifest
    assert (
        [r.to_dict() for r in direct.records]
        == [r.to_dict() for r in ref_ds.records]
        == [r.to_dict() for r in copy_ds.records]
    )
    assert direct.classes == ref_ds.classes == copy_ds.classes == ("cat", "dog")
    assert dict(direct.splits) == dict(ref_ds.splits) == dict(copy_ds.splits)
    assert (
        [(r.kind, r.left, r.right) for r in direct.relations]
        == [(r.kind, r.left, r.right) for r in ref_ds.relations]
        == [(r.kind, r.left, r.right) for r in copy_ds.relations]
    )
    assert direct.media_hashes == ref_ds.media_hashes == copy_ds.media_hashes
    assert direct.sample_ids == ref_ds.sample_ids == copy_ds.sample_ids
    assert direct.retrieval is not None
    for other in (ref_ds, copy_ds):
        assert other.retrieval is not None
        assert direct.retrieval.query_ids == other.retrieval.query_ids
        assert direct.retrieval.gallery_ids == other.retrieval.gallery_ids
        for key in (
            "query_count",
            "gallery_count",
            "effective_query_count",
            "no_positive_query_ids",
            "denominator",
            "pair_relation_report",
        ):
            assert direct.retrieval.report[key] == other.retrieval.report[key]
    assert direct.retrieval.report["no_positive_query_ids"] == ["c1"]

    ref_spec = load_v2_spec(ref.spec_path)
    copy_spec = load_v2_spec(copy_result.spec_path)
    assert ref_spec.root_path == root.resolve()
    assert copy_spec.root_path == (tmp_path / "out_copy" / "data").resolve()
    assert ref_spec.root != copy_spec.root
    ref_splits = yaml.safe_load((tmp_path / "out_ref" / "splits.json").read_text(encoding="utf-8"))
    copy_splits = yaml.safe_load(
        (tmp_path / "out_copy" / "splits.json").read_text(encoding="utf-8")
    )
    assert ref_splits == copy_splits == direct.split_manifest.to_dict()
    assert set(ref_splits) == {
        "version",
        "source_fingerprint",
        "partition_fingerprint",
        "seed",
        "isolate",
        "splits",
    }

    ref_report = json.loads((tmp_path / "ref-report.json").read_text(encoding="utf-8"))
    copy_report = json.loads((tmp_path / "copy-report.json").read_text(encoding="utf-8"))
    assert ref_report["conversion"]["mode"] == "reference"
    assert copy_report["conversion"]["mode"] == "copy"
    assert copy_report["conversion"]["media_copied"] == 5
    assert ref_report["fingerprints"] == direct.fingerprints.to_dict()
    assert copy_report["fingerprints"] == direct.fingerprints.to_dict()
    assert ref_report["report"]["source"]["spec_path"] == str(spec_path.resolve())
    assert tree_hashes(root) == source_before


def test_writer_output_and_report_destination_protection(tmp_path, monkeypatch):
    spec_path, root = _simple_case(tmp_path)
    source_before = tree_hashes(root)
    direct = build_v2_dataset(spec_path)
    report_before = (tmp_path / "dvx_dataset.yaml").read_bytes()

    # Output equals/includes/inside source root or is a symlink.
    for out in (
        root,
        root / "nested-out",
        tmp_path / "data" / ".." / "data" / "out",
    ):
        with pytest.raises(DatasetError):
            convert_v2_dataset(spec_path, out)
        assert not (root / "nested-out").exists()

    external_empty = tmp_path / "external_empty"
    external_empty.mkdir()
    link_out = tmp_path / "link_out"
    link_out.symlink_to(root)
    with pytest.raises(DatasetError):
        convert_v2_dataset(spec_path, link_out)
    link_out.unlink()
    link_out.symlink_to(external_empty)
    with pytest.raises(DatasetError):
        convert_v2_dataset(spec_path, link_out)
    link_out.unlink()
    assert not any(external_empty.iterdir())

    link_parent = tmp_path / "link_parent"
    link_parent.symlink_to(root)
    with pytest.raises(DatasetError):
        convert_v2_dataset(spec_path, link_parent / "out")
    link_parent.unlink()

    external_parent = tmp_path / "external_parent"
    external_parent.mkdir()
    link_external = tmp_path / "link_external"
    link_external.symlink_to(external_parent)
    with pytest.raises(DatasetError):
        convert_v2_dataset(spec_path, link_external / "out")
    assert not (external_parent / "out").exists()
    link_external.unlink()

    not_a_dir = tmp_path / "not_a_dir"
    not_a_dir.write_text("keep", encoding="utf-8")
    with pytest.raises(DatasetError):
        convert_v2_dataset(spec_path, not_a_dir / "out")
    assert not_a_dir.read_text(encoding="utf-8") == "keep"
    with pytest.raises(DatasetError):
        convert_v2_dataset(
            spec_path, tmp_path / "parent_file_out", report_path=not_a_dir / "r.json"
        )
    assert not (tmp_path / "parent_file_out").exists()
    assert not_a_dir.read_text(encoding="utf-8") == "keep"

    # Existing empty output is allowed; a second attempt must not overwrite it.
    empty_out = tmp_path / "empty_out"
    empty_out.mkdir()
    first = convert_v2_dataset(spec_path, empty_out, mode="reference")
    existing_hashes = tree_hashes(empty_out)
    with pytest.raises(DatasetError) as excinfo:
        convert_v2_dataset(spec_path, empty_out, mode="reference")
    assert "非空" in str(excinfo.value)
    assert tree_hashes(empty_out) == existing_hashes
    assert first.fingerprints == direct.fingerprints
    existing_report_with_out = tmp_path / "existing_report_with_out.json"
    existing_report_with_out.write_text("KEEP", encoding="utf-8")
    with pytest.raises(DatasetError):
        convert_v2_dataset(
            spec_path, empty_out, mode="reference", report_path=existing_report_with_out
        )
    assert tree_hashes(empty_out) == existing_hashes
    assert existing_report_with_out.read_text(encoding="utf-8") == "KEEP"
    assert tree_hashes(root) == source_before

    # Existing report targets (including empty regular files) are rejected
    # before any output is created and are never overwritten.
    empty_report = tmp_path / "existing_empty_report.json"
    empty_report.write_text("", encoding="utf-8")
    nonempty_report = tmp_path / "existing_report.json"
    nonempty_report.write_text("DO-NOT-OVERWRITE", encoding="utf-8")
    for report_path, original in (
        (empty_report, ""),
        (nonempty_report, "DO-NOT-OVERWRITE"),
    ):
        out = tmp_path / f"existing_report_out_{report_path.stem}"
        with pytest.raises(DatasetError) as excinfo:
            convert_v2_dataset(spec_path, out, report_path=report_path)
        assert "已存在" in str(excinfo.value)
        assert report_path.read_text(encoding="utf-8") == original
        assert not out.exists()
        assert tree_hashes(root) == source_before

    empty_out_report_target = tmp_path / "empty_out_report_target"
    empty_out_report_target.mkdir()
    with pytest.raises(DatasetError):
        convert_v2_dataset(spec_path, empty_out_report_target, report_path=empty_report)
    assert not any(empty_out_report_target.iterdir())
    assert empty_report.read_text(encoding="utf-8") == ""

    once_report = tmp_path / "once-report.json"
    out_once = tmp_path / "out_once"
    convert_v2_dataset(spec_path, out_once, mode="reference", report_path=once_report)
    once_report_bytes = once_report.read_bytes()
    out_after_report = tmp_path / "out_after_report"
    with pytest.raises(DatasetError) as excinfo:
        convert_v2_dataset(spec_path, out_after_report, mode="reference", report_path=once_report)
    assert "已存在" in str(excinfo.value)
    assert once_report.read_bytes() == once_report_bytes
    assert not out_after_report.exists()
    assert tree_hashes(root) == source_before

    # Report destination constraints (validation happens before output writes).
    bad_report_cases = [
        (root / "report.json", "源 root"),
        (tmp_path / "data" / ".." / "data" / "report.json", "源 root"),
        (tmp_path / "link_dir" / "report.json", "源 root"),
        (spec_path, "输入文件"),
        (tmp_path / "records.jsonl", "输入文件"),
        (tmp_path / "link_report.json", "符号链接"),
    ]
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(root)
    external_target = tmp_path / "external_target.json"
    external_target.write_text("keep", encoding="utf-8")
    link_report = tmp_path / "link_report.json"
    link_report.symlink_to(external_target)
    for report_path, expected in bad_report_cases:
        out = tmp_path / f"bad_out_{abs(hash(str(report_path))) % 100000}"
        with pytest.raises(DatasetError) as excinfo:
            convert_v2_dataset(spec_path, out, report_path=report_path)
        assert expected in str(excinfo.value)
        assert not out.exists()
        assert tree_hashes(root) == source_before
    assert external_target.read_text(encoding="utf-8") == "keep"
    link_dir.unlink()
    link_report.unlink()
    external_report_dir = tmp_path / "external_report_dir"
    external_report_dir.mkdir()
    link_external_report = tmp_path / "link_external_report"
    link_external_report.symlink_to(external_report_dir)
    with pytest.raises(DatasetError):
        convert_v2_dataset(
            spec_path,
            tmp_path / "bad_out_external_report",
            report_path=link_external_report / "report.json",
        )
    assert not (external_report_dir / "report.json").exists()
    assert not (tmp_path / "bad_out_external_report").exists()
    link_external_report.unlink()

    collision_out = tmp_path / "collision_out"
    for report_path in (
        collision_out / "records.jsonl",
        collision_out / "dvx_dataset.yaml",
        collision_out / "data" / "report.json",
        collision_out,
    ):
        with pytest.raises(DatasetError):
            convert_v2_dataset(spec_path, collision_out, report_path=report_path)
        assert not collision_out.exists()

    # Relative output resolution: inside source is rejected; independent works.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(DatasetError):
        convert_v2_dataset(spec_path, "data/out_rel")
    assert not (root / "out_rel").exists()
    rel = convert_v2_dataset(
        spec_path,
        "rel_out",
        mode="copy",
        report_path="rel_out/report.json",
    )
    assert (tmp_path / "rel_out" / "report.json").is_file()
    assert (tmp_path / "rel_out" / "data" / "a.png").is_file()
    assert rel.fingerprints == direct.fingerprints
    assert tree_hashes(root) == source_before
    assert (tmp_path / "dvx_dataset.yaml").read_bytes() == report_before


def _sensitivity_case(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for name, color in (
        ("a1", (5, 10, 15)),
        ("a2", (25, 30, 35)),
        ("b1", (45, 50, 55)),
    ):
        write_image(root / f"{name}.png", size=(10, 8), color=color)
    rows = [
        {
            "sample_id": "a1",
            "media": {"uri": "a1.png"},
            "identity": {"namespace": "ns", "id": "A"},
            "groups": ["gA"],
            "class": 0,
            "attributes": {"view_index": 1},
        },
        {
            "sample_id": "a2",
            "media": {"uri": "a2.png"},
            "identity": {"namespace": "ns", "id": "A"},
            "groups": ["gA"],
            "class": 1,
            "attributes": {"view_index": 2},
        },
        {
            "sample_id": "b1",
            "media": {"uri": "b1.png"},
            "identity": {"namespace": "ns", "id": "B"},
            "groups": ["gB"],
            "class": 0,
            "attributes": {"view_index": 1},
        },
    ]
    write_jsonl(tmp_path / "records.jsonl", rows)
    write_jsonl(
        tmp_path / "relations.jsonl",
        [{"type": "positive_pair", "left": "a1", "right": "b1"}],
    )
    write_jsonl(tmp_path / "query.jsonl", [{"sample_id": "a1"}])
    write_jsonl(tmp_path / "gallery.jsonl", [{"sample_id": "a2"}])
    spec_path = write_yaml(
        tmp_path / "dvx_dataset.yaml",
        {
            "version": 2,
            "name": "sensitivity",
            "root": "data",
            "source": {
                "format": "jsonl",
                "layout": "manifest",
                "manifest": "records.jsonl",
                "relations": "relations.jsonl",
            },
            "media": {"type": "image"},
            "semantics": {
                "annotations": ["class", "identity"],
                "relations": ["positive_pair", "negative_pair"],
            },
            "classes": ["cat", "dog"],
            "identities": {"namespace": "ns"},
            "fields": {"view_index": {"type": "int", "min": 0, "max": 10}},
            "splits": {"type": "manifest", "path": "splits.json"},
            "protocols": {
                "retrieval": {
                    "query": "query.jsonl",
                    "gallery": "gallery.jsonl",
                    "positive_rule": "same_identity",
                    "exclude_self": True,
                    "eval_split": "test",
                    "no_positive": "report",
                }
            },
        },
    )
    manifest = generate_partition_manifest(spec_path, {"train": ["b1"], "test": ["a1", "a2"]})
    write_yaml(tmp_path / "splits.json", manifest.to_dict())
    return spec_path, root, rows


def _refresh_manifest(spec_path, splits, *, seed=None, isolate=None):
    manifest = generate_partition_manifest(spec_path, splits, seed=seed, isolate=isolate)
    write_yaml(spec_path.parent / "splits.json", manifest.to_dict())
    return manifest


def test_fingerprints_are_independent_and_sensitive(tmp_path):
    spec_path, root, rows = _sensitivity_case(tmp_path)
    spec_text = spec_path.read_text(encoding="utf-8")
    relation_text = (tmp_path / "relations.jsonl").read_text(encoding="utf-8")
    query_text = (tmp_path / "query.jsonl").read_text(encoding="utf-8")
    image_a1 = (root / "a1.png").read_bytes()
    splits = {"train": ["b1"], "test": ["a1", "a2"]}
    fields = (
        "data",
        "classes",
        "records",
        "media",
        "source",
        "relations",
        "splits",
        "protocols",
        "dataset",
    )
    base = build_v2_dataset(spec_path).fingerprints

    def changed(current):
        return {field for field in fields if getattr(current, field) != getattr(base, field)}

    # Canonical attribute change -> records/data/source (source binds data+media).
    mutated = copy.deepcopy(rows)
    mutated[0]["attributes"]["view_index"] = 2
    write_jsonl(tmp_path / "records.jsonl", mutated)
    _refresh_manifest(spec_path, splits)
    fp = build_v2_dataset(spec_path).fingerprints
    assert changed(fp) == {"records", "data", "source", "dataset"}
    write_jsonl(tmp_path / "records.jsonl", rows)
    _refresh_manifest(spec_path, splits)

    # Class order change -> classes/data/source only (records use IDs).
    payload = yaml.safe_load(spec_text)
    payload["classes"] = ["dog", "cat"]
    write_yaml(spec_path, payload)
    _refresh_manifest(spec_path, splits)
    fp = build_v2_dataset(spec_path).fingerprints
    assert changed(fp) == {"classes", "data", "source", "dataset"}
    spec_path.write_text(spec_text, encoding="utf-8")
    _refresh_manifest(spec_path, splits)

    # Relation change -> relations/data/source only.
    write_jsonl(
        tmp_path / "relations.jsonl",
        [{"type": "negative_pair", "left": "a1", "right": "b1"}],
    )
    _refresh_manifest(spec_path, splits)
    fp = build_v2_dataset(spec_path).fingerprints
    assert changed(fp) == {"relations", "data", "source", "dataset"}
    (tmp_path / "relations.jsonl").write_text(relation_text, encoding="utf-8")
    _refresh_manifest(spec_path, splits)

    # Split membership change -> splits only; seed/isolate do not enter this hash.
    changed_splits = {"train": [], "test": ["a1", "a2", "b1"]}
    _refresh_manifest(spec_path, changed_splits)
    fp = build_v2_dataset(spec_path).fingerprints
    assert changed(fp) == {"splits", "dataset"}
    _refresh_manifest(spec_path, splits)

    # Media content bytes change (same dimensions/URI) -> media/source only.
    write_image(root / "a1.png", size=(10, 8), color=(222, 111, 33))
    _refresh_manifest(spec_path, splits)
    fp = build_v2_dataset(spec_path).fingerprints
    assert changed(fp) == {"media", "source", "dataset"}
    (root / "a1.png").write_bytes(image_a1)
    _refresh_manifest(spec_path, splits)

    # Query list change (source unchanged) -> protocols only.
    write_jsonl(tmp_path / "query.jsonl", [{"sample_id": "a2"}])
    fp = build_v2_dataset(spec_path).fingerprints
    assert changed(fp) == {"protocols", "dataset"}
    (tmp_path / "query.jsonl").write_text(query_text, encoding="utf-8")

    # Sample ID rename must be visible in records/media/relations/splits/protocols/source.
    renamed_rows = copy.deepcopy(rows)
    for row in renamed_rows:
        if row["sample_id"] == "a1":
            row["sample_id"] = "a1x"
    write_jsonl(tmp_path / "records.jsonl", renamed_rows)
    write_jsonl(
        tmp_path / "relations.jsonl",
        [{"type": "positive_pair", "left": "a1x", "right": "b1"}],
    )
    renamed_splits = {"train": ["b1"], "test": ["a1x", "a2"]}
    write_jsonl(tmp_path / "query.jsonl", [{"sample_id": "a1x"}])
    _refresh_manifest(spec_path, renamed_splits)
    fp = build_v2_dataset(spec_path).fingerprints
    assert changed(fp) == {
        "records",
        "media",
        "relations",
        "splits",
        "protocols",
        "source",
        "data",
        "dataset",
    }


def test_data_semantics_is_frozen_read_only_seam(tmp_path):
    spec_path, root, _rows = _sensitivity_case(tmp_path)
    dataset = build_v2_dataset(spec_path)
    semantics = dataset.data_semantics
    assert isinstance(semantics, DataSemantics)
    assert semantics.sample_ids == ("a1", "a2", "b1") == dataset.sample_ids
    assert semantics.available_splits == ("train", "test") == dataset.available_splits
    assert semantics.classes == ("cat", "dog") == semantics.class_space
    assert semantics.annotations == ("class", "identity")
    assert semantics.relation_types == ("negative_pair", "positive_pair")
    assert semantics.protocols == ("retrieval",)
    assert semantics.data_fingerprint == dataset.fingerprints.data
    assert semantics.source_fingerprint == dataset.fingerprints.source
    assert semantics.partition_fingerprint == dataset.fingerprints.splits
    assert semantics.splits_fingerprint == dataset.fingerprints.splits
    assert semantics.protocols_fingerprint == dataset.fingerprints.protocols
    assert semantics.media_fingerprint == dataset.fingerprints.media
    assert semantics.dataset_fingerprint == dataset.fingerprints.dataset
    with pytest.raises(FrozenInstanceError):
        semantics.name = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        dataset.sample_ids = ()  # type: ignore[misc]

    source_hash = tree_hashes(root)
    audit = audit_v2_dataset(spec_path)
    assert audit.ok is True
    assert audit.errors == ()
    assert audit.report["fingerprints"] == dataset.fingerprints.to_dict()
    assert tree_hashes(root) == source_hash


def test_sample_addition_and_removal_are_detected_by_fingerprints(tmp_path):
    spec_path, root, rows = _sensitivity_case(tmp_path)
    base = build_v2_dataset(spec_path).fingerprints
    splits = {"train": ["b1"], "test": ["a1", "a2"]}
    write_image(root / "b2.png", size=(10, 8), color=(99, 88, 77))
    added_rows = list(rows) + [
        {
            "sample_id": "b2",
            "media": {"uri": "b2.png"},
            "identity": {"namespace": "ns", "id": "B"},
            "groups": ["gB"],
            "class": 0,
            "attributes": {"view_index": 1},
        }
    ]
    write_jsonl(tmp_path / "records.jsonl", added_rows)
    added_splits = {"train": ["b1", "b2"], "test": ["a1", "a2"]}
    _refresh_manifest(spec_path, added_splits)
    added = build_v2_dataset(spec_path).fingerprints
    assert added.records != base.records
    assert added.media != base.media
    assert added.splits != base.splits
    assert added.data != base.data
    assert added.source != base.source
    assert added.dataset != base.dataset
    assert added.protocols == base.protocols
    assert added.relations == base.relations

    write_jsonl(tmp_path / "records.jsonl", rows)
    _refresh_manifest(spec_path, splits)
    removed = build_v2_dataset(spec_path).fingerprints
    assert removed == base
