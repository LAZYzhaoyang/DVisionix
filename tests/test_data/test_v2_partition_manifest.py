# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-D task-17：唯一版化切分清单、来源/分区绑定、隔离执行与三路规范元数据。
"""Synthetic tests for the version-2 manifest repair and shared generator."""

from __future__ import annotations

import copy

import pytest
import yaml

from dvisionix.data.spec.v2 import (
    build_v2_dataset,
    convert_v2_dataset,
    generate_partition_manifest,
)
from dvisionix.errors import SplitError
from tests.test_data._v2_helpers import (
    write_image,
    write_jsonl,
    write_yaml,
)

pytestmark = pytest.mark.unit


def _rows(*sample_ids, identities=None, groups=None):
    rows = []
    for sample_id in sample_ids:
        row = {"sample_id": sample_id, "media": {"uri": f"{sample_id}.png"}}
        identity_id = sample_id.upper() if identities is None else identities[sample_id]
        if identity_id is not None:
            row["identity"] = {"namespace": "ns", "id": identity_id}
        if groups and groups.get(sample_id):
            row["groups"] = groups[sample_id]
        rows.append(row)
    return rows


def _prepare_case(
    tmp_path,
    rows,
    *,
    fields=None,
    classes=("cat", "dog"),
    annotations=("class", "identity"),
    relation_types=(),
    relations=(),
):
    root = tmp_path / "data"
    root.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows):
        target = root / row["media"]["uri"]
        if not target.exists():
            write_image(
                target,
                size=(8, 6),
                color=(
                    (index + 1) * 31 % 256,
                    (index + 2) * 47 % 256,
                    (index + 3) * 61 % 256,
                ),
            )
    write_jsonl(tmp_path / "records.jsonl", rows)
    source = {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"}
    if relation_types:
        source["relations"] = "relations.jsonl"
        write_jsonl(tmp_path / "relations.jsonl", relations)
    payload = {
        "version": 2,
        "name": "manifest-case",
        "root": "data",
        "source": source,
        "media": {"type": "image"},
        "semantics": {
            "annotations": list(annotations),
            "relations": list(relation_types),
        },
        "classes": list(classes),
        "identities": {"namespace": "ns"},
        "splits": {"type": "manifest", "path": "splits.json"},
    }
    if fields:
        payload["fields"] = fields
    spec_path = write_yaml(tmp_path / "dvx_dataset.yaml", payload)
    return spec_path, root


def _write_manifest(spec_path, splits, **kwargs):
    manifest = generate_partition_manifest(spec_path, splits, **kwargs)
    write_yaml(spec_path.parent / "splits.json", manifest.to_dict())
    return manifest


def test_generated_manifest_is_canonical_reproducible_and_seed_independent(tmp_path):
    rows = _rows("a", "b", "c", "d", identities={"a": "A", "b": "B", "c": "C", "d": "D"})
    for row in rows:
        row["class"] = 0
        row["attributes"] = {"view_index": 1}
    spec_path, _root = _prepare_case(
        tmp_path,
        rows,
        fields={"view_index": {"type": "int", "min": 0, "max": 10}},
    )
    splits = {"train": ["a", "b"], "val": ["c", "d"]}
    assert not (tmp_path / "splits.json").exists()
    first = generate_partition_manifest(spec_path, splits)
    second = generate_partition_manifest(spec_path, splits)
    assert first == second
    assert not (tmp_path / "splits.json").exists()
    data = first.to_dict()
    assert set(data) == {
        "version",
        "source_fingerprint",
        "partition_fingerprint",
        "seed",
        "isolate",
        "splits",
    }
    assert first.version == 2
    assert first.seed is None
    assert first.isolate.to_dict() == {
        "identity": True,
        "group": True,
        "media_hash": False,
    }
    assert data["splits"] == {"train": ["a", "b"], "val": ["c", "d"]}
    write_yaml(tmp_path / "splits.json", data)
    dataset = build_v2_dataset(spec_path)
    assert dataset.split_manifest == first
    assert dataset.fingerprints.source == first.source_fingerprint
    assert dataset.fingerprints.splits == first.partition_fingerprint
    split_report = dataset.report["splits"]
    for key in ("version", "source_fingerprint", "partition_fingerprint", "seed", "isolate"):
        assert split_report[key] == data[key]
    assert split_report["manifest"] == data

    # seed and isolate policy are metadata; they do not change source/partition hashes.
    seeded = generate_partition_manifest(spec_path, splits, seed=17)
    assert seeded.source_fingerprint == first.source_fingerprint
    assert seeded.partition_fingerprint == first.partition_fingerprint
    assert seeded.seed == 17
    assert seeded.to_dict()["splits"] == first.to_dict()["splits"]
    write_yaml(tmp_path / "splits.json", seeded.to_dict())
    seeded_ds = build_v2_dataset(spec_path)
    assert seeded_ds.split_manifest == seeded
    assert seeded_ds.report["splits"]["seed"] == 17
    assert seeded_ds.fingerprints == dataset.fingerprints

    # Hand-editing only seed keeps the portability binding valid.
    hand = copy.deepcopy(seeded.to_dict())
    hand["seed"] = 99
    write_yaml(tmp_path / "splits.json", hand)
    edited_ds = build_v2_dataset(spec_path)
    assert edited_ds.split_manifest.seed == 99
    assert edited_ds.fingerprints == dataset.fingerprints


def test_generator_executes_isolation_rules(tmp_path):
    identity_dir = tmp_path / "identity"
    identity_dir.mkdir()
    cross_identity = _rows(
        "a1",
        "a2",
        identities={"a1": "A", "a2": "A"},
    )
    spec_path, _root = _prepare_case(identity_dir, cross_identity)
    with pytest.raises(SplitError) as excinfo:
        generate_partition_manifest(spec_path, {"train": ["a1"], "val": ["a2"]})
    assert "身份跨基础分区" in str(excinfo.value)

    allowed = generate_partition_manifest(
        spec_path,
        {"train": ["a1"], "val": ["a2"]},
        isolate={"identity": False, "group": False, "media_hash": False},
    )
    assert allowed.isolate.identity is False
    write_yaml(identity_dir / "splits.json", allowed.to_dict())
    dataset = build_v2_dataset(spec_path)
    assert any(item.code == "identity_cross_split_allowed" for item in dataset.warnings)

    group_dir = tmp_path / "group"
    group_dir.mkdir()
    cross_group = _rows(
        "g1",
        "g2",
        identities={"g1": "I1", "g2": "I2"},
        groups={"g1": ["shared"], "g2": ["shared"]},
    )
    spec_path, _root = _prepare_case(group_dir, cross_group)
    with pytest.raises(SplitError) as excinfo:
        generate_partition_manifest(spec_path, {"train": ["g1"], "val": ["g2"]})
    assert "组跨基础分区" in str(excinfo.value)

    media_dir = tmp_path / "media"
    media_dir.mkdir()
    media_rows = _rows("x", "y", identities={"x": "X", "y": "Y"})
    spec_path, root = _prepare_case(media_dir, media_rows)
    root.joinpath("y.png").write_bytes((root / "x.png").read_bytes())
    with pytest.raises(SplitError) as excinfo:
        generate_partition_manifest(
            spec_path,
            {"train": ["x"], "val": ["y"]},
            isolate={"identity": True, "group": True, "media_hash": True},
        )
    assert "严格媒体内容隔离失败" in str(excinfo.value)


def test_manifest_rejects_stale_same_id_annotation_media_class_relation_and_partition(tmp_path):
    rows = _rows("a", "b", "c", "d", identities={"a": "A", "b": "B", "c": "C", "d": "D"})
    for row in rows:
        row["class"] = 0
        row["attributes"] = {"view_index": 1}
    spec_path, root = _prepare_case(
        tmp_path,
        rows,
        fields={"view_index": {"type": "int", "min": 0, "max": 10}},
        relation_types=("positive_pair", "negative_pair"),
        relations=[{"type": "positive_pair", "left": "a", "right": "b"}],
    )
    splits = {"train": ["a", "b"], "val": ["c", "d"]}
    manifest = _write_manifest(spec_path, splits)
    build_v2_dataset(spec_path)
    spec_text = spec_path.read_text(encoding="utf-8")
    records_text = (tmp_path / "records.jsonl").read_text(encoding="utf-8")
    relation_text = (tmp_path / "relations.jsonl").read_text(encoding="utf-8")
    media_bytes = (root / "a.png").read_bytes()

    # Same-ID annotation change.
    mutated = copy.deepcopy(rows)
    mutated[0]["attributes"]["view_index"] = 9
    write_jsonl(tmp_path / "records.jsonl", mutated)
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec_path)
    assert "source_fingerprint" in str(excinfo.value)
    assert "陈旧" in str(excinfo.value)
    (tmp_path / "records.jsonl").write_text(records_text, encoding="utf-8")
    build_v2_dataset(spec_path)

    # Same-ID media content change.
    write_image(root / "a.png", size=(8, 6), color=(200, 10, 10))
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec_path)
    assert "source_fingerprint" in str(excinfo.value)
    (root / "a.png").write_bytes(media_bytes)
    build_v2_dataset(spec_path)

    # Class order change.
    payload = yaml.safe_load(spec_text)
    payload["classes"] = ["dog", "cat"]
    write_yaml(spec_path, payload)
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec_path)
    assert "source_fingerprint" in str(excinfo.value)
    spec_path.write_text(spec_text, encoding="utf-8")
    build_v2_dataset(spec_path)

    # Relation change.
    write_jsonl(
        tmp_path / "relations.jsonl",
        [{"type": "negative_pair", "left": "a", "right": "b"}],
    )
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec_path)
    assert "source_fingerprint" in str(excinfo.value)
    (tmp_path / "relations.jsonl").write_text(relation_text, encoding="utf-8")
    build_v2_dataset(spec_path)

    # Partition membership change with stale partition fingerprint.
    edited = copy.deepcopy(manifest.to_dict())
    edited["splits"] = {"train": ["a", "c"], "val": ["b", "d"]}
    write_yaml(tmp_path / "splits.json", edited)
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec_path)
    assert "partition_fingerprint" in str(excinfo.value)
    write_yaml(tmp_path / "splits.json", manifest.to_dict())
    build_v2_dataset(spec_path)


def test_group_ratio_manifest_metadata_and_three_way_writer(tmp_path):
    rows = []
    for identity in ("A", "B", "C", "D"):
        for view in (0, 1):
            sample_id = f"{identity.lower()}{view}"
            rows.append(
                {
                    "sample_id": sample_id,
                    "media": {"uri": f"{sample_id}.png"},
                    "identity": {"namespace": "ns", "id": identity},
                    "groups": [f"g-{identity}"],
                }
            )
    root = tmp_path / "data"
    root.mkdir()
    for index, row in enumerate(rows):
        write_image(
            root / row["media"]["uri"],
            size=(8, 6),
            color=(index * 11 % 256, index * 17 % 256, index * 23 % 256),
        )
    write_jsonl(tmp_path / "records.jsonl", rows)
    spec_path = write_yaml(
        tmp_path / "dvx_dataset.yaml",
        {
            "version": 2,
            "name": "group-writer",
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
                "seed": 23,
            },
        },
    )
    direct = build_v2_dataset(spec_path)
    assert direct.split_manifest is not None
    assert direct.split_manifest.seed == 23
    assert direct.split_manifest.source_fingerprint == direct.fingerprints.source
    assert direct.split_manifest.partition_fingerprint == direct.fingerprints.splits
    assert direct.report["splits"]["manifest"] == direct.split_manifest.to_dict()
    assert direct.report["splits"]["isolate"] == {
        "identity": True,
        "group": True,
        "media_hash": False,
    }
    ref = convert_v2_dataset(
        spec_path,
        tmp_path / "out_ref",
        mode="reference",
        report_path=tmp_path / "ref-report.json",
    )
    copy = convert_v2_dataset(
        spec_path,
        tmp_path / "out_copy",
        mode="copy",
        report_path=tmp_path / "copy-report.json",
    )
    ref_ds = build_v2_dataset(ref.spec_path)
    copy_ds = build_v2_dataset(copy.spec_path)
    assert direct.fingerprints == ref_ds.fingerprints == copy_ds.fingerprints
    assert direct.split_manifest == ref_ds.split_manifest == copy_ds.split_manifest
    for out in (tmp_path / "out_ref", tmp_path / "out_copy"):
        generated = yaml.safe_load((out / "splits.json").read_text(encoding="utf-8"))
        assert generated == direct.split_manifest.to_dict()
        assert generated["seed"] == 23
