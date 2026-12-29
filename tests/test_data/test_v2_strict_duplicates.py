# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-D task-17：v2 YAML/JSON/JSONL 重复映射键严格拒绝（含嵌套与定位）。
"""Strict duplicate-key regression tests for v2 only."""

from __future__ import annotations

import pytest

from dvisionix.data.spec.v2 import (
    build_v2_dataset,
    generate_partition_manifest,
    load_v2_spec,
)
from dvisionix.errors import AnnotationError, DatasetSpecError, SplitError
from tests.test_data._v2_helpers import (
    write_image,
    write_jsonl,
    write_yaml,
)

pytestmark = pytest.mark.unit


def _flat_spec(tmp_path, payload: dict):
    root = tmp_path / "data"
    write_image(root / "a.png")
    return write_yaml(tmp_path / "dvx_dataset.yaml", payload)


def test_yaml_spec_duplicate_keys_rejected_with_path_line_field(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.png")
    cases = [
        (
            "version",
            "version: 1\nversion: 2\nname: dup\nroot: data\n"
            "source: {format: folder, layout: flat}\n"
            "media: {type: image}\nsemantics: {annotations: []}\n",
            2,
            "version",
        ),
        (
            "name",
            "version: 2\nname: first\nname: second\nroot: data\n"
            "source: {format: folder, layout: flat}\n"
            "media: {type: image}\nsemantics: {annotations: []}\n",
            3,
            "name",
        ),
        (
            "nested_format",
            "version: 2\nname: dup\nroot: data\nsource:\n"
            "  format: csv\n  format: jsonl\n  layout: manifest\n"
            "  manifest: records.jsonl\n"
            "media: {type: image}\nsemantics: {annotations: []}\n",
            6,
            "source.format",
        ),
    ]
    for name, text, line, field in cases:
        path = tmp_path / f"dup-{name}.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(DatasetSpecError) as excinfo:
            load_v2_spec(path)
        message = str(excinfo.value)
        assert "重复映射键" in message
        assert field in message
        assert f"{path.resolve()}:{line}:" in message


def test_yaml_manifest_duplicate_train_key_rejected_with_location(tmp_path):
    root = tmp_path / "data"
    for name in ("a", "b", "c", "d"):
        write_image(root / f"{name}.png")
    write_jsonl(
        tmp_path / "records.jsonl",
        [{"sample_id": name, "media": {"uri": f"{name}.png"}} for name in ("a", "b", "c", "d")],
    )
    spec_path = write_yaml(
        tmp_path / "dvx_dataset.yaml",
        {
            "version": 2,
            "name": "dup-manifest",
            "root": "data",
            "source": {
                "format": "jsonl",
                "layout": "manifest",
                "manifest": "records.jsonl",
            },
            "media": {"type": "image"},
            "semantics": {"annotations": []},
            "splits": {"type": "manifest", "path": "splits.json"},
        },
    )
    zeros = "sha256:" + "0" * 64
    manifest_path = tmp_path / "splits.json"
    manifest_path.write_text(
        f"version: 2\nsource_fingerprint: {zeros}\n"
        f"partition_fingerprint: {zeros}\nseed: null\n"
        "isolate:\n  identity: true\n  group: true\n  media_hash: false\n"
        "splits:\n  train: [a]\n  train: [b]\n  val: [c, d]\n",
        encoding="utf-8",
    )
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec_path)
    message = str(excinfo.value)
    assert "重复映射键" in message
    assert "splits.train" in message
    assert f"{manifest_path.resolve()}:11:" in message


def _jsonl_dataset(tmp_path, records_line: str, *, extra=None):
    root = tmp_path / "data"
    write_image(root / "a.png")
    write_image(root / "b.png", color=(0, 255, 0))
    write_jsonl(tmp_path / "records.jsonl", [])
    (tmp_path / "records.jsonl").write_text(records_line, encoding="utf-8")
    payload = {
        "version": 2,
        "name": "dup-jsonl",
        "root": "data",
        "source": {
            "format": "jsonl",
            "layout": "manifest",
            "manifest": "records.jsonl",
        },
        "media": {"type": "image"},
        "semantics": {"annotations": []},
    }
    if extra:
        payload.update(extra)
    return write_yaml(tmp_path / "dvx_dataset.yaml", payload)


@pytest.mark.parametrize(
    "line,field",
    [
        ('{"sample_id":"a","sample_id":"b","media":{"uri":"a.png"}}\n', "sample_id"),
        ('{"sample_id":"a","media":{"uri":"a.png","uri":"b.png"}}\n', "media.uri"),
        (
            '{"sample_id":"a","media":{"uri":"a.png"},'
            '"attributes":{"view_index":1,"view_index":2}}\n',
            "attributes.view_index",
        ),
    ],
)
def test_jsonl_record_duplicate_keys_rejected_with_line_field(tmp_path, line, field):
    extra = None
    if field == "attributes.view_index":
        extra = {"fields": {"view_index": {"type": "int", "min": 0, "max": 10}}}
    spec_path = _jsonl_dataset(tmp_path, line, extra=extra)
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec_path)
    message = str(excinfo.value)
    assert "重复映射键" in message
    assert field in message
    assert "records.jsonl:1" in message


def test_jsonl_query_duplicate_key_rejected_with_line_field(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.png")
    write_image(root / "b.png")
    rows = [
        {"sample_id": "a", "media": {"uri": "a.png"}, "identity": {"namespace": "ns", "id": "A"}},
        {"sample_id": "b", "media": {"uri": "b.png"}, "identity": {"namespace": "ns", "id": "B"}},
    ]
    write_jsonl(tmp_path / "records.jsonl", rows)
    write_jsonl(tmp_path / "gallery.jsonl", [{"sample_id": "b"}])
    (tmp_path / "query.jsonl").write_text('{"sample_id":"a","sample_id":"b"}\n', encoding="utf-8")
    spec_path = write_yaml(
        tmp_path / "dvx_dataset.yaml",
        {
            "version": 2,
            "name": "dup-query",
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
    manifest = generate_partition_manifest(spec_path, {"test": ["a", "b"]})
    write_yaml(tmp_path / "splits.json", manifest.to_dict())
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec_path)
    message = str(excinfo.value)
    assert "重复映射键" in message
    assert "sample_id" in message
    assert "query.jsonl:1" in message


def test_jsonl_relation_duplicate_key_rejected_with_line_field(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.png")
    write_image(root / "b.png")
    rows = [
        {"sample_id": "a", "media": {"uri": "a.png"}, "identity": {"namespace": "ns", "id": "A"}},
        {"sample_id": "b", "media": {"uri": "b.png"}, "identity": {"namespace": "ns", "id": "B"}},
    ]
    write_jsonl(tmp_path / "records.jsonl", rows)
    (tmp_path / "relations.jsonl").write_text(
        '{"type":"positive_pair","left":"a","left":"b","right":"b"}\n',
        encoding="utf-8",
    )
    spec_path = write_yaml(
        tmp_path / "dvx_dataset.yaml",
        {
            "version": 2,
            "name": "dup-relation",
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
                "relations": ["positive_pair"],
            },
            "identities": {"namespace": "ns"},
        },
    )
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec_path)
    message = str(excinfo.value)
    assert "重复映射键" in message
    assert "left" in message
    assert "relations.jsonl:1" in message
