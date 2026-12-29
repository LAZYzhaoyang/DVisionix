# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R 公开检索 Pipeline（提取/比对/精确索引/查询/CLI）正反例。
"""S1-R public retrieval pipeline tests (synthetic v2 data only)."""

from __future__ import annotations

import copy

import pytest
import torch

from dvisionix.data.spec.v2 import generate_partition_manifest
from dvisionix.errors import ConfigError
from dvisionix.models import build_model
from dvisionix.retrieval import (
    build_index,
    compare_embeddings,
    extract_embeddings,
    query_index,
)
from tests.test_data._v2_helpers import write_image, write_jsonl, write_yaml
from tools import retrieval as retrieval_cli

pytestmark = pytest.mark.integration


def _write_case(base):
    root = base / "data"
    rows = []
    specs = [
        ("t1", "T", (10, 20, 30)),
        ("v1", "V", (40, 50, 60)),
        ("e1", "A", (70, 80, 90)),
        ("e2", "A", (80, 90, 100)),
        ("f1", "B", (110, 120, 130)),
        ("f2", "B", (120, 130, 140)),
    ]
    for sample_id, identity, color in specs:
        write_image(root / f"{sample_id}.png", size=(32, 32), color=color)
        rows.append(
            {
                "sample_id": sample_id,
                "media": {"uri": f"{sample_id}.png"},
                "identity": {"namespace": "ret", "id": identity},
            }
        )
    write_jsonl(base / "records.jsonl", rows)
    spec = write_yaml(
        base / "dvx_dataset.yaml",
        {
            "version": 2,
            "name": "pipeline_test",
            "root": "data",
            "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["identity"]},
            "identities": {"namespace": "ret"},
            "splits": {"type": "manifest", "path": "splits.json"},
        },
    )
    manifest = generate_partition_manifest(
        spec,
        {"train": ["t1"], "val": ["v1"], "test": ["e1", "e2", "f1", "f2"]},
    )
    write_yaml(base / "splits.json", manifest.to_dict())
    return spec


def _config(spec_path, *, feature_space="pipe_fs", image_size=32):
    return {
        "task_type": "retrieval",
        "experiment_name": "pipe",
        "model": {
            "type": "embedding_model",
            "backbone": {
                "type": "mobilenetv3_backbone",
                "in_channels": 3,
                "features_only": True,
                "width_mult": 0.125,
            },
            "pooling": [
                {"type": "select_level", "index": 5},
                {"type": "global_avg_pool"},
            ],
            "projection": {"type": "linear_projection", "out_features": 4},
            "normalize": {"type": "l2_normalize"},
        },
        "task": {"feature_space": feature_space, "similarity": "cosine", "recall_at": [1, 2]},
        "data": {"dataset": "dvx", "spec": str(spec_path), "image_size": image_size},
        "training": {"num_epochs": 1, "batch_size": 2, "device": "cpu", "num_workers": 0},
    }


def _checkpoint(cfg, path, *, tweak=False):
    model = build_model(copy.deepcopy(cfg["model"]))
    state = model.state_dict()
    if tweak:
        first = next(iter(state))
        state[first] = state[first] + 0.001
    torch.save(state, path)
    return model


def test_extract_headless_build_index_query_and_compare(tmp_path):
    spec = _write_case(tmp_path / "case")
    cfg = _config(spec)
    ckpt = tmp_path / "model.pt"
    _checkpoint(cfg, ckpt)

    artifact = extract_embeddings(cfg, checkpoint=str(ckpt), split="test")
    assert artifact["kind"] == "retrieval_embeddings"
    assert artifact["provenance"]["entry"] == "embed"
    assert artifact["provenance"]["embedding_dim"] == 4
    assert artifact["provenance"]["model_weights_sha256"]
    assert artifact["provenance"]["preprocessing"]["fingerprint"]
    assert [item["sample_id"] for item in artifact["records"]] == ["e1", "e2", "f1", "f2"]
    assert all(item["split"] == "test" for item in artifact["records"])
    assert all(item["identity"] for item in artifact["records"])
    assert all(len(item["embedding"]) == 4 for item in artifact["records"])

    index = build_index(artifact, output=str(tmp_path / "index.json"))
    assert index["schema_version"] == 1 and index["kind"] == "retrieval_index"
    assert index["sample_ids"] == ["e1", "e2", "f1", "f2"]
    assert index["gallery_fingerprint"] and index["index_fingerprint"]
    assert index["feature_space"] == "pipe_fs"
    assert index["preprocessing"] == artifact["provenance"]["preprocessing"]

    # Loaded index JSON is self-checked; query uses the artifact provenance.
    query = query_index(str(tmp_path / "index.json"), artifact, record_id="e1", top_k=3)
    assert query["returned_count"] == 3 and query["candidate_count"] == 4
    assert query["results"][0]["sample_id"] == "e1"
    assert all(item["matched"] is None for item in query["results"])
    # Threshold is inclusive and caller-supplied (never TAR calibration evidence).
    boundary = compare_embeddings([1.0, 0.0], [0.5, 0.8660254037844386], threshold=0.5)
    assert boundary["score"] == pytest.approx(0.5, abs=1e-12)
    assert boundary["matched"] is True
    assert boundary["threshold_semantics"] == "caller_supplied_uncalibrated"
    assert compare_embeddings([1.0, 0.0], [0.5, 0.8660254037844386])["matched"] is None

    filtered = query_index(index, artifact, record_id="e1", top_k=10, threshold=2.0)
    assert filtered["returned_count"] == 0 and filtered["matched_count"] == 0

    # images mode uses the same preprocessing/provenance; sample IDs default to file names.
    images = extract_embeddings(
        cfg,
        checkpoint=str(ckpt),
        images=[
            str(tmp_path / "case" / "data" / "e1.png"),
            str(tmp_path / "case" / "data" / "f1.png"),
        ],
    )
    assert [item["sample_id"] for item in images["records"]] == ["e1.png", "f1.png"]
    assert images["provenance"] == artifact["provenance"]
    # Artifact source paths/batch size do not enter index provenance/fingerprint.
    idx_a = build_index(artifact)
    idx_b = build_index(images)
    assert (
        idx_a["gallery_fingerprint"] != idx_b["gallery_fingerprint"]
    )  # different sample IDs/vectors

    # Pure vector query (no query provenance) is allowed.
    vec_query = query_index(index, artifact["records"][0]["embedding"], top_k=1)
    assert vec_query["results"][0]["sample_id"] == "e1"


def test_index_rejects_tampering_and_incompatible_provenance(tmp_path):
    spec = _write_case(tmp_path / "case")
    cfg = _config(spec)
    ckpt = tmp_path / "model.pt"
    _checkpoint(cfg, ckpt)
    artifact = extract_embeddings(cfg, checkpoint=str(ckpt), split="test")
    index = build_index(artifact)

    tampered = copy.deepcopy(index)
    tampered["vectors"][0][0] += 0.125
    with pytest.raises(ConfigError, match="图库指纹"):
        query_index(tampered, artifact, record_id="e1")
    with pytest.raises(ConfigError, match="retrieval_embeddings"):
        build_index({"kind": "bad"})
    broken = copy.deepcopy(index)
    broken["schema_version"] = 2
    with pytest.raises(ConfigError, match="schema_version"):
        query_index(broken, artifact, record_id="e1")
    missing = copy.deepcopy(index)
    missing.pop("provenance")
    with pytest.raises(ConfigError, match="provenance"):
        query_index(missing, artifact, record_id="e1")

    # Same dimension, different weights.
    other_ckpt = tmp_path / "other.pt"
    _checkpoint(cfg, other_ckpt, tweak=True)
    other = extract_embeddings(cfg, checkpoint=str(other_ckpt), split="test")
    assert other["provenance"]["embedding_dim"] == artifact["provenance"]["embedding_dim"]
    with pytest.raises(ConfigError, match="model_weights_sha256"):
        query_index(index, other, record_id="e1")

    # Same weights/dim, different preprocessing (size) and feature space.
    size_cfg = _config(spec, image_size=64)
    size_art = extract_embeddings(
        size_cfg, checkpoint=str(ckpt), images=[str(tmp_path / "case" / "data" / "e1.png")]
    )
    with pytest.raises(ConfigError, match="preprocessing"):
        query_index(index, size_art)
    fs_cfg = _config(spec, feature_space="other_fs")
    fs_art = extract_embeddings(
        fs_cfg, checkpoint=str(ckpt), images=[str(tmp_path / "case" / "data" / "e1.png")]
    )
    with pytest.raises(ConfigError, match="feature_space"):
        query_index(index, fs_art)

    # compare requires compatible provenance when both sides are supplied.
    with pytest.raises(ConfigError, match="model_weights_sha256"):
        compare_embeddings(
            artifact["records"][0],
            other["records"][0],
            left_provenance=artifact["provenance"],
            right_provenance=other["provenance"],
        )


def test_cli_extract_index_query_compare_and_headless_config(tmp_path):
    spec = _write_case(tmp_path / "case")
    cfg = _config(spec)
    cfg_path = tmp_path / "cfg.yaml"
    write_yaml(cfg_path, cfg)
    ckpt = tmp_path / "model.pt"
    _checkpoint(cfg, ckpt)
    art_path = tmp_path / "art.json"
    idx_path = tmp_path / "idx.json"
    assert (
        retrieval_cli.main(
            [
                "extract",
                "--config",
                str(cfg_path),
                "--checkpoint",
                str(ckpt),
                "--split",
                "test",
                "--output",
                str(art_path),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert art_path.is_file()
    assert (
        retrieval_cli.main(["index", "--embeddings", str(art_path), "--output", str(idx_path)]) == 0
    )
    assert idx_path.is_file()
    assert (
        retrieval_cli.main(
            [
                "query",
                "--index",
                str(idx_path),
                "--embeddings",
                str(art_path),
                "--id",
                "e1",
                "--top-k",
                "2",
            ]
        )
        == 0
    )
    assert (
        retrieval_cli.main(
            [
                "compare",
                "--embeddings",
                str(art_path),
                "--left",
                "e1",
                "--right",
                "f1",
                "--threshold",
                "0.1",
            ]
        )
        == 0
    )
    assert (
        retrieval_cli.main(
            [
                "extract",
                "--config",
                str(cfg_path),
                "--checkpoint",
                str(ckpt),
                "--split",
                "test",
                "--trusted",
                "--output",
                str(tmp_path / "trusted.json"),
            ]
        )
        == 0
    )
    # Unauthorized/missing split is a domain error before I/O.
    assert (
        retrieval_cli.main(
            ["extract", "--config", str(cfg_path), "--checkpoint", str(ckpt), "--split", "missing"]
        )
        == 1
    )
    assert retrieval_cli.main(["index", "--embeddings", str(tmp_path / "missing.json")]) == 1


def test_retrieval_preprocess_pipeline_and_spec_roundtrip(tmp_path):
    from dvisionix.inference.preprocess import PreprocessPipeline, PreprocessSpec
    from dvisionix.training.tasks.retrieval import build_preprocessing_spec

    image = tmp_path / "x.png"
    write_image(image, size=(32, 32), color=(1, 2, 3))
    prep = PreprocessPipeline.from_task("retrieval", 32, mean=(0.1, 0.2, 0.3), std=(0.4, 0.5, 0.6))
    tensor, meta = prep(str(image))
    assert tensor.shape == (1, 3, 32, 32) and tensor.dtype == torch.float32
    assert meta.original_size == (32, 32) and meta.processed_size == (32, 32)
    expected = build_preprocessing_spec(32, (0.1, 0.2, 0.3), (0.4, 0.5, 0.6))
    assert prep.spec.task_type == "retrieval"
    assert prep.spec.extra["fingerprint"] == expected["fingerprint"]
    assert prep.spec.extra["descriptor"] == expected["descriptor"]
    restored = PreprocessSpec.from_dict(prep.spec.to_dict())
    assert restored == prep.spec
