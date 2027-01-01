# -*- coding: utf-8 -*-
"""包/清单/依赖/图签名负向校验：固定结构严格类型、路径/摘要、依赖与巨大 JSON 整数。"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
import os
import shutil
import stat

import _package_fixture as fixture
import _test_utils as util
import pytest

import dvx_runtime
import dvx_runtime._package as package_module
from dvx_runtime._schema import is_finite_float, is_finite_number, strict_equal
from dvx_runtime._verify import verify_package

HUGE = 10**400


def _build(tmp_path, task_type="classification", name="pkg"):
    root = str(tmp_path / name)
    fixture.make_package(root, task_type)
    return root


def _load_error(root):
    with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
        session = dvx_runtime.load(root)
        session.close()
    return excinfo.value


def _expect(root, *, stage, field=None):
    exc = _load_error(root)
    assert exc.stage == stage, f"stage={exc.stage!r} message={exc.message!r}"
    if field is not None:
        assert exc.field == field, f"field={exc.field!r} message={exc.message!r}"
    assert exc.message and (exc.expected is not None or exc.hint is not None)
    return exc


def _set(*path, value):
    def mutate(manifest):
        target = manifest
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


def _delete(*path):
    def mutate(manifest):
        target = manifest
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return mutate


def _rename_entry_output(entry_name, old_name, new_name):
    """同时改输出张量名与 output_path_map 键，避免先被清单结构检查拦下。"""

    def mutate(manifest):
        entry = manifest["entries"][entry_name]
        entry["outputs"][0]["name"] = new_name
        entry["output_path_map"] = {new_name: "output"}

    return mutate


# ---------------------------------------------------------------------------
# 单元：数值/严格比较原语
# ---------------------------------------------------------------------------
def test_numeric_helpers_never_raise_on_huge_ints():
    assert is_finite_number(HUGE) is False
    assert is_finite_number(-HUGE) is False
    assert is_finite_number(True) is False
    assert is_finite_number(1) is True
    assert is_finite_number(1.5) is True
    assert is_finite_float(1.5) is True
    assert is_finite_float(1) is False
    assert is_finite_float(True) is False
    assert is_finite_float(float("nan")) is False
    assert is_finite_float(float("inf")) is False
    assert strict_equal(True, True) and not strict_equal(1, True)
    assert strict_equal(1, 1) and not strict_equal(1.0, 1)
    assert strict_equal(1.0, 1.0) and not strict_equal(True, 1.0)
    assert strict_equal([False], [False]) and not strict_equal([0], [False])
    assert not strict_equal({"a": 1}, {"a": True})
    assert strict_equal({"a": [1, 2.0]}, {"a": [1, 2.0]})


# ---------------------------------------------------------------------------
# 清单结构 / 固定结构严格类型
# ---------------------------------------------------------------------------
MANIFEST_CASES = [
    pytest.param(
        "classification", _delete("entries"), "manifest", "manifest", id="missing-root-key"
    ),
    pytest.param(
        "classification", _set("extra", value=1), "manifest", "manifest", id="unknown-root-key"
    ),
    pytest.param("classification", _set("kind", value="other"), "manifest", "kind", id="kind"),
    pytest.param(
        "classification",
        _set("schema_version", value=True),
        "manifest",
        "schema_version",
        id="schema-bool",
    ),
    pytest.param(
        "classification",
        _set("schema_version", value=1.0),
        "manifest",
        "schema_version",
        id="schema-float",
    ),
    pytest.param(
        "classification",
        _set("task_type", value="bogus"),
        "manifest",
        "task_type",
        id="task-unknown",
    ),
    pytest.param(
        "classification",
        _set("task_type", value="instance_segmentation"),
        "manifest",
        "task_type",
        id="task-unknown-outside-v1",
    ),
    pytest.param(
        "classification",
        _set("model_id", value="sha256:abc"),
        "manifest",
        "model_id",
        id="model-id",
    ),
    pytest.param(
        "classification",
        _set("weights_id", value="sha256:abc"),
        "manifest",
        "weights_id",
        id="weights-id",
    ),
    pytest.param(
        "classification",
        _set("bounds", "B", value=[1, 5]),
        "manifest",
        "bounds.B",
        id="bounds-value",
    ),
    pytest.param(
        "classification",
        _set("bounds", "B", value=[1.0, 4]),
        "manifest",
        "bounds.B",
        id="bounds-float",
    ),
    pytest.param(
        "classification",
        _set("bounds", "B", value=[True, 4]),
        "manifest",
        "bounds.B",
        id="bounds-bool",
    ),
    pytest.param(
        "classification",
        _set("entries", "predict", "graph", value="model/other.onnx"),
        "manifest",
        "entries.predict.graph",
        id="graph-path-fixed",
    ),
    pytest.param(
        "classification",
        _set("entries", "predict", "opset", value=17.0),
        "manifest",
        "entries.predict.opset",
        id="opset-float",
    ),
    pytest.param(
        "classification",
        _set("entries", "predict", "opset", value=True),
        "manifest",
        "entries.predict.opset",
        id="opset-bool",
    ),
    pytest.param(
        "classification",
        _set("entries", "predict", "inputs", 0, "name", value="input"),
        "manifest",
        "entries.predict.inputs[0]",
        id="input-name",
    ),
    pytest.param(
        "classification",
        _set("entries", "predict", "inputs", 0, "semantic", value="rgb"),
        "algorithms",
        "entries.inputs[0].semantic",
        id="input-semantic",
    ),
    pytest.param(
        "classification",
        _set("entries", "predict", "inputs", 0, "dtype", value="float16"),
        "manifest",
        "entries.predict.inputs[0].dtype",
        id="input-dtype",
    ),
    pytest.param(
        "classification",
        _rename_entry_output("predict", "output", "logits"),
        "algorithms",
        "entries.outputs[0]",
        id="output-name",
    ),
    pytest.param(
        "classification",
        _set("entries", "predict", "outputs", 0, "axes", value="ND"),
        "algorithms",
        "entries.outputs[0]",
        id="output-axes",
    ),
    pytest.param(
        "classification",
        _set("entries", "predict", "outputs", 0, "semantic", value="probs"),
        "algorithms",
        "entries.outputs[0]",
        id="output-semantic",
    ),
    pytest.param(
        "classification",
        _set("entries", "predict", "outputs", 0, "shape", value=["B", 4.0]),
        "manifest",
        "entries.predict.outputs[0].shape[1]",
        id="output-shape-float",
    ),
    pytest.param(
        "classification",
        _set("entries", "predict", "output_path_map", value={"logits": "output"}),
        "manifest",
        "entries.predict.output_path_map",
        id="output-map-keys",
    ),
    pytest.param(
        "retrieval",
        _set("entries", "embed", "outputs", 0, "axes", value="NC"),
        "algorithms",
        "entries.outputs[0]",
        id="retrieval-output-axes",
    ),
    pytest.param(
        "retrieval",
        _rename_entry_output("embed", "embedding", "output"),
        "algorithms",
        "entries.outputs[0]",
        id="retrieval-output-name",
    ),
    # preprocess 固定结构：值 + 精确 JSON 类型
    pytest.param(
        "classification",
        _set("preprocess", "version", value=True),
        "manifest",
        "preprocess.version",
        id="pre-version-bool",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "version", value=2),
        "algorithms",
        "preprocess.version",
        id="pre-version",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "algorithm", value="other"),
        "algorithms",
        "preprocess.algorithm",
        id="pre-algorithm",
    ),
    pytest.param(
        "classification",
        _set(
            "preprocess", "order", value=list(reversed(fixture.PREPROCESS_ORDER["classification"]))
        ),
        "algorithms",
        "preprocess.order",
        id="pre-order",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "decode", "bgr_to_rgb", value=1),
        "algorithms",
        "preprocess.params.decode.bgr_to_rgb",
        id="decode-bgr-to-rgb-int",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "decode", "library", value="PIL"),
        "algorithms",
        "preprocess.params.decode.library",
        id="decode-library",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "resize", "antialias", value=0),
        "algorithms",
        "preprocess.params.resize",
        id="resize-antialias-int",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "pad", "enabled", value=0),
        "algorithms",
        "preprocess.params.pad",
        id="pad-enabled-int",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "crop", "enabled", value=1),
        "algorithms",
        "preprocess.params.crop",
        id="crop-enabled-int",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "crop", "identity", value=1),
        "algorithms",
        "preprocess.params.crop",
        id="crop-identity-int",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "crop", "size_hw", value=[fixture.SIZE, float(fixture.SIZE)]),
        "algorithms",
        "preprocess.params.crop",
        id="crop-size-float",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "geometry", "letterbox", value=0),
        "algorithms",
        "preprocess.params.geometry",
        id="geometry-letterbox-int",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "geometry", "offset_hw", value=[False, False]),
        "algorithms",
        "preprocess.params.geometry",
        id="geometry-offset-bool",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "geometry", "scale", value="stretch"),
        "algorithms",
        "preprocess.params.geometry",
        id="geometry-scale",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "size_hw", value=[fixture.SIZE, float(fixture.SIZE)]),
        "algorithms",
        "preprocess.params.size_hw",
        id="size-hw-float",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "antialias", value=0),
        "algorithms",
        "preprocess.params.antialias",
        id="top-antialias-int",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "source_color", value="RGB"),
        "algorithms",
        "preprocess.params.source_color",
        id="source-color",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "layout", value="HWC"),
        "algorithms",
        "preprocess.params.layout",
        id="layout",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "dtype", value="float16"),
        "algorithms",
        "preprocess.params.dtype",
        id="pre-dtype",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "mean", value=[1, 0.456, 0.406]),
        "algorithms",
        "preprocess.params.mean",
        id="mean-int",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "mean", value=[HUGE, 0.456, 0.406]),
        "algorithms",
        "preprocess.params.mean",
        id="mean-huge-int",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "std", value=[1, 0.224, 0.225]),
        "algorithms",
        "preprocess.params.std",
        id="std-int",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "std", value=[0.0, 0.224, 0.225]),
        "algorithms",
        "preprocess.params.std",
        id="std-zero",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "scale", value=0.0),
        "algorithms",
        "preprocess.params.scale",
        id="scale-zero",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "scale", value=HUGE),
        "algorithms",
        "preprocess.params.scale",
        id="scale-huge-int",
    ),
    pytest.param(
        "classification",
        _set("preprocess", "params", "scale", value=255),
        "algorithms",
        "preprocess.params.scale",
        id="scale-int",
    ),
    # postprocess 固定结构
    pytest.param(
        "classification",
        _set("postprocess", "version", value=2),
        "algorithms",
        "postprocess.version",
        id="post-version",
    ),
    pytest.param(
        "classification",
        _set("postprocess", "algorithm", value="other"),
        "algorithms",
        "postprocess.algorithm",
        id="post-algorithm",
    ),
    pytest.param(
        "classification",
        _set(
            "postprocess",
            "order",
            value=list(reversed(fixture.POSTPROCESS_ORDER["classification"])),
        ),
        "algorithms",
        "postprocess.order",
        id="post-order",
    ),
    pytest.param(
        "classification",
        _set("postprocess", "params", "class_axis", value=-1.0),
        "algorithms",
        "postprocess.params.class_axis",
        id="class-axis-float",
    ),
    pytest.param(
        "classification",
        _set("postprocess", "params", "top_k_max", value=5.0),
        "algorithms",
        "postprocess.params.top_k_max",
        id="topk-float",
    ),
    pytest.param(
        "classification",
        _set("postprocess", "params", "top_k_max", value=HUGE),
        "algorithms",
        "postprocess.params.top_k_max",
        id="topk-huge-int",
    ),
    pytest.param(
        "classification",
        _set("postprocess", "params", "tie_break", value="first"),
        "algorithms",
        "postprocess.params.tie_break",
        id="tie-break",
    ),
    pytest.param(
        "classification",
        _set("postprocess", "params", "input", value="logits"),
        "algorithms",
        "postprocess.params.input",
        id="post-input",
    ),
    pytest.param(
        "classification",
        _set("postprocess", "params", "probability_tolerance", value={"atol": 0, "rtol": 1e-4}),
        "algorithms",
        "postprocess.params.probability_tolerance",
        id="probability-tolerance-int",
    ),
    pytest.param(
        "classification",
        _set("postprocess", "params", "probability_tolerance", value={"atol": HUGE, "rtol": 1e-4}),
        "algorithms",
        "postprocess.params.probability_tolerance",
        id="probability-tolerance-huge-int",
    ),
    pytest.param(
        "classification",
        _set(
            "postprocess",
            "params",
            "probability_tolerance",
            value={"atol": 1e-5, "rtol": 1e-4, "extra": 0.0},
        ),
        "algorithms",
        "postprocess.params.probability_tolerance",
        id="probability-tolerance-extra",
    ),
    pytest.param(
        "classification",
        _set("postprocess", "params", "extra", value=1),
        "algorithms",
        "postprocess.params",
        id="post-extra-param",
    ),
    pytest.param(
        "retrieval",
        _set("postprocess", "params", "input", value="output"),
        "algorithms",
        "postprocess.params.input",
        id="retrieval-post-input",
    ),
    pytest.param(
        "retrieval",
        _set("postprocess", "params", "feature_space", value=""),
        "algorithms",
        "postprocess.params.feature_space",
        id="retrieval-feature-space-empty",
    ),
    pytest.param(
        "retrieval",
        _set("postprocess", "params", "feature_space", value="other_space"),
        "provenance",
        "provenance.legacy.s1r.feature_space",
        id="retrieval-feature-space-mismatch",
    ),
    pytest.param(
        "retrieval",
        _set("postprocess", "params", "embedding_dim", value=3.0),
        "algorithms",
        "postprocess.params.embedding_dim",
        id="retrieval-dim-float",
    ),
    pytest.param(
        "retrieval",
        _set("postprocess", "params", "embedding_dim", value=HUGE),
        "algorithms",
        "postprocess.params.embedding_dim",
        id="retrieval-dim-huge",
    ),
    pytest.param(
        "retrieval",
        _set("postprocess", "params", "normalization", value="none"),
        "algorithms",
        "postprocess.params.normalization",
        id="retrieval-normalization",
    ),
    pytest.param(
        "retrieval",
        _set("postprocess", "params", "similarity", value="dot"),
        "algorithms",
        "postprocess.params.similarity",
        id="retrieval-similarity",
    ),
    pytest.param(
        "retrieval",
        _set("postprocess", "params", "norm_target", value=True),
        "algorithms",
        "postprocess.params.norm_target",
        id="norm-target-bool",
    ),
    pytest.param(
        "retrieval",
        _set("postprocess", "params", "norm_target", value=HUGE),
        "algorithms",
        "postprocess.params.norm_target",
        id="norm-target-huge-int",
    ),
    pytest.param(
        "retrieval",
        _set("postprocess", "params", "norm_target", value=1),
        "algorithms",
        "postprocess.params.norm_target",
        id="norm-target-int",
    ),
    pytest.param(
        "retrieval",
        _set("postprocess", "params", "norm_tolerance", value={"atol": 1e-5, "rtol": 1}),
        "algorithms",
        "postprocess.params.norm_tolerance",
        id="norm-tolerance-int",
    ),
    # provenance / legacy
    pytest.param(
        "classification",
        _set("provenance", "model_weights_scope", value="other"),
        "provenance",
        "provenance.model_weights_scope",
        id="provenance-scope",
    ),
    pytest.param(
        "classification",
        _set("provenance", "producer_version", value="9.9.9"),
        "provenance",
        "provenance.producer_version",
        id="provenance-producer-version",
    ),
    pytest.param(
        "classification",
        _set("provenance", "preprocess_sha256", value="0" * 64),
        "provenance",
        "provenance.preprocess_sha256",
        id="provenance-preprocess-sha",
    ),
    pytest.param(
        "classification",
        _set("provenance", "legacy", value={"s1r": {}}),
        "provenance",
        "provenance.legacy",
        id="legacy-on-classification",
    ),
    pytest.param(
        "retrieval",
        _delete("provenance", "legacy"),
        "provenance",
        "provenance.legacy",
        id="legacy-missing",
    ),
    pytest.param(
        "retrieval",
        _set("provenance", "legacy", "s1r", "schema_version", value=2),
        "provenance",
        "provenance.legacy.s1r.schema_version",
        id="legacy-schema-version",
    ),
    pytest.param(
        "retrieval",
        _set("provenance", "legacy", "s1r", "entry", value="predict"),
        "provenance",
        "provenance.legacy.s1r.entry",
        id="legacy-entry",
    ),
    pytest.param(
        "retrieval",
        _set("provenance", "legacy", "s1r", "embedding_dim", value=3.0),
        "provenance",
        "provenance.legacy.s1r.embedding_dim",
        id="legacy-dim-float",
    ),
    pytest.param(
        "retrieval",
        _set(
            "provenance",
            "legacy",
            "s1r",
            "training_head_included_in_weight_fingerprint",
            value=False,
        ),
        "provenance",
        "provenance.legacy.s1r.training_head_included_in_weight_fingerprint",
        id="legacy-head-flag",
    ),
    pytest.param(
        "retrieval",
        _set("provenance", "legacy", "s1r", "preprocessing", "fingerprint", value="0" * 64),
        "provenance",
        "provenance.legacy.s1r.preprocessing.fingerprint",
        id="legacy-fingerprint",
    ),
    pytest.param(
        "retrieval",
        _set("provenance", "legacy", "s1r", "model_id", value="EmbeddingModel:deadbeef"),
        "provenance",
        "provenance.legacy.s1r.model_id",
        id="legacy-model-id",
    ),
    pytest.param(
        "retrieval",
        _set("provenance", "legacy", "s1r", "normalization", value="none"),
        "provenance",
        "provenance.legacy.s1r.similarity",
        id="legacy-normalization",
    ),
    # dependencies
    pytest.param(
        "classification",
        _set("dependencies", "runtime", "version", value="9.9.9"),
        "dependencies",
        "dependencies.runtime.version",
        id="dependency-runtime-version",
    ),
    pytest.param(
        "classification",
        _set("dependencies", "python", value="3.10"),
        "dependencies",
        "dependencies.python",
        id="dependency-python",
    ),
    pytest.param(
        "classification",
        _set("dependencies", "os", value="darwin"),
        "dependencies",
        "dependencies.os",
        id="dependency-os",
    ),
    pytest.param(
        "classification",
        _set("dependencies", "arch", value="arm64"),
        "dependencies",
        "dependencies.arch",
        id="dependency-arch",
    ),
    pytest.param(
        "classification",
        _set("dependencies", "provider", value="CUDAExecutionProvider"),
        "dependencies",
        "dependencies.provider",
        id="dependency-provider",
    ),
    pytest.param(
        "classification",
        _set("dependencies", "precision", value="float16"),
        "dependencies",
        "dependencies.precision",
        id="dependency-precision",
    ),
    pytest.param(
        "classification",
        _delete("dependencies", "distributions", "protobuf"),
        "dependencies",
        "dependencies.distributions",
        id="dependency-missing-declared",
    ),
    pytest.param(
        "classification",
        _set("dependencies", "distributions", "opencv-python", value="5.0.0.93"),
        "dependencies",
        "dependencies.distributions",
        id="dependency-gui-declared",
    ),
    pytest.param(
        "classification",
        _delete("dependencies", "distributions", "opencv-python-headless"),
        "dependencies",
        "dependencies.distributions",
        id="dependency-headless-missing",
    ),
]


@pytest.mark.parametrize("task_type,mutator,stage,field", MANIFEST_CASES)
def test_manifest_validation(tmp_path, task_type, mutator, stage, field):
    root = _build(tmp_path, task_type)
    fixture.mutate_manifest(root, mutator)
    _expect(root, stage=stage, field=field)


def test_retrieval_legacy_decode_requires_exact_json_types(tmp_path):
    root = _build(tmp_path, "retrieval")

    def mutate(manifest):
        legacy = manifest["provenance"]["legacy"]["s1r"]
        legacy["preprocessing"]["descriptor"]["decode"]["bgr_to_rgb"] = 1
        legacy["preprocessing"]["fingerprint"] = fixture._canonical_sha256(
            legacy["preprocessing"]["descriptor"]
        )

    fixture.mutate_manifest(root, mutate)
    _expect(
        root,
        stage="provenance",
        field="provenance.legacy.s1r.preprocessing.descriptor.decode.bgr_to_rgb",
    )


def test_retrieval_legacy_huge_mean_never_raises_native_overflow(tmp_path):
    root = _build(tmp_path, "retrieval")

    def mutate(manifest):
        legacy = manifest["provenance"]["legacy"]["s1r"]
        legacy["preprocessing"]["descriptor"]["normalization"]["mean"][0] = HUGE
        legacy["preprocessing"]["fingerprint"] = fixture._canonical_sha256(
            legacy["preprocessing"]["descriptor"]
        )

    fixture.mutate_manifest(root, mutate)
    exc = _expect(root, stage="provenance")
    assert exc.field == "provenance.legacy.s1r.preprocessing.descriptor.normalization.mean"


# ---------------------------------------------------------------------------
# 样例 JSON（verification/cases.json）结构、类型与期望
# ---------------------------------------------------------------------------
def _case_mutator(*path, value):
    def mutate(payload):
        target = payload
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


CASE_MUTATIONS = [
    pytest.param(
        _case_mutator("cases", 0, "tolerance", "atol", value=0),
        "verification",
        "verification/cases.json.cases[0].tolerance.atol",
        id="tolerance-int",
    ),
    pytest.param(
        _case_mutator("cases", 0, "tolerance", "atol", value=HUGE),
        "verification",
        "verification/cases.json.cases[0].tolerance.atol",
        id="tolerance-huge-int",
    ),
    pytest.param(
        _case_mutator("cases", 0, "tolerance", "rtol", value=1),
        "verification",
        "verification/cases.json.cases[0].tolerance.rtol",
        id="tolerance-rtol-int",
    ),
    pytest.param(
        _case_mutator("cases", 0, "batch_size", value=2),
        "verification",
        "verification/cases.json.cases[0].batch_size",
        id="batch-size",
    ),
    pytest.param(
        _case_mutator("cases", 0, "images", value=[]),
        "verification",
        "verification/cases.json.cases[0].images",
        id="images-empty",
    ),
    pytest.param(
        _case_mutator("cases", 1, "id", value="b1_00"),
        "verification",
        "verification/cases.json.cases[1].id",
        id="duplicate-case-id",
    ),
    pytest.param(
        _case_mutator("cases", 0, "id", value="../evil"),
        "verification",
        "verification/cases.json.cases[0].id",
        id="unsafe-case-id",
    ),
    pytest.param(
        _case_mutator("cases", 0, "images", 0, value="../outside.png"),
        "verification",
        "verification/cases.json.cases[0].images[0]",
        id="image-traversal",
    ),
    pytest.param(
        _case_mutator("cases", 0, "inputs", "image", "dtype", value="float64"),
        "verification",
        "verification/cases.json.cases[0].inputs.image.dtype",
        id="tensor-dtype",
    ),
    pytest.param(
        _case_mutator("cases", 0, "inputs", "image", "byte_order", value="big"),
        "verification",
        "verification/cases.json.cases[0].inputs.image.byte_order",
        id="byte-order",
    ),
    pytest.param(
        _case_mutator("cases", 0, "inputs", "image", "shape", value=[1, 3, 8, 8.0]),
        "verification",
        "verification/cases.json.cases[0].inputs.image.shape",
        id="tensor-shape-float",
    ),
    pytest.param(
        _case_mutator("cases", 0, "inputs", "image", "size", value=4),
        "verification",
        "verification/cases.json.cases[0].inputs.image.size",
        id="tensor-size",
    ),
    pytest.param(
        _case_mutator("cases", 0, "images", 0, value="verification/images/missing.png"),
        "checksums",
        None,
        id="image-not-in-checksums",
    ),
    pytest.param(
        _case_mutator("cases", 0, "inputs", value={"other": {}}),
        "verification",
        None,
        id="case-input-names",
    ),
    pytest.param(
        _case_mutator("cases", 0, "outputs", "output", "axes", value="ND"),
        "verification",
        None,
        id="case-output-axes",
    ),
    pytest.param(
        _case_mutator("cases", 0, "outputs", value={"logits": {}}),
        "verification",
        None,
        id="case-output-name",
    ),
]


@pytest.mark.parametrize("mutator,stage,field", CASE_MUTATIONS)
def test_cases_json_validation(tmp_path, mutator, stage, field):
    root = _build(tmp_path)
    fixture.mutate_cases(root, mutator)
    exc = _expect(root, stage=stage, field=field)
    if field is None and stage == "verification":
        assert exc.field.startswith("verification/cases.json.cases")
    if field is None and stage == "checksums":
        assert exc.field == "checksums.files"


def test_case_expected_list_length_and_prediction_schema(tmp_path):
    root = _build(tmp_path, name="expected-length")
    fixture.mutate_expected(root, "b1_00", lambda payload: payload.pop())
    _expect(root, stage="verification", field="verification/cases.json.cases[b1_00].expected")

    root2 = _build(tmp_path, name="expected-schema")
    fixture.mutate_expected(
        root2, "b1_00", lambda payload: payload[0]["result"]["probs"].__setitem__(0, 1.5)
    )
    exc = _expect(root2, stage="verification")
    assert exc.field.startswith("cases[b1_00].expected[0]")


# ---------------------------------------------------------------------------
# checksums / 文件集合 / 路径 / 符号链接 / OSError 包装
# ---------------------------------------------------------------------------
def test_checksum_mismatch_extra_and_missing_files(tmp_path):
    root = _build(tmp_path, name="checksum-bytes")
    path = os.path.join(root, "resources", "classes.json")
    data = open(path, "rb").read()
    replacement = b"X" if data[:1] != b"X" else b"Y"
    with open(path, "wb") as handle:
        handle.write(replacement + data[1:])
    exc = _expect(root, stage="checksums", field="resources/classes.json")
    assert "SHA-256" in exc.message

    root2 = _build(tmp_path, name="checksum-extra")
    fixture.write_file(root2, "extra.txt", b"unregistered", update_checksums=False)
    exc = _expect(root2, stage="checksums", field="checksums.files")
    assert "unregistered_files" in exc.actual
    assert exc.actual["unregistered_files"] == ["extra.txt"]

    root3 = _build(tmp_path, name="checksum-missing")
    os.unlink(os.path.join(root3, "graphs", "model.onnx"))
    _expect(root3, stage="checksums", field="checksums.files")


def test_checksums_structure_errors(tmp_path):
    root = _build(tmp_path, name="checksum-unsorted")
    payload = fixture.read_json(root, "checksums.json")
    payload["files"] = list(reversed(payload["files"]))
    fixture.write_file(root, "checksums.json", json.dumps(payload), update_checksums=False)
    _expect(root, stage="checksums", field="checksums.files")

    root2 = _build(tmp_path, name="checksum-duplicate")
    payload = fixture.read_json(root2, "checksums.json")
    payload["files"].append(dict(payload["files"][0]))
    fixture.write_file(root2, "checksums.json", json.dumps(payload), update_checksums=False)
    _expect(root2, stage="checksums")

    root3 = _build(tmp_path, name="checksum-self")
    payload = fixture.read_json(root3, "checksums.json")
    payload["files"].append({"path": "checksums.json", "size": 0, "sha256": "0" * 64})
    payload["files"].sort(key=lambda item: item["path"])
    fixture.write_file(root3, "checksums.json", json.dumps(payload), update_checksums=False)
    _expect(root3, stage="checksums")

    root4 = _build(tmp_path, name="checksum-size")
    payload = fixture.read_json(root4, "checksums.json")
    payload["files"][0]["size"] += 1
    fixture.write_file(root4, "checksums.json", json.dumps(payload), update_checksums=False)
    _expect(root4, stage="checksums")

    root5 = _build(tmp_path, name="checksum-bad-json")
    fixture.write_file(
        root5, "checksums.json", '{"schema_version":1,"schema_version":1}', update_checksums=False
    )
    _expect(root5, stage="checksums", field="checksums.json.schema_version")

    root6 = _build(tmp_path, name="checksum-missing-file")
    os.unlink(os.path.join(root6, "checksums.json"))
    _expect(root6, stage="checksums", field="checksums.json")


def test_manifest_json_strictness_and_missing(tmp_path):
    root = _build(tmp_path, name="manifest-dup-key")
    raw = open(os.path.join(root, "manifest.json"), "rb").read()
    fixture.write_file(
        root,
        "manifest.json",
        raw.rstrip()[:-1] + b',"kind":"dvx_model_package"}',
        update_checksums=False,
    )
    _expect(root, stage="manifest", field="manifest.json.kind")

    root2 = _build(tmp_path, name="manifest-nan")
    raw = open(os.path.join(root2, "manifest.json"), "rb").read()
    fixture.write_file(
        root2,
        "manifest.json",
        raw.replace(b'"schema_version":1', b'"schema_version":NaN'),
        update_checksums=False,
    )
    _expect(root2, stage="manifest", field="manifest.json")

    root3 = _build(tmp_path, name="manifest-missing")
    os.unlink(os.path.join(root3, "manifest.json"))
    _expect(root3, stage="manifest", field="manifest.json")


def test_package_path_errors_are_wrapped(tmp_path):
    missing = str(tmp_path / "does-not-exist")
    _expect(missing, stage="package", field="package_dir")

    file_path = tmp_path / "a-file"
    file_path.write_text("x")
    _expect(str(file_path), stage="package", field="package_dir")

    bad_type = 42
    with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
        dvx_runtime.load(bad_type)
    assert excinfo.value.stage == "package"
    assert excinfo.value.field == "package_dir"
    with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
        dvx_runtime.load(b"pkg")
    assert excinfo.value.stage == "package"

    nul_path = str(tmp_path / "pkg") + "\x00"
    _expect(nul_path, stage="package", field="package_dir")

    # 包路径中段是普通文件（ENOTDIR）→ OSError 必须包装为 DVXRuntimeError
    _expect(str(file_path / "pkg"), stage="package", field="package_dir")


def test_symlink_rejections(tmp_path, classification_package):
    source = classification_package["root"]

    # 根是符号链接
    link_root = str(tmp_path / "link-root")
    os.symlink(source, link_root)
    _expect(link_root, stage="package", field="package_dir")

    # 根的任一父组件是符号链接
    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    shutil.copytree(source, real_parent / "pkg")
    link_parent = tmp_path / "link-parent"
    os.symlink(real_parent, link_parent)
    _expect(str(link_parent / "pkg"), stage="package", field="package_dir")

    # 包内文件是符号链接
    inner = shutil.copytree(source, tmp_path / "inner-file-link")
    target = tmp_path / "moved-classes.json"
    os.rename(inner / "resources" / "classes.json", target)
    os.symlink(target, inner / "resources" / "classes.json")
    fixture.rewrite_checksums(str(inner))
    _expect(str(inner), stage="package", field="resources/classes.json")

    # 包内目录是符号链接
    inner_dir = shutil.copytree(source, tmp_path / "inner-dir-link")
    outside = tmp_path / "outside-dir"
    outside.mkdir()
    os.rename(inner_dir / "resources", outside / "resources")
    os.symlink(outside / "resources", inner_dir / "resources")
    _expect(str(inner_dir), stage="package", field="resources")

    # 特殊文件（FIFO）被拒绝
    fifo_root = shutil.copytree(source, tmp_path / "fifo")
    os.mkfifo(fifo_root / "pipe")
    _expect(str(fifo_root), stage="package", field="pipe")


def test_unreadable_package_entries_are_wrapped(tmp_path, classification_package):
    source = classification_package["root"]

    # 目录不可读
    unreadable_dir = shutil.copytree(source, tmp_path / "unreadable-dir")
    os.chmod(unreadable_dir / "resources", 0)
    try:
        exc = _expect(str(unreadable_dir), stage="package", field="resources")
        assert "PermissionError" in exc.actual or "Permission denied" in exc.actual
    finally:
        os.chmod(unreadable_dir / "resources", stat.S_IRWXU)

    # 文件不可读（manifest 打开阶段）
    unreadable_file = shutil.copytree(source, tmp_path / "unreadable-file")
    os.chmod(unreadable_file / "manifest.json", 0)
    try:
        exc = _expect(str(unreadable_file), stage="manifest", field="manifest.json")
        assert "PermissionError" in exc.actual or "Permission denied" in exc.actual
    finally:
        os.chmod(unreadable_file / "manifest.json", stat.S_IRUSR | stat.S_IWUSR)
    assert stat.S_IMODE(os.stat(unreadable_file / "manifest.json").st_mode) & stat.S_IRUSR


# ---------------------------------------------------------------------------
# 资源、图签名、依赖环境（含双 OpenCV 与版本/模块失配）
# ---------------------------------------------------------------------------
def test_resources_and_classes_validation(tmp_path):
    root = _build(tmp_path, name="resources-role")
    fixture.mutate_manifest(root, _set("resources", 0, "role", value="labels"))
    _expect(root, stage="resources", field="resources")

    root2 = _build(tmp_path, name="classes-missing")
    os.unlink(os.path.join(root2, "resources", "classes.json"))
    fixture.mutate_manifest(root2, _set("resources", value=[]))
    _expect(root2, stage="resources", field="resources")

    root3 = _build(tmp_path, name="classes-empty")
    fixture.write_file(root3, "resources/classes.json", json.dumps({"classes": []}))
    _expect(root3, stage="resources", field="resources/classes.json.classes")

    root4 = _build(tmp_path, name="classes-duplicate")
    fixture.write_file(root4, "resources/classes.json", json.dumps({"classes": ["a", "a", "b"]}))
    _expect(root4, stage="resources", field="resources/classes.json.classes[1]")

    root5 = _build(tmp_path, name="classes-count")
    fixture.write_file(root5, "resources/classes.json", json.dumps({"classes": ["a", "b"]}))
    _expect(root5, stage="resources", field="resources/classes.json.classes")

    root6 = _build(tmp_path, name="classes-whitespace")
    fixture.write_file(root6, "resources/classes.json", json.dumps({"classes": ["a ", "b", "c"]}))
    _expect(root6, stage="resources", field="resources/classes.json.classes[0]")

    root7 = _build(tmp_path, "retrieval", name="retrieval-resources")
    fixture.write_file(root7, "resources/classes.json", json.dumps({"classes": ["a", "b", "c"]}))
    fixture.mutate_manifest(
        root7, _set("resources", value=[{"role": "classes", "path": "resources/classes.json"}])
    )
    _expect(root7, stage="resources", field="resources")


def test_graph_signature_and_metadata_validation(tmp_path, classification_package):
    source = classification_package["root"]

    corrupt = shutil.copytree(source, tmp_path / "graph-corrupt")
    fixture.write_file(str(corrupt), "graphs/model.onnx", b"not-an-onnx-graph")
    _expect(str(corrupt), stage="graph", field="graphs/model.onnx")

    no_export = shutil.copytree(source, tmp_path / "graph-no-export")
    fixture.regenerate_graph(str(no_export), include_export=False)
    exc = _expect(
        str(no_export), stage="graph", field="graphs/model.onnx.metadata.dvisionix_export"
    )
    assert "missing" in exc.message

    no_top_map = shutil.copytree(source, tmp_path / "graph-no-top-map")
    fixture.regenerate_graph(str(no_top_map), include_top_map=False)
    _expect(str(no_top_map), stage="graph", field="graphs/model.onnx.metadata.output_path_map")

    bad_scale = shutil.copytree(source, tmp_path / "graph-bad-scale")
    record = fixture.canonical_export_record(fixture.read_manifest(str(bad_scale)))
    record["preprocess"]["scale"] = 0.5
    fixture.regenerate_graph(str(bad_scale), export_record_override=record)
    _expect(str(bad_scale), stage="graph", field="dvisionix_export.preprocess.scale")

    bad_input = shutil.copytree(source, tmp_path / "graph-bad-input")
    fixture.regenerate_graph(str(bad_input), input_name="input")
    exc = _expect(str(bad_input), stage="graph", field="entries.inputs[0].name")
    assert exc.actual == "input"

    bad_output = shutil.copytree(source, tmp_path / "graph-bad-output")
    fixture.regenerate_graph(str(bad_output), projection_dim=7)
    _expect(str(bad_output), stage="graph", field="entries.outputs.output")

    bad_axes = shutil.copytree(source, tmp_path / "graph-bad-axes")
    record = fixture.canonical_export_record(fixture.read_manifest(str(bad_axes)))
    record["dynamic_axes"]["image"] = {"0": 1}
    fixture.regenerate_graph(str(bad_axes), export_record_override=record)
    exc = _expect(str(bad_axes), stage="graph", field="dvisionix_export.dynamic_axes.image")
    assert exc.message.startswith("only batch axis 0")

    bad_parse = shutil.copytree(source, tmp_path / "graph-bad-metadata-json")
    record = fixture.canonical_export_record(fixture.read_manifest(str(bad_parse)))
    record["opset"] = HUGE
    fixture.regenerate_graph(str(bad_parse), export_record_override=record)
    exc = _expect(str(bad_parse), stage="graph", field="dvisionix_export")
    assert "format='onnx' and opset=17" in exc.message


def test_dependencies_against_installed_environment(tmp_path, monkeypatch):
    root = _build(tmp_path, name="dep-ok")
    session = dvx_runtime.load(root)
    session.close()

    real_version = importlib_metadata.version

    def fake_version(name):
        return real_version(name)

    # 同版本双 OpenCV：headless 声明仍存在，但 GUI 发行物也已安装 → 必须拒绝
    def dual_opencv(name):
        if name == "opencv-python":
            return fixture.DISTRIBUTIONS["opencv-python-headless"]
        return real_version(name)

    monkeypatch.setattr(package_module.importlib_metadata, "version", dual_opencv)
    exc = _expect(root, stage="dependencies", field="dependencies.distributions.opencv-python")
    assert exc.expected == "not installed (only opencv-python-headless approved)"
    assert exc.actual == fixture.DISTRIBUTIONS["opencv-python-headless"]
    monkeypatch.setattr(package_module.importlib_metadata, "version", real_version)

    # 已声明发行物版本不匹配
    def wrong_numpy(name):
        if name == "numpy":
            return "0.0.0"
        return real_version(name)

    monkeypatch.setattr(package_module.importlib_metadata, "version", wrong_numpy)
    _expect(root, stage="dependencies", field="dependencies.distributions.numpy")
    monkeypatch.setattr(package_module.importlib_metadata, "version", real_version)

    # 已声明发行物缺失
    def missing_protobuf(name):
        if name == "protobuf":
            raise importlib_metadata.PackageNotFoundError("protobuf")
        return real_version(name)

    monkeypatch.setattr(package_module.importlib_metadata, "version", missing_protobuf)
    exc = _expect(root, stage="dependencies", field="dependencies.distributions.protobuf")
    assert exc.actual == "not installed"
    monkeypatch.setattr(package_module.importlib_metadata, "version", real_version)

    # 模块版本与发行物声明不一致（cv2 / numpy 的模块版本被显式核对）
    image_module = __import__("dvx_runtime._images", fromlist=["cv2"])
    monkeypatch.setattr(image_module.cv2, "__version__", "0.0.0")
    _expect(root, stage="dependencies", field="dependencies.distributions.opencv-python-headless")
    monkeypatch.undo()

    image_module = __import__("dvx_runtime._images", fromlist=["cv2"])
    monkeypatch.setattr(package_module.np, "__version__", "0.0.0")
    _expect(root, stage="dependencies", field="dependencies.distributions.numpy")
    monkeypatch.undo()


# ---------------------------------------------------------------------------
# 巨大 JSON 整数：API 与 CLI 都必须得到 DVXRuntimeError / rc=1，而不是原生 OverflowError
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mutator,field",
    [
        pytest.param(
            lambda manifest: manifest["preprocess"]["params"].__setitem__(
                "mean", [HUGE, 0.456, 0.406]
            ),
            "preprocess.params.mean",
            id="preprocess-mean",
        ),
        pytest.param(
            lambda manifest: manifest["postprocess"]["params"].__setitem__("top_k_max", HUGE),
            "postprocess.params.top_k_max",
            id="topk",
        ),
        pytest.param(
            lambda manifest: manifest["postprocess"]["params"]["probability_tolerance"].__setitem__(
                "atol", HUGE
            ),
            "postprocess.params.probability_tolerance",
            id="probability-tolerance",
        ),
    ],
)
def test_huge_json_int_api_and_cli(tmp_path, mutator, field):
    root = _build(tmp_path, name="huge")
    fixture.mutate_manifest(root, mutator)
    exc = _expect(root, stage="algorithms", field=field)
    assert "OverflowError" not in exc.message
    assert "OverflowError" not in str(exc)

    completed = util.run_cli("describe", root)
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert "dvx_runtime:" in completed.stderr
    assert "[algorithms]" in completed.stderr
    assert field in completed.stderr
    assert "OverflowError" not in completed.stderr
    assert "internal error" not in completed.stderr


def test_huge_json_int_in_case_tolerance_api_and_cli(tmp_path):
    root = _build(tmp_path, name="huge-case-tolerance")
    fixture.mutate_cases(root, _case_mutator("cases", 0, "tolerance", "atol", value=HUGE))
    exc = _expect(
        root, stage="verification", field="verification/cases.json.cases[0].tolerance.atol"
    )
    assert "OverflowError" not in exc.message

    completed = util.run_cli("verify", root)
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert "[verification]" in completed.stderr
    assert "tolerance.atol" in completed.stderr
    assert "OverflowError" not in completed.stderr


# ---------------------------------------------------------------------------
# 切片 2：五类包清单 / 输出 / 类表 / 算法参数 / 样例路由 / 图签名拒绝
# ---------------------------------------------------------------------------
def _set_output_fields(entry_name, position, **fields):
    def mutate(manifest):
        manifest["entries"][entry_name]["outputs"][position].update(fields)

    return mutate


def _rename_output_and_map(entry_name, position, new_name):
    def mutate(manifest):
        entry = manifest["entries"][entry_name]
        old_name = entry["outputs"][position]["name"]
        entry["outputs"][position]["name"] = new_name
        original = entry["output_path_map"].pop(old_name)
        entry["output_path_map"][new_name] = original

    return mutate


def _delete_output_and_map(entry_name, position):
    def mutate(manifest):
        entry = manifest["entries"][entry_name]
        tensor = entry["outputs"].pop(position)
        entry["output_path_map"].pop(tensor["name"])

    return mutate


FIVE_TYPE_MANIFEST_CASES = [
    # --- detection ---
    pytest.param(
        "detection",
        _delete("entries", "predict", "outputs", 0, "level"),
        "algorithms",
        "entries.outputs[0]",
        id="det-output-missing-level",
    ),
    pytest.param(
        "detection",
        _set("entries", "predict", "outputs", 0, "level", value=1),
        "algorithms",
        "entries.outputs[0].level",
        id="det-output-level-mismatch",
    ),
    pytest.param(
        "detection",
        _rename_output_and_map("predict", 0, "cls_4"),
        "algorithms",
        "entries.outputs[0].name",
        id="det-output-name",
    ),
    pytest.param(
        "detection",
        _set("entries", "predict", "outputs", 0, "shape", value=["B", 3, 8, 8]),
        "algorithms",
        "entries.outputs[0].shape",
        id="det-output-spatial",
    ),
    pytest.param(
        "detection",
        _delete_output_and_map("predict", 7),
        "algorithms",
        "entries.outputs",
        id="det-output-missing-reg",
    ),
    pytest.param(
        "detection",
        _set("entries", "predict", "outputs", 1, "shape", value=["B", 3, 16, 16]),
        "algorithms",
        "entries.outputs[1].shape",
        id="det-reg-channels",
    ),
    pytest.param(
        "detection",
        _set("entries", "predict", "outputs", 2, "shape", value=["B", 4, 8, 8]),
        "algorithms",
        "entries.outputs",
        id="det-cls-count-disagree",
    ),
    pytest.param(
        "detection",
        _set("entries", "predict", "inputs", 0, "shape", value=["B", 3, 8, 8]),
        "algorithms",
        "entries.inputs[0].shape",
        id="det-size-not-divisible-by-32",
    ),
    pytest.param(
        "detection",
        _set_output_fields("predict", 0, axes="NC", shape=["B", 3]),
        "algorithms",
        "entries.outputs[0]",
        id="det-output-axes",
    ),
    pytest.param(
        "detection",
        _set_output_fields("predict", 0, semantic="logits"),
        "algorithms",
        "entries.outputs[0]",
        id="det-output-semantic",
    ),
    pytest.param(
        "detection",
        _set("postprocess", "params", "score_threshold", value=1.5),
        "algorithms",
        "postprocess.params.score_threshold",
        id="det-score-threshold-range",
    ),
    pytest.param(
        "detection",
        _set("postprocess", "params", "score_threshold", value=True),
        "algorithms",
        "postprocess.params.score_threshold",
        id="det-score-threshold-bool",
    ),
    pytest.param(
        "detection",
        _set("postprocess", "params", "iou_threshold", value=-0.1),
        "algorithms",
        "postprocess.params.iou_threshold",
        id="det-iou-threshold-range",
    ),
    pytest.param(
        "detection",
        _set("postprocess", "params", "max_detections", value=0),
        "algorithms",
        "postprocess.params.max_detections",
        id="det-max-detections",
    ),
    pytest.param(
        "detection",
        _set("postprocess", "params", "strides", value=[4, 8, 16]),
        "algorithms",
        "postprocess.params.strides",
        id="det-strides",
    ),
    pytest.param(
        "detection",
        _set("postprocess", "params", "topk_per_level", value=1001),
        "algorithms",
        "postprocess.params.topk_per_level",
        id="det-topk",
    ),
    pytest.param(
        "detection",
        _set("postprocess", "params", "reg_activation", value="relu"),
        "algorithms",
        "postprocess.params.reg_activation",
        id="det-reg-activation",
    ),
    pytest.param(
        "detection",
        _delete("postprocess", "params", "nms_iou_epsilon"),
        "algorithms",
        "postprocess.params",
        id="det-missing-nms-epsilon",
    ),
    pytest.param(
        "detection",
        _set(
            "preprocess",
            "params",
            "crop",
            value={"enabled": True, "type": "center_crop", "size_hw": [64, 64], "identity": True},
        ),
        "algorithms",
        "preprocess.params.crop",
        id="det-crop-enabled",
    ),
    pytest.param(
        "detection",
        _set("preprocess", "params", "scale_op", value="divide"),
        "algorithms",
        "preprocess.params.scale",
        id="det-preprocess-scale-route",
    ),
    # --- segmentation ---
    pytest.param(
        "segmentation",
        _rename_output_and_map("predict", 0, "logits"),
        "algorithms",
        "entries.outputs[0]",
        id="seg-output-name",
    ),
    pytest.param(
        "segmentation",
        _set_output_fields("predict", 0, axes="NC", shape=["B", 3]),
        "algorithms",
        "entries.outputs[0]",
        id="seg-output-axes",
    ),
    pytest.param(
        "segmentation",
        _set_output_fields("predict", 0, semantic="logits"),
        "algorithms",
        "entries.outputs[0]",
        id="seg-output-semantic",
    ),
    pytest.param(
        "segmentation",
        _set("entries", "predict", "outputs", 0, "shape", value=["B", 3, 4, 4]),
        "algorithms",
        "entries.outputs[0].shape",
        id="seg-output-spatial",
    ),
    pytest.param(
        "segmentation",
        _set("postprocess", "params", "class_axis", value=0),
        "algorithms",
        "postprocess.params.class_axis",
        id="seg-class-axis",
    ),
    pytest.param(
        "segmentation",
        _set("postprocess", "params", "resize", value="bilinear"),
        "algorithms",
        "postprocess.params.resize",
        id="seg-resize",
    ),
    pytest.param(
        "segmentation",
        _set("postprocess", "params", "resize_stage", value="before_argmax"),
        "algorithms",
        "postprocess.params.resize_stage",
        id="seg-resize-stage",
    ),
    pytest.param(
        "segmentation",
        _set("postprocess", "params", "remap", value="void"),
        "algorithms",
        "postprocess.params.remap",
        id="seg-remap",
    ),
    pytest.param(
        "segmentation",
        _set("preprocess", "params", "scale_op", value="divide"),
        "algorithms",
        "preprocess.params.scale",
        id="seg-preprocess-scale-route",
    ),
    pytest.param(
        "segmentation",
        _set(
            "preprocess",
            "params",
            "crop",
            value={"enabled": True, "type": "center_crop", "size_hw": [8, 8], "identity": True},
        ),
        "algorithms",
        "preprocess.params.crop",
        id="seg-crop-enabled",
    ),
    # --- multi_task_classification ---
    pytest.param(
        "multi_task_classification",
        _delete("entries", "predict", "outputs", 0, "head"),
        "algorithms",
        "entries.outputs[0]",
        id="multi-output-missing-head",
    ),
    pytest.param(
        "multi_task_classification",
        _set("entries", "predict", "outputs", 0, "head", value="other"),
        "algorithms",
        "entries.outputs[0].head",
        id="multi-head-not-name",
    ),
    pytest.param(
        "multi_task_classification",
        _set_output_fields("predict", 0, axes="NCHW", shape=["B", 3, 8, 8]),
        "algorithms",
        "entries.outputs[0]",
        id="multi-output-axes",
    ),
    pytest.param(
        "multi_task_classification",
        _set_output_fields("predict", 0, semantic="probs"),
        "algorithms",
        "entries.outputs[0]",
        id="multi-output-semantic",
    ),
    pytest.param(
        "multi_task_classification",
        _set("postprocess", "params", "head_order", value=["logo", "licence"]),
        "algorithms",
        "postprocess.params.head_order",
        id="multi-head-order",
    ),
    pytest.param(
        "multi_task_classification",
        _set(
            "postprocess",
            "params",
            "head_outputs",
            value={"licence": "licence", "logo": "other"},
        ),
        "algorithms",
        "postprocess.params.head_outputs",
        id="multi-head-outputs",
    ),
    pytest.param(
        "multi_task_classification",
        _set("postprocess", "params", "tasks_none", value="selected_only"),
        "algorithms",
        "postprocess.params.tasks_none",
        id="multi-tasks-none",
    ),
    pytest.param(
        "multi_task_classification",
        _set("postprocess", "params", "unknown_head", value="ignore"),
        "algorithms",
        "postprocess.params.unknown_head",
        id="multi-unknown-head-policy",
    ),
    pytest.param(
        "multi_task_classification",
        _set("postprocess", "params", "length_mismatch", value="ignore"),
        "algorithms",
        "postprocess.params.length_mismatch",
        id="multi-length-mismatch-policy",
    ),
    pytest.param(
        "multi_task_classification",
        _set("postprocess", "params", "top_k_max", value=6),
        "algorithms",
        "postprocess.params.top_k_max",
        id="multi-topk",
    ),
    pytest.param(
        "multi_task_classification",
        _set("preprocess", "params", "crop", value={"enabled": False}),
        "algorithms",
        "preprocess.params.crop",
        id="multi-crop-disabled",
    ),
]


@pytest.mark.parametrize("task_type,mutator,stage,field", FIVE_TYPE_MANIFEST_CASES)
def test_five_type_manifest_algorithms_validation(tmp_path, task_type, mutator, stage, field):
    root = _build(tmp_path, task_type)
    fixture.mutate_manifest(root, mutator)
    _expect(root, stage=stage, field=field)


@pytest.mark.parametrize(
    "task_type,payload,field",
    [
        pytest.param(
            "detection",
            {"classes": []},
            "resources/classes.json.classes",
            id="det-classes-empty",
        ),
        pytest.param(
            "detection",
            {"classes": ["a", "b"]},
            "resources/classes.json.classes",
            id="det-classes-count",
        ),
        pytest.param(
            "detection",
            {"classes": "abc"},
            "resources/classes.json.classes",
            id="det-classes-type",
        ),
        pytest.param(
            "segmentation",
            {"classes": ["a", "b"]},
            "resources/classes.json.classes",
            id="seg-classes-count",
        ),
        pytest.param(
            "multi_task_classification",
            {"classes": ["a", "b", "c"]},
            "resources/classes.json",
            id="multi-classes-shape",
        ),
        pytest.param(
            "multi_task_classification",
            {
                "heads": [
                    {"name": "licence", "classes": ["a", "b", "c"]},
                    {"name": "logo", "classes": ["x", "y", "z"]},
                ]
            },
            "resources/classes.json.heads[1].classes",
            id="multi-head-width",
        ),
        pytest.param(
            "multi_task_classification",
            {
                "heads": [
                    {"name": "licence", "classes": ["a", "b", "c"]},
                    {"name": "licence", "classes": ["x", "y"]},
                ]
            },
            "resources/classes.json.heads[1].name",
            id="multi-duplicate-head",
        ),
        pytest.param(
            "multi_task_classification",
            {
                "heads": [
                    {"name": "licence", "classes": ["a", "a", "c"]},
                    {"name": "logo", "classes": ["x", "y"]},
                ]
            },
            "resources/classes.json.heads[0].classes[1]",
            id="multi-duplicate-class",
        ),
        pytest.param(
            "multi_task_classification",
            {
                "heads": [
                    {"name": "licence", "classes": []},
                    {"name": "logo", "classes": ["x", "y"]},
                ]
            },
            "resources/classes.json.heads[0].classes",
            id="multi-empty-classes",
        ),
        pytest.param(
            "multi_task_classification",
            {
                "heads": [
                    {"name": "licence", "classes": ["a", "b", "c"]},
                    {"name": "logo", "classes": ["x", "y"]},
                ]
            },
            None,
            id="multi-valid-table-control",
        ),
    ],
)
def test_five_type_classes_table_validation(tmp_path, task_type, payload, field):
    root = _build(tmp_path, task_type)
    fixture.write_file(root, "resources/classes.json", json.dumps(payload))
    if field is None:
        session = dvx_runtime.load(root)
        session.close()
        return
    _expect(root, stage="resources", field=field)


@pytest.mark.parametrize(
    "task_type",
    ["detection", "segmentation", "multi_task_classification"],
)
def test_five_type_resources_role_and_missing(tmp_path, task_type):
    wrong_role = _build(tmp_path, task_type, name="bad-role")
    fixture.mutate_manifest(wrong_role, _set("resources", 0, "role", value="labels"))
    _expect(wrong_role, stage="resources", field="resources")

    missing = _build(tmp_path, task_type, name="missing-classes")
    os.unlink(os.path.join(missing, "resources", "classes.json"))
    fixture.mutate_manifest(missing, _set("resources", value=[]))
    _expect(missing, stage="resources", field="resources")


@pytest.mark.parametrize(
    "task_type,mutator,field",
    [
        pytest.param(
            "multi_task_classification",
            _case_mutator("cases", 1, "tasks", value=["bogus", "logo"]),
            "verification/cases.json.cases[b2_00].tasks[0]",
            id="multi-case-task-unknown",
        ),
        pytest.param(
            "multi_task_classification",
            _case_mutator("cases", 1, "tasks", value=["logo"]),
            "verification/cases.json.cases[1].tasks",
            id="multi-case-task-short",
        ),
        pytest.param(
            "multi_task_classification",
            _case_mutator("cases", 1, "tasks", value=["logo", 2]),
            "verification/cases.json.cases[1].tasks",
            id="multi-case-task-type",
        ),
        pytest.param(
            "detection",
            _case_mutator("cases", 1, "tasks", value=["a", "b"]),
            "verification/cases.json.cases[1].tasks",
            id="det-case-tasks-rejected",
        ),
        pytest.param(
            "segmentation",
            _case_mutator("cases", 1, "tasks", value=["a", "b"]),
            "verification/cases.json.cases[1].tasks",
            id="seg-case-tasks-rejected",
        ),
        pytest.param(
            "classification",
            _case_mutator("cases", 1, "tasks", value=["a", "b"]),
            "verification/cases.json.cases[1].tasks",
            id="cls-case-tasks-rejected",
        ),
        pytest.param(
            "retrieval",
            _case_mutator("cases", 1, "tasks", value=["a", "b"]),
            "verification/cases.json.cases[1].tasks",
            id="ret-case-tasks-rejected",
        ),
    ],
)
def test_case_tasks_routing_validation(tmp_path, task_type, mutator, field):
    root = _build(tmp_path, task_type)
    fixture.mutate_cases(root, mutator)
    _expect(root, stage="verification", field=field)


def _det_expected_box_short(payload):
    payload[0]["result"]["boxes"][0] = [1.0, 2.0, 3.0]


def _det_expected_score_bad(payload):
    payload[0]["result"]["scores"][0] = 1.2


def _det_expected_label_bad(payload):
    payload[0]["result"]["labels"][0] = 9


def _det_expected_label_bool(payload):
    payload[0]["result"]["labels"][0] = True


def _det_expected_box_oob(payload):
    payload[0]["result"]["boxes"][0][0] = 999.0


def _det_expected_extra_key(payload):
    payload[0]["result"]["extra"] = 1


def _det_expected_length_mismatch(payload):
    payload[0]["result"]["scores"] = []


def _seg_expected_mask_short_row(payload):
    payload[0]["result"]["mask"][0] = [0]


def _seg_expected_mask_id(payload):
    payload[0]["result"]["mask"][0][0] = 7


def _seg_expected_mask_bool(payload):
    payload[0]["result"]["mask"][0][0] = True


def _seg_expected_mask_float(payload):
    payload[0]["result"]["mask"][0][0] = 1.0


def _seg_expected_mask_rows(payload):
    payload[0]["result"]["mask"] = payload[0]["result"]["mask"][:-1]


def _multi_expected_heads_empty(payload):
    payload[0]["result"]["heads"] = []


def _multi_expected_head_unknown(payload):
    payload[0]["result"]["heads"][0]["name"] = "bogus"


def _multi_expected_order_reversed(payload):
    payload[0]["result"]["heads"] = list(reversed(payload[0]["result"]["heads"]))


def _multi_expected_missing_head(payload):
    payload[0]["result"]["heads"] = payload[0]["result"]["heads"][:1]


def _multi_expected_routed_wrong(payload):
    payload[1]["result"]["heads"][0]["name"] = "licence"


def _multi_expected_head_prob_bad(payload):
    payload[0]["result"]["heads"][0]["probs"][0] = -0.1


EXPECTED_SCHEMA_CASES = [
    pytest.param(
        "detection",
        "b1_00",
        _det_expected_box_short,
        "cases[b1_00].expected[0].result.boxes[0]",
        id="det-expected-box-short",
    ),
    pytest.param(
        "detection",
        "b1_00",
        _det_expected_score_bad,
        "cases[b1_00].expected[0].result.scores[0]",
        id="det-expected-score",
    ),
    pytest.param(
        "detection",
        "b1_00",
        _det_expected_label_bad,
        "cases[b1_00].expected[0].result.labels[0]",
        id="det-expected-label",
    ),
    pytest.param(
        "detection",
        "b1_00",
        _det_expected_label_bool,
        "cases[b1_00].expected[0].result.labels[0]",
        id="det-expected-label-bool",
    ),
    pytest.param(
        "detection",
        "b1_00",
        _det_expected_box_oob,
        "cases[b1_00].expected[0].result.boxes[0][0]",
        id="det-expected-box-oob",
    ),
    pytest.param(
        "detection",
        "b1_00",
        _det_expected_extra_key,
        "cases[b1_00].expected[0].result",
        id="det-expected-extra-key",
    ),
    pytest.param(
        "detection",
        "b1_00",
        _det_expected_length_mismatch,
        "cases[b1_00].expected[0].result",
        id="det-expected-lengths",
    ),
    pytest.param(
        "segmentation",
        "b1_00",
        _seg_expected_mask_short_row,
        "cases[b1_00].expected[0].result.mask[0]",
        id="seg-expected-mask-row",
    ),
    pytest.param(
        "segmentation",
        "b1_00",
        _seg_expected_mask_id,
        "cases[b1_00].expected[0].result.mask[0][0]",
        id="seg-expected-mask-id",
    ),
    pytest.param(
        "segmentation",
        "b1_00",
        _seg_expected_mask_bool,
        "cases[b1_00].expected[0].result.mask[0][0]",
        id="seg-expected-mask-bool",
    ),
    pytest.param(
        "segmentation",
        "b1_00",
        _seg_expected_mask_float,
        "cases[b1_00].expected[0].result.mask[0][0]",
        id="seg-expected-mask-float",
    ),
    pytest.param(
        "segmentation",
        "b1_00",
        _seg_expected_mask_rows,
        "cases[b1_00].expected[0].result.mask",
        id="seg-expected-mask-rows",
    ),
    pytest.param(
        "multi_task_classification",
        "b1_00",
        _multi_expected_heads_empty,
        "cases[b1_00].expected[0].result.heads",
        id="multi-expected-heads-empty",
    ),
    pytest.param(
        "multi_task_classification",
        "b1_00",
        _multi_expected_head_unknown,
        "cases[b1_00].expected[0].result.heads[0].name",
        id="multi-expected-head-unknown",
    ),
    pytest.param(
        "multi_task_classification",
        "b1_00",
        _multi_expected_order_reversed,
        "cases[b1_00].expected[0].result.heads[1].name",
        id="multi-expected-order",
    ),
    pytest.param(
        "multi_task_classification",
        "b1_00",
        _multi_expected_missing_head,
        "cases[b1_00].expected[0].result.heads",
        id="multi-expected-missing-head",
    ),
    pytest.param(
        "multi_task_classification",
        "b2_00",
        _multi_expected_routed_wrong,
        "cases[b2_00].expected[1].result.heads[0]",
        id="multi-expected-routed-wrong",
    ),
    pytest.param(
        "multi_task_classification",
        "b1_00",
        _multi_expected_head_prob_bad,
        "cases[b1_00].expected[0].result.heads[0].probs[0]",
        id="multi-expected-prob",
    ),
]


@pytest.mark.parametrize("task_type,case_id,mutator,field", EXPECTED_SCHEMA_CASES)
def test_five_type_expected_result_schema_validation(tmp_path, task_type, case_id, mutator, field):
    root = _build(tmp_path, task_type)
    fixture.mutate_expected(root, case_id, mutator)
    _expect(root, stage="verification", field=field)


def _graph_outputs_from_manifest(manifest):
    entry = manifest["entries"][next(iter(manifest["entries"]))]
    return [
        {"name": tensor["name"], "dims": ["batch_size"] + list(tensor["shape"][1:])}
        for tensor in entry["outputs"]
    ]


def test_five_type_graph_signature_and_metadata_validation(tmp_path):
    # detection：cls_0 图输出空间维与清单不符
    detection = _build(tmp_path, "detection", name="graph-detection")
    outputs = _graph_outputs_from_manifest(fixture.read_manifest(detection))
    outputs[0]["dims"] = ["batch_size", 3, 8, 8]
    fixture.regenerate_graph(detection, graph_outputs=outputs)
    _expect(detection, stage="graph", field="entries.outputs.cls_0")

    # detection：缺 dvisionix_export 元数据
    no_export = _build(tmp_path, "detection", name="graph-detection-no-export")
    fixture.regenerate_graph(no_export, include_export=False)
    _expect(
        no_export,
        stage="graph",
        field="graphs/model.onnx.metadata.dvisionix_export",
    )

    # detection：图少声明一个输出（reg_3）
    missing_output = _build(tmp_path, "detection", name="graph-detection-missing")
    outputs = _graph_outputs_from_manifest(fixture.read_manifest(missing_output))
    fixture.regenerate_graph(missing_output, graph_outputs=outputs[:-1])
    _expect(missing_output, stage="graph", field="entries.outputs")

    # segmentation：通道维不符
    segmentation = _build(tmp_path, "segmentation", name="graph-segmentation")
    fixture.regenerate_graph(
        segmentation, graph_outputs=[{"name": "output", "dims": ["batch_size", 2, 8, 8]}]
    )
    _expect(segmentation, stage="graph", field="entries.outputs.output")

    # multi-task：logo 宽度不符
    multi = _build(tmp_path, "multi_task_classification", name="graph-multi-width")
    fixture.regenerate_graph(
        multi,
        graph_outputs=[
            {"name": "licence", "dims": ["batch_size", 3]},
            {"name": "logo", "dims": ["batch_size", 3]},
        ],
    )
    _expect(multi, stage="graph", field="entries.outputs.logo")

    # multi-task：图输出顺序必须等于 dvisionix_export.output_names（头顺序）
    reversed_multi = _build(tmp_path, "multi_task_classification", name="graph-multi-order")
    fixture.regenerate_graph(
        reversed_multi,
        graph_outputs=[
            {"name": "logo", "dims": ["batch_size", 2]},
            {"name": "licence", "dims": ["batch_size", 3]},
        ],
    )
    _expect(reversed_multi, stage="graph", field="dvisionix_export.output_names")


# ---------------------------------------------------------------------------
# P1 修复：图输出符号维按路线允许集接受，逐批实际形状仍由 run 严格核对
# ---------------------------------------------------------------------------
_SYMBOLIC_OUTPUT_CASES = {
    "segmentation": (1, 2, 3),
    "detection": (2, 3),
    "retrieval": (1,),
}


def _symbolic_graph_outputs(manifest, *, positions, declared=None):
    """把 manifest 输出声明转成“图声明符号维、实际仍算固定后缀”的夹具规格。"""
    entry = manifest["entries"][next(iter(manifest["entries"]))]
    specs = []
    for tensor in entry["outputs"]:
        suffix = [int(value) for value in tensor["shape"][1:]]
        dims = ["batch_size"] + [
            f"symbolic_{position}" if position in positions else value
            for position, value in enumerate(suffix, start=1)
        ]
        if declared and tensor["name"] in declared:
            dims = list(declared[tensor["name"]])
        specs.append(
            {
                "name": tensor["name"],
                "dims": dims,
                "kind": "dynamic",
                "concrete": ["batch_size"] + suffix,
            }
        )
    return specs


def _symbolic_positions_from_ort(session):
    shapes = [list(item.shape) for item in session._session.get_outputs()]
    positions = set()
    for shape in shapes:
        assert isinstance(shape[0], str), shape
        positions.update(
            index for index, dim in enumerate(shape[1:], start=1) if isinstance(dim, str)
        )
    return positions


@pytest.mark.parametrize(
    "task_type,positions",
    [
        pytest.param("segmentation", (1, 2, 3), id="segmentation"),
        pytest.param("detection", (2, 3), id="detection"),
        pytest.param("retrieval", (1,), id="retrieval"),
    ],
)
def test_symbolic_output_dimensions_are_deferred_to_run(tmp_path, task_type, positions):
    info = fixture.make_package(
        str(tmp_path / f"symbolic-{task_type}"),
        task_type,
        symbolic_output_positions=positions,
    )
    root = info["root"]
    session = dvx_runtime.load(root)
    try:
        # 夹具必须真的让 ORT 报出符号输出维，否则测不到本修复的加载分支。
        assert _symbolic_positions_from_ort(session) == set(positions)
        assert verify_package(session) == len(session.package.cases)
        paths = [os.path.join(root, item["path"]) for item in info["images"]]
        results = session.predict(paths, batch_size=2)
        assert [item["index"] for item in results] == list(range(len(info["images"])))
        assert {item["task_type"] for item in results} == {task_type}
    finally:
        session.close()


@pytest.mark.parametrize(
    "task_type,positions,field",
    [
        pytest.param("classification", (1,), "entries.outputs.output", id="classification"),
        pytest.param("multi_task_classification", (1,), "entries.outputs.licence", id="multi-task"),
        pytest.param("detection", (1, 2, 3), "entries.outputs.cls_0", id="detection-channel"),
    ],
)
def test_symbolic_output_dimensions_rejected_outside_route_allow_list(
    tmp_path, task_type, positions, field
):
    # classification/multi_task 的固定输出维与 detection 的通道维都不在允许集内。
    info = fixture.make_package(
        str(tmp_path / f"symbolic-disallowed-{task_type}"),
        task_type,
        symbolic_output_positions=positions,
    )
    exc = _expect(info["root"], stage="graph", field=field)
    assert exc.message == "graph output signature does not match the manifest declaration"
    assert exc.expected[0] == "<symbolic batch>"
    assert any(isinstance(dim, str) for dim in exc.actual["shape"][1:])


def test_symbolic_output_graph_concrete_dimension_must_match_manifest(tmp_path):
    root = _build(tmp_path, "segmentation", name="symbolic-concrete-mismatch")
    manifest = fixture.read_manifest(root)
    outputs = _symbolic_graph_outputs(
        manifest,
        positions=(2, 3),
        declared={"output": ["batch_size", 2, "symbolic_2", "symbolic_3"]},
    )
    fixture.regenerate_graph(root, graph_outputs=outputs)
    exc = _expect(root, stage="graph", field="entries.outputs.output")
    assert exc.expected == ["<symbolic batch>", 3, 8, 8]
    assert exc.actual == {
        "type": "tensor(float)",
        "shape": ["batch_size", 2, "symbolic_2", "symbolic_3"],
    }


def test_symbolic_output_graph_rank_must_match_manifest(tmp_path):
    root = _build(tmp_path, "segmentation", name="symbolic-rank-mismatch")
    fixture.regenerate_graph(
        root,
        graph_outputs=[
            {
                "name": "output",
                "dims": ["batch_size", "symbolic_1", 8],
                "kind": "dynamic",
                "concrete": ["batch_size", 3, 8],
            }
        ],
    )
    exc = _expect(root, stage="graph", field="entries.outputs.output")
    assert exc.expected == ["<symbolic batch>", 3, 8, 8]
    assert exc.actual["shape"] == ["batch_size", "symbolic_1", 8]


def test_symbolic_output_graph_batch_axis_must_be_symbolic(tmp_path):
    root = _build(tmp_path, "classification", name="symbolic-batch-concrete")
    fixture.regenerate_graph(
        root,
        graph_outputs=[
            {
                "name": "output",
                "dims": [1, 3],
                "kind": "bias",
                "concrete": ["batch_size", 3],
            }
        ],
    )
    exc = _expect(root, stage="graph", field="entries.outputs.output")
    assert exc.actual["shape"] == [1, 3]


def test_symbolic_output_graph_unknown_dimension_fails_closed(tmp_path):
    root = _build(tmp_path, "segmentation", name="symbolic-unknown-dim")
    fixture.regenerate_graph(
        root,
        graph_outputs=[
            {
                "name": "output",
                "dims": ["batch_size", "symbolic_1", None, "symbolic_3"],
                "kind": "dynamic",
                "concrete": ["batch_size", 3, 8, 8],
            }
        ],
    )
    exc = _expect(root, stage="graph", field="entries.outputs.output")
    assert exc.actual["shape"] == ["batch_size", "symbolic_1", None, "symbolic_3"]


def test_symbolic_output_graph_dtype_must_be_float32(tmp_path):
    root = _build(tmp_path, "classification", name="symbolic-graph-dtype")
    fixture.regenerate_graph(root, output_elem_type=10)  # float16
    exc = _expect(root, stage="graph", field="entries.outputs.output")
    assert exc.actual == {"type": "tensor(float16)", "shape": ["batch_size", 3]}


def test_symbolic_output_graph_name_set_and_duplicate_names(tmp_path):
    renamed = _build(tmp_path, "classification", name="symbolic-renamed-output")
    fixture.regenerate_graph(
        renamed,
        graph_outputs=[
            {
                "name": "renamed",
                "dims": ["batch_size", 3],
                "kind": "bias",
                "concrete": ["batch_size", 3],
            }
        ],
    )
    exc = _expect(renamed, stage="graph", field="entries.outputs")
    assert exc.expected == ["output"]
    assert exc.actual == ["renamed"]

    # ORT 在会话创建时先拒绝同名输出；运行端仍 fail-closed（不会加载）。
    duplicate = _build(tmp_path, "segmentation", name="symbolic-duplicate-output")
    spec = {
        "name": "output",
        "dims": ["batch_size", 3, 8, 8],
        "kind": "bias",
        "concrete": ["batch_size", 3, 8, 8],
    }
    fixture.regenerate_graph(duplicate, graph_outputs=[dict(spec), dict(spec)])
    exc = _expect(duplicate, stage="graph", field="graphs/model.onnx")
    assert "failed to create the CPU inference session" in exc.message


def test_symbolic_output_actual_shape_checked_on_every_batch(tmp_path):
    info = fixture.make_package(
        str(tmp_path / "symbolic-run-mismatch"),
        "segmentation",
        symbolic_output_positions=(1, 2, 3),
    )
    root = info["root"]
    manifest = fixture.read_manifest(root)
    outputs = _symbolic_graph_outputs(manifest, positions=(1, 2, 3))
    # 图仍声明符号维，但实际算出的通道数是 2，而 manifest 声明 3。
    outputs[0]["concrete"] = ["batch_size", 2, 8, 8]
    fixture.regenerate_graph(root, graph_outputs=outputs)
    session = dvx_runtime.load(root)
    try:
        assert _symbolic_positions_from_ort(session) == {1, 2, 3}
        case = session.package.cases[0]
        batch = int(case.input_array.shape[0])
        with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
            session.run(session.package.entry, {"image": case.input_array})
        exc = excinfo.value
        assert exc.stage == "run"
        assert exc.field == "outputs.output"
        assert exc.message == "graph output shape does not match the manifest declaration"
        assert exc.expected == [batch, 3, 8, 8]
        assert exc.actual == [batch, 2, 8, 8]
        assert (
            exc.hint
            == "symbolic graph dimensions must resolve to the declared fixed sizes for every batch"
        )
        with pytest.raises(dvx_runtime.DVXRuntimeError) as verify_exc:
            verify_package(session)
        assert verify_exc.value.stage == "verify"
        assert verify_exc.value.field == f"cases[{case.id}].outputs.output"
    finally:
        session.close()


# ---------------------------------------------------------------------------
# reviewer-3 P3-1：合法格式但值不符的 ID 交叉核对（五类 model/weights + 检索 legacy）
# ---------------------------------------------------------------------------
_HEX_A = "a" * 64
_HEX_B = "b" * 64
_HEX_C = "c" * 64
_HEX_D = "d" * 64


def _swap_legacy_weights_and_id(manifest):
    legacy = manifest["provenance"]["legacy"]["s1r"]
    legacy["model_weights_sha256"] = _HEX_D
    legacy["model_id"] = f"{legacy['model_type']}:{_HEX_D}"


def _swap_provenance_structure_and_manifest_id(manifest):
    manifest["provenance"]["model_structure_sha256"] = _HEX_C
    manifest["model_id"] = "sha256:" + _HEX_C


def _decouple_legacy_model_id(manifest):
    legacy = manifest["provenance"]["legacy"]["s1r"]
    legacy["model_weights_sha256"] = _HEX_C
    legacy["model_id"] = f"{legacy['model_type']}:{_HEX_D}"


ID_CROSS_CHECK_CASES = [
    pytest.param(
        "classification",
        _set("model_id", value="sha256:" + _HEX_A),
        "manifest",
        "model_id",
        id="cls-model-id-wrong-value",
    ),
    pytest.param(
        "classification",
        _set("weights_id", value="sha256:" + _HEX_B),
        "manifest",
        "weights_id",
        id="cls-weights-id-wrong-value",
    ),
    pytest.param(
        "detection",
        _set("model_id", value="sha256:" + _HEX_A),
        "manifest",
        "model_id",
        id="det-model-id-wrong-value",
    ),
    pytest.param(
        "segmentation",
        _set("weights_id", value="sha256:" + _HEX_B),
        "manifest",
        "weights_id",
        id="seg-weights-id-wrong-value",
    ),
    pytest.param(
        "multi_task_classification",
        _set("model_id", value="sha256:" + _HEX_A),
        "manifest",
        "model_id",
        id="multi-model-id-wrong-value",
    ),
    pytest.param(
        "retrieval",
        _set("model_id", value="sha256:" + _HEX_A),
        "manifest",
        "model_id",
        id="ret-model-id-wrong-value",
    ),
    pytest.param(
        "retrieval",
        _set("weights_id", value="sha256:" + _HEX_B),
        "manifest",
        "weights_id",
        id="ret-weights-id-wrong-value",
    ),
    pytest.param(
        "retrieval",
        _set("provenance", "legacy", "s1r", "model_id", value="FixtureEmbeddingModel:" + _HEX_C),
        "provenance",
        "provenance.legacy.s1r.model_id",
        id="ret-legacy-model-id-wrong-value",
    ),
    pytest.param(
        "retrieval",
        _set(
            "provenance",
            "legacy",
            "s1r",
            "model_id",
            value="EmbeddingModel:" + _HEX_C,
        ),
        "provenance",
        "provenance.legacy.s1r.model_id",
        id="ret-legacy-model-id-format-valid-other-type",
    ),
    pytest.param(
        "retrieval",
        _decouple_legacy_model_id,
        "provenance",
        "provenance.legacy.s1r.model_id",
        id="ret-legacy-model-id-decoupled-from-weights",
    ),
    pytest.param(
        "retrieval",
        _swap_provenance_structure_and_manifest_id,
        "provenance",
        "provenance.legacy.s1r.model_structure_sha256",
        id="ret-provenance-structure-swapped",
    ),
    pytest.param(
        "retrieval",
        _swap_legacy_weights_and_id,
        "provenance",
        "provenance.legacy.s1r.model_weights_sha256",
        id="ret-legacy-weights-swapped",
    ),
    pytest.param(
        "retrieval",
        _set("provenance", "legacy", "s1r", "feature_space", value="other_space"),
        "provenance",
        "provenance.legacy.s1r.feature_space",
        id="ret-legacy-feature-space-wrong-value",
    ),
    pytest.param(
        "retrieval",
        _set("provenance", "legacy", "s1r", "model_weights_scope", value="other_scope"),
        "provenance",
        "provenance.legacy.s1r.model_weights_scope",
        id="ret-legacy-scope-wrong-value",
    ),
    pytest.param(
        "retrieval",
        _set("provenance", "legacy", "s1r", "embedding_dim", value=4),
        "provenance",
        "provenance.legacy.s1r.embedding_dim",
        id="ret-legacy-embedding-dim-wrong-value",
    ),
]


@pytest.mark.parametrize("task_type,mutator,stage,field", ID_CROSS_CHECK_CASES)
def test_id_cross_check_rejects_valid_format_wrong_values(
    tmp_path, task_type, mutator, stage, field
):
    """合法 ``sha256:<64 hex>`` / legacy 形状但值与 provenance 或 legacy 不符 → 拒绝。"""
    root = _build(tmp_path, task_type)
    fixture.mutate_manifest(root, mutator)
    exc = _expect(root, stage=stage, field=field)
    assert exc.message
