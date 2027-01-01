# -*- coding: utf-8 -*-
"""``routed_softmax_topk`` 图外解码定向单测（契约 §3 多任务规则）。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from dvx_runtime import _multi_task
from dvx_runtime._errors import DVXRuntimeError

HEADS = (("licence", ("a", "b", "c")), ("logo", ("x", "y")))


def _params(*, top_k_max=5, reverse_mapping=False):
    order = [name for name, _ in HEADS]
    mapping = {name: name for name in order}
    if reverse_mapping:
        mapping = {name: mapping[name] for name in reversed(order)}
    return {
        "head_order": order,
        "head_outputs": mapping,
        "class_axis": -1,
        "top_k_max": top_k_max,
        "tie_break": "score_descending_then_id_ascending",
        "probability_tolerance": {"atol": 1e-5, "rtol": 1e-4},
    }


def _raw(batch=1, licence=None, logo=None):
    licence = (
        np.asarray(licence, dtype=np.float32).reshape(batch, 3)
        if licence is not None
        else np.zeros((batch, 3), dtype=np.float32)
    )
    logo = (
        np.asarray(logo, dtype=np.float32).reshape(batch, 2)
        if logo is not None
        else np.zeros((batch, 2), dtype=np.float32)
    )
    return {"licence": licence, "logo": logo}


def _softmax(row):
    values = [float(np.float32(value)) for value in row]
    shifted = [value - max(values) for value in values]
    exponentials = [math.exp(value) for value in shifted]
    total = math.fsum(exponentials)
    return [value / total for value in exponentials]


def _decode(raw, *, tasks=None, heads=HEADS, params=None, first_index=0):
    return _multi_task.decode_batch(
        raw,
        params=params if params is not None else _params(),
        heads=heads,
        first_index=first_index,
        tasks=tasks,
    )


def _assert_head(item, name, classes, row):
    probs = _softmax(row)
    assert item["name"] == name
    assert item["probs"] == [pytest.approx(value, abs=1e-6) for value in probs]
    order = sorted(range(len(classes)), key=lambda i: (-probs[i], i))[: min(5, len(classes))]
    assert [entry["id"] for entry in item["topk"]] == order
    assert [entry["name"] for entry in item["topk"]] == [classes[i] for i in order]
    assert [entry["score"] for entry in item["topk"]] == [
        pytest.approx(probs[i], abs=1e-6) for i in order
    ]


def test_default_returns_every_head_in_class_file_order():
    raw = _raw(batch=2, licence=[[1.0, 1.0, 0.0], [0.0, 2.0, 1.0]], logo=[[2.0, 0.0], [0.0, 1.0]])
    out = _decode(raw)
    assert len(out) == 2
    for index in range(2):
        assert [item["name"] for item in out[index]["heads"]] == ["licence", "logo"]
        _assert_head(out[index]["heads"][0], "licence", ["a", "b", "c"], raw["licence"][index])
        _assert_head(out[index]["heads"][1], "logo", ["x", "y"], raw["logo"][index])
    # ties keep the lower class id first
    topk = out[0]["heads"][0]["topk"]
    assert [entry["id"] for entry in topk] == [0, 1, 2]


def test_head_outputs_mapping_order_is_not_semantic():
    raw = _raw(batch=1, licence=[[0.0, 1.0, 2.0]], logo=[[1.0, 0.0]])
    out = _decode(raw, params=_params(reverse_mapping=True))
    assert [item["name"] for item in out[0]["heads"]] == ["licence", "logo"]


def test_tasks_are_positional_per_request_and_do_not_broadcast():
    raw = _raw(
        batch=3,
        licence=[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [3.0, 1.0, 0.0]],
        logo=[[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]],
    )
    tasks = ["logo", "licence", "logo"]
    out = _decode(raw, tasks=tasks, first_index=5)
    assert len(out) == 3
    assert [out[index]["heads"][0]["name"] for index in range(3)] == tasks
    for index in range(3):
        assert len(out[index]["heads"]) == 1
    _assert_head(out[0]["heads"][0], "logo", ("x", "y"), raw["logo"][0])
    _assert_head(out[1]["heads"][0], "licence", ("a", "b", "c"), raw["licence"][1])
    _assert_head(out[2]["heads"][0], "logo", ("x", "y"), raw["logo"][2])


def test_request_with_no_selected_head_emits_no_empty_head_objects():
    raw = _raw(batch=2, licence=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], logo=[[1.0, 0.0], [0.0, 1.0]])
    out = _decode(raw, tasks=["logo", "logo"])
    assert all([item["name"] for item in sample["heads"]] == ["logo"] for sample in out)
    assert all("licence" not in [item["name"] for item in sample["heads"]] for sample in out)
    duplicated = _decode(raw, tasks=["licence", "licence"])
    assert [sample["heads"][0]["name"] for sample in duplicated] == ["licence", "licence"]
    _assert_head(duplicated[1]["heads"][0], "licence", ("a", "b", "c"), raw["licence"][1])


def test_empty_tasks_with_zero_batch_is_empty_result():
    raw = _raw(batch=0)
    assert _decode(raw, tasks=[]) == []


def test_rejects_unknown_head_length_mismatch_and_single_string():
    raw = _raw(batch=2)
    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(raw, tasks=["licence", "unknown"])
    assert excinfo.value.stage == "postprocess"
    assert excinfo.value.field == "tasks"

    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(raw, tasks=["licence"])
    assert excinfo.value.field == "tasks"
    assert excinfo.value.expected == 2
    assert excinfo.value.actual == 1

    for bad in ("licence", b"licence", 3, ("licence", 3)):
        with pytest.raises(DVXRuntimeError) as excinfo:
            _decode(raw, tasks=bad)
        assert excinfo.value.field == "tasks"


def test_rejects_bad_raw_and_head_tables():
    raw = _raw(batch=1)
    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(raw, heads=None)
    assert excinfo.value.field == "resources/classes.json"

    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode({"licence": raw["licence"]})
    assert excinfo.value.field == "raw.logo"

    wrong_width = _raw(batch=1)
    wrong_width["logo"] = np.zeros((1, 3), dtype=np.float32)
    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(wrong_width)
    assert excinfo.value.field == "raw.logo"

    bad_batch = _raw(batch=2)
    bad_batch["logo"] = np.zeros((1, 2), dtype=np.float32)
    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(bad_batch)
    assert excinfo.value.field == "raw.logo"

    bad_order = _params()
    bad_order["head_order"] = ["logo", "licence"]
    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(raw, params=bad_order)
    assert excinfo.value.field == "postprocess.params.head_order"

    bad_input = _raw(batch=1)
    bad_input["licence"] = np.zeros((1, 3, 1), dtype=np.float32)
    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(bad_input)
    assert excinfo.value.field == "raw.licence"


def test_rejects_non_finite_logits_with_head_field():
    raw = _raw(batch=1, licence=[[0.0, 0.0, 0.0]], logo=[[0.0, 0.0]])
    raw["logo"][0, 0] = np.nan
    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(raw, tasks=["logo"])
    assert excinfo.value.stage == "postprocess"
    assert excinfo.value.field == "postprocess.heads.logo.logits"


def test_top_k_max_applies_per_head():
    raw = _raw(batch=1, licence=[[3.0, 2.0, 1.0]], logo=[[1.0, 0.0]])
    out = _decode(raw, params=_params(top_k_max=1))
    assert len(out[0]["heads"][0]["topk"]) == 1
    assert out[0]["heads"][0]["topk"][0]["id"] == 0
    assert len(out[0]["heads"][1]["topk"]) == 1
    assert out[0]["heads"][1]["topk"][0]["id"] == 0
