# -*- coding: utf-8 -*-
"""独立结果 ``dvx_prediction`` schema v1、图外解码分派与容差比较。

五种任务的图外解码实现：``softmax_topk``（``_classification``）、
``routed_softmax_topk``（``_multi_task``）、``semantic_argmax_nearest``
（``_semantic``）、``yolo_ltrb_nms``（``_yolo``）、``embedding_identity``
（``_embedding``）。每个样本仍只返回 ``result`` 对象，七键 envelope 由
``make_prediction`` 统一构造并由 ``validate_prediction`` 严格校验。
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from . import _classification, _embedding, _multi_task, _semantic, _yolo
from ._errors import DVXRuntimeError
from ._schema import (
    ENTRY_FOR_TASK,
    PREDICTION_KEYS,
    PREDICTION_KIND,
    SCHEMA_VERSION,
    SUPPORTED_TASK_TYPES,
    TOLERANCE,
    fail,
    is_finite_number,
    is_int,
    is_number,
)

#: 算法 ID -> 图外解码实现（五类全部注册）
POSTPROCESSORS: dict[str, Callable[..., list[dict]]] = {
    "softmax_topk": _classification.decode_batch,
    "routed_softmax_topk": _multi_task.decode_batch,
    "semantic_argmax_nearest": _semantic.decode_batch,
    "yolo_ltrb_nms": _yolo.decode_batch,
    "embedding_identity": _embedding.decode_batch,
}


def decode_outputs(
    task_type: str,
    raw: dict[str, Any],
    *,
    postprocess: dict,
    classes: Sequence[str] | None,
    first_index: int,
    heads: Sequence[tuple[str, Sequence[str]]] | None = None,
    tasks: Sequence[str] | None = None,
    original_hws: Sequence[Sequence[int]] | None = None,
    size: int | None = None,
) -> list[dict]:
    """按 postprocess 声明的算法名分派图外解码，返回每样本 ``result`` 列表。"""
    algorithm = postprocess["algorithm"]
    params = postprocess["params"]
    handler = POSTPROCESSORS.get(algorithm)
    if handler is None:
        fail(
            "no graph-external decoder registered for this postprocess algorithm",
            stage="postprocess",
            entry=ENTRY_FOR_TASK.get(task_type),
            field="postprocess.algorithm",
            expected=sorted(POSTPROCESSORS),
            actual=algorithm,
            hint="this dvx-runtime build implements the five v1 postprocess algorithms",
        )
    if task_type == "detection":
        return handler(
            raw,
            params=params,
            classes=classes,
            first_index=first_index,
            original_hws=original_hws,
            size=size,
        )
    if task_type == "multi_task_classification":
        return handler(
            raw,
            params=params,
            heads=heads,
            first_index=first_index,
            tasks=tasks,
        )
    input_name = params["input"]
    if input_name not in raw:
        fail(
            "declared postprocess input is missing from graph outputs",
            stage="postprocess",
            entry=ENTRY_FOR_TASK.get(task_type),
            field="postprocess.params.input",
            expected=sorted(raw),
            actual=input_name,
        )
    if task_type == "retrieval":
        return handler(raw[input_name], params=params, first_index=first_index)
    if task_type == "segmentation":
        return handler(
            raw[input_name],
            params=params,
            classes=classes,
            first_index=first_index,
            original_hws=original_hws,
            size=size,
        )
    return handler(raw[input_name], params=params, classes=classes, first_index=first_index)


# ---------------------------------------------------------------------------
# 结果 schema 校验
# ---------------------------------------------------------------------------
def _bad(
    message: str,
    *,
    stage: str,
    field: str,
    entry: str | None,
    expected: Any = None,
    actual: Any = None,
    hint: str | None = None,
    sample_index: int | None = None,
):
    fail(
        message,
        stage=stage,
        field=field,
        entry=entry,
        sample_index=sample_index,
        expected=expected,
        actual=actual,
        hint=hint,
    )


def _check_classification_payload(
    result: Any,
    *,
    classes: Sequence[str],
    stage: str,
    field: str,
    entry: str,
    index: int,
    allow_name: bool = False,
) -> None:
    """校验 ``probs`` + ``topk``（分类结果或多任务单个头对象）。

    ``field`` 是结果对象本身的完整字段路径（例如 ``predictions[0].result`` 或
    ``predictions[0].result.heads[0]``）。``allow_name=True`` 时额外允许且要求
    ``name`` 键（多任务头对象；名称值由调用方核对）。
    """

    def bad(
        message: str,
        *,
        sub: str = "",
        expected: Any = None,
        actual: Any = None,
        hint: str | None = None,
    ):
        _bad(
            message,
            stage=stage,
            field=f"{field}{sub}",
            entry=entry,
            expected=expected,
            actual=actual,
            hint=hint,
            sample_index=index,
        )

    if not isinstance(result, dict):
        bad("result must be an object", actual=type(result).__name__)
    expected_keys = {"name", "probs", "topk"} if allow_name else {"probs", "topk"}
    if set(result) != expected_keys:
        bad(
            f"result keys must be exactly {sorted(expected_keys)}",
            expected=sorted(expected_keys),
            actual=sorted(result),
        )
    probs = result["probs"]
    topk = result["topk"]
    class_count = len(classes)
    if not isinstance(probs, list) or len(probs) != class_count:
        bad(
            "probs must be a list of length C",
            expected=class_count,
            actual=(len(probs) if isinstance(probs, list) else type(probs).__name__),
        )
    for class_id, probability in enumerate(probs):
        if not is_finite_number(probability):
            bad(
                "probability must be a finite JSON number",
                sub=f".probs[{class_id}]",
                expected="finite number",
                actual=probability,
            )
        if not (0.0 <= float(probability) <= 1.0):
            bad(
                "probability must be within [0, 1]",
                sub=f".probs[{class_id}]",
                expected="0.0 <= p <= 1.0",
                actual=probability,
            )
    allowed = TOLERANCE["atol"] + TOLERANCE["rtol"] * 1.0
    total = math.fsum(float(p) for p in probs)
    if abs(total - 1.0) > allowed:
        bad(
            "probability sum deviates from 1 beyond tolerance",
            sub=".probs",
            expected=f"|sum(probs) - 1.0| <= {allowed}",
            actual=total,
        )
    k = min(5, class_count)
    if not isinstance(topk, list) or len(topk) != k:
        bad(
            "topk must be a list of length min(5, C)",
            expected=k,
            actual=(len(topk) if isinstance(topk, list) else type(topk).__name__),
        )
    seen: list[int] = []
    for position, item in enumerate(topk):
        sub = f".topk[{position}]"
        if not isinstance(item, dict) or set(item) != {"id", "name", "score"}:
            bad(
                "topk item keys must be exactly {'id','name','score'}",
                sub=sub,
                expected=["id", "name", "score"],
                actual=(sorted(item) if isinstance(item, dict) else type(item).__name__),
            )
        class_id = item["id"]
        if not is_int(class_id) or not (0 <= class_id < class_count):
            bad(
                "topk id must be a zero-based class id",
                sub=f"{sub}.id",
                expected=f"0 <= id < {class_count}",
                actual=class_id,
            )
        if not isinstance(item["name"], str) or item["name"] != classes[class_id]:
            bad(
                "topk name must equal the class table entry for its id",
                sub=f"{sub}.name",
                expected=classes[class_id],
                actual=item["name"],
            )
        score = item["score"]
        if not is_finite_number(score) or not (0.0 <= float(score) <= 1.0):
            bad(
                "topk score must be a finite number in [0, 1]",
                sub=f"{sub}.score",
                expected="finite number in [0, 1]",
                actual=score,
            )
        reference = float(probs[class_id])
        if abs(float(score) - reference) > TOLERANCE["atol"] + TOLERANCE["rtol"] * abs(reference):
            bad(
                "topk score must equal the corresponding probability",
                sub=f"{sub}.score",
                expected=reference,
                actual=score,
            )
        seen.append(class_id)
    if len(set(seen)) != len(seen):
        bad("topk ids must be unique", sub=".topk", expected="unique ids", actual=seen)
    expected_ids = sorted(range(class_count), key=lambda i: (-float(probs[i]), i))[:k]
    if seen != expected_ids:
        bad(
            "topk must follow score-descending then id-ascending order",
            sub=".topk",
            expected=expected_ids,
            actual=seen,
        )


def _check_detection_result(
    result: Any,
    *,
    classes: Sequence[str],
    stage: str,
    field: str,
    entry: str,
    index: int,
    original_hw: Sequence[int],
) -> None:
    """校验 ``{"boxes","scores","labels"}``：三数组等长，空结果只允许空数组。"""

    def bad(
        message: str,
        *,
        sub: str = "",
        expected: Any = None,
        actual: Any = None,
        hint: str | None = None,
    ):
        _bad(
            message,
            stage=stage,
            field=f"{field}.result{sub}",
            entry=entry,
            expected=expected,
            actual=actual,
            hint=hint,
            sample_index=index,
        )

    if not isinstance(result, dict):
        bad("detection result must be an object", actual=type(result).__name__)
    if set(result) != {"boxes", "scores", "labels"}:
        bad(
            "detection result keys must be exactly ['boxes','labels','scores']",
            expected=["boxes", "labels", "scores"],
            actual=sorted(result),
        )
    boxes = result["boxes"]
    scores = result["scores"]
    labels = result["labels"]
    for key, value in (("boxes", boxes), ("scores", scores), ("labels", labels)):
        if not isinstance(value, list):
            bad(
                f"{key} must be a list",
                sub=f".{key}",
                expected="list",
                actual=type(value).__name__,
            )
    if not (len(boxes) == len(scores) == len(labels)):
        bad(
            "boxes/scores/labels must have the same length",
            sub="",
            expected={"boxes": len(boxes), "scores": len(scores), "labels": len(labels)},
            actual="lengths differ",
        )
    count = len(boxes)
    if count == 0:
        return
    width = int(original_hw[1])
    height = int(original_hw[0])
    for position, box in enumerate(boxes):
        sub = f".boxes[{position}]"
        if not isinstance(box, list) or len(box) != 4:
            bad(
                "each box must be a list of four original-image xyxy floats",
                sub=sub,
                expected=[4],
                actual=box,
            )
        for axis, value in enumerate(box):
            if not is_finite_number(value):
                bad(
                    "box coordinate must be a finite JSON number",
                    sub=f"{sub}[{axis}]",
                    expected="finite number",
                    actual=value,
                )
            limit = (width - 1) if axis in (0, 2) else (height - 1)
            if float(value) < 0.0 or float(value) > float(limit):
                bad(
                    "box coordinate must lie within the original image bounds",
                    sub=f"{sub}[{axis}]",
                    expected=f"0 <= coord <= {limit}",
                    actual=value,
                )
    for position, score in enumerate(scores):
        if not is_finite_number(score) or not (0.0 <= float(score) <= 1.0):
            bad(
                "score must be a finite number in [0, 1]",
                sub=f".scores[{position}]",
                expected="finite number in [0, 1]",
                actual=score,
            )
    class_count = len(classes)
    for position, label in enumerate(labels):
        if not is_int(label) or not (0 <= label < class_count):
            bad(
                "label must be a zero-based class id",
                sub=f".labels[{position}]",
                expected=f"0 <= id < {class_count}",
                actual=label,
            )


def _check_segmentation_result(
    result: Any,
    *,
    classes: Sequence[str],
    stage: str,
    field: str,
    entry: str,
    index: int,
    original_hw: Sequence[int],
) -> None:
    """校验 ``{"mask"}``：H 行 × W 列、表内整数 ID；不展平、不空数组表示全背景。"""

    def bad(
        message: str,
        *,
        sub: str = "",
        expected: Any = None,
        actual: Any = None,
        hint: str | None = None,
    ):
        _bad(
            message,
            stage=stage,
            field=f"{field}.result{sub}",
            entry=entry,
            expected=expected,
            actual=actual,
            hint=hint,
            sample_index=index,
        )

    if not isinstance(result, dict):
        bad("segmentation result must be an object", actual=type(result).__name__)
    if set(result) != {"mask"}:
        bad(
            "segmentation result keys must be exactly ['mask']",
            expected=["mask"],
            actual=sorted(result),
        )
    mask = result["mask"]
    height, width = int(original_hw[0]), int(original_hw[1])
    if not isinstance(mask, list) or len(mask) != height:
        bad(
            "mask must have exactly H rows (original_hw[0])",
            sub=".mask",
            expected=height,
            actual=(len(mask) if isinstance(mask, list) else type(mask).__name__),
        )
    class_count = len(classes)
    for row_index, row in enumerate(mask):
        if not isinstance(row, list) or len(row) != width:
            bad(
                "each mask row must have exactly W class ids (original_hw[1])",
                sub=f".mask[{row_index}]",
                expected=width,
                actual=(len(row) if isinstance(row, list) else type(row).__name__),
            )
        for column, value in enumerate(row):
            if not is_int(value) or not (0 <= value < class_count):
                bad(
                    "mask value must be an integer class id from the table",
                    sub=f".mask[{row_index}][{column}]",
                    expected=f"0 <= id < {class_count}",
                    actual=value,
                )


def _check_multi_task_result(
    result: Any,
    *,
    heads: Sequence[tuple[str, Sequence[str]]] | None,
    tasks: str | None,
    stage: str,
    field: str,
    entry: str,
    index: int,
) -> None:
    """校验 ``{"heads"}``：按类别文件顺序、仅含选中头、每头独立表。"""

    def bad(
        message: str,
        *,
        sub: str = "",
        expected: Any = None,
        actual: Any = None,
        hint: str | None = None,
    ):
        _bad(
            message,
            stage=stage,
            field=f"{field}.result{sub}",
            entry=entry,
            expected=expected,
            actual=actual,
            hint=hint,
            sample_index=index,
        )

    if not heads:
        raise DVXRuntimeError(
            "multi-task validation requires the ordered head/class tables",
            stage=stage,
            field=field,
        )
    if not isinstance(result, dict):
        bad("multi-task result must be an object", actual=type(result).__name__)
    if set(result) != {"heads"}:
        bad(
            "multi-task result keys must be exactly ['heads']",
            expected=["heads"],
            actual=sorted(result),
        )
    items = result["heads"]
    if not isinstance(items, list) or not items:
        bad(
            "heads must be a non-empty list of selected head objects",
            sub=".heads",
            expected="non-empty list",
            actual=(len(items) if isinstance(items, list) else type(items).__name__),
        )
    order = [name for name, _ in heads]
    class_by_head = {name: list(classes) for name, classes in heads}
    if tasks is not None and tasks not in class_by_head:
        bad(
            "requested head name is not declared by the ordered class table",
            sub=".heads",
            expected=order,
            actual=tasks,
        )
    seen: list[str] = []
    last_position = -1
    for position, item in enumerate(items):
        item_field = f"{field}.result.heads[{position}]"
        if not isinstance(item, dict):
            bad(
                "each head result must be an object",
                sub=f".heads[{position}]",
                expected="object",
                actual=type(item).__name__,
            )
        name = item.get("name")
        if not isinstance(name, str) or name not in class_by_head:
            bad(
                "head name must be declared by the ordered class table",
                sub=f".heads[{position}].name",
                expected=order,
                actual=name,
            )
        if name in seen:
            bad(
                "head names must be unique within one sample result",
                sub=f".heads[{position}].name",
                expected="unique head names",
                actual=seen + [name],
            )
        head_position = order.index(name)
        if head_position <= last_position:
            bad(
                "heads must follow the class file order",
                sub=f".heads[{position}].name",
                expected=order,
                actual=[item.get("name") for item in items],
            )
        last_position = head_position
        seen.append(name)
        item_classes = class_by_head[name]
        _check_classification_payload(
            item,
            classes=item_classes,
            stage=stage,
            field=item_field,
            entry=entry,
            index=index,
            allow_name=True,
        )
        if item["name"] != name:  # pragma: no cover - 上面已核对
            bad("head name mismatch", sub=f".heads[{position}].name")
    if tasks is None:
        if seen != order:
            bad(
                "default multi-task result must contain every head once in class file order",
                sub=".heads",
                expected=order,
                actual=seen,
            )
    elif seen != [tasks]:
        bad(
            "routed multi-task result must contain exactly the requested head",
            sub=".heads",
            expected=[tasks],
            actual=seen,
        )


def _check_retrieval_result(
    result: Any,
    *,
    embedding_dim: int,
    feature_space: str,
    stage: str,
    field: str,
    entry: str,
    index: int,
) -> None:
    def bad(
        message: str,
        *,
        sub: str = "",
        expected: Any = None,
        actual: Any = None,
        hint: str | None = None,
    ):
        _bad(
            message,
            stage=stage,
            field=f"{field}.result{sub}",
            entry=entry,
            expected=expected,
            actual=actual,
            hint=hint,
            sample_index=index,
        )

    if not isinstance(result, dict):
        bad("retrieval result must be an object", actual=type(result).__name__)
    if set(result) != {"embedding", "feature_space"}:
        bad(
            "retrieval result keys must be exactly {'embedding','feature_space'}",
            expected=["embedding", "feature_space"],
            actual=sorted(result),
        )
    embedding = result["embedding"]
    if not isinstance(embedding, list) or len(embedding) != embedding_dim:
        bad(
            "embedding must be a list of length D",
            expected=embedding_dim,
            actual=(len(embedding) if isinstance(embedding, list) else type(embedding).__name__),
        )
    for position, value in enumerate(embedding):
        if not is_finite_number(value):
            bad(
                "embedding value must be a finite JSON number",
                sub=f".embedding[{position}]",
                expected="finite number",
                actual=value,
            )
    try:
        norm = math.sqrt(math.fsum(float(v) * float(v) for v in embedding))
    except (OverflowError, ValueError) as exc:
        bad(
            "embedding values are too large to evaluate a finite L2 norm",
            expected="finite L2 norm",
            actual=f"{type(exc).__name__}: {exc}",
        )
    allowed = TOLERANCE["atol"] + TOLERANCE["rtol"] * 1.0
    if abs(norm - 1.0) > allowed:
        bad(
            "embedding must have unit L2 norm within tolerance",
            sub=".embedding",
            expected=f"|L2 norm - 1.0| <= {allowed}",
            actual=norm,
        )
    if result["feature_space"] != feature_space:
        bad(
            "feature_space must equal the package feature space",
            sub=".feature_space",
            expected=feature_space,
            actual=result["feature_space"],
        )


def validate_prediction(
    obj: Any,
    *,
    task_type: str,
    classes: Sequence[str] | None = None,
    heads: Sequence[tuple[str, Sequence[str]]] | None = None,
    tasks: str | None = None,
    embedding_dim: int | None = None,
    feature_space: str | None = None,
    stage: str = "result",
    field: str = "prediction",
    expected_index: int | None = None,
) -> None:
    """严格校验一条 ``dvx_prediction``（七键闭集 + 任务结果 schema）。"""
    entry = ENTRY_FOR_TASK.get(task_type)

    def bad(
        message: str,
        *,
        sub: str = "",
        expected: Any = None,
        actual: Any = None,
        hint: str | None = None,
        index: int | None = None,
    ):
        _bad(
            message,
            stage=stage,
            field=f"{field}{sub}",
            entry=entry,
            expected=expected,
            actual=actual,
            hint=hint,
            sample_index=index,
        )

    if not isinstance(obj, dict):
        bad("prediction must be an object", actual=type(obj).__name__)
    if set(obj) != PREDICTION_KEYS:
        bad(
            "prediction keys must be exactly the seven schema fields",
            expected=sorted(PREDICTION_KEYS),
            actual=sorted(obj),
        )
    if obj["kind"] != PREDICTION_KIND:
        bad(
            "kind must be 'dvx_prediction'",
            sub=".kind",
            expected=PREDICTION_KIND,
            actual=obj["kind"],
        )
    if not is_int(obj["schema_version"]) or obj["schema_version"] != SCHEMA_VERSION:
        bad(
            "schema_version must be integer 1",
            sub=".schema_version",
            expected=1,
            actual=obj["schema_version"],
        )
    if obj["task_type"] != task_type:
        bad(
            "task_type must equal the package task type",
            sub=".task_type",
            expected=task_type,
            actual=obj["task_type"],
        )
    if obj["entry"] != entry:
        bad("entry must match the task entry", sub=".entry", expected=entry, actual=obj["entry"])
    index = obj["index"]
    if not is_int(index) or index < 0:
        bad("index must be a non-negative integer", sub=".index", expected="int >= 0", actual=index)
    if expected_index is not None and index != expected_index:
        bad(
            "index must be the zero-based position in the request",
            sub=".index",
            expected=expected_index,
            actual=index,
        )
    original_hw = obj["original_hw"]
    if (
        not isinstance(original_hw, list)
        or len(original_hw) != 2
        or any(not is_int(v) or v <= 0 for v in original_hw)
    ):
        bad(
            "original_hw must be [H, W] with two positive integers",
            sub=".original_hw",
            expected="[positive int, positive int]",
            actual=original_hw,
        )
    result = obj["result"]
    if task_type == "classification":
        if classes is None:
            raise DVXRuntimeError(
                "classification validation requires the class table", stage=stage, field=field
            )
        _check_classification_payload(
            result,
            classes=classes,
            stage=stage,
            field=f"{field}.result",
            entry=entry or "",
            index=index,
        )
    elif task_type == "detection":
        if classes is None:
            raise DVXRuntimeError(
                "detection validation requires the class table", stage=stage, field=field
            )
        _check_detection_result(
            result,
            classes=classes,
            stage=stage,
            field=field,
            entry=entry or "",
            index=index,
            original_hw=original_hw,
        )
    elif task_type == "segmentation":
        if classes is None:
            raise DVXRuntimeError(
                "segmentation validation requires the class table", stage=stage, field=field
            )
        _check_segmentation_result(
            result,
            classes=classes,
            stage=stage,
            field=field,
            entry=entry or "",
            index=index,
            original_hw=original_hw,
        )
    elif task_type == "multi_task_classification":
        _check_multi_task_result(
            result,
            heads=heads,
            tasks=tasks,
            stage=stage,
            field=field,
            entry=entry or "",
            index=index,
        )
    elif task_type == "retrieval":
        if embedding_dim is None or feature_space is None:
            raise DVXRuntimeError(
                "retrieval validation requires embedding_dim and feature_space",
                stage=stage,
                field=field,
            )
        _check_retrieval_result(
            result,
            embedding_dim=int(embedding_dim),
            feature_space=str(feature_space),
            stage=stage,
            field=field,
            entry=entry or "",
            index=index,
        )
    else:  # pragma: no cover - load 前已拒绝未实现任务
        bad(
            "task_type is not supported by this runtime build",
            sub=".task_type",
            expected=list(SUPPORTED_TASK_TYPES),
            actual=task_type,
        )


# ---------------------------------------------------------------------------
# 容差比较（expected 来自 PT 参考；离散字段严格，浮点按固定容差）
# ---------------------------------------------------------------------------
def compare_predictions(
    actual: Any,
    expected: Any,
    *,
    path: str = "prediction",
    tolerance: dict | None = None,
) -> None:
    """逐项比较 actual 与 expected；失败抛 DVXRuntimeError(stage="verify")。"""
    tol = TOLERANCE if tolerance is None else tolerance
    atol = float(tol["atol"])
    rtol = float(tol["rtol"])

    def bad(message: str, expected_value: Any, actual_value: Any):
        fail(
            message,
            stage="verify",
            field=path,
            expected=expected_value,
            actual=actual_value,
            hint="expected is the PT-side golden reference; runtime output must match within the fixed tolerance",
        )

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            bad(
                "value type differs", expected=f"object with keys {sorted(expected)}", actual=actual
            )
        if set(actual) != set(expected):
            bad("object keys differ", expected=sorted(expected), actual=sorted(actual))
        for key in sorted(expected):
            compare_predictions(actual[key], expected[key], path=f"{path}.{key}", tolerance=tol)
        return
    if isinstance(expected, list):
        if not isinstance(actual, list):
            bad("value type differs", expected="list", actual=actual)
        if len(actual) != len(expected):
            bad("list length differs", expected=len(expected), actual=len(actual))
        for position, (left, right) in enumerate(zip(actual, expected)):
            compare_predictions(left, right, path=f"{path}[{position}]", tolerance=tol)
        return
    if isinstance(expected, bool) or isinstance(actual, bool):
        if actual is not expected and actual != expected:
            bad("boolean value differs", expected, actual)
        return
    if is_number(expected):
        if not is_number(actual):
            bad("numeric value expected", expected, actual)
        if is_int(expected) and is_int(actual):
            if actual != expected:
                bad("integer value differs", expected, actual)
            return
        try:
            actual_float = float(actual)
            expected_float = float(expected)
        except (OverflowError, ValueError) as exc:
            bad("numeric value is not representable as a finite float", expected, actual)
            raise AssertionError("unreachable") from exc  # pragma: no cover
        if not (math.isfinite(actual_float) and math.isfinite(expected_float)):
            bad("non-finite numeric value", expected, actual)
        if abs(actual_float - expected_float) > atol + rtol * abs(expected_float):
            bad("numeric value differs beyond tolerance", expected, actual)
        return
    if isinstance(expected, str):
        if not isinstance(actual, str) or actual != expected:
            bad("string value differs", expected, actual)
        return
    if actual != expected:  # pragma: no cover - null/其它类型
        bad("value differs", expected, actual)


def make_prediction(
    task_type: str,
    entry: str,
    index: int,
    original_hw: Sequence[int],
    result: dict,
) -> dict:
    """构造一条 ``dvx_prediction``（键集与类型固定）。"""
    return {
        "kind": PREDICTION_KIND,
        "schema_version": SCHEMA_VERSION,
        "task_type": task_type,
        "entry": entry,
        "index": int(index),
        "original_hw": [int(original_hw[0]), int(original_hw[1])],
        "result": result,
    }
