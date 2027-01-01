# -*- coding: utf-8 -*-
"""multi_task_classification 图外解码：``routed_softmax_topk``（契约 §3 L68）。

- 图 raw 为每个头 ``[B, C_head]`` logits，头名按类别文件顺序；每个头有独立类别表。
- ``tasks=None``：每样本输出全部头（按类别文件顺序）；``tasks`` 给出时每图恰好一个
  头名，按整个请求对位，仅返回被选中的头，不补空虚拟头。
- 每个头的 softmax/topk 复用分类同一规则（降分再升 ID，K=min(5,C)）。
- 未知头/长度错在本模块再做一次防御性校验；正常调用在 ``predict`` 推理前已拒绝。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._classification import softmax_topk_sample
from ._schema import fail

__all__ = ["decode_batch"]


def _entry_fail(message: str, *, field: str, expected: Any = None, actual: Any = None) -> None:
    fail(
        message,
        stage="postprocess",
        entry="predict",
        field=field,
        expected=expected,
        actual=actual,
    )


def decode_batch(
    raw: Mapping[str, Any],
    *,
    params: dict,
    heads: Sequence[tuple[str, Sequence[str]]] | None,
    first_index: int,
    tasks: Sequence[str] | None,
) -> list[dict]:
    """把一批多头 raw logits 解成每样本的 ``{"heads": [...]}``。"""
    if not heads:
        _entry_fail(
            "multi-task decoding requires the ordered head/class tables",
            field="resources/classes.json",
            expected="non-empty ordered heads",
            actual=heads,
        )
    if not isinstance(raw, Mapping):
        _entry_fail(
            "multi-task raw outputs must be a mapping of declared output names",
            field="postprocess",
            expected="mapping of raw output arrays",
            actual=type(raw).__name__,
        )
    head_order = [name for name, _ in heads]
    declared = params["head_outputs"]
    if (
        not isinstance(declared, Mapping)
        or set(declared) != set(head_order)
        or any(not isinstance(declared[name], str) or not declared[name] for name in head_order)
    ):
        _entry_fail(
            "postprocess head_outputs must map every ordered head name to an output name",
            field="postprocess.params.head_outputs",
            expected=head_order,
            actual=(list(declared) if isinstance(declared, Mapping) else type(declared).__name__),
        )
    if params["head_order"] != head_order:
        _entry_fail(
            "postprocess head_order must equal the ordered heads in the class resource",
            field="postprocess.params.head_order",
            expected=head_order,
            actual=params["head_order"],
        )
    class_by_head = {name: list(classes) for name, classes in heads}
    batch_size = None
    for name, classes in heads:
        output_name = declared[name]
        if output_name not in raw:
            _entry_fail(
                "declared multi-task raw output is missing",
                field=f"raw.{output_name}",
                expected=sorted(raw),
                actual=output_name,
            )
        array = raw[output_name]
        if not isinstance(array, np.ndarray) or array.dtype != np.float32 or array.ndim != 2:
            _entry_fail(
                "multi-task raw logits must be float32 [B, C]",
                field=f"raw.{output_name}",
                expected="float32 ndarray of shape [B, C]",
                actual=f"dtype={getattr(array, 'dtype', None)}, shape={getattr(array, 'shape', None)}",
            )
        if int(array.shape[1]) != len(classes):
            _entry_fail(
                "multi-task head logits width does not match its class table",
                field=f"raw.{output_name}",
                expected=len(classes),
                actual=int(array.shape[1]),
            )
        if batch_size is None:
            batch_size = int(array.shape[0])
        elif int(array.shape[0]) != batch_size:
            _entry_fail(
                "multi-task head outputs disagree on batch size",
                field=f"raw.{output_name}",
                expected=batch_size,
                actual=int(array.shape[0]),
            )
    assert batch_size is not None  # heads 非空

    if tasks is not None:
        if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
            _entry_fail(
                "tasks must be a list of head-name strings (a single string is not accepted)",
                field="tasks",
                expected="list[str]",
                actual=tasks,
            )
        if len(tasks) != batch_size:
            _entry_fail(
                "tasks length must equal the number of images in the request",
                field="tasks",
                expected=batch_size,
                actual=len(tasks),
            )
        unknown = [name for name in tasks if not isinstance(name, str) or name not in class_by_head]
        if unknown:
            _entry_fail(
                "tasks contains head names not declared by this multi-task package",
                field="tasks",
                expected=head_order,
                actual=unknown[:8],
            )

    results: list[dict] = []
    for sample in range(batch_size):
        sample_index = first_index + sample
        if tasks is None:
            selected = head_order
        else:
            selected = [tasks[sample]]
        items: list[dict] = []
        for name in selected:
            classes = class_by_head[name]
            output_name = declared[name]
            array = raw[output_name]
            decoded = softmax_topk_sample(
                array[sample],
                params=params,
                classes=classes,
                sample_index=sample_index,
                field_prefix=f"postprocess.heads.{name}",
            )
            items.append({"name": name, "probs": decoded["probs"], "topk": decoded["topk"]})
        results.append({"heads": items})
    return results
