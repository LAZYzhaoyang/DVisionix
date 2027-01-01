# -*- coding: utf-8 -*-
"""黄金用例校验：预处理逐值、raw 容差、expected 结果比较。

``load`` 只做静态/签名校验；``verify`` 才逐例执行非空包内用例。期望值来自构包
侧 PT 参考（独立参考链），这里绝不用被测输出反生成期望。失败诊断带 case ID 与
字段；任何不匹配都抛 DVXRuntimeError(stage="verify")。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._errors import DVXRuntimeError
from ._images import decode_rgb_image_bytes, preprocess_rgb, stack_batch
from ._package import Package, VerificationCase
from ._results import compare_predictions, decode_outputs, make_prediction, validate_prediction
from ._schema import fail


def _case_fail(
    message: str,
    *,
    case: VerificationCase,
    field: str,
    expected: Any = None,
    actual: Any = None,
    hint: str | None = None,
    entry: str | None = None,
    sample_index: int | None = None,
):
    fail(
        f"verification case {case.id!r}: {message}",
        stage="verify",
        entry=entry,
        field=f"cases[{case.id}].{field}",
        sample_index=sample_index,
        expected=expected,
        actual=actual,
        hint=hint,
    )


def _verify_case(session, package: Package, case: VerificationCase) -> None:
    # 1) 用 load 时已按 checksums 校验并保存在内存中的图像字节重新预处理：
    #    必须与 PT 黄金张量逐值一致（不做近似插值豁免），不再按路径重读磁盘。
    tensors = []
    original_hws = []
    for index, image_bytes in enumerate(case.image_bytes):
        rgb, original_hw = decode_rgb_image_bytes(
            image_bytes,
            index=index,
            stage="verify",
            field=f"cases[{case.id}].images[{index}]",
        )
        tensors.append(preprocess_rgb(rgb, package.preprocess, index=index))
        original_hws.append(original_hw)
    actual_input = stack_batch(tensors)
    golden_input = case.input_array
    if actual_input.shape != golden_input.shape:
        _case_fail(
            "preprocessed input tensor shape differs from the PT golden tensor",
            case=case,
            field="inputs.image",
            expected=list(golden_input.shape),
            actual=list(actual_input.shape),
            entry=package.entry,
        )
    if not np.array_equal(actual_input, golden_input):
        difference = np.abs(actual_input.astype(np.float64) - golden_input.astype(np.float64))
        mismatches = int(np.count_nonzero(actual_input != golden_input))
        _case_fail(
            "preprocessed input tensor does not exactly match the PT golden tensor",
            case=case,
            field="inputs.image",
            expected=f"exact float32 match ({golden_input.size} values)",
            actual={"mismatch_count": mismatches, "max_abs_diff": float(difference.max())},
            entry=package.entry,
            hint="pixel drift: confirm the pinned cv2 distribution and rgb_stretch/v1 arithmetic (no Pillow / approximate resize)",
        )

    # 2) raw 输出：固定容差逐元素比较
    raw = session.run(package.entry, {"image": actual_input})
    declared_names = [tensor["name"] for tensor in package.output_tensors]
    for name in declared_names:
        reference = case.outputs[name]
        actual = raw[name]
        if list(actual.shape) != list(reference.shape):
            _case_fail(
                "raw output shape differs from the golden tensor",
                case=case,
                field=f"raw.{name}",
                expected=list(reference.shape),
                actual=list(actual.shape),
                entry=package.entry,
            )
        atol = float(case.tolerance["atol"])
        rtol = float(case.tolerance["rtol"])
        expected64 = reference.astype(np.float64)
        actual64 = actual.astype(np.float64)
        difference = np.abs(actual64 - expected64)
        allowed = atol + rtol * np.abs(expected64)
        if not bool(np.isfinite(actual64).all()) or not bool((difference <= allowed).all()):
            bad_positions = np.argwhere(difference > allowed)
            first = bad_positions[0].tolist() if bad_positions.size else None
            _case_fail(
                "raw output differs from the golden tensor beyond tolerance",
                case=case,
                field=f"raw.{name}",
                expected=f"|actual-reference| <= {atol} + {rtol}*|reference|",
                actual={
                    "max_abs_diff": float(difference.max()),
                    "failed_elements": int(
                        difference.size if bad_positions.size == 0 else bad_positions.shape[0]
                    ),
                    "first_bad_index": first,
                },
                entry=package.entry,
            )

    # 3) 图外解码后的最终结果：按 schema 与容差和 PT 参考逐项比较
    size = int(package.input_tensor["shape"][2])
    decoded = decode_outputs(
        package.task_type,
        raw,
        postprocess=package.postprocess,
        classes=package.classes,
        first_index=0,
        heads=package.heads,
        tasks=case.tasks,
        original_hws=original_hws,
        size=size,
    )
    embedding_dim = (
        int(package.postprocess["params"]["embedding_dim"])
        if package.task_type == "retrieval"
        else None
    )
    feature_space = (
        package.postprocess["params"]["feature_space"] if package.task_type == "retrieval" else None
    )
    if len(decoded) != case.batch_size:
        _case_fail(
            "decoder output count differs from the case batch size",
            case=case,
            field="result",
            expected=case.batch_size,
            actual=len(decoded),
            entry=package.entry,
        )
    for index, (decoded_result, original_hw) in enumerate(zip(decoded, original_hws)):
        prediction = make_prediction(
            package.task_type, package.entry, index, original_hw, decoded_result
        )
        validate_prediction(
            prediction,
            task_type=package.task_type,
            classes=package.classes,
            heads=package.heads,
            tasks=(case.tasks[index] if case.tasks is not None else None),
            embedding_dim=embedding_dim,
            feature_space=feature_space,
            stage="verify",
            field=f"cases[{case.id}].actual[{index}]",
            expected_index=index,
        )
        try:
            compare_predictions(
                prediction,
                case.expected[index],
                tolerance=case.tolerance,
                path=f"cases[{case.id}].expected[{index}]",
            )
        except DVXRuntimeError as exc:
            if exc.stage == "verify":
                exc.field = exc.field or f"cases[{case.id}].expected[{index}]"
                exc.sample_index = index
                raise
            raise


def verify_package(session) -> int:
    """执行包内全部非空黄金用例；返回实际执行的用例数（正整数）。"""
    package = session.package
    if not package.cases:  # pragma: no cover - load 已拒绝空 cases
        raise DVXRuntimeError(
            "package has no verification cases",
            stage="verify",
            field="verification/cases.json",
            expected="non-empty cases",
            actual="0",
        )
    count = 0
    for case in package.cases:
        try:
            _verify_case(session, package, case)
        except DVXRuntimeError as exc:
            if exc.stage == "verify" and (exc.field or "").startswith(f"cases[{case.id}]"):
                raise
            raise DVXRuntimeError(
                f"verification case {case.id!r} failed: {exc.message}",
                stage="verify",
                entry=exc.entry or package.entry,
                field=f"cases[{case.id}]" + (f".{exc.field}" if exc.field else ""),
                sample_index=exc.sample_index,
                expected=exc.expected,
                actual=exc.actual,
                hint=exc.hint,
            ) from exc
        count += 1
    return count


__all__ = ["verify_package"]
