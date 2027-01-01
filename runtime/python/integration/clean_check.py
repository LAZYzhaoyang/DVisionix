#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""干净运行端闭环检查（仅标准库 + 声明依赖 + 已安装的 dvx-runtime wheel）。

在**不安装 torch/torchvision/dvisionix/onnx/Pillow** 的 CPython 3.11 venv 中，用
``python -I -B clean_check.py --package <包> [--package <包> ...]`` 执行：

- 环境检查：Python 3.11、``dvx_runtime`` 来自 site-packages、禁用模块不可发现、
  无 GUI OpenCV、onnxruntime 仅 CPU provider、已安装发行物与包声明一致；
- CLI：``describe`` 与 ``verify`` 的 JSON/退出码/stderr；
- API：``load`` → ``session.run``（raw）→ 独立解码/比较 → ``session.predict``；
- 独立预处理（NumPy + cv2，不使用运行端内部函数）与 PT 黄金输入张量逐值比较；
- PT 黄金 raw 文件 vs ORT raw（固定容差）、PT 期望结果 vs 运行端结果；
- B=1..4 批处理一致性（每张图单独 raw 作为参照），5 图默认 batch_size=4（4+1）、
  空序列、关闭后行为；
- 代表性拒绝用例：校验和/额外文件/缺文件/符号链接/越界路径/类表/依赖/图/样例/
  清单损坏/缺清单（全部须抛 ``DVXRuntimeError``，不得泄漏原生异常）。

脚本只读输入包，拒绝用例在临时目录副本上进行；报告写到 ``--report`` 并打印到
stdout。仅当所有检查通过时退出码为 0。

用法示例（在干净 venv 中）::

    /path/to/clean-venv/bin/python -I -B runtime/python/integration/clean_check.py \
        --package /path/to/classification-package \
        --package /path/to/retrieval-package \
        --report /path/to/clean-check-report.json

构包器前置的“builder 拒绝用例”（缺失/错误 DVX_RUNTIME_PYTHON、缺类表、检索传
类表、未实现路线、输出已存在等）属于项目环境/构包侧检查，由
``tests/test_tools/test_s2_package_cli.py`` 与仓外 ``scripts/run_chain.py`` 覆盖；
本脚本只依赖运行端 wheel 与包目录，不能导入需要 torch 的构包器。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as importlib_metadata
import importlib.util as importlib_util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

import dvx_runtime

FORBIDDEN_MODULES = ("torch", "torchvision", "dvisionix", "onnx", "PIL")
BATCH_SIZES = (1, 2, 3, 4)
FLOAT_TOLERANCE = {"atol": 1e-5, "rtol": 1e-4}

#: 拒绝用例：名称 -> 期望阶段
REJECTION_CASES = (
    "checksum-graph-bytes",
    "checksum-extra-file",
    "checksum-missing-file",
    "package-symlink",
    "manifest-path-traversal",
    "manifest-invalid-json",
    "manifest-missing",
    "resources-classes",
    "dependencies-mismatch",
    "graph-invalid-bytes",
    "verification-schema",
)


class CleanCheckError(RuntimeError):
    """检查失败的可读诊断（脚本边界统一转 stderr + 退出码 1）。"""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CleanCheckError(message)


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: str) -> Any:
    with open(path, "rb") as handle:
        return json.loads(handle.read().decode("utf-8"))


def _write_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True)


def _rewrite_checksums(root: str) -> None:
    """在临时副本上按实际文件重写 checksums.json（仅用于构造拒绝用例）。"""
    entries = []
    for base, dirs, files in os.walk(root):
        dirs.sort()
        files.sort()
        for name in files:
            relative = os.path.relpath(os.path.join(base, name), root).replace(os.sep, "/")
            if relative == "checksums.json":
                continue
            absolute = os.path.join(base, name)
            entries.append(
                {
                    "path": relative,
                    "size": os.path.getsize(absolute),
                    "sha256": _sha256_file(absolute),
                }
            )
    entries.sort(key=lambda item: item["path"])
    _write_json(
        os.path.join(root, "checksums.json"),
        {"schema_version": 1, "algorithm": "sha256", "files": entries},
    )


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory(prefix="dvx-clean-check-cwd-") as cwd:
        return subprocess.run(
            [sys.executable, "-I", "-B", "-m", "dvx_runtime", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )


def _parse_single_json_stdout(completed: subprocess.CompletedProcess, label: str) -> Any:
    _require(
        completed.returncode == 0,
        f"{label}: exit {completed.returncode}: {completed.stderr[-500:]}",
    )
    _require(completed.stderr == "", f"{label}: stderr must be empty, got {completed.stderr!r}")
    _require(completed.stdout.endswith("\n"), f"{label}: stdout must end with a newline")
    lines = completed.stdout.splitlines()
    _require(len(lines) == 1, f"{label}: expected exactly one JSON line, got {len(lines)}")
    return json.loads(lines[0])


# ---------------------------------------------------------------------------
# 独立于运行端的预处理/解码（只用 NumPy + cv2）
# ---------------------------------------------------------------------------
def _decode_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    _require(isinstance(bgr, np.ndarray) and bgr.ndim == 3, f"cannot decode image {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb)


def _preprocess_rgb(rgb: np.ndarray, manifest: Mapping[str, Any]) -> np.ndarray:
    params = manifest["preprocess"]["params"]
    size = params["size_hw"]
    height, width = int(size[0]), int(size[1])
    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    array = resized.astype(np.float32)
    scale = np.float32(params["scale"])
    if params["scale_op"] == "multiply":
        array = array * scale
    else:
        array = array / scale
    mean = np.asarray(params["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(params["std"], dtype=np.float32).reshape(1, 1, 3)
    array = (array - mean) / std
    return np.ascontiguousarray(array.transpose(2, 0, 1))


def _decode_raw_classification(
    raw: np.ndarray, params: Mapping[str, Any], classes: Sequence[str]
) -> list[dict]:
    top_k = min(int(params["top_k_max"]), len(classes))
    results = []
    for row in raw:
        logits = np.asarray(row, dtype=np.float32)
        shifted = logits - np.max(logits)
        exponentials = np.exp(shifted)
        denominator = np.sum(exponentials, dtype=np.float32)
        probs = (exponentials / denominator).astype(np.float32)
        order = sorted(range(len(classes)), key=lambda index: (-float(probs[index]), index))[:top_k]
        results.append(
            {
                "probs": [float(value) for value in probs],
                "topk": [
                    {"id": index, "name": classes[index], "score": float(probs[index])}
                    for index in order
                ],
            }
        )
    return results


def _decode_raw_retrieval(raw: np.ndarray, params: Mapping[str, Any]) -> list[dict]:
    feature_space = params["feature_space"]
    results = []
    for row in raw:
        vector = np.asarray(row, dtype=np.float32)
        norm = math.sqrt(math.fsum(float(value) * float(value) for value in vector))
        _require(abs(norm - 1.0) <= 1e-3, f"raw embedding is not unit norm: {norm}")
        results.append(
            {"embedding": [float(value) for value in vector], "feature_space": feature_space}
        )
    return results


def _decode_raw(manifest: Mapping[str, Any], raw: np.ndarray, classes: Sequence[str] | None):
    params = manifest["postprocess"]["params"]
    if manifest["task_type"] == "classification":
        _require(classes is not None, "classification package has no class table")
        return _decode_raw_classification(raw, params, classes)
    return _decode_raw_retrieval(raw, params)


def _compare_values(
    actual: Any,
    expected: Any,
    *,
    atol: float,
    rtol: float,
    path: str,
) -> float:
    """离散字段严格、浮点按固定容差；返回最大绝对浮点差。"""
    if isinstance(expected, dict):
        _require(isinstance(actual, dict), f"{path}: expected object, got {type(actual).__name__}")
        _require(set(actual) == set(expected), f"{path}: keys differ: {sorted(actual)}")
        maximum = 0.0
        for key in expected:
            maximum = max(
                maximum,
                _compare_values(
                    actual[key], expected[key], atol=atol, rtol=rtol, path=f"{path}.{key}"
                ),
            )
        return maximum
    if isinstance(expected, list):
        _require(isinstance(actual, list), f"{path}: expected list, got {type(actual).__name__}")
        _require(len(actual) == len(expected), f"{path}: length {len(actual)} != {len(expected)}")
        maximum = 0.0
        for index, (left, right) in enumerate(zip(actual, expected)):
            maximum = max(
                maximum,
                _compare_values(left, right, atol=atol, rtol=rtol, path=f"{path}[{index}]"),
            )
        return maximum
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        _require(
            type(actual) is type(expected) and actual == expected,
            f"{path}: {actual!r} != {expected!r}",
        )
        return 0.0
    if isinstance(expected, int):
        _require(type(actual) is int and actual == expected, f"{path}: {actual!r} != {expected!r}")
        return 0.0
    if isinstance(expected, float):
        _require(
            isinstance(actual, (int, float)) and not isinstance(actual, bool),
            f"{path}: expected number, got {type(actual).__name__}",
        )
        difference = abs(float(actual) - float(expected))
        allowed = atol + rtol * abs(float(expected))
        _require(
            difference <= allowed, f"{path}: |{actual} - {expected}| = {difference} > {allowed}"
        )
        return difference
    raise CleanCheckError(f"{path}: unsupported expected value type {type(expected).__name__}")


# ---------------------------------------------------------------------------
# 包检查
# ---------------------------------------------------------------------------
def _check_environment(manifest: Mapping[str, Any]) -> dict:
    _require(
        sys.version_info[:2] == (3, 11),
        f"clean runtime must be CPython 3.11, got {sys.version_info[:2]}",
    )
    runtime_file = os.path.realpath(str(dvx_runtime.__file__))
    parts = runtime_file.split(os.sep)
    _require(
        "site-packages" in parts or "dist-packages" in parts,
        f"dvx_runtime must be imported from an installed wheel: {runtime_file}",
    )
    forbidden = []
    for name in FORBIDDEN_MODULES:
        if importlib_util.find_spec(name) is not None:
            forbidden.append(name)
    _require(not forbidden, f"forbidden modules are importable in the clean runtime: {forbidden}")
    try:
        gui_opencv = importlib_metadata.version("opencv-python")
    except importlib_metadata.PackageNotFoundError:
        gui_opencv = None
    _require(gui_opencv is None, f"GUI OpenCV must not be installed: opencv-python=={gui_opencv}")

    import onnxruntime as ort

    providers = list(ort.get_available_providers())
    _require("CPUExecutionProvider" in providers, f"CPUExecutionProvider missing: {providers}")
    _require(ort.get_device() == "CPU", f"onnxruntime device must be CPU: {ort.get_device()}")

    distributions = manifest["dependencies"]["distributions"]
    installed = {}
    for name, declared in distributions.items():
        try:
            actual = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError as exc:
            raise CleanCheckError(f"declared distribution {name} is not installed") from exc
        _require(actual == declared, f"{name}: installed {actual} != declared {declared}")
        installed[name] = actual
    dvx_version = importlib_metadata.version("dvx-runtime")
    _require(
        dvx_version == manifest["dependencies"]["runtime"]["version"],
        f"dvx-runtime {dvx_version} != manifest {manifest['dependencies']['runtime']['version']}",
    )
    return {
        "python": list(sys.version_info[:3]),
        "dvx_runtime_version": dvx_version,
        "dvx_runtime_file": runtime_file,
        "forbidden_modules": forbidden,
        "gui_opencv": gui_opencv,
        "ort_providers": providers,
        "ort_device": ort.get_device(),
        "distributions": installed,
    }


def _raw_golden(root: str, case: Mapping[str, Any], output_name: str) -> np.ndarray:
    record = case["outputs"][output_name]
    shape = [int(value) for value in record["shape"]]
    data = open(os.path.join(root, record["path"]), "rb").read()
    return np.frombuffer(data, dtype="<f4").reshape(shape).astype(np.float32, copy=True)


def _check_package(root: str) -> dict:
    root = os.path.abspath(root)
    manifest = _read_json(os.path.join(root, "manifest.json"))
    task_type = manifest["task_type"]
    entry = next(iter(manifest["entries"]))
    output_name = manifest["entries"][entry]["outputs"][0]["name"]
    classes = None
    if task_type == "classification":
        classes = _read_json(os.path.join(root, "resources", "classes.json"))["classes"]
    cases_payload = _read_json(os.path.join(root, "verification", "cases.json"))
    cases = cases_payload["cases"]
    tolerance = cases[0]["tolerance"]
    atol, rtol = float(tolerance["atol"]), float(tolerance["rtol"])

    described = _parse_single_json_stdout(_run_cli("describe", root), "describe")
    _require(described == manifest, "describe document differs from manifest.json")
    verify_doc = _parse_single_json_stdout(_run_cli("verify", root), "verify")
    _require(
        verify_doc
        == {
            "kind": "dvx_verification",
            "schema_version": 1,
            "passed": True,
            "case_count": len(cases),
        },
        f"verify document does not confirm all cases: {verify_doc}",
    )

    summary: dict[str, Any] = {
        "package": root,
        "task_type": task_type,
        "entry": entry,
        "case_count": len(cases),
        "tolerance": {"atol": atol, "rtol": rtol},
        "max_abs_diff": {
            "raw_vs_pt_golden": 0.0,
            "result_vs_expected": 0.0,
            "batch_raw_vs_single": 0.0,
            "batch_result_vs_reference": 0.0,
        },
        "preprocess_exact": True,
    }

    session = dvx_runtime.load(root)
    try:
        # 1) 逐用例：独立预处理逐值、PT raw 容差、expected 结果、predict 结果
        for case in cases:
            tensor_bytes = open(os.path.join(root, case["inputs"]["image"]["path"]), "rb").read()
            input_tensor = np.frombuffer(tensor_bytes, dtype="<f4").reshape(
                [int(value) for value in case["inputs"]["image"]["shape"]]
            )
            tensors = []
            original_hws = []
            for index, relative in enumerate(case["images"]):
                rgb = _decode_rgb(os.path.join(root, relative))
                original_hws.append([int(rgb.shape[0]), int(rgb.shape[1])])
                tensors.append(_preprocess_rgb(rgb, manifest))
            expected_tensor = np.ascontiguousarray(np.stack(tensors, axis=0))
            if not np.array_equal(input_tensor, expected_tensor):
                summary["preprocess_exact"] = False
                difference = float(np.max(np.abs(input_tensor - expected_tensor)))
                raise CleanCheckError(
                    f"case {case['id']}: independent preprocessing differs from the PT input tensor"
                    f" (max abs diff {difference})"
                )
            raw = session.run(entry, {"image": input_tensor})[output_name]
            golden = _raw_golden(root, case, output_name)
            difference = float(np.max(np.abs(raw.astype(np.float64) - golden.astype(np.float64))))
            allowed = atol + rtol * float(np.max(np.abs(golden)))
            _require(
                raw.shape == golden.shape and difference <= allowed,
                f"case {case['id']}: ORT raw vs PT golden max diff {difference} > {allowed}",
            )
            summary["max_abs_diff"]["raw_vs_pt_golden"] = max(
                summary["max_abs_diff"]["raw_vs_pt_golden"], difference
            )

            expected_payload = _read_json(os.path.join(root, case["expected"]))
            expected_results = [item["result"] for item in expected_payload]
            golden_decoded = _decode_raw(manifest, golden, classes)
            maximum = _compare_values(
                golden_decoded, expected_results, atol=atol, rtol=rtol, path="golden_expected"
            )
            summary["max_abs_diff"]["result_vs_expected"] = max(
                summary["max_abs_diff"]["result_vs_expected"], maximum
            )
            _require(
                len(expected_payload) == len(case["images"]), f"case {case['id']}: expected count"
            )

            case_paths = [os.path.join(root, relative) for relative in case["images"]]
            predictions = session.predict(case_paths, batch_size=len(case_paths))
            _require(
                [item["index"] for item in predictions] == list(range(len(case_paths))),
                f"case {case['id']}: predict indices differ",
            )
            _require(
                [item["original_hw"] for item in predictions] == original_hws,
                f"case {case['id']}: original_hw differs from decoded images",
            )
            maximum = _compare_values(
                predictions, expected_payload, atol=atol, rtol=rtol, path="predict_expected"
            )
            summary["max_abs_diff"]["result_vs_expected"] = max(
                summary["max_abs_diff"]["result_vs_expected"], maximum
            )

        # 2) B=1..4 批处理一致性 + 5 图 4+1 + 空序列
        image_paths = []
        for case in cases:
            for relative in case["images"]:
                if relative not in image_paths:
                    image_paths.append(relative)
        absolute_paths = [os.path.join(root, relative) for relative in image_paths]
        independent_tensors = []
        reference_raw = []
        original_hws = []
        for path in absolute_paths:
            rgb = _decode_rgb(path)
            original_hws.append([int(rgb.shape[0]), int(rgb.shape[1])])
            tensor = _preprocess_rgb(rgb, manifest)
            independent_tensors.append(tensor)
            single = session.run(entry, {"image": tensor[None, ...]})[output_name]
            _require(
                list(single.shape)
                == [1, int(manifest["entries"][entry]["outputs"][0]["shape"][1])],
                f"single raw shape: {single.shape}",
            )
            reference_raw.append(single[0])
        reference_raw = np.ascontiguousarray(np.stack(reference_raw, axis=0), dtype=np.float32)
        reference_results = _decode_raw(manifest, reference_raw, classes)
        _require(
            len(image_paths) >= 4, f"need at least 4 verification images, got {len(image_paths)}"
        )
        summary["image_count"] = len(image_paths)
        summary["batches"] = {}
        for batch_size in BATCH_SIZES:
            batch_raws = []
            for start in range(0, len(absolute_paths), batch_size):
                batch = np.ascontiguousarray(
                    np.stack(independent_tensors[start : start + batch_size], axis=0)
                )
                raw = session.run(entry, {"image": batch})[output_name]
                batch_raws.append(raw)
                difference = float(
                    np.max(
                        np.abs(
                            raw.astype(np.float64)
                            - reference_raw[start : start + raw.shape[0]].astype(np.float64)
                        )
                    )
                )
                _require(
                    difference <= atol + rtol,
                    f"batch {batch_size}: raw differs from single-image reference by {difference}",
                )
                summary["max_abs_diff"]["batch_raw_vs_single"] = max(
                    summary["max_abs_diff"]["batch_raw_vs_single"], difference
                )
            predictions = session.predict(absolute_paths, batch_size=batch_size)
            _require(
                [item["index"] for item in predictions] == list(range(len(absolute_paths))),
                f"batch {batch_size}: predict indices differ",
            )
            _require(
                [item["original_hw"] for item in predictions] == original_hws,
                f"batch {batch_size}: original_hw differs",
            )
            maximum = _compare_values(
                predictions,
                [
                    {
                        "kind": "dvx_prediction",
                        "schema_version": 1,
                        "task_type": task_type,
                        "entry": entry,
                        "index": index,
                        "original_hw": original_hws[index],
                        "result": reference_results[index],
                    }
                    for index in range(len(absolute_paths))
                ],
                atol=atol,
                rtol=rtol,
                path=f"batch_{batch_size}",
            )
            summary["max_abs_diff"]["batch_result_vs_reference"] = max(
                summary["max_abs_diff"]["batch_result_vs_reference"], maximum
            )
            summary["batches"][str(batch_size)] = {
                "batch_count": len(batch_raws),
                "result_count": len(predictions),
            }

        default_predictions = session.predict(absolute_paths)
        _require(
            [item["index"] for item in default_predictions] == list(range(len(absolute_paths))),
            "default predict indices differ",
        )
        _require(
            len(default_predictions) == len(absolute_paths),
            "default predict count differs from image count",
        )
        summary["default_batch"] = {
            "batch_size": 4,
            "image_count": len(absolute_paths),
            "batches": (len(absolute_paths) + 3) // 4,
            "result_count": len(default_predictions),
        }
        empty = session.predict([])
        _require(empty == [], f"empty predict must return [], got {empty!r}")
        summary["empty_predict"] = True
    finally:
        session.close()

    # 3) close 幂等；关闭后调用拒绝
    session.close()
    try:
        session.predict(absolute_paths[:1])
    except dvx_runtime.DVXRuntimeError:
        summary["closed_session_rejected"] = True
    else:
        raise CleanCheckError("session.predict after close must raise DVXRuntimeError")
    return summary


# ---------------------------------------------------------------------------
# 包拒绝用例（在副本上构造）
# ---------------------------------------------------------------------------
def _expect_load_stage(root: str, stage: str) -> None:
    try:
        session = dvx_runtime.load(root)
    except dvx_runtime.DVXRuntimeError as exc:
        _require(exc.stage == stage, f"expected stage {stage}, got {exc.stage}: {exc.message}")
        return
    except Exception as exc:  # noqa: BLE001 - 明确检查不泄漏原生异常
        raise CleanCheckError(
            f"load raised a native {type(exc).__name__} instead of DVXRuntimeError: {exc}"
        ) from exc
    session.close()
    raise CleanCheckError(f"load unexpectedly accepted the corrupted package ({stage} expected)")


def _check_rejections(source: str) -> list[dict]:
    manifest = _read_json(os.path.join(source, "manifest.json"))
    entry = next(iter(manifest["entries"]))
    cases_payload = _read_json(os.path.join(source, "verification", "cases.json"))
    first_image = cases_payload["cases"][0]["images"][0]
    results = []
    with tempfile.TemporaryDirectory(prefix="dvx-clean-check-rejections-") as base:
        for name in REJECTION_CASES:
            if name == "resources-classes" and manifest["task_type"] != "classification":
                continue
            target = os.path.join(base, name)
            shutil.copytree(source, target)
            if name == "checksum-graph-bytes":
                path = os.path.join(target, "graphs", "model.onnx")
                data = bytearray(open(path, "rb").read())
                data[0] ^= 0xFF
                open(path, "wb").write(bytes(data))
                expected_stage = "checksums"
            elif name == "checksum-extra-file":
                open(os.path.join(target, "extra.txt"), "w", encoding="utf-8").write("x")
                expected_stage = "checksums"
            elif name == "checksum-missing-file":
                os.unlink(os.path.join(target, "graphs", "model.onnx"))
                expected_stage = "checksums"
            elif name == "package-symlink":
                outside = os.path.join(base, "outside-image.png")
                shutil.copyfile(os.path.join(target, first_image), outside)
                os.unlink(os.path.join(target, first_image))
                os.symlink(outside, os.path.join(target, first_image))
                expected_stage = "package"
            elif name == "manifest-path-traversal":
                mutated = json.loads(json.dumps(manifest))
                mutated["entries"][entry]["graph"] = "../escape.onnx"
                _write_json(os.path.join(target, "manifest.json"), mutated)
                _rewrite_checksums(target)
                expected_stage = "manifest"
            elif name == "manifest-invalid-json":
                open(os.path.join(target, "manifest.json"), "w", encoding="utf-8").write("{")
                _rewrite_checksums(target)
                expected_stage = "manifest"
            elif name == "manifest-missing":
                os.unlink(os.path.join(target, "manifest.json"))
                _rewrite_checksums(target)
                expected_stage = "manifest"
            elif name == "resources-classes":
                _write_json(os.path.join(target, "resources", "classes.json"), {"classes": []})
                _rewrite_checksums(target)
                expected_stage = "resources"
            elif name == "dependencies-mismatch":
                mutated = json.loads(json.dumps(manifest))
                mutated["dependencies"]["distributions"]["numpy"] = "0.0.0"
                _write_json(os.path.join(target, "manifest.json"), mutated)
                _rewrite_checksums(target)
                expected_stage = "dependencies"
            elif name == "graph-invalid-bytes":
                open(os.path.join(target, "graphs", "model.onnx"), "wb").write(b"not-an-onnx-graph")
                _rewrite_checksums(target)
                expected_stage = "graph"
            elif name == "verification-schema":
                mutated = json.loads(json.dumps(cases_payload))
                mutated["schema_version"] = 2
                _write_json(os.path.join(target, "verification", "cases.json"), mutated)
                _rewrite_checksums(target)
                expected_stage = "verification"
            else:  # pragma: no cover - 常量表与分支保持一致
                raise CleanCheckError(f"unknown rejection case {name}")
            _expect_load_stage(target, expected_stage)
            results.append(
                {
                    "case": name,
                    "expected_stage": expected_stage,
                    "observed": "DVXRuntimeError",
                }
            )
    return results


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def _check_wheel_layout() -> dict:
    """报告 wheel 安装来源/发行物，供证据复核。"""
    runtime_file = os.path.realpath(str(dvx_runtime.__file__))
    metadata_files = []
    site_dirs = [path for path in sys.path if path.endswith(("site-packages", "dist-packages"))]
    for site in site_dirs:
        for pattern in ("dvx_runtime-*.dist-info", "opencv_python_headless-*.dist-info"):
            for entry in sorted(os.listdir(site)) if os.path.isdir(site) else []:
                if entry.startswith(pattern.split("*")[0]) and entry.endswith(".dist-info"):
                    metadata_files.append(os.path.join(site, entry))
    return {"runtime_file": runtime_file, "dist_info": sorted(set(metadata_files))}


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="干净运行端 dvx-runtime 模型包闭环检查")
    parser.add_argument(
        "--package",
        action="append",
        required=True,
        help="模型包 v1 目录（可多次；分类/检索各一）",
    )
    parser.add_argument("--report", default=None, help="JSON 报告输出路径（可选）")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report: dict[str, Any] = {
        "tool": "clean_check",
        "schema_version": 1,
        "python": sys.version,
        "packages": [],
        "rejections": [],
        "wheel_layout": {},
    }
    try:
        roots = [os.path.abspath(path) for path in args.package]
        manifests = [_read_json(os.path.join(root, "manifest.json")) for root in roots]
        report["environment"] = _check_environment(manifests[0])
        report["wheel_layout"] = _check_wheel_layout()
        seen_tasks = set()
        for root, manifest in zip(roots, manifests):
            summary = _check_package(root)
            seen_tasks.add(summary["task_type"])
            report["packages"].append(summary)
        _require(
            seen_tasks == {"classification", "retrieval"},
            f"clean check expects one classification and one retrieval package, got {sorted(seen_tasks)}",
        )
        for root in roots:
            report["rejections"].append({"package": root, "cases": _check_rejections(root)})
        report["status"] = "passed"
        exit_code = 0
    except Exception as exc:  # noqa: BLE001 - 脚本边界：统一 stderr + 退出码 1
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"clean_check: FAILED: {report['error']}", file=sys.stderr)
        exit_code = 1

    text = json.dumps(report, ensure_ascii=False, sort_keys=True)
    if args.report:
        report_path = os.path.abspath(args.report)
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
