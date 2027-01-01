# -*- coding: utf-8 -*-
"""只读目录模型包 v1：文件集、摘要、清单、资源、算法、依赖与样例校验。

校验顺序（蓝图 §2.2）：清单结构与路径 → 安全文件扫描 → checksums 与完整文件
集合/摘要 → cases 基本结构与可达文件集 → 资源/类表 → 算法/参数 → provenance/legacy
→ 依赖环境 → 样例语义；图签名与 ORT 会话在 ``_session`` 中完成。这里不 import
torch/dvisionix/onnx/PIL，只用标准库 + numpy + cv2（仅用于 legacy 交叉核对常量）。
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata as importlib_metadata
import os
import platform
import stat
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from ._deps import dependency_import_error
from ._errors import DVXRuntimeError
from ._schema import (
    CASE_ID_RE,
    ENTRY_FOR_TASK,
    ENTRY_KEYS,
    KNOWN_TASK_TYPES,
    LEGACY_PREPROCESS_DESCRIPTOR_KEYS,
    LEGACY_PROVENANCE_KEYS,
    LEGACY_PROVENANCE_REQUIRED,
    MANIFEST_OPTIONAL_KEYS,
    MANIFEST_REQUIRED_KEYS,
    MODEL_WEIGHTS_SCOPE,
    OPENCV_DISTRIBUTIONS,
    PACKAGE_KIND,
    POSTPROCESS_ALGORITHM,
    POSTPROCESS_ORDER,
    POSTPROCESS_PARAM_KEYS,
    POSTPROCESS_VERSION,
    PREPROCESS_ALGORITHM,
    PREPROCESS_ORDER,
    PREPROCESS_PARAM_KEYS,
    PREPROCESS_VERSION,
    PROVENANCE_KEYS,
    PROVENANCE_OPTIONAL_KEYS,
    REQUIRED_DISTRIBUTIONS,
    RUNTIME_ARCH,
    RUNTIME_NAME,
    RUNTIME_OS,
    RUNTIME_PRECISION,
    RUNTIME_PROVIDER,
    RUNTIME_PYTHON,
    SCHEMA_VERSION,
    SHA256_ID_RE,
    SUPPORTED_TASK_TYPES,
    TENSOR_AXES_RANK,
    TENSOR_KEYS,
    TENSOR_NAME_RE,
    TENSOR_OPTIONAL_KEYS,
    TOLERANCE,
    WEIGHT_SOURCES,
    canonical_sha256,
    fail,
    is_finite_float,
    is_finite_number,
    is_hex64,
    is_int,
    loads_strict,
    strict_equal,
    validate_rel_path,
)
from ._version import RUNTIME_VERSION

_FIXED_PREPROCESS_DECODE = {
    "library": "cv2",
    "op": "imread",
    "flags": "IMREAD_COLOR",
    "bgr_to_rgb": True,
}
_FIXED_PREPROCESS_SEMANTICS = {
    "source_color": "BGR",
    "array_color": "RGB",
    "interpolation": "INTER_LINEAR",
    "coordinates": "pixel_center_half_offset",
    "border": "replicate",
    "rounding": "opencv_uint8_inter_linear",
    "antialias": False,
    "layout": "CHW",
    "dtype": "float32",
}


@dataclasses.dataclass(frozen=True)
class VerificationCase:
    """包内一个黄金用例（结构已校验，二进制已解码到内存）。"""

    id: str
    images: tuple[str, ...]
    image_bytes: tuple[bytes, ...]
    batch_size: int
    input_array: np.ndarray
    outputs: Mapping[str, np.ndarray]
    expected: tuple[dict, ...]
    tolerance: Mapping[str, float]
    tasks: tuple[str, ...] | None = None


@dataclasses.dataclass(frozen=True)
class Package:
    """已完整校验的只读模型包。"""

    root: str
    manifest: dict
    task_type: str
    entry: str
    input_tensor: dict
    output_tensors: tuple[dict, ...]
    classes: tuple[str, ...] | None
    cases: tuple[VerificationCase, ...]
    graph_bytes: bytes
    graph_path: str
    preprocess: dict
    postprocess: dict
    heads: tuple[tuple[str, tuple[str, ...]], ...] | None = None


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _exact_keys(
    mapping: Any,
    required: Sequence[str],
    optional: Sequence[str] = (),
    *,
    stage: str,
    field: str,
    label: str = "object",
) -> None:
    if not isinstance(mapping, dict):
        fail(
            f"{label} must be a JSON object",
            stage=stage,
            field=field,
            expected="object",
            actual=type(mapping).__name__,
        )
    allowed = set(required) | set(optional)
    extras = sorted(set(mapping) - allowed)
    missing = sorted(set(required) - set(mapping))
    if extras:
        fail(
            f"unknown {label} field(s)",
            stage=stage,
            field=field,
            expected=sorted(allowed),
            actual=extras,
            hint="only approved v1 fields are allowed; put non-executing notes in manifest.metadata",
        )
    if missing:
        fail(
            f"missing required {label} field(s)",
            stage=stage,
            field=field,
            expected=sorted(required),
            actual=sorted(missing),
        )


def _tensor_basic(tensor: Any, *, field: str, stage: str = "manifest") -> None:
    _exact_keys(
        tensor,
        sorted(TENSOR_KEYS),
        sorted(TENSOR_OPTIONAL_KEYS),
        stage=stage,
        field=field,
        label="tensor",
    )
    if not isinstance(tensor["name"], str) or TENSOR_NAME_RE.fullmatch(tensor["name"]) is None:
        fail(
            "tensor name is not a valid identifier",
            stage=stage,
            field=f"{field}.name",
            expected="[A-Za-z_][A-Za-z0-9_]{0,127}",
            actual=tensor["name"],
        )
    if tensor["dtype"] != "float32":
        fail(
            "tensor dtype must be float32",
            stage=stage,
            field=f"{field}.dtype",
            expected="float32",
            actual=tensor["dtype"],
        )
    axes = tensor["axes"]
    if axes not in TENSOR_AXES_RANK:
        fail(
            "tensor axes must be one of NCHW/NC/ND",
            stage=stage,
            field=f"{field}.axes",
            expected=sorted(TENSOR_AXES_RANK),
            actual=axes,
        )
    shape = tensor["shape"]
    if not isinstance(shape, list) or len(shape) != TENSOR_AXES_RANK[axes]:
        fail(
            "tensor shape rank must match axes",
            stage=stage,
            field=f"{field}.shape",
            expected=f"list of {TENSOR_AXES_RANK[axes]} entries",
            actual=shape,
        )
    if shape[0] != "B":
        fail(
            "tensor shape must start with symbolic 'B'",
            stage=stage,
            field=f"{field}.shape[0]",
            expected="'B'",
            actual=shape[0],
        )
    for position, dimension in enumerate(shape[1:], 1):
        if not is_int(dimension) or dimension <= 0:
            fail(
                "tensor shape dimensions after B must be positive integers",
                stage=stage,
                field=f"{field}.shape[{position}]",
                expected="positive int",
                actual=dimension,
            )
    if not isinstance(tensor["semantic"], str) or not tensor["semantic"]:
        fail(
            "tensor semantic must be a non-empty string",
            stage=stage,
            field=f"{field}.semantic",
            expected="non-empty str",
            actual=tensor["semantic"],
        )
    if "head" in tensor and (not isinstance(tensor["head"], str) or not tensor["head"]):
        fail(
            "tensor head must be a non-empty string",
            stage=stage,
            field=f"{field}.head",
            actual=tensor["head"],
        )
    if "level" in tensor and (not is_int(tensor["level"]) or tensor["level"] < 0):
        fail(
            "tensor level must be a non-negative integer",
            stage=stage,
            field=f"{field}.level",
            actual=tensor["level"],
        )


# ---------------------------------------------------------------------------
# 1. 清单结构（版本/字段闭集/路径）
# ---------------------------------------------------------------------------
def validate_manifest_structure(manifest: Any) -> None:
    stage = "manifest"
    if not isinstance(manifest, dict):
        fail(
            "manifest.json root must be a JSON object",
            stage=stage,
            field="manifest",
            expected="object",
            actual=type(manifest).__name__,
        )
    _exact_keys(
        manifest,
        sorted(MANIFEST_REQUIRED_KEYS),
        sorted(MANIFEST_OPTIONAL_KEYS),
        stage=stage,
        field="manifest",
        label="manifest",
    )
    if "metadata" in manifest and not isinstance(manifest["metadata"], dict):
        fail(
            "manifest.metadata must be an object",
            stage=stage,
            field="metadata",
            expected="object",
            actual=type(manifest["metadata"]).__name__,
        )
    if manifest["kind"] != PACKAGE_KIND:
        fail(
            "unknown package kind",
            stage=stage,
            field="kind",
            expected=PACKAGE_KIND,
            actual=manifest["kind"],
        )
    if not is_int(manifest["schema_version"]) or manifest["schema_version"] != SCHEMA_VERSION:
        fail(
            "unsupported package schema_version",
            stage=stage,
            field="schema_version",
            expected=SCHEMA_VERSION,
            actual=manifest["schema_version"],
        )
    if manifest["task_type"] not in KNOWN_TASK_TYPES:
        fail(
            "unknown task_type",
            stage=stage,
            field="task_type",
            expected=list(KNOWN_TASK_TYPES),
            actual=manifest["task_type"],
        )
    for key in ("model_id", "weights_id"):
        if not isinstance(manifest[key], str) or SHA256_ID_RE.fullmatch(manifest[key]) is None:
            fail(
                "model/weights id must be sha256:<64 lowercase hex>",
                stage=stage,
                field=key,
                expected="'sha256:' + 64 lowercase hex digits",
                actual=manifest[key],
            )
    bounds = manifest["bounds"]
    _exact_keys(bounds, ["B"], stage=stage, field="bounds", label="bounds")
    if bounds["B"] != [1, 4] or any(not is_int(v) for v in bounds["B"]):
        fail(
            "bounds.B must be exactly [1, 4]",
            stage=stage,
            field="bounds.B",
            expected=[1, 4],
            actual=bounds["B"],
        )

    # provenance 结构
    provenance = manifest["provenance"]
    _exact_keys(
        provenance,
        sorted(PROVENANCE_KEYS),
        sorted(PROVENANCE_OPTIONAL_KEYS),
        stage=stage,
        field="provenance",
        label="provenance",
    )
    for key in ("model_type", "model_weights_scope", "producer_version", "usage"):
        if not isinstance(provenance[key], str) or not provenance[key]:
            fail(
                f"provenance.{key} must be a non-empty string",
                stage=stage,
                field=f"provenance.{key}",
                expected="non-empty str",
                actual=provenance[key],
            )
    for key in (
        "model_structure_sha256",
        "model_weights_sha256",
        "config_sha256",
        "preprocess_sha256",
    ):
        if not is_hex64(provenance[key]):
            fail(
                f"provenance.{key} must be 64 lowercase hex digits",
                stage=stage,
                field=f"provenance.{key}",
                expected="64 lowercase hex",
                actual=provenance[key],
            )
    if provenance["weight_source"] not in WEIGHT_SOURCES:
        fail(
            "provenance.weight_source is not supported",
            stage=stage,
            field="provenance.weight_source",
            expected=sorted(WEIGHT_SOURCES),
            actual=provenance["weight_source"],
        )
    if manifest["model_id"] != "sha256:" + provenance["model_structure_sha256"]:
        fail(
            "model_id must be 'sha256:' + provenance.model_structure_sha256",
            stage=stage,
            field="model_id",
            expected="sha256:" + provenance["model_structure_sha256"],
            actual=manifest["model_id"],
        )
    if manifest["weights_id"] != "sha256:" + provenance["model_weights_sha256"]:
        fail(
            "weights_id must be 'sha256:' + provenance.model_weights_sha256",
            stage=stage,
            field="weights_id",
            expected="sha256:" + provenance["model_weights_sha256"],
            actual=manifest["weights_id"],
        )
    if "legacy" in provenance:
        _exact_keys(
            provenance["legacy"], ["s1r"], stage=stage, field="provenance.legacy", label="legacy"
        )
        if not isinstance(provenance["legacy"]["s1r"], dict):
            fail(
                "provenance.legacy.s1r must be an object",
                stage=stage,
                field="provenance.legacy.s1r",
                expected="object",
                actual=type(provenance["legacy"]["s1r"]).__name__,
            )

    # preprocess / postprocess 结构（语义在算法阶段）
    for name in ("preprocess", "postprocess"):
        block = manifest[name]
        _exact_keys(
            block, ["algorithm", "version", "order", "params"], stage=stage, field=name, label=name
        )
        if not isinstance(block["algorithm"], str) or not block["algorithm"]:
            fail(
                f"{name}.algorithm must be a non-empty string",
                stage=stage,
                field=f"{name}.algorithm",
                expected="non-empty str",
                actual=block["algorithm"],
            )
        if not is_int(block["version"]):
            fail(
                f"{name}.version must be an integer",
                stage=stage,
                field=f"{name}.version",
                expected="int",
                actual=block["version"],
            )
        if not isinstance(block["order"], list) or not all(
            isinstance(step, str) and step for step in block["order"]
        ):
            fail(
                f"{name}.order must be a list of non-empty stage names",
                stage=stage,
                field=f"{name}.order",
                expected="list[str]",
                actual=block["order"],
            )
        if not isinstance(block["params"], dict):
            fail(
                f"{name}.params must be an object",
                stage=stage,
                field=f"{name}.params",
                expected="object",
                actual=type(block["params"]).__name__,
            )

    # entries
    entries = manifest["entries"]
    if not isinstance(entries, dict) or len(entries) != 1:
        fail(
            "entries must contain exactly one entry",
            stage=stage,
            field="entries",
            expected="one of predict/embed",
            actual=(sorted(entries) if isinstance(entries, dict) else type(entries).__name__),
        )
    entry_name, entry = next(iter(entries.items()))
    if entry_name not in ("predict", "embed"):
        fail(
            "unknown entry name",
            stage=stage,
            field="entries",
            expected=["predict", "embed"],
            actual=entry_name,
        )
    _exact_keys(
        entry, sorted(ENTRY_KEYS), stage=stage, field=f"entries.{entry_name}", label="entry"
    )
    validate_rel_path(entry["graph"], stage=stage, field=f"entries.{entry_name}.graph")
    if entry["graph"] != "graphs/model.onnx":
        fail(
            "the graph payload path is fixed by the v1 package contract",
            stage=stage,
            field=f"entries.{entry_name}.graph",
            expected="graphs/model.onnx",
            actual=entry["graph"],
            hint="custom graph paths are not accepted; the graph must be graphs/model.onnx",
        )
    if not is_int(entry["opset"]) or entry["opset"] != 17:
        fail(
            "entry opset must be integer 17",
            stage=stage,
            field=f"entries.{entry_name}.opset",
            expected=17,
            actual=entry["opset"],
        )
    inputs = entry["inputs"]
    if not isinstance(inputs, list) or len(inputs) != 1:
        fail(
            "entry must declare exactly one input",
            stage=stage,
            field=f"entries.{entry_name}.inputs",
            expected="[image]",
            actual=inputs,
        )
    _tensor_basic(inputs[0], field=f"entries.{entry_name}.inputs[0]")
    if inputs[0]["name"] != "image" or inputs[0]["axes"] != "NCHW":
        fail(
            "the single input must be named 'image' with NCHW axes",
            stage=stage,
            field=f"entries.{entry_name}.inputs[0]",
            expected={"name": "image", "axes": "NCHW"},
            actual={"name": inputs[0]["name"], "axes": inputs[0]["axes"]},
        )
    output_tensors = entry["outputs"]
    if not isinstance(output_tensors, list) or not output_tensors:
        fail(
            "entry outputs must be a non-empty list",
            stage=stage,
            field=f"entries.{entry_name}.outputs",
            expected="non-empty list",
            actual=output_tensors,
        )
    output_names: list[str] = []
    for position, tensor in enumerate(output_tensors):
        _tensor_basic(tensor, field=f"entries.{entry_name}.outputs[{position}]")
        output_names.append(tensor["name"])
    if len(set(output_names)) != len(output_names):
        fail(
            "output tensor names must be unique",
            stage=stage,
            field=f"entries.{entry_name}.outputs",
            expected="unique names",
            actual=output_names,
        )
    path_map = entry["output_path_map"]
    if not isinstance(path_map, dict) or set(path_map) != set(output_names):
        fail(
            "output_path_map keys must equal the declared output names",
            stage=stage,
            field=f"entries.{entry_name}.output_path_map",
            expected=sorted(output_names),
            actual=(sorted(path_map) if isinstance(path_map, dict) else type(path_map).__name__),
        )
    for name, original_path in path_map.items():
        if (
            not isinstance(original_path, str)
            or not original_path
            or any(ord(ch) < 32 for ch in original_path)
        ):
            fail(
                "output_path_map values must be non-empty printable strings",
                stage=stage,
                field=f"entries.{entry_name}.output_path_map.{name}",
                expected="non-empty printable str",
                actual=original_path,
            )

    # resources
    resources = manifest["resources"]
    if not isinstance(resources, list):
        fail(
            "resources must be a list",
            stage=stage,
            field="resources",
            expected="list",
            actual=type(resources).__name__,
        )
    seen_resource_paths: set[str] = set()
    for position, resource in enumerate(resources):
        field = f"resources[{position}]"
        _exact_keys(resource, ["role", "path"], stage=stage, field=field, label="resource")
        if not isinstance(resource["role"], str) or not resource["role"]:
            fail(
                "resource role must be a non-empty string",
                stage=stage,
                field=f"{field}.role",
                expected="non-empty str",
                actual=resource["role"],
            )
        validate_rel_path(resource["path"], stage=stage, field=f"{field}.path")
        if resource["path"] in seen_resource_paths:
            fail(
                "duplicate resource path",
                stage=stage,
                field=f"{field}.path",
                expected="unique resource paths",
                actual=resource["path"],
            )
        seen_resource_paths.add(resource["path"])

    # dependencies 结构
    dependencies = manifest["dependencies"]
    _exact_keys(
        dependencies,
        ["runtime", "python", "os", "arch", "provider", "precision", "distributions"],
        stage=stage,
        field="dependencies",
        label="dependencies",
    )
    _exact_keys(
        dependencies["runtime"],
        ["name", "version"],
        stage=stage,
        field="dependencies.runtime",
        label="runtime",
    )
    for key in ("name", "version", "python", "os", "arch", "provider", "precision"):
        value = dependencies["runtime"][key] if key in ("name", "version") else dependencies[key]
        if not isinstance(value, str) or not value:
            fail(
                f"dependencies.{key} must be a non-empty string",
                stage=stage,
                field=f"dependencies.{key}",
                expected="non-empty str",
                actual=value,
            )
    distributions = dependencies["distributions"]
    if not isinstance(distributions, dict) or not distributions:
        fail(
            "dependencies.distributions must be a non-empty object",
            stage=stage,
            field="dependencies.distributions",
            expected="object of name->version",
            actual=type(distributions).__name__,
        )
    for name, version in distributions.items():
        if not isinstance(name, str) or not name or not isinstance(version, str) or not version:
            fail(
                "distribution entries must be non-empty name/version strings",
                stage=stage,
                field="dependencies.distributions",
                expected="str -> str",
                actual={name: version},
            )

    # 固定引用
    if (
        manifest["checksums"] != "checksums.json"
        or manifest["verification"] != "verification/cases.json"
    ):
        fail(
            "checksums/verification must reference the fixed v1 paths",
            stage=stage,
            field="checksums/verification",
            expected={"checksums": "checksums.json", "verification": "verification/cases.json"},
            actual={"checksums": manifest["checksums"], "verification": manifest["verification"]},
        )


# ---------------------------------------------------------------------------
# 2. 安全文件扫描
# ---------------------------------------------------------------------------
def _scan_package_dir(directory: str, root: str, files: dict[str, str]) -> None:
    """递归扫描一个真实目录；符号链接/特殊文件/不可读目录一律以 DVXRuntimeError 拒绝。"""
    try:
        with os.scandir(directory) as iterator:
            entries = sorted(list(iterator), key=lambda entry: entry.name)
    except OSError as exc:
        relative = os.path.relpath(directory, root).replace(os.sep, "/")
        fail(
            "cannot read a package directory",
            stage="package",
            field="package_dir" if relative == "." else relative,
            expected="readable directory tree",
            actual=f"{type(exc).__name__}: {exc}",
            hint="package files/directories must be readable; runtime never ignores unreadable entries",
        )
    for entry in entries:
        relative = os.path.relpath(entry.path, root).replace(os.sep, "/")
        try:
            if entry.is_symlink():
                fail(
                    "symlink inside the package is not allowed",
                    stage="package",
                    field=relative,
                    expected="regular file or directory",
                    actual="symlink",
                )
            if entry.is_dir(follow_symlinks=False):
                _scan_package_dir(entry.path, root, files)
            elif entry.is_file(follow_symlinks=False):
                files[relative] = entry.path
            else:
                fail(
                    "non-regular file inside the package is not allowed",
                    stage="package",
                    field=relative,
                    expected="regular file",
                    actual="special file",
                )
        except DVXRuntimeError:
            raise
        except OSError as exc:
            fail(
                "cannot inspect a package entry",
                stage="package",
                field=relative,
                expected="readable regular file or directory",
                actual=f"{type(exc).__name__}: {exc}",
                hint="check filesystem permissions and mid-scan changes",
            )


def scan_package_files(root: str) -> dict[str, str]:
    """扫描包目录，返回 相对 POSIX 路径 -> 绝对文件路径。

    拒绝根是符号链接、根路径的任一组件是符号链接（``realpath`` 与 ``abspath``
    不一致）、包内任何符号链接文件/目录与非普通文件；所有 ``OSError`` 都包装为
    ``DVXRuntimeError``。返回值中的路径均为绝对路径。
    """
    if not isinstance(root, str) or not root:
        fail(
            "package path must be a non-empty string",
            stage="package",
            field="package_dir",
            expected="existing package directory",
            actual=root,
        )
    root_abs = os.path.abspath(root)
    try:
        root_stat = os.lstat(root_abs)
    except FileNotFoundError:
        fail(
            "package directory does not exist",
            stage="package",
            field="package_dir",
            expected="existing package directory",
            actual=root,
        )
    except OSError as exc:
        fail(
            "cannot inspect the package path",
            stage="package",
            field="package_dir",
            expected="readable package directory",
            actual=f"{type(exc).__name__}: {exc}",
            hint="check the path and filesystem permissions",
        )
    except ValueError as exc:
        fail(
            "package path is not a valid filesystem path",
            stage="package",
            field="package_dir",
            expected="printable path without NUL bytes",
            actual=f"{type(exc).__name__}: {exc}",
        )
    if stat.S_ISLNK(root_stat.st_mode):
        fail(
            "package root must not be a symlink",
            stage="package",
            field="package_dir",
            expected="plain directory",
            actual=root,
        )
    if not stat.S_ISDIR(root_stat.st_mode):
        fail(
            "package path is not a directory",
            stage="package",
            field="package_dir",
            expected="existing package directory",
            actual=root,
            hint="pass the directory that contains manifest.json",
        )
    try:
        resolved = os.path.realpath(root_abs)
    except (OSError, ValueError) as exc:
        fail(
            "cannot resolve the package path",
            stage="package",
            field="package_dir",
            expected="resolvable package directory",
            actual=f"{type(exc).__name__}: {exc}",
        )
    if resolved != root_abs:
        fail(
            "package path must not contain symbolic links",
            stage="package",
            field="package_dir",
            expected="real directory path with no symlinked component",
            actual={"path": root_abs, "resolved": resolved},
            hint="pass the real package directory path, not a symlink or a path through a symlinked parent",
        )
    files: dict[str, str] = {}
    _scan_package_dir(root_abs, root_abs, files)
    return files


def _read_package_file(path: str, *, stage: str, field: str) -> bytes:
    """按已扫描的绝对路径读取普通文件；O_NOFOLLOW 防止扫描后被替换为符号链接。

    所有打开/读取/权限错误都包装为 ``DVXRuntimeError``，不泄漏原生 ``OSError``。
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        fail(
            "cannot open a package file",
            stage=stage,
            field=field,
            expected="readable regular file",
            actual=f"{type(exc).__name__}: {exc}",
            hint="package files must stay regular and readable for the whole load; no symlinks",
        )
    try:
        try:
            info = os.fstat(descriptor)
        except OSError as exc:
            fail(
                "cannot inspect an opened package file",
                stage=stage,
                field=field,
                expected="readable regular file",
                actual=f"{type(exc).__name__}: {exc}",
            )
        if not stat.S_ISREG(info.st_mode):
            fail(
                "package entry changed into a non-regular file during load",
                stage=stage,
                field=field,
                expected="regular file",
                actual="special file",
            )
        try:
            handle = os.fdopen(descriptor, "rb")
        except OSError as exc:
            fail(
                "cannot read a package file",
                stage=stage,
                field=field,
                expected="readable regular file",
                actual=f"{type(exc).__name__}: {exc}",
            )
        descriptor = -1  # 所有权已交给 handle
        with handle:
            try:
                return handle.read()
            except OSError as exc:
                fail(
                    "cannot read a package file",
                    stage=stage,
                    field=field,
                    expected="readable regular file",
                    actual=f"{type(exc).__name__}: {exc}",
                )
    finally:
        if descriptor >= 0:
            try:
                os.close(descriptor)
            except OSError:  # pragma: no cover - 关闭失败无法补救
                pass


# ---------------------------------------------------------------------------
# 3. checksums
# ---------------------------------------------------------------------------
def _validate_checksums_structure(payload: Any) -> list[dict]:
    stage = "checksums"
    _exact_keys(
        payload,
        ["schema_version", "algorithm", "files"],
        stage=stage,
        field="checksums",
        label="checksums",
    )
    if not is_int(payload["schema_version"]) or payload["schema_version"] != 1:
        fail(
            "unsupported checksums schema_version",
            stage=stage,
            field="checksums.schema_version",
            expected=1,
            actual=payload["schema_version"],
        )
    if payload["algorithm"] != "sha256":
        fail(
            "unsupported checksums algorithm",
            stage=stage,
            field="checksums.algorithm",
            expected="sha256",
            actual=payload["algorithm"],
        )
    entries = payload["files"]
    if not isinstance(entries, list):
        fail(
            "checksums.files must be a list",
            stage=stage,
            field="checksums.files",
            expected="list",
            actual=type(entries).__name__,
        )
    seen: set[str] = set()
    paths: list[str] = []
    for position, item in enumerate(entries):
        field = f"checksums.files[{position}]"
        _exact_keys(
            item, ["path", "size", "sha256"], stage=stage, field=field, label="checksum entry"
        )
        validate_rel_path(item["path"], stage=stage, field=f"{field}.path")
        if item["path"] == "checksums.json":
            fail(
                "checksums.json must not reference itself",
                stage=stage,
                field=f"{field}.path",
                expected="any package file except checksums.json",
                actual="checksums.json",
            )
        if item["path"] in seen:
            fail(
                "duplicate checksum path",
                stage=stage,
                field=f"{field}.path",
                expected="unique paths",
                actual=item["path"],
            )
        if not is_int(item["size"]) or item["size"] < 0:
            fail(
                "checksum size must be a non-negative integer",
                stage=stage,
                field=f"{field}.size",
                expected="int >= 0",
                actual=item["size"],
            )
        if not is_hex64(item["sha256"]):
            fail(
                "checksum sha256 must be 64 lowercase hex digits",
                stage=stage,
                field=f"{field}.sha256",
                expected="64 lowercase hex",
                actual=item["sha256"],
            )
        seen.add(item["path"])
        paths.append(item["path"])
    if paths != sorted(paths):
        fail(
            "checksums file paths must be lexicographically sorted",
            stage=stage,
            field="checksums.files",
            expected="sorted by path",
            actual=paths,
        )
    return entries


# ---------------------------------------------------------------------------
# 4. cases 基本结构与可达文件
# ---------------------------------------------------------------------------
_CASE_KEYS = ["id", "images", "batch_size", "inputs", "outputs", "expected", "tolerance"]
_CASE_OPTIONAL_KEYS = ["tasks"]
_CASE_TENSOR_KEYS = ["path", "dtype", "axes", "shape", "byte_order", "size"]


def _validate_case_tensor_record(record: Any, *, field: str, reachable: set[str]) -> dict:
    _exact_keys(
        record, _CASE_TENSOR_KEYS, stage="verification", field=field, label="case tensor record"
    )
    validate_rel_path(record["path"], stage="verification", field=f"{field}.path")
    reachable.add(record["path"])
    if record["dtype"] != "float32":
        fail(
            "case tensor dtype must be float32",
            stage="verification",
            field=f"{field}.dtype",
            expected="float32",
            actual=record["dtype"],
        )
    if not isinstance(record["axes"], str) or record["axes"] not in TENSOR_AXES_RANK:
        fail(
            "case tensor axes must be one of NCHW/NC/ND",
            stage="verification",
            field=f"{field}.axes",
            expected=sorted(TENSOR_AXES_RANK),
            actual=record["axes"],
        )
    shape = record["shape"]
    if not isinstance(shape, list) or not shape or any(not is_int(v) or v <= 0 for v in shape):
        fail(
            "case tensor shape must be a list of positive integers",
            stage="verification",
            field=f"{field}.shape",
            expected="positive ints",
            actual=shape,
        )
    if record["byte_order"] != "little":
        fail(
            "case tensor byte_order must be 'little'",
            stage="verification",
            field=f"{field}.byte_order",
            expected="little",
            actual=record["byte_order"],
        )
    elements = 1
    for value in shape:
        elements *= int(value)
    expected_size = 4 * elements
    if not is_int(record["size"]) or record["size"] != expected_size:
        fail(
            "case tensor size must equal 4 * element count",
            stage="verification",
            field=f"{field}.size",
            expected=expected_size,
            actual=record["size"],
        )
    return record


def _validate_cases_basic(cases_obj: Any, manifest: dict) -> tuple[list[dict], set[str]]:
    stage = "verification"
    _exact_keys(
        cases_obj,
        ["schema_version", "cases"],
        stage=stage,
        field="verification/cases.json",
        label="cases",
    )
    if not is_int(cases_obj["schema_version"]) or cases_obj["schema_version"] != 1:
        fail(
            "unsupported cases schema_version",
            stage=stage,
            field="verification/cases.json.schema_version",
            expected=1,
            actual=cases_obj["schema_version"],
        )
    cases = cases_obj["cases"]
    if not isinstance(cases, list) or not cases:
        fail(
            "verification cases must be a non-empty list",
            stage=stage,
            field="verification/cases.json.cases",
            expected="non-empty list",
            actual=(len(cases) if isinstance(cases, list) else type(cases).__name__),
        )
    seen_ids: set[str] = set()
    reachable: set[str] = {
        "manifest.json",
        "checksums.json",
        manifest["checksums"],
        manifest["verification"],
    }
    entry_name = next(iter(manifest["entries"]))
    entry = manifest["entries"][entry_name]
    reachable.add(entry["graph"])
    for resource in manifest["resources"]:
        reachable.add(resource["path"])
    records: list[dict] = []
    for position, case in enumerate(cases):
        field = f"verification/cases.json.cases[{position}]"
        _exact_keys(case, _CASE_KEYS, _CASE_OPTIONAL_KEYS, stage=stage, field=field, label="case")
        case_id = case["id"]
        if not isinstance(case_id, str) or CASE_ID_RE.fullmatch(case_id) is None:
            fail(
                "case id must be a safe single path segment",
                stage=stage,
                field=f"{field}.id",
                expected="[A-Za-z0-9][A-Za-z0-9._-]{0,127}",
                actual=case_id,
            )
        if case_id in seen_ids:
            fail(
                "duplicate case id",
                stage=stage,
                field=f"{field}.id",
                expected="unique id",
                actual=case_id,
            )
        seen_ids.add(case_id)
        images = case["images"]
        if not isinstance(images, list) or not (1 <= len(images) <= 4):
            fail(
                "case images must list 1..4 package-relative paths",
                stage=stage,
                field=f"{field}.images",
                expected="1..4 paths",
                actual=images,
            )
        for index, path in enumerate(images):
            validate_rel_path(path, stage=stage, field=f"{field}.images[{index}]")
            reachable.add(path)
        if (
            not is_int(case["batch_size"])
            or case["batch_size"] != len(images)
            or not (1 <= case["batch_size"] <= 4)
        ):
            fail(
                "case batch_size must equal the image count (1..4)",
                stage=stage,
                field=f"{field}.batch_size",
                expected=len(images),
                actual=case["batch_size"],
            )
        if "tasks" in case:
            if manifest["task_type"] != "multi_task_classification":
                fail(
                    "only multi-task verification cases may declare tasks routing",
                    stage=stage,
                    field=f"{field}.tasks",
                    expected="absent for this task type",
                    actual=case["tasks"],
                )
            case_tasks = case["tasks"]
            if (
                not isinstance(case_tasks, list)
                or len(case_tasks) != len(images)
                or any(not isinstance(name, str) or not name for name in case_tasks)
            ):
                fail(
                    "case tasks must be one head-name string per image",
                    stage=stage,
                    field=f"{field}.tasks",
                    expected=f"list of {len(images)} non-empty strings",
                    actual=case_tasks,
                )
        for mapping_name in ("inputs", "outputs"):
            mapping = case[mapping_name]
            if not isinstance(mapping, dict):
                fail(
                    f"case {mapping_name} must be an object",
                    stage=stage,
                    field=f"{field}.{mapping_name}",
                    expected="object",
                    actual=type(mapping).__name__,
                )
            for name, record in mapping.items():
                _validate_case_tensor_record(
                    record, field=f"{field}.{mapping_name}.{name}", reachable=reachable
                )
        validate_rel_path(case["expected"], stage=stage, field=f"{field}.expected")
        reachable.add(case["expected"])
        tolerance = case["tolerance"]
        _exact_keys(
            tolerance, ["atol", "rtol"], stage=stage, field=f"{field}.tolerance", label="tolerance"
        )
        for key, expected_value in TOLERANCE.items():
            actual = tolerance[key]
            if not strict_equal(actual, expected_value):
                fail(
                    "case tolerance must equal the fixed v1 tolerance with exact float types",
                    stage=stage,
                    field=f"{field}.tolerance.{key}",
                    expected=expected_value,
                    actual=actual,
                )
        records.append(case)
    return records, reachable


# ---------------------------------------------------------------------------
# 5. 算法/资源语义
# ---------------------------------------------------------------------------
def _validate_preprocess_semantics(preprocess: dict, *, task_type: str, size: int) -> None:
    stage = "algorithms"
    field = "preprocess"
    if preprocess["algorithm"] != PREPROCESS_ALGORITHM:
        fail(
            "unknown preprocessing algorithm",
            stage=stage,
            field=f"{field}.algorithm",
            expected=PREPROCESS_ALGORITHM,
            actual=preprocess["algorithm"],
        )
    if preprocess["version"] != PREPROCESS_VERSION:
        fail(
            "unsupported preprocessing algorithm version",
            stage=stage,
            field=f"{field}.version",
            expected=PREPROCESS_VERSION,
            actual=preprocess["version"],
        )
    expected_order = PREPROCESS_ORDER[task_type]
    if preprocess["order"] != expected_order:
        fail(
            "preprocessing order does not match rgb_stretch/v1",
            stage=stage,
            field=f"{field}.order",
            expected=expected_order,
            actual=preprocess["order"],
        )
    params = preprocess["params"]
    _exact_keys(
        params,
        sorted(PREPROCESS_PARAM_KEYS),
        stage=stage,
        field=f"{field}.params",
        label="preprocess params",
    )
    _exact_keys(
        params["decode"],
        sorted(_FIXED_PREPROCESS_DECODE),
        stage=stage,
        field=f"{field}.params.decode",
        label="decode",
    )
    for key, expected in _FIXED_PREPROCESS_DECODE.items():
        if not strict_equal(params["decode"][key], expected):
            fail(
                "unsupported decode declaration (value and exact JSON type must match)",
                stage=stage,
                field=f"{field}.params.decode.{key}",
                expected=expected,
                actual=params["decode"][key],
            )
    for key, expected in _FIXED_PREPROCESS_SEMANTICS.items():
        if not strict_equal(params[key], expected):
            fail(
                f"unsupported preprocess declaration: {key}",
                stage=stage,
                field=f"{field}.params.{key}",
                expected=expected,
                actual=params[key],
            )
    if not strict_equal(params["size_hw"], [size, size]):
        fail(
            "preprocess size_hw must be [S, S] with exact ints matching the graph input",
            stage=stage,
            field=f"{field}.params.size_hw",
            expected=[size, size],
            actual=params["size_hw"],
        )
    if not strict_equal(params["resize"], {"mode": "stretch", "antialias": False}):
        fail(
            "preprocess resize must be stretch without antialias (exact bool false)",
            stage=stage,
            field=f"{field}.params.resize",
            expected={"mode": "stretch", "antialias": False},
            actual=params["resize"],
        )
    if not strict_equal(params["pad"], {"enabled": False}):
        fail(
            "preprocess pad must be disabled with exact bool false (no letterbox/pad in v1)",
            stage=stage,
            field=f"{field}.params.pad",
            expected={"enabled": False},
            actual=params["pad"],
        )
    if task_type in ("classification", "multi_task_classification"):
        expected_crop = {
            "enabled": True,
            "type": "center_crop",
            "size_hw": [size, size],
            "identity": True,
        }
        expected_scale_op, expected_scale = "multiply", 1.0 / 255.0
    elif task_type in ("detection", "segmentation"):
        expected_crop = {"enabled": False}
        expected_scale_op, expected_scale = "multiply", 1.0 / 255.0
    else:
        expected_crop = {"enabled": False}
        expected_scale_op, expected_scale = "divide", 255.0
    if not strict_equal(params["crop"], expected_crop):
        fail(
            "preprocess crop does not match the approved route (exact value and JSON types)",
            stage=stage,
            field=f"{field}.params.crop",
            expected=expected_crop,
            actual=params["crop"],
        )
    if not strict_equal(params["scale_op"], expected_scale_op) or not strict_equal(
        params["scale"], expected_scale
    ):
        fail(
            "preprocess scale does not match the approved route (scale must be an exact float)",
            stage=stage,
            field=f"{field}.params.scale",
            expected={"scale_op": expected_scale_op, "scale": expected_scale},
            actual={"scale_op": params["scale_op"], "scale": params["scale"]},
        )
    for key in ("mean", "std"):
        values = params[key]
        if (
            not isinstance(values, list)
            or len(values) != 3
            or any(not is_finite_float(v) for v in values)
        ):
            fail(
                f"preprocess {key} must be three finite floats",
                stage=stage,
                field=f"{field}.params.{key}",
                expected="[r, g, b] finite floats",
                actual=values,
            )
    if any(v <= 0.0 for v in params["std"]):
        fail(
            "preprocess std must be positive",
            stage=stage,
            field=f"{field}.params.std",
            expected="all > 0",
            actual=params["std"],
        )
    if not strict_equal(
        params["geometry"],
        {
            "scale": "processed_hw_over_original_hw",
            "offset_hw": [0, 0],
            "letterbox": False,
        },
    ):
        fail(
            "preprocess geometry must declare per-sample scale, zero int offsets and no letterbox (exact types)",
            stage=stage,
            field=f"{field}.params.geometry",
            expected={
                "scale": "processed_hw_over_original_hw",
                "offset_hw": [0, 0],
                "letterbox": False,
            },
            actual=params["geometry"],
        )


def _validate_postprocess_semantics(postprocess: dict, *, task_type: str, output_dim: int) -> str:
    stage = "algorithms"
    field = "postprocess"
    expected_algorithm = POSTPROCESS_ALGORITHM[task_type]
    if postprocess["algorithm"] != expected_algorithm:
        fail(
            "unknown or mismatched postprocess algorithm for this task",
            stage=stage,
            field=f"{field}.algorithm",
            expected=expected_algorithm,
            actual=postprocess["algorithm"],
        )
    if postprocess["version"] != POSTPROCESS_VERSION:
        fail(
            "unsupported postprocess algorithm version",
            stage=stage,
            field=f"{field}.version",
            expected=POSTPROCESS_VERSION,
            actual=postprocess["version"],
        )
    expected_order = POSTPROCESS_ORDER[task_type]
    if postprocess["order"] != expected_order:
        fail(
            "postprocess order does not match the approved algorithm",
            stage=stage,
            field=f"{field}.order",
            expected=expected_order,
            actual=postprocess["order"],
        )
    params = postprocess["params"]
    _exact_keys(
        params,
        sorted(POSTPROCESS_PARAM_KEYS[task_type]),
        stage=stage,
        field=f"{field}.params",
        label="postprocess params",
    )
    if task_type == "classification":
        expected = {
            "input": "output",
            "class_axis": -1,
            "top_k_max": 5,
            "tie_break": "score_descending_then_id_ascending",
            "probability_tolerance": dict(TOLERANCE),
        }
        for key, value in expected.items():
            if not strict_equal(params[key], value):
                fail(
                    f"postprocess param {key} does not match softmax_topk/v1 (exact value and JSON type)",
                    stage=stage,
                    field=f"{field}.params.{key}",
                    expected=value,
                    actual=params[key],
                )
        return params["input"]
    if task_type == "detection":
        expected = {
            "cls_outputs": [f"cls_{index}" for index in range(4)],
            "reg_outputs": [f"reg_{index}" for index in range(4)],
            "strides": [4, 8, 16, 32],
            "topk_per_level": 1000,
            "score_activation": "sigmoid",
            "reg_activation": "none",
            "grid_offset": 0.5,
            "ltrb_unit": "stride",
            "flatten_order": "location_major_then_class",
            "tie_break": "score_descending_then_level_ascending_then_flat_index_ascending",
            "processed_clip": {"min": 0, "max": "S"},
            "coord_order": "xyxy",
            "class_offset": "label_times_max_coord_plus_one",
            "max_coord_scope": "per_image_retained_candidates_all_four_coords",
            "nms_iou_epsilon": 1e-8,
            "nms_suppression": "iou_greater_than_threshold",
            "nms_area_plus_one": False,
            "nms_order": "score_descending_then_level_ascending_then_flat_index_ascending",
            "nms_truncation": "max_detections",
            "geometry": {
                "scale": "processed_hw_over_original_hw",
                "offset_hw": [0, 0],
                "letterbox": False,
            },
        }
        for key, value in expected.items():
            if not strict_equal(params[key], value):
                fail(
                    f"postprocess param {key} does not match yolo_ltrb_nms/v1 (exact value and JSON type)",
                    stage=stage,
                    field=f"{field}.params.{key}",
                    expected=value,
                    actual=params[key],
                )
        for key in ("score_threshold", "iou_threshold"):
            value = params[key]
            if not is_finite_number(value) or not (0.0 <= float(value) <= 1.0):
                fail(
                    f"postprocess {key} must be a finite number in [0, 1]",
                    stage=stage,
                    field=f"{field}.params.{key}",
                    expected="finite number in [0, 1]",
                    actual=value,
                )
        if not is_int(params["max_detections"]) or params["max_detections"] < 1:
            fail(
                "postprocess max_detections must be a positive integer",
                stage=stage,
                field=f"{field}.params.max_detections",
                expected="positive int",
                actual=params["max_detections"],
            )
        return ""
    if task_type == "segmentation":
        expected = {
            "input": "output",
            "class_axis": 1,
            "tie_break": "lowest_class_id",
            "resize": "nearest",
            "resize_index": "floor(dst*src_size/dst_size)",
            "resize_stage": "after_argmax",
            "remap": "none",
            "geometry": {
                "scale": "processed_hw_over_original_hw",
                "offset_hw": [0, 0],
                "letterbox": False,
            },
        }
        for key, value in expected.items():
            if not strict_equal(params[key], value):
                fail(
                    f"postprocess param {key} does not match semantic_argmax_nearest/v1 (exact value and JSON type)",
                    stage=stage,
                    field=f"{field}.params.{key}",
                    expected=value,
                    actual=params[key],
                )
        return params["input"]
    if task_type == "multi_task_classification":
        head_order = params["head_order"]
        if (
            not isinstance(head_order, list)
            or not head_order
            or any(
                not isinstance(name, str) or not name or name != name.strip() for name in head_order
            )
            or len(set(head_order)) != len(head_order)
        ):
            fail(
                "postprocess head_order must be a non-empty list of unique stripped head names",
                stage=stage,
                field=f"{field}.params.head_order",
                expected="ordered unique head names",
                actual=head_order,
            )
        head_outputs = params["head_outputs"]
        if (
            not isinstance(head_outputs, dict)
            or set(head_outputs) != set(head_order)
            or any(
                not isinstance(head_outputs[name], str) or head_outputs[name] != name
                for name in head_order
            )
        ):
            fail(
                "postprocess head_outputs must map each head name to the same-named graph output",
                stage=stage,
                field=f"{field}.params.head_outputs",
                expected={name: name for name in head_order},
                actual=head_outputs,
            )
        expected = {
            "class_axis": -1,
            "top_k_max": 5,
            "tie_break": "score_descending_then_id_ascending",
            "probability_tolerance": dict(TOLERANCE),
            "tasks_none": "all_heads_in_class_order",
            "tasks_given": "one_head_per_sample_positional",
            "unknown_head": "reject_before_inference",
            "length_mismatch": "reject_before_inference",
        }
        for key, value in expected.items():
            if not strict_equal(params[key], value):
                fail(
                    f"postprocess param {key} does not match routed_softmax_topk/v1 (exact value and JSON type)",
                    stage=stage,
                    field=f"{field}.params.{key}",
                    expected=value,
                    actual=params[key],
                )
        return ""
    expected_feature_space = params["feature_space"]
    if not isinstance(expected_feature_space, str) or not expected_feature_space.strip():
        fail(
            "postprocess feature_space must be a non-empty string",
            stage=stage,
            field=f"{field}.params.feature_space",
            expected="non-empty str",
            actual=expected_feature_space,
        )
    expected = {
        "input": "embedding",
        "feature_space": expected_feature_space,
        "embedding_dim": output_dim,
        "normalization": "l2",
        "similarity": "cosine",
        "norm_target": 1.0,
        "norm_tolerance": dict(TOLERANCE),
    }
    for key, value in expected.items():
        if not strict_equal(params[key], value):
            fail(
                f"postprocess param {key} does not match embedding_identity/v1 (exact value and JSON type)",
                stage=stage,
                field=f"{field}.params.{key}",
                expected=value,
                actual=params[key],
            )
    if not is_int(params["embedding_dim"]) or params["embedding_dim"] <= 0:
        fail(
            "postprocess embedding_dim must be a positive integer",
            stage=stage,
            field=f"{field}.params.embedding_dim",
            expected="positive int",
            actual=params["embedding_dim"],
        )
    return params["input"]


def _load_classes_table(
    file_bytes: Mapping[str, bytes], file_path: str, *, expected_count: int
) -> tuple[str, ...]:
    stage = "resources"
    if file_path not in file_bytes:
        fail(
            "classes resource file is missing",
            stage=stage,
            field=file_path,
            expected="files listed in checksums",
            actual="missing",
        )
    payload = loads_strict(file_bytes[file_path], stage=stage, field=file_path)
    _exact_keys(payload, ["classes"], stage=stage, field=file_path, label="classes table")
    classes = payload["classes"]
    if not isinstance(classes, list) or not classes:
        fail(
            "classes must be a non-empty list",
            stage=stage,
            field=f"{file_path}.classes",
            expected="non-empty list",
            actual=classes,
        )
    seen: set[str] = set()
    for index, name in enumerate(classes):
        if not isinstance(name, str) or name == "" or name != name.strip():
            fail(
                "class names must be non-empty strings without leading/trailing whitespace",
                stage=stage,
                field=f"{file_path}.classes[{index}]",
                expected="non-empty stripped str",
                actual=name,
            )
        if name in seen:
            fail(
                "duplicate class name",
                stage=stage,
                field=f"{file_path}.classes[{index}]",
                expected="unique exact names",
                actual=name,
                hint="duplicates are rejected, never auto-deduplicated",
            )
        seen.add(name)
    if len(classes) != expected_count:
        fail(
            "class table length must equal the model output class count",
            stage=stage,
            field=f"{file_path}.classes",
            expected=expected_count,
            actual=len(classes),
        )
    return tuple(classes)


def _validate_class_names_list(classes: Any, *, field: str) -> tuple[str, ...]:
    if not isinstance(classes, list) or not classes:
        fail(
            "classes must be a non-empty list",
            stage="resources",
            field=field,
            expected="non-empty list",
            actual=classes,
        )
    seen: set[str] = set()
    result: list[str] = []
    for index, name in enumerate(classes):
        if not isinstance(name, str) or name == "" or name != name.strip():
            fail(
                "class names must be non-empty strings without leading/trailing whitespace",
                stage="resources",
                field=f"{field}[{index}]",
                expected="non-empty stripped str",
                actual=name,
            )
        if name in seen:
            fail(
                "duplicate class name",
                stage="resources",
                field=f"{field}[{index}]",
                expected="unique exact names",
                actual=name,
                hint="duplicates are rejected, never auto-deduplicated",
            )
        seen.add(name)
        result.append(name)
    return tuple(result)


def _load_heads_table(
    file_bytes: Mapping[str, bytes], file_path: str
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """读取多任务 ``{"heads":[{"name","classes"}]}``；头名有序、唯一、逐头独立类表。"""
    stage = "resources"
    if file_path not in file_bytes:
        fail(
            "classes resource file is missing",
            stage=stage,
            field=file_path,
            expected="files listed in checksums",
            actual="missing",
        )
    payload = loads_strict(file_bytes[file_path], stage=stage, field=file_path)
    _exact_keys(payload, ["heads"], stage=stage, field=file_path, label="multi-task classes table")
    heads = payload["heads"]
    if not isinstance(heads, list) or not heads:
        fail(
            "multi-task heads must be a non-empty ordered list",
            stage=stage,
            field=f"{file_path}.heads",
            expected="non-empty list",
            actual=heads,
        )
    result: list[tuple[str, tuple[str, ...]]] = []
    seen_names: set[str] = set()
    for index, item in enumerate(heads):
        field = f"{file_path}.heads[{index}]"
        if not isinstance(item, dict):
            fail(
                "multi-task head entry must be an object",
                stage=stage,
                field=field,
                expected={"name": "str", "classes": ["..."]},
                actual=type(item).__name__,
            )
        _exact_keys(item, ["name", "classes"], stage=stage, field=field, label="head entry")
        name = item["name"]
        if not isinstance(name, str) or not name or name != name.strip():
            fail(
                "head name must be a non-empty stripped string",
                stage=stage,
                field=f"{field}.name",
                expected="non-empty stripped str",
                actual=name,
            )
        if name in seen_names:
            fail(
                "duplicate head name",
                stage=stage,
                field=f"{field}.name",
                expected="unique head names",
                actual=name,
            )
        seen_names.add(name)
        classes = _validate_class_names_list(item["classes"], field=f"{field}.classes")
        result.append((name, classes))
    return tuple(result)


def _validate_retrieval_legacy(
    manifest: dict,
    *,
    size: int,
    output_dim: int,
    preprocess: dict,
    postprocess_params: dict,
) -> None:
    stage = "provenance"
    provenance = manifest["provenance"]
    if "legacy" not in provenance:
        fail(
            "retrieval packages must preserve provenance.legacy.s1r",
            stage=stage,
            field="provenance.legacy",
            expected="legacy.s1r from the same-weight S1-R export",
            actual="missing",
        )
    legacy = provenance["legacy"]["s1r"]
    missing = sorted(LEGACY_PROVENANCE_REQUIRED - set(legacy))
    extra = sorted(set(legacy) - LEGACY_PROVENANCE_KEYS)
    if missing or extra:
        fail(
            "legacy.s1r fields do not match the S1-R provenance schema",
            stage=stage,
            field="provenance.legacy.s1r",
            expected=sorted(LEGACY_PROVENANCE_KEYS),
            actual={"missing": missing, "unknown": extra},
        )
    if not is_int(legacy["schema_version"]) or legacy["schema_version"] != 1:
        fail(
            "legacy.s1r schema_version must be 1",
            stage=stage,
            field="provenance.legacy.s1r.schema_version",
            expected=1,
            actual=legacy["schema_version"],
        )
    if legacy["entry"] != "embed":
        fail(
            "legacy.s1r entry must be 'embed'",
            stage=stage,
            field="provenance.legacy.s1r.entry",
            expected="embed",
            actual=legacy["entry"],
        )
    if not isinstance(legacy["feature_space"], str) or not legacy["feature_space"].strip():
        fail(
            "legacy.s1r feature_space must be a non-empty string",
            stage=stage,
            field="provenance.legacy.s1r.feature_space",
            expected="non-empty str",
            actual=legacy["feature_space"],
        )
    if not is_int(legacy["embedding_dim"]) or legacy["embedding_dim"] <= 0:
        fail(
            "legacy.s1r embedding_dim must be a positive integer",
            stage=stage,
            field="provenance.legacy.s1r.embedding_dim",
            expected="positive int",
            actual=legacy["embedding_dim"],
        )
    if legacy["similarity"] != "cosine" or legacy["normalization"] != "l2":
        fail(
            "legacy.s1r supports cosine + L2 only",
            stage=stage,
            field="provenance.legacy.s1r.similarity",
            expected={"similarity": "cosine", "normalization": "l2"},
            actual={"similarity": legacy["similarity"], "normalization": legacy["normalization"]},
        )
    if not isinstance(legacy["model_type"], str) or not legacy["model_type"]:
        fail(
            "legacy.s1r model_type must be a non-empty string",
            stage=stage,
            field="provenance.legacy.s1r.model_type",
            expected="non-empty str",
            actual=legacy["model_type"],
        )
    for key in ("model_structure_sha256", "model_weights_sha256"):
        if not is_hex64(legacy[key]):
            fail(
                f"legacy.s1r {key} must be 64 lowercase hex digits",
                stage=stage,
                field=f"provenance.legacy.s1r.{key}",
                expected="64 lowercase hex",
                actual=legacy[key],
            )
    if not isinstance(legacy["model_weights_scope"], str) or not legacy["model_weights_scope"]:
        fail(
            "legacy.s1r model_weights_scope must be a non-empty string",
            stage=stage,
            field="provenance.legacy.s1r.model_weights_scope",
            expected="non-empty str",
            actual=legacy["model_weights_scope"],
        )
    if (
        "training_head_included_in_weight_fingerprint" in legacy
        and legacy["training_head_included_in_weight_fingerprint"] is not True
    ):
        fail(
            "legacy.s1r training_head_included_in_weight_fingerprint must be true",
            stage=stage,
            field="provenance.legacy.s1r.training_head_included_in_weight_fingerprint",
            expected=True,
            actual=legacy["training_head_included_in_weight_fingerprint"],
        )
    if legacy["model_id"] != f"{legacy['model_type']}:{legacy['model_weights_sha256']}":
        fail(
            "legacy.s1r model_id must be '<model_type>:<model_weights_sha256>'",
            stage=stage,
            field="provenance.legacy.s1r.model_id",
            expected=f"{legacy['model_type']}:{legacy['model_weights_sha256']}",
            actual=legacy["model_id"],
        )
    checks = [
        ("model_type", legacy["model_type"], provenance["model_type"]),
        (
            "model_structure_sha256",
            legacy["model_structure_sha256"],
            provenance["model_structure_sha256"],
        ),
        (
            "model_weights_sha256",
            legacy["model_weights_sha256"],
            provenance["model_weights_sha256"],
        ),
        ("model_weights_scope", legacy["model_weights_scope"], provenance["model_weights_scope"]),
        ("model_id(structure)", manifest["model_id"], "sha256:" + legacy["model_structure_sha256"]),
        ("weights_id(content)", manifest["weights_id"], "sha256:" + legacy["model_weights_sha256"]),
        ("feature_space", legacy["feature_space"], postprocess_params["feature_space"]),
        ("embedding_dim", legacy["embedding_dim"], output_dim),
    ]
    for label, left, right in checks:
        if left != right:
            fail(
                f"legacy.s1r cross-check failed: {label}",
                stage=stage,
                field=f"provenance.legacy.s1r.{label}",
                expected=right,
                actual=left,
            )

    preprocessing = legacy["preprocessing"]
    _exact_keys(
        preprocessing,
        ["descriptor", "fingerprint"],
        stage=stage,
        field="provenance.legacy.s1r.preprocessing",
        label="legacy preprocessing",
    )
    if not is_hex64(preprocessing["fingerprint"]):
        fail(
            "legacy preprocessing fingerprint must be 64 lowercase hex digits",
            stage=stage,
            field="provenance.legacy.s1r.preprocessing.fingerprint",
            expected="64 lowercase hex",
            actual=preprocessing["fingerprint"],
        )
    descriptor = preprocessing["descriptor"]
    _exact_keys(
        descriptor,
        sorted(LEGACY_PREPROCESS_DESCRIPTOR_KEYS),
        stage=stage,
        field="provenance.legacy.s1r.preprocessing.descriptor",
        label="legacy preprocessing descriptor",
    )
    if canonical_sha256(descriptor) != preprocessing["fingerprint"]:
        fail(
            "legacy preprocessing fingerprint does not match its descriptor",
            stage=stage,
            field="provenance.legacy.s1r.preprocessing.fingerprint",
            expected=canonical_sha256(descriptor),
            actual=preprocessing["fingerprint"],
        )
    if descriptor["schema_version"] != "s1r-preprocess-v1":
        fail(
            "legacy preprocessing descriptor schema_version is not 's1r-preprocess-v1'",
            stage=stage,
            field="provenance.legacy.s1r.preprocessing.descriptor.schema_version",
            expected="s1r-preprocess-v1",
            actual=descriptor["schema_version"],
        )
    decode = descriptor["decode"]
    _exact_keys(
        decode,
        sorted(_FIXED_PREPROCESS_DECODE),
        stage=stage,
        field="provenance.legacy.s1r.preprocessing.descriptor.decode",
        label="legacy decode",
    )
    for key, expected in _FIXED_PREPROCESS_DECODE.items():
        if not strict_equal(decode[key], expected):
            fail(
                "legacy decode does not match cv2 IMREAD_COLOR + BGR->RGB (exact value and JSON type)",
                stage=stage,
                field=f"provenance.legacy.s1r.preprocessing.descriptor.decode.{key}",
                expected=expected,
                actual=decode[key],
            )
    if (
        descriptor["color"] != "RGB"
        or descriptor["layout"] != "CHW"
        or descriptor["output_dtype"] != "float32"
    ):
        fail(
            "legacy preprocessing descriptor must declare RGB/CHW/float32",
            stage=stage,
            field="provenance.legacy.s1r.preprocessing.descriptor",
            expected={"color": "RGB", "layout": "CHW", "output_dtype": "float32"},
            actual={
                "color": descriptor["color"],
                "layout": descriptor["layout"],
                "output_dtype": descriptor["output_dtype"],
            },
        )
    if (
        descriptor["crop"] is not None
        or descriptor["pad"] is not None
        or descriptor["augmentation"] is not None
    ):
        fail(
            "legacy retrieval preprocessing must have no crop/pad/augmentation",
            stage=stage,
            field="provenance.legacy.s1r.preprocessing.descriptor",
            expected={"crop": None, "pad": None, "augmentation": None},
            actual={
                "crop": descriptor["crop"],
                "pad": descriptor["pad"],
                "augmentation": descriptor["augmentation"],
            },
        )
    resize = descriptor["resize"]
    _exact_keys(
        resize,
        [
            "height",
            "width",
            "op",
            "interpolation",
            "interpolation_code",
            "aspect_ratio",
            "antialias",
        ],
        stage=stage,
        field="provenance.legacy.s1r.preprocessing.descriptor.resize",
        label="legacy resize",
    )
    try:
        import cv2
    except ImportError as exc:
        raise dependency_import_error(
            exc, context="retrieval legacy preprocessing validation"
        ) from exc

    if (
        resize["height"] != size
        or resize["width"] != size
        or any(not is_int(resize[key]) for key in ("height", "width"))
        or resize["op"] != "cv2.resize"
        or resize["interpolation"] != "INTER_LINEAR"
        or not is_int(resize["interpolation_code"])
        or resize["interpolation_code"] != int(cv2.INTER_LINEAR)
        or resize["aspect_ratio"] != "stretch"
        or resize["antialias"] is not False
    ):
        fail(
            "legacy resize does not match fixed cv2 INTER_LINEAR stretch to (S, S)",
            stage=stage,
            field="provenance.legacy.s1r.preprocessing.descriptor.resize",
            expected={
                "height": size,
                "width": size,
                "op": "cv2.resize",
                "interpolation": "INTER_LINEAR",
                "interpolation_code": int(cv2.INTER_LINEAR),
                "aspect_ratio": "stretch",
                "antialias": False,
            },
            actual=resize,
        )
    normalization = descriptor["normalization"]
    _exact_keys(
        normalization,
        ["scale", "mean", "std", "formula", "dtype"],
        stage=stage,
        field="provenance.legacy.s1r.preprocessing.descriptor.normalization",
        label="legacy normalization",
    )
    if (
        normalization["scale"] != "1/255"
        or normalization["formula"] != "(pixel/255 - mean) / std"
        or normalization["dtype"] != "float32"
    ):
        fail(
            "legacy normalization must declare scale 1/255, formula '(pixel/255 - mean) / std', dtype float32",
            stage=stage,
            field="provenance.legacy.s1r.preprocessing.descriptor.normalization",
            expected={"scale": "1/255", "formula": "(pixel/255 - mean) / std", "dtype": "float32"},
            actual=normalization,
        )
    for key in ("mean", "std"):
        legacy_values = normalization[key]
        manifest_values = preprocess["params"][key]
        if (
            not isinstance(legacy_values, list)
            or len(legacy_values) != 3
            or any(not is_finite_float(v) for v in legacy_values)
        ):
            fail(
                f"legacy normalization {key} must be three finite floats",
                stage=stage,
                field=f"provenance.legacy.s1r.preprocessing.descriptor.normalization.{key}",
                expected="[r, g, b] finite floats",
                actual=legacy_values,
            )
        for axis, (legacy_value, manifest_value) in enumerate(zip(legacy_values, manifest_values)):
            if abs(legacy_value - manifest_value) > 1e-6:
                fail(
                    f"legacy normalization {key}[{axis}] must match manifest preprocess",
                    stage=stage,
                    field=f"provenance.legacy.s1r.preprocessing.descriptor.normalization.{key}[{axis}]",
                    expected=manifest_value,
                    actual=legacy_value,
                )
    if any(v <= 0.0 for v in normalization["std"]):
        fail(
            "legacy normalization std must be positive",
            stage=stage,
            field="provenance.legacy.s1r.preprocessing.descriptor.normalization.std",
            expected="all > 0",
            actual=normalization["std"],
        )


def _installed_distribution_version(name: str) -> str | None:
    """查询已安装发行物版本；未安装返回 None，元数据读取错误包装为依赖阶段错误。"""
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001 - 元数据 I/O/格式错误统一诊断
        fail(
            "cannot read installed distribution metadata",
            stage="dependencies",
            field=f"dependencies.distributions.{name}",
            expected="readable installed package metadata",
            actual=f"{type(exc).__name__}: {exc}",
            hint="repair the runtime environment installation; runtime never auto-installs",
        )
        return None  # pragma: no cover - fail 已抛


def _validate_dependencies(manifest: dict) -> None:
    stage = "dependencies"
    dependencies = manifest["dependencies"]
    runtime = dependencies["runtime"]
    if runtime["name"] != RUNTIME_NAME:
        fail(
            "package runtime dependency name is not supported",
            stage=stage,
            field="dependencies.runtime.name",
            expected=RUNTIME_NAME,
            actual=runtime["name"],
        )
    if runtime["version"] != RUNTIME_VERSION:
        fail(
            "package requires a different dvx-runtime version",
            stage=stage,
            field="dependencies.runtime.version",
            expected=RUNTIME_VERSION,
            actual=runtime["version"],
            hint="install the dvx-runtime version declared by the package; runtime never auto-installs",
        )
    if (
        dependencies["python"] != RUNTIME_PYTHON
        or f"{sys.version_info.major}.{sys.version_info.minor}" != RUNTIME_PYTHON
    ):
        fail(
            "package requires Python 3.11",
            stage=stage,
            field="dependencies.python",
            expected=RUNTIME_PYTHON,
            actual=f"declared={dependencies['python']}, running={sys.version_info.major}.{sys.version_info.minor}",
        )
    if dependencies["os"] != RUNTIME_OS or not sys.platform.startswith(RUNTIME_OS):
        fail(
            "package requires Linux",
            stage=stage,
            field="dependencies.os",
            expected=RUNTIME_OS,
            actual=f"declared={dependencies['os']}, running={sys.platform}",
        )
    if dependencies["arch"] != RUNTIME_ARCH or platform.machine() != RUNTIME_ARCH:
        fail(
            "package requires x86_64",
            stage=stage,
            field="dependencies.arch",
            expected=RUNTIME_ARCH,
            actual=f"declared={dependencies['arch']}, running={platform.machine()}",
        )
    if dependencies["provider"] != RUNTIME_PROVIDER:
        fail(
            "package provider must be CPUExecutionProvider",
            stage=stage,
            field="dependencies.provider",
            expected=RUNTIME_PROVIDER,
            actual=dependencies["provider"],
        )
    if dependencies["precision"] != RUNTIME_PRECISION:
        fail(
            "package precision must be float32",
            stage=stage,
            field="dependencies.precision",
            expected=RUNTIME_PRECISION,
            actual=dependencies["precision"],
        )

    distributions = dependencies["distributions"]
    for name in REQUIRED_DISTRIBUTIONS:
        if name not in distributions:
            fail(
                f"dependencies.distributions is missing {name}",
                stage=stage,
                field="dependencies.distributions",
                expected=list(REQUIRED_DISTRIBUTIONS) + ["one OpenCV distribution"],
                actual=sorted(distributions),
            )
    opencv_declared = [name for name in OPENCV_DISTRIBUTIONS if name in distributions]
    if opencv_declared != ["opencv-python-headless"]:
        fail(
            "the approved v1 runtime OpenCV distribution is opencv-python-headless",
            stage=stage,
            field="dependencies.distributions",
            expected=["opencv-python-headless"],
            actual=opencv_declared,
            hint="declare exactly opencv-python-headless; GUI opencv-python is never approved",
        )
    for name, declared in distributions.items():
        installed = _installed_distribution_version(name)
        if installed is None:
            fail(
                f"required distribution {name} is not installed",
                stage=stage,
                field=f"dependencies.distributions.{name}",
                expected=declared,
                actual="not installed",
                hint="install the locked runtime environment; runtime never auto-installs",
            )
        if installed != declared:
            fail(
                f"distribution {name} version does not match the package requirement",
                stage=stage,
                field=f"dependencies.distributions.{name}",
                expected=declared,
                actual=installed,
            )
    other_opencv = [name for name in OPENCV_DISTRIBUTIONS if name != "opencv-python-headless"]
    for name in other_opencv:
        installed = _installed_distribution_version(name)
        if installed is None:
            continue
        # 同版本也不允许：cv2 模块只能来自单一 OpenCV 发行物（headless）。
        fail(
            f"conflicting OpenCV distribution installed: {name}",
            stage=stage,
            field=f"dependencies.distributions.{name}",
            expected="not installed (only opencv-python-headless approved)",
            actual=installed,
            hint="remove GUI opencv-python and install exactly the headless distribution from the runtime lock",
        )

    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise dependency_import_error(exc, context="dependency validation") from exc

    numpy_declared = distributions.get("numpy")
    if numpy_declared is not None and np.__version__ != numpy_declared:
        fail(
            "NumPy module version does not match the package requirement",
            stage=stage,
            field="dependencies.distributions.numpy",
            expected=numpy_declared,
            actual=np.__version__,
        )
    opencv_declared_version = distributions[opencv_declared[0]]
    opencv_base = ".".join(opencv_declared_version.split(".")[:3])
    if cv2.__version__ != opencv_base:
        fail(
            "cv2 module version does not match the OpenCV distribution requirement",
            stage=stage,
            field=f"dependencies.distributions.{opencv_declared[0]}",
            expected=opencv_base,
            actual=cv2.__version__,
        )
    try:
        import onnxruntime as ort
    except Exception as exc:
        err = dependency_import_error(
            exc,
            context="dependency validation",
            field="dependencies.distributions.onnxruntime",
            label="onnxruntime",
        )
        declared = distributions.get("onnxruntime")
        if declared:
            err.expected = f"importable onnxruntime for declared version {declared}"
        raise err from exc
    if (
        distributions.get("onnxruntime") is not None
        and ort.__version__ != distributions["onnxruntime"]
    ):
        fail(
            "onnxruntime module version does not match the package requirement",
            stage=stage,
            field="dependencies.distributions.onnxruntime",
            expected=distributions["onnxruntime"],
            actual=ort.__version__,
        )
    if "CPUExecutionProvider" not in ort.get_available_providers() or ort.get_device() != "CPU":
        fail(
            "onnxruntime CPU provider is unavailable",
            stage=stage,
            field="dependencies.provider",
            expected="CPUExecutionProvider on CPU",
            actual={"providers": ort.get_available_providers(), "device": ort.get_device()},
        )


# ---------------------------------------------------------------------------
# 6. 样例语义（读取张量字节与 expected JSON）
# ---------------------------------------------------------------------------
def _read_tensor(
    record: dict, file_bytes: Mapping[str, bytes], *, field: str, expected_shape: list[int]
) -> np.ndarray:
    path = record["path"]
    if path not in file_bytes:
        fail(
            "case tensor file is missing",
            stage="verification",
            field=field,
            expected=path,
            actual="missing",
        )
    data = file_bytes[path]
    if len(data) != record["size"]:
        fail(
            "case tensor file length does not match its record",
            stage="verification",
            field=field,
            expected=record["size"],
            actual=len(data),
        )
    if record["shape"] != expected_shape:
        fail(
            "case tensor shape does not match the manifest declaration",
            stage="verification",
            field=field,
            expected=expected_shape,
            actual=record["shape"],
        )
    try:
        array = (
            np.frombuffer(data, dtype="<f4")
            .reshape(tuple(expected_shape))
            .astype(np.float32, copy=True)
        )
    except (ValueError, OverflowError, MemoryError) as exc:
        fail(
            "case tensor bytes cannot be decoded as the declared float32 shape",
            stage="verification",
            field=field,
            expected=f"little-endian float32 bytes for shape {expected_shape}",
            actual=f"{type(exc).__name__}: {exc}",
        )
    if not bool(np.isfinite(array).all()):
        fail(
            "case tensor contains non-finite values",
            stage="verification",
            field=field,
            expected="all finite float32",
            actual="non-finite values present",
        )
    return np.ascontiguousarray(array)


def _validate_cases_semantics(
    manifest: dict,
    *,
    task_type: str,
    records: list[dict],
    file_bytes: Mapping[str, bytes],
    input_tensor: dict,
    output_tensors: Sequence[dict],
    classes: Sequence[str] | None,
    heads: Sequence[tuple[str, Sequence[str]]] | None = None,
    embedding_dim: int | None,
    feature_space: str | None,
) -> tuple[VerificationCase, ...]:
    stage = "verification"
    declared_outputs = {tensor["name"]: tensor for tensor in output_tensors}
    input_shape = input_tensor["shape"]
    size = int(input_shape[2])
    cases: list[VerificationCase] = []
    for record in records:
        case_id = record["id"]
        field = f"verification/cases.json.cases[{case_id}]"
        batch = record["batch_size"]
        image_bytes: list[bytes] = []
        for index, image_path in enumerate(record["images"]):
            if image_path not in file_bytes:
                fail(
                    "verification image is missing from the verified file set",
                    stage=stage,
                    field=f"{field}.images[{index}]",
                    expected=image_path,
                    actual="missing",
                )
            image_bytes.append(file_bytes[image_path])
        inputs = record["inputs"]
        if set(inputs) != {input_tensor["name"]}:
            fail(
                "case inputs must declare exactly the graph input name",
                stage=stage,
                field=f"{field}.inputs",
                expected=[input_tensor["name"]],
                actual=sorted(inputs),
            )
        input_record = inputs[input_tensor["name"]]
        expected_input_shape = [batch, 3, size, size]
        if input_record["axes"] != "NCHW":
            fail(
                "case input axes must be NCHW",
                stage=stage,
                field=f"{field}.inputs.{input_tensor['name']}.axes",
                expected="NCHW",
                actual=input_record["axes"],
            )
        input_array = _read_tensor(
            input_record,
            file_bytes,
            field=f"{field}.inputs.{input_tensor['name']}",
            expected_shape=expected_input_shape,
        )
        outputs = record["outputs"]
        if set(outputs) != set(declared_outputs):
            fail(
                "case outputs must declare exactly the graph output names",
                stage=stage,
                field=f"{field}.outputs",
                expected=sorted(declared_outputs),
                actual=sorted(outputs),
            )
        output_arrays: dict[str, np.ndarray] = {}
        for name, tensor in declared_outputs.items():
            record_out = outputs[name]
            expected_shape = [batch] + list(tensor["shape"][1:])
            if record_out["axes"] != tensor["axes"]:
                fail(
                    "case output axes must match the manifest tensor",
                    stage=stage,
                    field=f"{field}.outputs.{name}.axes",
                    expected=tensor["axes"],
                    actual=record_out["axes"],
                )
            output_arrays[name] = _read_tensor(
                record_out,
                file_bytes,
                field=f"{field}.outputs.{name}",
                expected_shape=expected_shape,
            )
        expected_path = record["expected"]
        if expected_path not in file_bytes:
            fail(
                "case expected file is missing",
                stage=stage,
                field=f"{field}.expected",
                expected=expected_path,
                actual="missing",
            )
        expected_payload = loads_strict(
            file_bytes[expected_path], stage=stage, field=f"{field}.expected"
        )
        if not isinstance(expected_payload, list) or len(expected_payload) != batch:
            fail(
                "expected must be a list with one prediction per image",
                stage=stage,
                field=f"{field}.expected",
                expected=f"list of {batch}",
                actual=(
                    len(expected_payload)
                    if isinstance(expected_payload, list)
                    else type(expected_payload).__name__
                ),
            )
        from ._results import validate_prediction

        case_tasks = tuple(record["tasks"]) if "tasks" in record else None
        if case_tasks is not None:
            known_heads = [name for name, _ in (heads or ())]
            for task_index, head_name in enumerate(case_tasks):
                if head_name not in known_heads:
                    fail(
                        "case tasks contains a head name not declared by the class resource",
                        stage=stage,
                        field=f"{field}.tasks[{task_index}]",
                        expected=known_heads,
                        actual=head_name,
                    )
        for index, prediction in enumerate(expected_payload):
            validate_prediction(
                prediction,
                task_type=task_type,
                classes=classes,
                heads=heads,
                tasks=(case_tasks[index] if case_tasks is not None else None),
                embedding_dim=embedding_dim,
                feature_space=feature_space,
                stage=stage,
                field=f"cases[{case_id}].expected[{index}]",
                expected_index=index,
            )
        cases.append(
            VerificationCase(
                id=case_id,
                images=tuple(record["images"]),
                image_bytes=tuple(image_bytes),
                batch_size=batch,
                input_array=input_array,
                outputs=output_arrays,
                expected=tuple(expected_payload),
                tolerance=dict(record["tolerance"]),
                tasks=case_tasks,
            )
        )
    return tuple(cases)


# ---------------------------------------------------------------------------
# 入口：load_package
# ---------------------------------------------------------------------------
def load_package(package_dir: Any) -> Package:
    """校验一个只读模型包目录并返回已校验的内存表示（尚未建 ORT 会话）。"""
    stage = "package"
    try:
        root = os.fspath(package_dir)
    except TypeError as exc:
        raise DVXRuntimeError(
            "package path must be str/os.PathLike",
            stage=stage,
            field="package_dir",
            expected="str or os.PathLike",
            actual=type(package_dir).__name__,
        ) from exc
    if isinstance(root, bytes):
        fail(
            "package path must not be bytes",
            stage=stage,
            field="package_dir",
            expected="str or os.PathLike",
            actual="bytes",
        )
    # 绝对路径从校验开始即固定：后续校验/verify 不依赖进程 cwd，也不因相对路径漂移读错包。
    root = os.path.abspath(root)
    files = scan_package_files(root)
    if "manifest.json" not in files:
        fail(
            "manifest.json is missing",
            stage="manifest",
            field="manifest.json",
            expected="package manifest",
            actual="missing",
        )

    manifest_bytes = _read_package_file(
        files["manifest.json"], stage="manifest", field="manifest.json"
    )
    manifest = loads_strict(manifest_bytes, stage="manifest", field="manifest.json")
    validate_manifest_structure(manifest)

    # checksums 与完整文件集合 / 摘要
    checksum_path = manifest["checksums"]
    if checksum_path not in files:
        fail(
            "checksums.json is missing",
            stage="checksums",
            field=checksum_path,
            expected="file listed in package",
            actual="missing",
        )
    checksums_bytes = _read_package_file(
        files[checksum_path], stage="checksums", field=checksum_path
    )
    checksums_payload = loads_strict(checksums_bytes, stage="checksums", field=checksum_path)
    checksum_entries = _validate_checksums_structure(checksums_payload)
    checksum_paths = [item["path"] for item in checksum_entries]

    actual_paths = set(files)
    expected_actual = set(checksum_paths) | {"checksums.json"}
    if actual_paths != expected_actual:
        extra = sorted(actual_paths - expected_actual)
        missing = sorted(expected_actual - actual_paths)
        fail(
            "package file set does not match checksums.json",
            stage="checksums",
            field="checksums.files",
            expected="actual files == checksums entries + checksums.json",
            actual={"unregistered_files": extra, "missing_files": missing},
            hint="the package is closed: no extra, missing or unregistered files",
        )
    file_bytes: dict[str, bytes] = {}
    for item in checksum_entries:
        path = item["path"]
        data = _read_package_file(files[path], stage="checksums", field=path)
        if len(data) != item["size"]:
            fail(
                "file size does not match checksums.json",
                stage="checksums",
                field=path,
                expected=item["size"],
                actual=len(data),
            )
        digest = hashlib.sha256(data).hexdigest()
        if digest != item["sha256"]:
            fail(
                "file SHA-256 does not match checksums.json",
                stage="checksums",
                field=path,
                expected=item["sha256"],
                actual=digest,
            )
        file_bytes[path] = data
    if file_bytes.get("manifest.json") != manifest_bytes:
        fail(
            "manifest.json changed after checksum verification",
            stage="checksums",
            field="manifest.json",
            expected="stable bytes",
            actual="changed",
        )
    # checksums.json 自身不在列表内（不自引用）；其摘要由证据记录
    current_checksums = _read_package_file(
        files["checksums.json"], stage="checksums", field="checksums.json"
    )
    if current_checksums != checksums_bytes:
        fail(
            "checksums.json changed during verification",
            stage="checksums",
            field="checksums.json",
            expected="stable bytes",
            actual="changed",
        )

    # cases 基本结构 + 可达文件集合
    cases_path = manifest["verification"]
    if cases_path not in file_bytes:
        fail(
            "verification cases file is unregistered",
            stage="checksums",
            field=cases_path,
            expected="file listed in checksums and reachable",
            actual="missing",
        )
    cases_obj = loads_strict(file_bytes[cases_path], stage="verification", field=cases_path)
    case_records, reachable = _validate_cases_basic(cases_obj, manifest)
    listed = set(checksum_paths)
    reachable_checksummed = reachable - {"checksums.json"}
    if listed != reachable_checksummed:
        unreferenced = sorted(listed - reachable_checksummed)
        unreachable = sorted(reachable_checksummed - listed)
        fail(
            "checksums entries do not equal files reachable from manifest and cases",
            stage="checksums",
            field="checksums.files",
            expected="checksums == files referenced by manifest and cases",
            actual={"unreferenced_files": unreferenced, "missing_from_checksums": unreachable},
        )

    entries = manifest["entries"]
    entry_name = next(iter(entries))
    entry = entries[entry_name]
    input_tensor = entry["inputs"][0]
    output_tensors = tuple(entry["outputs"])
    size = int(input_tensor["shape"][2])
    if int(input_tensor["shape"][1]) != 3 or int(input_tensor["shape"][3]) != size:
        fail(
            "input tensor must be [B, 3, S, S]",
            stage="algorithms",
            field="entries.inputs[0].shape",
            expected="['B', 3, S, S]",
            actual=input_tensor["shape"],
        )

    # 任务与入口
    task_type = manifest["task_type"]
    if task_type not in SUPPORTED_TASK_TYPES:
        fail(
            "task_type is a known v1 task but not implemented by this dvx-runtime build",
            stage="algorithms",
            field="task_type",
            expected=list(SUPPORTED_TASK_TYPES),
            actual=task_type,
            hint="this dvx-runtime build implements all five v1 task types",
        )
    expected_entry = ENTRY_FOR_TASK[task_type]
    if entry_name != expected_entry:
        fail(
            "entry name does not match the task type",
            stage="algorithms",
            field="entries",
            expected=expected_entry,
            actual=entry_name,
        )

    # 入口张量语义
    if set(input_tensor) != TENSOR_KEYS:
        fail(
            "input tensor uses fields outside the approved v1 route",
            stage="algorithms",
            field="entries.inputs[0]",
            expected=sorted(TENSOR_KEYS),
            actual=sorted(input_tensor),
        )
    if input_tensor["semantic"] != "preprocessed_rgb":
        fail(
            "input tensor semantic must be 'preprocessed_rgb'",
            stage="algorithms",
            field="entries.inputs[0].semantic",
            expected="preprocessed_rgb",
            actual=input_tensor["semantic"],
        )
    output_dim: int | None = None
    expected_class_dim: int | None = None
    if task_type == "classification":
        if len(output_tensors) != 1:
            fail(
                "classification exposes exactly one logits output",
                stage="algorithms",
                field="entries.outputs",
                expected=1,
                actual=len(output_tensors),
            )
        output = output_tensors[0]
        if set(output) != TENSOR_KEYS:
            fail(
                "output tensor uses fields outside the approved v1 route",
                stage="algorithms",
                field="entries.outputs[0]",
                expected=sorted(TENSOR_KEYS),
                actual=sorted(output),
            )
        if output["name"] != "output" or output["axes"] != "NC" or output["semantic"] != "logits":
            fail(
                "classification output must be named 'output' with NC axes and 'logits' semantic",
                stage="algorithms",
                field="entries.outputs[0]",
                expected={"name": "output", "axes": "NC", "semantic": "logits"},
                actual={
                    "name": output["name"],
                    "axes": output["axes"],
                    "semantic": output["semantic"],
                },
            )
        expected_path_map = {"output": "output"}
        output_dim = int(output["shape"][1])
        expected_class_dim = output_dim
    elif task_type == "detection":
        cls_names = [f"cls_{index}" for index in range(4)]
        reg_names = [f"reg_{index}" for index in range(4)]
        strides = [4, 8, 16, 32]
        allowed_names = set(cls_names) | set(reg_names)
        cls_dims: set[int] = set()
        for position, output in enumerate(output_tensors):
            field = f"entries.outputs[{position}]"
            if set(output) != TENSOR_KEYS | {"level"}:
                fail(
                    "detection output tensor must declare exactly name/dtype/axes/shape/semantic/level",
                    stage="algorithms",
                    field=field,
                    expected=sorted(TENSOR_KEYS | {"level"}),
                    actual=sorted(output),
                )
            name = output["name"]
            if name not in allowed_names:
                fail(
                    "detection output name must be cls_i/reg_i for i in 0..3",
                    stage="algorithms",
                    field=f"{field}.name",
                    expected=sorted(allowed_names),
                    actual=name,
                )
            level = cls_names.index(name) if name in cls_names else reg_names.index(name)
            if output["level"] != level:
                fail(
                    "detection output level must match its cls_i/reg_i suffix",
                    stage="algorithms",
                    field=f"{field}.level",
                    expected=level,
                    actual=output["level"],
                )
            if output["axes"] != "NCHW" or output["semantic"] != "detection_raw":
                fail(
                    "detection output must be NCHW with 'detection_raw' semantic",
                    stage="algorithms",
                    field=field,
                    expected={"axes": "NCHW", "semantic": "detection_raw"},
                    actual={"axes": output["axes"], "semantic": output["semantic"]},
                )
            stride = strides[level]
            if size % 32 != 0:
                fail(
                    "detection route requires S divisible by every approved stride [4,8,16,32]",
                    stage="algorithms",
                    field="entries.inputs[0].shape",
                    expected="S divisible by 32",
                    actual=size,
                )
            grid = size // stride
            if [int(value) for value in output["shape"][2:]] != [grid, grid]:
                fail(
                    "detection output spatial shape must be [S/stride, S/stride]",
                    stage="algorithms",
                    field=f"{field}.shape",
                    expected=[grid, grid],
                    actual=list(output["shape"][2:]),
                )
            channels = int(output["shape"][1])
            if name in cls_names:
                cls_dims.add(channels)
            elif channels != 4:
                fail(
                    "detection reg output must have exactly four ltrb channels",
                    stage="algorithms",
                    field=f"{field}.shape",
                    expected=4,
                    actual=channels,
                )
        declared_names = {tensor["name"] for tensor in output_tensors}
        if declared_names != allowed_names:
            fail(
                "detection must declare exactly cls_0..cls_3 and reg_0..reg_3",
                stage="algorithms",
                field="entries.outputs",
                expected=sorted(allowed_names),
                actual=sorted(declared_names),
            )
        if len(cls_dims) != 1:
            fail(
                "detection cls outputs must agree on the class count",
                stage="algorithms",
                field="entries.outputs",
                expected="one positive class count",
                actual=sorted(cls_dims),
            )
        expected_class_dim = cls_dims.pop()
        expected_path_map = {
            **{name: f"cls[{index}]" for index, name in enumerate(cls_names)},
            **{name: f"reg[{index}]" for index, name in enumerate(reg_names)},
        }
    elif task_type == "segmentation":
        if len(output_tensors) != 1:
            fail(
                "segmentation exposes exactly one semantic logits output",
                stage="algorithms",
                field="entries.outputs",
                expected=1,
                actual=len(output_tensors),
            )
        output = output_tensors[0]
        if set(output) != TENSOR_KEYS:
            fail(
                "output tensor uses fields outside the approved v1 route",
                stage="algorithms",
                field="entries.outputs[0]",
                expected=sorted(TENSOR_KEYS),
                actual=sorted(output),
            )
        if (
            output["name"] != "output"
            or output["axes"] != "NCHW"
            or output["semantic"] != "semantic_logits"
        ):
            fail(
                "segmentation output must be named 'output' with NCHW axes and 'semantic_logits' semantic",
                stage="algorithms",
                field="entries.outputs[0]",
                expected={"name": "output", "axes": "NCHW", "semantic": "semantic_logits"},
                actual={
                    "name": output["name"],
                    "axes": output["axes"],
                    "semantic": output["semantic"],
                },
            )
        if [int(value) for value in output["shape"][2:]] != [size, size]:
            fail(
                "segmentation output spatial shape must be [S, S]",
                stage="algorithms",
                field="entries.outputs[0].shape",
                expected=[size, size],
                actual=list(output["shape"][2:]),
            )
        expected_path_map = {"output": "output"}
        output_dim = int(output["shape"][1])
        expected_class_dim = output_dim
    elif task_type == "multi_task_classification":
        for position, output in enumerate(output_tensors):
            field = f"entries.outputs[{position}]"
            if set(output) != TENSOR_KEYS | {"head"}:
                fail(
                    "multi-task output tensor must declare exactly name/dtype/axes/shape/semantic/head",
                    stage="algorithms",
                    field=field,
                    expected=sorted(TENSOR_KEYS | {"head"}),
                    actual=sorted(output),
                )
            if output["head"] != output["name"]:
                fail(
                    "multi-task output head must equal its tensor name",
                    stage="algorithms",
                    field=f"{field}.head",
                    expected=output["name"],
                    actual=output["head"],
                )
            if output["axes"] != "NC" or output["semantic"] != "logits":
                fail(
                    "multi-task output must be NC with 'logits' semantic",
                    stage="algorithms",
                    field=field,
                    expected={"axes": "NC", "semantic": "logits"},
                    actual={"axes": output["axes"], "semantic": output["semantic"]},
                )
        expected_path_map = {tensor["name"]: tensor["name"] for tensor in output_tensors}
    else:
        if len(output_tensors) != 1:
            fail(
                "retrieval exposes exactly one embedding output",
                stage="algorithms",
                field="entries.outputs",
                expected=1,
                actual=len(output_tensors),
            )
        output = output_tensors[0]
        if set(output) != TENSOR_KEYS:
            fail(
                "output tensor uses fields outside the approved v1 route",
                stage="algorithms",
                field="entries.outputs[0]",
                expected=sorted(TENSOR_KEYS),
                actual=sorted(output),
            )
        if (
            output["name"] != "embedding"
            or output["axes"] != "ND"
            or output["semantic"] != "embedding"
        ):
            fail(
                "retrieval output must be named 'embedding' with ND axes and 'embedding' semantic",
                stage="algorithms",
                field="entries.outputs[0]",
                expected={"name": "embedding", "axes": "ND", "semantic": "embedding"},
                actual={
                    "name": output["name"],
                    "axes": output["axes"],
                    "semantic": output["semantic"],
                },
            )
        expected_path_map = {"embedding": "output"}
        output_dim = int(output["shape"][1])
    if entry["output_path_map"] != expected_path_map:
        fail(
            "output_path_map does not match the approved route's original export path",
            stage="algorithms",
            field=f"entries.{entry_name}.output_path_map",
            expected=expected_path_map,
            actual=entry["output_path_map"],
        )

    # 算法语义
    _validate_preprocess_semantics(manifest["preprocess"], task_type=task_type, size=size)
    _validate_postprocess_semantics(
        manifest["postprocess"],
        task_type=task_type,
        output_dim=output_dim if output_dim is not None else 0,
    )
    postprocess_params = manifest["postprocess"]["params"]

    # 资源 / 类表
    resources = manifest["resources"]
    classes: tuple[str, ...] | None = None
    heads: tuple[tuple[str, tuple[str, ...]], ...] | None = None
    if task_type == "retrieval":
        if resources:
            fail(
                "retrieval packages must not declare class resources",
                stage="resources",
                field="resources",
                expected=[],
                actual=resources,
            )
    else:
        expected_resources = [{"role": "classes", "path": "resources/classes.json"}]
        if resources != expected_resources:
            fail(
                "classification/detection/segmentation/multi-task packages must declare exactly one ordered classes resource",
                stage="resources",
                field="resources",
                expected=expected_resources,
                actual=resources,
            )
        if task_type == "multi_task_classification":
            heads = _load_heads_table(file_bytes, "resources/classes.json")
            head_order = [name for name, _ in heads]
            if postprocess_params["head_order"] != head_order:
                fail(
                    "multi-task head_order must equal the ordered heads in the classes resource",
                    stage="algorithms",
                    field="postprocess.params.head_order",
                    expected=head_order,
                    actual=postprocess_params["head_order"],
                )
            output_by_name = {tensor["name"]: tensor for tensor in output_tensors}
            if set(output_by_name) != set(head_order):
                fail(
                    "multi-task graph outputs must be exactly the ordered heads in the classes resource",
                    stage="resources",
                    field="resources/classes.json.heads",
                    expected=head_order,
                    actual=[tensor["name"] for tensor in output_tensors],
                )
            for index, (head_name, class_names) in enumerate(heads):
                width = int(output_by_name[head_name]["shape"][1])
                if len(class_names) != width:
                    fail(
                        "multi-task head class table length must equal the head logits width",
                        stage="resources",
                        field=f"resources/classes.json.heads[{index}].classes",
                        expected=width,
                        actual=len(class_names),
                    )
        else:
            classes = _load_classes_table(
                file_bytes, "resources/classes.json", expected_count=expected_class_dim
            )

    # provenance / legacy
    provenance = manifest["provenance"]
    if provenance["model_weights_scope"] != MODEL_WEIGHTS_SCOPE:
        fail(
            "provenance.model_weights_scope is not the S1-R conservative scope",
            stage="provenance",
            field="provenance.model_weights_scope",
            expected=MODEL_WEIGHTS_SCOPE,
            actual=provenance["model_weights_scope"],
        )
    if provenance["producer_version"] != RUNTIME_VERSION:
        fail(
            "provenance.producer_version must equal the runtime version",
            stage="provenance",
            field="provenance.producer_version",
            expected=RUNTIME_VERSION,
            actual=provenance["producer_version"],
        )
    if provenance["preprocess_sha256"] != canonical_sha256(manifest["preprocess"]):
        fail(
            "provenance.preprocess_sha256 does not match the manifest preprocess block",
            stage="provenance",
            field="provenance.preprocess_sha256",
            expected=canonical_sha256(manifest["preprocess"]),
            actual=provenance["preprocess_sha256"],
        )
    if task_type == "retrieval":
        _validate_retrieval_legacy(
            manifest,
            size=size,
            output_dim=output_dim,
            preprocess=manifest["preprocess"],
            postprocess_params=postprocess_params,
        )
    elif "legacy" in provenance:
        fail(
            "provenance.legacy is only defined for retrieval (S1-R) packages",
            stage="provenance",
            field="provenance.legacy",
            expected="absent",
            actual=sorted(provenance["legacy"]),
        )
    if (
        task_type == "retrieval"
        and "legacy" in provenance
        and provenance["legacy"]["s1r"]["model_weights_scope"] != provenance["model_weights_scope"]
    ):  # pragma: no cover - 已在上方校验
        fail(
            "legacy scope mismatch",
            stage="provenance",
            field="provenance.legacy.s1r.model_weights_scope",
        )

    # 依赖
    _validate_dependencies(manifest)

    # 样例语义
    cases = _validate_cases_semantics(
        manifest,
        task_type=task_type,
        records=case_records,
        file_bytes=file_bytes,
        input_tensor=input_tensor,
        output_tensors=output_tensors,
        classes=classes,
        heads=heads,
        embedding_dim=(output_dim if task_type == "retrieval" else None),
        feature_space=(postprocess_params["feature_space"] if task_type == "retrieval" else None),
    )

    graph_path = entry["graph"]
    graph_bytes = file_bytes.get(graph_path)
    if graph_bytes is None:
        fail(
            "graph file is missing from the verified file set",
            stage="graph",
            field=graph_path,
            expected="file listed in checksums",
            actual="missing",
        )
    return Package(
        root=root,
        manifest=manifest,
        task_type=task_type,
        entry=entry_name,
        input_tensor=input_tensor,
        output_tensors=output_tensors,
        classes=classes,
        cases=cases,
        graph_bytes=graph_bytes,
        graph_path=graph_path,
        preprocess=manifest["preprocess"],
        postprocess=manifest["postprocess"],
        heads=heads,
    )


__all__ = [
    "Package",
    "VerificationCase",
    "load_package",
    "scan_package_files",
    "validate_manifest_structure",
]
