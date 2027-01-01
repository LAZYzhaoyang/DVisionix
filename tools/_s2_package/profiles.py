# -*- coding: utf-8 -*-
"""五种获准代表路线的能力表、runtime 版本/锁、配置与类表校验。

切片 2 起五条路线全部启用：``classification``、``detection``、``segmentation``、
``multi_task_classification`` 与 ``retrieval``。配置校验只接受五种代表路线签名：
任务名 + 模型类型 + 骨干/头/颈类型（检测要求 PANet 与 head strides [4,8,16,32]；
多任务按 model.heads 顺序逐一校验 cls_head 与 num_classes）+ 检索精确
``export.entry: embed``；拒绝外部扩展、预训练/下载语义与 ``embedding_model``
非检索绕过。
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional

import tomllib

from . import BuildError

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_PROJECT_DIR = REPO_ROOT / "runtime" / "python"
RUNTIME_PYPROJECT = RUNTIME_PROJECT_DIR / "pyproject.toml"
RUNTIME_LOCK = RUNTIME_PROJECT_DIR / "locks" / "linux-x86_64-cp311.txt"

RUNTIME_NAME = "dvx-runtime"
#: 构包器写入 manifest.dependencies.distributions 的运行端发行物（顺序固定）
RUNTIME_DISTRIBUTIONS = (
    "numpy",
    "opencv-python-headless",
    "onnxruntime",
    "flatbuffers",
    "protobuf",
    "packaging",
)
OPENCV_DISTRIBUTIONS = ("opencv-python", "opencv-python-headless")

KNOWN_TASK_TYPES = (
    "classification",
    "detection",
    "segmentation",
    "multi_task_classification",
    "retrieval",
)

#: 多任务头名必须能作为 ONNX 输出/清单张量名（与运行端张量名规则一致）
HEAD_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")

#: 检测代表路线：head strides 与解码器固定参数（契约 §3 检测规则）
DETECTION_STRIDES = (4, 8, 16, 32)
DETECTION_TOPK_PER_LEVEL = 1000
#: Predictor/解码缺省（配置 task.* 优先）
DETECTION_DEFAULT_SCORE_THRESHOLD = 0.3
DETECTION_DEFAULT_IOU_THRESHOLD = 0.5
DETECTION_DEFAULT_MAX_DETECTIONS = 100


@dataclasses.dataclass(frozen=True)
class RouteProfile:
    """一条获准代表路线的配置签名与切片状态。"""

    task_type: str
    model_type: str
    backbone_type: str
    head_type: Optional[str]
    entry: str
    classes_mode: str  # "required" | "forbidden"
    implemented: bool
    manifest_output_name: str
    manifest_output_axes: str
    manifest_output_semantic: str


ROUTES: dict[str, RouteProfile] = {
    "classification": RouteProfile(
        task_type="classification",
        model_type="linear_classifier",
        backbone_type="mobilenetv3_backbone",
        head_type="cls_head",
        entry="predict",
        classes_mode="required",
        implemented=True,
        manifest_output_name="output",
        manifest_output_axes="NC",
        manifest_output_semantic="logits",
    ),
    "detection": RouteProfile(
        task_type="detection",
        model_type="yolo",
        backbone_type="sequential_backbone",
        head_type="yolo_head",
        entry="predict",
        classes_mode="required",
        implemented=True,
        manifest_output_name="output",
        manifest_output_axes="NCHW",
        manifest_output_semantic="detection_raw",
    ),
    "segmentation": RouteProfile(
        task_type="segmentation",
        model_type="segmentation_model",
        backbone_type="mit_backbone",
        head_type="segformer_head",
        entry="predict",
        classes_mode="required",
        implemented=True,
        manifest_output_name="output",
        manifest_output_axes="NCHW",
        manifest_output_semantic="semantic_logits",
    ),
    "multi_task_classification": RouteProfile(
        task_type="multi_task_classification",
        model_type="multi_task_classifier",
        backbone_type="mobilenetv3_backbone",
        head_type=None,
        entry="predict",
        classes_mode="required",
        implemented=True,
        manifest_output_name="output",
        manifest_output_axes="NC",
        manifest_output_semantic="logits",
    ),
    "retrieval": RouteProfile(
        task_type="retrieval",
        model_type="embedding_model",
        backbone_type="mobilenetv3_backbone",
        head_type=None,
        entry="embed",
        classes_mode="forbidden",
        implemented=True,
        manifest_output_name="embedding",
        manifest_output_axes="ND",
        manifest_output_semantic="embedding",
    ),
}


# ---------------------------------------------------------------------------
# runtime 版本与锁
# ---------------------------------------------------------------------------
def read_runtime_version() -> str:
    """读取独立项目 pyproject 的唯一版本来源（不 import dvx_runtime）。"""
    if not RUNTIME_PYPROJECT.is_file():
        raise BuildError(
            "runtime/python/pyproject.toml is missing",
            stage="runtime",
            field=str(RUNTIME_PYPROJECT),
            expected="independent dvx-runtime project metadata",
        )
    try:
        payload = tomllib.loads(RUNTIME_PYPROJECT.read_text(encoding="utf-8"))
        project = payload["project"]
        name = project["name"]
        version = project["version"]
    except Exception as exc:
        raise BuildError(
            "cannot read the dvx-runtime version from runtime/python/pyproject.toml",
            stage="runtime",
            field=str(RUNTIME_PYPROJECT),
            expected="[project] name='dvx-runtime' + static version",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    if name != RUNTIME_NAME or not isinstance(version, str) or not version.strip():
        raise BuildError(
            "runtime project metadata is not the approved independent dvx-runtime project",
            stage="runtime",
            field=str(RUNTIME_PYPROJECT),
            expected={"name": RUNTIME_NAME, "version": "non-empty static version"},
            actual={"name": name, "version": version},
        )
    return version


def parse_runtime_lock(path: Path = RUNTIME_LOCK) -> dict[str, dict[str, Any]]:
    """解析锁文件：每行 ``name==version --hash=sha256:<64hex> [...]``（必须带 hash）。"""
    if not path.is_file():
        raise BuildError(
            "runtime lock file is missing",
            stage="runtime",
            field=str(path),
            expected="runtime/python/locks/linux-x86_64-cp311.txt",
        )
    pins: dict[str, dict[str, Any]] = {}
    for row, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if "==" not in tokens[0]:
            raise BuildError(
                "runtime lock line must pin name==version",
                stage="runtime",
                field=f"{path}:{row}",
                expected="name==version --hash=sha256:<hex>",
                actual=line,
            )
        name, version = tokens[0].split("==", 1)
        if not name or not version or version.startswith("="):
            raise BuildError(
                "runtime lock line has an invalid name/version pin",
                stage="runtime",
                field=f"{path}:{row}",
                expected="name==version",
                actual=tokens[0],
            )
        hashes: list[str] = []
        for token in tokens[1:]:
            if not token.startswith("--hash=sha256:"):
                raise BuildError(
                    "runtime lock entries must carry --hash=sha256 wheel digests",
                    stage="runtime",
                    field=f"{path}:{row}",
                    expected="--hash=sha256:<64 lowercase hex>",
                    actual=token,
                )
            digest = token.split(":", 1)[1]
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise BuildError(
                    "runtime lock hash is not 64 lowercase hex digits",
                    stage="runtime",
                    field=f"{path}:{row}",
                    expected="sha256 digest (64 lowercase hex)",
                    actual=digest,
                )
            hashes.append(digest)
        if not hashes:
            raise BuildError(
                "runtime lock entry is missing a wheel hash",
                stage="runtime",
                field=f"{path}:{row}",
                expected="at least one --hash=sha256:<hex>",
                actual=tokens[0],
            )
        if name in pins:
            raise BuildError(
                "duplicate runtime lock distribution",
                stage="runtime",
                field=f"{path}:{row}",
                expected="unique distributions",
                actual=name,
            )
        pins[name] = {"version": version, "hashes": hashes}
    return pins


def runtime_distributions() -> dict[str, str]:
    """返回 manifest.dependencies.distributions（来自同一 runtime 锁）。"""
    pins = parse_runtime_lock()
    for name in RUNTIME_DISTRIBUTIONS:
        if name not in pins:
            raise BuildError(
                f"runtime lock is missing {name}",
                stage="runtime",
                field=str(RUNTIME_LOCK),
                expected=list(RUNTIME_DISTRIBUTIONS),
                actual=sorted(pins),
            )
    opencv = [name for name in OPENCV_DISTRIBUTIONS if name in pins]
    if opencv != ["opencv-python-headless"]:
        raise BuildError(
            "runtime lock must pin exactly opencv-python-headless (approved decision)",
            stage="runtime",
            field=str(RUNTIME_LOCK),
            expected=["opencv-python-headless"],
            actual=opencv,
        )
    return {name: pins[name]["version"] for name in RUNTIME_DISTRIBUTIONS}


# ---------------------------------------------------------------------------
# 配置读取与严格 JSON（builder 自己的严格读取器，不依赖 runtime 或主库解析）
# ---------------------------------------------------------------------------
def load_config(path: str) -> Any:
    """用主库公开 ``Config.from_yaml`` 读取配置（错误统一 BuildError）。"""
    if not isinstance(path, str) or not path:
        raise BuildError("--config must be a non-empty path", stage="args", field="--config")
    if not os.path.isfile(path):
        raise BuildError(
            "config file does not exist",
            stage="config",
            field="--config",
            expected="existing YAML config path",
            actual=path,
        )
    from dvisionix.config import Config

    try:
        return Config.from_yaml(path)
    except Exception as exc:
        raise BuildError(
            "failed to parse/validate the config",
            stage="config",
            field="--config",
            expected="valid DVisionix config",
            actual=f"{type(exc).__name__}: {exc}",
            hint="fix the config; builder does not apply CLI cfg overrides or plugins",
        ) from exc


def strict_json_bytes(raw: bytes, *, stage: str, field: str) -> Any:
    """严格 UTF-8 JSON：重复键/NaN/Infinity/溢出非有限数均拒绝。"""

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant {token!r}")

    def _pairs(pairs: Any) -> dict:
        result: dict = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_pairs,
            parse_constant=_reject_constant,
            parse_float=lambda value: _finite_float(value),
        )
    except BuildError:
        raise
    except Exception as exc:
        raise BuildError(
            "classes file is not strict UTF-8 JSON",
            stage="classes",
            field=field,
            expected="strict UTF-8 JSON without duplicate keys or non-finite numbers",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc


def _finite_float(text: str) -> float:
    value = float(text)
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError("non-finite JSON number")
    return value


def _truthy_download_value(value: Any) -> bool:
    if value is None or value is False:
        return False
    if value is True:
        return True
    if isinstance(value, str):
        return value.strip() != "" and value.strip().lower() not in ("false", "0", "none", "no")
    return bool(value)


def reject_plugins_and_downloads(cfg: Any) -> None:
    """拒绝外部扩展/自动插件与任何预训练/下载语义。"""
    task_type = cfg.get("task_type")
    try:
        from dvisionix.assembly import (
            _is_builtin_retrieval_descriptor,
            _resolve_tool_task,
        )
    except Exception as exc:  # pragma: no cover - 主库环境异常
        raise BuildError(
            "cannot import DVisionix assembly helpers",
            stage="capabilities",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    try:
        descriptor = _resolve_tool_task(task_type, tool="export", allow_missing=True)
    except Exception as exc:
        raise BuildError(
            "task_type is not a known built-in/approved task (external extensions require --plugin and are not allowed here)",
            stage="capabilities",
            field="task_type",
            expected=list(KNOWN_TASK_TYPES),
            actual=task_type,
            hint="builder never imports plugins; use one of the five approved built-in routes",
        ) from exc
    if descriptor is not None and not _is_builtin_retrieval_descriptor(descriptor):
        raise BuildError(
            "external extension tasks are not supported by the package builder",
            stage="capabilities",
            field="task_type",
            expected="one of the five approved built-in routes",
            actual=getattr(descriptor, "name", str(descriptor)),
            hint="builder never imports plugins or executes external tasks",
        )

    payload = cfg.to_dict() if hasattr(cfg, "to_dict") else cfg
    hits: list[dict[str, Any]] = []

    def _scan(value: Any, path: str) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                child = f"{path}.{key}" if path else str(key)
                if key in (
                    "pretrained",
                    "pretrained_backbone",
                    "download",
                ) and _truthy_download_value(item):
                    hits.append({"field": child, "value": item})
                _scan(item, child)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                _scan(item, f"{path}[{index}]")

    _scan(payload, "")
    if hits:
        raise BuildError(
            "pretrained weights / downloads are not allowed in package builds",
            stage="capabilities",
            expected="no pretrained/download enabled; only newly initialized weights from the approved config",
            actual=hits[:8],
            hint="set pretrained/download flags off; builder never downloads weights or data",
        )


# ---------------------------------------------------------------------------
# route 校验
# ---------------------------------------------------------------------------
def _require_mapping(value: Any, *, field: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise BuildError(
            f"{field} must be a mapping",
            stage="route",
            field=field,
            expected="object",
            actual=type(value).__name__,
        )
    return value


def config_num_classes(cfg: Any, *, field: str = "model") -> int:
    model = _require_mapping(cfg.get("model"), field="model")
    candidates: list[tuple[str, Any]] = []
    if "num_classes" in model:
        candidates.append(("model.num_classes", model["num_classes"]))
    head = model.get("head")
    if isinstance(head, Mapping) and "num_classes" in head:
        candidates.append(("model.head.num_classes", head["num_classes"]))
    values = {value for _, value in candidates}
    if not candidates or len(values) != 1:
        raise BuildError(
            "config must declare exactly one consistent supervised class count",
            stage="route",
            field=field,
            expected="model.num_classes or model.head.num_classes (consistent)",
            actual=dict(candidates),
        )
    value = candidates[0][1]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise BuildError(
            "class count must be a positive integer",
            stage="route",
            field=candidates[0][0],
            expected="int >= 1",
            actual=value,
        )
    return value


def route_for(cfg: Any) -> tuple[RouteProfile, int]:
    """按 config 识别五种获准代表路线；返回 (profile, C)（检索 C 为 0）。"""
    task_type = cfg.get("task_type")
    if not isinstance(task_type, str) or task_type not in KNOWN_TASK_TYPES:
        raise BuildError(
            "task_type is not one of the five approved S2 routes",
            stage="route",
            field="task_type",
            expected=list(KNOWN_TASK_TYPES),
            actual=task_type,
            hint="only the five built-in approved routes are accepted; plugins/extensions are rejected",
        )
    profile = ROUTES[task_type]
    model = _require_mapping(cfg.get("model"), field="model")
    model_type = model.get("type")
    if model_type != profile.model_type:
        raise BuildError(
            "model.type does not match the approved route for this task_type",
            stage="route",
            field="model.type",
            expected=profile.model_type,
            actual=model_type,
            hint="only one approved representative route per task is supported",
        )
    backbone = _require_mapping(model.get("backbone"), field="model.backbone")
    if backbone.get("type") != profile.backbone_type:
        raise BuildError(
            "model.backbone.type does not match the approved representative route",
            stage="route",
            field="model.backbone.type",
            expected=profile.backbone_type,
            actual=backbone.get("type"),
        )
    in_channels = backbone.get("in_channels", 3)
    if isinstance(in_channels, bool) or in_channels != 3:
        raise BuildError(
            "the approved route requires a 3-channel RGB input",
            stage="route",
            field="model.backbone.in_channels",
            expected=3,
            actual=in_channels,
        )
    if profile.head_type is not None:
        head = _require_mapping(model.get("head"), field="model.head")
        if head.get("type") != profile.head_type:
            raise BuildError(
                "model.head.type does not match the approved representative route",
                stage="route",
                field="model.head.type",
                expected=profile.head_type,
                actual=head.get("type"),
            )
    if task_type == "detection":
        neck = _require_mapping(model.get("neck"), field="model.neck")
        if neck.get("type") != "panet":
            raise BuildError(
                "detection route requires the approved PANet neck",
                stage="route",
                field="model.neck.type",
                expected="panet",
                actual=neck.get("type"),
                hint="only the approved yolo + sequential_backbone + PANet + yolo_head route is supported",
            )
        head = model.get("head")
        strides = head.get("strides") if isinstance(head, Mapping) else None
        if (
            not isinstance(strides, (list, tuple))
            or len(strides) != len(DETECTION_STRIDES)
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value != expected
                for value, expected in zip(strides, DETECTION_STRIDES)
            )
        ):
            raise BuildError(
                "detection route requires head strides [4, 8, 16, 32]",
                stage="route",
                field="model.head.strides",
                expected=list(DETECTION_STRIDES),
                actual=strides,
                hint="the approved detection route is fixed to strides [4, 8, 16, 32]; the package declares them",
            )
        # 配置 task.score_threshold/iou_threshold/max_detections 若存在必须合法（缺省 0.3/0.5/100）。
        detection_task_params(cfg)
    if task_type == "segmentation":
        head = model.get("head")
        if not isinstance(head, Mapping):  # pragma: no cover - 已由上方 head 检查覆盖
            raise BuildError(
                "segmentation route requires model.head",
                stage="route",
                field="model.head",
                expected="segformer_head",
                actual=type(head).__name__,
            )
    if task_type == "multi_task_classification":
        heads = _require_mapping(model.get("heads"), field="model.heads")
        if not heads:
            raise BuildError(
                "multi-task route requires non-empty model.heads",
                stage="route",
                field="model.heads",
            )
        for head_name, head_cfg in heads.items():
            if not isinstance(head_cfg, Mapping) or head_cfg.get("type") != "cls_head":
                raise BuildError(
                    "multi-task route heads must be cls_head",
                    stage="route",
                    field=f"model.heads.{head_name}.type",
                    expected="cls_head",
                    actual=(
                        head_cfg.get("type")
                        if isinstance(head_cfg, Mapping)
                        else type(head_cfg).__name__
                    ),
                )
            if not isinstance(head_name, str) or HEAD_NAME_RE.fullmatch(head_name) is None:
                raise BuildError(
                    "multi-task head names must be valid tensor identifiers",
                    stage="route",
                    field="model.heads",
                    expected="[A-Za-z_][A-Za-z0-9_]{0,127}",
                    actual=head_name,
                    hint="head names become graph output and manifest tensor names",
                )
            head_count = head_cfg.get("num_classes")
            if isinstance(head_count, bool) or not isinstance(head_count, int) or head_count < 1:
                raise BuildError(
                    "multi-task heads must declare positive integer num_classes",
                    stage="route",
                    field=f"model.heads.{head_name}.num_classes",
                    expected="int >= 1",
                    actual=head_count,
                )
    if task_type == "retrieval":
        export_cfg = cfg.get("export")
        if not isinstance(export_cfg, Mapping) or export_cfg.get("entry") != "embed":
            raise BuildError(
                "retrieval packages require the approved export.entry: embed plan",
                stage="route",
                field="export.entry",
                expected="embed",
                actual=(export_cfg.get("entry") if isinstance(export_cfg, Mapping) else export_cfg),
                hint="retrieval never falls back to the generic export path",
            )
        embedding_head = model.get("head")
        if embedding_head is not None and isinstance(embedding_head, Mapping):
            if embedding_head.get("type") not in ("cls_head", None):
                raise BuildError(
                    "retrieval model.head must be the built-in cls_head (training head is not exported)",
                    stage="route",
                    field="model.head.type",
                    expected="cls_head",
                    actual=embedding_head.get("type"),
                )
    data = cfg.get("data") or {}
    image_size = data.get("image_size", 32) if isinstance(data, Mapping) else 32
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1:
        raise BuildError(
            "data.image_size must be a positive integer",
            stage="route",
            field="data.image_size",
            expected="int >= 1",
            actual=image_size,
        )
    classes_count = 0
    if profile.classes_mode == "required" and task_type != "multi_task_classification":
        classes_count = config_num_classes(cfg)
    reject_plugins_and_downloads(cfg)
    return profile, classes_count


def _finite_threshold_value(value: Any) -> Optional[float]:
    """把阈值候选转为有限 float；bool/非数值/非有限/超出 float 范围时返回 None。

    YAML 可解析任意精度整数（如 ``10**400``）；直接 ``float(value)`` 会抛原生
    ``OverflowError``，这里统一视为非法值，由调用方抛结构化 ``BuildError``。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def detection_task_params(cfg: Any) -> dict[str, Any]:
    """返回检测解码阈值（配置 ``task.*`` 优先，缺省 0.3/0.5/100）并校验类型/范围。

    契约要求构包时确定 ``score_threshold/iou_threshold/max_detections``，运行端不得
    暗改。``task`` 段缺省或为 null 时使用 Predictor 缺省值。
    """
    # Config.from_yaml（主库公开读取器）不是 Mapping，但提供 ``get`` 并返回原始
    # dict；只按 Mapping 判断会静默忽略 ``task.*`` 解码阈值（契约要求配置优先）。
    task_cfg = cfg.get("task") if hasattr(cfg, "get") else None
    if task_cfg is not None and not isinstance(task_cfg, Mapping):
        raise BuildError(
            "detection config task must be a mapping when present",
            stage="route",
            field="task",
            expected="object or null",
            actual=type(task_cfg).__name__,
        )
    task_cfg = task_cfg or {}
    score = task_cfg.get("score_threshold", DETECTION_DEFAULT_SCORE_THRESHOLD)
    iou = task_cfg.get("iou_threshold", DETECTION_DEFAULT_IOU_THRESHOLD)
    max_detections = task_cfg.get("max_detections", DETECTION_DEFAULT_MAX_DETECTIONS)
    thresholds: dict[str, float] = {}
    for name, value, low, high in (
        ("score_threshold", score, 0.0, 1.0),
        ("iou_threshold", iou, 0.0, 1.0),
    ):
        number = _finite_threshold_value(value)
        if number is None or not (low <= number <= high):
            raise BuildError(
                f"detection task.{name} must be a finite number in [0, 1]",
                stage="route",
                field=f"task.{name}",
                expected=f"number in [{low}, {high}]",
                actual=value,
            )
        thresholds[name] = number
    if (
        isinstance(max_detections, bool)
        or not isinstance(max_detections, int)
        or max_detections < 1
    ):
        raise BuildError(
            "detection task.max_detections must be a positive integer",
            stage="route",
            field="task.max_detections",
            expected="int >= 1",
            actual=max_detections,
        )
    return {
        "strides": list(DETECTION_STRIDES),
        "topk_per_level": DETECTION_TOPK_PER_LEVEL,
        "score_threshold": thresholds["score_threshold"],
        "iou_threshold": thresholds["iou_threshold"],
        "max_detections": int(max_detections),
    }


def multi_task_heads(cfg: Any) -> list[tuple[str, int]]:
    """按 ``model.heads`` 声明顺序返回 ``[(head_name, num_classes), ...]``。"""
    model = _require_mapping(cfg.get("model"), field="model")
    heads = _require_mapping(model.get("heads"), field="model.heads")
    result: list[tuple[str, int]] = []
    for name, head_cfg in heads.items():
        count = head_cfg.get("num_classes") if isinstance(head_cfg, Mapping) else None
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise BuildError(
                "multi-task heads must declare positive integer num_classes",
                stage="route",
                field=f"model.heads.{name}.num_classes",
                expected="int >= 1",
                actual=count,
            )
        result.append((str(name), int(count)))
    if not result:
        raise BuildError(
            "multi-task route requires non-empty model.heads",
            stage="route",
            field="model.heads",
        )
    return result


def require_implemented(profile: RouteProfile) -> None:
    if not profile.implemented:
        raise BuildError(
            f"{profile.task_type} route is approved by the S2 contract but not implemented in this builder",
            stage="capabilities",
            field="task_type",
            expected=sorted(ROUTES),
            actual=profile.task_type,
        )


# ---------------------------------------------------------------------------
# 类表校验
# ---------------------------------------------------------------------------
def _validate_class_names(names: Any, *, field: str, label: str) -> list[str]:
    if not isinstance(names, list) or not names:
        raise BuildError(
            f"{label} must be a non-empty list",
            stage="classes",
            field=field,
            expected="non-empty list of class names",
            actual=names,
        )
    seen: set[str] = set()
    result: list[str] = []
    for index, name in enumerate(names):
        if not isinstance(name, str) or name == "" or name != name.strip():
            raise BuildError(
                "class names must be non-empty strings without leading/trailing whitespace",
                stage="classes",
                field=f"{field}[{index}]",
                expected="non-empty stripped str",
                actual=name,
            )
        if name in seen:
            raise BuildError(
                "duplicate class name is not allowed",
                stage="classes",
                field=f"{field}[{index}]",
                expected="unique exact names",
                actual=name,
                hint="duplicates are rejected, never auto-deduplicated",
            )
        seen.add(name)
        result.append(name)
    return result


def load_classes(
    path: Optional[str], *, profile: RouteProfile, cfg: Any, class_count: int
) -> dict[str, Any]:
    """读取并校验 ``--classes`` JSON；返回 ``{"classes": [...]}`` 或多头表。"""
    if not isinstance(path, str) or not path:
        raise BuildError(
            "--classes is required for this task route",
            stage="args",
            field="--classes",
            expected="classes JSON file path",
            actual=path,
        )
    if not os.path.isfile(path):
        raise BuildError(
            "classes file does not exist or is not a regular file",
            stage="classes",
            field="--classes",
            expected="existing JSON file",
            actual=path,
        )
    with open(path, "rb") as handle:
        raw = handle.read()
    payload = strict_json_bytes(raw, stage="classes", field=path)
    if not isinstance(payload, dict):
        raise BuildError(
            "classes file root must be a JSON object",
            stage="classes",
            field=path,
            expected="object",
            actual=type(payload).__name__,
        )
    if profile.task_type == "multi_task_classification":
        if set(payload) != {"heads"}:
            raise BuildError(
                "multi-task classes file must contain exactly {'heads'}",
                stage="classes",
                field=path,
                expected=["heads"],
                actual=sorted(payload),
            )
        heads = payload["heads"]
        if not isinstance(heads, list) or not heads:
            raise BuildError(
                "multi-task heads must be a non-empty ordered list",
                stage="classes",
                field=f"{path}.heads",
                expected="non-empty list",
                actual=heads,
            )
        model_heads = (cfg.get("model") or {}).get("heads") or {}
        expected_order = list(model_heads.keys()) if isinstance(model_heads, Mapping) else []
        result_heads: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for index, item in enumerate(heads):
            field = f"{path}.heads[{index}]"
            if not isinstance(item, dict) or set(item) != {"name", "classes"}:
                raise BuildError(
                    "multi-task head entry must contain exactly {'name','classes'}",
                    stage="classes",
                    field=field,
                    expected=["classes", "name"],
                    actual=(sorted(item) if isinstance(item, dict) else type(item).__name__),
                )
            name = item["name"]
            if not isinstance(name, str) or not name or name != name.strip():
                raise BuildError(
                    "head name must be a non-empty stripped string",
                    stage="classes",
                    field=f"{field}.name",
                    actual=name,
                )
            if HEAD_NAME_RE.fullmatch(name) is None:
                raise BuildError(
                    "head name must be a valid tensor identifier",
                    stage="classes",
                    field=f"{field}.name",
                    expected="[A-Za-z_][A-Za-z0-9_]{0,127}",
                    actual=name,
                )
            if name in seen_names:
                raise BuildError(
                    "duplicate head name",
                    stage="classes",
                    field=f"{field}.name",
                    expected="unique head names",
                    actual=name,
                )
            seen_names.add(name)
            classes = _validate_class_names(
                item["classes"], field=f"{field}.classes", label="head classes"
            )
            head_cfg = model_heads.get(name) if isinstance(model_heads, Mapping) else None
            if not isinstance(head_cfg, Mapping):
                raise BuildError(
                    "classes head name is not declared in model.heads",
                    stage="classes",
                    field=f"{field}.name",
                    expected=expected_order,
                    actual=name,
                )
            declared = head_cfg.get("num_classes")
            if (
                isinstance(declared, bool)
                or not isinstance(declared, int)
                or declared != len(classes)
            ):
                raise BuildError(
                    "head class count does not match model.heads.<name>.num_classes",
                    stage="classes",
                    field=f"{field}.classes",
                    expected=declared,
                    actual=len(classes),
                )
            result_heads.append({"name": name, "classes": classes})
        if [item["name"] for item in result_heads] != expected_order:
            raise BuildError(
                "classes heads must follow the declared model.heads order",
                stage="classes",
                field=f"{path}.heads",
                expected=expected_order,
                actual=[item["name"] for item in result_heads],
            )
        return {"heads": result_heads}

    if set(payload) != {"classes"}:
        raise BuildError(
            "classes file must contain exactly {'classes'}",
            stage="classes",
            field=path,
            expected=["classes"],
            actual=sorted(payload),
        )
    classes = _validate_class_names(payload["classes"], field=f"{path}.classes", label="classes")
    if class_count and len(classes) != class_count:
        raise BuildError(
            "classes table length must equal model.num_classes",
            stage="classes",
            field=f"{path}.classes",
            expected=class_count,
            actual=len(classes),
        )
    data = cfg.get("data") or {}
    configured = data.get("classes") if isinstance(data, Mapping) else None
    if configured is not None:
        if not isinstance(configured, list) or [str(item) for item in configured] != classes:
            raise BuildError(
                "config data.classes does not match the --classes table (name-by-name, position-by-position)",
                stage="classes",
                field="data.classes",
                expected=classes,
                actual=configured,
                hint="keep exactly one authoritative class table or make them identical",
            )
    return {"classes": classes}


def config_classes_for_cross_check(cfg: Any) -> Optional[list[str]]:
    data = cfg.get("data") or {}
    configured = data.get("classes") if isinstance(data, Mapping) else None
    if configured is None:
        return None
    return [str(item) for item in configured]


__all__ = [
    "BuildError",
    "DETECTION_DEFAULT_IOU_THRESHOLD",
    "DETECTION_DEFAULT_MAX_DETECTIONS",
    "DETECTION_DEFAULT_SCORE_THRESHOLD",
    "DETECTION_STRIDES",
    "DETECTION_TOPK_PER_LEVEL",
    "HEAD_NAME_RE",
    "KNOWN_TASK_TYPES",
    "REPO_ROOT",
    "ROUTES",
    "RUNTIME_DISTRIBUTIONS",
    "RUNTIME_LOCK",
    "RUNTIME_NAME",
    "RUNTIME_PROJECT_DIR",
    "RUNTIME_PYPROJECT",
    "RouteProfile",
    "config_classes_for_cross_check",
    "config_num_classes",
    "detection_task_params",
    "load_classes",
    "load_config",
    "multi_task_heads",
    "parse_runtime_lock",
    "read_runtime_version",
    "reject_plugins_and_downloads",
    "require_implemented",
    "route_for",
    "runtime_distributions",
    "strict_json_bytes",
]
