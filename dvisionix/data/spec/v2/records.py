# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 核心的规范记录、字段/标注校验与规范序列化。
"""Canonical v2 records and declarative validation helpers.

Canonical records are deliberately independent of the v1 ``SampleRef`` and
``Sample`` protocols.  ``media.uri`` is a relative path under the spec root;
absolute source roots and conversion mode never enter a canonical record.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

from dvisionix.errors import AnnotationError

from .schema import V2DatasetSpec

__all__ = [
    "BoxAnnotation",
    "CanonicalRecord",
    "IdentityRef",
    "MediaRef",
    "PairRelation",
    "PolygonAnnotation",
    "normalize_attributes",
    "parse_annotations",
    "parse_attribute_value",
    "parse_class",
    "parse_groups",
    "parse_identity",
    "record_sort_key",
    "validate_record",
    "validate_records",
]

_ALLOWED_RECORD_KEYS = {
    "sample_id",
    "media",
    "task",
    "identity",
    "groups",
    "class",
    "annotations",
    "attributes",
}


def _ann_err(message: str, hint: Optional[str] = None) -> AnnotationError:
    return AnnotationError(message, hint=hint)


@dataclass(frozen=True)
class MediaRef:
    """Media reference plus verified pixel size (no absolute path)."""

    uri: str
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return {"uri": self.uri, "width": self.width, "height": self.height}


@dataclass(frozen=True)
class IdentityRef:
    """Identity namespace + ID; never a class label."""

    namespace: str
    id: str

    def to_dict(self) -> dict[str, Any]:
        return {"namespace": self.namespace, "id": self.id}


@dataclass(frozen=True)
class BoxAnnotation:
    """Absolute pixel ``xyxy`` detection box with a class label ID."""

    class_id: int
    xyxy: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "box",
            "class": self.class_id,
            "box": [float(value) for value in self.xyxy],
        }


@dataclass(frozen=True)
class PolygonAnnotation:
    """Semantic segmentation polygon with a class label or explicit ignore."""

    points: tuple[tuple[float, float], ...]
    class_id: Optional[int] = None
    ignore: bool = False

    def __post_init__(self) -> None:
        if self.ignore and self.class_id is not None:
            raise AnnotationError(
                "ignore 多边形不能同时携带 class 标签",
                hint="语义分割多边形二选一：{type: polygon, class, points} 或 "
                "{type: polygon, ignore: true, points}",
            )
        if not self.ignore and self.class_id is None:
            raise AnnotationError(
                "polygon 必须给出 class 或 ignore: true",
                hint="类别多边形映射到有序 classes；void 多边形显式标记 ignore: true",
            )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "polygon"}
        if self.ignore:
            payload["ignore"] = True
        else:
            payload["class"] = self.class_id
        payload["points"] = [[float(x), float(y)] for x, y in self.points]
        return payload


@dataclass(frozen=True)
class CanonicalRecord:
    """One stable sample record.

    ``annotations=None`` means the box field is not applicable; an empty tuple
    is an explicit negative detection sample (for example an empty YOLO label
    file).  ``class_id`` is the record-level class label ID; box annotations
    carry their own class IDs.
    """

    sample_id: str
    media: MediaRef
    task: Optional[str] = None
    identity: Optional[IdentityRef] = None
    groups: tuple[str, ...] = ()
    class_id: Optional[int] = None
    annotations: Optional[tuple[BoxAnnotation | PolygonAnnotation, ...]] = None
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON form (sorted attributes, fixed key meanings)."""
        payload: dict[str, Any] = {
            "sample_id": self.sample_id,
            "media": self.media.to_dict(),
        }
        if self.task is not None:
            payload["task"] = self.task
        if self.identity is not None:
            payload["identity"] = self.identity.to_dict()
        if self.groups:
            payload["groups"] = list(self.groups)
        if self.class_id is not None:
            payload["class"] = self.class_id
        if self.annotations is not None:
            payload["annotations"] = [annotation.to_dict() for annotation in self.annotations]
        if self.attributes:
            payload["attributes"] = {key: self.attributes[key] for key in sorted(self.attributes)}
        return payload


@dataclass(frozen=True)
class PairRelation:
    """Symmetric pair relation in the v2 source relations manifest."""

    kind: str
    left: str
    right: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.kind, "left": self.left, "right": self.right}


def record_sort_key(record: CanonicalRecord) -> str:
    """Deterministic ordering key for canonical records."""
    return record.sample_id


def _field_matches(value: Any, field_type: str) -> bool:
    if field_type == "str":
        return isinstance(value, str)
    if field_type == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if field_type == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if field_type == "bool":
        return isinstance(value, bool)
    return False


def parse_attribute_value(spec: V2DatasetSpec, name: str, value: Any) -> Any:
    """Validate one declared attribute value and return its canonical value.

    Only declarative scalar types/ranges/enums are supported; no user code is
    executed.
    """
    if name not in spec.fields:
        raise _ann_err(
            f"attributes[{name!r}] 未在顶层 fields 声明",
            hint="扩展字段必须声明类型/范围/枚举（fields），未知关键语义不得静默忽略",
        )
    descriptor = spec.fields[name]
    if not _field_matches(value, descriptor.type):
        raise _ann_err(
            f"attributes[{name!r}] 类型不符: 期望 {descriptor.type}，"
            f"实际 {type(value).__name__} ({value!r})",
            hint="按 fields 声明提供标量值；不执行用户校验代码",
        )
    if descriptor.type == "float":
        canonical: Any = float(value)
    else:
        canonical = value
    if descriptor.enum is not None and canonical not in descriptor.enum:
        raise _ann_err(f"attributes[{name!r}] 值 {value!r} 不在枚举 {list(descriptor.enum)} 中")
    if descriptor.type in ("int", "float"):
        if descriptor.min is not None and canonical < descriptor.min:
            raise _ann_err(f"attributes[{name!r}]={canonical} 小于最小值 {descriptor.min}")
        if descriptor.max is not None and canonical > descriptor.max:
            raise _ann_err(f"attributes[{name!r}]={canonical} 大于最大值 {descriptor.max}")
    return canonical


def normalize_attributes(
    spec: V2DatasetSpec, raw: Any, *, context: str = "attributes"
) -> dict[str, Any]:
    """Validate and normalize a record's ``attributes`` mapping."""
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise _ann_err(
            f"{context} 必须是映射，实际为 {type(raw).__name__}",
            hint="严格声明式属性；不接受列表或未声明扩展",
        )
    attributes: dict[str, Any] = {}
    for name, value in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise _ann_err(f"{context} 含非法字段名: {name!r}")
        try:
            attributes[name] = parse_attribute_value(spec, name, value)
        except AnnotationError as exc:
            raise AnnotationError(f"{context}: {exc.message}", hint=exc.hint) from exc
    missing = sorted(
        name
        for name, descriptor in spec.fields.items()
        if descriptor.required and name not in attributes
    )
    if missing:
        raise _ann_err(
            f"{context} 缺少 required 扩展字段: {missing}",
            hint="required 字段必须在每条记录的 attributes 中出现",
        )
    return {key: attributes[key] for key in sorted(attributes)}


def parse_identity(
    spec: V2DatasetSpec, raw: Any, *, context: str = "identity"
) -> Optional[IdentityRef]:
    """Parse a record identity object; missing/None is allowed per sample."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise _ann_err(f"{context} 必须是对象 {{namespace, id}}，实际为 {type(raw).__name__}")
    unknown = sorted(str(key) for key in raw if key not in {"namespace", "id"})
    if unknown:
        raise _ann_err(f"{context} 含未知字段: {unknown}")
    namespace = raw.get("namespace")
    identity_id = raw.get("id")
    if not isinstance(namespace, str) or not namespace.strip():
        raise _ann_err(f"{context}.namespace 必须是非空字符串")
    if not isinstance(identity_id, str) or not identity_id.strip():
        raise _ann_err(f"{context}.id 必须是非空字符串")
    if spec.identities is None:
        raise _ann_err(
            f"{context} 出现身份字段但顶层未声明 identities.namespace",
            hint="身份以命名空间 + ID 标识，不作为类别 ID",
        )
    if namespace != spec.identities.namespace:
        raise _ann_err(
            f"{context}.namespace={namespace!r} 与 identities.namespace="
            f"{spec.identities.namespace!r} 不一致"
        )
    if "identity" not in spec.annotations:
        raise _ann_err(f"{context} 出现身份字段但 semantics.annotations 未声明 identity")
    return IdentityRef(namespace=namespace, id=identity_id)


def parse_groups(raw: Any, *, context: str = "groups") -> tuple[str, ...]:
    """Parse a list of group IDs (strings), rejecting duplicates/empty IDs."""
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, (list, tuple)):
        raise _ann_err(
            f"{context} 必须是字符串列表，实际为 {type(raw).__name__}",
            hint="groups 是组 ID 列表；同一记录内不重复",
        )
    result: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise _ann_err(f"{context} 含非法组 ID: {item!r}")
        if item in result:
            raise _ann_err(f"{context} 含重复组 ID: {item!r}")
        result.append(item)
    return tuple(sorted(result))


def _classes_for_task(spec: V2DatasetSpec, task: Optional[str]) -> tuple[str, ...]:
    """Return the ordered class space for ``task`` (global classes when single-task)."""
    if spec.tasks:
        if not isinstance(task, str) or not task:
            raise _ann_err(
                "多任务记录缺少 task 字段",
                hint=f"任务类别表相互独立；可选任务: {[item.name for item in spec.tasks]}",
            )
        for item in spec.tasks:
            if item.name == task:
                return item.classes
        raise _ann_err(
            f"未知任务: {task!r}",
            hint=f"可选任务: {[item.name for item in spec.tasks]}",
        )
    if task is not None:
        raise _ann_err(
            f"单任务数据集不接受 task 字段: {task!r}",
            hint="只有声明 tasks 的多任务数据集才携带 task",
        )
    return spec.classes


def parse_class(
    spec: V2DatasetSpec,
    raw: Any,
    *,
    context: str = "class",
    task: Optional[str] = None,
) -> Optional[int]:
    """Parse a record-level class label ID (or None if absent)."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise _ann_err(
            f"{context} 必须是整数标签 ID，实际为 {type(raw).__name__} ({raw!r})",
            hint="classes 顺序即标签 ID；类别名到 ID 的映射由适配器完成",
        )
    if "class" not in spec.annotations:
        raise _ann_err(f"{context} 出现类别标签但 semantics.annotations 未声明 class")
    classes = _classes_for_task(spec, task)
    if not classes or not 0 <= raw < len(classes):
        raise _ann_err(
            f"{context}={raw} 越界（类别数量 {len(classes)}"
            + (f"，任务 {task!r}" if task is not None else "")
            + "）",
            hint="标签 ID 必须在有序 classes 范围内",
        )
    return raw


def parse_annotations(
    spec: V2DatasetSpec,
    raw: Any,
    *,
    media: MediaRef,
    context: str = "annotations",
) -> Optional[tuple[BoxAnnotation | PolygonAnnotation, ...]]:
    """Parse canonical box/polygon annotations; None means absent.

    Boxes are absolute pixel xyxy.  Polygons are described by the approved A
    structure: ``{type: polygon, class, points}`` or
    ``{type: polygon, ignore: true, points}``.  Mask/instance/prompt
    annotations are rejected rather than approximated.
    """
    declared = [kind for kind in ("box", "polygon") if kind in spec.annotations]
    if raw is None:
        if declared:
            kinds = "/".join(declared)
            raise _ann_err(
                f"{context} 缺失：{kinds} 语义要求显式列表（空列表表示负样本）",
                hint="负样本使用 annotations: []；不要用缺失字段混淆空标注",
            )
        return None
    if not declared:
        raise _ann_err(
            f"{context} 出现但 semantics.annotations 未声明 box/polygon",
            hint="不要静默忽略未声明的标注；或删除该字段",
        )
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, (list, tuple)):
        raise _ann_err(f"{context} 必须是列表，实际为 {type(raw).__name__}")
    parsed: list[BoxAnnotation | PolygonAnnotation] = []
    for index, item in enumerate(raw):
        item_context = f"{context}[{index}]"
        if not isinstance(item, Mapping):
            raise _ann_err(f"{item_context} 必须是对象，实际为 {type(item).__name__}")
        ann_type = item.get("type")
        if ann_type == "box":
            if "box" not in spec.annotations:
                raise _ann_err(f"{item_context}.type=box 但 semantics.annotations 未声明 box")
            allowed = {"type", "class", "box"}
            unknown = sorted(str(key) for key in item if key not in allowed)
            if unknown:
                raise _ann_err(f"{item_context} 含未知字段: {unknown}")
            class_id = item.get("class")
            if isinstance(class_id, bool) or not isinstance(class_id, int):
                raise _ann_err(f"{item_context}.class 必须是整数标签 ID")
            if not spec.classes or not 0 <= class_id < len(spec.classes):
                raise _ann_err(
                    f"{item_context}.class={class_id} 越界（classes 数量 {len(spec.classes)}）"
                )
            coordinates = item.get("box")
            if not isinstance(coordinates, (list, tuple)) or len(coordinates) != 4:
                raise _ann_err(f"{item_context}.box 必须是 4 元绝对像素 [xmin, ymin, xmax, ymax]")
            values: list[float] = []
            for coordinate in coordinates:
                if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)):
                    raise _ann_err(f"{item_context}.box 含非数字坐标: {coordinate!r}")
                numeric = float(coordinate)
                if not math.isfinite(numeric):
                    raise _ann_err(f"{item_context}.box 含非有限坐标: {coordinate!r}")
                values.append(numeric)
            xmin, ymin, xmax, ymax = values
            if not (xmin < xmax and ymin < ymax):
                raise _ann_err(
                    f"{item_context}.box 退化或反向: {values}",
                    hint="要求 xmin < xmax 且 ymin < ymax；禁止空/反向框",
                )
            if xmin < 0 or ymin < 0 or xmax > media.width or ymax > media.height:
                raise _ann_err(
                    f"{item_context}.box 越界: {values}，图像尺寸 ({media.width}, {media.height})",
                    hint="检测框是绝对像素 xyxy；越界标注不得静默裁剪",
                )
            parsed.append(BoxAnnotation(class_id=class_id, xyxy=(xmin, ymin, xmax, ymax)))
            continue
        if ann_type == "polygon":
            if "polygon" not in spec.annotations:
                raise _ann_err(
                    f"{item_context}.type=polygon 但 semantics.annotations 未声明 polygon",
                    hint="语义多边形需要显式声明 polygon；不把框当掩码",
                )
            allowed = {"type", "class", "ignore", "points"}
            unknown = sorted(str(key) for key in item if key not in allowed)
            if unknown:
                raise _ann_err(f"{item_context} 含未知字段: {unknown}")
            class_raw = item.get("class")
            ignore_raw = item.get("ignore")
            if ignore_raw is not None and ignore_raw is not True:
                raise _ann_err(
                    f"{item_context}.ignore 只能省略或显式 true，实际为 {ignore_raw!r}",
                    hint="void 多边形写 {type: polygon, ignore: true, points}",
                )
            has_class = "class" in item
            if ignore_raw is True and has_class:
                raise _ann_err(
                    f"{item_context} 同时给出 ignore 与 class",
                    hint="语义多边形二选一：class 标签或 ignore: true",
                )
            if not has_class and ignore_raw is not True:
                raise _ann_err(
                    f"{item_context} 缺少 class 或 ignore: true",
                    hint="类别多边形写 class 标签 ID；void 多边形显式 ignore: true",
                )
            class_id: Optional[int] = None
            if has_class:
                if isinstance(class_raw, bool) or not isinstance(class_raw, int):
                    raise _ann_err(f"{item_context}.class 必须是整数标签 ID")
                if not spec.classes or not 0 <= class_raw < len(spec.classes):
                    raise _ann_err(
                        f"{item_context}.class={class_raw} 越界（classes 数量 {len(spec.classes)}）"
                    )
                class_id = class_raw
            raw_points = item.get("points")
            if isinstance(raw_points, (str, bytes, bytearray)) or not isinstance(
                raw_points, (list, tuple)
            ):
                raise _ann_err(
                    f"{item_context}.points 必须是 [[x, y], ...] 顶点列表",
                )
            points: list[tuple[float, float]] = []
            for point_index, point in enumerate(raw_points):
                point_context = f"{item_context}.points[{point_index}]"
                if (
                    isinstance(point, (str, bytes, bytearray))
                    or not isinstance(point, (list, tuple))
                    or len(point) != 2
                ):
                    raise _ann_err(f"{point_context} 必须是 [x, y] 二元坐标")
                pair: list[float] = []
                for coordinate in point:
                    if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)):
                        raise _ann_err(f"{point_context} 含非数字坐标: {coordinate!r}")
                    numeric = float(coordinate)
                    if not math.isfinite(numeric):
                        raise _ann_err(f"{point_context} 含非有限坐标: {coordinate!r}")
                    pair.append(numeric)
                points.append((pair[0], pair[1]))
            if len(points) < 3:
                raise _ann_err(
                    f"{item_context}.points 至少需要 3 个顶点，实际 {len(points)}",
                    hint="记录里的多边形已过滤退化形状；不把无法栅格化的顶点当有效标注",
                )
            try:
                parsed.append(
                    PolygonAnnotation(
                        points=tuple(points),
                        class_id=class_id,
                        ignore=ignore_raw is True,
                    )
                )
            except AnnotationError as exc:
                raise AnnotationError(f"{item_context}: {exc.message}", hint=exc.hint) from exc
            continue
        else:
            raise _ann_err(
                f"{item_context}.type 支持 box/polygon，实际为 {ann_type!r}",
                hint="mask/instance/prompt 留给后续工作包；不得把框当掩码或用框近似",
            )
    return tuple(parsed)


def validate_record(record: CanonicalRecord, spec: V2DatasetSpec) -> None:
    """Validate one canonical record against the loaded spec."""
    if not isinstance(record.sample_id, str) or not record.sample_id.strip():
        raise _ann_err("sample_id 必须是非空字符串")
    if not isinstance(record.media, MediaRef) or not record.media.uri.strip():
        raise _ann_err(f"sample {record.sample_id!r} 缺少 media.uri")
    if (
        isinstance(record.media.width, bool)
        or not isinstance(record.media.width, int)
        or record.media.width <= 0
        or isinstance(record.media.height, bool)
        or not isinstance(record.media.height, int)
        or record.media.height <= 0
    ):
        raise _ann_err(
            f"sample {record.sample_id!r} 的 media 尺寸必须为正整数: "
            f"({record.media.width}, {record.media.height})"
        )
    context = f"sample {record.sample_id!r}"
    if record.identity is not None:
        parsed_identity = parse_identity(
            spec, record.identity.to_dict(), context=f"{context} identity"
        )
        if parsed_identity != record.identity:
            raise _ann_err(f"{context} identity 规范化不一致")
    groups = parse_groups(record.groups, context=f"{context} groups")
    if groups != record.groups:
        raise _ann_err(f"{context} groups 未按规范排序: {record.groups!r}")
    if spec.tasks:
        if not isinstance(record.task, str) or not record.task:
            raise _ann_err(
                f"{context} 缺少 task 字段",
                hint=f"多任务 records 必须带 task；可选: {[item.name for item in spec.tasks]}",
            )
        if record.task not in {item.name for item in spec.tasks}:
            raise _ann_err(
                f"{context} 的 task={record.task!r} 不在 tasks 中",
                hint=f"可选任务: {[item.name for item in spec.tasks]}",
            )
        if record.class_id is None:
            raise _ann_err(
                f"{context} 缺少任务内 class 标签",
                hint="多任务记录按 task 选择类别表；label 不能缺失",
            )
    elif record.task is not None:
        raise _ann_err(
            f"{context} 携带 task={record.task!r} 但顶层未声明 tasks",
            hint="只有多任务数据集才使用 task；单任务不按任务路由",
        )
    parse_class(spec, record.class_id, context=f"{context} class", task=record.task)
    parsed_annotations = parse_annotations(
        spec,
        (
            None
            if record.annotations is None
            else [annotation.to_dict() for annotation in record.annotations]
        ),
        media=record.media,
        context=f"{context} annotations",
    )
    if parsed_annotations != record.annotations:
        raise _ann_err(f"{context} annotations 与规范解析结果不一致")
    attributes = normalize_attributes(spec, record.attributes, context=f"{context} attributes")
    if attributes != dict(record.attributes):
        raise _ann_err(f"{context} attributes 未规范化为排序后的声明值")
    if record.identity is not None and record.identity.namespace != (
        spec.identities.namespace if spec.identities else None
    ):
        raise _ann_err(f"{context} identity.namespace 不匹配")


def validate_records(spec: V2DatasetSpec, records: list[CanonicalRecord]) -> None:
    """Validate all records, duplicate IDs and deterministic ordering."""
    seen: set[str] = set()
    for record in records:
        validate_record(record, spec)
        if record.sample_id in seen:
            raise _ann_err(
                f"重复 sample_id: {record.sample_id!r}",
                hint="sample_id 必须稳定且全局唯一；同 stem 多格式/重复记录不得静默合并",
            )
        seen.add(record.sample_id)
    if not records:
        raise _ann_err(
            "v2 数据源未产生任何样本",
            hint="检查 source/root；空样本集不能作为训练或评价数据集",
        )
