# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: labelme 标注（.json）的扫描与解析（rectangle -> boxes，polygon -> segments）。
"""labelme 标注（``.json``）的扫描与解析（契约 P1-6）。

一个 labelme 样本 = 一张图片 + 与它**同目录同名**的 ``<stem>.json``::

    <root>/any/nested/dir/<stem>.jpg
    <root>/any/nested/dir/<stem>.json

解析规则（契约 P1-4）：

- ``rectangle`` → ``[x1, y1, x2, y2]``，取所有顶点的 min/max（兼容旋转矩形给出的 4 点）；
- ``polygon`` → ``(P, 2)`` ``float32`` 顶点数组，交由
  :func:`dvisionix.data.parsers.rasterize.polygons_to_mask` 栅格化；
  顶点少于 3 个的多边形无法栅格化，计入跳过的形状数；
- 其余形状类型（circle / line / point / linestrip / mask ...）跳过，并计入
  ``SampleRef.meta["skipped_shapes"]``；
- ``ignore_labels`` 中的 label 直接丢弃（不计入跳过数，属于"明确忽略"）；
- ``void_labels`` 中的 label（默认只有 ``__ignore__``，``BUG-014``）**不丢弃**：其
  ``polygon`` 顶点记录到 ``SampleRef.ignore_segments``，交由 ``DVXDataset`` 以
  ``spec.ignore_index`` 栅格化覆盖类别掩码；void 标签不做类别映射，也不参与未知标签
  检查。``void_labels`` 优先于 ``ignore_labels``：同时出现在两者中的标签按 void 处理；
  只在 ``ignore_labels`` 中的标签（默认如 ``__background__``）仍按旧语义丢弃。该逻辑
  仅对 ``segmentation`` 生效，detection 行为不变；
- 未登记的 label → ``AnnotationError``，消息列出最多 5 个未知标签样例；
- ``imageWidth`` / ``imageHeight`` 写入 ``SampleRef.image_size``（``(H, W)``）；
  JSON 缺这两个字段时用读取图片实际尺寸兜底并告警（不静默推断）；
- 尺寸一致性校验（``BUG-052``）：按 ``spec.parse.labelme.image_size_check`` 比对 JSON
  声明尺寸与图片实际尺寸（PIL 读头，失败回退 cv2）——``error``（默认）发现不一致立即抛
  ``AnnotationError``（含 JSON 路径、声明/实际尺寸与修标 hint）；``warn`` 汇总一次
  ``UserWarning`` 并把明细写入 ``SampleRef.meta["image_size_mismatch"]``；``ignore``
  不读取图片尺寸、保留旧行为。两者一致时 ``meta["image_size_mismatch"]`` 为 None；
- ``imageData`` 非空时按 ``spec.parse.labelme.image_data`` 处理：
  ``ignore`` 容忍并在 ``meta["image_data_present"]`` 记账，``error`` 直接报错；
- 自动标注伪标签：形状可带置信度字段（``spec.parse.labelme.pred_score_field``，
  默认 ``pred_score``）；配置 ``spec.parse.labelme.pred_score_min`` 后，低于阈值的
  形状整条丢弃（矩形与多边形一致处理）。不带该字段的形状视为人工标注、始终保留；
  ``meta["pseudo_total"]`` / ``meta["pseudo_dropped"]`` 分别记录带分数的形状数与
  被丢弃数（默认不配置阈值时全部保留，计数只用于审计，见 ``BUG-012``）；
- 缺失同名 ``.json`` 的图片**跳过**（不报错），扫描结束后汇总为**一次**
  ``UserWarning``，消息含跳过数量与最多 10 个示例相对路径；``"shapes": []`` 的 JSON
  仍作为**负样本**保留；
- JSON 语法错误、图片扩展名冲突、标注结构非法都抛 ``AnnotationError``
  （消息带 JSON/图片路径与原因）；
- 隐藏目录与隐藏文件（``.`` 开头）跳过；图片扩展名按 ``spec.parse.image_ext`` 小写比较。

``scan_labelme`` 按 ``spec.data_type`` 只保留目标形状：detection 只要 ``rectangle``，
segmentation 只要 ``polygon``（具体由 ``spec.parse.labelme.shape_types`` 的
``shape -> detection/segmentation`` 映射决定），另一种形状计入跳过数。

注意：跳过缺 JSON 只发生在**目录扫描**（``scan_labelme``）里；单文件 API
:func:`parse_labelme_file` 由调用方显式给出 JSON 路径，文件缺失仍抛 ``AnnotationError``。

用法::

    from dvisionix.data.parsers.labelme import scan_labelme
    from dvisionix.data.spec.classes import ClassTable
    from dvisionix.data.spec.schema import load_spec

    spec = load_spec("project/data/det/dvx_dataset.yaml")
    refs = scan_labelme(spec.root, spec, ClassTable(spec.class_names()))
"""

from __future__ import annotations

import json
import math
import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from dvisionix.data.parsers.folder import (
    check_stem_conflicts,
    iter_dirs,
    list_image_names,
    rel_path_posix,
)
from dvisionix.data.spec.classes import ClassTable
from dvisionix.data.spec.scan import SampleRef
from dvisionix.data.spec.schema import LABELME_IMAGE_SIZE_CHECK_MODES, DVXDatasetSpec
from dvisionix.errors import AnnotationError, DatasetSpecError

__all__ = ["parse_labelme_file", "scan_labelme"]

#: labelme 形状类型 -> 由本模块产生的标注种类
_RECTANGLE = "rectangle"
_POLYGON = "polygon"


@dataclass
class _ParsedLabelme:
    """``_read_labelme`` 的解析结果（本模块私有的中间结构）。

    Args:
        polygons: 保留的 ``polygon`` 顶点数组，每个 ``(P, 2)`` ``float32``。
        polygon_labels: 与 ``polygons`` 等长的类别 id。
        void_polygons: ``void_labels`` 命中的 ``polygon`` 顶点数组（不做类别映射），
            每个 ``(P, 2)`` ``float32``；由 ``scan_labelme`` 写入
            ``SampleRef.ignore_segments``（``BUG-014``）。
        boxes: 保留的 ``rectangle`` 框，每个 ``(4,)`` ``float32`` ``[x1, y1, x2, y2]``。
        box_labels: 与 ``boxes`` 等长的类别 id。
        skipped_shapes: 因形状类型不匹配或退化而跳过的形状数。
        image_size: ``(H, W)``，来自 ``imageHeight`` / ``imageWidth``；缺失为 None。
        image_data_present: ``imageData`` 是否非空（内嵌了图像数据）。
        pseudo_total: 带自动标注置信度字段的形状数（不区分最终是否保留）。
        pseudo_dropped: 因低于 ``pred_score_min`` 阈值被整条丢弃的形状数。
    """

    polygons: list[np.ndarray] = field(default_factory=list)
    polygon_labels: list[int] = field(default_factory=list)
    void_polygons: list[np.ndarray] = field(default_factory=list)
    boxes: list[np.ndarray] = field(default_factory=list)
    box_labels: list[int] = field(default_factory=list)
    skipped_shapes: int = 0
    image_size: tuple[int, int] | None = None
    image_data_present: bool = False
    pseudo_total: int = 0
    pseudo_dropped: int = 0


# ---------------------------------------------------------------------------
# 公开接口
# ---------------------------------------------------------------------------


def parse_labelme_file(
    json_path: str,
    class_table: ClassTable,
    ignore_labels: Sequence[str],
    allowed_shape_types: Sequence[str],
    pred_score_field: str = "pred_score",
    pred_score_min: float | None = None,
) -> tuple[list[np.ndarray], list[int], list[int], int]:
    """解析单个 labelme JSON（契约 P1-6 的签名）。

    Args:
        json_path: ``.json`` 文件路径。
        class_table: 类别表；``shape["label"]`` 必须能在其中查到。
        ignore_labels: 直接丢弃的 label（例如 ``__ignore__`` / ``__background__``）。
        allowed_shape_types: 参与解析的形状类型；其余类型计入跳过数。
            detection 传 ``("rectangle",)``，segmentation 传 ``("polygon",)``。
        pred_score_field: 自动标注置信度字段名（默认 ``pred_score``）。
        pred_score_min: 伪标签置信度阈值；``None``（默认）表示不过滤，低于阈值的
            形状整条丢弃（``BUG-012``）。注意本函数只返回计数、不返回伪标签统计，
            需要审计数字请用 :func:`scan_labelme` 的 ``SampleRef.meta``。

    Returns:
        四元组 ``(多边形列表, 多边形类别 id 列表, 矩形框类别 id 列表, 跳过的形状数)``：

        - 多边形列表：每个元素 ``(P, 2)`` ``float32``；
        - 多边形类别 id 列表：与多边形列表等长；
        - 矩形框类别 id 列表：与矩形框等长（**只有 id**；框坐标请用
          :func:`scan_labelme` 得到的 ``SampleRef.boxes``，详见 ``dvisionix.data.spec.scan``）；
        - 跳过的形状数：形状类型不匹配或退化（如顶点不足）的形状数；低于
          ``pred_score_min`` 被丢弃的伪标签**不计入**跳过数（单独记账）。

        void 多边形（``parse.labelme.void_labels``，``BUG-014``）**不**出现在返回值中：
        它没有类别 id，需要保留时请用 :func:`scan_labelme` 的
        ``SampleRef.ignore_segments``。本函数默认把 ``ignore_labels`` 中的标签全部丢弃，
        保持既有公开签名与行为不变。

    Raises:
        AnnotationError: 文件缺失/无法读取/JSON 语法错误/结构非法，或 label 未登记，
            或置信度字段值不是 ``[0, 1]`` 内的有限数值。
    """
    parsed = _read_labelme(
        json_path,
        class_table,
        ignore_labels,
        allowed_shape_types,
        pred_score_field=pred_score_field,
        pred_score_min=pred_score_min,
    )
    return parsed.polygons, parsed.polygon_labels, parsed.box_labels, parsed.skipped_shapes


def scan_labelme(root: str, spec: DVXDatasetSpec, class_table: ClassTable) -> list[SampleRef]:
    """扫描 labelme 布局，返回按 ``rel_path`` 升序的样本列表（契约 P1-6）。

    只有 ``spec.data_type`` 对应的形状会被保留：detection 填 ``boxes`` / ``labels``，
    segmentation 填 ``segments`` / ``segment_labels``；另一种形状计入 ``skipped_shapes``。
    segmentation 额外把 ``parse.labelme.void_labels`` 命中的 ``polygon`` 写进
    ``SampleRef.ignore_segments``（默认 ``__ignore__`` → void 像素，``BUG-014``）；
    只属于 ``ignore_labels`` 的标签（默认 ``__background__``）仍按旧语义丢弃。

    没有同名 ``<stem>.json`` 的图片会被**跳过**（不报错）：扫描结束后若存在跳过项，
    统一发**一次** ``UserWarning``，消息含数量与最多 10 个示例相对路径。
    ``"shapes": []`` 的 JSON 是合法负样本，仍会保留在返回值中。

    Args:
        root: 扫描根目录（通常是 ``spec.root``）。
        spec: 数据集规格，提供 ``data_type``、``parse`` 配置与 ``spec.root``。
        class_table: 类别表，``shape["label"]`` 必须能查到（void 标签除外）。

    Returns:
        样本列表（``rel_path`` 相对 ``spec.root``，posix 风格），按 ``rel_path`` 升序。
        每个样本的 ``meta`` 含 ``skipped_shapes``（跳过形状数）、``shape_count``
        （实际使用的形状数）、``ignore_segment_count``（void 多边形数）、
        ``image_data_present``（是否内嵌图像数据）以及
        ``pseudo_total`` / ``pseudo_dropped``（带自动标注置信度的形状数 / 因低于
        阈值被丢弃的形状数，见 ``BUG-012``）。
        全部图片都缺 JSON 时返回空列表（同样告警），由 ``build_splits`` 报空数据集。

    Raises:
        AnnotationError: 根目录不存在、JSON 非法、未知标签、图片格式冲突等。
        DatasetSpecError: ``data_type`` 不是 detection/segmentation，或
            ``parse.labelme.shape_types`` 中没有属于该数据类型的形状。
    """
    root_path = os.path.abspath(os.fspath(root))
    if not os.path.isdir(root_path):
        raise AnnotationError(
            f"labelme 扫描根目录不存在或不是目录: {root_path}",
            hint="请检查 spec.root 是否正确",
        )
    allowed_shape_types = _allowed_shape_types(spec)
    ignore_labels = tuple(spec.parse.labelme_ignore_labels)
    # BUG-014：void 语义只服务分割掩码；detection 路径行为保持不变
    void_labels = tuple(spec.parse.labelme_void_labels) if spec.data_type == "segmentation" else ()
    image_data_mode = spec.parse.labelme_image_data
    pred_score_field = spec.parse.labelme_pred_score_field
    pred_score_min = spec.parse.labelme_pred_score_min
    image_size_check = spec.parse.labelme_image_size_check
    if image_size_check not in LABELME_IMAGE_SIZE_CHECK_MODES:
        raise DatasetSpecError(
            f"非法的 parse.labelme.image_size_check: {image_size_check!r}",
            hint=f"可选值: {list(LABELME_IMAGE_SIZE_CHECK_MODES)}",
        )
    extensions = {extension.lower() for extension in spec.parse.image_ext}

    refs: list[SampleRef] = []
    skipped_missing_json: list[str] = []
    image_data_count = 0
    pseudo_total_count = 0
    pseudo_dropped_count = 0
    image_size_mismatches: list[tuple[str, dict[str, Any]]] = []
    # labelme 没有"类别目录"这一层：recursive=False 表示只看根目录下的图片，不进入任何子目录
    scan_dirs = iter_dirs(root_path, True) if spec.parse.recursive else [root_path]
    for dirpath in scan_dirs:
        names = list_image_names(dirpath, extensions)
        check_stem_conflicts(dirpath, names)
        for name in names:
            image_path = os.path.abspath(os.path.join(dirpath, name))
            json_path = os.path.splitext(image_path)[0] + ".json"
            if not os.path.isfile(json_path):
                # 缺失标注不是数据错误：跳过该图片，扫描结束后统一告警（见模块 docstring）
                skipped_missing_json.append(rel_path_posix(image_path, spec.root))
                continue
            parsed = _read_labelme(
                json_path,
                class_table,
                ignore_labels,
                allowed_shape_types,
                void_labels=void_labels,
                pred_score_field=pred_score_field,
                pred_score_min=pred_score_min,
            )
            pseudo_total_count += parsed.pseudo_total
            pseudo_dropped_count += parsed.pseudo_dropped
            if parsed.image_data_present:
                if image_data_mode == "error":
                    raise AnnotationError(
                        f"labelme JSON 内嵌了 imageData（parse.labelme.image_data=error）: {json_path}",
                        hint="请在 labelme 中关闭'保存图像数据'后重新导出，"
                        "或把 parse.labelme.image_data 设为 ignore",
                    )
                image_data_count += 1
            # BUG-052：JSON 声明尺寸 vs 图片实际尺寸（error 模式直接抛错；warn 记录 meta）
            mismatch = _verify_image_size(
                parsed.image_size, image_path, json_path, image_size_check
            )
            rel_path = rel_path_posix(image_path, spec.root)
            if mismatch is not None:
                image_size_mismatches.append((rel_path, mismatch))
            image_size = _resolve_image_size(parsed.image_size, image_path, json_path)

            if spec.data_type == "detection":
                boxes: np.ndarray | None = np.asarray(parsed.boxes, dtype=np.float32).reshape(-1, 4)
                labels: np.ndarray | None = np.asarray(parsed.box_labels, dtype=np.int64)
                segments: list[np.ndarray] | None = None
                segment_labels: np.ndarray | None = None
                ignore_segments: list[np.ndarray] | None = None
                shape_count = len(parsed.box_labels)
            else:  # segmentation（_allowed_shape_types 已排除其他 data_type）
                boxes = None
                labels = None
                segments = list(parsed.polygons)
                segment_labels = np.asarray(parsed.polygon_labels, dtype=np.int64)
                # BUG-014：void 多边形单独记录，由 DVXDataset 以 spec.ignore_index 栅格化
                ignore_segments = list(parsed.void_polygons) if parsed.void_polygons else None
                shape_count = len(segments)

            refs.append(
                SampleRef(
                    image_path=image_path,
                    rel_path=rel_path,
                    boxes=boxes,
                    labels=labels,
                    segments=segments,
                    segment_labels=segment_labels,
                    ignore_segments=ignore_segments,
                    ann_path=json_path,
                    image_size=image_size,
                    meta={
                        "skipped_shapes": parsed.skipped_shapes,
                        "shape_count": shape_count,
                        "ignore_segment_count": len(ignore_segments) if ignore_segments else 0,
                        "image_data_present": parsed.image_data_present,
                        "pseudo_total": parsed.pseudo_total,
                        "pseudo_dropped": parsed.pseudo_dropped,
                        "image_size_mismatch": mismatch,
                    },
                )
            )

    if skipped_missing_json:
        warnings.warn(
            _missing_json_message(skipped_missing_json),
            UserWarning,
            stacklevel=2,
        )
    if image_data_count:
        warnings.warn(
            f"{image_data_count} 个 labelme JSON 内嵌了 imageData，"
            "已按 parse.labelme.image_data=ignore 忽略（计数见各样本 meta）",
            UserWarning,
            stacklevel=2,
        )
    if pseudo_dropped_count:
        warnings.warn(
            f"{pseudo_total_count} 个标注形状带自动标注置信度（{pred_score_field}），"
            f"其中 {pseudo_dropped_count} 个低于阈值 {pred_score_min} 已作为伪标签丢弃"
            "（计数见各样本 meta.pseudo_dropped；阈值来自 parse.labelme.pred_score_min）",
            UserWarning,
            stacklevel=2,
        )
    if image_size_mismatches:
        warnings.warn(
            _image_size_mismatch_message(image_size_mismatches),
            UserWarning,
            stacklevel=2,
        )
    refs.sort(key=lambda ref: ref.rel_path)
    return refs


def _missing_json_message(skipped: Sequence[str]) -> str:
    """构造"缺同名 JSON 已跳过"的告警消息（最多列 10 个示例相对路径）。"""
    preview = ", ".join(list(skipped)[:10])
    suffix = "；其余省略" if len(skipped) > 10 else ""
    return f"{len(skipped)} 张图片缺少同名 labelme JSON，已跳过（示例：{preview}{suffix}）"


# ---------------------------------------------------------------------------
# 解析实现
# ---------------------------------------------------------------------------


def _read_labelme(
    json_path: str,
    class_table: ClassTable,
    ignore_labels: Sequence[str],
    allowed_shape_types: Sequence[str],
    *,
    void_labels: Sequence[str] = (),
    pred_score_field: str = "pred_score",
    pred_score_min: float | None = None,
) -> _ParsedLabelme:
    """读取并解析一个 labelme JSON，返回本模块私有的中间结构。

    标签处理顺序（``BUG-014``）：``void_labels`` 最先判定（命中的 ``polygon`` 顶点
    记录到 ``void_polygons``，不做类别映射、不参与未知 label / 伪标签统计），其次
    ``ignore_labels`` 直接丢弃，然后才是形状类型过滤。

    伪标签过滤顺序（``BUG-012``）：``ignore_labels`` 与形状类型检查之后、未知 label
    与 points 校验之前——低于阈值的自动标注形状整条丢弃，不参与后续任何校验/统计
    （矩形与多边形一致）。不带置信度字段的形状视为人工标注，始终保留。
    """
    data = _load_json(json_path)
    shapes = data.get("shapes", [])
    if shapes is None:
        shapes = []
    if not isinstance(shapes, list):
        raise AnnotationError(
            f"labelme JSON 的 shapes 必须是列表: {json_path}（当前为 {type(shapes).__name__}）",
            hint="请用 labelme 重新打开并保存该文件；shapes 缺失时应写成 []",
        )

    ignored = set(ignore_labels)
    void = set(void_labels)
    allowed = set(allowed_shape_types)
    parsed = _ParsedLabelme(
        image_size=_image_size_from_json(data),
        image_data_present=bool(data.get("imageData")),
    )
    unknown: set[str] = set()
    for position, shape in enumerate(shapes):
        if not isinstance(shape, Mapping):
            raise AnnotationError(
                f"labelme JSON 的 shapes[{position}] 必须是映射: {json_path}"
                f"（当前为 {type(shape).__name__}）",
                hint="每个形状应形如 {label: 'cat', shape_type: 'polygon', points: [[x, y], ...]}",
            )
        label = shape.get("label")
        if not isinstance(label, str) or not label:
            raise AnnotationError(
                f"labelme JSON 的 shapes[{position}] 缺少合法的 label: {json_path}"
                f"（当前为 {label!r}）",
                hint="label 必须是非空字符串，且要能在类别表中查到",
            )
        if label in void:
            # BUG-014：void 标签优先于 ignore_labels，其多边形保留为忽略区域
            shape_type = _shape_type_value(shape, position, json_path)
            if shape_type != _POLYGON:
                # void 只能由多边形表达（rectangle 等无法直接作为忽略区域）
                parsed.skipped_shapes += 1
                continue
            points = _shape_points(shape, position, shape_type, json_path)
            if points.shape[0] < 3:
                parsed.skipped_shapes += 1
                continue
            parsed.void_polygons.append(points.astype(np.float32))
            continue
        if label in ignored:
            continue
        shape_type = _shape_type_value(shape, position, json_path)
        if shape_type not in allowed:
            parsed.skipped_shapes += 1
            continue
        if pred_score_field in shape:
            score = _read_pred_score(shape[pred_score_field], pred_score_field, position, json_path)
            if score is not None:
                parsed.pseudo_total += 1
                if pred_score_min is not None and score < pred_score_min:
                    parsed.pseudo_dropped += 1
                    continue
        if not class_table.has(label):
            unknown.add(label)
            continue
        points = _shape_points(shape, position, shape_type, json_path)
        if shape_type == _RECTANGLE:
            if points.shape[0] < 2:
                raise AnnotationError(
                    f"labelme 矩形框顶点不足: {json_path} 的 shapes[{position}]"
                    f"（仅 {points.shape[0]} 个点，至少需要 2 个）",
                    hint="矩形框应给出 2 个角点（旋转矩形给 4 个）；" "请在 labelme 中修正该标注",
                )
            x1 = float(points[:, 0].min())
            y1 = float(points[:, 1].min())
            x2 = float(points[:, 0].max())
            y2 = float(points[:, 1].max())
            parsed.boxes.append(np.asarray([x1, y1, x2, y2], dtype=np.float32))
            parsed.box_labels.append(class_table.index(label))
        else:
            if points.shape[0] < 3:
                # 少于 3 个点无法栅格化，按"跳过"计（不是错误，可能是标注残留）
                parsed.skipped_shapes += 1
                continue
            parsed.polygons.append(points.astype(np.float32))
            parsed.polygon_labels.append(class_table.index(label))

    if unknown:
        samples = sorted(unknown)[:5]
        raise AnnotationError(
            f"labelme 标注含未登记类别（{len(unknown)} 个）: {samples}；文件: {json_path}",
            hint=f"已登记类别样例: {class_table.to_list()[:5]}（共 {len(class_table)} 类）；"
            "请检查标注 label 的拼写，或把类别加入 dvx_dataset.yaml 的 classes"
            "（顺序即 label id）",
        )
    return parsed


def _shape_type_value(shape: Mapping[str, Any], position: int, json_path: str) -> str:
    """读取并校验 ``shape["shape_type"]``（缺失时按 labelme 默认 ``polygon``）。"""
    shape_type = shape.get("shape_type", _POLYGON)
    if not isinstance(shape_type, str) or not shape_type:
        raise AnnotationError(
            f"labelme JSON 的 shapes[{position}] 的 shape_type 非法: {json_path}"
            f"（当前为 {shape_type!r}）",
            hint="shape_type 应为 polygon / rectangle / circle / ... 之一",
        )
    return shape_type


def _read_pred_score(value: Any, field: str, position: int, json_path: str) -> float | None:
    """读取并校验单个形状的自动标注置信度（``BUG-012``）。

    规则：

    - 字段值为 ``null`` 视为"没有置信度"（人工标注），返回 ``None``；
    - 其余必须是 ``[0, 1]`` 内的有限数值（``bool`` 不算数字），否则报错；
    - 不在 ``[0, 1]`` 内说明字段语义与 `parse.labelme.pred_score_min` 的 [0, 1]
      阈值不一致，必须显式报错而不是按错误量纲比较。
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnnotationError(
            f"labelme JSON 的 shapes[{position}] 的 {field} 必须是数值或 null: {json_path}"
            f"（当前为 {value!r}）",
            hint=f"自动标注置信度应为 [0, 1] 的数值；人工标注请省略 {field} 字段",
        )
    score = float(value)
    if not math.isfinite(score):
        raise AnnotationError(
            f"labelme JSON 的 shapes[{position}] 的 {field} 必须是有限数值: {json_path}"
            f"（当前为 {value!r}）",
            hint=f"请检查自动标注导出；NaN/inf 无法用于阈值过滤（字段名 {field}）",
        )
    if not 0.0 <= score <= 1.0:
        raise AnnotationError(
            f"labelme JSON 的 shapes[{position}] 的 {field} 必须在 [0, 1] 内: {json_path}"
            f"（当前为 {value!r}）",
            hint="pred_score 是概率置信度；若数据用 0~100 量纲，请先在数据准备阶段归一化",
        )
    return score


def _load_json(json_path: str) -> dict[str, Any]:
    """读取 labelme JSON 并保证顶层是映射。"""
    if not os.path.isfile(json_path):
        raise AnnotationError(
            f"labelme 标注文件不存在: {json_path}",
            hint="请确认 <stem>.json 与图片同目录同名",
        )
    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise AnnotationError(
            f"无法读取 labelme 标注: {json_path}（{exc}）",
            hint="请检查文件权限与编码（要求 UTF-8）",
        ) from exc
    except json.JSONDecodeError as exc:
        raise AnnotationError(
            f"labelme JSON 解析失败: {json_path}（{exc.msg}，第 {exc.lineno} 行第 {exc.colno} 列）",
            hint="请用 labelme 重新打开并保存该文件，或用 jq 校验 JSON 语法",
        ) from exc
    if not isinstance(data, Mapping):
        raise AnnotationError(
            f"labelme JSON 顶层必须是映射: {json_path}（当前为 {type(data).__name__}）",
            hint="labelme 导出的 JSON 顶层是对象，应包含 shapes / imageWidth / imageHeight",
        )
    return dict(data)


def _shape_points(
    shape: Mapping[str, Any], position: int, shape_type: str, json_path: str
) -> np.ndarray:
    """把 ``shape["points"]`` 转成 ``(P, 2)`` float64 数组（校验结构）。"""
    raw = shape.get("points")
    if raw is None:
        raise AnnotationError(
            f"labelme JSON 的 shapes[{position}]（{shape_type}）缺少 points: {json_path}",
            hint="每个形状都必须给出点列表，例如 points: [[x1, y1], ...]",
        )
    try:
        points = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise AnnotationError(
            f"labelme JSON 的 shapes[{position}]（{shape_type}）的 points 无法解析: {json_path}",
            hint="points 必须是 [[x, y], ...] 形式的数值二维列表",
        ) from exc
    if points.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise AnnotationError(
            f"labelme JSON 的 shapes[{position}]（{shape_type}）的 points 形状应为 (P, 2): "
            f"{json_path}（当前为 {points.shape}）",
            hint="points 必须是 [[x, y], ...] 形式的数值二维列表",
        )
    if not np.all(np.isfinite(points)):
        raise AnnotationError(
            f"labelme JSON 的 shapes[{position}]（{shape_type}）含 NaN/inf 坐标: {json_path}",
            hint="请在 labelme 中修正该形状（坐标必须是有限数值）",
        )
    return points


def _image_size_from_json(data: Mapping[str, Any]) -> tuple[int, int] | None:
    """从 ``imageHeight`` / ``imageWidth`` 取 ``(H, W)``；缺失或非法返回 None。"""
    height = _positive_int(data.get("imageHeight"))
    width = _positive_int(data.get("imageWidth"))
    if height is None or width is None:
        return None
    return height, width


def _positive_int(value: Any) -> int | None:
    """把正整数（含 numpy 整型）转成 int；其他情况返回 None。"""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        return None
    number = int(value)
    return number if number > 0 else None


def _resolve_image_size(
    from_json: tuple[int, int] | None, image_path: str, json_path: str
) -> tuple[int, int] | None:
    """确定样本尺寸：优先用 JSON 的 imageWidth/imageHeight，缺失时用图片兜底并告警。"""
    if from_json is not None:
        return from_json
    size = _read_image_size(image_path)
    if size is None:
        warnings.warn(
            f"labelme JSON 缺少 imageWidth/imageHeight，且无法读取图片尺寸: {json_path}",
            UserWarning,
            stacklevel=3,
        )
        return None
    warnings.warn(
        f"labelme JSON 缺少 imageWidth/imageHeight，已用图片实际尺寸 {size} 兜底: {json_path}",
        UserWarning,
        stacklevel=3,
    )
    return size


def _read_image_size(image_path: str) -> tuple[int, int] | None:
    """读取图片实际尺寸 ``(H, W)``；优先 PIL 头信息（不整图解码），失败回退 cv2。

    Returns:
        ``(height, width)``；图片无法识别/无法读取时返回 None。
    """
    try:
        from PIL import Image

        with Image.open(image_path) as image:
            width, height = image.size
        if int(width) > 0 and int(height) > 0:
            return int(height), int(width)
    except Exception:  # noqa: BLE001 - PIL 对损坏/非图片文件的异常类型多样，统一回退 cv2
        pass
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return int(image.shape[0]), int(image.shape[1])


def _verify_image_size(
    declared: tuple[int, int] | None,
    image_path: str,
    json_path: str,
    mode: str,
) -> dict[str, list[int] | None] | None:
    """比对 JSON 声明尺寸与图片实际尺寸（``BUG-052``）。

    Args:
        declared: JSON 的 ``(H, W)``；缺失（None）时不比对（由读图兜底路径处理）。
        image_path: 图片路径。
        json_path: labelme JSON 路径（报错定位用）。
        mode: ``error`` / ``warn`` / ``ignore``。

    Returns:
        不一致时的明细 ``{"declared": [H, W], "actual": [H, W] | None}``；一致或
        ``ignore`` 返回 None。

    Raises:
        AnnotationError: ``mode == "error"`` 且尺寸不一致或图片实际尺寸不可读。
    """
    if declared is None or mode == "ignore":
        return None
    declared_h, declared_w = int(declared[0]), int(declared[1])
    actual = _read_image_size(image_path)
    if actual is not None and actual == (declared_h, declared_w):
        return None
    mismatch: dict[str, list[int] | None] = {
        "declared": [declared_h, declared_w],
        "actual": [int(actual[0]), int(actual[1])] if actual is not None else None,
    }
    if mode == "error":
        if actual is None:
            actual_text = "无法读取"
        else:
            actual_text = f"{int(actual[1])}×{int(actual[0])}"
        raise AnnotationError(
            f"labelme JSON 声明尺寸与图片实际尺寸不一致: {json_path}"
            f"（JSON 声明 {declared_w}×{declared_h}，图片实际 {actual_text}；"
            f"图片 {image_path}）",
            hint="标注坐标按 JSON 的 imageWidth/imageHeight 解释，不一致会让框/掩码整体错位；"
            "请用 labelme 重新打开该图片并保存 JSON（或修正 imageWidth/imageHeight、重新导出标注），"
            "并确认图片未被替换或缩放；如确需暂时放行，可把 parse.labelme.image_size_check 设为 "
            "warn（汇总告警并记录 meta）或 ignore（不校验）",
        )
    return mismatch


def _image_size_mismatch_message(mismatches: Sequence[tuple[str, dict[str, Any]]]) -> str:
    """构造「JSON 声明尺寸与图片实际尺寸不一致」聚合告警消息（最多列 5 个示例）。"""
    previews: list[str] = []
    for rel_path, info in list(mismatches)[:5]:
        declared = info.get("declared")
        actual = info.get("actual")
        declared_text = f"{declared[1]}×{declared[0]}" if declared else "未知"
        actual_text = f"{actual[1]}×{actual[0]}" if actual else "无法读取"
        previews.append(f"{rel_path}（JSON 声明 {declared_text}，实际 {actual_text}）")
    suffix = "；其余省略" if len(mismatches) > 5 else ""
    return (
        f"{len(mismatches)} 个样本的 labelme JSON 声明尺寸与图片实际尺寸不一致"
        "（坐标将整体错位；已按 parse.labelme.image_size_check=warn 放行，"
        "明细见 SampleRef.meta['image_size_mismatch']）：" + "；".join(previews) + suffix
    )


def _allowed_shape_types(spec: DVXDatasetSpec) -> tuple[str, ...]:
    """按 ``data_type`` 过滤 ``parse.labelme.shape_types``，得到保留的形状类型。"""
    if spec.data_type not in ("detection", "segmentation"):
        raise DatasetSpecError(
            f"labelme 布局只服务 detection / segmentation（当前 data_type={spec.data_type!r}）",
            hint="分类请改用 layout: folder_per_class",
        )
    shape_types = spec.parse.labelme_shape_types
    allowed = tuple(shape for shape, target in shape_types.items() if target == spec.data_type)
    if not allowed:
        raise DatasetSpecError(
            f"parse.labelme.shape_types 中没有属于 {spec.data_type!r} 的形状",
            hint="请检查 shape_types，例如 {rectangle: detection, polygon: segmentation}",
        )
    return allowed
