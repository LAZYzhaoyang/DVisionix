# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: labelme 标注（.json）解析原语（v2 来源适配复用；旧目录扫描已退出）。
"""labelme 标注（``.json``）解析原语（契约 P1-6）。

一个 labelme 样本 = 一张图片 + 与它**同目录同名**的 ``<stem>.json``::

    <root>/any/nested/dir/<stem>.jpg
    <root>/any/nested/dir/<stem>.json

本模块保留单文件公开原语 :func:`parse_labelme_file` 及其内部解析器；v2 来源适配
（``dvisionix.data.spec.v2.sources``）复用内部解析器读取目录、校验尺寸并生成规范
记录。旧 v1 目录扫描读者（``scan_labelme``）与 ``SampleRef`` 扫描投影已退出，目录级
读取统一走公开入口 ``load_spec`` / ``DVXDataset`` / ``build_v2_dataset``。

解析规则（在 v2 来源选项 ``source.labelme.*`` 下生效）：

- ``rectangle`` → ``[x1, y1, x2, y2]``，取所有顶点的 min/max（兼容旋转矩形给出的 4 点）；
- ``polygon`` → ``(P, 2)`` ``float32`` 顶点数组，交由
  :func:`dvisionix.data.parsers.rasterize.polygons_to_mask` 栅格化；
  顶点少于 3 个的多边形无法栅格化，计入跳过的形状数；
- 形状类型必须显式声明（``source.labelme.shape_types``，检测仅 ``rectangle``，
  语义分割仅 ``polygon``）；其余形状跳过并计入 ``skipped_shapes``；
- ``ignore_labels`` 中的 label 直接丢弃（不计入跳过数，属于"明确忽略"）；
- ``void_labels`` 中的 label（默认只有 ``__ignore__``，``BUG-014``）**不丢弃**：其
  ``polygon`` 顶点记录为 void 多边形，由 v2 视图以 ``semantics.ignore_index``
  栅格化覆盖类别掩码；void 标签不做类别映射，也不参与未知标签检查。
  ``void_labels`` 优先于 ``ignore_labels``。该逻辑仅对 semantic segmentation 生效，
  detection 行为不变；
- 未登记的 label → ``AnnotationError``，消息列出最多 5 个未知标签样例；
- JSON 的 ``imageWidth`` / ``imageHeight`` 用于标注坐标空间；缺失时由真实图片尺寸
  兜底并告警。v2 规范记录的媒体尺寸始终可验证（``SampleRef.image_size`` 总是
  ``(H, W)``）；尺寸一致性校验由 ``source.labelme.image_size_check`` 控制
  （``error`` 默认 / ``warn`` / ``ignore``，``BUG-052``），不一致样本在 warn 下记账；
- ``imageData`` 非空时由 ``source.labelme.image_data`` 决定容忍并记账（``ignore``）
  或直接报错（``error``）；
- 自动标注伪标签：形状可带置信度字段（``source.labelme.pred_score_field``，
  默认 ``pred_score``）；配置 ``source.labelme.pred_score_min`` 后，低于阈值的形状
  整条丢弃（矩形与多边形一致处理）。不带该字段的形状视为人工标注、始终保留；
  计数写入规范记录的解析诊断，供体检审计（默认不配置阈值时全部保留，``BUG-012``）；
- 缺少同名 ``.json`` 的图片在 v2 **目录读取**时跳过并汇总告警；``"shapes": []``
  的 JSON 仍作为**负样本**保留；
- JSON 语法错误、图片扩展名冲突、标注结构非法都抛 ``AnnotationError``；
- 隐藏目录与隐藏文件（``.`` 开头）跳过；图片扩展名按 ``source.image_ext`` 小写比较。

注意：跳过缺 JSON 只发生在 v2 目录读取里；单文件 API :func:`parse_labelme_file` 由
调用方显式给出 JSON 路径，文件缺失仍抛 ``AnnotationError``。

目录读取请用公开入口::

    from dvisionix.data import DVXDataset
    from dvisionix.data.spec import load_spec

    spec = load_spec("path/to/dvx_dataset.yaml")
    dataset = DVXDataset(spec, split="train")

单个 JSON 的低层解析可使用 :func:`parse_labelme_file`（不负责目录遍历、媒体哈希、
分组或切分）。
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from dvisionix.data.spec.classes import ClassTable
from dvisionix.errors import AnnotationError

__all__ = ["parse_labelme_file"]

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
            每个 ``(P, 2)`` ``float32``；由 v2 来源适配写入公开视图的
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
            形状整条丢弃（``BUG-012``）。注意本函数只返回跳过计数、不返回伪标签统计；
            目录读取的审计数字记录在 v2 规范诊断/公开视图的 ``SampleRef.meta`` 中。

    Returns:
        四元组 ``(多边形列表, 多边形类别 id 列表, 矩形框类别 id 列表, 跳过的形状数)``：

        - 多边形列表：每个元素 ``(P, 2)`` ``float32``；
        - 多边形类别 id 列表：与多边形列表等长；
        - 矩形框类别 id 列表：与矩形框等长（**只有 id**；框坐标由 v2 来源适配写入
          规范记录的 ``BoxAnnotation``，公开视图见 ``SampleRef.boxes``）；
        - 跳过的形状数：形状类型不匹配或退化（如顶点不足）的形状数；低于
          ``pred_score_min`` 被丢弃的伪标签**不计入**跳过数（单独记账）。

        void 多边形（``source.labelme.void_labels``，``BUG-014``）**不**出现在返回值中：
        它没有类别 id，v2 目录读取会把它保存在 ``SampleRef.ignore_segments``。
        本函数默认把 ``ignore_labels`` 中的标签全部丢弃，保持既有公开签名与行为。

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
