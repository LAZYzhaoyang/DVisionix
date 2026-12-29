# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-D v2训练视图（只读样本字段 / collate / 训练装配属性；不接公开入口）。
"""Torch training view for DVX v2 (presentation layer only).

This view renders canonical v2 records into the existing sample-training
fields (``image`` / ``label`` / ``task`` / ``boxes`` / ``labels`` / ``mask``)
and exposes the read-only attributes consumed by the existing training
assembly and task/data contract checks.  The public
:class:`dvisionix.data.DVXDataset` is a thin subclass of this view; the v1
reader/``SplitResult`` were retired in the single v2 switch (ADR-0018).

Reuse is deliberate: image loading and transform execution come from
``BaseDataset``, collate from ``dvisionix.data.collate``, and mask rasterization
from the public ``polygons_to_mask`` primitive (same order/void semantics as
the legacy reader).
"""

from __future__ import annotations

import copy
import os
import warnings
from typing import Any, Optional

import numpy as np

from dvisionix.data.base import BaseDataset
from dvisionix.data.collate import detection_collate, segmentation_collate
from dvisionix.data.parsers.rasterize import polygons_to_mask
from dvisionix.data.spec.refs import SampleRef
from dvisionix.errors import DatasetError, DatasetSpecError, SplitError

from .dataset import (
    V2Dataset,
    _build_dataset_with_supplied_manifest,
    build_v2_dataset,
)
from .records import BoxAnnotation, CanonicalRecord, PolygonAnnotation
from .schema import V2DatasetSpec, infer_data_type, load_v2_spec, resolve_media_path
from .splits import PartitionManifest

__all__ = ["V2DatasetView", "open_v2_dataset"]

#: void 多边形栅格化哨兵值（与旧 DVXDataset 的 void 覆盖语义一致）
_VOID_FILL = 1
_VOID_CANVAS_BACKGROUND = -1


def _default_collate(data_type: Optional[str]) -> Any:
    if data_type == "detection":
        return detection_collate
    if data_type == "segmentation":
        return segmentation_collate
    return None


def _require_label(record: CanonicalRecord) -> int:
    if record.class_id is None:
        raise DatasetError(
            f"样本缺少分类标签: {record.sample_id}",
            hint="分类/多任务记录必须带任务内 class 标签；检查来源适配器与 semantics.annotations",
        )
    return int(record.class_id)


class V2DatasetView(BaseDataset):
    """Read-only ``torch.utils.data.Dataset`` over a v2 split.

    Args:
        spec: A loaded :class:`V2Dataset`, a :class:`V2DatasetSpec`, or a v2
            spec path.
        split: Split name (``train`` / ``val`` / ``test`` or any declared one).
        transforms: Transform pipeline/callable, identical to the legacy view.
        task: Multi-task only; filter the split to one routed task.
        split_result: Optional fingerprint-bound v2 :class:`PartitionManifest`
            (no split recomputation; source/partition fingerprints, ID
            completeness and isolation are verified).  v1 ``SplitResult``,
            bare mappings and index lists are rejected explicitly.
    """

    def __init__(
        self,
        spec: "V2Dataset | V2DatasetSpec | str | os.PathLike[str]",
        split: str = "train",
        transforms: Any | None = None,
        task: str | None = None,
        split_result: Optional[PartitionManifest] = None,
    ) -> None:
        if isinstance(spec, V2Dataset):
            loaded_spec = spec.spec
            dataset = (
                spec
                if split_result is None
                else _build_dataset_with_supplied_manifest(loaded_spec, split_result)
            )
        elif isinstance(spec, V2DatasetSpec):
            loaded_spec = spec
            dataset = (
                build_v2_dataset(loaded_spec)
                if split_result is None
                else _build_dataset_with_supplied_manifest(loaded_spec, split_result)
            )
        elif isinstance(spec, (str, os.PathLike)):
            loaded_spec = load_v2_spec(os.fspath(spec))
            dataset = (
                build_v2_dataset(loaded_spec)
                if split_result is None
                else _build_dataset_with_supplied_manifest(loaded_spec, split_result)
            )
        else:
            raise DatasetSpecError(
                f"spec 必须是 v2 spec 路径、V2DatasetSpec 或 V2Dataset"
                f"（当前为 {type(spec).__name__}）",
                hint="例如 V2DatasetView('dvx_dataset.yaml', split='train')",
            )
        if not isinstance(split, str) or not split.strip():
            raise SplitError(
                f"split 必须是非空字符串（当前为 {split!r}）",
                hint="例如 split='train' / 'val'",
            )
        data_type = infer_data_type(dataset.spec.annotations, dataset.spec.tasks)
        self._dataset = dataset
        self._spec = loaded_spec
        self._split_manifest = dataset.split_manifest
        self._data_type = data_type
        self._split = split
        self._task = task
        if task is not None:
            if data_type != "multi_task_classification":
                raise DatasetSpecError(
                    f"task 参数仅 multi_task_classification 可用（当前语义={data_type!r}）",
                    hint="单标签 / 检测 / 分割数据集请传 task=None",
                )
            names = [item.name for item in dataset.spec.tasks]
            if task not in names:
                raise DatasetSpecError(
                    f"未知任务: {task!r}",
                    hint=f"可选任务: {names}",
                )
        if split not in dataset.splits:
            raise SplitError(
                f"切分结果中没有 split {split!r}",
                hint=f"可用切分: {list(dataset.splits)}；检查 v2 spec 的 splits",
            )
        by_id = {record.sample_id: record for record in dataset.records}
        records = [by_id[sample_id] for sample_id in dataset.splits[split]]
        if task is not None:
            records = [record for record in records if record.task == task]
            if not records:
                warnings.warn(
                    f"split {split!r} 中任务 {task!r} 没有样本：数据集为空",
                    UserWarning,
                    stacklevel=2,
                )
        self._records = tuple(records)
        samples = [self._sample_stub(record) for record in records]
        super().__init__(
            samples,
            transforms=transforms,
            collate_fn=_default_collate(data_type),
        )
        self.task_type = data_type or ""

    # ------------------------------------------------------------------
    # Read-only attributes expected by existing training assembly/contracts
    # ------------------------------------------------------------------

    @property
    def canonical(self) -> V2Dataset:
        """The full canonical v2 dataset this view was built from."""
        return self._dataset

    @property
    def spec(self) -> V2DatasetSpec:
        return self._spec

    @property
    def split(self) -> str:
        return self._split

    @property
    def data_type(self) -> Optional[str]:
        return self._data_type

    @property
    def classes(self) -> Optional[list[str]]:
        if self._data_type == "multi_task_classification":
            return None
        return list(self._spec.classes) if self._spec.classes else None

    @property
    def num_classes(self) -> Optional[int]:
        names = self.classes
        return len(names) if names is not None else None

    @property
    def task_names(self) -> Optional[list[str]]:
        if self._data_type != "multi_task_classification":
            return None
        return [item.name for item in self._spec.tasks]

    @property
    def task_num_classes(self) -> Optional[dict[str, int]]:
        if self._data_type != "multi_task_classification":
            return None
        return {item.name: len(item.classes) for item in self._spec.tasks}

    @property
    def ignore_index(self) -> int:
        return self._spec.ignore_index

    @property
    def records(self) -> tuple[CanonicalRecord, ...]:
        """Canonical records in this split (and optional task filter)."""
        return self._records

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return tuple(record.sample_id for record in self._records)

    @property
    def fingerprints(self):
        return self._dataset.fingerprints

    @property
    def split_result(self) -> Optional[PartitionManifest]:
        """Fingerprint-bound v2 partition manifest used by this view.

        Unlike the legacy ``SplitResult`` (indices/mode/stats), v2 exposes the
        canonical manifest (sample-ID membership, seed, isolate, source and
        partition fingerprints).  Use ``refs`` for the legacy index order.
        """
        return self._split_manifest

    @property
    def refs(self) -> list[SampleRef]:
        """Read-only projection of the current split refs (v1 field semantics).

        Same purpose/order/task filter as the legacy ``DVXDataset.refs``.
        Metadata mapping is documented in the task-18 parity report:

        - ``rel_path`` = canonical media URI (relative root, with extension);
        - ``image_path`` = resolved absolute media path;
        - ``task`` / ``label`` / ``boxes`` / ``labels`` / ``segments`` /
          ``segment_labels`` / ``ignore_segments`` follow the v1 SampleRef
          meaning for the actual v2 records;
        - ``image_size`` = verified coordinate-space ``(H, W)`` for every
          record (v1 folder left it None; additive);
        - ``meta`` = source-native metadata only (v1 parity: folder
          ``class_name``; LabelMe diagnostics).  User ``attributes`` are not
          copied in; converted JSONL sources have no native meta;
        - ``ann_path`` = sibling LabelMe JSON path for direct LabelMe sources;
          None for other/converted sources (annotations are inline).
        """
        return [self._reference_projection(record) for record in self._records]

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __getitem__(self, index: int) -> dict:
        record = self._records[index]
        sample = dict(self.samples[index])
        if self._data_type == "segmentation":
            sample["mask"] = self._rasterize(record)
        sample["image"] = self.load_image(sample)
        self._check_sample_keys(sample)
        if self.transforms is not None:
            sample = self.transforms(sample)
        return sample

    # ------------------------------------------------------------------
    # Sample assembly
    # ------------------------------------------------------------------

    def _media_path(self, record: CanonicalRecord) -> str:
        return str(resolve_media_path(self._spec.root_path, record.media.uri))

    def _reference_projection(self, record: CanonicalRecord) -> SampleRef:
        """Project one v2 record onto the existing public ``SampleRef`` shape."""
        image_path = self._media_path(record)
        boxes = labels = segments = segment_labels = ignore_segments = None
        if self._data_type == "detection":
            box_items = [
                item for item in (record.annotations or ()) if isinstance(item, BoxAnnotation)
            ]
            boxes = np.asarray([item.xyxy for item in box_items], dtype=np.float32).reshape(-1, 4)
            labels = np.asarray([item.class_id for item in box_items], dtype=np.int64)
        elif self._data_type == "segmentation":
            polygon_items = [
                item for item in (record.annotations or ()) if isinstance(item, PolygonAnnotation)
            ]
            class_polygons = [item for item in polygon_items if not item.ignore]
            ignore_polygons = [item for item in polygon_items if item.ignore]
            segments = [np.asarray(item.points, dtype=np.float32) for item in class_polygons]
            segment_labels = np.asarray(
                [int(item.class_id) for item in class_polygons if item.class_id is not None],
                dtype=np.int64,
            )
            ignore_segments = (
                [np.asarray(item.points, dtype=np.float32) for item in ignore_polygons]
                if ignore_polygons
                else None
            )
        ann_path = None
        if self._spec.source.format == "labelme":
            ann_path = os.path.splitext(image_path)[0] + ".json"
        native_meta = self._dataset.native_meta.get(record.sample_id, {})
        return SampleRef(
            image_path=image_path,
            rel_path=record.media.uri,
            task=record.task,
            label=record.class_id,
            boxes=boxes,
            labels=labels,
            segments=segments,
            segment_labels=segment_labels,
            ann_path=ann_path,
            image_size=(int(record.media.height), int(record.media.width)),
            meta=copy.deepcopy(dict(native_meta)),
            ignore_segments=ignore_segments,
        )

    def _sample_stub(self, record: CanonicalRecord) -> dict[str, Any]:
        sample: dict[str, Any] = {"image": self._media_path(record)}
        if self._data_type == "classification":
            sample["label"] = _require_label(record)
        elif self._data_type == "multi_task_classification":
            if not isinstance(record.task, str) or not record.task:
                raise DatasetError(
                    f"多任务样本缺少 task 字段: {record.sample_id}",
                    hint="多任务记录必须带 task；检查来源路由与 tasks 声明",
                )
            sample["label"] = _require_label(record)
            sample["task"] = record.task
        elif self._data_type == "detection":
            boxes = [item for item in (record.annotations or ()) if isinstance(item, BoxAnnotation)]
            if boxes:
                sample["boxes"] = np.asarray(
                    [item.xyxy for item in boxes], dtype=np.float32
                ).reshape(-1, 4)
                sample["labels"] = np.asarray([item.class_id for item in boxes], dtype=np.int64)
            else:
                sample["boxes"] = np.zeros((0, 4), dtype=np.float32)
                sample["labels"] = np.zeros((0,), dtype=np.int64)
        elif self._data_type == "segmentation":
            # mask is rasterized in __getitem__ (not resident for the split)
            pass
        return sample

    def _rasterize(self, record: CanonicalRecord) -> np.ndarray:
        polygons = [item for item in (record.annotations or ())]
        class_polygons = [
            item for item in polygons if isinstance(item, PolygonAnnotation) and not item.ignore
        ]
        ignore_polygons = [
            item for item in polygons if isinstance(item, PolygonAnnotation) and item.ignore
        ]
        height, width = int(record.media.height), int(record.media.width)
        mask = polygons_to_mask(
            [np.asarray(item.points, dtype=np.float64) for item in class_polygons],
            [int(item.class_id) for item in class_polygons if item.class_id is not None],
            height,
            width,
            background=0,
        )
        if ignore_polygons:
            ignore_labels = np.full((len(ignore_polygons),), _VOID_FILL, dtype=np.int64)
            void_canvas = polygons_to_mask(
                [np.asarray(item.points, dtype=np.float64) for item in ignore_polygons],
                ignore_labels,
                height,
                width,
                background=_VOID_CANVAS_BACKGROUND,
            )
            mask[void_canvas == _VOID_FILL] = self._spec.ignore_index
        return mask


def open_v2_dataset(
    spec: "V2Dataset | V2DatasetSpec | str | os.PathLike[str]",
    *,
    split: str = "train",
    transforms: Any | None = None,
    task: str | None = None,
) -> V2DatasetView:
    """Open the v2 training view for one split."""
    return V2DatasetView(spec, split=split, transforms=transforms, task=task)
