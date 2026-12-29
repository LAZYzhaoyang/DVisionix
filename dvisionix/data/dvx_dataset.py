# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 数据集公开入口（唯一读取路径；旧 v1 reader/下标 SplitResult 已退出）。
"""Public DVX dataset (single v2 reader; contract C-DATA-11).

``DVXDataset`` is the public training view over a ``version: 2`` DVX spec.  It
is implemented by :class:`dvisionix.data.spec.v2.view.V2DatasetView` and keeps
the C-DATA-11 read-only surface:

- ``spec`` (v2 spec), ``split``, ``data_type`` (derived from semantics),
  ``classes``, ``num_classes``, ``task_names``, ``task_num_classes``,
  ``ignore_index``, ``task_type``;
- ``refs`` (fresh ``SampleRef`` projection for the current split/task) and
  ``split_result`` (fingerprint-bound :class:`PartitionManifest`);
- sample fields ``image`` (numpy), ``label`` / ``task`` / ``boxes`` /
  ``labels`` / ``mask`` as documented in C-DATA-06;
- ``split_result=`` accepts only a new fingerprint-bound ``PartitionManifest``
  (v2 split result).  v1 ``SplitResult``, bare split mappings and index lists
  are rejected; the given result is validated (source/partition fingerprints,
  complete unique IDs, isolation) and never recomputed.

v1 specs are rejected by the single v2 loader; there is no v1 reader, dispatch,
fallback or migration path (ADR-0018).  Original media/annotation files are
never written; masks are rasterized on demand and void polygons use
``spec.ignore_index`` (later-write wins, void priority).
"""

from __future__ import annotations

from typing import Any

from .spec.v2.view import V2DatasetView

__all__ = ["DVXDataset"]


class DVXDataset(V2DatasetView):
    """Public v2 DVX dataset view (see module docstring and C-DATA-11)."""

    def __init__(
        self,
        spec: "Any",
        split: str = "train",
        transforms: Any | None = None,
        task: str | None = None,
        split_result: Any | None = None,
    ) -> None:
        super().__init__(
            spec,
            split=split,
            transforms=transforms,
            task=task,
            split_result=split_result,
        )
