# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 公开规格入口（唯一读取路径；旧 v1 schema/reader 已退出）。
"""Public DVX v2 spec loader (the single supported format).

Only ``version: 2`` is accepted.  v1 specs, missing versions, mixed legacy keys
and v2s without the approved top-level structure are rejected with
``DatasetSpecError``; there is no v1 reader, dispatch, fallback or migration
path (ADR-0018).  The implementation lives in :mod:`dvisionix.data.spec.v2`.
"""

from __future__ import annotations

import os

from .v2.schema import V2DatasetSpec, load_v2_spec

__all__ = ["DVXDatasetSpec", "V2DatasetSpec", "load_spec"]

#: Retained public type name for the v2 spec object (alias of ``V2DatasetSpec``;
#: it is not the retired v1 schema class and has no v1 fields).
DVXDatasetSpec = V2DatasetSpec


def load_spec(path: "str | os.PathLike[str]") -> V2DatasetSpec:
    """Load and validate a ``version: 2`` DVX spec.

    Args:
        path: Spec file path.

    Returns:
        Validated :class:`V2DatasetSpec`.

    Raises:
        DatasetSpecError: Missing/non-v2 version, v1/mixed legacy keys, unknown
            fields or any schema/path violation with a hint.
    """
    return load_v2_spec(path)
