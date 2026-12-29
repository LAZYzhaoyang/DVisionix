# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 规格包公共出口（唯一读取路径；无 v1 reader/SplitResult 兼容）。
"""DVX v2 data specification package.

Public surface:

- :func:`load_spec` - the only DVX spec loader (``version: 2``; v1 rejected);
- :class:`V2DatasetSpec` (alias :class:`DVXDatasetSpec`) - validated spec value object;
- :class:`ClassTable` / :class:`SampleRef` - preserved public primitives/types;
- :func:`build_v2_dataset` / :func:`audit_v2_dataset` - canonical read-only view/audit;
- :func:`generate_partition_manifest` / :class:`PartitionManifest` -
  fingerprinted v2 split results for ``DVXDataset(split_result=...)`` and conversion;
- :func:`convert_v2_dataset` - reference/copy writer (independent output).

The retired v1 reader/``SplitResult``/index-based split API are intentionally
not exported.  ``SampleRef`` remains a public reference projection for
``DVXDataset.refs`` (ADR-0018).
"""

from .classes import ClassTable
from .refs import SampleRef
from .schema import DVXDatasetSpec, V2DatasetSpec, load_spec
from .v2.dataset import V2Dataset, audit_v2_dataset, build_v2_dataset
from .v2.splits import IsolationPolicy, PartitionManifest, generate_partition_manifest
from .v2.writer import ConversionResult, convert_v2_dataset

__all__ = [
    "ClassTable",
    "ConversionResult",
    "DVXDatasetSpec",
    "IsolationPolicy",
    "PartitionManifest",
    "SampleRef",
    "V2Dataset",
    "V2DatasetSpec",
    "audit_v2_dataset",
    "build_v2_dataset",
    "convert_v2_dataset",
    "generate_partition_manifest",
    "load_spec",
]
