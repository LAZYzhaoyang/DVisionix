# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R R1 精确检索共享 Pipeline（提取/比对/精确索引/查询 + 权重/预处理 provenance）。
"""Shared retrieval pipeline for Python and CLI.

Public functions (only these four are re-exported by ``dvisionix.retrieval``):

- :func:`extract_embeddings`
- :func:`compare_embeddings`
- :func:`build_index`
- :func:`query_index`

All artifacts are versioned plain JSON.  Model weights are bound conservatively
by a SHA-256 over every parameter/buffer (including the optional training head);
feature space, embedding dimension, cosine/L2 rules and the complete preprocessing
descriptor/fingerprint are bound as well.  Index/query loading never authorizes
plugins and never loads model weights or checkpoints.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..config import Config
from ..data import DVXDataset
from ..data.spec.v2 import build_v2_dataset
from ..errors import CheckpointError, ConfigError
from ..inference.preprocess import _load_image
from ..models import build_model
from ..training.checkpoint import strip_wrapper_prefixes
from ..training.tasks.retrieval import (
    _cosine_similarity,
    _embed_view_records,
    _retrieval_options,
    _RetrievalImageTransform,
    _unwrap_model,
)

__all__ = [  # public surface is re-exported by dvisionix.retrieval.__init__
    "build_index",
    "compare_embeddings",
    "extract_embeddings",
    "query_index",
]

_PROVENANCE_REQUIRED = (
    "entry",
    "feature_space",
    "embedding_dim",
    "similarity",
    "normalization",
    "model_type",
    "model_id",
    "model_structure_sha256",
    "model_weights_sha256",
    "model_weights_scope",
    "preprocessing",
)
_PROVENANCE_COMPARE_FIELDS = (
    "entry",
    "feature_space",
    "embedding_dim",
    "similarity",
    "normalization",
    "model_type",
    "model_id",
    "model_structure_sha256",
    "model_weights_sha256",
    "model_weights_scope",
)


def _canonical_hash(payload: Any) -> str:
    text = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    if tensor.numel() == 0:
        return b""
    clone = tensor.detach().to("cpu").contiguous().clone()
    size = clone.numel() * clone.element_size()
    return bytes(clone.untyped_storage())[:size]


def _model_weight_provenance(model: Any) -> Dict[str, Any]:
    module = _unwrap_model(model)
    state = module.state_dict()
    structure: List[Any] = []
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        if not isinstance(value, torch.Tensor):
            raise ConfigError(
                f"模型 state_dict[{key!r}] 不是张量，无法计算实际权重指纹",
                hint="retrieval 导出/索引只接受张量参数与缓冲",
            )
        structure.append([str(key), list(value.shape), str(value.dtype)])
        raw = _tensor_bytes(value)
        digest.update(str(key).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tuple(value.shape)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(b"\0")
        digest.update(raw)
        digest.update(b"\0")
    structure_hash = _canonical_hash(
        {"model_type": type(module).__name__, "state_dict_spec": structure}
    )
    weights_sha = digest.hexdigest()
    model_type = type(module).__name__
    return {
        "model_type": model_type,
        "model_id": f"{model_type}:{weights_sha}",
        "model_structure_sha256": structure_hash,
        "model_weights_sha256": weights_sha,
        "model_weights_scope": (
            "all_parameters_and_buffers_sha256_conservative_including_training_head"
        ),
        "training_head_included_in_weight_fingerprint": True,
    }


def _build_retrieval_provenance(
    cfg: Any, model: Any, *, preprocessing: Optional[Mapping[str, Any]] = None
) -> Dict[str, Any]:
    options = _retrieval_options(cfg, require_supervised=False)
    selected_preprocessing = copy.deepcopy(options["preprocessing"])
    if preprocessing is not None:
        expected = selected_preprocessing
        if preprocessing.get("fingerprint") != expected.get("fingerprint") or preprocessing.get(
            "descriptor"
        ) != expected.get("descriptor"):
            raise ConfigError(
                "检索评估上下文中的预处理描述/指纹与当前配置不一致",
                hint="同一特征空间必须由同一配置生成；不得混用两套预处理",
            )
    module = _unwrap_model(model)
    embedding_dim = getattr(module, "embedding_dim", None)
    if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim < 1:
        raise ConfigError(
            "retrieval 模型未暴露有效 embedding_dim，无法建立特征空间 provenance",
            hint="model.type 必须是 embedding_model",
        )
    provenance: Dict[str, Any] = {
        "schema_version": 1,
        "entry": "embed",
        "feature_space": options["feature_space"],
        "embedding_dim": int(embedding_dim),
        "similarity": options["similarity"],
        "normalization": "l2",
        "preprocessing": selected_preprocessing,
    }
    provenance.update(_model_weight_provenance(module))
    return provenance


def _validate_retrieval_export_config(cfg: Any) -> Dict[str, Any]:
    """Validate the approved built-in retrieval embed export plan before model IO."""
    if not isinstance(cfg, Config):
        raise ConfigError("retrieval 导出需要 Config 对象")
    raw = cfg.to_dict()
    export_cfg = raw.get("export")
    if not isinstance(export_cfg, Mapping):
        raise ConfigError(
            "retrieval 导出必须在配置中声明 export.entry: embed",
            hint="例如 export: {entry: embed}",
        )
    unknown = sorted(key for key in export_cfg if key != "entry")
    if unknown:
        raise ConfigError(
            f"retrieval 导出 export 段不支持键: {unknown}",
            hint="固定 embed 入口只接受 export.entry: embed",
        )
    if export_cfg.get("entry") != "embed":
        raise ConfigError(
            f"retrieval 导出只支持 export.entry: embed（当前 {export_cfg.get('entry')!r}）"
        )
    options = _retrieval_options(cfg, require_supervised=False)
    return options


def _validate_provenance(provenance: Any, *, context: str) -> Dict[str, Any]:
    if not isinstance(provenance, Mapping):
        raise ConfigError(f"{context} 缺少 provenance 映射")
    required = list(_PROVENANCE_REQUIRED)
    missing = [key for key in required if key not in provenance]
    if missing:
        raise ConfigError(
            f"{context} provenance 缺少字段: {missing}",
            hint="使用 dvisionix.retrieval.extract_embeddings 生成的结构化产物",
        )
    result = copy.deepcopy(dict(provenance))
    if result.get("schema_version") != 1:
        raise ConfigError(
            f"{context} provenance schema_version 不受支持: {result.get('schema_version')!r}"
        )
    if result.get("entry") != "embed":
        raise ConfigError(
            f"{context} provenance entry 必须为 'embed'（当前 {result.get('entry')!r}）"
        )
    if not isinstance(result.get("feature_space"), str) or not result["feature_space"].strip():
        raise ConfigError(f"{context} provenance feature_space 必须是非空字符串")
    dim = result.get("embedding_dim")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ConfigError(f"{context} provenance embedding_dim 必须是正整数")
    if result.get("similarity") != "cosine" or result.get("normalization") != "l2":
        raise ConfigError(
            f"{context} 只支持 cosine + L2 特征空间（当前 similarity={result.get('similarity')!r}, "
            f"normalization={result.get('normalization')!r}）"
        )
    preprocessing = result.get("preprocessing")
    if (
        not isinstance(preprocessing, Mapping)
        or not isinstance(preprocessing.get("descriptor"), Mapping)
        or not isinstance(preprocessing.get("fingerprint"), str)
        or not preprocessing["fingerprint"]
    ):
        raise ConfigError(f"{context} provenance preprocessing 缺少 descriptor/fingerprint")
    for key in (
        "model_type",
        "model_id",
        "model_structure_sha256",
        "model_weights_sha256",
        "model_weights_scope",
    ):
        if not isinstance(result.get(key), str) or not result[key]:
            raise ConfigError(f"{context} provenance.{key} 必须是非空字符串")
    return result


def _provenance_mismatches(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> List[Dict[str, Any]]:
    mismatches: List[Dict[str, Any]] = []
    for key in _PROVENANCE_COMPARE_FIELDS:
        if left.get(key) != right.get(key):
            mismatches.append({"field": key, "left": left.get(key), "right": right.get(key)})
    left_pre = left.get("preprocessing") or {}
    right_pre = right.get("preprocessing") or {}
    if left_pre.get("fingerprint") != right_pre.get("fingerprint"):
        mismatches.append(
            {
                "field": "preprocessing.fingerprint",
                "left": left_pre.get("fingerprint"),
                "right": right_pre.get("fingerprint"),
            }
        )
    if left_pre.get("descriptor") != right_pre.get("descriptor"):
        mismatches.append(
            {
                "field": "preprocessing.descriptor",
                "left": left_pre.get("descriptor"),
                "right": right_pre.get("descriptor"),
            }
        )
    return mismatches


def _ensure_compatible_provenance(
    index_provenance: Mapping[str, Any],
    query_provenance: Optional[Mapping[str, Any]],
    *,
    context: str,
) -> None:
    if query_provenance is None:
        return
    mismatches = _provenance_mismatches(index_provenance, query_provenance)
    if mismatches:
        fields = ", ".join(item["field"] for item in mismatches)
        raise ConfigError(
            f"{context} 特征空间/权重/预处理不兼容: {fields}",
            hint="仅同一模型权重、特征空间与完整预处理指纹的向量可共用索引；" "同维度不等于兼容",
        )


def _load_json_file(path: Any, *, what: str) -> Any:
    try:
        with open(os.fspath(path), "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"{what}文件不存在: {path}") from exc
    except OSError as exc:
        raise ConfigError(f"{what}文件无法读取: {path}（{exc}）") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{what}不是合法 JSON: {path}（{exc.msg}，第 {exc.lineno} 行）") from exc


def _load_config(config: Any, cfg_options: Optional[Sequence[str]]) -> Config:
    if isinstance(config, Config):
        cfg = Config(config.to_dict())
    elif isinstance(config, (str, os.PathLike)):
        try:
            cfg = Config.from_yaml(os.fspath(config))
        except FileNotFoundError as exc:
            raise ConfigError(f"配置文件不存在: {config}") from exc
    elif isinstance(config, Mapping):
        cfg = Config(copy.deepcopy(dict(config)))
    else:
        raise ConfigError(f"config 必须是 YAML 路径、Config 或映射（当前 {type(config).__name__}）")
    raw = cfg.to_dict()
    if "training" not in raw or raw.get("training") is None:
        raw["training"] = {}
        cfg = Config(raw)
    if cfg_options:
        cfg.update_from_cli(list(cfg_options))
    try:
        cfg.validate_schema("retrieval", allowed_task_types=("retrieval",))
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return cfg


def _load_model(
    cfg: Config,
    *,
    checkpoint: Optional[str],
    trusted: bool,
    device: str,
) -> Any:
    model = build_model(cfg.model.to_dict())
    if checkpoint is not None:
        if not os.path.isfile(os.fspath(checkpoint)):
            raise CheckpointError(
                f"checkpoint 不存在: {checkpoint}",
                hint="提供训练保存的纯 state_dict 或完整 Trainer checkpoint",
            )
        try:
            loaded = torch.load(os.fspath(checkpoint), map_location="cpu", weights_only=not trusted)
        except Exception as exc:  # noqa: BLE001
            if trusted:
                raise CheckpointError(
                    f"无法加载 checkpoint: {checkpoint}（{type(exc).__name__}: {exc}）",
                    hint="确认文件为 torch.save 产物且未损坏",
                ) from exc
            raise CheckpointError(
                f"以安全模式（weights_only=True）加载 checkpoint 失败: {checkpoint}"
                f"（{type(exc).__name__}: {exc}）",
                hint="完整 Trainer checkpoint 携带非张量状态，确认来源可信后显式传入 trusted=True；"
                "纯 model state_dict 可直接安全加载",
            ) from exc
        if not isinstance(loaded, dict):
            raise CheckpointError(
                f"checkpoint 内容不是字典: {checkpoint}（{type(loaded).__name__}）"
            )
        state = loaded.get("model_state_dict", loaded)
        if not isinstance(state, dict) or not all(
            isinstance(value, torch.Tensor) for value in state.values()
        ):
            raise CheckpointError(
                f"checkpoint 的模型权重不是纯 state_dict: {checkpoint}",
                hint="使用纯 state_dict 或完整 Trainer checkpoint（完整状态需 trusted=True）",
            )
        state = strip_wrapper_prefixes(state)
        try:
            model.load_state_dict(state, strict=True)
        except Exception as exc:  # noqa: BLE001
            raise CheckpointError(
                f"checkpoint 与模型结构不匹配: {checkpoint}（{type(exc).__name__}: {exc}）",
                hint="确认 config 的 model 段与训练时一致",
            ) from exc
    if not hasattr(model, "embed"):
        raise ConfigError(
            "retrieval 提取需要支持 embed(image) 的 embedding_model",
            hint="model.type 必须是 embedding_model",
        )
    try:
        target_device = torch.device(device)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"非法 device: {device!r}") from exc
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise ConfigError("请求了 CUDA device，但当前环境没有可用 CUDA")
    model.to(target_device)
    model.eval()
    return model


def _is_sequence_of_numbers(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value)
    )


def _as_vector(value: Any, *, context: str) -> List[float]:
    if isinstance(value, torch.Tensor):
        value = value.detach().to("cpu").tolist()
    elif isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, Mapping):
        if "embedding" in value:
            value = value["embedding"]
        elif "vector" in value:
            value = value["vector"]
        else:
            raise ConfigError(f"{context} 映射缺少 embedding/vector")
    if not _is_sequence_of_numbers(value):
        raise ConfigError(f"{context} 必须是有限数值向量")
    vector = [float(item) for item in value]
    if not vector or not all(math.isfinite(item) for item in vector):
        raise ConfigError(f"{context} 向量为空或含非有限值")
    return vector


def _image_inputs(images: Any) -> List[Any]:
    if isinstance(images, (str, os.PathLike)):
        path = Path(os.fspath(images))
        if path.is_dir():
            allowed = {".jpg", ".jpeg", ".png", ".bmp"}
            return [
                str(item)
                for item in sorted(path.rglob("*"))
                if item.is_file() and item.suffix.lower() in allowed
            ]
        return [str(path)]
    if isinstance(images, (np.ndarray, torch.Tensor)) or hasattr(images, "save"):
        return [images]
    if isinstance(images, Sequence) and not isinstance(images, (str, bytes)):
        result: List[Any] = []
        for item in images:
            if isinstance(item, (str, os.PathLike)) and Path(os.fspath(item)).is_dir():
                result.extend(_image_inputs(item))
            else:
                result.append(item)
        return result
    raise ConfigError(f"images 必须是图像序列或路径（当前 {type(images).__name__}）")


def _sha256_file(path: Any) -> Optional[str]:
    if not isinstance(path, (str, os.PathLike)):
        return None
    file_path = Path(os.fspath(path))
    if not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_embeddings(
    config: Any,
    *,
    checkpoint: Optional[str] = None,
    split: Optional[str] = None,
    images: Any = None,
    sample_ids: Optional[Sequence[str]] = None,
    batch_size: int = 32,
    device: str = "cpu",
    trusted: bool = False,
    cfg_options: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Extract normalized embeddings from a v2 split or an explicit image set.

    Exactly one of ``split`` (V2 read-only split) or ``images`` (paths/arrays/PIL)
    must be provided.  Output is a versioned ``retrieval_embeddings`` JSON-ready
    mapping with full provenance.  Paths/time/batch size never enter the logical
    provenance/fingerprint used by indexes.
    """
    if (split is None) == (images is None):
        raise ConfigError(
            "extract_embeddings 必须且只能提供 split 或 images 之一",
            hint="split='test' 读取 v2 分区；images=[...] 提取显式图像",
        )
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ConfigError(f"batch_size 必须是正整数（当前 {batch_size!r}）")
    cfg = _load_config(config, cfg_options)
    options = _retrieval_options(cfg, require_supervised=False)
    model = _load_model(cfg, checkpoint=checkpoint, trusted=trusted, device=device)
    provenance = _build_retrieval_provenance(cfg, model, preprocessing=options["preprocessing"])
    data_cfg = options["data"]
    transform = _RetrievalImageTransform(data_cfg["image_size"], data_cfg["mean"], data_cfg["std"])

    if split is not None:
        if sample_ids is not None:
            raise ConfigError("split 模式不接受 sample_ids；样本 ID 来自 v2 canonical")
        if not isinstance(split, str) or not split.strip():
            raise ConfigError("split 必须是非空分区名")
        canonical = build_v2_dataset(data_cfg["spec"])
        if split not in canonical.splits:
            raise ConfigError(
                f"retrieval 数据没有 {split!r} 分区（已声明: {sorted(canonical.splits)}）"
            )
        if not canonical.splits[split]:
            raise ConfigError(f"retrieval 数据 {split!r} 分区为空，拒绝空提取")
        view = DVXDataset(canonical, split=split, transforms=transform)
        vectors = _embed_view_records(model, view, view.records, batch_size=batch_size)
        records: List[Dict[str, Any]] = []
        for record in view.records:
            identity = record.identity
            records.append(
                {
                    "sample_id": record.sample_id,
                    "embedding": list(vectors[record.sample_id]),
                    "identity": (
                        {"namespace": identity.namespace, "id": identity.id}
                        if identity is not None
                        else None
                    ),
                    "split": split,
                    "media_sha256": canonical.media_hashes.get(record.sample_id),
                }
            )
        source = {
            "kind": "v2_split",
            "split": split,
            "sample_count": len(records),
            "data_fingerprints": canonical.fingerprints.to_dict(),
        }
    else:
        inputs = _image_inputs(images)
        if not inputs:
            raise ConfigError("images 为空，无法提取向量")
        if sample_ids is not None:
            ids = [str(item) for item in sample_ids]
            if len(ids) != len(inputs) or any(not item for item in ids):
                raise ConfigError("sample_ids 必须与 images 一一对应且为非空字符串")
            if len(set(ids)) != len(ids):
                raise ConfigError("sample_ids 不能重复")
        else:
            ids = []
            for index, item in enumerate(inputs):
                if isinstance(item, (str, os.PathLike)):
                    ids.append(Path(os.fspath(item)).name)
                else:
                    ids.append(f"image_{index:04d}")
            if len(set(ids)) != len(ids):
                raise ConfigError(
                    "images 默认 sample_id 冲突；请显式提供唯一 sample_ids",
                    hint="例如同一目录下不同子目录存在同名文件",
                )
        records = []
        paths: List[Optional[str]] = []
        for start in range(0, len(inputs), batch_size):
            end = min(start + batch_size, len(inputs))
            arrays = []
            batch_ids = []
            for offset, item in enumerate(inputs[start:end]):
                array, image_path = _load_image(item)
                arrays.append(array)
                batch_ids.append(ids[start + offset])
                paths.append(image_path)
            batch = torch.stack([transform({"image": array})["image"] for array in arrays], dim=0)
            parameter = next(model.parameters(), None)
            batch = batch.to(parameter.device if parameter is not None else torch.device("cpu"))
            with torch.no_grad():
                embedding = model.embed(batch)
            rows = embedding.detach().to(dtype=torch.float32).cpu().tolist()
            for row, sample_id, source_path in zip(rows, batch_ids, paths[start:end]):
                records.append(
                    {
                        "sample_id": sample_id,
                        "embedding": [float(value) for value in row],
                        "identity": None,
                        "split": None,
                        "media_sha256": _sha256_file(source_path),
                    }
                )
        source = {"kind": "images", "sample_count": len(records)}
    return {
        "schema_version": 1,
        "kind": "retrieval_embeddings",
        "provenance": provenance,
        "source": source,
        "records": records,
    }


def _coerce_provenance_pair(
    left_provenance: Optional[Mapping[str, Any]],
    right_provenance: Optional[Mapping[str, Any]],
) -> None:
    if left_provenance is None or right_provenance is None:
        return
    left = _validate_provenance(left_provenance, context="left")
    right = _validate_provenance(right_provenance, context="right")
    _ensure_compatible_provenance(left, right, context="compare_embeddings")


def compare_embeddings(
    left: Any,
    right: Any,
    *,
    threshold: Optional[float] = None,
    left_provenance: Optional[Mapping[str, Any]] = None,
    right_provenance: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare two embedding vectors with cosine similarity and an optional caller threshold."""
    left_vector = _as_vector(left, context="left")
    right_vector = _as_vector(right, context="right")
    _coerce_provenance_pair(left_provenance, right_provenance)
    if threshold is not None:
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
        ):
            raise ConfigError(f"threshold 必须是有限数值（当前 {threshold!r}）")
        threshold = float(threshold)
    score = _cosine_similarity(left_vector, right_vector)
    matched = None if threshold is None else bool(score >= threshold)
    left_id = left.get("sample_id") if isinstance(left, Mapping) else None
    right_id = right.get("sample_id") if isinstance(right, Mapping) else None
    return {
        "schema_version": 1,
        "kind": "retrieval_comparison",
        "metric": "cosine",
        "score": float(score),
        "threshold": threshold,
        "matched": matched,
        "score_rule": "score>=threshold",
        "threshold_semantics": ("caller_supplied_uncalibrated" if threshold is not None else None),
        "left_id": left_id,
        "right_id": right_id,
    }


def _extract_records(
    embeddings: Any,
) -> Tuple[List[Mapping[str, Any]], Optional[Mapping[str, Any]]]:
    if isinstance(embeddings, (str, os.PathLike)):
        artifact = _load_json_file(embeddings, what="embedding 产物")
    else:
        artifact = embeddings
    if isinstance(artifact, Mapping):
        if artifact.get("kind") != "retrieval_embeddings" or artifact.get("schema_version") != 1:
            raise ConfigError("embedding 产物必须是 schema_version=1、kind=retrieval_embeddings")
        records = artifact.get("records")
        provenance = artifact.get("provenance")
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
            raise ConfigError("embedding 产物 records 必须是非空列表")
        return list(records), provenance
    if isinstance(artifact, Sequence) and not isinstance(artifact, (str, bytes)):
        return list(artifact), None
    raise ConfigError(
        f"embeddings 必须是 embedding 产物或记录列表（当前 {type(embeddings).__name__}）"
    )


def build_index(
    embeddings: Any,
    *,
    provenance: Optional[Mapping[str, Any]] = None,
    output: Optional[str] = None,
) -> Dict[str, Any]:
    """Build an exact, order-preserving local index bound to full provenance."""
    records, artifact_provenance = _extract_records(embeddings)
    if provenance is not None and artifact_provenance is not None:
        left = _validate_provenance(provenance, context="provided")
        right = _validate_provenance(artifact_provenance, context="artifact")
        mismatches = _provenance_mismatches(left, right)
        if mismatches:
            raise ConfigError(
                "显式 provenance 与 embedding 产物 provenance 不一致: "
                + ", ".join(item["field"] for item in mismatches)
            )
    selected_provenance = provenance if provenance is not None else artifact_provenance
    prov = _validate_provenance(selected_provenance, context="index")
    dimension = int(prov["embedding_dim"])
    sample_ids: List[str] = []
    vectors: List[List[float]] = []
    identities: List[Any] = []
    media_hashes: List[Optional[str]] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ConfigError(f"records[{index}] 必须是映射")
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ConfigError(f"records[{index}] 缺少非空 sample_id")
        if sample_id in seen:
            raise ConfigError(f"records 中 sample_id 重复: {sample_id!r}")
        seen.add(sample_id)
        vector = _as_vector(record, context=f"records[{index}]")
        if len(vector) != dimension:
            raise ConfigError(
                f"records[{index}] 向量维度 {len(vector)} 与 provenance.embedding_dim {dimension} 不一致"
            )
        sample_ids.append(sample_id)
        vectors.append(vector)
        identities.append(copy.deepcopy(record.get("identity")))
        media_hashes.append(record.get("media_sha256"))
    if not sample_ids:
        raise ConfigError("不能构建空索引")
    index: Dict[str, Any] = {
        "schema_version": 1,
        "kind": "retrieval_index",
        "provenance": copy.deepcopy(prov),
        "feature_space": prov["feature_space"],
        "embedding_dim": dimension,
        "similarity": prov["similarity"],
        "normalization": prov["normalization"],
        "entry": prov["entry"],
        "model_type": prov["model_type"],
        "model_id": prov["model_id"],
        "model_structure_sha256": prov["model_structure_sha256"],
        "model_weights_sha256": prov["model_weights_sha256"],
        "model_weights_scope": prov["model_weights_scope"],
        "preprocessing": copy.deepcopy(prov["preprocessing"]),
        "sample_ids": sample_ids,
        "vectors": vectors,
        "identities": identities,
        "media_hashes": media_hashes,
        "sample_count": len(sample_ids),
    }
    gallery_payload = {
        "provenance": prov,
        "sample_ids": sample_ids,
        "vectors": vectors,
    }
    index["gallery_fingerprint"] = _canonical_hash(gallery_payload)
    index_payload = {
        "schema_version": 1,
        "kind": "retrieval_index",
        "provenance": prov,
        "sample_ids": sample_ids,
        "vectors": vectors,
        "identities": identities,
        "media_hashes": media_hashes,
    }
    index["index_fingerprint"] = _canonical_hash(index_payload)
    if output is not None:
        try:
            parent = os.path.dirname(os.path.abspath(output))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(output, "w", encoding="utf-8") as handle:
                json.dump(index, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
        except OSError as exc:
            raise ConfigError(f"索引写入失败: {output}（{exc}）") from exc
    return index


def _load_index(index: Any) -> Dict[str, Any]:
    if isinstance(index, (str, os.PathLike)):
        index = _load_json_file(index, what="索引")
    if not isinstance(index, Mapping):
        raise ConfigError(f"索引必须是 JSON 映射（当前 {type(index).__name__}）")
    if index.get("schema_version") != 1 or index.get("kind") != "retrieval_index":
        raise ConfigError("索引必须是 schema_version=1、kind=retrieval_index")
    prov = _validate_provenance(index.get("provenance"), context="index")
    sample_ids = index.get("sample_ids")
    vectors = index.get("vectors")
    if (
        not isinstance(sample_ids, Sequence)
        or isinstance(sample_ids, (str, bytes))
        or not sample_ids
        or not isinstance(vectors, Sequence)
        or isinstance(vectors, (str, bytes))
        or len(sample_ids) != len(vectors)
    ):
        raise ConfigError("索引 sample_ids/vectors 必须是非空且等长的列表")
    if len(set(sample_ids)) != len(sample_ids) or any(
        not isinstance(item, str) or not item for item in sample_ids
    ):
        raise ConfigError("索引 sample_ids 必须是非空且唯一的字符串")
    parsed_vectors: List[List[float]] = []
    for index_value, vector in enumerate(vectors):
        parsed = _as_vector(vector, context=f"index.vectors[{index_value}]")
        if len(parsed) != int(prov["embedding_dim"]):
            raise ConfigError(
                f"索引向量维度与 provenance.embedding_dim 不一致（{len(parsed)} != {prov['embedding_dim']}）"
            )
        parsed_vectors.append(parsed)
    expected_top = {
        "feature_space": prov["feature_space"],
        "embedding_dim": prov["embedding_dim"],
        "similarity": prov["similarity"],
        "normalization": prov["normalization"],
        "entry": prov["entry"],
        "model_type": prov["model_type"],
        "model_id": prov["model_id"],
        "model_structure_sha256": prov["model_structure_sha256"],
        "model_weights_sha256": prov["model_weights_sha256"],
        "model_weights_scope": prov["model_weights_scope"],
    }
    for key, expected in expected_top.items():
        if index.get(key) != expected:
            raise ConfigError(f"索引顶层字段 {key} 与 provenance 不一致")
    if index.get("preprocessing") != prov["preprocessing"]:
        raise ConfigError("索引顶层 preprocessing 与 provenance 不一致")
    gallery_payload = {
        "provenance": prov,
        "sample_ids": list(sample_ids),
        "vectors": parsed_vectors,
    }
    gallery_expected = _canonical_hash(gallery_payload)
    if index.get("gallery_fingerprint") != gallery_expected:
        raise ConfigError(
            "索引图库指纹不匹配（sample_ids/vectors/权重/预处理/特征空间被修改或损坏）",
            hint="请用原始 embedding 产物重新 build_index；不得复用被篡改的索引",
        )
    index_payload = {
        "schema_version": 1,
        "kind": "retrieval_index",
        "provenance": prov,
        "sample_ids": list(sample_ids),
        "vectors": parsed_vectors,
        "identities": copy.deepcopy(index.get("identities")),
        "media_hashes": copy.deepcopy(index.get("media_hashes")),
    }
    if index.get("index_fingerprint") != _canonical_hash(index_payload):
        raise ConfigError(
            "索引指纹不匹配（identities/元数据被修改或损坏）",
            hint="请重新构建索引；加载索引不得作为权重或插件信任来源",
        )
    identities = index.get("identities")
    if identities is not None and (
        not isinstance(identities, Sequence)
        or isinstance(identities, (str, bytes))
        or len(identities) != len(sample_ids)
    ):
        raise ConfigError("索引 identities 长度与 sample_ids 不一致")
    loaded = copy.deepcopy(dict(index))
    loaded["provenance"] = prov
    loaded["_vectors"] = parsed_vectors
    return loaded


def _query_provenance(query: Any) -> Optional[Mapping[str, Any]]:
    if isinstance(query, Mapping) and isinstance(query.get("provenance"), Mapping):
        return query["provenance"]
    return None


def query_index(
    index: Any,
    query: Any,
    *,
    query_provenance: Optional[Mapping[str, Any]] = None,
    record_id: Optional[str] = None,
    top_k: int = 5,
    threshold: Optional[float] = None,
    exclude_ids: Sequence[str] = (),
) -> Dict[str, Any]:
    """Exact cosine Top-K query; threshold is an inclusive caller cutoff."""
    loaded = _load_index(index)
    prov = loaded["provenance"]
    if isinstance(query, Mapping) and "records" in query and "embedding" not in query:
        records = query.get("records")
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
            raise ConfigError("query embedding 产物 records 必须是非空列表")
        artifact_provenance = query.get("provenance")
        chosen = None
        if record_id is not None:
            for item in records:
                if isinstance(item, Mapping) and item.get("sample_id") == record_id:
                    chosen = item
                    break
            if chosen is None:
                raise ConfigError(f"query 产物中找不到 sample_id={record_id!r}")
        elif len(records) == 1:
            chosen = records[0]
        else:
            raise ConfigError("query 为多记录 embedding 产物时必须显式提供 record_id/sample_id")
        query = chosen
        if query_provenance is None:
            query_provenance = artifact_provenance
    query_vector = _as_vector(query, context="query")
    if query_provenance is None:
        query_provenance = _query_provenance(query)
    if query_provenance is not None:
        query_prov = _validate_provenance(query_provenance, context="query")
        _ensure_compatible_provenance(prov, query_prov, context="query_index")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ConfigError(f"top_k 必须是正整数（当前 {top_k!r}）")
    if threshold is not None:
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
        ):
            raise ConfigError(f"threshold 必须是有限数值（当前 {threshold!r}）")
        threshold = float(threshold)
    if len(query_vector) != int(prov["embedding_dim"]):
        raise ConfigError(
            f"query 向量维度 {len(query_vector)} 与索引 embedding_dim {prov['embedding_dim']} 不一致"
        )
    if isinstance(exclude_ids, (str, bytes)):
        raise ConfigError("exclude_ids 必须是样本 ID 序列，不是字符串")
    excluded = {str(item) for item in exclude_ids}
    sample_ids = loaded["sample_ids"]
    vectors = loaded["_vectors"]
    scores: List[Tuple[str, float]] = []
    for sample_id, vector in zip(sample_ids, vectors):
        if sample_id in excluded:
            continue
        scores.append((sample_id, _cosine_similarity(query_vector, vector)))
    scored_total = len(scores)
    matched = [(sid, score) for sid, score in scores if threshold is None or score >= threshold]
    matched.sort(key=lambda item: (-item[1], item[0]))
    selected = matched[:top_k]
    results = [
        {
            "rank": rank,
            "sample_id": sample_id,
            "score": float(score),
            "matched": None if threshold is None else bool(score >= threshold),
        }
        for rank, (sample_id, score) in enumerate(selected, start=1)
    ]
    return {
        "schema_version": 1,
        "kind": "retrieval_query",
        "index_fingerprint": loaded["index_fingerprint"],
        "gallery_fingerprint": loaded["gallery_fingerprint"],
        "feature_space": prov["feature_space"],
        "embedding_dim": prov["embedding_dim"],
        "similarity": prov["similarity"],
        "normalization": prov["normalization"],
        "top_k": top_k,
        "threshold": threshold,
        "threshold_semantics": ("caller_supplied_uncalibrated" if threshold is not None else None),
        "score_rule": "score>=threshold" if threshold is not None else None,
        "candidate_count": scored_total,
        "matched_count": len(matched) if threshold is not None else None,
        "returned_count": len(results),
        "results": results,
    }
