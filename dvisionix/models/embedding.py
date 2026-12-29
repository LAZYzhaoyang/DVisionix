# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R 检索向量模型（embedding_model；复用 S1-M 受控组合与严格规格）。
"""S1-R retrieval embedding model.

``EmbeddingModel`` composes an explicit image encoder::

    image -> backbone -> pooling -> projection -> normalize -> embedding

The vector path (:meth:`forward` / :meth:`embed`) never calls the optional
training head.  :meth:`forward_with_head` is the public supervised path and
encodes the batch exactly once before calling the head exactly once; the private
``_head_logits`` helper lets the R2 joint objective reuse an embedding from the
single vector encode.  The model does not
declare a built-in training task capability; retrieval training is driven by the
trusted built-in ``retrieval`` descriptor.

All component nodes are built through the S1-M controlled builder so wiring and
feature specifications are verified instead of guessed.  Multi-level backbones
must select a level explicitly through the ``pooling`` chain.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from ..errors import ConfigError
from ..registry import MODELS
from .composer import _build_node, _build_scope, _ControlledBase

__all__ = ["EmbeddingModel"]


def _node_chain(value: Any, *, path: str) -> List[Any]:
    """Normalize one component config / a non-empty sequence of stage configs."""
    if isinstance(value, Mapping) or isinstance(value, nn.Module):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if not value:
            raise ConfigError(
                f"{path} 必须是非空列表",
                hint="至少提供一个受控组件配置",
            )
        return list(value)
    raise ConfigError(
        f"{path} 必须是组件配置字典/模块或非空列表（当前 {type(value).__name__}）",
        hint="例如 {type: global_avg_pool} 或 [{type: select_level, index: 0}, {type: global_avg_pool}]",
    )


def _positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(
            f"{path} 必须是正整数（当前 {value!r}）",
            hint="num_classes 不能为 0；没有分类头时不要写该键",
        )
    return int(value)


def _head_declared_input_dims(head_cfg: Any) -> Dict[str, int]:
    """Explicit vector-dimension arguments in a head config (in_channels/in_features)."""
    if not isinstance(head_cfg, Mapping):
        return {}
    declared: Dict[str, int] = {}
    for key in ("in_channels", "in_features"):
        value = head_cfg.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            declared[key] = int(value)
    return declared


def _head_actual_input_dim(head_module: nn.Module) -> Optional[int]:
    """Best-effort inspection of the real input width of a built classification head.

    Existing classification heads either expose ``weight[num_classes, in_dim]`` or a
    first ``nn.Linear(in_dim, num_classes)``.  Unknown custom heads without any
    inspectable width are left to their own constructor; explicit config dimensions
    and all known head families are verified here.
    """
    weight = getattr(head_module, "weight", None)
    if isinstance(weight, nn.Parameter) and weight.dim() >= 2:
        return int(weight.shape[1])
    for key in ("in_channels", "in_features"):
        value = getattr(head_module, key, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return int(value)
    for module in head_module.modules():
        if isinstance(module, nn.Linear):
            return int(module.in_features)
    return None


@MODELS.register()
@MODELS.register(name="embedding_model")
class EmbeddingModel(_ControlledBase):
    """Controlled retrieval embedding model (no task capability declaration)."""

    def __init__(
        self,
        backbone: Any,
        pooling: Any,
        projection: Any,
        normalize: Any,
        head: Any = None,
        num_classes: Optional[int] = None,
    ) -> None:
        super().__init__()
        top_classes = None if num_classes is None else _positive_int(num_classes, "num_classes")
        head_cfg = head
        if head_cfg is not None and isinstance(head_cfg, Mapping):
            head_cfg = dict(head_cfg)
            configured_head_classes = head_cfg.get("num_classes")
            if configured_head_classes is not None:
                configured_head_classes = _positive_int(configured_head_classes, "head.num_classes")
                if top_classes is not None and int(top_classes) != configured_head_classes:
                    raise ConfigError(
                        f"模型 num_classes={top_classes} 与 head.num_classes="
                        f"{configured_head_classes} 不一致",
                        hint="训练头维度必须唯一；只保留一个一致的类别数",
                    )
        else:
            configured_head_classes = None
        if head_cfg is None and top_classes is not None:
            raise ConfigError(
                "EmbeddingModel 提供 num_classes 时必须同时提供 head",
                hint="纯向量模型不要写 num_classes；需要监督训练时同时配置 head 与类别数",
            )
        if head_cfg is not None and configured_head_classes is None:
            if top_classes is None:
                raise ConfigError(
                    "EmbeddingModel 配置 head 时必须提供 num_classes（模型级或 head 内）",
                    hint="例如 head: {type: cls_head, num_classes: 4} 或 model.num_classes: 4",
                )
            if isinstance(head_cfg, Mapping):
                # Head configs such as cls_head require num_classes; the transport
                # value is injected only when the head itself did not declare it.
                head_cfg["num_classes"] = int(top_classes)
        # Explicit vector-dimension arguments are checked against the verified
        # embedding width before constructing the head; omitted values are injected
        # from the verified vector spec by _build_node below.
        explicit_head_dims = _head_declared_input_dims(head_cfg)

        provenance: Dict[str, Dict[str, str]] = {}
        modules: List[nn.Module] = []
        stage_specs: List[Any] = []
        with _build_scope("model", "model") as state:
            state.path = "model.backbone"
            built_backbone = _build_node(
                backbone,
                path="model.backbone",
                require_role=False,
                prev_spec=None,
                allow_injection=False,
                check_input_connection=False,
                provenance=provenance,
                source_path=None,
            )
            if isinstance(backbone, Mapping) and built_backbone.spec.role != "backbone":
                raise ConfigError(
                    f"model.backbone 必须是 backbone 注册组件（当前 role={built_backbone.spec.role!r}）",
                    hint="例如 type: mobilenetv3_backbone 或 timm_backbone",
                )
            if built_backbone.output_spec is None:
                raise ConfigError(
                    "model.backbone 未声明输出规格，无法建立受控连接",
                    hint="使用受控骨干或为自定义骨干补充 module_spec/derive_output_specs",
                )
            current = built_backbone.output_spec
            modules.append(built_backbone.module)
            stage_specs.append(built_backbone.spec)
            previous_path = "model.backbone"

            def _build_chain(
                value: Any,
                *,
                key: str,
                expected_role: Optional[str] = None,
            ) -> None:
                nonlocal current, previous_path
                nodes = _node_chain(value, path=f"model.{key}")
                for index, node in enumerate(nodes):
                    path = f"model.{key}" if len(nodes) == 1 else f"model.{key}[{index}]"
                    state.path = path
                    built = _build_node(
                        node,
                        path=path,
                        require_role=False,
                        prev_spec=current,
                        allow_injection=True,
                        check_input_connection=True,
                        provenance=provenance,
                        source_path=previous_path,
                    )
                    if expected_role is not None and built.spec.role != expected_role:
                        raise ConfigError(
                            f"{path} 需要 role={expected_role!r} 的受控组件"
                            f"（当前 role={built.spec.role!r}）",
                            hint="复用 S1-M 已注册的对应组件；不要用其它层冒充",
                        )
                    if built.output_spec is None:
                        raise ConfigError(
                            f"{path} 未声明输出规格，无法连接到下一阶段",
                            hint="为该组件补充 module_spec/derive_output_specs",
                        )
                    current = built.output_spec
                    modules.append(built.module)
                    stage_specs.append(built.spec)
                    previous_path = path

            _build_chain(pooling, key="pooling")
            if current.semantic != "feature_vector" or not isinstance(current.channels, int):
                raise ConfigError(
                    "model.pooling 必须输出单级 feature_vector 且声明通道维度；"
                    f"当前 semantic={current.semantic!r}, channels={current.channels!r}",
                    hint="多尺度骨干先显式 select_level(index)，再接 global_avg_pool",
                )
            _build_chain(projection, key="projection")
            if current.semantic != "feature_vector" or not isinstance(current.channels, int):
                raise ConfigError(
                    "model.projection 必须输出声明维度的 feature_vector；"
                    f"当前 semantic={current.semantic!r}, channels={current.channels!r}",
                )
            _build_chain(normalize, key="normalize")
            if (
                current.semantic != "feature_vector"
                or not isinstance(current.channels, int)
                or current.normalization != "l2"
            ):
                raise ConfigError(
                    "model.normalize 必须显式完成 L2 归一化（输出 feature_vector + normalization=l2）；"
                    f"当前 semantic={current.semantic!r}, channels={current.channels!r}, "
                    f"normalization={current.normalization!r}",
                    hint="使用 {type: l2_normalize}；余弦检索固定 L2，不接收其它归一化",
                )
            self.embedding_dim = int(current.channels)
            self._output_spec = current
            for key, value in explicit_head_dims.items():
                if value != self.embedding_dim:
                    raise ConfigError(
                        f"model.head.{key}={value} 与已验证的向量特征维度 "
                        f"{self.embedding_dim} 不一致（expected={self.embedding_dim}, actual={value}）",
                        hint="省略 head.in_channels/in_features 让构造器按向量维度注入，"
                        "或显式填写与 projection 输出一致的维度",
                    )

            head_module: Optional[nn.Module] = None
            actual_head_classes: Optional[int] = None
            if head_cfg is not None:
                state.path = "model.head"
                built_head = _build_node(
                    head_cfg,
                    path="model.head",
                    require_role=False,
                    prev_spec=current,
                    allow_injection=True,
                    # Existing classification heads do not declare full port
                    # specs; the embedding dimension is injected from the
                    # verified normalized vector and num_classes is verified
                    # explicitly below.  No unverified feature-map connection is
                    # accepted for the vector path.
                    check_input_connection=False,
                    provenance=provenance,
                    source_path=previous_path,
                )
                if isinstance(head_cfg, Mapping) and built_head.spec.role != "head":
                    raise ConfigError(
                        f"model.head 必须是 head 注册组件（当前 role={built_head.spec.role!r}）",
                        hint="例如 {type: cls_head, num_classes: N}",
                    )
                head_module = built_head.module
                actual_head_dim = _head_actual_input_dim(head_module)
                if actual_head_dim is not None and actual_head_dim != self.embedding_dim:
                    raise ConfigError(
                        f"model.head 的真实输入特征维度 {actual_head_dim} 与向量特征维度 "
                        f"{self.embedding_dim} 不一致"
                        f"（path=model.head, expected={self.embedding_dim}, actual={actual_head_dim}）",
                        hint="head 的输入维度必须等于 projection 输出维度；不要显式写错，"
                        "也不要用维度不匹配的头",
                    )
                actual_head_classes = getattr(head_module, "num_classes", None)
                if isinstance(actual_head_classes, bool) or not isinstance(
                    actual_head_classes, int
                ):
                    raise ConfigError(
                        "model.head 未暴露整型 num_classes，无法核对监督身份维度",
                        hint="使用提供 num_classes 的分类头（如 cls_head）；不得猜测输出维度",
                    )
                effective_classes = (
                    top_classes if top_classes is not None else configured_head_classes
                )
                if effective_classes is not None and int(actual_head_classes) != int(
                    effective_classes
                ):
                    raise ConfigError(
                        f"model.head 实际类别维度 {actual_head_classes} 与配置类别数 "
                        f"{effective_classes} 不一致",
                        hint="训练头维度必须与配置/train 身份映射一致",
                    )
                self.num_classes = int(actual_head_classes)
                modules.append(head_module)
                stage_specs.append(built_head.spec)

        self.backbone = modules[0]
        self.pooling = nn.ModuleList(
            modules[1 : 1 + len(_node_chain(pooling, path="model.pooling"))]
        )
        offset = 1 + len(self.pooling)
        self.projection = nn.ModuleList(
            modules[offset : offset + len(_node_chain(projection, path="model.projection"))]
        )
        offset += len(self.projection)
        self.normalize = nn.ModuleList(
            modules[offset : offset + len(_node_chain(normalize, path="model.normalize"))]
        )
        self.head = head_module
        self.stage_specs = tuple(stage_specs)
        self._spec_provenance = provenance

    @property
    def spec_provenance(self) -> Dict[str, Dict[str, str]]:
        return {path: dict(items) for path, items in self._spec_provenance.items()}

    def _encode(self, image: torch.Tensor) -> torch.Tensor:
        x: Any = image
        x = self.backbone(x)
        for layer in self.pooling:
            x = layer(x)
        for layer in self.projection:
            x = layer(x)
        for layer in self.normalize:
            x = layer(x)
        return x

    def embed(self, image: torch.Tensor) -> torch.Tensor:
        """Return the normalized embedding ``[B, D]``; never invoke the head."""
        return self._encode(image)

    def forward(self, image: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Vector output only.  Extra kwargs (e.g. labels) are ignored on purpose."""
        return self._encode(image)

    def _head_logits(self, embedding: torch.Tensor, labels: Optional[Any] = None) -> torch.Tensor:
        """Invoke the training head once on an already-encoded vector batch."""
        if self.head is None:
            raise ConfigError(
                "EmbeddingModel 没有 head，不能执行监督训练前向",
                hint="纯向量模型只用 forward/embed；监督训练必须配置 head 与 num_classes",
            )
        if labels is None:
            logits = self.head(embedding)
        else:
            try:
                parameters = inspect.signature(self.head.forward).parameters
                accepts_labels = "labels" in parameters or any(
                    parameter.kind is inspect.Parameter.VAR_KEYWORD
                    for parameter in parameters.values()
                )
            except (TypeError, ValueError):  # pragma: no cover - C-level/custom callables
                accepts_labels = True
            if accepts_labels:
                logits = self.head(embedding, labels=labels)
            else:
                logits = self.head(embedding)
        if (
            not isinstance(logits, torch.Tensor)
            or logits.dim() != 2
            or logits.shape[1] != self.num_classes
        ):
            shape = (
                tuple(logits.shape) if isinstance(logits, torch.Tensor) else type(logits).__name__
            )
            raise ConfigError(
                "监督训练头输出必须为与配置一致的 [B,C] logits；"
                f"期望第二维 {self.num_classes}，实际 {shape}",
                hint="模型向量路径只返回 normalized embedding；训练头仅用于监督动作",
            )
        return logits

    def forward_with_head(self, image: torch.Tensor, labels: Optional[Any] = None) -> torch.Tensor:
        """Encode once, then invoke the training head once (supervised path only)."""
        if self.head is None:
            raise ConfigError(
                "EmbeddingModel 没有 head，不能执行监督训练前向",
                hint="纯向量模型只用 forward/embed；监督训练必须配置 head 与 num_classes",
            )
        embedding = self._encode(image)
        return self._head_logits(embedding, labels=labels)
