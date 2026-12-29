# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 显式任务扩展契约、插件加载事务与只注册不覆盖的扩展任务目录。
"""Explicit task-extension contract and plugin loader (S1-T).

Public surface (all authorization is explicit):

- :func:`load_plugins` loads ``--plugin`` / Python-specified modules or files in
  one framework-owned transaction.  It registers task descriptors; failure or
  name conflict discards every staged registration.  Python side effects of the
  trusted plugin code itself (for example imports left in ``sys.modules``) are
  intentionally **not** rolled back or sandboxed.
- :func:`register_task` registers a :class:`TaskDescriptor`.  Built-in task
  names and already-registered extension names are never overwritten; there is
  no ``force`` path.
- :class:`TaskDescriptor`, :class:`TaskActions`, :class:`ClassPolicy`,
  :class:`BatchPolicy`, :class:`SamplingPolicy`, :class:`Evaluator`,
  :class:`EvaluationProtocol`, :class:`EvaluationReport`.

Only Python call arguments (``load_plugins`` / ``plugins=`` / ``--plugin``)
authorize imports.  Config, data, checkpoint and ``extensions.json`` never
trigger imports; the sidecar is only a provenance record for resume.
"""

from __future__ import annotations

import contextvars
import hashlib
import importlib
import importlib.util
import os
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from .errors import ExtensionError

__all__ = [
    "BatchPolicy",
    "ClassPolicy",
    "EvaluationProtocol",
    "EvaluationReport",
    "Evaluator",
    "PluginSource",
    "SamplingPolicy",
    "TaskActions",
    "TaskDescriptor",
    "load_plugins",
    "register_task",
]


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassPolicy:
    """Class supervision policy declared by an extension task.

    Modes: ``none`` (no class supervision; never inject/require num_classes),
    ``optional`` (class space may be present but is not required),
    ``required`` (one class space; num_classes is required and checked) and
    ``per_task`` (one class table per routed head/task).  ``0`` is never used
    as a stand-in for "no classes".
    """

    mode: str = "none"

    def __post_init__(self) -> None:
        if self.mode not in ("none", "optional", "required", "per_task"):
            raise ExtensionError(
                f"ClassPolicy.mode 非法: {self.mode!r}",
                hint="可选 none / optional / required / per_task",
            )

    @classmethod
    def none(cls) -> "ClassPolicy":
        return cls("none")

    @classmethod
    def optional(cls) -> "ClassPolicy":
        return cls("optional")

    @classmethod
    def required(cls) -> "ClassPolicy":
        return cls("required")

    @classmethod
    def per_task(cls) -> "ClassPolicy":
        return cls("per_task")

    @property
    def requires_num_classes(self) -> bool:
        return self.mode in ("required", "per_task")

    @property
    def uses_class_supervision(self) -> bool:
        return self.mode != "none"


@dataclass(frozen=True)
class BatchPolicy:
    """How a batch is counted (the contract is ``policy.count(batch)``).

    The count is the sample/unit denominator used for scalar metric weighting
    and coverage checks.  Extension tasks must declare it explicitly; built-in
    tasks keep using the historical image-key inference and its errors.
    """

    count: Callable[[Mapping[str, Any]], int]
    name: str = "custom"

    def __post_init__(self) -> None:
        if not callable(self.count):
            raise ExtensionError("BatchPolicy.count 必须是可调用对象")
        if not isinstance(self.name, str) or not self.name:
            raise ExtensionError("BatchPolicy.name 必须是非空字符串")

    def sample_count(self, batch: Mapping[str, Any]) -> int:
        value = self.count(batch)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ExtensionError(
                f"BatchPolicy {self.name!r} 返回的样本数非法: {value!r}",
                hint="count(batch) 必须返回正整数；不支持时不得静默按 1 计数",
            )
        return value


@dataclass(frozen=True)
class SamplingPolicy:
    """Loader/sampler policy owned by the task (assembled before scheduler steps).

    Exactly one of ``sampler_factory`` / ``batch_sampler_factory`` may be set:

    - ``sampler_factory(dataset, split, seed) -> sampler``; the sampler should
      implement ``set_epoch(epoch)`` for deterministic absolute-epoch ordering.
    - ``batch_sampler_factory(dataset, split, seed) -> batch_sampler``; the
      batch sampler should implement ``set_epoch(epoch)``.

    With neither factory, the loader uses standard PyTorch sampling with
    ``shuffle``/``drop_last``.  ``collate_fn`` is passed to the loader.
    ``supports_ddp=False`` means the extension is single-device only (S1-T does
    not promise extension DDP); the assembly rejects DDP before building
    optimizers/schedulers when false.
    """

    sampler_factory: Optional[Callable[[Any, str, int], Any]] = None
    batch_sampler_factory: Optional[Callable[[Any, str, int], Any]] = None
    collate_fn: Optional[Callable[[list], Any]] = None
    shuffle: bool = True
    drop_last: bool = False
    seed: Optional[int] = None
    supports_ddp: bool = False
    name: str = "custom"

    def __post_init__(self) -> None:
        if self.sampler_factory is not None and self.batch_sampler_factory is not None:
            raise ExtensionError(
                "SamplingPolicy 不能同时声明 sampler_factory 与 batch_sampler_factory"
            )
        for label, value in (
            ("sampler_factory", self.sampler_factory),
            ("batch_sampler_factory", self.batch_sampler_factory),
            ("collate_fn", self.collate_fn),
        ):
            if value is not None and not callable(value):
                raise ExtensionError(f"SamplingPolicy.{label} 必须是可调用对象或 None")
        if not isinstance(self.shuffle, bool) or not isinstance(self.drop_last, bool):
            raise ExtensionError("SamplingPolicy.shuffle/drop_last 必须是 bool")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise ExtensionError("SamplingPolicy.seed 必须是整数或 None")
        if not isinstance(self.supports_ddp, bool):
            raise ExtensionError("SamplingPolicy.supports_ddp 必须是 bool")


@dataclass(frozen=True)
class TaskActions:
    """Per-action callables owned by an extension author.

    Signatures (all receive the framework adapter as first argument so actions
    can use ``task.to_device`` / configuration state):

    - ``training_step(task, model, batch, device) -> dict`` (must contain loss)
    - ``validation_step(task, model, batch, device) -> dict`` (may contain
      ``records`` for the evaluator and scalar metrics such as ``loss``)
    - ``configure_optimizers(task, model) -> dict | optimizer`` (optional;
      default is BaseTask's generic optimizer/scheduler builder)
    - ``build_dataset(task, cfg, split) -> Dataset`` (required for extension
      training/evaluation; split is ``train`` / ``val`` / ...)
    - ``build_transforms(task, train, image_size, mean=None, std=None)``
      (optional; only needed when the extension uses a standard image data
      pipeline instead of its own dataset)
    - ``make_evaluator(task, protocol) -> Evaluator`` (required by
      ``evaluate_from_config``; when present, training validation and
      independent evaluation share the same reset/update/finalize lifecycle)
    - ``predict(task, model, batch, device) -> Any`` (optional capability)
    - ``export(task, model, cfg) -> Any`` (optional capability)

    Missing actions are rejected by the assembly **before** building the
    model/forward when the requested operation requires them.
    """

    training_step: Optional[Callable[..., dict]] = None
    validation_step: Optional[Callable[..., dict]] = None
    configure_optimizers: Optional[Callable[..., Any]] = None
    build_dataset: Optional[Callable[..., Any]] = None
    build_transforms: Optional[Callable[..., Any]] = None
    make_evaluator: Optional[Callable[..., "Evaluator"]] = None
    predict: Optional[Callable[..., Any]] = None
    export: Optional[Callable[..., Any]] = None

    def names(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, value in (
                ("training_step", self.training_step),
                ("validation_step", self.validation_step),
                ("configure_optimizers", self.configure_optimizers),
                ("build_dataset", self.build_dataset),
                ("build_transforms", self.build_transforms),
                ("make_evaluator", self.make_evaluator),
                ("predict", self.predict),
                ("export", self.export),
            )
            if value is not None
        )


@dataclass(frozen=True)
class TaskDescriptor:
    """Declarative extension task description (registered transactionally)."""

    name: str
    actions: TaskActions
    class_policy: Optional[ClassPolicy] = None
    batch_policy: Optional[BatchPolicy] = None
    sampling_policy: SamplingPolicy = field(default_factory=SamplingPolicy)
    accepted_model_tasks: tuple[str, ...] = ()
    accepted_data_types: tuple[str, ...] = ()
    required_batch_fields: tuple[str, ...] = ()
    required_annotations: tuple[str, ...] = ()
    config_validator: Optional[Callable[[Any], None]] = None
    version: str = "1"
    description: str = ""
    supports_ddp: bool = False
    supports_resume: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ExtensionError("TaskDescriptor.name 必须是非空字符串")
        if not isinstance(self.actions, TaskActions):
            raise ExtensionError("TaskDescriptor.actions 必须是 TaskActions")
        if not isinstance(self.class_policy, ClassPolicy):
            raise ExtensionError(
                "TaskDescriptor 缺少 class_policy（或无类别请显式写 ClassPolicy.none()）"
            )
        if not isinstance(self.batch_policy, BatchPolicy):
            raise ExtensionError(
                "TaskDescriptor 缺少 batch_policy（必须显式声明 BatchPolicy.count(batch)）"
            )
        if not isinstance(self.sampling_policy, SamplingPolicy):
            raise ExtensionError("TaskDescriptor.sampling_policy 必须是 SamplingPolicy")
        for label, value in (
            ("accepted_model_tasks", self.accepted_model_tasks),
            ("accepted_data_types", self.accepted_data_types),
            ("required_batch_fields", self.required_batch_fields),
            ("required_annotations", self.required_annotations),
        ):
            if isinstance(value, (str, bytes)) or not isinstance(value, tuple):
                raise ExtensionError(f"TaskDescriptor.{label} 必须是字符串元组")
            if any(not isinstance(item, str) or not item for item in value):
                raise ExtensionError(f"TaskDescriptor.{label} 含空/非字符串项")
        if self.config_validator is not None and not callable(self.config_validator):
            raise ExtensionError("TaskDescriptor.config_validator 必须是可调用对象或 None")
        if not isinstance(self.version, str) or not self.version:
            raise ExtensionError("TaskDescriptor.version 必须是非空字符串")
        if not isinstance(self.description, str):
            raise ExtensionError("TaskDescriptor.description 必须是字符串")
        if not isinstance(self.supports_ddp, bool):
            raise ExtensionError("TaskDescriptor.supports_ddp 必须是 bool")
        if not isinstance(self.supports_resume, bool):
            raise ExtensionError("TaskDescriptor.supports_resume 必须是 bool")
        if not self.actions.names():
            raise ExtensionError(
                f"TaskDescriptor {self.name!r} 未声明任何动作",
                hint="至少声明 training_step/validation_step/build_dataset 等动作",
            )


@dataclass(frozen=True)
class EvaluationProtocol:
    """Read-only protocol/model/preprocessing identifiers passed to Evaluator.reset."""

    split: str
    model_id: Optional[str] = None
    preprocessing_id: Optional[str] = None
    data_fingerprint: Optional[str] = None
    plugin_fingerprint: Optional[str] = None
    protocol_id: Optional[str] = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "model_id": self.model_id,
            "preprocessing_id": self.preprocessing_id,
            "data_fingerprint": self.data_fingerprint,
            "plugin_fingerprint": self.plugin_fingerprint,
            "protocol_id": self.protocol_id,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class EvaluationReport:
    """Full-dataset evaluation report returned by Evaluator.finalize()."""

    metrics: Mapping[str, float]
    sample_count: int
    sample_ids: tuple[str, ...] = ()
    coverage: Mapping[str, Any] = field(default_factory=dict)
    protocol: Optional[EvaluationProtocol] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.metrics, Mapping) or not all(
            isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)
            for k, v in self.metrics.items()
        ):
            raise ExtensionError("EvaluationReport.metrics 必须是 {str: 数值} 映射")
        if (
            isinstance(self.sample_count, bool)
            or not isinstance(self.sample_count, int)
            or self.sample_count < 0
        ):
            raise ExtensionError("EvaluationReport.sample_count 必须是非负整数")
        if not isinstance(self.sample_ids, tuple) or any(
            not isinstance(item, str) for item in self.sample_ids
        ):
            raise ExtensionError("EvaluationReport.sample_ids 必须是字符串元组")

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": {str(k): float(v) for k, v in self.metrics.items()},
            "sample_count": self.sample_count,
            "sample_ids": list(self.sample_ids),
            "coverage": dict(self.coverage),
            "protocol": self.protocol.to_dict() if self.protocol is not None else None,
            "metadata": dict(self.metadata),
        }


class Evaluator(ABC):
    """Full-dataset evaluator lifecycle: reset(protocol) -> update(records) -> finalize()."""

    @abstractmethod
    def reset(self, protocol: EvaluationProtocol) -> None:
        """Reset all accumulators for one evaluation pass."""

    @abstractmethod
    def update(self, records: Any) -> None:
        """Consume the records emitted by one validation batch."""

    @abstractmethod
    def finalize(self) -> EvaluationReport:
        """Return the full-dataset report (not a batch average)."""


@dataclass(frozen=True)
class PluginSource:
    """Entry-file provenance of an explicitly loaded plugin (not a dependency closure)."""

    spec: str
    kind: str
    module: str
    origin: Optional[str]
    sha256: Optional[str]
    version: str
    tasks: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec,
            "kind": self.kind,
            "module": self.module,
            "origin": self.origin,
            "sha256": self.sha256,
            "version": self.version,
            "tasks": list(self.tasks),
        }


# ---------------------------------------------------------------------------
# Registry transaction (framework-owned state only)
# ---------------------------------------------------------------------------


@dataclass
class _LoadingContext:
    spec: str
    kind: str
    module: str
    origin: Optional[str]
    registrations: list[str] = field(default_factory=list)


@dataclass
class _Stage:
    descriptors: dict[str, TaskDescriptor] = field(default_factory=dict)
    sources: list[PluginSource] = field(default_factory=list)
    task_sources: dict[str, PluginSource] = field(default_factory=dict)
    loaded_sources: list[PluginSource] = field(default_factory=list)
    imported_modules: list[tuple[str, bool]] = field(default_factory=list)


_CURRENT_LOADING: contextvars.ContextVar[Optional[_LoadingContext]] = contextvars.ContextVar(
    "dvisionix_extension_loading", default=None
)
_STAGE: contextvars.ContextVar[Optional[_Stage]] = contextvars.ContextVar(
    "dvisionix_extension_stage", default=None
)

_TASKS: dict[str, TaskDescriptor] = {}
_TASK_SOURCES: dict[str, PluginSource] = {}
_SOURCES: list[PluginSource] = []

#: Built-in trusted task names not owned by the five static ``TASK_TYPES``.
#: They are resolved by the framework's lazy built-in factory, never by the
#: external plugin registry, and reserve their names against extensions.
_RESERVED_BUILTIN_TASK_NAMES: tuple[str, ...] = ("retrieval",)


def _builtin_task_names() -> tuple[str, ...]:
    # Lazy import keeps extensions importable without loading training/torch.
    from .config.schema import TASK_TYPES

    return tuple(TASK_TYPES) + _RESERVED_BUILTIN_TASK_NAMES


def _sha256_file(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_path(path: str | os.PathLike[str]) -> str:
    return os.path.realpath(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _register_in_stage(descriptor: TaskDescriptor, stage: _Stage, loading: _LoadingContext) -> None:
    name = descriptor.name
    if name in _builtin_task_names():
        raise ExtensionError(
            f"扩展任务名 {name!r} 与内置 task_type 冲突；内置名称不可覆盖",
            hint="换一个未被 TASK_TYPES 占用的扩展任务名；不提供 force/覆盖路径",
        )
    if name in _TASKS or name in stage.descriptors:
        raise ExtensionError(
            f"扩展任务名重复注册: {name!r}",
            hint="同一任务名只能注册一次；不提供 force/覆盖路径",
        )
    stage.descriptors[name] = descriptor
    loading.registrations.append(name)


def register_task(descriptor: TaskDescriptor) -> TaskDescriptor:
    """Register one extension :class:`TaskDescriptor` explicitly.

    Registration never overwrites a built-in or another extension task.  When
    called while :func:`load_plugins` is importing a plugin, it participates in
    that transaction; a failure later in the same load discards this entry.
    Called directly from trusted Python, it registers immediately and records
    the caller entry module as provenance.
    """
    if not isinstance(descriptor, TaskDescriptor):
        raise ExtensionError(
            f"register_task 需要 TaskDescriptor，实际为 {type(descriptor).__name__}",
            hint="先构造 TaskDescriptor/actions/policies 再调用 register_task",
        )
    name = descriptor.name
    if name in _builtin_task_names():
        raise ExtensionError(
            f"扩展任务名 {name!r} 与内置 task_type 冲突；内置名称不可覆盖",
            hint="换一个未被 TASK_TYPES 占用的扩展任务名；不提供 force/覆盖路径",
        )
    loading = _CURRENT_LOADING.get()
    stage = _STAGE.get()
    if loading is not None and stage is not None:
        _register_in_stage(descriptor, stage, loading)
        return descriptor
    if name in _TASKS:
        raise ExtensionError(
            f"扩展任务名重复注册: {name!r}",
            hint="同一任务名只能注册一次；不提供 force/覆盖路径",
        )
    # Explicit trusted Python registration outside load_plugins: capture the
    # caller module entry file for provenance; imports are never inferred from
    # config/data/checkpoint.
    frame = sys._getframe(1)
    module_name = str(frame.f_globals.get("__name__", "<python>"))
    file_path = frame.f_globals.get("__file__")
    origin = _canonical_path(file_path) if isinstance(file_path, str) and file_path else None
    module = sys.modules.get(module_name)
    version = getattr(module, "__version__", None)
    if not isinstance(version, str) or not version:
        version = descriptor.version
    source = PluginSource(
        spec=module_name,
        kind="python",
        module=module_name,
        origin=origin,
        sha256=_sha256_file(origin),
        version=version,
        tasks=(name,),
    )
    _TASKS[name] = descriptor
    _TASK_SOURCES[name] = source
    _SOURCES.append(source)
    return descriptor


def _find_source(
    spec_or_origin: str, *, module_name: Optional[str] = None
) -> Optional[PluginSource]:
    for source in _SOURCES:
        if source.origin == spec_or_origin and spec_or_origin:
            return source
        if module_name is not None and source.module == module_name:
            return source
    return None


def _prepare_entry(spec: str) -> tuple[str, str, Optional[str]]:
    """Return ``(kind, module_or_path, origin)`` without executing the plugin."""
    if not isinstance(spec, str) or not spec.strip():
        raise ExtensionError("--plugin / load_plugins 条目必须是非空字符串")
    raw = spec.strip()
    looks_like_path = (
        raw.endswith(".py")
        or os.sep in raw
        or (os.altsep is not None and os.altsep in raw)
        or os.path.exists(os.path.expanduser(raw))
    )
    if looks_like_path:
        origin = _canonical_path(raw)
        if not os.path.isfile(origin):
            raise ExtensionError(
                f"插件文件不存在: {spec!r}",
                hint="显式传入存在的 .py 文件路径；配置/数据/checkpoint 不会触发插件导入",
            )
        return "file", origin, origin
    if not raw.replace(".", "").replace("_", "").isalnum():
        raise ExtensionError(f"非法插件模块名: {spec!r}")
    try:
        found = importlib.util.find_spec(raw)
    except (ImportError, AttributeError, ValueError) as exc:
        raise ExtensionError(f"无法解析插件模块 {spec!r}: {exc}") from exc
    if found is None:
        raise ExtensionError(
            f"插件模块不存在: {spec!r}",
            hint="使用显式可导入模块名或 .py 文件路径；不从配置/checkpoint 推断",
        )
    origin = None
    if found.origin and os.path.isfile(found.origin):
        origin = _canonical_path(found.origin)
    elif found.submodule_search_locations:
        origin = _canonical_path(list(found.submodule_search_locations)[0])
    return "module", raw, origin


def _load_entry(entry: tuple[str, str, Optional[str]], stage: _Stage) -> Optional[PluginSource]:
    kind, target, origin = entry
    if origin and _find_source(origin, module_name=None) is not None:
        return None
    if kind == "module":
        existing = _find_source("", module_name=target)
        if existing is not None:
            return None
    if kind == "file":
        assert origin is not None
        module_name = "_dvisionix_plugin_" + hashlib.sha256(origin.encode("utf-8")).hexdigest()[:12]
        module = sys.modules.get(module_name)
        was_present = module is not None
        if module is None:
            info = importlib.util.spec_from_file_location(module_name, origin)
            if info is None or info.loader is None:
                raise ExtensionError(f"无法为插件文件构造加载器: {origin}")
            module = importlib.util.module_from_spec(info)
            sys.modules[module_name] = module
            try:
                info.loader.exec_module(module)
            except Exception as exc:  # noqa: BLE001
                if not was_present:
                    sys.modules.pop(module_name, None)
                raise ExtensionError(
                    f"插件文件导入失败: {origin}（{type(exc).__name__}: {exc}）",
                    hint="插件顶层代码抛错；框架已丢弃本次暂存注册；插件自身的 Python 副作用不保证回滚",
                ) from exc
        else:
            # Module was imported earlier but not committed (e.g. failed load):
            # do not silently assume it registered; re-execute is unsafe, so fail
            # with an explicit hint rather than pretending success.
            raise ExtensionError(
                f"插件模块已存在但尚未注册: {module_name}",
                hint="移除失败的模块残留或改用新进程；框架只回滚扩展注册表",
            )
        if not was_present:
            stage.imported_modules.append((module_name, False))
        loaded_module = module
    else:
        module_name = target
        was_present = module_name in sys.modules
        try:
            loaded_module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001
            if not was_present:
                sys.modules.pop(module_name, None)
            raise ExtensionError(
                f"插件模块导入失败: {module_name}（{type(exc).__name__}: {exc}）",
                hint="插件顶层代码抛错；框架已丢弃本次暂存注册；插件自身的 Python 副作用不保证回滚",
            ) from exc
        if not was_present:
            stage.imported_modules.append((module_name, False))
    if origin is None:
        module_file = getattr(loaded_module, "__file__", None)
        if isinstance(module_file, str) and module_file:
            origin = _canonical_path(module_file)
    digest = _sha256_file(origin)
    version = getattr(loaded_module, "__version__", None)
    if not isinstance(version, str) or not version:
        version = None
    # Capture registrations performed during this import.
    task_names: list[str] = []
    for task_name, descriptor in stage.descriptors.items():
        if task_name not in stage.task_sources:
            task_names.append(task_name)
    if not task_names and not getattr(loaded_module, "__dvisionix_plugin_no_tasks__", False):
        if not was_present:
            sys.modules.pop(getattr(loaded_module, "__name__", module_name), None)
        raise ExtensionError(
            f"插件 {target!r} 未注册任何扩展任务",
            hint="插件模块顶层必须显式调用 register_task(TaskDescriptor(...))；"
            "不从配置/数据/checkpoint 推断扩展",
        )
    source_version = version
    if source_version is None and task_names:
        source_version = stage.descriptors[task_names[0]].version
    source = PluginSource(
        spec=target,
        kind=kind,
        module=str(getattr(loaded_module, "__name__", module_name)),
        origin=origin,
        sha256=digest,
        version=source_version or "unversioned",
        tasks=tuple(task_names),
    )
    stage.sources.append(source)
    for task_name in task_names:
        stage.task_sources[task_name] = source
    return source


def load_plugins(plugins: Sequence[str] | str) -> tuple[PluginSource, ...]:
    """Explicitly authorize and load plugins in one transactional operation.

    Args:
        plugins: module names or ``.py`` file paths (a single string is allowed
            for convenience).  CLI passes repeated ``--plugin`` values.

    Returns:
        Loaded/touched entry sources in first-seen unique order.  Duplicate
        entries (same module/file via equivalent canonical origin) are deduped.

    Raises:
        ExtensionError: malformed/duplicate/conflicting registration or import
            failure.  All registrations staged by this call are discarded and
            previously committed registrations remain unchanged.  The trusted
            plugin's own Python side effects are not rolled back/sandboxed.
    """
    if plugins is None:
        return ()
    specs = [plugins] if isinstance(plugins, str) else list(plugins)
    if not specs:
        return ()
    if _STAGE.get() is not None:
        raise ExtensionError("load_plugins 不支持嵌套调用")
    stage = _Stage()
    token = _STAGE.set(stage)
    result: list[PluginSource] = []
    seen_origins: set[str] = set()
    seen_modules: set[str] = set()
    try:
        for raw in specs:
            entry = _prepare_entry(raw)
            kind, target, origin = entry
            if origin:
                if origin in seen_origins:
                    continue
                seen_origins.add(origin)
            else:
                if target in seen_modules:
                    continue
                seen_modules.add(target)
            existing = _find_source(origin or "", module_name=target if kind == "module" else None)
            if existing is not None:
                result.append(existing)
                continue
            loading = _LoadingContext(
                spec=target,
                kind=kind,
                module=target,
                origin=origin,
            )
            load_token = _CURRENT_LOADING.set(loading)
            try:
                new_source = _load_entry(entry, stage)
            finally:
                _CURRENT_LOADING.reset(load_token)
            if new_source is not None:
                result.append(new_source)
        # Commit atomically after every plugin succeeded and registered.
        for name, descriptor in stage.descriptors.items():
            _TASKS[name] = descriptor
        _TASK_SOURCES.update(stage.task_sources)
        _SOURCES.extend(stage.sources)
    except Exception:
        # Discard staged registrations; committed tables were never touched.
        # Best-effort cleanup of plugin entry modules imported by this failed call
        # (framework-owned entry modules only; arbitrary helper/side effects are not
        # rolled back and no sandbox is claimed).
        for module_name, was_present in reversed(stage.imported_modules):
            if not was_present:
                sys.modules.pop(module_name, None)
        raise
    finally:
        _STAGE.reset(token)
    return tuple(result)


# ---------------------------------------------------------------------------
# Internal lookups used by assembly/tools (not part of public authorization API)
# ---------------------------------------------------------------------------


def _get_descriptor(name: str) -> Optional[TaskDescriptor]:
    return _TASKS.get(name)


def _is_extension_task(name: str) -> bool:
    return name in _TASKS


def _sources_for_task(name: str) -> tuple[PluginSource, ...]:
    source = _TASK_SOURCES.get(name)
    return (source,) if source is not None else ()


def _all_loaded_sources() -> tuple[PluginSource, ...]:
    seen: list[PluginSource] = []
    for source in _SOURCES:
        if source not in seen:
            seen.append(source)
    return tuple(seen)


def _task_capability_error(descriptor: TaskDescriptor, operation: str) -> None:
    """Raise ExtensionError if the requested operation lacks a required action."""
    actions = descriptor.actions
    if operation == "train":
        missing = []
        if actions.training_step is None:
            missing.append("training_step")
        if actions.validation_step is None:
            missing.append("validation_step")
        if actions.build_dataset is None:
            missing.append("build_dataset")
        if missing:
            raise ExtensionError(
                f"扩展任务 {descriptor.name!r} 缺少训练所需动作: {missing}",
                hint="声明 TaskActions.training_step / validation_step / build_dataset 后再训练",
            )
    elif operation == "evaluate":
        missing = []
        if actions.validation_step is None:
            missing.append("validation_step")
        if actions.build_dataset is None:
            missing.append("build_dataset")
        if actions.make_evaluator is None:
            missing.append("make_evaluator")
        if missing:
            raise ExtensionError(
                f"扩展任务 {descriptor.name!r} 缺少评估所需动作: {missing}",
                hint="独立 evaluate 需要 validation_step/build_dataset/make_evaluator；"
                "仅训练任务可不实现 evaluator，但不得调用 evaluate",
            )
    elif operation == "predict":
        if actions.predict is None:
            raise ExtensionError(
                f"扩展任务 {descriptor.name!r} 未声明 predict 动作，拒绝推理",
                hint="S1-T 不承诺任意扩展推理；如需推理请实现并显式声明 predict",
            )
    elif operation == "export":
        if actions.export is None:
            raise ExtensionError(
                f"扩展任务 {descriptor.name!r} 未声明 export 动作，拒绝导出",
                hint="S1-T 不承诺任意扩展导出；如需导出请实现并显式声明 export",
            )
    else:  # pragma: no cover - internal misuse
        raise ExtensionError(f"未知扩展操作: {operation!r}")


def _reset_for_tests() -> None:
    """Private test helper: clear extension registries (not a public API)."""
    _TASKS.clear()
    _TASK_SOURCES.clear()
    _SOURCES.clear()
    for name in list(sys.modules):
        if name.startswith("_dvisionix_plugin_"):
            sys.modules.pop(name, None)
