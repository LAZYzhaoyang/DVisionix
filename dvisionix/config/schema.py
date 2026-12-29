# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 配置 schema 校验（无 torch 依赖；组件子键按注册表动态校验）。
"""配置 schema 校验（无 torch 依赖）。

- 校验必填/类型/取值，错误抛 ValueError（历史语义）；
- 顶层 / training / checkpoint / early_stopping / ema 的未知键返回告警（避免"配了没生效"）；
- ``model`` / ``data`` / ``loss`` / ``metrics`` 的未知键抛 :class:`ConfigError`
  （BUG-049：这些 section 的子键拼错此前完全静默）；
- 白名单键必须有消费点（BUG-050）：``checkpoint.*`` 全部接线到 ``ModelCheckpoint``，
  ``training.pretrained_backbone`` 兼容旧位置并给迁移提示，``data.max_boxes`` 接入合成
  检测数据；无消费点的 ``data.return_meta`` 从白名单移除并抛 :class:`ConfigError`；
- 组件子键用**动态白名单**：按 ``type``/``name`` 从注册表取目标类，用
  ``inspect.signature`` 得到可接受参数；``backbone``/``neck``/``head``/``heads``/
  ``aux_head`` 与骨干 ``stages`` 内的 layer 递归校验。组件类声明 ``**kwargs`` 时
  未知键只告警（避免误伤合法扩展），模型段本身不接受 ``**kwargs`` 兜底；
- 对便捷别名（learning_rate/weight_decay）给出迁移提示。

注册表依赖：``config`` 是底层模块，不在 import 期依赖上层子包；首次校验时按需
import 官方组件子包（``dvisionix.models`` / ``dvisionix.metrics``）填充注册表，
因此直接调用 ``Config.validate_schema()`` 也能做组件级校验（训练入口本身必然已导入，
无额外开销）。注册表为空（如组件子包 import 失败）时跳过参数级校验，避免误报。

用法：
    warnings = validate_schema(cfg.to_dict(), task_type=cfg.task_type)
    for w in warnings: logger.warning(w)
"""

import inspect
from typing import Any, Dict, List, Optional, Sequence

from ..errors import ConfigError

KNOWN_TOP_LEVEL = {
    "experiment_name",
    "task_type",
    "model",
    "data",
    "training",
    "checkpoint",
    "loss",
    "metrics",
    "task",
    "work_dir",
    "resume",
}

TRAINING_KEYS = {
    "num_epochs",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "optimizer",
    "scheduler",
    "device",
    "num_workers",
    "seed",
    "strategy",
    "devices",
    "amp",
    "accumulate_grad_batches",
    "gradient_clip_val",
    "log_interval",
    "early_stopping",
    "ema",
    "resume_from",
    "find_unused_parameters",
    # BUG-050：旧位置兼容。tools/train.py 仍读取 training.pretrained_backbone
    # （新位置是 model.pretrained_backbone）；登记进白名单避免误报「未知键」，
    # 同时由 validate_schema 给出迁移提示。
    "pretrained_backbone",
    # 性能开关（base.yaml 默认提供；v1.0.0 漏登记，导致每次运行都被打出
    # 「未知 training 配置键」的误导性告警）
    "compile",
    "channels_last",
    "export_best_onnx",
    "non_blocking",
    "pin_memory",
    "persistent_workers",
    "prefetch_factor",
}

#: 与 ``dvisionix.training.callbacks.ModelCheckpoint`` 的构造参数一一对应（BUG-050：
#: 此前只接线前 5 个键，``filename``/``save_every_n_epochs``/``max_epoch_checkpoints``
#: 写了只被告警忽略）。
CHECKPOINT_KEYS = {
    "save_dir",
    "monitor",
    "mode",
    "save_best_only",
    "save_last",
    "filename",
    "save_every_n_epochs",
    "max_epoch_checkpoints",
}

EARLY_STOPPING_KEYS = {
    "enabled",
    "monitor",
    "mode",
    "patience",
    "min_delta",
    "restore_best_weights",
}

# 训练任务类型的**唯一权威来源**：schema 校验与训练入口（tools/train.py）共用同一份。
# 注意：这与 models/base.py 的 TASK_TYPES 是**不同概念** ——
# 前者是「训练任务」类型，后者是 BaseModel 自声明的「模型任务」类型（无 simclr）。
TASK_TYPES = (
    "classification",
    "detection",
    "segmentation",
    # 路由式多任务分类：<任务>/<类别>/*.jpg，每任务一个分类头（P3）
    "multi_task_classification",
    "simclr",
)

_INT_KEYS = ("num_epochs", "batch_size", "num_workers", "log_interval", "accumulate_grad_batches")
_NUM_KEYS = ("learning_rate", "weight_decay")
# 允许为 null 的数值键（null 表示关闭该能力）
_OPTIONAL_NUM_KEYS = ("gradient_clip_val",)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# ---------------------------------------------------------------------------
# model / data / loss / metrics 子键校验（BUG-049）
# ---------------------------------------------------------------------------

#: ``model`` 段的静态结构键：组件装配约定 + 训练入口消费的键。
#: 组件专属参数由注册表里的目标类构造签名动态提供，不在本集合内。
MODEL_KEYS = {
    # 注册表选择键（``_name_``；``name`` 仅在值已注册时作为兼容选择键，见校验函数）
    "type",
    "_name_",
    # 模型基类/装配器约定的结构键
    "task_type",
    "input_style",
    # 嵌套组件配置
    "backbone",
    "neck",
    "head",
    "heads",
    "aux_head",
    # 训练入口读取的键（BUG-050）；不是模型构造参数
    "pretrained_backbone",
}

#: ``data`` 段的键：消费点见 ``contracts/01-config.md`` 与 ``tools/train.py::build_data``。
DATA_KEYS = {
    "dataset",
    "spec",
    "root",
    "image_size",
    "split",
    "image_set",
    "year",
    "download",
    "num_samples",
    "val_samples",
    # 合成检测数据：每样本随机 1..max_boxes 个框（BUG-050 接线；未写默认 1）
    "max_boxes",
    "synthetic",
    # 注意：``return_meta`` 不是训练配置键（训练入口不消费），已从白名单移除并在
    # _validate_data_section 给出编程 API 提示（BUG-050）。
    # tools/infer.py 的类别名 / 可视化；mean/std 由训练/导出/推理共用解析（BUG-045）
    "classes",
    "mean",
    "std",
}

#: ``model`` 段里「值是嵌套组件配置」的键 -> 注册表类别名。
_MODEL_COMPONENT_KEYS = {
    "backbone": "backbones",
    "neck": "necks",
    "head": "heads",
    "aux_head": "heads",
}

#: 组件类别 -> 人类可读标签（报错/hint 用）。
_COMPONENT_LABELS = {
    "models": "模型",
    "backbones": "骨干",
    "necks": "颈部",
    "heads": "头",
    "layers": "层",
    "losses": "损失",
    "metrics": "指标",
}

#: 多任务分类的 ``model.heads`` 是 ``{任务名: 头配置}`` 映射；未写 ``type`` 时默认 ``cls_head``。
_HEADS_DEFAULT_TYPE = "cls_head"


#: 组件注册表的官方提供者：注册表在对应子包 import 时填充。
#: ``config`` 是底层模块，不在 import 期依赖上层子包；只在**首次校验**时按需加载，
#: 保证直接调用 ``Config.validate_schema()`` 也能做组件级子键校验（BUG-049）。
_REGISTRY_PROVIDER_MODULES = ("dvisionix.models", "dvisionix.metrics")
_registry_providers_loaded = False


def _load_registries() -> Dict[str, Any]:
    """读取组件注册表；首次调用时按需 import 官方组件子包填充注册表。

    注册表对象本身来自 ``dvisionix.registry``（底层基础设施，无 torch 依赖）；
    需要组件构造签名时才会加载官方组件子包（训练入口早已导入，无额外开销）。
    """
    try:
        from ..registry import BACKBONES, HEADS, LAYERS, LOSSES, METRICS, MODELS, NECKS
    except ImportError:  # pragma: no cover - registry 是硬依赖
        return {}
    global _registry_providers_loaded
    if not _registry_providers_loaded:
        import importlib

        for module_name in _REGISTRY_PROVIDER_MODULES:
            try:
                importlib.import_module(module_name)
            except ImportError:  # pragma: no cover - 硬依赖缺失时退化为不校验
                continue
        _registry_providers_loaded = True
    return {
        "models": MODELS,
        "backbones": BACKBONES,
        "necks": NECKS,
        "heads": HEADS,
        "layers": LAYERS,
        "losses": LOSSES,
        "metrics": METRICS,
    }


def _registry_ready(registries: Dict[str, Any], category: str) -> bool:
    """该类别注册表是否已加载（加载后至少有一个内置组件）。"""
    registry = registries.get(category)
    return registry is not None and len(registry) > 0


def _component_signature(target: Any) -> tuple[Optional[set], bool]:
    """返回 (构造参数名集合, 是否接受 ``**kwargs``)；无法解析签名时返回 ``(None, False)``。"""
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):  # pragma: no cover - 内建/包装可调用对象
        return None, False
    names = {
        name
        for name, parameter in parameters.items()
        if parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }
    has_var_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    return names, has_var_kwargs


def _closest_key(key: str, candidates: Sequence[str]) -> Optional[str]:
    """返回拼写最接近的候选键（用于报错 hint）；无相近项时返回 None。"""
    from difflib import get_close_matches

    matches = get_close_matches(key, sorted(set(candidates)), n=1, cutoff=0.6)
    return matches[0] if matches else None


def _unknown_key_error(
    path: str, key: str, allowed: Sequence[str], *, extra_hint: str = ""
) -> None:
    """未知子键统一抛 ``ConfigError``（消息含点号路径，hint 含合法键与拼写建议）。"""
    full_path = f"{path}.{key}"
    suggestion = _closest_key(key, allowed)
    hint = f"合法键: {sorted(set(allowed))}"
    if suggestion:
        hint = f"是否想写 {suggestion!r}？" + hint
    if extra_hint:
        hint = f"{hint}；{extra_hint}"
    raise ConfigError(f"{full_path} 不是合法配置键", hint=hint)


def _unknown_key_warning(path: str, key: str, component: str) -> str:
    """``**kwargs`` 组件里未知键只告警（可能是有意扩展参数，无法静态判定）。"""
    return (
        f"{path}.{key} 不是组件 {component!r} 的构造参数（该类接受 **kwargs，"
        "按扩展参数处理；内置逻辑不会消费它，拼写错误会静默失效）"
    )


def _get_registered(registry: Any, name: Any, path: str, label: str) -> Any:
    """从注册表取组件；未注册/类型非法时抛 ``ConfigError`` 并列出注册名。"""
    if not isinstance(name, str):
        raise ConfigError(
            f"{path} 的组件类型必须是字符串（当前为 {type(name).__name__}）",
            hint=f"例如 {path}: {{type: <已注册{label}名>, ...}}",
        )
    if name not in registry:
        registered = sorted(registry.keys())
        shown = ", ".join(registered[:60]) + (" ..." if len(registered) > 60 else "")
        raise ConfigError(
            f"{path} 引用了未注册的{label}: {name!r}",
            hint=f"已注册{label}: {shown}",
        )
    return registry.get(name)


def _resolve_selector(cfg: Dict[str, Any], path: str, registry: Any, label: str) -> str:
    """解析组件选择键：``type`` / ``_name_``；注册名形式的 ``name`` 作兼容写法。"""
    if "type" in cfg:
        selector = cfg["type"]
    elif "_name_" in cfg:
        selector = cfg["_name_"]
    elif isinstance(cfg.get("name"), str) and cfg["name"] in registry:
        selector = cfg["name"]
    else:
        raise ConfigError(
            f'{path} 缺少组件选择键 "type"',
            hint=f"组件配置必须显式写 type，例如 {path}: {{type: <已注册{label}名>, ...}}；"
            f"（旧写法 _name_ 或已注册名形式的 name 仍兼容）",
        )
    return selector


def _check_component_params(
    cfg: Dict[str, Any],
    path: str,
    target: Any,
    selector: str,
    warnings: List[str],
    *,
    strict_kwargs: bool = False,
    extra_allowed: Sequence[str] = (),
) -> None:
    """按目标类构造签名校验配置键；``**kwargs`` 组件未知键只告警（除非 strict）。"""
    params, has_var_kwargs = _component_signature(target)
    if params is None:  # pragma: no cover - 无法解析签名时退化为不校验
        return
    allowed = set(params) | {"type", "_name_"} | set(extra_allowed)
    unknown = [key for key in cfg if key not in allowed]
    if not unknown:
        return
    if has_var_kwargs and not strict_kwargs:
        for key in unknown:
            warnings.append(_unknown_key_warning(path, key, selector))
        return
    _unknown_key_error(
        path,
        unknown[0],
        allowed,
        extra_hint=f"组件 {selector!r} 的构造签名不支持该键（非法时会在构建期以 TypeError 崩溃）",
    )


def _validate_component(
    cfg: Any,
    path: str,
    registry: Any,
    label: str,
    warnings: List[str],
    *,
    default_type: Optional[str] = None,
) -> None:
    """校验一份嵌套组件配置（dict + 选择器 + 构造参数）。"""
    if not isinstance(cfg, dict):
        raise ConfigError(
            f"{path} 必须是组件配置字典（当前为 {type(cfg).__name__}）",
            hint=f"例如 {path}: {{type: <已注册{label}名>, ...}}",
        )
    has_selector = (
        "type" in cfg
        or "_name_" in cfg
        or (isinstance(cfg.get("name"), str) and cfg["name"] in registry)
    )
    if not has_selector and default_type is not None:
        # 兼容语义：多任务分类 heads 值未写 type 时默认 cls_head
        cfg = {**cfg, "type": default_type}
    selector = _resolve_selector(cfg, path, registry, label)
    target = _get_registered(registry, selector, path, label)
    # ``name`` 只有在充当兼容选择键时才放行（它是某些组件的真实构造参数时由签名放行）
    extra_allowed = ("name",) if "type" not in cfg and "_name_" not in cfg else ()
    _check_component_params(cfg, path, target, selector, warnings, extra_allowed=extra_allowed)


def _validate_stages(stages: Any, path: str, registry: Any, warnings: List[str]) -> None:
    """校验 ``SequentialBackbone.stages`` 里的 layer 配置（递归 LAYERS）。"""
    if stages is None:
        return
    if not isinstance(stages, (list, tuple)):
        raise ConfigError(
            f"{path} 必须是列表（当前为 {type(stages).__name__}）",
            hint="stages 写法：[[{type: conv_norm_act, ...}, ...], ...] 或 [{type: ..., ...}, ...]",
        )
    for stage_index, stage in enumerate(stages):
        stage_path = f"{path}[{stage_index}]"
        if isinstance(stage, (list, tuple)):
            for layer_index, layer in enumerate(stage):
                _validate_component(
                    layer,
                    f"{stage_path}[{layer_index}]",
                    registry,
                    _COMPONENT_LABELS["layers"],
                    warnings,
                )
        else:
            _validate_component(stage, stage_path, registry, _COMPONENT_LABELS["layers"], warnings)


def _validate_model_section(model: Any, warnings: List[str], registries: Dict[str, Any]) -> None:
    """校验 ``model`` 段：静态结构键 + 目标模型构造签名 + 嵌套组件递归。"""
    if model is None:
        return
    if not isinstance(model, dict):
        raise ConfigError(
            f"model 必须是 dict（当前为 {type(model).__name__}）",
            hint="在 YAML 中写 model: {type: <模型注册名>, num_classes: N, ...}",
        )
    if not _registry_ready(registries, "models"):
        return  # 注册表未加载：跳过组件参数级校验，避免轻量脚本误报
    models_registry = registries["models"]
    selector = _resolve_selector(model, "model", models_registry, "模型")
    target = _get_registered(models_registry, selector, "model", "模型")
    # 模型段不接受 **kwargs 兜底：第一方模型的 **kwargs 会静默丢弃未知键（BUG-049 根因）
    extra_allowed = set(MODEL_KEYS)
    if "type" not in model and "_name_" not in model:
        extra_allowed.add("name")  # 旧写法：``model: {name: linear_classifier}``
    _check_component_params(
        model,
        "model",
        target,
        selector,
        warnings,
        strict_kwargs=True,
        extra_allowed=extra_allowed,
    )
    # 嵌套组件（backbone/neck/head/aux_head）逐个按对应注册表校验
    for key, category in _MODEL_COMPONENT_KEYS.items():
        component_cfg = model.get(key)
        if component_cfg is None or not _registry_ready(registries, category):
            continue
        _validate_component(
            component_cfg,
            f"model.{key}",
            registries[category],
            _COMPONENT_LABELS[category],
            warnings,
        )
        # 骨干的 stages 内是 LAYERS 注册表里的 layer 配置，继续递归
        if key == "backbone" and isinstance(component_cfg, dict):
            layers_registry = registries.get("layers")
            if layers_registry is not None and len(layers_registry) > 0:
                _validate_stages(
                    component_cfg.get("stages"), "model.backbone.stages", layers_registry, warnings
                )
    heads = model.get("heads")
    if heads is not None:
        if not isinstance(heads, dict):
            raise ConfigError(
                f"model.heads 必须是 {{任务名: 头配置}} 映射（当前为 {type(heads).__name__}）",
                hint="例如 heads: {licence: {type: cls_head, num_classes: 3}}",
            )
        if _registry_ready(registries, "heads"):
            for task_name, head_cfg in heads.items():
                _validate_component(
                    head_cfg,
                    f"model.heads.{task_name}",
                    registries["heads"],
                    _COMPONENT_LABELS["heads"],
                    warnings,
                    default_type=_HEADS_DEFAULT_TYPE,
                )


def _validate_data_section(data: Any) -> None:
    """校验 ``data`` 段键集合（数据源选择 + 预处理元数据）。"""
    if data is None:
        return
    if not isinstance(data, dict):
        raise ConfigError(
            f"data 必须是 dict（当前为 {type(data).__name__}）",
            hint="在 YAML 中写 data: {dataset: ..., root: ..., image_size: N}",
        )
    if "return_meta" in data:
        raise ConfigError(
            "data.return_meta 不是训练配置键（训练入口不消费该键，写了不会生效）",
            hint="return_meta 是数据集构造参数：编程 API 请用 BaseDataset/CustomDataset(..., return_meta=True)；"
            "配置文件请删除 data.return_meta（BUG-050）",
        )
    unknown = [key for key in data if key not in DATA_KEYS]
    if unknown:
        _unknown_key_error(
            "data",
            unknown[0],
            DATA_KEYS,
            extra_hint="data 段只接收数据源/预处理相关键（消费点见 contracts/01-config.md）",
        )


def _validate_loss_section(loss: Any, warnings: List[str], registries: Dict[str, Any]) -> None:
    """校验 ``loss`` 段：dict/str 单条、list 多损失组合逐项做动态白名单校验。"""
    if loss is None:
        return
    if not _registry_ready(registries, "losses"):
        return
    registry = registries["losses"]
    label = _COMPONENT_LABELS["losses"]

    def _check_item(spec: Any, path: str) -> None:
        if isinstance(spec, str):
            _get_registered(registry, spec, path, label)
            return
        if isinstance(spec, dict):
            _validate_component(spec, path, registry, label, warnings)
            return
        raise ConfigError(
            f"{path} 必须是损失配置字典或注册名字符串（当前为 {type(spec).__name__}）",
            hint="多损失写法：loss: [{type: cross_entropy, weight: 1.0}, ...]",
        )

    if isinstance(loss, (list, tuple)):
        for index, item in enumerate(loss):
            _check_item(item, f"loss[{index}]")
    else:
        _check_item(loss, "loss")


def _validate_metrics_section(
    metrics: Any, warnings: List[str], registries: Dict[str, Any]
) -> None:
    """校验 ``metrics`` 段：兼容 BUG-030 的 list / 单 dict / 映射 dict / str 形态。"""
    if metrics is None:
        return
    if not _registry_ready(registries, "metrics"):
        return
    registry = registries["metrics"]
    label = _COMPONENT_LABELS["metrics"]

    def _check_mapping_spec(mapping: Dict[str, Any], path: str) -> None:
        for name, params in mapping.items():
            metric_path = f"{path}.{name}"
            target = _get_registered(registry, name, metric_path, label)
            if params is None:
                params = {}
            if not isinstance(params, dict):
                raise ConfigError(
                    f"{metric_path} 的参数必须是字典或 null（当前为 {type(params).__name__}）",
                    hint=f"映射形式：metrics: {{{name}: {{...}}}}；单条指标请写 {{type: {name}, ...}}",
                )
            # 映射形式的键已经是指标注册名，参数里不再需要 type；仍允许（由 MetricCollection 二次校验）
            _check_component_params(params, metric_path, target, name, warnings)

    def _check_spec(spec: Any, path: str) -> None:
        if isinstance(spec, str):
            _get_registered(registry, spec, path, label)
            return
        if not isinstance(spec, dict):
            raise ConfigError(
                f"{path} 必须是指标配置字典或注册名字符串（当前为 {type(spec).__name__}）",
                hint="指标写法：[{type: accuracy}, {f1_score: {average: macro}}]",
            )
        if "type" in spec or "_name_" in spec:
            _validate_component(spec, path, registry, label, warnings)
            return
        _check_mapping_spec(spec, path)

    if isinstance(metrics, (list, tuple)):
        for index, item in enumerate(metrics):
            _check_spec(item, f"metrics[{index}]")
    else:
        _check_spec(metrics, "metrics")


def validate_schema(config: Dict[str, Any], task_type: Optional[str] = None) -> List[str]:
    """校验配置字典，返回未知键/别名等告警列表；类型/取值错误抛 ValueError。"""
    warnings: List[str] = []

    if not isinstance(config, dict):
        raise ValueError("配置必须是 dict")

    for key in config:
        if key not in KNOWN_TOP_LEVEL:
            warnings.append(f"未知顶层配置键: '{key}'（将被忽略）")

    if task_type is not None and task_type not in TASK_TYPES:
        raise ValueError(f"未知 task_type: {task_type!r}（可选: {TASK_TYPES}）")

    # ---------------- training ----------------
    training = config.get("training", {})
    if not isinstance(training, dict):
        raise ValueError("training 必须是 dict")

    for key in training:
        if key not in TRAINING_KEYS:
            warnings.append(f"未知 training 配置键: '{key}'（将被忽略）")

    if "pretrained_backbone" in training:
        # BUG-050：旧位置仍兼容读取（tools/train.py 优先 model.pretrained_backbone）
        warnings.append(
            "training.pretrained_backbone 为旧位置（仍兼容读取）；新配置请迁移到 "
            "model.pretrained_backbone（两者同时存在时 model.pretrained_backbone 生效）"
        )

    for key in _INT_KEYS:
        if key in training and not _is_int(training[key]):
            raise ValueError(f"training.{key} 必须是整数，当前: {training[key]!r}")
    for key in _NUM_KEYS:
        if key in training and not _is_num(training[key]):
            raise ValueError(f"training.{key} 必须是数字，当前: {training[key]!r}")
    for key in _OPTIONAL_NUM_KEYS:
        if key in training and training[key] is not None and not _is_num(training[key]):
            raise ValueError(f"training.{key} 必须是数字或 null，当前: {training[key]!r}")

    if training.get("accumulate_grad_batches", 1) < 1:
        raise ValueError("training.accumulate_grad_batches 必须 >= 1")

    devices = training.get("devices")
    if devices is not None:
        if not isinstance(devices, list) or not all(_is_int(d) for d in devices):
            raise ValueError("training.devices 必须是整数列表（如 [0, 1]）或 null")

    # 别名提示：learning_rate/weight_decay 与 optimizer.lr/weight_decay 同时存在
    optimizer = training.get("optimizer")
    if isinstance(optimizer, dict) and "learning_rate" in training and "lr" in optimizer:
        warnings.append(
            "training.learning_rate 与 training.optimizer.lr 同时存在，optimizer.lr 生效（learning_rate 为便捷别名）"
        )
    if isinstance(optimizer, dict) and "weight_decay" in training and "weight_decay" in optimizer:
        warnings.append(
            "training.weight_decay 与 training.optimizer.weight_decay 同时存在，optimizer.weight_decay 生效（weight_decay 为便捷别名）"
        )

    # ---------------- checkpoint ----------------
    checkpoint = config.get("checkpoint", {})
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint 必须是 dict")
    for key in checkpoint:
        if key not in CHECKPOINT_KEYS:
            warnings.append(f"未知 checkpoint 配置键: '{key}'（将被忽略）")
    mode = checkpoint.get("mode")
    if mode is not None and mode not in ("min", "max"):
        raise ValueError("checkpoint.mode 必须是 'min' 或 'max'")
    filename = checkpoint.get("filename")
    if filename is not None and not isinstance(filename, str):
        raise ValueError(f"checkpoint.filename 必须是字符串或 null，当前: {filename!r}")
    for key in ("save_every_n_epochs", "max_epoch_checkpoints"):
        if key in checkpoint and checkpoint[key] is not None:
            value = checkpoint[key]
            if not _is_int(value) or value < 1:
                raise ValueError(f"checkpoint.{key} 必须是正整数或 null，当前: {value!r}")

    # ---------------- early_stopping ----------------
    es = training.get("early_stopping", {})
    if not isinstance(es, dict):
        raise ValueError("training.early_stopping 必须是 dict")
    for key in es:
        if key not in EARLY_STOPPING_KEYS:
            warnings.append(f"未知 early_stopping 配置键: '{key}'（将被忽略）")
    es_mode = es.get("mode")
    if es_mode is not None and es_mode not in ("min", "max"):
        raise ValueError("training.early_stopping.mode 必须是 'min' 或 'max'")

    # ---------------- ema ----------------
    ema = training.get("ema", {})
    if not isinstance(ema, dict):
        raise ValueError("training.ema 必须是 dict")
    ema_decay = ema.get("decay")
    if ema_decay is not None and not (_is_num(ema_decay) and 0.0 < ema_decay < 1.0):
        raise ValueError(f"training.ema.decay 必须在 (0, 1) 区间内，当前: {ema_decay!r}")

    # ---------------- model / data ----------------
    model = config.get("model", {})
    if isinstance(model, dict) and "num_classes" in model and not _is_int(model["num_classes"]):
        raise ValueError("model.num_classes 必须是整数")

    data = config.get("data", {})
    if isinstance(data, dict) and "image_size" in data and not _is_int(data["image_size"]):
        raise ValueError("data.image_size 必须是整数")
    if isinstance(data, dict) and "max_boxes" in data:
        max_boxes = data["max_boxes"]
        if not _is_int(max_boxes) or max_boxes < 1:
            raise ValueError(f"data.max_boxes 必须是 >= 1 的整数，当前: {max_boxes!r}")

    # ---------------- model / data / loss / metrics 子键（BUG-049） ----------------
    # 组件专属参数用注册表 + 构造签名做动态白名单；注册表未加载时跳过（见模块 docstring）。
    registries = _load_registries()
    _validate_model_section(model, warnings, registries)
    _validate_data_section(data)
    _validate_loss_section(config.get("loss"), warnings, registries)
    _validate_metrics_section(config.get("metrics"), warnings, registries)

    return warnings


__all__ = ["validate_schema"]
