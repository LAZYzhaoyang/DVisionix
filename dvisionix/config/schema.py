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
    # S1-R：仅 retrieval 配置允许的结构性公开键（非 retrieval 仍按旧语义告警忽略）
    "export",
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

#: S1-M 新模型/新组合的递归校验元数据（仅用于 ``model`` 段内新类型，
#: 不改变任何既有组件/配置的校验语义）。
_S1_ROLE_CATEGORIES = {
    "backbone": "backbones",
    "neck": "necks",
    "head": "heads",
    "operator": "layers",
    "layer": "layers",
    "block": "layers",
    "adapter": "layers",
}
_S1_SEARCH_CATEGORIES = ("layers", "backbones", "necks", "heads")
_S1_INJECTABLE_PARAMS = ("in_channels", "in_channels_list", "in_features")
_S1_COMPOSITION_KINDS = {
    "identity": "identity",
    "Identity": "identity",
    "sequential": "sequential",
    "Sequential": "sequential",
    "repeat": "repeat",
    "Repeat": "repeat",
    "residual": "residual",
    "Residual": "residual",
    "parallel": "parallel",
    "Parallel": "parallel",
    "select": "select",
    "Select": "select",
    "add": "add",
    "Add": "add",
    "concat": "concat",
    "Concat": "concat",
    "select_level": "select_level",
    "SelectLevel": "select_level",
    "token_to_feature_map": "token_to_feature_map",
    "TokenToFeatureMap": "token_to_feature_map",
    "global_avg_pool": "global_avg_pool",
    "GlobalAvgPool": "global_avg_pool",
    "linear_projection": "linear_projection",
    "LinearProjection": "linear_projection",
    "l2_normalize": "l2_normalize",
    "L2Normalize": "l2_normalize",
}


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


def _s1_node_kind(selector: str, target: Any) -> Optional[str]:
    """新模型/新组合的类型分类；旧类型返回 ``None``。"""
    name = getattr(target, "__name__", "")
    if selector in ("chain_model", "ChainModel") or name == "ChainModel":
        return "chain_model"
    if selector in ("shared_tower_model", "SharedTowerModel") or name == "SharedTowerModel":
        return "shared_tower_model"
    if selector in ("embedding_model", "EmbeddingModel") or name == "EmbeddingModel":
        return "embedding_model"
    if selector in ("sequential_backbone", "SequentialBackbone") or name == "SequentialBackbone":
        return "existing_sequential_backbone"
    return _S1_COMPOSITION_KINDS.get(selector) or _S1_COMPOSITION_KINDS.get(name)


def _s1_resolve_node(
    cfg: Any,
    path: str,
    registries: Dict[str, Any],
    *,
    require_role: bool,
) -> tuple:
    """解析新受控节点 -> (category, selector, target, role)。

    仅校验 schema，不构造模块；角色/注册表选择规则与 composer 保持一致。
    """
    if not isinstance(cfg, dict):
        raise ConfigError(
            f"{path} 必须是组件配置字典（当前 {type(cfg).__name__}）",
            hint="新阶段写法: {role: <stage role>, type: <注册名>, ...}",
        )
    selector = cfg.get("type")
    if not isinstance(selector, str) or not selector.strip():
        raise ConfigError(
            f"{path} 缺少合法的 type（当前 {selector!r}）",
            hint="新阶段必须写 type；受控装配不使用 _name_/name 旧选择器",
        )
    role = cfg.get("role")
    if require_role and (not isinstance(role, str) or not role.strip()):
        raise ConfigError(
            f"{path} 缺少合法的 role（当前 {role!r}）",
            hint=f"chain_model 的 stages 必须显式写 role/type；可用 role: {sorted(_S1_ROLE_CATEGORIES)}",
        )
    if role is not None:
        if not isinstance(role, str) or role not in _S1_ROLE_CATEGORIES:
            raise ConfigError(
                f"{path} 的 role={role!r} 不适用于受控阶段",
                hint=f"可用 role: {sorted(_S1_ROLE_CATEGORIES)}；model 不能作为 stage",
            )
        category = _S1_ROLE_CATEGORIES[role]
    else:
        candidates = [
            category
            for category in _S1_SEARCH_CATEGORIES
            if _registry_ready(registries, category) and selector in registries[category]
        ]
        if not candidates:
            raise ConfigError(
                f"{path} 引用了未注册的受控组件: {selector!r}",
                hint="请检查 type 拼写，或补充 role；可用注册表: layers/backbones/necks/heads",
            )
        if len(candidates) > 1:
            raise ConfigError(
                f"{path} 的 type={selector!r} 同时存在于多个注册表，无法唯一解析",
                hint="请显式写 role 指定目标组件层",
            )
        category = candidates[0]
        role = "unknown"
    registry = registries.get(category)
    if registry is None or not _registry_ready(registries, category):
        # 注册表缺失时不做臆测：直接拒绝新受控配置，避免“校验通过但构建才炸”。
        raise ConfigError(
            f"{path}: 注册表 {category!r} 尚未加载，无法校验受控组件",
            hint="请先 import dvisionix.models 或使用 Config.validate_schema 的标准加载流程",
        )
    target = _get_registered(registry, selector, path, _COMPONENT_LABELS.get(category, category))
    entry_role = registry.role_of(selector) if hasattr(registry, "role_of") else None
    if role != "unknown" and entry_role is not None and entry_role != role:
        raise ConfigError(
            f"{path}: role={role!r} 与 {selector!r} 的注册角色 {entry_role!r} 不一致",
            hint="role 必须与注册条目角色一致（operator/block/adapter/backbone/neck/head/layer）",
        )
    return category, selector, target, role if role != "unknown" else (entry_role or "unknown")


def _s1_required_params(cfg: Dict[str, Any], target: Any, *, allow_injection: bool) -> List[str]:
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return []
    missing = []
    for name, parameter in parameters.items():
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if parameter.default is not inspect.Parameter.empty:
            continue
        if name in cfg:
            continue
        if allow_injection and name in _S1_INJECTABLE_PARAMS:
            continue
        missing.append(name)
    return missing


def _s1_require_mapping(value: Any, path: str, kind: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(
            f"{path} 必须是 {kind} 配置字典（当前 {type(value).__name__}）",
            hint="例如 {role: operator, type: conv2d, ...}",
        )
    return value


def _s1_require_list(value: Any, path: str, *, non_empty: bool = True) -> list:
    if not isinstance(value, (list, tuple)):
        raise ConfigError(
            f"{path} 必须是列表（当前 {type(value).__name__}）",
            hint="将阶段/分支写成 YAML 列表",
        )
    if non_empty and not value:
        raise ConfigError(f"{path} 不能为空列表", hint="至少提供一个阶段/分支")
    return list(value)


def _s1_validate_node(
    cfg: Any,
    path: str,
    warnings: List[str],
    registries: Dict[str, Any],
    *,
    require_role: bool,
    allow_injection: bool,
    seen: set,
    parent_role: Optional[str] = None,
    expected_category: Optional[str] = None,
) -> None:
    """递归校验新受控节点：结构键、嵌套键、必需参数、角色与配置环。"""
    if id(cfg) in seen:
        raise ConfigError(
            f"{path}: 检测到配置环（同一配置对象在嵌套路径中重复引用）",
            hint="新装配不支持递归/循环配置；请展开为无环结构",
        )
    if not isinstance(cfg, dict):
        raise ConfigError(
            f"{path} 必须是组件配置字典（当前 {type(cfg).__name__}）",
            hint="新阶段写法: {role: <stage role>, type: <注册名>, ...}",
        )
    seen.add(id(cfg))
    try:
        category, selector, target, node_role = _s1_resolve_node(
            cfg, path, registries, require_role=require_role
        )
        if expected_category is not None and category != expected_category:
            raise ConfigError(
                f"{path}: 组件 {selector!r} 属于 {category!r}，此处需要 {expected_category!r}",
                hint="embedding_model 的骨干/池化/投影/归一化字段必须使用对应注册表的组件",
            )
        if parent_role is not None:
            from ..registry import ROLE_LEVELS

            if (
                parent_role in ROLE_LEVELS
                and node_role in ROLE_LEVELS
                and ROLE_LEVELS[node_role] < ROLE_LEVELS[parent_role]
            ):
                raise ConfigError(
                    f"{path}: 受控装配拒绝向上构建：父 role={parent_role!r} "
                    f"(level {ROLE_LEVELS[parent_role]}) 不能包含 {selector!r} "
                    f"(role={node_role!r}, level {ROLE_LEVELS[node_role]})",
                    hint="只允许同级或向下构建：model -> component -> block/layer/operator；"
                    "adapter 属于 component 层，请放在模型层而不是 block 内部",
                )
        # 未知嵌套键：新类型仍严格要求（不接受 **kwargs 静默吞键）。
        _check_component_params(
            cfg,
            path,
            target,
            selector,
            warnings,
            strict_kwargs=True,
            extra_allowed=("role",),
        )
        missing = _s1_required_params(cfg, target, allow_injection=allow_injection)
        if missing:
            raise ConfigError(
                f"{path}: 缺少必需构造参数 {missing}（组件 {selector!r}）",
                hint="补齐参数；只有顶层顺序链/共享层的唯一上游通道可省略并由构建期注入"
                "（in_channels/in_channels_list/in_features），其余必需参数必须显式声明",
            )
        kind = _s1_node_kind(selector, target)
        if kind == "existing_sequential_backbone":
            layers_registry = registries.get("layers")
            if (
                cfg.get("stages") is not None
                and layers_registry is not None
                and len(layers_registry)
            ):
                _validate_stages(cfg.get("stages"), f"{path}.stages", layers_registry, warnings)
            return
        if kind in ("chain_model", "shared_tower_model", "embedding_model"):
            raise ConfigError(
                f"{path}: 不允许在受控阶段内嵌套模型 {selector!r}",
                hint="新装配只支持一个顶层模型，避免递归/配置环",
            )
        if kind is None:
            return
        if kind == "sequential":
            stages = _s1_require_list(cfg.get("stages"), f"{path}.stages")
            for index, child in enumerate(stages):
                _s1_validate_node(
                    child,
                    f"{path}.stages[{index}]",
                    warnings,
                    registries,
                    require_role=False,
                    allow_injection=False,
                    seen=seen,
                    parent_role=node_role,
                )
            return
        if kind == "repeat":
            if "module" not in cfg:
                raise ConfigError(
                    f"{path}.module 缺失",
                    hint="repeat 需要 module 配置与 num_repeats",
                )
            num_repeats = cfg.get("num_repeats")
            if not isinstance(num_repeats, int) or isinstance(num_repeats, bool) or num_repeats < 1:
                raise ConfigError(
                    f"{path}.num_repeats 必须是 >=1 的整数（当前 {num_repeats!r}）",
                    hint="例如 num_repeats: 2",
                )
            _s1_validate_node(
                _s1_require_mapping(cfg["module"], f"{path}.module", "module"),
                f"{path}.module",
                warnings,
                registries,
                require_role=False,
                allow_injection=False,
                seen=seen,
                parent_role=node_role,
            )
            return
        if kind == "residual":
            if "branch" not in cfg:
                raise ConfigError(f"{path}.branch 缺失", hint="residual 需要 branch 配置")
            _s1_validate_node(
                _s1_require_mapping(cfg["branch"], f"{path}.branch", "branch"),
                f"{path}.branch",
                warnings,
                registries,
                require_role=False,
                allow_injection=False,
                seen=seen,
                parent_role=node_role,
            )
            return
        if kind == "parallel":
            branches = _s1_require_list(cfg.get("branches"), f"{path}.branches")
            for index, branch in enumerate(branches):
                _s1_validate_node(
                    _s1_require_mapping(branch, f"{path}.branches[{index}]", "branch"),
                    f"{path}.branches[{index}]",
                    warnings,
                    registries,
                    require_role=False,
                    allow_injection=False,
                    seen=seen,
                    parent_role=node_role,
                )
            return
        if kind == "select":
            if "key" not in cfg:
                raise ConfigError(f"{path}.key 缺失", hint="select 需要整数索引或非空字符串 key")
            key = cfg.get("key")
            if isinstance(key, bool) or not isinstance(key, (int, str)):
                raise ConfigError(
                    f"{path}.key 必须是整数或非空字符串（当前 {key!r}）",
                    hint="例如 key: 0",
                )
            if isinstance(key, str) and not key.strip():
                raise ConfigError(f"{path}.key 不能为空字符串", hint="提供非空 key")
            return
        if kind == "concat":
            if "dim" not in cfg:
                raise ConfigError(f"{path}.dim 缺失", hint="concat 需要显式 dim（如 dim: 1）")
            dim = cfg.get("dim")
            if not isinstance(dim, int) or isinstance(dim, bool):
                raise ConfigError(
                    f"{path}.dim 必须是整数（当前 {dim!r}）",
                    hint="例如 dim: 1 或 dim: -1",
                )
            return
        if kind == "select_level":
            if "index" not in cfg:
                raise ConfigError(f"{path}.index 缺失", hint="select_level 需要显式层级 index")
            index = cfg.get("index")
            if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                raise ConfigError(
                    f"{path}.index 必须是 >=0 的整数（当前 {index!r}）",
                    hint="例如 index: 1",
                )
            return
        if kind == "token_to_feature_map":
            if "grid" not in cfg:
                raise ConfigError(
                    f"{path}.grid 缺失",
                    hint="token_to_feature_map 必须显式 grid/prefix/order；不得按 token 数猜测",
                )
            grid = cfg.get("grid")
            if (
                not isinstance(grid, (list, tuple))
                or len(grid) != 2
                or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in grid)
            ):
                raise ConfigError(
                    f"{path}.grid 必须是正的 (H, W) 整数二元组（当前 {grid!r}）",
                    hint="例如 grid: [4, 4]",
                )
            prefix = cfg.get("prefix")
            if not isinstance(prefix, int) or isinstance(prefix, bool) or prefix < 0:
                raise ConfigError(
                    f"{path}.prefix 必须是 >=0 的整数（当前 {prefix!r}）",
                    hint="prefix 为开头特殊 token 数；没有特殊 token 时显式写 0",
                )
            order = cfg.get("order")
            if order not in ("row_major", "col_major"):
                raise ConfigError(
                    f"{path}.order 必须是 'row_major' 或 'col_major'（当前 {order!r}）",
                    hint="显式声明 token 排列顺序，不按形状猜测",
                )
            return
        if kind == "linear_projection":
            if "out_features" not in cfg:
                raise ConfigError(
                    f"{path}.out_features 缺失",
                    hint="linear_projection 需要 out_features 与 in_features"
                    "（链式唯一上游通道可省略 in_features）",
                )
            out_features = cfg.get("out_features")
            if (
                not isinstance(out_features, int)
                or isinstance(out_features, bool)
                or out_features < 1
            ):
                raise ConfigError(
                    f"{path}.out_features 必须是正整数（当前 {out_features!r}）",
                    hint="例如 out_features: 4",
                )
            if "in_features" in cfg:
                in_features = cfg.get("in_features")
                if (
                    not isinstance(in_features, int)
                    or isinstance(in_features, bool)
                    or in_features < 1
                ):
                    raise ConfigError(
                        f"{path}.in_features 必须是正整数（当前 {in_features!r}）",
                        hint="例如 in_features: 8",
                    )
            return
        return
    finally:
        seen.discard(id(cfg))


def _validate_s1_model_children(
    model: Dict[str, Any],
    selector: str,
    target: Any,
    warnings: List[str],
    registries: Dict[str, Any],
) -> None:
    """新模型 ``chain_model`` / ``shared_tower_model`` / ``embedding_model`` 的递归结构校验。"""
    kind = _s1_node_kind(selector, target)
    if kind not in ("chain_model", "shared_tower_model", "embedding_model"):
        return
    seen = {id(model)}
    if kind == "embedding_model":
        for key in ("backbone", "pooling", "projection", "normalize"):
            if key not in model or model.get(key) is None:
                raise ConfigError(
                    f"model.{key} 缺失",
                    hint="embedding_model 需要 backbone/pooling/projection/normalize；"
                    "多个尺度必须显式 select_level",
                )
        _s1_validate_node(
            _s1_require_mapping(model.get("backbone"), "model.backbone", "backbone"),
            "model.backbone",
            warnings,
            registries,
            require_role=False,
            allow_injection=False,
            seen=seen,
            parent_role="model",
            expected_category="backbones",
        )

        def _check_chain(key: str) -> None:
            raw = model.get(key)
            if isinstance(raw, dict):
                nodes = [raw]
            elif isinstance(raw, (list, tuple)) and raw:
                nodes = list(raw)
            else:
                raise ConfigError(
                    f"model.{key} 必须是组件配置字典或非空列表（当前 {type(raw).__name__}）",
                    hint="单层写一个 dict；顺序多层写成 list（例如 select_level + global_avg_pool）",
                )
            for index, item in enumerate(nodes):
                path = f"model.{key}" if len(nodes) == 1 else f"model.{key}[{index}]"
                _s1_validate_node(
                    _s1_require_mapping(item, path, key),
                    path,
                    warnings,
                    registries,
                    require_role=False,
                    allow_injection=True,
                    seen=seen,
                    parent_role="model",
                    expected_category="layers",
                )

        for _key in ("pooling", "projection", "normalize"):
            _check_chain(_key)

        top_classes = model.get("num_classes")
        if top_classes is not None:
            if not _is_int(top_classes) or top_classes < 1:
                raise ConfigError(
                    f"model.num_classes 必须是正整数（当前 {top_classes!r}）",
                    hint="无 head 的纯向量模型不要写 num_classes；训练头维度不得为 0",
                )
        head = model.get("head")
        if head is not None:
            head_map = _s1_require_mapping(head, "model.head", "head")
            if "type" not in head_map:
                raise ConfigError(
                    "model.head 必须显式写 type（受控装配不使用 _name_/name 选择器）",
                    hint="例如 head: {type: cls_head, num_classes: 4}",
                )
            if _registry_ready(registries, "heads"):
                _validate_component(
                    head_map,
                    "model.head",
                    registries["heads"],
                    _COMPONENT_LABELS["heads"],
                    warnings,
                )
            head_classes = head_map.get("num_classes")
            if head_classes is not None and (not _is_int(head_classes) or head_classes < 1):
                raise ConfigError(
                    f"model.head.num_classes 必须是正整数（当前 {head_classes!r}）",
                    hint="类别数不得用 0 或负数表示无类别",
                )
            if top_classes is None and head_classes is None:
                raise ConfigError(
                    "model.head 缺少类别数：需要 model.num_classes 或 head.num_classes",
                    hint="监督训练头必须显式给出实际类别维度",
                )
            if (
                top_classes is not None
                and head_classes is not None
                and int(top_classes) != int(head_classes)
            ):
                raise ConfigError(
                    f"model.num_classes={top_classes} 与 model.head.num_classes="
                    f"{head_classes} 不一致",
                    hint="只保留一个一致的类别数",
                )
        elif top_classes is not None:
            raise ConfigError(
                "model.num_classes 需要同时提供 model.head",
                hint="纯向量模型不要写 num_classes；需要监督训练时配置 head 与类别数",
            )
        return
    if kind == "chain_model":
        if "stages" not in model:
            raise ConfigError(
                "model.stages 缺失",
                hint="chain_model 需要非空 stages 列表（每个阶段含 role/type）",
            )
        stages = _s1_require_list(model.get("stages"), "model.stages")
        for index, stage in enumerate(stages):
            _s1_validate_node(
                _s1_require_mapping(stage, f"model.stages[{index}]", "stage"),
                f"model.stages[{index}]",
                warnings,
                registries,
                require_role=True,
                allow_injection=(index > 0),
                seen=seen,
                parent_role="model",
            )
        return

    if "encoder" not in model:
        raise ConfigError(
            "model.encoder 缺失",
            hint="shared_tower_model 需要 encoder 配置；inputs 可省略（默认 query/reference）",
        )
    _s1_validate_node(
        _s1_require_mapping(model.get("encoder"), "model.encoder", "encoder"),
        "model.encoder",
        warnings,
        registries,
        require_role=False,
        allow_injection=False,
        seen=seen,
        parent_role="model",
    )
    if "stages" in model and model.get("stages") is not None:
        stages = _s1_require_list(model.get("stages"), "model.stages", non_empty=False)
        for index, stage in enumerate(stages):
            _s1_validate_node(
                _s1_require_mapping(stage, f"model.stages[{index}]", "stage"),
                f"model.stages[{index}]",
                warnings,
                registries,
                require_role=False,
                allow_injection=True,
                seen=seen,
                parent_role="model",
            )
    if "inputs" in model and model.get("inputs") is not None:
        inputs = model.get("inputs")
        if (
            not isinstance(inputs, (list, tuple))
            or len(inputs) != 2
            or any(not isinstance(name, str) or not name.strip() for name in inputs)
            or len(set(inputs)) != 2
        ):
            raise ConfigError(
                f"model.inputs 必须是两个唯一非空输入名（当前 {inputs!r}）",
                hint="默认 query/reference；也可写 [source, target] 等两个唯一名称",
            )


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
    # S1-M 新模型：仅对 chain_model / shared_tower_model 递归校验新 stages/encoder。
    # 旧模型（含官方配置）不进入此分支。
    _validate_s1_model_children(model, selector, target, warnings, registries)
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


def _validate_export_section(export: Any) -> None:
    """Validate the approved retrieval ``export.entry: embed`` plan.

    Only called for ``task_type == 'retrieval'``; other tasks keep their legacy
    unknown-top-level warning/ignore behavior.
    """
    if not isinstance(export, dict):
        raise ConfigError(
            f"export 必须是字典（当前 {type(export).__name__}）",
            hint="retrieval 导出计划写 export: {entry: embed}",
        )
    unknown = sorted(key for key in export if key != "entry")
    if unknown:
        raise ConfigError(
            f"export 段不支持键: {unknown}",
            hint="固定 embed 入口只接受 export.entry: embed",
        )
    if "entry" not in export:
        raise ConfigError(
            "export 缺少 entry",
            hint="retrieval 导出计划必须写 export: {entry: embed}",
        )
    if export.get("entry") != "embed":
        raise ConfigError(
            f"retrieval 导出只支持 export.entry: embed（当前 {export.get('entry')!r}）",
            hint="不接受分类/检测/其它导出入口；旧内置任务导出路径不变",
        )


def validate_schema(
    config: Dict[str, Any],
    task_type: Optional[str] = None,
    *,
    allowed_task_types: Optional[Sequence[str]] = None,
) -> List[str]:
    """校验配置字典，返回未知键/别名等告警列表；类型/取值错误抛 ValueError。

    ``allowed_task_types`` 仅由显式插件装配入口传入：它把本次运行明确授权的
    扩展 task_type 加入合法集合，不会修改静态 ``TASK_TYPES``（内置未知名仍拒绝）。
    """
    warnings: List[str] = []

    if not isinstance(config, dict):
        raise ValueError("配置必须是 dict")

    for key in config:
        if key not in KNOWN_TOP_LEVEL:
            warnings.append(f"未知顶层配置键: '{key}'（将被忽略）")
        elif key == "export" and task_type != "retrieval":
            # S1-R key is only registered for retrieval; old tasks keep their
            # previous unknown-top-level warning/ignore behavior.
            warnings.append("未知顶层配置键: 'export'（将被忽略）")

    permitted = tuple(TASK_TYPES) + tuple(allowed_task_types or ())
    if task_type is not None and task_type not in permitted:
        raise ValueError(f"未知 task_type: {task_type!r}（可选: {permitted}）")
    if task_type == "retrieval" and "export" in config:
        _validate_export_section(config.get("export"))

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
