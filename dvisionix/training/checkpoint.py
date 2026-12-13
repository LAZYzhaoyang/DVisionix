# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: Checkpoint 权重加载工具。
"""Checkpoint 权重加载工具。"""

from typing import Any, Dict

import torch
import torch.nn as nn

from ..utils import get_logger

_logger = get_logger("dvisionix.checkpoint")

#: DDP / torch.compile 在 state_dict 键上加的包装前缀
WRAPPER_PREFIXES = ("module.", "_orig_mod.")


def strip_wrapper_prefixes(state: Dict[str, Any]) -> Dict[str, Any]:
    """去掉键上的 ``module.``（DDP）与 ``_orig_mod.``（torch.compile）前缀。"""
    stripped: Dict[str, Any] = {}
    for key, value in state.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in WRAPPER_PREFIXES:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    changed = True
        stripped[new_key] = value
    return stripped


def unwrap_module(model: Any) -> Any:
    """剥掉 DDP（``.module``）/ ``torch.compile``（``._orig_mod``）包装，拿到真实模型。

    ``Trainer.model`` 在 ``fit`` 里可能已被包装，而磁盘 checkpoint 保存的是
    **未包装**的 state_dict。比较/加载权重前必须先拿到真实模型，否则包装前缀会让
    键集合对不上（严重时 ``strict=False`` 静默一个张量都不加载，`BUG-029`）。
    支持两种包装叠加（先 compile 后 DDP 等），也兼容传入未包装模型/``None``。
    """
    seen = set()
    while model is not None and id(model) not in seen:
        seen.add(id(model))
        inner = getattr(model, "module", None) or getattr(model, "_orig_mod", None)
        if inner is None or inner is model:
            break
        model = inner
    return model


def normalise_state_dict(state: Dict[str, Any], model: nn.Module) -> Dict[str, Any]:
    """让 checkpoint 里的 ``state_dict`` 键与 ``model`` 匹配。

    完整 checkpoint 存的是**未包装**键，但历史 checkpoint / 第三方权重可能带
    DDP（``module.``）或 ``torch.compile``（``_orig_mod.``）前缀；跨模式加载
    （多卡产物→单卡、compile 产物→普通模型）时 ``strict=True`` 会抛
    "Missing/Unexpected keys"，而 ``strict=False`` 会静默丢权重。

    兼容三种情况：键已匹配、需要剥前缀、需要补前缀。都不匹配时原样返回，
    交给调用方按匹配覆盖率判断是否真的加载成功。
    """
    target_keys = set(model.state_dict().keys())
    if set(state.keys()) == target_keys:
        return state

    stripped = strip_wrapper_prefixes(state)
    if set(stripped.keys()) == target_keys:
        return stripped

    for prefix in ("module.", "_orig_mod.", "module._orig_mod."):
        if target_keys and all(k.startswith(prefix) for k in target_keys):
            candidate = {prefix + k: v for k, v in stripped.items()}
            if set(candidate.keys()) == target_keys:
                return candidate
    return state


def load_backbone(
    model: nn.Module,
    path: str,
    prefix: str = "backbone.",
    device: str = "cpu",
    trusted: bool = False,
) -> Dict[str, Any]:
    """从预训练 checkpoint 加载骨干权重到 ``model.backbone``。

    checkpoint 兼容两种格式：
    - Trainer 完整 checkpoint（含 "model_state_dict"）；
    - 纯 state_dict（如 EMA 导出 ``ema_last.pt``）。

    自动过滤并去除 ``backbone.`` 前缀；按 key 匹配，缺失/多余键打印警告。

    Args:
        trusted: **安全开关**。默认 ``False``，即使用 ``torch.load(weights_only=True)``，
            只允许反序列化张量与基本容器 —— 反序列化 pickle 等于执行任意代码，
            而预训练权重通常来自第三方，因此默认按不可信处理。
            仅当你确认文件来源可信、且它确实携带非张量状态（如优化器/RNG 状态）时，
            才显式传 ``trusted=True``。
    """
    try:
        ckpt = torch.load(path, map_location=device, weights_only=not trusted)
    except Exception as exc:
        if trusted:
            raise
        raise ValueError(
            f"以安全模式（weights_only=True）加载 {path} 失败：{type(exc).__name__}: {exc}\n"
            f"该文件可能携带非张量状态（完整 Trainer checkpoint 含优化器/RNG 状态）。"
            f"如果确认文件来源可信，请显式传 trusted=True 重新加载；"
            f"若只需要骨干权重，建议先用本项目的 Trainer 重新导出纯 state_dict。"
        ) from exc
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    # 先剥掉 DDP("module.") / torch.compile("_orig_mod.") 的包装前缀：
    # 否则下面的 ``backbone.`` 前缀匹配会全部落空，回退成"整份 state_dict"，
    # 结果是**一个权重都没加载**却只留下一条 warning。
    state = strip_wrapper_prefixes(state)
    mapped: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k.startswith(prefix):
            mapped[k[len(prefix) :]] = v
    if not mapped:
        mapped = dict(state)  # 兜底：视为 backbone 自身的 state_dict
    missing, unexpected = model.backbone.load_state_dict(mapped, strict=False)
    if missing:
        _logger.warning(f"[load_backbone] 缺失键 {len(missing)}（示例：{missing[:3]}）")
    if unexpected:
        _logger.warning(f"[load_backbone] 多余键 {len(unexpected)}（示例：{unexpected[:3]}）")
    return {"missing": missing, "unexpected": unexpected}


__all__ = [
    "WRAPPER_PREFIXES",
    "load_backbone",
    "normalise_state_dict",
    "strip_wrapper_prefixes",
    "unwrap_module",
]
