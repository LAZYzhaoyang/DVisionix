# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 学习率调度器注册表与构建工具。
"""学习率调度器注册表与构建工具。

``build_scheduler(cfg, optimizer)`` 返回 ``(scheduler, monitor)``：

- **monitor 语义**（`BUG-035`）：仅 plateau 族（``reduce_on_plateau`` / ``plateau``）
  需要 ``monitor``（epoch 日志中的指标键，如 ``val_loss``）；缺少 ``monitor`` 时在
  **构建期**抛 :class:`ConfigError`（此前构造出 ``ReduceLROnPlateau`` 后在首个 epoch 末
  以 ``TypeError`` 崩溃）。非 plateau 调度器不用 monitor：构建器忽略该键并返回
  ``monitor=None``（配置深合并会让 ``cosine`` 等从 base.yaml 继承 ``monitor``，不能因此
  报错；但不再把它透传给 Trainer 造成 ``scheduler.step(metric)`` 误用）。
- **step 粒度**（`BUG-035`）：``one_cycle`` 按 **optimizer step** 调度——``Trainer`` 在
  每个优化步后 step（DDP 下仍由 rank0 step 并广播 LR/状态），不再在 epoch 末 step。
  总优化步数 ``total_steps`` 可显式配置，或由 ``epochs × steps_per_epoch`` 推导
  （Trainer 在 ``fit`` 里把上下文写入 ``task.scheduler_context``；也可以直接写
  ``epochs`` / ``steps_per_epoch``）。其余调度器保持 epoch 级 step。
- ``linear_warmup`` 为 epoch 级 warmup + 主调度器（SequentialLR）；不支持 plateau 族
  主调度器（无法传递 monitor 指标）与 step 级主调度器 ``one_cycle``（构建期报
  ``ConfigError``，不再静默忽略）。
"""

from typing import Any, Dict, Optional, Tuple

import torch

from ...errors import ConfigError
from ...registry import Registry

SCHEDULERS = Registry("schedulers")

#: 需要监控指标（epoch 日志键）的调度器类型（plateau 族）。
PLATEAU_SCHEDULER_TYPES = ("reduce_on_plateau", "plateau")
#: 按 optimizer step 调度的调度器类型（Trainer 在每个优化步后 step）。
STEP_LEVEL_SCHEDULER_TYPES = ("one_cycle",)
#: 调度器实例上的粒度标记属性名：``"batch"`` 表示按优化步 step（缺省为 epoch 级）。
STEP_GRANULARITY_ATTR = "step_on"


def _as_positive_int(name: str, value: Any) -> int:
    """把配置值校验为正整数并返回 int；非法值抛 ``ConfigError``。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"{name} 必须是正整数，当前: {value!r}",
            hint="例如 total_steps: 1000 / epochs: 10 / steps_per_epoch: 100",
        )
    if isinstance(value, float) and not value.is_integer():
        raise ConfigError(f"{name} 必须是整数，当前: {value!r}")
    result = int(value)
    if result < 1:
        raise ConfigError(f"{name} 必须 >= 1，当前: {value!r}")
    return result


def is_step_level_scheduler(scheduler: Any) -> bool:
    """判断 scheduler 是否应按 **optimizer step** 粒度 step（`BUG-035`）。

    识别两种来源：本模块 ``one_cycle`` 工厂显式设置的
    ``step_on="batch"`` 标记，以及自定义任务直接返回的 PyTorch ``OneCycleLR``
    （其语义本身就是按 step）。其余调度器（cosine/step/multi_step/plateau/
    linear_warmup）保持 epoch 级 step，由 ``Trainer`` 在 epoch 末调用一次。
    """
    if scheduler is None:
        return False
    if getattr(scheduler, STEP_GRANULARITY_ATTR, None) == "batch":
        return True
    return isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR)


def _cosine(
    optimizer: torch.optim.Optimizer, T_max: int = 100, eta_min: float = 0.0, **kwargs: Any
):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(T_max), eta_min=eta_min)


def _reduce_on_plateau(
    optimizer: torch.optim.Optimizer,
    mode: str = "min",
    factor: float = 0.5,
    patience: int = 3,
    min_lr: float = 0.0,
    threshold: float = 1e-4,
    **kwargs: Any,
):
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=mode,
        factor=factor,
        patience=patience,
        min_lr=min_lr,
        threshold=threshold,
    )


def _step(optimizer: torch.optim.Optimizer, step_size: int = 30, gamma: float = 0.1, **kwargs: Any):
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(step_size), gamma=gamma)


def _multi_step(
    optimizer: torch.optim.Optimizer, milestones=None, gamma: float = 0.1, **kwargs: Any
):
    milestones = milestones or []
    return torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(m) for m in milestones], gamma=gamma
    )


def _linear_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int = 5,
    scheduler: Optional[Dict[str, Any]] = None,
    start_factor: float = 0.1,
    **kwargs: Any,
):
    """线性 warmup（epoch 级）后交棒给主调度器（SequentialLR）。

    ``BUG-035`` 构建期校验：主调度器必须是无 monitor 的 epoch 级调度器
    （cosine / step / multi_step 等）。plateau 族需要逐 epoch 传入监控指标，
    ``SequentialLR`` 无法把它转发给内部调度器；``one_cycle`` 是 optimizer-step 级，
    与 epoch 级 warmup 混用会让总步数语义错乱——两者都在构建期抛 ``ConfigError``，
    而不是静默忽略 monitor / 按错误粒度 step。
    """
    warmup_epochs = _as_positive_int("warmup_epochs", warmup_epochs)
    main_cfg = dict(scheduler or {})
    main_cfg.setdefault("type", "cosine")
    main_type = main_cfg["type"]
    if main_type in PLATEAU_SCHEDULER_TYPES:
        raise ConfigError(
            f"linear_warmup 不支持 plateau 族主调度器（{main_type!r}）",
            hint="SequentialLR 无法向内部 ReduceLROnPlateau 传递监控指标；请改用 cosine/step/"
            "multi_step 作为主调度器，或把 warmup 与 plateau 拆成两段训练。",
        )
    if main_type in STEP_LEVEL_SCHEDULER_TYPES:
        raise ConfigError(
            f"linear_warmup 不支持 step 级主调度器（{main_type!r}）",
            hint="linear_warmup 按 epoch 级 warmup_epochs 实现，不能嵌套按 optimizer step "
            "调度的 one_cycle；请二选一，或改用 cosine/step 作为主调度器。",
        )
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=float(start_factor), total_iters=warmup_epochs
    )
    main_cfg.setdefault("T_max", 100)
    main, _ = build_scheduler(main_cfg, optimizer)
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, [warmup, main], milestones=[warmup_epochs]
    )


def _one_cycle(
    optimizer: torch.optim.Optimizer,
    max_lr: Optional[float] = None,
    total_steps: Optional[int] = None,
    **kwargs: Any,
):
    """按 **optimizer step** 调度的 OneCycleLR（`BUG-035`）。

    修复前本工厂构造 ``OneCycleLR(total_steps=100)`` 却由 Trainer 每 epoch 才 step
    一次 —— LR 曲线与 1cycle 语义完全不符。修复后：

    - ``total_steps`` 由 :func:`build_scheduler` 解析（显式配置，或 Trainer 传入的
      ``epochs × steps_per_epoch``）；直接经注册表构建时必须显式给总步数；
    - ``max_lr`` 缺省取 optimizer 当前 lr（峰值学习率），不再硬编码 ``1e-2``；
    - 返回的实例带 ``step_on="batch"`` 标记，Trainer 在每个优化步后 step（DDP 下
      rank0 step + 广播），epoch 末不再重复 step；
    - 其余 PyTorch ``OneCycleLR`` 参数（``pct_start`` / ``anneal_strategy`` /
      ``div_factor`` / ``final_div_factor`` / ``cycle_momentum`` / ``three_phase`` 等）
      透传给 PyTorch；非法组合包装为 ``ConfigError``。
    """
    if total_steps is None:
        raise ConfigError(
            "one_cycle 调度器需要总优化步数 total_steps",
            hint="在 training.scheduler 中显式写 total_steps（如 total_steps: 1000），"
            "或写 epochs 与 steps_per_epoch 由构建器相乘；"
            "由 Trainer 运行时会自动用 num_epochs × ceil(len(train_loader)/accumulate_grad_batches) 推导。",
        )
    total_steps = _as_positive_int("total_steps", total_steps)
    if max_lr is None:
        max_lr = float(optimizer.param_groups[0]["lr"])
    if isinstance(max_lr, bool) or not isinstance(max_lr, (int, float)) or not max_lr > 0:
        raise ConfigError(f"one_cycle.max_lr 必须是正数，当前: {max_lr!r}")
    try:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=float(max_lr), total_steps=total_steps, **kwargs
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"one_cycle 调度器配置无效：{exc}",
            hint="检查 pct_start / anneal_strategy / div_factor / final_div_factor / "
            "cycle_momentum / three_phase 等 PyTorch OneCycleLR 参数是否合法。",
        ) from exc
    setattr(scheduler, STEP_GRANULARITY_ATTR, "batch")
    return scheduler


SCHEDULERS.register(_cosine, name="cosine")
SCHEDULERS.register(_cosine, name="cosine_annealing")
SCHEDULERS.register(_reduce_on_plateau, name="reduce_on_plateau")
SCHEDULERS.register(_reduce_on_plateau, name="plateau")
SCHEDULERS.register(_step, name="step")
SCHEDULERS.register(_multi_step, name="multi_step")
SCHEDULERS.register(_one_cycle, name="one_cycle")
SCHEDULERS.register(_linear_warmup, name="linear_warmup")
SCHEDULERS.register(_linear_warmup, name="warmup")


def _resolve_one_cycle_total_steps(
    cfg: Dict[str, Any],
    epochs: Optional[int],
    steps_per_epoch: Optional[int],
) -> int:
    """解析 ``one_cycle`` 的总优化步数（`BUG-035`）。

    规则：

    - 显式 ``total_steps``：直接使用；同时再写 ``epochs`` / ``steps_per_epoch`` 视为
      配置冲突（与 PyTorch OneCycleLR 的「二选一」一致）；
    - 否则 ``epochs × steps_per_epoch``：配置里给出的优先，缺失项用 Trainer 传入的
      上下文（``epochs`` / ``steps_per_epoch`` 关键字，来自 ``task.scheduler_context``）
      补齐；无法确定总步数时抛 ``ConfigError``（不再静默用 100）。
    """
    cfg_total = cfg.get("total_steps")
    cfg_epochs = cfg.get("epochs")
    cfg_steps = cfg.get("steps_per_epoch")
    if cfg_total is not None:
        if cfg_epochs is not None or cfg_steps is not None:
            raise ConfigError(
                "one_cycle 不能同时配置 total_steps 与 epochs/steps_per_epoch",
                hint="二选一：total_steps（推荐，显式总优化步数），或 epochs + "
                "steps_per_epoch 相乘推导。",
            )
        return _as_positive_int("total_steps", cfg_total)

    eff_epochs = cfg_epochs if cfg_epochs is not None else epochs
    eff_steps = cfg_steps if cfg_steps is not None else steps_per_epoch
    if eff_epochs is None or eff_steps is None:
        raise ConfigError(
            "one_cycle 调度器需要总优化步数 total_steps",
            hint="在 training.scheduler 中显式写 total_steps，或写 epochs 与 steps_per_epoch；"
            "由 Trainer 运行时会自动用 num_epochs × ceil(len(train_loader)/accumulate_grad_batches) "
            "推导。若自定义任务重写了 configure_optimizers，请把 task.scheduler_context "
            "透传给 build_scheduler。",
        )
    eff_epochs = _as_positive_int("epochs", eff_epochs)
    eff_steps = _as_positive_int("steps_per_epoch", eff_steps)
    return eff_epochs * eff_steps


def build_scheduler(
    cfg: Dict[str, Any],
    optimizer: torch.optim.Optimizer,
    *,
    epochs: Optional[int] = None,
    steps_per_epoch: Optional[int] = None,
) -> Tuple[Any, Optional[str]]:
    """从配置构建调度器。

    Args:
        cfg: 如 ``{"type": "cosine", "T_max": 100}`` 或
            ``{"type": "reduce_on_plateau", "monitor": "val_loss"}``。
        optimizer: 优化器。
        epochs: 训练总 epoch 数（仅 ``one_cycle`` 推导总步数使用；Trainer 传入）。
        steps_per_epoch: 每 epoch 的 optimizer step 数（仅 ``one_cycle`` 推导总步数
            使用；Trainer 传入，等于 ``ceil(len(train_loader)/accumulate_grad_batches)``）。

    Returns:
        (scheduler, monitor)：monitor 为 None 表示无需监控指标；仅 plateau 族返回
        非空 monitor。

    Raises:
        ConfigError: plateau 族缺少 monitor；``one_cycle`` 缺少/非法总步数或 PyTorch
            参数非法；``linear_warmup`` 嵌套了不支持的主调度器（plateau 族 /
            ``one_cycle``）。非 plateau 调度器上的 ``monitor`` 会被忽略并返回 None
            （配置深合并会从 base.yaml 继承该键）。
    """
    cfg = dict(cfg or {})
    type_ = cfg.pop("type", "reduce_on_plateau")
    monitor = cfg.pop("monitor", None)

    if type_ in PLATEAU_SCHEDULER_TYPES:
        if monitor is None or (isinstance(monitor, str) and not monitor.strip()):
            raise ConfigError(
                f"调度器 {type_!r} 需要 monitor（监控指标在 epoch 日志中的键名）",
                hint="在 training.scheduler 中配置 monitor（如 monitor: val_loss，键名需与 "
                "checkpoint.monitor / 任务产出的 val_* 指标一致），或改用不需要监控指标的"
                "调度器（cosine / step / multi_step / one_cycle）。缺少 monitor 时 "
                "ReduceLROnPlateau 会在首个 epoch 末以 TypeError 崩溃（BUG-035）。",
            )
        if not isinstance(monitor, str):
            raise ConfigError(
                f"调度器 monitor 必须是字符串（epoch 日志键名），当前: {monitor!r}",
                hint="例如 monitor: val_loss",
            )
        monitor = monitor.strip()
    else:
        # 非 plateau 调度器不需要监控指标：忽略 ``monitor`` 并返回 None，而不是把它
        # 透传给 Trainer（旧实现会对 cosine/step 调用 ``scheduler.step(metric)``，把
        # 指标值误当作 epoch 参数，`BUG-035`）。不报错是因为配置深合并会让
        # ``training.scheduler`` 从 base.yaml 继承 ``monitor: val_loss``（官方
        # linear_eval 配置即如此：type: cosine 但仍带 base 的 monitor/factor/patience）。
        monitor = None

    if type_ in STEP_LEVEL_SCHEDULER_TYPES:
        total_steps = _resolve_one_cycle_total_steps(cfg, epochs, steps_per_epoch)
        cfg = {key: value for key, value in cfg.items() if key not in ("epochs", "steps_per_epoch")}
        cfg["total_steps"] = total_steps

    builder = SCHEDULERS.get(type_)
    scheduler = builder(optimizer, **cfg)
    return scheduler, monitor


__all__ = [
    "SCHEDULERS",
    "build_scheduler",
    "is_step_level_scheduler",
    "PLATEAU_SCHEDULER_TYPES",
    "STEP_LEVEL_SCHEDULER_TYPES",
    "STEP_GRANULARITY_ATTR",
]
