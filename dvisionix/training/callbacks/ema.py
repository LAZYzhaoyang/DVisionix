# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: EMA（指数滑动平均）回调。
"""EMA（指数滑动平均）回调。"""

import os
from typing import Any, Dict, List

import torch

from .base import Callback, _log


class EMA(Callback):
    """指数滑动平均：维护影子权重，验证时换入 EMA 权重，结束后恢复。

    只为**浮点**参数与浮点 buffer 维护影子；整型 buffer（如
    ``num_batches_tracked``）是计数器，不参与滑动平均。

    Args:
        decay: 滑动系数（0.999 常用）。
        swap_for_validation: 验证时是否使用 EMA 权重。
        decay_warmup_epochs: decay 从 0.5 线性升到目标值的 warmup 轮数（0 表示不 warmup）。
        save_final: 训练结束后是否导出 ``ema_last.pt``。
    """

    def __init__(
        self,
        decay: float = 0.999,
        swap_for_validation: bool = True,
        decay_warmup_epochs: int = 0,
        save_final: bool = False,
    ):
        self.decay = float(decay)
        self.swap_for_validation = swap_for_validation
        self.decay_warmup_epochs = int(decay_warmup_epochs)
        self.save_final = bool(save_final)
        self.shadow: Dict[str, torch.Tensor] = {}
        self._keys: List[str] = []
        self._pairs: List[tuple] = []
        self._saved: Dict[str, torch.Tensor] = {}

    def _effective_decay(self, trainer: Any) -> float:
        """decay 调度：warmup 期间从 0.5 线性升到目标 decay，之后恒定。"""
        if self.decay_warmup_epochs <= 0:
            return self.decay
        progress = (trainer.current_epoch + 1) / self.decay_warmup_epochs
        progress = min(1.0, max(0.0, progress))
        return 0.5 + (self.decay - 0.5) * progress

    def on_train_begin(self, trainer: Any) -> None:
        """初始化 EMA 影子参数（或为已恢复的影子补齐模型张量引用）。

        只为**浮点**参数与浮点 buffer 建立影子：整型 buffer（如 BatchNorm 的
        ``num_batches_tracked``）是计数器，做滑动平均没有意义。

        同时缓存「影子张量 -> 模型张量」的引用对：``on_batch_end`` 每步都要更新，
        若每步都重新调用 ``model.state_dict()`` 会不断构造字典。缓存后每步只做
        原地算术。

        **resume 语义**：从 checkpoint 恢复时 ``load_state_dict`` 已经写入影子权重，
        此时必须保留它而不是用当前模型权重重新初始化 —— v1.0.0 会无条件重建，
        等于每次续训都把 EMA 状态清零（ADR-0009 的 resume 一致性要求）。

        续训的影子来自 CPU checkpoint（``Trainer.load_checkpoint`` 一律
        ``map_location="cpu"``），而模型可能已在 CUDA 上；引用对重建时必须把影子
        搬到模型张量所在设备，否则首个 batch 的原地 ``add_`` 直接 device mismatch
        （`DR-TRAIN-05`，`BUG-004`）。
        """
        model_state = trainer.model.state_dict()

        if self.shadow:
            # 续训路径：保留已恢复的影子，只重建引用对（顺带修复设备/dtype）
            self._rebuild_pairs(model_state)
            return

        self._keys = []
        self._pairs = []
        for key, value in model_state.items():
            if not value.is_floating_point():
                continue
            shadow = value.detach().clone().float()
            self._keys.append(key)
            self.shadow[key] = shadow
            self._pairs.append((shadow, value))

    def _rebuild_pairs(self, model_state: Dict[str, torch.Tensor]) -> None:
        """按当前模型张量重建「影子 -> 模型张量」引用对，并保证设备/dtype 一致。

        - 过滤掉已不在模型里的键（模型结构变化时不允许影子继续参与更新）；
        - 影子统一搬到对应模型张量的设备、并保持 ``float32``（EMA 只做浮点平均）；
        - 缓存引用对供 ``on_batch_end`` 原地更新使用。
        """
        keys = [key for key in self._keys if key in self.shadow and key in model_state]
        pairs: List[tuple] = []
        for key in keys:
            value = model_state[key]
            shadow = self.shadow[key]
            if shadow.device != value.device or shadow.dtype != torch.float32:
                shadow = shadow.detach().to(device=value.device, dtype=torch.float32)
                self.shadow[key] = shadow
            pairs.append((shadow, value))
        self._keys = keys
        self._pairs = pairs

    def on_batch_end(
        self, trainer: Any, batch_idx: int, logs: Dict[str, float], mode: str, batch=None
    ) -> None:
        """训练 batch 后更新 EMA 影子权重（仅在真正发生 optimizer step 时，`BUG-034`）。

        梯度累积（``accumulate_grad_batches > 1``）时，一个优化步包含多个 micro-batch；
        此前每个 micro-batch 都调用本钩子更新影子，等效 decay^accum，EMA 窗口随累积
        配置漂移。修复后读取 ``trainer.optimizer_stepped``：只有窗口末真正执行
        ``optimizer.step()`` 的 batch 才更新（``accumulate_grad_batches=1`` 时每 batch
        一步，行为不变；无该属性的旧 Trainer/测试替身默认按每 train batch 更新）。

        使用**原地**运算（``mul_().add_()``）。v1.0.0 写成
        ``shadow[k] = decay * shadow[k] + (1 - decay) * v.float()``，
        每步都为每个参数新建一个张量 —— 对一个 25M 参数的模型相当于每步
        多分配 100MB，实测 EMA 开销占训练总耗时 **17%**（目标 < 3%）。

        防御：正常情况下引用对在 ``on_train_begin`` 已对齐设备；若模型在回调初始化
        之后又被搬到别的设备（如外部 ``.to(device)`` / 换卡 resume），这里自动
        重建引用对而不是让首个 batch 抛 device mismatch（`DR-TRAIN-05`）。
        """
        if mode != "train":
            return
        # BUG-034：EMA 每个优化步只更新一次；梯度累积窗口内的 micro-batch 跳过。
        if not bool(getattr(trainer, "optimizer_stepped", True)):
            return
        if self._pairs and self._pairs[0][0].device != self._pairs[0][1].device:
            _log(
                trainer,
                "warning",
                "EMA 影子与模型张量设备不一致，已按当前模型重建引用对"
                "（on_train_begin 之后模型被搬运过）",
            )
            self._rebuild_pairs(trainer.model.state_dict())
        with torch.no_grad():
            decay = self._effective_decay(trainer)
            weight = 1.0 - decay
            for shadow, value in self._pairs:
                shadow.mul_(decay).add_(value.detach(), alpha=weight)

    def on_validation_begin(self, trainer: Any) -> None:
        """验证前把 EMA 权重同步到模型。"""
        if not self.swap_for_validation:
            return
        self._saved = {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}
        state = {k: v.float() for k, v in self.shadow.items()}
        missing, unexpected = trainer.model.load_state_dict(state, strict=False)
        if missing:
            _log(trainer, "warning", f"EMA swap missing keys: {missing}")

    def on_validation_end(self, trainer: Any) -> None:
        """验证后恢复模型原始权重。"""
        if not self.swap_for_validation:
            return
        trainer.model.load_state_dict(self._saved)

    def on_train_end(self, trainer: Any) -> None:
        """训练结束：按 save_final 导出 ema_last.pt（纯 CPU float state_dict）。"""
        if not self.save_final or not getattr(trainer, "work_dir", None):
            return
        path = os.path.join(trainer.work_dir, "ema_last.pt")
        # 影子可能已在 CUDA 上（resume 后被搬到模型设备）：导出前统一 .cpu()，
        # 保证产物是设备无关的纯权重、可被 map_location 无关地加载（DR-ART-06）。
        torch.save({k: v.float().cpu() for k, v in self.shadow.items()}, path)
        _log(trainer, "info", f"EMA 权重已导出到 {path}")

    def state_dict(self) -> Dict[str, Any]:
        """返回 EMA 影子权重状态。"""
        return {
            "decay": self.decay,
            "decay_warmup_epochs": self.decay_warmup_epochs,
            "shadow": self.shadow,
            "keys": list(self._keys),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """恢复 EMA 影子权重（``_pairs`` 在 ``on_train_begin`` 里重建）。"""
        self.decay = state.get("decay", self.decay)
        self.decay_warmup_epochs = state.get("decay_warmup_epochs", self.decay_warmup_epochs)
        self.shadow = state.get("shadow", self.shadow)
        keys = state.get("keys")
        # 旧格式（v1.0.0）没有 keys：从 shadow 反推，保持向后兼容
        self._keys = list(keys) if keys is not None else list(self.shadow)
        self._pairs = []


__all__ = ["EMA"]
