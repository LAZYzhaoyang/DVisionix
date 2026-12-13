# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 早停回调。
"""早停回调。

``restore_best_weights`` 的回退链：优先内存快照，``--resume`` 续训后回退到
``work_dir/checkpoints/best.pt``。恢复时一律作用在**未包装**模型上（DDP / ``torch.compile``
的包装会把 state_dict 键加上 ``module.`` / ``_orig_mod.`` 前缀，直接对包装模型加载
``strict=False`` 会静默一个张量都不加载），并校验键匹配覆盖率与逐张量一致性
（``BUG-029``）。DDP 下 rank0 恢复后通过 ``on_train_end`` 广播给其它 rank。
"""

import os
from typing import Any, Dict, Optional

import torch

from ..checkpoint import normalise_state_dict, unwrap_module
from .base import Callback, _log

#: 恢复最优权重时允许的**最低键匹配覆盖率**。
#: 低于该值说明 state_dict 与当前模型根本对不上（包装前缀未剥离、模型结构不同、
#: 文件损坏等），必须显式报错而不是 ``strict=False`` 静默跳过（``BUG-029``）。
_MIN_RESTORE_COVERAGE = 0.5


class EarlyStopping(Callback):
    """早停机制。"""

    def __init__(
        self,
        monitor: str = "val_loss",
        mode: str = "min",
        patience: int = 5,
        min_delta: float = 0.0,
        restore_best_weights: bool = True,
    ):
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights

        if mode == "min":
            self.best_value = float("inf")
            self.is_better = lambda x, best: x < best - min_delta
        else:
            self.best_value = float("-inf")
            self.is_better = lambda x, best: x > best + min_delta

        self.wait = 0
        self.stopped_epoch = 0
        self.best_weights = None
        #: rank0 恢复后的**完整未包装** state_dict（CPU 张量），供 ``on_train_end``
        #: 广播给其它 rank，保证早停后各 rank 权重一致（``BUG-029``）。
        self._restored_state: Optional[Dict[str, torch.Tensor]] = None

    # ------------------------------------------------------------------
    # 恢复最优权重
    # ------------------------------------------------------------------
    @staticmethod
    def _is_rank0(trainer: Any) -> bool:
        is_rank0 = getattr(trainer, "_is_rank0", None)
        if callable(is_rank0):
            return bool(is_rank0())
        return True

    @staticmethod
    def _target_model(trainer: Any) -> Any:
        """取未包装模型：恢复必须落在真实模型上，而不是 DDP/compile 包装对象。"""
        return unwrap_module(getattr(trainer, "model", None))

    def _snapshot_weights(self, trainer: Any) -> Optional[Dict[str, torch.Tensor]]:
        """把当前最优权重存成内存快照（未包装键，CPU 张量）。"""
        model = self._target_model(trainer)
        if model is None:
            return None
        return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    def _load_state_into_model(
        self, trainer: Any, model_state: Dict[str, Any], source: str
    ) -> Optional[Dict[str, torch.Tensor]]:
        """把 ``model_state`` 加载到未包装模型，并校验覆盖率 / 逐张量一致。

        两侧都兼容 DDP（``module.``）/ ``torch.compile``（``_orig_mod.``）前缀；
        ``strict=False`` 只用于容忍少量结构差异，**不再**作为静默失败的挡箭牌：
        覆盖率低于阈值或已匹配键的数值不一致都会返回 ``None`` 并输出 error 日志。

        Returns:
            加载成功时返回模型当前的完整未包装 state_dict（CPU 副本，供 DDP 广播）；
            失败返回 ``None``。
        """
        model = self._target_model(trainer)
        if model is None or not model_state:
            _log(
                trainer,
                "error",
                f"恢复最优权重失败：{source} 没有可用权重，或当前没有模型",
            )
            return None

        target_state = model.state_dict()
        total = len(target_state)
        aligned = normalise_state_dict(dict(model_state), model)
        matched = [key for key in target_state if key in aligned]
        coverage = len(matched) / total if total else 0.0
        if coverage < _MIN_RESTORE_COVERAGE:
            _log(
                trainer,
                "error",
                f"从 {source} 恢复最优权重失败：仅 {len(matched)}/{total} 个张量键匹配"
                f"（覆盖率 {coverage:.0%}，低于阈值 {_MIN_RESTORE_COVERAGE:.0%}）。"
                "典型原因是 DDP('module.')/torch.compile('_orig_mod.') 包装前缀未剥离，"
                "或 checkpoint 与当前模型结构不一致；已拒绝静默加载，"
                "模型保持在最后一个 epoch 的权重（BUG-029）。",
            )
            return None

        try:
            model.load_state_dict(aligned, strict=False)
        except Exception as exc:  # pragma: no cover - 依赖具体文件/结构损坏情况
            _log(trainer, "error", f"从 {source} 恢复权重失败：{type(exc).__name__}: {exc}")
            return None

        # 逐张量校验：strict=False 容忍部分键缺失，但「已匹配」的键必须与来源逐值一致
        applied = model.state_dict()
        mismatched = []
        for key in matched:
            expected = aligned[key]
            if not isinstance(expected, torch.Tensor):
                mismatched.append(key)
                continue
            actual_value = applied[key].detach().to("cpu")
            expected_value = expected.detach().to("cpu")
            if actual_value.shape != expected_value.shape or not torch.equal(
                actual_value, expected_value.to(actual_value.dtype)
            ):
                mismatched.append(key)
        if mismatched:
            _log(
                trainer,
                "error",
                f"从 {source} 恢复后逐张量校验失败：{len(mismatched)} 个键与来源不一致"
                f"（示例：{mismatched[:3]}）；模型可能处于部分恢复状态。",
            )
            return None

        missing = [key for key in target_state if key not in aligned]
        unexpected = [key for key in aligned if key not in target_state]
        if missing:
            _log(
                trainer,
                "warning",
                f"从 {source} 恢复时缺失 {len(missing)} 个键（示例：{missing[:3]}），"
                "这些键保持当前值。",
            )
        if unexpected:
            _log(
                trainer,
                "warning",
                f"从 {source} 恢复时忽略 {len(unexpected)} 个多余键"
                f"（示例：{unexpected[:3]}）。",
            )
        _log(
            trainer,
            "info",
            f"Restored best model weights from {source}" f"（{len(matched)}/{total} 个张量匹配）。",
        )
        return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    def _restore_best(self, trainer: Any) -> bool:
        """恢复最优权重：优先内存快照，resume 后回退磁盘 ``best.pt``。"""
        if self.best_weights is not None:
            restored = self._load_state_into_model(
                trainer, self.best_weights, source="内存最优权重快照"
            )
            if restored is not None:
                self._restored_state = restored
                return True
            self.best_weights = None  # 快照不可用则继续尝试磁盘
        return self._restore_from_disk(trainer)

    def _restore_from_disk(self, trainer: Any) -> bool:
        """从 ``work_dir/checkpoints/best.pt`` 恢复最优权重（未包装模型）。

        ``best_weights`` 是内存里的模型副本，**不会**写进 checkpoint（否则每次保存
        都要额外复制一份完整权重），所以续训后它恒为 ``None``；此时改用磁盘上的
        best.pt 兜底。该文件由本项目的 ``ModelCheckpoint`` 产出，因此用
        ``weights_only=False`` 读取（含 RNG 等非张量状态）。
        """
        work_dir = getattr(trainer, "work_dir", None)
        if not work_dir or self._target_model(trainer) is None:
            return False
        path = os.path.join(work_dir, "checkpoints", "best.pt")
        if not os.path.exists(path):
            return False
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:  # pragma: no cover - 依赖具体文件损坏情况
            _log(trainer, "warning", f"读取最优 checkpoint 失败：{exc}")
            return False
        model_state = state.get("model_state_dict") if isinstance(state, dict) else state
        if not model_state:
            _log(
                trainer,
                "warning",
                f"最优 checkpoint {path} 不含 model_state_dict，无法恢复最优权重。",
            )
            return False
        restored = self._load_state_into_model(trainer, model_state, source=path)
        if restored is None:
            return False
        self._restored_state = restored
        return True

    # ------------------------------------------------------------------
    # 回调钩子
    # ------------------------------------------------------------------
    def on_epoch_end(self, trainer: Any, epoch: int, logs: Dict[str, float]) -> None:
        """epoch 结束：监控指标连续未改善则触发早停。"""
        # DDP 下只有 rank0 持有全局指标（rank≠0 的 val_* 恒为 0），必须由 rank0
        # 单方面决策；训练循环会在 epoch 末尾用 _broadcast_stop_training 同步结论。
        # 否则各 rank 会在不同 epoch 停止，先停的 rank 退出循环而其它 rank 继续
        # 进入下一轮集合通信 → 永久 hang。
        is_rank0 = getattr(trainer, "_is_rank0", None)
        if callable(is_rank0) and not is_rank0():
            return

        current = logs.get(self.monitor)
        if current is None:
            return

        if self.is_better(current, self.best_value):
            self.best_value = current
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = self._snapshot_weights(trainer)
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                trainer.stop_training = True
                _log(trainer, "warning", f"Early stopping at epoch {epoch + 1}")
                if self.restore_best_weights and not self._restore_best(trainer):
                    # 续训后本进程没有内存快照、磁盘 best.pt 也不可用/对不上：
                    # 必须明确告警，而不是让用户以为拿到了 best 模型。
                    _log(
                        trainer,
                        "warning",
                        "restore_best_weights 已开启，但未能从内存快照或 "
                        "work_dir/checkpoints/best.pt 恢复最优权重；"
                        "模型保持在最后一个 epoch 的权重。",
                    )

    def on_train_end(self, trainer: Any) -> None:
        """DDP 下把 rank0 恢复的最优权重广播给其它 rank（``BUG-029``）。

        恢复动作只在 rank0 执行（只有它做早停决策、也只有它知道哪一轮是最后），
        其它 rank 的 ``on_epoch_end`` 不参与决策。这里选择在 ``on_train_end``
        广播而不是 ``on_epoch_end``：``on_train_end`` 在所有 rank 上**必然各调用
        一次**，集合通信顺序确定；若放在决策分支里，rank≠0 不知道何时该参与，
        轻则权重不一致，重则集合通信失步 hang。

        秩间一致性：rank0 发送恢复后的**完整未包装** state_dict（CPU 张量），
        非 rank0 用同一套覆盖率/逐张量校验逻辑加载，因此各 rank 最终权重与
        ``best.pt`` 逐张量一致。没有发生恢复时 payload 为 ``None``，广播是
        一次空操作（每个训练只一次，开销可忽略）。
        """
        if not self.restore_best_weights or not bool(getattr(trainer, "is_distributed", False)):
            return
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return
        is_rank0 = self._is_rank0(trainer)
        payload = self._restored_state if is_rank0 else None
        objects = [payload]
        dist.broadcast_object_list(objects, src=0)
        received = objects[0]
        if received is not None and not is_rank0:
            self._load_state_into_model(trainer, received, source="rank0 广播的最优权重")

    def state_dict(self) -> Dict[str, Any]:
        """返回早停状态（best_value / patience 计数）。"""
        return {
            "best_value": self.best_value,
            "wait": self.wait,
            "stopped_epoch": self.stopped_epoch,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """恢复早停状态。"""
        self.best_value = state.get("best_value", self.best_value)
        self.wait = state.get("wait", self.wait)
        self.stopped_epoch = state.get("stopped_epoch", self.stopped_epoch)


__all__ = ["EarlyStopping"]
