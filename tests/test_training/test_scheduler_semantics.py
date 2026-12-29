# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-035 回归：one_cycle step 粒度 / plateau monitor 校验与告警 / compile 首步降级。
"""BUG-035 回归：scheduler 语义与 compile 首步降级。

修复前（P2 审计）：

- ``one_cycle`` 内部按 PyTorch ``OneCycleLR(total_steps=100)`` 构造，但 Trainer 只在
  epoch 末 step 一次 → LR 曲线与 1cycle 语义完全不符；
- ``training.scheduler: {type: plateau}`` 未配 ``monitor`` 时构造出
  ``ReduceLROnPlateau``，到首个 epoch 末 ``scheduler.step()`` 才抛 ``TypeError``；
  ``monitor`` 已配置但 epoch 日志里没有该键时静默不 step（`DR-TRAIN-03`）；
- ``torch.compile`` 降级只覆盖构造期；包装成功但首步执行失败（unsupported op）时训练
  直接崩溃。

修复后（本文件锁定）：

- ``one_cycle`` 按 **optimizer step** 调度：Trainer 在每个优化步后 step（DDP 下仍
  rank0 step + 广播 LR/状态），总步数 = ``num_epochs × ceil(batches/accum)`` 或显式
  ``total_steps``；LR 序列与 PyTorch ``OneCycleLR`` 参考逐点一致；
- plateau 族缺 ``monitor`` 在**构建期**抛 ``ConfigError``（含 hint）；非 plateau 配置
  ``monitor`` 也报错；``monitor`` 键本轮缺失时明确告警并跳过 step（不再静默）；
- ``compile=True`` 首步前向/反向失败时自动回退 eager（不重建模型/优化器/DDP 包装，
  参数引用不变）并告警；正常路径状态/权重/checkpoint 契约不变。
"""

import os
import socket
import subprocess
import sys

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from dvisionix.errors import ConfigError
from dvisionix.training import (
    Callback,
    ClassificationTask,
    ModelCheckpoint,
    Trainer,
    build_scheduler,
)
from dvisionix.training.trainer import _unwrap_module
from tests.fixtures.isolated_models import IsolatedSimpleCNN

NUM_CLASSES = 3
IMAGE_SIZE = 32
BATCH_SIZE = 2
_COSINE_CFG = {"type": "cosine", "T_max": 100}


class _RecordingLogger:
    """捕获告警的轻量 logger（Trainer 只调用 info/warning/log_metrics/log_event）。"""

    def __init__(self):
        self.records = []

    def _add(self, level, msg):
        self.records.append((level, str(msg)))

    def debug(self, msg):
        self._add("debug", msg)

    def info(self, msg):
        self._add("info", msg)

    def warning(self, msg):
        self._add("warning", msg)

    def error(self, msg):
        self._add("error", msg)

    def log_metrics(self, *args, **kwargs):
        return None

    def log_event(self, *args, **kwargs):
        return None

    def warnings(self):
        return [msg for level, msg in self.records if level == "warning"]


class _DS(Dataset):
    def __init__(self, n: int, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.images = torch.randn(n, 3, IMAGE_SIZE, IMAGE_SIZE, generator=gen)
        self.labels = torch.arange(n) % NUM_CLASSES

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index):
        return {"image": self.images[index], "label": self.labels[index]}


class _LRRecorder(Callback):
    """记录初始 LR 与每个 optimizer step 之后的 LR。"""

    def __init__(self):
        self.initial_lr = None
        self.post_step_lrs = []
        self.epoch_end_lrs = []

    def on_train_begin(self, trainer):
        self.initial_lr = float(trainer.optimizer.param_groups[0]["lr"])

    def on_batch_end(self, trainer, batch_idx, logs, mode, batch=None):
        if mode == "train" and bool(getattr(trainer, "optimizer_stepped", False)):
            self.post_step_lrs.append(float(trainer.optimizer.param_groups[0]["lr"]))

    def on_epoch_end(self, trainer, epoch, logs):
        self.epoch_end_lrs.append(float(trainer.optimizer.param_groups[0]["lr"]))


def _new_model(seed: int = 1) -> IsolatedSimpleCNN:
    torch.manual_seed(seed)
    return IsolatedSimpleCNN(num_classes=NUM_CLASSES, in_channels=3)


def _one_cycle_task(max_lr: float = 0.05, **scheduler_extra):
    scheduler_cfg = {"type": "one_cycle", "max_lr": max_lr, **scheduler_extra}
    return ClassificationTask(
        num_classes=NUM_CLASSES,
        optimizer_cfg={"type": "adam", "lr": 1e-2},
        scheduler_cfg=scheduler_cfg,
    )


def _reference_one_cycle_lrs(total_steps: int, max_lr: float = 0.05, initial_lr: float = 1e-2):
    """PyTorch OneCycleLR 参考序列：构造后初始 LR + 每次 step 后的 LR。"""
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=initial_lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=total_steps)
    lrs = [float(opt.param_groups[0]["lr"])]
    for _ in range(total_steps):
        opt.step()  # 与 Trainer 的调用顺序一致（optimizer.step → scheduler.step）
        scheduler.step()
        lrs.append(float(opt.param_groups[0]["lr"]))
    return lrs


# ---------------------------------------------------------------------------
# one_cycle：按 optimizer step 调度，LR 序列与 PyTorch 参考逐点一致
# ---------------------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.parametrize("accum", [1, 2])
def test_one_cycle_steps_per_optimizer_step_matches_pytorch_reference(tmp_path, accum):
    """DoD：one_cycle 按 step 调度，LR 序列与 PyTorch OneCycleLR 手算/参考对拍。"""
    # 10 样本 / batch=2 → 5 个 batch/epoch；max_epochs=2
    # accum=1 → 10 个优化步；accum=2 → ceil(5/2)=3 步/epoch → 6 个优化步
    loader = DataLoader(_DS(10), batch_size=BATCH_SIZE, shuffle=False)
    batches_per_epoch = len(loader)
    steps_per_epoch = (batches_per_epoch + accum - 1) // accum
    total_steps = 2 * steps_per_epoch
    expected_optimizer_steps = 2 * steps_per_epoch

    recorder = _LRRecorder()
    logger = _RecordingLogger()
    trainer = Trainer(
        _one_cycle_task(max_lr=0.05),
        loader,
        None,
        max_epochs=2,
        device="cpu",
        seed=0,
        log_interval=999,
        accumulate_grad_batches=accum,
        work_dir=str(tmp_path),
        callbacks=[recorder],
        logger=logger,
    )
    trainer.fit(_new_model())

    # 1) 优化步数与推导一致；one_cycle 不再在 epoch 末额外 step
    assert trainer.global_step == expected_optimizer_steps
    assert isinstance(trainer.optimizer, torch.optim.Adam)
    final_lr = float(trainer.optimizer.param_groups[0]["lr"])
    ref_lrs = _reference_one_cycle_lrs(total_steps, max_lr=0.05, initial_lr=1e-2)

    # 2) 初始 LR 与每个优化步后的 LR 逐点等于 PyTorch OneCycleLR 参考
    assert recorder.initial_lr == pytest.approx(ref_lrs[0], abs=1e-12)
    assert len(recorder.post_step_lrs) == expected_optimizer_steps, (
        f"accum={accum}：应在每个优化步后 step 一次（共 {expected_optimizer_steps} 次），"
        f"实际记录 {len(recorder.post_step_lrs)} 次"
    )
    assert recorder.post_step_lrs == pytest.approx(ref_lrs[1:], abs=1e-12)
    # 3) epoch 末不再额外 step：最终 LR 等于参考的最后一步（若 epoch 末多 step 会偏离）
    assert final_lr == pytest.approx(ref_lrs[-1], abs=1e-12)
    # 区分度：曲线不是常数（旧的 epoch 级 step + total_steps=100 不会得到该序列）
    assert len(set(round(v, 8) for v in recorder.post_step_lrs)) > 1
    assert not any("monitor" in msg for msg in logger.warnings())


@pytest.mark.integration
def test_one_cycle_lr_sequence_survives_resume(tmp_path):
    """one_cycle 的 step 级状态随 checkpoint 恢复：续训后的 LR 序列接续连续训练。"""
    total_steps = 8  # 8 样本 / batch=2 → 4 batch/epoch × 2 epoch
    ref_lrs = _reference_one_cycle_lrs(total_steps, max_lr=0.05, initial_lr=1e-2)

    def _loader():
        return DataLoader(_DS(8), batch_size=2, shuffle=False)

    # 连续训练 2 epoch
    cont_rec = _LRRecorder()
    cont = Trainer(
        _one_cycle_task(max_lr=0.05),
        _loader(),
        None,
        max_epochs=2,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=str(tmp_path / "cont"),
        callbacks=[cont_rec],
        logger=_RecordingLogger(),
    )
    cont.fit(_new_model())

    # 先训 1 epoch 保存 checkpoint，再 resume 训练第 2 个 epoch。
    # 两段 max_epochs 都保持 2（真实 --resume 复用同一配置）：one_cycle 的
    # total_steps = num_epochs × steps_per_epoch，第一段若改小 max_epochs 会改变
    # total_steps 语义；这里用早停回调在第一段 epoch 0 后提前退出。
    class _StopAfterFirstEpoch(Callback):
        def on_epoch_end(self, trainer, epoch, logs):
            if epoch == 0:
                trainer.stop_training = True

    ckpt_dir = str(tmp_path / "split" / "checkpoints")
    first = Trainer(
        _one_cycle_task(max_lr=0.05),
        _loader(),
        None,
        max_epochs=2,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=str(tmp_path / "split"),
        callbacks=[
            ModelCheckpoint(
                save_dir=ckpt_dir, monitor="val_loss", save_best_only=False, save_last=True
            ),
            _StopAfterFirstEpoch(),
        ],
        logger=_RecordingLogger(),
    )
    first.fit(_new_model())
    assert first.current_epoch == 0 and len(first.history) == 1
    last_path = os.path.join(ckpt_dir, "last.pt")
    resumed_rec = _LRRecorder()
    resumed = Trainer(
        _one_cycle_task(max_lr=0.05),
        _loader(),
        None,
        max_epochs=2,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=str(tmp_path / "split"),
        resume_from=last_path,
        callbacks=[resumed_rec],
        logger=_RecordingLogger(),
    )
    resumed.fit(_new_model())

    assert cont.global_step == total_steps
    assert resumed.global_step == total_steps
    assert cont_rec.post_step_lrs == pytest.approx(ref_lrs[1:], abs=1e-12)
    assert resumed_rec.post_step_lrs == pytest.approx(cont_rec.post_step_lrs[4:], abs=1e-12)
    assert float(resumed.optimizer.param_groups[0]["lr"]) == pytest.approx(ref_lrs[-1], abs=1e-12)


@pytest.mark.unit
def test_one_cycle_builder_derives_and_validates_total_steps():
    """one_cycle 总步数解析：显式 total_steps / epochs×steps_per_epoch / 上下文；非法报错。"""
    from dvisionix.training.optim.schedulers import (
        STEP_GRANULARITY_ATTR,
        is_step_level_scheduler,
    )

    def _opt():
        return torch.optim.SGD([torch.nn.Parameter(torch.zeros(2))], lr=0.1)

    # 显式 total_steps 优先
    sched, monitor = build_scheduler({"type": "one_cycle", "total_steps": 6}, _opt())
    assert monitor is None
    assert sched.total_steps == 6
    assert getattr(sched, STEP_GRANULARITY_ATTR) == "batch"
    assert is_step_level_scheduler(sched)

    # epochs × steps_per_epoch（配置内）
    sched2, _ = build_scheduler({"type": "one_cycle", "epochs": 3, "steps_per_epoch": 4}, _opt())
    assert sched2.total_steps == 12

    # Trainer 上下文（epochs / steps_per_epoch 关键字）
    sched3, _ = build_scheduler({"type": "one_cycle"}, _opt(), epochs=2, steps_per_epoch=5)
    assert sched3.total_steps == 10

    # 配置只给 epochs，steps_per_epoch 由上下文补齐
    sched4, _ = build_scheduler({"type": "one_cycle", "epochs": 2}, _opt(), steps_per_epoch=3)
    assert sched4.total_steps == 6

    # 缺总步数信息 → 构建期 ConfigError（不再静默默认 100）
    with pytest.raises(ConfigError, match="total_steps") as exc_info:
        build_scheduler({"type": "one_cycle"}, _opt())
    assert "num_epochs" in (exc_info.value.hint or "") or "total_steps" in (
        exc_info.value.hint or ""
    )

    # 显式 total_steps 与 epochs/steps_per_epoch 冲突
    with pytest.raises(ConfigError, match="不能同时"):
        build_scheduler(
            {"type": "one_cycle", "total_steps": 6, "epochs": 2, "steps_per_epoch": 3}, _opt()
        )
    # 非法取值
    for bad in (0, -5, 1.5, "10", True):
        with pytest.raises(ConfigError):
            build_scheduler({"type": "one_cycle", "total_steps": bad}, _opt())
    with pytest.raises(ConfigError):
        build_scheduler({"type": "one_cycle", "total_steps": 6, "max_lr": -0.1}, _opt())
    # PyTorch OneCycleLR 参数非法包装为 ConfigError
    with pytest.raises(ConfigError, match="one_cycle"):
        build_scheduler({"type": "one_cycle", "total_steps": 6, "pct_start": 2.0}, _opt())
    # 缺省 max_lr 取 optimizer 当前 lr
    opt = _opt()
    build_scheduler({"type": "one_cycle", "total_steps": 4}, opt)
    assert opt.param_groups[0]["lr"] > 0


# ---------------------------------------------------------------------------
# monitor 校验与告警
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_plateau_without_monitor_raises_config_error_at_build_time():
    """DoD：plateau 族未配 monitor → 构建期 ConfigError（不是首个 epoch 末 TypeError）。"""

    def _opt():
        return torch.optim.SGD([torch.nn.Parameter(torch.zeros(2))], lr=0.1)

    for cfg in (
        {"type": "reduce_on_plateau"},
        {"type": "plateau"},
        {"type": "reduce_on_plateau", "monitor": None},
        {"type": "plateau", "monitor": ""},
    ):
        with pytest.raises(ConfigError, match="monitor") as exc_info:
            build_scheduler(cfg, _opt())
        hint = exc_info.value.hint or ""
        assert "val_loss" in hint, f"hint 应提示配置 monitor: {hint}"
        assert "plateau" in hint.lower(), f"hint 应说明 plateau 族需要 monitor: {hint}"

    # 合法 plateau 仍正常返回 monitor
    sched, monitor = build_scheduler({"type": "reduce_on_plateau", "monitor": "val_loss"}, _opt())
    assert monitor == "val_loss"
    assert isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau)


@pytest.mark.unit
def test_non_plateau_ignores_inherited_monitor():
    """非 plateau 调度器忽略配置里的 monitor（返回 None，不作为 step 参数）。

    配置深合并会让 ``training.scheduler: {type: cosine, ...}`` 从 base.yaml 继承
    ``monitor: val_loss``（官方 ``linear_eval.yaml`` 即如此）；旧实现把它透传给
    Trainer 并调用 ``scheduler.step(metric)``，把指标值误当成 epoch 参数。
    """

    def _opt():
        return torch.optim.SGD([torch.nn.Parameter(torch.zeros(2))], lr=0.1)

    for cfg in (
        {"type": "cosine", "T_max": 10, "monitor": "val_loss"},
        {"type": "step", "step_size": 2, "monitor": "val_loss"},
        {"type": "multi_step", "milestones": [1], "monitor": "val_loss"},
        {"type": "one_cycle", "total_steps": 4, "monitor": "val_loss"},
    ):
        _sched, monitor = build_scheduler(cfg, _opt())
        assert monitor is None, f"{cfg['type']} 不应返回 monitor（只属于 plateau 族）"


@pytest.mark.integration
def test_cosine_with_inherited_monitor_steps_by_epoch_not_metric(tmp_path):
    """回归：cosine 从 base 继承 monitor 时按 epoch 正常调度（不把指标值当 epoch 参数）。"""
    loader = DataLoader(_DS(8), batch_size=4, shuffle=False)
    val_loader = DataLoader(_DS(4, seed=1), batch_size=2, shuffle=False)
    task = ClassificationTask(
        num_classes=NUM_CLASSES,
        optimizer_cfg={"type": "sgd", "lr": 0.1},
        scheduler_cfg={"type": "cosine", "T_max": 2, "monitor": "val_loss"},
    )
    recorder = _LRRecorder()
    trainer = Trainer(
        task,
        loader,
        val_loader,
        max_epochs=2,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=str(tmp_path),
        callbacks=[recorder],
        logger=_RecordingLogger(),
    )
    trainer.fit(_new_model())

    # CosineAnnealingLR(T_max=2, eta_min=0, lr=0.1)：step1 → 0.05，step2 → 0.0
    assert recorder.epoch_end_lrs == pytest.approx([0.05, 0.0], abs=1e-12)


@pytest.mark.unit
def test_linear_warmup_rejects_unsupported_main_schedulers():
    """linear_warmup 不支持 plateau 主调度器与 step 级 one_cycle（构建期 ConfigError）。"""

    def _opt():
        return torch.optim.SGD([torch.nn.Parameter(torch.zeros(2))], lr=0.1)

    with pytest.raises(ConfigError, match="plateau"):
        build_scheduler(
            {
                "type": "linear_warmup",
                "warmup_epochs": 2,
                "scheduler": {"type": "plateau", "monitor": "val_loss"},
            },
            _opt(),
        )
    with pytest.raises(ConfigError, match="one_cycle"):
        build_scheduler(
            {
                "type": "linear_warmup",
                "warmup_epochs": 2,
                "scheduler": {"type": "one_cycle", "total_steps": 10},
            },
            _opt(),
        )
    # 外层从 base 继承的 monitor 被忽略（不返回 monitor、不报错）
    _sched, monitor = build_scheduler(
        {
            "type": "linear_warmup",
            "warmup_epochs": 2,
            "monitor": "val_loss",
            "scheduler": {"type": "step", "step_size": 5},
        },
        _opt(),
    )
    assert monitor is None
    with pytest.raises(ConfigError, match="warmup_epochs"):
        build_scheduler(
            {
                "type": "linear_warmup",
                "warmup_epochs": 0,
                "scheduler": {"type": "step", "step_size": 5},
            },
            _opt(),
        )


@pytest.mark.unit
def test_trainer_fit_rejects_plateau_without_monitor_before_training(tmp_path):
    """Trainer 端：plateau 无 monitor 在 fit 构建期抛 ConfigError（修复前首个 epoch 末 TypeError）。"""
    loader = DataLoader(_DS(8), batch_size=4, shuffle=False)
    task = ClassificationTask(num_classes=NUM_CLASSES, scheduler_cfg={"type": "plateau"})
    trainer = Trainer(
        task,
        loader,
        loader,
        max_epochs=1,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=str(tmp_path),
        logger=_RecordingLogger(),
    )
    with pytest.raises(ConfigError, match="monitor"):
        trainer.fit(_new_model())


@pytest.mark.integration
def test_plateau_missing_monitor_key_warns_and_skips_step(tmp_path):
    """配了 monitor 但 epoch 日志无该键：明确告警（不再静默）且本 epoch 不 step（DR-TRAIN-03）。"""
    loader = DataLoader(_DS(8), batch_size=4, shuffle=False)
    val_loader = DataLoader(_DS(4, seed=1), batch_size=2, shuffle=False)
    task = ClassificationTask(
        num_classes=NUM_CLASSES,
        scheduler_cfg={
            "type": "reduce_on_plateau",
            "monitor": "val_missing_metric",
            "patience": 0,
            "factor": 0.5,
        },
    )
    recorder = _LRRecorder()
    logger = _RecordingLogger()
    trainer = Trainer(
        task,
        loader,
        val_loader,
        max_epochs=2,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=str(tmp_path),
        callbacks=[recorder],
        logger=logger,
    )
    trainer.fit(_new_model())

    # 每 epoch 一条明确告警（说明 monitor 键缺失并跳过 step）
    missing_warnings = [msg for msg in logger.warnings() if "val_missing_metric" in msg]
    assert (
        len(missing_warnings) == 2
    ), f"monitor 键缺失应每 epoch 明确告警，实际 warnings={logger.warnings()}"
    assert any("跳过 scheduler.step" in msg for msg in missing_warnings)
    # 未 step：LR 保持初始值（不静默悄悄 step，也不崩溃）
    assert recorder.initial_lr is not None
    assert recorder.epoch_end_lrs == pytest.approx([recorder.initial_lr] * 2, abs=1e-12)


class _MonitorTask(ClassificationTask):
    """验证 epoch 末返回逐步恶化的 ``val_monitor`` 指标，驱动 plateau 降低 LR。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._calls = 0

    def on_validation_epoch_end(self):
        metrics = super().on_validation_epoch_end()
        self._calls += 1
        metrics["monitor"] = float(self._calls)  # min 模式下持续恶化
        return metrics


@pytest.mark.integration
def test_plateau_with_present_monitor_steps_without_warning(tmp_path):
    """回归：monitor 键存在时正常 step(metric) 且不产生缺失告警。"""
    loader = DataLoader(_DS(8), batch_size=4, shuffle=False)
    val_loader = DataLoader(_DS(4, seed=1), batch_size=2, shuffle=False)
    task = _MonitorTask(
        num_classes=NUM_CLASSES,
        scheduler_cfg={
            "type": "reduce_on_plateau",
            "monitor": "val_monitor",
            "patience": 0,
            "factor": 0.5,
            "mode": "min",
        },
    )
    recorder = _LRRecorder()
    logger = _RecordingLogger()
    trainer = Trainer(
        task,
        loader,
        val_loader,
        max_epochs=2,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=str(tmp_path),
        callbacks=[recorder],
        logger=logger,
    )
    trainer.fit(_new_model())

    assert recorder.initial_lr is not None
    # 第 2 个 epoch 的 val_monitor 恶化 → patience=0 触发降 LR
    assert recorder.epoch_end_lrs[1] < recorder.epoch_end_lrs[0]
    assert recorder.epoch_end_lrs[1] == pytest.approx(recorder.initial_lr * 0.5, abs=1e-12)
    assert not any("monitor" in msg for msg in logger.warnings())


# ---------------------------------------------------------------------------
# compile 首步异常：回退 eager、不重建模型/优化器、正常路径不变
# ---------------------------------------------------------------------------
class _ExplodingCompileWrapper(torch.nn.Module):
    """模拟构造成功但首步前向失败的 compile 包装（unsupported op / 后端失败）。"""

    def __init__(self, module):
        super().__init__()
        self._orig_mod = module
        self.calls = 0

    def forward(self, *args, **kwargs):
        self.calls += 1
        raise RuntimeError("inductor unsupported op: fake compile failure")


class _FailOnceBackward(torch.autograd.Function):
    """首步反向必失败的 autograd.Function（模拟 compiled backward 失败）。"""

    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        raise RuntimeError("compiled backward unsupported")


class _BackwardExplodingCompileWrapper(torch.nn.Module):
    """前向可成功但首次反向失败的 compile 包装。"""

    def __init__(self, module):
        super().__init__()
        self._orig_mod = module
        self._first_forward = True

    def forward(self, *args, **kwargs):
        out = self._orig_mod(*args, **kwargs)
        if self._first_forward:
            self._first_forward = False
            return _FailOnceBackward.apply(out)
        return out


class _CountingCompileWrapper(torch.nn.Module):
    """正常运行路径的 compile 替身：只转发并计数。"""

    def __init__(self, module):
        super().__init__()
        self._orig_mod = module
        self.calls = 0

    def forward(self, *args, **kwargs):
        self.calls += 1
        return self._orig_mod(*args, **kwargs)


def _compile_task():
    return ClassificationTask(
        num_classes=NUM_CLASSES,
        optimizer_cfg={"type": "adam", "lr": 1e-2},
        scheduler_cfg=dict(_COSINE_CFG),
    )


@pytest.mark.integration
def test_compile_first_forward_failure_falls_back_to_eager(tmp_path, monkeypatch):
    """DoD：compile 首步前向抛异常 → 告警 + 回退 eager 完成训练（参数/优化器引用不变）。"""
    wrappers = []

    def _fake_compile(module):
        wrapper = _ExplodingCompileWrapper(module)
        wrappers.append(wrapper)
        return wrapper

    monkeypatch.setattr(torch, "compile", _fake_compile)
    loader = DataLoader(_DS(8), batch_size=2, shuffle=False)
    logger = _RecordingLogger()
    model = _new_model()
    initial_params = {k: v.detach().clone() for k, v in model.named_parameters()}
    task = _compile_task()
    trainer = Trainer(
        task,
        loader,
        None,
        max_epochs=1,
        device="cpu",
        seed=0,
        log_interval=999,
        compile=True,
        work_dir=str(tmp_path),
        logger=logger,
    )
    trainer.fit(model)

    # 1) 训练完成，且编译包装只被尝试一次后即回退
    assert wrappers and wrappers[0].calls == 1
    assert trainer.global_step == len(loader)
    assert trainer._compile_fallback_active() is False
    warnings_text = "\n".join(logger.warnings())
    assert "torch.compile" in warnings_text and "回退 eager" in warnings_text
    # 2) 参数/优化器引用保持有效：权重确实被更新，优化器仍指向同一批参数
    assert isinstance(_unwrap_module(trainer.model), IsolatedSimpleCNN)
    changed = any(
        not torch.equal(param, initial_params[name])
        for name, param in _unwrap_module(trainer.model).named_parameters()
    )
    assert changed, "回退 eager 后权重未更新"
    opt_param_ids = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
    model_param_ids = {id(p) for p in _unwrap_module(trainer.model).parameters()}
    assert opt_param_ids == model_param_ids, "优化器参数引用在回退后失效"
    # 3) checkpoint 仍存未包装键（_orig_mod. 被剥掉）
    ckpt_path = os.path.join(str(tmp_path), "fallback.pt")
    trainer.save_checkpoint(ckpt_path)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
    assert state and not any(k.startswith("_orig_mod.") for k in state)


@pytest.mark.integration
def test_compile_first_backward_failure_falls_back_and_retries(tmp_path, monkeypatch):
    """首步反向阶段 compile 失败：zero_grad 回退 eager 重试成功（窗口尚无累积梯度）。"""
    wrappers = []

    def _fake_compile(module):
        wrapper = _BackwardExplodingCompileWrapper(module)
        wrappers.append(wrapper)
        return wrapper

    monkeypatch.setattr(torch, "compile", _fake_compile)
    loader = DataLoader(_DS(8), batch_size=2, shuffle=False)  # 4 batch
    logger = _RecordingLogger()
    model = _new_model()
    initial = {k: v.detach().clone() for k, v in model.named_parameters()}
    trainer = Trainer(
        _compile_task(),
        loader,
        None,
        max_epochs=1,
        device="cpu",
        seed=0,
        log_interval=999,
        compile=True,
        work_dir=str(tmp_path),
        logger=logger,
    )
    trainer.fit(model)

    assert wrappers and wrappers[0]._first_forward is False
    assert trainer.global_step == len(loader)
    assert trainer._compile_fallback_active() is False
    warnings_text = "\n".join(logger.warnings())
    assert "回退 eager" in warnings_text and "compiled backward unsupported" in warnings_text
    assert any(
        not torch.equal(param, initial[name])
        for name, param in _unwrap_module(trainer.model).named_parameters()
    )


@pytest.mark.integration
def test_compile_normal_path_keeps_wrapper_and_checkpoint_contract(tmp_path, monkeypatch):
    """正常路径不变：包装仍生效、无回退告警、未包装 state_dict 键不变。"""
    wrappers = []

    def _fake_compile(module):
        wrapper = _CountingCompileWrapper(module)
        wrappers.append(wrapper)
        return wrapper

    monkeypatch.setattr(torch, "compile", _fake_compile)
    loader = DataLoader(_DS(8), batch_size=2, shuffle=False)
    logger = _RecordingLogger()
    trainer = Trainer(
        _compile_task(),
        loader,
        None,
        max_epochs=1,
        device="cpu",
        seed=0,
        log_interval=999,
        compile=True,
        work_dir=str(tmp_path),
        logger=logger,
    )
    trainer.fit(_new_model())

    assert wrappers and wrappers[0].calls >= len(loader), "正常路径应走编译包装前向"
    assert trainer._compile_fallback_active() is True
    assert not any("回退 eager" in msg for msg in logger.warnings())
    assert isinstance(_unwrap_module(trainer.model), IsolatedSimpleCNN)
    ckpt_path = os.path.join(str(tmp_path), "normal.pt")
    trainer.save_checkpoint(ckpt_path)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
    assert state and not any(k.startswith("_orig_mod.") or k.startswith("module.") for k in state)


@pytest.mark.integration
def test_compile_forward_failure_and_eager_failure_raises_clear_error(tmp_path, monkeypatch):
    """回退 eager 后仍失败：给出同时含 compile/eager 原因的明确 RuntimeError，不静默。"""

    class _BadModel(IsolatedSimpleCNN):
        def forward(self, x, labels=None):
            raise ValueError("model op broken in eager too")

    def _fake_compile(module):
        return _ExplodingCompileWrapper(module)

    monkeypatch.setattr(torch, "compile", _fake_compile)
    loader = DataLoader(_DS(4), batch_size=2, shuffle=False)
    trainer = Trainer(
        _compile_task(),
        loader,
        None,
        max_epochs=1,
        device="cpu",
        seed=0,
        log_interval=999,
        compile=True,
        work_dir=str(tmp_path),
        logger=_RecordingLogger(),
    )
    with pytest.raises(RuntimeError, match="回退 eager 后仍失败") as exc_info:
        trainer.fit(_BadModel(num_classes=NUM_CLASSES, in_channels=3))
    text = str(exc_info.value)
    assert "compile" in text and "eager" in text and "broken in eager too" in text


# ---------------------------------------------------------------------------
# CPU gloo 2 rank：step 级 scheduler 的 rank0 step + 广播 LR 一致性
# ---------------------------------------------------------------------------
WORLD_SIZE = 2
DDP_SAMPLES = 16
DDP_BATCH = 4


class _DDPLRRecorder(Callback):
    def __init__(self):
        self.post_step_lrs = []
        self.epoch_end_lrs = []

    def on_batch_end(self, trainer, batch_idx, logs, mode, batch=None):
        if mode == "train" and bool(getattr(trainer, "optimizer_stepped", False)):
            self.post_step_lrs.append(float(trainer.optimizer.param_groups[0]["lr"]))

    def on_epoch_end(self, trainer, epoch, logs):
        self.epoch_end_lrs.append(float(trainer.optimizer.param_groups[0]["lr"]))


def _gloo_environment_usable() -> bool:
    probe = "import torch, torch.distributed as d; assert d.is_gloo_available()"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, timeout=180
        )
    except Exception:  # pragma: no cover
        return False
    return proc.returncode == 0


@pytest.fixture(scope="module")
def gloo_ready():
    if not _gloo_environment_usable():
        pytest.skip("当前环境无法启动 torch gloo 子进程，跳过 DDP scheduler/compile 用例")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _ddp_loader() -> DataLoader:
    return DataLoader(_DS(DDP_SAMPLES, seed=5), batch_size=DDP_BATCH, shuffle=True)


def _ddp_one_cycle_worker(rank: int, world_size: int, port: int, queue) -> None:
    try:
        from tests.fixtures.isolated_models import (
            register_isolated_models,
            unregister_isolated_models,
        )

        register_isolated_models()
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        import torch.distributed as dist

        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
        recorder = _DDPLRRecorder()
        logger = _RecordingLogger()
        trainer = Trainer(
            _one_cycle_task(max_lr=0.05),
            _ddp_loader(),
            None,
            max_epochs=1,
            device="cpu",
            strategy="ddp",
            seed=0,
            log_interval=999,
            callbacks=[recorder],
            logger=logger,
        )
        trainer.fit(_new_model())
        queue.put(
            {
                "ok": True,
                "rank": rank,
                "global_step": int(trainer.global_step),
                "post_step_lrs": list(recorder.post_step_lrs),
                "epoch_end_lrs": list(recorder.epoch_end_lrs),
                "final_lr": float(trainer.optimizer.param_groups[0]["lr"]),
                "last_epoch": int(getattr(trainer.scheduler, "last_epoch", -1)),
                "warnings": logger.warnings(),
            }
        )
        dist.barrier()
    except Exception as exc:  # pragma: no cover
        import traceback

        queue.put(
            {
                "ok": False,
                "rank": rank,
                "error": f"{type(exc).__name__}: {exc}",
                "tb": traceback.format_exc(),
            }
        )
    finally:
        unregister_isolated_models()
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()


def _ddp_compile_fallback_worker(rank: int, world_size: int, port: int, queue) -> None:
    try:
        from tests.fixtures.isolated_models import (
            register_isolated_models,
            unregister_isolated_models,
        )

        register_isolated_models()
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        import torch.distributed as dist

        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
        # 在 worker 内把 torch.compile 替换为「构造成功、首步前向失败」的假包装
        torch.compile = lambda module: _ExplodingCompileWrapper(module)
        logger = _RecordingLogger()
        recorder = _DDPLRRecorder()
        trainer = Trainer(
            _compile_task(),
            _ddp_loader(),
            None,
            max_epochs=1,
            device="cpu",
            strategy="ddp",
            seed=0,
            log_interval=999,
            compile=True,
            callbacks=[recorder],
            logger=logger,
        )
        trainer.fit(_new_model())
        model = _unwrap_module(trainer.model)
        param_checksum = float(sum(p.detach().double().sum().item() for p in model.parameters()))
        queue.put(
            {
                "ok": True,
                "rank": rank,
                "global_step": int(trainer.global_step),
                "fallback_active": bool(trainer._compile_fallback_active()),
                "warnings": logger.warnings(),
                "final_lr": float(trainer.optimizer.param_groups[0]["lr"]),
                "post_step_lrs": list(recorder.post_step_lrs),
                "param_checksum": param_checksum,
            }
        )
        dist.barrier()
    except Exception as exc:  # pragma: no cover
        import traceback

        queue.put(
            {
                "ok": False,
                "rank": rank,
                "error": f"{type(exc).__name__}: {exc}",
                "tb": traceback.format_exc(),
            }
        )
    finally:
        unregister_isolated_models()
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()


def _run_two_processes(worker) -> dict:
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    try:
        torch.multiprocessing.spawn(
            worker, args=(WORLD_SIZE, port, queue), nprocs=WORLD_SIZE, join=True
        )
    except Exception as exc:
        if queue.empty():
            raise AssertionError(
                f"双进程启动失败且未回传结果：{type(exc).__name__}: {exc}"
            ) from exc
        raise
    results = {}
    for _ in range(WORLD_SIZE):
        try:
            result = queue.get(timeout=180)
        except Exception as exc:  # pragma: no cover
            raise AssertionError(f"子进程未回传结果（疑似死锁）：{exc}") from exc
        assert result[
            "ok"
        ], f"rank{result.get('rank')} 失败：{result.get('error')}\n{result.get('tb', '')}"
        results[result["rank"]] = result
    assert set(results) == set(range(WORLD_SIZE))
    return results


@pytest.mark.ddp
def test_ddp_one_cycle_lr_stays_in_sync(gloo_ready):
    """DDP + step 级 one_cycle：各 rank 的 LR 序列一致，且与 PyTorch 参考一致。"""
    results = _run_two_processes(_ddp_one_cycle_worker)
    r0, r1 = results[0], results[1]

    # 每 rank 每 epoch：16 样本 / 2 rank = 8 样本；batch=4 → 2 个 batch → 2 个优化步
    ref_lrs = _reference_one_cycle_lrs(2, max_lr=0.05, initial_lr=1e-2)
    for result in (r0, r1):
        assert result["global_step"] == 2
        assert result["post_step_lrs"] == pytest.approx(ref_lrs[1:], abs=1e-12)
        assert result["final_lr"] == pytest.approx(ref_lrs[-1], abs=1e-12)
        assert result["last_epoch"] == 2
        assert not any("monitor" in msg for msg in result["warnings"])
    assert r0["post_step_lrs"] == pytest.approx(r1["post_step_lrs"], abs=1e-12)
    assert r0["epoch_end_lrs"] == pytest.approx(r1["epoch_end_lrs"], abs=1e-12)


@pytest.mark.ddp
def test_ddp_compile_first_step_failure_falls_back_on_all_ranks(gloo_ready):
    """DDP + compile 首步前向失败：各 rank 回退 eager 完成训练，LR/参数保持一致。"""
    results = _run_two_processes(_ddp_compile_fallback_worker)
    r0, r1 = results[0], results[1]
    for result in (r0, r1):
        assert result["global_step"] == 2
        assert result["fallback_active"] is False
        assert any("回退 eager" in msg for msg in result["warnings"])
        assert result["final_lr"] == pytest.approx(r0["final_lr"], abs=1e-12)
    assert r0["post_step_lrs"] == pytest.approx(r1["post_step_lrs"], abs=1e-12)
    assert r0["param_checksum"] == pytest.approx(r1["param_checksum"], abs=1e-6)
