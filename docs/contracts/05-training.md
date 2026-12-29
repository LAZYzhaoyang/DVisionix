# 训练 API 契约（training）

> 状态: 草稿
> 受众: agent / 维护者
> 更新触发: 修改 `dvisionix/training/` 的公开类 / 方法签名 / 回调钩子 / checkpoint 结构 / 优化器与调度器注册名 / workdir 规则时**必须**同步
> 相关: `docs/contracts/00-conventions.md`、`docs/contracts/04-models.md`、`docs/domain/training-semantics.md`、`docs/domain/artifact-contract.md`、`ADR-0012`、`ADR-0013`、`BUG-027`~`BUG-055`（fixed）、`BUG-056`/`057`/`064`/`070`（open）、`TD-034`/`TD-043`/`TD-044`/`TD-048`、`docs/todo/status.md`

本文件是 `dvisionix/training/` 的公开 API 契约与训练语义索引。训练产物格式、`history.csv`
列语义与 `val_` 前缀等**产物级**规则由 `docs/domain/artifact-contract.md`（`DR-ART-*`）定义；
本文件只规定 API 与调用顺序。

## 1. 范围与稳定性

- 覆盖的公开对象：`BaseTask` 与内置任务契约；`Trainer`；`Callback` / `CallbackList`；
  内置回调（`ModelCheckpoint` / `EarlyStopping` / `EMA` / `ProgressBar` / `DistillCallback`）；
  `training.contract` 的校验函数；`checkpoint.load_backbone` /
  `strip_wrapper_prefixes`；`OPTIMIZERS` / `SCHEDULERS` 与 `build_*`；`workdir` 工具；
  `build_task` / `build_trainer` / `build_callbacks`；S1-T 的 `dvisionix.assembly`
  （`train_from_config` / `evaluate_from_config`）与 `dvisionix.extensions` 装配契约（见 `C-TRAIN-17`）。
- 不覆盖：训练循环内部实现细节（batch 级日志聚合、DDP gather 实现）；各任务的具体前向；
  `utils.logging` 的日志格式（见 `docs/domain/artifact-contract.md`）。
- 稳定性：
  - `stable`：`Trainer` 公开方法与构造参数、`BaseTask` 契约、`Callback` 钩子、checkpoint
    schema、`load_backbone`、workdir 函数、优化器/调度器注册名。
  - `experimental`：`training.contract` 渐进式契约（未声明能力的自定义任务被跳过校验）、
    `DistillCallback`、`MultiTaskClassificationTask` 的按任务指标。

## 2. 公开 API

### 2.1 Task 契约

#### C-TRAIN-01 `BaseTask` 构造与类属性

| 项 | 内容 |
|---|---|
| 构造 | `BaseTask(optimizer_cfg=None, scheduler_cfg=None, loss=None, metrics=None)` |
| 默认 | `optimizer_cfg={"type":"adam","lr":1e-3}`；`scheduler_cfg={"type":"reduce_on_plateau","monitor":"val_loss"}`；`loss` 经 `build_losses` 构建；`metrics` 为 `MetricCollection` 或配置 |
| 类属性 | `task_type: str = ""`；`accepted_model_tasks: tuple = ()`；`accepted_data_types: tuple = ()`；`required_batch_fields: tuple = ("image",)` |
| 实例属性 | `non_blocking: bool = False`（由 `Trainer.fit` 按配置写入）；`metrics` 可能为 `None`；`scheduler_context: dict`（默认 `{}`，`Trainer.fit` 在 `configure_optimizers` 前写入 `{"epochs", "steps_per_epoch"}` 供 `one_cycle` 推导总步数，`BUG-035`） |
| 约束 | 未声明 `accepted_model_tasks` / `accepted_data_types` 的任务会被渐进式契约**跳过**对应校验（`DR-TRAIN-14`）；`required_batch_fields` 必须覆盖 `training_step` 真正读取的键 |

#### C-TRAIN-02 任务钩子

| 方法 | 签名 | 契约 |
|---|---|---|
| `build_transforms` | `@classmethod build_transforms(cls, train: bool, image_size: int, mean=None, std=None)` | 返回该任务的预设 `TransformPipeline`；`mean`/`std` 为 `data.mean/std` 经 `resolve_normalization` 解析后的归一化参数（`None` 回退 ImageNet；内置任务均透传到预设 pipeline，`BUG-045` fixed@61fc886）；默认返回 `None`；`tools/train.py` 收到 `None` 抛 `ConfigError` |
| `to_device` | `to_device(value, device)` | 递归搬运，遵循 `self.non_blocking` |
| `reset_metrics` | `reset_metrics() -> None` | 重置 `self.metrics`（`None` 时 no-op） |
| `update_metrics` | `update_metrics(preds, targets) -> None` | 默认把 `(preds, targets)` 广播给 `MetricCollection.update`；检测/多任务/掩码任务可覆盖 |
| `on_validation_epoch_end` | `on_validation_epoch_end() -> dict[str, float]` | compute 并 reset 指标；`Trainer` 对每个验证 epoch **只调用一次**（`DR-TRAIN-02`） |
| `configure_optimizers` | `configure_optimizers(model) -> dict` | 返回 `{"optimizer","lr_scheduler","monitor"}`；`Trainer` 兼容 `(optimizer, scheduler)` 二元组与仅 optimizer 两形态；默认实现把 `task.scheduler_context` 透传给 `build_scheduler`（自定义任务重写时应保持透传，`BUG-035`） |
| `training_step` | `(model, batch, device) -> dict` | **抽象**；必须返回含 `loss` 的 dict；可含任意标量分项（进日志） |
| `validation_step` | `(model, batch, device) -> dict` | **抽象**；应返回 `{"loss","preds","targets"}` 供指标更新与 epoch 汇总 |
| `state_dict` / `load_state_dict` | 可选 | 有内部状态的任务（如 `LinearEvalTask` 的线性头）实现后被写入/恢复 checkpoint 的 `task_state_dict` |

#### C-TRAIN-03 内置任务契约属性

配置顶层 `task_type` 只接受 `dvisionix.config.schema.TASK_TYPES` 的值（`classification` /
`detection` / `segmentation` / `multi_task_classification` / `simclr`）；`MultiLabelTask` /
`LinearEvalTask` / `MaskFormerTask` 需在 `task.type` 显式指定。

| Task 类 | `task_type` | `accepted_model_tasks` | `accepted_data_types` | `required_batch_fields` |
|---|---|---|---|---|
| `ClassificationTask` | `classification` | `("classification",)` | `("classification",)` | `("image","label")` |
| `MultiLabelTask` | `multi_label` | `("classification",)` | `("multi_label",)` | `("image","label")` |

> `MultiLabelTask` 的指标契约（`BUG-041` fixed@fbeb349）：未显式配置 `metrics` 时默认使用 `multi_label_metrics` 预设（`ml_accuracy`/`ml_precision`/`ml_recall`/`ml_f1`/`ml_map`，epoch 日志键 `val_ml_*`）；显式配置内置单标签/分割/检测/全景指标会在**构建期**抛 `ConfigError`（列出可用多标签指标）；用户自定义指标（模块不在 `dvisionix.metrics` 下）放行。默认损失 `BinaryCrossEntropy`。
| `DetectionTask` | `detection` | `("detection",)` | `("detection",)` | `("image","boxes","labels")` |
| `SegmentationTask` | `segmentation` | `("segmentation",)` | `("segmentation",)` | `("image","mask")` |
| `MaskFormerTask` | `segmentation` | `("segmentation",)` | `("segmentation","instance_segmentation","panoptic_segmentation")` | `("image","mask")` |
| `SimCLRTask` | `simclr` | `("classification",)` | `("simclr",)` | `("image1","image2")` |
| `LinearEvalTask` | `linear_eval` | `("classification",)` | `("classification",)` | `("image","label")` |
| `MultiTaskClassificationTask` | `multi_task_classification` | `("multi_task_classification",)` | `("multi_task_classification",)` | `("image","label","task")` |

`LinearEvalTask` 未显式配置 `metrics` 时**默认使用 classification 预设**（accuracy/precision/
recall/f1；`BUG-036` fixed@5036eb9），因此官方 `linear_eval` 配置的 `checkpoint.monitor:
val_accuracy` 能产出 `best.pt`/`best_metrics.csv`；显式 `metrics`（含空 list）优先，不覆盖
调用方意图。**已知缺口**：`LinearEvalTask` 在 DDP/`torch.compile` 包装模型下直接访问
`model.backbone` 会崩（`BUG-056` open，P1）；`task` 段配置未做 schema 校验、`LinearEvalTask`
的 `**kwargs` 会吞掉拼写错误（`BUG-069` open）。

任务名到类的映射由 `tools/train.py` 的 `_TASK_MAPPING` 给出，必须与
`schema.TASK_TYPES` 的键集合完全一致（测试守护）。`build_task(cfg)` 按 `TASKS` 注册表构建
（单键注册，名称即类名）。

### 2.2 Trainer

#### C-TRAIN-04 `Trainer.__init__`

| 项 | 内容 |
|---|---|
| 签名 | `Trainer(task, train_loader, val_loader=None, callbacks=None, work_dir=None, device="auto", max_epochs=10, gradient_clip_val=None, gradient_clip_value=None, log_interval=50, amp=False, accumulate_grad_batches=1, seed=None, resume_from=None, strategy="auto", devices=None, find_unused_parameters=False, compile=False, channels_last=False, logger=None, config_hash=None, non_blocking=False)` |
| 设备解析 | `device="auto"` → `utils.get_device`（CUDA→MPS→CPU）；`strategy` 自动判 DDP：进程组已初始化且 `world_size>1`，或环境含 `RANK`/`WORLD_SIZE>1`；显式 `strategy="ddp"` 但未初始化进程组 → `RuntimeError` |
| 分布式 | DDP 后端按实际设备选 `nccl`（CUDA）或 `gloo`（CPU）；CUDA DDP 按 `devices[LOCAL_RANK]` 绑卡；train/val loader 重建为 `DistributedSampler(drop_last=True, seed=training.seed)` + DataLoader `drop_last=True`（`BUG-032` fixed@924e940：不复制样本、每 epoch 丢尾样本；`seed` 缺省 0）；每 epoch `set_epoch` 用**绝对 epoch**（resume 对齐，`BUG-033`） |
| AMP | 仅 `amp=True` 且设备为 CUDA 时创建 `GradScaler` 并启用 autocast；CPU/MPS 上静默不启用 |
| 回调 | 默认始终在最前插入 `ProgressBar(log_interval)`；其余由调用方 / `build_callbacks` 提供 |
| 状态 | `history: list[dict]`、`current_epoch`、`global_step`、`stop_training`、`gather_stats`、`optimizer_stepped`（最近 batch 是否真正执行 `optimizer.step()`，供 EMA 按优化步更新，`BUG-034`）公开可读 |
| 梯度裁剪 | `gradient_clip_val`（范数裁剪 `clip_grad_norm_`）与 `gradient_clip_value`（值裁剪 `clip_grad_value_`）都是 **Trainer 编程参数**，`gradient_clip_value` 优先于 `gradient_clip_val`；训练入口只从配置 `training.gradient_clip_val` 传 `gradient_clip_val`，`training.gradient_clip_value` 不是配置键（`BUG-054`；编程式 `Trainer(gradient_clip_value=...)` 可用） |

#### C-TRAIN-05 `fit()` 生命周期与回调顺序

```text
fit(model)
  ├ set_seed(seed + rank)（seed 非 None 时）
  ├ check_task_model(task, model, train_dataset) / check_task_data(...)   # 早于包装
  ├ _wrap_model（to(device) → channels_last? → compile? → DDP?）
  ├ DDP 重建 DistributedSampler loader（train/val，drop_last=True）；val 每 rank 批数为 0 → RuntimeError
  ├ task.scheduler_context ← {epochs, steps_per_epoch=ceil(len(train_loader)/accum)}
  ├ task.configure_optimizers(model)            # one_cycle 用上下文推导 total_steps
  ├ resume_from 非空 → load_checkpoint(...)（含 v2 的 history/history_epochs 与 rng_state.per_rank 恢复）
  ├ callbacks.on_train_begin
  └ for epoch in range(current_epoch, max_epochs):
        _set_sampler_epoch(绝对 epoch)；_prepare_dataloader_for_epoch(epoch)  # seed 非空时派生 loader/worker 种子
        callbacks.on_epoch_begin
        run_epoch("train")   # 每个优化步后：optimizer_stepped=True；one_cycle 由 rank0 step + 广播
                             # 累积窗口内 micro-batch 的 optimizer_stepped=False（EMA 不更新）
        run_epoch("val")  → _evaluate:
             optimizer_stepped=False（验证不触发 EMA 更新）
             on_validation_begin → 逐 batch → on_validation_end → task.on_validation_epoch_end()（只调一次）
        epoch 级 scheduler（非 one_cycle）：
             rank0 step(monitor) 或 step()；monitor 键缺失 → warning + 跳过本 epoch；随后广播 LR/scheduler 状态
        history.append(epoch_logs)；rank0 写 metrics 日志（TB/JSONL）
        _sync_per_rank_rng_snapshot()            # 各 rank RNG 快照（必须在 on_epoch_end 前）
        callbacks.on_epoch_end(epoch, epoch_logs)  # checkpoint 等
        _broadcast_stop_training()               # rank0 早停结论广播
  callbacks.on_train_end                        # EMA 仅 rank0 写 ema_last.pt + barrier
  rank0 写 history.csv / best_metrics.csv
  return {"current_epoch","global_step","history"}
```

| 项 | 内容 |
|---|---|
| 返回 | 上述 dict；`history` 每行为同一次 epoch 的 `train_*` / `val_*` 展开后指标 |
| 指标更新 | 单进程直接 `task.update_metrics(preds,targets)`；DDP 先 all-gather（CPU 中转）再由 rank0 更新；**验证标量**在 `_evaluate` 末尾按样本数加权 all-gather 成全局值（`DR-TRAIN-13`） |
| epoch 级指标 | 只来自 `on_validation_epoch_end()`，以 `val_` 前缀并入；**不得**在 `fit` 里二次调用（会得到全 0） |
| 日志归属 | 仅 rank0 写盘；任务级 `val_*` 在 rank≠0 不完整（见 `DR-TRAIN-01`），但 `val_loss` 等**验证标量已是全局值** |
| scheduler | **epoch 级**调度器每个 epoch 末尾 step 一次；**step 级**（`one_cycle`，实例带 `step_on="batch"` 或 PyTorch `OneCycleLR`）在每个优化步后由 rank0 step 并广播，epoch 末不再 step（`BUG-035` fixed@d346e18；`DR-TRAIN-13`）；DDP 下仅 rank0 step，随后广播 LR 与可序列化 scheduler 状态 |
| 数据顺序与种子 | `seed` 非空时：每个 epoch 为 train/val 各建独立 `torch.Generator`，种子由 `(seed, 绝对 epoch, rank, tag)` 派生并挂到 loader 与 `RandomSampler`；worker 种子由 `torch.initial_seed()` 派生；`persistent_workers=True` 被禁用并告警（`BUG-033` fixed@d70d008）；`seed=None` 不承诺逐位复现 |
| compile 回退 | 构造期失败 → 告警降级普通模型；运行期**前向**失败由 `_CompiledFallbackModule.forward` 原地回退 eager 并重试；**首步 backward** 失败（非 DDP 且累积窗口尚无梯度）zero_grad 后回退重试；DDP 或累积窗口中途失败 → 切 eager 并抛带 hint 的 `RuntimeError` 中止本次训练（`BUG-035`；`TD-048`） |
| 约束 | 首个训练 batch 前执行一次 `check_batch_fields`；梯度累积分母取窗口实际长度（`DR-TRAIN-06`）；空 loader（`len(train_loader)==0`）当前无显式校验，会静默跑空 epoch（`BUG-070` open） |

#### C-TRAIN-06 `validate` / `predict`

| 方法 | 签名 | 契约 |
|---|---|---|
| `validate` | `validate(model, val_loader=None) -> dict[str, float]` | 走与训练中验证完全相同的 `_evaluate`；触发 `on_validation_begin/end`（EMA 换权重）；DDP 下返回全局指标；**不更新 EMA**（`_evaluate` 将 `optimizer_stepped=False`，且 EMA 仅 `mode=="train"` 更新）。**已知缺口**：DDP 下 `validate(raw_model)` 时 `trainer.model` 仍可能是包装模型，EMA 换入/恢复按 `trainer.model.state_dict()` 取键，包装前缀不匹配会静默不换入（`BUG-057` open） |
| `evaluate`（S1-T 新增） | `evaluate(model, val_loader=None, *, protocol=None) -> EvaluationReport` | 与 `validate` 共用 `_evaluate`；扩展任务返回 Evaluator 的完整报告（分母/覆盖/协议），内置任务由同一路径构造报告；训练中验证复用 `task.evaluation_protocol`。`validate` 的签名与字典返回不变（详见 `C-TRAIN-17`） |
| `predict` | `predict(model, batch) -> Any` | 单 batch 前向：`model.eval()` + `no_grad`，只返回 `model(batch["image"])`；**不含 decode** |

#### C-TRAIN-07 `save_checkpoint` / `load_checkpoint`

`save_checkpoint(path)`（仅 rank0，非 rank0 直接返回）写出完整 checkpoint：
`epoch`、`global_step`、`model_state_dict`（**未包装**键）、`optimizer_state_dict`、
`rng_state`、`scaler_state_dict`、`scheduler_state_dict`、`callbacks_state_dict`、
`task_state_dict`、**`history` / `history_epochs`**，以及元信息 `schema_version`（当前 **2**）/
`task_type` / `model_type` / `config_hash`。`history` 为该次训练累计的 epoch 日志行，
`history_epochs` 为逐行对应的**绝对 epoch**（`BUG-028` fixed@b4a046f）；带历史的 checkpoint
在 resume 后能把 `history.csv` 写成「前 + 后」全部行、`best_metrics.csv` 的 `best_epoch`
保持绝对 epoch。旧 v1 checkpoint（无 history 字段）仍可加载，恢复时视为空历史（历史行
从 `saved_epoch` 之后开始）。

`rng_state` 结构（`BUG-033` fixed@d70d008）：schema **仍为 v2**，仅扩展 `rng_state` 嵌套结构——
`{"format":"per_rank","world_size":N,"rank":0,"per_rank":{rank: state}, "random"/"numpy"/"torch"/"cuda"}`；
顶层扁平字段保留 rank0 状态以兼容旧读取器。`_select_rng_state` 读取时：新格式取
`per_rank[current_rank]`（缺本 rank 回退 rank0 并告警）；旧扁平格式所有 rank 复用该状态并告警；
`seed` 非空时每 epoch 的 loader/worker 种子另由 `(seed, 绝对 epoch, rank)` 派生（与 RNG 快照互补）。

`load_checkpoint(path, model, strict=True, allow_config_mismatch=False, trusted=True)`：

| 项 | 内容 |
|---|---|
| 安全开关 | 默认 `trusted=True`（完整训练状态含非张量对象，只能 pickle 反序列化）；`trusted=False` 时 `weights_only=True`，失败抛 `ValueError` 并提示 |
| 加载位置 | 一律先 `map_location="cpu"`（RNG 状态必须留 CPU），再由 `load_state_dict` 落到各自设备 |
| 结构校验 | 非 dict 或缺 `model_state_dict`/`epoch`/`global_step` → `ValueError`；`model_state_dict` 必须全为张量 |
| schema 版本 | 当前 `CHECKPOINT_SCHEMA_VERSION=2`；`schema_version` 高于当前支持版本 → `ValueError`；缺失（v1 之前旧格式）→ `DeprecationWarning` 后按当前结构加载；`history`/`history_epochs` 缺失视为空历史（`DR-TRAIN-10`） |
| 一致性 | `task_type` / `model_type` 不一致 → `ValueError`；`config_hash` 不一致且未显式放行 → `ValueError`（`DR-TRAIN-11`） |
| 恢复 | 模型/优化器/调度器/scaler/回调/任务/RNG/history；`current_epoch = saved_epoch + 1`；RNG 按当前 rank 从 `rng_state.per_rank` 恢复（旧扁平格式兼容，`BUG-033`） |
| 已知偏差 | 无（`BUG-028` fixed@b4a046f：v2 持久化 history，resume 不再覆盖历史、`best_epoch` 为绝对 epoch；`BUG-033` fixed@d70d008：按 rank 恢复 RNG，schema 仍 v2，旧扁平格式兼容） |

#### C-TRAIN-08 `gather_report()` 与 DDP 评估统计

`gather_report() -> {"calls","ms_total","ms_per_call","local_samples","ms_per_sample"}`；
`_evaluate` 在分布式下每条日志打印该统计。仅反映**评估 gather** 开销，不含训练通信。
**已知缺口**：DDP 验证 `all_gather` 仍整批搬运全分辨率预测/标签（大分辨率分割/实例任务内存峰值高，`BUG-064` open）。

### 2.3 Callback

#### C-TRAIN-09 `Callback` / `CallbackList`

| 钩子 | 签名 |
|---|---|
| `on_train_begin` / `on_train_end` | `(trainer)` |
| `on_epoch_begin` / `on_epoch_end` | `(trainer, epoch)` / `(trainer, epoch, logs)` |
| `on_validation_begin` / `on_validation_end` | `(trainer)` |
| `on_batch_begin` | `(trainer, batch_idx, mode, batch=None)`，`mode ∈ {"train","val"}` |
| `on_batch_end` | `(trainer, batch_idx, logs, mode, batch=None)` |
| `state_dict` / `load_state_dict` | 无状态默认 `{}` / no-op；有状态回调须重写以支持 resume |

`CallbackList(callbacks)` 按列表顺序批量转发；`state_dict` 以**类名**为键聚合，
`load_state_dict` 按类名分发（同类多个回调按顺序 zip）。`logging` 统一走 `trainer.logger`，
回调不得 `print`。

#### C-TRAIN-10 内置回调

| 回调 | 构造参数（默认） | 契约 |
|---|---|---|
| `ModelCheckpoint` | `save_dir="./checkpoints", monitor="val_loss", mode="min", save_best_only=True, save_last=True, filename=None, save_every_n_epochs=None, max_epoch_checkpoints=None` | `on_epoch_end` 比较 `monitor` 保存 `best.pt` / `last.pt` / `filename` 模板 / `epoch=N.pt`；构造期创建 `save_dir`；配置 `checkpoint.filename`/`save_every_n_epochs`/`max_epoch_checkpoints` 经 `build_callbacks` 全部接线（`BUG-050` fixed@880426a；默认 `None` 行为不变） |
| `EarlyStopping` | `monitor="val_loss", mode="min", patience=5, min_delta=0.0, restore_best_weights=True` | 仅 rank0 决策；未改善累计 `patience` → `trainer.stop_training=True`；`restore_best_weights` 恢复链：内存快照 → resume 后回退 `work_dir/checkpoints/best.pt`（都失败显式 warning）；恢复一律作用在**未包装**模型（剥离 `module.`/`_orig_mod.` 前缀并归一化 key，无匹配键明确报错）；rank0 `on_train_end` 把完整 state_dict 广播到其它 rank，保证各 rank 权重一致（`BUG-029` fixed@440e43a）；单进程行为不变 |
| `EMA` | `decay=0.999, swap_for_validation=True, decay_warmup_epochs=0, save_final=False` | 只为浮点参数/buffer 维护影子；`on_batch_end` **仅在 `trainer.optimizer_stepped` 为真时更新**（`BUG-034` fixed@efd57b7：`accum=1` 与旧实现数值一致、`accum>1` 窗口改变、更新次数==优化步数；`validate` 不更新）；验证前后换入/恢复；影子随模型张量设备重建（resume/外部搬设备后自愈）；`on_train_end` 在 `save_final` 时写 `work_dir/ema_last.pt`：**仅 rank0 写盘**（非 rank0 记录 info 跳过；无 `Trainer._is_rank0` 的替身按 `torch.distributed` 判定、单进程默认 True）、**原子写**（临时文件 + `os.replace`，失败保留旧产物）、**恒为 CPU float state_dict**、DDP 写后 barrier（`BUG-055` fixed@bd419ec）；DDP 下产物键仍带 `module.` 前缀（既有行为）；`shadow` 进 state_dict 以便 resume 保留。**已知缺口**：跨模式 resume 后影子可能停更、DDP `validate(raw_model)` 不换入 EMA（`BUG-057` open） |
| `ProgressBar` | `log_interval=50` | 经 `trainer.logger` 打印 epoch 头、batch 进度与 epoch 汇总 |
| `DistillCallback` | `teacher, temperature=4.0, feature_extractor=None` | 训练 batch 前 `no_grad` 计算 teacher 输出写入 `trainer.teacher_logits/teacher_features` |

配置驱动装配时早停 `patience` 的默认值为 `10`（类构造默认 `5`），以 `build_callbacks` 为准。

`build_callbacks(cfg, work_dir=None)` 的装配顺序：`ModelCheckpoint`（始终）→
`EarlyStopping`（`training.early_stopping.enabled`）→ `EMA`（`training.ema.enabled`）。
EMA 的配置键是 `training.ema`，**不是** `training.callbacks`（旧文档说法已作废，`BUG-054`）。

### 2.4 三级契约校验（`training.contract`）

#### C-TRAIN-11 `check_task_model` / `check_task_data` / `check_batch_fields`

| 函数 | 签名 | 检查 | 异常 |
|---|---|---|---|
| `check_task_model` | `(task, model, dataset=None) -> None` | 模型能力 ∩ `task.accepted_model_tasks` 为空 → 报错；`dataset` 给定时比较类别数：单任务整数、多任务 `{任务: 类别数}` 字典逐任务比对 | `TaskModelMismatchError` / `TaskDataMismatchError` |
| `check_task_data` | `(task, dataset) -> None` | 数据集有 `data_type` 时必须在 `task.accepted_data_types` 内（`DVXDataset.data_type` 由 v2 语义派生）；无该属性（`CustomDataset`/公开预设）直接放行 | `TaskDataMismatchError` |
| `check_batch_fields` | `(task, batch) -> None` | batch 必须是 dict 且含 `required_batch_fields`；只在**第一个训练 batch** 校验一次 | `TaskDataMismatchError` |

渐进式规则：任务未声明能力时跳过对应校验（不拿空集合比较）；`num_classes` 校验与能力
声明无关。校验时机在 `_wrap_model` 之前，失败时不留半初始化训练状态（`DR-TRAIN-14`）。

### 2.5 checkpoint 工具（`training.checkpoint`）

#### C-TRAIN-12 `load_backbone` / `strip_wrapper_prefixes`

| 项 | 内容 |
|---|---|
| `WRAPPER_PREFIXES` | `("module.", "_orig_mod.")`（DDP / `torch.compile` 键前缀） |
| `strip_wrapper_prefixes(state) -> dict` | 循环剥离前缀；返回新 dict |
| `load_backbone(model, path, prefix="backbone.", device="cpu", trusted=False) -> {"missing": list, "unexpected": list}` | 兼容完整 checkpoint（取 `model_state_dict`）与纯 state_dict；先剥包装前缀，再取 `prefix` 下的键；无匹配时**兜底**视为 backbone 自身 state_dict；`strict=False` 加载并 warning 缺失/多余键 |
| 安全 | 默认 `trusted=False` → `weights_only=True`；完整 checkpoint 需显式 `trusted=True` |
| 约束 | 外层完整训练状态加载入口是 `Trainer.load_checkpoint`，`checkpoint.py` 不提供 `load_checkpoint`；`tools/export.py` 自带同名 CLI 助手（不是库 API） |

### 2.6 优化器与调度器

#### C-TRAIN-13 `OPTIMIZERS` / `build_optimizer`

| 项 | 内容 |
|---|---|
| 注册名 | `adam` → `torch.optim.Adam`；`adamw` → `AdamW`；`sgd` → `SGD`；`rmsprop` → `RMSprop` |
| 签名 | `build_optimizer(cfg: dict, params: Iterable[Tensor]) -> Optimizer` |
| 配置约定 | 弹掉 `type`（默认 `adam`）；`lr` 默认 `1e-3`；其余键原样透传给优化器构造 |
| 约束 | Task 不得硬编码优化器；入口把 `training.learning_rate` / `training.weight_decay` 别名并入 `optimizer_cfg`（`DR-CFG-04`） |

#### C-TRAIN-14 `SCHEDULERS` / `build_scheduler`

| 项 | 内容 |
|---|---|
| 注册名（函数键 + 别名） | `cosine`/`cosine_annealing`；`reduce_on_plateau`/`plateau`；`step`；`multi_step`；`one_cycle`；`linear_warmup`/`warmup` |
| 签名 | `build_scheduler(cfg: dict, optimizer, *, epochs: int\|None = None, steps_per_epoch: int\|None = None) -> (scheduler, monitor)`；`is_step_level_scheduler(scheduler) -> bool`；常量 `PLATEAU_SCHEDULER_TYPES` / `STEP_LEVEL_SCHEDULER_TYPES` / `STEP_GRANULARITY_ATTR`（`dvisionix/training/optim/schedulers.py:34-68,150-320`） |
| 配置约定 | 弹掉 `type`（默认 `reduce_on_plateau`）与 `monitor`（默认 `None`）；其余键透传给工厂函数；`epochs`/`steps_per_epoch` 为仅关键字参数（供 `one_cycle` 推导总步数，旧位置调用兼容） |
| epoch 级 step 契约 | `Trainer` **每 epoch 调一次**：`monitor` 非空时 `scheduler.step(epoch_logs[monitor])`，指标缺失则 **warning 并跳过本 epoch**；`monitor` 为 `None` 时 `scheduler.step()` |
| step 粒度 | **epoch 级**（默认，cosine/step/multi_step/linear_warmup/plateau）：`Trainer` 每 epoch 末 step 一次。**step 级**（`one_cycle`）：`Trainer` 每个优化步后由 rank0 step + 广播，epoch 末不 step；实例带 `step_on="batch"` 标记（`is_step_level_scheduler` 识别 `step_on=="batch"` 或 PyTorch `OneCycleLR`）（`BUG-035` fixed@d346e18） |
| `one_cycle` 校验 | `total_steps` 显式配置，或 `epochs × steps_per_epoch` 推导（配置优先，缺失项由 `task.scheduler_context` 补齐：`epochs=num_epochs`、`steps_per_epoch=ceil(len(train_loader)/accumulate_grad_batches)`）；`total_steps` 与 `epochs`/`steps_per_epoch` 同时写 → `ConfigError`；都无法推导/非正整数 → `ConfigError`；`max_lr` 缺省取 optimizer 当前 lr（不再硬编码 `1e-2`），非正 `ConfigError`；PyTorch 参数非法包装为 `ConfigError`。resume 需保持同 `num_epochs` 或显式 `total_steps`（`TD-044`） |
| plateau monitor 校验 | plateau 族（`reduce_on_plateau`/`plateau`）缺 `monitor`/空串/非字符串 → **构建期** `ConfigError`（此前构造出 `ReduceLROnPlateau` 后在首个 epoch 末以 `TypeError` 崩）；非 plateau 忽略继承的 `monitor` 并返回 `None`（配置深合并会从 `base.yaml` 继承 `monitor`；此前会对 cosine 等误调 `step(metric)`）；已配 `monitor` 但 epoch 日志缺键 → `Trainer` 告警并跳过该 epoch 的 `step`（`BUG-035` fixed@d346e18；`DR-TRAIN-03`） |
| `linear_warmup` 校验 | 主调度器为 plateau 族或 `one_cycle`（step 级）→ 构建期 `ConfigError`（`SequentialLR` 无法转发 monitor / 粒度冲突）；`warmup_epochs` 必须为正整数 |
| 已知偏差 | `training.scheduler` 里写 `monitor` 只被 `build_scheduler` 消费，须与 `checkpoint.monitor` 语义对齐，否则 best/早停/plateau 各异（`DR-TRAIN-03`）；`training.scheduler`/`training.optimizer` 子键不在 schema 校验（见 `01-config.md`） |

### 2.7 工作目录与断点续训（`training.workdir`）

#### C-TRAIN-15 workdir API

| 函数 | 签名 | 契约 |
|---|---|---|
| `default_work_root()` | `-> str` | `DVISIONIX_WORK_DIR` 环境变量优先，否则 `~/dvisionix_runs`（代码库外，`DR-CFG-06`） |
| `distributed_rank_from_env()` | `-> int \| None` | 读 `RANK`/`WORLD_SIZE`；非 torchrun 或 `WORLD_SIZE<=1` → `None` |
| `resolve_work_dir(cfg, cli_work_dir=None, resume=None)` | `-> str` | 优先级 `--work-dir` > `cfg.work_dir` > 默认根；目录为 `<base>/<experiment_name>/<run_id>`；`run_id = <时间戳>-<config_hash>`，torchrun 下改为**确定性** `<config_hash>`（各 rank 一致）；`resume` 为 `auto`/`latest`（或 `True`）时返回最近含 `last.pt` 的 run，找不到抛 `FileNotFoundError` |
| `hash_config(cfg)` | `-> str` | 解析后配置 YAML 排序 dump 的 sha1 前 8 位；参与 workdir 与 resume 校验（`DR-CFG-05`） |
| `find_latest_run(experiment_dir)` | `-> str \| None` | 按目录 mtime 取含 `checkpoints/last.pt`（或任意层 `last.pt`）的最新 run |
| `find_checkpoint(work_dir, resume)` | `-> str \| None` | `None/False` → `None`；`True` → `"auto"`；`auto`/`latest` → `checkpoints/last.pt`（缺失则递归找 `last.pt`，仍无 → `None`）；其它字符串视为显式路径；非 str 且非 bool → `ValueError` |
| `dump_config(cfg, path)` | `-> None` | 写解析后配置（`config.resolved.yaml`），父目录自动创建 |

`--force` 语义：`tools/train.py --force` 忽略 `--resume`/顶层 `resume` 配置，新起 run（不删除旧目录）；既有 `build_trainer` 的 `training.resume_from` fallback 仍保留（内置原样；扩展按 `C-TRAIN-17` 纳入实际选中来源与来源门控，`--force` 不改变该既有默认）。

### 2.8 装配层

#### C-TRAIN-16 `build_callbacks` / `build_trainer`

`build_callbacks(cfg, work_dir=None) -> list[Callback]`：见 `C-TRAIN-10` 的装配顺序；
`work_dir` 给定时 `checkpoint.save_dir` 为相对路径则拼到 `work_dir` 下；`checkpoint.*`
全部 8 键（`save_dir`/`monitor`/`mode`/`save_best_only`/`save_last`/`filename`/`save_every_n_epochs`/`max_epoch_checkpoints`）已接线到 `ModelCheckpoint`（`BUG-050` fixed@880426a）。

`build_trainer(cfg, task, train_loader, val_loader, work_dir=None, resume_from=None,
devices=None, strategy=None, logger=None) -> Trainer`：从 `cfg.training` 读取
`device/num_epochs/gradient_clip_val/log_interval/amp/accumulate_grad_batches/seed/
resume_from/strategy/devices/find_unused_parameters/compile/channels_last/non_blocking`，
并写入 `config_hash=hash_config(cfg)`。`training.pretrained_backbone` 已进 `TRAINING_KEYS`
（兼容旧位置，迁移提示；`model.pretrained_backbone` 优先，`BUG-050` fixed@880426a）；
`training.callbacks`、`training.gradient_clip_value` 不是配置键，写了只告警不生效（`BUG-054`）；
`training.ema` 未知子键与 `task` 段仍未校验（`BUG-062`/`BUG-069` open）。

### 2.9 S1-T 显式扩展任务装配、共享训练与全量复评

> 适用：`dvisionix.extensions`（`C-REG-08`）与 `dvisionix.assembly` 的共享装配。设计决策/限制见 [ADR-0019](../decisions/0019-s1t-explicit-task-extensions.md)。`dvisionix.assembly` 与 `dvisionix.extensions` 不在根包重导出；公开导入路径分别为 `dvisionix.assembly`、`dvisionix.extensions`。

#### C-TRAIN-17 共享装配、扩展策略与独立评价

| 项 | 内容 |
|---|---|
| 公开签名 | `train_from_config(config, *, plugins=(), cfg_options=None, resume=None, work_dir=None, devices=None, strategy=None, force=False, config_path=None) -> dict`；`evaluate_from_config(config, checkpoint, *, plugins=(), cfg_options=None, split="val", trusted=False, work_dir=None, config_path=None) -> EvaluationReport`（`config` 可为路径、`Config` 或 mapping）；返回值含 `work_dir/resume_from/trainer/model/fit/extensions_path/plugin_sources`（train）与报告对象（evaluate，`to_dict()` 可序列化）。CLI `tools/train.py` / `tools/evaluate.py` 只做参数解析并转发这些入口 |
| 授权与顺序 | 显式 `plugins`/`--plugin` → 加载并识别 descriptor → 校验任务配置（schema、必填键、扩展 `config_validator`）→ 检查请求动作 → 运行前置条件（扩展 DDP/`supports_resume=false`）→ 解析 workdir/checkpoint 并核对 `extensions.json` → 构建数据/模型/任务（扩展 `build_dataset`；`evaluate` 只构建 `split`）→ 训练契约与实际 batch 校验 → 唯一 `Trainer`。配置/数据/checkpoint/`extensions.json` 不触发导入，不能自授权 |
| 策略 | `ClassPolicy` 取 `none/optional/required/per_task`：`none` 不设置/不注入 `num_classes`，跳过类别空间比较（不以 0 冒充无类别）；`required` 需要模型整型 `num_classes` 且与配置一致；`per_task` 需要模型 `{任务: 类别数}` 映射；`optional` 启用类别监督校验但配置可不写。`BatchPolicy.count(batch)` 必须返回正整数，扩展样本计数只用它；内置任务仍用旧 `_infer_batch_size`/旧 batch 错误。`SamplingPolicy` 在 DataLoader/优化器/调度器构建前装配（支持 `sampler_factory` **或** `batch_sampler_factory`、collate、shuffle/drop_last/seed；factory 接收 `(dataset, split, seed)`）；`Trainer` 单设备对扩展任务按绝对 epoch 调 sampler/batch_sampler `set_epoch`，内置单设备路径不新增调用，DDP 语义不变 |
| 动作能力 | 训练需 `training_step/validation_step/build_dataset`；独立 evaluate 需 `validation_step/build_dataset/make_evaluator`；缺少请求动作在数据/模型/checkpoint 之前抛 `ExtensionError`。`infer.py`/`export.py` 在配置与显式插件加载后先做共享任务授权/识别：未知/未授权 `task_type`（既非既有内置/别名，也未显式注册）在 checkpoint 存在性/读取与 `build_model` 之前抛 `ConfigError`；已授权扩展仍按原动作能力拒绝（缺 `predict`/`export` 报缺动作；即使声明了动作，S1-T CLI 仍报“通用扩展执行尚未提供”，不承诺任意扩展预测/导出）。内置/既有别名与无 `task_type` 默认由各工具原支持路径决定（见 `09-tools-cli.md` `C-TOOL-03/04`、`07-inference.md` `C-INF-11`、`08-export.md` `C-EXP-11`）；训练-only 扩展不受缺 predict/export 影响 |
| 训练步骤与评估器 | `training_step` 必须返回含 `loss` 的 mapping；`validation_step` 返回 mapping，扩展声明 `make_evaluator` 时须含 `records`。`Evaluator` 生命周期为 `reset(protocol) -> update(records) -> finalize() -> EvaluationReport`（训练中验证与独立复评共用）；报告 `sample_count` 必须等于实际遍历样本数（含末批），如提供 `sample_ids` 必须唯一且数量等于 `sample_count`，否则 `ExtensionError`。无 evaluator 的扩展仍可训练/验证（标量路径），不能调用独立 evaluate。`EvaluationReport` 字段以 `dvisionix/extensions.py` 为准（metrics/sample_count/sample_ids/coverage/protocol/metadata） |
| 独立复评 | `evaluate_from_config` 扩展只构建请求的 `split` 数据视图/loader（不构建 train view，不复制训练数据补验证）；数据/模型/来源/协议齐全后调用 `Trainer.evaluate(model, loader, protocol=...)`。默认 `torch.load(..., weights_only=True)`：纯模型 state_dict 可直接读；完整 Trainer checkpoint（含 optimizer/history/schema 等非张量训练状态）必须显式 `trusted=True`/`--trusted`，否则 `CheckpointError`；结构/缺失/不匹配同样 `CheckpointError`。内置任务也走同一新 evaluate 入口（`split=val` 或 DVX 显式 split；其 train loader 不用于评价），报告 `metadata.evaluator="builtin"` |
| 评价协议 | `EvaluationProtocol` 至少记录 `split`、`model_id`（模型类名+model cfg 哈希）、`preprocessing_id`（内置按配置解析的预处理；扩展按 `data.image_size/mean/std` 摘要，不等同插件真实预处理证明）、`data_fingerprint`（DVX 取 `fingerprints.data/splits`；插件可自报 `data_fingerprint`/`fingerprint`，否则 `unreported`）、`plugin_fingerprint`（插件入口来源清单哈希）、`protocol_id` 与 `extra.task_type`。评价报告与协议不参与 checkpoint schema/config_hash |
| 扩展来源与恢复 | 仅实际装入扩展 descriptor 的运行写 `work_dir/extensions.json`（`schema_version: 1`：任务声明/动作/策略/所需字段/标注/来源/版本/指纹；不写内置运行）；`extensions.json` 不是授权来源。**实际选中 resume 来源（task-23）**：显式 `resume`/`--resume` 参数 > 顶层配置 `resume`；二者都未解析出 checkpoint 时，扩展路径再按既有 `build_trainer` fallback 取 `training.resume_from`（`--force` 忽略前两者但既有 fallback 仍保留；内置 fallback 原样不变）。恢复先重新显式授权插件，对**所有实际选中的扩展来源**（显式/顶层/`training.resume_from`）按所选 checkpoint 原运行目录（向上最近的 `checkpoints` 目录的父目录，否则 checkpoint 父目录）比对记录，并在优化器/状态读取与数据模型构建前执行 `supports_resume` 与 sidecar 检查；缺失、schema/任务/插件来源/版本/文件指纹不匹配均抛 `ExtensionError`；`training.resume_from` 仅接受非空路径字符串/`os.PathLike`，空/空白/布尔/非字符串前置 `ConfigError`；实际选中路径显式传给 `build_trainer`，不允许隐式 fallback 绕过。不从目标 workdir 同名文件推断，不从 sidecar 导入插件。每次扩展 train（含 resume 到新 workdir）写新 sidecar；扩展 checkpoint 不可脱离原运行目录便携恢复。只有入口文件来源被跟踪，helper 模块/Python 副作用/环境不保证检测或回滚 |
| 不支持/边界 | 单设备扩展：任何 DDP 请求（`--devices`、`strategy=ddp`、分布式环境）在任何数据/模型/优化器构建前 `ExtensionError`；`supports_ddp`/`SamplingPolicy.supports_ddp` 当前不启用多卡，也不静默回退。不做扩展执行 infer/export、不做沙箱、不承诺任意生命周期动作、不新增第二 Trainer、不因扩展修改内置优化/回调/AMP/DDP/RNG/checkpoint schema/config_hash |
| 内置隔离 | 内置 path（四类任务+SimCLR、`TASKS`/`_TASK_MAPPING`、类别注入、旧 batch 错误、最优/最后 checkpoint、resume trusted、DDP/AMP/EMA、workdir）保持原语义；内置运行不写 `extensions.json`，内置 resume 不读 sidecar。`Trainer.validate` 签名/返回不变；`Trainer.evaluate` 是新增方法。`tools/train.py` 保留旧辅助符号名以兼容既有测试/调用（共享实现转发） |
| 实现位置 | `dvisionix/extensions.py`；`dvisionix/assembly.py`；`dvisionix/training/trainer.py`（受门控的扩展评估/批数/单设备扩展 sampler epoch）；`dvisionix/training/contract.py`（D/T 只读接缝与类策略门控）；`dvisionix/config/{config,schema}.py`（`allowed_task_types`）；`tools/{train,evaluate,infer,export}.py` |
| 检查方式 | `tests/test_training/test_s1t_extensions.py`、`test_s1t_pair_task.py`、`test_s1t_contract_bridge.py`、`test_s1t_resume_from_builtin.py`、`tests/test_tools/test_s1t_infer_export_authorization.py`；内置回归见 `tests/test_training`、`tests/test_config`、`tests/test_inference`、`tests/test_export`、`tests/test_e2e_configs.py`；仓外 AC-01 证据 `delivery-evidence/S1/T/implementation/ac01/`（CLI/Python 连续与中断恢复样本序列/权重/调度器、batch size 5/7 复评、拒绝矩阵）与 task-23 修复证据 `delivery-evidence/S1/T/repair/` |

## 3. 模块级规则

| 规则 | 说明 | 关联 DR |
|---|---|---|
| rank0 职责 | 写盘 / 早停决策 / epoch 末广播 / `ema_last.pt` 写盘（仅 rank0）/ step 级 scheduler step；非 rank0 只计算本地分片 | `DR-TRAIN-01` |
| 日志与指标前缀 | `train_` / `val_` 前缀；`on_validation_epoch_end` 只调一次；非标量展开为 `key_i` | `DR-TRAIN-02` |
| monitor 必须存在 | `monitor` 键不存在时 best/早停**静默不产出**（`DR-TRAIN-03`）；scheduler planner 缺 `monitor` 构建期 `ConfigError`、已配 `monitor` 但缺键时 warning + 跳过 step（`BUG-035` fixed@d346e18）；`LinearEvalTask` 默认指标已修（`BUG-036` fixed@5036eb9） | `DR-TRAIN-03` |
| 早停语义 | `patience` / `min_delta` / `restore_best_weights`（含 DDP/compile 恢复与 rank0 广播）见 C-TRAIN-10 | `DR-TRAIN-04` |
| EMA 语义 | 只浮点张量、**仅优化步更新**（`optimizer_stepped`；`accum=1` 不变、`accum>1` 窗口改变、验证不更新）、验证期换入/恢复、resume 保留影子、`save_final` 仅 rank0 原子写 CPU float `ema_last.pt`（DDP barrier；产物键含 `module.` 前缀） | `DR-TRAIN-05`、`DR-ART-06` |
| 梯度累积 | 分母=当前窗口实际 micro-batch 数（不是固定 accum） | `DR-TRAIN-06` |
| DDP 数据 | `DistributedSampler(drop_last=True)` + DataLoader `drop_last=True`（不复制样本、每 epoch 丢尾样本；val 指标基于覆盖子集）、val 空 raise、`set_epoch` 用绝对 epoch、sampler seed 取 `training.seed` | `DR-TRAIN-07` |
| seed/RNG 策略 | 入口 `set_seed(seed)`；`Trainer.fit` 再 `set_seed(seed+rank)`；`seed` 非空时 loader/RandomSampler generator 由 `(seed, 绝对 epoch, rank)` 派生、worker 种子由 `torch.initial_seed()` 派生、`persistent_workers` 禁用告警；checkpoint `rng_state.per_rank` 按 rank 存/取（旧扁平格式兼容） | `DR-TRAIN-08` |
| workdir 优先级与命名 | 见 C-TRAIN-15 | `DR-TRAIN-09` |
| checkpoint schema | 版本递增（当前 v2，新增 `history`/`history_epochs`；`rng_state` 嵌套 `per_rank` 仍 v2）、旧/高版本处理 | `DR-TRAIN-10` |
| resume 一致性 | config_hash / task_type / model_type 校验 | `DR-TRAIN-11` |
| history / best_epoch | checkpoint v2 持久化 `history`/`history_epochs`；resume 后 `history.csv` 合并（前+后）而非覆盖，`best_metrics.csv` 的 `best_epoch` 为**绝对 epoch**（`BUG-028` fixed@b4a046f） | `DR-TRAIN-10`、`DR-ART-02/03` |
| 包装前缀 | `module.` / `_orig_mod.` 剥离与补回 | `DR-TRAIN-12` |
| DDP 标量语义 | 验证标量 loss 按**样本数加权** all-gather 成全局值、各 rank 一致；scheduler 仅 rank0 step 并广播 LR/状态（step 级 `one_cycle` 每优化步同理）；`train_*` epoch 标量仍为各 rank 本地分片（遗留 `TD-034`）；DDP val gather 整批全分辨率预测的内存峰值待优化（`BUG-064` open） | `DR-TRAIN-13` |
| 契约校验时机 | `fit` 开始、包装前；首个 batch 字段校验一次；DDP loader 重建提前到 `configure_optimizers` 前（`task.scheduler_context`） | `DR-TRAIN-14` |
| 扩展任务路径（S1-T） | 仅显式插件 descriptor 启用扩展策略；无类别策略不比较类别空间，类别/数据语义/批次字段按声明校验；扩展评价走 Evaluator 全生命周期与全量计数；扩展 DDP/未支持恢复/缺动作在构建或状态读取前拒绝；内置运行不写 sidecar | `C-TRAIN-17`、`DR-TRAIN-15`、`ADR-0019` |
| S1-R 内置 retrieval（R1/R2） | `task_type: retrieval` 为内置受信描述符（惰性工厂、外部不可占名），复用同一装配/Trainer/Evaluator；R1 监督 CE 与默认路径保持；R2 可选 `identity_batch` P×K 训练批（批数构造期固定、尾项显式报告、绝对 epoch/恢复一致、batch_size 仅控制 eval）与 `supervised`/`metric`/`joint`（`metric` 可 headless，batch-hard `1-cos`，joint 单次编码一次 head，无有效锚点拒绝、不降级 CE；训练 ignore 仅在协议启用时生效）；val 派生 `all-val-leave-self-out/v1`，test 固定 v2 Query/Gallery，不把 test 当 val；evaluator 报告检索/验证/ReID 三套指标与独立校准阈值（仅 test 应用）；内置 retrieval 不写/不读 `extensions.json`；不提供自动训练内导出 | `C-RET-02/03/04/07`、`ADR-0020` |
| 空 loader | `len(train_loader)==0` 当前静默跑空 epoch（不报错、不产出有效 history）；`val_loader` 空在 DDP 下会 `RuntimeError`，单进程无显式校验（`BUG-070` open） | `BUG-070` |
| metrics / loss 配置形态 | 训练入口 `build_task_cfg` 先校验形态再注入任务：`metrics` 支持 list / 单 dict / `{指标名: 参数}` 映射 / 注册名字符串，`loss` 支持单 dict / 字符串 / list 多损失（按 `weight` 加权）；显式配置覆盖任务默认值；非法形态抛 `ConfigError`（`BUG-030` fixed@94fd235）；空 `metrics` list 表示不启用指标、空 `loss` list 报错 | `C-CFG-06`、`C-TRAIN-01` |

## 4. 错误、降级与可选依赖

- 领域异常：契约校验抛 `TaskModelMismatchError` / `TaskDataMismatchError`；checkpoint 元信息
  与结构错误当前抛 `ValueError`（训练侧仍未用 `CheckpointError`；`CheckpointError` 已在
  推理 `from_checkpoint` 与 `tools/export.py` 使用，`BUG-053` 部分收敛）；调度器/多标签指标/
  归一化配置错误抛 `ConfigError`。
- DDP 启动：`strategy="ddp"` 且未初始化进程组 → `RuntimeError`（提示用 torchrun 或手动
  `init_process_group`，CPU gloo 亦受支持）；val 每 rank 批数为 0 → `RuntimeError`。
- 降级：`torch.compile` 构造期失败 → 告警并降级普通模型；运行期前向/首步 backward 失败
  → 回退 eager（DDP/累积窗口中段失败切 eager 并抛 `RuntimeError` 中止本次训练）；
  `channels_last` 失败 → 告警忽略；AMP 在非 CUDA 设备静默不启用；TensorBoard 缺失由
  logger 内部降级（见 `docs/domain/artifact-contract.md`）。
- 已修复（v2.0.2 P0 批次 `ADR-0012`）：`BUG-001`…`BUG-004`（DDP 验证 decode / 验证标量全局 / scheduler rank0 step / EMA 设备续训）不再列为待修。
- 已修复（v2.0.2/v2.1 P1 批次 `ADR-0013`）：`BUG-028`（checkpoint v2 持久化 history，resume 后 history 合并、`best_epoch` 绝对 epoch）、`BUG-029`（EarlyStopping 在 DDP/compile 下剥包装恢复 + rank0 广播）、`BUG-030`（`metrics`/`loss` 的 list/dict 配置形态，见 `C-CFG-06`）、`BUG-036`（`LinearEvalTask` 默认指标与 `val_accuracy` 对齐）、`BUG-054`（配置键口径：`training.callbacks` / `training.gradient_clip_value` 不是配置键；值裁剪只是 `Trainer` 编程参数）不再列为待修。
- 已修复（v2.1 P2 批次，已随 v2.0.3 本地发布）：`BUG-032`（DDP sampler `drop_last=True`：不复制样本、每 epoch 丢尾、val 覆盖子集加权）、`BUG-033`（RNG 按 rank 保存/恢复 + `(seed, epoch, rank)` 派生数据/worker 种子）、`BUG-034`（EMA 仅优化步更新）、`BUG-035`（`one_cycle` step 级 / plateau monitor 构建期校验 / 非 plateau 忽略继承 monitor / `linear_warmup` 校验 / compile 运行期回退）、`BUG-050`（`checkpoint.*` 接线 / `training.pretrained_backbone` 兼容迁移）、`BUG-055`（`ema_last.pt` 仅 rank0 原子写盘 + barrier）不再列为待修；`BUG-031`（DDP 合成数据仅 rank0 生成 PNG）属入口行为，见 `09-tools-cli.md`。
- 已知偏差（本文件相关，仍 open，P1/P2 暂缓）：`BUG-056`（`LinearEvalTask` 在 DDP/compile 包装模型下访问 `model.backbone` 崩）、`BUG-057`（EMA 跨模式 resume 后影子停更 / DDP `validate(raw_model)` 不换入 EMA）、`BUG-064`（DDP 验证 `all_gather` 整批全分辨率预测的内存峰值）、`BUG-070`（空 loader 静默）；配置侧 `BUG-062`/`BUG-069` 见 `01-config.md`。`DR-TRAIN-13` 的 `train_*` 分片遗留见 `TD-034`；`one_cycle` resume 限制见 `TD-044`；compile 回退覆盖范围见 `TD-048`。

## 5. 兼容性

- checkpoint schema 版本 `CHECKPOINT_SCHEMA_VERSION`：字段结构变化必须递增，旧文件被明确
  拒绝或以 `DeprecationWarning` 兼容（`DR-TRAIN-10`）；`model_state_dict` 统一存未包装键，
  跨 DDP / compile 模式续训由 `load_checkpoint` 自动对齐（`DR-TRAIN-12`）。
- 完整 checkpoint 含非张量状态：推理/导出 CLI 必须 `--trusted`，库内 `Trainer.load_checkpoint`
  默认 `trusted=True`、`load_backbone` 默认 `False`（安全默认）。
- v1.1.x 语义修复（`val_` 前缀、指标只算一次、梯度累积分母、history 不重复写）会改变
  训练曲线与历史可比性（ADR-0009）；改动 `Trainer` / `BaseTask` 公开签名须走 ADR + CHANGELOG。
- v2.0.2 正确性批次（`ADR-0012`）：DDP 验证标量改为全局按样本加权、scheduler 改为
  rank0 step + 广播（历史多卡曲线/早停口径不可比）；EMA 影子随模型设备、`ema_last.pt`
  恒 CPU float。单卡数值不变。
- v2.1 P1 批次（`ADR-0013`）：checkpoint **schema v2**（新增 `history`/`history_epochs`）——
  外部工具/旧加载器需按 `schema_version` 升级；v1 旧 checkpoint 可读但历史置空。resume 后
  `history.csv` 合并、`best_metrics.csv` 的 `best_epoch` 变为绝对 epoch（历史产物口径变化）；
  `metrics`/`loss` 的 list/单 dict/映射写法现在可用（此前 `BUG-030` 会崩溃），`metrics`
  空 list 显式关闭指标、`loss` 空 list 报错；`LinearEvalTask` 默认产出分类指标预设。
  行为变更已随 v2.0.2 发布并写入 `CHANGELOG`。
- v2.1 P2 批次（`BUG-031`~`035`/`055`/`027` 等 fixed，已随 v2.0.3 本地发布；**历史多卡/累积/调度曲线不可比**）：
  DDP 非整除数据集每 epoch 丢尾样本（`N % world_size`），val 指标基于保留子集并按实际覆盖样本数加权（`BUG-032`）；
  `seed` 非空时数据顺序/worker 增广由 `(seed, 绝对 epoch, rank)` 派生（旧 seeded 轨迹不再逐位复现），
  DDP shuffle seed 改用 `training.seed`，`persistent_workers` 被禁用并告警，`rng_state` 增
  `per_rank` 嵌套但 schema **仍 v2**（旧扁平格式兼容读取）（`BUG-033`）；EMA 仅在优化步更新
  （`accum>1` 窗口改变、`accum=1` 与旧数值一致）（`BUG-034`）；`one_cycle` 改 step 级、
  `total_steps`/`max_lr` 规则变化、plateau 缺 monitor 构建期 `ConfigError`、非 plateau 忽略继承
  monitor、compile 运行期前向/首步失败原地回退 eager（`BUG-035`）；`ema_last.pt` 仅 rank0
  原子写盘、DDP barrier（`BUG-055`）。以上已随 v2.0.3 本地发布；`CHANGELOG`/ADR 已补写。
- `build_trainer` 新增配置键必须同时进 `config/schema.py` 白名单，否则触发「未知键」告警
  （`BUG-050` 即此类问题）；配置只能触达 `training.gradient_clip_val`（范数裁剪），值裁剪
  `gradient_clip_value` 仅是 `Trainer` 编程参数（`BUG-054`）。
- S1-T（已随 v2.0.3 本地发布）：新增 `Trainer.evaluate` 与 `dvisionix.assembly`/`dvisionix.extensions`；唯一 `Trainer`、`Trainer.validate` 签名/返回、内置任务路径、checkpoint schema v2/config_hash/内置 resume trusted 默认保持不变。扩展任务只支持单设备，当前不执行扩展 infer/export；`extensions.json` 仅来源记录、不是授权来源，扩展 checkpoint 不可脱离原运行目录便携恢复。task-23 修复后，扩展实际选中的 resume 来源（含 `training.resume_from` fallback）统一执行 `supports_resume` + 原运行目录 sidecar 检查；`--force`/内置 `build_trainer` fallback 的既有默认未改。详见 `C-TRAIN-17`、`ADR-0019`。

## 6. 与 inventory 的一致性

- `TASKS` 注册表为**单键**（类名）注册；注册实现与 task 映射以 inventory 为准。
- `dvisionix.assembly` / `dvisionix.extensions` 为 S1-T 新增模块，**不在** `dvisionix` 根包 `__all__`；读取 inventory 时按模块路径识别，不期待注册表新增键。`Trainer.validate` 保持原签名，新增 `Trainer.evaluate`。
- `OPTIMIZERS` / `SCHEDULERS` 不在 `dvisionix` 根包导出，经 `dvisionix.training` 导出
  （`OPTIMIZERS`/`build_optimizer`/`SCHEDULERS`/`build_scheduler`）。
- 回调不经注册表构建，而是 `build_callbacks` 硬编码装配；新增回调需同时更新
  `callbacks/__init__.py`、`build_callbacks`（若配置驱动）与本节。
- `SCHEDULERS` 模块新增公开符号：`is_step_level_scheduler`、`PLATEAU_SCHEDULER_TYPES`、
  `STEP_LEVEL_SCHEDULER_TYPES`、`STEP_GRANULARITY_ATTR`（`dvisionix/training/optim/schedulers.py`）；
  它们**未**经 `dvisionix.training` 顶层 `__all__` 再导出（顶层仍只导出 `SCHEDULERS`/`build_scheduler`）。
  `build_scheduler` 新增仅关键字参数 `epochs`/`steps_per_epoch`，旧位置调用保持兼容。
- 未覆盖：`training.evaluation` 的 `evaluate_detection` / `evaluate_mask_ap` /
  `evaluate_panoptic` / `panoptic_decode` 是指标消费封装，契约见 `06-metrics.md`。
