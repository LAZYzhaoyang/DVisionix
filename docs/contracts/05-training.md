# 训练 API 契约（training）

> 状态: 草稿
> 受众: agent / 维护者
> 更新触发: 修改 `dvisionix/training/` 的公开类 / 方法签名 / 回调钩子 / checkpoint 结构 / 优化器与调度器注册名 / workdir 规则时**必须**同步
> 相关: `docs/contracts/00-conventions.md`、`docs/contracts/04-models.md`、`docs/domain/training-semantics.md`、`docs/domain/artifact-contract.md`、`ADR-0012`、`ADR-0013`、`BUG-028`、`BUG-029`、`BUG-030`、`BUG-035`、`BUG-036`、`BUG-050`、`BUG-054`、`BUG-055`、`docs/todo/status.md`

本文件是 `dvisionix/training/` 的公开 API 契约与训练语义索引。训练产物格式、`history.csv`
列语义与 `val_` 前缀等**产物级**规则由 `docs/domain/artifact-contract.md`（`DR-ART-*`）定义；
本文件只规定 API 与调用顺序。

## 1. 范围与稳定性

- 覆盖的公开对象：`BaseTask` 与内置任务契约；`Trainer`；`Callback` / `CallbackList`；
  内置回调（`ModelCheckpoint` / `EarlyStopping` / `EMA` / `ProgressBar` / `DistillCallback`）；
  `training.contract` 的校验函数；`checkpoint.load_backbone` /
  `strip_wrapper_prefixes`；`OPTIMIZERS` / `SCHEDULERS` 与 `build_*`；`workdir` 工具；
  `build_task` / `build_trainer` / `build_callbacks`。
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
| 实例属性 | `non_blocking: bool = False`（由 `Trainer.fit` 按配置写入）；`metrics` 可能为 `None` |
| 约束 | 未声明 `accepted_model_tasks` / `accepted_data_types` 的任务会被渐进式契约**跳过**对应校验（`DR-TRAIN-14`）；`required_batch_fields` 必须覆盖 `training_step` 真正读取的键 |

#### C-TRAIN-02 任务钩子

| 方法 | 签名 | 契约 |
|---|---|---|
| `build_transforms` | `@classmethod build_transforms(cls, train: bool, image_size: int)` | 返回该任务的预设 `TransformPipeline`；默认返回 `None`；`tools/train.py` 收到 `None` 抛 `ConfigError` |
| `to_device` | `to_device(value, device)` | 递归搬运，遵循 `self.non_blocking` |
| `reset_metrics` | `reset_metrics() -> None` | 重置 `self.metrics`（`None` 时 no-op） |
| `update_metrics` | `update_metrics(preds, targets) -> None` | 默认把 `(preds, targets)` 广播给 `MetricCollection.update`；检测/多任务/掩码任务可覆盖 |
| `on_validation_epoch_end` | `on_validation_epoch_end() -> dict[str, float]` | compute 并 reset 指标；`Trainer` 对每个验证 epoch **只调用一次**（`DR-TRAIN-02`） |
| `configure_optimizers` | `configure_optimizers(model) -> dict` | 返回 `{"optimizer","lr_scheduler","monitor"}`；`Trainer` 兼容 `(optimizer, scheduler)` 二元组与仅 optimizer 两形态 |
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
| `DetectionTask` | `detection` | `("detection",)` | `("detection",)` | `("image","boxes","labels")` |
| `SegmentationTask` | `segmentation` | `("segmentation",)` | `("segmentation",)` | `("image","mask")` |
| `MaskFormerTask` | `segmentation` | `("segmentation",)` | `("segmentation","instance_segmentation","panoptic_segmentation")` | `("image","mask")` |
| `SimCLRTask` | `simclr` | `("classification",)` | `("simclr",)` | `("image1","image2")` |
| `LinearEvalTask` | `linear_eval` | `("classification",)` | `("classification",)` | `("image","label")` |
| `MultiTaskClassificationTask` | `multi_task_classification` | `("multi_task_classification",)` | `("multi_task_classification",)` | `("image","label","task")` |

`LinearEvalTask` 未显式配置 `metrics` 时**默认使用 classification 预设**（accuracy/precision/
recall/f1；`BUG-036` fixed@5036eb9），因此官方 `linear_eval` 配置的 `checkpoint.monitor:
val_accuracy` 能产出 `best.pt`/`best_metrics.csv`；显式 `metrics`（含空 list）优先，不覆盖
调用方意图。

任务名到类的映射由 `tools/train.py` 的 `_TASK_MAPPING` 给出，必须与
`schema.TASK_TYPES` 的键集合完全一致（测试守护）。`build_task(cfg)` 按 `TASKS` 注册表构建
（单键注册，名称即类名）。

### 2.2 Trainer

#### C-TRAIN-04 `Trainer.__init__`

| 项 | 内容 |
|---|---|
| 签名 | `Trainer(task, train_loader, val_loader=None, callbacks=None, work_dir=None, device="auto", max_epochs=10, gradient_clip_val=None, gradient_clip_value=None, log_interval=50, amp=False, accumulate_grad_batches=1, seed=None, resume_from=None, strategy="auto", devices=None, find_unused_parameters=False, compile=False, channels_last=False, logger=None, config_hash=None, non_blocking=False)` |
| 设备解析 | `device="auto"` → `utils.get_device`（CUDA→MPS→CPU）；`strategy` 自动判 DDP：进程组已初始化且 `world_size>1`，或环境含 `RANK`/`WORLD_SIZE>1`；显式 `strategy="ddp"` 但未初始化进程组 → `RuntimeError` |
| 分布式 | DDP 后端按实际设备选 `nccl`（CUDA）或 `gloo`（CPU）；CUDA DDP 按 `devices[LOCAL_RANK]` 绑卡；train/val loader 重建为 `DistributedSampler`（`drop_last=True`） |
| AMP | 仅 `amp=True` 且设备为 CUDA 时创建 `GradScaler` 并启用 autocast；CPU/MPS 上静默不启用 |
| 回调 | 默认始终在最前插入 `ProgressBar(log_interval)`；其余由调用方 / `build_callbacks` 提供 |
| 状态 | `history: list[dict]`、`current_epoch`、`global_step`、`stop_training`、`gather_stats` 公开可读 |
| 梯度裁剪 | `gradient_clip_val`（范数裁剪 `clip_grad_norm_`）与 `gradient_clip_value`（值裁剪 `clip_grad_value_`）都是 **Trainer 编程参数**，`gradient_clip_value` 优先于 `gradient_clip_val`；训练入口只从配置 `training.gradient_clip_val` 传 `gradient_clip_val`，`training.gradient_clip_value` 不是配置键（`BUG-054`；编程式 `Trainer(gradient_clip_value=...)` 可用） |

#### C-TRAIN-05 `fit()` 生命周期与回调顺序

```text
fit(model)
  ├ set_seed(seed + rank)（seed 非 None 时）
  ├ check_task_model(task, model, train_dataset) / check_task_data(...)   # 早于包装
  ├ _wrap_model（to(device) → channels_last? → compile? → DDP?）
  ├ task.configure_optimizers(model)
  ├ resume_from 非空 → load_checkpoint(...)（含 v2 的 history/history_epochs 恢复）
  ├ 重建 DistributedSampler loader（DDP）；val 每 rank 批数为 0 → RuntimeError
  ├ callbacks.on_train_begin
  └ for epoch in range(current_epoch, max_epochs):
        callbacks.on_epoch_begin
        run_epoch("train")                       # on_batch_begin(mode="train") / on_batch_end
        run_epoch("val")  → _evaluate:
             on_validation_begin → 逐 batch（on_batch_begin(mode="val") / on_batch_end）
             → on_validation_end → task.on_validation_epoch_end()（只调一次）
        scheduler.step(monitor) 或 scheduler.step()   # DDP 下仅 rank0 step，随后广播 LR/scheduler 状态
        history.append(epoch_logs)
        rank0 写 metrics 日志（TB/JSONL）
        callbacks.on_epoch_end(epoch, epoch_logs)
        _broadcast_stop_training()               # rank0 早停结论广播
  callbacks.on_train_end
  rank0 写 history.csv / best_metrics.csv
  return {"current_epoch","global_step","history"}
```

| 项 | 内容 |
|---|---|
| 返回 | 上述 dict；`history` 每行为同一次 epoch 的 `train_*` / `val_*` 展开后指标 |
| 指标更新 | 单进程直接 `task.update_metrics(preds,targets)`；DDP 先 all-gather（CPU 中转）再由 rank0 更新；**验证标量**在 `_evaluate` 末尾按样本数加权 all-gather 成全局值（`DR-TRAIN-13`） |
| epoch 级指标 | 只来自 `on_validation_epoch_end()`，以 `val_` 前缀并入；**不得**在 `fit` 里二次调用（会得到全 0） |
| 日志归属 | 仅 rank0 写盘；任务级 `val_*` 在 rank≠0 不完整（见 `DR-TRAIN-01`），但 `val_loss` 等**验证标量已是全局值** |
| scheduler | 每个 epoch 末尾 step 一次；DDP 下只有 rank0 执行 `step(monitor)`/`step()`，之后把各 param group 的 LR 与可序列化 scheduler 状态广播给其它 rank（`DR-TRAIN-13`） |
| 约束 | 首个训练 batch 前执行一次 `check_batch_fields`；梯度累积分母取窗口实际长度（`DR-TRAIN-06`） |

#### C-TRAIN-06 `validate` / `predict`

| 方法 | 签名 | 契约 |
|---|---|---|
| `validate` | `validate(model, val_loader=None) -> dict[str, float]` | 走与训练中验证完全相同的 `_evaluate`；触发 `on_validation_begin/end`（EMA 换权重）；DDP 下返回全局指标 |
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

`load_checkpoint(path, model, strict=True, allow_config_mismatch=False, trusted=True)`：

| 项 | 内容 |
|---|---|
| 安全开关 | 默认 `trusted=True`（完整训练状态含非张量对象，只能 pickle 反序列化）；`trusted=False` 时 `weights_only=True`，失败抛 `ValueError` 并提示 |
| 加载位置 | 一律先 `map_location="cpu"`（RNG 状态必须留 CPU），再由 `load_state_dict` 落到各自设备 |
| 结构校验 | 非 dict 或缺 `model_state_dict`/`epoch`/`global_step` → `ValueError`；`model_state_dict` 必须全为张量 |
| schema 版本 | 当前 `CHECKPOINT_SCHEMA_VERSION=2`；`schema_version` 高于当前支持版本 → `ValueError`；缺失（v1 之前旧格式）→ `DeprecationWarning` 后按当前结构加载；`history`/`history_epochs` 缺失视为空历史（`DR-TRAIN-10`） |
| 一致性 | `task_type` / `model_type` 不一致 → `ValueError`；`config_hash` 不一致且未显式放行 → `ValueError`（`DR-TRAIN-11`） |
| 恢复 | 模型/优化器/调度器/scaler/回调/任务/RNG/history；`current_epoch = saved_epoch + 1` |
| 已知偏差 | 无（`BUG-028` fixed@b4a046f：v2 持久化 history，resume 不再覆盖历史、`best_epoch` 为绝对 epoch） |

#### C-TRAIN-08 `gather_report()` 与 DDP 评估统计

`gather_report() -> {"calls","ms_total","ms_per_call","local_samples","ms_per_sample"}`；
`_evaluate` 在分布式下每条日志打印该统计。仅反映**评估 gather** 开销，不含训练通信。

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
| `ModelCheckpoint` | `save_dir="./checkpoints", monitor="val_loss", mode="min", save_best_only=True, save_last=True, filename=None, save_every_n_epochs=None, max_epoch_checkpoints=None` | `on_epoch_end` 比较 `monitor` 保存 `best.pt` / `last.pt` / `filename` 模板 / `epoch=N.pt`；构造期创建 `save_dir` |
| `EarlyStopping` | `monitor="val_loss", mode="min", patience=5, min_delta=0.0, restore_best_weights=True` | 仅 rank0 决策；未改善累计 `patience` → `trainer.stop_training=True`；`restore_best_weights` 恢复链：内存快照 → resume 后回退 `work_dir/checkpoints/best.pt`（都失败显式 warning）；恢复一律作用在**未包装**模型（剥离 `module.`/`_orig_mod.` 前缀并归一化 key，无匹配键明确报错）；rank0 `on_train_end` 把完整 state_dict 广播到其它 rank，保证各 rank 权重一致（`BUG-029` fixed@440e43a）；单进程行为不变 |
| `EMA` | `decay=0.999, swap_for_validation=True, decay_warmup_epochs=0, save_final=False` | 只为浮点参数/buffer 维护影子；`on_batch_end` 更新；验证前后换入/恢复；影子随模型张量设备重建（resume/外部搬设备后自愈）；`on_train_end` 在 `save_final` 时写 `work_dir/ema_last.pt`（**恒为 CPU float state_dict**）；`shadow` 进 state_dict 以便 resume 保留 |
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
| `check_task_data` | `(task, dataset) -> None` | 数据集有 `data_type` 时必须在 `task.accepted_data_types` 内；无该属性（`CustomDataset`/公开预设）直接放行 | `TaskDataMismatchError` |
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
| 签名 | `build_scheduler(cfg: dict, optimizer) -> (scheduler, monitor)` |
| 配置约定 | 弹掉 `type`（默认 `reduce_on_plateau`）与 `monitor`（默认 `None`）；其余键透传给工厂函数 |
| epoch 级 step 契约 | `Trainer` **每 epoch 调一次**：`monitor` 非空时 `scheduler.step(epoch_logs[monitor])`，指标缺失则跳过；否则 `scheduler.step()` |
| 已知偏差 | `one_cycle` 内部按 **per-batch** `total_steps` 语义构造，但 Trainer 只在 epoch 末 step → 语义不匹配；`linear_warmup` 不支持 plateau 主调度器；monitor 缺失静默不 step → `BUG-035` |
| 已知偏差 | `training.scheduler` 里写 `monitor` 只被 `build_scheduler` 消费，须与 `checkpoint.monitor` 语义对齐，否则 best/早停/plateau 各异（`DR-TRAIN-03`） |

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

`--force` 语义：`tools/train.py --force` 忽略 resume 配置，新起 run（不删除旧目录）。

### 2.8 装配层

#### C-TRAIN-16 `build_callbacks` / `build_trainer`

`build_callbacks(cfg, work_dir=None) -> list[Callback]`：见 `C-TRAIN-10` 的装配顺序；
`work_dir` 给定时 `checkpoint.save_dir` 为相对路径则拼到 `work_dir` 下。

`build_trainer(cfg, task, train_loader, val_loader, work_dir=None, resume_from=None,
devices=None, strategy=None, logger=None) -> Trainer`：从 `cfg.training` 读取
`device/num_epochs/gradient_clip_val/log_interval/amp/accumulate_grad_batches/seed/
resume_from/strategy/devices/find_unused_parameters/compile/channels_last/non_blocking`，
并写入 `config_hash=hash_config(cfg)`。配置键与 `schema.TRAINING_KEYS` 的差集（如
`training.pretrained_backbone` 被入口读取却不在白名单）→ `BUG-050`（键未接线）/`BUG-054`
（`training.callbacks`、`training.gradient_clip_value` 不是配置键，写了只告警不生效）。

## 3. 模块级规则

| 规则 | 说明 | 关联 DR |
|---|---|---|
| rank0 职责 | 写盘 / 早停决策 / epoch 末广播；非 rank0 只计算本地分片 | `DR-TRAIN-01` |
| 日志与指标前缀 | `train_` / `val_` 前缀；`on_validation_epoch_end` 只调一次；非标量展开为 `key_i` | `DR-TRAIN-02` |
| monitor 必须存在 | `monitor` 键不存在时 best/早停/plateau **静默失效**；不报错（`DR-TRAIN-03`，当前仍未自动校验；`LinearEvalTask` 默认指标已修 `BUG-036`） | `DR-TRAIN-03` |
| 早停语义 | `patience` / `min_delta` / `restore_best_weights`（含 DDP/compile 恢复与 rank0 广播）见 C-TRAIN-10 | `DR-TRAIN-04` |
| EMA 语义 | 只浮点张量、验证期换入/恢复、resume 保留影子、`save_final` 导出 | `DR-TRAIN-05` |
| 梯度累积 | 分母=当前窗口实际 micro-batch 数（不是固定 accum） | `DR-TRAIN-06` |
| DDP 数据 | sampler/drop_last/val 空 raise/`set_epoch` | `DR-TRAIN-07` |
| seed 策略 | 入口 `set_seed(seed)`；`Trainer.fit` 再 `set_seed(seed+rank)`；各 rank 模型初始化一致、数据顺序不同 | `DR-TRAIN-08` |
| workdir 优先级与命名 | 见 C-TRAIN-15 | `DR-TRAIN-09` |
| checkpoint schema | 版本递增（当前 v2，新增 `history`/`history_epochs`）、旧/高版本处理 | `DR-TRAIN-10` |
| resume 一致性 | config_hash / task_type / model_type 校验 | `DR-TRAIN-11` |
| history / best_epoch | checkpoint v2 持久化 `history`/`history_epochs`；resume 后 `history.csv` 合并（前+后）而非覆盖，`best_metrics.csv` 的 `best_epoch` 为**绝对 epoch**（`BUG-028` fixed@b4a046f） | `DR-TRAIN-10`、`DR-ART-02/03` |
| 包装前缀 | `module.` / `_orig_mod.` 剥离与补回 | `DR-TRAIN-12` |
| DDP 标量语义 | 验证标量 loss 按**样本数加权** all-gather 成全局值、各 rank 一致；scheduler 仅 rank0 step 并广播 LR/状态；`train_*` epoch 标量仍为各 rank 本地分片（遗留 `TD-034`） | `DR-TRAIN-13` |
| 契约校验时机 | `fit` 开始、包装前；首个 batch 字段校验一次 | `DR-TRAIN-14` |
| metrics / loss 配置形态 | 训练入口 `build_task_cfg` 先校验形态再注入任务：`metrics` 支持 list / 单 dict / `{指标名: 参数}` 映射 / 注册名字符串，`loss` 支持单 dict / 字符串 / list 多损失（按 `weight` 加权）；显式配置覆盖任务默认值；非法形态抛 `ConfigError`（`BUG-030` fixed@94fd235）；空 `metrics` list 表示不启用指标、空 `loss` list 报错 | `C-CFG-06`、`C-TRAIN-01` |

## 4. 错误、降级与可选依赖

- 领域异常：契约校验抛 `TaskModelMismatchError` / `TaskDataMismatchError`；checkpoint 元信息
  与结构错误当前抛 `ValueError`（`CheckpointError` 已定义但训练侧未使用 → `BUG-053`）。
- DDP 启动：`strategy="ddp"` 且未初始化进程组 → `RuntimeError`（提示用 torchrun 或手动
  `init_process_group`，CPU gloo 亦受支持）；val 每 rank 批数为 0 → `RuntimeError`。
- 降级：`torch.compile` 失败 → 告警并降级普通模型；`channels_last` 失败 → 告警忽略；
  AMP 在非 CUDA 设备静默不启用；TensorBoard 缺失由 logger 内部降级（见
  `docs/domain/artifact-contract.md`）。
- 已修复（v2.0.2 P0 批次 `ADR-0012`）：`BUG-001`…`BUG-004`（DDP 验证 decode / 验证标量全局 / scheduler rank0 step / EMA 设备续训）不再列为待修。
- 已修复（v2.0.2/v2.1 P1 批次 `ADR-0013`）：`BUG-028`（checkpoint v2 持久化 history，resume 后 history 合并、`best_epoch` 绝对 epoch）、`BUG-029`（EarlyStopping 在 DDP/compile 下剥包装恢复 + rank0 广播）、`BUG-030`（`metrics`/`loss` 的 list/dict 配置形态，见 `C-CFG-06`）、`BUG-036`（`LinearEvalTask` 默认指标与 `val_accuracy` 对齐）、`BUG-054`（配置键口径：`training.callbacks` / `training.gradient_clip_value` 不是配置键；值裁剪只是 `Trainer` 编程参数）不再列为待修。
- 已知偏差（本文件相关，仍 open）：`BUG-032`（`DistributedSampler` padding 复制样本 / 指标口径）、`BUG-033`（resume RNG：rank0 状态广播所有 rank、worker RNG 未保存）、`BUG-034`（EMA 按 micro-batch 更新，等效 `decay^accum`）、`BUG-035`（scheduler：`one_cycle` 语义 / plateau monitor 缺失静默不 step / compile 降级承诺范围）、`BUG-050`（`training.pretrained_backbone` 未接线 / `checkpoint.filename` 未接线）、`BUG-055`（`ema_last.pt` 无 rank0 守卫）。`DR-TRAIN-13` 的 `train_*` 分片遗留见 `TD-034`。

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
- `build_trainer` 新增配置键必须同时进 `config/schema.py` 白名单，否则触发「未知键」告警
  （`BUG-050` 即此类问题）；配置只能触达 `training.gradient_clip_val`（范数裁剪），值裁剪
  `gradient_clip_value` 仅是 `Trainer` 编程参数（`BUG-054`）。

## 6. 与 inventory 的一致性

- `TASKS` 注册表为**单键**（类名）注册；注册实现与 task 映射以 inventory 为准。
- `OPTIMIZERS` / `SCHEDULERS` 不在 `dvisionix` 根包导出，经 `dvisionix.training` 导出
  （`OPTIMIZERS`/`build_optimizer`/`SCHEDULERS`/`build_scheduler`）。
- 回调不经注册表构建，而是 `build_callbacks` 硬编码装配；新增回调需同时更新
  `callbacks/__init__.py`、`build_callbacks`（若配置驱动）与本节。
- 未覆盖：`training.evaluation` 的 `evaluate_detection` / `evaluate_mask_ap` /
  `evaluate_panoptic` / `panoptic_decode` 是指标消费封装，契约见 `06-metrics.md`。
