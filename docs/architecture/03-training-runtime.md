# 训练运行时：Trainer、回调、DDP 与断点续训

> 状态: 生效
> 受众: maintainer / agent
> 更新触发: Trainer 生命周期、回调顺序/钩子、DDP/AMP/累积/resume/workdir/日志产物行为变化时**必须**同步；训练语义变更需同时补 ADR
> 相关: `docs/domain/training-semantics.md`、`docs/domain/artifact-contract.md`、`docs/contracts/05-training.md`、`DR-TRAIN-01`…`DR-TRAIN-14`、`ADR-0005`、`ADR-0015`、`BUG-031`、`BUG-032`、`BUG-033`、`BUG-034`、`BUG-035`、`BUG-055`、`BUG-056`、`BUG-057`、`BUG-064`、`BUG-070`、`TD-043`、`TD-044`、`TD-048`、`TD-051`

## 1. 范围与读者

本页回答：`Trainer.fit` 的执行顺序、回调在哪些时点做什么、DDP 下各 rank 的分工、AMP/梯度累积/compile/channels_last 的行为、resume 与 checkpoint schema、工作目录与日志产物，以及多卡链路的已知缺陷。

不回答：Task 的损失/指标如何写（`docs/contracts/05-training.md`）、数据如何构建（[02-data-flow.md](02-data-flow.md)）、产物字段的权威格式（`docs/domain/artifact-contract.md`）。

## 2. 结构 / 流程

### 2.1 生命周期

```mermaid
sequenceDiagram
  participant CLI as tools/train.py
  participant T as Trainer
  participant Task as Task
  participant CB as Callbacks
  CLI->>T: build_trainer → Trainer.__init__
  Note over T: _init_distributed（strategy auto）<br/>device / scaler / logger / callbacks
  CLI->>T: fit(model)
  T->>T: set_seed(seed + rank)
  T->>T: check_task_model / check_task_data（wrap 前）
  T->>T: _wrap_model：to(device) → channels_last → compile → DDP
  T->>Task: configure_optimizers → optimizer / scheduler / monitor
  T->>T: resume 加载（优化器就绪后；按 rank 恢复 RNG）
  T->>T: DistributedSampler（train shuffle / val 不 shuffle，drop_last=True）
  T->>CB: on_train_begin
  loop 每个 epoch
    T->>T: sampler.set_epoch → RNG 按 (seed, epoch, rank) 派生 → on_epoch_begin
    T->>Task: training_step × batch（AMP autocast + 累积；窗口末 optimizer step → one_cycle step）
    T->>Task: validation_step × batch（no_grad）→ gather → 指标
    T->>Task: on_validation_epoch_end（compute + reset，仅一次）
    T->>T: epoch 级 scheduler.step（仅 rank0；monitor 缺失告警跳过）
    T->>CB: on_epoch_end（checkpoint / 早停）
    T->>T: rank0 写 JSONL/TensorBoard；_broadcast_stop_training
  end
  T->>CB: on_train_end（EMA 仅 rank0 原子写 ema_last.pt + barrier）
  T->>T: history.csv / best_metrics.csv（仅 rank0）
  CLI->>CLI: export_best_onnx（可选，best-effort）
```

图后解释：

- **构造期一次性完成的事**：`_init_distributed` 先判定 `strategy`（`auto` 依据进程组或 `RANK`/`WORLD_SIZE`），再定设备（CUDA DDP 按 `devices[LOCAL_RANK]` 绑卡）、建 GradScaler、建 `TrainingLogger`、创建 `ProgressBar` 默认回调。设备/日志/回调之后不再变。
- **`fit` 的固定顺序**：seed → 三级契约校验 → 包装模型 → 分布式 loader（含 val 空检查）→ `scheduler_context` → 优化器/调度器 → resume → `on_train_begin` → epoch 循环 → `on_train_end` → CSV。契约校验必须在 `_wrap_model` **之前**，否则拿到的是 DDP/compile 包装对象且失败时已构造优化器。P2 把分布式 loader 与 val 空检查提前到调度器构建之前：`one_cycle` 的总步数由每 rank 实际 `len(train_loader)` 推导（`BUG-035` fixed）。
- **`_wrap_model` 内部顺序**：`model.to(device)` → `channels_last`（失败告警忽略）→ `torch.compile`（失败自动降级；P2 起运行期前向/首步失败也回退 eager，见 2.4）→ `DistributedDataParallel`。compile 必须在 DDP 之前，否则 DDP 会包住 compile 的动态图。
- **epoch 循环**：训练与验证都走 `_run_epoch`（验证分支复用 `_evaluate`，与独立 `validate()` 同一实现）；`on_validation_epoch_end` **只能调一次**（它是 compute+reset，再调一次会得到全 0 指标覆盖正确值，`DR-TRAIN-02`）。每个 epoch 开始前按 `(seed, 绝对 epoch, rank, tag)` 派生 train/val 独立 `torch.Generator`（`BUG-033` fixed；`seed` 非空时）。
- **scheduler**：默认在 validation 之后、`on_epoch_end` 之前 step；`one_cycle` 改为 **optimizer step 级**（在 `_run_epoch` 每个优化步后由 rank0 step + 广播，epoch 末不再重复 step；`BUG-035` fixed）。epoch 级 scheduler 的 monitor 键不存在时每 epoch 告警并跳过 step；`plateau` 缺 monitor 在构建期 `ConfigError`；非 plateau 调度器忽略继承的 `monitor`。

### 2.2 回调顺序与职责

回调执行顺序 = `ProgressBar`（Trainer 默认注入，永远第一个）+ `build_callbacks` 构建顺序（`ModelCheckpoint` → 可选 `EarlyStopping` → 可选 `EMA`）+ 调用方追加的回调。**没有 priority 机制**，顺序就是列表顺序。

| 回调 | 注入方式 | 关键钩子 | 职责 | 已知问题 |
|---|---|---|---|---|
| `ProgressBar` | Trainer 默认 | `on_epoch_begin`、`on_batch_end`、`on_epoch_end` | console 进度与 batch/epoch 摘要 | — |
| `ModelCheckpoint` | `build_callbacks`（总是构建） | `on_epoch_end` | 按 `checkpoint.monitor`/`mode` 写 `best.pt`；`save_last` 写 `last.pt`；P2 起 `checkpoint.filename` 模板、`save_every_n_epochs`（`epoch=<N>.pt`）与 `max_epoch_checkpoints` 全部接线（`BUG-050` fixed） | monitor 键不存在则 best 永不产出（`DR-TRAIN-03`） |
| `EarlyStopping` | `training.early_stopping.enabled` | `on_epoch_end` | patience/min_delta 判定；`restore_best_weights` 优先内存快照，resume 后回退磁盘 `best.pt` | 仅 rank0 决策并广播；恢复作用在**未包装**模型（自动剥 `module.`/`_orig_mod.` 前缀，覆盖率过低明确报错），rank0 恢复后 `on_train_end` 广播完整 state_dict（`BUG-029` fixed@440e43a） |
| `EMA` | `training.ema.enabled` | `on_train_begin`、`on_batch_end`、`on_validation_begin/end`、`on_train_end` | 只为浮点参数/buffer 建影子；验证期换入 EMA、结束恢复；warmup decay；影子随模型设备重建（resume/搬设备自愈）；**仅当 `trainer.optimizer_stepped` 为真（窗口末真正 optimizer step）才更新影子**；`save_final` 时仅 rank0 经临时文件 + `os.replace` 原子写 `ema_last.pt`（恒 CPU float），非 rank0 记录 info 跳过，`on_train_end` 末尾 barrier | P2 已修：累积窗口不再按 micro-batch 更新（`BUG-034` fixed@efd57b7）；`ema_last.pt` 仅 rank0 原子写（`BUG-055` fixed@bd419ec）；GPU+resume 设备不匹配已修（`BUG-004` fixed@3ffe6cc）。**待修**：跨模式 resume 影子停更、DDP `validate(raw_model)` 不换入 EMA（`BUG-057` open）；`training.ema` 未知子键静默忽略（`BUG-062` open） |
| `DistillCallback` | **仅编程式**（需教师权重实例，配置不支持） | `on_train_begin`、`on_batch_begin`、`on_epoch_end` | logits/特征蒸馏，把教师输出挂到 `trainer.teacher_logits` | 无配置入口（`TD-009`）、无测试覆盖 = 文档能力与配置路径脱节 |

补充：`CallbackList.state_dict()/load_state_dict()` 逐回调透传，checkpoint 里以 `callbacks_state_dict` 存取（`ModelCheckpoint` 存 `best_value`、`EarlyStopping` 存计数、`EMA` 存影子权重）；不在列表里的自定义状态不会自动进 checkpoint。

### 2.3 DDP 角色分工

| 关注点 | rank0 | 其他 rank | 规则/缺陷 |
|---|---|---|---|
| 写盘（CSV/JSONL/TensorBoard/`ema_last.pt`/`best.onnx`） | 写 | 跳过（`ema_last` 记 info；`best.onnx` 记跳过） | `DR-TRAIN-01`；P2 起 `ema_last.pt` 也仅 rank0 原子写 + 末尾 barrier（`BUG-055` fixed@bd419ec）；非 rank0 的任务指标不完整（`val_*` 的任务指标为空，但验证标量已是全局值） |
| 早停决策 | 决策 → `broadcast_object_list` 广播 `stop_training` | 只接收 | 各 rank 独立决策会先退出者让其余 rank 进集合通信永久 hang |
| 验证指标 | 所有 rank `all_gather` preds/targets 到 CPU，rank0 更新任务指标；验证**标量**按样本数加权 all-gather 成全局值 | 同左（拿到同一份全局标量） | `BUG-002` fixed@37bc823：`val_loss`/best/早停/plateau 已是全局口径；`train_*` 仍本地分片（`TD-034`）；P2 的 `drop_last=True` 使 val 只覆盖保留子集、按实际样本数加权（`BUG-032` fixed、`TD-051`）；all-gather 整批全分辨率预测/标签的内存/通信压力待优化（`BUG-064` open） |
| 模型同步 | 每步 DDP 梯度 all-reduce | — | 训练 loss 日志是本地分片，跨 rank 不可比 |
| scheduler | epoch 级：epoch 末 `step()`；`one_cycle`：每优化步 `step()` → 广播 LR + scheduler 状态 | 不 step，按广播写入 LR/状态 | `BUG-003` fixed@fd22146（LR 不再静默分叉）；`BUG-035` fixed@d346e18（`one_cycle` step 级 + DDP 同步） |
| 随机种子 | 入口 `set_seed(seed)` 保证模型初始化一致；`fit` 内 `seed+rank` 制造 per-rank 随机性 | 同左 | `DR-TRAIN-08`；P2 起每 epoch 由 `(seed, epoch, rank, tag)` 派生新 `torch.Generator`，`set_epoch` 用绝对 epoch，checkpoint 按 rank 存 `rng_state.per_rank`（`BUG-033` fixed@d70d008） |
| 采样 | `DistributedSampler(shuffle=True, drop_last=True)` + DataLoader `drop_last=True` | 同左 | P2 起每 epoch 丢弃 `N % world_size` 个尾样本、不再 padding 复制（`BUG-032` fixed@924e940、`TD-051`）；val 每 rank 0 batch 时在 `fit` 前直接 `RuntimeError` |
| decode | `task.validation_step` 先 `_unwrap_model` 再调 `decode` | 同左 | 包装层不转发自定义方法（`BUG-001` fixed@6668fe4）；但 `DetectionPredictor` 仍未剥包装（`BUG-065` open，推理侧），`LinearEvalTask` 直接访问 `model.backbone`（`BUG-056` open） |

### 2.4 AMP、梯度累积、compile 与 channels_last

| 机制 | 配置键 | 行为 | 约束 / 已知问题 |
|---|---|---|---|
| AMP | `training.amp` | 仅 CUDA 生效：`torch.autocast(device_type=cuda)` + `GradScaler`；裁剪前 `unscale_` | CPU 上永远关闭；`test_amp_numerics` 的 CUDA 用例在 CPU-only CI 被 skip，AMP 数值链路零 CI 验证 |
| 梯度累积 | `training.accumulate_grad_batches` | 每 micro-batch loss / **所在窗口实际长度** 后 backward；窗口满或最后一个 batch 时 `_optimizer_step()` 并置 `optimizer_stepped=True`（每 batch 先复位） | 分母不是固定累积步数（`DR-TRAIN-06`）；P2 起 EMA 只在 `optimizer_stepped` 为真的 optim step 更新（`BUG-034` fixed@efd57b7）；`one_cycle` 也按优化步 step（`BUG-035`） |
| 梯度裁剪 | `training.gradient_clip_val` | `clip_grad_norm_`；配合 scaler 时先 unscale | 值裁剪是**编程式**参数 `Trainer(gradient_clip_value=…)`（已校验确有该形参），**不是配置键**；`training.gradient_clip_value` 写了无效（`BUG-054`） |
| 梯度累积 + DDP | — | 每 micro-batch 仍会触发 DDP 梯度同步（`no_sync` 未使用） | 通信量随累积步数线性增长，属性能债不是正确性问题 |
| `torch.compile` | `training.compile` | DDP 包装前编译；构造期/首步失败降级为普通模型；P2 起通过 `_CompiledFallbackModule` 捕获运行期失败：**非 DDP 且累积窗口首个 micro-batch**的前向/反向失败回退 eager 并对该步重试；**DDP 或窗口中途**失败切 eager 并抛带 hint 的 `RuntimeError` 中止本次训练（需从最近 checkpoint 续训） | `BUG-035` fixed@d346e18；回退不覆盖后续步（`TD-048`）；早停恢复已会剥 `_orig_mod.` 前缀（`BUG-029` fixed@440e43a）；与 EMA 的交互仍需真机验证（`TD-040`） |
| 调度器 | `training.scheduler` | 默认 epoch 级 step（DDP 仅 rank0 + 广播）；`one_cycle` 按 optimizer step（`total_steps` 显式，或 `epochs × steps_per_epoch` 由 `scheduler_context` 提供；`max_lr` 缺省取 optimizer 当前 lr）；`linear_warmup` 拒绝 plateau/one_cycle 主调度器 | `BUG-035` fixed@d346e18；`one_cycle` resume 须同 `num_epochs` 或显式 `total_steps`（`TD-044`）；scheduler 子键仍不做 schema 校验（`TD-050`） |
| channels_last | `training.channels_last` | `model.to(memory_format=channels_last)`，失败告警忽略 | 与部分自定义算子组合可能无收益 |
| 非阻塞搬运 | `training.non_blocking` | 写入 `task.non_blocking`，Task 搬 batch 时透传 | 仅配合 `training.pin_memory=true` 才有收益；CPU 上无副作用 |

### 2.5 resume 与 checkpoint schema

`Trainer.save_checkpoint` 写出的字段（`DR-TRAIN-10`）：

| 字段 | 内容 | 说明 |
|---|---|---|
| `epoch` / `global_step` | 当前进度 | 加载后 `current_epoch = epoch + 1` |
| `model_state_dict` | **未包装**模型权重 | 保存前 unwrap；加载时自动剥离/补回 `module.`/`_orig_mod.`（`DR-TRAIN-12`；v1.1.1 起旧 checkpoint 的前缀仍可自动兼容） |
| `optimizer_state_dict` / `scheduler_state_dict` / `scaler_state_dict` | 训练状态 | scheduler 无 `state_dict` 时省略 |
| `rng_state` | Python/NumPy/Torch（CPU/各 GPU）RNG，按 rank 嵌套 `per_rank` | P2 起每 rank 保存自己的 RNG 状态（`BUG-033` fixed@d70d008）；旧扁平格式兼容读取；worker RNG 不落盘（由 `(seed, epoch, rank)` 派生恢复）；schema 仍 v2（`TD-043`） |
| `callbacks_state_dict` / `task_state_dict` | 回调与任务状态 | 仅实现 `state_dict` 的回调/任务会进盘 |
| `history` / `history_epochs` | 训练历史与每行对应的**绝对 epoch** | schema v2 新增（`BUG-028` fixed@b4a046f）；resume 写回「前 + 后」完整 history、`best_epoch` 用绝对 epoch |
| `schema_version` / `task_type` / `model_type` / `config_hash` | 兼容性元信息 | 加载时校验；当前 `CHECKPOINT_SCHEMA_VERSION = 2` |

加载语义（`Trainer.load_checkpoint`，`DR-TRAIN-11`）：

- 一律先 `torch.load(map_location="cpu")`——RNG 状态必须在 CPU，若整份搬到 GPU，`set_rng_state` 会抛 "RNG state must be a torch.ByteTensor"。
- 默认 `trusted=True`（断点续训必须 pickle 优化器/RNG）；只读权重请用 `load_backbone`（默认 `weights_only=True`）。
- 拒绝：schema 版本高于当前、`task_type`/`model_type` 不匹配、`config_hash` 不匹配（可用 `allow_config_mismatch=True` 显式放行）、`model_state_dict` 含非张量、纯 `state_dict` 当完整 checkpoint。
- **schema v2（v2.0.2 起）**：新增 `history`/`history_epochs`；v1 旧文件缺少这些字段时按空历史加载（并推断续训起始绝对 epoch），**向后兼容**；外部工具/旧加载器读取 v2 checkpoint 需按 `schema_version` 升级。P2 起 `rng_state` 增 `per_rank` 嵌套（schema 仍 v2），旧扁平格式按当前 rank/统一回退读取；`_select_rng_state` 按当前 rank 恢复（`BUG-033` fixed）。
- **EMA 跨模式 resume 缺口（`BUG-057` open）**：`model_state_dict` 保存时已剥包装前缀并归一化，但 `callbacks_state_dict` 里的 EMA `shadow`/`keys` 原样存取；DDP/compile 训练后的影子键带 `module.`/`_orig_mod.` 前缀，跨模式 resume 到单进程/eager 时 `_rebuild_pairs` 过滤为空 → 影子停更。DDP 下 `validate(raw_model)` 也不会换入带前缀的 EMA 影子。跨模式续训前先看 `bugs.md` §5。
- 顺序：校验 → 挂模型 → 加载 model/optimizer/scheduler/scaler/callbacks/task/RNG/history → 更新 epoch/step。

### 2.6 工作目录命名

| 启动方式 | run-id | 原因 |
|---|---|---|
| `python tools/train.py` | `<时间戳>-<配置哈希>` | 同一配置可复现定位，不同配置避免目录冲突 |
| `torchrun --nproc_per_node=N` | `<配置哈希>`（无时间戳） | 各 rank 独立执行 `datetime.now()` 会跨秒得到不同目录，导致 rank0 的 checkpoint 与其它 rank 日志「分家」、`resume auto` 选错（`DR-TRAIN-09`） |
| `resume: auto/latest` | 复用最近一次含 `checkpoints/last.pt` 的 run 目录 | `resume: true` 归一成 `auto`；配置里新增 `resume` 键会改变配置哈希，可能被 resume 一致性校验拒绝（`DR-CFG-05`） |

### 2.7 日志与产物

| 产物 | 位置 | 归属 | 要点 |
|---|---|---|---|
| `history.csv` | `work_dir/` | rank0 | 无 epoch 列，**行序即 epoch**；列是各 epoch 键的并集；epoch 指标带 `train_`/`val_` 前缀（`DR-ART-02`） |
| `best_metrics.csv` | `work_dir/` | rank0 | 单行 + `best_epoch`（**绝对 epoch**，v2.0.2 起；monitor 键缺失时不写，`DR-ART-03`） |
| `events.jsonl` | `work_dir/logs/` | rank0 | 事件流：`metrics`/`train_end` 等（`DR-ART-04`） |
| 文本日志 | `work_dir/logs/<logger>_<timestamp>.log` | 各 rank 本地 | console 摘要 + 文件 |
| TensorBoard | `work_dir/tb/` | rank0 | tag 形如 `epoch/<metric>`（`DR-ART-05`） |
| `checkpoints/best.pt` / `last.pt` / 周期存档 | `work_dir/checkpoints/` | rank0 | 完整 checkpoint；`save_best_only`/`save_last` 控制；P2 起 `checkpoint.filename`/`save_every_n_epochs`/`max_epoch_checkpoints` 生效（`BUG-050` fixed） |
| `ema_last.pt` | `work_dir/` | **仅 rank0**（P2 起生效） | 内容恒为 CPU float（`BUG-004` fixed@3ffe6cc）；仅 rank0 经临时文件 + `os.replace` 原子写，非 rank0 记 info 跳过，`on_train_end` 末尾 barrier（`BUG-055` fixed@bd419ec）；失败保留旧产物；DDP 产物键带 `module.` 前缀 |
| `best.onnx` + `.json` | `work_dir/` | **rank0**（已生效） | DDP 下仅 rank0 导出（`BUG-010` fixed@5c3b316）；训练结束 best-effort，失败只告警 |

格式的权威定义在 [artifact-contract.md](../domain/artifact-contract.md)；本表只描述归属与生成时机。

## 3. 关键约束

| 约束 | 规则 ID | 说明 |
|---|---|---|
| rank0 专属写盘与决策 | `DR-TRAIN-01` | 早停只在 rank0 判定，epoch 末广播；否则可永久 hang |
| epoch 指标前缀与唯一 compute | `DR-TRAIN-02` | `train_`/`val_` 前缀；`on_validation_epoch_end` 只调一次；非标量展开为 `key_0/key_1` |
| monitor 键必须存在 | `DR-TRAIN-03` | best/早停/plateau 静默失效是当前最常见配置错误 |
| 早停语义 | `DR-TRAIN-04` | patience/min_delta/`restore_best_weights`；恢复来源是磁盘 best.pt |
| EMA 语义 | `DR-TRAIN-05` | 只浮点张量；验证期换入/恢复；resume 保留影子；**每个 optimizer step 原地更新一次**（`BUG-034` fixed）；`save_final` 仅 rank0 原子导出 CPU float `ema_last.pt`（`BUG-055` fixed）；跨模式 resume/DDP validate 缺口见 `BUG-057` |
| 累积分母 | `DR-TRAIN-06` | 窗口实际长度，不是固定 `accumulate_grad_batches`；`optimizer_stepped` 标记驱动 EMA/`one_cycle` |
| DDP sampler | `DR-TRAIN-07` | train/val 都换 `DistributedSampler(drop_last=True)` + DataLoader `drop_last=True`；每 epoch 丢尾样本（`BUG-032` fixed、`TD-051`）；val 每 rank 0 batch 在 `fit` 前直接 raise；`set_epoch` |
| seed 策略 | `DR-TRAIN-08` | 入口 seed 保证各 rank 模型初始化一致；`fit` 内 `seed+rank`；P2 起每 epoch 数据顺序/worker 增广由 `(seed, 绝对 epoch, rank, tag)` 派生，`persistent_workers` 禁用（`BUG-033` fixed） |
| workdir 命名 | `DR-TRAIN-09` | 时间戳-哈希 / torchrun 确定性哈希；工作目录在库外 |
| checkpoint schema | `DR-TRAIN-10`、`DR-TRAIN-11`、`DR-TRAIN-12` | `schema_version=2`、版本/类型/哈希校验、包装前缀剥离；v2 新增 history 持久化与绝对 epoch |
| DDP 指标与调度语义 | `DR-TRAIN-13` | 验证标量按样本数加权全局化、各 rank 一致；scheduler 仅 rank0 step 并广播 LR/状态（`BUG-002/003` fixed）；`one_cycle` 每优化步 rank0 step + 广播（`BUG-035` fixed）；`train_*` 标量仍本地分片（`TD-034`）；验证整批 gather 内存/通信待优化（`BUG-064` open） |
| 契约校验时机 | `DR-TRAIN-14` | 训练前（模型/数据）与首个训练 batch（字段）；顺序在 wrap 之前 |

## 4. 扩展点与修改指南

- **新增回调**：在 `training/callbacks/` 新建文件并继承 `Callback`；需要 resume 的状态实现 `state_dict`/`load_state_dict`；需要 rank0 语义的显式判断 `trainer._is_rank0()`；若要配置驱动，在 `training/builder.py:build_callbacks` 增加分支（并同步 `config/schema.py` 白名单）。
- **新增任务**：见 [02-data-flow.md](02-data-flow.md) 的「扩展点与修改指南」；任务负责 `training_step`/`validation_step`/`configure_optimizers`/`build_transforms` 与能力声明，Trainer 不改。
- **训练核心路径改动**（DDP/AMP/resume/workdir/早停）：属 `AGENTS.md` 的「高风险停手条件」，必须先由人决策；改动需同步本页、`docs/domain/training-semantics.md`、`docs/domain/artifact-contract.md`、`docs/contracts/05-training.md`、`CHANGELOG`，行为变化追加 ADR。
- **验证方式**：`pytest tests/test_training -q`；改 DDP 逻辑跑 `pytest tests/test_training/test_ddp_cpu.py -q`（含全局验证标量 / scheduler 同步用例）、`tests/test_training/test_ddp_validation_decode.py`（包装模型 decode/needs_batch）、`test_ddp_sampler.py`（`drop_last` 尾样本/val 子集）、`test_resume_rng.py`（per-rank RNG 派生/resume）、`test_ddp_synthetic_data.py`（合成数据 rank0 生成）；改产物跑 `tests/test_checkpoint_contract.py` 与 `test_workdir_resume.py`；改回调跑 `test_ema_contract.py`/`test_ema_accumulate.py`/`test_ema_last_rank0.py`/`test_scheduler_semantics.py`、GPU 场景跑 `test_ema_cuda_resume.py`。GPU/DDP 真实链路**没有** CI 覆盖（见 [04-quality-gates.md](04-quality-gates.md) 的「已知缺口」）。

## 5. 已知缺口：多卡 / 训练工程缺陷清单

**v2.0.2 / v2.1 已修复（行为变更，见 `ADR-0012`、`ADR-0013`、`ADR-0015` 与 [bugs.md](../todo/bugs.md) 的 `fixed` 记录）**：

- `BUG-001`（DDP 验证 decode 自动 unwrap）、`BUG-002`（验证标量全局加权）、`BUG-003`（scheduler 仅 rank0 step + 广播）、`BUG-004`（EMA resume 设备）、`BUG-010`（DDP 下 `best.onnx` 仅 rank0）。
- `BUG-028`（checkpoint schema v2：history 持久化、resume 合并写入、`best_epoch` 绝对 epoch）、`BUG-029`（EarlyStopping unwrap 恢复 + rank0 广播）、`BUG-024`（Mask2Former 全层，DDP 可默认 `find_unused_parameters=false`）。
- **P2 批次（原 v2.1 批次，已随 v2.0.3 本地发布）**：`BUG-031`（合成数据仅 rank0 生成 + 原子写 + ready/failed 标记）、`BUG-032`（DDP `drop_last=True`、尾样本丢弃/val 子集口径）、`BUG-033`（per-rank RNG + `(seed, epoch, rank)` 派生 + `persistent_workers` 降级）、`BUG-034`（EMA 按 optimizer step）、`BUG-035`（`one_cycle` step 级 + plateau monitor 构建期校验 + compile 运行期回退）、`BUG-050`（`checkpoint.*` 接线、`training.pretrained_backbone` 兼容、`data.max_boxes`、`data.return_meta` 报错）、`BUG-053`（`RegistryError`/`ExportError` 异常族 + R2 例外登记）、`BUG-055`（`ema_last.pt` 仅 rank0 原子写 + barrier）。

**2026-12-15 新登记 open（27 条，暂缓修复；与训练运行时相关的子集，完整见 [bugs.md](../todo/bugs.md) §5）**：

| ID | 严重度 | 影响 |
|---|---|---|
| `BUG-056` | P1 | `LinearEvalTask` 在 DDP/compile 包装模型下直接访问 `model.backbone` 崩溃 |
| `BUG-057` | P1 | EMA 跨模式 resume 后影子停更；DDP `validate(raw_model)` 不换入 EMA |
| `BUG-058` | P1 | YOLOv10 one-to-one 损失跳过空 GT 图（零背景梯度/整批空 GT 反向崩） |
| `BUG-059` | P1 | 分割 `spec.ignore_index` 仅数据侧生效（loss/指标仍按 255，`-1` 被拒） |
| `BUG-060` | P1 | `YOLOv9Loss` 默认 `aux_strides=(4,8)` 与单层 PGI 辅助头冲突 |
| `BUG-061` | P1 | `pred_score_min=None` 仍强制校验 `pred_score ∈ [0,1]` |
| `BUG-062` | P1 | `training.ema` 未知子键静默忽略 |
| `BUG-063` | P1 | `release.yml` `publish-pypi` 触发条件误发风险 |
| `BUG-064` | P2 | DDP 验证 `all_gather` 整批全分辨率预测/标签（内存/通信） |
| `BUG-065` | P2 | `DetectionPredictor` 未剥包装直接 `self.model.decode` |
| `BUG-066` | P2 | `DINODetrHead` `topk` 未限制到 `num_queries` |
| `BUG-067` | P2 | `ATSSAssigner` 单候选 `std()=NaN` |
| `BUG-068` | P2 | `FocalLoss.alpha` 仅接受 Tensor |
| `BUG-069` | P2 | `task` 段未校验 + `LinearEvalTask **kwargs` 吞拼写 |
| `BUG-070` | P2 | 空 loader 静默（非 DDP 空 train/val 不总是报错） |
| `BUG-072` | P2 | `hparam_search` 默认 `work_root="runs"` 写仓库内 |
| `TD-034` | — | `train_*` epoch 标量仍为各 rank 本地分片（验证标量已全局） |
| `TD-037` | — | Mask2Former 多尺度融合的 CPU 训练开销增加**已获用户接受**，GPU 相对开销待补测 |
| `TD-040` | — | P1/P2 新增 DDP 语义仅 CPU gloo 2 rank + 手工 NCCL 验证，多机未覆盖 |
| `TD-041` | — | PANet 同 stride 组合下 `downsample_convs` 成为未使用参数 |
| `TD-043` | — | `rng_state.per_rank` 嵌套但 schema 仍 v2；worker RNG 不落盘；`persistent_workers` 被禁用（`TD-043`） |
| `TD-044` | — | `one_cycle` 总步数与 resume 约束（改 `num_epochs` 需显式 `total_steps`） |
| `TD-048` | — | compile 运行期回退只覆盖前向/首步；DDP 或窗口中途中止训练 |
| `TD-051` | — | DDP 每 epoch 丢尾样本、val 仅覆盖保留子集 |
| `TD-052` | — | P2 口径/行为变更使历史基线不可比，统一重跑缺口（`RM-v2.1-09`） |

**在 GPU/DDP 上做结论前先查 `docs/todo/bugs.md` 的状态列。**

## 6. 相关文档

- `docs/domain/training-semantics.md`（rank0/早停/EMA/累积/resume/workdir 的规则定义）
- `docs/domain/artifact-contract.md`（产物字段与命名）
- `docs/contracts/05-training.md`（`BaseTask`/`Trainer`/`Callback` 公开 API）
- `ADR-0005`（Task/Trainer 解耦与三级契约）、`ADR-0009`（历史语义修复与可比性）
- [02-data-flow.md](02-data-flow.md)、[04-quality-gates.md](04-quality-gates.md)
- `docs/todo/bugs.md`、`docs/todo/status.md`
