# 训练语义规则（training-semantics）

> 状态: 生效
> 受众: agent
> 更新触发: 修改 `Trainer`/`BaseTask`/回调/checkpoint/resume/workdir/分布式行为时必须同步本页
> 相关: `DR-TRAIN-01`–`DR-TRAIN-14`、`ADR-0005`、`ADR-0009`、`ADR-0012`、`ADR-0013`、`TD-034`、`BUG-028`、`BUG-029`、`BUG-032`、`BUG-033`、`BUG-034`、`BUG-035`、`BUG-036`、`BUG-054`、`BUG-055`、[docs/README.md](../README.md)

训练语义是「跑起来看起来正常、结果却不可信」的高发区：指标口径、rank0 归属、seed、resume 一致性都属于隐性契约。本页把 `Trainer` 的生命周期与这些契约显性化；`DR-TRAIN-05` 与 `DR-TRAIN-13` 已在 v2.0.2 正确性批次变为**生效**（`ADR-0012`），`DR-TRAIN-04/10` 在 v2.1 P1 批次补齐恢复链与 schema v2（`BUG-029`/`BUG-028` fixed，`ADR-0013`），其中 `DR-TRAIN-13` 的 `train_*` 分片遗留见 `TD-034`。

## 1. 规则总表

### 1.1 `Trainer` 单 epoch 时序（规则的载体）

`fit()`（`training/trainer.py:620-820`）的固定顺序决定了很多规则：

1. `set_seed(seed + rank)` → 契约校验（`check_task_model/check_task_data`，在 DDP/compile 包装**之前**）→ 包装模型 → 构建 optimizer/scheduler → 可选 resume（v2 checkpoint 同时恢复 `history`/`history_epochs`）→ 构建 DistributedSampler。
2. 每个 epoch：`on_epoch_begin` → train 循环（首个训练 batch 做字段校验）→ val 循环（`_evaluate`，内部 `on_validation_begin/end` + 一次 `on_validation_epoch_end`）→ 拼 `train_*`/`val_*` 日志 → scheduler step → 追加 `history` → rank0 写 JSONL/TB → `on_epoch_end`（checkpoint/early-stop）→ 广播 `stop_training`。
3. 训练结束：`on_train_end`（EMA 导出、早停 rank0 恢复后广播权重）→ 写 `history.csv`/`best_metrics.csv`（rank0；resume 时 history 为「前 + 后」合并、`best_epoch` 为绝对 epoch）→ `train_end` 事件。

### 1.2 规则总表

| ID | 规则（可执行判断） | 原因 | 代码位置 | 检查方式 | 状态 |
|---|---|---|---|---|---|
| `DR-TRAIN-01` | rank0 专属：写盘/早停决策/epoch 末广播 | 非 rank0 指标不完整，多进程写会交错；各 rank 独立停机会 hang | `trainer.py:501-531,756-757,1045-1055,1253-1287` | `tests/test_training/test_ddp_correctness.py` | 生效 |
| `DR-TRAIN-02` | epoch 日志必须带 `train_`/`val_` 前缀；`on_validation_epoch_end` 每 epoch 只调一次；非标量指标展开 | 前缀是 monitor/历史列的唯一命名；二次调用会把正确值覆盖成 0 | `trainer.py:60-81,722-727,897` | `tests/test_training/test_evaluator_contract.py` | 生效 |
| `DR-TRAIN-03` | monitor 键必须真实存在于 epoch 日志，否则 best/早停/plateau 静默失效 | `.get()` + `None` 判断让拼错键完全无报错 | `callbacks/checkpoint.py:44-50`；`callbacks/early_stopping.py:49-51`；`trainer.py:638-645,1125-1130` | 人工评审 + `tests/test_training/test_trainer.py` | 生效 |
| `DR-TRAIN-04` | 早停：patience 次无改善（`min_delta` 判定）才停；`restore_best_weights` 链=内存快照 → resume 后磁盘 `work_dir/checkpoints/best.pt`（都失败显式 warning）；恢复作用在未包装模型（剥 `module.`/`_orig_mod.` 前缀），rank0 `on_train_end` 广播完整 state_dict 到其它 rank | 恢复语义错会让最终模型不是 best；DDP/compile 下包装前缀会让加载静默零命中、非 rank0 不恢复会造成权重分叉 | `callbacks/early_stopping.py:18,61-79,150-200,218-277` | `tests/test_training/test_early_stopping_restore.py`（DDP/compile/无包装/无匹配键报错/单进程 noop/gloo 2 rank 同步） | 生效（`BUG-029` fixed@440e43a） |
| `DR-TRAIN-05` | EMA 只维护浮点张量、每个优化步原地更新、验证期换入/恢复、resume 保留影子并随模型设备重建、`save_final` 导出**CPU float** `ema_last.pt` | 整型 buffer 做 EMA 无意义；重建影子会清零续训状态；影子与模型不同设备会让首个 batch device mismatch | `callbacks/ema.py:51-104,106-134,136-160`；`trainer.py:1163` | `tests/test_training/test_ema_contract.py`、`tests/test_training/test_ema_cuda_resume.py`（GPU） | 生效（`BUG-004` fixed@3ffe6cc；`BUG-034`/`BUG-055` 另列） |
| `DR-TRAIN-06` | 梯度累积分母 = 当前累积窗口的**实际长度** | 尾窗不足时除以 accum 会系统性低估梯度 | `trainer.py:722,739-753` | `tests/test_training/test_trainer.py` | 生效 |
| `DR-TRAIN-07` | DDP：用 DistributedSampler + `drop_last=True`；val 每 rank 批数为 0 直接报错；每 epoch `set_epoch` | 各 rank 批数不一致会死锁；val 空会静默产出全 0 指标 | `trainer.py:497-532,594-605` | `test_ddp_cpu.py`、`tests/test_training/test_ddp_correctness.py` | 生效（sampler padding 仍会复制样本 → BUG-032） |
| `DR-TRAIN-08` | seed：入口先 `set_seed(seed)` 建数据/模型（各 rank 初始化一致），`fit()` 内再 `set_seed(seed+rank)`（数据顺序不同） | 各 rank 模型必须同初始化；数据顺序必须不同 | `tools/train.py:360-361,371-378`；`trainer.py:563-564`；`utils/device.py:92-111` | `tests/test_training/test_ddp_smoke.py`（GPU） | 生效（resume RNG 不完整 → BUG-033） |
| `DR-TRAIN-09` | workdir 优先级 `--work-dir` > `work_dir` 配置 > `DVISIONIX_WORK_DIR`/`~/dvisionix_runs`；目录名「时间戳-配置哈希」，torchrun 下用确定性哈希 | 各 rank 时间戳不同会把产物写散 | `training/workdir.py:19-23,26-41,44-81` | `tests/test_training/test_workdir_resume.py` | 生效 |
| `DR-TRAIN-10` | checkpoint 必须含 schema_version（当前 **v2**：新增 `history`/`history_epochs`）；结构变更递增；高版本拒绝加载；字段缺失/结构不符报错；v1 旧 checkpoint 可读（历史置空） | 按错误结构解出「看似正常」的训练状态最危险；历史不在 checkpoint 里会让 resume 后产物不可追溯 | `trainer.py:42-45,1009-1063,1065-1110,1159-1300` | `tests/test_training/test_checkpoint_contract.py`、`tests/test_training/test_resume_history.py` | 生效（`BUG-028` fixed@b4a046f） |
| `DR-TRAIN-11` | resume 前校验 `task_type`/`model_type`/`config_hash`，不一致默认拒绝（需显式 `allow_config_mismatch`） | 跨任务/跨配置续训会静默加载语义不同的权重 | `trainer.py:1000-1014,1073-1075`；`training/builder.py:98` | `test_checkpoint_contract.py`（hash/task/model 三组） | 生效 |
| `DR-TRAIN-12` | 保存未包装 state_dict；加载时剥离/补回 `module.`/`_orig_mod.` 前缀 | DDP/compile 前缀会让跨模式续训与 backbone 加载失配 | `training/checkpoint.py:15-32,84-110`；`trainer.py:938-941,1087-1093` | `test_reliability_fixes.py`（unwrapped keys 用例） | 生效 |
| `DR-TRAIN-13` | DDP 下**验证标量**必须按样本数加权 all-gather 成全局值（各 rank 一致）；scheduler 只能 rank0 step 并广播 LR/scheduler 状态；`train_*` epoch 标量仍为各 rank 本地分片（遗留 `TD-034`） | best/早停/曲线必须基于全局验证口径；各 rank 独立 step 会让 LR/状态静默分叉 | `trainer.py:290-323,533-591,734-748,858-900` | `tests/test_training/test_ddp_cpu.py`（全局 val_loss / history / scheduler 同步） | 生效（`BUG-002/003` fixed@37bc823/fd22146；`train_*` → `TD-034`） |
| `DR-TRAIN-14` | 契约校验时机：config → task → transforms → data → model → trainer；模型/数据契约在包装前，batch 字段在首个训练 batch；入口必填键在构建前校验 | 错配要尽早、在消耗资源前失败 | `tools/train.py:342-349,371-398`；`trainer.py:568-576,712-717`；`training/contract.py:71-237` | `tests/test_training/test_contracts.py`、E2E 门禁 | 生效 |

## 2. 规则详情

### DR-TRAIN-01 rank0 专属写盘/早停决策/epoch 末广播

| 字段 | 内容 |
|---|---|
| 规则 | 只有 rank0 允许写 `history.csv`/`best_metrics.csv`/JSONL/TensorBoard、保存 checkpoint、导出 EMA 产物（见 `DR-ART-06` 缺口）、做早停决策；非 rank0 必须跳过这些动作。早停结论必须在 epoch 末从 rank0 `broadcast` 给所有 rank，保证同时退出循环。 |
| 原因 | 非 rank0 的 val 任务指标为空/未聚合，写出来是全 0 的假历史；各 rank 独立决定停机会让先停的 rank 退出集合通信，其余 rank 永久 hang。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:501`（`_is_rank0`）、`:516-531`（`_broadcast_stop_training`）、`:756-757`（JSONL/TB）、`:1045-1055`（`save_checkpoint` rank0 守卫）、`:1253-1287`（CSV 守卫）；`callbacks/early_stopping.py:44-47`（rank0 决策）。消费：DDP 用例 `tests/test_training/test_ddp_correctness.py:92-108`。 |
| 检查方式 | `tests/test_training/test_ddp_correctness.py`（rank≠0 不写 CSV + 早停广播）、`tests/test_training/test_ddp_cpu.py`。 |
| 违反后果 | 历史 CSV 全 0 或交错损坏；DDP 训练永久 hang。 |
| 关联 | `DR-ART-02/03/06`、`DR-TRAIN-13`；`BUG-055`（EMA 导出漏了 rank0 守卫）。 |

### DR-TRAIN-02 `train_`/`val_` 前缀、on_validation_epoch_end 只调一次、非标量展开

| 字段 | 内容 |
|---|---|
| 规则 | epoch 级日志键必须统一为 `train_<key>` / `val_<key>`；任务级指标由 `task.on_validation_epoch_end()` 计算，每个 epoch **只调用一次**（`_evaluate` 内），Trainer 不得在 `fit()` 里再调一次；list/tuple 型的指标（如 `per_class=True`）必须展开为 `key_0/key_1/...` 后才能进入日志，避免 `float(list)` 崩溃。 |
| 原因 | monitor、history 列、TensorBoard tag 都按该前缀匹配；第二次调用时指标累加器已被 reset，会算出全 0 并覆盖正确值；非标量直接 `float()` 会在第一个 epoch 末崩溃。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:60-81`（`_flatten_metric_values`）、`:722-727`（前缀组装 + 「不能再调用」注释）、`:897`（`avg.update(self.task.on_validation_epoch_end())`）；`tasks/base.py:136-142`（compute 后 reset）。消费：`utils/logging/training.py:66-97`。 |
| 检查方式 | `tests/test_training/test_evaluator_contract.py:139-149`（`val_accuracy` 存在且非 0）、`tests/test_training/test_reliability_fixes.py:51-95`（per-class 指标不崩、展开只作用于 list）。 |
| 违反后果 | monitor 永远匹配不到 → best.pt 不产出；历史列全 0 或训练崩溃。 |
| 关联 | `DR-TRAIN-03`、`DR-ART-02/05`；`BUG-054`（旧文档把该前缀口径描述成「裸指标」）。 |

### DR-TRAIN-03 monitor 键必须真实存在（否则 best/早停/plateau 静默失效）

| 字段 | 内容 |
|---|---|
| 规则 | 配置里的 `checkpoint.monitor` / `training.early_stopping.monitor` / scheduler 的 `monitor` 必须是 epoch 日志中真实存在的键（当前约定 `val_<metric>`，如 `val_loss`、`val_accuracy`、`val_mAP`）；键不存在时**不允许**静默当成「还没到」，必须人工确认是否漏建指标。 |
| 原因 | 实现用 `logs.get(monitor)` 判 `None` 后直接返回：拼错键（如写 `accuracy` 而非 `val_accuracy`）会让 best/早停/plateau **永远不触发**却毫无报错。 |
| 代码位置 | 实现：`dvisionix/training/callbacks/checkpoint.py:44-50`、`callbacks/early_stopping.py:49-51`、`trainer.py:638-645`（scheduler monitor 缺失则不 step）、`trainer.py:1125-1130`（`_best_metrics` 找不到 monitor → None）。消费：默认值 `training/builder.py:26`；任务指标命名见 `DR-TRAIN-02`。 |
| 检查方式 | 人工评审配置 + 训练首个 epoch 后检查 `history.csv` 是否含 monitor 列；无机器门禁。 |
| 违反后果 | best.pt 永不产出/早停永不触发/ReduceLROnPlateau 不下降，训练照常「成功」结束。 |
| 关联 | `DR-TRAIN-02/04`、`DR-ART-03`；`BUG-035`（scheduler monitor 静默不 step，仍 open）、`BUG-036`（`LinearEvalTask` 默认 monitor 无对应指标，fixed@5036eb9）。 |

### DR-TRAIN-04 早停 patience/min_delta/restore_best_weights 语义

| 字段 | 内容 |
|---|---|
| 规则 | `mode=min/max` 与 `min_delta` 共同决定 `is_better`；只有连续 `patience` 次不改善才停；`restore_best_weights=True` 时在改善时保存权重快照，停止时按 `内存快照 → resume 后磁盘 work_dir/checkpoints/best.pt` 恢复（都失败显式 warning，不得静默保留最后权重）。恢复一律作用在**未包装**模型：剥离 `module.`/`_orig_mod.` 前缀并归一化 key，无匹配键必须明确报错而不是静默零加载；rank0 恢复后在 `on_train_end` 把完整 state_dict 广播到其它 rank。 |
| 原因 | 「没有恢复」会让人以为拿到 best 模型，实际用最后一轮权重；DDP/compile 包装前缀让 `strict=False` 加载静默零命中、非 rank0 不恢复会让各 rank 权重分叉；静默失败是最危险的失败方式。 |
| 代码位置 | 实现：`dvisionix/training/callbacks/early_stopping.py:18,61-79`（构造/is_better/patience）、`:150-200`（剥包装 + 归一化加载）、`:218-277`（rank0 广播完整状态）；状态持久化 `:280-300`。消费：`trainer.py` 广播停止、`build_callbacks` 装配 `training/builder.py:33-44`。 |
| 检查方式 | `tests/test_training/test_early_stopping_restore.py`（DDP 包装/compile 包装/无包装恢复、无匹配键明确报错、内存快照 compile、单进程 noop、CPU gloo 2 rank 同步）；`tests/test_training/test_stage3.py`（状态往返）。 |
| 违反后果 | 最终报告用错模型；DDP 下各 rank 权重分叉（`BUG-029` fixed@440e43a：非 rank0 不恢复、compile 包装下 load 失配）。 |
| 关联 | `DR-TRAIN-01/03/12`、`DR-ART-08`；`BUG-029`（fixed）、`ADR-0013`。 |

### DR-TRAIN-05 EMA 只浮点张量、验证期换入/恢复、resume 保留影子并随模型设备、save_final 导出 CPU float

| 字段 | 内容 |
|---|---|
| 规则 | EMA 只为浮点参数/浮点 buffer 建影子（整型 buffer 跳过），影子统一保持 `float32`；每个更新点用**原地**运算 `shadow = decay*shadow + (1-decay)*param`；`on_validation_begin` 换入 EMA 权重、`on_validation_end` 恢复原权重；resume 时保留已恢复的影子（不得重建），且影子必须随当前模型张量的**设备**重建引用对（设备漂移时在 `on_batch_end` 自愈）；`save_final=True` 且存在 `work_dir` 时导出 `ema_last.pt`——**恒为 CPU float state_dict**（与训练设备无关，可 `weights_only=True` 直接加载）。 |
| 原因 | 整型 buffer 是计数器；非原地更新每步多分配大量显存；重建影子等于每次续训清零 EMA；CPU checkpoint 恢复后模型可能在 CUDA，影子不搬设备会在首个 batch 的原地 `add_` 上 device mismatch；导出物必须设备无关才能跨机器复用。 |
| 代码位置 | 实现：`dvisionix/training/callbacks/ema.py:51-85`（只浮点 + 引用对缓存）、`:87-104`（`_rebuild_pairs`：影子随模型设备、保持 float32）、`:106-134`（原地更新 + 设备漂移自愈）、`:136-150`（换入/恢复）、`:152-160`（save_final 导出 `.float().cpu()`）、`:162-179`（状态序列化）。消费：`trainer.py:768-778`（验证 begin/end 钩子）、`:1163`（checkpoint 一律先加载到 CPU）。 |
| 检查方式 | `tests/test_training/test_ema_contract.py`（契约用例，含 `test_resume_moves_cpu_shadow_to_cuda_model`、`test_on_batch_end_heals_device_mismatch_defensively`、`test_save_final_exports_cpu_tensors`）；`tests/test_training/test_ema_cuda_resume.py::test_ema_gpu_resume_runs_batches_after_cpu_checkpoint`（真实 Trainer GPU save→resume，需 GPU）。 |
| 违反后果 | EMA 权重未参与验证 → best 选择错误；GPU+resume 直接崩溃（`BUG-004` fixed@3ffe6cc：影子随模型设备后修复）；累积窗口内按 micro-batch 更新等效 `decay^accum`（`BUG-034` 仍 open）；`ema_last.pt` 无 rank0 守卫（`BUG-055` 仍 open）。 |
| 关联 | `DR-TRAIN-01/13`、`DR-ART-06`；`BUG-004`（fixed）、`BUG-034`、`BUG-055`。 |

### DR-TRAIN-06 梯度累积分母=窗口实际长度

| 字段 | 内容 |
|---|---|
| 规则 | `accumulate_grad_batches=N` 时，每个 micro-batch 的 loss 必须除以**它所在累积窗口的实际长度**（`min(N, total_batches - window_start)`），而不是固定除 N，也不是除「到末尾的剩余 batch 数」；窗口末尾不足 N 也要在最后一个 batch 触发一次 `optimizer.step()`。 |
| 原因 | 固定除 N 会让尾窗梯度被系统性低估；除剩余数会让满窗的最后一个 batch 被误当尾窗。两者都让梯度尺度随 batch 数漂移。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:722`（loss/divisor）、`:739-753`（`_accumulation_divisor`）、`:726-730`（窗口末 step）。消费：`self.accumulate_grad_batches = max(1, int(...))`（`:349`）。 |
| 检查方式 | `tests/test_training/test_trainer.py`（训练循环用例）；大 batch 等效性无专门门禁。 |
| 违反后果 | 梯度尺度错误 → loss 曲线与学习率口径不可比。 |
| 关联 | `DR-TRAIN-08`、`DR-TRAIN-13`。 |

### DR-TRAIN-07 DDP sampler/drop_last/val 空 raise/set_epoch

| 字段 | 内容 |
|---|---|
| 规则 | DDP 下 train/val loader 都替换为 `DistributedSampler`；train `shuffle=True`、val `shuffle=False`；DataLoader `drop_last=True` 保证各 rank 批数一致；每个 epoch 对 sampler 调 `set_epoch`；val 在每个 rank 上批数为 0（数据不足 `world_size*batch_size`）时必须立即 `RuntimeError`，不得静默跑空验证。 |
| 原因 | 批数不一致会让 `all_gather` 死锁；val 为空会产出全 0 指标、best.pt 永不产出却不报错。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:497-524`（`_make_distributed_loader` + `drop_last=True`）、`:526-532`（`_set_sampler_epoch`）、`:594-605`（val 空 raise）、`:617`（epoch 循环调用 set_epoch）。消费：`_evaluate` 走同一 val loader（`:755-786`）。 |
| 检查方式 | `tests/test_training/test_ddp_cpu.py`（CPU gloo 2 进程）；val 空分支无专门用例。 |
| 违反后果 | 死锁或全 0 指标；另外 `DistributedSampler` 自身 `drop_last=False` 会 padding 复制样本，使 val 口径偏移（`BUG-032`）。 |
| 关联 | `DR-TRAIN-01/13`、`DR-TRAIN-09`；`BUG-032`。 |

### DR-TRAIN-08 seed 策略（入口 seed、各 rank 模型初始化一致、数据顺序不同）

| 字段 | 内容 |
|---|---|
| 规则 | 入口在构建 task/transforms/data/model **之前**调用 `set_seed(training.seed)`（默认 42），使所有 rank 的模型初始化与数据准备一致；`fit()` 开头再 `set_seed(seed + rank)`，让各 rank 的随机增广/采样顺序不同；`set_seed` 必须同时设置 random/numpy/torch/cuda 并固定 cudnn 行为。 |
| 原因 | 若在 `fit()` 才 seed，各 rank 的模型初始化依赖进程启动时序 → DDP 权重开局分叉；若各 rank 完全同序，数据增广重复。 |
| 代码位置 | 实现：`tools/train.py:360-361`（入口 seed）、`:371-378`（seed 之后才 build task/data/model）；`training/trainer.py:563-564`（`seed + rank`）；`utils/device.py:92-111`（`set_seed` 内容）。消费：DDP 数据顺序由 sampler 决定（`DR-TRAIN-07`）。 |
| 检查方式 | `tests/test_training/test_ddp_smoke.py`（GPU 多卡，CI 跳过）；`test_ddp_cpu.py` 用确定性数据集规避随机性。 |
| 违反后果 | 多卡下不可复现、各 rank 权重不同步；resume 后 RNG 状态与 worker RNG 不完整（`BUG-033`）。 |
| 关联 | `DR-TRAIN-06/09`、`DR-CFG-07`；`BUG-033`。 |

### DR-TRAIN-09 workdir 优先级与命名（时间戳-哈希 / torchrun 确定性哈希）

| 字段 | 内容 |
|---|---|
| 规则 | workdir 解析顺序：`--work-dir`（CLI）> 配置 `work_dir` > `DVISIONIX_WORK_DIR` 环境变量 > `~/dvisionix_runs`；非 resume 时目录名为 `<experiment_name>/<YYYYmmdd-HHMMSS>-<hash8>`；torchrun（`RANK`/`WORLD_SIZE` 且 world>1）下目录名**只用**配置哈希（不带时间戳），保证各 rank 落到同一目录；`resume` 取 `auto` / `latest` 时直接复用最近的 run 目录。 |
| 原因 | 时间戳在各 rank 独立执行时会跨秒分叉，导致 checkpoint/日志/history 分家；产物必须在代码库外。 |
| 代码位置 | 实现：`dvisionix/training/workdir.py:19-23`（默认根）、`:26-41`（rank 探测）、`:44-81`（优先级与命名）、`:94-117`（找最近 run）、`:120-149`（`find_checkpoint`）。消费：`tools/train.py:355-358`（解析 + dump resolved）。 |
| 检查方式 | `tests/test_training/test_workdir_resume.py:41-80`（默认在库外、优先级、resume 定位）、`tests/test_training/test_reliability_fixes.py:98-138`。 |
| 违反后果 | 多卡产物写散、`resume auto` 找不到 checkpoint；产物误入库。 |
| 关联 | `DR-CFG-05/06`、`DR-ART-01`。 |

### DR-TRAIN-10 checkpoint schema 与版本拒绝（v2 新增 history 持久化）

| 字段 | 内容 |
|---|---|
| 规则 | 完整 checkpoint 必须含 `schema_version`（结构变更时递增；当前 **v2**）、`epoch`、`global_step`、`model_state_dict`（未包装、纯张量）、`optimizer_state_dict`、`rng_state`，并按需含 scheduler/scaler/callbacks/task 状态、`history`/`history_epochs`（每条历史行及其**绝对 epoch**）与元信息（task_type/model_type/config_hash）；`schema_version` 高于当前支持版本必须拒绝加载；缺 `schema_version` 的旧格式允许加载但发 `DeprecationWarning`；缺 `model_state_dict`/`epoch` 等字段的「伪 checkpoint」必须拒绝。v1 旧 checkpoint 可读：无 `history`/`history_epochs` 时视为空历史（恢复后历史行从 `saved_epoch` 之后累计），不报错。 |
| 原因 | 按错误结构解出一份「看似正常的训练状态」比直接报错危险得多；版本号让结构变化可被明确拒绝。历史不持久化会让 resume 后的 `history.csv`/`best_epoch` 不可追溯（`BUG-028`）。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:42-45`（`CHECKPOINT_SCHEMA_VERSION=2`）、`:1009-1063`（history 解析/恢复与绝对 epoch 映射）、`:1065-1110`（保存字段 + `_checkpoint_meta`）、`:1129-1145`（版本校验）、`:1159-1210`（加载与结构校验）、`:1259-1311`（`best_metrics.csv` 绝对 epoch）、`:1313-1335`（`history.csv` 合并写盘）。消费：`tools/infer.py`、`tools/export.py` 的 `--trusted` 安全开关。 |
| 检查方式 | `tests/test_training/test_checkpoint_contract.py`（元信息、高版本拒绝、纯 state_dict 拒绝）；`tests/test_training/test_resume_history.py`（save→resume→再训：`history.csv` 行数=前+后、`best_epoch` 为绝对 epoch、旧 checkpoint 缺 history 字段兼容）。 |
| 违反后果 | resume 静默错位/崩溃；`infer/export` 误把完整 checkpoint 当权重；resume 后历史被覆盖或 `best_epoch` 变相对下标（`BUG-028` fixed@b4a046f）。 |
| 关联 | `DR-TRAIN-11/12`、`DR-ART-03/08`；`BUG-028`（fixed）、`ADR-0013`。 |

### DR-TRAIN-11 resume 一致性校验（config_hash/task_type/model_type）

| 字段 | 内容 |
|---|---|
| 规则 | resume 加载后、恢复状态前必须校验：`task_type` 与 `model_type` 不一致直接拒绝；`config_hash` 不一致默认拒绝，确需续训必须显式传 `allow_config_mismatch=True`；比较对象是「解析后配置的确定性哈希」（`hash_config`，sha1 前 8 位）。 |
| 原因 | 形状兼容但语义不同的权重加载会「成功」，产生无意义结果；配置哈希把「同配置」变成可机械判断的条件。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:1000-1014`（`_verify_checkpoint_meta`）、`:1073-1075`（调用点）、`:963-971`（写入元信息）；哈希来源 `training/builder.py:98`（`config_hash=hash_config(cfg)`）、`training/workdir.py:84-91`。消费：`tools/train.py:351-356`（resume 解析）。 |
| 检查方式 | `tests/test_training/test_checkpoint_contract.py:79-112`（hash/task/model 三组拒绝 + 显式放行）。 |
| 违反后果 | 静默用错权重续训；或合法 resume 被误拒（见 `DR-CFG-05` 的 `resume` 键入哈希坑）。 |
| 关联 | `DR-TRAIN-10/12`、`DR-CFG-05`。 |

### DR-TRAIN-12 包装前缀剥离/补回

| 字段 | 内容 |
|---|---|
| 规则 | `save_checkpoint` 必须保存 `_unwrap_module(model)`（DDP 的 `module.` / compile 的 `_orig_mod.` 已剥离）的 `state_dict`；加载时对历史/跨模式 checkpoint 先尝试原键，再剥离前缀，再补前缀，都不匹配时交给 `load_state_dict` 报真实缺失/多余键；`load_backbone` 同样先剥前缀再按 `backbone.` 匹配。 |
| 原因 | 前缀失配会让 `strict=True` 报 Missing/Unexpected keys，而元信息校验因为特意 unwrap 过反而通过，报错极具误导性；`load_backbone` 失配还会静默一个权重都不加载。 |
| 代码位置 | 实现：`dvisionix/training/checkpoint.py:15-32`（`strip_wrapper_prefixes`）、`:69-79`（`load_backbone` 先剥）；`trainer.py:84-110`（`_normalise_state_dict` 三种兼容）、`:938-941`（保存侧 unwrap）、`:1087-1093`（加载侧对齐）。消费：`EMA`/`EarlyStopping` 也复用同一函数（`callbacks/early_stopping.py:107-110`）。 |
| 检查方式 | `tests/test_training/test_reliability_fixes.py:228-283`（保存未包装键、加载带前缀 state、load_backbone 剥离）。 |
| 违反后果 | 跨模式续训失败或静默不加载；EMA/早停恢复失配。 |
| 关联 | `DR-TRAIN-10/11`、`DR-MODEL-12`。 |

### DR-TRAIN-13 DDP 验证标量全局按样本加权、scheduler rank0 step + 广播（train_* 分片遗留 TD-034）

| 字段 | 内容 |
|---|---|
| 规则 | DDP 下 epoch 级**验证**标量（`val_loss` 及验证步分项）必须按**样本数加权** all-gather 成全局值，且所有 rank 拿到同一份结果后再求均值，用于日志/best/早停/plateau；scheduler 只允许 rank0 `step(monitor)`/`step()`，之后把各 param group 的 LR 与可序列化的 scheduler `state_dict` 广播给其它 rank（非 rank0 不 step）。`train_*` epoch 标量当前仍由各 rank 本地分片累计（修复范围外，`TD-034`）。 |
| 原因 | 若各 rank 数据量/难度不同，rank0 分片 loss 不等于全局 loss：best checkpoint 与早停会基于分片值，历史多卡曲线与单卡不可比；各 rank 独立 `scheduler.step()` 在带 `monitor`/`epoch` 语义的调度器上可静默分叉 LR 与权重，而 rank≠0 的任务指标本就不完整。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:290-323`（`_gather_scalar_stats`：加权 sum+count all-gather）、`:858-900`（`_evaluate` 聚合全局值后再求均值）、`:533-591`（`_broadcast_scheduler_state`：rank0 step 后广播 LR + scheduler 状态）、`:734-748`（DDP 下仅 rank0 step）；遗留：`:798-845`（`_run_epoch` 训练循环本地累计）、`:961-983`（`_accumulate_step_logs`）→ `TD-034`。 |
| 检查方式 | `tests/test_training/test_ddp_cpu.py`（CPU gloo 2 进程）的 `test_distributed_validation_loss_is_global`、`test_fit_history_val_loss_is_global`、`test_scheduler_lr_stays_in_sync_when_monitors_diverge`、`test_scheduler_lr_stays_in_sync_with_consistent_plateau_monitor`；`tests/test_training/test_ddp_validation_decode.py` 覆盖包装模型验证步。 |
| 违反后果 | 回退该修复会让多卡 best/早停/曲线基于 rank0 分片（历史结果不可比，`BUG-002`）并让 LR/优化器状态静默分叉（`BUG-003`）；另注意：旧文档「rank≠0 的 `val_*` 恒为 0」只对**任务指标**成立，`val_loss` 等标量现在已是全局值而非分片/0（`BUG-054` 的文档口径需按此修正）。 |
| 关联 | `DR-TRAIN-01/03/05/07`、`DR-ART-02/03`；`BUG-002`、`BUG-003`（均 fixed）、`BUG-054`、`TD-034`；`ADR-0012`。 |

### DR-TRAIN-14 契约校验时机与构造顺序。

| 字段 | 内容 |
|---|---|
| 规则 | 入口构造顺序固定为 config → task → transforms（由 task 提供）→ data → model → trainer；`Trainer.fit()` 必须在 DDP/compile 包装**之前**调用 `check_task_model`/`check_task_data`（拿到用户真实模型与数据集），并在**首个训练 batch**调用一次 `check_batch_fields`；入口必填键（`task_type`、`model.num_classes`、`training.num_epochs`，多任务分类免 `num_classes`）在构建任何组件前校验。 |
| 原因 | 错配（如分割任务配分类模型、DVX data_type 与任务不符）应在消耗数据/显存前失败；包装后再校验拿到的是 `DistributedDataParallel` 对象，类名与能力声明都会失真。 |
| 代码位置 | 实现：`tools/train.py:342-349`（必填键 + schema 告警）、`:371-398`（构造顺序注释与调用）；`training/trainer.py:568-576`（包装前校验）、`:712-717`（首个 batch 字段校验）；`training/contract.py:71-169`（task/model/num_classes）、`:172-203`（data_type）、`:206-237`（batch 字段）。 |
| 检查方式 | `tests/test_training/test_contracts.py:548`（`test_fit_rejects_mismatch_before_model_wrap`）及 task/model/data/batch 四类用例；E2E 门禁验证真实配置全链路。 |
| 违反后果 | 错配到很晚才暴露（甚至静默跑错），浪费算力；包装后校验误报/漏报。 |
| 关联 | `DR-DATA-02/11`、`DR-CFG-07`、`ADR-0005`（三级契约）。 |

## 3. 与其他规则的关系

- **上游**：`DR-CFG-*` 决定 Trainer 能读到哪些键；`DR-DATA-*` 决定 dataset 暴露的 `data_type`/`num_classes`，被 `DR-TRAIN-14` 消费。
- **下游**：`DR-ART-*` 是 Trainer 的产物契约——本页规定「何时/由谁写」，产物格式见 `artifact-contract.md`；`DR-MODEL-*` 规定 Task 能依赖的模型能力。
- **模型契约交叉**：`DR-MODEL-03`（decode）与 `DR-MODEL-05`（needs_batch）在 DDP/compile 包装下不再失效（任务侧 `_unwrap_model`，`BUG-001` fixed@6668fe4），否则会直接污染 `DR-TRAIN-02` 的 val 指标；`DR-TRAIN-13` 的 `train_*` 分片遗留（`TD-034`）仍需在后续批次处理。
- **P1 批次契约变化**：`DR-TRAIN-04`（早停恢复链/rank0 广播，`BUG-029` fixed@440e43a）与 `DR-TRAIN-10`（checkpoint v2 + history 绝对 epoch，`BUG-028` fixed@b4a046f）现已生效；`BUG-030`（`metrics`/`loss` 配置形态）与 `BUG-036`（`LinearEvalTask` 默认指标）也已修复，分别影响任务构建与 monitor 产出，见 `docs/contracts/05-training.md`。
- **数字口径**：本页不写测试数/覆盖率数字，基线统一见 [docs/todo/status.md](../todo/status.md)。
- **已知文档冲突（历史，均已修正/不得作为当前依据）**：`docs/logging.md:44-47` 的「rank≠0 的 `val_*` 恒为 0」只对**任务指标**成立（`val_loss` 等验证标量自 v2.0.2 起是全局按样本加权值，`BUG-054`）；`docs/quick_start.md:64` 把 EMA 配置键写成 `training.callbacks`，实际键是 `training.ema`（`BUG-054`）；`docs/training_contracts.md:476` 声称 DDP 必须 2+ CUDA 卡，实际 CPU gloo 双进程也可验证（`BUG-054`）。
