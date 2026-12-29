# 训练语义规则（training-semantics）

> 状态: 生效
> 受众: agent
> 更新触发: 修改 `Trainer`/`BaseTask`/回调/checkpoint/resume/workdir/分布式行为时必须同步本页
> 相关: `DR-TRAIN-01`–`DR-TRAIN-15`、`ADR-0005`、`ADR-0009`、`ADR-0012`、`ADR-0013`、`ADR-0015`、`ADR-0019`、`TD-034`/`TD-043`/`TD-044`/`TD-048`/`TD-051`、`BUG-028`/`029`/`032`~`036`/`054`/`055`（fixed）、`BUG-056`/`057`/`064`/`070`（open）、[docs/README.md](../README.md)

训练语义是「跑起来看起来正常、结果却不可信」的高发区：指标口径、rank0 归属、seed/RNG、resume 一致性、DDP 采样与调度器粒度都属于隐性契约。本页把 `Trainer` 的生命周期与这些契约显性化；`DR-TRAIN-05` 与 `DR-TRAIN-13` 已在 v2.0.2 正确性批次变为**生效**（`ADR-0012`），`DR-TRAIN-04/10` 在 v2.1 P1 批次补齐恢复链与 schema v2（`BUG-029`/`BUG-028` fixed，`ADR-0013`）。

**P2 批次（`ADR-0015`，已随 v2.0.3 本地发布）重写了本页 7 条规则的现状口径**：`DR-TRAIN-01`（`ema_last.pt` rank0 写盘已生效，`BUG-055` fixed@bd419ec）、`DR-TRAIN-03`（plateau 缺 monitor 构建期 `ConfigError`；非 plateau 忽略继承 monitor；已配 monitor 缺键 warning+跳过，`BUG-035` fixed@d346e18）、`DR-TRAIN-05`（EMA 仅优化步更新；`ema_last.pt` 仅 rank0 原子写盘 + barrier，`BUG-034`/`055`）、`DR-TRAIN-07`（`DistributedSampler(drop_last=True)` + DataLoader `drop_last=True`；不复制样本、每 epoch 丢尾、val 覆盖子集加权，`BUG-032` fixed@924e940）、`DR-TRAIN-08`（`(seed, 绝对 epoch, rank)` 派生 loader/worker 种子；`persistent_workers` 降级；`rng_state.per_rank` 按 rank 存/取，`BUG-033` fixed@d70d008）、`DR-TRAIN-10`（checkpoint schema 仍 v2，`rng_state` 嵌套 `per_rank` 扩展）、`DR-TRAIN-13`（step 级 `one_cycle` 每优化步 rank0 step + 广播；`train_*` 分片遗留 `TD-034`）与 `DR-TRAIN-14`（DDP loader 重建提前到 `configure_optimizers` 前，`task.scheduler_context` 推导 `total_steps`）。**`DR-TRAIN-09`/`11`/`12` 语义未变**；`DR-TRAIN-06` 未变。状态上 13 条生效、1 条**待修**（`DR-TRAIN-05`→`BUG-057` open）；仍 open 的缺口映射见 §1.3。

## 1. 规则总表

### 1.1 `Trainer` 单 epoch 时序（规则的载体）

`fit()`（`training/trainer.py:620-820`）的固定顺序决定了很多规则：

1. `set_seed(seed + rank)` → 契约校验（`check_task_model/check_task_data`，在 DDP/compile 包装**之前**）→ 包装模型（compile 安全外壳 + DDP）→ **构建 DistributedSampler（train/val，`drop_last=True`）+ val 每 rank 批数为 0 检查** → 写 `task.scheduler_context`（epochs + steps_per_epoch）→ 构建 optimizer/scheduler → 可选 resume（v2 checkpoint 同时恢复 `history`/`history_epochs` 与按 rank 的 `rng_state.per_rank`）。
2. 每个 epoch：`set_epoch(绝对 epoch)` + 派生本 epoch loader/worker 种子 → `on_epoch_begin` → train 循环（首个训练 batch 做字段校验；每个优化步后 `optimizer_stepped=True`，`one_cycle` 由 rank0 step + 广播；累积窗口内 micro-batch 为 False）→ val 循环（`_evaluate`：先置 `optimizer_stepped=False`，内部 `on_validation_begin/end` + 一次 `on_validation_epoch_end`）→ 拼 `train_*`/`val_*` 日志 → **epoch 级 scheduler** step（rank0；monitor 缺键 warning + 跳过；随后广播 LR/状态；step 级 `one_cycle` 已在优化步后 step，这里不再 step）→ 追加 `history` → rank0 写 JSONL/TB → **各 rank 采集 RNG 快照** → `on_epoch_end`（checkpoint/early-stop）→ 广播 `stop_training`。
3. 训练结束：`on_train_end`（EMA 仅 rank0 原子写 `ema_last.pt` + barrier；早停 rank0 恢复后广播权重）→ 写 `history.csv`/`best_metrics.csv`（rank0；resume 时 history 为「前 + 后」合并、`best_epoch` 为绝对 epoch）→ `train_end` 事件。

**P2 新增的 compile 运行期回退**（不属独立 DR，由 `contracts/05-training.md` 约束）：构造期 compile 失败 → 告警降级普通模型；运行期**前向**失败由 `_CompiledFallbackModule.forward` 原地回退 eager 并重试；**首步 backward** 失败（非 DDP 且累积窗口尚无梯度）zero_grad 后回退重试；DDP 或累积窗口中途失败 → 切 eager 并抛带 hint 的 `RuntimeError` 中止本次训练（`BUG-035` fixed@d346e18；覆盖范围遗留 `TD-048`）。

### 1.2 规则总表

| ID | 规则（可执行判断） | 原因 | 代码位置 | 检查方式 | 状态 |
|---|---|---|---|---|---|
| `DR-TRAIN-01` | rank0 专属：写盘（含 `ema_last.pt`/`best.onnx`）/早停决策/epoch 末广播/step 级 scheduler step | 非 rank0 指标不完整，多进程写会交错/损坏；各 rank 独立停机会 hang | `trainer.py:590-622,973-986,1521-1530,1744-1810`；`callbacks/ema.py:162-252`；`tools/train.py:752-775` | `tests/test_training/test_ddp_correctness.py`、`tests/test_training/test_ema_last_rank0.py`、`tests/test_export/test_export_best_onnx_ddp.py` | 生效（`BUG-055` fixed@bd419ec） |
| `DR-TRAIN-02` | epoch 日志必须带 `train_`/`val_` 前缀；`on_validation_epoch_end` 每 epoch 只调一次；非标量指标展开 | 前缀是 monitor/历史列的唯一命名；二次调用会把正确值覆盖成 0 | `trainer.py:60-81,722-727,897` | `tests/test_training/test_evaluator_contract.py` | 生效 |
| `DR-TRAIN-03` | monitor 键必须真实存在于 epoch 日志：plateau 调度器缺 `monitor` **构建期 `ConfigError`**；非 plateau 忽略继承 `monitor`；已配 `monitor` 但缺键 → warning + 跳过 step；best/早停仍按 monitor 键选择（缺键则不产出/不触发） | 拼错键若静默失效会让人误以为 best/早停/调度已生效；构建期校验把错误提前到装配 | `training/optim/schedulers.py:249-320`；`trainer.py:953-975`；`callbacks/checkpoint.py:42-50`；`callbacks/early_stopping.py:49-51` | `tests/test_training/test_scheduler_semantics.py`、`tests/test_training/test_trainer.py`、人工评审配置 | 生效（`BUG-035` fixed@d346e18；`BUG-036` fixed@5036eb9；`BUG-069` task 段未校验） |
| `DR-TRAIN-04` | 早停：patience 次无改善（`min_delta` 判定）才停；`restore_best_weights` 链=内存快照 → resume 后磁盘 `work_dir/checkpoints/best.pt`（都失败显式 warning）；恢复作用在未包装模型（剥 `module.`/`_orig_mod.` 前缀），rank0 `on_train_end` 广播完整 state_dict 到其它 rank | 恢复语义错会让最终模型不是 best；DDP/compile 下包装前缀会让加载静默零命中、非 rank0 不恢复会造成权重分叉 | `callbacks/early_stopping.py:18,61-79,150-200,218-277` | `tests/test_training/test_early_stopping_restore.py`（DDP/compile/无包装/无匹配键报错/单进程 noop/gloo 2 rank 同步） | 生效（`BUG-029` fixed@440e43a） |
| `DR-TRAIN-05` | EMA 只维护浮点张量、**仅在 `optimizer_stepped` 的优化步更新**（`accum=1` 与旧一致、`accum>1` 窗口改变、验证不更新）、验证期换入/恢复、resume 保留影子并随模型设备重建、`save_final` 仅 rank0 原子写 **CPU float** `ema_last.pt`（DDP barrier；DDP 产物键含 `module.` 前缀） | 整型 buffer 做 EMA 无意义；按 micro-batch 更新等效 `decay^accum`；验证更新或重建影子会污染续训状态；多 rank 并发写损坏产物 | `callbacks/ema.py:51-143,145-160,162-252`；`trainer.py:524,1043-1078,1163-1180` | `tests/test_training/test_ema_contract.py`、`tests/test_training/test_ema_accumulate.py`、`tests/test_training/test_ema_last_rank0.py`、`tests/test_training/test_ema_cuda_resume.py`（GPU） | **待修**（跨模式 resume / DDP `validate(raw_model)` 影子对齐全景 → `BUG-057` open；同模式、仅优化步更新、`ema_last.pt` rank0 原子写已生效：`BUG-004` fixed@3ffe6cc、`BUG-034` fixed@efd57b7、`BUG-055` fixed@bd419ec） |
| `DR-TRAIN-06` | 梯度累积分母 = 当前累积窗口的**实际长度** | 尾窗不足时除以 accum 会系统性低估梯度 | `trainer.py:722,739-753` | `tests/test_training/test_trainer.py` | 生效 |
| `DR-TRAIN-07` | DDP：`DistributedSampler(drop_last=True, seed=training.seed)` + DataLoader `drop_last=True`（不复制样本、每 epoch 丢尾 `N % world_size`；val 指标基于覆盖子集、`val_loss` 按实际样本数加权）；val 每 rank 批数为 0 直接报错；每 epoch `set_epoch` 用绝对 epoch | 各 rank 批数不一致会死锁；padding 复制样本会让训练重复采样、val 指标口径偏移；val 空会静默产出全 0 指标 | `trainer.py:682-734,881-899,927-928` | `tests/test_training/test_ddp_sampler.py`、`test_ddp_cpu.py`、`tests/test_training/test_ddp_correctness.py` | 生效（`BUG-032` fixed@924e940；尾样本/val 子集遗留 `TD-051`） |
| `DR-TRAIN-08` | seed：入口先 `set_seed(seed)` 建数据/模型（各 rank 初始化一致），`fit()` 内再 `set_seed(seed+rank)`；`seed` 非空时每 epoch loader/RandomSampler generator 由 `(seed, 绝对 epoch, rank, tag)` 派生、worker 种子由 `torch.initial_seed()` 派生、`persistent_workers` 禁用并告警、DDP sampler seed=`training.seed`；checkpoint `rng_state.per_rank` 按 rank 存/取（旧扁平格式兼容）；`seed=None` 不承诺逐位复现 | 各 rank 模型必须同初始化；数据顺序/增广必须可复现且 resume 与连续训练一致 | `tools/train.py:360-361` 邻域（入口 seed）；`trainer.py:88-122,736-797,881-899,1353-1462`；`utils/device.py:92-111` | `tests/test_training/test_resume_rng.py`、`tests/test_training/test_ddp_smoke.py`（GPU） | 生效（`BUG-033` fixed@d70d008；残余限制 `TD-043`、`BUG-057` open） |
| `DR-TRAIN-09` | workdir 优先级 `--work-dir` > `work_dir` 配置 > `DVISIONIX_WORK_DIR`/`~/dvisionix_runs`；目录名「时间戳-配置哈希」，torchrun 下用确定性哈希 | 各 rank 时间戳不同会把产物写散 | `training/workdir.py:19-23,26-41,44-81` | `tests/test_training/test_workdir_resume.py` | 生效 |
| `DR-TRAIN-10` | checkpoint 必须含 `schema_version`（当前 **v2**：新增 `history`/`history_epochs`；P2 的 `rng_state.per_rank` 嵌套属结构扩展但 schema **仍 v2**）；结构变更递增；高版本拒绝加载；字段缺失/结构不符报错；v1 旧 checkpoint 可读（历史置空） | 按错误结构解出「看似正常」的训练状态最危险；历史/逐 rank RNG 不在 checkpoint 里会让 resume 后产物与随机流不可追溯 | `trainer.py:42-45,1340-1462,1521-1615,1616-1730,1744-1810` | `tests/test_training/test_checkpoint_contract.py`、`tests/test_training/test_resume_history.py`、`tests/test_training/test_resume_rng.py` | 生效（`BUG-028` fixed@b4a046f、`BUG-033` fixed@d70d008；one_cycle resume 限制 `TD-044`） |
| `DR-TRAIN-11` | resume 前校验 `task_type`/`model_type`/`config_hash`，不一致默认拒绝（需显式 `allow_config_mismatch`） | 跨任务/跨配置续训会静默加载语义不同的权重 | `trainer.py:1000-1014,1073-1075`；`training/builder.py:98` | `test_checkpoint_contract.py`（hash/task/model 三组） | 生效 |
| `DR-TRAIN-12` | 保存未包装 state_dict；加载时剥离/补回 `module.`/`_orig_mod.` 前缀 | DDP/compile 前缀会让跨模式续训与 backbone 加载失配 | `training/checkpoint.py:15-32,84-110`；`trainer.py:938-941,1087-1093` | `test_reliability_fixes.py`（unwrapped keys 用例） | 生效 |
| `DR-TRAIN-13` | DDP 下**验证标量**必须按样本数加权 all-gather 成全局值（各 rank 一致）；scheduler 只能 rank0 step 并广播 LR/scheduler 状态（epoch 级在 epoch 末、**step 级 `one_cycle` 在每个优化步后**）；`train_*` epoch 标量仍为各 rank 本地分片（遗留 `TD-034`）；DDP 验证 gather 整批全分辨率预测的内存峰值待优化（`BUG-064` open） | best/早停/曲线必须基于全局验证口径；各 rank 独立 step 会让 LR/状态静默分叉 | `trainer.py:361-391,622-670,953-975,1069-1078,1198-1207` | `tests/test_training/test_ddp_cpu.py`、`tests/test_training/test_scheduler_semantics.py`、`tests/test_training/test_ddp_sampler.py` | 生效（`BUG-002/003` fixed@37bc823/fd22146、`BUG-035` fixed@d346e18；`train_*` → `TD-034`、`BUG-064` open） |
| `DR-TRAIN-14` | 契约校验时机：config → task → transforms → data → model → trainer；模型/数据契约在包装前，batch 字段在首个训练 batch；入口必填键在构建前校验；DDP loader 重建提前到 `configure_optimizers` 前（`task.scheduler_context`） | 错配要尽早、在消耗资源前失败；`one_cycle` 总步数需拿到每 rank 真实批数 | `tools/train.py:849-870,899-912`；`trainer.py:861-900,908-918`；`training/contract.py:71-237` | `tests/test_training/test_contracts.py`、E2E 门禁 | 生效 |
| `DR-TRAIN-15` | S1-T 扩展任务只在显式插件 descriptor 下启用：配置/动作/前置条件/来源在数据/模型/状态前校验；ClassPolicy 决定类别校验（none 不比较/不注入）、BatchPolicy 决定样本计数、SamplingPolicy 在步数/调度器前装配；Evaluator 全生命周期与 `Trainer.evaluate` 全量报告；扩展 DDP/不支持恢复提前拒绝；内置任务与 `Trainer.validate` 不变 | 无类别/无 image 的扩展任务不能靠全局放宽内置键；单卡末批/不同 batch/来源不匹配必须明确；不能静默回退普通采样或改训练核心 | `dvisionix/assembly.py`；`dvisionix/extensions.py`；`trainer.py`；`training/contract.py`；`config/schema.py` | `tests/test_training/test_s1t_extensions.py`、`test_s1t_pair_task.py`、`test_s1t_contract_bridge.py`；仓外 `delivery-evidence/S1/T/implementation/ac01/` | 生效（S1-T / AC-01 已批准范围已独立通过；见 `ADR-0019`） |

### 1.3 P2 后未决缺口（open，映射到规则/契约）

> P2 批次后 15 条规则中 14 条「生效」、1 条**待修**（`DR-TRAIN-05`→`BUG-057` open）；`DR-TRAIN-01/03/05/07/08/10/13/14` 已按新语义重写；S1-T 新增 `DR-TRAIN-15`（已随 S1-T 获批范围独立通过，见 `ADR-0019`）。以下新登记缺陷（`docs/todo/bugs.md` §5，2026-12-15 排查，**open/暂缓**）确属未修边界，修复前不得在文档/测试中宣称已覆盖：

| 缺口 | 现象 | 关联规则/契约 | 状态 |
|---|---|---|---|
| `BUG-056` | `LinearEvalTask` 在 DDP/`torch.compile` 包装模型下直接访问 `model.backbone` 崩（`configure_optimizers`/`_features`/step） | `DR-MODEL-03/05` 邻域、`C-TRAIN-03` | open（P1） |
| `BUG-057` | EMA 跨模式 resume（DDP↔单卡、compile↔eager）后影子键前缀不匹配 → 影子停更；DDP `validate(raw_model)` 不换入 EMA | `DR-TRAIN-05/12`、`C-TRAIN-06/10` | open（P1） |
| `BUG-064` | DDP 验证 `all_gather` 整批全分辨率预测/标签（分割显存/通信膨胀） | `DR-TRAIN-13`、`C-TRAIN-08` | open（P2） |
| `BUG-070` | 空 loader 静默（DDP train 0 步仍「完成」；单卡空 val 全 0 无报错） | `DR-TRAIN-07/13`、`C-TRAIN-05` | open（P2） |

> 另有 `TD-034`（`train_*` 仍各 rank 本地分片）、`TD-043`（seed 兼容性残余）、`TD-044`（`one_cycle` resume 需同 `num_epochs` 或显式 `total_steps`）、`TD-048`（compile 回退仅覆盖前向/首微批）、`TD-051`（drop_last 尾样本/val 子集）为**技术债**，不是规则违反；数字/测试基线以 [status.md](../todo/status.md) 为准。

## 2. 规则详情

### DR-TRAIN-01 rank0 专属写盘/早停决策/epoch 末广播（含 `ema_last.pt` 仅 rank0 写盘）

| 字段 | 内容 |
|---|---|
| 规则 | 只有 rank0 允许写 `history.csv`/`best_metrics.csv`/JSONL/TensorBoard、保存 checkpoint、**写 `ema_last.pt`**、导出 `best.onnx`/sidecar、做早停决策、执行 step 级 `one_cycle` 的 `scheduler.step()`；非 rank0 必须跳过这些动作（`ema_last.pt` 非 rank0 记 info 后跳过，`batch.pt`/`best.onnx` 非 rank0 跳过）。早停结论必须在 epoch 末从 rank0 `broadcast` 给所有 rank，保证同时退出循环。`ema_last.pt` 写盘后 DDP 所有 rank 在 `on_train_end` 做一次 barrier（rank0 写盘异常也进入 barrier，避免其它 rank 孤立等待）。 |
| 原因 | 非 rank0 的 val 任务指标为空/未聚合，写出来是全 0 的假历史；各 rank 独立决定停机会让先停的 rank 退出集合通信，其余 rank 永久 hang；`ema_last.pt` 是单份共享产物，旧实现多 rank 并发写会截断/交错损坏（`BUG-055` fixed@bd419ec 已修复：现仅 rank0 原子写盘）。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:590-591`（`_is_rank0`）、`:613-622`（`_broadcast_stop_training`）、`:953-975`（scheduler 仅 rank0 step + 广播）、`:982-986`（仅 rank0 写 JSONL/TB）、`:1521-1530`（`save_checkpoint` 守卫）、`:1744-1810`（CSV 守卫）；`callbacks/ema.py:162-179`（`_is_rank0`：优先 `Trainer._is_rank0`，无则回退 `torch.distributed`，单进程默认 True）、`:182-199`（`_sync_ranks` barrier）、`:220-252`（`on_train_end` 仅 rank0 写盘/非 rank0 info 跳过/末尾 barrier）；`tools/train.py:752-775`（`_is_rank0_process`：进程组 + torchrun `RANK`/`WORLD_SIZE` 回退）。消费：DDP 用例 `tests/test_training/test_ddp_correctness.py`、`tests/test_training/test_ema_last_rank0.py`、`tests/test_export/test_export_best_onnx_ddp.py`。 |
| 检查方式 | `tests/test_training/test_ddp_correctness.py`（rank≠0 不写 CSV + 早停广播）、`tests/test_training/test_ddp_cpu.py`、`tests/test_training/test_ema_last_rank0.py`（非 rank0 跳过、rank0 完整 CPU float、原子写保留旧产物、单进程可加载、CPU gloo 2 rank 仅 rank0 写）、`tests/test_export/test_export_best_onnx_ddp.py`。 |
| 违反后果 | 历史 CSV 全 0 或交错损坏；DDP 训练永久 hang；`ema_last.pt` 并发写损坏（`BUG-055` fixed@bd419ec 前）。DDP 产物键仍带 `module.` 前缀（既有行为；`BUG-055` 说明，`BUG-057` 进一步暴露跨模式对齐问题）。 |
| 关联 | `DR-ART-02/03/06/07`、`DR-TRAIN-05/13`；`BUG-055`（fixed@bd419ec）、`BUG-010`（fixed@5c3b316）、`BUG-057`（open）。 |

### DR-TRAIN-02 `train_`/`val_` 前缀、on_validation_epoch_end 只调一次、非标量展开

| 字段 | 内容 |
|---|---|
| 规则 | epoch 级日志键必须统一为 `train_<key>` / `val_<key>`；任务级指标由 `task.on_validation_epoch_end()` 计算，每个 epoch **只调用一次**（`_evaluate` 内），Trainer 不得在 `fit()` 里再调一次；list/tuple 型的指标（如 `per_class=True`）必须展开为 `key_0/key_1/...` 后才能进入日志，避免 `float(list)` 崩溃。 |
| 原因 | monitor、history 列、TensorBoard tag 都按该前缀匹配；第二次调用时指标累加器已被 reset，会算出全 0 并覆盖正确值；非标量直接 `float()` 会在第一个 epoch 末崩溃。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:60-81`（`_flatten_metric_values`）、`:722-727`（前缀组装 + 「不能再调用」注释）、`:897`（`avg.update(self.task.on_validation_epoch_end())`）；`tasks/base.py:136-142`（compute 后 reset）。消费：`utils/logging/training.py:66-97`。 |
| 检查方式 | `tests/test_training/test_evaluator_contract.py:139-149`（`val_accuracy` 存在且非 0）、`tests/test_training/test_reliability_fixes.py:51-95`（per-class 指标不崩、展开只作用于 list）。 |
| 违反后果 | monitor 永远匹配不到 → best.pt 不产出；历史列全 0 或训练崩溃。 |
| 关联 | `DR-TRAIN-03`、`DR-ART-02/05`；`BUG-054`（旧文档把该前缀口径描述成「裸指标」）。 |

### DR-TRAIN-03 monitor 键必须真实存在（plateau 构建期校验；缺键告警跳过；best/早停）

| 字段 | 内容 |
|---|---|
| 规则 | ① 配置里的 scheduler `monitor`（仅 plateau 族 `reduce_on_plateau`/`plateau` 需要）必须是 epoch 日志中真实存在的键（约定 `val_<metric>`，如 `val_loss`）；**缺 `monitor`（None/空串/非字符串）在 `build_scheduler` 构建期抛 `ConfigError`**；非 plateau 调度器（cosine/step/multi_step/one_cycle/linear_warmup）**忽略**继承来的 `monitor` 并返回 `None`（配置深合并会从 `base.yaml` 继承 `monitor`，不得因此报错或误调 `step(metric)`）。② 已配 `monitor` 但该 epoch 日志缺键时，`Trainer` 必须 `warning` 并**跳过本 epoch 的 `scheduler.step()`**（不得静默当「还没到」）。③ `checkpoint.monitor` / `training.early_stopping.monitor` 仍须与日志键一致：键不存在时 best.pt/`best_metrics.csv` 不产出、早停不触发（不报错，属配置责任；无机器构建期校验）。 |
| 原因 | 实现用 `logs.get(monitor)` 判 `None`：拼错键（如写 `accuracy` 而非 `val_accuracy`）会让 best/早停静默不触发；旧实现 plateau 无 monitor 时构造出 `ReduceLROnPlateau` 后在首个 epoch 末以 `TypeError` 崩溃，且对 cosine 等误调 `step(metric)`（`BUG-035`）。 |
| 代码位置 | 实现：`dvisionix/training/optim/schedulers.py:34-38,249-320`（plateau 构建期校验、非 plateau 忽略 monitor、`linear_warmup` 拒绝 plateau/one_cycle）；`trainer.py:953-975`（epoch 级 scheduler：monitor 缺键 warning + 跳过；rank0 step + 广播）、`:1069-1078`（step 级 `one_cycle` 每优化步 step）、`:1719-1742`（`_best_metrics` 找不到 monitor → None）；`callbacks/checkpoint.py:42-50`、`callbacks/early_stopping.py:49-51`（键不存在时静默不产出/不改善）。消费：默认值 `training/builder.py:26`；任务指标命名见 `DR-TRAIN-02`。 |
| 检查方式 | `tests/test_training/test_scheduler_semantics.py`（`test_plateau_without_monitor_raises_config_error_at_build_time`、`test_non_plateau_ignores_inherited_monitor` 等）；`tests/test_training/test_linear_eval_metrics.py`（`LinearEvalTask` 默认 `val_accuracy` 产出 `best.pt`）；人工评审配置 + 训练首个 epoch 后检查 `history.csv` 是否含 monitor 列。 |
| 违反后果 | best.pt 永不产出/早停永不触发（配置缺键时）；plateau 缺 monitor 在构建期被 `ConfigError` 拦截（不再首 epoch 崩溃）；旧实现 `one_cycle` 按 epoch step 的 LR 曲线错误已修（`BUG-035` fixed@d346e18）。 |
| 关联 | `DR-TRAIN-02/04`、`DR-ART-03`；`BUG-035`（fixed@d346e18）、`BUG-036`（fixed@5036eb9）、`BUG-069`（open：`task` 段未校验，scheduler/optimizer 子键 schema 不校验）。 |

### DR-TRAIN-04 早停 patience/min_delta/restore_best_weights 语义

| 字段 | 内容 |
|---|---|
| 规则 | `mode=min/max` 与 `min_delta` 共同决定 `is_better`；只有连续 `patience` 次不改善才停；`restore_best_weights=True` 时在改善时保存权重快照，停止时按 `内存快照 → resume 后磁盘 work_dir/checkpoints/best.pt` 恢复（都失败显式 warning，不得静默保留最后权重）。恢复一律作用在**未包装**模型：剥离 `module.`/`_orig_mod.` 前缀并归一化 key，无匹配键必须明确报错而不是静默零加载；rank0 恢复后在 `on_train_end` 把完整 state_dict 广播到其它 rank。 |
| 原因 | 「没有恢复」会让人以为拿到 best 模型，实际用最后一轮权重；DDP/compile 包装前缀让 `strict=False` 加载静默零命中、非 rank0 不恢复会让各 rank 权重分叉；静默失败是最危险的失败方式。 |
| 代码位置 | 实现：`dvisionix/training/callbacks/early_stopping.py:18,61-79`（构造/is_better/patience）、`:150-200`（剥包装 + 归一化加载）、`:218-277`（rank0 广播完整状态）；状态持久化 `:280-300`。消费：`trainer.py` 广播停止、`build_callbacks` 装配 `training/builder.py:33-44`。 |
| 检查方式 | `tests/test_training/test_early_stopping_restore.py`（DDP 包装/compile 包装/无包装恢复、无匹配键明确报错、内存快照 compile、单进程 noop、CPU gloo 2 rank 同步）；`tests/test_training/test_stage3.py`（状态往返）。 |
| 违反后果 | 最终报告用错模型；DDP 下各 rank 权重分叉（`BUG-029` fixed@440e43a：非 rank0 不恢复、compile 包装下 load 失配）。 |
| 关联 | `DR-TRAIN-01/03/12`、`DR-ART-08`；`BUG-029`（fixed）、`ADR-0013`。 |

### DR-TRAIN-05 EMA 只浮点张量、仅优化步更新、验证期换入/恢复、resume 保留影子并随模型设备、`save_final` 仅 rank0 原子写 CPU float

| 字段 | 内容 |
|---|---|
| 规则 | ① EMA 只为浮点参数/浮点 buffer 建影子（整型 buffer 跳过），影子统一保持 `float32`；② **仅在真正发生 `optimizer.step()` 时更新**（读取 `trainer.optimizer_stepped`：累积窗口内 micro-batch 为 False、窗口末/尾窗 step 后为 True；`accumulate_grad_batches=1` 与旧实现数值一致、`>1` 时窗口改变、更新次数==优化步数）；③ 验证不更新 EMA（`_evaluate` 开头置 `optimizer_stepped=False`，且 `on_batch_end` 仅 `mode=="train"` 更新）；④ `on_validation_begin` 换入 EMA 权重、`on_validation_end` 恢复原权重；⑤ resume 保留已恢复影子（不得重建），影子随模型张量设备重建引用对（设备漂移时 `on_batch_end` 自愈）；⑥ `save_final=True` 且存在 `work_dir` 时导出 `ema_last.pt`：**仅 rank0 写盘**（非 rank0 info 跳过；无 `Trainer._is_rank0` 时回退 `torch.distributed`/单进程默认 True）、**原子写**（临时文件 + `os.replace`，失败保留旧产物）、**恒为 CPU float state_dict**（与训练设备无关，可 `weights_only=True` 加载）、DDP 写后 barrier；DDP 下产物键仍带 `module.` 前缀。 |
| 原因 | 整型 buffer 是计数器；非原地更新每步多分配大量显存；按 micro-batch 更新等效 `decay^accum`，EMA 窗口随累积配置漂移（`BUG-034`）；重建影子等于每次续训清零 EMA；CPU checkpoint 恢复后模型可能在 CUDA，影子不搬设备会在首个 batch 原地 `add_` 上 device mismatch（`BUG-004`）；旧实现多 rank 并发写 `ema_last.pt` 会损坏文件（`BUG-055` fixed@bd419ec 已修复：现仅 rank0 原子写盘）。 |
| 代码位置 | 实现：`dvisionix/training/callbacks/ema.py:51-85`（只浮点 + 引用对缓存）、`:87-104`（`_rebuild_pairs`：影子随模型设备、保持 float32）、`:106-143`（仅 `optimizer_stepped` 更新 + 设备漂移自愈）、`:145-160`（换入/恢复）、`:162-179`（`_is_rank0`）、`:182-199`（`_sync_ranks`）、`:201-218`（原子写）、`:220-252`（`on_train_end`：仅 rank0 写盘 + barrier）、`:253-270`（状态序列化）；`trainer.py:524`（`optimizer_stepped` 状态）、`:1043-1078`（每 batch 复位/窗口末置 True）、`:1163-1180`（`_evaluate` 前置 False）、`:1687-1701` 邻域（checkpoint 加载）。消费：`trainer.py` 验证 begin/end 钩子。 |
| 检查方式 | `tests/test_training/test_ema_contract.py`（影子/更新/resume/设备、`test_save_final_exports_cpu_tensors`）、`tests/test_training/test_ema_accumulate.py`（`test_ema_updates_only_when_optimizer_stepped_flag_is_true`、`test_ema_update_count_equals_optimizer_steps`、`test_accum_1_ema_matches_per_step_reference`、`test_ddp_ema_updates_on_optimizer_steps_only`）、`tests/test_training/test_ema_last_rank0.py`（非 rank0 跳过、rank0 完整 CPU float、原子写保留旧产物、单进程可加载、CPU gloo 2 rank 仅 rank0 写）、`tests/test_training/test_ema_cuda_resume.py`（GPU）。 |
| 违反后果 | EMA 窗口随累积漂移（`BUG-034` fixed@efd57b7 前）；GPU+resume 崩溃（`BUG-004` fixed@3ffe6cc 前）；多 rank 并发写损坏 `ema_last.pt`（`BUG-055` fixed@bd419ec 前）。**规则待修部分（`BUG-057` open，P1）**：跨模式 resume（DDP↔单卡、compile↔eager）后 shadow 键前缀不匹配 → `_rebuild_pairs` 过滤为空、影子停更；DDP `validate(raw_model)` 时带前缀 shadow 加载无前缀 raw model 静默不换入——违反「resume 保留影子」与「验证期换入 EMA」在跨模式场景的承诺；修复前跨模式续训/独立验证的 EMA 不可信。 |
| 关联 | `DR-TRAIN-01/13`、`DR-ART-06`；`BUG-004`（fixed）、`BUG-034`（fixed@efd57b7）、`BUG-055`（fixed@bd419ec）、`BUG-057`（open）、`ADR-0012`。 |

### DR-TRAIN-06 梯度累积分母=窗口实际长度

| 字段 | 内容 |
|---|---|
| 规则 | `accumulate_grad_batches=N` 时，每个 micro-batch 的 loss 必须除以**它所在累积窗口的实际长度**（`min(N, total_batches - window_start)`），而不是固定除 N，也不是除「到末尾的剩余 batch 数」；窗口末尾不足 N 也要在最后一个 batch 触发一次 `optimizer.step()`。 |
| 原因 | 固定除 N 会让尾窗梯度被系统性低估；除剩余数会让满窗的最后一个 batch 被误当尾窗。两者都让梯度尺度随 batch 数漂移。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:722`（loss/divisor）、`:739-753`（`_accumulation_divisor`）、`:726-730`（窗口末 step）。消费：`self.accumulate_grad_batches = max(1, int(...))`（`:349`）。 |
| 检查方式 | `tests/test_training/test_trainer.py`（训练循环用例）；大 batch 等效性无专门门禁。 |
| 违反后果 | 梯度尺度错误 → loss 曲线与学习率口径不可比。 |
| 关联 | `DR-TRAIN-08`、`DR-TRAIN-13`。 |

### DR-TRAIN-07 DDP sampler `drop_last=True`/不复制样本/val 覆盖子集/空 raise/set_epoch

| 字段 | 内容 |
|---|---|
| 规则 | ① DDP 下 train/val loader 都替换为 `DistributedSampler(drop_last=True, seed=training.seed)`（train `shuffle=True`、val `shuffle=False`）且 DataLoader 也 `drop_last=True`；**禁止 padding 复制样本**——每 epoch 丢弃尾样本 `N % world_size`，每个样本每 epoch 至多出现一次；② val 指标基于**被保留的子集**，`val_loss` 等验证标量按实际覆盖样本数加权（不重复计票）；数据量可整除时与单进程全量口径一致；③ 每个 epoch 对 sampler 调 `set_epoch(绝对 epoch)`（resume 对齐）；④ val 在每个 rank 上批数为 0（`len(val_dataset) < world_size * batch_size`）必须立即 `RuntimeError`；⑤ train loader 为空当前无显式校验（`BUG-070` open）。 |
| 原因 | 批数不一致会让 `all_gather` 死锁；val 为空会产出全 0 指标、best.pt 永不产出却不报错；`DistributedSampler` 默认 `drop_last=False` 会 padding 复制样本，重复样本既进入训练梯度、又让 val 指标重复计票（`BUG-032`）。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:682-724`（`_make_distributed_loader`：`drop_last=True` + `seed=int(self.seed) if not None else 0` + 继承 `num_workers`/`persistent_workers`/`prefetch_factor`）、`:726-734`（`_set_sampler_epoch`）、`:881-899`（重建 loader 与 val 空 raise）、`:927-928`（epoch 循环调用 set_epoch）、`:361-391`（`_gather_scalar_stats` 按样本数加权）、`:1163-1207`（`_evaluate` 聚合全局值）。消费：`_evaluate` 走同一 val loader。 |
| 检查方式 | `tests/test_training/test_ddp_sampler.py`（`test_val_loader_drops_tail_instead_of_padding_for_nondivisible_dataset`、`test_loader_no_duplicate_ids_when_padding_would_enter_kept_batches`、`test_ddp_fit_collects_unique_sample_ids_for_train_and_val`）；`tests/test_training/test_ddp_cpu.py`（CPU gloo 2 进程）；`tests/test_training/test_ddp_correctness.py`。 |
| 违反后果 | 死锁或全 0 指标；padding 复制样本使 val 口径偏移（`BUG-032` fixed@924e940 前，历史多卡曲线不可比）；非整除数据集每 epoch 丢尾样本、val 只覆盖保留子集（`TD-051` 遗留口径）；`all_gather` 整批全分辨率预测的内存峰值见 `BUG-064` open；空 loader 见 `BUG-070` open。 |
| 关联 | `DR-TRAIN-01/13`、`DR-TRAIN-09`；`BUG-032`（fixed@924e940）、`TD-051`、`BUG-064`（open）、`BUG-070`（open）。 |

### DR-TRAIN-08 seed 策略与确定性 RNG（`(seed, epoch, rank)` 派生、per-rank RNG、persistent_workers 降级）

| 字段 | 内容 |
|---|---|
| 规则 | ① 入口在构建 task/transforms/data/model **之前**调用 `set_seed(training.seed)`（默认 42），使所有 rank 模型初始化与数据准备一致；`fit()` 开头再 `set_seed(seed + rank)`，让各 rank 的随机增广/采样顺序不同；`set_seed` 同时设置 random/numpy/torch/cuda 并固定 cudnn 行为。② **`seed` 非空时**：每个 epoch 为 train/val loader 各建独立 `torch.Generator`，种子由 `(training.seed, 绝对 epoch, rank, tag)` 派生并挂到 loader 与 `RandomSampler`（决定 batch 顺序与 worker `base_seed`）；worker 种子由 `_seed_dataloader_worker` 从 `torch.initial_seed()` 派生（覆盖 python/numpy/torch 三种随机源）；`persistent_workers=True` 被**禁用并告警**（每 epoch 重建 worker，保证连续训练与 resume 一致）；DDP `DistributedSampler.seed` 用 `training.seed`、`set_epoch` 用绝对 epoch。③ `seed is None` 时保持旧行为（全局 RNG，不承诺逐位复现）。④ checkpoint 的 `rng_state` 按 rank 快照存储（`per_rank`），resume 时当前 rank 取 `per_rank[rank]`（缺失回退 rank0 并告警）；旧扁平格式所有 rank 复用并告警；epoch 中途保存退回 rank0 状态并告警。 |
| 原因 | 若在 `fit()` 才 seed，各 rank 模型初始化依赖进程启动时序 → DDP 权重开局分叉；各 rank 完全同序会让数据增广重复；修复前数据顺序依赖主进程全局 RNG、rank0 RNG 被广播给所有 rank、worker RNG 未保存 → resume 后顺序/增广不可复现（`BUG-033`）。 |
| 代码位置 | 实现：`tools/train.py` 入口 seed（构建 task/data/model 之前）；`training/trainer.py:88-122`（`_derive_epoch_seed`/`_seed_dataloader_worker`）、`:736-797`（`_prepare_dataloader_for_epoch`/`_configure_worker_seeding`：generator 挂载 + persistent_workers 降级告警）、`:881-899`（DDP sampler seed）、`:1353-1378`（`_sync_per_rank_rng_snapshot`）、`:1378-1425`（`_build_checkpoint_rng_state`：`per_rank` + rank0 扁平兼容字段）、`:1427-1462`（`_select_rng_state`）；`utils/device.py:92-111`（`set_seed` 内容）。消费：DDP 数据顺序由 sampler 决定（`DR-TRAIN-07`）。 |
| 检查方式 | `tests/test_training/test_resume_rng.py`（`test_resume_reproduces_next_epoch_batches`、`test_seed_disables_persistent_workers_with_warning`、`test_checkpoint_stores_per_rank_rng_state`、`test_legacy_flat_rng_state_is_still_applied`、`test_select_rng_state_per_rank_and_fallbacks`、`test_ddp_resume_restores_per_rank_rng_and_batch_streams`）；`tests/test_training/test_ddp_smoke.py`（GPU 多卡，CI 跳过）；`test_ddp_cpu.py` 用确定性数据集规避随机性。 |
| 违反后果 | 多卡下不可复现、各 rank 权重不同步；resume 后数据顺序/增广不可复现（`BUG-033` fixed@d70d008 前）。行为变更：`seed` 非空时旧 seeded 轨迹不再逐位复现；`persistent_workers` 被禁用；`seed: null` 仍不承诺逐位复现；残余限制见 `TD-043`；EMA 跨模式影子键前缀问题见 `BUG-057` open。 |
| 关联 | `DR-TRAIN-06/09/10`、`DR-CFG-07`；`BUG-033`（fixed@d70d008）、`TD-043`、`BUG-057`（open）、`ADR-0015`。 |

### DR-TRAIN-09 workdir 优先级与命名（时间戳-哈希 / torchrun 确定性哈希）

| 字段 | 内容 |
|---|---|
| 规则 | workdir 解析顺序：`--work-dir`（CLI）> 配置 `work_dir` > `DVISIONIX_WORK_DIR` 环境变量 > `~/dvisionix_runs`；非 resume 时目录名为 `<experiment_name>/<YYYYmmdd-HHMMSS>-<hash8>`；torchrun（`RANK`/`WORLD_SIZE` 且 world>1）下目录名**只用**配置哈希（不带时间戳），保证各 rank 落到同一目录；`resume` 取 `auto` / `latest` 时直接复用最近的 run 目录。 |
| 原因 | 时间戳在各 rank 独立执行时会跨秒分叉，导致 checkpoint/日志/history 分家；产物必须在代码库外。 |
| 代码位置 | 实现：`dvisionix/training/workdir.py:19-23`（默认根）、`:26-41`（rank 探测）、`:44-81`（优先级与命名）、`:94-117`（找最近 run）、`:120-149`（`find_checkpoint`）。消费：`tools/train.py:355-358`（解析 + dump resolved）。 |
| 检查方式 | `tests/test_training/test_workdir_resume.py:41-80`（默认在库外、优先级、resume 定位）、`tests/test_training/test_reliability_fixes.py:98-138`。 |
| 违反后果 | 多卡产物写散、`resume auto` 找不到 checkpoint；产物误入库。 |
| 关联 | `DR-CFG-05/06`、`DR-ART-01`。 |

### DR-TRAIN-10 checkpoint schema 与版本拒绝（v2 新增 history；`rng_state.per_rank` 仍 v2）

| 字段 | 内容 |
|---|---|
| 规则 | 完整 checkpoint 必须含 `schema_version`（结构变更时递增；当前 **v2**）、`epoch`、`global_step`、`model_state_dict`（未包装、纯张量）、`optimizer_state_dict`、`rng_state`，并按需含 scheduler/scaler/callbacks/task 状态、`history`/`history_epochs`（每条历史行及其**绝对 epoch**）与元信息（task_type/model_type/config_hash）；`schema_version` 高于当前支持版本必须拒绝加载；缺 `schema_version` 的旧格式允许加载但发 `DeprecationWarning`；缺 `model_state_dict`/`epoch` 等字段的「伪 checkpoint」必须拒绝。v1 旧 checkpoint 可读：无 `history`/`history_epochs` 时视为空历史（恢复后历史行从 `saved_epoch` 之后累计），不报错。**`rng_state` 自 `BUG-033` 起扩展为 `per_rank` 嵌套结构**（`format="per_rank"`、`world_size`、`rank`、`per_rank={rank: state}` + rank0 扁平兼容字段），**schema 仍为 v2**（不递增）；读取新格式按当前 rank 取、旧扁平格式兼容。`one_cycle` resume 需保持同 `num_epochs` 或显式 `total_steps`（`TD-044`）。 |
| 原因 | 按错误结构解出一份「看似正常的训练状态」比直接报错危险得多；版本号让结构变化可被明确拒绝。历史不持久化会让 resume 后的 `history.csv`/`best_epoch` 不可追溯（`BUG-028`）；rank0 RNG 广播所有 rank 会让多卡续训随机流错位（`BUG-033`）。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:42-45`（`CHECKPOINT_SCHEMA_VERSION=2`）、`:1340-1462`（RNG 采集/快照/构建/选择）、`:1521-1615`（保存字段 + `_checkpoint_meta`）、`:1616-1730`（加载、版本/结构/元信息校验、history 恢复）、`:1744-1810`（`best_metrics.csv` 绝对 epoch、`history.csv` 合并）。消费：`tools/infer.py`、`tools/export.py` 的 `--trusted` 安全开关。 |
| 检查方式 | `tests/test_training/test_checkpoint_contract.py`（元信息、高版本拒绝、纯 state_dict 拒绝）；`tests/test_training/test_resume_history.py`（save→resume→再训：`history.csv` 行数=前+后、`best_epoch` 为绝对 epoch、旧 checkpoint 缺 history 字段兼容）；`tests/test_training/test_resume_rng.py`（per-rank RNG 存储/读取/旧扁平兼容）。 |
| 违反后果 | resume 静默错位/崩溃；`infer/export` 误把完整 checkpoint 当权重；resume 后历史被覆盖或 `best_epoch` 变相对下标（`BUG-028` fixed@b4a046f 前）；多卡续训随机流错位（`BUG-033` fixed@d70d008 前）。 |
| 关联 | `DR-TRAIN-11/12`、`DR-ART-03/08`；`BUG-028`（fixed@b4a046f）、`BUG-033`（fixed@d70d008）、`TD-044`、`ADR-0013`、`ADR-0015`。 |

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

### DR-TRAIN-13 DDP 验证标量全局按样本加权、scheduler rank0 step + 广播（epoch 级/step 级；`train_*` 分片遗留 TD-034）

| 字段 | 内容 |
|---|---|
| 规则 | ① DDP 下 epoch 级**验证**标量（`val_loss` 及验证步分项）必须按**样本数加权** all-gather 成全局值，所有 rank 拿到同一份结果后再求均值，用于日志/best/早停/plateau（DDP drop_last 后按实际覆盖样本数加权，不重复计票）；② scheduler 只允许 rank0 `step(monitor)`/`step()`，之后把各 param group 的 LR 与可序列化的 scheduler `state_dict` 广播给其它 rank（非 rank0 不 step）；③ **step 级调度器**（`one_cycle`，`step_on="batch"` 或 PyTorch `OneCycleLR`）在每个优化步后由 rank0 step + 广播，epoch 末不再 step；epoch 级调度器在 epoch 末 step 一次；④ `train_*` epoch 标量当前仍由各 rank 本地分片累计（修复范围外，`TD-034`）；⑤ DDP 验证 `all_gather` 仍整批搬运全分辨率预测/标签，内存峰值待优化（`BUG-064` open）。 |
| 原因 | 若各 rank 数据量/难度不同，rank0 分片 loss 不等于全局 loss：best checkpoint 与早停会基于分片值，历史多卡曲线与单卡不可比；各 rank 独立 `scheduler.step()` 在带 `monitor`/`epoch` 语义的调度器上可静默分叉 LR 与权重，而 rank≠0 的任务指标本就不完整；`one_cycle` 若仍按 epoch step 则 LR 曲线与 1cycle 语义完全不符（`BUG-035`）。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:361-391`（`_gather_scalar_stats`：加权 sum+count all-gather）、`:622-670`（`_broadcast_scheduler_state`）、`:953-975`（epoch 级 scheduler：rank0 step + 广播 + monitor 缺键 warning/跳过）、`:1069-1078`（step 级 `one_cycle` 每优化步 rank0 step + 广播）、`:1163-1207`（`_evaluate` 聚合全局值后再求均值）；遗留：`:1027-1084`（`_run_epoch` 训练循环本地累计）、`:1268-1296`（`_accumulate_step_logs`）→ `TD-034`；gather 内存：`:314-358`（`_gather_preds_targets` 整批搬运）→ `BUG-064`。 |
| 检查方式 | `tests/test_training/test_ddp_cpu.py`（CPU gloo 2 进程：`test_distributed_validation_loss_is_global`、`test_fit_history_val_loss_is_global`、scheduler 同步用例）；`tests/test_training/test_ddp_sampler.py`（drop_last 后 val 加权/唯一样本）；`tests/test_training/test_scheduler_semantics.py`（`test_ddp_one_cycle_lr_stays_in_sync`、`test_ddp_compile_first_step_failure_falls_back_on_all_ranks`）；`tests/test_training/test_ddp_validation_decode.py`。 |
| 违反后果 | 回退该修复会让多卡 best/早停/曲线基于 rank0 分片（`BUG-002`）并让 LR/优化器状态静默分叉（`BUG-003`）；`one_cycle` 按 epoch step 曲线错误（`BUG-035`）。旧文档「rank≠0 的 `val_*` 恒为 0」只对**任务指标**成立，`val_loss` 等标量是全局值（`BUG-054`）。 |
| 关联 | `DR-TRAIN-01/03/05/07`、`DR-ART-02/03`；`BUG-002`、`BUG-003`、`BUG-035`（fixed）、`BUG-054`、`TD-034`、`BUG-064`（open）、`ADR-0012`、`ADR-0015`。 |

### DR-TRAIN-14 契约校验时机与构造顺序（P2：DDP loader 重建先于 scheduler 构建）。

| 字段 | 内容 |
|---|---|
| 规则 | 入口构造顺序固定为 config → task → transforms（由 task 提供，接收 `data.mean/std` 解析后的归一化）→ data → model → trainer；`Trainer.fit()` 必须在 DDP/compile 包装**之前**调用 `check_task_model`/`check_task_data`（拿到用户真实模型与数据集），并在**首个训练 batch**调用一次 `check_batch_fields`；入口必填键（`task_type`、`model.num_classes`、`training.num_epochs`，多任务分类免 `num_classes`）在构建任何组件前校验。`fit` 内部先重建 DDP loader（`drop_last=True`、val 空检查），再写 `task.scheduler_context` 并调用 `configure_optimizers`（`one_cycle` 由此推导 `total_steps`）。 |
| 原因 | 错配（如分割任务配分类模型、DVX data_type 与任务不符）应在消耗数据/显存前失败；包装后再校验拿到的是 `DistributedDataParallel` 对象，类名与能力声明都会失真；`one_cycle` 总步数必须用每 rank 实际批数（DDP 重建后）计算。 |
| 代码位置 | 实现：`tools/train.py:849-870`（必填键 + schema 告警 + dump resolved）、`:899-912`（组件构造/预训练骨干/aux_stride 校验）；`training/trainer.py:861-918`（`fit` 前段：校验 → 包装 → DDP loader → `scheduler_context` → `configure_optimizers` → resume）、`:927-928`（epoch 循环）；`training/contract.py:71-237`。 |
| 检查方式 | `tests/test_training/test_contracts.py`（`test_fit_rejects_mismatch_before_model_wrap` 及 task/model/data/batch 四类用例）；`tests/test_training/test_scheduler_semantics.py`（one_cycle 总步数/构建上下文）；E2E 门禁验证真实配置全链路。 |
| 违反后果 | 错配到很晚才暴露（甚至静默跑错），浪费算力；包装后校验误报/漏报；DDP 下 `one_cycle` 总步数按 rank0 全量批数算错。 |
| 关联 | `DR-DATA-02/11`、`DR-CFG-07`、`DR-TRAIN-03/13`、`ADR-0005`（三级契约）、`ADR-0015`。 |

### DR-TRAIN-15 S1-T 显式扩展任务：授权/策略/全量评价/来源边界

| 字段 | 内容 |
|---|---|
| 规则 | ① 扩展任务只由显式参数授权（`--plugin` / `load_plugins` / `plugins=`）；配置、数据、checkpoint、`extensions.json` 不触发导入，内置名与重复扩展名不可覆盖，事务失败不残留框架注册；② 装配顺序固定为显式授权→识别 descriptor→校验任务配置（含 `config_validator`）→检查请求动作→前置条件（扩展 DDP/不支持恢复→提前 `ExtensionError`；不可静默回退普通采样或通用 DDP）→解析 workdir/checkpoint 并比对所选 checkpoint 原运行目录的 `extensions.json` →构建数据/模型/任务→训练契约/实际 batch→唯一 `Trainer`；③ `ClassPolicy`：`none` 不设置/注入/比较 `num_classes`，`required` 要求模型整型 `num_classes` 且与配置一致，`per_task` 要求模型 `{任务: 类别数}` 映射；`BatchPolicy.count(batch)` 返回正整数并作为扩展样本计数/加权分母（不猜 Tensor）；`SamplingPolicy` 在 DataLoader/优化器/调度器之前装配，扩展单设备用绝对 epoch 调 `set_epoch`，内置单设备路径不新增调用；④ `Evaluator.reset(protocol)/update(records)/finalize()` 与训练中验证、`Trainer.evaluate` 共用同一 `_evaluate` 路径；扩展独立复评只构建请求 split，不复制训练数据；报告 `sample_count` 等于实际遍历样本数（含末批），`sample_ids` 若提供须唯一且等计数；⑤ 新 `Trainer.evaluate` 默认安全权重加载（纯 state_dict），完整 Trainer checkpoint 需显式 `trusted=True`；`Trainer.validate` 签名/字典返回保持；⑥ 仅实际装入扩展 descriptor 的运行写 `workdir/extensions.json`；恢复必须先重新授权并比对**原运行目录**来源记录，缺失/不匹配在读取训练状态前拒绝；不承诺扩展 checkpoint 脱离配套记录便携恢复；来源只跟踪插件入口文件/版本，不跟踪 helper/副作用，无沙箱；⑦ 扩展 DDP 与扩展 predict/export 执行不在 S1-T 承诺；扩展 infer/export 在缺动作或未实现通用执行时于构建模型/读取 checkpoint 前拒绝；⑧ 内置四类+SimCLR 映射/类别注入/批次错误/优化回调/AMP/DDP/RNG/checkpoint schema v2/config_hash/内置 resume trusted 语义保持不变。 |
| 原因 | 若为 pair 类任务全局放宽 `model.num_classes` 或 `image` 检查，会破坏内置契约并让错配静默；若先构建 DataLoader/模型再拒绝，会浪费资源并可能留下半初始化；若按批均值或漏末批评价，全量指标不可复现；若来源记录可被目标 workdir/配置替代或 defer 到状态加载后才校验，会接受来源不明的扩展权重；若直接复用 `TASKS`/`force` 或允许配置导入，会让内置名称/授权边界失守。 |
| 代码位置 | 实现：`dvisionix/extensions.py`（授权/事务/策略/报告）；`dvisionix/assembly.py`（`train_from_config`/`evaluate_from_config`、来源记录与校验、扩展评估协议）；`dvisionix/training/trainer.py`（`_batch_size`、`_set_sampler_epoch` 扩展门控、扩展 Evaluator 生命周期、`evaluate`）；`dvisionix/training/contract.py`（类策略/DVX 语义接缝）；`dvisionix/config/{config,schema}.py`（`allowed_task_types`）；`tools/{train,evaluate,infer,export}.py`。 |
| 检查方式 | `tests/test_training/test_s1t_extensions.py`（授权/事务/重名/内置名/缺策略/缺动作/错误 batch/配置自授信/早拒）；`tests/test_training/test_s1t_pair_task.py`（pair_task 训练/验证/评估/恢复/CLI/DDP 早拒/内置无 sidecar/内置 evaluate）；`tests/test_training/test_s1t_contract_bridge.py`（D/T 只读接缝与策略门控）；`tests/test_architecture/test_s1t_layering_coverage.py`；仓外 AC-01 harness（连续/中断恢复样本序列、优化步、调度器、权重、batch 5/7 全量报告、拒绝矩阵）。 |
| 违反后果 | 扩展任务可能拿到错误类别/批次分母、评估漏末批或不可复现；来源不匹配的 checkpoint 被加载；内置任务因全局放宽而放过错配；扩展 DDP/不支持的预测导出静默执行或训练核心回归。 |
| 关联 | `C-TRAIN-17`、`C-REG-08`、`C-TOOL-11`、`DR-CFG-07`、`DR-DATA-02/03`、`DR-TRAIN-14`、`ADR-0019`。 |

## 3. 与其他规则的关系

- **上游**：`DR-CFG-*` 决定 Trainer 能读到哪些键；`DR-DATA-*` 决定 dataset 暴露的 `data_type`/`num_classes`，被 `DR-TRAIN-14` 消费。
- **下游**：`DR-ART-*` 是 Trainer 的产物契约——本页规定「何时/由谁写」，产物格式见 `artifact-contract.md`；`DR-MODEL-*` 规定 Task 能依赖的模型能力。
- **模型契约交叉**：`DR-MODEL-03`（decode）与 `DR-MODEL-05`（needs_batch）在 DDP/compile 包装下不再失效（任务侧 `_unwrap_model`，`BUG-001` fixed@6668fe4），否则会直接污染 `DR-TRAIN-02` 的 val 指标；`DR-TRAIN-13` 的 `train_*` 分片遗留（`TD-034`）仍需在后续批次处理。
- **P1 批次契约变化**：`DR-TRAIN-04`（早停恢复链/rank0 广播，`BUG-029` fixed@440e43a）与 `DR-TRAIN-10`（checkpoint v2 + history 绝对 epoch，`BUG-028` fixed@b4a046f）现已生效；`BUG-030`（`metrics`/`loss` 配置形态）与 `BUG-036`（`LinearEvalTask` 默认指标）也已修复，分别影响任务构建与 monitor 产出，见 `docs/contracts/05-training.md`。
- **P2 批次契约变化（`ADR-0015`，已随 v2.0.3 本地发布）**：`DR-TRAIN-01/03/05/07/08/10/13/14` 已按新语义重写；核心行为变更包括 DDP `drop_last=True`（历史多卡曲线不可比）、`(seed, epoch, rank)` 派生数据/增广（旧 seeded 轨迹不再逐位复现、`persistent_workers` 禁用）、EMA 仅优化步更新（`accum>1` 窗口改变）、`one_cycle` step 级与 `total_steps`/`max_lr` 规则变化、plateau 缺 monitor 构建期 `ConfigError`、非 plateau 忽略继承 monitor、compile 运行期可回退 eager、`ema_last.pt` 仅 rank0 原子写盘、`rng_state.per_rank`（schema 仍 v2）。**未决缺口**：`BUG-056`（LinearEval DDP）、`BUG-057`（EMA 跨模式）、`BUG-064`（DDP val gather 内存）、`BUG-070`（空 loader）；技术债 `TD-034`/`TD-043`/`TD-044`/`TD-048`/`TD-051`。
- **S1-T 扩展批次（`ADR-0019`，已随 v2.0.3 本地发布）**：`DR-TRAIN-15` 新增；**S1-T / AC-01 已批准范围已独立通过（task-22 r2 最终 PASS，r1 两项 P2 关闭；证据包 `delivery-evidence/S1/T/review/S1-T-r2-task23-final-review.md`）**；扩展任务只支持单设备、当前不执行扩展 predict/export；`extensions.json` 是来源记录不是授权来源，扩展 checkpoint 不可脱原运行目录便携恢复；来源只跟踪入口文件/版本，不跟踪 helper/副作用；内置任务路径、checkpoint schema/config_hash 与 `Trainer.validate` 保持；不表示完整 AC、S1-R、真实数据/工业效果或发布通过。
- **P2 调度器与 compile 语义**：`one_cycle` 由 epoch 级改 optimizer-step 级（rank0 step + 广播）；`plateau` 缺 `monitor` 构建期 `ConfigError`/非 plateau 忽略继承 monitor；`linear_warmup` 拒绝 plateau/one_cycle 主调度器；compile 构造期失败降级普通模型，运行期前向/首步 backward 失败原地回退 eager（DDP/累积窗口中段失败切 eager 并中止本次训练）。
- **数字口径**：本页不写测试数/覆盖率数字，基线统一见 [docs/todo/status.md](../todo/status.md)。
- **已知文档冲突（历史，均已修正/不得作为当前依据）**：`docs/logging.md:44-47` 的「rank≠0 的 `val_*` 恒为 0」只对**任务指标**成立（`val_loss` 等验证标量自 v2.0.2 起是全局按样本加权值，`BUG-054`）；`docs/quick_start.md:64` 把 EMA 配置键写成 `training.callbacks`，实际键是 `training.ema`（`BUG-054`）；`docs/training_contracts.md:476` 声称 DDP 必须 2+ CUDA 卡，实际 CPU gloo 双进程也可验证（`BUG-054`）。
