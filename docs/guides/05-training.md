# 训练（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: `tools/train.py` 参数、任务类型、训练配置键、DDP/AMP/累积/EMA/早停行为、checkpoint 或产物布局变化时
> 相关: [../contracts/05-training.md](../contracts/05-training.md)、[../domain/training-semantics.md](../domain/training-semantics.md)、[../domain/artifact-contract.md](../domain/artifact-contract.md)、`BUG-028`、`BUG-029`、`BUG-030`、`BUG-031`、`BUG-032`、`BUG-033`、`BUG-034`、`BUG-035`、`BUG-036`、`BUG-054`、`BUG-055`、`BUG-056`、`BUG-057`、`BUG-064`、`BUG-070`、[../todo/bugs.md](../todo/bugs.md)

## 1. 你能做什么

用 `tools/train.py` 跑配置驱动的单卡 / 单机多卡训练，并知道产物在哪、断点续训怎么用、多卡当前语义与已知限制。适用于分类、检测、分割、路由式多任务分类、SimCLR 五类配置驱动任务；仓库外显式任务扩展（`--plugin`/`TaskDescriptor`）见 [07-custom-tasks.md](07-custom-tasks.md) §10；`tools/evaluate.py` 独立全量复评见 [CLI 契约](../contracts/09-tools-cli.md) `C-TOOL-11`。

## 2. 前置条件

- 已安装环境（[01-installation.md](01-installation.md)），在仓库根目录执行。
- 数据就绪：合成数据直接可跑；真实数据按 [04-datasets.md](04-datasets.md) 准备 spec。
- 训练工作目录必须在代码库外（默认 `~/dvisionix_runs`；`--work-dir` / `DVISIONIX_WORK_DIR` 覆盖）。
- 多卡训练先读第 6 节与 [../todo/bugs.md](../todo/bugs.md)。

## 3. 快速步骤

```bash
# 单卡：合成数据冒烟（推荐先用它确认链路）
python tools/train.py --config configs/classification/demo_synthetic.yaml --work-dir /tmp/dvx_smoke --force

# 真实数据：DVX spec 必须通过 --cfg-options 覆盖示例配置的占位路径
python tools/train.py --config configs/examples/dvx_detection.yaml \
  --cfg-options data.spec=/abs/path/det/dvx_dataset.yaml --work-dir /tmp/dvx_det --force

# 单机多卡（N=2，绑定 GPU 0、1；strategy: auto 自动识别 DDP）
torchrun --nproc_per_node=2 tools/train.py --config configs/classification/demo_synthetic.yaml --devices 0,1

# 续最近一次训练
python tools/train.py --config configs/classification/demo_synthetic.yaml --work-dir /tmp/dvx_smoke --resume auto
```

- 运行目录 `= <work_dir>/<experiment_name>/<run_id>`；`run_id` 单进程为 `<时间戳>-<配置哈希>`，torchrun 下只有 `<配置哈希>`（各 rank 同目录）。
- 训练开始前会做三级契约校验（任务↔模型能力、任务↔数据 `data_type`、首个 batch 字段），错配直接给领域异常。

## 4. 完整参数 / 配置

### 4.1 `tools/train.py` 全部参数

| 参数 | 类型 | 默认 | 必填 | 说明 |
|---|---|---|---|---|
| `--config` | path | — | ✅ | YAML 配置路径（相对当前目录） |
| `--cfg-options` | `k=v ...` | `[]` | — | 点号路径覆盖，值按 YAML 子集解析（如 `training.optimizer.lr=0.01`、`data.spec=/abs/x.yaml`） |
| `--resume` | str | `None` | — | `auto` / `latest` / `<checkpoint 路径>` |
| `--work-dir` | path | `None` | — | 工作**根**（实际目录还会拼 `<experiment_name>/<run_id>`） |
| `--devices` | str | `None` | — | DDP 设备列表，如 `0,1`；映射 local_rank → GPU |
| `--strategy` | str | `None` | — | `auto` / `ddp` / `none`；覆盖配置 `training.strategy` |
| `--force` | flag | `False` | — | 忽略 resume，新起 run（不删除旧目录） |
| `--plugin` | `MODULE_OR_FILE` | `[]` | — | S1-T 显式扩展授权，可重复；配置/数据/checkpoint 不会触发导入；内置任务无需传 |

### 4.2 任务类型（配置驱动 5 类）

| `task_type` | 数据 | 说明 |
|---|---|---|
| `classification` | DVX `classification` / `CustomDataset` / 合成 / 公开预设 | 单标签分类（含度量学习头） |
| `detection` | DVX `detection` / 公开预设 | 目标检测；`model.num_classes` 须与 spec 一致 |
| `segmentation` | DVX `segmentation` / 公开预设 | 语义分割；`loss.ignore_index` 与 spec 口径要对齐 |
| `multi_task_classification` | DVX `multi_task_classification` | 路由式多任务；**没有全局 `model.num_classes`**，类别数写在 `model.heads`，DDP 需 `find_unused_parameters: true` |
| `simclr` | `CustomDataset` / 合成（DVX 枚举不含，契约校验跳过） | 自监督对比学习 |

- `multi_label` / `maskformer` / `linear_eval` 三类任务类存在，但**只有编程式/模板入口**，未接入 `tools/train.py`（`LIM-015`）；其中 `linear_eval` 模板的默认指标自 v2.0.2 起与分类预设一致（`monitor: val_accuracy` 能产出 best，`BUG-036` fixed）。**LinearEval 的 DDP/compile 暂不可用**（`LinearEvalTask` 直接访问 `model.backbone`，包装模型下崩溃，`BUG-056` open）——先单进程跑；多标签指标见 [10-task-classification-multitask.md](10-task-classification-multitask.md) §4.3。
- 数据源由 `data.dataset` 决定：`dvx`（需 `data.spec`）/ `custom` / `synthetic` / 公开预设名；`synthetic` 不支持多任务（`LIM-016`）。

### 4.3 训练配置（真实存在的键）

| 能力 | 配置键 | 说明 |
|---|---|---|
| 轮数 / batch / 设备 | `training.num_epochs` / `batch_size` / `device` / `strategy` / `devices` / `seed` | `strategy: auto` 依据进程组或 `RANK`/`WORLD_SIZE` 判 DDP |
| 优化器 | `training.optimizer: {type, lr, weight_decay, ...}` | 注册名 `adam` / `adamw` / `sgd` / `rmsprop`；其余键透传 |
| 调度器 | `training.scheduler: {type, monitor, ...}` | `cosine`/`cosine_annealing`、`reduce_on_plateau`/`plateau`、`step`、`multi_step`、`one_cycle`、`linear_warmup`/`warmup`。**默认每 epoch step 一次；`one_cycle` 为 optimizer step 级**（P2 起，`BUG-035` fixed）；`plateau` 缺 `monitor` 构建期 `ConfigError`；非 plateau 忽略继承的 `monitor`；`linear_warmup` 拒绝 plateau/one_cycle 主调度器 |
| AMP | `training.amp: true` | 仅 CUDA 生效；CPU/MPS 静默关闭 |
| 梯度累积 | `training.accumulate_grad_batches: N` | 分母是当前累积窗口的**实际长度**（尾窗不按 N 除）；EMA 按**优化步**更新（`BUG-034` fixed） |
| 梯度裁剪 | `training.gradient_clip_val: 1.0` | 范数裁剪（`clip_grad_norm_`）；值裁剪是**编程式**参数 `Trainer(gradient_clip_value=…)`，不是配置键——YAML 写 `training.gradient_clip_value` 无效（`BUG-054`） |
| EMA | `training.ema: {enabled, decay, decay_warmup_epochs, swap_for_validation, save_final}` | 验证期换入 EMA 权重；**影子只在真正 optimizer step 后更新**（累积窗口内不更新，`BUG-034` fixed）；`save_final: true` 导出 `ema_last.pt`（仅 rank0 原子写，`BUG-055` fixed）。**不是** `training.callbacks`；`training.ema` 未知子键当前静默忽略（`BUG-062` open）；跨模式 resume / DDP `validate(raw_model)` 的 EMA 换入待修（`BUG-057` open） |
| 早停 | `training.early_stopping: {enabled, monitor, mode, patience, min_delta, restore_best_weights}` | 配置驱动的 patience 默认 10；`restore_best_weights` 从内存快照或磁盘 `best.pt` 恢复，自动剥 DDP/compile 包装前缀，DDP 下 rank0 恢复后广播（`BUG-029` fixed） |
| checkpoint | `checkpoint: {save_dir, monitor, mode, save_best_only, save_last, filename, save_every_n_epochs, max_epoch_checkpoints}` | `best.pt` 由 `monitor`/`mode` 选出；**8 个键全部接线**（`BUG-050` fixed，详见 [03-configuration.md](03-configuration.md) §4.5） |
| 性能开关 | `training.compile` / `channels_last` / `log_interval` / `export_best_onnx` | compile 构造期失败降级；运行期首步前向/反向失败也回退 eager（见 4.4，`BUG-035` fixed）；channels_last 失败忽略；`export_best_onnx` 训练后导出 `best.onnx`+sidecar（DDP 下**仅 rank0** 写盘，产物唯一） |
| 数据加载 | `training.num_workers` / `pin_memory` / `persistent_workers` / `prefetch_factor` / `non_blocking` | `persistent_workers` / `prefetch_factor` 仅在 `num_workers>0` 时传入；**`seed` 非空时 `persistent_workers` 被禁用并告警**（每 epoch 重建 worker，`BUG-033` fixed）；`non_blocking` 写入 Task 搬运 |
| 多任务 DDP | `training.find_unused_parameters: true` | 路由式多任务一个 batch 未必覆盖全部 head，必须开启 |

- **monitor 键必须真实存在**：`checkpoint.monitor` / `early_stopping.monitor` / scheduler 的 `monitor` 要写成 epoch 日志里的键（如 `val_loss`、`val_accuracy`；多任务为 `<task>_<metric>` 再带 `val_` 前缀）。`checkpoint.monitor` / `early_stopping.monitor` 键不存在时仍**静默失效**（`DR-TRAIN-03`）；`plateau` 缺 `monitor` 构建期 `ConfigError`，monitor 键存在但日志缺该键时每 epoch 告警并跳过 `scheduler.step()`（`BUG-035` fixed）。
- **`loss` 支持单 dict / 注册名字符串 / YAML list 多损失组合**（每项按 `weight` 加权求和；空 list 抛 `ConfigError`）；**`metrics` 支持 YAML list / 单 dict / `{指标名: 参数}` 映射 / 字符串**，不写 = 任务默认预设，空 list = 显式不启用任何指标（`BUG-030` fixed，示例见 [03-configuration.md](03-configuration.md) §4.5 与 [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.5）。
- 检测任务里 `loss.num_classes` 缺失时入口会自动注入 `model.num_classes`；多损失 list 只注入构造签名真正接受该参数的子损失。
- 检测 loss 的 `use_giou` 已移除，改用 `giou_weight` / `l1_weight`（详见 [../../CHANGELOG.md](../../CHANGELOG.md)）。
- **`data.max_boxes`（P2 起，`BUG-050` fixed）**：合成检测每样本随机 `1..max_boxes` 个框（默认 1；官方检测合成配置为 3 → 与旧版 1 框的合成基线不可直接对比）。`data.return_meta` 写入训练配置会抛 `ConfigError`；`training.pretrained_backbone` 为兼容旧位置（迁移提示，`model.pretrained_backbone` 优先）。
- 完整键表与默认值见 [03-configuration.md](03-configuration.md)；训练侧消费点见 [../contracts/05-training.md](../contracts/05-training.md)。

### 4.4 单卡 / torchrun 多卡

```bash
# 单卡（自动选设备）
python tools/train.py --config <cfg>

# 单机 2 卡：不要手动 init_process_group，torchrun + strategy: auto 即可
torchrun --nproc_per_node=2 tools/train.py --config <cfg> --devices 0,1
```

- `training.strategy` / `--strategy` 取 `auto` / `ddp` / `none`；显式 `ddp` 但未初始化进程组会抛 `RuntimeError`（单卡请用 `python tools/train.py` 而不是 torchrun）。
- DDP 下写盘/早停决策/epoch 末广播只由 rank0 做；验证指标经 all-gather 全局汇总。
- **验证标量是全局值（v2.0.2 起）**：`val_loss` 等验证标量按**样本数加权** all-gather 后求均值，DDP 的 history / best / 早停 / plateau 与单卡同口径；单卡结果不变，但**历史多卡曲线不可比**（旧版是各 rank 本地分片，`BUG-002` 已修复）。rank≠0 的**任务指标**（`val_accuracy` 等）仍为 0/不完整（`BUG-054`），跨 rank 消费请以 rank0 的 `history.csv` 为准。验证 all-gather 会整批传输全分辨率预测/标签（高分辨率分割/实例掩码可能吃内存与通信，`BUG-064` open）。
- **scheduler 仅 rank0 step + 广播 LR/状态**（`BUG-003` 已修复）：基于 monitor 的 scheduler（如 `reduce_on_plateau`）不再因各 rank 指标不一致而 LR 静默分叉；`one_cycle` 在 DDP 下同样由 rank0 每优化步 step 并广播（`BUG-035` fixed）。
- **检测 / MaskFormer 的 DDP 验证可用**：任务在调用 `decode` / 读取 `needs_batch` 前会自动剥掉 DDP / `torch.compile` 包装（`BUG-001` 已修复），单卡行为不变。
- **训练结束自动导出仅 rank0 写盘**（`training.export_best_onnx`，`BUG-010` 已修复），不会再多 rank 竞争写同一 ONNX/sidecar。
- **`ema_last.pt` 仅 rank0 写盘（P2 起，`BUG-055` fixed）**：非 rank0 记录 info 跳过；rank0 经临时文件 + `os.replace` 原子写（失败保留旧产物）；`on_train_end` 末尾 barrier 等待落盘完成。DDP 产物键仍带 `module.` 前缀（既有行为，用 `load_backbone` 可自动剥）。
- **采样：`drop_last=True`（P2 起，`BUG-032` fixed）**：DDP 下 train 与 val 都使用 `DistributedSampler(drop_last=True)` + DataLoader `drop_last=True`。样本数不能被 `world_size` 整除时，每 epoch **丢弃 `N % world_size` 个尾样本**（不再 padding 复制样本）；val 指标基于保留子集、按实际覆盖样本数加权（不重复计票）。代价是尾样本不参与该 epoch、val 覆盖变小、小数据集/大 world_size 时指标方差变大（`TD-051`）；**历史多卡曲线不可比**。
- **RNG 可复现（P2 起，`BUG-033` fixed）**：`seed` 非空时每个 epoch 的数据顺序与 worker 增广由 `(seed, 绝对 epoch, rank, tag)` 派生；DDP shuffle seed 用 `training.seed`；`persistent_workers` 被禁用并告警；resume 按 rank 恢复 RNG（`rng_state.per_rank`，旧扁平格式兼容）。`seed: null` 不承诺逐位复现；旧 seeded 轨迹不再逐位复现（`TD-043`）。
- **compile 回退（P2 起，`BUG-035` fixed）**：构造期失败告警降级；运行期**非 DDP 且累积窗口首个 micro-batch**的前向/反向失败回退 eager 并重试该步；**DDP 或累积窗口中途**失败会切 eager 并中止本次训练（带 hint 的 `RuntimeError`，需从 checkpoint 续训；`TD-048`）。
- **每个 rank 分不到任何 val batch 时直接 `RuntimeError`**（val 数据量太小），需增大数据或减小 batch；空 train/val loader 当前不总是报错（`BUG-070` open），空数据集请先看 `Train batch` / `Val batch` 日志。
- **P1/P2 新增的 DDP 语义**（checkpoint v2 history 合并、EarlyStopping rank0 恢复广播、Mask2Former 全层、drop_last、RNG、EMA 累积、one_cycle、ema_last 仅 rank0）已在 CPU gloo 2 rank 用例覆盖；NCCL 多卡/多机仍靠人工验证（`TD-040`，多机本身未实现见 `LIM-010`）。
- **新登记待修（open，暂缓）**：`BUG-056`（LinearEval DDP）、`BUG-057`（EMA 跨模式 resume + DDP `validate(raw_model)` 不换入 EMA）、`BUG-064`（DDP 验证整批 all-gather）、`BUG-070`（空 loader 静默）；另有 `TD-034`（`train_*` 仍为各 rank 本地分片）、`TD-051`（尾样本丢弃/val 子集口径）。**多卡训练前先读 [../todo/bugs.md](../todo/bugs.md)。**

### 4.5 resume 与 checkpoint 契约

```bash
python tools/train.py --config <cfg> --work-dir <base> --resume auto     # 续最近一次
python tools/train.py --config <cfg> --resume /abs/run/checkpoints/last.pt
python tools/train.py --config <cfg> --force                             # 忽略 resume
```

- 配置内 `resume: true/auto/latest/<path>` 也能用，但 `resume` 参与配置哈希，写进 YAML 会让续训被 `config_hash` 校验拒绝；**推荐命令行**。
- 续训会校验 `schema_version` / `task_type` / `model_type` / `config_hash`，不一致默认拒绝（需显式 `allow_config_mismatch` 才能放行，仅库 API）。
- `checkpoints/best.pt`、`last.pt` 是**完整 Trainer checkpoint**（含优化器/RNG/回调状态等非张量对象），推理/导出必须显式 `--trusted`；只读权重可用 `load_backbone`（默认安全模式）。
- **checkpoint schema v2（v2.0.2 起）**：checkpoint 新增 `history` / `history_epochs` 字段。续训后 `history.csv` 是「续训前 + 续训后」合并写入（不再覆盖），`best_metrics.csv` 的 `best_epoch` 是**绝对 epoch**（`BUG-028` fixed）；v1 旧 checkpoint 可读（历史视为空，续训最后一行按 `saved_epoch` 推绝对 epoch）。P2 起 `rng_state` 增嵌套 `per_rank`（schema 仍 v2；旧扁平格式兼容读取；worker RNG 不落盘，由当 epoch 派生种子恢复，`TD-043`）。外部工具/旧加载器读完整 checkpoint 时请按 `schema_version` 升级。
- **早停 best 恢复已修复**（`BUG-029`）：一律作用在未包装模型上，DDP 下 rank0 恢复后广播完整 state_dict；覆盖率过低会明确报错。
- **RNG 恢复已修复（P2 起，`BUG-033` fixed）**：`seed` 非空时，续训后的数据顺序/worker 增广由 `(seed, 绝对 epoch, rank)` 派生并逐位复现（checkpoint 按 rank 存 `rng_state.per_rank`）；DDP 下各 rank 恢复自己的状态。`seed: null` 仍不保证逐位复现；旧 seeded 轨迹与新派生方式不可逐位对比（`TD-043`）。
- **`one_cycle` resume**：保持相同 `num_epochs`（或显式 `total_steps`）；改 `num_epochs` 会改变总步数导致 LR 曲线错位（`TD-044`）。
- **EMA 跨模式 resume / DDP validate 待修（`BUG-057` open）**：DDP/compile 包装与单进程之间切换续训时，EMA 影子键前缀可能与模型不匹配而停更；DDP 下 `validate(raw_model)` 也不会把 EMA 权重换入。跨模式续训与独立验证请先看缺陷条目。checkpoint 字段与加载语义见 [../contracts/05-training.md](../contracts/05-training.md) 的 `C-TRAIN-07`。

### 4.6 编程式入口（补充）

`build_trainer(cfg, task, train_loader, val_loader, work_dir=..., resume_from=...)` 可复用 CLI 同款装配；`DistillCallback` **仅编程式**（需要教师权重实例，配置入口不支持），用法见 [../contracts/05-training.md](../contracts/05-training.md) 的 `C-TRAIN-10`。最小示例见 [02-quickstart.md](02-quickstart.md) 3.5 节。

## 5. 输出与产物

产物都在 `<work_dir>/<experiment_name>/<run_id>/`，完整字段契约见 [artifact-contract.md](../domain/artifact-contract.md)：

| 产物 | 出现条件 | 说明 |
|---|---|---|
| `config.resolved.yaml` | 总是 | 最终生效配置，复现唯一依据 |
| `history.csv` | 有 epoch | 每 epoch 一行，**无 epoch 列**（行序即 epoch），列是各 epoch 键并集，仅 rank0 写 |
| `best_metrics.csv` | 能按 monitor 选出 best | 表头 + 1 行，`best_epoch` 是**绝对 epoch**（v2.0.2 起；续训合并 history 后仍指真实 epoch） |
| `checkpoints/best.pt` | monitor 键存在且至少改善一次 | 完整 Trainer checkpoint |
| `checkpoints/last.pt` | `checkpoint.save_last: true`（默认） | resume auto 的默认目标 |
| `checkpoints/<filename>` / `epoch=<N>.pt` | `checkpoint.filename` / `checkpoint.save_every_n_epochs`（P2 起接线，`BUG-050` fixed） | 可选周期/模板存档；`max_epoch_checkpoints` 限制保留数量（删最旧） |
| `logs/` | 总是 | 文本日志 `<logger>_<timestamp>.log` + `events.jsonl` |
| `tb/` | 有 epoch 日志（tensorboard 缺失时写入 no-op） | tag 形如 `epoch/<metric>`，step = epoch |
| `ema_last.pt` | `training.ema.enabled` 且 `save_final` | 纯 float state_dict（恒为 CPU）；**仅 rank0 原子写盘**（非 rank0 跳过 + 末尾 barrier，`BUG-055` fixed）；失败保留旧产物 |
| `best.onnx` + `.json` | `training.export_best_onnx: true` 且存在 `best.pt` | sidecar 含输入输出/opset/preprocess/校验误差；DDP 下**仅 rank0** 导出（产物唯一） |

「为什么没有 X」先查上表条件：没有 val_loader、monitor 拼错、开关未开是最常见原因。

## 6. 常见问题与限制

- **best.pt 不产出**：`checkpoint.monitor` / `early_stopping.monitor` 键写错或不存在（如写 `accuracy` 而非 `val_accuracy`）时仍静默失效；`plateau` 缺 `monitor` 则构建期直接 `ConfigError`（`BUG-035`）。先查 `history.csv` 列名。
- **训练能跑但多卡结论要谨慎**：验证标量已全局加权（`val_loss` 与单卡同口径，`BUG-002`），P2 又修了 `drop_last` 尾样本（`BUG-032`）、per-rank/epoch RNG（`BUG-033`）、EMA 按优化步（`BUG-034`）、`one_cycle`/compile 回退（`BUG-035`）、`ema_last` 仅 rank0（`BUG-055`）；但 `train_*` 仍是本地分片（`TD-034`）、尾样本每 epoch 丢弃（`TD-051`）、DDP 验证整批 all-gather（`BUG-064` open）、LinearEval DDP（`BUG-056` open）、EMA 跨模式（`BUG-057` open）仍影响口径/复现；**历史多卡曲线与当前实现不可比**。
- **EMA 相关**：必须配 `training.ema`；累积窗口内按优化步更新已修（`BUG-034` fixed）→ 累积>1 的历史 EMA 轨迹不可比；`ema_last.pt` 仅 rank0 原子写（`BUG-055` fixed）；DDP 产物键带 `module.` 前缀；跨模式 resume 与 DDP `validate(raw_model)` 的 EMA 换入待修（`BUG-057` open）；`training.ema` 未知子键静默忽略（`BUG-062` open）。
- **续训后 history / best_epoch / RNG**：history 合并与绝对 epoch 已修（`BUG-028`），RNG 按 `(seed, epoch, rank)` 派生并按 rank 保存（`BUG-033` fixed）——`seed` 非空时续训可逐位复现数据顺序/增广；`persistent_workers` 会被禁用并告警；`one_cycle` 需保持同 `num_epochs` 或显式 `total_steps`（`TD-044`）。
- **调度器语义（P2 起）**：`one_cycle` 已按 optimizer step 调度（`total_steps` 显式或 `epochs × steps_per_epoch`，`max_lr` 缺省取 optimizer 当前 lr）；`plateau` 缺 `monitor` 构建期 `ConfigError`、monitor 键缺失告警并跳过；非 plateau 忽略继承的 `monitor`；`linear_warmup` 拒绝 plateau/one_cycle 主调度器（`BUG-035` fixed）。历史 `one_cycle`/compile 曲线不可比。
- **空 loader / 空数据集（`BUG-070` open）**：非 DDP 下 train/val 为空时当前不总是报错（可能 0 step 完成、指标缺失）；先看启动日志的 `Train batches` / `Val batches` 与 `history.csv`；DDP 下 val 每 rank 0 batch 会 `RuntimeError`。
- **LinearEval 多卡不可用（`BUG-056` open）**：`LinearEvalTask` 直接访问 `model.backbone`，DDP/compile 包装下崩溃；线性评估先用单进程。
- **CPU 上 AMP 无效**：AMP 仅 CUDA 生效，CPU 训练保持 `amp: false` 即可。
- 其他限制与能力缺口见 [../todo/unimplemented.md](../todo/unimplemented.md)，常见报错见 [15-troubleshooting.md](15-troubleshooting.md)；升级迁移见 [15-troubleshooting.md](15-troubleshooting.md) §4.8。

## 7. 相关文档

- [../contracts/05-training.md](../contracts/05-training.md)：`BaseTask`/`Trainer`/`Callback`/checkpoint 公开 API
- [../domain/training-semantics.md](../domain/training-semantics.md)：`DR-TRAIN-01`–`14`（rank0、monitor、EMA、累积、resume、DDP 语义）
- [../domain/artifact-contract.md](../domain/artifact-contract.md)：产物字段与 rank0 归属
- [03-configuration.md](03-configuration.md)、[04-datasets.md](04-datasets.md)、[02-quickstart.md](02-quickstart.md)
- [../architecture/03-training-runtime.md](../architecture/03-training-runtime.md)、[../todo/bugs.md](../todo/bugs.md)
