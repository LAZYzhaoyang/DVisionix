# 训练（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: `tools/train.py` 参数、任务类型、训练配置键、DDP/AMP/累积/EMA/早停行为、checkpoint 或产物布局变化时
> 相关: [../contracts/05-training.md](../contracts/05-training.md)、[../domain/training-semantics.md](../domain/training-semantics.md)、[../domain/artifact-contract.md](../domain/artifact-contract.md)、`BUG-028`、`BUG-029`、`BUG-030`、`BUG-036`、`BUG-054`、[../todo/bugs.md](../todo/bugs.md)

## 1. 你能做什么

用 `tools/train.py` 跑配置驱动的单卡 / 单机多卡训练，并知道产物在哪、断点续训怎么用、多卡当前语义与已知限制。适用于分类、检测、分割、路由式多任务分类、SimCLR 五类配置驱动任务；自定义任务 / 回调 / 组件编程式接入见 [../contracts/05-training.md](../contracts/05-training.md)。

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

### 4.2 任务类型（配置驱动 5 类）

| `task_type` | 数据 | 说明 |
|---|---|---|
| `classification` | DVX `classification` / `CustomDataset` / 合成 / 公开预设 | 单标签分类（含度量学习头） |
| `detection` | DVX `detection` / 公开预设 | 目标检测；`model.num_classes` 须与 spec 一致 |
| `segmentation` | DVX `segmentation` / 公开预设 | 语义分割；`loss.ignore_index` 与 spec 口径要对齐 |
| `multi_task_classification` | DVX `multi_task_classification` | 路由式多任务；**没有全局 `model.num_classes`**，类别数写在 `model.heads`，DDP 需 `find_unused_parameters: true` |
| `simclr` | `CustomDataset` / 合成（DVX 枚举不含，契约校验跳过） | 自监督对比学习 |

- `multi_label` / `maskformer` / `linear_eval` 三类任务类存在，但**只有编程式/模板入口**，未接入 `tools/train.py`（`LIM-015`）；其中 `linear_eval` 模板的默认指标自 v2.0.2 起与分类预设一致（`monitor: val_accuracy` 能产出 best，`BUG-036` fixed）。
- 数据源由 `data.dataset` 决定：`dvx`（需 `data.spec`）/ `custom` / `synthetic` / 公开预设名；`synthetic` 不支持多任务（`LIM-016`）。

### 4.3 训练配置（真实存在的键）

| 能力 | 配置键 | 说明 |
|---|---|---|
| 轮数 / batch / 设备 | `training.num_epochs` / `batch_size` / `device` / `strategy` / `devices` / `seed` | `strategy: auto` 依据进程组或 `RANK`/`WORLD_SIZE` 判 DDP |
| 优化器 | `training.optimizer: {type, lr, weight_decay, ...}` | 注册名 `adam` / `adamw` / `sgd` / `rmsprop`；其余键透传 |
| 调度器 | `training.scheduler: {type, monitor, ...}` | `cosine`/`cosine_annealing`、`reduce_on_plateau`/`plateau`、`step`、`multi_step`、`one_cycle`、`linear_warmup`/`warmup`；每 **epoch** step 一次 |
| AMP | `training.amp: true` | 仅 CUDA 生效；CPU/MPS 静默关闭 |
| 梯度累积 | `training.accumulate_grad_batches: N` | 分母是当前累积窗口的**实际长度**（尾窗不按 N 除） |
| 梯度裁剪 | `training.gradient_clip_val: 1.0` | 范数裁剪（`clip_grad_norm_`）；值裁剪是**编程式**参数 `Trainer(gradient_clip_value=…)`，不是配置键——YAML 写 `training.gradient_clip_value` 无效（`BUG-054`） |
| EMA | `training.ema: {enabled, decay, decay_warmup_epochs, swap_for_validation, save_final}` | 验证期换入 EMA 权重；`save_final: true` 导出 `ema_last.pt`。**不是** `training.callbacks`。GPU + `--resume` 的设备不匹配已修复（`BUG-004`），恢复后的影子随模型设备、`ema_last.pt` 恒为 CPU float |
| 早停 | `training.early_stopping: {enabled, monitor, mode, patience, min_delta, restore_best_weights}` | 配置驱动的 patience 默认 10；`restore_best_weights` 从内存快照或磁盘 `best.pt` 恢复，自动剥 DDP/compile 包装前缀，DDP 下 rank0 恢复后广播（`BUG-029` fixed） |
| checkpoint | `checkpoint: {save_dir, monitor, mode, save_best_only, save_last}` | `best.pt` 由 `monitor`/`mode` 选出 |
| 性能开关 | `training.compile` / `channels_last` / `log_interval` / `export_best_onnx` | compile 失败降级；channels_last 失败忽略；`export_best_onnx` 训练后导出 `best.onnx`+sidecar（DDP 下**仅 rank0** 写盘，产物唯一） |
| 数据加载 | `training.num_workers` / `pin_memory` / `persistent_workers` / `prefetch_factor` / `non_blocking` | `persistent_workers` / `prefetch_factor` 仅在 `num_workers>0` 时传入；`non_blocking` 写入 Task 搬运 |
| 多任务 DDP | `training.find_unused_parameters: true` | 路由式多任务一个 batch 未必覆盖全部 head，必须开启 |

- **monitor 键必须真实存在**：`checkpoint.monitor` / `early_stopping.monitor` / scheduler 的 `monitor` 要写成 epoch 日志里的键（如 `val_loss`、`val_accuracy`；多任务为 `<task>_<metric>` 再带 `val_` 前缀）。键不存在时 best/早停/plateau **静默失效**（`DR-TRAIN-03`）。
- **`loss` 支持单 dict / 注册名字符串 / YAML list 多损失组合**（每项按 `weight` 加权求和；空 list 抛 `ConfigError`）；**`metrics` 支持 YAML list / 单 dict / `{指标名: 参数}` 映射 / 字符串**，不写 = 任务默认预设，空 list = 显式不启用任何指标（`BUG-030` fixed，示例见 [03-configuration.md](03-configuration.md) §4.5 与 [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.5）。
- 检测任务里 `loss.num_classes` 缺失时入口会自动注入 `model.num_classes`；多损失 list 只注入构造签名真正接受该参数的子损失。
- 检测 loss 的 `use_giou` 已移除，改用 `giou_weight` / `l1_weight`（详见 [../../CHANGELOG.md](../../CHANGELOG.md)）。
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
- **验证标量是全局值（v2.0.2 起）**：`val_loss` 等验证标量按**样本数加权** all-gather 后求均值，DDP 的 history / best / 早停 / plateau 与单卡同口径；单卡结果不变，但**历史多卡曲线不可比**（旧版是各 rank 本地分片，`BUG-002` 已修复）。rank≠0 的**任务指标**（`val_accuracy` 等）仍为 0/不完整（`BUG-054`），跨 rank 消费请以 rank0 的 `history.csv` 为准。
- **scheduler 仅 rank0 step + 广播 LR/状态**（`BUG-003` 已修复）：基于 monitor 的 scheduler（如 `reduce_on_plateau`）不再因各 rank 指标不一致而 LR 静默分叉。
- **检测 / MaskFormer 的 DDP 验证可用**：任务在调用 `decode` / 读取 `needs_batch` 前会自动剥掉 DDP / `torch.compile` 包装（`BUG-001` 已修复），单卡行为不变。
- **训练结束自动导出仅 rank0 写盘**（`training.export_best_onnx`，`BUG-010` 已修复），不会再多 rank 竞争写同一 ONNX/sidecar。
- 每个 rank 分不到任何 val batch 时直接 `RuntimeError`（val 数据量太小），需增大数据或减小 batch。
- **P1 批次新增的 DDP 语义**（checkpoint v2 history 合并、EarlyStopping rank0 恢复广播、Mask2Former 全层）已在 CPU gloo 2 rank 用例覆盖；NCCL 多卡/多机仍靠人工验证（`TD-040`，多机本身未实现见 `LIM-010`）。
- 仍未修的 DDP 工程项（影响复现/口径，不影响「能跑」）：`DistributedSampler` 未 `drop_last`（`BUG-032`）、resume RNG（`BUG-033`）、EMA 按 micro-batch 更新（`BUG-034`）、`train_*` 仍为各 rank 本地分片（`TD-034`）、scheduler/compile 边界（`BUG-035`）、`ema_last.pt` 无 rank0 守卫（`BUG-055`）。**多卡训练前先读 [../todo/bugs.md](../todo/bugs.md)。**

### 4.5 resume 与 checkpoint 契约

```bash
python tools/train.py --config <cfg> --work-dir <base> --resume auto     # 续最近一次
python tools/train.py --config <cfg> --resume /abs/run/checkpoints/last.pt
python tools/train.py --config <cfg> --force                             # 忽略 resume
```

- 配置内 `resume: true/auto/latest/<path>` 也能用，但 `resume` 参与配置哈希，写进 YAML 会让续训被 `config_hash` 校验拒绝；**推荐命令行**。
- 续训会校验 `schema_version` / `task_type` / `model_type` / `config_hash`，不一致默认拒绝（需显式 `allow_config_mismatch` 才能放行，仅库 API）。
- `checkpoints/best.pt`、`last.pt` 是**完整 Trainer checkpoint**（含优化器/RNG/回调状态等非张量对象），推理/导出必须显式 `--trusted`；只读权重可用 `load_backbone`（默认安全模式）。
- **checkpoint schema v2（v2.0.2 起）**：checkpoint 新增 `history` / `history_epochs` 字段。续训后 `history.csv` 是「续训前 + 续训后」合并写入（不再覆盖），`best_metrics.csv` 的 `best_epoch` 是**绝对 epoch**（`BUG-028` fixed）；v1 旧 checkpoint 可读（历史视为空，续训最后一行按 `saved_epoch` 推绝对 epoch）。外部工具/旧加载器读完整 checkpoint 时请按 `schema_version` 升级。
- **早停 best 恢复已修复**（`BUG-029`）：一律作用在未包装模型上，DDP 下 rank0 恢复后广播完整 state_dict；覆盖率过低会明确报错。
- 仍存在的 resume 边界：RNG 恢复不完整（`BUG-033`，P2），续训后数据顺序/增广不保证逐位复现。checkpoint 字段与加载语义见 [../contracts/05-training.md](../contracts/05-training.md) 的 `C-TRAIN-07`。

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
| `logs/` | 总是 | 文本日志 `<logger>_<timestamp>.log` + `events.jsonl` |
| `tb/` | 有 epoch 日志（tensorboard 缺失时写入 no-op） | tag 形如 `epoch/<metric>`，step = epoch |
| `ema_last.pt` | `training.ema.enabled` 且 `save_final` | 纯 float state_dict（恒为 CPU）；仍无 rank0 守卫（`BUG-055`，P2 未修） |
| `best.onnx` + `.json` | `training.export_best_onnx: true` 且存在 `best.pt` | sidecar 含输入输出/opset/preprocess/校验误差；DDP 下**仅 rank0** 导出（产物唯一） |

「为什么没有 X」先查上表条件：没有 val_loader、monitor 拼错、开关未开是最常见原因。

## 6. 常见问题与限制

- **best.pt 不产出**：monitor 键写错或不存在（如写 `accuracy` 而非 `val_accuracy`），best/早停/plateau 全部静默失效；先查 `history.csv` 列名。
- **训练能跑但多卡结论要谨慎**：验证标量已全局加权（`val_loss` 与单卡同口径，`BUG-002` 已修复），但 sampler 未 `drop_last`（`BUG-032`）、`train_*` 仍是本地分片（`TD-034`）、resume RNG 不完整（`BUG-033`）等仍会影响口径与复现；历史多卡曲线与当前实现不可比。
- **EMA 相关**：必须配 `training.ema`；GPU + resume 设备不匹配已修复（`BUG-004`），累积窗口内仍按 micro-batch 更新（`BUG-034`），`ema_last.pt` 无 rank0 守卫（`BUG-055`，P2）。
- **续训后 history / best_epoch**：已改为合并写入与绝对 epoch（`BUG-028` fixed）；但 RNG 不完整（`BUG-033`）仍可能让续训数据顺序变化，重要实验建议从 `best.pt` 重新评估。
- **调度器语义**：`one_cycle` 内部按 per-batch 语义构造但 Trainer 每 epoch 才 step，曲线不符合预期（`BUG-035`，P2）；plateau 的 monitor 缺失会静默不 step。
- **CPU 上 AMP 无效**：AMP 仅 CUDA 生效，CPU 训练保持 `amp: false` 即可。
- 其他限制与能力缺口见 [../todo/unimplemented.md](../todo/unimplemented.md)，常见报错见 [15-troubleshooting.md](15-troubleshooting.md)。

## 7. 相关文档

- [../contracts/05-training.md](../contracts/05-training.md)：`BaseTask`/`Trainer`/`Callback`/checkpoint 公开 API
- [../domain/training-semantics.md](../domain/training-semantics.md)：`DR-TRAIN-01`–`14`（rank0、monitor、EMA、累积、resume、DDP 语义）
- [../domain/artifact-contract.md](../domain/artifact-contract.md)：产物字段与 rank0 归属
- [03-configuration.md](03-configuration.md)、[04-datasets.md](04-datasets.md)、[02-quickstart.md](02-quickstart.md)
- [../architecture/03-training-runtime.md](../architecture/03-training-runtime.md)、[../todo/bugs.md](../todo/bugs.md)
