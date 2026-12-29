# 指标与日志（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: 指标接口 / 注册名 / 预设 / 平均方式 / epoch 汇总语义 / 日志开关 / 训练产物字段变化时
> 相关: [contracts/06-metrics.md](../contracts/06-metrics.md)、[domain/artifact-contract.md](../domain/artifact-contract.md)、[domain/training-semantics.md](../domain/training-semantics.md)、[guides/05-training.md](05-training.md)、BUG-002、BUG-010、BUG-014、BUG-030、BUG-036、BUG-037、BUG-038、BUG-039、BUG-040、BUG-041、BUG-045、BUG-054、BUG-055、BUG-059、BUG-064、[todo/bugs.md](../todo/bugs.md)、[todo/status.md](../todo/status.md)

## 1. 你能做什么

本页回答三件事：**指标怎么算、怎么配、怎么看**——内置指标与组合、预设与平均方式、epoch 汇总后的键名、console/文件/JSONL/TensorBoard 四路日志、训练产物清单，以及当前指标/日志链路的已知缺陷。

不适用：训练全流程与配置注入见 [05-training.md](05-training.md)；产物字段的权威定义以 [artifact-contract.md](../domain/artifact-contract.md) 为准；本页只面向使用者，规则级说明见 [06-metrics.md](../contracts/06-metrics.md)。

## 2. 前置条件

- 已能在项目环境跑通一次训练（安装见 [01-installation.md](01-installation.md)，入口见 [05-training.md](05-training.md)；最小命令 `python tools/train.py --config configs/classification/demo_synthetic.yaml`）。
- 知道 `checkpoint.monitor` / `training.early_stopping.monitor` 要写**真实存在的 epoch 键**（见 §4.6）。
- 会用 `history.csv` / `events.jsonl` 定位一次训练的结果；产物在 `--work-dir` 下，不在代码库。

## 3. 快速步骤

编程式指标的最小闭环（累积 → 计算 → 重置）：

```python
from dvisionix.metrics import Accuracy, MetricCollection, get_preset_metrics

# 三种成员写法可混用：实例 / 配置字典 / 字符串
metrics = MetricCollection([
    Accuracy(),
    {"type": "top_k_accuracy", "k": 3},
    "f1_score",
])
metrics.update(logits, targets)      # 每个 batch 累加，不返回最终值
print(metrics.compute())             # {"accuracy": ..., "top3_acc": ..., "f1": ...}
metrics.reset()                      # 训练侧每个 epoch 由 Task 负责调用

# 预设组合（分割/检测必须给 num_classes）
seg_metrics = get_preset_metrics("segmentation", num_classes=19)
```

读一次训练的产物：

```bash
# 训练后（实际路径含 <experiment>/<run-id> 两层）
head -3 <work_dir>/history.csv              # 每 epoch 一行，行序即 epoch
cat <work_dir>/best_metrics.csv             # 表头 + 1 行，best_epoch 为绝对 epoch（v2.0.2 起）
tail -3 <work_dir>/logs/events.jsonl        # 机器可读事件流
tensorboard --logdir <work_dir>/tb          # tag 形如 epoch/val_loss
```

## 4. 完整参数 / 配置

### 4.1 指标体系：BaseMetric 三方法

所有指标（原子或组合）都继承 `BaseMetric`，构造时基类会先调用一次 `reset()`：

| 方法 | 契约 |
|---|---|
| `reset()` | 清空全部累积状态；`Trainer` 在每个验证 epoch 开始时调用 `task.reset_metrics()` |
| `update(*args, **kwargs)` | 吃一个 batch，**只累加**不返回；成员签名必须与调用方广播的参数一致 |
| `compute()` | 基于全部累积状态计算结果；**不 reset**（reset 由调用方负责） |
| `__call__(*args)` | 便捷入口 = `update` + `compute`，适合单 batch 试算 |
| `name` | 在 `MetricCollection.compute()` 中作为键（重名会被拒绝） |

返回值（`MetricValue`）分三类：原子指标一般为 `float`；`per_class=True` / `average="none"` 为 `list`；组合/预设指标与检测、全景、掩码指标为 `dict`。**不要假设"原子指标都返回标量"**：`mAP` / `mask_mAP` / `PQ` 都返回 dict（见下表）。完整清单：

| 任务 | 指标类（注册名） | `compute()` |
|---|---|---|
| 分类 | `Accuracy`（`accuracy`） | float（Top-1） |
| 分类 | `TopKAccuracy`（`top_k_accuracy`） | float（默认指标名 `top{k}_acc`） |
| 分类 | `Precision` / `Recall` / `F1Score`（`precision` / `recall` / `f1_score`） | float 或 list（默认名 `precision` / `recall` / `f1`） |
| 多标签（P2 新增） | `MultiLabelAccuracy` / `MultiLabelPrecision` / `MultiLabelRecall` / `MultiLabelF1Score` / `MultiLabelAveragePrecision`（`multi_label_accuracy` / `multi_label_precision` / `multi_label_recall` / `multi_label_f1` / `multi_label_map`） | 默认名 `ml_accuracy` / `ml_precision` / `ml_recall` / `ml_f1` / `ml_map`；Accuracy 默认 exact-match（`mode="hamming"` 为逐标签准确率）；P/R/F1 为 float 或逐类 list（`average` 归约）；`multi_label_map` 为宏平均 mAP（float）或逐类 AP list（`average="none"`） |
| 分割 | `MeanIoU`（`mean_iou`） | float 或 list（默认名 `mIoU`，仅 `union>0` 的类参与均值） |
| 分割 | `PixelAccuracy`（`pixel_accuracy`） | float |
| 分割 | `DiceScore`（`dice_score`） | float 或 list（默认名 `dice`） |
| 分割 | `MaskAveragePrecision`（`mask_ap`） | dict：`mask_mAP` / `mask_mAP_50` / `mask_mAP_75` |
| 检测 | `MeanAveragePrecision`（`map` / `mean_average_precision`） | dict：`mAP` / `mAP_50` / `mAP_75`（默认名 `mAP`） |
| 全景 | `PanopticQuality`（`panoptic_quality`） | dict：`PQ` / `SQ` / `RQ`（默认名 `PQ`） |

旧文档的「原子指标清单」遗漏了 `mask_ap` / `panoptic_quality`；P2 又新增了多标签专用指标（`BUG-041` fixed）。以本表、[06-metrics.md](../contracts/06-metrics.md) 与自动生成的 `contracts/_inventory.md` 为准。注册键是 `METRICS` 注册表的键，可用 `build_metric({"type": ...})` 构建单个指标。

### 4.2 组合容器 MetricCollection

```python
MetricCollection(metrics=None, *, task_type=None, num_classes=None, **kwargs)
```

| 项 | 说明 |
|---|---|
| 成员形态 | ① `BaseMetric` 实例；② 配置字典 `{"type": ..., ...}`；③ 字符串（等价 `{"type": 字符串}`）；可混用 |
| 向后兼容 | `MetricCollection(task_type="classification", num_classes=10)` 走预设计算（此时忽略 `metrics`） |
| `add(spec)` | 链式追加成员；返回自身 |
| 汇总规则 | 成员返回 dict → 合并其键；返回标量/list → 以成员 `name` 为键 |
| 重名拒绝 | 构造与 `add()` 均校验 `name` 唯一，重名抛 `ValueError`（避免汇总时静默覆盖）；同名指标请显式改名 |
| 广播约束 | `update` 把**同一组参数**广播给所有成员：检测指标的 `update` 是 5 个列表参数，不能与分类指标（2 个参数）放进同一个 collection，否则 `TypeError`；多标签指标吃 `(B, K)` 多热 targets，不能与单标签分类指标混放 |
| reset 时机 | `compute()` 不 reset；周期重置由 `BaseTask.reset_metrics` / `on_validation_epoch_end` 负责 |

### 4.3 预设组合（两套入口）

函数式 `get_preset_metrics(task_type, num_classes=None, **kwargs) -> MetricCollection`：

| `task_type` | 成员 | 额外 kwargs |
|---|---|---|
| `classification` | Accuracy + Precision + Recall + F1Score | `average`（默认 `macro`） |
| `multi_label`（P2 新增） | MultiLabelAccuracy + MultiLabelPrecision + MultiLabelRecall + MultiLabelF1Score + MultiLabelAveragePrecision | `average`（默认 `macro`）、`threshold`（默认 0.5）、`from_logits`（默认 True）；`num_classes` 可选（标签数 K） |
| `segmentation` | MeanIoU + PixelAccuracy | `ignore_index`（默认 255）、`exclude_classes`、`exclude_background`（默认 `False` = 含背景）；`num_classes` **必填** |
| `detection` | MeanAveragePrecision（默认名 `mAP`） | 透传 `iou_thresholds` / `use_torchmetrics` 等；`num_classes` **必填** |
| 其它 | 抛 `ValueError` | — |

预设类（同样注册进 `METRICS`，`compute()` 返回 dict，可作为自定义组合指标的参考实现）：

| 类（注册名） | 构造 |
|---|---|
| `ClassificationMetrics`（`classification_metrics`） | `(num_classes=None, average="macro", name="classification")` |
| `MultiLabelMetrics`（`multi_label_metrics`，P2 新增） | 多标签预设；成员名 `ml_accuracy`/`ml_precision`/`ml_recall`/`ml_f1`/`ml_map`，支持 `threshold`/`from_logits`/`average` |
| `SegmentationMetrics`（`segmentation_metrics`） | `(num_classes, ignore_index=255, name="segmentation", *, exclude_classes=(), exclude_background=False)`：`exclude_classes`/`exclude_background` 透传给两个原子指标（`BUG-014` fixed） |
| `DetectionMetrics`（`detection_metrics`） | `(num_classes, name="detection", **kwargs)` |

单任务任务类在 `metrics=None` 时自动取预设：分类 → `val_accuracy/val_precision/val_recall/val_f1`；**多标签 → `val_ml_accuracy/val_ml_precision/val_ml_recall/val_ml_f1/val_ml_map`**（`BUG-041` fixed）；分割 → `val_mIoU/val_pixel_accuracy`；检测 → `val_mAP/val_mAP_50/val_mAP_75`；MaskFormer → `val_mask_mAP*`。

### 4.4 平均方式与 per_class

`Precision` / `Recall` / `F1Score` 的 `average` 支持四种；`average="none"` 与 `per_class=True` 都返回**逐类 list**，由 `Trainer` 在 epoch 汇总时展开（§4.6），指标自身不展开：

| 取值 | 含义 | 返回 |
|---|---|---|
| `macro`（默认） | 每类指标等权平均 | float |
| `micro` | 全局 TP/FP/FN 后计算 | float |
| `weighted` | 按各类样本数加权 | float |
| `none` | 逐类返回 | list[float] |
| 其它 | 在 `compute()` 时抛 `ValueError`（构造期不校验，别写进长期配置） | — |

`MeanIoU` / `DiceScore` 用 `per_class=True` 返回逐类 list（mIoU 的均值只统计 `union>0` 的类；Dice 只统计 `denom>0` 的类）。指标**必须累积后再算**：mIoU / mAP / macro-F1 的「逐 batch 平均」不等于全局值。

**分割的背景/void 口径（v2.1 起，`BUG-014` fixed）**：`update` 阶段过滤 `ignore_index` 像素（DVX 的 void 像素为 `semantics.ignore_index`，默认 255）；`exclude_classes` / `exclude_background` 是**报告口径**过滤器——`MeanIoU`/`DiceScore` 只把被排除类从逐类均值中剔除（其他类 TP/FP/FN 仍按完整混淆矩阵计算，把前景预测成背景仍会被惩罚），`PixelAccuracy` 忽略被排除类的 GT 像素，`per_class=True` 时被排除类返回 `nan`（避免把占位 0 误读为真实 IoU）。默认都不排除，保持历史口径；需要 Cityscapes 口径时显式开。

**分类的类空间（v2.0.2 起，`BUG-037` fixed）**：`num_classes=None` 时混淆矩阵随 batch 出现更大 label 动态扩展（整个生命周期只告警一次，不再静默丢类或 reshape 崩）；显式固定 `num_classes` 时越界标签/预测抛 `ValueError`（提示改成 `None` 自动推断）。

**多标签指标口径（P2 起，`BUG-041` fixed）**：输入为 `(B, K)` 多热 targets 与 logits；`from_logits=True`（默认）先 `sigmoid` 再按 `>= threshold`（默认 0.5）二值化，`from_logits=False` 视输入为概率。`MultiLabelAccuracy` 默认 `mode="exact"`（整样本 K 个标签全对才计 1），`mode="hamming"` 为正确标签位比例。`MultiLabelPrecision/Recall/F1` 按标签累积 TP/FP/FN，`average` 支持 `micro` / `macro`（默认，活跃标签平均）/ `weighted` / `none`（逐类 list）。`multi_label_map` 为逐类 101-point 插值 AP 的宏平均（`average="macro"` 默认，返回 float；无正样本的标签不参与；`average="none"` 返回长度 K 列表，无正样本标签为 `nan`）。默认预设 `multi_label_metrics` 的键为 `ml_accuracy`/`ml_precision`/`ml_recall`/`ml_f1`/`ml_map`。`num_classes=None` 时由 batch 动态推断标签数。`MultiLabelTask` 构建期拒绝内置单标签指标（`ConfigError`，用户自定义指标放行）。**历史多标签任务指标不可比**。

**分割 `ignore_index` 边界（`BUG-059` open）**：指标只在 `update` 过滤其自身配置的 `ignore_index`（默认 255）；数据 spec 的 `semantics.ignore_index` 目前不会自动传入指标，改成非 255 值时指标仍按 255 过滤（`-1` 也会被拒）。修复前保持 `semantics.ignore_index`、`loss.ignore_index`、指标 `ignore_index` 一致（默认 255）。

### 4.5 配置化指标（v2.0.2 起 YAML 可用，`BUG-030` fixed）

`tools/train.py` 的 `metrics:` 与 `MetricCollection(metrics=...)` 走同一入口 `normalize_metric_specs`，支持四种形态（可混用）：

| 写法 | 语义 |
|---|---|
| YAML list：`metrics: [{type: accuracy}, {type: f1_score, average: macro}]` | 逐项构建；每项可以是注册名字符串 / `{type: ...}` 单条配置 / `{指标名: 参数}` 映射 |
| 单条 dict：`metrics: {type: accuracy}` | 单个自定义指标（带 `_name_` 亦然） |
| 映射：`metrics: {accuracy: {}, top_k_accuracy: {k: 3}}` | 逐项转 `{"type": 指标名, **参数}`，**参数保留**；参数里不能再写 `type` |
| 字符串：`metrics: accuracy` | 等价 `{type: accuracy}` |

- 不写 `metrics`（或写 `null`）= 使用任务默认预设（§4.3）；**空 list `metrics: []` = 显式不启用任何指标**（例如只靠 `val_loss` 选 best）。
- 非法形态（数字/布尔/嵌套 list/未知指标名/参数与构造签名不符）在装配期抛 `ConfigError`，带注册名与合法写法提示。
- 显式 `metrics` **覆盖**任务默认预设而不是叠加；多任务分类的 `metrics` 还支持 `{任务名: 模板}` 映射（由 `MultiTaskClassificationTask` 解释）。
- **多标签任务**：不写 `metrics` 用 `multi_label_metrics` 预设；显式配置内置单标签/其它任务指标会抛 `ConfigError`（`BUG-041` fixed），`multi_label_*` 指标与用户自定义指标放行。`val_ml_*` 是默认日志键，配 monitor 时注意前缀。
- 编程式仍可直接传 `MetricCollection([...])` 或配置文件 dict 的 list；任务在 `__init__` 里自建 `MetricCollection` 也完全可用。

### 4.6 指标与 epoch 汇总（键名、展开、monitor）

每个 epoch 的日志键由三部分组成，最终写入 `history.csv` / JSONL / TensorBoard：

| 来源 | 键名 | 示例 |
|---|---|---|
| 训练步返回的标量（含 `loss`） | `train_<key>` | `train_loss`、`train_acc` |
| 验证步返回的标量 | `val_<key>` | `val_loss` |
| `task.on_validation_epoch_end()` 的任务指标 | `val_<metric>`；多任务为 `val_<task>_<metric>`；多标签默认 `val_ml_*` | `val_accuracy`、`val_mIoU`、`val_mAP`、`val_licence_accuracy`、`val_ml_accuracy` |
| 非标量（list/tuple）指标 | 展开为 `<key>_0`、`<key>_1`…（逐类信息不取均值） | `val_dice_0 … val_dice_3` |

汇总语义（违反会得到「看着正常但结果错」的训练）：

- `on_validation_epoch_end()` **每个验证 epoch 只调用一次**：它 compute 后立即 reset；`Trainer` 不得二次调用（二次调用得到全 0 并覆盖正确值）。
- `monitor` 必须是 epoch 日志中**真实存在**的键：`checkpoint.monitor` / `training.early_stopping.monitor` 键拼错仍**静默失效**（best.pt 永不产出、早停永不触发，`DR-TRAIN-03`）；`scheduler: reduce_on_plateau/plateau` 缺 `monitor` 在**构建期**抛 `ConfigError`，monitor 键存在但 epoch 日志缺该键时每 epoch 告警并跳过 `scheduler.step()`（`BUG-035` fixed）；非 plateau 调度器忽略 `monitor`。
- **P2 行为变化**：`torchmetrics` 后端空预测/无 GT 等由 `-1` 哨兵清洗为 `0.0` + 告警（`BUG-040` fixed）；全景严格 `IoU > 0.5` 与 COCO 宏平均 SQ（`BUG-038` fixed）；MaskAP 数值不变、仅内存/耗时优化（`BUG-039` fixed）；`val_ml_*` 为多标签默认键（`BUG-041` fixed）。**这些口径变更使历史指标/日志不可比**。
- 命名区分大小写：用 `val_mIoU` / `val_mAP` / `val_accuracy`，不是 `val_miou` / `val_map`。不确定时先训 1 epoch 看 `history.csv` 表头。
- 空状态（首个 epoch 尚无数据）返回 0.0 / 全 0 dict，属正常现象，不应据此判断失败。

### 4.7 日志体系（四路输出与开关）

| 输出 | 开启方式 | 内容/字段 |
|---|---|---|
| console | `get_logger(..., console=True)`（默认；`console=False` 关闭；`TrainingLogger` 同名参数透传）；Trainer 内置 `ProgressBar` 每 `training.log_interval` 个 batch 打印进度与 epoch 汇总 | `[时间][logger 名][级别] 消息` |
| file | `get_logger(name, log_dir=...)` → 自动生成 `logs/<name>_<YYYYmmdd-HHMMSS>.log`；`log_file=` 可指定路径 | 同 console 行格式 |
| JSONL | `TrainingLogger(..., log_dir=...)` → `logs/events.jsonl`，每条一行 JSON | `metrics` 事件：`event/step/mode/metrics`（float 保留 8 位）；`train_end` 事件：`event/epochs/global_step`；`log_event(name, **fields)` 原样追加 |
| TensorBoard | `TrainingLogger(..., tb_dir=...)` → `tb/`；依赖 `tensorboard`，缺失时自动降级 no-op | 标量 tag 固定 `<mode>/<metric>`，epoch 级为 `epoch/<metric>`；step=epoch |

入口脚本里实际存在**两个日志器**：`tools/train.py` 用 `get_logger("dvisionix.train", log_dir=work_dir/logs)` 记录配置/任务/工作目录；`Trainer` 自建 `TrainingLogger("dvisionix.trainer", log_dir=work_dir/logs, tb_dir=work_dir/tb)` 记录设备、进度、epoch 汇总。因此日志目录下通常同时有 `dvisionix.train_*.log` 与 `dvisionix.trainer_*.log`，以及 `events.jsonl`。

要点与坑：

- **rank0 归属**：`history.csv` / `best_metrics.csv` / JSONL / TensorBoard 只由 rank0 写；训练结束自动导出的 `best.onnx` 也**仅 rank0 写盘**（`BUG-010` fixed）；`ema_last.pt` 自 P2 起**仅 rank0 原子写盘**（非 rank0 记录 info 跳过 + 末尾 barrier，`BUG-055` fixed）。
- **DDP 验证标量已是全局值（v2.0.2 起）**：`val_loss` 等验证标量按**样本数加权** all-gather 后求均值，日志 / best / 早停 / plateau 与单卡同口径；**历史多卡实验（旧版各 rank 分片口径）不可比**（`BUG-002` 已修复）。rank≠0 的**任务指标**（`val_accuracy` 等）仍为 0/不完整（`BUG-054`、`DR-TRAIN-13`），跨 rank 消费请以 rank0 的 `history.csv` 为准。P2 的 `drop_last=True` 使 val 只覆盖保留子集（按实际覆盖样本数加权，`BUG-032` fixed、`TD-051`）；验证 all-gather 会整批传输全分辨率预测/标签，高分辨率分割/实例掩码可能吃内存/通信（`BUG-064` open）。
- **`logger.close()` 当前无人调用**：`TrainingLogger.close()` 会关闭 TB writer 与文件句柄，但 `Trainer` 训练结束后没有调用它（`TD-008`）。单进程训练靠进程退出回收；同一进程内连续多次训练/长驻服务请显式 `trainer.logger.close()`，否则句柄与 TB 事件可能滞留。
- **分布式评估通信统计**：每次分布式验证会打印一次，也可 `trainer.gather_report()` 读取 `{calls, ms_total, ms_per_call, local_samples, ms_per_sample}`（只统计评估 gather，不含训练通信）。
- 回调与库代码统一走 `trainer.logger`，不直接 `print`；手工记录指标可用 `from dvisionix.utils import get_logger, log_metrics`（`log_metrics(logger, {...}, step=..., stage="val")`）。

## 5. 输出与产物

所有训练产物落在同一个 `work_dir`（默认在代码库外：`~/dvisionix_runs/<experiment>/<时间戳>-<配置哈希>/`；`torchrun` 下 run-id 为确定性哈希）。字段级权威定义见 [artifact-contract.md](../domain/artifact-contract.md)，这里只列与指标/日志相关的部分：

| 产物 | 何时出现 | 指标/日志相关语义 |
|---|---|---|
| `config.resolved.yaml` | 始终 | 本次生效配置快照，复现与排查用（`DR-CFG-07`） |
| `history.csv` | 有 `work_dir` 且至少完成 1 个 epoch | 每 epoch 一行，**行序即 epoch（无 `epoch` 列）**；列=所有 epoch 键的并集，缺失写空串；仅 rank0 写 |
| `best_metrics.csv` | monitor 键真实存在且有 history | 表头 + 1 行；`best_epoch` 是**绝对 epoch**（v2.0.2 起；续训合并 history 后仍指真实 epoch）；与 `best.pt` 同源（`ModelCheckpoint.monitor/mode`） |
| `logs/dvisionix.train_*.log`、`logs/dvisionix.trainer_*.log` | 始终 | console/file 结构化日志 |
| `logs/events.jsonl` | 始终 | 机器可读事件流（`metrics` / `train_end` / 自定义事件），仅 rank0 |
| `tb/` | 安装 `tensorboard` 且有 epoch 日志 | tag=`epoch/<metric>`，step=epoch；缺失依赖时目录存在但无事件 |
| `checkpoints/best.pt`、`last.pt` | monitor 改善 / 每 epoch | best 与 `best_metrics.csv` 同源；`--trusted` 才能被 infer/export 加载；`checkpoint.filename` / `save_every_n_epochs` 可另存模板/周期 checkpoint（`BUG-050` fixed） |
| `ema_last.pt` | `training.ema.enabled=true` 且 `save_final=true` | 纯 float state_dict（恒 CPU）；**仅 rank0 原子写盘**（非 rank0 跳过 + barrier，`BUG-055` fixed）；失败保留旧产物 |
| `best.onnx` + `best.onnx.json` | `training.export_best_onnx=true` 且存在 best.pt | 训练结束自动导出；**仅 rank0 写盘**（`BUG-010` 已修复）；sidecar `preprocess` 与训练/推理归一化同源（`BUG-045` fixed） |

「为什么我的 work_dir 没有 X」先查 [artifact-contract.md](../domain/artifact-contract.md) §1.1 的开关速查表：`best.pt` / `best_metrics.csv` 缺失最常见原因是 monitor 拼错；`ema_last.pt` / `best.onnx` 默认关闭。

## 6. 常见问题与限制

**v2.0.2 / v2.1 起已修复的指标问题**（历史实验曲线/指标不可比，重跑后按新口径比较；P2 修复经 `ADR-0015` 记录）：

| 已修复 | 变化 |
|---|---|
| `BUG-014` | 分割 void 像素（`ignore_index`）真正过滤；新增 `exclude_classes`/`exclude_background` 报告口径（默认仍含背景） |
| `BUG-037` | 分类指标 `num_classes=None` 时类空间动态扩展；固定 `num_classes` 越界改为 `ValueError` |
| `BUG-030` | `metrics:`/`loss:` 配置形态可用（§4.5） |
| `BUG-036` | `LinearEvalTask` 默认指标与分类预设一致，`monitor: val_accuracy` 能产出 best |
| `BUG-002` | DDP 验证标量按样本数加权全局化（`val_loss` 与单卡同口径） |
| `BUG-038`（P2） | 全景严格 `IoU > 0.5`（边界 0.5 计 FP/FN）、SQ 按 COCO 宏平均（TP=0 类计入分母贡献 0）；历史 PQ/SQ/RQ 不可比 |
| `BUG-039`（P2） | MaskAP 紧致 bbox 缓存 + IoU 矩阵复用 + bbox 粗筛；**数值不变**，内存/耗时显著下降；内部不再保存全分辨率 `"mask"`（`TD-045`） |
| `BUG-040`（P2） | torchmetrics 后端负值/`-1`→`0.0`、`nan/inf`/缺失→`0.0`、`>1`→`1.0`，`last_sanitized` 记录 + 告警一次；历史 torchmetrics 指标不可比 |
| `BUG-041`（P2） | 多标签专用指标 + `multi_label_metrics` 预设，默认 `val_ml_*`；`MultiLabelTask` 拒绝内置单标签指标（构建期 `ConfigError`，自定义放行）；历史多标签指标不可比 |

**2026-12-15 新登记 open（暂缓修复，见 [bugs.md](../todo/bugs.md) §5）与指标/日志相关的边界**：

| 缺陷 | 影响 | 规避 |
|---|---|---|
| `BUG-059` | `semantics.ignore_index` 仅数据侧生效；loss/指标按各自 `ignore_index`（默认 255），`-1` 被拒 | 三处保持 255（或手工对齐并避开 `-1`） |
| `BUG-064` | DDP 验证 all-gather 整批全分辨率预测/标签 → 大掩码内存/通信压力 | 高分辨率实例/全景评估先小样本试跑；必要时减小 batch |
| `BUG-058` | YOLOv10 空 GT 图零梯度/整批空 GT 反向崩（影响验证/训练汇总） | 避免整批空 GT |
| `BUG-076` / `BUG-077` / `BUG-078` | 真实数据治理缺口：内容级重复跨 split、`group_by: dir` 空 val、`pred_score` 阈值/审计语义 | 见 [04-datasets.md](04-datasets.md) §4.7 与 [../todo/real-data-audit.md](../todo/real-data-audit.md) |

**日志/汇总常见误解**：

- 「所有原子指标都返回标量」——错，检测 mAP / MaskAP / 全景 PQ 返回 dict；`per_class`/`average="none"` 返回 list；多标签 `multi_label_map` 返回 float（宏平均）或 list（`average="none"`），不是 dict。
- 「rank≠0 的 `val_*` 恒为 0」——只对任务指标成立；验证标量（`val_loss` 等）自 v2.0.2 起是**全局按样本加权值**，与单卡同口径（§4.7）。
- 「产物都已 rank0 化」——P2 起 `ema_last.pt` 也**仅 rank0 原子写盘**（`BUG-055` fixed）；`best.onnx` 自 v2.0.2 起仅 rank0 写盘（`BUG-010` fixed），`best.pt`/`last.pt` 经 `save_checkpoint` 的 rank0 守卫（§4.7）。
- 「`logger.close` 会自动调用」——当前没有（`TD-008`），同一进程多次训练请手动关闭。

更多排障（指标为 0、best 不产出、DDP 指标异常）见 [15-troubleshooting.md](15-troubleshooting.md)。

## 7. 相关文档

- [06-metrics.md](../contracts/06-metrics.md)：指标 API 契约（`C-MET-*`，权威签名与错误行为）
- [artifact-contract.md](../domain/artifact-contract.md)：`history.csv` / JSONL / TensorBoard / checkpoint 等产物契约（`DR-ART-*`）
- [training-semantics.md](../domain/training-semantics.md)：`train_`/`val_` 前缀、monitor、rank0 语义（`DR-TRAIN-*`）
- [05-training.md](05-training.md)：训练入口、配置、DDP/AMP/EMA/resume
- [15-troubleshooting.md](15-troubleshooting.md)：常见错误与口径陷阱
- [docs/todo/bugs.md](../todo/bugs.md)、[docs/todo/unimplemented.md](../todo/unimplemented.md)、[docs/todo/status.md](../todo/status.md)：当前缺陷、已知限制与状态基线
