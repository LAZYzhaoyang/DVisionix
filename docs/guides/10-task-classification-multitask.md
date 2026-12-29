# 分类、多标签与多任务分类（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: 分类/多标签/路由式多任务/SimCLR/线性评估的配置键、默认损失与指标、margin 头语义、DDP 要求或已知限制变化时（改 `dvisionix/training/tasks/`、`dvisionix/models/classifiers/`、`dvisionix/models/heads/classification/`、`configs/classification/`、`configs/examples/dvx_*.yaml` 必须同步本页）
> 相关: [contracts/04-models.md](../contracts/04-models.md)（C-MOD-16/17）、[contracts/06-metrics.md](../contracts/06-metrics.md)、[decisions/0006-routed-multi-task.md](../decisions/0006-routed-multi-task.md)、ADR-0009、BUG-020、BUG-025、BUG-030、BUG-036、BUG-037、BUG-041、BUG-050、BUG-056、BUG-062、BUG-068、BUG-069、LIM-002、LIM-009、LIM-014、LIM-015、LIM-016、[todo/bugs.md](../todo/bugs.md)、[todo/unimplemented.md](../todo/unimplemented.md)

本页覆盖「图像分类家族」的六条使用路径：单标签分类、度量学习（margin 头）、多标签、路由式多任务分类、SimCLR 自监督、线性评估。任务/模型/数据的三级契约与配置键语义以 [contracts/04-models.md](../contracts/04-models.md)、[contracts/05-training.md](../contracts/05-training.md) 为准；本页只讲「怎么用、怎么不错」。

## 1. 你能做什么

| 场景 | 配置 `task_type` | 实际任务类 | 入口 |
|---|---|---|---|
| 单标签分类 | `classification` | `ClassificationTask` | 配置驱动（`tools/train.py`） |
| 度量学习（ArcFace 等 margin 头） | `classification` | `ClassificationTask` + margin 分类头 | 配置驱动（换 `model.head`） |
| 多标签分类（一张图多个同一类表标签） | **无**（schema 不接受 `multi_label`） | `MultiLabelTask` | **仅编程式**（LIM-015） |
| 路由式多任务分类（一图一任务、任务类表独立） | `multi_task_classification` | `MultiTaskClassificationTask` | 配置驱动 |
| SimCLR 自监督对比学习 | `simclr` | `SimCLRTask` | 配置驱动 |
| 线性评估（冻结骨干 + 线性头） | `classification` + `task.type: LinearEvalTask` | `LinearEvalTask` | 模板（`configs/classification/linear_eval.yaml`） |

**不适用**：检索 / re-ID（LIM-009）；多任务分类的推理与导出（LIM-002）；多任务下跨任务共享标签空间（ADR-0006 明确不做）；多标签的 CLI 训练入口（LIM-015）。

> 注意区分两个「任务类型」：`BaseModel.task_type` 只有 `classification` / `detection` / `segmentation` 三值，而训练入口的配置 `task_type` 有五个值（多出 `multi_task_classification`、`simclr`），见 C-MOD-03。多任务模型用 `supported_tasks` 声明能力（DR-MODEL-11）。

## 2. 前置条件

- **环境**：必须在项目 conda 环境内执行（`conda activate dvisionix`，或直接用 `/data/lzy/Env/condaEnvs/dvisionix/bin/python`）；默认 shell 的 `python` 没有 torch。
- **数据**：分类/多任务建议用 DVX 标准数据集（一份 `dvx_dataset.yaml` + 数据根目录）。**四套真实数据（分类 `cls` / 检测 `det` / 多任务 `multicls` / 分割 `seg`）的目录、体检与切分见 [04-datasets.md](04-datasets.md)**；spec 字段与切分语义见 [contracts/03-data.md](../contracts/03-data.md)、[domain/data-semantics.md](../domain/data-semantics.md)。
- **训练入口**：`--work-dir`、`--resume`、`--cfg-options`、DDP 与产物布局见 [05-training.md](05-training.md)；配置继承与 CLI 覆盖见 [03-configuration.md](03-configuration.md)。
- **推理/导出**：完整 Trainer checkpoint（`best.pt` / `last.pt`）需 `--trusted` 才能被 `tools/infer.py` / `tools/export.py` 加载，详见 [12-inference.md](12-inference.md)、[13-export-deployment.md](13-export-deployment.md)。

## 3. 快速步骤

### 3.1 合成数据自检（无真实数据）

```bash
PY=/data/lzy/Env/condaEnvs/dvisionix/bin/python
$PY tools/train.py --config configs/classification/demo_synthetic.yaml \
  --work-dir /tmp/dvx_cls_demo --force
```

### 3.2 真实 DVX 单标签分类

```bash
$PY tools/train.py --config configs/examples/dvx_classification.yaml \
  --cfg-options data.spec=/abs/path/cls/dvx_dataset.yaml \
  --work-dir /tmp/dvx_cls --force
```

### 3.3 路由式多任务分类（单卡 / 多卡）

```bash
# 单卡
$PY tools/train.py --config configs/examples/dvx_multi_task.yaml \
  --cfg-options data.spec=/abs/path/multicls/dvx_dataset.yaml \
  --work-dir /tmp/dvx_mt --force

# 多卡（配置里必须已写 training.find_unused_parameters: true，见 §4.4）
torchrun --nproc_per_node=2 tools/train.py \
  --config configs/examples/dvx_multi_task.yaml \
  --cfg-options data.spec=/abs/path/multicls/dvx_dataset.yaml \
  --work-dir /tmp/dvx_mt_ddp --force
```

> 训练结束后，工作目录在 `<--work-dir>/<experiment>/<时间戳>-<配置哈希>/` 下，`checkpoints/best.pt`、`history.csv` 等产物见 §5。

## 4. 完整参数 / 配置

### 4.1 单标签分类

最小可复制配置（与 `configs/examples/dvx_classification.yaml` 同构）：

```yaml
_base_: "../../dvisionix/config/defaults/classification.yaml"

experiment_name: "dvx_cls"
task_type: "classification"

model:
  type: "linear_classifier"
  num_classes: 5                    # 必须等于 spec 的 classes 长度
  backbone:
    type: "mobilenetv3_backbone"
    features_only: false            # 分类取全局池化特征 (B, C)
  head:
    type: "cls_head"
    num_classes: 5

task:
  type: "ClassificationTask"
  num_classes: 5

data:
  dataset: "dvx"
  spec: "/abs/path/cls/dvx_dataset.yaml"
  image_size: 224

training:
  num_epochs: 30
  batch_size: 16
  amp: true

checkpoint:
  monitor: "val_accuracy"
  mode: "max"
```

| 键 | 说明 |
|---|---|
| `task_type` | 必须是 `classification`；五类训练任务类型见 [contracts/01-config.md](../contracts/01-config.md) |
| `model.type` | `linear_classifier`（`LinearClassifier`，C-MOD-16）；默认分类配置使用 `mobilenetv3_backbone` + `cls_head`，也可换其他内置骨干（如 `sequential_backbone`）。timm 分类模型 `TimmClassifier` 只注册在 `BACKBONES` 表、`MODELS` 取不到，只能编程式用（见 [11-model-zoo.md](11-model-zoo.md)） |
| `model.num_classes` | 必须与 `task.num_classes`、spec 的 `classes` 长度一致，否则训练前三级契约报 `TaskDataMismatchError` |
| `task.type` | `ClassificationTask`；缺省时由 `tools/train.py::_TASK_MAPPING` 按 `task_type` 注入 |
| `data.dataset` / `data.spec` | 固定 `dvx` + `dvx_dataset.yaml` 路径（相对路径按执行目录解析，spec 内 `root` 相对 spec 文件） |
| `checkpoint.monitor` | **必须真实存在**于 epoch 日志（DR-TRAIN-03）：`val_loss` / `val_accuracy` 等，拼错则 best/早停静默失效；`scheduler: reduce_on_plateau` 缺 `monitor` 则构建期 `ConfigError`（`BUG-035` fixed） |

**数据规格**（v2：`semantics.annotations: [class]` + `classes`，模板见 `configs/datasets/classification_folder.example.yaml`）：

```yaml
version: 2
name: my_cls
root: .
media: {type: image}
source: {format: folder, layout: per_class}
semantics: {annotations: [class]}
classes: [none, short_plate, long_plate]   # 顺序即 label id（DR-DATA-01）
splits:
  type: group_ratio
  ratios: {train: 0.8, val: 0.2}
  seed: 42
  stratify: class
```

**关于 `label` 的类型（易错点）**：数据集 `__getitem__` 返回类别 id，但预设分类变换的最后一步是 `LabelToTensor`，因此进入模型的是 **`torch.long` 张量**（单样本 0 维，默认 collate 后 `(B,)`），不是 Python `int` 或 `list`。`ClassificationTask.required_batch_fields = ("image", "label")`；自定义 collate 时不要把 `label` 变成 float 或 one-hot。

**训练与指标**：`ClassificationTask.training_step` 执行 `model(images, labels=labels)`，默认损失 `CrossEntropy`；验证步只做前向 + 指标。默认指标预设（C-MET-03）为 `accuracy` / `precision` / `recall` / `f1`（默认 `average: macro`），epoch 键为 `train_accuracy`、`val_accuracy`、`val_f1` 等，写入 `history.csv`（`train_`/`val_` 前缀规则见 [domain/training-semantics.md](../domain/training-semantics.md)）。分类 `focal` 损失的 `alpha` 目前只接受 **Tensor**（per-class 权重），YAML 写标量/列表会失败（`BUG-068` open）；需要 focal 权重时编程式传 `torch.tensor([...])`。**配置驱动自定义指标（v2.0.2 起，`BUG-030` fixed）**支持四种写法：

```yaml
metrics:                                  # list：逐项构建
  - {type: accuracy}
  - {type: f1_score, average: macro}
# 等价写法：单条 metrics: {type: accuracy}；映射 metrics: {accuracy: {}, top_k_accuracy: {k: 3}}
#              字符串 metrics: accuracy；不写 / null = 任务默认预设
```

分类指标类空间（v2.0.2 起，`BUG-037` fixed）：`num_classes=None` 时混淆矩阵随 batch 出现更大 label 动态扩展（整个生命周期只告警一次，不再静默丢类），显式固定 `num_classes` 时越界标签/预测改为明确 `ValueError`（提示改成 `None` 自动推断）。

### 4.2 margin 头（度量学习：ArcFace / CosFace / SphereFace / AdaFace / CurricularFace / NormFace / PartialFC / Circle）

| 注册名（`model.head.type`） | 头类 | margin 语义 | 关键参数 |
|---|---|---|---|
| `arcface` | `ArcFaceHead` | 目标类 `cos(θ + m)` | `s=30.0`、`m=0.5` |
| `cosface` | `CosFaceHead` | 目标类 `cosθ - m` | `s=30.0`、`m=0.35` |
| `sphereface` | `SphereFaceHead` | 目标类 `cos(m·θ)` | `s=30.0`、`m=4` |
| `adaface` | `AdaFaceHead` | 按特征范数自适应的角度 margin | `s=30.0`、`m=0.4`、`t=1.0` |
| `curricularface` | `CurricularFaceHead` | 课程式自适应 margin | `s=30.0`、`m=0.5` |
| `normface` | `NormFaceHead` | 无 margin（归一化 + 缩放） | `s=30.0` |
| `circle_loss` | `CircleLossHead` | 无 margin，margin 在损失里 | `s=30.0`，需配 `loss: {type: circle_loss}` |
| `partial_fc` | `PartialFCHead` | 无 margin；大规模类别采样 softmax | `s=30.0`、`num_sample_classes` |

**margin 头真正生效的三个条件（缺一即静默退化，不报错）**：

1. `model.head` 确实是 margin 头（`cls_head` / `multi_label_head` 会忽略 `labels`）；
2. 训练步把 `labels` 传给头：`ClassificationTask.training_step` 已固定传 `labels=`，`LinearClassifier.forward` 会把 `**kwargs` 透传给 head（C-MOD-16；历史缺陷见 ADR-0009）；
3. 头处于 `self.training` 且 `labels is not None`——验证/推理不传 labels，自动退化为普通 `s·cos(θ)`，这是设计行为。

```yaml
model:
  type: "linear_classifier"
  num_classes: 5
  backbone: {type: "mobilenetv3_backbone", features_only: false}
  head: {type: "arcface", s: 30.0, m: 0.5}   # 换成 cosface/sphereface/adaface/...
task:
  type: "ClassificationTask"
  num_classes: 5
loss: {type: "cross_entropy"}                 # margin 头输出缩放余弦 logits，CE 即可
```

已知问题：

- **CircleLoss 输入契约（v2.1 起，`BUG-020` fixed）**：`circle_loss` 损失要求输入是**余弦相似度**（`|cos|≤1`）或显式传 `scale`。`circle_loss` 头默认 `s=30.0`、输出 `s*cos`，因此必须写 `loss: {type: circle_loss, scale: 30.0}`（`scale` 与头的 `s` 一致）；若自定义头输出纯余弦则省略 `scale`。非余弦输入且未给 `scale` 会抛 `ValueError`（旧的 `max(|logits|)` 启发式缩放已移除）；`alpha` 由 detach 的 cos 计算。**历史度量学习结果/调用方式不可比**。
- **PartialFC 的采样分支未接线**：`num_sample_classes=None`（默认）或 ≥ `num_classes` 时等价普通全量 softmax，可直接用；当 `num_sample_classes < num_classes` 且训练时传 `labels`，`forward` 返回 `(logits, sampled_indices)` 元组，默认任务/`CrossEntropy` **不会消费**该元组，需自定义训练逻辑并配合 `PartialFCHead.remap_labels` 把全局类别 id 映射到子集下标。
- **AdaFace batch=1 不再 NaN（v2.1 起，`BUG-025` fixed）**：`N<2` 时无法估计批内方差，按 `std=0` 回退，margin 退化为常数 `0.5m`，前向/反向有限；`N≥2` 官方无偏 std 口径不变。batch=1 的末尾 batch/小数据集可直接训练，但该步 margin 语义与常规 batch 不同。
- **不要在多任务 head 上配 margin 头**：路由前向不透传 `labels`，margin 静默失效（LIM-014、ADR-0006）。

### 4.3 多标签（仅编程式）

多标签的语义是「一张图在同一张类表上有多个 0/1 标签」，与单标签/路由多任务都不同。

- **数据**：内置 DVX `data_type` 枚举**没有** `multi_label`，也没有官方数据模板；需自定义 `Dataset`，样本给出 `image` 与形状 `(K,)` 的 0/1 `label`（batch 后 `(B, K)`），并声明 `data_type="multi_label"` 以通过 `MultiLabelTask.accepted_data_types` 校验（`training/contract.py` 对无 `data_type` 的自定义数据集放行，但语义自负）。
- **模型**：`model.type: linear_classifier` + `head: {type: "multi_label_head", num_classes: K}`。
- **任务**：`MultiLabelTask`（注册名即类名），`required_batch_fields = ("image", "label")`，默认损失 `binary_cross_entropy`。
- **指标（P2 起，`BUG-041` fixed）**：默认使用**多标签专用预设** `multi_label_metrics`（`MultiLabelMetrics`），包含 `multi_label_accuracy` / `multi_label_precision` / `multi_label_recall` / `multi_label_f1` / `multi_label_map`（默认名 `ml_accuracy` 等，验证日志键为 `val_ml_*`；支持 `threshold` 默认 0.5、`from_logits` 默认 True、`average` 默认 macro）。配置内置单标签/其它任务指标（accuracy、f1_score、mAP、mIoU 等）会在**构建期抛 `ConfigError`** 并列出可用多标签指标；**用户自定义指标放行**，需继承 `BaseMetric` 并按 `(B, K)` 多热 targets 实现 `update(logits, targets)`。历史多标签任务指标不可比。
- **为什么没有 CLI 入口**：`schema.TASK_TYPES` 与 `tools/train.py::_TASK_MAPPING` 只登记五个训练任务类型，`multi_label` 不在其中；`task.type` 覆盖只能切换任务实现，不等于数据源/指标可用（LIM-015）。请编程式构建 `MultiLabelTask` 并自写训练循环或复用 Trainer（构造参数见 [contracts/05-training.md](../contracts/05-training.md)）。

### 4.4 路由式多任务分类

**数据**：DVX v2 顶层 `tasks`（派生 `multi_task_classification`），目录为 `<任务>/<类别>/*`，每个任务独立类表；`tasks` 与顶层 `classes` 互斥：

```yaml
version: 2
name: my_multi
root: .
media: {type: image}
source: {format: folder, layout: per_class}
semantics: {annotations: [class]}
tasks:
  - name: licence
    path: licence
    classes: [none, short_plate, long_plate]   # 每个任务内从 0 编号
  - name: logo
    path: logo
    classes: [integrated, embedded]
splits:
  type: group_ratio
  ratios: {train: 0.8, val: 0.2}
  seed: 42
  stratify: class          # 按 (task, label) 分层
```

任务目录不能重叠（同一图片被两个任务扫到会报 `AnnotationError`）。生成草稿与体检：

```bash
$PY tools/init_dataset.py --root ./data/my_multi \
  --data-type multi_task_classification --task-dir licence --task-dir logo \
  --out ./data/my_multi/dvx_dataset.yaml
$PY tools/check_dataset.py --spec ./data/my_multi/dvx_dataset.yaml --split-preview
```

**配置要点**（完整模板 `configs/examples/dvx_multi_task.yaml`）：

```yaml
task_type: "multi_task_classification"
model:
  type: "multi_task_classifier"          # MultiTaskClassifier（C-MOD-17）
  backbone: {type: "mobilenetv3_backbone", features_only: false}
  heads:                                  # 键 = spec 的 tasks[*].name = batch["task"] 取值
    licence: {type: "cls_head", num_classes: 3}
    logo:    {type: "cls_head", num_classes: 2}
task:
  type: "MultiTaskClassificationTask"
  task_loss_weights: {licence: 1.0, logo: 0.5}   # 可选：缩放各任务 CE 后求和
data: {dataset: "dvx", spec: "/abs/path/multicls/dvx_dataset.yaml", image_size: 224}
loss: null          # 任务内部默认共享一个 CrossEntropy
metrics: null       # 任务内部为每个任务惰性建分类预设指标
training:
  num_epochs: 1
  batch_size: 16
  find_unused_parameters: true   # 多卡必须；单卡无影响
```

要点：

- **不要写 `model.num_classes`**：没有全局类别数，模型 `num_classes` 是只读字典 `{任务: 类别数}`，由 heads 自带；写了会被 `MultiTaskClassifier(**kwargs)` 静默忽略（不报错），容易误以为生效。`task.num_classes` 只有「模型没有类别数字典、又需要为未出现任务定宽」时才需要，正常用 `MultiTaskClassifier` 时留空。
- **一次骨干前向 + 按样本路由**：`batch["task"]` 是 `list[str]`，每个样本走自己的头；模型 `task=None` 时对整批跑全部头（推理用，但本项目的推理入口不支持多任务，见下）。
- **DDP 必须 `training.find_unused_parameters: true`**：每个 batch 未必覆盖全部任务，未参与前向的头在反向时被 DDP 判为未使用参数，不开启会在下一个 iteration 报 `Expected to have finished reduction ...`。这是多任务独有的硬性 DDP 配置要求（其它任务共性语义见 [05-training.md](05-training.md) §4.4：验证标量已全局加权（`BUG-002` 已修复），`train_*` 仍为各 rank 本地分片（`TD-034`））；**DDP 不要求「必须 2 卡」**——`torchrun --nproc_per_node=N`（N≥2 才是多卡）或 CPU gloo（测试用）都可以，单卡 `strategy: none` 不构造 DDP。
- **指标命名**：训练 batch 返回 `loss`、`<task>_loss`（未加权 CE）、`<task>_acc`；验证 epoch 返回 `<task>_<metric>`（如 `licence_accuracy`、`logo_f1`），加 `val_` 前缀后写入 `history.csv`（如 `val_licence_accuracy`）。验证 split 中从未出现的任务不会产生该列。
- 训练 batch 没有任何可识别任务时，任务发一次 `UserWarning` 并返回可反传的零损失（`loss` 恒 0 即是信号）；正常路径下任务名/类别数不一致会先被契约校验拦下。

### 4.5 SimCLR 自监督

```bash
$PY tools/train.py --config configs/classification/simclr_synthetic.yaml \
  --work-dir /tmp/dvx_simclr --force
```

- `task_type: "simclr"`、任务 `SimCLRTask`；模型为 `linear_classifier` + `simclr_head`（MLP 投影头），默认损失 `InfoNCE`（`temperature` 可配）。
- **双视角数据**：batch 必须含 `image1` / `image2`（由 `SimCLRTransforms` 对同一图生成）；内置 `synthetic` 数据源支持 `simclr`，DVX `data_type` 枚举不含 `simclr`，真实数据需自定义数据源。
- **无监督无指标**：任务验证步只返回 `loss`，因此 `checkpoint.monitor` 用 `val_loss`。
- 产出的骨干可用于线性评估或 `model.pretrained_backbone`（纯权重形态，见下）。

### 4.6 线性评估

`configs/classification/linear_eval.yaml` 是**模板配置**（不参与 E2E 门禁，`tests/test_e2e_configs.py::TEMPLATE_CONFIGS` 登记），因为 `model.pretrained_backbone` 是占位路径：

- 把 `model.pretrained_backbone` 改为真实的**纯权重文件**（如 SimCLR 训练产物经 EMA 导出的 `ema_last.pt`，或自存的 state_dict）。入口对骨干加载调用 `load_backbone(model, path)`，默认 `weights_only=True`，**完整 Trainer checkpoint 会因含非张量状态而加载失败**；如需从完整 checkpoint 取骨干，请先另行导出纯 `state_dict`。
- **`training.pretrained_backbone`（P2 起，`BUG-050` fixed）**：旧位置仍兼容读取，但每次校验给迁移提示；两处同时写时 `model.pretrained_backbone` 生效。新配置请写 `model.pretrained_backbone`。
- **默认指标（v2.0.2 起，`BUG-036` fixed）**：`LinearEvalTask` 未显式配 `metrics` 时默认使用 classification 预设（accuracy/precision/recall/f1），因此模板 `checkpoint.monitor: "val_accuracy"` 能正常产出 `best.pt` / `best_metrics.csv`；显式 `metrics`（含空列表）优先。
- 任务冻结 `model.backbone` 参数并置 `model.eval()`（冻结 BN 统计），只训练任务自建线性头；`num_classes` 由配置给出。
- **DDP/compile 下暂不可用（`BUG-056` open）**：`LinearEvalTask` 直接访问 `model.backbone`，在 DDP/`torch.compile` 包装模型下会崩溃；线性评估先用单进程（`strategy: none`）。另：`LinearEvalTask` 接受 `**kwargs`，`task` 段拼错键会被静默吞掉（`BUG-069` open），以 `config.resolved.yaml` 为准。

## 5. 输出与产物

产物布局与字段的唯一权威是 [domain/artifact-contract.md](../domain/artifact-contract.md)；本页只列与分类相关的高频项：

- `history.csv`：每 epoch 一行、无 `epoch` 列（行序即 epoch）；单任务列如 `train_loss`、`train_accuracy`、`val_loss`、`val_accuracy`；多任务列如 `train_licence_loss`、`val_logo_accuracy`。列是并集，缺失写空串（DR-ART-02）。
- `best_metrics.csv`：单行 + `best_epoch`，由 `checkpoint.monitor` 选出；monitor 不存在时**不产出**（DR-ART-03）。
- `checkpoints/best.pt` / `last.pt`：完整 Trainer checkpoint；`ema_last.pt`（`training.ema` 开启且 `save_final`）是纯权重、**仅 rank0 原子写盘**（`BUG-055` fixed）。完整 checkpoint 推理需 `--trusted`（12-inference.md）。
- `config.resolved.yaml`：最终生效配置（复现入口），含 `--cfg-options` 覆盖结果。

## 6. 常见问题与限制

| 现象 | 原因 | 处理 |
|---|---|---|
| 配了 ArcFace/CosFace，指标与普通分类一样 | 多任务路由前向不透传 `labels`，或自定义任务未传 labels | 只在单任务 `LinearClassifier`/`ClassificationTask` 路径用 margin 头（LIM-014） |
| 训练后期 loss 变 NaN（AdaFace 旧版） | v2.1 起 batch=1 回退 `std=0`，不再 NaN（`BUG-025` fixed），该步 margin 退化为常数 | 无需规避；异常 NaN 时先查学习率/数据 |
| `best.pt` 不产出、早停不触发 | `checkpoint.monitor` 键不存在（拼错大小写/任务没产出该指标）；LinearEval 已默认产出 `val_accuracy`（`BUG-036` fixed） | 先训 1 epoch 看 `history.csv` 表头，把 monitor 改成真实键（DR-TRAIN-03） |
| 多卡一开就报未使用参数 | 多任务未开 `find_unused_parameters` | 配置 `training.find_unused_parameters: true`（ADR-0006） |
| 多标签指标报错/结果无意义 | 套用了单标签分类预设指标（`BUG-041` fixed 后构建期即 `ConfigError`） | 用多标签专用指标（`multi_label_*` / `multi_label_metrics`，默认 `val_ml_*`）或自定义 `(B,K)` 多热指标 |
| 多标签默认指标键找不到 | P2 起默认键带 `ml_` 前缀（`val_ml_accuracy` 等），不是 `val_accuracy` | 用 `history.csv` 表头里的 `val_ml_*` 键配 monitor |
| `metrics:` 配置报 `ConfigError` | 指标名不在 `METRICS` 注册表，或参数与构造签名不符（`BUG-030` fixed 后由 `normalize_metric_specs` 校验）；多标签任务再叠加“拒绝内置单标签指标”校验 | 对照 `contracts/_inventory.md` 的指标注册名与 §4.1 四种写法；多标签见 §4.3 |
| 分类指标越界报 `ValueError` | 指标显式固定 `num_classes`，而标签/预测超出该范围（`BUG-037` fixed） | 把 `num_classes` 设为真实类别数，或设为 `None` 自动推断 |
| 多任务无法推理/导出 | `build_predictor` 只支持三单任务；dict 输出无统一 top-k | 编程式 `model(images)` 自处理；导出需自定义 wrapper（LIM-002） |
| 想用合成数据训多任务 | `build_synthetic_dataset` 不支持 `multi_task_classification` | 使用 DVX 多任务规格（LIM-016） |
| `training.pretrained_backbone` 出现迁移提示 | P2 起该旧位置仍兼容读取，但每次校验给迁移提示（`BUG-050` fixed） | 改用 `model.pretrained_backbone`（两处同写时以 `model` 为准） |
| 线性评估在 DDP/compile 下崩溃 | `LinearEvalTask` 直接访问 `model.backbone`（`BUG-056` open） | 先用单进程（`strategy: none`）；等待修复 |
| `focal` 损失配 `alpha: 0.25` 报错 | `FocalLoss.alpha` 只接受 Tensor（`BUG-068` open） | 编程式传 `torch.tensor([...])`；或暂用 `cross_entropy` |
| `task` 段拼错键无报错 | `task` 段不做 schema 校验，`**kwargs` 任务会吞掉拼写错误（`BUG-069` open）；`training.ema` 未知子键同样静默忽略（`BUG-062` open） | 以 `config.resolved.yaml` 核对生效键；`model`/`data`/`loss`/`metrics` 会报 `ConfigError` |

## 7. 相关文档

- [contracts/04-models.md](../contracts/04-models.md)：`LinearClassifier` / `MultiTaskClassifier` / 分类头契约（C-MOD-16/17）
- [contracts/06-metrics.md](../contracts/06-metrics.md)：分类/分割/检测指标与预设（C-MET-03）
- [contracts/01-config.md](../contracts/01-config.md)、[domain/training-semantics.md](../domain/training-semantics.md)：配置键、`train_`/`val_` 前缀与 monitor 语义
- [decisions/0006-routed-multi-task.md](../decisions/0006-routed-multi-task.md)：路由式多任务的取舍与边界；[decisions/0009-v1.1-semantics-fixes.md](../decisions/0009-v1.1-semantics-fixes.md)：margin 生效等历史语义修复
- [04-datasets.md](04-datasets.md)（DVX 与四套真实数据）、[05-training.md](05-training.md)、[14-metrics-and-logging.md](14-metrics-and-logging.md)
- [todo/bugs.md](../todo/bugs.md)、[todo/unimplemented.md](../todo/unimplemented.md)、[todo/status.md](../todo/status.md)（缺陷与限制清单；现状数字唯一来源）
