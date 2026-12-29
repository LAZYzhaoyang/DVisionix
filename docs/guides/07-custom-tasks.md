# 自定义任务与训练接线（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: 修改 `BaseTask` 契约/任务钩子、`config/schema.py::TASK_TYPES`、`tools/train.py::_TASK_MAPPING`、三级契约校验时机或 `Task` 默认损失/指标时（改 `dvisionix/training/tasks/`、`dvisionix/training/contract.py`、`tools/train.py` 必须同步本页）
> 相关: [contracts/05-training.md](../contracts/05-training.md)、[contracts/04-models.md](../contracts/04-models.md)、[domain/model-dev-rules.md](../domain/model-dev-rules.md)、`DR-TRAIN-14`、`DR-MODEL-11`、`LIM-015`、`BUG-030`、`BUG-036`、[todo/bugs.md](../todo/bugs.md)、[todo/unimplemented.md](../todo/unimplemented.md)、[todo/status.md](../todo/status.md)

本页讲两件事：**怎么实现一个自定义训练任务（`BaseTask`）**，以及**它怎么被训练入口接上**（配置驱动或编程式）。契约原文在 [contracts/05-training.md](../contracts/05-training.md) 的 `C-TRAIN-01/02/03/11`，能力声明在 [contracts/04-models.md](../contracts/04-models.md) 的 `C-MOD-01/02`；本页只给可执行步骤与错配修复。

## 1. 你能做什么

| 路径 | 做法 | 何时用 |
|---|---|---|
| 复用内置任务 | 只换模型/损失/指标 | 分类/检测/分割/多任务分类/SimCLR 的常规变体 |
| 继承内置任务 | `class MyTask(DetectionTask)` 只覆盖需要改的步骤 | 改 loss 计算、日志或指标口径 |
| 自定义任务 + 编程式 | `Trainer(task, loaders)` | 新任务语义、离线评估、特殊数据源 |
| 自定义任务 + 配置驱动 | 注册 `TASKS` + `build_transforms` + `task.type` | 需要 `tools/train.py` 统一产物/回调/resume |
| 仓库外显式任务扩展（S1-T） | 显式 `--plugin`/`load_plugins` + `TaskDescriptor` + 动作 callable | 任务无类别数/非 `image` batch/自有采样与评价器，且不想改固定 CLI 分支 |

不适用：`multi_label` / `maskformer` / `linear_eval` 没有配置驱动入口（`LIM-015`，详见 §5.3）；多任务分类无推理/导出（`LIM-002`）。

## 2. 前置条件

- 项目环境（`conda activate dvisionix`；本机 `/data/lzy/Env/condaEnvs/dvisionix/bin/python`）；示例按当前实现核对，均为**最小形态**示例。
- 先读 [contracts/05-training.md](../contracts/05-training.md)：`Trainer` 生命周期、回调顺序、checkpoint 契约都不由任务控制。
- 自定义任务模块**不会被自动发现**：配置驱动路径要求当前进程里已经 `import` 该模块（触发 `@TASKS.register()`），否则 `TASKS.get` 抛 `RegistryError`（P2 起，`BUG-053` fixed；不再抛裸 `KeyError`）。
- S1-T 扩展插件也只能**显式**加载（`--plugin` 或 Python `load_plugins`）；配置、数据、checkpoint、`extensions.json` 不会触发导入（见 §10）。

## 3. `BaseTask` 契约（必须实现 / 可选覆盖）

| 成员 | 签名 | 契约 |
|---|---|---|
| `task_type` | 类属性 `str` | 任务类型名，用于日志/报错；**不是**配置顶层 `task_type` |
| `accepted_model_tasks` | 类属性 `tuple[str, ...]` | 任务可接受的模型能力；空 = 未声明（跳过该校验） |
| `accepted_data_types` | 类属性 `tuple[str, ...]` | 与 DVX `data_type` 对齐；空 = 跳过 |
| `required_batch_fields` | 类属性 `tuple[str, ...]` | 默认 `("image",)`；必须覆盖 `training_step` 真正读取的键 |
| `build_transforms` | `@classmethod (train: bool, image_size: int)` | 返回预设 `TransformPipeline`；返回 `None` 时 `tools/train.py` 抛 `ConfigError` |
| `training_step` | `(model, batch, device) -> dict`（抽象） | 必须返回含 `loss` 的 dict；其余标量键进日志 |
| `validation_step` | `(model, batch, device) -> dict`（抽象） | 返回 `{"loss", "preds", "targets"}` 供 epoch 汇总与指标更新 |
| `update_metrics` | `(preds, targets) -> None` | 默认广播给 `self.metrics.update`；检测/掩码类任务需覆盖 |
| `on_validation_epoch_end` | `() -> dict[str, float]` | compute 并 reset 指标；Trainer 每个验证 epoch **只调一次**（`DR-TRAIN-02`） |
| `configure_optimizers` | `(model) -> dict` | 默认按 `optimizer_cfg`/`scheduler_cfg` 构建，返回 `{"optimizer","lr_scheduler","monitor"}` |
| `reset_metrics` / `to_device` | — | 重置指标 / 按 `self.non_blocking` 递归搬运 batch |
| `state_dict` / `load_state_dict` | 可选 | 有可学习内部状态（如线性头）时实现，才进 checkpoint 的 `task_state_dict` |

**默认值**：`loss`/`metrics` 为 `None` 时任务自己决定默认（内置任务在 `__init__` 里设默认，见下表）；`optimizer_cfg` 默认 `{"type":"adam","lr":1e-3}`，`scheduler_cfg` 默认 `{"type":"reduce_on_plateau","monitor":"val_loss"}`。内置任务的默认损失/指标：`ClassificationTask`→CrossEntropy / accuracy 等预设；`DetectionTask`→`GridDetectionLoss`（**裸任务默认损失保留；YOLO/FCOS 等组件化检测器必须在配置里显式写 `loss`，默认/演示检测配置已显式使用 `yolo_detection`**）/ 检测 mAP 预设；`SegmentationTask`→`CrossEntropy(ignore_index=255)` / mIoU+像素准确率；`MaskFormerTask`→`MaskFormerLoss` / mask AP（`panoptic=True` 另加 PQ/SQ/RQ）。

## 4. 最小自定义任务（示例为最小形态）

```python
import torch
from dvisionix.data.transforms import ClassificationTransforms
from dvisionix.metrics import get_preset_metrics
from dvisionix.models.losses import CrossEntropy
from dvisionix.registry import TASKS
from dvisionix.training import BaseTask

@TASKS.register()                       # TASKS 约定单键（类名）；配置里 type 写类名
class MyClassificationTask(BaseTask):
    task_type = "classification"
    accepted_model_tasks = ("classification",)
    accepted_data_types = ("classification",)
    required_batch_fields = ("image", "label")

    def __init__(self, num_classes=None, **kwargs):
        super().__init__(**kwargs)      # kwargs 含 optimizer_cfg/scheduler_cfg/loss/metrics
        self.num_classes = num_classes
        if self.loss is None:
            self.loss = CrossEntropy()
        if self.metrics is None:
            self.metrics = get_preset_metrics("classification", num_classes)

    @classmethod
    def build_transforms(cls, train: bool, image_size: int):
        return ClassificationTransforms(train=train, image_size=image_size)

    def training_step(self, model, batch, device):
        images = self.to_device(batch["image"], device)
        labels = self.to_device(batch["label"], device)
        logits = model(images)
        return {"loss": self.loss(logits, labels)}

    def validation_step(self, model, batch, device):
        with torch.no_grad():
            images = self.to_device(batch["image"], device)
            labels = self.to_device(batch["label"], device)
            logits = model(images)
            loss = self.loss(logits, labels)
        return {"loss": loss, "preds": logits, "targets": labels}
```

配置里复用现有 `task_type` 五值之一，再用 `task.type` 指定自定义任务（推荐路径，**无需改框架代码**）：

> 若模型使用 margin 头（ArcFace/CosFace/…），`training_step` 必须改成 `model(images, labels=labels)` 才能让 margin 生效（内置 `ClassificationTask` 已这样做）；普通头会忽略该关键字。

```yaml
# 注意：入口不会 import 你的模块；启动脚本里先 `import my_tasks` 再调 tools/train.py 的 main
task_type: classification
task:
  type: "MyClassificationTask"
  num_classes: 4
model:
  type: "linear_classifier"
  num_classes: 4
  backbone: {type: "mobilenetv3_backbone", features_only: false, width_mult: 0.5}
  head: {type: "cls_head"}
data: {dataset: "synthetic", image_size: 32, num_samples: 8, val_samples: 4}
training: {num_epochs: 1, batch_size: 4, device: "cpu", num_workers: 0, early_stopping: {enabled: false}}
checkpoint: {save_dir: "checkpoints", monitor: "val_loss", mode: "min"}
```

```bash
python tools/train.py --config my_task.yaml --work-dir /tmp/my_task --force
```

## 5. 配置驱动接线步骤

### 5.1 入口实际做了什么

1. `Config.from_yaml` → `validate([...])`（必填 `task_type` / `model.num_classes` / `training.num_epochs`；多任务分类免 `model.num_classes`）→ `validate_schema(task_type)`。
2. `build_task_cfg(cfg)`：取 `task.type`；**缺省**才用 `_TASK_MAPPING[cfg.task_type]`；非多任务时注入 `num_classes=cfg.model.num_classes`；从 `training.optimizer` + `learning_rate`/`weight_decay` 组 `optimizer_cfg`；`training.scheduler` → `scheduler_cfg`；配置里的 `loss`/`metrics` 深拷贝后注入（v2.0.2 起支持 YAML **list** 多损失/多指标、单 dict、`{指标名: 参数}` 映射与字符串，非法形态抛 `ConfigError`；`BUG-030` fixed）。多损失按 `weight` 加权求和，指标由 `MetricCollection` 构建。
3. `build_task(...)` 走 `TASKS` 注册表实例化（约定单键：类名；`register(name=...)` 在机制上可用，但自定义任务请沿用单键，便于与内置任务口径一致）。
4. `build_transforms(task, image_size, train)` 调任务的 `build_transforms`；返回 `None` → `ConfigError`。
5. 数据 → 模型 → `build_trainer` → `Trainer.fit`（见 §6）。

### 5.2 任务类型与映射（唯一权威来源）

- 配置顶层 `task_type` 只接受 `dvisionix/config/schema.py::TASK_TYPES` 的值：`classification` / `detection` / `segmentation` / `multi_task_classification` / `simclr`。
- 缺省任务映射 `tools/train.py::_TASK_MAPPING` 与 `TASK_TYPES` 的键集合必须完全一致（`tests/test_config/test_schema.py::test_task_mapping_covers_all_task_types` 守护）；`test_e2e_configs.py` 自动发现 `configs/**` 并真实训练 1 epoch。
- 注意两个“任务类型”不是一回事：模型侧 `BaseModel.task_type` 只有 `classification`/`detection`/`segmentation` 三值（`C-MOD-03`）。

### 5.3 真正新增一个 `task_type`（要改框架代码）

1. 在 `config/schema.py::TASK_TYPES` 追加类型名（否则顶层 `task_type` 直接 `ValueError`）。
2. 在 `tools/train.py::_TASK_MAPPING` 追加“类型 → 任务类名”，并同步 `tests/test_config/test_schema.py` 的一致性断言。
3. 需要合成数据自检时在 `tools/train.py::build_synthetic_dataset` 增加该类型的分支（否则抛“合成数据不支持”）。
4. 任务类注册 + `build_transforms` + 默认 loss/metrics；补 `configs/**` 官方配置并登记 E2E。
5. 同步 `docs/contracts/05-training.md` 的 `C-TRAIN-03` 任务表与 `CHANGELOG`/ADR（public 行为变化）。

**当前接线现状**：`multi_label`（`MultiLabelTask`）、`maskformer`（`MaskFormerTask`，其 `task_type` 仍是 `segmentation`）、`linear_eval`（`LinearEvalTask`）三个任务类存在，但都没有完整的配置驱动链路：前两者没有 `TASK_TYPES` 值，DVX 也不产生 `multi_label`/`instance_segmentation`/`panoptic_segmentation` 数据；`linear_eval` 只有模板配置 `configs/classification/linear_eval.yaml`（需外部预训练 checkpoint；默认指标与分类预设一致，`monitor: val_accuracy` 可用，`BUG-036` fixed）。**请编程式构建 Task + Trainer，或写自定义启动脚本**（`LIM-015`）。

## 6. 三级契约与触发时机（`DR-TRAIN-14`）

`Trainer.fit(model)` 的顺序：`set_seed` → **契约校验（早于任何包装）** → `_wrap_model`（device → compile → DDP）→ `configure_optimizers` → resume → 回调 → epoch 循环；`check_batch_fields` 在**第一个训练 batch** 前只执行一次。

| 级别 | 校验函数 | 检查内容 | 失败异常 | 时机 |
|---|---|---|---|---|
| 任务 ↔ 模型 | `check_task_model(task, model, dataset)` | 模型能力 ∩ `accepted_model_tasks` 非空；数据集与模型类别数一致（单任务整数、多任务 `{任务: 类别数}` 逐任务） | `TaskModelMismatchError` / `TaskDataMismatchError` | `fit` 开始、包装前 |
| 任务 ↔ 数据 | `check_task_data(task, dataset)` | `DVXDataset.data_type` ∈ `accepted_data_types`；无 `data_type` 属性的数据集放行 | `TaskDataMismatchError` | 同上 |
| batch ↔ 任务 | `check_batch_fields(task, batch)` | batch 是 dict 且含 `required_batch_fields` | `TaskDataMismatchError` | 首个训练 batch 前，一次 |

**渐进式契约**：任务不声明 `accepted_model_tasks` / `accepted_data_types` 时跳过对应校验（不拿空集合比较）；`num_classes` 校验与能力声明无关，仍会执行。校验失败时 `trainer.model` 仍为 `None`、`global_step=0`，不会留下半初始化状态。

## 7. 能力声明与错配修复

- **模型侧**：`model_task_types()` 优先级 `supported_tasks`（非空）> `task_type` > `()`；类属性 `task_type` 不会被 `BaseModel.__init__` 的 `None` 覆盖（`DR-MODEL-11`）；非 `BaseModel` 的普通 `nn.Module` 也按同样属性读取。
- **任务侧**：`accepted_model_tasks` 声明它接受的能力；`accepted_data_types` 与 DVX `data_type` 对齐；`required_batch_fields` 必须覆盖真实读取的键。
- 常见错配与修复（错误消息都带“发生了什么 + 提示”）：

```text
任务 SegmentationTask 与模型 LinearClassifier 不匹配：模型声明的任务能力为 ['classification']，
任务要求的能力为 ['segmentation']，两者没有交集。
提示：请让模型支持 ['segmentation'] 之一（设置模型的 task_type 或 supported_tasks），
或改用与模型能力 ['classification'] 匹配的任务；并检查配置中的 task.type 与 model.type 是否配对。
```

| 症状 | 根因 | 修复 |
|---|---|---|
| `TaskModelMismatchError` | 模型能力与任务要求无交集 | 改 `task.type`/`model.type` 配对，或给模型补 `task_type`/`supported_tasks` |
| `TaskDataMismatchError`（`num_classes`） | `model.num_classes` ≠ 数据集类别数 | 让二者相等（DVX 来自 spec 的 `classes`；分割通常含 `__background__`） |
| `TaskDataMismatchError`（`data_type`） | spec 的 `data_type` 不被任务接受 | 改 spec 或换任务；分类/检测/分割分别对应 `Classification/Detection/SegmentationTask` |
| `TaskDataMismatchError`（缺字段） | data_type/transforms/collate 与任务不符 | 检查 `required_batch_fields` 与真实 batch；检测/分割的 `DataLoader` 必须显式传 `collate_fn` |
| `RegistryError`（找不到任务注册键） | 任务模块未 import，或注册键写错（P2 起统一为 `RegistryError`，`BUG-053` fixed） | 启动前 `import` 自定义任务模块；用 `list(TASKS.keys())` 核对键；`except DVisionixError` 可统一捕获 |

多任务分类的类别数是 `{任务: 类别数}` 字典：模型 `num_classes` 也必须是对应 dict，任务名集合与每个任务的类别数都要一致，否则 `TaskDataMismatchError` 一次列出缺失/多余/不一致项。

## 8. 测试要求

- **契约测试**：`tests/test_training/test_contracts.py` 已参数化内置任务（能力/数据/batch/类别数分支）；自定义任务至少补：声明的类属性、`build_transforms` 非 None、`training_step`/`validation_step` 返回键、`configure_optimizers` 返回三键。
- **装配测试**：新增官方配置会自动进入 `tests/test_e2e_configs.py` 门禁（自动发现 `configs/**`，真实训练 1 epoch）；暂时不可训练要 `KNOWN_BROKEN` + `xfail(strict=True)`，修好必须移除。
- **DDP 测试**：CPU + gloo 双进程一致性用例（`tests/test_training/test_ddp_cpu.py`，marker `ddp`）**不需要 GPU、也不需要 torchrun**；只有 `tests/test_training/test_ddp_smoke.py` 才要求 `torchrun` + 2 张 CUDA 卡。旧文档“DDP 须 torchrun + 2 CUDA 卡”的说法不适用于 CPU gloo 用例（`DR-TEST-03`，见 [domain/testing-rules.md](../domain/testing-rules.md)）。
- **测试纪律**：不删测试、`skip/xfail` 必须写原因并登记（`DR-TEST-08`）；合成/临时产物写 `tmp_path`，训练工作目录必须在代码库外（`DR-CFG-06`）。

## 9. 相关文档

- [contracts/05-training.md](../contracts/05-training.md)：`BaseTask`/`Trainer`/`Callback`/contract 的完整 API
- [contracts/04-models.md](../contracts/04-models.md)：模型能力声明与 `decode` 契约
- [06-custom-components.md](06-custom-components.md)：模型/loss/metric/transform 等组件的注册模板
- [08-task-detection.md](08-task-detection.md)、[09-task-segmentation.md](09-task-segmentation.md)：两类任务的端到端路径
- [domain/training-semantics.md](../domain/training-semantics.md)、[domain/testing-rules.md](../domain/testing-rules.md)
- 已知限制：[todo/unimplemented.md](../todo/unimplemented.md)（`LIM-015` 等）；状态数字见 [todo/status.md](../todo/status.md)

## 10. S1-T 显式任务扩展（仓库外、无类别/非 `image` batch）

当任务不属于内置五类、或不需要内置的 `image`/`num_classes` 契约（例如成对关系 `pair_task`，batch 只有 `left/right/relation/sample_id`）时，使用 S1-T 显式任务扩展。它与 §4 的 `BaseTask` 集成方式不同：**不注册进 `TASKS`、不改 `TASK_TYPES`、不新增 CLI 分支**；任务通过 descriptor 声明动作/策略，由共享装配构建，仍进入同一个 `Trainer`。

### 10.1 公共 API 与最小插件

公开面从 `dvisionix.extensions` 导入：`TaskDescriptor`、`TaskActions`、`ClassPolicy`、`BatchPolicy`、`SamplingPolicy`、`Evaluator`、`EvaluationProtocol`、`EvaluationReport`、`load_plugins`、`register_task`。共享装配从 `dvisionix.assembly` 导入 `train_from_config` / `evaluate_from_config`（不在 `dvisionix` 根包重导出）。最小插件（完整可运行样例见 `tests/fixtures/s1t_pair_plugin.py` 与仓外 `delivery-evidence/S1/T/implementation/ac01/plugin/pair_plugin_trace.py`）：

```python
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from dvisionix.extensions import (
    BatchPolicy, ClassPolicy, SamplingPolicy, TaskActions, TaskDescriptor, register_task,
)

__version__ = "0.1.0"

class PairDataset(Dataset):
    # 每项返回 {"left", "right", "relation", "sample_id"}（没有 image 键）
    ...

def training_step(task, model, batch, device):
    left = task.to_device(batch["left"], device)
    right = task.to_device(batch["right"], device)
    relation = task.to_device(batch["relation"], device).float()
    outputs = model({"query": left, "reference": right})   # 例：shared_tower_model
    logits = F.cosine_similarity(outputs["query"].flatten(1), outputs["reference"].flatten(1))
    return {"loss": F.binary_cross_entropy_with_logits(logits, relation)}

def validation_step(task, model, batch, device):
    # 训练验证可只返回标量；若声明 make_evaluator，还需返回 records
    ...

def build_dataset(task, cfg, split):
    return PairDataset(...)

def make_evaluator(task, protocol):
    return PairEvaluator()   # reset(protocol)/update(records)/finalize() -> EvaluationReport

register_task(TaskDescriptor(
    name="pair_task",
    actions=TaskActions(
        training_step=training_step,
        validation_step=validation_step,
        build_dataset=build_dataset,
        make_evaluator=make_evaluator,
    ),
    class_policy=ClassPolicy.none(),          # 无类别：不注入/不要求 num_classes
    batch_policy=BatchPolicy(count=lambda b: len(b["sample_id"])),
    sampling_policy=SamplingPolicy(           # 可选；在 DataLoader/调度器前装配
        batch_sampler_factory=lambda ds, split, seed: MyBatchSampler(ds, split, seed),
        collate_fn=pair_collate,
    ),
    required_batch_fields=("left", "right", "relation", "sample_id"),
    accepted_model_tasks=(),                  # 例：双塔模型不声明任务能力
    accepted_data_types=(),                   # 非 DVX 数据；DVX 必须按 §10.3 声明
    version=__version__,
))
```

要点：

- `TaskDescriptor` 必须显式给出 `actions`、`class_policy`、`batch_policy`；注册不会覆盖内置 `TASK_TYPES` 或任何重名扩展。`register_task` 没有 `force`。
- `BatchPolicy.count(batch)` 必须返回正整数，扩展的样本数、指标加权与评价分母都用它；不要依赖内置的“猜第一个 Tensor”逻辑。
- `ClassPolicy.none()` 不设置、不注入、不比较类别数；`required()` 需要模型整型 `num_classes`；`per_task()` 需要模型 `{任务: 类别数}` 映射；`optional()` 仍做类别监督校验但不强制配置写类别数。
- 训练需要 `training_step`/`validation_step`/`build_dataset`；独立复评还需要 `make_evaluator`。缺所请求动作会在构建数据/模型/读取 checkpoint 之前报 `ExtensionError`。
- `Evaluator` 的 `reset(protocol)`、`update(records)`、`finalize()` 与训练中验证、独立复评共用；`finalize()` 必须返回 `EvaluationReport`，`sample_count` 必须等于实际遍历样本数（含最后一批），`sample_ids` 若填写须唯一且数量等于 `sample_count`。训练-only 扩展可不声明 `make_evaluator`。
- 插件只跟踪入口文件（文件 hash/模块文件、`__version__` 或 descriptor.version）；helper 模块与插件自身的 Python 副作用不跟踪、不回滚、不沙箱。

### 10.2 CLI / Python 训练、恢复与复评

CLI 必须显式授权且在**新进程重新传**：`--plugin` 可重复（module 或 `.py` 文件）。配置、数据、checkpoint 与 `extensions.json` 都不会触发导入；也不要在配置里写 `plugin:` 之类的键自授权（只会被告警/拒绝）。

```bash
# 训练（pair_task 无 model.num_classes；模型用 shared_tower_model 等已有配置）
python tools/train.py --config pair.yaml --plugin ./pair_plugin.py \
  --work-dir /tmp/s1t_pair --force

# 同一配置/同一 workdir 续最近一次运行
python tools/train.py --config pair.yaml --plugin ./pair_plugin.py \
  --work-dir /tmp/s1t_pair --resume auto

# 独立全量复评：完整 Trainer checkpoint 必须显式 --trusted
python tools/evaluate.py --config pair.yaml --plugin ./pair_plugin.py \
  --checkpoint /tmp/s1t_pair/s1t_pair_task/<run>/checkpoints/last.pt \
  --trusted --output /tmp/s1t_pair_eval.json
```

Python 同一后端：

```python
from dvisionix.assembly import evaluate_from_config, train_from_config

result = train_from_config(
    "pair.yaml", plugins=["./pair_plugin.py"], work_dir="/tmp/s1t_pair",
)
report = evaluate_from_config(
    "pair.yaml", result["work_dir"] + "/checkpoints/last.pt",
    plugins=["./pair_plugin.py"], trusted=True,
)
```

- `train_from_config` 只在**本次显式插件识别出扩展任务**时写 `work_dir/extensions.json`；内置任务运行不写、内置 resume 不读。扩展恢复会先重新授权插件，再按所选 checkpoint 的**原运行目录**（`checkpoints/` 的父目录）比对 `extensions.json`；缺失、任务/插件来源/版本/入口文件哈希不匹配都在读取训练状态前拒绝。复制扩展 checkpoint 到没有配套记录的目录不能恢复；目标 workdir 的同名文件不能冒充原来源。
- 同一进程内显式 `load_plugins` 的授权对后续显式装配可见；新进程/新配置必须重新授权。`extensions.json` 是来源记录，不是授权来源。
- 独立复评默认 `weights_only=True`：纯模型 `state_dict` 可直接安全加载；完整 Trainer checkpoint（含优化器/历史等训练状态）必须显式 `trusted=True`/`--trusted`。扩展复评只构建请求的评价 split，不复制训练数据补验证；batch size 改变（含非整除末批）不改变全量指标/覆盖/报告。`Trainer.validate` 签名与字典返回保持不变，`Trainer.evaluate` 是新增报告入口（`C-TRAIN-17`）。
- 扩展任务**只支持单设备**：带 `--devices`/`strategy=ddp`/分布式环境会在数据/模型/优化器构建前报错，不会静默回退普通采样。

### 10.3 D/T 只读边界与配置

- 使用 DVX 数据时，扩展必须显式声明 `accepted_data_types` 或 `required_annotations`（至少一个非空），否则 `TaskDataMismatchError`；声明的类型必须匹配派生 `data_type`，所有 `required_annotations` 必须存在。非 DVX 数据继续旧渐进契约。
- 扩展任务的必填键是 `task_type`/`training.num_epochs`（`ClassPolicy.required` 才追加 `model.num_classes`，`none/optional` 不要求）；`config_validator` 在 schema 校验之后、构建之前执行。`allowed_task_types` 只由显式插件装配按 descriptor.name 注入当次 schema，静态 `TASK_TYPES` 不变。
- 扩展任务只声明/冻结 `predict`/`export` 动作边界：当前 `tools/infer.py`/`tools/export.py` 对扩展任务在模型构建/checkpoint 读取前拒绝；即使声明了 `predict`/`export`，S1-T 也尚未提供通用执行（S1-R 仅为**内置** retrieval 增加专用提取/索引与 `export.entry: embed` 计划，不放宽外部插件执行），不要把它当作已有通用推理/导出能力。
- 设计/证据/限制：[ADR-0019](../decisions/0019-s1t-explicit-task-extensions.md)、[训练契约](../contracts/05-training.md) `C-TRAIN-17`、[注册契约](../contracts/02-registry.md) `C-REG-08`、[CLI 契约](../contracts/09-tools-cli.md) `C-TOOL-11`；仓外 AC-01 报告 `delivery-evidence/S1/T/implementation/ac01/AC01-evidence-report.md`（本仓库外，待独立审查）。
