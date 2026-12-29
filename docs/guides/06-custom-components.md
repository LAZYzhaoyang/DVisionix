# 自定义组件与扩展点（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: 修改扩展点基类/注册机制/选择器优先级/组件装配契约/“成套交付”流程时（改 `dvisionix/registry.py`、`models/`、`data/`、`metrics/`、`training/callbacks/` 的公开基类必须同步本页）
> 相关: [contracts/02-registry.md](../contracts/02-registry.md)、[contracts/04-models.md](../contracts/04-models.md)、[contracts/03-data.md](../contracts/03-data.md)、[contracts/05-training.md](../contracts/05-training.md)、[domain/model-dev-rules.md](../domain/model-dev-rules.md)、`DR-MODEL-02`、`DR-MODEL-04`、`DR-MODEL-10`、`DR-MODEL-11`、`BUG-008`、`BUG-022`、`BUG-023`、`BUG-030`、`BUG-041`、`BUG-045`、`BUG-053`、`BUG-068`、[todo/bugs.md](../todo/bugs.md)、[todo/status.md](../todo/status.md)

本页回答「我写了一个自研 layer / backbone / head / loss / metric / callback / transform / dataset / model，怎么注册、怎么在配置里选中、必须满足哪些契约、怎么证明它是活的」。注册与构建机制以 [contracts/02-registry.md](../contracts/02-registry.md) 为准，组件契约以 [contracts/04-models.md](../contracts/04-models.md) 为准；本页只给可执行的最小模板与踩坑清单。

## 1. 你能做什么

| 扩展点 | 继承/实现 | 注册表（`dvisionix.registry`） | 配置里在哪用 |
|---|---|---|---|
| layer / 算子 | `nn.Module`（等价于 `BaseModel` 也可） | `LAYERS` | 骨干 `stages`、head 内部 `build_layer(...)` |
| backbone | `FeatureBackboneBase`（或自写 + 契约属性） | `BACKBONES` | `model.backbone` |
| neck | `BaseModel` + 通道属性 | `NECKS` | `model.neck` |
| 检测/分割 head | `BaseModel` + 通道/`num_classes` | `HEADS` | `model.head` |
| loss | `BaseLoss` | `LOSSES` | `loss` |
| metric | `BaseMetric` | `METRICS` | 任务内 `metrics`（编程式） |
| callback | `Callback` | **无注册表**（`build_callbacks` 硬编码） | `Trainer(callbacks=[...])` |
| transform | `BaseTransform` | `TRANSFORMS` | 任务 `build_transforms` 内 |
| dataset | `BaseDataset` | `DATASETS` | `data.dataset`（非 `dvx` 时走 `build_dataset`） |
| 整体模型 | `BaseModel` | `MODELS` | `model` |

不适用：**回调没有注册表**，不能靠 YAML 的 `training.callbacks` 装配（该键不存在，写了无效，见 `BUG-054`）；**transform 没有顶层 YAML 键**，配置驱动训练统一由任务的 `build_transforms` 提供（见 [07-custom-tasks.md](07-custom-tasks.md)）。

## 2. 前置条件

- 在项目环境执行（`conda activate dvisionix`；本机可用 `/data/lzy/Env/condaEnvs/dvisionix/bin/python`）；§4 的模板都是**最小形态**、可整段运行（§3 是机制示意片段，不保证独立可执行）。
- 先读 [contracts/04-models.md](../contracts/04-models.md) 与 [domain/model-dev-rules.md](../domain/model-dev-rules.md)：分层规则 R1-R3 由 `python tools/check_layering.py` 机器检查，其余靠评审与测试。
- **注册是 import 副作用**（`DR-MODEL-12`）：`import dvisionix` 不会填充任何注册表；新组件必须挂到被 import 的子包上（例如 `models/layers/__init__.py` 里 `from .my_layers import ...`），否则配置里找不到它。

## 3. 注册、选择器与装配（所有扩展点共用）

### 3.1 双注册：类名 + snake_case

```python
from dvisionix.registry import LAYERS

@LAYERS.register()                  # 键 = 类名 "ResidualBlock"
@LAYERS.register(name="residual_block")  # 键 = snake_case（双注册，缺一不可）
class ResidualBlock: ...
```

- 多数注册表要求双键（类名 + snake_case）；`TASKS` 单键（类名）、`OPTIMIZERS`/`EXPORTERS` 单键、`SCHEDULERS` 为函数键 + 别名。
- **注册/构建失败统一抛 `RegistryError`（P2 起，`BUG-053` fixed）**：未命中（带可用名与拼写建议）、同名重复注册、非法构建参数都抛 `dvisionix.errors.RegistryError`（`DVisionixError` 子类），不再抛裸 `KeyError`/`TypeError`；构造器自身参数错误**不会**被包装；覆盖已有键必须显式 `force=True`（事故源，不要随手用）。`build_exporter` 未注册格式仍抛 `ConfigError` 并列出已注册格式。
- 键的真实清单以运行时 `list(LAYERS.keys())` 为准——它包含别名，是“键”不是“实现数”；计数口径见 [todo/status.md](../todo/status.md)。

### 3.2 选择器优先级 `type` > `_name_` > `name`（`DR-MODEL-10`）

| 写法 | 行为 |
|---|---|
| `{"type": "ResidualBlock"}` | **标准**；值为注册名或可调用对象 |
| `{"_name_": "ResidualBlock"}` | `type` 的显式别名，不告警；用于配置里同时要传构造参数 `name` 的场景 |
| `{"name": "ResidualBlock"}` | 兼容旧写法：**仅当**该值确实是本表注册键时才作为选择器，并发出 `DeprecationWarning`；否则原样传给构造函数 |
| `{"type": "timm_backbone", "name": "resnet18"}` | `type` 选中组件，`name` 是构造参数——这是 v1.0.0 起锁定的行为 |

```python
from dvisionix.registry import LAYERS
layer = LAYERS.build({"type": "residual_block", "channels": 16})   # 推荐
```

### 3.3 装配器怎么注入参数（`DR-MODEL-04`）

- backbone 被自动置 `features_only=True`；`neck.in_channels = backbone.out_channels`。
- head 的类属性 `input_style`：`"multi_scale"` → 注入 `in_channels_list`；否则注入 `in_channels`（有 neck 取 neck 输出通道，无 neck 取 `backbone.out_channels[-1]`）。
- **多尺度头必须自声明 `input_style="multi_scale"`**：装配器只按该属性注入 `in_channels_list`，不认硬编码名单（`DR-MODEL-04`）；未声明时按单尺度注入 `in_channels`，去掉 neck 即通道错配。官方多尺度检测头（FCOS / RetinaNet / YOLO 系 / DETR 系）自 v2.1 起都已声明（`BUG-023` fixed）；自研多尺度头同样必须声明，且 `strides` 层数要与实际特征层数一致（构建期 `ConfigError`）。

## 4. 逐类最小模板

> 以下模板均为**示例为最小形态**：签名与注册名已按当前实现（v2.0.2 + P2 批次）核对，可直接运行；不含性能优化、混合精度与完整错误处理。

### 4.1 layer（示例为最小形态）

```python
import torch.nn as nn
from dvisionix.registry import LAYERS

@LAYERS.register()
@LAYERS.register(name="residual_block")
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn2(self.conv2(self.act(self.bn1(self.conv1(x))))) + x)

from dvisionix.models import build_layer
block = build_layer({"type": "residual_block", "channels": 16})
```

**配置引用**：`{"type": "residual_block", "channels": 16}`（`build_layer`、`SequentialBackbone.stages`、其它组件构造参数）。**契约**：只依赖 torch/registry（可复用 `build_norm_layer`/`build_activation_layer`，它们有独立名表，不走 `LAYERS`）；算子应保持 4D 特征图（`FeatureBackboneBase` 会校验每个 stage 输出 4D）。

### 4.2 backbone（示例为最小形态）

```python
import torch.nn as nn
from dvisionix.registry import BACKBONES
from dvisionix.models import FeatureBackboneBase

@BACKBONES.register()
@BACKBONES.register(name="my_backbone")
class MyBackbone(FeatureBackboneBase):
    def __init__(self, in_channels=3, features_only=False, out_indices=None):
        stages = nn.ModuleList([
            nn.Sequential(nn.Conv2d(in_channels, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True)),
        ])
        super().__init__(stages, in_channels=in_channels, input_size=32,
                         features_only=features_only, out_indices=out_indices)
```

**配置引用**：`model.backbone: {"type": "my_backbone", "features_only": true, "out_indices": [0, 1]}`。**契约**（`DR-MODEL-06`）：必须暴露 `features_only: bool`、`out_channels: list[int]`（与 `out_indices` 同序）、`num_features: int`；`features_only=True` 返回 `list[Tensor]`，否则返回 `(B, num_features)`。基类会在构造期 dry-run 推导通道并把 `out_indices` 越界/为空判为 `ValueError`。现成封装：`TimmBackbone`、`SequentialBackbone`。

### 4.3 neck（示例为最小形态）

```python
import torch.nn as nn
from dvisionix.registry import NECKS
from dvisionix.models import BaseModel

@NECKS.register()
@NECKS.register(name="my_neck")
class MyNeck(BaseModel):
    def __init__(self, in_channels, out_channels=32):
        super().__init__()
        self.out_channels = out_channels
        self.num_outs = len(in_channels)
        self.laterals = nn.ModuleList([nn.Conv2d(c, out_channels, 1) for c in in_channels])
        self.smooth = nn.Conv2d(out_channels, out_channels, 3, padding=1)
    def forward(self, feats):
        return [self.smooth(conv(f)) for conv, f in zip(self.laterals, feats)]
```

**配置引用**：`model.neck: {"type": "my_neck", "out_channels": 32}`（`in_channels` 由装配器注入）。**契约**（`DR-MODEL-06`）：`forward(list[Tensor]) -> list[Tensor]`；暴露 `out_channels: int | list[int]`，可选 `num_outs`。相邻层同 stride 已可组合（`BUG-022` fixed：PANet 按相邻层实际 shape 自适应，1:1 直连 / 2:1 stride-2 卷积 / 其它比例插值）；同 stride 组合下对应 `downsample_convs` 不参与前向，DDP 默认 `find_unused_parameters=false` 会报未使用参数，需打开 `training.find_unused_parameters: true`（`TD-041`）。

### 4.4 检测/分割 head（示例为最小形态）

```python
import torch, torch.nn as nn, torch.nn.functional as F
from dvisionix.registry import HEADS
from dvisionix.models import BaseModel

@HEADS.register()
@HEADS.register(name="my_seg_head")
class MySegHead(BaseModel):
    input_style = "multi_scale"          # 消费多尺度特征列表时必须声明
    def __init__(self, in_channels_list, num_classes):
        super().__init__(task_type="segmentation")
        self.num_classes = num_classes
        self.proj = nn.ModuleList([nn.Conv2d(c, 16, 1) for c in in_channels_list])
        self.out = nn.Conv2d(16, num_classes, 1)
    def forward(self, feats):
        target = feats[0].shape[-2:]
        fused = sum(F.interpolate(p(f), size=target, mode="bilinear", align_corners=False)
                    for p, f in zip(self.proj, feats))
        return self.out(fused)
```

**配置引用**：`model.head: {"type": "my_seg_head", "num_classes": 4}`（多尺度头不要手写 `in_channels_list`，由装配器注入）。**契约**（`DR-MODEL-04`/`C-MOD-12`）：必须暴露 `num_classes`；单尺度头接受 `in_channels: int`，多尺度头声明 `input_style="multi_scale"` 并接受 `in_channels_list`；`forward` 只返回原始预测。检测头若提供 `decode()`，必须是 `(preds, image_hw, score_threshold=..., iou_threshold=..., max_detections=...)` 三元组输出，并由 `tests/test_model_contracts.py` 参数化门禁守护。

### 4.5 loss（示例为最小形态）

```python
import torch.nn.functional as F
from dvisionix.registry import LOSSES
from dvisionix.models import BaseLoss

@LOSSES.register()
@LOSSES.register(name="my_mse")
class MyMSE(BaseLoss):
    name = "my_mse"                      # LossComposer 用它生成 "<name>_loss" 键
    def forward(self, preds, targets, **kwargs):
        return F.mse_loss(preds, targets)
```

**配置引用**：`loss: {"type": "my_mse"}`。自定义损失可与内置损失组成 **YAML list 多损失**：

```yaml
loss:
  - {type: cross_entropy, weight: 1.0}
  - {type: my_mse, weight: 0.2}    # 按 weight 加权求和（LossComposer）
```

**契约**（`C-MOD-13`）：`forward(preds, targets, **kwargs)` 返回标量 `Tensor` **或** `{"loss": total, "<分项>_loss": sub, ...}`；消费方必须用 `compute_loss()` 解析，不能假设返回张量；检测损失会收到 `batch` 与 `image_hw`，空 GT 是合法输入；`BaseLoss.weight` 由 `LossComposer` 生效。

> 已知缺口：分类 `focal` 损失的 `alpha` 只接受 **Tensor**（per-class 权重张量），YAML 写标量/列表会在构建或前向失败（`BUG-068` open）——需要自定义 alpha 时编程式传 `torch.tensor([...])`，或等修复后走配置。

### 4.6 metric（示例为最小形态）

```python
import torch
from dvisionix.metrics import BaseMetric
from dvisionix.registry import METRICS

@METRICS.register()
@METRICS.register(name="my_top1")
class MyTop1(BaseMetric):
    def __init__(self, name="my_top1"):
        super().__init__(name)            # 基类构造会立即调用 reset()
    def reset(self):
        self.correct = 0; self.total = 0
    def update(self, preds, targets):
        self.correct += int((preds.argmax(1) == targets).sum()); self.total += int(targets.numel())
    def compute(self):
        return self.correct / max(self.total, 1)
```

**配置引用**：训练 YAML 现在可直接写 `metrics`（`BUG-030` fixed），支持 list / 单 dict / `{指标名: 参数}` 映射 / 注册名字符串：

```yaml
metrics:
  - {type: my_top1}                # list：逐项构建
  - {top_k_accuracy: {k: 3}}       # 映射：参数保留，与上一行等价于 MetricCollection
```

编程式仍可直接 `MetricCollection(metrics=[{"type": "my_top1"}])` 传给任务。**契约**（`C-MET-*`）：累积式 `reset/update/compute`，禁止“逐 batch 求平均”；`compute` 返回标量或 dict；`name` 在集合内必须唯一；需要 per-class/`ignore_index` 语义时按内置实现约定。

**多标签专用指标（P2 起，`BUG-041` fixed）**：多标签 targets 是 `(B, K)` 多热矩阵，不能复用单标签分类指标。内置多标签指标注册名为 `multi_label_accuracy` / `multi_label_precision` / `multi_label_recall` / `multi_label_f1` / `multi_label_map`（类名 `MultiLabelAccuracy` 等，见 [contracts/06-metrics.md](../contracts/06-metrics.md) 与 `contracts/_inventory.md`），并有预设 `multi_label_metrics`（`MultiLabelMetrics`；`MultiLabelTask` 未显式配 `metrics` 时默认使用，epoch 键为 `val_ml_*`）。`MultiLabelTask` 在构建期**拒绝**内置单标签/其它任务指标（`ConfigError`），**用户自定义指标放行**；自定义多标签指标继承 `BaseMetric` 并实现 `update(logits, targets)` 接收 `(B, K)` 多热 targets，即可与内置多标签指标混用：

```yaml
metrics:
  - {type: multi_label_accuracy, threshold: 0.5}
  - {type: my_multilabel_metric}     # 自定义指标放行，语义自负
```

### 4.7 callback（示例为最小形态）

```python
from dvisionix.training import Callback

class CountBatches(Callback):            # 回调无注册表，直接实例化
    def __init__(self):
        self.n = 0
    def on_batch_end(self, trainer, batch_idx, logs, mode, batch=None):
        self.n += 1
    def state_dict(self):                # 有状态回调必须实现，否则 resume 丢状态
        return {"n": self.n}
    def load_state_dict(self, state):
        self.n = state["n"]
```

**配置引用**：**没有 YAML 键**。编程式 `Trainer(..., callbacks=[CountBatches()])`；`ProgressBar` 由 Trainer 自动放在最前，配置驱动的 `ModelCheckpoint`/`EarlyStopping`/`EMA` 由 `build_callbacks` 硬编码装配。**契约**（`C-TRAIN-09`）：钩子签名固定（`on_train_begin/end`、`on_epoch_begin/end`、`on_validation_begin/end`、`on_batch_begin/end`）；`state_dict` 以**类名**为键聚合，同类多实例按顺序 zip；日志只能走 `trainer.logger`，不得 `print`；写盘/早停要有 rank0 语义（`DR-TRAIN-01`）。

### 4.8 transform（示例为最小形态）

```python
import numpy as np
from dvisionix.data.transforms import BaseTransform
from dvisionix.registry import TRANSFORMS

@TRANSFORMS.register()
@TRANSFORMS.register(name="my_identity")
class MyIdentity(BaseTransform):
    name = "my_identity"
    provides_normalization = False       # 只有做 mean/std 归一化的变换才置 True
    def __call__(self, sample):
        if "boxes" in sample:            # 字段缺失就跳过，不要报错
            sample["boxes"] = np.asarray(sample["boxes"], dtype=np.float32)
        return sample
```

**配置引用**：在自定义任务的 `build_transforms` 里 `TransformPipeline([...])` / `build_transform({"type": "my_identity"})`。**契约**（`C-DATA-04`、`DR-BOX-02/08`）：就地修改并返回**同一个 sample dict**；按字段缺失跳过；一条 pipeline 只允许一个 `provides_normalization=True`（两个直接 `ValueError`）；pipeline 不自动追加 `ToTensor`；`provides_normalization` 只用于防重复归一化，`BaseDataset` **不消费**（旧 docstring 说会检查，已过时）。

**归一化必须与 `data.mean/std` 同源（P2 起，`BUG-045` fixed）**：训练、导出 sidecar 与推理 pipeline 共用 `resolve_normalization` 的单一来源——`tools/train.py` 在 `data.mean/std` 配置时把解析后的 `mean/std` 传给 `task.build_transforms(train, image_size, mean=..., std=...)`；未配置则回退 ImageNet。自研任务/变换若自己做归一化，必须接收并透传这组 `mean/std`（或直接复用 `ImageNormalize` / 任务预设），否则训练实际归一化与 sidecar/推理不一致。`ImageNormalize` 的默认 `mean/std` 来自同一常量；`provides_normalization` 只是防重复标记。导出/推理的 `PreprocessSpec` 也从同一配置解析（见 [13-export-deployment.md](13-export-deployment.md)）。

### 4.9 dataset（示例为最小形态）

```python
import numpy as np
from dvisionix.data import BaseDataset
from dvisionix.registry import DATASETS

@DATASETS.register()
@DATASETS.register(name="my_dataset")
class MyDataset(BaseDataset):
    def __init__(self, num_samples=4, transforms=None, collate_fn=None):
        samples = [{"image": np.random.randint(0, 255, (8, 8, 3), dtype=np.uint8), "label": i % 2}
                   for i in range(num_samples)]
        super().__init__(samples, transforms=transforms, collate_fn=collate_fn)
```

**配置引用**：`data.dataset: my_dataset`（`tools/train.py` 对非 `dvx`/`custom`/`synthetic` 走 `build_dataset({"type": ...})`）。**契约**（`C-DATA-01/02`）：样本是普通 dict，`image` 必填（numpy uint8 RGB / 路径 / Tensor），按任务含 `label` / `boxes`+`labels` / `mask`；`__getitem__` 返回 dict 而非 `Sample` 实例；未知字段每个名字只告警一次；**变长字段需要 `collate_fn`**：`DataLoader` 不会自动读 dataset 属性，使用方仍要显式 `DataLoader(..., collate_fn=ds.collate_fn)`；`BaseDataset.__init__` 的缺省行为已修正（`BUG-008` 已修复）——显式参数优先，参数为 `None` 时回退子类**类级** `collate_fn`（`staticmethod` 会解包），因此「类级挂 `collate_fn` + 构造不传」现在能生效；给 `data_type` 属性才会被任务↔数据契约校验，否则放行。

### 4.10 整体模型（示例为最小形态）

```python
import torch.nn as nn
from dvisionix.registry import MODELS
from dvisionix.models import BaseModel

@MODELS.register()
@MODELS.register(name="my_cnn")
class MyCNN(BaseModel):
    task_type = "classification"         # 类属性写法，不会被实例 None 覆盖（DR-MODEL-11）
    def __init__(self, num_classes=10, in_channels=3):
        super().__init__()               # 不传 task_type 时基类不写实例属性
        self.num_classes = num_classes
        self.net = nn.Sequential(nn.Conv2d(in_channels, 16, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, num_classes))
    def forward(self, x, **kwargs):       # ClassificationTask 会传 labels=，可忽略
        return self.net(x)
```

**配置引用**：`model: {"type": "my_cnn", "num_classes": 10}`。**契约**（`C-MOD-01/05`）：`forward` 只返回原始预测（不做 NMS/decode/后处理，`DR-MODEL-07`）；能力声明 `supported_tasks`（非空优先）或 `task_type`（`DR-MODEL-11`）；可解码模型必须提供统一 `decode()`（`DR-MODEL-03`）。`init_weights()`/`from_config()` 是**可选钩子，训练入口不会自动调用**（见 §7）。

## 5. 新组件「成套交付」清单（`DR-MODEL-02`）

缺任何一项都视为未完成：

1. **注册**：`@REG.register()` + `@REG.register(name="snake_case")`，并挂到可导入链（`DR-MODEL-12`）；回调无注册表（例外，见 §4.7）。
2. **可运行配置**：放进 `configs/**/*.yaml` 的配置会被 `tests/test_e2e_configs.py` 自动发现并真实跑 1 epoch；暂时不可训练要登记 `KNOWN_BROKEN` + `xfail(strict=True)`，修好必须移除。
3. **测试**：组件单测 + 契约门禁；检测器/解码由 `tests/test_model_contracts.py` 参数化守护。
4. **契约更新**：`docs/contracts/` 对应条目（若改公开 API）+ `docs/domain/model-dev-rules.md`（若改规则）；新增注册项后重生成 `docs/contracts/_inventory.md`（`python tools/gen_docs_inventory.py`）并跑 `python tools/check_docs.py`。
5. **状态更新**：`docs/todo/`（BUG/TD/LIM 视情况）。

文件组织（`DR-MODEL-08/09`）：每类一文件、组合器经 Registry 构建下层；测试专用模型只在 `tests/fixtures/` 构建、隔离注册/清理且不打包，正式库不保留 toy 注册；分层改动先在 `docs/architecture/layers.yaml` 登记例外，再跑 `python tools/check_layering.py`。

## 6. 已知坑（写代码前先看）

- **`init_weights` 不会被自动执行**：全库只有 `BaseModel.init_weights` 的定义与 docstring，Trainer、构建入口、导出链路都没有调用它；`from_config` 同样只在显式调用时生效。自研组件请在 `__init__` 内完成初始化，或构建后手动调用。
- **测试模型与生产混用**：替换旧 Toy 的测试夹具在 `tests/fixtures/isolated_models.py`，使用 `isolated_*` 独立键并在测试作用域注册/清理；不要把夹具放进生产注册/配置/发行物，也不要恢复旧 `simple_cnn` 等测试注册（`DR-MODEL-09`）。
- **`input_style` 未声明 = 按单尺度注入**：装配器只认该属性（`DR-MODEL-04`）。官方多尺度检测头（`FCOSHead` / `RetinaNetHead` / `YOLOHead` / `DETR` 系头）自 v2.1 起已全部声明 `input_style="multi_scale"`（`BUG-023` fixed）；全部多尺度分割头（`UNetDecoder`、`SegFormerHead`/V2/V3、`UPerNetHead`、`SwinUNetDecoder`、`DeepLabV3PlusHead`、`MaskFormerHead`、`Mask2FormerHead`）也声明。自研多尺度头不声明就会按单尺度构建并报通道/形状错配；多尺度头的 `strides` 与特征层数不一致会在构建期抛 `ConfigError`（禁止静默丢层）。
- **`_name_` / `name` 选择器**：`name` 只有在值恰好是本表注册键时才被消费并告警；`{"type": ..., "name": ...}` 里的 `name` 是构造参数。别把组件选择写成裸 `name`，也不要在新代码里新增第三种主键（`DR-MODEL-10`）。
- **能力声明**：`task_type` 类属性**不会**被 `BaseModel.__init__` 的 `None` 覆盖（`DR-MODEL-11`）；网上/旧文档“只写类属性会被实例 None 覆盖”的说法与当前实现相反。多能力模型用 `supported_tasks`。
- **注册表惰性**：不 `import dvisionix.models` / `data` / `training` 就拿到空表；`keys()` 是活视图且按插入序，遍历时不要注册。
- **指标集合**：`MetricCollection` 构造时会 `reset()` 所有成员；成员 `name` 重复直接 `ValueError`。
- **collate 缺省回退**：`BaseDataset` 子类用 `staticmethod` 挂 `collate_fn`，构造时不传 `collate_fn` 会回退到类级属性、显式传参优先（`BUG-008` 已修复）；但 `DataLoader` 侧仍必须显式 `collate_fn=ds.collate_fn`（框架不会自动读 dataset 属性）。
- **YAML 里的 `loss`/`metrics` 列表**：v2.0.2 起配置驱动可用（`BUG-030` fixed）——`loss` 写成 list 即多损失组合、`metrics` 写成 list 即多指标组合；空 list 有语义（`metrics: []` = 显式不启用），不要用空 list 表达「用默认」（省略或写 `null`）。
- **同 stride neck 组合的 DDP 细节**：PANet 同 stride 组合可用，但对应 `downsample_convs` 是未使用参数；DDP 默认未开 `find_unused_parameters` 会中断，按 `TD-041` 处理。
- **多标签任务不要复用单标签指标**：内置 `MultiLabelTask` 默认多标签指标预设（`val_ml_*`）、构建期拒绝内置单标签指标（`BUG-041` fixed）；自定义指标要在 `update(logits, targets)` 里按 `(B, K)` 多热矩阵实现（见 §4.6）。
- **自定义归一化必须与配置同源**：配置 `data.mean/std` 现在真正进入训练/导出/推理（`BUG-045` fixed）；自研 `build_transforms` 若不接收 `mean/std` 而用 ImageNet 默认值，训练与 sidecar/推理会不一致（见 §4.8）。
- **拼错键的边界**：`model`/`data`/`loss`/`metrics` 子键会报 `ConfigError`；`task` 段与 `training.ema` 的未知键仍**不校验**（`BUG-069`/`BUG-062` open）——自定义任务若带 `**kwargs`，`task` 里的拼写错误会被静默吞掉，务必用 `config.resolved.yaml` 核对。
- **注册表异常的捕获**：`RegistryError`/`ExportError` 均可 `except DVisionixError` 统一捕获；`ConfigError` 仍与它们并列（`BUG-053` fixed）。CLI 侧统一捕获仍不完整（`TD-049`）。

## 7. 相关文档

- [contracts/02-registry.md](../contracts/02-registry.md)：`Registry`/`build_from_cfg`/选择器/惰性导入
- [contracts/04-models.md](../contracts/04-models.md)：`BaseModel`/`decode`/`input_style`/backbone/neck/head/loss 契约
- [contracts/03-data.md](../contracts/03-data.md)：`Sample`/`BaseDataset`/transforms/collate
- [contracts/05-training.md](../contracts/05-training.md)：`BaseTask`/`Callback`/Trainer
- [domain/model-dev-rules.md](../domain/model-dev-rules.md)：`DR-MODEL-*` 规则详情
- [architecture/01-module-map.md](../architecture/01-module-map.md)：分层、注册表全景、扩展点
- [07-custom-tasks.md](07-custom-tasks.md)、[08-task-detection.md](08-task-detection.md)、[09-task-segmentation.md](09-task-segmentation.md)、[11-model-zoo.md](11-model-zoo.md)
- 已知缺陷与限制：[todo/bugs.md](../todo/bugs.md)、[todo/unimplemented.md](../todo/unimplemented.md)；项目状态数字只在 [todo/status.md](../todo/status.md)
