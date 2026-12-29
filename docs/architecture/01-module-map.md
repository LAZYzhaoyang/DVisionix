# 模块地图：分层、子包、注册表与扩展点

> 状态: 生效
> 受众: maintainer / agent
> 更新触发: 新增/删除/移动子包或模块、分层清单 `layers.yaml` 或其例外变化、注册表增删或键风格变化、组件类目变化时**必须**同步
> 相关: `docs/architecture/layers.yaml`、`ADR-0003`、`ADR-0015`、`ADR-0017`、`DR-MODEL-01`、`DR-MODEL-02`、`DR-MODEL-08`、`DR-MODEL-09`、`DR-MODEL-14`、`docs/contracts/02-registry.md`、`docs/contracts/04-models.md`、`BUG-053`、`BUG-065`、`BUG-071`、`BUG-073`、`BUG-074`、`BUG-075`

## 1. 范围与读者

本页回答：代码如何分层、每个子包负责什么、组件通过哪些注册表被装配、依赖方向由什么机器检查、组合性有哪些已证实的限制、新增组件的入口在哪。

不回答：各模块公开 API 的精确签名（`docs/contracts/`）、端到端数据流（[02-data-flow.md](02-data-flow.md)）、训练运行时行为（[03-training-runtime.md](03-training-runtime.md)）、门禁细节（[04-quality-gates.md](04-quality-gates.md)）。

## 2. 结构 / 流程

### 2.1 五层模型（`layers.yaml` 与 `ADR-0003`）

层次编号**数字越小越靠上层**，依赖只能自上而下。清单的单一事实来源是 [`layers.yaml`](layers.yaml)，规则语义由 [`tools/check_layering.py`](../../tools/check_layering.py) 实现（`rules` 段只是人类可读说明，不被解析）。

| level | name | 成员（`packages`/`modules`） | 职责 |
|---|---|---|---|
| 0 | `assembly` 组合层 | `models/detectors`、`models/classifiers`、`models/segmenters`、`models/composer`（S1-M 试验性链/双塔/组合）、`dvisionix.assembly`（S1-T 训练/评估共享装配） | 把骨干/颈部/头部组装成可训练模型，持有 `decode` 薄桥接；新受控组合只做固定顺序链与固定共享双塔，不建通用 DAG；共享装配把 CLI/Python 的同路训练与评估收敛到 `train_from_config`/`evaluate_from_config` |
| 1 | `component` 组件层 | `models/heads`、`models/losses`、`models/backbones`、`models/necks` | 单一职责组件；每类一文件；组件间共享实现必须下沉 |
| 2 | `foundation` 基础层 | `models/layers`、`models/postprocess` | 通用算子、NMS/IoU、共享解码纯函数 |
| 3 | `shared` 共享层 | `models/base`、`models/spec`（S1-M 试验性规格）、`dvisionix.extensions`（S1-T 显式扩展契约/插件注册事务） | `BaseModel`、`model_task_types` 等共享契约；`spec` 提供端口规格、`describe_module`、`check_connection` 与四态结果；`extensions` 提供任务描述、策略、评价器类型与显式加载/事务目录（不依赖 training/assembly/models/data/torch） |
| 4 | `infrastructure` | `registry`、`errors`、`utils` | 注册表、异常族、设备/日志工具 |

```mermaid
flowchart TB
  ASM["assembly level 0<br/>detectors / classifiers / segmenters / assembly"]
  CMP["component level 1<br/>heads / losses / backbones / necks"]
  FND["foundation level 2<br/>layers / postprocess"]
  SHR["shared level 3<br/>models.base / models.spec / extensions"]
  INF["infrastructure level 4<br/>registry / errors / utils"]
  ASM --> CMP
  CMP --> FND
  FND --> SHR
  SHR --> INF
  ASM -.->|"允许越层 import 任意下层"| FND
  CMP -.->|"目标为 shared/infrastructure 时 R1 始终放行"| INF
```

图后解释：

- 实线是「典型调用方向」：组合器装配组件，组件使用算子，算子只依赖 torch 与注册表。虚线表示 R1 允许上层直接使用任意下层（层号单调不减）；指向 level 3/4 的依赖**始终放行**，因为它们是公共底座。
- S1-M 新增 `dvisionix.models.spec`（level 3）与 `dvisionix.models.composer`（level 0），均已在 `layers.yaml` 显式登记，无新增 layering exception；新模块被分层检查实际计入（新文件数核对见 [status.md](../todo/status.md)）。`composer` 复用 `LAYERS`/`MODELS`，不新增注册表；`spec` 只做声明/推导/连接检查，不执行前向。S1-T 追加 `dvisionix.assembly`（level 0）与 `dvisionix.extensions`（level 3），同样无新增例外；分层测试还断言 extensions 不依赖 training/assembly/models/data/torch、training 不反向依赖 assembly。
- 图上只画 `dvisionix.models` 子树、S1-T 两个模块与三个基础设施模块——**清单仍未覆盖全部库**。`data/`、`training/`、`config/`、`metrics/`、`export/`、`inference/`、`models/__init__.py` 不在清单中，检查器完全跳过（结构性缺口见 `TD-024`，详见 [tech-debt.md](../todo/tech-debt.md)）；所以「R1-R3 通过」不等于全库依赖方向正确。
- 按文件计，库内部分源码不在分层判定范围内（`models/__init__.py` 与上述目录；测试夹具在 `tests/` 不属于库内）；精确扫描与计数见 `docs/todo/status.md` 的分层检查记录。这表示「R1-R3 通过」不等于全库依赖方向正确。
- **已登记例外（5 条例外，含 R2）**：`layers.yaml` 的 `exceptions` 段登记 4 条 R3（骨干共享基类、NMS-free 头继承 YOLO 头、losses 子包/顶层共享 base 等）与 **1 条 R2**：`registry → errors`（`BUG-053` 收口 `8c2bad9`）。`registry` 与 `errors` 同属 infrastructure 层（level 4），`errors` 是所有层的共同底座；登记例外后 `registry.py` 恢复直接 `from .errors import RegistryError`，不再用 `from dvisionix import errors as _errors` 绕过。例外命中数/违规数/扫描文件数统一见 [status.md](../todo/status.md)（本页不复制现状数字）。

R1-R3 的判定语义（详见 [`tools/check_layering.py`](../../tools/check_layering.py) 与 `ADR-0003`）：

| 规则 | 判定 | 说明 |
|---|---|---|
| R1 | 目标层号 ≥ 源层号 | 向上依赖（源层号更大却 import 更上层）违规；目标为 level 3/4 始终放行 |
| R2 | 同层不同 unit 禁止互相 import | 如 `heads → losses`、`backbones ↔ necks`、`detectors → classifiers` 违规；共享实现要么下沉，要么经 Registry 注入 |
| R3 | 组件层包内非 `__init__.py` 兄弟 import 必须登记例外 | 只作用于 `component` 层；`__init__.py` 豁免 R3；例外来自真实代码，不得为过检查而编造 |

### 2.2 子包职责与关键文件

| 子包 | 职责 | 关键文件 / 入口 |
|---|---|---|
| `config/` | YAML 加载与 `_base_` 继承、深合并与 `_delete_`、点号访问、CLI 覆盖、schema 校验（顶层/`training`/`checkpoint` 告警，`model`/`data`/`loss`/`metrics` 子键白名单校验，`BUG-049` fixed；`checkpoint.*` 全量接线与 `data.return_meta` 拒绝、`training.pretrained_backbone` 旧位置兼容，`BUG-050` fixed；`task`/`training.ema` 未知子键仍不校验，`BUG-062`/`BUG-069` open）、`config.resolved.yaml` | `config/config.py`、`config/schema.py`、`config/defaults/*.yaml` |
| `registry.py` + `errors.py` | 13 个全局注册表与 `Registry.build`（未命中/重复注册/非法构建统一抛 `RegistryError`，含可用名与拼写建议，`BUG-053` fixed）；领域异常族（`ConfigError`/`DatasetSpecError`/`SplitError`/`TaskDataMismatchError`/`CheckpointError`/`RegistryError`/`ExportError`…，均可 `except DVisionixError`） | `registry.py`、`errors.py` |
| `data/` | `Sample` 契约、`BaseDataset`、DVX v2 规格/读取/切分/转换（唯一 `spec/v2` 实现；`PartitionManifest` 来源/分区指纹；group/session 感知 group_ratio 与严格空分区拒绝；det 分层按主类+框数）、labelme 单文件解析与 folder helper（伪标签阈值、`source.labelme.image_size_check` 默认 `error`；void 像素；严格几何）、栅格化、原子/几何同步/第三方变换、归一化单一来源 `resolve_normalization`（`BUG-045` fixed）、数据集预设（原生 id → 连续 label 映射）、collate；v1 reader/`SplitResult` 已退出（ADR-0018） | `data/sample.py`、`data/base.py`、`data/spec/`、`data/parsers/`、`data/transforms/`、`data/presets.py`、`data/collate.py`、`data/dvx_dataset.py` |
| `models/` | 模型基类与任务能力声明；算子层、骨干、颈部、头、损失、检测器、组合器、后处理原语；S1-M 试验性 `spec`/`composer`（原生算子、组合、适配器、`chain_model`/`shared_tower_model`，旧路径不变）；MaskFormer/Mask2Former `semantic_logits` 概率口径与共享 `maskformer_semantic_probs`（`BUG-027` fixed）；测试专用模型已移出本包至 `tests/fixtures/` | `models/base.py`、`models/spec.py`、`models/composer.py`、`models/layers/`、`models/backbones/`、`models/necks/`、`models/heads/`、`models/losses/`、`models/detectors/`、`models/classifiers/`、`models/segmenters/`、`models/postprocess.py` |
| `training/` | 统一 Trainer（per-rank RNG 派生、DDP `drop_last`、`one_cycle` step 级、compile 运行期回退、优化步 EMA 标记、空 loader 边界）、Task 体系、回调（含 `ema_last` 仅 rank0 原子写，`BUG-055` fixed）、优化器/调度器注册表（plateau monitor 构建期校验）、checkpoint 契约、三级契约校验、workdir、装配层（`checkpoint.*` 接线）、检测评估 | `training/trainer.py`、`training/tasks/`、`training/callbacks/`、`training/optim/`、`training/checkpoint.py`、`training/contract.py`、`training/workdir.py`、`training/builder.py`、`training/evaluation.py` |
| `metrics/` | 原子指标、`MetricCollection`、预设组合、检测/分割/全景评估实现；**多标签指标 `metrics/multilabel.py`**（5 个多标签指标类 + `MultiLabelMetrics` 预设，`BUG-041` fixed）；Panoptic 严格 `>0.5`/COCO SQ（`BUG-038` fixed）、MaskAP 缓存优化（`BUG-039` fixed）、torchmetrics 哨兵清洗（`BUG-040` fixed） | `metrics/base.py`、`metrics/collection.py`、`metrics/{classification,multilabel,segmentation,detection,panoptic}.py`、`metrics/presets.py` |
| `inference/` | 预处理规格与流水线（`resolve_normalization`/`resolve_preprocess_spec_from_config` 与训练/导出同源，`BUG-045` fixed）、统一 `Results`（`schema_version=1` 与 `load` 校验，`BUG-047` fixed）、三任务 Predictor、结果序列化/可视化 | `inference/preprocess.py`、`inference/results.py`、`inference/predictors.py` |
| `export/` | `BaseExporter`/`EXPORTERS`、`ExportResult`、`VerifyReport`、ONNX 导出/校验（`verify` 参数校验、`output_path_map` 最终名、`verify` 失败抛 `ExportError`，`BUG-046`/`BUG-053` fixed）、TensorRT 占位 | `export/base.py`、`export/onnx_exporter.py`、`export/tensorrt.py` |
| `utils/` | 设备选择、`move_to_device`、`set_seed`、console/file 日志、JSONL、TensorBoard | `utils/device.py`、`utils/logging/` |
| `assembly.py` / `extensions.py`（S1-T） | 共享训练/评估装配（显式插件、配置/动作/来源校验、`extensions.json`、扩展 evaluate）；显式扩展契约、插件事务目录与策略/评价器类型；内置训练路径与唯一 `Trainer` 不变 | `dvisionix/assembly.py`、`dvisionix/extensions.py` |
| `tools/`（库外） | 业务 CLI：train/infer/export/init_dataset/check_dataset/convert_dataset/evaluate/benchmark/hparam_search/check_layering；另有 `check_docs.py`（文档体系与文档-实现口径检查）与 `gen_docs_inventory.py`（`_inventory.md` 生成/漂移检查） | `tools/*.py`（新增 `tools/evaluate.py`） |

### 2.3 注册表全景

共 **13 个 `Registry`**；条目数、唯一实现数与当前各表规模见 `docs/todo/status.md`（本页不复制数字）。注册发生在**子模块被导入时**：`import dvisionix` 不会填充任何表，必须 `import dvisionix.models` / `training` / `data` / `metrics` / `export`。

| 注册表 | 定义处 | 主要注册来源 | 构建入口 | 键风格 |
|---|---|---|---|---|
| `MODELS` | `registry.py` | `models/{detectors,classifiers,segmenters}` | `models.build_model` | 类名 + snake_case 双键 |
| `BACKBONES` | `registry.py` | `models/backbones/` | 组合器经 `BACKBONES.build` | 双键 |
| `NECKS` | `registry.py` | `models/necks/` | 组合器经 `NECKS.build` | 双键 |
| `HEADS` | `registry.py` | `models/heads/` | 组合器经 `HEADS.build` | 双键 |
| `LAYERS` | `registry.py` | `models/layers/` | `models.layers.build_layer`（norm/激活走 `build_norm_layer`/`build_activation_layer` 的独立名表） | 双键 |
| `LOSSES` | `registry.py` | `models/losses/` | `models.losses.build_loss(es)` | 双键 |
| `DATASETS` | `registry.py` | `data/base.py`、`data/presets.py`、`data/datasets/` | `data.build_dataset` | 双键（含多别名） |
| `TRANSFORMS` | `registry.py` | `data/transforms/` | `build_transform`/`build_pipeline` | 双键 |
| `METRICS` | `registry.py` | `metrics/`（含 `metrics/multilabel.py`、预设） | `metrics.build_metric`、预设 | 双键 |
| `TASKS` | `registry.py` | `training/tasks/`（循环注册） | `training.build_task` | **单键**（类名） |
| `EXPORTERS` | `export/base.py` | `export/onnx_exporter.py`、`export/tensorrt.py` | `export.build_exporter` | **单键**（`name=`） |
| `OPTIMIZERS` | `training/optim/optimizers.py` | 直接注册 torch 优化器类 | `build_optimizer` | **单键**（`name=`） |
| `SCHEDULERS` | `training/optim/schedulers.py` | 函数注册 | `build_scheduler` | **函数键 + 别名**（同一实现多个键） |

```mermaid
flowchart LR
  YAML["配置 dict：type / _name_ / 兼容 name"] --> BUILD["Registry.build"]
  BUILD --> GET["按注册键取类或函数"]
  GET --> INST["kwargs 实例化"]
  INST --> CHILD["组合器内部继续 BACKBONES/NECKS/HEADS.build"]
  REG["装饰器 register：类名 + snake_case"] -.->|"导入子模块时填充"| BUILD
```

图后解释（另见 `ADR-0002`）：

- 组件选择**首选 `type`**；`_name_` 是显式别名；`name` 只在「值恰好是本表注册键」时作为选择器并发出 `DeprecationWarning`，否则原样传给构造函数（`timm_backbone` 的 `name=resnet18` 依赖这一点）。
- **注册/构建失败统一抛 `RegistryError`（P2 起，`BUG-053` fixed）**：未命中（含可用名与拼写建议）、重复注册（`force=True` 才覆盖）、非法构建参数都抛 `RegistryError`（`DVisionixError` 子类）；构造器自身参数错误不包装。注册键只有「类名」与「snake_case」两类，`_name_` 仅是构建侧兼容。
- 组合器只经注册表构建下层（R5），不直接 import 具体组件类——这是「注册即可用」的实现基础。
- 根包 `dvisionix` 只懒导出部分 builder 与注册表对象；`LAYERS`/`EXPORTERS`/`OPTIMIZERS`/`SCHEDULERS` 不在根导出，需从子模块取。若干公开数据集预设类注册进 `DATASETS` 但未在 `dvisionix.data` 顶层导出，只能从 `dvisionix.data.presets` 取（导出面缺口，见本页「已知缺口」）。

### 2.4 组件分类清单（类别与代表项）

完整清单由自动生成的 `docs/contracts/_inventory.md`（`tools/gen_docs_inventory.py`）负责；此处只给类别与代表项，便于定位「该去哪个子包找/加」：

| 类别 | 代表项（非完整清单） | 所在子包 |
|---|---|---|
| 层 / 算子 | `ConvNormAct`、`CSPLayer`、`ELAN`、`WindowAttention`、`DeformableAttention`、`PatchEmbed`、`AnchorGenerator` | `models/layers/` |
| 骨干 | Sequential、ConvNeXt(+V2)、CSPDarknet、MobileNetV3、EfficientNetLite、ViT、Swin(+V2)、MiT、timm 包装 | `models/backbones/` |
| 颈部 | FPN、PANet、PixelDecoder | `models/necks/` |
| 检测头 | FCOS、RetinaNet、YOLO 系列、DETR/RT-DETR/Deformable-DETR、DINO、CenterNet、NMS-free | `models/heads/detection/` |
| 分类头 | Cls、ArcFace/CosFace/SphereFace/AdaFace/NormFace/CurricularFace/PartialFC/Circle、MultiLabel、SimCLR | `models/heads/classification/` |
| 分割头 | Seg、FCN、DeepLabV3(+)、UNet、SegFormer(+V2/V3)、PSP、UPerNet、BiSeNet、MaskFormer/Mask2Former、SwinUNet | `models/heads/segmentation/` |
| 检测器 | FCOS、RetinaNet、YOLOv5/7/8/9/10/11、DETR 家族、CenterNet、DINO-lite；各带 `decode` | `models/detectors/` |
| 组合器 | `LinearClassifier`、`MultiTaskClassifier`、`SegmentationModel`、`SwinUNet` | `models/classifiers/`、`models/segmenters/` |
| 损失 | 分类/分割/检测损失 + assigner/matcher/box_loss、蒸馏损失、`LossComposer` | `models/losses/` |
| 指标 | Accuracy/TopK/Precision/Recall/F1、多标签 `MultiLabel*`（Accuracy/Precision/Recall/F1/AP）、mIoU/PixelAcc/Dice、mAP、MaskAP、PanopticQuality、`MetricCollection` 与预设（含 `MultiLabelMetrics`） | `metrics/`（多标签在 `metrics/multilabel.py`） |
| 任务 | Classification/Detection/Segmentation/MultiLabel/MultiTaskClassification/SimCLR/LinearEval/MaskFormer | `training/tasks/` |
| 回调 | ProgressBar（Trainer 默认注入）、ModelCheckpoint、EarlyStopping、EMA、DistillCallback | `training/callbacks/` |
| 数据集 | `BaseDataset`、`CustomDataset`、`DVXDataset`、CIFAR/ImageNet/COCO/VOC/Cityscapes/ADE20K/ImageFolder | `data/` |
| 变换 | 原子图像变换、几何同步（box/mask）、标签张量化、albumentations 适配、任务预设 pipeline | `data/transforms/` |

### 2.5 依赖方向与覆盖边界

```mermaid
flowchart LR
  TOOLS["tools CLI"] --> TRAIN["training"]
  TOOLS --> DATA["data"]
  TOOLS --> MODELS["models"]
  TOOLS --> EXPORT["export"]
  TOOLS --> INFER["inference"]
  TRAIN --> MODELS
  TRAIN --> DATA
  TRAIN --> METRICS["metrics"]
  INFER --> TRAIN
  EXPORT --> MODELS
  MODELS --> REG["registry / errors / utils"]
  DATA --> REG
  TRAIN --> REG
```

图后解释：

- 可机器判定的只有 `MODELS` 内部与 `registry/errors/utils`（实线中进入 `MODELS` 之后的部分）；`tools`、`training`、`data`、`metrics`、`export`、`inference` 之间的依赖**没有**分层门禁，靠各自测试与约定约束。
- **同层例外已登记**：`registry → errors` 是 infrastructure 层内的 R2 依赖，P2 收口（`BUG-053` fixed、`8c2bad9`）已在 `layers.yaml` 登记为 R2 例外（`dvisionix/registry.py` → `dvisionix/errors.py`），`registry.py` 恢复直接导入 `RegistryError`；其余 4 条例外均为 R3（骨干共享基类、NMS-free 头继承 YOLO 头、losses 子包/顶层共享）。例外数与命中统计见 `docs/todo/status.md`。
- `inference/` 允许 import `training.tasks` 是**有意设计**：推理必须复用训练期预设变换才能保证预处理一致，`inference/preprocess.py` 用模块名字符串延迟导入以避免循环依赖。它不在清单内，故不是漏登记例外；若将来纳入 `layers.yaml`，必须同时登记该例外。
- `data/` 与 `training/` 可 import `models` 的任何部分（包含内部模块），是当前最大的耦合面；新增跨层 import 前先确认是否应下沉到 `layers/` 或经 Registry 注入。

## 3. 关键约束

| 约束 | 规则 ID | 说明 |
|---|---|---|
| 分层例外先登记再改代码 | `DR-MODEL-01`、`ADR-0003` | 新增例外必须与引入它的代码同一变更；`reason` 必须能说明为什么下沉/注入不可行；R2 例外尤其谨慎（当前仅 `registry → errors` 1 条，`BUG-053` 收口登记）；未命中的过期例外需人工清理 |
| 新组件成套交付 | `DR-MODEL-02` | 注册 + 可运行配置 + 测试 + 契约更新 + `docs/todo` 状态 |
| 组件文件组织 | `DR-MODEL-08`、`R7` | 每头/每类一文件；组合器是子包；新增组合模型在对应子包新建文件并导出 |
| 测试模型隔离 | `DR-MODEL-09` | 测试专用模型只在 `tests/fixtures/` 构建、隔离注册/清理且不打包；正式库不保留 toy 注册；**无独立机器门禁**，由隔离/负向/打包测试与评审覆盖 |
| decode 统一契约 | `DR-MODEL-03` | 前两个位置参数必须是 `(preds, image_hw)`，并接受 `score_threshold`/`iou_threshold`/`max_detections`；由 `tests/test_model_contracts.py` 门禁 |
| 能力声明优先序 | `DR-MODEL-11` | `supported_tasks` 优先于 `task_type`；类属性不得被实例属性覆盖 |
| `input_style`/`needs_batch` 契约 | `DR-MODEL-04`、`DR-MODEL-05` | 多尺度头自声明 `input_style="multi_scale"`（官方多尺度检测头自 v2.1 起全部声明，`BUG-023` fixed）；`strides` 与特征层数在构建期交叉校验；需要 `batch` 的模型声明 `needs_batch=True` |
| 注册命名与重复 | `DR-MODEL-10` | `type` 首选；未命中/重复注册/非法构建统一 `RegistryError`（`BUG-053` fixed）；不要新增第三种主键 |
| 惰性导入副作用 | `DR-MODEL-12` | 使用注册表前显式导入对应子模块，否则拿到空表 |

## 4. 扩展点与修改指南

统一入口：**继承基类 → 注册 → 加到配置 → 补测试 → 更新契约与 `docs/todo`**（`DR-MODEL-02`）。逐类必做项：

| 新增 | 注册方式 / 文件位置 | 必做项（除注册、配置、测试外） |
|---|---|---|
| 层 / 算子 | `models/layers/` 新文件 + `@LAYERS.register()` 双键 | 只依赖 torch/registry；被多个组件复用时先考虑下沉；导出到 `models/layers/__init__.py` |
| 骨干 | `models/backbones/` 新文件 + `@BACKBONES.register()` | 实现 `out_channels`/`num_features`（`DR-MODEL-06`）；`features_only` 语义；形状测试进 `tests/test_models/` |
| 颈部 | `models/necks/` + `@NECKS.register()` | 声明 `out_channels`/`num_outs`；相邻层同 stride 已可组合（PANet 自适应，`BUG-022` fixed；同 stride 分支的 `downsample_convs` 为未使用参数，`TD-041`） |
| 头部 | `models/heads/<task>/` 新文件 + `@HEADS.register()` | 多尺度头声明 `input_style="multi_scale"`（`BUG-023` fixed）；检测头提供 `decode` 并通过 `tests/test_model_contracts.py`；`strides` 层数必须与特征层数一致（构建期 `ConfigError`） |
| 损失 | `models/losses/` + `@LOSSES.register()` | 实现 `BaseLoss` 接口与 `compute_loss` 兼容；损失归一化口径按 batch/层数（`ADR-0009`；DETR 系/CenterNet 已按 batch 归一化，`BUG-015`/`BUG-019` fixed） |
| 指标 | `metrics/` + `@METRICS.register()` | `reset/update/compute`；`per_class`/`ignore_index` 语义；接入 `MetricCollection` 预设 |
| 任务 | `training/tasks/` + `TASKS.register`（循环注册或显式） | 声明 `accepted_model_tasks`/`accepted_data_types`/`required_batch_fields`；实现 `build_transforms`；更新 `tools/train.py` 的 `_TASK_MAPPING` 与 `schema.TASK_TYPES`；补 E2E 配置 |
| 回调 | `training/callbacks/` + 挂到 `build_callbacks` 或编程式列表 | 实现所需生命周期钩子；`state_dict/load_state_dict` 支持 resume；rank0 语义明确 |
| 数据集 / 变换 | `data/` + `@DATASETS`/`@TRANSFORMS.register()` | 遵守 `Sample` 字段契约（`DR-BOX-01`）；未知字段名由 `BaseDataset` 告警；collate_fn 语义 |
| 检测器 / 分类器 / 分割器 | `models/{detectors,classifiers,segmenters}/` 新文件 + `@MODELS.register()` | 经 Registry 组装下层（R5）；`decode` 双键与统一签名；组合进 `models/__init__.py` 导出 |
| 导出格式 | `export/` 新文件 + `@EXPORTERS.register(name=...)` | 实现 `BaseExporter.export/verify`；返回 `ExportResult`/`VerifyReport`；更新 `docs/contracts/08-export.md` |

修改本链路时的检查清单：

1. 改 `layers.yaml` 例外 → 跑 `python tools/check_layering.py` 与 `pytest tests/test_architecture -q`，确认新例外 `hits>0`。
2. 新增/改名注册组件 → 同步 `docs/contracts/_inventory.md`（自动生成）、`docs/guides/11-model-zoo.md`、本页「组件分类清单」与 `docs/todo/`。
3. 改动模型/数据/训练契约 → 同步对应 `docs/contracts/` 与 `docs/domain/`，必要时补 ADR 与 `CHANGELOG`。
4. 新增官方配置 → 自动进入 E2E 门禁；若暂时不可训练，用 `KNOWN_BROKEN` + `xfail(strict=True)` 登记，修复后必须移除。

## 5. 已知缺口

**组合性限制（已证实的反例，均为 `BUG` 而非架构保证）**

| 反例 | 问题 | 影响 |
|---|---|---|
| PANet 同 stride 组合 | ✅ 已修复（P1，`BUG-022` fixed@660de55）：自底向上路径按相邻层实际 shape 自适应（1:1 直连 / 2:1 stride-2 卷积 / 其它比例插值） | 同 stride 组合可用；对应 `downsample_convs` 成为未使用参数，DDP 默认 `find_unused_parameters=false` 会中断（`TD-041`） |
| 多尺度检测头 | ✅ 已修复（P1，`BUG-023` fixed@acdf076）：全部多尺度检测头显式声明 `input_style="multi_scale"`；`strides` 与特征层数不匹配构建期抛 `ConfigError`（`validate_head_strides`） | 自定义头仍需自声明；重训历史结果不可比 |
| Mask2Former / MaskFormer | ✅ 已修复（P1/P2）：全部 PixelDecoder 层进入 memory 与 mask 融合，无死参数、DDP 可默认 `find_unused_parameters=false`（`BUG-024` fixed@fd73b81）；全背景 mask 的 `-inf` 注意力行回退为 0（`BUG-026` fixed@560a566）；`semantic_logits` 统一为概率图（`BUG-027` fixed@4b9822a：值域 `[0,1]`、像素类和为 1，`pred_masks` 仍 logits） | 输出分辨率契约不变；CPU 训练开销增加（`TD-037`，已获用户接受）；键名仍叫 `semantic_logits`（`TD-053`）；历史 MaskFormer 语义训练/结果不可比 |
| Swin / SwinV2 | ✅ 已修复（P1，`BUG-018` fixed@2c341f6）：shift region mask + WindowAttention 相对位置偏置对齐官方语义；SwinV2 复用同一 mask 语义 | 仍为 compact 堆叠、权重不与官方互导；`swin_backbone` 旧本项目 checkpoint 因新增 RPB 参数 key 不兼容（SwinV2 不新增参数但数值语义变化）；SwinV2 仍缺 LayerScale/logit scale（`TD-017`） |
| ViT 非方形输入 | ✅ 已修复（P1，`BUG-021` fixed@5e58df5）：patch 网格由实际 `(H//p, W//p)` 推导；不可整除抛 `ConfigError` | 仍为单尺度、FFN 用默认 ReLU（`TD-013`） |
| GRN（ConvNeXtV2） | ✅ 已修复（P1，`BUG-017` fixed@6b8d8cf）：官方公式含 identity 与加性 `beta`，零初始化恒等 | 历史 ConvNeXtV2 曲线/权重不可比 |

共同原因：组件间只靠 `dict` 参数与 Duck Typing 组合，**没有全量 schema 级约束**（通道数、层数、是否需要 batch）；`BUG-023` 已补 `input_style`/strides 的构建期校验，config 子键校验也已覆盖 `model`/`data`/`loss`/`metrics`（`BUG-049` fixed@34dd785，`data` 为封闭白名单）。新增组合前先查 `docs/domain/model-dev-rules.md` 与对应 `BUG`。

**其他缺口**

- 分层机器检查只覆盖 `models` 子树与基础设施；`data/`、`training/`、`config/`、`metrics/`、`export/`、`inference/` 无 R1-R3 约束（约四成文件），跨层耦合可能漂移（`TD-024`）。
- `tests/fixtures` 测试模型隔离、`R4`-`R7` 的语义约束没有独立机器门禁，只靠评审与专项测试（`DR-MODEL-09` 已有隔离/负向/打包测试覆盖）。
- 导出面缺口：部分公开数据集预设未在 `dvisionix.data` 顶层导出；`dvisionix.models.__all__` 曾有重复导出项；根包不导出 `LAYERS`/`EXPORTERS`/`OPTIMIZERS`/`SCHEDULERS`。
- `decode` 的**数值**契约只覆盖部分检测器（`TD-026`），签名门禁不等于标签/坐标对应关系正确；`DetectionPredictor` 未剥包装（`BUG-065` open）。
- **P2 新增缺口（open，暂缓）**：`metrics/multilabel.py` 已纳入注册/导出，但 `check_docs` 尚未实现 inventory→契约覆盖检查（`BUG-075`）；`tools/benchmark.py` 无测试、`tools/` 不在覆盖率门禁（`BUG-073`）；`.gitignore` 未覆盖 `<repo>/project/data`（`BUG-074`）；ADE20K 预设目录布局与官方不符（`BUG-071`）；`hparam_search` 默认把 `runs/` 写进仓库（`BUG-072`）；`task`/`training.ema`/`scheduler` 子键仍不校验（`BUG-062`/`BUG-069`/`TD-050`）。
- **异常族已接入**（P2，`BUG-053` fixed）：registry 抛 `RegistryError`、导出/verify 抛 `ExportError`（兼 `RuntimeError`）、sidecar 读写抛 `ExportError`；`ModelOutputMismatchError`/`DVisionixError` 仍为定义未直接 raise 的基类/专用异常（保留）；CLI 统一捕获仍不完整（`TD-049`）。
- 旧根级架构文档（P4 归档）与本目录内容重叠，当前以本目录为准；`docs/README.md` 的状态列由文档维护者统一更新。

## 6. 相关文档

- [`layers.yaml`](layers.yaml)：R1-R3 机器清单与例外（**不得手改以绕过规则**）
- `ADR-0002`（配置驱动 + 注册表 + 惰性导入）、`ADR-0003`（分层规则与 AST 检查器）
- `docs/contracts/02-registry.md`、`docs/contracts/04-models.md`、`docs/domain/model-dev-rules.md`
- `docs/contracts/_inventory.md`（自动生成：注册键/公开导出/CLI/异常/配置键全量清单；含多标签指标与 `infer.py` 新阈值参数）
- [02-data-flow.md](02-data-flow.md)、[03-training-runtime.md](03-training-runtime.md)、[04-quality-gates.md](04-quality-gates.md)
- `docs/todo/bugs.md`、`docs/todo/tech-debt.md`、`docs/todo/status.md`、`docs/todo/real-data-audit.md`


## S1-R 模块（R1 追加）

- `dvisionix.retrieval`（level 1，公开四函数 `extract_embeddings`/`compare_embeddings`/`build_index`/`query_index`）：精确检索 Pipeline、权重/预处理 provenance、索引指纹与 CLI 共享实现；只依赖 shared/training 只读视图与既有模型/检查点工具，不导入 `assembly`。
- `dvisionix.metrics.retrieval`（shared level 3）：task-27 确定性纯指标内核；不注册 `METRICS`、不由 metrics 包导出。
- `dvisionix.training.tasks.retrieval`：内置受信 retrieval 动作/数据视图/真实 evaluator/校准；`assembly._get_builtin_descriptor` 惰性解析，外部 `_TASKS` 不登记；`tools/retrieval.py` 与 `tools/export.py` 的 retrieval 窄分支为公开入口，旧 `infer.py` 不变。
