# 模型 API 契约（models）

> 状态: 草稿
> 受众: agent / 维护者
> 更新触发: 修改 `dvisionix/models/` 的公开类 / 注册名 / 组件装配规则 / decode 契约 / `__all__` 导出时**必须**同步
> 相关: `docs/contracts/00-conventions.md`、`05-training.md`、`docs/domain/model-dev-rules.md`、`docs/domain/coordinates-and-masks.md`、`BUG-011`/`015`/`016`/`017`/`018`/`019`/`020`/`021`/`022`/`023`/`024`/`025`/`026`/`027`/`044`（fixed）、`BUG-058`/`060`/`066`/`067`/`068`（open）、`docs/todo/status.md`

本文件是 `dvisionix/models/` 的公开 API 与模块级规则。组件注册键的**全集**由
`contracts/_inventory.md`（P6 自动生成）给出，本文件覆盖契约语义；注册/构建机制本身见
`02-registry.md`，坐标与掩码分层语义见 `docs/domain/coordinates-and-masks.md`（`DR-BOX-*`）。

## 1. 范围与稳定性

- 覆盖的公开对象：`BaseModel` / `model_task_types` / `TASK_TYPES`；检测器与 `decode()`
  契约；backbone / neck / head 组件接口；`BaseLoss` / `LossComposer` / `compute_loss` /
  `build_loss(es)`；组合器（detector / classifier / segmenter）；`postprocess` 原语；
  `build_model` / `build_neck` / `build_head` 与 `dvisionix.models.__all__`。
- 不覆盖：各组件内部网络结构（层数、通道、超参默认值）；timm 下游模型行为；私有函数。
- 稳定性：
  - `stable`：`BaseModel` 契约、`model_task_types`、`decode()` 签名与三元组返回、
    `build_model` / `build_neck` / `build_head`、`dvisionix.models` 顶层已导出名字。
  - `experimental`：`supported_tasks`（P2 引入的能力声明）、路由式多任务组合器
    `MultiTaskClassifier`、MaskFormer/Mask2Former `full` 模式输出。
  - 检测/分割 head 的具体参数以各构造签名为准，默认值变更不视为破坏性变更（须记 CHANGELOG）。

## 2. 公开 API

### 2.1 模型基类与任务能力

#### C-MOD-01 `BaseModel`

| 项 | 内容 |
|---|---|
| 签名 | `BaseModel(task_type: str \| None = None)`，继承 `torch.nn.Module` |
| 类属性 | `task_type: str \| None = None`；`supported_tasks: tuple[str, ...] = ()` |
| 构造校验 | 显式传入的 `task_type` 必须在 `TASK_TYPES` 内，否则抛 `ValueError`；传 `None` 时**不写实例属性** |
| 方法 | `forward(x, **kwargs)`（抽象语义：只返回原始预测）、`init_weights()->None`、`from_config(cfg)->BaseModel`（默认 `cls(**dict(cfg))`） |
| 约束 | 类属性声明不得被实例 `None` 覆盖（`DR-MODEL-11`）；子类可直接写 `task_type = "detection"` 并 `super().__init__()` |

`from_config` 与 `init_weights` 是**可选钩子**：默认实现分别为 `cls(**dict(cfg))` 与
`return None`，不得假设子类一定实现。

#### C-MOD-02 `TASK_TYPES` 与 `model_task_types(model)`

| 项 | 内容 |
|---|---|
| 签名 | `TASK_TYPES = {"classification", "detection", "segmentation"}`；`model_task_types(model: nn.Module) -> tuple[str, ...]` |
| 输入 | 任意 `nn.Module`（不强制继承 `BaseModel`） |
| 输出 | 能力元组；优先级：非空 `supported_tasks` > 非空 `task_type` > `()` |
| 容错 | `supported_tasks` 误写成字符串时按单元素元组处理，不会拆成字符 |
| 约束 | 空元组 = 未声明能力，由 `training.contract` 决定放行或报错（`DR-MODEL-11`） |

#### C-MOD-03 模型任务三值 vs 配置任务五值

| 概念 | 取值 | 权威来源 |
|---|---|---|
| 模型 `task_type`（`BaseModel`） | `classification` / `detection` / `segmentation` | `dvisionix/models/base.py::TASK_TYPES` |
| 配置 `task_type`（训练入口） | 上述三类 + `multi_task_classification` / `simclr` | `dvisionix/config/schema.py::TASK_TYPES` |

两者**不是同一概念**：路由式多任务模型用 `supported_tasks = ("multi_task_classification",)`
声明能力，而不是写 `task_type`（`DR-MODEL-11`）。`simclr` 等训练任务类型同样不进入
模型三值；要求模型具备分类能力即可（见 `05-training.md` 的任务契约表）。

### 2.2 生命周期与通用能力

#### C-MOD-04 `count_parameters` / `freeze` / `unfreeze` / `get_device`

| 项 | 内容 |
|---|---|
| `count_parameters() -> int` | 统计 `requires_grad=True` 的参数元素数 |
| `freeze()` / `unfreeze()` | 仅切换所有参数的 `requires_grad`；**不改变** `train/eval` 状态 |
| `get_device() -> torch.device` | 依次取第一个参数、第一个 buffer 的设备；都没有时返回 CPU（不抛 `StopIteration`） |
| 约束 | `freeze()` 不冻结 BN running stats：要冻结统计量需调用方额外 `model.eval()`（参考 `LinearEvalTask`）；训练态下 BN 统计仍会更新 |

### 2.3 前向与解码契约

#### C-MOD-05 `forward` 只返回原始预测

| 项 | 内容 |
|---|---|
| 签名 | `forward(self, x, **kwargs)`（各组合器可加关键字，如分类组合器的 `**kwargs` 透传） |
| 输出 | 原始张量或 dict：检测为多尺度原始预测 dict；分割为 logits 张量或 `full` 模式 dict；分类为 logits；多任务为 `{任务: logits}` |
| 禁止 | 不得在 `forward` 内做 NMS / 阈值筛选 / decode / 反变换（`DR-MODEL-07`） |
| 约束 | 后处理只能在 `decode()`（或 `postprocess` 原语）中完成；导出只导出 `forward` 原始输出 |

#### C-MOD-06 检测/分割模型 `decode()` 统一契约

| 项 | 内容 |
|---|---|
| 签名 | `decode(self, preds, image_hw, score_threshold=..., iou_threshold=0.5, max_detections=100)` |
| 位置参数 | 恰好两个：`preds`（`forward` 输出）、`image_hw=(H, W)`（本次前向输入图像尺寸，不是原图） |
| 关键字 | 检测 decode 必须可接受 `score_threshold` / `iou_threshold` / `max_detections`（`DR-MODEL-03`）；`DetectionTask.validation_step` 与 `DetectionPredictor` 会无条件传这三个。分割 decode（MaskFormer 系）用 `mask_threshold` 替代 `iou_threshold` |
| 检测输出 | `(boxes_list, scores_list, labels_list)`：每图 `(K,4)` **像素 xyxy**、`(K,)`、`(K,) long`；无命中返回空张量而非 `None`。裁剪不一致：FCOS / RetinaNet / YOLO / CenterNet 在 decode 内 clamp 到 `[0,W]`/`[0,H]`，**DETR 系不 clip**（推理侧统一裁到 `[0,W-1]`/`[0,H-1]`） |
| 分割输出 | MaskFormer 系 `(masks_list, scores_list, labels_list)`：每图 `(K,H,W) bool`、`(K,)`、`(K,)` |
| 阈值语义 | 各检测器默认值不同：DETR 系 / FCOS / YOLO 系为 `score_threshold=0.05`；`CenterNet` / `NMSFreeYOLO` / `MaskFormer` 系为 `0.3`。**调用方必须显式传阈值**才能跨模型统一口径 |
| 约束 | 输出坐标属于 `DR-BOX-04`；DDP / `torch.compile` 包装层只代理前向、不转发自定义方法，因此**消费端必须先剥包装**再调用 `decode`（`training/tasks/base.py` 的 `_unwrap_model`）；`DetectionTask` / `MaskFormerTask` 已如此实现（`BUG-001` fixed@6668fe4） |

接线消费者：`DetectionTask.validation_step`、`MaskFormerTask`、`training.evaluation.evaluate_detection`、
`inference.predictors.DetectionPredictor`、`tools/infer.py`。

#### C-MOD-07 共享解码函数与后处理原语

`dvisionix.models.postprocess` 只放**模型无关原语**；模型专属解码与所属检测器同文件：

| 对象 | 位置 | 说明 |
|---|---|---|
| `maskformer_decode(preds, image_hw, score_threshold=0.3, mask_threshold=0.5, max_detections=100)` | `models/postprocess.py` | 共享契约解码器（MaskFormer / Mask2Former full 模式）；`BUG-027` 起缺少 `semantic_logits` 时用 `maskformer_semantic_probs` 重建；实现 `:119-148` |
| `normalize_semantic_probs(semantic_map)` | `models/postprocess.py:68-86` | 语义分数图 → 逐像素类别概率分布（值域 `[0,1]`、类和 1；全零像素回退均匀分布）；`BUG-027` |
| `maskformer_semantic_probs(pred_logits, pred_masks, num_classes=None)` | `models/postprocess.py:89-116` | 官方语义分数 `sum_q softmax(P)[:C] * sigmoid(mask)` 再逐像素类别归一化；MaskFormer/Mask2Former/推理/`panoptic_decode` 共用（`BUG-027`）；**不在 `dvisionix.models` 顶层 `__all__`**（从 `dvisionix.models.postprocess` 导入） |
| `nms(boxes, scores, iou_threshold=0.5)` / `batched_nms(...)` / `box_iou` | `models/postprocess.py` | 纯 PyTorch 实现，避免依赖 `torchvision.ops`；`batched_nms` 用坐标偏移实现类间不抑制 |
| `detr_decode(preds, image_hw, score_threshold=0.05, iou_threshold=0.5, max_detections=100, topk=300)` | `models/detectors/base.py` | DETR / DINO / RT-DETR / Deformable-DETR 共用 |
| `fcos_decode` / `retinanet_decode` / `yolo_decode` | 各自 `models/detectors/<name>.py` | 位置参数第 3 个为 `strides` / `anchor_gen` / `strides`（非公开统一契约） |

约束：新增多模型共享的 decode 才可下沉 `postprocess.py`；单模型 decode 留在模型同文件
（`DR-MODEL-03`、`DR-MODEL-08`）。

### 2.4 组件声明属性

#### C-MOD-08 `input_style` 注入契约

| 项 | 内容 |
|---|---|
| 声明 | 类属性 `input_style`: `"single_scale"`（默认）或 `"multi_scale"` |
| 消费 | 装配器读取 `head` 类属性：`multi_scale` → 注入 `in_channels_list`；否则注入 `in_channels`；`SingleStageDetector` 据此记录 `num_feature_levels` 并校验头声明的 `strides` 层数 |
| 已知声明者 | **检测头**：`FCOSHead` / `RetinaNetHead` / `YOLOHead` / `NMSFreeYOLOHead`（YOLOv10）/ `RTDETRHead` / `RTDETRFullHead` / `DINODetrHead` / `DeformableDETRHead`；**分割头**：`UNetDecoder` / `SegFormerHead`/`V2`/`V3` / `UPerNetHead` / `SwinUNetDecoder` / `DeepLabV3PlusHead` / `MaskFormerHead` / `Mask2FormerHead`（`BUG-023` fixed@acdf076） |
| 校验 | 多尺度头必须在类属性声明 `input_style="multi_scale"`；`SingleStageDetector` 构建期调用 `validate_head_strides(strides, num_feature_levels, owner)` 校验头声明 `strides` 与真实特征层数一致，不一致抛 `ConfigError`（禁止多则索引越界、少则静默丢层）；RetinaNet 的 `AnchorGenerator` 另校验一次 |
| 约束 | 新增多尺度头必须声明该属性并声明正确层数的 `strides`；不得在装配器里维护硬编码头名单（`DR-MODEL-04`） |

#### C-MOD-09 `needs_batch` 契约

| 项 | 内容 |
|---|---|
| 声明 | 模型类属性 `needs_batch: bool = False`；当前 `DINODetrDetector` 为 `True` |
| 语义 | 训练/推理 `forward` 需要额外上下文（`Training` 传 `batch=batch`，`inference` 传 `batch={"image": images}`）；训练侧判断必须从**未包装**模型读 `needs_batch`（DDP/compile 包装层不转发类属性） |
| 消费 | `DetectionTask.training_step`（`getattr(_unwrap_model(model), "needs_batch", False)`）、`BasePredictor._forward` |
| 已知偏差 | 无（`BUG-001` fixed@6668fe4：包装层读属性静默取 `False`；`BUG-005` fixed@52a621b：去噪监督语义，见下） |

DINO 训练态去噪契约（`BUG-005` fixed@52a621b，`DR-MODEL-05`）：

- 回归目标恒为**干净 GT** 的归一化 cxcywh；加噪框（`dn_ref_boxes`）只作 query 内容/参考点，
  不是回归目标。
- 负样本分类目标是**背景类**（`num_classes`，与 DETR no-object 一致），不再随机取真实类；
  正/负 token 的回归目标相同。
- decoder 自注意力应用主 query ↔ DN query、DN 组间的**隔离 mask**（组内可见；padding
  token 仅自注意，避免整行 `-inf` 产生 NaN）。
- train 态新增内部输出 `dn_ref_boxes`（加噪参考框）以及既有 `dn_*` 键；**推理态契约不变**
  （eval 无 DN 分支、输出仍为 `{"logits", "boxes"}`）。

#### C-MOD-10 backbone 契约

| 项 | 内容 |
|---|---|
| 必须暴露 | `features_only: bool`；`features_only=True` 时 `out_channels: list[int]`（每个输出层通道）与 `out_strides: list[int] \| None`（每个输出层**真实下采样 stride**，由 dry-run 空间尺寸推导；无可信元数据时为 None）；`num_features: int`（分类特征维度）；`forward(x)->list[Tensor] \| (B, num_features)` |
| 内置基类 | `FeatureBackboneBase(stages, in_channels=3, input_size=32, features_only=False, out_indices=None)`：dry-run 推导 `out_channels` 与 `out_strides`；`out_indices` 越界/为空抛 `ValueError`（禁止静默取模） |
| timm 封装 | `TimmBackbone(name="resnet50", pretrained=False, in_channels=3, features_only=False, out_indices=None, global_pool="avg", drop_rate=0.0)`；`pretrained=True` 在构造期加载 timm 权重；`freeze_backbone()/unfreeze_backbone()` 只切 `requires_grad` |
| 顺序骨干 | `SequentialBackbone(stages, in_channels=3, input_size=32, features_only=False, out_indices=None)`，stage 可为 layer 配置 dict 或 dict 列表；`out_strides` 由各 stage 下采样比例累乘 |
| `out_strides` 消费 | `BUG-011` fixed@f1b3675：YOLOv9 PGI 辅助头从骨干 `out_strides` 读取 `aux_stage_index` 对应层的**真实 stride**（不再按配置 `aux_strides` 猜测），训练入口 `validate_aux_strides` 再校验模型 `aux_strides` 与损失端 `aux_strides` 一致；骨干无可信 stride 元数据时 `aux_strides=None`，两侧都跳过校验（不猜测） |
| 预训练加载 | 组件化训练经 `training.checkpoint.load_backbone(model, path, prefix="backbone.", trusted=False)` 注入；`tools/train.py` 读取 `model.pretrained_backbone` 优先，兼容旧位置 `training.pretrained_backbone`（已进 `TRAINING_KEYS`，schema 给迁移提示，不再误报未知键；`BUG-050` fixed@880426a） |
| 约束 | 组合器自动给非分类模型设 `features_only=True`（配置可显式覆盖）；`out_channels` 顺序必须与 `out_indices`/neck 输入顺序一致（`DR-MODEL-06`）；`out_strides` 与 `out_channels` 同序、长度一致 |

#### C-MOD-11 neck 契约

| 项 | 内容 |
|---|---|
| 签名 | `neck(in_channels: list[int], ...)`，`in_channels` 由装配器注入 |
| 必须暴露 | `out_channels: int \| list[int]`；可选 `num_outs: int`（输出层数） |
| 输入/输出 | `forward(list[Tensor]) -> list[Tensor]`，长度通常等于 `num_outs` |
| 内置 | `FPN(in_channels, out_channels=256, num_outs=None)`；`PANet` 同签名；`PixelDecoder(in_channels, d_model=256)`（输出单层 `out_channels=d_model`） |
| 装配约定 | 有 neck 时 `head` 输入通道取 neck：`int` → 所有尺度同通道；`list` → `in_channels_list`；无 neck 时取 `backbone.out_channels` |
| 约束 | `PANet` 自底向上按相邻特征**实际尺寸**自适应（`BUG-022` fixed@660de55）：1:1（同 stride）直接相加、2:1 用 stride-2 卷积、其它比例最近邻插值，可与非相邻同 stride 骨干（如 Swin）组合；同 stride 组合下对应 `downsample_convs` 不被使用（DDP `find_unused_parameters=false` 会报未使用参数，需开 true 或忽略该分支，`TD-041`）；历史 PANet 数值不同 |

#### C-MOD-12 head 参数契约

| 项 | 内容 |
|---|---|
| 通用 | 构造必须接受上游注入的通道参数，且暴露 `num_classes`（装配器回填 `model.num_classes`） |
| 单尺度头 | 接受 `in_channels: int`；分类头吃 `(B, in_channels)` |
| 多尺度头 | 类属性 `input_style="multi_scale"`，接受 `in_channels_list: list[int]` |
| 检测头额外参数 | `strides`（FCOS/YOLO 系）、`num_anchors`（RetinaNet）、`num_queries`/`num_decoder_layers`（DETR 系）由各构造签名定义；FCOS 头 `strides` 默认 `(8,16,32,64,128)`，YOLO 头默认 `(8,16,32)` |
| 分类头 kwargs | `ClsHead` / `MultiLabelHead` 接受并忽略 `labels=`；margin 头（ArcFace/CosFace/SphereFace/AdaFace/CurricularFace）必须收到 `labels` 才施加 margin |
| 约束 | 装配器只按 `input_style` 注入通道，不硬编码头名单；新增头必须自带 `num_classes`（`DR-MODEL-04`、`DR-MODEL-10`） |

### 2.5 损失契约

#### C-MOD-13 `BaseLoss` / `LossComposer` / `compute_loss`

| 对象 | 签名 | 返回 |
|---|---|---|
| `BaseLoss` | `__init__(weight: float = 1.0)`；`forward(preds, targets, **kwargs)` | 标量 `Tensor`，或 `dict`（`{"loss": total, "<分项>_loss": sub, ...}`，检测损失走 dict） |
| `LossComposer` | `__init__(losses: list[BaseLoss])`；`forward(preds, targets, **kwargs)` | `dict`：`loss` 为按各 `weight` 加权和；子损失键为 `f"{loss.name}_loss"` 或类名小写 + `_loss` |
| `compute_loss(loss_module, *args, **kwargs)` | 统一解析 | `(total_loss, extras)`；`extras` 为除 `loss` 外的分项 |
| `build_loss(cfg)` / `build_losses(cfg)` | 实例 / 字符串 / dict / list | 单损失或 `LossComposer`（list 仅一个元素时直接返回该损失） |

模块级规则：

- `BaseLoss.forward` 返回**类型随损失而异**（张量或 dict），调用方必须用 `compute_loss`
  解析，不得直接假设返回张量。
- 归一化语义由各损失自定义，但 DETR 系统一口径为「**逐图独立归一化后对 batch 取均值**」
  （`BaseLoss` 的 `_batch_mean`，`BUG-015` fixed@cf23da2）：DETR / DINO / YOLOv10 / CenterNet /
  MaskFormer 的 `bs=1` 与 `bs=2` 平均 loss 量级一致，loss 不再随 batch_size 线性放大；
  FCOS 为 cls 按 `(图,层)` 项均值、reg/center 按正样本数均值；YOLO 系按任务对齐权重归一化。
- CenterNet 热图损失按官方公式（`BUG-019` fixed@cf23da2）：负样本 focal 权重 `(1-hm)^4`、
  按 `num_pos` 归一化（`sum/num_pos`）；无正样本时 loss=0 但保持计算图连通（避免 DDP
  未使用参数），历史 CenterNet 训练曲线不可比。
- `LossComposer` 中每个子损失的 `weight` 会乘到其 `loss` 与分项；组合器自身 `weight`
  不重复生效。
- 检测损失消费 `batch` 与 `image_hw`（`DetectionTask` 传 `image_hw=(H,W)`），丢框/空 GT
  是合法输入（负样本）。

### 2.6 组合器与检测器装配

#### C-MOD-14 `SingleStageDetector` 装配契约

| 项 | 内容 |
|---|---|
| 构造 | `(backbone: dict, head: dict, neck: dict \| None = None, out_indices: list \| None = None)` |
| 装配顺序 | backbone（`features_only=True` 自动注入）→ neck（`in_channels=backbone.out_channels`）→ head（按 `input_style` 注入 `in_channels` 或 `in_channels_list`） |
| 派生属性 | `self.backbone` / `self.neck` / `self.head` / `self.in_channels` / `self.num_classes`（取 `head.num_classes`） |
| 方法 | `extract_features(x)`；`forward(x)->self.head(self.extract_features(x))`；`decode(...)` 抽象（子类实现，`NotImplementedError`） |
| 约束 | 组件一律经 `BACKBONES`/`NECKS`/`HEADS` 注册表构建（`DR-MODEL-08`）；不得绕过配置直接构造组件；构建期 `validate_head_strides` 校验头 `strides` 与特征层数一致（`BUG-023` fixed@acdf076，不一致抛 `ConfigError`） |

#### C-MOD-15 具体检测器与 decode 绑定

| 注册名 | 类 | decode 实现 | 附加装配 |
|---|---|---|---|
| `fcos` | `FCOSDetector` | `fcos_decode(..., self.strides)` | `strides` 取 head |
| `retinanet` | `RetinaNetDetector` | `retinanet_decode(..., self.anchor_gen)` | 构造期校验 `head.num_anchors == anchor_gen.num_anchors`；`AnchorGenerator` 校验 `strides` 与特征层数一致 |
| `yolo` | `YOLODetector` | `yolo_decode(..., self.strides)` | `strides` 取 head |
| `yolo_v9` | `YOLOv9Detector` | `yolo_decode` | PGI 辅助头按骨干 `out_strides` 的**真实 stride** 构建/校验（`BUG-011` fixed@f1b3675）：模型暴露只读 `aux_strides`，训练入口 `validate_aux_strides` 校验其与损失端 `aux_strides` 一致（不一致抛 `ConfigError`）；官方配置 aux 头 stride=8、`loss.aux_strides: [8]` |
| `yolo_v10` | `NMSFreeYOLODetector` | 自带免 NMS 解码 | 跨层 top-k |
| `centernet` | `CenterNetDetector` | 自带热图峰值解码 | — |
| `detr` / `dino` / `rtdetr` / `rtdetr_full` / `deformable_detr` | 对应 `*Detector` | `detr_decode` | `dino` 的 `needs_batch=True` |

检测器注册键 + snake_case 双注册由 `02-registry.md` 统一说明；FCOS assigner 的 `scales`
为**边长**语义（`scales[lvl] <= max(gw,gh) < scales[lvl+1]`，与官方 `scale_ranges` 等价；
`BUG-006` fixed@54bf320），`min_pos` 回退为全局、框内、不覆盖其它 GT；配置数值不变但
层级分配/正样本数/loss 改变，历史 FCOS 结果不可比。

#### C-MOD-16 `LinearClassifier`

| 项 | 内容 |
|---|---|
| 构造 | `(backbone: dict, head: dict \| None = None, num_classes: int \| None = None)` |
| 行为 | `head is None` 时必须给 `num_classes`（否则 `ValueError`），自动构建 `cls_head`；`head` 缺 `in_channels`/`num_classes` 时由组合器补 |
| 前向 | `forward(x, **kwargs) -> (B, num_classes)`，**`**kwargs` 透传给 head**（`labels=` 因此可达 margin 头） |
| 约束 | 任务侧必须传 `labels`（`ClassificationTask.training_step` 已传）；`ClsHead` 等普通头接受并忽略该参数 |
| 历史 | v1.1.1 前 `LinearClassifier` 丢弃 `**kwargs`，margin 头（ArcFace / CosFace / SphereFace / AdaFace / CurricularFace）静默退化为 NormFace（ADR-0009） |

#### C-MOD-17 `MultiTaskClassifier`

| 项 | 内容 |
|---|---|
| 构造 | `(backbone: dict, heads: dict[str, dict], **kwargs)`；`heads` 非空，每个头必须自带 `num_classes`，任务名不得含 `.`，缺失/非法 → `ConfigError` |
| 只读属性 | `task_names: tuple[str, ...]`（插入序）；`num_classes: dict[str, int]`（**property**，不得写成实例属性） |
| 能力声明 | `supported_tasks = ("multi_task_classification",)`（类属性） |
| 前向 | `forward(x, task: Sequence[str] \| None = None, **kwargs) -> dict[str, Tensor]`；`task=None` 跑全部头（整批），给定则按样本路由、未出现任务不出现在返回 dict |
| 异常 | `task` 长度 ≠ batch、含未注册任务名 → `ValueError` |
| 约束 | P3 不向各头透传 `labels`，路由式训练下 margin 头**不在支持范围**（不会报错，但 margin 静默失效）；DDP/`torch.compile` 包装下任务侧先 `_unwrap_model` 再读 `task_names`/`num_classes`（与 `BUG-001` 同机制，已生效） |

#### C-MOD-18 `SegmentationModel`

| 项 | 内容 |
|---|---|
| 构造 | `(backbone: dict, head: dict, neck: dict \| None = None, out_indices=None, num_classes=None, upsample=True)` |
| 前向 | 多尺度头吃特征列表；单尺度头吃最后一层；输出 logits `(B,C,H,W)`（`upsample=True` 时双线性插值回输入尺寸）；head 返回 dict 时**原样透传**（MaskFormer/Mask2Former full 模式） |
| 解码 | `decode(preds, image_hw, **kwargs)` 委托给 head；head 无 `decode` → `NotImplementedError` |
| 已知偏差 | 无（`BUG-027` fixed@4b9822a：`semantic_logits` 统一为概率图，见 `C-MOD-22`；`BUG-044` fixed@b5427bf：`full` 模式输出经推理链路由 `SegmentationPredictor` 按 dict 分派解码，见 `07-inference.md`）；Mask2Former 多尺度融合与全背景 NaN 回退见 `C-MOD-21` |

#### C-MOD-19 测试模型与生产边界

- **正式库不保留测试模型或 Toy 注册**：`dvisionix.models.toy` 模块、`MODELS` 的
  `SimpleCNN`/`simple_cnn`、`SimpleSegmentationModel`/`simple_segmentation`、
  `GridDetectionModel`/`grid_detection` 与 `HEADS` 的 `DetHead`/`det_head` 已退出，
  `dvisionix.models` 不再公开导出，也不提供旧注册/权重兼容层。
- **测试专用模型只在测试夹具**：定义在 `tests/fixtures/isolated_models.py`，使用
  `isolated_*` 独立注册键，由测试作用域临时注册并在结束/失败/子进程路径清理；
  `tests/` 不进入 wheel/sdist，夹具不进入生产注册表/官方配置/发行物；测试不得 import
  `dvisionix.models.toy` 或将夹具当作生产模型（`DR-MODEL-09`）。
- **正式能力保留**：生产路径使用 `LinearClassifier` / `SegmentationModel` /
  `YOLODetector` / `FCOSDetector` 等；默认/演示配置使用内置 MobileNetV3 / MiT /
  `sequential_backbone`+`PANet`+YOLO（检测显式 `yolo_detection`）。`GridAssigner`/
  `GridDetectionLoss`（`LOSSES["GridDetectionLoss"]`/`["grid_detection"]`）与 FCOS
  （`fcos_detection`）继续保留；裸 `DetectionTask(loss=None)` 默认损失仍为
  `GridDetectionLoss`。
- **测试锁定**：`tests/test_models/test_isolated_fixtures.py`、
  `tests/test_models/test_isolated_fixture_ownership.py`、
  `tests/test_config/test_production_configs.py`、
  `tests/test_registry/test_registry.py::test_removed_toy_exports_and_registrations`
  与 `tests/test_packaging.py::test_distributions_contain_no_retired_toy_module` 共同覆盖
  隔离/清理、六配置、负向退出与不打包；无独立 AST 机器门禁，仍靠测试与评审。

### 2.7 构建入口与顶层导出

#### C-MOD-20 `build_model` / `build_neck` / `build_head` 与 `__all__`

| 项 | 内容 |
|---|---|
| 签名 | `build_model(cfg: dict)` / `build_neck(cfg)` / `build_head(cfg)`，分别委托 `MODELS` / `NECKS` / `HEADS` 注册表 |
| 返回 | 组件实例；配置非法由注册表/构造器抛 `KeyError`/`ValueError`（领域异常化见 `BUG-053`） |
| 顶层导出 | `dvisionix.models` 顶层导出公共模型 / backbone / head 类，并导出 `MODELS`/`NECKS`/`HEADS`/`LAYERS` 注册表（完整清单以 inventory 为准） |
| 已知缺口 | ① `__all__` 中 `RTDETRHead` **重复出现两次**；② `detectors.__all__` 的 `bbox2delta` / `delta2bbox` 未在 `dvisionix.models` 顶层导出，只能从 `dvisionix.models.detectors` 取；③ 其余 `__all__` 与子包导出核对一致；④ P2 新增的 `normalize_semantic_probs` / `maskformer_semantic_probs` 仅在 `models/postprocess.py` 公开（未进 `models` 顶层 `__all__`） |

### 2.8 组件数值语义契约（v2.1 修复批次）

以下组件的**数值/输入契约**随 P1 修复批次变更（已随 v2.0.2 发布）；实现与回归测试见 `BUG` 记录，
历史权重/曲线按行为变更说明视为不可比。新增组件实现同类语义时必须遵守对应条目。

#### C-MOD-21 组件数值语义（可变形注意力 / GRN / Swin / CircleLoss / ViT / AdaFace / Mask2Former）

| 组件 | 现行数值契约 | 行为变更 | 证据 |
|---|---|---|---|
| `MultiScaleDeformableAttention(V2)` | 注意力权重在 `(level, point)` **联合维 `L*P` 上做一次 softmax**，每个 query/head 权重总和为 1；V1/V2 共用同一归一化 | 旧实现 `softmax(dim=level).softmax(dim=point)` 使权重总和不为 1，注意力输出数值改变；参数形状不变（`BUG-016` fixed@3ce07ad） | `dvisionix/models/layers/deformable_attention.py:53-64,79,141` |
| `GRN` | 官方公式 `out = x + gamma * (x * Nx) + beta`（`gamma`/`beta` per-channel 零初始化 ⇒ 初始恒等）；支持 `(B,...,C)` token/channels_last 与 `channels_first` 布局 | 旧实现缺 identity 项、`beta` 乘性、零初始化时支路恒 0；ConvNeXtV2 训练轨迹改变（`BUG-017` fixed@6b8d8cf） | `dvisionix/models/layers/grn.py:14-54` |
| `Swin` / `SwinV2` 窗口注意力 | `shift>0` 时使用官方 region attention mask（`bool` 掩码，True=禁止 attend，内部等价 `-inf`；每行至少一个可见位置）+ 相对位置偏置（RPB）；窗口边长自适应；shift 合法性/窗口整除校验抛 `ValueError` | 旧 lite 近似（无 mask、无 RPB）移除；新增 RPB 参数使旧 checkpoint 不兼容（需重训/迁移），与官方 Swin 语义对齐（`BUG-018` fixed@2c341f6） | `dvisionix/models/layers/window_attention.py:33-230`；`backbones/swin.py:92-116`；`backbones/swinv2.py` |
| `CircleLoss` | 输入契约：`logits` 必须是**余弦相似度**（`\|cos\|<=1`）或显式 `scale=<head.s>`（把 `s*cos` 还原为 cos）；`alpha` 由 detach 后的 cos 计算（常数无梯度）；正类从负类 `logsumexp` 中移除；`scale` 必须正数、`num_classes>=2`，否则 `ValueError` | 旧 `max(\|logits\|)` 启发式缩放移除；非 cos 输入且无 scale 抛 `ValueError`；历史度量学习调用方式/结果不可比（`BUG-020` fixed@a49e84b） | `dvisionix/models/losses/classification.py:109-190` |
| `ViTBackbone` | 支持任意非方形输入：patch 网格由实际 `(H//p, W//p)` 推导；H/W 不能被 `patch_size` 整除 → `ConfigError`（提示 pad 到整数倍）；方形输入行为不变 | 旧 `int(sqrt(N))` 推网格会 reshape 崩溃或静默按错误 h/w 重排 token（`BUG-021` fixed@5e58df5） | `dvisionix/models/backbones/vit.py:20-30,86-130` |
| `PANet` | 自底向上按相邻特征**实际尺寸**融合：1:1 直接相加、2:1 用 stride-2 卷积、其它比例最近邻插值；同 stride 组合下对应 `downsample_convs` 不使用 | 旧实现无条件 stride-2 下采样，相邻同 stride 时崩溃；数值改变（`BUG-022` fixed@660de55） | `dvisionix/models/necks/panet.py:24-33,105-144` |
| `Mask2FormerHead` | 使用**全部 PixelDecoder 层**：多尺度 memory 拼接进 mask 交叉注意力、逐层预测 mask 后上采样到最细层求均值；输出分辨率契约不变（最细层）；全背景 query 的 `attn_mask` 整行回退为全 0（该层退化为无 mask 注意力），不再产生 NaN；部分前景 query 行为不变 | 其余 fpn 层不再是死参数、DDP 可默认 `find_unused_parameters=false`；CPU forward+backward 有性能代价（`TD-037`）；历史精度/轨迹不可比（`BUG-024` fixed@fd73b81、`BUG-026` fixed@560a566） | `dvisionix/models/heads/segmentation/mask2former.py:77-230`；`necks/pixel_decoder.py:32-40` |
| `AdaFaceHead` | batch `N>=2` 用官方无偏 std 计算自适应 margin；`N<2`（末尾 batch/小数据集）按 `std=0` 回退（margin 退化为常数 `0.5m`），不再 NaN，反向无 NaN | 旧实现在 `batch=1` 产生 NaN margin → 训练崩溃/权重污染（`BUG-025` fixed@117d535） | `dvisionix/models/heads/classification/adaface.py:20-56` |

#### C-MOD-22 P2 语义与检测损失已知缺口（MaskFormer 概率图 / YOLOv10 空 GT / DINO topk / ATSS / FocalLoss / YOLOv9 aux）

| 项 | 现行契约 / 已知缺口 | 关联 |
|---|---|---|
| `semantic_logits` 语义（`BUG-027` fixed@4b9822a） | MaskFormer / Mask2Former `semantic_logits`（full 模式 dict 键与语义直出张量）统一为**归一化概率图**：值域 `[0,1]`、每像素类别和为 1；公式 `sum_q softmax(pred_logits)[:C]_q * sigmoid(pred_masks[q])` 后按像素类别归一化（`normalize_semantic_probs`）。`pred_logits` / `pred_masks` 仍为 logits。`maskformer_decode` / `panoptic_decode` / 推理缺失回退共用 `maskformer_semantic_probs`。full 模式 `return_probs` 直接使用/归一化该概率图（不再对其做 softmax）。**行为变更**：MaskFormer 两种模式 semantic 输出改变、Mask2Former 由未归一化分数改为归一分（mask argmax 不变）、full 模式 `return_probs` 数值改变 → 历史 MaskFormer 语义训练/结果不可比；ARGMAX 类别图语义不变。证据：`models/postprocess.py:68-148`、`heads/segmentation/maskformer.py:81-95`、`mask2former.py:106-120`、`inference/predictors.py:733-748`、`training/tasks/maskformer.py:22-23` | `C-MOD-18`、`C-INF-08`、`DR-MODEL-05` |
| YOLOv10 空 GT（`BUG-058` open） | `OneToOneYOLOLoss` 当前跳过空 GT 图像（负样本不参与损失/无梯度；整批空 GT 时 backward 会崩），与「空标注是合法负样本」冲突；待修（P1，暂缓） | `DR-DATA-09`、`C-MOD-15` |
| YOLOv9 默认 `aux_strides`（`BUG-060` open） | `YOLOv9Loss` 默认 `aux_strides=(4, 8)`，单层 PGI 辅助头（真实 stride=8）装配时会因默认值不一致触发/混淆校验；待修（P1，暂缓） | `C-MOD-15`、`DR-MODEL-06` |
| DINO `topk` 未限幅（`BUG-066` open） | `DINODetrHead` 未把 `topk` 限制到 `num_queries`；`num_queries < topk` 时 `QuerySelection` 前向维度崩；待修（P2） | `C-MOD-12`、`C-MOD-21` |
| ATSS 单候选 `std()`（`BUG-067` open） | `ATSSAssigner` 对候选 IoU 用 `mean()+std()`，单候选时 `std()` 为 NaN（无偏方差）→ 阈值 NaN；待修（P2） | `C-MOD-13` |
| FocalLoss `alpha`（`BUG-068` open） | `FocalLoss.alpha` 仅接受 `Tensor`（标量 float 会报错/不可用）；待修（P2） | `C-MOD-13` |

### 2.9 S1-M 试验性模型规格、受控组合与固定共享双塔

#### C-MOD-23 `dvisionix.models.spec` / 受控 `LAYERS` 组合 / `chain_model` / `shared_tower_model`

> 稳定性：**experimental**（S1-M 公共差异；接口/字段可在 S1 后续阶段调整）。旧模型、旧装配器、官方配置、checkpoint/导出与训练核心契约不变。决策见 [ADR-0017](../decisions/0017-s1m-model-spec-composition.md)，注册角色守卫见 `C-REG-07`，规则见 `DR-MODEL-14`。

| 项 | 现行契约 |
|---|---|
| 规格 API | `dvisionix.models.spec` 提供 `TensorSpec`、`FeatureSpec`、`PortSpec`、`ModuleSpec`、`describe_module(module)`、`check_connection(source, target, *, source_path, target_path)`（`ConnectionResult`）。组件可选实现 `module_spec()`、`derive_output_specs(inputs)`；旧属性 `out_channels`/`out_strides`/`num_features`/`out_indices`/`features_only`/`input_style`/`needs_batch`/`supported_tasks` 按已声明值精确映射。既有 `FPN`/`PANet` 亦提供可选钩子（neck 输入通道/层级、输出统一通道与由输入步幅推导的步幅；不改旧 forward/装配），受控链可验证骨干→颈→头。 |
| 四态与未知 | `compatible` / `adapter_required` / `incompatible` / `unverified`。未声明值（`None`/`"unknown"`）不得判为 `compatible`；显式通配符 `"*"` 才表示接受任意值。结果含 source/target path、reason、actual/expected、hint；`adapter_required` 不自动插适配器。显式 `module_spec` 与旧属性冲突抛 `ConfigError` 并定位字段（如 channels/stride/features_only）。 |
| 连接拒绝 | 同层数步幅不一致、Token 来源缺 grid/prefix/order（不做 `sqrt(N)` 猜测）、`probability` 连 `raw_score`、语义/值域/归一化不一致、dtype/axes/形状冲突均有定位结果；通道不一致为 `adapter_required`，步幅/语义/值语义冲突为 `incompatible`，缺声明为 `unverified`。 |
| 受控角色 | 复用 `LAYERS`/`MODELS`，不新增注册表；`Registry(name, *, role=None)` / `register(..., role=None)` 仅在 `controlled_build` 上下文（新链/双塔/新组合构造）核对向下构建与构造递归。阶段 role 词表：`backbone`/`neck`/`head`/`operator`/`block`/`layer`/`adapter`；role 必须匹配注册条目（如 `conv2d`=operator、`sequential`=block、`global_avg_pool`=adapter、`sequential_backbone`=backbone）。旧路径不进入守卫。 |
| `LAYERS` 新增键 | 原生：`conv2d`/`linear`/`batch_norm2d`/`relu`/`gelu`/`flatten`；组合：`identity`/`sequential`/`repeat`/`residual`/`parallel`/`select`/`add`/`concat`；适配器：`select_level`/`token_to_feature_map`/`global_avg_pool`/`linear_projection`/`l2_normalize`。均按 `DR-MODEL-10` 同时注册类名与 snake_case 键，不新增冲突短名；`LAYERS` 既有键不变。 |
| `chain_model` | 配置 `model.type: chain_model` + 非空 `model.stages`（每阶段必须 `role/type`；嵌套组合节点 role 可省略）。只做顺序连接；每段输入连接必须 `compatible`，否则 `ConfigError` 含阶段路径/状态/actual/expected/hint。首阶段输入通道/维度必须显式声明；仅当唯一上游输出给出明确通道时，后续阶段才自动注入 `in_channels`/`in_channels_list`/`in_features` 并在 `ChainModel.spec_provenance` 记录来源；组合内部不注入。终止阶段可无输出声明；中间阶段无输出声明拒绝。 |
| `shared_tower_model` | 配置 `model.type: shared_tower_model` + 必填 `encoder`，可选 `stages`、`inputs`（默认 `["query","reference"]`；若给出必须恰为两个唯一非空名称）。两个输入使用同一 encoder 实例与同一共享 stages 实例；输出按输入名返回映射；缺必需输入抛 `ValueError`；编码器/共享层按 `compatible` 检查；共享阶段可省略可由唯一上游确定的输入通道/维度。模型 `supported_tasks=()`、`task_type=None`，不提供 `predict`/`export`，不声明任务/训练/导出能力。 |
| 组合严格性 | `repeat` 默认每份参数独立（配置逐份构建/模块实例深拷贝）；`select(key)` 仅映射/有序集合，不猜键；`add` 要求相同语义/通道/来源/步幅/元数据且前向拒绝任何广播形状（如 batch/channel/spatial 1 维）；`concat(dim)` 要求非拼接轴一致、语义/来源/空间/顺序/前缀/归一化/值语义与步幅一致，不做自动 reshape/广播；`residual` 要求分支输出与输入形状完全一致并拒绝广播；`parallel` 返回有序分支列表；`token_to_feature_map` 显式 grid/prefix/order 并校验 token 数（不按 sqrt 猜）；`select_level` 按显式 index，越界/多级静默丢层均拒绝；`l2_normalize` 显式声明 normalization='l2'。 |
| 配置校验 | `Config.validate_schema` 仅对 `chain_model`/`shared_tower_model` 与新组合节点递归：未知键（含嵌套）、缺 role/type/encoder/必填参数、非法 role 与 role/注册条目不匹配、向上构建（如 block 内放 adapter）、非法 `stages`/`inputs`/`add`/`concat`/`select`/Token 参数、配置环均抛 `ConfigError` 并带路径；旧模型/官方配置走原分支、零告警行为不变。`inputs` 省略按默认合法；`stages` 省略/`null` 对双塔表示仅 encoder。 |
| 交付与隔离 | 可运行小合成配置样例：`tests/fixtures/s1_m/component_demo.yaml`、`chain_demo.yaml`、`shared_tower_demo.yaml`，由 `tests/test_models/test_s1_chain_shared.py` 加载、`validate_schema` 并真实前向。它们无任务能力，**不放入** `configs/**` 可训练自动发现范围；既有默认/官方配置文件未修改。 |
| 旧路径保护 | 旧 `Registry` 调用/异常/选择器/构造错误不包装；旧 `MODELS.build`/`build_model`/FCOS/YOLO/head stride、`BUG-060` 语义、旧默认/官方配置、checkpoint 与导出路径不变；旧模型 forward 不创建 `FeatureSpec`/`ModuleSpec` 或执行新守卫。 |
| 证据 | `tests/test_models/test_spec.py`、`tests/test_models/test_s1_composer.py`、`tests/test_models/test_s1_chain_shared.py`、`tests/test_config/test_s1_schema.py`、`tests/test_registry/test_s1_role_registry.py`、`tests/test_architecture/test_s1_layering_coverage.py`；`docs/architecture/layers.yaml` 将 `dvisionix.models.composer` 记为 level 0、`dvisionix.models.spec` 记为 level 3（无新增例外；扫描文件 195→197）；仓外证据 `delivery-evidence/S1/M/implementation/`。 |
| 已知边界 | 不做通用 DAG/命名图/拓扑排序/多实例调用表；不提供训练、预测、导出或检索声明；旧 neck 等无步幅声明时严格连接会得到 `unverified`（需显式声明/适配，本轮不改旧组件）；新增 `MODELS`/`LAYERS` 键与公开导出以运行时 inventory 为准；上层 S1-D/T/R、真实数据、C++ Runtime 与发布不在本契约内。 |

## 3. 模块级规则

| 规则 | 说明 | 关联 DR |
|---|---|---|
| 分层依赖 | `layers`/`postprocess` ← `backbones`/`necks`/`heads`/`losses` ← 组合器；兄弟组件包不互相 import | `DR-MODEL-01` |
| 新组件成套交付 | 注册 + 可运行配置 + 测试 + 契约 + 状态一起提交 | `DR-MODEL-02` |
| decode 统一 | 两位置参数 + 三关键字 + 检测三元组像素 xyxy；消费端不得传旧式参数 | `DR-MODEL-03`、`DR-BOX-04` |
| input_style | 多头按类属性自声明，装配器只认属性不认名单 | `DR-MODEL-04` |
| needs_batch | 需要 batch 的模型自声明，训练/推理两侧统一 `batch=` 传参 | `DR-MODEL-05` |
| backbone 通道 | `out_channels`/`out_strides` 顺序 = 输出顺序；`num_features` = 分类维度 | `DR-MODEL-06` |
| 组件数值语义 | v2.1 批次对齐官方语义：可变形注意力联合 softmax、GRN identity、Swin mask/RPB、CircleLoss 余弦输入、ViT 非方形、PANet 同 stride、Mask2Former 全层/NaN 回退、AdaFace batch=1 → 见 `C-MOD-21`；MaskFormer/Mask2Former 语义概率图与 P2 损失已知缺口 → 见 `C-MOD-22` | `BUG-016`~`BUG-027`、`BUG-058`/`060`/`066`/`067`/`068` |
| forward 纯净 | 只返回原始预测，不做后处理 | `DR-MODEL-07` |
| 组合器构建 | 一律经 Registry，组合器每类一文件 | `DR-MODEL-08` |
| 测试模型隔离 | 测试专用模型只在 `tests/fixtures/` 构建，独立注册/清理、不进生产注册/配置/发行物；正式共享损失/FCOS 保留 | `DR-MODEL-09` |
| 注册命名 | 类名 + snake_case 双键、重复注册报错、选择器优先级 | `DR-MODEL-10` |
| 能力声明 | `supported_tasks` 优先于 `task_type`，类属性不被实例覆盖 | `DR-MODEL-11` |
| 惰性导入 | 组件注册由子包导入触发；新增文件必须挂到可导入链上 | `DR-MODEL-12` |
| decode 索引 | 展平索引 `idx = loc * C + cls`，类别 `% C`、位置 `// C`（历史缺陷已修，勿回退） | `DR-MODEL-13` |
| S1-M 规格/受控组合 | 新链/双塔/组合使用 `spec` 四态与显式适配器；仅受控构建链核对 role/递归；旧属性精确映射、未知不猜；`chain_model` 顺序连接、`shared_tower_model` 固定双输入共享；Add/Concat 拒绝广播/来源冲突；不建 DAG | `DR-MODEL-14`、`C-REG-07`、`ADR-0017` |

## 4. 错误、降级与可选依赖

- 构造期参数/取值错误抛 `ValueError` / `TypeError`（如非法 `task_type`、`out_indices`
  越界、空 stages、FPN 非 list 输入）；组合器装配冲突（如 head 通道数不匹配）多数由
  下游 `nn.Module` 抛 `RuntimeError`，无统一领域异常。
- 领域异常使用不足：模型层基本不抛 `dvisionix.errors.*`（`ConfigError` 例外：ViT 不可整除网格、`input_style`/`strides` 校验、YOLOv9 aux stride 不一致等）；`registry`/导出已接入 `RegistryError`/`ExportError`（`BUG-053` fixed@b3264c2），模型层其余裸异常未迁移。
- 可选依赖：`timm` 缺失时 `TimmBackbone`/`TimmClassifier`/`create_timm_layer` 惰性导入并
  抛带安装提示的错误；`torchvision` 非必需（`postprocess` 纯 PyTorch）；`onnx` 只在导出层
  （见 `08-export.md`）。
- 降级行为：`torch.compile` 由 Trainer 包装层处理（失败降级并告警），不属于模型契约；
  DDP 包装不改变模型语义，但**不转发**自定义方法/类属性——消费端须先剥包装（`BUG-001`
  fixed@6668fe4，`DR-MODEL-03/05`）。
- 已修复（v2.0.2 P0 批次，`ADR-0012`）：`BUG-001`（DDP decode/needs_batch）、`BUG-005`
  （DINO 去噪目标/mask）、`BUG-006`（FCOS `scales` 边长语义）不再列为待修。
- 已修复（v2.0.2/v2.1 P1 批次，`ADR-0013`）：`BUG-011`（YOLOv9 PGI aux stride）、`BUG-015`/
  `BUG-019`（DETR 系 loss 按 batch 归一化 / CenterNet 官方公式）、`BUG-016`~`BUG-018`
  （可变形注意力 / GRN / Swin）、`BUG-020`~`BUG-026`（CircleLoss / ViT / PANet / 多尺度头 /
  Mask2Former / AdaFace）、`BUG-044`（full 模式推理经 predictor 解码）不再列为待修，
  现行数值语义见 `C-MOD-21`。
- 已修复（v2.1 P2 批次，已随 v2.0.3 本地发布）：`BUG-027`（MaskFormer/Mask2Former `semantic_logits` 统一概率图；`C-MOD-22`）、`BUG-050`（`training.pretrained_backbone` 兼容迁移/`checkpoint.*` 接线，入口侧）、`BUG-053`（registry/导出异常族接入）不再列为待修。
- 已知缺口（本文件相关，仍 open，P1/P2 暂缓）：`BUG-058`（YOLOv10 空 GT）、`BUG-060`（YOLOv9 默认 `aux_strides`）、`BUG-066`（DINO `topk` 未限幅）、`BUG-067`（ATSS 单候选 `std()` NaN）、`BUG-068`（FocalLoss `alpha` 仅 Tensor）——详见 `C-MOD-22` 与 `docs/todo/bugs.md` §5。

## 5. 兼容性

- `decode()` 签名变更属**破坏性变更**：新增必需参数必须给默认值，并由
  `tests/test_model_contracts.py` 参数化门禁守护（新增检测器签名不兼容会立刻失败）。
- v1.1.1：`LinearClassifier` 开始透传 `**kwargs`、margin 头 `labels` 生效（改变训练结果，
  ADR-0009）；`use_giou` 已在 2.0.1 彻底移除，配置里再写会 `TypeError`，迁移见 CHANGELOG。
- v1.1.1：`fcos/yolo/retinanet` 展平索引修复会改变检测指标数值，历史指标不可直接比较
  （ADR-0009）。
- v2.0.2 正确性批次（`ADR-0012`）：DINO 训练态去噪目标/mask 与新增内部输出 `dn_ref_boxes`
  会改变训练轨迹（推理不变）；FCOS `scales` 改为边长语义会改变层级分配与指标——历史
  DINO/FCOS 结果不可比。
- v2.1 P2 批次（已随 v2.0.3 本地发布）：MaskFormer/Mask2Former `semantic_logits` 统一为概率图（`BUG-027` fixed@4b9822a）——MaskFormer 两种模式语义输出改变、Mask2Former 由未归一化分数改为归一化概率（mask argmax 不变）、full 模式 `return_probs` 数值改变；历史 MaskFormer 语义训练/结果不可比，下游若把 `semantic_logits` 当 logits 做 `softmax`/sigmoid 需改为直接使用（或 `normalize_semantic_probs` 幂等处理）。`CHANGELOG`/ADR 已补写。
- 模块重构须保持 `from dvisionix.models import <name>` 可用；顶层 `__all__` 新增名字不算
  破坏性变更，删除/改名必须走 ADR + CHANGELOG（同步规则见 `AGENTS.md` §4.3）。
- S1-M（实验性，已随 v2.0.3 本地发布）：新增 `spec` API、受控组合、`chain_model`/`shared_tower_model` 与 `LAYERS`/`MODELS` 注册键；旧组件/旧配置/旧 checkpoint/导出语义不变，旧装配器不进入 role/递归守卫。新增模型不声明任务/预测/导出能力；`DR-MODEL-02` 的“可运行配置”由 `tests/fixtures/s1_m/` 专属测试承担，不进入官方训练配置自动发现。

## 6. 与 inventory 的一致性

- 本契约覆盖的注册表：`MODELS` / `BACKBONES` / `NECKS` / `HEADS` / `LOSSES`（数量以运行时
  `Registry.keys()` 为准，见 `docs/todo/status.md`；`contracts/_inventory.md`（自动生成）逐项核对——**inventory→契约覆盖检查未机器实现**，见 `BUG-075` open）。
- 公开导出：`dvisionix.models.__all__` 已知两处缺口（`RTDETRHead` 重复、
  `detectors.bbox2delta/delta2bbox` 未顶层导出），已登记待修（TD）。
- 未覆盖条目：layers（`LAYERS` 注册表）由 inventory 列名，本文件只规定其装配与
  `build_layer` 用法；timm 工厂名随 timm 版本变化，不做稳定性承诺。


## S1-R 追加（`embedding_model`）

- `EmbeddingModel` / `embedding_model` 的公开组合/向量头隔离/构造期头维度校验/无 head 向量模型与权重 provenance 见 `10-retrieval.md` `C-RET-01`；旧模型注册/构造/导出语义不变。
