# 模型库与组件选型（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: 任一注册表新增/删除/改名组件、组件能力或已知缺陷变化、`input_style`/`needs_batch`/`out_channels` 契约变化时（改 `dvisionix/models/**`、`dvisionix/data/{datasets,transforms}`、`dvisionix/metrics/`、`dvisionix/training/**` 必须同步本页；全量清单由 `contracts/_inventory.md` 重新生成）
> 相关: [contracts/04-models.md](../contracts/04-models.md)、[contracts/02-registry.md](../contracts/02-registry.md)、[architecture/01-module-map.md](../architecture/01-module-map.md)、[domain/model-dev-rules.md](../domain/model-dev-rules.md)、BUG-018、BUG-021、BUG-022、BUG-023、BUG-024、LIM-001、LIM-003、LIM-008、LIM-012、`contracts/_inventory.md`（自动生成：`tools/gen_docs_inventory.py`）、[todo/status.md](../todo/status.md)

本页是「有哪些组件、怎么选、哪些只是 lite/未验证」的选型地图。**全量注册键与公开导出清单**以自动生成的 `contracts/_inventory.md` 为准（数量等现状数字见 [todo/status.md](../todo/status.md)），本页只给类别与代表项，不复制计数。

## 1. 你能做什么

- 用**注册名**（snake_case）或类名在 YAML 里拼装 `backbone → neck → head → 组合器/检测器`，或用 `build_model` / `build_neck` / `build_head`（骨干用 `BACKBONES.build`）编程式构建。
- 按场景（分类 / 检测 / 分割 / 部署约束）选型，并避开已证实不可组合或语义为 lite 的组件。
- 加载预训练骨干（timm 内置权重或本项目的 `pretrained_backbone`）。

不适用：把本页当 API 签名表（看契约）；把「注册了」当成「验证过」（lite 标注见 §6.1）。

## 2. 前置条件

- 项目 conda 环境；`timm` 相关组件需 `pip install -e .[models]`，ONNX 相关见 [13-export-deployment.md](13-export-deployment.md)。
- 注册机制：`Registry` + 类名/snake_case 双键，配置首选 `type`，`_name_` 仅构建侧兼容（[contracts/02-registry.md](../contracts/02-registry.md)、DR-MODEL-10）。
- **惰性导入**：只 `import dvisionix` 时注册表为空，必须 import 对应子模块（`dvisionix.models` 等）才会填充（DR-MODEL-12）；编程式取注册表前先导入。

## 3. 快速步骤

```bash
PY=/data/lzy/Env/condaEnvs/dvisionix/bin/python

# 列出注册名（全量清单也可用 contracts/_inventory.md）
$PY - <<'EOF'
import dvisionix.models
from dvisionix.registry import BACKBONES, NECKS, HEADS, MODELS, LOSSES
for name, reg in [("BACKBONES", BACKBONES), ("NECKS", NECKS), ("HEADS", HEADS),
                  ("MODELS", MODELS), ("LOSSES", LOSSES)]:
    print(name, sorted(reg.keys()))
EOF
```

配置驱动拼装（检测示例，官方合成配置同构）：

```yaml
model:
  type: "yolo"                 # 检测器：MODELS 注册名
  num_classes: 3
  backbone: {type: "timm_backbone"}   # BACKBONES
  neck: {type: "fpn"}                 # NECKS
  head: {type: "yolo_head", num_classes: 3}   # HEADS
loss: {type: "yolo_detection"}      # LOSSES
```

## 4. 完整组件清单（类别与代表项）

> 下表是**代表项与用途**，不是全部键；每个注册项同时有类名（如 `YOLOHead`）与 snake_case（`yolo_head`）两个键，配置优先写 snake_case。

### 4.1 骨干（`BACKBONES`，`features_only=True` 输出多尺度列表，否则输出池化特征）

| 注册名 | 说明 / 用途 |
|---|---|
| `sequential_backbone` | 用 `LAYERS` 配置列表拼装的 CNN；教学、快速验证、自定义小骨干 |
| `convnext_backbone` | ConvNeXt（stem stride 4 + 4 stage，输出 stride 4/8/16/32），通用检测/分割 |
| `convnextv2_backbone` | ConvNeXtV2（GRN 替代 LayerScale）；GRN 实现有缺陷 → BUG-017 |
| `cspdarknet_backbone` | YOLOv5 风格 CSPDarknet（输出 stride 8/16/32/64），YOLO 系检测 |
| `mobilenetv3_backbone` | MobileNetV3-lite（MBConv + SE），轻量分类/检测/分割 |
| `efficientnet_lite_backbone` | EfficientNet-Lite（B0 缩放），轻量部署 |
| `mit_backbone` | SegFormer MiT 编码器（overlap patch embed + MixFFN），分割首选 |
| `vit_backbone` | ViT（单尺度网格特征 + 正弦位置编码），可配 FPN/单尺度头；非方形输入有缺陷 → BUG-021 |
| `swin_backbone` | Swin-lite（window/shifted-window + PatchMerging）；语义为 lite → BUG-018 |
| `swinv2_backbone` | SwinV2-lite（cosine attention + 连续相对位置偏置）；同上 → BUG-018 |
| `timm_backbone` | timm 任意模型的特征提取封装（`name=resnet50` 等，`pretrained=True` 联网加载） |
| `timm_classifier` | **不是骨干**：骨干 + 线性分类头的完整分类模型，历史原因注册在 `BACKBONES` 表，仅编程式使用（见 §6.1） |
| `feature_backbone_base` | 内置骨干基类（给定 stage 列表）；一般自定义骨干时继承，不直接在配置里选 |

### 4.2 颈部（`NECKS`）

| 注册名 | 说明 |
|---|---|
| `fpn` | 自顶向下特征融合，统一通道；输出层数可多于输入（额外层用 stride-2 卷积生成） |
| `panet` | FPN + 自底向上路径增强；**要求相邻层 stride 不同**，与同 stride 特征组合会崩（BUG-022） |
| `pixel_decoder` | MaskFormer/Mask2Former 的轻量像素解码器，输出多尺度 mask 特征 |

### 4.3 分类头（`HEADS`）

| 注册名 | 用途 |
|---|---|
| `cls_head` / `linear_cls_head` | 普通线性分类头（接受并忽略 `labels`） |
| `multi_label_head` | 多标签逐标签 logits（配 BCE） |
| `arcface` / `cosface` / `sphereface` / `adaface` / `curricularface` / `normface` | 度量学习头；训练需传 `labels` 才施加 margin（见 [10-task-classification-multitask.md](10-task-classification-multitask.md)） |
| `partial_fc` | 大规模类别采样 softmax（采样分支需自定义训练逻辑） |
| `circle_loss` | 归一化余弦头，配 `loss: {type: circle_loss}` |
| `simclr_head` | SimCLR 投影头（配 `info_nce` 损失） |

### 4.4 检测头（`HEADS`，多尺度头输出含 stride 归一化信息）

| 注册名 | 说明 |
|---|---|
| `yolo_head` | YOLOv8 风格解耦头（cls + ltrb/stride），YOLO 系检测器默认 |
| `yolo_v10_head` | YOLOv10 风格一对一匹配头（免 NMS），配 `yolo_v10` + `yolo_v10_detection` |
| `fcos_head` | FCOS anchor-free（按层级 + center-ness）；`strides` 默认 `(8,16,32,64,128)` |
| `retinanet_head` | RetinaNet anchor-based（`num_anchors`） |
| `centernet_head` | CenterNet 热图 + wh/offset |
| `detr_head` | DETR（单尺度特征 + transformer） |
| `deformable_detr_head` | Deformable DETR-lite（多尺度可变形编码器 + query 解码器） |
| `rtdetr_head` / `rtdetr_full_head` | RT-DETR-lite / 增强版（混合编码器 + query 选择；均为 compact 实现） |
| `dino_head` | DINO-lite（可变形编码器 + 去噪分支；对应检测器 `dino` 声明 `needs_batch=True`）；去噪目标/负样本/注意力隔离已修复（P0，`BUG-005`）→ **训练语义变化、历史 DINO 结果不可比**、推理契约不变（[ADR-0012](../decisions/0012-v2.0.2-correctness-fixes.md)） |

### 4.5 分割头（`HEADS`）

| 注册名 | 说明 |
|---|---|
| `seg_head` | 1×1 卷积最简分割头 |
| `fcn_head` | FCN 风格（conv3x3 + conv1x1） |
| `deeplabv3_head` / `deeplabv3plus_head` | ASPP（+ 低层特征融合） |
| `psp_head` | PSPNet 金字塔池化 |
| `upernet_head` | UPerNet（FPN 融合 + PPM） |
| `bisenet_head` | BiSeNet-lite（细节 + 全局上下文双分支） |
| `segformer_head` / `segformer_v2_head` / `segformer_v3_head` | SegFormer 系 MLP 解码（v2/v3 为变体 lite 实现） |
| `unet_decoder` / `swin_unet_decoder` | U-Net / Swin-UNet 风格解码器（多尺度上采样 + 跳连） |
| `maskformer_head` / `mask2former_head` | full 模式（实例/全景分割 + 语义 logits），输出 dict；Mask2Former 有死参数/NaN 问题（BUG-024、BUG-026） |

### 4.6 检测器（`MODELS`，各带 `decode`）

| 注册名 | 说明 |
|---|---|
| `fcos` | FCOS detector（配 `fcos_head` + `fcos_detection`）；assigner `scales` 已改为**边长**语义（P0，`BUG-006`）→ 配置数值不变、**历史 FCOS 结果不可比** |
| `retinanet` | RetinaNet detector（构造期校验 head/anchor 层数） |
| `yolo` | YOLOv8 风格 detector；**YOLOv5/7/11 也用它** + 对应骨干层（`csp_layer`/`eelan_layer`/`c3k2_block`/`psa_block`）复现，官方配置见 `configs/detection/yolov{5,7,11}_synthetic.yaml` |
| `yolo_v9` | YOLOv9-lite（E-ELAN/可逆骨干 + PGI 辅助头）；辅助头 stride 有缺陷 → BUG-011 |
| `yolo_v10` | YOLOv10-lite（一对一匹配 + 免 NMS 解码） |
| `centernet` | CenterNet（热图峰值解码） |
| `detr` / `deformable_detr` / `dino` / `rtdetr` / `rtdetr_full` | DETR 家族；均为简化/lite 实现（结构与官方实现不等价），`dino` 声明 `needs_batch=True` |

### 4.7 组合器与模型（`MODELS`）

| 注册名 | 说明 |
|---|---|
| `linear_classifier` | 骨干 + 分类头（`head` 缺省自动建 `cls_head`） |
| `multi_task_classifier` | 共享骨干 + 每任务分类头，按样本路由（见 [10-task-classification-multitask.md](10-task-classification-multitask.md)） |
| `segmentation_model` | 骨干 + 可选 neck + 分割头（含 MaskFormer 系 full 模式） |
| `swin_unet` | Swin-UNet 组合器（骨干 + 解码器） |
| `simple_cnn` / `simple_segmentation` / `grid_detection` | `models/toy` 教学模型，仅演示/快速验证，禁止用于生产（DR-MODEL-09） |

### 4.8 损失（`LOSSES`）

| 类别 | 注册名 |
|---|---|
| 分类 | `cross_entropy`、`focal`、`binary_cross_entropy`（多标签）、`circle_loss` |
| 对比学习 | `info_nce`（SimCLR） |
| 蒸馏 | `distillation`、`feature_distill` |
| 检测基础组件 | `giou`、`ciou`、`l1_box`、`objectness`、`sigmoid_focal` |
| 检测整体损失 | `fcos_detection`、`retinanet_detection`、`yolo_detection`、`yolo_v9_detection`、`yolo_v10_detection`、`detr_detection`、`dino_detection`、`centernet_detection`、`grid_detection` |
| 分割 | `dice`、`combined_segmentation`、`maskformer_loss` |

### 4.9 指标（`METRICS`）

| 类别 | 注册名 |
|---|---|
| 分类 | `accuracy`、`top_k_accuracy`、`precision`、`recall`、`f1_score` |
| 分割 | `mean_iou`、`pixel_accuracy`、`dice_score`、`mask_ap` |
| 检测 | `map` / `mean_average_precision`（COCO 风格 mAP） |
| 全景 | `panoptic_quality` |
| 预设组合 | `classification_metrics`、`segmentation_metrics`、`detection_metrics`（预设与命名规则见 [contracts/06-metrics.md](../contracts/06-metrics.md)） |

### 4.10 数据集（`DATASETS`）与变换（`TRANSFORMS`）

- 数据集注册代表项：`base_dataset`、`custom`、`imagefolder`，以及公开预设（`cifar10`/`cifar100`/`imagenet`/`coco`/`voc_detection`/`cityscapes`/`ade20k`/`voc_segmentation` 等）。公开预设的 **split/collate 已修复**（`BUG-007`/`BUG-008` fixed），**仅剩类别 id 未重映射**（`BUG-048`，`LIM-008`）→ 真实训练仍建议统一转 DVX；DVX 数据只能经 `data.dataset: dvx` + `data.spec` 构建（`DVXDataset` 未注册 `DATASETS`，LIM-001）。
- 变换注册代表项：原子图像变换（`image_resize`、`random_hflip`、`random_crop`、`center_crop`、`color_jitter`、`normalize`、`to_tensor`）、几何同步（`box_sync_resize`、`box_sync_random_hflip`、`box_sync_random_crop`、`box_sync_pad`）、标签张量化（`label_to_tensor`/`boxes_to_tensor`/`mask_to_tensor`）、任务预设（`classification_transforms`/`detection_transforms`/`segmentation_transforms`/`simclr_transforms`）、第三方适配（`albumentations`）。

### 4.11 任务 / 回调 / 优化器 / 调度器

- 任务（`TASKS`，单键类名）：`ClassificationTask`、`DetectionTask`、`SegmentationTask`、`MultiLabelTask`、`MultiTaskClassificationTask`、`SimCLRTask`、`LinearEvalTask`、`MaskFormerTask`。
- 回调（`training/callbacks/`）：`ProgressBar`（Trainer 默认注入）、`ModelCheckpoint`、`EarlyStopping`、`EMA`、`DistillCallback`。
- 优化器（`OPTIMIZERS`）：`adam`、`adamw`、`sgd`、`rmsprop`；调度器（`SCHEDULERS`）：`step`、`multi_step`、`cosine`/`cosine_annealing`、`plateau`/`reduce_on_plateau`、`one_cycle`、`linear_warmup`/`warmup`。

## 5. 选型建议

| 场景 | 推荐组合 | 理由 / 注意 |
|---|---|---|
| 分类（通用） | `linear_classifier` + `mobilenetv3_backbone`/`efficientnet_lite_backbone` + `cls_head` | 轻量、CPU 也可跑；度量学习换 margin 头（见 10 指南） |
| 分类（大模型/迁移学习） | `timm_backbone(pretrained=True)` + `cls_head` | timm 权重联网下载；需 `[models]` extra |
| 检测（官方合成配置基线） | `yolo` + `timm_backbone`/`cspdarknet_backbone` + `fpn` + `yolo_head` | `configs/detection/yolo_synthetic.yaml` 等 E2E 覆盖 |
| 检测（anchor-free / DETR 系） | `fcos`+`fpn`+`fcos_head`；`detr`/`rtdetr` 家族 | DETR 家族为 lite 实现；FCOS `scales` 边长语义已修复（P0），历史 FCOS 结果不可比 |
| 分割（语义） | `mit_backbone` + `segformer_head`；`convnext_backbone` + `upernet_head`/`unet_decoder` | SegFormer 系是主流路径（官方 `segformer_mit_synthetic.yaml`） |
| 分割（full/实例/全景） | `segmentation_model` + `maskformer_head`/`mask2former_head` | full 模式推理经 `tools/infer.py` 会崩（BUG-044）；Mask2Former 有死参数（BUG-024） |
| 部署/低算力 | `mobilenetv3_backbone`、`efficientnet_lite_backbone`；导出 forward 见 13 指南 | 无量化/FP16；导出图不含 decode/NMS（LIM-012、LIM-018） |

## 6. 常见问题与限制

### 6.1 lite / 未验证组件标注（必须知道）

| 组件 | 状态 | 说明 / 关联 |
|---|---|---|
| `mit_backbone` | lite | 只有 overlap patch embed + MixFFN（**无 self-attention**），是 SegFormer 编码器的简化实现 |
| `swin_backbone` / `swinv2_backbone` | 语义不正确 | shifted-window 无 attention mask、WindowAttention 无相对位置偏置 → BUG-018 |
| `vit_backbone` | 有缺陷 | 非方形输入崩溃或静默打乱 token 空间（`int(sqrt(N))` 推网格）→ BUG-021 |
| `mobilenetv3_backbone` / `efficientnet_lite_backbone` | 结构特殊 | **每个 block 是一个 stage**（不是常规 4~5 stage），stride 与层数需按 `out_indices` 选；与 FPN/PANet/检测头的 strides 对齐更易踩 BUG-023 |
| `feature_backbone_base` | 内部基类 | 供自定义骨干继承，不建议在配置里直接选 |
| `timm_classifier` | 放错注册表 | 是「骨干 + 线性头」的完整分类模型（输出 logits），**不能当 backbone** 塞进检测器/分割组合器；且只注册在 `BACKBONES`，`build_model` 的 `MODELS` 表取不到，配置驱动不可用，只可编程式 `from dvisionix.models import TimmClassifier` |
| RT-DETR / DINO / Deformable-DETR / DETR 家族 | lite/compact | 命名带 `-lite`/`compact`，与官方实现不等价（DINO 去噪已修复（P0，`BUG-005`），训练语义变化、历史不可比；多尺度可变形注意力权重 `BUG-016` 仍 open） |
| MaskFormer / Mask2Former full | 部分不可用 | `semantic_logits` 语义不一致（BUG-027）、全背景 mask NaN（BUG-026）；推理崩溃见 BUG-044 |

### 6.2 组合性约束（建模前先查）

- **多尺度头必须自声明 `input_style="multi_scale"`**：装配器只按该属性注入 `in_channels_list`，不认硬编码名单（DR-MODEL-04、C-MOD-08）。FCOS / RetinaNet / YOLO 系等多尺度检测头**未声明**，装配器按单尺度注入最后一层通道数 → 通道不匹配即崩（BUG-023）。
- **`strides` 与特征层数必须一致**：多尺度检测头的 `strides` 与输入特征层数不匹配时，多则索引越界崩溃、少则静默丢层（BUG-023）；`retinanet` 的 `AnchorGenerator` 会校验层数，FCOS/YOLO 不会。
- **`needs_batch`**：需要额外 batch 上下文的模型自声明（当前 `DINODetrDetector` 为 `True`），训练/推理两侧统一用 `batch=` 传参（DR-MODEL-05）。
- **PANet 与同 stride 特征不能组合**：自底向上路径做 stride-2 下采样，相邻层同 stride 时尺寸不匹配（BUG-022）；`mobilenetv3`/`efficientnet_lite` 选相邻 block、或 `out_indices` 选相邻层时尤其危险。
- **Mask2Former 只消费 PixelDecoder 最细层**：其余 FPN 层是死参数（无梯度），DDP 未开 `find_unused_parameters` 时中断（BUG-024）。
- **通道/层数没有 schema 级校验**：组件间只靠 dict 参数与 Duck Typing 组合，组合错误多数在构建或首个 batch 才暴露；新增组合前先查 [domain/model-dev-rules.md](../domain/model-dev-rules.md) 与相关 BUG。

### 6.3 预训练权重加载

- **timm 内置权重**：`timm_backbone` / `timm_classifier` 的 `pretrained=True` 在构造期联网加载（需 timm）。
- **本项目骨干权重**：配置写 `model.pretrained_backbone: /path/weights.pt`（推荐）或 `training.pretrained_backbone`（未进 schema 白名单 → 误导告警 BUG-050），入口调用 `load_backbone(model, path)`：自动剥 `module.`/`_orig_mod.` 前缀、只取 `backbone.` 前缀键、`strict=False`（缺失/多余键只告警）。**默认 `weights_only=True`**，完整 Trainer checkpoint 会因含优化器/RNG 等非张量状态而失败——请用纯 state_dict（如 `ema_last.pt`）或另行导出权重。
- **冻结/解冻**：`BaseModel.freeze()`/`unfreeze()` 只切 `requires_grad`，**不冻结 BN running stats**；要冻结统计量需 `model.eval()`（参考 `LinearEvalTask`，C-MOD-04）。`TimmBackbone`/`TimmClassifier` 另有 `freeze_backbone()`/`unfreeze_backbone()`。

## 7. 相关文档

- [contracts/04-models.md](../contracts/04-models.md)：`BaseModel`、`input_style`/`needs_batch`/backbone/neck/head 契约、检测器装配（C-MOD-04/08/09/10/12/15）
- [contracts/02-registry.md](../contracts/02-registry.md)、[architecture/01-module-map.md](../architecture/01-module-map.md)：注册机制、分层与扩展点
- `contracts/_inventory.md`（自动生成的全量注册键清单）、[todo/status.md](../todo/status.md)（组件规模等现状数字唯一来源）
- [todo/bugs.md](../todo/bugs.md)、[todo/unimplemented.md](../todo/unimplemented.md)：组件缺陷与能力缺口的冻结编号清单
- [10-task-classification-multitask.md](10-task-classification-multitask.md)、[08-task-detection.md](08-task-detection.md)、[09-task-segmentation.md](09-task-segmentation.md)、[12-inference.md](12-inference.md)、[13-export-deployment.md](13-export-deployment.md)
