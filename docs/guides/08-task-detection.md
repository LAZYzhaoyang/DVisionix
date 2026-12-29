# 目标检测任务（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: 修改检测数据字段、检测器/头/损失装配、`decode()` 契约、检测损失权重或 mAP 口径时（改 `dvisionix/models/detectors/`、`dvisionix/models/heads/detection/`、`dvisionix/models/losses/detection/`、`dvisionix/metrics/detection.py`、`configs/detection/` 必须同步本页）
> 相关: [contracts/04-models.md](../contracts/04-models.md)（`C-MOD-05/06/07/14/15`）、[contracts/03-data.md](../contracts/03-data.md)、[domain/coordinates-and-masks.md](../domain/coordinates-and-masks.md)、`DR-BOX-01`、`DR-BOX-04`、`DR-BOX-05`、`DR-MODEL-03`、`BUG-005`、`BUG-006`、`BUG-011`、`BUG-015`、`BUG-016`、`BUG-019`、`BUG-021`、`BUG-022`、`BUG-023`、`BUG-040`、`BUG-047`、`BUG-048`、`BUG-051`、`BUG-052`、`BUG-058`、`BUG-060`、`BUG-061`、`BUG-066`、`BUG-067`、`BUG-068`、[todo/bugs.md](../todo/bugs.md)、[todo/status.md](../todo/status.md)

本页覆盖组件化检测器的**数据 → 装配 → 训练 → decode → mAP → 推理/导出**全链路。检测坐标三层语义（数据层像素 xyxy / 头内部格式 / decode 输出像素 xyxy）以 [domain/coordinates-and-masks.md](../domain/coordinates-and-masks.md) 为权威；本页只讲“怎么配、怎么不踩坑”。

## 1. 你能做什么

- 用官方配置直接训练 FCOS / RetinaNet / YOLO 系 / DETR 系 / DINO / CenterNet（合成数据自检或 DVX 真实数据）。
- 自定义 backbone / neck / head / loss / assigner 后按注册名装配（模板见 [06-custom-components.md](06-custom-components.md)）。
- 统一 `decode()` 拿每图像素框，算 COCO 风格 mAP，或接 `tools/infer.py` 出检测 JSON。

不适用：ONNX 不含 decode/NMS（导出的是原始预测，`LIM-012`）；没有 ONNX/TensorRT 运行时（`LIM-004`）；多任务（检测+属性联合）的 margin 头与推理未实现（`LIM-014`/`LIM-002`）。

## 2. 前置条件

- 项目环境：`conda activate dvisionix`；本机可直接用 `/data/lzy/Env/condaEnvs/dvisionix/bin/python`。示例均为**最小形态**，可直接改路径运行。
- 数据二选一：**DVX v2 检测规格**（`semantics.annotations: [box]` + `source.format: labelme` + `source.labelme.shape_types: [rectangle]`，推荐）或编程式 `CustomDataset`（内存样本，最小样本写法见 §3.3）。
- `model.num_classes` 必须等于数据集类别数（DVX 取 spec 的 `classes` 长度），否则训练开始前 `TaskDataMismatchError` 直接拦下。

```bash
# 合成数据自检（无真实数据；自动进入 E2E 门禁）
python tools/train.py --config configs/detection/fcos_synthetic.yaml --work-dir /tmp/det_fcos --force
# DVX 真实数据（data.spec 换成你的 dvx_dataset.yaml）
python tools/train.py --config configs/examples/dvx_detection.yaml \
  --cfg-options data.spec=/abs/path/det/dvx_dataset.yaml --work-dir /tmp/dvx_det --force
```

## 3. 数据格式

### 3.1 样本字段（`DR-BOX-01`）

| 字段 | 类型 | 语义 |
|---|---|---|
| `image` | numpy uint8 RGB / 路径 / Tensor | 必填；几何变换后 `(C,H,W)` |
| `boxes` | float32 `(N,4)` | **像素 xyxy** 绝对坐标，`x1<=x2<=W`、`y1<=y2<=H` |
| `labels` | int64 `(N,)` | 类别 id，与 `boxes` 一一对应 |
| 空标注 | `boxes (0,4)` + `labels (0,)` | **合法负样本**，不得丢弃（`DR-DATA-09`） |

collate 必须用 `detection_collate`：`image` stack，`boxes`/`labels` 保留**变长 list**；`DataLoader` 不会自动读 `dataset.collate_fn`，编程式必须显式传（`tools/train.py` 会代传；预设类级 `collate_fn` 的缺省回退已修复，`BUG-008`）。

### 3.2 labelme 检测数据（DVX）

- 图片与同名 `<stem>.json` 同目录；`source.labelme.shape_types: [rectangle]` **必填**，检测**只保留矩形**，多边形计入 `skipped_shapes`；`ignore_labels` 默认丢弃 `__ignore__`/`__background__`。
- `"shapes": []` 是合法负样本；缺同名 JSON 的图片被跳过并在扫描结束**汇总告警一次**。
- `classes` 的顺序就是 label id，重名/未知 label 报错；改顺序等于改标签语义（高风险）。
- JSON 的 `imageWidth/Height` 与图片实际尺寸**默认会被校验**（`BUG-052` 语义保留）：v2 `source.labelme.image_size_check` 默认 `error`，不一致读取期抛 `AnnotationError`（含声明/实际尺寸）；`warn` 汇总告警并写 `SampleRef.meta`；`ignore` 不校验。`check_dataset` 即使 spec 设 `ignore` 也强制审计并计入 errors、exit 1——真实数据先跑 `python tools/check_dataset.py --spec <spec> --split-preview`。
- **伪标签框**：自动标注留下的 `pred_score` 默认不过滤；用 `--pred-score-min 0.5` 先审计过滤后保留比例，确认数据质量后在 spec 写 `source.labelme.pred_score_min`（见 [04-datasets.md](04-datasets.md) §4.2）。注意：即使 `pred_score_min: null`，带 `pred_score` 的形状也会被强制校验为 `[0,1]`（`BUG-061` open）；阈值语义/审计仍不充分（`BUG-078` open）。
- **检测切分**：`splits.type: group_ratio` 的 `stratify: class` 按「主类 + 框数分箱（0/1/2/3/4+；空标注单独成组）」分层，不再退化为随机；切分结果写入 `PartitionManifest`（source/partition 指纹绑定），数据增删/改名/换序后旧清单加载期抛 `SplitError`（见 [04-datasets.md](04-datasets.md) §4.4）。

```yaml
# dvx_dataset.yaml 片段（完整模板：configs/datasets/detection_labelme.example.yaml）
version: 2
name: my_det
root: ./data/my_det
media: {type: image}
source:
  format: labelme
  layout: labelme
  labelme:
    shape_types: [rectangle]             # 必填；检测仅矩形
    ignore_labels: [__ignore__, __background__]
semantics: {annotations: [box]}
classes: [person, car, bicycle]          # 顺序 = label id
splits:
  type: group_ratio
  ratios: {train: 0.8, val: 0.2}
  seed: 42
  stratify: none
```

### 3.3 编程式最小数据

```python
import numpy as np
from dvisionix.data import CustomDataset, detection_collate
from dvisionix.data.transforms import DetectionTransforms
from torch.utils.data import DataLoader

samples = [{"image": "img1.png",
            "boxes": np.array([[5, 5, 25, 25]], dtype=np.float32),
            "labels": np.array([0], dtype=np.int64)}]
ds = CustomDataset(samples=samples, task_type="detection",
                   transforms=DetectionTransforms(train=False, image_size=64))
loader = DataLoader(ds, batch_size=4, collate_fn=detection_collate)   # 必须显式传
```

训练预设变换由 `DetectionTask.build_transforms` 提供：`BoxSyncResize(1.1×)` → `BoxSyncRandomHorizontalFlip` → `BoxSyncRandomCrop` → `Normalize` → `ToTensor`/`BoxesToTensor`（几何同步更新 image/boxes/mask；先放大再裁否则随机裁剪退化成恒等，`DR-BOX-03`）。

## 4. 组件化装配

所有检测器继承 `SingleStageDetector`，装配规则固定（`C-MOD-14`）：backbone（自动 `features_only=True`）→ neck（可选，`in_channels=backbone.out_channels`）→ head（按 `input_style` 注入 `in_channels` 或 `in_channels_list`），`num_classes` 由头回填。组件一律经 `BACKBONES`/`NECKS`/`HEADS` 注册表构建。

| 注册名 | 检测器 | 典型组件 / 损失 | decode 实现 |
|---|---|---|---|
| `fcos` | `FCOSDetector` | `fcos_head` + `fcos_detection` | `fcos_decode`（`detectors/fcos.py`） |
| `retinanet` | `RetinaNetDetector` | `retinanet_head`（`num_anchors` 必须与 `AnchorGenerator` 一致）+ `retinanet_detection` | `retinanet_decode`（`detectors/retinanet.py`） |
| `yolo` | `YOLODetector`（YOLOv8 风格） | `yolo_head` + `yolo_detection` | `yolo_decode`（`detectors/yolo.py`） |
| `yolo_v9` | `YOLOv9Detector`（PGI 辅助头） | `yolo_head` + `yolo_v9_detection` | `yolo_decode` |
| `yolo_v10` | `NMSFreeYOLODetector`（免 NMS） | `yolo_v10_head` + `yolo_v10_detection` | 自带跨层 top-k 解码 |
| `centernet` | `CenterNetDetector` | `centernet_head` + `centernet_detection` | 自带热图峰值解码 |
| `detr` / `rtdetr` / `rtdetr_full` / `deformable_detr` | `*Detector` | `detr_head`/`rtdetr*_head`/`deformable_detr_head` + `detr_detection` | 共用 `detr_decode` |
| `dinodetr` | `DINODetrDetector`（`needs_batch=True`） | `dino_head` + `dino_detection` | `detr_decode` |

**装配注意（v2.1 起）**：

- 官方多尺度检测头（`FCOSHead` / `RetinaNetHead` / `YOLOHead` / `RTDETRHead` / `RTDETRFullHead` / `DINODetrHead` / `DeformableDETRHead`）全部显式声明 `input_style="multi_scale"`，装配器据此注入 `in_channels_list`（`BUG-023` fixed）；自研多尺度头必须同样声明，否则按单尺度构建即通道错配。
- 检测器构建期会校验头 `strides` 层数与实际特征层数一致，不一致直接 `ConfigError`（不再「多则崩、少则静默丢层」）。
- PANet 自底向上路径按相邻层实际 shape 自适应：同 stride 直接相加、2:1 用 stride-2 卷积、其它比例最近邻插值，因此可与 Swin 等相邻同 stride 骨干组合（`BUG-022` fixed）。注意同 stride 组合下对应 `downsample_convs` 变为未使用参数，DDP 默认 `find_unused_parameters=false` 会报错，需开 `training.find_unused_parameters: true`（`TD-041`）。
- ViT 骨干支持任意非方形输入（网格由 `(H//p, W//p)` 推导）；H/W 不能被 `patch_size` 整除时抛 `ConfigError`，需 pad 到整数倍（`BUG-021` fixed）。

## 5. 官方配置示例

| 配置文件（`configs/detection/`） | 模型 | 损失 |
|---|---|---|
| `fcos_synthetic.yaml` | `fcos` + `timm_backbone(resnet18)` + `fpn` + `fcos_head(strides=[4,8,16,32])` | `fcos_detection` + `scales` |
| `retinanet_synthetic.yaml` | `retinanet` + `fpn` + `retinanet_head(num_anchors=9)` | `retinanet_detection`（`assigner: max_iou/atss`） |
| `yolo_synthetic.yaml` | `yolo` + `fpn` + `yolo_head` | `yolo_detection`（`topk: 13`） |
| `yolov5/7_synthetic.yaml` | `yolo` + `sequential_backbone`（csp/eelan）+ `panet` | `yolo_detection` |
| `yolov9_synthetic.yaml` | `yolo_v9` + `aux_head`/`aux_stage_index=1` | `yolo_v9_detection`（`aux_weight`；**必须显式** `aux_strides: [8]` 与辅助头真实 stride 一致，见 `BUG-060`） |
| `yolov11_synthetic.yaml` | `yolo`（C3k2 + PSA）+ `panet` | `yolo_detection` |
| `yolov10_synthetic.yaml` | `yolo_v10` + `panet` | `yolo_v10_detection`（**不要传 `topk`**；空 GT 图会被跳过，见 `BUG-058`） |
| `dino_synthetic.yaml` | `dinodetr` + `dino_head`（`d_model`/`num_queries`） | `dino_detection`（`dino_head.topk` 应 ≤ `num_queries`，见 `BUG-066`） |
| `centernet_synthetic.yaml` | `centernet` + `centernet_head`（单尺度） | `centernet_detection`（`stride: 8`） |

`detr` / `rtdetr` / `rtdetr_full` / `deformable_detr` **没有官方 YAML**，按下面最小形态编程式装配（示例为最小形态）。

**YOLOv9 PGI 辅助头（v2.0.2 起）**：辅助头按 `aux_stage_index` 对应骨干特征层的**真实 stride** 监督（官方配置为 stride 8，`loss.aux_strides: [8]`）。`aux_head.strides` 可以不写——检测器会注入真实 stride；若显式写错会构建期 `ConfigError`，模型与损失端 `aux_strides` 不一致也会在装配期（`tools/train.py::validate_aux_strides`）报错。**历史 PGI 辅助损失/收敛曲线不可比**。

**仍 open 的检测训练缺口（2026-12-15 新登记，暂缓修复，见 [bugs.md](../todo/bugs.md) §5）**：

- `BUG-058`：YOLOv10 的 `OneToOneYOLOLoss` 遇到空 GT 图直接 `continue`——空图无梯度，整批全空 GT 时反向可能报错；混入空图（合法负样本）的训练需留意，必要时避开整批空 GT。
- `BUG-060`：`YOLOv9Loss` 默认 `aux_strides=(4,8)`，与单层 PGI 辅助头冲突——**显式写 `loss.aux_strides` 与检测器真实 stride 一致**（官方配置已写 `[8]`）。
- `BUG-066`：`DINODetrHead` 的 `topk` 未限制到 `num_queries`——把 `topk` 配成 ≤ `num_queries`（默认 100 vs 300），或等修复。
- `BUG-067`：`ATSSAssigner` 单候选时 `std()` 为 NaN——`retinanet_detection` 用 `assigner: atss` 时避免单候选/极小 batch，或暂用 `max_iou`。
- `BUG-068`：分类 `focal` 损失的 `alpha` 只接受 Tensor（YAML 写标量/列表会失败）——检测默认用 `SigmoidFocalLoss` 不受影响；自定义 focal 时编程式传张量。

```python
import torch
from dvisionix.models import build_model

model = build_model({
    "type": "detr", "num_classes": 3,          # rtdetr 则 head 用 rtdetr_head（多尺度）
    "backbone": {"type": "sequential_backbone", "features_only": True, "stages": [
        {"type": "conv_norm_act", "in_channels": 3, "out_channels": 32, "stride": 4},
        {"type": "conv_norm_act", "in_channels": 32, "out_channels": 64, "stride": 2}]},
    "head": {"type": "detr_head", "num_classes": 3, "d_model": 64, "num_queries": 20,
             "num_encoder_layers": 1, "num_decoder_layers": 1, "num_heads": 4},
})
preds = model(torch.randn(2, 3, 64, 64))       # {"logits": (B,Q,C+1), "boxes": (B,Q,4) 归一化 cxcywh}
boxes, scores, labels = model.decode(preds, (64, 64), score_threshold=0.05,
                                     iou_threshold=0.5, max_detections=100)
```

`tools/train.py` 会在检测任务且 `loss.num_classes` 缺失时自动注入 `model.num_classes`；`DetectionTask` 的默认损失仍是 `GridDetectionLoss`（共享实现保留），**YOLO/FCOS 等组件化检测器必须在配置里显式写 `loss`（默认/演示检测配置显式使用 `yolo_detection`）**。

## 6. `decode()` 统一契约与实现位置（`DR-MODEL-03`）

```python
# 签名（每个可解码模型都必须满足；由 tests/test_model_contracts.py 参数化守护）
model.decode(preds, image_hw, score_threshold=..., iou_threshold=0.5, max_detections=100)
# 返回 (boxes_list, scores_list, labels_list)：每图一份
#   boxes: (K,4) 像素 xyxy（允许等于 img_w/img_h，消费方负责最终 clip）
#   scores: (K,)，labels: (K,) long；无命中返回空张量而非 None
```

| 实现 | 位置 | 说明 |
|---|---|---|
| `detr_decode` | `models/detectors/base.py` | DETR/DINO/RT-DETR/Deformable-DETR 共用；`topk=300` 后 `batched_nms`；**不 clip**（推理侧统一裁到 `[0,W-1]`） |
| `fcos_decode` / `yolo_decode` / `retinanet_decode` | 各自 `models/detectors/<name>.py` | 第 3 个位置参数分别是 `strides` / `strides` / `anchor_gen`（非公开统一契约）；FCOS/YOLO 在 decode 内 clamp |
| `maskformer_decode` | **`models/postprocess.py`** | 分割/实例 head 的共享解码（`pred_logits`/`pred_masks` → `(K,H,W) bool` mask）；**不在** `heads/segmentation/maskformer.py`（旧文档此处写错） |
| 模型专属解码 | 检测器同文件 | CenterNet（热图峰值，`iou_threshold` 只为契约接收、不参与计算）、NMS-free YOLO（跨层 top-k） |

- 各检测器默认阈值不同（DETR 系/FCOS/YOLO 系 `score_threshold=0.05`；CenterNet/NMS-free/MaskFormer 系 `0.3`），`DetectionTask` 默认 `0.3`；验证/推理调用方**总是显式传阈值**才能跨模型统一口径。
- 共享后处理原语：`nms` / `batched_nms`（类间不抑制）/ `box_iou`，都可从 `dvisionix.models` 顶层导入。
- **DDP 包装已自动 unwrap（v2.0.2 起）**：`DetectionTask` / `MaskFormerTask` 在验证/训练步调用 `decode`、读取 `needs_batch` 前会剥掉 DDP / `torch.compile` 包装，所以 DDP 下检测/MaskFormer 验证可用（`BUG-001` 已修复）；单卡行为不变。

## 7. 损失权重与迁移（`giou_weight` / `l1_weight`）

- `fcos_detection` 与 `yolo_detection` 的框回归用显式权重：`giou_weight` 默认 `1.0`、`l1_weight` 默认 `0.0`（即默认只算 GIoU），二者可独立开关并会做正样本归一化；另有 `cls_weight`/`reg_weight`（及 FCOS 的 `center_weight`）。
- **`use_giou` 已从 v2.0.1 彻底移除**：配置里再写会在构建损失时 `TypeError`。迁移映射：

| 旧配置 | 新配置 |
|---|---|
| `use_giou: true`（v1.0.0 实为 GIoU+L1） | 保持默认（GIoU only）；若要对齐旧行为：`giou_weight: 1.0, l1_weight: 1.0` |
| `use_giou: false`（v1.0.0 实为 2×L1） | `giou_weight: 0.0, l1_weight: 1.0` |

- RetinaNet 是 anchor-based：`cls_weight` + `reg_weight`（SmoothL1，无 `giou_weight`/`l1_weight`）；DETR 系是 `cls_weight` + `bbox_weight`（L1）+ `giou_weight`。
- assigner/matcher 内置（FCOS assigner、TaskAligned、Hungarian 等），无需手配正负样本；FCOS 的 `scales` 按**边长**语义解释（v2.0.2 起，`BUG-006` fixed）：配置数值不变，但层级分配/正样本数/loss 与旧版不同，**历史 FCOS 结果不可比**。
- **DETR 系 / CenterNet 的 loss 口径（v2.1 起）**：DETR/DINO/YOLOv10/CenterNet/MaskFormer 改为「逐图独立归一化后对 batch 取均值」；CenterNet focal 负样本权重改为 `(1-hm)^4` 并按 `num_pos` 归一化（`BUG-015`/`BUG-019` fixed）。loss 不再随 `batch_size` 线性放大、等效学习率口径改变 → **单卡 batch_size>1 也受影响，历史 loss 曲线/best 判据不可比**。
- **多尺度可变形注意力（v2.1 起）**：`MultiScaleDeformableAttention(V2)` 改为在 `(level, point)` 联合维上做 softmax（`BUG-016` fixed），权重总和归 1；DeformableDETR/RT-DETR-full 注意力输出数值改变、参数形状不变 → **历史结果不可比**。

## 8. 评估 mAP 口径

- 默认指标来自 `get_preset_metrics("detection", num_classes)` → `DetectionMetrics`（`MeanAveragePrecision`）：IoU 阈值 `0.5:0.05:0.95`（10 档）、101 点 recall 插值、返回 `{"mAP","mAP_50","mAP_75"}`；历史 CSV 的键是 `val_mAP` / `val_mAP_50` / `val_mAP_75`（已验证）。
- **口径边界**：内置实现是简化版 COCO-style——不含官方 COCO 的 area / maxDets 分档；对“没有任何 GT 的类”在均值里跳过；分数阈值取任务的 `score_threshold`（默认 0.3），不同阈值下的 mAP 不可直接比较；与 pycocotools 结果也不保证逐位相同。`use_torchmetrics=True` 可选后端在 P2 起会清洗哨兵（`BUG-040` fixed）：负值/`-1`→`0.0`、`nan/inf`/缺失→`0.0`、`>1` 裁剪 `1.0`，记录 `last_sanitized` 并告警一次——空预测/无 GT 等历史日志里可能出现负值 mAP，与当前不可比。
- `checkpoint.monitor` 默认 `val_loss`（不是 mAP）；若要按 mAP 选 best，显式配 `monitor: val_mAP`、`mode: max`；`checkpoint.monitor` / `early_stopping.monitor` 键不存在仍**静默失效**（`DR-TRAIN-03`）；`scheduler: reduce_on_plateau` 缺 `monitor` 则构建期 `ConfigError`（`BUG-035` fixed）。

```python
import torch
from dvisionix.training import evaluate_detection
metrics = evaluate_detection(model, loader, num_classes=3, device=torch.device("cpu"),
                             score_threshold=0.3, iou_threshold=0.5)
print(metrics)   # {"mAP":..., "mAP_50":..., "mAP_75":...}
```

## 9. 已修复（P0/P1/P2）与仍 open 的缺陷

**v2.0.2 / v2.1 已修复**（多数带来训练语义变化、历史结果不可比，详见 [ADR-0012](../decisions/0012-v2.0.2-correctness-fixes.md)、[ADR-0013](../decisions/0013-v2.1-p1-correctness-fixes.md)、[ADR-0015](../decisions/0015-v2.1-p2-correctness-fixes.md) 与 [../todo/bugs.md](../todo/bugs.md) 的 fixed 记录）：

- 检测/训练语义：`BUG-005` DINO 去噪（干净 GT 目标、背景负样本、主/DN 注意力隔离）、`BUG-006` FCOS `scales` 面积→边长、`BUG-011` YOLOv9 PGI 辅助头按真实 stride 监督、`BUG-015`/`BUG-019` DETR 系/CenterNet loss 按 batch 归一化与 CenterNet focal 口径、`BUG-016` 可变形注意力联合 softmax。
- 装配/组合：`BUG-022` PANet 同 stride 自适应、`BUG-023` 多尺度头声明 `input_style` + `strides` 构建期校验、`BUG-021` ViT 非方形输入支持、`BUG-018` Swin/SwinV2 shift mask + RPB（选 Swin 骨干时历史权重/指标不可比；`swin_backbone` 旧 checkpoint 因新增 RPB 参数不兼容）。
- 数据/推理/评估（P2）：`BUG-048` 公开检测预设类别 id 连续 0-based 重映射；`BUG-001` DDP 验证 decode 自动 unwrap；`BUG-043` letterbox 反变换；`BUG-044` MaskFormer full 模式推理；`BUG-040` torchmetrics `-1` 哨兵清洗为 `0.0` + 告警（历史 torchmetrics 指标不可比）；`BUG-045` 自定义 `data.mean/std` 贯通训练/导出/推理；`BUG-046` `verify(num_samples<1)` 抛 `ValueError`、`output_path_map` 用最终输出名；`BUG-047` infer 递归目录镜像相对目录/读取 `task` 阈值/`schema_version=1`；`BUG-051` 检测分层 `stratify: class` 按主类+框数；`BUG-052` 尺寸不一致默认拦截（见 [04-datasets.md](04-datasets.md)）。

**2026-12-15 新登记 open（P1 8 / P2 19，暂缓修复；完整清单见 [bugs.md](../todo/bugs.md) §5）**：

| ID | 影响 | 当前规避 |
|---|---|---|
| `BUG-058` | YOLOv10 one-to-one 损失跳过空 GT 图（零梯度/整批空 GT 反向崩） | 避开整批空 GT；空图占比高时先抽样确认 |
| `BUG-060` | YOLOv9 损失默认 `aux_strides=(4,8)` 与单层辅助头冲突 | 显式写 `loss.aux_strides` 与检测器真实 stride 一致 |
| `BUG-066` | DINO 头 `topk` 未限制到 `num_queries` | 配置 `topk ≤ num_queries` |
| `BUG-067` | ATSS 分配器单候选 `std()` 为 NaN | 避免单候选/极小 batch，或改用 `max_iou` |
| `BUG-068` | 分类 `focal` 的 `alpha` 只接受 Tensor | 检测默认 `SigmoidFocalLoss` 不受影响；自定义 focal 编程式传张量 |
| `BUG-065` | `DetectionPredictor` 未剥包装直接 `self.model.decode` | 推理/验证请传**未包装**模型（训练/`infer.py` 路径正常） |
| `TD-035` | DINO / RT-DETR-full 框细化在概率空间累加，定位精度受损 | 已知边界；关键结论用独立评估复核 |
| `TD-026` | decode 数值契约只覆盖部分检测器 | 换检测器时人工核对标签/坐标对应关系 |
| `TD-018` / `TD-019` | anchor 双份配置、matcher/assigner 语义口径待核 | 只改一处 anchor/strides 配置时要交叉核对 |

## 10. 推理与导出

```bash
# 检测推理：目录输入镜像相对目录写 <相对目录>/<stem>.json（--save-vis 另存可视化）；完整 checkpoint 必须 --trusted
python tools/infer.py --config configs/detection/yolo_synthetic.yaml \
  --checkpoint /path/run/checkpoints/best.pt --input ./samples --output ./out/det --trusted --save-vis
# 阈值优先级：CLI > cfg.task.* > 预测器默认（检测支持 --score-threshold/--iou-threshold/--max-detections）
python tools/infer.py --config configs/detection/yolo_synthetic.yaml \
  --checkpoint /path/run/checkpoints/best.pt --input ./samples --output ./out/det --trusted \
  --score-threshold 0.5 --max-detections 50
# 导出 ONNX + 数值校验（导出 forward 原始预测，不含 decode/NMS；--verify 不一致 exit 1）
python tools/export.py --config configs/detection/yolo_synthetic.yaml \
  --checkpoint /path/run/checkpoints/best.pt --output ./out/yolo.onnx --verify --trusted
```

- 推理会把 decode 框按 `PreprocessSpec` 反变换回**原图坐标**；letterbox/padding 的偏移已进入 meta，反变换为 `x_orig=(x-pad_left)/sw`、`y_orig=(y-pad_top)/sh`（`BUG-043` fixed）——自定义 padding 管线需把实际 padding 偏移写进 `PreprocessMeta`/`BoxSyncPad` 的 meta，否则仍会偏移。推理预处理归一化来自与训练/导出同源的 `data.mean/std`（`BUG-045` fixed）。
- **`tools/infer.py` 阈值与输出（P2 起，`BUG-047` fixed）**：阈值优先级 **CLI（`--score-threshold`/`--iou-threshold`/`--mask-threshold`/`--max-detections`）> 配置 `task.*` > 预测器默认**（检测默认 `0.3/0.5/100`）；目录输入输出**镜像相对目录**（`a/x.jpg` → `out/a/x.json`），同相对目录+stem 冲突写盘前 `ConfigError`，单文件/单层目录保持 `<stem>.json`；Results JSON 顶层写 `schema_version: 1`，`Results.load` 对未知版本抛 `InferenceError`、旧 JSON（无版本）兼容读取并告警。生产批量推理仍建议自行包装或分批（`LIM-017`）。
- **推理侧包装模型边界（`BUG-065` open）**：`DetectionPredictor.predict` 目前直接调用 `self.model.decode`，**不会**剥 DDP/compile 包装；给 Predictor 传包装模型会报无 `decode`。可传未包装模型（`tools/infer.py` 与训练验证路径已处理）。
- 导出只含 `forward` 原始输出（多尺度按 `cls_i`/`reg_i` 命名），decode/NMS 留给部署端（`LIM-012`）；DDP 训练末尾自动导出仅 rank0 写盘，产物唯一（`BUG-010` 已修复）。
- 完整推理/导出协议见 [12-inference.md](12-inference.md)、[13-export-deployment.md](13-export-deployment.md)。

## 11. 相关文档

- [contracts/04-models.md](../contracts/04-models.md)：检测器装配、`decode`、head 参数、损失契约
- [domain/coordinates-and-masks.md](../domain/coordinates-and-masks.md)：三层坐标语义、像素 xyxy 与 clip 边界
- [contracts/03-data.md](../contracts/03-data.md) / [domain/data-semantics.md](../domain/data-semantics.md)：DVX 检测规格、labelme、切分
- [06-custom-components.md](06-custom-components.md)、[07-custom-tasks.md](07-custom-tasks.md)、[12-inference.md](12-inference.md)、[13-export-deployment.md](13-export-deployment.md)
- 已知限制：[todo/bugs.md](../todo/bugs.md)、[todo/unimplemented.md](../todo/unimplemented.md)；状态数字见 [todo/status.md](../todo/status.md)
