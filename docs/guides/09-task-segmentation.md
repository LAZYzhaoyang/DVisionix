# 语义分割与实例/全景分割（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: 修改分割数据/mask 语义、分割头装配、默认损失与指标、MaskFormer full 模式或推理/导出行为时（改 `dvisionix/models/heads/segmentation/`、`dvisionix/models/losses/segmentation.py`、`dvisionix/metrics/segmentation.py`、`configs/segmentation/` 必须同步本页）
> 相关: [contracts/04-models.md](../contracts/04-models.md)（`C-MOD-18`）、[contracts/03-data.md](../contracts/03-data.md)、[domain/coordinates-and-masks.md](../domain/coordinates-and-masks.md)、`DR-BOX-06`、`DR-BOX-07`、`BUG-014`、`BUG-024`、`BUG-026`、`BUG-027`、`BUG-044`、`LIM-006`、`LIM-013`、[todo/bugs.md](../todo/bugs.md)、[todo/status.md](../todo/status.md)

本页讲语义分割的**数据 → 训练 → 指标口径**，以及实例/全景分割（MaskFormer/Mask2Former）的现状与缺口。mask 的 dtype/背景/ignore 语义以 [domain/coordinates-and-masks.md](../domain/coordinates-and-masks.md) 的 `DR-BOX-06/07` 为权威；组件模板见 [06-custom-components.md](06-custom-components.md)。

## 1. 你能做什么

- 语义分割：SegFormer / SegFormerV2 / SegFormerV3 / U-Net / DeepLabV3(+) / FCN / PSP / UPerNet / BiSeNet / Swin-UNet 等头与任意多尺度骨干组合，配置驱动训练并输出 mIoU / 像素准确率。
- 实例/全景分割：`MaskFormerHead` / `Mask2FormerHead` 的 `output_mode="full"` 输出 query 级 mask，配 `MaskFormerTask` + mask AP / PQ（**仅编程式**，无配置驱动入口，`LIM-015`）。

不适用：`seg_mode: query` 未实现（`LIM-006`，schema 保留值、数据层只做 `semantic`）；full 模式的统一推理 predictor 不存在（`BUG-044`）；分割结果 JSON 未压缩（`LIM-013`）。

## 2. 数据格式

| 字段 | 类型 | 语义 |
|---|---|---|
| `image` | numpy uint8 RGB / 路径 / Tensor | 必填；`(H,W,C)` |
| `mask` | **int64 `(H,W)`** | 类别索引图；背景 = **0** |

- 训练侧 `ignore_index=255` 是**像素语义**（不参与损失/指标），与分类的 `-100`（样本语义）不得混用（`DR-BOX-06`）。
- collate 用 `segmentation_collate`：image 与 mask 一起 stack；`DataLoader` 需显式传 `collate_fn`。
- 归一化只作用于 image，且一条 pipeline 只允许一次（`DR-BOX-08`）。

### 2.1 DVX 分割数据（推荐）

```yaml
# dvx_dataset.yaml 片段（完整模板：configs/datasets/segmentation_labelme.example.yaml）
version: 1
data_type: segmentation
layout: labelme
root: ./data/my_seg
classes: [__background__, road, sky]   # 0 号必须固定为 __background__（load_spec 强制）
seg_mode: semantic                     # 本期只实现 semantic
ignore_index: 255                      # 训练侧忽略像素；注意当前 DVXDataset 不消费该字段（BUG-014）
splits: {mode: ratio, ratio: {train: 0.8, val: 0.2}, seed: 42, stratify: none}
parse:
  labelme:
    ignore_labels: [__ignore__, __background__]   # JSON 中同名形状丢弃，背景由栅格化 background=0 表达
    shape_types: {rectangle: detection, polygon: segmentation}
```

- labelme 分割**只保留 polygon**（`shape_types` 映射到 segmentation 的形状），矩形计入跳过数。
- mask **按需栅格化**：`__getitem__` 时由 `segments`/`segment_labels` 生成 `int64` 掩码，背景填 0、后写多边形覆盖先写、坐标先 clip 再四舍五入；不缓存整 split 掩码（`DR-BOX-07`）。
- 类别表顺序就是 label id：**`classes[0]` 必须固定为 `__background__`**（v2.0.2 起 `load_spec` 强制，否则抛 `DatasetSpecError`）；`init_dataset --data-type segmentation` 生成草稿时会自动把 `__background__` 补到 0 号并去重（`BUG-009` 已修复）。**存量外部 seg spec 需要迁移**：加载前手工把 `__background__` 移到首位（其余类别相对顺序不变），否则背景像素会被当成 0 号前景类、训练直接报错。
- 训练/验证切分语义与数据体检（`tools/check_dataset.py --spec <spec> --split-preview`）见 [04-datasets.md](04-datasets.md)。

## 3. 训练配置

官方配置（`configs/segmentation/`）：

| 配置 | 模型 | 要点 |
|---|---|---|
| `demo_synthetic.yaml` | toy `simple_segmentation` | 冒烟用，非组件化 |
| `deeplabv3_synthetic.yaml` | `segmentation_model` + `timm_backbone(resnet18, out_indices=[4])` + `deeplabv3_head` | 单尺度头，无 neck |
| `segformer_mit_synthetic.yaml` | `segmentation_model` + `mit_backbone` + `segformer_head` | 多尺度头，官方推荐起点 |
| `swin_unet_synthetic.yaml` | `swin_unet`（Swin encoder + `swin_unet_decoder` 跳连） | 整体模型，`d_model` 对齐骨干 |
| `configs/examples/dvx_segmentation.yaml` | `mit_backbone` + `segformer_head` | DVX 真实数据模板（`data.spec` 为占位路径） |

```bash
python tools/train.py --config configs/segmentation/segformer_mit_synthetic.yaml \
  --work-dir /tmp/seg_demo --force
python tools/train.py --config configs/examples/dvx_segmentation.yaml \
  --cfg-options data.spec=/abs/path/seg/dvx_dataset.yaml --work-dir /tmp/dvx_seg --force
```

更多头按同样结构替换 `model.head.type`（`unet_decoder`、`fcn_head`、`psp_head`、`upernet_head`、`deeplabv3plus_head`、`seg_head`、`bisenet_head`、`segformer_v2_head`、`segformer_v3_head`；多尺度头自动注入 `in_channels_list`，不要手写）。**U-Net 解码器**最小可训练装配（示例为最小形态，无官方 YAML；已按此片段实跑 1 epoch）：

```yaml
model:
  type: segmentation_model
  num_classes: 3
  backbone: {type: sequential_backbone, features_only: true, stages: [
    {type: conv_norm_act, in_channels: 3, out_channels: 16, stride: 2},
    {type: conv_norm_act, in_channels: 16, out_channels: 32, stride: 2},
    {type: conv_norm_act, in_channels: 32, out_channels: 64, stride: 2}]}
  head: {type: unet_decoder, num_classes: 3}
loss: {type: cross_entropy, ignore_index: 255}
data: {dataset: synthetic, image_size: 64, num_samples: 8, val_samples: 4}
```

**`segformer_v3_head` 没有官方 YAML**，且其 overlap patch embed 要求每层特征 ≥4×4（输入过小时 `RuntimeError`），最小可运行形态（示例为最小形态，输入 128）：

```python
import torch
from dvisionix.models import build_model
model = build_model({"type": "segmentation_model", "num_classes": 4,
    "backbone": {"type": "mit_backbone", "embed_dims": [32, 64, 128, 256], "depths": [1, 1, 1, 1]},
    "head": {"type": "segformer_v3_head", "num_classes": 4, "d_model": 64}})
out = model(torch.randn(2, 3, 128, 128))     # (2, 4, 128, 128)
```

`SegmentationModel` 行为（`C-MOD-18`）：多尺度头吃特征列表、单尺度头吃最后一层；`upsample=True` 时把 logits 双线性插值回输入尺寸；head 返回 dict（full 模式）时**原样透传**，此时 `model.decode(preds, image_hw, ...)` 委托给 head 的 `decode`。

## 4. 默认损失、指标与监控键

- `SegmentationTask` 默认 `CrossEntropy(ignore_index=255)`，默认指标 `mIoU` + `pixel_accuracy`（`get_preset_metrics("segmentation", num_classes, ignore_index=255)`）；可选损失 `dice` / `combined_segmentation`（均已支持 `ignore_index`）。
- 历史 CSV 键（已验证）：`val_loss`、`val_mIoU`、`val_pixel_accuracy`（`train_*` 另有 `train_acc` 等）。`checkpoint.monitor` 默认 `val_loss`；按 mIoU 选 best 需显式 `monitor: val_mIoU, mode: max`，monitor 键不存在会静默失效（`DR-TRAIN-03`）。
- 损失/指标里的 `ignore_index` 与数据 spec 的 `ignore_index` 是**两处配置**，不会自动联动。

## 5. 口径警示（会直接影响结论）

- **`__background__` 计入 mIoU**：`MeanIoU` 对“并集非空”的所有类取均值，包含 0 号背景类；工业数据背景占比高时，背景 IoU 接近 1 会把 mIoU 拉高，而前景可能完全没学会。数值示例：99 个背景像素 + 1 个前景像素、模型把全部像素预测成背景 → `mIoU = 0.495`（背景 IoU=0.99、前景 IoU=0），看起来“接近 50 分”实际前景全错。报告 mIoU 时必须同时给 per-class IoU 与前景类均值（`per_class=True`），并与 Cityscapes/ADE20K 口径说明是否含背景（`BUG-014`）。
- **DVX 栅格化不消费 `spec.ignore_index`**：掩码背景固定 0，`ignore_index` 目前只校验与展示（`BUG-014`）；若真实数据有 void 像素，必须让数据侧真的产出 255（或调整损失/指标的 `ignore_index`），否则“忽略”空转。训练配置请与 spec 的 `ignore_index` 人工保持一致（`LIM-007`）。
- **分割 spec 必须自带 0 号 `__background__`**：v2.0.2 起 `load_spec` 强制 `classes[0] == "__background__"`，存量外部 spec 不迁移就加载报 `DatasetSpecError`；`init_dataset` 新草稿会自动补（`BUG-009` 已修复）。背景像素被当 0 号前景类的语义错误已由该校验兜住。
- **`val_loss` 是像素 CE**，与 mIoU 不同向；早停/选 best 用哪个键要先想清楚。

## 6. MaskFormer / Mask2Former（实例 / 全景）

- `MaskFormerHead` 默认 `output_mode="semantic"`（返回 `(B,C,H,W)` 张量，可直接用 `SegmentationTask` 训练）；`output_mode="full"` 返回 dict `{pred_logits, pred_masks, semantic_logits}`。`Mask2FormerHead` 默认 `output_mode="full"`，且要求 `SegmentationModel` 透传 dict。
- full 模式训练用 `MaskFormerTask`（`MaskFormerLoss` 匈牙利 mask 匹配 + mask AP；`panoptic=True` 时另算 PQ/SQ/RQ），**只能编程式构建**：没有配置驱动入口（`LIM-015`），DVX 也不产出 `instance_segmentation`/`panoptic_segmentation` 数据，需要自定义 Dataset 提供 `instance_masks`/`instance_labels`（或退化用语义 mask）。
- `model.decode(preds, image_hw, score_threshold, mask_threshold, max_detections)` 走 head 的薄桥接 → `models/postprocess.py::maskformer_decode`；注意：
  - `maskformer_decode` **不消费 `image_hw`**（参数只为统一契约保留），返回的 mask 是 `pred_masks` 的**特征分辨率**，不是原图尺寸；需要原图尺寸时调用方自行 `F.interpolate(..., mode="nearest")`。`MaskFormerTask.validation_step` 的做法是把 GT 对齐到预测分辨率（而非放大预测）。
  - 推理侧 `SegmentationPredictor` 只做 `preds.argmax(1)`，遇到 full 模式的 dict 输出直接 `AttributeError` → `tools/infer.py` 不可用（`BUG-044`），实例/全景推理目前只能自己写后处理。
- 已知语义缺陷：Mask2Former 只用 PixelDecoder 最细层（其余 FPN 为死参数，`BUG-024`）、全背景 mask 的 `-inf` 注意力可能 NaN（`BUG-026`）、两者 `semantic_logits` 语义不一致（`BUG-027`）；对比实验前先看这些。

## 7. 推理与导出

```bash
python tools/infer.py --config configs/segmentation/segformer_mit_synthetic.yaml \
  --checkpoint /path/run/checkpoints/best.pt --input ./samples --output ./out/seg --trusted --save-vis
python tools/export.py --config configs/segmentation/segformer_mit_synthetic.yaml \
  --checkpoint /path/run/checkpoints/best.pt --output ./out/seg.onnx --verify --trusted
```

- 语义分割推理输出原图尺寸的 `int64` mask（先 `argmax` 再最近邻回原图，不产生类别混合值）；结果写 `<stem>.json`（mask 为嵌套 list，高分辨率文件大，`LIM-013`）。
- 导出 ONNX 的是 `forward` 的 logits（不含 argmax/上采样后处理，`LIM-012`）；letterbox/padding 反变换不完整（`BUG-043`），预处理请用纯 resize。
- `MaskFormer`/`Mask2Former` full 模式**不要**走 `tools/infer.py`（`BUG-044`）；导出前也需确认 `forward` 的 dict 输出能否被目标后端消费。
- 完整协议见 [12-inference.md](12-inference.md)、[13-export-deployment.md](13-export-deployment.md)；数据侧见 [04-datasets.md](04-datasets.md)。

## 8. 相关文档

- [contracts/04-models.md](../contracts/04-models.md)（`C-MOD-18`、`C-MOD-08`）、[contracts/03-data.md](../contracts/03-data.md)、[contracts/06-metrics.md](../contracts/06-metrics.md)
- [domain/coordinates-and-masks.md](../domain/coordinates-and-masks.md)（`DR-BOX-06/07`）、[domain/data-semantics.md](../domain/data-semantics.md)（`DR-DATA-*`）
- [07-custom-tasks.md](07-custom-tasks.md)、[08-task-detection.md](08-task-detection.md)、[06-custom-components.md](06-custom-components.md)
- 已知缺陷：[todo/bugs.md](../todo/bugs.md)；未实现能力：[todo/unimplemented.md](../todo/unimplemented.md)；状态数字见 [todo/status.md](../todo/status.md)
