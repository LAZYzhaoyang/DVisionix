# 语义分割与实例/全景分割（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: 修改分割数据/mask 语义、分割头装配、默认损失与指标、MaskFormer full 模式或推理/导出行为时（改 `dvisionix/models/heads/segmentation/`、`dvisionix/models/losses/segmentation.py`、`dvisionix/metrics/segmentation.py`、`configs/segmentation/` 必须同步本页）
> 相关: [contracts/04-models.md](../contracts/04-models.md)（`C-MOD-18`）、[contracts/03-data.md](../contracts/03-data.md)、[domain/coordinates-and-masks.md](../domain/coordinates-and-masks.md)、`DR-BOX-06`、`DR-BOX-07`、`BUG-009`、`BUG-014`、`BUG-024`、`BUG-026`、`BUG-027`、`BUG-038`、`BUG-039`、`BUG-043`、`BUG-044`、`BUG-048`、`BUG-052`、`BUG-059`、`LIM-006`、`LIM-013`、`TD-037`、`TD-045`、`TD-053`、[todo/bugs.md](../todo/bugs.md)、[todo/status.md](../todo/status.md)、[todo/real-data-audit.md](../todo/real-data-audit.md)

本页讲语义分割的**数据 → 训练 → 指标口径**，以及实例/全景分割（MaskFormer/Mask2Former）的现状与缺口。mask 的 dtype/背景/ignore 语义以 [domain/coordinates-and-masks.md](../domain/coordinates-and-masks.md) 的 `DR-BOX-06/07` 为权威；组件模板见 [06-custom-components.md](06-custom-components.md)。

## 1. 你能做什么

- 语义分割：SegFormer / SegFormerV2 / SegFormerV3 / U-Net / DeepLabV3(+) / FCN / PSP / UPerNet / BiSeNet / Swin-UNet 等头与任意多尺度骨干组合，配置驱动训练并输出 mIoU / 像素准确率。
- 实例/全景分割：`MaskFormerHead` / `Mask2FormerHead` 的 `output_mode="full"` 输出 query 级 mask，配 `MaskFormerTask` + mask AP / PQ（**仅编程式**，无配置驱动入口，`LIM-015`）。

不适用：实例/全景分割没有配置驱动训练入口（`LIM-015`）；检索有自己的内置任务/评价/R1 精确索引与 R2 身份采样/度量目标（R1/R2 已按获批范围独立通过，task-29 R2 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`；见 [16-retrieval.md](16-retrieval.md)）；v1 `seg_mode: query` 已随 v1 键退出；分割结果 JSON 未压缩（`LIM-013`）。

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
version: 2
name: my_seg
root: ./data/my_seg
media: {type: image}
source:
  format: labelme
  layout: labelme
  labelme:
    shape_types: [polygon]            # 必填；语义分割仅多边形
    ignore_labels: [__ignore__, __background__]   # 同名形状丢弃，背景由栅格化 background=0 表达
    void_labels: [__ignore__]         # void 多边形以 semantics.ignore_index 覆盖
semantics:
  annotations: [polygon]
  ignore_index: 255                   # void 像素值（训练侧 loss/指标需对齐）
classes: [__background__, road, sky]   # 0 号必须固定为 __background__（load_spec 强制）
splits:
  type: group_ratio
  ratios: {train: 0.8, val: 0.2}
  seed: 42
  stratify: none
```

- labelme 分割**只保留 polygon**（`source.labelme.shape_types: [polygon]`），矩形计入跳过数。
- **尺寸不一致默认拦截（`BUG-052` 语义保留）**：labelme 的 `imageWidth/Height` 与图片实际尺寸默认在读取期比对（v2 `source.labelme.image_size_check` 默认 `error`），不一致抛 `AnnotationError`；`check_dataset` 强制审计并 exit 1（见 [04-datasets.md](04-datasets.md) §4.2）。
- mask **按需栅格化**：`__getitem__` 时由 `segments`/`segment_labels` 生成 `int64` 掩码，背景填 0、后写多边形覆盖先写、坐标先 clip 再四舍五入；不缓存整 split 掩码（`DR-BOX-07`）。
- 类别表顺序就是 label id：**`classes[0]` 必须固定为 `__background__`**（v2.0.2 起 `load_spec` 强制，否则抛 `DatasetSpecError`）；`init_dataset --data-type segmentation` 生成草稿时会自动把 `__background__` 补到 0 号并去重（`BUG-009` 已修复）。**存量外部 seg spec 需要迁移**：加载前手工把 `__background__` 移到首位（其余类别相对顺序不变），否则背景像素会被当成 0 号前景类、训练直接报错。
- 训练/验证切分语义与数据体检（`tools/check_dataset.py --spec <spec> --split-preview`）见 [04-datasets.md](04-datasets.md)。

## 3. 训练配置

官方配置（`configs/segmentation/`）：

| 配置 | 模型 | 要点 |
|---|---|---|
| `demo_synthetic.yaml` | `segmentation_model` + `mit_backbone` + `segformer_head`（继承默认配置，仅覆盖 `model.num_classes: 3`） | 冒烟用；内置组件组合，无 timm 依赖 |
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
- **排除背景类的口径（v2.1 起）**：`task: {exclude_background: true}` 让默认指标排除 0 号 `__background__`；也可以在 YAML 里显式配指标（`BUG-030` fixed）：

```yaml
task: {type: SegmentationTask, num_classes: 19, ignore_index: 255, exclude_background: true}
# 等价显式写法（指标自带 exclude_classes / exclude_background）
metrics:
  - {type: mean_iou, num_classes: 19, ignore_index: 255, exclude_background: true}
  - {type: pixel_accuracy, num_classes: 19, ignore_index: 255, exclude_background: true}
```

  `MeanIoU`/`DiceScore` 只把被排除类从逐类均值中剔除（其余类的 TP/FP/FN 仍参与混淆矩阵，把前景预测成背景仍会被惩罚）；`PixelAccuracy` 忽略被排除类的 GT 像素；`per_class=True` 时被排除类的位置返回 `nan`。**默认仍包含背景**以保持历史口径。
- 历史 CSV 键（已验证）：`val_loss`、`val_mIoU`、`val_pixel_accuracy`（`train_*` 另有 `train_acc` 等）。`checkpoint.monitor` 默认 `val_loss`；按 mIoU 选 best 需显式 `monitor: val_mIoU, mode: max`，`checkpoint.monitor`/`early_stopping.monitor` 键不存在仍静默失效（`DR-TRAIN-03`）；`scheduler: reduce_on_plateau` 缺 `monitor` 构建期 `ConfigError`（`BUG-035` fixed）。
- 损失/指标里的 `ignore_index` 与数据 spec 的 `ignore_index` 是**三处配置**（数据侧栅格化、`loss.ignore_index`、指标 `ignore_index`），不会自动联动。**`semantics.ignore_index` 目前只作用于数据侧**（`BUG-059` open）：改成非 255 值时，loss/指标仍按默认 255 过滤，且 `-1` 会被损失/指标拒绝——在修复前保持三处都为 `255`（或显式给 loss/指标写相同值，并避开 `-1`）。

## 5. 口径警示（会直接影响结论）

- **`__background__` 默认计入 mIoU（可排除）**：`MeanIoU` 对“并集非空”的所有类取均值，默认包含 0 号背景类；工业数据背景占比高时，背景 IoU 接近 1 会把 mIoU 拉高，而前景可能完全没学会。数值示例：99 个背景像素 + 1 个前景像素、模型把全部像素预测成背景 → 含背景 `mIoU = 0.495`（背景 IoU=0.99、前景 IoU=0），看起来“接近 50 分”实际前景全错。**报告 mIoU 时必须同时给 per-class IoU 与前景类均值（`per_class=True`），并说明是否含背景**；需要 Cityscapes/ADE20K 口径时显式 `exclude_background: true` 或 `exclude_classes: [0]`（`BUG-014` fixed）。2026-12-15 真实数据审计显示 seg 上「含背景」与「排除背景」的 mIoU 差异显著（数字与 per-class 见 [../todo/real-data-audit.md](../todo/real-data-audit.md)）——默认口径下的结论不能直接当 Cityscapes 口径用。
- **void 像素已真正生效，但 ignore 值不跨配置联动**：`DVXDataset` 把 `source.labelme.void_labels` 命中的多边形栅格化为 `semantics.ignore_index`（默认 255，无 void 标注时不产生该值），分割指标 `update` 与损失都会过滤各自配置的 `ignore_index`（`BUG-014` fixed）；但 `semantics.ignore_index` **只作用于数据侧**（`BUG-059` open），改非 255 值不会自动传给 loss/指标、`-1` 会被拒——在修复前保持三处都为 `255`（`LIM-007` 剩余边界）。
- **分割 spec 必须自带 0 号 `__background__`**：v2 `load_spec` 强制 `classes[0] == "__background__"`；`init_dataset` 新草稿会自动补（`BUG-009` 语义保留）。v1 规格已退出（ADR-0018），旧 seg spec 需按 v2 重写。背景像素被当 0 号前景类的语义错误已由该校验兜住。
- **`val_loss` 是像素 CE**，与 mIoU 不同向；早停/选 best 用哪个键要先想清楚。
- **ADE20K 预设目录布局待修**（`BUG-071` open）：预设按 `images/{split}/…` + `annotations/{split}/…` 约定，与官方解压目录名不一致；用前核对或转 DVX。

## 6. MaskFormer / Mask2Former（实例 / 全景）

- `MaskFormerHead` 默认 `output_mode="semantic"`（返回 `(B,C,H,W)` 张量，可直接用 `SegmentationTask` 训练）；`output_mode="full"` 返回 dict `{pred_logits, pred_masks, semantic_logits}`。`Mask2FormerHead` 默认 `output_mode="full"`，且要求 `SegmentationModel` 透传 dict。
- **Mask2Former 多尺度（v2.1 起，`BUG-024` fixed）**：全部 PixelDecoder 层都进入 memory 与 mask 融合，不再有「其余 FPN 死参数」，DDP 可默认 `find_unused_parameters=false`；输出分辨率契约不变（`pred_masks` 仍是最细尺度分辨率）。代价是 CPU 训练 forward+backward 开销增加（具体数值与决策见 `TD-037`，已获用户接受）。历史 Mask2Former 精度/轨迹不可比。
- **全背景 mask 不再 NaN（v2.1 起，`BUG-026` fixed）**：某个 query 在某一层的预测 mask 全为背景时，该层 `attn_mask` 行回退为全 0（退化为无 mask 注意力），softmax 不再出现 `-inf` 导致的 NaN；混合 query 行为不变。
- **`semantic_logits` 统一为概率图（P2 起，`BUG-027` fixed）**：MaskFormer 与 Mask2Former full 头的 `semantic_logits` 都是**概率图**——值域 `[0,1]`、逐像素类别和为 1（`sum_q softmax(P)[:C] * sigmoid(mask)` 后逐像素归一化，`models/postprocess.py::normalize_semantic_probs`/`maskformer_semantic_probs`）；`pred_masks` 仍是 logits。`output_mode="semantic"` 返回同一概率图，推理 full 模式 `return_probs` 与 `panoptic_decode` 也走同一公式。**行为变更**：MaskFormer 两种模式的 semantic 输出改变；Mask2Former 由未归一化分数改为归一分（mask argmax 不变）；full 模式 `return_probs` 数值改变；**历史 MaskFormer 语义训练/结果不可比**。注意键名仍叫 `semantic_logits`（`TD-053`），下游不要再次 sigmoid/softmax；它是概率不是 logits。
- **PanopticQuality（P2 起，`BUG-038` fixed）**：匹配改为严格 `IoU > 0.5`（边界 0.5 不计 TP、计 FP/FN）；SQ 按 COCO `pq_average` 宏平均——TP=0 的参与类仍计入分母、贡献 0；`PQ/SQ/RQ` 只对 `TP+FP+FN>0` 的类取均值。**历史全景 PQ/SQ/RQ 不可比**。
- **MaskAveragePrecision（P2 起，`BUG-039` fixed）**：曾逐检测常驻全分辨率 bool 掩码、每个 IoU 阈值全量重算；现改为紧致 bbox bool + IoU 矩阵缓存 + bbox 粗筛 + 仅裁剪包围盒局部逻辑与，`0.5/0.75`/自定义阈值复用同一 IoU 矩阵；**指标数值不变**（`+1e-8` 边界兼容旧实现），内存/耗时显著下降（基准数字见 [../todo/status.md](../todo/status.md)，未入 CI 门禁，`TD-045`）。内部 `detections`/`annotations` 不再保存 `"mask"` 键——消费私有属性的外部代码需迁移。
- full 模式训练用 `MaskFormerTask`（`MaskFormerLoss` 匈牙利 mask 匹配 + mask AP；`panoptic=True` 时另算 PQ/SQ/RQ），**只能编程式构建**：没有配置驱动入口（`LIM-015`），DVX 也不产出 `instance_segmentation`/`panoptic_segmentation` 数据，需要自定义 Dataset 提供 `instance_masks`/`instance_labels`（或退化用语义 mask）。训练时注意 `BUG-059`（`semantics.ignore_index` 仅数据侧）与 `BUG-027` 修复后的概率口径。
- `model.decode(preds, image_hw, score_threshold, mask_threshold, max_detections)` 走 head 的薄桥接 → `models/postprocess.py::maskformer_decode`；注意：
  - `maskformer_decode` **不消费 `image_hw`**（参数只为统一契约保留），返回的 mask 是 `pred_masks` 的**特征分辨率**，不是原图尺寸；需要原图尺寸时调用方自行 `F.interpolate(..., mode="nearest")`。`MaskFormerTask.validation_step` 的做法是把 GT 对齐到预测分辨率（而非放大预测）。
  - 推理侧 `SegmentationPredictor` 按输出类型分派（v2.1 起，`BUG-044` fixed）：张量走 `argmax`；dict 走模型自身 `decode`（DDP/compile 包装会自动 unwrap），无 `decode` 的自定义模型回退共享的 `maskformer_decode`。`tools/infer.py` 可直接对 full 模式推理；`Results` 语义为 `mask`=语义类别图、`boxes/scores/labels`=实例；`return_probs` 已统一归一化（概率图）。

## 7. 推理与导出

```bash
python tools/infer.py --config configs/segmentation/segformer_mit_synthetic.yaml \
  --checkpoint /path/run/checkpoints/best.pt --input ./samples --output ./out/seg --trusted --save-vis
python tools/export.py --config configs/segmentation/segformer_mit_synthetic.yaml \
  --checkpoint /path/run/checkpoints/best.pt --output ./out/seg.onnx --verify --trusted
```

- 语义分割推理输出原图尺寸的 `int64` mask（先 `argmax` 再最近邻回原图，不产生类别混合值）；目录输入输出镜像相对目录（`out/<相对目录>/<stem>.json`；单文件/单层目录为 `<stem>.json`），mask 为嵌套 list，高分辨率文件大（`LIM-013`）。Results JSON 带 `schema_version: 1`（`BUG-047` fixed）。
- 阈值优先级 **CLI（`--score-threshold`/`--mask-threshold`/`--max-detections`）> 配置 `task.*` > 预测器默认**（`BUG-047` fixed）；推理预处理归一化来自 `data.mean/std` 同源（`BUG-045` fixed）。`DetectionPredictor` 包装模型边界见 `BUG-065`（分割 `SegmentationPredictor` 已 unwrap）。
- 导出 ONNX 的是 `forward` 的 logits（不含 argmax/上采样后处理，`LIM-012`）；letterbox/padding 反变换已支持（`BUG-043` fixed：`PreprocessMeta` 记录 `pad_left`/`pad_top`，自定义 padding 管线需自己写 meta）。
- `MaskFormer`/`Mask2Former` full 模式已可走 `tools/infer.py`（`BUG-044` fixed）；但导出仍是 `forward` 的 dict 输出，需确认目标后端能消费（`LIM-012`、`TD-039`）。
- **新登记 open（暂缓）**：`BUG-059`（`semantics.ignore_index` 仅数据侧生效）、`BUG-071`（ADE20K 预设目录布局）、`BUG-076`/`BUG-077`/`BUG-078`（真实数据治理/审计，见 [../todo/real-data-audit.md](../todo/real-data-audit.md)）。
- 完整协议见 [12-inference.md](12-inference.md)、[13-export-deployment.md](13-export-deployment.md)；数据侧见 [04-datasets.md](04-datasets.md)。

## 8. 相关文档

- [contracts/04-models.md](../contracts/04-models.md)（`C-MOD-18`、`C-MOD-08`）、[contracts/03-data.md](../contracts/03-data.md)、[contracts/06-metrics.md](../contracts/06-metrics.md)
- [domain/coordinates-and-masks.md](../domain/coordinates-and-masks.md)（`DR-BOX-06/07`）、[domain/data-semantics.md](../domain/data-semantics.md)（`DR-DATA-*`）
- [07-custom-tasks.md](07-custom-tasks.md)、[08-task-detection.md](08-task-detection.md)、[06-custom-components.md](06-custom-components.md)
- 已知缺陷：[todo/bugs.md](../todo/bugs.md)；未实现能力：[todo/unimplemented.md](../todo/unimplemented.md)；状态数字见 [todo/status.md](../todo/status.md)
