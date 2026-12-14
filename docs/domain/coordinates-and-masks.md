# 坐标与掩码规则（coordinates-and-masks）

> 状态: 生效
> 受众: agent
> 更新触发: 修改 `Sample` 字段语义、几何 transforms、检测头输出契约、`decode` 输出、mask 的 dtype/背景/ignore 语义、颜色约定或 collate 时必须同步本页
> 相关: `DR-BOX-01`–`DR-BOX-09`、`ADR-0009`、`ADR-0012`、`ADR-0013`、`ADR-0015`、`BUG-008`/`014`/`043`（fixed）、`BUG-045`（fixed）、`BUG-059`（open）、[docs/README.md](../README.md)

这些规则此前只散落在代码注释、docstring 与历史计划里。违反它们的代码通常**不会崩**，而是静默产出错位的框、错误的掩码或不可比的指标。本页把「哪一层用什么坐标」讲清楚，并给出每条规则的可执行判断与证据。

## 1. 规则总表

### 1.1 先分清三层坐标语义（读规则前必看）

| 层 | 表示（唯一合法形式） | 产生处 | 消费处 |
|---|---|---|---|
| 数据 / transform 层 | `boxes`: numpy `float32 (N,4)` **xyxy 绝对像素**；`labels`: numpy `int64 (N,)`；`mask`: numpy `int64 (H,W)`，背景由数据集定义 | 解析器 / `DVXDataset` / 几何 transforms | collate、Task、loss、指标 |
| 模型 head 输出 | **按家族不同**：DETR/DINO/RT-DETR 系 = `(B,Q,4)` **归一化 cxcywh**，`logits` 含背景类；YOLO 系 = 每层 `ltrb / stride`；FCOS 系 = 每层 `log(距离 / stride)` + center-ness；其余头各自定义 | 各 `models/heads/*` 的 `forward` | 各模型自己的 loss / `decode` |
| `decode` 输出 | 每图一份：像素 **xyxy** 的 `boxes_list`、`scores_list`、`labels_list`（list 长度 = batch）；入参必须带 `image_hw` | 各 detector 的 `decode()` | `DetectionTask.validation_step`、`Inference` |

三层之间**只能**通过「模型头的 loss/decode」转换，禁止在数据层预先把框归一化、也禁止让 head 直接输出像素 xyxy 之外的第三方格式。

两个容易忽略的边界条件：

- `decode` 的像素 xyxy **允许**取到 `img_w`/`img_h`（含边界），因此消费方负责最终 clip（`inference/predictors.py:420-436`）；数据层则要求 `x1<=x2<=W`、`y1<=y2<=H`，两者不是同一约束。
- `image_hw` 指的是**模型实际看到**的图像尺寸（即预处理/几何变换之后的尺寸），不是原图尺寸；推理侧反变换靠 `PreprocessMeta`/`meta["scale"]` 完成。`BUG-043` fixed@b73e63f 起 `PreprocessMeta` 增加 `pad_left`/`pad_top`，`BoxSyncPad` 把实际 padding 偏移与 scale 写回 `sample["meta"]`，反变换先减 offset 再除 scale（无 padding 时 offset=0，历史结果不变）。
- **归一化单一来源（`BUG-045` fixed@61fc886）**：内存图像保持 RGB；`data.mean/std` 经 `resolve_normalization`（`None` → ImageNet；非法 `ConfigError`）→ 内置 Task 的 `build_transforms(train=..., image_size=..., mean=, std=)` → 三个预设 pipeline 的 `ImageNormalize`；推理 `PreprocessPipeline(spec)` 与导出 sidecar/metadata 使用同一解析结果。旧 checkpoint/配置未记录归一化时回退 ImageNet；自定义 `mean/std` 现真正影响训练/导出/推理（此前仅 sidecar 读取）。

### 1.2 常见误用（这些写法违反了本页规则）

| 误用 | 实际后果 | 应改为 |
|---|---|---|
| 在 dataset 里把框除以 255 或除以 image_size | 几何变换把归一化值当像素坐标，框缩成一团 | 数据层保持像素 xyxy，归一化只发生在 head 的 loss/decode |
| 用 `ImageResize`（非 box_sync）缩放检测样本 | 图像变了、框没变 | `BoxSyncResize`（`DR-BOX-02`） |
| 检测 `DataLoader` 依赖 PyTorch 默认 collate | 第一个 batch 崩 | 显式 `collate_fn=ds.collate_fn`（`DR-BOX-09`） |
| 把分割 `ignore_index` 配成 `-100`（或分类配成 255） | ignore 永不命中/背景被当类别 | 分类 -100、分割 255 各用各的（`DR-BOX-06`） |
| 在 transforms 里再 `astype(np.float32)/255` 一次 | 与 `ImageNormalize` 叠加，数值不可逆 | 一条管线只保留一次归一化（`DR-BOX-08`） |

### 1.3 规则总表

| ID | 规则（可执行判断） | 原因 | 代码位置 | 检查方式 | 状态 |
|---|---|---|---|---|---|
| `DR-BOX-01` | 数据层 boxes=float32 xyxy/labels=int64 一一对应 | 统一数据层坐标，避免 transform 静默错位 | `data/sample.py:13-15`；`data/dvx_dataset.py:371-387` | `tests/test_data/test_dvx_parsers.py`、`tests/test_data/test_transforms.py` | 生效 |
| `DR-BOX-02` | 几何变换必须同步 image/boxes/mask，并同步过滤退化框 | 只改图像不改框会让标签与像素错位 | `data/transforms/geometric.py:23-52,92-166,169-212,214-295` | `tests/test_data/test_transforms.py` | 生效 |
| `DR-BOX-03` | 裁剪 on_small=error；检测训练管线先 1.1× resize 再裁 | 否则随机裁剪退化成恒等、增强失效 | `data/transforms/geometric.py:55-87,183-209`；`data/transforms/__init__.py:123-133` | `tests/test_data/test_transforms.py`（detection pipeline 用例） | 生效 |
| `DR-BOX-04` | decode 输出像素 xyxy 且首两个位置参数为 (preds, image_hw) | 推理/验证/指标都按像素 xyxy 消费 | `models/detectors/base.py:96-140`；`tasks/detection.py:84-90` | `tests/test_model_contracts.py` | 生效 |
| `DR-BOX-05` | 头坐标格式按家族分层，decode 与 head 必须成对 | 归一化/stride 语义只在成对实现内自洽 | `heads/detection/detr.py:19-22`、`heads/detection/yolo.py:16-20`、`heads/detection/fcos.py:19-21` | `tests/test_models/test_decode_correctness.py` | 生效 |
| `DR-BOX-06` | mask=int64；分类 ignore=-100 与分割 ignore=255 两套语义不得混用；**分割 spec 的 `classes[0]` 必须是 `__background__`**；分割 void 像素必须以 `spec.ignore_index` 栅格化，并**被损失/指标按同一 `spec.ignore_index` 过滤**；背景类是否计入 mIoU 由 `exclude_classes`/`exclude_background` 报告口径决定（默认计入，Cityscapes 口径显式排除） | 混用会把背景当类别或把类别当忽略；背景类错位会让背景像素被当 0 号前景类；void 不落地会让 `ignore_index` 空转；数据侧与 loss/指标使用不同 ignore_index 会让 void 被当类别参与 CE/mIoU，`-1` 更会非法 | `models/losses/classification.py:19-33`；`models/losses/segmentation.py:21-30`；`metrics/segmentation.py:60-275`；`data/spec/schema.py:61,194-213,459-466`；`data/dvx_dataset.py:185-199,274-304`；`training/tasks/segmentation.py:46-73`；`metrics/presets.py:74,120,219`；`data/transforms/labels.py:75-78` | `tests/test_data/test_seg_background.py`、`tests/test_data/test_seg_ignore_index.py`、`tests/test_metrics/test_seg_ignore_background.py` | **待修（`BUG-059` open，P1）**：默认 255 链路已生效（`BUG-009` fixed@751da65、`BUG-014` fixed@971fa13）；但**自定义 `spec.ignore_index` 未贯通**——数据侧按 spec 栅格化，loss/指标仍默认 255，`ignore_index=-1` 在 `MaskToTensor` 首个样本即 `ValueError`，训练入口无一致性校验/注入 |
| `DR-BOX-07` | DVX 栅格化：背景=0、int64、按需生成；分割 spec 强制 0 号背景类；`ignore_segments`（`parse.labelme.void_labels` 命中）以 `spec.ignore_index` **覆盖**类别多边形（void 优先、后写覆盖先写；无 void 标注时不出现 ignore 像素） | 常驻掩码会吃掉内存；背景语义必须唯一；void 不落地会让 ignore 空转 | `data/parsers/rasterize.py:43-139`；`data/dvx_dataset.py:185-199,274-304`；`data/spec/schema.py:61,194-213,459-466` | `tests/test_data/test_dvx_dataset.py`、`tests/test_data/test_seg_ignore_index.py`、`tests/test_data/test_seg_background.py` | 生效（`BUG-009` fixed@751da65、`BUG-014` fixed@971fa13）；**下游缺口**：loss/指标对自定义 `spec.ignore_index` 的贯通待修 → `BUG-059` open |
| `DR-BOX-08` | 内存图像 RGB；单条管线只做一次归一化；**归一化参数单一来源**：`data.mean/std` → `resolve_normalization` → 内置 Task `build_transforms(mean=, std=)` → 预设 `ImageNormalize` → `PreprocessSpec.from_pipeline` → 导出 sidecar / 推理 `PreprocessPipeline(spec)`；默认 ImageNet；旧 checkpoint/配置无记录回退 ImageNet；非法 `mean/std` 构建期 `ConfigError` | BGR/RGB 混淆让预训练权重复现失效；重复归一化不可逆；sidecar/推理与训练归一化不一致会导致部署精度掉点 | `data/base.py:98-117`；`data/sample.py`（`IMAGENET_MEAN/STD` 唯一定义）；`data/transforms/normalization.py:63-89`（`resolve_normalization`）；`data/transforms/__init__.py:94-178`（预设管线透传 `mean/std`）；`training/tasks/*.py`（`build_transforms(mean=, std=)`）；`inference/preprocess.py:125-173,576-620` | `tests/test_data/test_transforms.py`、`tests/test_inference`、`tests/test_export/test_sidecar_preprocess_consistency.py` | 生效（`BUG-045` fixed@61fc886） |
| `DR-BOX-09` | collate：检测 boxes/labels 变长 list、分割 mask stack；缺省时 `BaseDataset` 回退子类类级 `collate_fn`（解包 staticmethod） | 变长字段不能用默认 collate；实例属性遮蔽类属性会让预设首个 batch 崩溃 | `data/collate.py:16-36`；`data/dvx_dataset.py:390-396`；`data/base.py:77-87` | `tests/test_data/test_data.py`、`tests/test_data/test_preset_collate.py`、E2E 门禁 | 生效（`BUG-008` fixed@b0dd1ee） |

## 2. 规则详情

### DR-BOX-01 数据层 boxes=float32 xyxy/labels=int64 一一对应

| 字段 | 内容 |
|---|---|
| 规则 | 进入 transforms/collate 的检测样本必须是 `boxes: np.float32 (N,4) [x1,y1,x2,y2]`（绝对像素、x1<=x2、y1<=y2）与 `labels: np.int64 (N,)`，两者长度必须相等；空标注写 `(0,4)/(0,)`，不得用 `None`、xywh、归一化或 float64 代替。 |
| 原因 | 数据层与 `decode` 输出统一为像素 xyxy 后，Task/loss/指标/推理反变换才有唯一口径（`ADR-0009` 的语义修复以该口径为前提）。 |
| 代码位置 | 实现：`dvisionix/data/sample.py:13-15`（契约）、`dvisionix/data/transforms/geometric.py:9-10`、`dvisionix/data/dvx_dataset.py:371-387`（`_detection_arrays` 强制 float32/int64 并校验数量）、`dvisionix/data/parsers/labelme.py:322-334`（min/max 转 xyxy）。消费/守护：`dvisionix/data/transforms/geometric.py:23-38`、`dvisionix/data/transforms/labels.py:28-38`（`BoxesToTensor` 固定 dtype）。 |
| 检查方式 | `tests/test_data/test_dvx_parsers.py`、`tests/test_data/test_dvx_dataset.py`、`tests/test_data/test_transforms.py`；代码断言见 `_detection_arrays` 与 `_validate_boxes_labels`。 |
| 违反后果 | 标签与框错位或坐标被当成归一化值，loss 正常下降但 mAP 无意义。 |
| 关联 | `DR-BOX-02`、`DR-BOX-05`；契约见 `docs/contracts/03-data.md`。 |

### DR-BOX-02 几何变换同步 image/boxes/mask 且退化框同步过滤

| 字段 | 内容 |
|---|---|
| 规则 | 任何几何变换必须「同一参数」作用于 `image`、`boxes`、`mask`（mask 用最近邻），并在变换后丢弃 w<=0 或 h<=0 的退化框，同时用同一布尔掩码裁剪 `labels`；入口发现 boxes/labels 长度不一致必须立即报错而不是继续处理。 |
| 原因 | 历史上靠「看起来正常」的错误样本静默污染训练；退化框同步过滤与数量校验是 `ADR-0009` 的基础不变量。 |
| 代码位置 | 实现：`dvisionix/data/transforms/geometric.py:102-136`（resize+clip）、`149-164`（hflip）、`187-209`（crop）、`214-295`（pad、含 `pad_left`/`pad_top` 与 meta 写回）。消费/守护：`data/transforms/geometric.py:23-38`（数量校验）、`41-52`（`_filter_invalid_boxes`）、`data/transforms/__init__.py:129-133`（检测预设按序组合）。 |
| 检查方式 | `tests/test_data/test_transforms.py` 的 `test_geometric_crop_keeps_image_boxes_mask_in_sync`、`test_mismatched_boxes_and_labels_raise`、`test_box_sync_resize_with_mask`。 |
| 违反后果 | 框与像素错位、mask 与标签错位；检测/分割指标不可比。 |
| 关联 | `DR-BOX-03`、`DR-BOX-04`；`BUG-043`（fixed：padding 偏移写回 meta，反变换可逆）。 |

### DR-BOX-03 裁剪 on_small=error、检测管线先 1.1× resize

| 字段 | 内容 |
|---|---|
| 规则 | `RandomCrop`/`CenterCrop`/`BoxSyncRandomCrop` 在输入小于裁剪尺寸时默认 `on_small="error"`（`"pad"` 显式选择、`"resize"` 被几何版拒绝）；检测训练预设必须先 `BoxSyncResize(1.1×)` 再 `BoxSyncRandomCrop(目标尺寸)`，否则随机裁剪无效。 |
| 原因 | v1.0.0 检测管线「resize 到目标尺寸 → 同尺寸裁剪」，随机偏移恒为 0，数据增强完全失效（`ADR-0009` D9）；几何版若用 resize 会改变框坐标，必须走 `BoxSyncResize`。 |
| 代码位置 | 实现：`dvisionix/data/transforms/geometric.py:55-87`（`_ensure_crop_size` 三态）、`183-209`（crop 调用）。消费：`dvisionix/data/transforms/__init__.py:123-131`（`resize_to=1.1×` 后 crop）、`:71-85`（分类管线同策略）、`training/tasks/detection.py:29-34`（任务索取 `DetectionTransforms`）。 |
| 检查方式 | `tests/test_data/test_transforms.py` 的 `test_geometric_crop_raises_on_small_input_by_default`、`test_geometric_crop_has_nonzero_and_varying_offsets`、`test_detection_pipeline_training_actually_crops`。 |
| 违反后果 | 增强静默失效（指标偏乐观）、或小图裁剪直接崩溃。 |
| 关联 | `DR-BOX-02`、`ADR-0009`。 |

### DR-BOX-04 decode 输出像素 xyxy + image_hw 入参

| 字段 | 内容 |
|---|---|
| 规则 | `decode(preds, image_hw, score_threshold=..., iou_threshold=..., max_detections=...)` 的前两个位置参数必须是 `preds` 与 `image_hw=(H,W)`，返回 `(boxes_list, scores_list, labels_list)`：每图一条、框为**处理后图像**的像素 xyxy（允许取到边界值 img_w/img_h，由消费方 clip）。 |
| 原因 | 验证、推理、导出三条链路共用该契约，否则「验证正确、推理错位」这类偏差无法被发现；`tests/test_model_contracts.py` 的引入正是因为 v1.0.0 无强制门禁（`ADR-0009`）。 |
| 代码位置 | 实现：`dvisionix/models/detectors/base.py:96-140`（`decode` 签名 + `detr_decode` 归一化→像素）、`detectors/fcos.py:69-143`、`detectors/yolo.py:59-126`（clamp 到 img_w/img_h）、`detectors/dino.py:41-50`。消费/守护：`training/tasks/detection.py:84-90`（无条件传 3 个阈值关键字）、`inference/predictors.py:411-436`（反变换回原图像素）、`tests/test_model_contracts.py:35,77-94`（关键字与参数顺序门禁）。 |
| 检查方式 | `tests/test_model_contracts.py`（全部已注册检测器参数化）；`tests/test_models/test_decode_correctness.py` 用受控输入锁定 (label, box) 对应关系。 |
| 违反后果 | 推理框错位/漏检；mAP 与可视化全部不可信。 |
| 关联 | `DR-BOX-01`、`DR-MODEL-03`；`BUG-043`（fixed：推理反变换先减 padding offset 再除 scale）。 |

### DR-BOX-05 头坐标格式分层（DETR 归一化 cxcywh / YOLO ltrb / FCOS）

| 字段 | 内容 |
|---|---|
| 规则 | 每个 head 的 `forward` 输出格式必须在其 docstring 中声明，并只被**同家族**的 decode/loss 消费：DETR/DINO/RT-DETR 系输出 `(B,Q,4)` 归一化 cxcywh（经 `sigmoid`，logits 含背景）；YOLO 系输出 `ltrb/stride`；FCOS 系输出 `log(距离/stride)` + center-ness。跨家族直接套用 decode 属于违规。 |
| 原因 | 三种表示的语义互不相同（归一化 vs 相对 stride vs log 距离），错配不会报错只会给出错误框；`ADR-0009` 记录的历史缺陷（展平索引互换、DINO 坐标系混用）都源于此。 |
| 代码位置 | 实现：`dvisionix/models/heads/detection/detr.py:19-22,76-78`（归一化 cxcywh）；`heads/detection/dino.py:107-191`（DETR 系 + 去噪分支）；`heads/detection/yolo.py:16-20,45-53`（ltrb/stride）；`heads/detection/fcos.py:19-21,47-57`（log 距离 + center）；`layers/detr_denoising.py:56-61`（归一化 cxcywh）。消费：`models/detectors/base.py:101-140`（`detr_decode` 按 `img_w/img_h` 还原）、`detectors/yolo.py:84`（`ltrb*stride`）、`detectors/fcos.py:98`（`exp(reg)*stride`）。 |
| 检查方式 | `tests/test_models/test_decode_correctness.py`（YOLO/FCOS/RetinaNet 解码语义）；新增家族必须同时补 loss + decode 的成对测试。 |
| 违反后果 | 框位置/尺寸系统性偏移；训练 loss 正常、指标全错。 |
| 关联 | `DR-BOX-04`、`DR-MODEL-03`、`DR-MODEL-13`；`BUG-005`（DINO 去噪目标坐标错误，fixed@52a621b）。 |

### DR-BOX-06 mask=int64 与 ignore 语义（分类 -100 vs 分割 255 不混用；void 与背景报告口径）

| 字段 | 内容 |
|---|---|
| 规则 | 分割 mask 在整条链路上必须是 `int64 (H,W)`；分类任务用 PyTorch 语义 `ignore_index=-100`（`CrossEntropyLoss` 默认），分割任务用像素语义 `ignore_index=255`（`MeanIoU` 等指标默认），两套值不得互相复用；背景像素值由数据集定义（DVX=0），不得与 255 混为一谈。**分割 spec 额外强制 `classes[0] == "__background__"`**（`SEGMENTATION_BACKGROUND_CLASS`）；`parse.labelme.void_labels` 命中的多边形必须以 `spec.ignore_index` 栅格化（void 覆盖类别、后写优先），并在损失/指标里被**同一** `ignore_index` 过滤。**背景类是否计入 mIoU 是报告口径**：默认计入（历史行为不变），`exclude_classes=(0,)` 或 `exclude_background=True` 时从指标聚合中剔除（与 Cityscapes 口径对齐，`BUG-014` fixed@971fa13）。 |
| 原因 | -100 是「不参与分类损失的样本标签」，255 是「不参与分割指标/损失的像素值」。混用会让背景被当成类别参与 mIoU，或让 ignore 永远不命中（`BUG-014`）；0 号非背景会让背景语义整体错位（`BUG-009`）；background 计入与否决定与 Cityscapes 是否可比，必须显式可配而不是隐式。 |
| 代码位置 | 实现：`dvisionix/data/sample.py:15`（mask dtype）、`data/base.py:119-133`（`load_mask`）、`models/losses/classification.py:19-33`（`-100`）、`models/losses/segmentation.py:21-30`（排除 255/越界）、`metrics/segmentation.py:60-275`（`ignore_index` 过滤 + `exclude_classes`/`exclude_background`）、`data/spec/schema.py:59,191-205,411-418`（分割 0 号背景强制 / void 配置）、`data/dvx_dataset.py:185-192,267-300`（`ignore_index` 属性 + void 栅格化）。消费：`metrics/presets.py:61-95`（分割预设默认含背景、`get_preset_metrics` 透传排除参数）、`training/tasks/segmentation.py:48,78`（有效像素掩码）。 |
| 检查方式 | `tests/test_data/test_mask_dtype.py`、`tests/test_data/test_mask_loading.py`、`tests/test_data/test_seg_background.py`、`tests/test_data/test_seg_ignore_index.py`、`tests/test_metrics/test_seg_ignore_background.py`（排除背景/多类/per-class NaN 口径）。 |
| 违反后果 | 背景类被计入 mIoU（指标偏乐观）或 ignore 空转；分割 loss 把 255 当类别报错/错算；0 号非背景导致背景像素被当 0 号前景类。修复后默认口径不变，显式开启排除会改变 mIoU（历史含背景 mIoU 偏乐观）。**P2 后未决**：默认 255 链路已生效；若 spec 把 `ignore_index` 改为非 255（如 `-1`），数据侧 void 值未被 loss/指标过滤（`-1` 还会在 `MaskToTensor` 首个样本 `ValueError`），训练入口无构建期一致性校验 → **`BUG-059` open（P1）**；修复前自定义非 255 `ignore_index` 不可用。 |
| 关联 | `DR-BOX-07`、`DR-DATA-01`；`BUG-014`（fixed@971fa13）、`BUG-009`（fixed@751da65）、`BUG-059`（open）、`ADR-0012`、`ADR-0013`。 |

### DR-BOX-07 DVX 栅格化背景=0、int64、按需生成、void 覆盖

| 字段 | 内容 |
|---|---|
| 规则 | DVX 分割样本的 mask 由 `SampleRef.segments/segment_labels` 在 `__getitem__` 时用 `polygons_to_mask(..., background=0)` 生成 `(H,W) int64`；尺寸取 `ref.image_size`（labelme 的 imageHeight/Width，缺失才读图并告警）；构造期不得预生成整个 split 的 mask。**分割 spec 必须声明 `classes[0] == "__background__"`**，保证背景 0 与类别表 0 号一致。`SampleRef.ignore_segments`（`parse.labelme.void_labels` 命中的多边形）必须在类别多边形之后以 `spec.ignore_index` 覆盖（哨兵画布 + 后写覆盖，避免依赖 ignore_index 是否等于某个类别 id；无 void 标注时不写任何 ignore 像素，历史行为不变）。 |
| 原因 | 真实分割数据单张 1K 掩码约 8 MiB，常驻会让 split 级内存爆炸；背景=0 是 `ADR-0004` 的 DVX 数据标准，训练侧指标/损失必须按该语义配置；0 号非背景则「背景=0」与类别表冲突（`BUG-009`）；void 不落地则 Cityscapes 边界/忽略区域被当背景参与训练和 mIoU（`BUG-014`）。 |
| 代码位置 | 实现：`dvisionix/data/parsers/rasterize.py:43-94`（背景默认 0、int32 画布转 int64、越界裁剪）、`data/dvx_dataset.py:267-300`（`_rasterize`：类别多边形 → void 覆盖 `spec.ignore_index`）、`:185-192`（`ignore_index` 属性）、`data/spec/schema.py:191-205`（`void_labels` 默认/校验）、`:411-418`（0 号背景强制）。消费：`metrics/segmentation.py:60-275`、`training/tasks/segmentation.py:78`。 |
| 检查方式 | `tests/test_data/test_dvx_dataset.py`（按需栅格化）、`tests/test_data/test_seg_ignore_index.py`（`void_labels` 默认/覆盖、scan `ignore_segments`、无 void 时与旧行为一致）、`tests/test_data/test_seg_background.py`。 |
| 违反后果 | 内存爆炸；或 `spec.ignore_index` 以为生效实则空转，mIoU 口径错误；背景被当 0 号前景类；边界/忽略区域被当有效像素参与训练。**下游缺口**：本规则只保证数据侧按 `spec.ignore_index` 栅格化；loss/指标默认仍 255，自定义值未贯通（`BUG-059` open）。 |
| 关联 | `DR-BOX-06`、`DR-DATA-01`、`DR-DATA-07`；`BUG-014`（fixed）、`BUG-009`（fixed）、`BUG-059`（open）、`ADR-0012`、`ADR-0013`。 |

### DR-BOX-08 内存图像 RGB、单管线单归一化

| 字段 | 内容 |
|---|---|
| 规则 | 进入 transforms 的 `image` 必须是 numpy `uint8 (H,W,C)` **RGB**（`BaseDataset.load_image` 负责把 cv2 的 BGR 转 RGB）；每条 pipeline 只允许出现一个 `ImageNormalize`（`provides_normalization=True`）；默认均值为 RGB 顺序 ImageNet；**显式 `data.mean/std` 必须经 `resolve_normalization`（长度 3、有限数值、`std>0`，否则 `ConfigError`）解析后由内置 Task `build_transforms(mean=, std=)` 透传到预设 pipeline**，并沿 `PreprocessSpec.from_pipeline` → 导出 sidecar/metadata → 推理 `PreprocessPipeline(spec)` 同源；训练、sidecar 与推理不得各自读配置/硬编码。 |
| 原因 | 预训练权重按 RGB 训练；BGR 输入静默降低精度且无报错。重复归一化（例如预处理后又归一化一次）会破坏数值，且无法从日志发现；sidecar/推理与训练归一化不一致会让部署结果不可复现或掉点（`BUG-045`）。 |
| 代码位置 | 实现：`dvisionix/data/base.py:98-117`（cv2 BGR→RGB）、`data/sample.py`（`IMAGENET_MEAN`/`IMAGENET_STD` 唯一定义）、`data/transforms/image.py:196-223`（`ImageNormalize`）、`data/transforms/normalization.py:63-89`（`resolve_normalization` 唯一入口）；消费/守护：`data/transforms/__init__.py:94-178`（预设管线 `mean/std` 透传与恰好一次归一化）、`training/tasks/*.py`（`build_transforms(mean=, std=)`）、`inference/preprocess.py:125-173,576-620`（`resolve_preprocess_spec_from_config` / `PreprocessPipeline(spec)`）、`tools/export.py:143-190`（`resolve_export_spec`）。 |
| 检查方式 | `tests/test_data/test_transforms.py` 的 `test_normalize_provides_flag`/`test_pipeline_propagates_normalization_flag`；`tests/test_export/test_sidecar_preprocess_consistency.py`（自定义 `data.mean/std` 下训练 transforms/sidecar/推理 pipeline 一致）；`tests/test_inference` 的预处理一致性用例。 |
| 违反后果 | 指标下降但无报错；导出 sidecar 与训练实际归一化不一致时部署结果不可复现（`BUG-045` fixed@61fc886 前：sidecar 读 `data.mean/std` 而训练实际用 ImageNet 默认值）。旧 checkpoint/配置未记录归一化时回退 ImageNet（`TD-046`）。 |
| 关联 | `DR-ART-07`、`C-INF-01/03`、`C-DATA-05`；`BUG-045`（fixed@61fc886）、`TD-046`。 |

### DR-BOX-09 collate 约定（检测 boxes/labels 变长 list、分割 mask stack）。

| 字段 | 内容 |
|---|---|
| 规则 | 检测样本的 `boxes`/`labels` 是变长字段：collate 必须 stack `image`、把 `boxes`/`labels` 保留为 **list**（每个元素一条样本的数组）；分割 `mask` 同尺寸可直接 stack 为 `(B,H,W)` 并保持 long；数据集必须在 `collate_fn` 上暴露正确函数。`BaseDataset.__init__` 的显式 `collate_fn` 参数优先，缺省时回退子类**类级**属性（`type(self)` 走描述符并解包 `staticmethod`），不得用实例属性 `None` 遮蔽类属性。 |
| 原因 | 默认 collate 遇到 shape 不同的 numpy/tensor 会抛错或产生错误堆叠；`Sample` 契约规定这两类任务的字段形态不同；实例属性遮蔽会让预设数据集的检测/分割首个 batch 直接崩（`BUG-008`）。 |
| 代码位置 | 实现：`dvisionix/data/collate.py:16-36`（`detection_collate`/`segmentation_collate`）、`data/dvx_dataset.py:390-396`（按 `data_type` 返回 collate）、`:126-131`（显式传给 `BaseDataset`）、`data/base.py:77-87`（类级回退 + staticmethod 解包）。消费：`tools/train.py:222-235`（`collate_fn=getattr(ds, "collate_fn", None)`，修复后能取到预设类级函数）。 |
| 检查方式 | `tests/test_data/test_data.py`、`tests/test_data/test_dvx_dataset.py`、`tests/test_data/test_preset_collate.py`（类级回退/显式优先/检测预设 batch/分割预设 mask）；E2E 门禁 `tests/test_e2e_configs.py` 会真实取 batch。 |
| 违反后果 | 检测/分割第一个 batch 直接崩；预设数据集 `collate_fn` 被实例属性遮蔽时 `getattr` 拿到 `None`（`BUG-008` fixed@b0dd1ee，勿回退为「总是写实例属性」）。 |
| 关联 | `DR-DATA-10`；`BUG-008`（fixed）、`ADR-0012`。 |

## 3. 与其他规则的关系

- **上游（数据层）**：`DR-DATA-01`（classes→label id）、`DR-DATA-02`（data_type 决定样本字段）、`DR-DATA-09`（空标注=负样本）。坐标/掩码规则以它们产出的字段为前提。
- **下游（模型/训练）**：`DR-MODEL-03`（decode 统一契约）、`DR-MODEL-05`（`needs_batch`）、`DR-BOX-05`。改动头输出格式时必须同时改 decode/loss 与 `DR-BOX-04` 的守护测试。
- **产物/推理**：`DR-ART-07`（导出 sidecar 的预处理元数据必须与训练一致）、`DR-BOX-08`；推理反变换的 padding 语义见 `07-inference.md` 的 `C-INF-02`/`C-INF-10`。
- **冲突处理**：若代码与上述规则冲突，以本页 + `tests/` 为准开 `BUG-xxx`，修代码或经 ADR 改规则；不得让旧文档（如 `docs/data.md`、`docs/detection.md`）与本页并存两种口径。
- **历史说明**：v1.1 的坐标类缺陷（裁剪增强失效、展平索引互换、归一化缺失）已修复，见 `ADR-0009`；v2.0.2 正确性批次修复了 DINO 去噪目标（`BUG-005` fixed@52a621b）、分割背景类（`BUG-009` fixed@751da65）与预设 collate 遮蔽（`BUG-008` fixed@b0dd1ee），见 `ADR-0012`；v2.1 P1 批次修复了 collate 之外的本页相关部分——`DR-BOX-06/07` 的 void `ignore_index` 空转与背景类报告口径（`BUG-014` fixed@971fa13）、padding/letterbox 反变换元信息（`BUG-043` fixed@b73e63f），见 `ADR-0013`。修复后**默认口径不变**（分割指标默认含背景、无 void 标注时行为不变），显式开启排除/void 会改变指标口径。
- **P2 批次（`ADR-0015`，未发版）**：`DR-BOX-08` 升级为「归一化单一来源」——`data.mean/std` 经 `resolve_normalization` 真正进入训练/导出/推理（`BUG-045` fixed@61fc886；旧 checkpoint/配置未记录回退 ImageNet，历史自定义 mean/std 训练/部署结论不可比）；geometry/padding/letterbox 语义未变（`BUG-043` 仍生效）；`DR-BOX-06` 因自定义 `spec.ignore_index` 未贯通 loss/指标而标**待修**（`BUG-059` open，P1 暂缓；默认 255 链路有效）。
