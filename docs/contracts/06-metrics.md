# 指标 API 契约（metrics）

> 状态: 草稿
> 受众: agent / 维护者
> 更新触发: 修改 `dvisionix/metrics/` 的公开指标 / 注册名 / `update` 参数 / `compute` 返回结构时**必须**同步
> 相关: `docs/contracts/00-conventions.md`、`05-training.md`、`docs/domain/training-semantics.md`、`BUG-038`/`039`/`040`/`041`（fixed@`c86aed5`/`77b7718`/`387a551`/`fbeb349`）、`TD-045`、`docs/todo/status.md`

本文件规定指标对象的累积式接口、组合容器、预设组合与原子指标签名。指标在训练里的
接入时机（`reset` / `update` / `on_validation_epoch_end` 只调一次、`val_` 前缀、非标量
展开为 `key_i`）属训练语义，见 `05-training.md` 与 `docs/domain/training-semantics.md`（`DR-TRAIN-02`）。

## 1. 范围与稳定性

- 覆盖：`BaseMetric`；`MetricCollection` / `build_single_metric`；`get_preset_metrics`；
  `ClassificationMetrics` / `MultiLabelMetrics` / `SegmentationMetrics` / `DetectionMetrics`；全部原子指标
  （分类、多标签、分割、检测、全景）；`training.evaluation` 的评估封装。
- 不覆盖：训练循环如何聚合 batch 级标量（`DR-TRAIN-02`）；日志/TensorBoard 落盘格式；
  torchmetrics 后端内部实现。
- 稳定性：`stable`（原子指标名与 `update` 参数语义、`MetricCollection`、预设函数；
  `MaskAveragePrecision`/`PanopticQuality` 的边界与聚合口径已由 P2 固定为现行契约，
  见 `BUG-038`/`BUG-039`）；`experimental`（`use_torchmetrics` 后端——依赖可选库版本，
  但输出已按 `BUG-040` 清洗到 `[0,1]`）。

## 2. 公开 API

### 2.1 基类

#### C-MET-01 `BaseMetric`

| 项 | 内容 |
|---|---|
| 签名 | `BaseMetric(name: str)`；子类实现 `update(*args, **kwargs) -> None`、`compute() -> MetricValue`、`reset() -> None` |
| `MetricValue` | `float`（标量指标）/ `list`（`per_class=True` 或 `average="none"`）/ `dict[str, Any]`（组合指标） |
| 附加 | `__call__(*args)` = `update` + `compute`（单 batch 快捷入口）；`name` 是 `MetricCollection` 汇总时的 key |
| 约束 | **累积式**：`update` 只累加状态不返回值；`compute` 基于全部累积状态计算；`reset` 清空所有状态。构造期由基类调用一次 `reset()` |
| 错误 | 新指标未实现三方法之一 → `TypeError`（抽象类实例化失败） |

模块级返回约定：原子指标默认返回标量 `float`；`per_class`/`average="none"` 返回
`list[float]`；组合/预设指标与检测、全景、掩码指标返回 `dict`。列表值由 `Trainer` 在
epoch 汇总时展开为 `key_0 / key_1 / ...`（`DR-TRAIN-02`），指标自身不展开。

### 2.2 组合容器

#### C-MET-02 `MetricCollection`

| 项 | 内容 |
|---|---|
| 签名 | `MetricCollection(metrics=None, *, task_type=None, num_classes=None, **kwargs)` |
| 成员形态 | ① `BaseMetric` 实例；② 配置字典（`{"type": ..., ...}` 走 `METRICS` 构建）；③ 字符串（等价 `{"type": 字符串}`）；可混用 |
| 向后兼容 | `task_type=` 给定时取该任务预设（忽略 `metrics`），`num_classes` / `**kwargs` 透传给 `get_preset_metrics` |
| 方法 | `add(spec) -> self`（链式）；`reset()`；`update(*args, **kwargs)`；`compute() -> dict`；`__len__` / `__iter__` |
| compute 汇总 | 成员返回 dict → 合并其键；返回标量/列表 → 以成员 `name` 为键 |
| 重名拒绝 | 构造与 `add` 都校验 `name` 唯一；重名抛 `ValueError`（避免汇总时静默覆盖） |
| 约束 | `update` 把**同一组位置/关键字参数**广播给所有成员：成员签名必须兼容。检测指标的 `update` 是 5 个列表参数，不能与分类指标混在同一个 collection（否则 `TypeError`）；多标签指标 `update(logits, targets)` 接收 `(B,K)` 多热 targets，不能与内置单标签指标混用（`MultiLabelTask` 构建期拒绝内置非多标签指标，`BUG-041` fixed@fbeb349）；多任务为 `<task>_<metric>` |
| 约束 | `compute()` 不 reset；周期重置由 `BaseTask.reset_metrics` / `on_validation_epoch_end` 负责 |

### 2.3 预设组合

#### C-MET-03 `get_preset_metrics`

`get_preset_metrics(task_type: str, num_classes: Optional[int] = None, **kwargs) -> MetricCollection`

| `task_type` | 返回成员 | 额外 kwargs |
|---|---|---|
| `classification` | `Accuracy` + `Precision` + `Recall` + `F1Score` | `average`（默认 `macro`） |
| `multi_label` | `MultiLabelAccuracy` + `MultiLabelPrecision` + `MultiLabelRecall` + `MultiLabelF1Score` + `MultiLabelAveragePrecision`（`BUG-041` fixed@fbeb349） | `average`（默认 `macro`）、`threshold`（默认 0.5）、`from_logits`（默认 True） |
| `segmentation` | `MeanIoU` + `PixelAccuracy` | `ignore_index`（默认 255）、`exclude_classes` / `exclude_background`（报告口径过滤，默认不排除） |
| `detection` | `MeanAveragePrecision` | 透传给该指标（`iou_thresholds` / `use_torchmetrics` 等） |
| 其它 | 抛 `ValueError` | — |

分割/检测的 `num_classes` 必需（`None` 会导致构造失败）；分类的 `num_classes=None`
时混淆矩阵类空间**随 batch 动态增长**（`BUG-037` fixed@64fe8f7），后续 batch 出现更大类别
会扩容并只告警一次，不再静默丢类或 reshape 崩溃。

#### C-MET-04 预设类

| 类（注册名） | 签名 | 说明 |
|---|---|---|
| `ClassificationMetrics`（`classification_metrics`） | `(num_classes=None, average="macro", name="classification")` | 预设组合；也是自定义组合指标的参考实现 |
| `MultiLabelMetrics`（`multi_label_metrics`） | `(num_classes=None, average="macro", threshold=0.5, from_logits=True, name="multi_label")` | 多标签默认预设（`BUG-041` fixed@fbeb349）：`ml_accuracy` / `ml_precision` / `ml_recall` / `ml_f1` / `ml_map` |
| `SegmentationMetrics`（`segmentation_metrics`） | `(num_classes, ignore_index=255, name="segmentation", *, exclude_classes=(), exclude_background=False, **kwargs)` | mIoU + pixel_accuracy；排除参数透传给两个原子指标 |
| `DetectionMetrics`（`detection_metrics`） | `(num_classes, name="detection", **kwargs)` | mAP / mAP_50 / mAP_75 |

四者都继承 `_PresetMetric`（内部持 `MetricCollection` 并委托 `reset/update/compute`），
`compute()` 返回 dict。

### 2.4 分类原子指标

#### C-MET-05 `Accuracy` / `TopKAccuracy`

| 指标（注册名） | 签名 | update | compute |
|---|---|---|---|
| `Accuracy`（`accuracy`） | `(name="accuracy")` | `(logits, targets)`：`logits` 为 `(B,C)` 取 argmax，`(B,)` 时按 `>0.5` 二值化 | `correct/total`，空状态返回 `0.0` |
| `TopKAccuracy`（`top_k_accuracy`） | `(k=5, name=None)`，默认名 `top{k}_acc` | 要求 `(B,C)` logits，否则 `ValueError` | Top-K 命中率；`k` 自动截断到类别数 |

#### C-MET-06 `Precision` / `Recall` / `F1Score`

| 项 | 内容 |
|---|---|
| 签名 | `(num_classes: Optional[int] = None, average: str = "macro", name: str = ...)`；默认名分别为 `precision` / `recall` / `f1` |
| update | `(logits, targets)`，累积混淆矩阵；`targets<0`（ignore 约定）样本过滤 |
| average | `macro` / `micro` / `weighted` / `none`；`none` 返回逐类 list；其它值抛 `ValueError` |
| `num_classes=None` | 类空间随 batch **动态扩展**：后续 batch 出现更大标签/预测时扩容混淆矩阵（保留旧计数、新增行列补零）并在整个生命周期只告警一次；`reset` 保留已扩展类空间（`BUG-037` fixed@64fe8f7） |
| 固定 `num_classes` | 类空间是固定契约：标签或预测 `>=num_classes` 抛明确 `ValueError`（提示改成 None 自动推断或修正类别数），不再静默过滤（`BUG-037` fixed@64fe8f7） |

### 2.5 分割原子指标

#### C-MET-07 `MeanIoU` / `PixelAccuracy` / `DiceScore`

| 指标（注册名） | 签名 | compute |
|---|---|---|
| `MeanIoU`（`mean_iou`） | `(num_classes, ignore_index=255, per_class=False, name="mIoU", *, exclude_classes=(), exclude_background=False)` | 仅对 `union>0` 的类求均值；`per_class=True` → list；被排除类从逐类均值中剔除（`per_class` 时其位置为 `nan`） |
| `PixelAccuracy`（`pixel_accuracy`） | `(num_classes, ignore_index=255, name="pixel_accuracy", *, exclude_classes=(), exclude_background=False)` | 全像素正确率；被排除类的 GT 像素不参与统计 |
| `DiceScore`（`dice_score`） | `(num_classes, ignore_index=255, per_class=False, name="dice", *, exclude_classes=(), exclude_background=False)` | 逐类 Dice 后取均值（`denom>0` 的类），被排除类剔除 |

三者的 `update` 均为 `(logits, targets)`：先 `argmax(dim=1)`，按 `ignore_index` 与非法标签
过滤后累积混淆矩阵。**报告口径过滤（`BUG-014` fixed@971fa13）**：`exclude_classes` 把指定
类别 id 从指标聚合中剔除，`exclude_background=True` 等价于把 0 号类（DVX 的
`__background__`）加入排除集；二者只影响**报告口径**，不改变混淆矩阵本身的 FP/FN 记录。
默认不排除（保持历史含背景口径）；Cityscapes 口径需显式开启。分割训练侧的
`SegmentationTask.validation_step` 同样按 `ignore_index` 过滤无效像素（`training/tasks/segmentation.py:78`），指标与训练侧口径保持一致。

#### C-MET-08 `MaskAveragePrecision`

| 项 | 内容 |
|---|---|
| 签名 | `(num_classes, iou_thresholds=None, recall_thresholds=None, name="mask_ap")` |
| 默认阈值 | `iou_thresholds = 0.5:0.05:0.95`；`recall_thresholds = 101-point` |
| update | `(pred_masks, pred_scores, pred_labels, target_masks, target_labels)`：每项为**按图列表**，mask 为 `(N,H,W)` bool/0-1 |
| compute | `{"mask_mAP","mask_mAP_50","mask_mAP_75"}`（键不变） |
| 约束 | `BUG-039` fixed@77b7718（性能/内存优化，**指标数值逐位不变**）：`update` 时按 (图, 类别) 把 (P,G) 两两 mask IoU **一次**算好缓存为 `_iou_matrices[(class, image_id)]`，只保留 `image_id`/`score`/`row`/`col` 轻量记录，**不再常驻全分辨率 bool 掩码**（内部 `detections`/`annotations` 不再含 `"mask"` 键）；逐对 IoU 先按紧致 bbox bool 粗筛（不相交直接 0）+ 仅包围盒交集局部逻辑与，公式保留 `inter/(union+1e-8)`；`compute` 对 0.5/0.75 与自定义阈值复用同一 IoU 矩阵（不再逐阈值全量重算）。掩码形状不一致（pred/target 尺寸不同）→ 明确 `ValueError`（提示先对齐 GT 分辨率）；单掩码非二维（除前导单例维）→ `ValueError`。`mask_iou` 函数保留以兼容外部调用（内部不再使用）。性能基准未纳入 CI 门禁（`TD-045`），数字见 [status.md](../todo/status.md) |

### 2.6 检测原子指标

#### C-MET-09 `MeanAveragePrecision`

| 项 | 内容 |
|---|---|
| 签名 | `(num_classes, iou_thresholds=None, recall_thresholds=None, use_torchmetrics=False, name="mAP")` |
| 默认阈值 | IoU `0.5:0.05:0.95`；101-point recall 插值 |
| update | `(pred_boxes, pred_scores, pred_labels, target_boxes, target_labels)`：均为按图列表；box 为像素 `(N,4)` xyxy |
| compute | `{"mAP","mAP_50","mAP_75"}`；只统计有 GT 的类 |
| 后端 | 内置纯 numpy 实现（无额外依赖，用于快速验证）；`use_torchmetrics=True` 时用 `torchmetrics.detection.MeanAveragePrecision`，缺依赖告警并回退内置 |
| torchmetrics 清洗（`BUG-040` fixed@387a551） | 返回 `mAP`/`mAP_50`/`mAP_75`；`compute` 统一经 `sanitize_torchmetrics_map(raw) -> (values, issues)` 清洗：缺失/不可转 float/`nan`/`±inf` → `0.0`（`non_finite`）；负值（含 `-1` 哨兵）→ `0.0`（`negative_sentinel`）；`>1` 裁剪 `1.0`（`above_one`）；`[0,1]` 原样保留。被清洗的键与原因记入 `last_sanitized`（`dict[str,str]`，正常为空）；存在问题每个指标实例**只告警一次**（`_sentinel_warned`）。内置实现行为不变 |
| 已知偏差 | 内置实现与 COCO 官方口径不保证逐位一致（长期边界，未登记为缺陷） |

### 2.7 全景指标

#### C-MET-10 `PanopticQuality`

| 项 | 内容 |
|---|---|
| 签名 | `(num_categories: int, id_scale: int = 1000, name="PQ")` |
| id 约定 | `segment_id = category_id * id_scale + instance_id` |
| update | `(pred_ids, gt_ids)`：各 `(H,W) int64`，逐张调用（batch 由调用方拆开） |
| 匹配 | 严格 `IoU > 0.5` 一一匹配（`BUG-038` fixed@c86aed5）：边界 IoU=0.5 不计 TP、计入 FP/FN；仍按分数/重叠贪心并保留已用包围盒粗筛避免 `(P,G,H*W)` 超大中间张量 |
| compute | `{"PQ","SQ","RQ"}`（键不变）；按类别聚合 TP/FP/FN，`cats` = `TP+FP+FN > 0` 的类别集合（既无 GT 也无预测的类别不参与）；逐类 `PQ_c=sum(TP IoU)/(TP+0.5FP+0.5FN)`、`SQ_c=sum(TP IoU)/TP`（`TP=0` 记 0）、`RQ_c=TP/(TP+0.5FP+0.5FN)`；三项均为 `cats` 上的**宏平均**（与 COCO panopticapi `pq_average` 对齐）——SQ 的分母含零 TP 类（贡献 0），不是只对有 TP 的类平均 |
| 已知偏差 | 无（`BUG-038` fixed@c86aed5：历史全景 PQ/SQ/RQ 不可比） |

### 2.8 多标签指标（`multi_label_*`，`BUG-041` fixed@fbeb349）

#### C-MET-12 多标签原子指标

`dvisionix/metrics/multilabel.py` 新增 5 个原子指标；注册名「类名 + snake 别名」，预设 `MultiLabelMetrics`（`multi_label_metrics`）：

| 类（注册名） | 签名（默认值） | update / compute |
|---|---|---|
| `MultiLabelAccuracy`（`multi_label_accuracy`） | `(num_classes=None, threshold=0.5, from_logits=True, mode="exact", name="ml_accuracy")` | `(logits, targets)`：`logits`/`targets` 为 `(B,K)`（`targets` 多热 0/1）；`from_logits=True` 时对 sigmoid 后概率按 `threshold` 二值化；`mode="exact"`（别名 `"subset"`）为整样本全对才计 1，`"hamming"` 为逐标签准确率；空状态 `0.0`；非法阈值/模式 `ValueError` |
| `MultiLabelPrecision`（`multi_label_precision`） | `(num_classes=None, average="macro", threshold=0.5, from_logits=True, name="ml_precision")` | 逐标签 TP/(TP+FP) 后按 `average`（`macro`/`micro`/`weighted`/`none`）归约；`none` 返回长度 K list |
| `MultiLabelRecall`（`multi_label_recall`） | 同上（默认名 `ml_recall`） | 逐标签 TP/(TP+FN) 后归约 |
| `MultiLabelF1Score`（`multi_label_f1`） | 同上（默认名 `ml_f1`） | 逐标签 F1 后归约 |
| `MultiLabelAveragePrecision`（`multi_label_map`） | `(num_classes=None, average="macro", from_logits=True, recall_thresholds=None, name="ml_map")` | 逐类 101-point AP；`macro` 只平均**有正样本 GT** 的标签（与检测 mAP 一致），`none` 返回长度 K list（无正样本标签为 `nan`）；空状态 `0.0` |

约束：`num_classes=None` 时 K 由首个 batch 推断（动态）；5 个指标均注册进 `METRICS`，可由配置构建；`MultiLabelTask` 默认使用 `multi_label_metrics`（`val_ml_*` 日志键），并在构建期拒绝内置单标签/分割/检测/全景指标（`ConfigError` 列出可用项），用户自定义指标（不在 `dvisionix.metrics` 下）放行。注册表键清单见 §6。

### 2.9 评估封装（`training.evaluation`）

#### C-MET-11 评估封装函数

| 函数 | 签名 | 说明 |
|---|---|---|
| `evaluate_detection` | `(model, data_loader, num_classes, device, score_threshold=0.3, iou_threshold=0.5, max_detections=100) -> dict` | 遍历 loader，`model.decode` 后喂 `DetectionMetrics`，返回 mAP dict |
| `evaluate_mask_ap` | `(model, data_loader, num_classes, device, score_threshold=0.3, mask_threshold=0.5) -> dict` | full 模式输出 → `MaskAveragePrecision` |
| `panoptic_decode` | `(preds, image_hw, num_classes, score_threshold=0.3, mask_threshold=0.5, id_scale=1000)` | full 模式 → 每图全景 id 图 |
| `evaluate_panoptic` | `(model, data_loader, num_classes, device, score_threshold=0.3, mask_threshold=0.5, gt_key="panoptic", id_scale=1000) -> dict` | GT 取 `batch["panoptic"]`，缺失时退化为 `mask * id_scale` |

## 3. 模块级规则

| 规则 | 说明 | 关联 DR |
|---|---|---|
| 累积而非 batch 平均 | mIoU / mAP / macro-F1 等必须先累积混淆矩阵 / TP-FP 再计算 | `DR-TRAIN-02` |
| 命名与汇总 | `name` 是 collection 的 key，重名被拒绝；`compute` 的 dict 键由成员名或成员自带键决定 | `DR-TRAIN-02` |
| 非标量展开 | `per_class`/`average="none"` 的 list 在 epoch 汇总时展开为 `key_i`，不取均值 | `DR-TRAIN-02` |
| 前缀 | 任务指标以 `val_<name>` 进入 epoch 日志；多任务为 `<task>_<metric>` | `DR-TRAIN-02` |
| 分类类空间 | `num_classes=None` 时混淆矩阵随 batch 动态扩容（只告警一次、reset 保留）；显式固定 `num_classes` 时越界标签/预测抛 `ValueError`（`BUG-037` fixed@64fe8f7） | `C-MET-06` |
| 分割报告口径 | `exclude_classes` / `exclude_background` 只影响指标聚合口径、不改变混淆矩阵 FP/FN；默认不排除（历史含背景口径），Cityscapes 口径显式开启（`BUG-014` fixed@971fa13） | `C-MET-07` |
| 全景口径 | 匹配严格 `IoU > 0.5`；PQ/SQ/RQ 均为 `TP+FP+FN>0` 类别的宏平均，SQ 含零 TP 类（记 0）；`PQ/SQ/RQ` 键不变（`BUG-038` fixed@c86aed5） | `C-MET-10` |
| MaskAP 性能/内存 | 缓存 (P,G) IoU 矩阵 + bbox 粗筛 + 局部逻辑与；不常驻全分辨率 mask；10 档/额外阈值复用同一矩阵；数值逐位不变；形状不一致 `ValueError`（`BUG-039` fixed@77b7718） | `C-MET-08` |
| torchmetrics 清洗 | `-1`/负值/`nan`/`±inf`/缺失 → `0.0`、`>1` → 1.0；`last_sanitized` + 只告警一次；返回键 `mAP/mAP_50/mAP_75` 不变（`BUG-040` fixed@387a551） | `C-MET-09` |
| 多标签指标 | 专用 5 原子指标 + `multi_label_metrics` 预设；`MultiLabelTask` 默认使用并拒绝内置非多标签指标（构建期 `ConfigError`）；日志 `val_ml_*`（`BUG-041` fixed@fbeb349） | `C-MET-12`、`C-TRAIN-03` |
| 指标口径变更 | 属高风险：必须 ADR + CHANGELOG，否则历史实验不可比（`AGENTS.md` §4.3、§5） | — |

## 4. 错误、降级与可选依赖

- 参数错误抛 `ValueError`/`TypeError`（重名、未知 `average`、未知 `task_type`、非 2D logits）。
  指标层不使用领域异常（`BUG-053` 范围）。
- 可选依赖：`torchmetrics` 仅 `use_torchmetrics=True` 时惰性导入，缺依赖时 `warnings.warn`
  并回退内置实现；`numpy` 为必需依赖。
- 空状态：各指标 `compute()` 在无数据时返回 `0.0` / 全 0 dict，不抛错（训练初期指标为 0
  是正常现象，不应据此判定失败）。
- 已修复（v2.0.2/v2.1 P1 批次 `ADR-0013`）：`BUG-014`（分割 void `ignore_index` 过滤 +
  `exclude_background`/`exclude_classes` 报告口径）、`BUG-037`（分类指标 `num_classes=None`
  动态扩容 / 固定越界 `ValueError`）、`BUG-036`（`LinearEvalTask` 默认指标，训练侧见
  `05-training.md`）不再列为待修。
- 已修复（v2.1 P2 批次，已随 v2.0.3 本地发布）：`BUG-038`（Panoptic 严格 `IoU > 0.5` + SQ COCO 宏平均）、`BUG-039`（MaskAP 内存/耗时优化，数值逐位不变）、`BUG-040`（torchmetrics 哨兵清洗）、`BUG-041`（多标签专用指标 + 拒绝内置单标签）不再列为待修；`MaskAP` 本地基准未纳入 CI 门禁（`TD-045`），性能数字见 [status.md](../todo/status.md)。
- 已知偏差（仍 open）：本批 4 条已全部关闭；指标层暂无登记的 open 缺陷（真实数据伪标签阈值语义/审计属数据侧 `BUG-078`，见 `03-data.md`）。

## 5. 兼容性

- 原子指标 `compute()` 返回类型是公开契约：新增字段只能**追加** dict 键，不得改变既有键名
  或把标量改成 list（会破坏 `history.csv` 列与 metrics monitor）。
- `MetricCollection.compute()` 的合并规则变更属破坏性变更；`add()` 从「静默重复」改为
  「重名报错」是 v1.1 的行为变化（历史脚本若重复添加同名指标需改名）。
- `PanopticQuality` 的内部实现（v1.1 起包围盒粗筛）数值不变，属性能优化。
- 指标口径修复（如分割 ignore_index、背景类）必须同步 ADR 与 CHANGELOG，旧指标不可直接比较。
- v2.1 P2 批次（`BUG-038`~`BUG-041` fixed，已随 v2.0.3 本地发布；**历史指标不可比**）：Panoptic 匹配边界由
  `>=0.5` 改为严格 `>0.5`、SQ 改 COCO 宏平均（零 TP 类入分母）→ 历史 PQ/SQ/RQ 不可比；
  torchmetrics 后端空预测/无 GT 由 `-1` 哨兵变 `0.0` + warning、非有限→`0.0`、`>1` 裁剪→1.0 →
  历史 torchmetrics 指标/日志/best 判据不可比（内置后端不变）；`MaskAP` 仅性能/内存优化、数值
  逐位不变（内部 `detections`/`annotations` 不再存 `"mask"`，消费私有属性需迁移）；多标签任务
  默认改用 `multi_label_metrics` 预设（`val_ml_*`）且拒绝内置单标签指标 → 历史多标签指标不可比，
  `METRICS` 新增 5 个指标类 + 预设（数量见 [status.md](../todo/status.md)）。以上已随 v2.0.3 本地发布；`CHANGELOG`/ADR 已补写。
- v2.0.2/v2.1 P1 批次（`ADR-0013`，已随 v2.0.2 发布）：分类指标 `num_classes=None` 的类空间改为动态
  扩容、固定 `num_classes` 越界改为 `ValueError`（历史「静默过滤」结果不可比）；分割指标
  新增 `exclude_classes`/`exclude_background` 报告口径（默认不排除，历史含背景口径不变，显式
  开启后与 Cityscapes 口径对齐）；分割 `update` 过滤 void `ignore_index` 像素。默认口径
  不变，显式启用属行为变更。

## 6. 与 inventory 的一致性

- `METRICS` 注册表为「类名 + snake_case」双键（预设类为类名 + `*_metrics`），注册键全集以
  inventory 为准；本文件覆盖的键：`accuracy` / `top_k_accuracy` / `precision` / `recall` /
  `f1_score` / `multi_label_accuracy` / `multi_label_precision` / `multi_label_recall` /
  `multi_label_f1` / `multi_label_map` / `mean_iou` / `pixel_accuracy` / `dice_score` /
  `mask_ap` / `map` / `mean_average_precision` / `panoptic_quality` 及预设类
  （`classification_metrics` / `multi_label_metrics` / `segmentation_metrics` / `detection_metrics`）。
  多标签预设内部指标 `name` 为 `ml_accuracy`/`ml_precision`/`ml_recall`/`ml_f1`/`ml_map`
  （epoch 日志键 `val_ml_*`），它们不是注册键。
- `build_metric(cfg)` / `METRICS` 随 `dvisionix.metrics` 顶层导出；`_inventory.md` 生成后需
  核对无未覆盖的公开指标。
- 未覆盖：`training.evaluation` 的封装函数已列于 C-MET-11 段；其实现细节属训练运行时。
