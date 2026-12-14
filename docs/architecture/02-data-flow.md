# 数据流：从配置到产物

> 状态: 生效
> 受众: maintainer / agent
> 更新触发: 训练/推理/导出链路或产物布局变化时；新增任务类型、数据源、collate 语义、decode 契约或工作目录布局时**必须**同步
> 相关: `docs/domain/artifact-contract.md`、`docs/contracts/03-data.md`、`docs/contracts/05-training.md`、`docs/contracts/07-inference.md`、`docs/contracts/08-export.md`、`DR-BOX-*`、`DR-DATA-*`、`DR-TRAIN-14`、`ADR-0015`、`BUG-031`、`BUG-033`、`BUG-045`、`BUG-047`、`BUG-051`、`BUG-052`、`BUG-055`、`BUG-059`、`BUG-064`、`BUG-076`、`BUG-077`、`BUG-078`、`docs/todo/real-data-audit.md`

## 1. 范围与读者

本页回答：一次训练从 YAML 到产物经过哪些阶段、四条主要任务路径在 transforms/collate/decode/指标上有什么差别、DVX 数据层内部怎么走、产物落在哪、哪些地方会在什么时点失败。

不回答：Trainer 生命周期与 DDP/AMP/resume 细节（[03-training-runtime.md](03-training-runtime.md)）、字段级 API（`docs/contracts/`）、训练语义规则（`docs/domain/`）。

## 2. 结构 / 流程

### 2.1 端到端链路

```mermaid
flowchart TD
  YAML["YAML 配置：_base_ 继承 + CLI 覆盖"] --> SCHEMA["schema 校验：未知键告警，类型错误抛错"]
  YAML --> CLI["tools/train.py"]
  CLI --> TASK["build_task：Task + loss + metrics + 优化器配置"]
  TASK --> TF["task.build_transforms(train, image_size)"]
  TF --> DATA["build_data：DVX / 公开数据集预设 / 合成数据"]
  DATA --> DL["DataLoader + collate_fn"]
  CLI --> MODEL["build_model：MODELS.build"]
  DL --> TRAINER["build_trainer：callbacks + Trainer"]
  MODEL --> TRAINER
  TRAINER --> FIT["Trainer.fit：三级契约 → DDP wrap → epoch 循环"]
  FIT --> VAL["_evaluate：decode → 全局指标 gather"]
  FIT --> ART["work_dir 产物：history.csv / best_metrics.csv / checkpoints / logs / tb"]
  ART --> CKPT["best.pt / last.pt"]
  CKPT --> INF["tools/infer.py：Predictor → Results JSON/可视化"]
  CKPT --> EXP["tools/export.py：ONNX + json sidecar"]
  FIT -.->|"training.export_best_onnx=true"| EXP
  RAW[(仓库外真实数据 只读)] --> DATA
  RAW --> INF
```

图后解释：

- **构造顺序是硬约定**：`config → task → transforms（由 task 提供）→ data → model → trainer`（`ADR-0005`）。先建 Task 是因为预设 transforms 属于任务知识（`task.build_transforms`），入口不再按 `task_type` 硬编码分派。
- **预处理单一来源（P2 起，`BUG-045` fixed）**：`data.mean/std` 经 `resolve_normalization` 解析后统一注入训练 `task.build_transforms(train, image_size, mean=..., std=...)`、导出 `resolve_export_spec` 的 sidecar `preprocess`、推理 `resolve_preprocess_spec_from_config`/`PreprocessPipeline.from_task(..., mean, std)`；未配置回退 ImageNet，非法值构建期 `ConfigError`。旧实现训练固定 ImageNet、只有 sidecar 读配置，已修正。
- **模型只构建一次、不加载数据**：`build_model` 吃 `cfg.model`；DDP/compile 包装发生在 `Trainer.fit` 内，因此三级契约能拿到未包装的真实模型。
- **合成数据由 rank0 生成（P2 起，`BUG-031` fixed）**：`tools/train.py::build_synthetic_dataset` 在 DDP 下仅 rank0 写 PNG/mask（临时文件 + `os.replace`），其它 rank 轮询 `work_dir/.cache/synthetic/` 的 hidden 就绪/失败标记（`.synthetic_ready_*`/`.synthetic_failed_*`，指纹含 `task_type`/`num_samples`/`num_classes`/`image_size`/`split`/`max_boxes`）并校验文件齐全；超时（默认 600s）或失败标记即报错。单进程改为原子覆盖（不再跳过已有文件）。
- **一切产物都经 `work_dir`**：训练产物、日志、`config.resolved.yaml`、可选 ONNX 都在工作目录内（不在代码库）；推理/导出 CLI 的产物由 `--output` 决定。`hparam_search` 默认 `work_root="runs"` 会写进仓库（`BUG-072` open，用 `--work-root` 指到库外）。
- **推理与导出复用训练语义**：推理复用验证期预处理（`train=False` 预设变换 + 同源归一化），导出把同一预处理规格写进 sidecar；两者都依赖 `best.pt`/`last.pt` 中的未包装 `state_dict`。推理目录输入输出**镜像相对目录**（`BUG-047` fixed）；结果 JSON 带 `schema_version: 1`。

### 2.2 四条主要任务路径（另附两条扩展任务）

| 任务 | DVX `data_type` / 样本字段 | 预设 transforms（`task.build_transforms`） | collate | 训练默认损失 | 验证侧 decode / 指标 |
|---|---|---|---|---|---|
| 分类 `ClassificationTask` | `classification`；`image` + `label(int)` | `ClassificationTransforms`：train 为 resize 1.1×→RandomCrop→hflip→ColorJitter→Normalize，val 为 resize→CenterCrop→Normalize | 默认 collate（`collate_fn=None`） | `CrossEntropy` | 无 decode；`model(images)` logits → 指标预设（accuracy/precision/recall/f1，epoch 键带 `val_` 前缀） |
| 检测 `DetectionTask` | `detection`；`image` + `boxes(float32 xyxy 像素)` + `labels(int64)`；空标注是合法负样本 | `DetectionTransforms`：`BoxSyncResize(1.1×)`→`BoxSyncRandomHorizontalFlip`→`BoxSyncRandomCrop`→Normalize→ToTensor/BoxesToTensor（几何同步更新 image/boxes） | `detection_collate`：image stack，boxes/labels 保留 **list** | `GridDetectionLoss`（可配置） | `model.decode(preds, image_hw, score_threshold, iou_threshold, max_detections)` → 内置 COCO 风格 mAP（`DR-BOX-04`、`DR-MODEL-03`） |
| 分割 `SegmentationTask` | `segmentation`；`image` + `mask(int64 H,W)`；DVX 栅格化背景=0 | `SegmentationTransforms`：`BoxSyncResize(image_size)`（训练 hflip/ColorJitter）→Normalize→ToTensor/MaskToTensor | `segmentation_collate`：image 与 mask 一起 stack | `CrossEntropy(ignore_index=255)` | 无 decode；`logits.argmax(1)` → 预设分割指标（mIoU/pixel acc） |
| 多任务分类 `MultiTaskClassificationTask` | `multi_task_classification`；`image` + `label(int)` + `task(str)`；每任务独立类别表 | 复用 `ClassificationTransforms` | 默认 collate（`task` 被拼成 `list[str]`） | 每任务 `CrossEntropy`，按 `task_loss_weights` 加权求和 | 无 decode；按任务路由到各自分类头，`{任务: MetricCollection}` 惰性创建；epoch 指标名 `<task>_<metric>` 再带 `val_` 前缀 |
| SimCLR / 线性评估 | `simclr`（仅自定义/合成数据声明该 `data_type`，DVX 枚举不含；`image1`/`image2` + `SimCLRTransforms` 双视角）/ `classification`（`LinearEvalTask` 冻结骨干） | `SimCLRTask.build_transforms` / `ClassificationTransforms` | 默认 collate | `InfoNCELoss` / `CrossEntropy`（线性头） | 指标同 SimCLR/分类；`LinearEvalTask` 默认指标与分类预设一致（`BUG-036` fixed@5036eb9，`val_accuracy` 可产出 best） |
| 多标签 / MaskFormer | 多标签：`accepted_data_types=("multi_label",)`，但 **DVX 的 `data_type` 枚举不含它**，只能用于自定义/预设数据集；MaskFormer：DVX `segmentation`（`instance_segmentation`/`panoptic_segmentation` 仅自定义数据集可声明） | 分类 / `SegmentationTransforms` | 默认 collate / `segmentation_collate` | `BCE` / `MaskFormerLoss` | 多标签：P2 起默认多标签指标预设（`val_ml_*`），构建期拒绝内置单标签指标（`BUG-041` fixed）；MaskFormer 输出 dict → `decode` → MaskAP 或 PQ（`semantic_logits` 为概率图，`BUG-027` fixed；PQ 严格 `>0.5` + COCO SQ，`BUG-038` fixed） |

补充事实：

- `DVXDataset` 只在**检测/分割**时挂 `collate_fn`（`detection_collate`/`segmentation_collate`），分类与多任务返回 `None`；`tools/train.py` 用 `getattr(dataset, "collate_fn", None)` 显式传给 `DataLoader`。**不要依赖默认 collate 处理变长 boxes**。
- 检测/分割预设的真实数据链路已修复 collate 遮蔽（`BUG-008` fixed@b0dd1ee）、val==train 泄漏（`BUG-007` fixed@6b45ae8）与类别 id 重映射（`BUG-048` fixed@76215ed：原生 id → 连续 0-based label，暴露 `id2label`/`label2id`，`check_dataset --preset*` 可审计）；真实下载链路仍无联网 E2E（`TD-036`）；官方合成数据链路不受影响。
- 真实数据侧 v2.1 新增：labelme 伪标签阈值过滤（`spec.parse.labelme.pred_score_min`，默认 `None` = 不过滤，`BUG-012` fixed@41fed1d）与 group/session 感知切分（`splits.group_by`/`group_regex`，默认 `None` = 旧 ratio 行为，`BUG-013` fixed@7498318）。**默认不启用**，风险仍取决于配置。

### 2.3 数据层内部流（DVX）

```mermaid
flowchart TD
  YAML["dvx_dataset.yaml"] --> LOAD["load_spec：YAML 解析 + validate（data_type/layout/classes/tasks/splits）"]
  LOAD --> SCAN["scan_samples：按 layout 扫描 → SampleRef 列表（路径/boxes/labels/segments/ignore_segments/label/task）"]
  SCAN --> SPLIT["build_splits：ratio / dir / list 三种非破坏切分；ratio 可按 group/session 整组分配"]
  SPLIT --> DS["DVXDataset(split=...)：取该 split 下标；多任务可按 task 过滤"]
  DS --> ITEM["__getitem__：组 Sample（检测转数组；分割 mask 按 image_size 栅格化 background=0，void 多边形写 spec.ignore_index）"]
  ITEM --> IMG["load_image：cv2 读图 → RGB uint8"]
  IMG --> CHECK["Sample 未知字段告警（每个字段名一次）"]
  CHECK --> PIPELINE["TransformPipeline：几何同步 image/boxes/mask（DR-BOX-02）"]
  PIPELINE --> COL["collate_fn：检测 list / 分割 stack / 分类默认"]
  COL --> BATCH["DataLoader batch"]
```

图后解释：

- **DVX 的 `data_type` 只有四种**：`classification` / `multi_task_classification` / `detection` / `segmentation`（`data/spec/schema.py`），其它任务类型的数据只能通过自定义数据集或公开数据集预设接入。
- **扫描不落盘**：`scan_samples` 只产出内存中的 `SampleRef`，切分也不移动/改名磁盘文件（`ADR-0004`）；`SplitResult.splits` 是 `{split: [下标]}`，`DVXDataset` 构造时按当前 split 取子集。**切分指纹（P2 起，`BUG-051` fixed）**：`build_splits` 写入 `fingerprint`（按 `refs` 顺序对 `rel_path` 逐个 sha256）与 `sample_count`；`DVXDataset` 加载外部/旧 `SplitResult` 时，样本数或指纹不符直接抛 `SplitError`（增删/改名/换序），旧格式无指纹且数量一致只告警；`dir`/`list` 同理。
- **切分三不变量**：不重叠、完整覆盖、train 非空（`DR-DATA-03`）；`ratio` 用 `rel_path` 排序 + seed 保证确定性（`DR-DATA-04`）；`dir`/`list` 模式做映射与全覆盖/重复校验（`DR-DATA-06`）。配置 `splits.group_by` 时，ratio 模式改为按 group/session **整组分配**（同 group 不跨 split），`SplitResult.stats["groups"]` 记录 `cross_split`；dir/list 模式只审计告警（`BUG-013` fixed）。**检测 `stratify: class`（P2 起，`BUG-051` fixed）**按「主类 + 框数分箱（0/1/2/3/4+；空标注单独成组）」分层，不再静默退化为随机。
- **尺寸一致性（P2 起，`BUG-052` fixed）**：labelme 解析默认 `image_size_check: error`，扫描期比对 JSON `imageWidth/Height` 与图片实际尺寸，不一致抛 `AnnotationError`；`warn` 写 `meta.image_size_mismatch` 并汇总告警；`ignore` 保留旧行为；`check_dataset` 强制审计并计入 errors/exit 1。
- **按需栅格化**：分割 mask 在 `__getitem__` 才由 polygons 生成（背景=0、int64；`parse.labelme.void_labels` 命中的多边形最后写 `spec.ignore_index`，无 void 标注时不出现该值），避免整个 split 的掩码常驻内存（`DR-BOX-07`、`BUG-014` fixed@971fa13）。注意 `spec.ignore_index` **只作用于数据侧**：loss/指标各自按 `ignore_index`（默认 255）过滤，改非 255 值不会自动联动、`-1` 被拒（`BUG-059` open）。
- **公开预设类别映射**：预设扫描时把原生类别 id 通过 `raw_id_to_label` LUT 映射成连续 0-based label（COCO 1..90、Cityscapes labelIds、ADE20K 偏移、VOC 名称序），未登记原生 id 抛 `AnnotationError`（`BUG-048` fixed）。
- **两套坐标/掩码语义不可混**：数据层 boxes 是像素 xyxy（`DR-BOX-01`），模型内部头格式各异（`DR-BOX-05`），`decode` 输出回像素 xyxy；分割 `ignore_index=255` 与分类 `-100` 是不同语义（`DR-BOX-06`），DVX 背景=0 又是第三套。
- **类别顺序即标签 id**：`classes` 的顺序决定 label id，重名/未知 label 报错（`DR-DATA-01`），分割 spec 还强制 0 号背景类；训练/验证不得共享样本（`DR-DATA-10`，已生效：预设由 `train` 推导 split，显式 `data.split`/`data.image_set` 被拒绝）。

### 2.4 产物落点与工作目录隔离

```text
<work-dir 根>/<experiment>/<run-id>/
├── config.resolved.yaml        # 最终配置快照（含 CLI 覆盖），复现入口
├── history.csv                 # 每 epoch 一行，行序即 epoch；列并集（DR-ART-02）
├── best_metrics.csv            # 单行 + best_epoch，依赖 monitor 键（DR-ART-03）
├── logs/                       # console 文件日志 <logger>_<timestamp>.log + events.jsonl（DR-ART-04）
├── tb/                         # TensorBoard events，tag = epoch/<metric>（DR-ART-05）
├── checkpoints/
│   ├── best.pt / last.pt       # 完整 Trainer checkpoint（DR-ART-08）
│   └── epoch=N.pt              # 可选：save_every_n_epochs
├── best.onnx / best.onnx.json  # 可选：training.export_best_onnx=true（DR-ART-07）
└── .cache/synthetic/           # 合成数据缓存（按 task_type/split 隔离；P2 起含 hidden ready/failed 标记）
```

- **run-id 规则**：单进程为 `<时间戳>-<配置哈希>`；`torchrun` 下改为确定性的 `<配置哈希>`（所有 rank 无需通信即落在同一目录，`DR-TRAIN-09`）。`--work-dir` 只是**工作根**，实际目录还会拼 `<experiment>/<run-id>`。
- **默认在代码库外**：`~/dvisionix_runs/`，可用 `--work-dir` 或 `DVISIONIX_WORK_DIR` 覆盖（`DR-CFG-06`）；合成数据缓存也放在 `work_dir/.cache/`，不污染仓库。
- **rank0 归属**：`history.csv`/`best_metrics.csv`/JSONL/TensorBoard 只由 rank0 写；`best.pt`/`last.pt` 经 `save_checkpoint` 的 rank0 守卫。`best.onnx` 自 v2.0.2 仅 rank0（`BUG-010` fixed@5c3b316）；**`ema_last.pt` 自 P2 起仅 rank0 原子写盘**（非 rank0 记 info 跳过、`on_train_end` 末尾 barrier，`BUG-055` fixed@bd419ec；失败保留旧产物）。
- **resume 定位**：`resume: auto|latest` 在 work_dir 下找 `checkpoints/last.pt`；`resume: true` 归一成 `auto`。checkpoint **schema v2** 持久化 history：续训后 `history.csv` 合并写入、`best_epoch` 为绝对 epoch；早停从磁盘恢复会 unwrap 包装模型并在 DDP rank0 恢复后广播（`BUG-028`/`BUG-029` fixed）。**RNG（P2 起）**：按 rank 保存 `rng_state.per_rank`（旧扁平兼容），每 epoch 数据顺序/worker 增广由 `(seed, 绝对 epoch, rank, tag)` 派生；`persistent_workers` 在 seed 非空时禁用并告警（`BUG-033` fixed、`TD-043`）。跨模式 EMA resume 与 DDP `validate(raw_model)` 待修（`BUG-057` open）。
- **推理/导出产物**：`tools/infer.py --output <dir>` 对目录输入**镜像相对目录**写 `<相对目录>/<stem>.json`（`--save-vis` 另写 `_vis.jpg`；单文件/单层目录为 `<stem>.json`；同相对 stem 冲突写盘前 `ConfigError`）；`--input` 目录递归收集并按路径排序；阈值优先级 CLI > `task.*` > 默认；Results JSON 带 `schema_version: 1`（`BUG-047` fixed）。`tools/export.py --output <path>.onnx` 写模型与 `<path>.onnx.json` sidecar（`preprocess` 与训练/推理归一化同源；`verify` 校验 `num_samples>=1`、`output_path_map` 用最终输出名；导出/校验运行期失败为 `ExportError`，`BUG-045`/`BUG-046`/`BUG-053` fixed）。产物格式的权威定义在 [artifact-contract.md](../domain/artifact-contract.md)。

## 3. 关键约束

| 约束 | 规则 ID | 说明 |
|---|---|---|
| 样本字段名/类型 | `DR-BOX-01`、`DR-BOX-09` | `boxes` float32 xyxy 与 `labels` int64 一一对应；检测 collate 保留 list、分割 stack mask |
| 几何变换必须同步 | `DR-BOX-02`、`DR-BOX-03` | image/boxes/mask 同步；退化框同步过滤；`on_small="error"`；检测 train 先 1.1× resize 再裁 |
| 归一化只做一次且同源 | `DR-BOX-08`、`BUG-045` | 单管线单归一化；`TransformPipeline` 拒绝重复归一化；内存图像为 RGB；`data.mean/std` 经 `resolve_normalization` 贯通训练/导出/推理（`BUG-045` fixed） |
| 切分指纹与尺寸校验 | `BUG-051`、`BUG-052` | `SplitResult` 带 `fingerprint`/`sample_count`，陈旧切分 `SplitError`；labelme `image_size_check` 默认 `error`，`check_dataset` 强制审计 |
| 合成数据 rank0 生成 | `BUG-031` | DDP 下仅 rank0 写 PNG/mask（原子写）；非 rank0 等待 ready/failed 标记；共享 `work_dir` |
| 切分不变量 | `DR-DATA-03`、`DR-DATA-04` | 不重叠 / 完整覆盖 / train 非空；ratio 确定性；切分≠语义去重 |
| 类别顺序即 id | `DR-DATA-01` | 改 classes 顺序等于改标签语义（高风险，需人决策） |
| decode 契约 | `DR-MODEL-03` | 位置参数 `(preds, image_hw)` + 三个关键字；输出像素 xyxy；DDP/compile 下消费端必须先从**未包装**模型读取（任务侧 `_unwrap_model`，`BUG-001` fixed@6668fe4） |
| 首 batch 字段校验 | `DR-TRAIN-14` | 契约校验在 `_wrap_model` 前；`check_batch_fields` 只在首个训练 batch 做一次 |
| 配置哈希稳定 | `DR-CFG-05` | 参与 work_dir 与 resume 校验；在配置里新增键会改变哈希 |
| 配置子键校验 | `DR-CFG-03`、`BUG-049` | `model`/`data`/`loss`/`metrics` 子键非法抛 `ConfigError`（`data` 为封闭白名单，`loss`/`metrics` 按目标组件构造签名）；`optimizer`/`scheduler` 仍透传 |

### 3.1 关键失败点

| 失败点 | 发生时点 | 行为 | 依据 |
|---|---|---|---|
| 配置未知键 / schema 越界 | `main()` 最早，构建任何组件前 | 顶层/`training`/`checkpoint` 未知键只**告警不阻断**，已知键类型/取值错误抛 `ValueError`；`model`/`data`/`loss`/`metrics` 子键校验失败抛 `ConfigError`（`BUG-049` fixed@34dd785）；`data.return_meta` 报 `ConfigError`、`training.pretrained_backbone` 兼容旧位置并提示迁移、`checkpoint.*` 全部接线（`BUG-050` fixed@880426a）；`task`/`training.ema` 未知子键仍不校验（`BUG-062`/`BUG-069` open） | `BUG-049`、`BUG-050`、`BUG-062`、`BUG-069`、`DR-CFG-03` |
| 入口必填键缺失 | 同上 | `cfg.validate([...])` 抛 `ValueError`（`task_type`、`model.num_classes`、`training.num_epochs`；多任务分类免 `num_classes`） | `DR-CFG-07` |
| 任务↔模型能力 / 类别数 | `Trainer.fit` 开始处（wrap 前） | 无交集或 `num_classes` 不一致抛领域异常并给修复提示；自定义任务未声明能力时跳过 | `DR-TRAIN-14`、`ADR-0005` |
| 任务↔数据 `data_type` | 同上 | 不匹配抛 `TaskDataMismatchError`；无 `data_type` 属性的数据集放行 | `DR-TRAIN-14` |
| 首个 batch 缺字段 | 第一个训练 batch 前向/反向之前 | 缺 `label`/`boxes`/`mask`/`image1,image2` 等抛错；只校验一次 | `DR-TRAIN-14` |
| decode 签名不兼容 | 首次验证步 | `DetectionTask.validation_step` 无条件传三个关键字，签名不符即 `TypeError` | `DR-MODEL-03`、`tests/test_model_contracts.py` |
| 切分结果陈旧 | `DVXDataset` 构造 | ✅ P2 已修（`BUG-051` fixed@62a5ed9）：`SplitResult` 带 `fingerprint`/`sample_count`，样本数或 `rel_path` 指纹不符抛 `SplitError`；旧格式无指纹且数量一致只告警 | `BUG-051` |
| 图片/JSON 尺寸不一致 | labelme 扫描 | ✅ P2 已修（`BUG-052` fixed@8317b81）：`image_size_check` 默认 `error` 抛 `AnnotationError`；`warn` 记 meta/汇总告警；`ignore` 保留旧行为；`check_dataset` 强制审计并 exit 1 | `BUG-052` |
| 合成数据多 rank 并发写 | 合成数据构造 | ✅ P2 已修（`BUG-031` fixed@4a46ec3）：仅 rank0 原子写 PNG/mask，非 rank0 等 ready/failed 标记；失败/超时明确报错 | `BUG-031` |
| 空 loader（非 DDP） | `Trainer.fit`/`_run_epoch` | 当前空 train/val 不总是报错（可能 0 step 完成、指标缺失）；DDP 下 val 每 rank 0 batch 在 `fit` 前 `RuntimeError` | `BUG-070` open |
| 分割 spec 背景类 | `load_spec` | `data_type: segmentation` 的 `classes[0]` 必须是 `__background__`，否则抛 `DatasetSpecError`（防背景像素当前景类） | `BUG-009` fixed、`DR-BOX-06` |
| 分割 ignore 值不一致 | 数据/损失/指标 | `spec.ignore_index` 仅数据侧生效；loss/指标按各自 `ignore_index`（默认 255），`-1` 被拒；三处不一致无构建期 `ConfigError` | `BUG-059` open |
| letterbox/padding 反变换 | 推理后处理 | ✅ 已修复（`BUG-043` fixed@b73e63f）：`PreprocessMeta` 带 `pad_left`/`pad_top`，反变换为 `(x-pad)/scale`；不使用该 meta 的自定义管线仍需自填 offset | `BUG-043` |
| 推理输出覆盖 / 阈值 / schema | `tools/infer.py`、`Results.load` | ✅ P2 已修（`BUG-047` fixed@bea8bc3）：目录输入镜像相对目录、同相对 stem 冲突 `ConfigError`、阈值 CLI > `task.*` > 默认、`schema_version=1`；旧 JSON 兼容读取并告警、未知版本 `InferenceError` | `BUG-047` |
| 多任务推理/导出 | `build_predictor`/导出体系 | 只支持 classification/detection/segmentation；多任务无 Predictor/导出路径 | `docs/todo/unimplemented.md` |

## 4. 扩展点与修改指南

- **新增任务路径**：新 Task 必须实现 `build_transforms` 并对 `required_batch_fields` 声明 batch 契约；同时更新 `tools/train.py` 的 `_TASK_MAPPING`、`schema.TASK_TYPES`、`configs/` 官方配置与本页「四条任务路径」表。
- **新增数据源**：遵守 `Sample` 字段契约，dataset 自带 `collate_fn`（若变长）；若有 `data_type`，同步 `accepted_data_types`；新增公开数据集预设必须实现 `train`/`split` 推导（`_resolve_split`）、连续类别 id（`raw_id_to_label` + `_set_class_metadata`）与非法 id 的明确异常，才能纳入官方配置（`BUG-007`/`BUG-048`）。
- **新增产物**：先更新 `docs/domain/artifact-contract.md` 再改 `Trainer`/回调；产物默认必须落在 `work_dir`、由 rank0 写、可被 `resume` 语义正确处理。
- **修改本链路时检查**：`pytest tests/test_e2e_configs.py tests/test_model_contracts.py -q`；产物变化跑 `pytest tests/test_training tests/test_export tests/test_inference -q`；同步 `docs/contracts/03-data.md`/`05-training.md` 与 `CHANGELOG`。

## 5. 已知缺口

- **公开数据集预设（P0/P1 已修）**：val==train 泄漏、collate 遮蔽、类别 id 未重映射、split/collate 参数失效均已修复（`BUG-007`/`BUG-008`/`BUG-048` fixed@6b45ae8/b0dd1ee/76215ed，回归见 `tests/test_data/test_preset_splits.py`、`test_preset_collate.py`、`test_preset_class_mapping.py`）；仍存：真实下载链路无 CI E2E（`TD-036`）；`configs/examples/*.yaml` 的 `data.spec` 是占位路径，需外部真实数据；**ADE20K 预设目录名与官方布局不符**（`BUG-071` open）。
- **真实数据风险（能力已提供，默认关闭；治理暂缓）**：det GT 含自动标注（`pred_score_min` 默认 `None` 仍训练伪标签，`BUG-012` fixed）、跨 split 近重复/内容重复（`group_by` 默认 `None` 仍按旧 ratio 切分，`BUG-013` fixed；`group_by` 不做内容哈希去重 → `BUG-076` open）、分割指标默认含背景类（需显式 `exclude_background`，`BUG-014` fixed）、`group_by: dir` 在 `folder_per_class` 上产生空 val 而 `check_dataset` 仍可能 `ok=true`（`BUG-077` open）、`pred_score` 阈值语义/审计不足（`BUG-078` open）、`pred_score_min=None` 仍强制校验 `[0,1]`（`BUG-061` open）、`spec.ignore_index` 仅数据侧（`BUG-059` open）。2026-12-15 审计结论：**默认 spec 未启用治理配置，当前不能宣称真实数据 baseline 可信**；治理配置与 `RM-v2.1-09` 已暂缓（数字与明细见 [real-data-audit.md](../todo/real-data-audit.md) 与 [status.md](../todo/status.md)）。真实数据验收用例在 CI 恒 skip（`TD-029`）。
- **推理/导出的残留缺口（P2 已修大部分）**：`infer.py` 输出镜像相对目录/同 stem 冲突/读 `task` 阈值/`schema_version=1`（`BUG-047` fixed）；sidecar preprocess 与训练/推理同源（`BUG-045` fixed）；`verify(num_samples<1)` 抛 `ValueError`、`output_path_map` 用最终输出名（`BUG-046` fixed）；导出/校验失败为 `ExportError`（`BUG-053` fixed）；letterbox 反变换与 full 模式 dict 推理已修（`BUG-043`/`BUG-044` fixed）。仍存：导出图不含 decode/NMS（`LIM-012`）与 mask 生成（`TD-039`）；`DetectionPredictor` 未剥包装（`BUG-065` open）；自定义归一化旧 checkpoint 无记录（`TD-046`）；infer 输出目录迁移与旧 JSON 兼容（`TD-054`）。
- **DVX 未注册 `DATASETS`**：只能显式构造 `DVXDataset`（`DR-DATA-11`），配置驱动的 `data.dataset: dvx` 由 `tools/train.py` 特判。
- **多任务推理/导出缺失**：`build_predictor` 无多任务分支，导出体系无多任务任务类型；见 `docs/todo/unimplemented.md`。
- **新登记 open 的数据/产物类缺口**：`BUG-056`（LinearEval DDP）、`BUG-058`（YOLOv10 空 GT）、`BUG-064`（DDP 验证整批 gather）、`BUG-070`（空 loader）、`BUG-072`（`hparam_search` 默认写仓库）、`BUG-073`（tools 覆盖率）、`BUG-074`（`.gitignore` 未覆盖 `project/data`）、`BUG-075`（inventory 覆盖）、`BUG-076`…`BUG-078`（数据治理/审计）等，完整清单见 [bugs.md](../todo/bugs.md) §5。

## 6. 相关文档

- `docs/domain/artifact-contract.md`：产物字段、命名与 rank0 归属的权威定义
- `docs/contracts/03-data.md`、`docs/contracts/05-training.md`、`docs/contracts/07-inference.md`、`docs/contracts/08-export.md`
- `docs/domain/data-semantics.md`、`docs/domain/coordinates-and-masks.md`、`docs/domain/training-semantics.md`
- [01-module-map.md](01-module-map.md)、[03-training-runtime.md](03-training-runtime.md)、[04-quality-gates.md](04-quality-gates.md)
- `docs/todo/bugs.md`、`docs/todo/unimplemented.md`、`docs/todo/status.md`、`docs/todo/real-data-audit.md`
