# 数据语义规则（data-semantics）

> 状态: 生效（S1-D 单一 v2 切换后；v1 语义按 [ADR-0018](../decisions/0018-single-dvx-v2-switch.md) 退出）
> 受众: agent / maintainer
> 更新触发: 修改 DVX v2 spec/读取/切分/labelme 解析/预设数据集或 `data_type` 派生语义时必须同步本页
> 相关: `DR-DATA-01`–`DR-DATA-11`、[ADR-0018](../decisions/0018-single-dvx-v2-switch.md)、[ADR-0004](../decisions/0004-dvx-dataset-standard.md)、[ADR-0015](../decisions/0015-v2.1-p2-correctness-fixes.md)、[数据契约](../contracts/03-data.md)、[unimplemented](../todo/unimplemented.md)、[real-data-audit](../todo/real-data-audit.md)

本页规定「数据长什么样、类别 id 怎么来、切分保证了什么、不保证什么」。数据语义错误通常不会让训练崩溃，而是让指标偏乐观或不可复现，因此每条规则给出可执行判断与代码/测试证据。

## 1. 基础语义

### 1.1 两个基础语义（读规则前必看）

**类别表 = label id 的唯一来源。** v2 `dvx_dataset.yaml` 的 `classes`（多任务为 `tasks[*].classes`）顺序即 label id：第 i 个名字对应 id=i；重名/空名报 `DatasetSpecError`，未知 label 报 `AnnotationError`（`dvisionix/data/spec/classes.py`、`v2/schema.py`、`v2/sources.py`）。**语义分割（`semantics.annotations` 含 `polygon`）强制 `classes[0] == "__background__"`**（公开常量 `SEGMENTATION_BACKGROUND_CLASS`；栅格化背景固定填 0）。因此**调整 classes 顺序 = 改变标签语义**，历史实验不可比，属于高风险变更。

**`data_type` 是派生属性，不是 v2 spec 字段。** 由 `semantics.annotations` 与 `tasks` 推导（README 与契约 `C-DATA-06`）：

| 派生 `data_type` | v2 声明 | 样本字段（`DVXDataset` 输出） | 默认 stratify |
|---|---|---|---|
| `classification` | `annotations: [class]` + `classes` | `image`、`label` | `class` |
| `multi_task_classification` | `tasks: [{name,path,classes}]`（与 `classes` 互斥） | `image`、`label`、`task`；无统一 `num_classes` | `class` |
| `detection` | `annotations: [box]`；LabelMe `shape_types: [rectangle]` | `image`、`boxes`、`labels` | `none` |
| `segmentation` | `annotations: [polygon]` + `ignore_index`；LabelMe `shape_types: [polygon]` | `image`、`mask` | `none` |
| 无（`None`） | 例如仅 `identity`/无标注/检索语义 | 无内置训练视图字段；由扩展/后续工作包消费 | — |

`data_type` 决定 `DVXDataset` 的字段形态与 collate；任务与数据类型的匹配由三级契约在训练前校验（`DR-TRAIN-14`）。v1 的 `data_type`/`layout`/`parse`/`seg_mode`/`ignore_index` 顶层键**在 v2 一律拒绝**，不双读、不迁移。

**公开预设 = 另一套类别 id 来源，必须重映射。** COCO 的 category_id（1..90 稀疏）、Cityscapes 的 labelIds（含 19..33 void）、ADE20K 的 0..149 偏移都与 `classes` 下标不一致；预设实现按 `raw_id_to_label` / 查表重映射为连续 0-based，并暴露 `id2label` / `label2id` / `raw_id_to_label`（`BUG-048` fixed@76215ed）。**不得**把预设的原生 id 直接当 label id 使用，也不得假设预设类别数恒定（COCO 以标注文件 `categories` 为准）。

**切分不变量 ≠ 语义去重（除非显式配置 group；且 group 不覆盖内容级重复）。** v2 切分保证同一**样本 ID** 只落在一个 split；它不知道两张图是否同一帧、同一工件、连续视频的相邻帧。配置 `splits.group_by`（`dir`/`filename`/`meta` + `group_regex`）后 `group_ratio` 按组整组分配；`source`/`manifest` 只审计告警。内容级精确重复默认只报告，严格阻断需显式 `splits.media_hash: true`。真实工业数据仍未做 v2 适配/baseline，本页不宣称其可信（见 `real-data-audit.md`）。

**诊断不进逻辑指纹。** LabelMe 缺 JSON、尺寸不一致、伪标签丢弃、`imageData`、跳过形状、folder 未归类/root-loose 图片等来源级诊断写入结果/报告并告警，但不写入规范记录、内容指纹或 source 指纹；转换后的映射由固定 manifest 承载，转换 JSONL 不携带原生 `meta`。`SampleRef.meta` 只含源原生元数据（folder `class_name`；LabelMe 解析诊断），用户 `attributes` 不写回。

### 1.2 规则总表

| ID | 规则（可执行判断） | 原因 | 代码位置 | 检查方式 | 状态 |
|---|---|---|---|---|---|
| `DR-DATA-01` | classes 顺序=label id；重名/空名/未知 label 必须报错；分割 `classes[0]` 必须是 `__background__`；`tasks` 与 `classes` 互斥 | id 一旦漂移历史指标不可比；背景类错位会被当 0 号前景类 | `data/spec/classes.py`；`data/spec/v2/schema.py` | `tests/test_data/test_dvx_classes.py`、`test_seg_background.py`、`test_dvx_spec.py` | 生效（`BUG-009` fixed@751da65） |
| `DR-DATA-02` | `data_type` 从 `semantics`/`tasks` 派生，不写入 spec；`source.format/layout` 与 `annotations`/`classes` 组合受跨字段校验；v1 键拒读 | 字段形态、适配器与 collate 由声明语义唯一决定，不能双读或推断 | `data/spec/v2/schema.py`；`data/spec/v2/dataset.py` | `tests/test_data/test_dvx_spec.py`、`test_v2_spec_sources.py`、`test_v2_layering.py` | 生效（S1-D，ADR-0018） |
| `DR-DATA-03` | 切分非破坏；声明分区互不重叠/完整覆盖/非空；`PartitionManifest` 绑定 source/partition 指纹、ID 唯一完整与隔离；命中失败 `SplitError`；v1 下标 `SplitResult`/裸清单拒读；不造假 val、不拆组、不隐式挪样本 | 重叠=泄漏、漏样本=静默丢数据、空分区=假验证；陈旧清单会指向错误样本 | `data/spec/v2/splits.py`；`data/spec/v2/view.py` | `test_dvx_split.py`、`test_group_split.py`、`test_split_fingerprint.py`、`test_v2_a_splits.py` | 生效（S1-D；原 `BUG-013`/`051` 意图保留） |
| `DR-DATA-04` | `group_ratio` 按稳定 ID/组排序 + seed 确定性分配，输入顺序不影响结果；比例守恒；必需分区不能落空 | 同 seed 必须复现；空分区无法训练/验证 | `data/spec/v2/splits.py` | `test_v2_a_splits.py`、`test_dvx_split.py` | 生效（S1-D） |
| `DR-DATA-05` | `stratify` 仅 `group_ratio` 生效；分类/多任务按 `(task,label)`；检测按主类+框数分箱、空标注归 `__empty__`；缺标签/无类别归 `__unlabeled__` 并告警；`group_by` 与 stratify 正交；源/清单分组只审计 | 分层只做组内配额，不保证每类进 val；误以为「已分层=覆盖全部类别」会误读结论 | `data/spec/v2/splits.py`；`data/spec/v2/schema.py` | `test_v2_a_splits.py`、`test_split_fingerprint.py`、`test_group_split.py` | 生效（S1-D；`BUG-051` 意图保留） |
| `DR-DATA-06` | `source` 的 `dir_map` 必须覆盖样本、不重复、含 `train`、不绝对/`..`；多命中按最长目录 + warning；`manifest` 单一结构、指纹/隔离校验；旧 `mode/list/dir` 与裸清单拒读 | 显式目录/清单是用户意图，漏项与歧义必须暴露 | `data/spec/v2/splits.py`、`data/spec/v2/schema.py` | `test_dvx_split.py`、`test_split_fingerprint.py`、`test_v2_a_splits.py` | 生效（S1-D） |
| `DR-DATA-07` | labelme：`shape_types` 必填且与语义相容；`ignore_labels` 先丢；`void_labels` 保留 void（`semantics.ignore_index`，优先于 ignore）；低于 `source.labelme.pred_score_min` 的伪标签整条丢弃并单独记账；其余形状计 skip；空 shapes 保留；缺 JSON 汇总告警；未知 label 报错；**尺寸一致性按 `source.labelme.image_size_check`（默认 `error`；`warn` 汇总+`meta.image_size_mismatch`；`ignore` 不校验）**；越界/负向/退化/顶点不足矩形报错；顶点不足的 polygon 计入 `skipped_shapes`（不生成无效多边形） | 标注噪声必须可解释且不静默；伪标签不过滤会污染训练/评估；尺寸错标会让全部几何错位；v1 宽松几何会掩盖问题 | `data/parsers/labelme.py`；`data/spec/v2/sources.py`；`data/spec/v2/schema.py` | `test_dvx_parsers.py`、`test_pred_score_filter.py`、`test_image_size_check.py`、`test_seg_ignore_index.py`、`test_v2_a_labelme.py` | 生效（`BUG-012`/`014`/`052` 语义保留）；**待修** `BUG-061`（`pred_score_min=None` 仍校验值域）、`BUG-078`（阈值审计） |
| `DR-DATA-08` | `source.labelme.image_data` 默认 `ignore`（计数+告警），`error` 报错 | imageData 会让数据集体积翻倍且通常无用 | `data/spec/v2/schema.py`；`data/parsers/labelme.py`；`data/spec/v2/sources.py` | `test_dvx_parsers.py`、`test_v2_a_labelme.py` | 生效 |
| `DR-DATA-09` | `"shapes": []`（或伪标签全被过滤后）是合法**负样本**，不得丢弃；检测输出 `(0,4)`/`(0,)`；分割空标注全背景 | 丢弃负样本会让模型把「无目标」当异常/虚警上升 | `data/spec/v2/sources.py`；`data/spec/v2/view.py` | `test_dvx_dataset.py`、`test_v2_a_labelme.py`、`test_acceptance_real_data.py` | 生效 |
| `DR-DATA-10` | 训练/验证不得共享样本：DVX 由 v2 split 保证；公开数据集预设由训练入口分别以 `train=True/False` 构造并推导不同 split，显式 `data.split`/`data.image_set` 拒绝；**内容级重复与 `group_by: dir` 空 val 属治理缺口**（`BUG-076`/`077` open；v2 更默认拒绝不可满足的 group_ratio 空分区） | val==train 时指标含泄漏 | `tools/train.py`；`data/spec/v2/splits.py`；`data/presets.py` | `test_preset_splits.py`、`test_v2_a_splits.py`、`test_split_fingerprint.py`、`test_e2e_configs.py` | 生效（`BUG-007`/`008` fixed；`BUG-076`/`077` open） |
| `DR-DATA-11` | `DVXDataset` 不注册 `DATASETS`（直接实例化或 `data.dataset: dvx` + `data.spec`）；公开属性只读，`refs`/`split_result` 为投影；不保留 v1 reader/旧字段 | 注册后 `build_dataset` 无法携带 spec/split 语义；只读避免共享可变状态 | `data/dvx_dataset.py`；`data/spec/v2/view.py` | `test_dvx_dataset.py`、`test_v2_a_parity.py`、`test_v2_layering.py` | 生效 |

## 2. 关键规则展开

### DR-DATA-01 / 02 类别、语义与 `data_type`

- `classes` / `tasks[*].classes` 为有序类别表；未知 label 报 `AnnotationError`；`polygon` 语义要求 0 号背景类（`tools/init_dataset.py` 草稿自动补 `__background__`）。
- v2 无顶层 `data_type`/`layout`/`parse`/`ignore_index`；这些 v1 键整体拒读（`DatasetSpecError`，含 hint）。`data_type` 由 `V2Dataset`/`DVXDataset` 派生只读属性提供，训练契约与 collate 使用该派生值。
- `source.format` 决定适配器；`semantics.annotations`、`classes`/`tasks`、来源能力必须相容（如 folder 不提供 box、LabelMe 不提供记录级 class、身份仅 CSV/JSONL）；不静默推断或忽略。

### DR-DATA-03 / 04 / 05 / 06 切分

- **类型**：`splits.type: group_ratio`（比例/种子/分层/分组/`media_hash`）、`source`（`dir_map` 或 yolo `split_dirs`）、`manifest`（唯一指纹清单）。
- **不变量**：每个声明分区非空、互不重叠、并集等于全部规范样本；不满足即 `SplitError`。v1 的 `train` 兜底/空 val 允许**已按批准退出**：不造假验证集、不拆身份/组、不隐式挪样本。
- **确定性**：`group_ratio` 先按稳定 ID/组排序再按 seed 分配；输入顺序不影响结果。
- **分层**：分类/多任务按 `(task,label)`；检测按主类 + 框数分箱、空标注 `__empty__`；无法分层的样本归 `__unlabeled__` 并告警；`source`/`manifest` 不应用 `stratify`。
- **分组**：`group_by`= `dir`/`filename`/`meta`；`meta` 优先源原生元数据（folder `class_name`；LabelMe 诊断键），缺失回退 `fields` 声明的 `attributes`，原生与 attributes 冲突时原生优先并告警、不写回；`group_regex` 对 dir/filename 是正则（首个捕获组），对 meta 是字段名。
- **清单**：`version: 2` / `source_fingerprint` / `partition_fingerprint` / `seed` / `isolate` / `splits`；重复键拒绝；人工分区必须经 `generate_partition_manifest` 生成校验值，不接受手写猜测；`DVXDataset(split_result=...)` 校验后使用、不重算、不读回 spec 清单。旧 `SplitResult`/下标清单/裸映射明确 `SplitError`。
- **来源目录**：`dir_map` 相对 root（多任务相对 `task.path`）；未覆盖、绝对路径、`..` 逃逸拒绝；多命中按最长目录 + warning；必须含 `train`。

### DR-DATA-07 / 08 / 09 labelme 与负样本

- 选项全部在 `source.labelme`（`shape_types`、`ignore_labels`、`void_labels`、`image_data`、`image_size_check`、`pred_score_field`、`pred_score_min`）；不再有 `parse.labelme.*`。
- 检测仅矩形；语义分割仅多边形；`ignore_labels` 在未知标签检查前丢弃；`void_labels` 优先并写入 `SampleRef.ignore_segments`，取样本时以 `semantics.ignore_index` 覆盖类别掩码（后写覆盖、void 优先）；伪标签低于阈值整条丢弃、另记 `pseudo_dropped`、不计 skip；尺寸不一致在 `warn` 下写 `SampleRef.meta` 并汇总告警、`check_dataset` 计入 errors（exit 1）。
- 缺同名 JSON 的图片跳过并聚合告警；`"shapes": []` 为合法负样本；未知 label/坏 JSON/坏点列/越界、负向、退化矩形报 `AnnotationError`；顶点不足的 polygon 计入 `skipped_shapes`；转换来源（JSONL/CSV/YOLO）的标注不再有 `ann_path`/原生 meta。

### DR-DATA-10 / 11 数据集入口与投影

- `DVXDataset` 构造期读取/校验 spec 与来源、解析或校验切分；`split_result` 只接受 `PartitionManifest`，按来源/分区指纹、ID 唯一完整、隔离校验，陈旧/不符 `SplitError`；不重算切分；不写源文件。
- 公开属性：`spec`/`split`/`data_type`/`classes`/`task_names`/`num_classes`/`task_num_classes`/`ignore_index`/`task_type`/`refs`/`split_result`；`refs` 每次新副本，`image_size` 总为 `(H,W)`，`meta` 仅源原生，`ann_path` 仅直接 LabelMe。掩码取样本时按需栅格化（背景 0、int64、void 覆盖），不缓存。
- 未注册 `DATASETS`；训练入口经 `data.dataset: dvx` + `data.spec` 使用；检测/分割 DataLoader 必须显式传 `collate_fn`，分类/多任务用默认 collate。
- v1 兼容层退出：`SplitResult`/`scan_samples`/`build_splits`/`scan_labelme`/`scan_folder_per_class` 不导出、不存在；`DVXDatasetSpec` 保留为 `V2DatasetSpec` 别名；`SampleRef` 为公开投影类型（`data.spec.refs`）。回退只能整体回到切换前备份（ADR-0018），不得双读。

## 3. 已知边界

| 边界 | 影响 | ID/关联 |
|---|---|---|
| 真实数据 `project/data` 仍为 v1 规格 | 本切换不改写、不迁移；四套 v1 spec 在 v2 入口直接拒读；真实数据 baseline 仍不可信、治理暂缓 | `real-data-audit.md`、[ADR-0018](../decisions/0018-single-dvx-v2-switch.md) |
| 内容级精确重复 | 默认报告、不跨 split 阻断，除非显式 `splits.media_hash: true`；v1 审计内容重复未纳入 source 指纹默认隔离 | `BUG-076`（open） |
| `group_by: dir` 空分区 | v2 `group_ratio` 无法满足声明分区时明确拒绝，不再产出空 val；真实数据治理未重跑 | `BUG-077`（open） |
| 伪标签阈值/审计 | `pred_score_min=None` 仍校验 `pred_score∈[0,1]`；空 GT 来源与 per-split/per-class 构成不足 | `BUG-061`、`BUG-078`（open） |
| 检索协议 | v2 schema 声明 `protocols.retrieval` 并生成报告；S1-R 内置检索任务/评价使用（val 派生/test 固定协议，D 报告原样保留）；R2 训练使用 `pair_relations=true` 下的 train 内 `ignore_pair`，正负仍由身份定义；R2 已按获批范围独立通过（task-29 R2 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`；仅 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04 获批范围） | `LIM-006`/`LIM-009`、[10-retrieval.md](../contracts/10-retrieval.md) |
| 来源适配范围 | folder/csv/jsonl/yolo/labelme；COCO 等非 DVX 预设不变；v2 不解析实例掩码/提示/轨迹 | [ADR-0016](../decisions/0016-next-stage-boundaries.md)、`LIM` |
| 严格几何 | 越界/负向/退化/顶点不足矩形拒绝；顶点不足 polygon 计 skip；v1 宽松路径不保留（对 `project/data` 只读探测的非法矩形为 0） | `C-DATA-10`、[ADR-0018](../decisions/0018-single-dvx-v2-switch.md) |
| S1-T 读取边界 | 扩展任务只读 `data_semantics`（`data_type`/`annotations`）与 `fingerprints.data/splits`；DVX 数据必须显式声明可接受类型或必需标注，不因缺 `data_type` 放行；非 DVX 仍走旧渐进契约。本页数据规则/代码不因 T 变更 | `C-TRAIN-17`、[ADR-0019](../decisions/0019-s1t-explicit-task-extensions.md) |

> 预设公开数据集、`Sample`/collate/transforms 的规则继续由 [数据契约](../contracts/03-data.md) `C-DATA-01`…`C-DATA-13` 定义；本页 `DR-DATA-*` 聚焦 DVX 语义与切分不变量。`DR-DATA-07` 的 `BUG-061` 不因 S1-D 切换而关闭。
