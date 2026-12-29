# ADR-0018: S1-D 单一 DVX v2 读取、v1 退场与切分清单

> 状态: 生效（2026-12-29 按负责人确认的 `S1-CONTRACT-REVIEW.md` S1-D（选择 A）与 lead 的切换授权实施；S1-D 获批 A 范围（AC-03 身份/划分/三路子集与 AC-08 例外）已独立通过（2026-12-29，证据包 `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md`）；S1-D 实现已随 v2.0.3 本地发布（2026-12-29；本地 tag；未 push/PyPI）；不表示完整 AC-03/AC-08、S1-T/R 或真实数据 baseline）
> 受众: maintainer / 实现团队 / agent
> 更新触发: DVX v2 规格/读取/切分/转换语义、v1 退出边界、回退方式或验收状态变化时同步
> 相关: [需求基线](../requirements.md)、[实施交接](../architecture/05-next-stage.md)、[数据契约](../contracts/03-data.md)、[数据语义](../domain/data-semantics.md)、[CLI 契约](../contracts/09-tools-cli.md)、[ADR-0004](0004-dvx-dataset-standard.md)、[ADR-0016](0016-next-stage-boundaries.md)、[决策索引](README.md)

## 1. 上下文

ADR-0016 确认下一阶段只维护新 DVX，S1-CONTRACT-REVIEW 进一步确认 S1-D 采用**选择 A**：在正式切换前保留 LabelMe 检测/语义分割与路由多任务分类的等价能力，随后一次切换读取、模板、工具与测试，切换后无旧版兼容层。v1 规格（`version: 1`、`data_type`/`layout`/`parse`/`seg_mode`）、v1 扫描/切分模块与下标式 `SplitResult` 会与 v2 形成双读和双语义，无法满足“不双读、不降级、不迁移”的约束；同时 `project/data` 下的存量 spec 仍是 v1，属于仓库外只读数据，不能在本次改写。

阶段 A 已在候选包内完成原生 v2 LabelMe、路由多任务、批准切分语义与四类等价对照（外部证据 `delivery-evidence/S1/D/cutover/task-12-phase-A-report.md`）。阶段 B 需要把候选实现升级为唯一公开读取路径，并同步模板、CLI、测试、文档与证据。

## 2. 决策

1. **唯一 `version: 2`**：`load_spec`、`DVXDataset`、`tools/check_dataset.py`、`tools/train.py`（`data.dataset: dvx`）与 `convert_dataset` 只接受 `version: 2`。旧版、缺版本、混合 v1 键、未知键与不合法枚举一律 `DatasetSpecError`/`ConfigError` 并带 hint；不双读、不降级、不迁移、不静默忽略旧键。删除 v1 的 `spec/schema.py` 旧实现、`spec/scan.py`、`spec/split.py` 及旧目录扫描/切分入口；唯一实现位于 `dvisionix/data/spec/v2/`。
2. **稳定公开表面**：保留 `DVXDataset`、`load_spec`、`data.dataset: dvx`/`data.spec`、`ClassTable`、`parse_labelme_file`、`polygons_to_mask` 及非 DVX 接口。`DVXDatasetSpec` 保留为 `V2DatasetSpec` 的别名；`SampleRef` 作为公开引用类型迁至 `dvisionix.data.spec.refs`。`SplitResult`、`scan_samples`、`build_splits` 与旧 `mode/list/dir` 切分配置不再保留；v2 切分结果统一为带指纹的 `PartitionManifest`（`generate_partition_manifest` 生成，人工选择也必须经该机制取得校验值）。
3. **只读派生语义**：`data_type`、`task_names`、`task_num_classes`、`ignore_index` 从 v2 `semantics`/`tasks`/`classes` 派生，不再写进 spec；provenance 不参与逻辑保真比较。
4. **公开投影与无重算**：`DVXDataset.refs` 与 `split_result` 为公开投影。`image_size` 始终为经校验的 `(H, W)`（v1 folder 的 `None` 不再出现）；`meta` 只保留源原生元数据（folder `class_name`；LabelMe 解析诊断），用户 `attributes` 不写回；`ann_path` 只在直接 LabelMe 来源给出。传入 `split_result` 时只接受 `PartitionManifest`，校验来源/分区指纹、ID 唯一且完整、隔离；旧 `SplitResult`、裸 `{split:[id]}` 映射与下标列表明确 `SplitError`，不重算、不读回 spec 清单文件。
5. **folder 诊断与分组**：folder 未归类的非类别目录图片与 root 顶层散图继续忽略，但在 `counts`、`quality` 与告警中可见；`splits.group_by: meta` 优先使用源原生元数据（folder `class_name`；LabelMe 诊断键），缺失时回退到 `fields` 声明的记录 `attributes`，冲突时原生优先并告警，不把 attributes 写回源记录；声明的 meta 字段缺失/非法仍拒绝。转换后的分区由生成 manifest 承载，源级诊断不计入 source 指纹；转换 JSONL 不携带原生 meta。
6. **原生来源保持等价**：LabelMe 需显式 `source.labelme.shape_types`；检测仅矩形、语义分割仅多边形。保留 `ignore_labels`/`void_labels`/`image_data`/`image_size_check`/`pred_score_field`/`pred_score_min` 的既有语义；尺寸不一致在 `warn` 下汇总诊断、检查工具计入错误；伪标签丢弃不计 skip。越界/负向/退化矩形按 v2 规范严格拒绝（对 `project/data` 的只读探测为 0）；顶点不足的多边形计入 `skipped_shapes`（不生成无效多边形），不保留 v1 的宽松路径。来源级诊断不写入规范记录内容指纹。
7. **切分与转换**：`splits.type` 仅 `source`/`manifest`/`group_ratio`；`group_ratio` 保留 `stratify`/`group_by`/`group_regex`/`dir_map`（source）与种子意图，按身份、组、可选 `media_hash` 隔离；声明的分区无法同时满足非空与隔离时明确 `SplitError`，不造假验证集、不拆组、不隐式移动样本。`manifest` 固定为 `version`/`source_fingerprint`/`partition_fingerprint`/`seed`/`isolate`/`splits` 的单一结构，重复键拒绝，不读取旧清单。`convert_dataset --mode reference|copy` 写独立输出，源只读、拒绝覆盖非空输出或写入源 root、报告排他新建；直接/引用/复制保持逻辑指纹一致。
8. **CLI 与文档**：`check_dataset`/`init_dataset` 只产出/校验 v2（模板全部就地更新）；新增 `convert_dataset`；v1 专用参数明确提示，不静默忽略。`check_dataset` 保留 `--preset*`、`--json`、`--split-preview`、`--pred-score-min`、`--group-audit` 与非 DVX 预设行为。创作/分层边界不变（`layers.yaml` 未新增例外）。
9. **测试与验收口径**：旧 v1 测试按意图迁移为 v2 正反例或 v1 拒读负例，不删除适用覆盖、不新增无声 skip/xfail；四类确定性 `tmp_path` 样例覆盖常规链路，`project/data` 只读哈希与旧测试节点映射单独留证。四类公开入口装配（`tools.train.build_data` + Task transforms + DataLoader/collate + 首 batch + 训练契约 + 前向/loss）为阶段 B 核心门禁；另用最小公开 COIL-20/COCO8 子集留证，不把四类样例或公开子集当工业数据验收，不宣称训练效果。

## 3. 备选方案与取舍

| 选择 | 优点 | 代价/未选原因 |
|---|---|---|
| 单一 v2，旧格式原地拒读（采纳） | 语义唯一、避免长期双读与隐式迁移；切换可审计 | 旧 spec 不能直接训练，用户需按 v2 重写规格；`project/data` 保持只读 v1，不能作为本次验收输入 |
| 保留 v1 reader 双读/自动降级 | 旧配置继续可用 | 违反 S1-CONTRACT-REVIEW 明确约束；双语义与回归风险无法收敛 |
| 自动迁移 v1→v2 规格 | 用户迁移省事 | 无法可靠推导 v2 显式语义（shape_types、fields、切分隔离、媒体哈希）；会掩盖旧格式默认值差异 |
| 保留下标式 `SplitResult`/旧清单 | 兼容旧工具链 | 与指纹绑定、样本 ID 和隔离校验冲突；已被 2026-12-28 唯一清单决定取代 |
| 保留 v1 宽松解析与回退 | 旧数据零改动 | 越界/退化、空分区与静默移动样本会破坏 v2 明确拒绝语义；已批准按 A 收紧 |

## 4. 后果

### 正面

- DVX 只有一个读取、切分与转换实现，模板/CLI/测试/文档与 `version: 2` 一致；`check_dataset`/`init_dataset`/`convert_dataset` 不再暴露 v1 字段。
- 切分结果与转换输出可校验、可复现：`PartitionManifest` 绑定来源与分区指纹；三路转换逻辑一致。
- 四类既有能力未降级：分类、检测、语义分割、路由多任务均经公开入口真实装配与首批次/损失验证。
- 公开稳定名称尽量保留（`DVXDataset`、`load_spec`、`DVXDatasetSpec` 别名、`SampleRef`、`ClassTable`、解析原语），降低迁移面。

### 负面与风险

- **破坏性变更**：所有 `version: 1` spec、旧切分文件与旧 reader 调用方在首个加载点失败；`SplitResult`/`scan_samples`/`build_splits` 不再存在。`project/data` 四套 v1 spec 无法直接用于 v2 训练/体检，需按 v2 重写（本次未修改、不迁移、不写入）。
- v2 显式约束（`shape_types` 必填、媒体可读与哈希、严格矩形/多边形、目录未归类诊断）可能让旧数据在切换后需要补全选项或修复问题；对 `project/data` 的只读探测显示非法几何为 0，但不代表全部数据已适配 v2。
- `group_ratio` 不再提供 v1 的空分区/挪样本回退；严格拒绝会阻止一些此前“能跑”的切分。
- 公开 `meta`、`image_size`、`ann_path` 与 source 指纹口径按 v2 投影变化；依赖旧 `SampleRef.meta`（解析器 meta 与 attributes 混用）或旧 `SplitResult` 字段的外部脚本需要调整。
- S1-D 获批 A 范围已独立通过（r7）；完整 AC-03/AC-08、slow/覆盖率/GPU 发布验证、S1-T/R 与真实工业 baseline 仍不在本决定通过范围，不得据此宣称发布就绪或工业 baseline 可信。

### 风险控制

- 切换前工作树备份：`delivery-evidence/S1/D/cutover/accepted-worktree-before-switch/repo-source-before-switch.tar.gz`（含任务 17 已验收代码树），旧测试基线节点与工业数据只读哈希分别存档。
- 旧 v1 运行证据与阶段 A 等价 JSON 已保留；阶段 B 只以 v2 公共入口运行，不重跑/不依赖 v1 reader。
- `project/data` 与 3 个归档全程只读；不在仓库内写入或拷贝工业原件；转换只写 tmp/独立输出目录。

## 5. 验证与回滚

- 验证：阶段 B 测试迁移与新增（四类公开入口内存/首 batch/契约/损失、v1 全入口拒读、refs/split_result、诊断不变量）；`pytest tests -q -m "not slow"` 与全量（含 slow E2E）；`check_layering`/`check_docs`/`gen_docs_inventory --check`/ruff/black/`git diff --check`；COIL-20/COCO8 最小公开子集与只读哈希；证据在 `delivery-evidence/S1/D/cutover/phase_b/` 与阶段 B 报告。
- **回退方式（无兼容层）**：本切换不引入双读，回退必须整体进行——用备份中的切换前源码恢复 `dvisionix/data/**`、`tools/{check_dataset,init_dataset}.py`、`configs/**`、受影响的 `tests/**`、`docs/**`、`CHANGELOG.md`、`AGENTS.md`、`README.md`，删除新增的 `tools/convert_dataset.py` 与 v2 文档，恢复原 v1 测试；同时回退对应文档/清单。不得在回退后保留部分 v2 公开入口或混合切分结果。若独立审查发现公开 API 破坏不可接受、等价回归失败或范围越界，停止受影响切换并执行整体回退，再回到阶段 A 已验收状态。
- 回退后旧 v1 spec 与 `project/data` 才会重新可读；备份不含任何工业数据或在库产物。
- 独立审查（task-16/r7，2026-12-29）：S1-D 获批 A 范围（AC-03 身份/划分/三路子集与 AC-08 例外）PASS；证据包 `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md`。该结论不包含完整 AC-03/AC-08、工业 v2 适配/baseline、S1-T/R 或发布门禁。

## 6. 关联

- 契约：[数据契约](../contracts/03-data.md)（`C-DATA-06`…`C-DATA-15`）、[CLI 契约](../contracts/09-tools-cli.md)（`C-TOOL-05`/`C-TOOL-06` 与 `convert_dataset`）、[配置契约](../contracts/01-config.md)。
- 规则：[数据语义](../domain/data-semantics.md)（`DR-DATA-*`）。
- 变更记录：`CHANGELOG.md` `[2.0.3]` 的 S1-D 条目（已随 v2.0.3 本地发布，2026-12-29）。
- 证据：阶段 B 报告与 `delivery-evidence/S1/D/cutover/phase_b/`；阶段 A 基线 `task-12-phase-A-report.md`；独立审查 `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md`。
- 后续：S1-T/R、完整 AC-03/AC-08、真实数据 v2 适配与 baseline 不在本决定范围。
