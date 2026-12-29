# ADR-0020: S1-R 图像检索（内置受信任务、共享向量模型与精确检索 Pipeline）

> 状态: 生效（2026-12-29 负责人批准 S1-R-CONTRACT-REVIEW；R1、R2 已按获批范围独立 PASS（task-29 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`）；仅 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04 获批范围；R1/R2 已随 v2.0.3 本地发布（2026-12-29；本地 tag；未 push/PyPI）；不表示完整 AC-07、C++/DAG/向量数据库/S2、GPU/DDP、训练内自动导出或真实数据效果）
> 受众: maintainer / 实现团队 / agent
> 更新触发: S1-R 范围、内置 retrieval 任务/向量模型、评价/校准口径、索引与向量导出兼容规则变化时
> 相关: [需求基线](../requirements.md)、[下一阶段](../architecture/05-next-stage.md)、[契约](../contracts/10-retrieval.md)、[配置](../contracts/01-config.md)、[导出](../contracts/08-export.md)、[工具](../contracts/09-tools-cli.md)、[ADR-0016](0016-next-stage-boundaries.md)、[ADR-0017](0017-s1m-model-spec-composition.md)、[ADR-0018](0018-single-dvx-v2-switch.md)、[ADR-0019](0019-s1t-explicit-task-extensions.md)

## 1. 上下文

`S1-R-CONTRACT-REVIEW.md`（负责人 2026-12-29 确认）要求以 R1（精确检索、小样本监督、评价、提取/比对/精确索引、向量 ONNX）与 R2（度量学习/身份采样）分批交付；复用 S1-M 严格模型规格、DVX v2 只读身份/协议与 S1-T 共享装配/Trainer。既有实现只有 `protocols.retrieval` 的声明/校验/报告（LIM-006/LIM-009），没有公开向量模型、检索评价、索引或向量导出入口。R1 已按 task-29 最终审查独立通过（`delivery-evidence/S1/R/review/S1-R-r1-final-review.md`）；R2 追加 `identity_batch`、batch-hard 度量/联合目标与训练侧 ignore，并已按获批范围独立通过（task-29 R2 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`）。

关键约束：

- 不改 DVX v2 格式、Trainer/checkpoint/旧 resume-hash-DDP-AMP、S1-T 外部授权或旧 TASK_TYPES 五项映射；不改 S1-D 数据主体；不新增重量级依赖。
- 检索任务必须是**内置受信**描述符（惰性工厂、外部不可占名、不伪造 `extensions.json`），普通 import 不触发任务注册或第三方插件加载。
- 向量模型 `forward/embed` 只能返回归一化向量；训练头只供监督动作调用；无 head 的模型是合法向量模型但不能监督训练。
- 索引/实验元数据不是插件授权或权重信任来源；同维不等于兼容，必须绑定实际权重内容、完整预处理、特征空间与距离规则。

## 2. 决策

1. **内置受信 retrieval 描述符**：`extensions._builtin_task_names()` 预留 `retrieval`，外部 `register_task/load_plugins` 拒绝占名；`retrieval` 不进入 `_TASKS`/`TASK_SOURCES`/`TASKS`。`dvisionix.assembly` 通过惰性工厂解析内置描述符，复用 `_ExtensionTask(builtin=True)`、同一配置校验/Trainer；内置模式不写/不读 `extensions.json`、不走插件来源。旧五项 `TASK_TYPES`/`_TASK_MAPPING` 保持。
2. **向量模型**：新增 `model.type: embedding_model`（`EmbeddingModel`），字段 `backbone/pooling/projection/normalize` 及可选 `head/num_classes`；全部经 S1-M `_build_scope`/`_build_node` 严格规格构建，多尺度须显式 `select_level`，最终必须 `normalization=l2`。构造期核验 head 显式输入维度（`in_channels`/`in_features`）与真实向量宽度，缺失时按已验证维度注入；实际头输入/输出维度不符以带 `path/expected/actual` 的领域 `ConfigError` 拒绝，不等到首个 matmul。`forward/embed` 仅归一化向量，`forward_with_head` 才调用 head 一次。
3. **v2 身份只读视图**：train 标签只由 train split 的 `(namespace,id)` 排序稳定映射，独立于类表；val 派生 `all-val-leave-self-out/v1`（仅 val、剔除自身，不回落 test）；test 只读 v2 固定 Query/Gallery 并保留 D 协议报告原样；不改 D 的 ignore/negative 语义与数据格式。
4. **配置与校验**：新增/启用已批准键：`task.feature_space/similarity/recall_at/threshold/far/calibration_spec/calibration_split`、`data.dataset: dvx/spec/image_size/mean/std`、`export.entry: embed`（**仅 retrieval 配置**登记 `KNOWN_TOP_LEVEL`；非 retrieval 保持旧未知键告警/忽略）；R2 追加 `task.objective`（`supervised` 默认/`metric`/`joint`；`margin` 仅 metric/joint 默认 0.2、范围 [0,2]；`metric_weight` 仅 joint 默认 1.0、>0）与只在训练的 `task.sampler`（`identity_batch`，P/K≥2），未知/不适用组合前置拒绝。`supervised`/`joint` 训练需显式 head/num_classes 且与 train 身份数一致；`metric` 不要求 head（配置了也不调用）；DDP/AMP/多设备、headless 的 `supervised`/`joint`、`training.export_best_onnx` 在数据/模型/checkpoint 前拒绝。校准必须指向独立 v2 spec/split，与主数据集全部身份+媒体哈希不重叠；非法/缺失/重叠前置拒绝，合法不足（无正负对等）在报告中写不可计算原因。
5. **评价与候选 helper**：唯一候选选择 helper 计算 `候选=声明 gallery−自身−ignore_pair 邻点`（`negative_pair` 保留可排名）、正例=同身份（剔自身）±显式关系且限制在候选；无身份 query 保持不可计算，D/派生报告仅作为对照摘要不覆写。evaluator 复用 task-27 纯指标内核计算三套口径：检索 Recall@K/mAP、验证 ROC-AUC（正负对全量、并列 0.5）及独立校准阈值下的 TAR@FAR、对象跨视角 ReID CMC@K/mAP；阈值只从校准集选择、只在 test split 应用，无校准/分母不足不写假 0/NaN。报告遍历声明的唯一 Query/Gallery 全集并记录三个分母与候选排除计数。
6. **公共精确检索 Pipeline 与 CLI**：新增 `dvisionix.retrieval.{extract_embeddings,compare_embeddings,build_index,query_index}` 与 `tools/retrieval.py extract|compare|index|query`，共享同一预处理/特征空间/权重 provenance。产物为版本化本地 JSON；索引保存有序 `sample_ids/vectors`、`gallery_fingerprint` 与 `index_fingerprint`，绑定完整 state_dict（含训练头，保守）与完整预处理指纹；查询/索引不加载模型权重/插件，不兼容即拒绝。阈值是调用方未校准参数（`score>=threshold`），与 TAR 校准分离。
7. **向量导出**：仅受信内置 retrieval 描述符的已验证 `export.entry: embed` 计划可由 `tools/export.py` 执行；输入名 `image`、唯一输出 `embedding`，不含 head/类分数/阈值/索引。复用现有 ONNX 导出与 `--trusted` 语义；sidecar 保留原结构并在 `extra` 增加 entry/特征空间/维度/权重结构/完整预处理 provenance；`PreprocessSpec` 仅追加可选 `extra`，旧字段/旧任务 sidecar 兼容。外部插件导出拒绝路径和旧 `tools/infer.py` 不变。
8. **分层与范围边界**：新增 `dvisionix.retrieval`（level 1）与 `dvisionix.metrics.retrieval`（shared level 3）登记；保留窄 `embedding.py -> composer.py` 分层例外，无新增泛例外。R2 在本决策与已批准契约范围内实现，不扩展到训练内自动导出、C++/DAG/向量数据库/S2、GPU/DDP 检索或任意挖矿算法目录。
9. **R2 身份采样与目标**：`identity_batch` 仅用于 train，每批 P 个不同身份各 K 个不同样本；按稳定 `sample_id` 排序、以 `(seed, 绝对 epoch, 身份)` 局部 RNG 分 K 组，按剩余完整组最多选 P 个身份（同余量 seed+epoch 稳定轮换）；批数在构造期固定供调度器推导，不复制/回退普通采样，不要求身份数整除 P；`epoch_report(epoch)` 显式记录尾样本、不足身份、部分余样、未用完整组与守恒，`training.batch_size` 只控制 eval；val/test 全量顺序保留末批。`metric` 在 L2 向量上计算 batch-hard `d=1-cos`（最远合法正例/最近合法负例，距离并列按稳定 `sample_id`），仅 `protocols.retrieval.pair_relations=true` 且两端在 train 的 `ignore_pair` 从候选排除，正负标签仍由身份定义；统计 `valid_anchors`/`active_anchors`/`missing_positive`/`missing_negative`，整批无有效项在反向前 `ExtensionError`，合法但 margin 已满足的零损失不拒绝。`joint = CE + metric_weight * metric_loss`，单次 `embed` 取得 embedding 后由私有 `_head_logits` 在同一 embedding 上调 head 一次；无有效项拒绝而不降级 CE。R1 默认 supervised、评价/校准/索引/导出与 Trainer/checkpoint/hash、DDP/AMP/resume 行为保持。

## 3. 备选方案与取舍

| 方案 | 取舍 |
|---|---|
| 把 retrieval 注册进外部 `_TASKS` 或旧 TASK_TYPES | 会伪造插件/扩展 sidecar 语义并破坏旧五项对照；拒绝 |
| 另建第二 Trainer/评估循环 | 会复制计数、末次批、checkpoint/恢复语义；拒绝，复用共享 `Trainer` |
| 用 config_hash/PreprocessSpec 四字段绑定索引 | 同维不同权重/变换会被误用；拒绝，使用实际 state_dict + 完整预处理描述/指纹 |
| 忽略关系仅从 positives 移除、候选图库保留 | 会造成自身/ignore 命中与分母漂移；拒绝，候选 helper 真正排除 ignore 且保留 negative |
| 校准阈值从测试集选或缺失时伪造数值 | 会造成 TAR 泄漏/假通过；拒绝，独立校准校验并报告不可计算原因 |
| 在仓库新增 retrieval 官方配置模板 | 现行官方配置门禁把 `task_type in TASK_TYPES` 作为旧五项对照；本批不修改该对照，证据配置放仓外 `delivery-evidence/S1/R/integration/config.yaml`（可复制），后续如需入库模板须单独更新门禁设计 |

## 4. 后果

- 正面：R1 精确检索可用同一配置/装配/Trainer 训练与全量复评；R2 增加确定性身份批采样、batch-hard 度量与联合目标、显式训练 ignore 和统计/尾项诊断；向量/头隔离、候选排除与三套指标可审计；索引/导出与完整预处理、实际权重和特征空间绑定；旧任务/旧导出/外部插件路径保持。
- 负面/限制：训练自动 `export_best_onnx` 仍不支持（必须显式 `tools/export.py`）；evaluator 的 TAR 仅 test 应用、校准独立材料需显式配置；全量权重指纹为保守绑定（head 改变也拒绝重用，不宣称签名/真实性）；R2 仅覆盖已批准采样/目标和训练 ignore，不提供任意挖矿/其它损失/向量数据库/C++/S2；不承诺训练效果（本地发布事实见 status）。
- 获批范围与边界：仅覆盖 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04；不覆盖完整 AC-07、C++/DAG/向量数据库/S2、GPU/DDP、训练内自动导出或真实数据效果（本地发布事实见 status）。
- 风险：真实 COIL 子集只证明功能与口径，非效果基线；新增索引/校准文件是本地 JSON，不提供密码学签名。

## 5. 验证与回滚

- 验证：R1 最终独立审查 `delivery-evidence/S1/R/review/S1-R-r1-final-review.md`（已 PASS；R1 实现/证据见 `integration/`、`seam/`、`metrics/`、`repair/`、`repair2/`、`repair3/`；独立全量与覆盖率见该审查及 [status](../todo/status.md)）；R2 证据 `delivery-evidence/S1/R/r2/`（COIL 32/16/32 P4/K2 的 headless metric 与 joint 真实小模型训练、有限非零梯度/参数更新、单次编码/单次 head 计数、P4K3 尾项与 P5K2 早拒、确定性/绝对 epoch/受控中断恢复的采样与优化步、手算 active/zero/无有效锚点/并列/ignore、合成 v2 的 ignore 开关训练、R1 评价/校准/索引/导出等价与批次不变性）；测试 `tests/test_training/test_s1r_retrieval_r2.py`、`tests/test_config/test_s1r_retrieval_config.py`、`tests/test_tools/test_s1r_retrieval_export.py` 等。R2 最终独立审查（task-29）PASS（报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`）：独立全量 **2376 passed / 1 skipped / 0 failed**（收集 **2377**，覆盖率 **90.78%**，540.67s）、R2 聚焦 **136 passed**（22.10s）；1 skipped 为 torchrun-only `tests/test_training/test_ddp_smoke.py:31`；执行者 task-33 记录同为 2376/1、2377、90.78%（540.86s），两者分列见 [status](../todo/status.md) §3.6/§5。
- 回滚：R1 改动集中在新增 `dvisionix/retrieval/**`、`training/tasks/retrieval.py`（仅在 S1-R 内置任务范围）、`assembly.py`/`config/schema.py` 的 retrieval 窄分支、`inference/preprocess.py` 的 `extra` 追加与 retrieval 分支、`export/onnx_exporter.py` 的向后兼容 `result_extra`、`tools/retrieval.py`/`tools/export.py` 窄入口与测试/证据；R2 增量集中在 `training/tasks/retrieval.py`（sampler/objective/ignore）、`models/embedding.py` 私有 `_head_logits`、`assembly.py` train batch sampler 接线、查询配置校验/测试/文档与 `delivery-evidence/S1/R/r2/`；外部插件规则、旧 TASK_TYPES、Trainer/checkpoint/DVX v2 未改。回滚时按对应证据 README 的文件清单恢复，保留旧任务与已完成 S1-D/T 及 R1/R2 获批范围产物；R2 已按获批范围独立通过，仍不声称完整 S1-R 或超范围能力。

## 6. 关联

REQ-R01/R02/R03、REQ-T04、REQ-X01/X04；AC-04、AC-07 向量子集、AC-08；仓外 `S1-R-CONTRACT-REVIEW.md`（已批准契约）；[10-retrieval.md](../contracts/10-retrieval.md)、[16-retrieval.md](../guides/16-retrieval.md)、[status](../todo/status.md)；最终独立审查 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`（R1 报告 `S1-R-r1-final-review.md`）。
