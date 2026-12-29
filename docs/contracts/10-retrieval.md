# 图像检索契约（retrieval）

> 状态: 生效（S1-R R1、R2 已按获批范围独立通过；仅 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04 获批范围；不表示完整 AC-07、C++/DAG/向量数据库/S2、GPU/DDP、训练内自动导出、真实数据效果或发布通过）
> 受众: agent / 维护者 / 使用方
> 更新触发: 修改 `dvisionix/retrieval/**`、`embedding_model`、内置 retrieval 描述符/评价/校准、检索索引/导出或 `tools/retrieval.py` 时**必须**同步
> 相关: [README.md](README.md)、仓外 `S1-R-CONTRACT-REVIEW.md`（已批准契约）、[05-training.md](05-training.md)、[07-inference.md](07-inference.md)、[08-export.md](08-export.md)、[09-tools-cli.md](09-tools-cli.md)、[ADR-0020](../decisions/0020-s1r-retrieval.md)、[status](../todo/status.md)

本契约覆盖 S1-R R1 与 R2：内置受信 `retrieval` 任务、`embedding_model`、v2 身份视图、三套评价口径/校准、公开四函数、精确本地索引、受信内置向量 ONNX 导出，以及 R2 的 `identity_batch` 训练采样、`supervised`/`metric`/`joint` 目标与训练侧显式 `ignore_pair`。C++/DAG/向量数据库/S2 部署不在本文件承诺范围。R1 与 R2 均已按获批范围通过独立审查（R2 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`）；不表示完整 AC-07、C++/DAG/向量数据库/S2、GPU/DDP、训练内自动导出、真实数据效果或发布通过。

## 1. 模型 `embedding_model`（`EmbeddingModel`）

### C-RET-01 `EmbeddingModel` 组合与向量/头隔离

| 项 | 内容 |
|---|---|
| 注册键 | `MODELS`：`EmbeddingModel` / `embedding_model` |
| 构造字段 | 必填 `backbone`、`pooling`（单组件或非空顺序列表；多尺度显式 `select_level`）、`projection`、`normalize`；可选 `head`、`num_classes`。全部经 S1-M `_build_scope`/`_build_node` 严格规格/连接/输出语义校验；最终必须 `feature_vector`、整型通道和 `normalization=l2` |
| 输出 | `forward(image)` / `embed(image)` 仅返回 `[B,D]` L2 归一化向量，**不调用 head**；`forward_with_head(image, labels)` 编码一次并调用 head 一次，输出须为与配置一致的 `[B,C]` logits。R2 joint 复用同一 `embed` 结果、通过私有 `_head_logits` 调用 head 一次，不改变公开方法签名与行为 |
| 头维度校验 | 构造期用已验证的向量宽度核对显式 `head.in_channels`/`head.in_features`；缺省时按该宽度注入；对已构建 head 的真实输入宽度（weight/Linear 首层）与输出维度核验，不匹配抛 `ConfigError`，消息含路径/expected/actual；不等到首个 matmul |
| 无 head | 合法向量模型（可提取/导出/独立复评，`forward/embed` 可用）。`task.objective` 缺省或显式 `supervised`/`joint` 的训练需要 `head`/`num_classes`，缺 head 前置拒绝；`objective: metric` 可在无 head（也可有但不用 head）的向量模型上训练、独立复评、提取与导出；非训练上下文默认无 objective 的 headless 仍允许，显式 `supervised`/`joint` 仍拒绝；headless 写 `model.num_classes` 或顶层 `loss`/`metrics` 仍按原规则拒绝 |
| 权重指纹 | 检索 provenance 对完整 `state_dict`（参数+缓冲，保守包含训练头）计算 SHA-256；`model_id`、`model_structure_sha256`、`model_weights_sha256` 仅作可复现/兼容绑定，不承诺签名或真实性；config hash 不替代实际权重 |
| 实现位置 | `dvisionix/models/embedding.py`；schema `dvisionix/config/schema.py`；组合辅助 `dvisionix/models/composer.py` |

## 2. 内置受信任务、配置与训练

### C-RET-02 内置 `retrieval` 描述符与配置

| 项 | 内容 |
|---|---|
| 任务解析 | 精确小写 `task_type: retrieval` 由框架内置惰性工厂解析（`assembly._get_builtin_descriptor`），**不在**外部 `_TASKS`/`TASKS`；大小写/空白/连字符变体不按旧工具别名归一化，工具任务解析直接拒绝；`extensions._builtin_task_names()` 预留该名，外部注册/加载占名拒绝；普通 import 不注册任务/不加载插件 |
| 同路装配 | 复用 S1-T `_ExtensionTask(builtin=True)`、配置校验、同一 `Trainer`；`is_extension_task=False`、不写/不读 `extensions.json`、不要求/加载 plugin 来源；外部插件规则与旧五项 TASK_TYPES/`_TASK_MAPPING` 不变 |
| 允许配置键 | `task.feature_space`（非空语义名）、`task.similarity: cosine`、`task.recall_at`（默认 `[1,5]`，正整数唯一非空）、可选 `task.threshold`（有限数值，调用方阈值、未校准）、`task.far`（[0,1]）、`task.calibration_spec`+`task.calibration_split`（必须同时提供；split∈train/val/test，指向独立标注 v2 spec）、`task.objective`（R2，见 C-RET-07）、`task.sampler`（R2，仅训练用，见 C-RET-07）、`export.entry: embed`（仅 retrieval 的顶层结构键，见 C-RET-06） |
| 早拒 | 未知 task 键、非法/不适用 objective 或 sampler 组合、单边 calibration 配置、非 cosine/非法 recall/far、非 `embedding_model`、监督目标（`supervised`/`joint`）缺 head/num_classes、head 配置不一致、data 非 dvx/缺 spec/显式 image_size、未知 data 键、AMP、strategy 非 auto/none、非空 devices、`training.export_best_onnx`、顶层 loss/metrics 均在数据/模型/checkpoint 前领域错误；训练数据集构建前对 `supervised`/`joint` 核对 train 唯一身份数==配置类别数、对 `identity_batch` 预检至少 P 个身份有 K 样本；模型构建后对 `supervised`/`joint` 核对 head 实际维度与 train 身份数（`metric` 不要求/不使用 head）。任何任务使用 `embedding_model` 时 `training.export_best_onnx` 一律禁用（见 C-RET-06 自动导出禁用） |
| 数据视图 | 只读 DVX v2：train 按 `(namespace,id)` 排序稳定标签；val 独立派生 `all-val-leave-self-out/v1`（仅 val、剔自身、不回落 test）；test 仅读 v2 固定 Query/Gallery 并与 `eval_split` 一致，保留 D 协议报告原样；不改 `dvisionix/data/**` |
| 训练 | R1 默认 `supervised` 交叉熵不变；R2 增加 `metric` 与 `joint`（C-RET-07）及可选 `identity_batch` 训练采样；一次编码；有限损失/梯度与真实优化步；恢复沿用标准 checkpoint/config_hash（内置语义），不引入扩展 sidecar；仍不支持训练内自动 ONNX 导出 |
| 实现位置 | `dvisionix/training/tasks/retrieval.py`、`dvisionix/assembly.py`、`dvisionix/extensions.py`、`dvisionix/config/schema.py` |

### C-RET-03 完整预处理与私有记录

| 项 | 内容 |
|---|---|
| 预处理 | 固定 RGB、cv2 `IMREAD_COLOR` 解码/BGR→RGB、直接拉伸 `cv2.resize` 到 `image_size×image_size`（`INTER_LINEAR`、无抗锯齿、不保比例）、无 crop/pad/augment、`/255`→mean/std→float32 CHW；完整 descriptor+fingerprint 记录 decode/color/resize/interpolation/aspect/crop/pad/normalization/layout/dtype/augmentation |
| 共享 | 训练/验证/复评、`tools/retrieval.py`、`tools/export.py` 与 sidecar 使用同一 descriptor/fingerprint；`PreprocessSpec` 追加可选 `extra`（旧字段/旧任务 sidecar 可读可验证），`PreprocessPipeline.from_task("retrieval", ...)` 复用同一变换 |
| 私有 seam | 训练任务暴露 `task.retrieval_seam={schema_version:1, records, context}`；records 含 `sample_id/embedding/identity/split/media_sha256`（无 label）；context 含 split/mode/feature_space/similarity/recall_at/threshold(+未校准语义)/far、preprocessing、data(fingerprints/media_hashes/relations)、protocol、模型 provenance、`objective`/`sampler`（R2）与 `pair_relations_source`；只作为内部评估/索引集成输入 |
| 训练关系诊断 | train `RetrievalDataset` 暴露 `training_ignore_pairs`（仅 `protocols.retrieval.pair_relations=true` 且两端都在 train 的 `ignore_pair`）与 `training_relation_report`（开关、来源、训练内忽略对、训练外忽略计数）；不改变正负例定义，不静默启用缺失/关闭的协议 |

### C-RET-07 R2 身份批采样与度量/联合目标

| 项 | 内容 |
|---|---|
| `task.sampler` | 可选，仅训练使用：`{type: identity_batch, identities_per_batch: P, samples_per_identity: K}`，`P>=2`、`K>=2` 且为整数（bool/浮点/缺键/未知键/未知 type 拒绝）。每批 P 个不同身份各 K 个不同样本；不复制样本、不回退普通随机采样；至少 P 个身份拥有 ≥K 样本否则在构造/数据阶段拒绝（错误列出身份样本数）；val/test 仍按原顺序遍历全部样本并保留非整除末批；`training.batch_size` 只控制 eval loader，不覆盖 P×K |
| 采样确定性与批数 | 每身份样本按稳定 `sample_id` 排序，使用 `(seed, 绝对 epoch, 身份 (namespace,id))` 派生的局部 RNG 分成 K 组；每批按“剩余完整组最多”选择 P 个不同身份（相同余量按 `(seed, epoch)` 稳定轮换），不使用复制/补齐。批数只由各身份的完整组数量在构造期确定（`len(sampler)`），epoch 间固定并供 Trainer 在推导调度器步数前使用；身份数不要求整除 P，剩余组/尾样本不进入批次也不静默丢弃 |
| 尾项与守恒报告 | `IdentityBatchSampler.epoch_report(epoch)`（以及迭代后当前 epoch 报告）显式列出：批数、总/使用/未使用样本数、排序后的 `used_sample_ids`/`unused_sample_ids`、`batch_sample_ids`、`batch_identities`、不足 K 的身份及全部样本、完整组后的部分余样、未使用的完整组，以及 `used+unused==total`/无重复样本的守恒标记。训练结束/恢复后同一 seed+epoch 重建相同序列；`set_epoch` 使用绝对 epoch |
| `task.objective` | 默认 `supervised`；可选 `metric` 或 `joint`。仅 `metric`/`joint` 接受 `margin`（默认 `0.2`，有限且 `[0,2]`）；仅 `joint` 接受 `metric_weight`（默认 `1.0`，有限且 `>0`）；未知字段/类型/不适用字段前置 `ConfigError`；`supervised` 仍要求 head/num_classes 且与 train 唯一身份数一致；`joint` 同样需要 head/num_classes 并核对实际维度；`metric` 不要求 head，配置中若有 head 也不调用它 |
| batch-hard 度量 | 在 L2 归一化向量上使用 `d=1-cosine`（clamp 到 `[0,2]`）；正例=同身份且非自身的其他样本，负例=不同身份样本；仅当 `protocols.retrieval.pair_relations=true` 时，训练内且两端均在 train 的显式 `ignore_pair` 从该锚点的正负候选中排除（对称、按稳定 `sample_id` 判定；`positive_pair`/`negative_pair` 不改训练标签或类别空间）。每个锚点取最远合法正例与最近合法负例（距离并列按最小稳定 `sample_id`），损失 `relu(d_pos-d_neg+margin)`；无合法正例/负例的锚点分别计入 `missing_positive`/`missing_negative`；同时具备合法正负例为 `valid_anchors`，其中 margin 实际被违反（损失>0）的为 `active_anchors`；合法但 margin 已满足的锚点贡献 0 损失且不拒绝。整批 `valid_anchors=0` 时在反向前抛 `ExtensionError`（含计数，不产生 NaN 或伪更新） |
| joint 与单次前向 | `metric` 仅调用 `embed` 一次并返回 metric loss；`joint` 用一次 `embed` 取得 embedding，再在同一 embedding 上调用 head 一次，总损失 `CE + metric_weight * metric_loss`；不得二次编码/二次 head。joint 无有效锚点时先拒绝整个批次，不静默降级为 CE；`supervised` 路径仍为原 `forward_with_head` 一次编码一次 head |
| 统计与日志 | step 结果包含 `loss`、`metric_loss`（`joint` 另有 `ce_loss`/`acc`）及 `valid_anchors`/`active_anchors`/`missing_positive`/`missing_negative`；`metric` 另含 `metric_loss`；`task._last_objective_stats` 记录 objective、`anchors`、上述计数、`margin`、`ignored_pairs_in_batch`；Trainer 按 batch 加权记录 `train_*` 日志，不改变 R1 评价/校准/索引/导出字段与口径 |
| 实现位置 | `dvisionix/training/tasks/retrieval.py`（`IdentityBatchSampler`、`_parse_sampler`、`_parse_objective`、`_batch_hard_metric_loss`、`_training_step`、dataset 忽略对）、`dvisionix/models/embedding.py`（`_head_logits` 私有复用点）、`dvisionix/assembly.py`（train loader 使用 train batch sampler） |

## 3. 评价、候选选择与校准

### C-RET-04 三套指标、候选 helper 与独立校准

| 项 | 内容 |
|---|---|
| 候选 helper | 仅当协议 `pair_relations: true` 时读取 source 显式关系；false/缺失时完全不应用 ignore/positive/negative 修正（`relation_applicable` 为 0）。为 true 时单一 helper：`候选=声明 gallery−自身（若在 gallery）−ignore_pair 按查询方向的邻点`；`negative_pair` 保留为可排名负例；无身份 query 不因关系重分类，仍不可计算。正例=同身份（剔自身）+ `positive_pair` − `negative_pair/ignore_pair`，再与候选求交 |
| 训练/评价边界 | R2 的 objective/sampler 不改变本节评价、候选与校准口径：训练侧 `ignore_pair` 只从 batch-hard 候选排除且不改变正负标签；`positive_pair`/`negative_pair` 不改训练身份标签；验证/测试仍按协议与 R1 规则计算。R2 配置可被 `evaluate_from_config`/`tools/evaluate.py` 以同一 R1 口径复评 |
| 检索/ReID | 用 task-27 内核 `rank_gallery`（`(-score, sample_id)` 稳定排序，重复字节不同 ID 保留、并列按 ID）与 `ranking_metrics`；检索 recall@K 分母=可计算 query（含无正例，按未命中）；mAP/ReID CMC/mAP 仅正例 query；缺分母省略数值并写原因，不写假 0/NaN。D/派生报告保留为摘要并另记 R 排除/候选计数，不覆写 |
| 验证 | 仅当协议 `pair_relations: true` 时才用显式 v2 `positive_pair`(1)/`negative_pair`(0) 作为 eval 对，`ignore_pair` 前剔除；同一无序对只计一次；`roc_auc` 全正×负对、并列 0.5；false/缺失时无显式标签对，验证指标省略并在 metadata/coverage 记录不可计算原因（不写假值）；`task.far` 且独立校准时，阈值只由校准时选、只在 test split 应用 TAR@FAR；val/无 far/无校准时省略 `tar@far` 并写不可计算原因；`task.threshold` 只是调用方未校准阈值 |
| 校准 | `calibration_spec`+`calibration_split` 独立 v2 spec 分区；校准 spec 自身也必须声明合法 `protocols.retrieval` 且 `pair_relations: true` 才读取其 source 关系；缺失协议或 false 时校准正负对不可用、TAR@FAR 省略并记录不可计算原因，不隐式启用；校验与主数据集全部记录（train/val/test）身份 `(namespace,id)` 与媒体内容哈希均不重叠，缺失/重叠/空分区领域错误；独立校准不足（无正负等）报告不可计算，不从测试反推；记录校准指纹、正负对数、阈值与 FAR/TAR |
| 报告 | `EvaluationReport.metrics` 平铺 `retrieval.recall@K`/`retrieval.mAP`/`reid.cmc@K`/`reid.mAP`/`verification.roc_auc`/`verification.tar@far`（仅可计算时）；`metadata` 保留 task-27 完整 DTO、候选/分母/校准/counts/不可计算原因、pair_relations 开关、D/派生摘要、预处理/权重 provenance；`coverage` 含三个分母、`verification_counts`/`verification_incomputable` 与 `pair_relations`；D 协议报告原样保留不改写；`sample_count`/`sample_ids` 等于遍历的声明唯一全集；训练验证与独立 `evaluate --split` 共用该 evaluator |
| 实现位置 | `dvisionix/training/tasks/retrieval.py`（evaluator/校准/候选）、`dvisionix/metrics/retrieval.py`（task-27 内核）、`dvisionix/assembly.py`（协议/权重 provenance）、`tools/evaluate.py` |

## 4. 公开检索 Pipeline 与索引

### C-RET-05 四函数、精确索引与 CLI

| 项 | 内容 |
|---|---|
| 公开函数 | `dvisionix.retrieval.extract_embeddings(config, *, checkpoint=None, split=None, images=None, sample_ids=None, batch_size=32, device="cpu", trusted=False, cfg_options=None)`；`compare_embeddings(left, right, *, threshold=None, left_provenance=None, right_provenance=None)`；`build_index(embeddings, *, provenance=None, output=None)`；`query_index(index, query, *, query_provenance=None, record_id=None, top_k=5, threshold=None, exclude_ids=())`。不新增内部类/指标注册表/异常族；错误用现有 `ConfigError`/`CheckpointError` 等 |
| 提取 | split 模式读 v2 只读分区；images 模式读显式图像（默认按文件名生成唯一 sample_id，可传 sample_ids）；`checkpoint` 默认安全 `torch.load(weights_only=True)`，完整 Trainer checkpoint 需 `trusted=True`；输出 `schema_version=1, kind=retrieval_embeddings, provenance, source, records`，记录含 sample_id/embedding/identity/split/media_sha256，批次/路径/时间不进入逻辑指纹 |
| Provenance | 包括 entry `embed`、feature_space、embedding_dim、similarity `cosine`、normalization `l2`、完整预处理 descriptor+fingerprint、model_type/model_id/model_structure_sha256/model_weights_sha256/model_weights_scope（保守全 state_dict）；兼容比较覆盖全部字段+预处理指纹/描述符 |
| 索引 | 输入 embedding 产物或 records+provenance；按产物顺序保存 `sample_ids/vectors`（附 identities/media_hashes）、`gallery_fingerprint`（provenance+有序样本/向量）与 `index_fingerprint`（另含 identities/media）；加载校验 schema/kind、顶层与 provenance 一致、向量维度/唯一 ID、双指纹；同维但权重/预处理/特征空间/距离不同一律 `ConfigError`；索引/实验元数据不导入插件、不加载权重或 checkpoint |
| 查询/比对 | `query_index` 精确 cosine 排序 `(-score,sample_id)`；threshold 为调用方阈值（`score>=threshold`，`threshold_semantics=caller_supplied_uncalibrated`），过滤后 Top-K，并给出 candidate/matched/returned 计数；`compare_embeddings` 返回 cosine、threshold/matched/语义，双方提供 provenance 时须兼容。`build_index`/`query_index` 可接受 JSON 路径或映射 |
| CLI | `tools/retrieval.py extract|compare|index|query` 使用同一 Pipeline；extract 支持 `--split` 或 `--input`（文件/目录）、`--checkpoint`/`--trusted`/`--output`；compare 支持 embedding 产物 ID 模式或配置+图片模式；index 读取 embedding 产物；query 支持 `--image`（配 config/checkpoint）、`--embeddings --id` 或 `--vector`；成功 0、领域/IO/参数值错误打印提示并 1（argparse 2），成功 JSON 到 stdout 或显式 `--output`；不提供 `--plugin` 授权 |
| 实现位置 | `dvisionix/retrieval/**`、`tools/retrieval.py` |

### C-RET-06 向量 ONNX 导出（受信内置 embed 计划）

| 项 | 内容 |
|---|---|
| 入口 | 仅精确 `task_type: retrieval` + `export.entry: embed` 由 `tools/export.py` 执行；embedding_model 的其它/缺失 task_type（含大小写变体如 `Retrieval`、classification 等）或缺失/非法 export 段均在模型/checkpoint 前 `ConfigError`，不得回退旧通用导出；非 embedding_model 的旧通用导出、输出/sidecar 不变；外部扩展导出拒绝路径不放宽；旧 `tools/infer.py` 不变并拒绝 retrieval；其它内置任务导出不重路由 |
| 自动导出禁用 | 任何任务（内置、外部、缺 `task_type` 或其它）只要模型经 `MODELS` 注册别名/类名/实际模型类型解析为 `embedding_model`，`training.export_best_onnx: true` 在任务解析/配置校验、workdir、数据、模型、checkpoint 准备前抛 `ConfigError`；`assembly.export_best_onnx` 自身另按配置解析与实际构建模型类型两层防御拒绝，不产出 `best.onnx`/sidecar；旧模型自动导出保持原行为；精确 retrieval 的显式 `tools/export.py` + `export.entry: embed` 计划不受影响 |
| 图约束 | 唯一输入 `image`，唯一输出 `embedding`；不含训练 head/类别分数/阈值/索引；`--dynamic-batch` 支持 B=1 与动态 B≥2；`--trusted` 语义与旧导出一致（完整 Trainer checkpoint 未加 `--trusted` 仍失败） |
| Sidecar | 保留原 `ExportResult`/`PreprocessSpec` 结构；`preprocessing` 写入完整 descriptor+fingerprint（`PreprocessSpec.extra`）；`extra` 追加 `entry`、feature_space、embedding_dim、similarity/normalization、model_type/model_id/model_weights_sha256/model_weights_scope/preprocessing 与 provenance；不得写阈值/索引/训练类分数；sidecar 与 Pipeline 同源指纹；R2 配置（含 `metric` 无 head 与 sampler/objective）仍走同一 plan，导出仍只读 `embed` |
| 校验 | `--verify` 对向量导出使用 `rtol=1e-4, atol=1e-5`（其它任务保持默认）；真实预处理图像 B=1/动态 B≥2 的 PT/ORT 对照与 sidecar 驱动独立 ORT 由 R1 证据执行；不承诺 S2 部署/外部 C++ |
| 实现位置 | `tools/export.py`、`dvisionix/export/onnx_exporter.py`（追加向后兼容 `result_extra`）、`dvisionix/retrieval/pipeline.py`、`dvisionix/inference/preprocess.py` |

## 5. 范围与验证

- R1 已独立 PASS（task-29 最终审查，`delivery-evidence/S1/R/review/S1-R-r1-final-review.md`）：合成手算、COIL 32/16/32 只读证据、独立校准、三套指标与分母、受控中断/同配置恢复、批次不变性、四函数/CLI、精确索引与不兼容拒绝、静态/动态向量 ONNX、真实预处理 PT/ORT 与 sidecar ORT、PT trusted 审计；task-30 的导出门控、headless 独立复评与 pair_relations/校准开关修复见 `delivery-evidence/S1/R/repair/`；整合证据位于 `delivery-evidence/S1/R/`（`seam/`、`metrics/`、`integration/`、`review/`、`repair/`）。
- R2 已按获批范围独立通过（task-29 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`；独立全量 **2376 passed / 1 skipped / 0 failed**、收集 **2377**、覆盖率 **90.78%**、R2 聚焦 **136 passed**；1 skipped 为 torchrun-only `tests/test_training/test_ddp_smoke.py:31`；执行者 task-33 记录同为 2376/1、2377、90.78%、540.86s，独立运行 540.67s）：`delivery-evidence/S1/R/r2/` 含 `metric`（headless）与 `joint` 的 COIL 32/16/32 P4/K2 真实小模型训练、有限非零梯度/真实参数更新、单次编码/单次 head 计数、采样/尾项/守恒与 P4K3/P5K2 诊断、确定性/绝对 epoch/受控中断与同配置恢复的采样序列及优化步对照、手算 active/zero/无有效锚点/并列/ignore 样例、合成 v2 的 `ignore_pair` 开关训练对照，以及 R1 评价字段/分母/校准与同 checkpoint 的 R1 风格配置等价、批次不变性、提取/索引/查询与向量导出；测试位于 `tests/test_training/test_s1r_retrieval_r2.py`、`tests/test_config/test_s1r_retrieval_config.py`、`tests/test_tools/test_s1r_retrieval_export.py` 等。
- 未实现：训练内自动 ONNX 导出；C++/DAG/向量数据库；S2 独立部署；GPU/DDP 检索；完整 AC-07、超出获批范围的 AC-04 扩展与训练效果/发布承诺。旧任务、外部插件授权、旧五项 TASK_TYPES、Trainer/checkpoint、DVX v2 格式未改。
