# DVisionix 下一阶段架构与实施交接（设计 V0.3）

> 状态: 生效（2026-12-28 负责人确认的目标架构；不是已交付功能或发布计划）
> 受众: 实现团队 / 测试团队 / maintainer / agent
> 更新触发: 负责人变更范围、跨模块边界、分期依赖或验收口径时由架构维护者更新；实施 PR 落地后补充对应契约和证据链接
> 相关: [需求基线](../requirements.md)、[ADR-0016](../decisions/0016-next-stage-boundaries.md)、[现行架构](00-overview.md)、[现行契约](../contracts/README.md)、[路线图](../todo/roadmap.md)

## 1. 从哪里开始

**先交付一个仓库外任务和一条可复现的检索链路。** 两者分别证明框架不依赖固定任务分支、组件能在真实任务中组合。不要先建通用图执行器、第二套训练引擎或 C++ 工程。

1. 先读[仓库入口](../../AGENTS.md)、[文档同步规则](../README.md)、[当前状态](../todo/status.md)与[已知边界](../todo/unimplemented.md)。代码审查参考点为 `2875c3e` 加当时工作区的需求基线；接手时重新核对 HEAD、未提交变更及相关缺陷。
2. 按 S0 建替代测试，盘点退出对象和引用；随后并行准备 S1-M、S1-D、S1-T，在 S1-R 集成。不要求先搬目录或一次注册全部角色。
3. 每个增量交付可运行样例、正反例、契约更新和复现记录。表中 AC 表示目标，不是已通过记录。真实状态以[测试与状态基线](../todo/status.md)为准。

**已确认**：D1–D5 五层、原生张量、分步组合、显式任务扩展、保留 Trainer；D6 经 P1/P2 修订为**仅新 DVX**；D7/P4 原生 C++ 独立核心及 Python 薄绑定，仅规划；D8 原始图与版本化图外解码；D9 检索优先；P3 测试模型退出产品；P5 当前验证功能，不考核训练效果。

**实施自由度**：下文的类型名、目录、YAML、JSON 和调用形式是边界示例，不是现行 API。可复用既有类型、函数和注册表，不要求每个名词建立基类或包。新 DVX 建议用 `version: 2` 区别旧格式；C++20 为候选基线。首次冻结公共键、签名、依赖和运行环境前提交具体差异评审。

**不包含**：服务平台、向量数据库、图编辑器、自研计算后端、任意 Python 自动导出、Jetson 首批验收或大规模预训练效果承诺。S0–S5 是依赖顺序，不是版本号；不解除真实数据治理、评估方法学或存量缺陷的暂缓决定。

## 2. 系统边界与复用

```mermaid
flowchart TD
  A[CLI / Python] --> B[配置与受信扩展装配]
  B --> D[源解析与 DVX 记录]
  B --> T[任务描述与策略]
  B --> M[注册构建与端口检查]
  D --> L[任务视图 / 变换 / 组批]
  M --> N[PyTorch 模型]
  L --> R[Trainer]
  T --> R
  N --> R
  R --> E[按协议评价]
  N --> P[主库 PT 推理]
  N --> X[部署入口与导出]
  X --> K[语言无关模型包]
  K --> Y[独立执行后端]
  P --> F[算法流程与会话]
  Y --> F
  F --> O[任务结果]
```

箭头是数据或装配流，不是反向导入许可。Python 主库保持模块化单体。两个推理端共享语义、样例和结果协议，不共享 Python 训练对象。右侧算法流程在各自运行环境执行。

| 责任边界 | 复用依据 | 实现团队要改变什么 |
|---|---|---|
| Config / Extension / Registry | [注册表](../../dvisionix/registry.py)、[配置校验](../../dvisionix/config/schema.py)、[训练入口](../../tools/train.py) | 保留惰性导入、选择器优先级、重复名错误；不再为每个任务追加白名单、映射、类别注入和 CLI 分支。 |
| 模型及装配 | [顺序骨干](../../dvisionix/models/backbones/sequential.py)、[检测装配](../../dvisionix/models/detectors/base.py)、[模型契约](../contracts/04-models.md) | 保留四维专用骨干、现有标准组合器；补齐尺度、布局、语义和实例所有权。不要把现有 dry-run 的单次形状当作通用规格。 |
| 数据 | [规格入口](../../dvisionix/data/spec/schema.py)、[Sample](../../dvisionix/data/sample.py)、[数据规则](../domain/data-semantics.md) | 替换旧格式；复用正确的解析、栅格化、切分、变换与 collate 能力。实例字段存在不等于关系链路已实现。 |
| Task / Trainer / Evaluation | [三级检查](../../dvisionix/training/contract.py)、[Trainer](../../dvisionix/training/trainer.py)、[训练语义](../domain/training-semantics.md) | 原循环保留优化、回调、AMP、恢复；把计数、采样和评价范围交给策略。指标数学归 metrics；评价器管理覆盖、汇总和协议。 |
| 推理 / 流程 / 会话 | [预测器](../../dvisionix/inference/predictors.py)、[推理契约](../contracts/07-inference.md) | 保留 PT 路径；解决单图取 batch0、依赖模型 decode 的独立部署限制。索引、目标关联、缓存生命周期放在模型外。 |
| 导出 / Runtime | [ONNX 导出](../../dvisionix/export/onnx_exporter.py)、[导出契约](../contracts/08-export.md) | 复用多输入、嵌套输出展平、校验与 sidecar；新增明确入口、资源和任务解码说明。ORT 数值校验不等于运行时；TensorRT 仍待实施。 |

## 3. 模型、引用与组合

### 3.1 逻辑层与依赖门禁

继承 [ADR-0003](../decisions/0003-layering-rules-and-ast-gate.md)、[分层清单](layers.yaml)和 [DR-MODEL-01～13](../domain/model-dev-rules.md)。机器编号越大越底层，禁止反转。逻辑角色不要求对应独立目录、继承树或注册表。

| 逻辑职责 | 机器层 | 可用对象和边界 |
|---|---|---|
| Model | 0 | 完整模型、整网装配；按接口经注册表构建，组织前向、共享、训练/推理入口与原始预测。 |
| Component | 1 | Backbone、Encoder、Neck、Pooling、Fusion、Adapter、Decoder、Head、Memory；Loss 仍在模型组件层。无固定串行顺序。 |
| Block | 2 | 残差、多分支、Transformer 块；Stage 是容器，不额外引入层级。 |
| Layer | 2 | 独立特征变换，如分块嵌入、卷积组合；不构建 Block 或更高层。 |
| Operator | 2 或外部原生 | 优先原生算子；自定义算子使用受控目录、各自构造签名和统一诊断，不强制包装所有算子。 |
| 公共契约 / 基础设施 | 3 / 4 | 规格与公共抽象 / Registry、错误、通用工具；不导入具体组件。 |
| Pipeline / Session | 模型外 | 可调度多个模型、算法或索引；模型不得引入数据集、训练器、会话和服务对象。 |

高层可跨层向下使用。不同职责的同层实现禁止直接绑定，交给外层注入、公共抽象或受控容器。基础容器不能因使用 Registry 获得构建整网的权限。AST 继续检查 R1–R3；新增例外先在分层清单登记实测路径、原因和检查方法。角色边界与 R4–R7 用专项测试和评审补足。

标准构建统一经过 `resolve → 检查来源/目标角色 → 检查递归栈 → 解析实例引用 → 构建 → 核对端口`。上下文仅属于一次装配，嵌套注册构建不可重置调用栈。独立检查构造递归与计算图环路；重复调用已完成实例不是递归。原生 Python 研究路径自由，但未声明的组合不得标为自动验证通过。此检查不是隔离任意插件代码的安全沙箱。

### 3.2 边界契约

前向只传实际 Tensor 或自然容器。静态描述留在装配端；逐样本原图尺寸、变换与有效区随元数据传递，不包装每个算子。

| 描述 | 最低信息 |
|---|---|
| TensorSpec | 轴、dtype 集合、固定/动态/未知维度、跨端口同名维度相等、范围、整除、空间 floor/ceil 规则。动态有合法域，未知表示证据不足。 |
| FeatureSpec | 图像或有序金字塔的来源、通道、尺度和偏移；Token 网格、顺序和前缀；向量空间与归一化；查询、点、框格式/单位/坐标、掩码数值语义、时间及记忆。 |
| PortSpec | 名称、单值/集合、顺序、必需/条件/互斥/至少一个、缺省行为、长度与有效位、样本及目标组绑定。 |
| ModuleSpec | 角色、模式、命名入口、端口、由输入推导输出的规则、共享实例、状态读写及已验证能力。训练专用标签不能泄漏为部署输入。 |

```yaml
# 端口片段：H8、W8 是相对同一处理后图像的符号，不由样例反推
features: {semantic: feature_map, axes: [B, C, H8, W8], channels: 128, stride: 8, source: image}
tokens: {semantic: spatial_tokens, axes: [B, N, C], grid: [Gh, Gw], prefix: 1, order: row_major}
points: {axes: [B, G, Np, 2], coordinates: processed_xy, valid: point_valid, groups: target_ids}
point_valid: {axes: [B, G, Np], dtype: bool, required_if: points}
embedding: {axes: [B, D], semantic: image_embedding, normalization: l2, space: object_space}
```

兼容 `out_channels/out_strides/num_features/out_indices/features_only/input_style/needs_batch/supported_tasks`，按原有声明的适用范围映射。显式新旧声明冲突时报错，缺失时不得猜测。`semantic_logits` 等字段名不是数值语义证据，注意 [ADR-0015](../decisions/0015-v2.1-p2-correctness-fixes.md) 的概率图约定。

| 判定 | 典型情形 | 动作 |
|---|---|---|
| Compatible | 输入通道留空，唯一上游明确给出通道且其余约束满足 | 只注入唯一确定参数，记录来源。 |
| AdapterRequired | 已知网格的 Token 转图、投影、选层、池化、尺度或坐标转换 | 明确给出适配器、参数及输出声明；不得自动改变计算。 |
| Incompatible | 概率误接原始分数、目标归属冲突 | 拒绝；改用正确输出端口或显式合法变换。 |
| Unverified | 网格、步幅、特征空间未知 | 可延迟至真实输入或要求补充声明；未证明不得宣称兼容。 |

配置检查引用与循环，装配检查已知特征，实际输入核对动态约束，部署检查子图和后端。错误沿用[公共异常约定](../contracts/00-conventions.md)，含阶段、路径、来源与目标、实际/期望、修复建议。例如：

```text
build: backbone.pyramid[1] -> head.input[1]: stride=8, expected=16；检查选层或显式下采样，不能静默丢层。
build: encoder.tokens -> adapter.map: grid 未声明；提供网格和前缀，不可用 sqrt(N) 猜测。
resolve: model.backbone.block -> detector: Block 不能构建 Model；由外层装配并传入端口。
```

### 3.3 组合能力逐级交付

| 增量 | 前置与实现 | 退出样例与反例 |
|---|---|---|
| C0 原生 | 保持 `nn.Module` 编程路径，可先用 Task 训练；无须声明导出。 | 自定义前向、反向；缺预测能力只拒绝预测。 |
| C1 注册 | 在现有构建器上补受控原生算子目录、自定义注册、角色及构建路径。 | 构建原生与外部算子；拒绝重名、非法参数、反向依赖、递归。 |
| C2 标准替换 | C1 + 最小规格解析与连接校验；先覆盖骨干→颈→头和编码→池化→投影。 | 两种骨干替换；同层数不同步幅、缺网格、数值语义错误必须定位。 |
| C3 局部组合 | 复用 C2，按需实现顺序、重复、残差、并联、Select、Add、Concat、Identity，仍为普通模块。 | 对照原生实现输出与梯度；Add 校验空间对齐，Concat 校验非拼接轴和来源，Repeat 默认独立参数。 |
| C4 多入口 | S1 先做共享双塔，S3 补条件端口、多组提示、有效位及缓存入口。分开模块定义、实例和调用。 | 双输入可不同尺寸；共享实例只优化一次，保存恢复后仍共享，缺必需输入失败。 |
| C5 命名 DAG | S4 复用上述机制，新增命名作用域、拓扑排序、入口裁剪和输出映射。 | 多分支、多输出、自定义图与等价 Python 前向一致；拒绝未绑定必需端口、错误引用和环路。 |

```yaml
# C4 的共享语义及 C5 的拓扑示意。use 指向实例，节点表示一次调用。
modules:
  encoder: {type: visual_encoder}
  fusion: {type: cross_attention_fusion}
nodes:
  q: {use: encoder, inputs: {image: '$input.query'}}
  r: {use: encoder, inputs: {image: '$input.reference'}}
  match: {use: fusion, inputs: {query: q.features, context: r.features}}
outputs: {features: match.output}
```

实例表按规范路径登记唯一所有者。按参数身份去重，冲突的冻结策略、优化器分组或共享路径权重必须报错。导出可物理复制同源权重但保留来源标识。条件分支先支持静态开关、显式入口与有效位；无任意配置表达式、图内时序循环或自研执行后端。C5 不取代 C0–C4。

## 4. 任务、训练与评价

**统一入口**：解析基础配置（继承和覆盖后）→ 读取调用方明确授权的插件 → 加载与校验所需注册目录 → 校验任务配置 → 检查所请求动作的能力 → 构建数据、模型和任务 → 检查实际批次。CLI 和 Python 调同一装配逻辑。扩展名、来源和版本随实验记录；配置不能自授信、不能覆盖内置名。插件执行的是受信 Python 代码；顶层导入仍保持惰性。

| 契约边界（候选名） | 生产者 → 消费者 | 必须保证 |
|---|---|---|
| `TaskDescriptor` | 内置/外部扩展 → 装配器 | 训练任务名、配置校验器、模型能力、允许的数据语义、结果类型、类别策略、各动作入口分别声明，多对多匹配。 |
| `class_policy` | 任务 → 数据/模型/损失检查 | 必需、分头、可选、无；只有使用分类监督时才检查对应空间，不用 0 冒充无类别。 |
| `BatchPolicy.count(batch)` | 任务 → Trainer | 明确图像、图像对、目标组或片段单位；损失和指标各自记录有效分母。未配置沿用原显式图像键及其报错，不猜第一个 Tensor。 |
| `SamplingPolicy` | 任务 → Loader | 采样器或批采样器、collate、绝对 epoch、seed、rank 分片及支持范围；在调度器推导步数前完成。 |
| `training_step / validation_step` | Task → Trainer | 保留原优化和回调次序；训练标签按入口传递。只训练的任务无需预测或导出实现。 |
| `reset(protocol) → update(records) → finalize()` | 评价器 → 报告 | 批累计、全数据集、整序列；独立复评与训练验证共用划分、忽略、去重和模型/预处理标识。 |

**AC-01 的最小试件**：仓库外显式加载 `pair_task`，批次只有 `left/right/relation/sample_id`，无 `image` 和 `num_classes`；CLI 与 Python 均训练、保存、恢复、复评。未授权、重名、错字段或不支持的预测动作在对应操作前失败。保留[内置任务映射一致性测试](../../tests/test_config/test_schema.py)与[旧批次错误语义](../../tests/test_training/test_evaluator_contract.py)，不是删除旧检查换取通过。

**分布式**：先单设备全量正确，再声明组合支持。当前通用 DDP 会重建采样器并丢尾，不直接套用。身份批确保每步合法 P×K；视频按完整序列分片；若等步训练、随机恢复或数据量不满足则启动前拒绝。验证先用独立单设备复评；多卡版以 ID 清单检查遗漏、重复和有效覆盖，不等长分片不做不对称逐批 collective，结束时协调聚合，rank0 决策和写盘。全图库可分块排序，不能对批 AP 求均值。对照单卡、非整除和空分片场景。

**恢复**：优先由 seed、绝对 epoch 和稳定 ID 重建采样；固定数据指纹、插件、模型结构、共享与冻结策略、划分和评价协议。对照连续训练和中断恢复后的采样序列、优化步、调度器和权重。需要新增 checkpoint 字段、改变 AMP/DDP/恢复/工作目录语义时先停手评审，遵守 [训练契约](../contracts/05-training.md)。

## 5. 单一新 DVX 标准

**切换原则**：不要在旧 schema 上继续添加可被忽略的关系字段。新格式有独立版本判别；只维护一个正式读取路径，旧规格明确报不支持，不开发双读、降级、历史导入或迁移工具。旧原始媒体和第三方标注不等于旧 DVX 规格，仍可由来源适配器直接读取。继承 [ADR-0004](../decisions/0004-dvx-dataset-standard.md) 非破坏性、类别顺序和可复现原则；旧字段组合只约束当前实现。

```yaml
# 目标规格示例（非现行 schema）；协议引用与图像路径相对规格根解析
version: 2
name: object_views
root: ./dataset
source: {format: jsonl, layout: manifest, manifest: records.jsonl}
media: {type: image}
semantics: {annotations: [identity], relations: [positive_pair, negative_pair]}
identities: {namespace: object_views}
splits: {type: manifest, path: splits.json}
protocols:
  retrieval: {query: query.jsonl, gallery: gallery.jsonl, positive_rule: same_identity, exclude_self: true}
```

```json
{"sample_id":"view-01-09","media":{"uri":"images/object01_09.png"},"identity":{"namespace":"object_views","id":"01"},"attributes":{"view_index":9}}
```

| 记录 | 关键字段与不变量 |
|---|---|
| 媒体 / 样本 | 稳定 sample_id、媒体引用及尺寸、来源、媒体类型。来源格式与物理布局独立于任务；扩展字段命名空间化、可挂校验器，未知关键语义不得静默忽略。 |
| 标注 / 实例 | 类别映射及次序、instance_id、绝对像素 xyxy、polygon/RLE/语义掩码、忽略值、监督存在性；同类不同实例不可合并。 |
| 身份 / 关系 | identity_id 按命名空间跨图关联，不是类别；图像对、正/负/忽略、重复组、参考区域、Query/Gallery 明确引用，校验悬空引用。 |
| 提示组 | group_id、intent、目标 ID 列表、点/框/掩码/文本/参考图、有效位；目标不存在与缺少标注分开。 |
| 序列 / 轨迹 | sequence_id、frame_index、时间、序列内 track_id、可见性、遮挡、框或掩码；文件顺序不构成真实轨迹。 |
| 划分 / 协议 | seed、来源指纹、样本清单、隔离单位及规则；训练/测试防身份、近重复、组和视频泄漏，Query 与 Gallery 依协议保留合法正例。 |

**数据流**：源解析 → 类别/身份/几何映射 → 记录校验 → 在线任务视图或离线 Writer。逻辑记录不要求中间数据全部落盘。先覆盖文件夹、CSV/JSONL、YOLO 检测；再扩展 LabelMe、COCO 实例与 YOLO 多边形，最后按任务补视频、文本格式。离线可只写引用索引或生成独立标准集，体检只读。报告来源版本/使用权、转换参数、映射、数量、跳过及异常原因、损失项、空实例、无正例、跨划分冲突和缺帧。不得以框冒充掩码或无依据拆分语义图。

**几何**：遵守[坐标与掩码规则](../domain/coordinates-and-masks.md)。同一变换同步图像、框、点、掩码、有效位及关联 ID；裁掉目标不得把提示移给其他目标。参考图、模板、搜索图与目标图各自保留原图尺寸、缩放、裁剪、翻转、padding、有效区及逆映射。离散标签保持类别与忽略值。decode 使用处理后尺寸；典型 letterbox 逆变换先减偏移、再除按轴缩放、最后按现行约定裁剪。

**AC-03**：同一输入直接适配、引用转换、独立转换三路按 ID 比对几何、类别顺序、身份与提示绑定；原始文件指纹不变。用同类多实例、遮挡、空目标、坏标注和重复组证明错误与信息损失可见。

## 6. 三条任务走查

### 6.1 检索与比对（首个端到端交付）

```yaml
# 候选配置片段：先用小型无预训练骨干；这里的身份分组只用于训练
task_type: retrieval
model:
  type: embedding_model
  backbone: {type: timm_backbone, name: resnet18, pretrained: false}
  pooling: {type: global_avg_pool}
  projection: {type: linear_projection, out_features: 128}
  normalize: {type: l2_normalize}
task:
  sampler: {type: identity_batch, identities_per_batch: 4, samples_per_identity: 2}
  similarity: cosine
data: {spec: ./object_views.yaml}
export: {entry: embed}
```

1. 任务视图声明近重复、概念、外观、实体匹配或 ReID 的正负、忽略和开放集协议。同型号不同实体在外观检索可为正例、实体比对为负例。阈值用独立校准集，不能在测试集选阈值。
2. `image → backbone → pooling → projection → normalize → embedding`。先监督式学习，可选训练分类头；再加度量/对比、难例和联合损失。`embed` 不导出类别分数。提取、比较、阈值判断、建库、Top-K 都用相同的特征空间。
3. 索引在 Pipeline 中管理，先精确检索再替换。记录权重、特征空间、维度、归一化、预处理、距离及图库指纹；模型不匹配即拒绝，同维度不是兼容证据。
4. 固定自身剔除、并列排序、重复处理、无正例策略与数量。手算反例：剔除自身后相关性为 `[0,1,1,0]`，Recall@1=0、Recall@2=1、AP=(1/2+2/3)/2=7/12。换分批方式不得改变结果。分别报告 Recall@K/mAP、ROC-AUC/TAR@指定 FAR、ReID CMC/mAP，缺少有效正负例时报告不可计算及原因。

### 6.2 统一提示分割

从几何阶段就使用同一模型谱系：共享视觉编码器 → 稀疏点/框 Token、密集掩码、示例区域、文本及可选记忆融合 → 共享掩码解码器 → 原始掩码、质量、存在性及下一状态。可接预训练、替换组件、冻结/局部解冻/全量训练或自主构建。最终同一定义和权重集覆盖已声明提示；外层切换独立模型不达标。

- 几何 → 扰动框/粗掩码及上一轮预测 → 多目标 → 示例与文本 → 联合提示 → 视频记忆 → 混合回归。训练按可用监督掩码计算各损失；缺失不等于负例。固定验证提示，保留旧类型样本防止遗忘。
- 例：`g1 = 划痕 + 车门框 + 反光负点`，只修正 g1，不能污染 g2。指定实例、同类概念、外观参考、同一实体、修正和传播分别声明；示例优先区域框或掩码，整图需明确指定。非法绑定报错，合法无匹配返回空，概念可返回多实例。
- `open_image → encode_once → predict/refine → restore_original_size → close`。缓存键含权重、入口、图像、预处理与几何、精度和后端。缓存与重算对照，权重变化后失效。逐类型及组合报告 IoU/Dice、交互轮次、多实例匹配、无目标误报；真实训练评审前再确认旧能力退化上限。

### 6.3 视频会话

`open(sequence_id) → initialize → update / add / remove / correct → reset 或 close`。Session 独占 ID 分配器、模板、轨迹与记忆。按帧号检查顺序，失败不得提交半更新状态。丢失、重现是单个目标的状态，不阻断其他目标。重置清空状态，关闭释放资源并拒绝后续更新。

| 任务 | 模型与流程 | 证据 |
|---|---|---|
| MOT | 检测 → 运动预测 → 可选 ReID → 关联 → 轨迹管理；后续学习式关联或端到端训练。 | 帧、框、类、分数、持续 ID 和标准轨迹输出；HOTA、IDF1、ID 切换。推理关联不是训练。 |
| SOT | 首帧框、模板/搜索区域按时间间隔采样、共享编码器、匹配与定位，分别还原坐标。 | 训练步骤、连续推理、Success AUC、Precision，记录遮挡、离场计分规则。 |
| VOS | 首帧提示初始化；`frame_t + state_prev + correction → masks_t + state_next`；模型学习记忆更新，Session 持有缓存。 | 时序训练、完整序列 J&F、多目标身份、遮挡与修正，和提示模型同源。 |

对照 `A1,B1,A2,B2,reset(A),B3` 与单独执行 B；B 的结果和状态一致，A 重新初始化不读旧缓存。完整序列验收不能用截取片段、合成轨迹或视频效果代替。

## 7. 导出与跨语言部署

结构配置 + 权重 + 验证预处理 → PT 单样本/批量/交互/时序入口 → 导出适配 → ONNX → `ExportResult`、sidecar 和模型包 → 独立加载 → 前处理 → 命名张量执行 → 版本化解码 → 原图还原 → 结果/状态。纯权重与完整训练 checkpoint 分开，后者沿用显式信任。临时切换设备、模式后恢复。保留 `VerifyReport` 及最终输出名到原结构的 `output_path_map`。

**入口规则**：内置、组合与自定义模型走同一声明流程。先固定形状、单/多输入输出，再按图验证动态批量、尺寸、提示长度、目标数和记忆上限。只导出入口可达子图，检查实际名称、dtype、形状和状态绑定；不可导出时指出入口、算子、约束与后端。raw forward 不混入 NMS、阈值或索引。可另提供部署包装图，并声明哪些处理已入图，禁止重复执行。

**模型包示意**（为便于阅读省略真实摘要和样例内容，不是可直接加载的包）：

```json
{
  "schema_version":"1.0", "model_id":"object_embedding", "weights_id":"sha256:<digest>",
  "entries":{"embed":{"graph":"graphs/encoder.onnx",
    "inputs":[{"name":"image","dtype":"float32","axes":"NCHW","shape":["B",3,128,128]}],
    "outputs":[{"name":"embedding","dtype":"float32","shape":["B",128],"semantic":"embedding","space":"object_space","normalization":"l2"}]}},
  "bounds":{"B":[1,8]},
  "preprocess":{"color":"RGB","resize":{"mode":"stretch","size_hw":[128,128],"interpolation":"bilinear"},"scale":0.00392156862745098,"mean":[0,0,0],"std":[1,1,1]},
  "postprocess":{"algorithm":"embedding_identity","version":1,"metric":"cosine"},
  "resources":[], "dependencies":["onnxruntime"], "checksums":"checksums.json", "verification":"verification/cases.json"
}
```

正式包还须冻结依赖版本、图和资源完整性、输入解码/通道、插值采样和取整、坐标与裁剪规则、标签/词表、提示分组、解码算法版本与完整参数。路径相对包根，拒绝越界路径、未知必要版本、损坏资源、形状越界或缺插件。不得要求 Python 类路径、训练配置、训练数据或原 checkpoint。检测需描述网格、激活、距离解码、排序和 NMS 等算法，不能只存阈值或调用 Python `model.decode`。

**多图例**：`encode_image.image_embedding → decode.image_embedding` 可缓存；`decode.next_memory → 下一帧 decode.memory` 由 Session 传递。声明统一权重来源、状态版本、dtype/轴、目标 ID、容量、初值（如空记忆及全假有效位）与重置规则。提示切换无需重载整套模型。检索只导出向量，MOT 可分别导出检测与外观图，索引和关联留在流程端。

| 阶段与目标环境（均待实测） | 独立依赖与边界 | 验收范围 |
|---|---|---|
| S1 主库 Python + PT，先 Linux CPU FP32 | 现有项目环境、模型及权重，不作为无 PT 证据 | 向量与训练头隔离；后续补 Windows、批量及会话。 |
| S2 Python ORT，Linux / Windows x86-64 CPU FP32 | 独立 Python 环境、NumPy、ORT、声明的图像解码库；无 torch 或训练主库 | 先检索、分类，再选择实际保留的检测与分割；非方图、空输出、批量和边界。 |
| S3/S4 多输入与显式状态 | 同一包协议，先验证可用 PT/ORT 组合 | 提示长度、跨图复用、重置和逐帧结果；未覆盖的平台单列。 |
| S5 暂缓：两平台原生 C++ ORT CPU/CUDA 与 Python 绑定 | 候选 C++20、CMake、标准库、JSON/图像库、ORT；CUDA 后端另列 GPU 依赖。绑定可关闭，纯 C++ 构建和运行均无 Python、PyTorch。 | 各平台纯 C++ 与 Python 分别留证；原生低层 `load/describe/run(named_tensors)/close` 和高层 `predict/create_session` 共用核心。 |
| S5 暂缓：两平台 NVIDIA TensorRT FP32/FP16 | C++ Builder、TensorRT、CUDA、驱动及插件；Python 薄绑定只做类型、所有权和异常转换。 | ONNX 在目标机构建 Engine；记录图指纹、OS、GPU/计算能力、运行库、精度、插件与 min/opt/max Profile，不兼容则拒用或重建。 |

**验证链**：逐组合分别记录 PT 可用、图生成、结构检查、后端执行、原始数值、任务结果、干净环境独立部署。相同样例逐层对照输入张量、raw 输出、解码、几何、状态和最终结果；报告最差样例、临界阈值、排序并列及误差分布。原始 FP32 建议从 `atol=1e-5, rtol=1e-4`、FP16 从 `1e-2, 1e-2` 开始校准；离散 ID/有效位严格一致。候选参考环境 Linux Ubuntu 22.04/24.04、Windows 11、Python 3.11、x86-64 CPU；GPU 阶段再锁定实际 NVIDIA 型号、驱动及兼容版本，不能视为已支持。

性能记录冷启动、预热、分段 P50/P95、吞吐、峰值内存/显存和长会话变化；同机同输入同线程对照。初始预算建议规格持续开销不超过 1%、训练吞吐下降不超过 3%；遵守仓库性能停手条件。上述为候选工程预算，不是实测。效果阶段再按模型、平台和精度签核阈值，旧提示按类型分别比较，候选上限为下降 1 个百分点，不以混合平均掩盖退化。

## 8. 实施顺序、风险与退出条件

| 工作包 | 依赖与交付 | 出口 / 本期不做 |
|---|---|---|
| S0 准备（4–8 人日） | 盘点模型注册名、默认配置、指南、测试、权重与共享依赖；先用隔离测试夹具替换测试目的。 | 形成退出清单和保留契约回归集。不冻结历史测试模型数值，不删除公共测试覆盖。 |
| S1-M 模型 | S0 后完成 C1–C3、旧属性映射与 C4 共享双塔。 | AC-02 基础组合与拒绝用例，不建通用 DAG。 |
| S1-D 数据 | S0 后冻结单一新规格、身份关系、清单、体检与基础来源适配。 | AC-03 身份和划分子集，旧规格拒读，不做旧格式迁移。 |
| S1-T 任务 | S0 后完成授权插件、能力校验、批次/采样策略、单卡完整复评。 | AC-01 外部任务；不承诺所有 DDP 组合。 |
| S1-R 集成（S1 合计 35–55 人日） | 汇合 M/D/T，身份样例 → 监督学习 → 保存恢复 → 全库评价 → 提取/比较/索引 → 向量 ONNX；再补度量学习和难例。 | AC-04、AC-07 向量子集；无需向量库或准确率达标。 |
| S2 部署（15–25 人日） | S1-R 后冻结包协议，独立 Python ORT，代表任务与图外解码。 | AC-07 部分；C++ 只规划，不能以 Python 结果代替。 |
| S3 几何提示（35–60 人日） | 依赖新记录、C4 和多输入协议。扩展实例适配、几何、统一训练与缓存。 | AC-03 实例、AC-05 几何、AC-07 多输入；不声称文本或视频达标。 |
| S4 视频与多模态（75–140 人日） | 先 Session、MOT 推理和 SOT 训练，再补可训练 MOT、示例、文本、联合、VOS 和 C5。 | AC-02 通用图、AC-05/06 功能证据、AC-07 状态；训练与效果另证。 |
| S5 独立原生端（暂缓，40–75 人日） | 依赖稳定模型包、硬件和负责人另行启动；不阻塞 S3/S4。 | 两平台、两语言及适用后端完成 AC-07。当前不建工程、不引依赖。 |

> **发布状态（2027-01-01 更新）**：下列 S1-M/D/T/R 的实现及原 v2.1 候选 P2 18 条已随 v2.0.3 本地发布（2026-12-29；annotated tag `v2.0.3`；未 push/PyPI）；**S2 获批范围已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）**；S3–S5 目标与路线图不变、未启动；真实数据治理/评估方法学暂缓不变。
>
> **S1-D 实现状态（2026-12-29）**：S1-D 阶段 B 已按 [ADR-0018](../decisions/0018-single-dvx-v2-switch.md) 完成唯一 `version: 2` 公开读取/切分/转换/CLI/模板/测试/文档切换；v1 规格/reader/下标 `SplitResult` 原地拒读并退出（无兼容层）；四类公开入口与阶段 A v1 基线对照 PASS，v1 全入口拒读 PASS，COIL-20/COCO8 公共 API/CLI direct/ref/copy 指纹与 r4 全等（证据 `delivery-evidence/S1/D/cutover/phase_b/`）。**S1-D 获批 A 范围（AC-03 身份/划分/三路子集与 AC-08 例外）已独立通过**（2026-12-29 task-16 最终 PASS，证据包 `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md`）；不表示完整 AC-03/AC-08、S1-T/R、真实数据 v2 适配/baseline、`project/data`（仍为 v1 只读）或发布通过。实现细节以 [数据契约](../contracts/03-data.md)、[数据语义](../domain/data-semantics.md) 与 [status](../todo/status.md) §3.3 为准；本页仍是目标设计。
>
> **S1-R 实现状态（2026-12-29，R1、R2 已按获批范围独立通过）**：按 [ADR-0020](../decisions/0020-s1r-retrieval.md) 与仓外 `S1-R-CONTRACT-REVIEW.md` 完成 R1（内置受信 `retrieval` 惰性描述符、`embedding_model`、v2 只读身份/派生 val/固定 test、候选 helper/三套指标/独立校准、`tools/retrieval.py` 四函数精确索引、受信内置 `export.entry: embed` 向量 ONNX/ORT 与完整预处理/权重 provenance；R1 最终独立审查见 `delivery-evidence/S1/R/review/S1-R-r1-final-review.md`，证据见 `seam/`、`metrics/`、`integration/`）；R2 已实现并交付 `identity_batch` 采样、`supervised`/`metric`/`joint`（`metric` 可 headless、joint 单次编码）、训练侧 `ignore_pair` 与 COIL 32/16/32 证据（`delivery-evidence/S1/R/r2/`）。**最终独立审查（task-29）PASS**（报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`）；仅 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04 获批范围；**训练内自动导出、完整 AC-07、C++/DAG/向量数据库/S2 部署、GPU/DDP 检索与真实数据效果/发布未通过或未实现**。路线图/发布计划未变。
>
> **S2 实现状态（2027-01-01 更新，契约已批准；五类实现与集成证据已交付；最终独立验收 task-71 已完成（reviewer-6，PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权））**：负责人按仓外 `S2-CONTRACT-REVIEW.md` v2 确认四项（模型包/结果 schema v1）；按 [ADR-0021](../decisions/0021-model-package-runtime.md) 与 [S2 契约](../contracts/11-model-package-runtime.md) 实施独立 `dvx-runtime` + 只读模型包 v1 + 构包器，覆盖五类代表路线。切片 1（分类/检索）已实现并交付执行者自测证据、切片 1 补充审查 task-61 **PASS**（仅切片 1，4 项 P2 与 6 项 P3 关闭、2 条 P3 建议；不替代最终验收）；切片 2（检测/分割/多任务）实现与执行者自测已交付（运行端 **351 passed**（task-68 后；历史 task-55 330、task-66 343）；构包器 **192 passed**（task-67 后；历史 task-64 142）+ 主打包 **7 passed**，构包链测试用 stub verify），切片 2 提前独立审查 task-65 结论 **NEEDS_CHANGES**（1 P1 + 3 P3）→ task-66/67/68 修复 → task-69 差异复审 **PASS（仅 task-66/67 修复范围）**，P3-3 由 task-70 修复；独立 PT 参考 task-63 已完成校验（校验 passed、11 边界用例 passed；旧 PT 一处 FP32 同分顺序差异按契约记录）；真实五类干净环境集成 task-59 **已完成**（最终 wheel `05f12035…3692`、7 个真实包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14、性能仅观测；未验证项见报告）；task-60 与 task-70 文档/清单/门禁收尾与 task-72 验收后回填完成（执行者）；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`）**；全部改动已提交并随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）。仅本机 Linux x86-64 / CPython 3.11 / ORT CPU FP32；不承诺 Windows/C++/GPU/TensorRT/低精度/动态 H/W/完整 AC-07/发布；S3–S5 未启动。实现细节以 [status](../todo/status.md) §3.7 与契约/ADR 为准；本页仍是目标设计。
>
> **S1-T 实现状态（2026-12-29，task-22 r2 最终独立 PASS）**：按 [ADR-0019](../decisions/0019-s1t-explicit-task-extensions.md) 新增显式任务扩展（`dvisionix.extensions`）、共享装配（`dvisionix.assembly`）与新增 `tools/evaluate.py`；`pair_task` 类无类别/非 `image` batch 任务可经 CLI/Python 同路训练、保存、恢复与独立全量复评；扩展任务仅支持单设备，扩展 predict/export 当前不执行（缺动作/未实现通用执行在构建前拒绝），`extensions.json` 只作来源记录且扩展 checkpoint 不可脱离原运行目录便携恢复；不新增 config hash/checkpoint schema 字段，不改内置训练路径。**S1-T / AC-01 已批准范围已独立通过**（task-22 最终 PASS，证据包 `delivery-evidence/S1/T/review/S1-T-r2-task23-final-review.md`；r1 两项 P2 关闭；独立靶向 61+20+435、AC-01 harness 50/50；执行者全量 2147/1、覆盖率 91.02% 与 task-21 历史 2134/1、90.96% 分列，见 [status](../todo/status.md) §3.4）；不表示完整 AC、S1-R、真实数据/工业效果或发布通过。实现细节以 [训练契约](../contracts/05-training.md) `C-TRAIN-17`、[注册契约](../contracts/02-registry.md) `C-REG-08`、[CLI 契约](../contracts/09-tools-cli.md) `C-TOOL-11`、[status](../todo/status.md) §3.4 为准；本页仍是目标设计。

> **S1-M 实现状态（2026-12-28）**：负责人已批准本文件对应的 S1-M 公共方案（仓外 `S1-CONTRACT-REVIEW.md`）；C1–C4 的实验性规格/受控组合/固定顺序链/固定共享双塔实现与证据已提交，并已通过 task-8 独立审查（2026-12-28 最终 PASS，仅 S1-M 获批范围；证据包相对标识 `delivery-evidence/S1/M/review/S1-M-r5-final-review.md`；见 [ADR-0017](../decisions/0017-s1m-model-spec-composition.md)、[模型契约](../contracts/04-models.md) `C-MOD-23`、[status.md](../todo/status.md)）。S1-D/T/R、完整 AC-02/03/07、真实数据、通用 DAG、C++/发布未实现/未批准。

估算按单维护者、含测试与文档，不含采购、标注、规模训练和算法调优。S0/S1 优先 CPU、小模型、固定 seed、关闭预训练下载、1–2 个 epoch。最小身份样例可取 8 个物体各 8 个视角，前 4 个身份训练，其余每身份 2 查询、6 图库；另构造可手算异常样例。实例需真实多边形和异常记录；视频先短片段验证接口，再用完整带标注序列评价。来源、授权与子集选择随运行记录，不把第三方资源放入仓库或让测试联网。

**所有阶段的 AC-08 与回退**：

- 正式库不保留测试模型或 toy 注册；测试专用模型只在独立测试脚本/夹具构建，隔离注册、清理全局副作用，不打包。`simple_cnn`、`simple_segmentation`、`grid_detection` 等不作产品基准；此前 S0 的 FCOS 不要求保留其测试行为，[正式注册实现](../../dvisionix/models/detectors/fcos.py)须先区分生产引用、共用解码和损失。退出完整模型不等于删除共享算法。超出已确认测试范围的移除另审。
- 旧 DVX 规格和退出测试模型不设兼容期。同步替换官方模板、文档与用例；原始媒体只读，产物写仓外独立目录。回退用对应旧代码和原文件，不把兼容层加回新运行时。其他配置、API、有效权重、导出副本及坐标、标签、损失、指标口径仍须回归；若需破坏性变化，先提交影响清单、期限、迁移、回退并获批准。
- 分步隔离风险：旧组合器与原任务默认策略对照；已知缺陷先对照[缺陷清单](../todo/bugs.md)，特别是 BUG-060 的步幅边界；不要顺带改变历史语义。跨语言漂移用独立黄金输入和最终结果定位，缓存泄漏用交错会话检测。
- 每份证据写明 REQ/AC、输入与划分指纹、配置、模型/权重、插件、环境、期望/实际、偏差、复现命令和产物路径；分别标注通过、失败、未验证、不支持。功能验证要求有限损失和梯度、有效优化步、可恢复及协议正确，不以随机模型的任务分数设门槛。
- 按 [DR-DOC-01](../domain/README.md) 同步对应契约、规则、指南、状态、变更记录和决策。分层先登记后实施；注册变更重生成清单。每个增量运行分层、模型契约、官方配置、相关专项及文档/清单门禁，合并前按[质量门禁](04-quality-gates.md)执行。不得以删除测试或无说明跳过验收。

## 9. 需求追踪矩阵

每行是实施责任和最低证据入口；完整判定见[需求及 AC 原文](../requirements.md)。AC-08 贯穿全部工作包。

| 需求 | 责任 → 接口或数据流 | 验收 | 工作包 |
|---|---|---|---|
| REQ-T01 | 扩展装配 → 受信目录、CLI/Python 同源校验 | AC-01 | S1-T |
| REQ-T02 | 任务 → 能力、类别策略、可选预测与导出 | AC-01 | S1-T |
| REQ-T03 | Trainer → 计数、采样器、随机恢复、DDP 拒绝 | AC-01、AC-06 | S1-T/S4 |
| REQ-T04 | 评价器 → 清单、全量排序、序列复评 | AC-04、AC-06 | S1-R/S4 |
| REQ-M01 | 模型角色 → 机器映射和模型外流程 | AC-02 | S1-M |
| REQ-M02 | 注册解析 → 原生、配置与能力分级 | AC-01、AC-02 | S1-M |
| REQ-M03 | 分层门禁 → 构建栈、例外和实例表 | AC-02 | S1-M |
| REQ-M04 | 组合器 → 容器、共享、DAG | AC-02 | S1-M/S3/S4 |
| REQ-F01 | 模型契约 → 四类规格及推导 | AC-02 | S1-M |
| REQ-F02 | 连接检查 → 四态、显式适配 | AC-02 | S1-M |
| REQ-F03 | 装配与导出 → 分段校验、可定位错误 | AC-02、AC-07 | S1-M/S2 |
| REQ-F04 | 组件边界 → 旧属性映射及开销对照 | AC-02、AC-08 | S1-M/S4 |
| REQ-D01 | 新 DVX → 来源与任务视图分离 | AC-03 | S1-D |
| REQ-D02 | 记录 → 身份、实例、提示、轨迹 | AC-03、AC-06 | S1-D/S3/S4 |
| REQ-D03 | 适配 → 同源读写、引用与损失报告 | AC-03 | S1-D/S3 |
| REQ-D04 | 变换与切分 → 几何、有效位、泄漏审计 | AC-03 | S1-D/S3/S4 |
| REQ-R01 | 检索协议 → 正负关系、忽略、开放集 | AC-04 | S1-R |
| REQ-R02 | 向量模型 → 训练头、共享、度量损失 | AC-04 | S1-R |
| REQ-R03 | 索引流程 → 比对、阈值、全库排序 | AC-04 | S1-R |
| REQ-P01 | 统一模型 → 同源权重和共享解码 | AC-05 | S3/S4 |
| REQ-P02 | 交互会话 → 几何提示与缓存 | AC-05 | S3 |
| REQ-P03 | 提示编码 → 示例、文本、意图 | AC-05 | S4 |
| REQ-P04 | 融合与记忆 → 目标绑定、联合与传播 | AC-05、AC-06 | S4 |
| REQ-P05 | 训练与复评 → 部分监督、分提示回归 | AC-05 | S3/S4 |
| REQ-V01 | Session → 独立状态和生命周期 | AC-06 | S4 |
| REQ-V02 | MOT → 检测、关联、轨迹、训练 | AC-06 | S4 |
| REQ-V03 | SOT → 共享编码、帧对、还原 | AC-06 | S4 |
| REQ-V04 | VOS → 掩码、记忆读写和时序监督 | AC-05、AC-06 | S4 |
| REQ-X01 | PT 预测 → 可信权重、批量与会话 | AC-07 | S1-R/S3/S4 |
| REQ-X02 | ORT → 独立 Python、原生 C++ | AC-07 | S2/S5 |
| REQ-X03 | TensorRT → 目标构建、精度及 Profile | AC-07 | S5 |
| REQ-X04 | 导出器 → 多入口、动态形状与状态 | AC-07 | S1-R/S2/S3/S4 |
| REQ-X05 | 模型包 → 子图、资源、协议和样例 | AC-07 | S2/S3/S4 |
| REQ-X06 | 验证 → 跨语言分层对照及性能 | AC-07 | S2/S5 |
| 全部 | 变更管理 → 保留项回归、退出项记录与回退 | AC-08 | S0–S5 |
