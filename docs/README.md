# DVisionix 文档索引

> 状态: 生效（P2 文档同步后全量索引）
> 受众: agent / 维护者 / 使用者
> 更新触发: 新增、移动、删除文档；修改文档职责或更新触发条件时
> 相关: [AGENTS.md](../AGENTS.md)、`docs/decisions/0001-docs-system.md`

本页是**全项目文档地图**：每份文档的受众、内容、更新触发条件都在表中。目标：agent 不需要通读仓库就能找到「该改哪里、不能碰什么」；维护者知道「改代码时同步哪篇文档」；使用者只读 `guides/`。

## 0. 文档分层与真相优先级

| 优先级 | 层 | 回答什么问题 | 与代码冲突时 |
|---|---|---|---|
| ① | 代码 + 测试 | 实际行为是什么 | 最高裁决 |
| ② | `docs/contracts/` + `docs/domain/` | 必须遵守什么；违反 = bug | 视为 bug：开 `BUG-xxx`，修代码或经 ADR 修契约 |
| ③ | `docs/architecture/` | 系统怎么组成、数据怎么流 | 以 ② 为准；architecture 描述结构与设计意图 |
| ④ | `docs/decisions/` | 为什么这样定（只增不改） | 解释历史，不推翻当前契约 |
| ⑤ | `docs/guides/` | 使用者怎么做 | 以 ② 为准修 guides |
| ⑥ | `docs/todo/` | 现在缺什么、做到哪了 | 以代码实际状态更新 |
| ⑦ | `docs/archive/` | 历史快照 | 只读，**永远不作为当前依据** |

## 1. 阅读路径

- **下一阶段实现团队**：[需求基线](requirements.md) → [架构与实施交接](architecture/05-next-stage.md) → [决策取舍](decisions/0016-next-stage-boundaries.md) → [现有架构](architecture/00-overview.md) / [模型规则](domain/model-dev-rules.md) / [契约](contracts/README.md) → [能力边界](todo/unimplemented.md) / [路线图](todo/roadmap.md)。目标设计不覆盖现行实现与契约。
- **S2 模型包 / 独立运行端（已随 v2.1.0 本地发布，2027-01-01；获批范围最终独立验收 PASS（task-71，reviewer-6，2027-01-01；0 P0/P1/P2；3 项 P3 由 lead 记录处置）；切片 1 分类/检索已实现并自测、补充审查 task-61 PASS（仅切片 1）；切片 2 检测/分割/多任务实现与执行者自测证据已交付（运行端 **351 passed**（task-68 后；历史 330/343）；构包器 **192 passed**（task-67 后；历史 142）+ 主打包 **7 passed**，构包链测试用 stub verify），切片 2 提前独立审查 task-65 **NEEDS_CHANGES**（1 P1 + 3 P3）→ task-66/67/68 修复 → task-69 差异复审 **PASS（仅 task-66/67 修复范围）**，P3-3 由 task-70 修复；独立 PT 参考 task-63 已完成校验；真实五类干净环境 task-59 已完成（未验证项见报告）；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告）**；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权））**：[S2 契约](contracts/11-model-package-runtime.md) → [ADR-0021](decisions/0021-model-package-runtime.md) → [部署指南](guides/13-export-deployment.md) → [status §3.7](todo/status.md) → `delivery-evidence/S2/`（仓外证据）。[S2 契约](contracts/11-model-package-runtime.md) 是仓库内规范性文本；仓外 `S2-CONTRACT-REVIEW.md` v2 为 2026-12-31 已批准基线（批准记录见 `DELIVERY-PLAN.md`）；模型包/结果 schema 为 v1。
- **Agent（改代码前）**：根 [AGENTS.md](../AGENTS.md) → 本索引 → `contracts/00-conventions.md` → `domain/README.md` → `todo/status.md` → 按第 3 节「改代码同步矩阵」读对应文档。
- **新维护者**：`architecture/00-overview.md` → `01-module-map.md` → `02-data-flow.md` → `03-training-runtime.md` → `04-quality-gates.md` → 本索引。
- **使用者**：`guides/01-installation.md` → `guides/02-quickstart.md` → 按任务读 `guides/04-datasets.md` / `05-training.md` / `08-10` / `12-inference.md` / `13-export-deployment.md`。
- **查历史原因**：`decisions/README.md` 的 ADR 索引。

## 2. 文档地图

> 状态：`生效` = 内容已就绪；`草稿` = P0 骨架；`待写(Px)` = 计划在 Px 阶段产出；`保留` = 不参与本次重构；`只读` = 归档不再修改。

### 2.1 根级

| 文档 | 受众 | 内容 | 更新触发 | 状态 |
|---|---|---|---|---|
| `AGENTS.md` | agent | agent 入口：环境/命令/目录/硬约束/停手条件/PR 清单 | 命令、目录结构、硬约束变化时 | 生效 |
| `README.md` | user | 人类门面：定位/能力/安装/三条命令/文档入口 | 能力清单、安装方式、版本变化时 | 生效 |
| [docs/requirements.md](requirements.md) | 架构团队/maintainer/agent | 下一阶段需求基线、验收场景、分期建议与设计交付要求（非现行 API） | 负责人确认目标、范围、优先关系或验收口径变更时 | 生效 |
| `CHANGELOG.md` | all | 按版本的时间线变更记录 | 每次发布；影响用户行为的 PR | 保留 |
| `CodePlan.md` | — | 已解散：内容拆分到 docs/，原文归档 `docs/archive/legacy-codeplan.md` | —（已退役，不再更新） | 已删除(P5) |

### 2.2 `docs/architecture/` — 架构（系统边界 / 模块 / 数据流 / 运行时 / 门禁）

| 文档 | 受众 | 内容 | 更新触发 | 状态 |
|---|---|---|---|---|
| `00-overview.md` | maintainer/agent | 定位、目标、非目标、系统边界、运行形态、关键依赖、术语表、读者路径 | 项目目标、边界、依赖变化时 | 生效 |
| `01-module-map.md` | maintainer/agent | 分层图、模块职责、注册表全景、组件清单、依赖方向、扩展点（含 S1-M 试验性 `spec`/`composer` 分层） | 模块增删、分层或注册表变化时 | 生效 |
| `02-data-flow.md` | maintainer/agent | 端到端链路（mermaid）：config→构建→训练→评估→ckpt→推理→导出；4 任务路径与产物 | 链路或产物变化时 | 生效 |
| `03-training-runtime.md` | maintainer/agent | Trainer 生命周期、回调顺序、DDP/AMP/累积/resume/workdir | 训练运行时行为变化时 | 生效 |
| `04-quality-gates.md` | maintainer/agent | 测试分层与 markers、CI、分层检查器、打包发布、基线数字策略 | 门禁 / CI / 发布流程变化时 | 生效 |
| [05-next-stage.md](architecture/05-next-stage.md) | 实现团队/测试团队/agent | 下一阶段目标架构、跨模块边界、C0–C5、实施工作包与 REQ→AC 追踪 | 确认范围、接口边界、分期或验收变化时 | 生效（目标设计） |
| `layers.yaml` | 机器 | R1-R3 机器清单（`tools/check_layering.py` 消费） | 分层规则或例外变化时 | 保留 |

### 2.3 `docs/contracts/` — API 契约（每模块的公开 API 与模块级规则）

| 文档 | 受众 | 内容 | 更新触发 | 状态 |
|---|---|---|---|---|
| `README.md` | maintainer/agent | 契约体系、`C-xxx` ID、稳定性等级、修改流程、inventory 说明 | 契约规范变化时 | 生效 |
| `00-conventions.md` | agent | 命名、类型/形状、异常族、返回与副作用、设备/dtype、可选依赖降级、API 稳定性标签 | 全局约定变化时 | 生效 |
| `01-config.md` | agent | `Config` API、YAML 继承、CLI 覆盖、schema、默认值、配置哈希 | 配置 API / 键变化时 | 生效 |
| `02-registry.md` | agent | `Registry` / `build_from_cfg`、注册名规则、别名、错误行为、S1-M 可选 role 与仅受控上下文的守卫 | 注册机制变化时 | 生效 |
| `03-data.md` | agent | `Sample`/`BaseDataset`/transforms/DVX v2 schema/public view/parsers/split/manifest/collate/presets | 数据 API 或 DVX schema 变化时 | 生效 |
| `04-models.md` | agent | `BaseModel`、`task_type`/`supported_tasks`/`input_style`/`needs_batch`、`decode`、backbone `out_channels`、head 参数、loss、检测器装配；S1-M 试验性 spec/组合/固定共享双塔（`C-MOD-23`） | 模型 API / 契约变化时 | 生效 |
| `05-training.md` | agent | `BaseTask`/`Trainer`/`Callback`/checkpoint/optim/workdir/contract | 训练 API 变化时 | 生效 |
| `06-metrics.md` | agent | `BaseMetric`/`MetricCollection`/presets/命名/`per_class`/`ignore_index` | 指标 API 变化时 | 生效 |
| `07-inference.md` | agent | `PreprocessSpec`/`Pipeline`/`Results`/`Predictor`/CLI | 推理 API 变化时 | 生效 |
| `08-export.md` | agent | `BaseExporter`/`EXPORTERS`/`ExportResult`/`VerifyReport`/metadata/sidecar | 导出 API 变化时 | 生效 |
| `09-tools-cli.md` | agent | CLI（含 S1-T `evaluate` 与 S1-R `retrieval`）的参数、退出码、产物、错误契约、`--plugin`/`--trusted` | CLI 变化时 | 生效 |
| [10-retrieval.md](contracts/10-retrieval.md) | agent / 维护者 | S1-R：`embedding_model`、内置 retrieval 任务/配置、三套评价与校准、四函数/精确索引/CLI、向量 ONNX 导出与 provenance/兼容规则；R2 `identity_batch`、`metric`/`joint` 与训练 ignore | 检索 API/行为/索引/导出变化时 | 生效（R1、R2 已按获批范围独立通过；仅 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04 获批范围） |
| [11-model-package-runtime.md](contracts/11-model-package-runtime.md) | agent / 维护者 | S2：只读模型包 v1（字段/校验/路径安全/资源/依赖/样例）、独立 `dvx_runtime` API/CLI/退出码/结果 schema v1、构包器参数/权重信任/`input_names=["image"]`/五类路线、支持矩阵/平台/干净环境、许可与固定 seed 新权重边界、符号输出维运行时语义与已知限制 | 模型包 v1 字段/校验、运行端 API/CLI/结果、构包器路线或权重信任、支持矩阵/干净环境/许可口径变化时 | 生效（S2 契约 v2 已批准：2026-12-31 负责人确认；模型包/结果 schema v1；切片 1（分类/检索）已实现并自测、补充审查 task-61 PASS（仅切片 1，不替代最终验收）；切片 2（检测/分割/多任务）实现与执行者自测已交付（运行端 **351 passed**；构包器 **192 passed** + 主打包 **7 passed**，构包链测试用 stub verify），task-65 NEEDS_CHANGES → task-66/67/68 修复 → task-69 差异复审 PASS（仅 task-66/67 范围），P3-3 由 task-70 修复；真实五类干净环境 task-59 已完成；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）） |
| `_inventory.md` | agent | **自动生成**：注册表键、公开导出、CLI、异常、配置键、测试口径（`python tools/gen_docs_inventory.py`） | 代码变化后重新生成；CI 用 `--check` 校验漂移 | 生效（自动生成） |

### 2.4 `docs/domain/` — 领域规则与隐性契约（`DR-xxx`）

| 文档 | 受众 | 内容 | 更新触发 | 状态 |
|---|---|---|---|---|
| `README.md` | agent | DR 规则体系、编号、新增流程、代码引用格式 | 规则体系变化时 | 生效 |
| `coordinates-and-masks.md` | agent | box 格式分层约定、归一化 cxcywh、ltrb、mask dtype/背景/ignore、RGB vs BGR、几何同步 | 坐标/掩码语义变化时 | 生效 |
| `data-semantics.md` | agent | classes 顺序 = label id、`data_type` 语义、切分不变量与泄漏警告、`ignore_labels`、伪标签政策 | 数据语义变化时 | 生效 |
| `training-semantics.md` | agent | rank0 职责、`val_`/`train_` 前缀、monitor 键、早停/EMA/累积语义、seed/rank、workdir、ckpt schema | 训练语义变化时 | 生效 |
| `config-semantics.md` | agent | 加载优先级、未知键策略、别名、环境变量、配置哈希稳定性 | 配置语义变化时 | 生效 |
| `model-dev-rules.md` | agent | R1-R7、`decode` R4、`input_style`、`needs_batch`、`out_channels`、注册命名、测试模型隔离；S1-M 规格/显式适配/受控角色守卫（`DR-MODEL-14`） | 模型开发规则变化时 | 生效 |
| `artifact-contract.md` | agent | `history.csv` / `best_metrics.csv` / JSONL / TensorBoard tags / `ema_last.pt` / `best.onnx.json` / rank0 归属 | 产物格式变化时 | 生效 |
| `testing-rules.md` | agent | markers、fixtures、禁网络、GPU guard、E2E 门禁、seed、断言要求 | 测试规范变化时 | 生效 |

### 2.5 `docs/decisions/` — 决策记录（ADR，只增不改）

| 文档 | 受众 | 内容 | 更新触发 | 状态 |
|---|---|---|---|---|
| `README.md` | maintainer | ADR 流程、模板、状态、索引；「什么才算决策」判定标准 | 流程变化时 | 生效 |
| `0001-docs-system.md` | maintainer | 文档分层、真相优先级、索引与稳定 ID 体系 | 决策记录 | 生效 |
| `0002-config-driven-registry.md` | maintainer | 配置驱动 + 注册表 + 惰性导入 | 决策记录 | 生效 |
| `0003-layering-rules-and-ast-gate.md` | maintainer | R1-R7 与 AST 分层检查器 | 决策记录 | 生效 |
| `0004-dvx-dataset-standard.md` | maintainer | DVX 标准数据集与非破坏切分 | 决策记录 | 生效 |
| `0005-task-trainer-and-contracts.md` | maintainer | Task/Trainer 解耦 + 三级契约 | 决策记录 | 生效 |
| `0006-routed-multi-task.md` | maintainer | 路由式多任务分类 | 决策记录 | 生效 |
| `0007-inference-protocol.md` | maintainer | 推理 `PreprocessSpec`/`Results` 协议 | 决策记录 | 生效 |
| `0008-export-system-and-return-types.md` | maintainer | 导出体系与 v2.0.0 返回类型变更 | 决策记录 | 生效 |
| `0009-v1.1-semantics-fixes.md` | maintainer | decode 索引/损失归一化/margin 生效及其历史可比性 | 决策记录 | 生效 |
| `0010-version-packaging-release.md` | maintainer | 版本单一来源、打包与发布门禁 | 决策记录 | 生效 |
| `0011-test-baseline-and-truth.md` | maintainer | 测试基线以 CI/生成物为准、文档真相优先级、归档策略 | 决策记录 | 生效 |
| `0012-v2.0.2-correctness-fixes.md` | maintainer | v2.0.2 正确性修复（`BUG-001`…`BUG-010`）的决策、允许的语义变更与回滚方式 | 决策记录 | 生效 |
| `0013-v2.1-p1-correctness-fixes.md` | maintainer | v2.1 P1 正确性修复（`BUG-011`…`BUG-054` 中的 27 条）的决策、允许的语义变更与回滚方式 | 决策记录 | 生效 |
| `0014-release-gates.md` | maintainer | 发布门禁：release `verify` job（测试 + tag-版本一致性）、sdist 内容契约与发行物版本校验 | 决策记录 | 生效 |
| `0015-v2.1-p2-correctness-fixes.md` | maintainer | v2.1 P2 正确性修复（`BUG-027`…`BUG-055` 中的 18 条）的决策、允许的语义变更（DDP/RNG/EMA/one_cycle、全景 SQ、MaskAP、多标签、归一化、infer、配置键、split 指纹、尺寸校验、异常族、`ema_last.pt`）与回滚方式 | 决策记录 | 生效 |
| [0016-next-stage-boundaries.md](decisions/0016-next-stage-boundaries.md) | maintainer/实现团队/agent | 下一阶段架构取舍、新 DVX 与测试模型退出边界（2026-12-28 负责人授权生效；仅目标边界，S0 已实现并通过独立验收，证据包 `delivery-evidence/S0/review-BC/S0-BC-r3-final-review.md`） | 决策状态、关联契约或回滚条件变化时 | 生效 |
| [0017-s1m-model-spec-composition.md](decisions/0017-s1m-model-spec-composition.md) | maintainer/实现团队/agent | S1-M 试验性模型规格/四态连接、受控角色守卫、固定顺序链与固定共享双塔的范围、取舍、边界与回滚（2026-12-28 负责人批准 S1-M 公共方案；S1-M 获批范围的实现与证据已通过 task-8 独立审查（2026-12-28 最终 PASS，证据包相对标识 `delivery-evidence/S1/M/review/S1-M-r5-final-review.md`）） | 决策状态、关联契约或回滚条件变化时 | 生效 |
| [0018-single-dvx-v2-switch.md](decisions/0018-single-dvx-v2-switch.md) | maintainer/实现团队/agent | S1-D 单一 DVX v2 读取、v1 规格/reader/下标 `SplitResult` 退场、公开投影与 manifest/转换语义、回退方式（2026-12-29 按 S1-D 选择 A 与 lead 切换授权实施；S1-D 获批 A 范围已独立通过：AC-03 身份/划分/三路子集与 AC-08 例外，证据包 `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md`；不表示完整 AC-03/AC-08、S1-T/R、真实数据 baseline 或发布） | 决策状态、关联契约或回滚条件变化时 | 生效 |
| [0019-s1t-explicit-task-extensions.md](decisions/0019-s1t-explicit-task-extensions.md) | maintainer/实现团队/agent | S1-T 显式任务扩展、共享装配、`extensions.json` 来源/恢复绑定、安全权重复评与范围边界（2026-12-29 按 S1-T 批准方案实施；S1-T / AC-01 已批准范围已通过 task-22 最终独立审查（r2，证据包 `delivery-evidence/S1/T/review/S1-T-r2-task23-final-review.md`；r1 两项 P2 关闭），不表示完整 AC、S1-R、真实数据/工业效果或发布通过） | 决策状态、关联契约或回滚条件变化时 | 生效 |
| [0020-s1r-retrieval.md](decisions/0020-s1r-retrieval.md) | maintainer/实现团队/agent | S1-R 图像检索：内置受信 retrieval 任务、`embedding_model`、v2 身份/协议、候选/三套指标/独立校准、精确索引与受信内置向量导出；R2 `identity_batch`/`metric`/`joint`（R1、R2 已按获批范围独立通过（task-29 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`）；不表示完整 AC-07、C++/DAG/向量数据库/S2、GPU/DDP、训练内自动导出、真实数据效果或发布） | 决策状态、检索范围/契约或回滚条件变化时 | 生效 |
| [0021-model-package-runtime.md](decisions/0021-model-package-runtime.md) | maintainer/实现团队/agent | S2 模型包 v1 与独立 Python ORT 运行端：独立 `dvx-runtime`/只读包 v1/结果 schema v1、五类路线与图外解码、构包器/权重信任、干净环境与哈希锁、OpenCV headless 选型偏差、许可与固定 seed 新权重边界（2026-12-31 负责人确认四项；切片 1（分类/检索）已实现并自测、补充审查 task-61 PASS（仅切片 1）；切片 2（检测/分割/多任务）实现与执行者自测已交付（运行端 **351 passed**（task-68 后；历史 330/343）；构包器 **192 passed**（task-67 后；历史 142）+ 主打包 **7 passed**，构包链测试用 stub verify），task-65 NEEDS_CHANGES → task-66/67/68 修复 → task-69 差异复审 PASS（仅 task-66/67 范围），P3-3 由 task-70 修复；真实五类干净环境 task-59 已完成；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）） | 决策状态、S2 范围/契约或回滚条件变化时 | 生效 |

### 2.6 `docs/guides/` — 用户使用文档

| 文档 | 受众 | 内容 | 更新触发 | 状态 |
|---|---|---|---|---|
| `01-installation.md` | user | 环境、安装、extras、平台注意事项 | 安装方式/依赖变化时 | 生效 |
| `02-quickstart.md` | user | 5 分钟：训练/推理/导出/编程式 API | 入口命令/API 变化时 | 生效 |
| `03-configuration.md` | user | YAML、继承、CLI 覆盖、schema、工作目录、resume | 配置系统变化时 | 生效 |
| `04-datasets.md` | user | DVX v2 概念、init/check/convert 工具、切分/清单、真实数据只读限制、自定义数据 | DVX/数据工具变化时 | 生效 |
| `05-training.md` | user | train.py 全参数、任务、DDP、AMP、EMA、早停、resume、产物 | 训练入口/行为变化时 | 生效 |
| `06-custom-components.md` | user | 自定义 layer/backbone/head/loss/metric/callback/transform/dataset | 扩展点变化时 | 生效 |
| `07-custom-tasks.md` | user | `BaseTask` 实现、配置接线、能力声明、契约校验、S1-T 显式任务扩展/插件与复评 | Task 契约/扩展面变化时 | 生效 |
| `08-task-detection.md` | user | 检测：组件、decode、损失权重、mAP | 检测链路变化时 | 生效 |
| `09-task-segmentation.md` | user | 分割：数据、训练、评估 | 分割链路变化时 | 生效 |
| `10-task-classification-multitask.md` | user | 分类 + margin 头 + 多任务 + SimCLR/线性评估 | 对应任务变化时 | 生效 |
| `11-model-zoo.md` | user | 骨干/颈部/头/检测器清单、选型建议、lite 标注 | 组件增删时 | 生效 |
| `12-inference.md` | user | Preprocess/Results/Predictor/CLI/已知限制 | 推理链路变化时 | 生效 |
| `13-export-deployment.md` | user | 导出体系、CLI、ONNX 校验、部署现状与缺口；S2 独立 `dvx-runtime`/模型包 v1 用法与边界（已随 v2.1.0 本地发布，2027-01-01：五类已实现并执行者自测；task-65 NEEDS_CHANGES → task-66/67/68 修复 → task-69 差异复审 PASS（仅 task-66/67 范围），P3-3 由 task-70 修复；真实五类干净环境 task-59 已完成；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置）；已随 v2.1.0 本地发布，2027-01-01，annotated tag `v2.1.0`，未 push、未上传 PyPI/GitHub，对外发布另行授权） | 导出/部署变化时 | 生效 |
| `14-metrics-and-logging.md` | user | 指标/组合/预设 + 日志/JSONL/TensorBoard/history | 指标或日志变化时 | 生效 |
| `15-troubleshooting.md` | user | 常见错误表、FAQ、口径陷阱（整合各文档「已知限制」） | 新问题沉淀时 | 生效 |
| [16-retrieval.md](guides/16-retrieval.md) | user | R1/R2 图像检索链路：配置、训练/恢复/三套复评、提取/比对/精确索引/查询、向量 ONNX/ORT 对照与限制 | 检索入口/配置/产物变化时 | 生效（R1/R2 已按获批范围独立通过） |

### 2.7 `docs/todo/` — 待办（每个 PR 必更；发布时更新 status/roadmap）

| 文档 | 受众 | 内容 | 更新触发 | 状态 |
|---|---|---|---|---|
| `README.md` | agent/maintainer | 图例、ID、状态流转、同步规则、汇总统计 | 流程变化时 | 生效 |
| `bugs.md` | agent/maintainer | `BUG-xxx`：当前缺陷（P0/P1，含证据/触发/状态/目标版本） | 每个修复 PR；发现新缺陷时 | 生效 |
| `tech-debt.md` | maintainer | `TD-xxx`：P2/P3、死代码、未验证组件、性能、文档债 | 每次重构/清理时 | 生效 |
| `unimplemented.md` | user/maintainer | `LIM-xxx`：明确未实现/已知限制（现状/绕过/计划） | 能力或限制变化时 | 生效 |
| `roadmap.md` | maintainer | `RM-…`：v2.0.2 / v2.1 / v2.2 / v3（目标/范围/验收/优先级） | 每次发布或计划调整时 | 生效 |
| `status.md` | agent/maintainer | 版本、环境事实、基线数字来源与复现命令、门禁状态、已知阻塞（**全项目唯一「现状数字」来源**） | 每次发布；修复批次合并后；环境/门禁变化时 | 草稿 |
| `real-data-audit.md` | agent/maintainer | 2026-12-15 真实数据可信度只读审计：默认 spec 未启用 `group_by`/`pred_score_min`/`exclude_background` → 仍不能宣称 baseline 可信；治理配置与 `RM-v2.1-09` 暂缓（用户 2026-12-15 决定） | 真实数据或治理配置变化、重新审计、相关 BUG 修复后 | 生效 |

### 2.8 `docs/archive/` — 归档（只读）

| 文档 | 受众 | 内容 | 更新触发 | 状态 |
|---|---|---|---|---|
| `README.md` | maintainer | 归档规则 + 旧路径→新路径迁移表 | 新增归档批次时 | 生效 |
| `legacy-codeplan.md` | maintainer | 旧 CodePlan 原文快照 | 永不更新 | 生效（已迁移） |
| `v1.1-changes.md` | maintainer | v1.1 迁移指南（原 `docs/history/v1.1_changes.md`） | 永不更新 | 生效（已迁移） |
| `v1.1-plan.md` | maintainer | v1.1/v1.1.1 执行计划与验收（原 `docs/history/v1.1_plan.md`） | 永不更新 | 生效（已迁移） |
| `v2-contracts/`（5 份） | maintainer | v2 P0–P5 实现契约（原 `docs/history/design/`） | 永不更新 | 生效（已迁移） |
| `p1-facts-digest.md` | maintainer | P1 工作底稿：旧文档盘点/CodePlan 引用清点/70 条规则候选 | 永不更新 | 生效（已归档） |
| `p2-ids-and-findings.md` | maintainer | P2 工作底稿：冻结 ID 宪法 + 审计事实（BUG 编号来源） | 永不更新 | 生效（已归档） |

### 2.9 `docs/_templates/` — 文档模板（模板本身随流程变化维护）

| 文件 | 用途 |
|---|---|
| `README.md` | 元信息头规范、写作要求、评审清单 |
| `architecture.md` | 架构文档模板 |
| `contract.md` | 契约文档模板（含 `C-xxx` 条目格式） |
| `domain-rules.md` | 领域规则模板（含 `DR-xxx` 条目格式） |
| `adr.md` | 决策记录模板 |
| `guide.md` | 用户指南模板 |
| `local-agents.md` | 目录局部导航（`AGENTS.md`）模板 |


### 2.10 目录局部导航（`AGENTS.md`）

> 每个主要目录一个 ≤15 行的局部导航（职责 / 关键文件 / 上下游 / 不可做 / 详见），供 agent 进入目录时先读。局部导航由 `tools/check_docs.py` 检查行数、元信息与登记状态。

| 路径 | 覆盖范围 | 更新触发 | 状态 |
|---|---|---|---|
| `AGENTS.md` | 仓库总入口（根级，见 2.1） | 命令/目录/硬约束变化时 | 生效 |
| `dvisionix/AGENTS.md` | 库入口与子包地图 | 子包增删/入口变化时 | 生效 |
| `dvisionix/config/AGENTS.md` | Config/schema/defaults | 配置机制变化时 | 生效 |
| `dvisionix/data/AGENTS.md` | 数据层与 DVX | 数据 API/schema 变化时 | 生效 |
| `dvisionix/models/AGENTS.md` | 模型层与分层规则 | 模型契约/分层变化时 | 生效 |
| `dvisionix/training/AGENTS.md` | 训练引擎与任务 | 训练 API 变化时 | 生效 |
| `dvisionix/metrics/AGENTS.md` | 指标层 | 指标 API 变化时 | 生效 |
| `dvisionix/inference/AGENTS.md` | 推理链路 | 推理 API 变化时 | 生效 |
| `dvisionix/export/AGENTS.md` | 导出体系 | 导出 API 变化时 | 生效 |
| `dvisionix/utils/AGENTS.md` | 设备与日志工具 | 工具 API 变化时 | 生效 |
| `tools/AGENTS.md` | CLI 与仓库检查脚本 | 新增/修改 CLI 时 | 生效 |
| `tests/AGENTS.md` | 测试组织与 markers | 测试规范变化时 | 生效 |
| `runtime/python/AGENTS.md` | 独立 `dvx-runtime` 运行端 | 运行端 API/CLI/结果或边界变化时 | 生效 |
| `runtime/python/tests/AGENTS.md` | 运行端测试套件 | 运行端夹具/门禁变化时 | 生效 |
| `configs/AGENTS.md` | 官方配置与模板 | 配置结构变化时 | 生效 |

## 3. 维护规则

### 3.1 改代码时的文档同步矩阵（**硬性**）

| 改动类型 | 必须同步 |
|---|---|
| public API / 类签名 / 返回类型 | `contracts/*.md`（对应 `C-xxx`）+ `guides/*`（若用户可见）+ `CHANGELOG` |
| 配置键 / schema / 默认值 | `contracts/01-config.md` + `domain/config-semantics.md` + `guides/03-configuration.md` + `CHANGELOG` |
| 注册组件增删 / 改名 | `architecture/01-module-map.md` + `contracts/_inventory.md`（重生成）+ `guides/11-model-zoo.md` + `todo` |
| 行为 / 指标 / loss / 标签语义 | 一条 ADR + `CHANGELOG` + `contracts/*` + `domain/*` + `todo/bugs.md`（若为修复） |
| CLI 参数 / 退出码 / 产物 | `contracts/09-tools-cli.md` + `domain/artifact-contract.md` + `guides/*` + `CHANGELOG` |
| 模型包 v1 / 独立 `dvx-runtime` / 结果 schema / 运行依赖锁 | `contracts/11-model-package-runtime.md` + `guides/13-export-deployment.md` + `CHANGELOG` + `todo/status.md` + `ADR-0021`（不隐式改 CI/发布） |
| 目录结构 / 分层 / 门禁 | `architecture/01|04` + `AGENTS.md` + `architecture/layers.yaml` + 根 `README.md` |
| 修复缺陷 | `todo/bugs.md` 状态；若行为变化追加 ADR/CHANGELOG |
| 发布 | `todo/status.md` + `todo/roadmap.md` + `CHANGELOG` + `README.md` 版本说明 |

### 3.2 新增 / 移动 / 删除文档

1. 新建文件必须套用 `_templates/` 对应模板（含元信息头四行）。
2. 必须在本页第 2 节登记（受众 / 内容 / 更新触发 / 状态）。
3. 引用统一用稳定 ID（`C-xxx` / `DR-xxx` / `ADR-xxxx` / `BUG-xxx` / `TD-xxx` / `LIM-xxx` / `RM-…`）；不得引用「第 X 章」。
4. 删除文档前必须确认内容已被合并或归档，并在 `docs/archive/README.md` 登记。
5. 移动文档必须同步更新所有引用（`tools/check_docs.py` 会检查）。

### 3.3 冲突与数字规则

- 代码/测试与文档冲突：以代码为准开 `BUG-xxx`，修文档或经 ADR 修代码；不得两边各说一套。
- **数字类声明**（版本、测试数、覆盖率、文件数、组件数、性能值）只允许出现在 `todo/status.md`；其它文档只引用不复制。
- 历史文档（`docs/archive/`）不修改正文；需要更正就新增当前文档并登记迁移信息。

### 3.4 归档规则

- 历史快照一律放 `docs/archive/`，文件名带版本/主题；`docs/archive/README.md` 维护迁移表。
- 当前文档不得把 archive 作为权威依据；引用时标注「历史快照」。

## 4. 文档模板

见 `docs/_templates/`；模板使用要求见 `_templates/README.md`。

## 5. 校验

- 交付命令：`python tools/check_docs.py`：检查相对链接与路径存在、索引完整性、元信息头四行、稳定 ID 唯一性与引用锚点、`status.md` 版本与 `dvisionix/__init__.py` 一致、根/局部 `AGENTS.md` 规范。另有 `python tools/gen_docs_inventory.py --check`（清单漂移）。
- CI：`quality` job 运行 `check_docs.py`；`test` job 运行 `gen_docs_inventory.py --check`（见 `.github/workflows/ci.yml`）。
- 本页自身也在索引中（`docs/README.md`）。

## 6. 迁移状态

- 旧文档 → 新文档的逐篇映射见 `docs/archive/README.md` 的「迁移表」。
- 原 `docs/history/` 内容将在 P4 移入 `docs/archive/` 并加统一 banner。
- 原根级 `CodePlan.md` 内容在 P2 拆分后删除根文件，原文归档 `docs/archive/legacy-codeplan.md`。
- P1/P2 工作底稿已归档到 `docs/archive/{p1-facts-digest,p2-ids-and-findings}.md`；可自动生成部分已由 `docs/contracts/_inventory.md` 固化，规则沉淀到 `docs/domain/`。
- `docs/_templates/` 是文档模板（属于文档体系的一部分，见 2.9）。
