# 决策记录（ADR）

> 状态: 生效
> 受众: 维护者
> 更新触发: 新增决策时；决策状态变化时（生效 → 被 ADR-xxxx 取代）
> 相关: [ADR-0001](0001-docs-system.md)（模板示范）、[docs/README.md](../README.md)、[docs/architecture/](../architecture/)、[docs/domain/](../domain/)、[CHANGELOG.md](../../CHANGELOG.md)

## 1. 本目录是什么

记录**关键的、跨模块的、有取舍的**决策，解释「为什么现在是这样」。它不记录日常 bug 修复与参数调整——那些看 `CHANGELOG.md` 与 git 历史。

### 什么才算决策（满足 ≥2 条才记录）

1. 影响**多个模块**或长期约束（架构/分层/契约/数据格式/依赖）；
2. 存在**真实备选方案**且取舍不显然；
3. 改变**对外行为/接口/指标口径**，或纠正过错误假设；
4. 未来维护者会问「为什么不用更简单的做法」。

### 不记录的（避免噪音）

- 单文件 bug 修复、性能微调、文档措辞、测试数量变化、依赖小版本升级；
- 已经由 `contracts/` 明确规定的实现细节；
- 临时试验/被回滚的方案（除非回滚本身有教训，可写一条短 ADR）。

## 2. 格式与状态

- 文件：`docs/decisions/NNNN-kebab-title.md`（四位编号、递增、不复用）。
- 必含章节：`上下文` / `决策` / `备选方案与取舍` / `后果（正面/负面/风险）` / `验证与回滚` / `关联`。
- H1 后固定 4 行元信息：`状态` / `受众` / `更新触发` / `相关`（规范见 [docs/_templates/README.md](../_templates/README.md)）。
  ADR 元信息里的「状态」取值：`生效`（= accepted）→ `被 ADR-xxxx 取代`（= superseded）；
  草稿阶段可写 `草稿`。生命周期仍为 `proposed → accepted → superseded / rejected`。
- **ADR-0001 为模板示范**：新 ADR 可直接对照 [0001-docs-system.md](0001-docs-system.md)
  的章节结构、元信息写法与「诚实负面后果 + 真实备选方案」的展开方式。
- **只增不改**：已生效的 ADR 不修改正文；需要改就用新 ADR 取代，并在旧文顶部标注状态为
  `被 ADR-xxxx 取代`。
- 模板：`docs/_templates/adr.md`。

## 3. 索引

| 编号 | 标题 | 状态 | 关联 |
|---|---|---|---|
| [ADR-0001](0001-docs-system.md) | 文档体系重构（分层/真相优先级/稳定 ID） | 生效 | [docs/README.md](../README.md)、ADR-0011 |
| [ADR-0002](0002-config-driven-registry.md) | 配置驱动 + 注册表 + 惰性导入 | 生效 | `contracts/01-config.md`、`contracts/02-registry.md` |
| [ADR-0003](0003-layering-rules-and-ast-gate.md) | 分层规则 R1-R7 与 AST 分层检查器 | 生效 | `domain/model-dev-rules.md`、[architecture/layers.yaml](../architecture/layers.yaml) |
| [ADR-0004](0004-dvx-dataset-standard.md) | DVX 标准数据集与非破坏切分 | 生效 | `contracts/03-data.md`、`domain/data-semantics.md` |
| [ADR-0005](0005-task-trainer-and-contracts.md) | Task/Trainer 解耦与三级契约 | 生效 | `contracts/05-training.md`、`domain/training-semantics.md` |
| [ADR-0006](0006-routed-multi-task.md) | 路由式多任务分类 | 生效 | `contracts/04-models.md`、`guides/10-task-classification-multitask.md` |
| [ADR-0007](0007-inference-protocol.md) | 推理 PreprocessSpec / Results 协议 | 生效 | `contracts/07-inference.md`、`guides/12-inference.md` |
| [ADR-0008](0008-export-system-and-return-types.md) | 导出体系与 v2.0.0 返回类型变更 | 生效 | `contracts/08-export.md`、[CHANGELOG.md](../../CHANGELOG.md) |
| [ADR-0009](0009-v1.1-semantics-fixes.md) | v1.1/v1.1.1 语义修复与历史可比性 | 生效 | [CHANGELOG.md](../../CHANGELOG.md)、`docs/todo/bugs.md` |
| [ADR-0010](0010-version-packaging-release.md) | 版本单一来源、打包与发布门禁 | 生效 | [docs/todo/status.md](../todo/status.md)、[pyproject.toml](../../pyproject.toml) |
| [ADR-0011](0011-test-baseline-and-truth.md) | 测试基线、文档真相与归档策略 | 生效 | [docs/README.md](../README.md)、[docs/todo/status.md](../todo/status.md)、[docs/archive/](../archive/) |
| [ADR-0012](0012-v2.0.2-correctness-fixes.md) | v2.0.2 正确性修复与语义变更 | 生效 | [CHANGELOG.md](../../CHANGELOG.md)、`docs/todo/bugs.md`（`BUG-001`…`BUG-010`）、`contracts/`、`domain/` |
| [ADR-0013](0013-v2.1-p1-correctness-fixes.md) | v2.1 P1 正确性修复与语义变更 | 生效 | [CHANGELOG.md](../../CHANGELOG.md)、`docs/todo/bugs.md`（`BUG-011`…`BUG-054` 中的 27 条）、`contracts/`、`domain/`、`guides/`、`TD-037`…`TD-042` |
| [ADR-0014](0014-release-gates.md) | 发布门禁：测试 / tag-版本一致性 / sdist 内容契约 / 发行物版本 | 生效 | [.github/workflows/release.yml](../../.github/workflows/release.yml)、[MANIFEST.in](../../MANIFEST.in)、[tests/test_packaging.py](../../tests/test_packaging.py)、`docs/todo/tech-debt.md`（`TD-028`）、ADR-0010 |
| [ADR-0015](0015-v2.1-p2-correctness-fixes.md) | v2.1 P2 正确性修复与语义变更 | 生效 | [CHANGELOG.md](../../CHANGELOG.md)、`docs/todo/bugs.md`（P2 18 条）、`contracts/`、`domain/`、`guides/`、`TD-043`…`TD-054`、`BUG-056`…`BUG-082`、[real-data-audit.md](../todo/real-data-audit.md) |
| [ADR-0017](0017-s1m-model-spec-composition.md) | S1-M 试验性模型规格、受控组合与固定共享双塔 | 生效（2026-12-28 负责人批准 S1-M 公共方案；S1-M 获批范围的实现与证据已通过 task-8 独立审查（2026-12-28 最终 PASS，证据包相对标识 `delivery-evidence/S1/M/review/S1-M-r5-final-review.md`）；S1-M 获批实现已随 v2.0.3 本地发布（2026-12-29）；本决定不代表 S1-D/T/R 或完整 AC） | `contracts/04-models.md`（`C-MOD-23`）、`contracts/02-registry.md`（`C-REG-07`）、`domain/model-dev-rules.md`（`DR-MODEL-14`）、[ADR-0016](0016-next-stage-boundaries.md) |
| [ADR-0018](0018-single-dvx-v2-switch.md) | S1-D 单一 DVX v2 读取、v1 退场与切分清单 | 生效（2026-12-29 按 S1-CONTRACT-REVIEW S1-D 选择 A 与 lead 切换授权实施；S1-D 获批 A 范围已独立通过：AC-03 身份/划分/三路子集与 AC-08 例外，证据包 `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md`；S1-D 实现已随 v2.0.3 本地发布（2026-12-29）；不表示完整 AC-03/AC-08、S1-T/R 或真实数据 baseline） | `contracts/03-data.md`（`C-DATA-06`…`C-DATA-15`）、`contracts/09-tools-cli.md`、`domain/data-semantics.md`、[ADR-0004](0004-dvx-dataset-standard.md)、[ADR-0016](0016-next-stage-boundaries.md) |
| [ADR-0019](0019-s1t-explicit-task-extensions.md) | S1-T 显式任务扩展、共享装配与全量复评 | 生效（2026-12-29 负责人批准 S1-T 公共方案；S1-T / AC-01 已批准范围已通过 task-22 最终独立审查（r2，2026-12-29，证据包 `delivery-evidence/S1/T/review/S1-T-r2-task23-final-review.md`；r1 两项 P2 关闭），S1-T 已随 v2.0.3 本地发布（2026-12-29）；不表示完整 AC、S1-R 或真实数据/工业效果） | `contracts/05-training.md`（`C-TRAIN-17`）、`contracts/02-registry.md`（`C-REG-08`）、`contracts/01-config.md`、`contracts/09-tools-cli.md`（`C-TOOL-11`）、`domain/training-semantics.md`（`DR-TRAIN-15`）、[ADR-0016](0016-next-stage-boundaries.md) |
| [ADR-0020](0020-s1r-retrieval.md) | S1-R 图像检索（内置任务、向量模型、评价/校准、索引与向量导出、R2 采样与度量/联合目标） | 生效（2026-12-29 负责人批准 S1-R 公共方案；R1、R2 已按获批范围独立通过（task-29 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`）；仅 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04 获批范围；R1/R2 已随 v2.0.3 本地发布（2026-12-29）；不表示完整 AC-07、C++/DAG/向量数据库/S2、GPU/DDP、训练内自动导出或真实数据效果） | [10-retrieval.md](../contracts/10-retrieval.md)、[01-config.md](../contracts/01-config.md)、[08-export.md](../contracts/08-export.md)、[09-tools-cli.md](../contracts/09-tools-cli.md)、[05-training.md](../contracts/05-training.md)、[16-retrieval.md](../guides/16-retrieval.md) |
| [ADR-0021](0021-model-package-runtime.md) | S2 模型包 v1 与独立 Python ORT 运行端（含 OpenCV headless 选型偏差） | 生效（2026-12-31 负责人按仓外 `S2-CONTRACT-REVIEW.md` v2 确认四项；切片 1（分类/检索）已实现并交付执行者自测证据、切片 1 补充审查 task-61 PASS（仅切片 1，不替代最终验收）；切片 2（检测/分割/多任务）实现与执行者自测已交付（运行端 **351 passed**（task-68 后；历史 task-55 330、task-66 343）；构包器 **192 passed**（task-67 后；历史 task-64 142）+ 主打包 **7 passed**，构包链测试用 stub verify），task-65 提前审查 **NEEDS_CHANGES**（1 P1 + 3 P3）→ task-66/67/68 修复 → task-69 差异复审 **PASS（仅 task-66/67 范围）**，P3-3 由 task-70 修复；独立 PT 参考 task-63 已完成校验；真实五类干净环境 task-59 已完成；task-60 与 task-70 文档收尾完成；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）、不表示完整 AC-07/S2**；不启动 S3/S4） | [11-model-package-runtime.md](../contracts/11-model-package-runtime.md)、[13-export-deployment.md](../guides/13-export-deployment.md)、[status](../todo/status.md)、[unimplemented](../todo/unimplemented.md)、[roadmap](../todo/roadmap.md)、`LIM-004`/`LIM-012`/`LIM-023`/`LIM-024`、`RM-v2.2-01`、[ADR-0008](0008-export-system-and-return-types.md)、[ADR-0016](0016-next-stage-boundaries.md)、[ADR-0020](0020-s1r-retrieval.md) |

> 2026-12-28 负责人授权登记：[ADR-0016](0016-next-stage-boundaries.md) **生效**，记录[下一阶段实施交接](../architecture/05-next-stage.md)的目标边界；仅确认目标边界，S0 的测试模型退出/默认配置切换已按批准实施并通过独立验收（2026-12-28，证据包相对标识 `delivery-evidence/S0/review-BC/S0-BC-r3-final-review.md`），不扩大为 S1 API/DVX 规格审批，旧 DVX 当前支持、训练核心与发布计划不变；具体变更仍需另行评审/批准，不替代现行契约。
>
> 2026-12-28 负责人另行批准 S1-M 公共方案：[ADR-0017](0017-s1m-model-spec-composition.md) **生效**，仅覆盖 S1-M 试验性规格/受控组合/固定链与共享双塔；S1-D/T/R、完整 AC、训练核心与发布不在其中，S1-M 获批范围的实现与证据已通过 task-8 独立审查（2026-12-28 最终 PASS，证据包相对标识 `delivery-evidence/S1/M/review/S1-M-r5-final-review.md`）。
>
> 2026-12-29 S1-D 切换登记：[ADR-0018](0018-single-dvx-v2-switch.md) **生效**——DVX 只保留 `version: 2` 读取，v1 spec/reader/下标 `SplitResult` 原地拒读并退出；阶段 B 实现、测试迁移与文档/CLI 已切换；S1-D 获批 A 范围（AC-03 身份/划分/三路子集与 AC-08 例外）已独立通过（task-16/r7，证据包 `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md`）；不扩大为完整 AC-03/AC-08、S1-T/R、真实数据 baseline 或发布审批。
>
> 2026-12-29 S1-T 公共方案登记：[ADR-0019](0019-s1t-explicit-task-extensions.md) **生效**（负责人批准 S1-T 公共方案；S1-T / AC-01 已批准范围已通过 task-22 最终独立审查（r2，证据包 `delivery-evidence/S1/T/review/S1-T-r2-task23-final-review.md`；r1 两项 P2 关闭））——仅覆盖显式插件授权、共享装配、扩展策略、`extensions.json` 来源/恢复与安全权重复评；不表示完整 AC、S1-R、真实数据/工业效果、扩展 DDP/infer/export 执行或发布已通过。
>
> 2026-12-29 S1-R 公共方案登记：[ADR-0020](0020-s1r-retrieval.md) **生效**（负责人批准 S1-R 公共方案；R1、R2 已按获批范围独立通过（task-29 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`））；覆盖内置受信 retrieval 任务、向量模型、评价/校准、精确索引、受信内置向量导出及 R2 采样/度量/联合目标；仅 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04 获批范围，不表示完整 AC-07、C++/DAG/向量数据库/S2、GPU/DDP、训练内自动导出或真实数据效果。
>
> **2026-12-31 S2 公共方案登记（2027-01-01 更新）**：[ADR-0021](0021-model-package-runtime.md) **生效**（负责人按仓外 `S2-CONTRACT-REVIEW.md` v2 确认四项）——覆盖独立本地 `dvx-runtime` wheel、只读目录模型包 v1、独立结果 schema v1、五类代表路线与图外解码、构包器与权重信任、干净环境/哈希锁与 OpenCV headless 选型偏差、许可与固定 seed 新权重边界；切片 1（分类/检索）已实现并交付执行者自测证据、切片 1 补充审查 task-61 已完成 PASS（仅切片 1，4 项 P2 与 6 项 P3 关闭、2 条 P3 建议）；切片 2（检测/分割/多任务）实现与执行者自测已交付（运行端 **351 passed**（task-68 后；历史 task-55 330、task-66 343）；构包器 **192 passed**（task-67 后；历史 task-64 142）+ 主打包 **7 passed**，构包链测试用 stub verify），task-65 提前审查 **NEEDS_CHANGES**（1 P1 + 3 P3）→ task-66/67/68 修复 → task-69 差异复审 **PASS（仅 task-66/67 修复范围）**，P3-3 由 task-70 修复；独立 PT 参考 task-63 已完成校验（校验 passed、11 边界用例 passed；旧 PT 一处 FP32 同分顺序差异按契约记录）；真实五类干净环境 task-59 已完成并留证（未验证项见报告）；task-60 与 task-70 文档/清单/门禁收尾完成（执行者）；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告）**；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）；**不表示完整 AC-07/S2、Windows/C++/GPU/TensorRT 或发布通过**。
>
> **2026-12-29 v2.0.3 本地发布**：ADR-0015/0017/0018/0019/0020 所记录的已批准实现（原 v2.1 P2 18 条与 S1-M/D/T/R）已提前随 v2.0.3 本地发布（2026-12-29；annotated tag `v2.0.3`；未 push、未上传 PyPI/GitHub）；原 v2.1 规划的真实数据治理与评估方法学仍暂缓、未完成。各条历史审批记录保留。
>
> **2027-01-01 v2.1.0 本地发布**：ADR-0021 所记录的 S2 模型包 v1 与独立 Python ORT 运行端（五类代表任务）已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）；不表示完整 AC-07 或可发布；原 v2.1 规划的真实数据治理与评估方法学仍暂缓、未完成，不满足完整 v2.1 发布门禁；S3/S4 未启动。
>
> 回填原则：只写「现在仍生效」的决策；历史缺陷过程（D1-D20、N-1..N-14）不入 ADR，
> 原文在 `docs/archive/v1.1-plan.md`（P4 迁移前为 `docs/history/v1.1_plan.md`），
> ADR-0009 只提炼结论与影响。
>
> 编号宪法：ADR 标题与编号由 `docs/archive/p2-ids-and-findings.md` §2 冻结，P2 起不再改动；
> 新增 ADR 只追加编号（当前最大 +1），不复用旧号。

## 4. 新增 ADR 流程

1. 从 `_templates/adr.md` 复制，编号取当前最大 +1（参见 [ADR-0001](0001-docs-system.md)
   的写法与元信息）。
2. 写上下文与备选方案；给出后果（含负面后果，必须诚实）。
3. 若决策改变行为：同步 `CHANGELOG.md`、对应 `contracts/`、`docs/domain/`、`docs/todo/`。
4. 在 `docs/README.md` 索引与本页第 3 节登记。
5. 在本页把该 ADR 状态登记为 `生效`（由维护者确认；agent 只能起草 `草稿`）。

## 5. 与 CHANGELOG / contracts 的关系

- `CHANGELOG.md` = 发生了什么（时间线，按版本）。
- ADR = 为什么这样定（决策，按编号）。
- `contracts/` = 现在必须遵守什么（当前行为）。
- 三者互相链接，但**不重复内容**：ADR 链接 CHANGELOG 条目与契约 ID，不抄表格。
