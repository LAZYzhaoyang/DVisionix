# 决策记录（ADR）

> 状态: 草稿（P0 骨架；P2 回填 0001–0011）
> 受众: 维护者
> 更新触发: 新增决策时；决策状态变化时（accepted → superseded）
> 相关: `docs/architecture/`、`docs/domain/`、`CHANGELOG.md`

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
- 状态：`proposed` → `accepted` → `superseded by ADR-xxxx` / `rejected`。
- **只增不改**：已 accepted 的 ADR 不修改正文；需要改就用新 ADR 取代，并在旧文顶部标注 `superseded`。
- 模板：`docs/_templates/adr.md`。

## 3. 索引

| 编号 | 标题 | 状态 | 关联 |
|---|---|---|---|
| ADR-0001 | 文档体系重构（分层/真相优先级/稳定 ID） | 待写(P2) | `docs/README.md` |
| ADR-0002 | 配置驱动 + 注册表 + 惰性导入 | 待写(P2) | `contracts/01-config.md`、`02-registry.md` |
| ADR-0003 | 分层规则 R1-R7 与 AST 检查器 | 待写(P2) | `domain/model-dev-rules.md`、`architecture/layers.yaml` |
| ADR-0004 | DVX 标准数据集与非破坏切分 | 待写(P2) | `contracts/03-data.md` |
| ADR-0005 | Task/Trainer 解耦与三级契约 | 待写(P2) | `contracts/05-training.md` |
| ADR-0006 | 路由式多任务分类 | 待写(P2) | `guides/10-task-classification-multitask.md` |
| ADR-0007 | 推理 PreprocessSpec/Results 协议 | 待写(P2) | `contracts/07-inference.md` |
| ADR-0008 | 导出体系与 v2.0.0 返回类型变更 | 待写(P2) | `contracts/08-export.md`、`CHANGELOG.md` |
| ADR-0009 | v1.1/v1.1.1 语义修复与历史可比性 | 待写(P2) | `CHANGELOG.md`、`todo/bugs.md` |
| ADR-0010 | 版本单一来源、打包与发布门禁 | 待写(P2) | `todo/status.md`、`pyproject.toml` |
| ADR-0011 | 测试基线以 CI/生成物为准、文档真相优先级、归档策略 | 待写(P2) | `docs/README.md`、`todo/status.md`、`archive/` |

> 回填原则：只写「现在仍生效」的决策；历史缺陷过程（D1-D20、N-1..N-14）不入 ADR，原文在 `docs/archive/v1.1-plan.md`，ADR-0009 只提炼结论与影响。

## 4. 新增 ADR 流程

1. 从 `_templates/adr.md` 复制，编号取当前最大 +1。
2. 写上下文与备选方案；给出后果（含负面后果，必须诚实）。
3. 若决策改变行为：同步 `CHANGELOG.md`、对应 `contracts/`、`docs/domain/`、`docs/todo/`。
4. 在 `docs/README.md` 索引与本页第 3 节登记。
5. 由维护者（人）确认 `accepted`；agent 只能起草 `proposed`。

## 5. 与 CHANGELOG / contracts 的关系

- `CHANGELOG.md` = 发生了什么（时间线，按版本）。
- ADR = 为什么这样定（决策，按编号）。
- `contracts/` = 现在必须遵守什么（当前行为）。
- 三者互相链接，但**不重复内容**：ADR 链接 CHANGELOG 条目与契约 ID，不抄表格。
