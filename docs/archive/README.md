# 归档文档（docs/archive/）

> 状态: 生效（P4a 迁移完成；链接修复与 CodePlan 根文件删除在 P5）
> 受众: 维护者 / agent（仅历史查证）
> 更新触发: 仅当新增归档批次时（新增文件 + 更新本页迁移表）
> 相关: `docs/decisions/0011-test-baseline-and-truth.md`（待写）、[docs/README.md](../README.md)

## 1. 归档规则（只读）

1. **归档 = 历史快照**：内容与当时版本绑定；不改正文、不重写结论，只允许修正失效链接的目标路径。
2. 当前文档**不得**把 archive 作为权威依据；引用时必须标注「历史快照」。行为真相以代码 + 测试 + `docs/contracts/` 为准。
3. 每个归档文件必须登记到本页第 2 节迁移表。
4. 命名：`<版本或主题>-<原名>.md`；v2 实现契约集中在 `v2-contracts/`。
5. 本目录文件不参与 `tools/check_docs.py` 的「当前依据」检查，但相对链接仍需有效。

## 2. 迁移表（旧路径 → 新路径）

> 状态：`已迁移` = 文件已移动/已生成；`待迁移` = P4 执行；`已归档` = 内容保留为快照。原路径将在迁移后删除。

| # | 旧路径 | 新路径 | 说明 | 状态 |
|---|---|---|---|---|
| 1 | `README.md`（根） | `README.md`（保留并重写门面） | 人类门面，不属于归档 | 保留 |
| 2 | `CHANGELOG.md`（根） | `CHANGELOG.md`（保留） | 时间线变更记录；只修失效链接 | 保留 |
| 3 | `CodePlan.md`（根） | `docs/archive/legacy-codeplan.md` + 拆分到 docs/ | 唯一规划文档解散；内容去向见下行拆分表 | 已归档并删除根文件(P5) |
| 4 | `docs/README.md` | 本文件所在目录的上一级 `docs/README.md`（重写为索引） | 旧索引被新索引取代 | 已重写(P0) |
| 5 | `docs/quick_start.md` | `docs/guides/01-installation.md` + `docs/guides/02-quickstart.md` | 拆分为安装与快速上手 | 待迁移(P3) |
| 6 | `docs/config_system.md` | `docs/guides/03-configuration.md` + `contracts/01-config.md` + `domain/config-semantics.md` | 用户用法/契约/语义三分 | 待迁移(P2/P3) |
| 7 | `docs/data.md` | `docs/guides/04-datasets.md` + `contracts/03-data.md` + `domain/data-semantics.md` | 同上三分 | 待迁移(P2/P3) |
| 8 | `docs/dataset_spec.md` | `docs/guides/04-datasets.md` + `contracts/03-data.md` + `guides/15-troubleshooting.md` + `domain/data-semantics.md` | schema 字段表进契约；常见错误进排障 | 待迁移(P2/P3) |
| 9 | `docs/training_contracts.md` | `docs/guides/05-training.md` + `guides/07-custom-tasks.md` + `contracts/05-training.md` + `domain/training-semantics.md` | 用法/契约/语义三分 | 待迁移(P2/P3) |
| 10 | `docs/multi_task.md` | `docs/guides/10-task-classification-multitask.md` + `contracts/04-models.md`（MultiTask 部分）+ `domain/artifact-contract.md` | 指标前缀进产物契约 | 待迁移(P2/P3) |
| 11 | `docs/detection.md` | `docs/guides/08-task-detection.md` + `contracts/04-models.md`（decode 契约）+ `domain/coordinates-and-masks.md` | — | 待迁移(P2/P3) |
| 12 | `docs/segmentation.md` | `docs/guides/09-task-segmentation.md` | 简短，整体并入 | 待迁移(P3) |
| 13 | `docs/metrics.md` | `docs/guides/14-metrics-and-logging.md` + `contracts/06-metrics.md` | — | 待迁移(P2/P3) |
| 14 | `docs/logging.md` | `docs/guides/14-metrics-and-logging.md` + `domain/artifact-contract.md` | — | 待迁移(P2/P3) |
| 15 | `docs/backbones.md` | `docs/guides/11-model-zoo.md` | 与头/检测器清单合并 | 待迁移(P3) |
| 16 | `docs/custom_models.md` | `docs/guides/06-custom-components.md` + `contracts/04-models.md`（能力声明） | — | 待迁移(P2/P3) |
| 17 | `docs/inference.md` | `docs/guides/12-inference.md` + `contracts/07-inference.md` | — | 待迁移(P2/P3) |
| 18 | `docs/model_export.md` | `docs/guides/13-export-deployment.md` + `contracts/08-export.md` | — | 待迁移(P2/P3) |
| 19 | `docs/architecture.md` | `docs/architecture/01-module-map.md` + `04-quality-gates.md` + `domain/model-dev-rules.md` | `layers.yaml` 路径不变 | 待迁移(P2) |
| 20 | `docs/architecture/layers.yaml` | `docs/architecture/layers.yaml`（原地保留） | `check_layering.py` 与测试依赖该路径 | 保留 |
| 21 | `docs/history/README.md` | `docs/archive/README.md`（本文件） | 归档说明重写，旧文件删除 | 已合并删除(P4) |
| 22 | `docs/history/v1.1_changes.md` | `docs/archive/v1.1-changes.md` | 要点摘入 `decisions/0009` 与 `guides/15` | 已迁移(P4) |
| 23 | `docs/history/v1.1_plan.md` | `docs/archive/v1.1-plan.md` | 完成项摘要进 `todo/status.md` | 已迁移(P4) |
| 24 | `docs/history/design/v2_p0_p1_contract.md` | `docs/archive/v2-contracts/v2_p0_p1_contract.md` + `decisions/0003`/`0004` | 归档原文 + 提炼 ADR | 已迁移(P4) |
| 25 | `docs/history/design/v2_p2_contract.md` | `docs/archive/v2-contracts/v2_p2_contract.md` + `decisions/0005` | 同上 | 已迁移(P4) |
| 26 | `docs/history/design/v2_p3_contract.md` | `docs/archive/v2-contracts/v2_p3_contract.md` + `decisions/0006` | 同上 | 已迁移(P4) |
| 27 | `docs/history/design/v2_p4_contract.md` | `docs/archive/v2-contracts/v2_p4_contract.md` + `decisions/0007` | 同上 | 已迁移(P4) |
| 28 | `docs/history/design/v2_p5_contract.md` | `docs/archive/v2-contracts/v2_p5_contract.md` + `decisions/0008` | 同上 | 已迁移(P4) |
| 29 | `docs/_plan/p1-digest.md` | `docs/archive/p1-facts-digest.md` | P1 工作底稿归档（P7 清理临时目录） | 已归档(P7) |
| 30 | `docs/_plan/p2-facts.md` | `docs/archive/p2-ids-and-findings.md` | P2 ID 宪法/审计事实底稿归档 | 已归档(P7) |

### 2.1 CodePlan 拆分表（根级 `CodePlan.md` 内容去向）

| CodePlan 章节 | 去向 |
|---|---|
| 一、项目定位与目标 | `architecture/00-overview.md` |
| 二、项目状态总览 | `todo/status.md`（当前值）+ `archive/legacy-codeplan.md`（快照） |
| 三、已实现功能矩阵 | `architecture/01-module-map.md` + `guides/11-model-zoo.md` + `contracts/_inventory.md` |
| 四、R1-R7 调用规则 | `domain/model-dev-rules.md` + `architecture/04-quality-gates.md` |
| 五、当前计划与完成进度 / 实测数据 | `todo/status.md`（当前基线）+ `archive/legacy-codeplan.md`（历史快照） |
| 六、未来发展规划 | `todo/roadmap.md` |
| 七、v1.1 计划（已归档） | `archive/v1.1-plan.md`（原文）+ `decisions/0009`（语义修复） |
| 八、版本记录 / 行为变更登记 | `decisions/`（每条语义变更一个 ADR）+ `CHANGELOG.md`（时间线）+ `contracts/`（当前行为） |

## 3. P4 执行记录与 P5 待办

1. ✅ `git mv` 迁移 `docs/history/*` → `docs/archive/`（保留 git 历史；`docs/history/` 已删除）。
2. ✅ 每篇归档文件已加统一 banner，并把旧「状态：生效」改为「归档（历史快照）」。
3. ⏳ P5：更新全仓库对旧路径的引用（CHANGELOG、代码/测试注释中的 `docs/history/...` 与 CodePlan 引用）。
4. ⏳ P5：`legacy-codeplan.md` 已生成；根级 `CodePlan.md` 待引用迁移完成后删除。
5. ✅ P6：`tools/check_docs.py` 0 错误；CI 已接入文档检查与 inventory 漂移检查。
