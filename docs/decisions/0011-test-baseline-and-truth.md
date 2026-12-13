# ADR-0011: 测试基线、文档真相与归档策略

> 状态: 生效
> 受众: maintainer
> 更新触发: 修改测试基线口径、CI 门禁矩阵/阈值、数字唯一来源、归档规则或 `tools/check_docs.py` 检查项时（改 `docs/todo/status.md` 的规则、`docs/archive/README.md` 或 CI 工作流必须同步本 ADR）
> 相关: [docs/todo/status.md](../todo/status.md)、[docs/archive/README.md](../archive/README.md)、[tools/check_docs.py](../../tools/check_docs.py)、[.github/workflows/ci.yml](../../.github/workflows/ci.yml)、BUG-054、ADR-0001、ADR-0003

## 1. 上下文

重构前，「测试结果与项目状态」没有单一权威来源：README、CHANGELOG、CodePlan、
旧 `docs/*.md` 各自手写测试数与覆盖率，数字随时间漂移且无法判断哪个是「当前实测」。
更根本的问题是**验证能力与文档宣称不匹配**：

- CI 安装的是 **CPU-only torch**，CUDA/DDP/AMP/真实数据路径在 CI 中被 skip 或根本不执行；
  一批只在 GPU/多卡暴露的缺陷（v1.1.1 的 N 系列）CI 从未发现（`docs/history/v1.1_plan.md` 7.10）。
- 开发机基线（GPU、多卡可见）与 CPU CI 基线必然不同，「一遍测试全绿」在不同环境含义不同。
- 覆盖率门槛只写在 CI 命令行，`pyproject.toml` 没有 `fail_under`；本地跑测试没有覆盖率约束。
- 分层门禁只覆盖能映射到 `layers.yaml` 的模块（见 ADR-0003），约四成文件不受机器约束。
- 历史文档在 v2.0.1 归档到 `docs/history/`，但没有「只读、非当前依据」的统一规则，
  部分历史契约甚至标着「状态：生效」（ADR-0001 上下文第 6 条）。

用户与 agent 需要同时知道三件事：**哪个数字可信**、**哪些结论在什么环境成立**、
**历史文档能不能引用**。这三件事必须由同一条策略回答。

## 2. 决策

**测试基线以 CI 产物或本机真实运行输出为准，且只写在 `docs/todo/status.md`；
文档真相按七层优先级裁决；归档只读；由 `tools/check_docs.py` 把链接/索引/元信息/数字规则变成门禁。**

1. **数字唯一来源**：版本、测试数、覆盖率、文件数、组件数、性能值等**项目状态数字**
   只允许出现在 [docs/todo/status.md](../todo/status.md)；其它文档只链接、不复制
   （[docs/README.md](../README.md) §3.3）。同一数字在不同轮次实测值不同时，
   status.md 必须标注「实测 / 文档声称 / 静态推算」。
2. **基线口径**：测试状态以 CI 运行结果或本机真实运行输出为准，禁止手写记忆中的数字；
   引用 GPU 开发机基线时必须标注环境（GPU/多卡可见），不得冒充 CPU CI 结果。
   CI 与开发机基线不同属预期，不是「哪个错了」。
3. **文档真相优先级**（与 ADR-0001 一致）：代码 + 测试 > `contracts/` + `domain/` >
   `architecture/` > `decisions/` > `guides/` > `todo/` > `archive/`。
   文档与代码冲突时以代码为准开 `BUG-xxx`，修文档或经 ADR 修代码，不允许两边各说一套。
4. **归档只读**：历史快照进 `docs/archive/`，只做链接修正与目录搬迁，不改正文、不重写结论；
   当前文档引用 archive 必须标「历史快照」；迁移表登记旧→新路径
   （[docs/archive/README.md](../archive/README.md)）。
5. **检查工具（P6 目标）**：`tools/check_docs.py` 检查相对链接与路径存在、索引完整性、
   元信息头四行、稳定 ID 唯一性与引用锚点、archive 隔离、`status.md` 版本与
   `dvisionix/__init__.py` 一致、`AGENTS.md` 行数上限；P6 接入 CI quality job。
   在它交付前，PR 清单人工保证（AGENTS.md §6）。
6. **门禁现状如实记录**：覆盖率门槛只在 CI 命令行（`--cov-fail-under`）；mypy 与
   pip-audit 为信息性；分层检查靠 `tests/test_architecture` 在 pytest 内兜底。
   这些「弱门禁」必须写入 status.md 的门禁状态，不能包装成强保证。
7. **停机边界**：测试基线下降、无法在本机复现的失败（缺 GPU/缺数据）改变验证策略，
   属 AGENTS.md §5 高风险停手条件，必须由人决策。

## 3. 备选方案与取舍

| 方案 | 优点 | 缺点 | 为什么没选 |
|---|---|---|---|
| A（采纳）CI/生成物为准 + 数字单源 + 归档只读 + 文档门禁 | 数字可追溯、环境差异显式、历史可审计 | 依赖纪律；check_docs 未交付前只能人工 | — |
| B 继续在每篇文档手写数字 | 读者就地可见、不跳转 | 漂移已实际发生（P1 盘点多处口径不一）；无法验证 | 漂移是病根，不是偶然 |
| C 只信 CI、不记录开发机实测 | 口径最单一 | 开发机是 GPU/DDP 唯一验证环境；抹掉会丢失关键证据 | 需要区分而不是抹掉环境 |
| D 不做 archive，旧文档直接删除 | 仓库干净、无历史包袱 | 丢失「为什么这样定」与审计线索；迁移不可追溯 | 违反可追溯原则 |
| E 用严格门禁一步到位（覆盖率/GPU/文档全阻断） | 质量上限最高 | CPU runner 无 GPU；立刻变红会让门禁失去意义 | 门禁要能长期稳定运行，只能渐进 |

## 4. 后果

- **正面**：
  - 数字有唯一权威位置，读者与 agent 不必猜「哪个数字是真的」，漂移从结构上被抑制。
  - 环境差异显式化：CI 基线、开发机基线、静态推算分开记录，避免「CI 全绿 = 全环境可用」。
  - 历史文档有明确地位（只读快照），当前文档不再被历史口径污染。
  - 文档门禁把「链接/索引/元信息/ID/版本一致」变成可执行检查，减少人工评审负担。
- **负面**（必须承认的边界）：
  - **CI 为 CPU-only 时 GPU/DDP/AMP 零覆盖**：CUDA、多卡与部分 AMP 路径在 CI 被 skip，
    相关缺陷（如 v1.1.1 的 N 系列）只能靠开发机实测发现；「CI 全绿」不等于这些路径可用。
  - **覆盖率门槛只在命令行**：`pyproject.toml` 没有 `fail_under`，本地或其它 CI 跑测试
    不受覆盖率约束；门禁强度依赖调用方式。
  - **分层门禁弱**：约四成模块不在清单映射内（ADR-0003），跨层依赖仍无机器约束。
  - **文档声称的 GPU 开发机基线不可由 CPU CI 复现**：这是环境事实而非错误，但会让
    「测试全绿」的表述在不同人眼里含义不同；必须始终带环境引用。
  - **check_docs 未交付前无机器保证**：索引完整性、链接有效性、元信息四行在 P6 前仍靠人工，
    这段时间内的文档质量取决于执行者纪律。
  - **归档只读与修链接存在张力**：迁移期旧路径可能失效，P4 必须统一重定向并由 P6 复查。
- **风险**：
  - 数字再次漂移：有人图方便在 README/指南里复制数字，绕过 status.md。
  - 「CI 全绿」被误读为质量保证，掩盖 GPU/DDP 路径的零覆盖。
  - check_docs 延迟交付会让「索引/链接」承诺长期停留在人工层面；
    归档迁移不彻底会产生死链。

## 5. 验证与回滚

- 验证方式：
  - 每次发布/每批修复后更新 [docs/todo/status.md](../todo/status.md)，并标注来源与复现命令；
  - P6：`python tools/check_docs.py` 检查链接、索引、元信息、ID、archive 隔离与版本一致性，
    接入 CI quality job；
  - 归档完整性以 `docs/archive/README.md` 迁移表逐条核对，P4 完成后跑一次全库链接检查。
- 回滚条件与方式：
  - 策略回滚 = 回到「文档手写数字、无归档门禁」，会重新引入漂移与历史污染，
    需要新 ADR 说明理由；不建议。
  - `check_docs.py` 若误报过多，回滚方式是**收窄规则或加白名单**（同步本 ADR 检查项清单），
    而不是删除检查；删除必须另开 ADR 并说明替代门禁。
  - 单篇文档数字错误按「开 `BUG-xxx` 修文档」处理，不触发策略回滚。

## 6. 关联

- 唯一数字来源：[docs/todo/status.md](../todo/status.md)（版本/环境/基线/门禁状态）。
- 文档真相与索引：[docs/README.md](../README.md)（§0 优先级、§3.3 数字规则）。
- 归档：[docs/archive/README.md](../archive/README.md)（归档规则 + 迁移表）。
- 检查工具：[tools/check_docs.py](../../tools/check_docs.py)（P6 交付，`docs/README.md` §5
  列出检查项）、[.github/workflows/ci.yml](../../.github/workflows/ci.yml)。
- 相关决策：ADR-0001（文档体系与真相优先级）、ADR-0003（分层门禁的覆盖边界）、
  ADR-0009（历史语义变更与可比性）、ADR-0010（打包/发布门禁的现状缺口）。
- 缺陷/限制：BUG-054（文档与实现口径冲突，含 rank≠0 的 `val_*`、配置键无效、N 计数不一致）；
  GPU/DDP 零覆盖与「文档声称基线不可复现」记入 status.md 与 `docs/todo/unimplemented.md`。
