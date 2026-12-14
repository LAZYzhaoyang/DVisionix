# ADR-0014: 发布门禁（测试 / tag-版本一致性 / sdist 内容契约 / 发行物版本）

> 状态: 生效（accepted；v2.0.2 发布准备，补 ADR-0010 的发布门禁缺口）
> 受众: maintainer / agent
> 更新触发: 修改 `.github/workflows/release.yml` 的 verify/build 结构、tag-版本校验规则、sdist 内容策略（`MANIFEST.in`）或发行物版本校验时；须同步本 ADR、`docs/architecture/04-quality-gates.md`、`docs/todo/tech-debt.md`（`TD-028`）与 `docs/todo/status.md`
> 相关: [.github/workflows/release.yml](../../.github/workflows/release.yml)、[MANIFEST.in](../../MANIFEST.in)、[tests/test_packaging.py](../../tests/test_packaging.py)、[pyproject.toml](../../pyproject.toml)、[CHANGELOG.md](../../CHANGELOG.md)、[ADR-0010](0010-version-packaging-release.md)、[ADR-0011](0011-test-baseline-and-truth.md)、[tech-debt.md](../todo/tech-debt.md)（`TD-028`）、[status.md](../todo/status.md)

## 1. 上下文

> 日期：2026-12-14 ｜ 决策者：维护者（v2.0.2 发布准备）

`TD-028` 记录了发布/打包门禁的四个缺口，其中前三个在 v2.0.2 发布准备时仍然成立：

1. **发布无测试步骤**：`.github/workflows/release.yml` 由 tag 直接触发 `build` →
   `publish-*`，`verify` 类测试完全不参与，发布 job 与 CI 的 `quality`/`test`/`install`
   job 之间没有 `needs` 关系；未测试代码可被直接发布。
2. **无 tag-版本一致性校验**：tag 名（如 `v2.0.2`）与唯一版本源
   `dvisionix.__version__` 是否一致没有机器断言，写错 tag 仍会发布。
3. **sdist 内容未校验**：发布只断言 wheel 载荷；实测 `python -m build` 的 sdist 会带入
   顶层 `tests/test*.py`（ADR-0010 §4 已如实记录该边界），且不包含 `CHANGELOG.md` 与
   官方 `configs/`，源码包受众看到的产物并非设计意图。
4. **ruff 版本双源**（CI pin 与 dev extras 下限）与本 ADR 无关，保留在 `TD-028`
   作为剩余项（本 ADR 只处理发布门禁工程部分）。

v2.0.2 是**正确性收口版本**：P0 10 条 + P1 27 条修复都改变了 loss/骨干/数据/产物语义，
发布前必须有「测试通过 + 版本一致 + 发行物内容正确」三类机器证据，否则 CHANGELOG 承诺
的修复范围无法与发布物对应。决策同时受 `ADR-0010`（版本/打包/发布约定）与
`ADR-0011`（基线以 CI/生成物为准）约束。

## 2. 决策

**发布路径不重构，只在既有的 `build → publish-*` 前面加一道 `verify` 门禁，并把
「发行物版本 / sdist 内容」变成 `build` job 内的可执行断言。**

1. **新增 `verify` job，`build` 加 `needs: verify`**：checkout + setup-python 3.12 →
   tag-版本一致性检查（见 2）→ 安装 CPU torch/torchvision 与 `pip install -e ".[full,dev]"`
   → `pytest tests -q -m "not slow"`（发布前测试门禁）。测试失败时 `build` 及
   `publish-testpypi` / `publish-pypi` 都不会开始。
2. **tag-版本一致性**：仅当 `GITHUB_REF_TYPE == "tag"` 时断言
   `GITHUB_REF_NAME.lstrip("v") == dvisionix.__version__`，不一致以 `::error::` 失败；
   `workflow_dispatch`（手动发布到 TestPyPI/PyPI）跳过该断言并打印说明。手动路径的版本
   一致性由 2.4 的「发行物版本 == 源码版本」兜底，tag 名本身无法在手动触发时校验。
3. **sdist 内容契约**：新增 `MANIFEST.in`，显式定义源码包内容——`prune tests` /
   `prune docs` / `prune .github` / `prune tools`；`include LICENSE README.md CHANGELOG.md`；
   `recursive-include configs *.yaml *.md`。即：sdist 不含测试/文档/CI/工具，但包含元数据、
   许可证、变更日志与官方配置（对源码包使用者有价值）。`build` job 按同一口径断言
   sdist 的实际 tar 内容；`tests/test_packaging.py` 增加对应的 pytest 契约用例。
4. **发行物版本校验**：`build` job 在构建后断言 wheel 文件名、wheel 内
   `.dist-info/METADATA` 的 `Version:`、sdist 文件名均等于 `dvisionix.__version__`；
   tag 触发时与 2 组合即「tag == 源码版本 == 发行物版本」。
5. **本地可复现**：sdist 契约用 `python -m build --sdist --no-isolation`（离线，不联网
   解析构建依赖），`dev` extras 增加 `build` / `setuptools` / `wheel` 以保证 CI test job
   与本地能跑同一断言，且现有 wheel 契约的 `--no-build-isolation` 也不再依赖宿主环境。
6. **不动的部分**：`publish-testpypi` / `publish-pypi` 的 Trusted Publishing 结构与
   `testpypi` / `pypi` environment 保持不变；发布仍只由 tag 或手动触发。

落地提交：`ci(release): …`（release.yml / MANIFEST.in / tests/test_packaging.py /
pyproject.toml 的 dev extras）；本 ADR 与版本号、CHANGELOG 发布段随发布提交落地。

## 3. 备选方案与取舍

| 方案 | 优点 | 缺点 | 为什么没选 |
|---|---|---|---|
| A（采纳）release 内新增 `verify` job + `build needs verify` + 产物断言 | 门禁与发布物强绑定、无需人工记忆；结构改动小；失败即可见 | 发布耗时增加（装依赖 + 快测）；仍为 CPU-only | — |
| B 只保留人工发布清单（发布前手动跑 pytest） | 零 CI 成本 | 依赖人；历史上正是「人工检查」导致 `TD-028` 缺口；无法审计 | 发布是最需要机器证据的环节 |
| C 在 release 中复用 `ci.yml`（`workflow_run` 或 reusable workflow） | 不重复定义测试矩阵 | 跨 workflow 依赖脆弱（`workflow_run` 不能阻止发布；reusable 需重构 ci.yml 与全部 job 依赖）；发布与 CI 触发场景不同 | 复杂度高于收益，当前只需一道发布前快测 |
| D release 跑全量测试（含 `slow` E2E） | 覆盖最完整 | slow E2E 在 CPU runner 上显著拉长发布时长，且官方配置 E2E 已在 CI 全量 job 覆盖；发布要的是「可发布」证据，不是重复全量 CI | 采用 `-m "not slow"`，slow/E2E 由 CI 与本地全量承担，发行物另由 build 载荷校验兜底 |
| E 保留 tests 在 sdist（改为断言「tests 存在且完整」） | 改动最小；想读测试的源码包用户可直接读 | 与 wheel 载荷策略不一致（wheel 排除 tests）；sdist 受众不需要完整测试树；ADR-0010 已把该现象记为缺陷 | 采用 `MANIFEST.in` 显式排除，理由记录在 `MANIFEST.in` 注释 |
| F 拆分独立 packaging workflow | 职责单一 | 与发布 job 的 `needs` 链路断开，无法阻止发布 | 无法达到「测试不过禁止发布」的目标 |

## 4. 后果

- **正面**：
  - 「测试不通过 / tag 与版本不一致 / 发行物版本不一致 / sdist 内容越界」四类问题在发布
    链路上变成硬失败，`TD-028` 前三个缺口有机器证据。
  - sdist 内容由 `MANIFEST.in` 单点定义，CI `build` 与 `tests/test_packaging.py` 同口径
    校验，源码包不再混入 tests 且包含 CHANGELOG/configs。
  - 打包契约测试可在离线环境复现（`--no-isolation` + `dev` extras），不再隐含依赖宿主
    工具链。
- **负面**（必须承认的边界）：
  - 发布链路变长：每次发布多一次「装 CPU torch + full/dev 依赖 + 快测」的 job。
  - 发布门禁仍是 **CPU-only**：GPU/NCCL/AMP 专属路径不在发布门禁内（`TD-023`），那些
    结论只能来自真机验证记录（见 `status.md`）。
  - 发布门禁取 `-m "not slow"`，slow E2E 与打包契约用例（`slow`）不在 release 的
    `verify` 中执行：前者由 CI 全量 job 覆盖，后者由 `build` job 的 shell 断言等价覆盖。
  - `workflow_dispatch` 无 tag，tag-版本一致性校验只能跳过；手动发布仍需人选对
    `target` 与版本。
  - `dev` extras 增加 `build`/`setuptools`/`wheel` 三个工具依赖（测试用，不进 wheel
    运行时依赖）。
- **风险**：
  - **本工作流未在 GitHub Actions 实跑**：本地只验证了 YAML 可解析、脚本逻辑（tag 匹配/
    不匹配/手动跳过、发行物版本、sdist/wheel 载荷）在模拟环境中通过；首次真实发布时
    仍需观察一次。
  - **PyPI/TestPyPI environment 需人工登记**：Trusted Publishing 的两个 environment 与
    PyPI 项目侧配置无法在仓库内验证，未登记时发布 job 必然失败。
  - **TestPyPI 链路未实跑**：本轮只做本地发布准备（不 push/tag/发布），TestPyPI 的
    上传→安装闭环没有证据。
  - **`MANIFEST.in` 与 `pyproject.toml` 双处维护**：sdist（MANIFEST）与 wheel
    （packages/package-data）是两套规则，新增需分发的顶层资产时必须同步判断。
  - **剩余 `TD-028` 项**：ruff 版本 CI pin 与 dev extras 下限的双源未在本 ADR 处理。

## 5. 验证与回滚

- 验证方式（本地，v2.0.2 发布准备实测）：
  - `python -c "import yaml; yaml.safe_load(open('.github/workflows/release.yml'))"`：YAML 可解析。
  - 从 release.yml 抽取各 Python 校验脚本并模拟执行：tag 匹配 → 通过；tag 不匹配 →
    失败并输出 `::error::`；无 tag → 打印跳过说明；发行物版本 / sdist 内容 / wheel 载荷
    断言在本地构建的 dist 上通过。
  - `python -m pytest tests/test_packaging.py -q`（含新增 sdist 内容与版本契约用例）。
  - 本地构建 `python -m build --sdist --wheel`，检查 sdist 含
    `pyproject.toml`/`README.md`/`LICENSE`/`CHANGELOG.md`/`configs/**`，不含
    `tests/docs/.github/tools`；wheel METADATA `Version` 与 `dvisionix.__version__` 一致。
- 回滚条件与方式：
  - 若 `verify` job 因 CI 环境问题长期不可用：临时回滚 = 删除 `build.needs: verify` 与
    `verify` job（发布恢复到 v2.0.1 行为），必须在发布记录中标注该例外并新开 `TD`/ADR；
    不得静默删除断言。
  - 若 `MANIFEST.in` 导致 sdist 缺文件：回滚 = 恢复 sdist 默认行为并同步删除
    `tests/test_packaging.py` 的 sdist 契约与 `build` job 的 sdist 断言（避免门禁与事实
    不一致），再按本 ADR 的备选方案 E 重新决策。
  - 版本号错误按补丁版本修正并重新发布，不修改已发布产物（与 ADR-0010 §5 一致）。

## 6. 关联

- 工作流 / 配置：[.github/workflows/release.yml](../../.github/workflows/release.yml)、
  [MANIFEST.in](../../MANIFEST.in)、[pyproject.toml](../../pyproject.toml)（`dev` extras）、
  [tests/test_packaging.py](../../tests/test_packaging.py)。
- 变更记录：[CHANGELOG.md](../../CHANGELOG.md)（2.0.2 的「发布门禁」小节）。
- 规则 / 基线：`ADR-0010`（版本单一来源、打包与发布）、`ADR-0011`（基线以 CI/生成物为准）、
  `docs/domain/testing-rules.md`（测试纪律）、`docs/architecture/04-quality-gates.md`（门禁全图）。
- 待办：[tech-debt.md](../todo/tech-debt.md)（`TD-028` 缩窄后保留：ruff 版本双源）、
  [status.md](../todo/status.md)（发布门禁状态与本地验证数字）、
  [roadmap.md](../todo/roadmap.md)（`RM-v2.0.2-06` 验收）。
- 后续：首次真实 tag 发布后回填「GitHub Actions 实跑结果」与 TestPyPI 验证结论；若启用
  GPU 发布门禁，另立 ADR 并更新 `TD-023`。
