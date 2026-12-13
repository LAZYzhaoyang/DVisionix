# ADR-0010: 版本单一来源、打包与发布门禁

> 状态: 生效
> 受众: maintainer
> 更新触发: 修改版本号来源、打包配置（`pyproject.toml` 的 packages/package-data/dynamic 版本/extras）、依赖声明方式或发布工作流时（改 `pyproject.toml` / `.github/workflows/release.yml` / `tests/test_packaging.py` 必须同步本 ADR 与 `docs/todo/roadmap.md`）
> 相关: [pyproject.toml](../../pyproject.toml)、[tests/test_packaging.py](../../tests/test_packaging.py)、[.github/workflows/release.yml](../../.github/workflows/release.yml)、[docs/todo/status.md](../todo/status.md)、ADR-0008、ADR-0011

## 1. 上下文

v1.0.0 的打包存在四个已核实问题（见 `docs/history/v1.1_plan.md` 7.1.2 的 D14/D15）：

1. **元数据双源且已漂移**：依赖与版本号同时写在 `setup.py` 与 `requirements.txt`
   （`timm` 一处 `>=0.16.0`、一处 `>=0.9.0`；`pillow` 只在单侧声明）；
2. **内置默认配置不进 wheel**：`dvisionix/config/defaults/*.yaml` 没有 `package_data` /
   `MANIFEST.in`，而 `Config.from_default()` 从**安装目录**读取它们，非 editable 安装必然失败；
3. **`tests/` 会被打进 wheel**：`find_packages()` 把 `tests*` 当包；
4. **CI 只做 editable 安装**，上述两个打包缺陷在 CI 中永远不会暴露。

v1.1 阶段 4 的处置是：元数据全部迁到 `pyproject.toml`（删除 `setup.py`）、
依赖拆 extras、版本号从代码取、wheel 载荷与干净安装纳入门禁、新增发布工作流。
v2.0.1 之后，这套配置成为当前的事实标准，本 ADR 把决策与已知边界固定下来。

## 2. 决策

**版本唯一来源是 `dvisionix/__init__.py` 的 `__version__`；元数据唯一来源是
`pyproject.toml`；wheel 载荷契约由测试与发布工作流双重校验。**

1. **版本单一来源**：`__version__` 写在 [dvisionix/\_\_init\_\_.py:26](../../dvisionix/__init__.py#L26)；
   `pyproject.toml` 用 `dynamic = ["version"]` + `[tool.setuptools.dynamic] version =
   { attr = "dvisionix.__version__" }` 读取（[pyproject.toml:102-103](../../pyproject.toml#L102-L103)）。
   **禁止手改 `pyproject.toml` 里的版本**（AGENTS.md §4.4）；运行时以 `dvisionix.__version__` 为准。
2. **依赖单一来源**：[pyproject.toml](../../pyproject.toml) 的 `[project].dependencies` 与
   `[project.optional-dependencies]`；`requirements.txt` 降级为「指向 pyproject 的指针」，
   不声明任何版本（消除 D15 的漂移根因）。extras 拆为 `export` / `models` / `datasets` /
   `coco` / `metrics` / `dev` / `full`，`full` 显式列举而非自引用。
3. **wheel 载荷契约**：只打包 `dvisionix*`；排除 `tests*` / `tools*` / `configs*` / `docs*`
   （[pyproject.toml:94-95](../../pyproject.toml#L94-L95)）；`include-package-data = false`，
   `[tool.setuptools.package-data]` 显式声明 `config/defaults/*.yaml` 入 wheel
   （[pyproject.toml:89-100](../../pyproject.toml#L89-L100)）。
4. **载荷测试**：[tests/test_packaging.py](../../tests/test_packaging.py) 构建 wheel →
   断言内置默认配置存在、`tests/` 条目为零、LICENSE 存在 → 在仓库外干净环境安装并调用
   `Config.from_default()`；CI 的 `install` job 另做一次带真实依赖的干净 venv 安装。
5. **发布流程**：[.github/workflows/release.yml](../../.github/workflows/release.yml)
   由 `v*` tag 或手动触发，依次 build sdist+wheel → 校验 wheel 载荷 → 干净 venv 烟雾测试 →
   记录 sha256 → 经 PyPI Trusted Publishing 发布到 TestPyPI/PyPI；环境名 `testpypi` / `pypi`
   需在 PyPI 端预先登记，仓库内不存 token。
6. **边界**：发布工作流不跑测试、不校验 tag 与 `__version__` 一致（现状，见负面后果）；
   sdist 载荷没有断言；extras 不含全部可选依赖（`onnxscript` / `onnxsim` 需手动安装，
   见 ADR-0008 与 docs 说明）。

## 3. 备选方案与取舍

| 方案 | 优点 | 缺点 | 为什么没选 |
|---|---|---|---|
| A（采纳）pyproject 单源 + 版本从代码读 + 载荷契约 | 消除双源漂移；版本只有一处；wheel 可用性有证据 | 需要构建期动态读取；发布流程仍有缺口 | — |
| B 保留 `setup.py` + `requirements.txt` 双源 | 兼容旧工具链与旧习惯 | 已实际漂移（版本号/timm/pillow）；两处维护必然再漂 | 漂移不是理论风险，已发生 |
| C 版本写死在 `pyproject.toml` 静态字段 | 简单、工具友好 | 与运行时 `__version__` 又成双源，且容易忘改 | 单一来源要求比静态简单更重要 |
| D 手工构建 + 手工上传 PyPI | 流程直观、可控 | 无载荷校验、无干净安装证据、不可复现、容易带未测试构建 | 发布是最需要证据的环节，不能靠手工 |
| E 发布工作流内置全量测试 + tag/版本校验 | 门禁最完整 | 发布耗时变长；当前基线在 CPU runner 上无法覆盖 GPU 路径 | 方向正确但尚未实施，记为待修（见负面后果），不是拒绝 |

## 4. 后果

- **正面**：
  - 版本号只有一处，`pip` 与运行时版本不会分叉；依赖漂移根因（双源）被消除。
  - 内置默认配置进 wheel，非 editable 安装下 `Config.from_default()` 可用，
    这是「装完能用」的最低要求。
  - wheel 内容与干净安装变成可执行断言，发布产物不再依赖人肉检查。
  - 发布使用 Trusted Publishing，仓库不保存长期 token。
- **负面**（必须承认的边界）：
  - **发布门禁弱**：`release.yml` 由 tag 直接触发发布，**不跑 pytest、不校验 tag 与
    `__version__` 是否一致**。错 tag、未测代码、版本号未 bump 都可能被直接发布
    （[docs/todo/status.md](../todo/status.md) 已把「发布门禁」标为待修）。
  - **sdist 混入 tests**：发布构建 sdist 与 wheel，但只对 wheel 载荷做断言。实测
    `python -m build` 的 sdist 会带入顶层 `tests/test*.py`（distutils/setuptools sdist
    对 `tests/test*.py` 的遗留默认行为），源码包受众会看到测试文件；这不是设计意图，
    但也没有门禁阻止。
  - **extras 不完整**：dynamo 后端需要的 `onnxscript`（以及 simplify 需要的 `onnxsim`）
    没有进 `export` / `full` extras，用户按文档导出 dynamo 时需手动安装，报错信息只能靠
    `importorskip`/文档告知。
  - **运行时版本事实分散**：`__version__`、`dvisionix.egg-info`（构建产物）、
    发布产物、文档中的版本声明仍需人工保持同步；`egg-info` 属构建产物，不应当被提交或引用。
  - **发布工作流未在本机验证**：Trusted Publishing 依赖 PyPI 端登记与 GitHub environment，
    本地无法完整复现。
- **风险**：
  - 错版发布（tag 与版本不一致）无法自动拦截，只能靠发布前人工检查。
  - 依赖漂移可能以「extras 与 full 不一致」的形式回归；`full` 显式列举是为降低该风险，
    但新增依赖仍需同时改两处。
  - 发布产物若含测试/多余文件，会增大包体但不影响运行；真正危险的是**漏文件**
    （默认配置、LICENSE），已有断言兜底。

## 5. 验证与回滚

- 验证方式：
  - `python -m pytest tests/test_packaging.py -q`（构建 wheel → 载荷断言 → 干净安装
    → `Config.from_default()`）。
  - CI `install` job：`python -m build --wheel` → 干净 venv 安装真实依赖 →
    断言 `Config.from_default()` 与注册表可用。
  - `release.yml` 的「Verify wheel payload」与「Smoke test」步骤是发布前的最后一道证据；
    发布后用 `sha256sum` 记录产物。
- 回滚条件与方式：
  - 打包配置回滚（如恢复 `setup.py`）会重新引入双源，需新 ADR 说明理由；
  - 发布流程回滚 = 手动构建并上传（会失去载荷校验与可复现性），只应在自动化故障时临时使用，
    并在 CHANGELOG/发布记录中标注；
  - 版本号错误按补丁版本修正并重新发布，不修改已发布产物。

## 6. 关联

- 配置：[pyproject.toml](../../pyproject.toml)（唯一元数据来源）、
  [requirements.txt](../../requirements.txt)（指针）、[LICENSE](../../LICENSE)、
  [CHANGELOG.md](../../CHANGELOG.md)（发布记录）。
- 门禁：[tests/test_packaging.py](../../tests/test_packaging.py)、
  [.github/workflows/ci.yml](../../.github/workflows/ci.yml)、
  [.github/workflows/release.yml](../../.github/workflows/release.yml)。
- 规则：AGENTS.md §4.4（版本号唯一来源）、§5（发布/tag/依赖升级须人决策）。
- 素材：`docs/history/v1.1_plan.md` 7.6（阶段 4 打包与 CI，含 D14/D15 的处理与 Dependabot/
  Trusted Publishing 的落地记录）。
- 缺陷/限制：`docs/todo/status.md` §5「发布门禁」待修项；`onnxscript` 未进 extras
  与 ADR-0008 的 dynamo 相关。
- 后续：ADR-0011（测试基线与文档真相，规定版本/基线数字的唯一来源）。
