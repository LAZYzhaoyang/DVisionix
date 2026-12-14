# 项目状态（全项目唯一「现状数字」来源）

> 状态: 草稿（P0 骨架；P1 事实抽取后补全，P6 加入门禁结果）
> 受众: agent / 维护者
> 更新触发: 每次发布；每批修复合并后；环境或门禁变化时
> 相关: [bugs.md](bugs.md)、[roadmap.md](roadmap.md)、[tech-debt.md](tech-debt.md)、`docs/architecture/04-quality-gates.md`

> **规则**：版本、测试数、覆盖率、文件数、组件数、性能数字只允许出现在本文件；其它文档引用本文件，不复制。数字必须标注「来源」（实测命令 / CI 产物 / 文档声称）。

## 1. 版本与发布

| 项 | 值 | 来源 |
|---|---|---|
| 当前版本 | **v2.0.2**（已发布，2026-12-14；正确性收口：P0 10 条 + P1 27 条修复 + 发布门禁） | `dvisionix/__init__.py:26`（唯一来源） |
| HEAD | **v2.0.2 发布 tag 提交**（发布门禁 `a4c48af` → 版本/CHANGELOG/发布文档 `653be20` → 本地 tag 记录提交；发布前基线 `ec434ad`；`git describe --tags` 可验证） | `git log` / `git describe --tags`（2026-12-14） |
| 工作区 | **干净**；v2.0.2 发布准备 2 个提交（发布门禁 + 版本/CHANGELOG/文档）；P1 修复批次 26 个提交已合并（`f1b3675`…`5580b72`，BUG-011…BUG-054 中 27 条 P1 fixed，其中 BUG-019 与 BUG-015 同提交 `cf23da2`）；tags `v1.0.0`…`v2.0.1` + **本地 `v2.0.2`**（2026-12-14 创建）共 6 个；本轮未 push、未上传 PyPI） | `git status` / `git log` / `git tag` |
| 进行中批次 | **v2.0.2 已发布**；下一批次 = **v2.1 真实数据可信度 + P2 剩余 18 条**（P2 清单见 [bugs.md](bugs.md) §4；v2.1 评估方法学/真实数据 baseline 见 [roadmap.md](roadmap.md)） | `docs/todo/bugs.md` / `docs/todo/roadmap.md` |
| 最近发布 | **v2.0.2**（2026-12-14，正确性收口；本轮为本地发布准备，未 push/未上传 PyPI） | `CHANGELOG.md` 的 `[2.0.2]` 段 |
| 发布物 | v2.0.2 本地构建：`dvisionix-2.0.2-py3-none-any.whl` + `dvisionix-2.0.2.tar.gz`（干净 venv 冒烟通过；构建目录不入库）；源码快照外层 `/data/lzy/DVisionix/DVisionix-v2.0.2.{bundle,tar.gz}`（与 v2.0.1 同格式）；历史 v2.0.1 为 `/data/lzy/DVisionix/DVisionix-v2.0.1.{bundle,tar.gz}` | 发布验证实测 |

## 2. 环境事实（本批实测，2026-12-14）

| 项 | 值 | 验证命令 |
|---|---|---|
| 项目 conda 环境 | `/data/lzy/Env/condaEnvs/dvisionix`；Python **3.11.17**；torch **2.14.1+cu130**；CUDA 可用；**7** 张 RTX 5060 Ti | `$ENV/bin/python -V` / `python -c "import torch; ..."` |
| 默认 shell python | **3.14.7**（miniconda），**无 torch / pytest / ruff** | `python -V`、`python -c "import torch"`（ModuleNotFoundError） |
| CLI 入口 | `tools/` 10 个脚本（8 个命令行工具 + `check_docs.py`/`gen_docs_inventory.py` 两个文档工具）；8 个命令行工具 `--help` 可用（项目环境内） | `ls tools/*.py`、逐条 `python tools/<x>.py --help` |
| 分层检查 | **198** 个文件；**4** 条登记例外共命中 **20** 次；**0** 违规 | `python tools/check_layering.py`（2026-12-14 复核） |
| 测试代码规模 | 125 个测试 `.py` 文件（其中 **114** 个 `test_*.py`）；**1336** 个 `def test_`；**64** 处 `parametrize`；P1 批次新增 **28** 个测试文件 / +**332** 个 `def test_`（P0 时点：96 个测试 `.py`、86 个 `test_*.py`、1002 个 `def test_`、40 处 parametrize）；v2.0.2 发布新增 2 条打包契约用例，收集用例 1153 → **1570**（+417；相对 P0 前的 1089 基线 +481） | 静态 grep 统计（`find tests -name 'test_*.py'`、`grep -rE "def test_" tests --include='*.py'`、`grep -rE "@pytest.mark.parametrize"`）与 `docs/contracts/_inventory.md` §6 |
| 文档规模（重构前） | 24 篇 md（顶层 16 + history 8）；8,366 行 | `wc -l` |
| 文档规模（v2.0.2 发布后） | `docs/` 下 **80** 篇 md / **13,650** 行（含 archive、_templates、todo）；**当前文档 61 篇**；目录局部导航 12 个（+根 AGENTS.md）；稳定 ID **322** 个（ADR 14）；链接 **933** 个 | `find docs -name '*.md'` / `python tools/check_docs.py --json` |
| 库规模 | **198** 个 .py / **29,392** 行；`tools/` 10 个脚本 | `find dvisionix -name '*.py'`、`wc -l` |
| 注册表规模（**运行时实测**，import 6 个触发模块后） | 13 个 Registry：MODELS 36 / BACKBONES 26 / NECKS 6 / HEADS 83 / LAYERS 58 / DATASETS 23 / TRANSFORMS 40 / TASKS 8 / LOSSES 48 / METRICS 29 / EXPORTERS 2 / OPTIMIZERS 4 / SCHEDULERS 9；合计 **372 条注册 / 190 个唯一实现**（按对象 id 去重）；P1 批次无新增注册组件，值沿用 P0 复算 | 项目环境 introspection（2026-12-13 复算；P1 diff 无新增 register） |
| 真实数据（仓库外只读） | `project/data/` 4 套：cls / det / multicls / seg；det 624/1646 JSON 含 `pred_score` 伪标签（37.9%）；近重复 group 审计：跨 split group/总 group = cls 176/200、det 134/172、multicls 66/66、seg 10/19（旧默认 ratio 口径） | P2/P1 只读审计（`tools/check_dataset.py`，不写数据） |
| 惰性导入事实 | 仅 `import dvisionix` 时 10 个注册表均为 0；使用注册表前必须 import 对应子模块（`models`/`training`/`data`/`metrics`/`export`） | P1 introspection |

## 3. 测试基线（策略与当前值）

**策略**：测试状态以 CI 产物或本机真实运行输出为准；禁止手写数字。本表区分「本次实测」「文档声称」「静态推算」。

| 基线 | 值 | 状态 |
|---|---|---|
| **v2.0.2 发布前实测（2026-12-14，项目环境）** | **1569 passed / 1 skipped / 0 failed（129.19s，全量含 slow E2E/打包）**；`-m "not slow"` 为 **1544 passed / 1 skipped / 25 deselected（92.21s）**；打包契约 5 passed；干净 venv wheel 冒烟 `dvisionix.__version__ == 2.0.2`、`Config.from_default('classification')` 可用；wheel METADATA `Version: 2.0.2`；sdist 内容符合 `MANIFEST.in` 契约 | `python -m pytest tests -q` / `-m "not slow"` / `tests/test_packaging.py -q`；`python -m build` + 干净 venv 安装（发布验证） |
| 上一基线（2026-12-14 P1 修复批次后，已被 v2.0.2 发布前实测取代） | 1567 passed / 1 skipped / 0 failed（129.00s）；`-m "not slow"` 为 1544 passed / 1 skipped / 23 deselected（87.77s） | 旧值；v2.0.2 发布新增 2 条打包契约 slow 用例 |
| 上一基线（2026-12-13 P0 修复批次后） | 1153 passed / 1 skipped / 0 failed（107.06s）；`-m "not slow"` 为 1132 passed / 1 skipped / 21 deselected（72s） | 旧值；P1 批次新增 414 条收集用例（含 27 条 P1 回归与其参数化） |
| P0 修复前基线（2026-12-13 P6 收口） | 1089 passed / 1 skipped / 0 failed（86.76s） | 历史值；P0+P1 合计 +478（见 §2「测试代码规模」） |
| 文档声称（v2.0.1，GPU 开发机） | 1089 passed / 1 skipped / 0 failed | 已被 P0/P1 基线取代 |
| CPU CI 静态预期 | ≈**1489** passed / 15 skipped（5 CUDA + 1 ddp smoke + 1 onnxscript + 8 真实数据） | 静态推算：P0 基线 ≈1075 + P1 新增 414 |
| 覆盖率 | 文档声称 91%（门禁 ≥90%，仅 CI 命令行） | 未在本次运行（`--cov` 由 CI 执行） |
| mypy | 上次实测 **140 errors / 47 files**（mypy 2.4.0，信息性、非阻断；旧文档基线 121/39，版本不同）；P1 批次未复跑 | `mypy`（2026-12-13） |
| ruff / black | ✅ 本次复核全绿（ruff 0.17.0 / black 26.10.1；CI 固定 ruff 0.16.1 / black 26.5.1，版本双源待收口） | `ruff check` / `black --check`（2026-12-14） |
| 2 卡 NCCL 真机回归 | ✅ P1 批次发布前人工验证：检测/分类训练 2 卡 NCCL 回归通过（GPU 专属路径不进 CPU CI，见 `TD-023`） | P1 批次人工记录 |

> P1 批次已验证：`pytest tests -q` ✅（全量 1567/1，快测 1544/1）、`ruff/black` ✅、`check_layering` ✅、`check_docs` ✅（0 error / 0 warning）、`gen_docs_inventory --check` ✅（465 行，已随 P1 重生成）、2 卡 NCCL 检测/分类回归 ✅；mypy 140/47（信息性）；覆盖率待 CI。
>
> **v2.0.2 发布前已验证**：全量 `pytest tests -q` ✅（1569/1，含 slow E2E/打包）、快测 ✅（1544/1/25 deselected）、`tests/test_packaging.py` ✅（5 passed：wheel/sdist 契约）、`ruff/black` ✅（333 files unchanged）、`check_layering` ✅（198 文件 / 0 违规）、`check_docs` ✅（61 篇 / 933 链接 / 322 ID / 0 error 0 warning）、`gen_docs_inventory --check` ✅、`python -m build` sdist+wheel 内容/版本校验 ✅、干净 venv wheel 冒烟 ✅（`__version__ == 2.0.2`、`Config.from_default('classification')` 可用）；mypy 与覆盖率仍以 CI 为准（本轮未复跑）。

## 4. 已知阻塞与高风险（详见 [bugs.md](bugs.md)）

- **P0 级**：无（v2.0.2 批次 10 条已 fixed）。
- **P1 级**：无（v2.0.2/v2.1 批次 27 条已 fixed，见 [bugs.md](bugs.md) §3 的 `fixed@<commit>` 与回归测试记录）。
- **统计**：open **18（全为 P2）**；fixed **37**（P0 10 + P1 27）；in_progress 0。
- **P2 级（18 条 open，目标 v2.1/v2.2）**：DDP 工程项（`DistributedSampler` drop_last、RNG、EMA 累积、`ema_last.pt` rank0 守卫、scheduler/compile 语义）、指标正确性（全景阈值、MaskAP 资源、torchmetrics 哨兵、多标签指标）、导出/推理边界（sidecar mean/std、verify 假通过、infer CLI 输出/阈值/schema）、配置键接线与异常族（`checkpoint.filename`、`pretrained_backbone`、`RegistryError`）、数据边界（split 指纹、det 分层退化、尺寸不一致校验）。
- **P1 行为变更带来的方法学风险（已写入 v2.0.2 CHANGELOG）**：DETR 系 loss 改为按 batch 归一化 + CenterNet 官方公式 → 历史 loss 曲线/best 判据不可比；可变形注意力联合 softmax、GRN/Swin 语义对齐、CircleLoss 输入契约变化 → 历史模型结果不可比；checkpoint **schema v2**（新增 history 持久化）→ 外部工具/旧加载器需升级；resume 后 `history.csv` 合并、`best_epoch` 绝对 epoch → 产物口径变化；预设类别 id 连续 0-based → 历史标签映射不可比；letterbox 反变换与 full 模式推理结果字段语义已明确。
- **真实数据默认配置仍存的残留风险**：`pred_score_min` 默认 `None`（不配置仍会用伪标签）、`splits.group_by` 默认 `None`（不配置仍按旧 ratio 切分、近重复跨 split）、分割指标默认仍含背景类（需显式 `exclude_background: true` 才排除）；公开数据集真实下载链路仍无联网 E2E（`TD-036`）。
- **性能/验证**：Mask2Former 多尺度改造使 CPU forward+backward **+17%**，已由用户接受（2026-12-14，`ADR-0013`；代价跟踪见 `TD-037`）；P1 新 DDP 语义仅 CPU gloo 2 rank 验证（`TD-040`）；PANet 同 stride 组合存在 DDP 未使用参数（`TD-041`）。
- **功能缺口（详见 [unimplemented.md](unimplemented.md)）**：多任务分类推理/导出缺失；ONNX/TensorRT 运行时未实现（TRT 仅占位）；切片/小目标、批量推理、量化/FP16、TTA 缺失；`DVXDataset` 未注册 `DATASETS`；`seg_mode: query` 未实现；多节点 DDP 未验证。

## 5. 门禁状态

| 门禁 | 当前状态 | 备注 |
|---|---|---|
| ruff / black | ✅ 全绿（v2.0.2 发布前复核：ruff 0.17.0 / black 26.10.1，`333 files would be left unchanged`） | 见第 3 节 |
| pytest 全量（含 slow） | ✅ **1569 passed / 1 skipped**（快测 **1544 passed / 1 skipped / 25 deselected**）；v2.0.2 发布前实测 | `python -m pytest tests -q` / `-m "not slow"`（项目环境） |
| 2 卡 NCCL 真机回归 | ✅ 检测/分类训练通过（P1 批次人工验证） | GPU 专属路径不进 CPU CI（`TD-023`） |
| 分层检查 | ✅ 198 文件 / 4 例外 20 命中 / 0 违规 | `tools/check_layering.py`（v2.0.2 发布前实测） |
| 文档检查 | ✅ 0 错误 0 警告（61 篇当前文档 / 933 链接 / 322 ID / 12 局部导航） | `python tools/check_docs.py`（v2.0.2 发布后实测） |
| 文档清单漂移 | ✅ `python tools/gen_docs_inventory.py --check` 通过（465 行，已随 v2.0.2 重生成；测试口径含 2 条新打包契约用例） | `python tools/gen_docs_inventory.py --check` |
| 打包契约 | ✅ 5 passed（wheel 载荷/依赖、干净安装、sdist 内容契约、wheel/sdist 版本一致性）；v2.0.2 新增 sdist 契约 | `python -m pytest tests/test_packaging.py -q` |
| 发布门禁 | ✅ 工程部分已补齐（v2.0.2，`ADR-0014`）：release 新增 `verify` job（tag-版本一致性 + `pytest -m "not slow"`）、`build` 加 `needs: verify`、build 阶段校验 sdist 内容与 wheel/sdist 版本；本地模拟验证通过（YAML 可解析 + 4 个校验脚本实跑）。剩余：PyPI/TestPyPI environment 需人工登记、GitHub Actions 未实跑、TestPyPI 未验证（`TD-028` 缩窄为 ruff 版本双源） | 本地发布验证 + 代码事实 |

## 6. 更新记录

| 日期 | 变更 | 依据 |
|---|---|---|
| 2026-12-13 | 建档：P0 骨架 + 环境/规模/基线策略 | 本次会话 P0 实测 |
| 2026-12-13 | P1 事实抽取完成（注册表 372/190、101 处引用、70 条规则候选）；P2 核心文档完成（6 域 30+ 篇） | 本次会话 P1/P2 |
| 2026-12-13 | P3 用户指南 15 篇 + README 重写；P4 局部导航 12 个 + 历史归档迁移（`docs/history/` → `docs/archive/`）；P5 引用迁移（CodePlan 退役，42 文件注释改为 ADR/DR） | P3–P5 |
| 2026-12-13 | P6 收口：`tools/check_docs.py` 全绿、`tools/gen_docs_inventory.py` 生成 459 行清单、CI 接入两项文档门禁；全量测试 1089 passed / 1 skipped；ruff/black/layering 全绿 | P6 实测 |
| 2026-12-13 | P0 正确性修复批次（BUG-001…BUG-010 fixed）：全量 1153 passed / 1 skipped；同步 `bugs.md`（fixed 状态 + `fixed@commit` + 测试名）、`roadmap.md`（v2.0.2 进度）、`tech-debt.md`（新增 3 条遗留）、本文件基线与门禁 | P0 修复后实测 |
| 2026-12-13 | P0 修复后的文档同步（A/B 路）：inventory 已随 P0 重生成（459 行），`gen_docs_inventory --check` 恢复通过；用户指南 / 未实现清单按修复事实改写 | P0 文档同步 |
| 2026-12-14 | P1 修复后的文档同步（A/B/C 路）：CHANGELOG v2.1 批次 + ADR-0013、契约/领域规则/指南/架构/AGENTS 全量改写、inventory 重生成（465 行）；check_docs 0 error/0 warning；用户已确认接受 Mask2Former +17% 性能代价（ADR-0013/TD-037） | P1 文档同步 |
| 2026-12-14 | **P1 修复批次（BUG-011…BUG-054 共 27 条 fixed，26 个提交）**：全量 1567 passed / 1 skipped、快测 1544 / 1 / 23 deselected；同步 `bugs.md`（27 条 fixed + `fixed@commit` + 测试名 + 行为变更）、`roadmap.md`（v2.0.2 代码范围完成、v2.1 提前完成 19 条）、`tech-debt.md`（关闭 2 条、缩窄 9 条、新增 6 条 P1 遗留）、`unimplemented.md`（LIM-005/007/008 已实现、LIM-010 边界补充）、`docs/todo/README.md` 计数 | P1 修复后实测（`python -m pytest tests -q`） |
| 2026-12-14 | **v2.0.2 发布门禁工程（TD-028 缩窄）**：release.yml 新增 `verify` job（tag-版本一致性 + 发布前快测）、`build` 加 `needs: verify`、sdist 内容与发行物版本校验；新增 `MANIFEST.in`、`tests/test_packaging.py` sdist/版本契约、`dev` extras 构建工具；新增 `ADR-0014` | 发布门禁提交 `a4c48af`；本地 YAML/脚本模拟 + 打包契约实测 |
| 2026-12-14 | **v2.0.2 发布**：版本号 `2.0.1 → 2.0.2`（唯一来源）、CHANGELOG 新增 `[2.0.2]` 发布段（P0 10 + P1 27 + 文档体系与工程 + 发布门禁，无测试数字）、同步 `roadmap.md`（v2.0.2 done/released + 验收结论）、`tech-debt.md`、`AGENTS.md`、`README.md` 版本说明、ADR-0012/0013 元信息状态；契约文档「未发版」改为「已随 v2.0.2 发布」；inventory 重生成 | 本次发布准备实测（全量 1569/1、快测、打包、干净 venv） |
| 2026-12-14 | **v2.0.2 本地 tag 与发布快照**：创建 annotated tag `v2.0.2`、外层源码包 `DVisionix-v2.0.2.{bundle,tar.gz}`；未 push、未上传 PyPI（发布链路需先登记 PyPI/TestPyPI environment） | 发布收尾实测 |
