# 项目状态（全项目唯一「现状数字」来源）

> 状态: 草稿（P0 骨架；P1 事实抽取后补全，P6 加入门禁结果；P2 修复批次后更新）
> 受众: agent / 维护者
> 更新触发: 每次发布；每批修复合并后；环境或门禁变化时
> 相关: [bugs.md](bugs.md)、[roadmap.md](roadmap.md)、[tech-debt.md](tech-debt.md)、`docs/architecture/04-quality-gates.md`

> **规则**：版本、测试数、覆盖率、文件数、组件数、性能数字只允许出现在本文件；其它文档引用本文件，不复制。数字必须标注「来源」（实测命令 / CI 产物 / 文档声称）。
>
> **口径说明（2026-12-15）**：以下数字为 P2 修复批次 + 本次 todo 同步实测；P2 文档批次（契约/ADR/指南/CHANGELOG）与 2026-12-15 新问题登记/审计报告正在并行合入，**文档类数字（篇数/链接/ID/清单）与 `docs/contracts/_inventory.md` 以 `python tools/check_docs.py` 与文档批次收口实测为准**（待 Lead 统一更新）。2026-12-15 真实数据审计数字另见 [real-data-audit.md](real-data-audit.md)（一次性审计实测，非状态基线）。
> **S0 准备批次（2026-12-28）**：测试模型退出正式库、六个默认/demo 配置切换为内置组件；最新实测见 §3.1。该批次未发版、未宣称 S1/完整 AC/真实数据效果验收；S0-A 与 S0-B/C 已通过独立验收（证据包相对标识 `delivery-evidence/S0/review-BC/S0-BC-r3-final-review.md`）。
> **S1-D 单一 DVX v2 批次（2026-12-29，已独立通过获批 A 范围）**：公开 DVX 只保留 `version: 2` 读取/切分/转换/CLI/模板/测试/文档；旧 v1 spec/reader/下标 `SplitResult` 退出并原地拒读，无兼容层；`project/data` 四套 spec 仍为 v1 只读，未改写/未迁移。四类公开入口装配与损失反传、COIL-20/COCO8 最小公开子集 direct/reference/copy 与 v1 全入口拒读已留证；最新实测见 §3.3。未发版；S1-D 获批 A 范围（AC-03 身份/划分/三路子集与 AC-08 例外）已独立通过（2026-12-29 task-16 最终 PASS，证据包 `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md`），**不表示完整 AC-03/AC-08、S1-T/R、真实数据 baseline 或发布通过**。
> **S1-M 模型批次（2026-12-28）**：试验性 `spec`、受控组合/固定顺序链/固定共享双塔实现已交付，最新实测见 §3.2；S1-M 获批范围已通过 task-8 独立审查（2026-12-28 最终 PASS，证据包相对标识 `delivery-evidence/S1/M/review/S1-M-r5-final-review.md`），未发版、未交付 S1-D/T/R 或完整 AC-02/03/07，旧模型/默认配置/旧路径保持不变。

## 1. 版本与发布

| 项 | 值 | 来源 |
|---|---|---|
| 当前版本 | **v2.0.2**（已发布，2026-12-14；正确性收口：P0 10 条 + P1 27 条修复 + 发布门禁） | `dvisionix/__init__.py:26`（唯一来源） |
| 下一版本 | **待定（v2.1 候选，发布暂缓）**：P2 18 条修复已入库未发版（`CHANGELOG.md` 的 `[Unreleased]` 段与 P2 ADR 已由 P2 文档批次补写）；代码修复范围完成，但评估方法学 `RM-v2.1-09`、真实数据治理与 baseline **暂缓（用户 2026-12-15）** → **v2.1 不满足发布门禁**；版本暂不决定；2026-12-15 新登记 `BUG-056`…`BUG-082` 27 条 open 待排期 | `CHANGELOG.md` `[Unreleased]`；[roadmap.md](roadmap.md) §3；[real-data-audit.md](real-data-audit.md) §8 |
| HEAD | **P2 修复 + 文档同步收口提交**（P2 代码 `4b9822a`…`8c2bad9`；发布基线 `v2.0.2` = `0bca3ef`；`git log` / `git describe --tags` 为准） | `git log` / `git describe`（2026-12-15） |
| 工作区 | 本轮改动（P2 文档批次 + 新问题登记/审计 todo 同步）提交后为**干净**；P2 修复批次 19 个提交已合并（`4b9822a`…`8c2bad9`）；本轮未发版、未 push、未上传 PyPI；tags `v1.0.0`…`v2.0.2` 共 6 个（最近为本地 `v2.0.2`，2026-12-14 创建） | `git status` / `git log` / `git tag` |
| 进行中批次 | **v2.1 暂缓（用户 2026-12-15）**：P1 19 条已随 v2.0.2 发布 + P2 18 条已 fixed 未发版；`RM-v2.1-01`…`RM-v2.1-08` 代码范围完成；`RM-v2.1-09` 评估方法学/baseline、真实数据治理配置与 v2.1 发布门禁**暂缓**；**新问题批次 `BUG-056`…`BUG-082`（27 条：P1 8 / P2 19）已登记待排期，暂缓修复**；版本暂不决定 | [bugs.md](bugs.md) §5、[roadmap.md](roadmap.md) §3、[real-data-audit.md](real-data-audit.md) §8 |
| 最近发布 | **v2.0.2**（2026-12-14，正确性收口；本地发布准备，未 push/未上传 PyPI） | `CHANGELOG.md` 的 `[2.0.2]` 段 |
| 发布物 | 仍为 v2.0.2 本地构建：`dvisionix-2.0.2-py3-none-any.whl` + `dvisionix-2.0.2.tar.gz`（干净 venv 冒烟通过；构建目录不入库）；源码快照外层 `/data/lzy/DVisionix/DVisionix-v2.0.2.{bundle,tar.gz}`；v2.1 发布物尚未构建 | 发布验证实测 |

## 2. 环境事实（环境沿用 2026-12-14 实测；S1-M 数据于 2026-12-28 复核；S1-D 数据于 2026-12-29 阶段 B/task-19 复算）

| 项 | 值 | 验证命令 |
|---|---|---|
| 项目 conda 环境 | `/data/lzy/Env/condaEnvs/dvisionix`；Python **3.11.17**；torch **2.14.1+cu130**；CUDA 可用；**7** 张 RTX 5060 Ti | `$ENV/bin/python -V` / `python -c "import torch; ..."` |
| 默认 shell python | **3.14.7**（miniconda），**无 torch / pytest / ruff** | `python -V`、`python -c "import torch"`（ModuleNotFoundError） |
| CLI 入口 | `tools/` **11** 个脚本（**9** 个命令行工具 + `check_docs.py`/`gen_docs_inventory.py` 两个文档工具）；S1-D 新增 `convert_dataset.py`；命令行工具 `--help` 可用（项目环境内） | `ls tools/*.py`、逐条 `python tools/<x>.py --help`（2026-12-29 复算） |
| 分层检查 | **208** 个文件；**5** 条登记例外共命中 **21** 次；**0** 违规（S1-D 唯一 v2 实现 `data/spec/v2/**` 均受检；`layers.yaml` 未改、无新增例外） | `python tools/check_layering.py`（2026-12-29 S1-D 实测） |
| 测试代码规模 | **167** 个测试 `.py` 文件（其中 **153** 个 `test_*.py`）；**1580** 个 `def test_`；**121** 处 `parametrize`；收集用例 **2078**（S1-D 迁移/重写 data/training DVX 测试并新增 v2 专项 124 节点、四类 smoke 8 节点，task-19 再新增/恢复 7 节点，见 §3.3；计数含缩进测试方法） | 静态 grep 统计与 `pytest tests --collect-only -q`（2026-12-29 task-19/task-20 对账；`delivery-evidence/S1/D/test-intent-repair/collect.txt`） |
| 文档规模（S1-D 文档同步后） | `docs/` 下 **87** 篇 md / **15,745** 行（含 archive 11、_templates 7、todo 7、decisions 19）；**当前文档 68 篇**；目录局部导航 12 个（+根 AGENTS.md）；稳定 ID **374** 个（DR 75 / ADR 18 / BUG 82 / TD 55 / LIM 20 / C 124）；inventory **496** 行 | `find docs -name '*.md'` / `python tools/check_docs.py --json` / `gen_docs_inventory`（2026-12-29 阶段 B 复算，task-20 文档回填后对账） |
| 库规模 | **208** 个 .py / **40,318** 行；`tools/` 11 个脚本（S1-D 新增 `dvisionix/data/spec/refs.py`、`dvisionix/data/spec/v2/**`、`tools/convert_dataset.py`；删除 v1 `spec/scan.py`、`spec/split.py`） | `find dvisionix -name '*.py'`、`wc -l`（2026-12-29 阶段 B 复算） |
| 注册表规模（**运行时实测**，import 触发模块后） | 13 个 Registry：MODELS **34** / BACKBONES 26 / NECKS 6 / HEADS **81** / LAYERS **96** / DATASETS 23 / TRANSFORMS 40 / TASKS 8 / LOSSES 48（含 `GridDetectionLoss`/`grid_detection`、`fcos_detection`）/ **METRICS 41** / EXPORTERS 2 / OPTIMIZERS 4 / SCHEDULERS 9；合计 **418 条注册 / 213 个唯一实现**（按对象 id 去重）；S1-M 新增 MODELS 4 键（`ChainModel`/`chain_model`、`SharedTowerModel`/`shared_tower_model`）与 LAYERS 38 键（6 原生 + 8 组合 + 5 适配器，各双键）；S0 基线为 MODELS 30 / LAYERS 58 / 376 条 / 192 唯一实现 | 项目环境 introspection（2026-12-28 S1-M 复算；`delivery-evidence/S1/M/implementation/registry-counts.txt`） |
| 真实数据（仓库外只读） | **S1-D 后四套 spec 仍为 v1，v2 入口拒读；未改写/未迁移/未重跑治理审计**。历史只读审计：`project/data/` 4 套：cls / det / multicls / seg（样本 2210 / 1646 / 2458 / 766；默认 ratio 0.8/0.2 seed 42 → 1768/442、1317/329、1967/491、613/153；det 10014 框 / 20 类、seg 4348 polygon / 18 类含 `__background__`）；det 624/1646 JSON 含 `pred_score` 伪标签（37.9%；3223/10014 框）；近重复 group 审计（默认 ratio）：跨 split group/总 group = cls 176/200、det 134/172、multicls 66/66、seg 10/19；**2026-12-15 真实数据审计**：默认 spec 未启用 `group_by`/`pred_score_min`/`exclude_background`；内容级精确重复 sha256：cls 13 组/26、det 0、multicls 263 组/526（logo 38.1%）、seg 8 组/16；seg 默认 mIoU 0.1702 vs `exclude_background` 0.1278；`group_by=filename` 后跨 split 均→0；`group_by=dir` 在 cls/multicls 产生空 val 且 `check_dataset` 仍 ok=true；4 套 `check_dataset` exit 0、尺寸不一致=0；split 指纹可构建；det group 分层生效；**不能宣称 baseline 可信**（详见 [real-data-audit.md](real-data-audit.md)；S1-D 只读哈希 9496 文件 + 3 归档全 OK（2026-12-29） | P2/P1 只读审计 + 2026-12-15 只读审计（`tools/check_dataset.py`、`/tmp/v21_audit/`，不写数据；数字为一次性审计实测，非状态基线） |
| 惰性导入事实 | 仅 `import dvisionix` 时 10 个注册表均为 0；使用注册表前必须 import 对应子模块（`models`/`training`/`data`/`metrics`/`export`） | P1 introspection（P2 未改变） |

## 3. 测试基线（策略与当前值）

**策略**：测试状态以 CI 产物或本机真实运行输出为准；禁止手写数字。本表区分「本次实测」「文档声称」「静态推算」。

| 基线 | 值 | 状态 |
|---|---|---|
| **P2 修复批次实测（2026-12-15，项目环境）** | **1880 passed / 1 skipped / 0 failed（191.30s，全量含 slow E2E/打包）**；`-m "not slow"` 为 **1854 passed / 1 skipped / 26 deselected**；打包契约 5 passed（2.68s）；相对 v2.0.2 发布前 1569/1：passed **+311**、收集用例 1570→1881（+311）、slow deselected 25→26；P2 新增 19 个测试文件共 309 收集用例（另有既有测试文件同步调整） | `python -m pytest tests -q` / `-m "not slow"` / `tests/test_packaging.py -q`（项目环境） |
| 上一基线（2026-12-14 v2.0.2 发布前，已被 P2 批次实测取代） | 1569 passed / 1 skipped / 0 failed（129.19s）；`-m "not slow"` 为 1544 passed / 1 skipped / 25 deselected（92.21s）；打包契约 5 passed；干净 venv wheel 冒烟与 sdist 内容契约通过 | 旧值；v2.0.2 发布实测 |
| 上一基线（2026-12-14 P1 修复批次后） | 1567 passed / 1 skipped / 0 failed（129.00s）；`-m "not slow"` 为 1544 passed / 1 skipped / 23 deselected（87.77s） | 旧值 |
| 上一基线（2026-12-13 P0 修复批次后） | 1153 passed / 1 skipped / 0 failed（107.06s）；`-m "not slow"` 为 1132 passed / 1 skipped / 21 deselected（72s） | 旧值 |
| P0 修复前基线（2026-12-13 P6 收口） | 1089 passed / 1 skipped / 0 failed（86.76s） | 历史值 |
| 文档声称（v2.0.1，GPU 开发机） | 1089 passed / 1 skipped / 0 failed | 已被 P0/P1/P2 基线取代 |
| CPU CI 静态预期 | 待 CI 更新（原 ≈**1489** passed / 15 skipped 已过时；2026-12-15 排查称实测约 1548/20 与 `ci.yml` 注释/静态预期不一致 → **`BUG-081` open**，以 CI 实测为准） | 静态推算，未复核；`BUG-081` |
| 覆盖率 | 文档/CI 声称 91%（门禁 ≥90%，仅 CI 命令行）；2026-12-15 排查称实测约 91.91% 未记录、`ci.yml` 注释与实测不一致 → **`BUG-081` open** | 未在本次运行（`--cov` 由 CI 执行）；`BUG-081` |
| mypy | 上次实测 **140 errors / 47 files**（mypy 2.4.0，信息性、非阻断）；`ci.yml` 注释基线 121/39（mypy 2.3.0）与实测不一致 → **`BUG-081` open**；P2 批次未复跑 | `mypy`（2026-12-13）；`BUG-081` |
| ruff / black | ✅ 本次复核全绿（ruff 0.17.0 / black 26.10.1；`354 files would be left unchanged`；CI 固定 ruff 0.16.1 / black 26.5.1，版本双源待收口） | `ruff check` / `black --check`（2026-12-15） |
| 2 卡 NCCL 真机回归 | ✅ P2 批次人工验证（2026-12-15）：检测训练通过；分类+EMA `save_final` 仅 rank0 写 `ema_last.pt`（4,588,653 B / 22 键 / CPU float32 / 可 `weights_only` 加载），非 rank0 日志跳过；GPU 专属路径不进 CPU CI（`TD-023`） | P2 批次人工记录 |

> **P2 批次已验证（2026-12-15，批次时点记录）**：`pytest tests -q` ✅（全量 1880/1，含 slow E2E/打包）、快测 ✅（1854/1/26 deselected）、`tests/test_packaging.py` ✅（5 passed）、`ruff/black` ✅（354 files unchanged）、`check_layering` ✅（200 文件 / 5 例外 21 命中 / 0 违规）、`check_docs` ✅（批次时点 61 篇 / ID 335 / 0 error 0 warning）、2 卡 NCCL ✅（检测训练 + 分类 EMA `save_final`）、4 套真实数据只读回归 ✅；P2 文档批次（`CHANGELOG.md` `[Unreleased]`、`ADR-0015`、契约/指南/架构）与 `gen_docs_inventory --check` 重生成由文档批次收口；覆盖率待 CI；mypy 未复跑；本次新问题登记/审计后 `check_docs` 数字以收口实测为准（见 §5）。
>
> **v2.0.2 发布前已验证（2026-12-14，历史记录）**：全量 1569/1、快测 1544/1/25、打包契约 5 passed、ruff/black、`check_layering` 198 文件 / 0 违规、`check_docs` 61 篇 / 933 链接 / 322 ID / 0 error 0 warning、`gen_docs_inventory --check` 通过、`python -m build` 与干净 venv wheel 冒烟（`__version__ == 2.0.2`）。

### 3.1 S0 准备批次实测（2026-12-28，项目 conda 环境，未发版）

| 验证 | 实测结果（来源） |
|---|---|
| 全量 pytest（含 slow；`--cov` 门禁） | **1911 passed / 1 skipped / 0 failed**，125 warnings，366.55s；覆盖率 **92.28% ≥ 90%**（`python -m pytest tests -q --cov=dvisionix --cov-report=term --cov-fail-under=90`） |
| 跳过身份 | 1 skipped = `tests/test_training/test_ddp_smoke.py::test_ddp_smoke_train_and_metrics`（未注入 `RANK`/`WORLD_SIZE`，torchrun-only）；另行 `torchrun --standalone --nproc_per_node=2 -m pytest tests/test_training/test_ddp_smoke.py -q` 实测 **1 passed** |
| 官方配置 E2E | `tests/test_e2e_configs.py` **24 passed**（92.57s；17 个官方配置含 3 个 demo） |
| 打包契约 | `tests/test_packaging.py` **6 passed**（7.65s；wheel/sdist 无已退出 Toy、无 tests/fixtures；干净安装探针在 timm 阻塞下加载并构建三默认配置） |
| 六默认/demo CPU 离线 | 分类/检测/分割默认与 demo 共六配置在 `timm` 不可用条件下各跑 1 epoch 通过（默认以合成数据/小尺寸覆盖，demo 原配置 + `training.device=cpu`）；进程 elapsed 6.09–15.13s、峰值 RSS 约 1.14–1.18GB（含 torch 基线）；**真实 CIFAR10/COCO/Cityscapes 训练未运行** |
| 夹具隔离/退出锁定 | `tests/test_models/test_isolated_fixtures.py`、`test_isolated_fixture_ownership.py`、`tests/test_config/test_production_configs.py`、`tests/test_registry/test_registry.py`、`tests/test_packaging.py` 均通过；`MODELS` 6 键/`HEADS` 2 键/`dvisionix.models.toy` 已退出；正式 `GridDetectionLoss`（两个 LOSSES 键）/`GridAssigner`/FCOS 保留；裸 `DetectionTask(loss=None)` 默认 `GridDetectionLoss` |
| ruff / black | 通过（`ruff check dvisionix tools tests`；`black --check dvisionix tools tests` 354 files unchanged） |
| 分层 / 文档 / 清单 | `check_layering` 195 文件 / 5 例外 21 命中 / 0 违规；`check_docs` 0 error；`gen_docs_inventory --check` 通过（S0-C 重生成）；`git diff --check` 通过 |
| mypy（信息性） | 165 errors / 55 files（非阻断；本轮未清理既有类型错误） |

> **未验证/不支持声明**：默认配置未用真实公开数据集训练；未做候选效果/准确率验收；未运行发布/上传；未做完整 GPU/多机性能矩阵；完整 AC-01–AC-07/S1 未交付。
>
> **独立验收（2026-12-28）**：S0-A 与 S0-B/C 均 **PASS**（S0-B/C 无 P0/P1/P2；证据包相对标识 `delivery-evidence/S0/review-BC/S0-BC-r3-final-review.md`）。独立复验摘要：全量非 slow 1884 passed / 1 skipped / 27 deselected、E2E 24 passed、打包 6 passed、负向退出/六配置/新模板 save-resume 通过、文档门禁通过。验收仅覆盖已批准 S0 范围，不批准 S1 API/DVX 规格、旧 DVX 切换、训练核心或发布计划变更；S0 实现与独立验收不等于发布。

### 3.2 S1-M 模型批次实测（2026-12-28，项目 conda 环境，未发版；task-7 基线 + task-9/task-13 修复复测）

| 验证 | 实测结果（来源） |
|---|---|
| 全量 pytest（task-7 历史含 slow；task-13 最新仅非 slow） | **task-7 历史全量（含 slow）**：2011 passed / 1 skipped / 0 failed，125 warnings，628.00s；覆盖率 **91.32% ≥ 90%**；收集 **2012**（`python -m pytest tests -q --cov=dvisionix --cov-report=term --cov-fail-under=90`，证据 `delivery-evidence/S1/M/implementation/full-pytest-final.log`）；**task-9/task-13 修复后最新实测（仅 `-m "not slow"`）**：**2074 passed / 1 skipped / 27 deselected**，125 warnings，229.17s；收集 **2102**（证据 `delivery-evidence/S1/M/repair-r2/gates-full-nonslow.txt`）；**含 slow/覆盖率本轮未重跑，不得把非 slow 数字称全量** |
| 新增 S1-M 测试 | 6 个测试文件、**190** 个收集节点（task-7 基线 100；task-9 P2 修复 +51；task-13 语义通配回归 +39：直接 23 + 真实链 16）；覆盖 spec 四态/旧属性冲突、组合/适配器/Repeat 独立/Add-Concat 反例与梯度、骨干→颈→头（FPN/PANet）顺序链、双塔共享与保存恢复、反向依赖/递归、schema 递归校验、分层覆盖，以及 semantic=ANY 来源/目标两方向、UNKNOWN/None、直接与真实 chain 正反例；最终聚焦 **190 passed**（4.52s，证据 `delivery-evidence/S1/M/repair-r2/gates-focused.txt`）；task-8 独立复验同值 **190 passed**（5.91s，`delivery-evidence/S1/M/review/r4-task13-tests.txt`） |
| 旧路径回归聚焦 | `tests/test_registry`、`tests/test_config`、`tests/test_models/test_head_input_style.py`、`tests/test_models/test_yolov9_aux_stride.py`、`tests/test_models/test_panet_same_stride.py`、`tests/test_model_contracts.py`、`tests/test_architecture`：**288 passed**（12.31s；task-7 时旧清单 209 passed；本次包含完整 registry/config 目录与架构分层，含官方配置 schema 零告警与旧 registry/异常/head stride/BUG-060/PANet 路径，证据 `delivery-evidence/S1/M/repair-r2/gates-focused.txt`）；task-8 独立复验 **288 passed**（19.46s，`delivery-evidence/S1/M/review/r4-task13-tests.txt`） |
| 官方配置 E2E | **task-7 历史**：`tests/test_e2e_configs.py`：**24 passed**（task-7 全量最终运行包含并通过；单独复跑 341.52s 为 FPN/PANet 颈钩子加入前的同配置运行；17 个官方配置含 3 个 demo，未新增 configs/** 配置）；task-9/task-13 修复后未重跑 |
| 打包契约 | `tests/test_packaging.py`：**6 passed**（6.56s；task-13 最终复跑，发行物不含新增测试夹具/旧 Toy、干净安装探针通过；证据 `delivery-evidence/S1/M/repair-r2/gates-focused.txt`） |
| ruff / black | task-13 最终通过：`ruff check dvisionix tools tests` 0 error；`black --check dvisionix tools tests` 362 files unchanged（证据 `delivery-evidence/S1/M/repair-r2/gates-lint.txt`） |
| 分层 / 文档 / 清单 | `check_layering` **197 文件 / 5 例外 21 命中 / 0 违规**（新增 `models/spec.py`、`models/composer.py` 均被登记并实际计入）；`check_docs` 0 error / 0 warning；`gen_docs_inventory --check` 通过（492 行，13 注册表 / 418 条 / 213 唯一实现；task-13 重生成仅时间戳 + 测试静态计数，无注册键/API 变化）；`git diff --check` 通过（证据 `delivery-evidence/S1/M/repair-r2/gates-docs.txt`） |
| 旧 resolved 配置对照 | **task-7 历史**：27 个 `configs/**` YAML 的 `Config.from_yaml` 规范化 JSON sha256 与 S1-M 基线副本完全一致（`43f0a85c...`）；`configs/**`、`dvisionix/config/config.py` 与默认配置文件未改；对照脚本/输出见 `delivery-evidence/S1/M/implementation/baseline-measure.txt`、`current-measure.txt`、`perf-rounds-40.txt`；task-9/task-13 修复后未重跑（两轮均未改旧配置路径） |
| 旧模型前向/性能 | **task-7 历史**：40 次重复 × 3 轮交替（1 线程，`torch.manual_seed(1234)`；基线副本确认为 58 LAYERS/30 MODELS 旧实现、当前 96/34）：detection 中位基线 3.9627ms → 当前 3.8651ms；classification 中位基线 4.9344ms → 当前 4.9385ms；两模型 state_dict 哈希在基线与当前完全一致；旧模型 forward 代码未改，仅 FPN/PANet 增加可选 spec 钩子（旧装配/前向不变）；将 `spec.describe_module`/`check_connection` 置为抛错后旧 detection/classification 前向仍通过（旧 forward 不调用 spec、无每步规格开销）；task-9/task-13 修复后未重跑，两轮未改旧模型 forward/装配 |
| 旧路径隔离/范围 | `Checkpoint`/训练核心/数据/推理/导出/默认与官方配置未改；`configs/` 无新增；task-9 仅改新 `spec`/`composer` 与 3 个新测试文件，task-13 仅改新 `models/spec.py`、`test_spec.py`、`test_s1_chain_shared.py`，并增量更新本页 §3.2 与生成清单；无新注册表、无新依赖、无 layering exception；未改 `composer.py`、S1-D 入口与 `"any"` 别名 |
| mypy（信息性） | 本轮未复跑（S0 基线 165 errors / 55 files 保留为信息性非阻断背景） |

> **未验证/不支持声明**：本批未运行真实数据集训练/效果/完整 GPU 或 NCCL 矩阵；未做发布/上传；S1-D/T/R、完整 AC-02/03/07、通用 DAG/命名图/多实例表、C++ Runtime、检索/向量库均未实现/未批准。新模型（`chain_model`/`shared_tower_model`）不声明任务/预测/导出能力，样例配置在 `tests/fixtures/s1_m/` 且不进入可训练官方配置发现范围。task-9/task-13 修复后仅重跑上表“最新”项；task-7 历史项（含 slow/覆盖率/E2E/旧配置哈希/旧模型性能）未重跑，不当作本轮最新结果。
>
> **独立审查（2026-12-28）**：task-8 对 S1-M 获批范围最终 **PASS**（代码无未关闭 P1/P2；证据包相对标识 `delivery-evidence/S1/M/review/S1-M-r5-final-review.md`）。独立专项复验 S1-M 6 个测试文件 **190 passed**、旧路径聚焦 **288 passed**、打包 6 passed、docs/tools 16 passed，文档/清单/分层/lint/diff 门禁通过；审查员未重跑全量 non-slow（最新 **2074 passed / 1 skipped / 27 deselected** 为执行者实测，见 §3.2/§5）与含 slow/覆盖率（task-7 历史 **2011 passed / 1 skipped、91.32%**，task-9/task-13 修复后未复跑）；E2E 24 为 task-7 修复前历史。本结论仅覆盖 S1-M 获批范围与实验性接口，不表示 S1-D/T/R、完整 AC-02/03/07、真实数据、GPU/NCCL 或发布通过；本页 §3.2 执行者专项与 task-7 历史实测仍按原标签区分。

### 3.3 S1-D 单一 DVX v2 批次实测（2026-12-29，项目 conda 环境，未发版；获批 A 范围已独立通过）

| 项 | 结果 | 证据 |
|---|---|---|
| 数据/训练 DVX 聚焦（task-12 阶段 B 历史；task-19 后当前值见下行） | **469 passed**（9.40s） | `delivery-evidence/S1/D/cutover/phase_b/focused-tests.txt` |
| 数据+smoke / 含 contracts（当前） | **535**（data+smoke）/ **583**（含 contracts 48）；r7 独立复跑 **583 passed**（11.00s）；task-19 新增/恢复 15 nodes passed | `delivery-evidence/S1/D/test-intent-repair/collect.txt`、`gates.txt`；`delivery-evidence/S1/D/review/r7-focused-583.txt`、`r7-new-nodes.txt` |
| 全量 non-slow（当前，task-19 后） | **2050 passed / 1 skipped / 27 deselected**（153.08s，执行者实测；r7 独立未重跑全量 non-slow） | `delivery-evidence/S1/D/test-intent-repair/full-nonslow-test-intent-repair.txt` |
| 全量（含 slow/E2E/打包；task-19 前历史） | **2070 passed / 1 skipped**（202.86s，105 warnings；收集 **2071**）；task-19 仅新增测试并只跑 non-slow，未重跑 slow/覆盖率；r6 独立 non-slow **2043/1/27** | `delivery-evidence/S1/D/cutover/phase_b/full-with-slow.txt`、`collect.txt`；`delivery-evidence/S1/D/review/r6-full-nonslow-final.txt` |
| 四类公开入口对照旧 v1 基线 | **PASS**：公开共享 repo `DVXDataset` + `tools.train.build_data`/Task transforms/DataLoader/collate/首 batch/contract/前向 loss 与阶段 A 存储的 v1 JSON 逐项相等（含 class/splits/diagnostics/samples/batches/step 指纹与四类 loss）；fixture digest 与阶段 A 相同 `c4289369…`；模块来自共享 repo，未加载 v1 scan/split，非 `V2DatasetView` 别名 | `phase_b/compare.txt`、`phase_b/public-v2.json`、`phase_b/public_entry_equivalence.py` |
| v1 全入口拒读 | **PASS**：load_spec/DVXDataset/build_v2_dataset/build_data/train CLI/check_dataset CLI/convert_dataset CLI 均拒绝 v1；混合旧键/缺版本/旧 manifest/旧 `SplitResult` 对象明确报错；旧 scan/split 模块 `ModuleNotFoundError`，旧 SplitResult/scan_samples/ParseConfig/SplitConfig/TaskSpec 不再导出；v2 manifest 正例可用 | `phase_b/v1_reject/summary.json`、`phase_b/v1-reject.log` |
| 真实公开子集（COIL-20 / COCO8 / COCO8-seg） | **PASS**：公开 API + `check_dataset --json` + `convert_dataset` reference/copy；records 64/8、boxes 30、类映射显式测试代号；source/partition 指针与 r4 指纹全等；source 树与归档哈希前后一致；COCO8-seg 25 列按预期被框适配器拒绝（check_dataset exit 1、API `AnnotationError`） | `phase_b/real_subset/r1/summary.json`、`phase_b/real-subset-r1.log` |
| 只读数据 | **PASS**：`project/data` 9496 文件 sha256 全 OK；3 归档 OK（exit 0）；备份 tar sha256 `3ffd8395…`；v1 `scan.py`/`split.py` 仅在备份中，工作树已删除 | `phase_b/readonly-project-data.txt`、`phase_b/readonly-archives.txt`、`phase_b/readonly-summary.txt` |
| 旧测试意图映射 | 旧 559 → 未改写 125（节点集合相等）+ 重写文件当前 **278**（旧 429）+ 新 v2 124 + smoke 8 = **535**（另 contracts 48 → **583**）；旧 node 缺失 376→367；v1-only 项转负例/退出，适用覆盖保留；改/增测试无新 skip/xfail | `delivery-evidence/S1/D/cutover/phase_b/test-intent-mapping.md`、`delivery-evidence/S1/D/test-intent-repair/node-map.md` |
| 静态/文档/清单/打包 | r7 独立复跑：ruff 0；black **386 unchanged**；layering **208 文件 / 5 例外 21 命中 / 0 违规**；check_docs 0 错误（68 当前文档 / 1322 链接 / 374 ID）；inventory `--check` 通过（496 行）；`git diff --check` rc 0；task-19 工具+打包 22 passed | `delivery-evidence/S1/D/review/r7-gates.txt`、`delivery-evidence/S1/D/test-intent-repair/gates.txt` |
| 覆盖率 / mypy / GPU（task-19 前历史） | 覆盖率 **90.72% ≥90**（2070 passed / 1 skipped，224.17s；CI 同命令 `--cov=dvisionix --cov-report=term --cov-fail-under=90`）；task-19 后未重跑含 slow/覆盖率，不冒称当前最新全量；mypy 未复跑（信息性）；GPU/DDP 真机未跑（沿用历史记录/非本批声明） | `delivery-evidence/S1/D/cutover/phase_b/coverage-full.txt` |
| S1-D 最终验收 | **PASS（获批 A 范围）**：AC-03 身份/划分/三路子集与 AC-08 例外，task-16 最终 PASS（r7，2026-12-29）；不表示完整 AC-03/AC-08、S1-T/R、真实数据 v2 适配/baseline 或发布通过 | `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md` |

## 4. 已知阻塞与高风险（详见 [bugs.md](bugs.md)）

- **P0 级**：无（原 v2.0.2 批次 10 条已 fixed；新登记无 P0）。
- **P1 级**：原 v2.0.2/v2.1 批次 27 条已 fixed；**新登记 8 条 open（`BUG-056`…`BUG-063`，暂缓修复）**——LinearEval DDP/compile 包装崩、EMA 跨模式 resume/validate、YOLOv10 空 GT、seg `ignore_index` 仅数据侧生效、YOLOv9 aux_strides 默认冲突、`pred_score_min=None` 仍校验、`training.ema` 未知键静默、release 发布条件误发风险。
- **P2 级**：原 18 条已 fixed（v2.1 批次 `4b9822a`…`8c2bad9`，**未发版**；`CHANGELOG.md` `[Unreleased]` 与 P2 ADR 已由文档批次补写）；**新登记 19 条 open（`BUG-064`…`BUG-082`，暂缓修复）**——DDP 验证 all-gather、DetectionPredictor 包装、DINO topk、ATSS 单候选 NaN、FocalLoss alpha、`task` 校验、空 loader、ADE20K 预设、hparam work_root、tools 覆盖率、`.gitignore project/data`、`check_docs` inventory、内容精确重复、`group_by: dir` 空 val、`pred_score` 阈值审计、指南版本/示例、status/CI 基线、ADR-0010 修订。
- **统计（2026-12-15）**：全清单 **82 条**：**fixed 55**（P0 10 + P1 27 + P2 18）+ **open 27**（P1 8 + P2 19，`BUG-056`…`BUG-082`，暂缓修复）；in_progress **0**。**原 55 条全部 fixed；新登记 27 条 open（P1 8 / P2 19，`BUG-056`…`BUG-082`，暂缓修复）**（见 [bugs.md](bugs.md) §5）。
- **2026-12-15 用户决策**：新问题批次暂缓修复、仅登记；v2.1 数据治理（治理 spec/阈值/背景排除）与 `RM-v2.1-09`（`eval.py` + 4 套 baseline）暂缓；版本暂不决定。决策与重启条件见 [real-data-audit.md](real-data-audit.md) §8 与 [roadmap.md](roadmap.md) §3。
- **P2 行为变更带来的方法学风险（v2.1 未发版，历史实验不可比）**：MaskFormer/Mask2Former `semantic_logits` 统一概率图（MaskFormer 两模式语义变、Mask2Former 由未归一化→归一化、full `return_probs` 变）；DDP `drop_last=True`（非整除数据集每 epoch 丢尾样本、val 子集口径）；seed 非空时数据顺序/增广改由 `(seed, epoch, rank)` 派生、`persistent_workers` 被禁用；EMA 仅 optimizer step 更新（累积窗口变）；`one_cycle` step 级与 `total_steps`/`max_lr` 规则变化、plateau 缺 monitor 构建期 `ConfigError`、非 plateau 忽略继承 monitor、compile 运行期可回退；全景严格 `IoU > 0.5` 与 SQ 宏平均；torchmetrics 空预测 `-1`→`0.0`；多标签 `val_ml_*` 与拒绝单标签指标；自定义 `data.mean/std` 真正生效；infer 递归输出镜像相对目录与 `schema_version=1`；`data.return_meta` 报错与官方检测合成数据 1→1..3 框；det 分层与 split 指纹；labelme 默认 `image_size_check: error`；`ema_last.pt` 仅 rank0 写。**统一重跑基线见 `RM-v2.1-09` 与 `TD-052`（`RM-v2.1-09` 已暂缓，见 [real-data-audit.md](real-data-audit.md) §8）**。
- **P1 行为变更带来的方法学风险（已写入 v2.0.2 CHANGELOG）**：DETR 系 loss 按 batch 归一化 + CenterNet 官方公式 → 历史 loss 曲线/best 判据不可比；可变形注意力联合 softmax、GRN/Swin 语义对齐、CircleLoss 输入契约变化 → 历史模型结果不可比；checkpoint **schema v2**（新增 history 持久化；P2 又在 `rng_state` 增 `per_rank` 嵌套但仍 v2）→ 外部工具/旧加载器需升级；resume 后 `history.csv` 合并、`best_epoch` 绝对 epoch；预设类别 id 连续 0-based；letterbox 反变换与 full 模式推理字段语义已明确。
- **真实数据默认配置仍存的残留风险**：`pred_score_min` 默认 `None`（不配置仍会用伪标签）、`splits.group_by` 默认 `None`（不配置仍按旧 ratio 切分、近重复跨 split）、分割指标默认仍含背景类（需显式 `exclude_background: true`）；`parse.labelme.image_size_check` 默认 `error` 已启用（`BUG-052`），split 指纹已校验（`BUG-051`）；**2026-12-15 真实数据审计：默认 spec 未启用治理配置 → 真实数据结论仍不可信，尚不能宣称 baseline 可信**；内容级精确重复跨 split（`BUG-076`）、`group_by: dir` 空 val（`BUG-077`）、`pred_score` 阈值/审计不足（`BUG-078`）已登记；**治理配置与 `RM-v2.1-09` 已暂缓（用户 2026-12-15）→ v2.1 不满足发布门禁**；公开数据集真实下载链路仍无联网 E2E（`TD-036`）；详见 [real-data-audit.md](real-data-audit.md)。
- **性能/验证**：Mask2Former 多尺度改造 CPU forward+backward **+17%**（用户 2026-12-14 接受，`ADR-0013`；`TD-037`）；MaskAP 本地基准 2.276s→0.031s（72.3×）、常驻 42MB→0.03MB（数值逐位一致；`TD-045`）；P1/P2 新 DDP 语义仅 CPU gloo 2 rank 覆盖（`TD-040`），2 卡 NCCL 人工验证记录见 §3；PANet 同 stride 组合未使用参数（`TD-041`）；compile 回退仅覆盖前向/首微批（`TD-048`）。
- **S1-D 切换（2026-12-29）**：S1-D 获批 A 范围（AC-03 身份/划分/三路子集与 AC-08 例外）已独立通过（task-16/r7），未发版；旧 v1 spec/reader/下标 `SplitResult` 已退出（无兼容层），`project/data` 四套 v1 spec 不能直接用于 v2 训练/体检；真实数据 v2 适配、治理与 baseline 仍未做，不能宣称工业 baseline 可信；`BUG-059`/`061`/`076`/`077`/`078` 仍 open；完整 AC-03/AC-08、S1-T/R 未交付。
- **功能缺口（详见 [unimplemented.md](unimplemented.md)）**：多任务分类推理/导出缺失；ONNX/TensorRT 运行时未实现（TRT 仅占位）；切片/小目标、批量推理、量化/FP16、TTA 缺失；`DVXDataset` 未注册 `DATASETS`；检索任务/评估（S1-R；v2 仅声明/校验 `protocols.retrieval`）未实现；多节点 DDP 未验证；工具 CLI 异常统一捕获与退出码契约未全覆盖（`TD-049`）；`task`/`ema`/scheduler 子键校验不全（`TD-050`；其中 `training.ema` 未知键与 `task` 段已登记 `BUG-062`/`BUG-069`，scheduler 子键仍为 TD）。

## 5. 门禁状态

| 门禁 | 当前状态 | 备注 |
|---|---|---|
| ruff / black | ✅ 全绿（2026-12-29 阶段 B：`ruff check dvisionix tools tests` 通过；`black --check` **386 files unchanged**；ruff/CI 版本双源仍待收口） | `delivery-evidence/S1/D/cutover/phase_b/static-gates.txt` |
| pytest 全量（含 slow） | ✅ **task-19 前历史（task-12 阶段 B）**：**2070 passed / 1 skipped**（202.86s，105 warnings；收集 **2071**；skipped 为既有 `test_ddp_smoke` 需 torchrun）；**当前 task-19 后**：non-slow **2050 passed / 1 skipped / 27 deselected**（153.08s，执行者实测），收集 **2078**，data+smoke **535** / 含 contracts **583**（r7 独立 583 passed）；task-19 未重跑含 slow/覆盖率；S1-M 历史非 slow 2074 passed / 1 skipped / 27 deselected 见 §3.2 | 当前：`delivery-evidence/S1/D/test-intent-repair/full-nonslow-test-intent-repair.txt`、`collect.txt`、`delivery-evidence/S1/D/review/r7-focused-583.txt`；历史：`delivery-evidence/S1/D/cutover/phase_b/full-with-slow.txt`、`collect.txt` |
| 2 卡 NCCL 真机回归 | ✅ 2026-12-15：检测训练通过；分类+EMA `save_final` 仅 rank0 写 `ema_last.pt`（4,588,653 B / 22 键 / CPU float32 / 可加载），非 rank0 日志跳过 | P2 批次人工记录；GPU 专属路径不进 CPU CI（`TD-023`） |
| 分层检查 | ✅ **208** 文件 / 5 例外 21 命中 / 0 违规（S1-D v2 实现计入；`layers.yaml` 未改、无新增例外；task-20 文档回填后复核通过） | `tools/check_layering.py`（2026-12-29 阶段 B；task-20 复核 `delivery-evidence/S1/D/closeout/gates.txt`） |
| 文档检查 | ✅ 0 错误 0 警告（**68** 篇当前文档 / **1322** 链接 / **374** ID / 12 局部导航；`stale_claim_findings=0`；task-20 回填后复核） | `python tools/check_docs.py`（2026-12-29 阶段 B；task-20 复核 `delivery-evidence/S1/D/closeout/gates.txt`） |
| 文档清单漂移 | ✅ `python tools/gen_docs_inventory.py --check` 通过（**496 行**，S1-D 重生成；13 注册表/**418 条 / 213 唯一实现**；METRICS 41；task-20 复核通过） | `python tools/gen_docs_inventory.py --check`（2026-12-29 阶段 B；task-20 复核 `delivery-evidence/S1/D/closeout/gates.txt`） |
| 打包契约 | ✅ 6 passed（5.35s；S1-D 后复跑） | `python -m pytest tests/test_packaging.py -q`（2026-12-29；`phase_b/packaging.txt`） |
| 真实数据只读回归 | ✅ **S1-D 只读保持**：`project/data` 9496 文件 sha256 全 OK、3 归档 OK；四套 v1 spec 在 v2 入口拒读（未改写/未迁移）；`test_acceptance_real_data.py` 已迁为确定性 tmp v2 样例 **8 passed**；2026-12-15 审计（4 套 `check_dataset` exit 0、split 指纹、group 分层）为历史 v1 记录；真实数据 baseline 仍**不可宣称可信**（治理暂缓，见 [real-data-audit.md](real-data-audit.md)） | `phase_b/readonly-*.txt`、`phase_b/focused-tests.txt`；`BUG-061`/`076`/`077`/`078` open |
| 发布门禁 | v2.0.2 工程部分 ✅（`ADR-0014`）；**v2.1 发布门禁未达成**：真实数据治理配置固化 + `RM-v2.1-09`（4 套 baseline 可复现 + eval 报告 + 口径 ADR）**已暂缓（用户 2026-12-15）**；新登记 `BUG-056`…`BUG-082`（P1 8 / P2 19）未修；版本暂不决定 → v2.1 不满足发布门禁；见 [real-data-audit.md](real-data-audit.md) §6/§8 | [roadmap.md](roadmap.md) §3；[real-data-audit.md](real-data-audit.md) |
| 覆盖率 | ✅ **task-19 前历史（task-12 阶段 B）90.72% ≥90**（2070 passed / 1 skipped；224.17s；`--cov=dvisionix --cov-report=term --cov-fail-under=90`）；task-19 后未重跑含 slow/覆盖率，不冒称当前最新全量；mypy 本轮未复跑（信息性、非阻断；S0 基线 165 errors/55 files）；旧基线/CI 注释不一致仍记 `BUG-081` open（暂缓修复） | `delivery-evidence/S1/D/cutover/phase_b/coverage-full.txt`；`BUG-081` |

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
| 2026-12-15 | **P2 修复批次（BUG-027…BUG-055 共 18 条 fixed，19 个提交 `4b9822a`…`8c2bad9`）**：全量 `pytest tests -q` 1880 passed / 1 skipped（191.30s）、快测 1854 / 1 / 26 deselected；ruff/black 全绿；`check_layering` 200 文件 / 5 例外 21 命中 / 0 违规；2 卡 NCCL 检测训练 + 分类 EMA `save_final`（`ema_last.pt` 仅 rank0 写、22 键 / CPU float32 / 可加载）；4 套真实数据只读回归 `check_dataset` exit 0；**未发版** | P2 修复批次实测（`python -m pytest tests -q`） |
| 2026-12-15 | **P2 修复后的 todo 同步（文档批次前）**：`bugs.md` 18 条 P2 `open→fixed`（`fixed@commit` + 测试名 + 验证结论 + 行为变更，证据行号更新到当前 HEAD；§4 标注 v2.1 批次未发版；§5 预留 `BUG-056` 待确认占位）；`roadmap.md` v2.1 代码范围完成 / `RM-v2.1-09` 未完成与 2026-12-15 真实数据核查结论；`tech-debt.md` 关闭 TD-002、缩窄 TD-022/027、更新 TD-007/023/029/040/042、新增 P2 遗留 TD-043…TD-054；`unimplemented.md` 更新 LIM-002…LIM-020 的已实现/剩余边界；`README.md` 汇总计数；本文件版本/规模/基线/门禁/阻塞；`gen_docs_inventory` 待 P2 文档批次重生成；`CHANGELOG.md` `[Unreleased]` 与 P2 ADR 待文档批次补写 | P2 todo 同步实测（`tools/check_docs.py` 等） |
| 2026-12-15 | **P2 文档同步 + 新问题登记收口**：A/B/C/D 四路完成 P2 的 CHANGELOG `[Unreleased]` 段 + ADR-0015、契约/领域规则（70 条规则 65 生效/5 待修）、指南/架构、`check_docs` 的 `artifact_rank_guard` 规则反转、inventory 重生成（475 行）；`docs/README` 登记 `real-data-audit.md` 与 ADR-0015；`status` 基线/计数收口（82 篇文档/63 当前/365 ID/1168 链接） | P2 文档同步实测（`check_docs` 0/0、`inventory --check`、`test_tools`） |
| 2026-12-15 | **2026-12-15 新问题登记 + 真实数据审计报告（只读）**：`bugs.md` §5 将占位替换为正式批次 `BUG-056`…`BUG-082`（27 条：P1 8 / P2 19，全部 open、暂缓修复；原 55 条全部 fixed；总 82 = fixed 55 / open 27）；新增 [real-data-audit.md](real-data-audit.md)（4 套数据盘点、默认未启用治理、内容精确重复、`group_by: dir` 空 val、`pred_score` 阈值 sweep、1 epoch 冒烟、可信度结论「不能宣称 baseline 可信」、v2.1 门禁差距、决策记录）；`roadmap.md` 记 v2.1 暂缓 / `RM-v2.1-09` 暂缓 / 新问题批次 `RM-v2.1-10`（暂缓排期）；`tech-debt.md` 新增 TD-055 并更新 TD-050/TD-052/TD-007；`unimplemented.md` LIM-007 关联 `BUG-059`；`README.md` 计数与文件清单；**用户 2026-12-15 决定：新问题暂缓修复、v2.1 治理与 baseline 暂缓、版本暂不决定** | 2026-12-15 新问题登记 / 真实数据审计 / 用户决策 |
| 2026-12-28 | **S0 准备批次（S0-A 测试夹具 + S0-B 生产 Toy 退出/默认配置切换）+ S0-C 文档同步 + S0 验收收尾**：删除 `dvisionix.models.toy`，退出 MODELS 6 键/HEADS 2 键；六默认/demo 配置改用内置 MobileNetV3/MiT/sequential+PANet+YOLO（检测显式 `yolo_detection`），默认 head 由 `model.num_classes` 注入；保留 `GridAssigner`/`GridDetectionLoss`/FCOS/裸 `DetectionTask` 默认损失；新增测试夹具隔离/负向退出/六配置 CPU 离线/打包 no-toy 测试；全量 1911 passed/1 skipped、覆盖率 92.28%、E2E 24 passed、打包 6 passed、check_layering/check_docs/inventory --check 通过；**S0-A 与 S0-B/C 已通过独立验收（2026-12-28；证据包 `delivery-evidence/S0/review-BC/S0-BC-r3-final-review.md`）；未发版、未交付 S1/完整 AC、未跑真实数据集** | S0-B/S0-C 实测与独立审查（本机项目环境） |
| 2026-12-28 | **S1-M 模型批次（C1–C4，实验性；task-7 初始交付历史）**：新增 `dvisionix.models.spec`（四态连接/旧属性映射/可选钩子）、`Registry` 可选 role 与受控构建守卫、`LAYERS` 原生/组合/适配器、固定 `chain_model`/`shared_tower_model`、既有 FPN/PANet 可选颈链钩子；仅新模型递归 schema；新增 6 个测试文件 100 节点、3 个合成 YAML 样例；新增 ADR-0017、`C-MOD-23`、`C-REG-07`、`DR-MODEL-14`；全量 2011 passed / 1 skipped（628.00s，覆盖率 91.32%）、新增 100 passed、旧聚焦 209 passed、E2E 24 passed、打包 6 passed、ruff/black 通过、layering 197 文件 0 违规、docs/inventory --check 通过；旧 resolved 配置哈希一致、旧模型 state 哈希一致、旧 forward 不调用 spec；**实现交付时待 task-8 独立审查（后续已独立 PASS，见 §3.2 与 task-15 行）；未发版、未交付 S1-D/T/R 或完整 AC、未跑真实数据/完整 GPU 矩阵、未改默认/官方配置**；本条为 task-7 初始交付历史，其后 task-9/task-13 修复与最新计数见后续行 | S1-M 实测（`delivery-evidence/S1/M/implementation/`） |
| 2026-12-28 | **S1-M P2 修复（task-9）与清单同步（task-10）**：修复 FeatureSpec/TensorSpec 方向性/未知证据（source/space、grid、items、value_range 方向包含、value_semantics/normalization unknown、TensorSpec rank/shape/dtype/divisible_by/spatial_rule）与 Concat 任意已支持 dim 的静态推导（只更新拼接轴，非拼接轴冲突/不可推导拒绝）；新增 51 个直接与真实链测试（S1-M 151 passed）；全量非 slow 2035 passed / 1 skipped / 27 deselected（执行者实测，未重跑 slow/覆盖率）；旧路径聚焦 288 passed；inventory 由生成器重生成（仅行号/静态计数与时间戳，无注册键/API 变化）；证据 `delivery-evidence/S1/M/repair/`、`inventory-refresh/` | task-9/task-10 实测 |
| 2026-12-28 | **S1-M 残余 P2 修复（task-13）与验收统计同步**：`check_connection` 在来源/目标 semantic=ANY 时仍按目标已知结构语义与显式字段核验（feature_map stride/num_levels、spatial_tokens prefix/order，UNKNOWN/缺失不判 compatible）；新增 39 个直接与真实链节点（S1-M 190 passed）；全量非 slow 2074 passed / 1 skipped / 27 deselected（执行者实测，未重跑 slow/覆盖率）；旧路径聚焦 288 passed、打包 6 passed；inventory 重生成（静态 `def test_` 1692 / parametrize 106，无注册键/API 变化）；status §3.2 标注 task-7 历史与最新数字；证据 `delivery-evidence/S1/M/repair-r2/` | task-13 实测 |
| 2026-12-28 | **S1-M 状态收尾（task-14）**：将 §2 测试/库规模与 §5 当前门禁改为 task-13 后实测（collect 2102、总 def test 1692、parametrize 106、S1-M 6 文件 88/17/190、库 36,355 行）；§5 pytest 全量/覆盖率仅保留 task-7 历史并明确修复后未复跑、最新仅非 slow；§6 保留 task-7 初始交付并补 task-9/10/13 记录；无源码/配置/测试变更，文档/清单/分层/diff 门禁通过；task-8 最终 verdict 当时待发布（后续 task-15 已回填独立 PASS，见下条） | task-14 实测（`delivery-evidence/S1/M/status-closeout/`） |
| 2026-12-28 | **S1-M 验收状态回填（task-15，仅文档）**：task-8 对 S1-M 获批范围最终 PASS（证据包相对标识 `delivery-evidence/S1/M/review/S1-M-r5-final-review.md`）；仅在 ADR-0017 状态、05-next-stage S1-M 进度句、CHANGELOG 与 status 待审处准确回填独立通过，保留 task-7 全量/覆盖率历史标签、最新非 slow 2074 passed / 1 skipped / 27 deselected 与独立专项 190+288；未改设计条文/代码/配置/测试/生成清单；文档/清单/分层/diff 门禁通过；证据 `delivery-evidence/S1/M/closeout/` | task-15 收尾（`delivery-evidence/S1/M/closeout/`） |
| 2026-12-29 | **S1-D 单一 DVX v2 切换（阶段 B，task-12；未发版，交付时待独立复审）**：`load_spec`/`DVXDataset`/train/`check_dataset`/`convert_dataset` 只接受 v2，v1 spec/reader/下标 `SplitResult`/`scan_samples`/`build_splits`/`scan_labelme`/`scan_folder_per_class` 退出并原地拒读；公开表面保留 `DVXDataset`/`load_spec`/`DVXDatasetSpec` 别名/`SampleRef`/`ClassTable`/解析原语；`split_result` 改 `PartitionManifest`（指纹/ID/隔离校验，不重算）；`source.labelme.*`/`semantics.ignore_index` 语义保留，诊断不入内容指纹；`init_dataset` 只输出 v2（含 stdout 相对 root），`check_dataset`/`convert_dataset` 公共 CLI 切换；四类模板/示例更新；旧测试按意图迁移（旧 559 → 未改写 125 + 重写文件当前 271 + 新 v2 124 + smoke 8 = 528；另 contracts 48），无新 skip/xfail。实测：focused 469 passed、non-slow 2043 passed/1 skipped/27 deselected（146.98s）、full 2070 passed/1 skipped（202.86s）、覆盖 90.72%、打包 6、ruff/black 386 unchanged、layering 208 文件 0 违规、check_docs 0、inventory 496 行、四类公开入口对阶段 A v1 基线逐项 PASS、v1 全入口拒读 PASS、COIL-20/COCO8 公共 API/CLI direct/ref/copy 与 r4 指纹全等、`project/data` 9496 + 3 归档只读 OK；证据 `delivery-evidence/S1/D/cutover/phase_b/` 与阶段 B 报告；本条为 task-12 阶段 B 交付时点记录（后续 task-16 r7 最终 PASS 与 task-20 回填见下行） | 阶段 B 实测（`delivery-evidence/S1/D/cutover/phase_b/`） |
| 2026-12-29 | **S1-D 验收回填与当前统计同步（task-20，仅文档）**：task-16 最终 PASS（r7）仅覆盖获批 A 范围（AC-03 身份/划分/三路子集与 AC-08 例外）；在 ADR-0018、决策索引、docs 索引、05-next-stage、README/AGENTS/CHANGELOG/status、03-data 回填独立通过（不表示完整 AC-03/AC-08、S1-T/R、工业 baseline 或发布）；区分当前 task-19 后 non-slow 2050/1/27、收集 2078、data+smoke 535/含 contracts 583（r7 独立 583）与 task-19 前历史全量 2070/1、90.72%；旧 559 映射更新为 535/583 且顶部 576→583；03-data 补 v1 退出方法/等价入口；未改代码/测试/配置/数据/版本/发布、S0/S1-M 与用户原文；docs/inventory/layering/diff 门禁见 `delivery-evidence/S1/D/closeout/` | task-20 收尾（`delivery-evidence/S1/D/closeout/`） |
