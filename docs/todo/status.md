# 项目状态（全项目唯一「现状数字」来源）

> 状态: 草稿（P0 骨架；P1 事实抽取后补全，P6 加入门禁结果）
> 受众: agent / 维护者
> 更新触发: 每次发布；每批修复合并后；环境或门禁变化时
> 相关: `docs/todo/bugs.md`（待写）、`docs/todo/roadmap.md`（待写）、`docs/architecture/04-quality-gates.md`（待写）

> **规则**：版本、测试数、覆盖率、文件数、组件数、性能数字只允许出现在本文件；其它文档引用本文件，不复制。数字必须标注「来源」（实测命令 / CI 产物 / 文档声称）。

## 1. 版本与发布

| 项 | 值 | 来源 |
|---|---|---|
| 当前版本 | **v2.0.1** | `dvisionix/__init__.py:26`（唯一来源） |
| HEAD | 文档体系重构 P0–P6 提交（P0=`60ed466`；后续 hash 见 `git log`） | `git log`（2026-12-13） |
| 工作区 | 文档体系重构已完成 P0–P6（P7 收尾）；tags `v1.0.0`…`v2.0.1` 共 5 个 | `git status` / `git tag` |
| 最近发布 | v2.0.1（2026-11-20） | `CHANGELOG.md:10` |
| 发布物 | 外层 `/data/lzy/DVisionix/DVisionix-v2.0.1.{bundle,tar.gz}` | 工作区实测 |

## 2. 环境事实（本次会话实测，2026-12-13）

| 项 | 值 | 验证命令 |
|---|---|---|
| 项目 conda 环境 | `/data/lzy/Env/condaEnvs/dvisionix`；Python **3.11.17**；torch **2.14.1+cu130**；CUDA 可用；**7** 张 RTX 5060 Ti | `$ENV/bin/python -V` / `python -c "import torch; ..."` |
| 默认 shell python | **3.14.7**（miniconda），**无 torch / pytest / ruff** | `python -V`、`python -c "import torch"`（ModuleNotFoundError） |
| CLI 入口 | `tools/` 8 个脚本 `--help` 全部可用（在项目环境内） | 逐条执行 `python tools/<x>.py --help` |
| 分层检查 | **197** 个文件；**4** 条登记例外共命中 **20** 次；**0** 违规 | `python tools/check_layering.py` |
| 测试代码规模 | 88 个测试文件；942 个 `def test_`；38 处 parametrize（静态展开 ≈ 1090 收集） | 静态 grep 统计 |
| 文档规模（重构前） | 24 篇 md（顶层 16 + history 8）；8,366 行 | `wc -l` |
| 文档规模（重构后） | `docs/` 下 77 篇 md / 12,676 行（含 archive 9、_plan 2、_templates 8）；**当前文档 58 篇**；目录局部导航 12 个（+根 AGENTS.md）；稳定 ID 309 个（DR 74/ADR 11/BUG 55/TD 33/LIM 20/C 条…） | `find docs -name '*.md' \| wc -l` / `python tools/check_docs.py --json` |
| 库规模 | 197 个 .py / 25,337 行；`tools/` 9 个脚本（8 业务 CLI + `check_docs.py`） | `find ... | wc -l` |
| 注册表规模（**运行时实测**，import 6 个触发模块后） | 13 个 Registry：MODELS 36 / BACKBONES 26 / NECKS 6 / HEADS 83 / LAYERS 58 / DATASETS 23 / TRANSFORMS 40 / TASKS 8 / LOSSES 48 / METRICS 29 / EXPORTERS 2 / OPTIMIZERS 4 / SCHEDULERS 9；合计 **372 条注册 / 190 个唯一实现**（按对象 id 去重） | 项目环境 introspection（2026-12-13 复算） |
| 注册表规模（旧 setup 日志，v1.1.1 时点，仅历史参考） | MODELS 34 / BACKBONES 26 / HEADS 83 / LOSSES 48 / DATASETS 23 / METRICS 29 / TASKS 7 | `/data/lzy/DVisionix/setup_env_install.log` |
| 惰性导入事实 | 仅 `import dvisionix` 时 10 个注册表均为 0；使用注册表前必须 import 对应子模块（`models`/`training`/`data`/`metrics`/`export`） | P1 introspection |

## 3. 测试基线（策略与当前值）

**策略**：测试状态以 CI 产物或本机真实运行输出为准；禁止手写数字。本表区分「本次实测」「文档声称」「静态推算」。

| 基线 | 值 | 状态 |
|---|---|---|
| 本次会话实测（2026-12-13，项目环境） | **1089 passed / 1 skipped / 0 failed（86.76s，全量含 slow 门禁）**；`-m "not slow"` 为 1069 passed / 1 skipped / 20 deselected（58.74s） | `python -m pytest tests -q` |
| 文档声称（v2.0.1，GPU 开发机） | 1089 passed / 1 skipped / 0 failed | ✅ 本次复现一致 |
| CPU CI 静态预期 | ≈ 1075 passed / 15 skipped（5 CUDA + 1 ddp smoke + 1 onnxscript + 8 真实数据） | 静态推算（本机有 GPU，故与上面实测不同） |
| 覆盖率 | 文档声称 91%（门禁 ≥90%，仅 CI 命令行） | 未在本次运行（`--cov` 由 CI 执行） |
| mypy | 本次实测 **140 errors / 47 files**（mypy 2.4.0，信息性、非阻断；旧文档基线 121/39，版本不同） | `mypy`（2026-12-13） |
| ruff / black | ✅ 本次实测全绿（ruff 0.17.0 / black 26.10.1；CI 固定 ruff 0.16.1 / black 26.5.1，版本双源待收口） | `ruff check` / `black --check`（2026-12-13） |

> P6 已验证：`pytest tests -q` ✅、`ruff/black` ✅、`check_layering` ✅、`check_docs` ✅、`gen_docs_inventory --check` ✅；mypy 140/47（信息性）；覆盖率待 CI。

## 4. 已知阻塞与高风险（详见 `docs/todo/bugs.md`，待写）

- **P0 级（静默错误/崩溃）**：DDP 验证标量非全局 + scheduler 各 rank 独立 step；EMA+GPU+resume 设备不匹配；检测/MaskFormer 验证步对 DDP 包装调 `model.decode`；DINO 去噪回归目标 = 噪声框；FCOS assigner 尺度语义（面积 vs 边长）；公开数据集预设 val==train 且 collate 失效；`init_dataset` 分割草稿缺 `__background__`；DDP 下 `export_best_onnx` 多 rank 竞争写；YOLOv9 PGI 辅助头 stride 错位。
- **方法论风险**：真实数据近重复跨 split（同帧多相机/连续帧/跨任务同源）；det 37.9% GT 为自动标注（`pred_score`）；seg `ignore_index=255` 空转且 `__background__` 计入 mIoU。
- **功能缺口**：多任务分类推理/导出缺失；ONNX/TensorRT 运行时未实现（TRT 仅占位）；letterbox/padding 反变换不可表达；公开数据集预设不可用；`DVXDataset` 未注册 `DATASETS`。

## 5. 门禁状态

| 门禁 | 当前状态 | 备注 |
|---|---|---|
| ruff / black | ✅ 全绿 | 见第 3 节 |
| pytest 全量（含 slow） | ✅ 1089 passed / 1 skipped | 项目环境实测 |
| 分层检查 | ✅ 197 文件 / 4 例外 20 命中 / 0 违规 | `tools/check_layering.py` |
| 文档检查 | ✅ 0 错误 0 警告（58 篇当前文档 / 777 链接 / 309 ID / 12 局部导航） | `python tools/check_docs.py` |
| 文档清单漂移 | ✅ `--check` 通过（459 行，`docs/contracts/_inventory.md`） | `python tools/gen_docs_inventory.py --check` |
| 打包契约 | ✅ 含在全量 pytest 中通过（slow 门禁） | `pytest tests -q` |
| 发布门禁 | 现状：打 tag 直接发布，无测试依赖、无版本一致性校验（待修，见 `TD`） | 代码事实 |

## 6. 更新记录

| 日期 | 变更 | 依据 |
|---|---|---|
| 2026-12-13 | 建档：P0 骨架 + 环境/规模/基线策略 | 本次会话 P0 实测 |
| 2026-12-13 | P1 事实抽取完成（注册表 372/190、101 处引用、70 条规则候选）；P2 核心文档完成（6 域 30+ 篇） | 本次会话 P1/P2 |
| 2026-12-13 | P3 用户指南 15 篇 + README 重写；P4 局部导航 12 个 + 历史归档迁移（`docs/history/` → `docs/archive/`）；P5 引用迁移（CodePlan 退役，42 文件注释改为 ADR/DR） | P3–P5 |
| 2026-12-13 | P6 收口：`tools/check_docs.py` 全绿、`tools/gen_docs_inventory.py` 生成 459 行清单、CI 接入两项文档门禁；全量测试 1089 passed / 1 skipped；ruff/black/layering 全绿 | P6 实测 |
