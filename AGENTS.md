# DVisionix — Agent 入口

> 本文件是 agent 进入本仓库的**唯一入口**；人类请从 [README.md](README.md) 开始。
> 项目版本：v2.1.0（唯一来源 `dvisionix/__init__.py`，2027-01-01 本地发布）；文档地图：[docs/README.md](docs/README.md)；当前状态与已知缺陷：[docs/todo/status.md](docs/todo/status.md)。
> 本文件只放「每次进入仓库必须知道的事」，细节一律在 `docs/` 中，不在此重复。

## 1. 一分钟认识项目

- DVisionix 是**配置驱动 + 注册表插件化**的 PyTorch 视觉算法工具箱：分类 / 目标检测 / 语义分割 / 路由式多任务分类 / SimCLR / 线性评估；组件覆盖骨干-颈部-头-检测器-损失-指标-任务-回调。
- 代码分层（依赖自上而下）：`config`+`registry` → `data` → `models` → `training` / `metrics` / `inference` / `export`；S1-T 的显式扩展契约 `dvisionix.extensions` 位于共享层、共享训练/评估装配 `dvisionix.assembly` 位于组合层；入口脚本在 `tools/`。
- 真实使用场景：汽车外观工业检测（`/data/lzy/DVisionix/project/data` 下 4 套数据，**仓库外、只读**）。
- 当前健康度：单卡训练链路可用；**v2.1.0 已完成本地发布**（2027-01-01；tag `v2.1.0`；未 push/未上传 PyPI），整合 S2 模型包 v1 与独立 Python ORT 运行端（五类代表任务；获批范围最终独立验收 task-71 PASS；详见 [CHANGELOG.md](CHANGELOG.md) 的 2.1.0 段）；此前 **v2.0.3 已完成本地发布**（2026-12-29；tag `v2.0.3`；未 push/未上传 PyPI），整合 S0 测试模型清理与默认配置切换、S1-M 模型规格/组合、S1-D 单一 DVX v2、S1-T 显式任务扩展、S1-R 图像检索 R1/R2，以及原 v2.1 候选的 P2 18 条修复（见 [CHANGELOG.md](CHANGELOG.md) 的 2.0.3 段）；**含 breaking changes**（`dvisionix.models.toy` 与旧注册退出、DVX v1 拒读、DDP 采样/RNG、EMA、`one_cycle`、MaskFormer/Mask2Former 语义、全景 SQ、多标签指标、infer/导出与配置校验等，见 ADR-0015/0017/0018/0019/0020）；此前 v2.0.2（2026-12-14，P0 10 条 + P1 27 条修复）已发布；剩余已登记缺陷 `BUG-056`…`BUG-082`（27 条：P1 8 / P2 19，open、待排期，暂缓修复，见 `docs/todo/bugs.md` §5）；真实数据 baseline 仍未完成（默认 spec 未启用治理配置，见 [real-data-audit.md](docs/todo/real-data-audit.md)，治理与 `RM-v2.1-09` 已暂缓）；**S2 模型包/独立运行端（2026-12-31 起实施；已随 v2.1.0 本地发布）**（切片 1 分类/检索已实现并自测、补充审查 task-61 PASS（仅切片 1）；切片 2 检测/分割/多任务实现与执行者自测已交付（运行端 **351 passed**（task-68 后；历史 task-55 330、task-66 343）；构包器 **192 passed**（task-67 后；历史 task-64 142）+ 主打包 **7 passed**，构包链测试用 stub verify），task-65 提前审查 **NEEDS_CHANGES**（1 P1 + 3 P3）→ task-66/67/68 修复 → task-69 差异复审 **PASS（仅 task-66/67 修复范围）**，P3-3 由 task-70 修复；独立 PT 参考 task-63 已完成校验；真实五类干净环境 task-59 已完成（最终 wheel `05f12035…3692`、7 个真实包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14、性能仅观测；未验证项见报告）；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，结论 PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`）**；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权），见 [ADR-0021](docs/decisions/0021-model-package-runtime.md) 与 `docs/todo/status.md` §3.7）；改动前先查 `docs/todo/`。

## 2. 环境与常用命令

> ⚠️ 本机默认 shell 的 `python` 可能不是项目环境（无 torch）。所有命令必须在项目 conda 环境内执行。

```bash
conda activate dvisionix       # 或：export PATH=/data/lzy/Env/condaEnvs/dvisionix/bin:$PATH
python -V                      # 期望 3.10+；本机项目环境为 3.11.17 / torch 2.14.1+cu130
pip install -e .[dev,full]     # 首次安装
```

| 目的 | 命令 |
|---|---|
| 冒烟训练（合成数据） | `python tools/train.py --config configs/classification/demo_synthetic.yaml --work-dir /tmp/dvx_smoke --force` |
| 真实数据训练（DVX） | `python tools/train.py --config configs/examples/dvx_detection.yaml --cfg-options data.spec=/abs/path/dvx_dataset.yaml --work-dir /tmp/dvx_det --force` |
| 多卡（torchrun） | `torchrun --nproc_per_node=2 tools/train.py --config <cfg> --devices 0,1` |
| 推理 | `python tools/infer.py --config <cfg> --checkpoint <best.pt> --input <dir> --output <dir> --trusted` |
| ONNX 导出 + 校验 | `python tools/export.py --config <cfg> --checkpoint <best.pt> --output /tmp/model.onnx --verify --trusted` |
| 独立全量复评 | `python tools/evaluate.py --config <cfg> --checkpoint <path> [--trusted] [--plugin <module|file>]`（默认安全权重；完整 Trainer checkpoint 需 `--trusted`） |
| 数据体检 | `python tools/check_dataset.py --spec <dvx_dataset.yaml> --split-preview` |
| 数据转换（v2） | `python tools/convert_dataset.py --spec <dvx_dataset.yaml> --out <new dir> --mode reference\|copy [--report <file>]` |
| 全量测试 | `python -m pytest tests -q` |
| 快速测试（跳过 slow） | `python -m pytest tests -q -m "not slow"` |
| 门禁专项 | `python -m pytest tests/test_architecture tests/test_model_contracts.py tests/test_e2e_configs.py -q` |
| 静态检查 | `ruff check dvisionix tools tests` 与 `black --check dvisionix tools tests` |
| 类型检查（信息性） | `mypy`（基线见 `docs/todo/status.md`，当前非阻断） |
| 分层检查 | `python tools/check_layering.py` |
| 文档检查 | `python tools/check_docs.py`（CI 已接入 quality job） |
| API 清单生成/漂移检查 | `python tools/gen_docs_inventory.py` / `python tools/gen_docs_inventory.py --check`（CI 已接入 test job） |
| 打包契约 | `python -m pytest tests/test_packaging.py -q` |
| S2 构包（源码侧；五类已实现；获批范围最终独立验收 PASS（task-71）） | `DVX_RUNTIME_PYTHON=/path/to/clean-venv/bin/python python tools/build_model_package.py --config <cfg> --checkpoint <pt> --output <new-dir> --classes <classes.json>`（前四类 `--classes` 必填、检索禁传；输出须不存在；完整 Trainer checkpoint 才加 `--trusted`；需干净运行端 venv 已装同版本 `dvx-runtime`；构包链测试用 stub verify 自测，真实干净环境证据由 task-59 完成） |
| S2 运行（干净 venv，无 torch；获批范围最终独立验收 PASS（task-71）） | `python -m dvx_runtime describe\|verify\|predict <package> [--batch-size 4] [--tasks ...] [--output out.json]`（五类已实现并执行者自测 **351 passed**；真实五类干净环境 task-59 已完成（未验证项见报告）；task-65 NEEDS_CHANGES → task-66/67/68 修复 → task-69 差异复审 PASS（仅 task-66/67 范围），P3-3 由 task-70 修复；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置）**；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）） |

- 训练产物默认在代码库外：`~/dvisionix_runs/<experiment>/<时间戳>-<配置哈希>/`（可用 `--work-dir` / `DVISIONIX_WORK_DIR` 覆盖）。
- 完整 Trainer checkpoint 含非张量状态，`infer.py` / `export.py` 必须显式 `--trusted`。

## 3. 目录地图与必读文档

| 路径 | 职责 | 局部导航 |
|---|---|---|
| `dvisionix/` | 库本体（config/registry/data/models/training/metrics/inference/export/utils） | `dvisionix/AGENTS.md` |
| `tools/` | CLI：train / infer / export / init_dataset / check_dataset / convert_dataset / evaluate / retrieval / benchmark / hparam_search / check_layering / build_model_package（S2） | `tools/AGENTS.md` |
| `tests/` | pytest 用例与门禁 | `tests/AGENTS.md` |
| `runtime/python/` | 独立 `dvx-runtime` 发行物（`dvx_runtime`；不进入 `dvisionix*`、不参与主包构建；S2 五类已实现并执行者自测 **351 passed**；真实五类干净环境证据 task-59 已完成；task-65 NEEDS_CHANGES → task-66/67/68 修复 → task-69 差异复审 PASS（仅 task-66/67 范围）；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置）**；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）） | `runtime/python/README.md`、`runtime/python/AGENTS.md` |
| `configs/` | 官方配置 / DVX 模板 | `configs/AGENTS.md` |
| `docs/` | 文档体系（架构/契约/规则/决策/指南/待办/归档） | [docs/README.md](docs/README.md) |
| `project/data/` | 真实数据（**只读、不入库**） | — |

**必读顺序**（改代码前）：[docs/README.md](docs/README.md) → `docs/contracts/00-conventions.md` → `docs/domain/README.md` → `docs/todo/status.md`。

**下一阶段实施交接**：先读[需求基线](docs/requirements.md)与[目标架构及工作包](docs/architecture/05-next-stage.md)，按 REQ/AC 追踪；只维护新 DVX、测试模型退出正式库是目标范围，C++ 仅规划。**S1-D 单一 v2 切换已实现（ADR-0018；获批 A 范围已独立通过：AC-03 身份/划分/三路子集与 AC-08 例外，证据包 `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md`）**：旧 v1 DVX 规格/reader/下标 `SplitResult` 已退出并原地拒读（无兼容层），`project/data` 仍为只读 v1。**S1-T 显式任务扩展已独立通过获批范围（ADR-0019；S1-T / AC-01 已批准范围，task-22 最终 PASS，证据包 `delivery-evidence/S1/T/review/S1-T-r2-task23-final-review.md`）**：新增 `--plugin`、`dvisionix.extensions`/`assembly`、`tools/evaluate.py`、`extensions.json` 来源校验与全量复评；r1 两项 P2 已关闭；扩展仅单设备、当前不执行扩展 predict/export；不表示完整 AC、S1-R、真实数据/工业效果或发布通过。**S1-R 图像检索（2026-12-29，随 v2.0.3 发布；ADR-0020）**：R1 与 R2 已按获批范围独立通过（task-29 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`；R1 报告 `delivery-evidence/S1/R/review/S1-R-r1-final-review.md`）；R1 覆盖内置受信 `retrieval`/`embedding_model`、v2 身份/协议、三套指标/校准、精确四函数/CLI 与受信内置向量 ONNX；R2 覆盖 `identity_batch`、`metric`/`joint`（batch-hard `1-cos`、联合加权、单次编码）与训练侧 `ignore_pair`。**仅 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04 获批范围通过**；不表示完整 AC-07、C++/DAG/向量数据库/S2、GPU/DDP、训练内自动导出、真实数据效果或发布通过。**S2 模型包与独立 Python ORT 运行端（2026-12-31 起实施；已随 v2.1.0 本地发布；ADR-0021）**：按负责人确认的 `S2-CONTRACT-REVIEW.md` v2（模型包/结果 schema v1）新增独立 `dvx-runtime`、只读模型包 v1 与 `tools/build_model_package.py`；切片 1（分类/检索）已实现并自测、补充审查 task-61 PASS（仅切片 1，不替代最终验收）；切片 2（检测/分割/多任务）实现与执行者自测已交付（运行端 **351 passed**（task-68 后；历史 task-55 330、task-66 343）；构包器 **192 passed**（task-67 后；历史 task-64 142）+ 主打包 **7 passed**，构包链测试用 stub verify），task-65 提前审查 **NEEDS_CHANGES**（1 P1 + 3 P3）→ task-66/67/68 修复 → task-69 差异复审 **PASS（仅 task-66/67 修复范围）**，P3-3 由 task-70 修复；独立 PT 参考 task-63 已完成校验（校验 passed、11 边界用例 passed；旧 PT 一处 FP32 同分顺序差异按契约记录）；真实五类干净环境 task-59 已完成（最终 wheel `05f12035…3692`、7 个真实包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14、性能仅观测；未验证项见报告）；task-60 与 task-70 文档/清单/门禁收尾完成（执行者）；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`）**；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）；不表示 S2 完成、完整 AC-07、Windows/C++/GPU/TensorRT、真实数据效果或发布通过。先读 [S2 契约](docs/contracts/11-model-package-runtime.md)、[ADR-0021](docs/decisions/0021-model-package-runtime.md)、[部署指南](docs/guides/13-export-deployment.md) §7 与 [status §3.7](docs/todo/status.md)。对照现行契约与路线图，勿将设计/批次实现当作完整验收或越过停手条件的授权。

按改动类型查文档：

| 你要改 | 先读 |
|---|---|
| 模型 / layer / loss / 检测器 | `docs/contracts/04-models.md` + `docs/domain/model-dev-rules.md` + `docs/domain/coordinates-and-masks.md` |
| 数据 / DVX v2 / transforms | `docs/contracts/03-data.md` + `docs/domain/data-semantics.md` + `ADR-0018` |
| 训练 / 回调 / DDP / checkpoint | `docs/contracts/05-training.md` + `docs/domain/training-semantics.md` |
| 显式任务扩展 / 插件 / 全量复评 | `docs/contracts/05-training.md`（`C-TRAIN-17`）+ `docs/contracts/02-registry.md`（`C-REG-08`）+ `ADR-0019` + `docs/guides/07-custom-tasks.md` §10 |
| 检索任务 / 向量模型 / 索引 / 向量导出 | `docs/contracts/10-retrieval.md` + `ADR-0020` + `docs/guides/16-retrieval.md` |
| 配置 / schema / CLI | `docs/contracts/01-config.md` + `docs/contracts/09-tools-cli.md` + `docs/domain/config-semantics.md` |
| 指标 / 日志 / 产物 | `docs/contracts/06-metrics.md` + `docs/domain/artifact-contract.md` |
| 推理 / 导出 | `docs/contracts/07-inference.md` + `docs/contracts/08-export.md` |
| S2 模型包 / 独立运行端 / 构包器 | `docs/contracts/11-model-package-runtime.md` + `docs/decisions/0021-model-package-runtime.md` + `docs/guides/13-export-deployment.md` §7 + `docs/todo/status.md` §3.7 |
| 文档体系 | [docs/README.md](docs/README.md) + `docs/_templates/` |
| 历史决策 | `docs/decisions/README.md` |

## 4. 硬性工程约束（违反 = 返工）

1. **分层依赖 R1-R3** 由 `tools/check_layering.py` 机器检查；新增例外先登记 `docs/architecture/layers.yaml`，再改代码（规则：`DR-MODEL-01`）。
2. **新组件必须成套交付**：注册（Registry）+ 可运行配置 + 测试 + 契约更新 + `docs/todo` 状态（`DR-MODEL-02`）。
3. **public API / 行为 / 指标口径变更**必须同步：`CHANGELOG.md` + 一条 ADR + 对应 `docs/contracts/` + `docs/todo`（`DR-DOC-01`）。
4. **版本号唯一来源** `dvisionix/__init__.py`；禁止手改 `pyproject.toml` 版本。
5. **`project/data/` 只读**；数据、训练产物、大文件不入库；训练工作目录必须在代码库外。
6. **不得绕过契约/schema 校验**；不得删除测试；新增 `skip/xfail` 必须在用例里写明原因并登记。
7. **指标 / loss / 标签语义变更属高风险**（见第 5 节），必须先停手。
8. 代码注释引用规则用稳定 ID（`DR-xxx` / `C-xxx` / `ADR-xxxx`），不得引用文档章节号。
9. 新增 / 移动 / 删除文档必须登记 `docs/README.md` 索引并填写「更新触发」。
10. 提交信息格式：`type(scope): 中文摘要`（与历史一致；type ∈ feat/fix/docs/test/chore/refactor/perf/release）。

## 5. 高风险停手条件（必须由人决策，不得自行推进）

- 破坏公开 API、checkpoint schema、ONNX 导出契约或配置格式；
- 改变指标 / loss / 标签语义（历史实验不可比）；
- 改动 DDP / AMP / resume / workdir 等训练核心路径；
- 删除或改名注册组件、配置文件、DVX schema、数据目录布局；
- 发布 / tag、PyPI、依赖大版本升级、新增重量级依赖；
- 与 `docs/contracts/` 或 `docs/domain/` 冲突且无法用 ADR 解释；
- 性能回归超过 10%，或测试基线下降；
- 本机无法复现的失败（缺 GPU / 缺数据）需要改变验证策略；
- 安全、隐私、许可证问题。

## 6. PR 前检查清单

- [ ] 在项目环境中 `ruff check dvisionix tools tests` 与 `black --check dvisionix tools tests` 全绿
- [ ] 相关测试通过；能跑则跑全量 `pytest tests -q`
- [ ] `python tools/check_layering.py` 与 `python tools/check_docs.py` 通过；改代码后 `python tools/gen_docs_inventory.py --check` 通过
- [ ] 契约 / 规则 / ADR / TODO / CHANGELOG 已同步（见第 4 节第 1–3、9 条）
- [ ] 新增文档已登记索引并填「更新触发」
- [ ] `git status` 无未跟踪产物 / 数据 / 大文件
- [ ] 版本号未手改；提交信息合规
- [ ] 若命中第 5 节任一条件：已停止并留下决策记录 / 待确认说明
