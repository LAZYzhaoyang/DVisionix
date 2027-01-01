# DVisionix

**配置驱动 + 注册表插件化的 PyTorch 计算机视觉算法工具箱**：分类 / 目标检测 / 语义分割 / 路由式多任务分类 / 自监督与线性评估，组件覆盖骨干-颈部-头-检测器-损失-指标-任务-回调。

> 面向个人科研与工程实践：所有组件经统一注册表「注册即用」，用 YAML 组装训练流程，无需修改训练循环。
> 当前版本 **v2.1.0**（2027-01-01，本地发布；S2 模型包 v1 与独立 Python ORT 运行端；无 breaking changes）；完整版本历史见 [CHANGELOG.md](CHANGELOG.md)。

## 核心特性

- **配置驱动 + 统一注册表**：模型 / 骨干 / 颈部 / 头 / 检测器 / 损失 / 指标 / 数据集 / 任务 / 回调均可在 YAML 中按名构建，支持 `_base_` 继承与 `--cfg-options` 覆盖。
- **Task/Trainer 解耦**：任务逻辑（训练步/验证步/优化器/指标）封装在 `BaseTask`，通用 `Trainer` 执行循环；自定义任务/组件可通过注册表扩展，无需改训练代码。
- **显式任务扩展（S1-T，S1-T / AC-01 已批准范围已独立通过）**：仓库外任务可通过 `--plugin` 或 Python `load_plugins` 显式授权，声明动作、类别/批次/采样策略与评价器；共享装配 `train_from_config`/`evaluate_from_config` 与新增 `tools/evaluate.py` 支持无类别数、非 `image` batch 的任务训练、恢复与独立全量复评。扩展仅单设备，来源只跟踪插件入口文件（证据包 `delivery-evidence/S1/T/review/S1-T-r2-task23-final-review.md`；详见 [ADR-0019](docs/decisions/0019-s1t-explicit-task-extensions.md) 与[自定义任务指南](docs/guides/07-custom-tasks.md) §10）。
- **三级契约校验**：任务↔模型能力、任务↔数据 `data_type`、batch 必需字段三级校验，错配在训练开始前给出可操作提示。
- **数据层 DVX v2 标准**：一个根目录 + 一份 `version: 2` 的 `dvx_dataset.yaml` 覆盖分类 / LabelMe 检测与语义分割 / 路由多任务分类，切分非破坏（`group_ratio` / `source` / 指纹 `manifest`），配套 `init_dataset` 草稿、`check_dataset` 只读体检与 `convert_dataset` 独立转换（reference/copy）；旧 v1 规格明确拒读、不双读/不迁移（[ADR-0018](docs/decisions/0018-single-dvx-v2-switch.md)）。
- **训练工程**：AMP、梯度累积、DDP（单机多卡）、完整状态断点续训、EMA/早停/checkpoint 回调、工作目录默认隔离在代码库外；可选 `torch.compile` 与 `channels_last`。
- **推理链路**：`PreprocessSpec` / `PreprocessPipeline` 复用验证期预处理，统一 `Results` 把几何量反变换回原图坐标，分类/检测/分割三任务 `Predictor` + `tools/infer.py` CLI。
- **可扩展导出**：`BaseExporter` / `EXPORTERS` / `ExportResult` 导出体系，ONNX（trace / dynamo）导出 + 一致性校验 + `<output>.json` sidecar；TensorRT 为扩展点占位。
- **独立模型包与 Python ORT 运行端（S2，2026-12-31 起；获批范围最终独立验收 PASS（task-71，reviewer-6，2027-01-01；0 P0/P1/P2；3 项 P3 由 lead 记录处置）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权））**：按已批准 S2 契约 v2（模型包/结果 schema v1）新增独立 `dvx-runtime` wheel、只读模型包 v1 与 `tools/build_model_package.py`；切片 1（分类/检索）已实现并自测、补充审查 task-61 PASS（仅切片 1）；切片 2（检测/分割/多任务）实现与执行者自测已交付（运行端 **351 passed**（task-68 后；历史 task-55 330、task-66 343）；构包器 **192 passed**（task-67 后；历史 task-64 142）+ 主打包 **7 passed**，构包链测试用 stub verify），切片 2 提前独立审查 task-65 **NEEDS_CHANGES**（1 P1 + 3 P3）→ task-66/67/68 修复 → task-69 差异复审 **PASS（仅 task-66/67 修复范围）**，P3-3 由 task-70 修复；独立 PT 参考 task-63 已完成校验；真实五类干净环境 task-59 **已完成**（最终 wheel `05f12035…3692`、7 个真实包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14、性能仅观测；未验证项见报告）；不进入主包依赖/默认安装/发布流程，不改旧导出/推理/检索（[ADR-0021](docs/decisions/0021-model-package-runtime.md)、[S2 契约](docs/contracts/11-model-package-runtime.md)、[部署指南](docs/guides/13-export-deployment.md) §7）。
- **工具与门禁**：超参搜索、性能基准、分层检查（`check_layering`）、文档检查（`check_docs`），pytest 分层 markers 与 CI 质量门禁。

## 安装

```bash
git clone https://github.com/LAZYzhaoyang/DVisionix.git
cd DVisionix

# 1) 创建并激活环境（Python >= 3.10，推荐 3.11）
conda create -n dvisionix python=3.11 -y
conda activate dvisionix

# 2) 安装 PyTorch（按你的 CUDA 版本选择；CPU 环境可去掉 cuda 参数）
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia -y

# 3) 安装 DVisionix
pip install -e .[dev,full]
```

可选依赖按需安装：`pip install -e .[export]`（ONNX 导出与校验）、`.[models]`（timm 骨干）、`.[datasets]`、`.[coco]`、`.[metrics]`。依赖与版本元数据的唯一来源是 `pyproject.toml`。

- 平台注意事项（含 Windows `DLL load failed` 处理）与完整安装说明见 [docs/guides/01-installation.md](docs/guides/01-installation.md)。
- 本机默认 shell 的 `python` 可能不是项目环境：所有命令必须在已激活的项目环境内执行，否则 `import torch` 会失败。

## 三条快速命令

以下命令均使用合成数据，无需准备真实数据集；产物一律落在代码库外。

```bash
# 1) 训练（分类合成数据；产物在 --work-dir 下的 <experiment>/<run-id>/）
python tools/train.py --config configs/classification/demo_synthetic.yaml \
  --work-dir /tmp/dvx_train --force

# 2) 推理（完整 Trainer checkpoint 必须加 --trusted；<run-id> 换成上一步日志打印的实际目录名）
python tools/infer.py --config configs/classification/demo_synthetic.yaml \
  --checkpoint /tmp/dvx_train/demo_synthetic_cls/<run-id>/checkpoints/best.pt \
  --input <图片目录> --output /tmp/dvx_infer --trusted --save-vis

# 3) 导出 ONNX 并做 PyTorch 一致性校验（同时写出 /tmp/cls.onnx.json sidecar）
python tools/export.py --config configs/classification/demo_synthetic.yaml \
  --checkpoint /tmp/dvx_train/demo_synthetic_cls/<run-id>/checkpoints/best.pt \
  --output /tmp/cls.onnx --verify --trusted
```

用真实数据：先用 `tools/init_dataset.py` 生成 **v2** DVX 规格草稿、`tools/check_dataset.py` 体检（可选 `tools/convert_dataset.py` 转独立标准集），再改配置里的 `data.spec` 训练。注意仓库外 `project/data` 四套 spec 仍是 v1，切换后不能直接用于 v2 训练/体检（只读保留，需按 v2 重写）。完整流程见 [快速开始](docs/guides/02-quickstart.md) / [数据指南](docs/guides/04-datasets.md) / [训练指南](docs/guides/05-training.md) / [推理](docs/guides/12-inference.md) / [导出部署](docs/guides/13-export-deployment.md)。

## 文档地图

| 入口 | 内容 |
|---|---|
| [AGENTS.md](AGENTS.md) | agent 进入仓库的唯一入口：环境、常用命令、目录地图、硬约束、停手条件、PR 清单 |
| [docs/README.md](docs/README.md) | 全项目文档地图：每篇文档的受众、内容与更新触发条件，以及文档维护规则 |
| [下一阶段需求基线](docs/requirements.md) | 架构设计入口：已确认的模型组合、任务扩展、数据、推理与部署目标及验收场景；不是现有能力清单 |
| [下一阶段架构与实施交接](docs/architecture/05-next-stage.md) | 实现团队入口：模块边界、检索优先的工作包、验收矩阵及暂缓范围；不代表当前版本已支持 |
| [用户指南](docs/guides/) | [安装](docs/guides/01-installation.md) · [快速开始](docs/guides/02-quickstart.md) · [配置](docs/guides/03-configuration.md) · [数据](docs/guides/04-datasets.md) · [训练](docs/guides/05-training.md) · [检索](docs/guides/16-retrieval.md) · [推理](docs/guides/12-inference.md) · [导出](docs/guides/13-export-deployment.md) · [指标与日志](docs/guides/14-metrics-and-logging.md) · [排障](docs/guides/15-troubleshooting.md) |
| [契约 docs/contracts/](docs/contracts/README.md) | 各模块公开 API 契约（`C-*`）：改代码前必须遵守的边界 |
| [S2 模型包与独立运行端（获批范围最终独立验收 PASS，task-71）](docs/contracts/11-model-package-runtime.md) | 只读模型包 v1 与独立 `dvx-runtime` 的契约/ADR/指南/状态（切片 1 分类/检索已实现并自测、补充审查 task-61 PASS（仅切片 1）；切片 2 检测/分割/多任务实现与执行者自测已交付（运行端 **351 passed**（task-68 后；历史 330/343）；构包器 **192 passed**（task-67 后；历史 142）+ 主打包 7 passed，构包链测试用 stub verify），task-65 NEEDS_CHANGES → task-66/67/68 修复 → task-69 差异复审 PASS（仅 task-66/67 范围），P3-3 由 task-70 修复；真实五类干净环境 task-59 已完成；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）） |
| [领域规则 docs/domain/](docs/domain/README.md) | 隐性契约与领域规则（`DR-*`）：坐标/数据/训练/产物语义 |
| [架构 docs/architecture/](docs/architecture/00-overview.md) | 系统边界、模块地图、数据流、训练运行时、质量门禁 |
| [决策 docs/decisions/](docs/decisions/README.md) | ADR：为什么这样定（只增不改） |
| [待办 docs/todo/](docs/todo/README.md) | 当前缺陷（`BUG-*`）、技术债（`TD-*`）、未实现能力（`LIM-*`）、路线图与状态 |
| [归档 docs/archive/](docs/archive/README.md) | 历史快照（只读，**不作为当前依据**） |

## 当前状态与已知风险

- 当前健康度、环境事实与测试基线以 [docs/todo/status.md](docs/todo/status.md) 为**全项目唯一来源**；本文件不复制数字。
- 已知缺陷与规避方式见 [docs/todo/bugs.md](docs/todo/bugs.md)；明确未实现的能力边界见 [docs/todo/unimplemented.md](docs/todo/unimplemented.md)；技术债见 [docs/todo/tech-debt.md](docs/todo/tech-debt.md)。
- 概览：单卡训练链路可用；**v2.1.0 已完成本地发布**（2027-01-01；tag `v2.1.0`；未 push/未上传 PyPI；整合 S2 模型包 v1 与独立 Python ORT 运行端（五类代表任务；获批范围最终独立验收 task-71 PASS），详见 [CHANGELOG.md](CHANGELOG.md) 的 2.1.0 段）；此前 **v2.0.3 已完成本地发布**（2026-12-29；tag `v2.0.3`；未 push/未上传 PyPI；整合 S0、S1-M/D/T/R 与 P2 18 条，详见 [CHANGELOG.md](CHANGELOG.md) 的 2.0.3 段）；此前 **v2.0.2 正确性收口已发布**（2026-12-14，P0 10 条 + P1 27 条修复；逐条验收见 [docs/todo/bugs.md](docs/todo/bugs.md)，语义变更见 [ADR-0012](docs/decisions/0012-v2.0.2-correctness-fixes.md) / [ADR-0013](docs/decisions/0013-v2.1-p1-correctness-fixes.md)）；**P2 18 条修复已随 v2.0.3 发布**（原 v2.1 批次，见 [ADR-0015](docs/decisions/0015-v2.1-p2-correctness-fixes.md) 与 [CHANGELOG.md](CHANGELOG.md) 的 `[2.0.3]` 段），含 breaking 行为变更（MaskFormer/Mask2Former 语义输出、DDP 采样/RNG、EMA/one_cycle、全景指标、多标签指标、infer 输出与 Results schema、自定义归一化等），升级或对比历史实验前必读；剩余已登记缺陷为 2026-12-15 新排查的 27 条（P1 8 / P2 19，含 LinearEval DDP、EMA 跨模式、YOLOv10 空 GT 等，状态 open、待排期，见 [docs/todo/bugs.md](docs/todo/bugs.md) §5）；真实数据 baseline 尚未完成——历史 v1 spec 未启用 `splits.group_by`/`parse.labelme.pred_score_min`/分割 `exclude_background`，仍不能宣称 baseline 可信，治理配置与 `RM-v2.1-09` 已暂缓（见 [docs/todo/real-data-audit.md](docs/todo/real-data-audit.md)）。多卡（DDP）验证/检测/MaskFormer 等 P0 级缺陷已修复，但 P2 工程项带来多卡采样/验证口径变化（`drop_last` 等，见 ADR-0015）；真实数据链路的方法学保护（伪标签过滤、group 感知切分、排除背景类）需按指南显式开启；GPU / DDP / AMP 在 CPU-only CI 中零覆盖，相关结论必须以真机验证为准。**S1-D 单一 DVX v2 切换（2026-12-29，随 v2.0.3 发布；[ADR-0018](docs/decisions/0018-single-dvx-v2-switch.md)）**：公开 DVX 读取/切分/CLI/模板/测试/文档只保留 `version: 2`；v1 spec 与下标 `SplitResult` 退出、旧格式原地拒读（无兼容层），`project/data` 只读且仍是 v1；四类公开入口装配与损失反传已由确定性样例验证；S1-D 获批 A 范围（AC-03 身份/划分/三路子集与 AC-08 例外）已独立通过（2026-12-29，证据包 `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md`），不表示完整 AC-03/AC-08、S1-T/R、真实数据 baseline 或发布已批准。**S1-T 显式任务扩展（2026-12-29，随 v2.0.3 发布；[ADR-0019](docs/decisions/0019-s1t-explicit-task-extensions.md)）**：新增显式插件任务、共享装配与独立全量复评；**S1-T / AC-01 已批准范围已通过 task-22 最终独立审查（r2，2026-12-29，证据包 `delivery-evidence/S1/T/review/S1-T-r2-task23-final-review.md`；r1 两项 P2 关闭）**，不表示完整 AC、S1-R、真实数据/工业效果或发布通过；扩展仅单设备、当前不执行扩展 predict/export。**S1-R 图像检索（2026-12-29，随 v2.0.3 发布；[ADR-0020](docs/decisions/0020-s1r-retrieval.md)）**：R1+R2 已按获批范围独立通过（task-29 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`；R1 报告 `delivery-evidence/S1/R/review/S1-R-r1-final-review.md`）。R1 覆盖内置受信 `retrieval`/`embedding_model`、精确四函数/CLI、三套指标与独立校准、受信内置向量 ONNX/ORT；R2 覆盖 `identity_batch` P×K 训练采样、`supervised`/`metric`/`joint`（batch-hard `1-cos`）与训练 `ignore_pair`。**仅 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04 获批范围通过**；不表示完整 AC-07、C++/DAG/向量数据库/S2、GPU/DDP、训练内自动导出、真实数据效果或发布通过。**S2 模型包与独立 Python ORT 运行端（2026-12-31 起实施；已随 v2.1.0 本地发布；[ADR-0021](docs/decisions/0021-model-package-runtime.md)）**：按负责人确认的 S2 契约 v2（模型包/结果 schema v1）新增独立 `dvx-runtime`、只读模型包 v1 与 `tools/build_model_package.py`；切片 1（分类/检索）已实现并交付执行者自测证据、补充审查 task-61 PASS（仅切片 1，不替代最终验收）；切片 2（检测/分割/多任务）实现与执行者自测已交付（运行端 **351 passed**（task-68 后；历史 330/343）；构包器 **192 passed**（task-67 后；历史 142）+ 主打包 7 passed，构包链测试用 stub verify），切片 2 提前独立审查 task-65 **NEEDS_CHANGES**（1 P1 + 3 P3）→ task-66/67/68 修复 → task-69 差异复审 **PASS（仅 task-66/67 修复范围）**，P3-3 由 task-70 修复；独立 PT 参考 task-63 已完成校验；真实五类干净环境 task-59 已完成（最终 wheel `05f12035…3692`、7 个真实包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14、性能仅观测；未验证项见报告）；task-60 与 task-70 文档/清单/门禁收尾完成（执行者）；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`）**；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）；不表示 S2 完成、完整 AC-07、Windows/C++/GPU/TensorRT、真实数据效果或发布通过。开始新工作前先读 `docs/todo/`。

## 版本说明

- **v2.1.0（当前版本，2027-01-01；本地发布）**：整合 S2 模型包 v1 与独立 Python ORT 运行端 `dvx-runtime`（五类代表任务：分类、检测、分割、多任务、检索；获批范围最终独立验收 task-71 PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置）；未 push、未上传 PyPI/GitHub、未重建 wheel；**不表示 S2 完成、完整 AC-07 或可发布**；真实数据 baseline 与 `RM-v2.1-09` 仍暂缓，S3/S4 未启动。详见 [CHANGELOG](CHANGELOG.md) 的 2.1.0 段与 [ADR-0021](docs/decisions/0021-model-package-runtime.md)。
- **v2.0.3（2026-12-29；本地发布）**：整合 S0 测试模型退出与默认配置切换、S1-M 模型规格/组合、S1-D 单一 DVX v2、S1-T 显式任务扩展、S1-R 图像检索 R1/R2，以及原 v2.1 候选的 P2 18 条正确性修复。**含 breaking changes**（Toy 注册退出、DVX v1 拒读、DDP 采样/RNG/EMA/one_cycle、MaskFormer/Mask2Former 语义、全景 SQ、多标签指标、自定义归一化、infer/导出与配置校验等），升级前必读 [CHANGELOG](CHANGELOG.md) 的 2.0.3 段与 ADR-0015/0017/0018/0019/0020；真实数据 baseline 尚未完成（默认 spec 未启用治理配置，`RM-v2.1-09` 已暂缓），未包含 S2/C++/DAG/向量数据库/独立部署（S2 后随 v2.1.0 本地发布）。
- **v2.0.2（历史版本，2026-12-14）**：**正确性收口版本，不新增功能**——修复 P0 10 条 + P1 27 条已知正确性缺陷（DDP 验证/调度/EMA/导出、DINO/FCOS/损失归一化、注意力与骨干公式、数据泄漏与伪标签、配置严格校验、推理/导出边界等），并补齐发布门禁（release 测试/tag-版本一致性/sdist 内容契约）。**含行为变更与 breaking 项**（loss 与骨干语义、CircleLoss 契约、checkpoint schema v2、预设标签映射、config 严格校验等），升级前必读 [CHANGELOG](CHANGELOG.md) 的 2.0.2 章节与 [ADR-0012](docs/decisions/0012-v2.0.2-correctness-fixes.md) / [ADR-0013](docs/decisions/0013-v2.1-p1-correctness-fixes.md)。
- **v2.0.1（历史）**：清理与修复批次（移除废弃 `use_giou`、`restore_best_weights` 真正生效、训练结束自动导出 ONNX 复用导出体系等），详见 [CHANGELOG](CHANGELOG.md) 的 2.0.1 章节。
- **v2.0.0（历史）**：v2 重构发布，**含公开接口与行为变更**（如 `ONNXExporter.export/verify` 返回类型、三级契约校验开始拦截错配、`ClsHead` 接受 `labels`）。升级前请读 [ADR-0008](docs/decisions/0008-export-system-and-return-types.md) 与 CHANGELOG 的 2.0.0 章节。
- **更早的语义修复**：v1.1.x 的指标口径 / 损失归一化 / 解码修复会**改变训练结果**，历史实验指标不可直接比较，见 [ADR-0009](docs/decisions/0009-v1.1-semantics-fixes.md)。

## 测试与门禁

```bash
python -m pytest tests -q                     # 全量
python -m pytest tests -q -m "not slow"       # 快速反馈（跳过配置端到端）
python -m pytest tests/test_e2e_configs.py -q  # 官方配置端到端门禁
ruff check dvisionix tools tests && black --check dvisionix tools tests
python tools/check_layering.py                # 分层依赖 R1-R3
```

门禁组成、CI 矩阵、分层检查器与发布流程的权威说明见 [docs/architecture/04-quality-gates.md](docs/architecture/04-quality-gates.md)；命令与环境细节、PR 前检查清单见 [AGENTS.md](AGENTS.md) §2 / §6。

## 许可证

本项目采用 [MIT License](LICENSE)。

## 作者

Zhaoyang Li

## 问题反馈

如有问题或建议，请在 GitHub 提交 [Issue](https://github.com/LAZYzhaoyang/DVisionix/issues)；提交前请先查 [排障指南](docs/guides/15-troubleshooting.md) 与 `docs/todo/`。
