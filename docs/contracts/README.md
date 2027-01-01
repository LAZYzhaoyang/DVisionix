# 契约文档体系（contracts）

> 状态: 生效
> 受众: agent / 维护者
> 更新触发: 修改契约编号规则、稳定性等级、公开 API 覆盖范围、修改流程或与 `_inventory.md` 的关系时**必须**同步
> 相关: [docs/README.md](../README.md)、[00-conventions.md](00-conventions.md)、[status.md](../todo/status.md)、`DR-DOC-01`、`DR-MODEL-02`、`BUG-075`（open）、[_inventory.md](_inventory.md)（自动生成）

本目录把「代码实际承诺了什么」写成可评审、可机器检查的条目。**违反契约 = bug**：修代码，或经 ADR 修契约；不得两边各说一套（真相优先级见 [docs/README.md](../README.md)）。

## 1. 契约是什么 / 不是什么

契约对象 = **公开 API + 模块级规则 + 错误与降级语义**：

- 公开 API：包级 `__init__` 导出、注册表可构建的类/函数、CLI 参数与退出码、配置键、异常族、数据规格字段。
- 模块级规则：跨函数/跨类必须成立的不变量（如切分不覆盖、配置哈希参与 resume 校验）。
- 错误与降级：何时抛哪个领域异常、`hint` 文案要求、可选依赖缺失时降级还是报错。

| 内容 | 权威位置 | 契约文档不重复写 |
|---|---|---|
| 为什么这样设计 | [decisions/](../decisions/README.md)（ADR，只增不改） | 设计动机与历史权衡 |
| 代码没写进接口、但违反即 bug 的隐性语义 | [domain/](../domain/README.md)（`DR-*`） | 领域规则的完整论证 |
| 使用者怎么做 | [guides/](../guides/) | 安装 / 快速开始 / 教程 |
| 系统怎么组成、数据怎么流 | [architecture/](../architecture/) | 模块图、运行时序 |
| 现在缺什么、数字基线 | [status.md](../todo/status.md)、`docs/todo/` | 版本/测试数/覆盖率/组件数 |
| API 全集（自动生成） | `docs/contracts/_inventory.md`（P6） | 逐项清单 |

写法约束：只写公开可见行为；不写使用教程；所有签名/默认值/异常回代码核实，行号写入「实现位置」列；不写未核实的数字；不把「计划/未实现」写成「现状」（标 `状态: 待修（BUG-xxx）`）。

## 2. `C-xxx` 编号、稳定性等级与引用规则

契约条目 ID 格式 `C-<AREA>-<NN>`：两位数字、**在本文件内自增、不复用**（删除条目后编号作废）。**定义格式**：ID 必须是条目行首——`#### C-XXX-NN <对象名>` 标题，或表格首列（`| C-XXX-NN |`）；`tools/check_docs.py` 据此建立 ID 索引并校验「被引用的 ID 必须已定义」「同一 ID 不在两个文件重复定义」。正文引用可散见。

| AREA | 文件 | 覆盖对象 |
|---|---|---|
| `CONV` | `00-conventions.md` | 全局约定（命名/类型/异常/副作用/设备/降级/稳定性） |
| `CFG` | `01-config.md` | `Config`、schema、CLI 覆盖、默认配置、配置哈希 |
| `REG` | `02-registry.md` | `Registry` / `build_from_cfg`、注册名、惰性导入 |
| `DATA` | `03-data.md` | `Sample` / `BaseDataset` / transforms / DVX v2 spec / parsers / split / manifest / conversion / collate / presets |
| `MOD`、`TRAIN`、`MET`、`INF`、`EXP`、`TOOL` | `04`–`09` | 模型 / 训练 / 指标 / 推理 / 导出 / CLI |
| `RET` | `10-retrieval.md` | S1-R：`embedding_model`、内置 retrieval 任务/配置、评价/校准、四函数/精确索引/CLI、向量导出 |
| `MPKG` | `11-model-package-runtime.md` | S2：只读模型包 v1（清单字段、摘要、严格 JSON/路径安全、资源与类别 JSON、依赖、校验样例） |
| `DVXR` | `11-model-package-runtime.md` | S2：独立 `dvx_runtime` 公共 API、错误模型、`rgb_stretch/v1`、结果 schema v1、图外解码、独立 CLI |
| `BLD` | `11-model-package-runtime.md` | S2：构包器参数/五类路线/图输入名/权重信任/校验与发布边界 |
| `S2` | `11-model-package-runtime.md` | S2：交付隔离、支持矩阵、干净环境与不承诺项、验收/同分口径、许可与固定 seed 新权重边界 |

**跨文件引用**：引用他文件的 C-ID 时同时给出文件路径（如 `01-config.md` 的 `C-CFG-07`），不假设 ID 全局唯一；`DR-*` / `ADR-*` / `BUG-*` / `LIM-*` 才是全局稳定 ID。代码注释引用规则只用稳定 ID，不写章节号。

稳定性等级（每个公开对象必须属于其一；模块契约在 §1 范围表按对象标注，条目行可不再重复；未标注默认 `stable`）：

| 等级 | 承诺 | 变更要求 |
|---|---|---|
| `stable` | 遵循语义化版本 | 破坏性变更 → ADR + CHANGELOG + 主版本 |
| `experimental` | 可随时变更，不保证兼容 | 必须在模块契约显式标注；变更仍需 CHANGELOG |
| `deprecated` | 保留但将在下个主版本移除 | 必须给出替代方案 + 运行期告警 |

已知标记（P2 批次后）：`deprecated` = 注册表旧选择器 `name`（发出 `DeprecationWarning`）；`experimental` = `EXPORTERS` 的 `tensorrt`（注册但未实现）、`torchmetrics` 后端（`use_torchmetrics`，依赖可选库版本；输出已按 `BUG-040` 清洗）。`MaskAveragePrecision`/`PanopticQuality` 的边界与聚合口径已由 P2 固定为现行契约（`BUG-038`/`BUG-039` fixed），不再列为 experimental 边界偏差。预设 pipeline 类 `ClassificationTransforms` / `DetectionTransforms` / `SegmentationTransforms` 虽保留旧类名（docstring「兼容旧 API」），仍是内置任务的现用预设实现，属 `stable`。

### 2.1 示例：从配置/字段反查契约与规则

```text
例 1：配置里写 `data.max_boxes` / `checkpoint.filename`
  01-config.md  C-CFG-06        键在不在白名单、类型/默认值/拒绝规则
  → C-TRAIN-16                  哪个装配函数消费（build_callbacks / build_data）
  → 09-tools-cli.md C-TOOL-02   入口行为与产物（合成检测 1..max_boxes 框、checkpoint 命名）
  → domain/config-semantics.md  消费点表与「未校验键」缺口（BUG-062/069）

例 2：改分割 ignore/void 语义
  03-data.md C-DATA-06/07/10    spec 字段 `semantics.ignore_index` / `source.labelme.void_labels` / `source.labelme.image_size_check`
  → domain/coordinates-and-masks.md DR-BOX-06（当前**待修**：自定义 ignore_index 未贯通 → BUG-059）
  → domain/data-semantics.md DR-DATA-07（labelme void/伪标签）
  → 06-metrics.md C-MET-07/08    指标侧过滤与报告口径（默认仍含背景）

例 3：改推理输出/预处理
  07-inference.md C-INF-04/11    Results JSON schema_version、输出目录、阈值优先级
  → 08-export.md C-EXP-08/09     sidecar preprocess 同源与 verify 语义
  → 09-tools-cli.md C-TOOL-03    CLI 参数/退出码/产物路径
  → domain/artifact-contract.md §1.3  非训练产物契约
```

**查缺口**：若契约条目写「已知缺口（`BUG-xxx` open）」，对应实现待修、暂缓；不得把它写成现状。当前 open 清单按领域列在 §6，规则映射见 [domain/README.md](../domain/README.md) §7。

**新指标速查（P2 `BUG-041`）**：`multi_label_accuracy` / `multi_label_precision` / `multi_label_recall` / `multi_label_f1` / `multi_label_map`（类名 `MultiLabel*`）+ 预设 `multi_label_metrics`；`MultiLabelTask` 默认使用该预设（`val_ml_*`）并在构建期拒绝内置单标签/分割/检测/全景指标（`ConfigError`）；`get_preset_metrics("multi_label", num_classes=...)` 等价。详见 `06-metrics.md` `C-MET-03/04/12`。

## 3. 公开 API 覆盖范围

必须立约的对象（`_inventory.md` 是完整性兜底）：

- **包级导出**：根包 `__all__` 与 PEP 562 懒加载导出（`build_model` / `build_dataset` / …、若干注册表对象、`__version__`）；各子包 `__all__`。
- **注册表可构建对象**：全部全局注册表的每个注册键（键清单与数量以运行时 `Registry.keys()` 为准，见 [status.md](../todo/status.md)）；组件行为契约归 `04`–`08`。
- **CLI**：`tools/*.py` 的参数、必填项、退出码、产物（`09-tools-cli.md`）。
- **配置键**：schema 白名单 + 默认配置提供键 + 入口实际消费键（`01-config.md`）。
- **异常**：`dvisionix.errors.__all__` 的异常类与 raise 语义（[00-conventions.md](00-conventions.md)）。
- **数据规格**：`dvx_dataset.yaml` v1 字段与合法组合（[03-data.md](03-data.md)）。
- **S2 模型包与独立运行端**：`dvx_runtime.load/Session/describe/run/predict/close`、`DVXRuntimeError`、`python -m dvx_runtime describe|verify|predict`、`dvx_prediction`/`dvx_verification` schema v1、只读模型包 v1 与 `tools/build_model_package.py`（`11-model-package-runtime.md` `C-MPKG-*`/`C-DVXR-*`/`C-BLD-*`/`C-S2-*`）。独立发行物不属于 `dvisionix*` 命名空间；`_inventory.md` 不扫描 `runtime/python/`，其 API/CLI 由该契约人工维护（见该文件 §9）；`C-S2-01`…`C-S2-05` 自 task-60 起由 `check_docs` 索引/校验（C-ID 正则含数字域名）。

**P2 后新增/变更的公开对象（已立约）**：

| 对象 | 位置 | 契约 |
|---|---|---|
| `resolve_normalization(mean=None, std=None)` | `dvisionix.data.transforms.normalization`（经 `data.transforms` 导出） | `03-data.md` `C-DATA-05`、`C-DATA-06` |
| `PartitionManifest`（source/partition 指纹）、检测 `group_ratio` 的 `stratify: class`、`source.labelme.image_size_check`、`convert_v2_dataset` | `dvisionix.data.spec/v2/{splits,schema,sources,writer}.py`、`parsers.labelme` | `03-data.md` `C-DATA-06/09/10/14/15` |
| `MultiLabelAccuracy` / `Precision` / `Recall` / `F1Score` / `AveragePrecision`、`MultiLabelMetrics`（`multi_label_accuracy`…`multi_label_map`、`multi_label_metrics`） | `dvisionix.metrics.multilabel` / `presets` | `06-metrics.md` `C-MET-03/04/12` |
| `sanitize_torchmetrics_map`、`MaskAveragePrecision` 新内存口径、`PanopticQuality` 严格 `>0.5` + SQ 宏平均 | `dvisionix.metrics.{detection,segmentation,panoptic}` | `06-metrics.md` `C-MET-08/09/10` |
| `RESULTS_SCHEMA_VERSION=1` / `validate_results_schema`、`resolve_preprocess_spec_from_config`、`PreprocessPipeline.from_task(..., mean=, std=)` | `dvisionix.inference.{results,preprocess}` | `07-inference.md` `C-INF-03/04` |
| `normalize_semantic_probs` / `maskformer_semantic_probs`、`semantic_logits` 概率图、`maskformer_decode` 共用公式 | `dvisionix.models.postprocess` / heads | `04-models.md` `C-MOD-18/22` |
| `build_scheduler(..., *, epochs, steps_per_epoch)` / `is_step_level_scheduler`、`task.scheduler_context`、`trainer.optimizer_stepped`、`rng_state.per_rank` | `dvisionix.training.{optim.schedulers,tasks.base,trainer}` | `05-training.md` `C-TRAIN-01/04/05/07/14` |
| `ExportError`（兼 `RuntimeError`）、`RegistryError` 直接导入、`output_path_map` 键=最终输出名、`verify` 样本数校验 | `dvisionix.errors` / `registry` / `export` | `00-conventions.md` `C-CONV-04`、`02-registry.md`、`08-export.md` `C-EXP-07/09` |
| infer 新参数 `--score-threshold`/`--iou-threshold`/`--mask-threshold`/`--max-detections`、镜像相对目录输出、`schema_version=1` | `tools/infer.py` | `09-tools-cli.md` `C-TOOL-03` |
| 合成数据 rank0 生成/标记；`checkpoint.*` 接线；`data.max_boxes`；`data.return_meta` 拒绝 | `tools/train.py` / `config/schema.py` | `09-tools-cli.md` `C-TOOL-02`、`01-config.md` `C-CFG-06` |
| S1-T 显式扩展契约/事务目录（`load_plugins`/`register_task`/descriptor/策略/Evaluator/报告） | `dvisionix.extensions` | `02-registry.md` `C-REG-08` |
| S1-T 共享装配（`train_from_config`/`evaluate_from_config`）、`Trainer.evaluate`、扩展 DDP/来源/评估边界 | `dvisionix.assembly`、`dvisionix.training.trainer` | `05-training.md` `C-TRAIN-17`、`DR-TRAIN-15` |
| S1-T CLI：`--plugin`（train/evaluate/infer/export）、新增 `tools/evaluate.py`、`allowed_task_types` 配置校验 | `tools/{train,evaluate,infer,export}.py`、`dvisionix/config` | `09-tools-cli.md` `C-TOOL-11`、`01-config.md` `C-CFG-06` |
| S1-R R1/R2：内置 retrieval/`embedding_model`、候选与三套指标/校准、四函数/索引、受信内置向量导出、`PreprocessSpec.extra`；R2 `identity_batch`、`metric`/`joint` 与训练侧 ignore（R1/R2 已按获批范围独立通过） | `dvisionix/retrieval/**`、`training/tasks/retrieval.py`、`models/embedding.py`、`assembly.py`、`tools/{retrieval,evaluate,export}.py`、`inference/preprocess.py` | `10-retrieval.md` `C-RET-01`…`C-RET-07`、`08-export.md` `C-EXP-06/10`、`09-tools-cli.md` `C-TOOL-03/04/11/12` |
| S2 模型包 v1 与独立运行端（切片 1：分类/检索已实现并自测、补充审查 task-61 PASS（仅切片 1）；切片 2：检测/分割/多任务实现与执行者自测已交付（运行端 **351 passed**（task-68 后；历史 330/343）；构包器 **192 passed**（task-67 后；历史 142）+ 主打包 **7 passed**，构包链测试用 stub verify），task-65 NEEDS_CHANGES → task-66/67/68 修复 → task-69 差异复审 PASS（仅 task-66/67 范围），P3-3 由 task-70 修复；真实五类干净环境 task-59 已完成；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）**） | `runtime/python/**`（独立 `dvx-runtime` 发行物）、`tools/build_model_package.py`、`tools/_s2_package/**` | `11-model-package-runtime.md` `C-MPKG-01`…`C-MPKG-06`、`C-DVXR-01`…`C-DVXR-06`、`C-BLD-01`…`C-BLD-04`、`C-S2-01`…`C-S2-05` |

不立约：`_` 前缀属性/函数、模块内部辅助、docstring 示例、未导出的实现细节——可随重构变化；但一旦被文档/示例引用，就必须在对应模块契约登记（先补契约再改文档）。

## 4. 修改契约的流程

1. 改代码前先查对应契约条目，确认是 `stable` 还是可变动；与契约冲突先停手（命中 `AGENTS.md` 的「高风险停手条件」）。
2. 改 API/行为：同步 ① 本目录对应条目（含「实现位置」行号）② `CHANGELOG.md` ③ 用户可见则 `docs/guides/` ④ `docs/todo/`（BUG/TD/LIM/status）——即 `DR-DOC-01`。
3. 新增注册组件：注册 + 可运行配置 + 测试 + 契约条目 + status（`DR-MODEL-02`）；`_inventory.md` 用 `python tools/gen_docs_inventory.py` 重新生成。
4. **破坏性变更**（删/改公开签名、配置格式、DVX schema、checkpoint/导出契约）：先写 ADR 并按主版本发布；`deprecated` 对象至少保留一个次版本并给出替代方案与告警。
5. 契约之间冲突：以代码+测试为最高裁决；修文档并在 [bugs.md](../todo/bugs.md) 登记；若代码才是错的，则开 BUG 修代码。

## 5. `_inventory.md` 如何兜底完整性

- **来源**：`tools/gen_docs_inventory.py` 从运行时代码 + AST 生成——注册表键（`Registry.keys()`）、包级 `__all__`、CLI 参数（AST）、异常族与 raise 统计、schema 白名单/默认 YAML 键、测试口径；`--check` 用于 CI 漂移检查（不一致即失败）。
- **作用**：回答「有没有漏写契约」；`tools/gen_docs_inventory.py --check` 只做**清单漂移检查**（生成结果与 `_inventory.md` 是否一致）。
- **已知缺口（`BUG-075` open）**：`check_docs.py` 目前**未实现**「inventory 条目 → 契约文档覆盖」的机器校验（只校验 ID/链接/索引/元信息/文档-实现口径）；「inventory 逐项能在契约中找到」暂时只能人工评审/抽查，不能声称已由门禁保证。
- **S2 独立运行端不在生成器扫描范围**：`gen_docs_inventory.py` 扫描 `dvisionix/**`、`tools/*.py` 与 `tests/test_*.py`；`runtime/python/` 不是 `dvisionix` 子包，其公共 API/CLI/结果 schema 由 `11-model-package-runtime.md` 的 `C-DVXR-*` 人工维护，`runtime/python/tests`（7 个 `test_*.py`/**351 passed**（task-68 后；历史 330/343））也不计入 `tests/` 统计；是否扩展生成器由负责人另行决定。
- **S2 `C-S2-*` 已纳入 `check_docs` ID 索引（task-60 修复）**：lead 决策将 C-ID 正则统一为 `C-[A-Z][A-Z0-9]*-\d{2}`（`ID_PATTERNS` 与两处定义/引用正则一致），`C-S2-01`…`C-S2-05` 与 `C-MPKG-*`/`C-DVXR-*`/`C-BLD-*` 共 21 条 C-ID 均被索引并校验引用；全仓稳定 ID 实测 **414**、未知引用 0（修复只新增匹配这 5 条，无其他误匹配）。回归测试 `tests/test_tools/test_check_docs_ids.py`；人工核对说明已不再适用（见 `11-model-package-runtime.md` §9）。
- **边界**：inventory 只证明「存在」，不证明「行为正确」；签名/默认值/异常仍以本目录文字为准。计数以运行时实测为唯一口径（**不能数装饰器行数**：循环注册与双键会让静态计数失真）。

## 6. P2 批次后的已知缺口与契约归属（open）

以下为 P2 修复后仍 open 的缺陷（2026-12-15 新排查，`docs/todo/bugs.md` §5；全部**待修/暂缓**，不得写成已修）。契约/规则文档中以「已知缺口」引用它们，并保持「现状契约」只描述已生效行为：

| 领域 | open BUG | 契约/规则落点 |
|---|---|---|
| 模型 | `BUG-058`（YOLOv10 空 GT）、`BUG-060`（YOLOv9 默认 `aux_strides`）、`BUG-066`（DINO `topk`）、`BUG-067`（ATSS 单候选 `std()`）、`BUG-068`（FocalLoss `alpha`） | `04-models.md` `C-MOD-22`、`model-dev-rules.md` |
| 数据 | `BUG-061`（`pred_score` 默认路径校验）、`BUG-071`（ADE20K 布局）、`BUG-076`（内容重复跨 split）、`BUG-077`（`group_by: dir` 空 val）、`BUG-078`（伪标签阈值语义/审计） | `03-data.md` §6、`data-semantics.md` |
| 训练 | `BUG-056`（LinearEval DDP）、`BUG-057`（EMA 跨模式）、`BUG-064`（DDP val gather 内存）、`BUG-070`（空 loader） | `05-training.md`、`training-semantics.md` |
| 配置 | `BUG-062`（`training.ema` 未知子键）、`BUG-069`（`task` 段校验） | `01-config.md` `C-CFG-06`、`config-semantics.md` |
| 推理 | `BUG-065`（`DetectionPredictor` 包装） | `07-inference.md` `C-INF-05/07` |
| CLI/工具 | `BUG-072`（hparam 默认 `work_root="runs"`）、`BUG-073`（`benchmark` 零测试 / `tools` 覆盖率） | `09-tools-cli.md` `C-TOOL-07/08` |
| 文档/发布/仓库 | `BUG-063`（release 条件）、`BUG-074`（`.gitignore`）、`BUG-075`（inventory 覆盖检查）、`BUG-079`（v2.1 标注）、`BUG-080`（示例/路径）、`BUG-081`（CI 基线数字）、`BUG-082`（ADR-0010 未标注被 ADR-0014 修订） | 由 A/C 路文档与发布流程处理；本目录在 `00-conventions.md` 与 §5 引用 `BUG-075` |

> 引用规范：写「已知缺口/待修」时同时给出 `BUG-xxx`（open）与所属契约条目；`fixed@<commit>` 的记录只在对应契约写「已修复/行为变更」，不要与 open 项混写。数字（版本/测试数/覆盖率/组件数）仍统一见 [status.md](../todo/status.md)。

## 7. 与 `00-conventions.md` 的关系

[00-conventions.md](00-conventions.md) 是**所有模块契约的前置约束**：命名、类型/形状、异常族、副作用、设备/dtype、可选依赖降级、日志文案。各模块契约只能细化、不得违反；模块契约与 `00` 冲突时以 `00` + 代码为准并登记 BUG。阅读顺序：本页 → [00-conventions.md](00-conventions.md) → 对应模块契约 → [domain/](../domain/README.md)（规则）→ [status.md](../todo/status.md)（现状）。
