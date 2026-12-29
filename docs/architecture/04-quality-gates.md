# 质量门禁：测试、CI、分层检查与发布

> 状态: 生效
> 受众: maintainer / agent
> 更新触发: 新增/删除测试目录或 marker、改 CI 工作流或发布流程、改分层检查器或例外机制、改覆盖率/静态检查门禁时**必须**同步
> 相关: `docs/domain/testing-rules.md`、`docs/architecture/layers.yaml`、`ADR-0003`、`ADR-0010`、`ADR-0011`、`ADR-0014`、`ADR-0015`、`docs/todo/status.md`、`docs/todo/real-data-audit.md`、`BUG-054`、`BUG-063`、`BUG-073`、`BUG-074`、`BUG-075`、`BUG-079`、`BUG-080`、`BUG-081`、`BUG-082`

## 1. 范围与读者

本页回答：测试如何分层与选择、测试目录对应哪些模块、哪些文件是「门禁」、E2E 门禁如何自动发现配置、CI 有哪些 job 及其顺序、分层检查器如何判定与退出、打包与发布流程、基线数字该信谁、当前门禁覆盖不到什么。

不回答：具体用例怎么写（`docs/domain/testing-rules.md`）、某个 `BUG` 的修复状态（`docs/todo/bugs.md`）、运行时代码细节（[03-training-runtime.md](03-training-runtime.md)）。

## 2. 结构 / 流程

### 2.1 测试分层与 markers

marker 注册在 `pyproject.toml` 的 `[tool.pytest.ini_options].markers`，并启用 `addopts = "--strict-markers"`：**未注册的 marker 在收集阶段直接报错**，拼写错误不会静默生效。

| marker | 语义 | 典型用法 / 约束 |
|---|---|---|
| `unit` | 纯单元测试，无外部依赖 | 组件级断言；不得联网、不得读 `project/data/` |
| `integration` | 组件装配级 | 构建 task/loss/trainer、端到端门禁的装配部分 |
| `slow` | 耗时测试 | 官方配置各跑 1 epoch 的 E2E 门禁；快速反馈用 `-m "not slow"` 跳过 |
| `cuda` | 需要 CUDA 设备 | 无 GPU 时跳过；必须配 `pytest.importorskip` 或 `skipif` 并写明原因 |
| `ddp` | 需要多进程/多卡分布式 | CPU gloo 双进程用例也打此标记（**不要求 GPU**） |

常用命令：

| 目的 | 命令 |
|---|---|
| 全量 | `python -m pytest tests -q` |
| 快速反馈（跳过慢门禁） | `python -m pytest tests -q -m "not slow"` |
| 门禁专项 | `python -m pytest tests/test_architecture tests/test_model_contracts.py tests/test_e2e_configs.py -q` |
| CPU 双进程 DDP | `python -m pytest tests/test_training/test_ddp_cpu.py -q` |
| 打包契约 | `python -m pytest tests/test_packaging.py -q` |

一个用例可以同时带多个 marker（如 E2E 门禁用例既是 `integration` 又是 `slow`）；marker 之间没有互斥关系。

### 2.2 测试目录 → 模块映射

| 测试目录/文件 | 覆盖对象 |
|---|---|
| `tests/test_architecture/` | 分层检查器 `tools/check_layering.py` 与 `layers.yaml`（真实仓库零违规 + 迷你仓自测 + CLI 退出码；含 `registry → errors` R2 例外收口用例，`BUG-053`；S1-T `test_s1t_layering_coverage.py` 覆盖 assembly/extensions 映射与依赖方向） |
| `tests/test_config/` | `dvisionix/config/`（加载/继承/CLI 覆盖/schema/`_delete_`；P2 新增 `test_config_key_wiring.py` 覆盖 `checkpoint.*` 接线、`training.pretrained_backbone` 兼容、`data.max_boxes`、`data.return_meta` 报错与官方配置零接线告警；S0 新增 `test_production_configs.py` 覆盖六个生产默认/demo 配置的组件/类数注入/无 timm/CPU 离线） |
| `tests/test_data/` | `dvisionix/data/`（Sample/transforms/DVX spec/切分/解析器/真实数据验收跳过；P2 新增 `test_split_fingerprint.py` 与 `test_image_size_check.py`，并同步 `test_dvx_dataset.py`/`test_dvx_split.py`/`test_dvx_parsers.py`） |
| `tests/test_models/` | `dvisionix/models/`（层/骨干/头/检测器/损失/decoder 正确性/多任务；P2 新增 `test_semantic_logits_contract.py`；S0 新增隔离夹具守卫 `test_isolated_fixtures.py`/`test_isolated_fixture_ownership.py`，夹具定义在 `tests/fixtures/isolated_models.py` 且不打包） |
| `tests/test_training/` | `dvisionix/training/`（Trainer/tasks/callbacks/checkpoint/workdir/DDP/评估；P2 新增 `test_ddp_sampler.py`、`test_resume_rng.py`、`test_ema_accumulate.py`、`test_ema_last_rank0.py`、`test_scheduler_semantics.py`、`test_ddp_synthetic_data.py`；S1-T 新增 `test_s1t_extensions.py`/`test_s1t_pair_task.py`/`test_s1t_contract_bridge.py` 及共享装配/值对象覆盖测试，覆盖显式插件、pair_task、来源/恢复、拒绝矩阵、D/T 交界与内置兼容） |
| `tests/test_metrics/` | `dvisionix/metrics/`（原子指标/集合/全景观测等价性；P2 新增 `test_multilabel_metrics.py`、`test_panoptic_sq.py`、`test_mask_ap_memory.py`、`test_torchmetrics_sentinel.py`，并更新 `test_panoptic_equivalence.py`） |
| `tests/test_inference/` | `dvisionix/inference/` + `tools/infer.py`（P2 新增 `test_infer_cli_contract.py`：相对目录输出/schema_version/阈值优先级） |
| `tests/test_export/` | `dvisionix/export/` + `tools/export.py`（P2 新增 `test_verify_and_output_names.py`、`test_sidecar_preprocess_consistency.py`、`test_export_errors.py`） |
| `tests/test_registry/` | `dvisionix/registry.py`（P2 新增 `test_exceptions.py`：`RegistryError` 未命中/重复/非法参数） |
| `tests/test_utils/` | `dvisionix/utils/`（logger/TrainingLogger） |
| `tests/test_tools/` | `tools/` 文档工具：`check_docs.py` 的文档-实现口径规则自测 + 真实仓库 0 error 门禁；S1-T `evaluate` 的 CLI 行为由 `tests/test_training/test_s1t_pair_task.py` 与仓库外 AC-01 harness 覆盖；`tools/` 其余 CLI 的专项覆盖仍有限（`benchmark` 零测试，`BUG-073` open） |
| `tests/test_model_contracts.py` | 跨模块契约：所有已注册检测器的 `decode()` 统一签名 |
| `tests/test_e2e_configs.py` | 装配层：`configs/` 下官方配置各跑 1 epoch |
| `tests/test_packaging.py` | 打包契约：wheel 内容 + sdist 内容/版本 + 干净安装后可用 |
| `tests/conftest.py` | 仓库根/配置根 fixture；marker 注册在 `pyproject.toml` |

### 2.3 门禁文件

| 门禁文件 | 门禁对象 | 关键断言 | 成本 |
|---|---|---|---|
| `tests/test_architecture/test_layering.py` | R1-R3 分层 | 真实仓库 `violations == []`；迷你包能抓到 R1/R2/R3；登记例外后放行；相对导入绝对化；CLI `--json`/`--no-fail` 与退出码 0/1/2 | 秒级（纯 AST，不 import torch） |
| `tests/test_architecture/test_s1_layering_coverage.py` | S1-M 分层覆盖 | `spec`（level 3）/`composer`（level 0）在 `layers.yaml` 实际映射；仓库零违规且扫描文件数包含新增文件（S0 基线 195 → S1-M 197） | 秒级（纯 AST） |
| `tests/test_architecture/test_s1t_layering_coverage.py` | S1-T 分层覆盖 | `assembly`（level 0）/`extensions`（level 3）实际映射；扫描文件数 ≥210；extensions 不依赖 training/assembly/models/data/torch、training 不反向依赖 assembly | 秒级（纯 AST） |
| `tests/test_model_contracts.py` | `decode` 统一契约 | MODELS 中所有 detectors 模块的检测器：`decode` 存在、前两个位置参数为 `(preds, image_hw)`、接受 `score_threshold`/`iou_threshold`/`max_detections`；注册表非空自检 | 秒级 |
| `tests/test_e2e_configs.py` | 装配层可训练性 | 自动发现的可训练配置各完整执行 `tools/train.py main()`（1 epoch），断言 `history.csv` 与 `config.resolved.yaml` 存在；合成数据 train/val 不重叠且可复现；发现逻辑自检。只断言「能跑完」不等于「训练正确」（`TD-025`） | 慢（受配置数影响） |
| `tests/test_packaging.py` | 发行物 | 构建 wheel 与 sdist；断言 `config/defaults/*.yaml` 在包内、`tests/` 不在包内、`Requires-Dist` 声明运行时依赖、干净安装后可 `Config.from_default()`；sdist 内容契约（含 CHANGELOG/configs、不含 tests）与 wheel/sdist 版本 == `__version__`（`ADR-0014`） | 慢（构建 wheel + sdist） |
| `tests/test_training/test_ddp_cpu.py` | CPU gloo DDP | 单进程 vs 2 进程全局指标在 `1e-6` 内一致；指标用全部 rank 而非 rank0 分片；**v2.0.2 起覆盖全局验证标量、history `val_loss` 全局化、scheduler LR/状态同步**（`BUG-002/003` 回归）；受限沙箱无命名管道时给出明确原因并 skip | 中 |
| `tests/test_training/test_ddp_validation_decode.py` | 包装模型验证步 | 检测/MaskFormer 验证步必须先剥 DDP/compile 包装再 `decode`；`needs_batch` 从真实模型读；含 CPU gloo 2 进程用例（`BUG-001` 回归） | 中 |
| `tests/test_training/test_ema_cuda_resume.py` | GPU + resume 链路 | CPU checkpoint 的 EMA 影子恢复到 CUDA 模型后可继续训练（`BUG-004` 回归，需 GPU） | 高（本机 GPU 可跑，CI skip） |
| `tests/test_data/test_preset_splits.py` | 公开数据集预设 split | `train=False` 取 val、显式 split 优先、扁平布局验证侧报错、train/val 样本不重叠、`data.split`/`image_set` 抛 `ConfigError`（`BUG-007` 回归） | 秒级（monkeypatch/临时目录，不联网） |
| `tests/test_data/test_preset_collate.py` | 预设 collate 回退 | 类级 `staticmethod` 回退、显式参数优先、检测/分割预设 DataLoader 能出 batch（`BUG-008` 回归） | 秒级 |
| `tests/test_data/test_seg_background.py` | 分割背景类 | init_dataset 草稿 `classes[0]`、缺背景/位置非 0 的 spec 报错、检测 spec 不受影响、init→check 端到端类别数（`BUG-009` 回归） | 秒级 |
| `tests/test_export/test_export_best_onnx_ddp.py` | DDP 自动导出 | 非 rank0 不写、单进程行为不变、仅 rank0 产出 ONNX/sidecar（CPU gloo 2 进程，`BUG-010` 回归） | 中 |
| `tests/test_models/test_dino_denoising_targets.py` | DINO 去噪监督语义 | 回归目标=干净 GT、负样本分类目标=背景类、主/DN 隔离 mask 生效、主分支不受 DN token 内容影响、梯度有限（`BUG-005` 回归） | 秒级 |
| `tests/test_models/test_fcos_assigner_scales.py` | FCOS `scales` 边长语义 | 按边长做层级分配、`min_pos` 全局框内回退且不覆盖其它 GT、官方参数下各层正样本、center sampling（`BUG-006` 回归） | 秒级 |
| `tests/test_training/test_ddp_smoke.py` | 真实多卡 DDP | 2 进程 NCCL 训练冒烟；**必须由 `torchrun` 启动**且需 2+ CUDA 卡，否则 skip | 高（当前无 CI 覆盖） |
| **P1 回归闸（数据/config）** | P1 修复语义 | `test_config/test_subkey_validation.py`（`model`/`data`/`loss`/`metrics` 子键非法 `ConfigError`，`BUG-049`）；`test_data/test_pred_score_filter.py`（伪标签阈值，`BUG-012`）；`test_data/test_group_split.py`（group 整组分配/跨 split 审计，`BUG-013`）；`test_data/test_seg_ignore_index.py`（void 栅格化，`BUG-014`）；`test_data/test_preset_class_mapping.py`（连续 0-based 类别映射，`BUG-048`） | 秒级（tmp/monkeypatch） |
| **P1 回归闸（指标/训练）** | P1 修复语义 | `test_metrics/test_classification_growing.py`（类空间动态扩展，`BUG-037`）；`test_metrics/test_seg_ignore_background.py`（`exclude_background`/`exclude_classes`，`BUG-014`）；`test_training/test_config_metric_forms.py`（metrics/loss list/dict 形态，`BUG-030`）；`test_training/test_linear_eval_metrics.py`（LinearEval 默认指标，`BUG-036`）；`test_training/test_resume_history.py`（schema v2 history 合并/绝对 epoch，`BUG-028`）；`test_training/test_early_stopping_restore.py`（unwrap 恢复 + gloo 2 rank 广播，`BUG-029`） | 秒级~中 |
| **P1 回归闸（模型语义）** | P1 修复语义 | `test_models/test_loss_batch_norm.py`（DETR 系/CenterNet loss 归一，`BUG-015`/`BUG-019`）；`test_deformable_attention_norm.py`（联合 softmax，`BUG-016`）；`test_grn.py`（GRN 官方公式，`BUG-017`）；`test_swin_shift_mask.py`（shift mask + RPB，`BUG-018`）；`test_vit_non_square.py`（非方形输入，`BUG-021`）；`test_panet_same_stride.py`（同 stride 自适应，`BUG-022`）；`test_head_input_style.py`（`input_style` 声明 + strides 校验，`BUG-023`）；`test_yolov9_aux_stride.py`（辅助头真实 stride，`BUG-011`）；`test_mask2former_multiscale.py`/`test_mask2former_empty_mask.py`/`test_ddp_mask2former.py`（全层融合/回退/DDP，`BUG-024`/`BUG-026`）；`test_circle_loss.py`（输入契约，`BUG-020`）；`test_adaface_batch1.py`（batch=1 回退，`BUG-025`） | 秒级~中 |
| **P1 回归闸（推理/导出/文档口径）** | P1 修复语义 | `test_inference/test_letterbox_inverse.py`（pad offset 反变换，`BUG-043`）；`test_inference/test_maskformer_full_predictor.py`（full dict 推理，`BUG-044`）；`test_export/test_dynamo_eval.py`（dynamo 切 eval，`BUG-042`）；`test_data/test_preset_collate.py` 与 `test_tools/test_check_docs_stale_claims.py`（文档-实现口径规则，`BUG-054`） | 秒级~中 |
| **P2 回归闸（模型/指标/推理/导出/配置/数据）** | P2 修复语义（`ADR-0015`） | `test_models/test_semantic_logits_contract.py`（`semantic_logits` 概率图，`BUG-027`）；`test_metrics/test_panoptic_sq.py` + `test_panoptic_equivalence.py`（严格 `>0.5`/COCO SQ，`BUG-038`）；`test_metrics/test_mask_ap_memory.py`（缓存/72×/数值不变，`BUG-039`）；`test_metrics/test_torchmetrics_sentinel.py`（`-1→0`，`BUG-040`）；`test_metrics/test_multilabel_metrics.py`（多标签指标/拒绝单标签，`BUG-041`）；`test_training/test_config_metric_forms.py` 等既有；`test_inference/test_infer_cli_contract.py`（相对目录/阈值/schema，`BUG-047`）；`test_export/test_verify_and_output_names.py`（`verify` 参数/`output_path_map`，`BUG-046`）；`test_export/test_sidecar_preprocess_consistency.py`（归一化同源，`BUG-045`）；`test_config/test_config_key_wiring.py`（`checkpoint.*`/`max_boxes`/`return_meta`，`BUG-050`）；`test_data/test_split_fingerprint.py`（`BUG-051`）；`test_data/test_image_size_check.py`（`BUG-052`）；`test_registry/test_exceptions.py` + `test_export/test_export_errors.py`（`BUG-053`） | 秒级~中 |
| **P2 回归闸（训练/DDP/合成数据）** | P2 修复语义（`ADR-0015`） | `test_training/test_ddp_sampler.py`（`drop_last`/val 子集，`BUG-032`）；`test_training/test_resume_rng.py`（per-rank RNG/派生/`persistent_workers`，`BUG-033`）；`test_training/test_ema_accumulate.py`（EMA 按 optimizer step，`BUG-034`）；`test_training/test_scheduler_semantics.py`（`one_cycle`/plateau/compile 回退，`BUG-035`）；`test_training/test_ddp_synthetic_data.py`（合成数据 rank0/标记，`BUG-031`）；`test_training/test_ema_last_rank0.py`（`ema_last` 仅 rank0/原子写，`BUG-055`） | 中（含 CPU gloo 2 进程） |
| **P2 回归闸（文档-实现口径）** | 文档与实现一致（`BUG-054` 规则更新） | `test_tools/test_check_docs_stale_claims.py`：`invalid_config_key`（失效配置键）、`ddp_card_requirement`（旧 DDP 卡数）、`dino_denoising_unfixed`、`rank_val_zero`（未限定任务指标）、`artifact_rank_guard`（**P2 反转**：声称 `ema_last.pt`「仍无 rank0 守卫/多 rank 竞争写」为 error；正向「仅 rank0 写」合法，`BUG-055` fixed）；真实仓库 0 error 门禁 | 秒级 |

### 2.4 E2E 门禁机制

```mermaid
flowchart TD
  A["os.walk configs/ 下所有 .yaml"] --> B{"在 TEMPLATE_CONFIGS?"}
  B -- 是 --> S1["排除：hparam_search / linear_eval"]
  B -- 否 --> C{"以 datasets/ 或 examples/ 开头?"}
  C -- 是 --> S2["排除：非训练配置/外部真实数据模板"]
  C -- 否 --> D["参数化为可训练配置"]
  D --> E{"在 KNOWN_BROKEN?"}
  E -- 是 --> X["xfail strict=True：修复即 XPASS 失败，强制移除条目"]
  E -- 否 --> F["真实调用 tools/train.py main()：--force --work-dir tmp --cfg-options training.num_epochs=1"]
  F --> G["断言 history.csv 与 config.resolved.yaml 存在"]
```

图后解释：

- **自动发现**：不维护白名单，新增 `configs/` 下的训练配置会自动进门禁；`test_config_discovery_is_sane` 防止发现逻辑退化成空集合或漏掉整个任务域。
- **排除规则**：`TEMPLATE_CONFIGS` 是前置条件型模板（`hparam_search` 缺 `task_type` 属预期、`linear_eval` 需手工 checkpoint）；`configs/datasets/` 与 `configs/examples/` 是**数据规格模板与外部真实数据模板**，不作为训练配置。
- **S1-M 非训练样例**：`chain_model`/`shared_tower_model` 不声明任务能力，其小合成样例放在 `tests/fixtures/s1_m/`，由 `tests/test_models/test_s1_chain_shared.py` 加载、schema 校验并真实前向；它们不进入 `configs/**` 可训练自动发现范围，也不改动既有默认/官方配置，因此无需降低 E2E 门禁。
- **`KNOWN_BROKEN` + `xfail(strict=True)`**：暂时不可训练的配置必须登记为严格 xfail；修复后它立刻变成 XPASS 失败，迫使移除条目，不会长期遗留「永久红」的豁免。
- **真实执行**：门禁不打桩，直接调用 `tools/train.py` 的 `main()`，经历配置解析、数据/模型/任务/回调装配与 1 个 epoch 训练——这正是 v1.0.0「组件测试全绿但部分官方配置跑不通」的补丁（见 `ADR-0011`）。
- **运行成本**：E2E 属 `slow`；快速反馈命令用 `-m "not slow"`，CI 全量 job 仍会跑。

### 2.5 CI 的 4 个 job

```mermaid
flowchart LR
  subgraph PAR["全部并行，job 之间没有 needs"]
    Q["quality：ruff → black → mypy 信息性"]
    T["test：Python 3.10/3.11/3.12 矩阵 → 快速 → 全量+覆盖率 → 打包"]
    I["install：构建 wheel → 干净 venv 安装烟雾"]
    S["security：pip-audit 信息性"]
  end
```

图后解释（详见 `.github/workflows/ci.yml`）：

| job | 触发与依赖 | 内容 | 阻断性 |
|---|---|---|---|
| `quality` | push main / PR；无 `needs` | 固定版本 ruff/black/mypy（`pip install` 锁定版本，避免次版本升级改变判定）；`ruff check dvisionix tools tests`、`black --check ...`、`mypy` | ruff/black 阻断；mypy `continue-on-error` |
| `test` | 同上；无 `needs`；3 个 Python 版本矩阵、`fail-fast: false` | 安装 CPU torch + `.[full,dev]` → `pytest -m "not slow"` → `pytest tests -q --cov=dvisionix --cov-fail-under=<阈值>` → 单独再跑 `test_packaging.py`（阈值取值与当前覆盖率/余量见 `docs/todo/status.md`） | 全部阻断 |
| `install` | 同上；无 `needs` | `python -m build --wheel` → 干净 venv 安装真实 torch + wheel → `Config.from_default()` 与注册表烟雾 → 上传 wheel artifact | 阻断 |
| `security` | 同上；无 `needs` | 装 `.[full]` + pip-audit 审计已声明依赖 | `continue-on-error`（信息性） |

顺序事实与推论：

- 四个 job **并行**，`install`/`security` 没有 `needs: quality/test`，因此**发布物构建与安全审计可能在测试未通过时也跑完**；这是当前设计（见本页「已知缺口」）。
- `concurrency` 对同一分支取消进行中的旧运行；`permissions: contents: read` 为最小权限。
- 静态检查工具版本被 `env` 锁定（ruff/black/mypy），而本地环境版本可能不同——「本地全绿」不等于「CI 全绿」。
- `test` job 的「全量」命令未过滤 marker，因此已包含 `test_packaging.py`；随后又有单独打包步骤，**同一用例实际执行两遍**（成本债，不是正确性问题）。
- 覆盖率门槛 `--cov-fail-under` **只写在 CI 命令行**，`pyproject.toml` 的 `[tool.coverage.report]` 没有 `fail_under`；本地跑覆盖率不会自动失败，以 CI 输出为准。
- CI 的 `quality` job 已运行 `tools/check_docs.py`（链接/索引/元信息/稳定 ID/局部导航/版本一致性 + P2 起的 `stale_claim.*` 文档-实现口径规则）；`test` job 运行 `tools/gen_docs_inventory.py --check`（清单漂移；P2 代码/文档批次后已重生成并恢复通过）。
- **已知 CI/工具缺口（2026-12-15 新登记，open，暂缓）**：`tools/` 不在覆盖率门禁、`benchmark` 零测试（`BUG-073`）；`.gitignore` 未覆盖 `<repo>/project/data`（`BUG-074`）；`check_docs` 尚未做 inventory→契约覆盖检查（`BUG-075`）；`status.md`/CI 基线数字与当前测试规模失真、`ci.yml` 静态预期过时（`BUG-081`）；文档/CI 旧口径（`BUG-079`/`BUG-080`）与 `ADR-0010` 未标注被 `ADR-0014` 修订（`BUG-082`）。

### 2.6 分层检查器

| 项 | 事实 |
|---|---|
| 输入 | `docs/architecture/layers.yaml`（分层成员 + 例外，唯一事实来源）；`rules` 段不被解析 |
| 规则 | R1 单向依赖、R2 同层跨包禁止、R3 组件包内兄弟 import 需登记例外（语义见 [01-module-map.md](01-module-map.md) 的「五层模型」） |
| 退出码 | `0` 无违规（或 `--no-fail`）；`1` 有违规；`2` 清单缺失/格式非法/包目录缺失/参数错误 |
| 输出 | 人类可读违规列表；`--json` 输出 `violations`/`checked_files`/`exceptions_used`（stdout 只有 JSON，**不改退出码**） |
| 例外 | 按 `from`/`from_glob` 与 `to`/`to_glob` 匹配，`fnmatch` 语义（`**` 先替换为 `*`，`*` 可跨 `/`）；命中计入 `exceptions_used[*].hits`；未命中的例外不报错但应清理。当前共 **5 条例外**：4 条 R3（骨干共享基类、NMS-free 头继承 YOLO 头、losses 子包/顶层共享 base）+ **1 条 R2**（`registry → errors`，`BUG-053` 收口 `8c2bad9`）；命中/违规统计见 `status.md` |
| 运行方式 | `python tools/check_layering.py`；门禁由 `tests/test_architecture` 在 pytest 内兜底；**不是**独立的 CI job |
| 覆盖范围 | 只扫 `dvisionix/**/*.py`；只判定能映射到清单的模块——`data/`、`training/`、`config/`、`metrics/`、`export/`、`inference/`、`models/__init__.py` 完全跳过（测试夹具在 `tests/`，不属扫描范围；精确文件/比例见 `status.md`） |
| 静态限制 | 只做 AST 解析：`importlib`/`__import__` 等动态导入、条件导入不会被发现；语法错误只告警跳过；不检查 R4-R7 语义 |
| 禁止 | 不得为过检查编造例外；`--no-fail` 仅用于报告，**不得**进 CI 门禁 |

### 2.7 打包契约与发布流程

**打包契约**（`pyproject.toml` + `tests/test_packaging.py`）：

- 版本唯一来源是 `dvisionix/__init__.py` 的 `__version__`（`[tool.setuptools.dynamic]`），禁止手改 `pyproject.toml` 版本（`ADR-0010`）。
- 只打包 `dvisionix*`，显式排除 `tests*`/`tools*`/`configs*`/`docs*`；`package-data` 必须包含 `dvisionix/config/defaults/*.yaml`（`Config.from_default()` 从安装目录读这些 YAML）。
- `install` job 与 `test_packaging.py` 都验证「构建 wheel → 干净 venv 安装 → `Config.from_default()` 可用」；v1.0.0 的 editable-only CI 掩盖过该缺陷。
- **sdist 内容契约**（`ADR-0014`）：由 `MANIFEST.in` 定义（`prune tests`/`docs`/`.github`/`tools`；`include LICENSE README.md CHANGELOG.md`；`recursive-include configs *.yaml *.md`）；`tests/test_packaging.py` 与 release `build` job 同口径断言。此前 setuptools 的 sdist 会带入顶层 `tests/test*.py` 且不含 CHANGELOG/configs（`ADR-0010` §4 已记录）。
- **发行物版本**：wheel 文件名/METADATA `Version` 与 sdist 文件名必须等于 `dvisionix.__version__`（release `build` job 与 `test_packaging.py` 都校验）。
- **离线可复现**：`dev` extras 含 `build`/`setuptools`/`wheel`，sdist 契约用 `python -m build --sdist --no-isolation`，不联网解析构建依赖。

**发布流程**（`.github/workflows/release.yml`）：

| 项 | 事实 |
|---|---|
| 触发 | `push` tag `v*`，或 `workflow_dispatch`（选择 `testpypi`/`pypi`） |
| `verify` job（v2.0.2 起，`ADR-0014`） | 安装 CPU torch + `.[full,dev]` → tag-版本一致性（仅 tag 触发：`GITHUB_REF_NAME.lstrip("v") == dvisionix.__version__`；`workflow_dispatch` 跳过并打印说明）→ `pytest tests -q -m "not slow"`；失败则 `build`/`publish-*` 不开始 |
| `build` job | `needs: verify`；构建 sdist + wheel；校验发行物版本（wheel METADATA/文件名与 sdist 文件名 == `dvisionix.__version__`）；校验 sdist 内容（含元数据/LICENSE/CHANGELOG/configs，不含 tests/docs/.github/tools）；校验 wheel 内容（defaults YAML 存在、无 `tests/`、含 LICENSE）；干净 venv 烟雾；`sha256sum` 记录；上传 artifact |
| 发布 job | `publish-testpypi` 仅在手动 `target=testpypi` 时；`publish-pypi` 在 tag 或手动 `target=pypi` 时；都 `needs: build` |
| 认证 | PyPI Trusted Publishing（OIDC），仓库内不存 token；需在 PyPI/TestPyPI 预先登记仓库与 `pypi`/`testpypi` environment |
| 剩余边界（`TD-028` 缩窄） | 发布门禁是 CPU-only（GPU/NCCL/AMP 仍只能真机验证，`TD-023`）；`workflow_dispatch` 无 tag，tag-版本一致性校验只能跳过；PyPI/TestPyPI environment 需人工登记、TestPyPI 链路未实跑；ruff 版本 CI pin 与 dev extras 下限双源未收口（见 `ADR-0014` §4）；**`publish-pypi` 条件存在误发风险**（`workflow_dispatch` 选 `pypi` 或 tag 触发时条件过宽，`BUG-063` open，暂缓）——发布操作前人工核对触发方式/tag |

## 3. 关键约束

| 约束 | 规则 ID | 说明 |
|---|---|---|
| marker 唯一且严格注册 | `DR-TEST-01` | 新 marker 必须先写进 `pyproject.toml`，否则 `--strict-markers` 直接失败 |
| CUDA 双标记与依赖跳过 | `DR-TEST-02` | CUDA 用例必须 `importorskip`/`skipif` 并写原因；无 GPU 时跳过而不是失败 |
| DDP 用例可用 CPU gloo | `DR-TEST-03` | `ddp` marker 不要求 GPU/torchrun；真实 NCCL 冒烟单独放在 `test_ddp_smoke.py` |
| 禁止网络与外部数据 | `DR-TEST-04` | 测试不得联网、不得修改 `project/data/`；外部数据缺失时 skip 并说明 |
| E2E 自动发现 + 严格 xfail | `DR-TEST-05` | 新增配置自动纳入；不可训练配置用 `KNOWN_BROKEN` + `xfail(strict=True)`，不得静默排除 |
| 确定性与断言质量 | `DR-TEST-06` | 固定 seed、`tmp_path`、产物写库外；断言行为而非「不为 None」 |
| 门禁矩阵与信息性 mypy | `DR-TEST-07` | 以 CI 为准；mypy 非阻断且没有自动 ratchet |
| 测试纪律 | `DR-TEST-08` | 不得删测试；新增 `skip/xfail` 必须写原因并登记；测试产物不入库 |
| 基线数字只信 CI/生成物 | `ADR-0011`、`DR-TEST-07` | 版本/测试数/覆盖率/文件数只写 [status.md](../todo/status.md) 并标注来源；文档声称的 GPU 开发机基线（具体数字与来源见 `docs/todo/status.md` 的测试基线表）在 CPU-only CI 下不可复现，不得当作当前基线 |
| 分层例外先登记 | `DR-MODEL-01`、`ADR-0003` | 见本页「分层检查器」；新增例外与代码同一变更提交；`registry → errors` R2 例外由 `BUG-053` 收口登记 |
| 文档-实现口径门禁 | `BUG-054`、`DR-DOC-01` | `check_docs.py` 的 `stale_claim.*` 规则 + `test_tools/test_check_docs_stale_claims.py` 真实仓库 0 error；文档口径变更须同步规则与自测（`ema_last` 规则已随 `BUG-055` fixed 反转） |

## 4. 扩展点与修改指南

- **新增测试**：放对应 `tests/test_<模块>/`，按语义选 marker（可多个）；需要 GPU 用 `cuda` + `importorskip`；需要多进程优先加进 `test_ddp_cpu.py`（CPU gloo 可在 CI 长期运行）或对应 P2 DDP 用例，真实 NCCL 只进 `test_ddp_smoke.py`。新增/修改文档口径规则时同步 `tests/test_tools/test_check_docs_stale_claims.py`（规则自测 + 真实仓库门禁）。
- **新增官方配置**：放 `configs/<task>/` 即自动进入 E2E；若暂时不可训练，加进 `KNOWN_BROKEN` 并确认 xfail 生效（修复后必须删除条目）。模板/数据规格配置放 `TEMPLATE_CONFIGS` 或 `configs/datasets/`/`configs/examples/`。
- **新增门禁**：优先写成 `tests/` 下的 pytest 门禁（CI 已跑全量），避免只交付独立脚本；确需独立 CI 步骤时改 `.github/workflows/ci.yml`，并同步本页、`AGENTS.md` 命令表与 `docs/todo/status.md`。
- **改分层规则**：先改 `layers.yaml` + 检查器 + `tests/test_architecture`，再改代码；例外必须来自真实代码，`reason` 可评审。
- **改发布流程**：同步本页、`ADR-0014`（发布门禁）、`ADR-0010`（版本/打包）、`docs/todo/status.md` 与 `CHANGELOG`；发布属高风险，需人决策。

## 5. 已知缺口

> 测试/覆盖率/文件数等现状数字统一见 [status.md](../todo/status.md)；本页只描述门禁结构与缺口。

- **P2 回归门禁已补齐（v2.1 批次，见 §2.3）**：P2 18 条修复各有回归测试（新增/更新的测试文件按模块分布见 §2.2，覆盖模型语义、指标、推理/导出、配置、数据、训练/DDP/合成数据、异常族与文档口径）；`test_tools/test_check_docs_stale_claims.py` 同步更新规则（`artifact_rank_guard` 反转为「声称 `ema_last` 无守卫」才报错）。数字与全量/快测基线以 `status.md` 为准，本页不复制。
- **GPU / DDP / AMP 零 CI 覆盖**（`TD-023`）：CI 只安装 CPU 版 torch，`cuda` 用例全部 skip，`test_ddp_smoke.py` 需 2+ CUDA 卡（永不执行），AMP 的 CUDA 用例在 CPU-only CI 被 skip、只跑 CPU 精度无关用例，release 也无 GPU。P0/P1/P2 已把 `BUG-001`/`BUG-002`/`BUG-003`/`BUG-024`/`BUG-029` 及 P2 的 `BUG-031`/`BUG-032`/`BUG-033`/`BUG-034`/`BUG-035`/`BUG-055` 的 DDP 语义纳入 **CPU gloo 2 进程**用例；但真实 NCCL 与 GPU 专属路径（如 `test_ema_cuda_resume.py`）只能人工验证（`TD-040`）。
- **E2E 只覆盖合成数据与 `configs/{classification,detection,segmentation}`**：`configs/examples/` 的外部真实数据模板被排除；公开预设的 split/collate/类别映射已有 CPU 单测（`test_preset_splits.py`/`test_preset_collate.py`/`test_preset_class_mapping.py`，`BUG-007`/`BUG-008`/`BUG-048` 回归）与 group 切分/伪标签/void/尺寸/切分指纹的构造级单测，但 DVX 真实数据链路与预设的真实下载目录布局在 CI 中仍零覆盖（`TD-029`/`TD-036`）；真实数据审计为只读手工（`docs/todo/real-data-audit.md`）。
- **发布门禁工程部分已补齐**（`TD-028` 缩窄，见 [tech-debt.md](../todo/tech-debt.md) 与 `ADR-0014`）：`verify` job 提供 tag-版本一致性与发布前快测，`build needs: verify`，sdist 内容与发行物版本有断言；剩余边界是 CPU-only、`workflow_dispatch` 无 tag 可校验、PyPI/TestPyPI environment 需人工登记且 TestPyPI 未实跑；**`publish-pypi` 条件误发风险**（`BUG-063` open，暂缓）。
- **文档检查已接入 CI**（`quality` job 的 `check_docs.py` + `test` job 的 inventory 漂移检查）；`check_docs.py` 含**文档-实现口径校验**（`stale_claim.*`）：失效配置键、旧 DDP 卡数要求、DINO 去噪「未修复」残留、未限定「仅任务指标」的 rank0 `val_*` 口径、**旧说法「`ema_last.pt` 仍无 rank0 守卫/多 rank 竞争写」已过时**（P2 反转；正向「仅 rank0 写」为真，`BUG-055` fixed），规则自测与真实仓库 0 error 由 `tests/test_tools/test_check_docs_stale_claims.py` 守护。**缺口**：`check_docs` 尚未实现 inventory→契约覆盖检查（`BUG-075` open）；`gen_docs_inventory --check` 只校验清单与代码一致、不校验契约是否覆盖清单项。提交前仍建议本地跑 `python tools/check_docs.py` 与 `python tools/gen_docs_inventory.py --check`。
- **工具覆盖/仓库卫生（新登记 open，暂缓）**：`benchmark.py` 零测试、`tools/` 不在覆盖率门禁（`BUG-073`）；`.gitignore` 未覆盖 `<repo>/project/data`（`BUG-074`）；`hparam_search` 默认 `work_root="runs"` 写仓库内（`BUG-072`）；`ADR-0010` 未标注被 `ADR-0014` 修订（`BUG-082`）。
- **基线数字漂移风险**：`ci.yml` 注释、`pyproject.toml` 注释与根 `README.md` 都可能残留旧基线；`status.md` 的 CI 静态预期仍为过时推算（`BUG-081` open）；唯一可信来源是 `docs/todo/status.md` 与 CI 产物，文档声称的历史数字不可复现时按 `BUG`/`TD` 处理。文档侧旧「v2.1 起/待发布」口径与不可复制示例登记为 `BUG-079`/`BUG-080`（open，暂缓）；本批指南/架构同步已尽量修正，证据行号以当前已发布树为准（P2 文档批次已随 v2.0.3 合入）。
- **打包用例重复执行**：`test` job 全量已含 `test_packaging.py`，随后又单独执行一遍，属成本债。
- **`skip` 不可见于绿色 CI**：CUDA/DDP/真实数据/可选依赖的 skip 让 CI 保持绿色，也掩盖了「这些路径从未在 CI 验证」的事实；新增 skip 必须写明原因并登记（`DR-TEST-08`）。
- **指标数值无参考对拍**：mAP/MaskAP 缺少与 pycocotools/torchmetrics 的 CI 对拍（`TD-027`；P2 的 Panoptic 对拍与 MaskAP 数值回归已在单测覆盖），decode 数值契约只覆盖部分检测器（`TD-026`）。

## 6. 相关文档

- `.github/workflows/ci.yml`、`.github/workflows/release.yml`、`MANIFEST.in`、`pyproject.toml`（`[tool.pytest.ini_options]`、`[tool.coverage.*]`、打包配置）
- [`layers.yaml`](layers.yaml)、[`tools/check_layering.py`](../../tools/check_layering.py)
- `docs/domain/testing-rules.md`、`docs/contracts/09-tools-cli.md`
- `ADR-0003`（分层与 AST 门禁）、`ADR-0010`（版本/打包/发布）、`ADR-0011`（基线/真相/归档）、`ADR-0014`（发布门禁）、`ADR-0015`（v2.1 P2 正确性修复）
- [01-module-map.md](01-module-map.md)、[03-training-runtime.md](03-training-runtime.md)
- `docs/todo/status.md`、`docs/todo/bugs.md`、`docs/todo/tech-debt.md`、`docs/todo/real-data-audit.md`
