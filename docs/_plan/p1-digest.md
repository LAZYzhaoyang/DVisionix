# P1 事实底稿（临时工作区，P7 删除）

> 状态: 草稿（临时参考，不属于正式文档体系）
> 受众: agent（P2–P5 执行者）
> 更新触发: P1 事实抽取完成时写入；P2–P5 期间如有新事实可追加；P6 由 `tools/check_docs.py --update-inventory` 固化后、P7 删除本目录
> 相关: `docs/README.md`、`docs/contracts/_inventory.md`（P6 生成）、`docs/domain/`、`docs/todo/`

本目录是 P1 四个只读审计（API inventory / 隐式规则收割 / 旧文档盘点 / CodePlan 引用清点）的**浓缩事实底稿**。内容以代码实测为准；引用行号基于 v2.0.1 HEAD `7c10e8f`。完整原始报告未落盘（在会话记录中），本文件保留执行必须的事实与规则。

---

## A. 注册表与公开导出（供 contracts/_inventory 与 04-models）

- **注册表（运行时实测）**：13 个 Registry，**372 条注册 / 187 个唯一实现**。
  - MODELS 36 / BACKBONES 26 / NECKS 6 / HEADS 83 / LAYERS 58 / DATASETS 23 / TRANSFORMS 40 / TASKS 8 / LOSSES 48 / METRICS 29 / EXPORTERS 2 / OPTIMIZERS 4 / SCHEDULERS 9。
  - 双注册（类名 + snake_case）：MODELS/BACKBONES/LAYERS/NECKS/HEADS/DATASETS/TRANSFORMS/LOSSES/METRICS；**TASKS/OPTIMIZERS/EXPORTERS 单键**；SCHEDULERS 为函数键 + 别名（one_cycle 等）。
  - 计数必须以运行时 `Registry.keys()` 为准，**不能数装饰器行数**（装饰器 347 行 ≠ 372 条；TASKS 8 个是循环注册）。
- **惰性导入**：仅 `import dvisionix` 时 10 个注册表均为 0；必须 import `dvisionix.models/training/data/metrics/export` 触发注册。根包懒导出只覆盖 9/13 注册表（`LAYERS`/`EXPORTERS`/`OPTIMIZERS`/`SCHEDULERS` 不在根）。
- **导出面缺口**：9 个预设数据集类（CIFAR/ImageNet/COCO/VOC/Cityscapes/ADE20K）注册进 DATASETS 但不在 `dvisionix.data` 顶层导出，只能从 `dvisionix.data.presets` 取；`dvisionix.models.__all__` 有重复 `RTDETRHead`；`Registry.keys()` docstring 称排序，实际插入序。
- **注册项 docstring**：SCHEDULERS 7/9 为空、timm 工厂取工厂 docstring；其余 12 个注册表 0 空。
- 仅 `type`（大写类名）与 `name`（snake）两种主键；`_name_` 已废弃（仅当值是注册键时消费并告警）；重复注册默认抛 `KeyError`。

## B. CLI 退出码矩阵（供 contracts/09-tools-cli）

| 脚本 | 必填 | 关键行为 | 退出码事实 |
|---|---|---|---|
| train.py | `--config` | 内容必填 `task_type`/`model.num_classes`/`training.num_epochs`（multi_task 免 num_classes） | 成功 0；**无 try/except、无 sys.exit** → 异常 traceback + exit 1 |
| export.py | `--config --checkpoint --output` | `--format` 无 choices，未注册格式抛 `ConfigError` | 成功 0；`--verify` 不一致 `sys.exit(1)`；其余异常未捕获 → 1 |
| infer.py | `--config --checkpoint --input --output` | 缺 task_type/model → `ConfigError`；checkpoint 缺失 → `FileNotFoundError` | 成功 0；异常未捕获 → 1 |
| hparam_search.py | `--config --param-spec` | 逐 trial 子进程；`--max-jobs` 实际串行 | **trial 失败仅 warning → 恒 0**（除自身异常） |
| benchmark.py | 无 | `--repeat` 声明但未使用（已知债） | 正常/list → 0；未知场景 → argparse 2；场景内部 ERROR 仍 0 |
| check_dataset.py | `--spec` | `--json` / `--split-preview` | 0 通过 / 1 `ok=False` 或领域异常 |
| check_layering.py | 无 | 默认清单 `docs/architecture/layers.yaml` | 0 无违规 / 1 违规（`--no-fail` 改 0）/ 2 ManifestError |
| init_dataset.py | `--root --data-type` | `--layout`/`--task-dir`/`--out`/`--force` | 0 成功 / 1 领域异常或 OSError |

> 结论：**没有统一「成功 0 / 失败 1」契约**；`09-tools-cli.md` 必须逐脚本列退出码与触发条件，并记录 hparam/benchmark 吞失败（> 记 `TD`/`BUG`）。

## C. 异常族事实（供 conventions/06）

- 13 类：`DVisionixError` → `ConfigError`/`RegistryError`/`DatasetError`(→`DatasetSpecError`/`AnnotationError`/`SplitError`)/`TaskModelMismatchError`/`TaskDataMismatchError`/`ModelOutputMismatchError`/`CheckpointError`/`InferenceError`/`ExportError`；`__str__` 自动拼「提示：hint」。
- 实际 raise（dvisionix+tools 共约 290 次领域异常）：DatasetSpecError 97 / SplitError 60 / InferenceError 37 / AnnotationError 33 / ConfigError 17 / TaskDataMismatchError 12 / CheckpointError 8 / DatasetError 5 / TaskModelMismatchError 1；**RegistryError / ModelOutputMismatchError / ExportError / DVisionixError 直接 raise = 0**。
- 裸异常热点：`config/schema.py` 16 处 ValueError、`training/trainer.py` 16、`export/onnx_exporter.py` 8、`registry.py` 6、`data/transforms/geometric.py` 6、`models/layers/builder.py` 6。
- `tools/check_layering.py` 本地 `ManifestError` 继承 `ValueError` 而非 `DVisionixError`。

## D. 配置键差集（供 contracts/01-config 与 domain/config-semantics）

- schema 白名单：顶层 11 / TRAINING_KEYS 26 / CHECKPOINT_KEYS 5 / EARLY_STOPPING_KEYS 6；`TASK_TYPES` 5（含 multi_task_classification、simclr）。
- **schema 只覆盖一层**：`model`/`data`/`loss`/`optimizer`/`scheduler`/`metrics`/`ema` 子键完全不做键校验（默认 YAML 42–45 键，`validate_schema` 仍 warnings=[]）。
- 差集：schema 认但默认 YAML 没有 13 键（顶层 `experiment_name`/`metrics`/`task`；training 9：`ema`/`find_unused_parameters`/`learning_rate`/`non_blocking`/`persistent_workers`/`pin_memory`/`prefetch_factor`/`resume_from`/`weight_decay`；early_stopping `restore_best_weights`）。
- 已知坑：`training.pretrained_backbone` 被 `tools/train.py:381` 读取但不在白名单 → 配置即触发「未知键」误导告警。
- 默认组合法性实测：三套 `Config.from_default` warnings=[]；`configs/examples/*.yaml` 的 `data.spec` 是占位路径（不可直接训练）。

## E. 测试口径（供 architecture/04-quality-gates）

- `pytest` markers：`unit/integration/slow/cuda/ddp`，`--strict-markers`。
- 静态：88 个测试 .py（78 个 test_*.py）、942 个 `def test_`、38 处 parametrize。
- **1090 收集公式** = 942 − 38 + 186，其中 186 = 147（35 个可静态解析的参数化展开）+ 17（`test_e2e_configs` 的 17 个可训练配置）+ 2×11（`test_model_contracts` 的 11 个检测器）。
- skip 分类：`importorskip` 32（torch 25/timm 4/onnx 1/onnxscript 1/albedo 1）；`skipif` 18；`skip` 0；xfail 运行时 0（`KNOWN_BROKEN` 空）。
- CPU CI 静态预期 ≈ 1075 passed / 15 skipped（5 CUDA + 1 ddp smoke + 1 onnxscript + 8 真实数据）。
- 覆盖率门槛只在 CI 命令行（`--cov-fail-under=90`），pyproject 无 `fail_under`；mypy 信息性。

## F. 隐式规则收割结论（供 domain/，共 70 条候选）

- 规模：BOX 9 / DATA 11 / TRAIN 14 / CFG 7 / MODEL 13 / ART 8 / TEST 8。
- **已与 AGENTS 对齐的 ID**：`DR-MODEL-01`（分层 R1-R3）、`DR-MODEL-02`（新组件成套交付）。
- TOP 10 必须显性化（按风险）：
  1. `DR-TRAIN-13` DDP 标量 loss 是本地分片、无 all-reduce；scheduler 各 rank 独立 step（**待修 BUG**）
  2. `DR-TRAIN-01` rank0 写盘 + 早停 rank0 决策 + epoch 末广播
  3. `DR-TRAIN-11/12` resume 一致性校验 + `module./_orig_mod.` 前缀剥离
  4. `DR-TRAIN-05` EMA 换权重时机（验证 begin/end）+ resume 保留影子（**GPU+resume 待修 BUG**）
  5. `DR-DATA-03/04` 切分三不变量（不重叠/完整覆盖/train 非空）+ ratio 确定性；**切分不变量 ≠ 语义去重**（真实数据近重复泄漏是方法学问题）
  6. `DR-BOX-01/04/07` 数据层 xyxy 像素 vs 模型归一化 cxcywh vs decode 像素 xyxy；DVX 背景=0 与训练侧 ignore_index=255 是两套语义
  7. `DR-MODEL-03` decode 统一签名/关键字/输出契约（`test_model_contracts.py` 门禁；**DDP 包装下调用会崩，待修**）
  8. `DR-ART-02/03` `history.csv` 无 epoch 列（行序即 epoch）、`best_metrics.csv` 单行 + monitor 键
  9. `DR-TRAIN-03` monitor 键必须真实存在，否则 best/早停/plateau 静默失效
  10. `DR-CFG-05` 配置哈希参与 workdir 与 resume 校验；`resume` 键入哈希是已知坑
- **规则与文档冲突清单（P2 必须修正文档）**：①「rank≠0 的 val_* 恒为 0」只有 task 指标成立，loss 是分片值；②EMA 配置键实为 `training.ema` 非 `training.callbacks`；③「DDP 需 2+ CUDA 卡」不适用于 CPU gloo 用例；④`ema_last.pt` 与 `best.onnx` 无 rank0 守卫；⑤`docs/data.md:397`「随机种子」实为 split 名派生确定性种子；⑥DINO 去噪目标仍错，文档称已修复；⑦`00-conventions` 需为 CIFAR 下载 IO 与 Trainer 内部 set_seed 登记例外。

## G. 旧文档盘点结论（供 P2/P3/P4）

- **整体归档（12 文件）**：`CodePlan.md`（拆分后）、`docs/history/README.md`、`v1.1_changes.md`、`v1.1_plan.md`、`v2_p0_p1/p2/p3/p4/p5_contract.md`（5 份）。
- **保留并重写/拆分（15 篇）**：根 README、CHANGELOG（只修链）、新 docs/README + 12 篇使用文档。
- **新体系必须合并的重复主题（12 类）**：测试/基线数字（≥9 处）、安装/quickstart、Windows conda 提示（4 处）、`use_giou` 迁移（3 处且互相矛盾）、模型能力声明（3 处）、组件清单/数量（4 处口径不一）、产物布局、DVX 数据说明、collate_fn 注意、tools/CLI 清单（4/5/8 口径不一）、环境事实、架构/分层规则。
- **最容易被漏掉的 10 条事实**（完整列表见 P1 报告，摘要）：decode 统一关键字契约（score/iou/max_detections）、`maskformer_decode` 在 `postprocess.py:66`、`use_giou` 已移除及迁移映射、`val_` 前缀与多任务 `<task>_<metric>`、DVX 切分不变量、分割背景类两套语义、DataLoader 必须显式传 collate_fn、三级契约触发时机、多任务 DDP 必须 `find_unused_parameters`、推理反变换与 RGB/BGR 约定。
- 旧文档中**已确认过时/错误**的 18 条断言逐条成立（含行号修正：CHANGELOG multicls 在 `:111` 而非 :169）。
- 修正：v1.1.1 为 **N-1..N-14**（14 项），CodePlan/新 decisions README 曾写 N-1..N-11，已修。

## H. CodePlan 引用迁移（供 P5，硬约束）

- 基线：**101 处 / 51 文件**（HEAD）。分类：A 现行规则 28 / B 历史证据 61 / C 规划 6 / D 基线数字 3 / E 自指 3。
- **处置原则（重要，与 AGENTS §4.8 一致）**：
  - 代码/测试注释（56 处）→ `ADR-0009` + 对应 `DR-*/C-*`；**不得**在代码里写章节号或 archive 路径。
  - 文档链接 3 处（CHANGELOG:4、v1.1_changes:7、v1.1_plan:5）→ P4 改指 `docs/todo/roadmap.md`/`status.md`/`archive/v1.1-plan.md`。
  - `layers.yaml` 4 处 reason → 改 `DR-MODEL-01 例外`（check_layering 只校验 reason 非空，零语义风险）。
  - 归档快照 9 处 → 不改正文（P4 加 banner）。
  - `ci.yml:8` / `pyproject.toml:143` 基线数字 → 删数字、链 `04-quality-gates.md`/`status.md`；`tools/train.py:14` 改链 `contracts/01-config.md`。
  - 3 处自指随 CodePlan 删除。
- **相位顺序**：P2 先定稿 ADR-0009 与 `DR/C` ID（只做机械替换 60 处 + 随拆分消解 23 处 + 2 处小改）；P4 才生成 archive 并做链接重定向与锚点回填（否则先产生死链）。
- 范围外补充：`pyproject.toml`（3 处）与 `dvisionix.egg-info/PKG-INFO`（构建产物，重建即消失）需一并处理。
- P6 最终 DoD grep 白名单：`docs/archive/(legacy-codeplan|README)`、`docs/README.md`、`CHANGELOG.md`、`docs/history/`、`CodePlan.md` 自身。

## I. P2 启动前需定稿的 ID/文档顺序（建议）

1. 先写：`docs/decisions/0009-v1.1-semantics-fixes.md`（历史语义修复，含 D1-D20、N-1..N-14 结论）、`0003`（分层）、`0011`（基线/真相/归档）。
2. 再写：`docs/domain/model-dev-rules.md`、`training-semantics.md`（TOP 规则）、`artifact-contract.md`、`data-semantics.md`、`coordinates-and-masks.md`。
3. 再写：`docs/contracts/04-models.md`、`05-training.md`、`08-export.md`、`03-data.md`、`01-config.md`、`09-tools-cli.md`。
4. 最后：`architecture/*`、`goals` 与 `guides/*`（可并行）。
5. 规则状态口径：P0/P1 审计问题在规则中一律标「待修（BUG-xxx）」，**不得写成现状**；BUG 编号在 `docs/todo/bugs.md`（P2）建立后回填。
