# 工具与 CLI 契约（tools-cli）

> 状态: 草稿
> 受众: agent / 维护者
> 更新触发: 修改 `tools/` 下任一 CLI 的参数 / 默认值 / 退出码 / 产物 / 必填校验，或新增入口脚本时**必须**同步
> 相关: `docs/contracts/00-conventions.md`、`01-config.md`、`07-inference.md`、`08-export.md`、`ADR-0012`、`ADR-0013`、`BUG-012`、`BUG-013`、`BUG-030`、`BUG-042`、`BUG-044`、`BUG-048`、`docs/todo/status.md`

本文件规定 `tools/` 下入口脚本的命令行契约（参数、必填组合、内容校验、产物、退出码）。
`tools/check_docs.py` 是 P6 文档门禁工具，不属于本文件覆盖的运行入口；`tools/AGENTS.md`
（P4）负责目录局部导航。

## 1. 范围与稳定性

- 覆盖：`train.py` / `infer.py` / `export.py` / `init_dataset.py` / `check_dataset.py` /
  `benchmark.py` / `hparam_search.py` / `check_layering.py` 的参数与退出码契约。
- 不覆盖：被调用库代码的内部行为（见 `04`–`08` 对应契约）；输出日志格式（人类可读，非
  契约）；`configs/` 中的具体配置内容。
- 稳定性：参数名 / 必填性 / 退出码 / 产物路径属 `stable`，破坏性变更须 ADR + CHANGELOG +
  同步 `docs/guides/`；**没有任何跨脚本统一的退出码契约**（见 C-TOOL-01），不要假设。

## 2. 公开 API

### 2.1 全局 CLI 约定

#### C-TOOL-01 通用约定与退出码总原则

| 项 | 契约 |
|---|---|
| 形态 | 全部为 `python tools/<name>.py ...`；脚本自行 `sys.path.insert` 仓库根，无需先 `pip install -e .`；运行须在项目 conda 环境（torch 依赖） |
| `--cfg-options` | `nargs="*"`，元素形如 `a.b.c=value`；按点号路径写入配置；值按 bool（`true/false`）→ null（`null/none`）→ int → float → YAML 子集（`[...]`/`{...}`）→ 字符串顺序解析；缺 `=` 抛 `ValueError`。仅 train/infer/export 暴露 |
| `--trusted` | 仅 infer/export（train 无）：控制 `torch.load(weights_only=not trusted)`。完整 Trainer checkpoint 含优化器/RNG 等非张量状态，**必须** `--trusted`；该开关等价于允许 pickle 反序列化，只对来源可信文件使用 |
| 工作目录 | 训练产物默认在代码库外 `~/dvisionix_runs/<experiment>/<时间戳>-<配置哈希>/`（`DVISIONIX_WORK_DIR` / `--work-dir` 覆盖）；推理/导出/检查类脚本只写显式 `--output`/`--json`/`--out` 指定路径；数据与训练产物不得入库 |
| 退出码总原则 | **无统一「成功 0 / 失败 1」契约**：train/infer/export 不捕获异常（traceback + 1）；export 仅 verify 不一致主动 `sys.exit(1)`；hparam_search 吞 trial 失败恒 0；benchmark 隔离模式场景失败仍 0。argparse 参数错误恒为 2 |
| 产物数字 | 版本/测试数/覆盖率等状态数字只在 `docs/todo/status.md`；CLI 输出中的运行数字（耗时、max_diff、样本数）属运行时输出，不是项目状态 |

逐脚本退出码矩阵（触发条件）：

| 脚本 | 0 | 1 | 2 |
|---|---|---|---|
| train | 训练完成 | 任意未捕获异常（配置/数据/模型/OOM…） | argparse 参数错误 |
| infer | 全部图片成功 | 任意未捕获异常（`ConfigError`/`FileNotFoundError`/`CheckpointError`…） | argparse |
| export | 导出成功（含 `--verify` 通过） | `--verify` 不一致；其它未捕获异常 | argparse |
| init_dataset | 草稿生成/打印成功 | 领域异常或 `OSError` | argparse |
| check_dataset | `ok=True` | `ok=False` 或领域异常 | argparse |
| benchmark | 正常输出 / `--list` | 非隔离模式下场景异常未捕获 | argparse（含未知场景） |
| hparam_search | 汇总写出（**含全部 trial 失败**） | 自身未捕获异常（如 param-spec 非法） | argparse |
| check_layering | 无违规或 `--no-fail` | 存在分层违规 | 清单/目录错误（`ManifestError`） |

### 2.2 `tools/train.py`

#### C-TOOL-02 train

| 项 | 契约 |
|---|---|
| 必填 | `--config <yaml>` |
| 可选 / 默认 | `--cfg-options`（空）；`--resume`（默认 None：`auto`/`latest`/显式 ckpt 路径）；`--work-dir`（默认 None→`~/dvisionix_runs/...`）；`--devices`（默认 None，如 `"0,1"`，映射 `cuda:<id>`）；`--strategy`（默认 None→配置/auto，可选 `auto`/`ddp`/`none`）；`--force`（store_true，忽略 resume 新起 run） |
| 内容校验 | 必填键 `task_type` / `model.num_classes` / `training.num_epochs`（`multi_task_classification` 免 `model.num_classes`）；`validate_schema` 对顶层/训练段未知键只告警、对 `model`/`data`/`loss`/`metrics` 未知子键抛 `ConfigError`（`BUG-049` fixed@34dd785）；`metrics`/`loss` 形态在装配期校验（list / 单 dict / `{指标名: 参数}` 映射 / 字符串；非法抛 `ConfigError`，`BUG-030` fixed@94fd235）；`--resume` 与 `--force` 同时给出时 `--force` 优先 |
| 装配顺序 | config → task → transforms(task) → data → model → trainer（`--cfg-options` 在 `from_yaml` 后立即生效）；`model.pretrained_backbone` / `training.pretrained_backbone` 存在时 `load_backbone`；构建模型/任务后执行 `validate_aux_strides` 校验 YOLOv9 辅助头真实 stride 与损失端一致（`BUG-011` fixed@f1b3675） |
| 产物 | `work_dir/`：`config.resolved.yaml`、`logs/`、`tb/`、`history.csv`、`best_metrics.csv`、`checkpoints/best.pt|last.pt`；EMA `save_final` 时 `ema_last.pt`；`training.export_best_onnx=true` 时 `best.onnx` + `best.onnx.json`（**DDP 下仅 rank0 写**，`BUG-010` fixed@5c3b316）；合成数据缓存 `work_dir/.cache/synthetic/` |
| 退出码 | 成功 0；任何异常未捕获 → traceback + 1；argparse 2。脚本内**没有** try/except 或 `sys.exit` |
| 数据入口 | 公开数据集预设的 train/val 由入口分别以 `train=True/False` 构造；配置里写 `data.split`/`data.image_set` 抛 `ConfigError`（`BUG-007` fixed@6b45ae8）；`data.dataset: dvx` 需 `data.spec`，缺失抛 `ConfigError` |
| 已知偏差 | `ema_last.pt` 无 rank0 守卫 → `BUG-055`；合成数据 PNG 多 rank 并发写 → `BUG-031`；`training.pretrained_backbone` 不在 schema 白名单 → `BUG-050`。（`BUG-030` 的 `metrics`/`loss` list 配置崩溃已修复，`metrics`/`loss` 现支持 list / 单 dict / `{指标名: 参数}` 映射 / 字符串。） |

### 2.3 `tools/infer.py`

#### C-TOOL-03 infer

| 项 | 契约 |
|---|---|
| 必填 | `--config` / `--checkpoint` / `--input` / `--output` |
| 可选 / 默认 | `--task-type`（默认 None → 取配置 `task_type`）；`--device`（默认 `auto`）；`--trusted`（store_true）；`--save-json`（`BooleanOptionalAction`，默认 True，可 `--no-save-json`）；`--save-vis`（store_true）；`--cfg-options`（空） |
| 内容校验 | `--task-type` 与配置都缺 `task_type` → `ConfigError`；配置缺 `model` → `ConfigError`；checkpoint 不是文件 → `FileNotFoundError`；`--input` 路径不存在或目录无支持图片 → `FileNotFoundError`；图片扩展名 `.jpg/.jpeg/.png/.bmp`（递归、排序） |
| 产物 | 每图 `<stem>.json`；`--save-vis` 时 `<stem>_vis.jpg`；stdout `[i/N] path` 与结尾汇总；输出目录自动创建 |
| 退出码 | 成功 0；异常未捕获 → 1；argparse 2 |
| 已知偏差 | 递归目录同名文件按 stem 平铺覆盖、未读 `cfg.task` 阈值、JSON 无 schema 校验 → `BUG-047`（P2 open）。MaskFormer/Mask2Former full 模式（dict 输出）已由 `SegmentationPredictor` 按 dict 分派解码，不再崩溃（`BUG-044` fixed@b5427bf）。 |

### 2.4 `tools/export.py`

#### C-TOOL-04 export

| 项 | 契约 |
|---|---|
| 必填 | `--config` / `--checkpoint` / `--output` |
| 可选 / 默认 | `--format`（默认 `onnx`，无 choices）；`--dynamic-batch`（store_true，默认静态）；`--opset`（默认 17）；`--verify`（store_true）；`--trusted`（store_true）；`--device`（默认 `cpu`）；`--cfg-options`（空） |
| 内容校验 | 配置缺 `model` → `ConfigError`；`--format` 未注册 → `ConfigError`（列出已注册格式）；checkpoint 加载/结构不匹配 → `CheckpointError`；`tensorrt` 可构建但 `export` 抛 `NotImplementedError` |
| 产物 | `--output` 模型文件 + 固定 sidecar `<output>.json`（先 verify 后落盘，`parity_max_abs_diff` 已回填或 null） |
| 退出码 | 成功 0；`--verify` 不一致 → 1（模型与 sidecar 已写出）；其它异常未捕获 → 1；argparse 2 |
| 导出后端 | CLI **不暴露** `--backend`：固定 `trace`；`dynamo` 后端只能经 Python API `ONNXExporter.export(backend="dynamo")`，其语义（dynamo 需 onnxscript、不支持 `dynamic_axes`、导出在临时 eval 内执行、BN/Dropout 为推理态）见 `08-export.md` 的 `C-EXP-06`（`BUG-042` fixed@6abb074） |
| 已知偏差 | sidecar `preprocess.mean/std` 来自 `data.mean/std` 而非训练实际消费值 → `BUG-045`；`verify` 假通过 / `output_path_map` 错位 → `BUG-046` |

### 2.5 `tools/init_dataset.py`

#### C-TOOL-05 init_dataset

| 项 | 契约 |
|---|---|
| 必填 | `--root` / `--data-type`（choices：`classification` / `multi_task_classification` / `detection` / `segmentation`） |
| 可选 / 默认 | `--layout`（choices：`folder_per_class` / `labelme`，默认 None→自动推断）；`--task-dir`（append，相对 `--root` 的任务子目录，可重复）；`--out`（默认 None→打印到 stdout）；`--force`（允许覆盖已存在 `--out`） |
| 内容校验 | 只读扫描数据目录，**绝不**移动/改名/删除/写入数据目录；`--task-dir` 必须为非空相对路径且不含 `..`（否则 `DatasetSpecError`）；`data_type` 与 `layout` 的合法组合由 `schema.DATA_TYPE_LAYOUTS` 校验；输出末尾提示人工确认 classes 顺序（顺序即 label id，`DR-DATA-01`） |
| 产物 | `--out` 给定时写 YAML 草稿（已存在且无 `--force` 报错）；否则 stdout 输出 YAML，stderr 输出类别/样本摘要与告警；`--data-type segmentation` 草稿的 `classes[0]` 固定为 `__background__`（新增公开常量 `SEGMENTATION_BACKGROUND_CLASS`），labelme 同名背景标签去重（`BUG-009` fixed@751da65） |
| 退出码 | 成功 0；`DVisionixError` 或 `OSError` → 1（打印到 stderr）；argparse 2 |
| 已知偏差 | 无（`BUG-009` 分割草稿缺背景已修复；草稿类别顺序仍需人工确认，见 `DR-DATA-01`） |

### 2.6 `tools/check_dataset.py`

#### C-TOOL-06 check_dataset

| 项 | 契约 |
|---|---|
| 必填 | `--spec <dvx_dataset.yaml>` 与 `--preset <公开数据集注册名>` **二选一**（同时给出或都不给 → argparse `parser.error` 退出码 2）；`--preset` 必须同时给 `--preset-root` |
| 可选 | `--json`（store_true，stdout 只有 JSON）；`--split-preview`（store_true，按 `spec.splits` 构建切分并打印/输出）；预设模式：`--preset-root <DIR>` / `--preset-split {train,val}`（默认 `train`）/ `--preset-year <YEAR>`（COCO/VOC 覆盖）；DVX 审计：`--pred-score-min <FLOAT>`（临时覆盖 `parse.labelme.pred_score_min` 做伪标签阈值审计，不改 spec 文件）、`--group-audit`（按 group/session 审计近重复泄漏；spec 配置了 `splits.group_by` 时自动启用） |
| 内容校验 | 只读；DVX 模式检查 spec 合法性、标注扫描（缺 JSON 图片跳过并告警、跳过形状统计、越界/退化框、void/伪标签统计）、类别表、切分预览（空 train 等）；`--pred-score-min` 触发伪标签审计（`quality.pseudo_labels`：带分数样本比例、丢弃形状数、保留比例）；`--group-audit` 输出 `group_audit`（group 总数、跨 split group 数与样本数、示例）；预设模式（`BUG-048` fixed@76215ed）构建预设数据集并校验 label 越界/`id2label`/`raw_id_to_label` 映射；**warning 不影响退出码**，严重问题（spec/扫描失败、未知类别、类别表为空、切分失败/空 train、group 审计发现 ratio+group_by 跨 split、label 映射越界）计入 `ok=False` |
| 产物 | stdout 文本报告，或 `--json` 时合法 JSON（致命错误也保证 JSON 可解析；DVX 报告字段：`ok/spec_path/root/data_type/layout/seg_mode/ignore_index/num_classes/classes/total_samples/quality/split_preview/group_audit?/errors/warnings`；预设模式含 `preset/preset_root/split/...`）；不写文件 |
| 退出码 | `ok=True` → 0；`ok=False` 或领域异常 → 1（致命错误经 `_report_fatal`）；argparse 2 |
| 已知偏差 | 图像与 JSON 尺寸不一致只统计不判定；只统计不判定类问题 → `BUG-052`；伪标签/group 审计是「报告 + 明确判定」能力，默认开关仍需显式开启 |

### 2.7 `tools/benchmark.py`

#### C-TOOL-07 benchmark

| 项 | 契约 |
|---|---|
| 必填 | 无 |
| 可选 / 默认 | `--scenario`（默认 `all`，或场景名）；`--repeat`（int，默认 3，**声明但当前未实际使用** → TD）；`--isolate`（store_true，每场景独立子进程，含峰值内存）；`--json`（结果文件路径）；`--json-stdout`（内部用，仅输出 JSON）；`--list`（列出场景并退出 0） |
| 内容校验 | 未知场景 → `parser.error`（退出码 2）；固定随机种子与规模的场景，用于「先测后改」的前后对比；隔离子进程失败被记录为 `error` 字段并继续 |
| 产物 | stdout 报告；`--json` 时写报告 JSON（Python/torch/numpy 版本、device、isolated、results）；不写其它文件 |
| 退出码 | 正常/`--list` → 0；非隔离模式下场景内异常未捕获 → 1；argparse（含未知场景）→ 2；隔离模式子进程失败**仍返回 0**（结果为 ERROR 条目） |
| 已知偏差 | `--repeat` 未生效（TODO）；峰值内存只在单场景非隔离时归因；性能数字属运行时输出，不作为项目基线 |

### 2.8 `tools/hparam_search.py`

#### C-TOOL-08 hparam_search

| 项 | 契约 |
|---|---|
| 必填 | `--config` / `--param-spec`（YAML：`{点路径: [候选值,...]}` 非空 dict） |
| 可选 / 默认 | `--num-trials`（默认 None→笛卡尔积全组合；给定→随机采样）；`--monitor`（默认 `val_loss`）；`--mode`（choices `min`/`max`，默认 `min`）；`--max-jobs`（默认 1，**实际为分批串行**：批内逐进程 `subprocess.run`）；`--seed`（默认 0，随机采样用）；`--work-root`（默认 None→`runs`，实际根为 `<work-root>/search/`） |
| 内容校验 | param-spec 必须是 `{点路径: 候选列表}` 的 dict（`assert`，非法直接失败）；每个 trial 以子进程调用 `train.py`，参数经 `--cfg-options` 注入、`--work-dir <trial_dir>` 指定 |
| 产物 | `<work-root>/search/trial_<i:03d>/`（训练产物）；`<work-root>/search/search_results.csv`（列 = 网格键 + `--monitor` + `work_dir`；失败 trial 指标列留空） |
| 退出码 | 正常写完汇总 → 0；**trial 失败只 warning，不改变退出码**；自身未捕获异常 → 1；argparse 2 |
| 已知偏差 | 旧结果复用：不清理已存在 trial 目录，`best_from_history` 会向下搜索 `history.csv`，可能读到上一次运行结果 → `docs/todo/tech-debt.md`；`--max-jobs` 未实现并行 → TD；`assert` 作参数校验不友好 → TD |

### 2.9 `tools/check_layering.py`

#### C-TOOL-09 check_layering

| 项 | 契约 |
|---|---|
| 必填 | 无 |
| 可选 / 默认 | `--root`（默认脚本上两级仓库根）；`--manifest`（默认 `<root>/docs/architecture/layers.yaml`）；`--json`（机器可读输出）；`--no-fail`（有违规仍返回 0） |
| 内容校验 | AST 静态解析，不 import torch/被检查模块；规则 R1-R3（`DR-MODEL-01`）；清单/目录错误抛本地 `ManifestError`（继承 `ValueError`，非 `DVisionixError`） |
| 产物 | stdout 人类可读报告或 `--json`；不写文件 |
| 退出码 | 无违规 → 0；有违规且未 `--no-fail` → 1；`ManifestError`（清单/目录错误）→ 2；argparse 2 |
| 约束 | `docs/architecture/layers.yaml` 是 R1-R3 唯一事实来源；新增例外先登记再改代码（`DR-MODEL-01`） |

## 3. 模块级规则

| 规则 | 说明 | 关联 DR |
|---|---|---|
| 入口只做装配 | CLI 不重复实现库内前后处理/指标/解码，一律调用库 API | — |
| 配置驱动 | 参数优先于配置、配置优先于默认；`--cfg-options` 在加载后覆盖 | `DR-CFG-01` |
| 产物在库外 | 训练/推理/导出产物不得写入仓库（`--output` 显式路径除外） | `DR-CFG-06`、`DR-ART-01` |
| 数据只读 | `init_dataset` / `check_dataset` 只读扫描 `project/data/`；任何工具不得修改数据目录 | `DR-DATA-03` |
| 数字归属 | 项目状态数字只在 `docs/todo/status.md`，CLI 文档只引用不复制 | — |
| 退出码是契约 | 逐脚本矩阵（C-TOOL-01）变更属破坏性变更，须同步 `docs/guides/` 与 CHANGELOG（`AGENTS.md` §4.3） | — |

## 4. 错误、降级与可选依赖

- 错误呈现：train/infer/export 不捕获异常 → traceback + 退出码 1（无领域异常统一处理）；
  init_dataset/check_dataset 捕获领域异常打印中文提示并返回 1；check_layering 用本地
  `ManifestError` 返回 2；hparam_search 吞 trial 失败仅 warning。统一异常族使用不足
  → `BUG-053`。
- 可选依赖：`export` 需要 onnx/onnxruntime/onnxscript 等按需惰性导入（缺失降级见
  `08-export.md`）；`check_dataset` / `init_dataset` 依赖 PyYAML；`benchmark` 依赖 torch。
- 降级/吞错：hparam_search 的 trial 失败、benchmark 隔离模式的场景失败都被降级为
  warning/ERROR 条目；使用方不得以退出码 0 判断「全部成功」。
- 已修复（v2.0.2 P0 批次 `ADR-0012`）：`BUG-007`（预设 split/显式 `data.split` 被拒）、`BUG-009`（init_dataset 分割背景）、`BUG-010`（train 自动导出 ONNX 的 DDP 竞争）不再列为待修。
- 已修复（v2.0.2/v2.1 P1 批次 `ADR-0013`）：`BUG-030`（train 的 `metrics`/`loss` list/dict 配置形态）、`BUG-042`（dynamo 导出切 eval，仅 Python API 路径）、`BUG-044`（infer 对 full 模式 dict 输出崩溃）、`BUG-048`（`check_dataset --preset*` 类别映射校验）、`BUG-011`（train 装配期 `validate_aux_strides`）不再列为待修。
- 已知偏差（仍 open）：`BUG-047`（infer 输出覆盖/阈值/schema）、`BUG-055`（`ema_last.pt` 无 rank0 守卫）、`BUG-052`（check_dataset 尺寸不一致只统计不判定）、`BUG-031`（合成数据 PNG 多 rank 并发写）、`BUG-050`（`training.pretrained_backbone` 未接线）；hparam 旧结果复用 / `--repeat` 未用见 `docs/todo/tech-debt.md`。

## 5. 兼容性

- 参数名/默认值/退出码变更属**破坏性变更**：必须 ADR + CHANGELOG + `docs/guides/` +
  `docs/domain/artifact-contract.md`（若涉及产物）。新增可选参数不算破坏性变更。
- v2.0.2 正确性批次（`ADR-0012`）：train 入口新增「预设数据键冲突」错误（`data.split`/
  `data.image_set` → `ConfigError`，`BUG-007`）、DDP 下自动导出改为 rank0-only
  （`BUG-010`）、init_dataset 分割草稿强制 0 号背景（`BUG-009`）。这些是行为变更而非
  参数/退出码变更，但会改变既有配置的可运行性。
- v2.1 P1 批次（`ADR-0013`，已随 v2.0.2 发布）：train 的 `metrics`/`loss` 配置形态修复（`BUG-030`）；
  check_dataset **新增可选参数** `--preset`/`--preset-root`/`--preset-split`/
  `--preset-year`/`--pred-score-min`/`--group-audit`（`--spec` 与 `--preset` 二选一，属
  新增能力、不破坏旧调用；新增审计字段见 `C-TOOL-06`）；infer 对 MaskFormer/Mask2Former
  full 模式不再崩溃（`BUG-044`）；export CLI 仍固定 trace 后端（dynamo 仅 Python API）。
  均为新增可选参数/能力修复，参数名与既有退出码语义不变。
- 不引入统一退出码语义；若未来统一，必须作为 ADR 记录并保留旧脚本行为或提供迁移期开关。
- CLI 产物路径（`<stem>.json`、`<output>.json`、`search_results.csv`、`best.onnx.json`）是
  下游脚本依赖的产物契约，改名前需评估外部使用。
- `--trusted` 的安全语义不得放宽（默认安全模式）；把默认改为 `weights_only=False` 属安全
  破坏性变更，必须人工决策。

## 6. 与 inventory 的一致性

- `tools/` 下脚本不属于库公开 API，`contracts/_inventory.md` 不生成其条目；本文件是 CLI 契约
  的唯一来源。
- 与库内契约的分工：train 的配置键/任务语义见 `01-config.md` / `05-training.md`；infer 的
  `Results`/反变换见 `07-inference.md`；export 的 `ExportResult`/sidecar 见 `08-export.md`。
- 新增入口脚本必须：套 `docs/_templates/` 对应的 guide、登记 `docs/README.md` 索引、
  在本文件补 C-TOOL 条目与退出码矩阵、更新 `docs/guides/`。
- `tools/check_docs.py`（P6 文档门禁）与 `tools/AGENTS.md`（P4）不属本文件覆盖的运行入口。
