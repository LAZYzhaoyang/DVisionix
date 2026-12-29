# 工具与 CLI 契约（tools-cli）

> 状态: 草稿
> 受众: agent / 维护者
> 更新触发: 修改 `tools/` 下任一 CLI 的参数 / 默认值 / 退出码 / 产物 / 必填校验，或新增入口脚本时**必须**同步
> 相关: `docs/contracts/00-conventions.md`、`01-config.md`、`07-inference.md`、`08-export.md`、`ADR-0012`、`ADR-0013`、`ADR-0018`（S1-D v2 CLI/`convert_dataset`）、`BUG-012`、`BUG-013`、`BUG-030`、`BUG-031`、`BUG-042`、`BUG-044`、`BUG-047`、`BUG-048`、`BUG-050`、`BUG-052`、`BUG-053`（fixed）、`BUG-063`/`065`/`069`/`072`/`073`/`077`/`078`（open）、`TD-049`、`docs/todo/status.md`

本文件规定 `tools/` 下入口脚本的命令行契约（参数、必填组合、内容校验、产物、退出码）。
`tools/check_docs.py` 是 P6 文档门禁工具，不属于本文件覆盖的运行入口；`tools/AGENTS.md`
（P4）负责目录局部导航。

## 1. 范围与稳定性

- 覆盖：`train.py` / `infer.py` / `export.py` / `init_dataset.py` / `check_dataset.py` /
  `convert_dataset.py` / `benchmark.py` / `hparam_search.py` / `check_layering.py` 的参数与退出码契约。
- 不覆盖：被调用库代码的内部行为（见 `04`–`08` 对应契约）；输出日志格式（人类可读，非
  契约）；`configs/` 中的具体配置内容。
- 稳定性：参数名 / 必填性 / 退出码 / 产物路径属 `stable`，破坏性变更须 ADR + CHANGELOG +
  同步 `docs/guides/`；**没有任何跨脚本统一的退出码契约**（见 C-TOOL-01），不要假设。
  **工具测试/覆盖率缺口（`BUG-073` open）**：`benchmark.py` 无专项测试、`tools/` 不在覆盖率门禁内；
  CLI 异常统一捕获/退出码契约仅 `check_dataset`/`init_dataset` 覆盖（`TD-049`）。

## 2. 公开 API

### 2.1 全局 CLI 约定

#### C-TOOL-01 通用约定与退出码总原则

| 项 | 契约 |
|---|---|
| 形态 | 全部为 `python tools/<name>.py ...`；脚本自行 `sys.path.insert` 仓库根，无需先 `pip install -e .`；运行须在项目 conda 环境（torch 依赖） |
| `--cfg-options` | `nargs="*"`，元素形如 `a.b.c=value`；按点号路径写入配置；值按 bool（`true/false`）→ null（`null/none`）→ int → float → YAML 子集（`[...]`/`{...}`）→ 字符串顺序解析；缺 `=` 抛 `ValueError`。仅 train/infer/export 暴露 |
| `--trusted` | 仅 infer/export（train 无）：控制 `torch.load(weights_only=not trusted)`。完整 Trainer checkpoint 含优化器/RNG 等非张量状态，**必须** `--trusted`；该开关等价于允许 pickle 反序列化，只对来源可信文件使用 |
| 工作目录 | 训练产物默认在代码库外 `~/dvisionix_runs/<experiment>/<时间戳>-<配置哈希>/`（`DVISIONIX_WORK_DIR` / `--work-dir` 覆盖）；推理/导出/检查类脚本只写显式 `--output`/`--json`/`--out` 指定路径；数据与训练产物不得入库 |
| 退出码总原则 | **无统一「成功 0 / 失败 1」契约**：train/infer/export 不捕获异常（traceback + 1）；export 仅 verify 不一致主动 `sys.exit(1)`；init_dataset/check_dataset/convert_dataset 捕获 `DVisionixError`/`OSError` 打印中文提示并返回 1；hparam_search 吞 trial 失败恒 0；benchmark 隔离模式场景失败仍 0；check_layering 清单/目录错误返回 2。argparse 参数错误恒为 2。`ExportError`/`RegistryError` 均为 `DVisionixError`（`ExportError` 兼 `RuntimeError`），可被统一捕获 |
| 产物数字 | 版本/测试数/覆盖率等状态数字只在 `docs/todo/status.md`；CLI 输出中的运行数字（耗时、max_diff、样本数）属运行时输出，不是项目状态 |

逐脚本退出码矩阵（触发条件）：

| 脚本 | 0 | 1 | 2 |
|---|---|---|---|
| train | 训练完成 | 任意未捕获异常（配置/数据/模型/OOM/合成数据等待失败…） | argparse 参数错误 |
| infer | 全部图片成功 | 任意未捕获异常（`ConfigError`/`FileNotFoundError`/`CheckpointError`/`InferenceError`…） | argparse |
| export | 导出成功（含 `--verify` 通过） | `--verify` 不一致；`ExportError`/`CheckpointError`/`ConfigError` 等未捕获异常 | argparse |
| init_dataset | 草稿生成/打印成功 | 领域异常或 `OSError` | argparse |
| check_dataset | `ok=True` | `ok=False`（含 JSON 声明尺寸与图片实际尺寸不一致、source/group 审计发现违规等）或领域异常 | argparse |
| convert_dataset | 转换成功（`reference`/`copy`） | 领域异常/`OSError`（spec 非法、输出冲突/位于源 root/非空、报告已存在、转换失败等） | argparse |
| benchmark | 正常输出 / `--list` | 非隔离模式下场景异常未捕获 | argparse（含未知场景） |
| hparam_search | 汇总写出（**含全部 trial 失败**） | 自身未捕获异常（如 param-spec 非法） | argparse |
| check_layering | 无违规或 `--no-fail` | 存在分层违规 | 清单/目录错误（`ManifestError`） |

### 2.2 `tools/train.py`

#### C-TOOL-02 train

| 项 | 契约 |
|---|---|
| 必填 | `--config <yaml>` |
| 可选 / 默认 | `--cfg-options`（空）；`--resume`（默认 None：`auto`/`latest`/显式 ckpt 路径）；`--work-dir`（默认 None→`~/dvisionix_runs/...`）；`--devices`（默认 None，如 `"0,1"`，映射 `cuda:<id>`）；`--strategy`（默认 None→配置/auto，可选 `auto`/`ddp`/`none`）；`--force`（store_true，忽略 resume 新起 run） |
| 内容校验 | 必填键 `task_type` / `model.num_classes` / `training.num_epochs`（`multi_task_classification` 免 `model.num_classes`）；`validate_schema` 对顶层/训练段未知键只告警、对 `model`/`data`/`loss`/`metrics` 未知子键抛 `ConfigError`（`BUG-049` fixed@34dd785）；`data.return_meta` 抛 `ConfigError`（`BUG-050` fixed@880426a）；`training.pretrained_backbone` 兼容旧位置并给迁移提示（`model.pretrained_backbone` 优先）；`checkpoint.filename`/`save_every_n_epochs`/`max_epoch_checkpoints` 接线到 `ModelCheckpoint`；`data.max_boxes`（≥1 整数）透传合成检测；`metrics`/`loss` 形态在装配期校验（list / 单 dict / `{指标名: 参数}` 映射 / 字符串；非法抛 `ConfigError`，`BUG-030` fixed@94fd235）；`--resume` 与 `--force` 同时给出时 `--force` 优先；plateau 缺 monitor / `one_cycle` 总步数非法 / `linear_warmup` 非法主调度器在构建期 `ConfigError`（`BUG-035`） |
| 装配顺序 | config → task → transforms(task，接收 `data.mean/std` 解析后的归一化) → data → model → trainer（`--cfg-options` 在 `from_yaml` 后立即生效）；`resolve_pretrained_backbone(cfg)`（`model.pretrained_backbone` 优先 → 旧位置 `training.pretrained_backbone`）存在时 `load_backbone`；构建模型/任务后执行 `validate_aux_strides` 校验 YOLOv9 辅助头真实 stride 与损失端一致（`BUG-011` fixed@f1b3675） |
| 合成数据（`BUG-031` fixed@4a46ec3） | 缓存 `work_dir/.cache/synthetic/`（或 `--work-dir`）；**仅 rank0 原子生成 PNG + mask + hidden `.synthetic_ready_<split>_<digest>`/`.synthetic_failed_<split>_<digest>` 标记**（标记指纹含 task/split/样本数/类别数/尺寸/`max_boxes`）；非 rank0 轮询等待 ready（默认超时 `_SYNTHETIC_WAIT_TIMEOUT=600s`，每 0.05s），收到 failed 标记立即 `RuntimeError`；rank0 写失败写 failed 标记并抛清晰错误，失败传播到等待 rank；`_is_rank0_process` 用进程组 + torchrun `RANK`/`WORLD_SIZE` 回退；单进程改为**原子覆盖**（不再「跳过已有文件」）；非 rank0 等待后校验文件齐全 |
| 产物 | `work_dir/`：`config.resolved.yaml`、`logs/`、`tb/`、`history.csv`、`best_metrics.csv`、`checkpoints/best.pt` / `last.pt`（及 `checkpoint.filename`/`save_every_n_epochs`/`max_epoch_checkpoints` 触发的存档）；EMA `save_final` 时 `ema_last.pt`（**仅 rank0 原子写盘**，`BUG-055` fixed@bd419ec）；`training.export_best_onnx=true` 时 `best.onnx` + `best.onnx.json`（**仅 rank0 写**，`BUG-010` fixed@5c3b316）；合成数据缓存 `work_dir/.cache/synthetic/` |
| 退出码 | 成功 0；任何异常未捕获 → traceback + 1；argparse 2。脚本内**没有** try/except 或 `sys.exit` |
| 数据入口 | 公开数据集预设的 train/val 由入口分别以 `train=True/False` 构造；配置里写 `data.split`/`data.image_set` 抛 `ConfigError`（`BUG-007` fixed@6b45ae8）；`data.dataset: dvx` 需 `data.spec`，缺失抛 `ConfigError`；`data.mean/std` 经 `resolve_normalization` 透传任务 transforms（`BUG-045`） |
| 已知偏差 | `task` 段未做 schema 校验且 `LinearEvalTask` 的 `**kwargs` 会吞拼写（`BUG-069` open）；`LinearEvalTask`+DDP/compile 包装访问 `model.backbone` 崩（`BUG-056` open）；空 train loader 静默跑空 epoch（`BUG-070` open）；`ema_last.pt` 仅 rank0 写盘已生效，但 DDP 产物键仍带 `module.` 前缀（既有行为，`BUG-055` 说明）。`training.ema` 未知子键静默（`BUG-062` open）。 |

### 2.3 `tools/infer.py`

#### C-TOOL-03 infer

| 项 | 契约 |
|---|---|
| 必填 | `--config` / `--checkpoint` / `--input` / `--output` |
| 可选 / 默认 | `--task-type`（默认 None → 取配置 `task_type`）；`--device`（默认 `auto`）；`--trusted`（store_true）；`--save-json`（`BooleanOptionalAction`，默认 True，可 `--no-save-json`）；`--save-vis`（store_true）；`--cfg-options`（空）；**P2 新增** `--score-threshold`（float）、`--iou-threshold`（float）、`--mask-threshold`（float）、`--max-detections`（int），默认 None（不下发） |
| 内容校验 | `--task-type` 与配置都缺 `task_type` → `ConfigError`；配置缺 `model` → `ConfigError`；checkpoint 不是文件 → `FileNotFoundError`；`--input` 路径不存在或目录无支持图片 → `FileNotFoundError`；图片扩展名 `.jpg/.jpeg/.png/.bmp`（递归、排序）；阈值优先级 CLI > `cfg.task.{score_threshold,iou_threshold,mask_threshold,max_detections}` > 预测器默认值；阈值须在 `[0,1]`、`max_detections` 为正整数；显式 CLI 传了当前任务不支持参数 → `ConfigError`（`resolve_predictor_thresholds`） |
| 输出路径 | 目录输入镜像相对目录 `output/<相对目录>/<stem>.json`（`--save-vis` → `<stem>_vis.jpg`，自动建父目录）；单文件/单层目录保持 `output/<stem>.json`（兼容）；同相对目录同 stem 不同扩展名在写盘前 `ConfigError`（`plan_output_paths`）；`Results` JSON 带 `schema_version=1`（`BUG-047` fixed@bea8bc3） |
| 产物 | 每图 `<输出路径>.json`（默认 `--save-json`）；`--save-vis` 时 `<输出路径>_vis.jpg`；stdout `[i/N] path` 与结尾汇总；输出目录自动创建 |
| 退出码 | 成功 0；异常未捕获 → 1；argparse 2 |
| 已知偏差 | 递归目录输出镜像与 `schema_version` 已按 `BUG-047` fixed@bea8bc3 收紧（下游按旧平铺路径读取需迁移）；`DetectionPredictor` 对 DDP/compile 包装模型不剥包装直接 `decode`（`BUG-065` open；CLI 传入未包装模型不受影响）；MaskFormer/Mask2Former full 模式（dict 输出）已由 `SegmentationPredictor` 按 dict 分派解码（`BUG-044` fixed@b5427bf）。 |

### 2.4 `tools/export.py`

#### C-TOOL-04 export

| 项 | 契约 |
|---|---|
| 必填 | `--config` / `--checkpoint` / `--output` |
| 可选 / 默认 | `--format`（默认 `onnx`，无 choices）；`--dynamic-batch`（store_true，默认静态）；`--opset`（默认 17）；`--verify`（store_true）；`--trusted`（store_true）；`--device`（默认 `cpu`）；`--cfg-options`（空） |
| 内容校验 | 配置缺 `model` → `ConfigError`；`--format` 未注册 → `ConfigError`（列出已注册格式）；checkpoint 加载/结构不匹配 → `CheckpointError`；`tensorrt` 可构建但 `export` 抛 `NotImplementedError`；导出执行/verify 加载或推理/输出数量不一致/sidecar 失败 → `ExportError`（`BUG-053` fixed@b3264c2） |
| 产物 | `--output` 模型文件 + 固定 sidecar `<output>.json`（先 verify 后落盘，`parity_max_abs_diff` 已回填或 null）；sidecar `preprocess`/metadata `normalize_*` 与训练实际归一化同源（`resolve_export_spec`，`BUG-045` fixed@61fc886）；sidecar 无 `schema_version` 字段 |
| 退出码 | 成功 0；`--verify` 不一致 → 1（模型与 sidecar 已写出）；其它异常未捕获 → 1；argparse 2 |
| 导出后端 | CLI **不暴露** `--backend`：固定 `trace`；`dynamo` 后端只能经 Python API `ONNXExporter.export(backend="dynamo")`，其语义（dynamo 需 onnxscript、不支持 `dynamic_axes`、导出在临时 eval 内执行、BN/Dropout 为推理态）见 `08-export.md` 的 `C-EXP-06`（`BUG-042` fixed@6abb074） |
| 已知偏差 | `BUG-045`（sidecar 归一化同源）/ `BUG-046`（`verify` 样本数校验与 `output_path_map`）已 fixed；`--format tensorrt` 仍为占位（`NotImplementedError`）；`--backend`/`--output-names` 仍只能经 Python API |

### 2.5 `tools/init_dataset.py`

#### C-TOOL-05 init_dataset

| 项 | 契约 |
|---|---|
| 必填 | `--root` / `--data-type`（choices：`classification` / `multi_task_classification` / `detection` / `segmentation`；**仅用于选择扫描/派生规则，输出只写 v2**） |
| 可选 / 默认 | `--layout`（choices：`folder_per_class` / `labelme`，默认 None→自动推断）；`--task-dir`（append，相对 `--root` 的任务子目录，可重复）；`--out`（默认 None→打印到 stdout）；`--force`（允许覆盖已存在 `--out`） |
| 内容校验 | 只读扫描数据目录，**绝不**移动/改名/删除/写入数据目录；`--task-dir` 只用于多任务且必须为非空相对路径且不含 `..`（否则 `DatasetSpecError`）；`data_type` 与 `layout` 的合法组合在入口校验（分类/多任务→folder，检测/分割→labelme）；输出末尾提示人工确认 `classes` 顺序（顺序即 label id，`DR-DATA-01`） |
| 产物 | 只输出 **v2** YAML 草稿：`version: 2`、`name`（root basename）、`root`（**相对 spec 所在目录**；`--out` 时相对 out 目录，stdout 时相对当前目录）、`media: {type: image}`、`source`（folder `per_class` 或 labelme `shape_types`/`ignore_labels`/`image_data` 显式选项）、`semantics`（class/box/polygon + `ignore_index: 255`）、`classes` 或 `tasks`、`splits: {type: group_ratio, ratios: {train: 0.8, val: 0.2}, seed: 42, stratify: class\|none}`；`--out` 已存在且无 `--force` 报错；`--data-type segmentation` 的 `classes[0]` 固定 `__background__` 并去重（`BUG-009` 语义）；不迁移 v1 spec/不读取旧文件 |
| 退出码 | 成功 0；`DVisionixError` 或 `OSError` → 1（打印到 stderr）；argparse 2 |
| 已知偏差 | 无；草稿类别顺序仍需人工确认（`DR-DATA-01`）；草稿 v1 专用字段不再输出，旧 spec 不会被转换/写回 |

### 2.6 `tools/check_dataset.py`

#### C-TOOL-06 check_dataset

| 项 | 契约 |
|---|---|
| 必填 | `--spec <dvx_dataset.yaml>` 与 `--preset <公开数据集注册名>` **二选一**（同时给出或都不给 → argparse `parser.error` 退出码 2）；`--preset` 必须同时给 `--preset-root` |
| 可选 | `--json`（store_true，stdout 只有 JSON）；`--split-preview`（显示 v2 切分的 split 计数与每类分布）；预设模式：`--preset-root <DIR>` / `--preset-split {train,val}`（默认 `train`）/ `--preset-year <YEAR>`（COCO/VOC 覆盖）；DVX 审计：`--pred-score-min <FLOAT>`（临时覆盖 `source.labelme.pred_score_min` 做伪标签阈值审计，不改 spec 文件；仅 labelme 来源）、`--group-audit`（按 group/session 审计近重复泄漏；spec 配置了 `splits.group_by` 时自动启用） |
| 内容校验 | 只读；`--spec` 先经唯一 v2 loader（v1/缺版本/混合旧键/未知键直接拒绝并输出错误/退出码 1），再以 `build_v2_dataset` 读取（需能解析 spec 声明的切分；group_ratio 无法满足声明分区/隔离时为致命错误）、统计类别表与每类样本/目标数、公式/质量审计（缺 JSON、跳过形状、越界/退化框、void/伪标签、folder 未归类/root-loose、`imageData`、尺寸一致性）；**尺寸一致性（`BUG-052` fixed@8317b81）**：体检模式即使 spec 写 `error`/`ignore` 也在进程内改 `source.labelme.image_size_check=warn` 扫描收集**全部**不一致样本，写入 `quality.image_size_mismatch_samples` / `image_size_mismatch_examples`（最多 10 个，前 3 个进 errors 文本），**计入 errors**（存在即 `ok=False`、exit 1），不写回 spec 文件；`--pred-score-min` 触发伪标签审计（`quality.pseudo_labels`：带分数样本比例、丢弃形状数、保留比例）；`--group-audit` 输出 `group_audit`（group 总数、跨 split group 数与样本数、示例；source/manifest 只审计，group_ratio 跨组为错误）；预设模式（`BUG-048` fixed@76215ed）构建预设数据集并校验 label 越界/`id2label`/`raw_id_to_label` 映射；**warning 不影响退出码**，严重问题（spec/v1 拒读/读取失败、未知类别、类别表为空、切分失败、group 审计错误、**尺寸不一致**、label 映射越界）计入 `ok=False` |
| 产物 | stdout 文本报告，或 `--json` 时合法 JSON（致命错误也保证 JSON 可解析）；DVX 报告字段：`ok/spec_path/root/data_type/source_format/layout/ignore_index/num_classes/classes/total_samples/quality/split_preview/group_audit?/errors/warnings`（`classes` 为含 `num_classes/per_class_samples/per_class_objects/missing` 的映射；`split_preview` 仅在 `--split-preview` 时出现；**无 `seg_mode`**）；预设模式含 `preset/preset_root/split/...`；不写文件 |
| 退出码 | `ok=True` → 0；`ok=False` 或领域异常 → 1（致命错误经 `_report_fatal`/`_report_preset_fatal`；预设模式捕获 `DVisionixError`（含 `RegistryError` 的未注册预设、`ConfigError` 等）及 `OSError`/`ImportError`/`KeyError`）；argparse 2 |
| 已知偏差 | ① `--pred-score-min` 阈值审计口径不足：不区分「过滤后空 GT」与「原本空 GT」、缺 per-split/per-class 伪标签构成（`BUG-078` open）；② `pred_score_min=None` 默认路径仍强制校验 `pred_score∈[0,1]`（`BUG-061` open）；③ 内容级精确重复（sha256）未纳入审计（`BUG-076` open）；④ `splits.group_by: dir` 在 `folder_per_class` 上旧 v1 会空 val；v2 group_ratio 对此按不可满足分区**拒绝**（不再 `ok=true` 放行）；⑤ ADE20K 预设目录布局与官方不符（`BUG-071` open）；⑥ 伪标签/group 审计默认开关仍需显式开启（`--pred-score-min`/`--group-audit` 或 spec 配置）；⑦ v1 spec 在本入口拒读，旧 `data_type`/`layout`/`seg_mode`/`parse` 字段不再出现在报告 |

### 2.7 `tools/benchmark.py`

#### C-TOOL-07 benchmark

| 项 | 契约 |
|---|---|
| 必填 | 无 |
| 可选 / 默认 | `--scenario`（默认 `all`，或场景名）；`--repeat`（int，默认 3，**声明但当前未实际使用** → TD）；`--isolate`（store_true，每场景独立子进程，含峰值内存）；`--json`（结果文件路径）；`--json-stdout`（内部用，仅输出 JSON）；`--list`（列出场景并退出 0） |
| 内容校验 | 未知场景 → `parser.error`（退出码 2）；固定随机种子与规模的场景，用于「先测后改」的前后对比；隔离子进程失败被记录为 `error` 字段并继续 |
| 产物 | stdout 报告；`--json` 时写报告 JSON（Python/torch/numpy 版本、device、isolated、results）；不写其它文件 |
| 退出码 | 正常/`--list` → 0；非隔离模式下场景内异常未捕获 → 1；argparse（含未知场景）→ 2；隔离模式子进程失败**仍返回 0**（结果为 ERROR 条目） |
| 已知偏差 | `--repeat` 未生效（TODO）；峰值内存只在单场景非隔离时归因；性能数字属运行时输出，不作为项目基线；`benchmark.py` 无专项测试、`tools/` 不在覆盖率门禁（`BUG-073` open） |

### 2.8 `tools/hparam_search.py`

#### C-TOOL-08 hparam_search

| 项 | 契约 |
|---|---|
| 必填 | `--config` / `--param-spec`（YAML：`{点路径: [候选值,...]}` 非空 dict） |
| 可选 / 默认 | `--num-trials`（默认 None→笛卡尔积全组合；给定→随机采样）；`--monitor`（默认 `val_loss`）；`--mode`（choices `min`/`max`，默认 `min`）；`--max-jobs`（默认 1，**实际为分批串行**：批内逐进程 `subprocess.run`）；`--seed`（默认 0，随机采样用）；`--work-root`（默认 None→`"runs"`（相对当前目录，**写仓库内**），实际根为 `<work-root>/search/`；建议显式给代码库外路径，`BUG-072` open） |
| 内容校验 | param-spec 必须是 `{点路径: 候选列表}` 的 dict（`assert`，非法直接失败）；每个 trial 以子进程调用 `train.py`，参数经 `--cfg-options` 注入、`--work-dir <trial_dir>` 指定 |
| 产物 | `<work-root>/search/trial_<i:03d>/`（训练产物）；`<work-root>/search/search_results.csv`（列 = 网格键 + `--monitor` + `work_dir`；失败 trial 指标列留空） |
| 退出码 | 正常写完汇总 → 0；**trial 失败只 warning，不改变退出码**；自身未捕获异常 → 1；argparse 2 |
| 已知偏差 | ① 默认 `--work-root` = `runs`（相对当前目录）→ 在仓库根运行会写入库内产物，违反「训练产物在库外」硬约束（`BUG-072` open，P2）；② 旧结果复用：不清理已存在 trial 目录，`best_from_history` 会向下搜索 `history.csv`，可能读到上一次运行结果 → `docs/todo/tech-debt.md`；③ `--max-jobs` 未实现并行 → TD；④ `assert` 作参数校验不友好 → TD |

### 2.9 `tools/check_layering.py`

#### C-TOOL-09 check_layering

| 项 | 契约 |
|---|---|
| 必填 | 无 |
| 可选 / 默认 | `--root`（默认脚本上两级仓库根）；`--manifest`（默认 `<root>/docs/architecture/layers.yaml`）；`--json`（机器可读输出）；`--no-fail`（有违规仍返回 0） |
| 内容校验 | AST 静态解析，不 import torch/被检查模块；规则 R1-R3（`DR-MODEL-01`）；清单/目录错误抛本地 `ManifestError`（继承 `ValueError`，非 `DVisionixError`）；`docs/architecture/layers.yaml` 已登记 `registry.py → errors.py` 的 R2 例外（`BUG-053` 收口 `8c2bad9`） |
| 产物 | stdout 人类可读报告或 `--json`；不写文件 |
| 退出码 | 无违规 → 0；有违规且未 `--no-fail` → 1；`ManifestError`（清单/目录错误）→ 2；argparse 2 |
| 约束 | `docs/architecture/layers.yaml` 是 R1-R3 唯一事实来源；新增例外先登记再改代码（`DR-MODEL-01`） |

### 2.10 `tools/convert_dataset.py`

#### C-TOOL-10 convert_dataset

| 项 | 契约 |
|---|---|
| 必填 | `--spec <dvx_dataset.yaml>`（仅 `version: 2`）；`--out <DIR>`（新的独立输出目录）；`--mode {reference,copy}` |
| 可选 | `--report <FILE>`（可选 JSON 报告，排他新建；已存在即失败） |
| 内容校验 | 调用 `convert_v2_dataset`：源只读；拒绝 `--out` 等于/位于源 root、非空输出、symlink 逃逸；不迁移 v1 spec/清单；输出 v2 `dvx_dataset.yaml`（JSONL 规范来源 + 固定 `PartitionManifest` 分区）与媒体引用/副本；直接、引用、复制三路 source/partition 逻辑指纹一致 |
| 产物 | 输出目录：`dvx_dataset.yaml`、`data/`（copy 模式）或引用路径、可选报告 JSON；stdout 打印 mode/out/spec/指纹；不写源数据 |
| 退出码 | 成功 0；`DVisionixError`/`OSError` → 1（stderr 中文提示）；argparse 2 |
| 已知偏差 | 无；不提供 v1 spec 迁移；对既有 `project/data` 只读输入不自动写回（默认 v1 spec 会在加载期拒绝，需先有 v2 spec） |

## 3. 模块级规则

| 规则 | 说明 | 关联 DR |
|---|---|---|
| 入口只做装配 | CLI 不重复实现库内前后处理/指标/解码，一律调用库 API | — |
| 配置驱动 | 参数优先于配置、配置优先于默认；`--cfg-options` 在加载后覆盖 | `DR-CFG-01` |
| 产物在库外 | 训练/推理/导出产物不得写入仓库（`--output` 显式路径除外） | `DR-CFG-06`、`DR-ART-01` |
| 数据只读 | `init_dataset` / `check_dataset` 只读扫描 `project/data/`；`convert_dataset` 只写独立 `--out`，不得写源 root/数据目录；任何工具不得修改数据目录 | `DR-DATA-03`、`C-DATA-15` |
| 数字归属 | 项目状态数字只在 `docs/todo/status.md`，CLI 文档只引用不复制 | — |
| 退出码是契约 | 逐脚本矩阵（C-TOOL-01）变更属破坏性变更，须同步 `docs/guides/` 与 CHANGELOG（`AGENTS.md` §4.3） | — |
| 工具测试与异常捕获缺口 | `benchmark.py` 无专项测试、`tools/` 不在覆盖率门禁（`BUG-073` open）；统一 CLI 异常捕获/退出码契约仅 `check_dataset`/`init_dataset`/`convert_dataset` 覆盖（`TD-049`）；`train/infer/export` 仍不捕获异常；`hparam_search` 吞 trial 失败、`benchmark` 隔离模式吞场景失败——不得以退出码 0 判断「全部成功」 | `BUG-073`、`TD-049` |

## 4. 错误、降级与可选依赖

- 错误呈现：train/infer/export 不捕获异常 → traceback + 退出码 1（无领域异常统一处理）；
  init_dataset/check_dataset 捕获 `DVisionixError`/`OSError` 打印中文提示并返回 1（
  `check_dataset` 已覆盖 `RegistryError` 经 `build_exporter`/预设构建的路径）；check_layering
  用本地 `ManifestError` 返回 2；hparam_search 吞 trial 失败仅 warning。异常族已收敛
  `RegistryError`/`ExportError`（`BUG-053` fixed@b3264c2），但 CLI 统一捕获仍未全覆盖
  （`TD-049`）。
- 可选依赖：`export` 需要 onnx/onnxruntime/onnxscript 等按需惰性导入（缺失降级见
  `08-export.md`）；`check_dataset` / `init_dataset` 依赖 PyYAML；`benchmark` 依赖 torch。
- 降级/吞错：hparam_search 的 trial 失败、benchmark 隔离模式的场景失败都被降级为
  warning/ERROR 条目；使用方不得以退出码 0 判断「全部成功」。
- 已修复（v2.0.2 P0 批次 `ADR-0012`）：`BUG-007`（预设 split/显式 `data.split` 被拒）、`BUG-009`（init_dataset 分割背景）、`BUG-010`（train 自动导出 ONNX 的 DDP 竞争）不再列为待修。
- 已修复（v2.0.2/v2.1 P1 批次 `ADR-0013`）：`BUG-030`（train 的 `metrics`/`loss` list/dict 配置形态）、`BUG-042`（dynamo 导出切 eval，仅 Python API 路径）、`BUG-044`（infer 对 full 模式 dict 输出崩溃）、`BUG-048`（`check_dataset --preset*` 类别映射校验）、`BUG-011`（train 装配期 `validate_aux_strides`）不再列为待修。
- 已修复（v2.1 P2 批次，未发版）：`BUG-031`（DDP 合成数据仅 rank0 生成 PNG + ready/failed 标记 + 失败传播 + 单进程原子覆盖）、`BUG-047`（infer 输出镜像相对目录 / 同 stem 冲突 `ConfigError` / 阈值优先级 / `schema_version=1`）、`BUG-050`（`checkpoint.*` 接线 / `training.pretrained_backbone` 兼容迁移 / `data.max_boxes` / `data.return_meta` 拒绝）、`BUG-052`（`check_dataset` 尺寸不一致计入 errors 并 exit 1）、`BUG-053`（`RegistryError`/`ExportError` 接入，`check_dataset` 可捕获）、`BUG-055`（`ema_last.pt` 仅 rank0 写盘）不再列为待修；`BUG-051`（split 指纹/检测分层）见 `03-data.md`。S1-D 切换后 `check_dataset`/`init_dataset` 只处理 v2 spec，新增 `convert_dataset`（`C-TOOL-10`）；旧 v1 输入在原入口直接拒读（`ADR-0018`）。
- 已知缺口（仍 open，P1/P2 暂缓）：`BUG-063`（release 条件误发风险，发布流程）、`BUG-065`（`DetectionPredictor` 包装模型）、`BUG-069`（`task` 段校验）、`BUG-072`（hparam 默认 `work_root="runs"` 写仓库内）、`BUG-073`（`benchmark` 零测试 / `tools` 覆盖率）、`BUG-077`（空 val 仍 `ok=true`）、`BUG-078`（伪标签阈值语义/审计）、`BUG-061`（`pred_score` 默认路径校验）、`BUG-071`（ADE20K 布局）、`BUG-076`（内容重复审计）；hparam 旧结果复用 / `--repeat` 未用见 `docs/todo/tech-debt.md`；CLI 统一异常捕获见 `TD-049`。

## 5. 兼容性

- **S1-D（ADR-0018，未发版；破坏性）**：`check_dataset`/`init_dataset` 只接受/产出 v2；v1 spec 与旧 `data_type`/`layout`/`seg_mode`/`parse` 参数不再静默兼容；报告移除 `seg_mode` 并新增 `source_format`、`classes` 结构、`quality` 诊断；`init_dataset` 始终输出 v2 与相对 root；新增 `convert_dataset`（`C-TOOL-10`）。`--preset*`、`--json`、`--split-preview`、`--pred-score-min`、`--group-audit` 保留。旧 v1 参数/报告字段消费方需迁移；回退只能整体回退（见 ADR-0018）。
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
- v2.1 P2 批次（未发版；**部分为下游可见行为变更**）：
  ① **infer**：递归目录输出由平铺 `<stem>.json` 改为镜像相对目录 `output/<相对目录>/<stem>.json`
  （同相对 stem 不同扩展名写盘前 `ConfigError`；单文件/单层目录保持旧布局）→ 下游路径需迁移；
  新增 4 个可选阈值参数（优先级 CLI > `cfg.task.*` > 预测器默认）；Results JSON 追加
  `schema_version=1`（旧无版本 JSON 经 `Results.load` 兼容读取并告警，未知版本 `InferenceError`）
  （`BUG-047` fixed@bea8bc3）；
  ② **train**：DDP 合成数据仅 rank0 生成 PNG + ready/failed 标记（非 rank0 等待/失败传播；
  单进程原子覆盖、不再跳过已有文件）；`checkpoint.*` 三键真正接线；`training.pretrained_backbone`
  兼容迁移；`data.max_boxes` 接入合成检测（默认 1 保持旧行为；官方 det 合成配置现 1..3 框）；
  `data.return_meta` 由静默忽略改为 `ConfigError`；`ema_last.pt` 仅 rank0 写盘（`BUG-031`/`050`/`055`）；
  ③ **check_dataset**：JSON 声明尺寸与图片实际尺寸不一致**计入 errors 并 exit 1**（即使 spec
  写 `ignore` 也强制审计；新增 `quality.image_size_mismatch_samples/examples`）；warning 仍不影响
  退出码（`BUG-052` fixed@8317b81）；
  ④ **export**：sidecar 归一化与训练同源；verify `num_samples` 非法变 `ValueError`；导出/verify/
  sidecar 失败变 `ExportError`（`BUG-045`/`046`/`053`）；
  ⑤ **hparam_search** 默认 `--work-root` 仍为 `runs`（写仓库内，`BUG-072` open）；
  ⑥ **新增可选参数**（infer 阈值）不破坏旧调用，但输出布局/退出码判定口径变化属行为变更。
  以上未发版，`CHANGELOG`/ADR 由 P2 文档批次补写。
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
  在本文件补 C-TOOL 条目与退出码矩阵、更新 `docs/guides/`；新增 CLI 参数/退出码/产物路径
  需同步 `docs/guides/`（用户可见）。工具测试与覆盖率门禁缺口见 `BUG-073`；异常统一捕获
  见 `TD-049`。
- `tools/check_docs.py`（P6 文档门禁）与 `tools/AGENTS.md`（P4）不属本文件覆盖的运行入口。
