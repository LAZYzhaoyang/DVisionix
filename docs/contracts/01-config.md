# 配置系统 API 契约（config）

> 状态: 生效
> 受众: agent
> 更新触发: 修改 `Config` / `parse_cli_options` / schema 白名单 / 默认配置 / `_base_` 合并 / CLI 覆盖 / 配置哈希 / `config.resolved.yaml` 时**必须**同步
> 相关: [README.md](README.md)、[00-conventions.md](00-conventions.md)、`DR-CFG-01`~`DR-CFG-07`、`BUG-030`、`BUG-035`、`BUG-049`、`BUG-050`（fixed）、`BUG-053`、`BUG-054`、`BUG-062`（open）、`BUG-069`（open）、[status.md](../todo/status.md)

本契约覆盖配置对象的**公开 API + 加载/合并/校验规则 + 错误语义**。训练侧如何使用这些键（如 optimizer/scheduler 的消费方式）见 `05-training.md`；使用教程见 `guides/`。

## 1. 范围与稳定性

| 公开对象 | 实现位置 | 稳定性 |
|---|---|---|
| `Config`（经 `dvisionix.config` 导出） | `dvisionix/config/config.py:17-237` | `stable` |
| `parse_cli_options`（同包导出） | `dvisionix/config/config.py:268-280` | `stable` |
| `schema.validate_schema` 与白名单常量 `KNOWN_TOP_LEVEL` / `TRAINING_KEYS` / `CHECKPOINT_KEYS` / `EARLY_STOPPING_KEYS` / `TASK_TYPES` / `MODEL_KEYS` / `DATA_KEYS` | `dvisionix/config/schema.py:34-180` | `stable`（常量不在 `__all__`，但入口/测试依赖） |
| `hash_config` / `dump_config` / `resolve_work_dir`（经 `dvisionix.training` 导出） | `dvisionix/training/workdir.py:44-91,152-157` | `stable` |
| 默认配置 `base/classification/detection/segmentation.yaml` | `dvisionix/config/defaults/` | `stable`（内容随版本演进，键增删见本契约的模块级规则与 `C-CFG-06`） |

不覆盖：`_load_yaml_with_inheritance` / `_deep_merge` / `_set_nested` / `_parse_cli_value` 等私有实现；`tools/train.py` 的参数与退出码（`09-tools-cli.md`）。

## 2. 公开 API

### 2.1 构造与加载

#### C-CFG-01 Config 构造与加载

| 项 | 内容 |
|---|---|
| 签名 | `Config(config_dict: Optional[Dict[str, Any]] = None)`；`Config.from_yaml(path: str) -> Config`；`Config.from_default(task: str) -> Config` |
| 输入 | `config_dict` 直接作为内容（空 dict/None 均得到空配置）；`path` 为 YAML 文件路径（相对当前目录）；`task` ∈ `classification` / `detection` / `segmentation` |
| 输出 | `Config` 实例；`from_yaml` 按 `_base_` 链递归合并后返回；`from_default` 读取包内 `defaults/<task>.yaml` |
| 异常 | `FileNotFoundError`（yaml 或 `_base_` 文件不存在，裸异常）；`yaml.YAMLError`（语法错误，裸异常）；`ValueError`（`from_default` 未知任务，消息列出可用任务） |
| 约束 | `_base_` 可为 str 或 list（list 从左到右合并，本文件最后覆盖，见 `C-CFG-03`）；`from_default` 只支持三套内置任务默认配置（`DR-CFG-01`） |
| 实现位置 | `dvisionix/config/config.py:34-46,48-71,73-83` |

### 2.2 访问、改写与序列化

#### C-CFG-02 Config 访问、改写与序列化

| 项 | 内容 |
|---|---|
| 签名 | `__getattr__(name)` / `__getitem__(key)` / `get(key, default=None)` / `__setattr__` / `__setitem__` / `__contains__` / `to_dict() -> dict` / `dump(path) -> None` / `__repr__`（等价写法：`cfg.name`、`cfg["key"]`、`cfg.name = v`、`key in cfg`） |
| 输入 | 点号属性访问与字典下标访问等价，但**返回类型不同**：属性/下标访问遇到 dict 返回 `Config` 包装（可继续点号）；`get` 返回**原始值**（dict 不包装） |
| 输出 | `to_dict` 返回深拷贝普通 dict；`dump` 写 YAML（`safe_dump`、`sort_keys=False`、`allow_unicode=True`） |
| 异常 | `AttributeError`（属性不存在）；`KeyError`（下标不存在，`dict` 原生）；`dump` 的 IO 错误原样抛出（父目录自动创建） |
| 约束 | `cfg.name = v` / `cfg["key"] = v` 原地改写；`in` / `get` 只看**顶层**键；点号访问不解析 `a.b` 字符串（那是 CLI 覆盖的能力） |
| 实现位置 | `dvisionix/config/config.py:121-166,234-237` |

### 2.3 继承、深合并与 `_delete_`

#### C-CFG-03 继承、深合并与 `_delete_`

| 项 | 内容 |
|---|---|
| 签名 | `Config.merge(other: Union[Dict, Config], override: bool = True) -> Config`；YAML 顶部 `_base_: str 或 list[str]`；段内 `_delete_: true` |
| 输入 | `other` 为待合并配置；`override=True`（默认）时 `other` 覆盖 self，`False` 时 self 覆盖 other |
| 输出 | **新** `Config`（不修改原对象） |
| 异常 | 见 `C-CFG-01`（`_base_` 文件缺失/解析失败）；`merge` 对非 dict/Config 入参无显式校验，错误在访问时暴露 |
| 约束 | dict 递归深合并；list/标量整体替换；`_delete_: true` 使该段**整体替换**（父段旧键被清除），标记本身从结果移除。**`_delete_: false` 无特殊语义**，会作为普通键保留在结果里（已验证）；`_base_` 不允许循环引用（递归会栈溢出，不做检测） |
| 实现位置 | `dvisionix/config/config.py:48-71,87-117` |

### 2.4 CLI 覆盖

#### C-CFG-04 CLI 覆盖

| 项 | 内容 |
|---|---|
| 签名 | `cfg.update_from_cli(options: List[str]) -> Config`；`parse_cli_options(options: List[str]) -> Dict[str, Any]`（模块级） |
| 输入 | `"a.b.c=value"` 字符串列表（`--cfg-options` 的 `nargs="*"` 产物）；`=` 右侧原样再做类型解析 |
| 输出 | `update_from_cli` 原地改写并返回 self（可链式）；`parse_cli_options` 返回嵌套 dict、不改任何配置对象 |
| 异常 | `ValueError`（字符串无 `=`，消息含原文）；解析为 YAML 失败时**静默回退**为字符串 |
| 约束 | 值解析顺序：`true/false`（大小写不敏感）→ `null/none` → 以 `[` / `{` 开头时 `yaml.safe_load`（成功且非字符串才采用）→ `int` → `float` → 字符串；中间层缺失会自动创建 dict，**已存在的非 dict 节点会被覆盖成 dict**；不支持列表下标语法（`devices.0`）；键名不做白名单校验（拼错后由 schema 告警兜底） |
| 实现位置 | `dvisionix/config/config.py:203-280`；入口 `tools/train.py:325-343` |

### 2.5 必填键校验

#### C-CFG-05 必填键校验

| 项 | 内容 |
|---|---|
| 签名 | `cfg.validate(required_keys: Optional[List[str]] = None) -> bool` |
| 输入 | 点号路径列表（如 `"model.num_classes"`）；`None`/空列表等价于不校验 |
| 输出 | 全部存在时返回 `True` |
| 异常 | `ValueError`（缺键，消息含完整点号路径；裸异常） |
| 约束 | 只查**存在性**，不查类型/取值（后者归 `C-CFG-06`）；只支持 str 键、不支持 list 下标 |
| 实现位置 | `dvisionix/config/config.py:170-186` |

### 2.6 schema 校验

#### C-CFG-06 schema 校验

| 项 | 内容 |
|---|---|
| 签名 | `cfg.validate_schema(task_type: Optional[str] = None, *, allowed_task_types: Optional[Sequence[str]] = None) -> List[str]`；底层 `schema.validate_schema(config: Dict, task_type: Optional[str] = None, *, allowed_task_types: Optional[Sequence[str]] = None) -> List[str]`（`allowed_task_types` 为 S1-T 内部扩展入口使用） |
| 输入 | `task_type` 为空时跳过任务类型校验；给出时必须 ∈ `TASK_TYPES`（`classification` / `detection` / `segmentation` / `multi_task_classification` / `simclr`）**加上**调用方显式传入的 `allowed_task_types`；静态 `TASK_TYPES` 不变。配置本身不能提供插件授权：未知 task_type 仍拒绝，配置里的插件路径/扩展键不会触发导入 |
| 输出 | 告警字符串列表（未知顶层/`training`/`checkpoint`/`early_stopping`/`ema` 键、别名提示、`**kwargs` 组件的扩展参数提示）；告警类问题**不抛异常**，入口逐条 `logger.warning` |
| 异常 | `ValueError`（config 非 dict、未知 task_type、`training`/`checkpoint`/`early_stopping`/`ema` 非 dict、整型键类型错、`learning_rate` / `weight_decay` / `gradient_clip_val` 类型错、`accumulate_grad_batches < 1`、`devices` 非整数列表、`checkpoint.mode` / `early_stopping.mode` 非 min/max、`checkpoint.filename` 非字符串、`checkpoint.save_every_n_epochs` / `checkpoint.max_epoch_checkpoints` 非正整数、`ema.decay` 不在 (0,1)、`model.num_classes` / `data.image_size` 非整数、`data.max_boxes` 非 ≥1 整数）；**`ConfigError`**（`model` / `data` / `loss` / `metrics` 段的结构或子键非法、引用了未注册的组件名；`data.return_meta` 被显式拒绝，`BUG-050`） |
| 约束 | **分层校验**（`BUG-049` fixed@34dd785；`BUG-050` fixed@880426a 收紧）：① 顶层 / `training` / `checkpoint` / `early_stopping` / `ema` 未知键只告警「将被忽略」；**例外（S1-R 补全）**：`export` 仅登记为 retrieval 的结构性顶层键，retrieval 配置的 `export.entry: embed` 零告警/结构非法 `ConfigError`，非 retrieval 对顶层 `export` 保持旧的未知键告警/忽略；② `model` 段 = 静态结构键 `MODEL_KEYS`（`type`/`_name_`/`task_type`/`input_style`/`backbone`/`neck`/`head`/`heads`/`aux_head`/`pretrained_backbone`）+ 目标模型构造签名的**动态白名单**，模型段不接受 `**kwargs` 兜底，未知键一律 `ConfigError`；`embedding_model` 额外校验 backbone/pooling/projection/normalize（S1-R），旧模型规则不变；`backbone`/`neck`/`head`/`aux_head`/`heads` 递归按对应注册表构造签名校验（骨干 `stages` 内 layer 递归 `LAYERS`）；③ `data` 段为**封闭白名单** `DATA_KEYS`，未知键 `ConfigError`；`data.return_meta` 已从白名单移除，写了直接 `ConfigError` 并提示改用编程参数（`BUG-050` fixed@880426a）；`data.max_boxes` 为 ≥1 整数（合成检测每样本随机框数上限，默认 1）；④ `loss` / `metrics` 先做形态校验（见模块级规则「metrics / loss 配置形态」），再按目标类构造签名做动态白名单，目标类声明 `**kwargs` 时未知键只给扩展参数告警；⑤ `training.pretrained_backbone` 已进 `TRAINING_KEYS` 兼容旧位置：不再报「未知键」，改为迁移提示（`model.pretrained_backbone` 优先）；`checkpoint.filename`/`save_every_n_epochs`/`max_epoch_checkpoints` 全部接入 `ModelCheckpoint` 并做类型校验（`BUG-050` fixed@880426a）；⑥ **仍未校验（旧任务）**：`optimizer` / `scheduler` 子键（拼错静默使用组件默认值）、`training.ema` 未知子键（仅 `decay` 取值范围校验，`BUG-062` open）、非 retrieval `task` 段未知键/拼写（`BUG-069` open）；retrieval 的 `task` 段由内置描述符 `config_validator` 严格校验（S1-R）。所有子键错误消息含点号路径与 hint（合法键列表 + 拼写建议） |
| 实现位置 | `dvisionix/config/config.py:188-216`；`dvisionix/config/schema.py`（键集合、`model`/`data`/`loss`/`metrics` 段校验与 `validate_schema`，含 `allowed_task_types` 合并与 checkpoint 类型/`max_boxes`/`return_meta` 校验）；调用点 `dvisionix/assembly.py`（`_validate_config_for_run`；CLI `tools/train.py`/`tools/evaluate.py` 转发），显式扩展名的 `allowed_task_types` 仅由注册表识别后传入 |

### 2.7 配置哈希

#### C-CFG-07 配置哈希

| 项 | 内容 |
|---|---|
| 签名 | `hash_config(cfg) -> str`（`cfg` 为 `Config` 或普通 dict） |
| 输入 | 解析后的完整配置（含 CLI 覆盖结果） |
| 输出 | `sha1(yaml.safe_dump(to_dict(), sort_keys=True, allow_unicode=True))` 的**前 8 位十六进制** |
| 异常 | 不可序列化对象由 `yaml.safe_dump` 抛 `TypeError`（裸异常） |
| 约束 | 参与 workdir 命名（`<时间戳>-<hash8>`；torchrun 下用确定性 `<hash8>`，各 rank 一致）与 checkpoint 的 `config_hash`；resume 时不一致抛 `ValueError`（`load_checkpoint(..., allow_config_mismatch=True)` 放行）。**已知坑**：把 `resume: true/auto` 写进配置会改变哈希，从而被续训一致性校验拒绝；用命令行 `--resume` 不参与哈希（`DR-CFG-05`） |
| 实现位置 | `dvisionix/training/workdir.py:44-91`；resume 校验 `dvisionix/training/trainer.py:1008-1014` |

### 2.8 `config.resolved.yaml`

#### C-CFG-08 `config.resolved.yaml`

| 项 | 内容 |
|---|---|
| 签名 | `dump_config(cfg, path: str) -> None`（实现层）；入口调用 `dump_config(cfg, os.path.join(work_dir, "config.resolved.yaml"))` |
| 输入 | 已合并 `_base_` 且应用 `--cfg-options` 的 `Config`；目标 work_dir 已创建 |
| 输出 | work_dir 下 `config.resolved.yaml`：本次运行实际生效配置（`sort_keys=False`），用于复现与排查；`--resume` / `--work-dir` / `--devices` 等 CLI 参数**不写入**（不属于配置内容） |
| 异常 | `OSError`（目录不可写，裸异常） |
| 约束 | 文件是**落盘快照**，不是可回读的规范来源（不保证能被 `from_yaml` 原样重建语义，如 `_delete_` 已消解）；同一配置的哈希由 `C-CFG-07` 定义 |
| 实现位置 | `dvisionix/training/workdir.py:152-157`；入口 `dvisionix/assembly.py`（`train_from_config`），`tools/train.py` 只做 CLI 转发 |

## 3. 模块级规则

| 规则 | 说明 | 关联 |
|---|---|---|
| 加载优先级 | `_base_` 链（深合并，本文件覆盖父文件）→ 本文件字段 → CLI `--cfg-options`；**默认配置不会自动生效**，必须 `from_default` 或显式 `_base_` 引用；`Config.from_default` 的三套配置均以 `base.yaml` 为 `_base_` | `DR-CFG-01` |
| 默认配置三套 | `classification` / `detection` / `segmentation`；`base.yaml` 提供 `training`（num_epochs/batch_size/optimizer/scheduler/device/num_workers/seed/strategy/devices/amp/accumulate_grad_batches/gradient_clip_val/compile/channels_last/export_best_onnx/log_interval/early_stopping）、`checkpoint`（默认值只含前 5 键，另 3 键可选接入 `ModelCheckpoint`）、`work_dir`、`resume`、`data.root`/`data.image_size` | `DR-CFG-01` |
| 默认配置模型/损失（S0-B，2026-12-28） | 三套默认配置的 `model` 使用内置组件：分类 `linear_classifier`+`mobilenetv3_backbone`+`cls_head`；检测 `yolo`+`sequential_backbone`+`panet`+`yolo_head`（显式 `loss: yolo_detection`）；分割 `segmentation_model`+`mit_backbone`+`segformer_head`。默认 `head` 不写死 `num_classes`，由 `model.num_classes` 注入；分类/检测/分割 demo 继承默认并覆盖 `model.num_classes` 为 4/3/3。默认入口不新增 timm 或其他依赖门槛 | `DR-CFG-01`、`DR-MODEL-09` |
| schema 认但默认配置缺的键 | 顶层：`experiment_name`、`metrics`、`task`；`training`：`ema`、`find_unused_parameters`、`learning_rate`、`weight_decay`、`resume_from`、`non_blocking`、`pin_memory`、`persistent_workers`、`prefetch_factor`；`training.early_stopping.restore_best_weights`。写了不会报未知键；是否生效取决于消费方（EMA 由 `build_callbacks` 消费，`find_unused_parameters` 传给 DDP 等） | `DR-CFG-03` |
| schema 子键校验 | 见 `C-CFG-06`：`model`/`data`/`loss`/`metrics` 子键已校验（`data` 封闭白名单、`loss`/`metrics` 按目标类签名动态白名单），拼错键抛 `ConfigError`；`optimizer`/`scheduler` 子键、`training.ema` 未知子键、非 retrieval `task` 段仍未校验（`BUG-062`/`BUG-069` open）；retrieval 的 `model.embedding_model`/`task`/`export.entry: embed` 由 `10-retrieval.md` `C-RET-01/02/06` 校验 | `BUG-049`（fixed）、`BUG-050`（fixed）、`BUG-062`（open）、`BUG-069`（open）、`C-RET-02/06` |
| S1-R retrieval 配置键 | 新增/启用：`model.type: embedding_model`；`task.feature_space/similarity/recall_at/threshold/far/calibration_spec/calibration_split`；R2 `task.objective`（`supervised` 默认/`metric`/`joint`，仅后两者接受 `margin`、`joint` 接受 `metric_weight`）与仅训练的 `task.sampler`（`identity_batch` P/K≥2）；顶层 `export.entry: embed`（仅 retrieval 登记；非 retrieval 保持旧未知键告警/忽略）；`task` 段未知键、非法/不适用 objective/sampler、非法导出计划等前置 `ConfigError`；旧五项 `TASK_TYPES`/`_TASK_MAPPING` 与旧任务零告警不变 | `C-RET-01/02/06/07`、`ADR-0020` |
| metrics / loss 配置形态 | `metrics` 支持：YAML list（多项逐项构建）、含 `type`/`_name_` 的单条 dict、`{指标名: 参数}` 映射 dict、注册名字符串；空 list 表示显式不启用指标；非法类型抛 `ConfigError`。`loss` 支持：单条 dict、注册名字符串、list[dict\|str]（多损失按 `weight` 加权组合，单元素等价单损失），空 list 抛 `ConfigError`。显式配置**覆盖**任务默认值（不是叠加）；detection 的单条 loss dict 自动补 `num_classes`，list 形式只注入构造签名接受 `num_classes` 的子损失。**多标签任务**（`BUG-041` fixed@fbeb349）：`MultiLabelTask` 的 `metrics` 若含内置非多标签指标会在构建期抛 `ConfigError`；不写 `metrics` 用 `multi_label_metrics` 预设。`optimizer`/`scheduler` 子键仍不校验 | `BUG-030`、`BUG-041`、`C-TRAIN-01` |
| `training` 白名单键（`TRAINING_KEYS`） | 27 键：`num_epochs`/`batch_size`/`optimizer`/`scheduler`/`device`/`num_workers`/`seed`/`strategy`/`devices`/`amp`/`accumulate_grad_batches`/`log_interval`/`early_stopping`/`ema`/`resume_from`/`find_unused_parameters`/`pretrained_backbone`/`compile`/`channels_last`/`export_best_onnx`/`non_blocking`/`pin_memory`/`persistent_workers`/`prefetch_factor`/`learning_rate`/`weight_decay`/`gradient_clip_val`。**真实键名**：梯度范数裁剪是 `gradient_clip_val`（不是 `gradient_clip_value`）；EMA 配置段是 `ema`（不是 `callbacks`）；`training.pretrained_backbone` 为兼容旧位置：在 `validate_schema` 中给出迁移提示（不报未知键），`model.pretrained_backbone` 优先（`BUG-050` fixed@880426a） | `DR-CFG-03/04`、`BUG-050`、`BUG-054` |
| 别名 learning_rate / weight_decay | 配置层别名：`training.learning_rate` / `training.weight_decay` 是 `training.optimizer.lr` / `.weight_decay` 的便捷别名；同时出现时 `optimizer` 内键生效并返回一条告警；`training.*` 别名只由入口消费（`tools/train.py:250-253`）。编程式兼容：内置 Task 构造器另接 `learning_rate` / `weight_decay` 形参并**覆盖** `optimizer_cfg` 同名键（`training/tasks/base.py:24-35`），因此 `task:` 段里的这两个键优先级更高 | `DR-CFG-04` |
| 入口必填键 | `tools/train.py` 校验 `task_type`、`model.num_classes`（`multi_task_classification` 除外）、`training.num_epochs`；`data.dataset: dvx` 时还要求 `data.spec`（抛 `ConfigError`） | `DR-CFG-07` |
| S1-T 扩展任务配置 | 共享装配（`train_from_config`/`evaluate_from_config`）在显式加载插件并识别 descriptor 后：先调用 `config_validator`（若有）再检查请求动作能力，两者都在数据/模型/checkpoint 之前；`config_validator` 在 schema 校验之后执行。扩展任务的必填键为 `task_type`、`training.num_epochs`，仅 `ClassPolicy.required` 追加 `model.num_classes`；`none/optional` 不强制类别数（`required/per_task` 的模型实际结构在模型构建后核对）。`allowed_task_types` 只是把本次显式授权的 descriptor.name 纳入当次 schema，不写静态白名单、不由配置文件提供 | `C-REG-08`、`C-TRAIN-17`、`ADR-0019` |
| 键接线（`BUG-050` fixed@880426a） | `checkpoint.filename`/`save_every_n_epochs`/`max_epoch_checkpoints` 经 `build_callbacks` 传入 `ModelCheckpoint`（默认 `None` 时行为不变：仅 `best.pt`/`last.pt`）；`data.max_boxes` 透传合成检测（默认 1 = 旧单框行为；显式 >1 时每样本随机 1..max_boxes 个框，官方 det 合成配置现为 1..3 框）；`training.pretrained_backbone` 兼容读取并迁移提示；`data.return_meta` 拒绝；其余白名单键已审计有消费点。**已知缺口**：`training.ema` 未知子键仍静默忽略（`BUG-062` open）、`task` 段未校验且 `LinearEvalTask` 的 `**kwargs` 会吞拼写（`BUG-069` open） | `BUG-050`、`BUG-062`、`BUG-069` |
| scheduler monitor 校验 | `training.scheduler` 的 `monitor` 为子键、schema 不校验；由 `build_scheduler` 在**构建期**处理（`BUG-035` fixed@d346e18）：plateau 族（`reduce_on_plateau`/`plateau`）缺 `monitor` 或空串 → `ConfigError`；非 plateau 忽略继承来的 `monitor` 并返回 `None`（`cosine` 等从 `base.yaml` 继承 `monitor` 不报错也不误传）；已配 `monitor` 但 epoch 日志缺键时 `Trainer` 告警并跳过该 epoch 的 `step`（`DR-TRAIN-03`）。`one_cycle` 的 `total_steps`/`epochs`/`steps_per_epoch` 由 `build_scheduler` 校验并解析（详见 `C-TRAIN-14`） | `BUG-035`、`DR-TRAIN-03`、`C-TRAIN-14` |
| 预设数据入口键 | `data.split` / `data.image_set` **不得**与公开数据集预设同时使用：训练入口为 train/val 分别以 `train=True/False` 构造预设并自动推导 split，配置里显式写这两键会抛 `ConfigError`（`BUG-007` fixed@6b45ae8，`DR-DATA-10`）；需要自定义子集/非 train-val 划分时改用 DVX 数据源 | `DR-DATA-10`、`ADR-0012` |
| DVX v2 规格键（`data.spec` 指向的 `dvx_dataset.yaml`） | 不经 `config/schema.py` 校验（`config/schema.py` 只管训练配置）；字段语义与默认值见 `03-data.md` `C-DATA-06`：唯一 `version: 2`，`source.labelme.shape_types` 必填、`source.labelme.image_size_check` 默认 `error`、`source.labelme.pred_score_*`、`splits.group_by` 等；`data_type` 从语义派生。v1/缺版本/混合旧键/未知字段由 v2 `load_spec` 以 `DatasetSpecError` 拒绝（无 v1 reader/迁移，ADR-0018）；`data.spec` 缺失在训练入口抛 `ConfigError` | `C-DATA-06/07`、`DR-DATA-*` |
| 未知键策略 | 顶层 / `training` / `checkpoint` / `early_stopping` / `ema` 未知键只告警（不中断）；`model`/`data`/`loss`/`metrics` 未知子键抛 `ConfigError`（`data` 为封闭白名单，`model` 段不接受 `**kwargs` 兜底）；真正的类型/取值错误抛 `ValueError`（`BUG-049` fixed@34dd785）；`data.return_meta` 虽属 `data` 段但被显式拒绝（`ConfigError`，`BUG-050` fixed@880426a）；`task` 段完全未校验（`BUG-069` open） | `DR-CFG-03`、`BUG-049`、`BUG-050`、`BUG-069` |
| 环境变量 | `DVISIONIX_WORK_DIR` 只覆盖默认工作根（`~/dvisionix_runs`）；优先级 `--work-dir` > 配置 `work_dir` > 环境变量 > 默认；产物不得写代码库 | `DR-CFG-06` |
| 配置哈希与 resume | 见 `C-CFG-07`；哈希在 `build_trainer` 时写入 checkpoint，resume 时与当前配置比对 | `DR-CFG-05` |

## 4. 错误、降级与可选依赖

- 异常族：`Config` 的加载/类型/取值/哈希错误仍是裸异常（`FileNotFoundError` / `yaml.YAMLError` / `ValueError` / `AttributeError` / `KeyError`；`BUG-053` 已收敛 registry/导出，配置侧未迁移）。调用方按上述具体类型捕获。
- 例外（已使用领域异常 `ConfigError`）：① 训练入口的**预设数据键冲突**（`data.split`/`data.image_set` 与公开数据集预设同时出现，`BUG-007` fixed@6b45ae8）；② schema 的 **`model`/`data`/`loss`/`metrics` 子键校验**（未知子键、嵌套组件非法、未注册组件名，`BUG-049` fixed@34dd785）；③ `data.return_meta` 拒绝（`BUG-050` fixed@880426a）；④ 组件构建期的配置错误（如 plateau 调度器缺 `monitor`、`linear_warmup` 非法主调度器、`one_cycle` 缺步数、`data.mean/std` 非法、多标签任务配置了内置单标签指标；`BUG-035`/`BUG-045`/`BUG-041`）。
- 告警语义：未知键、别名冲突、`parse.image_ext` 类补全提示等只在**运行期 warning**，不改变返回值；`validate_schema` 返回的列表由调用方决定是否打印。
- 降级：`training.compile` 构造期与运行期回退、`channels_last` 失败降级见 `05-training.md`；本模块无网络/IO 降级（除 `from_yaml` 读文件外无 IO）。
- 可选依赖：`Config` 仅依赖 `pyyaml`；`import dvisionix.config` 不加载 torch/cv2（v1.1 起的惰性导入契约，见 `00-conventions.md` 的 `C-CONV-07`）。

## 5. 兼容性

- v1.1：`_base_` 深合并与 `_delete_`；顶层导入惰性化（注册表需显式导入子模块）。
- v1.1.1：`resume: true` 统一归一为 `auto`（此前被当路径 → `AttributeError`）；`training.devices` 从「只赋值不读取」变为真正生效。
- v2.0.1：`early_stopping.restore_best_weights` 真正传给 `EarlyStopping`；`export_best_onnx` 复用导出体系。
- v2.0.2/v2.1 修复批次（已随 v2.0.2 发布）：`model`/`data`/`loss`/`metrics` 子键从「静默不校验」改为「未知子键 `ConfigError`」（`BUG-049` fixed@34dd785；`data` 段为封闭白名单）——外部配置若依赖未消费键透传，会从「静默忽略」变为报错；`metrics`/`loss` 的 YAML list / 单 dict / `{指标名: 参数}` 映射写法现在等价可用，非法类型抛 `ConfigError`（`BUG-030` fixed@94fd235）。
- v2.1 P2 批次（`BUG-050` fixed@880426a，已随 v2.0.3 本地发布）：`checkpoint.filename`/`save_every_n_epochs`/`max_epoch_checkpoints` 由「告警忽略」变为真正接线（默认行为不变）；`training.pretrained_backbone` 由「未知键告警」变为兼容读取 + 迁移提示（`model.pretrained_backbone` 优先）；`data.max_boxes` 新增并接入合成检测（默认 1 保持旧行为；显式 >1 改变合成检测数据）；`data.return_meta` 由静默忽略/未知键改为显式 `ConfigError`（历史配置若写了该键将直接失败，需删除并改用编程 API）；`training.ema` 未知子键与 `task` 段仍不校验（`BUG-062`/`BUG-069` open）。
- S1-T（已随 v2.0.3 本地发布）：`validate_schema` 新增仅关键字的内部 `allowed_task_types`；静态 `TASK_TYPES` 与默认配置不变，配置仍不能自授权插件。扩展任务的 `config_validator` 在 schema 校验后、构建数据/模型前执行；`ClassPolicy` 决定是否要求/注入 `num_classes`，不全局放宽内置必填键。
- **破坏性变更定义**：修改默认值、删除 schema 键、改变深合并/`_delete_` 语义、改变哈希算法或格式 → 破坏配置格式，必须 ADR + 主版本。新增白名单键是向后兼容的（旧配置只是不写该键）；新增子键校验会拒绝历史「多写未消费键」的配置，属行为收紧，迁移见 `CHANGELOG`。
- 已知文档冲突：`training.callbacks`（旧文档的 EMA 写法）与 `training.gradient_clip_value` 均**不是有效配置键**、写了不生效（`BUG-054`）；EMA 的配置键是 `training.ema`，梯度范数裁剪是 `training.gradient_clip_val`。`gradient_clip_value` 只是 `Trainer` 的**编程参数**（值裁剪，`Trainer(gradient_clip_value=...)` 可用），配置文件无法触达。

## 6. 与 inventory 的一致性

- inventory 的「配置键」集合应以 `config/schema.py` 白名单 + `defaults/*.yaml` + 入口实际消费键为准；本契约 `C-CFG-06` 与模块级规则覆盖其语义。
- 本模块公开导出以 `dvisionix/config/__init__.py::__all__`（`Config`、`parse_cli_options`）与 `dvisionix/__init__.py::_BUILDERS` / `_REGISTRY_ATTRS` 为准；`dvisionix.training.__all__` 含 `hash_config` / `dump_config` / `resolve_work_dir`。
- **代码事实校正**：`Config` 没有 `from_dict` / `hash` 方法——dict 构造直接用 `Config(dict)`，哈希用 `training.workdir.hash_config`；inventory 由 `tools/gen_docs_inventory.py` 生成并由 `--check` 做漂移检查；**inventory 条目 → 契约文档的覆盖检查尚未机器实现**（`BUG-075` open，`check_docs.py` 当前只校验 ID/链接/索引/元信息/口径，不读 inventory），本文件覆盖情况以人工评审为准。
