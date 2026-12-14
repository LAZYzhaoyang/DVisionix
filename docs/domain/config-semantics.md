# 配置语义规则（config-semantics）

> 状态: 生效
> 受众: agent
> 更新触发: 修改 `Config` 加载/合并/CLI 覆盖、schema 白名单、别名、配置哈希、workdir 解析或入口必填键时必须同步本页
> 相关: `DR-CFG-01`–`DR-CFG-07`、`ADR-0002`、`ADR-0013`、`BUG-030`、`BUG-049`、`BUG-050`、`BUG-053`、`BUG-054`、[docs/README.md](../README.md)

配置是 DVisionix 的唯一入口：同一个 YAML 既决定组件装配，也决定 workdir 与 resume 一致性。本页只写「代码没写进 API、但违反了就出错」的语义，不重复配置键清单（键清单见 `docs/contracts/01-config.md`）。

## 1. 规则总表

### 1.1 配置生效链路（读规则前必看）

```
默认 YAML（仅 from_default 显式加载）
      |
      |  不自动合并
      v
--config 指定的 YAML --(_base_ 递归 -> 深度合并，当前文件覆盖 base)
      |
      v
Config 对象 --(_cfg-options / update_from_cli，点号路径覆盖)
      |
      v
validate(必填键) -> validate_schema(未知键告警 / 类型错误抛错) -> 组件构建
      |
      v
work_dir/config.resolved.yaml（最终生效配置，唯一可复现依据）
```

三个容易误解的点：

- **`dvisionix/config/defaults/*.yaml` 不会自动生效**：只有 `Config.from_default(task)` 显式读取（`config/config.py:73-83`）；官方配置通过 `_base_: "../../dvisionix/config/defaults/classification.yaml"` 显式继承（如 `configs/classification/demo_synthetic.yaml:1-2`）。
- **CLI 覆盖发生在 YAML 合并之后**，因此 CLI 优先级最高；值按 YAML 子集解析（`[0, 1]` 列表、`{"a": 1}`、bool/null/int/float，`config/config.py:240-265`）。
- **`_base_` 是保留键**：加载时先 `pop` 掉，不会出现在最终配置里；列表形式的 base 按书写顺序从左到右合并，**越靠后的 base 覆盖越靠前的**，当前文件最后合并（`config/config.py:54,58-70`）。
- **schema 分层校验（P1 批次已收紧）**：顶层 + `training` + `checkpoint` + `training.early_stopping` + `training.ema` 的未知键只告警；`model`/`data`/`loss`/`metrics` 的子键会校验——`model` 按注册表目标类构造签名 + 静态结构键做动态白名单（模型段不接受 `**kwargs` 兜底），`data` 是**封闭白名单**，`loss`/`metrics` 先验形态再按目标类签名校验；以上未知子键抛 `ConfigError`（`BUG-049` fixed@34dd785）。`optimizer`/`scheduler` 子键仍不校验（拼错静默用默认值，`BUG-050` 范围）；`model.num_classes`、`data.image_size` 另做值类型校验。

### 1.2 关键配置项的消费点（改键必须同时改这里）

| 配置路径 | 消费处 | 失效表现 |
|---|---|---|
| `task_type` | `tools/train.py:44-51`（任务映射）、`:239-247`（任务构建参数） | 未知任务直接 `KeyError`；任务/模型错配由契约校验拦截 |
| `training.optimizer` / `training.scheduler` | `tools/train.py:249-256` → `BaseTask.configure_optimizers` | 拼错子键不报错，静默用默认 optimizer |
| `training.ema` | `training/builder.py:46-60`（`build_callbacks`） | 写成 `training.callbacks`（旧文档写法）则 EMA 不生效（`BUG-054`） |
| `metrics` / `loss` | `tools/train.py` 的 `build_task_cfg` 校验形态后注入任务；`MetricCollection`/`build_losses` 构建 | 非法形态抛 `ConfigError`；配置形态语义见 `01-config.md`（`BUG-030` fixed@94fd235） |
| `model` / `data` 子键 | `config/schema.py` 的 `_validate_model_section`/`_validate_data_section` | 未知子键抛 `ConfigError`；`data` 为封闭白名单（`BUG-049` fixed@34dd785） |
| `checkpoint.monitor/mode` | `training/builder.py:19-31` → `ModelCheckpoint` | monitor 不存在的键 → best.pt 永不产出（`DR-TRAIN-03`） |
| `data.dataset` / `data.spec` | `tools/train.py:163-179`（数据源选择） | 缺 `data.spec` 直接 `ConfigError` |
| `work_dir` / `experiment_name` | `training/workdir.py:44-81` | 目录落点变化，resume auto 找不到 run |

### 1.3 规则总表

| ID | 规则（可执行判断） | 原因 | 代码位置 | 检查方式 | 状态 |
|---|---|---|---|---|---|
| `DR-CFG-01` | 优先级：`_base_` 链（后者覆盖前者）< 当前 YAML < CLI；defaults 不自动生效 | 否则「以为改了默认值」或继承顺序反了 | `config/config.py:39-71,203-232`；`tools/train.py:342-343` | `tests/test_config/test_config.py` | 生效 |
| `DR-CFG-02` | 深合并：dict 递归合并、list/标量整体替换、`_delete_: true` 表示整段替换并删除标记 | 半合并会让父配置的类型专属参数泄进子配置 | `config/config.py:87-117` | `tests/test_config/test_delete_marker.py` | 生效 |
| `DR-CFG-03` | 未知键分层处理：顶层/`training`/`checkpoint`/`early_stopping`/`ema` 只告警不阻止；`model`/`data`/`loss`/`metrics` 未知子键抛 `ConfigError`（`data` 封闭白名单）；白名单内类型/取值错误抛 `ValueError` | 拼错的键要能被看到；子键拼错静默失效是最危险的一类；类型错误必须尽早失败 | `config/schema.py:31-180,389-545,547-650` | `tests/test_config/test_schema.py`、`tests/test_config/test_subkey_validation.py` | 生效（`BUG-049` fixed@34dd785；`training.pretrained_backbone` 仍误告警 → `BUG-050` open） |
| `DR-CFG-04` | `training.learning_rate/weight_decay` 是便捷别名，`optimizer.lr/weight_decay` 同存时后者生效；`gradient_clip_val` 是唯一梯度裁剪配置键（范数裁剪）；`gradient_clip_value` 只是 `Trainer` 编程参数（值裁剪），不是配置键 | 双写不报错但不清楚谁生效；把编程参数当配置键会静默无效 | `config/schema.py:31-71,140-149`；`tools/train.py:249-256`；`training/tasks/base.py:24-35`；`training/trainer.py:319-320,340-341,747-754` | `tests/test_config/test_schema.py`、`tests/test_training/test_task_config.py` | 生效（`training.callbacks` 不是配置键、`training.gradient_clip_value` 无效 → `BUG-054` fixed@5580b72） |
| `DR-CFG-05` | 配置哈希 = 解析后配置 YAML 的 sha1 前 8 位；参与 workdir 命名与 resume 一致性；`resume` 键本身会改变哈希 | 同配置可复现定位；把 `resume` 写进配置会让续训被拒 | `training/workdir.py:84-91,74,80`；`trainer.py:1008-1014` | `tests/test_training/test_checkpoint_contract.py:79-97` | 生效 |
| `DR-CFG-06` | `DVISIONIX_WORK_DIR` 只改「默认工作根」，不覆盖显式 `--work-dir`/`work_dir`；训练产物必须落在代码库外 | 产物入库会污染仓库并进入打包 | `training/workdir.py:19-23,59` | `tests/test_training/test_workdir_resume.py:41-53` | 生效 |
| `DR-CFG-07` | 训练入口必填 `task_type`/`model.num_classes`/`training.num_epochs`（多任务分类免 `num_classes`）；构建前校验并 dump `config.resolved.yaml` | 缺键要在建组件前失败；resolved 是复现唯一依据 | `tools/train.py:342-358`；`config/config.py:170-177`；`training/workdir.py:152-157` | `tests/test_config/test_config.py`、E2E 门禁 | 生效 |

## 2. 规则详情

### DR-CFG-01 加载优先级（_base_ 链→CLI；defaults 不自动生效）

| 字段 | 内容 |
|---|---|
| 规则 | `Config.from_yaml` 递归解析 `_base_`（字符串或列表，相对当前文件目录），先合并所有 base、再合并当前文件；CLI `--cfg-options a.b=v` 在 `from_yaml` 之后覆盖；`Config.from_default(task)` 是**唯一**默认值自动加载路径，普通 `from_yaml` 不会隐式并入 defaults。 |
| 原因 | 继承顺序决定「谁覆盖谁」；defaults 隐式生效会让任何配置都无法确定真实值（`ADR-0002` 的显式装配原则）。 |
| 代码位置 | 实现：`dvisionix/config/config.py:39-46`（`from_yaml`）、`:48-71`（`_load_yaml_with_inheritance`）、`:58-59`（str/list）、`:62-70`（相对路径 + 先 base 后当前）、`:203-232`（`update_from_cli`/`_set_nested`）；`from_default` 在 `:73-83`。消费：`tools/train.py:342-343`、`tools/export.py:225-227`、`tools/infer.py` 同模式。 |
| 检查方式 | `tests/test_config/test_config.py:54-68`（继承、from_default）；`:44-52`（YAML 往返）。 |
| 违反后果 | 改了 base 以为生效（实际被当前覆盖）；或反过来以为 defaults 生效但没写 `_base_`，关键参数缺失后取到组件构造默认值。 |
| 关联 | `DR-CFG-02/07`、`ADR-0002`。 |

### DR-CFG-02 深合并与 `_delete_`

| 字段 | 内容 |
|---|---|
| 规则 | 合并两个 dict 时逐键递归合并；value 为 **list 或标量时整体替换**（不追加/不逐元素合并）；override 段写 `_delete_: true` 时该节点**整段替换**（不递归），且 `_delete_` 标记本身不得出现在最终配置里。 |
| 原因 | 父配置里为某任务类型准备的参数（如分类的 `metrics`）在子配置切换任务后必须能被整体清掉，否则会静默带进不匹配的配置。 |
| 代码位置 | 实现：`dvisionix/config/config.py:87-107`（`_deep_merge`：`:91-93` 文档、`:96-106` 分支与 `_delete_` 剔除）、`:109-117`（`merge` 公开接口）。消费：`_load_yaml_with_inheritance`（`:68,70`）、`Config.merge`。 |
| 检查方式 | `tests/test_config/test_delete_marker.py:9-25`（`test_delete_marker_replaces_dict`、`test_delete_marker_removed_from_result`、`test_normal_merge_still_deep`）。 |
| 违反后果 | 列表被意外「合并」成不可预期内容；残留的父参数使配置校验/组件构造读到错误值。 |
| 关联 | `DR-CFG-01`。 |

### DR-CFG-03 未知键分层处理与类型错误抛错白名单范围

| 字段 | 内容 |
|---|---|
| 规则 | **分层校验**（`BUG-049` fixed@34dd785）：① 顶层 / `training` / `checkpoint` / `training.early_stopping` / `training.ema` 的未知键**只产生 warning**，由入口打印，不阻止运行；② `model` 段 = 静态结构键 `MODEL_KEYS` + 目标模型构造签名动态白名单（模型段不接受 `**kwargs` 兜底），`data` 段是**封闭白名单** `DATA_KEYS`，`loss`/`metrics` 先做形态校验再按目标类构造签名校验；三者未知子键一律抛 `ConfigError`（消息含点号路径、合法键与拼写建议）；③ 声明 `**kwargs` 的损失/指标组件未知键只告警；④ `optimizer`/`scheduler` 子键仍不校验（拼错静默用默认值）。白名单内已知键的**类型/取值错误必须抛 `ValueError`**。白名单范围：顶层 11 键、`training` 26 键、`checkpoint` 5 键、`training.early_stopping` 6 键、`training.ema`（由 ema.decay 校验取值）。 |
| 原因 | 未知键告警是为了抓「配了没生效」，把顶层/训练段未知键升级为错误会让历史配置全部不可用；但 `model`/`data`/`loss`/`metrics` 的子键拼错会**静默失效**，必须硬失败。类型错误则必须硬失败，否则会在很深的位置以奇怪异常出现。 |
| 代码位置 | 实现：`dvisionix/config/schema.py:31-71`（`KNOWN_TOP_LEVEL`/`TRAINING_KEYS`/checkpoint/early_stopping）、`:119-180`（`MODEL_KEYS`/`DATA_KEYS`）、`:389-545`（model/data/loss/metrics 段校验，`ConfigError`）、`:547-649`（`validate_schema`：未知键 warning + int/num 类型校验 + 取值范围）。消费：`Config.validate_schema`（`config/config.py:188-199`）、`tools/train.py:349,368-369`（打印 warning）。 |
| 检查方式 | `tests/test_config/test_schema.py`（未知键告警、类型错误抛错、别名提示）、`tests/test_config/test_subkey_validation.py`（model/data/loss/metrics 拼错键均 `ConfigError` 且 hint 正确、官方配置零误告警）。 |
| 违反后果 | `model.typo_key`/`data.spec_` 之类拼写错误不会再静默（`BUG-049` fixed）；外部配置若依赖未消费键透传，会从「静默忽略」变为报错；`training.pretrained_backbone` 被入口读取却不在白名单 → 每次运行都出现「未知键」误导告警（`BUG-050` open）。 |
| 关联 | `DR-CFG-04/07`；`BUG-049`（fixed）、`BUG-050`（open）、`ADR-0013`。 |

### DR-CFG-04 learning_rate/weight_decay 别名

| 字段 | 内容 |
|---|---|
| 规则 | `training.learning_rate`/`training.weight_decay` 是 `training.optimizer.lr`/`weight_decay` 的便捷别名：两者同时存在时 **optimizer 内的值生效**，schema 会给出告警提示；Task 构造函数的 legacy 参数（`learning_rate`/`weight_decay`）写入 `optimizer_cfg`，优先级高于 `optimizer_cfg` 原值。**梯度裁剪**：配置只认 `training.gradient_clip_val`（范数裁剪，`clip_grad_norm_`）；`training.gradient_clip_value` 不是配置键、写了只告警不生效，但 `Trainer(gradient_clip_value=...)` 作为**编程参数**可用（值裁剪，优先于 `gradient_clip_val`）。`training.callbacks` 同样不是配置键（EMA 走 `training.ema`）。 |
| 原因 | 历史配置同时存在两种写法；若无优先级规则，实验不可解释。 |
| 代码位置 | 实现：`dvisionix/config/schema.py:45-71`（`TRAINING_KEYS` 含 `gradient_clip_val`、不含 `callbacks`/`gradient_clip_value`）、`:89-95`（`_NUM_KEYS`/`_OPTIONAL_NUM_KEYS`）、`:595-607`（同存告警）；入口注入 `tools/train.py:249-256`（`optimizer_cfg.setdefault("lr", training.get("learning_rate", ...))`）；Task legacy 合并 `training/tasks/base.py:24-35`；梯度裁剪消费 `training/trainer.py:319-320,340-341,747-754`（`gradient_clip_value` 优先）。 |
| 检查方式 | `tests/test_config/test_schema.py`（别名告警）；`tests/test_training/test_task_config.py`（optimizer/scheduler 构建）。 |
| 违反后果 | 双写时实际生效值与被阅读的键不一致；把 `training.gradient_clip_value`/`training.callbacks` 当配置键会「写了但无效」（`BUG-054` fixed@5580b72）；把 `Trainer(gradient_clip_value=...)` 与配置 `gradient_clip_val` 当成同一物会误判裁剪口径。 |
| 关联 | `DR-CFG-03`；`BUG-054`（fixed）、`ADR-0013`。 |

### DR-CFG-05 配置哈希（sha1 前 8 位，resume 键入哈希坑）

| 字段 | 内容 |
|---|---|
| 规则 | 配置哈希 = 解析后配置 `to_dict()` 经 `yaml.safe_dump(sort_keys=True)` 后取 `sha1` 前 8 位；它参与 ①非分布式 workdir 目录名 `<时间戳>-<hash8>`、②torchrun 下确定性目录名、③checkpoint 的 `config_hash` 与 resume 一致性校验。**把 `resume: auto/true` 写进 YAML 会改变哈希**，导致续训被判为「配置不一致」；推荐用命令行 `--resume`，它不进入配置。 |
| 原因 | 哈希必须只反映「训练语义」；`resume` 是运行指令不是训练配置，写进 YAML 会让同一实验的两次运行哈希不同。 |
| 代码位置 | 实现：`dvisionix/training/workdir.py:84-91`（`hash_config`）、`:74`（目录后缀）、`:80`（torchrun 确定性目录）；写入 checkpoint `training/builder.py:98` → `trainer.py:970`；校验 `trainer.py:1008-1014`。消费：`tools/train.py:351-356`（`--resume` 命令行参数不写入 cfg）。 |
| 检查方式 | `tests/test_training/test_checkpoint_contract.py:79-97`（hash 不一致拒绝/一致通过）；`tests/test_config/test_config.py` 无哈希稳定性专项用例。 |
| 违反后果 | 合法续训被拒（把 resume 写进 YAML）；或不同配置落到同一目录互相覆盖（哈希碰撞/未包含某个实际影响训练的值）。 |
| 关联 | `DR-TRAIN-09/11`、`DR-CFG-06`。 |

### DR-CFG-06 `DVISIONIX_WORK_DIR` 只改默认工作根、产物在库外

| 字段 | 内容 |
|---|---|
| 规则 | `DVISIONIX_WORK_DIR` 环境变量只决定**默认工作根**（优先级低于 `--work-dir` 与配置 `work_dir`）；训练产物（日志/checkpoint/history/export）必须落在代码库外，默认 `~/dvisionix_runs`；不得把 workdir 指向仓库内目录。 |
| 原因 | 产物/大文件入库会污染仓库、破坏打包与 CI；环境变量只应做「本机默认值」，不能压过显式配置。 |
| 代码位置 | 实现：`dvisionix/training/workdir.py:19-23`（`default_work_root`：env > `~/dvisionix_runs`）、`:59`（`base = cli_work_dir or cfg.get("work_dir") or default_work_root()`）。消费：`tools/train.py:355-357`（`--work-dir`）、`AGENTS.md:41,75`（硬约束）。 |
| 检查方式 | `tests/test_training/test_workdir_resume.py:41-53`（默认在库外、优先级、不落在 DVisionix 目录）。 |
| 违反后果 | 产物误入库；CI/打包带上训练垃圾；多实验互相覆盖。 |
| 关联 | `DR-CFG-05`、`DR-TRAIN-09`、`DR-ART-01`。 |

### DR-CFG-07 入口必填键与 config.resolved.yaml。

| 字段 | 内容 |
|---|---|
| 规则 | `tools/train.py` 在构建任何组件前校验必填键：`task_type`、`model.num_classes`、`training.num_epochs`；`task_type == multi_task_classification` 时移除 `model.num_classes`（类别数在各 head 中）；校验失败抛 `ValueError` 并终止。解析后的最终配置必须 dump 到 `<work_dir>/config.resolved.yaml`，作为该次运行唯一可复现依据。 |
| 原因 | 缺键在构建期才暴露会浪费数据加载与显存；resolved dump 是「实际生效值」而非「写的值」，继承/CLI 覆盖后必须落盘才能复现。 |
| 代码位置 | 实现：`tools/train.py:344-349`（required_keys + `cfg.validate` + `validate_schema`）、`:355-358`（`resolve_work_dir` → `dump_config`）；`config/config.py:170-177`（点号路径必填校验）、`:179-186`（`_has_nested_key`）；`training/workdir.py:152-157`（`dump_config`）。消费：E2E 门禁断言 `config.resolved.yaml` 存在（`tests/test_e2e_configs.py:185-191`）。 |
| 检查方式 | `tests/test_config/test_config.py:75`（`validate`）；`tests/test_e2e_configs.py` 每个官方配置都验证 resolved dump。 |
| 违反后果 | 启动到一半才报缺键；复现时无法确定实际生效配置（尤其 CLI 覆盖与 `_base_` 链）。 |
| 关联 | `DR-CFG-01/03`、`DR-TRAIN-14`。 |

## 3. 与其他规则的关系

- **与训练**：`DR-CFG-05` 的哈希直接服务 `DR-TRAIN-11` 的 resume 校验；`DR-CFG-07` 的构造顺序与 `DR-TRAIN-14` 的契约校验时机是同一条链路的前后两段。
- **与产物**：`DR-CFG-06/07` 决定 `DR-ART-01` 的 work_dir 布局与 `config.resolved.yaml` 的存在。
- **与模型注册**：`DR-MODEL-10` 的 `type`/`_name_`/`name` 选择器是配置语义的一部分，但注册表行为归 `model-dev-rules.md`，不在此重复。
- **数字口径**：本页不写测试数/覆盖率，基线见 [docs/todo/status.md](../todo/status.md)。
- **已知文档冲突（旧文档路径仅历史）**：`docs/config_system.md:180-182`（旧版）正确记录了 resume 键入哈希的坑（保留该语义）；`docs/quick_start.md:64`（旧版，已迁移为 `docs/guides/02-quickstart.md`）的 EMA 配置键 `training.callbacks` 是错的（实为 `training.ema`，见 `DR-TRAIN-05`，`BUG-054`）。
- **维护要求**：新增/删除任何配置键必须同时更新 ①`config/schema.py` 白名单或子键校验逻辑、②`docs/contracts/01-config.md`、③本页「消费点」表、④`CHANGELOG.md`；只改 YAML 示例不改 schema 会产生「配了但无效/误告警」。
- **反例（禁止）**：在代码里用 `cfg.get("some.key")` 读取未登记键。历史上 `training.pretrained_backbone` 就是这样被读取的，结果每次训练都误报「未知键」（`BUG-050`）。
- **本页与 `docs/contracts/01-config.md` 的分工**：契约页列「有哪些键、类型是什么」；本页回答「多个来源冲突时谁生效、校验边界在哪、哈希和 workdir 怎么算」。两者冲突时以代码为准并开 `BUG-xxx`。
- **更新本页的触发**：`config/config.py`、`config/schema.py`、`training/workdir.py` 或 `tools/train.py` 的配置处理段被修改时，必须同一个 PR 内回来更新对应规则的「代码位置」。
