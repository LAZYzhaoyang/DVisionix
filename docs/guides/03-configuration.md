# 配置系统（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: `Config` 加载/合并/CLI 覆盖/schema 校验/别名/配置哈希/workdir/resume 行为或配置键变化时
> 相关: [../contracts/01-config.md](../contracts/01-config.md)、[../domain/config-semantics.md](../domain/config-semantics.md)、`BUG-028`、`BUG-029`、`BUG-030`、`BUG-033`、`BUG-035`、`BUG-045`、`BUG-049`、`BUG-050`、`BUG-054`、`BUG-062`、`BUG-069`、[../todo/bugs.md](../todo/bugs.md)、[05-training.md](05-training.md)

## 1. 你能做什么

用一份 YAML 把数据、模型、任务、损失、指标与训练运行时装配成一次可复现实验，并学会：继承、CLI 覆盖、校验边界、工作目录、断点续训。适用于所有 `tools/train.py` / `infer.py` / `export.py` 的配置；不负责组件本身怎么选（见 [05-training.md](05-training.md) 与 `../contracts/`）。

## 2. 前置条件

- 已安装并激活环境（[01-installation.md](01-installation.md)），在仓库根目录执行命令。
- 手上有可运行的配置：`configs/` 下官方配置，或从 `configs/examples/*.yaml` 复制改写。

## 3. 快速步骤

```yaml
# my.yaml：继承默认配置 + 覆盖少量字段
_base_: "../../dvisionix/config/defaults/classification.yaml"
experiment_name: "my_cls"

model:
  _delete_: true
  type: linear_classifier
  num_classes: 4
  backbone: {type: mobilenetv3_backbone, in_channels: 3, features_only: false, width_mult: 0.5}
  head: {type: cls_head}
data: {dataset: synthetic, image_size: 32, num_samples: 128, val_samples: 32}

training:
  num_epochs: 2
  batch_size: 16
  optimizer: {type: adam, lr: 0.001, weight_decay: 0.0001}
  early_stopping: {enabled: true, monitor: val_loss, mode: min, patience: 3}
checkpoint: {save_dir: checkpoints, monitor: val_loss, mode: min}
```

```bash
# 运行并临时覆盖两个参数（值按 YAML 子集解析）
python tools/train.py --config my.yaml \
  --cfg-options training.num_epochs=5 training.optimizer.lr=0.01 \
  --work-dir /tmp/my_run --force
```

- 运行结束检查 `<work_dir>/<experiment>/<run_id>/config.resolved.yaml`：它才是**实际生效**的配置。
- `_base_` 相对**当前 YAML 所在目录**解析；`--config` 路径相对当前工作目录。

## 4. 完整参数 / 配置

### 4.1 生效链路（谁覆盖谁）

```text
dvisionix/config/defaults/*.yaml（仅 from_default 时读取；不会自动生效）
        ↓
--config 指定的 YAML —— _base_ 链递归合并（越靠后的 base 越先被覆盖，当前文件最后覆盖）
        ↓
CLI --cfg-options（点号路径，优先级最高）
        ↓
必填键校验 + schema 校验（model/data/loss/metrics 子键非法抛 ConfigError；
其余未知键告警；类型错误抛 ValueError）
        ↓
work_dir/config.resolved.yaml（最终快照，复现唯一依据）
```

优先级：`_base_` 链 < 当前 YAML < CLI。**默认配置不会自动并入**：必须写 `_base_` 或用 `Config.from_default(task)`（仅 classification / detection / segmentation 三套）。

编程式等价写法：

```python
from dvisionix.config import Config

cfg = Config.from_yaml("my.yaml")                  # _base_ 递归合并
cfg = Config.from_default("classification")        # 仅三套内置任务默认
cfg.update_from_cli(["training.num_epochs=5"])     # 等价 --cfg-options，原地改写并返回 self
cfg.validate(["task_type", "model.num_classes", "training.num_epochs"])  # 缺键抛 ValueError
warnings = cfg.validate_schema(cfg.task_type)      # 未知键/别名告警；类型错误抛 ValueError
merged = cfg.merge({"training": {"batch_size": 32}})  # 返回新 Config，不修改原对象
cfg.dump("my_effective.yaml")                      # 落盘生效配置（resolved 同源）
```

- `cfg.name` / `cfg["name"]` 返回可继续点号访问的 `Config`；`cfg.get("name")` 返回原始值（dict 不包装）。
- `dump` 写的是当前对象深拷贝的 YAML，不是可原样回读的「规范来源」（`_delete_` 等已消解）。

### 4.2 `_base_`、深合并与 `_delete_`

| 写法 | 行为 |
|---|---|
| `_base_: path` / `_base_: [p1, p2]` | 递归解析，先合并所有 base（列表从左到右，后者覆盖前者），再合并当前文件；`_base_` 本身不出现在最终配置里 |
| dict | 逐键递归深合并 |
| list / 标量 | **整体替换**，不追加、不逐元素合并 |
| 段内 `_delete_: true` | 该段**整段替换**（父配置旧键清空），标记本身从结果移除；`_delete_: false` 无特殊语义，会作为普通键保留 |

`_base_` 循环引用会递归栈溢出（不做检测），不要互相继承。

### 4.3 `--cfg-options` 覆盖规则

- 形式：`a.b.c=value`，多个值用空格分隔（`nargs="*"`）；后面可以继续跟其它 `--option`（argparse 遇到 `-` 前缀即停止消费），但值本身不要以 `-` 开头。
- 值解析顺序：`true/false` → `null/none` → `[...]`/`{...}` 尝试 YAML → `int` → `float` → 字符串；解析失败静默回退字符串。
- 中间层缺失会自动创建 dict；**已存在的非 dict 节点会被覆盖成 dict**。
- 不支持列表下标（`devices.0` 无效）；键名不做白名单校验（拼错后由 schema 告警兜底；`task` / `training.ema` 子键仍可能漏过，见 4.4 与 `BUG-062`/`BUG-069`）。
- 示例：`--cfg-options data.spec=/abs/dvx_dataset.yaml training.devices=[0,1]`。

### 4.4 schema 校验范围（重要边界）

| 范围 | 是否校验 | 说明 |
|---|---|---|
| 顶层键（11 个） | 键名告警 | `experiment_name`/`task_type`/`model`/`data`/`training`/`checkpoint`/`loss`/`metrics`/`task`/`work_dir`/`resume` |
| `training`（27 个） | 键名告警 + 部分类型/取值 | int/num 类型、`accumulate_grad_batches>=1`、`devices` 整数列表、`ema.decay` ∈ (0,1) 等；`pretrained_backbone` 为兼容旧位置（见下） |
| `checkpoint`（8 个） | 键名告警 + 类型/取值 | `save_dir`/`monitor`/`mode`/`save_best_only`/`save_last`/`filename`/`save_every_n_epochs`/`max_epoch_checkpoints`（全部已接线，`BUG-050` fixed） |
| `training.early_stopping`（6 个） | 键名告警 + `mode` 取值 | `enabled`/`monitor`/`mode`/`patience`/`min_delta`/`restore_best_weights` |
| `training.ema` 子键 | **不校验键名** | 只校验 `decay` ∈ (0,1) 与 `enabled` 等已消费键；**未知子键静默忽略**（`BUG-062`，open） |
| `model` 子键 | **校验** | 静态结构键（`MODEL_KEYS`）+ 目标模型构造签名；拼错抛 `ConfigError` 并给「是否想写…」建议（`BUG-049` fixed） |
| `data` 子键 | **校验（封闭白名单）** | 只接受数据源/预处理相关键（`DATA_KEYS`）；未知键抛 `ConfigError`；`data.return_meta` 已移出白名单并**明确报错**（`BUG-050` fixed） |
| `loss` / `metrics` 子键 | **校验（动态白名单）** | 按目标组件构造签名校验；接受 `**kwargs` 的组件对未知键只告警 |
| `task` 子键 | **不校验** | `task` 段原样透传给任务构造；拼错键可能被 `**kwargs` 吞掉（`BUG-069`，open） |
| `optimizer` / `scheduler` 子键 | 不校验 | `optimizer` 透传组件构造参数；`scheduler` 的 `monitor`/`one_cycle` 总步数等语义在构建期校验（见 4.5） |
| 顶层 / `training` / `checkpoint` / `early_stopping` 的未知键 | **只告警不阻断** | 入口逐条 `logger.warning`；真正的类型/取值错误才抛 `ValueError` |

- **`training.pretrained_backbone`（P2 起，`BUG-050` fixed）**：已登记进 `training` 白名单并兼容读取，但每次运行都会给出「旧位置，请迁移到 `model.pretrained_backbone`」的迁移提示；两处同时写时 **`model.pretrained_backbone` 优先**（旧位置移除时间未定，`TD-047`）。
- **`data.return_meta`（P2 起，`BUG-050` fixed）**：不是训练配置键，写入 `data` 段会直接抛 `ConfigError`（不再是静默忽略）；编程式 `BaseDataset(..., return_meta=True)` / `CustomDataset(..., return_meta=True)` 仍可用。
- **`data.max_boxes`（P2 起，`BUG-050` fixed）**：合成检测数据每样本随机生成 `1..max_boxes` 个框（`>=1` 的整数，缺省 `1`；官方检测合成配置为 3 → 历史合成检测对比基线变化）。
- **`data.mean/std`**：训练/导出 sidecar/推理共用的归一化唯一来源（`resolve_normalization`；未配置回退 ImageNet；非法值构建期 `ConfigError`，`BUG-045` fixed）——见 [06-custom-components.md](06-custom-components.md) 与 [13-export-deployment.md](13-export-deployment.md)。
- 校验不能替代自检：`optimizer` 子键与 `task` / `training.ema` 子键仍不校验；`config.resolved.yaml` 仍是确认「我写的值到底生效没有」的唯一依据。
- `data` 段是**封闭白名单**：自定义数据库/外部工具不要在 `data` 段写扩展键（会直接 `ConfigError`），改走 `spec` 或自定义组件的 kwargs（`TD-042`）。
- `loss` 的 list 形态要求每项是 dict 或注册名字符串，空 list / 嵌套 list 抛 `ConfigError`；`metrics` 的汇总语义由 `MetricCollection` 在构建期二次校验。

### 4.5 别名与「写了不生效」的键

- `training.learning_rate` / `training.weight_decay` 是 `training.optimizer.lr` / `.weight_decay` 的便捷别名；同时出现时 **optimizer 内键生效**并给告警。
- **EMA 的配置键是 `training.ema`**（`enabled`/`decay`/`decay_warmup_epochs`/`swap_for_validation`/`save_final`）；旧文档写的 `training.callbacks` 是无效键（会被告警忽略）。`training.ema` 内拼错子键**不会报错**（只校验 `decay` 范围，未知子键静默忽略 → `BUG-062` open）；写完以 `config.resolved.yaml` 核对。
- **梯度裁剪**：配置键是范数裁剪 `training.gradient_clip_val`（底层 `clip_grad_norm_`）；`training.gradient_clip_value` 不是配置键——`gradient_clip_value` 是 `Trainer` 的编程式参数，`Trainer(gradient_clip_value=…)` 可用，但 YAML 里写会被告警忽略（`BUG-054`）。
- **`loss` 支持三种形态**：单条 dict（`{type: cross_entropy, ...}`）、注册名字符串、或 YAML **list 多损失组合**（每项按 `weight` 加权求和，`LossComposer` 实现）；不写 / `null` 表示用任务默认损失，空 list 抛 `ConfigError`。
- **`metrics` 支持四种形态**：YAML **list**（逐项构建）、单条 dict（含 `type`/`_name_`）、`{指标名: 参数}` **映射**（参数保留）、注册名字符串；不写 / `null` 用任务默认预设，**空 list 表示显式不启用任何指标**（`BUG-030` fixed，详见 [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.5）。
- **`checkpoint.*` 全部接线（P2 起，`BUG-050` fixed）**：`checkpoint.filename`（模板，如 `"{epoch:03d}-{val_loss:.4f}.pt"`，`epoch` 为 1-based，可用日志数值键）、`save_every_n_epochs`（每 N epoch 另存 `epoch=<N>.pt`）、`max_epoch_checkpoints`（保留最近 N 个周期存档，超出删除最旧）现在真正生效；缺省时行为与旧版一致（仅 `best.pt` / `last.pt`）。
- **调度器（P2 起，`BUG-035` fixed）**：`one_cycle` 改为 **optimizer step 级**（每个优化步 step；总步数 `total_steps` 显式配置，或 `epochs × steps_per_epoch` 推导，缺省由 Trainer 按 `num_epochs × ceil(len(train_loader)/accumulate_grad_batches)` 推导；`max_lr` 缺省取 optimizer 当前 lr）；`one_cycle` 不可与 `epochs`/`steps_per_epoch` 同 `total_steps` 混写。`reduce_on_plateau`/`plateau` **缺少 `monitor` 时构建期抛 `ConfigError`**（不再是运行期 TypeError）；monitor 键不存在时每 epoch 告警并跳过 step。非 plateau 调度器**忽略**继承来的 `monitor`（cosine 等曲线不再误收指标）。`linear_warmup` 拒绝 plateau 族与 `one_cycle` 主调度器（构建期 `ConfigError`）。
- **`task` 段不校验键名（`BUG-069` open）**：`task` 任意键原样透传给任务构造；`LinearEvalTask` 等接受 `**kwargs` 的任务会吞掉拼写错误。`optimizer` 子键同样透传不校验；`scheduler` 子键由调度器构建器做语义校验（见上）。

```yaml
loss:                                    # 多损失：按 weight 加权求和
  - {type: cross_entropy, weight: 1.0}
  - {type: focal, weight: 0.5}
metrics:                                 # 多指标：list 逐项构建
  - {type: accuracy}
  - {type: top_k_accuracy, k: 3}
  - {f1_score: {average: macro}}         # 映射形式可混在 list 里
# 想用任务默认指标预设：不写 metrics（或写 metrics: null）
```

### 4.6 必填键与默认配置

- 入口必填：`task_type`、`model.num_classes`（`multi_task_classification` 免）、`training.num_epochs`；`data.dataset: dvx` 时还必须有 `data.spec`（缺失抛 `ConfigError`）。
- `Config.from_default(task)` 只有 classification / detection / segmentation 三套内置默认（相互继承 `base.yaml`）；多任务分类、SimCLR 用 `configs/` 官方配置。
- `base.yaml` 提供一批默认值（num_epochs 50、batch_size 32、adam lr 1e-3、reduce_on_plateau、AMP 关闭、早停 patience 10 等）；以 `dvisionix/config/defaults/base.yaml` 为准。

### 4.7 什么该放 `training` / `checkpoint` / `data`

| 段 | 放什么 | 典型键 |
|---|---|---|
| `training` | 训练运行时行为 | `num_epochs`、`batch_size`、`optimizer`、`scheduler`、`amp`、`accumulate_grad_batches`、`gradient_clip_val`、`device`、`strategy`、`devices`、`seed`、`num_workers`、`compile`、`channels_last`、`export_best_onnx`、`log_interval`、`early_stopping`、`ema`、`find_unused_parameters`、`pin_memory`/`persistent_workers`/`prefetch_factor`/`non_blocking`、`pretrained_backbone`（兼容旧位置，优先用 `model.pretrained_backbone`） |
| `checkpoint` | checkpoint 落盘与最优选择 | `save_dir`、`monitor`、`mode`、`save_best_only`、`save_last`、`filename`、`save_every_n_epochs`、`max_epoch_checkpoints` |
| `data` | 数据源与输入尺寸 | `dataset`（`dvx`/`custom`/`synthetic`/预设名）、`spec`、`root`、`image_size`、`num_samples`/`val_samples`、`max_boxes`（合成检测 `1..max_boxes`，默认 1）、`classes`（推理类名）、`mean`/`std`（训练/导出/推理同源归一化；未配置回退 ImageNet）；`return_meta` **不是**配置键（会报 `ConfigError`） |
| `model` / `loss` / `metrics` / `task` | 组件装配 | 由注册表 `type` 选择；`model`/`loss`/`metrics` 子键按组件构造签名校验（拼错抛 `ConfigError`），`task` 子键原样透传给任务构造（不校验，`BUG-069`）；`loss`/`metrics` 支持 list/dict/映射/字符串，见 4.5 |
| 顶层 | 实验元信息与运行指令 | `experiment_name`、`work_dir`、`resume` |

### 4.8 工作目录：优先级与命名

```text
--work-dir（CLI） > 配置 work_dir > 环境变量 DVISIONIX_WORK_DIR > ~/dvisionix_runs
最终目录 = <base>/<experiment_name>/<run_id>
run_id：单进程 <YYYYmmdd-HHMMSS>-<配置哈希前 8 位>；torchrun 下只有 <配置哈希>（无时间戳，保证各 rank 同目录）
```

- 训练产物**必须在代码库外**（默认 `~/dvisionix_runs`）；不要指向仓库内目录。
- `--force`：忽略 resume 配置，新起一个 run（不删除旧目录）。
- `--work-dir` 是工作**根**，不是最终目录；resume `auto` 在该根下的 `<experiment_name>/` 里找最近含 `checkpoints/last.pt` 的 run。

### 4.9 resume 的写法与「哈希坑」

| 需求 | 推荐写法 | 说明 |
|---|---|---|
| 从头训练 | 不写 resume | 默认 `resume: false` |
| 续最近一次 | `--resume auto`（或 `latest`） | 在 work_dir 下定位 `checkpoints/last.pt` |
| 指定 checkpoint | `--resume /abs/path/last.pt` | 显式路径，不做定位 |
| 忽略 resume 重跑 | `--force` | 新起 run |
| 配置内 resume | `resume: true / auto / latest / <path>` | 可用但**不推荐**，见下 |

- **坑：`resume` 参与配置哈希。** 把 `resume: true/auto` 写进 YAML 会改变配置哈希，续训时被 `config_hash` 一致性校验拒绝；用命令行 `--resume` 不进入配置、不影响哈希。
- 续训还会校验 `task_type` / `model_type` / `config_hash`；`schema_version` 高于当前支持版本被拒。
- **checkpoint schema v2（v2.0.2 起）**：新增 `history` / `history_epochs` 持久化，续训后 `history.csv` 是「续训前 + 续训后」**合并**写入而不是覆盖，`best_metrics.csv` 的 `best_epoch` 是**绝对 epoch**（`BUG-028` fixed）；v1 旧 checkpoint 仍可读（历史视为空，续训从当前 epoch 起追加）。P2 起 `rng_state` 增嵌套 `per_rank`（schema 仍 v2，旧扁平格式兼容读取）；外部工具/旧加载器读取完整 checkpoint 时请按 `schema_version` 升级。
- **早停从磁盘恢复 best 已修复**（`BUG-029`）：恢复一律作用在未包装模型（自动剥 `module.`/`_orig_mod.` 前缀），DDP 下 rank0 恢复后广播给其它 rank；键匹配覆盖率过低会明确报错而不是静默零加载。
- **RNG 可复现语义（P2 起，`BUG-033` fixed）**：`training.seed` 非空时，每个 epoch 的 train/val 数据顺序与 worker 增广由 `(seed, 绝对 epoch, rank, tag)` 派生（sha256，不再依赖主进程全局 RNG 消耗历史）；checkpoint 按 rank 保存/恢复 RNG（`rng_state.per_rank`，旧扁平格式仍兼容读取）；DDP 的 sampler seed 改用 `training.seed`；`persistent_workers` 在 seed 非空时被**禁用并告警**（每 epoch 重建 worker 以保证 resume 一致）。`seed: null` 仍不承诺逐位复现；worker RNG 不落盘（由当 epoch 派生种子恢复）；旧 seeded 轨迹不再逐位复现（`TD-043`）。
- **`one_cycle` resume**：须保持相同 `num_epochs`，或显式写 `total_steps`；改变 `num_epochs` 会使总步数与已 step 进度错位（`TD-044`）。
- 仍存在的 resume 边界：**EMA 跨模式 resume**（DDP/compile 包装 ↔ 单进程切换后影子键前缀不匹配可能停更）与 **DDP 下 `validate(raw_model)` 不换入 EMA**（`BUG-057` open）；跨模式续训前先看 [../todo/bugs.md](../todo/bugs.md)。

### 4.10 `config.resolved.yaml`

入口在 `work_dir/config.resolved.yaml` 落盘「实际生效配置」（含 `_base_` 合并与 CLI 覆盖，`sort_keys=False`）：

- 用于复现、排查「我写的值到底生效没有」、给 issue 附证据。
- 它是**快照**不是可回读的规范来源（例如 `_delete_` 已被消解、`_base_` 不再出现）；回读请对照原始 YAML。
- `--resume` / `--work-dir` / `--devices` 等 CLI 参数不写入（它们不是配置内容）。

## 5. 输出与产物

- `config.resolved.yaml`：见 4.10；训练与产物整体布局见 [artifact-contract.md](../domain/artifact-contract.md)。
- 目录命名与优先级见 4.8；产物开关（`best.pt` / `ema_last.pt` / `best.onnx`）见 [05-training.md](05-training.md) 第 5 节。

## 6. 常见问题与限制

- **改了默认配置却没生效**：defaults 不会自动合并，确认写了 `_base_` 或用了官方配置。
- **拼错子键会报 `ConfigError`**：`model` / `data` / `loss` / `metrics` 子键都会被校验（`data` 为封闭白名单），错误信息带点号路径与拼写建议；`optimizer` / `scheduler` 子键仍透传不校验。
- **`training.callbacks` 不是配置键**：EMA 用 `training.ema`；`gradient_clip_value` 是编程式 `Trainer` 参数、不是配置键，YAML 请写 `training.gradient_clip_val`（`BUG-054`）。
- **配置 `metrics:` / `loss:` 现在可用**：list / 单 dict / `{指标名: 参数}` 映射 / 字符串都支持；旧文档「YAML 写 metrics 会崩」已过时，见 4.5 与 [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.5。
- **续训被拒**：先看是否有 `resume` 键入配置或哈希不一致；resume 的 history/早停/RNG 行为见 4.9。
- **`training.pretrained_backbone` 提示迁移**（P2 起，`BUG-050` fixed）：仍兼容读取，但每次校验都会给出「旧位置」提示；新配置写 `model.pretrained_backbone`（两处同时写时以 `model` 为准）。
- **`data.return_meta` 直接报错**（P2 起）：训练配置里写会抛 `ConfigError`（旧版静默忽略）；如需 `meta` 字段请在编程式 Dataset API 用 `return_meta=True`。
- **拼错键的边界**：`model`/`data`/`loss`/`metrics` 会报 `ConfigError`；`training.ema` 与 `task` 段未知键仍**静默忽略/透传**（`BUG-062`/`BUG-069` open），以 `config.resolved.yaml` 为准。
- **`checkpoint.filename` 等不再失效**（P2 起，`BUG-050` fixed）：`checkpoint.filename`/`save_every_n_epochs`/`max_epoch_checkpoints` 已接线；若产物名不符预期，先看 `config.resolved.yaml` 的 `checkpoint` 段与 [05-training.md](05-training.md) §5。
- 新登记待修（open，暂缓）与全部缺陷见 [../todo/bugs.md](../todo/bugs.md)；状态数字见 [../todo/status.md](../todo/status.md)。

## 7. 相关文档

- [../contracts/01-config.md](../contracts/01-config.md)：`Config` API、键表、合并与哈希的权威定义
- [../domain/config-semantics.md](../domain/config-semantics.md)：`DR-CFG-01`–`DR-CFG-07` 规则与代码证据
- [05-training.md](05-training.md)：训练参数、任务类型、DDP 与产物
- [../domain/artifact-contract.md](../domain/artifact-contract.md)、[../todo/status.md](../todo/status.md)
