# 组件注册表 API 契约（registry）

> 状态: 生效
> 受众: agent
> 更新触发: 修改 `Registry` / `build_from_cfg` 的签名与行为、注册名规则、重复注册策略、惰性导入策略或全局注册表清单时**必须**同步
> 相关: [README.md](README.md)、[00-conventions.md](00-conventions.md)、`DR-MODEL-10`、`DR-MODEL-12`、`BUG-053`（fixed@b3264c2，收口 `8c2bad9`）、[status.md](../todo/status.md)

本契约规定「组件如何被注册、如何从配置构建」。被构建组件的构造参数/行为归 `04`–`08` 对应契约；本文件只保证注册与构建这一层的语义。

## 1. 范围与稳定性

| 公开对象 | 实现位置 | 稳定性 |
|---|---|---|
| `Registry` 类 | `dvisionix/registry.py:47-188` | `stable` |
| `build_from_cfg(cfg, registry, **default_kwargs)` | `dvisionix/registry.py:195-197` | `stable` |
| 全局注册表对象（清单见 `C-REG-06`） | `dvisionix/registry.py:201-210`；`dvisionix/export/base.py:41`；`dvisionix/training/optim/optimizers.py:16`；`dvisionix/training/optim/schedulers.py:16` | `stable` |
| `RegistryError` 直接导入（兼容路径） | `dvisionix/registry.py:26-29`（`from .errors import RegistryError`） | `stable`（`from dvisionix.registry import RegistryError` 与 `from dvisionix.errors import RegistryError` 等价） |
| 注册键命名/双注册约定 | `00-conventions.md` 的 `C-CONV-02` | `stable` |
| `dvisionix.extensions` 扩展任务目录与插件加载 | `dvisionix/extensions.py`（`C-REG-08`） | `stable`（S1-T 显式扩展面；不是 `Registry` 注册表） |

不覆盖：具体组件的构造签名与行为（归 `04`–`08`）、`build_model` / `build_loss` 等薄封装（归各模块契约）、`tools/` 入口如何选择注册表（`09-tools-cli.md`）。

## 2. 公开 API

### 2.1 构造与元信息

#### C-REG-01 Registry 构造与元信息

| 项 | 内容 |
|---|---|
| 签名 | `Registry(name: str, *, role: Optional[str] = None)`；只读属性 `registry.name -> str`、`registry.role -> Optional[str]`；`role_of(key) -> Optional[str]`；`len(registry) -> int`；`key in registry -> bool`；`repr(registry)` |
| 输入 | `name` 仅用于错误信息与 `repr`，不参与键空间；`role` 可选，缺省 `None`（旧构造等价）；`in` / `len` 针对已注册键 |
| 输出 | `name` 原样返回；`role` 返回声明角色或 `None`；`role_of(key)` 返回条目角色（注册时 `role=` 覆盖优先，否则注册表默认）；`len` 为键数（**双注册的别名各算一个键**） |
| 异常 | 传入未知 `role` 时 `RegistryError`（列出可用角色）；旧无 role 调用无新增异常 |
| 约束 | 注册表是进程内全局可变对象；`repr` 中键列表排序，但键的迭代顺序是插入序（见 `C-REG-02`）；`Registry` 构造不依赖 torch，仅依赖标准库 + `errors`；role 仅用于 `C-REG-07` 的新受控构建链，不改变旧 `build` 语义 |
| 实现位置 | `dvisionix/registry.py:47-70,185-186` |

### 2.2 查询

#### C-REG-02 查询（keys / get）

| 项 | 内容 |
|---|---|
| 签名 | `keys() -> Iterable[str]`；`get(key: str) -> Callable[..., Any]` |
| 输入 | `key` 为注册名（区分大小写） |
| 输出 | `keys()` 返回 `dict_keys` 视图，**插入顺序**（docstring 写「排序」是陈旧描述，实际不排序）；`get` 返回注册的类/函数 |
| 异常 | `get` 未注册：`RegistryError`（`BUG-053` fixed@b3264c2）；消息含注册表名与 `Available: [...]`（排序后的键列表），`hint` 含可用名、最相近拼写建议（`difflib`，无相近项则省略）与「先 import 对应子模块」提示 |
| 约束 | `keys()` 返回的是活视图，不要在遍历时注册；需要稳定快照时自行 `list(...)` 或 `sorted(...)`；inventory/计数必须以运行时 `keys()` 为准，不能数装饰器行数（`DR-MODEL-10`）；`keys()` docstring 仍写「排序」，实际按插入序（陈旧描述，不影响语义） |
| 实现位置 | `dvisionix/registry.py:32-44,69-86` |

### 2.3 注册

#### C-REG-03 注册（register）

| 项 | 内容 |
|---|---|
| 签名 | `register(obj: Optional[Callable] = None, *, name: Optional[str] = None, force: bool = False, role: Optional[str] = None) -> Callable` |
| 输入 | 装饰器用法 `@REG.register()` / `@REG.register(name="snake_case")`；直接调用 `REG.register(SomeClass)`；`name` 缺省用 `obj.__name__`；`role` 可选，缺省继承注册表默认角色 |
| 输出 | 返回被注册对象本身（装饰器不包装类） |
| 异常 | `RegistryError`（`BUG-053` fixed@b3264c2）：既无 `name` 也无法从对象推断非空字符串名（空串/空白也算非法）；同名已注册且 `force=False`（`hint` 提示换名或 `force=True`）；未知 `role` 同抛 `RegistryError` |
| 约束 | 同名重复注册默认失败；`force=True` 时**覆盖**已有键（同时更新条目角色）；注册发生在 import 子模块时（副作用，`DR-MODEL-12`）；注册本身不做 IO/校验 |
| 实现位置 | `dvisionix/registry.py:88-126` |

### 2.4 从配置构建：选择器优先级

#### C-REG-04 从配置构建（build 选择器）

| 项 | 内容 |
|---|---|
| 签名 | `build(cfg: Dict[str, Any], **default_kwargs: Any) -> Any` |
| 输入 | 配置字典；选择器优先级 **`type` > `_name_` > `name`**：① `type` 标准写法，值可为注册名或可调用对象；② `_name_` 是 `type` 的显式别名（**不告警**）；③ `name` 仅兼容路径——只有当值是可调用或**确实是本注册表已注册键**时才作为选择器消费，并发出 `DeprecationWarning`；否则原样留给构造函数 |
| 输出 | `builder(**kwargs)` 的构造结果；`kwargs = default_kwargs` 被 `cfg` 剩余字段覆盖；被选中的选择器键从 kwargs 移除 |
| 异常 | 全部 `RegistryError`（`BUG-053` fixed@b3264c2）：`cfg` 非 dict；三个选择器都缺失（`hint` 提示需要 `"type"` 并列出已注册名）；`type` 值未注册（来自 `get`，含拼写建议）；`cfg[type]` 既非 str 也非 callable。**目标类构造参数错误不包装**（`C-REG-04` 约束，`TypeError`/`ValueError` 由目标类原样抛出，`tests/test_registry/test_exceptions.py::test_constructor_argument_error_is_not_wrapped` 锁定） |
| 约束 | 除选择器外的字段一律原样传给构造函数，因此 `{"type": "timm_backbone", "name": "resnet18"}` 中 `name` 是构造参数（v1.0.0 起不变的约定）；`default_kwargs` 只作缺省值；`cfg` 不被修改（内部先做 `dict(cfg)` 拷贝）；构造参数错误**不包装**，由目标类原样抛出 |
| 实现位置 | `dvisionix/registry.py:128-187` |

### 2.5 `build_from_cfg`

#### C-REG-05 build_from_cfg

| 项 | 内容 |
|---|---|
| 签名 | `build_from_cfg(cfg: Dict[str, Any], registry: Registry, **default_kwargs: Any) -> Any` |
| 输入/输出 | 等价于 `registry.build(cfg, **default_kwargs)`，不追加任何校验或默认值 |
| 异常 | 同 `C-REG-04`（`RegistryError`；构造参数错误不包装） |
| 约束 | 保留此函数是为了旧代码与第三方扩展兼容；新代码推荐直接 `REGISTRY.build(cfg)` |
| 实现位置 | `dvisionix/registry.py:195-197` |

### 2.6 全局注册表对象与导入

#### C-REG-06 全局注册表对象与导入

| 项 | 内容 |
|---|---|
| 签名 | `MODELS` / `BACKBONES` / `LAYERS` / `NECKS` / `HEADS` / `DATASETS` / `TRANSFORMS` / `TASKS` / `LOSSES` / `METRICS`（`dvisionix.registry`）；`EXPORTERS`（`dvisionix.export.base`，经 `dvisionix.export` 导出）；`OPTIMIZERS` / `SCHEDULERS`（`dvisionix.training.optim`，经 `dvisionix.training` 导出） |
| 输入/输出 | 均为 `Registry` 实例；`name` 分别为小写注册表名 |
| 异常 | 无（访问未导入模块的注册表 = 空表，不是错误——见约束） |
| 约束 | 根包 `dvisionix.MODELS` 等**懒加载**：访问时先 import `data` / `models` / `metrics` / `training` 再返回注册表；根包不暴露 `LAYERS` / `EXPORTERS` / `OPTIMIZERS` / `SCHEDULERS`，需从定义模块导入。顶层 `import dvisionix` 后所有注册表为空（`DR-MODEL-12`）；测试/工具必须在计数前显式导入全部触发模块。S1-M 仅为 `MODELS`/`BACKBONES`/`NECKS`/`HEADS`/`LAYERS`/`LOSSES` 声明默认 role（旧调用不受影响），其余注册表 `role=None`；role 只被 `C-REG-07` 使用 |
| 实现位置 | `dvisionix/registry.py:201-210`；`dvisionix/__init__.py:38-87`；`dvisionix/export/base.py:41`；`dvisionix/training/optim/{optimizers,schedulers}.py:16` |

### 2.7 可选角色与仅受控上下文的构建守卫

#### C-REG-07 `controlled_build` / 角色与构造递归

| 项 | 内容 |
|---|---|
| 签名 | `controlled_build(role: str = "model", path: str = "build")` 上下文管理器；`current_controlled_build()`；`ROLE_LEVELS` 只读映射；均从 `dvisionix.registry` 导出 |
| 输入 | `role` 取 `ROLE_LEVELS` 中的逻辑角色（`model` / `component` / `backbone` / `neck` / `head` / `classifier` / `detector` / `segmenter` / `adapter` / `block` / `layer` / `operator` / `shared` / `spec` / `infrastructure`）；`path` 为报错定位前缀 |
| 输出 | 当前上下文状态；`Registry.build` 在上下文内核对角色与递归，返回构造结果；旧路径不进入上下文时行为不变 |
| 异常 | 上下文内向上/反向构建（目标 level < 当前 builder level）或同一 builder/registry-key 在构造栈中重复出现时抛 `RegistryError`，消息含 `path` 与两个 role/level；目标类构造器自身异常仍不包装 |
| 约束 | **仅** `chain_model`/`shared_tower_model` 与新增组合（`sequential`/`repeat`/`residual`/`parallel`）的构造路径进入受控上下文；旧 `MODELS.build`/`build_model`/检测器装配/`LAYERS.build` 旧路径不启用，旧选择器/异常/构造错误语义不变；不新增注册表；角色核对只读条目 role，不改变注册内容 |
| 落点 | `dvisionix/registry.py`（`ROLE_LEVELS`/`controlled_build`/`current_controlled_build` 与 `Registry.build` 守卫分支）；使用：`dvisionix/models/composer.py`；回归：`tests/test_registry/test_registry.py`、`tests/test_registry/test_exceptions.py`、`tests/test_registry/test_s1_role_registry.py`、`tests/test_models/test_s1_chain_shared.py` |

#### C-REG-08 显式任务扩展目录与插件事务（`dvisionix.extensions`）

| 项 | 内容 |
|---|---|
| 公开 API | `load_plugins(plugins: Sequence[str] \| str) -> tuple[PluginSource, ...]`；`register_task(descriptor: TaskDescriptor) -> TaskDescriptor`；值类型 `TaskDescriptor` / `TaskActions` / `ClassPolicy` / `BatchPolicy` / `SamplingPolicy` / `Evaluator` / `EvaluationProtocol` / `EvaluationReport` / `PluginSource`（从 `dvisionix.extensions` 导入，不在根包重导出） |
| 输入 | 插件参数为已可导入的 module 名或存在的 `.py` 文件路径（`--plugin` 可重复；同来源/同模块/规范化路径去重）。`TaskDescriptor` 必须显式给出 `actions`、`class_policy`、`batch_policy`，`sampling_policy` 可缺省；`@`/`force` 覆盖路径不存在 |
| 输出 | `load_plugins` 返回本次加载/命中的入口来源（首次出现顺序，去重）；来源含 `spec/kind/module/origin/sha256/version/tasks`，`version` 取模块 `__version__` 或 descriptor.version（缺省 `unversioned`） |
| 异常 | `ExtensionError`：空/非法条目不导入、模块/文件不存在、重复扩展名、与内置 `TASK_TYPES` 冲突、缺 class/batch policy、插件未注册任务、插件顶层导入/注册失败、嵌套调用；Python 直接 `register_task` 也拒绝重名/内置名 |
| 约束 | **授权只来自显式参数**：配置、数据、checkpoint、`extensions.json` 不触发导入；同一进程内显式加载后注册对后续显式装配可见，新进程必须重新授权。`load_plugins` 一次调用是框架事务：全部成功后才提交扩展注册表；任一失败丢弃本次全部暂存项并尽力移除本次新建的框架入口模块（回滚不覆盖 helper 模块/Python 副作用，无沙箱）。扩展目录独立于 `Registry`/`TASKS`：不改写、不 `force` 覆盖内置 `TASKS`，`TASK_TYPES` 静态五值不变；扩展 task 的配置校验由装配层将 descriptor.name 作为**本次显式** `allowed_task_types` 传入 `Config` |
| 落点 | `dvisionix/extensions.py`；装配消费 `dvisionix/assembly.py`；测试 `tests/test_training/test_s1t_extensions.py`、`tests/test_training/test_s1t_pair_task.py`；回归 `tests/test_config/test_schema.py`（`_TASK_MAPPING` 与 `TASK_TYPES` 一致） |

## 3. 模块级规则

| 规则 | 说明 | 关联 |
|---|---|---|
| 注册名规则 | 多数注册表（MODELS/BACKBONES/LAYERS/NECKS/HEADS/DATASETS/TRANSFORMS/LOSSES/METRICS）每个类双注册：类名 + snake_case；TASKS（类名，循环注册且幂等）/ OPTIMIZERS（框架名小写）/ EXPORTERS（格式名）单键；SCHEDULERS 为函数键 + 别名 | `DR-MODEL-10` |
| 重复注册 | 默认抛 `RegistryError`；`force=True` 覆盖；TASKS 用「不存在才注册」的循环保护重复 import | `C-REG-03` |
| 扩展任务注册 | 独立于 `Registry`/`TASKS`：内置名与重名一律 `ExtensionError`，无 `force`；`load_plugins` 事务失败不残留框架注册；授权只来自显式参数 | `C-REG-08`、`ADR-0019` |
| 键的命名空间 | 每个 Registry 独立命名空间；同名类可注册进不同注册表；键区分大小写 | `DR-MODEL-10` |
| 惰性导入 | 注册发生在子模块 import 时；`import dvisionix` 不填充注册表；「用注册表前先 import 对应子模块」是契约而非缺陷（`DR-MODEL-12`）；不得在注册时自动 import 模块来「猜」组件 | `DR-MODEL-12` |
| 构建不校验 | `build` 只做选择器解析与参数转发，不校验必填参数/类型/取值范围；构造错误由组件类抛出（因此组件的错误类型归 `04`–`08`） | `C-REG-04` |
| 薄封装 | `build_model` / `build_dataset` / `build_metric` / `build_task` / `build_loss` 等价于对应注册表 `build`；`build_exporter` 在未注册格式时抛 `ConfigError`（列出已注册格式）；`build_optimizer` 默认 `type=adam, lr=1e-3`；`build_scheduler` 返回 `(scheduler, monitor)`；`build_transform` 接受实例/字符串/字典 | 各模块契约 |
| 计数口径 | 契约与 `_inventory.md` 以运行时 `Registry.keys()` 为准；双注册使「键数 > 实现数」，不能混用；注册表规模等数字只在 `status.md` | `DR-MODEL-10` |
| 可选角色/受控守卫 | 角色为可选声明；角色层级与构造递归只在 `controlled_build` 上下文执行，旧路径不提高门槛；新装配不得新增注册表或绕过角色检查 | `C-REG-07`、`DR-MODEL-14` |

## 4. 错误、降级与可选依赖

- `RegistryError` 已全面接入（`BUG-053` fixed@b3264c2）：`get` 未命中、重复注册、无法推断注册名、`build` 的 `cfg`/选择器类型错误、缺选择器、未注册 `type` 都抛 `RegistryError`（继承 `DVisionixError`，`hint` 含可用名/拼写建议/修复动作）；构造参数错误**不包装**，按 `C-REG-04` 由目标类抛出。调用方可用 `except RegistryError`（或 `except DVisionixError`）统一捕获；`from dvisionix.registry import RegistryError` 仍可用（`8c2bad9` 恢复直接导入）。
- 分层例外（`DR-MODEL-01`）：`dvisionix/registry.py → dvisionix/errors.py` 属 infrastructure 层内依赖，已登记 `docs/architecture/layers.yaml` 的 R2 例外（`BUG-053` 收口 `8c2bad9`）；新增同层依赖须先登记例外。
- 无降级：未注册就是错误，不自动 import、不按类名猜测、不回退默认组件。
- 旧选择器 `name` 的兼容路径发出 `DeprecationWarning`（`stacklevel=2`），这是契约承诺的告警，不视为错误。
- 无可选依赖：`registry.py` 只依赖标准库（`difflib`/`warnings`/`typing`）与 `errors`，不导入 torch。

## 5. 兼容性

- v1.1：顶层惰性导入后注册表不再自动填充；官方配置从 `name` 迁移到 `type`，`name` 保留兼容路径并告警。
- S1-T（已随 v2.0.3 本地发布）：新增 `dvisionix.extensions` 显式任务目录，不改变既有 `Registry` 重名/`force` 语义与 `TASKS`；`TASK_TYPES` 仍为静态五值，扩展 task_type 只经显式插件装配的 `allowed_task_types` 进入当次校验。
- `_name_` 是 `type` 的显式别名（无告警），用于「配置里同时要传构造参数 `name`」的场景；`{"type": ..., "name": ...}` 的 `name` 原样透传，此行为被 `tests/test_registry/test_registry.py` 锁定。
- 破坏性变更：删除选择器兼容路径、改名全局注册表、改变重复注册语义、改变 `keys()` 顺序保证 → ADR + 主版本。
- 已知偏差：`keys()` docstring 称「排序」，实际按插入顺序返回（不影响契约语义）。`BUG-053` 已关闭，无待修偏差。

## 6. 与 inventory 的一致性

- inventory 的「注册表键」一栏必须直接取运行时 `Registry.keys()`（先 import 所有触发模块），逐键对应到 `04`–`08` 中声明该组件的契约条目；本文件覆盖的是注册/构建机制本身。
- 根包导出清单以 `dvisionix/__init__.py::__all__` 为准：根包**不导出** `LAYERS` / `EXPORTERS` / `OPTIMIZERS` / `SCHEDULERS`——inventory 生成时需从各自定义模块补齐这些注册表的键。
- `DVXDataset` 未注册进 `DATASETS`（只经入口 `data.dataset: dvx` 构建），这是数据层已知边界（见 `03-data.md`），inventory 中不应期待其键存在。
