# dvisionix/config/ — YAML 加载、继承、CLI 覆盖与 schema 校验

> 状态: 生效
> 受众: agent
> 更新触发: 配置键、schema、默认值、继承/别名规则变化时
> 相关: [配置契约](../../docs/contracts/01-config.md)、[dvisionix/AGENTS.md](../AGENTS.md)

- **职责**：配置系统——YAML 加载、`_base_` 继承与深合并（含 `_delete_`）、点号访问、`--cfg-options` 覆盖、schema 告警、配置哈希；不含模型/训练逻辑。
- **关键文件**：`config.py`（`Config`、`from_default`、`parse_cli_options`）、`schema.py`（键类型/取值校验，未知键只告警）、`defaults/`（base/classification/detection/segmentation）。
- **谁调用它 / 它调用谁**：被 `tools/*.py` 入口与 `training/builder.py` 消费；只依赖 PyYAML，不 import 其他子包（干净底层）。
- **不可做**：默认配置不会自动生效，必须 `from_default` 或显式 `_base_` 引用；schema 只覆盖一层，别指望它拦住 `model.*`/`data.*` 子键拼写错误（`BUG-049`）。
- **详见**：[配置契约](../../docs/contracts/01-config.md)、[配置语义](../../docs/domain/config-semantics.md)、[模块地图](../../docs/architecture/01-module-map.md)
