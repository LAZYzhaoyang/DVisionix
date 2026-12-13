# dvisionix/ — 库本体：子包、注册表与公开入口

> 状态: 生效
> 受众: agent
> 更新触发: 子包增删、公开导出、版本号或惰性导入机制变化时
> 相关: [docs/README.md](../docs/README.md)、[根 AGENTS.md](../AGENTS.md)

- **职责**：库本体，子包 config/data/models/training/metrics/inference/export/utils 加 `registry.py`/`errors.py`；不含 CLI（在 `tools/`）、配置样例（在 `configs/`）与真实数据（仓外只读）。
- **关键文件**：`__init__.py`（`__version__` 唯一来源、PEP 562 惰性导入、`build_*` 懒导出）、`registry.py`（全局注册表）、`errors.py`（异常族）。
- **谁调用它 / 它调用谁**：被 `tools/` 与 `tests/` 导入；按需依赖 torch/torchvision/cv2；子包依赖顺序 config+registry → data → models → training → metrics/inference/export。
- **不可做**：子包间不得反向或平级乱依赖（R1-R3 由 `tools/check_layering.py` 机器检查）；版本号只能改 `__init__.py`，不得手改 `pyproject.toml`。
- **详见**：[模块地图](../docs/architecture/01-module-map.md)、[模型开发规则](../docs/domain/model-dev-rules.md)、[注册表契约](../docs/contracts/02-registry.md)
