# tests/ — pytest 用例与门禁

> 状态: 生效
> 受众: agent
> 更新触发: markers、测试目录映射、夹具/隔离测试模型、门禁机制或 E2E 发现规则变化时
> 相关: [测试规则](../docs/domain/testing-rules.md)、[根 AGENTS.md](../AGENTS.md)

- **职责**：按模块分目录的 pytest 用例（architecture/models/data/training/metrics/inference/export/config/registry/utils）加根级 E2E、模型契约、测试夹具隔离与打包门禁；不重复实现被测逻辑；测试专用模型只作为隔离夹具，不代表生产实现。
- **关键文件**：`conftest.py`（`repo_root`/`configs_root` fixture、路径注入与每用例夹具注册/ownership 清理/注册表基线断言）、`fixtures/isolated_models.py`（测试专用 `Isolated*` 模型/头与 `isolated_*` 注册键；仅测试作用域，不打包）、`test_models/test_isolated_fixtures.py`、`test_models/test_isolated_fixture_ownership.py`、`test_config/test_production_configs.py`（六默认/demo 配置、类数注入、timm 阻塞 CPU 离线）、`test_e2e_configs.py`（自动发现 `configs/**` 可训练配置跑 1 epoch）、`test_model_contracts.py`（decode 签名门禁）、`test_architecture/test_layering.py`、`test_packaging.py`（含发行物无已退出 Toy 断言）。
- **谁调用它 / 它调用谁**：CI 与 PR 清单执行；调用 `dvisionix` 与 `tools/` 公开 API；markers `unit`/`integration`/`slow`/`cuda`/`ddp`（`--strict-markers`）。
- **不可做**：不得删除测试或加无声 `skip`/`xfail`（必须在用例写明原因并登记）；测试禁止访问网络、不得依赖或修改 `project/data/`，产物用 `tmp_path`；不得把测试夹具放进生产注册/官方配置/`dvisionix/`/wheel/sdist，不得依赖已退出的 `dvisionix.models.toy` 或旧 `simple_cnn` 等生产注册；不得在测试中覆盖/误删既有生产注册键（`DR-MODEL-09`）。
- **详见**：[测试规则](../docs/domain/testing-rules.md)、[质量门禁](../docs/architecture/04-quality-gates.md)
