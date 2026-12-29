# tools/ — CLI 入口与仓库检查脚本

> 状态: 生效
> 受众: agent
> 更新触发: CLI 参数/退出码/产物或检查器规则变化时
> 相关: [CLI 契约](../docs/contracts/09-tools-cli.md)、[根 AGENTS.md](../AGENTS.md)

- **职责**：业务 CLI（`train`/`infer`/`export`/`init_dataset`/`check_dataset`/`convert_dataset`/`benchmark`/`hparam_search`/`check_layering`）加文档检查 `check_docs.py` 与清单生成 `gen_docs_inventory.py`；只做装配，不重复实现库内前后处理、指标或解码。
- **关键文件**：`train.py`（唯一训练入口）、`infer.py`、`export.py`、`init_dataset.py`/`check_dataset.py`（DVX v2 规格生成与体检）、`convert_dataset.py`（v2 reference/copy 转换）、`check_layering.py`（R1-R3 门禁）、`check_docs.py`（文档体系校验）、`gen_docs_inventory.py`（生成 `docs/contracts/_inventory.md`）。
- **谁调用它 / 它调用谁**：用户与 CI 直接执行；调用 `dvisionix` 公开 API，需在项目 conda 环境内运行（本机默认 shell 的 `python` 无 torch）。
- **不可做**：训练/推理/导出产物不得写入代码库（`--output` 显式路径、`--work-dir` 库外）；`init_dataset`/`check_dataset` 只读，不得修改 `project/data/`；`convert_dataset` 只能写独立输出目录，不得覆盖非空输出或写入源 root。
- **详见**：[CLI 契约](../docs/contracts/09-tools-cli.md)、[产物契约](../docs/domain/artifact-contract.md)
