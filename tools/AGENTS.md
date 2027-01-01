# tools/ — CLI 入口与仓库检查脚本

> 状态: 生效
> 受众: agent
> 更新触发: CLI 参数/退出码/产物或检查器规则变化时
> 相关: [CLI 契约](../docs/contracts/09-tools-cli.md)、[根 AGENTS.md](../AGENTS.md)

- **职责**：业务 CLI（`train`/`infer`/`export`/`init_dataset`/`check_dataset`/`convert_dataset`/`evaluate`/`benchmark`/`hparam_search`/`check_layering`）加文档检查 `check_docs.py` 与清单生成 `gen_docs_inventory.py`；S2 模型包构包器 `build_model_package.py`（私有适配 `_s2_package/`，不入任何发行物）；只做装配，不重复实现库内前后处理、指标或解码。
- **关键文件**：`train.py`（唯一训练入口，转发 `dvisionix.assembly.train_from_config`）、`evaluate.py`（新增独立全量复评，默认安全权重；扩展需显式 `--plugin`、完整 checkpoint 需 `--trusted`）、`infer.py`、`export.py`（两者对扩展任务在模型构建/checkpoint 读取前做动作拒绝）、`init_dataset.py`/`check_dataset.py`（DVX v2 规格生成与体检）、`convert_dataset.py`（v2 reference/copy 转换）、`check_layering.py`（R1-R3 门禁）、`check_docs.py`（文档体系校验；C-ID 正则含数字域名 `C-S2-*`，`tests/test_tools/test_check_docs_ids.py` 覆盖）、`gen_docs_inventory.py`（生成 `docs/contracts/_inventory.md`）、`build_model_package.py` + `_s2_package/`（S2 构包器：五类路线/类表/权重信任、导出与 PT 参考、包 v1 清单/校验和/清理、staging 与无覆盖发布、干净运行端 verify 绑定；**builder 192 passed**（task-67 后；历史 task-64 **142**）+ 主打包 **7 passed = 199 passed**；检测 `score/iou_threshold` 巨大整数 `±10**400` 结构化 `BuildError`（task-67），`max_detections`/`topk_per_level`/`strides` 巨大整数维持既有正整数语义；构包链测试用 stub verify，真实干净运行端证据由 task-59 完成；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）**）。
- **谁调用它 / 它调用谁**：用户与 CI 直接执行；调用 `dvisionix` 公开 API，需在项目 conda 环境内运行（本机默认 shell 的 `python` 无 torch）。
- **不可做**：训练/推理/导出/评估产物不得写入代码库（`--output` 显式路径、`--work-dir` 库外）；`init_dataset`/`check_dataset` 只读，不得修改 `project/data/`；`convert_dataset` 只能写独立输出目录，不得覆盖非空输出或写入源 root；**`--plugin` 是唯一扩展授权入口**（配置/数据/checkpoint/`extensions.json` 不触发导入），不要新增固定扩展任务 CLI 分支；扩展 DDP 与扩展 infer/export 执行不在当前范围（提前拒绝）；构包器只接受五种获准代表路线（切片 2 起五类均已放行；不扩展 v9/v10 等非代表变体），不自动导入插件、不下载数据/权重、不训练、不写旧导出/推理/Results/CLI 行为；只认环境变量 `DVX_RUNTIME_PYTHON` 指向的绝对路径干净解释器，验证失败不得发布或回落（`_run_runtime_verify` 对 `None`/不完整结果 fail-closed）；`_s2_package/` 是私有适配器，不得进入任何 wheel/sdist；`check_docs.py` 的 C-ID 正则改动不得回退为 `C-[A-Z]+`；不改 CI/发布流程。
- **详见**：[CLI 契约](../docs/contracts/09-tools-cli.md)、[产物契约](../docs/domain/artifact-contract.md)
