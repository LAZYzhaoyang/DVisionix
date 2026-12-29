# configs/ — 官方配置与 DVX 数据模板

> 状态: 生效
> 受众: agent
> 更新触发: 官方配置增删、任务组件接线、默认模型/损失切换、数据模板格式变化时
> 相关: [配置契约](../docs/contracts/01-config.md)、[根 AGENTS.md](../AGENTS.md)

- **职责**：分类/检测/分割可训练官方配置（均 `_base_` 引用 `dvisionix/config/defaults/*.yaml`）、`datasets/` 的 DVX v2 spec 示例（是数据规格，不是训练配置）、`examples/` 的 DVX 任务模板（`data.spec` 指向 v2 规格）。默认配置使用内置 MobileNetV3（分类）、`sequential_backbone`+`PANet`+`YOLO`（检测，显式 `yolo_detection`）、MiT（分割）；默认 head 不写死 `num_classes`，由 `model.num_classes` 注入。
- **关键文件**：`classification/demo_synthetic.yaml`（冒烟入口；继承默认并覆盖 `model.num_classes`）、`detection/*_synthetic.yaml`（YOLO/DETR/RT-DETR 等）、`segmentation/*.yaml`、`datasets/*.example.yaml`、`examples/dvx_{classification,detection,segmentation,multi_task}.yaml`。
- **谁调用它 / 它调用谁**：`tools/train.py --config`、E2E 门禁（`tests/test_e2e_configs.py` 自动发现可训练配置）；经 `_base_` 继承 `dvisionix/config/defaults/`。
- **不可做**：改动官方配置前先跑 E2E 门禁（新增配置会被自动纳入；不可训练须进 `KNOWN_BROKEN` 并 `xfail(strict=True)`）；`examples/` 的 `data.spec` 是占位路径，不得直接当真实数据用。
- **详见**：[数据流](../docs/architecture/02-data-flow.md)、[配置契约](../docs/contracts/01-config.md)、[配置语义](../docs/domain/config-semantics.md)
