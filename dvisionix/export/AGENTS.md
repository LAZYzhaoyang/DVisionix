# dvisionix/export/ — 模型导出、一致性校验与部署扩展点

> 状态: 生效
> 受众: agent
> 更新触发: Exporter 契约、导出产物/metadata 或校验口径变化时
> 相关: [导出契约](../../docs/contracts/08-export.md)、[dvisionix/AGENTS.md](../AGENTS.md)

- **职责**：`BaseExporter`/`EXPORTERS`、`ExportResult`/`VerifyReport`、ONNX 导出与数值校验、`<output>.json` sidecar、TensorRT 占位扩展点。
- **关键文件**：`base.py`（`build_exporter`、返回类型）、`onnx_exporter.py`（导出 + `verify`）、`tensorrt.py`（占位）。
- **谁调用它 / 它调用谁**：被 `tools/export.py` 调用；对传入模型只导出 `forward`（不 import 具体模型类），复用 `inference.preprocess` 的 `PreprocessSpec` 写 sidecar，依赖 `registry`/`utils`。
- **不可做**：导出/校验不得留下调用者模型状态变更（临时 eval/device 须 `finally` 恢复）；不得把 decode/NMS 混进 raw forward 的导出契约。
- **详见**：[导出契约](../../docs/contracts/08-export.md)、[产物契约](../../docs/domain/artifact-contract.md)
