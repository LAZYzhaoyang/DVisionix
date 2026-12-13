# ADR-0008: 导出体系与 v2.0.0 返回类型变更

> 状态: 生效
> 受众: maintainer
> 更新触发: 修改导出接口（`BaseExporter`/`EXPORTERS`/`ExportResult`/`VerifyReport`）、返回类型、ONNX 元数据/sidecar 格式或新增导出格式时（改 `dvisionix/export/` 或 `tools/export.py` 必须同步本 ADR 与 `contracts/08-export.md`、`guides/13-export-deployment.md`）
> 相关: [contracts/08-export.md](../contracts/08-export.md)、`docs/guides/13-export-deployment.md`（P3）、BUG-042、BUG-045、BUG-046、ADR-0010、DR-ART-07

## 1. 上下文

v2.0.0 之前，「导出」只有一个 `ONNXExporter` 类：`export()` 返回路径字符串、
`verify()` 返回布尔值；没有格式注册表、没有统一的导出元数据、没有文档化的扩展点。
v1.1 修过该类的两个老问题（导出会原地修改调用者模型的设备与 train/eval 状态、
嵌套输出不支持，见 `docs/history/v1.1_plan.md` 阶段 3 的 3-4），但接口本身的形态没变。

P5 要解决的是**导出能力的组织方式**，不只是让 ONNX 能导出：

1. 导出应像其它组件一样可注册、可按名字构建（延续 ADR-0002 的 Registry 思路）；
2. 一次导出应留下可追溯的元数据（输入输出名/形状/动态轴/预处理规格/数值一致性），
   供推理端与部署端使用；
3. 新格式（TensorRT、OpenVINO 等）不应修改 `tools/export.py` 或核心类；
4. 返回类型要能承载这些信息——`str` / `bool` 不够用。

v2.0.0 是 major 版本，允许破坏性变更，因此 P5 直接改了 `export()` / `verify()` 的返回类型，
并用路径协议与真值协议降低迁移成本。

## 2. 决策

**建立 `BaseExporter` + `EXPORTERS` + `ExportResult` / `VerifyReport` 的导出体系；
v2.0.0 起 `export()` 返回 `ExportResult`、`verify()` 返回 `VerifyReport`；TensorRT 只做占位。**

1. **接口层** `dvisionix/export/base.py`：`BaseExporter` 抽象基类（子类实现 `export()`，
   可选实现 `verify()`）；`EXPORTERS` 注册表（复用 `Registry`）；
   `build_exporter(format, model, **kwargs)` 按注册名构建，未注册格式抛 `ConfigError`
   并列出全部已注册格式（[dvisionix/export/base.py:253](../../dvisionix/export/base.py#L253)）。
2. **`ExportResult`**：`path` / `format` / `input_names` / `input_shapes` / `output_names` /
   `opset` / `dynamic_axes` / `preprocess` / `parity_max_abs_diff` / `extra`；
   实现 `__str__` / `__fspath__`（旧「拿路径」用法仍可用）、`to_dict` / `from_dict` /
   `save` / `load`（JSON sidecar）。**`result == "path"` 不再成立**。
3. **`VerifyReport`**：`passed` / `max_abs_diff` / `outputs`；`__bool__` 返回 `passed`，
   既有 `if` / `assert` 语义不变；**`is True` / `== True` 不再成立**。缺 onnxruntime 时
   返回 `passed=False`（是未通过，不是跳过）。
4. **ONNX 实现**：`ONNXExporter` 注册名 `onnx`；支持 `trace`（默认，TorchScript）与
   `dynamo`（`torch.export`，需 onnxscript）双后端；`dynamic_batch` / `dynamic_size`
   用 `None` 哨兵区分「未指定」与「显式要求」；导出期间临时切 eval/device 并在 `finally`
   恢复；`metadata_props` 写入 `dvisionix_export` 与 `output_path_map`；
   `verify()` 用导出时的 dummy 输入做 ONNX Runtime 数值一致性校验。
5. **sidecar**：`tools/export.py` 导出后写 `<output>.json`（`ExportResult` 序列化），
   **先校验、后落盘**，保证 `parity_max_abs_diff` 已回填；`--verify` 未通过仍写文件
   但退出码 1。
6. **TensorRT 占位**：`TensorRTExporter` 可注册、可构建，`format == "tensorrt"`，
   `export()` 恒抛 `NotImplementedError`，避免调用方误以为已支持
   （[dvisionix/export/tensorrt.py:39](../../dvisionix/export/tensorrt.py#L39)）。
7. **训练侧接线**：v2.0.1 起 `training.export_best_onnx` 复用 `build_exporter("onnx", ...)`，
   训练结束额外写 `best.onnx.json`；失败只告警，不影响训练。
8. **边界**：只交付 ONNX 导出与一致性校验；TensorRT 引擎构建、量化/FP16、ONNX 运行时推理
   都不在范围内。

## 3. 备选方案与取舍

| 方案 | 优点 | 缺点 | 为什么没选 |
|---|---|---|---|
| A（采纳）`BaseExporter` + 注册表 + 结果对象 | 可注册/可扩展、元数据统一、sidecar 可追溯 | 引入返回类型破坏性变更；结果对象有学习成本 | — |
| B 保持单类 `ONNXExporter`、`export()` 返回 `str` | 完全兼容、实现简单 | 无格式扩展点、无统一元数据、无法承载 verify 详情 | 新格式只能改核心类，违背 Registry 思路 |
| C 直接用 `torch.onnx.export` + 外部脚本 | 零框架成本 | 无一致性校验、无 sidecar、无统一入口、重复实现 | 导出校验能力是本项目要补的短板 |
| D 返回 dataclass 但让 `__eq__` 兼容字符串 | 迁移更平滑 | 类型语义混乱、`==` 行为不可预期、维护两套协议 | major 版本允许 breaking，用显式 `str()` 更清晰 |
| E 同时支持多个运行时导出（TRT/TFLite…） | 一步到位 | 依赖面爆炸、验证成本高、无运行时环境 | P5 范围只做 ONNX + 扩展点 |

## 4. 后果

- **正面**：
  - 导出能力可注册、可扩展；新格式只加一个类 + 注册，不改 CLI 与核心。
  - `ExportResult` 统一记录输入输出/动态轴/预处理/数值一致性，sidecar 可被推理端与部署端复用。
  - 路径协议与真值协议让大多数既有用法（`str(result)`、`if report:`）平滑迁移。
  - 训练结束自动导出复用同一体系，训练产物与手工导出格式一致。
  - 校验失败会写文件 + 非零退出码，CI/脚本可依赖。
- **负面**（必须承认的边界）：
  - **dynamo 后端未切 eval**：`export(backend="dynamo")` 分支没有像 trace 分支那样包
    `_temporary_eval()`，训练态的 BN/Dropout 会被写进 ONNX（BUG-042），
    dynamo 产物的数值一致性可能因此失真——这是当前已知缺陷，不是设计意图。
  - **sidecar 的预处理元数据可能与训练实际不一致**：`preprocess` 的 `mean/std` 来自配置里
    未被消费的 `data.mean/std`，与训练实际使用的归一化可能不同（BUG-045）。
  - **verify 存在假通过/映射错位**：`verify(num_samples=0)` 会因零次比较而假通过；
    自定义 `output_names` 时 `output_path_map` 可能错位（BUG-046）。
  - **TensorRT 只是占位**：可构建但 `export()` 恒抛 `NotImplementedError`；没有引擎构建、
    校准、序列化或推理，也不是量化/FP16 导出。
  - **返回类型 breaking**：`result == "model.onnx"`、`verify() is True`、把返回值直接传给
    只接受 `str` 的第三方接口都会失效，需要显式 `str()` / `bool()`。
  - **dynamo 依赖未进 extras**：需要手动安装 `onnxscript`（extras 未声明，见 ADR-0010）；
    dynamo 不支持 `dynamic_axes`，显式要求动态维度会抛 `ValueError`。
  - **导出的是 forward 原始输出**：检测 decode/NMS 仍需推理端实现；`--verify` 只验证
    张量一致性，不代表模型效果。
- **风险**：
  - 外部脚本依赖 `export() == path` 的旧行为，升级到 v2.0.0 后静默出错（已在 CHANGELOG 写明）。
  - sidecar 被下游当作训练预处理的权威描述（BUG-045 时会误导）。
  - `output_path_map` 错位会让部署端把 ONNX 输出对错结构（BUG-046）。
  - 多任务/SimCLR 的导出未做端到端验证，可能被误认为已支持。

## 5. 验证与回滚

- 验证方式：
  - `tests/test_export/test_export_base.py`（结果序列化/路径协议/注册表/TensorRT 占位/
    metadata/verify 回填）、`test_export_cli.py`（CLI 端到端/`--verify`/`--trusted`）。
  - 既有 `test_onnx_export.py` / `test_onnx_contract.py` 原样通过（递归展平、状态恢复、
    dynamo 参数契约、ORT 数值验证）。
  - 真实 checkpoint 三任务导出 + ORT 一致性：max_abs_diff 需在文档给定容差内
    （具体数值属项目状态，链接 [docs/todo/status.md](../todo/status.md)）。
- 回滚条件与方式：
  - 返回类型回滚会破坏 v2 公开契约，需新 ADR + major 版本；不建议回滚，优先用
    `str()` / `bool()` 适配外部代码。
  - TensorRT 占位若被移除，需同时从 `EXPORTERS` 与文档删除，并说明替代路径；
    在真正实现之前保持 `NotImplementedError` 是刻意的「显式未实现」。
  - 若 verify 假通过修复改变 `VerifyReport` 语义（如 `num_samples` 下限），属行为变更，
    需同步契约与 CHANGELOG。

## 6. 关联

- 契约：[contracts/08-export.md](../contracts/08-export.md)（`BaseExporter`/`EXPORTERS`/
  `ExportResult`/`VerifyReport`/metadata/sidecar）。
- 领域规则：DR-ART-07（`best.onnx` + sidecar 产物、DDP 竞争写 BUG-010、sidecar 不一致
  BUG-045）。
- 指南：`docs/guides/13-export-deployment.md`（P3）。
- 素材：`docs/model_export.md`、`docs/history/design/v2_p5_contract.md`。
- 变更记录：[CHANGELOG.md](../../CHANGELOG.md) v2.0.0「升级提示」与 P5 段、
  v2.0.1「`export_best_onnx` 复用导出体系并写 sidecar」。
- 缺陷：BUG-042（dynamo 未切 eval）、BUG-045（sidecar 预处理不一致）、
  BUG-046（verify 假通过/映射错位）、BUG-010（DDP 下多 rank 并发写）。
- 后续：ADR-0010（打包/依赖/extras，含 onnxscript 未进 extras）。
