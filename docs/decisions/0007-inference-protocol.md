# ADR-0007: 推理 PreprocessSpec / Results 协议

> 状态: 生效
> 受众: maintainer
> 更新触发: 修改预处理规格/元信息字段、`Results` 字段与序列化、Predictor 契约、几何反变换公式或 CLI 行为时（改 `dvisionix/inference/` 或 `tools/infer.py` 必须同步本 ADR 与 `contracts/07-inference.md`、`guides/12-inference.md`）
> 相关: [contracts/07-inference.md](../contracts/07-inference.md)、`docs/guides/12-inference.md`（P3）、BUG-043、BUG-044、BUG-047、DR-BOX-04

## 1. 上下文

v2.0.0 之前，「训练完 → 真正能用」之间缺一段主链：没有统一预处理描述、没有统一结果对象、
没有把检测框/分割掩码反变换回原图的约定。旧代码里，预处理、后处理、可视化各自临时实现，
推理时很容易出现「训练用一套 resize/normalize、推理用另一套」的静默漂移，
以及「框坐标停在处理分辨率上」的坐标错误。

P4 的目标（`docs/history/design/v2_p4_contract.md`）是补齐单任务推理链路，并把它固化成
可复用协议，而不是只写一个 demo 脚本。三个约束驱动方案选择：

1. 预处理**必须**复用训练/验证的同一套变换，不能另写实现；
2. 所有几何量必须**回到原图**，调用方不应再关心缩放；
3. 结果对象要能序列化、可视化，并覆盖分类/检测/分割三种任务。

## 2. 决策

**用 `PreprocessSpec` + `PreprocessMeta` + `Results` + 三个 Predictor 固化推理协议；
预处理器复用 Task 的验证期变换，几何量统一回原图。**

1. **`PreprocessSpec`**（不可变）：`task_type` / `image_size` / `mean` / `std` / `scale`，
   支持 `from_pipeline` / `to_dict` / `from_dict`；它描述「图像如何变成网络张量」，
   是导出 sidecar 与推理端复现预处理的载体。
2. **`PreprocessMeta`**：单次预处理的元信息 `original_size` / `processed_size` /
   `scale = (sh, sw)` / `image_path`（[dvisionix/inference/preprocess.py:454](../../dvisionix/inference/preprocess.py#L454)）；
   反变换所需信息全部在这里。
3. **`PreprocessPipeline`**：输入路径 / uint8 RGB ndarray / PIL，输出 `(1, 3, H, W)`
   float32 CPU 张量 + meta；`from_task()` 调用对应 Task 的
   `build_transforms(train=False, image_size=...)`，**不重写 resize / normalize**；
   同一输入重复调用结果确定，且不修改调用方数组。
4. **`Results` 统一字段**：`task_type` / `orig_size` / `image_path` / `probs` / `topk` /
   `boxes` / `scores` / `labels` / `mask` / `meta`；检测框为**原图坐标** xyxy、分割 `mask`
   为**原图尺寸** `(H, W) int64`；支持 `to_dict` / `to_json` / `save` / `load` / `visualize`
   （可视化返回 BGR 图像）。
5. **三个 Predictor**：`ClassificationPredictor`（softmax + top-k）、`DetectionPredictor`
   （复用 `model.decode()`，按 `meta.scale` 反变换并 clip）、`SegmentationPredictor`
   （先 argmax 再 nearest 插值回原图，可选 `return_probs`）；`BasePredictor` 负责设备解析、
   预处理、`eval()` + `no_grad()` 前向与训练状态 `finally` 恢复；`build_predictor` 按任务构建。
6. **几何反变换**：检测按轴除以 `scale`（`x_orig = x_processed / sw`）并裁剪到
   `[0, W-1] / [0, H-1]`；自定义 pipeline 若引入 padding，必须保证写回的 `meta.scale`
   与坐标约定一致。
7. **CLI `tools/infer.py`**：`--config/--checkpoint/--input/--output` 必填，
   支持 `--task-type/--device/--trusted/--save-json/--save-vis/--cfg-options`；
   逐图输出 `<stem>.json`；完整 Trainer checkpoint 需显式 `--trusted`（含非张量状态）。
8. **边界**：只做 PyTorch 前向、单图推理；不做 ONNX/TensorRT 运行时推理与批量吞吐优化；
   不支持多任务与 SimCLR。

## 3. 备选方案与取舍

| 方案 | 优点 | 缺点 | 为什么没选 |
|---|---|---|---|
| A（采纳）PreprocessSpec/Results + 复用 Task 变换 | 训练/推理同一套预处理；结果统一可序列化；几何回原图 | 协议层需要设计；letterbox 等复杂 pad 暂不能表达 | — |
| B 每个任务各自定义 dict 返回与 CLI 输出 | 实现快、贴近各任务 | 字段漂移、序列化/可视化各写一套、用户要学三套 | 重复实现是漂移的根源（与 ADR-0001 同构） |
| C 直接交付部署 SDK / ONNX 推理 | 面向生产、吞吐好 | P4 范围过大、依赖运行时、与 P5 导出职责重叠 | P4 只补齐 PyTorch 推理，运行时推理未实现 |
| D Predictor 内部重写 resize/normalize | 推理自包含 | 训练/推理两套实现必然漂移 | 强制 `from_task` 复用是刻意约束 |

## 4. 后果

- **正面**：
  - 训练/验证/推理共用同一套变换，消除「两套预处理」漂移。
  - `Results` 字段统一，JSON/可视化/后续导出 sidecar 可复用。
  - 检测框与分割掩码自动回到原图坐标/尺寸，调用方无需理解缩放。
  - `build_predictor` 与 `from_checkpoint` 兼容纯 state_dict、`model_state_dict`、DDP 与
    compile 前缀，降低推理接入成本。
- **负面**（必须承认的边界）：
  - **全链拉伸 resize、无 letterbox/padding**：预设检测/分割管线直接拉伸到正方形，
    `PreprocessMeta` 没有 padding offset，`BoxSyncPad` 也不写 meta，因此**padding 后的反变换
    无法表达**（BUG-043）；自定义 pipeline 若引入 padding，检测框会错位。
  - **单图推理、无批处理**：`predict_many()` 只是逐个调用 `predict()`，不同原图尺寸无法拼成
    一个张量；批量吞吐优化不在范围内。
  - **任务覆盖有限**：`build_predictor` 只支持 classification / detection / segmentation；
    MaskFormer full（实例/全景）没有 predictor，dict 输出走 `infer.py` 会崩溃（BUG-044）；
    多任务分类与 SimCLR 不支持。
  - **类别名来源单一**：`class_names` 需要调用方显式传给 predictor，不会从 checkpoint 或
    DVX spec 自动读取。
  - **颜色约定两套**：预处理 numpy 数组按 RGB 解释，`Results.visualize` 按 BGR 解释，
    路径输入由 OpenCV 转换；对调用方是容易踩的坑。
  - **CLI 输出按 stem 平铺**：不同子目录同名图片会互相覆盖（BUG-047 相关）。
- **风险**：
  - 自定义 pipeline 引入 padding/letterbox 时反变换错误，且不会报错。
  - `PreprocessSpec` 只是**记录值**：只改 spec 不改变实际变换（不传 pipeline 时仍按
    `task_type` 构建预设流水线），容易被误用。
  - 导出 sidecar 的 `preprocess` 与训练实际预处理可能不一致（见 ADR-0008 / BUG-045），
    推理端据此复现预处理时需谨慎。

## 5. 验证与回滚

- 验证方式：
  - `tests/test_inference/`（preprocess / results / predictors / CLI 四组用例）。
  - 真实图片三任务推理：检测框落在原图界内、分割 mask 为原图尺寸 `int64`。
  - 反例：不加 `--trusted` 加载完整 checkpoint 应抛 `CheckpointError` 并给出提示。
- 回滚条件与方式：
  - 推理是新增能力，回滚 = 不接入 `tools/infer.py` / `dvisionix.inference`，不影响训练；
    删除协议层属公开 API 变更，需新 ADR。
  - 若引入 letterbox 支持，必须新增 `PreprocessMeta` 字段（如 padding offset）并保持旧字段
    语义，属协议扩展而不是回滚。

## 6. 关联

- 契约：[contracts/07-inference.md](../contracts/07-inference.md)（Preprocess/Results/
  Predictor/CLI 的 API 与字段表）。
- 领域规则：DR-BOX-04（decode 输出像素 xyxy + `image_hw` 入参）、
  DR-BOX-01（数据层 boxes 语义）、DR-BOX-08（RGB 约定）。
- 指南：`docs/guides/12-inference.md`（P3）。
- 素材：`docs/inference.md`、`docs/history/design/v2_p4_contract.md`。
- 缺陷/限制：BUG-043（letterbox 反变换）、BUG-044（MaskFormer full 崩溃）、
  BUG-047（输出覆盖/阈值）；未实现项（ORT/TRT 运行时、多任务推理、批处理）
  记入 `docs/todo/unimplemented.md`。
- 变更记录：[CHANGELOG.md](../../CHANGELOG.md) v2.0.0 P4 段。
