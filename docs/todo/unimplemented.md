# 未实现能力与已知限制（LIM）

> 状态: 生效（P2 建立；能力/限制变化时更新）
> 受众: user / maintainer
> 更新触发: 某项能力实现、移除或边界变化时；发布时与 `roadmap.md`/`CHANGELOG` 对齐；只追加 `LIM-xxx` 不复用
> 相关: [README.md](README.md)、[bugs.md](bugs.md)、[roadmap.md](roadmap.md)、`docs/guides/`（P3 用户面）、各 `docs/*.md` 的「已知限制」段

## 0. 使用说明

- **LIM ≠ BUG**：LIM 是「明确没做/只做了一半」的能力边界，**不是算错**；若未实现导致静默错误或崩溃，则同时挂 BUG（见「关联」列）。
- **写法**：现状（代码实际行为）→ 为什么/边界（范围取舍或依赖未满足）→ 临时绕过（用户现在能怎么做）→ 计划版本（`roadmap.md` 的 RM 条目）。
- **证据**：`file:line` 或「文档已声明」的旧文档行号；能力缺失类条目以「全库无实现 + 入口处证据」为准。
- **计划版本**：`v2.1` / `v2.2` / `v3` / `不做（ADR 决策）`；不作为承诺，最终以 `roadmap.md` 与发布记录为准。

## 1. 能力缺口清单

| ID | 现状 | 为何没做 / 边界 | 临时绕过 | 计划版本 | 关联证据 |
|---|---|---|---|---|---|
| LIM-001 | `DVXDataset` 未注册到 `DATASETS`，`build_dataset({"type": "dvx"})` 不可用 | 通过 `data.dataset: dvx` + `data.spec` 专用分支构建，属 P1/P2 接线取舍（见 `ADR-0004`；v2 唯一读取见 `ADR-0018`）；注册需先定义 spec 参数的构建契约 | 只用 `tools/train.py` 的 `dvx` 分支；编程式直接 `DVXDataset(spec_path, split=...)` | v2.1 | `dvisionix/data/dvx_dataset.py`（无 `@DATASETS.register`）；`C-DATA-11` |
| LIM-002 | 多任务分类无推理/导出：`build_predictor` 只认 classification/detection/segmentation | 路由模型输出 `{任务: logits}`，无统一「单 top-k」语义；P4/P5 范围只覆盖单任务；P2 的 infer 输出目录/阈值/schema 改造（`BUG-047`）未新增多任务路由 | 编程式 `model(images)` 拿 dict 自己处理；导出需自定义 wrapper | v2.2 | `dvisionix/inference/predictors.py:754-780`（`_PREDICTOR_TYPES`/`build_predictor`）；`docs/guides/10-task-classification-multitask.md`；`docs/guides/13-export-deployment.md` |
| LIM-003 | TensorRT 导出恒 `NotImplementedError` | `TensorRTExporter` 只是扩展点占位，P5 只交付 ONNX；引擎构建/校准/序列化未做；P2 批次未改 | 导出 ONNX 后自行用 TensorRT 工具链转换 | v2.2（实现或经 ADR 明确移除） | `dvisionix/export/tensorrt.py`；`docs/guides/13-export-deployment.md` |
| LIM-004 | ONNX/TensorRT **运行时推理**缺失：只有 PyTorch 前向 | P4 只做 PyTorch predictor；ORT Session 封装未实现；P2 批次未新增运行时 | `onnxruntime` 自行加载，decode/NMS 需自写 | v2.2 | `dvisionix/inference/predictors.py:321-450`（仅 PyTorch 前向）；`docs/guides/12-inference.md` |
| LIM-005 | 已实现（`BUG-043` fixed@b73e63f，随 v2.0.2 发布；`BUG-045` fixed@61fc886 统一归一化后 `PreprocessSpec` 与训练/导出/推理同源）：letterbox/padding 反变换可用——`PreprocessMeta` 记录 `pad_left`/`pad_top`，检测框/掩码反变换按 `(x-pad)/scale` 还原；`BoxSyncPad` 把实际 padding 偏移与 scale 写回 `sample["meta"]`；`PreprocessSpec.from_pipeline`/`from_task` 可从实际流水线提取 mean/std | 原限制（无 padding offset、sidecar 归一化来源不一致）已解除；剩余边界：不使用 `BoxSyncPad`/`PreprocessMeta` 的自定义预处理仍需自行填 meta；旧 checkpoint 无归一化记录，隔离推理需显式提供 `data.mean/std` 或 sidecar（`TD-046`） | 自定义预处理时手动构造 `PreprocessMeta(pad_left=..., pad_top=...)`；无 pad 时 offset=0（历史行为不变）；自定义归一化走 `data.mean/std` 或 `PreprocessSpec` | 已实现（`BUG-043` 随 v2.0.2 发布；归一化统一为 v2.1 批次未发版） | `dvisionix/inference/preprocess.py:386-480,568-614`；`dvisionix/data/transforms/geometric.py:214-295`；`tests/test_inference/test_letterbox_inverse.py`；`tests/test_export/test_sidecar_preprocess_consistency.py` |
| LIM-006 | v2 已无 `seg_mode`（v1 键随 ADR-0018 拒读）；`protocols.retrieval` 只做声明/校验/报告，检索任务/采样/评估未实现 | v2 把查询/图库/正例规则/评价分区纳入数据协议，但检索运行需 S1-R/扩展任务；不在 S1-D 实施，避免把协议存在误当检索能力 | 用分类/SimCLR 自写评估；检索协议仅用于数据契约验证 | S1-R（独立工作包） | `dvisionix/data/spec/v2/schema.py`（`protocols.retrieval`）；[ADR-0018](../decisions/0018-single-dvx-v2-switch.md)；`docs/guides/09-task-segmentation.md` |
| LIM-007 | 已实现（`BUG-014` fixed@971fa13，随 v2.0.2 发布）：`DVXDataset` 栅格化 void 使用 `semantics.ignore_index`（默认 255），分割指标 `update` 过滤该值并支持 `exclude_background` 排除 0 号背景类 | 原限制「`spec.ignore_index` 未消费、背景计入 mIoU」已解除；剩余边界：训练侧任务/损失的 `ignore_index` 默认 255，与 `semantics.ignore_index` 的一致性仍无构建期交叉校验，`ignore_index=-1` 在首个样本崩（`MaskToTensor` 拒负值）——**已登记 `BUG-059`（P1，open、暂缓修复，见 [bugs.md](bugs.md) §5）**；P2 `BUG-052` 只校验图片/JSON 尺寸，不校验 `ignore_index` 一致性 | 把 `spec.ignore_index` 与 loss/metric 的 `ignore_index` 配成同一值（避免 -1）；需要 Cityscapes 口径时显式 `exclude_background: true` | 已实现（随 v2.0.2 发布）；一致性缺口转 `BUG-059`（open，待排期） | `dvisionix/data/spec/v2/view.py`；`dvisionix/metrics/segmentation.py:62-140`；`dvisionix/data/spec/schema.py:479-483`；`dvisionix/data/transforms/labels.py:75-78`；`BUG-059` |
| LIM-008 | 已实现（`BUG-048` fixed@76215ed，随 v2.0.2 发布）：公开预设类别 id 重映射为连续 0-based（COCO=80、Cityscapes=19、ADE20K=150、VOC det=20、VOC seg=21 含背景），暴露 `id2label`/`label2id`；非法原生 id 报 `AnnotationError`；`check_dataset --preset*` 可审计。split/collate 自 v2.0.2 已修（`BUG-007`/`BUG-008`） | 原「类别 id 不连续/越界」限制已解除；剩余边界：COCO/VOC/Cityscapes/ADE20K 真实下载链路仍无联网 E2E（`TD-036`），CI 只做 tmp/monkeypatch 级验证；P2 批次未改变预设下载链路；长期支持或移除由 v3 决定 | 预设可用于最小训练/评估；完整训练仍推荐 DVX（`tools/init_dataset.py` 转换后训练） | v3（adapter 或移除决策；核心映射已实现并随 v2.0.2 发布） | `dvisionix/data/presets.py:248-295,626-806`；`tools/check_dataset.py:25,103-125`；`tests/test_data/test_preset_class_mapping.py` |
| LIM-009 | 检索 / re-ID 运行与评估未实现 | 无 embedding/检索评估/采样设计；v2 仅提供 Query/Gallery 协议声明与数据校验（`protocols.retrieval`），未接入任务/CLI（S1-R 规划）；旧 CodePlan 第六章 B 项已降级（历史快照见 archive） | 用分类/SimCLR + 自写 Recall@K；协议声明不产生检索结果 | S1-R / v3（仅在真实需求出现时立项） | `docs/guides/10-task-classification-multitask.md`；`C-DATA-06`；[ADR-0018](../decisions/0018-single-dvx-v2-switch.md) |
| LIM-010 | 多节点 DDP 未验证 | 只在单机多卡（`torchrun --nproc_per_node`）验证；多机网络/NCCL 拓扑未测；P1/P2 批次新增 DDP 语义（checkpoint v2/早停广播、`drop_last`、per-rank RNG、合成数据 rank0 写、`ema_last` rank0 写）只在 CPU gloo 2 rank 验证 + 2026-12-15 2 卡 NCCL 人工验证（检测训练 + 分类 EMA `save_final`，见 [status.md](status.md)） | 单机多卡；多机需自行验证环境变量与存储共享 | v3（工程门禁升级后） | `docs/domain/training-semantics.md`；`tests/test_training/test_ddp_cpu.py`；`TD-040` |
| LIM-011 | 切片 / 小目标训练推理缺失（无 tiling/sliding-window） | 真实工业小目标场景需要重叠切片、坐标拼接与跨片 NMS，未实现；P2 批次未涉及 tiling（`data.max_boxes`/det `stratify`/`image_size_check` 只影响合成框数、切分与数据校验，不改变小目标训练推理） | 先离线切图生成独立样本训练；推理按切片拼回 | v3（领域能力，RM-v3-01 相关） | 全库无 tiling 实现（grep 零命中）；`dvisionix/inference/predictors.py:419-450`（整图前向）；`tools/infer.py:414-438` |
| LIM-012 | ONNX 导出不含 decode/NMS | 导出的是 `forward` 原始预测张量（含多尺度 dict），后处理留给部署端；P2 `BUG-027` 统一 `semantic_logits` 概率语义但不改变「导出只含 forward」的边界 | 部署端实现 decode/NMS；或导出包装后的端到端模型（自定义） | v2.2 | `docs/guides/13-export-deployment.md`；`dvisionix/export/onnx_exporter.py:206-345`（导出 forward） |
| LIM-013 | 分割结果 JSON 未压缩（mask 嵌套 list，高分辨率文件巨大） | `Results.to_json` 直接写嵌套 list，未做 RLE/base64 编码；P2 `BUG-047` 仅新增 `schema_version=1` 与校验，未改编码 | 自行保存 `.npy` 或 PNG；大批量结果避免 JSON | v2.2 | `docs/guides/12-inference.md`；`dvisionix/inference/results.py:285-330`（`to_dict`/`to_json` 嵌套 list）；`TD-054` |
| LIM-014 | 多任务 margin 头静默失效（ArcFace/CosFace/…/PartialFC） | 路由前向不向 head 透传 `labels`，margin/采样无法施加；无报错；P2 批次未改多任务路由 | 多任务 head 只用 `cls_head`；margin 头用于单任务 | v3（检测+属性联合任务时一并设计） | `docs/guides/10-task-classification-multitask.md`；`dvisionix/models/classifiers/multi_task.py:127-146` |
| LIM-015 | 配置驱动仅 5 类训练任务；`multi_label`/`maskformer`/`linear_eval` 仅编程式/模板 | `schema.TASK_TYPES` 与 `tools/train.py::_TASK_MAPPING` 只登记 5 类；其余任务类存在但入口未接；P2 `BUG-041` 已为 `MultiLabelTask` 补专用指标默认值与配置校验，但仍未接入训练入口 | 写自定义训练脚本，编程式构建 Task + Trainer | v2.1 | `dvisionix/config/schema.py:109-116`；`tools/train.py:48-58`（`_TASK_MAPPING`）；`docs/guides/07-custom-tasks.md` |
| LIM-016 | `synthetic` 数据源不支持多任务分类 | 合成数据没有 `task` 字段，`build_synthetic_dataset` 对多任务直接抛错 | 用 DVX 多任务规格（`configs/examples/dvx_multi_task.yaml`） | v2.1 | `docs/guides/10-task-classification-multitask.md`；`tools/train.py:277-282,424-452` |
| LIM-017 | 批量推理 / 吞吐基准缺失：`predict_many()` 逐图执行，`tools/benchmark.py` 无推理场景 | P4 范围只做单图正确性；批处理需处理变尺寸与动态 batch；P2 `BUG-047` 只改 infer 输出目录/阈值/schema，仍逐图前向；benchmark 场景仍仅 ema/pq/map/matcher/assigner/dataloader/import | 多进程/多线程外挂；按固定尺寸自行堆 batch | v2.2 | `dvisionix/inference/predictors.py:445-450`；`tools/infer.py:414-438`；`tools/benchmark.py:36-44,133,197,220,255,277,310,328`（无推理场景）；`docs/guides/12-inference.md` |
| LIM-018 | 量化 / FP16 导出缺失（无 INT8/FP16 图、无校准流程） | P5 只交付 float32 ONNX；量化需校准数据与精度验收方法；P2 批次未改 | ONNX Runtime 端自做离线量化 | v2.2 | `docs/guides/13-export-deployment.md` |
| LIM-019 | TTA（test-time augmentation）缺失 | 推理链路无 TTA 开关/融合逻辑；翻转/多尺度 TTA 会影响延迟与指标口径；P2 `BUG-047` 重写 infer CLI 后仍为单次前向 | 推理侧自行多次调用 + 后处理融合 | v3（领域评估方法学） | `tools/infer.py:414-438`（单次前向）；`dvisionix/inference/predictors.py:419-450` |
| LIM-020 | ONNX dynamo 后端依赖未声明（`onnxscript` 不在 extras） | `export`/`full` extras 只有 onnx/onnxruntime；dynamo 路径运行时才 `ImportError` 提示；`tests/test_export/test_dynamo_eval.py:21-23` 整文件 `importorskip`，CPU CI 无 `onnxscript` 时整文件跳过且未在跳过基线登记（**2026-12-15 关联 `BUG-081` open、暂缓修复**） | 手动 `pip install onnxscript`；或改用 trace 后端 | v2.1 | `dvisionix/export/onnx_exporter.py:250-263`；`pyproject.toml:56,82-85`（`TD-032`）；`BUG-081` |

## 2. 维护规则

1. **新增限制**：能力未实现或边界收窄时，在对应 PR 追加 `LIM-xxx`，并在 `CHANGELOG.md`「尚未接线 / 已知边界」段登记（若有用户可见影响）。
2. **移除限制**：能力实现后把条目移入 `bugs.md`/`roadmap.md` 的完成记录，或在本文保留一行「已实现（版本）」；**ID 不复用**。
3. **与旧文档的关系**：P3 的 `docs/guides/12-inference.md`、`13-export-deployment.md`、`15-troubleshooting.md` 应引用本文件，而不是各自维护「已知限制」副本（避免 TD-030 类漂移）。
4. **优先级**：本文件不排优先级；排期以 `roadmap.md` 为准。
5. **2026-12-15 新问题批次**：`BUG-056`…`BUG-082`（27 条，open、暂缓修复、待排期）已登记于 [bugs.md](bugs.md) §5；其中与能力边界相关的 `BUG-059`（seg `ignore_index` 一致性/-1）、`BUG-081`（dynamo 用例整文件跳过/`onnxscript` 声明）等已在对应 LIM 的「剩余边界」交叉引用，**本文不重复建账**；新增条目只追加 `LIM-xxx`、不改旧 ID。
