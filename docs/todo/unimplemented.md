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
| LIM-001 | `DVXDataset` 未注册到 `DATASETS`，`build_dataset({"type": "dvx"})` 不可用 | 通过 `data.dataset: dvx` + `data.spec` 专用分支构建，属 P1/P2 接线取舍（见 `ADR-0004`）；注册需先定义 spec 参数的构建契约 | 只用 `tools/train.py` 的 `dvx` 分支；编程式直接 `DVXDataset(spec_path, split=...)` | v2.1 | `dvisionix/data/dvx_dataset.py`（无 `@DATASETS.register`）；`CHANGELOG.md:311-312` |
| LIM-002 | 多任务分类无推理/导出：`build_predictor` 只认 classification/detection/segmentation | 路由模型输出 `{任务: logits}`，无统一「单 top-k」语义；P4/P5 范围只覆盖单任务 | 编程式 `model(images)` 拿 dict 自己处理；导出需自定义 wrapper | v2.2 | `dvisionix/inference/predictors.py:492-495,516-518`（`_PREDICTOR_TYPES`）；`docs/multi_task.md:46`；`docs/model_export.md:548` |
| LIM-003 | TensorRT 导出恒 `NotImplementedError` | `TensorRTExporter` 只是扩展点占位，P5 只交付 ONNX；引擎构建/校准/序列化未做 | 导出 ONNX 后自行用 TensorRT 工具链转换 | v2.2（实现或经 ADR 明确移除） | `dvisionix/export/tensorrt.py`；`docs/model_export.md:529` |
| LIM-004 | ONNX/TensorRT **运行时推理**缺失：只有 PyTorch 前向 | P4 只做 PyTorch predictor；ORT Session 封装未实现 | `onnxruntime` 自行加载，decode/NMS 需自写 | v2.2 | `dvisionix/inference/predictors.py`（仅 torch 前向）；`docs/inference.md:443-445` |
| LIM-005 | 已实现（`BUG-043` fixed@b73e63f）：letterbox/padding 反变换可用——`PreprocessMeta` 记录 `pad_left`/`pad_top`，检测框/掩码反变换按 `(x-pad)/scale` 还原；`BoxSyncPad` 把实际 padding 偏移与 scale 写回 `sample["meta"]` | P4 只记录 `original_size/processed_size/scale`；P1 批次补齐 padding offset 后该限制解除。剩余边界：不使用 `BoxSyncPad`/`PreprocessMeta` 的自定义预处理仍需自行填 meta 才能反变换 | 自定义预处理时手动构造 `PreprocessMeta(pad_left=..., pad_top=...)`；无 pad 时 offset=0（历史行为不变） | 已实现（待发布 v2.1/v2.2 批次） | `dvisionix/inference/preprocess.py:468-510`；`dvisionix/data/transforms/geometric.py:214-295`；`tests/test_inference/test_letterbox_inverse.py` |
| LIM-006 | `seg_mode: query` 仅 schema 保留值，数据层只实现 `semantic` | 为向前兼容接受该枚举；query 模式需要 query 标注与采样契约，未定义 | 用 `seg_mode: semantic`；实例/query 评估走 MaskFormer full 模式 | v2.1 评估口径批次 | `dvisionix/data/spec/schema.py:96,193`（枚举保留，默认 semantic）；`docs/dataset_spec.md:776-778` |
| LIM-007 | 已实现（`BUG-014` fixed@971fa13）：`DVXDataset` 栅格化 void 使用 `spec.ignore_index`（默认 255），分割指标 `update` 过滤该值并支持 `exclude_background` 排除 0 号背景类 | 原限制「`spec.ignore_index` 未消费、背景计入 mIoU」已解除；剩余边界：训练侧任务/损失的 `ignore_index` 默认 255，与 `spec.ignore_index` 的一致性仍需人工保证（构建期无交叉校验） | 把 `spec.ignore_index` 与 loss/metric 的 `ignore_index` 配成同一值；需要 Cityscapes 口径时显式 `exclude_background: true` | 已实现（待发布 v2.1 批次） | `dvisionix/data/dvx_dataset.py:185-192,271-296`；`dvisionix/metrics/segmentation.py:60-125`；`dvisionix/data/spec/schema.py:235` |
| LIM-008 | 已实现（`BUG-048` fixed@76215ed）：公开预设类别 id 重映射为连续 0-based（COCO=80、Cityscapes=19、ADE20K=150、VOC det=20、VOC seg=21 含背景），暴露 `id2label`/`label2id`；非法原生 id 报 `AnnotationError`；`check_dataset --preset*` 可审计。split/collate 自 v2.0.2 已修（`BUG-007`/`BUG-008`） | 原「类别 id 不连续/越界」限制已解除；剩余边界：COCO/VOC/Cityscapes/ADE20K 真实下载链路仍无联网 E2E（`TD-036`），CI 只做 tmp/monkeypatch 级验证；长期支持或移除由 v3 决定 | 预设可用于最小训练/评估；完整训练仍推荐 DVX（`tools/init_dataset.py` 转换后训练） | v3（adapter 或移除决策；核心映射已实现） | `dvisionix/data/presets.py:248-295,626-806`；`tools/check_dataset.py:25,103-125`；`tests/test_data/test_preset_class_mapping.py` |
| LIM-009 | 检索 / re-ID 未实现 | 无 embedding/检索评估/采样设计；旧 CodePlan 第六章 B 项已降级（历史快照见 archive；见 roadmap） | 用分类/SimCLR + 自写 Recall@K | v3（仅在真实需求出现时立项） | `docs/guides/10-task-classification-multitask.md` |
| LIM-010 | 多节点 DDP 未验证 | 只在单机多卡（`torchrun --nproc_per_node`）验证；多机网络/NCCL 拓扑未测；P1 批次新增 DDP 语义（checkpoint v2/早停广播）也只在 CPU gloo 2 rank 验证（`TD-040`） | 单机多卡；多机需自行验证环境变量与存储共享 | v3（工程门禁升级后） | `docs/domain/training-semantics.md`（rank0/分布式语义）；`CHANGELOG.md:316`；`tests/test_training/test_ddp_cpu.py` |
| LIM-011 | 切片 / 小目标训练推理缺失（无 tiling/sliding-window） | 真实工业小目标场景需要重叠切片、坐标拼接与跨片 NMS，未实现 | 先离线切图生成独立样本训练；推理按切片拼回 | v3（领域能力，RM-v3-01 相关） | 全库无 tiling 实现（grep 零命中）；`dvisionix/inference/predictors.py` 只有整图前向 |
| LIM-012 | ONNX 导出不含 decode/NMS | 导出的是 `forward` 原始预测张量（含多尺度 dict），后处理留给部署端 | 部署端实现 decode/NMS；或导出包装后的端到端模型（自定义） | v2.2 | `docs/model_export.md:540`；`dvisionix/export/onnx_exporter.py`（导出 forward） |
| LIM-013 | 分割结果 JSON 未压缩（mask 嵌套 list，高分辨率文件巨大） | `Results.to_json` 直接写嵌套 list，未做 RLE/base64 编码 | 自行保存 `.npy` 或 PNG；大批量结果避免 JSON | v2.2 | `docs/inference.md:455-456`；`dvisionix/inference/results.py:248-265` |
| LIM-014 | 多任务 margin 头静默失效（ArcFace/CosFace/…/PartialFC） | 路由前向不向 head 透传 `labels`，margin/采样无法施加；无报错 | 多任务 head 只用 `cls_head`；margin 头用于单任务 | v3（检测+属性联合任务时一并设计） | `docs/multi_task.md:444-449`；`dvisionix/models/classifiers/multi_task.py:135` |
| LIM-015 | 配置驱动仅 5 类训练任务；`multi_label`/`maskformer`/`linear_eval` 仅编程式/模板 | `schema.TASK_TYPES` 与 `tools/train.py::_TASK_MAPPING` 只登记 5 类；其余任务类存在但入口未接 | 写自定义训练脚本，编程式构建 Task + Trainer | v2.1 | `dvisionix/config/schema.py:76-83`；`tools/train.py:44-51` |
| LIM-016 | `synthetic` 数据源不支持多任务分类 | 合成数据没有 `task` 字段，`build_synthetic_dataset` 对多任务直接抛错 | 用 DVX 多任务规格（`configs/examples/dvx_multi_task.yaml`） | v2.1 | `docs/multi_task.md:450-452`；`tools/train.py:137-140,180-192` |
| LIM-017 | 批量推理 / 吞吐基准缺失：`predict_many()` 逐图执行，`tools/benchmark.py` 无推理场景 | P4 范围只做单图正确性；批处理需处理变尺寸与动态 batch | 多进程/多线程外挂；按固定尺寸自行堆 batch | v2.2 | `dvisionix/inference/predictors.py:259-271`；`tools/benchmark.py:133,197,220`（场景仅 ema/pq/map/matcher/assigner/dataloader/import，无推理）；`docs/inference.md:441-442` |
| LIM-018 | 量化 / FP16 导出缺失（无 INT8/FP16 图、无校准流程） | P5 只交付 float32 ONNX；量化需校准数据与精度验收方法 | ONNX Runtime 端自做离线量化 | v2.2 | `docs/model_export.md:531-532` |
| LIM-019 | TTA（test-time augmentation）缺失 | 推理链路无 TTA 开关/融合逻辑；翻转/多尺度 TTA 会影响延迟与指标口径 | 推理侧自行多次调用 + 后处理融合 | v3（领域评估方法学） | `tools/infer.py:184-207`（单次前向）；`dvisionix/inference/predictors.py:233-263` |
| LIM-020 | ONNX dynamo 后端依赖未声明（`onnxscript` 不在 extras） | `export`/`full` extras 只有 onnx/onnxruntime；dynamo 路径运行时才 `ImportError` 提示 | 手动 `pip install onnxscript`；或改用 trace 后端 | v2.1 | `dvisionix/export/onnx_exporter.py:243-252`；`pyproject.toml:66-90`（TD-032） |

## 2. 维护规则

1. **新增限制**：能力未实现或边界收窄时，在对应 PR 追加 `LIM-xxx`，并在 `CHANGELOG.md`「尚未接线 / 已知边界」段登记（若有用户可见影响）。
2. **移除限制**：能力实现后把条目移入 `bugs.md`/`roadmap.md` 的完成记录，或在本文保留一行「已实现（版本）」；**ID 不复用**。
3. **与旧文档的关系**：P3 的 `docs/guides/12-inference.md`、`13-export-deployment.md`、`15-troubleshooting.md` 应引用本文件，而不是各自维护「已知限制」副本（避免 TD-030 类漂移）。
4. **优先级**：本文件不排优先级；排期以 `roadmap.md` 为准。
