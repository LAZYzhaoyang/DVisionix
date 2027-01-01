# 变更日志

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)。
完整的规划与缺陷清单见 [历史规划归档](docs/archive/legacy-codeplan.md)。

## [Unreleased]

> 下一版本开发中；本段在下一个版本发布前累积变更。

## [2.1.0] — 2027-01-01

> **版本说明**：本版本整合 S2 模型包 v1 与独立 Python ORT 运行端 `dvx-runtime`（五类代表任务：分类、检测、分割、多任务、检索；获批范围最终独立验收 task-71 PASS）。仅本地发布；未 push、未上传 PyPI/GitHub、未重建 wheel；**不表示 S2 完成、完整 AC-07 或可发布**；S3/S4 未启动。

### S2 模型包 v1 与独立 Python ORT 运行端（2026-12-31 起；五类实现/自测、修复闭环与 task-59 集成证据已交付；task-71 最终独立验收已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`）；已随 v2.1.0 本地发布，2027-01-01，annotated tag `v2.1.0`，未 push、未上传 PyPI/GitHub，对外发布另行授权）

> 对应 2026-12-31 负责人确认的仓外 `S2-CONTRACT-REVIEW.md` **v2**（模型包/结果 schema v1）；契约 [11-model-package-runtime.md](docs/contracts/11-model-package-runtime.md)、决策 [ADR-0021](docs/decisions/0021-model-package-runtime.md)、指南 [13-export-deployment.md](docs/guides/13-export-deployment.md) §7。**切片 1（分类/检索）已实现并交付执行者自测证据、补充审查 task-61 PASS（仅切片 1，不替代最终验收）；切片 2（检测/分割/多任务）实现与执行者自测已交付（运行端 351 passed（task-68 后；历史 task-55 330、task-66 343）；构包器 192 passed（task-67 后；历史 task-64 142）+ 主打包 7 passed，构包链测试用 stub verify），切片 2 提前独立审查 task-65 结论 NEEDS_CHANGES（1 项 P1 + 3 项 P3）→ P1/P3-1/P3-2 由 task-66/67/68 修复 → task-69 差异复审 PASS（仅 task-66/67 修复范围）、P3-3 由 task-70 修复；独立 PT 参考 task-63 已完成校验（校验 passed、11 边界用例 passed；旧 PT 一处 FP32 同分顺序差异按契约记录）；真实五类干净环境集成 task-59 已完成并留证（最终 wheel `05f12035…3692`、7 个真实包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14、性能仅观测；未验证项见报告）；task-60 与 task-70 文档/清单/门禁收尾完成（执行者）；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告）。** 不表示 S2 完成、完整 AC-07 或发布；旧导出/sidecar/Results/infer/检索/训练/数据/授权语义不变。

- **独立发行物 `dvx-runtime`（切片 1；切片 2 补齐检测/分割/多任务解码模块 `_yolo.py`/`_semantic.py`/`_multi_task.py`；task-66 修复符号输出维接受）**：新增 `runtime/python/`（`dvx_runtime`，独立 `pyproject.toml`/版本/测试/锁，不进入 `dvisionix*` 命名空间，不改主包依赖/默认安装/wheel/sdist/发布流程）；运行端只用标准库、NumPy、`opencv-python-headless==5.0.0.93`、`onnxruntime` CPU 及声明传递依赖；提供 `load/describe/run/predict/close` 与 `python -m dvx_runtime describe|verify|predict`；结果 `dvx_prediction`/`dvx_verification` schema v1；错误统一 `DVXRuntimeError`（阶段/入口/字段/样本/期望/实际/可行修正）；`runtime/python/locks/linux-x86_64-cp311.txt` 带 SHA-256 并以 `--require-hashes` 验证。不导入 torch/torchvision/dvisionix/onnx/Pillow；不安装两个 OpenCV 发行物。切片 2 修复 `_package.py` 缺失 `is_finite_number` 导入（原 detection 阈值校验抛 `NameError`）；`__main__.py` 未改。**task-66**：`load` 按路线允许集接受图输出符号维（`retrieval (1)`、`segmentation (1,2,3)`、`detection (2,3)`、`classification`/`multi_task_classification ()`；具体整数维必须等于 manifest 常量；未知/`None`/fp16/rank/名称/重复名 fail-closed），`run` 逐批核对保留；`_session.py` sha256 `d55dc2bc…00c2`；运行端 330→343 passed（+13）。
- **只读模型包 v1（切片 1：分类/检索；切片 2 起五类）**：`manifest.json` + `checksums.json` + `graphs/model.onnx` + `resources/classes.json`（前四类：分类单表；检测/分割单表；多任务 `heads` 有序头表；检索无资源）+ `verification/`（合成非方图黄金输入、PT 预处理张量、逐名 raw、expected）；严格 JSON、路径安全/链接拒绝、文件闭集与摘要、依赖声明、provenance 与检索三项身份等式；包只读、可移位、不解压/不联网/不执行包内代码。模型包 v1 与结果 schema v1 独立于模型/算法/库版本。
- **构包器（切片 1；切片 2 起五类路线全部放行；task-67 阈值结构化）**：新增 `tools/build_model_package.py` + `tools/_s2_package/`（私有适配器，不进 wheel/sdist）：`--config/--checkpoint/--output/--classes/--trusted`；前四类 `--classes` 必填、检索禁传；五类路线签名校验（切片 1 仅放行分类/检索，切片 2 起检测 `yolo`/分割 `segmentation_model`/多任务 `multi_task_classifier` 均放行，仍拒绝非代表变体）；显式 `input_names=["image"]`、opset 17、trace、动态 batch、raw forward、检索 `export.entry: embed`；默认纯权重 `weights_only=True`，完整 Trainer checkpoint 仅 `--trusted`；以唯一环境变量 `DVX_RUNTIME_PYTHON` 绑定受控干净解释器执行 `python -I -B -m dvx_runtime verify`（缺失/不干净即拒绝，不跳过；`_run_runtime_verify` 对 `None`/不完整结果 fail-closed）；修复检测 `task.*` 配置读取（主库 `Config` 非 Mapping，配置优先于 Predictor 缺省）；`tests/test_packaging.py` 反向断言按 lead 裁决只解析 METADATA 头 `Requires-Dist`/`Provides-Dist`（PEP 503 规范化），保留全部 wheel/sdist 路径与文件强断言；staging → `renameat2(RENAME_NOREPLACE)` 发布、拒绝覆盖、失败不留可误用包；成功 stdout 恰一行 JSON（`verified=true`），失败 stdout 为空、诊断 stderr。**task-67**：检测 `score/iou_threshold` 巨大整数（`±10**400`）在 profiles route、writer manifest 与 CLI 均抛结构化 `BuildError`（CLI exit 1、stdout 空、无输出目录/staging、无 `OverflowError`/traceback），合法值语义不变；构包器 142→192 passed（+50）。相邻未修点：`writer.build_preprocess_block` 直接传入巨大 mean/std 仍原生 `OverflowError`（CLI 不可达，真实链由 `export_plan` 包装为结构化 `BuildError`）；`max_detections`/`topk_per_level`/`strides` 巨大整数维持既有正整数接受语义。
- **图外解码与五类路线（实现）**：分类 `softmax_topk`；检测 `yolo_ltrb_nms`；分割 `semantic_argmax_nearest`；多任务 `routed_softmax_topk`；检索 `embedding_identity`；稳定次键、阈值、并列、空结果与零框口径；切片 2 运行端（task-55）与构包器（task-64）已实现并交付执行者自测（其后由 task-71 最终独立验收覆盖）。不把 NMS/阈值/解码放进图，不改旧导出/sidecar/`Results`/CLI。
- **OpenCV 选型偏差（已接受）**：无显示环境下 GUI 版 `opencv-python` 的 GUI 调用进程级 abort；本机采用同版本 `opencv-python-headless==5.0.0.93`（`resize`/`cvtColor`/`imencode`/`imdecode` 像素逐字节一致），运行端只用无 GUI 接口；不安装两个 OpenCV 发行物，运行端拒绝其他 OpenCV 发行物（含同版本 GUI 版）。锁中 hash 为本机 wheel SHA-256（镜像来源与未取得官方发布摘要的记录见 `delivery-evidence/S2/clean-env/PROVENANCE.md`）。
- **许可与权重边界**：COIL-20 未发现专属许可/随包许可证；COCO8/COCO8-Seg 文档标 CC BY 4.0、ZIP 内为 GPLv3、YAML 含 AGPL-3.0；只作本地只读测试、不认定再分发权；第三方图像、原数据及训练/派生权重、checkpoint 不入仓库/wheel/模型包/发布物；本期五类仅用固定 seed（7）新生成初始化权重，不训练、不下载；`--trusted` 只表示反序列化信任，不授予分发权。
- **验证与证据（执行者自测 + 补充审查 + 审查修复闭环 + 独立 PT 参考 + task-59 集成证据；非最终验收）**：切片 1 运行端 **169 passed**、构包器 **82 passed**、主打包 **7 passed**、S1 定向回归 **55 passed**（task-61 独立复跑同值）；仓外分类/检索真实包经构包→移位→干净无 torch venv `describe`/`verify`/`predict`/`--output`/`--tasks` 与拒绝用例，`clean_check` `status=passed`；task-61 补充审查 **PASS**（4 项 P2 与 6 项 P3 关闭、2 条 P3 建议；仅切片 1）。切片 2 运行端 **351 passed**（task-68 后；历史 task-55 **330 passed in 40.79s**、task-66 343；0 skipped/xfail；夹具扩五类、15 个「合法格式但值不符」ID 负例，ruff/black 通过）；构包器 **192 passed**（task-67 后；历史 task-64 **142**）+ 主打包 **7 passed**（构包链测试用 **stub verify**；ruff/black 通过）；独立 PT 参考 task-63 校验 `rc=0`、11 边界用例 passed（旧 PT 一处 FP32 同分顺序差异按 `C-S2-04` 记录；未构包/未导入 `dvx_runtime`/ORT）；**task-65 提前审查 NEEDS_CHANGES**（1 P1：真实 segmentation 包符号输出维被 `load` 拒绝；3 P3：阈值巨大整数、YOLO 测试区分力、运行端门禁文档命令；无 P0/P2），**task-66/67/68 修复**（符号输出维；阈值结构化 `BuildError`；YOLO 测试 18 例，修正 T-68a 预期并新增 T-68b/T-68c；变异探针打掉 no-clip 与 `shared_prev_max_coord`，`offset_without_plus_one`/`max_coord_is_size` 为契约结构性等价、外部不可观测；未改 `src/**`），**task-69 差异复审 PASS（仅 task-66/67 修复范围，无新 P0/P1/P2）**，**task-59 五类干净环境证据完成**（最终 wheel `dvx_runtime-0.1.0-py3-none-any.whl` SHA-256 `05f120353e0ca08d9d678c765735d34208402643711c755cf3cb0edc21243692` / 81534 B；干净 venv 无 torch/torchvision/dvisionix/onnx/PIL；7 个真实包 `verified: true` 且移动前后 tree 不变；PT↔ORT 7/7（raw 最大差 0 / 2.98e-8 / 2.46e-7，结果最大差 3.81e-6）；golden `input.f32le` 逐字节 7/7；CLI 7/7；拒绝矩阵运行端 78/78、构包器 14/14；性能仅观测：冷启动 P50 263.6–320.3 ms、run B4 P50 2.28–7.77 ms、predict5 B4 P50 4.99–44.64 ms、吞吐 112.0–1001.4 图/s、冷峰值 RSS P50 101.9–134.8 MB；未验证项见报告）；task-60 与 task-70 刷新 `_inventory.md` 并复跑 `check_docs`（0 错误）、`check_layering`（0 违规）、`gen_docs_inventory --check`（通过）与文档检查器测试（task-70：`test_check_docs_ids.py` + `test_check_docs_stale_claims.py` **21 passed**）；`C-S2-01`…`C-S2-05` 纳入 `check_docs` ID 索引（稳定 ID 414，未知引用 0）；**task-65 P3-3 已由 task-70 修复**（运行端 pytest 命令改用带已安装 `dvx-runtime` 元数据的解释器；裸 conda Python 会抛 `DVXRuntimeError [environment]`；task-70 复跑 **351 passed**）。**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）；未运行全量 `tests/`/覆盖率/CI，未验证 Windows/C++/GPU/TensorRT/低精度/动态 H/W/性能门槛、真实第三方图 PT/ORT 重算与完整 AC-07**；证据见 `delivery-evidence/S2/`、`delivery-evidence/S2/docs/closeout/REPORT.md` 与 `delivery-evidence/S2/docs/final-sync/REPORT.md`。- **最终独立验收（task-71，2027-01-01，reviewer-6）— PASS（获批范围；0 P0/P1/P2）**：独立实跑运行端 **351 passed**（114.70s）、构包器 **192 passed**（240.61s，31 warnings）、主打包 **7 passed**（18.72s）、文档测试 **21 passed**（5.62s）、`check_docs` 0 错、`check_layering` 0 违规、`gen_docs_inventory --check` 通过、ruff/black 绿；干净 venv 与 7 个真实包、PT↔ORT 7/7、golden 7/7、CLI 36/36、拒绝矩阵 78/78 + 14/14 均独立复现；wheel sha `05f12035…3692` 与当前源码逐文件一致；快照 81 文件 0 不一致。**3 项 P3 由 lead 记录处置**：P3-1 接受（task-59 `builder.s2_package_tools_dir` 摘要含 `__pycache__/*.pyc`（`file_count=10`）；不修改旧 task-59 证据以保持哈希链与验收快照；当前工作树 S2 生成缓存已清理，`git status` 不变）；P3-2 接受（task-59 wheel METADATA 长描述冻结在 2026-12-31 22:04 构建时 README（330/142、task-65 进行中）；16 个源码文件与当前一致；发布/对外分发前若获授权再从最终 `runtime/python` 重建 wheel 并更新哈希/证据）；P3-3 由 task-72 时效更新关闭。报告 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`；未验证项见报告；**已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub）；对外发布另行授权；不表示完整 AC-07、真实数据/工业效果、Windows/C++/GPU/TensorRT 或 S3/S4 完成**。

## [2.0.3] — 2026-12-29

> **版本说明**：本版本整合 S0 测试模型清理与默认配置切换、S1-M 模型规格/组合、S1-D 单一 DVX v2、S1-T 显式任务扩展、S1-R 图像检索 R1/R2，以及原 v2.1 候选批次中的 P2 18 条正确性修复。
> ⚠️ **含多项 breaking changes**：`dvisionix.models.toy` 及旧模型/头注册退出；DVX 只接受 `version: 2` 并拒读旧 v1（无兼容层）；DDP `drop_last`/RNG、EMA、`one_cycle`、MaskFormer/Mask2Former 语义、全景 PQ/SQ、多标签指标、自定义归一化、infer/导出与配置校验等口径变化使 v2.0.2 及更早历史结果不可直接比较。升级前请先读对应 ADR 与本节各条。
> 范围：未包含 S2/C++/DAG/向量数据库/独立部署；真实数据 baseline、部分既有 open 缺陷与 v2.1 治理继续暂缓，详见 [status](docs/todo/status.md)（S2 自 2026-12-31 起实施，后随 v2.1.0 本地发布（2027-01-01；未 push、未上传 PyPI/GitHub），详见 [2.1.0] 段）。

### S1-R 图像检索 R2（identity_batch、batch-hard 度量/联合目标与训练 ignore，2026-12-29，随 v2.0.3 发布；R2 已独立 PASS）

> 对应 2026-12-29 负责人确认的仓外 `S1-R-CONTRACT-REVIEW.md` R2 范围；决策/回退见 [ADR-0020](docs/decisions/0020-s1r-retrieval.md)。R1 已通过 task-29 最终独立审查（PASS）；**R2 最终独立审查（task-29）PASS — S1-R（R1+R2 已批准范围）通过**（报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`）；仅 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04 获批范围，不表示完整 AC-07、C++/DAG/向量数据库/S2、GPU/DDP、训练内自动导出、真实数据效果或发布通过。R1 默认 supervised、评价/校准/索引/导出、Trainer/checkpoint/config_hash、DDP/AMP/resume、S1-T 外部授权与 DVX v2 格式未改。

- **`identity_batch` 训练采样**：`task.sampler: {type: identity_batch, identities_per_batch: P>=2, samples_per_identity: K>=2}`；每批 P 个不同身份各 K 个不同样本，不复制/不回退随机采样，至少 P 个身份有 K 样本否则数据/构造前 `ConfigError`。样本按稳定 `sample_id` 排序，用 `(seed, 绝对 epoch, 身份)` 局部 RNG 分 K 组；按剩余完整组最多选 P 个身份（同余量 seed+epoch 稳定轮换）；批数在构造期固定供调度器推导，不要求身份数整除 P；val/test 仍全量顺序保留末批，`training.batch_size` 仅控制 eval。`epoch_report(epoch)` 显式记录批数、批样本/身份、使用/未使用样本、不足 K 身份、部分余样、未用完整组与守恒；连续与受控中断后同配置恢复采用相同绝对 epoch 序列。
- **`task.objective`**：默认 `supervised` 保持 R1 CE；`metric` 在 L2 向量上做 batch-hard `d=1-cos`，`margin` 默认 0.2、有限且 `[0,2]`；`joint` 用 `CE + metric_weight * metric_loss`，`metric_weight` 默认 1.0、有限且 >0；仅对应 objective 接受相应字段，未知/不适用/非法值前置 `ConfigError`。`metric` 可无 head 训练/复评/提取/导出（有 head 也不调用）；`supervised`/`joint` 需 head/num_classes；`metric`/`joint` 每锚点取最远合法正例/最近合法负例，距离并列按稳定 `sample_id`；`valid_anchors`/`active_anchors`/`missing_positive`/`missing_negative` 分记；整批无有效锚点在反向前 `ExtensionError`，合法但 margin 已满足的 0 损失不拒绝。
- **联合单次前向与训练 ignore**：`joint` 一次 `embed` 得到向量后在同一 embedding 上调 head 一次（私有 `_head_logits`，不改公开模型 API），不二次编码；无有效锚点不静默降级 CE。训练仅当 `protocols.retrieval.pair_relations=true` 且两端均在 train 时从候选排除显式 `ignore_pair`；正负仍由身份定义，`positive_pair`/`negative_pair` 不改训练标签；R1 evaluation/校准/索引/导出与字段口径不变。
- **验证与证据**：新增 R2/R1 配置正反例、采样器/批数/尾项/守恒/确定性、手算 active/zero/ignore/并列/无有效锚点、metric headless、joint 单次编码/head、ignore 开关、save-resume、同 checkpoint 的 R1 风格评价等价与 export/metric 配置等测试；`delivery-evidence/S1/R/r2/` 含 COIL-20 32/16/32 P4/K2 的 metric（headless）/joint 真实训练、有限非零梯度/真实更新、单次前向计数、采样/尾项/恢复、评价/索引/导出证据。**最终独立复核（task-29）**：独立全量 **2376 passed / 1 skipped / 0 failed**（收集 **2377**，覆盖率 **90.78%**，540.67s）、R2 聚焦 **136 passed**；1 skipped 为 torchrun-only `tests/test_training/test_ddp_smoke.py:31`；执行者 task-33 记录同为 2376/1、2377、90.78%（540.86s），两者分列见 [status](docs/todo/status.md) §3.6/§5。

### S1-R 图像检索 R1（内置受信任务、精确检索、三套指标与向量 ONNX，2026-12-29，随 v2.0.3 发布；R1 已独立 PASS）

> 对应 2026-12-29 负责人确认的仓外 `S1-R-CONTRACT-REVIEW.md`（R1 范围）；决策/回退见 [ADR-0020](docs/decisions/0020-s1r-retrieval.md)。R1 已通过 task-29 最终独立审查（PASS；证据包 `delivery-evidence/S1/R/review/S1-R-r1-final-review.md`）；R2 另见上节（S1-R R1+R2 最终范围/边界见上节与 task-29 R2 最终报告）。C++/DAG/向量数据库/S2 部署未实现；本 R1 节为 R1 时点记录，不表示完整 S1-R、完整 AC-07、真实数据效果或发布通过。旧五项 `TASK_TYPES`/`_TASK_MAPPING`、Trainer/checkpoint/旧 resume/hash/DDP/AMP、外部插件授权与旧 infer/export 路径保持不变。

- **内置受信 retrieval 任务**：`task_type: retrieval` 由框架惰性工厂解析，外部 `register_task/load_plugins` 不能占用；不进入 `_TASKS`/`TASKS`，普通 import 不注册任务；复用 S1-T 装配/`Trainer` 但 `builtin=True`，不写/不读 `extensions.json`、不走插件来源。`Model.type: embedding_model`（`EmbeddingModel`）经 S1-M 严格规格组合 backbone/pooling/projection/normalize，`forward/embed` 只返回归一化向量、`forward_with_head` 才调用 head；构造期核验/注入 head 实际输入维度并以领域 `ConfigError(expected/actual/path)` 拒绝错配（不等到首个 matmul）。
- **配置与数据视图**：启用已批准键 `task.feature_space/similarity/recall_at/threshold/far/calibration_spec/calibration_split` 与仅 retrieval 登记的顶层 `export.entry: embed`（缺/非法/非 embed 早拒；非 retrieval 保持旧未知键告警/忽略）；task 段未知键/非法 objective 或 sampler 组合/无 head 的监督目标/非法 head 维度/DDP/AMP/多设备/训练内 `export_best_onnx` 在数据/模型/checkpoint 前拒绝。train 标签只从 train `(namespace,id)` 排序映射；val 独立派生 `all-val-leave-self-out/v1`（仅 val、剔自身、不回落 test）；test 只读 v2 固定 Query/Gallery 并保留 D 报告原样。
- **评价与校准**：单一候选 helper 真排除 self/ignore（`negative_pair` 保留可排名），D/派生摘要只对照不覆写；evaluator 输出检索 Recall@K/mAP、验证 ROC-AUC（并列 0.5）与独立校准阈值下的 TAR@FAR（阈值仅校准选、仅 test 应用）、跨视角 ReID CMC@K/mAP，报告遍历声明唯一全集并记录三套分母/不可计算原因；独立 v2 校准 spec/split 校验与主数据全部身份+媒体哈希不重叠，无校准/分母不足不写假 0/NaN。
- **公开精确检索 Pipeline**：新增 `dvisionix.retrieval.{extract_embeddings,compare_embeddings,build_index,query_index}` 与 `tools/retrieval.py extract|compare|index|query`；完整确定性 RGB/CHW 预处理（`PreprocessSpec.extra` 完整 descriptor+SHA-256 指纹）与实际完整 state_dict 权重（保守含头）/特征空间/维度/余弦-L2 规则绑定；索引保存有序 `sample_ids/vectors`、双指纹，加载自检且不导入插件/不加载权重；同维不同权重/预处理/特征空间/距离拒绝；阈值只是调用方未校准规则（`score>=threshold`）。
- **向量 ONNX**：仅受信内置 retrieval 的 `export.entry: embed` 计划可由 `tools/export.py` 执行；输入 `image`、唯一输出 `embedding`，不含 head/类别分数/阈值/索引；sidecar 保留原结构并在 `preprocess.extra`/`extra` 记录同源完整预处理、特征空间、权重 provenance；外部插件导出拒绝与旧 infer 不变；`--trusted` 语义不变；`--verify` 对 retrieval 使用 `rtol=1e-4, atol=1e-5`。
- **R1 范围限制**：训练内自动向量导出、向量数据库、C++/S2 与 GPU/DDP 检索不在 R1；权重/索引/校准标识是标准库哈希的可复现/兼容绑定，不提供签名或训练效果承诺；仓库未新增官方 retrieval 配置模板（保持旧 `TASK_TYPES` 官方配置对照），证据配置在 `delivery-evidence/S1/R/integration/config.yaml`。
- **验证与证据**：`delivery-evidence/S1/R/seam/`（task-26 基线/私有接缝/全量回归）、`metrics/`（task-27 纯指标手算/异常）、`integration/`（COIL 32/16/32 只读子集、独立合成校准、三套指标/分母、受控中断与同配置真实恢复、批次不变、四函数/CLI、索引不兼容拒绝、静态 B=1/动态 B≥2 向量 ONNX、真实预处理 PT/ORT 与 sidecar 驱动 ORT、trusted 审计）；R1 已通过 task-29 最终独立审查（PASS）；最终全量/覆盖率与门禁计数见 `docs/todo/status.md`。**随 v2.0.3 发布；不表示完整 AC、S1-R、真实数据效果或发布通过（S1-R R1+R2 最终边界见上节）。**

### S1-T 显式任务扩展、共享装配与全量复评（2026-12-29，随 v2.0.3 发布）

> 对应 2026-12-29 批准的仓外 `S1-CONTRACT-REVIEW.md` S1-T 公共方案；决策与回退见 [ADR-0019](docs/decisions/0019-s1t-explicit-task-extensions.md)。实现、测试与仓库外 AC-01 证据已交付；**S1-T / AC-01 已批准范围已通过 task-22 最终独立审查（r2，2026-12-29，证据包 `delivery-evidence/S1/T/review/S1-T-r2-task23-final-review.md`；r1 两项 P2 关闭）**；不表示完整 AC、S1-R、真实数据/工业效果或发布通过。内置训练路径、checkpoint schema v2/config_hash 与 `Trainer.validate` 保持不变。

- **显式扩展面**：新增 `dvisionix.extensions`（`load_plugins`、`register_task`、`TaskDescriptor`、`TaskActions`、`ClassPolicy`、`BatchPolicy`、`SamplingPolicy`、`Evaluator`、`EvaluationProtocol`、`EvaluationReport`、`PluginSource`）与 `dvisionix.assembly`（`train_from_config`、`evaluate_from_config`）；不在根包重导出。只有显式 `--plugin`/Python 参数授权；配置、数据、checkpoint、`extensions.json` 不触发导入；内置名/重名不可覆盖，加载事务失败不残留框架注册（不回滚任意 Python 副作用，无沙箱）。
- **共享装配与策略**：`train_from_config` 路径校验任务配置（含扩展 `config_validator`）→动作→前置条件→来源→构建数据/模型/任务→唯一 `Trainer`；`ClassPolicy` 决定类别校验/注入（`pair_task` 无 `num_classes`），`BatchPolicy.count` 决定扩展样本计数，`SamplingPolicy` 在 DataLoader/调度器前装配；扩展单设备用绝对 epoch 调 `set_epoch`，内置单设备路径不新增调用；扩展 DDP 与不支持恢复组合在构建/状态读取前拒绝。
- **独立全量复评**：新增 `tools/evaluate.py` 与 `Trainer.evaluate(model, val_loader=None, *, protocol=None) -> EvaluationReport`；扩展只构建请求的评价 split，Evaluator `reset/update/finalize` 全量覆盖末批，报告带协议/覆盖；`Trainer.validate` 签名/字典返回不变。默认安全权重（`weights_only=True`）读取纯 state_dict；完整 Trainer checkpoint 必须显式 `--trusted`，否则 `CheckpointError`。batch size 改变不改变全量指标/覆盖/报告。内置任务也支持新 evaluate（`split=val`/DVX 显式 split）。
- **来源与恢复**：仅实际装入扩展任务的 train 写 `work_dir/extensions.json`（任务声明/插件入口来源/版本/文件指纹/范围说明）；内置运行不写、内置 resume 不要求。恢复先重新显式授权插件，再按所选 checkpoint 原运行目录比对 `extensions.json`；缺失/任务/来源/版本/指纹不匹配在读取训练状态前拒绝；不从目标 workdir 同名文件推断，不从 sidecar 导入插件；扩展 checkpoint 不可脱离配套记录便携恢复。来源只跟踪入口文件，不跟踪 helper/Python 副作用。
- **边界**：扩展任务仅单设备；`infer/export` 对扩展任务在模型构建/checkpoint 读取前拒绝，已声明 predict/export 也尚未提供通用执行（留待 S1-R/后续批次）；不新增 config hash/checkpoint schema 字段；扩展样例/数据不加入 `configs/**` 官方自动发现。
- **文档**：新增 [ADR-0019](docs/decisions/0019-s1t-explicit-task-extensions.md)；更新 `C-REG-08`、`C-TRAIN-17`、`C-TOOL-11`、配置契约、数据 D/T 交界、训练语义 `DR-TRAIN-15`、模块地图、指南（07-custom-tasks §10、05-training）、README/AGENTS、状态与生成清单；保留 S1-D 文书结论。
- **验证与证据**：S1-T 专属测试（授权/事务/拒绝、pair_task、D/T 交界、分层、内置 evaluate）、既有全量回归/静态门禁与仓库外 AC-01 harness（CLI/Python 连续与受控中断恢复的样本序列/优化步/调度器/权重/覆盖，batch size 5/7 全量复评一致）；证据位于 `delivery-evidence/S1/T/implementation/ac01/` 与 `docs/todo/status.md` §3.4。执行者全量 **2147 passed / 1 skipped**、收集 **2148**、覆盖率 **91.02%**（审查员未重跑 full/coverage）；task-21 历史 **2134 passed / 1 skipped**、覆盖率 **90.96%**、non-slow **2107/1/27**。独立审查靶向验证：S1-T 聚焦 **61 passed**、task-23 新增/追加 **20 passed**、内置工具/配置 **435 passed**、AC-01 harness **50/50 PASS** 与静态门禁；r1 两项 P2 均关闭。**随 v2.0.3 发布；S1-T / AC-01 已批准范围独立通过，不表示完整 AC、S1-R、真实数据/工业效果或发布通过。**

### S1-D 单一 DVX v2 读取、v1 退场与转换（2026-12-29，随 v2.0.3 发布）

> 对应 2026-12-28 确认的仓外 `S1-CONTRACT-REVIEW.md` S1-D（选择 A，不降级 LabelMe 检测/语义分割/多任务）与 lead 的阶段 B 切换授权；决策与回退见 [ADR-0018](docs/decisions/0018-single-dvx-v2-switch.md)。阶段 B 实现已完成；S1-D 获批 A 范围（AC-03 身份/划分/三路子集与 AC-08 例外）已独立通过（2026-12-29，证据包 `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md`）；随 v2.0.3 发布，不表示完整 AC-03/AC-08、S1-T/R、真实数据 baseline 或发布已批准。

- **唯一 `version: 2`（breaking）**：`load_spec`/`DVXDataset`/`train`（`data.dataset: dvx`）/`check_dataset`/`convert_dataset` 只接受 v2；v1 规格（`data_type`/`layout`/`parse`/`seg_mode`/`ignore_index`）、缺版本、混合旧键、未知键与严格重复键原地 `DatasetSpecError`（带 hint），**不双读、不降级、不迁移**。删除 v1 schema/reader 实现、`spec/scan.py`、`spec/split.py`、`scan_samples`/`build_splits`/`SplitResult`/`scan_labelme`/`scan_folder_per_class`；唯一实现在 `dvisionix/data/spec/v2/`。
- **保留公开表面**：`DVXDataset`、`load_spec`、`data.dataset: dvx`/`data.spec`、`ClassTable`、`parse_labelme_file`、`polygons_to_mask` 与非 DVX 接口保持不变；`DVXDatasetSpec` 保留为 `V2DatasetSpec` 别名；`SampleRef` 迁至 `dvisionix.data.spec.refs`。`refs` 投影 `image_size` 总为 `(H,W)`、`meta` 仅源原生（folder `class_name`；LabelMe 诊断）、`ann_path` 仅直接 LabelMe；`split_result` 改为 `PartitionManifest`（`generate_partition_manifest` 生成/校验，传入时校验来源/分区指纹、ID 完整唯一与隔离，不重算；旧对象/裸映射/下标列表抛 `SplitError`）。
- **v2 语义**：`data_type` 从 `semantics`/`tasks` 派生；`source.labelme.shape_types` 必填且与语义相容；folder 未归类/root-loose 图片继续忽略但计入 `counts`/`quality`/告警；`group_by=meta` 原生优先、attributes 回退、冲突告警且不写回；LabelMe 越界/负向/退化矩形严格拒绝（对 `project/data` 只读探测为 0），顶点不足 polygon 计入跳过；`source.labelme.*` 尺寸/伪标签/void/`imageData` 语义保留，尺寸不一致在 `warn` 下诊断汇总、`check_dataset` 计入 errors；来源级诊断不进入规范内容/source 指纹；转换 JSONL 无原生 meta。
- **切分与转换**：`splits.type` 仅 `group_ratio`/`source`/`manifest`；保留 `stratify`/`group_by`/`group_regex`/`dir_map` 与种子意图；按身份/组隔离，严格内容隔离可声明 `media_hash`；无法满足声明分区非空/隔离时明确 `SplitError`（不造假 val、不拆组、不隐式挪样本）；`manifest` 固定 `version/source_fingerprint/partition_fingerprint/seed/isolate/splits` 且冲突/旧格式/陈旧拒绝；`convert_v2_dataset` 与 `tools/convert_dataset.py --spec --out --mode reference|copy [--report]` 写独立输出、源只读、拒绝覆盖/写入源 root 或已有报告，三路逻辑指纹一致。
- **CLI/模板/配置**：`init_dataset` 只输出 v2（root 相对 spec 目录，stdout 相对当前目录；旧参数 `--data-type/--layout/--task-dir` 仅用于扫描/派生）；`check_dataset` 只体检 v2（报告改 `source_format`/`classes`/`quality`，无 `seg_mode`；保留 `--json/--split-preview/--pred-score-min/--group-audit/--preset*`）；`configs/datasets/*.example.yaml` 四模板与 `configs/examples/dvx_*.yaml` 注释/规格示例就地更新为 v2；`configs/AGENTS.md`、`tools/AGENTS.md`、`dvisionix/data/AGENTS.md` 同步；`layers.yaml` 未改、无新增例外。
- **测试**：旧 v1 测试按意图迁移为 v2 正反例或 v1 拒读负例，不删除适用覆盖、不新增无声 skip/xfail；新增 v2 spec 解析/来源/切分/manifest/refs/视图与四类确定性验收；`test_training/test_dvx_config_smoke.py` 增加分类/检测/语义分割/多任务四类真实 `tools.train.build_data` + Task transforms + DataLoader/collate + 首 batch + `check_task_data/model/batch_fields` + 前向/loss/反传（检测/分割使用仓库测试夹具模型）；`test_contracts.py` 的 DVX 夹具迁 v2；旧 559 节点意图映射与 v1 全入口拒读探针见阶段 B 证据。
- **文档**：新增 [ADR-0018](docs/decisions/0018-single-dvx-v2-switch.md)，更新数据契约 `C-DATA-06`–`C-DATA-15`、CLI 契约 `C-TOOL-05/06/10`、数据语义、架构数据流、用户指南（04/02/08/09/10/15）、配置/训练契约、README/AGENTS/docs 索引、TODO 与 `_inventory.md`（生成器重生成）。`project/data` 四套 v1 spec 未改写、未迁移；真实数据 baseline 仍不可宣称可信；`BUG-059`/`061`/`076`/`077`/`078` 未关闭。
- **验证与证据**：命令、完整计数、四类公开入口对照旧 v1 基线、COIL-20/COCO8 最小公开子集 direct/reference/copy、v1 全入口拒读、只读哈希（`project/data` 9496 文件与 3 归档）与旧测试节点映射见 `delivery-evidence/S1/D/cutover/phase_b/` 与阶段 B 报告（仓外）；阶段 A 基线在 `delivery-evidence/S1/D/cutover/task-12-phase-A-report.md`；独立审查证据见 `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md`。**随 v2.0.3 发布；S1-D 获批 A 范围已独立通过（r7）；完整慢速/覆盖率/GPU 验证、S1-T/R、完整 AC-03/AC-08 与真实数据 baseline 不在本批声明内。**

### S1-M 模型规格、受控组合与固定共享双塔（2026-12-28，随 v2.0.3 发布）

> 对应 2026-12-28 负责人批准的仓外 `S1-CONTRACT-REVIEW.md` **S1-M 公共方案**；本批实现与证据已通过 task-8 独立审查（2026-12-28 最终 PASS，仅 S1-M 获批范围；证据包相对标识 `delivery-evidence/S1/M/review/S1-M-r5-final-review.md`），不表示 S1-D/T/R、完整 AC、真实数据、训练核心或发布已批准。旧模型/旧装配器、默认与官方配置、checkpoint/导出语义保持不变。

- **试验性规格入口**：新增 `dvisionix.models.spec`（`TensorSpec`/`FeatureSpec`/`PortSpec`/`ModuleSpec`、`describe_module`、`check_connection`）；连接结果为 `compatible` / `adapter_required` / `incompatible` / `unverified`，未声明值不猜测，显式通配符与未知严格区分；旧属性精确映射，显式/旧属性冲突抛 `ConfigError` 并定位字段；组件可选 `module_spec()`/`derive_output_specs(inputs)`。
- **受控角色守卫**：`Registry(name, *, role=None)` 与 `register(..., role=None)` 可选角色；`controlled_build` 仅在 `chain_model`/`shared_tower_model` 与新组合构造路径核对向下构建与构造递归；旧 `Registry`/`build_model`/检测器装配/`BUG-060` 路径不启用，不新增注册表。
- **复用 `LAYERS` 的受控最小集合**：新增 `conv2d`/`linear`/`batch_norm2d`/`relu`/`gelu`/`flatten`、`identity`/`sequential`/`repeat`/`residual`/`parallel`/`select`/`add`/`concat`、`select_level`/`token_to_feature_map`/`global_avg_pool`/`linear_projection`/`l2_normalize`（类名 + snake_case 双键）。
- **固定顺序链/共享双塔**：新增 `chain_model`（`stages` 顺序连接、严格连接检查、唯一上游通道的显式注入与来源记录）与 `shared_tower_model`（`encoder/stages/inputs`，默认 `query/reference`，两输入共享同一编码器与共享层；不声明任务/预测/导出能力）；既有 `FPN`/`PANet` 仅增加可选 `module_spec`/`derive_output_specs` 钩子以覆盖骨干→颈→头，旧 forward/装配不变；不支持通用 DAG/命名图/拓扑排序/多实例表。
- **严格组合语义**：`repeat` 默认独立参数；`add` 前向拒绝广播；`concat(dim)` 检查来源/语义/顺序/步幅与非拼接轴；`token_to_feature_map` 必须显式 grid/prefix/order，不做 `sqrt(N)` 猜测；`select_level`/`select` 越界与缺键明确失败。
- **配置校验与分层**：`Config.validate_schema` 仅对新模型/新组合递归（未知键、缺 role/type/encoder/必填参数、非法 role、向上构建、配置环等抛 `ConfigError` 并带路径），旧模型/官方配置零告警行为不变；`layers.yaml` 先登记 `models.composer`（level 0）与 `models.spec`（level 3），无新增例外；新模块实际计入分层扫描。
- **可运行样例与隔离**：小型合成 YAML 样例放 `tests/fixtures/s1_m/`（`component_demo`/`chain_demo`/`shared_tower_demo`），由专属测试真实加载/校验/前向；因新模型无任务能力，不进入 `configs/**` 可训练自动发现范围，不改既有默认/官方配置。
- **文档与验收**：新增 [ADR-0017](docs/decisions/0017-s1m-model-spec-composition.md)、`C-MOD-23`、`C-REG-07`、`DR-MODEL-14`；同步契约/模型规则/模块地图/指南/状态/清单（清单由生成器重生成）。验证命令、测试映射与实测日志见仓外 `delivery-evidence/S1/M/implementation/` 与 [status.md](docs/todo/status.md)；独立审查已由 task-8 完成（2026-12-28 最终 PASS，仅 S1-M 获批范围；证据包相对标识 `delivery-evidence/S1/M/review/S1-M-r5-final-review.md`）。

### S0 准备：测试模型退出与默认配置切换（2026-12-28，随 v2.0.3 发布）

> 对应 2026-12-28 负责人批准的 S0 准备范围（S0-A 测试夹具隔离 + S0-B 生产 Toy 退出/默认配置切换）；
> S0 实现已通过独立验收（2026-12-28，证据包相对标识 `delivery-evidence/S0/review-BC/S0-BC-r3-final-review.md`），不表示 S1 或完整 AC 已交付。旧 DVX 当前支持、训练核心/语义与发布计划不变。

- **测试模型退出正式库**：删除 `dvisionix.models.toy` 包及 `MODELS` 6 个注册键
  （`SimpleCNN`/`simple_cnn`、`SimpleSegmentationModel`/`simple_segmentation`、`GridDetectionModel`/`grid_detection`）
  与 `HEADS` 2 个键（`DetHead`/`det_head`），并移除 `dvisionix.models` 对应公开导出/`__all__`；不提供旧注册、
  别名或旧 Toy 权重兼容层。测试所需模型改由 `tests/fixtures/isolated_models.py` 定义，使用独立测试键并在测试
  作用域注册/清理，不进入生产包。
- **六个默认/演示配置路径保持不变**：分类默认改为内置 `linear_classifier` + `mobilenetv3_backbone` + `cls_head`；
  检测默认改为内置 `yolo` + `sequential_backbone` + `panet` + `yolo_head` 并显式 `loss: yolo_detection`；
  分割默认改为 `segmentation_model` + `mit_backbone` + `segformer_head`。三族默认 `head` 不写死类别数，
  由 `model.num_classes` 注入；分类/检测/分割 demo 覆盖类别数为 4/3/3（分类 demo `width_mult=0.5`）。
  默认入口不新增 `timm` 或其他依赖门槛。
- **共享能力保留**：`GridAssigner`/`GridDetectionLoss`（`LOSSES["GridDetectionLoss"]`、`LOSSES["grid_detection"]`）、
  FCOS/`fcos_detection` 与裸 `DetectionTask(loss=None)` 默认 `GridDetectionLoss` 保留；YOLO/FCOS 等检测配置
  仍显式指定各自损失；非 Toy 模型、权重、训练、解码、标签与指标语义不变。
- **工具**：`tools/benchmark.py` EMA 场景改用内置小模型（CLI 参数/指标键不变）；`tools/export.py`/`tools/infer.py`
  的模型示例与注释同步；`tools/benchmark.py --scenario ema` 可运行（诊断值不与旧模型横向比较）。
- **验证口径**：离线 CPU 验证覆盖六个默认/demo 配置（`timm` 不可用条件）与单步训练；真实数据集默认配置训练、
  完整 GPU 性能矩阵不在本变更声明内；S0 独立验收结果见证据包 `delivery-evidence/S0/review-BC/S0-BC-r3-final-review.md`；
  文档/清单由 S0-C 同步。

### 正确性修复（P2，原 v2.1 批次，随 v2.0.3 发布）

> P2 18 条（`BUG-027`、`BUG-031`…`BUG-035`、`BUG-038`…`BUG-041`、`BUG-045`…`BUG-047`、
> `BUG-050`…`BUG-053`、`BUG-055`）已全部修复，提交 `4b9822a`…`8c2bad9`（共 19 个：18 条修复 +
> `8c2bad9` 收口 registry→errors 的 R2 例外）；**随 v2.0.3 发布**（原 v2.1 候选批次）。决策、允许的语义
> 变更与回滚方式见 [ADR-0015](docs/decisions/0015-v2.1-p2-correctness-fixes.md)，逐条触发条件/
> 证据/回归测试见 [docs/todo/bugs.md](docs/todo/bugs.md) §4。以下按领域分组说明用户可感知的修复
> 与影响面；⚠️ 标注的行为变更/breaking 项在文末汇总，升级前请先读。

**模型语义与训练**

- **`BUG-027`（MaskFormer/Mask2Former `semantic_logits` 语义不一致）**：两者统一改为**逐像素
  归一化概率图**（`sum_q softmax(P)[:C] * sigmoid(mask)`，值域 `[0,1]`、逐像素类别和为 1；
  `pred_masks` 仍为 logits），full 模式 `return_probs` 与 panoptic decode 共用同一公式。
  ⚠️ 行为变更/breaking：MaskFormer 两种模式的 semantic 输出数值改变、Mask2Former 由未归一化
  分数改为归一分（mask argmax 不变）、full 模式 `return_probs` 数值改变 → **历史 MaskFormer
  语义训练/结果不可比**；公开键名仍保留 `semantic_logits`，下游不得再 sigmoid/softmax（`TD-053`）。
- **`BUG-031`（DDP 合成数据并发写）**：合成数据 PNG/mask 改由 **rank0 原子写盘**（临时文件 +
  `os.replace`），非 rank0 通过 `.synthetic_ready_*`/`.synthetic_failed_*` 标记等待（默认超时
  600s，rank0 失败立即传播）；单进程改为原子覆盖，不再跳过已有文件。
- **`BUG-032`（DDP 采样器复制样本）**：DDP 下改为 `DistributedSampler(drop_last=True)` +
  `DataLoader(drop_last=True)`，非整除数据集每 epoch 丢弃 `N % world_size` 尾样本、不再 padding
  复制；验证指标基于保留子集并按实际覆盖样本数加权。⚠️ 行为变更/breaking：**多卡曲线不可比**；
  尾样本丢弃与 val 子集口径遗留见 `TD-051`。
- **`BUG-033`（resume RNG 不可复现）**：`seed` 非空时数据顺序与 worker 增广改由
  `(training.seed, 绝对 epoch, rank)` 派生（跨进程稳定），DDP shuffle seed 改用 `training.seed`；
  `rng_state` 增 `per_rank` 嵌套（checkpoint schema 仍 v2，旧扁平格式兼容读取）；
  `persistent_workers` 被禁用并告警；`seed: null` 仍不承诺逐位复现。⚠️ 行为变更/breaking：
  **旧 seeded 轨迹不再逐位复现**，历史 RNG 对比不可比；遗留见 `TD-043`。
- **`BUG-034`（EMA 按 micro-batch 更新）**：EMA 改为仅在真正执行 `optimizer.step()` 后更新
  （读取 `trainer.optimizer_stepped`），更新次数等于 optimizer step 数；
  `accumulate_grad_batches=1` 与旧实现数值一致。⚠️ 行为变更：`accum>1` 的 EMA 窗口改变
  （不再等效 `decay^accum`），**历史梯度累积 EMA 轨迹不可比**。
- **`BUG-035`（one_cycle / plateau / compile 降级语义）**：`one_cycle` 由 epoch 级改为
  **optimizer step 级**（rank0 step + 广播；`total_steps` 显式或 `epochs × steps_per_epoch`，
  `max_lr` 缺省取 optimizer 当前 lr）；`linear_warmup` 拒绝 plateau/one_cycle；plateau 缺
  monitor 由运行期报错改为构建期 `ConfigError`、monitor 键缺失时告警跳过；非 plateau 忽略继承的
  `monitor`；`torch.compile` 构造期/首步失败回退 eager，DDP 或累积窗口中途失败切 eager 并中止
  本次训练。⚠️ 行为变更/breaking：**历史 one_cycle/compile 曲线不可比**；`one_cycle` resume 需
  保持同 `num_epochs` 或显式 `total_steps`（`TD-044`/`TD-048`）。

**指标**

- **`BUG-038`（全景匹配边界与 SQ 口径）**：匹配改为严格 `IoU > 0.5`（边界 IoU=0.5 计 FP/FN），
  SQ 宏平均分母改为全部参与类、TP=0 类记 0（与 COCO panopticapi `pq_average` 对齐）。
  ⚠️ 行为变更/breaking：**历史全景 PQ/SQ/RQ 不可比**。
- **`BUG-039`（MaskAP 内存/耗时）**：逐检测改存紧致 bbox bool 掩码，`update` 阶段按 (图, 类别)
  缓存 IoU 矩阵并做 bbox 粗筛，`compute` 各阈值复用同一矩阵（`+1e-8` IoU 口径不变）；**指标
  数值与旧实现逐位一致**，本地基准约 72× 加速、常驻内存大幅下降（数字见
  [status.md](docs/todo/status.md) 与 `TD-045`）；内部 `detections/annotations` 不再存
  `"mask"`（消费私有属性者需迁移）。
- **`BUG-040`（torchmetrics `-1` 哨兵）**：torchmetrics 后端对负值/`-1`→`0.0`、
  `nan`/`inf`/缺失→`0.0`、`>1` 裁剪 `1.0`，记录 `last_sanitized` 并告警一次；空预测/空 GT
  返回 0 而非 `-1`；内置后端行为不变。⚠️ 行为变更：**历史 torchmetrics 指标/日志/best 判据
  不可比**（此前可能为负）。
- **`BUG-041`（多标签任务套单标签指标）**：新增多标签专用指标
  （`multi_label_accuracy`/`multi_label_precision`/`multi_label_recall`/`multi_label_f1`/
  `multi_label_map`）与 `multi_label_metrics` 预设；`MultiLabelTask` 未显式配置时默认使用多标签
  预设，验证日志新增 `val_ml_*`；配置内置单标签指标改为构建期 `ConfigError`（用户自定义指标
  放行）。⚠️ 行为变更/breaking：**历史多标签任务指标不可比**。

**导出与推理**

- **`BUG-045`（sidecar 与训练归一化不一致）**：`data.mean/std` 统一由 `resolve_normalization`
  解析，训练 transforms、导出 sidecar/`normalize` 与推理 pipeline 同源；未配置回退 ImageNet，
  非法值构建期 `ConfigError`；旧 checkpoint 不记录归一化，隔离加载时回退 ImageNet（需显式提供
  `data.mean/std`，`TD-046`）。⚠️ 行为变更/breaking：**自定义 `data.mean/std` 真正生效** →
  历史自定义归一化训练/导出结论不可比。
- **`BUG-046`（verify 假通过 / output_path_map 错位）**：`verify(num_samples<1)` 由假通过
  `passed=True` 改为 `ValueError`；自定义 `output_names` 时 `output_path_map` 键改为**最终输出
  名**，默认名输出行为不变。⚠️ 行为变更/breaking：下游按旧默认展平键读取 `output_path_map` 需
  迁移；0 样本校验不再返回通过。
- **`BUG-047`（infer 平铺覆盖 / 阈值 / schema）**：递归目录输出由平铺改为**镜像相对目录**
  `output/<相对目录>/<stem>.json`（同一相对 stem 冲突在写盘前报 `ConfigError`；单文件/单层
  目录保持旧布局）；阈值优先级为 CLI（新增 `--score-threshold`/`--iou-threshold`/
  `--mask-threshold`/`--max-detections`）> `cfg.task.*` > 预测器默认；Results JSON
  （`output/<stem>.json`）新增 `schema_version=1`，旧 JSON 兼容读取并告警、未知版本抛
  `InferenceError`。
  ⚠️ 行为变更/breaking：**依赖旧平铺输出路径的下游需迁移**；Results 消费方需按
  `schema_version` 适配（`TD-054`）。

**配置/数据/核心**

- **`BUG-050`（配置键未接线 / 误告警）**：`checkpoint.filename`/`save_every_n_epochs`/
  `max_epoch_checkpoints` 由告警忽略改为真正接线（默认行为不变）；`training.pretrained_backbone`
  兼容旧位置并提示迁移（`model.pretrained_backbone` 优先）；`data.max_boxes` 接入合成检测
  （官方检测合成配置由 1 框→1..3 框）；`data.return_meta` 由静默忽略改为构建期 `ConfigError`
  （编程 API 仍可用）。⚠️ 行为变更：历史合成检测数据分布变化；旧位置
  `training.pretrained_backbone` 会告警（`TD-047`/`TD-050`）。
- **`BUG-051`（陈旧 split / det 分层退化）**：`SplitResult` 新增 `fingerprint`（`sha256:<hex>`）
  与 `sample_count` 字段；数据集增删/改名/换序后旧切分由「仅查越界」变为加载期 `SplitError`
  （旧格式数量一致仅告警）；det `stratify: class` 由随机退化改为按「主类 + 框数分箱」分层。
  ⚠️ 行为变更：旧切分结果需重新生成或触发校验；det 分层结果与 `none` 不同。
- **`BUG-052`（图像/JSON 尺寸不一致）**：新增 `parse.labelme.image_size_check`（默认 `error`）：
  默认在扫描期拦截尺寸错标并报 `AnnotationError`（含声明/实际尺寸与修标 hint），`warn` 汇总
  告警并写 `meta.image_size_mismatch`，`ignore` 保持旧行为；`check_dataset` 即使 spec 写
  `ignore` 也强制审计尺寸、计入 errors 且存在即 exit 1。⚠️ 行为变更/breaking：**存量尺寸错标
  数据在默认配置下由可训练变为构建期报错**（需修标或显式 `warn`/`ignore`）。
- **`BUG-053`（异常族未用 / 裸异常）**：registry 未命中、重复注册、非法构建参数统一抛
  `RegistryError`（含可用名与拼写建议；构造参数错误不包装），导出/verify 运行期失败统一抛
  `ExportError`（兼 `RuntimeError`，`except RuntimeError` 仍兼容），均可 `except DVisionixError`
  捕获；[layers.yaml](docs/architecture/layers.yaml) 登记 registry→errors 的 R2 例外并恢复直接
  导入。⚠️ 行为变更：原先捕获裸 `KeyError`/`TypeError` 的调用方需改为 `RegistryError`；CLI 仍仅
  `check_dataset`/`init_dataset` 统一捕获（`TD-049`）。

**产物守卫**

- **`BUG-055`（`ema_last.pt` 无 rank0 守卫）**：DDP 下仅 rank0 写 `ema_last.pt`（非 rank0 记
  info 后跳过），改为临时文件 + `os.replace` 原子写（失败保留旧产物），`on_train_end` 末尾加一次
  barrier；单进程行为不变，DDP 产物键仍带 `module.` 前缀。⚠️ 行为变更：**多 rank 并发写竞争
  消除**，产物内容确定且可加载；非 rank0 会多一条跳过日志。

**⚠️ 行为变更 / breaking 汇总（升级前必读）**

- **模型语义**：MaskFormer/Mask2Former `semantic_logits` 统一为归一化概率图（`BUG-027`）→
  MaskFormer 两模式 semantic 数值变、Mask2Former 由未归一化分数改为归一分、full `return_probs`
  变，**历史 MaskFormer 语义训练不可比**；键名仍为 `semantic_logits`（`TD-053`）。
- **DDP 采样与可复现性**：`DistributedSampler(drop_last=True)`（`BUG-032`）→ 每 epoch 丢尾样本、
  验证只覆盖保留子集、多卡曲线不可比（`TD-051`）；RNG 改由 `(seed, epoch, rank)` 派生
  （`BUG-033`）→ 旧 seeded 轨迹不逐位复现、`persistent_workers` 降级告警（`TD-043`）。
- **训练工程**：EMA 改按 optimizer step（`BUG-034`）→ `accum>1` 窗口变；`one_cycle` 改 step 级
  （`BUG-035`）→ `total_steps`/`max_lr` 规则变、resume 约束变；plateau 缺 monitor 构建期
  `ConfigError`；compile 失败回退 eager（`TD-044`/`TD-048`）。
- **指标**：全景严格 `IoU > 0.5` + COCO SQ 宏平均口径（`BUG-038`）→ 历史 PQ/SQ/RQ 不可比；
  MaskAP 紧凑 bbox bool + IoU 缓存（`BUG-039`）→ 性能约 72×、数值不变（`TD-045`）；torchmetrics
  `-1`→`0.0`（`BUG-040`）；多标签专用指标 `val_ml_*` + 内置单标签指标改 `ConfigError`
  （`BUG-041`）。
- **数据/配置/核心**：自定义 `data.mean/std` 真正生效（`BUG-045`）→ 历史自定义归一化训练不可比；
  `verify(num_samples<1)` 改 `ValueError`、自定义输出名映射变化（`BUG-046`）；infer 输出镜像
  相对目录 + `schema_version=1` + 阈值优先级（`BUG-047`）；`data.return_meta` 改 `ConfigError`、
  `checkpoint.*` 真正接线、合成检测 1→1..3 框（`BUG-050`）；`SplitResult` 新字段/陈旧 split
  报错、det 分层生效（`BUG-051`）；labelme 尺寸校验默认 `error`（`BUG-052`）；registry/export
  异常族（`BUG-053`）。
- **产物守卫**：`ema_last.pt` 仅 rank0 写（`BUG-055`）。
- **S0 测试模型退出（随 v2.0.3 发布，2026-12-28）**：`simple_cnn`/`simple_segmentation`/`grid_detection` 模型键、
  `det_head` 头键与 `dvisionix.models.toy` 导入不再可用；使用这些测试模型的自定义配置/本地 checkpoint
  需迁移到内置模型（或测试夹具），不提供兼容期；默认/demo 配置的模型结构与类别数注入方式随之改变。

> **新排查问题与 v2.1 真实数据状态**：2026-12-15 新排查发现的问题已登记为 `BUG-056`…`BUG-082`
> （共 27 条：P1 8 / P2 19，含 LinearEval DDP、EMA 跨模式、YOLOv10 空 GT 等，状态 open、暂缓
> 修复，见 [docs/todo/bugs.md](docs/todo/bugs.md) §5）；v2.1 真实数据 baseline 仍未完成——
> 2026-12-15 真实数据只读审计确认默认 spec 未启用 `splits.group_by`/`parse.labelme.pred_score_min`/
> 分割 `exclude_background` → **仍不能宣称 baseline 可信**，治理配置与 `RM-v2.1-09` 暂缓
> （用户 2026-12-15 决定），详见 [docs/todo/real-data-audit.md](docs/todo/real-data-audit.md)。
> 本批行为变更使 v2.0.2 及更早的历史结果不可直接与 v2.0.3 比较，统一重跑见 `TD-052` 与 `RM-v2.1-09`。

## [2.0.2] — 2026-12-14

> **正确性收口版本**：不新增功能，集中修复 P0 10 条 + P1 27 条（共 37 条）正确性缺陷，
> 并补齐发布门禁。P0/P1 的决策与取舍见 [ADR-0012](docs/decisions/0012-v2.0.2-correctness-fixes.md)
> 与 [ADR-0013](docs/decisions/0013-v2.1-p1-correctness-fixes.md)（P1 原计划 v2.1，本版本提前纳入）；
> 逐条触发条件/证据/回归测试见 [docs/todo/bugs.md](docs/todo/bugs.md)；完整测试与门禁结果见
> [docs/todo/status.md](docs/todo/status.md) 与 CI。

### 正确性修复（P0）

> `BUG-001`…`BUG-010` 共 10 条 P0 已全部修复；决策与取舍见
> [ADR-0012](docs/decisions/0012-v2.0.2-correctness-fixes.md)，逐条触发条件/证据/回归测试见
> [docs/todo/bugs.md](docs/todo/bugs.md)。以下按 BUG 顺序说明用户可感知的修复与影响面。

- **`BUG-001`（DDP 验证崩溃）**：检测/MaskFormer 验证步的 `decode` 与训练步的
  `needs_batch` 改为从**未包装**模型读取；DDP / `torch.compile` 下不再 `AttributeError`
  或静默丢掉去噪需要的 batch（单卡行为不变）。
- **`BUG-002`（DDP 验证标量）**：DDP 验证标量 loss 由「rank0 本地分片」改为「按样本数
  加权的全局值」。⚠️ 行为变更/历史结果不可比：多卡 `val_loss` 及验证步标量口径改变，
  DDP 的 history/best/早停/plateau 随之改变，历史多卡曲线不可直接比较；单卡不变。
- **`BUG-003`（DDP scheduler）**：DDP 下 epoch 级 scheduler 改为仅 rank0 `step()` 后广播
  LR 与 scheduler 状态。⚠️ 行为变更/历史结果不可比：多卡 LR 曲线/plateau 计数语义统一，
  单卡不变。
- **`BUG-004`（EMA resume 设备）**：EMA 影子随模型设备重建、设备漂移时自愈，
  `ema_last.pt` 恒为 CPU float。⚠️ 行为变更（设备/产物设备）：GPU+resume 不再 device
  mismatch；单卡数值不变。
- **`BUG-005`（DINO 去噪）**：训练态去噪回归目标改为干净 GT、负样本分类目标改为背景类、
  主/DN 自注意力隔离。⚠️ 行为变更/历史结果不可比：DINO 训练轨迹改变，推理契约不变；
  train 态新增内部输出 `dn_ref_boxes`（加噪参考框，非回归目标）。
- **`BUG-006`（FCOS `scales`）**：`loss.scales` 语义由「面积」改为「**边长**」（配置数值
  不变，与 FCOS 官方 `scale_ranges` 对齐）。⚠️ 行为变更/历史结果不可比：层级分配、各层
  正样本数与 FCOS loss 改变，历史 FCOS 结果不可比。
- **`BUG-007`（预设数据泄漏）**：公开数据集预设的 `split`/`image_set` 默认改为 `None`，
  由新增 `train` 参数推导（`train=True/False` → train/val 不同子集）；`build_data` 对显式
  `data.split`/`data.image_set` 抛 `ConfigError`；扁平 ImageFolder 的验证侧改为明确报
  `FileNotFoundError`。⚠️ 行为变更（breaking）：配置里写 `data.split`/`data.image_set`
  的训练入口会直接报错；训练/验证不再取同一子集。
- **`BUG-008`（预设 collate 被遮蔽）**：`BaseDataset` 缺省 `collate_fn` 回退子类类级属性
  （并解包 `staticmethod`），预设检测/分割 DataLoader 首 batch 不再崩；显式参数仍最高优先。
- **`BUG-009`（分割背景类）**：分割 spec 强制 `classes[0] == "__background__"`
  （新增公开常量 `SEGMENTATION_BACKGROUND_CLASS`），`init_dataset --data-type segmentation`
  草稿固定补 0 号背景并去重。⚠️ 行为变更（breaking）：存量外部非法分割 spec 由静默语义错
  变为构建期报错并提示迁移；检测 spec 不受影响。
- **`BUG-010`（DDP 导出竞争）**：`training.export_best_onnx` 在 DDP 下仅 rank0 写
  `best.onnx` 与 `.json` sidecar，非 rank0 跳过；产物唯一、不再截断/损坏。

### 正确性修复（P1，本版本提前纳入）

> P1 27 条（`BUG-011`…`BUG-054` 中的 27 条；`BUG-019` 与 `BUG-015` 同根因、随同一提交修复）
> 已全部修复；原计划 v2.1 批次，本版本提前纳入。决策、允许的语义变更与回滚方式见
> [ADR-0013](docs/decisions/0013-v2.1-p1-correctness-fixes.md)，逐条触发条件/证据/回归测试见
> [docs/todo/bugs.md](docs/todo/bugs.md) §3。以下按领域分组说明用户可感知的修复与影响面；
> ⚠️ 标注的行为变更/breaking 项在文末汇总，升级前请先读。

**模型语义**

- **`BUG-011`（YOLOv9 PGI 辅助头 stride）**：辅助头改为按 `aux_stage_index` 对应骨干特征的
  **真实 stride** 监督（官方配置 aux 头 stride 与 `loss.aux_strides` 均为 8），装配期校验模型/
  损失 stride 一致、不一致抛 `ConfigError`。⚠️ 行为变更/历史结果不可比：PGI 辅助损失位置修正，
  历史辅助损失/收敛曲线不可比。
- **`BUG-015`（DETR 系 loss 归一化）**：DETR/DINO/YOLOv10/CenterNet/MaskFormer 损失改为
  「**逐图独立归一化后对 batch 取均值**」，loss 不再随 `batch_size` 线性放大、等效学习率口径
  固定。⚠️ 行为变更/历史结果不可比：单卡 `batch_size>1` 也受影响，历史 loss 曲线/best 判据
  不可比。
- **`BUG-019`（CenterNet focal）**：负样本 focal 权重改回 `(1-hm)^4`、归一化改为
  `sum/num_pos`；无正样本时 loss=0 但保持计算图连通（避免 DDP 未使用参数）。⚠️ 行为变更/
  历史结果不可比：历史 CenterNet 训练曲线不可比。
- **`BUG-016`（可变形注意力）**：多尺度可变形注意力对 `(level, point)` 做**联合 softmax**，
  权重在 `(L*P)` 维归一化。⚠️ 行为变更/历史结果不可比：DeformableDETR/RT-DETR-full 注意力
  数值改变（参数形状不变）。
- **`BUG-017`（GRN）**：GRN 改为 ConvNeXtV2 官方公式 `out = x + gamma * (x * Nx) + beta`
  （补 identity 项、`beta` 加性），零初始化时支路不再恒 0。⚠️ 行为变更/历史结果不可比：
  ConvNeXtV2 训练轨迹改变、历史曲线/权重不可比。
- **`BUG-018`（Swin/SwinV2 注意力）**：`shift>0` 采用官方 region attention mask + 相对位置
  偏置（移除此前的 lite 近似）。⚠️ 行为变更（breaking）：旧 checkpoint 因**新增 RPB 参数键**
  不兼容（需重训或权重迁移）；窗口注意力数值与历史 lite 版本不同。
- **`BUG-020`（CircleLoss）**：按官方公式改用归一化相似度、`alpha` 由 detach 的 cos 计算；
  输入契约改为**余弦相似度**（`|cos|<=1`）或**显式 `scale`**（`CircleLossHead` 的 `s*cos` 须配
  `scale=<head.s>`）。⚠️ 行为变更（breaking）：旧 `s*cos` 直接传入会抛 `ValueError`，历史
  度量学习结果/调用方式不可比。
- **`BUG-021`（ViT 非方形输入）**：ViT 按 `(H//p, W//p)` 推导 patch 网格，支持任意非方形输入；
  H/W 不能被 `patch_size` 整除时抛 `ConfigError`（提示 pad 到整数倍），不再崩溃或静默重排 token。
- **`BUG-022`（PANet 相邻同 stride）**：PANet 自底向上按相邻特征实际尺寸自适应融合（1:1 直连、
  2:1 用 stride-2 卷积、其它比例最近邻插值），可与相邻同 stride 的骨干组合。⚠️ 行为变更：
  同 stride 组合下对应 `downsample_convs` 成为未使用参数（DDP 需 `find_unused_parameters: true`，
  见 `TD-041`）；历史 PANet 数值不同。
- **`BUG-023`（多尺度检测头契约）**：多尺度检测头必须显式声明 `input_style="multi_scale"`；
  `strides` 与特征层数不匹配时**构建期**抛 `ConfigError`（不再静默丢层或形状崩溃）。
- **`BUG-024`（Mask2Former 多尺度）**：Mask2Former 使用**全部 PixelDecoder 层**进入 memory 与
  mask 融合，其余层不再是无梯度死参数、DDP 可默认 `find_unused_parameters: false`；输出分辨率
  契约不变。⚠️ 行为变更：CPU forward+backward 较「仅最细层」方案 **+17%**（已获用户接受，见
  `TD-037`）；历史 Mask2Former 精度/轨迹不可比。
- **`BUG-025`（AdaFace batch=1）**：AdaFace 在 `batch=1` 时按 `std=0` 回退（margin 退化为常数
  `0.5m`），不再 NaN；`batch>=2` 官方无偏 std 口径不变。
- **`BUG-026`（Mask2Former 空 mask 行）**：首轮 mask 全背景的 query 的 `attn_mask` 行由全
  `-inf` 回退为全 0（该层退化为无 mask 注意力），softmax/loss 不再 NaN；混合 query 行为不变。

**数据/配置**

- **`BUG-012`（伪标签过滤）**：labelme 解析新增形状级 `pred_score` 读取与
  `spec.parse.labelme.pred_score_field/min` 阈值（默认 `None`=不过滤，历史数据行为不变），
  低于阈值的形状整条丢弃并计入 `meta.pseudo_dropped`；`check_dataset` 新增 `--pred-score-min`
  伪标签审计。
- **`BUG-013`（group 感知切分）**：新增 `splits.group_by`/`group_regex`，ratio 模式按 group
  **整组分配**（同 group 不跨 train/val）；dir/list 模式只审计并告警；`SplitResult.stats["groups"]`
  记录 `cross_split`，`check_dataset` 新增 `--group-audit`。
- **`BUG-014`（分割 void/背景口径）**：`DVXDataset` 栅格化 void 消费 `spec.ignore_index`
  （默认 255）；分割指标过滤 `ignore_index` 像素并支持 `exclude_background=True` 排除 0 号背景类
  （默认仍含背景、历史行为不变，显式开启后与 Cityscapes 口径对齐）。
- **`BUG-048`（预设类别 id）**：COCO/VOC/Cityscapes/ADE20K 预设类别 id 全部重映射为**连续
  0-based**（COCO=80、Cityscapes=19、ADE20K=150、VOC det=20、VOC seg=21 含背景），并暴露
  `id2label`/`label2id`/`num_classes`；非法原生 id 抛 `AnnotationError`。⚠️ 行为变更（breaking）：
  历史预设标签映射/预训练结果不可比，旧原始 id checkpoint 不可直接复用。
- **`BUG-049`（config schema 子键校验）**：`model`/`data`/`loss`/`metrics` 段增加子键校验：
  `model`/`data` 未知子键由静默改为 `ConfigError`（`data` 段为**封闭白名单**），`loss`/`metrics`
  按目标类构造签名做**动态白名单**（`**kwargs` 组件未知键仅告警）。⚠️ 行为变更（breaking）：
  依赖未消费键透传的外部配置会从「静默忽略」变为报错。

**训练**

- **`BUG-028`（resume 产物）**：checkpoint schema 升到 **v2**（持久化 `history`/`history_epochs`）；
  resume 后 `history.csv` 合并而非覆盖、`best_metrics.csv` 的 `best_epoch` 用**绝对 epoch**；
  v1 旧 checkpoint 可读（历史置空）。⚠️ 行为变更（breaking）：旧外部工具/加载器需按
  `schema_version` 升级。
- **`BUG-029`（早停恢复 best）**：`restore_best_weights` 一律作用在**未包装**模型（剥离
  `module.`/`_orig_mod.` 前缀并归一化 key），rank0 恢复后把完整 state_dict 广播到其它 rank；
  DDP/compile 下不再静默零加载，单进程行为不变。
- **`BUG-030`（metrics/loss 配置形态）**：`metrics`/`loss` 支持 YAML list（多损失按 `weight`
  加权）、单 dict、`{指标名: 参数}` 映射与注册名字符串；空 list 表示显式不启用任何指标，
  非法类型抛 `ConfigError`。
- **`BUG-036`（LinearEval 指标）**：`LinearEvalTask` 未显式配置 metrics 时默认使用分类预设，
  `monitor: val_accuracy` 能正常产出 `best.pt`/`best_metrics.csv`（显式 metrics 优先）。
- **`BUG-037`（分类指标类空间）**：`num_classes=None` 时分类指标类空间随 batch **动态增长**
  （不再静默丢类/reshape 崩）；显式固定 `num_classes` 时越界标签/预测改为明确 `ValueError`。
  ⚠️ 行为变更：固定类数下越界输入从静默/崩溃变为可操作报错。

**导出/推理**

- **`BUG-042`（dynamo 导出训练态）**：dynamo 后端导出在临时 eval 上下文内执行（异常路径也恢复
  调用方模型状态），ONNX 中 BN/Dropout 为推理态、输出与 PyTorch eval 一致。
- **`BUG-043`（letterbox 反变换）**：`PreprocessMeta` 新增 `pad_left`/`pad_top`（默认 0），
  `BoxSyncPad` 把实际 padding 偏移与 scale 写回 meta；反变换为 `x_orig=(x-pad_left)/sw`、
  `y_orig=(y-pad_top)/sh`。⚠️ 行为变更：使用 padding 的检测框/mask 反变换由整体偏移变为正确
  （无 padding 时结果不变）。
- **`BUG-044`（MaskFormer full 推理）**：分割 `Predictor` 支持 dict 输出（MaskFormer/Mask2Former
  full）：`mask`=语义类别图、`boxes/scores/labels`=实例；优先模型 `decode`，无 `decode` 的
  自定义模型回退 `maskformer_decode`；`tools/infer.py` 可对 full 模式推理。

**文档/工具**

- **`BUG-054`（文档-实现口径校验）**：`tools/check_docs.py` 新增 `stale_claim.*` 文档-实现口径
  机器校验（失效配置键、旧 DDP 卡数要求、DINO 去噪旧声明、未限定的 rank≠0 `val_*` 口径、
  `ema_last.pt` 守卫声明 → error；合法历史语境缺 `BUG-`/`TD-` 链接 → warning），审计确认的
  冲突文档已修正。

**⚠️ 行为变更 / breaking 汇总（升级前必读）**

- **loss 与注意力/骨干语义**：DETR 系 loss 归一化与 CenterNet 公式（`BUG-015`/`BUG-019`）、
  可变形注意力联合 softmax（`BUG-016`）、GRN 官方公式（`BUG-017`）→ 历史 loss 曲线、训练轨迹与
  模型结果不可比；Swin/SwinV2 加 mask + RPB（`BUG-018`）→ 旧 checkpoint 因新增 RPB 键不兼容。
- **损失与骨干输入契约**：CircleLoss 需 cos 或显式 `scale`（`BUG-020`，旧 `s*cos` 直接传会报错）；
  ViT 非方形/多尺度头/严格构建期校验（`BUG-021`/`BUG-023`，配置错误从静默变 `ConfigError`）。
- **分割与推理语义**：Mask2Former 用全部 PixelDecoder 层（`BUG-024`，**性能 +17% 已获用户接受**，
  输出契约/state_dict 兼容、历史数值不可比）；Predictor 支持 MaskFormer full dict（`BUG-044`）；
  letterbox meta 新增 `pad_left`/`pad_top`（`BUG-043`）。
- **标签与产物**：公开预设标签映射连续 0-based（`BUG-048`）→ 旧原始 id checkpoint 不可比；
  checkpoint schema v2（`BUG-028`）→ 旧外部工具需升级；`num_classes` 固定时越界标签改
  `ValueError`（`BUG-037`）。
- **配置接受范围**：metrics/loss YAML list/dict 配置（`BUG-030`）；config 四 section 未知键
  `ConfigError`、`data` 段封闭白名单（`BUG-049`）。
- 其他行为变化：YOLOv9 PGI 辅助头 stride（`BUG-011`）、PANet 同 stride 融合与 DDP 未使用参数
  （`BUG-022`，见 `TD-041`）、AdaFace `batch=1` 回退（`BUG-025`）、resume history 合并/绝对
  epoch（`BUG-028`）、`LinearEvalTask` 默认指标（`BUG-036`）、dynamo 导出切 eval（`BUG-042`）。

### 文档体系与工程（P0–P7，无代码行为变更）

- 新增根级 [AGENTS.md](AGENTS.md)：agent 入口（环境/命令/目录/硬性约束/停手条件/PR 清单）。
- `docs/` 重组为七层体系：`architecture/`（架构）、`contracts/`（API 契约 + 自动生成 `_inventory.md`）、
  `domain/`（领域规则与隐性契约，`DR-xxx`）、`decisions/`（ADR-0001…0011）、`guides/`（用户指南）、
  `todo/`（缺陷 / 技术债 / 未实现限制 / 路线图 / status）、`archive/`（历史快照，只读）。
- [docs/README.md](docs/README.md) 重写为全量索引（真相优先级、受众、更新触发条件、改代码同步矩阵）。
- 各主要目录新增局部 `AGENTS.md`（≤15 行导航）；`docs/history/` 迁入 `docs/archive/` 并加历史快照 banner。
- 根 `CodePlan.md` 退役：内容拆分到 `docs/{architecture,domain,todo,decisions}`，原文归档 `docs/archive/legacy-codeplan.md`；
  代码/测试/工具中的旧引用改为稳定 ID（`ADR-0009` / `ADR-0003` / `DR-MODEL-01`）或新文档路径（仅注释，无行为变更）。
- 新增工具：`tools/check_docs.py`（链接/索引/元信息/稳定 ID/局部导航/版本一致性）、
  `tools/gen_docs_inventory.py`（API 资产清单生成与漂移检查）；二者已接入 CI（quality / test job）。
- 文档检查（`tools/check_docs.py`）全绿；测试基线、环境与门禁数字统一见 [docs/todo/status.md](docs/todo/status.md)；`ruff` / `black` / 分层检查全绿。
- P0/P1 修复后的文档同步：`docs/contracts/` / `docs/domain/` / `docs/guides/` / `docs/architecture/` /
  `AGENTS.md` 与索引随新语义全量改写，新增 [ADR-0012](docs/decisions/0012-v2.0.2-correctness-fixes.md)
  与 [ADR-0013](docs/decisions/0013-v2.1-p1-correctness-fixes.md)，`docs/contracts/_inventory.md` 重生成。

### 发布门禁

> TD-028 的发布门禁工程部分在本版本补齐（剩余边界见 [docs/todo/tech-debt.md](docs/todo/tech-debt.md)），
> 决策见 [ADR-0014](docs/decisions/0014-release-gates.md)；发布路径（构建 → 载荷/版本校验 →
> Trusted Publishing）保持不变。

- **发布前测试门禁**：`.github/workflows/release.yml` 新增 `verify` job：安装 CPU torch 与
  `.[full,dev]` 后运行 `pytest tests -q -m "not slow"`；`build` 改为 `needs: verify`，
  测试不通过不再进入构建/发布。
- **tag-版本一致性**：`verify` job 在 tag 触发时断言 `GITHUB_REF_NAME.lstrip("v") ==
  dvisionix.__version__`（唯一版本来源），不一致直接失败；`workflow_dispatch` 跳过并打印说明
  （构建阶段仍会校验发行物版本 == 源码版本）。
- **sdist 内容契约**：新增 `MANIFEST.in`（`prune tests`/`docs`/`.github`/`tools`；
  `include LICENSE README.md CHANGELOG.md`；`recursive-include configs *.yaml *.md`）。
  `build` job 断言 sdist 含元数据/许可证/CHANGELOG/官方 configs 且不含 tests/docs/.github/tools；
  此前 setuptools 的 sdist 会带入顶层 `tests/test*.py`（ADR-0010 记录的缺口）。
- **发行物版本校验**：`build` job 断言 wheel 文件名/METADATA `Version` 与 sdist 文件名均等于
  `dvisionix.__version__`；`tests/test_packaging.py` 新增同口径的 sdist 内容与版本契约用例
  （`slow`，用 `python -m build --sdist --no-isolation` 离线构建；`dev` extras 补齐
  `build` / `setuptools` / `wheel`）。
- **发布说明**：本轮仅完成本地发布准备（版本号 + CHANGELOG + 门禁），未 push/tag/PyPI；
  完整测试与门禁结果见 [docs/todo/status.md](docs/todo/status.md) 与 CI。

## [2.0.1] — 2026-11-20

**修复与清理**

- `training.early_stopping.restore_best_weights` 现在真正转发给 `EarlyStopping`
  （此前只存在于 schema，配置写了也静默无效，永远用默认 `True`）；新增回归测试。
- 训练结束自动导出（`training.export_best_onnx`）改为复用 P5 导出体系
  （`build_exporter`），并额外落盘 `best.onnx.json` sidecar；返回路径不变。
- 移除已废弃的 `use_giou` 参数（`FCOSDetectionLoss` / `YOLOLoss`），
  统一使用 `giou_weight` / `l1_weight`（v1.1 起已告警，仓库内零使用）。
- 清理未跟踪构建产物（`build/`、`.pytest_cache/`、`__pycache__/`）。

**文档**

- 文档结构重组：历史记录归档到 `docs/history/`，并新增
  [历史归档说明](docs/archive/README.md)：
  - `docs/v1.1_changes.md` → `docs/archive/v1.1-changes.md`（v1.1 迁移指南）；
  - `CodePlan.md` 第七章（v1.1 计划）→ `docs/archive/v1.1-plan.md`，原位保留摘要 + 链接；
  - `docs/design/v2_p*_contract.md`（5 份）→ `docs/history/design/`。
- [文档索引](docs/README.md) 重写为 v2.0.1 分区结构（快速开始 / 数据与任务 / 模块参考 /
  工程工具 / 架构与约束 / 历史归档），历史归档区明确标注「历史记录，非当前使用文档」。
- `docs/config_system.md` / `custom_models.md` / `data.md` / `detection.md` /
  `segmentation.md` / `architecture.md` 补充 v2 内容（配置要点、模型能力声明、DVX 数据集、
  推理/导出交叉链接、分层检查范围）；`metrics.md` / `logging.md` 同步链接，
  `docs/guides/13-export-deployment.md` 同步测试基线（`backbones.md` 复核后无需改动）。
- 全库 md 链接检查 0 失效。

**测试**：1089 passed / 1 skipped / 0 failed。

## [2.0.0] — 2026-11-18

> v2 重构发布：P0 架构基线 / P1 DVX 标准数据集层 / P2 训练接线与三方契约 /
> P3 路由式多任务分类 / P4 推理链路 / P5 可扩展导出体系。
> 接口契约见
> [P0/P1 实现契约](docs/archive/v2-contracts/v2_p0_p1_contract.md)、
> [P2 实现契约](docs/archive/v2-contracts/v2_p2_contract.md)、
> [P3 实现契约](docs/archive/v2-contracts/v2_p3_contract.md)、
> [P4 实现契约](docs/archive/v2-contracts/v2_p4_contract.md) 与
> [P5 实现契约](docs/archive/v2-contracts/v2_p5_contract.md)。

**升级提示（主要行为变更，升级前请确认）**

- `ONNXExporter.export()` 返回 `ExportResult`（`str()` / `os.fspath()` 仍返回路径）；
  `verify()` 返回 `VerifyReport`（`__bool__` 保持旧布尔语义）。新增 `tools/export.py`。
- 训练入口执行任务 / 模型 / 数据三级契约校验：任务与模型能力、`data_type`、`num_classes`
  错配会在训练开始前报错；未声明能力的自定义任务跳过对应校验（渐进式契约）。
- `ClsHead` / `MultiLabelHead` 接受 `labels` 参数（修复 `LinearClassifier + cls_head +
  ClassificationTask` 首个 batch 崩溃；margin 头自此在分类任务中真正生效）。
- `strategy: auto` 在 torchrun 下自动识别为 DDP；验证指标聚合改为"先转 CPU 再 all_gather"，
  修复多卡跨设备 `torch.cat` 崩溃。
- DVX 数据集经 `data.dataset: dvx` + `data.spec` 接入训练；`model.num_classes` 必须与
  spec 类别数一致（由契约校验兜底）。`configs/examples/` 提供 cls/det/seg/多任务四份模板。
- 新增推理（`tools/infer.py`、`dvisionix.inference`）与路由式多任务分类
  （`MultiTaskClassifier` / `MultiTaskClassificationTask`）能力。

### 新增：P0 架构基线

- **统一异常族** `dvisionix/errors.py`：`DVisionixError` 及其子类
  （`ConfigError` / `RegistryError` / `DatasetError` / `DatasetSpecError` /
  `AnnotationError` / `SplitError` / `TaskModelMismatchError` / `TaskDataMismatchError` /
  `ModelOutputMismatchError` / `CheckpointError` / `ExportError`），
  `__str__` 自动拼接 `提示：`（hint），且不依赖 torch。
- **分层清单** `docs/architecture/layers.yaml`：R1-R3 的机器可读版本，
  记录 assembly / component / foundation / shared / infrastructure 五层与既有例外。
- **分层检查器** `tools/check_layering.py`：基于 `ast` 的静态检查，支持相对导入绝对化、
  `from`/`to` 与 `from_glob`/`to_glob` 例外匹配、`--json` 输出和 `--no-fail`；
  退出码 0（通过）/ 1（违规）/ 2（清单或目录错误）。
- **门禁测试** `tests/test_architecture/test_layering.py`：真实仓库零违规 +
  R1/R2/R3 自测 + 例外放行 + CLI 退出码。
- `.gitignore` 补充 `.ruff_cache/`、`.mypy_cache/` 工具缓存目录。
- 文档：新增 [架构与分层规则](docs/architecture/01-module-map.md)，说明 R1-R3、清单结构、
  检查器用法、例外登记流程与当前基线。

### 新增：P1 DVX 标准数据集

- **规格与校验** `dvisionix/data/spec/schema.py`：`dvx_dataset.yaml` v1，
  支持 `classification` / `multi_task_classification` / `detection` / `segmentation`
  四种 `data_type`，校验 layout 组合、类别表、`tasks`、`splits`、`parse` 与
  `seg_mode` / `ignore_index`。
- **类别表** `dvisionix/data/spec/classes.py`：`ClassTable`，顺序即 label id，
  拒绝重名，未知标签抛 `AnnotationError`。
- **扫描** `dvisionix/data/spec/scan.py`：`SampleRef` 与 `scan_samples`，
  按 layout 分派到 folder / labelme 扫描器，`rel_path` 相对 `spec.root` 且全局唯一。
- **非破坏性切分** `dvisionix/data/spec/split.py`：`build_splits` 支持
  `ratio`（seed + 分层）/ `dir`（目录映射）/ `list`（JSON/YAML 清单），
  统一做覆盖与不重叠校验；`SplitResult` 可保存/加载。
- **解析器** `dvisionix/data/parsers/`：`folder_per_class` 扫描、labelme
  扫描/解析（rectangle → boxes，polygon → segments）、polygon → mask 栅格化
  （背景默认 0，后写覆盖先写，越界裁剪）。
- **统一数据集** `dvisionix/data/dvx_dataset.py`：`DVXDataset` 按 split 输出
  `Sample` 契约（分类 `label`、多任务 `label`+`task`、检测 `boxes`+`labels`、
  分割按需栅格化 `mask`），并提供 `classes` / `task_names` / `num_classes` /
  `refs` / `split_result` 等只读属性。
- **数据导出** `dvisionix/data/__init__.py` 增加 `DVXDataset` / `DVXDatasetSpec` /
  `SplitResult` / `load_spec`（只加不改）；`Sample.EXTENDED_KEYS` 增加 `task`。
- **工具**：
  - `tools/init_dataset.py`：只读扫描、推断 layout、生成 `dvx_dataset.yaml` 草稿；
  - `tools/check_dataset.py`：数据集只读体检（类别/样本统计、检测框与分割多边形质量、
    `--split-preview` 切分预览、`--json`）。
- **真实数据验收**：`project/data/{cls,det,multicls,seg}/dvx_dataset.yaml`
  （数据在仓库外），对应 `tests/test_data/test_acceptance_real_data.py`：
  2210 / 1646 / 2458 / 766 张，默认切分 1768/442、1317/329、1964/494、613/153。
- **测试**：`tests/test_data/test_dvx_spec.py`、`test_dvx_classes.py`、
  `test_dvx_split.py`、`test_dvx_parsers.py`、`test_dvx_dataset.py`。
- **文档**：新增 [DVX 标准数据集](docs/contracts/03-data.md) 与
  [架构与分层规则](docs/architecture/01-module-map.md)；`docs/README.md`、`README.md`、
  `docs/quick_start.md` 同步索引与上手命令；`configs/datasets/` 增加分类 / 检测 /
  分割 / 多任务四份示例模板。

### 新增 / 修复：P2 训练契约、DVX 接线与 DDP

- **三级契约校验** `dvisionix/training/contract.py`（新增）：
  - `check_task_model`：模型能力（`model_task_types`）与 `task.accepted_model_tasks`
    必须有交集；数据集与模型都暴露 `num_classes` 时还必须一致，否则分别抛
    `TaskModelMismatchError` / `TaskDataMismatchError`；
  - `check_task_data`：DVX 数据集的 `data_type` 必须在 `task.accepted_data_types` 内；
    没有 `data_type` 的 `CustomDataset` / 公开数据集预设直接放行；
  - `check_batch_fields`：训练 batch 必须含 `required_batch_fields`，只在第一个训练
    batch 检查一次。
  - 错误消息统一包含「发生了什么 + 提示：如何修复」；未声明能力的自定义任务按
    「渐进式契约」跳过对应校验，内置 7 个任务均已显式声明。
- **模型能力声明** `dvisionix/models/base.py`：新增 `BaseModel.supported_tasks` 与
  `model_task_types()`（优先 `supported_tasks`，回退 `task_type`），并从
  `dvisionix.models` 导出。
- **Task 承担任务知识**：`BaseTask` 增加 `task_type` / `accepted_model_tasks` /
  `accepted_data_types` / `required_batch_fields` 与 `build_transforms()`；7 个内置任务
  （`ClassificationTask` / `MultiLabelTask` / `DetectionTask` / `SegmentationTask` /
  `MaskFormerTask` / `SimCLRTask` / `LinearEvalTask`）逐一声明契约并提供预设变换。
- **训练入口接线**：`Trainer.fit()` 在 `_wrap_model` 之前完成模型 / 数据校验，第一个
  训练 batch 前完成字段校验；失败时不会包装 DDP / 构造优化器，也不会执行任何优化步。
- **DVX 数据集接入** `tools/train.py`：新增 `data.dataset: "dvx"` + `data.spec`
  数据源，按 split 构建 `DVXDataset` 并使用任务的预设变换与数据集自带的
  `collate_fn`；保留 `synthetic` 与公开数据集预设路径。构造顺序改为
  `config → task → transforms(task) → data → model → trainer`，不再按 `task_type`
  硬编码 if/else；任务未提供变换时抛 `ConfigError`。
- **训练配置模板** `configs/examples/dvx_{classification,detection,segmentation}.yaml`：
  `data.spec` 为占位路径的外部数据模板；`tests/test_e2e_configs.py` 将 `examples/`
  排除出 CI 端到端门禁，避免依赖仓库外数据。
- **分类头 labels 兼容**：`ClsHead` / `MultiLabelHead.forward` 接受 `labels=None`。
  此前 `ClassificationTask` 训练步会无条件传 `labels=`，而 `LinearClassifier` 会把
  kwargs 透传给头，最主流的 `LinearClassifier + ClsHead + ClassificationTask` 路径
  在第一个 batch 必崩；现已修复，并新增反射契约测试防止同类问题复发。
- **DDP 修复**：
  - `strategy: auto` 现在同时识别「进程组已初始化且 world_size > 1」与 torchrun 注入的
    `RANK` / `WORLD_SIZE`；torchrun 下日志显示 `strategy: ddp`，入口的
    `Train batches: 8` 经 `DistributedSampler` 切分为每 rank 4 个 batch（`8 → 4/4`）。
  - 多卡验证聚合改为先把 `preds` / `targets` 递归搬到 CPU，再 `all_gather_object`；
    合并后搬回训练设备再更新指标，修复跨设备 `torch.cat` 报
    "Expected all tensors to be on the same device"。支持
    `Tensor` / `dict` / `list` / `tuple`（含检测的
    `(boxes_list, scores_list, labels_list)`）。
  - `tests/test_training/test_ddp_smoke.py` 增加"必须由 torchrun 启动"的 skip 守卫；
    `tests/test_metrics/test_metrics.py` 的 TopK 夹具改为非目标类互不相等，去掉平票
    导致的断言漂移。
- **测试**：新增 `tests/test_training/test_contracts.py`、
  `tests/test_training/test_dvx_config_smoke.py`；全量 `pytest tests -q` 为
  **903 passed / 1 skipped / 0 failed**。
- **真实数据验收**（1 epoch，仅用于确认链路跑通，**不作为模型效果结论**）：
  cls `val_accuracy` 0.9231、det `val_mAP` 0.0176、seg `val_mIoU` 0.1701；
  torchrun 2 卡 DDP 冒烟通过。
- **文档**：新增 [训练契约与自适应训练](docs/contracts/05-training.md)；
  `docs/contracts/03-data.md` / `docs/quick_start.md` / `README.md` / `docs/README.md`
  同步训练接线、契约与示例命令。

### 新增：P3 路由式多任务分类

- **模型** `dvisionix/models/classifiers/multi_task.py`：新增 `MultiTaskClassifier`
  （注册名 `multi_task_classifier`）。共享骨干**只前向一次**，按每个样本的 `task` 用
  `index_select` 取特征子集送进对应分类头；`supported_tasks = ("multi_task_classification",)`；
  只读属性 `task_names`（顺序稳定的 `tuple[str, ...]`）与 `num_classes`
  （`{任务: 类别数}` 的 dict，不是整数）；空 heads / 任务名为空或含 `.` / 头缺
  `num_classes` 均在构建期抛 `ConfigError`。
- **任务** `dvisionix/training/tasks/multi_task_classification.py`：新增
  `MultiTaskClassificationTask`。`required_batch_fields = ("image", "label", "task")`；
  每个任务用自己的样本子集算交叉熵，总损失按 `task_loss_weights` 加权求和；
  `<task>_loss` 记录**未加权** CE、`<task>_acc` 记录该任务 batch 内准确率；
  验证步把 `preds` / `targets` 补齐为模型**全部任务名**的键（未出现任务用空张量占位），
  保证 DDP `all_gather` 键一致；指标按任务惰性创建、跨 epoch 复用，epoch 结束返回
  `<task>_<metric>` 前缀键。
- **契约扩展**：
  - `DVXDataset` 新增只读属性 `task_num_classes`（`{任务: 类别数}`，其他 `data_type`
    返回 `None`；`task=` 过滤样本不影响该表）。
  - `training.contract.check_task_model` 新增**字典类别数**校验：`task_num_classes`
    与模型 `num_classes` 都是字典时，逐任务比较任务名集合与类别数，缺失 / 多余 /
    不一致抛 `TaskDataMismatchError` 并一次列出差异；一边字典一边整数同样报错。
  - 多任务模型配 `ClassificationTask` 由能力校验抛 `TaskModelMismatchError`。
- **训练入口接线**：`dvisionix/config/schema.py::TASK_TYPES` 与
  `tools/train.py::_TASK_MAPPING` 增加 `multi_task_classification`（共 5 个训练任务类型）；
  多任务**不要求**全局 `model.num_classes`，`build_task_cfg` 也**不注入**任务
  `num_classes`（类别数由 heads 自带）。
- **配置模板** `configs/examples/dvx_multi_task.yaml`：`data_type:
  multi_task_classification`、`multi_task_classifier` + `licence` / `logo` 两个 head，
  并显式设置 `training.find_unused_parameters: true`。该目录在 E2E 的
  `NON_TRAINING_DIR_PREFIXES` 中排除，不依赖仓库外数据。
- **DDP**：每个 batch 未必覆盖全部任务，未参与前向的分类头在 DDP 反向时会被判为
  未使用参数，因此多卡训练**必须** `training.find_unused_parameters: true`（单卡无影响）。
  2 卡 torchrun 实测：`strategy: ddp`、每 rank 61/61 train batches、per-task 指标正常
  跨卡聚合。
- **测试**：新增 `tests/test_models/test_multi_task.py`、
  `tests/test_training/test_multi_task_task.py`，扩展 `tests/test_training/test_contracts.py`
  与 `tests/test_training/test_dvx_config_smoke.py`；全量 `pytest tests -q` 为
  **963 passed / 1 skipped / 0 failed**。
- **真实数据验收**（`multicls`，2458 样本，按 `(task, label)` 分层切分 1967 / 491；
  1 epoch，仅用于确认链路跑通，**不作为模型效果结论**）：单卡 12.1s，
  `val_licence_accuracy 0.9581`、`val_logo_accuracy 0.7899`；torchrun 2 卡 DDP 冒烟通过。
- **文档**：新增 [路由式多任务分类](docs/guides/10-task-classification-multitask.md)；`docs/contracts/05-training.md`
  的任务契约表扩到 8 个并补充字典类别数分支；`docs/contracts/03-data.md` /
  `docs/quick_start.md` / `README.md` / `docs/README.md` 同步多任务数据、训练命令、
  特性与文档索引。

### 新增：P4 推理链路

- **预处理规格** `dvisionix/inference/preprocess.py`：新增 `PreprocessSpec`
  （`task_type` / `image_size` / `mean/std/scale`，支持 `from_pipeline` / `to_dict` /
  `from_dict`）、`PreprocessMeta`（`original_size` / `processed_size` / `scale` /
  `image_path`）与 `PreprocessPipeline`。`from_task` 复用 Task 的
  `build_transforms(train=False, image_size=...)`，不重写 resize / normalize；输入支持
  路径、uint8 RGB ndarray、PIL，返回 `(1, 3, H, W)` float32 CPU 张量与反变换元信息；
  同一输入重复调用结果确定，且不修改传入数组。
- **统一结果** `dvisionix/inference/results.py`：`Results` 覆盖分类 `probs` / `topk`、
  检测 `boxes` / `scores` / `labels`、分割 `mask`、`orig_size` / `meta`，检测框为原图
  坐标、mask 为原图尺寸；`to_dict` / `to_json` / `save` / `load` 往返，`visualize`
  返回 BGR 图像（分类 top-k 文本、检测框 + 分数、分割调色板叠色 0.5）。
- **三个 Predictor** `dvisionix/inference/predictors.py`：`BasePredictor` 负责设备解析、
  预处理、`eval()` + `no_grad()` 前向与训练状态恢复（`finally` 中恢复）；
  `ClassificationPredictor` 做 softmax + top-k；`DetectionPredictor` 复用
  `model.decode()`，按 `meta["scale"]` 把框反变换回原图并 clip；`SegmentationPredictor`
  先 argmax 再 nearest 插值回原图，可选 `return_probs`；`build_predictor` 按任务类型
  返回子类。`from_checkpoint` 兼容纯 state_dict / `model_state_dict` / DDP / compile
  前缀，默认 `weights_only=True`，完整 Trainer checkpoint 需 `trusted=True`。
- **CLI** `tools/infer.py`：`--config` / `--checkpoint` / `--input` / `--output` 必填，
  支持 `--task-type` / `--device` / `--trusted` / `--save-json` / `--no-save-json` /
  `--save-vis` / `--cfg-options`；目录递归收集并按路径排序，逐图输出 `<stem>.json`
  （`--save-vis` 时另有 `<stem>_vis.jpg`），stdout 打印汇总，失败非零退出。
- **错误** `dvisionix/errors.py` 新增 `InferenceError`；`dvisionix/__init__.py`
  懒加载子模块与 `__all__` 增加 `inference`。
- **测试**：新增 `tests/test_inference/`（preprocess / results / predictors / CLI）；
  全量 `pytest tests -q` 为 **1066 passed / 1 skipped / 0 failed**。
- **真实数据验收**（1 epoch checkpoint，仅用于确认链路跑通，**不作为模型效果结论**）：
  cls 原图 870×870、5 类概率和为 1.0、top-1 类别为 2 且概率 0.903；det 原图 439×439、
  检出 4 个框且全部落在原图界内；seg 原图 1024×1024、mask 为 `(1024, 1024) int64`、
  取值样例 `[0, 3, 5, 10]`。反例：不加 `--trusted` 加载完整 checkpoint 会抛
  `CheckpointError` 并提示需要 `trusted=True`。
- **文档**：新增 [推理链路](docs/guides/12-inference.md)；`docs/quick_start.md` / `README.md` /
  `docs/README.md` 同步推理命令、特性、测试基线与文档索引。

### 新增：P5 导出接口与 ONNX 一致性校验

- **导出契约** `dvisionix/export/base.py`（新增）：`EXPORTERS` 注册表（复用
  `Registry`）；`ExportResult`（`path` / `format` / `input_names` / `input_shapes` /
  `output_names` / `opset` / `dynamic_axes` / `preprocess` / `parity_max_abs_diff` /
  `extra`，支持 `to_dict` / `from_dict` / `save` / `load` 与 JSON sidecar）；
  `VerifyReport`（`passed` / `max_abs_diff` / `outputs`，`__bool__` 等价 `passed`）；
  `BaseExporter` 抽象基类；`build_exporter(format, model, **kwargs)` 按注册名构建，
  未注册格式抛 `ConfigError` 并列出全部已注册格式。
- **ONNXExporter 重构** `dvisionix/export/onnx_exporter.py`：继承 `BaseExporter`、
  注册名 `onnx`；`export()` 返回 `ExportResult`（`input_shapes` 为 dummy 完整形状，
  `dynamic_axes` 为实际生效映射，`extra` 含 `backend` / `simplify` /
  `output_path_map`）；新增可选构造参数 `preprocess`，缺省时按 `task_type` +
  `normalize` 与输入形状推断 `PreprocessSpec`（缺省 ImageNet，`scale=1/255`）；
  `verify()` 返回 `VerifyReport`，汇总全局 `max_abs_diff` 与逐输出明细，并回填
  `result.parity_max_abs_diff`；ONNX `metadata_props` 新增 `dvisionix_export` 键
  （完整 `ExportResult.to_dict()`），保留原有 `normalize_*` 与 `output_path_map`。
- **TensorRT 扩展点** `dvisionix/export/tensorrt.py`（新增）：`TensorRTExporter`
  注册名 `tensorrt`，可构建；`export()` 恒抛 `NotImplementedError`（明确未实现，
  不假装支持）。
- **CLI** `tools/export.py`（新增）：`--config` / `--checkpoint` / `--output` 必填，
  支持 `--format` / `--dynamic-batch` / `--opset` / `--verify` / `--trusted` /
  `--device` / `--cfg-options`；导出后落盘 `<output>.json` sidecar（**先校验、后落盘**，
  保证 `parity_max_abs_diff` 已回填）；`--verify` 未通过以退出码 1 结束；`--trusted`
  与 `tools/infer.py` 语义一致。
- **向后兼容（返回类型有变化，请留意）**：
  - `ONNXExporter.export(...)` 由返回 `str` 改为 `ExportResult`；该类实现 `__str__`
    与 `__fspath__`，`str(result)` / `os.fspath(result)` / `open(result)` /
    `os.path.exists(result)` 仍可用；但 `result == "path"` 不再成立。
  - `ONNXExporter.verify(...)` 由返回 `bool` 改为 `VerifyReport`；`__bool__` 返回
    `passed`，既有 `assert exporter.verify(path)` 语义不变；`is True` / `== True`
    不再成立。
  - 构造函数签名保持兼容，仅**新增可选** `preprocess`；`from dvisionix.export import
    ONNXExporter` 不变。
- **导出面** `dvisionix/export/__init__.py`：完整导出 `ONNXExporter` / `BaseExporter` /
  `ExportResult` / `VerifyReport` / `EXPORTERS` / `build_exporter` /
  `TensorRTExporter`。
- **测试**：新增 `tests/test_export/test_export_base.py`（结果序列化 / 路径协议 /
  注册表 / TensorRT 占位 / metadata / verify 回填）与
  `tests/test_export/test_export_cli.py`（CLI 端到端 / `--verify` / `--trusted`）；
  既有 `test_onnx_export.py` / `test_onnx_contract.py` 原样通过；全量
  `pytest tests -q` 为 **1092 passed / 1 skipped / 0 failed**。
- **真实 checkpoint 验收**（1 epoch 冒烟 checkpoint，仅链路证据，**不作为效果结论**）：
  分类 `[1,3,224,224]` → `[1,5]`，`max_abs_diff` 5.96e-06；检测 `[1,3,512,512]` →
  8 个输出（`cls_0..3` / `reg_0..3`），3.34e-06；分割 `[1,3,256,256]` →
  `[1,18,256,256]`，4.77e-06；三者均 < 1e-4。sidecar 的 `preprocess` /
  `input_shapes` 正确，`--verify` 时 `parity_max_abs_diff` 已回填（同一分类
  checkpoint 复跑 2.19e-05，属正常波动，量级约 1e-5）。
- **文档**：重写 [模型导出](docs/guides/13-export-deployment.md)（导出体系 / `ExportResult` 字段 /
  CLI 参数与示例 / 向后兼容 / ONNX metadata / ORT 校验 / TensorRT 扩展点 / 已知限制）；
  `docs/quick_start.md` 新增「导出为 ONNX（新 CLI）」；`README.md` /
  `docs/README.md` 同步特性、命令、测试基线与文档索引。

### 尚未接线 / 已知边界

- `DVXDataset` 仍未注册到 `DATASETS`；训练入口通过 `data.dataset: dvx` + `data.spec`
  的专用分支构建，`build_dataset({...})` 不能按名字直接构建。
- 多任务分类（P3）只支持路由式分类：margin 头（ArcFace/CosFace 等）需要 `labels`，
  而路由前向不向 head 透传 `labels`，暂不支持（强行配置不会报错，但 margin 会静默失效）；
  `synthetic` 数据源不支持多任务；跨任务共享标签空间未实现。
- DDP 已验证范围为单机多卡；多机（多节点）DDP 未验证。
- P2 范围不含推理与导出链路（P4 已补单任务推理）；P3 也未做多任务推理/导出专项。
- P4 只接入单任务推理（classification / detection / segmentation）；P5 已交付 ONNX
  导出与一致性校验，但多任务分类推理、ONNX / TensorRT **运行时推理**与批量吞吐优化
  仍未实现。
- TensorRT 导出只是扩展点：`TensorRTExporter.export()` 恒抛 `NotImplementedError`；
  未做量化 / 裁剪 / FP16 导出，quantization 与引擎构建不在 P5 范围。
- `seg_mode: query` 只是 schema 保留值，数据层仅实现 `semantic`。
- 检索（retrieval / re-identification）任务尚未实现。
- `ignore_index` 目前只做 spec 校验与展示，`DVXDataset` 栅格化背景固定为 0；
  训练配置的 `ignore_index` 需与规格保持一致。

## [1.1.1] — 正确性与稳定性修复

> ⚠️ **本批修复会改变检测指标与部分训练结果的口径**，历史实验的 `val_mAP` /
> `val_mAP_50` / `val_mAP_75` 与修复后**不可直接比较**，详见下方「会改变结果的变更」。

### 修复：检测解码的索引错位（严重）

`yolo_decode` / `fcos_decode` / `retinanet_decode` 把分数展平后的索引含义搞反了：
`scores` 由 `(N, C)` 行主序展平，索引是 `idx = loc * C + cls`，因此**类别应取模、
位置应整除**；三处却都拿"位置数"当除数。

后果是**标签与框同时错位**，例如受控输入下应得 `label=1、中心 (3,3)`，
实际得到 `label=2、中心 (1,3)`。训练 loss 完全正常（损失端语义正确），
因此从单元测试到端到端门禁都没有任何信号——原有断言只检查
`boxes.shape[1] == 4` 与三个列表长度相等。

影响范围：所有检测器的**验证指标、推理输出与 ONNX 导出结果**。
新增 `tests/test_models/test_decode_correctness.py` 用「已知类别 + 已知位置」的
受控输入把 `(label, box)` 对应关系钉死。

### 修复：AMP(fp16) 下的数值失稳

| 位置 | 问题 |
|---|---|
| `losses/detection/box_loss.py` | fp16 下面积和溢出 65504 → `union=inf` → **GIoU loss = -inf**（边长 ≈181px 即触发）；闭合框面积 `cw*ch` 同样溢出 → `giou=nan` |
| `losses/detection/losses.py`（CenterNet 热图 focal） | fp16 下 `1-1e-4` 舍入成 `1.0`，clamp 上界失效 → `log(0)` → **loss = nan** |
| `losses/segmentation.py`（MaskFormer/Mask2Former） | `F.binary_cross_entropy` 对 autocast 不安全 → **直接抛 RuntimeError**；改用 `binary_cross_entropy_with_logits` |
| `heads/classification/{arcface,sphereface,adaface,curricularface}.py` | fp16 下 `1.0-1e-7` 舍入成 `1.0` → `acos` 反传 -inf → **梯度全 NaN** |

此前的 CI 只装 CPU-only torch，`torch.autocast` 恒为关闭，这些路径从未被执行。

### 修复：其他静默错算

- **`DiceLoss` / `CombinedSegmentationLoss` 遇 `ignore_index=255` 直接崩溃**：
  255 被原样送进 `F.one_hot` → `Class values must be smaller than num_classes`。
  掩膜含 void（Cityscapes / ADE20K）即不可用。
- **`LinearClassifier` 丢弃 `**kwargs`**，且 `ClassificationTask` 只传 `images`，
  导致 ArcFace / CosFace / SphereFace / AdaFace / CurricularFace 五个 margin 头
  **从未施加过 margin**（静默退化成 NormFace）。
- **`RetinaNetLoss` 缺 batch 归一化**：loss 与 batch size 严格成正比
  （实测 bs=1/2/4 → 0.971 / 1.942 / 3.884），等效学习率随 batch 漂移。
- **`SegFormerV3Head` 的通道注意力被平方**：`fused * self.se(fused)` 实为
  `fused²·scale`（`SEBlock.forward` 已返回 `x*scale`），符号信息被抹掉。
- **`UPerNetHead.fpn_convs` 是死参数**（定义后从未使用）：永远拿不到梯度，
  DDP 下 `find_unused_parameters=False` 时第二轮就会中断训练。
- **`ConvNormAct(norm="ln")` 归一化错误的轴**：在 `(B,C,H,W)` 上建 `nn.LayerNorm(C)`
  归一化的是最后一维 `W`；`W != C` 直接报错，`W == C` 静默算错。改用 `LayerNorm2d`。
- **8 个度量头用 legacy `torch.FloatTensor`** 建权重，无视 `torch.set_default_dtype`
  与 `set_default_device`；`float64` 下直接 matmul dtype 冲突。改用 `torch.empty`。
- **`DINOLoss` 去噪分支把归一化 `cxcywh` 当 `(x1,y1,w,h)`** 转像素，框位置随自身
  尺寸偏移、GIoU 失去平移不变性；同时 `dn_loss` 的 GIoU 项漏乘 `giou_weight`。

### 新增

- `tests/test_models/test_decode_correctness.py`：解码的 (label, box) 对应关系契约。
- `tests/test_models/test_amp_numerics.py`：fp16 / autocast 数值稳定性、
  margin 透传、batch 归一化、通道注意力次数、LayerNorm 轴、死参数等回归。
- `tests/test_training/test_gpu_availability.py`：CUDA 上的断点续训与线性评估。
- `tests/test_training/test_reliability_fixes.py`：非标量指标、resume 语义、
  早停恢复、checkpoint 前缀、超参搜索指标读取。
- `tests/test_training/test_ddp_correctness.py`：设备绑定、rank0 落盘、
  早停同步、工作目录确定性、空验证集检出。

### 修复：GPU 可用性

- **GPU 上断点续训必然崩溃**：`Trainer.load_checkpoint` 用
  `map_location=self.device`，device 为 cuda 时整份 checkpoint（含
  `rng_state["torch"]` 这个 **CPU** ByteTensor）被搬到 GPU，随后
  `torch.set_rng_state()` 抛 `TypeError: RNG state must be a torch.ByteTensor`。
  改为一律先加载到 CPU。CI 装的是 CPU-only torch，`map_location="cpu"` 是空操作，
  因此该缺陷在 CI 中永远不会暴露。
- **`LinearEvalTask` 在 GPU 上必然崩溃**：线性头以默认设备（CPU）创建且从未搬移，
  而特征来自已搬到 CUDA 的 backbone → `Expected all tensors to be on the same
  device`。官方 `configs/classification/linear_eval.yaml` 的 `device: auto` 在
  有 GPU 的机器上就是 cuda，即该配置在 GPU 上从来跑不起来。改为按模型参数的
  device/dtype 建头。
- **线性头不进 checkpoint**：线性头是 Task 持有的参数，不在 `model.state_dict()` 内，
  而此前没有任何 Task 实现 `state_dict()`（`Trainer` 早已支持该契约）。
  续训会重新随机初始化线性头却仍加载旧头的 Adam 动量。已为 `LinearEvalTask` 实现
  `state_dict()/load_state_dict()`。

### 修复：训练可靠性与工具链

- **非标量指标直接崩训练**：`per_class=True` / `average="none"` 返回 `list`，
  epoch 汇总处 `float(list)` 抛 `TypeError`，训练在第一个 epoch 末尾崩溃。
  现展开为 `key_0/key_1/...`（保留逐类信息）。
- **`resume: true` 被当成 checkpoint 路径**：`torch.load(True)` 抛
  `AttributeError: 'bool' object has no attribute 'seek'`，且会另起一个带新时间戳的
  目录。现 `true` 等价于 `"auto"`。
- **续训后 `restore_best_weights` 静默失效**：`EarlyStopping.best_weights` 是内存副本、
  不进 checkpoint，续训后恒为 `None`，触发早停时既不恢复也不提示。现改为从
  `checkpoints/best.pt` 兜底恢复，无法恢复时明确告警。
- **checkpoint 存的是 DDP / torch.compile 包装后的键**（`module.` / `_orig_mod.`）：
  跨模式续训在 `strict=True` 下抛 "Missing/Unexpected keys"（元信息校验因 unwrap 过
  反而通过，误导性极强）；`load_backbone` 的前缀匹配全部落空并回退成整份 state_dict，
  结果是**一个权重都没加载**却只留一条 warning。现保存统一存未包装的键，
  加载时按目标模型自动剥离/补回前缀。
- **超参搜索的监控指标列恒为空**：`--work-dir` 是工作根，`resolve_work_dir` 会在其下
  再拼 `<experiment>/<时间戳>-<哈希>`，而汇总读的是 `work/history.csv` → 永远读不到；
  `subprocess.run(check=False)` 还会吞掉 trial 失败。现按有限深度定位 `history.csv`
  并记录非零退出码。

### 修复：DDP 正确性（CI 无多卡，这些分支从未被执行）

- **`--devices` 是死参数**：`self.devices` 只被赋值、全包再无读取，DDP 设备完全由
  `LOCAL_RANK` 决定 —— 用户以为用了 1、3 号卡，实际仍用 0、1 号卡且无提示。
- **显式 `device: cpu` 被静默改成 cuda**，且 NCCL/Gloo 后端按 `cuda.is_available()`
  而非实际设备选择（会拿 NCCL 去 all-reduce CPU 张量）。
- **`history.csv` / `best_metrics.csv` / JSONL / TensorBoard 被所有 rank 并发写**，
  而 rank≠0 的 `val_*` 恒为 0，可能写出整列 0 的历史。现仅 rank0 落盘。
- **DDP + 早停会死锁**：各 rank 用各自指标决策（rank≠0 看到 0），rank0 退出 epoch
  循环后其余 rank 继续进入下一轮集合通信 → 永久 hang；而早停默认开启。
  现早停只在 rank0 决策，epoch 末尾广播给所有 rank。
- **torchrun 下各 rank 的工作目录不同**：目录名带 `datetime.now()` 时间戳，跨秒启动
  就会分家。现分布式下用确定性目录名（配置哈希，无时间戳），无需通信。
- **验证集被强制 `drop_last=True` 可能被清空**：此时验证循环一次都不执行、
  `val_loss` 不存在、best.pt 永不产出、指标恒为 0，却完全不报错。现显式报错。

### 修复：测试与文档

- `tests/test_training/test_ddp_smoke.py` 断言的 `"accuracy"` 键自 v1.1 起已改名
  `val_accuracy`（见 1.2 节），该 GPU-only 用例一旦真的运行就会失败，现已同步。
- `ONNXExporter.export(backend="dynamo")` 与默认 `dynamic_batch=True` 自相矛盾：
  最自然的默认调用必然抛 `ValueError`。现用 `None` 哨兵区分"未指定"与"显式要求"，
  默认调用可用，显式要求动态维度时仍明确报错（原有契约测试继续通过）。
- 移除从未被代码引用的核心依赖 `matplotlib`（全仓库仅出现在 pyproject / 文档里）。
- 修复 `dvisionix/models/layers/timm_layers.py` 中机械损坏的 docstring。
- `configs/classification/linear_eval.yaml` 此前被端到端门禁当作"模板配置"排除，
  现补上一条真正训练它的用例（`device=auto`，CI 上走 CPU 也会执行）。

### 会改变结果的变更

- **检测指标口径**：解码索引修正后 `val_mAP` / `val_mAP_50` / `val_mAP_75`
  以及所有推理/导出结果都会变化。**修复前的检测指标不可信**，历史实验请勿直接对比。
- **度量学习头**：margin 现在真正生效，使用这些头的训练结果会明显不同。
- **RetinaNet 训练**：loss 量级下降为原来的 1/batch_size 量级，等效学习率提高，
  既有超参（尤其是 lr）需要重新标定。
- **SegFormerV3 / UPerNet / DINO**：对应分支的数值与参数参与情况发生变化。

## [1.1.0] — 稳定性与工程优化

阶段 0-5 全部完成：装配层门禁 → 修复跑不通的官方配置 → P0 正确性 →
训练/评估/导出闭环 → 打包与 CI → 性能优化。
20 项已核实缺陷 D1-D20 全部修复并附回归测试；官方配置由 14/17 可跑提升到 **17/17**。

> 会改变训练结果、输出格式或 API 行为的变更，见
> [docs/archive/v1.1-changes.md](docs/archive/v1.1-changes.md)（迁移指南）。

### 新增

- **装配层门禁**：`tests/test_e2e_configs.py` 对 `configs/` 下每个可训练配置跑 1 个 epoch
  （此前所有「配置加载」测试都止步于 `build_model()`，导致 3 个官方配置在 286 条测试全绿时无法训练）。
- **模型契约门禁**：`tests/test_model_contracts.py` 断言所有检测器的 `decode()`
  接受统一关键字参数。
- **CPU gloo 双进程 DDP 一致性测试**：`tests/test_ddp_cpu.py`，无需 GPU 即可在 CI 长期运行。
- **ONNX 导出契约测试**、**checkpoint 契约测试**、**统一 Evaluator 契约测试**、
  **损失语义与裁剪契约测试**。
- `training.ema.*` 配置项（EMA 此前只有编程式入口）。
- LICENSE、CHANGELOG、Dependabot、发布工作流。

### 修复

| 编号 | 问题 |
|---|---|
| D1 | `centernet` / `nmsfree_yolo` 的 `decode()` 缺少 `iou_threshold`，验证阶段必然抛 `TypeError` |
| D2 | `yolov10_synthetic.yaml` 向 `OneToOneYOLOLoss` 传它不接受的 `topk` |
| D3 | `simclr` 不在合法任务类型中；且合成数据缺少 simclr 分支 |
| D4 | DINO 用 `feats[0].shape * 4` 当图像尺寸，官方配置下偏差 2 倍，去噪分支与主分支坐标系不一致 |
| D5 | DDP 聚合把检测的 `(boxes, scores, labels)` 3-tuple 拍平成 6-tuple |
| D6 | FCOS / YOLO 回归损失重复累加 L1（`use_giou=True` 实为 GIoU+L1，`False` 实为 2×L1） |
| D7 | 检测损失未按正样本归一化，量级随 batch size 与层数漂移 |
| D8 | `Trainer.validate()` 无 DDP 分支且不触发验证回调（EMA 权重交换失效） |
| D9 | 检测管线先 resize 到目标尺寸再同尺寸裁剪，随机裁剪完全失效 |
| D10 | `ToTensor` 可能把 mask 转成 float，破坏 `CrossEntropyLoss` 的 long 契约 |
| D11 | 首图空预测时 mask AP 的目标尺寸退化为 `(1, 1)` |
| D12 | ONNX 导出不支持嵌套输出；导出会原地修改调用者模型的设备与 train/eval 状态 |
| D13 | 合成数据 train/val 共用文件名序列，验证集是训练集的子集 |
| D14 | `dvisionix/config/defaults/*.yaml` 不进 wheel，非 editable 安装下 `Config.from_default()` 必然失败 |
| D15 | 依赖与版本号在 `setup.py` / `requirements.txt` 双源且已漂移 |
| D16 | CI 无 mypy / coverage / 安全检查，仅测 3.10 与 3.11 |
| D17 | EMA / `DistillCallback` 在配置驱动路径下不可达 |
| D18 | 任务类型常量存在三份且不一致（其中一份是从未被引用的死常量） |
| D19 | 3 处 docstring 机械损坏 |
| D20 | 测试只「构建模型」不「运行配置」，配置是否可用无人验证 |

另修复：梯度累积尾窗分母错误、`fit()` 重复调用 `on_validation_epoch_end()` 导致
history 中出现基于空累加器算出的指标列、两个「loss 下降」测试的顺序相关偶发失败。

### 变更（可能影响历史结果可比性）

- **损失语义**：FCOS / YOLO 默认改为 **GIoU only**（`giou_weight=1.0, l1_weight=0.0`）；
  旧的 `use_giou` 开关按字面意图迁移并发出 `DeprecationWarning`。
  v1.0.0 的检查点不可直接续训，既有超参需重新标定。
- **指标口径**：检测损失各分量改为真实均值；`val_loss` 与 v1.0.0 不可直接比较。
- **输出格式**：`history.csv` 的 epoch 级指标统一为 `val_` 前缀
  （`accuracy` → `val_accuracy`，与 `val_loss` 一致）。
- **增强生效**：检测训练管线改为先放大到 1.1× 再随机裁剪（此前增强完全未生效）。
- **裁剪契约**：`RandomCrop` / `CenterCrop` / `BoxSyncRandomCrop` 在输入过小时默认报错
  （`on_small="error"`），不再静默返回错误尺寸。
- **数据口径**：合成数据 train / val 使用不同 split 与独立随机种子（消除泄漏），
  且数据变为可复现。
- **resume 校验**：`load_checkpoint` 默认拒绝配置哈希 / 任务类型 / 模型类型不匹配的
  checkpoint，并拒绝纯 `state_dict`；可用 `allow_config_mismatch=True` 显式放行。
- **打包**：`setup.py` 已删除，元数据统一到 `pyproject.toml`。

## [1.0.0]

功能基线。配置驱动 + 组件化模型库 + 统一训练引擎 + 工具链，API 冻结进入稳定期。

- 12 种骨干、3 种颈部、35 个头、12 个检测器、25+ 损失
- 统一 Trainer：DDP、AMP、梯度累积、完整 resume、torch.compile、channels_last
- 分类 / 检测 / 语义分割 / 实例与全景分割 / 自监督对比学习 + 线性评估
- 286 条测试、`ruff` / `black` 全绿、10 篇专题文档

## [0.17.0]

训练工程 P2（超参搜索 / 特征蒸馏）+ P3（性能开关 / 实验管理）+ DINO look-forward-twice。

## [0.16.0]

DINO-lite、线性评估闭环、训练工程 P1。

## [0.15.0]

组合器目录化、model 分层重构、SwinV2 / DeformableV2 / SegFormerV3。

## [0.14.0]

中期模型扩充：ConvNeXtV2 / EfficientNetLite / MiT 骨干 + SwinUNet + YOLOv11。

## [0.13.0]

model 分层重构 + layers 统一 + 调用规则 R1-R6 入册。

## [0.12.0]

ViT / Swin 骨干、YOLOv9-lite(PGI)。

## [0.11.0]

内置骨干体系、SimCLR 端到端、分割增强。

## [0.10.0]

YOLOv7 / YOLOv10、CenterNet、BiSeNet、Circle / SimCLR 分类头。

## [0.9.0]

全景评估、RT-DETR-full、Mask2Former 完整版。

## [0.8.0]

PSP / UPerNet / DeepLabV3+、DeformableDETR、度量学习头。

## [0.7.x]

decode 归位到模型文件、组合性验证。

## [0.6.0]

Mask2Former 完整版、EMA / 蒸馏回调、CI。

## [0.5.0]

YOLO / DETR、SegFormer / MaskFormer、度量学习。

## [0.4.0]

模型模块丰富（FCOS / RetinaNet / UNet / DeepLab 等）。

## [0.3.0]

训练子系统重构：Task 组件化、loss 迁移到模型层、DDP / resume / work_dir。

## [0.2.0]

组件化重构：Registry + 配置驱动入口。
