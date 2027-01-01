# 模型包 v1 与独立 Python ORT 运行端契约（S2）

> 状态: 生效（S2 契约 v2（已批准）；模型包/结果 schema v1；2026-12-31 负责人确认；实现状态见 §1：切片 1（分类/检索）已实现并自测、切片 1 补充审查 task-61 已完成 PASS（仅切片 1，不替代最终验收）；切片 2（检测/分割/多任务）实现与执行者自测证据已交付（运行端 **351 passed**（task-68 后；历史 task-55 330、task-66 343）；构包器 **192 passed**（task-67 后；历史 task-64 142）+ 主打包 **7 passed**，构包链测试用 stub verify），切片 2 提前独立审查 task-65 结论 **NEEDS_CHANGES**（1 项 P1 + 3 项 P3），其 P1/P3-1/P3-2 已由 task-66/67/68 修复、task-69 差异复审 **PASS（仅 task-66/67 修复范围，无新 P0/P1/P2）**，P3-3 文档门禁命令由 task-70 修复；独立 PT 参考 task-63 已完成校验（校验 passed、11 边界用例 passed）；真实五类干净环境集成 task-59 已完成并留证（最终 wheel `05f12035…3692`、7 个真实包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14、性能仅观测；未验证项见报告）；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，结论 PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置，见 §7；未验证项见 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）**）
> 受众: agent / 维护者
> 更新触发: 修改模型包 v1 字段/校验/路径安全/资源/依赖/样例、`dvx_runtime` 公共 API/CLI/退出码/结果 schema v1、构包器参数/路线/权重信任、支持矩阵或干净环境验收口径时**必须**同步（并更新 `ADR-0021`、`docs/guides/13-export-deployment.md`、`CHANGELOG.md`、`docs/todo/status.md`）
> 相关: `S2-CONTRACT-REVIEW.md`（仓外已批准契约 v2，2026-12-31）、[ADR-0021](../decisions/0021-model-package-runtime.md)、[status.md](../todo/status.md)、[unimplemented.md](../todo/unimplemented.md)、[13-export-deployment.md](../guides/13-export-deployment.md)、[08-export.md](08-export.md)、[10-retrieval.md](10-retrieval.md)、`C-MPKG-*`、`C-DVXR-*`、`C-BLD-*`、`C-S2-*`

本页是 S2「模型包 v1 + 独立 Python ORT 运行端」的公共契约，**自包含**地重述已批准 `S2-CONTRACT-REVIEW.md`（v2）的全部规范性语义，不扩范围、不改阈值/算法/字段口径。批准与确认记录：负责人 **2026-12-31** 按该文件 v2 确认四项（记录见仓外 `DELIVERY-PLAN.md`；`S2-CONTRACT-REVIEW.md` 标题仍写「草案」属历史文本，不改该文件）。

## 1. 范围、依据与实现状态

- **适用**：REQ-X02/X04/X05/X06、REQ-F03、AC-07 本机 Python 子集及 AC-08 回归。五类代表任务全部纳入，允许确定性小模型；本契约**不申请对外发布**（2027-01-01 已按负责人指示本地提交并打 tag，未 push、未上传 PyPI/GitHub）。
- **新增公共契约（四项已批准）**：① 只读目录模型包 v1、独立本地 `dvx-runtime` wheel（导入 `dvx_runtime`）、源码侧构包命令、运行端 `load/describe/run/predict/close` 与 `python -m` 命令、独立结果格式；不替换旧导出、sidecar、Results、infer 或检索工具。② 五类各一个代表模型路线；原图可非方形、网络固定方形、动态批 1–4；YOLO 图外解码；分割仅语义图；多任务默认全头、可逐样本选择；检索只输出向量、在验收端核对排序；阈值、并列及空结果口径见 §4/§5。③ 本机 Linux x86-64、Python 3.11、ORT CPU FP32、无 torch/无训练主库的干净环境；五包实图逐段对照和拒绝用例全部通过；性能只报告；不扩至动态 H/W、Windows 实测、C++ 或精度达标。④ 数据仅本地只读测试；第三方图像、原始数据及训练/派生权重、checkpoint 不得进入仓库、wheel、模型包或发布物；本期五类只用固定 seed **新生成**的初始化权重，不用现有或第三方派生权重；日后复用任何已有权重或训练派生物须另行确认来源、使用与分发权。
- **不改变旧路径**：旧 `ExportResult`、`<output>.json` sidecar、`Results`、旧 `tools/export.py`/`tools/infer.py` 等 CLI 行为与退出码、旧检索向量/索引/导出、训练/数据/授权语义保持不变；`dvisionix` 主包依赖、默认安装、wheel/sdist 与发布流程不改；S3/S4 不启动；不对外发布（已随 v2.1.0 本地发布，2027-01-01）、不改主版本。
- **实现状态（截至 2027-01-01 v2.1.0 本地发布时点；最终独立验收 task-71 已完成（reviewer-6，获批范围，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置））**：

| 切片 | 路线 | 实现状态 | 验证状态（数字以 [status.md](../todo/status.md) §3.7 与证据报告为准） |
|---|---|---|---|
| 切片 1 | `classification`、`retrieval` | **已实现**（`runtime/python` 独立 wheel、`tools/build_model_package.py` + `tools/_s2_package/`、公共 API/CLI、结果 schema v1） | **已有测试与仓外闭环**（运行端、构包器、主打包、S1 定向回归、干净环境 describe/verify/predict 与拒绝用例）；**执行者自测；切片 1 补充审查 task-61 已完成 PASS（4 项 P2 与 6 项 P3 关闭、2 条 P3 建议；仅切片 1，不替代 S2 最终验收）** |
| 切片 2 | `detection`、`segmentation`、`multi_task_classification` | **已实现**（task-55 运行端 `_yolo.py`/`_semantic.py`/`_multi_task.py` 与五类夹具；task-64 构包器三路线与测试；task-66 修复符号输出维、task-67 结构化阈值、task-68 测试补强） | **执行者自测 + 修复闭环**：运行端 **351 passed**（task-68 后；历史 task-55 330、task-66 343）、构包器 **192 passed**（task-67 后；历史 task-64 142）+ 主打包 **7 passed**、ruff/black 通过；构包链测试用 **stub verify**（真实干净运行端由 task-59 证据覆盖）；切片 2 提前独立审查 task-65 **NEEDS_CHANGES** → task-66/67/68 修复 → task-69 差异复审 **PASS（仅 task-66/67 修复范围）**；task-68 由自身证据覆盖（18 例、全套 351 passed、变异探针）；**已纳入 task-71 最终独立验收（获批范围，PASS）** |
| 全量 | 五类 + 干净环境 + 独立审查 | **已最终独立验收（task-71，获批范围，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置）** | 独立 PT 参考 task-63 已完成校验（校验 passed、11 边界用例 passed；旧 PT 一处 FP32 同分顺序差异按契约记录）；真实五类干净环境集成 task-59 **已完成**（见下）；task-65/66/67/68/69 修复链见 §5；task-60 文档/清单/门禁收尾与 task-70 最终同步完成（执行者）；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告）** |

证据索引（仓外，相对 `/data/lzy/DVisionix/`）：`delivery-evidence/S2/implementation/slice1/REPORT.md`（切片 1）、`delivery-evidence/S2/clean-env/CONCLUSION.md`/`EVIDENCE.md`/`PROVENANCE.md`（干净环境与锁）、`delivery-evidence/S2/contract/feasibility/feasibility.md`（五类可行性探针）、`delivery-evidence/S2/review/slice1-runtime-early/task-58-runtime-early-review.md`（早期审查）、`delivery-evidence/S2/review/slice1-supplement/task-61-review.md`（切片 1 补充审查 PASS）、`delivery-evidence/S2/data-research/sources.md`（数据许可）、`delivery-evidence/S2/implementation/slice2/runtime/REPORT.md`（task-55 运行端）、`delivery-evidence/S2/implementation/slice2/builder/REPORT.md`（task-64 构包器）、`delivery-evidence/S2/implementation/slice2/runtime-fix/symbolic-output/REPORT.md`（task-66 符号输出维修复）、`delivery-evidence/S2/implementation/slice2/builder-fix/task-67/REPORT.md`（task-67 阈值结构化）、`delivery-evidence/S2/implementation/slice2/runtime-fix/yolo-tests/REPORT.md`（task-68 YOLO 测试补强）、`delivery-evidence/S2/implementation/integration/reference/REPORT.md`（task-63 独立 PT 参考）、`delivery-evidence/S2/implementation/integration/task-59/REPORT.md`（task-59 五类干净环境证据，已完成）、`delivery-evidence/S2/review/slice2/task-65-slice2-review.md`（切片 2 提前独立审查 NEEDS_CHANGES）、`delivery-evidence/S2/review/slice2-fix/task-69-fix-rereview.md`（差异复审 PASS，仅 task-66/67 范围）、`delivery-evidence/S2/docs/body/REPORT.md`（task-62 文档主体证据）、`delivery-evidence/S2/docs/closeout/REPORT.md`（task-60 收尾证据）、`delivery-evidence/S2/docs/final-sync/REPORT.md`（task-70 最终同步证据）、`delivery-evidence/S2/review/final/task-71-s2-final-review.md`（task-71 最终独立验收 PASS，获批范围；含 3 项 P3 与未验证项）、`delivery-evidence/S2/docs/final-backfill/REPORT.md`（task-72 验收后回填、P3 处置记录与门禁复跑）。

> 本文只写已批准契约与截至时点的实现/验证事实；**不声称 S2 完成、不声称完整 AC-07 或可发布；最终独立验收 PASS 仅限获批范围（task-71，见 §5/§7），已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）**。切片 1/2 实现与自测、task-65 审查及 task-66/67/68 修复、task-69 差异复审、task-59 五类干净环境证据、task-60/task-70 文档收尾与 task-72 验收后回填均已落地；**最终独立验收（task-71）已完成（reviewer-6，2027-01-01，结论 PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置，见 §7）**；全部改动已提交并随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）。

## 2. 独立交付物与支持边界

### C-S2-01 独立交付物、入口与旧路径隔离

| 交付物 | 约定 |
|---|---|
| 独立发行物 | `dvx-runtime` wheel（导入名 `dvx_runtime`），在仓内独立构建/安装元数据/测试；**不**放入 `dvisionix*` 命名空间，不改变主包依赖、默认安装、wheel/sdist 与发布流程；版本唯一来源为 `runtime/python/pyproject.toml` 的 `[project].version`（切片 1 为独立版本，不与主库版本绑定） |
| 运行依赖 | 只用标准库、NumPy、OpenCV 的 `cv2`、`onnxruntime`（CPU）及声明的传递依赖；**不用** Pillow、torch、torchvision、`dvisionix`、`onnx` Python 包或训练配置 |
| OpenCV 发行物 | **只选一种**；首选与参考端同版本同构建；包清单声明确切兼容版本，提供本机实测锁定清单；不能把开发环境版本当成已实测支持范围 |
| OpenCV 选型偏差（已接受） | 无显示环境下 GUI 版 `opencv-python` 的 GUI 调用会进程级 abort；本机裁决采用同版本 `opencv-python-headless==5.0.0.93`（与 GUI 版同版本，`resize`/`cvtColor`/`imencode`/`imdecode` 像素逐字节一致）；运行端只用无 GUI 的 `cv2` 接口；干净环境必须重做五类像素/任务对照；不安装两个 OpenCV 发行物；运行端拒绝任何其他 OpenCV 发行物（即使同版本） |
| 构包侧 | `python tools/build_model_package.py --config CFG --checkpoint PT --output NEW_DIR [--classes PATH] [--trusted]`（详见 §6） |
| 运行侧 | `dvx_runtime.load/describe/run/predict/close` 与 `python -m dvx_runtime describe|verify|predict`（详见 §4/§5） |
| 结果格式 | 独立 `dvx_prediction` / `dvx_verification` schema v1；不是旧 `Results`，不替换旧导出/sidecar/infer/检索 |

`import dvx_runtime` 本身不导入 NumPy/cv2/onnxruntime；重依赖在 `load()`/CLI/图会话边界按需加载，任何导入失败包装为依赖阶段 `DVXRuntimeError`（切片 1 实现细化，已测试）。

### C-S2-02 支持矩阵与输出口径

- **任务与路线**：五类各一个正式模型路线（见 §6 `C-BLD-02`）；允许确定性小模型；均禁下载预训练权重、禁训练。
- **输入与批**：原图可为横/竖奇数非方形；网络输入固定方形 `[B,3,S,S]`，`S` 固定；动态批 `B∈[1,4]`；输出仅批维随 B 变化；`predict` 允许总图数大于 4（按批切分，保留末批）。
- **输出形态**：分类/多任务输出类别概率与 Top-K；检测输出原图坐标框/分数/标签（零框为空三数组）；分割仅输出原图尺寸语义类别掩码（无实例/全景）；多任务默认全头、可逐图选择头；检索只输出单位范数向量与特征空间名，不输出训练头、阈值或索引，排序在验收端用同空间向量核对。
- **阈值、并列与空结果**：由构包时确定的参数与 §5 算法规范给出；运行端不暗改阈值、不重排、不补空头。

### C-S2-03 平台、干净环境与不承诺项

- **支持范围**：本机 Linux x86-64、Python 3.11、ORT CPU FP32、无 torch、无训练主库的干净环境。
- **干净环境验收口径**：新建本机 venv，仅装本地独立 wheel 与声明依赖；在仓外隔离执行；证明 torch、torchvision、dvisionix 均不可导入且未加载；单独保存锁版本、命令、包摘要、输入指纹、逐阶段期望/实际和拒绝诊断。实测前不得声称支持。
- **拒绝用例**：损坏包、缺图/资源/样例、越界链接、未知版本/入口/解码、类表或图名/形状不符、缺依赖、后端失败、校验样例错误均须失败。
- **回归门禁**：另跑旧导出/推理/检索、授权、官方配置、分层、打包、文档和清单门禁，并独立审查。
- **性能**：记录冷启动、预热、分段 P50/P95、吞吐及峰值 RSS；**只报告**，不新增效果或速度门槛。
- **不承诺**：完整 AC-07、Windows/C++、GPU/TensorRT、低精度、动态空间轴、通用 DAG/任意插件或模型、实例/全景/提示/视频/状态、检索库管理、工业效果、版本发布或上传。失败/未验证/不支持与通过分开；现有路径可独立回退，不改旧包语义。
- 切片 1 实测平台仅 Linux x86-64 / CPython 3.11 / CPU FP32；Windows/macOS、其他架构、其他 3.11 补丁版本、GPU/CUDA/TensorRT、低精度、性能/RSS 未验证（见 §7）。

### C-S2-04 验收矩阵、数值容差、同分规则与拒绝用例

**主验收（须通过项，当前为未来验收条件，不是已通过声明）**：

- 每类仅用正式注册模型固定 seed **新生成**纯权重。仓外证据 helper（非新增产品 CLI）按 `delivery-evidence/S2/contract/feasibility/feasibility.md` 的复现命令解析配置，禁下载/预训练，固定 Python、NumPy、torch seed=7，CPU `build_model`、`eval()`、`torch.save(model.state_dict(), path)`；记录源码、解析参数、seed、环境与命令，另起进程重建比内容摘要。由正式构包器重载，经公开导出→构包→移位→独立运行；完整 checkpoint 信任测试也只用相同新生成权重的本地封装。不用手写图、假包或 toy 注册替代。包内只用合成非方图黄金例；仓外第三方图片仅本地只读 PT/ORT 推理对照，遵守 `C-S2-05`，不训练、不新增下载、不从框造掩码、不新增多边形解析。
- 每类 `B=1/2/3/4`、5 图按 4+1、横竖奇数非方图、批次顺序和空序列；检测实际零框与非空均须有证据，另以固定 raw 验证阈值等号、并列、同/异类 NMS、边缘裁剪；分割非均匀类别及尺寸还原；多任务全头/混合路由/某头无请求；检索范数、余弦和固定 Top-K。`run` 对 `B=0/5`、错误轴/名称/dtype/通道/HW、非有限值拒绝；`predict` 允许总数大于 4，单批参数须 1–4。
- 逐样本记录 PT 可用、导出、结构、ORT 执行、输入张量、每个 raw、图外解码、原图结果、独立部署。锁版同解码输入及预处理张量逐值一致；FP32 raw、概率/分数、框、向量、范数及余弦按 `|实际−参考|≤1e-5+1e-4×|参考|` 逐元素，拒绝非有限。**无影响结果的同分时**，形状、名称、数量、类别 ID、排序、路由、mask 与旧 PT 逐值严格一致，所有任务均须有无歧义端到端证据。模型包 `verify` 不得仅调用旧 dummy `--verify`。
- **同分另验**：仅针对 PT `topk`/NMS 同阶段 FP32 分数精确相等且影响顺序或入选的情形，不以容差制造并列。独立端按 §5 的稳定次键，手算固定 raw 单测必须严格命中，含截断穿过并列组、同分互抑。端到端遇并列，记录 PT 原结果、完整候选 ID、分数、截断点和 `tie_policy` 标记；从 **PT 截断/NMS 前完整候选**用独立参考按规范次键重放选择和抑制，再与运行端逐项严格比较。截断线以上全保留，线上同分按次键取剩余名额，不要求与旧 PT 在线任选子集相同；不得只重排已截断结果。旧 PT 非规范顺序/子集仅作差异记录，不计作原始顺序一致。无法重放则未验证；近似同分、阈值翻转或与规范参考不符不得豁免。mask、路由、向量排序沿用各自规则，无此例外。保留旧 PT 行为，不修改旧实现。
- **校验与故障定位**：先校验清单结构、路径、完整文件集合与摘要，再校验资源、算法、依赖、图签名及执行结果；完整性只发现不一致，不是签名、来源信任或沙箱。
- 冻结契约的容忍与字段口径：`dependencies` 声明不支持即明确拒绝，不自动安装；`run` 不偷偷转换/归一化/解码；错误统一 `DVXRuntimeError`（含阶段/位置/期望/实际/可行修正）。

### C-S2-05 许可、数据只读与固定 seed 新权重边界

- **COIL-20**：未发现专属许可说明或随包许可证（官方页面与 ZIP 内均无）；**不能认定有再分发权**。
- **COCO8 / COCO8-Seg**：文档标 CC BY 4.0，但 ZIP 内为 GPLv3，YAML 片段含 AGPL-3.0；只作本地只读测试，不认定有再分发权。记录见 `delivery-evidence/S2/data-research/sources.md`。
- **禁止入产物**：第三方图像、原始数据及其训练/派生权重、checkpoint 均不得进入仓库、wheel、模型包或发布物；不把任何第三方数据放入包或产品分发。
- **本期权重边界**：五类**仅用固定 seed 新生成的初始化权重**，不用现有或第三方派生权重；由仓外证据 helper 生成，记录 seed/源码/环境/命令。
- **日后复用**：复用任何已有权重或训练派生物须另行确认来源、使用与分发权；`--trusted` 只表示反序列化信任，**不表示获得分发权**；信任加载不授予任何权利。
- **数据只读**：真实数据仅本地只读；S2 不新增数据下载、不写回 `project/data/`、不把数据放进入库路径。

## 3. 只读模型包 v1

**每目录一个任务、一张自包含标准 ONNX 图、一个入口**。不解压、不联网、不执行包内代码。根文件 `manifest.json`、`checksums.json`；负载 `graphs/model.onnx`、按需 `resources/classes.json`、`verification/cases.json` 与其合成 PNG、参考张量、结果文件。

### C-MPKG-01 目录结构、文件闭集与只读语义

```text
<package-dir>/
  manifest.json
  checksums.json
  graphs/model.onnx
  resources/classes.json            # 前四类（分类/检测/分割/多任务）必须有；检索无此文件
  verification/cases.json
  verification/images/<case-id>.png # 仅新生成合成非方图黄金样例
  verification/<case-id>/input.f32le
  verification/<case-id>/raw/<output-name>.f32le
  verification/<case-id>/expected.json
```

- v1 样例目录布局以切片 1 实现为上述形式；`checksums.json` 必须覆盖包内除自身外所有文件（含 manifest、样例 PNG、参考张量与结果文件），任何新增/缺失/未登记文件均拒绝。
- 包内图副本清除/相对化嵌入的本机路径；不得依赖旧绝对路径；旧文件不回写。
- 移动目录后脱离原工程仍应运行；`load` 只读包内 manifest 与所引用的已验证负载，不通过外部路径找依赖或资源。
- 旧 `ExportResult` 与 `<output>.json` 仍独立有效，不要求将其放入新包；构建时核对共同字段、输出映射及检索 provenance；新包运行只读 manifest 和所引用负载。
- 包是可校验的只读数据，不是可执行插件机制；完整性摘要不是签名、来源信任或安全沙箱，不承诺抵御恶意模型/图的全部攻击面。

### C-MPKG-02 必填清单字段与身份摘要

**必填清单字段**：

| 必填清单字段 | 约定 |
|---|---|
| `kind`, `schema_version`, `task_type` | `kind` 为 `dvx_model_package`、`schema_version` 为整数 `1`、`task_type` 为下表（§6 `C-BLD-02`）精确任务名；包版本独立于模型、算法和库版本。未知版本、算法、必需能力或未定义字段拒绝；仅可选 `metadata` 可存不影响执行的备注。 |
| `model_id`, `weights_id`, `provenance` | 两个 ID 均为 `sha256:` 加 64 位小写十六进制。`model_id` 只绑定结构；`weights_id` 绑定完整参数及持久缓冲内容（含实际存在的训练头）。`provenance` 记录结构和权重摘要、范围、已解析配置/预处理指纹、工具版本、来源类型及使用限制；生成 seed 与复现命令由证据记录，不从纯权重猜测。检索另含 `provenance.legacy.s1r`，原样保存旧导出 `extra.provenance`，不把旧 `model_id` 提升到新顶层。 |
| `entries`, `bounds` | 键为 `predict` 或检索 `embed`；值含 `graph/opset/inputs/outputs/output_path_map`。每个张量声明实际名称、dtype、轴、shape、语义及必要的层号/头名/空间。输入单个 `image`，float32 `[B,3,S,S]`，`B:[1,4]`，`S` 固定；输出仅 B 变化。按名称与原路径绑定，不依赖字典顺序；图已知维度须一致，符号输出维通过实际逐批校验，不当作任意维度。 |
| `preprocess`, `postprocess` | 分别含算法 ID、整数版本 1、顺序、完整参数及图内/图外边界；下文数值、几何、阈值、类别/头映射及空值规则是规范，不允许 Python 类路径代替。 |
| `resources`, `dependencies` | 资源列表含用途与相对路径；前四类必须有有序类别资源；检索为空且必须明示特征空间、维度、L2、cosine。依赖声明本运行端版本、Python、平台/架构、ORT/provider、精度、NumPy、OpenCV 发行物及版本；不支持则明确拒绝，不自动安装。 |
| `checksums`, `verification` | 固定引用 `checksums.json`、`verification/cases.json`。前者列包内除自身外所有文件的相对路径、字节数及 SHA-256（含 manifest），不自引用；后者列样例 ID、输入、批次/路由、PT 预处理张量、逐名 raw 输出、最终结果和容差；张量可用小端 float32 连续二进制 + JSON 形状、轴、长度。仅合成可分发样例，无 pickle。 |

**摘要定义**：

- **结构摘要**按模型类型及排序后的 `[参数或缓冲名, 形状, dtype]` 表计算；**内容摘要**按同序名称、形状、dtype、CPU 连续张量字节计算；均复用 S1-R 规范化定义（`dvisionix/retrieval/pipeline.py` 的 `C-RET-05` 所引用实现；构建时从实际加载模型重算）。
- **检索身份等式**：设 `L = provenance.legacy.s1r`，须 `model_id = "sha256:" + L.model_structure_sha256`、`weights_id = "sha256:" + L.model_weights_sha256`、`L.model_id = L.model_type + ":" + L.model_weights_sha256`，与旧 sidecar 一致。
- 结构 ID 不替代配置或图指纹；同 seed 跨进程内容须一致，`.pt` 文件字节可不同（torch 容器元数据/zip 排列不稳定），**禁止把文件摘要当 `weights_id`**；禁止把结构摘要和内容摘要混用。

### C-MPKG-03 严格解析、路径安全与校验顺序

- **严格 JSON**：严格 UTF-8；拒绝重复键；拒绝 NaN/Infinity 与非有限数（含整型溢出等非有限表示）；数值/结构类型按清单字段严格校验（切片 1 实现要求固定结构中的 bool/int/float 精确匹配，如 `true` 不接受 `1`、`5` 不接受 `5.0`）。
- **路径**：文件路径用包根相对 POSIX 路径；拒绝绝对路径、盘符、反斜线、空段和 `.`/`..`、符号链接、越界、缺项、重复、未登记或非普通文件。包根与内部均不得含符号链接（切片 1 会拒绝根/父组件链接、目录/文件链接与 FIFO 等非普通文件）。
- **固定图路径**：`graphs/model.onnx`（切片 1 实现固定 `entries.*.graph == "graphs/model.onnx"`）；运行端只从该路径取已校验图字节建会话。
- **文件读取**：使用不跟随链接的方式打开并核对普通文件（切片 1 实现为 `O_NOFOLLOW`）；`load` 校验时读取包内全部文件字节并校验摘要；后续磁盘变化不得让已加载包悄悄改变语义。
- **校验顺序**：先校验清单结构、路径、完整文件集合与摘要，再校验资源、算法、依赖、图签名及执行结果；先本地结构化检查，再加载 ORT 会话核对实际签名，并在每次执行前后校验动态/固定轴、dtype 与有限性。
- **构包侧拒绝**：拒绝外部权重、非标准算子及插件；构建侧用 ONNX checker/标准域与版本检查，运行端用 ORT CPU 执行各自留证。
- **字段校验**：未知版本、未知任务、未知算法、必需能力缺失、未定义字段、未知入口、非法图名/形状/类表/资源路径、依赖不符均拒绝；`metadata` 是唯一可存放不影响执行的备注的可选字段。

### C-MPKG-04 资源、类别 JSON 与类别表规则

- **资源**：`resources` 为列表，每项含用途与相对路径；前四类必须有有序类别资源 `resources/classes.json`；检索的资源为空，且必须在清单中明示特征空间、维度、L2、cosine 约定。
- **类别 JSON 文件**：`--classes PATH` 的 UTF-8 JSON 与包内 `resources/classes.json` 同构。当前代表配置均无 `data.classes`；v1 分类、检测、分割、多任务一律显式提供，缺省拒绝；检索不需要类别，传入即错。
- **单表对象**：仅含 `classes`，例如分类 `{"classes":["a","b","c","d"]}`，检测/分割各 `{"classes":["a","b","c"]}`。
- **多任务**：仅含 `heads`，为按模型头顺序排列的数组，元素仅含 `name`、`classes`，例如 `{"heads":[{"name":"licence","classes":["a","b","c"]},{"name":"logo","classes":["x","y"]}]}`。
- **头映射**：头名与实际模型一一对应、顺序相同、不可缺/多/重复；每表均为非空字符串数组，拒绝空白及首尾空格；表内按大小写敏感精确比较，重名即拒绝，不自动去重；跨头可同名。
- **ID 与核对**：下标即零基 ID；长度须等于模型和实际输出 `C`；如配置另有确切类别表，逐名逐位交叉核对。禁猜测、重排、补名，未知键/类型或冲突均拒绝。
- **边界**：无第二来源时只能校验显式声明的结构，**不能声称验证了名称的真实含义**。

### C-MPKG-05 依赖声明与运行环境

- **运行端依赖集合**：标准库、NumPy、单个 OpenCV 发行物（`cv2`）、`onnxruntime`（CPU）及其声明的传递依赖；不得依赖 Pillow、torch、torchvision、`dvisionix`、`onnx` Python 包或训练配置。
- **清单声明**：`dependencies` 声明本运行端版本、Python、平台/架构、ORT/provider、精度、NumPy、OpenCV 发行物及版本；不支持则明确拒绝，不自动安装、不回落解释器/源码路径。
- **单一 OpenCV**：只允许清单声明的 OpenCV 发行物（`opencv-python-headless`）；任何已安装的其他 OpenCV 发行物（含同版本 GUI 版）在依赖阶段拒绝；不得同时安装两个 OpenCV wheel。
- **锁定清单**：`runtime/python/locks/linux-x86_64-cp311.txt` 给出本机实测锁定（精确版本 + 每个发行物 `--hash=sha256:...`；不含 GUI 版 OpenCV）；必须用 `--require-hashes` 安装验证。锁中 hash 为本机 wheel 的 SHA-256（来源见 `PROVENANCE.md`；未取得官方发布方摘要），只证明本机 wheelhouse 与锁一致。
- **干净环境**：独立 venv（不继承 site-packages）仅装本地独立 wheel 与锁定依赖；在仓外隔离执行；torch/torchvision/dvisionix/onnx/Pillow 不可导入且未加载；运行端只用 ORT `CPUExecutionProvider`。

### C-MPKG-06 校验样例、摘要与完整性

- **`checksums.json`**：固定引用；列包内除自身外所有文件的相对路径、字节数及 SHA-256（含 `manifest.json`），不自引用；文件集合必须与声明集合完全一致（缺项/未登记/重复/非普通文件拒绝）。
- **`verification/cases.json`**：固定引用；列样例 ID、输入、批次/路由、PT 预处理张量、逐名 raw 输出、最终结果和容差；张量可用小端 float32 连续二进制 + JSON 形状、轴、长度（切片 1 使用 `input.f32le`、`raw/<output-name>.f32le`、`expected.json`）；仅合成可分发样例，无 pickle；黄金样例输入为合成非方图 PNG。
- **`verify` 语义**：逐条执行非空包内黄金用例；全部通过才输出 `dvx_verification` 成功对象（见 `C-DVXR-06`）；失败诊断带用例 ID；不得仅调用旧 dummy `--verify`；黄金参考由构包侧 PT 生成、独立于运行端实现，不复用被测运行端逻辑。
- **摘要的边界**：SHA-256 只做完整性与可复现绑定，不提供真实性/来源信任/沙箱；完整性检查只发现不一致。

## 4. 独立运行端 `dvx_runtime` 与结果 schema v1

### C-DVXR-01 公共 API：`load` / `describe` / `run` / `predict` / `close`

| 对象 | 契约 |
|---|---|
| `dvx_runtime.load(package_dir)` | 校验包并创建 CPU ORT 会话；返回 `Session`（也可 `from dvx_runtime import Session` 按需加载）。根/内部不得含符号链接；包/清单/摘要/资源/算法/provenance/依赖/图签名任一失败抛 `DVXRuntimeError`。 |
| `s.describe()` | 返回清单副本（完整 manifest 对象；深拷贝，修改不污染会话）。 |
| `s.run(entry, named_tensors)` | 一批已预处理的具名 NumPy 张量进、具名原始 NumPy 张量出；**不**偷偷转换、归一化或解码。校验名称集合、`float32`、C 连续、形状 `[B,3,S,S]`、`B∈[1,4]`、有限值；输出同样检查名称、形状、dtype、有限值。`B=0` 非法；空请求用 `predict([])`。 |
| `s.predict(images, *, tasks=None, batch_size=4)` | 接受有序路径或 RGB uint8 HWC 三通道数组序列（不猜 BGR）；分批并保留末批，返回同序结果列表（`dvx_prediction`）。空序列返回 `[]` 且不执行图。`batch_size` 为整数 1–4、拒绝 `bool`。仅 `multi_task_classification` 可给 `tasks`（与输入等长的头名列表）；调用前校验全部名称及长度。 |
| `s.close()` | 幂等；关闭后执行报错。 |

- 结果 Python 对象只用内置 `dict/list/str/int/float`；raw 数组仅低层 `run` 返回。
- `predict` 的 `tasks`：仅多任务可给与输入等长的任务名列表；每个图恰一个头名、按整个请求对位，不广播、不按批重置；可重复头名；省略或 `None` 返回全部头；非多任务指定（含空列表）、未知头、单字符串代替列表、长度错误在推理前拒绝。
- **输出图签名与符号输出维（task-66 修复；`_session.py::_open_onnx_session`）**：`load` 核对输出名称集与 manifest 完全一致且唯一、`dtype=tensor(float)`、rank 与 manifest 一致、位置 0（batch）为非空符号字符串；非 batch 维上，图给具体整数时必须严格等于 manifest 声明常量；图给非空符号字符串时仅在该路线允许位置接受——`classification ()`、`multi_task_classification ()`、`retrieval (1)`、`detection (2,3)`、`segmentation (1,2,3)`（与构包器 `writer.py::symbolic_positions` 同一允许集，运行端不擅自放宽）。未知/缺失维（`None`/空串/非 int 或 str/bool）、允许集外符号位、fp16 等非 float dtype、rank 不符、改名或重复输出名均 fail-closed。符号维**不视为任意维度**：manifest 仍由 `C-MPKG-02` 固定为正整数，`run` 仍按 manifest 常量逐批核对实际输出形状（`stage=run`、`field=outputs.<name>`，错误与 hint 保留）。
- 版本：`dvx_runtime.__version__` 读取已安装发行物元数据；未安装（从源码树直接跑）给出可操作 `DVXRuntimeError`（切片 1 实现细化）。

### C-DVXR-02 错误模型 `DVXRuntimeError`

- Python 运行异常统一 `DVXRuntimeError`，提供阶段、入口/字段或样本位置、期望、实际、可行修正（`stage`/`entry`/`field`/`sample_index`/`expected`/`actual`/`hint`；`str()` 含全部上下文）。
- 可预期失败（包/清单/摘要/资源/算法/provenance/依赖/图/路由/校验/文件操作）都必须是 `DVXRuntimeError`；不得泄漏未包装的 `ImportError`/`OSError`/`OverflowError` 等原生异常（切片 1 实现细化：懒加载与文件/数值异常统一包装）。
- 失败时不得输出部分预测或成功报告；CLI 失败诊断只走 stderr。

### C-DVXR-03 共同预处理 `rgb_stretch/v1`

- **路径输入**：支持本机 PNG/JPEG，OpenCV `IMREAD_COLOR` 后 BGR→RGB；**数组输入**按 RGB 解释，不猜 BGR；读图失败、空尺寸、错误通道/dtype 拒绝。
- **拉伸**：uint8 直接 stretch 到整数 `(S,S)`，OpenCV `INTER_LINEAR` 的像素中心映射 `(dst+0.5)×src/dst_size−0.5`、边界复制及其 uint8 插值舍入，不启用额外抗锯齿。无 letterbox/pad/增强；分类及多任务同尺寸中心裁剪为恒等。
- **数值化**：转 FP32；普通任务乘 `scale=1/255`，检索按原实现除 `255.0`；再 `(x−mean)/std`；RGB 三元组从实际验证变换解析，`std` 正且有限；转连续 CHW、堆叠 NCHW。
- **几何元数据**：按图保留原 `(H,W)`、处理尺寸、`scale_hw=(S/H,S/W)`、零偏移。
- **实现绑定**：固定同构建 cv2 与黄金像素；禁止 Pillow 替换或近似插值静默通过；用实际图与逐段黄金张量验证（见 `C-S2-04`）。

### C-DVXR-04 结果 JSON schema v1 与五类 `result`

Python `predict` 和 CLI 同为列表，每图恰含以下七键（完整检测空结果示例）：

```json
[{"kind":"dvx_prediction","schema_version":1,"task_type":"detection","entry":"predict","index":0,"original_hw":[31,53],"result":{"boxes":[],"scores":[],"labels":[]}}]
```

- `kind` 为固定字符串 `dvx_prediction`，`schema_version` 为整数 `1`，`task_type` 为精确任务名，`entry` 仅检索为 `embed`、其余 `predict`。
- `index` 是全请求零基非负整数，`original_hw` 为两个正整数 `[原高,原宽]`。
- `result` 严格按下列示例键集，无额外字段、`null`、NaN/Inf 或类型占位；对象键顺序无意义，数组顺序有意义。
- 整数不接受布尔；浮点为有限 JSON number，保留 FP32 往返精度，禁止字符串数值或显示舍入。
- **此格式不是旧 `Results`**；raw 数组仅低层 `run` 返回。

**五种 `result` 示例与类型**（各行独立，仅示例值，不是固定模型输出）：

- 分类：`{"probs":[0.5,0.25,0.125,0.125],"topk":[{"id":0,"name":"a","score":0.5},{"id":1,"name":"b","score":0.25},{"id":2,"name":"c","score":0.125},{"id":3,"name":"d","score":0.125}]}`。`probs` 为 C 个 `[0,1]` 浮点数，和在下述容差内为 1；`topk` 长度 K，ID 为不重复整数、名称取表内对应字符串、分数为对应概率。
- 检测：`{"boxes":[[1.5,2.0,30.5,20.0]],"scores":[0.75],"labels":[2]}`。三数组等长 N；框为 N×4 浮点原图连续坐标、分数在 `[0,1]`，标签为表内整数 ID。N=0 只允许三个空数组，不返回虚构框。
- 分割：`{"mask":[[0,1,2],[2,1,0]]}` 对应 `original_hw=[2,3]`。H 行、每行 W 个表内整数 ID，`mask[y][x]`，不展平、不压缩，不用空数组表示全背景。
- 多任务：`{"heads":[{"name":"licence","probs":[0.5,0.375,0.125],"topk":[{"id":0,"name":"a","score":0.5},{"id":1,"name":"b","score":0.375},{"id":2,"name":"c","score":0.125}]},{"name":"logo","probs":[0.75,0.25],"topk":[{"id":0,"name":"x","score":0.75},{"id":1,"name":"y","score":0.25}]}]}`。`heads` 按类别文件顺序，元素为头名字符串和本头分类的两个字段；逐图选 `logo` 时列表只含第二个对象，未选头省略，不填空结果。
- 检索：`{"embedding":[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"feature_space":"object_space"}`。向量为 D 个有限浮点数，D 与清单一致（示例 D=32）；`feature_space` 是与包完全相同的非空字符串。L2 范数按 §3 容差与 1 比较，不合格报错；维度和范数不另设返回字段。

### C-DVXR-05 图外解码与后处理算法 v1

**五类代表路线与 `result`**（均禁下载；原始图与图外算法 v1）：

| 任务与代表路线 | 原始图输出 | 图外算法 v1、`result` |
|---|---|---|
| `classification`：分类 demo，`linear_classifier` + MobileNetV3 + `cls_head`，S=32、4 类 | `[B,C]` logits | `softmax_topk`：按类减最大值稳定 softmax；`probs` 为全表概率，`topk` 为 `{id,name,score}` 列表，降分再升 ID，K=min(5,C)。 |
| `detection`：检测 demo，`yolo` + sequential backbone + PANet + `yolo_head`，S=64、3 类 | `cls_i[B,C,h,w]`、`reg_i[B,4,h,w]` | `yolo_ltrb_nms`：规则见下。返回原图像素 `boxes`（连续 xyxy）、`scores`、`labels` 等长列表，零框为三个空列表。 |
| `segmentation`：分割 demo，`segmentation_model` + MiT + SegFormer head，S=64、3 类 | `[B,C,S,S]` logits | `semantic_argmax_nearest`：先按类 argmax（并列取最小 ID），后按 PyTorch nearest 语义 `floor(dst×src_size/dst_size)` 逐轴回原图；`mask` 为 H×W 整数类别图。不先缩放 logits，不新增背景或重映射 void，类别含义由表声明。 |
| `multi_task_classification`：沿用多任务模板 `multi_task_classifier` + MobileNetV3 + `licence` 3 类/`logo` 2 类，生成小配置 S=32 | `task=None` 一图输出两张 `[B,C_head]` logits | `routed_softmax_topk`：图外按每头独立类别表套用分类规则。`heads` 默认含全部头；指定逐样本任务时仅返回选中头，不补空虚拟头。未知头、长度错拒绝；不将字符串任务路由放进图。 |
| `retrieval`：S1-R `embedding_model`，MobileNetV3 + 选层/GAP + 投影 + L2，S=32、D=32 | 入口 `embed`，唯一 `embedding[B,D]` | `embedding_identity`：验证有限、维度和单位范数，返回 `embedding,feature_space`，不重复归一化，不出训练头、阈值或索引。验收端用同空间向量做余弦及按 `(-score,sample_id)` 固定排序对照。 |

**检测明确规则**：参数在构包时由真实 head strides `[4,8,16,32]`、解码器 `topk_per_level=1000`、配置 `task.score_threshold/iou_threshold/max_detections` 优先于 Predictor 缺省 `0.3/0.5/100` 确定，运行端不暗改。网格中心 `((x+0.5)s,(y+0.5)s)`，输出 l/t/r/b 直接乘 s，以中心减左上、加右下；不再激活回归。分类 sigmoid，按 `(y×w+x)×C+c` 展平，每层取 `min(1000,h×w×C)` 后保留 `score≥阈值`。合层、框裁到 `[0,S]`，空集直接返回；否则 `max_coord` 是**当前单图**裁剪后所有保留候选框全部四坐标的 FP32 最大值（非 S、非全批、非按类）。FP32 类别偏移 `label×(max_coord+1)` 后降分贪心 NMS，连续面积不加 1，IoU 分母加 `1e−8`，仅 `IoU>阈值` 抑制，截至上限。并列按层号再展平下标升序。最后对未偏移的框横纵各减零偏移、除对应缩放，裁至 `[0,W−1]`、`[0,H−1]`。

**稳定次键**：分类/多任务 Top-K 按分数降序、再按类别 ID 升序；检测候选按分数降序，同分按层号再按展平下标升序；分割 argmax 并列取最小 ID；检索向量排序验收按 `(-score, sample_id)`。实现必须与上述规范逐字一致。

### C-DVXR-06 独立 CLI、退出码与输出写盘

共同前缀 `python -m dvx_runtime`：

- 成功退出 `0`，stdout 仅一个 UTF-8 JSON 文档加换行（指定输出文件时例外，见下）。
- 语法错误、缺参数、非法 `--batch-size` 退出 `2`；包/依赖/执行/校验/路由/文件操作失败退出 `1`。
- 失败时 stdout 为空，诊断走 stderr，不输出部分预测或成功报告。
- 旧 CLI 行为与退出码不变（本契约不修改旧 CLI）。

| 子命令 | 契约 |
|---|---|
| `describe PACKAGE` | 加载校验成功后 stdout 为 `s.describe()` 对应的完整 manifest JSON 对象，不加包装。 |
| `verify PACKAGE` | 加载并逐个执行非空包内黄金用例；全部通过才向 stdout 写 `{"kind":"dvx_verification","schema_version":1,"passed":true,"case_count":2}`（其中 `case_count` 为实际正整数）；失败诊断包括用例 ID（如已进入用例）。 |
| `predict PACKAGE IMAGE... [--batch-size B] [--tasks NAME...] [--output PATH]` | 至少一个图像路径。默认 stdout 为 `C-DVXR-04` 的 JSON 列表；`--output` 是新文件路径（非格式开关），指定时 stdout 为空，在已存在的父目录内原子、不覆盖地写同一 JSON 文档；目标已存在或失败不改原件、不遗留半份文件。CLI 与 Python 的单批大小均默认 4，限整数 1–4，拒绝 `bool`。仅多任务可传 `--tasks`，对应 Python `tasks` 字符串列表，**每图恰好一个头名，按整个请求对位，不广播、不按批重置**；可重复头名；省略或 Python `None` 返回全部头。非多任务指定（含空列表）、未知头、单字符串代替列表、长度错误在推理前拒绝。 |

- `--tasks` 无值属缺参数（退出 2）；非多任务传 `--tasks`（含空列表）是路由错误（退出 1）；`--output` 父目录不存在、目标已存在/在包内、写入失败等均失败且不改原件、不遗留临时文件（切片 1 实现细化，已测试）。
- 运行端成功时 stderr 为空；构包器成功时 stdout 恰一行 JSON 摘要（见 §6 `C-BLD-01`）。

## 5. 支持失败/未验证项的区分

- **已通过（切片 1，执行者自测）**：分类/检索的构包→移位→干净无 torch venv `describe`/`verify`/`predict`/`--output` 闭环，运行端 **169 passed**、构包器 **82 passed**、主打包 **7 passed**、S1 定向回归 **55 passed**（task-61 独立复跑同值）；**不代表五类或最终验收通过**。
- **切片 1 补充审查已完成**：task-61 **PASS**（4 项 P2 与 6 项 P3 关闭；2 条 P3 建议交切片 2 收尾）；仅覆盖切片 1，**不替代 S2 最终验收**。
- **切片 2 实现与执行者自测（已交付，非最终验收）**：task-55 运行端补齐检测 `yolo_ltrb_nms`、分割 `semantic_argmax_nearest`、多任务 `routed_softmax_topk`（历史 **330 passed**，此前 194），ruff/black 通过；测试夹具扩到五类、新增 15 个「合法格式但值不符」ID 负例；修复 `_package.py` 缺失 `is_finite_number` 导入（原 detection 阈值校验抛 `NameError`）；`__main__.py` 未改。task-64 构包器三路线（检测/分割/多任务）测试补齐（新增 detection 29 / segmentation 14 / multi_task 16，历史 **142 passed**）+ 主打包 **7 passed**（合计历史 149 passed；构包链测试使用 **stub verify**）；修复 `detection_task_params` 对主库 `Config`（非 Mapping）的处理；`_run_runtime_verify` 对 `None`/不完整结果 fail-closed 并有测试；`tests/test_packaging.py` 反向断言改为只解析 **METADATA 头** `Requires-Dist`/`Provides-Dist`（PEP 503 规范化），保留全部 wheel/sdist 路径与文件反向断言。
- **task-65 提前审查 → 修复 → task-69 差异复审（2026-12-31）**：切片 2 提前独立审查 task-65 结论 **NEEDS_CHANGES**（1 项已复现 P1：真实 segmentation 包 `load` 拒绝符号输出维；3 项 P3：构包器阈值巨大整数原生 `OverflowError`、运行端 YOLO 测试区分力缺口、运行端门禁文档命令不可执行）；无 P0/P2。修复链：**task-66**（运行端 `_session.py` 接受路线允许的符号输出维并保留 `run` 逐批核对；运行端 **330 → 343 passed**，+13，`test_runtime_validation.py` 223→236；真实 task-59 segmentation 包用当前 `src` 实测 load/verify/predict 通过）；**task-67**（`profiles.py`/`writer.py` 对 `±10**400` 的检测 score/iou 阈值抛结构化 `BuildError`，CLI exit 1/stdout 空/无输出；构包器 **142 → 192 passed**，+50）；**task-68**（`runtime/python/tests/test_runtime_yolo.py` 18 例；修正 T-68a 预期，新增 T-68b `test_clip_to_S_before_nms_changes_suppression` 与 T-68c `test_batch_samples_use_per_image_max_coord_for_class_offsets`；全套 **351 passed**；变异探针打掉 no-clip 与 `shared_prev_max_coord`；`offset_without_plus_one`/`max_coord_is_size` 为契约结构性等价、外部不可观测，如实记录；未改 `src/**`）。**task-69 差异复审结论：PASS（仅 task-66/67 修复范围，无新 P0/P1/P2）**；task-68 未纳入该 PASS，由其自身证据覆盖。task-65 的 P3-3（运行端 pytest 命令在项目 conda Python 抛 `[environment]`）由 task-70 修复为可实跑命令并在报告留证。
- **独立 PT 参考（task-63，已完成校验）**：五类固定 seed=7 新权重、合成非方图输入与独立 PT 预处理/raw/图外解码参考已落盘；`validate_reference.py` rc=0、11 个固定 raw 手算边界用例通过；PT 与独立 NumPy/cv2 预处理逐位相等、raw 容差内一致、离散严格；唯一严格顺序差异为 `img_01` 的 PT 阶段 FP32 精确同分，按 `C-S2-04` 规范次键重放记录；证据 `delivery-evidence/S2/implementation/integration/reference/REPORT.md`。**未构包、未导入 `dvx_runtime`/ORT、未做 PT↔ORT 逐阶段对照**。
- **真实五类干净环境集成（task-59，已完成并留证，非最终验收）**：最终 wheel `dvx_runtime-0.1.0-py3-none-any.whl` SHA-256 `05f120353e0ca08d9d678c765735d34208402643711c755cf3cb0edc21243692`（81534 B），由当前 `runtime/python` 源码重建；干净 venv `venv-clean-final`（Python 3.11.17；numpy 2.4.6、onnxruntime 1.31.0、`opencv-python-headless` 5.0.0.93，无 GUI OpenCV；torch/torchvision/dvisionix/onnx/PIL 不可发现亦未加载）；7 个真实包（classification/detection/detection-explicit/detection-empty/segmentation/multi_task_classification/retrieval）由正式构包器构建、`verified: true`、移动前后 tree 不变；PT↔ORT **7/7**（raw 最大差 0 / 2.98e-8（detection、detection-explicit、detection-empty）/ 2.46e-7（segmentation），结果最大差 3.81e-6（detection/explicit），其余 0；B=1..4、五图 4+1、空序列/空检测、分割 mask 还原、多任务 4 路由 + mixed B=2、检索范数/余弦/Top-3、8 张真实图 B=1 vs B=4 差 0）；golden `input.f32le` 与 PT 预处理逐字节相等 **7/7**；CLI `python -I -m dvx_runtime` **7/7**；拒绝矩阵运行端 **78/78**、构包器 **14/14**；性能仅观测（冷启动 P50 263.6–320.3 ms、run B4 P50 2.28–7.77 ms、predict5 B4 P50 4.99–44.64 ms、吞吐 112.0–1001.4 图/s、冷峰值 RSS P50 101.9–134.8 MB）。证据 `delivery-evidence/S2/implementation/integration/task-59/REPORT.md`；**未验证项见其 §What I did not verify**（真实图仅运行端 B=1/B=4 smoke、运行端预处理中间张量无公开导出入口、detection tie 完整候选重放沿用 task-63、性能仅一次本机观测且无门槛、拒绝矩阵代表性非穷举、未重跑 task-66/67/68 套件等）。
- **未验证/待处理边界**：**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，结论 PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`）**；**P3 处置（lead 记录）**：P3-1 接受（task-59 `builder.s2_package_tools_dir` 摘要含 `__pycache__/*.pyc`（`file_count=10`）；纯 5 源文件摘要不同，见 reviewer-6 `logs/12-evidence-digest-pycache.txt`；不修改旧 task-59 证据以保持哈希链与已验收快照；当前工作树 S2 生成缓存已清理，`git status` 不变）；P3-2 接受（task-59 最终 wheel `05f12035…3692` 的 METADATA 长描述由构建时（2026-12-31 22:04）README 生成，含 330/142 与「task-65 进行中」历史数字；其源码 16 个文件与当前 `runtime/python` 逐文件一致，运行行为/依赖/证据不受影响；发布/对外分发前若获授权从最终 `runtime/python` 重建 wheel 并更新哈希/证据）；P3-3 已由 task-72 时效更新关闭；task-69 仅复审 task-66/67 修复范围（不含 task-68）且未独立复核 task-59 证据（历史记录；task-71 已独立复核 task-59 证据与 task-68 修复）；Windows/C++/GPU/TensorRT/低精度/动态 H/W/性能门槛/完整 AC-07；真实第三方图 PT/ORT 重算、并发/断电发布压力、完整 `tests/` 全量/覆盖率/CI。
- **未验证即不支持**：任何平台、精度、任务、参数或输入类型不在 `C-S2-02`/`C-S2-03` 明示范围内，一律按「不支持/未验证」处理，不得由本契约推断支持。

## 6. 构包器、权重信任与五类路线

### C-BLD-01 公共 CLI 与输出/退出码协议

调用形式：

```bash
python tools/build_model_package.py --config CFG --checkpoint PT --output NEW_DIR [--classes PATH] [--trusted]
```

- **参数**：`--config`/`--checkpoint`/`--output` 必填；前四类 `--classes` 必填，检索禁传；`--trusted` 仅用于完整 Trainer checkpoint。先校验能力和参数；通过公开 `build_model` 和现有 ONNX 导出器（trace、标准 opset 17、动态 batch、raw forward；检索必须 `export.entry: embed`）。
- **图输入名**：五类均显式指定 `ONNXExporter.export(..., input_names=["image"])` 或经验证的等价方式，实际图、动态轴、构包导出记录与清单必须同名；**不能**把旧 CLI 前四类的 `input` 只在清单改名。旧 CLI 默认不变。
- **不生成/训练**：构包器只消费权重，不生成或训练；默认纯权重安全加载（`weights_only=True`），完整 Trainer checkpoint 仅显式 `--trusted`，严格匹配。反序列化信任不表示获得分发权。
- **不做的事**：不自动导入插件、不下载预训练权重、不由裸 ONNX 或旧 sidecar 猜包、不写旧 sidecar/不修改旧导出。
- **输出协议（切片 1 已实现并测试）**：成功退出 `0`，stdout 恰一行 JSON 摘要且 `verified=true`；argparse 参数错误退出 `2`；构包/验证/发布失败退出 `1`，stdout 为空、诊断只写 stderr；构包期间库日志改道 stderr。
- **运行端绑定（task-56 P2 裁决，已批准）**：构包器在发布前用受控干净解释器执行 `python -I -B -m dvx_runtime verify <staging>`，只认绝对路径环境变量 `DVX_RUNTIME_PYTHON`（不读配置/包内路径、不增加公共 CLI 参数、不回落解释器/源码路径）；探测干净运行 venv（已安装同版本 `dvx-runtime` wheel、无 torch/torchvision/dvisionix/onnx/PIL、无 GUI OpenCV）；缺失/不符即拒绝而非跳过。
- **输出目录**：必须是新目录（父目录已存在）；拒绝覆盖（含空目录）；失败不创建正式包、不遗留可误用 staging；成功才一次性发布（切片 1 用 no-replace 原子重命名 `renameat2(RENAME_NOREPLACE)`，并以摘要/自测确认）。

### C-BLD-02 五类代表路线与路线校验

| `task_type` | 代表路线（构建配置） | `S` / 类别 | 入口 | 原始输出 |
|---|---|---|---|---|
| `classification` | `linear_classifier` + MobileNetV3 + `cls_head`（分类 demo） | S=32 / 4 类 | `predict` | `[B,C]` logits |
| `detection` | `yolo` + sequential backbone + PANet + `yolo_head`（检测 demo） | S=64 / 3 类 | `predict` | `cls_i[B,C,h,w]`、`reg_i[B,4,h,w]` |
| `segmentation` | `segmentation_model` + MiT + SegFormer head（分割 demo） | S=64 / 3 类 | `predict` | `[B,C,S,S]` logits |
| `multi_task_classification` | `multi_task_classifier` + MobileNetV3 + `licence` 3 类/`logo` 2 类（多任务模板派生小配置） | S=32 | `predict` | 每头 `[B,C_head]` logits；`task=None` 出全部头 |
| `retrieval` | S1-R `embedding_model`（MobileNetV3 + 选层/GAP + 投影 + L2；S1-R 配置） | S=32 / D=32 | `embed` | 唯一 `embedding[B,D]`；须 `export.entry: embed` |

- 构包器只接受上述五种代表路线签名（任务名 + 模型类型 + 骨干/头类型 + 检索精确 `export.entry: embed`）；拒绝外部扩展、预训练/下载语义、非检索 `embedding_model` 绕过、缺少多任务头或非 `cls_head` 头、非法检索入口等。
- 不自动下载/加载预训练权重；不做额外训练；不使用与示例不同的非代表检测器/骨干变体（如把 YOLO 名称泛化到 v9/v10）。
- 类别文件校验见 `C-MPKG-04`；`--classes` 对前四类必填、检索禁传。

### C-BLD-03 权重信任、provenance 与固定 seed 新权重

- **信任边界**：默认只接受纯权重 `state_dict` 安全加载（`weights_only=True`）；完整 Trainer checkpoint 仅在显式 `--trusted` 下按严格结构读取；不匹配/多余字段/缺键/非法封装拒绝；信任加载只表示允许反序列化，**不授予分发权**。
- **摘要来源**：构包时从实际加载模型重算结构/内容摘要并按 `C-MPKG-02` 写入 `model_id`/`weights_id`；不得使用 `.pt` 文件字节摘要；检索满足 `C-MPKG-02` 的三个身份等式并原样保留 `provenance.legacy.s1r`。
- **provenance**：记录结构/权重摘要、范围、已解析配置/预处理指纹、工具版本、来源类型及使用限制；生成 seed 与复现命令由证据记录（`delivery-evidence/S2/contract/feasibility/feasibility.md`），不从纯权重猜测；`weights_scope` 等实现字段不得替代语义边界。
- **本期权重**：只用固定 seed（seed=7，Python/NumPy/torch）新生成的初始化权重；不用现有或第三方派生权重；不训练。
- **license 边界**：见 `C-S2-05`。

### C-BLD-04 构包流程、校验与失败边界

1. **前置校验**：配置/路线/能力/参数/类表/输出目录约束；缺参/缺类表/检索传类表/未实现路线/输出已存在/父目录不存在等前置拒绝（不产生输出、不启动导出）。
2. **权重与摘要**：按 `C-BLD-03` 加载权重并重算身份摘要；缺失/不安全/结构不匹配拒绝。
3. **导出**：调用公开 `build_model` 与现有 `ONNXExporter`（trace、opset 17、动态 batch、raw forward、`input_names=["image"]`；检索 `export.entry: embed`）；构包侧硬检查图签名/动态轴/输入名/输出名与输出映射；清除/相对化本机路径；不写回旧图/sidecar。
4. **样例与清单**：用构包器生成合成非方图黄金输入与 PT 预处理张量/raw/最终结果（容差见 `C-S2-04`）；写资源/类别文件/样例、`manifest.json`、`checksums.json`；`checksums` 覆盖除自身外全部文件。
5. **自测与发布**：在 staging 临时目录完成校验，并以 `C-BLD-01` 的干净运行端绑定执行 `dvx_runtime verify`；全部通过后才把 staging 发布到 `NEW_DIR`（拒绝覆盖）；失败清理 staging、不产生正式包/不遗留半成品/不写旧文件。
6. **不在构包器内**：训练/微调、下载数据或权重、自动导入插件、执行包内代码、改动 `dvisionix` 旧路径或主包依赖、读取旧绝对路径作为运行依赖。

**已知边界（task-67，如实记录）**：

- 检测 `score_threshold`/`iou_threshold` 为 YAML 可解析巨大整数（如 `±10**400`）时：`profiles.detection_task_params` 抛结构化 `BuildError`（`stage=route`、`field=task.<name>`、`expected='number in [0.0, 1.0]'`），`writer._build_detection_postprocess_params` 抛结构化 `BuildError`（`stage=manifest`、`field=postprocess.params.<name>`、`expected='finite number in [0, 1]'`），CLI exit 1、stdout 空、无输出目录/staging、无 `OverflowError`/traceback；合法值语义不变（默认 0.3/0.5/100、配置优先、`[0,1]` 闭区间）。
- **相邻未修点（不在 task-67 范围）**：`writer.build_preprocess_block` 直接调用方传入巨大整数 `mean/std` 时仍抛原生 `OverflowError`；真实构包链中 `export_plan.validate_capabilities` 已把 `data.mean/std` 巨大整数包装为结构化 `BuildError(stage=capabilities, field=data)`，CLI 不可达该原生异常（`env -u DVX_RUNTIME_PYTHON` 时更早停在 `[runtime]` 绑定错误）。
- `max_detections`/`topk_per_level`/`strides` 的巨大整数维持既有正整数接受语义（不触 `float`、不抛错）；本契约不为它们新增范围上限。

## 7. 未验证项与边界（不得当作已通过）

- **平台**：仅 Linux x86-64、CPython 3.11（本机 3.11.17）、CPU FP32 实测；未验证 Windows/macOS、其他架构、其他 Python 3.11 补丁版本、GPU/CUDA/TensorRT、低精度、性能/RSS。
- **任务**：切片 1（`classification`/`retrieval`）端到端（task-61 补充审查 PASS，仅切片 1）；切片 2（`detection`/`segmentation`/`multi_task_classification`）实现、执行者自测与修复闭环（运行端 **351 passed**；构包器 **192 passed** + 主打包 **7 passed**；task-65 NEEDS_CHANGES → task-66/67/68 修复 → task-69 PASS（仅 task-66/67 范围））；真实五类干净环境证据 task-59 已完成（7 个真实包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14；见 §5）。**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，结论 PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置；报告 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`）**；执行者自测、审查修复复审、可行性探针或契约本身不构成最终验收。
- **真实环境负例**：未真实安装“GUI+headless 两个 OpenCV wheel”或真实缺 cv2/numpy/ort 的环境；这类由测试模拟（元数据/导入屏蔽）；切片 1 的干净 venv 为真实 `--require-hashes` 从零安装并探测；task-59 的干净 venv `venv-clean-final` 以 `--require-hashes` 安装锁依赖与最终 wheel，并实际探测 torch/torchvision/dvisionix/onnx/PIL 不可发现且未加载（见 §5 与 task-59 报告）。
- **并发/原子发布**：未做两个 builder 并发写同一目标、并发 `--output`、断电等压力测试；已验证目标已存在拒绝、失败清理、staging 不残留、正常路径原子 no-replace 发布。
- **数值对照数据**：PT/ORT 分段对照使用构包器生成的合成非方图（task-59：7 个真实包、golden 逐字节 7/7、PT↔ORT 7/7）；独立 PT 参考 task-63 已用合成非方图完成参考侧校验（11 边界用例）；task-59 的 8 张真实图（COCO8 4 + COIL-20 4）只做运行端 B=1 vs B=4/`original_hw`/包内无真实图字节 smoke，**未为真实图重算 PT 预处理/raw/结果**；真实图未写入仓库/wheel/包；未验证真实数据集/训练效果。
- **task-59 的限制与相邻未修点**：运行端预处理中间张量无公开导出入口（外部 reference 图片的“运行端预处理 vs PT”未单独导出逐值比较；由 `verify` 包内合成图逐值 + `predict` 整链结果对照证明）；detection tie 完整候选重放沿用 task-63 `reference/tie-analysis.json`（本样例 ORT 两分数非位精确相等，运行端位相等并列规则未被该样例触发；输出顺序/boxes 与规范期望一致）；性能仅一次本机观测、无统计显著性/长稳/并发/泄漏验证；拒绝矩阵代表性非穷举；其他平台/精度/任务未验证；`writer.build_preprocess_block` 直接传入巨大 mean/std 的原生 `OverflowError` 相邻未修点见 §6。
- **task-68 等价性说明**：`offset_without_plus_one`（偏移 `label*max_coord`）与 `max_coord_is_size`（`max_coord=S`）在契约下为结构性等价、外部不可观测（裁剪后坐标 ∈ `[0,max_coord]`、跨类偏移差 ≥1 使跨类交集恒为 0、同类平移不变、最终输出未偏移框）；`globalmax`/`cliplater` 在既有用例上输出相同。这些变体下 18 例全绿不构成测试缺陷；已被打掉的变异是 no-clip 与 `shared_prev_max_coord`。若未来契约改变裁剪/偏移/输出语义，需重新评估这些等价性。
- **trusted 封装**：切片 1 正例使用同批新权重本地封装；未验证真实 `Trainer` 产出的完整 checkpoint 格式；`--trusted` 不授予分发权。
- **主测试全量**：切片 1 证据仅运行端/构包器/主打包/S1 定向回归与静态门禁；未运行整个 `tests/` 全量、覆盖率或完整 CI（由后续任务/负责人决定；不隐式改 CI）。
- **包校验/攻击面**：覆盖路径/链接/文件集/摘要/严格 JSON/类表/依赖/图签名/样例/metadata/provenance 参数化负例，未做穷尽式对抗组合包/模糊测试。
- **构包器环境探测**：用假解释器测试协议与脏环境拒绝；真实干净 venv 正例通过；未实测“真实安装了 torch 的脏解释器”被探测拒绝（由假解释器输出等价模拟）。
- **verify/expected 生成**：`expected` 来自构包器 PT 参考（独立于运行端实现）；未验证第三方独立实现或外部 PT 导出的逐位一致性。
- **S2 最终验收**：切片 2 提前独立审查 task-65 为 **NEEDS_CHANGES**（1 P1 + 3 P3），P1/P3-1/P3-2 已由 task-66/67/68 修复、P3-3 由 task-70 修复，task-69 差异复审 **PASS（仅 task-66/67 范围）**；task-68 未纳入该 PASS（自身证据覆盖）；真实五类干净环境集成 task-59 已完成；切片 1 补充审查 task-61 已完成 PASS（仅切片 1）；独立 PT 参考 task-63 已完成参考侧校验（未执行包/ORT）；task-60 与 task-70 文档/清单/门禁收尾由执行者完成；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置）**；**不宣称 S2 完成、完整 AC-07 或可发布**；全部改动已提交并随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）。
- **旧路径回归**：旧导出/sidecar/Results/CLI/检索/授权/官方配置/打包/文档/清单门禁在切片 1 仅做了定向回归与静态门禁；切片 2 已跑 `tests/test_packaging.py` **7 passed**（结构化反向断言）；task-60 复跑文档/清单/分层门禁与新增 `check_docs` ID 测试；task-70 复跑 `check_docs`（0 错误）、`check_layering`（215/6/22/0）、`gen_docs_inventory --check`（550 行通过）、`test_check_docs_ids.py` + `test_check_docs_stale_claims.py`（**21 passed**）、运行端 pytest（**351 passed**）与 ruff/black（主树 431 / 运行端 27 files unchanged），均通过；**未运行 `tests/` 全量/覆盖率/CI**；最终由独立验收复核。

## 8. 错误、降级与兼容性

- **错误**：运行端预期失败统一 `DVXRuntimeError`（阶段/入口/字段/样本位置/期望/实际/可行修正）；CLI 失败时 stdout 为空、诊断 stderr；退出码成功 0、执行/语义 1、用法 2。构包器成功 0、参数 2、构包/验证/发布失败 1。
- **依赖缺失**：运行端明确拒绝（依赖阶段 `DVXRuntimeError`、CLI 退出 1），不自动安装/不回落解释器；构包器缺干净运行端绑定即拒绝（不跳过 verify）。
- **不做静默降级**：不把未知任务/算法/入口降级为猜测；不把校验失败当作通过；不把 `--trusted` 当分发授权；不把缺失依赖当可选跳过。
- **兼容**：模型包 `schema_version: 1` 与结果 `schema_version: 1` 独立于主库版本和主包发布流程；旧 `ExportResult`/`<output>.json`、`Results`、旧 CLI、旧检索、训练/数据/授权语义保持；旧导出文件不回写、不迁移。
- **版本策略**：破坏性变更须新 ADR + 版本与迁移说明；本契约不授权发布或主版本变更；S2 范围外需求另审。
- **回退**：未改动旧路径，回退只需移除/卸载独立 `dvx-runtime` 与新增构包器/运行端及对应证据/文档增量；旧功能无需迁移；回退后不得继续声称 S2 能力。

## 9. 与 inventory 的一致性

- `python tools/gen_docs_inventory.py` 自动生成 `_inventory.md`（注册表/包级公开导出/`tools/*.py` CLI 参数/异常/schema/测试口径），`--check` 校验漂移；本契约的 CLI 参数（`tools/build_model_package.py`）在重新生成后进入清单。切片 1 交付后清单因新增测试/CLI 漂移，task-62 已刷新（记录见 `delivery-evidence/S2/docs/body/REPORT.md`）；切片 2 的增量由 task-60 用生成器重新生成（**不手改生成事实**）；task-70 最终同步时再次由 `tools/gen_docs_inventory.py` 刷新（未改代码/测试，生成结果为 550 行、测试静态口径 181/1841/154，与 task-60 后一致），`gen_docs_inventory.py --check` 通过（记录与实测输出见 `delivery-evidence/S2/docs/closeout/REPORT.md`、`logs/inventory-check-after.txt` 与 `delivery-evidence/S2/docs/final-sync/logs/inventory-refresh.txt`、`inventory-check.txt`）；task-72 验收后回填（仅文档/生成清单/证据）再次由生成器刷新 `_inventory.md` 并 `--check` 通过（记录见 `delivery-evidence/S2/docs/final-backfill/logs/inventory-refresh.txt`、`inventory-check.txt`）。
- **已知边界**：生成器扫描 `dvisionix/**`、`tools/*.py` 与 `tests/test_*.py`，**不扫描独立发行物 `runtime/python/`**；因此 `dvx_runtime` 的公共 API/CLI/结果 schema 由本文件 `C-DVXR-*` 条目人工维护，`runtime/python/tests` 也不计入 `tests/` 统计。当前 **没有**「inventory 条目 → 契约文档覆盖」的机器校验（`BUG-075` open），也没有对独立运行端的自动覆盖检查；本契约的覆盖只能由评审/测试核对。后续是否扩展生成器由负责人另行决定，不在本任务隐式改 CI/脚本。
- **C-ID 格式与门禁**：每条 `C-XXX-NN` 以标题定义一次；`check_docs.py` 的 C-ID 正则已由 task-60 按 lead 决策统一为 `C-[A-Z][A-Z0-9]*-\d{2}`（`ID_PATTERNS` 与两处定义/引用正则一致），因此含数字域名的 `C-S2-01`…`C-S2-05` 与 `C-MPKG-*`/`C-DVXR-*`/`C-BLD-*` 共 **21** 条 C-ID 均由 `check_docs` 索引并校验引用（全仓稳定 ID 实测 **414**、未知引用 0；修复只新增匹配 `C-S2-01`…`C-S2-05`，无其他误匹配）。回归测试 `tests/test_tools/test_check_docs_ids.py` 覆盖 `C-S2-01`…`C-S2-05` 定义/引用、未知编号 `C-S2-NN` 引用报错与重复定义报错；未改生成器，未改已批准契约条目命名。

## 10. 关联

- **决策**：[ADR-0021](../decisions/0021-model-package-runtime.md)（S2 公共方案、OpenCV headless 偏差、干净环境/锁、许可与权重边界）。
- **契约**：[08-export.md](08-export.md)（旧导出/sidecar 不变）、[10-retrieval.md](10-retrieval.md)（S1-R 向量与 provenance）、[07-inference.md](07-inference.md)（旧 PyTorch 推理不变）、[09-tools-cli.md](09-tools-cli.md)（旧 CLI 不变）。
- **用户指南**：[13-export-deployment.md](../guides/13-export-deployment.md)（S2 独立运行端用法与边界）、[12-inference.md](../guides/12-inference.md)、[16-retrieval.md](../guides/16-retrieval.md)。
- **状态与边界**：[status.md](../todo/status.md) §3.7、[unimplemented.md](../todo/unimplemented.md) `LIM-024`、[roadmap.md](../todo/roadmap.md) `RM-v2.2-01`、[CHANGELOG.md](../../CHANGELOG.md) `[2.1.0]`。
- **依据与证据**：仓外 `S2-CONTRACT-REVIEW.md`（2026-12-31 批准）、`DELIVERY-PLAN.md`、`delivery-evidence/S2/contract/feasibility/feasibility.md`、`delivery-evidence/S2/implementation/slice1/REPORT.md`、`delivery-evidence/S2/implementation/slice2/runtime/REPORT.md`、`delivery-evidence/S2/implementation/slice2/builder/REPORT.md`、`delivery-evidence/S2/implementation/slice2/runtime-fix/symbolic-output/REPORT.md`（task-66）、`delivery-evidence/S2/implementation/slice2/builder-fix/task-67/REPORT.md`、`delivery-evidence/S2/implementation/slice2/runtime-fix/yolo-tests/REPORT.md`（task-68）、`delivery-evidence/S2/implementation/integration/reference/REPORT.md`、`delivery-evidence/S2/implementation/integration/task-59/REPORT.md`、`delivery-evidence/S2/clean-env/`、`delivery-evidence/S2/data-research/sources.md`、`delivery-evidence/S2/review/slice1-runtime-early/task-58-runtime-early-review.md`、`delivery-evidence/S2/review/slice1-supplement/task-61-review.md`（切片 1 补充审查 PASS）、`delivery-evidence/S2/review/slice2/task-65-slice2-review.md`（NEEDS_CHANGES）、`delivery-evidence/S2/review/slice2-fix/task-69-fix-rereview.md`（PASS，仅 task-66/67 范围）、`delivery-evidence/S2/docs/body/REPORT.md`、`delivery-evidence/S2/docs/closeout/REPORT.md`、`delivery-evidence/S2/docs/final-sync/REPORT.md`（task-70 最终同步）、`delivery-evidence/S2/review/final/task-71-s2-final-review.md`（task-71 最终独立验收 PASS）、`delivery-evidence/S2/docs/final-backfill/REPORT.md`（task-72 验收后回填与 P3 处置记录）。
- **后续**：**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，结论 PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`）**；task-70 文档/门禁最终同步与 task-72 验收后回填（P3 处置记录、工作树 S2 缓存清理、`_inventory.md` 刷新与门禁复跑）由执行者完成；切片 2（task-55/task-64）实现与自测、task-65 审查、task-66/67/68 修复、task-69 差异复审、task-59 五类集成证据、task-60 文档收尾均已完成（task-68 未纳入 task-69 的 PASS，由 task-71 独立复核）；切片 1 补充审查 task-61 已完成 PASS（仅切片 1）；全部改动已提交并随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）；S3/S4 不启动（S3/S4 数据待确认）；发布/对外分发另行授权（若授权，发布前按 P3-2 从最终 `runtime/python` 重建 wheel 并更新哈希/证据）。
