# 路线图（Roadmap）

> 状态: 生效（P2 建立；每个里程碑开始/结束时更新状态与验收结论）
> 受众: maintainer / agent
> 更新触发: 每次发布、里程碑范围/排期调整、某条 RM 完成或取消时；发布时与 `status.md`/`CHANGELOG.md` 对齐
> 相关: [README.md](README.md)、[bugs.md](bugs.md)、[tech-debt.md](tech-debt.md)、[unimplemented.md](unimplemented.md)、[status.md](status.md)、[real-data-audit.md](real-data-audit.md)、[legacy-codeplan.md](../archive/legacy-codeplan.md)（第六章原文，历史快照）

## 0. 使用说明

> **本地发布记录（2026-12-29 v2.0.3；2027-01-01 v2.1.0）**：S0、S1-M/D/T/R 与原 v2.1 候选的 P2 18 条已提前随 v2.0.3 本地发布（2026-12-29；annotated tag `v2.0.3`；未 push、未上传 PyPI/GitHub）。**v2.1.0 已本地发布（2027-01-01，仅 S2 获批范围）**；原 v2.1 规划的真实数据治理与 `RM-v2.1-09` 评估方法学/baseline 仍暂缓、未完成，不满足完整 v2.1 发布门禁，对外发布另行授权；**S2（模型包/独立 Python ORT）自 2026-12-31 起实施；已随 v2.1.0 本地发布**：切片 1（分类/检索）已实现并自测、补充审查 task-61 PASS（仅切片 1，不替代最终验收）；切片 2（检测/分割/多任务）实现与执行者自测已交付（运行端 **351 passed**（task-68 后；历史 task-55 330、task-66 343）；构包器 **192 passed**（task-67 后；历史 task-64 142）+ 主打包 **7 passed**，构包链测试用 stub verify），切片 2 提前独立审查 task-65 **NEEDS_CHANGES**（1 P1 + 3 P3）→ task-66/67/68 修复 → task-69 差异复审 **PASS（仅 task-66/67 范围）**，P3-3 由 task-70 修复；独立 PT 参考 task-63 已完成校验（校验 passed、11 边界用例 passed；旧 PT 一处 FP32 同分顺序差异按契约记录）；真实五类干净环境集成 task-59 **已完成**（最终 wheel `05f12035…3692`、7 个真实包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14、性能仅观测；未验证项见报告）；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置）（**已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）**）；S3–S5 未启动、暂缓决定不变。详见 [status.md](status.md) §3.7、[ADR-0021](../decisions/0021-model-package-runtime.md) 与 [CHANGELOG.md](../../CHANGELOG.md)。

> **交接入口（2026-12-28）**：[需求基线](../requirements.md) → [目标架构、工作包与退出证据](../architecture/05-next-stage.md)。从 S0 和 S1 检索闭环开始规划，S2 先验证独立 Python ORT，S3/S4 不受原生端阻塞，S5 C++ 暂缓实施。下文的条件项和排除项反映原排期；工作包不是发布版本，不改变既有里程碑、暂缓决定或完成状态。

- **ID 规则**：`RM-<里程碑>-<序号>`（如 `RM-v2.0.2-01`）。**只追加不复用**；条目完成后保留并标 `done`，不删除（历史可追溯）。
- **条目字段**：目标（为什么做）/ 范围（包含哪些 BUG/LIM/TD）/ 验收标准（可执行判定）/ 依赖 BUG / 优先级 / 预估（人日，粗粒度）。
- **数字规则**：本文件不写测试数、覆盖率、组件数等现状数字，统一链 `docs/todo/status.md`。
- **优先级**：`P0`（阻断发布/正确性）、`P1`（版本核心目标）、`P2`（可延后）。里程碑级优先级取其最高依赖项。
- **预估口径**：按单维护者、含测试与文档同步估算；仅供排期参考，不是承诺日期。
- **与 BUG/TD/LIM 的关系**：路线图决定「什么时候修」；条目详情在各自清单，本文件只引用 ID 与范围，不复制缺陷描述。

## 1. 里程碑总览

| 里程碑 | ID 前缀 | 周期 | 优先级 | 主题 | 状态 |
|---|---|---|---|---|---|
| v2.0.2 正确性收口 | `RM-v2.0.2-xx` | 2–3 周 | P0 | P0 全修 + 高优 P1；**不加新功能** | **done/released（2026-12-14）** — P0 10 + P1 17 全 fixed（另有 10 条 v2.1 P1 提前纳入）；版本号/CHANGELOG/发布门禁（release `verify` job）已完成 |
| v2.1 真实数据可信度 | `RM-v2.1-xx` | 6–8 周 | P1 | 泄漏/伪标签/指标口径/模型正确性/评估方法学 | in_progress/**暂缓（用户 2026-12-15）**：**代码修复范围完成**（19 条 P1 已随 v2.0.2 发布 + 18 条 P2 已 fixed 并提前随 v2.0.3 本地发布；`RM-v2.1-01`…`RM-v2.1-08` done）；**评估方法学 `RM-v2.1-09`、真实数据治理与 baseline 暂缓（用户 2026-12-15）→ 本里程碑不满足发布门禁（v2.1.0 本地发布仅含 S2 获批范围；对外发布另行授权）；见 [real-data-audit.md](real-data-audit.md)**；新问题批次 `RM-v2.1-10`（`BUG-056`…`BUG-082`）暂缓排期 |
| v2.2 部署闭环 | `RM-v2.2-xx` | 6–8 周 | P1 | ORT 运行时、导出契约、批处理与基准 | **in_progress（S2 分片已随 v2.1.0 本地发布，2027-01-01；其余未开始）**：切片 1 分类/检索已实现并自测、补充审查 task-61 PASS（仅切片 1）；切片 2 检测/分割/多任务实现与执行者自测已交付（运行端 351 passed（task-68 后；历史 330/343）；构包器 192 passed（task-67 后；历史 142）+ 主打包 7 passed，构包链测试用 stub verify），task-65 NEEDS_CHANGES → task-66/67/68 修复 → task-69 差异复审 PASS（仅 task-66/67 范围），P3-3 由 task-70 修复；独立 PT 参考 task-63 已完成校验；真实五类干净环境 task-59 已完成（未验证项见报告）；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围）；TRT/量化、批处理基准与三路一致性报告未开始；后续版本未发布 |
| v3 领域能力与工程门禁 | `RM-v3-xx` | 按需 | P2 | 领域联合任务、主动学习、模型库瘦身、CI/发布门禁 | planned |

## 2. v2.0.2 — 正确性收口（2–3 周）

**原则**：只修 P0 与高优 P1；**不加新功能**；每条 BUG 必须有回归测试；文档与代码口径一致后才发版。

| ID | 目标 | 范围 | 验收标准 | 依赖 BUG | 优先级 | 预估 |
|---|---|---|---|---|---|---|
| RM-v2.0.2-01 | **done（随 v2.0.2 发布）** — DDP 正确性收口：验证/早停/调度器/EMA 在真实多 rank 下可信 | DDP 下 decode unwrap、验证标量 all-reduce、scheduler rank 语义、EMA 设备、resume 产物与早停恢复 | CPU gloo 2 进程新用例覆盖 fit 全流程；2 卡真机回归；各 rank 指标/LR/权重一致 | BUG-001、BUG-002、BUG-003、BUG-004、BUG-028、BUG-029 | P0 | 5–7 人日 |
| RM-v2.0.2-02 | **done（随 v2.0.2 发布）** — 检测模型正确性：DINO 去噪、FCOS 分配、YOLOv9 PGI | DN 目标/隔离、FCOS scale 语义、PGI 辅助头 stride | 受控输入单测 + 官方配置 E2E；正样本数/目标值断言 | BUG-005、BUG-006、BUG-011 | P0 | 5–7 人日 |
| RM-v2.0.2-03 | **done（随 v2.0.2 发布）** — 公开数据集预设可用（train/val、collate、分割背景类） | 预设 split 语义、`collate_fn` 遮蔽、`init_dataset` 分割草稿 | 预设 train/val 不同源；检测/分割预设首 batch 可 collate；seg 草稿含 `__background__` | BUG-007、BUG-008、BUG-009 | P0 | 3–4 人日 |
| RM-v2.0.2-04 | **done（随 v2.0.2 发布）** — 训练入口与导出正确性 | DDP 导出竞争写、YAML list 配置、dynamo eval 模式 | DDP 仅 rank0 导出；list 配置 E2E 通过；dynamo ONNX 与 eval 一致 | BUG-010、BUG-030、BUG-042 | P0 | 3–4 人日 |
| RM-v2.0.2-05 | **done（随 v2.0.2 发布）** — 指标与 monitor 正确性 | LinearEvalTask 默认指标、分类指标类空间增长 | `best.pt`/`best_metrics.csv` 产出；多 batch 指标维度正确 | BUG-036、BUG-037 | P1 | 2–3 人日 |
| RM-v2.0.2-06 | **done（随 v2.0.2 发布；发布门禁由 release `verify` job 承载）** — 回归与一致性门禁 | 每条修复的回归测试、CPU DDP fit 用例、文档-代码一致检查 | 17 条 BUG 全部有测试名与断言；CI 新增 DDP fit 用例；相关文档段落与实现一致；**进度：P0 10 + P1 17 条回归测试已落地（`bugs.md` fixed 记录含测试名与断言），CI 已含 CPU gloo DDP 用例（TD-023 收窄为 GPU/AMP）**；发布门禁由 `.github/workflows/release.yml` 的 `verify` job 承载（ADR-0014） | BUG-001、BUG-002、BUG-003、BUG-004、BUG-005、BUG-006、BUG-007、BUG-008、BUG-009、BUG-010、BUG-011、BUG-028、BUG-029、BUG-030、BUG-036、BUG-037、BUG-042 | P0 | 3–4 人日 |

> **v2.0.2 发布（2026-12-14）**：范围 BUG-001…BUG-011、BUG-028、BUG-029、BUG-030、BUG-036、BUG-037、BUG-042 已全部 `fixed`（提交与测试名见 [bugs.md](bugs.md)），`RM-v2.0.2-01`…`06` 全部完成。发布门禁已落地：版本号升至 v2.0.2（唯一来源 `dvisionix/__init__.py`）、`CHANGELOG.md` 登记 P0/P1 行为变更、`release.yml` 新增 `verify` job（tag-版本一致性 + 发布前快测）与 sdist/发行物版本校验（ADR-0014）、`gen_docs_inventory --check` 通过。测试基线数字见 [status.md](status.md)。

**发布门禁**：RM-v2.0.2-01 至 RM-v2.0.2-06 全部 done + `pytest tests -q` 通过 + 无新增 P0/P1 bug + `status.md`/`CHANGELOG` 更新 —— 已于 2026-12-14 达成；机器门禁由 `release.yml` 的 `verify` job 承载（ADR-0014）。

**验收结论（2026-12-14）**：**达成** —— v2.0.2 正确性收口范围（P0 10 条 + P1 17 条 + 提前纳入的 10 条 v2.1 P1）全部修复并发布；`RM-v2.0.2-06` 的回归测试、CPU gloo DDP 用例与发布门禁均已落地（发布门禁见 `ADR-0014`）。遗留：P2 18 条转入 v2.1/v2.2（见 [bugs.md](bugs.md) §4），GPU/多机验证缺口保持 `TD-023`/`TD-040`。

## 3. v2.1 — 真实数据可信度（6–8 周）

**原则**：真实数据结论必须先可信再谈效果；指标口径变更必须登记 ADR/CHANGELOG（历史实验不可比时明确说明）。

| ID | 目标 | 范围 | 验收标准 | 依赖 BUG | 优先级 | 预估 |
|---|---|---|---|---|---|---|
| RM-v2.1-01 | **done（代码范围完成；依赖 BUG 全部 fixed）** — 数据切分与泄漏治理 | group/session 切分、近重复审计、split 结果指纹校验、det 分层退化 | 同 group 不跨 split；4 套真实数据出具近重复报告；陈旧 split 结果报错；P2 已补 `SplitResult.fingerprint`/`sample_count` 与 det 按「主类+框数分箱」分层（`BUG-051` fixed@62a5ed9）；4 套真实数据近重复审计已只读完成（数字见 [status.md](status.md)）。**默认 spec 未启用 `group_by` 的治理固化随 `RM-v2.1-09`** | BUG-013、BUG-051 | P0 | 8–10 人日 |
| RM-v2.1-02 | **done（代码范围完成；依赖 BUG 全部 fixed）** — 自动标注审计与过滤 | `pred_score` 过滤开关、check_dataset 伪标签比例、尺寸一致性校验 | 过滤后 spec 可复现；check_dataset 对伪标签/尺寸不一致给结论；P2 已补 `parse.labelme.image_size_check`（默认 error）与 `check_dataset` 计入 errors/exit 1（`BUG-052` fixed@8317b81）；单测覆盖。**默认 spec 未启用 `pred_score_min` 的治理固化随 `RM-v2.1-09`** | BUG-012、BUG-052 | P0 | 5–7 人日 |
| RM-v2.1-03 | **done（代码范围完成；随 v2.0.2 发布）** — 分割口径统一 | `ignore_index` 消费、背景类与 mIoU 口径、`seg_mode` 边界 | 含 void/背景的 mask 指标口径明确且有测试；口径写入契约（`BUG-014` fixed@971fa13） | BUG-014 | P0 | 5–7 人日 |
| RM-v2.1-04 | **done（代码范围完成；随 v2.0.2 发布）** — 检测损失/分配/损失函数正确性 | batch 归一化、可变形注意力权重、CenterNet focal、CircleLoss、多尺度头契约 | 归一化对拍（bs=1/2 loss 比值≈1）；注意力权重和为 1；各 loss 受控用例（`BUG-015`/`BUG-016`/`BUG-019`/`BUG-020`/`BUG-023` fixed） | BUG-015、BUG-016、BUG-019、BUG-020、BUG-023 | P1 | 8–10 人日 |
| RM-v2.1-05 | **done（代码范围完成；依赖 BUG 全部 fixed）** — 骨干/颈部/头语义收口 | GRN、Swin/SwinV2、ViT 非方形、PANet、Mask2Former 死参数与 NaN、AdaFace batch=1、MaskFormer/Mask2Former `semantic_logits` 概率口径 | 与参考实现/官方公式对拍；DDP 训练无未使用参数；NaN 用例通过；`semantic_logits` 值域 `[0,1]` 且像素类和为 1（`BUG-027` fixed@4b9822a） | BUG-017、BUG-018、BUG-021、BUG-022、BUG-024、BUG-025、BUG-026、BUG-027 | P1 | 10–14 人日 |
| RM-v2.1-06 | **done（代码范围完成；依赖 BUG 全部 fixed）** — 指标正确性 | 全景匹配阈值、MaskAP 内存/耗时、torchmetrics 哨兵、多标签指标 | 与参考实现对拍；MaskAP 资源基准；空预测/边界用例（`BUG-038` fixed@c86aed5、`BUG-039` fixed@77b7718、`BUG-040` fixed@387a551、`BUG-041` fixed@fbeb349） | BUG-038、BUG-039、BUG-040、BUG-041 | P1 | 5–7 人日 |
| RM-v2.1-07 | **done（代码范围完成；依赖 BUG 全部 fixed）** — 训练工程收口 | 合成数据并发写、sampler drop_last、RNG、EMA 累积、scheduler、配置键、异常族、ema_last | DDP 可复现性用例；配置拼错报错；领域异常可捕获（`BUG-031` fixed@4a46ec3、`BUG-032` fixed@924e940、`BUG-033` fixed@d70d008、`BUG-034` fixed@efd57b7、`BUG-035` fixed@d346e18、`BUG-050` fixed@880426a、`BUG-053` fixed@b3264c2、`BUG-055` fixed@bd419ec） | BUG-031、BUG-032、BUG-033、BUG-034、BUG-035、BUG-050、BUG-053、BUG-055 | P1 | 6–8 人日 |
| RM-v2.1-08 | **done（代码范围完成；随 v2.0.2 发布）** — 推理与预设/配置收口 | MaskFormer 推理、预设类别重映射、schema 子键、文档口径修正 | full 模式推理可用；预设标签连续；文档冲突逐条修正（`BUG-044`/`BUG-048`/`BUG-049`/`BUG-054` fixed 并随 v2.0.2 发布） | BUG-044、BUG-048、BUG-049、BUG-054 | P1 | 5–7 人日 |
| RM-v2.1-09 | **暂缓（用户 2026-12-15；原 in_progress/未完成）** — 真实数据评估方法学（新增 E） | `tools/eval.py`（per-class AP/IoU/混淆矩阵/错例导出）、真实数据 recipes + baseline、增广可配置、类不均衡、分辨率/小目标策略；前置：真实数据治理 spec（`group_by`/`pred_score_min`/`exclude_background`/内容重复策略）与评估口径 ADR | 4 套数据跑出**可复现 baseline** + eval 报告 + 消融记录；评估命令一条可复现；**2026-12-15 审计：未完成，尚不能宣称 baseline 可信；用户决定暂缓**（见 [real-data-audit.md](real-data-audit.md) §6/§8） | —（支撑全部 v2.1 条目） | P1 | 10–14 人日 + 4 套 baseline 算力（暂缓） |
| RM-v2.1-10 | **planned（暂缓排期，用户 2026-12-15）** — 2026-12-15 新问题批次（`BUG-056`…`BUG-082`） | P1 8 条：LinearEval DDP/compile、EMA 跨模式、YOLOv10 空 GT、seg `ignore_index`、YOLOv9 `aux_strides`、`pred_score` 默认校验、`training.ema` 未知键、release 发布条件；P2 19 条：DDP 验证 all-gather、DetectionPredictor 包装、DINO topk、ATSS 单候选 NaN、FocalLoss alpha、`task` 校验、空 loader、ADE20K 预设、hparam `work_root`、tools 覆盖率、`.gitignore project/data`、`check_docs` inventory、内容精确重复、`group_by: dir` 空 val、`pred_score` 阈值审计、指南版本/示例、status/CI 基线、ADR-0010 修订 | 按 [bugs.md](bugs.md) §5 各条「修复验收要点」逐条回归；修复前复核证据行号；先排期再修（P1 优先）；不改变「v2.1 治理/baseline 暂缓」的决定 | BUG-056、BUG-057、BUG-058、BUG-059、BUG-060、BUG-061、BUG-062、BUG-063、BUG-064、BUG-065、BUG-066、BUG-067、BUG-068、BUG-069、BUG-070、BUG-071、BUG-072、BUG-073、BUG-074、BUG-075、BUG-076、BUG-077、BUG-078、BUG-079、BUG-080、BUG-081、BUG-082 | P1 | 待排期（粗估见各 BUG；未排期） |

> **v2.1 里程碑整体状态（2026-12-15；2026-12-29、2027-01-01 发布状态校准）**：**代码修复范围完成；评估方法学 `RM-v2.1-09`、真实数据治理与 baseline 暂缓（用户 2026-12-15）→ 本里程碑不满足发布门禁（v2.1.0 本地发布仅含 S2 获批范围；对外发布另行授权）；见 [real-data-audit.md](real-data-audit.md)**。v2.1 依赖的 P1 19 条已随 v2.0.2 发布；P2 18 条已 `fixed`（提交 `4b9822a`…`8c2bad9`），并已提前随 v2.0.3 本地发布（2026-12-29；其中 `BUG-045`/`BUG-046`/`BUG-047` 原属 v2.2、随 v2.1 批次提前修复）；`RM-v2.1-01`…`RM-v2.1-08` 代码范围完成；`RM-v2.1-09` **暂缓（原未完成）**；新增 `RM-v2.1-10`（2026-12-15 新问题批次 `BUG-056`…`BUG-082`，P1 8 / P2 19，**暂缓排期**）。P2 行为变更（MaskFormer 语义、全景 PQ/SQ、多标签指标、DDP drop_last/RNG、EMA 累积、one_cycle、合成检测 1→1..3 框、自定义归一化等）使历史基线不可直接比较（`TD-052`）。版本状态：v2.0.3（2026-12-29）与 v2.1.0（2027-01-01，仅 S2 获批范围）均已本地发布；原 v2.1 规划的真实数据治理/评估方法学仍暂缓、未完成，不满足完整 v2.1 发布门禁，对外发布另行授权（详见 [status.md](status.md)）。
>
> **2026-12-15 真实数据审计结论（只读）**：4 套数据 `check_dataset` 仍 exit 0（尺寸不一致=0；split 指纹可构建：cls 2210 / det 1646 / multicls 2458 / seg 766 样本；det `group` 分层生效）；**但默认 spec 未启用治理配置**（`splits.group_by`、`parse.labelme.pred_score_min`、分割 `exclude_background` 默认均未开启）→ **真实数据结论仍不可信，尚不能宣称 baseline 可信**；另有内容级精确重复跨 split（`BUG-076`）、`group_by: dir` 空 val（`BUG-077`）、`pred_score` 阈值/审计不足（`BUG-078`）；治理配置（按数据固化 spec/recipes）、内容去重/阈值策略与 `RM-v2.1-09` 为 v2.1 发布门禁前置——**已随本次决定暂缓**（详见 [real-data-audit.md](real-data-audit.md) §3/§5/§8）。

**发布门禁**：4 套真实数据 baseline 可复现（同命令同结果，容差与随机性说明）+ eval 报告入库（数据在库外，只提交命令与结果摘要）+ 指标口径变更均有 ADR/CHANGELOG；**前置**：真实数据治理配置固化 + 内容重复/伪标签/背景口径策略 + `RM-v2.1-09` 完成。**当前尚未达成，且治理/baseline 已暂缓（用户 2026-12-15）；新问题批次 `RM-v2.1-10` 未修；详见 [real-data-audit.md](real-data-audit.md) §6/§8。**

## 4. v2.2 — 部署闭环（6–8 周）

**原则**：导出物必须能「按契约被消费」；性能数字进 `status.md`，不散落。

| ID | 目标 | 范围 | 验收标准 | 依赖 BUG | 优先级 | 预估 |
|---|---|---|---|---|---|---|
| RM-v2.2-01 | **in_progress（S2 分片；task-71 最终独立验收已完成（reviewer-6，2027-01-01，PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权））** — ONNX Runtime 运行时 predictor | 按 2026-12-31 负责人确认的 S2 契约 v2（模型包/结果 schema v1）以独立 `dvx-runtime` + 只读模型包 v1 实现本机 Python ORT CPU：分类/检索（切片 1，task-54）已实现并自测、补充审查 task-61 PASS（仅切片 1）；检测/分割/多任务（切片 2）实现与执行者自测已交付（运行端 351 passed（task-68 后；历史 330/343）；构包器 192 passed（task-67 后；历史 142）+ 主打包 7 passed，构包链测试用 stub verify），task-65 NEEDS_CHANGES → task-66/67/68 修复 → task-69 差异复审 PASS（仅 task-66/67 范围）；独立 PT 参考 task-63 已完成校验（校验 passed、11 边界用例 passed；旧 PT 一处 FP32 同分顺序差异按契约记录）；真实五类干净环境 task-59 已完成（最终 wheel `05f12035…3692`、7 个真实包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14、性能仅观测；未验证项见报告）；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置） | PyTorch 与 ORT 预测在真实图/合成图上一致（容差报告）；五类代表路线、图外解码、动态批 1–4、固定 seed 新权重、干净无 torch venv、拒绝用例与同分重放按 S2 契约验收；性能只报告 | LIM-004 | P1 | 6–8 人日 |
| RM-v2.2-02 | TensorRT / 量化决策（实现或明确移除） | TRT 扩展点决策、FP16/INT8 导出与校准（若做）、ADR 记录 | 有 ADR：实现路线或移除理由；若实现则给出引擎构建与前向验收 | LIM-003、LIM-018 | P1 | 8–10 人日 |
| RM-v2.2-03 | **in_progress（代码范围完成，待 v2.2 复验）** — 导出契约修复 | letterbox/pad 反变换（`BUG-043` fixed@b73e63f）、sidecar preprocess 一致性（`BUG-045` fixed@61fc886）、verify 假通过/output 映射（`BUG-046` fixed@61e00df）、infer CLI 覆盖/阈值/schema（`BUG-047` fixed@bea8bc3）；复验 dynamo eval（`BUG-042` fixed@6abb074） | 每条 BUG 有回归测试；导出 sidecar 与训练实际归一化一致；CLI 输出不覆盖；v2.2 需在 `RM-v2.2-06` 三路一致性报告中复验 dynamo eval 与导出产物 | BUG-043、BUG-045、BUG-046、BUG-047（复验 BUG-042） | P0 | 8–10 人日 |
| RM-v2.2-04 | 批处理与延迟/吞吐基准 | 批量推理（变尺寸策略）、`tools/benchmark.py` 推理场景、延迟/吞吐表 | 单图/批量延迟与吞吐数字进 `status.md`；可复现命令 | LIM-017 | P1 | 5–7 人日 |
| RM-v2.2-05 | 多任务推理/导出 | 路由模型 predictor、导出 wrapper（每样本 task）、结果契约 | 多任务 checkpoint 可推理/导出并通过一致性校验 | LIM-002、LIM-014 | P2 | 6–8 人日 |
| RM-v2.2-06 | 三路一致性验收报告 | PyTorch / ONNX(/TRT) 输出一致性 + 延迟/吞吐表 + 已知差异说明 | 报告入库：逐任务容差（如 atol/rtol）、失败样例解释、部署现状说明 | RM-v2.2-01 至 RM-v2.2-05 | P1 | 3–4 人日 |

> **v2.2 提前完成项（P1 修复批次 + 2026-12-15 P2 修复批次）**：`BUG-043`（letterbox/padding 反变换）已 `fixed@b73e63f`（随 v2.0.2 发布）；`BUG-042`（dynamo eval）已 `fixed@6abb074`（待 v2.2 复验）；`BUG-045`/`BUG-046`/`BUG-047` 已随 v2.1 P2 批次提前 `fixed`（`61fc886`/`61e00df`/`bea8bc3`，已随 v2.0.3 本地发布，2026-12-29）→ `RM-v2.2-03` 代码范围完成，剩余 v2.2 复验项（dynamo eval、`RM-v2.2-06` 三路一致性报告）。
>
> **S2 分片状态（2027-01-01 更新）**：按 [ADR-0021](../decisions/0021-model-package-runtime.md) 与 [S2 契约](../contracts/11-model-package-runtime.md) 实施；切片 1（分类/检索）已实现并自测、补充审查 task-61 PASS（仅切片 1，不替代最终验收）；切片 2（检测/分割/多任务）实现与执行者自测已交付（运行端 **351 passed**（task-68 后；历史 task-55 330、task-66 343）；构包器 **192 passed**（task-67 后；历史 task-64 142）+ 主打包 **7 passed**，构包链测试用 stub verify），切片 2 提前独立审查 task-65 **NEEDS_CHANGES**（1 P1 + 3 P3）→ task-66/67/68 修复 → task-69 差异复审 **PASS（仅 task-66/67 修复范围）**，P3-3 由 task-70 修复；独立 PT 参考 task-63 已完成校验；task-60 与 task-70 文档/清单/门禁收尾完成（执行者）；真实五类干净环境 task-59 已完成并留证（未验证项见报告）；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告）**；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）。S2 不改变旧导出/sidecar/Results/infer/检索/训练/数据/授权语义；不承诺 Windows/C++/GPU/TensorRT/低精度/动态 H/W/完整 AC-07/发布；详见 [status.md](status.md) §3.7 与 `LIM-024`。

**发布门禁**：三路一致（无 TRT 则两路）容差报告 + 延迟/吞吐表 + `docs/guides/13-export-deployment.md` 与实现一致。

## 5. v3 — 领域能力与工程门禁

| ID | 目标 | 范围 | 验收标准 | 依赖 | 优先级 | 预估 |
|---|---|---|---|---|---|---|
| RM-v3-01 | 领域联合任务（新增 F） | 检测+属性、检测+分割联合训练与评估；多任务 margin 头语义 | 联合任务配置可跑 + 指标定义 + 数据契约 + ADR | LIM-014、RM-v2.1-09 | P1 | 10–15 人日 |
| RM-v3-02 | 主动学习闭环 | 不确定性/多样性采样、人工复核回流、与 `tools/eval.py` 错例导出衔接 | 一轮主动学习实验报告（选样→标注→重训） | RM-v2.1-02、RM-v2.1-09 | P2 | 10–15 人日 |
| RM-v3-03 | 模型库瘦身与已验证核心集 | 简化实现（MiT/Swin/SwinV2/ViT/C3k2）决策「补齐语义或移出核心集」；文档标注验证等级 | 核心集清单 + 每个组件有语义说明/测试/选型建议 | TD-005、TD-011、TD-013、TD-016、TD-017（TD-012 已随 `BUG-018` 关闭） | P1 | 8–12 人日 |
| RM-v3-04 | 公开数据集 adapter（修复或移除） | 预设分类 id 映射（`BUG-048` 已 fixed@76215ed）/基于 DVX 的 converter；决定长期支持或移除 | 有 ADR；保留则至少 COCO/VOC 走通 DVX 转换；移除则文档/CI 同步 | LIM-008（BUG-048 已 fixed） | P2 | 8–10 人日 |
| RM-v3-05 | 工程门禁升级（新增 G） | GPU CI（或夜间）、release 测试门禁 + tag-版本校验、`check_docs.py` 接入 CI、分层清单扩展 | PR 变红条件明确；发布不可跳过测试；文档检查阻断 | TD-023、TD-024、TD-028 | P0 | 8–10 人日 |
| RM-v3-06 | 检索 / re-ID（条件立项） | 旧 CodePlan 第六章 B 项（[历史快照](../archive/legacy-codeplan.md)）：embedding + 采样 + Recall@K/mAP@K | **仅在真实需求出现时**立项；否则保持「未实现」 | LIM-009 | P2 | 待评估 |
| RM-v3-07 | 多节点 DDP 与大规模验证（条件） | 多机环境、NCCL 拓扑、共享存储语义 | 有真实多机需求时给出验证方案与报告 | LIM-010 | P2 | 待评估 |

## 6. 对旧 CodePlan 第六章的修订

原第六章（`CodePlan.md:272-301`）的「v2 剩余计划」在 P2 审计后按下表修订；**本章为准**，原文已归档到 `docs/archive/legacy-codeplan.md`。

| 原条目 | 原内容/优先级 | 修订 | 修订理由 / 去向 |
|---|---|---|---|
| B. 检索训练（原优先级最高） | `EmbeddingModel` + SupCon + PK 采样 + Recall@K/mAP@K | **降级为条件项**：仅在真实需求出现时立项（`RM-v3-06`） | 无真实检索需求；且缺 embedding 评估方法学，先做 v2.1 的真实数据评估体系（E）更划算 |
| C. 公开数据集 adapter | COCO/VOC/Cityscapes/ADE20K → DVX converter | **降级**：v2.1 先最小修复现有预设（BUG-007、BUG-008、BUG-048），v3 再决定 converter 或移除（`RM-v3-04`） | P2 审计时预设实现有缺陷（train/val 同源、collate 失效、类别 id 未映射）；train/val 与 collate 已在 P0 批次 `fixed`（BUG-007、BUG-008），类别 id 重映射已在 P1 批次 `fixed`（BUG-048@76215ed）；与真实工业数据关系弱，先修可用性再谈 adapter |
| D. ONNX/TensorRT 运行时推理 | 列为第 3 项 | **提前到 v2.2 首位**（`RM-v2.2-01`、`RM-v2.2-02`） | 导出已交付（P5）但运行时未闭环，部署价值受阻；先于检索/数据集 adapter |
| P1 torchmetrics 迁移 | 新增 backend 分支、与内置对拍 | **并入 v2.1 指标正确性**（`RM-v2.1-06`） | 与 mAP/MaskAP 参考对拍（TD-027）同批做，避免两次改指标口径 |
| P2 模型库继续扩充 | 更多骨干/检测/分割组件 | **降级**：v3 先瘦身与标注验证等级（`RM-v3-03`），再按真实需求扩充 | 现有组件存在简化实现（TD-011、TD-013、TD-014、TD-015、TD-016、TD-017；TD-012 已随 `BUG-018` 关闭），继续扩充会放大「未验证实现」债 |
| P3 训练工程增强 | bf16、DeepSpeed/FSDP、实验管理 Web 化 | **拆分**：bf16 进 v2.1 训练工程条件项；FSDP/Web 化移出路线图（按需评估） | 与当前单机多卡使用场景不匹配；bf16 与 AMP 缺口同批处理更合理 |
| **新增 E. 真实数据评估方法学** | — | v2.1 核心（`RM-v2.1-09`） | 4 套真实数据目前只有冒烟级验证，没有可复现 baseline/报告/消融，方法学缺口比新模型更紧迫 |
| **新增 F. 领域联合任务** | — | v3（`RM-v3-01`） | 汽车外观检测的真实形态是「检测 + 属性/分割」，单任务能力已到天花板 |
| **新增 G. 工程门禁升级** | — | v3（`RM-v3-05`），部分 v2.0.2 先行（回归测试 + CPU DDP 用例） | GPU/DDP/AMP 零 CI 覆盖是当前最大方法学风险（TD-023），应在扩功能前补齐 |

## 7. 维护与发布联动

1. **每发布**：更新 `docs/todo/status.md`（数字唯一来源）、`CHANGELOG.md`、本文件「状态」列；完成条目保留并标 `done`。
2. **里程碑复盘**：每个里程碑结束写「验收结论」小节（达成/未达成、遗留 BUG/TD/LIM 去向），追加到本节下方，不删除历史。
3. **变更控制**：范围调整需在 PR/ADR 说明；删除条目必须同时说明其对 BUG/TD/LIM 的影响。
4. **不纳入本路线图**（避免范围蔓延）：Web 实验管理、SAM 类交互分割、多节点 DDP、检索/re-ID —— 除有明确需求与 ADR 外不做（检索/re-ID 以 `RM-v3-06` 条件项处理）。
