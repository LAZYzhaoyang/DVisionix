# 技术债清单（TD）

> 状态: 生效（P2 建立；条目随重构/清理 PR 更新）
> 受众: maintainer / agent
> 更新触发: 每次重构、清理、依赖升级或测试门禁变更时；条目修复后改状态；新增债只追加 `TD-xxx` 不复用
> 相关: [README.md](README.md)、[bugs.md](bugs.md)（BUG 编号）、[unimplemented.md](unimplemented.md)（LIM 编号）、[p1-digest.md](../archive/p1-facts-digest.md)（事实底稿）

## 0. 使用说明

- **与 BUG 的分工**：BUG 是「当前会算错/会崩」的缺陷；TD 是「不阻塞正确性但让维护/验证变贵的结构性债务」。同一根因若已开 BUG，TD 只引用 BUG ID，不重复描述。
- **证据**：`file:line` 或可复现命令；行号以 P2 审计基线代码为准（版本/HEAD 见 [status.md](status.md)）。**建议优先级**：`高`（阻塞 v2.0.2/v2.1 目标，或直接放大真实风险）、`中`（随相关批次顺手处理）、`低`（有机会再清）。
- **处理原则**：TD 清理不是「无行为变更重构」的同类项——触及指标/loss/导出契约时按 `AGENTS.md` §5 走 ADR + CHANGELOG。

## 1. 死代码 / 未接线（TD-001…TD-010）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-001 | `BaseModel.init_weights` 钩子全库无调用 | `dvisionix/models/base.py:28,56`（定义处；全库 grep 无 second site） | 模型子类覆写后**永远不会执行**，权重初始化静默失效；标准 torch 初始化习惯在此不成立 | 高 |
| TD-002 | ✅ 已关闭（`BUG-053` fixed@b3264c2、收口 `8c2bad9`）：`RegistryError`/`ExportError` 已全面启用，registry/导出失败统一抛领域异常，均可 `except DVisionixError` 捕获 | `dvisionix/errors.py:55,99-104`；`dvisionix/registry.py:28-29,73-86,105-118,127-185`；`dvisionix/export/base.py:145-205`；`dvisionix/export/onnx_exporter.py:284-315,507-544`；`docs/architecture/layers.yaml:56-59`（registry→errors 的 R2 例外） | 原债务「声明零使用 + 裸 KeyError/TypeError」已消除；剩余边界：工具 CLI 未全部统一捕获（见 `TD-049`）、契约/文档同步已随 v2.0.3 本地发布 | —（已关闭） |
| TD-003 | `PartialFC.remap_labels` 仅测试调用 | `dvisionix/models/heads/classification/partial_fc.py:68`；`tests/test_models/test_v08_phase_b.py:267` | PartialFC 的类别采样训练路径未接线，`num_sample_classes` 配置能力名存实亡 | 中 |
| TD-004 | `DenoisingQueryGenerator.pos_embed` 构建未用，位置编码以 zeros 占位 | `dvisionix/models/layers/detr_denoising.py:39,95-98` | DN query 无位置信息，去噪分支输入退化（BUG-005 的一部分） | 中 |
| TD-005 | `MultiScaleDeformableAttentionV2` 仅注册 + 单测，无模型/配置选用 | `dvisionix/models/layers/deformable_attention.py:93-151`；detectors 全库无引用 | 未验证实现占用公开 API，`model-zoo` 类文档易误报「已支持」 | 低 |
| TD-006 | FPN/PANet 额外层（P6/P7）已实现但零配置接线、零测试 | `dvisionix/models/necks/fpn.py:49-55`；`dvisionix/models/necks/panet.py:46-52`；`configs/` 无 `num_outs` | `extra_convs` 为死分支；小目标扩展能力「看起来有、实际没验证」 | 中 |
| TD-007 | `training/evaluation.py` 的 `evaluate_detection`/`evaluate_panoptic` 零生产调用，`evaluate_mask_ap` 仅测试 | `dvisionix/training/evaluation.py:22,62,172`；`tests/test_training/test_mask_ap.py:82`、`tests/test_training/test_detection_eval.py:82` | 两套评估路径（Trainer 内建指标 vs evaluation 工具）并存，口径漂移风险；`BUG-027` 已同步 probability 语义但调用面未变；`RM-v2.1-09` 的 `tools/eval.py` 需决定是否收口到单一评估路径（**2026-12-15 用户决定暂缓**，见 [real-data-audit.md](real-data-audit.md) §8） | 中 |
| TD-008 | 公开入口零调用：`Trainer.predict` / `TrainingLogger.close` / `get_device_info` | `dvisionix/training/trainer.py:892`；`dvisionix/utils/logging/training.py:125`；`dvisionix/utils/device.py:47` | 死 API；TB writer/handler 未显式关闭，靠 GC 释放（多实验脚本会占句柄） | 低 |
| TD-009 | `DistillCallback` 仅编程式入口，配置不可达 | `dvisionix/training/callbacks/distill.py:19`；`dvisionix/training/builder.py:14-78`（无蒸馏键） | 与「配置驱动」定位不符；能力声明只能靠手写代码兑现 | 低 |
| TD-010 | `ExportResult` 缺 `__bool__`（`VerifyReport` 有） | `dvisionix/export/base.py:169-175` vs `:185-193` | 旧「返回空串=失败」的真值判断无法表达，`if result:` 恒真 | 低 |

## 2. 未验证 / 简化实现（TD-011…TD-019）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-011 | MiT 编码器无 self-attention（仅 conv + MixFFN） | `dvisionix/models/backbones/mit.py:41-56` | 与 SegFormer 论文/预训练权重不等价，「Transformer 骨干」名不副实 | 中 |
| TD-012 | ✅ 已关闭（`BUG-018` fixed@2c341f6）：Swin shift region mask 与 WindowAttention 相对位置偏置均已实现 | `dvisionix/models/layers/window_attention.py:33-230`（shift mask + RPB）、`dvisionix/models/backbones/swin.py:92-116`（shift>0 接入） | 原债务「跨窗口泄漏 + 无 RPB」已消除；与官方 Swin 的剩余差异只在 compact 堆叠（层数/维度可配、权重不互导，见 TD-017 与 `docs/domain/model-dev-rules.md`） | —（已关闭） |
| TD-013 | ViT FFN 使用 `nn.TransformerEncoderLayer` 默认 ReLU | `dvisionix/models/backbones/vit.py:33-42`（未传 `activation`） | 与 ViT 标准 GELU 不一致；预训练权重迁移/指标不可比 | 中 |
| TD-014 | MobileNetV3/EfficientNetLite 每个 MBConv 一个 stage（stages 粒度=block） | `dvisionix/models/backbones/mobilenetv3.py:56-68`；`dvisionix/models/backbones/efficientnet_lite.py:63-66`；`dvisionix/models/necks/panet.py:24-33`（同 stride 自适应） | `stages` 粒度=block，`out_channels`/`out_indices` 语义与官方分 stage 不同；`BUG-022` 修复后与 FPN/PANet 组合不再崩（同 stride 自适应），但选层仍需手工；预训练权重迁移语义不标准 | 中 |
| TD-015 | PixelDecoder / Mask2Former mask 分支缺 mask 位置编码（语义完整性缺口） | `dvisionix/models/necks/pixel_decoder.py:17-40`（仅 lateral/bn/conv，无位置编码）；`dvisionix/models/heads/segmentation/mask2former.py:77-139`（多尺度 memory 已用全部层，但无 mask 位置编码） | `BUG-024` 已修「只用最细层/死参数」并恢复 DDP 可用；剩余：Mask2Former 关键组件 mask 位置编码未实现，与官方语义/预训练权重不等价 | 中 |
| TD-016 | C3k2 只 concat 末层 bottleneck 输出 | `dvisionix/models/layers/c3k2.py:38-53` | 与 YOLOv11 C3k2 跨层 concat 语义不同，cfg 中 `num_blocks` 的深层输出被丢弃 | 低 |
| TD-017 | SwinV2 缺 LayerScale 与 learnable logit scale（cosine attention / 连续相对位置偏置 / res-post-norm 已实现） | `dvisionix/models/backbones/swinv2.py:1-30`；`dvisionix/models/layers/swinv2.py:24-30,48,86-90`（docstring 自述缺 LayerScale/logit scale） | 与官方 SwinV2 仍有差异，预训练权重迁移受限；`BUG-018` 已修 mask/RPB 共性部分，本项只剩上述两项语义缺口 | 低 |
| TD-018 | RetinaNet anchor 与 strides 双份配置（detector 与 loss 各建 AnchorGenerator；FCOS head/loss 各写 strides） | `dvisionix/models/detectors/retinanet.py:39-52`；`dvisionix/models/losses/detection/losses.py:180-183,309-321`；`configs/detection/fcos_synthetic.yaml:22,27` | 双份默认值仍靠「恰好一致」对齐；`BUG-023` 已加 strides 与特征层数构建期交叉校验（`validate_head_strides`），但两处 anchor `base_sizes/scales` 仍无对拍，配置只改一处时静默错配 | 中 |
| TD-019 | 检测 matcher/assigner 名不副实：HungarianMatcher 的 `cost_giou` 实为 `1-IoU`；MaxIoUAssigner 把忽略区（-1）改成 0 当负样本 | `dvisionix/models/losses/detection/matcher.py:130-140`；`dvisionix/models/losses/detection/assigner.py:250-260` | 与 DETR/RetinaNet 论文口径不一致，训练信号偏差；batch 归一化已由 `BUG-015` fixed@cf23da2 修复，本项为 matcher/assigner 语义口径，独立待修 | 中 |

## 3. 性能（TD-020…TD-022）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-020 | NMS 逐框 `.item()`（每保留一个框一次 device 同步） | `dvisionix/models/postprocess.py:55-73` | 检测推理/验证随框数线性变慢；部署链路延迟不可控 | 高 |
| TD-021 | RetinaNet 每次 decode/forward 重建 grid anchors | `dvisionix/models/detectors/retinanet.py:95-97`；`dvisionix/models/losses/detection/losses.py:341` | 每 batch 重复分配大张量（各层 H*W*A 个框），验证/推理额外开销 | 中 |
| TD-022 | ⚠️ **已缩窄**（`BUG-039` fixed@77b7718）：MaskAP 已缓存 IoU 矩阵 + bbox 粗筛 + 紧致掩码（数值逐位一致；本地基准 2.276s→0.031s、常驻 42MB→0.03MB，数字见 [status.md](status.md)）；**剩余**：内置检测 mAP 仍按 IoU 阈值重复全量计算 | `dvisionix/metrics/detection.py:216-290`（`_ap_for_class_at_iou` 每个阈值重算匹配）；`dvisionix/metrics/segmentation.py:363-416,455-519`（已优化部分） | 检测 mAP 多阈值评估有重复匹配开销；MaskAP 内存/耗时爆炸已解除；性能基准未纳入 CI（`TD-045`） | 中 |

## 4. 测试 / CI 缺口（TD-023…TD-029）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-023 | GPU / AMP(CUDA) 在 CI 零覆盖；DDP 的 CPU gloo 路径已纳入 CI（P1/P2 批次补充） | `.github/workflows/ci.yml:81-93`（CPU-only torch、`cuda` 用例 skip、release 无 GPU） | 真实 NCCL / GPU 专属路径（`test_ddp_smoke.py`、`test_ema_cuda_resume.py` 等）仍只能人工验证；CPU gloo 的 DDP 用例（`test_ddp_cpu.py`、`test_ddp_validation_decode.py`、`test_ddp_mask2former.py`、`test_early_stopping_restore.py`、P2 的 `test_ddp_sampler.py`/`test_ddp_synthetic_data.py`/`test_resume_rng.py`/`test_ema_accumulate.py`/`test_scheduler_semantics.py`/`test_ema_last_rank0.py`）已在 CI 运行，覆盖 `BUG-001`/`BUG-002`/`BUG-003`/`BUG-024`/`BUG-029` 与 P2 DDP 语义；2026-12-15 2 卡 NCCL 人工验证检测训练 + 分类 EMA `save_final`（见 [status.md](status.md)） | 高 |
| TD-024 | 分层清单只覆盖 `models/` 子树 + registry/errors/utils | `docs/architecture/layers.yaml:10-27` | `data/`、`training/`、`metrics/`、`inference/`、`export/`、`config/` 无 R1-R3 机器保障，AGENTS 硬约束只被部分检查 | 中 |
| TD-025 | 官方配置 E2E 门禁仍只断言产物存在（history.csv/config.resolved.yaml 落盘），无指标数值断言 | `tests/test_e2e_configs.py:175-191`（仅断言运行目录/history.csv/config 落盘）；P1 批次在 `test_linear_eval_metrics.py`、`test_config_metric_forms.py` 用 slow CLI E2E 补了 best.pt/指标断言 | 「配置能跑」≠「训练正确」：通用门禁里 NaN/全 0 指标/无 best 仍可能通过；建议把关键配置的指标断言收敛进门禁 | 中 |
| TD-026 | decode 数值契约仅覆盖 3/11 检测器（yolo/fcos/retinanet） | `tests/test_models/test_decode_correctness.py:26-28`；`tests/test_model_contracts.py` 只查签名 | 其余 8 个 decode 的标签/坐标对应关系无断言（v1.1.1 解码错位即此类漏洞） | 中 |
| TD-027 | ⚠️ **已缩窄**（`BUG-038` fixed@c86aed5、`BUG-039` fixed@77b7718、`BUG-040` fixed@387a551）：全景已与 COCO panopticapi `pq_average` 随机/边界对拍（含零 TP 类、IoU=0.5 边界）；MaskAP 与旧实现逐位对拍 + 手算边界；torchmetrics 后端哨兵清洗有独立用例。**剩余**：内置 box mAP 仍无 pycocotools/torchmetrics 参考对拍，参考路径未纳入 CI | `tests/test_metrics/test_panoptic_sq.py`、`tests/test_metrics/test_mask_ap_memory.py`、`tests/test_metrics/test_torchmetrics_sentinel.py`；`dvisionix/metrics/detection.py:216-290`（内置 mAP） | box mAP 口径错误仍难发现；MaskAP 与全景已有参考/手算证据；多标签 AP 为手算用例（`BUG-041`） | 中 |
| TD-028 | ⚠️ **已缩窄**（发布门禁工程部分随 v2.0.2 补齐，2026-12-14）：release 新增 `verify` job（tag-版本一致性 + `pytest -m "not slow"`）、`build` 加 `needs: verify`、build 阶段校验 sdist 内容与 wheel/sdist 版本；新增 `MANIFEST.in` 与 `tests/test_packaging.py` sdist 契约（`ADR-0014`）。**剩余**：ruff 版本 CI pin 与 dev extras 下限双源未收口 | 证据：`.github/workflows/release.yml`（verify/build job）、`MANIFEST.in`、`tests/test_packaging.py`、`docs/decisions/0014-release-gates.md`；原缺口（无测试/无 tag 校验/sdist 未校验）已有机器证据 | 可发布未测试包/版本漂移的缺口已关闭；剩余真实边界：ruff 版本双源（`pip install -r` 可复现性）、PyPI/TestPyPI environment 需人工登记、TestPyPI 链路未实跑、GitHub Actions 上尚未实跑（见 `ADR-0014` §4） | 中 |
| TD-029 | 真实数据验收用例恒 skip（CI 无 `project/data`） | `tests/test_data/test_acceptance_real_data.py:1-40`；P2 新增 `tests/test_data/test_split_fingerprint.py:499-503`、`tests/test_data/test_image_size_check.py:419-423`（同样 skipif，reason 引用本项） | 真实数据链路只在手工环境验证，回归信号默认缺失；2026-12-15 本机只读回归 4 套 `check_dataset` exit 0（尺寸不一致=0；split 指纹可构建 2210/1646/2458/766 样本；det `stratify: class` 生效）、真实数据验收用例在本机有数据时通过（数字见 [status.md](status.md)），但 CI 仍无信号；真实数据治理/baseline 暂缓（见 [real-data-audit.md](real-data-audit.md) §8）期间缺口保持 | 中 |

## 5. 文档债（TD-030…TD-031）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-030 | 文档数字/口径漂移的历史债务（原「测试数字散落 ≥9 处、旧文档 18 条断言过时」） | `docs/domain/README.md:105-121`（旧文档冲突清单与处置）；`docs/todo/status.md`（唯一数字来源） | P0/P1 文档批次已把测试/基线数字收敛到 status.md，旧 18 条断言随文档重写/归档处置；`tools/check_docs.py` 校验版本一致性与文档-实现口径；剩余：archive 历史数字只读、非数字类口径漂移仍需人工评审 | 低 |
| TD-031 | ✅ 已关闭（P5 引用迁移 + P6 链接校验）：CodePlan 章节号/路径引用漂移 | 全库代码/测试/配置已无 CodePlan 引用（P5 迁移到 `ADR-0009`/`DR-*`）；`tools/check_docs.py` 链接检查 0 死链；`docs/archive/` 与 `docs/decisions/0001/0003/0009` 保留历史说明（合法） | 原债务「归档后死链/错误锚点/注释引用章节号」已消除；历史快照内的 CodePlan 叙述按归档规则只读 | —（已关闭） |

## 6. 打包 / 依赖（TD-032…TD-033）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-032 | 依赖声明缺口：`onnxscript` 未进 `export`/`full` extras；`requirements.txt` 是指向 `.[full,dev]` 的指针 | `pyproject.toml:66-89`；`requirements.txt:13`；`dvisionix/export/onnx_exporter.py:264-270` | dynamo 导出按默认安装不可用；`pip install -r` 会装全套重依赖而非最小运行集 | 中 |
| TD-033 | 依赖安全审计仅信息性（`continue-on-error`），无基线/triage 流程 | `.github/workflows/ci.yml:1-14`（门禁分级注释）、audit job | CVE 不阻断发布，也无人负责定期 triage | 低 |

## 7. P0 修复批次遗留与验证缺口（TD-034…TD-036）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-034 | DDP 下 `train_*` epoch 标量仍为各 rank 本地分片（`DR-TRAIN-13` 部分修复） | `dvisionix/training/trainer.py:783-804`（`_run_epoch` 训练分支本地累计与本地除法）、`:925-948`（`_accumulate_step_logs`）、`:850-858`（仅验证路径 `_gather_scalar_stats` 全局聚合） | 验证标量已按样本加权全局化（`BUG-002` fixed@37bc823），但 `history.csv` 的 `train_loss` 等 `train_*` 仍由各 rank 本地分片写入 → 多卡 `train_loss` 曲线口径未统一、与 `val_*` 不对称（单卡不受影响）；修 BUG-002 时未一并处理 | 中 |
| TD-035 | DINO / RT-DETR-full 框细化在概率空间累加（P1 缺陷，与本批 BUG-005 不是同一根因） | `dvisionix/models/heads/detection/dino.py:209-214`（`box_acc = box_acc + delta` 后统一 `sigmoid()`，`init_boxes` 已来自 sigmoid）、`dvisionix/models/heads/detection/rtdetr_full.py:117,126,135`（`sel_boxes` 已 sigmoid，再 `(init_boxes + delta).sigmoid()`） | 逐层框细化增量应作用于线性/logit 空间；当前在概率空间累加 → 步长随框尺度漂移、定位精度受损。P0 批次只修了 DN 目标与注意力（`BUG-005` fixed@52a621b），本项未修 | 中 |
| TD-036 | 公开数据集预设真实下载链路未联网 E2E（`BUG-048` 已修类别映射，链路证据仍缺） | `tests/test_data/test_preset_class_mapping.py`（tmp/伪造 COCO/VOC 布局）、`tests/test_data/test_preset_splits.py:133-147`（monkeypatch `_build_samples`）；`tests/test_data/test_acceptance_real_data.py:124-140`（无 `project/data` 即 skipif）；`tools/check_dataset.py:103-125`（`--preset` 人工审计） | `BUG-007`/`BUG-008`/`BUG-048` 的修复在构造参数/目录布局/类别映射层有回归证据，但 COCO/VOC/Cityscapes/ADE20K 的真实下载→解析→collate→训练链路仍未联网验证；建议 v2.1 前补最小 E2E 或文档标注「未联网验证」 | 中 |

## 8. P1 修复批次遗留与决策项（TD-037…TD-042）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-037 | Mask2Former 多尺度改造的 CPU 训练微基准 +17%（`BUG-024` fixed@fd73b81 的代价） | `dvisionix/models/heads/segmentation/mask2former.py:77-139`（全部 PixelDecoder 层进入 memory 与 mask 融合）；对照方案为旧「仅最细层」实现；微基准由 P1 修复批次实测 | 正确性修复（消除死参数/恢复 DDP 默认可用）带来 CPU 训练性能代价 **+17%**，超过 `AGENTS.md` §5「性能回归 >10% 需人工决策」阈值 → **用户已于 2026-12-14 接受**（决策记录见 `docs/decisions/0013-v2.1-p1-correctness-fixes.md`）；GPU 上的相对开销待补测 | 高 |
| TD-038 | CircleLoss 契约变更（`BUG-020` fixed@a49e84b）只做 CPU/float32 与参考实现数值对拍，AMP（autocast bf16/fp16）训练未压测 | `dvisionix/models/losses/classification.py:109-190`（`logsumexp`/softplus/alpha）；`tests/test_models/test_circle_loss.py`（无 autocast 用例） | CircleLoss 的 logsumexp/softplus 在低精度下可能溢出或梯度失真；度量学习通常开 AMP → 训练稳定性未验证 | 中 |
| TD-039 | 推理 `Results.mask`（语义类别图）在 ONNX 导出链路未专项验证 | `dvisionix/inference/predictors.py:672-735`（dict→decode 生成 mask）；`dvisionix/export/onnx_exporter.py`（只导 forward，不含 decode）；`LIM-012`（ONNX 不含 decode/NMS） | 导出只导 forward 原始预测，mask 的生成/布尔语义/消费端契约未纳入导出验证；部署端自行实现后处理时缺少对拍用例 | 中 |
| TD-040 | P1/P2 批次新增 DDP 语义（checkpoint schema v2 history 合并、EarlyStopping rank0 广播、Mask2Former 全层；P2 的 `drop_last`、per-rank RNG、合成数据 rank0 写、step 级 scheduler、`ema_last` rank0 写）仅在 CPU gloo 2 rank 验证，无多卡真机/多机 CI 覆盖 | `tests/test_training/test_ddp_mask2former.py`、`tests/test_training/test_early_stopping_restore.py:387`、`tests/test_training/test_ddp_sampler.py`、`tests/test_training/test_ddp_synthetic_data.py`、`tests/test_training/test_resume_rng.py`、`tests/test_training/test_ema_accumulate.py`、`tests/test_training/test_scheduler_semantics.py`、`tests/test_training/test_ema_last_rank0.py`（CPU gloo 2 rank）；`tests/test_training/test_resume_history.py`（单进程） | NCCL/多机下的广播、恢复与 history 合并未进 CI；2026-12-15 2 卡 NCCL 人工验证检测训练 + 分类 EMA `save_final`（仅 rank0 写 `ema_last.pt`，22 键 / CPU float32 / 可加载），但非整除 sampler、per-rank RNG、合成数据 rank0 写等新语义未在 2 卡真机逐项复验；多机能力仍未实现（`LIM-010`） | 中 |
| TD-041 | PANet 同 stride 组合下 `downsample_convs[i]` 成为未使用参数（`BUG-022` fixed@660de55 的代价） | `dvisionix/models/necks/panet.py:48-51,120-135`（同 stride 分支跳过 `downsample_convs`，构建期无法按 stride 条件构建） | 相邻层同 stride 的组合在 DDP `find_unused_parameters=false`（默认）下会因未使用参数中断，需开 `training.find_unused_parameters: true` 或忽略该分支；GPU 上该卷积的显存/初始化开销仍在 | 中 |
| TD-042 | 两处「白名单偏保守」的漏检/严格性取舍：`check_docs.py` 的否定/历史语境白名单宁可漏报；`config` 的 `data` 段封闭白名单可能拒绝合法扩展键 | `tools/check_docs.py:116-160,655-690`（`STALE_CLAIM_NEGATION_HINTS`：段落含「旧/过时/错误示例」等即跳过，规则只覆盖已知 5 类口径）；`dvisionix/config/schema.py:156-173,484-490`（`DATA_KEYS` 封闭白名单；`BUG-050` 又移除了无消费点的 `return_meta`，写了直接 `ConfigError`） | 前者：未来新的文档-实现口径漂移可能不被机器捕获（`BUG-054` 修复的已知代价，宁可漏报不误报）；后者：自定义数据库/外部工具若在 `data` 段写扩展键会被拒绝或被 `return_meta` 检查拦截（可改走 `spec`/自定义 kwargs），属可用性 vs 严格性的取舍；`data.max_boxes` 已按需加入白名单 | 中 |

## 9. P2 修复批次遗留与决策项（TD-043…TD-054）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-043 | `rng_state` 增嵌套 `per_rank` 但 checkpoint schema 仍 v2；worker RNG 不落盘；`persistent_workers` 在 seed 非空时被禁用 | `dvisionix/training/trainer.py:88-120`（`(seed, epoch, rank)` 派生与 worker 播种）、`:729-809`（epoch 派生、`persistent_workers` 降级告警）、`:1324-1425`（`per_rank` 构建；`CHECKPOINT_SCHEMA_VERSION` 仍为 2）、`:1427-1465`（新/旧格式选择：缺本 rank 回退 rank0 并告警；旧扁平仅 rank0 状态）、`:1521-1562`（checkpoint 写入 `rng_state`/history/meta） | 结构变更未升 schema 版本：外部读取器需同时兼容 `per_rank` 与旧扁平字段；旧 checkpoint / `world_size` 变化 resume 时非 rank0 回退 rank0 状态（已告警，非逐 rank 复现）；worker RNG 依赖 `(seed, epoch, rank)` 重新播种，`seed: null` 仍不保证逐位复现；禁用 `persistent_workers` 有吞吐代价 | 中 |
| TD-044 | `one_cycle` 总步数与 resume/配置约束（epochs 变化或嵌套 warmup） | `dvisionix/training/optim/schedulers.py:109-140,150-190,207-246`（`total_steps` 必须显式或 `epochs × steps_per_epoch`；`linear_warmup` 拒绝 plateau/one_cycle）；`dvisionix/training/trainer.py:894-901,1069-1078`（`scheduler_context` 与每优化步 rank0 step + 广播） | resume 时若改变 `num_epochs` 或每 epoch 优化步数，推导的 `total_steps` 变化 → LR 曲线与旧 run 不衔接；推荐显式 `total_steps`；`one_cycle` 不能与 `linear_warmup` 组合；DDP 同步仍依赖 rank0 广播（`TD-040`） | 中 |
| TD-045 | MaskAP 性能/内存基准未入 CI；`+1e-8` 边界兼容与内部结构变化 | `dvisionix/metrics/segmentation.py:267-276,363-416`（保留 `inter/(union+1e-8)` 与 bbox 粗筛）；`tests/test_metrics/test_mask_ap_memory.py:432,505,581`（缓存复用/不存全分辨率/基准用例） | 本地基准（2.276s→0.031s、42MB→0.03MB）仅本机记录，CI 无耗时/内存回归门禁；数值逐位一致依赖保留 `+1e-8`，若未来对齐 COCO 无 epsilon 口径需 ADR 并更新全部边界用例；`detections/annotations` 不再存 `"mask"` 是内部结构变化，外部脚本若消费私有属性需迁移 | 中 |
| TD-046 | 自定义归一化仅以「配置/sidecar」为来源，checkpoint 不持久化 mean/std | `dvisionix/data/transforms/normalization.py:63-89`；`dvisionix/inference/preprocess.py:134-173,597-614`；`tools/export.py:149-183`；`tools/train.py:410-419`；`dvisionix/training/trainer.py:1521-1575`（checkpoint 字段仅 model/optimizer/scheduler/rng/history/meta/callbacks/task，无 mean/std） | 未配置时回退 ImageNet；旧 checkpoint 或未携带 sidecar/preprocess spec 的隔离推理无法得知自定义归一化，会按 ImageNet 预处理 → 精度下降；自定义 mean/std 训练的旧结论不可比；部署/推理需显式提供 `data.mean/std` 或 sidecar（已随 v2.0.3 发布文档说明） | 中 |
| TD-047 | `training.pretrained_backbone` 旧位置仍在兼容读取 | `dvisionix/config/schema.py:68-71,597-601`；`tools/train.py:691-701`（`model.pretrained_backbone` 优先、旧位置回退） | 旧配置继续可用但每次 schema 校验告警；两处同时写时 `model.pretrained_backbone` 生效；旧位置移除时间未定，迁移完成前保留双入口（`contracts/01-config.md` 迁移说明已随 v2.0.3 发布） | 低 |
| TD-048 | `torch.compile` 运行期回退仅覆盖前向与「非 DDP + 累积窗口首个 micro-batch」 | `dvisionix/training/trainer.py:124-195`（前向回退）、`:811-849`（构造期/首步回退）、`:1105-1149`（反向/其它阶段：窗口中途或 DDP 下切 eager 并中止本次训练） | 后续步失败不会自动重试，只切 eager 并抛带 hint 的 `RuntimeError`，需从最近 checkpoint 重开；DDP/`accumulate_grad_batches>1` 下首步失败无法安全重试；仅 CPU/单卡用例覆盖，无 GPU/多卡 CI（`TD-023`） | 中 |
| TD-049 | 工具 CLI 异常统一捕获与退出码契约仍不完整 | `tools/check_dataset.py:190,250,290`、`tools/init_dataset.py:139-149`（已捕获 `DVisionixError` 并返回非 0）；`tools/train.py:847+`、`tools/infer.py:353-438`、`tools/export.py:245-296`、`tools/benchmark.py:365-400`、`tools/hparam_search.py:106-140`（无统一捕获；`export` 仅 verify 失败显式 `sys.exit(1)`） | `BUG-053` 后领域异常可被统一捕获，但多数 CLI 仍以 traceback 退出/退出码依赖 Python 默认；脚本调用方难以稳定判断失败类型；`contracts/09-tools-cli.md` 的退出码契约缺少机器覆盖 | 中 |
| TD-050 | 配置子键校验覆盖不全：`task`/`training.ema`/`training.scheduler` 等仍可能静默或运行期报错（**`training.ema` 未知键 = `BUG-062`、`task` 段校验与 LinearEvalTask kwargs 吞键 = `BUG-069`，均已登记 open、暂缓修复**） | `dvisionix/config/schema.py:587-593,638-661,663-669`（top-level/training/checkpoint/early_stopping 未知键仅告警；EMA 仅校验 decay，未知键无告警）；`tools/train.py:653-688`（`task` 段任意键透传任务构造）；`dvisionix/training/optim/schedulers.py:277-310`（scheduler 已知键 pop、其余透传 PyTorch；非 plateau `monitor` 有意忽略） | `BUG-049`/`BUG-050` 只补齐 `model`/`data`/`loss`/`metrics` 与 checkpoint/EMA 消费键；`task` 段拼写错误、EMA 未知键已登记 `BUG-062`/`BUG-069`（不在此重复缺陷细节）；本 TD 保留 scheduler 非法键运行期透传与「动态白名单机制覆盖全部配置段」的整体收口；`training.ema` 这类「看起来有校验」的段最易误判 | 中 |
| TD-051 | DDP `drop_last=True` 每 epoch 丢弃尾样本，val 指标基于保留子集 | `dvisionix/training/trainer.py:684-725`（`BUG-032` 取舍：尾样本不参与该 epoch、验证只覆盖保留子集、按实际覆盖样本数加权） | 非整除数据集每 epoch 丢失 `N % world_size` 个样本且不跨 epoch 轮转；小数据集或大 `world_size` 下验证覆盖不足、指标方差变大；历史多卡曲线不可比；如需全量覆盖需调整数据量或改聚合策略（非本批范围） | 中 |
| TD-052 | P2 口径/行为变更使历史基线不可比，统一重跑缺口 | `docs/todo/bugs.md` §4 各条「行为变更」；影响面：`BUG-027`、`BUG-032`、`BUG-033`、`BUG-034`、`BUG-035`、`BUG-038`、`BUG-039`、`BUG-040`、`BUG-041`、`BUG-045`、`BUG-047`、`BUG-050`、`BUG-051`、`BUG-052`、`BUG-055`；`roadmap.md` 的 `RM-v2.1-09` | v2.0.2 及更早的 MaskFormer 语义、全景 PQ/SQ、多标签指标、累积 EMA、one_cycle/DDP 曲线、合成检测数据分布（1→1..3 框）、自定义 mean/std、infer 输出路径与 Results JSON 等不可直接与 v2.1 比较；真实数据 baseline 须在 `RM-v2.1-09` 用统一治理配置重跑（默认 spec 尚未启用 `group_by`/`pred_score_min`/`exclude_background`，当前真实数据结论仍不可信）；**2026-12-15 用户决定：治理与 `RM-v2.1-09` 暂缓，重跑缺口保留**（见 [real-data-audit.md](real-data-audit.md) §5/§8） | 中 |
| TD-053 | `semantic_logits` 键名仍为 logits 命名但值已是概率图 | `dvisionix/models/heads/segmentation/maskformer.py:21-27,84-89`；`dvisionix/models/heads/segmentation/mask2former.py:30-34,106-116`；`dvisionix/models/postprocess.py:71-120` | 公开键名出于兼容保留，但下游若按 logits 再 sigmoid/softmax 会二次变换；自定义消费者与新文档易误读；改名/别名需契约 + ADR（P2 文档已随 v2.0.3 发布说明） | 低 |
| TD-054 | infer 输出目录迁移 + Results JSON `schema_version=1` 的下游兼容 | `tools/infer.py:16-23,238-290,414-438`；`dvisionix/inference/results.py:58-108,285-330,331-375` | 递归目录输出由平铺改为镜像相对目录，依赖旧平铺路径的下游脚本/流水线需迁移（单文件/单层目录仍兼容）；旧 Results JSON 兼容读取但告警，未知 `schema_version` 抛 `InferenceError`；sidecar 同带 `schema_version=1`；无自动迁移工具 | 低 |
| TD-055 | 真实数据审计与 2026-12-15 新问题批次缺少可复现回归：审计脚本/产物仅在 `/tmp/v21_audit`（未入库）；`BUG-056`…`BUG-082` 暂缓修复期间无回归保护 | `docs/todo/real-data-audit.md` §1.2（命令/产物索引）、§8（暂缓决策与重启顺序）；`/tmp/v21_audit/{audit1..6,*.py,*.json,specs/,runs/}`（未入库）；`tests/test_data/test_acceptance_real_data.py`（CI skip，`TD-029`）；治理/内容哈希/伪标签构成审计能力缺口由 `BUG-076`/`BUG-077`/`BUG-078` 跟踪 | 审计结论（4 套盘点、阈值 sweep、1 epoch 冒烟与容差）依赖临时环境，CI 无自动回归；治理与 baseline 暂缓后无持续信号，重启时需整轮重跑；新问题批次暂缓期间修复/回归缺口存在（修复前须复核证据行号）；本 TD 不重复 BUG 根因，只记「审计可复现性与暂缓风险」 | 中 |

## 10. 清理批次建议（维护者速查）

1. **v2.0.2 前**：TD-001、TD-006、TD-008、TD-010（接线/死代码，零行为风险）、TD-023（GPU/AMP CI 门禁）；TD-028 的发布门禁工程部分已随 v2.0.2 补齐（`ADR-0014`），仅剩 ruff 版本双源；TD-002 已随 P2 批次关闭。
2. **v2.1 数据/指标批次**：TD-007、TD-014、TD-018、TD-019、TD-022（已随 BUG-039 缩窄，仅剩检测 mAP 重复计算）、TD-026、TD-027（已缩窄）、TD-029、TD-036、TD-042、TD-043…TD-054（P2 遗留，按对应主题清理）；真实数据 baseline 重跑见 `roadmap.md` 的 `RM-v2.1-09`。
3. **v2.2 部署批次**：TD-020、TD-021（性能）、TD-032（依赖声明）、TD-039（导出 mask 语义验证）、TD-045（MaskAP 性能基准）、TD-046（归一化元信息持久化）、TD-048（compile 回退边界）、TD-049（CLI 异常/退出码）、TD-054（infer 输出与 schema 迁移）。
4. **v3 模型库瘦身**：TD-005、TD-011、TD-013、TD-016、TD-017 决策「补齐语义或移出核心集」，见 `roadmap.md` 的 RM-v3-03（TD-012 已随 `BUG-018` 关闭）。
5. **P0 修复批次遗留**：TD-034（`train_*` 标量口径）随 v2.0.2 DDP 收口；TD-035（框细化概率空间）随 v2.1 检测正确性；TD-036（公开数据集真实链路 E2E）v2.1 前补最小 E2E 或文档标注。
6. **P1 修复批次遗留**：TD-037（Mask2Former +17% 性能，**已获用户接受并记入 ADR-0013**）、TD-038（CircleLoss AMP）、TD-039（mask ONNX）、TD-040（DDP 新语义真机/多机验证）、TD-041（PANet 同 stride 死参数）、TD-042（两处白名单偏保守）随对应批次清理；`TD-012`、`TD-031` 已关闭，保留条目不复用编号。
7. **P2 修复批次遗留**：TD-043（rng_state 结构/worker RNG/persistent_workers）、TD-044（one_cycle resume/总步数）、TD-045（MaskAP 基准与 `+1e-8`）、TD-046（归一化元信息来源）、TD-047（pretrained_backbone 迁移）、TD-048（compile 回退边界）、TD-049（CLI 统一捕获）、TD-050（task/ema/scheduler 子键校验；EMA/task 已登记 `BUG-062`/`BUG-069`）、TD-051（DDP drop_last 取舍）、TD-052（历史基线不可比/重跑；治理与 `RM-v2.1-09` 2026-12-15 暂缓）、TD-053（semantic_logits 命名）、TD-054（infer 输出/schema 迁移）；`TD-002` 已关闭（`BUG-053`），保留条目不复用编号。
8. **暂缓批次（2026-12-15 用户决定）**：真实数据治理（治理 spec/阈值/背景排除）与 `RM-v2.1-09`（`eval.py` + 4 套 baseline）暂缓；新问题批次 `BUG-056`…`BUG-082`（P1 8 / P2 19）暂缓修复、待排期（见 [bugs.md](bugs.md) §5 与 [roadmap.md](roadmap.md) `RM-v2.1-10`）；`TD-055`（审计可复现性/暂缓回归缺口）与 `TD-029`（真实数据 CI skip）在重启时优先处理；`TD-050` 中 EMA/task 子键已转 `BUG-062`/`BUG-069`，剩余 scheduler 透传待收口。
