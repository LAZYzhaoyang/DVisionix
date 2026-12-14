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
| TD-002 | `RegistryError` / `ExportError` 声明后零使用，registry 抛裸异常 | `dvisionix/errors.py:55,99`；`dvisionix/registry.py:54,80-82,109,138`（raise KeyError/TypeError/ValueError） | 调用方无法用 `except DVisionixError` 统一兜底；CLI 退出码契约难建立（根因见 BUG-053） | 高 |
| TD-003 | `PartialFC.remap_labels` 仅测试调用 | `dvisionix/models/heads/classification/partial_fc.py:68`；`tests/test_models/test_v08_phase_b.py:267` | PartialFC 的类别采样训练路径未接线，`num_sample_classes` 配置能力名存实亡 | 中 |
| TD-004 | `DenoisingQueryGenerator.pos_embed` 构建未用，位置编码以 zeros 占位 | `dvisionix/models/layers/detr_denoising.py:39,95-98` | DN query 无位置信息，去噪分支输入退化（BUG-005 的一部分） | 中 |
| TD-005 | `MultiScaleDeformableAttentionV2` 仅注册 + 单测，无模型/配置选用 | `dvisionix/models/layers/deformable_attention.py:93-151`；detectors 全库无引用 | 未验证实现占用公开 API，`model-zoo` 类文档易误报「已支持」 | 低 |
| TD-006 | FPN/PANet 额外层（P6/P7）已实现但零配置接线、零测试 | `dvisionix/models/necks/fpn.py:49-55`；`dvisionix/models/necks/panet.py:46-52`；`configs/` 无 `num_outs` | `extra_convs` 为死分支；小目标扩展能力「看起来有、实际没验证」 | 中 |
| TD-007 | `training/evaluation.py` 的 `evaluate_detection`/`evaluate_panoptic` 零调用，`evaluate_mask_ap` 仅测试 | `dvisionix/training/evaluation.py:22,62,166`；`tests/test_training/test_mask_ap.py:82` | 两套评估路径（Trainer 内建指标 vs evaluation 工具）并存，口径漂移风险 | 中 |
| TD-008 | 公开入口零调用：`Trainer.predict` / `TrainingLogger.close` / `get_device_info` | `dvisionix/training/trainer.py:892`；`dvisionix/utils/logging/training.py:125`；`dvisionix/utils/device.py:47` | 死 API；TB writer/handler 未显式关闭，靠 GC 释放（多实验脚本会占句柄） | 低 |
| TD-009 | `DistillCallback` 仅编程式入口，配置不可达 | `dvisionix/training/callbacks/distill.py:19`；`dvisionix/training/builder.py:14-78`（无蒸馏键） | 与「配置驱动」定位不符；能力声明只能靠手写代码兑现 | 低 |
| TD-010 | `ExportResult` 缺 `__bool__`（`VerifyReport` 有） | `dvisionix/export/base.py:169-175` vs `:185-193` | 旧「返回空串=失败」的真值判断无法表达，`if result:` 恒真 | 低 |

## 2. 未验证 / 简化实现（TD-011…TD-019）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-011 | MiT 编码器无 self-attention（仅 conv + MixFFN） | `dvisionix/models/backbones/mit.py:41-56` | 与 SegFormer 论文/预训练权重不等价，「Transformer 骨干」名不副实 | 中 |
| TD-012 | ✅ 已关闭（`BUG-018` fixed@2c341f6）：Swin shift region mask 与 WindowAttention 相对位置偏置均已实现 | `dvisionix/models/layers/window_attention.py:33-230`（shift mask + RPB）、`dvisionix/models/backbones/swin.py:92-116`（shift>0 接入） | 原债务「跨窗口泄漏 + 无 RPB」已消除；与官方 Swin 的剩余差异只在 compact 堆叠（层数/维度可配、权重不互导，见 TD-017 与 `docs/domain/model-dev-rules.md`） | —（已关闭） |
| TD-013 | ViT FFN 使用 `nn.TransformerEncoderLayer` 默认 ReLU | `dvisionix/models/backbones/vit.py:33-42`（未传 `activation`） | 与 ViT 标准 GELU 不一致；预训练权重迁移/指标不可比 | 中 |
| TD-014 | MobileNetV3/EfficientNetLite 每个 MBConv 一个 stage（stages 粒度=block） | `dvisionix/models/backbones/mobilenetv3.py:73-78`；`dvisionix/models/backbones/efficientnet_lite.py:63-66`；`dvisionix/models/necks/panet.py:24-33`（同 stride 自适应） | `stages` 粒度=block，`out_channels`/`out_indices` 语义与官方分 stage 不同；`BUG-022` 修复后与 FPN/PANet 组合不再崩（同 stride 自适应），但选层仍需手工；预训练权重迁移语义不标准 | 中 |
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
| TD-022 | mAP/MaskAP 按 IoU 阈值重复全量遍历；MaskAP 常驻全分辨率 mask | `dvisionix/metrics/detection.py:136-155`；`dvisionix/metrics/segmentation.py:179-241` | 10–12 倍重复匹配 + 大内存（关联 BUG-039） | 中 |

## 4. 测试 / CI 缺口（TD-023…TD-029）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-023 | GPU / AMP(CUDA) 在 CI 零覆盖；DDP 的 CPU gloo 路径已纳入 CI（P1 批次补充） | `.github/workflows/ci.yml:81-93`（CPU-only torch、`cuda` 用例 skip、release 无 GPU） | 真实 NCCL / GPU 专属路径（`test_ddp_smoke.py`、`test_ema_cuda_resume.py` 等）仍只能人工验证；CPU gloo 的 DDP 用例（`test_ddp_cpu.py`、`test_ddp_validation_decode.py`、`test_ddp_mask2former.py`、`test_early_stopping_restore.py`）已在 CI 运行，覆盖 `BUG-001`/`BUG-002`/`BUG-003`/`BUG-024`/`BUG-029` 的 DDP 语义 | 高 |
| TD-024 | 分层清单只覆盖 `models/` 子树 + registry/errors/utils | `docs/architecture/layers.yaml:10-27` | `data/`、`training/`、`metrics/`、`inference/`、`export/`、`config/` 无 R1-R3 机器保障，AGENTS 硬约束只被部分检查 | 中 |
| TD-025 | 官方配置 E2E 门禁仍只断言产物存在（history.csv/config.resolved.yaml 落盘），无指标数值断言 | `tests/test_e2e_configs.py:175-195`（仅断言运行目录/history.csv/config 落盘）；P1 批次在 `test_linear_eval_metrics.py`、`test_config_metric_forms.py` 用 slow CLI E2E 补了 best.pt/指标断言 | 「配置能跑」≠「训练正确」：通用门禁里 NaN/全 0 指标/无 best 仍可能通过；建议把关键配置的指标断言收敛进门禁 | 中 |
| TD-026 | decode 数值契约仅覆盖 3/11 检测器（yolo/fcos/retinanet） | `tests/test_models/test_decode_correctness.py:26-28`；`tests/test_model_contracts.py` 只查签名 | 其余 8 个 decode 的标签/坐标对应关系无断言（v1.1.1 解码错位即此类漏洞） | 中 |
| TD-027 | mAP/MaskAP/全景无参考实现对拍（仅全景有等价测试） | `tests/test_metrics/`（仅 `test_panoptic_equivalence.py`） | 指标口径错误难发现；torchmetrics/pycocotools 参考路径未纳入 CI | 中 |
| TD-028 | ⚠️ **已缩窄**（发布门禁工程部分随 v2.0.2 补齐，2026-12-14）：release 新增 `verify` job（tag-版本一致性 + `pytest -m "not slow"`）、`build` 加 `needs: verify`、build 阶段校验 sdist 内容与 wheel/sdist 版本；新增 `MANIFEST.in` 与 `tests/test_packaging.py` sdist 契约（`ADR-0014`）。**剩余**：ruff 版本 CI pin 与 dev extras 下限双源未收口 | 证据：`.github/workflows/release.yml`（verify/build job）、`MANIFEST.in`、`tests/test_packaging.py`、`docs/decisions/0014-release-gates.md`；原缺口（无测试/无 tag 校验/sdist 未校验）已有机器证据 | 可发布未测试包/版本漂移的缺口已关闭；剩余真实边界：ruff 版本双源（`pip install -r` 可复现性）、PyPI/TestPyPI environment 需人工登记、TestPyPI 链路未实跑、GitHub Actions 上尚未实跑（见 `ADR-0014` §4） | 中 |
| TD-029 | 真实数据验收用例恒 skip（CI 无 `project/data`） | `tests/test_data/test_acceptance_real_data.py:1-40`（spec 缺失即 skipif） | 真实数据链路只在手工环境验证，回归信号默认缺失 | 中 |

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
| TD-040 | P1 批次新增 DDP 语义（checkpoint schema v2 history 合并、EarlyStopping rank0 广播、Mask2Former 全层）仅在 CPU gloo 2 rank 验证，无多卡真机/多机 CI 覆盖 | `tests/test_training/test_ddp_mask2former.py`、`tests/test_training/test_early_stopping_restore.py:387`（CPU gloo 2 rank）；`tests/test_training/test_resume_history.py`（单进程） | NCCL/多机下的广播、恢复与 history 合并未验证；多机能力本身仍未实现（`LIM-010`）；发布前建议 2 卡 NCCL 复跑（P1 批次已人工通过检测/分类回归） | 中 |
| TD-041 | PANet 同 stride 组合下 `downsample_convs[i]` 成为未使用参数（`BUG-022` fixed@660de55 的代价） | `dvisionix/models/necks/panet.py:48-51,120-135`（同 stride 分支跳过 `downsample_convs`，构建期无法按 stride 条件构建） | 相邻层同 stride 的组合在 DDP `find_unused_parameters=false`（默认）下会因未使用参数中断，需开 `training.find_unused_parameters: true` 或忽略该分支；GPU 上该卷积的显存/初始化开销仍在 | 中 |
| TD-042 | 本批两处「白名单偏保守」的漏检风险：`check_docs.py` 的否定/历史语境白名单宁可漏报；`config` 的 `data` 段封闭白名单可能拒绝合法扩展键 | `tools/check_docs.py:116-160,655-690`（`STALE_CLAIM_NEGATION_HINTS`：段落含「旧/过时/错误示例」等即跳过，规则只覆盖已知 5 类口径）；`dvisionix/config/schema.py:137,463-470`（`DATA_KEYS` 封闭白名单，未知键直接 `ConfigError`） | 前者：未来新的文档-实现口径漂移可能不被机器捕获（`BUG-054` 修复的已知代价，宁可漏报不误报）；后者：自定义数据库/外部工具若在 `data` 段写扩展键会被拒绝（可改走 `spec`/自定义 kwargs），属可用性 vs 严格性的取舍 | 中 |

## 9. 清理批次建议（维护者速查）

1. **v2.0.2 前**：TD-001、TD-002、TD-006、TD-008、TD-010（接线/死代码，零行为风险）、TD-023（GPU/AMP CI 门禁）；TD-028 的发布门禁工程部分已随 v2.0.2 补齐（`ADR-0014`），仅剩 ruff 版本双源。
2. **v2.1 数据/指标批次**：TD-007、TD-014、TD-018、TD-019、TD-022（关联 BUG-039）、TD-026、TD-027（补对拍）。
3. **v2.2 部署批次**：TD-020、TD-021（性能）、TD-032（依赖声明）、TD-039（导出 mask 语义验证）。
4. **v3 模型库瘦身**：TD-005、TD-011、TD-013、TD-016、TD-017 决策「补齐语义或移出核心集」，见 `roadmap.md` 的 RM-v3-03（TD-012 已随 `BUG-018` 关闭）。
5. **P0 修复批次遗留**：TD-034（`train_*` 标量口径）随 v2.0.2 DDP 收口；TD-035（框细化概率空间）随 v2.1 检测正确性；TD-036（公开数据集真实链路 E2E）v2.1 前补最小 E2E 或文档标注。
6. **P1 修复批次遗留**：TD-037（Mask2Former +17% 性能，**已获用户接受并记入 ADR-0013**）、TD-038（CircleLoss AMP）、TD-039（mask ONNX）、TD-040（DDP 新语义真机/多机验证）、TD-041（PANet 同 stride 死参数）、TD-042（两处白名单偏保守）随对应批次清理；`TD-012`、`TD-031` 已关闭，保留条目不复用编号。
