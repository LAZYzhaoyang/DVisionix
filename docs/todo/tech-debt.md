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
| TD-012 | Swin 缺 shifted-window attention mask 与相对位置偏置 | `dvisionix/models/layers/window_attention.py:16-34`；`dvisionix/models/backbones/swin.py:111-120`（docstring 自述 compact 近似） | 语义与标准 Swin 不同，跨窗口信息泄漏（BUG-018） | 中 |
| TD-013 | ViT FFN 使用 `nn.TransformerEncoderLayer` 默认 ReLU | `dvisionix/models/backbones/vit.py:33-42`（未传 `activation`） | 与 ViT 标准 GELU 不一致；预训练权重迁移/指标不可比 | 中 |
| TD-014 | MobileNetV3/EfficientNetLite 每个 MBConv 一个 stage | `dvisionix/models/backbones/mobilenetv3.py:73-78`；`dvisionix/models/backbones/efficientnet_lite.py:63-66` | `stages` 粒度=block，`out_channels`/`out_indices` 语义异常，与 FPN/PANet 组合需手工挑层（关联 BUG-022） | 中 |
| TD-015 | PixelDecoder 无 mask 位置编码 | `dvisionix/models/necks/pixel_decoder.py:17-40` | Mask2Former 关键组件缺失（关联 BUG-024） | 中 |
| TD-016 | C3k2 只 concat 末层 bottleneck 输出 | `dvisionix/models/layers/c3k2.py:38-53` | 与 YOLOv11 C3k2 跨层 concat 语义不同，cfg 中 `num_blocks` 的深层输出被丢弃 | 低 |
| TD-017 | SwinV2 缺 LayerScale；cosine attention/连续相对位置偏置仅部分实现 | `dvisionix/models/backbones/swinv2.py:1-60`；layers 中 `SwinV2Block` 无 LayerScale 参数 | 与官方 SwinV2 不等价，预训练权重迁移受限 | 低 |
| TD-018 | RetinaNet anchor 与 strides 双份配置（detector 与 loss 各建 AnchorGenerator；FCOS head/loss 各写 strides） | `dvisionix/models/detectors/retinanet.py:51-57`；`dvisionix/models/losses/detection/losses.py:315-317`；`configs/detection/fcos_synthetic.yaml:22,27` | 两处默认值靠「恰好一致」对齐，无交叉校验；配置只改一处时静默错配（关联 BUG-006、BUG-023） | 中 |
| TD-019 | 检测 matcher/assigner 名不副实：HungarianMatcher 的 `cost_giou` 实为 `1-IoU`；MaxIoUAssigner 把忽略区（-1）改成 0 当负样本 | `dvisionix/models/losses/detection/matcher.py:130-140`；`dvisionix/models/losses/detection/assigner.py:250-260` | 与 DETR/RetinaNet 论文口径不一致，训练信号偏差（关联 BUG-015） | 中 |

## 3. 性能（TD-020…TD-022）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-020 | NMS 逐框 `.item()`（每保留一个框一次 device 同步） | `dvisionix/models/postprocess.py:55-73` | 检测推理/验证随框数线性变慢；部署链路延迟不可控 | 高 |
| TD-021 | RetinaNet 每次 decode/forward 重建 grid anchors | `dvisionix/models/detectors/retinanet.py:95-97`；`dvisionix/models/losses/detection/losses.py:341` | 每 batch 重复分配大张量（各层 H*W*A 个框），验证/推理额外开销 | 中 |
| TD-022 | mAP/MaskAP 按 IoU 阈值重复全量遍历；MaskAP 常驻全分辨率 mask | `dvisionix/metrics/detection.py:136-155`；`dvisionix/metrics/segmentation.py:179-241` | 10–12 倍重复匹配 + 大内存（关联 BUG-039） | 中 |

## 4. 测试 / CI 缺口（TD-023…TD-029）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-023 | GPU / DDP / AMP 在 CI 零覆盖（CI 装 CPU-only torch，release 无 GPU） | `.github/workflows/ci.yml:81-93`；`.github/workflows/release.yml` | BUG-001、BUG-002、BUG-003、BUG-004 这类缺陷只在真机暴露；`cuda`/`ddp` marker 长期恒跳过 | 高 |
| TD-024 | 分层清单只覆盖 `models/` 子树 + registry/errors/utils | `docs/architecture/layers.yaml:10-27` | `data/`、`training/`、`metrics/`、`inference/`、`export/`、`config/` 无 R1-R3 机器保障，AGENTS 硬约束只被部分检查 | 中 |
| TD-025 | E2E 门禁只断言 `history.csv` 存在 | `tests/test_e2e_configs.py:185-191`（仅断言运行目录/history.csv/config 落盘，无指标数值断言） | 「配置能跑」≠「训练正确」：NaN/全 0 指标/无 best 也能通过 | 中 |
| TD-026 | decode 数值契约仅覆盖 3/11 检测器（yolo/fcos/retinanet） | `tests/test_models/test_decode_correctness.py:26-28`；`tests/test_model_contracts.py` 只查签名 | 其余 8 个 decode 的标签/坐标对应关系无断言（v1.1.1 解码错位即此类漏洞） | 中 |
| TD-027 | mAP/MaskAP/全景无参考实现对拍（仅全景有等价测试） | `tests/test_metrics/`（仅 `test_panoptic_equivalence.py`） | 指标口径错误难发现；torchmetrics/pycocotools 参考路径未纳入 CI | 中 |
| TD-028 | 发布/打包门禁缺口：release 无测试步骤、无 tag-版本一致性校验；sdist 未校验 tests；ruff 版本 CI pin 与 dev extras 下限双源 | `.github/workflows/release.yml:27-60`；`.github/workflows/ci.yml:35-37`；`pyproject.toml:80-91` | 可发布未测试包/版本漂移，`pip install -r` 工具链不可复现 | 高 |
| TD-029 | 真实数据验收用例恒 skip（CI 无 `project/data`） | `tests/test_data/test_acceptance_real_data.py:1-40`（spec 缺失即 skipif） | 真实数据链路只在手工环境验证，回归信号默认缺失 | 中 |

## 5. 文档债（TD-030…TD-031）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-030 | 重复数字与过时断言：测试/基线数字散落 ≥9 处、旧文档 18 条断言已过时 | `docs/archive/p1-facts-digest.md:83,85`（清单与逐条结论） | 文档漂移（违反 DR-DOC-01 的同步要求），数字口径不一 | 中 |
| TD-031 | CodePlan 章节锚点/路径引用漂移（P1 基线 101 处 / 51 文件） | `docs/archive/p1-facts-digest.md:88-100`（迁移清点与处置原则） | 归档后产生死链/错误锚点，代码注释引用不可执行章节号 | 中 |

## 6. 打包 / 依赖（TD-032…TD-033）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-032 | 依赖声明缺口：`onnxscript` 未进 `export`/`full` extras；`requirements.txt` 是指向 `.[full,dev]` 的指针 | `pyproject.toml:66-90`；`requirements.txt:13`；`dvisionix/export/onnx_exporter.py:264-270` | dynamo 导出按默认安装不可用；`pip install -r` 会装全套重依赖而非最小运行集 | 中 |
| TD-033 | 依赖安全审计仅信息性（`continue-on-error`），无基线/triage 流程 | `.github/workflows/ci.yml:1-14`（门禁分级注释）、audit job | CVE 不阻断发布，也无人负责定期 triage | 低 |

## 7. P0 修复批次遗留与验证缺口（TD-034…TD-036）

| ID | 项 | 证据（file:line） | 影响 / 说明 | 建议优先级 |
|---|---|---|---|---|
| TD-034 | DDP 下 `train_*` epoch 标量仍为各 rank 本地分片（`DR-TRAIN-13` 部分修复） | `dvisionix/training/trainer.py:798-845`（`_run_epoch` 训练循环本地累计）、`:961-983`（`_accumulate_step_logs`）、`:858-894`（仅验证路径走 `_gather_scalar_stats` 全局聚合） | 验证标量已按样本加权全局化（BUG-002），但 `history.csv` 的 `train_loss` 等 `train_*` 仍由各 rank 本地分片写入 → 多卡 `train_loss` 曲线口径未统一、与 `val_*` 不对称（单卡不受影响）；修 BUG-002 时未一并处理 | 中 |
| TD-035 | DINO / RT-DETR-full 框细化在概率空间累加（P1 缺陷，与本批 BUG-005 不是同一根因） | `dvisionix/models/heads/detection/dino.py:206-214`（`box_acc = box_acc + delta` 后统一 `sigmoid()`，`init_boxes` 已来自 sigmoid）、`dvisionix/models/heads/detection/rtdetr_full.py:117,135`（`sel_boxes` 已 sigmoid，再 `(init_boxes + delta).sigmoid()`） | 逐层框细化增量应作用于线性/logit 空间；当前在概率空间累加 → 步长随框尺度漂移、定位精度受损。P0 批次只修了 DN 目标与注意力（BUG-005），本项未修 | 中 |
| TD-036 | 公开数据集预设只用 monkeypatch/临时目录单测，真实下载链路未联网 E2E | `tests/test_data/test_preset_splits.py:133-147`（`monkeypatch` 伪造 `_build_samples`）、`:72-130`（`tmp_path` 目录布局）；`tests/test_data/test_preset_collate.py:89-107,137-149`（伪造 COCO/Cityscapes 样本）；对照 `tests/test_data/test_acceptance_real_data.py:124-140`（无 `project/data` 即 `skipif`） | BUG-007、BUG-008 的修复在「构造参数/目录布局」层有回归证据，但 COCO/VOC/Cityscapes/ADE20K 的真实下载→解析→collate→训练链路未验证 → 预设「真实可用」仍缺端到端证据；建议 v2.1 前补最小 E2E（或文档明确标注「未联网验证」） | 中 |

## 8. 清理批次建议（维护者速查）

1. **v2.0.2 前**：TD-001、TD-002、TD-006、TD-008、TD-010（接线/死代码，零行为风险）、TD-023、TD-028（CI 门禁，与 BUG 回归测试一起落地）。
2. **v2.1 数据/指标批次**：TD-007、TD-014、TD-018、TD-019、TD-022（与 BUG-006、BUG-015、BUG-023、BUG-039 同批）、TD-026、TD-027（补对拍）。
3. **v2.2 部署批次**：TD-020、TD-021（性能）、TD-032（依赖声明）。
4. **v3 模型库瘦身**：TD-005、TD-011、TD-012、TD-013、TD-016、TD-017 决策「补齐语义或移出核心集」，见 `roadmap.md` 的 RM-v3-03。
5. **P0 修复批次遗留**：TD-034（`train_*` 标量口径）随 v2.0.2 DDP 收口；TD-035（框细化概率空间）随 v2.1 检测正确性；TD-036（公开数据集真实链路 E2E）v2.1 前补最小 E2E 或文档标注。
