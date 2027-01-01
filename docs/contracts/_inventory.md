# API 资产清单（自动生成，勿手改）

> 状态: 生效（由 `tools/gen_docs_inventory.py` 自动生成）
> 受众: agent / maintainer
> 更新触发: 注册表 / 公开导出 / CLI / 异常 / 配置键变化后，运行 `python tools/gen_docs_inventory.py` 重新生成
> 相关: `docs/contracts/README.md`、`docs/todo/status.md`
> 生成: `python tools/gen_docs_inventory.py`
> 基线: commit `7a8b25e`，生成于 2027-01-01 03:26:42

本文件是契约文档的**覆盖兜底**：契约按模块手写（`01-config.md`…`09-tools-cli.md`），本清单由代码自动生成，
用于核对「代码里存在的公开 API 是否都在契约/inventory 中出现」。**不要手工编辑本文件**（末尾人工维护区除外）。

## 1. 注册表（运行时 `Registry.keys()`，唯一计数口径）

- 注册表 **13** 个；注册键 **420** 条；唯一实现 **214** 个。
- 计数以运行时为准：装饰器行数 ≠ 注册键数（TASKS 为循环注册）；别名键与类名键并存。

### BACKBONES（26 键）

| 注册键 | 目标 | 位置 | docstring 首行 |
|---|---|---|---|
| `CSPDarknetBackbone` / `cspdarknet_backbone` | CSPDarknetBackbone | `dvisionix/models/backbones/cspdarknet.py:15` | CSPDarknet（YOLOv5 风格）骨干：stem（6x6 stride2）+ 4 个 stage（3x3 stride2 + CSP）。 |
| `ConvNeXtBackbone` / `convnext_backbone` | ConvNeXtBackbone | `dvisionix/models/backbones/convnext.py:15` | ConvNeXt 骨干：stem（4x4 stride4）+ 4 个 stage（2x2 stride2 下采样 + N 个 ConvNeXtBlock）。 |
| `ConvNeXtV2Backbone` / `convnextv2_backbone` | ConvNeXtV2Backbone | `dvisionix/models/backbones/convnextv2.py:15` | ConvNeXtV2 骨干：stem（4x4 stride4）+ 4 个 stage（2x2 stride2 + ConvNeXtV2Block，GRN 替代 LayerScale）。 |
| `EfficientNetLiteBackbone` / `efficientnet_lite_backbone` | EfficientNetLiteBackbone | `dvisionix/models/backbones/efficientnet_lite.py:15` | EfficientNet-lite（B0 缩放）骨干：stem（3x3 stride2）+ 7 个 MBConv 阶段（stride 2/4/8/16/32/32/32）。 |
| `FeatureBackboneBase` / `feature_backbone_base` | FeatureBackboneBase | `dvisionix/models/backbones/feature.py:60` | 内置骨干通用实现：给定 stage 列表，自动推导 out_channels / num_features。 |
| `MiTBackbone` / `mit_backbone` | MiTBackbone | `dvisionix/models/backbones/mit.py:15` | SegFormer MiT 编码器：overlap patch embed（首层 7x7 stride4，后续 3x3 stride2）+ MixFFN 块。 |
| `MobileNetV3Backbone` / `mobilenetv3_backbone` | MobileNetV3Backbone | `dvisionix/models/backbones/mobilenetv3.py:15` | MobileNetV3-lite 骨干：stem（3x3 stride2）+ 5 个 MBConv 阶段。 |
| `SequentialBackbone` / `sequential_backbone` | SequentialBackbone | `dvisionix/models/backbones/sequential.py:31` | 用 layer 配置列表拼装的顺序骨干网络。 |
| `SwinBackbone` / `swin_backbone` | SwinBackbone | `dvisionix/models/backbones/swin.py:22` | Swin-lite 骨干：patch embed（4x4 stride4）+ 4 个 stage（PatchMerging + N 个 SwinBlock）。 |
| `SwinV2Backbone` / `swinv2_backbone` | SwinV2Backbone | `dvisionix/models/backbones/swinv2.py:15` | SwinV2-lite：patch embed（4x4 stride4）+ 4 个 stage（PatchMerging + SwinV2Block）。 |
| `TimmBackbone` / `timm_backbone` | TimmBackbone | `dvisionix/models/backbones/timm_backbone.py:39` | timm 骨干网络封装（特征提取器）。 |
| `TimmClassifier` / `timm_classifier` | TimmClassifier | `dvisionix/models/backbones/timm_backbone.py:111` | 基于 timm 骨干的分类模型（骨干 + 线性分类头），骨干与分类头解耦。 |
| `ViTBackbone` / `vit_backbone` | ViTBackbone | `dvisionix/models/backbones/vit.py:17` | ViT 骨干：patch embed（p x p stride p）-> Transformer encoder -> LayerNorm -> 网格特征。 |

### DATASETS（23 键）

| 注册键 | 目标 | 位置 | docstring 首行 |
|---|---|---|---|
| `ADE20KDataset` / `ade20k` | ADE20KDataset | `dvisionix/data/presets.py:717` | ADE20K 分割数据集（``images/{split}/ADE_train_*.jpg`` + ``annotations/{split}/ADE_train_*.png``）。 |
| `BaseDataset` / `base_dataset` | BaseDataset | `dvisionix/data/base.py:39` | 所有数据集的基类。 |
| `CIFAR100Dataset` / `cifar100` | CIFAR100Dataset | `dvisionix/data/presets.py:462` | CIFAR-100 分类数据集。 |
| `CIFAR10Dataset` / `cifar10` | CIFAR10Dataset | `dvisionix/data/presets.py:424` | CIFAR-10 分类数据集（需 ``torchvision``，自动下载）。 |
| `CityscapesDataset` / `cityscapes` | CityscapesDataset | `dvisionix/data/presets.py:691` | Cityscapes 分割数据集（mask 的 labelIds 在取样本时重映射为 trainIds）。 |
| `CocoDetectionDataset` / `coco` / `coco_detection` | CocoDetectionDataset | `dvisionix/data/presets.py:562` | COCO 检测数据集（需 pycocotools）。 |
| `CustomDataset` / `custom` | CustomDataset | `dvisionix/data/datasets/custom.py:17` | 最简自定义数据集：传入 samples 列表 + transforms 即可。 |
| `ImageFolderDataset` / `imagefolder` | ImageFolderDataset | `dvisionix/data/presets.py:418` | ImageFolder 分类数据集（``root/{class_name}/*.jpg``）。 |
| `ImageNetDataset` / `imagenet` | ImageNetDataset | `dvisionix/data/presets.py:497` | ImageNet 分类数据集（用 ImageFolder 风格 ``root/{train,val}/{wnid}/*.JPEG``）。 |
| `VOCDetectionDataset` / `voc_detection` | VOCDetectionDataset | `dvisionix/data/presets.py:596` | Pascal VOC 检测数据集（torchvision.datasets.VOCDetection 包装）。 |
| `VOCSegmentationDataset` / `voc_segmentation` | VOCSegmentationDataset | `dvisionix/data/presets.py:759` | Pascal VOC 分割数据集（labelIds 0..20 已 0-based，255 为边界 ignore）。 |

### EXPORTERS（2 键）

| 注册键 | 目标 | 位置 | docstring 首行 |
|---|---|---|---|
| `onnx` | ONNXExporter | `dvisionix/export/onnx_exporter.py:79` | ONNX 模型导出器。 |
| `tensorrt` | TensorRTExporter | `dvisionix/export/tensorrt.py:18` | TensorRT 导出器扩展点（尚未实现）。 |

### HEADS（81 键）

| 注册键 | 目标 | 位置 | docstring 首行 |
|---|---|---|---|
| `AdaFaceHead` / `adaface` / `adaface_head` | AdaFaceHead | `dvisionix/models/heads/classification/adaface.py:14` | AdaFace：margin 随特征范数自适应（低质量样本用小 margin）。 |
| `ArcFaceHead` / `arcface` / `arcface_head` | ArcFaceHead | `dvisionix/models/heads/classification/arcface.py:16` | ArcFace 度量学习头：特征与类中心 L2 归一化，输出 s*cos(theta)。 |
| `BiSeNetHead` / `bisenet_head` | BiSeNetHead | `dvisionix/models/heads/segmentation/bisenet.py:14` | BiSeNet-lite 分割头：细节分支（局部卷积）+ 全局上下文分支（GAP+1x1），融合后输出。 |
| `CenterNetHead` / `centernet_head` | CenterNetHead | `dvisionix/models/heads/detection/centernet.py:12` | CenterNet 风格单阶段头：中心点热图 + 宽高 + 偏移。 |
| `CircleLossHead` / `circle_loss` / `circle_loss_head` | CircleLossHead | `dvisionix/models/heads/classification/circle.py:14` | Circle Loss 头部：归一化特征与类中心，输出 s*cos(theta)。 |
| `ClsHead` / `cls_head` / `linear_cls_head` | ClsHead | `dvisionix/models/heads/classification/linear.py:12` | 线性分类头：特征向量 -> logits (B, num_classes)。 |
| `CosFaceHead` / `cosface` / `cosface_head` | CosFaceHead | `dvisionix/models/heads/classification/cosface.py:14` | CosFace：logits = s * (cos(theta) - m)（目标类），其余 s * cos(theta)。 |
| `CurricularFaceHead` / `curricularface` / `curricularface_head` | CurricularFaceHead | `dvisionix/models/heads/classification/curricularface.py:14` | CurricularFace（compact）：目标类施加随难度自适应的角度 margin。 |
| `DETRHead` / `detr_head` | DETRHead | `dvisionix/models/heads/detection/detr.py:14` | DETR head：单层特征 -> transformer -> (logits, boxes)。 |
| `DINODetrHead` / `dino_head` | DINODetrHead | `dvisionix/models/heads/detection/dino.py:22` | DINO-lite：多尺度可变形编码器 -> 混合 query 选择 -> 解码器（可变形交叉注意力）+ box 细化。 |
| `DeepLabV3Head` / `deeplabv3_head` | DeepLabV3Head | `dvisionix/models/heads/segmentation/deeplabv3.py:14` | DeepLabV3 分割头（ASPP）。 |
| `DeepLabV3PlusHead` / `deeplabv3plus_head` | DeepLabV3PlusHead | `dvisionix/models/heads/segmentation/deeplabv3plus.py:14` | DeepLabV3+ 分割头：高层特征经 ASPP，低层特征 1x1 对齐后 concat 解码。 |
| `DeformableDETRHead` / `deformable_detr_head` | DeformableDETRHead | `dvisionix/models/heads/detection/deformable_detr.py:18` | Deformable DETR-lite：多尺度可变形编码器 + query 解码器（自注意力 + 可变形交叉注意力）。 |
| `FCNHead` / `fcn_head` | FCNHead | `dvisionix/models/heads/segmentation/fcn.py:13` | FCN 风格分割头：conv3x3 + conv1x1 -> logits。 |
| `FCOSHead` / `fcos_head` | FCOSHead | `dvisionix/models/heads/detection/fcos.py:16` | FCOS anchor-free 检测头（多尺度）。 |
| `Mask2FormerHead` / `mask2former_head` | Mask2FormerHead | `dvisionix/models/heads/segmentation/mask2former.py:15` | Mask2Former-lite：FPN 像素解码器 + mask attention transformer 解码器。 |
| `MaskFormerHead` / `maskformer_head` | MaskFormerHead | `dvisionix/models/heads/segmentation/maskformer.py:15` | MaskFormer-lite：query 解码器 + 像素解码器，输出逐类语义概率图。 |
| `MultiLabelHead` / `multi_label` / `multi_label_head` | MultiLabelHead | `dvisionix/models/heads/classification/multi_label.py:12` | 多标签分类头：逐标签 logits（配合 BCEWithLogits 损失）。 |
| `NMSFreeYOLOHead` / `yolo_v10_head` | NMSFreeYOLOHead | `dvisionix/models/heads/detection/nmsfree_yolo.py:10` | YOLOv10 风格解耦头：结构与 YOLOHead 一致，但训练配合 one-to-one 匹配损失 |
| `NormFaceHead` / `normface` / `normface_head` | NormFaceHead | `dvisionix/models/heads/classification/normface.py:14` | NormFace：归一化特征与类中心后计算 s*cos(theta)（无 margin）。 |
| `PSPHead` / `psp_head` | PSPHead | `dvisionix/models/heads/segmentation/psp.py:14` | PSPNet 分割头：多尺度金字塔池化（1/2/3/6 bins）融合上下文后输出类别 logits。 |
| `PartialFCHead` / `partial_fc` / `partial_fc_head` | PartialFCHead | `dvisionix/models/heads/classification/partial_fc.py:16` | PartialFC（compact）：每步仅对采样类别子集计算 logits，降低大规模类别显存/算力开销。 |
| `RTDETRFullHead` / `rtdetr_full_head` | RTDETRFullHead | `dvisionix/models/heads/detection/rtdetr_full.py:18` | RT-DETR 增强版（compact）：多尺度可变形编码器 -> IoU-aware query selection -> transformer 解码器。 |
| `RTDETRHead` / `rtdetr_head` | RTDETRHead | `dvisionix/models/heads/detection/rtdetr.py:14` | RT-DETR-lite：多尺度特征经混合编码器融合 -> 按类别分数选 top-k query -> |
| `RetinaNetHead` / `retinanet_head` | RetinaNetHead | `dvisionix/models/heads/detection/retinanet.py:16` | RetinaNet anchor-based 检测头（多尺度，每位置 num_anchors 个 anchor）。 |
| `SegFormerHead` / `segformer_head` | SegFormerHead | `dvisionix/models/heads/segmentation/segformer.py:14` | SegFormer MLP 解码头：多级特征上采样到最高分辨率后 concat -> MLP -> logits。 |
| `SegFormerV2Head` / `segformer_v2_head` | SegFormerV2Head | `dvisionix/models/heads/segmentation/segformer_v2.py:15` | SegFormer 变体解码头：每层 overlap patch embed（4x4 stride2）下采样后过 N 个 |
| `SegFormerV3Head` / `segformer_v3_head` | SegFormerV3Head | `dvisionix/models/heads/segmentation/segformer_v3.py:15` | SegFormerV3-lite 解码头：每层 overlap patch embed（4x4 stride2）+ MixFFN 增强， |
| `SegHead` / `seg_head` | SegHead | `dvisionix/models/heads/segmentation/seg.py:13` | 简单分割头：1x1 卷积将特征图映射到类别 logits。 |
| `SimCLRHead` / `simclr` / `simclr_head` | SimCLRHead | `dvisionix/models/heads/classification/simclr.py:12` | SimCLR 风格投影头：MLP（d -> hidden -> out_dim），把表示投影到对比空间。 |
| `SphereFaceHead` / `sphereface` / `sphereface_head` | SphereFaceHead | `dvisionix/models/heads/classification/sphereface.py:14` | SphereFace：目标类角度乘以 margin（cos(m*theta)）。 |
| `SwinUNetDecoder` / `swin_unet_decoder` | SwinUNetDecoder | `dvisionix/models/heads/segmentation/swin_unet.py:14` | Swin-UNet 风格解码器：多尺度特征统一通道后，从最深层 PatchExpand 上采样并与跳连特征相加。 |
| `UNetDecoder` / `unet_decoder` | UNetDecoder | `dvisionix/models/heads/segmentation/unet.py:14` | U-Net 风格解码器：多尺度特征（高->低）上采样 + 跳跃连接 -> logits。 |
| `UPerNetHead` / `upernet_head` | UPerNetHead | `dvisionix/models/heads/segmentation/upernet.py:14` | UPerNet 解码头：多尺度特征自顶向下融合（FPN 风格）+ 顶层 PPM，输出类别 logits。 |
| `YOLOHead` / `yolo_head` | YOLOHead | `dvisionix/models/heads/detection/yolo.py:16` | YOLOv8 风格解耦头：cls 分支 + reg 分支（ltrb 距离，除以 stride 归一化）。 |

### LAYERS（96 键）

| 注册键 | 目标 | 位置 | docstring 首行 |
|---|---|---|---|
| `Add` / `add` | Add | `dvisionix/models/composer.py:1395` | 对多个分支逐个元素相加；严格检查形状一致，拒绝广播。 |
| `C3k2Block` / `c3k2_block` | C3k2Block | `dvisionix/models/layers/c3k2.py:13` | C3k2（YOLOv11）：1x1 分流 -> k 个 3x3 Bottleneck -> concat -> 1x1 输出。 |
| `CSPLayer` / `csp_layer` | CSPLayer | `dvisionix/models/layers/csp.py:13` | CSP 瓶颈块：主分支（1x1 -> N 个 Bottleneck）+ 短接分支（1x1），concat 后 1x1 输出。 |
| `Concat` / `concat` | Concat | `dvisionix/models/composer.py:1457` | 按 dim 拼接多个分支；要求来源/语义/非拼接轴一致，不做自动 reshape/广播。 |
| `ContinuousRelativePositionBias` / `continuous_relative_position_bias` | ContinuousRelativePositionBias | `dvisionix/models/layers/relative_position_bias.py:12` | SwinV2 的 log-spaced 连续相对位置偏置：位置差经 log 编码后由 MLP 映射为每头偏置。 |
| `ConvNeXtBlock` / `convnext_block` | ConvNeXtBlock | `dvisionix/models/layers/convnext.py:13` | ConvNeXt 块：7x7 深度可分离 -> 逐通道 LN -> 1x1 扩展 -> GELU -> 1x1 收缩 -> 层缩放。 |
| `ConvNeXtV2Block` / `convnextv2_block` | ConvNeXtV2Block | `dvisionix/models/layers/convnextv2.py:14` | ConvNeXtV2 块：7x7 DWConv -> LayerNorm2d -> 1x1 扩展 -> GELU -> 1x1 收缩 -> GRN -> DropPath。 |
| `ConvNormAct` / `conv_norm_act` | ConvNormAct | `dvisionix/models/layers/basic.py:19` | Conv2d + Norm + Activation 的常用组合块。 |
| `DeformableDecoderLayer` / `deformable_decoder_layer` | DeformableDecoderLayer | `dvisionix/models/layers/transformer.py:40` | 可变形解码器层：自注意力 + 可变形交叉注意力 + FFN（DeformableDETR / RT-DETR 共用）。 |
| `DeformableEncoderLayer` / `deformable_encoder_layer` | DeformableEncoderLayer | `dvisionix/models/layers/transformer.py:12` | 可变形编码器层：多尺度可变形自注意力 + FFN（DeformableDETR / RT-DETR 共用）。 |
| `DenoisingQueryGenerator` / `denoising_query_generator` | DenoisingQueryGenerator | `dvisionix/models/layers/detr_denoising.py:13` | 对每个 GT 生成正/负噪声 query（compact：每 GT 各 1 个正、1 个负样本）。 |
| `DropPath` / `drop_path` | DropPath | `dvisionix/models/layers/basic.py:138` | 随机深度（Stochastic Depth）——按样本随机丢弃残差分支。 |
| `EELANLayer` / `eelan_layer` | EELANLayer | `dvisionix/models/layers/elan.py:54` | E-ELAN（YOLOv7 风格）层：双支路各自串行 3x3，支路 2 交叉接收支路 1 的中间输出。 |
| `ELANLayer` / `elan_layer` | ELANLayer | `dvisionix/models/layers/elan.py:15` | ELAN 块：1x1 分双支路，一支串行 N 个 3x3，与另一支路及各中间输出 concat 后 1x1 输出。 |
| `GRN` / `grn` | GRN | `dvisionix/models/layers/grn.py:12` | 全局响应归一化（ConvNeXtV2）：官方 ``out = x + gamma * (x * Nx) + beta``。 |
| `GlobalAvgPool` / `global_avg_pool` | GlobalAvgPool | `dvisionix/models/composer.py:1864` | 单级特征图 -> 全局平均池化向量；多级输入须先 select_level。 |
| `Identity` / `identity` | Identity | `dvisionix/models/composer.py:711` | 恒等组合。 |
| `L2Normalize` / `l2_normalize` | L2Normalize | `dvisionix/models/composer.py:1986` | 显式 L2 归一化；不改变通道数/来源元数据，只声明 normalization='l2'。 |
| `LayerNorm2d` / `layer_norm2d` | LayerNorm2d | `dvisionix/models/layers/norm.py:12` | 逐通道 LayerNorm（channels_first，(B, C, H, W) 上对每个通道做 LN）。 |
| `LinearProjection` / `linear_projection` | LinearProjection | `dvisionix/models/composer.py:1924` | 向量的显式线性投影（feature_vector -> feature_vector）。 |
| `MBConvBlock` / `mbconv_block` | MBConvBlock | `dvisionix/models/layers/mbconv.py:13` | MBConv（MobileNetV2/V3 倒残差）块。 |
| `MLP` / `mlp` | MLP | `dvisionix/models/layers/basic.py:74` | 两层 MLP（Linear -> Act -> Dropout -> Linear -> Dropout）。 |
| `MixFFN` / `mix_ffn` | MixFFN | `dvisionix/models/layers/transformer.py:85` | MixFFN（SegFormer）：LN -> 3x3 深度卷积 -> MLP 扩展/收缩 -> 残差。 |
| `MultiScaleDeformableAttention` / `multi_scale_deformable_attention` | MultiScaleDeformableAttention | `dvisionix/models/layers/deformable_attention.py:18` | 多尺度可变形注意力。 |
| `MultiScaleDeformableAttentionV2` / `multi_scale_deformable_attention_v2` | MultiScaleDeformableAttentionV2 | `dvisionix/models/layers/deformable_attention.py:106` | 多尺度可变形注意力 V2：在 compact 版基础上增强——分层参考点 + 按层尺度归一采样偏移。 |
| `NativeBatchNorm2d` / `batch_norm2d` | NativeBatchNorm2d | `dvisionix/models/composer.py:530` | 最小原生 BatchNorm2d 包装。 |
| `NativeConv2d` / `conv2d` | NativeConv2d | `dvisionix/models/composer.py:403` | 最小原生 Conv2d 包装（受控 LAYERS 条目）。 |
| `NativeFlatten` / `flatten` | NativeFlatten | `dvisionix/models/composer.py:626` | 最小原生 Flatten 包装（默认从 dim 1 展平）。 |
| `NativeGelu` / `gelu` | NativeGelu | `dvisionix/models/composer.py:617` | 无参数激活的共同规格/前向实现。 |
| `NativeLinear` / `linear` | NativeLinear | `dvisionix/models/composer.py:484` | 最小原生 Linear 包装（feature_vector -> feature_vector）。 |
| `NativeRelu` / `relu` | NativeRelu | `dvisionix/models/composer.py:608` | 无参数激活的共同规格/前向实现。 |
| `PSABlock` / `psa_block` | PSABlock | `dvisionix/models/layers/psa.py:13` | PSA（Position-Sensitive Attention，YOLOv11）：1x1 分流 -> 分组自注意力 -> concat -> 1x1。 |
| `Parallel` / `parallel` | Parallel | `dvisionix/models/composer.py:1006` | 并行分支组合：返回按 branches 顺序排列的输出列表。 |
| `PatchExpand` / `patch_expand` | PatchExpand | `dvisionix/models/layers/patch_ops.py:41` | Swin-UNet PatchExpand：LayerNorm -> Linear(2x) -> PixelShuffle(2)（通道减半、空间翻倍）。 |
| `PatchMerging` / `patch_merging` | PatchMerging | `dvisionix/models/layers/patch_ops.py:13` | 2x2 patch 合并：通道 x4 -> LayerNorm -> Linear -> 2x，空间减半。 |
| `QuerySelection` / `query_selection` | QuerySelection | `dvisionix/models/layers/query_selection.py:12` | 混合 query 选择：按类别分数取 top-k encoder token 作为 decoder query，并输出 anchor 框。 |
| `Repeat` / `repeat` | Repeat | `dvisionix/models/composer.py:843` | 重复同一模块结构；默认每份参数独立（逐个构建/深拷贝）。 |
| `Residual` / `residual` | Residual | `dvisionix/models/composer.py:931` | 残差组合：output = input + branch(input)，不做 PyTorch 广播。 |
| `ReversibleBlock` / `reversible_block` | ReversibleBlock | `dvisionix/models/layers/reversible.py:13` | 可逆残差块：y1 = x1 + F(x2)；y2 = x2 + G(y1)；逆向 x2 = y2 - G(y1)，x1 = y1 - F(x2)。 |
| `SEBlock` / `se` | SEBlock | `dvisionix/models/layers/basic.py:105` | Squeeze-and-Excitation 通道注意力模块。 |
| `Select` / `select` | Select | `dvisionix/models/composer.py:1311` | 从分支序列/映射中选择一个输出（按 key/index）。 |
| `SelectLevel` / `select_level` | SelectLevel | `dvisionix/models/composer.py:1656` | 从多级特征序列中选择 index 对应层级（不静默丢层）。 |
| `Sequential` / `sequential` | Sequential | `dvisionix/models/composer.py:730` | 顺序组合；子阶段接受模块实例或受控配置字典。 |
| `SwinV2Block` / `swinv2_block` | SwinV2Block | `dvisionix/models/layers/swinv2.py:21` | SwinV2 块：cosine window 注意力 + 连续相对位置偏置 + res-post-norm + MLP。 |
| `TokenToFeatureMap` / `token_to_feature_map` | TokenToFeatureMap | `dvisionix/models/composer.py:1741` | 将 spatial tokens 转为特征图；必须显式提供 grid/prefix/order。 |
| `WindowAttention` / `window_attention` | WindowAttention | `dvisionix/models/layers/window_attention.py:138` | 窗口多头注意力（Swin 家族共享）。输入 (B, N, C)（N = 窗口内 token 数）。 |
| `timm_conv_norm_act` | _TimmLayerFactory | `external` | 把 ``create_timm_layer`` 适配为可注册到 LAYERS 的可调用工厂。 |
| `timm_drop_path` | _TimmLayerFactory | `external` | 把 ``create_timm_layer`` 适配为可注册到 LAYERS 的可调用工厂。 |
| `timm_mlp` | _TimmLayerFactory | `external` | 把 ``create_timm_layer`` 适配为可注册到 LAYERS 的可调用工厂。 |
| `timm_squeeze_excite` | _TimmLayerFactory | `external` | 把 ``create_timm_layer`` 适配为可注册到 LAYERS 的可调用工厂。 |

### LOSSES（48 键）

| 注册键 | 目标 | 位置 | docstring 首行 |
|---|---|---|---|
| `BinaryCrossEntropy` / `binary_cross_entropy` | BinaryCrossEntropy | `dvisionix/models/losses/classification.py:91` | 多标签分类损失（BCE with logits，逐标签二分类）。 |
| `CIoULoss` / `ciou` | CIoULoss | `dvisionix/models/losses/detection/box_loss.py:73` | 所有损失函数的基类。 |
| `CenterNetLoss` / `centernet_detection` | CenterNetLoss | `dvisionix/models/losses/detection/losses.py:752` | CenterNet 损失：penalty-reduced Focal（热图）+ L1（宽高 / 偏移，仅中心点）。 |
| `CircleLoss` / `circle_loss` | CircleLoss | `dvisionix/models/losses/classification.py:107` | Circle Loss：对目标类 / 非目标类相似度分别施加自适应 margin（Sun et al. 2020）。 |
| `CombinedSegmentationLoss` / `combined_segmentation` | CombinedSegmentationLoss | `dvisionix/models/losses/segmentation.py:53` | 分割组合损失：CrossEntropy + Dice。 |
| `CrossEntropy` / `cross_entropy` | CrossEntropy | `dvisionix/models/losses/classification.py:16` | 分类 / 分割通用的交叉熵损失（支持 ignore_index 与 label_smoothing）。 |
| `DETRLoss` / `detr_detection` | DETRLoss | `dvisionix/models/losses/detection/losses.py:537` | DETR set-based 损失：匈牙利匹配 + CE(cls) + L1 + GIoU(box)。 |
| `DINOLoss` / `dino_detection` | DINOLoss | `dvisionix/models/losses/detection/losses.py:926` | DINO-lite 损失：主头 DETRLoss + 去噪分支损失（对比去噪：正样本参与分类+框回归，负样本仅分类）。 |
| `DiceLoss` / `dice` | DiceLoss | `dvisionix/models/losses/segmentation.py:14` | Dice Loss，对类别不平衡不敏感（向量化 one-hot 构造）。 |
| `DistillationLoss` / `distillation` | DistillationLoss | `dvisionix/models/losses/classification.py:243` | 知识蒸馏损失：CE(硬标签) + alpha * KL(学生, 教师 soft targets)。 |
| `FCOSDetectionLoss` / `fcos_detection` | FCOSDetectionLoss | `dvisionix/models/losses/detection/losses.py:150` | FCOS 检测损失：Focal(cls) + GIoU/L1(reg) + BCE(center-ness)。 |
| `FeatureDistillLoss` / `feature_distill` | FeatureDistillLoss | `dvisionix/models/losses/classification.py:216` | 特征蒸馏损失：student / teacher 中间特征对齐（MSE，可选 L2 归一化）。 |
| `FocalLoss` / `focal` | FocalLoss | `dvisionix/models/losses/classification.py:43` | Focal Loss：缓解类别不平衡，降低易分样本权重。 |
| `GIoULoss` / `giou` | GIoULoss | `dvisionix/models/losses/detection/box_loss.py:42` | 所有损失函数的基类。 |
| `GridDetectionLoss` / `grid_detection` | GridDetectionLoss | `dvisionix/models/losses/detection/losses.py:50` | 单阶段网格检测损失（配合 GridAssigner 使用；DetectionTask 默认损失）。 |
| `InfoNCELoss` / `info_nce` | InfoNCELoss | `dvisionix/models/losses/classification.py:188` | InfoNCE 对比损失（SimCLR 风格）：双视角 z1/z2，对角线为正样本对。 |
| `L1BoxLoss` / `l1_box` | L1BoxLoss | `dvisionix/models/losses/detection/box_loss.py:118` | 所有损失函数的基类。 |
| `MaskFormerLoss` / `maskformer_loss` | MaskFormerLoss | `dvisionix/models/losses/segmentation.py:90` | Mask2Former 风格 mask 分类损失：匈牙利匹配（类 + Dice 代价）+ CE + Dice + BCE。 |
| `ObjectnessLoss` / `objectness` | ObjectnessLoss | `dvisionix/models/losses/detection/losses.py:40` | Objectness BCE-with-logits 损失。 |
| `OneToOneYOLOLoss` / `yolo_v10_detection` | OneToOneYOLOLoss | `dvisionix/models/losses/detection/losses.py:647` | YOLOv10 风格 one-to-one 损失：每个 GT 只匹配一个最高质量预测（cls_score * IoU）， |
| `RetinaNetLoss` / `retinanet_detection` | RetinaNetLoss | `dvisionix/models/losses/detection/losses.py:297` | RetinaNet 检测损失：SigmoidFocal(cls) + SmoothL1(reg)。 |
| `SigmoidFocalLoss` / `sigmoid_focal` | SigmoidFocalLoss | `dvisionix/models/losses/detection/losses.py:121` | BCE 版 Focal Loss（RetinaNet / FCOS 分类分支）。 |
| `YOLOLoss` / `yolo_detection` | YOLOLoss | `dvisionix/models/losses/detection/losses.py:411` | YOLOv8 风格损失：SigmoidFocal(cls) + GIoU/L1(reg)，TaskAlignedAssigner 分配。 |
| `YOLOv9Loss` / `yolo_v9_detection` | YOLOv9Loss | `dvisionix/models/losses/detection/losses.py:878` | YOLOv9-lite 损失：主头 YOLOLoss + PGI 辅助头损失（aux_weight 加权，仅训练）。 |

### METRICS（41 键）

| 注册键 | 目标 | 位置 | docstring 首行 |
|---|---|---|---|
| `Accuracy` / `accuracy` | Accuracy | `dvisionix/metrics/classification.py:169` | Top-1 准确率。 |
| `ClassificationMetrics` / `classification_metrics` | ClassificationMetrics | `dvisionix/metrics/presets.py:161` | 分类默认指标组合：accuracy / precision / recall / f1。 |
| `DetectionMetrics` / `detection_metrics` | DetectionMetrics | `dvisionix/metrics/presets.py:237` | 检测默认指标组合：mAP / mAP_50 / mAP_75。 |
| `DiceScore` / `dice_score` | DiceScore | `dvisionix/metrics/segmentation.py:220` | Dice 系数（等价于 F1，逐类后取均值）。 |
| `F1Score` / `f1_score` | F1Score | `dvisionix/metrics/classification.py:258` | F1 分数。 |
| `MaskAveragePrecision` / `mask_ap` | MaskAveragePrecision | `dvisionix/metrics/segmentation.py:319` | COCO 风格 mask mAP（按类别、IoU 阈值 0.5:0.95，101-point 插值）。 |
| `MeanAveragePrecision` / `map` / `mean_average_precision` | MeanAveragePrecision | `dvisionix/metrics/detection.py:77` | COCO-style mean Average Precision。 |
| `MeanIoU` / `mean_iou` | MeanIoU | `dvisionix/metrics/segmentation.py:140` | 平均交并比（mIoU）。 |
| `MultiLabelAccuracy` / `multi_label_accuracy` | MultiLabelAccuracy | `dvisionix/metrics/multilabel.py:140` | 多标签准确率。 |
| `MultiLabelAveragePrecision` / `multi_label_map` | MultiLabelAveragePrecision | `dvisionix/metrics/multilabel.py:370` | 多标签逐类 Average Precision 与宏平均 mAP（101-point 插值）。 |
| `MultiLabelF1Score` / `multi_label_f1` | MultiLabelF1Score | `dvisionix/metrics/multilabel.py:341` | 多标签 F1 分数（逐标签 ``2TP/(2TP+FP+FN)`` 后按 average 归约）。 |
| `MultiLabelMetrics` / `multi_label_metrics` | MultiLabelMetrics | `dvisionix/metrics/presets.py:178` | 多标签分类默认指标组合：ml_accuracy / ml_precision / ml_recall / ml_f1 / ml_map。 |
| `MultiLabelPrecision` / `multi_label_precision` | MultiLabelPrecision | `dvisionix/metrics/multilabel.py:283` | 多标签精确率（逐标签 TP/(TP+FP) 后按 average 归约）。 |
| `MultiLabelRecall` / `multi_label_recall` | MultiLabelRecall | `dvisionix/metrics/multilabel.py:312` | 多标签召回率（逐标签 TP/(TP+FN) 后按 average 归约）。 |
| `PanopticQuality` / `panoptic_quality` | PanopticQuality | `dvisionix/metrics/panoptic.py:27` | 全景分割 PQ / SQ / RQ 指标。 |
| `PixelAccuracy` / `pixel_accuracy` | PixelAccuracy | `dvisionix/metrics/segmentation.py:185` | 像素准确率。 |
| `Precision` / `precision` | Precision | `dvisionix/metrics/classification.py:222` | 精确率（Precision）。 |
| `Recall` / `recall` | Recall | `dvisionix/metrics/classification.py:240` | 召回率（Recall）。 |
| `SegmentationMetrics` / `segmentation_metrics` | SegmentationMetrics | `dvisionix/metrics/presets.py:207` | 分割默认指标组合：mIoU / pixel_accuracy。 |
| `TopKAccuracy` / `top_k_accuracy` | TopKAccuracy | `dvisionix/metrics/classification.py:193` | Top-K 准确率（要求输入为 (B, C) logits）。 |

### MODELS（36 键）

| 注册键 | 目标 | 位置 | docstring 首行 |
|---|---|---|---|
| `CenterNetDetector` / `centernet` | CenterNetDetector | `dvisionix/models/detectors/centernet.py:15` | CenterNet：骨干单尺度特征 -> CenterNetHead（heatmap/wh/offset）-> 峰值解码。 |
| `ChainModel` / `chain_model` | ChainModel | `dvisionix/models/composer.py:2039` | 受控顺序链模型：``stages`` 逐阶段连接，仅做顺序必须兼容的连接。 |
| `DETRDetector` / `detr` | DETRDetector | `dvisionix/models/detectors/detr.py:12` | DETR：backbone（单层特征）-> DETRHead（transformer + 类别/框 FFN）。 |
| `DINODetrDetector` / `dinodetr` | DINODetrDetector | `dvisionix/models/detectors/dino.py:12` | DINO-lite：多尺度骨干 -> DINODetrHead（去噪训练需要 batch，needs_batch=True）。 |
| `DeformableDETRDetector` / `deformable_detr` | DeformableDETRDetector | `dvisionix/models/detectors/deformable_detr.py:12` | Deformable DETR-lite：多尺度骨干 -> DeformableDETRHead -> 复用 detr_decode。 |
| `EmbeddingModel` / `embedding_model` | EmbeddingModel | `dvisionix/models/embedding.py:98` | Controlled retrieval embedding model (no task capability declaration). |
| `FCOSDetector` / `fcos` | FCOSDetector | `dvisionix/models/detectors/fcos.py:25` | FCOS anchor-free 单阶段检测器。 |
| `LinearClassifier` / `linear_classifier` | LinearClassifier | `dvisionix/models/classifiers/linear.py:14` | 骨干 + 分类头组合模型（替代旧的 generalized 分类分支）。 |
| `MultiTaskClassifier` / `multi_task_classifier` | MultiTaskClassifier | `dvisionix/models/classifiers/multi_task.py:34` | 共享骨干 + 每任务一个分类头，按样本的 ``task`` 路由到对应头。 |
| `NMSFreeYOLODetector` / `yolo_v10` | NMSFreeYOLODetector | `dvisionix/models/detectors/nmsfree_yolo.py:14` | YOLOv10-lite：NMSFreeYOLOHead + OneToOneYOLOLoss 训练，推理直接 top-k（免 NMS）。 |
| `RTDETRDetector` / `rtdetr` | RTDETRDetector | `dvisionix/models/detectors/rtdetr.py:12` | RT-DETR-lite：backbone（多尺度）+ RTDETRHead（混合编码器 + query 选择）。 |
| `RTDETRFullDetector` / `rtdetr_full` | RTDETRFullDetector | `dvisionix/models/detectors/rtdetr_full.py:12` | RT-DETR 增强版：多尺度骨干 -> RTDETRFullHead（可变形编码器 + IoU-aware 选择）-> 复用 detr_decode。 |
| `RetinaNetDetector` / `retinanet` | RetinaNetDetector | `dvisionix/models/detectors/retinanet.py:27` | RetinaNet anchor-based 单阶段检测器。 |
| `SegmentationModel` / `segmentation_model` | SegmentationModel | `dvisionix/models/segmenters/base.py:17` | 骨干 + 分割头组合模型（可选 neck）。 |
| `SharedTowerModel` / `shared_tower_model` | SharedTowerModel | `dvisionix/models/composer.py:2101` | 固定 query/reference 双输入共享编码器与共享层模型。 |
| `SwinUNet` / `swin_unet` | SwinUNet | `dvisionix/models/segmenters/swin_unet.py:15` | Swin-UNet 完整装配：SwinBackbone（多尺度 encoder）+ SwinUNetDecoder（PatchExpand + 跳连）。 |
| `YOLODetector` / `yolo` | YOLODetector | `dvisionix/models/detectors/yolo.py:15` | YOLOv8 风格单阶段检测器（复用 backbone + neck + YOLOHead）。 |
| `YOLOv9Detector` / `yolo_v9` | YOLOv9Detector | `dvisionix/models/detectors/yolov9.py:15` | YOLOv9-lite：E-ELAN/可逆骨干 + neck + 主 YOLOHead + 浅层 PGI 辅助头（仅训练）。 |

### NECKS（6 键）

| 注册键 | 目标 | 位置 | docstring 首行 |
|---|---|---|---|
| `FPN` / `fpn` | FPN | `dvisionix/models/necks/fpn.py:17` | Feature Pyramid Network。 |
| `PANet` / `panet` | PANet | `dvisionix/models/necks/panet.py:37` | PANet 颈部：输入多尺度特征列表（自底向上、高分辨率到低分辨率）。 |
| `PixelDecoder` / `pixel_decoder` | PixelDecoder | `dvisionix/models/necks/pixel_decoder.py:13` | 轻量 FPN 像素解码器：多尺度特征自顶向下融合到统一通道。 |

### OPTIMIZERS（4 键）

| 注册键 | 目标 | 位置 | docstring 首行 |
|---|---|---|---|
| `adam` | Adam | `external` | Implements Adam algorithm. |
| `adamw` | AdamW | `external` | Implements AdamW algorithm, where weight decay does not accumulate in the momentum nor variance. |
| `rmsprop` | RMSprop | `external` | Implements RMSprop algorithm. |
| `sgd` | SGD | `external` | Implements stochastic gradient descent (optionally with momentum). |

### SCHEDULERS（9 键）

| 注册键 | 目标 | 位置 | docstring 首行 |
|---|---|---|---|
| `cosine` / `cosine_annealing` | _cosine | `dvisionix/training/optim/schedulers.py:71` | — |
| `linear_warmup` / `warmup` | _linear_warmup | `dvisionix/training/optim/schedulers.py:109` | 线性 warmup（epoch 级）后交棒给主调度器（SequentialLR）。 |
| `multi_step` | _multi_step | `dvisionix/training/optim/schedulers.py:100` | — |
| `one_cycle` | _one_cycle | `dvisionix/training/optim/schedulers.py:150` | 按 **optimizer step** 调度的 OneCycleLR（`BUG-035`）。 |
| `plateau` / `reduce_on_plateau` | _reduce_on_plateau | `dvisionix/training/optim/schedulers.py:77` | — |
| `step` | _step | `dvisionix/training/optim/schedulers.py:96` | — |

### TASKS（8 键）

| 注册键 | 目标 | 位置 | docstring 首行 |
|---|---|---|---|
| `ClassificationTask` | ClassificationTask | `dvisionix/training/tasks/classification.py:16` | 图像分类任务。 |
| `DetectionTask` | DetectionTask | `dvisionix/training/tasks/detection.py:16` | 目标检测任务。 |
| `LinearEvalTask` | LinearEvalTask | `dvisionix/training/tasks/linear_eval.py:18` | 线性评估：冻结模型 backbone（eval 模式 + 不更新），仅训练任务持有的线性头。 |
| `MaskFormerTask` | MaskFormerTask | `dvisionix/training/tasks/maskformer.py:18` | 实例分割任务（Mask2Former 风格）。 |
| `MultiLabelTask` | MultiLabelTask | `dvisionix/training/tasks/multi_label.py:43` | 多标签分类任务：模型输出逐标签 logits，配合 BCEWithLogits 损失。 |
| `MultiTaskClassificationTask` | MultiTaskClassificationTask | `dvisionix/training/tasks/multi_task_classification.py:136` | 多任务分类任务：路由式共享骨干 + 每任务一个分类头。 |
| `SegmentationTask` | SegmentationTask | `dvisionix/training/tasks/segmentation.py:16` | 语义分割任务。 |
| `SimCLRTask` | SimCLRTask | `dvisionix/training/tasks/simclr.py:15` | SimCLR 自监督任务：模型输出两个增强视图的投影（SimCLRHead），InfoNCELoss 拉近正对。 |

### TRANSFORMS（40 键）

| 注册键 | 目标 | 位置 | docstring 首行 |
|---|---|---|---|
| `AlbumentationsWrapper` / `albumentations` | AlbumentationsWrapper | `dvisionix/data/transforms/third_party.py:25` | 把 ``albumentations.Compose`` 适配为 ``BaseTransform`` 协议。 |
| `BoxSyncPad` / `box_sync_pad` | BoxSyncPad | `dvisionix/data/transforms/geometric.py:212` | 将 image pad 到目标尺寸（右下 pad），boxes 坐标不变。 |
| `BoxSyncRandomCrop` / `box_sync_random_crop` | BoxSyncRandomCrop | `dvisionix/data/transforms/geometric.py:167` | 随机裁剪 image/mask，同步平移 boxes 并丢弃越界后为空的 box。 |
| `BoxSyncRandomHorizontalFlip` / `box_sync_random_hflip` | BoxSyncRandomHorizontalFlip | `dvisionix/data/transforms/geometric.py:139` | 随机水平翻转 image + 同步翻转 boxes。 |
| `BoxSyncResize` / `box_sync_resize` | BoxSyncResize | `dvisionix/data/transforms/geometric.py:90` | resize image + 同步缩放 boxes（xyxy）+ mask。 |
| `BoxesToTensor` / `boxes_to_tensor` | BoxesToTensor | `dvisionix/data/transforms/labels.py:26` | ``boxes`` (N, 4) -> torch.float32 Tensor；``labels`` -> torch.long。 |
| `CenterCrop` / `center_crop` | CenterCrop | `dvisionix/data/transforms/image.py:137` | 中心裁剪（仅 image）。 |
| `ClassificationTransforms` / `classification_transforms` | ClassificationTransforms | `dvisionix/data/transforms/__init__.py:92` | 分类预设 pipeline（train=True/False）—— 兼容旧 API。 |
| `ColorJitter` / `color_jitter` | ColorJitter | `dvisionix/data/transforms/image.py:164` | 亮度/对比度/饱和度随机扰动（仅 image）。 |
| `DetectionTransforms` / `detection_transforms` | DetectionTransforms | `dvisionix/data/transforms/__init__.py:114` | 检测预设 pipeline。 |
| `ImageNormalize` / `normalize` | ImageNormalize | `dvisionix/data/transforms/image.py:194` | 像素归一化（uint8 -> float32 / scale -> (x - mean) / std）。 |
| `ImageResize` / `image_resize` | ImageResize | `dvisionix/data/transforms/image.py:23` | 仅调整 image 大小（不同步处理 box/mask）。 |
| `LabelToTensor` / `label_to_tensor` | LabelToTensor | `dvisionix/data/transforms/labels.py:13` | ``label`` (int / list[int]) -> torch.LongTensor。 |
| `MaskToTensor` / `mask_to_tensor` | MaskToTensor | `dvisionix/data/transforms/labels.py:41` | ``mask`` -> ``torch.long`` Tensor，并校验形状与取值。 |
| `RandomCrop` / `random_crop` | RandomCrop | `dvisionix/data/transforms/image.py:110` | 随机裁剪（仅 image）。 |
| `RandomHorizontalFlip` / `random_hflip` | RandomHorizontalFlip | `dvisionix/data/transforms/image.py:40` | 随机水平翻转（仅 image）。 |
| `RandomVerticalFlip` / `random_vflip` | RandomVerticalFlip | `dvisionix/data/transforms/image.py:56` | 随机垂直翻转（仅 image）。 |
| `SegmentationTransforms` / `segmentation_transforms` | SegmentationTransforms | `dvisionix/data/transforms/__init__.py:143` | 分割预设 pipeline。 |
| `SimCLRTransforms` / `simclr_transforms` | SimCLRTransforms | `dvisionix/data/transforms/simclr.py:17` | SimCLR 风格双视角增强：对同一图像生成两个增强视图（image1 / image2）。 |
| `ToTensor` / `to_tensor` | ToTensor | `dvisionix/data/transforms/image.py:218` | numpy (H, W, C) -> torch.Tensor (C, H, W) float32。 |

## 2. 公开导出（各包 `__all__`）

### `dvisionix`（25 项）

- 导出：`data`、`models`、`training`、`metrics`、`utils`、`config`、`export`、`inference`、`__version__`、`Registry`、`build_from_cfg`、`MODELS`、`BACKBONES`、`NECKS`、`HEADS`、`LOSSES`、`DATASETS`、`TRANSFORMS`、`TASKS`、`METRICS`、`build_model`、`build_task`、`build_loss`、`build_metric`、`build_dataset`

### `dvisionix.config`（2 项）

- 导出：`Config`、`parse_cli_options`

### `dvisionix.data`（42 项）

- 导出：`Sample`、`ImageInfo`、`ImageMode`、`NormalizationSpec`、`BaseDataset`、`CustomDataset`、`DVXDataset`、`DVXDatasetSpec`、`V2DatasetSpec`、`PartitionManifest`、`SampleRef`、`generate_partition_manifest`、`load_spec`、`transforms`、`presets`、`detection_collate`、`segmentation_collate`、`BaseTransform`、`TransformPipeline`、`build_transform`、`build_pipeline`、`ImageResize`、`RandomHorizontalFlip`、`RandomVerticalFlip`、`RandomCrop`、`CenterCrop`、`ColorJitter`、`ImageNormalize`、`ToTensor`、`BoxSyncResize`、`BoxSyncRandomHorizontalFlip`、`BoxSyncRandomCrop`、`BoxSyncPad`、`LabelToTensor`、`BoxesToTensor`、`MaskToTensor`、`AlbumentationsWrapper`、`ClassificationTransforms`、`DetectionTransforms`、`SegmentationTransforms`、`DATASETS`、`build_dataset`

### `dvisionix.models`（179 项）

- 导出：`BaseModel`、`TASK_TYPES`、`model_task_types`、`EmbeddingModel`、`TimmBackbone`、`TimmClassifier`、`SequentialBackbone`、`FeatureBackboneBase`、`ConvNeXtBackbone`、`CSPDarknetBackbone`、`MobileNetV3Backbone`、`ViTBackbone`、`SwinBackbone`、`ConvNeXtV2Backbone`、`EfficientNetLiteBackbone`、`MiTBackbone`、`SwinV2Backbone`、`list_timm_models`、`build_layer`、`build_norm_layer`、`build_activation_layer`、`ConvNormAct`、`MLP`、`SEBlock`、`DropPath`、`create_timm_layer`、`list_timm_layers`、`nms`、`batched_nms`、`box_iou`、`fcos_decode`、`retinanet_decode`、`yolo_decode`、`detr_decode`、`maskformer_decode`、`LinearClassifier`、`MultiTaskClassifier`、`SegmentationModel`、`SwinUNet`、`SingleStageDetector`、`AnchorGenerator`、`FCOSDetector`、`RetinaNetDetector`、`YOLODetector`、`DETRDetector`、`DINODetrDetector`、`RTDETRDetector`、`RTDETRFullDetector`、`CenterNetDetector`、`NMSFreeYOLODetector`、`YOLOv9Detector`、`DeformableDETRDetector`、`FPN`、`PANet`、`ClsHead`、`SegHead`、`FCNHead`、`DeepLabV3Head`、`UNetDecoder`、`SegFormerHead`、`MaskFormerHead`、`ArcFaceHead`、`MultiLabelHead`、`CosFaceHead`、`SphereFaceHead`、`AdaFaceHead`、`FCOSHead`、`RetinaNetHead`、`YOLOHead`、`DETRHead`、`RTDETRHead`、`BaseLoss`、`LossComposer`、`build_loss`、`build_losses`、`compute_loss`、`CrossEntropy`、`FocalLoss`、`BinaryCrossEntropy`、`DistillationLoss`、`DiceLoss`、`MaskFormerLoss`、`CombinedSegmentationLoss`、`GridAssigner`、`GridDetectionLoss`、`ObjectnessLoss`、`GIoULoss`、`CIoULoss`、`L1BoxLoss`、`FCOSAssigner`、`MaxIoUAssigner`、`ATSSAssigner`、`TaskAlignedAssigner`、`SigmoidFocalLoss`、`FCOSDetectionLoss`、`RetinaNetLoss`、`DETRLoss`、`YOLOLoss`、`C3k2Block`、`CSPLayer`、`ConvNeXtBlock`、`ConvNeXtV2Block`、`ContinuousRelativePositionBias`、`DeformableDecoderLayer`、`DeformableEncoderLayer`、`DenoisingQueryGenerator`、`EELANLayer`、`ELANLayer`、`GRN`、`LayerNorm2d`、`MBConvBlock`、`MixFFN`、`MultiScaleDeformableAttention`、`MultiScaleDeformableAttentionV2`、`PSABlock`、`PatchExpand`、`PatchMerging`、`PositionEmbeddingSine`、`QuerySelection`、`ReversibleBlock`、`SwinV2Block`、`WindowAttention`、`window_partition`、`window_reverse`、`PixelDecoder`、`BiSeNetHead`、`CenterNetHead`、`CircleLossHead`、`CurricularFaceHead`、`DINODetrHead`、`DeepLabV3PlusHead`、`DeformableDETRHead`、`Mask2FormerHead`、`NMSFreeYOLOHead`、`NormFaceHead`、`PartialFCHead`、`PSPHead`、`RTDETRHead`、`RTDETRFullHead`、`SegFormerV2Head`、`SegFormerV3Head`、`SimCLRHead`、`SwinUNetDecoder`、`UPerNetHead`、`CenterNetLoss`、`CircleLoss`、`DINOLoss`、`FeatureDistillLoss`、`InfoNCELoss`、`OneToOneYOLOLoss`、`YOLOv9Loss`、`ChainModel`、`SharedTowerModel`、`NativeConv2d`、`NativeLinear`、`NativeBatchNorm2d`、`NativeRelu`、`NativeGelu`、`NativeFlatten`、`Identity`、`Sequential`、`Repeat`、`Residual`、`Parallel`、`Select`、`Add`、`Concat`、`SelectLevel`、`TokenToFeatureMap`、`GlobalAvgPool`、`LinearProjection`、`L2Normalize`、`MODELS`、`NECKS`、`HEADS`、`LAYERS`、`build_model`、`build_neck`、`build_head`
- ⚠️ 重复项：`RTDETRHead`

### `dvisionix.training`（35 项）

- 导出：`Trainer`、`BaseTask`、`ClassificationTask`、`DetectionTask`、`LinearEvalTask`、`SegmentationTask`、`MultiLabelTask`、`MultiTaskClassificationTask`、`MaskFormerTask`、`SimCLRTask`、`build_task`、`Callback`、`CallbackList`、`ProgressBar`、`ModelCheckpoint`、`EarlyStopping`、`EMA`、`DistillCallback`、`OPTIMIZERS`、`build_optimizer`、`SCHEDULERS`、`build_scheduler`、`evaluate_detection`、`evaluate_mask_ap`、`evaluate_panoptic`、`panoptic_decode`、`default_work_root`、`resolve_work_dir`、`hash_config`、`find_latest_run`、`find_checkpoint`、`dump_config`、`build_callbacks`、`build_trainer`、`load_backbone`

### `dvisionix.metrics`（26 项）

- 导出：`BaseMetric`、`Accuracy`、`TopKAccuracy`、`Precision`、`Recall`、`F1Score`、`MultiLabelAccuracy`、`MultiLabelPrecision`、`MultiLabelRecall`、`MultiLabelF1Score`、`MultiLabelAveragePrecision`、`MeanIoU`、`PixelAccuracy`、`MaskAveragePrecision`、`PanopticQuality`、`DiceScore`、`MeanAveragePrecision`、`MetricCollection`、`build_single_metric`、`get_preset_metrics`、`ClassificationMetrics`、`MultiLabelMetrics`、`SegmentationMetrics`、`DetectionMetrics`、`METRICS`、`build_metric`

### `dvisionix.inference`（9 项）

- 导出：`PreprocessSpec`、`PreprocessMeta`、`PreprocessPipeline`、`Results`、`BasePredictor`、`ClassificationPredictor`、`DetectionPredictor`、`SegmentationPredictor`、`build_predictor`

### `dvisionix.export`（7 项）

- 导出：`ONNXExporter`、`BaseExporter`、`ExportResult`、`VerifyReport`、`EXPORTERS`、`build_exporter`、`TensorRTExporter`

### `dvisionix.utils`（9 项）

- 导出：`get_device`、`get_device_info`、`set_seed`、`move_to_device`、`get_logger`、`format_metrics`、`log_metrics`、`TrainingLogger`、`TensorBoardWriter`

## 3. CLI 参数（AST 扫描 `tools/*.py`）

| 脚本 | 参数 | 默认 | 必填 | 说明（首句） |
|---|---|---|---|---|
| `benchmark.py` | `--scenario` | 'all' |  | 场景名或 all |
| `benchmark.py` | `--repeat` | 3 |  | 每个场景的重复次数 |
| `benchmark.py` | `--isolate` | — |  | 每个场景独立子进程（含峰值内存） |
| `benchmark.py` | `--json` | None |  | 把结果写入 JSON 文件 |
| `benchmark.py` | `--json-stdout` | — |  | 仅输出 JSON（内部使用） |
| `benchmark.py` | `--list` | — |  | 列出所有场景 |
| `build_model_package.py` | `--config` | — | 是 | YAML config (approved representative rou |
| `build_model_package.py` | `--checkpoint` | — | 是 | pure state_dict .pt/.pth (or --trusted f |
| `build_model_package.py` | `--output` | — | 是 | new package directory (must not exist; p |
| `build_model_package.py` | `--classes` | None |  | classes JSON (required for classificatio |
| `build_model_package.py` | `--trusted` | — |  | explicitly allow deserializing a full Tr |
| `check_dataset.py` | `--spec` | None |  | version: 2 dvx_dataset.yaml 路径（与 --prese |
| `check_dataset.py` | `--json` | — |  | 以 JSON 输出（stdout 只有 JSON） |
| `check_dataset.py` | `--preset` | None |  | 公开数据集预设注册名（如 coco / voc_detection / city |
| `check_dataset.py` | `--preset-root` | None |  | --preset 的数据根目录 |
| `check_dataset.py` | `--preset-split` | 'train' |  | --preset 使用的 split（train/val，由 train=Tru |
| `check_dataset.py` | `--preset-year` | None |  | --preset 的年份覆盖 |
| `check_dataset.py` | `--split-preview` | — |  | 显示 v2 spec 切分的每个 split 样本数与（分类/多任务）每类分布 |
| `check_dataset.py` | `--pred-score-min` | None |  | 临时覆盖 source.labelme.pred_score_min 做伪标签阈 |
| `check_dataset.py` | `--group-audit` | — |  | 审计 group/session 跨 split（未配置 splits.grou |
| `check_layering.py` | `--root` | None |  | 仓库根目录（默认本脚本上两级） |
| `check_layering.py` | `--manifest` | None |  | 分层清单路径（默认 <root>/docs/architecture/layer |
| `check_layering.py` | `--json` | — |  | 以 JSON 输出检查结果 |
| `check_layering.py` | `--no-fail` | — |  | 有违规时仍返回退出码 0（仅用于报告） |
| `convert_dataset.py` | `--spec` | — | 是 | version: 2 dvx_dataset.yaml 路径 |
| `convert_dataset.py` | `--out` | — | 是 | 新的独立输出目录（不得位于源 root 内） |
| `convert_dataset.py` | `--mode` | — | 是 | reference=仅索引引用源媒体；copy=复制媒体到输出 data/ |
| `convert_dataset.py` | `--report` | None |  | 可选 JSON 报告路径（排他新建，不得已存在） |
| `evaluate.py` | `--config` | — | 是 | YAML config path |
| `evaluate.py` | `--checkpoint` | — | 是 | 纯 state_dict 或完整 Trainer checkpoint（后者需  |
| `evaluate.py` | `--split` | 'val' |  | 评价分区（扩展数据集自定义 split；内置默认 val，DVX 可用其声明分区 |
| `evaluate.py` | `--trusted` | — |  | allow loading a full Trainer checkpoint  |
| `evaluate.py` | `--plugin` | [] |  | explicitly authorize an extension plugin |
| `evaluate.py` | `--output` | None |  | optional JSON report destination |
| `evaluate.py` | `--work-dir` | None |  | optional evaluation work dir |
| `evaluate.py` | `--cfg-options` | [] |  | override config, e.g. data.root=/path |
| `export.py` | `--config` | — | 是 | YAML config path |
| `export.py` | `--checkpoint` | — | 是 | model checkpoint path (.pt/.pth) |
| `export.py` | `--output` | — | 是 | output model path, e.g. model.onnx |
| `export.py` | `--format` | 'onnx' |  | export format (default: onnx) |
| `export.py` | `--dynamic-batch` | — |  | export dynamic batch dimension (default: |
| `export.py` | `--opset` | （动态） |  |  |
| `export.py` | `--verify` | — |  | verify ONNX outputs against PyTorch (exi |
| `export.py` | `--trusted` | — |  | allow loading a full Trainer checkpoint  |
| `export.py` | `--device` | 'cpu' |  | export device: cpu / cuda |
| `export.py` | `--cfg-options` | [] |  | override config, e.g. data.image_size=32 |
| `export.py` | `--plugin` | [] |  | explicitly authorize an extension plugin |
| `hparam_search.py` | `--config` | — | 是 | 基础配置文件 |
| `hparam_search.py` | `--param-spec` | — | 是 | 参数网格 YAML（点路径 -> 候选值列表） |
| `hparam_search.py` | `--num-trials` | None |  | 随机采样次数（缺省笛卡尔积） |
| `hparam_search.py` | `--monitor` | 'val_loss' |  | 汇总监控指标 |
| `hparam_search.py` | `--mode` | 'min' |  |  |
| `hparam_search.py` | `--max-jobs` | 1 |  | 并行 job 数 |
| `hparam_search.py` | `--seed` | 0 |  | 随机采样种子 |
| `hparam_search.py` | `--work-root` | None |  | 搜索实验根目录（缺省为 base 配置的 work_dir 下 search/） |
| `infer.py` | `--config` | — | 是 | YAML config path |
| `infer.py` | `--checkpoint` | — | 是 | model checkpoint path (.pt/.pth) |
| `infer.py` | `--input` | — | 是 | image file or directory |
| `infer.py` | `--output` | — | 是 | output directory |
| `infer.py` | `--task-type` | None |  | task type (default: config's task_type), |
| `infer.py` | `--device` | 'auto' |  | inference device: auto / cpu / cuda |
| `infer.py` | `--trusted` | — |  | allow loading a full Trainer checkpoint  |
| `infer.py` | `--save-json` | True |  | save <stem>.json per image (default: ena |
| `infer.py` | `--save-vis` | — |  | save <stem>_vis.jpg per image |
| `infer.py` | `--score-threshold` | None |  | override score_threshold (priority: CLI  |
| `infer.py` | `--iou-threshold` | None |  | override iou_threshold for detection (CL |
| `infer.py` | `--mask-threshold` | None |  | override mask_threshold for segmentation |
| `infer.py` | `--max-detections` | None |  | override max_detections (CLI > config ta |
| `infer.py` | `--cfg-options` | [] |  | override config, e.g. data.image_size=64 |
| `infer.py` | `--plugin` | [] |  | explicitly authorize an extension plugin |
| `init_dataset.py` | `--root` | — | 是 | 数据集根目录（只读扫描） |
| `init_dataset.py` | `--data-type` | — | 是 | 数据类型（决定 layout 合法组合与默认 splits） |
| `init_dataset.py` | `--layout` | None |  | 目录布局；缺省时按是否存在同名 JSON 自动推断 |
| `init_dataset.py` | `--task-dir` | None |  | 多任务分类的任务子目录（相对 --root，可重复）；缺省时自动发现一级任务目录 |
| `init_dataset.py` | `--out` | None |  | YAML 草稿输出路径；缺省时打印到 stdout（不会写入数据目录） |
| `init_dataset.py` | `--force` | — |  | 允许覆盖 --out 指定的已存在文件 |
| `retrieval.py` | `--config` | — | 是 | retrieval config YAML |
| `retrieval.py` | `--checkpoint` | None |  | model state_dict / Trainer checkpoint |
| `retrieval.py` | `--split` | None |  | v2 split to extract (e.g. test) |
| `retrieval.py` | `--input` | None |  | image files/directories |
| `retrieval.py` | `--output` | None |  | output embeddings JSON (default stdout) |
| `retrieval.py` | `--batch-size` | 32 |  |  |
| `retrieval.py` | `--device` | 'cpu' |  |  |
| `retrieval.py` | `--trusted` | — |  | allow full Trainer checkpoint |
| `retrieval.py` | `--cfg-options` | [] |  |  |
| `retrieval.py` | `--config` | None |  |  |
| `retrieval.py` | `--checkpoint` | None |  |  |
| `retrieval.py` | `--embeddings` | None |  | embedding artifact for ID-based compare |
| `retrieval.py` | `--left` | — | 是 | left sample ID (artifact) or image path |
| `retrieval.py` | `--right` | — | 是 | right sample ID (artifact) or image path |
| `retrieval.py` | `--threshold` | None |  |  |
| `retrieval.py` | `--batch-size` | 32 |  |  |
| `retrieval.py` | `--device` | 'cpu' |  |  |
| `retrieval.py` | `--trusted` | — |  |  |
| `retrieval.py` | `--cfg-options` | [] |  |  |
| `retrieval.py` | `--output` | None |  |  |
| `retrieval.py` | `--embeddings` | — | 是 | embedding artifact JSON |
| `retrieval.py` | `--output` | None |  | index JSON (default stdout) |
| `retrieval.py` | `--index` | — | 是 | index JSON |
| `retrieval.py` | `--image` | None |  | query image (requires --config) |
| `retrieval.py` | `--embeddings` | None |  | query embedding artifact |
| `retrieval.py` | `--id` | None |  | sample ID in --embeddings |
| `retrieval.py` | `--vector` | None |  | JSON vector query |
| `retrieval.py` | `--config` | None |  |  |
| `retrieval.py` | `--checkpoint` | None |  |  |
| `retrieval.py` | `--top-k` | 5 |  |  |
| `retrieval.py` | `--threshold` | None |  |  |
| `retrieval.py` | `--device` | 'cpu' |  |  |
| `retrieval.py` | `--trusted` | — |  |  |
| `retrieval.py` | `--cfg-options` | [] |  |  |
| `retrieval.py` | `--output` | None |  |  |
| `train.py` | `--config` | — | 是 | YAML config path |
| `train.py` | `--cfg-options` | [] |  | override config, e.g. training.learning_ |
| `train.py` | `--resume` | None |  | resume mode: auto / latest / <checkpoint |
| `train.py` | `--work-dir` | None |  | explicit work dir (default: ~/dvisionix_ |
| `train.py` | `--devices` | None |  | devices for DDP, e.g. '0,1' |
| `train.py` | `--strategy` | None |  | auto / ddp / none |
| `train.py` | `--force` | — |  | force fresh run (ignore resume) |
| `train.py` | `--plugin` | [] |  | explicitly authorize an extension plugin |

> 退出码与错误契约属人工维护，见 `docs/contracts/09-tools-cli.md`（无统一「成功 0/失败 1」契约）。

## 4. 异常族（`dvisionix/errors.py` + 全库 raise 统计）

| 异常类 | 基类 |
|---|---|
| `DVisionixError` | Exception |
| `ConfigError` | DVisionixError |
| `RegistryError` | DVisionixError |
| `DatasetError` | DVisionixError |
| `DatasetSpecError` | DatasetError |
| `AnnotationError` | DatasetError |
| `SplitError` | DatasetError |
| `TaskModelMismatchError` | DVisionixError |
| `TaskDataMismatchError` | DVisionixError |
| `ModelOutputMismatchError` | DVisionixError |
| `CheckpointError` | DVisionixError |
| `InferenceError` | DVisionixError |
| `ExtensionError` | DVisionixError |
| `ExportError` | DVisionixError, RuntimeError |

| 异常 | raise 次数 |
|---|---|
| `AnnotationError` | 49  |
| `CheckpointError` | 21  |
| `ConfigError` | 429  |
| `DVisionixError` | 0 ⚠️ 定义未使用 |
| `DatasetError` | 2  |
| `DatasetSpecError` | 27  |
| `ExportError` | 10  |
| `ExtensionError` | 147  |
| `InferenceError` | 43  |
| `ModelOutputMismatchError` | 0 ⚠️ 定义未使用 |
| `RegistryError` | 9  |
| `SplitError` | 9  |
| `TaskDataMismatchError` | 15  |
| `TaskModelMismatchError` | 1  |

## 5. 配置键（schema 白名单 vs 默认 YAML）

### `CHECKPOINT_KEYS`（8 项）

`filename`、`max_epoch_checkpoints`、`mode`、`monitor`、`save_best_only`、`save_dir`、`save_every_n_epochs`、`save_last`

### `EARLY_STOPPING_KEYS`（6 项）

`enabled`、`min_delta`、`mode`、`monitor`、`patience`、`restore_best_weights`

### `KNOWN_TOP_LEVEL`（12 项）

`checkpoint`、`data`、`experiment_name`、`export`、`loss`、`metrics`、`model`、`resume`、`task`、`task_type`、`training`、`work_dir`

### `TASK_TYPES`（5 项）

`classification`、`detection`、`segmentation`、`multi_task_classification`、`simclr`

### `TRAINING_KEYS`（27 项）

`accumulate_grad_batches`、`amp`、`batch_size`、`channels_last`、`compile`、`device`、`devices`、`early_stopping`、`ema`、`export_best_onnx`、`find_unused_parameters`、`gradient_clip_val`、`learning_rate`、`log_interval`、`non_blocking`、`num_epochs`、`num_workers`、`optimizer`、`persistent_workers`、`pin_memory`、`prefetch_factor`、`pretrained_backbone`、`resume_from`、`scheduler`、`seed`、`strategy`、`weight_decay`

### 默认 YAML 键（顶层 / training）

- `top`（5）：`checkpoint`、`data`、`resume`、`training`、`work_dir`
- `training`（17）：`accumulate_grad_batches`、`amp`、`batch_size`、`channels_last`、`compile`、`device`、`devices`、`early_stopping`、`export_best_onnx`、`gradient_clip_val`、`log_interval`、`num_epochs`、`num_workers`、`optimizer`、`scheduler`、`seed`、`strategy`
- `classification.yaml:top`（8）：`checkpoint`、`data`、`loss`、`model`、`resume`、`task_type`、`training`、`work_dir`
- `classification.yaml:training`（17）：`accumulate_grad_batches`、`amp`、`batch_size`、`channels_last`、`compile`、`device`、`devices`、`early_stopping`、`export_best_onnx`、`gradient_clip_val`、`log_interval`、`num_epochs`、`num_workers`、`optimizer`、`scheduler`、`seed`、`strategy`
- `detection.yaml:top`（8）：`checkpoint`、`data`、`loss`、`model`、`resume`、`task_type`、`training`、`work_dir`
- `detection.yaml:training`（2）：`batch_size`、`optimizer`
- `segmentation.yaml:top`（8）：`checkpoint`、`data`、`loss`、`model`、`resume`、`task_type`、`training`、`work_dir`
- `segmentation.yaml:training`（17）：`accumulate_grad_batches`、`amp`、`batch_size`、`channels_last`、`compile`、`device`、`devices`、`early_stopping`、`export_best_onnx`、`gradient_clip_val`、`log_interval`、`num_epochs`、`num_workers`、`optimizer`、`scheduler`、`seed`、`strategy`

> 注意：`model`/`data`/`loss`/`metrics` 子键已由 schema 动态/封闭白名单校验（`BUG-049` fixed）；`training.ema`/optimizer/scheduler 子键与 `task` 段仍未校验（已知缺口：`BUG-062`、`BUG-069`、`BUG-072`）。

## 6. 测试口径（静态统计，供 `status.md` 复算）

- 测试文件：181 个 `test_*.py`
- `def test_`：1847 条；`parametrize` 装饰器：161 处；`skipif`：35 处；`importorskip`：56 处
- marker 出现次数：`cuda`×10、`ddp`×15、`filterwarnings`×1、`integration`×47、`parametrize`×161、`skipif`×35、`slow`×14、`unit`×294、`xfail`×1

> 收集数公式：功能参数化展开需运行 pytest 才能精确；本清单只提供静态可复算项，最终数字以 `docs/todo/status.md` 与 CI 产物为准。

## 7. 人工维护区

以下信息无法从代码稳定生成，由维护者在契约文档中维护：

- API 稳定性标签（stable / experimental / deprecated）
- 契约条目 ID（`C-xxx`）与语义说明
- CLI 退出码语义（哪些异常未捕获、哪些吞失败）
- 配置键的意图/迁移说明（含已废弃键）
- 注册别名是否为兼容层的说明

