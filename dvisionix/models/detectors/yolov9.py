# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: YOLOv9-lite 检测器（PGI：主头 + 浅层辅助头，可逆块骨干可选）。
"""YOLOv9-lite 检测器（PGI：主头 + 浅层辅助头，可逆块骨干可选）。"""

from typing import Any, Dict, List, Optional

from ...errors import ConfigError
from ...registry import BACKBONES, HEADS, MODELS, NECKS
from ..base import BaseModel
from .base import head_input_channels, validate_head_strides
from .yolo import yolo_decode


@MODELS.register()
@MODELS.register(name="yolo_v9")
class YOLOv9Detector(BaseModel):
    """YOLOv9-lite：E-ELAN/可逆骨干 + neck + 主 YOLOHead + 浅层 PGI 辅助头（仅训练）。

    forward 训练时输出主头 cls/reg 与辅助头 aux_cls/aux_reg；
    推理时辅助头不参与，decode 走主头（yolo_decode，含 NMS）。

    PGI 辅助头的监督 stride **必须**是 ``aux_stage_index`` 对应骨干特征层的真实
    stride。检测器从骨干的 ``out_strides`` 元数据读取真实值（`C-MOD-10` /
    `DR-MODEL-06`）：
    - ``aux_head.strides`` 未配置时按真实 stride 注入；
    - 已配置但与真实 stride 不一致时抛 :class:`ConfigError`（`BUG-011`）；
    - 真实 stride 暴露为只读属性 ``aux_strides``，供训练入口与损失端对齐校验。

    骨干未暴露 stride 元数据（timm / 自定义骨干）时 ``aux_strides`` 为 ``None``，
    不做校验（无法得知真实值，禁止猜测）。
    """

    def __init__(
        self,
        backbone: Dict[str, Any],
        head: Dict[str, Any],
        neck: Optional[Dict[str, Any]] = None,
        aux_head: Optional[Dict[str, Any]] = None,
        aux_stage_index: int = 1,
        out_indices: Optional[list] = None,
        num_classes: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(task_type="detection")
        bb_cfg = dict(backbone)
        bb_cfg.setdefault("features_only", True)
        if out_indices is not None:
            bb_cfg["out_indices"] = out_indices
        self.backbone = BACKBONES.build(bb_cfg)

        if neck is not None:
            neck_cfg = dict(neck)
            neck_cfg.setdefault("in_channels", self.backbone.out_channels)
            self.neck = NECKS.build(neck_cfg)
            neck_out = getattr(self.neck, "out_channels", None)
            self.in_channels = (
                neck_out
                if isinstance(neck_out, int)
                else (
                    neck_out[-1]
                    if isinstance(neck_out, (list, tuple))
                    else self.backbone.out_channels[-1]
                )
            )
        else:
            self.neck = None
            self.in_channels = self.backbone.out_channels[-1]

        # 主头同样是多尺度头：按 input_style 声明注入 in_channels_list（`DR-MODEL-04`），
        # 并记录特征层数用于 strides 一致性校验（`BUG-023`）。
        self.num_feature_levels = len(head_input_channels(self.backbone, self.neck))
        head_type = head.get("type") if isinstance(head, dict) else str(head)
        head_cls = (
            HEADS.get(head_type) if isinstance(head_type, str) and head_type in HEADS else None
        )
        is_multi = getattr(head_cls, "input_style", "single_scale") == "multi_scale"
        head_cfg = dict(head)
        if is_multi:
            head_cfg.setdefault("in_channels_list", head_input_channels(self.backbone, self.neck))
        else:
            head_cfg.setdefault("in_channels", self.in_channels)
        if num_classes is not None:
            head_cfg.setdefault("num_classes", num_classes)
        self.head = HEADS.build(head_cfg)
        self.strides = list(getattr(self.head, "strides", (8, 16, 32)))
        validate_head_strides(self.strides, self.num_feature_levels, type(self).__name__)
        self.num_classes = getattr(self.head, "num_classes", num_classes)

        self.aux_stage_index = int(aux_stage_index)
        self.aux_head = None
        #: PGI 辅助头作用特征层的真实 stride（只读；骨干未暴露元数据时为 None）。
        self.aux_strides: Optional[List[int]] = None
        if aux_head is not None:
            self.aux_head = self._build_aux_head(dict(aux_head))

    def _resolve_aux_stride(self) -> Optional[int]:
        """返回 ``aux_stage_index`` 对应骨干特征层的真实 stride（未知时返回 None）。

        索引越界属于配置错误，构建期直接报 :class:`ConfigError`；骨干未暴露
        ``out_strides``（timm / 自定义骨干）时返回 ``None``，消费方降级跳过校验。
        """
        num_feats = len(self.backbone.out_channels)
        if not 0 <= self.aux_stage_index < num_feats:
            raise ConfigError(
                f"aux_stage_index={self.aux_stage_index} 越界：骨干只输出 {num_feats} 层特征",
                hint="aux_stage_index 是 backbone 输出特征列表（受 out_indices 影响）的下标，"
                "有效范围是 0..{}；请检查 out_indices 与 aux_stage_index 配置".format(
                    num_feats - 1
                ),
            )
        backbone_strides = getattr(self.backbone, "out_strides", None)
        if backbone_strides is None or len(backbone_strides) != num_feats:
            return None
        stride = backbone_strides[self.aux_stage_index]
        return None if stride is None else int(stride)

    def _build_aux_head(self, aux_cfg: Dict[str, Any]):
        """按 ``aux_stage_index`` 的真实 stride 构建 PGI 辅助头（`BUG-011`）。"""
        real_stride = self._resolve_aux_stride()
        aux_cfg.setdefault("in_channels", self.backbone.out_channels[self.aux_stage_index])
        aux_cfg.setdefault("num_classes", self.num_classes)
        if real_stride is not None:
            declared = aux_cfg.get("strides")
            if declared is not None:
                declared = [int(s) for s in declared]
                if declared != [real_stride]:
                    raise ConfigError(
                        f"aux_head.strides={declared} 与 aux_stage_index={self.aux_stage_index} "
                        f"对应特征层的真实 stride=[{real_stride}] 不一致",
                        hint="PGI 辅助头必须按真实特征 stride 监督（C-MOD-10 backbone "
                        "out_strides / DR-MODEL-04 多尺度 stride 一致性）；请删除 "
                        "aux_head.strides 让检测器按真实 stride 注入，或改为 "
                        f"[{real_stride}]，并同步 loss.aux_strides",
                    )
            # 注入真实 stride：辅助头自带真实元数据，损失端/训练入口据此对齐（C-MOD-10）
            aux_cfg["strides"] = [real_stride]
        aux_head = HEADS.build(aux_cfg)
        self.aux_strides = [real_stride] if real_stride is not None else None
        return aux_head

    def forward(self, x, **kwargs):
        """YOLOv9Detector 前向：x -> 训练时含主/辅头输出，推理仅主头预测。"""
        feats = self.backbone(x)
        main_feats = self.neck(feats) if self.neck is not None else feats
        out = self.head(main_feats)
        if self.aux_head is not None and self.training:
            aux = self.aux_head([feats[self.aux_stage_index]])
            out["aux_cls"] = aux["cls"]
            out["aux_reg"] = aux["reg"]
        return out

    def decode(
        self,
        preds,
        image_hw,
        score_threshold=0.05,
        iou_threshold=0.5,
        max_detections=100,
        topk_per_level=1000,
    ):
        """推理解码：preds + image_hw -> (boxes_list, scores_list, labels_list)。"""
        return yolo_decode(
            preds,
            image_hw,
            self.strides,
            score_threshold=score_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            topk_per_level=topk_per_level,
        )


__all__ = ["YOLOv9Detector"]
