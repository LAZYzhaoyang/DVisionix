# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 主流公开数据集预设。
"""主流公开数据集预设。

目的：让用户 ``build_dataset({"type": "cifar10", ...})`` 就能开箱用主流数据集，
不用自己写样本列表或 Adapter。具体的加载/解析逻辑都封装在这里。

约定：
- 每个数据集类都 ``@DATASETS.register()``，注册名用数据集通用简称
  （如 ``cifar10`` / ``coco_detection`` / ``cityscapes``），可同时挂多个别名。
- 子类需要实现 ``_build_samples(root, train, **kwargs) -> List[dict]``，
  返回符合 ``Sample`` 契约的样本列表（每个 dict 必含 ``image`` 字段）。
- 训练 / 验证样本列表用 ``train`` 参数区分。

split 语义（BUG-007 / ``DR-DATA-10``）：公开数据集预设统一接受
``train: Optional[bool]`` 与 ``split: Optional[str]``，有效 split 的推导规则见
:func:`_resolve_split`。``tools/train.py::build_data`` 分别为 train/val 传
``train=True/False``，二者必须落到真正不同的 split，避免验证集含训练样本。
"""

from typing import Any, Dict, List, Optional

import numpy as np

from ..errors import AnnotationError
from ..registry import DATASETS
from .base import BaseDataset
from .collate import detection_collate, segmentation_collate

#: 未显式给出 ``split`` / ``train`` 时的默认 split（保持 v2.0.1 之前的旧行为）。
_DEFAULT_SPLIT = "train"
#: 判断 ``root`` 是否为“按 split 分目录”布局的候选目录名。
_KNOWN_SPLIT_DIRS = ("train", "val", "valid", "validation", "test", "trainval")


# ---------------------------------------------------------------------------
# 类别表与原生 id -> 连续 label id 映射（BUG-048 / DR-DATA-01）
# ---------------------------------------------------------------------------
#
# 约定：``classes`` 的下标就是 label id。公开数据集的原生类别 id 往往不连续
# （COCO category_id 1..90 稀疏、Cityscapes labelIds 0..33、ADE20K 0=未标注且
# 类别从 1 开始），直接沿用会让标签越界或与 ``model.num_classes`` 错位。

#: Pascal VOC 20 个前景类（检测 XML 用类别名，分割 labelIds 用 1..20 的顺序）。
_VOC_CLASSES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

#: Cityscapes 19 个 train 类，下标即 trainId。
_CITYSCAPES_CLASSES = [
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
]

#: ADE20K（SceneParse150）150 个类别，下标即重映射后的 label id。
_ADE20K_CLASSES = [
    "wall",
    "building",
    "sky",
    "floor",
    "tree",
    "ceiling",
    "road",
    "bed",
    "windowpane",
    "grass",
    "cabinet",
    "sidewalk",
    "person",
    "earth",
    "door",
    "table",
    "mountain",
    "plant",
    "curtain",
    "chair",
    "car",
    "water",
    "painting",
    "sofa",
    "shelf",
    "house",
    "sea",
    "mirror",
    "rug",
    "field",
    "armchair",
    "seat",
    "fence",
    "desk",
    "rock",
    "wardrobe",
    "lamp",
    "bathtub",
    "railing",
    "cushion",
    "base",
    "box",
    "column",
    "signboard",
    "chest of drawers",
    "counter",
    "sand",
    "sink",
    "skyscraper",
    "fireplace",
    "refrigerator",
    "grandstand",
    "path",
    "stairs",
    "runway",
    "case",
    "pool table",
    "pillow",
    "screen door",
    "stairway",
    "river",
    "bridge",
    "bookcase",
    "blind",
    "coffee table",
    "toilet",
    "flower",
    "book",
    "hill",
    "bench",
    "countertop",
    "stove",
    "palm",
    "kitchen island",
    "computer",
    "swivel chair",
    "boat",
    "bar",
    "arcade machine",
    "hovel",
    "bus",
    "towel",
    "light",
    "truck",
    "tower",
    "chandelier",
    "awning",
    "streetlight",
    "booth",
    "television receiver",
    "airplane",
    "dirt track",
    "apparel",
    "pole",
    "land",
    "bannister",
    "escalator",
    "ottoman",
    "bottle",
    "buffet",
    "poster",
    "stage",
    "van",
    "ship",
    "fountain",
    "conveyor belt",
    "canopy",
    "washer",
    "plaything",
    "swimming pool",
    "stool",
    "barrel",
    "basket",
    "waterfall",
    "tent",
    "bag",
    "minibike",
    "cradle",
    "oven",
    "ball",
    "food",
    "step",
    "tank",
    "trade name",
    "microwave",
    "pot",
    "animal",
    "bicycle",
    "lake",
    "dishwasher",
    "screen",
    "blanket",
    "sculpture",
    "hood",
    "sconce",
    "vase",
    "traffic light",
    "tray",
    "ashcan",
    "fan",
    "pier",
    "crt screen",
    "plate",
    "monitor",
    "bulletin board",
    "shower",
    "radiator",
    "glass",
    "clock",
    "flag",
]

#: Cityscapes labelIds -> trainId：0..18 恒等，其余已知 void id（19..33 / 255）→ ignore。
_CITYSCAPES_RAW_TO_LABEL = {
    **{label_id: label_id for label_id in range(len(_CITYSCAPES_CLASSES))},
    **{raw_id: 255 for raw_id in range(19, 34)},
    255: 255,
}

#: ADE20K：0 = 未标注 → ignore；1..150 → 0..149；255 原样作为 ignore。
_ADE20K_RAW_TO_LABEL = {
    0: 255,
    **{raw_id: raw_id - 1 for raw_id in range(1, len(_ADE20K_CLASSES) + 1)},
    255: 255,
}

#: VOC 分割 labelIds 0..20 已经 0-based 连续，255 是边界 ignore，保持不偏移。
_VOC_SEGMENTATION_RAW_TO_LABEL = {index: index for index in range(len(_VOC_CLASSES) + 1)}
_VOC_SEGMENTATION_RAW_TO_LABEL[255] = 255


def _build_remap_lut(raw_id_to_label: Dict[int, int]) -> np.ndarray:
    """把 ``原生 id -> label id`` 映射编译成 256 项查表；未登记的原始 id 记为 -1。"""
    lut = np.full(256, -1, dtype=np.int64)
    for raw_id, label_id in raw_id_to_label.items():
        lut[int(raw_id)] = int(label_id)
    return lut


def _set_class_metadata(
    dataset: Any,
    classes: List[str],
    raw_id_to_label: Optional[Dict[int, int]] = None,
    ignore_index: Optional[int] = None,
) -> None:
    """写入统一的类别表元数据（``classes`` / ``id2label`` / ``label2id`` / ``num_classes``）。

    ``classes`` 下标即 label id；``id2label`` 是 label id → 类别名，``label2id``
    是反向表。检测/分割预设额外暴露 ``raw_id_to_label``（数据集原生 id → 连续
    label id）与 ``ignore_index``，供调用方/``check_dataset`` 断言映射。
    """
    dataset.classes = list(classes)
    dataset.num_classes = len(dataset.classes)
    dataset.id2label = {index: name for index, name in enumerate(dataset.classes)}
    dataset.label2id = {name: index for index, name in enumerate(dataset.classes)}
    if raw_id_to_label is not None:
        dataset.raw_id_to_label = {int(k): int(v) for k, v in raw_id_to_label.items()}
    if ignore_index is not None:
        dataset.ignore_index = int(ignore_index)


class _MaskRemapMixin:
    """把栅格 mask 的原生 id 重映射为连续 label id（BUG-048 / ``DR-DATA-01``）。

    子类在类级提供 ``raw_id_to_label``（含 ``ignore_index``）；未登记的原始 id
    不静默保留/丢弃，而是在取样本时抛 :class:`AnnotationError`。
    """

    raw_id_to_label: Dict[int, int] = {}
    ignore_index: int = 255
    _remap_lut: np.ndarray = None  # type: ignore[assignment]

    def load_mask(self, sample: Dict[str, Any]) -> np.ndarray:
        mask = super().load_mask(sample)
        array = np.asarray(mask)
        if array.ndim != 2:
            raise AnnotationError(
                f"{type(self).__name__}: mask 必须是二维 (H, W)，当前 shape={array.shape}",
                hint="语义分割预设只支持单通道标签图，请检查 mask 文件/标注",
            )
        raw = array.astype(np.int64)
        mapped = np.full(raw.shape, -1, dtype=np.int64)
        valid = (raw >= 0) & (raw <= 255)
        lut = self._remap_lut
        if lut is None:  # pragma: no cover - 子类未配置映射表属编程错误
            raise AnnotationError(f"{type(self).__name__}: 缺少 raw_id_to_label 映射表")
        mapped[valid] = lut[raw[valid]]
        invalid = np.unique(raw[mapped < 0])
        if invalid.size:
            raise AnnotationError(
                f"{type(self).__name__}: mask 含未映射的原始 id {invalid.tolist()[:10]}",
                hint=f"合法原始 id 见 raw_id_to_label（共 {len(self.raw_id_to_label)} 项）；"
                "未知 id 会污染 label 空间，请修正标注文件",
            )
        return mapped


def _resolve_split(train: Optional[bool], split: Optional[str]) -> str:
    """推导公开数据集预设的有效 split（BUG-007 / ``DR-DATA-10``）。

    规则：

    - 显式 ``split``（VOC 为 ``image_set``）优先——调用方明确指定时尊重其选择；
    - 否则由 ``train`` 推导：``True -> "train"``、``False -> "val"``；
    - 两者都为 ``None`` 时取默认 ``"train"``（向后兼容 v2.0.1 的调用方式）。

    Args:
        train: torchvision 风格的训练/验证标志；``None`` 表示未指定。
        split: 显式 split 名；``None`` 表示由 ``train`` 推导。

    Raises:
        ValueError: ``split`` 是空字符串或非字符串。
    """
    if split is not None:
        if not isinstance(split, str) or not split.strip():
            raise ValueError(f"split 必须是非空字符串（当前为 {split!r}）")
        return split.strip()
    if train is None:
        return _DEFAULT_SPLIT
    return "train" if bool(train) else "val"


class _ImageFolderDataset(BaseDataset):
    """ImageFolder 风格数据集：``root/{split}/{class_name}/*.jpg``。

    ``root`` 下没有 ``train`` / ``val`` 等 split 子目录时退化为扁平布局
    ``root/{class_name}/*.jpg``；扁平布局无法区分训练/验证，因此只允许训练侧
    （``train`` 推导为 ``"train"``）使用，验证侧会明确报错而不是同源回退。
    """

    task_type = "classification"

    def __init__(
        self,
        root: str,
        train: Optional[bool] = None,
        split: Optional[str] = None,
        transforms=None,
        **kwargs,
    ):
        import os

        effective_split = _resolve_split(train, split)
        split_dir = os.path.join(root, effective_split)
        if os.path.isdir(split_dir):
            data_dir = split_dir
        else:
            sibling_splits = [
                name for name in _KNOWN_SPLIT_DIRS if os.path.isdir(os.path.join(root, name))
            ]
            if sibling_splits:
                # root 是 split 分目录布局，但请求的 split 不存在：明确报错，
                # 绝不回退到 root（否则 train/val 会加载同一批样本）。
                raise FileNotFoundError(
                    f"ImageFolder split 目录不存在: {split_dir}"
                    f"（root 下已有的 split 目录: {sibling_splits}）"
                )
            if effective_split != "train":
                raise FileNotFoundError(
                    f"ImageFolder split 目录不存在: {split_dir}；扁平布局 "
                    f"{os.path.join(root, '<class>')}/*.jpg 无法区分 train/val，"
                    "为避免训练/验证同源泄漏，验证侧必须使用 root/<split>/ 布局"
                )
            # 扁平布局（root/<class>/*.jpg）：唯一允许的向后兼容路径，仅训练侧。
            data_dir = root
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"ImageFolder root not found: {data_dir}")
        classes = sorted(
            d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))
        )
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        samples = []
        for c in classes:
            for fname in os.listdir(os.path.join(data_dir, c)):
                p = os.path.join(data_dir, c, fname)
                if os.path.isfile(p):
                    samples.append({"image": p, "label": cls_to_idx[c]})
        super().__init__(
            samples, transforms=transforms, return_meta=kwargs.get("return_meta", False)
        )
        _set_class_metadata(self, classes)
        self.split = effective_split


@DATASETS.register()
@DATASETS.register(name="imagefolder")
class ImageFolderDataset(_ImageFolderDataset):
    """ImageFolder 分类数据集（``root/{class_name}/*.jpg``）。"""


@DATASETS.register()
@DATASETS.register(name="cifar10")
class CIFAR10Dataset(BaseDataset):
    """CIFAR-10 分类数据集（需 ``torchvision``，自动下载）。"""

    task_type = "classification"

    def __init__(
        self,
        root: str = "./data",
        train: bool = True,
        download: bool = True,
        transforms=None,
        **kwargs,
    ):
        from torchvision.datasets import CIFAR10

        ds = CIFAR10(root=root, train=train, download=download)
        # CIFAR-10 数据在内存中，转成缓存文件以便 transforms 走统一图像加载路径
        import os

        cache_dir = os.path.join(root, "cifar10_cache", "train" if train else "val")
        os.makedirs(cache_dir, exist_ok=True)
        import cv2

        samples = []
        for idx in range(len(ds)):
            img_pil, label = ds[idx]
            img_path = os.path.join(cache_dir, f"{idx:06d}.png")
            if not os.path.exists(img_path):
                cv2.imwrite(img_path, cv2.cvtColor(np.asarray(img_pil), cv2.COLOR_RGB2BGR))
            samples.append({"image": img_path, "label": int(label)})
        super().__init__(
            samples, transforms=transforms, return_meta=kwargs.get("return_meta", False)
        )
        _set_class_metadata(self, list(ds.classes))


@DATASETS.register()
@DATASETS.register(name="cifar100")
class CIFAR100Dataset(CIFAR10Dataset):
    """CIFAR-100 分类数据集。"""

    def __init__(
        self,
        root: str = "./data",
        train: bool = True,
        download: bool = True,
        transforms=None,
        **kwargs,
    ):
        from torchvision.datasets import CIFAR100

        ds = CIFAR100(root=root, train=train, download=download)
        import os

        import cv2

        cache_dir = os.path.join(root, "cifar100_cache", "train" if train else "val")
        os.makedirs(cache_dir, exist_ok=True)
        samples = []
        for idx in range(len(ds)):
            img_pil, label = ds[idx]
            img_path = os.path.join(cache_dir, f"{idx:06d}.png")
            if not os.path.exists(img_path):
                cv2.imwrite(img_path, cv2.cvtColor(np.asarray(img_pil), cv2.COLOR_RGB2BGR))
            samples.append({"image": img_path, "label": int(label)})
        BaseDataset.__init__(
            self, samples, transforms=transforms, return_meta=kwargs.get("return_meta", False)
        )
        _set_class_metadata(self, list(ds.classes))


@DATASETS.register()
@DATASETS.register(name="imagenet")
class ImageNetDataset(_ImageFolderDataset):
    """ImageNet 分类数据集（用 ImageFolder 风格 ``root/{train,val}/{wnid}/*.JPEG``）。"""

    def __init__(self, root: str, train: bool = True, transforms=None, **kwargs):
        super().__init__(root, train=train, transforms=transforms, **kwargs)


class _CocoBaseDataset(BaseDataset):
    """COCO 数据集公共基类。"""

    task_type = "detection"
    collate_fn = staticmethod(detection_collate)

    def _build_samples(self, annotation_file: str) -> List[Dict[str, Any]]:
        try:
            from pycocotools.coco import COCO
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "pycocotools is required for COCO datasets. pip install pycocotools"
            ) from exc
        import os

        coco = COCO(annotation_file)
        img_dir = os.path.dirname(annotation_file).rstrip("/")
        if img_dir.endswith("annotations"):
            img_dir = os.path.dirname(img_dir)
        # BUG-048：COCO 的 category_id 是 1..90 的稀疏原始 id，必须先按标注文件自带的
        # ``categories``（按 id 升序）重映射为连续 0-based，否则标签越界/head 索引错位。
        category_ids = sorted(int(cat_id) for cat_id in coco.cats)
        raw_id_to_label = {cat_id: index for index, cat_id in enumerate(category_ids)}
        classes = [
            str(coco.cats[cat_id].get("name", f"category_{cat_id}")) for cat_id in category_ids
        ]
        _set_class_metadata(self, classes, raw_id_to_label=raw_id_to_label)
        samples = []
        for img_id in coco.imgs:
            img_info = coco.imgs[img_id]
            ann_ids = coco.getAnnIds(imgIds=[img_id], iscrowd=False)
            anns = coco.loadAnns(ann_ids)
            boxes, labels = [], []
            for a in anns:
                x, y, w, h = a["bbox"]
                if w <= 0 or h <= 0:
                    continue
                raw_id = int(a["category_id"])
                if raw_id not in raw_id_to_label:
                    raise AnnotationError(
                        f"COCO 标注出现未登记的 category_id={raw_id}（标注文件 {annotation_file}）",
                        hint=f"标注文件的 categories 共 {len(category_ids)} 项；"
                        "未映射 id 会静默污染 label 空间（BUG-048），请修正标注/类别表",
                    )
                boxes.append([x, y, x + w, y + h])
                labels.append(raw_id_to_label[raw_id])
            samples.append(
                {
                    "image": os.path.join(img_dir, img_info["file_name"]),
                    "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                    "labels": np.asarray(labels, dtype=np.int64),
                }
            )
        return samples


@DATASETS.register()
@DATASETS.register(name="coco_detection")
@DATASETS.register(name="coco")
class CocoDetectionDataset(_CocoBaseDataset):
    """COCO 检测数据集（需 pycocotools）。

    Args:
        root: 包含 ``annotations/instances_*.json`` 的目录。
        split: 显式 split（``train`` / ``val``）；缺省时由 ``train`` 推导。
        year: 标注文件年份（默认 ``2017``）。
        train: 训练/验证标志；有效 split 为 ``"train"``（True）或 ``"val"``（False）。
    """

    def __init__(
        self,
        root: str,
        split: Optional[str] = None,
        year: str = "2017",
        transforms=None,
        train: Optional[bool] = None,
        **kwargs,
    ):
        effective_split = _resolve_split(train, split)
        ann_file = f"{root}/annotations/instances_{effective_split}{year}.json"
        samples = self._build_samples(ann_file)
        super().__init__(
            samples, transforms=transforms, return_meta=kwargs.get("return_meta", False)
        )
        if not hasattr(self, "classes"):
            # ``_build_samples`` 被子类/测试覆盖时仍保证类别表元数据存在（BUG-048 契约）
            _set_class_metadata(self, [])
        self.split = effective_split


@DATASETS.register()
@DATASETS.register(name="voc_detection")
class VOCDetectionDataset(BaseDataset):
    """Pascal VOC 检测数据集（torchvision.datasets.VOCDetection 包装）。"""

    task_type = "detection"
    collate_fn = staticmethod(detection_collate)

    def __init__(
        self,
        root: str,
        year: str = "2012",
        image_set: Optional[str] = None,
        transforms=None,
        train: Optional[bool] = None,
        **kwargs,
    ):
        from torchvision.datasets import VOCDetection

        effective_split = _resolve_split(train, image_set)
        ds = VOCDetection(
            root=root,
            year=year,
            image_set=effective_split,
            download=kwargs.get("download", False),
        )
        import numpy as np

        # BUG-048：VOC XML 的类别语义 id 是 1..20（官方 VOCdevkit 约定），连续 label
        # id 为 0..19；这里显式暴露 原生 id -> label id 映射，拼错/未知类别名直接报错。
        cls_to_idx = {name: index for index, name in enumerate(_VOC_CLASSES)}
        raw_id_to_label = {index + 1: index for index in range(len(_VOC_CLASSES))}
        samples = []
        for img, target in ds:
            boxes, labels = [], []
            for obj in target["annotation"].get("object", []):
                diff = int(obj.get("difficult", 0))
                if diff == 1:
                    continue
                name = obj["name"]
                if name not in cls_to_idx:
                    raise AnnotationError(
                        f"VOC 标注出现未登记的类别名 {name!r}",
                        hint=f"VOC 检测共 {len(_VOC_CLASSES)} 类（见 classes）；"
                        "未知类别名会静默污染 label 空间（BUG-048）",
                    )
                bb = obj["bndbox"]
                x1, y1 = float(bb["xmin"]) - 1, float(bb["ymin"]) - 1
                x2, y2 = float(bb["xmax"]) - 1, float(bb["ymax"]) - 1
                boxes.append([x1, y1, x2, y2])
                labels.append(cls_to_idx[name])
            samples.append(
                {
                    "image": img.filename if hasattr(img, "filename") else str(img),
                    "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                    "labels": np.asarray(labels, dtype=np.int64),
                }
            )
        super().__init__(
            samples, transforms=transforms, return_meta=kwargs.get("return_meta", False)
        )
        _set_class_metadata(self, _VOC_CLASSES, raw_id_to_label=raw_id_to_label)
        self.image_set = effective_split
        self.split = effective_split


class _CityscapesBaseDataset(_MaskRemapMixin, BaseDataset):
    """Cityscapes 分割数据集（mask 的 labelIds 在取样本时重映射为 trainIds）。"""

    task_type = "segmentation"
    collate_fn = staticmethod(segmentation_collate)
    raw_id_to_label = dict(_CITYSCAPES_RAW_TO_LABEL)
    ignore_index = 255
    _remap_lut = _build_remap_lut(_CITYSCAPES_RAW_TO_LABEL)

    def _build_samples(self, root: str, split: str) -> List[Dict[str, Any]]:
        import os

        img_dir = os.path.join(root, "leftImg8bit", split)
        gt_dir = os.path.join(root, "gtFine", split)
        samples = []
        for city in sorted(os.listdir(img_dir)):
            city_img_dir = os.path.join(img_dir, city)
            city_gt_dir = os.path.join(gt_dir, city)
            for fname in sorted(os.listdir(city_img_dir)):
                if not fname.endswith("_leftImg8bit.png"):
                    continue
                img_path = os.path.join(city_img_dir, fname)
                mask_name = fname.replace("_leftImg8bit.png", "_gtFine_labelIds.png")
                mask_path = os.path.join(city_gt_dir, mask_name)
                if os.path.isfile(mask_path):
                    samples.append({"image": img_path, "mask": mask_path})
        return samples


@DATASETS.register()
@DATASETS.register(name="cityscapes")
class CityscapesDataset(_CityscapesBaseDataset):
    def __init__(
        self,
        root: str,
        split: Optional[str] = None,
        transforms=None,
        train: Optional[bool] = None,
        **kwargs,
    ):
        effective_split = _resolve_split(train, split)
        super().__init__(
            self._build_samples(root, effective_split),
            transforms=transforms,
            return_meta=kwargs.get("return_meta", False),
        )
        _set_class_metadata(
            self,
            _CITYSCAPES_CLASSES,
            raw_id_to_label=_CITYSCAPES_RAW_TO_LABEL,
            ignore_index=255,
        )
        self.split = effective_split


@DATASETS.register()
@DATASETS.register(name="ade20k")
class ADE20KDataset(_MaskRemapMixin, BaseDataset):
    """ADE20K 分割数据集（``images/{split}/ADE_train_*.jpg`` + ``annotations/{split}/ADE_train_*.png``）。"""

    task_type = "segmentation"
    collate_fn = staticmethod(segmentation_collate)
    raw_id_to_label = dict(_ADE20K_RAW_TO_LABEL)
    ignore_index = 255
    _remap_lut = _build_remap_lut(_ADE20K_RAW_TO_LABEL)

    def __init__(
        self,
        root: str,
        split: Optional[str] = None,
        transforms=None,
        train: Optional[bool] = None,
        **kwargs,
    ):
        import os

        effective_split = _resolve_split(train, split)
        img_dir = os.path.join(root, "images", effective_split)
        mask_dir = os.path.join(root, "annotations", effective_split)
        samples = []
        for fname in sorted(os.listdir(img_dir)):
            mask_name = fname.replace(".jpg", ".png")
            img_path, mask_path = os.path.join(img_dir, fname), os.path.join(mask_dir, mask_name)
            if os.path.isfile(img_path) and os.path.isfile(mask_path):
                samples.append({"image": img_path, "mask": mask_path})
        super().__init__(
            samples, transforms=transforms, return_meta=kwargs.get("return_meta", False)
        )
        _set_class_metadata(
            self,
            _ADE20K_CLASSES,
            raw_id_to_label=_ADE20K_RAW_TO_LABEL,
            ignore_index=255,
        )
        self.split = effective_split


@DATASETS.register()
@DATASETS.register(name="voc_segmentation")
class VOCSegmentationDataset(_MaskRemapMixin, BaseDataset):
    """Pascal VOC 分割数据集（labelIds 0..20 已 0-based，255 为边界 ignore）。"""

    task_type = "segmentation"
    collate_fn = staticmethod(segmentation_collate)
    raw_id_to_label = dict(_VOC_SEGMENTATION_RAW_TO_LABEL)
    ignore_index = 255
    _remap_lut = _build_remap_lut(_VOC_SEGMENTATION_RAW_TO_LABEL)

    def __init__(
        self,
        root: str,
        year: str = "2012",
        image_set: Optional[str] = None,
        transforms=None,
        train: Optional[bool] = None,
        **kwargs,
    ):
        from torchvision.datasets import VOCSegmentation

        effective_split = _resolve_split(train, image_set)
        ds = VOCSegmentation(
            root=root,
            year=year,
            image_set=effective_split,
            download=kwargs.get("download", False),
        )
        samples = [
            {
                "image": img.filename if hasattr(img, "filename") else str(img),
                "mask": mask.filename if hasattr(mask, "filename") else str(mask),
            }
            for img, mask in ds
        ]
        super().__init__(
            samples, transforms=transforms, return_meta=kwargs.get("return_meta", False)
        )
        _set_class_metadata(
            self,
            ["__background__"] + _VOC_CLASSES,
            raw_id_to_label=_VOC_SEGMENTATION_RAW_TO_LABEL,
            ignore_index=255,
        )
        self.image_set = effective_split
        self.split = effective_split


__all__ = [
    "ImageFolderDataset",
    "CIFAR10Dataset",
    "CIFAR100Dataset",
    "ImageNetDataset",
    "CocoDetectionDataset",
    "VOCDetectionDataset",
    "CityscapesDataset",
    "VOCSegmentationDataset",
    "ADE20KDataset",
]
