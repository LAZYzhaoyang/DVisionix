# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: P2 任务 / 模型 / 数据契约校验测试。
"""P2 任务 / 模型 / 数据契约校验测试（契约 P2-1 ~ P2-3、P3-3）。

覆盖：

- ``model_task_types``：``supported_tasks`` 优先、``task_type`` 回退、均无返回 ``()``；
- 8 个内置任务的契约类属性与 ``build_transforms`` 映射；
- 「分类模型 + 分割任务」「检测模型 + 分类任务」必须报 ``TaskModelMismatchError``；
- DVX 数据集 ``data_type`` 不匹配、``num_classes`` 不一致、缺少 batch 字段
  必须报 ``TaskDataMismatchError``；
- 多任务分类（P3-3）：``task_num_classes`` 与模型 ``num_classes`` 字典逐任务比对，
  类别数不一致 / 任务名缺失或多余必须报 ``TaskDataMismatchError``；
- 匹配时放行、非 DVX 数据集（无 ``data_type``）跳过数据类型检查；
- Trainer 接线：校验发生在 ``_wrap_model`` / 第一次前向之前。
"""

import types

import cv2
import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from dvisionix.data import CustomDataset, DVXDataset
from dvisionix.errors import TaskDataMismatchError, TaskModelMismatchError
from dvisionix.models import MultiTaskClassifier
from dvisionix.models.base import BaseModel, model_task_types
from dvisionix.training import (
    BaseTask,
    ClassificationTask,
    DetectionTask,
    LinearEvalTask,
    MaskFormerTask,
    MultiLabelTask,
    SegmentationTask,
    SimCLRTask,
    Trainer,
)
from dvisionix.training.contract import check_batch_fields, check_task_data, check_task_model
from dvisionix.training.tasks import MultiTaskClassificationTask
from tests.fixtures.isolated_models import (
    IsolatedGridDetectionModel,
    IsolatedSimpleCNN,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# 夹具辅助
# ---------------------------------------------------------------------------


def _write_image(path, size=8):
    """写一张真实可解码的小图（避免依赖外部数据目录）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".png", image)
    assert ok, f"cv2.imencode 失败: {path}"
    path.write_bytes(buffer.tobytes())


def _write_v2_spec(path, *, name, root, classes=None, tasks=None, ratios=None):
    """Write a v2 dvx_dataset.yaml and return its path."""
    payload = {
        "version": 2,
        "name": name,
        "root": root,
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "splits": {
            "type": "group_ratio",
            "ratios": ratios or {"train": 0.5, "val": 0.5},
            "seed": 42,
            "stratify": "class",
        },
    }
    if tasks is not None:
        payload["tasks"] = tasks
    else:
        payload["classes"] = list(classes)
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _make_dvx_classification_dataset(tmp_path, classes=("cat", "dog")):
    """构造一个真实的二分 v2 DVX 分类数据集（每类 2 张，ratio 0.5/0.5）。"""
    root = tmp_path / "dvx"
    for index in range(4):
        cls = classes[index % len(classes)]
        _write_image(root / cls / f"{cls}_{index}.png")
    spec_path = _write_v2_spec(
        tmp_path / "dvx_dataset.yaml",
        name="contract_cls",
        root="dvx",
        classes=classes,
    )
    return DVXDataset(spec_path, split="train")


def _make_dvx_multi_task_dataset(tmp_path, tasks=None):
    """构造一个真实的两任务 v2 DVX 数据集（licence 2 类、logo 1 类，每类 2 张）。"""
    root = tmp_path / "dvx_multi_task"
    if tasks is None:
        tasks = [
            {"name": "licence", "path": "T_licence", "classes": ["无", "短牌照"]},
            {"name": "logo", "path": "T_logo", "classes": ["一体奇瑞标"]},
        ]
    for task in tasks:
        for cls in task["classes"]:
            for index in range(2):
                _write_image(root / task["path"] / cls / f"{cls}_{index}.png")
    spec_path = _write_v2_spec(
        tmp_path / "dvx_multi_task.yaml",
        name="contract_multi",
        root="dvx_multi_task",
        tasks=tasks,
    )
    return DVXDataset(spec_path, split="train")


MULTI_TASK_STAGES = [
    {"type": "conv_norm_act", "in_channels": 3, "out_channels": 8, "stride": 2},
    {"type": "conv_norm_act", "in_channels": 8, "out_channels": 16, "stride": 2},
]


def _make_multi_task_model(num_classes):
    """按 {任务: 类别数} 构建 MultiTaskClassifier（不做前向，仅用于契约校验）。"""
    return MultiTaskClassifier(
        backbone={
            "type": "sequential_backbone",
            "stages": MULTI_TASK_STAGES,
            "input_size": 8,
        },
        heads={name: {"num_classes": count} for name, count in num_classes.items()},
    )


class _ScalarMultiTaskModel(BaseModel):
    """声明多任务能力、但 num_classes 仍是标量的模型（用于测混用类型的报错分支）。"""

    supported_tasks = ("multi_task_classification",)

    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, task=None, **kwargs):
        return {}


def _tiny_loader(n=4, num_classes=3):
    """分类 batch 的极简 loader（图像 + label）。"""

    class _DS(torch.utils.data.Dataset):
        def __len__(self):
            return n

        def __getitem__(self, index):
            return {
                "image": torch.zeros(3, 32, 32),
                "label": torch.tensor(index % num_classes),
            }

    return DataLoader(_DS(), batch_size=2)


# ---------------------------------------------------------------------------
# P2-1 模型能力声明
# ---------------------------------------------------------------------------


class TestModelTaskTypes:
    """``model_task_types`` 的取值优先级。"""

    def test_supported_tasks_takes_priority(self):
        class MultiTaskModel(BaseModel):
            supported_tasks = ("classification", "detection")
            task_type = "segmentation"

        assert model_task_types(MultiTaskModel()) == ("classification", "detection")

    def test_falls_back_to_task_type(self):
        class TaskTypeOnly(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.task_type = "segmentation"

        assert model_task_types(TaskTypeOnly()) == ("segmentation",)

    def test_returns_empty_when_undeclared(self):
        class Plain(torch.nn.Module):
            def forward(self, x):
                return x

        assert model_task_types(Plain()) == ()

    def test_existing_models_keep_declaration(self):
        """生产默认模型保留各自任务能力声明（Toy 退出后改由正式默认模型锁定）。"""
        from dvisionix.config import Config
        from dvisionix.models import build_model

        for task in ("classification", "detection", "segmentation"):
            model = build_model(Config.from_default(task).model.to_dict())
            assert model_task_types(model) == (task,)

    def test_class_level_task_type_declaration_is_respected(self):
        """子类用类属性声明 task_type 时，``super().__init__()`` 不应把它覆盖成 None。"""

        class ClassAttrDetectionModel(BaseModel):
            task_type = "detection"

            def forward(self, x):
                return x

        model = ClassAttrDetectionModel()
        assert model.task_type == "detection"
        assert model_task_types(model) == ("detection",)


# ---------------------------------------------------------------------------
# P2-2 Task 契约
# ---------------------------------------------------------------------------


TASK_CONTRACT_TABLE = [
    (
        ClassificationTask,
        "classification",
        ("classification",),
        ("classification",),
        ("image", "label"),
    ),
    (
        MultiLabelTask,
        "multi_label",
        ("classification",),
        ("multi_label",),
        ("image", "label"),
    ),
    (
        DetectionTask,
        "detection",
        ("detection",),
        ("detection",),
        ("image", "boxes", "labels"),
    ),
    (
        SegmentationTask,
        "segmentation",
        ("segmentation",),
        ("segmentation",),
        ("image", "mask"),
    ),
    (
        MaskFormerTask,
        "segmentation",
        ("segmentation",),
        ("segmentation", "instance_segmentation", "panoptic_segmentation"),
        ("image", "mask"),
    ),
    (SimCLRTask, "simclr", ("classification",), ("simclr",), ("image1", "image2")),
    (
        LinearEvalTask,
        "linear_eval",
        ("classification",),
        ("classification",),
        ("image", "label"),
    ),
    (
        MultiTaskClassificationTask,
        "multi_task_classification",
        ("multi_task_classification",),
        ("multi_task_classification",),
        ("image", "label", "task"),
    ),
]


@pytest.mark.parametrize(
    "task_cls,task_type,accepted_model_tasks,accepted_data_types,required_fields",
    TASK_CONTRACT_TABLE,
    ids=[row[0].__name__ for row in TASK_CONTRACT_TABLE],
)
def test_task_contract_attributes(
    task_cls, task_type, accepted_model_tasks, accepted_data_types, required_fields
):
    """内置任务的契约类属性必须与 P2-2 声明表完全一致。"""
    assert task_cls.task_type == task_type
    assert task_cls.accepted_model_tasks == accepted_model_tasks
    assert task_cls.accepted_data_types == accepted_data_types
    assert task_cls.required_batch_fields == required_fields


@pytest.mark.parametrize(
    "task_cls,transform_name",
    [
        (ClassificationTask, "ClassificationTransforms"),
        (MultiLabelTask, "ClassificationTransforms"),
        (LinearEvalTask, "ClassificationTransforms"),
        (DetectionTask, "DetectionTransforms"),
        (SegmentationTask, "SegmentationTransforms"),
        (MaskFormerTask, "SegmentationTransforms"),
        (SimCLRTask, "SimCLRTransforms"),
        (MultiTaskClassificationTask, "ClassificationTransforms"),
    ],
)
def test_task_build_transforms(task_cls, transform_name):
    """``build_transforms`` 必须返回对应任务的预设变换。"""
    train_tf = task_cls.build_transforms(train=True, image_size=32)
    val_tf = task_cls.build_transforms(train=False, image_size=32)
    assert type(train_tf).__name__ == transform_name
    assert type(val_tf).__name__ == transform_name
    assert train_tf.train is True
    assert val_tf.train is False


def test_base_task_build_transforms_defaults_to_none():
    assert BaseTask.build_transforms(train=True, image_size=32) is None


# ---------------------------------------------------------------------------
# P2-3 契约校验
# ---------------------------------------------------------------------------


class TestTaskModelContract:
    """``check_task_model``：任务与模型能力 / 类别数校验。"""

    def test_classification_model_with_segmentation_task_raises(self):
        """分类模型 + 分割任务：必须在训练前报 TaskModelMismatchError。"""
        task = SegmentationTask(num_classes=3)
        model = IsolatedSimpleCNN(num_classes=3, in_channels=3)

        with pytest.raises(TaskModelMismatchError) as excinfo:
            check_task_model(task, model)

        message = str(excinfo.value)
        assert "SegmentationTask" in message
        assert "IsolatedSimpleCNN" in message
        assert "classification" in message  # 模型声明的能力
        assert "segmentation" in message  # 任务要求的能力
        assert "提示" in message  # 包含修复建议

    def test_detection_model_with_classification_task_raises(self):
        """检测模型 + 分类任务：必须在训练前报 TaskModelMismatchError。"""
        task = ClassificationTask(num_classes=3)
        model = IsolatedGridDetectionModel(num_classes=3)

        with pytest.raises(TaskModelMismatchError) as excinfo:
            check_task_model(task, model)

        message = str(excinfo.value)
        assert "ClassificationTask" in message
        assert "IsolatedGridDetectionModel" in message
        assert "detection" in message
        assert "classification" in message
        assert "提示" in message

    def test_num_classes_mismatch_raises(self, tmp_path):
        """DVX 数据集 num_classes 与模型不一致：报 TaskDataMismatchError。"""
        dataset = _make_dvx_classification_dataset(tmp_path)  # 2 类
        task = ClassificationTask(num_classes=3)
        model = IsolatedSimpleCNN(num_classes=3, in_channels=3)

        with pytest.raises(TaskDataMismatchError) as excinfo:
            check_task_model(task, model, dataset)

        message = str(excinfo.value)
        assert "num_classes" in message
        assert "2" in message and "3" in message
        assert "提示" in message

    def test_matching_passes(self, tmp_path):
        """分类任务 + 分类模型 + 同类 DVX 数据集：放行。"""
        dataset = _make_dvx_classification_dataset(tmp_path)  # 2 类
        check_task_model(
            ClassificationTask(num_classes=2), IsolatedSimpleCNN(num_classes=2), dataset
        )
        check_task_data(ClassificationTask(num_classes=2), dataset)

    def test_undeclared_task_capabilities_skip_model_check(self):
        """自定义任务未声明 accepted_model_tasks 时跳过能力校验（渐进式契约）。"""

        class UndeclaredTask(ClassificationTask):
            accepted_model_tasks = ()

        task = UndeclaredTask(num_classes=3)
        # 检测模型也不报错：任务没有声明任何能力，无从判断
        check_task_model(task, IsolatedGridDetectionModel(num_classes=3))


class TestMultiTaskNumClassesContract:
    """P3-3：多任务分类的字典类别数校验（``task_num_classes`` vs 模型 ``num_classes``）。"""

    def test_dataset_exposes_task_num_classes(self, tmp_path):
        """DVX 多任务数据集：task_num_classes 为 {任务: 类别数}，num_classes 仍为 None。"""
        dataset = _make_dvx_multi_task_dataset(tmp_path)

        assert dataset.data_type == "multi_task_classification"
        assert dataset.task_names == ["licence", "logo"]
        assert dataset.num_classes is None
        assert dataset.task_num_classes == {"licence": 2, "logo": 1}

    def test_task_filter_keeps_full_task_table(self, tmp_path):
        """``task=`` 过滤只影响样本，不影响 spec 级的任务类别表。"""
        dataset = _make_dvx_multi_task_dataset(tmp_path)
        filtered = DVXDataset(dataset.spec, split="train", task="licence")

        assert filtered.task_num_classes == {"licence": 2, "logo": 1}

    def test_single_task_dataset_returns_none(self, tmp_path):
        dataset = _make_dvx_classification_dataset(tmp_path)
        assert dataset.task_num_classes is None

    def test_matching_multi_task_setup_passes(self, tmp_path):
        """任务 + 模型 + 数据集三者一致：放行。"""
        dataset = _make_dvx_multi_task_dataset(tmp_path)
        task = MultiTaskClassificationTask()
        model = _make_multi_task_model({"licence": 2, "logo": 1})

        check_task_model(task, model, dataset)
        check_task_data(task, dataset)

    def test_num_classes_mismatch_raises(self, tmp_path):
        """某个任务的类别数不一致：报 TaskDataMismatchError 并列出差异。"""
        dataset = _make_dvx_multi_task_dataset(tmp_path)  # licence 2 / logo 1
        model = _make_multi_task_model({"licence": 2, "logo": 2})

        with pytest.raises(TaskDataMismatchError) as excinfo:
            check_task_model(MultiTaskClassificationTask(), model, dataset)

        message = str(excinfo.value)
        assert "logo" in message
        assert "数据集 1" in message and "模型 2" in message
        assert "提示" in message

    def test_missing_task_name_raises(self, tmp_path):
        """模型缺少数据集里的某个任务头：报错并提示缺少的任务名。"""
        dataset = _make_dvx_multi_task_dataset(tmp_path)
        model = _make_multi_task_model({"licence": 2})

        with pytest.raises(TaskDataMismatchError) as excinfo:
            check_task_model(MultiTaskClassificationTask(), model, dataset)

        message = str(excinfo.value)
        assert "缺少" in message and "logo" in message
        assert "提示" in message

    def test_extra_task_name_raises(self, tmp_path):
        """模型多出数据集里没有的分类头：报错并提示多出的任务名。"""
        dataset = _make_dvx_multi_task_dataset(tmp_path)
        model = _make_multi_task_model({"licence": 2, "logo": 1, "brand": 4})

        with pytest.raises(TaskDataMismatchError, match="brand"):
            check_task_model(MultiTaskClassificationTask(), model, dataset)

    def test_dict_model_with_scalar_dataset_raises(self, tmp_path):
        """模型给逐任务类别数、数据集只有标量 num_classes：结构不符，报错。"""
        dataset = _make_dvx_classification_dataset(tmp_path)  # num_classes=2
        model = _make_multi_task_model({"licence": 2, "logo": 1})

        with pytest.raises(TaskDataMismatchError, match="无法逐任务比对"):
            check_task_model(MultiTaskClassificationTask(), model, dataset)

    def test_scalar_model_with_dict_dataset_raises(self, tmp_path):
        """数据集给逐任务类别数、模型只有标量 num_classes：同样报错。"""
        dataset = _make_dvx_multi_task_dataset(tmp_path)
        model = _ScalarMultiTaskModel(num_classes=2)

        with pytest.raises(TaskDataMismatchError, match="无法逐任务比对"):
            check_task_model(MultiTaskClassificationTask(), model, dataset)

    def test_dataset_without_num_classes_is_skipped(self):
        """没有 num_classes / task_num_classes 的数据集（非 DVX）：跳过类别数校验。"""
        dataset = CustomDataset(samples=[{"image": "unused.png", "label": 0}])
        model = _make_multi_task_model({"licence": 2, "logo": 1})

        check_task_model(MultiTaskClassificationTask(), model, dataset)


class TestTaskDataContract:
    """``check_task_data``：DVX data_type 校验与非 DVX 放行。"""

    def test_dvx_data_type_mismatch_raises(self, tmp_path):
        """DVX 分类数据集 + 检测任务：报 TaskDataMismatchError。"""
        dataset = _make_dvx_classification_dataset(tmp_path)
        task = DetectionTask(num_classes=2)

        with pytest.raises(TaskDataMismatchError) as excinfo:
            check_task_data(task, dataset)

        message = str(excinfo.value)
        assert "DVXDataset" in message
        assert "classification" in message  # dataset 的 data_type
        assert "detection" in message  # 任务要求的集合
        assert "提示" in message

    def test_non_dvx_dataset_skips_data_type_check(self):
        """没有 data_type 属性的数据集（CustomDataset / 公开预设）直接放行。"""
        dataset = CustomDataset(samples=[{"image": "unused.png", "mask": "unused.png"}])
        assert not hasattr(dataset, "data_type")
        # 即便任务与样本结构不匹配，本函数也不应仅凭 data_type 报错
        check_task_data(SegmentationTask(num_classes=3), dataset)

    def test_undeclared_data_types_skip_data_check(self, tmp_path):
        """自定义任务未声明 accepted_data_types 时跳过 data_type 校验。"""

        class UndeclaredTask(ClassificationTask):
            accepted_data_types = ()

        dataset = _make_dvx_classification_dataset(tmp_path)
        check_task_data(UndeclaredTask(num_classes=2), dataset)


class TestBatchFieldContract:
    """``check_batch_fields``：首个训练 batch 的字段校验。"""

    def test_missing_batch_fields_raises(self):
        batch = {"image": torch.zeros(2, 3, 8, 8)}

        with pytest.raises(TaskDataMismatchError) as excinfo:
            check_batch_fields(ClassificationTask(num_classes=3), batch)

        message = str(excinfo.value)
        assert "label" in message  # 缺失字段
        assert "image" in message  # 实际 batch 键
        assert "data_type" in message and "transforms" in message and "collate" in message
        assert "提示" in message

    def test_complete_batch_passes(self):
        batch = {
            "image": torch.zeros(2, 3, 8, 8),
            "label": torch.tensor([0, 1]),
        }
        check_batch_fields(ClassificationTask(num_classes=3), batch)

    def test_non_dict_batch_raises(self):
        with pytest.raises(TaskDataMismatchError, match="字典 batch"):
            check_batch_fields(ClassificationTask(num_classes=3), [torch.zeros(2, 3, 8, 8)])


# ---------------------------------------------------------------------------
# Trainer 接线
# ---------------------------------------------------------------------------


class TestTrainerWiring:
    """Trainer.fit 必须在训练开始前完成校验。"""

    def test_fit_rejects_mismatch_before_model_wrap(self):
        """模型/任务错配：fit 立即报错，此时 model 尚未被包装/搬设备。"""
        trainer = Trainer(
            SegmentationTask(num_classes=3),
            _tiny_loader(),
            max_epochs=1,
            device="cpu",
            log_interval=999,
        )
        with pytest.raises(TaskModelMismatchError):
            trainer.fit(IsolatedSimpleCNN(num_classes=3, in_channels=3))
        assert trainer.model is None, "校验必须发生在 _wrap_model 之前"
        assert trainer.global_step == 0, "校验失败时不得进入训练循环"

    def test_fit_rejects_wrong_batch_fields_before_first_step(self):
        """batch 字段不匹配：首个 batch 即报错，且没有执行任何优化步。"""

        class _WrongDS(torch.utils.data.Dataset):
            def __len__(self):
                return 4

            def __getitem__(self, index):
                return {"image": torch.zeros(3, 8, 8), "mask": torch.zeros(8, 8).long()}

        loader = DataLoader(_WrongDS(), batch_size=2)
        trainer = Trainer(
            ClassificationTask(num_classes=3),
            loader,
            max_epochs=1,
            device="cpu",
            log_interval=999,
        )
        with pytest.raises(TaskDataMismatchError, match="label"):
            trainer.fit(IsolatedSimpleCNN(num_classes=3, in_channels=3))
        assert trainer.global_step == 0, "字段校验必须发生在第一次优化器步进之前"

    def test_fit_accepts_matching_non_dvx_dataset(self):
        """匹配的非 DVX 数据集（无 data_type）应正常训练，不被契约误拦。"""
        trainer = Trainer(
            ClassificationTask(num_classes=3),
            _tiny_loader(n=4),
            _tiny_loader(n=4),
            max_epochs=1,
            device="cpu",
            log_interval=999,
        )
        result = trainer.fit(IsolatedSimpleCNN(num_classes=3, in_channels=3))
        assert result["global_step"] > 0


# ---------------------------------------------------------------------------
# 契约结构自检
# ---------------------------------------------------------------------------


def test_contract_module_exports_all_checks():
    from dvisionix.training import contract

    for name in ("check_task_model", "check_task_data", "check_batch_fields"):
        assert callable(getattr(contract, name))


def test_dataset_stub_without_data_type_is_skipped():
    """任意没有 data_type 的对象都应被 check_task_data 放行。"""
    check_task_data(SegmentationTask(num_classes=3), types.SimpleNamespace())
