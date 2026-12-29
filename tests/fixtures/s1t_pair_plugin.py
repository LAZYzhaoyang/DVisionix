# -*- coding: utf-8 -*-
"""仓库外 S1-T AC-01 最小 pair_task 插件（显式 --plugin 加载；无 image/num_classes）。"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, Sampler

from dvisionix.errors import ConfigError, ExtensionError
from dvisionix.extensions import (
    BatchPolicy,
    ClassPolicy,
    EvaluationProtocol,
    EvaluationReport,
    Evaluator,
    SamplingPolicy,
    TaskActions,
    TaskDescriptor,
    register_task,
)

__version__ = "0.1.0"


def _image_tensor(path: Path, image_size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((image_size, image_size))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


class PairDataset(Dataset):
    """Rows contain left/right image paths, relation (0/1), sample_id (no image key)."""

    def __init__(self, root: Path, split: str, *, image_size: int, batch_size: int):
        path = root / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"pair split 文件不存在: {path}")
        self.root = root
        self.split = split
        self.image_size = int(image_size)
        self.batch_size = int(batch_size)
        self.rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not self.rows:
            raise ConfigError(f"pair split 为空: {path}")
        self.sample_ids = tuple(str(row["sample_id"]) for row in self.rows)
        digest = hashlib.sha256()
        digest.update(path.read_bytes())
        for row in self.rows:
            for key in ("left", "right"):
                digest.update((root / row[key]).read_bytes())
        self.data_fingerprint = "sha256:" + digest.hexdigest()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return {
            "left": _image_tensor(self.root / row["left"], self.image_size),
            "right": _image_tensor(self.root / row["right"], self.image_size),
            "relation": int(row["relation"]),
            "sample_id": str(row["sample_id"]),
        }


def pair_collate(items):
    return {
        "left": torch.stack([item["left"] for item in items], dim=0),
        "right": torch.stack([item["right"] for item in items], dim=0),
        "relation": torch.tensor([item["relation"] for item in items], dtype=torch.long),
        "sample_id": [item["sample_id"] for item in items],
    }


class PairBatchSampler(Sampler):
    """Absolute-epoch deterministic batch order (seed, epoch, split)."""

    def __init__(self, dataset, split, seed):
        self.dataset = dataset
        self.split = str(split)
        self.seed = int(seed)
        self.batch_size = int(getattr(dataset, "batch_size", 1))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _order(self):
        rng = random.Random(f"pair:{self.seed}:{self.epoch}:{self.split}")
        order = list(range(len(self.dataset)))
        rng.shuffle(order)
        return order

    def __iter__(self):
        order = self._order()
        for start in range(0, len(order), self.batch_size):
            yield order[start : start + self.batch_size]

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size


class PairEvaluator(Evaluator):
    """Full-dataset evaluator: accumulates all per-sample records; never batch averages."""

    def reset(self, protocol: EvaluationProtocol) -> None:
        self.protocol = protocol
        self._records = []

    def update(self, records) -> None:
        if not isinstance(records, (list, tuple)):
            raise ExtensionError("pair evaluator records 必须是列表")
        for record in records:
            if not isinstance(record, dict) or "sample_id" not in record:
                raise ExtensionError("pair evaluator record 必须含 sample_id/score/target")
            if "score" not in record or "target" not in record:
                raise ExtensionError("pair evaluator record 必须含 score/target")
            self._records.append(
                {
                    "sample_id": str(record["sample_id"]),
                    "score": float(record["score"]),
                    "target": int(record["target"]),
                }
            )

    def finalize(self) -> EvaluationReport:
        records = list(self._records)
        n = len(records)
        if n == 0:
            return EvaluationReport(
                metrics={"accuracy": 0.0},
                sample_count=0,
                sample_ids=(),
                coverage={"source": "pair records", "n": 0},
                protocol=self.protocol,
                metadata={"metric": "full_dataset_accuracy"},
            )
        correct = sum(1 for item in records if (item["score"] > 0.0) == (item["target"] == 1))
        return EvaluationReport(
            metrics={
                "accuracy": correct / n,
                "positive_rate": sum(item["target"] for item in records) / n,
            },
            sample_count=n,
            sample_ids=tuple(item["sample_id"] for item in records),
            coverage={
                "source": "pair records",
                "unique_sample_ids": len({r["sample_id"] for r in records}),
            },
            protocol=self.protocol,
            metadata={"metric": "full_dataset_accuracy", "denominator": n},
        )


def _forward_pair(task, model, batch, device):
    left = task.to_device(batch["left"], device)
    right = task.to_device(batch["right"], device)
    relation = task.to_device(batch["relation"], device).float()
    outputs = model({"query": left, "reference": right})
    query = outputs["query"].flatten(1)
    reference = outputs["reference"].flatten(1)
    logits = F.cosine_similarity(query, reference, dim=1, eps=1e-8)
    return logits, relation


def training_step(task, model, batch, device):
    logits, relation = _forward_pair(task, model, batch, device)
    loss = F.binary_cross_entropy_with_logits(logits, relation)
    with torch.no_grad():
        accuracy = (((logits > 0).float()) == relation).float().mean()
    return {"loss": loss, "acc": accuracy}


def validation_step(task, model, batch, device):
    logits, relation = _forward_pair(task, model, batch, device)
    loss = F.binary_cross_entropy_with_logits(logits, relation)
    with torch.no_grad():
        accuracy = (((logits > 0).float()) == relation).float().mean()
        records = [
            {
                "sample_id": str(sample_id),
                "score": float(logits[index].detach().cpu()),
                "target": int(relation[index].detach().cpu()),
            }
            for index, sample_id in enumerate(batch["sample_id"])
        ]
    return {"loss": loss, "acc": accuracy, "records": records}


def build_dataset(task, cfg, split):
    root_raw = cfg.get("data", {}).get("root")
    if not root_raw:
        raise ConfigError("pair_task 需要 data.root 指向 pair 数据目录")
    return PairDataset(
        Path(root_raw),
        str(split),
        image_size=int(cfg.get("data", {}).get("image_size", 8)),
        batch_size=int(cfg.get("training", {}).get("batch_size", 4)),
    )


def make_evaluator(task, protocol):
    return PairEvaluator()


def validate_config(cfg):
    root_raw = cfg.get("data", {}).get("root")
    if not root_raw or not Path(root_raw).is_dir():
        raise ConfigError(f"pair_task data.root 不存在: {root_raw!r}")


def _batch_count(batch):
    return len(batch["sample_id"])


register_task(
    TaskDescriptor(
        name="pair_task",
        actions=TaskActions(
            training_step=training_step,
            validation_step=validation_step,
            build_dataset=build_dataset,
            make_evaluator=make_evaluator,
        ),
        class_policy=ClassPolicy.none(),
        batch_policy=BatchPolicy(count=_batch_count, name="pair_samples"),
        sampling_policy=SamplingPolicy(
            batch_sampler_factory=lambda dataset, split, seed: PairBatchSampler(
                dataset, split, seed
            ),
            collate_fn=pair_collate,
            name="pair_batch_sampler",
        ),
        accepted_model_tasks=(),
        accepted_data_types=(),
        required_batch_fields=("left", "right", "relation", "sample_id"),
        required_annotations=(),
        config_validator=validate_config,
        version=__version__,
        description="repository-external pair relation task (AC-01)",
        supports_resume=True,
        supports_ddp=False,
    )
)
