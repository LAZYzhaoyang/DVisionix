# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: EMA 回调契约测试：原地更新、只处理浮点张量、resume 保留影子。
"""EMA 回调契约测试（ADR-0009）。

v1.0.0 的实现有三个问题：

1. ``shadow[k] = decay * shadow[k] + (1 - decay) * v.float()`` 每步为每个参数
   新建张量（25M 参数模型每步多分配 ~100MB），实测开销占训练总耗时 17%；
2. 遍历 ``state_dict()`` 的**全部**条目，包括整型 buffer
   （``num_batches_tracked`` 这类计数器），对它们做滑动平均没有意义；
3. ``on_train_begin`` 无条件用当前模型权重重建影子 —— 续训时会把
   ``load_state_dict`` 刚恢复的 EMA 状态清零。
"""

import pytest
import torch
import torch.nn as nn

from dvisionix.training.callbacks import EMA


class _ModelWithIntBuffer(nn.Module):
    """同时含浮点参数、浮点 buffer 与整型 buffer 的模型。"""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.register_buffer("running_mean", torch.zeros(4))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def forward(self, x):
        return self.fc(x)


class _FakeTrainer:
    def __init__(self, model):
        self.model = model
        self.current_epoch = 0
        self.work_dir = None


@pytest.mark.unit
def test_shadow_covers_only_floating_tensors():
    model = _ModelWithIntBuffer()
    ema = EMA(decay=0.9)
    ema.on_train_begin(_FakeTrainer(model))

    assert "fc.weight" in ema.shadow
    assert "running_mean" in ema.shadow
    assert "num_batches_tracked" not in ema.shadow, "整型计数器不应参与滑动平均"
    assert ema.shadow["fc.weight"].dtype == torch.float32


@pytest.mark.unit
def test_inplace_update_matches_reference_formula():
    """原地更新必须与参考公式逐元素一致。"""
    model = _ModelWithIntBuffer()
    ema = EMA(decay=0.9)
    trainer = _FakeTrainer(model)
    ema.on_train_begin(trainer)

    reference = {k: v.clone() for k, v in ema.shadow.items()}
    for step in range(5):
        with torch.no_grad():
            model.fc.weight.add_(0.1 * (step + 1))
            model.running_mean.add_(0.2)
        ema.on_batch_end(trainer, step, {}, "train")
        for key in reference:
            source = trainer.model.state_dict()[key].float()
            reference[key] = 0.9 * reference[key] + 0.1 * source

    for key, expected in reference.items():
        assert torch.allclose(ema.shadow[key], expected, atol=1e-6), key


@pytest.mark.unit
def test_shadow_tensors_are_updated_in_place():
    """影子张量对象在更新前后必须是同一个（否则说明仍在每步分配新张量）。"""
    model = _ModelWithIntBuffer()
    ema = EMA(decay=0.9)
    trainer = _FakeTrainer(model)
    ema.on_train_begin(trainer)

    before = {k: id(v) for k, v in ema.shadow.items()}
    with torch.no_grad():
        model.fc.weight.add_(1.0)
    ema.on_batch_end(trainer, 0, {}, "train")
    after = {k: id(v) for k, v in ema.shadow.items()}
    assert before == after, "影子张量被替换了，说明不是原地更新"


@pytest.mark.unit
def test_validation_mode_does_not_update_shadow():
    model = _ModelWithIntBuffer()
    ema = EMA(decay=0.9)
    trainer = _FakeTrainer(model)
    ema.on_train_begin(trainer)
    snapshot = {k: v.clone() for k, v in ema.shadow.items()}

    with torch.no_grad():
        model.fc.weight.add_(5.0)
    ema.on_batch_end(trainer, 0, {}, "val")
    for key, value in snapshot.items():
        assert torch.equal(ema.shadow[key], value), key


@pytest.mark.unit
def test_resume_preserves_shadow_instead_of_resetting():
    """续训时 on_train_begin 不得用当前权重覆盖已恢复的影子。"""
    model = _ModelWithIntBuffer()
    ema = EMA(decay=0.999)
    trainer = _FakeTrainer(model)
    ema.on_train_begin(trainer)

    # 模拟训练一段时间后保存
    with torch.no_grad():
        model.fc.weight.add_(3.0)
    for step in range(3):
        ema.on_batch_end(trainer, step, {}, "train")
    saved = {k: v.clone() for k, v in ema.shadow.items()}
    assert not torch.allclose(saved["fc.weight"], model.fc.weight.float())

    # 新回调从 checkpoint 恢复影子，然后开始新一轮训练
    resumed = EMA(decay=0.999)
    resumed.load_state_dict({**ema.state_dict()})
    resumed.on_train_begin(trainer)

    for key, value in saved.items():
        assert torch.equal(
            resumed.shadow[key], value
        ), f"{key} 的影子在 on_train_begin 后被重置，续训会丢失 EMA 状态"
    # 恢复后引用对必须补齐，更新才生效
    assert len(resumed._pairs) == len(saved)
    resumed.on_batch_end(trainer, 0, {}, "train")
    assert not torch.equal(resumed.shadow["fc.weight"], saved["fc.weight"])


@pytest.mark.unit
def test_state_dict_roundtrip_includes_keys():
    model = _ModelWithIntBuffer()
    ema = EMA(decay=0.9)
    ema.on_train_begin(_FakeTrainer(model))
    state = ema.state_dict()
    assert state["keys"] == ema._keys

    restored = EMA()
    restored.load_state_dict(state)
    assert restored._keys == ema._keys
    assert set(restored.shadow) == set(ema.shadow)


@pytest.mark.unit
def test_legacy_state_dict_without_keys_is_supported():
    """v1.0.0 保存的 EMA 状态没有 keys 字段，必须仍能恢复。"""
    model = _ModelWithIntBuffer()
    ema = EMA(decay=0.9)
    ema.on_train_begin(_FakeTrainer(model))
    legacy = {
        "decay": ema.decay,
        "decay_warmup_epochs": ema.decay_warmup_epochs,
        "shadow": ema.shadow,
    }

    restored = EMA()
    restored.load_state_dict(legacy)
    assert set(restored._keys) == set(ema.shadow)


# ---------------------------------------------------------------------------
# GPU + resume 设备一致性（BUG-004）
# ---------------------------------------------------------------------------
_CUDA_AVAILABLE = torch.cuda.is_available()


def _make_resumed_ema_on(model, **kwargs):
    """模拟一次「GPU 训练 → CPU checkpoint → resume」的 EMA 状态恢复。

    真实链路：``Trainer.save_checkpoint`` 里 EMA 的 ``state_dict`` 被
    ``torch.save`` 序列化，``Trainer.load_checkpoint`` 用
    ``torch.load(map_location="cpu")`` 读回 → 影子全部在 CPU；而模型已在 CUDA 上。
    """
    source = EMA(decay=0.9, **kwargs)
    source.on_train_begin(_FakeTrainer(model))
    with torch.no_grad():
        model.fc.weight.add_(1.0)
    source.on_batch_end(_FakeTrainer(model), 0, {}, "train")

    state = source.state_dict()
    # map_location="cpu" 的效果：影子张量回到 CPU
    state["shadow"] = {key: value.detach().cpu() for key, value in state["shadow"].items()}
    resumed = EMA(decay=0.9, **kwargs)
    resumed.load_state_dict(state)
    assert resumed.shadow and all(value.device.type == "cpu" for value in resumed.shadow.values())
    return resumed


@pytest.mark.cuda
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="需要 CUDA 设备验证跨设备搬运")
def test_resume_moves_cpu_shadow_to_cuda_model():
    """BUG-004：CPU checkpoint 恢复的 shadow 必须搬到模型设备后才能参与更新。"""
    device = torch.device("cuda:0")
    model = _ModelWithIntBuffer().to(device)
    resumed = _make_resumed_ema_on(model)
    trainer = _FakeTrainer(model)

    resumed.on_train_begin(trainer)  # 修复点：重建引用对时把 shadow 搬到模型设备

    assert resumed._pairs, "resume 后必须重建引用对"
    for key, (shadow, value) in zip(resumed._keys, resumed._pairs):
        assert shadow.device == value.device == device, f"{key} 的 shadow/value 设备不一致"
        assert shadow.dtype == torch.float32
        assert torch.equal(shadow, resumed.shadow[key])

    # 首个 batch 的原地更新不应再抛 device mismatch
    with torch.no_grad():
        model.fc.weight.add_(1.0)
    resumed.on_batch_end(trainer, 0, {}, "train")


@pytest.mark.cuda
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="需要 CUDA 设备验证跨设备搬运")
def test_on_batch_end_heals_device_mismatch_defensively():
    """on_batch_end 的防御分支：引用对设备不一致时自动重建而不是崩溃。"""
    device = torch.device("cuda:0")
    model = _ModelWithIntBuffer().to(device)
    ema = EMA(decay=0.9)
    trainer = _FakeTrainer(model)
    ema.on_train_begin(trainer)

    # 人为制造「shadow 在 CPU、value 在 GPU」的引用对（模拟未走 on_train_begin 的搬运）
    ema._pairs = [(shadow.detach().cpu(), value) for shadow, value in ema._pairs]

    with torch.no_grad():
        model.fc.weight.add_(1.0)
    ema.on_batch_end(trainer, 0, {}, "train")  # 不应抛 device mismatch

    for shadow, value in ema._pairs:
        assert shadow.device == value.device == device
    # 防御分支重建后，影子状态仍是原 shadow 字典里的对象（原地更新语义不变）
    assert set(ema.shadow) == set(ema._keys)


@pytest.mark.cuda
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="需要 CUDA 设备验证 save_final")
def test_save_final_exports_cpu_tensors(tmp_path):
    """save_final 写盘前必须 .cpu()：产物与会话设备无关。"""
    model = _ModelWithIntBuffer().to(torch.device("cuda:0"))
    ema = EMA(decay=0.9, save_final=True)
    trainer = _FakeTrainer(model)
    trainer.work_dir = str(tmp_path)
    ema.on_train_begin(trainer)
    assert any(value.device.type == "cuda" for value in ema.shadow.values())

    ema.on_train_end(trainer)

    path = tmp_path / "ema_last.pt"
    assert path.exists()
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state, "ema_last.pt 不应为空"
    assert all(value.device.type == "cpu" for value in state.values())


@pytest.mark.unit
def test_on_train_begin_rebuilds_pairs_via_helper_in_resume_branch(monkeypatch):
    """resume 分支必须走设备对齐的 ``_rebuild_pairs``（CPU 可跑的模拟断言）。"""
    model = _ModelWithIntBuffer()
    ema = EMA(decay=0.9)
    ema.on_train_begin(_FakeTrainer(model))
    saved = {key: value.clone() for key, value in ema.shadow.items()}

    calls = []
    original = EMA._rebuild_pairs

    def _tracked(self, model_state):
        calls.append(len(model_state))
        return original(self, model_state)

    monkeypatch.setattr(EMA, "_rebuild_pairs", _tracked)
    resumed = EMA(decay=0.9)
    resumed.load_state_dict({**ema.state_dict()})
    resumed.on_train_begin(_FakeTrainer(model))

    assert calls, "resume 分支必须调用 _rebuild_pairs 做设备/dtype 对齐"
    assert set(resumed._keys) == set(saved)
    for shadow, value in resumed._pairs:
        assert shadow.device == value.device
