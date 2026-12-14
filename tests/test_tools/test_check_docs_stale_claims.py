# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-054 文档-实现口径校验（tools/check_docs.py 的 stale_claim 类）规则自测。
"""``tools/check_docs.py`` 新增「文档-实现口径」校验（``BUG-054``）的测试。

两部分：

1. **真实仓库门禁**：对当前仓库跑完整 ``Checker.run()``，要求零错误；新增的
   ``stale_claim.*`` 错误必须为空，且扫描确实覆盖了当前文档（``stale_claim_docs > 0``）。
   ``stale_claim.missing_link`` 是**警告级**（合法警告语境漏链，不阻断 CI）。
2. **检查器自测**：在 ``tmp_path`` 造迷你文档树，逐条验证：
   - 失效配置键（``training.callbacks`` / ``training.gradient_clip_value`` 的点号形态与
     YAML 键形态）、旧 DDP「2+ CUDA 卡」要求、DINO 去噪「未修复」残留、未限定的
     「rank≠0 的 ``val_*`` 恒为 0」、``ema_last.pt`` 「仍无 rank0 守卫 / 多 rank
     竞争写」的过时声明 → error（``BUG-055`` 已 fixed，正向「仅 rank0 写」为真）；
   - 同一段落带否定/历史语境（「旧文档/无效/错误示例/声称/已过时/已修复」）与真实仓库的
     合法写法 → 不误报；
   - 排除目录（``archive/``/``todo/``/``decisions/``、``CHANGELOG.md``）不参与扫描；
   - 合法警告语境缺 ``BUG-``/``TD-`` 链接 → 只报 ``stale_claim.missing_link`` 警告。

测试只读真实仓库、只在 ``tmp_path`` 写文件；不 import torch，保持秒级。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tools import check_docs

#: 本测试涉及的新增错误 code（报告前缀固定，便于与旧检查类别区分）
STALE_ERROR_CODES = frozenset(
    {
        "stale_claim.invalid_config_key",
        "stale_claim.ddp_card_requirement",
        "stale_claim.dino_denoising_unfixed",
        "stale_claim.rank_val_zero",
        "stale_claim.artifact_rank_guard",
    }
)

#: 允许出现的警告 code（不阻断 CI 的漏链提示）
STALE_WARNING_CODES = frozenset({"stale_claim.missing_link"})


def _write_doc(root: Path, rel_path: str, body: str) -> Path:
    """在迷你仓库里写一篇当前文档，返回路径。"""
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# 标题\n\n" + body, encoding="utf-8")
    return path


def _run(tmp_path: Path, files: dict[str, str]) -> check_docs.Checker:
    """构造迷你文档树并只跑「文档-实现口径」检查。"""
    root = tmp_path / "repo"
    paths = [_write_doc(root, rel_path, body) for rel_path, body in files.items()]
    checker = check_docs.Checker(root=root)
    checker.check_stale_claims(paths)
    return checker


def _codes(bucket: list[dict]) -> list[str]:
    return [item["code"] for item in bucket]


# ---------------------------------------------------------------------------
# 1. 真实仓库门禁
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_repository_has_no_stale_claim_errors(repo_root):
    """真实仓库：文档体系整体零错误，新增口径校验零 error（BUG-054 回归门禁）。"""
    checker = check_docs.Checker()
    checker.run()

    assert checker.errors == []
    assert [item for item in checker.errors if item["code"] in STALE_ERROR_CODES] == []
    assert checker.stats["stale_claim_docs"] > 0
    unexpected_warnings = [
        item
        for item in checker.warnings
        if item["code"].startswith("stale_claim.") and item["code"] not in STALE_WARNING_CODES
    ]
    assert unexpected_warnings == []


# ---------------------------------------------------------------------------
# 2. 失效配置键：点号形态与 YAML 键形态
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_invalid_config_key_dotted_path_is_error(tmp_path):
    checker = _run(
        tmp_path,
        {"docs/guides/bad.md": "用 `training.callbacks` 配置 EMA 即可。\n"},
    )
    assert _codes(checker.errors) == ["stale_claim.invalid_config_key"]


@pytest.mark.unit
def test_invalid_config_key_yaml_blocks_are_errors(tmp_path):
    body = (
        "```yaml\n"
        "training:\n"
        "  callbacks:\n"
        "    type: ema\n"
        "```\n"
        "\n"
        "```yaml\n"
        "training:\n"
        "  gradient_clip_value: 1.0\n"
        "```\n"
    )
    checker = _run(tmp_path, {"docs/contracts/bad.md": body})
    assert _codes(checker.errors) == [
        "stale_claim.invalid_config_key",
        "stale_claim.invalid_config_key",
    ]


@pytest.mark.unit
def test_invalid_config_key_in_error_example_block_is_not_reported(tmp_path):
    body = "错误示例：\n" "\n" "```yaml\n" "training:\n" "  callbacks:\n" "    type: ema\n" "```\n"
    checker = _run(tmp_path, {"docs/guides/bad.md": body})
    assert checker.errors == []


# ---------------------------------------------------------------------------
# 3. 旧 DDP 卡数要求 / DINO 去噪「未修复」 / rank≠0 val_* 恒 0 / ema_last 守卫
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_old_ddp_card_requirement_is_error(tmp_path):
    checker = _run(
        tmp_path,
        {"docs/guides/bad.md": "DDP 训练必须 2 张以上 CUDA 卡。\n"},
    )
    assert _codes(checker.errors) == ["stale_claim.ddp_card_requirement"]


@pytest.mark.unit
def test_ddp_smoke_test_prerequisite_is_not_reported(tmp_path):
    """具体测试文件的 GPU 前置条件（test_ddp_smoke.py）不是「DDP 现状」声明。"""
    checker = _run(
        tmp_path,
        {
            "docs/architecture/bad.md": (
                "`tests/test_training/test_ddp_smoke.py` 需 2+ CUDA 卡，否则 skip。\n"
            )
        },
    )
    assert checker.errors == []


@pytest.mark.unit
def test_dino_denoising_unfixed_claim_is_error(tmp_path):
    checker = _run(
        tmp_path,
        {"docs/domain/bad.md": "DINO 去噪目标仍未修复。\n"},
    )
    assert _codes(checker.errors) == ["stale_claim.dino_denoising_unfixed"]


@pytest.mark.unit
def test_rank_nonzero_val_zero_unqualified_claim_is_error(tmp_path):
    checker = _run(
        tmp_path,
        {"docs/domain/bad.md": "DDP 下 rank≠0 的 `val_*` 恒为 0。\n"},
    )
    assert _codes(checker.errors) == ["stale_claim.rank_val_zero"]


@pytest.mark.unit
def test_ema_last_missing_rank0_guard_claim_is_error(tmp_path):
    """BUG-055 已 fixed：仍声称 ema_last 无 rank0 守卫是过时声明。"""
    checker = _run(
        tmp_path,
        {"docs/domain/bad.md": "`ema_last.pt` 仍无 rank0 守卫。\n"},
    )
    assert _codes(checker.errors) == ["stale_claim.artifact_rank_guard"]


@pytest.mark.unit
def test_ema_last_multi_rank_competing_write_claim_is_error(tmp_path):
    checker = _run(
        tmp_path,
        {"docs/domain/bad.md": "DDP 下 `ema_last.pt` 仍会多 rank 竞争写，内容可能损坏。\n"},
    )
    assert _codes(checker.errors) == ["stale_claim.artifact_rank_guard"]


@pytest.mark.unit
def test_ema_last_positive_rank0_guard_claim_is_not_reported(tmp_path):
    """正向声明「仅 rank0 写」现在为真（BUG-055 fixed@bd419ec），不再报错。"""
    checker = _run(
        tmp_path,
        {
            "docs/domain/good.md": (
                "`ema_last.pt` 仅 rank0 写盘（`BUG-055` fixed@bd419ec），"
                "原子写失败保留旧产物。\n"
            )
        },
    )
    assert checker.errors == []


# ---------------------------------------------------------------------------
# 4. 否定/历史语境白名单（不误报）
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_negative_or_historical_context_is_not_reported(tmp_path):
    body = (
        "- 旧文档写的 `training.callbacks` 是无效键，改为 `training.ema`（`BUG-054`）。\n"
        "- 旧文档「DDP 必须 2 张 CUDA 卡」的说法已作废（`BUG-054`）。\n"
        "- DINO 去噪目标/负样本/注意力隔离已修复（`BUG-005` fixed@52a621b）。\n"
        "- rank≠0 的**任务指标**（`val_accuracy`）恒为 0，`val_loss` 是全局按样本加权值。\n"
        "- `best.onnx` 仅 rank0 写（`BUG-010` 已修复）；`ema_last.pt` 仅 rank0 写盘并原子落盘（`BUG-055` fixed@bd419ec）。\n"
        "- 旧文档「`ema_last.pt` 无 rank0 守卫、DDP 多 rank 竞争写」的说法已过时（`BUG-055` fixed@bd419ec）。\n"
    )
    checker = _run(tmp_path, {"docs/guides/good.md": body})
    assert checker.errors == []
    assert checker.warnings == []


@pytest.mark.unit
def test_invalid_config_key_with_negation_context_is_not_reported(tmp_path):
    body = (
        "不要写 `training.gradient_clip_value`（旧键，无效），改用 `training.gradient_clip_val`。\n"
    )
    checker = _run(tmp_path, {"docs/guides/good.md": body})
    assert checker.errors == []


# ---------------------------------------------------------------------------
# 5. 合法警告语境缺 BUG/TD 链接 → 仅警告
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_missing_traceability_link_is_warning_only(tmp_path):
    checker = _run(
        tmp_path,
        {"docs/contracts/bad.md": "旧文档写的 `training.callbacks` 无效。\n"},
    )
    assert checker.errors == []
    assert _codes(checker.warnings) == ["stale_claim.missing_link"]


# ---------------------------------------------------------------------------
# 6. 扫描范围与排除目录
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_excluded_directories_are_not_scanned(tmp_path):
    body = "DDP 训练必须 2 张 CUDA 卡。\n"
    checker = _run(
        tmp_path,
        {
            "docs/archive/old.md": body,
            "docs/todo/bugs.md": body,
            "docs/decisions/0001-old.md": body,
            "CHANGELOG.md": body,
        },
    )
    assert checker.errors == []
    assert checker.stats["stale_claim_docs"] == 0


@pytest.mark.unit
def test_root_readme_and_agents_are_scanned(tmp_path):
    checker = _run(
        tmp_path,
        {
            "README.md": "DDP 训练必须 2 张 CUDA 卡。\n",
            "AGENTS.md": "用 `training.callbacks` 配置 EMA。\n",
        },
    )
    assert _codes(checker.errors) == [
        "stale_claim.ddp_card_requirement",
        "stale_claim.invalid_config_key",
    ]
