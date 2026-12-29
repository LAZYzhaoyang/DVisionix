# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 数据集转换 CLI（reference/copy；输出独立位置、只读源、排他报告）。
"""DVX v2 ``convert_dataset`` CLI（ADR-0018 / C-DATA-15）。

只接受 ``version: 2`` 规格；把源数据（folder/csv/jsonl/yolo/labelme）转换到独立输出
目录，支持 ``reference``（仅索引/引用源媒体）与 ``copy``（复制媒体）。源树只读：
拒绝输出等于/位于源 root、拒绝覆盖非空输出、拒绝 symlink 逃逸；报告文件排他新建
（已有目标一律拒绝）。输出规格使用生成的唯一 v2 切分清单（manifest），直接/引用/复制
三路逻辑指纹一致。
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dvisionix.data.spec import convert_v2_dataset  # noqa: E402
from dvisionix.errors import DVisionixError  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="转换 DVX v2 数据集（reference/copy；源只读、输出独立）。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--spec", required=True, help="version: 2 dvx_dataset.yaml 路径")
    parser.add_argument("--out", required=True, help="新的独立输出目录（不得位于源 root 内）")
    parser.add_argument(
        "--mode",
        required=True,
        choices=("reference", "copy"),
        help="reference=仅索引引用源媒体；copy=复制媒体到输出 data/",
    )
    parser.add_argument("--report", default=None, help="可选 JSON 报告路径（排他新建，不得已存在）")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = convert_v2_dataset(
            args.spec,
            args.out,
            mode=args.mode,
            report_path=args.report,
        )
    except (DVisionixError, OSError) as exc:
        print(f"[convert_dataset] 失败：{exc}", file=sys.stderr)
        return 1
    print(f"[convert_dataset] mode={result.mode} out={result.out_dir}")
    print(f"[convert_dataset] spec={result.spec_path}")
    if result.report_path is not None:
        print(f"[convert_dataset] report={result.report_path}")
    print(f"[convert_dataset] source={result.fingerprints.source}")
    print(f"[convert_dataset] splits={result.fingerprints.splits}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
