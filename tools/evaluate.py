# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 独立全量复评 CLI（转发共享 evaluate_from_config；默认安全权重读取）。
"""DVisionix 独立全量复评 CLI（S1-T）。

用法::

    python tools/evaluate.py --config <cfg.yaml> --checkpoint <best.pt> \
        [--plugin MODULE_OR_FILE ...] [--split val] [--trusted] [--output report.json]

- 与 ``dvisionix.assembly.evaluate_from_config`` 同一共享后端；
- 默认 ``torch.load(weights_only=True)`` 安全读取模型权重，完整 Trainer
  checkpoint 必须显式 ``--trusted``；
- 扩展任务只构建所请求评价分区的 loader，使用 Evaluator 的
  reset/update/finalize 全量生命周期（末批覆盖、报告分母）；
- ``--plugin`` 是唯一插件授权入口（可重复）；配置/checkpoint 不触发导入；
- stdout 输出 JSON 报告（metrics/sample_count/sample_ids/coverage/protocol/metadata），
  可选 ``--output`` 落盘同一份 JSON。
"""

import argparse
import json
import os
import sys
from typing import Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dvisionix.assembly import evaluate_from_config  # noqa: E402
from dvisionix.errors import DVisionixError  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="独立全量复评（默认安全权重；扩展需显式 --plugin）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="纯 state_dict 或完整 Trainer checkpoint（后者需 --trusted）",
    )
    parser.add_argument(
        "--split",
        default="val",
        help="评价分区（扩展数据集自定义 split；内置默认 val，DVX 可用其声明分区）",
    )
    parser.add_argument(
        "--trusted",
        action="store_true",
        help="allow loading a full Trainer checkpoint (torch.load weights_only=False)",
    )
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="MODULE_OR_FILE",
        help="explicitly authorize an extension plugin (repeatable)",
    )
    parser.add_argument("--output", default=None, help="optional JSON report destination")
    parser.add_argument("--work-dir", default=None, help="optional evaluation work dir")
    parser.add_argument(
        "--cfg-options",
        nargs="*",
        default=[],
        help="override config, e.g. data.root=/path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = evaluate_from_config(
            args.config,
            args.checkpoint,
            plugins=args.plugin,
            cfg_options=args.cfg_options,
            split=args.split,
            trusted=args.trusted,
            work_dir=args.work_dir,
            config_path=args.config,
        )
        payload = report.to_dict()
    except (DVisionixError, OSError) as exc:
        print(f"[evaluate] 失败：{exc}", file=sys.stderr)
        return 1
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        parent = os.path.dirname(os.path.abspath(args.output))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
