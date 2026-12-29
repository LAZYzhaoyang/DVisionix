# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R 精确检索共享 Pipeline CLI（extract / compare / index / query）。
"""S1-R retrieval CLI: extract | compare | index | query.

All four subcommands call the same public Python pipeline
(``dvisionix.retrieval``).  Artifacts/indexes are versioned local JSON; the
index/query commands never import plugins or load model weights from artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dvisionix.errors import ConfigError, DVisionixError  # noqa: E402
from dvisionix.retrieval import (  # noqa: E402
    build_index,
    compare_embeddings,
    extract_embeddings,
    query_index,
)


def _artifact_records(artifact: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(artifact, dict) or artifact.get("kind") != "retrieval_embeddings":
        raise ConfigError("需要 kind=retrieval_embeddings 的向量产物")
    records = artifact.get("records")
    if not isinstance(records, list):
        raise ConfigError("向量产物 records 必须是列表")
    by_id = {str(item.get("sample_id")): item for item in records if isinstance(item, dict)}
    if len(by_id) != len(records):
        raise ConfigError("向量产物 sample_id 缺失或重复")
    return by_id


def _load_artifact(path: str) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"向量产物不存在: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"无法读取向量产物: {path}（{exc}）") from exc
    return data


def _write_or_print(payload: Any, output: str | None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    if output:
        parent = os.path.dirname(os.path.abspath(output))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="S1-R exact retrieval pipeline (extract / compare / index / query)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract", help="extract embeddings to versioned JSON")
    extract.add_argument("--config", required=True, help="retrieval config YAML")
    extract.add_argument("--checkpoint", default=None, help="model state_dict / Trainer checkpoint")
    extract.add_argument("--split", default=None, help="v2 split to extract (e.g. test)")
    extract.add_argument("--input", nargs="+", default=None, help="image files/directories")
    extract.add_argument("--output", default=None, help="output embeddings JSON (default stdout)")
    extract.add_argument("--batch-size", type=int, default=32)
    extract.add_argument("--device", default="cpu")
    extract.add_argument("--trusted", action="store_true", help="allow full Trainer checkpoint")
    extract.add_argument("--cfg-options", nargs="*", default=[])

    compare = sub.add_parser("compare", help="cosine similarity and caller threshold match")
    compare.add_argument("--config", default=None)
    compare.add_argument("--checkpoint", default=None)
    compare.add_argument(
        "--embeddings", default=None, help="embedding artifact for ID-based compare"
    )
    compare.add_argument("--left", required=True, help="left sample ID (artifact) or image path")
    compare.add_argument("--right", required=True, help="right sample ID (artifact) or image path")
    compare.add_argument("--threshold", type=float, default=None)
    compare.add_argument("--batch-size", type=int, default=32)
    compare.add_argument("--device", default="cpu")
    compare.add_argument("--trusted", action="store_true")
    compare.add_argument("--cfg-options", nargs="*", default=[])
    compare.add_argument("--output", default=None)

    index = sub.add_parser("index", help="build exact ordered index from embeddings")
    index.add_argument("--embeddings", required=True, help="embedding artifact JSON")
    index.add_argument("--output", default=None, help="index JSON (default stdout)")

    query = sub.add_parser("query", help="exact cosine Top-K query")
    query.add_argument("--index", required=True, help="index JSON")
    query.add_argument("--image", default=None, help="query image (requires --config)")
    query.add_argument("--embeddings", default=None, help="query embedding artifact")
    query.add_argument("--id", dest="record_id", default=None, help="sample ID in --embeddings")
    query.add_argument("--vector", default=None, help="JSON vector query")
    query.add_argument("--config", default=None)
    query.add_argument("--checkpoint", default=None)
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--threshold", type=float, default=None)
    query.add_argument("--device", default="cpu")
    query.add_argument("--trusted", action="store_true")
    query.add_argument("--cfg-options", nargs="*", default=[])
    query.add_argument("--output", default=None)
    return parser


def _run_extract(args: argparse.Namespace) -> Any:
    return extract_embeddings(
        args.config,
        checkpoint=args.checkpoint,
        split=args.split,
        images=args.input,
        batch_size=args.batch_size,
        device=args.device,
        trusted=args.trusted,
        cfg_options=args.cfg_options,
    )


def _run_compare(args: argparse.Namespace) -> Any:
    if args.embeddings:
        artifact = _load_artifact(args.embeddings)
        records = _artifact_records(artifact)
        if args.left not in records or args.right not in records:
            raise ConfigError(
                f"向量产物中找不到样本: {args.left!r}/{args.right!r}",
                hint="检查 --left/--right 是否为产物 records 的 sample_id",
            )
        left = records[args.left]
        right = records[args.right]
        result = compare_embeddings(
            left,
            right,
            threshold=args.threshold,
            left_provenance=artifact.get("provenance"),
            right_provenance=artifact.get("provenance"),
        )
        result.update({"left_id": args.left, "right_id": args.right})
        return result
    if not args.config:
        raise ConfigError("compare 的图片模式需要 --config（ID 模式请用 --embeddings）")
    extracted = extract_embeddings(
        args.config,
        checkpoint=args.checkpoint,
        images=[args.left, args.right],
        sample_ids=[os.path.basename(args.left), os.path.basename(args.right)],
        batch_size=args.batch_size,
        device=args.device,
        trusted=args.trusted,
        cfg_options=args.cfg_options,
    )
    records = extracted["records"]
    result = compare_embeddings(
        records[0],
        records[1],
        threshold=args.threshold,
        left_provenance=extracted["provenance"],
        right_provenance=extracted["provenance"],
    )
    result.update({"left_id": records[0]["sample_id"], "right_id": records[1]["sample_id"]})
    return result


def _run_index(args: argparse.Namespace) -> Any:
    return build_index(args.embeddings, output=args.output)


def _run_query(args: argparse.Namespace) -> Any:
    sources = [
        bool(args.image),
        bool(args.embeddings),
        args.vector is not None,
    ]
    if sum(1 for item in sources if item) != 1:
        raise ConfigError("query 必须且只能提供 --image / --embeddings(--id) / --vector 之一")
    if args.vector is not None:
        try:
            vector = json.loads(args.vector)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"--vector 不是合法 JSON: {exc.msg}") from exc
        return query_index(
            args.index,
            vector,
            top_k=args.top_k,
            threshold=args.threshold,
        )
    if args.embeddings:
        artifact = _load_artifact(args.embeddings)
        return query_index(
            args.index,
            artifact,
            record_id=args.record_id,
            top_k=args.top_k,
            threshold=args.threshold,
        )
    if not args.config:
        raise ConfigError("query --image 需要 --config")
    extracted = extract_embeddings(
        args.config,
        checkpoint=args.checkpoint,
        images=[args.image],
        batch_size=1,
        device=args.device,
        trusted=args.trusted,
        cfg_options=args.cfg_options,
    )
    return query_index(
        args.index,
        extracted,
        record_id=extracted["records"][0]["sample_id"],
        top_k=args.top_k,
        threshold=args.threshold,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "extract":
            payload = _run_extract(args)
        elif args.command == "compare":
            payload = _run_compare(args)
        elif args.command == "index":
            payload = _run_index(args)
        elif args.command == "query":
            payload = _run_query(args)
        else:  # pragma: no cover - argparse enforces choices
            raise ConfigError(f"未知子命令: {args.command!r}")
        _write_or_print(payload, getattr(args, "output", None))
        return 0
    except (DVisionixError, OSError, ValueError) as exc:
        print(f"[retrieval] 失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
