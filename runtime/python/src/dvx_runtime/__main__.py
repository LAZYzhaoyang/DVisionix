# -*- coding: utf-8 -*-
"""``python -m dvx_runtime describe|verify|predict`` 独立 CLI。

stdout 规则：成功时仅一个 UTF-8 JSON 文档 + 换行（``--output`` 指定时例外，stdout
为空）；失败时 stdout 为空，诊断只写 stderr。退出码：成功 0；语法错误/缺参数/
非法 ``--batch-size`` 为 2（argparse）；包/依赖/执行/校验/路由/文件操作失败为 1。
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import tempfile
from typing import Any

from ._deps import dependency_import_error
from ._errors import DVXRuntimeError
from ._schema import SCHEMA_VERSION, VERIFICATION_KIND, fail

COMMAND_DESCRIBE = "describe"
COMMAND_VERIFY = "verify"
COMMAND_PREDICT = "predict"


def _batch_size(value: str) -> int:
    try:
        parsed = int(value, 10)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be an integer in 1..4") from exc
    if isinstance(parsed, bool) or parsed < 1 or parsed > 4:
        raise argparse.ArgumentTypeError("must be an integer in 1..4")
    return parsed


def parse_args(argv: Any = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m dvx_runtime",
        description="DVisionix read-only model package v1 runtime (NumPy + OpenCV + onnxruntime CPU)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    describe = subparsers.add_parser(
        COMMAND_DESCRIBE, help="validate a package and print its manifest"
    )
    describe.add_argument("package", help="package directory")

    verify = subparsers.add_parser(COMMAND_VERIFY, help="run all golden verification cases")
    verify.add_argument("package", help="package directory")

    predict = subparsers.add_parser(
        COMMAND_PREDICT, help="predict images and print the result list"
    )
    predict.add_argument("package", help="package directory")
    predict.add_argument("images", nargs="+", help="one or more local image paths")
    predict.add_argument(
        "--batch-size", type=_batch_size, default=4, metavar="B", help="integer 1..4 (default 4)"
    )
    predict.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        metavar="NAME",
        help="per-image head names (multi-task only)",
    )
    predict.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help="write the JSON document atomically to a new file instead of stdout",
    )
    return parser.parse_args(argv)


def _json_document(payload: Any) -> str:
    """单行 UTF-8 JSON 文档（允许非 ASCII，拒绝 NaN/Infinity）。"""
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=False,
        )
        + "\n"
    )


def _write_stdout(text: str) -> None:
    data = text.encode("utf-8")
    try:
        buffer = getattr(sys.stdout, "buffer", None)
        if buffer is not None:
            buffer.write(data)
            buffer.flush()
        else:  # pragma: no cover - 测试替身/非标准 stdout
            sys.stdout.write(text)
            sys.stdout.flush()
    except OSError as exc:
        fail(
            "cannot write JSON to stdout",
            stage="output",
            field="stdout",
            expected="writable stdout stream",
            actual=f"{type(exc).__name__}: {exc}",
            hint="redirect stdout to a writable file or terminal",
        )


def _write_output_atomic(path_text: str, payload: bytes, *, package_root: str) -> None:
    """在已存在父目录内原子、不覆盖地发布新文件；失败不改原件、不留半份文件。"""
    if not isinstance(path_text, str) or not path_text:
        fail(
            "--output must be a non-empty path",
            stage="output",
            field="output",
            expected="new file path",
            actual=path_text,
        )
    try:
        output_abs = os.path.abspath(os.path.expanduser(path_text))
    except (OSError, RuntimeError, ValueError) as exc:
        fail(
            "--output path could not be resolved",
            stage="output",
            field="output",
            expected="valid local output file path",
            actual=f"{path_text}: {type(exc).__name__}: {exc}",
        )
    parent = os.path.dirname(output_abs)
    filename = os.path.basename(output_abs)
    if not filename:
        fail(
            "--output must name a file",
            stage="output",
            field="output",
            expected="file path",
            actual=path_text,
        )
    try:
        parent_stat = os.stat(parent)
    except FileNotFoundError:
        fail(
            "--output parent directory does not exist",
            stage="output",
            field="output",
            expected="existing parent directory",
            actual=parent,
            hint="create the parent directory first; runtime does not create package-external directories",
        )
    except OSError as exc:
        fail(
            "cannot inspect the --output parent directory",
            stage="output",
            field="output",
            expected="readable existing parent directory",
            actual=f"{parent}: {type(exc).__name__}: {exc}",
            hint="check path permissions; the target is never created or replaced",
        )
    if not stat.S_ISDIR(parent_stat.st_mode):
        fail(
            "--output parent path is not a directory",
            stage="output",
            field="output",
            expected="existing parent directory",
            actual=parent,
        )
    try:
        os.lstat(output_abs)
        target_exists = True
    except FileNotFoundError:
        target_exists = False
    except OSError as exc:
        fail(
            "cannot inspect the --output target",
            stage="output",
            field="output",
            expected="inspectable new output path",
            actual=f"{output_abs}: {type(exc).__name__}: {exc}",
            hint="check path permissions; the target is never created or replaced",
        )
    if target_exists:
        fail(
            "--output target already exists; refusing to overwrite",
            stage="output",
            field="output",
            expected="a new file path",
            actual=output_abs,
            hint="choose a new path; existing files are never replaced",
        )
    try:
        package_real = os.path.realpath(package_root)
        parent_real = os.path.realpath(parent)
    except (OSError, ValueError) as exc:
        fail(
            "cannot resolve the --output location against the package directory",
            stage="output",
            field="output",
            expected="resolvable package and output paths",
            actual=f"{type(exc).__name__}: {exc}",
        )
    try:
        inside_package = os.path.commonpath([package_real, parent_real]) == package_real
    except ValueError:  # pragma: no cover - 不同挂载/盘符
        inside_package = False
    if inside_package:
        fail(
            "refusing to write output inside the read-only package directory",
            stage="output",
            field="output",
            expected="output path outside the package",
            actual=output_abs,
        )

    try:
        tmp_fd, tmp_path = tempfile.mkstemp(prefix=".dvx_runtime_out.", suffix=".tmp", dir=parent)
    except OSError as exc:
        fail(
            "cannot create a temporary output file in the parent directory",
            stage="output",
            field="output",
            expected="writable parent directory",
            actual=f"{parent}: {type(exc).__name__}: {exc}",
            hint="the parent directory must be writable; target is not created and no partial file remains",
        )
    try:
        try:
            handle = os.fdopen(tmp_fd, "wb")
        except OSError as exc:
            try:
                os.close(tmp_fd)
            except OSError:  # pragma: no cover - 清理失败无法补救
                pass
            fail(
                "cannot open the temporary output file for writing",
                stage="output",
                field="output",
                expected="writable temporary file",
                actual=f"{type(exc).__name__}: {exc}",
                hint="check parent directory permissions and free space; target is unchanged",
            )
        try:
            with handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            fail(
                "cannot write the temporary output file",
                stage="output",
                field="output",
                expected="complete atomic write before publish",
                actual=f"{type(exc).__name__}: {exc}",
                hint="check free space and permissions; the target file is never created or replaced",
            )
        try:
            os.link(tmp_path, output_abs, follow_symlinks=False)
        except FileExistsError as exc:
            raise DVXRuntimeError(
                "--output target appeared concurrently; refusing to overwrite",
                stage="output",
                field="output",
                expected="a new file path",
                actual=output_abs,
                hint="choose a new path; only one concurrent publisher can succeed",
            ) from exc
        except OSError as exc:
            raise DVXRuntimeError(
                "cannot atomically publish a new output without overwrite on this filesystem",
                stage="output",
                field="output",
                expected="same-filesystem no-replace publish",
                actual=f"{type(exc).__name__}: {exc}",
                hint="choose an output path on a filesystem supporting atomic hard links; the target and original files are unchanged",
            ) from exc
        try:
            os.unlink(tmp_path)
        except OSError:  # pragma: no cover - 目标已发布，残留临时文件不影响结果
            pass
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass


def _load_session(package: str):
    from . import load

    return load(package)


def main(argv: Any = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == COMMAND_DESCRIBE:
            session = _load_session(args.package)
            try:
                payload = session.describe()
            finally:
                session.close()
            _write_stdout(_json_document(payload))
            return 0
        if args.command == COMMAND_VERIFY:
            session = _load_session(args.package)
            try:
                try:
                    from ._verify import verify_package
                except ImportError as exc:
                    raise dependency_import_error(exc, context="dvx_runtime.verify") from exc
                case_count = verify_package(session)
            finally:
                session.close()
            payload = {
                "kind": VERIFICATION_KIND,
                "schema_version": SCHEMA_VERSION,
                "passed": True,
                "case_count": case_count,
            }
            _write_stdout(_json_document(payload))
            return 0
        if args.command == COMMAND_PREDICT:
            session = _load_session(args.package)
            try:
                results = session.predict(args.images, tasks=args.tasks, batch_size=args.batch_size)
            finally:
                session.close()
            text = _json_document(results)
            if args.output is None:
                _write_stdout(text)
            else:
                _write_output_atomic(args.output, text.encode("utf-8"), package_root=args.package)
            return 0
        raise DVXRuntimeError(  # pragma: no cover - argparse 保证子命令合法
            "unknown command",
            stage="cli",
            field="command",
            expected=[COMMAND_DESCRIBE, COMMAND_VERIFY, COMMAND_PREDICT],
            actual=args.command,
        )
    except DVXRuntimeError as exc:
        print(f"dvx_runtime: {exc}", file=sys.stderr)
        return 1
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - CLI 边界：意外失败也只走 stderr + 退出 1
        print(f"dvx_runtime: internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
