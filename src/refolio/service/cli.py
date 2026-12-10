"""Refolio CLI: version, inspect, apply, eval, serve.

- ``refolio version``                 print the package version
- ``refolio inspect <docling.json>``  decode the PageIR and print a block summary
- ``refolio apply <docling.json> <patches.json> [-o out.json]``
                                      apply a patch batch atomically
- ``refolio eval import-archive ...`` clean a staged-verification archive into
                                      a standard eval dataset
- ``refolio eval run ...``            run a strategy over a dataset and judge it
- ``refolio serve ...``               start the docling-serve compatible HTTP service

Exit codes: 0 success, 1 runtime error, 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from refolio.core.docling_codec import decode_page
from refolio.core.errors import RefolioError
from refolio.core.patches import Patch
from refolio.core.transaction import apply_patches
from refolio.service.cli_autoresearch import register_autoresearch_parser
from refolio.service.cli_eval import register_eval_parser
from refolio.service.cli_serve import cmd_serve, register_serve_parser
from refolio.version import __version__


def _load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def cmd_version(_: argparse.Namespace) -> int:
    print(f"refolio {__version__}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    doc = _load_json(args.path)
    page_ir = decode_page(doc)
    print(f"page_no: {page_ir.page_no}")
    print(f"blocks: {len(page_ir.blocks)}")
    for block in page_ir.blocks:
        order = str(block.order) if block.order is not None else "-"
        location = f"furn#{block.furniture_order}" if block.is_furniture else f"order={order}"
        text = _block_text(block)
        caption = f" caption_of={block.caption_of}" if block.caption_of else ""
        prov = f" prov={len(block.provenance)}" if block.provenance else ""
        print(f"  [{block.id}] {block.kind:<9} {location:<12}{caption}{prov} {text}")
    return 0


def _block_text(block: Any) -> str:
    payload = block.payload
    text = getattr(payload, "text", "")
    if payload.kind == "list":
        items = payload.items
        text = f"{len(items)} items"
    elif payload.kind == "table":
        text = f"{payload.rows}x{payload.cols} grid"
    elif payload.kind == "image":
        text = payload.image_uri or "(no image)"
    return str(text).replace("\n", " ")[:60]


def cmd_apply(args: argparse.Namespace) -> int:
    doc = _load_json(args.path)
    patch_payloads = _load_json(args.patches)
    if not isinstance(patch_payloads, list):
        print("patches file must contain a JSON list", file=sys.stderr)
        return 2
    patches = [Patch.model_validate(item) for item in patch_payloads]
    result = apply_patches(doc, patches, mode=args.mode)
    if not result.accepted or result.output_doc is None:
        print("batch rejected:", file=sys.stderr)
        for conflict in result.conflicts:
            print(f"  [{conflict.patch_id}] {conflict.kind}: {conflict.message}", file=sys.stderr)
        return 1
    if args.output:
        Path(args.output).write_text(
            json.dumps(result.output_doc, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"wrote {args.output}")
    print(
        f"accepted: {len(result.applied_patches)} applied, "
        f"{len(result.rejected_patches)} rejected, "
        f"invariants={'pass' if result.invariant_report.passed else 'FAIL'}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="refolio",
        description="Document parse repair agent (slice #1 core skeleton).",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("version", help="print the version and exit")

    inspect = sub.add_parser("inspect", help="decode a DoclingDocument into PageIR and summarize")
    inspect.add_argument("path", help="path to a single-page DoclingDocument JSON file")

    apply_cmd = sub.add_parser("apply", help="apply a patch batch atomically")
    apply_cmd.add_argument("path", help="path to a single-page DoclingDocument JSON file")
    apply_cmd.add_argument("patches", help="path to a JSON list of patches")
    apply_cmd.add_argument("-o", "--output", help="write the repaired document here")
    apply_cmd.add_argument(
        "--mode",
        choices=("all-or-nothing", "best-effort"),
        default="all-or-nothing",
        help="batch application mode (default: all-or-nothing)",
    )

    register_eval_parser(sub)
    register_autoresearch_parser(sub)
    register_serve_parser(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    handler: Callable[[argparse.Namespace], int]
    if args.command == "eval":
        if getattr(args, "eval_command", None) is None:
            eval_parser = getattr(args, "_eval_parser", None)
            if eval_parser is not None:
                eval_parser.print_help(sys.stderr)
            return 2
        handler = args.handler
    elif args.command == "autoresearch":
        if getattr(args, "autoresearch_command", None) is None:
            ar_parser = getattr(args, "_autoresearch_parser", None)
            if ar_parser is not None:
                ar_parser.print_help(sys.stderr)
            return 2
        handler = args.handler
    else:
        handlers = {
            "version": cmd_version,
            "inspect": cmd_inspect,
            "apply": cmd_apply,
            "serve": cmd_serve,
        }
        handler = handlers[args.command]
    try:
        return handler(args)
    except RefolioError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
