"""``refolio eval`` CLI: archive import and evaluation runs.

Commands::

    refolio eval import-archive --archive-dir DIR --out-dir DIR
                                [--split bootstrap] [--clean-source PATH]...
    refolio eval run --dataset-dir DIR [--strategy noop]
                     [--strategy-param key=value]... [--output report.json]

Exit codes: 0 success, 1 runtime error, 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from refolio.eval.dataset import load_dataset
from refolio.eval.errors import EvalRunError
from refolio.eval.import_archive import import_archive
from refolio.eval.report import EvalReport
from refolio.eval.runner import resolve_strategy, run_evaluation


def cmd_eval_import_archive(args: argparse.Namespace) -> int:
    summary = import_archive(
        args.archive_dir,
        args.out_dir,
        split=args.split,
        clean_sources=args.clean_source,
    )
    print(summary.render())
    return 0


def _print_report(report: EvalReport) -> None:
    for line in report.summary_lines():
        print(line)
    print()
    header = (
        f"{'case':<10} {'gate':<5} {'quality':>8} {'body/f':>8} {'order':>8} "
        f"{'struct':>8} {'table':>8} {'clean':>8} {'ms':>7} {'req':>4}"
    )
    print(header)
    print("-" * len(header))
    for page in report.per_page:
        gate = "PASS" if page.hard_gate_passed else "FAIL"
        print(
            f"{page.case_id:<10} {gate:<5} {page.quality_score:>8.4f} "
            f"{_fmt(page.body_furniture_f1):>8} {_fmt(page.reading_order_score):>8} "
            f"{_fmt(page.block_structure_score):>8} {_fmt(page.table_structure_score):>8} "
            f"{_fmt(page.clean_page_no_harm):>8} {page.latency_ms:>7.1f} "
            f"{page.model_requests:>4}"
        )
    print()
    if any(not p.hard_gate_passed for p in report.per_page):
        print("hard-gate failures:")
        for page in report.per_page:
            for failure in page.hard_gate_failures:
                print(f"  [{page.case_id}] {failure}")
        print()


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _parse_strategy_param(raw: str) -> tuple[str, Any]:
    """Parse one ``key=value`` strategy param; JSON values keep their type."""
    key, sep, value = raw.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"strategy param {raw!r} must be key=value")
    try:
        return key.strip(), json.loads(value)
    except json.JSONDecodeError:
        return key.strip(), value


def cmd_eval_run(args: argparse.Namespace) -> int:
    try:
        resolve_strategy(args.strategy)
    except EvalRunError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        strategy_params = dict(
            _parse_strategy_param(raw) for raw in getattr(args, "strategy_param", [])
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    dataset = load_dataset(args.dataset_dir)
    report, trace = run_evaluation(
        dataset, strategy_name=args.strategy, strategy_params=strategy_params
    )
    if args.verbose:
        for event in trace.events:
            print(f"trace: {event}")
    _print_report(report)
    if args.output:
        payload = json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
        print(f"wrote {args.output}")
    return 0


def register_eval_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Attach the ``eval`` command tree to the root parser."""
    eval_parser = sub.add_parser("eval", help="evaluation harness (judge layer)")
    eval_parser.set_defaults(_eval_parser=eval_parser)
    eval_sub = eval_parser.add_subparsers(dest="eval_command")

    import_cmd = eval_sub.add_parser(
        "import-archive", help="import a staged-verification archive as an eval dataset"
    )
    import_cmd.add_argument("--archive-dir", required=True, help="staged-verification archive root")
    import_cmd.add_argument(
        "--out-dir", required=True, help="output dataset directory (keep outside Git)"
    )
    import_cmd.add_argument(
        "--split",
        choices=("bootstrap", "dev", "holdout"),
        default="bootstrap",
        help="manifest split tag (default: bootstrap)",
    )
    import_cmd.add_argument(
        "--clean-source",
        action="append",
        default=[],
        metavar="PATH",
        help="import a clean page source document (repeatable); its gold PageIR "
        "is encoded from the source itself (is_clean_page=true)",
    )
    import_cmd.set_defaults(handler=cmd_eval_import_archive)

    run_cmd = eval_sub.add_parser("run", help="run a strategy over a dataset and judge every page")
    run_cmd.add_argument("--dataset-dir", required=True, help="evaluation dataset directory")
    run_cmd.add_argument(
        "--strategy",
        default="noop",
        help="registered repair strategy (default: noop; slice #3 adds "
        "rule_baseline, llm_baseline, hybrid_baseline)",
    )
    run_cmd.add_argument(
        "--strategy-param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="strategy parameter override, repeatable (JSON values keep their "
        "type, e.g. timeout_s=120 or use_vision=false)",
    )
    run_cmd.add_argument("--output", help="write the full JSON evaluation report here")
    run_cmd.add_argument(
        "--verbose",
        action="store_true",
        help="print the execution trace (source/strategy/freeze/gold ordering)",
    )
    run_cmd.set_defaults(handler=cmd_eval_run)
