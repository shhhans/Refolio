"""``refolio autoresearch`` CLI: the single-command experiment gate.

Commands::

    refolio autoresearch init         --dataset-dir DIR --strategy NAME --ledger TSV
                                      [--prompt-usd-per-1m F] [--completion-usd-per-1m F]
    refolio autoresearch eval         --dataset-dir DIR --strategy NAME --ledger TSV
                                      [--base-ref SHA] [--repo-dir DIR] [--min-delta F]
                                      [--max-latency-ms F] [--max-cost-usd F]
                                      [--max-tokens N] [--max-requests N]
                                      [--prompt-usd-per-1m F] [--completion-usd-per-1m F]
    refolio autoresearch verify-holdout --dataset-dir DIR --strategy NAME --ledger TSV
                                      [--prompt-usd-per-1m F] [--completion-usd-per-1m F]

Scriptable exit codes: ``0`` = keep/pass, ``2`` = revert/fail (including
surface violations), ``1`` = error (bad config, holdout misuse, lock
failure, missing/corrupt ledger).
"""

from __future__ import annotations

import argparse

from refolio.autoresearch.loop import init_baseline, run_experiment, verify_holdout
from refolio.core.run_config import ModelPricing
from refolio.eval.report import BudgetConstraint


def _parse_pricing(args: argparse.Namespace) -> ModelPricing | None:
    prompt = getattr(args, "prompt_usd_per_1m", None)
    completion = getattr(args, "completion_usd_per_1m", None)
    if prompt is None and completion is None:
        return None
    return ModelPricing(prompt_usd_per_1m=prompt, completion_usd_per_1m=completion)


def _pricing_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--prompt-usd-per-1m",
        type=float,
        default=None,
        help="model unit price for prompt tokens (USD per 1M); without a full "
        "price table, token-consuming runs report est_cost_usd=None (fail-closed)",
    )
    parser.add_argument(
        "--completion-usd-per-1m",
        type=float,
        default=None,
        help="model unit price for completion tokens (USD per 1M)",
    )


def cmd_autoresearch_init(args: argparse.Namespace) -> int:
    outcome = init_baseline(
        args.dataset_dir,
        strategy=args.strategy,
        ledger_path=args.ledger,
        pricing=_parse_pricing(args),
        repo_dir=args.repo_dir,
    )
    for line in outcome.render():
        print(line)
    return outcome.exit_code


def cmd_autoresearch_eval(args: argparse.Namespace) -> int:
    budget = BudgetConstraint(
        max_mean_latency_ms=args.max_latency_ms,
        max_cost_usd=args.max_cost_usd,
        max_total_tokens=args.max_tokens,
        max_model_requests=args.max_requests,
        min_quality_gain=args.min_delta,
    )
    outcome = run_experiment(
        args.dataset_dir,
        strategy=args.strategy,
        ledger_path=args.ledger,
        budget=budget,
        base_ref=args.base_ref,
        repo_dir=args.repo_dir,
        pricing=_parse_pricing(args),
    )
    for line in outcome.render():
        print(line)
    return outcome.exit_code


def cmd_autoresearch_verify_holdout(args: argparse.Namespace) -> int:
    outcome = verify_holdout(
        args.dataset_dir,
        strategy=args.strategy,
        ledger_path=args.ledger,
        pricing=_parse_pricing(args),
        repo_dir=args.repo_dir,
    )
    for line in outcome.render():
        print(line)
    return outcome.exit_code


def register_autoresearch_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Attach the ``autoresearch`` command tree to the root parser."""
    parser = sub.add_parser(
        "autoresearch",
        help="Karpathy-style experiment loop over the frozen judge "
        "(see autoresearch/program.md)",
    )
    parser.set_defaults(_autoresearch_parser=parser)
    asub = parser.add_subparsers(dest="autoresearch_command")

    init_cmd = asub.add_parser(
        "init", help="run the baseline strategy and initialize the experiment ledger"
    )
    init_cmd.add_argument("--dataset-dir", required=True, help="dev/bootstrap dataset directory")
    init_cmd.add_argument("--strategy", required=True, help="baseline strategy name")
    init_cmd.add_argument("--ledger", required=True, help="results.tsv path (created here)")
    init_cmd.add_argument(
        "--repo-dir",
        default=None,
        help="experiment git repository for the commit column (default: cwd)",
    )
    _pricing_args(init_cmd)
    init_cmd.set_defaults(handler=cmd_autoresearch_init)

    eval_cmd = asub.add_parser(
        "eval", help="one gated experiment: guard -> judge -> keep/revert -> ledger"
    )
    eval_cmd.add_argument("--dataset-dir", required=True, help="dev/bootstrap dataset directory")
    eval_cmd.add_argument("--strategy", required=True, help="candidate strategy name")
    eval_cmd.add_argument("--ledger", required=True, help="results.tsv (must exist; init first)")
    eval_cmd.add_argument(
        "--base-ref",
        default=None,
        help="git ref (e.g. HEAD~1) to surface-guard against; violations reject "
        "the experiment before any evaluation",
    )
    eval_cmd.add_argument(
        "--repo-dir",
        default=None,
        help="experiment git repository for the guard/commit column (default: cwd)",
    )
    eval_cmd.add_argument(
        "--min-delta",
        type=float,
        default=0.001,
        help="minimum quality_score improvement over the best keep row (default: 0.001)",
    )
    eval_cmd.add_argument(
        "--max-latency-ms", type=float, default=None, help="mean latency budget (ms)"
    )
    eval_cmd.add_argument("--max-cost-usd", type=float, default=None, help="cost budget (USD)")
    eval_cmd.add_argument(
        "--max-tokens", type=int, default=None, help="total token budget"
    )
    eval_cmd.add_argument(
        "--max-requests", type=int, default=None, help="total model-request budget"
    )
    _pricing_args(eval_cmd)
    eval_cmd.set_defaults(handler=cmd_autoresearch_eval)

    holdout_cmd = asub.add_parser(
        "verify-holdout",
        help="read-only generalization check on a FROZEN holdout dataset",
    )
    holdout_cmd.add_argument("--dataset-dir", required=True, help="frozen holdout dataset")
    holdout_cmd.add_argument("--strategy", required=True, help="strategy name to verify")
    holdout_cmd.add_argument(
        "--ledger", required=True, help="holdout results.tsv (kept separate from the dev ledger)"
    )
    holdout_cmd.add_argument(
        "--repo-dir",
        default=None,
        help="experiment git repository for the commit column (default: cwd)",
    )
    _pricing_args(holdout_cmd)
    holdout_cmd.set_defaults(handler=cmd_autoresearch_verify_holdout)


__all__ = ["register_autoresearch_parser"]
