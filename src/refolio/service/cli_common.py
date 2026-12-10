"""Shared CLI option helpers (single source of truth for pricing flags).

``refolio eval run`` and every ``refolio autoresearch`` command accept the
same model unit-price flags; they parse through THIS module so the flag
definitions, help text and fail-closed semantics can never drift apart.
"""

from __future__ import annotations

import argparse

from refolio.core.run_config import ModelPricing


def add_pricing_args(parser: argparse.ArgumentParser) -> None:
    """Attach the shared model unit-price flags (USD per 1M tokens)."""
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


def parse_pricing(args: argparse.Namespace) -> ModelPricing | None:
    """Build the optional :class:`ModelPricing` from the shared flags.

    A partially-specified table is accepted as-is: reports then carry
    ``pricing_configured=False`` / ``est_cost_usd=None`` for real token
    consumption (fail-closed) instead of a misleading 0.0.
    """
    prompt = getattr(args, "prompt_usd_per_1m", None)
    completion = getattr(args, "completion_usd_per_1m", None)
    if prompt is None and completion is None:
        return None
    return ModelPricing(prompt_usd_per_1m=prompt, completion_usd_per_1m=completion)


__all__ = ["add_pricing_args", "parse_pricing"]
