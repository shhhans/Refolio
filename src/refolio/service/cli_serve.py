"""``refolio serve``: run the docling-serve compatible HTTP service.

Settings resolve in the order CLI flag > environment variable > default:

- ``--host``                     ``REFOLIO_HOST``      default ``127.0.0.1``
- ``--port``                     ``REFOLIO_PORT``      default ``5001``
- ``--backend upstream|local``   ``REFOLIO_BACKEND``   default ``upstream``
- ``--upstream-url``             ``REFOLIO_UPSTREAM_URL``  (required when
                                 the backend is ``upstream``)
- ``--strategy``                 ``REFOLIO_STRATEGY``  default ``rule_baseline``
- ``--workers``                  ``REFOLIO_WORKERS``   default ``2``
- ``--fallback-on-repair-error`` ``REFOLIO_FALLBACK_ON_REPAIR_ERROR``  default off

Usage errors (missing upstream URL, invalid values) print one clear message
per problem and exit with code 2; runtime errors exit with code 1.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass

import uvicorn

from refolio.core.run_config import RunConfig, StrategySpec
from refolio.service.backends import (
    LocalDoclingBackend,
    UpstreamDoclingServeBackend,
    sanitize_error_text,
)
from refolio.service.http_api import create_app
from refolio.strategy.registry import available_strategy_names, create_strategy

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5001
DEFAULT_BACKEND = "upstream"
DEFAULT_STRATEGY = "rule_baseline"
DEFAULT_WORKERS = 2

BACKEND_CHOICES = ("upstream", "local")

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off", ""}


class ServeUsageError(Exception):
    """Invalid ``refolio serve`` settings (usage error, exit code 2)."""


@dataclass(frozen=True)
class ServeSettings:
    """Fully resolved, validated serve configuration."""

    host: str
    port: int
    backend: str
    upstream_url: str | None
    strategy: str
    workers: int
    fallback_on_repair_error: bool


def register_serve_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Attach the ``serve`` command to the root parser."""
    serve = sub.add_parser(
        "serve",
        help="start the docling-serve compatible HTTP service (uvicorn)",
    )
    serve.add_argument("--host", default=None, help="bind address (env: REFOLIO_HOST)")
    serve.add_argument("--port", type=int, default=None, help="bind port (env: REFOLIO_PORT)")
    serve.add_argument(
        "--backend",
        choices=BACKEND_CHOICES,
        default=None,
        help="parse backend: proxy to docling-serve or run docling in-process "
        "(env: REFOLIO_BACKEND)",
    )
    serve.add_argument(
        "--upstream-url",
        default=None,
        help="base URL of the upstream docling-serve service (env: REFOLIO_UPSTREAM_URL)",
    )
    serve.add_argument(
        "--strategy",
        default=None,
        help=f"repair strategy name; one of {', '.join(available_strategy_names())} "
        "(env: REFOLIO_STRATEGY)",
    )
    serve.add_argument(
        "--workers",
        type=int,
        default=None,
        help="conversion thread pool size (env: REFOLIO_WORKERS)",
    )
    serve.add_argument(
        "--fallback-on-repair-error",
        action="store_true",
        default=None,
        help="return the source document when repair fails instead of failing the task "
        "(env: REFOLIO_FALLBACK_ON_REPAIR_ERROR)",
    )
    serve.set_defaults(_serve_parser=serve)


def _resolve_int(
    cli_value: int | None,
    env_name: str,
    env: Mapping[str, str],
    default: int,
    *,
    minimum: int,
    maximum: int | None,
    errors: list[str],
) -> int:
    if cli_value is not None:
        value = cli_value
    else:
        raw = env.get(env_name, "")
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            errors.append(f"invalid {env_name}={raw!r}: must be an integer")
            return default
    if value < minimum or (maximum is not None and value > maximum):
        bound = f">= {minimum}" if maximum is None else f"in [{minimum}, {maximum}]"
        errors.append(f"invalid {env_name}={value}: must be {bound}")
        return default
    return value


def _resolve_flag(env: Mapping[str, str], errors: list[str]) -> bool:
    raw = env.get("REFOLIO_FALLBACK_ON_REPAIR_ERROR")
    if raw is None:
        return False
    normalized = raw.strip().lower()
    if normalized in _TRUTHY:
        return True
    if normalized in _FALSY:
        return False
    errors.append(
        f"invalid REFOLIO_FALLBACK_ON_REPAIR_ERROR={raw!r}: use 1/true/yes/on or 0/false/no/off"
    )
    return False


def resolve_serve_settings(
    args: argparse.Namespace, environ: Mapping[str, str] | None = None
) -> ServeSettings:
    """Resolve CLI > environment > default and validate everything up front."""
    env = os.environ if environ is None else environ
    errors: list[str] = []

    def resolve_str(cli_value: str | None, env_name: str, default: str) -> str:
        if cli_value is not None:
            return cli_value
        raw = env.get(env_name, "")
        return raw if raw else default

    host = resolve_str(args.host, "REFOLIO_HOST", DEFAULT_HOST)
    port = _resolve_int(
        args.port, "REFOLIO_PORT", env, DEFAULT_PORT, minimum=1, maximum=65535, errors=errors
    )
    workers = _resolve_int(
        args.workers,
        "REFOLIO_WORKERS",
        env,
        DEFAULT_WORKERS,
        minimum=1,
        maximum=None,
        errors=errors,
    )

    backend = resolve_str(args.backend, "REFOLIO_BACKEND", DEFAULT_BACKEND).strip().lower()
    if backend not in BACKEND_CHOICES:
        errors.append(
            f"invalid REFOLIO_BACKEND={backend!r}: must be one of {', '.join(BACKEND_CHOICES)}"
        )

    upstream_url = resolve_str(args.upstream_url, "REFOLIO_UPSTREAM_URL", "") or None

    strategy = resolve_str(args.strategy, "REFOLIO_STRATEGY", DEFAULT_STRATEGY)
    if strategy not in available_strategy_names():
        errors.append(
            f"unknown strategy {strategy!r}; available strategies: {available_strategy_names()}"
        )

    fallback_on_repair_error = bool(args.fallback_on_repair_error) or _resolve_flag(env, errors)

    if backend == "upstream" and not upstream_url:
        errors.append(
            "--upstream-url is required when the backend is 'upstream' "
            "(or set the REFOLIO_UPSTREAM_URL environment variable)"
        )

    if errors:
        raise ServeUsageError("; ".join(errors))
    return ServeSettings(
        host=host,
        port=port,
        backend=backend,
        upstream_url=upstream_url,
        strategy=strategy,
        workers=workers,
        fallback_on_repair_error=fallback_on_repair_error,
    )


def cmd_serve(args: argparse.Namespace) -> int:
    """Build the app from resolved settings and run it under uvicorn."""
    try:
        settings = resolve_serve_settings(args)
    except ServeUsageError as exc:
        print(f"serve: {exc}", file=sys.stderr)
        return 2

    if settings.backend == "upstream":
        assert settings.upstream_url is not None  # guaranteed by resolve_serve_settings
        parse_backend: UpstreamDoclingServeBackend | LocalDoclingBackend = (
            UpstreamDoclingServeBackend(settings.upstream_url)
        )
        backend_label = f"upstream {sanitize_error_text(settings.upstream_url)}"
    else:
        parse_backend = LocalDoclingBackend()
        backend_label = "local (in-process docling)"

    strategy = create_strategy(settings.strategy)
    config = RunConfig(strategy=StrategySpec(name=strategy.name))
    app = create_app(
        parse_backend=parse_backend,
        strategy=strategy,
        config=config,
        max_workers=settings.workers,
        fallback_to_source_on_repair_error=settings.fallback_on_repair_error,
    )
    print(
        f"refolio serve listening on http://{settings.host}:{settings.port} "
        f"(backend: {backend_label}, strategy: {settings.strategy}, "
        f"workers: {settings.workers}, "
        f"fallback_on_repair_error: {settings.fallback_on_repair_error})"
    )
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
    return 0
