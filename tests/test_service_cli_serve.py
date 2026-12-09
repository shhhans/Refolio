"""``refolio serve`` tests: settings resolution (CLI > env > default) + command.

``resolve_serve_settings`` is pure (an ``environ`` mapping can be injected);
``cmd_serve`` is tested with ``uvicorn.run`` patched out — no server is ever
started in tests.
"""

from __future__ import annotations

import argparse
from typing import Any

import pytest

from refolio.service.cli import build_parser
from refolio.service.cli_serve import (
    ServeSettings,
    ServeUsageError,
    cmd_serve,
    resolve_serve_settings,
)


def _args(**kwargs: Any) -> argparse.Namespace:
    """A namespace with every serve flag unset unless overridden."""
    defaults: dict[str, Any] = {
        "host": None,
        "port": None,
        "backend": None,
        "upstream_url": None,
        "strategy": None,
        "workers": None,
        "fallback_on_repair_error": None,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


UPSTREAM_ENV = {
    "REFOLIO_UPSTREAM_URL": "http://127.0.0.1:5017",
    "REFOLIO_HOST": "",
    "REFOLIO_PORT": "",
    "REFOLIO_BACKEND": "",
    "REFOLIO_STRATEGY": "",
    "REFOLIO_WORKERS": "",
    "REFOLIO_FALLBACK_ON_REPAIR_ERROR": "",
}


def _clear_serve_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make cmd_serve tests independent of the machine's environment."""
    for name in (
        "REFOLIO_HOST",
        "REFOLIO_PORT",
        "REFOLIO_BACKEND",
        "REFOLIO_UPSTREAM_URL",
        "REFOLIO_STRATEGY",
        "REFOLIO_WORKERS",
        "REFOLIO_FALLBACK_ON_REPAIR_ERROR",
    ):
        monkeypatch.delenv(name, raising=False)


# ----------------------------------------------------------------------
# defaults
# ----------------------------------------------------------------------
def test_defaults_require_upstream_url() -> None:
    with pytest.raises(ServeUsageError, match="REFOLIO_UPSTREAM_URL"):
        resolve_serve_settings(_args(), environ={})


def test_defaults_with_upstream_url() -> None:
    settings = resolve_serve_settings(_args(), environ=UPSTREAM_ENV)
    assert settings == ServeSettings(
        host="127.0.0.1",
        port=5001,
        backend="upstream",
        upstream_url="http://127.0.0.1:5017",
        strategy="rule_baseline",
        workers=2,
        fallback_on_repair_error=False,
    )


# ----------------------------------------------------------------------
# environment variables
# ----------------------------------------------------------------------
def test_env_vars_drive_settings() -> None:
    env = {
        "REFOLIO_HOST": "0.0.0.0",
        "REFOLIO_PORT": "6002",
        "REFOLIO_BACKEND": "local",
        "REFOLIO_STRATEGY": "noop",
        "REFOLIO_WORKERS": "3",
        "REFOLIO_FALLBACK_ON_REPAIR_ERROR": "true",
    }
    settings = resolve_serve_settings(_args(), environ=env)
    assert settings.host == "0.0.0.0"
    assert settings.port == 6002
    assert settings.backend == "local"
    assert settings.strategy == "noop"
    assert settings.workers == 3
    assert settings.fallback_on_repair_error is True
    assert settings.upstream_url is None  # not required for the local backend


def test_cli_flags_override_env() -> None:
    env = dict(
        UPSTREAM_ENV,
        REFOLIO_HOST="0.0.0.0",
        REFOLIO_PORT="6002",
        REFOLIO_STRATEGY="noop",
        REFOLIO_WORKERS="4",
        REFOLIO_FALLBACK_ON_REPAIR_ERROR="1",
    )
    settings = resolve_serve_settings(
        _args(host="127.0.0.2", port=7003, strategy="rule_baseline", workers=5),
        environ=env,
    )
    assert settings.host == "127.0.0.2"  # CLI wins
    assert settings.port == 7003
    assert settings.strategy == "rule_baseline"
    assert settings.workers == 5
    assert settings.fallback_on_repair_error is True  # env flag applies


def test_flag_beats_env_falsy() -> None:
    settings = resolve_serve_settings(
        _args(fallback_on_repair_error=True),
        environ={**UPSTREAM_ENV, "REFOLIO_FALLBACK_ON_REPAIR_ERROR": "0"},
    )
    assert settings.fallback_on_repair_error is True


# ----------------------------------------------------------------------
# validation errors
# ----------------------------------------------------------------------
def test_invalid_env_values_reported() -> None:
    env = dict(UPSTREAM_ENV, REFOLIO_PORT="abc", REFOLIO_WORKERS="0", REFOLIO_BACKEND="bogus")
    with pytest.raises(ServeUsageError) as exc_info:
        resolve_serve_settings(_args(), environ=env)
    message = str(exc_info.value)
    assert "REFOLIO_PORT" in message
    assert "REFOLIO_WORKERS" in message
    assert "REFOLIO_BACKEND" in message


def test_invalid_env_flag_value() -> None:
    env = dict(UPSTREAM_ENV, REFOLIO_FALLBACK_ON_REPAIR_ERROR="maybe")
    with pytest.raises(ServeUsageError, match="REFOLIO_FALLBACK_ON_REPAIR_ERROR"):
        resolve_serve_settings(_args(), environ=env)


def test_unknown_strategy_lists_available() -> None:
    with pytest.raises(ServeUsageError, match="available strategies"):
        resolve_serve_settings(_args(strategy="nope"), environ=UPSTREAM_ENV)


def test_port_out_of_range() -> None:
    with pytest.raises(ServeUsageError, match="REFOLIO_PORT"):
        resolve_serve_settings(_args(), environ={**UPSTREAM_ENV, "REFOLIO_PORT": "99999"})


def test_upstream_url_missing_for_upstream_backend() -> None:
    env = {"REFOLIO_BACKEND": "upstream"}
    with pytest.raises(ServeUsageError, match="--upstream-url"):
        resolve_serve_settings(_args(), environ=env)


# ----------------------------------------------------------------------
# parser wiring
# ----------------------------------------------------------------------
def test_serve_subcommand_registered() -> None:
    parser = build_parser()
    args = parser.parse_args(["serve", "--host", "0.0.0.0", "--port", "5099"])
    assert args.command == "serve"
    assert args.host == "0.0.0.0"
    assert args.port == 5099
    assert hasattr(args, "_serve_parser")


def test_serve_help_lists_flags(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "--help"])
    out = capsys.readouterr().out
    for flag in ("--host", "--port", "--backend", "--upstream-url", "--strategy", "--workers", "--fallback-on-repair-error"):
        assert flag in out


# ----------------------------------------------------------------------
# cmd_serve (uvicorn patched out)
# ----------------------------------------------------------------------
def test_cmd_serve_starts_uvicorn_with_resolved_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_serve_env(monkeypatch)
    captured: dict[str, Any] = {}

    def fake_run(app: Any, *, host: str, port: int, log_level: str) -> None:
        captured["host"] = host
        captured["port"] = port
        captured["app"] = app
        captured["log_level"] = log_level

    monkeypatch.setattr("refolio.service.cli_serve.uvicorn.run", fake_run)
    args = _args(
        host="127.0.0.1",
        port=5011,
        backend="upstream",
        upstream_url="http://127.0.0.1:5017",
        strategy="noop",
        workers=3,
    )
    assert cmd_serve(args) == 0
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 5011
    assert captured["log_level"] == "info"
    app = captured["app"]
    # the app was built against the upstream backend and the noop strategy
    from refolio.service.backends import UpstreamDoclingServeBackend

    assert isinstance(app.state.parse_backend, UpstreamDoclingServeBackend)
    app.state.parse_backend.close()


def test_cmd_serve_local_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_serve_env(monkeypatch)
    captured: dict[str, Any] = {}

    def fake_run(app: Any, **_: Any) -> None:
        captured["app"] = app

    monkeypatch.setattr("refolio.service.cli_serve.uvicorn.run", fake_run)
    args = _args(backend="local", strategy="noop")
    assert cmd_serve(args) == 0
    from refolio.service.backends import LocalDoclingBackend

    assert isinstance(captured["app"].state.parse_backend, LocalDoclingBackend)


def test_cmd_serve_usage_error_exit_code(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_serve_env(monkeypatch)
    args = _args(backend="upstream", upstream_url=None)
    assert cmd_serve(args) == 2
    err = capsys.readouterr().err
    assert "serve:" in err
    assert "REFOLIO_UPSTREAM_URL" in err
