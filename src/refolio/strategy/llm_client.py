"""Generic OpenAI-compatible chat-completions client (standard library only).

Design points:

- **No third-party SDK**: requests go through :func:`urllib.request` with an
  explicit timeout; the only externally visible seam is the module-level
  :func:`_http_post_json` function (unit tests patch it — no test ever
  touches the network).
- **Credential hygiene**: API keys are read exclusively from environment
  variables (never from ``strategy_params`` values, config files or code);
  keys are sent only in the ``Authorization`` header, never logged, and
  every message destined for telemetry/audit notes passes through
  :func:`sanitize`, which redacts every configured secret value.
- **Provider resolution order** (first match wins):
  1. explicit ``strategy_params`` override (``base_url`` + ``model``, with
     the key read from the env var named by ``api_key_env``);
  2. ``REFOLIO_VLM_BASE_URL`` / ``REFOLIO_VLM_MODEL`` / ``REFOLIO_VLM_API_KEY``;
  3. ``MINIMAX_API_KEY``  -> ``https://api.minimax.cn/v1/chat/completions``;
  4. ``GEMINI_API_KEY``   ->
     ``https://generativelanguage.googleapis.com/v1beta/openai/chat/completions``.
  ``strategy_params`` may also pin a fallback ``provider`` ("minimax" /
  "gemini") and override the default ``model``.
- A failed request is *counted*: the caller records ``model_requests`` and
  latency even when no response arrives, and zero tokens (there is no
  usage payload to read).
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

#: Fallback endpoints (standard OpenAI-compatible ``/chat/completions``).
MINIMAX_BASE_URL = "https://api.minimax.cn/v1/chat/completions"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

#: Conservative default models for the fallback providers (overridable via
#: the ``model`` strategy param). MiniMax-M2.5 verified live against
#: ``api.minimax.cn`` (2026-12); older names were retired by the provider.
MINIMAX_DEFAULT_MODEL = "MiniMax-M2.5"
GEMINI_DEFAULT_MODEL = "gemini-2.5-flash"

DEFAULT_TIMEOUT_S = 120.0
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_IMAGE_BYTES = 10 * 1024 * 1024

#: Environment variable holding the API key for explicit-base_url overrides.
EXPLICIT_API_KEY_ENV = "REFOLIO_VLM_API_KEY"

_FALLBACK_PROVIDERS: tuple[tuple[str, str, str, str], ...] = (
    # (provider name, api-key env var, base url, default model)
    ("minimax", "MINIMAX_API_KEY", MINIMAX_BASE_URL, MINIMAX_DEFAULT_MODEL),
    ("gemini", "GEMINI_API_KEY", GEMINI_BASE_URL, GEMINI_DEFAULT_MODEL),
)


@dataclass(frozen=True)
class ResolvedProvider:
    """Everything needed to issue one chat-completions request.

    ``api_key`` is excluded from the repr so an accidental ``repr(provider)``
    / log line can never expose the credential.
    """

    provider: str
    base_url: str
    model: str
    api_key: str = field(repr=False)

    def auth_headers(self) -> dict[str, str]:
        """Authorization headers (the only place the key is ever used)."""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }


@dataclass
class ChatResponse:
    """Outcome of one chat-completions call (success or sanitized failure).

    ``total_tokens`` is ``None`` only when the provider did not report a
    usable integer total; an explicitly reported ``0`` is preserved as
    ``0`` (never collapsed into the ``input + output`` fallback).
    """

    content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int | None = None
    latency_ms: float = 0.0
    #: ``None`` on success; otherwise a sanitized failure reason (secrets
    #: redacted, no headers, no key material).
    error: str | None = None


def resolve_provider(params: Mapping[str, Any]) -> ResolvedProvider | None:
    """Resolve the OpenAI-compatible endpoint from env vars and params.

    Returns ``None`` (with no key material anywhere in the reason) when no
    provider is configured; the caller records a strategy note and degrades
    to an empty patch list.
    """
    base_url = params.get("base_url")
    if isinstance(base_url, str) and base_url.strip():
        key_env = params.get("api_key_env")
        key_env = key_env if isinstance(key_env, str) and key_env.strip() else EXPLICIT_API_KEY_ENV
        model = params.get("model")
        api_key = os.environ.get(key_env, "")
        if not isinstance(model, str) or not model.strip():
            return None
        if not api_key:
            return None
        return ResolvedProvider(
            provider="explicit", base_url=base_url.strip(), model=model.strip(), api_key=api_key
        )

    provider_param = params.get("provider")
    providers = _FALLBACK_PROVIDERS
    if isinstance(provider_param, str) and provider_param.strip().lower() in {
        name for name, _env, _url, _model in _FALLBACK_PROVIDERS
    }:
        wanted = provider_param.strip().lower()
        providers = tuple(p for p in _FALLBACK_PROVIDERS if p[0] == wanted)

    model_override = params.get("model")
    model_override = model_override.strip() if isinstance(model_override, str) else ""

    # explicit REFOLIO_VLM_* configuration first, then the fallback providers
    vlm_url = os.environ.get("REFOLIO_VLM_BASE_URL", "")
    vlm_model = os.environ.get("REFOLIO_VLM_MODEL", "")
    vlm_key = os.environ.get("REFOLIO_VLM_API_KEY", "")
    if vlm_url and vlm_model and vlm_key and not provider_param:
        return ResolvedProvider(
            provider="refolio_vlm",
            base_url=vlm_url,
            model=model_override or vlm_model,
            api_key=vlm_key,
        )
    for name, key_env, url, default_model in providers:
        api_key = os.environ.get(key_env, "")
        if api_key:
            return ResolvedProvider(
                provider=name, base_url=url, model=model_override or default_model, api_key=api_key
            )
    return None


def sanitize(text: str, secrets: Mapping[str, str] | tuple[str, ...] | list[str]) -> str:
    """Redact every known secret value from ``text`` (audit/log hygiene).

    The secret set is deduplicated and applied **longest first** (sorted by
    ``len`` descending): when a short key is a prefix of a longer key,
    replacing the short one first would leave the longer key's tail exposed
    in the text. Every redaction path in the codebase funnels through this
    single function, so the ordering guarantee holds everywhere.
    """
    if isinstance(secrets, Mapping):
        values = [v for v in secrets.values() if v]
    else:
        values = [v for v in secrets if v]
    sanitized = text
    for value in sorted(set(values), key=len, reverse=True):
        sanitized = sanitized.replace(value, "***")
    return sanitized


#: Environment variables whose values are credentials in every known
#: provider configuration. The unified audit sanitizer collects all of them
#: so notes stay redacted even when a note's text path never touched the
#: resolved provider key (e.g. values echoed from params or env).
KNOWN_API_KEY_ENV_VARS: tuple[str, ...] = (
    "REFOLIO_VLM_API_KEY",
    "MINIMAX_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "DASHSCOPE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "ARK_AGENT_API_KEY",
)


def collect_audit_secrets(
    params: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """Collect every credential value usable for audit-note redaction.

    Sources: all :data:`KNOWN_API_KEY_ENV_VARS` values, the env var named by
    ``params["api_key_env"]`` (custom provider configurations), and the
    ``params["api_key"]`` value if one was ever passed (defensive: keys
    belong in env vars, but a stray value must still never reach the
    audit). **Any non-empty configured key is collected — including short
    keys below 8 characters** (a 5-character key is still a credential);
    only empty or whitespace-only values are skipped. Duplicates collapse
    and :func:`sanitize` applies the collected set longest-first.
    """
    env_names = list(KNOWN_API_KEY_ENV_VARS)
    if params:
        api_key_env = params.get("api_key_env")
        if isinstance(api_key_env, str) and api_key_env.strip():
            env_names.append(api_key_env.strip())
    values: list[str] = []
    for name in env_names:
        value = os.environ.get(name, "")
        if value:
            values.append(value)
    if params:
        raw_key = params.get("api_key")
        if isinstance(raw_key, str) and raw_key:
            values.append(raw_key)
    unique: list[str] = []
    for value in values:
        if not value.strip():
            continue  # skip empty or whitespace-only values only
        if value not in unique:
            unique.append(value)
    return tuple(unique)


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: Mapping[str, str],
    timeout: float,
) -> dict[str, Any]:
    """One blocking JSON POST (the single network seam; patched in tests)."""
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=dict(headers), method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
    parsed = json.loads(body.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("chat-completions response is not a JSON object")
    return parsed


def chat_completion(
    provider: ResolvedProvider,
    messages: list[dict[str, Any]],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    temperature: float = DEFAULT_TEMPERATURE,
) -> ChatResponse:
    """Issue one chat-completions request; never raises.

    Any failure — HTTP error, timeout, non-JSON body, malformed response
    payload (``choices`` / ``usage`` missing or of the wrong type) — becomes
    ``ChatResponse.error`` holding a *sanitized* reason (secret values
    redacted, no headers, no key material). Every issued request is
    observable: the returned latency always covers the real elapsed time so
    the caller can truthfully count ``model_requests`` even for degraded
    responses. A well-formed response always reports real usage numbers.
    """
    started = time.perf_counter()
    payload: dict[str, Any] = {
        "model": provider.model,
        "messages": messages,
        "temperature": temperature,
    }
    try:
        parsed = _http_post_json(
            provider.base_url, payload, provider.auth_headers(), max(timeout_s, 0.1)
        )
    except Exception as exc:  # degraded path must never raise
        latency = (time.perf_counter() - started) * 1000.0
        return ChatResponse(
            latency_ms=latency,
            error=_failure_reason(exc, (provider.api_key,)),
        )
    latency = (time.perf_counter() - started) * 1000.0
    secrets = (provider.api_key,)
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens: int | None = None
    try:
        usage = parsed.get("usage")
        if usage is not None and not isinstance(usage, dict):
            raise ValueError("malformed response: 'usage' is not an object")
        usage = usage if isinstance(usage, dict) else {}
        # usage parses first: a billed response keeps its usage numbers even
        # when the later choices/message parsing fails (error carries them)
        prompt_tokens = _int_or_zero(usage.get("prompt_tokens"))
        completion_tokens = _int_or_zero(usage.get("completion_tokens"))
        total_tokens = _int_or_none(usage.get("total_tokens"))
        choices = parsed.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("malformed response: 'choices' missing or invalid")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise ValueError("malformed response: 'choices[0].message' missing or invalid")
        raw_content = message.get("content")
        content = raw_content if isinstance(raw_content, str) else ""
    except Exception as exc:  # malformed payloads degrade, never raise
        return ChatResponse(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency,
            error=_failure_reason(exc, secrets),
        )
    return ChatResponse(
        content=content,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_ms=latency,
    )


def encode_page_image(image_path: str, *, max_bytes: int = DEFAULT_MAX_IMAGE_BYTES) -> str | None:
    """Read a page render and return a ``data:image/png;base64,...`` URL.

    ``None`` when the file is missing, unreadable or larger than
    ``max_bytes`` (the caller degrades to the text-only request).
    """
    try:
        with open(image_path, "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    if not data or len(data) > max_bytes:
        return None
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _int_or_zero(value: Any) -> int:
    return value if isinstance(value, int) and value >= 0 else 0


def _int_or_none(value: Any) -> int | None:
    """Provider integers verbatim (including ``0``); ``None`` when absent/invalid."""
    return value if isinstance(value, int) and value >= 0 else None


def _failure_reason(exc: Exception, secrets: tuple[str, ...] = ()) -> str:
    """Sanitized, type-leading failure reason (never raises, never leaks)."""
    reason = f"{type(exc).__name__}"
    detail = str(exc)
    if detail:
        reason = f"{reason}: {sanitize(detail, secrets)}"
    if isinstance(exc, urllib.error.HTTPError):
        reason = f"HTTP {exc.code}: {reason}"
    return reason[:500]
