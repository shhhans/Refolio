"""``llm_baseline`` unit tests: all HTTP mocked, zero real network calls.

Covers: provider resolution (env + params, fallback providers), controlled-
JSON parsing and per-entry validation, multimodal image_url construction
and text-only degradation, graceful degradation on invalid JSON / timeouts,
truthful telemetry accounting and credential hygiene (keys never leak into
notes or errors).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest

from refolio.core.audit import ModelTelemetry
from refolio.core.docling_codec import decode_page
from refolio.core.run_config import RunConfig, StrategySpec
from refolio.strategy import llm_client
from refolio.strategy.base import StrategyContext
from refolio.strategy.llm_baseline import (
    DEFAULT_PROMPT_VERSION,
    LLMBaselineStrategy,
    build_messages,
)
from refolio.strategy.llm_client import ChatResponse, chat_completion, resolve_provider
from tests.strategy_fixtures import build_document, make_node

FAKE_KEY = "unit-test-secret-key-000"
FAKE_BASE = "https://unit.test/v1/chat/completions"

#: the shared two-column test document (known block ids t0/t1/t2)
DOC = build_document(
    [
        make_node("#/texts/0", "Quarterly Report Title", bbox=(40.0, 750.0, 500.0, 740.0)),
        make_node("#/texts/1", "left content block", bbox=(40.0, 700.0, 230.0, 690.0)),
        make_node("#/texts/2", "right content block", bbox=(290.0, 700.0, 500.0, 690.0)),
    ]
)

VALID_RESPONSE_PAYLOAD = {
    "patches": [
        {"op": "set_furniture", "target_ids": ["t2"], "payload": {"furniture": True, "sub_role": "page_footer"}},
        {"op": "change_role", "target_ids": ["t0"], "payload": {"role": "heading", "level": 1}},
    ]
}


def _response(content: str, *, prompt: int = 100, completion: int = 20, total: int | None = 120) -> dict[str, Any]:
    usage: dict[str, Any] = {"prompt_tokens": prompt, "completion_tokens": completion}
    if total is not None:
        usage["total_tokens"] = total
    return {
        "choices": [{"message": {"content": content}}],
        "usage": usage,
        "model": "unit-model",
    }


@pytest.fixture
def mock_http(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Patch the single network seam; capture every request."""
    captured: dict[str, Any] = {"response": _response(json.dumps(VALID_RESPONSE_PAYLOAD))}

    def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
        captured["url"] = url
        captured["payload"] = payload
        captured["headers"] = headers
        captured["timeout"] = timeout
        response = captured["response"]
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(llm_client, "_http_post_json", _post)
    return captured


@pytest.fixture
def provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate the provider configuration to the explicit REFOLIO_VLM_* set."""
    for var in (
        "REFOLIO_VLM_BASE_URL",
        "REFOLIO_VLM_MODEL",
        "REFOLIO_VLM_API_KEY",
        "MINIMAX_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("REFOLIO_VLM_BASE_URL", FAKE_BASE)
    monkeypatch.setenv("REFOLIO_VLM_MODEL", "unit-model")
    monkeypatch.setenv("REFOLIO_VLM_API_KEY", FAKE_KEY)


def _context(params: dict[str, Any] | None = None, *, image: Path | None = None) -> StrategyContext:
    return StrategyContext(
        page_ir=decode_page(DOC),
        run_config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=dict(params or {}))),
        telemetry=ModelTelemetry(),
        page_image_path=image,
    )


# ----------------------------------------------------------------------
# provider resolution
# ----------------------------------------------------------------------
def test_resolve_provider_from_refolio_vlm_env(provider_env: None) -> None:
    provider = resolve_provider({})
    assert provider is not None
    assert provider.provider == "refolio_vlm"
    assert provider.base_url == FAKE_BASE
    assert provider.model == "unit-model"


def test_resolve_provider_fallback_order(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("REFOLIO_VLM_BASE_URL", "REFOLIO_VLM_MODEL", "REFOLIO_VLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("MINIMAX_API_KEY", FAKE_KEY)
    provider = resolve_provider({})
    assert provider is not None
    assert provider.provider == "minimax"
    assert provider.base_url == "https://api.minimax.cn/v1/chat/completions"

    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    provider = resolve_provider({})
    assert provider is not None
    assert provider.provider == "gemini"
    assert provider.model == "gemini-2.5-flash"

    # provider param pins gemini even when minimax is set
    monkeypatch.setenv("MINIMAX_API_KEY", FAKE_KEY)
    provider = resolve_provider({"provider": "gemini"})
    assert provider is not None and provider.provider == "gemini"
    # model override wins over the fallback default
    provider = resolve_provider({"provider": "minimax", "model": "MiniMax-VL-01"})
    assert provider is not None and provider.model == "MiniMax-VL-01"


def test_resolve_provider_none_without_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "REFOLIO_VLM_BASE_URL",
        "REFOLIO_VLM_MODEL",
        "REFOLIO_VLM_API_KEY",
        "MINIMAX_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    assert resolve_provider({}) is None


def test_explicit_base_url_uses_named_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("REFOLIO_VLM_BASE_URL", "REFOLIO_VLM_MODEL", "REFOLIO_VLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("MY_LOCAL_KEY", FAKE_KEY)
    provider = resolve_provider({"base_url": FAKE_BASE, "model": "m1", "api_key_env": "MY_LOCAL_KEY"})
    assert provider is not None and provider.provider == "explicit"


# ----------------------------------------------------------------------
# happy path
# ----------------------------------------------------------------------
def test_valid_patches_are_parsed(provider_env: None, mock_http: dict[str, Any]) -> None:
    context = _context()
    patches = list(LLMBaselineStrategy().propose_patches(context))
    assert [p.op for p in patches] == ["set_furniture", "change_role"]
    assert [p.id for p in patches] == ["llm-000", "llm-001"]
    assert patches[0].payload["sub_role"] == "page_footer"
    # request went to the configured endpoint with the configured model
    assert mock_http["url"] == FAKE_BASE
    assert mock_http["payload"]["model"] == "unit-model"


def test_telemetry_counts_the_real_request(provider_env: None, mock_http: dict[str, Any]) -> None:
    context = _context()
    list(LLMBaselineStrategy().propose_patches(context))
    telemetry = context.telemetry
    assert telemetry.model_requests == 1
    assert telemetry.input_tokens == 100
    assert telemetry.output_tokens == 20
    assert telemetry.total_tokens == 120
    assert telemetry.latency_ms >= 0.0


def test_fenced_json_response_is_parsed(provider_env: None, mock_http: dict[str, Any]) -> None:
    mock_http["response"] = _response(
        "```json\n" + json.dumps(VALID_RESPONSE_PAYLOAD) + "\n```"
    )
    patches = list(LLMBaselineStrategy().propose_patches(_context()))
    assert len(patches) == 2


def test_prompt_carries_version_and_page_view(
    provider_env: None, mock_http: dict[str, Any]
) -> None:
    list(LLMBaselineStrategy().propose_patches(_context({"prompt_version": "v-test-9"})))
    messages = mock_http["payload"]["messages"]
    system = messages[0]["content"]
    assert "v-test-9" in system
    user_text = messages[1]["content"]
    assert isinstance(user_text, str)
    view = json.loads(user_text)
    assert view["prompt_version"] == "v-test-9"
    assert [b["id"] for b in view["blocks"]] == ["t0", "t1", "t2"]
    assert view["blocks"][0]["bbox"]["norm"]["t"] <= 1.0


# ----------------------------------------------------------------------
# multimodal / text-only degradation
# ----------------------------------------------------------------------
def _png_bytes() -> bytes:
    return b"\x89PNG\r\n\x1a\nfake-image-payload"


def test_multimodal_request_includes_base64_image(
    provider_env: None, mock_http: dict[str, Any], tmp_path: Path
) -> None:
    image = tmp_path / "page.png"
    image.write_bytes(_png_bytes())
    list(LLMBaselineStrategy().propose_patches(_context(image=image)))
    user_content = mock_http["payload"]["messages"][1]["content"]
    assert isinstance(user_content, list)
    assert user_content[0]["type"] == "text"
    assert user_content[1]["type"] == "image_url"
    data_url = user_content[1]["image_url"]["url"]
    assert data_url.startswith("data:image/png;base64,")
    assert base64.b64decode(data_url.removeprefix("data:image/png;base64,")) == _png_bytes()


def test_no_page_render_degrades_to_text_only(
    provider_env: None, mock_http: dict[str, Any]
) -> None:
    context = _context()
    patches = list(LLMBaselineStrategy().propose_patches(context))
    assert len(patches) == 2  # the request still succeeded
    user_content = context.telemetry.strategy_notes
    assert any("text-only request" in note for note in user_content)
    messages = mock_http["payload"]["messages"]
    assert isinstance(messages[1]["content"], str)


def test_use_vision_false_degrades_to_text_only(
    provider_env: None, mock_http: dict[str, Any], tmp_path: Path
) -> None:
    image = tmp_path / "page.png"
    image.write_bytes(_png_bytes())
    list(LLMBaselineStrategy().propose_patches(_context({"use_vision": False}, image=image)))
    messages = mock_http["payload"]["messages"]
    assert isinstance(messages[1]["content"], str)


# ----------------------------------------------------------------------
# graceful degradation + audit trail
# ----------------------------------------------------------------------
def test_no_provider_degrades_to_empty_without_request(
    monkeypatch: pytest.MonkeyPatch, mock_http: dict[str, Any]
) -> None:
    for var in (
        "REFOLIO_VLM_BASE_URL",
        "REFOLIO_VLM_MODEL",
        "REFOLIO_VLM_API_KEY",
        "MINIMAX_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    context = _context()
    patches = list(LLMBaselineStrategy().propose_patches(context))
    assert patches == []
    assert context.telemetry.model_requests == 0
    assert any("no OpenAI-compatible provider" in note for note in context.telemetry.strategy_notes)
    assert "url" not in mock_http  # no request issued


def test_invalid_json_degrades_with_audit_note(
    provider_env: None, mock_http: dict[str, Any]
) -> None:
    mock_http["response"] = _response("this is not json at all")
    context = _context()
    patches = list(LLMBaselineStrategy().propose_patches(context))
    assert patches == []
    assert context.telemetry.model_requests == 1  # the request still happened
    assert context.telemetry.input_tokens == 100  # usage counted truthfully
    assert any("parse failure" in note for note in context.telemetry.strategy_notes)


def test_timeout_degrades_and_counts_the_request(
    provider_env: None, mock_http: dict[str, Any]
) -> None:
    mock_http["response"] = TimeoutError("timed out")
    context = _context()
    patches = list(LLMBaselineStrategy().propose_patches(context))
    assert patches == []
    assert context.telemetry.model_requests == 1
    assert context.telemetry.input_tokens == 0
    notes = context.telemetry.strategy_notes
    assert any("request failed" in note for note in notes)
    assert any("TimeoutError" in note for note in notes)


def test_invalid_entries_are_dropped_with_reasons(
    provider_env: None, mock_http: dict[str, Any]
) -> None:
    mock_http["response"] = _response(
        json.dumps(
            {
                "patches": [
                    {"op": "delete_block", "target_ids": ["t1"], "payload": {}},
                    {"op": "set_furniture", "target_ids": ["t99"], "payload": {"furniture": True, "sub_role": "page_header"}},
                    {"op": "reorder", "target_ids": [], "payload": {"order": ["t0", "t1"]}},
                    {"op": "update_list_hierarchy", "target_ids": ["t1"], "payload": {"levels": [0]}},
                    {"op": "set_furniture", "target_ids": ["t1"], "payload": {"furniture": True, "sub_role": "page_footer"}},
                ]
            }
        )
    )
    context = _context()
    patches = list(LLMBaselineStrategy().propose_patches(context))
    # only the valid set_furniture survives
    assert [p.op for p in patches] == ["set_furniture"]
    assert patches[0].target_ids == ["t1"]
    notes = "\n".join(context.telemetry.strategy_notes)
    for reason in ("not in the allowed structural ops", "unknown block id", "must be a permutation"):
        assert reason in notes


def test_duplicate_scope_patches_are_deduped(
    provider_env: None, mock_http: dict[str, Any]
) -> None:
    mock_http["response"] = _response(
        json.dumps(
            {
                "patches": [
                    {"op": "set_furniture", "target_ids": ["t1"], "payload": {"furniture": True, "sub_role": "page_footer"}},
                    {"op": "set_furniture", "target_ids": ["t1"], "payload": {"furniture": True, "sub_role": "page_header"}},
                ]
            }
        )
    )
    context = _context()
    patches = list(LLMBaselineStrategy().propose_patches(context))
    assert len(patches) == 1
    assert any("duplicate-scope" in note for note in context.telemetry.strategy_notes)


def test_oversized_prompt_issues_no_request(
    provider_env: None, mock_http: dict[str, Any]
) -> None:
    context = _context({"max_prompt_chars": 10})
    patches = list(LLMBaselineStrategy().propose_patches(context))
    assert patches == []
    assert context.telemetry.model_requests == 0
    assert any("max_prompt_chars" in note for note in context.telemetry.strategy_notes)


def test_unexpected_strategy_failure_never_raises(
    provider_env: None, mock_http: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*args: Any, **kwargs: Any) -> ChatResponse:
        raise RuntimeError("internal explosion")

    from refolio.strategy import llm_baseline as llm_baseline_module

    monkeypatch.setattr(llm_baseline_module, "chat_completion", _boom)
    context = _context()
    patches = list(LLMBaselineStrategy().propose_patches(context))
    assert patches == []
    assert any("unexpected failure" in note for note in context.telemetry.strategy_notes)


# ----------------------------------------------------------------------
# credential hygiene
# ----------------------------------------------------------------------
def test_api_key_never_appears_in_notes_or_errors(
    provider_env: None, mock_http: dict[str, Any]
) -> None:
    mock_http["response"] = RuntimeError(
        f"connection refused while authenticating with {FAKE_KEY}"
    )
    context = _context()
    patches = list(LLMBaselineStrategy().propose_patches(context))
    assert patches == []
    everything = json.dumps(
        [
            *context.telemetry.strategy_notes,
            context.telemetry.model_dump(mode="json"),
        ]
    )
    assert FAKE_KEY not in everything
    assert "***" in everything


def test_chat_completion_sanitizes_http_errors(
    provider_env: None, mock_http: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.error

    def _post(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise urllib.error.HTTPError(FAKE_BASE, 401, f"bad key {FAKE_KEY}", None, None)  # type: ignore[arg-type]

    monkeypatch.setattr(llm_client, "_http_post_json", _post)
    provider = resolve_provider({})
    assert provider is not None
    response = chat_completion(provider, [{"role": "user", "content": "hi"}])
    assert response.error is not None
    assert "HTTP 401" in response.error
    assert FAKE_KEY not in response.error


def test_usage_mismatch_is_reported(provider_env: None, mock_http: dict[str, Any]) -> None:
    mock_http["response"] = _response(
        json.dumps(VALID_RESPONSE_PAYLOAD), prompt=100, completion=10, total=999
    )
    context = _context()
    list(LLMBaselineStrategy().propose_patches(context))
    assert any("usage mismatch" in note for note in context.telemetry.strategy_notes)


# ----------------------------------------------------------------------
# build_messages details
# ----------------------------------------------------------------------
def test_build_messages_text_only_view_is_json() -> None:
    messages, notes = build_messages(
        decode_page(DOC),
        page_image_path=None,
        use_vision=True,
        prompt_version=DEFAULT_PROMPT_VERSION,
        max_block_chars=400,
        max_prompt_chars=60_000,
        max_image_bytes=10 * 1024 * 1024,
    )
    assert messages is not None
    assert any("no page render" in note for note in notes)
    user_text = messages[1]["content"]
    view = json.loads(user_text)
    assert view["blocks"][1]["text"] == "left content block"
