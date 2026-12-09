"""R3 rework regression tests (PR #7 review round 3, single blocking item).

Two guarantees for the audit-secret sanitizer:

1. **No length floor**: any non-empty configured key — including short keys
   below 8 characters (``"abc12"``, ``"sk-1"``) — enters the redaction list;
   only empty / whitespace-only values are skipped.
2. **Longest-first replacement**: the secret set is deduplicated and sorted
   by length descending, so prefix-overlapping secrets (a short key that is
   a prefix of a longer key) never leave the longer key's tail exposed —
   regardless of collection order.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from refolio.core.run_config import RunConfig, StrategySpec
from refolio.service.pipeline import run_repair
from refolio.strategy import llm_client
from refolio.strategy.hybrid_baseline import HybridBaselineStrategy
from refolio.strategy.llm_baseline import LLMBaselineStrategy
from refolio.strategy.llm_client import collect_audit_secrets, sanitize
from tests.strategy_fixtures import build_document, make_node

SHORT_KEY = "abc12"
TINY_KEY = "sk-1"
LONG_KEY = "sk-prefix-secret-tail"
SHORT_PREFIX_KEY = "sk-prefix"
FAKE_BASE = "https://unit.test/v1/chat/completions"

_DOC = build_document(
    [
        make_node("#/texts/0", "Quarterly Report Title", bbox=(40.0, 750.0, 500.0, 740.0)),
        make_node("#/texts/1", "left content block", bbox=(40.0, 700.0, 230.0, 690.0)),
        make_node("#/texts/2", "right content block", bbox=(290.0, 700.0, 500.0, 690.0)),
    ]
)


@pytest.fixture
def clean_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in llm_client.KNOWN_API_KEY_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    for var in ("REFOLIO_VLM_BASE_URL", "REFOLIO_VLM_MODEL"):
        monkeypatch.delenv(var, raising=False)


def _ok_response(content: str) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    }


def _mock_http(monkeypatch: pytest.MonkeyPatch, response: Any) -> None:
    def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(llm_client, "_http_post_json", _post)


def _serialized(audit: Any) -> str:
    return json.dumps(audit.model_dump(mode="json"), ensure_ascii=False)


# ----------------------------------------------------------------------
# guarantee 1: short keys are collected and redacted
# ----------------------------------------------------------------------
def test_short_key_collected_and_redacted_in_llm_prompt_version(
    clean_provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A <8-char key in ``api_key_env`` echoed through ``prompt_version``
    (valid string) is fully redacted from the serialized AuditRecord."""
    monkeypatch.setenv("R3_TEST_KEY", SHORT_KEY)
    params = {
        "base_url": FAKE_BASE,
        "model": "unit-model",
        "api_key_env": "R3_TEST_KEY",
        "prompt_version": f"v3-{SHORT_KEY}",
    }
    _mock_http(monkeypatch, _ok_response('{"patches": []}'))
    result = run_repair(
        _DOC,
        strategy=LLMBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=params)),
    )
    assert result.audit.telemetry.model_requests == 1
    assert result.audit.prompt_version == "v3-***"
    serialized = _serialized(result.audit)
    assert SHORT_KEY not in serialized
    assert "v3-***" in serialized


def test_tiny_key_redacted_in_hybrid_conflict_policy(
    clean_provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 4-char key echoed through an invalid ``conflict_policy`` value is
    fully redacted from the hybrid audit notes."""
    monkeypatch.setenv("R3_TEST_KEY", TINY_KEY)
    params = {
        "base_url": FAKE_BASE,
        "model": "unit-model",
        "api_key_env": "R3_TEST_KEY",
        "conflict_policy": f"policy_{TINY_KEY}",
    }
    _mock_http(monkeypatch, _ok_response('{"patches": []}'))
    result = run_repair(
        _DOC,
        strategy=HybridBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="hybrid_baseline", params=params)),
    )
    assert result.accepted
    notes = result.audit.telemetry.strategy_notes
    assert any("invalid conflict_policy" in note for note in notes)
    serialized = _serialized(result.audit)
    assert TINY_KEY not in serialized
    assert any("***" in note for note in notes)


def test_short_key_redacted_in_llm_parse_notes(
    clean_provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A short key echoed back by the model in an invalid op / unknown block
    id is redacted from the audit notes."""
    monkeypatch.setenv("R3_TEST_KEY", SHORT_KEY)
    malicious = json.dumps(
        {
            "patches": [
                {"op": f"drop_{SHORT_KEY}", "target_ids": ["t1"], "payload": {}},
                {"op": "set_furniture", "target_ids": [f"ghost_{SHORT_KEY}"], "payload": {"furniture": True, "sub_role": "page_header"}},
            ]
        }
    )
    params = {
        "base_url": FAKE_BASE,
        "model": "unit-model",
        "api_key_env": "R3_TEST_KEY",
    }
    _mock_http(monkeypatch, _ok_response(malicious))
    result = run_repair(
        _DOC,
        strategy=LLMBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=params)),
    )
    serialized = _serialized(result.audit)
    assert SHORT_KEY not in serialized
    assert any("unknown block id" in note for note in result.audit.telemetry.strategy_notes)


def test_collector_includes_short_values_and_skips_blank(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in llm_client.KNOWN_API_KEY_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MINIMAX_API_KEY", SHORT_KEY)
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    secrets = collect_audit_secrets()
    assert SHORT_KEY in secrets
    assert "   " not in secrets
    assert "" not in secrets


# ----------------------------------------------------------------------
# guarantee 2: longest-first replacement for prefix-overlapping secrets
# ----------------------------------------------------------------------
def test_sanitize_prefers_longest_prefix_overlap() -> None:
    text = f"echo {LONG_KEY} end"
    # both secrets collected (in either order): the long key wins first
    assert sanitize(text, (SHORT_PREFIX_KEY, LONG_KEY)) == "echo *** end"
    assert sanitize(text, (LONG_KEY, SHORT_PREFIX_KEY)) == "echo *** end"
    assert "-secret-tail" not in sanitize(text, (SHORT_PREFIX_KEY, LONG_KEY))
    # documented failure mode when ONLY the short prefix is known: the tail
    # would remain (this is why the collector must see both)
    leaky = sanitize(text, (SHORT_PREFIX_KEY,))
    assert leaky == "echo ***-secret-tail end"
    # dedupe: duplicates collapse without changing the result
    assert sanitize(text, (LONG_KEY, LONG_KEY, SHORT_PREFIX_KEY)) == "echo *** end"


@pytest.mark.parametrize(
    "short_env_name",
    ["MINIMAX_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "ARK_AGENT_API_KEY"],
)
def test_prefix_overlap_redacted_regardless_of_collection_order(
    clean_provider_env: None, monkeypatch: pytest.MonkeyPatch, short_env_name: str
) -> None:
    """``sk-prefix`` and ``sk-prefix-secret-tail`` configured on different
    env vars — whichever the collector sees first, the audit never keeps the
    long key's tail."""
    monkeypatch.setenv(short_env_name, SHORT_PREFIX_KEY)
    monkeypatch.setenv("R3_TEST_KEY", LONG_KEY)
    secrets = collect_audit_secrets({"api_key_env": "R3_TEST_KEY"})
    assert SHORT_PREFIX_KEY in secrets
    assert LONG_KEY in secrets
    text = f"provider said: {LONG_KEY} done"
    redacted = sanitize(text, secrets)
    assert redacted == "provider said: *** done"
    assert "-secret-tail" not in redacted
    assert "sk-prefix" not in redacted.replace("***", "")  # no partial remnants


def test_prefix_overlap_end_to_end_in_audit(
    clean_provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end: overlapping keys in env, echoed through prompt_version —
    the serialized AuditRecord keeps neither the long key nor its tail."""
    monkeypatch.setenv("MINIMAX_API_KEY", SHORT_PREFIX_KEY)
    monkeypatch.setenv("R3_TEST_KEY", LONG_KEY)
    params = {
        "base_url": FAKE_BASE,
        "model": "unit-model",
        "api_key_env": "R3_TEST_KEY",
        "prompt_version": f"v3-echo-{LONG_KEY}",
    }
    _mock_http(monkeypatch, _ok_response('{"patches": []}'))
    result = run_repair(
        _DOC,
        strategy=LLMBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=params)),
    )
    serialized = _serialized(result.audit)
    assert LONG_KEY not in serialized
    assert "-secret-tail" not in serialized
    assert SHORT_PREFIX_KEY not in serialized
    assert result.audit.prompt_version == "v3-echo-***"
