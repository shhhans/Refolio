"""Service skeleton tests: docling-serve compatible HTTP facade + CLI smoke."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from refolio.core.run_config import RunConfig, StrategySpec
from refolio.service.cli import main as cli_main
from refolio.service.http_api import create_app
from refolio.service.pipeline import run_repair
from refolio.strategy.base import StrategyContext
from refolio.strategy.noop import NoOpStrategy
from tests.conftest import load_minimal_doc


class StubParseBackend:
    """Returns the fixture document regardless of payload bytes."""

    def __init__(self, doc: dict[str, Any], *, fail: bool = False) -> None:
        self.doc = doc
        self.fail = fail
        self.calls: list[tuple[bytes, str]] = []

    def convert(self, payload: bytes, filename: str) -> dict[str, Any]:
        self.calls.append((payload, filename))
        if self.fail:
            raise RuntimeError("backend exploded")
        return copy.deepcopy(self.doc)


class SinglePatchStrategy:
    """Minimal custom strategy: propose one role change, no model calls."""

    name = "single-patch"

    def propose_patches(self, context: StrategyContext) -> list[Any]:
        from refolio.core.patches import Patch

        target = next(b.id for b in context.page_ir.blocks if b.id == "t4")
        return [Patch(id="s1", op="change_role", target_ids=[target], payload={"role": "caption"})]


@pytest.fixture()
def stub_backend() -> StubParseBackend:
    return StubParseBackend(load_minimal_doc())


def _submit_page(client: TestClient) -> str:
    response = client.post(
        "/v1/convert/file/async",
        files={"files": ("page.pdf", b"%PDF-1.4 fake bytes", "application/pdf")},
        data={"to_formats": "json", "image_export_mode": "embedded"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert set(payload) >= {"task_id", "task_status"}
    return payload["task_id"]


def test_health_endpoint(stub_backend: StubParseBackend) -> None:
    app = create_app(parse_backend=stub_backend, inline=True)
    client = TestClient(app)
    assert client.get("/health").json() == {"ok": True, "service": "refolio"}


def test_async_flow_noop_roundtrip(stub_backend: StubParseBackend) -> None:
    app = create_app(parse_backend=stub_backend, inline=True)
    client = TestClient(app)
    task_id = _submit_page(client)
    assert stub_backend.calls[0][1] == "page.pdf"

    poll = client.get(f"/v1/status/poll/{task_id}")
    assert poll.status_code == 200
    assert poll.json()["task_status"] == "success"

    result = client.get(f"/v1/result/{task_id}")
    assert result.status_code == 200
    body = result.json()
    assert body["status"] == "success"
    assert body["errors"] == []
    assert body["document"]["md_content"] == ""
    # NoOp strategy: faithful round trip of the parse result
    assert body["document"]["json_content"] == load_minimal_doc()


def test_async_flow_with_strategy_repair(stub_backend: StubParseBackend) -> None:
    config = RunConfig(strategy=StrategySpec(name="single-patch"))
    app = create_app(
        parse_backend=stub_backend,
        strategy=SinglePatchStrategy(),
        config=config,
        inline=True,
    )
    client = TestClient(app)
    task_id = _submit_page(client)
    result = client.get(f"/v1/result/{task_id}").json()
    assert result["status"] == "success"
    out = result["document"]["json_content"]
    texts = {t["self_ref"]: t for t in out["texts"]}
    assert texts["#/texts/4"]["label"] == "caption"
    # audit piggybacks on the result (unknown fields are ignored by Readeva)
    audit = result["refolio_audit"]
    assert audit["accepted"] is True
    assert audit["config_hash"] == config.config_hash()
    assert len(audit["input_hash"]) == 64
    assert len(audit["output_hash"]) == 64


def test_poll_and_result_unknown_task_returns_404(stub_backend: StubParseBackend) -> None:
    app = create_app(parse_backend=stub_backend, inline=True)
    client = TestClient(app)
    assert client.get("/v1/status/poll/nope").status_code == 404
    assert client.get("/v1/result/nope").status_code == 404


def test_backend_failure_becomes_task_failure() -> None:
    backend = StubParseBackend(load_minimal_doc(), fail=True)
    app = create_app(parse_backend=backend, inline=True)
    client = TestClient(app)
    task_id = _submit_page(client)
    poll = client.get(f"/v1/status/poll/{task_id}").json()
    assert poll["task_status"] == "failure"
    result = client.get(f"/v1/result/{task_id}").json()
    assert result["status"] == "failure"
    assert result["errors"][0]["kind"] == "internal"
    assert "backend exploded" in result["errors"][0]["message"]


def test_undecodable_document_becomes_task_failure(stub_backend: StubParseBackend) -> None:
    backend = StubParseBackend({"schema_name": "Nope"})
    app = create_app(parse_backend=backend, inline=True)
    client = TestClient(app)
    task_id = _submit_page(client)
    result = client.get(f"/v1/result/{task_id}").json()
    assert result["status"] == "failure"
    assert result["errors"][0]["kind"] == "decode"


def test_run_repair_noop_audit(tmp_path: Any) -> None:
    doc = load_minimal_doc()
    config = RunConfig(strategy=StrategySpec(name="noop"))
    result = run_repair(doc, strategy=NoOpStrategy(), config=config)
    assert result.accepted
    assert result.output_doc == doc
    audit = result.audit
    assert audit.accepted is True
    assert audit.config_version == "1"
    assert audit.applied_patches == []
    assert audit.invariant_report.passed


# ----------------------------------------------------------------------
# CLI smoke tests
# ----------------------------------------------------------------------
def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["version"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("refolio ")
    from refolio.version import __version__

    assert __version__ in out


def test_cli_inspect(minimal_doc: dict[str, Any], tmp_path: Any, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "doc.json"
    path.write_text(json.dumps(minimal_doc), encoding="utf-8")
    assert cli_main(["inspect", str(path)]) == 0
    out = capsys.readouterr().out
    assert "page_no: 1" in out
    assert "[t0] heading" in out
    assert "[g0] list" in out
    assert "[tb0] table" in out
    assert "[p0] image" in out
    assert "[t7] furniture" in out
    assert "caption_of=p0" in out


def test_cli_apply_writes_output(
    minimal_doc: dict[str, Any], tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    doc_path = tmp_path / "doc.json"
    doc_path.write_text(json.dumps(minimal_doc), encoding="utf-8")
    patches_path = tmp_path / "patches.json"
    patches_path.write_text(
        json.dumps(
            [{"id": "p1", "op": "change_role", "target_ids": ["t4"], "payload": {"role": "caption"}}]
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "out.json"
    code = cli_main(["apply", str(doc_path), str(patches_path), "-o", str(out_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "1 applied" in out
    written = json.loads(out_path.read_text(encoding="utf-8"))
    texts = {t["self_ref"]: t for t in written["texts"]}
    assert texts["#/texts/4"]["label"] == "caption"


def test_cli_apply_rejection_exit_code(
    minimal_doc: dict[str, Any], tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    doc_path = tmp_path / "doc.json"
    doc_path.write_text(json.dumps(minimal_doc), encoding="utf-8")
    patches_path = tmp_path / "patches.json"
    patches_path.write_text(
        json.dumps([{"id": "p1", "op": "change_role", "target_ids": ["missing"], "payload": {}}]),
        encoding="utf-8",
    )
    code = cli_main(["apply", str(doc_path), str(patches_path)])
    assert code == 1
    assert "batch rejected" in capsys.readouterr().err


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main([]) == 2
    assert "usage: refolio" in capsys.readouterr().out


def test_cli_inspect_invalid_file(tmp_path: Any, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    assert cli_main(["inspect", str(bad)]) == 1
    assert "error:" in capsys.readouterr().err
