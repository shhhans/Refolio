"""HTTP API hardening tests: wire compat, validation, bounded store, fallback.

Uses the deterministic ``inline=True`` app with stub backends/strategies;
everything runs in-process with zero network access.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from refolio.service.http_api import TaskStore, TaskStoreFullError, create_app
from refolio.strategy.base import StrategyContext
from tests.conftest import load_minimal_doc
from tests.readeva_consumer import normalize_docling_document

DOC = load_minimal_doc()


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


class PathRecordingStrategy:
    """Records the page image path it was handed (and whether it existed)."""

    name = "path-recording"

    def __init__(self) -> None:
        self.seen: list[str | None] = []
        self.existed: list[bool] = []
        self.content: list[bytes | None] = []

    def propose_patches(self, context: StrategyContext) -> list[Any]:
        page_image = context.page_image_path
        self.seen.append(str(page_image) if page_image is not None else None)
        self.existed.append(page_image.exists() if page_image is not None else False)
        self.content.append(page_image.read_bytes() if page_image is not None else None)
        return []


class ExplodingStrategy:
    name = "exploding"

    def propose_patches(self, context: StrategyContext) -> list[Any]:
        raise RuntimeError("strategy exploded")


class MissingTargetStrategy:
    """One patch at a non-existent block → whole batch rejected (invariants)."""

    name = "missing-target"

    def propose_patches(self, context: StrategyContext) -> list[Any]:
        from refolio.core.patches import Patch

        return [Patch(id="p1", op="change_role", target_ids=["missing"], payload={"role": "caption"})]


class StubRenderer:
    name = "stub-renderer"

    def render(self, payload: bytes, output_path: Any, *, dpi: int) -> None:
        output_path.write_bytes(b"png:" + payload[:12])


def _submit(client: TestClient, **kwargs: Any) -> dict[str, Any]:
    data = {"to_formats": "json", "image_export_mode": "embedded"}
    data.update(kwargs.pop("data", {}))
    response = client.post(
        "/v1/convert/file/async",
        files={"files": ("page.pdf", b"%PDF-1.4 fake bytes", "application/pdf")},
        data=data,
        **kwargs,
    )
    assert response.status_code == 200, response.text
    return response.json()


def _make_app(backend: StubParseBackend | None = None, **kwargs: Any) -> FastAPI:
    return create_app(parse_backend=backend or StubParseBackend(DOC), inline=True, **kwargs)


# ----------------------------------------------------------------------
# Readeva wire compatibility
# ----------------------------------------------------------------------
def test_extra_multipart_form_fields_never_422() -> None:
    """Readeva's docling-serve form fields (and any extras) must be accepted."""
    app = _make_app()
    client = TestClient(app)
    task = _submit(
        client,
        data={
            "to_formats": "json",
            "image_export_mode": "embedded",
            "do_ocr": "true",
            "pipeline_options": '{"disable_ocr": false}',
            "some_unknown_field": "whatever",
        },
    )
    result = client.get(f"/v1/result/{task['task_id']}").json()
    assert result["status"] == "success"
    assert result["document"]["json_content"] == DOC


def test_to_formats_repeated_field_accepted() -> None:
    app = _make_app()
    client = TestClient(app)
    response = client.post(
        "/v1/convert/file/async",
        files={"files": ("page.pdf", b"%PDF-1.4 fake bytes", "application/pdf")},
        data={"to_formats": ["json", "md"], "image_export_mode": "embedded"},
    )
    assert response.status_code == 200, response.text


def test_empty_file_rejected_with_400() -> None:
    app = _make_app()
    client = TestClient(app)
    response = client.post(
        "/v1/convert/file/async",
        files={"files": ("page.pdf", b"", "application/pdf")},
        data={"to_formats": "json"},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"]


def test_non_pdf_payload_rejected_with_400() -> None:
    app = _make_app()
    client = TestClient(app)
    response = client.post(
        "/v1/convert/file/async",
        files={"files": ("notes.txt", b"just some text, not a pdf", "text/plain")},
        data={"to_formats": "json"},
    )
    assert response.status_code == 400
    assert "%PDF-" in response.json()["detail"]
    # nothing entered the task store
    assert app.state.task_store.size() == 0


def test_health_endpoint() -> None:
    client = TestClient(_make_app())
    assert client.get("/health").json() == {"ok": True, "service": "refolio"}


# ----------------------------------------------------------------------
# page image rendering passthrough
# ----------------------------------------------------------------------
def test_page_image_path_passed_to_strategy_and_cleaned_up() -> None:
    strategy = PathRecordingStrategy()
    app = _make_app(renderer=StubRenderer(), strategy=strategy)
    client = TestClient(app)
    task = _submit(client)
    result = client.get(f"/v1/result/{task['task_id']}").json()
    assert result["status"] == "success"
    assert len(strategy.seen) == 1
    seen = strategy.seen[0]
    assert seen is not None and seen.endswith(".png")
    assert strategy.existed == [True]  # the file existed while the strategy ran
    assert strategy.content == [b"png:%PDF-1.4 fak"]
    # the temp render was deleted after the repair
    from pathlib import Path

    assert not Path(seen).exists()
    # renderer notes stay empty on success
    audit = result["refolio_audit"]
    assert audit["telemetry"]["strategy_notes"] == []
    assert audit["fallback_to_source"] is False


def test_renderer_degradation_records_note_but_repairs(monkeypatch: pytest.MonkeyPatch) -> None:
    import refolio.service.renderer as renderer_module

    monkeypatch.setattr(renderer_module, "detect_renderer", lambda *, use_cache=True: None)
    app = _make_app(renderer=None)
    client = TestClient(app)
    task = _submit(client)
    result = client.get(f"/v1/result/{task['task_id']}").json()
    assert result["status"] == "success"
    notes = result["refolio_audit"]["telemetry"]["strategy_notes"]
    assert len(notes) == 1
    assert notes[0].startswith("page image skipped: no PDF renderer available")


# ----------------------------------------------------------------------
# bounded TaskStore
# ----------------------------------------------------------------------
class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_task_store_evicts_finished_tasks_at_capacity() -> None:
    clock = FakeClock()
    store = TaskStore(max_tasks=2, now=clock)
    t1 = store.create()
    clock.now += 1.0
    t2 = store.create()
    store.set_status(t1, "success")
    store.set_status(t2, "success")
    t3 = store.create()
    assert store.get(t1.task_id) is None  # oldest finished evicted
    assert store.get(t2.task_id) is not None
    assert store.get(t3.task_id) is not None


def test_task_store_protects_running_tasks() -> None:
    store = TaskStore(max_tasks=2)
    running, finished = store.create(), store.create()
    store.set_status(running, "started")
    store.set_status(finished, "success")
    t3 = store.create()
    assert store.get(running.task_id) is not None  # active task never evicted
    assert store.get(finished.task_id) is None
    assert store.get(t3.task_id) is not None


def test_task_store_all_active_raises_full() -> None:
    store = TaskStore(max_tasks=2)
    t1, t2 = store.create(), store.create()
    store.set_status(t1, "started")
    store.set_status(t2, "started")
    with pytest.raises(TaskStoreFullError):
        store.create()
    assert store.size() == 2


def test_task_store_ttl_expiry() -> None:
    clock = FakeClock()
    store = TaskStore(max_tasks=8, task_ttl_seconds=60.0, now=clock)
    finished = store.create()
    store.set_status(finished, "success")
    clock.now += 30.0
    assert store.get(finished.task_id) is not None  # not yet expired
    clock.now += 31.0  # past the TTL
    assert store.get(finished.task_id) is None  # lazily expired on access
    running = store.create()
    store.set_status(running, "started")
    clock.now += 10_000.0
    # tasks still running never expire (finished_at is None)
    assert store.get(running.task_id) is not None


def test_task_store_purges_expired_on_create() -> None:
    clock = FakeClock()
    store = TaskStore(max_tasks=8, task_ttl_seconds=10.0, now=clock)
    old = store.create()
    store.set_status(old, "failure")
    clock.now += 11.0
    store.create()
    assert store.get(old.task_id) is None
    assert store.size() == 1


def test_store_full_maps_to_503(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _make_app(max_tasks=1)
    store = app.state.task_store

    def raise_full() -> Any:
        raise TaskStoreFullError("task store full")

    monkeypatch.setattr(store, "create", raise_full)
    client = TestClient(app)
    response = client.post(
        "/v1/convert/file/async",
        files={"files": ("page.pdf", b"%PDF-1.4 fake bytes", "application/pdf")},
        data={"to_formats": "json"},
    )
    assert response.status_code == 503
    assert "task store full" in response.json()["detail"]


def test_create_app_validates_bounds() -> None:
    with pytest.raises(ValueError, match="max_workers"):
        _make_app(max_workers=0)
    with pytest.raises(ValueError, match="max_tasks"):
        _make_app(max_tasks=0)
    with pytest.raises(ValueError, match="task_ttl_seconds"):
        _make_app(task_ttl_seconds=0)
    with pytest.raises(ValueError, match="render_dpi"):
        _make_app(render_dpi=0)
    with pytest.raises(ValueError, match="max_tasks"):
        TaskStore(max_tasks=0)
    with pytest.raises(ValueError, match="task_ttl_seconds"):
        TaskStore(task_ttl_seconds=0)


# ----------------------------------------------------------------------
# fallback_to_source_on_repair_error
# ----------------------------------------------------------------------
def test_repair_rejection_fails_task_without_fallback() -> None:
    app = _make_app(strategy=MissingTargetStrategy(), fallback_to_source_on_repair_error=False)
    client = TestClient(app)
    task = _submit(client)
    result = client.get(f"/v1/result/{task['task_id']}").json()
    assert result["status"] == "failure"
    assert result["errors"][0]["kind"] in ("invariant", "patch")


def test_repair_rejection_falls_back_to_source() -> None:
    backend = StubParseBackend(DOC)
    app = _make_app(
        backend=backend,
        strategy=MissingTargetStrategy(),
        fallback_to_source_on_repair_error=True,
    )
    client = TestClient(app)
    task = _submit(client)
    result = client.get(f"/v1/result/{task['task_id']}").json()
    assert result["status"] == "success"
    # the source (unrepaired) document rides through untouched
    assert result["document"]["json_content"] == DOC
    audit = result["refolio_audit"]
    assert audit["fallback_to_source"] is True
    assert audit["accepted"] is False
    assert audit.get("fallback_reason")
    # the reason is sanitized and conflict-derived
    assert "invalid_target" in audit["fallback_reason"] or "conflict" in audit["fallback_reason"]


def test_strategy_exception_fails_task_without_fallback() -> None:
    app = _make_app(strategy=ExplodingStrategy())
    client = TestClient(app)
    task = _submit(client)
    result = client.get(f"/v1/result/{task['task_id']}").json()
    assert result["status"] == "failure"
    assert result["errors"][0]["kind"] == "internal"
    assert "strategy exploded" in result["errors"][0]["message"]


def test_strategy_exception_falls_back_to_source() -> None:
    app = _make_app(strategy=ExplodingStrategy(), fallback_to_source_on_repair_error=True)
    client = TestClient(app)
    task = _submit(client)
    result = client.get(f"/v1/result/{task['task_id']}").json()
    assert result["status"] == "success"
    assert result["document"]["json_content"] == DOC
    audit = result["refolio_audit"]
    assert audit["fallback_to_source"] is True
    assert "strategy exploded" in audit["fallback_reason"]
    assert isinstance(audit["notes"], list)


def test_backend_failure_maps_to_task_failure_kind() -> None:
    backend = StubParseBackend(DOC, fail=True)
    app = _make_app(backend=backend)
    client = TestClient(app)
    task = _submit(client)
    result = client.get(f"/v1/result/{task['task_id']}").json()
    assert result["status"] == "failure"
    assert result["errors"][0]["kind"] == "internal"


def test_backend_error_does_not_fallback_even_when_enabled() -> None:
    """Backend (parse) failures stay failures — there is no source to fall back to."""
    from refolio.service.backends import UpstreamTaskFailureError

    class FailingBackend:
        def convert(self, payload: bytes, filename: str) -> dict[str, Any]:
            raise UpstreamTaskFailureError("upstream task failed: conversion boom")

    app = create_app(
        parse_backend=FailingBackend(),
        inline=True,
        fallback_to_source_on_repair_error=True,
    )
    client = TestClient(app)
    task = _submit(client)
    result = client.get(f"/v1/result/{task['task_id']}").json()
    assert result["status"] == "failure"
    assert result["errors"][0]["kind"] == "upstream"
    assert result["errors"][0]["message"] == "upstream task failed: conversion boom"


# ----------------------------------------------------------------------
# Readeva consumer validation over HTTP outputs
# ----------------------------------------------------------------------
def test_success_output_passes_readeva_consumer() -> None:
    app = _make_app()
    client = TestClient(app)
    task = _submit(client)
    result = client.get(f"/v1/result/{task['task_id']}").json()
    blocks = normalize_docling_document(result["document"]["json_content"], page_no=1)["blocks"]
    kinds = [block["kind"] for block in blocks]
    assert kinds[0] == "heading"
    assert "list" in kinds and "table" in kinds and "image" in kinds


def test_fallback_output_passes_readeva_consumer() -> None:
    app = _make_app(strategy=ExplodingStrategy(), fallback_to_source_on_repair_error=True)
    client = TestClient(app)
    task = _submit(client)
    result = client.get(f"/v1/result/{task['task_id']}").json()
    blocks = normalize_docling_document(result["document"]["json_content"], page_no=1)["blocks"]
    assert blocks  # the source document is still fully consumable


def test_audit_is_json_serializable() -> None:
    app = _make_app(renderer=StubRenderer())
    client = TestClient(app)
    task = _submit(client)
    result = client.get(f"/v1/result/{task['task_id']}").json()
    # round-trips through JSON without loss (the HTTP layer will encode it)
    encoded = json.dumps(result["refolio_audit"])
    assert json.loads(encoded)["accepted"] is True
