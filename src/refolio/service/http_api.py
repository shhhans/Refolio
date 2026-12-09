"""docling-serve compatible HTTP facade (production hardening, slice #4).

Wire protocol consumed by Readeva ``server/docling.js``:

- ``POST /v1/convert/file/async``   submit (multipart ``files`` plus the
  docling-serve form fields ``to_formats``/``image_export_mode``/``do_ocr``
  Readeva sends; any other extra multipart field is ignored — never a 422) →
  ``{task_id, task_status, task_position, task_meta}``
- ``GET  /v1/status/poll/{task_id}`` → ``{task_id, task_status, ...}`` with
  ``task_status`` in ``pending|started|success|failure``
- ``GET  /v1/result/{task_id}``     → ``{document: {md_content, json_content},
  status, errors}``

Hardening in this slice:

- submit-time input validation: an empty payload or one that does not start
  with the ``%PDF-`` magic bytes is rejected with HTTP 400 before it can
  reach the parse queue;
- a bounded, thread-safe :class:`TaskStore` (``max_tasks`` capacity,
  ``task_ttl_seconds`` expiry for finished tasks, active tasks protected)
  so a long-running service cannot leak memory;
- the single-page render (``page.png``) is produced per task and passed to
  the repair pipeline as ``page_image_path``; it is always cleaned up and a
  render failure degrades gracefully into the audit notes;
- ``fallback_to_source_on_repair_error`` (default off) returns the source
  DoclingDocument with ``refolio_audit.fallback_to_source=True`` when the
  repair stage is rejected by the hard invariants or raises.

Both the parse backend (whatever turns page bytes into a DoclingDocument)
and the repair strategy are injected; this layer holds no inference logic.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from refolio.core.audit import Conflict, ModelTelemetry
from refolio.core.errors import RefolioError
from refolio.core.hashing import sha256_of_json
from refolio.core.run_config import RunConfig, StrategySpec
from refolio.service.backends import (
    TASK_STATUSES,
    LocalDoclingError,
    ParseBackend,
    ParseBackendError,
    UpstreamParseError,
    sanitize_error_text,
)
from refolio.service.pipeline import RepairRunResult, run_repair
from refolio.service.renderer import PageRenderer, render_page_image_context
from refolio.strategy.base import RepairStrategy
from refolio.strategy.noop import NoOpStrategy

__all__ = [
    "TASK_STATUSES",
    "ParseBackend",
    "TaskStore",
    "TaskStoreFullError",
    "create_app",
]


class TaskStoreFullError(RuntimeError):
    """The bounded task store cannot accept a new task (all slots active)."""


@dataclass
class _Task:
    task_id: str
    created_at: float
    status: str = "pending"
    json_content: dict[str, Any] | None = None
    errors: list[dict[str, str]] = field(default_factory=list)
    audit: dict[str, Any] | None = None
    finished_at: float | None = None

    def detail(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_status": self.status,
            "task_position": 0,
            "task_meta": None,
        }


class TaskStore:
    """Thread-safe bounded in-memory task table (no persistence).

    Memory safety policy: finished tasks expire after ``task_ttl_seconds``
    (checked on access and on each submit). When ``max_tasks`` entries would
    be exceeded, the store evicts expired tasks first, then finished tasks
    (oldest first). **Active tasks — both ``pending`` and ``started`` — are
    never evicted**: a submit that finds no evictable task fails fast with
    :class:`TaskStoreFullError` (mapped to HTTP 503), so an already accepted
    task can always be polled to completion and never silently 404s.
    """

    def __init__(
        self,
        *,
        max_tasks: int = 128,
        task_ttl_seconds: float = 3600.0,
        now: Callable[[], float] | None = None,
    ) -> None:
        if max_tasks < 1:
            raise ValueError("max_tasks must be >= 1")
        if task_ttl_seconds <= 0:
            raise ValueError("task_ttl_seconds must be > 0")
        self._max_tasks = max_tasks
        self._task_ttl_seconds = task_ttl_seconds
        self._now = now if now is not None else time.monotonic
        self._tasks: dict[str, _Task] = {}
        self._lock = threading.Lock()

    def create(self) -> _Task:
        task = _Task(task_id=uuid.uuid4().hex, created_at=self._now())
        with self._lock:
            self._purge_expired()
            self._evict_over_capacity()
            self._tasks[task.task_id] = task
        return task

    def get(self, task_id: str) -> _Task | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None and self._expired(task):
                del self._tasks[task_id]
                return None
            return task

    def set_status(self, task: _Task, status: str) -> None:
        """Record a status transition (finished timestamps drive TTL expiry)."""
        if status not in TASK_STATUSES:
            raise ValueError(f"unknown task status {status!r}")
        with self._lock:
            task.status = status
            if status in ("success", "failure"):
                task.finished_at = self._now()

    def size(self) -> int:
        with self._lock:
            return len(self._tasks)

    # -- internals (lock held) ------------------------------------------
    def _expired(self, task: _Task) -> bool:
        return (
            task.finished_at is not None
            and self._now() - task.finished_at > self._task_ttl_seconds
        )

    def _purge_expired(self) -> None:
        expired = [task_id for task_id, task in self._tasks.items() if self._expired(task)]
        for task_id in expired:
            del self._tasks[task_id]

    def _evict_over_capacity(self) -> None:
        """Evict only expired or finished tasks; active tasks are protected."""
        while len(self._tasks) >= self._max_tasks:
            victim = self._oldest(lambda t: t.finished_at is not None)
            if victim is None:
                raise TaskStoreFullError(
                    f"task store full ({self._max_tasks} tasks; "
                    "no expired or finished task to evict, active tasks are protected)"
                )
            del self._tasks[victim]

    def _oldest(self, predicate: Callable[[_Task], bool]) -> str | None:
        """Oldest matching task (ties broken by insertion order)."""
        best: str | None = None
        best_key: float | None = None
        for task_id, task in self._tasks.items():
            if not predicate(task):
                continue
            if best_key is None or task.created_at < best_key:
                best_key = task.created_at
                best = task_id
        return best


def _conflict_reason(conflicts: list[Conflict]) -> str:
    return "; ".join(f"{conflict.kind}: {conflict.message}" for conflict in conflicts)


def create_app(
    *,
    parse_backend: ParseBackend,
    strategy: RepairStrategy | None = None,
    config: RunConfig | None = None,
    inline: bool = False,
    renderer: PageRenderer | None = None,
    render_dpi: int = 150,
    max_workers: int = 2,
    max_tasks: int = 128,
    task_ttl_seconds: float = 3600.0,
    fallback_to_source_on_repair_error: bool = False,
) -> FastAPI:
    """Build the Refolio HTTP app.

    ``inline=True`` runs conversion synchronously inside the submit request
    (used by tests for determinism); production keeps the async task flow.
    ``renderer`` pins the page renderer (tests inject stubs); ``None`` means
    auto-detect the locally installed PDF library. ``max_workers`` bounds the
    conversion thread pool; ``max_tasks``/``task_ttl_seconds`` bound the task
    store. ``fallback_to_source_on_repair_error`` (default off) returns the
    source document instead of failing when the repair stage is rejected.
    """
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")
    if render_dpi <= 0:
        raise ValueError("render_dpi must be > 0")
    if max_tasks < 1:
        raise ValueError("max_tasks must be >= 1")
    if task_ttl_seconds <= 0:
        raise ValueError("task_ttl_seconds must be > 0")
    store = TaskStore(max_tasks=max_tasks, task_ttl_seconds=task_ttl_seconds)
    active_strategy: RepairStrategy = strategy or NoOpStrategy()
    active_config = config or RunConfig(strategy=StrategySpec(name=active_strategy.name))
    executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="refolio")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        executor.shutdown(wait=False, cancel_futures=True)
        close = getattr(parse_backend, "close", None)
        if callable(close):
            close()

    app = FastAPI(title="Refolio Service", version="0.1.0", lifespan=lifespan)
    app.state.task_store = store
    app.state.parse_backend = parse_backend

    def _fail(task: _Task, kind: str, message: str) -> None:
        task.errors = [{"kind": kind, "message": message}]
        store.set_status(task, "failure")

    def _fail_parse(task: _Task, exc: ParseBackendError) -> None:
        if isinstance(exc, UpstreamParseError):
            kind = "upstream"
        elif isinstance(exc, LocalDoclingError):
            kind = "conversion"
        else:
            kind = "parse"
        _fail(task, kind, str(exc))

    def _fallback_success(task: _Task, source_doc: dict[str, Any], audit: dict[str, Any]) -> None:
        task.json_content = source_doc
        task.audit = audit
        store.set_status(task, "success")

    def _fallback_from_exception(
        task: _Task, source_doc: dict[str, Any], exc: Exception, notes: list[str]
    ) -> None:
        """Fallback audit for a repair-stage exception.

        Same shape as the invariant-rejection fallback (a full AuditRecord
        dump plus ``fallback_to_source``/``fallback_reason``): hashes are
        computed from the fallback output (the source document) and
        ``invariant_report`` is ``None`` because the repair aborted before
        the invariants ever ran — nothing is fabricated.
        """
        telemetry = ModelTelemetry(strategy_notes=list(notes))
        _fallback_success(
            task,
            source_doc,
            {
                "run_id": uuid.uuid4().hex,
                "config_version": active_config.config_version,
                "config_hash": active_config.config_hash(),
                "input_hash": sha256_of_json(source_doc),
                "output_hash": sha256_of_json(source_doc),
                "accepted": False,
                "applied_patches": [],
                "rejected_patches": [],
                "conflicts": [],
                "invariant_report": None,
                "telemetry": telemetry.model_dump(mode="json"),
                "prompt_version": None,
                "fallback_to_source": True,
                "fallback_reason": sanitize_error_text(f"{type(exc).__name__}: {exc}"),
            },
        )

    def _finish_repair(
        task: _Task, source_doc: dict[str, Any], result: RepairRunResult, notes: list[str]
    ) -> None:
        audit = result.audit.model_dump(mode="json")
        audit["telemetry"]["strategy_notes"].extend(notes)
        if result.accepted and result.output_doc is not None:
            audit["fallback_to_source"] = False
            task.json_content = result.output_doc
            task.audit = audit
            store.set_status(task, "success")
            return
        if fallback_to_source_on_repair_error:
            reason = _conflict_reason(result.audit.conflicts) or "repair batch rejected"
            audit["accepted"] = False
            audit["fallback_to_source"] = True
            audit["fallback_reason"] = sanitize_error_text(reason)
            _fallback_success(task, source_doc, audit)
            return
        task.errors = [
            {
                "kind": "invariant" if conflict.kind == "invariant" else "patch",
                "message": conflict.message,
            }
            for conflict in result.audit.conflicts
        ] or [{"kind": "internal", "message": "repair batch rejected"}]
        store.set_status(task, "failure")

    def _run_task(task: _Task, payload: bytes, filename: str) -> None:
        store.set_status(task, "started")
        try:
            source_doc = parse_backend.convert(payload, filename)
        except ParseBackendError as exc:
            _fail_parse(task, exc)
            return
        except RefolioError as exc:
            _fail(task, "decode", str(exc))
            return
        except Exception as exc:
            _fail(task, "internal", str(exc))
            return
        notes: list[str] = []
        try:
            with render_page_image_context(
                payload, renderer=renderer, dpi=render_dpi, notes=notes
            ) as page_image:
                result = run_repair(
                    source_doc,
                    strategy=active_strategy,
                    config=active_config,
                    page_image_path=page_image,
                )
            # the finish stage itself must never strand the task in `started`
            _finish_repair(task, source_doc, result, notes)
        except RefolioError as exc:
            if fallback_to_source_on_repair_error:
                _fallback_from_exception(task, source_doc, exc, notes)
            else:
                _fail(task, "decode", str(exc))
            return
        except Exception as exc:
            if fallback_to_source_on_repair_error:
                _fallback_from_exception(task, source_doc, exc, notes)
            else:
                _fail(task, "internal", str(exc))
            return

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "refolio"}

    @app.post("/v1/convert/file/async")
    async def convert_file_async(
        files: list[UploadFile] = File(...),  # noqa: B008 - FastAPI injection pattern
        to_formats: list[str] | None = Form(None),  # noqa: B008 - accepted, docling-serve compat
        image_export_mode: str | None = Form(None),
        do_ocr: str | None = Form(None),
    ) -> dict[str, Any]:
        """Submit one single-page conversion task; returns a task id immediately.

        The docling-serve form fields are accepted and ignored (Refolio always
        repairs the structured JSON); any other extra multipart field is
        ignored outright, so clients can never trip a 422 on extra fields.
        """
        if not files:
            raise HTTPException(status_code=400, detail="no file provided")
        upload = files[0]
        payload = await upload.read()
        filename = upload.filename or "page.pdf"
        if not payload:
            raise HTTPException(status_code=400, detail="empty file: no PDF bytes received")
        if not payload.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="unsupported file: payload does not start with the %PDF- header",
            )
        try:
            task = store.create()
        except TaskStoreFullError as exc:
            raise HTTPException(status_code=503, detail="server busy: task store full") from exc
        if inline:
            _run_task(task, payload, filename)
        else:
            executor.submit(_run_task, task, payload, filename)
        return task.detail()

    @app.get("/v1/status/poll/{task_id}")
    def status_poll(task_id: str) -> dict[str, Any]:
        task = store.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="unknown task")
        return task.detail()

    @app.get("/v1/result/{task_id}")
    def fetch_result(task_id: str) -> dict[str, Any]:
        task = store.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="unknown task")
        if task.status not in ("success", "failure"):
            return {"document": {}, "status": task.status, "errors": []}
        if task.status == "failure":
            return {"document": {}, "status": "failure", "errors": task.errors}
        return {
            "document": {"md_content": "", "json_content": task.json_content},
            "status": "success",
            "errors": task.errors,
            # extra top-level key: Readeva only reads document.json_content / errors
            "refolio_audit": task.audit,
        }

    return app
