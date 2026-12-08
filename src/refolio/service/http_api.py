"""docling-serve compatible HTTP facade (minimal slice #1 skeleton).

Wire protocol consumed by Readeva ``server/docling.js``:

- ``POST /v1/convert/file/async``   submit (multipart ``files``) →
  ``{task_id, task_status, task_position, task_meta}``
- ``GET  /v1/status/poll/{task_id}`` → ``{task_id, task_status, ...}`` with
  ``task_status`` in ``pending|started|success|failure``
- ``GET  /v1/result/{task_id}``     → ``{document: {md_content, json_content},
  status, errors}``

Both the parse backend (whatever turns page bytes into a DoclingDocument)
and the repair strategy are injected; this layer holds no inference logic.
On success the endpoint returns the *repaired* document produced by the
full Refolio pipeline (decode → strategy → atomic transaction → hard
invariants); NoOp strategy yields a faithful round trip of the parse.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

from fastapi import FastAPI, File, HTTPException, UploadFile

from refolio.core.errors import RefolioError
from refolio.core.run_config import RunConfig, StrategySpec
from refolio.service.pipeline import run_repair
from refolio.strategy.base import RepairStrategy
from refolio.strategy.noop import NoOpStrategy

#: Statuses exactly as Readeva's poll loop expects them.
TASK_STATUSES = ("pending", "started", "success", "failure")


class ParseBackend(Protocol):
    """A parse backend: page bytes → single-page DoclingDocument dict."""

    def convert(self, payload: bytes, filename: str) -> dict[str, Any]: ...


@dataclass
class _Task:
    task_id: str
    status: str = "started"
    json_content: dict[str, Any] | None = None
    errors: list[dict[str, str]] = field(default_factory=list)
    audit: dict[str, Any] | None = None

    def detail(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_status": self.status,
            "task_position": 0,
            "task_meta": None,
        }


class TaskStore:
    """In-memory task table (no persistence in slice #1)."""

    def __init__(self) -> None:
        self._tasks: dict[str, _Task] = {}
        self._lock = threading.Lock()

    def create(self) -> _Task:
        task = _Task(task_id=uuid.uuid4().hex)
        with self._lock:
            self._tasks[task.task_id] = task
        return task

    def get(self, task_id: str) -> _Task | None:
        with self._lock:
            return self._tasks.get(task_id)


def create_app(
    *,
    parse_backend: ParseBackend,
    strategy: RepairStrategy | None = None,
    config: RunConfig | None = None,
    inline: bool = False,
) -> FastAPI:
    """Build the Refolio HTTP app.

    ``inline=True`` runs conversion synchronously inside the submit request
    (used by tests for determinism); production keeps the async task flow.
    """
    active_strategy: RepairStrategy = strategy or NoOpStrategy()
    active_config = config or RunConfig(strategy=StrategySpec(name=active_strategy.name))
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="refolio")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="Refolio Service", version="0.1.0", lifespan=lifespan)
    store = TaskStore()

    def _run_task(task: _Task, payload: bytes, filename: str) -> None:
        try:
            source_doc = parse_backend.convert(payload, filename)
            result = run_repair(
                source_doc,
                strategy=active_strategy,
                config=active_config,
            )
            if result.accepted and result.output_doc is not None:
                task.json_content = result.output_doc
                task.audit = result.audit.model_dump(mode="json")
                task.status = "success"
                return
            task.status = "failure"
            task.errors = [
                {
                    "kind": "invariant" if c.kind == "invariant" else "patch",
                    "message": c.message,
                }
                for c in result.audit.conflicts
            ] or [{"kind": "internal", "message": "repair batch rejected"}]
        except RefolioError as exc:
            task.status = "failure"
            task.errors = [{"kind": "decode", "message": str(exc)}]
        except Exception as exc:
            task.status = "failure"
            task.errors = [{"kind": "internal", "message": str(exc)}]

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "refolio"}

    @app.post("/v1/convert/file/async")
    async def convert_file_async(
        files: list[UploadFile] = File(...),  # noqa: B008 - FastAPI injection pattern
    ) -> dict[str, Any]:
        """Submit a conversion task; returns immediately with a task id."""
        if not files:
            raise HTTPException(status_code=400, detail="no file provided")
        upload = files[0]
        payload = await upload.read()
        filename = upload.filename or "page.pdf"
        task = store.create()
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
