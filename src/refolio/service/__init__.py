"""Refolio service layer: docling-serve compatible HTTP facade + CLI.

Wire protocol alignment (consumed by Readeva ``server/docling.js``):

- ``POST /v1/convert/file/async``  multipart ``files`` field →
  ``{task_id, task_status, task_position, task_meta}``
- ``GET  /v1/status/poll/{task_id}`` → task status
  ``pending|started|success|failure``
- ``GET  /v1/result/{task_id}`` → ``{document: {md_content, json_content},
  status, errors}``

The parse backend and the repair strategy are injected through interfaces;
the HTTP layer never couples to a real Docling inference backend.
"""

from refolio.service.cli import main
from refolio.service.http_api import ParseBackend, create_app
from refolio.service.pipeline import RepairRunResult, run_repair

__all__ = ["ParseBackend", "RepairRunResult", "create_app", "main", "run_repair"]
