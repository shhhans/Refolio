"""Parse backends: turn single-page PDF bytes into a DoclingDocument dict.

Two production backends behind one :class:`ParseBackend` protocol, plus a
typed error hierarchy so callers (and the HTTP layer) can classify failures
and redact credentials before anything reaches a task error payload:

- :class:`UpstreamDoclingServeBackend` proxies to a running ``docling-serve``
  compatible service — the exact wire protocol Readeva's
  ``server/docling.js`` consumes: ``POST /v1/convert/file/async`` (multipart)
  → poll ``GET /v1/status/poll/{task_id}`` → ``GET /v1/result/{task_id}``,
  extracting ``document.json_content``.
- :class:`LocalDoclingBackend` runs ``docling`` in-process (lazy singleton,
  thread-safe) with the same pipeline defaults Readeva's local service uses.

Every upstream-facing error message passes through
:func:`sanitize_error_text`: URL userinfo, bearer tokens, key-shaped query
parameters and explicitly configured header values are redacted before the
text can reach a task payload, a log line or an audit note.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from collections.abc import Iterable, Mapping
from contextlib import suppress
from typing import Any, NamedTuple, Protocol

import httpx

from refolio.core.errors import RefolioError

#: Statuses exactly as Readeva's poll loop expects them.
TASK_STATUSES = ("pending", "started", "success", "failure")

#: Terminal poll statuses.
_TERMINAL_STATUSES = ("success", "failure")

LOCAL_DOCLING_INSTALL_HINT = (
    "pip install 'refolio[local-docling]' (or: uv pip install 'refolio[local-docling]')"
)


# ----------------------------------------------------------------------
# Error hierarchy (typed so failures can be classified without string matches)
# ----------------------------------------------------------------------
class ParseBackendError(RefolioError):
    """Base class for all parse backend failures."""


class UpstreamParseError(ParseBackendError):
    """Base class for upstream docling-serve failures."""


class UpstreamConnectionError(UpstreamParseError):
    """The upstream service could not be reached."""


class UpstreamTimeoutError(UpstreamParseError):
    """A request to the upstream service timed out (request or poll budget)."""


class UpstreamRequestError(UpstreamParseError):
    """The upstream service answered with a non-2xx HTTP status."""


class UpstreamInvalidURLError(UpstreamParseError):
    """The configured upstream base URL/port is malformed (httpx.InvalidURL)."""


class UpstreamInvalidResponseError(UpstreamParseError):
    """The upstream service returned a malformed response body."""


class UpstreamTaskFailureError(UpstreamParseError):
    """The upstream conversion task reached the ``failure`` state."""


class LocalDoclingError(ParseBackendError):
    """Base class for in-process docling failures."""


class LocalDoclingUnavailableError(LocalDoclingError):
    """The optional ``docling`` dependency is not installed."""


class LocalDoclingConversionError(LocalDoclingError):
    """In-process docling conversion failed."""


# ----------------------------------------------------------------------
# Credential hygiene
# ----------------------------------------------------------------------
#: ``scheme://user:password@host`` — the userinfo segment is a secret.
_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)[^/@\s]+@")
#: ``Bearer <token>`` (case-insensitive).
_BEARER_RE = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+")
#: Key-shaped query parameters carry secrets.
_QUERY_SECRET_RE = re.compile(
    r"(?i)((?:[?&\s])(?:api_?key|access_?token|token|key|secret|password|passwd)=)[^&\s]+"
)


def sanitize_error_text(text: str, secrets: Iterable[str] = ()) -> str:
    """Redact credentials from an error message before it leaves the backend.

    Applies structural redaction (URL userinfo, bearer tokens, key-shaped
    query parameters) and then removes every explicitly configured secret
    value, longest first so a short value can never un-redact the tail of a
    longer one.
    """
    sanitized = _USERINFO_RE.sub(r"\1***@", text)
    sanitized = _BEARER_RE.sub(r"\1***", sanitized)
    sanitized = _QUERY_SECRET_RE.sub(r"\1***", sanitized)
    for value in sorted({s for s in secrets if s}, key=len, reverse=True):
        sanitized = sanitized.replace(value, "***")
    return sanitized


def _collect_secrets(base_url: str, headers: Mapping[str, str]) -> list[str]:
    """Every secret value that must never appear in an error message."""
    secrets: list[str] = []
    match = re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://([^/@\s]+)@", base_url)
    if match is not None:
        secrets.append(match.group(1))
    secrets.extend(value for value in headers.values() if isinstance(value, str) and value)
    # bearer tokens embedded inside header values are secrets on their own
    for value in list(secrets):
        secrets.extend(re.findall(r"(?i)bearer\s+([A-Za-z0-9._~+/=-]+)", value))
    return [secret for secret in secrets if secret]


# ----------------------------------------------------------------------
# Protocol
# ----------------------------------------------------------------------
class ParseBackend(Protocol):
    """A parse backend: page bytes → single-page DoclingDocument dict."""

    def convert(self, payload: bytes, filename: str) -> dict[str, Any]: ...


# ----------------------------------------------------------------------
# Upstream docling-serve proxy backend
# ----------------------------------------------------------------------
DEFAULT_POLL_INTERVAL_SECONDS = 0.5
DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
DEFAULT_POLL_TIMEOUT_SECONDS = 300.0


def _compact_error_reasons(errors: Any) -> list[str]:
    """Mirror Readeva's ``compactErrors``: best-effort reason extraction."""
    if not isinstance(errors, list) or not errors:
        return []
    reasons: list[str] = []
    for item in errors[:5]:
        if isinstance(item, str):
            reasons.append(item)
        elif isinstance(item, dict):
            kind = item.get("kind")
            message = item.get("message", item.get("error"))
            prefix = f"{kind}: " if isinstance(kind, str) and kind else ""
            if isinstance(message, str):
                reasons.append(prefix + message)
            else:
                reasons.append((prefix + json.dumps(item, ensure_ascii=False)).strip())
    return [reason for reason in reasons if reason]


class UpstreamDoclingServeBackend:
    """Forward page bytes to a remote docling-serve compatible service.

    The async wire protocol (verified against Readeva's client):

    1. ``POST /v1/convert/file/async`` — multipart ``files`` field plus the
       ``to_formats`` / ``image_export_mode`` form fields Readeva sends;
    2. poll ``GET /v1/status/poll/{task_id}`` every
       ``poll_interval_seconds`` until ``success``/``failure`` or the overall
       ``poll_timeout_seconds`` budget expires;
    3. ``GET /v1/result/{task_id}`` — extract ``document.json_content``
       (a JSON object) for the repair pipeline.

    ``headers`` carries optional credentials (e.g. ``Authorization``); their
    values are registered as secrets and redacted from every error message.
    """

    def __init__(
        self,
        base_url: str,
        *,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        poll_timeout_seconds: float = DEFAULT_POLL_TIMEOUT_SECONDS,
        headers: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be > 0")
        if request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be > 0")
        if poll_timeout_seconds <= 0:
            raise ValueError("poll_timeout_seconds must be > 0")
        self._base_url = base_url.rstrip("/")
        self._poll_interval_seconds = poll_interval_seconds
        self._poll_timeout_seconds = poll_timeout_seconds
        self._headers = dict(headers or {})
        self._secrets = _collect_secrets(base_url, self._headers)
        self._client = httpx.Client(
            headers=self._headers,
            timeout=httpx.Timeout(request_timeout_seconds),
            transport=transport,
        )

    def close(self) -> None:
        """Release the underlying HTTP connection pool."""
        self._client.close()

    def convert(self, payload: bytes, filename: str) -> dict[str, Any]:
        task_id = self._submit(payload, filename)
        self._await_task(task_id)
        return self._fetch_result(task_id)

    # -- wire steps -----------------------------------------------------
    def _request(self, method: str, url: str, *, context: str, **kwargs: Any) -> httpx.Response:
        """One upstream request with the full error classification + redaction.

        ``httpx.InvalidURL`` is not an ``httpx.HTTPError`` subclass but can
        carry the configured URL (userinfo included) in the raise path, so it
        is caught alongside it and sanitized before it can surface.
        """
        try:
            return self._client.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:
            raise UpstreamTimeoutError(
                self._sanitize(f"upstream {context} timed out: {exc}")
            ) from exc
        except httpx.InvalidURL as exc:
            raise UpstreamInvalidURLError(
                self._sanitize(f"invalid upstream URL {self._base_url!r}: {exc}")
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamConnectionError(
                self._sanitize(f"upstream unreachable ({context}): {exc}")
            ) from exc

    def _submit(self, payload: bytes, filename: str) -> str:
        url = f"{self._base_url}/v1/convert/file/async"
        response = self._request(
            "POST",
            url,
            context="submit",
            files={"files": (filename, payload, "application/pdf")},
            data={"to_formats": "json", "image_export_mode": "embedded"},
        )
        if response.status_code >= 400:
            raise UpstreamRequestError(
                self._sanitize(
                    "upstream submit failed: "
                    f"HTTP {response.status_code} {self._body_snippet(response)}"
                )
            )
        body = self._parse_json(response, "submit")
        task_id = body.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise UpstreamInvalidResponseError("upstream submit response missing task_id")
        return task_id

    def _await_task(self, task_id: str) -> None:
        poll_url = f"{self._base_url}/v1/status/poll/{task_id}"
        deadline = time.monotonic() + self._poll_timeout_seconds
        while True:
            time.sleep(self._poll_interval_seconds)
            if time.monotonic() >= deadline:
                raise UpstreamTimeoutError(
                    f"upstream parse timed out after {self._poll_timeout_seconds:g}s"
                )
            response = self._request("GET", poll_url, context="status poll")
            if response.status_code >= 400:
                raise UpstreamRequestError(
                    self._sanitize(
                        f"upstream status poll failed: HTTP {response.status_code} "
                        f"{self._body_snippet(response)}"
                    )
                )
            body = self._parse_json(response, "status poll")
            status = body.get("task_status")
            if not isinstance(status, str):
                raise UpstreamInvalidResponseError(
                    "upstream status poll response missing task_status"
                )
            if status not in TASK_STATUSES:
                raise UpstreamInvalidResponseError(
                    f"upstream status poll returned unknown task_status {status!r}"
                )
            if status in _TERMINAL_STATUSES:
                if status == "success":
                    return
                raise self._task_failure(task_id)

    def _fetch_result(self, task_id: str) -> dict[str, Any]:
        url = f"{self._base_url}/v1/result/{task_id}"
        response = self._request("GET", url, context="result fetch")
        if response.status_code >= 400:
            raise UpstreamRequestError(
                self._sanitize(
                    f"upstream result fetch failed: HTTP {response.status_code} "
                    f"{self._body_snippet(response)}"
                )
            )
        body = self._parse_json(response, "result")
        document = body.get("document")
        json_content = document.get("json_content") if isinstance(document, dict) else None
        if not isinstance(json_content, dict):
            raise UpstreamInvalidResponseError("upstream result missing document.json_content")
        return json_content

    def _task_failure(self, task_id: str) -> UpstreamTaskFailureError:
        """Best-effort reason extraction (Readeva keeps the default on any error)."""
        reason = "upstream task failed"
        try:
            response = self._client.get(f"{self._base_url}/v1/result/{task_id}")
            if response.status_code < 400:
                reasons = _compact_error_reasons(self._parse_json(response, "result").get("errors"))
                if reasons:
                    reason = reasons[0]
        except Exception:
            pass
        return UpstreamTaskFailureError(self._sanitize(reason))

    # -- helpers --------------------------------------------------------
    def _sanitize(self, text: str) -> str:
        return sanitize_error_text(text, self._secrets)

    @staticmethod
    def _body_snippet(response: httpx.Response) -> str:
        return response.text[:300]

    @staticmethod
    def _parse_json(response: httpx.Response, context: str) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError as exc:
            raise UpstreamInvalidResponseError(
                f"upstream {context} returned invalid JSON: {exc}"
            ) from exc
        if not isinstance(body, dict):
            raise UpstreamInvalidResponseError(
                f"upstream {context} returned a non-object JSON body"
            )
        return body


# ----------------------------------------------------------------------
# Local in-process docling backend
# ----------------------------------------------------------------------
class _DoclingImports(NamedTuple):
    """Lazily imported docling symbols (``Any``-typed optional dependency)."""

    document_converter: Any
    pdf_pipeline_options: Any
    pdf_format_option: Any
    conversion_status: Any
    input_format: Any


def _import_docling() -> _DoclingImports:
    """Single import seam for the optional ``docling`` dependency."""
    from docling.datamodel.base_models import ConversionStatus, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    return _DoclingImports(
        document_converter=DocumentConverter,
        pdf_pipeline_options=PdfPipelineOptions,
        pdf_format_option=PdfFormatOption,
        conversion_status=ConversionStatus,
        input_format=InputFormat,
    )


def _build_converter() -> tuple[Any, frozenset[Any]]:
    """Construct the shared DocumentConverter (Readeva's local defaults)."""
    imports = _import_docling()
    pipeline_options = imports.pdf_pipeline_options()
    # Embedded picture data URIs ride along with the DoclingDocument (same
    # defaults Readeva's local docling_service uses).
    pipeline_options.generate_picture_images = True
    pipeline_options.images_scale = 2.0
    converter = imports.document_converter(
        format_options={
            imports.input_format.PDF: imports.pdf_format_option(
                pipeline_options=pipeline_options
            )
        }
    )
    success_statuses = frozenset(
        {imports.conversion_status.SUCCESS, imports.conversion_status.PARTIAL_SUCCESS}
    )
    return converter, success_statuses


class LocalDoclingBackend:
    """Run ``docling`` in-process (lazy, thread-safe singleton converter).

    Page bytes are written to a temporary ``.pdf`` file for the conversion;
    the file is removed in a ``finally`` block on every path (success,
    conversion failure, unexpected exception). When ``docling`` is missing
    the error explains how to install the optional extra.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._converter: Any | None = None
        self._success_statuses: frozenset[Any] | None = None

    def convert(self, payload: bytes, filename: str) -> dict[str, Any]:
        converter, success_statuses = self._get_converter()
        temp_path: str | None = None
        try:
            fd, temp_path = tempfile.mkstemp(prefix="refolio-local-", suffix=".pdf")
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
            result = converter.convert(temp_path)
            status = getattr(result, "status", None)
            if status not in success_statuses:
                raise LocalDoclingConversionError(f"docling conversion failed: {status}")
            converted: dict[str, Any] = result.document.export_to_dict()
            return converted
        except LocalDoclingError:
            raise
        except Exception as exc:
            raise LocalDoclingConversionError(
                f"docling conversion failed: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            if temp_path is not None:
                with suppress(OSError):
                    os.unlink(temp_path)

    def _get_converter(self) -> tuple[Any, frozenset[Any]]:
        """Double-checked-locking lazy singleton construction."""
        if self._converter is None:
            with self._lock:
                if self._converter is None:
                    try:
                        converter, statuses = _build_converter()
                    except ImportError as exc:
                        raise LocalDoclingUnavailableError(
                            "docling is not installed; install the optional extra "
                            f"({LOCAL_DOCLING_INSTALL_HINT}) or run with --backend upstream"
                        ) from exc
                    self._converter = converter
                    self._success_statuses = statuses
        assert self._converter is not None and self._success_statuses is not None
        return self._converter, self._success_statuses
