"""Parse backend tests: upstream docling-serve proxy + local docling backend.

All upstream interaction is exercised through ``httpx.MockTransport`` (zero
network) and the docling dependency through fake modules / a patched import
seam — CI never needs docling installed.
"""

from __future__ import annotations

import sys
import threading
import time
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

import httpx
import pytest

from refolio.service.backends import (
    LocalDoclingBackend,
    LocalDoclingConversionError,
    LocalDoclingUnavailableError,
    UpstreamConnectionError,
    UpstreamDoclingServeBackend,
    UpstreamInvalidResponseError,
    UpstreamInvalidURLError,
    UpstreamRequestError,
    UpstreamTaskFailureError,
    UpstreamTimeoutError,
    _import_docling,
    sanitize_error_text,
)
from tests.conftest import load_minimal_doc

DOC = load_minimal_doc()


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _make_backend(
    handler: Any,
    *,
    base_url: str = "http://upstream.test",
    poll_interval_seconds: float = 0.001,
    poll_timeout_seconds: float = 2.0,
    **kwargs: Any,
) -> UpstreamDoclingServeBackend:
    return UpstreamDoclingServeBackend(
        base_url,
        transport=httpx.MockTransport(handler),
        poll_interval_seconds=poll_interval_seconds,
        poll_timeout_seconds=poll_timeout_seconds,
        **kwargs,
    )


def _happy_path_handler(
    *,
    poll_statuses: list[str] | None = None,
    requests: list[httpx.Request] | None = None,
) -> Any:
    """Submit → queued poll statuses → success result carrying ``DOC``."""
    statuses = iter(poll_statuses or ["pending", "started", "success"])

    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        if request.method == "POST":
            return httpx.Response(200, json={"task_id": "t1", "task_status": "pending"})
        if "/v1/status/poll/" in request.url.path:
            status = next(statuses, "success")
            return httpx.Response(200, json={"task_id": "t1", "task_status": status})
        return httpx.Response(
            200,
            json={"document": {"md_content": "", "json_content": DOC}, "status": "success", "errors": []},
        )

    return handler


# ----------------------------------------------------------------------
# UpstreamDoclingServeBackend: happy path + wire shape
# ----------------------------------------------------------------------
def test_convert_extracts_json_content() -> None:
    backend = _make_backend(_happy_path_handler())
    assert backend.convert(b"%PDF-1.4 page", "page.pdf") == DOC
    backend.close()


def test_submit_forwards_multipart_file_and_form_fields() -> None:
    requests: list[httpx.Request] = []
    backend = _make_backend(_happy_path_handler(requests=requests))
    backend.convert(b"%PDF-1.4 page", "page.pdf")
    submit = requests[0]
    assert submit.method == "POST"
    assert submit.url.path == "/v1/convert/file/async"
    assert submit.headers["content-type"].startswith("multipart/form-data")
    body = submit.content
    assert b'name="files"; filename="page.pdf"' in body
    assert b"application/pdf" in body
    assert b'name="to_formats"\r\n\r\njson' in body
    assert b'name="image_export_mode"\r\n\r\nembedded' in body
    paths = [request.url.path for request in requests]
    assert "/v1/status/poll/t1" in paths
    assert "/v1/result/t1" in paths


def test_polls_until_terminal_status() -> None:
    backend = _make_backend(_happy_path_handler(poll_statuses=["pending", "pending", "started", "success"]))
    assert backend.convert(b"%PDF-1.4 page", "page.pdf") == DOC


# ----------------------------------------------------------------------
# UpstreamDoclingServeBackend: failure classification
# ----------------------------------------------------------------------
def test_task_failure_state_raises_with_compacted_reason() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"task_id": "t1"})
        if "/v1/status/poll/" in request.url.path:
            return httpx.Response(200, json={"task_id": "t1", "task_status": "failure"})
        return httpx.Response(
            200,
            json={"document": {}, "status": "failure", "errors": [{"kind": "conversion", "message": "boom"}]},
        )

    backend = _make_backend(handler)
    with pytest.raises(UpstreamTaskFailureError, match="conversion: boom"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")


def test_task_failure_with_unreadable_result_keeps_default_reason() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"task_id": "t1"})
        if "/v1/status/poll/" in request.url.path:
            return httpx.Response(200, json={"task_id": "t1", "task_status": "failure"})
        return httpx.Response(500, text="result endpoint exploded")

    backend = _make_backend(handler)
    with pytest.raises(UpstreamTaskFailureError, match="upstream task failed"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")


def test_poll_timeout_raises_upstream_timeout() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"task_id": "t1", "task_status": "started"})

    backend = _make_backend(handler, poll_interval_seconds=0.01, poll_timeout_seconds=0.05)
    with pytest.raises(UpstreamTimeoutError, match="timed out"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")


def test_connection_error_raises_upstream_connection_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    backend = _make_backend(handler)
    with pytest.raises(UpstreamConnectionError, match="unreachable"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")


def test_request_timeout_raises_upstream_timeout() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out")

    backend = _make_backend(handler)
    with pytest.raises(UpstreamTimeoutError, match="timed out"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")


def test_submit_http_error_raises_upstream_request_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal error")

    backend = _make_backend(handler)
    with pytest.raises(UpstreamRequestError, match="HTTP 500"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")


def test_poll_http_404_raises_upstream_request_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"task_id": "t1"})
        return httpx.Response(404, json={"detail": "unknown task"})

    backend = _make_backend(handler)
    with pytest.raises(UpstreamRequestError, match="HTTP 404"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")


# ----------------------------------------------------------------------
# UpstreamDoclingServeBackend: malformed responses
# ----------------------------------------------------------------------
def test_submit_response_missing_task_id() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"task_status": "pending"})

    backend = _make_backend(handler)
    with pytest.raises(UpstreamInvalidResponseError, match="missing task_id"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")


def test_submit_response_non_json_body() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>not json</html>")

    backend = _make_backend(handler)
    with pytest.raises(UpstreamInvalidResponseError, match="invalid JSON"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")


def test_poll_response_missing_task_status() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"task_id": "t1"})
        return httpx.Response(200, json={"task_id": "t1"})

    backend = _make_backend(handler)
    with pytest.raises(UpstreamInvalidResponseError, match="missing task_status"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")


def test_poll_response_unknown_status_fails_fast() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"task_id": "t1"})
        return httpx.Response(200, json={"task_id": "t1", "task_status": "weird"})

    backend = _make_backend(handler)
    with pytest.raises(UpstreamInvalidResponseError, match="unknown task_status"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")


def test_result_missing_document_json_content() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"task_id": "t1"})
        if "/v1/status/poll/" in request.url.path:
            return httpx.Response(200, json={"task_id": "t1", "task_status": "success"})
        return httpx.Response(200, json={"document": {}, "status": "success", "errors": []})

    backend = _make_backend(handler)
    with pytest.raises(UpstreamInvalidResponseError, match=r"missing document\.json_content"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")


def test_result_json_content_must_be_object() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"task_id": "t1"})
        if "/v1/status/poll/" in request.url.path:
            return httpx.Response(200, json={"task_id": "t1", "task_status": "success"})
        return httpx.Response(200, json={"document": {"json_content": [1, 2]}, "status": "success"})

    backend = _make_backend(handler)
    with pytest.raises(UpstreamInvalidResponseError, match=r"missing document\.json_content"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")


# ----------------------------------------------------------------------
# UpstreamDoclingServeBackend: credential hygiene
# ----------------------------------------------------------------------
def test_error_messages_are_sanitized() -> None:
    """URL userinfo, bearer tokens and configured header values never leak."""

    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            "cannot reach http://alice:sup3r-secret@upstream.test/v1/convert/file/async "
            "(Authorization: Bearer sk-tok123456)"
        )

    backend = _make_backend(
        handler,
        base_url="http://alice:sup3r-secret@upstream.test",
        headers={"Authorization": "Bearer sk-tok123456"},
    )
    with pytest.raises(UpstreamConnectionError) as exc_info:
        backend.convert(b"%PDF-1.4 page", "page.pdf")
    message = str(exc_info.value)
    assert "sup3r-secret" not in message
    assert "alice" not in message
    assert "sk-tok123456" not in message
    assert "upstream.test" in message
    assert "***" in message


def test_error_body_snippet_is_sanitized() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="auth rejected for Bearer sk-tok123456")

    backend = _make_backend(handler, headers={"Authorization": "Bearer sk-tok123456"})
    with pytest.raises(UpstreamRequestError) as exc_info:
        backend.convert(b"%PDF-1.4 page", "page.pdf")
    assert "sk-tok123456" not in str(exc_info.value)
    assert "Bearer ***" in str(exc_info.value)


def test_invalid_upstream_url_classified_and_sanitized() -> None:
    """A malformed URL/port raises UpstreamInvalidURLError with redacted userinfo."""

    def handler(_: httpx.Request) -> httpx.Response:  # pragma: no cover — never reached
        raise AssertionError("request should never reach a handler")

    backend = _make_backend(handler, base_url="http://user:secret@upstream.test:notaport")
    with pytest.raises(UpstreamInvalidURLError) as exc_info:
        backend.convert(b"%PDF-1.4 page", "page.pdf")
    message = str(exc_info.value)
    assert "secret" not in message
    assert "user:" not in message
    assert "upstream.test" in message
    assert "***" in message


def test_invalid_upstream_url_sanitizes_ipv6_form() -> None:
    def handler(_: httpx.Request) -> httpx.Response:  # pragma: no cover — never reached
        raise AssertionError("request should never reach a handler")

    backend = _make_backend(handler, base_url="http://alice:pw123@[::1:notaport")
    with pytest.raises(UpstreamInvalidURLError) as exc_info:
        backend.convert(b"%PDF-1.4 page", "page.pdf")
    message = str(exc_info.value)
    assert "pw123" not in message
    assert "alice" not in message
    assert "***" in message


def test_sanitize_error_text_structural_redactions() -> None:
    sanitized = sanitize_error_text(
        "POST https://user:pw@host.example/x?api_key=abc123&ok=1 with token=tok9 failing"
    )
    assert "user:pw@" not in sanitized
    assert "abc123" not in sanitized
    assert "tok9" not in sanitized
    assert "https://***@host.example/x?api_key=***&ok=1" in sanitized
    # longest-first explicit secret replacement
    assert sanitize_error_text("leak SHORT and SHORTER", ["SHORT", "SHORTER"]) == "leak *** and ***"


def test_backend_validates_timeouts() -> None:
    with pytest.raises(ValueError, match="poll_interval_seconds"):
        UpstreamDoclingServeBackend("http://upstream.test", poll_interval_seconds=0)
    with pytest.raises(ValueError, match="request_timeout_seconds"):
        UpstreamDoclingServeBackend("http://upstream.test", request_timeout_seconds=0)
    with pytest.raises(ValueError, match="poll_timeout_seconds"):
        UpstreamDoclingServeBackend("http://upstream.test", poll_timeout_seconds=0)


# ----------------------------------------------------------------------
# LocalDoclingBackend: fake docling modules
# ----------------------------------------------------------------------
class FakeConversionStatus(Enum):
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILURE = "failure"


class FakeInputFormat(Enum):
    PDF = "pdf"


class FakePipelineOptions:
    def __init__(self) -> None:
        self.generate_picture_images = False
        self.images_scale: float | None = None


class FakeFormatOption:
    def __init__(self, pipeline_options: Any = None) -> None:
        self.pipeline_options = pipeline_options


class FakeDocumentConverter:
    """Records construction and the path it was asked to convert."""

    constructed: ClassVar[list[FakeDocumentConverter]] = []
    converted: ClassVar[list[str]] = []
    payload_by_path: ClassVar[dict[str, bytes]] = {}
    behavior: ClassVar[Any] = None  # optional callable(path) -> result or raise

    def __init__(self, format_options: Any = None) -> None:
        self.format_options = format_options
        FakeDocumentConverter.constructed.append(self)

    def convert(self, path: str) -> Any:
        """Record the conversion (the temp PDF stays on disk; the backend's
        ``finally`` is what must delete it — the fake must not clean up)."""
        FakeDocumentConverter.converted.append(path)
        FakeDocumentConverter.payload_by_path[path] = _read_payload(path)
        if FakeDocumentConverter.behavior is not None:
            return FakeDocumentConverter.behavior(path)
        return SimpleNamespace(
            status=FakeConversionStatus.SUCCESS,
            document=SimpleNamespace(export_to_dict=lambda: DOC),
        )


def _read_payload(path: str) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


def _block_docling_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    """None entries make every ``import docling...`` raise ImportError."""
    for name in (
        "docling",
        "docling.datamodel",
        "docling.datamodel.base_models",
        "docling.datamodel.pipeline_options",
        "docling.document_converter",
    ):
        monkeypatch.setitem(sys.modules, name, None)


def _install_fake_docling(monkeypatch: pytest.MonkeyPatch) -> None:
    fake: Any = ModuleType("docling")
    datamodel: Any = ModuleType("docling.datamodel")
    base_models: Any = ModuleType("docling.datamodel.base_models")
    pipeline_options_mod: Any = ModuleType("docling.datamodel.pipeline_options")
    document_converter_mod: Any = ModuleType("docling.document_converter")
    base_models.ConversionStatus = FakeConversionStatus
    base_models.InputFormat = FakeInputFormat
    pipeline_options_mod.PdfPipelineOptions = FakePipelineOptions
    document_converter_mod.DocumentConverter = FakeDocumentConverter
    document_converter_mod.PdfFormatOption = FakeFormatOption
    monkeypatch.setitem(sys.modules, "docling", fake)
    monkeypatch.setitem(sys.modules, "docling.datamodel", datamodel)
    monkeypatch.setitem(sys.modules, "docling.datamodel.base_models", base_models)
    monkeypatch.setitem(sys.modules, "docling.datamodel.pipeline_options", pipeline_options_mod)
    monkeypatch.setitem(sys.modules, "docling.document_converter", document_converter_mod)
    FakeDocumentConverter.constructed = []
    FakeDocumentConverter.converted = []
    FakeDocumentConverter.payload_by_path = {}
    FakeDocumentConverter.behavior = None


@pytest.fixture()
def fake_docling(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_docling(monkeypatch)


def test_local_backend_success_and_temp_cleanup(fake_docling: None) -> None:
    backend = LocalDoclingBackend()
    result = backend.convert(b"%PDF-1.4 page bytes", "page.pdf")
    assert result == DOC
    assert len(FakeDocumentConverter.constructed) == 1
    assert len(FakeDocumentConverter.converted) == 1
    converted_path = FakeDocumentConverter.converted[0]
    assert FakeDocumentConverter.payload_by_path[converted_path] == b"%PDF-1.4 page bytes"
    # the temp .pdf existed while the converter ran and the backend's finally
    # (not the fake) removed it afterwards
    assert not Path(converted_path).exists()


def test_local_backend_pipeline_defaults(fake_docling: None) -> None:
    backend = LocalDoclingBackend()
    backend.convert(b"%PDF-1.4 page", "page.pdf")
    converter = FakeDocumentConverter.constructed[0]
    pdf_option = converter.format_options[FakeInputFormat.PDF]
    assert pdf_option.pipeline_options.generate_picture_images is True
    assert pdf_option.pipeline_options.images_scale == 2.0


def test_local_backend_temp_cleanup_on_exception(fake_docling: None) -> None:
    FakeDocumentConverter.behavior = lambda _path: (_ for _ in ()).throw(RuntimeError("pdfium exploded"))
    backend = LocalDoclingBackend()
    with pytest.raises(LocalDoclingConversionError, match="pdfium exploded"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")
    converted_path = FakeDocumentConverter.converted[0]
    assert not Path(converted_path).exists()


def test_local_backend_temp_cleanup_on_status_failure(fake_docling: None) -> None:
    FakeDocumentConverter.behavior = lambda _path: SimpleNamespace(
        status=FakeConversionStatus.FAILURE, document=None
    )
    backend = LocalDoclingBackend()
    with pytest.raises(LocalDoclingConversionError, match="FAILURE"):
        backend.convert(b"%PDF-1.4 page", "page.pdf")
    converted_path = FakeDocumentConverter.converted[0]
    assert not Path(converted_path).exists()


def test_local_backend_missing_docling_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_docling_imports(monkeypatch)
    backend = LocalDoclingBackend()
    with pytest.raises(LocalDoclingUnavailableError) as exc_info:
        backend.convert(b"%PDF-1.4 page", "page.pdf")
    message = str(exc_info.value)
    assert "refolio[local-docling]" in message
    assert "--backend upstream" in message


def test_local_backend_lazy_singleton_thread_safety(
    fake_docling: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent converts construct exactly one converter (double-checked lock)."""

    real_convert = FakeDocumentConverter.convert

    def slow_convert(self: FakeDocumentConverter, path: str) -> Any:
        time.sleep(0.02)  # widen the construction window
        return real_convert(self, path)

    monkeypatch.setattr(FakeDocumentConverter, "convert", slow_convert)
    backend = LocalDoclingBackend()
    results: list[dict[str, Any]] = []
    errors: list[Exception] = []

    def worker() -> None:
        try:
            results.append(backend.convert(b"%PDF-1.4 page", "page.pdf"))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert results == [DOC] * 8
    assert len(FakeDocumentConverter.constructed) == 1


def test_import_docling_seam_raises_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_docling_imports(monkeypatch)
    with pytest.raises(ImportError):
        _import_docling()
