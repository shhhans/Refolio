"""Single-page PDF → ``page.png`` renderer (optional dependency, lazy import).

The renderer probes the locally installed PDF libraries (``pypdfium2`` first,
PyMuPDF's ``fitz`` second) lazily and caches the detection result. Rendering
is best-effort by contract: a missing library or a render failure must never
block the base repair flow. :func:`render_page_image_context` degrades to
``None`` instead and records a clear reason in the caller's notes list, which
the HTTP layer forwards into the run's audit notes. The temporary file is
always removed — on success, on render failure and when the caller's block
raises.
"""

from __future__ import annotations

import os
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol, runtime_checkable

DEFAULT_DPI = 150

RENDER_INSTALL_HINT = (
    "pip install 'refolio[render]' (pypdfium2) or 'refolio[render-mupdf]' (PyMuPDF)"
)


@runtime_checkable
class PageRenderer(Protocol):
    """Renders single-page PDF bytes to a PNG image file."""

    name: str

    def render(self, payload: bytes, output_path: Path, *, dpi: int) -> None:
        """Render ``payload`` (one-page PDF) into ``output_path`` as PNG."""
        ...


class Pypdfium2Renderer:
    """``pypdfium2`` + Pillow implementation (first detection preference)."""

    name = "pypdfium2"

    def render(self, payload: bytes, output_path: Path, *, dpi: int) -> None:
        import pypdfium2 as pdfium
        from PIL import Image  # noqa: F401 — Pillow must be present for to_pil()

        document = pdfium.PdfDocument(payload)
        try:
            page = document[0]
            try:
                bitmap = page.render(scale=dpi / 72)
                image = bitmap.to_pil()
                image.save(str(output_path), format="PNG")
            finally:
                page.close()
        finally:
            document.close()


class FitzRenderer:
    """PyMuPDF (``fitz``) implementation (fallback when pypdfium2 is absent)."""

    name = "pymupdf"

    def render(self, payload: bytes, output_path: Path, *, dpi: int) -> None:
        import fitz

        scale = dpi / 72
        with fitz.open(stream=payload, filetype="pdf") as document:
            page = document[0]
            pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
            pixmap.save(str(output_path))


# ----------------------------------------------------------------------
# Detection (lazy, cached, thread-safe)
# ----------------------------------------------------------------------
_detect_lock = threading.Lock()
_cached_renderer: PageRenderer | None = None
_cache_resolved = False


def _detect_renderer_uncached() -> PageRenderer | None:
    """Fresh import probes: pypdfium2 (+ Pillow) first, then PyMuPDF."""
    try:
        import PIL  # noqa: F401
        import pypdfium2  # noqa: F401
    except ImportError:
        pass
    else:
        return Pypdfium2Renderer()
    try:
        import fitz  # noqa: F401
    except ImportError:
        return None
    return FitzRenderer()


def detect_renderer(*, use_cache: bool = True) -> PageRenderer | None:
    """Return the locally available renderer, or ``None`` when none exists.

    ``use_cache=False`` performs a fresh probe **without touching the
    cache** — probing must never change what a later cached call resolves.
    """
    global _cached_renderer, _cache_resolved
    if not use_cache:
        return _detect_renderer_uncached()
    if _cache_resolved:
        return _cached_renderer
    with _detect_lock:
        if _cache_resolved:
            return _cached_renderer
        renderer = _detect_renderer_uncached()
        _cached_renderer = renderer
        _cache_resolved = True
        return renderer


def clear_renderer_cache() -> None:
    """Reset the detection cache (used by tests and after dependency installs)."""
    global _cached_renderer, _cache_resolved
    with _detect_lock:
        _cached_renderer = None
        _cache_resolved = False


# ----------------------------------------------------------------------
# Rendering context
# ----------------------------------------------------------------------
def _new_temp_png() -> Path:
    handle, raw_path = tempfile.mkstemp(prefix="refolio-page-", suffix=".png")
    os.close(handle)
    return Path(raw_path)


@contextmanager
def render_page_image_context(
    payload: bytes,
    *,
    dpi: int = DEFAULT_DPI,
    renderer: PageRenderer | None = None,
    notes: list[str] | None = None,
) -> Iterator[Path | None]:
    """Render ``payload`` to a temporary ``page.png`` for the block's duration.

    Yields the temp path inside the block and deletes it again on exit —
    on success, on render failure and when the block itself raises. When no
    renderer is available or rendering fails, yields ``None`` instead (the
    base repair flow is never blocked) and appends a clear, credential-free
    reason to ``notes``.
    """
    image_path: Path | None = None
    failure_note: str | None = None
    try:
        active = renderer if renderer is not None else detect_renderer()
        if active is None:
            failure_note = (
                f"page image skipped: no PDF renderer available (install {RENDER_INSTALL_HINT})"
            )
        else:
            image_path = _new_temp_png()
            active.render(payload, image_path, dpi=dpi)
    except Exception as exc:
        if image_path is not None:
            image_path.unlink(missing_ok=True)
            image_path = None
        failure_note = f"page image skipped: {type(exc).__name__}: {exc}"[:300]
    try:
        if notes is not None and failure_note is not None:
            notes.append(failure_note)
        yield image_path
    finally:
        if image_path is not None:
            image_path.unlink(missing_ok=True)
