"""Renderer tests: detection, stub rendering, temp-file hygiene, degradation.

The renderer library is an optional dependency: CI runs these tests against
fake modules registered in ``sys.modules``, never against a real PDF library.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from refolio.service.renderer import (
    RENDER_INSTALL_HINT,
    FitzRenderer,
    Pypdfium2Renderer,
    clear_renderer_cache,
    detect_renderer,
    render_page_image_context,
)


class StubRenderer:
    """Writes a marker payload to the output path; optionally explodes."""

    name = "stub"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.rendered: list[Path] = []
        self.dpis: list[int] = []

    def render(self, payload: bytes, output_path: Path, *, dpi: int) -> None:
        if self.fail:
            raise RuntimeError("render exploded")
        self.rendered.append(output_path)
        self.dpis.append(dpi)
        output_path.write_bytes(payload + b"-png")


def _count_refolio_temps() -> int:
    import glob
    import tempfile

    pattern = Path(tempfile.gettempdir()) / "refolio-page-*.png"
    return len(glob.glob(str(pattern)))


# ----------------------------------------------------------------------
# context manager: success path
# ----------------------------------------------------------------------
def test_render_context_yields_path_and_cleans_up() -> None:
    renderer = StubRenderer()
    assert _count_refolio_temps() == 0
    with render_page_image_context(b"%PDF-1.4 page", renderer=renderer, dpi=200) as path:
        assert path is not None
        assert path.read_bytes() == b"%PDF-1.4 page-png"
        assert path.exists()
    assert not path.exists()
    assert renderer.dpis == [200]
    assert _count_refolio_temps() == 0


def test_render_context_cleans_up_when_body_raises() -> None:
    renderer = StubRenderer()
    notes: list[str] = []
    with pytest.raises(ValueError, match="repair exploded"), render_page_image_context(
        b"%PDF-1.4 page", renderer=renderer, notes=notes
    ) as path:
        assert path is not None
        raise ValueError("repair exploded")
    assert not path.exists()
    assert _count_refolio_temps() == 0


# ----------------------------------------------------------------------
# context manager: graceful degradation
# ----------------------------------------------------------------------
def test_missing_renderer_degrades_to_none_with_note(monkeypatch: pytest.MonkeyPatch) -> None:
    import refolio.service.renderer as renderer_module

    monkeypatch.setattr(renderer_module, "detect_renderer", lambda *, use_cache=True: None)
    notes: list[str] = []
    with render_page_image_context(b"%PDF-1.4 page", renderer=None, notes=notes) as path:
        assert path is None
    assert len(notes) == 1
    assert "page image skipped" in notes[0]
    assert RENDER_INSTALL_HINT.split(" ")[0] in notes[0]  # mentions the install command
    assert _count_refolio_temps() == 0


def test_render_failure_degrades_to_none_with_note() -> None:
    renderer = StubRenderer(fail=True)
    notes: list[str] = []
    with render_page_image_context(b"%PDF-1.4 page", renderer=renderer, notes=notes) as path:
        assert path is None
    assert notes == ["page image skipped: RuntimeError: render exploded"]
    assert _count_refolio_temps() == 0


def test_degradation_still_cleans_partially_written_file() -> None:
    class HalfRenderer(StubRenderer):
        def render(self, payload: bytes, output_path: Path, *, dpi: int) -> None:
            output_path.write_bytes(b"partial")  # then explode
            raise OSError("disk went away")

    notes: list[str] = []
    with render_page_image_context(b"%PDF-1.4 page", renderer=HalfRenderer(), notes=notes) as path:
        assert path is None
    assert "OSError" in notes[0]
    assert _count_refolio_temps() == 0


# ----------------------------------------------------------------------
# detection: pypdfium2 first, fitz fallback, caching
# ----------------------------------------------------------------------
def _install_fake_pypdfium2(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeBitmap:
        def to_pil(self) -> Any:
            return FakeImage()

    class FakePage:
        def render(self, scale: float) -> Any:
            self.scale = scale
            return FakeBitmap()

        def close(self) -> None:
            return None

    class FakeDocument:
        def __init__(self, payload: bytes) -> None:
            self.payload = payload

        def __getitem__(self, index: int) -> FakePage:
            assert index == 0
            return FakePage()

        def close(self) -> None:
            return None

    pdfium: Any = ModuleType("pypdfium2")
    pdfium.PdfDocument = FakeDocument
    pil: Any = ModuleType("PIL")
    pil_image: Any = ModuleType("PIL.Image")

    class FakeImage:
        def save(self, path: str, format: str | None = None) -> None:
            assert format == "PNG"
            Path(path).write_bytes(b"fake-png")

    pil_image.Image = FakeImage
    monkeypatch.setitem(sys.modules, "pypdfium2", pdfium)
    monkeypatch.setitem(sys.modules, "PIL", pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", pil_image)


def _install_fake_fitz(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakePixmap:
        def save(self, path: str) -> None:
            Path(path).write_bytes(b"fake-png")

    class FakePage:
        def get_pixmap(self, matrix: Any) -> FakePixmap:
            return FakePixmap()

    class FakeDocument:
        def __init__(self, stream: bytes, filetype: str) -> None:
            assert filetype == "pdf"

        def __getitem__(self, index: int) -> FakePage:
            assert index == 0
            return FakePage()

        def __enter__(self) -> FakeDocument:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    fitz: Any = ModuleType("fitz")
    fitz.open = lambda stream, filetype: FakeDocument(stream, filetype)
    fitz.Matrix = lambda x, y: SimpleNamespace(x=x, y=y)
    monkeypatch.setitem(sys.modules, "fitz", fitz)


def test_detection_prefers_pypdfium2(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_renderer_cache()
    _install_fake_pypdfium2(monkeypatch)
    _install_fake_fitz(monkeypatch)
    renderer = detect_renderer(use_cache=False)
    assert isinstance(renderer, Pypdfium2Renderer)
    clear_renderer_cache()


def test_detection_falls_back_to_fitz(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_renderer_cache()
    # block the real pypdfium2 (installed locally) so the fitz path is taken
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    _install_fake_fitz(monkeypatch)
    renderer = detect_renderer(use_cache=False)
    assert isinstance(renderer, FitzRenderer)
    clear_renderer_cache()


def test_detection_returns_none_without_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_renderer_cache()
    for name in ("pypdfium2", "PIL", "PIL.Image", "fitz"):
        monkeypatch.setitem(sys.modules, name, None)
    assert detect_renderer(use_cache=False) is None
    clear_renderer_cache()


def test_detection_cache_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_renderer_cache()
    _install_fake_pypdfium2(monkeypatch)
    first = detect_renderer()
    assert isinstance(first, Pypdfium2Renderer)
    # cached: removing the fake module does not change the resolved renderer
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    assert detect_renderer() is first
    clear_renderer_cache()
    assert detect_renderer() is None
    clear_renderer_cache()


def test_uncached_detection_has_no_cache_side_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_renderer_cache()
    _install_fake_pypdfium2(monkeypatch)
    primed = detect_renderer()
    assert isinstance(primed, Pypdfium2Renderer)
    # a fresh probe that resolves differently must not disturb the cache
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    assert detect_renderer(use_cache=False) is None
    assert detect_renderer() is primed  # cache untouched by the uncached probe
    clear_renderer_cache()


def test_pypdfium2_render_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pypdfium2 implementation drives the fake module's full render path."""
    _install_fake_pypdfium2(monkeypatch)
    renderer = Pypdfium2Renderer()
    import os
    import tempfile

    fd, raw = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    out = Path(raw)
    out.write_bytes(b"")
    renderer.render(b"%PDF-1.4 page", out, dpi=150)
    assert out.read_bytes() == b"fake-png"
    out.unlink()


def test_fitz_render_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_fitz(monkeypatch)
    renderer = FitzRenderer()
    import os
    import tempfile

    fd, raw = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    out = Path(raw)
    renderer.render(b"%PDF-1.4 page", out, dpi=150)
    assert out.read_bytes() == b"fake-png"
    out.unlink()
