"""Physical one-way boundary: core and strategy must never import refolio.eval.

Enforced statically via AST scanning (catches lazy imports inside function
bodies too, since every import statement appears in the AST) and at runtime
via sys.modules after importing every package module.
"""

from __future__ import annotations

import ast
import importlib
import pkgutil
import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "refolio"

#: Modules allowed to import refolio.eval (nothing below core/strategy).
FORBIDDEN_PREFIXES = ("core", "strategy")


def _iter_python_files(subdir: str) -> list[Path]:
    base = SRC_ROOT / subdir
    return sorted(base.rglob("*.py"))


def _extract_refolio_eval_imports(path: Path) -> list[str]:
    """All textual forms of importing refolio.eval found in one module."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "refolio.eval" or alias.name.startswith("refolio.eval."):
                    hits.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            level = node.level or 0
            # absolute: from refolio.eval import x / from refolio.eval.base import x
            if module == "refolio.eval" or module.startswith("refolio.eval."):
                hits.append(f"from {module} import ... (line {node.lineno})")
                continue
            # relative: from ..eval import x (level 2 from inside refolio.core.x)
            if level >= 2:
                tail = module  # module after the dots
                if tail == "eval" or tail.startswith("eval."):
                    hits.append(f"from {'.' * level}{module} import ... (line {node.lineno})")
            # level-1 relative from refolio.strategy.base would be refolio.* sibling;
            # core/strategy files live at depth 1, so ..eval is the only eval form.
    return hits


@pytest.mark.parametrize("subdir", FORBIDDEN_PREFIXES)
def test_no_static_refolio_eval_imports(subdir: str) -> None:
    offenders: dict[str, list[str]] = {}
    for path in _iter_python_files(subdir):
        hits = _extract_refolio_eval_imports(path)
        if hits:
            offenders[str(path)] = hits
    assert not offenders, f"forbidden refolio.eval imports found: {offenders}"


def test_no_runtime_refolio_eval_import() -> None:
    """Importing every core/strategy module must not pull in refolio.eval."""
    saved = {name: mod for name, mod in sys.modules.items() if name.startswith("refolio")}
    for name, _mod in list(sys.modules.items()):
        if name.startswith("refolio"):
            del sys.modules[name]
    try:
        for subdir in FORBIDDEN_PREFIXES:
            package = f"refolio.{subdir}"
            importlib.import_module(package)
            for module_info in pkgutil.walk_packages(
                importlib.import_module(package).__path__, prefix=package + "."
            ):
                importlib.import_module(module_info.name)
        assert "refolio.eval" not in sys.modules, "core/strategy import chain pulled in refolio.eval"
    finally:
        for name in list(sys.modules):
            if name.startswith("refolio"):
                del sys.modules[name]
        sys.modules.update(saved)


def test_eval_may_import_core() -> None:
    """Sanity: the judge layer sits above the core and may use it."""
    import refolio.eval  # noqa: F401
    from refolio.eval.base import EvalCase

    case = EvalCase(case_id="c1", input_doc={"schema_name": "DoclingDocument"})
    assert case.case_id == "c1"


def test_service_layer_may_import_everything() -> None:
    import refolio.eval
    import refolio.service  # noqa: F401
