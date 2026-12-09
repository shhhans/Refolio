"""Physical one-way boundary: core and strategy must never import refolio.eval
or refolio.autoresearch.

Enforced statically via AST scanning (catches lazy imports inside function
bodies too, since every import statement appears in the AST) and at runtime
via sys.modules after importing every package module. The scanner also
detects bypass forms — ``from refolio import eval``,
``importlib.import_module("refolio.eval")`` and
``__import__("refolio.eval")`` — and is self-tested below.

Dependency law (slice #5):

- ``refolio.core`` and ``refolio.strategy`` import nothing above them
  (never ``refolio.eval``, never ``refolio.autoresearch``);
- ``refolio.eval`` may import core + strategy;
- ``refolio.autoresearch`` may read-only import core + strategy + eval;
- ``refolio.service`` may import everything.
"""

from __future__ import annotations

import ast
import importlib
import pkgutil
import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "refolio"

#: Modules allowed to import the layers above (nothing below core/strategy).
FORBIDDEN_PREFIXES = ("core", "strategy")

#: The layers core/strategy must never reach (judge + experiment loop).
FORBIDDEN_TARGETS = ("refolio.eval", "refolio.autoresearch")


def _string_literal(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_forbidden_module(module: str) -> bool:
    return any(
        module == target or module.startswith(target + ".") for target in FORBIDDEN_TARGETS
    )


def _scan_call_imports(node: ast.Call) -> str | None:
    """Detect ``importlib.import_module("refolio.eval...")`` and
    ``__import__("refolio.eval...")`` with literal string arguments."""
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")
    if name not in ("import_module", "__import__") or not node.args:
        return None
    first = _string_literal(node.args[0])
    if first is not None and _is_forbidden_module(first):
        return f'{name}("{first}") (line {node.lineno})'
    return None


def extract_forbidden_imports(path: Path) -> list[str]:
    """All textual forms of importing a forbidden layer found in one module."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_forbidden_module(alias.name):
                    hits.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            level = node.level or 0
            if _is_forbidden_module(module):
                hits.append(f"from {module} import ... (line {node.lineno})")
                continue
            # from refolio import eval / from refolio import autoresearch
            if level == 0 and module == "refolio":
                for alias in node.names:
                    if alias.name in ("eval", "autoresearch"):
                        hits.append(f"from refolio import {alias.name} (line {node.lineno})")
            # from ..eval import x / from ..autoresearch import x (relative bypasses)
            if level >= 2 and (module == "eval" or module == "autoresearch"
                               or module.startswith("eval.") or module.startswith("autoresearch.")):
                hits.append(f"from {'.' * level}{module} import ... (line {node.lineno})")
            if level >= 2 and not module:
                for alias in node.names:
                    if alias.name in ("eval", "autoresearch"):
                        hits.append(f"from {'.' * level} import {alias.name} (line {node.lineno})")
        elif isinstance(node, ast.Call):
            hit = _scan_call_imports(node)
            if hit:
                hits.append(hit)
    return hits


# Backwards-compatible alias (the original slice #2 scanner name).
extract_forbidden_eval_imports = extract_forbidden_imports


def _iter_python_files(subdir: str) -> list[Path]:
    base = SRC_ROOT / subdir
    return sorted(base.rglob("*.py"))


@pytest.mark.parametrize("subdir", FORBIDDEN_PREFIXES)
def test_no_static_forbidden_layer_imports(subdir: str) -> None:
    offenders: dict[str, list[str]] = {}
    for path in _iter_python_files(subdir):
        hits = extract_forbidden_imports(path)
        if hits:
            offenders[str(path)] = hits
    assert not offenders, f"forbidden layer imports found: {offenders}"


def test_no_runtime_forbidden_layer_import() -> None:
    """Importing every core/strategy module must not pull in the judge or
    the autoresearch loop."""
    saved = {name: mod for name, mod in sys.modules.items() if name.startswith("refolio")}
    for name in list(sys.modules):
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
        assert "refolio.autoresearch" not in sys.modules, (
            "core/strategy import chain pulled in refolio.autoresearch"
        )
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


def test_autoresearch_may_import_core_strategy_and_eval() -> None:
    """Sanity: the loop reads the layers below it (one-way, read-only)."""
    import refolio.autoresearch
    import refolio.eval  # noqa: F401
    from refolio.autoresearch.surface_guard import check_surface  # noqa: F401
    from refolio.eval.dataset import load_dataset  # noqa: F401
    from refolio.strategy.registry import create_strategy  # noqa: F401


def test_service_layer_may_import_everything() -> None:
    import refolio.autoresearch
    import refolio.eval
    import refolio.service

    assert refolio.service.cli_autoresearch is not None
    assert refolio.autoresearch.LedgerRow is not None
    assert refolio.eval.load_dataset is not None


# ----------------------------------------------------------------------
# scanner self-tests: the detector must catch every bypass form
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import refolio.eval\n", "import refolio.eval"),
        ("import refolio.eval.base as e\n", "import refolio.eval.base"),
        ("from refolio.eval import EvalCase\n", "from refolio.eval import ..."),
        ("from refolio.eval.base import EvalCase\n", "from refolio.eval.base import ..."),
        ("from refolio import eval\n", "from refolio import eval"),
        ("from refolio import eval as reval\n", "from refolio import eval"),
        # inside refolio.core.x, '..' is refolio -> '..eval' is refolio.eval
        ("from ..eval import Scorer\n", "from ..eval import ..."),
        ("from .. import eval\n", "from .. import eval"),
        ('importlib.import_module("refolio.eval")\n', 'import_module("refolio.eval")'),
        ('importlib.import_module("refolio.eval.base")\n', 'import_module("refolio.eval.base")'),
        ('__import__("refolio.eval")\n', '__import__("refolio.eval")'),
        (
            "def lazy():\n    import refolio.eval\n    return eval\n",
            "import refolio.eval",
        ),
        # the same bypass forms against the autoresearch layer
        ("import refolio.autoresearch\n", "import refolio.autoresearch"),
        (
            "import refolio.autoresearch.loop as loop\n",
            "import refolio.autoresearch.loop",
        ),
        (
            "from refolio.autoresearch import surface_guard\n",
            "from refolio.autoresearch import ...",
        ),
        (
            "from refolio.autoresearch.ledger import LedgerRow\n",
            "from refolio.autoresearch.ledger import ...",
        ),
        ("from refolio import autoresearch\n", "from refolio import autoresearch"),
        ("from refolio import autoresearch as ar\n", "from refolio import autoresearch"),
        ("from ..autoresearch import loop\n", "from ..autoresearch import ..."),
        ("from .. import autoresearch\n", "from .. import autoresearch"),
        (
            'importlib.import_module("refolio.autoresearch")\n',
            'import_module("refolio.autoresearch")',
        ),
        ('__import__("refolio.autoresearch.loop")\n', '__import__("refolio.autoresearch.loop")'),
        (
            "def lazy():\n    import refolio.autoresearch\n    return ar\n",
            "import refolio.autoresearch",
        ),
    ],
)
def test_scanner_detects_bypass_forms(tmp_path: Path, source: str, expected: str) -> None:
    module = tmp_path / "mod.py"
    module.write_text(source, encoding="utf-8")
    hits = extract_forbidden_imports(module)
    assert hits, f"scanner missed the bypass in: {source!r}"
    assert any(hit.startswith(expected) for hit in hits), (hits, expected)


@pytest.mark.parametrize(
    "source",
    [
        "from refolio.core import page_ir\n",
        "from refolio.strategy.base import RepairStrategy\n",
        "import refolio.evaluator  # different package, not refolio.eval\n",
        "import refolio.autoresearcher  # different package, not refolio.autoresearch\n",
        "from refolio import core, strategy, service\n",
        "from refolio.service import cli_autoresearch\n",
        'importlib.import_module("refolio.service")\n',
        'x = __import__("refolio")\n',
        "import refolio\n",
    ],
)
def test_scanner_ignores_allowed_imports(tmp_path: Path, source: str) -> None:
    module = tmp_path / "mod.py"
    module.write_text(source, encoding="utf-8")
    assert extract_forbidden_imports(module) == []
