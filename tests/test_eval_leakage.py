"""Tests for the anti-leakage static self-check.

Covers: precise detection of injected dataset literals (file/line/fragment/
case_id), f-string constant fragments, docstrings, and — critically — zero
false positives against the *real* ``src/refolio/core`` and
``src/refolio/strategy`` trees for the synthetic fixture dataset.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from refolio.eval.dataset import load_dataset
from refolio.eval.leakage import (
    LEAKAGE_MIN_LITERAL_LEN,
    collect_dataset_literals,
    normalize_literal,
    run_leakage_check,
    scan_file_for_literals,
    scan_source_trees,
)
from tests.eval_fixtures import make_eval_dataset

REPO_SRC = Path(__file__).resolve().parents[1] / "src" / "refolio"


def test_dataset_literal_extraction(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    literals = collect_dataset_literals(dataset)
    # distinctive strings from gold and source are extracted
    assert "Orange juice with ice cubes" in literals
    assert "Pour the orange juice into the glass" in literals
    assert "Add two fresh ice cubes to the glass" in literals
    assert "Hamburger Menu Icon" in literals
    # every literal carries its case id
    assert all(v == "case-1" for v in literals.values())
    # short strings never pass the length filter
    assert "Fleet Menu" not in literals
    assert "Cold Drinks" not in literals


def test_short_and_generic_literals_excluded(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    literals = collect_dataset_literals(dataset)
    for literal in literals:
        assert len(literal) >= LEAKAGE_MIN_LITERAL_LEN
        assert any(ch.isalpha() for ch in literal)
    # generic schema tokens never enter the literal set
    assert "schema_name" not in literals
    assert "DoclingDocument" not in literals


def test_normalize_literal_collapses_whitespace() -> None:
    assert normalize_literal("  a   b\tc  ") == "a b c"


def test_injected_literal_is_detected(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    literals = collect_dataset_literals(dataset)
    strategy_tree = tmp_path / "fake_src" / "refolio"
    (strategy_tree / "strategy").mkdir(parents=True)
    literal = next(lit for lit in literals if lit == "Orange juice with ice cubes")
    module = strategy_tree / "strategy" / "cheaty.py"
    module.write_text(
        f'A_HINT = "{literal}"\n\ndef pick():\n    return A_HINT\n',
        encoding="utf-8",
    )
    report = scan_source_trees(literals, src_root=tmp_path / "fake_src" / "refolio")
    assert not report.passed
    # the gold literal AND its >=16-char source prefix both match
    assert len(report.hits) >= 1
    assert all(h.file == str(module) and h.line == 1 for h in report.hits)
    assert all(h.case_id == "case-1" for h in report.hits)
    assert any(h.fragment == "Orange juice with ice cubes" for h in report.hits)


def test_fstring_fragment_is_detected(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    literals = collect_dataset_literals(dataset)
    tree = tmp_path / "fake_src" / "refolio"
    (tree / "core").mkdir(parents=True)
    module = tree / "core" / "leaky_fstring.py"
    module.write_text(
        "def hint(name: str) -> str:\n"
        '    return f"see {name} about Add two fresh ice cubes to the glass today"\n',
        encoding="utf-8",
    )
    report = scan_source_trees(literals, src_root=tmp_path / "fake_src" / "refolio")
    assert not report.passed
    assert any("Add two fresh ice cubes" in h.fragment for h in report.hits)


def test_docstring_is_detected(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    literals = collect_dataset_literals(dataset)
    tree = tmp_path / "fake_src" / "refolio"
    (tree / "strategy").mkdir(parents=True)
    module = tree / "strategy" / "leaky_docstring.py"
    module.write_text(
        'def step():\n    """Docs: always Add two fresh ice cubes to the glass."""\n'
        "    return None\n",
        encoding="utf-8",
    )
    report = scan_source_trees(literals, src_root=tmp_path / "fake_src" / "refolio")
    assert not report.passed
    assert any(h.line == 2 for h in report.hits)


def test_zero_false_positives_on_real_trees(tmp_path: Path) -> None:
    """The real core/strategy trees contain zero fixture-dataset literals."""
    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    report = scan_source_trees(collect_dataset_literals(dataset), src_root=REPO_SRC)
    assert report.passed, f"false positives: {report.hits}"
    assert len(report.scanned_files) >= 10  # core/* + strategy/*
    assert all("core" in f or "strategy" in f for f in report.scanned_files)


def test_clean_code_is_ignored(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    literals = collect_dataset_literals(dataset)
    tree = tmp_path / "fake_src" / "refolio"
    (tree / "strategy").mkdir(parents=True)
    (tree / "strategy" / "clean.py").write_text(
        'NAME = "noop"\n\n\ndef propose():\n    return []\n',
        encoding="utf-8",
    )
    report = scan_source_trees(literals, src_root=tmp_path / "fake_src" / "refolio")
    assert report.passed
    assert report.dataset_literal_count == len(literals)


def test_scan_file_reports_multiple_hits(tmp_path: Path) -> None:
    literals = {"Orange juice with ice cubes": "case-1", "Hamburger Menu Icon": "case-1"}
    module = tmp_path / "multi.py"
    module.write_text(
        'A = "Orange juice with ice cubes"\nB = "Hamburger Menu Icon here"\n',
        encoding="utf-8",
    )
    hits = scan_file_for_literals(module, literals)
    assert len(hits) == 2
    assert {h.line for h in hits} == {1, 2}


def test_run_leakage_check_end_to_end(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    report = run_leakage_check(dataset)
    assert report.passed
    assert report.dataset_literal_count > 0
    assert len(report.scanned_files) >= 10


# ----------------------------------------------------------------------
# dataset filename needles (issue #5 #2: block read-gold-by-name bypasses)
# ----------------------------------------------------------------------
def test_dataset_filename_needles_cover_dataset_contract_files() -> None:
    from refolio.eval.leakage import DATASET_FILENAME_NEEDLES, dataset_filename_literals

    assert "gold.page_ir.json" in DATASET_FILENAME_NEEDLES
    assert "source.docling.json" in DATASET_FILENAME_NEEDLES
    assert "manifest.json" in DATASET_FILENAME_NEEDLES
    assert "dataset.lock.json" in DATASET_FILENAME_NEEDLES
    literals = dataset_filename_literals()
    assert set(literals) == set(DATASET_FILENAME_NEEDLES)
    assert all(v == "(dataset-filename)" for v in literals.values())


def test_filename_needle_in_strategy_tree_is_blocked(tmp_path: Path) -> None:
    """A strategy that mentions gold/dataset filenames would be able to read
    answers straight from the dataset directory: it must be intercepted."""
    from refolio.eval.leakage import dataset_filename_literals, scan_source_trees

    tree = tmp_path / "refolio"
    (tree / "strategy").mkdir(parents=True)
    (tree / "strategy" / "by_name.py").write_text(
        'GOLD = "gold.page_ir.json"\nSOURCE = "source.docling.json"\n',
        encoding="utf-8",
    )
    report = scan_source_trees(dataset_filename_literals(), src_root=tree)
    assert not report.passed
    hit_files = {h.file for h in report.hits}
    assert str(tree / "strategy" / "by_name.py") in hit_files
    assert all(h.case_id == "(dataset-filename)" for h in report.hits)
    assert any(h.fragment == "gold.page_ir.json" for h in report.hits)


def test_filename_needles_zero_hits_on_real_trees() -> None:
    """The legitimate core/strategy trees never reference dataset filenames."""
    from refolio.eval.leakage import dataset_filename_literals, scan_source_trees

    report = scan_source_trees(dataset_filename_literals(), src_root=REPO_SRC)
    assert report.passed, f"false positives: {report.hits}"


def test_run_leakage_check_merges_filename_needles(tmp_path: Path) -> None:
    from refolio.eval.leakage import DATASET_FILENAME_NEEDLES, run_leakage_check

    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    report = run_leakage_check(dataset)
    assert report.passed
    assert report.dataset_literal_count >= len(DATASET_FILENAME_NEEDLES)


def test_runner_propagates_leakage_hits_to_every_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the leakage gate fails, every page's hard_gate_failures carries
    the per-hit detail lines (file:line + fragment), not a bare generic line."""
    from refolio.eval import runner as runner_module
    from refolio.eval.leakage import LeakageHit, LeakageReport

    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    hit = LeakageHit(
        file="src/refolio/strategy/cheat.py",
        line=7,
        case_id="case-1",
        fragment="Orange juice with ice cubes",
        code_literal="Orange juice with ice cubes",
    )
    failed = LeakageReport(
        passed=False,
        scanned_files=["cheat.py"],
        dataset_literal_count=1,
        hits=[hit],
    )
    monkeypatch.setattr(runner_module, "run_leakage_check", lambda _dataset: failed)
    report, _trace = runner_module.run_evaluation(dataset, strategy_name="noop")
    assert report.hard_gate_pass_rate == 0.0
    for page in report.per_page:
        assert page.quality_score == 0.0
        assert not page.hard_gate_passed
        assert page.hard_gate_failures == [
            "leakage hit in src/refolio/strategy/cheat.py:7 "
            "(case case-1): Orange juice with ice cubes"
        ]
    assert report.leakage_check.hits == [hit]


def test_cli_prints_leakage_hit_details(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #5 #1: the CLI terminal summary prints every leakage hit."""
    from refolio.eval import runner as runner_module
    from refolio.eval.leakage import LeakageHit, LeakageReport
    from refolio.service.cli import main

    root = make_eval_dataset(tmp_path)
    hit = LeakageHit(
        file="src/refolio/strategy/cheat.py",
        line=7,
        case_id="case-1",
        fragment="Orange juice with ice cubes",
        code_literal="Orange juice with ice cubes",
    )
    failed = LeakageReport(passed=False, scanned_files=["cheat.py"], hits=[hit])
    monkeypatch.setattr(runner_module, "run_leakage_check", lambda _dataset: failed)
    code = main(["eval", "run", "--dataset-dir", str(root)])
    assert code == 0
    out = capsys.readouterr().out
    assert "leakage hits:" in out
    assert "src/refolio/strategy/cheat.py:7" in out
    assert "(case case-1)" in out
    assert "Orange juice with ice cubes" in out
