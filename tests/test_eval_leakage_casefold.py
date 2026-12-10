"""Case-insensitivity tests for the anti-leakage scan (R1 rework, blocker 1).

On case-insensitive filesystems (Windows/NTFS/macOS) a re-cased dataset
filename (``GOLD.PAGE_IR.JSON``) opens the very same gold file as the
canonical needle — so re-casing must never be a scan bypass.
"""

from __future__ import annotations

from pathlib import Path

from refolio.eval.leakage import (
    dataset_filename_literals,
    scan_file_for_literals,
    scan_source_trees,
)
from tests.eval_fixtures import make_eval_dataset

REPO_SRC = Path(__file__).resolve().parents[1] / "src" / "refolio"


def test_filename_needle_case_variants_are_blocked(tmp_path: Path) -> None:
    """Every case variant of a dataset filename needle is intercepted."""
    tree = tmp_path / "refolio"
    (tree / "strategy").mkdir(parents=True)
    module = tree / "strategy" / "case_bypass.py"
    module.write_text(
        'GOLD = "GOLD.PAGE_IR.JSON"\n'
        'SOURCE = "Source.Docling.Json"\n'
        'MANIFEST = "MANIFEST.JSON"\n'
        'LOCK = "DATASET.LOCK.JSON"\n'
        'MIXED = "Gold.Page_IR.Json"\n',
        encoding="utf-8",
    )
    report = scan_source_trees(dataset_filename_literals(), src_root=tree)
    assert not report.passed
    fragments = {h.fragment for h in report.hits}
    assert fragments == {
        "gold.page_ir.json",
        "source.docling.json",
        "manifest.json",
        "dataset.lock.json",
    }
    # reported fragments keep the canonical needle casing (diagnostics),
    # even though the offending code literal is upper-case
    assert all(h.case_id == "(dataset-filename)" for h in report.hits)


def test_content_literal_case_variant_is_blocked(tmp_path: Path) -> None:
    """Re-cased dataset TEXT literals are intercepted with the same rigor."""
    root = make_eval_dataset(tmp_path)
    from refolio.eval.dataset import load_dataset
    from refolio.eval.leakage import collect_dataset_literals

    literals = collect_dataset_literals(load_dataset(root))
    tree = tmp_path / "fake_src" / "refolio"
    (tree / "strategy").mkdir(parents=True)
    module = tree / "strategy" / "shouty_cheat.py"
    module.write_text(
        'A_HINT = "ORANGE JUICE WITH ICE CUBES"\n'
        'B_HINT = "pour The Orange Juice INTO the glass"\n',
        encoding="utf-8",
    )
    report = scan_source_trees(literals, src_root=tree)
    assert not report.passed
    # "ORANGE JUICE WITH ICE CUBES" also contains the >=16-char split
    # fragment "Orange juice with" (a separate source-document needle) —
    # every case-insensitive needle match is a hit
    assert {h.fragment for h in report.hits} == {
        "Orange juice with ice cubes",
        "Orange juice with",
        "Pour the orange juice into the glass",
    }


def test_scan_file_for_literals_is_case_insensitive_direct(tmp_path: Path) -> None:
    literals = {"gold.page_ir.json": "(dataset-filename)"}
    module = tmp_path / "mod.py"
    module.write_text('X = "gold.PAGE_ir.JSON"\n', encoding="utf-8")
    hits = scan_file_for_literals(module, literals)
    assert len(hits) == 1
    assert hits[0].fragment == "gold.page_ir.json"
    assert hits[0].code_literal == "gold.PAGE_ir.JSON"


def test_real_trees_still_clean_with_casefold_matching(tmp_path: Path) -> None:
    """Case-insensitive matching introduces no false positives on the real
    core/strategy trees (fixture dataset + filename needles)."""
    root = make_eval_dataset(tmp_path)
    from refolio.eval.dataset import load_dataset
    from refolio.eval.leakage import collect_dataset_literals, run_leakage_check

    literals = collect_dataset_literals(load_dataset(root))
    for name, case_id in dataset_filename_literals().items():
        literals.setdefault(name, case_id)
    report = scan_source_trees(literals, src_root=REPO_SRC)
    assert report.passed, f"false positives: {report.hits}"
    full_report = run_leakage_check(load_dataset(root))
    assert full_report.passed


def test_bytes_literal_bypass_is_blocked(tmp_path: Path) -> None:
    """b"GOLD.PAGE_IR.JSON" is scanned too (utf-8 decoded, same matching)."""
    tree = tmp_path / "refolio"
    (tree / "strategy").mkdir(parents=True)
    module = tree / "strategy" / "bytes_bypass.py"
    module.write_bytes(
        b'GOLD = b"GOLD.PAGE_IR.JSON"\n'
        b'NAME = b"source.docling.json"\n'
        b'PREFIX = b"gold" b".page_ir.json"\n',
    )
    report = scan_source_trees(dataset_filename_literals(), src_root=tree)
    assert not report.passed
    # two filename hits + the implicit bytes concat b"gold"+b".page_ir.json"
    # (a single bytes constant containing the needle)
    assert {h.fragment for h in report.hits} == {
        "gold.page_ir.json",
        "source.docling.json",
    }
    assert len(report.hits) == 3


def test_real_trees_clean_with_bytes_scanning(tmp_path: Path) -> None:
    """bytes scanning introduces no false positives on the real trees."""
    root = make_eval_dataset(tmp_path)
    from refolio.eval.dataset import load_dataset
    from refolio.eval.leakage import run_leakage_check

    report = run_leakage_check(load_dataset(root))
    assert report.passed, f"false positives: {report.hits}"


def test_str_concatenation_bypass_is_blocked(tmp_path: Path) -> None:
    """'gold' + '.page_ir.json' folds into one scanned constant."""
    from refolio.eval.leakage import dataset_filename_literals, scan_source_trees

    tree = tmp_path / "refolio"
    (tree / "strategy").mkdir(parents=True)
    (tree / "strategy" / "concat.py").write_text(
        'GOLD = "gold" + ".page_ir.json"\n',
        encoding="utf-8",
    )
    report = scan_source_trees(dataset_filename_literals(), src_root=tree)
    assert not report.passed
    assert len(report.hits) == 1  # one folded entry, no child spam
    assert report.hits[0].fragment == "gold.page_ir.json"
    assert report.hits[0].line == 1


def test_multisegment_and_casefolded_concat_blocked(tmp_path: Path) -> None:
    """Multi-segment chains fold too, and the folded text keeps the same
    case-insensitive matching."""
    from refolio.eval.leakage import dataset_filename_literals, scan_source_trees

    tree = tmp_path / "refolio"
    (tree / "strategy").mkdir(parents=True)
    (tree / "strategy" / "multi.py").write_text(
        'A = "go" + "ld." + "page_ir" + ".json"\n'
        'B = "GO" + "LD." + "PAGE_IR" + ".JSON"\n',
        encoding="utf-8",
    )
    report = scan_source_trees(dataset_filename_literals(), src_root=tree)
    assert not report.passed
    assert len(report.hits) == 2
    assert {h.line for h in report.hits} == {1, 2}


def test_bytes_concatenation_bypass_is_blocked(tmp_path: Path) -> None:
    """b'gold' + b'.page_ir.json' folds and is decoded before matching."""
    from refolio.eval.leakage import dataset_filename_literals, scan_source_trees

    tree = tmp_path / "refolio"
    (tree / "strategy").mkdir(parents=True)
    (tree / "strategy" / "bconcat.py").write_bytes(
        b'GOLD = b"gold" + b".page_ir.json"\n'
        b'MIX = b"gold" + ".page_ir.json"\n',  # mixed: not folded, no hit
    )
    report = scan_source_trees(dataset_filename_literals(), src_root=tree)
    assert not report.passed
    assert len(report.hits) == 1
    assert report.hits[0].fragment == "gold.page_ir.json"


def test_constant_fstring_bypass_is_blocked(tmp_path: Path) -> None:
    """f'gold.page_ir.json' (no interpolation) folds into one entry, while
    dynamic f-strings still get their literal chunks scanned."""
    from refolio.eval.leakage import dataset_filename_literals, scan_source_trees

    tree = tmp_path / "refolio"
    (tree / "strategy").mkdir(parents=True)
    (tree / "strategy" / "fstr.py").write_text(
        'A = f"gold.page_ir.json"\n'
        'def hint(name):\n'
        '    return f"open {name} gold.page_ir.json"\n',
        encoding="utf-8",
    )
    report = scan_source_trees(dataset_filename_literals(), src_root=tree)
    assert not report.passed
    lines = {h.line for h in report.hits}
    assert 1 in lines  # constant f-string folded
    assert any(h.line == 3 for h in report.hits)  # dynamic f-string chunk


def test_concat_folding_no_false_positives_on_real_trees(tmp_path: Path) -> None:
    """Folding adds no false positives to the real core/strategy trees."""
    root = make_eval_dataset(tmp_path)
    from refolio.eval.dataset import load_dataset
    from refolio.eval.leakage import run_leakage_check

    report = run_leakage_check(load_dataset(root))
    assert report.passed, f"false positives: {report.hits}"
