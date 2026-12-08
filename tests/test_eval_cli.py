"""End-to-end CLI tests for ``refolio eval import-archive`` / ``run``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from refolio.service.cli import main
from tests.eval_fixtures import make_archive, make_source_document


def _run(argv: list[str], cwd: Path | None = None) -> int:
    return main(argv)


def test_eval_help_lists_commands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        _run(["eval", "--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "import-archive" in out
    assert "run" in out


def test_eval_without_subcommand_is_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(["eval"]) == 2


def test_import_archive_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    archive = make_archive(tmp_path)
    out = tmp_path / "ds"
    code = _run(["eval", "import-archive", "--archive-dir", str(archive), "--out-dir", str(out)])
    assert code == 0
    printed = capsys.readouterr().out
    assert "p001" in printed
    assert (out / "manifest.json").is_file()
    assert (out / "cases" / "p001" / "source.docling.json").is_file()
    assert (out / "cases" / "p001" / "gold.page_ir.json").is_file()


def test_import_archive_cli_legacy_strip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = make_archive(tmp_path, legacy=True)
    out = tmp_path / "ds"
    code = _run(["eval", "import-archive", "--archive-dir", str(archive), "--out-dir", str(out)])
    assert code == 0
    assert "legacy fields stripped: 3" in capsys.readouterr().out


def test_import_archive_cli_clean_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = make_archive(tmp_path)
    clean_path = tmp_path / "clean.json"
    clean_path.write_text(json.dumps(make_source_document()), encoding="utf-8")
    out = tmp_path / "ds"
    code = _run(
        [
            "eval",
            "import-archive",
            "--archive-dir",
            str(archive),
            "--out-dir",
            str(out),
            "--split",
            "dev",
            "--clean-source",
            str(clean_path),
        ]
    )
    assert code == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split"] == "dev"
    assert manifest["clean_pages"] == 1


def test_import_archive_cli_missing_archive_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(
        [
            "eval",
            "import-archive",
            "--archive-dir",
            str(tmp_path / "nope"),
            "--out-dir",
            str(tmp_path / "ds"),
        ]
    )
    assert code == 1
    assert "error" in capsys.readouterr().err.lower()


def test_run_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    archive = make_archive(tmp_path)
    out = tmp_path / "ds"
    report_path = tmp_path / "report.json"
    assert (
        _run(["eval", "import-archive", "--archive-dir", str(archive), "--out-dir", str(out)]) == 0
    )
    capsys.readouterr()
    code = _run(
        [
            "eval",
            "run",
            "--dataset-dir",
            str(out),
            "--strategy",
            "noop",
            "--output",
            str(report_path),
            "--verbose",
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "p001" in printed
    assert "PASS" in printed
    assert "quality_score" in printed
    assert "trace: p001:candidate_frozen" in printed
    assert "trace: p001:load_gold" in printed
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["strategy"] == "noop"
    assert report["total_cases"] == 1
    assert report["per_page"][0]["case_id"] == "p001"
    assert report["leakage_check"]["passed"] is True


def test_run_cli_unknown_strategy_is_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "ds"
    code = _run(["eval", "run", "--dataset-dir", str(out), "--strategy", "bogus"])
    assert code == 2
    assert "unknown strategy" in capsys.readouterr().err


def test_run_cli_missing_dataset_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(["eval", "run", "--dataset-dir", str(tmp_path / "nope")])
    assert code == 1
    assert "does not exist" in capsys.readouterr().err


def test_console_script_entry_point(tmp_path: Path) -> None:
    """The ``refolio`` console script resolves to the same main()."""
    from refolio.service import cli as cli_module

    assert hasattr(cli_module, "main")
    # python -m refolio consistency
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "refolio", "version"],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert result.returncode == 0
    assert result.stdout.startswith("refolio ")
