"""Surface Guard: machine-enforced Modifiable-Surface discipline.

The autoresearch loop may only ever modify the strategy layer. Given a
base git ref, the guard collects every path that differs from that ref —

- committed / staged / unstaged changes (``git diff --name-only <ref>``,
  renames decomposed so both sides are checked),
- untracked files (``git status --porcelain``),

— and rejects unless EVERY path falls inside the configured whitelist
(default: ``src/refolio/strategy/**``). Touching ``core/``, ``eval/``,
``autoresearch/``, ``tests/test_layer_boundary.py`` or anything outside the
whitelist is a hard ``surface_violation`` with the full offending-path list
returned, so an experiment can be rejected *before* any evaluation runs.
"""

from __future__ import annotations

import fnmatch
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from refolio.autoresearch.errors import SurfaceGuardError

#: Default whitelist: exactly the strategy layer (the experiment surface
#: pinned by ``autoresearch/program.md``).
DEFAULT_ALLOWED_GLOBS: tuple[str, ...] = ("src/refolio/strategy/**",)

#: Reason token written into ledger rows when the guard rejects a run.
SURFACE_VIOLATION_REASON = "surface_violation"


@dataclass(frozen=True)
class SurfaceGuardResult:
    """Outcome of one surface check (deterministic, sorted paths)."""

    allowed: bool
    base_ref: str
    repo_dir: str
    #: Every changed/untracked path seen (POSIX style, relative to repo root).
    changed_paths: tuple[str, ...] = field(default_factory=tuple)
    #: Offending paths (subset of changed_paths outside the whitelist).
    violations: tuple[str, ...] = field(default_factory=tuple)
    allowed_globs: tuple[str, ...] = field(default_factory=tuple)

    @property
    def reason(self) -> str:
        """Ledger-ready reason line (empty when allowed)."""
        if self.allowed:
            return ""
        return f"{SURFACE_VIOLATION_REASON}: files outside the allowed surface: " + ", ".join(
            self.violations
        )


def run_git(repo_dir: str | Path, *args: str) -> str:
    """Run one git command in ``repo_dir``; raise on any failure."""
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        check=False,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise SurfaceGuardError(
            f"git {' '.join(args)} failed in {repo_dir}: {proc.stderr.strip()}"
        )
    return proc.stdout


def resolve_head_commit(repo_dir: str | Path) -> str:
    """Current HEAD sha of ``repo_dir`` (``unknown`` outside a git repo)."""
    try:
        return run_git(repo_dir, "rev-parse", "HEAD").strip()
    except SurfaceGuardError:
        return "unknown"


def _strip_quotes(path: str) -> str:
    return path[1:-1] if len(path) >= 2 and path[0] == path[-1] == '"' else path


#: Directories whose contents must NEVER be exempted as an in-repo ledger:
#: immutable judge/loop code, the boundary test, CI and the contract itself.
PROTECTED_LEDGER_DIRS: tuple[str, ...] = (
    "src",
    "tests",
    "autoresearch",
    ".github",
    "docs",
)


def _changed_paths(repo_dir: str | Path, base_ref: str) -> tuple[list[str], set[str]]:
    """Union of ref-to-worktree changes and untracked files (sorted, unique).

    Returns ``(all_changed_paths, untracked_paths)`` — the untracked set is
    needed by the ledger-exemption logic (an exemption only ever applies to
    a file git does not track yet).

    ``--no-renames`` decomposes renames into delete+add so both the removed
    and the introduced path are surface-checked. Deleted paths count too:
    deleting an immutable-layer file is a violation, not an escape hatch.
    """
    paths: set[str] = set()
    untracked: set[str] = set()
    diff_out = run_git(repo_dir, "diff", "--name-only", "--no-renames", base_ref)
    for line in diff_out.splitlines():
        line = line.strip()
        if line:
            paths.add(_strip_quotes(line).replace("\\", "/"))
    status_out = run_git(repo_dir, "status", "--porcelain")
    for line in status_out.splitlines():
        if not line.strip():
            continue
        entry = line[3:] if len(line) > 3 else ""
        untracked_entry = line.startswith("??")
        if " -> " in entry:  # rename: check both sides
            old, _, new = entry.partition(" -> ")
            paths.add(_strip_quotes(old.strip()).replace("\\", "/"))
            paths.add(_strip_quotes(new.strip()).replace("\\", "/"))
        elif entry:
            normalized = _strip_quotes(entry).replace("\\", "/")
            paths.add(normalized)
            if untracked_entry:
                untracked.add(normalized)
    return sorted(paths), untracked


def ledger_exemption_rel(repo_dir: str | Path, ledger: str | Path) -> str | None:
    """Repo-relative exemption path for an in-repo ledger, or ``None``.

    The autoresearch loop appends to ``results.tsv`` every round; when the
    ledger lives inside the repository (e.g. ``--ledger results.tsv``) the
    guard would flag its own bookkeeping file as an untracked violation and
    the loop could never ``keep`` again (self-lock). Exactly ONE path is
    therefore exemptable — and only under ALL of these fail-closed
    conditions:

    - it resolves to a file INSIDE the repository (outside repos never
      appear in ``git status`` and need no exemption);
    - it has the ``.tsv`` suffix (a ledger is tabular bookkeeping; a
      ``--ledger src/refolio/eval/hack.py`` can never be exempted);
    - it does NOT sit inside a protected directory
      (:data:`PROTECTED_LEDGER_DIRS` — symlinked ledgers resolve first, so
      ``--ledger link-to-src.tsv`` pointing into ``src/`` stays blocked);
    - it is UNTRACKED (the caller checks against the status-derived
      untracked set; a committed/staged ledger re-joins the diff and loses
      the exemption).
    """
    ledger_abs = Path(ledger).resolve()
    if ledger_abs.suffix != ".tsv":
        return None
    repo_abs = Path(repo_dir).resolve()
    try:
        rel = ledger_abs.relative_to(repo_abs).as_posix()
    except ValueError:
        return None  # outside the repository: no exemption needed
    if rel.split("/")[0] in PROTECTED_LEDGER_DIRS:
        return None
    return rel


def path_allowed(path: str, allowed_globs: tuple[str, ...]) -> bool:
    """True when ``path`` matches any whitelist glob (case-sensitive fnmatch)."""
    return any(fnmatch.fnmatchcase(path, glob) for glob in allowed_globs)


def check_surface(
    repo_dir: str | Path,
    base_ref: str,
    *,
    allowed_globs: tuple[str, ...] = DEFAULT_ALLOWED_GLOBS,
    exempt_ledger: str | Path | None = None,
) -> SurfaceGuardResult:
    """Verify every change since ``base_ref`` (plus untracked files) stays
    inside ``allowed_globs``; return the full verdict with violation paths.

    ``exempt_ledger`` is the path of THIS run's ``--ledger`` file; it is
    exempted from the violation set only when :func:`ledger_exemption_rel`
    accepts it (in-repo, ``.tsv``, non-protected) AND git reports it as an
    untracked file. Everything else — tracked ledgers, protected dirs,
    non-tsv suffixes — still violates.
    """
    repo = Path(repo_dir)
    if not repo.is_dir():
        raise SurfaceGuardError(f"repo directory {repo} does not exist")
    changed, untracked = _changed_paths(repo, base_ref)
    exempt_rel = ledger_exemption_rel(repo, exempt_ledger) if exempt_ledger is not None else None

    def _exempt(path: str) -> bool:
        return exempt_rel is not None and path == exempt_rel and path in untracked

    violations = tuple(p for p in changed if not path_allowed(p, allowed_globs) and not _exempt(p))
    return SurfaceGuardResult(
        allowed=not violations,
        base_ref=base_ref,
        repo_dir=str(repo),
        changed_paths=tuple(changed),
        violations=violations,
        allowed_globs=tuple(allowed_globs),
    )
