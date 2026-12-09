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


def _changed_paths(repo_dir: str | Path, base_ref: str) -> list[str]:
    """Union of ref-to-worktree changes and untracked files (sorted, unique).

    ``--no-renames`` decomposes renames into delete+add so both the removed
    and the introduced path are surface-checked. Deleted paths count too:
    deleting an immutable-layer file is a violation, not an escape hatch.
    """
    paths: set[str] = set()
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
        if " -> " in entry:  # rename: check both sides
            old, _, new = entry.partition(" -> ")
            paths.add(_strip_quotes(old.strip()).replace("\\", "/"))
            paths.add(_strip_quotes(new.strip()).replace("\\", "/"))
        elif entry:
            paths.add(_strip_quotes(entry).replace("\\", "/"))
    return sorted(paths)


def path_allowed(path: str, allowed_globs: tuple[str, ...]) -> bool:
    """True when ``path`` matches any whitelist glob (case-sensitive fnmatch)."""
    return any(fnmatch.fnmatchcase(path, glob) for glob in allowed_globs)


def check_surface(
    repo_dir: str | Path,
    base_ref: str,
    *,
    allowed_globs: tuple[str, ...] = DEFAULT_ALLOWED_GLOBS,
) -> SurfaceGuardResult:
    """Verify every change since ``base_ref`` (plus untracked files) stays
    inside ``allowed_globs``; return the full verdict with violation paths."""
    repo = Path(repo_dir)
    if not repo.is_dir():
        raise SurfaceGuardError(f"repo directory {repo} does not exist")
    changed = _changed_paths(repo, base_ref)
    violations = tuple(p for p in changed if not path_allowed(p, allowed_globs))
    return SurfaceGuardResult(
        allowed=not violations,
        base_ref=base_ref,
        repo_dir=str(repo),
        changed_paths=tuple(changed),
        violations=violations,
        allowed_globs=tuple(allowed_globs),
    )
