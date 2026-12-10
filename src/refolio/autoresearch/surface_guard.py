"""Surface Guard: machine-enforced Modifiable-Surface discipline.

The autoresearch loop may only ever modify the strategy layer. Given a
base git ref, the guard collects every path that differs from that ref as
the UNION of four sources (R3 hardening):

1. ``git diff -z --name-only --no-renames <base> HEAD`` — changes already
   COMMITTED between the base ref and HEAD (a worktree restored to the
   base state can no longer hide an unauthorized commit);
2. ``git diff -z --name-only --no-renames --cached <base>`` — staged
   changes relative to the base ref;
3. ``git diff -z --name-only --no-renames <base>`` — unstaged worktree
   changes relative to the base ref;
4. ``git status --porcelain -uall -z`` — untracked files, UNROLLED into
   exact per-file paths (new untracked subdirectories report their files,
   not the folded directory; NUL separation avoids C-escaping of non-ASCII
   paths);
5. ``git ls-files -z --others --ignored --exclude-standard`` over the
   protected code directories — files hidden from ``git status`` by
   ``.git/info/exclude`` or ``.gitignore`` rules are still detected
   (Python runtime caches/bytecode are filtered, never flagged).

and rejects unless EVERY path falls inside the configured whitelist
(default: ``src/refolio/strategy/**``). Touching ``core/``, ``eval/``,
``autoresearch/``, ``tests/test_layer_boundary.py`` or anything outside the
whitelist is a hard ``surface_violation`` with the full offending-path list
returned, so an experiment can be rejected *before* any evaluation runs.
"""

from __future__ import annotations

import fnmatch
import subprocess
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from refolio.autoresearch.errors import SurfaceGuardError

#: Default whitelist: exactly the strategy layer (the experiment surface
#: pinned by ``autoresearch/program.md``).
DEFAULT_ALLOWED_GLOBS: tuple[str, ...] = ("src/refolio/strategy/**",)

#: Reason token written into ledger rows when the guard rejects a run.
SURFACE_VIOLATION_REASON = "surface_violation"

#: Directories whose contents must NEVER be exempted as an in-repo ledger:
#: immutable judge/loop code, the boundary test, CI and the contract itself.
#: First path segments are compared CASE-INSENSITIVELY (a ``SRC/x.tsv``
#: ledger is the same directory as ``src/`` on case-insensitive filesystems).
PROTECTED_LEDGER_DIRS: tuple[str, ...] = (
    "src",
    "tests",
    "autoresearch",
    ".github",
    "docs",
)

#: Pathspecs of the protected code trees whose ignored-untracked files are
#: surfaced by the guard (``.git/info/exclude`` cannot hide an edit there).
PROTECTED_SCAN_PATHS: tuple[str, ...] = (
    "src/refolio/core",
    "src/refolio/eval",
    "src/refolio/autoresearch",
    "src/refolio/service",
    "tests",
    "autoresearch",
    ".github",
)

#: Python runtime cache directories / bytecode suffixes: local tooling
#: residue (pytest/mypy/ruff), never a surface violation.
RUNTIME_ARTIFACT_DIRS: frozenset[str] = frozenset(
    {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
)
RUNTIME_ARTIFACT_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo")


def is_runtime_artifact(path: str) -> bool:
    """True for local tooling residue that must never be flagged."""
    if PurePosixPath(path).name.endswith(RUNTIME_ARTIFACT_SUFFIXES):
        return True
    return any(part in RUNTIME_ARTIFACT_DIRS for part in PurePosixPath(path).parts)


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
    """Run one git command in ``repo_dir``; raise on any failure.

    Output is decoded as UTF-8 (``-z`` commands return verbatim,
    NUL-separated paths).
    """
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


def _norm(path: str) -> str:
    return _strip_quotes(path.strip()).replace("\\", "/")


def _changed_paths(repo_dir: str | Path, base_ref: str) -> tuple[list[str], set[str]]:
    """Union of all four change sources: ``(all_changed_paths, untracked)``.

    See the module docstring for the exact commands. Deleted paths count
    too: deleting an immutable-layer file is a violation, not an escape
    hatch. Runtime cache/bytecode artifacts are filtered everywhere.
    """
    paths: set[str] = set()
    untracked: set[str] = set()

    def add(path: str, *, is_untracked: bool = False) -> None:
        normalized = _norm(path)
        if not normalized or is_runtime_artifact(normalized):
            return
        paths.add(normalized)
        if is_untracked:
            untracked.add(normalized)

    # 1+2+3: committed-to-HEAD, staged, and worktree changes vs the base ref
    for diff_args in (
        (base_ref, "HEAD"),  # committed changes survive worktree restoration
        ("--cached", base_ref),  # staged changes
        (base_ref,),  # worktree changes (includes deletions)
    ):
        diff_out = run_git(repo_dir, "diff", "-z", "--name-only", "--no-renames", *diff_args)
        for entry in diff_out.split("\0"):
            if entry:
                add(entry)

    # 4: untracked files, unrolled to exact per-file paths (-uall -z)
    status_out = run_git(repo_dir, "status", "--porcelain", "-uall", "-z")
    pos = 0
    while pos < len(status_out):
        end = status_out.find("\0", pos)
        if end < 0:
            break
        record = status_out[pos:end]
        pos = end + 1
        if len(record) < 4:  # "XY " + at least one path char
            continue
        xy = record[:2]
        path = record[3:]
        if xy[0] in "RC" or xy[1] in "RC":
            # rename/copy with -z: "XY TO\0FROM\0" — check both sides
            orig_end = status_out.find("\0", pos)
            if orig_end < 0:
                break
            add(path)
            add(status_out[pos:orig_end])
            pos = orig_end + 1
            continue
        add(path, is_untracked=(xy == "??"))

    # 5: ignored-untracked files inside the protected code trees (files
    # hidden from `git status` by .git/info/exclude or .gitignore rules)
    ignored_out = run_git(
        repo_dir,
        "ls-files",
        "-z",
        "--others",
        "--ignored",
        "--exclude-standard",
        "--",
        *PROTECTED_SCAN_PATHS,
    )
    for entry in ignored_out.split("\0"):
        if entry:
            add(entry)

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
    - it does NOT sit inside a protected directory — first path segments
      are compared case-insensitively against :data:`PROTECTED_LEDGER_DIRS`
      (symlinked ledgers resolve first, so ``--ledger link-to-src.tsv``
      pointing into ``src/`` stays blocked; ``SRC/x.tsv`` is ``src/``);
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
    first_segment = rel.split("/")[0].casefold()
    if any(first_segment == protected.casefold() for protected in PROTECTED_LEDGER_DIRS):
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
