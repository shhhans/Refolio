"""The experiment ledger: an append-only, fixed-schema ``results.tsv``.

Every autoresearch command appends exactly one row with the SAME 13
columns (order is a stable contract — scripts and humans parse it)::

    exp_id  commit  strategy  split  decision  quality_score
    delta_vs_best  hard_gate_pass_rate  mean_latency_ms  total_tokens
    est_cost_usd  total_model_requests  reason

Values are sanitized (tabs/newlines collapsed to spaces) so a noisy reason
string can never break the TSV. ``est_cost_usd`` is empty exactly when the
run had real token consumption without configured pricing (fail-closed:
an empty cell is unambiguous, a fabricated ``0.0`` is not).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from refolio.autoresearch.errors import LedgerError

LEDGER_COLUMNS: tuple[str, ...] = (
    "exp_id",
    "commit",
    "strategy",
    "split",
    "decision",
    "quality_score",
    "delta_vs_best",
    "hard_gate_pass_rate",
    "mean_latency_ms",
    "total_tokens",
    "est_cost_usd",
    "total_model_requests",
    "reason",
)
LEDGER_HEADER = "\t".join(LEDGER_COLUMNS)

DECISION_KEEP = "keep"
DECISION_REVERT = "revert"
DECISION_HOLDOUT_PASS = "holdout_pass"
DECISION_HOLDOUT_FAIL = "holdout_fail"


LEDGER_DECISIONS: frozenset[str] = frozenset(
    {DECISION_KEEP, DECISION_REVERT, DECISION_HOLDOUT_PASS, DECISION_HOLDOUT_FAIL}
)


@dataclass(frozen=True)
class LedgerRow:
    """One experiment record (types as written; TSV is the storage format)."""

    exp_id: str
    commit: str
    strategy: str
    split: str
    decision: str
    quality_score: float
    delta_vs_best: float
    hard_gate_pass_rate: float
    mean_latency_ms: float
    total_tokens: int
    est_cost_usd: float | None
    total_model_requests: int
    reason: str

    def to_fields(self) -> list[str]:
        """The 13 sanitized string fields, in LEDGER_COLUMNS order."""
        return [
            _field(self.exp_id),
            _field(self.commit),
            _field(self.strategy),
            _field(self.split),
            _field(self.decision),
            f"{self.quality_score:.6f}",
            f"{self.delta_vs_best:.6f}",
            f"{self.hard_gate_pass_rate:.4f}",
            f"{self.mean_latency_ms:.2f}",
            str(self.total_tokens),
            "" if self.est_cost_usd is None else f"{self.est_cost_usd:.6f}",
            str(self.total_model_requests),
            _field(self.reason),
        ]

    def to_line(self) -> str:
        return "\t".join(self.to_fields())


def _field(value: str) -> str:
    """TSV-safe scalar: tabs/CR/LF collapsed so rows stay 13 columns."""
    return value.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def init_ledger(path: str | Path) -> Path:
    """Create an empty ledger with the fixed header (refuses to overwrite)."""
    path = Path(path)
    if path.exists():
        raise LedgerError(f"ledger {path} already exists; refusing to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(LEDGER_HEADER + "\n", encoding="utf-8")
    return path


def read_ledger(path: str | Path) -> list[LedgerRow]:
    """Parse a ledger; every deviation from the schema is a hard error."""
    path = Path(path)
    if not path.is_file():
        raise LedgerError(f"ledger {path} does not exist (run `autoresearch init` first)")
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise LedgerError(f"ledger {path} is empty (missing the fixed header)")
    if lines[0].rstrip("\r") != LEDGER_HEADER:
        raise LedgerError(
            f"ledger {path} has an unexpected header; expected the fixed 13-column schema "
            f"({LEDGER_HEADER!r})"
        )
    rows: list[LedgerRow] = []
    for number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != len(LEDGER_COLUMNS):
            raise LedgerError(
                f"ledger {path} line {number}: expected {len(LEDGER_COLUMNS)} tab-separated "
                f"fields, found {len(fields)}"
            )
        if fields[4] not in LEDGER_DECISIONS:
            raise LedgerError(
                f"ledger {path} line {number}: unknown decision {fields[4]!r} "
                f"(must be one of {sorted(LEDGER_DECISIONS)})"
            )
        try:
            rows.append(
                LedgerRow(
                    exp_id=fields[0],
                    commit=fields[1],
                    strategy=fields[2],
                    split=fields[3],
                    decision=fields[4],
                    quality_score=float(fields[5]),
                    delta_vs_best=float(fields[6]),
                    hard_gate_pass_rate=float(fields[7]),
                    mean_latency_ms=float(fields[8]),
                    total_tokens=int(fields[9]),
                    est_cost_usd=None if fields[10] == "" else float(fields[10]),
                    total_model_requests=int(fields[11]),
                    reason=fields[12],
                )
            )
        except ValueError as exc:
            raise LedgerError(f"ledger {path} line {number}: malformed field: {exc}") from exc
    return rows


def append_row(path: str | Path, row: LedgerRow) -> None:
    """Append one sanitized row (the ledger must already exist)."""
    path = Path(path)
    if not path.is_file():
        raise LedgerError(f"ledger {path} does not exist")
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(row.to_line() + "\n")


def best_keep_quality(rows: list[LedgerRow]) -> float:
    """Best ``quality_score`` among ``keep`` rows (0.0 when there is none).

    This is the comparison anchor of the autoresearch gate: a candidate
    must beat the best kept experiment by at least ``min_delta``.
    """
    keep_scores = [row.quality_score for row in rows if row.decision == DECISION_KEEP]
    return max(keep_scores) if keep_scores else 0.0


def next_exp_id(rows: list[LedgerRow]) -> str:
    """Sequential experiment id (``exp-000`` is the baseline, so the Nth
    appended row after it is ``exp-00N``)."""
    return f"exp-{len(rows):03d}"
