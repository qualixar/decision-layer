"""Hash-chained adl.receipt.v2 audit receipts and Calibration Ledger.

Pure Python standard library (sqlite3 + hashlib). Implements:
- SHA-256 hash-chained append-only receipts (`execution_authorized: false`)
- Cell identity: (recipe_id, version, shape_sha256, provider, model, language)
- Lifecycle: SPECIFICATION_NOT_MODEL_EVALUATED -> SHADOW -> CERTIFIED -> SUSPENDED
- Exact one-sided Clopper-Pearson LCB certification bar (zero self-labeling)
- Weekly silent-drift canary auto-suspension (L_inf + Paired-t dual gate)
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..common import AutoError, canonical, decode, digest, private_dir, trusted_path
from .math_kernel import clopper_pearson_lcb, paired_t_drift_canary
from .schema import CALIBRATION_STATUSES

RECEIPT_V2_SCHEMA = "adl.receipt.v2"
GENESIS_HASH = "0" * 64
_FORBIDDEN_LABEL_SOURCES = frozenset({"gd2", "gemini-decision-2", "synthesizer", "model_self"})


def make_cell_id(
    recipe_id: str,
    version: str,
    shape_sha256: str,
    provider: str,
    model: str,
    language: str = "en",
) -> str:
    """Stable SHA-256 calibration cell identifier."""
    return digest({
        "recipe_id": recipe_id,
        "version": version,
        "shape_sha256": shape_sha256,
        "provider": provider,
        "model": model,
        "language": language,
    })


def build_receipt_v2(
    *,
    prev_hash: str,
    recipe_id: str,
    version: str,
    shape_sha256: str,
    provider: str,
    model_requested: str,
    model_served: str | None,
    verdict: Mapping[str, Any],
    usage: Mapping[str, Any] | None = None,
    elapsed_ms: float | None = None,
    data_classification: str = "restricted",
    language: str = "en",
    now: float | None = None,
) -> dict[str, Any]:
    """Construct a deterministic, SHA-256 hash-chained adl.receipt.v2 record."""
    ts = time.time() if now is None else float(now)
    cell_id = make_cell_id(recipe_id, version, shape_sha256, provider, model_requested, language)
    body = {
        "schema_version": RECEIPT_V2_SCHEMA,
        "prev_hash": prev_hash,
        "recorded_at": ts,
        "cell_id": cell_id,
        "recipe_id": recipe_id,
        "version": version,
        "shape_sha256": shape_sha256,
        "provider": provider,
        "model_requested": model_requested,
        "model_served": model_served,
        "language": language,
        "data_classification": data_classification,
        "action": verdict.get("action", "abstain"),
        "raw_action": verdict.get("raw_action", "abstain"),
        "status": verdict.get("status", "ABSTAIN"),
        "matched_rule_id": verdict.get("matched_rule_id"),
        "calibration_status": verdict.get("calibration_status", "SPECIFICATION_NOT_MODEL_EVALUATED"),
        "capped_by_calibration": bool(verdict.get("capped_by_calibration", False)),
        "reasons": list(verdict.get("reasons", [])),
        "usage": dict(usage or {}),
        "elapsed_ms": elapsed_ms,
        "execution_authorized": False,
    }
    receipt_sha256 = digest(body)
    return {**body, "receipt_sha256": receipt_sha256}


class CalibrationLedger:
    """Private SQLite WAL store for hash-chained v2 receipts, outcomes, and cell status."""

    def __init__(self, db_path: Path | str) -> None:
        self.path = Path(db_path).expanduser().absolute()
        private_dir(self.path.parent)
        trusted_path(self.path)
        self._init_schema()

    @contextlib.contextmanager
    def _conn(self):
        trusted_path(self.path)
        old = os.umask(0o077)
        try:
            conn = sqlite3.connect(self.path, timeout=5.0, isolation_level=None)
        finally:
            os.umask(old)
        if os.name != "nt" and self.path.exists():
            self.path.chmod(0o600)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS receipts (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    receipt_sha256 TEXT UNIQUE NOT NULL,
                    prev_hash TEXT NOT NULL,
                    cell_id TEXT NOT NULL,
                    recipe_id TEXT NOT NULL,
                    recorded_at REAL NOT NULL,
                    body BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cells (
                    cell_id TEXT PRIMARY KEY,
                    recipe_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    shape_sha256 TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    language TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    suspend_reason TEXT
                );
                CREATE TABLE IF NOT EXISTS outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    receipt_sha256 TEXT NOT NULL,
                    cell_id TEXT NOT NULL,
                    observed_outcome TEXT NOT NULL,
                    correct INTEGER NOT NULL,
                    label_source TEXT NOT NULL,
                    recorded_at REAL NOT NULL
                );
                """
            )

    def append_receipt(
        self,
        *,
        recipe_id: str,
        version: str,
        shape_sha256: str,
        provider: str,
        model_requested: str,
        model_served: str | None,
        verdict: Mapping[str, Any],
        usage: Mapping[str, Any] | None = None,
        elapsed_ms: float | None = None,
        data_classification: str = "restricted",
        language: str = "en",
        now: float | None = None,
    ) -> dict[str, Any]:
        """Atomically append a hash-chained adl.receipt.v2 record."""
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                row = c.execute("SELECT receipt_sha256 FROM receipts ORDER BY seq DESC LIMIT 1").fetchone()
                prev_hash = row[0] if row else GENESIS_HASH
                receipt = build_receipt_v2(
                    prev_hash=prev_hash,
                    recipe_id=recipe_id,
                    version=version,
                    shape_sha256=shape_sha256,
                    provider=provider,
                    model_requested=model_requested,
                    model_served=model_served,
                    verdict=verdict,
                    usage=usage,
                    elapsed_ms=elapsed_ms,
                    data_classification=data_classification,
                    language=language,
                    now=now,
                )
                body_no_hash = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
                c.execute(
                    "INSERT INTO receipts(receipt_sha256, prev_hash, cell_id, recipe_id, recorded_at, body) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        receipt["receipt_sha256"],
                        prev_hash,
                        receipt["cell_id"],
                        recipe_id,
                        receipt["recorded_at"],
                        canonical(body_no_hash),
                    ),
                )
                c.execute(
                    "INSERT OR IGNORE INTO cells(cell_id, recipe_id, version, shape_sha256, provider, model, language, status, updated_at, suspend_reason) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                    (
                        receipt["cell_id"],
                        recipe_id,
                        version,
                        shape_sha256,
                        provider,
                        model_requested,
                        language,
                        "SPECIFICATION_NOT_MODEL_EVALUATED",
                        receipt["recorded_at"],
                    ),
                )
                c.execute("COMMIT")
                return receipt
            except Exception:
                c.execute("ROLLBACK")
                raise

    def verify_chain(self) -> dict[str, Any]:
        """Verify SHA-256 hash chain integrity across every stored receipt."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT seq, receipt_sha256, prev_hash, body FROM receipts ORDER BY seq ASC"
            ).fetchall()
        expected_prev = GENESIS_HASH
        for seq, stored_hash, prev_hash, raw_body in rows:
            if prev_hash != expected_prev:
                return {"valid": False, "count": len(rows), "broken_at_seq": seq, "reason": "PREV_HASH_MISMATCH"}
            body = decode(raw_body)
            if digest(body) != stored_hash:
                return {"valid": False, "count": len(rows), "broken_at_seq": seq, "reason": "BODY_HASH_MISMATCH"}
            expected_prev = stored_hash
        return {"valid": True, "count": len(rows), "head_hash": expected_prev}

    def get_cell_status(self, cell_id: str) -> str:
        with self._conn() as c:
            row = c.execute("SELECT status FROM cells WHERE cell_id = ?", (cell_id,)).fetchone()
        return row[0] if row else "SPECIFICATION_NOT_MODEL_EVALUATED"

    def set_cell_status(
        self,
        cell_id: str,
        status: str,
        *,
        suspend_reason: str | None = None,
        now: float | None = None,
    ) -> None:
        if status not in CALIBRATION_STATUSES:
            raise AutoError("CALIBRATION_STATUS_INVALID")
        ts = time.time() if now is None else float(now)
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                cur = c.execute(
                    "UPDATE cells SET status = ?, updated_at = ?, suspend_reason = ? WHERE cell_id = ?",
                    (status, ts, suspend_reason, cell_id),
                )
                if cur.rowcount == 0:
                    raise AutoError("CALIBRATION_CELL_NOT_FOUND")
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise

    def record_outcome(
        self,
        *,
        receipt_sha256: str,
        observed_outcome: str,
        correct: bool,
        label_source: str,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Record an audited local ground-truth outcome for a stored receipt."""
        if not isinstance(label_source, str) or not label_source.strip():
            raise AutoError("OUTCOME_LABEL_SOURCE_INVALID")
        if label_source.strip().lower() in _FORBIDDEN_LABEL_SOURCES:
            raise AutoError("OUTCOME_SELF_LABELING_FORBIDDEN")
        ts = time.time() if now is None else float(now)
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                row = c.execute(
                    "SELECT cell_id FROM receipts WHERE receipt_sha256 = ?", (receipt_sha256,)
                ).fetchone()
                if not row:
                    raise AutoError("RECEIPT_NOT_FOUND")
                cell_id = row[0]
                c.execute(
                    "INSERT INTO outcomes(receipt_sha256, cell_id, observed_outcome, correct, label_source, recorded_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (receipt_sha256, cell_id, str(observed_outcome), 1 if correct else 0, label_source.strip(), ts),
                )
                c.execute("COMMIT")
                return {"receipt_sha256": receipt_sha256, "cell_id": cell_id, "correct": bool(correct)}
            except Exception:
                c.execute("ROLLBACK")
                raise

    def evaluate_certification(
        self,
        cell_id: str,
        *,
        target_precision: float = 0.95,
        alpha: float = 0.05,
        sentinel_failure_rate: float = 0.0,
        promote: bool = False,
    ) -> dict[str, Any]:
        """Evaluate exact Clopper-Pearson LCB bar for a calibration cell."""
        with self._conn() as c:
            rows = c.execute("SELECT correct FROM outcomes WHERE cell_id = ?", (cell_id,)).fetchall()
        n = len(rows)
        k = sum(int(r[0]) for r in rows)
        lcb = clopper_pearson_lcb(k, n, alpha=alpha)
        sentinel_ok = sentinel_failure_rate <= 0.01
        eligible = (n > 0) and (lcb >= target_precision) and sentinel_ok
        if promote and eligible:
            self.set_cell_status(cell_id, "CERTIFIED")
        elif not sentinel_ok:
            if self.get_cell_status(cell_id) == "CERTIFIED":
                self.set_cell_status(cell_id, "SUSPENDED", suspend_reason="SENTINEL_FAILURE_RATE_EXCEEDED")
        return {
            "cell_id": cell_id,
            "n": n,
            "k": k,
            "errors": n - k,
            "clopper_pearson_lcb": lcb,
            "target_precision": target_precision,
            "sentinel_ok": sentinel_ok,
            "eligible": eligible,
            "status": self.get_cell_status(cell_id),
        }

    def check_canary_drift(
        self,
        cell_id: str,
        baseline_probs: Sequence[float],
        current_probs: Sequence[float],
    ) -> dict[str, Any]:
        """Run weekly L_inf + Paired-t silent-drift canary and auto-suspend on drift."""
        report = paired_t_drift_canary(baseline_probs, current_probs)
        if report["drifted"]:
            reasons = []
            if report["linf_tripped"]:
                reasons.append("CANARY_LINF_JUMP")
            if report["paired_t_tripped"]:
                reasons.append("CANARY_PAIRED_T_DRIFT")
            if report["mean_abs_tripped"]:
                reasons.append("CANARY_MEAN_ABS_DRIFT")
            reason = ",".join(reasons)
            try:
                self.set_cell_status(cell_id, "SUSPENDED", suspend_reason=reason)
            except AutoError:
                pass
            report["suspended"] = True
            report["suspend_reason"] = reason
        else:
            report["suspended"] = False
            report["suspend_reason"] = None
        return report
