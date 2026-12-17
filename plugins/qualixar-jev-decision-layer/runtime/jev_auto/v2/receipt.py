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
import hashlib
import hmac
import os
import secrets
import sqlite3
import stat
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..common import AutoError, canonical, decode, digest, private_dir, trusted_path
from .math_kernel import clopper_pearson_lcb, paired_t_drift_canary
from .schema import CALIBRATION_STATUSES

RECEIPT_V2_SCHEMA = "adl.receipt.v2"
GENESIS_HASH = "0" * 64
_FORBIDDEN_LABEL_SOURCES = frozenset({"gd2", "gemini-decision-2", "synthesizer", "model_self"})
FORBIDDEN_LABEL_SOURCES = _FORBIDDEN_LABEL_SOURCES

DEFAULT_CAL_DB = "v2_calibration_ledger.sqlite3"
LEGACY_CAL_DB = "v2_calibration.sqlite3"
# A ground-truth label must come from a person acting in a local UI, or from a test
# result the broker observed itself. Anything else is refused.
ALLOWED_LABEL_SOURCES = frozenset({"deterministic_test", "human_ui"})
_ATTESTATION_KEY_BYTES = 32
_SQLITE_SIDECARS = ("-wal", "-shm")


def resolve_cal_db_path(root: Path | str) -> Path:
    """Return the single calibration DB path under `root`, migrating the legacy file once."""
    base = Path(root).expanduser()
    canonical_path = base / DEFAULT_CAL_DB
    legacy_path = base / LEGACY_CAL_DB
    if canonical_path.exists() or canonical_path.is_symlink():
        return canonical_path
    if legacy_path.is_file() and not legacy_path.is_symlink():
        private_dir(base)
        os.replace(legacy_path, canonical_path)
        for suffix in _SQLITE_SIDECARS:
            side = Path(str(legacy_path) + suffix)
            if side.is_file() and not side.is_symlink():
                os.replace(side, Path(str(canonical_path) + suffix))
    return canonical_path


def _attestation_digest(key: bytes, receipt_sha256: str, nonce: str) -> str:
    return hmac.new(key, f"{receipt_sha256}{nonce}".encode("utf-8"), hashlib.sha256).hexdigest()


def _token_hash(receipt_sha256: str, nonce: str, mac: str) -> str:
    return hashlib.sha256(f"{receipt_sha256}:{nonce}:{mac}".encode("utf-8")).hexdigest()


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
        "governing_prob": verdict.get("governing_prob"),
        "sentinel_failed": bool(verdict.get("sentinel_failed", False)),
        "recalibrated": bool(verdict.get("recalibrated", False)),
        "confidence_drift_codes": list(verdict.get("confidence_drift_codes", [])),
        "question_probs": dict(verdict.get("release_question_probs", {})) if isinstance(verdict.get("release_question_probs"), Mapping) else {},
        "reasons": list(verdict.get("reasons", [])),
        "usage": dict(usage or {}),
        "elapsed_ms": elapsed_ms,
        "execution_authorized": False,
    }
    receipt_sha256 = digest(body)
    return {**body, "receipt_sha256": receipt_sha256}


class CalibrationLedger:
    """Private SQLite WAL store for hash-chained v2 receipts, outcomes, and cell status."""

    def __init__(self, db_path: Path | str, *, credential_store: Any | None = None) -> None:
        self.path = Path(db_path).expanduser().absolute()
        self._credential_store = credential_store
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
                    suspend_reason TEXT,
                    selected_threshold REAL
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
                CREATE TABLE IF NOT EXISTS used_attestations (
                    token_hash TEXT PRIMARY KEY,
                    used_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS broker_test_evidence (
                    evidence_hash TEXT PRIMARY KEY,
                    command_digest TEXT NOT NULL,
                    exit_code INTEGER NOT NULL,
                    output_hash TEXT NOT NULL,
                    recorded_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS recalibration_models (
                    cell_id TEXT PRIMARY KEY,
                    model_json BLOB NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS canary_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cell_id TEXT NOT NULL,
                    run_at REAL NOT NULL,
                    tier TEXT NOT NULL,
                    drifted INTEGER NOT NULL,
                    linf REAL NOT NULL,
                    mean_abs_diff REAL NOT NULL,
                    t_stat REAL NOT NULL,
                    report_json BLOB NOT NULL
                );
                """
            )
            cols = {row[1] for row in c.execute("PRAGMA table_info(cells)").fetchall()}
            if "selected_threshold" not in cols:
                c.execute("ALTER TABLE cells ADD COLUMN selected_threshold REAL")

    def _key_path(self) -> Path:
        return self.path.with_name(self.path.name + ".attest.key")

    def _local_attestation_key(self) -> bytes:
        """Load or create the private attestation key (Keychain if injected, else 0600 local file)."""
        if self._credential_store is not None:
            try:
                val = self._credential_store.get("attestation-hmac")
                if isinstance(val, str) and len(val) >= 32:
                    return bytes.fromhex(val) if len(val) == 64 else val.encode("utf-8")
            except Exception:
                fresh = secrets.token_bytes(_ATTESTATION_KEY_BYTES)
                try:
                    self._credential_store.put("attestation-hmac", fresh.hex())
                    return fresh
                except Exception:
                    pass
        key_path = self._key_path()
        if key_path.is_symlink():
            raise AutoError("OUTCOME_ATTESTATION_INVALID")
        if not key_path.exists():
            old = os.umask(0o077)
            try:
                fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                fd = None
            finally:
                os.umask(old)
            if fd is not None:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(secrets.token_bytes(_ATTESTATION_KEY_BYTES))
        info = key_path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise AutoError("OUTCOME_ATTESTATION_INVALID")
        if os.name != "nt" and stat.S_IMODE(info.st_mode) & 0o077:
            key_path.chmod(0o600)
        key = key_path.read_bytes()
        if len(key) < _ATTESTATION_KEY_BYTES:
            raise AutoError("OUTCOME_ATTESTATION_INVALID")
        return key

    def mint_human_ui_attestation(
        self,
        receipt_sha256: str,
        *,
        secret_key: bytes | None = None,
    ) -> dict[str, str]:
        """Mint a single-use token for one receipt. Only a local UI should ever call this."""
        key = secret_key if secret_key is not None else self._local_attestation_key()
        nonce = secrets.token_hex(16)
        return {"nonce": nonce, "hmac": _attestation_digest(key, receipt_sha256, nonce)}

    def record_broker_test_evidence(
        self,
        *,
        command_digest: str,
        exit_code: int,
        output_hash: str,
        now: float | None = None,
    ) -> str:
        """Store a test result the broker itself observed and return its evidence hash."""
        if (
            not isinstance(command_digest, str)
            or not command_digest
            or not isinstance(output_hash, str)
            or not output_hash
            or isinstance(exit_code, bool)
            or not isinstance(exit_code, int)
        ):
            raise AutoError("OUTCOME_ATTESTATION_INVALID")
        ts = time.time() if now is None else float(now)
        evidence_hash = digest({
            "command_digest": command_digest,
            "exit_code": exit_code,
            "output_hash": output_hash,
            "recorded_at": ts,
            "nonce": secrets.token_hex(8),
        })
        with self._conn() as c:
            c.execute(
                "INSERT INTO broker_test_evidence(evidence_hash, command_digest, exit_code, output_hash, recorded_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (evidence_hash, command_digest, exit_code, output_hash, ts),
            )
        return evidence_hash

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

    def list_cells(self) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT cell_id, recipe_id, version, shape_sha256, provider, model, language, "
                "status, updated_at, suspend_reason, selected_threshold FROM cells ORDER BY updated_at DESC"
            ).fetchall()
        return [
            {
                "cell_id": r[0],
                "recipe_id": r[1],
                "version": r[2],
                "shape_sha256": r[3],
                "provider": r[4],
                "model": r[5],
                "language": r[6],
                "status": r[7],
                "updated_at": r[8],
                "suspend_reason": r[9],
                "selected_threshold": r[10],
            }
            for r in rows
        ]

    def list_recent_receipts(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT seq, receipt_sha256, cell_id, recipe_id, recorded_at, body "
                "FROM receipts ORDER BY seq DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for seq, rsha, cid, rid, rec_at, raw_body in rows:
            body = decode(raw_body)
            out.append({
                "seq": seq,
                "receipt_sha256": rsha,
                "cell_id": cid,
                "recipe_id": rid,
                "recorded_at": rec_at,
                "action": body.get("action"),
                "status": body.get("status"),
                "calibration_status": body.get("calibration_status"),
                "governing_prob": body.get("governing_prob"),
                "sentinel_failed": bool(body.get("sentinel_failed", False)),
                "recalibrated": bool(body.get("recalibrated", False)),
            })
        return out

    def get_cell_outcomes_with_receipts(self, cell_id: str) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT o.receipt_sha256, o.correct, o.label_source, o.recorded_at, r.body "
                "FROM outcomes o JOIN receipts r ON o.receipt_sha256 = r.receipt_sha256 "
                "WHERE o.cell_id = ? ORDER BY o.id ASC",
                (cell_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for rsha, correct, source, rec_at, raw_body in rows:
            body = decode(raw_body)
            gp = body.get("governing_prob")
            parsed_gp = float(gp) if isinstance(gp, (int, float)) and not isinstance(gp, bool) else None
            out.append({
                "receipt_sha256": rsha,
                "correct": bool(correct),
                "label_source": source,
                "recorded_at": rec_at,
                "governing_prob": parsed_gp,
                "sentinel_failed": bool(body.get("sentinel_failed", False)),
            })
        return out

    def get_cell_sentinel_failure_rate(self, cell_id: str) -> tuple[float, int, int]:
        """Compute `(failure_rate, failed_count, total_receipts)` directly from stored receipts."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT body FROM receipts WHERE cell_id = ?",
                (cell_id,),
            ).fetchall()
        total = len(rows)
        if total == 0:
            return 0.0, 0, 0
        failed = 0
        for (raw_body,) in rows:
            body = decode(raw_body)
            reasons = body.get("reasons") or ()
            if bool(body.get("sentinel_failed")) or any(
                isinstance(r, str) and "SENTINEL" in r.upper() for r in reasons
            ):
                failed += 1
        return failed / total, failed, total

    def save_recalibration_model(self, cell_id: str, model: Mapping[str, Any], *, now: float | None = None) -> None:
        ts = time.time() if now is None else float(now)
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                c.execute(
                    "INSERT INTO recalibration_models(cell_id, model_json, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(cell_id) DO UPDATE SET model_json = excluded.model_json, updated_at = excluded.updated_at",
                    (cell_id, canonical(dict(model)), ts),
                )
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise

    def load_recalibration_model(self, cell_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT model_json FROM recalibration_models WHERE cell_id = ?",
                (cell_id,),
            ).fetchone()
        return decode(row[0]) if row else None

    def record_canary_run(self, cell_id: str, report: Mapping[str, Any], *, now: float | None = None) -> None:
        ts = time.time() if now is None else float(now)
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                c.execute(
                    "INSERT INTO canary_history(cell_id, run_at, tier, drifted, linf, mean_abs_diff, t_stat, report_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        cell_id,
                        ts,
                        str(report.get("severity", report.get("tier", "OK"))),
                        1 if report.get("drifted") else 0,
                        float(report.get("linf", 0.0)),
                        float(report.get("mean_abs_shift", report.get("mean_abs_diff", 0.0))),
                        float(report.get("t_stat", 0.0)),
                        canonical(dict(report)),
                    ),
                )
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise

    def list_canary_history(self, cell_id: str | None = None, *, limit: int = 30) -> list[dict[str, Any]]:
        with self._conn() as c:
            if cell_id is not None:
                rows = c.execute(
                    "SELECT id, cell_id, run_at, tier, drifted, linf, mean_abs_diff, t_stat "
                    "FROM canary_history WHERE cell_id = ? ORDER BY run_at DESC LIMIT ?",
                    (cell_id, max(1, int(limit))),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT id, cell_id, run_at, tier, drifted, linf, mean_abs_diff, t_stat "
                    "FROM canary_history ORDER BY run_at DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
        return [
            {
                "id": r[0],
                "cell_id": r[1],
                "run_at": r[2],
                "tier": r[3],
                "drifted": bool(r[4]),
                "linf": r[5],
                "mean_abs_diff": r[6],
                "t_stat": r[7],
            }
            for r in rows
        ]

    def get_cell_status(self, cell_id: str) -> str:
        with self._conn() as c:
            row = c.execute("SELECT status FROM cells WHERE cell_id = ?", (cell_id,)).fetchone()
        return row[0] if row else "SPECIFICATION_NOT_MODEL_EVALUATED"

    def get_cell_threshold(self, cell_id: str) -> float | None:
        with self._conn() as c:
            row = c.execute("SELECT selected_threshold FROM cells WHERE cell_id = ?", (cell_id,)).fetchone()
        if not row or row[0] is None:
            return None
        return float(row[0])

    def set_cell_status(
        self,
        cell_id: str,
        status: str,
        *,
        suspend_reason: str | None = None,
        selected_threshold: float | None = None,
        now: float | None = None,
    ) -> None:
        if status not in CALIBRATION_STATUSES:
            raise AutoError("CALIBRATION_STATUS_INVALID")
        ts = time.time() if now is None else float(now)
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                if selected_threshold is not None:
                    cur = c.execute(
                        "UPDATE cells SET status = ?, updated_at = ?, suspend_reason = ?, selected_threshold = ? WHERE cell_id = ?",
                        (status, ts, suspend_reason, float(selected_threshold), cell_id),
                    )
                else:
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
        attestation: Mapping[str, Any] | None = None,
        secret_key: bytes | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Record an attested local ground-truth outcome for a stored receipt."""
        if not isinstance(label_source, str):
            raise AutoError("OUTCOME_LABEL_SOURCE_INVALID")
        source = label_source.strip()
        if source.lower() in _FORBIDDEN_LABEL_SOURCES:
            raise AutoError("OUTCOME_SELF_LABELING_FORBIDDEN")
        if source not in ALLOWED_LABEL_SOURCES:
            raise AutoError("OUTCOME_LABEL_SOURCE_INVALID")
        token_hash = self._verify_attestation(source, receipt_sha256, attestation, secret_key)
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
                if source == "deterministic_test":
                    found = c.execute(
                        "SELECT 1 FROM broker_test_evidence WHERE evidence_hash = ?", (token_hash,)
                    ).fetchone()
                    if not found:
                        raise AutoError("OUTCOME_ATTESTATION_INVALID")
                try:
                    c.execute(
                        "INSERT INTO used_attestations(token_hash, used_at) VALUES (?, ?)",
                        (token_hash, ts),
                    )
                except sqlite3.IntegrityError:
                    raise AutoError("OUTCOME_ATTESTATION_INVALID") from None
                c.execute(
                    "INSERT INTO outcomes(receipt_sha256, cell_id, observed_outcome, correct, label_source, recorded_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (receipt_sha256, cell_id, str(observed_outcome), 1 if correct else 0, source, ts),
                )
                c.execute("COMMIT")
                return {"receipt_sha256": receipt_sha256, "cell_id": cell_id, "correct": bool(correct)}
            except Exception:
                c.execute("ROLLBACK")
                raise

    def _verify_attestation(
        self,
        source: str,
        receipt_sha256: str,
        attestation: Mapping[str, Any] | None,
        secret_key: bytes | None,
    ) -> str:
        """Check the proof for a label and return the single-use key it consumes."""
        if not isinstance(attestation, Mapping):
            raise AutoError("OUTCOME_ATTESTATION_INVALID")
        if source == "deterministic_test":
            evidence_hash = attestation.get("evidence_hash")
            if not isinstance(evidence_hash, str) or not evidence_hash:
                raise AutoError("OUTCOME_ATTESTATION_INVALID")
            return evidence_hash
        nonce = attestation.get("nonce")
        mac = attestation.get("hmac")
        if not isinstance(nonce, str) or not nonce or not isinstance(mac, str) or not mac:
            raise AutoError("OUTCOME_ATTESTATION_INVALID")
        if not isinstance(receipt_sha256, str):
            raise AutoError("OUTCOME_ATTESTATION_INVALID")
        key = secret_key if secret_key is not None else self._local_attestation_key()
        if not hmac.compare_digest(_attestation_digest(key, receipt_sha256, nonce), mac):
            raise AutoError("OUTCOME_ATTESTATION_INVALID")
        return _token_hash(receipt_sha256, nonce, mac)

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
