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

RECEIPT_V2_SCHEMA = "adl.receipt.v2.1"
GENESIS_HASH = "0" * 64
_FORBIDDEN_LABEL_SOURCES = frozenset({"gd2", "gemini-decision-2", "synthesizer", "model_self"})
FORBIDDEN_LABEL_SOURCES = _FORBIDDEN_LABEL_SOURCES

DEFAULT_CAL_DB = "v2_calibration_ledger.sqlite3"
LEGACY_CAL_DB = "v2_calibration.sqlite3"
# A ground-truth label must come from a person acting in a local UI, a console-registered
# broker test contract, a verified human shortlist pick, or a Tier-B deferred/host resolver.
TIER_A_LABEL_SOURCES = frozenset({"deterministic_test", "human_ui", "human_selection"})
TIER_B_LABEL_SOURCES = frozenset({"deferred_metric", "host_completion"})
ALLOWED_LABEL_SOURCES = TIER_A_LABEL_SOURCES | TIER_B_LABEL_SOURCES
_ATTESTATION_KEY_BYTES = 32
_SQLITE_SIDECARS = ("-wal", "-shm")
_CONTRACT_ID_RE = __import__("re").compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")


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


def _attestation_digest(
    key: bytes,
    receipt_sha256: str,
    nonce: str,
    correct: bool,
    observed_outcome: str,
) -> str:
    outcome_sha = hashlib.sha256(str(observed_outcome).encode("utf-8")).hexdigest()
    msg = f"{receipt_sha256}|{nonce}|{int(bool(correct))}|{outcome_sha}".encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def _key_id(key: bytes) -> str:
    return hashlib.sha256(key).hexdigest()[:12]


def compute_git_tree_sha256(workspace_path: str | Path | None) -> str | None:
    """Compute a deterministic digest of `git rev-parse HEAD` + `git diff --binary` (F-003)."""
    import subprocess as _subprocess

    if not workspace_path:
        return None
    ws = Path(workspace_path).expanduser()
    if not ws.is_dir():
        return None
    try:
        head = _subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ws),
            capture_output=True,
            timeout=10,
            check=False,
        )
        if head.returncode != 0:
            return None
        diff = _subprocess.run(
            ["git", "diff", "--binary", "HEAD"],
            cwd=str(ws),
            capture_output=True,
            timeout=15,
            check=False,
        )
        untracked = _subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(ws),
            capture_output=True,
            timeout=10,
            check=False,
        )
        h = hashlib.sha256()
        h.update(head.stdout.strip())
        h.update(b"\x00")
        h.update(diff.stdout)
        h.update(b"\x00")
        h.update(untracked.stdout)
        return h.hexdigest()
    except (OSError, _subprocess.TimeoutExpired):
        return None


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


def _normalize_verification_contract(contract: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Validate and canonicalize a pre-decision deterministic test verification contract."""
    if contract is None:
        return None
    if not isinstance(contract, Mapping):
        raise AutoError("VERIFICATION_CONTRACT_INVALID")
    raw_argv = contract.get("command_argv")
    if not isinstance(raw_argv, Sequence) or isinstance(raw_argv, (str, bytes)) or not raw_argv:
        raise AutoError("VERIFICATION_CONTRACT_INVALID")
    argv = [str(a) for a in raw_argv if isinstance(a, (str, int, float)) and str(a)]
    if len(argv) != len(raw_argv):
        raise AutoError("VERIFICATION_CONTRACT_INVALID")
    expected_rc = contract.get("expected_exit_code", 0)
    if isinstance(expected_rc, bool) or not isinstance(expected_rc, int):
        raise AutoError("VERIFICATION_CONTRACT_INVALID")
    out: dict[str, Any] = {
        "command_argv": argv,
        "command_digest": digest(argv),
        "expected_exit_code": int(expected_rc),
    }
    for opt_key in ("contract_id", "cwd", "git_tree_sha256", "workspace_path"):
        val = contract.get(opt_key)
        if isinstance(val, str) and val.strip():
            out[opt_key] = val.strip()
    if isinstance(contract.get("outcome_semantics"), Mapping):
        out["outcome_semantics"] = dict(contract["outcome_semantics"])
    label = contract.get("label")
    if isinstance(label, str) and label.strip():
        out["label"] = label.strip()[:120]
    return out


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
    verification_contract: Mapping[str, Any] | None = None,
    policy_fingerprint: str | None = None,
    policy_mtime: float | None = None,
    context_preview: str | None = None,
    context_sha256: str | None = None,
    fact_provenance: Mapping[str, Any] | None = None,
    cache_hit: bool = False,
    files_api_cleanup: Sequence[Mapping[str, Any]] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Construct a deterministic, SHA-256 hash-chained adl.receipt.v2.1 record."""
    ts = time.time() if now is None else float(now)
    cell_id = make_cell_id(recipe_id, version, shape_sha256, provider, model_requested, language)
    q_probs = (
        dict(verdict.get("question_probs"))
        if isinstance(verdict.get("question_probs"), Mapping)
        else {}
    )
    rel_cond_probs = (
        dict(verdict.get("release_condition_probs"))
        if isinstance(verdict.get("release_condition_probs"), Mapping)
        else {}
    )
    recalibrated = bool(verdict.get("recalibrated", False))
    cal_epoch = int(verdict.get("calibrator_epoch", 1 if recalibrated else 0) or 0)
    raw_q_probs = (
        dict(verdict.get("raw_question_probs"))
        if isinstance(verdict.get("raw_question_probs"), Mapping)
        else (dict(q_probs) if not recalibrated and cal_epoch == 0 else {})
    )
    raw_gp = (
        verdict.get("raw_governing_prob")
        if "raw_governing_prob" in verdict
        else (verdict.get("governing_prob") if not recalibrated and cal_epoch == 0 else None)
    )
    norm_contract = _normalize_verification_contract(verification_contract)
    safe_preview: str | None = None
    if data_classification != "restricted" and isinstance(context_preview, str) and context_preview.strip():
        safe_preview = context_preview.strip()[:240]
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
        "rule_kind": verdict.get("rule_kind"),
        "calibration_status": verdict.get("calibration_status", "SPECIFICATION_NOT_MODEL_EVALUATED"),
        "capped_by_calibration": bool(verdict.get("capped_by_calibration", False)),
        "governing_prob": verdict.get("governing_prob"),
        "raw_governing_prob": raw_gp,
        "release_condition_probs": rel_cond_probs,
        "sentinel_failed": bool(verdict.get("sentinel_failed", False)),
        "recalibrated": recalibrated,
        "calibrator_epoch": cal_epoch,
        "confidence_drift_codes": list(verdict.get("confidence_drift_codes", [])),
        "question_probs": q_probs,
        "raw_question_probs": raw_q_probs,
        "reasons": list(verdict.get("reasons", [])),
        "usage": dict(usage or {}),
        "elapsed_ms": elapsed_ms,
        "cache_hit": bool(cache_hit),
        "execution_authorized": False,
    }
    if norm_contract is not None:
        body["verification_contract"] = norm_contract
    if policy_fingerprint:
        body["policy_fingerprint"] = str(policy_fingerprint)
    if policy_mtime is not None:
        body["policy_mtime"] = float(policy_mtime)
    if safe_preview is not None:
        body["context_preview"] = safe_preview
    if context_sha256:
        body["context_sha256"] = str(context_sha256)
    if isinstance(fact_provenance, Mapping) and fact_provenance:
        body["fact_provenance"] = dict(fact_provenance)
    if files_api_cleanup:
        body["files_api_cleanup"] = [dict(x) for x in files_api_cleanup]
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
                    receipt_sha256 TEXT,
                    cell_id TEXT,
                    command_digest TEXT NOT NULL,
                    exit_code INTEGER NOT NULL,
                    output_hash TEXT NOT NULL,
                    derived_correct INTEGER NOT NULL DEFAULT 0,
                    evidence_hmac TEXT,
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
                CREATE TABLE IF NOT EXISTS verification_contracts (
                    contract_id TEXT PRIMARY KEY,
                    recipe_id TEXT NOT NULL,
                    workspace_path TEXT NOT NULL,
                    command_argv BLOB NOT NULL,
                    cwd TEXT NOT NULL,
                    expected_exit_code INTEGER NOT NULL,
                    outcome_semantics BLOB NOT NULL,
                    created_at REAL NOT NULL,
                    created_by TEXT NOT NULL,
                    contract_hmac TEXT NOT NULL
                );
                """
            )
            c.execute("BEGIN IMMEDIATE")
            try:
                cols = {row[1] for row in c.execute("PRAGMA table_info(cells)").fetchall()}
                for cname, cdef in (
                    ("selected_threshold", "REAL"),
                    ("certified_holm_bins_json", "BLOB"),
                ):
                    if cname not in cols:
                        try:
                            c.execute(f"ALTER TABLE cells ADD COLUMN {cname} {cdef}")
                        except sqlite3.OperationalError as err:
                            if "duplicate column name" not in str(err).lower():
                                raise
                ev_cols = {row[1] for row in c.execute("PRAGMA table_info(broker_test_evidence)").fetchall()}
                for col_name, col_def in (
                    ("receipt_sha256", "TEXT"),
                    ("cell_id", "TEXT"),
                    ("derived_correct", "INTEGER"),
                    ("evidence_hmac", "TEXT"),
                    ("eligible_for_certification", "INTEGER NOT NULL DEFAULT 1"),
                    ("key_id", "TEXT"),
                ):
                    if col_name not in ev_cols:
                        try:
                            c.execute(f"ALTER TABLE broker_test_evidence ADD COLUMN {col_name} {col_def}")
                        except sqlite3.OperationalError as err:
                            if "duplicate column name" not in str(err).lower():
                                raise
                out_cols = {row[1] for row in c.execute("PRAGMA table_info(outcomes)").fetchall()}
                if "trust_tier" not in out_cols:
                    try:
                        c.execute("ALTER TABLE outcomes ADD COLUMN trust_tier TEXT NOT NULL DEFAULT 'A'")
                    except sqlite3.OperationalError as err:
                        if "duplicate column name" not in str(err).lower():
                            raise
                # Deduplicate any legacy multi-outcome rows before creating unique index per receipt
                c.execute(
                    "DELETE FROM outcomes WHERE id NOT IN ("
                    "SELECT MIN(id) FROM outcomes GROUP BY receipt_sha256)"
                )
                c.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_outcomes_receipt_unique ON outcomes(receipt_sha256)"
                )
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise

    def _key_path(self) -> Path:
        return self.path.with_name(self.path.name + ".attest.key")

    def _read_or_create_file_key(self, *, create: bool = True) -> bytes | None:
        key_path = self._key_path()
        if key_path.is_symlink():
            raise AutoError("OUTCOME_ATTESTATION_INVALID")
        if not key_path.exists():
            if not create:
                return None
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

    def _local_attestation_key(self) -> bytes:
        """Load or create the private attestation key (fail closed on Keychain read error; F-013)."""
        if self._credential_store is not None:
            try:
                val = self._credential_store.get("attestation-hmac")
            except Exception:
                # Transient Keychain read error MUST NOT silently rotate the key (F-013)
                raise AutoError("ATTESTATION_KEY_UNAVAILABLE") from None
            if isinstance(val, str) and len(val) >= 32:
                return bytes.fromhex(val) if len(val) == 64 else val.encode("utf-8")
            # Absent in credential store: migrate existing file key if present, else create once
            existing_file = self._read_or_create_file_key(create=False)
            chosen = existing_file if existing_file is not None else secrets.token_bytes(_ATTESTATION_KEY_BYTES)
            try:
                self._credential_store.put("attestation-hmac", chosen.hex())
            except Exception:
                raise AutoError("ATTESTATION_KEY_UNAVAILABLE") from None
            return chosen
        key = self._read_or_create_file_key(create=True)
        assert key is not None
        return key

    def mint_human_ui_attestation(
        self,
        receipt_sha256: str,
        *,
        correct: bool = True,
        observed_outcome: str = "",
        secret_key: bytes | None = None,
    ) -> dict[str, str]:
        """Mint a single-use label-bound token for one receipt (F-014)."""
        key = secret_key if secret_key is not None else self._local_attestation_key()
        nonce = secrets.token_hex(16)
        return {
            "nonce": nonce,
            "hmac": _attestation_digest(key, receipt_sha256, nonce, bool(correct), str(observed_outcome)),
        }

    def _contract_mac(
        self,
        *,
        contract_id: str,
        recipe_id: str,
        workspace_path: str,
        command_argv: bytes,
        cwd: str,
        expected_exit_code: int,
        outcome_semantics: bytes,
    ) -> str:
        key = self._local_attestation_key()
        msg = (
            f"contract:{contract_id}:{recipe_id}:{workspace_path}:{cwd}:{int(expected_exit_code)}:"
            f"{hashlib.sha256(command_argv).hexdigest()}:{hashlib.sha256(outcome_semantics).hexdigest()}"
        ).encode("utf-8")
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def create_verification_contract(
        self,
        *,
        contract_id: str,
        recipe_id: str,
        workspace_path: str | Path,
        command_argv: Sequence[str],
        cwd: str | Path | None = None,
        expected_exit_code: int = 0,
        outcome_semantics: Mapping[str, Any] | None = None,
        created_by: str = "console",
        now: float | None = None,
    ) -> dict[str, Any]:
        """Register a human-authored verification contract for a (workspace, recipe) pair (F-003)."""
        from .user_policy import _canonical_fs_path

        cid = str(contract_id).strip()
        if not _CONTRACT_ID_RE.match(cid):
            raise AutoError("VERIFICATION_CONTRACT_INVALID")
        argv = [str(a) for a in command_argv if isinstance(a, (str, int, float)) and str(a)]
        if not argv or len(argv) != len(command_argv):
            raise AutoError("VERIFICATION_CONTRACT_INVALID")
        if isinstance(expected_exit_code, bool) or not isinstance(expected_exit_code, int):
            raise AutoError("VERIFICATION_CONTRACT_INVALID")
        ws_canon = str(_canonical_fs_path(workspace_path))
        cwd_canon = str(_canonical_fs_path(cwd if cwd is not None else workspace_path))
        sem = dict(outcome_semantics) if isinstance(outcome_semantics, Mapping) else {
            "release_actions": ["ship", "ready_to_publish", "allow", "promote", "sufficient", "dispatch"],
            "correct_if_release": "exit_code == expected",
            "count_non_release": False,
        }
        argv_blob = canonical(argv)
        sem_blob = canonical(sem)
        mac = self._contract_mac(
            contract_id=cid,
            recipe_id=str(recipe_id),
            workspace_path=ws_canon,
            command_argv=argv_blob,
            cwd=cwd_canon,
            expected_exit_code=int(expected_exit_code),
            outcome_semantics=sem_blob,
        )
        ts = time.time() if now is None else float(now)
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                c.execute(
                    "INSERT INTO verification_contracts("
                    "contract_id, recipe_id, workspace_path, command_argv, cwd, expected_exit_code, "
                    "outcome_semantics, created_at, created_by, contract_hmac"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(contract_id) DO UPDATE SET "
                    "recipe_id=excluded.recipe_id, workspace_path=excluded.workspace_path, "
                    "command_argv=excluded.command_argv, cwd=excluded.cwd, "
                    "expected_exit_code=excluded.expected_exit_code, outcome_semantics=excluded.outcome_semantics, "
                    "created_at=excluded.created_at, created_by=excluded.created_by, contract_hmac=excluded.contract_hmac",
                    (cid, str(recipe_id), ws_canon, argv_blob, cwd_canon, int(expected_exit_code), sem_blob, ts, str(created_by), mac),
                )
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        return {
            "contract_id": cid,
            "recipe_id": str(recipe_id),
            "workspace_path": ws_canon,
            "command_argv": argv,
            "cwd": cwd_canon,
            "expected_exit_code": int(expected_exit_code),
            "outcome_semantics": sem,
            "created_at": ts,
            "created_by": str(created_by),
        }

    def get_verification_contract(self, contract_id: str) -> dict[str, Any] | None:
        if not isinstance(contract_id, str) or not contract_id.strip():
            return None
        with self._conn() as c:
            row = c.execute(
                "SELECT contract_id, recipe_id, workspace_path, command_argv, cwd, expected_exit_code, "
                "outcome_semantics, created_at, created_by, contract_hmac "
                "FROM verification_contracts WHERE contract_id = ?",
                (contract_id.strip(),),
            ).fetchone()
        if not row:
            return None
        cid, rid, ws, argv_blob, cwd, exp_rc, sem_blob, created_at, created_by, stored_mac = row
        expected_mac = self._contract_mac(
            contract_id=str(cid),
            recipe_id=str(rid),
            workspace_path=str(ws),
            command_argv=bytes(argv_blob),
            cwd=str(cwd),
            expected_exit_code=int(exp_rc),
            outcome_semantics=bytes(sem_blob),
        )
        if not isinstance(stored_mac, str) or not hmac.compare_digest(stored_mac, expected_mac):
            raise AutoError("VERIFICATION_CONTRACT_INVALID")
        return {
            "contract_id": str(cid),
            "recipe_id": str(rid),
            "workspace_path": str(ws),
            "command_argv": list(decode(argv_blob)),
            "cwd": str(cwd),
            "expected_exit_code": int(exp_rc),
            "outcome_semantics": dict(decode(sem_blob)),
            "created_at": float(created_at),
            "created_by": str(created_by),
        }

    def list_verification_contracts(self) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT contract_id, recipe_id, workspace_path, command_argv, cwd, expected_exit_code, "
                "outcome_semantics, created_at, created_by FROM verification_contracts ORDER BY created_at DESC"
            ).fetchall()
        return [
            {
                "contract_id": r[0],
                "recipe_id": r[1],
                "workspace_path": r[2],
                "command_argv": list(decode(r[3])),
                "cwd": r[4],
                "expected_exit_code": int(r[5]),
                "outcome_semantics": dict(decode(r[6])),
                "created_at": float(r[7]),
                "created_by": r[8],
            }
            for r in rows
        ]

    def _evidence_mac(
        self,
        *,
        evidence_hash: str,
        receipt_sha256: str,
        cell_id: str,
        command_digest: str,
        exit_code: int,
        output_hash: str,
        derived_correct: int | None,
    ) -> str:
        key = self._local_attestation_key()
        dc_str = "NULL" if derived_correct is None else str(int(derived_correct))
        msg = (
            f"broker-test:{evidence_hash}:{receipt_sha256}:{cell_id}:"
            f"{command_digest}:{int(exit_code)}:{output_hash}:{dc_str}"
        ).encode("utf-8")
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def record_broker_test_evidence(
        self,
        *,
        command_digest: str,
        exit_code: int,
        output_hash: str,
        receipt_sha256: str | None = None,
        expected_exit_code: int = 0,
        derived_correct_override: bool | None = None,
        eligible_for_certification: bool = True,
        now: float | None = None,
    ) -> str:
        """Store a cryptographically signed test result the broker itself observed, bound to a receipt."""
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
        if not eligible_for_certification:
            derived_correct: int | None = None
        elif derived_correct_override is not None:
            derived_correct = 1 if derived_correct_override else 0
        else:
            derived_correct = 1 if int(exit_code) == int(expected_exit_code) else 0
        bound_receipt = str(receipt_sha256).strip() if isinstance(receipt_sha256, str) and receipt_sha256.strip() else ""
        bound_cell = ""
        kid = _key_id(self._local_attestation_key())
        with self._conn() as c:
            if bound_receipt:
                rrow = c.execute(
                    "SELECT cell_id FROM receipts WHERE receipt_sha256 = ?",
                    (bound_receipt,),
                ).fetchone()
                if not rrow:
                    raise AutoError("RECEIPT_NOT_FOUND")
                bound_cell = str(rrow[0])
            evidence_hash = digest({
                "receipt_sha256": bound_receipt,
                "cell_id": bound_cell,
                "command_digest": command_digest,
                "exit_code": exit_code,
                "output_hash": output_hash,
                "derived_correct": derived_correct,
                "eligible_for_certification": bool(eligible_for_certification),
                "recorded_at": ts,
                "nonce": secrets.token_hex(8),
            })
            ev_mac = self._evidence_mac(
                evidence_hash=evidence_hash,
                receipt_sha256=bound_receipt,
                cell_id=bound_cell,
                command_digest=command_digest,
                exit_code=exit_code,
                output_hash=output_hash,
                derived_correct=derived_correct,
            )
            c.execute(
                "INSERT INTO broker_test_evidence("
                "evidence_hash, receipt_sha256, cell_id, command_digest, exit_code, "
                "output_hash, derived_correct, evidence_hmac, eligible_for_certification, key_id, recorded_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    evidence_hash,
                    bound_receipt or None,
                    bound_cell or None,
                    command_digest,
                    exit_code,
                    output_hash,
                    derived_correct,
                    ev_mac,
                    1 if eligible_for_certification else 0,
                    kid,
                    ts,
                ),
            )
        return evidence_hash

    def run_broker_test_command(
        self,
        cmd_args: Sequence[str],
        *,
        receipt_sha256: str,
        timeout_seconds: float = 120.0,
    ) -> dict[str, Any]:
        """Execute a pre-bound deterministic test contract inside the trusted broker boundary (F-003)."""
        import subprocess as _subprocess

        argv = [str(a) for a in cmd_args if str(a)]
        if not argv:
            raise AutoError("TEST_COMMAND_REQUIRED")
        if not isinstance(receipt_sha256, str) or not receipt_sha256.strip():
            raise AutoError("RECEIPT_NOT_FOUND")
        with self._conn() as c:
            row = c.execute(
                "SELECT cell_id, body FROM receipts WHERE receipt_sha256 = ?",
                (receipt_sha256.strip(),),
            ).fetchone()
            if not row:
                raise AutoError("RECEIPT_NOT_FOUND")
        body = decode(row[1])
        contract = body.get("verification_contract")
        if not isinstance(contract, Mapping):
            raise AutoError("VERIFICATION_CONTRACT_REQUIRED")
        expected_argv = contract.get("command_argv")
        expected_digest = contract.get("command_digest")
        expected_rc = contract.get("expected_exit_code", 0)
        if not isinstance(expected_argv, list) or not expected_argv:
            raise AutoError("VERIFICATION_CONTRACT_INVALID")
        if argv != [str(x) for x in expected_argv] or (
            isinstance(expected_digest, str) and expected_digest and digest(argv) != expected_digest
        ):
            raise AutoError("TEST_CONTRACT_MISMATCH")
        if isinstance(expected_rc, bool) or not isinstance(expected_rc, int):
            raise AutoError("VERIFICATION_CONTRACT_INVALID")

        # F-003: Refuse if git tree changed since decision receipt was recorded
        bound_tree = contract.get("git_tree_sha256")
        run_cwd = contract.get("cwd") or contract.get("workspace_path")
        if isinstance(bound_tree, str) and bound_tree and isinstance(run_cwd, str) and run_cwd:
            current_tree = compute_git_tree_sha256(run_cwd)
            if current_tree != bound_tree:
                raise AutoError("TEST_TREE_CHANGED")

        try:
            proc = _subprocess.run(
                argv,
                cwd=str(run_cwd) if isinstance(run_cwd, str) and run_cwd and Path(run_cwd).is_dir() else None,
                capture_output=True,
                text=True,
                timeout=float(timeout_seconds),
                check=False,
            )
        except _subprocess.TimeoutExpired:
            raise AutoError("TEST_TIMEOUT") from None

        cmd_digest = digest(argv)
        out_hash = digest((proc.stdout or "") + (proc.stderr or ""))
        semantics = contract.get("outcome_semantics") if isinstance(contract.get("outcome_semantics"), Mapping) else None
        raw_action = str(body.get("raw_action") or body.get("action") or "")
        actual_action = str(body.get("action") or "")
        eligible = True
        if semantics is not None:
            rel_actions = {str(a) for a in (semantics.get("release_actions") or ())}
            count_non_rel = bool(semantics.get("count_non_release", False))
            is_release = (actual_action in rel_actions) or (
                bool(body.get("capped_by_calibration")) and raw_action in rel_actions
            )
            if not is_release and not count_non_rel:
                eligible = False

        derived_correct: bool | None = (int(proc.returncode) == int(expected_rc)) if eligible else None
        ev_hash = self.record_broker_test_evidence(
            command_digest=cmd_digest,
            exit_code=int(proc.returncode),
            output_hash=out_hash,
            receipt_sha256=receipt_sha256.strip(),
            expected_exit_code=int(expected_rc),
            derived_correct_override=derived_correct,
            eligible_for_certification=eligible,
        )
        return {
            "ok": bool(int(proc.returncode) == int(expected_rc)),
            "exit_code": int(proc.returncode),
            "expected_exit_code": int(expected_rc),
            "derived_correct": derived_correct,
            "eligible_for_certification": eligible,
            "receipt_sha256": receipt_sha256.strip(),
            "attestation": {
                "evidence_hash": ev_hash,
                "receipt_sha256": receipt_sha256.strip(),
                "command_digest": cmd_digest,
                "exit_code": int(proc.returncode),
                "output_hash": out_hash,
                "derived_correct": derived_correct,
                "eligible_for_certification": eligible,
            },
        }

    def has_verified_passing_test_evidence(self, workspace_path: str | Path | None = None, *, max_age_seconds: float = 3600.0) -> bool:
        """Return True iff broker observed a passing test evidence row for the current workspace tree."""
        cutoff = time.time() - max(1.0, float(max_age_seconds))
        cur_tree = compute_git_tree_sha256(workspace_path) if workspace_path else None
        with self._conn() as c:
            rows = c.execute(
                "SELECT e.exit_code, e.derived_correct, r.body "
                "FROM broker_test_evidence e LEFT JOIN receipts r ON e.receipt_sha256 = r.receipt_sha256 "
                "WHERE e.recorded_at >= ? ORDER BY e.recorded_at DESC LIMIT 20",
                (cutoff,),
            ).fetchall()
        for rc, dc, raw_body in rows:
            if int(rc) != 0:
                continue
            if cur_tree is not None and raw_body:
                body = decode(raw_body)
                vc = body.get("verification_contract") if isinstance(body, Mapping) else None
                if isinstance(vc, Mapping) and vc.get("git_tree_sha256") and vc.get("git_tree_sha256") != cur_tree:
                    continue
            return True
        return False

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
        verification_contract: Mapping[str, Any] | None = None,
        policy_fingerprint: str | None = None,
        policy_mtime: float | None = None,
        context_preview: str | None = None,
        context_sha256: str | None = None,
        fact_provenance: Mapping[str, Any] | None = None,
        cache_hit: bool = False,
        files_api_cleanup: Sequence[Mapping[str, Any]] | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Atomically append a hash-chained adl.receipt.v2.1 record."""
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
                    verification_contract=verification_contract,
                    policy_fingerprint=policy_fingerprint,
                    policy_mtime=policy_mtime,
                    context_preview=context_preview,
                    context_sha256=context_sha256,
                    fact_provenance=fact_provenance,
                    cache_hit=cache_hit,
                    files_api_cleanup=files_api_cleanup,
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
                "schema_version": body.get("schema_version"),
                "action": body.get("action"),
                "raw_action": body.get("raw_action"),
                "status": body.get("status"),
                "rule_kind": body.get("rule_kind"),
                "calibration_status": body.get("calibration_status"),
                "governing_prob": body.get("governing_prob"),
                "context_preview": body.get("context_preview"),
                "context_sha256": body.get("context_sha256"),
                "data_classification": body.get("data_classification"),
                "cache_hit": bool(body.get("cache_hit", False)),
                "sentinel_failed": bool(body.get("sentinel_failed", False)),
                "recalibrated": bool(body.get("recalibrated", False)),
            })
        return out

    def get_cell_outcomes_with_receipts(
        self,
        cell_id: str,
        *,
        for_certification: bool = False,
    ) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT o.receipt_sha256, o.correct, o.label_source, o.recorded_at, r.body, o.trust_tier "
                "FROM outcomes o JOIN receipts r ON o.receipt_sha256 = r.receipt_sha256 "
                "WHERE o.cell_id = ? ORDER BY o.id ASC",
                (cell_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for rsha, correct, source, rec_at, raw_body, trust_tier in rows:
            body = decode(raw_body)
            schema_v = str(body.get("schema_version") or "adl.receipt.v2")
            tier = str(trust_tier or ("A" if source in TIER_A_LABEL_SOURCES else "B"))
            cache_hit = bool(body.get("cache_hit", False))
            rule_kind = body.get("rule_kind")
            if for_certification:
                # F-020 / STRAT-01 / STRAT-07: exclude pre-2.1 receipts, cache hits, Tier-B labels,
                # and non-release receipts when certifying release precision.
                if schema_v != RECEIPT_V2_SCHEMA:
                    continue
                if cache_hit:
                    continue
                if tier != "A":
                    continue
                if rule_kind is not None and rule_kind not in ("release", "router"):
                    continue
            gp = body.get("governing_prob")
            parsed_gp = float(gp) if isinstance(gp, (int, float)) and not isinstance(gp, bool) else None
            recalibrated = bool(body.get("recalibrated", False))
            cal_epoch = int(body.get("calibrator_epoch", 1 if recalibrated else 0) or 0)
            raw_gp = body.get("raw_governing_prob")
            if isinstance(raw_gp, (int, float)) and not isinstance(raw_gp, bool):
                parsed_raw_gp: float | None = float(raw_gp)
            elif not recalibrated and cal_epoch == 0:
                parsed_raw_gp = parsed_gp
            else:
                parsed_raw_gp = None
            rel_cond_raw = body.get("release_condition_probs")
            parsed_rel_cond = (
                {
                    str(ck): float(cv)
                    for ck, cv in rel_cond_raw.items()
                    if isinstance(cv, (int, float)) and not isinstance(cv, bool)
                }
                if isinstance(rel_cond_raw, Mapping)
                else {}
            )
            q_probs = body.get("question_probs")
            parsed_qprobs = (
                {
                    str(qk): float(qv)
                    for qk, qv in q_probs.items()
                    if isinstance(qv, (int, float)) and not isinstance(qv, bool)
                }
                if isinstance(q_probs, Mapping)
                else {}
            )
            raw_q_probs = body.get("raw_question_probs")
            if isinstance(raw_q_probs, Mapping) and raw_q_probs:
                parsed_raw_qprobs = {
                    str(qk): float(qv)
                    for qk, qv in raw_q_probs.items()
                    if isinstance(qv, (int, float)) and not isinstance(qv, bool)
                }
            elif not recalibrated and cal_epoch == 0:
                parsed_raw_qprobs = dict(parsed_qprobs)
            else:
                parsed_raw_qprobs = {}
            out.append({
                "receipt_sha256": rsha,
                "correct": bool(correct),
                "label_source": source,
                "trust_tier": tier,
                "schema_version": schema_v,
                "rule_kind": rule_kind,
                "cache_hit": cache_hit,
                "recorded_at": rec_at,
                "governing_prob": parsed_gp,
                "raw_governing_prob": parsed_raw_gp,
                "release_condition_probs": parsed_rel_cond,
                "question_probs": parsed_qprobs,
                "raw_question_probs": parsed_raw_qprobs,
                "recalibrated": recalibrated,
                "calibrator_epoch": cal_epoch,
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

    def save_recalibration_model(self, cell_id: str, model: Mapping[str, Any], *, now: float | None = None) -> int:
        ts = time.time() if now is None else float(now)
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                prev = c.execute(
                    "SELECT model_json FROM recalibration_models WHERE cell_id = ?",
                    (cell_id,),
                ).fetchone()
                prev_epoch = int((decode(prev[0]) or {}).get("epoch", 0) or 0) if prev else 0
                next_epoch = prev_epoch + 1
                stored = {**dict(model), "epoch": next_epoch}
                c.execute(
                    "INSERT INTO recalibration_models(cell_id, model_json, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(cell_id) DO UPDATE SET model_json = excluded.model_json, updated_at = excluded.updated_at",
                    (cell_id, canonical(stored), ts),
                )
                c.execute("COMMIT")
                return next_epoch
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

    def save_certified_holm_bins(self, cell_id: str, bins: Sequence[Mapping[str, Any]]) -> None:
        """Persist held-out cert-split Holm-Bonferroni bins onto a certified cell."""
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                c.execute(
                    "UPDATE cells SET certified_holm_bins_json = ? WHERE cell_id = ?",
                    (canonical([dict(b) for b in bins]), cell_id),
                )
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise

    def load_certified_holm_bins(self, cell_id: str) -> list[dict[str, Any]] | None:
        """Return held-out cert-split Holm-Bonferroni bins ONLY when cell is CERTIFIED."""
        with self._conn() as c:
            row = c.execute(
                "SELECT status, certified_holm_bins_json FROM cells WHERE cell_id = ?",
                (cell_id,),
            ).fetchone()
        if not row or row[0] != "CERTIFIED" or not row[1]:
            return None
        parsed = decode(row[1])
        return list(parsed) if isinstance(parsed, list) and parsed else None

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
        token_hash = self._verify_attestation(
            source,
            receipt_sha256,
            attestation,
            secret_key,
            correct=bool(correct),
            observed_outcome=str(observed_outcome),
        )
        trust_tier = "A" if source in TIER_A_LABEL_SOURCES else "B"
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
                    ev_row = c.execute(
                        "SELECT receipt_sha256, cell_id, command_digest, exit_code, output_hash, "
                        "derived_correct, evidence_hmac, eligible_for_certification, key_id "
                        "FROM broker_test_evidence WHERE evidence_hash = ?",
                        (token_hash,),
                    ).fetchone()
                    if not ev_row:
                        raise AutoError("OUTCOME_ATTESTATION_INVALID")
                    ev_rsha, ev_cid, ev_cmd, ev_rc, ev_out, ev_corr, ev_mac, ev_elig, ev_kid = ev_row
                    if not ev_rsha or str(ev_rsha) != receipt_sha256:
                        raise AutoError("OUTCOME_ATTESTATION_RECEIPT_MISMATCH")
                    if ev_cid and str(ev_cid) != str(cell_id):
                        raise AutoError("OUTCOME_ATTESTATION_RECEIPT_MISMATCH")
                    if ev_elig == 0 or ev_corr is None:
                        raise AutoError("OUTCOME_NOT_CERTIFIABLE")
                    if bool(ev_corr) != bool(correct):
                        raise AutoError("OUTCOME_ATTESTATION_LABEL_MISMATCH")
                    cur_kid = _key_id(self._local_attestation_key())
                    if ev_kid and str(ev_kid) != cur_kid:
                        raise AutoError("ATTESTATION_KEY_ROTATED")
                    expected_mac = self._evidence_mac(
                        evidence_hash=token_hash,
                        receipt_sha256=str(ev_rsha),
                        cell_id=str(ev_cid or ""),
                        command_digest=str(ev_cmd),
                        exit_code=int(ev_rc),
                        output_hash=str(ev_out),
                        derived_correct=int(ev_corr),
                    )
                    if not isinstance(ev_mac, str) or not hmac.compare_digest(ev_mac, expected_mac):
                        raise AutoError("OUTCOME_ATTESTATION_INVALID")
                try:
                    c.execute(
                        "INSERT INTO used_attestations(token_hash, used_at) VALUES (?, ?)",
                        (token_hash, ts),
                    )
                except sqlite3.IntegrityError:
                    raise AutoError("OUTCOME_ATTESTATION_INVALID") from None
                already = c.execute(
                    "SELECT 1 FROM outcomes WHERE receipt_sha256 = ?",
                    (receipt_sha256,),
                ).fetchone()
                if already is not None:
                    raise AutoError("RECEIPT_ALREADY_LABELED")
                try:
                    c.execute(
                        "INSERT INTO outcomes(receipt_sha256, cell_id, observed_outcome, correct, label_source, trust_tier, recorded_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (receipt_sha256, cell_id, str(observed_outcome), 1 if correct else 0, source, trust_tier, ts),
                    )
                except sqlite3.IntegrityError:
                    raise AutoError("RECEIPT_ALREADY_LABELED") from None
                c.execute("COMMIT")
                return {
                    "receipt_sha256": receipt_sha256,
                    "cell_id": cell_id,
                    "correct": bool(correct),
                    "trust_tier": trust_tier,
                }
            except Exception:
                c.execute("ROLLBACK")
                raise

    def _verify_attestation(
        self,
        source: str,
        receipt_sha256: str,
        attestation: Mapping[str, Any] | None,
        secret_key: bytes | None,
        *,
        correct: bool = True,
        observed_outcome: str = "",
    ) -> str:
        """Check the label-bound proof for an outcome and return the single-use key it consumes (F-014)."""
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
        expected = _attestation_digest(key, receipt_sha256, nonce, bool(correct), str(observed_outcome))
        if not hmac.compare_digest(expected, mac):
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
