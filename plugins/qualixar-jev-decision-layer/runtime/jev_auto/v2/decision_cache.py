"""Decision answer cache & idempotency store (STRAT-07).

Caches validated raw provider answers (NEVER composed verdicts, so calibration
caps and thresholds always re-apply) keyed by:
  sha256(shape_sha256, input_sha256, facts_sha256, sorted media sha256s,
         model_requested, policy_fingerprint)

TTL: 24 hours. NEVER caches `restricted` data and never crosses a policy change.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..common import canonical, decode, digest, private_dir, trusted_path

DEFAULT_CACHE_DB = "v2_decision_cache.sqlite3"
DEFAULT_CACHE_TTL_SECONDS = 24.0 * 3600.0


def resolve_cache_db_path(root: Path | str) -> Path:
    return Path(root).expanduser() / DEFAULT_CACHE_DB


def build_decision_cache_key(
    *,
    shape_sha256: str,
    input_state: Any,
    facts: Mapping[str, Any] | None,
    media_sha256s: Sequence[str],
    model_requested: str,
    policy_fingerprint: str,
) -> str:
    return digest({
        "shape_sha256": str(shape_sha256),
        "input_sha256": digest(input_state),
        "facts_sha256": digest(dict(facts or {})),
        "media_sha256s": sorted(str(s) for s in media_sha256s),
        "model_requested": str(model_requested),
        "policy_fingerprint": str(policy_fingerprint),
    })


class DecisionCache:
    """Private 0600 SQLite WAL cache for non-restricted raw provider answers."""

    def __init__(self, db_path: Path | str, *, ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS) -> None:
        self.path = Path(db_path).expanduser().absolute()
        self.ttl_seconds = float(ttl_seconds)
        private_dir(self.path.parent)
        trusted_path(self.path)
        self._init_schema()

    @contextlib.contextmanager
    def _conn(self):
        trusted_path(self.path)
        old = os.umask(0o077)
        try:
            conn = sqlite3.connect(self.path, timeout=2.0, isolation_level=None)
        finally:
            os.umask(old)
        if os.name != "nt" and self.path.exists():
            self.path.chmod(0o600)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=2000")
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS answer_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model_requested TEXT NOT NULL,
                    model_served TEXT,
                    answers_json BLOB NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                );
                """
            )

    def get(
        self,
        cache_key: str,
        *,
        data_classification: str,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        if data_classification == "restricted":
            return None
        ts = time.time() if now is None else float(now)
        with self._conn() as c:
            row = c.execute(
                "SELECT provider, model_requested, model_served, answers_json, expires_at "
                "FROM answer_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if not row:
            return None
        provider, model_req, model_srv, ans_blob, exp_at = row
        if ts >= float(exp_at):
            return None
        return {
            "provider": provider,
            "model_requested": model_req,
            "model_served": model_srv,
            "answers": decode(ans_blob),
            "usage": {"input_tokens": 0, "by_modality": {}},
            "elapsed_ms": 0.0,
            "cache_hit": True,
        }

    def put(
        self,
        cache_key: str,
        *,
        data_classification: str,
        provider: str,
        model_requested: str,
        model_served: str | None,
        answers: Mapping[str, Any],
        now: float | None = None,
    ) -> bool:
        if data_classification == "restricted":
            return False
        ts = time.time() if now is None else float(now)
        exp = ts + self.ttl_seconds
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                c.execute(
                    "INSERT INTO answer_cache(cache_key, provider, model_requested, model_served, answers_json, created_at, expires_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(cache_key) DO UPDATE SET "
                    "answers_json=excluded.answers_json, model_served=excluded.model_served, "
                    "created_at=excluded.created_at, expires_at=excluded.expires_at",
                    (cache_key, str(provider), str(model_requested), model_served, canonical(dict(answers)), ts, exp),
                )
                c.execute("DELETE FROM answer_cache WHERE expires_at <= ?", (ts,))
                c.execute("COMMIT")
                return True
            except Exception:
                c.execute("ROLLBACK")
                return False
