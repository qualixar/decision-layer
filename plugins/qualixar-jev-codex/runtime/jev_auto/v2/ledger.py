"""Shared SQLite WAL spend ledger. Amounts are integer nano-dollars.

One reservation is one immediate transaction. A monthly cap breach writes the
latch and commits it before the caller sees the failure. Transport retries are
not this module's job.
"""

from __future__ import annotations

import contextlib
import datetime
from decimal import Decimal, ROUND_HALF_UP
import math
import os
import sqlite3
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..common import AutoError, private_dir, trusted_path

NANO_USD_PER_USD = 1_000_000_000
GD2_NANO_USD_PER_INPUT_TOKEN = 100  # $0.10 / 1M input tokens
RESERVATION_MARGIN = 1.20
LOCK_BUSY_MS = 50
SHEDDING_ORDER = ("analytics", "router", "model_router", "media", "engineering_critical")

_SOFT_SHED = ("analytics", "router", "model_router")
_IMAGE_RATES = {"low": 280, "medium": 560, "high": 1120, "ultra_high": 2240}
_VIDEO_FRAME_RATES = {"low": 70, "medium": 70, "high": 280, "ultra_high": 280}
_PDF_RATES = {"low": 280, "medium": 560, "high": 1120}
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS reservations (
        reservation_id TEXT PRIMARY KEY,
        month TEXT NOT NULL,
        request_id TEXT NOT NULL,
        category TEXT NOT NULL,
        reserved_nano_usd INTEGER NOT NULL,
        settled_nano_usd INTEGER,
        status TEXT NOT NULL,
        created_at REAL NOT NULL,
        settled_at REAL
    )""",
    """CREATE TABLE IF NOT EXISTS latches (
        month TEXT PRIMARY KEY,
        latched_at REAL NOT NULL,
        reason TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS error_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at REAL NOT NULL,
        status_code INTEGER NOT NULL
    )""",
)


def estimate_modality_tokens(
    *,
    text_bytes: int = 0,
    images: Sequence[str] = (),
    videos: Sequence[Mapping[str, Any]] = (),
    audio_seconds: Sequence[float] = (),
    pdfs: Sequence[Mapping[str, Any]] = (),
    num_questions: int = 1,
) -> int:
    """Token estimate with the reservation margin applied once."""
    total = _text_tokens(text_bytes)
    total += _image_tokens(images)
    total += sum(_video_tokens(clip) for clip in videos)
    total += sum(_audio_tokens(seconds) for seconds in audio_seconds)
    total += sum(_pdf_tokens(pdf) for pdf in pdfs)
    questions = _question_count(num_questions)
    return _ceil_margin(total) + 64 * questions + 256


def tokens_to_nano_usd(
    tokens: int,
    *,
    rate_nano_per_token: int = GD2_NANO_USD_PER_INPUT_TOKEN,
) -> int:
    count = _nonneg_int(tokens, "TOKEN_COUNT")
    rate = _nonneg_int(rate_nano_per_token, "TOKEN_RATE")
    return count * rate


class SpendLedger:
    """Monthly nano-dollar cap with a local-only latch. One writer transaction."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        monthly_cap_usd: float | None = None,
        monthly_cap_nano_usd: int | None = None,
        soft_cap_ratio: float = 0.80,
        lock_timeout_ms: int = LOCK_BUSY_MS,
    ) -> None:
        cap = _resolve_cap(monthly_cap_usd, monthly_cap_nano_usd)
        if isinstance(soft_cap_ratio, bool) or not isinstance(soft_cap_ratio, (int, float)):
            raise AutoError("LEDGER_CAP")
        if not math.isfinite(float(soft_cap_ratio)) or not 0 < float(soft_cap_ratio) <= 1:
            raise AutoError("LEDGER_CAP")
        timeout_ms = _nonneg_int(lock_timeout_ms, "LEDGER_CAP")
        if timeout_ms <= 0:
            raise AutoError("LEDGER_CAP")
        path = _database_path(db_path)
        private_dir(path.parent)
        self.path = trusted_path(path)
        self.monthly_cap_nano_usd = cap
        self.soft_cap_ratio = float(soft_cap_ratio)
        self.lock_timeout_ms = timeout_ms
        self._init_schema()

    def reserve(
        self,
        *,
        request_id: str,
        estimated_tokens: int,
        category: str = "engineering_critical",
        now: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(request_id, str) or not request_id or "\x00" in request_id:
            raise AutoError("LEDGER_REQUEST")
        if category not in SHEDDING_ORDER:
            raise AutoError("LEDGER_CATEGORY")
        needed = tokens_to_nano_usd(estimated_tokens)
        month, stamp = _clock(now)
        with self._immediate() as conn:
            if _latched(conn, month):
                raise AutoError("LEDGER_LOCAL_ONLY_LATCHED")
            spent = _spent(conn, month)
            soft = int(self.monthly_cap_nano_usd * self.soft_cap_ratio)
            if spent >= soft and category in _SOFT_SHED:
                raise AutoError(f"SOFT_CAP_SHED_{category.upper()}")
            if spent + needed > self.monthly_cap_nano_usd:
                _write_latch(conn, month, stamp, "monthly_cap_exceeded")
                conn.execute("COMMIT")
                raise AutoError("MONTHLY_CAP_EXCEEDED")
            reservation_id = uuid.uuid4().hex
            conn.execute(
                """INSERT INTO reservations (
                    reservation_id, month, request_id, category, reserved_nano_usd,
                    settled_nano_usd, status, created_at, settled_at
                ) VALUES (?, ?, ?, ?, ?, NULL, 'reserved', ?, NULL)""",
                (reservation_id, month, request_id, category, needed, stamp),
            )
        return {
            "reservation_id": reservation_id,
            "reserved_nano_usd": needed,
            "month": month,
            "spent_nano_usd": spent + needed,
        }

    def settle(
        self,
        reservation_id: str,
        *,
        actual_input_tokens: int | None,
        now: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(reservation_id, str) or not reservation_id:
            raise AutoError("RESERVATION_NOT_FOUND")
        _, stamp = _clock(now)
        settled_nano = None if actual_input_tokens is None else tokens_to_nano_usd(actual_input_tokens)
        with self._immediate() as conn:
            row = conn.execute(
                """SELECT month, reserved_nano_usd, status FROM reservations
                   WHERE reservation_id=?""",
                (reservation_id,),
            ).fetchone()
            if row is None:
                raise AutoError("RESERVATION_NOT_FOUND")
            reserved_month, reserved, status = row
            if status != "reserved":
                raise AutoError("RESERVATION_NOT_OPEN")
            amount = int(reserved) if settled_nano is None else settled_nano
            updated = conn.execute(
                """UPDATE reservations
                   SET status='settled', settled_nano_usd=?, settled_at=?
                   WHERE reservation_id=? AND status='reserved'""",
                (amount, stamp, reservation_id),
            ).rowcount
            if updated != 1:
                raise AutoError("RESERVATION_NOT_OPEN")
        return {
            "reservation_id": reservation_id,
            "reserved_nano_usd": int(reserved),
            "settled_nano_usd": amount,
            "month": reserved_month,
            "status": "settled",
        }

    def record_provider_error(self, *, status_code: int, now: float | None = None) -> bool:
        if isinstance(status_code, bool) or not isinstance(status_code, int):
            raise AutoError("LEDGER_STATUS")
        month, stamp = _clock(now)
        with self._immediate() as conn:
            conn.execute(
                "INSERT INTO error_events (created_at, status_code) VALUES (?, ?)",
                (stamp, status_code),
            )
            reason = _error_latch_reason(conn, status_code, stamp)
            if reason is not None:
                _write_latch(conn, month, stamp, reason)
        return reason is not None

    def is_local_only_latched(self, *, month: str | None = None) -> bool:
        target = _month_or_now(month)
        conn = self._connect()
        try:
            return _latched(conn, target)
        finally:
            conn.close()

    def clear_latch(self, *, month: str | None = None) -> None:
        target = _month_or_now(month)
        with self._immediate() as conn:
            conn.execute("DELETE FROM latches WHERE month=?", (target,))

    def summary(self, *, month: str | None = None) -> dict[str, Any]:
        target = _month_or_now(month)
        conn = self._connect()
        try:
            reason = conn.execute(
                "SELECT reason FROM latches WHERE month=?",
                (target,),
            ).fetchone()
            return {
                "month": target,
                "spent_nano_usd": _spent(conn, target),
                "monthly_cap_nano_usd": self.monthly_cap_nano_usd,
                "soft_cap_nano_usd": int(self.monthly_cap_nano_usd * self.soft_cap_ratio),
                "latched": reason is not None,
                "latch_reason": None if reason is None else reason[0],
            }
        finally:
            conn.close()

    @contextlib.contextmanager
    def _immediate(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            try:
                conn.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                _raise_busy(exc)
            try:
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT")
            except AutoError:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            except sqlite3.OperationalError as exc:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                _raise_busy(exc)
        finally:
            conn.close()
            _lock_sidecars(self.path)

    def _connect(self) -> sqlite3.Connection:
        trusted_path(self.path)
        old = os.umask(0o077)
        try:
            conn = sqlite3.connect(
                self.path,
                timeout=self.lock_timeout_ms / 1000.0,
                isolation_level=None,
            )
        finally:
            os.umask(old)
        try:
            _lock_file(self.path)
            mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()
            if mode is None or str(mode[0]).lower() != "wal":
                raise AutoError("LEDGER_JOURNAL_MODE")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(f"PRAGMA busy_timeout={self.lock_timeout_ms}")
            _lock_sidecars(self.path)
            return conn
        except BaseException:
            conn.close()
            raise

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            for statement in _SCHEMA:
                conn.execute(statement)
        finally:
            conn.close()
            _lock_sidecars(self.path)


def _database_path(db_path: str | Path) -> Path:
    path = Path(db_path).expanduser()
    if not path.is_absolute():
        path = path.absolute()
    if path.parent == Path(path.anchor):
        raise AutoError("LEDGER_PATH")
    return path


def _text_tokens(text_bytes: int) -> int:
    return max(0, _plain_int(text_bytes, "TOKEN_COUNT"))


def _question_count(num_questions: int) -> int:
    return max(1, _plain_int(num_questions, "TOKEN_COUNT"))


def _image_tokens(images: Sequence[Any]) -> int:
    total = 0
    for item in images:
        if isinstance(item, str):
            resolution: Any = item
        elif isinstance(item, Mapping):
            resolution = item.get("resolution", item.get("media_resolution"))
        else:
            resolution = None
        rate = _IMAGE_RATES.get(resolution) if isinstance(resolution, str) else None
        if rate is None:
            raise AutoError("INVALID_MEDIA_RESOLUTION")
        total += rate
    return total


def _video_tokens(clip: Mapping[str, Any]) -> int:
    if not isinstance(clip, Mapping):
        raise AutoError("INVALID_MEDIA")
    raw_seconds = clip.get("clip_seconds")
    if raw_seconds is None:
        raw_seconds = clip.get("seconds", clip.get("duration_seconds"))
    seconds = _nonneg_float(raw_seconds, allow_zero=True)
    fps = _nonneg_float(clip.get("fps"), allow_zero=False)
    resolution = clip.get("resolution", clip.get("media_resolution"))
    frame_rate = _VIDEO_FRAME_RATES.get(resolution)
    if frame_rate is None:
        raise AutoError("INVALID_MEDIA_RESOLUTION")
    frames = math.ceil(seconds * fps) * frame_rate
    pacing = math.ceil(seconds) * max(32, math.ceil(9 * fps))
    return frames + pacing


def _audio_tokens(seconds: float) -> int:
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise AutoError("INVALID_MEDIA")
    if not math.isfinite(float(seconds)):
        raise AutoError("INVALID_MEDIA")
    return math.ceil(max(0.0, float(seconds))) * 32


def _pdf_tokens(pdf: Mapping[str, Any]) -> int:
    if not isinstance(pdf, Mapping):
        raise AutoError("INVALID_MEDIA")
    pages = _nonneg_int(pdf.get("pages"), "INVALID_MEDIA")
    text = _nonneg_int(pdf.get("extracted_text_bytes"), "INVALID_MEDIA")
    rate = _PDF_RATES.get(pdf.get("resolution"))
    if rate is None:
        raise AutoError("INVALID_MEDIA_RESOLUTION")
    return pages * rate + text


def _ceil_margin(total: int) -> int:
    """ceil(total * 1.20) without binary-float drift. Margin is 6/5."""
    if RESERVATION_MARGIN != 1.20:
        return math.ceil(total * RESERVATION_MARGIN)
    return (total * 6 + 4) // 5


def _resolve_cap(monthly_cap_usd: float | None, monthly_cap_nano_usd: int | None) -> int:
    """Dollars are the caller-facing cap. Nano-dollars stay exact inside the ledger."""
    if monthly_cap_nano_usd is None and monthly_cap_usd is None:
        monthly_cap_usd = 5.0
    nano_from_usd = None if monthly_cap_usd is None else _usd_to_nano(monthly_cap_usd)
    if monthly_cap_nano_usd is None:
        if nano_from_usd is None:
            raise AutoError("LEDGER_CAP")
        return nano_from_usd
    nano = _nonneg_int(monthly_cap_nano_usd, "LEDGER_CAP")
    if nano <= 0 or (nano_from_usd is not None and nano != nano_from_usd):
        raise AutoError("LEDGER_CAP")
    return nano


def _usd_to_nano(usd: float) -> int:
    if isinstance(usd, bool) or not isinstance(usd, (int, float)):
        raise AutoError("LEDGER_CAP")
    if not math.isfinite(float(usd)) or float(usd) <= 0:
        raise AutoError("LEDGER_CAP")
    nano = (Decimal(str(usd)) * Decimal(NANO_USD_PER_USD)).to_integral_value(rounding=ROUND_HALF_UP)
    amount = int(nano)
    if amount <= 0:
        raise AutoError("LEDGER_CAP")
    return amount


def _plain_int(value: Any, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AutoError(code)
    return value


def _nonneg_int(value: Any, code: str) -> int:
    number = _plain_int(value, code)
    if number < 0:
        raise AutoError(code)
    return number


def _nonneg_float(value: Any, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise AutoError("INVALID_MEDIA")
    number = float(value)
    if number < 0 or (number == 0 and not allow_zero):
        raise AutoError("INVALID_MEDIA")
    return number


def _clock(now: float | None) -> tuple[str, float]:
    stamp = time.time() if now is None else now
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(float(stamp)):
        raise AutoError("LEDGER_CLOCK")
    moment = datetime.datetime.fromtimestamp(float(stamp), datetime.timezone.utc)
    return moment.strftime("%Y-%m"), float(stamp)


def _month_or_now(month: str | None) -> str:
    if month is None:
        return _clock(None)[0]
    if not isinstance(month, str) or len(month) != 7 or month[4] != "-":
        raise AutoError("LEDGER_MONTH")
    if not (month[:4].isdigit() and month[5:].isdigit()):
        raise AutoError("LEDGER_MONTH")
    return month


def _spent(conn: sqlite3.Connection, month: str) -> int:
    row = conn.execute(
        """SELECT COALESCE(SUM(
               CASE WHEN status='settled' THEN settled_nano_usd ELSE reserved_nano_usd END
           ), 0)
           FROM reservations
           WHERE month=? AND status IN ('reserved', 'settled')""",
        (month,),
    ).fetchone()
    return int(row[0] or 0)


def _latched(conn: sqlite3.Connection, month: str) -> bool:
    row = conn.execute("SELECT 1 FROM latches WHERE month=?", (month,)).fetchone()
    return row is not None


def _write_latch(conn: sqlite3.Connection, month: str, stamp: float, reason: str) -> None:
    conn.execute(
        """INSERT INTO latches (month, latched_at, reason) VALUES (?, ?, ?)
           ON CONFLICT(month) DO NOTHING""",
        (month, stamp, reason),
    )


def _error_latch_reason(conn: sqlite3.Connection, status_code: int, stamp: float) -> str | None:
    if status_code == 402:
        return "http_402"
    if status_code != 429:
        return None
    count = conn.execute(
        "SELECT COUNT(*) FROM error_events WHERE status_code=429 AND created_at>=?",
        (stamp - 60.0,),
    ).fetchone()[0]
    if int(count) >= 3:
        return "sustained_429"
    return None


def _raise_busy(exc: sqlite3.OperationalError) -> None:
    text = str(exc).lower()
    if "locked" in text or "busy" in text:
        raise AutoError("ABSTAIN_LEDGER_BUSY") from None
    raise AutoError("LEDGER_STORE") from None


def _lock_file(path: Path) -> None:
    if os.name == "nt" or not path.exists() or path.is_symlink():
        return
    path.chmod(0o600)


def _lock_sidecars(path: Path) -> None:
    _lock_file(path)
    for suffix in ("-wal", "-shm"):
        _lock_file(Path(str(path) + suffix))
