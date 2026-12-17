"""Shared SQLite WAL spend ledger. Amounts are integer nano-dollars.

One reservation is one immediate transaction. A monthly cap breach writes the
latch and commits it before the caller sees the failure. Transport retries are
not this module's job.
"""

from __future__ import annotations

import contextlib
import datetime
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
import shutil
import sqlite3
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..common import AutoError, private_dir, trusted_path

DEFAULT_SPEND_DB = "v2_spend_ledger.sqlite3"
LEGACY_SPEND_DB = "v2_spend.sqlite3"
DEFAULT_MONTHLY_CAP_USD = 3.0
STALE_RESERVATION_SECONDS = 900.0

NANO_USD_PER_USD = 1_000_000_000
GD2_NANO_USD_PER_INPUT_TOKEN = 100  # $0.10 / 1M input tokens
RESERVATION_MARGIN = 1.20
LOCK_BUSY_MS = 50
SHEDDING_ORDER = ("analytics", "router", "model_router", "media", "engineering_critical")

_SOFT_SHED = ("analytics", "router", "model_router")
_IMAGE_RATES = {"low": 280, "medium": 560, "high": 1120, "ultra_high": 2240}
_VIDEO_FRAME_RATES = {"low": 70, "medium": 70, "high": 280}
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
        settled_at REAL,
        by_modality TEXT,
        reserved_by_modality TEXT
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


def resolve_spend_db_path(root: str | Path) -> Path:
    """Resolve canonical spend ledger DB path, migrating legacy DB on open if present."""
    base = Path(root).expanduser().absolute()
    private_dir(base)
    canonical_path = base / DEFAULT_SPEND_DB
    legacy_path = base / LEGACY_SPEND_DB
    if legacy_path.is_file() and not legacy_path.is_symlink():
        if not canonical_path.exists():
            shutil.copy2(legacy_path, canonical_path)
            _lock_file(canonical_path)
            try:
                legacy_path.rename(base / f"{LEGACY_SPEND_DB}.migrated")
            except OSError:
                pass
        elif not canonical_path.is_symlink():
            _merge_legacy_spend_db(legacy_path, canonical_path)
            try:
                legacy_path.rename(base / f"{LEGACY_SPEND_DB}.migrated")
            except OSError:
                pass
    return canonical_path


def _merge_legacy_spend_db(legacy_path: Path, canonical_path: Path) -> None:
    src = sqlite3.connect(legacy_path, timeout=2.0)
    dst = sqlite3.connect(canonical_path, timeout=2.0, isolation_level=None)
    try:
        dst.execute("BEGIN IMMEDIATE")
        for stmt in _SCHEMA:
            dst.execute(stmt)
        rows = src.execute(
            "SELECT reservation_id, month, request_id, category, reserved_nano_usd, "
            "settled_nano_usd, status, created_at, settled_at FROM reservations"
        ).fetchall()
        for r in rows:
            dst.execute(
                """INSERT OR IGNORE INTO reservations (
                    reservation_id, month, request_id, category, reserved_nano_usd,
                    settled_nano_usd, status, created_at, settled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                r,
            )
        for lr in src.execute("SELECT month, latched_at, reason FROM latches").fetchall():
            dst.execute(
                "INSERT OR IGNORE INTO latches (month, latched_at, reason) VALUES (?, ?, ?)",
                lr,
            )
        dst.execute("COMMIT")
    except sqlite3.Error:
        if dst.in_transaction:
            dst.execute("ROLLBACK")
    finally:
        src.close()
        dst.close()


def estimate_modality_breakdown(
    *,
    text_bytes: int = 0,
    images: Sequence[str] = (),
    videos: Sequence[Mapping[str, Any]] = (),
    audio_seconds: Sequence[float] = (),
    pdfs: Sequence[Mapping[str, Any]] = (),
    num_questions: int = 1,
) -> dict[str, int]:
    """Return total AND per-modality reserved token breakdown (text, image, audio, pdf)."""
    raw_text = _text_tokens(text_bytes)
    raw_img = _image_tokens(images)
    raw_vid_img = 0
    raw_vid_aud = 0
    for clip in videos:
        v_tot = _video_tokens(clip)
        raw_seconds = clip.get("clip_seconds") if isinstance(clip, Mapping) else None
        if raw_seconds is None and isinstance(clip, Mapping):
            raw_seconds = clip.get("seconds", clip.get("duration_seconds"))
        clip_s = float(raw_seconds or 0.0)
        fps_v = float(clip.get("fps", 1.0)) if isinstance(clip, Mapping) else 1.0
        res_v = clip.get("resolution", clip.get("media_resolution")) if isinstance(clip, Mapping) else "low"
        frame_rate = _VIDEO_FRAME_RATES.get(str(res_v), 70)
        frames_part = math.ceil(clip_s * fps_v) * frame_rate if clip_s > 0 else 0
        pacing_part = max(0, v_tot - frames_part)
        raw_vid_img += frames_part
        raw_vid_aud += pacing_part
    raw_aud = sum(_audio_tokens(seconds) for seconds in audio_seconds) + raw_vid_aud
    raw_pdf = sum(_pdf_tokens(pdf) for pdf in pdfs)
    questions = _question_count(num_questions)
    total_raw = raw_text + raw_img + raw_vid_img + raw_aud + raw_pdf
    total = _ceil_margin(total_raw) + 64 * questions + 256
    out: dict[str, int] = {"total": total}
    text_res = _ceil_margin(raw_text) + 64 * questions + 256
    if text_res > 0:
        out["text"] = text_res
    if raw_img + raw_vid_img > 0:
        out["image"] = _ceil_margin(raw_img + raw_vid_img)
    if raw_aud > 0:
        out["audio"] = _ceil_margin(raw_aud)
    if raw_pdf > 0:
        out["pdf"] = _ceil_margin(raw_pdf)
    return out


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
    return estimate_modality_breakdown(
        text_bytes=text_bytes,
        images=images,
        videos=videos,
        audio_seconds=audio_seconds,
        pdfs=pdfs,
        num_questions=num_questions,
    )["total"]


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

    @classmethod
    def from_policy(
        cls,
        root: str | Path,
        policy: Mapping[str, Any] | None = None,
        *,
        lock_timeout_ms: int = LOCK_BUSY_MS,
    ) -> SpendLedger:
        pol = policy or {}
        raw_cap = pol.get("monthly_cap_usd", DEFAULT_MONTHLY_CAP_USD)
        cap_usd = DEFAULT_MONTHLY_CAP_USD if raw_cap is None else float(raw_cap)
        raw_soft = pol.get("soft_cap_ratio", 0.80)
        soft_ratio = 0.80 if raw_soft is None else float(raw_soft)
        return cls(
            resolve_spend_db_path(root),
            monthly_cap_usd=cap_usd,
            soft_cap_ratio=soft_ratio,
            lock_timeout_ms=lock_timeout_ms,
        )

    def sweep_stale_reservations(
        self,
        *,
        max_age_s: float = STALE_RESERVATION_SECONDS,
        now: float | None = None,
    ) -> int:
        """Transition open reservations older than max_age_s to settled_conservative."""
        _, stamp = _clock(now)
        cutoff = stamp - float(max_age_s)
        with self._immediate() as conn:
            return _sweep_stale_in_tx(conn, stamp, cutoff)

    def reserve(
        self,
        *,
        request_id: str,
        estimated_tokens: int,
        category: str = "engineering_critical",
        reserved_by_modality: Mapping[str, int] | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(request_id, str) or not request_id or "\x00" in request_id:
            raise AutoError("LEDGER_REQUEST")
        if category not in SHEDDING_ORDER:
            raise AutoError("LEDGER_CATEGORY")
        needed = tokens_to_nano_usd(estimated_tokens)
        res_mod_json = _serialize_by_modality(reserved_by_modality)
        month, stamp = _clock(now)
        with self._immediate() as conn:
            _sweep_stale_in_tx(conn, stamp, stamp - STALE_RESERVATION_SECONDS)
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
                    settled_nano_usd, status, created_at, settled_at, by_modality, reserved_by_modality
                ) VALUES (?, ?, ?, ?, ?, NULL, 'reserved', ?, NULL, NULL, ?)""",
                (reservation_id, month, request_id, category, needed, stamp, res_mod_json),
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
        http_sent: bool | None = None,
        by_modality: Mapping[str, int] | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(reservation_id, str) or not reservation_id:
            raise AutoError("RESERVATION_NOT_FOUND")
        _, stamp = _clock(now)
        settled_nano = None if actual_input_tokens is None else tokens_to_nano_usd(actual_input_tokens)
        mod_json = _serialize_by_modality(by_modality)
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
            reserved_int = int(reserved)
            under_reserved = False
            if http_sent is False:
                new_status = "refunded_pre_send"
                amount = 0
            elif settled_nano is None:
                new_status = "settled_conservative"
                amount = reserved_int
            else:
                new_status = "settled"
                amount = settled_nano
                if amount > reserved_int:
                    under_reserved = True
                    _write_latch(conn, reserved_month, stamp, "UNDER_RESERVATION")
            updated = conn.execute(
                """UPDATE reservations
                   SET status=?, settled_nano_usd=?, settled_at=?, by_modality=?
                   WHERE reservation_id=? AND status='reserved'""",
                (new_status, amount, stamp, mod_json, reservation_id),
            ).rowcount
            if updated != 1:
                raise AutoError("RESERVATION_NOT_OPEN")
        return {
            "reservation_id": reservation_id,
            "reserved_nano_usd": reserved_int,
            "settled_nano_usd": amount,
            "month": reserved_month,
            "status": new_status,
            "under_reserved": under_reserved,
            "by_modality": dict(by_modality) if isinstance(by_modality, Mapping) else None,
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

    def summary(self, *, month: str | None = None, now: float | None = None) -> dict[str, Any]:
        clock_month, stamp = _clock(now)
        target = clock_month if month is None else _month_or_now(month)
        cutoff = stamp - STALE_RESERVATION_SECONDS
        conn = self._connect()
        has_stale = False
        try:
            stale = conn.execute(
                "SELECT 1 FROM reservations WHERE status='reserved' AND created_at<=? LIMIT 1",
                (cutoff,),
            ).fetchone()
            has_stale = stale is not None
        finally:
            conn.close()
        if has_stale:
            self.sweep_stale_reservations(now=stamp)
        conn = self._connect()
        try:
            reason = conn.execute(
                "SELECT reason FROM latches WHERE month=?",
                (target,),
            ).fetchone()
            counts = conn.execute(
                """SELECT
                       COUNT(*),
                       COALESCE(SUM(CASE WHEN status='reserved' THEN 1 ELSE 0 END), 0),
                       COALESCE(SUM(CASE WHEN status='refunded_pre_send' THEN 1 ELSE 0 END), 0),
                       COALESCE(SUM(CASE WHEN status='settled_conservative' THEN 1 ELSE 0 END), 0)
                   FROM reservations WHERE month=?""",
                (target,),
            ).fetchone()
            return {
                "month": target,
                "spent_nano_usd": _spent(conn, target),
                "monthly_cap_nano_usd": self.monthly_cap_nano_usd,
                "soft_cap_nano_usd": int(self.monthly_cap_nano_usd * self.soft_cap_ratio),
                "latched": reason is not None,
                "latch_reason": None if reason is None else reason[0],
                "reservation_count": int(counts[0] or 0),
                "open_reservations": int(counts[1] or 0),
                "refunded_pre_send_count": int(counts[2] or 0),
                "settled_conservative_count": int(counts[3] or 0),
                "honesty_telemetry": self._honesty_telemetry_conn(conn, target),
            }
        finally:
            conn.close()

    @staticmethod
    def _honesty_telemetry_conn(conn: sqlite3.Connection, month: str) -> dict[str, Any]:
        """True per-modality and overall T_reserve / T_billed ratio telemetry; alerts below 1.05x."""
        rows = conn.execute(
            "SELECT reserved_nano_usd, settled_nano_usd, by_modality, reserved_by_modality "
            "FROM reservations WHERE month=? AND status='settled' AND settled_nano_usd > 0",
            (month,),
        ).fetchall()
        ratios: list[float] = []
        by_mod_totals: dict[str, int] = {}
        by_mod_reserved_totals: dict[str, int] = {}
        by_mod_ratios: dict[str, list[float]] = {}
        histogram = {
            "below_1_05": 0,
            "1_05_to_1_50": 0,
            "1_50_to_2_00": 0,
            "above_2_00": 0,
        }
        under_1_05 = 0
        for res_nano, set_nano, mod_json, res_mod_json in rows:
            ratio = float(res_nano) / float(set_nano)
            ratios.append(ratio)
            if ratio < 1.05:
                under_1_05 += 1
                histogram["below_1_05"] += 1
            elif ratio <= 1.50:
                histogram["1_05_to_1_50"] += 1
            elif ratio <= 2.00:
                histogram["1_50_to_2_00"] += 1
            else:
                histogram["above_2_00"] += 1
            billed_map: dict[str, int] = {}
            reserved_map: dict[str, int] = {}
            if mod_json:
                try:
                    parsed = json.loads(mod_json)
                    if isinstance(parsed, dict):
                        for mk, mv in parsed.items():
                            if isinstance(mv, int) and not isinstance(mv, bool) and mv > 0:
                                billed_map[str(mk)] = mv
                                by_mod_totals[str(mk)] = by_mod_totals.get(str(mk), 0) + mv
                except ValueError:
                    pass
            if res_mod_json:
                try:
                    parsed_r = json.loads(res_mod_json)
                    if isinstance(parsed_r, dict):
                        for mk, mv in parsed_r.items():
                            if mk == "total":
                                continue
                            if isinstance(mv, int) and not isinstance(mv, bool) and mv > 0:
                                reserved_map[str(mk)] = mv
                                by_mod_reserved_totals[str(mk)] = by_mod_reserved_totals.get(str(mk), 0) + mv
                except ValueError:
                    pass
            # Compute TRUE per-modality ratios (reserved_m / billed_m) whenever both exist!
            for mk, billed_tok in billed_map.items():
                if mk in reserved_map and billed_tok > 0:
                    by_mod_ratios.setdefault(mk, []).append(float(reserved_map[mk]) / float(billed_tok))
                elif not reserved_map and len(billed_map) == 1:
                    by_mod_ratios.setdefault(mk, []).append(ratio)
        ratios.sort()
        if not ratios:
            return {
                "settled_count": 0,
                "min_ratio": None,
                "median_ratio": None,
                "max_ratio": None,
                "below_1_05_count": 0,
                "alert_below_1_05": False,
                "modality_alert_below_1_05": False,
                "billed_tokens_by_modality": {},
                "reserved_tokens_by_modality": {},
                "by_modality_ratios": {},
                "ratio_histogram": histogram,
            }
        mid = len(ratios) // 2
        median = ratios[mid] if len(ratios) % 2 == 1 else 0.5 * (ratios[mid - 1] + ratios[mid])
        per_mod_summary: dict[str, dict[str, Any]] = {}
        mod_alert = False
        for mk, rlist in sorted(by_mod_ratios.items()):
            rlist.sort()
            m_mid = len(rlist) // 2
            m_med = rlist[m_mid] if len(rlist) % 2 == 1 else 0.5 * (rlist[m_mid - 1] + rlist[m_mid])
            m_under = sum(1 for r in rlist if r < 1.05)
            if m_under > 0:
                mod_alert = True
            per_mod_summary[mk] = {
                "count": len(rlist),
                "min_ratio": round(rlist[0], 4),
                "median_ratio": round(m_med, 4),
                "max_ratio": round(rlist[-1], 4),
                "below_1_05_count": m_under,
            }
        return {
            "settled_count": len(ratios),
            "min_ratio": round(ratios[0], 4),
            "median_ratio": round(median, 4),
            "max_ratio": round(ratios[-1], 4),
            "below_1_05_count": under_1_05,
            "alert_below_1_05": under_1_05 > 0,
            "modality_alert_below_1_05": mod_alert,
            "billed_tokens_by_modality": by_mod_totals,
            "reserved_tokens_by_modality": by_mod_reserved_totals,
            "by_modality_ratios": per_mod_summary,
            "ratio_histogram": histogram,
        }

    def reservation_honesty_telemetry(self, *, month: str | None = None, now: float | None = None) -> dict[str, Any]:
        """Return per-modality and overall T_reserve / T_billed honesty metrics."""
        clock_month, _ = _clock(now)
        target = clock_month if month is None else _month_or_now(month)
        conn = self._connect()
        try:
            return self._honesty_telemetry_conn(conn, target)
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
            cols = {row[1] for row in conn.execute("PRAGMA table_info(reservations)").fetchall()}
            if "by_modality" not in cols:
                conn.execute("ALTER TABLE reservations ADD COLUMN by_modality TEXT")
            if "reserved_by_modality" not in cols:
                conn.execute("ALTER TABLE reservations ADD COLUMN reserved_by_modality TEXT")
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
    if resolution == "ultra_high":
        raise AutoError("MEDIA_RESOLUTION_UNSUPPORTED")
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
    pdf_res = pdf.get("resolution")
    if pdf_res == "ultra_high":
        raise AutoError("MEDIA_RESOLUTION_UNSUPPORTED")
    rate = _PDF_RATES.get(pdf_res)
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
        monthly_cap_usd = DEFAULT_MONTHLY_CAP_USD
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


def _sweep_stale_in_tx(conn: sqlite3.Connection, stamp: float, cutoff: float) -> int:
    cur = conn.execute(
        """UPDATE reservations
           SET status='settled_conservative', settled_nano_usd=reserved_nano_usd, settled_at=?
           WHERE status='reserved' AND created_at<=?""",
        (stamp, cutoff),
    )
    return int(cur.rowcount)


def _serialize_by_modality(by_modality: Mapping[str, int] | None) -> str | None:
    if by_modality is None:
        return None
    if not isinstance(by_modality, Mapping):
        return None
    clean = {str(k): int(v) for k, v in by_modality.items() if isinstance(v, int) and not isinstance(v, bool) and v >= 0}
    return json.dumps(clean, sort_keys=True, separators=(",", ":")) if clean else None


def _spent(conn: sqlite3.Connection, month: str) -> int:
    row = conn.execute(
        """SELECT COALESCE(SUM(
               CASE WHEN status IN ('settled', 'settled_conservative') THEN settled_nano_usd ELSE reserved_nano_usd END
           ), 0)
           FROM reservations
           WHERE month=? AND status IN ('reserved', 'settled', 'settled_conservative')""",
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
    if os.name == "nt" or path.is_symlink():
        return
    try:
        if path.exists():
            path.chmod(0o600)
    except FileNotFoundError:
        pass


def _lock_sidecars(path: Path) -> None:
    _lock_file(path)
    for suffix in ("-wal", "-shm"):
        _lock_file(Path(str(path) + suffix))
