"""Local Reliability Scorecard (STRAT-08).

Aggregates per-recipe and per-cell operational metrics directly from the local
CalibrationLedger and SpendLedger without creating missing DB files (read-only).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..common import decode, home_root
from .canary import load_canary_baseline
from .claim_gate import min_zero_error_n
from .ledger import SpendLedger, resolve_spend_db_path
from .receipt import CalibrationLedger, resolve_cal_db_path
from .user_policy import default_user_policy, load_user_policy

SCORECARD_SCHEMA = "adl.scorecard.v1"


def build_reliability_scorecard(
    base: Path | None = None,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Build deterministic local Reliability Scorecard JSON from stored ledgers."""
    root = Path(base) if base is not None else home_root()
    ts = time.time() if now is None else float(now)
    pol = load_user_policy(root)
    cal_path = resolve_cal_db_path(root)
    spend_path = resolve_spend_db_path(root)

    n_min_default = min_zero_error_n(0.05, alpha=0.05)  # 59
    cells_out: list[dict[str, Any]] = []
    recipes_agg: dict[str, dict[str, Any]] = {}
    total_decisions = 0
    total_cache_hits = 0
    latencies: list[float] = []
    last_canary: dict[str, Any] | None = None

    if cal_path.is_file():
        cal = CalibrationLedger(cal_path)
        with cal._conn() as c:
            receipt_rows = c.execute(
                "SELECT cell_id, recipe_id, recorded_at, body FROM receipts ORDER BY seq ASC"
            ).fetchall()
            outcome_rows = c.execute(
                "SELECT cell_id, correct, label_source, trust_tier, recorded_at FROM outcomes"
            ).fetchall()
        by_cell_receipts: dict[str, list[dict[str, Any]]] = {}
        for cid, rid, rec_at, raw_body in receipt_rows:
            body = decode(raw_body)
            by_cell_receipts.setdefault(cid, []).append(body)
            total_decisions += 1
            if bool(body.get("cache_hit")):
                total_cache_hits += 1
            em = body.get("elapsed_ms")
            if isinstance(em, (int, float)) and not isinstance(em, bool):
                latencies.append(float(em))
            r_entry = recipes_agg.setdefault(rid, {
                "recipe_id": rid,
                "decisions": 0,
                "abstain": 0,
                "capped": 0,
                "quarantine": 0,
                "cache_hits": 0,
            })
            r_entry["decisions"] += 1
            status = str(body.get("status") or "")
            action = str(body.get("action") or "")
            if "ABSTAIN" in status.upper() or action == "abstain":
                r_entry["abstain"] += 1
            if bool(body.get("capped_by_calibration")):
                r_entry["capped"] += 1
            if "QUARANTINE" in status.upper() or "quarantine" in action.lower():
                r_entry["quarantine"] += 1
            if bool(body.get("cache_hit")):
                r_entry["cache_hits"] += 1

        by_cell_outcomes: dict[str, list[tuple[int, str, str, float]]] = {}
        for cid, corr, src, tier, rec_at in outcome_rows:
            by_cell_outcomes.setdefault(cid, []).append((int(corr), str(src), str(tier or "A"), float(rec_at)))

        cutoff_14d = ts - 14.0 * 86400.0
        for cell in cal.list_cells():
            cid = cell["cell_id"]
            crecs = by_cell_receipts.get(cid, [])
            couts = by_cell_outcomes.get(cid, [])
            tier_a = [o for o in couts if o[2] == "A"]
            tier_b = [o for o in couts if o[2] != "A"]
            recent_a = [o for o in tier_a if o[3] >= cutoff_14d]
            rate_per_day = len(recent_a) / 14.0
            remaining = max(0, n_min_default - len(tier_a))
            est_days = round(remaining / rate_per_day, 1) if (remaining > 0 and rate_per_day > 0.0) else (0.0 if remaining == 0 else None)
            n_dec = len(crecs)
            abstain_c = sum(1 for b in crecs if "ABSTAIN" in str(b.get("status", "")).upper() or b.get("action") == "abstain")
            capped_c = sum(1 for b in crecs if bool(b.get("capped_by_calibration")))
            quar_c = sum(1 for b in crecs if "QUARANTINE" in str(b.get("status", "")).upper() or "quarantine" in str(b.get("action", "")).lower())
            cells_out.append({
                "cell_id": cid,
                "recipe_id": cell["recipe_id"],
                "provider": cell["provider"],
                "model": cell["model"],
                "status": cell["status"],
                "decisions": n_dec,
                "abstain_rate": round(abstain_c / n_dec, 4) if n_dec else 0.0,
                "capped_rate": round(capped_c / n_dec, 4) if n_dec else 0.0,
                "quarantine_rate": round(quar_c / n_dec, 4) if n_dec else 0.0,
                "labels_tier_a": len(tier_a),
                "labels_tier_b": len(tier_b),
                "n_min_required": n_min_default,
                "readiness_ratio": round(min(1.0, len(tier_a) / float(n_min_default)), 4),
                "estimated_days_to_certification": est_days,
            })

        ch = cal.list_canary_history(limit=1)
        if ch:
            last_canary = ch[0]

    for r_entry in recipes_agg.values():
        d = max(1, int(r_entry["decisions"]))
        r_entry["abstain_rate"] = round(r_entry["abstain"] / d, 4)
        r_entry["capped_rate"] = round(r_entry["capped"] / d, 4)
        r_entry["quarantine_rate"] = round(r_entry["quarantine"] / d, 4)

    spend_summary: dict[str, Any]
    if spend_path.is_file():
        spend_summary = SpendLedger.from_policy(root, pol or default_user_policy()).summary()
    else:
        spend_summary = {
            "spent_nano_usd": 0,
            "open_reservations": 0,
            "latched": False,
            "honesty_telemetry": {"count": 0, "by_modality_ratios": {}},
        }

    baseline = load_canary_baseline(root)
    return {
        "schema": SCORECARD_SCHEMA,
        "generated_at": ts,
        "totals": {
            "decisions": total_decisions,
            "cache_hits": total_cache_hits,
            "cache_hit_rate": round(total_cache_hits / total_decisions, 4) if total_decisions else 0.0,
            "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        },
        "recipes": sorted(recipes_agg.values(), key=lambda x: x["recipe_id"]),
        "cells": cells_out,
        "canary": {
            "baseline_captured": baseline is not None,
            "baseline_captured_at": baseline.get("captured_at") if baseline else None,
            "last_run": last_canary,
        },
        "spend": {
            "spent_nano_usd": spend_summary.get("spent_nano_usd", 0),
            "monthly_cap_nano_usd": spend_summary.get("monthly_cap_nano_usd"),
            "latched": bool(spend_summary.get("latched", False)),
            "honesty_telemetry": spend_summary.get("honesty_telemetry", {}),
        },
    }
