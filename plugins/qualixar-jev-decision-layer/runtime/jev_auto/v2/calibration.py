"""Calibration lifecycle (70/30 LTT certification) and pooled isotonic recalibration.

Implements:
1. Deterministic hash-based 70% tune / 30% certification split + Learn-Then-Test
   fixed-sequence threshold selection (tau*) with exact one-sided Clopper-Pearson
   LCB evaluation on the held-out certification split.
2. Receipt-computed sentinel failure rate check (>1% -> SUSPENDED).
3. Pooled isotonic regression with centered shrunk per-question shift (PAVA +
   Empirical Bayes ridge penalty lambda_shift via alternating coordinate descent).
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

from ..common import AutoError
from .claim_gate import min_zero_error_n
from .math_kernel import clopper_pearson_lcb, isotonic_pava
from .receipt import CalibrationLedger

DEFAULT_TAU_GRID: tuple[float, ...] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
SENTINEL_FAILURE_RATE_MAX = 0.01


def split_tune_cert(records: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic hash-based 70% tune / 30% certification split keyed by receipt_sha256."""
    tune: list[dict[str, Any]] = []
    cert: list[dict[str, Any]] = []
    for rec in records:
        key = str(rec.get("receipt_sha256", ""))
        bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 10
        if bucket < 7:
            tune.append(dict(rec))
        else:
            cert.append(dict(rec))
    return tune, cert


def select_ltt_threshold(
    tune_records: Sequence[Mapping[str, Any]],
    *,
    target_precision: float = 0.95,
    alpha: float = 0.05,
    tau_grid: Sequence[float] = DEFAULT_TAU_GRID,
) -> dict[str, Any]:
    """Learn-Then-Test fixed-sequence threshold selection on the 70% tune split.

    Steps downward from highest tau to lowest tau; picks the smallest tau such that
    every tau' >= tau with n_{tau'} >= n_min(0) satisfies LCB(k_{tau'}, n_{tau'}) >= target_precision.
    """
    grid = sorted({float(t) for t in tau_grid})
    if not grid:
        raise AutoError("CALIBRATION_TAU_GRID_EMPTY")
    n_min_zero = min_zero_error_n(1.0 - target_precision, alpha=alpha)

    per_tau: list[dict[str, Any]] = []
    for tau in grid:
        accepted = [r for r in tune_records if float(r.get("governing_prob", 1.0)) >= tau]
        n = len(accepted)
        k = sum(1 for r in accepted if bool(r.get("correct")))
        lcb = clopper_pearson_lcb(k, n, alpha=alpha)
        per_tau.append({
            "tau": tau,
            "n": n,
            "k": k,
            "lcb": lcb,
            "meets_floor": n >= n_min_zero,
            "passes": (n >= n_min_zero) and (lcb >= target_precision),
        })

    # Fixed-sequence stopping: walk from highest tau downward, stop at first failure
    # among thresholds that have n >= n_min(0).
    tau_star: float | None = None
    for row in reversed(per_tau):
        if not row["meets_floor"]:
            continue
        if row["passes"]:
            tau_star = row["tau"]
        else:
            break

    return {
        "tau_star": tau_star,
        "n_min_zero": n_min_zero,
        "grid_eval": per_tau,
    }


def _reliability_bins_with_bounds(
    records: Sequence[Mapping[str, Any]],
    num_bins: int = 5,
) -> list[dict[str, Any]]:
    if not records:
        return []
    bins: list[list[tuple[float, int]]] = [[] for _ in range(num_bins)]
    for rec in records:
        p = max(0.0, min(1.0, float(rec.get("governing_prob", 1.0))))
        y = 1 if rec.get("correct") else 0
        idx = min(num_bins - 1, int(p * num_bins))
        bins[idx].append((p, y))
    out: list[dict[str, Any]] = []
    for idx, b in enumerate(bins):
        if not b:
            continue
        mean_p = sum(x[0] for x in b) / len(b)
        mean_y = sum(x[1] for x in b) / len(b)
        errors = sum(1 - x[1] for x in b)
        out.append({
            "bin_id": f"bin_{idx}",
            "low": round(idx / num_bins, 4),
            "high": round((idx + 1) / num_bins, 4),
            "mean_p": round(mean_p, 4),
            "mean_y": round(mean_y, 4),
            "n": len(b),
            "errors": int(errors),
        })
    return out


def _reliability_bins(records: Sequence[Mapping[str, Any]], num_bins: int = 5) -> list[tuple[float, float, int]]:
    return [
        (float(b["mean_p"]), float(b["mean_y"]), int(b["n"]))
        for b in _reliability_bins_with_bounds(records, num_bins=num_bins)
    ]


def _build_pooled_observations(records: Sequence[Mapping[str, Any]]) -> dict[str, list[tuple[float, float]]]:
    """Build per-question `(raw_p, y)` groups strictly from raw uncalibrated observations (HIGH-09)."""
    obs: dict[str, list[tuple[float, float]]] = {}
    for rec in records:
        y = 1.0 if bool(rec.get("correct")) else 0.0
        raw_qprobs = rec.get("raw_question_probs")
        if isinstance(raw_qprobs, Mapping) and raw_qprobs:
            for qid, pval in sorted(raw_qprobs.items()):
                if isinstance(pval, (int, float)) and not isinstance(pval, bool):
                    obs.setdefault(str(qid), []).append((float(pval), y))
        else:
            raw_gp = rec.get("raw_governing_prob")
            if isinstance(raw_gp, (int, float)) and not isinstance(raw_gp, bool):
                obs.setdefault("default", []).append((float(raw_gp), y))
    return obs


def _recalibrated_governing_prob(model: Mapping[str, Any], rec: Mapping[str, Any]) -> float:
    """Apply fitted pooled-isotonic model to a record's RAW provider probabilities identically to runtime."""
    raw_qprobs = rec.get("raw_question_probs")
    if isinstance(raw_qprobs, Mapping) and raw_qprobs:
        vals = [
            apply_pooled_isotonic(model, str(qid), float(pval))
            for qid, pval in raw_qprobs.items()
            if isinstance(pval, (int, float)) and not isinstance(pval, bool)
        ]
        if vals:
            return min(vals)
    raw_gp = rec.get("raw_governing_prob")
    base_p = float(raw_gp) if isinstance(raw_gp, (int, float)) and not isinstance(raw_gp, bool) else float(rec["governing_prob"])
    return apply_pooled_isotonic(model, "default", base_p)


def certify_cell(
    ledger: CalibrationLedger,
    cell_id: str,
    *,
    target_precision: float = 0.95,
    alpha: float = 0.05,
    tau_grid: Sequence[float] = DEFAULT_TAU_GRID,
    fixed_tau: float | None = None,
    promote: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Evaluate (and optionally promote when `promote=True` and `not dry_run`) one calibration cell.

    - `dry_run=True` or `promote=False` NEVER mutates the SQLite database.
    - When `fixed_tau is None`: uses deterministic 70/30 tune/cert split. Fits pooled
      isotonic recalibration strictly on the 70% tune split ONLY (preserving question-level
      shifts), transforms both splits through that exact fitted model, picks `tau*` on
      transformed tune records via LTT, and evaluates `tau*` + Holm-Bonferroni bins ONCE
      on the untouched 30% held-out cert split.
    - When `fixed_tau is not None`: evaluates a single pre-specified threshold directly on
      all cell outcomes without fitting any recalibration model on the certification data.
    - Always computes `sentinel_failure_rate` directly from stored receipts; >1% blocks
      promotion and suspends a certified cell (unless `dry_run=True`).
    """
    if dry_run:
        promote = False

    raw_records = ledger.get_cell_outcomes_with_receipts(cell_id)
    records = [
        r for r in raw_records
        if (
            isinstance(r.get("raw_governing_prob"), (int, float))
            and not isinstance(r.get("raw_governing_prob"), bool)
        )
    ]
    excluded_missing_features = len(raw_records) - len(records)
    sentinel_rate, sentinel_failed_n, total_receipts = ledger.get_cell_sentinel_failure_rate(cell_id)
    sentinel_ok = sentinel_rate <= SENTINEL_FAILURE_RATE_MAX
    n_min_zero = min_zero_error_n(1.0 - target_precision, alpha=alpha)

    recalibration_model_preview: dict[str, Any] | None = None
    if fixed_tau is not None:
        tau_star: float | None = float(fixed_tau)
        tune_n = 0
        cert_eval_records = records
        cert_pool = [r for r in cert_eval_records if float(r["governing_prob"]) >= tau_star]
    else:
        tune_recs, cert_recs = split_tune_cert(records)
        tune_n = len(tune_recs)
        if len(tune_recs) >= 5:
            pooled_obs = _build_pooled_observations(tune_recs)
            if pooled_obs:
                recalibration_model_preview = pooled_isotonic_with_shift(pooled_obs)
        if recalibration_model_preview is not None:
            tune_eval = [
                {**r, "governing_prob": _recalibrated_governing_prob(recalibration_model_preview, r)}
                for r in tune_recs
            ]
            cert_eval_records = [
                {**r, "governing_prob": _recalibrated_governing_prob(recalibration_model_preview, r)}
                for r in cert_recs
            ]
        else:
            tune_eval = tune_recs
            cert_eval_records = cert_recs
        ltt = select_ltt_threshold(
            tune_eval,
            target_precision=target_precision,
            alpha=alpha,
            tau_grid=tau_grid,
        )
        tau_star = ltt["tau_star"]
        if tau_star is None:
            cert_pool = []
        else:
            cert_pool = [r for r in cert_eval_records if float(r["governing_prob"]) >= tau_star]

    n_cert = len(cert_pool)
    k_cert = sum(1 for r in cert_pool if bool(r.get("correct")))
    cert_lcb = clopper_pearson_lcb(k_cert, n_cert, alpha=alpha) if n_cert > 0 else 0.0

    from .claim_gate import certify_bins_holm_bonferroni

    rel_bins = _reliability_bins(cert_eval_records)
    accepted_bins_bounded = _reliability_bins_with_bounds(cert_pool)
    nonempty_bins = [
        {
            "bin_id": b["bin_id"],
            "low": b["low"],
            "high": b["high"],
            "n": int(b["n"]),
            "errors": int(b["errors"]),
        }
        for b in accepted_bins_bounded
        if int(b["n"]) > 0
    ]
    holm_bins = (
        certify_bins_holm_bonferroni(nonempty_bins[:5], delta_0=1.0 - target_precision, alpha=alpha)
        if nonempty_bins
        else []
    )
    bounds_by_id = {b["bin_id"]: (b["low"], b["high"]) for b in nonempty_bins[:5]}
    holm_bins_with_bounds = [
        {
            **hb,
            "low": bounds_by_id.get(hb["bin_id"], (0.0, 1.0))[0],
            "high": bounds_by_id.get(hb["bin_id"], (0.0, 1.0))[1],
        }
        for hb in holm_bins
    ]
    holm_bins_ok = bool(holm_bins) and all(bool(b.get("certified")) for b in holm_bins)

    eligible = bool(
        tau_star is not None
        and n_cert >= n_min_zero
        and cert_lcb >= target_precision
        and sentinel_ok
        and holm_bins_ok
    )

    current_status = ledger.get_cell_status(cell_id)
    promoted = False
    suspended = False
    recalibration_model_saved = False

    if not dry_run:
        if not sentinel_ok:
            if current_status in ("CERTIFIED", "SHADOW"):
                ledger.set_cell_status(
                    cell_id,
                    "SUSPENDED",
                    suspend_reason="SENTINEL_FAILURE_RATE_EXCEEDED",
                )
                current_status = "SUSPENDED"
                suspended = True
        elif promote and eligible:
            ledger.set_cell_status(cell_id, "CERTIFIED", selected_threshold=tau_star)
            ledger.save_certified_holm_bins(cell_id, holm_bins_with_bounds)
            if recalibration_model_preview is not None:
                ledger.save_recalibration_model(cell_id, recalibration_model_preview)
                recalibration_model_saved = True
            current_status = "CERTIFIED"
            promoted = True

    return {
        "cell_id": cell_id,
        "status": current_status,
        "n_total": len(records),
        "k_total": sum(1 for r in records if bool(r.get("correct"))),
        "excluded_missing_features": excluded_missing_features,
        "n_tune": tune_n,
        "n_cert": n_cert,
        "k_cert": k_cert,
        "n_min_zero": n_min_zero,
        "tau_star": tau_star,
        "selected_threshold": ledger.get_cell_threshold(cell_id) if not dry_run else tau_star,
        "cert_lcb": cert_lcb,
        "target_precision": target_precision,
        "alpha": alpha,
        "sentinel_failure_rate": sentinel_rate,
        "sentinel_failed_receipts": sentinel_failed_n,
        "total_receipts": total_receipts,
        "sentinel_ok": sentinel_ok,
        "eligible": eligible,
        "promoted": promoted,
        "suspended": suspended,
        "recalibration_model_saved": recalibration_model_saved,
        "recalibration_model_preview": recalibration_model_preview,
        "dry_run": bool(dry_run),
        "reliability_bins": rel_bins,
        "holm_bins": holm_bins,
        "holm_bins_ok": holm_bins_ok,
    }


def _eval_monotone_knots(knots: Sequence[tuple[float, float]], p: float) -> float:
    """Evaluate piecewise-linear non-decreasing function defined by sorted `(x, y)` knots."""
    if not knots:
        return max(0.0, min(1.0, float(p)))
    if p <= knots[0][0]:
        return knots[0][1]
    if p >= knots[-1][0]:
        return knots[-1][1]
    lo, hi = 0, len(knots) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if knots[mid][0] <= p:
            lo = mid
        else:
            hi = mid
    x0, y0 = knots[lo]
    x1, y1 = knots[hi]
    if x1 <= x0 + 1e-12:
        return 0.5 * (y0 + y1)
    t = (p - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


def _compress_knots(xs: Sequence[float], ys: Sequence[float]) -> list[tuple[float, float]]:
    """Collapse duplicate x values by averaging isotonic fitted values while preserving monotonicity."""
    if not xs:
        return []
    grouped: list[tuple[float, float]] = []
    i = 0
    n = len(xs)
    while i < n:
        j = i + 1
        while j < n and abs(xs[j] - xs[i]) <= 1e-12:
            j += 1
        avg_y = sum(ys[i:j]) / (j - i)
        grouped.append((float(xs[i]), float(avg_y)))
        i = j
    # Enforce non-decreasing guard against floating point rounding
    for idx in range(1, len(grouped)):
        if grouped[idx][1] < grouped[idx - 1][1]:
            grouped[idx] = (grouped[idx][0], grouped[idx - 1][1])
    return grouped


def pooled_isotonic_with_shift(
    observations: Mapping[str, Sequence[tuple[float, float]]],
    *,
    max_iter: int = 40,
    tol: float = 1e-7,
) -> dict[str, Any]:
    """Fit shared monotone shape f(p) + centered shrunk per-question shift alpha_q.

    Solves the convex objective by alternating coordinate descent:
      1. Pooled PAVA on sorted (p_{q,i}, y_{q,i} - alpha_q) -> f^(t+1) in F_up
      2. Empirical Bayes ridge lambda_shift = sigma^2 / (n_eff * tau^2 + 1e-8)
      3. Centered shrunk shift alpha_q^(t+1) = (r_q - mean(r)) / (1 + lambda_shift)
         guaranteeing sum_q alpha_q = 0.
    """
    qids = sorted(q for q, pts in observations.items() if pts)
    if not qids:
        raise AutoError("RECALIBRATION_EMPTY")

    flat: list[tuple[str, float, float]] = []
    per_q_counts: dict[str, int] = {}
    for q in qids:
        pts = list(observations[q])
        per_q_counts[q] = len(pts)
        for p_raw, y_raw in pts:
            p = max(0.0, min(1.0, float(p_raw)))
            y = float(y_raw)
            if not (math.isfinite(p) and math.isfinite(y)):
                raise AutoError("RECALIBRATION_INVALID_VALUE")
            flat.append((q, p, y))

    m = len(qids)
    total_n = len(flat)
    n_eff = total_n / m
    # Pre-sort indices by p once; PAVA operates on sorted p order
    order = sorted(range(total_n), key=lambda idx: flat[idx][1])
    sorted_q = [flat[idx][0] for idx in order]
    sorted_p = [flat[idx][1] for idx in order]
    sorted_y = [flat[idx][2] for idx in order]

    alphas: dict[str, float] = {q: 0.0 for q in qids}
    f_vals = [0.5] * total_n
    knots: list[tuple[float, float]] = [(0.0, 0.5), (1.0, 0.5)]
    lambda_shift = 0.0
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        # Step 1: Pooled PAVA on adjusted outcomes y_{q,i} - alpha_q
        adj = [sorted_y[k] - alphas[sorted_q[k]] for k in range(total_n)]
        knots = isotonic_pava(sorted_p, adj)
        f_new = [_eval_monotone_knots(knots, sorted_p[k]) for k in range(total_n)]

        # Compute residual variance sigma^2 and per-question raw residual means r_q
        q_sums: dict[str, float] = {q: 0.0 for q in qids}
        sq_res = 0.0
        for k in range(total_n):
            q = sorted_q[k]
            res_k = sorted_y[k] - f_new[k]
            q_sums[q] += res_k
            diff_k = res_k - alphas[q]
            sq_res += diff_k * diff_k

        sigma_sq = sq_res / max(1, total_n - m)
        r_means = {q: q_sums[q] / per_q_counts[q] for q in qids}
        mean_r = sum(r_means.values()) / m
        centered_r = {q: r_means[q] - mean_r for q in qids}

        # Empirical Bayes estimate of between-question shift variance tau^2
        raw_var_alpha = sum(v * v for v in centered_r.values()) / m
        tau_sq_hat = max(0.0, raw_var_alpha - sigma_sq / max(1.0, n_eff))
        lambda_shift = sigma_sq / (max(1.0, n_eff) * tau_sq_hat + 1e-8)

        # Step 2: Shrunk centered shift update (exact zero-sum)
        shrink = 1.0 / (1.0 + lambda_shift)
        new_alphas = {q: shrink * centered_r[q] for q in qids}
        # Exact re-centering against float drift
        alpha_drift = sum(new_alphas.values()) / m
        new_alphas = {q: v - alpha_drift for q, v in new_alphas.items()}

        max_delta_f = max(abs(f_new[k] - f_vals[k]) for k in range(total_n))
        max_delta_a = max(abs(new_alphas[q] - alphas[q]) for q in qids)
        f_vals = f_new
        alphas = new_alphas
        if max(max_delta_f, max_delta_a) <= tol:
            break

    final_knots = _compress_knots([k[0] for k in knots], [k[1] for k in knots])
    return {
        "knots": [[round(x, 8), round(y, 8)] for x, y in final_knots],
        "shifts": {q: float(v) for q, v in sorted(alphas.items())},
        "lambda_shift": float(lambda_shift),
        "m_questions": m,
        "total_observations": total_n,
        "iterations": iters,
    }


def apply_pooled_isotonic(model: Mapping[str, Any], question_id: str, p: float) -> float:
    """Evaluate clipped recalibrated probability eta_hat_q(p) = clip(f_hat(p) + alpha_q, 0, 1)."""
    raw_knots = model.get("knots") or ()
    knots = [(float(k[0]), float(k[1])) for k in raw_knots]
    shifts = model.get("shifts") if isinstance(model.get("shifts"), Mapping) else {}
    alpha_q = float(shifts.get(question_id, 0.0))
    base_val = _eval_monotone_knots(knots, max(0.0, min(1.0, float(p))))
    return max(0.0, min(1.0, base_val + alpha_q))


def recalibrate_noul_answers(
    answers: Mapping[str, Any],
    model: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a copy of GD2 answers with all `noul` probabilities recalibrated via `model`."""
    out: dict[str, Any] = {}
    for qid, ans in answers.items():
        if isinstance(ans, Mapping) and ans.get("type") == "noul" and isinstance(ans.get("noul"), (int, float)):
            p_raw = float(ans["noul"])
            p_cal = apply_pooled_isotonic(model, qid, p_raw)
            out[qid] = {**ans, "noul": p_cal, "raw_noul": p_raw, "recalibrated": True}
        else:
            out[qid] = dict(ans) if isinstance(ans, Mapping) else ans
    return out
