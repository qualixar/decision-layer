"""Wave 2B tests: Table 4.1 LTT certification, pooled isotonic recalibration, Holm-Bonferroni & Empirical Bernstein."""

from __future__ import annotations

import hashlib
import math
import random
import sys
from pathlib import Path

import pytest

RUNTIME = Path(__file__).resolve().parents[2] / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2.calibration import (  # noqa: E402
    apply_pooled_isotonic,
    certify_cell,
    pooled_isotonic_with_shift,
    split_tune_cert,
)
from jev_auto.v2.claim_gate import (  # noqa: E402
    BinStats,
    certify_bins_holm_bonferroni,
    empirical_bernstein_ucb,
    evaluate_continuous_bin_risk,
    min_zero_loss_eb_n,
)
from jev_auto.v2.cli_v2 import main as cli_v2_main  # noqa: E402
from jev_auto.v2.math_kernel import isotonic_pava  # noqa: E402
from jev_auto.v2.receipt import CalibrationLedger, resolve_cal_db_path  # noqa: E402
from jev_auto.v2.runner import run_v2_recipe  # noqa: E402
from jev_auto.v2.user_policy import default_user_policy  # noqa: E402


def _seed_outcomes(
    cal: CalibrationLedger,
    *,
    n: int,
    errors: int = 0,
    governing_prob: float = 0.92,
    sentinel_failures: int = 0,
) -> str:
    cell_id = ""
    for i in range(n):
        rec = cal.append_receipt(
            recipe_id="engineering.ship-readiness-gate",
            version="2.0.0",
            shape_sha256="b" * 64,
            provider="gemini-decision-2",
            model_requested="gemini-decision-2",
            model_served=None,
            verdict={
                "action": "verify",
                "raw_action": "ship",
                "status": "DECIDED",
                "governing_prob": governing_prob,
                "sentinel_failed": i < sentinel_failures,
            },
            now=1_700_000_000.0 + i,
        )
        cell_id = rec["cell_id"]
        is_ok = i >= errors
        obs_str = "ok" if is_ok else "err"
        att = cal.mint_human_ui_attestation(
            rec["receipt_sha256"], correct=is_ok, observed_outcome=obs_str
        )
        cal.record_outcome(
            receipt_sha256=rec["receipt_sha256"],
            observed_outcome=obs_str,
            correct=is_ok,
            label_source="human_ui",
            attestation=att,
            now=1_700_000_000.0 + i,
        )
    return cell_id


def test_table_4_1_exact_boundaries(tmp_path: Path) -> None:
    # 58/58 does NOT certify at p_target=0.95; 59/59 DOES certify
    cal58 = CalibrationLedger(tmp_path / "c58.sqlite3")
    cid58 = _seed_outcomes(cal58, n=58, errors=0)
    r58 = certify_cell(cal58, cid58, target_precision=0.95, alpha=0.05, fixed_tau=0.50, promote=True)
    assert r58["eligible"] is False
    assert r58["promoted"] is False
    assert cal58.get_cell_status(cid58) != "CERTIFIED"

    cal59 = CalibrationLedger(tmp_path / "c59.sqlite3")
    cid59 = _seed_outcomes(cal59, n=59, errors=0)
    r59 = certify_cell(cal59, cid59, target_precision=0.95, alpha=0.05, fixed_tau=0.50, promote=True)
    assert r59["eligible"] is True
    assert r59["promoted"] is True
    assert cal59.get_cell_status(cid59) == "CERTIFIED"

    # 1 error: n=92 does NOT certify; n=93 DOES certify
    cal92 = CalibrationLedger(tmp_path / "c92.sqlite3")
    cid92 = _seed_outcomes(cal92, n=92, errors=1)
    r92 = certify_cell(cal92, cid92, target_precision=0.95, alpha=0.05, fixed_tau=0.50, promote=True)
    assert r92["eligible"] is False

    cal93 = CalibrationLedger(tmp_path / "c93.sqlite3")
    cid93 = _seed_outcomes(cal93, n=93, errors=1)
    r93 = certify_cell(cal93, cid93, target_precision=0.95, alpha=0.05, fixed_tau=0.50, promote=True)
    assert r93["eligible"] is True
    assert r93["promoted"] is True


def test_70_30_split_ltt_and_sentinel_auto_suspension(tmp_path: Path) -> None:
    # 220 clean outcomes -> ~154 tune, ~66 cert (>=59) -> certifies via 70/30 LTT split
    cal = CalibrationLedger(tmp_path / "ltt.sqlite3")
    cid = _seed_outcomes(cal, n=220, errors=0, governing_prob=0.92)
    res = certify_cell(cal, cid, target_precision=0.95, alpha=0.05, promote=True)
    assert res["n_tune"] > 120
    assert res["n_cert"] >= 59
    assert res["tau_star"] is not None
    assert res["eligible"] is True
    assert res["promoted"] is True
    assert cal.get_cell_status(cid) == "CERTIFIED"

    # Sentinel failure rate > 1% auto-suspends certified cell
    cal_bad = CalibrationLedger(tmp_path / "sent.sqlite3")
    cid_bad = _seed_outcomes(cal_bad, n=100, errors=0, sentinel_failures=2)
    cal_bad.set_cell_status(cid_bad, "CERTIFIED")
    rep = certify_cell(cal_bad, cid_bad, fixed_tau=0.50, promote=False)
    assert rep["sentinel_ok"] is False
    assert rep["sentinel_failure_rate"] == pytest.approx(0.02)
    assert rep["suspended"] is True
    assert cal_bad.get_cell_status(cid_bad) == "SUSPENDED"


def test_cli_calibrate_dry_run_preserves_db_hash(tmp_path: Path) -> None:
    db_path = resolve_cal_db_path(tmp_path)
    cal = CalibrationLedger(db_path)
    cid = _seed_outcomes(cal, n=65, errors=0)
    before = hashlib.sha256(db_path.read_bytes()).hexdigest()
    rc = cli_v2_main(["calibrate", "--cell", cid, "--dry-run", "--base", str(tmp_path)])
    assert rc == 0
    after = hashlib.sha256(db_path.read_bytes()).hexdigest()
    assert before == after
    assert cal.get_cell_status(cid) == "SPECIFICATION_NOT_MODEL_EVALUATED"


def test_pooled_isotonic_with_shift_beats_unpooled_and_preserves_invariants() -> None:
    # Synthetic additive model (m=18, n=25, tau=0.10) over 200 seeds:
    # pooled excess Brier < 0.5x unpooled, |sum(alpha_q)| < 1e-9, monotone knots.
    def true_f(p: float) -> float:
        return 0.15 + 0.70 * (p ** 1.6)

    m, n, tau = 18, 25, 0.10
    pooled_errs = []
    unpooled_errs = []
    for seed in range(200):
        rng = random.Random(1000 + seed)
        raw_shifts = [rng.gauss(0.0, tau) for _ in range(m)]
        mean_s = sum(raw_shifts) / m
        true_shifts = [s - mean_s for s in raw_shifts]

        obs = {}
        for q_idx in range(m):
            qid = f"q{q_idx:02d}"
            pts = []
            for _ in range(n):
                p = rng.random()
                eta = max(0.01, min(0.99, true_f(p) + true_shifts[q_idx]))
                y = 1.0 if rng.random() < eta else 0.0
                pts.append((p, y))
            obs[qid] = pts

        model = pooled_isotonic_with_shift(obs)
        if seed == 0:
            # Verify exact centering and monotonicity
            assert abs(sum(model["shifts"].values())) < 1e-9
            ys = [k[1] for k in model["knots"]]
            assert all(ys[i] <= ys[i + 1] + 1e-12 for i in range(len(ys) - 1))

        # Evaluate excess Brier on a fresh test grid
        p_grid = [0.05 + 0.90 * k / 19.0 for k in range(20)]
        p_err = 0.0
        u_err = 0.0
        for q_idx in range(m):
            qid = f"q{q_idx:02d}"
            # Unpooled per-question isotonic PAVA
            sorted_pts = sorted(obs[qid], key=lambda x: x[0])
            xs_q = [pt[0] for pt in sorted_pts]
            unpooled_knots = isotonic_pava(xs_q, [pt[1] for pt in sorted_pts])
            for p in p_grid:
                eta_star = max(0.0, min(1.0, true_f(p) + true_shifts[q_idx]))
                pred_pooled = apply_pooled_isotonic(model, qid, p)
                # Piecewise lookup on unpooled PAVA knots
                pred_unpooled = unpooled_knots[-1][1]
                for kx, ky in unpooled_knots:
                    if p <= kx:
                        pred_unpooled = ky
                        break
                pred_unpooled = max(0.0, min(1.0, pred_unpooled))
                p_err += (pred_pooled - eta_star) ** 2
                u_err += (pred_unpooled - eta_star) ** 2
        pooled_errs.append(p_err / (m * len(p_grid)))
        unpooled_errs.append(u_err / (m * len(p_grid)))

    avg_pooled = sum(pooled_errs) / len(pooled_errs)
    avg_unpooled = sum(unpooled_errs) / len(unpooled_errs)
    assert avg_pooled < 0.5 * avg_unpooled, f"pooled={avg_pooled:.5f} vs unpooled={avg_unpooled:.5f}"


def test_runner_applies_persisted_recalibration_and_marks_receipt(tmp_path: Path) -> None:
    cal = CalibrationLedger(tmp_path / "recal.sqlite3")
    recipe = {
        "schema_version": "adl.recipe.v2",
        "id": "test.recal-check",
        "version": "2.0.0",
        "title": "Test recalibration check",
        "pack": "test",
        "status": "SPECIFICATION_NOT_MODEL_EVALUATED",
        "allowed_actions": ["proceed", "verify", "abstain"],
        "high_impact_actions": [],
        "questions": {
            "q_ok": {"type": "noul", "instructions": "Is the check clean?"},
        },
        "rules": [
            {"id": "r_rel", "kind": "release", "action": "proceed", "when": {"op": "noul_ge", "question": "q_ok", "threshold": 0.80}},
        ],
        "default_action": "verify",
    }

    class _Stub:
        def evaluate(self, state, questions, *, media_parts=None, allow_context=False, timeout_seconds=None):
            return {
                "provider": "gemini-decision-2",
                "model_requested": "gemini-decision-2",
                "model_served": None,
                "answers": {
                    "q_ok": {"type": "noul", "noul": 0.90},
                    "__sentinel_pos": {"type": "noul", "noul": 0.99},
                    "__sentinel_neg": {"type": "noul", "noul": 0.01},
                },
                "usage": {"input_tokens": 100, "output_tokens": 0, "by_modality": {"text": 100}},
                "elapsed_ms": 5,
            }

    pol = default_user_policy()
    pol["enabled"] = True
    pol["default_data_classification"] = "internal-minimized"
    pol["cloud_providers_enabled"] = ["gemini-decision-2"]

    first = run_v2_recipe(
        recipe,
        "state",
        data_classification="internal-minimized",
        gd2_client=_Stub(),
        calibration_ledger=cal,
        policy_override=pol,
    )
    # Save a recalibration model that shifts q_ok downward so recalibration is observable
    cal.save_recalibration_model(
        first["cell_id"],
        {"knots": [[0.0, 0.1], [1.0, 0.9]], "shifts": {"q_ok": -0.30}},
    )
    second = run_v2_recipe(
        recipe,
        "state",
        data_classification="internal-minimized",
        gd2_client=_Stub(),
        calibration_ledger=cal,
        policy_override=pol,
    )
    recent = cal.list_recent_receipts(limit=2)
    assert recent[0]["receipt_sha256"] == second["receipt_sha256"]
    assert recent[0]["recalibrated"] is True
    assert recent[0]["governing_prob"] < 0.80


def test_table_4_2_empirical_bernstein_and_holm_bonferroni() -> None:
    expected_eb = {
        (0.10, 1.0): 88,
        (0.10, 2.5): 217,
        (0.10, 5.0): 432,
        (0.05, 1.0): 174,
        (0.05, 2.5): 432,
        (0.05, 5.0): 862,
        (0.02, 1.0): 432,
        (0.02, 2.5): 1077,
        (0.02, 5.0): 2153,
    }
    for (delta0, kappa), expected_n in expected_eb.items():
        assert min_zero_loss_eb_n(delta0 / kappa, alpha=0.05) == expected_n

    ev_pass = evaluate_continuous_bin_risk([0.0] * 174, delta_0=0.05, kappa=1.0, alpha=0.05)
    assert ev_pass["certified"] is True
    ev_fail = evaluate_continuous_bin_risk([0.0] * 173, delta_0=0.05, kappa=1.0, alpha=0.05)
    assert ev_fail["certified"] is False
    assert empirical_bernstein_ucb(0.0, 0.0, 174, alpha=0.05) <= 0.05

    bins = [BinStats(f"b{i}", i * 0.2, (i + 1) * 0.2, n=90, errors=0) for i in range(5)]
    hb = certify_bins_holm_bonferroni(bins, delta_0=0.05, kappa=1.0, alpha=0.05)
    assert len(hb) == 5
    assert all(row["alpha_adjusted"] == pytest.approx(0.01) for row in hb)
    # At alpha_adj=0.01, delta=0.05: n_min = ceil(ln(0.01)/ln(0.95)) = 90 -> certifies!
    assert all(row["certified"] is True for row in hb)

    with pytest.raises(ValueError, match="at most 5"):
        certify_bins_holm_bonferroni(bins + [BinStats("b5", 0.9, 1.0, n=100, errors=0)])
