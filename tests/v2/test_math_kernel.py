"""Tests for pure-stdlib mathematical kernel (`jev_auto.v2.math_kernel`)."""

from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2.math_kernel import (  # noqa: E402
    beta_ppf,
    betainc_reg,
    clip_prob,
    clopper_pearson_lcb,
    clopper_pearson_ucb,
    empirical_bayes_shrinkage,
    isotonic_pava,
    k_scaled_ordinal_gate,
    ordinal_dispersion_metrics,
    paired_t_drift_canary,
    trust_partitioned_prob,
    two_proportion_power_arm,
    wilson_ci,
)


class MathKernelTests(unittest.TestCase):
    def test_betainc_reg_identities_and_symmetry(self) -> None:
        self.assertEqual(betainc_reg(2.0, 3.0, 0.0), 0.0)
        self.assertEqual(betainc_reg(2.0, 3.0, 1.0), 1.0)
        with self.assertRaises(ValueError):
            betainc_reg(0.0, 2.0, 0.5)
        with self.assertRaises(ValueError):
            betainc_reg(2.0, -1.0, 0.5)

        for x in (0.05, 0.25, 0.5, 0.73, 0.97):
            # I_x(1, 1) = x; I_x(a, 1) = x^a; I_x(1, b) = 1 - (1 - x)^b
            self.assertAlmostEqual(betainc_reg(1.0, 1.0, x), x, places=14)
            self.assertAlmostEqual(betainc_reg(4.5, 1.0, x), x**4.5, places=13)
            self.assertAlmostEqual(betainc_reg(1.0, 7.0, x), 1.0 - (1.0 - x) ** 7.0, places=13)

        # Symmetry identity: I_x(a, b) + I_{1-x}(b, a) = 1
        for a, b, x in [
            (0.5, 0.5, 0.25),
            (1.0, 59.0, 0.04),
            (12.0, 48.0, 0.21),
            (93.0, 2.0, 0.96),
            (150.0, 150.0, 0.48),
        ]:
            total = betainc_reg(a, b, x) + betainc_reg(b, a, 1.0 - x)
            self.assertAlmostEqual(total, 1.0, places=13)

    def test_beta_ppf_exact_inversion(self) -> None:
        self.assertEqual(beta_ppf(0.0, 2.0, 5.0), 0.0)
        self.assertEqual(beta_ppf(1.0, 2.0, 5.0), 1.0)
        with self.assertRaises(ValueError):
            beta_ppf(-0.01, 2.0, 5.0)
        with self.assertRaises(ValueError):
            beta_ppf(1.01, 2.0, 5.0)

        for q in (0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99):
            for a, b in [(1.0, 59.0), (59.0, 1.0), (3.0, 17.0), (45.0, 55.0), (2.0, 298.0)]:
                x = beta_ppf(q, a, b)
                self.assertAlmostEqual(betainc_reg(a, b, x), q, places=12)

    def test_clopper_pearson_lcb_exact_certification_bars(self) -> None:
        # e = 0, n = 59 -> LCB >= 0.95 (minimum n for 95% target at alpha=0.05)
        self.assertGreaterEqual(clopper_pearson_lcb(59, 59, alpha=0.05), 0.95)
        self.assertLess(clopper_pearson_lcb(58, 58, alpha=0.05), 0.95)

        # e = 0, n = 29 -> LCB >= 0.90 (minimum n for 90% target at alpha=0.05)
        self.assertGreaterEqual(clopper_pearson_lcb(29, 29, alpha=0.05), 0.90)
        self.assertLess(clopper_pearson_lcb(28, 28, alpha=0.05), 0.90)

        # e = 1, n = 93 (k = 92) -> LCB >= 0.95
        self.assertGreaterEqual(clopper_pearson_lcb(92, 93, alpha=0.05), 0.95)
        self.assertLess(clopper_pearson_lcb(91, 92, alpha=0.05), 0.95)

        self.assertEqual(clopper_pearson_lcb(0, 50), 0.0)
        self.assertEqual(clopper_pearson_lcb(10, 0), 0.0)

    def test_clopper_pearson_ucb_exact_risk_bars(self) -> None:
        # e = 0, n = 59 -> UCB <= 0.05
        self.assertLessEqual(clopper_pearson_ucb(0, 59, alpha=0.05), 0.05)
        self.assertGreater(clopper_pearson_ucb(0, 58, alpha=0.05), 0.05)

        # e = 0, n = 149 -> UCB <= 0.02 (criticality kappa = 2.5 at delta_0 = 0.05)
        self.assertLessEqual(clopper_pearson_ucb(0, 149, alpha=0.05), 0.02)
        self.assertGreater(clopper_pearson_ucb(0, 148, alpha=0.05), 0.02)

        # e = 0, n = 299 -> UCB <= 0.01 (criticality kappa = 5.0 at delta_0 = 0.05)
        self.assertLessEqual(clopper_pearson_ucb(0, 299, alpha=0.05), 0.01)
        self.assertGreater(clopper_pearson_ucb(0, 298, alpha=0.05), 0.01)

        # Non-zero error monotonicity & boundary behavior
        self.assertLess(clopper_pearson_ucb(1, 100, alpha=0.05), clopper_pearson_ucb(2, 100, alpha=0.05))
        self.assertEqual(clopper_pearson_ucb(10, 10), 1.0)
        self.assertEqual(clopper_pearson_ucb(0, 0), 1.0)

    def test_ordinal_dispersion_universal_sandwich_theorem_500_distributions(self) -> None:
        rng = random.Random(20261217)
        eps = 1e-12

        # 500 random distributions across K = 2..10 (dense, sparse, skewed, bimodal)
        for idx in range(500):
            k = rng.choice([2, 3, 4, 5, 6, 8, 10])
            mode = idx % 4
            if mode == 0:
                weights = [rng.random() for _ in range(k)]
            elif mode == 1:
                weights = [rng.expovariate(1.0) ** 3 for _ in range(k)]
            elif mode == 2:
                # Sparse/bimodal stress distributions
                weights = [0.0] * k
                i1, i2 = rng.randrange(k), rng.randrange(k)
                weights[i1] = rng.random() + 1e-6
                weights[i2] += rng.random()
            else:
                weights = [1.0 / k] * k

            _mu, _mad, _std, c_mad, c_var = ordinal_dispersion_metrics(weights)
            lower = 1.0 - math.sqrt(max(0.0, 1.0 - c_var))
            upper = c_mad * (2.0 - c_mad)
            self.assertLessEqual(lower - eps, c_mad)
            self.assertLessEqual(c_mad - eps, c_var)
            self.assertLessEqual(c_var - eps, upper)

        # Probe P2 live empirical anchor check:
        # 4-level rubric (0..3) with mu = 2.136598186370917 and C_MAD = 0.7519060657.
        # Constructing exact 4-point distribution matching Probe P2's mu and MAD:
        # With support on {0, 2, 3}: mu = 2*p2 + 3*p3; for mu in (2, 3),
        # MAD = 2 * p3 * (3 - mu). Setting MAD = (3/2) * (1 - 0.7519060657) = 0.37214090145:
        target_mu = 2.136598186370917
        target_c_mad = 0.7519060657
        target_mad = 1.5 * (1.0 - target_c_mad)
        p3 = target_mad / (2.0 * (3.0 - target_mu))
        p2 = (target_mu - 3.0 * p3) / 2.0
        p0 = 1.0 - p2 - p3
        self.assertGreater(p0, 0.0)
        self.assertGreater(p2, 0.0)
        self.assertGreater(p3, 0.0)
        mu, _mad, _std, c_mad, _c_var = ordinal_dispersion_metrics([p0, 0.0, p2, p3])
        self.assertAlmostEqual(mu, target_mu, places=9)
        self.assertAlmostEqual(c_mad, target_c_mad, places=9)
        self.assertEqual(round(c_mad, 4), 0.7519)

        # K-scaled joint gate rejects bimodal split and passes concentrated distribution
        self.assertFalse(k_scaled_ordinal_gate([0.5, 0.0, 0.0, 0.5])["passed"])
        self.assertTrue(k_scaled_ordinal_gate([0.02, 0.08, 0.85, 0.05])["passed"])

    def test_trust_partitioned_prob_attacker_shift_bound(self) -> None:
        cap_b = 0.50
        theoretical_ceiling = math.tanh(cap_b / 4.0)  # 0.124353... <= 0.1244
        self.assertLess(theoretical_ceiling, 0.1244)

        for step in range(0, 101):
            p_trusted = step / 100.0
            baseline = clip_prob(p_trusted)
            for attacker_logit in (-1000.0, -5.0, -0.50, -0.25, 0.0, 0.25, 0.50, 5.0, 1000.0):
                combined = trust_partitioned_prob(p_trusted, attacker_logit, cap_b=cap_b)
                shift = abs(combined - baseline)
                self.assertLessEqual(shift, theoretical_ceiling + 1e-12)

    def test_wilson_ci_calibration_floors(self) -> None:
        # 2.0% CTR at n = 2,500 -> ~[1.52%, 2.63%]
        lo_ctr, hi_ctr = wilson_ci(50, 2500)
        self.assertAlmostEqual(lo_ctr, 0.0152, places=3)
        self.assertAlmostEqual(hi_ctr, 0.0263, places=3)

        # 50% retention at n = 200 -> ~[43.14%, 56.86%]
        lo_ret, hi_ret = wilson_ci(100, 200)
        self.assertAlmostEqual(lo_ret, 0.4314, places=3)
        self.assertAlmostEqual(hi_ret, 0.5686, places=3)
        self.assertEqual(wilson_ci(0, 0), (0.0, 1.0))

    def test_two_proportion_power_arm_watch_time_inflation(self) -> None:
        res = two_proportion_power_arm(0.020, 0.50, watch_time_cv=1.0)
        # Watch-Time Share ~2.02x inflation at 2.0% baseline CTR
        self.assertAlmostEqual(float(res["watch_time_inflation"]), 1.98 / 0.98, places=6)
        self.assertAlmostEqual(float(res["watch_time_inflation"]), 2.02, places=2)
        self.assertEqual(res["n_arm_ctr"], 3826)
        self.assertEqual(res["total_2arm_ctr"], 7652)
        self.assertEqual(res["n_arm_watch_time"], 7731)
        self.assertEqual(res["total_2arm_watch_time"], 15462)

    def test_empirical_bayes_shrinkage(self) -> None:
        small = empirical_bayes_shrinkage(1, 10, prior_mean=0.020, prior_concentration=500.0)
        # Raw rate is 10%, but shrinks strongly toward 2.0% prior mean
        self.assertLess(small["posterior_mean"], 0.025)
        self.assertAlmostEqual(small["weight"], 10.0 / 510.0, places=9)
        self.assertLess(small["ci_95_low"], small["posterior_lower_quantile"])
        self.assertLess(small["posterior_lower_quantile"], small["posterior_mean"])
        self.assertLess(small["posterior_mean"], small["ci_95_high"])

        large = empirical_bayes_shrinkage(100, 2000, prior_mean=0.020, prior_concentration=500.0)
        self.assertAlmostEqual(large["weight"], 0.80, places=9)
        self.assertGreater(large["posterior_mean"], 0.040)

    def test_paired_t_drift_canary_and_isotonic_pava(self) -> None:
        baseline = [0.20 + 0.02 * (i % 10) for i in range(30)]

        # Identical / zero drift
        clean = paired_t_drift_canary(baseline, list(baseline))
        self.assertFalse(clean["drifted"])
        self.assertEqual(clean["severity"], "OK")
        self.assertFalse(clean["info_kernel_shift"])
        self.assertEqual(clean["linf"], 0.0)

        # Uniform +1e-4 backend shift -> INFO_BACKEND_KERNEL_SHIFT, NEVER suspended
        tiny = [b + 1e-4 for b in baseline]
        res_tiny = paired_t_drift_canary(baseline, tiny)
        self.assertFalse(res_tiny["drifted"])
        self.assertFalse(res_tiny["paired_t_tripped"])
        self.assertTrue(res_tiny["info_kernel_shift"])
        self.assertEqual(res_tiny["severity"], "INFO_BACKEND_KERNEL_SHIFT")

        # Single sudden regression spike > 0.10 trips L_inf
        spiked = list(baseline)
        spiked[7] += 0.14
        res_spike = paired_t_drift_canary(baseline, spiked)
        self.assertTrue(res_spike["linf_tripped"])
        self.assertTrue(res_spike["drifted"])
        self.assertEqual(res_spike["severity"], "SUSPEND_POINTWISE_DRIFT")

        # Single T <-> F polarity flip suspends immediately
        pol_base = [0.90] + baseline[1:]
        pol_curr = [0.10] + baseline[1:]
        res_flip = paired_t_drift_canary(pol_base, pol_curr)
        self.assertTrue(res_flip["polarity_flip_tripped"])
        self.assertEqual(res_flip["polarity_flip_indices"], [0])
        self.assertTrue(res_flip["drifted"])
        self.assertEqual(res_flip["severity"], "SUSPEND_POINTWISE_DRIFT")

        # Subtle systematic +0.03 +- 0.03 shift at N=30 achieves >= 0.99 power over 2,000 simulations
        rng = random.Random(20261217)
        suspends = 0
        trials = 2000
        for _ in range(trials):
            shifted = [max(0.0, min(1.0, b + rng.gauss(0.03, 0.03))) for b in baseline]
            if paired_t_drift_canary(baseline, shifted)["drifted"]:
                suspends += 1
        self.assertGreaterEqual(suspends / trials, 0.99)

        # Isotonic PAVA produces non-decreasing fitted values
        knots = isotonic_pava([0.1, 0.2, 0.3, 0.4], [0.2, 0.6, 0.4, 0.9])
        ys = [y for _, y in knots]
        self.assertEqual(ys, sorted(ys))


if __name__ == "__main__":
    unittest.main()
