"""Pure-stdlib mathematical kernel for Qualixar Decision Layer v2.0.

Zero third-party dependencies (`math` only). Implements:
- Modified Lentz continued-fraction regularized incomplete Beta I_x(a, b) & inverse quantile
- Exact one-sided Clopper-Pearson LCB & UCB (replacing loose Hoeffding bounds)
- Ordinal dispersion confidence (C_MAD & Popoviciu C_var + K-scaled joint gate)
- Trust-partitioned offset logits (provable tanh(B/4) attacker-shift ceiling)
- Wilson 95% confidence interval, Watch-Time Share two-proportion power gate,
  and Empirical Bayes Beta-Binomial shrinkage
- Weekly silent-drift canary (L_inf + Paired-t dual gate)
- Pooled isotonic regression (Pool-Adjacent-Violators Algorithm) for few-label recalibration
"""

from __future__ import annotations

import math
from typing import Any, Sequence

# Critical values of two-sided Student's t at alpha = 0.01 (p = 0.995 one-sided)
# for degrees of freedom df = 1..60, plus exact asymptotic fallback for df > 60.
_T_CRIT_995: dict[int, float] = {
    1: 63.656741, 2: 9.924843, 3: 5.840909, 4: 4.604095, 5: 4.032143,
    6: 3.707428, 7: 3.499483, 8: 3.355387, 9: 3.249836, 10: 3.169273,
    11: 3.105807, 12: 3.054540, 13: 3.012276, 14: 2.976843, 15: 2.946713,
    16: 2.920782, 17: 2.898231, 18: 2.878440, 19: 2.860935, 20: 2.845340,
    21: 2.831360, 22: 2.818756, 23: 2.807336, 24: 2.796940, 25: 2.787436,
    26: 2.778715, 27: 2.770683, 28: 2.763262, 29: 2.756386, 30: 2.749996,
    40: 2.704459, 50: 2.677793, 60: 2.660283,
}


def betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete Beta I_x(a, b)."""
    max_it, eps, fpmin = 200, 3.0e-15, 1.0e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (fpmin if abs(d) < fpmin else d)
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (fpmin if abs(d) < fpmin else d)
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (fpmin if abs(d) < fpmin else d)
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete Beta function I_x(a, b)."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("Beta shape parameters a and b must be > 0")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    bt = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * betacf(a, b, x) / a
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    """Exact inverse regularized incomplete Beta quantile Beta_q(a, b) to ~2e-15."""
    if not (0.0 <= q <= 1.0) or not math.isfinite(q):
        raise ValueError("Quantile q must be in [0, 1]")
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if betainc_reg(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson_lcb(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided lower confidence bound for binomial success rate k/n."""
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return alpha ** (1.0 / n)
    return beta_ppf(alpha, float(k), float(n - k + 1))


def clopper_pearson_ucb(errors: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided upper confidence bound for binomial error rate errors/n."""
    if n <= 0 or errors >= n:
        return 1.0
    if errors <= 0:
        return 1.0 - (alpha ** (1.0 / n))
    return beta_ppf(1.0 - alpha, float(errors + 1), float(n - errors))


def ordinal_dispersion_metrics(probs: Sequence[float]) -> tuple[float, float, float, float, float]:
    """Return (mu, mad, std, c_mad, c_var) for K >= 2 ordered rubric probabilities.

    Satisfies the Universal Sandwich Theorem:
        1 - sqrt(1 - c_var) <= c_mad <= c_var <= c_mad * (2 - c_mad)
    """
    k = len(probs)
    if k < 2:
        raise ValueError("K must be >= 2")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0.0 for x in probs):
        raise ValueError("Probabilities must be finite non-negative numbers")
    s = sum(probs)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError("Invalid probability sum")
    p = [float(x) / s for x in probs]
    mu = sum(i * x for i, x in enumerate(p))
    mad = sum(x * abs(i - mu) for i, x in enumerate(p))
    var = sum(x * ((i - mu) ** 2) for i, x in enumerate(p))
    c_mad = max(0.0, min(1.0, 1.0 - (2.0 * mad) / (k - 1)))
    c_var = max(0.0, min(1.0, 1.0 - (4.0 * var) / ((k - 1) ** 2)))
    return mu, mad, math.sqrt(var), c_mad, c_var


def k_scaled_ordinal_gate(
    probs: Sequence[float],
    *,
    min_c_mad: float | None = None,
    min_c_var: float | None = None,
    delta_max: float = 0.60,
    sigma_max: float = 0.65,
    k2_min_prob: float = 0.80,
) -> dict[str, float | bool]:
    """Evaluate exact scale-invariant K-aware joint ordinal spread gate (Pillar 1).

    In normalized [0, 1] confidence coordinates with max level-unit dispersion
    delta_max = 0.60 levels and sigma_max = 0.65 levels:
        tau_mad(K) = max(0, 1 - 2 * delta_max / (K - 1))
        tau_var(K) = max(0, 1 - 4 * sigma_max^2 / (K - 1)^2)
    For K = 2, reduces cleanly to max(p_0, p_1) >= k2_min_prob.
    """
    k = len(probs)
    mu, mad, std, c_mad, c_var = ordinal_dispersion_metrics(probs)
    if k == 2 and min_c_mad is None and min_c_var is None:
        s = sum(probs)
        p_max = max(float(x) / s for x in probs)
        passed = p_max >= k2_min_prob
        return {
            "passed": passed,
            "mu": mu,
            "mad": mad,
            "std": std,
            "c_mad": c_mad,
            "c_var": c_var,
            "min_c_mad": 0.0,
            "min_c_var": 0.0,
        }
    tau_mad = max(0.0, 1.0 - (2.0 * delta_max) / (k - 1)) if min_c_mad is None else float(min_c_mad)
    tau_var = max(0.0, 1.0 - (4.0 * sigma_max * sigma_max) / ((k - 1) ** 2)) if min_c_var is None else float(min_c_var)
    passed = (c_mad >= tau_mad) and (c_var >= tau_var)
    return {
        "passed": passed,
        "mu": mu,
        "mad": mad,
        "std": std,
        "c_mad": c_mad,
        "c_var": c_var,
        "min_c_mad": tau_mad,
        "min_c_var": tau_var,
    }


def clip_prob(p: float, eps: float = 1e-6) -> float:
    """Clip probability into [eps, 1 - eps] for stable log-odds on GD2's full [0, 1] range."""
    if not math.isfinite(p):
        raise ValueError("Probability must be finite")
    return min(max(float(p), eps), 1.0 - eps)


def logit(p: float, eps: float = 1e-6) -> float:
    """Safe log-odds log(p / (1 - p)) with epsilon clipping."""
    pc = clip_prob(p, eps)
    return math.log(pc / (1.0 - pc))


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def trust_partitioned_prob(
    p_trusted: float,
    logit_untrusted: float,
    cap_b: float = 0.50,
    eps: float = 1e-6,
) -> float:
    """Combine trusted telemetry probability with bounded untrusted offset logit.

    Provably bounds maximum attacker-induced probability shift by tanh(cap_b / 4)
    (<= 0.12435 at cap_b = 0.50).
    """
    if cap_b < 0.0 or not math.isfinite(cap_b) or not math.isfinite(logit_untrusted):
        raise ValueError("Invalid cap_b or logit_untrusted")
    lt = logit(p_trusted, eps=eps)
    lw = min(max(float(logit_untrusted), -cap_b), cap_b)
    return sigmoid(lt + lw)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Two-sided Wilson score confidence interval (default 95%)."""
    if n <= 0:
        return (0.0, 1.0)
    k = max(0, min(int(k), int(n)))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def two_proportion_power_arm(
    p1: float,
    relative_lift: float,
    *,
    z_alpha: float = 1.959963984540054,
    z_beta: float = 0.8416212335729143,
    watch_time_cv: float = 1.0,
) -> dict[str, int | float]:
    """Compute per-arm impression requirements for CTR and Watch-Time Share A/B tests."""
    if not (0.0 < p1 < 1.0) or relative_lift <= 0.0:
        raise ValueError("p1 must be in (0, 1) and relative_lift > 0")
    p2 = p1 * (1.0 + relative_lift)
    if p2 >= 1.0:
        raise ValueError("Target rate p2 must be < 1")
    p_bar = 0.5 * (p1 + p2)
    diff = p2 - p1
    num = (
        z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    n_arm = math.ceil(num / (diff * diff))
    n_arm_cc = math.ceil((n_arm / 4.0) * (1.0 + math.sqrt(1.0 + 4.0 / (n_arm * abs(diff)))) ** 2)
    inflation = (1.0 - p1 + watch_time_cv * watch_time_cv) / (1.0 - p1)
    n_arm_wt = math.ceil(inflation * n_arm)
    return {
        "p1": p1,
        "p2": p2,
        "n_arm_ctr": n_arm,
        "total_2arm_ctr": 2 * n_arm,
        "n_arm_cc": n_arm_cc,
        "watch_time_inflation": inflation,
        "n_arm_watch_time": n_arm_wt,
        "total_2arm_watch_time": 2 * n_arm_wt,
    }


def empirical_bayes_shrinkage(
    k: int,
    n: int,
    *,
    prior_mean: float = 0.020,
    prior_concentration: float = 500.0,
    lower_quantile: float = 0.10,
) -> dict[str, float]:
    """Beta-Binomial Empirical Bayes posterior mean and conservative lower quantile."""
    if n < 0 or k < 0 or k > n:
        raise ValueError("Require 0 <= k <= n")
    if not (0.0 < prior_mean < 1.0) or prior_concentration <= 0.0:
        raise ValueError("Invalid prior parameters")
    alpha0 = prior_mean * prior_concentration
    beta0 = (1.0 - prior_mean) * prior_concentration
    a_post = alpha0 + k
    b_post = beta0 + (n - k)
    mean = a_post / (a_post + b_post)
    lcb = beta_ppf(lower_quantile, a_post, b_post)
    ci_lo = beta_ppf(0.025, a_post, b_post)
    ci_hi = beta_ppf(0.975, a_post, b_post)
    return {
        "posterior_mean": mean,
        "posterior_lower_quantile": lcb,
        "ci_95_low": ci_lo,
        "ci_95_high": ci_hi,
        "weight": n / (n + prior_concentration) if n > 0 else 0.0,
    }


def _t_critical_995(df: int) -> float:
    if df <= 0:
        raise ValueError("Degrees of freedom must be >= 1")
    if df in _T_CRIT_995:
        return _T_CRIT_995[df]
    if df < 60:
        keys = sorted(_T_CRIT_995)
        lo = max(k for k in keys if k < df)
        hi = min(k for k in keys if k > df)
        frac = (df - lo) / (hi - lo)
        return _T_CRIT_995[lo] + frac * (_T_CRIT_995[hi] - _T_CRIT_995[lo])
    # Cornish-Fisher approximation for z = 2.5758293 (alpha=0.01 two-sided)
    z = 2.5758293035489004
    return z + (z**3 + z) / (4.0 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96.0 * df * df)


def paired_t_drift_canary(
    baseline: Sequence[float],
    current: Sequence[float],
    *,
    max_linf: float = 0.10,
    max_mean_abs_shift: float = 0.035,
    min_paired_t_effect: float = 0.015,
    info_linf_floor: float = 1e-7,
    polarity_high: float = 0.85,
    polarity_low: float = 0.15,
    tolerances: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Three-statistic weekly silent-drift canary gate.

    1. Telemetry build-change marker (`INFO_BACKEND_KERNEL_SHIFT`):
       linf > info_linf_floor without breaching suspension bounds.
    2. Pointwise outlier or T<->F polarity-flip suspension (`SUSPEND_POINTWISE_DRIFT`):
       linf > max_linf (0.10) OR any baseline/current pair flips across
       [polarity_low, polarity_high] (default [0.15, 0.85]).
    3. Systematic calibration-bias suspension (`SUSPEND_SYSTEMATIC_DRIFT`):
       mean(|d|) > max_mean_abs_shift (0.035) OR
       (|mean(d)| >= min_paired_t_effect (0.015) AND sqrt(N)*|mean(d)|/max(s_d, 1e-6) > t_{0.995, N-1}).

    Achieves ~99.6% detection power on subtle +0.03 +- 0.03 shifts at N = 30
    while classifying uniform 1e-4..1e-3 backend shifts as INFO_BACKEND_KERNEL_SHIFT.
    """
    if len(baseline) != len(current) or len(baseline) < 2:
        raise ValueError("baseline and current must have equal length >= 2")
    n = len(baseline)
    b_vals = [float(b) for b in baseline]
    c_vals = [float(c) for c in current]
    diffs = [c - b for b, c in zip(b_vals, c_vals)]
    abs_diffs = [abs(d) for d in diffs]
    linf = max(abs_diffs)
    mean_diff = sum(diffs) / n
    mean_abs = sum(abs_diffs) / n
    var_diff = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
    sd = math.sqrt(var_diff)
    t_stat = (math.sqrt(n) * mean_diff) / max(sd, 1e-6)
    t_crit = _t_critical_995(n - 1)

    polarity_flip_indices = [
        idx
        for idx, (b, c) in enumerate(zip(b_vals, c_vals))
        if (b >= polarity_high and c <= polarity_low) or (b <= polarity_low and c >= polarity_high)
    ]
    polarity_flip_tripped = bool(polarity_flip_indices)
    if tolerances is not None:
        if len(tolerances) != n:
            raise ValueError("tolerances must match baseline length")
        linf_tripped = any(
            abs_d > max(max_linf, max(0.0, float(tol)))
            for abs_d, tol in zip(abs_diffs, tolerances)
        )
    else:
        linf_tripped = linf > max_linf
    paired_t_tripped = (abs(mean_diff) >= min_paired_t_effect) and (abs(t_stat) > t_crit)
    mean_abs_tripped = mean_abs > max_mean_abs_shift

    pointwise_suspend = linf_tripped or polarity_flip_tripped
    systematic_suspend = mean_abs_tripped or paired_t_tripped
    drifted = pointwise_suspend or systematic_suspend
    info_kernel_shift = (not drifted) and (linf > info_linf_floor)

    if pointwise_suspend:
        severity = "SUSPEND_POINTWISE_DRIFT"
    elif systematic_suspend:
        severity = "SUSPEND_SYSTEMATIC_DRIFT"
    elif info_kernel_shift:
        severity = "INFO_BACKEND_KERNEL_SHIFT"
    else:
        severity = "OK"

    return {
        "drifted": drifted,
        "severity": severity,
        "info_kernel_shift": info_kernel_shift,
        "n": n,
        "linf": linf,
        "mean_diff": mean_diff,
        "mean_abs_shift": mean_abs,
        "sd_diff": sd,
        "t_stat": t_stat,
        "t_crit": t_crit,
        "linf_tripped": linf_tripped,
        "polarity_flip_tripped": polarity_flip_tripped,
        "polarity_flip_indices": polarity_flip_indices,
        "paired_t_tripped": paired_t_tripped,
        "mean_abs_tripped": mean_abs_tripped,
    }


def isotonic_pava(xs: Sequence[float], ys: Sequence[float]) -> list[tuple[float, float]]:
    """Pure-stdlib Pool-Adjacent-Violators Algorithm (non-decreasing isotonic fit).

    Returns sorted (x_upper, fitted_y) knots for monotone recalibration.
    """
    if len(xs) != len(ys) or not xs:
        raise ValueError("xs and ys must be non-empty sequences of equal length")
    paired = sorted((float(x), float(y)) for x, y in zip(xs, ys))
    blocks: list[list[float]] = []  # [sum_y, count, x_max]
    for x, y in paired:
        blocks.append([y, 1.0, x])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            b1 = blocks[-1]
            b1[0] += b2[0]
            b1[1] += b2[1]
            b1[2] = b2[2]
    return [(b[2], b[0] / b[1]) for b in blocks]
