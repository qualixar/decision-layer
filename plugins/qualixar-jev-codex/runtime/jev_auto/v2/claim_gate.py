"""Claim-level certification gate for Qualixar Decision Layer v2.0 (pure stdlib).

Deterministic rules ALWAYS run before any model judgment, and every ambiguous
path fails closed (never silently passes):

1. ``span_exists``            - verbatim / whitespace-normalized quote existence
                                check against the source text, before any model call.
2. ``classify_claim_criticality`` - prose / technical / critical tiers with risk
                                multipliers kappa = 1.0 / 2.5 / 5.0, plus a flag for
                                multi-step stateful or code-execution invariants that
                                must go to deterministic tests or frontier models
                                instead of shallow NLI alone (arXiv:2612.10068).
3. ``evaluate_bin_risk``      - exact one-sided Clopper-Pearson upper confidence bound
                                on the per-bin error rate, certified only when
                                ``UCB <= delta_0 / kappa``.
4. ``evaluate_claim`` / ``evaluate_claims_batch`` - full evaluator. A claim is
                                ``CERTIFIED`` only when the span exists, no
                                deterministic verification is pending, it is not
                                contradicted, ``p_entailed >= entailed_min`` and a
                                calibration bin covering ``p_entailed`` is certified.

Zero-error sample sizes (alpha = 0.05, delta_0 = 0.05):
kappa 1.0 -> 59, kappa 2.5 -> 149, kappa 5.0 -> 299.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .math_kernel import clopper_pearson_ucb

CLAIM_GATE_VERSION = "claim_gate.v2.0"

TIER_PROSE = "prose"
TIER_TECHNICAL = "technical"
TIER_CRITICAL = "critical"

TIER_KAPPA: dict[str, float] = {
    TIER_PROSE: 1.0,
    TIER_TECHNICAL: 2.5,
    TIER_CRITICAL: 5.0,
}

STATUS_CERTIFIED = "CERTIFIED"
STATUS_REJECT_MISSING_SPAN = "REJECT_MISSING_SPAN"
STATUS_ROUTE_DETERMINISTIC = "ROUTE_DETERMINISTIC"
STATUS_CONTRADICTED = "CONTRADICTED"
STATUS_UNVERIFIED = "UNVERIFIED"
STATUS_UNCERTIFIED_BIN = "UNCERTIFIED_BIN"
STATUS_INVALID_CLAIM = "INVALID_CLAIM"

ACTION_ACCEPT = "accept"
ACTION_VERIFY = "verify"
ACTION_REJECT = "reject"

# --------------------------------------------------------------------------------------
# 1. Deterministic span pre-check
# --------------------------------------------------------------------------------------


def _fold(text: str, *, collapse_ws: bool, lower: bool) -> tuple[str, list[int], list[int]]:
    """Fold ``text`` while remembering, per folded char, its original [start, end) offsets."""
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if collapse_ws and ch.isspace():
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            out.append(" ")
            starts.append(i)
            ends.append(j)
            i = j
            continue
        piece = ch.lower() if lower else ch
        for c in piece:
            out.append(c)
            starts.append(i)
            ends.append(i + 1)
        i += 1
    return "".join(out), starts, ends


def _span_result(
    exists: bool,
    reason: str,
    start: int | None = None,
    end: int | None = None,
    normalized: bool = False,
) -> dict[str, Any]:
    return {
        "exists": exists,
        "match_start": start,
        "match_end": end,
        "normalized": normalized,
        "reason": reason,
    }


def span_exists(
    quote: str,
    source_text: str,
    *,
    normalize_ws: bool = True,
    case_sensitive: bool = False,
) -> dict[str, Any]:
    """Check that ``quote`` occurs in ``source_text`` (no model involved).

    Offsets in the result always refer to the ORIGINAL ``source_text``.
    ``normalized`` is True when the match is only found after whitespace/case folding
    (i.e. the matched source slice is not byte-identical to ``quote``).
    Anything malformed (non-string input, empty source) fails closed with ``exists=False``.
    """
    if not isinstance(quote, str) or not quote.strip():
        return _span_result(False, "EMPTY_QUOTE")
    if not isinstance(source_text, str):
        return _span_result(False, "INVALID_SOURCE")
    if not source_text.strip():
        return _span_result(False, "EMPTY_SOURCE")

    needle_raw = quote.strip() if normalize_ws else quote
    lower = not case_sensitive
    needle, _, _ = _fold(needle_raw, collapse_ws=normalize_ws, lower=lower)
    haystack, starts, ends = _fold(source_text, collapse_ws=normalize_ws, lower=lower)
    idx = haystack.find(needle)
    if idx < 0 or not needle:
        return _span_result(False, "SPAN_NOT_FOUND")
    start = starts[idx]
    end = ends[idx + len(needle) - 1]
    exact = source_text[start:end] == quote
    return _span_result(True, "EXACT_MATCH" if exact else "NORMALIZED_MATCH", start, end, not exact)


# --------------------------------------------------------------------------------------
# 2. Claim criticality tiering
# --------------------------------------------------------------------------------------

_I = re.IGNORECASE

_CRITICAL_PATTERNS: dict[str, re.Pattern[str]] = {
    "negation_absolute": re.compile(
        r"\b(?:never|zero|guarantee[ds]?|guaranteeing|none|nobody|nothing|impossible|cannot|can't|"
        r"no\s+(?:one|way|risk|chance|possibility)|not\s+possible|without\s+exception|"
        r"under\s+no\s+circumstances)\b",
        _I,
    ),
    "security": re.compile(
        r"\b(?:security|secure[sd]?|insecure|auth|authn|authz|authenticat\w*|authoriz\w*|authoris\w*|"
        r"crypto\w*|encrypt\w*|decrypt\w*|password\w*|credential\w*|secrets?|permission\w*|"
        r"privilege\w*|vulnerab\w*|exploit\w*|CVE-\d{4}-\d+|injection|XSS|CSRF|RCE|malware|"
        r"sandbox\s+escape|access\s+control|TLS|SSL)\b",
        _I,
    ),
    "legal_financial_outage": re.compile(
        r"\b(?:legal\w*|law|laws|lawful|lawsuit|statut\w*|compliance|compliant|non-compliant|regulat\w*|"
        r"GDPR|HIPAA|SOC\s?2|PCI(?:-DSS)?|CCPA|licen[sc]\w*|liabilit\w*|copyright\w*|financ\w*|"
        r"payment\w*|billing|invoice\w*|taxes|tax|audit\w*|fraud\w*|"
        r"production\s+(?:outage|incident|down\w*)|outage\w*|downtime|data\s+loss|SLA|safety)\b",
        _I,
    ),
}

_TECHNICAL_PATTERNS: dict[str, re.Pattern[str]] = {
    "file_path": re.compile(
        r"(?:(?:^|(?<=[\s`'\"(]))(?:~|\.{1,2})?/[\w.\-]+(?:/[\w.\-]+)*"
        r"|\b[\w\-]+(?:/[\w\-.]+)*/[\w\-]+\.[A-Za-z0-9]{1,6}\b"
        r"|\b[\w\-]+\.(?:py|js|ts|tsx|json|md|ya?ml|toml|txt|sh|c|h|cpp|go|rs|java|rb|html|css|ini|cfg|lock|sql)\b)"
    ),
    "number_or_version": re.compile(r"\d"),
    "cli_flag": re.compile(r"(?<![\w-])--[A-Za-z][\w-]*|(?<![\w-])-[A-Za-z]\b(?=[\s=,.;:)]|$)"),
    "metric": re.compile(
        r"%|\b(?:latency|throughput|accuracy|precision|recall|F1|AUC|ms|fps|QPS|RPS|bandwidth)\b", _I
    ),
    "equation": re.compile(r"\S\s*(?:==|!=|<=|>=|=|<|>|\u2264|\u2265|\u2248)\s*\S"),
    "code_symbol": re.compile(
        r"`[^`]+`"
        r"|\b[A-Za-z_]\w*\([^)]*\)"
        r"|\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b"
        r"|\b[a-z]+(?:[A-Z][a-z0-9]+)+\b"
    ),
}

_DETERMINISTIC_PATTERNS: dict[str, re.Pattern[str]] = {
    "concurrency": re.compile(
        r"\b(?:race\s+condition|data\s+race|deadlock\w*|livelock|thread[- ]safe\w*|concurren\w*|atomic\w*|"
        r"mutex|lock[- ]free|interleav\w*|happens[- ]before|linearizab\w*)\b",
        _I,
    ),
    "complexity": re.compile(
        r"\bO\([^)]*\)|\bbig[- ]?o\b|\b(?:time|space|algorithmic)\s+complexity\b|\bamortized\b|"
        r"\b(?:linear|quadratic|logarithmic|constant|polynomial|exponential)[- ]time\b|"
        r"\bruns?\s+in\s+(?:linear|constant|quadratic|logarithmic|polynomial|exponential)\b",
        _I,
    ),
    "test_result": re.compile(
        r"\b(?:tests?|test\s+suite|ci|pipeline)\b.{0,40}\b(?:pass\w*|fail\w*|green|red)\b"
        r"|\b(?:pass\w*|fail\w*)\b.{0,20}\b(?:tests?|test\s+suite|ci)\b",
        _I,
    ),
    "build_output": re.compile(
        r"\bbuild\w*\b.{0,30}\b(?:succe\w*|fail\w*|pass\w*|output|clean\w*|green)\b"
        r"|\bcompil\w*\b.{0,30}\b(?:succe\w*|fail\w*|clean\w*|error\w*|without)\b"
        r"|\bexit(?:s|ed)?\s+(?:code|status|with|0|non-?zero)\b|\b(?:stdout|stderr)\b",
        _I,
    ),
    "runtime_benchmark": re.compile(
        r"\bbenchmark\w*|\b(?:runs?|executes?|completes?|finishes)\s+(?:in|within)\s+\d"
        r"|\b\d+(?:\.\d+)?\s*(?:x|\u00d7)\s+(?:faster|slower)\b|\b(?:faster|slower)\s+than\b|"
        r"\bspeedup\b|\bwall[- ]clock\b|\bruntime\b",
        _I,
    ),
    "stateful_invariant": re.compile(
        r"\b(?:invariant\w*|idempoten\w*|deterministic(?:ally)?|terminates|halts|no\s+side\s+effects|"
        r"byte[- ]identical|bit[- ]identical|reproducib\w*|state\s+machine|stateful|serializab\w*|"
        r"memory\s+leak\w*|use[- ]after[- ]free|overflow\w*)\b",
        _I,
    ),
}


def _signals(patterns: Mapping[str, re.Pattern[str]], text: str) -> list[str]:
    return [name for name, pat in patterns.items() if pat.search(text)]


def classify_claim_criticality(claim_text: str, explicit_tier: str | None = None) -> dict[str, Any]:
    """Tier a claim as prose / technical / critical and flag deterministic-verification needs.

    An explicit tier overrides the heuristic tier (an invalid one raises ``ValueError``), but
    ``requires_deterministic_verification`` is always derived from the claim text.
    """
    if not isinstance(claim_text, str):
        raise TypeError("claim_text must be a string")
    if explicit_tier is not None and (not isinstance(explicit_tier, str) or explicit_tier not in TIER_KAPPA):
        raise ValueError(f"invalid tier {explicit_tier!r}; expected one of {sorted(TIER_KAPPA)}")

    critical = _signals(_CRITICAL_PATTERNS, claim_text)
    technical = _signals(_TECHNICAL_PATTERNS, claim_text)
    deterministic = _signals(_DETERMINISTIC_PATTERNS, claim_text)

    if critical:
        heuristic_tier, signals = TIER_CRITICAL, critical
    elif technical:
        heuristic_tier, signals = TIER_TECHNICAL, technical
    else:
        heuristic_tier, signals = TIER_PROSE, []

    if explicit_tier is not None:
        tier, source = explicit_tier, "explicit"
    else:
        tier, source = heuristic_tier, "heuristic"

    return {
        "tier": tier,
        "kappa": TIER_KAPPA[tier],
        "source": source,
        "heuristic_tier": heuristic_tier,
        "signals": signals,
        "requires_deterministic_verification": bool(deterministic),
        "deterministic_signals": deterministic,
    }


# --------------------------------------------------------------------------------------
# 3. Exact Clopper-Pearson UCB risk gating per probability bin
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BinStats:
    """Calibration statistics for one probability bin ``[prob_low, prob_high)``."""

    bin_id: str
    prob_low: float
    prob_high: float
    n: int
    errors: int


def _check_count(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


def _check_open_unit(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if not (0.0 < float(value) < 1.0):
        raise ValueError(f"{name} must be in (0, 1)")
    return float(value)


def min_zero_error_n(delta_eff: float, alpha: float = 0.05) -> int:
    """Smallest n such that zero observed errors give ``UCB <= delta_eff`` at level alpha."""
    if delta_eff >= 1.0:
        return 1
    n = max(1, math.ceil(math.log(alpha) / math.log(1.0 - delta_eff)))
    while (1.0 - delta_eff) ** n > alpha:  # guard against float rounding at the boundary
        n += 1
    return n


def evaluate_bin_risk(
    n: int,
    errors: int,
    *,
    delta_0: float = 0.05,
    kappa: float = 1.0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Certify a bin when its exact Clopper-Pearson UCB is within ``delta_0 / kappa``."""
    n = _check_count("n", n)
    errors = _check_count("errors", errors)
    if errors > n:
        raise ValueError("errors must be <= n")
    delta_0 = _check_open_unit("delta_0", delta_0)
    alpha = _check_open_unit("alpha", alpha)
    if isinstance(kappa, bool) or not isinstance(kappa, (int, float)) or not math.isfinite(kappa) or kappa <= 0.0:
        raise ValueError("kappa must be a finite number > 0")
    kappa = float(kappa)

    delta_eff = delta_0 / kappa
    ucb = clopper_pearson_ucb(errors, n, alpha=alpha)
    return {
        "certified": bool(n > 0 and ucb <= delta_eff),
        "ucb": ucb,
        "delta_eff": delta_eff,
        "delta_0": delta_0,
        "kappa": kappa,
        "alpha": alpha,
        "n": n,
        "errors": errors,
        "min_zero_error_n": min_zero_error_n(delta_eff, alpha),
    }


def empirical_bernstein_ucb(
    mean_loss: float,
    sample_var: float,
    n: int,
    *,
    alpha: float = 0.05,
) -> float:
    """Maurer-Pontil one-sided Empirical Bernstein UCB for bounded losses L_j in [0, 1].

    UCB_EB = mean_loss + sqrt(2 * sample_var * ln(2/alpha) / n) + 7 * ln(2/alpha) / (3 * (n - 1)).
    """
    n = _check_count("n", n)
    alpha = _check_open_unit("alpha", alpha)
    if (
        isinstance(mean_loss, bool)
        or not isinstance(mean_loss, (int, float))
        or not math.isfinite(mean_loss)
        or not (0.0 <= float(mean_loss) <= 1.0)
    ):
        raise ValueError("mean_loss must be in [0, 1]")
    if (
        isinstance(sample_var, bool)
        or not isinstance(sample_var, (int, float))
        or not math.isfinite(sample_var)
        or float(sample_var) < 0.0
    ):
        raise ValueError("sample_var must be >= 0")
    if n < 2:
        return 1.0
    log_term = math.log(2.0 / alpha)
    bound = (
        float(mean_loss)
        + math.sqrt(2.0 * float(sample_var) * log_term / n)
        + (7.0 * log_term) / (3.0 * (n - 1))
    )
    return min(1.0, bound)


def min_zero_loss_eb_n(delta_eff: float, alpha: float = 0.05) -> int:
    """Smallest n_b such that Empirical Bernstein UCB <= delta_eff at mean_loss = sample_var = 0."""
    delta_eff = _check_open_unit("delta_eff", delta_eff)
    alpha = _check_open_unit("alpha", alpha)
    n = max(2, math.ceil(1.0 + (7.0 * math.log(2.0 / alpha)) / (3.0 * delta_eff)))
    while empirical_bernstein_ucb(0.0, 0.0, n, alpha=alpha) > delta_eff:
        n += 1
    return n


def evaluate_continuous_bin_risk(
    losses: Sequence[float],
    *,
    delta_0: float = 0.05,
    kappa: float = 1.0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Certify a continuous fractional-loss bin L_j in [0, 1] using Maurer-Pontil EB UCB."""
    vals = [float(x) for x in losses]
    n = len(vals)
    delta_0 = _check_open_unit("delta_0", delta_0)
    alpha = _check_open_unit("alpha", alpha)
    if isinstance(kappa, bool) or not isinstance(kappa, (int, float)) or not math.isfinite(kappa) or kappa <= 0.0:
        raise ValueError("kappa must be > 0")
    delta_eff = delta_0 / float(kappa)
    if n < 2:
        return {
            "certified": False,
            "ucb": 1.0,
            "delta_eff": delta_eff,
            "mean_loss": vals[0] if n == 1 else 1.0,
            "sample_var": 0.0,
            "n": n,
            "min_zero_loss_eb_n": min_zero_loss_eb_n(delta_eff, alpha),
        }
    mean_l = sum(vals) / n
    var_l = sum((v - mean_l) ** 2 for v in vals) / (n - 1)
    ucb = empirical_bernstein_ucb(mean_l, var_l, n, alpha=alpha)
    return {
        "certified": bool(ucb <= delta_eff),
        "ucb": ucb,
        "delta_eff": delta_eff,
        "mean_loss": mean_l,
        "sample_var": var_l,
        "n": n,
        "min_zero_loss_eb_n": min_zero_loss_eb_n(delta_eff, alpha),
    }


def certify_bins_holm_bonferroni(
    bins: Sequence[Any],
    *,
    delta_0: float = 0.05,
    kappa: float = 1.0,
    alpha: float = 0.05,
    max_bins: int = 5,
) -> list[dict[str, Any]]:
    """Simultaneous multi-bin certification applying Bonferroni/Holm alpha / B_bins (B <= 5)."""
    bin_list = list(bins)
    if not bin_list:
        return []
    if len(bin_list) > max_bins:
        raise ValueError(f"simultaneous bin certification supports at most {max_bins} bins")
    alpha_adj = _check_open_unit("alpha", alpha) / len(bin_list)
    results: list[dict[str, Any]] = []
    for b in bin_list:
        ev = evaluate_bin_risk(
            _bin_field(b, "n"),
            _bin_field(b, "errors"),
            delta_0=delta_0,
            kappa=kappa,
            alpha=alpha_adj,
        )
        results.append({
            "bin_id": _bin_field(b, "bin_id"),
            "alpha_adjusted": alpha_adj,
            **ev,
        })
    return results


def _bin_field(bin_: Any, key: str) -> Any:
    if isinstance(bin_, Mapping):
        return bin_.get(key)
    return getattr(bin_, key, None)


def _bin_covers(bin_: Any, prob: float) -> bool:
    low, high = _bin_field(bin_, "prob_low"), _bin_field(bin_, "prob_high")
    for v in (low, high):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return False
    if not (low < high):
        return False
    return bool(low <= prob < high or (prob == high and high >= 1.0))


def _valid_prob(prob: Any) -> bool:
    return (
        not isinstance(prob, bool)
        and isinstance(prob, (int, float))
        and math.isfinite(prob)
        and 0.0 <= prob <= 1.0
    )


def _matching_bins(prob: Any, bins: Sequence[Any] | None) -> list[Any]:
    if not _valid_prob(prob) or not bins:
        return []
    return [b for b in bins if _bin_covers(b, float(prob))]


def select_bin_for_prob(prob: float, bins: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """Return the first bin with ``prob_low <= prob < prob_high`` (top bin includes 1.0), else None."""
    matches = _matching_bins(prob, bins)
    return matches[0] if matches else None


# --------------------------------------------------------------------------------------
# 4. Claim and batch evaluators
# --------------------------------------------------------------------------------------


def _blank_result(claim_id: Any) -> dict[str, Any]:
    return {
        "id": claim_id,
        "status": STATUS_UNVERIFIED,
        "action": ACTION_VERIFY,
        "certified": False,
        "reason": "",
        "tier": None,
        "kappa": None,
        "requires_deterministic_verification": False,
        "span": None,
        "p_entailed": None,
        "p_contradicted": None,
        "bin_id": None,
        "risk": None,
        "execution_authorized": False,
    }


def _finish(res: dict[str, Any], status: str, action: str, reason: str) -> dict[str, Any]:
    res["status"] = status
    res["action"] = action
    res["reason"] = reason
    res["certified"] = bool(status == STATUS_CERTIFIED and action == ACTION_ACCEPT)
    return res


def evaluate_claim(
    claim: Mapping[str, Any],
    *,
    noul: Mapping[str, Any] | None = None,
    bin_table: Sequence[Any] | None = None,
    source_text: str | None = None,
    entailed_min: float = 0.80,
    contradicted_max: float = 0.15,
    delta_0: float = 0.05,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Evaluate one claim. Deterministic rules strictly precede model judgments; fails closed.

    ``claim`` keys: ``id``, ``text``, optional ``quote`` (str or list of str), ``source_text``,
    ``tier``, ``deterministic_verified`` (must be exactly True), ``noul``
    (``{"p_entailed", "p_contradicted"}``). Keyword ``noul`` / ``source_text`` take precedence
    only when the claim does not carry its own.
    """
    claim_id = claim.get("id") if isinstance(claim, Mapping) else None
    res = _blank_result(claim_id)
    if not isinstance(claim, Mapping) or not isinstance(claim.get("text"), str):
        return _finish(res, STATUS_INVALID_CLAIM, ACTION_REJECT, "CLAIM_TEXT_MISSING_OR_NOT_STRING")

    try:
        crit = classify_claim_criticality(claim["text"], claim.get("tier"))
    except ValueError as exc:
        return _finish(res, STATUS_INVALID_CLAIM, ACTION_REJECT, f"INVALID_TIER: {exc}")
    res["tier"], res["kappa"] = crit["tier"], crit["kappa"]
    res["requires_deterministic_verification"] = crit["requires_deterministic_verification"]

    # Rule 1: cited quote(s) must exist in the source before any model judgment.
    quote = claim.get("quote")
    if quote is not None:
        src = claim.get("source_text", source_text)
        quotes: list[Any] = list(quote) if isinstance(quote, (list, tuple)) else [quote]
        if not quotes:
            quotes = [""]
        spans = [span_exists(q, src if src is not None else "") for q in quotes]
        res["span"] = spans[0] if len(spans) == 1 else spans
        missing = [s for s in spans if not s["exists"]]
        if missing:
            return _finish(res, STATUS_REJECT_MISSING_SPAN, ACTION_REJECT, missing[0]["reason"])

    # Rule 2: stateful / code-execution invariants need deterministic verification first.
    if crit["requires_deterministic_verification"] and claim.get("deterministic_verified") is not True:
        return _finish(
            res,
            STATUS_ROUTE_DETERMINISTIC,
            ACTION_VERIFY,
            "DETERMINISTIC_VERIFICATION_REQUIRED: " + ",".join(crit["deterministic_signals"]),
        )

    # Model probabilities (GD2 NOUL). Anything malformed or missing fails closed.
    probs = noul if noul is not None else claim.get("noul")
    probs = probs if isinstance(probs, Mapping) else {}
    p_ent, p_con = probs.get("p_entailed"), probs.get("p_contradicted")
    res["p_entailed"] = p_ent if _valid_prob(p_ent) else None
    res["p_contradicted"] = p_con if _valid_prob(p_con) else None

    # Rule 3: contradiction veto, regardless of how high p_entailed is.
    if _valid_prob(p_con) and p_con >= contradicted_max:
        return _finish(res, STATUS_CONTRADICTED, ACTION_REJECT, "P_CONTRADICTED_AT_OR_ABOVE_MAX")

    # Rule 4: entailment evidence must be present, valid and strong enough.
    if p_ent is None:
        return _finish(res, STATUS_UNVERIFIED, ACTION_VERIFY, "P_ENTAILED_MISSING")
    if not _valid_prob(p_ent):
        return _finish(res, STATUS_UNVERIFIED, ACTION_VERIFY, "P_ENTAILED_INVALID")
    if p_ent < entailed_min:
        return _finish(res, STATUS_UNVERIFIED, ACTION_VERIFY, "P_ENTAILED_BELOW_MIN")
    if not _valid_prob(p_con):
        reason = "P_CONTRADICTED_MISSING" if p_con is None else "P_CONTRADICTED_INVALID"
        return _finish(res, STATUS_UNVERIFIED, ACTION_VERIFY, reason)
    if p_ent + p_con > 1.0 + 1e-9:
        return _finish(res, STATUS_UNVERIFIED, ACTION_VERIFY, "PROBABILITIES_INCONSISTENT")

    # Rule 5: a certified calibration bin must cover p_entailed.
    matches = _matching_bins(p_ent, bin_table)
    if not matches:
        return _finish(res, STATUS_UNCERTIFIED_BIN, ACTION_VERIFY, "NO_BIN_COVERS_P_ENTAILED")
    risks: list[dict[str, Any]] = []
    for b in matches:  # overlapping bins: every covering bin must certify
        try:
            risks.append(
                evaluate_bin_risk(
                    _bin_field(b, "n"),
                    _bin_field(b, "errors"),
                    delta_0=delta_0,
                    kappa=crit["kappa"],
                    alpha=alpha,
                )
            )
        except ValueError:
            return _finish(res, STATUS_UNCERTIFIED_BIN, ACTION_VERIFY, "BIN_STATS_INVALID")
    worst = max(risks, key=lambda r: r["ucb"])
    res["risk"] = worst
    res["bin_id"] = _bin_field(matches[risks.index(worst)], "bin_id")
    if not all(r["certified"] for r in risks):
        return _finish(res, STATUS_UNCERTIFIED_BIN, ACTION_VERIFY, "BIN_UCB_EXCEEDS_BUDGET_OR_N_TOO_SMALL")

    return _finish(res, STATUS_CERTIFIED, ACTION_ACCEPT, "ALL_GATES_PASSED")


def evaluate_claims_batch(
    claims: Iterable[Mapping[str, Any]],
    *,
    noul_by_id: Mapping[Any, Mapping[str, Any]] | None = None,
    bin_table: Sequence[Any] | None = None,
    source_text: str | None = None,
    entailed_min: float = 0.80,
    contradicted_max: float = 0.15,
    delta_0: float = 0.05,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Evaluate many claims; a single bad claim vetoes the batch. Execution is never authorized."""
    results: list[dict[str, Any]] = []
    for claim in claims:
        cid = claim.get("id") if isinstance(claim, Mapping) else None
        noul = noul_by_id.get(cid) if (noul_by_id is not None and cid is not None) else None
        results.append(
            evaluate_claim(
                claim,
                noul=noul,
                bin_table=bin_table,
                source_text=source_text,
                entailed_min=entailed_min,
                contradicted_max=contradicted_max,
                delta_0=delta_0,
                alpha=alpha,
            )
        )

    counts = {ACTION_ACCEPT: 0, ACTION_VERIFY: 0, ACTION_REJECT: 0, "total": len(results)}
    status_counts: dict[str, int] = {}
    for r in results:
        counts[r["action"]] += 1
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1

    if counts[ACTION_REJECT]:
        overall = ACTION_REJECT
    elif counts[ACTION_VERIFY] or not results:
        overall = ACTION_VERIFY
    else:
        overall = ACTION_ACCEPT
    return {
        "overall_action": overall,
        "counts": counts,
        "status_counts": status_counts,
        "claims": results,
        "all_certified": bool(results) and all(r["status"] == STATUS_CERTIFIED for r in results),
        "execution_authorized": False,
    }


__all__ = [
    "ACTION_ACCEPT",
    "ACTION_REJECT",
    "ACTION_VERIFY",
    "BinStats",
    "CLAIM_GATE_VERSION",
    "STATUS_CERTIFIED",
    "STATUS_CONTRADICTED",
    "STATUS_INVALID_CLAIM",
    "STATUS_REJECT_MISSING_SPAN",
    "STATUS_ROUTE_DETERMINISTIC",
    "STATUS_UNCERTIFIED_BIN",
    "STATUS_UNVERIFIED",
    "TIER_CRITICAL",
    "TIER_KAPPA",
    "TIER_PROSE",
    "TIER_TECHNICAL",
    "certify_bins_holm_bonferroni",
    "classify_claim_criticality",
    "empirical_bernstein_ucb",
    "evaluate_bin_risk",
    "evaluate_claim",
    "evaluate_claims_batch",
    "evaluate_continuous_bin_risk",
    "min_zero_error_n",
    "min_zero_loss_eb_n",
    "select_bin_for_prob",
    "span_exists",
]
