"""Deterministic helpers for the Analytics & Growth recipes (pure standard library).

Hard measurements stay in Python. A model is asked only the judgment questions that
cannot be computed: floors, power analysis, shrinkage, traffic cleaning, comment
sanitising and Sybil-resistant demand scoring are all done here and passed to a
recipe as facts.

Public functions:
- check_analytics_floors: impression / view / duration floors with exact Wilson 95% CIs
- filter_organic_traffic: strips paid / promoted traffic before any statistic is used
- build_retention_cliff_part: budget-checked native video slice around a retention cliff
- watch_time_share_power_gate: two-proportion power for CTR and Watch-Time Share splits
- empirical_bayes_beta_binomial / fit_eb_prior: Beta-Binomial shrinkage for small samples
- sanitize_comment_text: removes URLs, emails, phone numbers, and @handles
- score_comment_demand_sybil_resistant: one vote per author, quorum-gated demand score
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Any

from ..common import AutoError
from .ledger import estimate_modality_tokens
from .math_kernel import beta_ppf, two_proportion_power_arm, wilson_ci
from .media import build_static_video_part, check_video_token_budget, validate_media_path
from .schema import GREEN_MAX_TOKENS

DEFAULT_MIN_IMPRESSIONS = 2500
DEFAULT_MIN_VIEWS = 200
DEFAULT_MIN_DURATION_S = 60.0
DEFAULT_MIN_SPLIT_IMPRESSIONS = 3500
DEFAULT_WTS_VARIANCE_INFLATION = 2.02

#: Format weights for comment demand. Unknown formats and the decision sink weigh nothing.
FORMAT_WEIGHTS: dict[str, float] = {
    "deep_tutorial": 1.0,
    "15m_build_tutorial": 1.0,
    "benchmark_teardown": 0.85,
    "short_overview": 0.25,
    "zz_sink": 0.0,
}

_PAID_TOKENS = frozenset({"paid", "promote", "promoted", "promotion", "ad", "ads", "advertising", "advertisement", "sponsored"})
_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL_RE = re.compile(
    r"(?:\b(?:https?|ftp)://|\bwww\.)\S+"
    r"|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|io|dev|ai|co|me|app|ly|gl|be|tv|xyz|info|edu|gov)\b(?:/\S*)?",
    re.IGNORECASE,
)
_HANDLE_RE = re.compile(r"(?<![\w.@])@[\w.]{1,30}\w")
_PHONE_RE = re.compile(r"(?<![\w.])\+?\d[\d\s().\-]{6,}\d(?![\w])")
_MIN_PHONE_DIGITS = 8
_MAX_CLEAN_TEXT_CHARS = 280


# ------------------------------------------------------------------ input checks


def _count(value: Any, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AutoError(code)
    return value


def _positive_float(value: Any, code: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise AutoError(code)
    number = float(value)
    if number < 0 or (number == 0 and not allow_zero):
        raise AutoError(code)
    return number


def _probability(value: Any, code: str) -> float:
    number = _positive_float(value, code, allow_zero=True)
    if number > 1.0:
        raise AutoError(code)
    return number


# ------------------------------------------------------------------------ floors


def check_analytics_floors(
    *,
    organic_browse_impressions: int,
    organic_views: int,
    duration_seconds: float,
    min_impressions: int = DEFAULT_MIN_IMPRESSIONS,
    min_views: int = DEFAULT_MIN_VIEWS,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    clicks: int | None = None,
    retained_30s: int | None = None,
) -> dict[str, Any]:
    """Check minimum-evidence floors and attach exact 95% Wilson intervals.

    `clicks` (of the Browse impressions) and `retained_30s` (of the organic views) are
    optional. When given, the matching Wilson interval is returned. The fact names are
    fixed so a recipe can read them: `browse_impressions_ge_2500`, `organic_views_ge_200`,
    `duration_ge_60s`; the floor values themselves are the parameters. `advisory_only` is
    True whenever any floor is missed, so the result can only ever advise.
    """
    impressions = _count(organic_browse_impressions, "ANALYTICS_IMPRESSIONS")
    views = _count(organic_views, "ANALYTICS_VIEWS")
    duration = _positive_float(duration_seconds, "ANALYTICS_DURATION", allow_zero=True)
    floor_imp = _count(min_impressions, "ANALYTICS_FLOOR")
    floor_views = _count(min_views, "ANALYTICS_FLOOR")
    floor_dur = _positive_float(min_duration_s, "ANALYTICS_FLOOR", allow_zero=True)

    imp_ok = impressions >= floor_imp
    views_ok = views >= floor_views
    dur_ok = duration >= floor_dur

    result: dict[str, Any] = {
        "browse_impressions_ge_2500": imp_ok,
        "organic_views_ge_200": views_ok,
        "duration_ge_60s": dur_ok,
        "has_min_impressions_floor": imp_ok,
        "has_min_views_floor": views_ok,
        "advisory_only": not (imp_ok and views_ok and dur_ok),
        "organic_browse_impressions": impressions,
        "organic_views": views,
        "duration_seconds": duration,
        "ctr_wilson_95": None,
        "retention_30s_wilson_95": None,
    }
    if clicks is not None:
        k = _count(clicks, "ANALYTICS_CLICKS")
        if k > impressions:
            raise AutoError("ANALYTICS_CLICKS")
        lo, hi = wilson_ci(k, impressions)
        result["ctr_wilson_95"] = {"successes": k, "trials": impressions, "rate": k / impressions if impressions else 0.0, "low": lo, "high": hi}
    if retained_30s is not None:
        k = _count(retained_30s, "ANALYTICS_RETAINED")
        if k > views:
            raise AutoError("ANALYTICS_RETAINED")
        lo, hi = wilson_ci(k, views)
        result["retention_30s_wilson_95"] = {"successes": k, "trials": views, "rate": k / views if views else 0.0, "low": lo, "high": hi}
    return result


# ------------------------------------------------------------------ paid stripping


def _source_label(row: Mapping[str, Any]) -> str:
    for key in ("source", "traffic_source", "type", "name"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _is_paid(row: Mapping[str, Any]) -> bool:
    if row.get("is_paid") is True or row.get("paid") is True:
        return True
    folded = unicodedata.normalize("NFKC", _source_label(row)).casefold()
    return any(token in _PAID_TOKENS for token in _TOKEN_SPLIT.split(folded) if token)


def filter_organic_traffic(traffic_sources: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Drop paid, promoted, advertising and sponsored traffic and total what is left.

    Each row is a mapping with a source label (`source`, `traffic_source`, `type`, or
    `name`), `views`, and optionally `browse_impressions`. A row is paid when any word in
    its label is one of paid, promote, promoted, ad, ads, advertising, or sponsored, or
    when it carries `is_paid: true`. A malformed row raises, it is never skipped.
    """
    if isinstance(traffic_sources, (str, bytes)) or not isinstance(traffic_sources, Sequence):
        raise AutoError("TRAFFIC_SOURCES_INVALID")
    organic_views = 0
    organic_impressions = 0
    stripped_views = 0
    stripped_impressions = 0
    stripped_rows = 0
    for row in traffic_sources:
        if not isinstance(row, Mapping):
            raise AutoError("TRAFFIC_SOURCES_INVALID")
        views = _count(row.get("views", 0), "TRAFFIC_SOURCES_INVALID")
        impressions = _count(row.get("browse_impressions", 0), "TRAFFIC_SOURCES_INVALID")
        if _is_paid(row):
            stripped_views += views
            stripped_impressions += impressions
            stripped_rows += 1
        else:
            organic_views += views
            organic_impressions += impressions
    return {
        "organic_views": organic_views,
        "organic_browse_impressions": organic_impressions,
        "stripped_paid_views": stripped_views,
        "stripped_paid_browse_impressions": stripped_impressions,
        "stripped_rows": stripped_rows,
        "paid_traffic_stripped": True,
    }


# ------------------------------------------------------------- retention cliff part


def _offset(seconds: float) -> str:
    text = f"{seconds:.3f}".rstrip("0").rstrip(".")
    return f"{text}s"


def build_retention_cliff_part(
    *,
    path: str | Path | None = None,
    file_uri: str | None = None,
    cliff_start_s: float,
    cliff_end_s: float,
    duration_seconds: float,
    pad_before_s: float = 10.0,
    pad_after_s: float = 5.0,
    fps: float = 2.0,
    resolution: str = "high",
    num_questions: int = 9,
    content_layers: Sequence[str] = ("frames", "audio"),
    mime_type: str = "video/mp4",
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Native static video part for `[cliff_start - pad_before, cliff_end + pad_after]`.

    The slice is clamped to `[0, duration_seconds]`, sampled at `fps` (default 2 frames
    per second) and `resolution` (default high), and checked against the interactive
    token budget. A slice that does not fit raises MEDIA_TOKEN_BUDGET_EXCEEDED.
    """
    start = _positive_float(cliff_start_s, "CLIFF_WINDOW", allow_zero=True)
    end = _positive_float(cliff_end_s, "CLIFF_WINDOW")
    duration = _positive_float(duration_seconds, "CLIFF_WINDOW")
    before = _positive_float(pad_before_s, "CLIFF_WINDOW", allow_zero=True)
    after = _positive_float(pad_after_s, "CLIFF_WINDOW", allow_zero=True)
    if end <= start or start >= duration:
        raise AutoError("CLIFF_WINDOW")
    if (path is None) == (file_uri is None):
        raise AutoError("MEDIA_SOURCE")

    win_start = max(0.0, start - before)
    win_end = min(duration, end + after)
    # Offsets are written with millisecond precision; round both ends the same way.
    start_offset = _offset(win_start)
    end_offset = _offset(win_end)
    if float(end_offset[:-1]) <= float(start_offset[:-1]):
        raise AutoError("CLIFF_WINDOW")
    seconds = round(float(end_offset[:-1]) - float(start_offset[:-1]), 6)

    source: dict[str, Any] = {}
    if file_uri is not None:
        source["file_uri"] = file_uri
    else:
        source["path"] = str(validate_media_path(path))  # type: ignore[arg-type]

    layers = tuple(content_layers)
    budget = dict(
        check_video_token_budget(
            segments=[{"clip_seconds": seconds, "fps": float(fps), "resolution": resolution}],
            interactive=True,
            num_questions=num_questions,
            max_tokens=max_tokens,
        )
    )
    audio_overhead = 0
    if "audio" in layers:
        audio_overhead = estimate_modality_tokens(audio_seconds=[seconds], num_questions=1) - estimate_modality_tokens(
            num_questions=1
        )
        total = budget["estimated_tokens"] + audio_overhead
        if total > budget["limit"]:
            raise AutoError("MEDIA_TOKEN_BUDGET_EXCEEDED")
        budget["estimated_tokens"] = total
    budget["audio_overhead_tokens"] = audio_overhead
    budget["within_green"] = bool(budget["estimated_tokens"] <= GREEN_MAX_TOKENS)

    part = build_static_video_part(
        mime_type=mime_type,
        start_offset=start_offset,
        end_offset=end_offset,
        fps=float(fps),
        media_resolution=resolution,
        content_layers=layers,
        **source,
    )
    return {
        "parts": [part],
        "budget": budget,
        "window": {
            "start_s": float(start_offset[:-1]),
            "end_s": float(end_offset[:-1]),
            "seconds": seconds,
            "cliff_start_s": start,
            "cliff_end_s": end,
        },
        "cliff_window_within_budget": True,
    }


# ------------------------------------------------------------------- power gate


def watch_time_share_power_gate(
    *,
    baseline_ctr: float,
    relative_lift: float,
    projected_14d_impressions: int,
    wts_variance_inflation: float = DEFAULT_WTS_VARIANCE_INFLATION,
    alpha: float = 0.05,
    power: float = 0.80,
    min_split_impressions: int = DEFAULT_MIN_SPLIT_IMPRESSIONS,
) -> dict[str, Any]:
    """Per-arm sample sizes for a two-arm split and the ship-or-test decision.

    `n_ctr` is the exact two-proportion z-test size per arm for the CTR lift. The
    Watch-Time Share size is `ceil(wts_variance_inflation * n_ctr)`, because per-impression
    watch time is a mixture (most impressions earn zero) with about twice the variance of
    a click. When the projected 14-day impressions cannot cover `min_split_impressions`
    or both arms (`2 * n_ctr`), a live split would never finish, so the answer is
    `ship_slot_1_100pct`: put the pre-ranked best candidate in slot 1 for everyone.
    """
    p1 = _positive_float(baseline_ctr, "POWER_INPUT")
    lift = _positive_float(relative_lift, "POWER_INPUT")
    projected = _count(projected_14d_impressions, "POWER_INPUT")
    inflation = _positive_float(wts_variance_inflation, "POWER_INPUT")
    floor = _count(min_split_impressions, "POWER_INPUT")
    if not (0.0 < alpha < 1.0) or not (0.0 < power < 1.0) or not math.isfinite(alpha) or not math.isfinite(power):
        raise AutoError("POWER_INPUT")
    normal = NormalDist()
    try:
        arm = two_proportion_power_arm(
            p1,
            lift,
            z_alpha=normal.inv_cdf(1.0 - alpha / 2.0),
            z_beta=normal.inv_cdf(power),
        )
    except ValueError:
        raise AutoError("POWER_INPUT") from None

    n_ctr = int(arm["n_arm_ctr"])
    n_wts = math.ceil(inflation * n_ctr)
    need_ctr_total = 2 * n_ctr
    projected_ok = projected >= floor
    power_ok = projected >= need_ctr_total
    run_split = projected_ok and power_ok
    return {
        "baseline_ctr": p1,
        "target_ctr": float(arm["p2"]),
        "relative_lift": lift,
        "n_arm_ctr": n_ctr,
        "total_2arm_ctr": need_ctr_total,
        "n_arm_wts": n_wts,
        "total_2arm_wts": 2 * n_wts,
        "n_arm_wts_exact_inflation": int(arm["n_arm_watch_time"]),
        "wts_variance_inflation": inflation,
        "wts_power_met": projected >= 2 * n_wts,
        "projected_14d_impressions": projected,
        "projected_14d_impressions_ge_3500": projected_ok,
        "power_gate_met_for_split": power_ok,
        "recommended_action": "run_2arm_test" if run_split else "ship_slot_1_100pct",
    }


# ---------------------------------------------------------------- Empirical Bayes


def empirical_bayes_beta_binomial(
    successes: int,
    trials: int,
    *,
    prior_mean: float = 0.020,
    prior_strength: float = 500.0,
    lower_quantile: float = 0.10,
) -> dict[str, Any]:
    """Beta-Binomial posterior for a small-sample rate, shrunk toward a channel prior.

    The prior is `Beta(prior_mean * M, (1 - prior_mean) * M)` with `M = prior_strength`.
    Returns the posterior mean, the exact 95% credible interval, and the conservative
    floor `Beta_q(k + alpha0, n - k + beta0)` (q = `lower_quantile`, default 0.10). Rank
    candidates by `conservative_floor`, never by the raw rate: 3/50 (6%) shrinks to
    13/550 (2.36%) and ranks below 65/2500 (2.50%).
    """
    k = _count(successes, "EB_INPUT")
    n = _count(trials, "EB_INPUT")
    if k > n:
        raise AutoError("EB_INPUT")
    if not (0.0 < prior_mean < 1.0) or not math.isfinite(prior_mean):
        raise AutoError("EB_INPUT")
    strength = _positive_float(prior_strength, "EB_INPUT")
    if not (0.0 < lower_quantile < 0.5):
        raise AutoError("EB_INPUT")
    alpha0 = prior_mean * strength
    beta0 = (1.0 - prior_mean) * strength
    a_post = alpha0 + k
    b_post = beta0 + (n - k)
    mean = a_post / (a_post + b_post)
    floor = beta_ppf(lower_quantile, a_post, b_post)
    return {
        "successes": k,
        "trials": n,
        "raw_rate": (k / n) if n else 0.0,
        "prior_mean": prior_mean,
        "prior_strength": strength,
        "alpha0": alpha0,
        "beta0": beta0,
        "alpha_post": a_post,
        "beta_post": b_post,
        "posterior_mean": mean,
        "ci_95_low": beta_ppf(0.025, a_post, b_post),
        "ci_95_high": beta_ppf(0.975, a_post, b_post),
        "lower_quantile": lower_quantile,
        "conservative_floor": floor,
        "eb_conservative_floor_above_prior": floor > prior_mean,
        "weight_on_data": (n / (n + strength)) if n else 0.0,
    }


def fit_eb_prior(
    observations: Sequence[tuple[int, int]],
    *,
    m_min: float = 50.0,
    m_max: float = 5000.0,
    default_mean: float = 0.020,
    default_strength: float = 500.0,
) -> dict[str, Any]:
    """Fit a channel prior `(mean, strength)` from past `(successes, trials)` pairs.

    Method of moments for the Beta-Binomial: the mean is the pooled rate, and the
    over-dispersion `rho = 1 / (M + 1)` comes from the weighted spread of the observed
    rates around it. `M` is clamped to `[m_min, m_max]`. With fewer than three usable
    observations, or a degenerate pooled rate, the defaults are returned unchanged.
    """
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Sequence):
        raise AutoError("EB_INPUT")
    if not (0.0 < m_min <= m_max) or not (0.0 < default_mean < 1.0) or default_strength <= 0.0:
        raise AutoError("EB_INPUT")
    usable: list[tuple[int, int]] = []
    for item in observations:
        if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 2:
            raise AutoError("EB_INPUT")
        k = _count(item[0], "EB_INPUT")
        n = _count(item[1], "EB_INPUT")
        if k > n:
            raise AutoError("EB_INPUT")
        if n > 0:
            usable.append((k, n))

    def default(reason: str) -> dict[str, Any]:
        return {
            "prior_mean": default_mean,
            "prior_strength": default_strength,
            "alpha0": default_mean * default_strength,
            "beta0": (1.0 - default_mean) * default_strength,
            "n_observations": len(usable),
            "source": "default",
            "reason": reason,
            "clamped": False,
        }

    if len(usable) < 3:
        return default("TOO_FEW_OBSERVATIONS")
    total_n = sum(n for _, n in usable)
    mu = sum(k for k, _ in usable) / total_n
    if not (0.0 < mu < 1.0):
        return default("DEGENERATE_POOLED_RATE")
    m = len(usable)
    spread = sum(n * ((k / n) - mu) ** 2 for k, n in usable)
    sum_sq = sum(n * n for _, n in usable)
    base = mu * (1.0 - mu)
    denom = (total_n - sum_sq / total_n) - (m - 1)
    if denom <= 0.0:
        return default("UNIDENTIFIABLE_DISPERSION")
    rho = (spread / base - (m - 1)) / denom
    clamped = False
    if rho <= 0.0:
        strength = m_max
        clamped = True
    else:
        strength = (1.0 / rho) - 1.0
        if strength < m_min:
            strength, clamped = m_min, True
        elif strength > m_max:
            strength, clamped = m_max, True
    return {
        "prior_mean": mu,
        "prior_strength": strength,
        "alpha0": mu * strength,
        "beta0": (1.0 - mu) * strength,
        "n_observations": m,
        "source": "fitted",
        "reason": "OK",
        "clamped": clamped,
    }


# ------------------------------------------------------------------ comment demand


def sanitize_comment_text(text: str) -> str:
    """Remove URLs, emails, phone numbers, and @handles; fold odd Unicode; trim."""
    if not isinstance(text, str):
        raise AutoError("COMMENT_TEXT_INVALID")
    folded = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    cleaned = _EMAIL_RE.sub(" ", folded)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _HANDLE_RE.sub(" ", cleaned)
    cleaned = _PHONE_RE.sub(lambda m: " " if sum(c.isdigit() for c in m.group(0)) >= _MIN_PHONE_DIGITS else m.group(0), cleaned)
    cleaned = "".join(ch if (ch.isprintable() or ch in "\n\t") else " " for ch in cleaned)
    return " ".join(cleaned.split())


def _author_key(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    folded = unicodedata.normalize("NFKC", value).translate(_ZERO_WIDTH).strip().casefold()
    if not folded:
        return None
    return hashlib.sha256(folded.encode("utf-8")).hexdigest()[:16]


def _score_value(row: Mapping[str, Any], key: str, high: float) -> float | None:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    if not 0.0 <= float(value) <= high:
        return None
    return float(value)


def score_comment_demand_sybil_resistant(
    comments: Sequence[Mapping[str, Any]],
    *,
    min_unique_authors: int = 3,
    max_inject_prob: float = 0.10,
) -> dict[str, Any]:
    """Quorum-gated, one-vote-per-author demand score over pre-judged comments.

    Each comment is a mapping with `author_id`, `text`, `likes`, `inject_prob` (0..1),
    `pain` (0..1), `buying` (0..1), `format` (a key of FORMAT_WEIGHTS) and
    `specificity` (0..3). The signal of one comment is

        pain * buying * w_fmt * (1 + specificity / 3) * ln(2 + max(0, likes))

    Comments with `inject_prob >= max_inject_prob`, a missing or malformed field, or no
    author are excluded (fail closed). Each author keeps only their strongest comment,
    so ten comments from one author count once. Authors count toward the quorum only
    when their strongest signal is positive. Below `min_unique_authors` such authors the
    demand score is 0.0 and `sybil_quorum_met` is False.
    """
    if isinstance(comments, (str, bytes)) or not isinstance(comments, Sequence):
        raise AutoError("COMMENTS_INVALID")
    quorum = _count(min_unique_authors, "COMMENTS_INVALID")
    if not (0.0 < max_inject_prob <= 1.0) or not math.isfinite(max_inject_prob):
        raise AutoError("COMMENTS_INVALID")

    best: dict[str, float] = {}
    clean_authors: set[str] = set()
    best_text: dict[str, str] = {}
    excluded_injection = 0
    excluded_malformed = 0

    for row in comments:
        if not isinstance(row, Mapping):
            raise AutoError("COMMENTS_INVALID")
        author = _author_key(row.get("author_id"))
        inject = _score_value(row, "inject_prob", 1.0)
        if author is None or inject is None:
            excluded_malformed += 1
            continue
        if inject >= max_inject_prob:
            excluded_injection += 1
            continue
        pain = _score_value(row, "pain", 1.0)
        buying = _score_value(row, "buying", 1.0)
        specificity = _score_value(row, "specificity", 3.0)
        likes_raw = row.get("likes", 0)
        fmt = row.get("format", row.get("fmt"))
        text = row.get("text", "")
        if (
            pain is None
            or buying is None
            or specificity is None
            or isinstance(likes_raw, bool)
            or not isinstance(likes_raw, (int, float))
            or not math.isfinite(float(likes_raw))
            or not isinstance(fmt, str)
            or not isinstance(text, str)
        ):
            excluded_malformed += 1
            continue
        clean_authors.add(author)
        weight = FORMAT_WEIGHTS.get(fmt, 0.0)
        signal = pain * buying * weight * (1.0 + specificity / 3.0) * math.log(2.0 + max(0.0, float(likes_raw)))
        if signal > best.get(author, -1.0):
            best[author] = signal
            best_text[author] = sanitize_comment_text(text)[:_MAX_CLEAN_TEXT_CHARS]

    signal_authors = sorted(a for a, s in best.items() if s > 0.0)
    quorum_met = len(signal_authors) >= quorum
    score = sum(best[a] for a in signal_authors) if quorum_met else 0.0
    return {
        "demand_score": float(score),
        "sybil_quorum_met": quorum_met,
        "unique_clean_authors": len(clean_authors),
        "unique_signal_authors": len(signal_authors),
        "unique_clean_authors_ge_3": len(signal_authors) >= 3,
        "demand_score_positive": score > 0.0,
        "pii_and_links_stripped": True,
        "excluded_injection": excluded_injection,
        "excluded_malformed": excluded_malformed,
        "top_signals": [
            {"author": a, "signal": best[a], "text": best_text[a]}
            for a in sorted(signal_authors, key=lambda x: (-best[x], x))[:5]
        ],
    }
