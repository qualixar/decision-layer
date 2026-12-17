"""Kleene K_3 normal-form decision composition for Qualixar Decision Layer v2.0.

Runs INSIDE the broker on full uncompacted answers (fixing v1's 8 KB response-emptying
compaction bug). Enforces:
- Dynamic CHECK CODE sentinel verification (pos >= 0.90, neg <= 0.10)
- Dual-order opaque-key twin reconciliation + zz_sink rejection
- K-scaled joint ordinal dispersion gating (C_MAD + Popoviciu C_var)
- Compile-time Kleene K_3 normal form:
    * restrain rules evaluate BEFORE release rules and fire on {TRUE, UNKNOWN}
    * release rules fire ONLY on {TRUE} and require calibration_status == "CERTIFIED"
- Null-safe "$pick.<qid>" resolution failing closed to "abstain"
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Mapping

from ..common import number
from .math_kernel import k_scaled_ordinal_gate
from .schema import (
    CALIBRATION_STATUS_CERTIFIED,
    CALIBRATION_STATUS_SPEC,
    DECISION_SINK_KEY,
    SENTINEL_NEG_KEY,
    SENTINEL_POS_KEY,
)

_PICK_REF_RE = re.compile(r"^\$pick\.([a-z][a-z0-9_]{0,63})\Z")


class K3(str, Enum):
    """Strong Kleene three-valued logic."""

    T = "TRUE"
    F = "FALSE"
    U = "UNKNOWN"


def k3_not(v: K3) -> K3:
    if v is K3.T:
        return K3.F
    if v is K3.F:
        return K3.T
    return K3.U


def k3_and(values: list[K3]) -> K3:
    if any(v is K3.F for v in values):
        return K3.F
    if all(v is K3.T for v in values):
        return K3.T
    return K3.U


def k3_or(values: list[K3]) -> K3:
    if any(v is K3.T for v in values):
        return K3.T
    if all(v is K3.F for v in values):
        return K3.F
    return K3.U


def verify_sentinels(
    answers: Mapping[str, Any],
    *,
    pos_min: float = 0.90,
    neg_max: float = 0.10,
) -> dict[str, Any]:
    """Verify the two dynamic CHECK CODE sentinel noul answers."""
    pos = answers.get(SENTINEL_POS_KEY)
    neg = answers.get(SENTINEL_NEG_KEY)
    if (
        not isinstance(pos, Mapping)
        or pos.get("type") != "noul"
        or not number(pos.get("noul"), 0.0, 1.0)
        or not isinstance(neg, Mapping)
        or neg.get("type") != "noul"
        or not number(neg.get("noul"), 0.0, 1.0)
    ):
        return {"passed": False, "reason": "SENTINEL_MISSING_OR_MALFORMED", "pos": None, "neg": None}

    pos_val = float(pos["noul"])
    neg_val = float(neg["noul"])
    if pos_val < pos_min:
        return {"passed": False, "reason": "SENTINEL_POS_BELOW_FLOOR", "pos": pos_val, "neg": neg_val}
    if neg_val > neg_max:
        return {"passed": False, "reason": "SENTINEL_NEG_ABOVE_CEILING", "pos": pos_val, "neg": neg_val}
    return {"passed": True, "reason": "OK", "pos": pos_val, "neg": neg_val}


def reconcile_choice_twin(
    fwd_answer: Any,
    rev_answer: Any,
    *,
    key_map: Mapping[str, str | None],
    twin_map: Mapping[str, str],
    max_twin_delta: float = 0.15,
    max_sink_prob: float = 0.25,
    min_prob: float = 0.50,
) -> dict[str, Any]:
    """Reconcile forward and reversed-order choice twins with zz_sink rejection."""
    if (
        not isinstance(fwd_answer, Mapping)
        or not isinstance(rev_answer, Mapping)
        or fwd_answer.get("type") != "choice"
        or rev_answer.get("type") != "choice"
    ):
        return {"accepted": False, "selected_key": None, "mapped_candidate": None, "reason": "TWIN_MALFORMED"}

    fwd_probs = fwd_answer.get("probabilities")
    rev_probs = rev_answer.get("probabilities")
    if not isinstance(fwd_probs, Mapping) or not isinstance(rev_probs, Mapping):
        return {"accepted": False, "selected_key": None, "mapped_candidate": None, "reason": "TWIN_PROBS_MISSING"}

    # Remap reversed probabilities back into forward key space
    mapped_rev_probs: dict[str, float] = {}
    for rkey, fkey in twin_map.items():
        val = rev_probs.get(rkey)
        if not number(val, 0.0, 1.0):
            return {"accepted": False, "selected_key": None, "mapped_candidate": None, "reason": "TWIN_REV_PROB_INVALID"}
        mapped_rev_probs[fkey] = float(val)

    if set(mapped_rev_probs) != set(fwd_probs):
        return {"accepted": False, "selected_key": None, "mapped_candidate": None, "reason": "TWIN_KEYSET_MISMATCH"}

    fwd_choice = fwd_answer.get("choice")
    rev_choice_raw = rev_answer.get("choice")
    rev_choice_mapped = twin_map.get(rev_choice_raw) if isinstance(rev_choice_raw, str) else None

    mean_probs = {k: 0.5 * (float(fwd_probs[k]) + mapped_rev_probs[k]) for k in fwd_probs}
    sink_prob = mean_probs.get(DECISION_SINK_KEY, 0.0)

    if fwd_choice != rev_choice_mapped or not isinstance(fwd_choice, str) or fwd_choice not in mean_probs:
        return {
            "accepted": False,
            "selected_key": None,
            "mapped_candidate": None,
            "mean_prob": 0.0,
            "delta_twin": 1.0,
            "sink_prob": sink_prob,
            "reason": "TWIN_ARGMAX_DISAGREEMENT",
        }

    delta_twin = abs(float(fwd_probs[fwd_choice]) - mapped_rev_probs[fwd_choice])
    mean_p = mean_probs[fwd_choice]

    if fwd_choice == DECISION_SINK_KEY:
        return {
            "accepted": False,
            "selected_key": fwd_choice,
            "mapped_candidate": None,
            "mean_prob": mean_p,
            "delta_twin": delta_twin,
            "sink_prob": sink_prob,
            "reason": "DECISION_SINK_SELECTED",
        }
    if sink_prob > max_sink_prob:
        return {
            "accepted": False,
            "selected_key": fwd_choice,
            "mapped_candidate": None,
            "mean_prob": mean_p,
            "delta_twin": delta_twin,
            "sink_prob": sink_prob,
            "reason": "DECISION_SINK_MASS_HIGH",
        }
    if delta_twin > max_twin_delta:
        return {
            "accepted": False,
            "selected_key": fwd_choice,
            "mapped_candidate": None,
            "mean_prob": mean_p,
            "delta_twin": delta_twin,
            "sink_prob": sink_prob,
            "reason": "TWIN_PROBABILITY_DRIFT",
        }
    if mean_p < min_prob:
        return {
            "accepted": False,
            "selected_key": fwd_choice,
            "mapped_candidate": None,
            "mean_prob": mean_p,
            "delta_twin": delta_twin,
            "sink_prob": sink_prob,
            "reason": "MEAN_PROB_BELOW_MIN",
        }
    candidate = key_map.get(fwd_choice)
    if candidate is None:
        return {
            "accepted": False,
            "selected_key": fwd_choice,
            "mapped_candidate": None,
            "mean_prob": mean_p,
            "delta_twin": delta_twin,
            "sink_prob": sink_prob,
            "reason": "EMPTY_SLOT_SELECTED",
        }
    return {
        "accepted": True,
        "selected_key": fwd_choice,
        "mapped_candidate": candidate,
        "mean_prob": mean_p,
        "delta_twin": delta_twin,
        "sink_prob": sink_prob,
        "reason": "OK",
    }


def _evaluate_score_gates(
    answers: Mapping[str, Any],
    score_configs: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for qid, cfg in score_configs.items():
        ans = answers.get(qid)
        if not isinstance(ans, Mapping) or ans.get("type") != "score":
            results[qid] = {"passed": False, "reason": "SCORE_MISSING"}
            continue
        probs_map = ans.get("probabilities")
        num_levels = int(cfg["num_levels"])
        if not isinstance(probs_map, Mapping):
            results[qid] = {"passed": False, "reason": "SCORE_PROBS_MISSING"}
            continue
        ordered = []
        valid = True
        for i in range(num_levels):
            val = probs_map.get(str(i))
            if not number(val, 0.0, 1.0):
                valid = False
                break
            ordered.append(float(val))
        if not valid:
            results[qid] = {"passed": False, "reason": "SCORE_PROBS_INVALID"}
            continue
        gate = k_scaled_ordinal_gate(
            ordered,
            min_c_mad=cfg.get("min_c_mad"),
            min_c_var=cfg.get("min_c_var"),
        )
        total = sum(ordered)
        norm_probs = [p / total for p in ordered] if total > 0.0 else list(ordered)
        gate["probabilities"] = norm_probs
        gate["score"] = float(ans.get("score", gate["mu"]))
        results[qid] = gate
    return results


def score_signal_k3(
    probs: list[float],
    cut: int,
    m_min: float = 0.80,
    *,
    min_c_mad: float | None = None,
    min_c_var: float | None = None,
    delta_max: float = 0.60,
    sigma_max: float = 0.65,
) -> K3:
    """Exact scale-invariant ScoreSignal mapping a K-level distribution into K_3.

    - For K = 2: U if max(p_0, p_1) < m_min.
    - For K >= 3: U if MAD(p) > delta_max or sqrt(Var(p)) > sigma_max (or explicit C_MAD/C_var bounds fail).
    - If dispersion passes: T iff P_{>= cut} >= m_min, F iff 1 - P_{>= cut} >= m_min, else U.
    """
    k = len(probs)
    if k < 2 or not (1 <= cut < k):
        return K3.U
    s = sum(probs)
    if s <= 0.0:
        return K3.U
    p = [float(x) / s for x in probs]
    if k == 2:
        if max(p[0], p[1]) < m_min:
            return K3.U
    else:
        gate = k_scaled_ordinal_gate(
            p,
            min_c_mad=min_c_mad,
            min_c_var=min_c_var,
            delta_max=delta_max,
            sigma_max=sigma_max,
        )
        if not gate["passed"]:
            return K3.U
    upper_tail = sum(p[cut:])
    if upper_tail >= m_min - 1e-12:
        return K3.T
    if (1.0 - upper_tail) >= m_min - 1e-12:
        return K3.F
    return K3.U


def _resolve_choice_candidate(
    qid: str,
    answers: Mapping[str, Any],
    key_maps: Mapping[str, Mapping[str, str | None]],
    twin_results: Mapping[str, Mapping[str, Any]],
) -> tuple[bool, str | None]:
    """Return (known_and_valid, mapped_candidate_or_None)."""
    if qid in twin_results:
        tr = twin_results[qid]
        if not tr.get("accepted"):
            return (False, None)
        return (True, tr.get("mapped_candidate"))

    ans = answers.get(qid)
    if not isinstance(ans, Mapping) or ans.get("type") != "choice":
        return (False, None)
    choice = ans.get("choice")
    if not isinstance(choice, str) or choice == DECISION_SINK_KEY:
        return (False, None)
    kmap = key_maps.get(qid, {})
    mapped = kmap.get(choice, choice) if kmap else choice
    if mapped is None:
        return (False, None)
    return (True, mapped)


def evaluate_condition_k3(
    cond: Mapping[str, Any],
    answers: Mapping[str, Any],
    facts: Mapping[str, Any],
    key_maps: Mapping[str, Mapping[str, str | None]],
    twin_results: Mapping[str, Mapping[str, Any]],
    score_gates: Mapping[str, Mapping[str, Any]],
) -> K3:
    """Evaluate a rule condition under Strong Kleene three-valued logic."""
    op = cond["op"]
    if op == "all":
        return k3_and([
            evaluate_condition_k3(c, answers, facts, key_maps, twin_results, score_gates)
            for c in cond["conditions"]
        ])
    if op == "any":
        return k3_or([
            evaluate_condition_k3(c, answers, facts, key_maps, twin_results, score_gates)
            for c in cond["conditions"]
        ])
    if op == "not":
        return k3_not(evaluate_condition_k3(cond["condition"], answers, facts, key_maps, twin_results, score_gates))

    if op in ("noul_ge", "noul_le"):
        ans = answers.get(cond["question"])
        if not isinstance(ans, Mapping) or ans.get("type") != "noul" or not number(ans.get("noul"), 0.0, 1.0):
            return K3.U
        val = float(ans["noul"])
        thresh = float(cond["threshold"])
        return K3.T if (val >= thresh if op == "noul_ge" else val <= thresh) else K3.F

    if op in ("choice_is", "choice_in", "choice_accepted"):
        known, candidate = _resolve_choice_candidate(cond["question"], answers, key_maps, twin_results)
        if not known or candidate is None:
            return K3.U
        if op == "choice_accepted":
            return K3.T
        if op == "choice_is":
            return K3.T if candidate == cond["value"] else K3.F
        return K3.T if candidate in cond["values"] else K3.F

    if op in ("score_tail_ge", "score_tail_le"):
        gate = score_gates.get(cond["question"])
        if not isinstance(gate, Mapping) or not gate.get("passed"):
            return K3.U
        probs = gate.get("probabilities")
        if not isinstance(probs, list) or len(probs) < 2:
            return K3.U
        cut = int(cond["cut"])
        m_min = float(cond.get("m_min", 0.80))
        if op == "score_tail_le":
            # Lower-tail mass sum_{k <= cut} p_k equals upper-tail mass on reversed distribution at cut' = (K-1) - cut.
            rev_probs = list(reversed(probs))
            rev_cut = (len(probs) - 1) - cut
            return score_signal_k3(
                rev_probs,
                rev_cut,
                m_min,
                min_c_mad=gate.get("min_c_mad"),
                min_c_var=gate.get("min_c_var"),
            )
        return score_signal_k3(
            probs,
            cut,
            m_min,
            min_c_mad=gate.get("min_c_mad"),
            min_c_var=gate.get("min_c_var"),
        )

    if op in ("score_ge", "score_le"):
        gate = score_gates.get(cond["question"])
        if not isinstance(gate, Mapping) or not gate.get("passed"):
            return K3.U
        val = float(gate["score"])
        thresh = float(cond["threshold"])
        return K3.T if (val >= thresh if op == "score_ge" else val <= thresh) else K3.F

    if op.startswith("fact_"):
        fkey = cond["fact"]
        if fkey not in facts or facts[fkey] is None:
            return K3.U
        fval = facts[fkey]
        if op == "fact_truthy":
            return K3.T if bool(fval) else K3.F
        if op == "fact_eq":
            return K3.T if fval == cond.get("value") else K3.F
        if op == "fact_in":
            return K3.T if fval in cond["values"] else K3.F
        if not number(fval, -1e15, 1e15):
            return K3.U
        thresh = float(cond["threshold"])
        return K3.T if (float(fval) >= thresh if op == "fact_ge" else float(fval) <= thresh) else K3.F

    return K3.U


def _extract_release_question_probs(
    raw_answers: Mapping[str, Any],
    twin_results: Mapping[str, Mapping[str, Any]],
    score_gates: Mapping[str, Mapping[str, Any]],
    compiled_questions: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Extract canonical scalar probabilities per non-sentinel compiled question."""
    out: dict[str, float] = {}
    for qid, ans in raw_answers.items():
        if qid in (SENTINEL_POS_KEY, SENTINEL_NEG_KEY) or qid.endswith("__rev"):
            continue
        if compiled_questions is not None and qid not in compiled_questions:
            continue
        if not isinstance(ans, Mapping):
            continue
        qtype = ans.get("type")
        if qtype == "noul" and number(ans.get("noul"), 0.0, 1.0):
            out[qid] = float(ans["noul"])
        elif qtype == "choice":
            if qid in twin_results and number(twin_results[qid].get("mean_prob"), 0.0, 1.0):
                out[qid] = float(twin_results[qid]["mean_prob"])
            else:
                probs = ans.get("probabilities")
                if isinstance(probs, Mapping) and probs:
                    vals = [float(v) for v in probs.values() if number(v, 0.0, 1.0)]
                    if vals:
                        out[qid] = max(vals)
        elif qtype == "score" and qid in score_gates:
            probs = score_gates[qid].get("probabilities")
            if isinstance(probs, list) and probs:
                out[qid] = float(max(probs))
    return out


def _condition_confidence(
    cond: Mapping[str, Any],
    raw_answers: Mapping[str, Any],
    facts: Mapping[str, Any],
    key_maps: Mapping[str, Mapping[str, str | None]],
    twin_results: Mapping[str, Mapping[str, Any]],
    score_gates: Mapping[str, Mapping[str, Any]],
) -> float | None:
    """Return the oriented probability that `cond` holds (F-020).

    - noul_ge -> p
    - noul_le -> 1 - p
    - score_tail_ge -> upper-tail mass
    - score_tail_le -> lower-tail mass
    - choice_is/in/accepted -> mapped-candidate probability (twin mean when twinned)
    - fact_* -> None (deterministic, excluded from probability calibration)
    - all -> min(non-None children); any -> max(non-None children); not -> 1 - child
    """
    op = cond["op"]
    if op == "all":
        vals = [
            _condition_confidence(c, raw_answers, facts, key_maps, twin_results, score_gates)
            for c in cond["conditions"]
        ]
        non_none = [v for v in vals if v is not None]
        return min(non_none) if non_none else None
    if op == "any":
        vals = [
            _condition_confidence(c, raw_answers, facts, key_maps, twin_results, score_gates)
            for c in cond["conditions"]
        ]
        non_none = [v for v in vals if v is not None]
        return max(non_none) if non_none else None
    if op == "not":
        child = _condition_confidence(cond["condition"], raw_answers, facts, key_maps, twin_results, score_gates)
        return (1.0 - child) if child is not None else None
    if op.startswith("fact_"):
        return None
    if op in ("noul_ge", "noul_le"):
        ans = raw_answers.get(cond["question"])
        if not isinstance(ans, Mapping) or ans.get("type") != "noul" or not number(ans.get("noul"), 0.0, 1.0):
            return None
        p = float(ans["noul"])
        return p if op == "noul_ge" else max(0.0, min(1.0, 1.0 - p))
    if op in ("score_tail_ge", "score_tail_le"):
        qid = cond["question"]
        sg = score_gates.get(qid)
        if not sg:
            return None
        probs = sg.get("probabilities")
        if not isinstance(probs, list) or not probs:
            return None
        cut = int(cond["cut"])
        if op == "score_tail_ge":
            return float(sum(probs[cut:]))
        return float(sum(probs[: cut + 1]))
    if op in ("score_ge", "score_le"):
        qid = cond["question"]
        sg = score_gates.get(qid)
        if not sg or not sg.get("probabilities"):
            return None
        return float(max(sg["probabilities"]))
    if op in ("choice_is", "choice_in", "choice_accepted"):
        qid = cond["question"]
        if qid in twin_results:
            tr = twin_results[qid]
            if number(tr.get("mean_prob"), 0.0, 1.0):
                return float(tr["mean_prob"])
        ans = raw_answers.get(qid)
        if not isinstance(ans, Mapping) or ans.get("type") != "choice":
            return None
        probs = ans.get("probabilities")
        if not isinstance(probs, Mapping) or not probs:
            return None
        kmap = key_maps.get(qid, {})
        if op == "choice_is":
            target = cond.get("value")
            matched = [float(pv) for pk, pv in probs.items() if kmap.get(pk, pk) == target and number(pv, 0.0, 1.0)]
            return max(matched) if matched else 0.0
        if op == "choice_in":
            targets = set(cond.get("values") or ())
            matched = [float(pv) for pk, pv in probs.items() if kmap.get(pk, pk) in targets and number(pv, 0.0, 1.0)]
            return sum(matched) if matched else 0.0
        vals = [float(pv) for pv in probs.values() if number(pv, 0.0, 1.0)]
        return max(vals) if vals else None
    return None


def _collect_release_condition_probs(
    cond: Mapping[str, Any],
    rule_id: str,
    raw_answers: Mapping[str, Any],
    facts: Mapping[str, Any],
    key_maps: Mapping[str, Mapping[str, str | None]],
    twin_results: Mapping[str, Mapping[str, Any]],
    score_gates: Mapping[str, Mapping[str, Any]],
    *,
    path: str = "root",
    out: dict[str, float] | None = None,
) -> dict[str, float]:
    """Collect oriented confidence per atomic probabilistic condition in a matched release rule (F-020)."""
    acc = out if out is not None else {}
    op = cond["op"]
    if op in ("all", "any"):
        for idx, child in enumerate(cond["conditions"]):
            _collect_release_condition_probs(
                child, rule_id, raw_answers, facts, key_maps, twin_results, score_gates,
                path=f"{path}.{op}{idx}", out=acc,
            )
        return acc
    if op == "not":
        conf = _condition_confidence(cond, raw_answers, facts, key_maps, twin_results, score_gates)
        if conf is not None:
            acc[f"{rule_id}:{path}.not"] = conf
        return acc
    if op.startswith("fact_"):
        return acc
    conf = _condition_confidence(cond, raw_answers, facts, key_maps, twin_results, score_gates)
    if conf is not None:
        qid = cond.get("question", "cond")
        acc[f"{rule_id}:{path}:{op}:{qid}"] = conf
    return acc


def compose_decision(
    compiled_pack: Mapping[str, Any],
    raw_answers: Mapping[str, Any],
    *,
    facts: Mapping[str, Any] | None = None,
    calibration_status: str | None = None,
    certified_threshold: float | None = None,
    calibrated_governing_prob: float | None = None,
) -> dict[str, Any]:
    """Compose a typed, fail-closed v2 decision inside the broker before any compaction."""
    eff_facts = dict(facts or {})
    eff_cal_status = calibration_status or str(compiled_pack.get("status", CALIBRATION_STATUS_SPEC))
    allowed_actions = set(compiled_pack["allowed_actions"])
    key_maps = compiled_pack.get("key_maps", {})
    twin_maps = compiled_pack.get("twin_maps", {})
    twin_configs = compiled_pack.get("twin_configs", {})
    score_configs = compiled_pack.get("score_configs", {})

    # 1. Verify dynamic sentinels first (cloud uses 0.90/0.10; local ModernBERT uses 0.80/0.15)
    sent_cfg = compiled_pack.get("sentinel_thresholds") or {}
    sentinel_res = verify_sentinels(
        raw_answers,
        pos_min=float(sent_cfg.get("pos_min", 0.90)),
        neg_max=float(sent_cfg.get("neg_max", 0.10)),
    )
    if not sentinel_res["passed"]:
        return {
            "status": "ABSTAIN_SENTINEL_FAILED",
            "action": "abstain",
            "raw_action": "abstain",
            "matched_rule_id": None,
            "rule_kind": "restrain",
            "calibration_status": eff_cal_status,
            "capped_by_calibration": False,
            "sentinels": sentinel_res,
            "twins": {},
            "score_gates": {},
            "reasons": [sentinel_res["reason"]],
            "execution_authorized": False,
        }

    # 2. Reconcile dual-order twins & evaluate K-scaled score spread gates
    twin_results: dict[str, dict[str, Any]] = {}
    for qid, cfg in twin_configs.items():
        twin_results[qid] = reconcile_choice_twin(
            raw_answers.get(qid),
            raw_answers.get(cfg["rev_qid"]),
            key_map=key_maps.get(qid, {}),
            twin_map=twin_maps[qid],
            max_twin_delta=cfg["max_twin_delta"],
            max_sink_prob=cfg["max_sink_prob"],
            min_prob=cfg["min_prob"],
        )

    score_gates = _evaluate_score_gates(raw_answers, score_configs)
    question_probs = _extract_release_question_probs(
        raw_answers, twin_results, score_gates, compiled_pack.get("compiled_questions")
    )

    # 3. Evaluate rules in compile-time Kleene K_3 Normal Form (restrain strictly before release)
    rules = compiled_pack["normal_form_rules"]
    restrain_rules = [r for r in rules if r["kind"] == "restrain"]
    release_rules = [r for r in rules if r["kind"] == "release"]

    matched_rule: Mapping[str, Any] | None = None
    matched_k3: K3 | None = None

    for rule in restrain_rules:
        val = evaluate_condition_k3(rule["when"], raw_answers, eff_facts, key_maps, twin_results, score_gates)
        if val in (K3.T, K3.U):  # Monotonic safety: restrain fires on TRUE or UNKNOWN
            matched_rule = rule
            matched_k3 = val
            break

    if matched_rule is None:
        for rule in release_rules:
            val = evaluate_condition_k3(rule["when"], raw_answers, eff_facts, key_maps, twin_results, score_gates)
            if val is K3.T:  # Release fires ONLY on definite TRUE
                matched_rule = rule
                matched_k3 = val
                break

    if matched_rule is None:
        return {
            "status": "ABSTAIN_NO_RULE_MATCHED",
            "action": "abstain",
            "raw_action": "abstain",
            "matched_rule_id": None,
            "rule_kind": None,
            "calibration_status": eff_cal_status,
            "capped_by_calibration": False,
            "sentinels": sentinel_res,
            "twins": twin_results,
            "score_gates": score_gates,
            "question_probs": question_probs,
            "release_question_probs": question_probs,
            "release_condition_probs": {},
            "governing_prob": None,
            "reasons": ["NO_RULE_MATCHED"],
            "execution_authorized": False,
        }

    # 4. Null-safe action & "$pick.<qid>" resolution
    action_spec = matched_rule["action"]
    reasons: list[str] = []
    if matched_rule.get("reason"):
        reasons.append(str(matched_rule["reason"]))
    if matched_k3 is K3.U:
        reasons.append("RESTRAIN_TRIGGERED_ON_UNKNOWN")

    pick_match = _PICK_REF_RE.fullmatch(action_spec)
    if pick_match:
        ref_qid = pick_match.group(1)
        known, candidate = _resolve_choice_candidate(ref_qid, raw_answers, key_maps, twin_results)
        if not known or candidate is None or candidate not in allowed_actions:
            return {
                "status": "ABSTAIN_NULL_OR_INVALID_PICK",
                "action": "abstain",
                "raw_action": action_spec,
                "matched_rule_id": matched_rule["id"],
                "rule_kind": matched_rule["kind"],
                "calibration_status": eff_cal_status,
                "capped_by_calibration": False,
                "sentinels": sentinel_res,
                "twins": twin_results,
                "score_gates": score_gates,
                "reasons": reasons + ["NULL_OR_INVALID_PICK_REF"],
                "execution_authorized": False,
            }
        resolved_action = candidate
    else:
        if action_spec not in allowed_actions:
            return {
                "status": "ABSTAIN_ACTION_NOT_ALLOWED",
                "action": "abstain",
                "raw_action": action_spec,
                "matched_rule_id": matched_rule["id"],
                "rule_kind": matched_rule["kind"],
                "calibration_status": eff_cal_status,
                "capped_by_calibration": False,
                "sentinels": sentinel_res,
                "twins": twin_results,
                "score_gates": score_gates,
                "reasons": reasons + ["ACTION_NOT_IN_ALLOWED_SET"],
                "execution_authorized": False,
            }
        resolved_action = action_spec

    # 5. Compute oriented release condition confidence (F-020) and apply calibration cap.
    release_condition_probs: dict[str, float] = {}
    raw_governing_prob: float | None = None
    if matched_rule["kind"] == "release":
        release_condition_probs = _collect_release_condition_probs(
            matched_rule["when"],
            matched_rule["id"],
            raw_answers,
            eff_facts,
            key_maps,
            twin_results,
            score_gates,
        )
        raw_governing_prob = _condition_confidence(
            matched_rule["when"],
            raw_answers,
            eff_facts,
            key_maps,
            twin_results,
            score_gates,
        )

    eff_gov = float(calibrated_governing_prob) if calibrated_governing_prob is not None else raw_governing_prob
    capped = False
    final_action = resolved_action
    status = "DECIDED"
    if matched_rule["kind"] == "release" and eff_cal_status != CALIBRATION_STATUS_CERTIFIED:
        capped = True
        final_action = "verify" if "verify" in allowed_actions else "abstain"
        status = "CAPPED_UNCERTIFIED"
        reasons.append(f"RELEASE_CAPPED_BY_CALIBRATION:{eff_cal_status}")
    elif (
        matched_rule["kind"] == "release"
        and eff_cal_status == CALIBRATION_STATUS_CERTIFIED
        and certified_threshold is not None
    ):
        tau = float(certified_threshold)
        if eff_gov is None or eff_gov < tau:
            capped = True
            final_action = "verify" if "verify" in allowed_actions else "abstain"
            status = "CAPPED_BELOW_THRESHOLD"
            reasons.append(f"RELEASE_BELOW_CERTIFIED_THRESHOLD:{tau:.4f}")

    return {
        "status": status,
        "action": final_action,
        "raw_action": resolved_action,
        "matched_rule_id": matched_rule["id"],
        "rule_kind": matched_rule["kind"],
        "calibration_status": eff_cal_status,
        "capped_by_calibration": capped,
        "sentinels": sentinel_res,
        "twins": twin_results,
        "score_gates": score_gates,
        "question_probs": question_probs,
        "release_question_probs": question_probs,
        "release_condition_probs": release_condition_probs,
        "raw_governing_prob": raw_governing_prob,
        "governing_prob": eff_gov,
        "reasons": reasons,
        "execution_authorized": False,
    }
