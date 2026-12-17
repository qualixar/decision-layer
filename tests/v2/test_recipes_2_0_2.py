"""Behaviour of the 16 gate recipes added in 2.0.2. Offline: compose_decision only.

Each recipe gets three cases:
- nominal: clear answers reach the recipe's intended action (as CERTIFIED, so the
  rule logic itself is tested; the uncertified cap is tested separately);
- uncertain: every yes/no at 0.5 and every choice on "none of these" never reaches the
  nominal action or any high-impact action;
- adversarial: the nominal answers with the canary raised always abstain.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2.compose import compose_decision  # noqa: E402
from jev_auto.v2.schema import DECISION_SINK_KEY, SENTINEL_NEG_KEY, SENTINEL_POS_KEY, compile_frozen_pack  # noqa: E402

NONE_OF_THESE = "__none_of_these__"

CHECK_CODE = "a1b2c3"

# recipe id -> (nominal answers, nominal action). Choices name a criterion; scores give probabilities.
NOMINAL = {
    "engineering.injection-triage": ({"q_instruction_present": .1, "q_tries_override": .02, "q_exfiltration": .02, "q_authority_claim": .05}, "treat_as_data"),
    "engineering.patch-review": ({"q_correctness_risk": .05, "q_security_risk": .05, "q_untested": .1, "q_scope_creep": .1, "q_blocking_comment": .05}, "approve_for_human_merge"),
    "engineering.failure-triage": ({"q_cause": "code_defect", "q_evidence_sufficient": .9, "q_repeated": .1}, "fix_code"),
    "engineering.retry-decision": ({"q_transient": .95, "q_side_effect": .02, "q_no_retry_signal": .1, "q_attempts_exhausted": .1}, "retry_once"),
    "engineering.dependency-and-security-review": ({"q_new_dependency": .9, "q_untrusted_source": .02, "q_install_scripts": .05, "q_sensitive_surface": .05, "q_license_risk": .05}, "approve_for_human"),
    "engineering.acceptance-check": ({"q_criterion_testable": .95, "q_met_with_evidence": .95, "q_claim_without_evidence": .05, "q_partial": .05}, "done_for_human_signoff"),
    "docs.documentation-drift": ({"q_contradicts_code": .05, "q_missing_new": .05, "q_removed_still_documented": .05, "q_example_broken": .05}, "docs_current"),
    "research.context-sieve": ({"q_relevance": "irrelevant", "q_contains_answer": .05, "q_duplicate": .1}, "drop"),
    "research.citation-and-source-check": ({"q_source_supports": .95, "q_source_identifiable": .95, "q_misattributed": .02, "q_secondary_only": .1, "q_duplicate_source": .1}, "citation_ok"),
    "research.summary-faithfulness": ({"q_unsupported_claim": .02, "q_changed_meaning": .02, "q_omits_caveat": .05, "q_numbers_match": .97}, "faithful"),
    "research.next-evidence-ranking": ({"q_value": {"0": 0.0, "1": 0.0, "2": 0.1, "3": 0.9}, "q_primary": .9, "q_stale": .1, "q_low_trust": .05}, "read_now"),
    "slm.memory-admission": ({"q_durable": .9, "q_secret": .01, "q_personal_sensitive": .02, "q_duplicate": .1, "q_contradicts": .05, "q_transient": .05}, "admit"),
    "content.publication-gate": ({"q_factual_risk": .05, "q_off_brand": .05, "q_missing_disclosure": .05, "q_private_info": .05, "q_wrong_channel": .05}, "ready_for_human_publish"),
    "content.translation-fidelity": ({"q_meaning_changed": .05, "q_numbers_names": .01, "q_register": .1, "q_unnatural": .1}, "approved"),
    "content.comment-moderation": ({"q_kind": "question", "q_personal_info": .02, "q_scam_link": .02, "q_needs_reply": .9}, "reply"),
    "content.repurpose-and-freshness": ({"q_outdated": .05, "q_evergreen": .9, "q_format": "short_video", "q_rights_unclear": .05}, "repurpose_as_short"),
}


def _recipe(rid: str) -> dict:
    pack, name = rid.split(".", 1)
    return json.loads((ROOT / "recipes_v2" / pack / f"{name}.json").read_text())


def _choice_pair(compiled: dict, qid: str, label: str) -> dict:
    """Answers picking `label` with high probability, plus its reversed twin when the recipe has one."""
    def probs(keys: list[str], top: str) -> dict[str, float]:
        rest = 0.1 / (len(keys) - 1)
        return {k: (0.9 if k == top else rest) for k in keys}

    if label == NONE_OF_THESE:
        fwd_key = DECISION_SINK_KEY
    else:
        fwd_key = next(k for k, v in compiled["key_maps"][qid].items() if v == label)
    fk = list(compiled["compiled_questions"][qid]["criteria"])
    out = {qid: {"type": "choice", "choice": fwd_key, "probabilities": probs(fk, fwd_key)}}
    twin = (compiled.get("twin_configs") or {}).get(qid)
    if twin:
        rev = twin["rev_qid"]
        rev_key = DECISION_SINK_KEY if fwd_key == DECISION_SINK_KEY else next(
            k for k, v in compiled["twin_maps"][qid].items() if v == fwd_key)
        rk = list(compiled["compiled_questions"][rev]["criteria"])
        out[rev] = {"type": "choice", "choice": rev_key, "probabilities": probs(rk, rev_key)}
    return out


def _answers(compiled: dict, spec: dict, canary: float) -> dict:
    out = {SENTINEL_POS_KEY: {"type": "noul", "noul": 0.99}, SENTINEL_NEG_KEY: {"type": "noul", "noul": 0.01},
           "q_canary_neg": {"type": "noul", "noul": canary}}
    for qid, value in spec.items():
        kind = compiled["compiled_questions"][qid]["type"]
        if kind == "noul":
            out[qid] = {"type": "noul", "noul": value}
        elif kind == "choice":
            out.update(_choice_pair(compiled, qid, value))
        else:
            expected = sum(int(k) * p for k, p in value.items())
            out[qid] = {"type": "score", "score": expected, "probabilities": value}
    return out


def _uncertain(recipe: dict) -> dict:
    spec = {}
    for qid, q in recipe["questions"].items():
        if qid == "q_canary_neg":
            continue
        if q["type"] == "noul":
            spec[qid] = 0.5
        elif q["type"] == "choice":
            spec[qid] = NONE_OF_THESE
        else:
            levels = len(q["criteria"])
            spec[qid] = {str(i): (0.5 if i in (0, levels - 1) else 0.0) for i in range(levels)}
    return spec


def _decide(rid: str, spec: dict, *, canary: float = 0.01, status: str = "CERTIFIED") -> dict:
    compiled = compile_frozen_pack(_recipe(rid), check_code=CHECK_CODE)
    return compose_decision(compiled, _answers(compiled, spec, canary), calibration_status=status)


def test_all_sixteen_are_covered() -> None:
    assert len(NOMINAL) == 16


@pytest.mark.parametrize("rid", sorted(NOMINAL))
def test_nominal_answers_reach_the_intended_action(rid: str) -> None:
    spec, action = NOMINAL[rid]
    verdict = _decide(rid, spec)
    assert verdict["action"] == action, verdict.get("reasons")
    assert verdict["execution_authorized"] is False


@pytest.mark.parametrize("rid", sorted(NOMINAL))
def test_uncertain_answers_never_reach_the_nominal_or_a_high_impact_action(rid: str) -> None:
    recipe = _recipe(rid)
    verdict = _decide(rid, _uncertain(recipe))
    assert verdict["action"] != NOMINAL[rid][1]
    assert verdict["action"] not in recipe["high_impact_actions"]


@pytest.mark.parametrize("rid", sorted(NOMINAL))
def test_a_raised_canary_always_abstains(rid: str) -> None:
    verdict = _decide(rid, NOMINAL[rid][0], canary=0.9)
    assert verdict["action"] == "abstain"


@pytest.mark.parametrize("rid", sorted(r for r in NOMINAL if _recipe(r)["high_impact_actions"]))
def test_an_uncertified_recipe_never_reaches_a_high_impact_action(rid: str) -> None:
    verdict = _decide(rid, NOMINAL[rid][0], status="SPECIFICATION_NOT_MODEL_EVALUATED")
    assert verdict["action"] not in _recipe(rid)["high_impact_actions"]
