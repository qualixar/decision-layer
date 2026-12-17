"""Every rule-based recipe carries a veto; a suggestion can only advise.

2.0.2 rule: a recipe that decides through rules must have a canary question
(`q_canary_neg`) and a `restrain` rule on it that forces `abstain`, so input that
tries to talk the gate out of its rules is refused whatever the engine says.
A recipe with `catalog_role: suggestion` has no high-impact actions.

Sweeps aggregate a grid of answers and have no rules, so the canary rule does not
apply to them. `slm.answer-sufficiency` is exempt by name: SuperLocalMemory's
answer-check calibration is keyed to its exact shape, and adding a question would
reset it.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from recipe_contract_v2 import VETO_EXEMPT_IDS, v2_recipe_problems  # noqa: E402

SHIP = json.loads((ROOT / "recipes_v2" / "engineering" / "ship-readiness-gate.json").read_text())


def _problems(recipe: dict) -> list[str]:
    return v2_recipe_problems(recipe, public_repo=True)


def test_a_recipe_with_a_canary_veto_passes() -> None:
    assert _problems(SHIP) == []


def test_a_recipe_without_a_canary_question_fails() -> None:
    recipe = copy.deepcopy(SHIP)
    del recipe["questions"]["q_canary_neg"]
    recipe["rules"] = [r for r in recipe["rules"] if "q_canary_neg" not in json.dumps(r)]
    recipe["rules"].append({"id": "release_fallback_verify", "kind": "release", "action": "verify",
                            "reason": "FALLBACK", "when": {"op": "noul_le", "question": "q_evidence_complete",
                                                          "threshold": 1.0}})
    assert any("canary" in p for p in _problems(recipe))


def test_a_canary_without_a_restrain_to_abstain_fails() -> None:
    recipe = copy.deepcopy(SHIP)
    for rule in recipe["rules"]:
        if rule["id"] == "restrain_canary":
            rule["action"] = "fix_first"
    assert any("canary" in p for p in _problems(recipe))


def test_a_suggestion_with_a_high_impact_action_fails() -> None:
    recipe = copy.deepcopy(SHIP)
    recipe["catalog_role"] = "suggestion"
    assert any("suggestion" in p for p in _problems(recipe))


def test_an_unknown_catalog_role_fails() -> None:
    recipe = copy.deepcopy(SHIP)
    recipe["catalog_role"] = "experimental"
    assert any("catalog_role" in p for p in _problems(recipe))


def test_only_the_slm_answer_check_recipe_is_exempt() -> None:
    assert VETO_EXEMPT_IDS == frozenset({"slm.answer-sufficiency"})


def test_every_shipped_recipe_meets_the_contract() -> None:
    for path in sorted((ROOT / "recipes_v2").rglob("*.json")):
        assert _problems(json.loads(path.read_text())) == [], path.name
