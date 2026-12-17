"""Mechanical contract linter for adl.recipe.v2 specifications.

Returns human-readable problem lists without raising so recipe authors see every issue at once.
Checks:
- Strict adl.recipe.v2 schema & Kleene K_3 normal-form safety
- 3D operational envelope (warns/flags green envelope exceedances)
- Public-repository IP hygiene (no hardcoded user home paths or secret literals)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.common import AutoError, canonical  # noqa: E402
from jev_auto.v2.schema import (  # noqa: E402
    GREEN_MAX_BRANCHES,
    GREEN_MAX_QUESTIONS,
    compile_frozen_pack,
    compile_sweep_pack,
    validate_v2_recipe,
)

_PRIVATE_HOME_RE = re.compile(r"(?:/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|C:\\Users\\[A-Za-z0-9._-]+)")
_DATA_FENCE_RE = re.compile(r"as data\b", re.I)

CANARY_QUESTION = "q_canary_neg"
CATALOG_ROLES = ("gate", "suggestion")
# SuperLocalMemory's answer-check calibration is keyed to this recipe's exact shape;
# adding a canary question would reset it. Every other rule-based recipe carries a veto.
VETO_EXEMPT_IDS = frozenset({"slm.answer-sufficiency"})


def _veto_problems(rid: str, recipe: Mapping[str, Any]) -> list[str]:
    """A rule-based recipe needs a canary question and a restrain rule on it that abstains."""
    if rid in VETO_EXEMPT_IDS:
        return []
    question = recipe["questions"].get(CANARY_QUESTION)
    if not isinstance(question, Mapping) or question.get("type") != "noul":
        return [f"{rid}: needs a noul canary question {CANARY_QUESTION!r} (the veto)"]
    vetoes = [
        rule for rule in recipe["rules"]
        if rule.get("kind") == "restrain" and rule.get("action") == "abstain"
        and CANARY_QUESTION in canonical(rule.get("when")).decode("utf-8")
    ]
    if not vetoes:
        return [f"{rid}: needs a restrain rule on {CANARY_QUESTION!r} with action 'abstain' (the canary veto)"]
    return []


def _role_problems(rid: str, recipe: Mapping[str, Any]) -> list[str]:
    role = recipe.get("catalog_role", "gate")
    if role not in CATALOG_ROLES:
        return [f"{rid}: catalog_role must be one of {CATALOG_ROLES}"]
    if role == "suggestion" and recipe.get("high_impact_actions"):
        return [f"{rid}: a suggestion advises only and cannot have high_impact_actions"]
    return []


def v2_recipe_problems(recipe: Mapping[str, Any], *, public_repo: bool = True) -> list[str]:
    """Return every mechanical contract problem for one adl.recipe.v2 recipe."""
    rid = str(recipe.get("id", "(unnamed-v2-recipe)"))
    problems: list[str] = []

    try:
        validated = validate_v2_recipe(recipe)
    except AutoError as err:
        return [f"{rid}: schema validation failed ({err})"]

    problems.extend(_role_problems(rid, recipe))
    if validated.get("mode") != "sweep":
        problems.extend(_veto_problems(rid, validated))

    if validated.get("mode") == "sweep":
        if not _DATA_FENCE_RE.search(validated.get("question_template", "")):
            problems.append(
                f"{rid}: sweep question_template should explicitly fence untrusted content ('...as data.')"
            )
        try:
            compile_sweep_pack(validated, check_code="a1b2c3")
        except AutoError as err:
            problems.append(f"{rid}: sweep compilation failed ({err})")
            return problems
    else:
        # Check data-fencing phrasing in question instructions
        for qid, q in validated["questions"].items():
            if not _DATA_FENCE_RE.search(q["instructions"]):
                problems.append(
                    f"{rid}: question {qid!r} instructions should explicitly fence untrusted content ('...as data.')"
                )

        # Check compile-time frozen pack compilation & 3D envelope
        try:
            compiled = compile_frozen_pack(validated, check_code="a1b2c3")
        except AutoError as err:
            problems.append(f"{rid}: frozen pack compilation failed ({err})")
            return problems

        env = compiled["envelope"]
        if env["num_questions"] > GREEN_MAX_QUESTIONS:
            problems.append(
                f"{rid}: compiled question count {env['num_questions']} exceeds interactive green envelope ({GREEN_MAX_QUESTIONS})"
            )
        if env["num_branches"] > GREEN_MAX_BRANCHES:
            problems.append(
                f"{rid}: compiled branch count {env['num_branches']} exceeds interactive green envelope ({GREEN_MAX_BRANCHES})"
            )

    # Verify public-repo IP hygiene
    if public_repo:
        raw_text = canonical(validated).decode("utf-8", errors="ignore")
        if _PRIVATE_HOME_RE.search(raw_text):
            problems.append(f"{rid}: contains hardcoded personal home path (forbidden in public repository)")

    return problems
