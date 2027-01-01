"""The 21 suggestions: advise only, abstain on a raised canary, fall back to verify when unsure."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_recipes_2_0_2 import NONE_OF_THESE, _answers  # noqa: E402
from jev_auto.v2.compose import compose_decision  # noqa: E402
from jev_auto.v2.schema import compile_frozen_pack  # noqa: E402

SUGGESTIONS = sorted(
    p for p in (ROOT / "recipes_v2").rglob("*.json")
    if json.loads(p.read_text()).get("catalog_role") == "suggestion"
)


def _unsure(recipe: dict) -> dict:
    q = recipe["questions"]["q_decision"]
    if q["type"] == "noul":
        return {"q_decision": 0.5}
    if q["type"] == "choice":
        return {"q_decision": NONE_OF_THESE}
    levels = len(q["criteria"])
    return {"q_decision": {str(i): (0.5 if i in (0, levels - 1) else 0.0) for i in range(levels)}}


def _decide(path: Path, spec: dict, canary: float) -> dict:
    compiled = compile_frozen_pack(json.loads(path.read_text()), check_code="a1b2c3")
    return compose_decision(compiled, _answers(compiled, spec, canary), calibration_status="CERTIFIED")


def test_there_are_twenty_three_suggestions() -> None:
    assert len(SUGGESTIONS) == 23


@pytest.mark.parametrize("path", SUGGESTIONS, ids=lambda p: p.stem)
def test_a_suggestion_has_no_high_impact_action(path: Path) -> None:
    assert json.loads(path.read_text())["high_impact_actions"] == []


@pytest.mark.parametrize("path", SUGGESTIONS, ids=lambda p: p.stem)
def test_a_raised_canary_abstains(path: Path) -> None:
    assert _decide(path, _unsure(json.loads(path.read_text())), canary=0.9)["action"] == "abstain"


@pytest.mark.parametrize("path", SUGGESTIONS, ids=lambda p: p.stem)
def test_unsure_answers_fall_back_to_verify(path: Path) -> None:
    assert _decide(path, _unsure(json.loads(path.read_text())), canary=0.01)["action"] == "verify"
