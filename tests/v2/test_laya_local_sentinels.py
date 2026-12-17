"""Regression tests for v2.0.3 local Laya semantic sentinels & cloud hex preservation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

RUNTIME = Path(__file__).resolve().parents[2] / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.common import AutoError  # noqa: E402
from jev_auto.v2.compose import compose_decision  # noqa: E402
from jev_auto.v2.providers_v2 import LAYA_PROVIDER  # noqa: E402
from jev_auto.v2.runner import run_v2_recipe  # noqa: E402
from jev_auto.v2.schema import (  # noqa: E402
    LOCAL_SEMANTIC_SENTINEL_POOL,
    LOCAL_SENTINEL_NEG_MAX,
    LOCAL_SENTINEL_POS_MIN,
    SENTINEL_MODE_HEX,
    SENTINEL_MODE_LOCAL_SEMANTIC,
    SENTINEL_NEG_KEY,
    SENTINEL_POS_KEY,
    compile_frozen_pack,
)
from jev_auto.v2.user_policy import default_user_policy  # noqa: E402


def _sample_recipe() -> dict[str, Any]:
    return {
        "schema_version": "adl.recipe.v2",
        "id": "custom.laya-sentinel-test",
        "version": "2.0.0",
        "title": "Laya local sentinel test recipe",
        "pack": "custom",
        "allowed_actions": ["proceed", "verify", "abstain"],
        "high_impact_actions": [],
        "questions": {
            "q_ok": {"type": "noul", "instructions": "Do the unit tests pass?"},
        },
        "rules": [
            {
                "id": "r_proceed",
                "kind": "release",
                "action": "proceed",
                "when": {"op": "noul_ge", "question": "q_ok", "threshold": 0.70},
            }
        ],
    }


def test_cloud_hex_sentinel_mode_is_unchanged_and_keeps_strict_090_010() -> None:
    recipe = _sample_recipe()
    compiled = compile_frozen_pack(recipe, state="tests pass", check_code="a1b2c3")
    assert compiled["sentinel_mode"] == SENTINEL_MODE_HEX
    assert compiled["sentinel_thresholds"] == {"pos_min": 0.90, "neg_max": 0.10}
    assert "CHECK CODE: a1b2c3" in compiled["compiled_state"]
    assert "CHECK CODE: a1b2c3" in compiled["compiled_questions"][SENTINEL_POS_KEY]["instructions"]

    # Cloud must still FAIL at 0.85 / 0.12 (no weakening of cloud calibration math)
    verdict = compose_decision(
        compiled,
        {
            "q_ok": {"type": "noul", "noul": 0.95},
            SENTINEL_POS_KEY: {"type": "noul", "noul": 0.85},
            SENTINEL_NEG_KEY: {"type": "noul", "noul": 0.12},
        },
    )
    assert verdict["status"] == "ABSTAIN_SENTINEL_FAILED"
    assert verdict["action"] == "abstain"


def test_local_semantic_sentinel_mode_isolates_shape_and_formats_dict_state() -> None:
    recipe = _sample_recipe()
    cloud_pack = compile_frozen_pack(recipe, state={"ok": True}, check_code="000001")
    local_pack = compile_frozen_pack(
        recipe,
        state={"ok": True},
        check_code="000001",
        sentinel_mode=SENTINEL_MODE_LOCAL_SEMANTIC,
    )
    assert local_pack["sentinel_mode"] == SENTINEL_MODE_LOCAL_SEMANTIC
    assert local_pack["sentinel_thresholds"] == {
        "pos_min": LOCAL_SENTINEL_POS_MIN,
        "neg_max": LOCAL_SENTINEL_NEG_MAX,
    }
    assert local_pack["shape_sha256"] != cloud_pack["shape_sha256"]
    expected_note = LOCAL_SEMANTIC_SENTINEL_POOL[1 % len(LOCAL_SEMANTIC_SENTINEL_POOL)][0]
    assert isinstance(local_pack["compiled_state"], str)
    assert local_pack["compiled_state"].endswith(f"\n{expected_note}")
    assert "CHECK CODE:" not in local_pack["compiled_state"]

    # Local sentinel passes at temperature-equivalent 0.84 / 0.08
    verdict_ok = compose_decision(
        local_pack,
        {
            "q_ok": {"type": "noul", "noul": 0.95},
            SENTINEL_POS_KEY: {"type": "noul", "noul": 0.84},
            SENTINEL_NEG_KEY: {"type": "noul", "noul": 0.08},
        },
        calibration_status="CERTIFIED",
    )
    assert verdict_ok["status"] == "DECIDED"
    assert verdict_ok["action"] == "proceed"

    # Local sentinel still fails closed on truncation/collapse (0.75 / 0.05 or 0.90 / 0.20)
    verdict_low_pos = compose_decision(
        local_pack,
        {
            "q_ok": {"type": "noul", "noul": 0.95},
            SENTINEL_POS_KEY: {"type": "noul", "noul": 0.75},
            SENTINEL_NEG_KEY: {"type": "noul", "noul": 0.05},
        },
        calibration_status="CERTIFIED",
    )
    assert verdict_low_pos["status"] == "ABSTAIN_SENTINEL_FAILED"

    verdict_high_neg = compose_decision(
        local_pack,
        {
            "q_ok": {"type": "noul", "noul": 0.95},
            SENTINEL_POS_KEY: {"type": "noul", "noul": 0.92},
            SENTINEL_NEG_KEY: {"type": "noul", "noul": 0.20},
        },
        calibration_status="CERTIFIED",
    )
    assert verdict_high_neg["status"] == "ABSTAIN_SENTINEL_FAILED"


def test_invalid_sentinel_mode_is_rejected() -> None:
    with pytest.raises(AutoError, match="V2_SENTINEL_MODE_INVALID"):
        compile_frozen_pack(_sample_recipe(), state="hi", sentinel_mode="bogus")


def test_runner_selects_local_semantic_sentinels_for_laya_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class _FakeLayaAdapter:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def evaluate(self, state: Any, questions: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
            seen["state"] = state
            seen["questions"] = questions
            return {
                "provider": LAYA_PROVIDER,
                "model_requested": LAYA_PROVIDER,
                "model_served": "aac6fef/laya-mlx",
                "answers": {
                    "q_ok": {"type": "noul", "noul": 0.93, "confidence": 0.86},
                    SENTINEL_POS_KEY: {"type": "noul", "noul": 0.88, "confidence": 0.76},
                    SENTINEL_NEG_KEY: {"type": "noul", "noul": 0.04, "confidence": 0.92},
                },
                "usage": {"input_tokens": 90, "output_tokens": 0},
                "elapsed_ms": 12,
            }

    import jev_auto.v2.runner as runner_mod

    monkeypatch.setattr(runner_mod, "LayaV2Adapter", _FakeLayaAdapter)
    pol = default_user_policy()
    pol["enabled"] = True
    pol["cloud_providers_enabled"] = [LAYA_PROVIDER]

    res = run_v2_recipe(
        _sample_recipe(),
        state={"summary": "all green"},
        data_classification="restricted",
        provider=LAYA_PROVIDER,
        policy_override=pol,
        check_code="000002",
    )
    assert res["status"] == "CAPPED_UNCERTIFIED"
    assert res["raw_action"] == "proceed"
    assert res["provider"] == LAYA_PROVIDER
    assert "CHECK CODE:" not in seen["state"]
    assert "scheduled check" in seen["questions"][SENTINEL_POS_KEY]["instructions"]
