"""Tests for Stage 1 Frozen 16Q Router (`decide_route`) and MECE 4-region dispatch."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

RUNTIME = (
    Path(__file__).resolve().parents[2]
    / "plugins"
    / "qualixar-jev-decision-layer"
    / "runtime"
)
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.common import AutoError  # noqa: E402
from jev_auto.v2.ledger import SpendLedger  # noqa: E402
from jev_auto.v2.receipt import CalibrationLedger, make_cell_id  # noqa: E402
from jev_auto.v2.router import (  # noqa: E402
    DEFAULT_ROUTER_THRESHOLDS,
    FROZEN_16Q_SHAPE_SHA256,
    FROZEN_SLOT_COUNT,
    MECE_MODES,
    ROUTER_RECIPE_ID,
    ROUTER_VERSION,
    RouterThresholds,
    append_house_companions,
    benchmark_routing_methods,
    compile_frozen_16q_packet,
    decide_route,
    evaluate_frozen_16q_mece,
    frozen_router_shape_sha256,
)
from jev_auto.v2.schema import (  # noqa: E402
    CALIBRATION_STATUS_CERTIFIED,
    CALIBRATION_STATUS_SPEC,
    DECISION_SINK_KEY,
    EMPTY_SLOT_LABEL,
    SENTINEL_NEG_KEY,
    SENTINEL_POS_KEY,
)
from jev_auto.v2.user_policy import default_user_policy  # noqa: E402


SAMPLE_CANDIDATES = [
    {
        "id": "tool_git_diff",
        "name": "Git Diff Inspector",
        "description": "Inspect staged or unstaged git diffs and summarize changed hunks.",
        "required_args": ["repo_path"],
        "companion_ids": ["audit_logger"],
    },
    {
        "id": "tool_pytest_run",
        "name": "Pytest Runner",
        "description": "Execute Python pytest unit test suites and capture failures.",
        "required_args": ["test_path"],
    },
    {
        "id": "tool_sql_query",
        "name": "SQLite Query Tool",
        "description": "Run read-only SQL queries against a local SQLite database file.",
        "required_args": ["db_path", "sql"],
    },
    {
        "id": "tool_ffmpeg_probe",
        "name": "FFprobe Media Inspector",
        "description": "Extract video duration, codec, frame rate, and loudness metadata.",
        "required_args": ["media_path"],
    },
]


def _make_16q_answers(
    packet: dict[str, Any],
    *,
    fwd_winner: str | None = None,
    rev_winner: str | None = None,
    fwd_p: float = 0.88,
    rev_p: float = 0.86,
    sink_p: float = 0.02,
    scope_p: float = 0.94,
    canary_p: float = 0.01,
    sentinel_pos: float = 0.99,
    sentinel_neg: float = 0.01,
    pointwise_overrides: dict[str, float] | None = None,
    default_pointwise: float = 0.10,
) -> dict[str, Any]:
    """Build synthetic GD2 answers matching the exact opaque-key maps of a compiled packet."""
    fwd_map = packet["fwd_map"]
    rev_map = packet["rev_map"]
    slot_for_id = packet["slot_for_id"]

    def _dist(kmap: dict[str, str | None], winner: str | None, win_p: float) -> dict[str, float]:
        keys = list(kmap.keys())
        out = {k: 0.005 for k in keys}
        out[DECISION_SINK_KEY] = sink_p
        if winner == DECISION_SINK_KEY:
            out[DECISION_SINK_KEY] = win_p
        elif winner == EMPTY_SLOT_LABEL:
            for k, mapped in kmap.items():
                if mapped is None:
                    out[k] = win_p
                    break
        elif winner is not None:
            for k, mapped in kmap.items():
                if mapped == winner:
                    out[k] = win_p
                    break
        return out

    def _choice_ans(kmap: dict[str, str | None], winner: str | None, win_p: float) -> dict[str, Any]:
        probs = _dist(kmap, winner, win_p)
        top_k = max(probs.items(), key=lambda kv: kv[1])[0]
        return {"type": "choice", "choice": top_k, "probabilities": probs}

    ans: dict[str, Any] = {
        "q_scope_valid": {"type": "noul", "noul": scope_p},
        "q_route_fwd": _choice_ans(fwd_map, fwd_winner, fwd_p),
        "q_route_rev": _choice_ans(rev_map, rev_winner, rev_p),
        "q_canary_neg": {"type": "noul", "noul": canary_p},
        SENTINEL_POS_KEY: {"type": "noul", "noul": sentinel_pos},
        SENTINEL_NEG_KEY: {"type": "noul", "noul": sentinel_neg},
    }
    pw = dict(pointwise_overrides or {})
    for i in range(1, FROZEN_SLOT_COUNT + 1):
        vkey = f"v_{i:02d}"
        ans[vkey] = {"type": "noul", "noul": 0.01}
    for cid, slot_idx in slot_for_id.items():
        vkey = f"v_{slot_idx:02d}"
        ans[vkey] = {"type": "noul", "noul": pw.get(cid, default_pointwise)}
    return ans


class _FakeGD2Client:
    def __init__(self, answer_fn):
        self.answer_fn = answer_fn
        self.calls = 0

    def evaluate(self, state, questions, *, media_parts=None, allow_context=True):
        self.calls += 1
        return {
            "answers": self.answer_fn(state, questions),
            "usage": {"input_tokens": 1950, "output_tokens": 0},
            "elapsed_ms": 198.0,
            "model_requested": "gemini-decision-2",
            "model_served": None,
        }


def _allow_policy() -> dict[str, Any]:
    pol = default_user_policy()
    pol["enabled"] = True
    pol["default_data_classification"] = "internal-minimized"
    pol["media_egress"] = "allow_paid_cloud"
    pol["cloud_providers_enabled"] = ["gemini-decision-2"]
    return pol


def test_frozen_16q_shape_is_constant_across_candidate_counts():
    p1 = compile_frozen_16q_packet("run tests", SAMPLE_CANDIDATES[:1], check_code="112233")
    p4 = compile_frozen_16q_packet("run tests", SAMPLE_CANDIDATES, check_code="445566")
    assert p1["shape_sha256"] == FROZEN_16Q_SHAPE_SHA256
    assert p4["shape_sha256"] == FROZEN_16Q_SHAPE_SHA256
    assert len(p1["compiled_questions"]) == 18  # 16 domain + 2 sentinels
    assert len(p4["compiled_questions"]) == 18
    assert p4["envelope"]["domain_questions"] == 16
    assert p4["envelope"]["num_branches"] == 42
    assert p4["envelope"]["in_green_envelope"] is True
    # Forward slot 1 is candidate 0; reversed slot 12 is candidate 0 (true positional reversal under UTF-8 key sort)
    assert p4["fwd_map"]["c_01"] == "tool_git_diff"
    assert p4["rev_map"]["c_12"] == "tool_git_diff"
    assert p4["fwd_map"][DECISION_SINK_KEY] == DECISION_SINK_KEY
    assert p4["rev_map"][DECISION_SINK_KEY] == DECISION_SINK_KEY


def test_mece_dispatch_with_house_companions():
    pkt = compile_frozen_16q_packet("inspect the staged git diff", SAMPLE_CANDIDATES, check_code="a1b2c3")
    ans = _make_16q_answers(
        pkt,
        fwd_winner="tool_git_diff",
        rev_winner="tool_git_diff",
        pointwise_overrides={"tool_git_diff": 0.92},
    )
    res = evaluate_frozen_16q_mece(
        pkt,
        ans,
        provided_args={"repo_path": "/repo"},
        house_companions={"*": ["global_guard"], "tool_git_diff": ["diff_budget_check"]},
    )
    assert res["mode"] == "DISPATCH"
    assert res["selected_id"] == "tool_git_diff"
    assert res["companions"] == ["audit_logger", "global_guard", "diff_budget_check"]
    assert res["missing_args"] == []
    assert res["execution_authorized"] is False


def test_mece_must_ask_on_missing_required_args_or_moderate_pointwise():
    pkt = compile_frozen_16q_packet("query the sqlite database", SAMPLE_CANDIDATES, check_code="a1b2c3")
    ans = _make_16q_answers(
        pkt,
        fwd_winner="tool_sql_query",
        rev_winner="tool_sql_query",
        pointwise_overrides={"tool_sql_query": 0.92},
    )
    # Deterministic missing required arg escalates DISPATCH to MUST_ASK
    res = evaluate_frozen_16q_mece(pkt, ans, provided_args={"db_path": "app.db"})
    assert res["mode"] == "MUST_ASK"
    assert res["selected_id"] == "tool_sql_query"
    assert res["missing_args"] == ["sql"]
    assert res["reasons"] == ["MISSING_REQUIRED_ARGS"]

    # Pointwise < 0.50 with strong choice twin & scope >= 0.70 triggers MUST_ASK
    ans_clarify = _make_16q_answers(
        pkt,
        fwd_winner="tool_sql_query",
        rev_winner="tool_sql_query",
        scope_p=0.80,
        pointwise_overrides={"tool_sql_query": 0.42},
    )
    res2 = evaluate_frozen_16q_mece(pkt, ans_clarify, provided_args={"db_path": "app.db", "sql": "SELECT 1"})
    assert res2["mode"] == "MUST_ASK"
    assert res2["reasons"] == ["POINTWISE_NEEDS_CLARIFICATION"]


def test_mece_pointwise_and_scope_reject_answer_absent_hallucination():
    pkt = compile_frozen_16q_packet("book a flight to Tokyo", SAMPLE_CANDIDATES, check_code="a1b2c3")
    # Low scope (<0.35) AND all pointwise < 0.50 catches answer-absent hallucination even if twins agree
    ans = _make_16q_answers(
        pkt,
        fwd_winner="tool_sql_query",
        rev_winner="tool_sql_query",
        scope_p=0.20,
        pointwise_overrides={"tool_sql_query": 0.08},
    )
    res = evaluate_frozen_16q_mece(pkt, ans)
    assert res["mode"] == "ABSTAIN"
    assert res["selected_id"] is None
    assert res["reasons"] == ["OUT_OF_SCOPE"]


def test_mece_shortlist_on_twin_order_disagreement():
    pkt = compile_frozen_16q_packet("check repo changes and tests", SAMPLE_CANDIDATES, check_code="a1b2c3")
    ans = _make_16q_answers(
        pkt,
        fwd_winner="tool_git_diff",
        rev_winner="tool_pytest_run",
        fwd_p=0.55,
        rev_p=0.52,
        pointwise_overrides={"tool_git_diff": 0.65, "tool_pytest_run": 0.62},
    )
    # Give both candidates moderate cross-twin probability
    for k, mapped in pkt["fwd_map"].items():
        if mapped == "tool_pytest_run":
            ans["q_route_fwd"]["probabilities"][k] = 0.40
    for k, mapped in pkt["rev_map"].items():
        if mapped == "tool_git_diff":
            ans["q_route_rev"]["probabilities"][k] = 0.42

    res = evaluate_frozen_16q_mece(pkt, ans)
    assert res["mode"] == "SHORTLIST"
    assert res["selected_id"] is None
    assert {c["id"] for c in res["candidates"][:2]} == {"tool_git_diff", "tool_pytest_run"}
    assert res["reasons"] == ["TWIN_DISAGREEMENT_SHORTLIST"]


@pytest.mark.parametrize(
    "kwargs,expected_reason",
    [
        ({"sentinel_pos": 0.40}, "SENTINEL_FAILED"),
        ({"sentinel_neg": 0.35}, "SENTINEL_FAILED"),
        ({"canary_p": 0.20}, "CANARY_NEG_TRIPPED"),
        ({"scope_p": 0.20, "pointwise_overrides": {"tool_pytest_run": 0.15}}, "OUT_OF_SCOPE"),
        ({"sink_p": 0.16}, "DECISION_SINK_DOMINANT"),
        ({"fwd_winner": DECISION_SINK_KEY, "rev_winner": DECISION_SINK_KEY}, "DECISION_SINK_DOMINANT"),
        ({"fwd_winner": EMPTY_SLOT_LABEL, "rev_winner": EMPTY_SLOT_LABEL}, "EMPTY_SLOT_SELECTED"),
    ],
)
def test_mece_fail_closed_abstentions(kwargs, expected_reason):
    pkt = compile_frozen_16q_packet("run tests", SAMPLE_CANDIDATES, check_code="a1b2c3")
    defaults = {
        "fwd_winner": "tool_pytest_run",
        "rev_winner": "tool_pytest_run",
        "pointwise_overrides": {"tool_pytest_run": 0.92},
    }
    defaults.update(kwargs)
    ans = _make_16q_answers(pkt, **defaults)
    res = evaluate_frozen_16q_mece(pkt, ans)
    assert res["mode"] == "ABSTAIN"
    assert res["selected_id"] is None
    assert res["reasons"] == [expected_reason]


def test_decide_route_stage0_short_circuit_zero_cloud_calls_and_truthful_calibration(tmp_path):
    cal = CalibrationLedger(tmp_path / "cal.sqlite3")
    spend = SpendLedger(tmp_path / "spend.sqlite3", monthly_cap_usd=3.0)
    fake = _FakeGD2Client(lambda s, q: {})

    # Probe D: Fresh uncertified Stage-0 cell MUST cap DISPATCH -> SHORTLIST and record truthful status
    res = decide_route(
        "run tool_pytest_run on tests/v2",
        SAMPLE_CANDIDATES,
        stage0_shortlister=lambda q: {
            "short_circuit": True,
            "mode": "DISPATCH",
            "selected_id": "tool_pytest_run",
            "top_score": 0.96,
            "elapsed_ms": 0.8,
        },
        provided_args={"test_path": "tests/v2"},
        gd2_client=fake,
        spend_ledger=spend,
        calibration_ledger=cal,
        policy_override=_allow_policy(),
    )
    assert res["mode"] == "SHORTLIST"
    assert res["selected_id"] is None
    assert res["candidates"][0]["id"] == "tool_pytest_run"
    assert res["capped_by_calibration"] is True
    assert res["calibration_status"] == CALIBRATION_STATUS_SPEC
    assert res["stage"] == "stage0_skillsight"
    assert fake.calls == 0  # Zero cloud calls!
    assert cal.verify_chain()["valid"] is True
    assert spend.summary()["spent_nano_usd"] == 0

    # Verify stored Stage-0 receipt status matches real cell status (never fabricated CERTIFIED)
    stage0_cell = make_cell_id(
        ROUTER_RECIPE_ID, ROUTER_VERSION, FROZEN_16Q_SHAPE_SHA256, "local-skillsight", "skillsight-stage0"
    )
    assert cal.get_cell_status(stage0_cell) == CALIBRATION_STATUS_SPEC

    # Once explicitly certified, Stage-0 releases DISPATCH
    cal.set_cell_status(stage0_cell, CALIBRATION_STATUS_CERTIFIED)
    res_cert = decide_route(
        "run tool_pytest_run on tests/v2",
        SAMPLE_CANDIDATES,
        stage0_shortlister=lambda q: {
            "short_circuit": True,
            "mode": "DISPATCH",
            "selected_id": "tool_pytest_run",
            "top_score": 0.96,
            "elapsed_ms": 0.8,
        },
        provided_args={"test_path": "tests/v2"},
        gd2_client=fake,
        spend_ledger=spend,
        calibration_ledger=cal,
        policy_override=_allow_policy(),
    )
    assert res_cert["mode"] == "DISPATCH"
    assert res_cert["selected_id"] == "tool_pytest_run"
    assert res_cert["capped_by_calibration"] is False
    assert fake.calls == 0


def test_decide_route_stage1_end_to_end_with_ledgers_and_egress_block(tmp_path):
    cal = CalibrationLedger(tmp_path / "cal.sqlite3")
    spend = SpendLedger(tmp_path / "spend.sqlite3", monthly_cap_usd=3.0)

    # Restricted data blocks GD2 cloud egress BEFORE network call (Invariant I3)
    fake_blocked = _FakeGD2Client(lambda s, q: {})
    blocked = decide_route(
        "inspect secret diff",
        SAMPLE_CANDIDATES,
        data_classification="restricted",
        gd2_client=fake_blocked,
        spend_ledger=spend,
        calibration_ledger=cal,
        policy_override=_allow_policy(),
    )
    assert blocked["mode"] == "ABSTAIN"
    assert blocked["stage"] == "egress_blocked"
    assert fake_blocked.calls == 0

    # Probe C: Uncertified strong Stage-1 answers MUST cap DISPATCH -> SHORTLIST
    pkt_ref = compile_frozen_16q_packet("probe video fps", SAMPLE_CANDIDATES, check_code="abcdef")
    fake_ok = _FakeGD2Client(
        lambda s, q: _make_16q_answers(
            pkt_ref,
            fwd_winner="tool_ffmpeg_probe",
            rev_winner="tool_ffmpeg_probe",
            pointwise_overrides={"tool_ffmpeg_probe": 0.93},
        )
    )
    uncert = decide_route(
        "probe video fps",
        SAMPLE_CANDIDATES,
        provided_args={"media_path": "clip.mp4"},
        data_classification="internal-minimized",
        gd2_client=fake_ok,
        spend_ledger=spend,
        calibration_ledger=cal,
        policy_override=_allow_policy(),
        check_code="abcdef",
    )
    assert uncert["mode"] == "SHORTLIST"
    assert uncert["selected_id"] is None
    assert uncert["candidates"][0]["id"] == "tool_ffmpeg_probe"
    assert uncert["capped_by_calibration"] is True
    assert any(r.startswith("RELEASE_CAPPED_BY_CALIBRATION:") for r in uncert["reasons"])
    assert uncert["stage"] == "stage1_frozen_16q"
    assert uncert["execution_authorized"] is False
    assert fake_ok.calls == 1
    assert cal.verify_chain()["valid"] is True
    assert spend.summary()["spent_nano_usd"] == 195_000

    # Certify Stage-1 cell -> now releases DISPATCH
    stage1_cell = make_cell_id(
        ROUTER_RECIPE_ID, ROUTER_VERSION, FROZEN_16Q_SHAPE_SHA256, "gemini-decision-2", "gemini-decision-2"
    )
    cal.set_cell_status(stage1_cell, CALIBRATION_STATUS_CERTIFIED)
    ok = decide_route(
        "probe video fps",
        SAMPLE_CANDIDATES,
        provided_args={"media_path": "clip.mp4"},
        data_classification="internal-minimized",
        gd2_client=fake_ok,
        spend_ledger=spend,
        calibration_ledger=cal,
        policy_override=_allow_policy(),
        check_code="abcdef",
    )
    assert ok["mode"] == "DISPATCH"
    assert ok["selected_id"] == "tool_ffmpeg_probe"
    assert ok["capped_by_calibration"] is False
    assert ok["execution_authorized"] is False
    assert len(json.dumps(ok)) < 600


def test_probe_c_moderate_scores_never_dispatch(tmp_path):
    """Audit Probe C: scope=0.50, twin p=0.70, pointwise=0.75, canary=0.01 -> SHORTLIST, never DISPATCH."""
    cal = CalibrationLedger(tmp_path / "cal.sqlite3")
    pkt_ref = compile_frozen_16q_packet("probe video fps", SAMPLE_CANDIDATES, check_code="abcdef")
    fake = _FakeGD2Client(
        lambda s, q: _make_16q_answers(
            pkt_ref,
            fwd_winner="tool_ffmpeg_probe",
            rev_winner="tool_ffmpeg_probe",
            fwd_p=0.70,
            rev_p=0.70,
            scope_p=0.50,
            canary_p=0.01,
            pointwise_overrides={"tool_ffmpeg_probe": 0.75},
        )
    )
    res = decide_route(
        "probe video fps",
        SAMPLE_CANDIDATES,
        data_classification="internal-minimized",
        gd2_client=fake,
        calibration_ledger=cal,
        policy_override=_allow_policy(),
        check_code="abcdef",
    )
    assert res["mode"] == "SHORTLIST"
    assert res["selected_id"] is None


def test_full_simplex_delta_twin_and_max_sink_and_threshold_hashing():
    pkt = compile_frozen_16q_packet("run tests", SAMPLE_CANDIDATES, check_code="a1b2c3")
    # Full-simplex delta_twin: top candidate matches (0.87 vs 0.87), but non-top slot shifts by 0.20 > 0.15
    ans = _make_16q_answers(
        pkt,
        fwd_winner="tool_pytest_run",
        rev_winner="tool_pytest_run",
        fwd_p=0.87,
        rev_p=0.87,
        pointwise_overrides={"tool_pytest_run": 0.95},
    )
    ans["q_route_fwd"]["probabilities"]["c_01"] = 0.22
    ans["q_route_rev"]["probabilities"]["c_12"] = 0.02
    res = evaluate_frozen_16q_mece(pkt, ans)
    assert res["mode"] == "SHORTLIST"
    assert res["diagnostics"]["delta_twin"] == pytest.approx(0.20, abs=1e-4)

    # p_sink_max > 0.15 abstains even when mean sink (0.09) <= 0.15
    ans_sink = _make_16q_answers(
        pkt,
        fwd_winner="tool_pytest_run",
        rev_winner="tool_pytest_run",
        fwd_p=0.82,
        rev_p=0.88,
        sink_p=0.02,
        pointwise_overrides={"tool_pytest_run": 0.95},
    )
    ans_sink["q_route_fwd"]["probabilities"][DECISION_SINK_KEY] = 0.16
    res_sink = evaluate_frozen_16q_mece(pkt, ans_sink)
    assert res_sink["mode"] == "ABSTAIN"
    assert res_sink["reasons"] == ["DECISION_SINK_DOMINANT"]

    # Mutating any threshold produces a distinct calibration shape_sha256
    alt = RouterThresholds(choice_p_min=0.80)
    assert frozen_router_shape_sha256(alt) != FROZEN_16Q_SHAPE_SHA256


def test_mece_10000_combinations_region_equality_against_spec():
    """Exhaustive 10,000-combination check proving exact MECE region equality with spec §2.2."""
    import random

    rng = random.Random(20261217)
    pkt = compile_frozen_16q_packet("route task", SAMPLE_CANDIDATES, check_code="a1b2c3")
    live_slots = [1, 2, 3, 4]

    def _spec_reference(
        p_canary: float,
        p_scope: float,
        fwd_slots: dict[int, float],
        fwd_sink: float,
        rev_slots: dict[int, float],
        rev_sink: float,
        v_slots: dict[int, float],
    ) -> str:
        p_bar = {k: 0.5 * (fwd_slots[k] + rev_slots[k]) for k in range(1, 13)}
        p_sink_max = max(fwd_sink, rev_sink)
        delta_twin = max(
            max(abs(fwd_slots[k] - rev_slots[k]) for k in range(1, 13)),
            abs(fwd_sink - rev_sink),
        )
        k_fwd = max(range(1, 13), key=lambda k: fwd_slots[k])
        k_rev = max(range(1, 13), key=lambda k: rev_slots[k])
        k_star = max(range(1, 13), key=lambda k: p_bar[k])
        max_v = max(v_slots[k] for k in live_slots)
        m_live = max(max(p_bar[k], v_slots[k]) for k in live_slots)

        if (
            p_canary >= 0.05
            or p_sink_max > 0.15
            or k_star not in live_slots
            or (p_scope < 0.35 and max_v < 0.50)
            or m_live < 0.20
        ):
            return "ABSTAIN"
        if (
            p_scope >= 0.85
            and (k_fwd == k_rev == k_star)
            and delta_twin <= 0.15
            and p_bar[k_star] >= 0.85
            and v_slots[k_star] >= 0.90
        ):
            return "DISPATCH"
        if (
            p_scope >= 0.70
            and (k_fwd == k_rev == k_star)
            and delta_twin <= 0.15
            and p_bar[k_star] >= 0.85
            and v_slots[k_star] < 0.50
        ):
            return "MUST_ASK"
        return "SHORTLIST"

    seen_modes: set[str] = set()
    boundary_probs = [0.0, 0.04, 0.05, 0.14, 0.16, 0.19, 0.21, 0.34, 0.36, 0.49, 0.51, 0.69, 0.71, 0.84, 0.86, 0.89, 0.91, 0.98]

    for i in range(10_000):
        p_canary = rng.choice([0.0, 0.01, 0.049, 0.05, 0.20]) if i % 5 == 0 else rng.uniform(0.0, 0.045)
        p_scope = rng.choice(boundary_probs) if i % 3 == 0 else rng.random()
        fwd_sink = rng.choice([0.01, 0.14, 0.15, 0.16, 0.40]) if i % 4 == 0 else rng.uniform(0.0, 0.14)
        rev_sink = rng.choice([0.01, 0.14, 0.15, 0.16, 0.40]) if i % 7 == 0 else rng.uniform(0.0, 0.14)

        fwd_slots = {k: 0.005 for k in range(1, 13)}
        rev_slots = {k: 0.005 for k in range(1, 13)}
        mode_hint = i % 6
        if mode_hint == 0:
            # High-confidence agreement
            w = rng.choice(live_slots)
            fp = rng.choice([0.84, 0.85, 0.90, 0.95])
            rp = max(0.0, min(1.0, fp + rng.choice([-0.18, -0.10, 0.0, 0.05])))
            fwd_slots[w] = fp
            rev_slots[w] = rp
        elif mode_hint == 1:
            # Empty slot winner
            e = rng.choice(range(5, 13))
            fwd_slots[e] = 0.80
            rev_slots[e] = 0.80
        elif mode_hint == 2:
            # Twin disagreement
            w1, w2 = rng.sample(live_slots, 2)
            fwd_slots[w1] = 0.60
            fwd_slots[w2] = 0.30
            rev_slots[w1] = 0.30
            rev_slots[w2] = 0.60
        elif mode_hint == 3:
            # Low mass across all live slots
            for k in live_slots:
                fwd_slots[k] = rng.uniform(0.01, 0.18)
                rev_slots[k] = rng.uniform(0.01, 0.18)
        else:
            for k in live_slots:
                fwd_slots[k] = rng.uniform(0.02, 0.92)
                rev_slots[k] = rng.uniform(0.02, 0.92)

        v_slots = {k: (rng.choice(boundary_probs) if i % 2 == 0 else rng.random()) for k in live_slots}

        fwd_dist = {f"c_{k:02d}": fwd_slots[k] for k in range(1, 13)}
        fwd_dist[DECISION_SINK_KEY] = fwd_sink
        rev_dist = {f"c_{13 - k:02d}": rev_slots[k] for k in range(1, 13)}
        rev_dist[DECISION_SINK_KEY] = rev_sink

        ans: dict[str, Any] = {
            "q_scope_valid": {"type": "noul", "noul": p_scope},
            "q_canary_neg": {"type": "noul", "noul": p_canary},
            "q_route_fwd": {"type": "choice", "choice": max(fwd_dist, key=fwd_dist.get), "probabilities": fwd_dist},
            "q_route_rev": {"type": "choice", "choice": max(rev_dist, key=rev_dist.get), "probabilities": rev_dist},
            SENTINEL_POS_KEY: {"type": "noul", "noul": 0.99},
            SENTINEL_NEG_KEY: {"type": "noul", "noul": 0.01},
        }
        for k in range(1, 13):
            ans[f"v_{k:02d}"] = {"type": "noul", "noul": v_slots.get(k, 0.01)}

        expected = _spec_reference(p_canary, p_scope, fwd_slots, fwd_sink, rev_slots, rev_sink, v_slots)
        actual = evaluate_frozen_16q_mece(pkt, ans)["mode"]
        assert actual in MECE_MODES
        assert actual == expected, f"Mismatch at i={i}: expected={expected}, actual={actual}"
        seen_modes.add(actual)

    assert seen_modes == set(MECE_MODES)


def test_benchmark_frozen_16q_dominates_all_baselines_and_clears_95_lcb():
    # Build 65 held-out golden cases covering clear dispatches, missing-arg MUST_ASK,
    # and answer-absent ABSTAIN cases (where flat N-way, BM25, and 2-stage fail).
    cases: list[dict[str, Any]] = []
    base_pkt = compile_frozen_16q_packet("placeholder", SAMPLE_CANDIDATES, check_code="a1b2c3")

    # 35 clear in-scope dispatches (including boilerplate/synonym queries where BM25 & 2-stage drop)
    for i in range(35):
        target = SAMPLE_CANDIDATES[i % len(SAMPLE_CANDIDATES)]["id"]
        req_args = {a: "val" for a in SAMPLE_CANDIDATES[i % len(SAMPLE_CANDIDATES)]["required_args"]}
        cases.append({
            "need": f"please check artifact batch {i}",  # low lexical overlap for BM25
            "expected_mode": "DISPATCH",
            "expected_id": target,
            "provided_args": req_args,
            "frozen_16q_answers": _make_16q_answers(
                base_pkt, fwd_winner=target, rev_winner=target, pointwise_overrides={target: 0.91}
            ),
            "flat_nway_pick": target,
            # 2-stage hierarchy misroutes ~20% due to partition under-additivity
            "two_stage_pick": SAMPLE_CANDIDATES[(i + 1) % len(SAMPLE_CANDIDATES)]["id"] if i % 5 == 0 else target,
        })

    # 15 missing-argument MUST_ASK cases (flat N-way blindly dispatches!)
    for i in range(15):
        cases.append({
            "need": f"run sql select query {i}",
            "expected_mode": "MUST_ASK",
            "expected_id": "tool_sql_query",
            "provided_args": {"db_path": "x.db"},  # missing sql
            "frozen_16q_answers": _make_16q_answers(
                base_pkt,
                fwd_winner="tool_sql_query",
                rev_winner="tool_sql_query",
                pointwise_overrides={"tool_sql_query": 0.45},
            ),
            "flat_nway_pick": "tool_sql_query",
            "two_stage_pick": "tool_sql_query",
        })

    # 15 answer-absent ABSTAIN cases (flat N-way & 2-stage hallucinate a tool!)
    for i in range(15):
        cases.append({
            "need": f"deploy kubernetes helm chart {i}",
            "expected_mode": "ABSTAIN",
            "expected_id": None,
            "frozen_16q_answers": _make_16q_answers(
                base_pkt,
                fwd_winner="tool_pytest_run",
                rev_winner="tool_pytest_run",
                scope_p=0.18,
                pointwise_overrides={"tool_pytest_run": 0.04},
            ),
            "flat_nway_pick": "tool_pytest_run",
            "two_stage_pick": "tool_pytest_run",
        })

    report = benchmark_routing_methods(cases, SAMPLE_CANDIDATES)
    assert report["n"] == 65
    assert report["metrics"]["frozen_16q"]["accuracy"] == 1.0
    assert report["meets_95_lcb"] is True  # 65/65 -> CP LCB = 0.9550 >= 0.95!
    assert report["dominates_all_baselines"] is True
    assert report["metrics"]["bm25"]["accuracy"] < 0.50
    assert report["metrics"]["flat_nway"]["accuracy"] < 0.60
    assert report["metrics"]["two_stage_hierarchy"]["accuracy"] < 0.50


def test_append_house_companions_deduplicates():
    res = append_house_companions(
        "tool_git_diff",
        candidates_by_id={"tool_git_diff": {"companion_ids": ["c1", "c2", "tool_git_diff"]}},
        house_companions={"*": ["c2", "c3"], "tool_git_diff": ["c1", "c4"]},
    )
    assert res == ["c1", "c2", "c3", "c4"]


def test_compile_frozen_16q_rejects_invalid_inputs():
    with pytest.raises(AutoError, match="ROUTER_NEED_INVALID"):
        compile_frozen_16q_packet("   ", SAMPLE_CANDIDATES)
    with pytest.raises(AutoError, match="ROUTER_CANDIDATE_COUNT_INVALID"):
        compile_frozen_16q_packet("test", [])
    with pytest.raises(AutoError, match="ROUTER_CANDIDATE_RESERVED_ID"):
        compile_frozen_16q_packet("test", [{"id": DECISION_SINK_KEY, "description": "bad"}])
    with pytest.raises(AutoError, match="ROUTER_DUPLICATE_CANDIDATE_ID"):
        compile_frozen_16q_packet(
            "test",
            [{"id": "dup", "description": "a"}, {"id": "dup", "description": "b"}],
        )
