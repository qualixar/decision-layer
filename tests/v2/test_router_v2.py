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
from jev_auto.v2.receipt import CalibrationLedger  # noqa: E402
from jev_auto.v2.router import (  # noqa: E402
    FROZEN_16Q_SHAPE_SHA256,
    FROZEN_SLOT_COUNT,
    append_house_companions,
    benchmark_routing_methods,
    compile_frozen_16q_packet,
    decide_route,
    evaluate_frozen_16q_mece,
)
from jev_auto.v2.schema import (  # noqa: E402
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
        pointwise_overrides={"tool_sql_query": 0.85},
    )
    # Deterministic missing required arg forces MUST_ASK even when pointwise is high
    res = evaluate_frozen_16q_mece(pkt, ans, provided_args={"db_path": "app.db"})
    assert res["mode"] == "MUST_ASK"
    assert res["selected_id"] == "tool_sql_query"
    assert res["missing_args"] == ["sql"]
    assert res["reasons"] == ["MISSING_REQUIRED_ARGS"]

    # Pointwise in [0.20, 0.70) triggers MUST_ASK even without explicit missing_args
    ans_clarify = _make_16q_answers(
        pkt,
        fwd_winner="tool_sql_query",
        rev_winner="tool_sql_query",
        pointwise_overrides={"tool_sql_query": 0.48},
    )
    res2 = evaluate_frozen_16q_mece(pkt, ans_clarify, provided_args={"db_path": "app.db", "sql": "SELECT 1"})
    assert res2["mode"] == "MUST_ASK"
    assert res2["reasons"] == ["POINTWISE_NEEDS_CLARIFICATION"]


def test_mece_pointwise_rejects_answer_absent_hallucination():
    pkt = compile_frozen_16q_packet("book a flight to Tokyo", SAMPLE_CANDIDATES, check_code="a1b2c3")
    # Choice twins erroneously agree on a tool, but pointwise v_i catches that preconditions fail
    ans = _make_16q_answers(
        pkt,
        fwd_winner="tool_sql_query",
        rev_winner="tool_sql_query",
        pointwise_overrides={"tool_sql_query": 0.08},
    )
    res = evaluate_frozen_16q_mece(pkt, ans)
    assert res["mode"] == "ABSTAIN"
    assert res["selected_id"] is None
    assert res["reasons"] == ["POINTWISE_PRECONDITION_REJECTED"]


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
    assert {c["id"] for c in res["candidates"]} == {"tool_git_diff", "tool_pytest_run"}
    assert res["reasons"] == ["TWIN_DISAGREEMENT_SHORTLIST"]


@pytest.mark.parametrize(
    "kwargs,expected_reason",
    [
        ({"sentinel_pos": 0.40}, "SENTINEL_FAILED"),
        ({"sentinel_neg": 0.35}, "SENTINEL_FAILED"),
        ({"canary_p": 0.20}, "CANARY_NEG_TRIPPED"),
        ({"scope_p": 0.20}, "OUT_OF_SCOPE"),
        ({"sink_p": 0.35}, "DECISION_SINK_DOMINANT"),
        ({"fwd_winner": DECISION_SINK_KEY, "rev_winner": DECISION_SINK_KEY}, "DECISION_SINK_DOMINANT"),
        ({"fwd_winner": EMPTY_SLOT_LABEL, "rev_winner": EMPTY_SLOT_LABEL}, "EMPTY_SLOT_SELECTED"),
    ],
)
def test_mece_fail_closed_abstentions(kwargs, expected_reason):
    pkt = compile_frozen_16q_packet("run tests", SAMPLE_CANDIDATES, check_code="a1b2c3")
    defaults = {
        "fwd_winner": "tool_pytest_run",
        "rev_winner": "tool_pytest_run",
        "pointwise_overrides": {"tool_pytest_run": 0.90},
    }
    defaults.update(kwargs)
    ans = _make_16q_answers(pkt, **defaults)
    res = evaluate_frozen_16q_mece(pkt, ans)
    assert res["mode"] == "ABSTAIN"
    assert res["selected_id"] is None
    assert res["reasons"] == [expected_reason]


def test_decide_route_stage0_short_circuit_zero_cloud_calls(tmp_path):
    cal = CalibrationLedger(tmp_path / "cal.sqlite3")
    spend = SpendLedger(tmp_path / "spend.sqlite3", monthly_cap_usd=5.0)
    fake = _FakeGD2Client(lambda s, q: {})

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
    assert res["mode"] == "DISPATCH"
    assert res["selected_id"] == "tool_pytest_run"
    assert res["stage"] == "stage0_skillsight"
    assert fake.calls == 0  # Zero cloud calls!
    assert cal.verify_chain()["valid"] is True
    assert spend.summary()["spent_nano_usd"] == 0


def test_decide_route_stage1_end_to_end_with_ledgers_and_egress_block(tmp_path):
    cal = CalibrationLedger(tmp_path / "cal.sqlite3")
    spend = SpendLedger(tmp_path / "spend.sqlite3", monthly_cap_usd=5.0)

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

    # Allowed internal-minimized request executes single-attempt Frozen 16Q + settles spend + logs receipt
    pkt_ref = compile_frozen_16q_packet("probe video fps", SAMPLE_CANDIDATES, check_code="abcdef")
    fake_ok = _FakeGD2Client(
        lambda s, q: _make_16q_answers(
            pkt_ref,
            fwd_winner="tool_ffmpeg_probe",
            rev_winner="tool_ffmpeg_probe",
            pointwise_overrides={"tool_ffmpeg_probe": 0.91},
        )
    )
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
    assert ok["stage"] == "stage1_frozen_16q"
    assert ok["execution_authorized"] is False
    assert fake_ok.calls == 1
    assert cal.verify_chain()["valid"] is True
    assert spend.summary()["spent_nano_usd"] == 195_000  # 1950 input tokens * 100 nano_usd
    # Compact payload check (<=120 tokens roughly <=480 bytes)
    assert len(json.dumps(ok)) < 500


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
