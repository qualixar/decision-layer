"""Tests for Tier 0 TRACEPROBE loop_watch, Hard Code Exit Counter, and shadow replay."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2.agy_hook_v2 import handle_loop_event  # noqa: E402
from jev_auto.v2.loop_watch import (  # noqa: E402
    LoopWatch,
    LoopWatchState,
    WatchEvent,
    detect_phase_oscillation,
    is_code_path,
    is_protected_path,
    is_publish_command,
    replay_events,
    replay_transcript_jsonl,
)


def test_t0_1_structural_failure_streak_and_reset() -> None:
    watch = LoopWatch()
    # 2 failures + 1 success must NOT fire
    r1 = watch.observe({"tool": "run_command", "command": "pytest -q", "exit_code": 1})
    r2 = watch.observe({"tool": "run_command", "command": "pytest -q", "exit_code": 1})
    r_ok = watch.observe({"tool": "run_command", "command": "pytest -q", "exit_code": 0})
    assert not r1["triggered"] and not r2["triggered"] and not r_ok["triggered"]

    # 3 consecutive identical structural failures MUST fire Break #1
    assert not watch.observe({"tool": "run_command", "command": "pytest tests/a.py", "exit_code": 2})["triggered"]
    assert not watch.observe({"tool": "run_command", "command": "pytest tests/a.py", "exit_code": 2})["triggered"]
    r3 = watch.observe({"tool": "run_command", "command": "pytest tests/a.py", "exit_code": 2})
    assert r3["triggered"] is True
    assert "T0-1:STRUCTURAL_FAILURE_STREAK" in r3["triggers"]
    assert r3["break_count"] == 1
    assert r3["escalation"] == "DECISION_GATE_CUE"
    assert "<DECISION_GATE" in r3["cue"]
    assert len(r3["cue"].split()) <= 60
    assert r3["execution_authorized"] is False


def test_t0_2_rapid_rewrite_and_revert_oscillation() -> None:
    watch = LoopWatch()
    assert not watch.observe({"tool": "edit_file", "target": "src/app.py", "is_write": True, "content_hash": "aaa"})["triggered"]
    assert not watch.observe({"tool": "edit_file", "target": "src/app.py", "is_write": True, "content_hash": "bbb"})["triggered"]
    r3 = watch.observe({"tool": "edit_file", "target": "src/app.py", "is_write": True, "content_hash": "aaa"})
    assert r3["triggered"] is True
    assert "T0-2:RAPID_REWRITE_OSCILLATION" in r3["triggers"]
    assert r3["break_count"] == 1

    # Editing 3 distinct files must NOT trigger T0-2
    w2 = LoopWatch()
    for name in ("src/a.py", "src/b.py", "src/c.py"):
        assert not w2.observe({"tool": "edit_file", "target": name, "is_write": True, "content_hash": name})["triggered"]

    # Phase oscillation A -> B -> A -> B
    assert detect_phase_oscillation(["DEBUG", "IMPLEMENT", "DEBUG", "IMPLEMENT"]) is True
    assert detect_phase_oscillation(["UNDERSTAND", "PLAN", "IMPLEMENT", "VALIDATE"]) is False


def test_t0_3_search_loop_and_reread_churn() -> None:
    # Overlapping searches without opening new files MUST fire
    watch = LoopWatch()
    assert not watch.observe({"tool": "grep_search", "is_search": True, "query": "resolve effective policy"})["triggered"]
    assert not watch.observe({"tool": "grep_search", "is_search": True, "query": "resolve effective policy user"})["triggered"]
    r3 = watch.observe({"tool": "grep_search", "is_search": True, "query": "effective policy resolve"})
    assert r3["triggered"] is True
    assert "T0-3:SEARCH_LOOP" in r3["triggers"]

    # Opening a new file between searches MUST reset the search loop counter
    w2 = LoopWatch()
    assert not w2.observe({"tool": "grep_search", "is_search": True, "query": "auth token parser"})["triggered"]
    assert not w2.observe({"tool": "grep_search", "is_search": True, "query": "auth token parser"})["triggered"]
    assert not w2.observe({"tool": "read_file", "is_read": True, "target": "src/auth.py", "line_range": "1:80"})["triggered"]
    assert not w2.observe({"tool": "grep_search", "is_search": True, "query": "auth token parser"})["triggered"]

    # Sequential chunk reads of same file must NOT trigger re-read churn
    w3 = LoopWatch()
    assert not w3.observe({"tool": "read_file", "is_read": True, "target": "src/big.py", "line_range": "1:100"})["triggered"]
    assert not w3.observe({"tool": "read_file", "is_read": True, "target": "src/big.py", "line_range": "101:200"})["triggered"]
    assert not w3.observe({"tool": "read_file", "is_read": True, "target": "src/big.py", "line_range": "201:300"})["triggered"]

    # 3x identical reads without intervening write MUST fire REREAD_CHURN
    w4 = LoopWatch()
    assert not w4.observe({"tool": "read_file", "is_read": True, "target": "src/big.py", "line_range": "1:100"})["triggered"]
    assert not w4.observe({"tool": "read_file", "is_read": True, "target": "src/big.py", "line_range": "1:100"})["triggered"]
    rr = w4.observe({"tool": "read_file", "is_read": True, "target": "src/big.py", "line_range": "1:100"})
    assert rr["triggered"] is True
    assert "T0-3:REREAD_CHURN" in rr["triggers"]


def test_t0_4_publish_without_fresh_receipt() -> None:
    assert is_publish_command("git push origin main") is True
    assert is_publish_command("git push --dry-run origin main") is False
    assert is_publish_command("npm publish --access public") is True
    assert is_publish_command("git status") is False

    watch = LoopWatch()
    blocked = watch.observe({"tool": "run_command", "command": "git push origin main", "has_fresh_receipt": False})
    assert blocked["triggered"] is True
    assert "T0-4:PUBLISH_WITHOUT_FRESH_RECEIPT" in blocked["triggers"]
    assert blocked["recommended_action"] == "ask"
    assert blocked["execution_authorized"] is False

    allowed = watch.observe({"tool": "run_command", "command": "git push origin main", "has_fresh_receipt": True})
    assert allowed["triggered"] is False


def test_t0_5_6_7_8_wide_edit_protected_skillsight_context_and_stop() -> None:
    assert is_protected_path("plugins/pkg/runtime/RUNTIME_MANIFEST.json") is True
    assert is_protected_path(".github/workflows/release.yml") is True
    assert is_protected_path("src/utils.py") is False
    assert is_code_path("src/app.py") is True
    assert is_code_path("docs/README.md") is False

    watch = LoopWatch()
    # Protected path write
    rp = watch.observe({"tool": "edit_file", "target": ".github/workflows/ci.yml", "is_write": True})
    assert "T0-5:PROTECTED_PATH_EDIT" in rp["triggers"]

    # Wide edit (>=8 distinct files) fires once per turn
    w_wide = LoopWatch()
    for i in range(7):
        assert not w_wide.observe({"tool": "edit_file", "target": f"src/m{i}.py", "is_write": True})["triggered"]
    r8 = w_wide.observe({"tool": "edit_file", "target": "src/m7.py", "is_write": True})
    assert "T0-5:WIDE_EDIT_BLAST_RADIUS" in r8["triggers"]
    r9 = w_wide.observe({"tool": "edit_file", "target": "src/m8.py", "is_write": True})
    assert not r9["triggered"]

    # T0-6 SkillSight ambiguity
    r_amb = watch.observe({"tool": "route", "skillsight_ambiguous": True})
    assert "T0-6:SKILLSIGHT_AMBIGUITY" in r_amb["triggers"]
    assert r_amb["recommended_recipe"] == "decide_route"

    # T0-7 Context >=80% fires once per turn
    w_ctx = LoopWatch()
    assert not w_ctx.observe({"kind": "context", "context_pct": 79.5})["triggered"]
    rc1 = w_ctx.observe({"kind": "context", "context_pct": 80.2})
    assert "T0-7:CONTEXT_ESCALATION_80PCT" in rc1["triggers"]
    assert not w_ctx.observe({"kind": "context", "context_pct": 85.0})["triggered"]

    # T0-8 Unproven done on Stop: fires ONCE on code edit, never on doc-only edit, never after passing test
    w_stop = LoopWatch()
    w_stop.observe({"tool": "edit_file", "target": "src/handler.py", "is_write": True})
    assert not w_stop.observe({"kind": "stop", "continuation_active": True})["triggered"]
    rs1 = w_stop.observe({"kind": "stop", "continuation_active": False})
    assert "T0-8:UNPROVEN_DONE_ON_STOP" in rs1["triggers"]
    # Second stop in same turn must NOT trap in a loop
    assert not w_stop.observe({"kind": "stop", "continuation_active": False})["triggered"]

    # Doc-only edit never triggers T0-8
    w_doc = LoopWatch()
    w_doc.observe({"tool": "edit_file", "target": "docs/NOTES.md", "is_write": True})
    assert not w_doc.observe({"kind": "stop", "continuation_active": False})["triggered"]

    # Passing verification clears unverified edits
    w_ver = LoopWatch()
    w_ver.observe({"tool": "edit_file", "target": "src/handler.py", "is_write": True})
    w_ver.observe({"tool": "run_command", "command": "pytest -q", "exit_code": 0})
    assert not w_ver.observe({"kind": "stop", "continuation_active": False})["triggered"]


def test_hard_code_exit_counter_escalates_1_2_3_and_resets_on_verify() -> None:
    watch = LoopWatch()
    # Break #1 -> DECISION_GATE_CUE
    for _ in range(2):
        watch.observe({"tool": "run_command", "command": "pytest", "exit_code": 1})
    b1 = watch.observe({"tool": "run_command", "command": "pytest", "exit_code": 1})
    assert b1["break_count"] == 1 and b1["escalation"] == "DECISION_GATE_CUE"

    # Break #2 -> ENFORCE_DIFFERENT_STRATEGY
    for _ in range(2):
        watch.observe({"tool": "run_command", "command": "pytest", "exit_code": 1})
    b2 = watch.observe({"tool": "run_command", "command": "pytest", "exit_code": 1})
    assert b2["break_count"] == 2 and b2["escalation"] == "ENFORCE_DIFFERENT_STRATEGY"

    # Break #3 -> PAUSE_AND_ASK_USER
    for _ in range(2):
        watch.observe({"tool": "run_command", "command": "pytest", "exit_code": 1})
    b3 = watch.observe({"tool": "run_command", "command": "pytest", "exit_code": 1})
    assert b3["break_count"] == 3 and b3["escalation"] == "PAUSE_AND_ASK_USER"
    assert b3["recommended_action"] == "ask_user"

    # Passing test run resets break_count cleanly
    watch.observe({"tool": "run_command", "command": "pytest -q", "exit_code": 0})
    assert watch.state.break_count == 0


def test_shadow_replay_healthy_winning_runs_zero_false_cues() -> None:
    """Winning-run traits (Shell-over-Tool & No Formal Tail Validation) must produce <1 cue / 100 turns."""
    events: list[dict] = []
    step = 0
    for turn in range(120):
        events.append({"kind": "turn_start", "step": step})
        step += 1
        # Shell-over-Tool: rg, ls, git status, sed via run_command
        events.append({"tool": "run_command", "command": f"rg pattern_{turn} src/", "exit_code": 0, "step": step})
        step += 1
        events.append({"tool": "read_file", "is_read": True, "target": f"src/mod_{turn}.py", "line_range": "1:120", "step": step})
        step += 1
        events.append({"tool": "edit_file", "is_write": True, "target": f"src/mod_{turn}.py", "content_hash": f"h{turn}", "step": step})
        step += 1
        # Every even turn runs pytest; odd turns finish clean doc/small edit without formal tail command
        if turn % 2 == 0:
            events.append({"tool": "run_command", "command": "pytest -q", "exit_code": 0, "step": step})
            step += 1
            events.append({"kind": "stop", "continuation_active": False, "step": step})
            step += 1

    report = replay_events(events)
    assert report["total_turns"] == 120
    assert report["cue_count"] == 0
    assert report["cues_per_100_turns"] < 1.0


def test_shadow_replay_transcript_jsonl_catches_structural_failures(tmp_path: Path) -> None:
    transcript = tmp_path / "transcript.jsonl"
    lines = [
        {"type": "USER_INPUT"},
        {"type": "TOOL_RESULT", "tool": "run_command", "arguments": {"CommandLine": "pytest tests/a.py"}, "exit_code": 1},
        {"type": "TOOL_RESULT", "tool": "run_command", "arguments": {"CommandLine": "pytest tests/a.py"}, "exit_code": 1},
        {"type": "TOOL_RESULT", "tool": "run_command", "arguments": {"CommandLine": "pytest tests/a.py"}, "exit_code": 1},
        {"type": "TOOL_CALL", "tool": "run_command", "arguments": {"CommandLine": "git push origin main"}},
    ]
    transcript.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    report = replay_transcript_jsonl(transcript)
    assert report["cue_count"] == 2
    assert report["predicate_counts"]["T0-1:STRUCTURAL_FAILURE_STREAK"] == 1
    assert report["predicate_counts"]["T0-4:PUBLISH_WITHOUT_FRESH_RECEIPT"] == 1


def test_agy_hook_v2_handle_loop_event_persists_state(tmp_path: Path) -> None:
    assert handle_loop_event({"tool": "run_command", "command": "pytest", "exit_code": 1}, state_dir_override=tmp_path) == {}
    assert handle_loop_event({"tool": "run_command", "command": "pytest", "exit_code": 1}, state_dir_override=tmp_path) == {}
    fired = handle_loop_event({"tool": "run_command", "command": "pytest", "exit_code": 1}, state_dir_override=tmp_path)
    assert "injectSteps" in fired
    msg = fired["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "<DECISION_GATE" in msg
    assert fired["loop_watch"]["break_count"] == 1
    assert fired["loop_watch"]["execution_authorized"] is False

    # State persisted cleanly across process calls
    persisted = json.loads((tmp_path / ".qdecide_loop_state.json").read_text(encoding="utf-8"))
    restored = LoopWatchState.from_dict(persisted)
    assert restored.break_count == 1
