"""A passing check observed in the session is a fresh receipt for a later push.

Regression for 2026-12-17: in Claude Code every `git push` raised
T0-4 PUBLISH_WITHOUT_FRESH_RECEIPT and finished work raised T0-8, even
straight after green test runs, because (1) a successful Claude Code Bash
result carries no exit code, so no run could count as a pass, (2) `node --test`
and repository CI gate scripts were not recognised as checks, and (3) nothing
turned an observed pass into a receipt for the push that followed.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2.loop_watch import (  # noqa: E402
    LoopWatch,
    LoopWatchState,
    WatchEvent,
    is_verification_command,
)

T0_4 = "T0-4:PUBLISH_WITHOUT_FRESH_RECEIPT"
T0_8 = "T0-8:UNPROVEN_DONE_ON_STOP"


def _claude_bash(command: str, **response: object) -> dict:
    """A Claude Code PostToolUse payload for a Bash call that completed."""
    body = {"stdout": "", "stderr": "", "interrupted": False, "isImage": False, "noOutputExpected": False}
    body.update(response)
    return {
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": command},
        "tool_response": body,
    }


def _edit(path: str) -> dict:
    return {"hook_event_name": "PostToolUse", "tool_name": "Edit", "tool_input": {"file_path": path}}


def test_node_test_runner_and_ci_gate_scripts_count_as_checks() -> None:
    assert is_verification_command("node --test tests/ui/test_answer_check_settings.mjs")
    assert is_verification_command("uv run bash scripts/ci-gate.sh > gate.log 2>&1")
    assert is_verification_command("bun test")
    assert is_verification_command("deno test --allow-read")
    assert is_verification_command("swift test")
    assert not is_verification_command("node scripts/build.mjs")
    assert not is_verification_command("echo node --testing")


def test_completed_claude_bash_result_counts_as_exit_zero() -> None:
    event = WatchEvent.from_mapping(_claude_bash("python3 -m pytest -q"))
    assert event.exit_code == 0
    assert event.is_verify_pass is True


def test_interrupted_or_backgrounded_claude_bash_is_not_a_pass() -> None:
    interrupted = WatchEvent.from_mapping(_claude_bash("pytest -q", interrupted=True))
    assert interrupted.exit_code is None and interrupted.is_verify_pass is False

    background = WatchEvent.from_mapping(_claude_bash("pytest -q", backgroundTaskId="b1"))
    assert background.exit_code is None and background.is_verify_pass is False

    hidden = WatchEvent.from_mapping(_claude_bash("pytest -q | tail -3", hiddenRunFailure=True))
    assert hidden.exit_code is None and hidden.is_verify_pass is False


def test_other_tools_do_not_gain_an_exit_code() -> None:
    event = WatchEvent.from_mapping(
        {"hook_event_name": "PostToolUse", "tool_name": "Read",
         "tool_input": {"file_path": "a.py"}, "tool_response": {"stdout": ""}}
    )
    assert event.exit_code is None


def test_push_after_edit_and_green_check_is_not_gated() -> None:
    watch = LoopWatch()
    watch.observe(_edit("/repo/tests/ui/test_settings.mjs"))
    watch.observe(_claude_bash("node --test tests/ui/test_settings.mjs"))
    pushed = watch.observe(_claude_bash("git push -q origin main"))
    assert T0_4 not in pushed["triggers"]


def test_push_without_any_check_is_still_gated() -> None:
    watch = LoopWatch()
    watch.observe(_edit("/repo/src/app.py"))
    pushed = watch.observe(_claude_bash("git push origin main"))
    assert T0_4 in pushed["triggers"]
    assert pushed["recommended_action"] == "ask"


def test_code_edit_after_green_check_makes_the_receipt_stale() -> None:
    watch = LoopWatch()
    watch.observe(_claude_bash("python3 -m pytest -q"))
    watch.observe(_edit("/repo/src/app.py"))
    pushed = watch.observe(_claude_bash("git push origin main"))
    assert T0_4 in pushed["triggers"]


def test_failed_check_is_not_a_receipt() -> None:
    watch = LoopWatch()
    watch.observe({"tool": "run_command", "command": "pytest -q", "exit_code": 1})
    pushed = watch.observe({"tool": "run_command", "command": "git push origin main"})
    assert T0_4 in pushed["triggers"]


def test_receipt_survives_a_new_turn_and_a_state_round_trip() -> None:
    watch = LoopWatch()
    watch.observe(_edit("/repo/src/app.py"))
    watch.observe(_claude_bash("python3 -m pytest -q"))
    restored = LoopWatch(LoopWatchState.from_dict(watch.state.to_dict()))
    restored.observe({"hook_event_name": "UserPromptSubmit"})
    pushed = restored.observe(_claude_bash("git push origin refs/tags/v1.2.3"))
    assert T0_4 not in pushed["triggers"]


def test_stop_after_edit_and_green_check_is_not_unproven() -> None:
    watch = LoopWatch()
    watch.observe(_edit("/repo/tests/ui/test_settings.mjs"))
    watch.observe(_claude_bash("node --test tests/ui/test_settings.mjs"))
    stopped = watch.observe({"hook_event_name": "Stop", "stop_hook_active": False})
    assert T0_8 not in stopped["triggers"]


def test_explicit_caller_receipt_is_still_honoured() -> None:
    watch = LoopWatch()
    pushed = watch.observe({"tool": "run_command", "command": "git push origin main", "has_fresh_receipt": True})
    assert pushed["triggered"] is False
