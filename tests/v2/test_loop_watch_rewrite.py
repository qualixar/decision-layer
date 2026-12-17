"""T0-2 fires on a real revert, not on several distinct edits to one file.

Regression for 2026-12-17: three or more separate Edit calls to one file, each
changing a different place, raised RAPID_REWRITE_OSCILLATION and escalated to
PAUSE_AND_ASK_USER, while a genuine two-step undo (A->B, then B->A) with the
Edit tool went unseen because only the new text was compared.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2.loop_watch import LoopWatch, LoopWatchState  # noqa: E402

T0_2 = "T0-2:RAPID_REWRITE_OSCILLATION"


def _edit(path: str, old: str, new: str) -> dict:
    return {"hook_event_name": "PostToolUse", "tool_name": "Edit",
            "tool_input": {"file_path": path, "old_string": old, "new_string": new}}


def test_distinct_edits_to_one_file_do_not_fire() -> None:
    watch = LoopWatch()
    for n in range(6):
        result = watch.observe(_edit("/repo/src/app.py", f"line {n} old", f"line {n} new"))
        assert T0_2 not in result["triggers"], n


def test_two_step_undo_with_the_edit_tool_fires() -> None:
    watch = LoopWatch()
    assert T0_2 not in watch.observe(_edit("/repo/src/app.py", "timeout = 30", "timeout = 60"))["triggers"]
    undone = watch.observe(_edit("/repo/src/app.py", "timeout = 60", "timeout = 30"))
    assert T0_2 in undone["triggers"]


def test_undo_in_a_different_file_does_not_fire() -> None:
    watch = LoopWatch()
    watch.observe(_edit("/repo/src/a.py", "x = 1", "x = 2"))
    result = watch.observe(_edit("/repo/src/b.py", "x = 2", "x = 1"))
    assert T0_2 not in result["triggers"]


def test_writes_without_any_content_still_use_the_count_rule() -> None:
    watch = LoopWatch()
    for _ in range(2):
        assert not watch.observe({"tool": "edit_file", "target": "src/app.py", "is_write": True})["triggered"]
    blind = watch.observe({"tool": "edit_file", "target": "src/app.py", "is_write": True})
    assert T0_2 in blind["triggers"]


def test_undo_is_seen_after_a_state_round_trip() -> None:
    watch = LoopWatch()
    watch.observe(_edit("/repo/src/app.py", "mode = 'a'", "mode = 'b'"))
    restored = LoopWatch(LoopWatchState.from_dict(watch.state.to_dict()))
    undone = restored.observe(_edit("/repo/src/app.py", "mode = 'b'", "mode = 'a'"))
    assert T0_2 in undone["triggers"]


def test_old_three_field_state_entries_still_load() -> None:
    state = LoopWatchState.from_dict({"recent_writes": [["/repo/src/app.py", "abc", 1]]})
    watch = LoopWatch(state)
    result = watch.observe(_edit("/repo/src/app.py", "a = 1", "a = 2"))
    assert T0_2 not in result["triggers"]
