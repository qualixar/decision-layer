"""A10 (2.0.4): the Antigravity banner appears when the lane changes, never on a repeat."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2 import agy_hook_v2  # noqa: E402

CODE = "fix the failing pytest in the retrieval module please"
VIDEO = "make a reel from these clips and add captions"


def _binding(_path):
    return {"scope": "user", "policy": {"enabled": True, "default_data_classification": "public",
                                         "media_egress": "ask", "cloud_providers_enabled": []}}


def _call(state_dir, n, prompt, conv="c1"):
    return agy_hook_v2.handle_pre_invocation(
        {"invocationNum": n, "conversationId": conv, "lastUserInput": prompt, "workspacePath": "/tmp"},
        policy_resolver=_binding, state_dir_override=state_dir)


class LaneBannerTests(unittest.TestCase):
    def test_three_turns_same_lane_one_emit(self):
        with tempfile.TemporaryDirectory() as td:
            outs = [_call(Path(td), 0, CODE) for _ in range(3)]
        self.assertEqual([bool(o) for o in outs], [True, False, False])

    def test_lane_switch_emits_again(self):
        with tempfile.TemporaryDirectory() as td:
            first, repeat, switch, back = (_call(Path(td), 0, CODE), _call(Path(td), 0, CODE),
                                           _call(Path(td), 0, VIDEO), _call(Path(td), 0, CODE))
        self.assertTrue(first and not repeat and switch and back)
        self.assertIn("lane=video_production", switch["injectSteps"][0]["systemMessage"]["systemMessage"])

    def test_abstain_emits_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(_call(Path(td), 0, "ok thanks a lot my friend"), {})
            self.assertEqual(_call(Path(td), 0, "Don't make a video or post anything anywhere"), {})
            self.assertEqual(_call(Path(td), 1, CODE), {})   # a mid-turn tool loop never fires

    def test_conversations_are_separate_and_state_is_capped(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertTrue(_call(Path(td), 0, CODE, conv="a"))
            self.assertTrue(_call(Path(td), 0, CODE, conv="b"))
            for i in range(230):
                _call(Path(td), 0, CODE, conv=f"x{i}")
            state = agy_hook_v2._load_lanes(Path(td) / agy_hook_v2.STATE_FILENAME)
        self.assertLessEqual(len(state), 200)
        self.assertNotIn("a", state)          # the oldest are dropped
        self.assertIn("x229", state)


if __name__ == "__main__":
    unittest.main()
