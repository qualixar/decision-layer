"""Context limit per Antigravity model (2.0.5): Helium is Sonnet-class, so it gets the 200K limit."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2 import loop_watch as lw  # noqa: E402


def _pct(model: str, tokens: int) -> float | None:
    events = lw.normalize_transcript_records(
        {"type": "PLANNER_RESPONSE", "model": model, "input_tokens": tokens}, 1)
    ctx = [e for e in events if e.kind == "context"]
    return ctx[0].context_pct if ctx else None


class ModelContextLimitTests(unittest.TestCase):
    def test_helium_is_treated_like_a_sonnet_class_model(self):
        # 190K tokens is 95% of a 200K window: an escalation. On the 1M default it would be 19%.
        self.assertAlmostEqual(_pct("gemini-helium-1", 190_000), 95.0, places=1)
        self.assertAlmostEqual(_pct("Helium", 190_000), _pct("claude-sonnet", 190_000), places=6)

    def test_the_other_limits_are_unchanged(self):
        self.assertAlmostEqual(_pct("antigravity-neon", 500_000), 100.0 * 500_000 / 512_000, places=3)
        self.assertAlmostEqual(_pct("claude-opus", 190_000), 95.0, places=1)
        self.assertIsNone(_pct("some-other-model", 190_000))  # 19% of 1M: below the escalation line


if __name__ == "__main__":
    unittest.main()
