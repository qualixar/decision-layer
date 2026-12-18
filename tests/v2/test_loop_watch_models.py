"""Context limit per Antigravity model (2.0.6): Helium has a 512K window, matching Neon."""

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
    def test_helium_uses_verified_512k_window(self):
        # Verified against antigravity.google/docs/models.md: Gemini Helium = 512K tokens (same as Neon).
        # 500K tokens is 97.656% of 512K (escalation); 190K tokens is 37.1% (no escalation).
        self.assertAlmostEqual(_pct("gemini-helium-high", 500_000), 100.0 * 500_000 / 512_000, places=3)
        self.assertAlmostEqual(_pct("Helium", 500_000), _pct("antigravity-neon", 500_000), places=6)
        self.assertIsNone(_pct("gemini-helium-high", 190_000))

    def test_the_other_limits_are_unchanged(self):
        self.assertAlmostEqual(_pct("antigravity-neon", 500_000), 100.0 * 500_000 / 512_000, places=3)
        self.assertAlmostEqual(_pct("claude-opus", 190_000), 95.0, places=1)
        self.assertIsNone(_pct("some-other-model", 190_000))  # 19% of 1M: below the escalation line


if __name__ == "__main__":
    unittest.main()
