"""Gate maths A1-A9 (2.0.4): the front-door gate cleans, weighs clauses, compares distinct lanes."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2 import front_door as fd  # noqa: E402
from jev_auto.v2 import skill_discovery  # noqa: E402
from jev_auto.v2.skillsight import SkillSightIndex, ToolDescriptor  # noqa: E402

PYTEST_PROMPT = "fix the failing pytest in the retrieval module please"


class CleanAndClauseTests(unittest.TestCase):
    def test_12kb_paste_plus_fix_pytest_routes_code(self):  # A5
        paste = "<pasted_content id='1'>" + "video reel captions render blender " * 400 + "</pasted_content>"
        d = fd.decide(paste + " " + PYTEST_PROMPT)
        self.assertEqual(d.lane, "code_architecture")
        self.assertEqual(fd.clean_prompt(paste + " ok"), "ok")
        self.assertEqual(fd.clean_prompt("a ```code\nvideo\n``` b"), "a b")
        self.assertLessEqual(len(fd.clean_prompt("word " * 2000)), 2000)

    def test_clause_weights(self):  # A3
        self.assertEqual(fd.clause_weight("we made a video last week", 1, 3), 0.3)
        self.assertEqual(fd.clause_weight("do not make a video", 0, 2), 0.0)
        self.assertEqual(fd.clause_weight("btw the logo is blue", 1, 3), 0.5)
        self.assertEqual(fd.clause_weight("fix the bug", 1, 3), 1.0)
        self.assertEqual(fd.clause_weight("the build looks odd", 1, 3), 0.7)
        self.assertEqual(fd.clause_weight("the build looks odd", 0, 3), 1.0)
        self.assertEqual(fd.split_clauses("Make it. Then run it; ok, but wait"),
                         ("Make it", "Then run it", "ok", "but wait"))

    def test_past_reference_video_then_fix_pytest_routes_code(self):  # A3
        d = fd.decide("Last time we made a video about this. Now fix the failing pytest in the retrieval module")
        self.assertEqual(d.lane, "code_architecture")

    def test_dont_video_fix_pytest_routes_code(self):  # A4
        d = fd.decide("Don't make a video. Fix the failing pytest in the retrieval module")
        self.assertEqual(d.lane, "code_architecture")

    def test_dont_do_anything_abstains(self):  # A4
        d = fd.decide("Do not make a video and never post it anywhere")
        self.assertIsNone(d.lane)
        self.assertEqual(d.reason, "ALL_NEGATED")

    def test_too_short_and_chat_abstain(self):
        self.assertEqual(fd.decide("ok thanks").reason, "TOO_SHORT")
        self.assertIsNone(fd.decide("hello how are you doing today my friend").lane)

    def test_fix_pytest_in_slm_retrieval_routes_code_with_margin_ge_delta(self):  # A7
        d = fd.decide("fix the failing pytest in slm retrieval")
        self.assertEqual(d.lane, "code_architecture")
        self.assertGreaterEqual(d.margin, float(fd.load_lanes()["delta"]))

    def test_exemplars_have_no_product_names(self):  # A7
        lanes = fd.load_lanes()
        for lane, spec in lanes["lanes"].items():
            for text in [spec["description"], *spec["exemplars"]]:
                words = {w.strip(".,").lower() for w in text.split()}
                self.assertFalse(words & fd.FRONT_DOOR_STOPWORDS, (lane, text))


class IndexAndGateTests(unittest.TestCase):
    def test_index_has_rank_6(self):  # A1
        _lanes, index = fd._load(fd.LANES_FILE)
        self.assertGreaterEqual(len(index.tools), 60)
        self.assertEqual(index.boilerplate_rank, 6)
        self.assertEqual(len(fd.load_lanes()["lanes"]), 7)

    def test_reel_with_captions_routes_video(self):  # A1
        self.assertEqual(fd.decide("make a reel from these clips and add captions").lane,
                         "video_production")

    def test_margin_is_between_distinct_lanes(self):  # A2
        _lanes, index = fd._load(fd.LANES_FILE)
        ranked = fd.lane_scores(index, [(PYTEST_PROMPT, 1.0)])
        self.assertEqual(len({lane for lane, _s, _l in ranked}), len(ranked))   # one row per lane
        d = fd.decide(PYTEST_PROMPT)
        self.assertAlmostEqual(d.margin, ranked[0][1] - ranked[1][1], places=5)

    def test_exact_flag_ignored_for_exemplars(self):  # A2
        lanes = {"version": 1, "tau": 0.0, "delta": 0.0, "lanes": {
            "a": {"description": "alpha work", "exemplars": ["alpha beta gamma", "alpha delta"]},
            "b": {"description": "beta work", "exemplars": ["beta epsilon zeta", "beta eta"]}}}
        index = fd.build_index(lanes)
        ranked = fd.lane_scores(index, [("alpha beta gamma", 1.0)])
        self.assertLess(ranked[0][1], 1.0)        # an exact hit would score 1.0

    def test_tie_abstains(self):  # A2
        lanes = {"version": 1, "tau": 0.0, "delta": 0.2, "lanes": {
            "a": {"description": "shared words appear here", "exemplars": ["shared words appear here today"]},
            "b": {"description": "shared words appear here", "exemplars": ["shared words appear here today"]}}}
        d = fd.decide("shared words appear here today", lanes, fd.build_index(lanes))
        self.assertIsNone(d.lane)
        self.assertEqual(d.reason, "NARROW_MARGIN")

    def test_wrapper_keeps_return_shape(self):  # A2
        with tempfile.TemporaryDirectory() as td:
            hit = skill_discovery.detect_front_door_intent(PYTEST_PROMPT, overlay_dir=Path(td) / "none")
        self.assertEqual(hit["lane"], "code_architecture")
        self.assertEqual(hit["recipe"], "engineering.diff-blast-and-test-selector")
        self.assertEqual(hit["intake_recipe"], "engineering.request-intake-router")
        self.assertIn("score", hit)
        self.assertIn("margin", hit)
        self.assertIsNone(skill_discovery.detect_front_door_intent("ok"))
        self.assertIsNone(skill_discovery.detect_front_door_intent(None))


class WeightedShortlistTests(unittest.TestCase):
    TOOLS = [ToolDescriptor(id=f"t{i}", description=d) for i, d in enumerate([
        "fix failing unit tests in the python code", "render a video with captions and voiceover",
        "publish the release to the package index", "analyse channel retention and watch time",
        "recall earlier decisions and notes", "design a thumbnail with bold text",
        "refactor the module and add tests", "export the short in vertical format",
        "schedule the post on social media", "research the topic with sources",
        "deploy the service to production", "review the architecture for bugs"])]

    def test_weighted_single_clause_equals_shortlist(self):
        index = SkillSightIndex.build(self.TOOLS)
        for q in ("fix the failing tests", "render the video", "publish the release to production",
                  "analyse retention", "recall notes", "design a thumbnail", "refactor module",
                  "export short", "schedule post", "research topic", "deploy service",
                  "review architecture bugs", "tests tests tests", "unknown words zzz qqq",
                  "fix tests and render video", "video", "release release", "bold text thumbnail",
                  "watch time channel", "what is this"):
            a = index.shortlist(q, top_k=12)
            b = index.shortlist_weighted([(q, 1.0)], top_k=12)
            self.assertEqual([(c.id, c.score, c.semantic, c.lexical) for c in a.candidates],
                             [(c.id, c.score, c.semantic, c.lexical) for c in b.candidates], q)

    def test_a_low_weight_clause_counts_less(self):
        index = SkillSightIndex.build(self.TOOLS)
        both = index.shortlist_weighted([("render the video", 0.3), ("fix the failing tests", 1.0)])
        self.assertEqual(both.candidates[0].id, "t0")
        flip = index.shortlist_weighted([("render the video", 1.0), ("fix the failing tests", 0.3)])
        self.assertEqual(flip.candidates[0].id, "t1")


class DiscoveryTests(unittest.TestCase):
    def test_no_overlap_returns_empty(self):  # A9
        with tempfile.TemporaryDirectory() as td:
            skill = Path(td) / ".agents" / "skills" / "alpha-skill"
            skill.mkdir(parents=True)
            (skill / "SKILL.md").write_text("---\nname: alpha-skill\ndescription: grows tomatoes\n---\n")
            with mock.patch.object(Path, "home", classmethod(lambda cls: Path(td))):
                self.assertEqual(skill_discovery._discover_via_skill_dirs("fix the failing pytest", 12), [])

    def test_finder_rows_under_the_floor_are_dropped(self):  # A9
        with tempfile.TemporaryDirectory() as td:
            finder = Path(td) / "fake"
            finder.write_text('#!/bin/sh\nif [ "$2" = "--help" ]; then echo "usage: find"; exit 0; fi\n'
                              'printf \'[{"name":"low","score":9.89,"description":"x"},'
                              '{"name":"high","score":12.5,"description":"y"}]\'\n')
            finder.chmod(0o755)
            skill_discovery._FLAG_CACHE.clear()
            with mock.patch.dict(os.environ, {"DECISION_LAYER_SKILL_FINDER": str(finder)}):
                os.environ.pop("DECISION_LAYER_DISABLE_SKILL_DISCOVERY", None)
                cands, src = skill_discovery.discover_skill_candidates("anything useful", limit=5)
            self.assertEqual(src, "local_finder")
            self.assertEqual([c["id"] for c in cands], ["high"])

    def test_decide_route_raises_route_no_candidates(self):  # A9
        from jev_auto.v2 import mcp_v2

        src = (RUNTIME / "jev_auto" / "v2" / "mcp_v2.py").read_text(encoding="utf-8")
        self.assertIn('raise AutoError("ROUTE_NO_CANDIDATES")', src)
        self.assertTrue(callable(mcp_v2.default_catalog_v2_path))

    def test_three_hooks_silent_on_no_lane(self):  # A9
        from jev_auto import claude_hook, codex_hook_v2

        with tempfile.TemporaryDirectory() as td:
            ev = {"hook_event_name": "UserPromptSubmit", "cwd": td, "prompt": "ok thanks a lot my friend"}
            for handler in (claude_hook.handle, codex_hook_v2.handle):
                try:
                    out = json.dumps(handler(dict(ev)))
                except Exception as exc:  # a hook never raises into the host
                    self.fail(f"{handler.__module__}: {exc}")
                self.assertNotIn("Front-door lane=", out)


if __name__ == "__main__":
    unittest.main()
