"""Gate maths A6 (2.0.5): the trained lane model works next to the exemplar rule."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2 import front_door as fd  # noqa: E402
from jev_auto.v2 import front_door_model as fm  # noqa: E402

POST = "Schedule this post for LinkedIn and Instagram tomorrow morning and write the caption with hashtags"
THUMB = "Give me three thumbnail ideas and a stronger title so the click through rate improves"


class ShippedModelTests(unittest.TestCase):
    def test_the_model_file_loads_and_has_every_lane(self):
        model = fm.load()
        self.assertIsNotNone(model)
        self.assertIn("none", model.lanes)
        self.assertEqual(len(model.lanes), 8)
        self.assertGreaterEqual(model.tau, 0.9)

    def test_the_model_file_holds_no_path_name_or_symbol(self):
        raw = json.loads(fm.MODEL_FILE.read_text(encoding="utf-8"))
        self.assertGreater(len(raw["vocab"]), 500)
        for token in raw["vocab"]:
            self.assertRegex(token, r"^[a-z]+(_[a-z]+)?$", token)
            self.assertFalse(set(re.split("_", token)) & fm.PRIVATE, token)
        self.assertNotIn("varunpratapbhardwaj", fm.MODEL_FILE.read_text(encoding="utf-8").lower())

    def test_a_clear_chatty_request_is_routed_by_the_model(self):
        for prompt, lane in ((POST, "publish_social"), (THUMB, "thumbnail_packaging")):
            d = fd.decide(prompt)
            self.assertEqual((d.lane, d.reason), (lane, "MODEL_AGREE"), prompt)
            self.assertGreaterEqual(d.score, fm.load().tau)

    def test_chat_and_refusals_still_abstain(self):
        self.assertIsNone(fd.decide("ok thanks that looks good, let me think and I will tell you tomorrow morning").lane)
        self.assertEqual(fd.decide("Do not make a video and never post it anywhere").reason, "ALL_NEGATED")

    def test_a_negated_clause_gives_the_model_no_features(self):
        feats = fm.features(fd.weighted_clauses(fd.clean_prompt("Don't post this to LinkedIn. Fix the failing pytest")))
        self.assertNotIn("linkedin", feats)
        self.assertIn("pytest", feats)

    def test_internal_names_and_profanity_never_become_features(self):
        feats = fm.features([("hydrogen and helium and pratap said fucking thumbnails", 1.0)])
        self.assertIn("thumbnails", feats)
        self.assertIn(fm.EXPLETIVE_FEATURE, feats)  # the signal stays, the word does not
        for gone in ("hydrogen", "helium", "pratap", "fucking"):
            self.assertFalse(any(gone in f for f in feats), gone)

    def test_the_shipped_model_holds_none_of_them_either(self):
        vocab = json.loads(fm.MODEL_FILE.read_text(encoding="utf-8"))["vocab"]
        banned = fm.PRIVATE | fm.EXPLETIVES
        self.assertIn(fm.EXPLETIVE_FEATURE, vocab)
        self.assertFalse([t for t in vocab if set(t.split("_")) & banned])

    def test_paths_urls_and_emails_are_not_features(self):
        feats = fm.features([("see /Users/someone/Documents/file.md at https://example.com/x or a@b.co about thumbnails", 1.0)])
        self.assertIn("thumbnails", feats)
        for gone in ("users", "someone", "documents", "example", "file"):
            self.assertFalse(any(gone in f for f in feats), gone)

    def test_the_exemplar_rule_is_unchanged_when_a_catalogue_is_given(self):
        lanes, index = fd._load(fd.LANES_FILE)
        d = fd.decide(POST, lanes, index)  # a caller with its own catalogue never sees the model
        self.assertNotEqual(d.reason, "MODEL_AGREE")


class AgreementRuleTests(unittest.TestCase):
    def _model(self, nb_bias, lr_bias, tau=0.9):
        return fm.LaneModel(("a", "none"), tau, tuple(nb_bias), tuple(lr_bias),
                            {"word": ((0.0, 0.0), (0.0, 0.0))})

    def test_both_models_must_agree(self):
        feats = frozenset({"word"})
        lane, _p, _m = fm.pick(self._model((6.0, 0.0), (6.0, 0.0)), feats)
        self.assertEqual(lane, "a")
        lane, _p, _m = fm.pick(self._model((9.0, 0.0), (0.0, 9.0)), feats)
        self.assertIsNone(lane)

    def test_none_and_low_confidence_never_name_a_lane(self):
        feats = frozenset({"word"})
        self.assertIsNone(fm.pick(self._model((0.0, 6.0), (0.0, 6.0)), feats)[0])
        self.assertIsNone(fm.pick(self._model((1.0, 0.0), (1.0, 0.0)), feats)[0])
        self.assertIsNone(fm.pick(self._model((6.0, 0.0), (6.0, 0.0)), frozenset())[0])

    def test_a_missing_or_broken_model_file_falls_back_to_the_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "m.json"
            self.assertIsNone(fm.load(bad))
            bad.write_text("{not json", encoding="utf-8")
            self.assertIsNone(fm.load(bad))
        with mock.patch.object(fm, "load", return_value=None):
            self.assertIsNone(fd.decide(POST).lane)  # 2.0.4 behaviour: silent


if __name__ == "__main__":
    unittest.main()
