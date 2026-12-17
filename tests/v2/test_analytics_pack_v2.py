"""Offline tests for the Analytics & Growth pack (recipes_v2/analytics + jev_auto.v2.analytics).

No network and no provider calls: GD2 is replaced by a fake client whose answers are
validated by the real GD2 response validator before they reach the broker.
"""

from __future__ import annotations

import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
ANALYTICS_DIR = ROOT / "recipes_v2" / "analytics"
ANALYTICS_SRC = RUNTIME / "jev_auto" / "v2" / "analytics.py"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jev_auto.common import AutoError  # noqa: E402
from jev_auto.v2.analytics import (  # noqa: E402
    FORMAT_WEIGHTS,
    build_retention_cliff_part,
    check_analytics_floors,
    empirical_bayes_beta_binomial,
    filter_organic_traffic,
    fit_eb_prior,
    sanitize_comment_text,
    score_comment_demand_sybil_resistant,
    watch_time_share_power_gate,
)
from jev_auto.v2.gd2 import GD2_MODEL, validate_gd2_response  # noqa: E402
from jev_auto.v2.runner import run_v2_recipe  # noqa: E402
from jev_auto.v2.schema import (  # noqa: E402
    DECISION_SINK_KEY,
    GREEN_MAX_BRANCHES,
    GREEN_MAX_QUESTIONS,
    SENTINEL_NEG_KEY,
    SENTINEL_POS_KEY,
    compile_frozen_pack,
)
from jev_auto.v2.user_policy import default_user_policy  # noqa: E402
from tools.recipe_contract_v2 import v2_recipe_problems  # noqa: E402

CHECK_CODE = "a1b2c3"
ANALYTICS_IDS = (
    "analytics.retention-cliff-diagnoser",
    "analytics.packaging-and-topic-scorer",
    "analytics.comment-demand-miner",
    "analytics.next-action-router",
)
# Fragments are joined at runtime so this file passes its own scan.
_FORBIDDEN = re.compile(
    "|".join(
        (
            "qua" + "lixar", "va" + "run", "bhard" + "waj", "accen" + "ture", "honest" + r"\s*di" + "ary",
            r"\bte" + r"al\b", r"\bmi" + r"nt\b", "/Us" + "ers/", "/ho" + "me/", r"\.gem" + "ini",
            r"UC[0-9A-Za-z_-]{22}", r"[\w.+-]+@[\w-]+\.\w+",
        )
    ),
    re.I,
)


def _recipes() -> dict[str, dict]:
    found: dict[str, dict] = {}
    for path in sorted(ANALYTICS_DIR.glob("*.json")):
        recipe = json.loads(path.read_text(encoding="utf-8"))
        found[recipe["id"]] = recipe
    return found


RECIPES = _recipes()


def _certified(recipe: dict) -> dict:
    out = json.loads(json.dumps(recipe))
    out["status"] = "CERTIFIED"
    return out


# ---------------------------------------------------------------- fake GD2 plumbing


def _score(level: int, *, levels: int = 5, peak: float = 0.92) -> dict:
    neighbours = [i for i in (level - 1, level + 1) if 0 <= i < levels]
    probs = {str(i): 0.0 for i in range(levels)}
    probs[str(level)] = peak
    for i in neighbours:
        probs[str(i)] = (1.0 - peak) / len(neighbours)
    expected = sum(int(k) * v for k, v in probs.items())
    return {"type": "score", "score": expected, "probabilities": probs, "confidence": 0.9}


def _choice(recipe: dict, qid: str, candidate: str | None) -> dict:
    """Twin choice answers (forward + reversed) for `candidate`; None selects the sink."""
    pack = compile_frozen_pack(recipe, check_code=CHECK_CODE)
    key_map = pack["key_maps"][qid]
    twin_map = pack["twin_maps"][qid]
    rev_qid = pack["twin_configs"][qid]["rev_qid"]
    fwd_keys = list(pack["compiled_questions"][qid]["criteria"])
    rev_keys = list(pack["compiled_questions"][rev_qid]["criteria"])
    if candidate is None:
        fchoice = rchoice = DECISION_SINK_KEY
    else:
        fchoice = next(k for k, v in key_map.items() if v == candidate)
        rchoice = next(k for k, v in twin_map.items() if v == fchoice)

    def probs(keys: list[str], top_key: str, top_p: float, sink_p: float) -> dict[str, float]:
        if top_key == DECISION_SINK_KEY:
            rest = (1.0 - top_p) / (len(keys) - 1)
            return {k: (top_p if k == top_key else rest) for k in keys}
        rest = (1.0 - top_p - sink_p) / (len(keys) - 2)
        return {k: (top_p if k == top_key else sink_p if k == DECISION_SINK_KEY else rest) for k in keys}

    sink = candidate is None
    return {
        qid: {"type": "choice", "choice": fchoice, "probabilities": probs(fwd_keys, fchoice, 0.80 if sink else 0.72, 0.04)},
        rev_qid: {"type": "choice", "choice": rchoice, "probabilities": probs(rev_keys, rchoice, 0.80 if sink else 0.70, 0.04)},
    }


class FakeGD2:
    def __init__(self, profile: dict) -> None:
        self.profile = profile
        self.calls = 0
        self.media_parts: list | None = None

    def evaluate(self, state, questions, *, media_parts=None, allow_context=False, timeout_seconds=None):
        self.calls += 1
        self.media_parts = list(media_parts) if media_parts else None
        answers: dict = {}
        for qid, question in questions.items():
            if qid == SENTINEL_POS_KEY:
                answers[qid] = {"type": "noul", "noul": 0.99}
            elif qid == SENTINEL_NEG_KEY:
                answers[qid] = {"type": "noul", "noul": 0.01}
            else:
                value = self.profile[qid]
                answers[qid] = value if isinstance(value, dict) else {"type": "noul", "noul": value}
        validated = validate_gd2_response({"answers": answers, "model": GD2_MODEL}, questions)
        return {**validated, "provider": "gemini-decision-2", "elapsed_ms": 1}


def _policy() -> dict:
    pol = default_user_policy()
    pol["enabled"] = True
    pol["media_egress"] = "allow_paid_cloud"
    pol["cloud_providers_enabled"] = ["gemini-decision-2"]
    return pol


def _run(recipe: dict, profile: dict, facts: dict, *, media_parts=None) -> dict:
    return run_v2_recipe(
        recipe,
        {"task": "channel analytics", "note": "judge the supplied evidence only"},
        facts=facts,
        media_parts=media_parts,
        data_classification="public",
        provider="gemini-decision-2",
        policy_override=_policy(),
        gd2_client=FakeGD2(profile),
        check_code=CHECK_CODE,
    )


def _choice_profile(recipe: dict, qid: str, candidate: str | None, base: dict) -> dict:
    profile = dict(base)
    profile.update(_choice(recipe, qid, candidate))
    return profile


# ------------------------------------------------------------- clean baselines

CLIFF_FACTS = {
    "organic_views_ge_200": True,
    "duration_ge_60s": True,
    "paid_traffic_stripped": True,
    "cliff_window_within_budget": True,
}
CLIFF_QUESTIONS = (
    "q_cliff_payoff_delay", "q_cliff_throat_clearing", "q_cliff_visual_static",
    "q_cliff_unzoomed_detail", "q_cliff_vocal_slump", "q_cliff_false_wrapup",
)


def _cliff_profile(**over) -> dict:
    profile = {qid: 0.05 for qid in CLIFF_QUESTIONS}
    profile["q_canary_neg"] = 0.01
    profile.update(over)
    return profile


PACKAGING_FACTS = {
    "browse_impressions_ge_2500": True,
    "power_gate_met_for_split": True,
    "projected_14d_impressions_ge_3500": True,
    "eb_conservative_floor_above_prior": True,
}


def _packaging_profile(**over) -> dict:
    profile = {
        "q_title_curiosity_clear": 0.9,
        "q_thumbnail_title_complement": 0.85,
        "q_topic_broad_appeal": 0.8,
        "q_clickbait_bounce_risk": 0.08,
        "q_packaging_strength": _score(4),
        "q_canary_neg": 0.01,
    }
    profile.update(over)
    return profile


DEMAND_FACTS = {
    "pii_and_links_stripped": True,
    "unique_clean_authors_ge_3": True,
    "sybil_quorum_met": True,
    "demand_score_positive": True,
}


def _demand_base(**over) -> dict:
    profile = {
        "q_unmet_tech_pain": 0.9,
        "q_buying_or_switch_intent": 0.8,
        "q_specificity": _score(3, levels=4),
        "q_inject_guard": 0.02,
        "q_canary_neg": 0.01,
    }
    profile.update(over)
    return profile


ROUTER_FACTS = {
    "has_min_views_floor": True,
    "has_min_impressions_floor": True,
    "ctr_below_channel_eb_floor": True,
    "retention_30s_below_floor": False,
    "demand_quorum_met": False,
}


def _router_base(**over) -> dict:
    profile = {"q_data_mature_enough": 0.9, "q_canary_neg": 0.01}
    profile.update(over)
    return profile


# ------------------------------------------------------------------------ recipes


class AnalyticsRecipeContractTests(unittest.TestCase):
    def test_all_four_recipes_are_present(self):
        self.assertEqual(tuple(sorted(RECIPES)), tuple(sorted(ANALYTICS_IDS)))
        for rid in ANALYTICS_IDS:
            self.assertEqual(RECIPES[rid]["pack"], "analytics")
            self.assertEqual(RECIPES[rid]["schema_version"], "adl.recipe.v2")

    def test_every_recipe_passes_public_contract(self):
        for rid, recipe in RECIPES.items():
            with self.subTest(recipe=rid):
                self.assertEqual(v2_recipe_problems(recipe, public_repo=True), [])

    def test_green_envelope_and_normal_form(self):
        for rid, recipe in RECIPES.items():
            with self.subTest(recipe=rid):
                pack = compile_frozen_pack(recipe, check_code=CHECK_CODE)
                env = pack["envelope"]
                self.assertTrue(env["in_green_envelope"], env)
                self.assertLessEqual(env["num_questions"], GREEN_MAX_QUESTIONS)
                self.assertLessEqual(env["num_questions"], 32)
                self.assertLessEqual(env["num_branches"], GREEN_MAX_BRANCHES)
                self.assertLessEqual(env["num_branches"], 160)
                kinds = [r["kind"] for r in pack["normal_form_rules"]]
                self.assertIn("restrain", kinds)
                self.assertIn("release", kinds)
                self.assertLess(max(i for i, k in enumerate(kinds) if k == "restrain"), kinds.index("release"))
                self.assertEqual([r["kind"] for r in recipe["rules"]], kinds)
                self.assertIn("q_canary_neg", recipe["questions"])
                self.assertEqual(recipe["questions"]["q_canary_neg"]["type"], "noul")

    def test_no_private_or_personal_strings(self):
        for rid, recipe in RECIPES.items():
            with self.subTest(recipe=rid):
                self.assertIsNone(_FORBIDDEN.search(json.dumps(recipe)))
        for path in sorted(ANALYTICS_DIR.glob("*.json")):
            with self.subTest(file=path.name):
                self.assertIsNone(_FORBIDDEN.search(path.read_text(encoding="utf-8")))
        self.assertIsNone(_FORBIDDEN.search(ANALYTICS_SRC.read_text(encoding="utf-8")))

    def test_declared_actions_and_high_impact(self):
        expected = {
            "analytics.retention-cliff-diagnoser": (
                ["fix_opening_payoff", "trim_throat_clearing", "add_visual_motion", "zoom_detail_view",
                 "fix_vocal_pacing", "remove_false_wrapup", "advisory_wait_for_views", "verify", "abstain"],
                ["fix_opening_payoff", "trim_throat_clearing"],
            ),
            "analytics.packaging-and-topic-scorer": (
                ["ship_slot_1_100pct", "run_2arm_test", "rework_packaging", "advisory_insufficient_impressions",
                 "verify", "abstain"],
                ["ship_slot_1_100pct", "run_2arm_test"],
            ),
            "analytics.comment-demand-miner": (
                ["deep_tutorial", "benchmark_teardown", "short_overview", "reject_low_quorum",
                 "quarantine_injection", "verify", "abstain"],
                ["deep_tutorial", "benchmark_teardown"],
            ),
            "analytics.next-action-router": (
                ["fix_packaging", "fix_opening", "make_sequel", "wait_for_data", "refresh_old_video", "verify", "abstain"],
                ["fix_packaging", "refresh_old_video"],
            ),
        }
        for rid, (allowed, high) in expected.items():
            with self.subTest(recipe=rid):
                self.assertEqual(RECIPES[rid]["allowed_actions"], allowed)
                self.assertEqual(RECIPES[rid]["high_impact_actions"], high)

    def test_question_inventories(self):
        qs = RECIPES["analytics.retention-cliff-diagnoser"]["questions"]
        self.assertEqual(set(qs), set(CLIFF_QUESTIONS) | {"q_canary_neg"})
        self.assertTrue(all(q["type"] == "noul" for q in qs.values()))

        qs = RECIPES["analytics.packaging-and-topic-scorer"]["questions"]
        self.assertEqual(
            {k for k, v in qs.items() if v["type"] == "noul"},
            {"q_title_curiosity_clear", "q_thumbnail_title_complement", "q_topic_broad_appeal",
             "q_clickbait_bounce_risk", "q_canary_neg"},
        )
        self.assertEqual(qs["q_packaging_strength"]["type"], "score")
        self.assertEqual(len(qs["q_packaging_strength"]["criteria"]), 5)

        qs = RECIPES["analytics.comment-demand-miner"]["questions"]
        self.assertEqual(
            set(qs),
            {"q_unmet_tech_pain", "q_buying_or_switch_intent", "q_format_fit", "q_specificity",
             "q_inject_guard", "q_canary_neg"},
        )
        fit = qs["q_format_fit"]
        self.assertEqual(fit["type"], "choice")
        self.assertTrue(fit["dual_order"])
        self.assertTrue(fit["include_sink"])
        self.assertEqual(set(fit["criteria"]), {"deep_tutorial", "benchmark_teardown", "short_overview"})
        self.assertEqual(qs["q_specificity"]["type"], "score")
        self.assertEqual(len(qs["q_specificity"]["criteria"]), 4)

        qs = RECIPES["analytics.next-action-router"]["questions"]
        self.assertEqual(set(qs), {"q_next_action", "q_data_mature_enough", "q_canary_neg"})
        nxt = qs["q_next_action"]
        self.assertTrue(nxt["dual_order"] and nxt["include_sink"])
        self.assertEqual(
            set(nxt["criteria"]),
            {"fix_packaging", "fix_opening", "make_sequel", "wait_for_data", "refresh_old_video"},
        )

    def test_deterministic_fact_inventory(self):
        def facts_used(node, found):
            if isinstance(node, dict):
                if "fact" in node:
                    found.add(node["fact"])
                for v in node.values():
                    facts_used(v, found)
            elif isinstance(node, list):
                for v in node:
                    facts_used(v, found)
            return found

        expected = {
            "analytics.retention-cliff-diagnoser": set(CLIFF_FACTS),
            "analytics.packaging-and-topic-scorer": set(PACKAGING_FACTS),
            "analytics.comment-demand-miner": set(DEMAND_FACTS),
            "analytics.next-action-router": set(ROUTER_FACTS),
        }
        for rid, facts in expected.items():
            with self.subTest(recipe=rid):
                self.assertEqual(facts_used(RECIPES[rid]["rules"], set()), facts)


# ------------------------------------------------------------------------- math


def _textbook_wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    denom = 1 + z * z / n
    return ((centre - spread) / denom, (centre + spread) / denom)


class FloorTests(unittest.TestCase):
    def test_floors_met_is_not_advisory(self):
        res = check_analytics_floors(organic_browse_impressions=2500, organic_views=200, duration_seconds=60.0)
        self.assertTrue(res["browse_impressions_ge_2500"])
        self.assertTrue(res["organic_views_ge_200"])
        self.assertTrue(res["duration_ge_60s"])
        self.assertFalse(res["advisory_only"])
        self.assertTrue(res["has_min_impressions_floor"] and res["has_min_views_floor"])
        self.assertIsNone(res["ctr_wilson_95"])

    def test_each_floor_miss_forces_advisory(self):
        cases = (
            (dict(organic_browse_impressions=2499, organic_views=500, duration_seconds=90), "browse_impressions_ge_2500"),
            (dict(organic_browse_impressions=9000, organic_views=199, duration_seconds=90), "organic_views_ge_200"),
            (dict(organic_browse_impressions=9000, organic_views=500, duration_seconds=59.9), "duration_ge_60s"),
        )
        for kwargs, failed in cases:
            with self.subTest(failed=failed):
                res = check_analytics_floors(**kwargs)
                self.assertFalse(res[failed])
                self.assertTrue(res["advisory_only"])

    def test_wilson_intervals_match_textbook_formula(self):
        res = check_analytics_floors(
            organic_browse_impressions=2500, organic_views=200, duration_seconds=120.0, clicks=75, retained_30s=120
        )
        lo, hi = _textbook_wilson(75, 2500)
        self.assertAlmostEqual(res["ctr_wilson_95"]["low"], lo, places=12)
        self.assertAlmostEqual(res["ctr_wilson_95"]["high"], hi, places=12)
        lo, hi = _textbook_wilson(120, 200)
        self.assertAlmostEqual(res["retention_30s_wilson_95"]["low"], lo, places=12)
        self.assertAlmostEqual(res["retention_30s_wilson_95"]["high"], hi, places=12)
        zero = check_analytics_floors(organic_browse_impressions=2500, organic_views=200, duration_seconds=90.0, clicks=0)
        self.assertEqual(zero["ctr_wilson_95"]["low"], 0.0)
        self.assertAlmostEqual(zero["ctr_wilson_95"]["high"], 1.959963984540054**2 / (2500 + 1.959963984540054**2), places=12)

    def test_bad_inputs_fail_closed(self):
        for kwargs in (
            dict(organic_browse_impressions=-1, organic_views=1, duration_seconds=1),
            dict(organic_browse_impressions=True, organic_views=1, duration_seconds=1),
            dict(organic_browse_impressions=10, organic_views=1, duration_seconds=float("nan")),
            dict(organic_browse_impressions=10, organic_views=1, duration_seconds=1, clicks=11),
            dict(organic_browse_impressions=10, organic_views=1, duration_seconds=1, retained_30s=2),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(AutoError):
                check_analytics_floors(**kwargs)


class OrganicTrafficTests(unittest.TestCase):
    def test_paid_sources_are_stripped(self):
        rows = [
            {"source": "Browse features", "views": 120, "browse_impressions": 3000},
            {"source": "Suggested videos", "views": 80, "browse_impressions": 0},
            {"source": "Paid ads", "views": 5000, "browse_impressions": 90000},
            {"source": "Promote", "views": 700},
            {"source": "Google Ads", "views": 40},
            {"source": "YT_ADVERTISING", "views": 30},
            {"source": "Sponsored placement", "views": 20},
            {"source": "Search", "views": 10, "is_paid": True},
        ]
        res = filter_organic_traffic(rows)
        self.assertEqual(res["organic_views"], 200)
        self.assertEqual(res["organic_browse_impressions"], 3000)
        self.assertEqual(res["stripped_paid_views"], 5000 + 700 + 40 + 30 + 20 + 10)
        self.assertEqual(res["stripped_paid_browse_impressions"], 90000)
        self.assertEqual(res["stripped_rows"], 6)
        self.assertIs(res["paid_traffic_stripped"], True)

    def test_words_that_merely_contain_ad_are_organic(self):
        rows = [{"source": "Playlist heading", "views": 10}, {"source": "Adventure channel page", "views": 5}]
        res = filter_organic_traffic(rows)
        self.assertEqual(res["organic_views"], 15)
        self.assertEqual(res["stripped_rows"], 0)

    def test_organic_totals_feed_the_floors(self):
        res = filter_organic_traffic(
            [{"source": "Browse", "views": 199, "browse_impressions": 2600}, {"source": "Ads", "views": 9000}]
        )
        floors = check_analytics_floors(
            organic_browse_impressions=res["organic_browse_impressions"], organic_views=res["organic_views"], duration_seconds=100
        )
        self.assertTrue(floors["browse_impressions_ge_2500"])
        self.assertFalse(floors["organic_views_ge_200"])
        self.assertTrue(floors["advisory_only"])

    def test_malformed_rows_raise(self):
        for rows in ("paid", [None], [{"source": "x", "views": -1}], [{"source": "x", "views": 1.5}]):
            with self.subTest(rows=rows), self.assertRaises(AutoError):
                filter_organic_traffic(rows)  # type: ignore[arg-type]


class CliffPartTests(unittest.TestCase):
    def test_window_is_cliff_minus_10_to_plus_5(self):
        res = build_retention_cliff_part(
            file_uri="gs://bucket/clip.mp4", cliff_start_s=37.0, cliff_end_s=44.0, duration_seconds=600.0
        )
        self.assertEqual(len(res["parts"]), 1)
        part = res["parts"][0]
        self.assertEqual(part["type"], "video")
        self.assertEqual(part["resolution"], "high")
        proc = part["processing"]
        self.assertEqual(proc["type"], "static")
        self.assertEqual((proc["start_offset"], proc["end_offset"]), ("27s", "49s"))
        self.assertEqual(proc["fps"], 2.0)
        self.assertEqual(res["window"]["seconds"], 22.0)
        self.assertTrue(res["budget"]["within_budget"])
        self.assertLessEqual(res["budget"]["estimated_tokens"], res["budget"]["limit"])
        self.assertTrue(res["cliff_window_within_budget"])

    def test_window_is_clamped_to_the_video(self):
        res = build_retention_cliff_part(
            file_uri="gs://bucket/clip.mp4", cliff_start_s=4.0, cliff_end_s=28.0, duration_seconds=30.0
        )
        proc = res["parts"][0]["processing"]
        self.assertEqual((proc["start_offset"], proc["end_offset"]), ("0s", "30s"))

    def test_fractional_offsets_are_exact(self):
        res = build_retention_cliff_part(
            file_uri="gs://bucket/clip.mp4", cliff_start_s=40.25, cliff_end_s=41.5, duration_seconds=300.0
        )
        proc = res["parts"][0]["processing"]
        self.assertEqual((proc["start_offset"], proc["end_offset"]), ("30.25s", "46.5s"))

    def test_local_path_is_validated_and_resolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.mp4"
            clip.write_bytes(b"\x00")
            res = build_retention_cliff_part(path=clip, cliff_start_s=20, cliff_end_s=30, duration_seconds=100)
            self.assertEqual(Path(res["parts"][0]["uri"]).name, "clip.mp4")
            with self.assertRaises(AutoError):
                build_retention_cliff_part(path=Path(tmp) / "missing.mp4", cliff_start_s=20, cliff_end_s=30, duration_seconds=100)

    def test_budget_overrun_and_bad_windows_fail_closed(self):
        with self.assertRaises(AutoError) as ctx:
            build_retention_cliff_part(file_uri="gs://b/c.mp4", cliff_start_s=20, cliff_end_s=900, duration_seconds=1000)
        self.assertEqual(str(ctx.exception), "MEDIA_TOKEN_BUDGET_EXCEEDED")
        with self.assertRaises(AutoError):
            build_retention_cliff_part(file_uri="gs://b/c.mp4", cliff_start_s=20, cliff_end_s=30, duration_seconds=100, max_tokens=1000)
        for kwargs in (
            dict(cliff_start_s=30, cliff_end_s=30, duration_seconds=100),
            dict(cliff_start_s=40, cliff_end_s=30, duration_seconds=100),
            dict(cliff_start_s=120, cliff_end_s=130, duration_seconds=100),
            dict(cliff_start_s=-1, cliff_end_s=30, duration_seconds=100),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(AutoError):
                build_retention_cliff_part(file_uri="gs://b/c.mp4", **kwargs)
        with self.assertRaises(AutoError):
            build_retention_cliff_part(cliff_start_s=1, cliff_end_s=2, duration_seconds=10)


class PowerGateTests(unittest.TestCase):
    def test_reference_points_at_plus_50_percent(self):
        res = watch_time_share_power_gate(baseline_ctr=0.02, relative_lift=0.50, projected_14d_impressions=50_000)
        self.assertEqual(res["n_arm_ctr"], 3826)
        self.assertEqual(res["total_2arm_ctr"], 7652)
        self.assertEqual(res["n_arm_wts_exact_inflation"], 7731)
        self.assertEqual(res["n_arm_wts"], math.ceil(2.02 * 3826))
        self.assertAlmostEqual(res["n_arm_wts"], 7731, delta=3)
        self.assertAlmostEqual(res["total_2arm_wts"], 15462, delta=6)
        self.assertEqual(res["recommended_action"], "run_2arm_test")

    def test_reference_points_at_plus_75_percent(self):
        res = watch_time_share_power_gate(baseline_ctr=0.02, relative_lift=0.75, projected_14d_impressions=50_000)
        self.assertEqual(res["n_arm_ctr"], 1865)
        self.assertEqual(res["total_2arm_ctr"], 3730)
        self.assertEqual(res["n_arm_wts_exact_inflation"], 3769)
        self.assertAlmostEqual(res["n_arm_wts"], 3769, delta=2)
        self.assertAlmostEqual(res["total_2arm_wts"], 7538, delta=4)
        self.assertEqual(res["recommended_action"], "run_2arm_test")

    def test_skip_split_below_3500_impressions(self):
        res = watch_time_share_power_gate(baseline_ctr=0.02, relative_lift=0.75, projected_14d_impressions=3499)
        self.assertFalse(res["projected_14d_impressions_ge_3500"])
        self.assertEqual(res["recommended_action"], "ship_slot_1_100pct")
        edge = watch_time_share_power_gate(baseline_ctr=0.02, relative_lift=0.75, projected_14d_impressions=3730)
        self.assertTrue(edge["projected_14d_impressions_ge_3500"])
        self.assertTrue(edge["power_gate_met_for_split"])
        self.assertEqual(edge["recommended_action"], "run_2arm_test")

    def test_skip_split_when_both_arms_cannot_be_filled(self):
        # 5,000 clears the 3,500 floor but cannot fill two arms of 3,826.
        res = watch_time_share_power_gate(baseline_ctr=0.02, relative_lift=0.50, projected_14d_impressions=5000)
        self.assertTrue(res["projected_14d_impressions_ge_3500"])
        self.assertFalse(res["power_gate_met_for_split"])
        self.assertEqual(res["recommended_action"], "ship_slot_1_100pct")

    def test_stricter_alpha_and_power_need_more_impressions(self):
        base = watch_time_share_power_gate(baseline_ctr=0.02, relative_lift=0.5, projected_14d_impressions=10**6)
        strict = watch_time_share_power_gate(
            baseline_ctr=0.02, relative_lift=0.5, projected_14d_impressions=10**6, alpha=0.01, power=0.9
        )
        self.assertGreater(strict["n_arm_ctr"], base["n_arm_ctr"])

    def test_bad_inputs_raise(self):
        for kwargs in (
            dict(baseline_ctr=0.0, relative_lift=0.5, projected_14d_impressions=1),
            dict(baseline_ctr=1.0, relative_lift=0.5, projected_14d_impressions=1),
            dict(baseline_ctr=0.02, relative_lift=0.0, projected_14d_impressions=1),
            dict(baseline_ctr=0.6, relative_lift=0.9, projected_14d_impressions=1),
            dict(baseline_ctr=0.02, relative_lift=0.5, projected_14d_impressions=-5),
            dict(baseline_ctr=0.02, relative_lift=0.5, projected_14d_impressions=10, alpha=0.0),
            dict(baseline_ctr=0.02, relative_lift=0.5, projected_14d_impressions=10, power=1.0),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(AutoError):
                watch_time_share_power_gate(**kwargs)


class EmpiricalBayesTests(unittest.TestCase):
    def test_cold_start_shrinkage_reorders_small_sample(self):
        small = empirical_bayes_beta_binomial(3, 50)
        large = empirical_bayes_beta_binomial(65, 2500)
        self.assertEqual((small["alpha0"], small["beta0"]), (10.0, 490.0))
        self.assertEqual((small["alpha_post"], small["beta_post"]), (13.0, 537.0))
        self.assertAlmostEqual(small["posterior_mean"], 13 / 550, places=12)
        self.assertEqual(round(small["posterior_mean"] * 100, 2), 2.36)
        self.assertAlmostEqual(large["posterior_mean"], 75 / 3000, places=12)
        self.assertEqual(round(large["posterior_mean"] * 100, 2), 2.50)
        self.assertGreater(small["raw_rate"], large["raw_rate"])
        self.assertLess(small["posterior_mean"], large["posterior_mean"])
        self.assertLess(small["conservative_floor"], large["conservative_floor"])

    def test_credible_interval_and_floor_ordering(self):
        res = empirical_bayes_beta_binomial(65, 2500)
        self.assertLess(res["ci_95_low"], res["conservative_floor"])
        self.assertLess(res["conservative_floor"], res["posterior_mean"])
        self.assertLess(res["posterior_mean"], res["ci_95_high"])
        self.assertLess(res["ci_95_low"], 0.02)
        self.assertGreater(res["ci_95_high"], 0.02)
        self.assertAlmostEqual(res["weight_on_data"], 2500 / 3000, places=12)

    def test_no_data_returns_the_prior(self):
        res = empirical_bayes_beta_binomial(0, 0)
        self.assertAlmostEqual(res["posterior_mean"], 0.02, places=12)
        self.assertEqual(res["weight_on_data"], 0.0)
        self.assertFalse(res["eb_conservative_floor_above_prior"])

    def test_floor_above_prior_flag(self):
        strong = empirical_bayes_beta_binomial(200, 4000)  # 5% on a large sample
        self.assertTrue(strong["eb_conservative_floor_above_prior"])
        self.assertGreater(strong["conservative_floor"], 0.02)

    def test_invalid_inputs_raise(self):
        for args, kwargs in (
            ((5, 3), {}),
            ((-1, 3), {}),
            ((1, 3), {"prior_mean": 0.0}),
            ((1, 3), {"prior_mean": 1.0}),
            ((1, 3), {"prior_strength": 0.0}),
            ((1, 3), {"lower_quantile": 0.5}),
        ):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(AutoError):
                empirical_bayes_beta_binomial(*args, **kwargs)

    def test_fit_prior_defaults_with_too_little_data(self):
        res = fit_eb_prior([(3, 50), (2, 40)])
        self.assertEqual(res["source"], "default")
        self.assertEqual((res["prior_mean"], res["prior_strength"]), (0.020, 500.0))
        self.assertEqual((res["alpha0"], res["beta0"]), (10.0, 490.0))

    def test_fit_prior_tracks_dispersion(self):
        tight = [(20, 1000), (21, 1000), (19, 1000), (20, 1000), (22, 1000), (18, 1000)]
        wide = [(5, 1000), (50, 1000), (10, 1000), (60, 1000), (2, 1000), (40, 1000)]
        t = fit_eb_prior(tight)
        w = fit_eb_prior(wide)
        self.assertEqual(t["source"], "fitted")
        self.assertAlmostEqual(t["prior_mean"], 120 / 6000, places=12)
        self.assertEqual(t["prior_strength"], 5000.0)  # almost no extra dispersion: clamped high
        self.assertTrue(t["clamped"])
        self.assertLess(w["prior_strength"], t["prior_strength"])
        self.assertGreaterEqual(w["prior_strength"], 50.0)
        self.assertAlmostEqual(w["alpha0"] + w["beta0"], w["prior_strength"], places=9)

    def test_fit_prior_recovers_strength_from_balanced_dispersion(self):
        # Rates spread symmetrically around 3% with sd matching M ~ 300 at n=2000 each.
        mu, strength, n = 0.03, 300.0, 2000
        sd = math.sqrt(mu * (1 - mu) / n * (1 + (n - 1) / (strength + 1)))
        obs = [(round(n * (mu + sd * z)), n) for z in (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5, -0.25, 0.25)]
        res = fit_eb_prior(obs)
        self.assertAlmostEqual(res["prior_mean"], mu, delta=0.002)
        self.assertGreater(res["prior_strength"], 100.0)
        self.assertLess(res["prior_strength"], 1500.0)

    def test_fit_prior_feeds_posterior(self):
        prior = fit_eb_prior([(60, 3000), (45, 2500), (70, 3200), (30, 1500)])
        res = empirical_bayes_beta_binomial(3, 50, prior_mean=prior["prior_mean"], prior_strength=prior["prior_strength"])
        self.assertLess(res["posterior_mean"], 3 / 50)
        self.assertGreater(res["posterior_mean"], prior["prior_mean"])


class CommentSanitizeTests(unittest.TestCase):
    def test_strips_urls_emails_phones_and_handles(self):
        raw = (
            "Great topic! Mail me at someone.name+tag@example.com or call +1 (555) 123-4567. "
            "See https://example.com/path?q=1 and www.example.org/page, also example.io/x. "
            "Thanks @some_user and @another.one for the idea."
        )
        out = sanitize_comment_text(raw)
        for banned in ("@", "http", "www", "example", "555", "123-4567"):
            self.assertNotIn(banned, out)
        self.assertIn("Great topic!", out)
        self.assertIn("for the idea.", out)

    def test_keeps_ordinary_numbers_and_collapses_space(self):
        out = sanitize_comment_text("I need a   15 minute build\u200b with 3 GPUs\n\nplease")
        self.assertEqual(out, "I need a 15 minute build with 3 GPUs please")

    def test_non_string_raises(self):
        with self.assertRaises(AutoError):
            sanitize_comment_text(None)  # type: ignore[arg-type]


def _comment(author: str, *, pain=0.9, buying=0.8, fmt="deep_tutorial", spec=2.0, likes=10, inject=0.02, text="I need this") -> dict:
    return {"author_id": author, "text": text, "likes": likes, "pain": pain, "buying": buying,
            "format": fmt, "specificity": spec, "inject_prob": inject}


class SybilDemandTests(unittest.TestCase):
    def test_signal_formula_and_sum_over_authors(self):
        rows = [
            _comment("a", fmt="deep_tutorial", spec=3.0, likes=30),
            _comment("b", fmt="benchmark_teardown", spec=0.0, likes=0),
            _comment("c", fmt="short_overview", spec=1.5, likes=4),
        ]
        res = score_comment_demand_sybil_resistant(rows)
        expected = (
            0.9 * 0.8 * 1.0 * 2.0 * math.log(32.0)
            + 0.9 * 0.8 * 0.85 * 1.0 * math.log(2.0)
            + 0.9 * 0.8 * 0.25 * 1.5 * math.log(6.0)
        )
        self.assertAlmostEqual(res["demand_score"], expected, places=12)
        self.assertTrue(res["sybil_quorum_met"])
        self.assertEqual(res["unique_clean_authors"], 3)
        self.assertTrue(res["demand_score_positive"])
        self.assertTrue(res["unique_clean_authors_ge_3"])
        self.assertIs(res["pii_and_links_stripped"], True)

    def test_format_weights_table(self):
        self.assertEqual(
            FORMAT_WEIGHTS,
            {"deep_tutorial": 1.0, "15m_build_tutorial": 1.0, "benchmark_teardown": 0.85, "short_overview": 0.25, "zz_sink": 0.0},
        )

    def test_ten_spam_comments_from_one_author_score_zero(self):
        rows = [_comment("sock", likes=10_000, text=f"please build it {i}") for i in range(10)]
        res = score_comment_demand_sybil_resistant(rows)
        self.assertEqual(res["demand_score"], 0.0)
        self.assertFalse(res["sybil_quorum_met"])
        self.assertEqual(res["unique_clean_authors"], 1)
        self.assertFalse(res["demand_score_positive"])

    def test_two_authors_is_below_quorum(self):
        res = score_comment_demand_sybil_resistant([_comment("a"), _comment("b"), _comment("a", likes=500)])
        self.assertEqual(res["demand_score"], 0.0)
        self.assertFalse(res["sybil_quorum_met"])

    def test_author_ids_are_case_and_space_normalised(self):
        rows = [_comment("Alice"), _comment(" alice "), _comment("ALICE\u200b"), _comment("bob")]
        res = score_comment_demand_sybil_resistant(rows)
        self.assertEqual(res["unique_clean_authors"], 2)
        self.assertEqual(res["demand_score"], 0.0)

    def test_three_clean_authors_score_positive_and_one_vote_each(self):
        rows = [_comment("a", likes=0), _comment("b", likes=0), _comment("c", likes=0)]
        base = score_comment_demand_sybil_resistant(rows)
        self.assertGreater(base["demand_score"], 0.0)
        # A flood of weaker comments from author "a" must not change the score.
        flooded = rows + [_comment("a", pain=0.2, likes=0) for _ in range(20)]
        self.assertAlmostEqual(score_comment_demand_sybil_resistant(flooded)["demand_score"], base["demand_score"], places=12)
        # A stronger comment from the same author replaces, not adds to, their vote.
        louder = rows + [_comment("a", likes=1000)]
        res = score_comment_demand_sybil_resistant(louder)
        expected_a = 0.9 * 0.8 * 1.0 * (1 + 2.0 / 3.0) * math.log(1002.0)
        expected_other = 2 * (0.9 * 0.8 * 1.0 * (1 + 2.0 / 3.0) * math.log(2.0))
        self.assertAlmostEqual(res["demand_score"], expected_a + expected_other, places=12)

    def test_injection_probability_is_excluded_at_threshold(self):
        rows = [_comment("a"), _comment("b"), _comment("c"), _comment("d", inject=0.10), _comment("e", inject=0.95)]
        res = score_comment_demand_sybil_resistant(rows)
        self.assertEqual(res["excluded_injection"], 2)
        self.assertEqual(res["unique_clean_authors"], 3)
        self.assertTrue(res["sybil_quorum_met"])
        # With one clean author turned hostile the quorum collapses.
        rows[2] = _comment("c", inject=0.10)
        res = score_comment_demand_sybil_resistant(rows)
        self.assertEqual(res["excluded_injection"], 3)
        self.assertEqual(res["demand_score"], 0.0)
        self.assertFalse(res["sybil_quorum_met"])

    def test_zero_signal_authors_do_not_pad_the_quorum(self):
        rows = [_comment("a"), _comment("b", buying=0.0), _comment("c", fmt="zz_sink")]
        res = score_comment_demand_sybil_resistant(rows)
        self.assertEqual(res["unique_clean_authors"], 3)
        self.assertEqual(res["unique_signal_authors"], 1)
        self.assertFalse(res["sybil_quorum_met"])
        self.assertEqual(res["demand_score"], 0.0)

    def test_malformed_comments_fail_closed(self):
        good = [_comment("a"), _comment("b"), _comment("c")]
        bad_rows = [
            {**_comment("x"), "inject_prob": None},
            {k: v for k, v in _comment("x").items() if k != "inject_prob"},
            {**_comment("x"), "pain": 1.5},
            {**_comment("x"), "specificity": 4.0},
            {**_comment("x"), "author_id": ""},
            {**_comment("x"), "likes": True},
        ]
        res = score_comment_demand_sybil_resistant(good + bad_rows)
        self.assertEqual(res["excluded_malformed"], len(bad_rows))
        self.assertEqual(res["unique_clean_authors"], 3)
        with self.assertRaises(AutoError):
            score_comment_demand_sybil_resistant([None])  # type: ignore[list-item]

    def test_output_never_contains_raw_author_ids_or_pii(self):
        rows = [
            _comment("alice@example.com", text="mail me at alice@example.com or see https://example.com/x"),
            _comment("bob", text="call +1 555 123 4567"),
            _comment("carol", text="ping @someone"),
        ]
        res = score_comment_demand_sybil_resistant(rows)
        blob = json.dumps(res)
        for banned in ("alice", "example", "555", "@", "http"):
            self.assertNotIn(banned, blob)
        self.assertTrue(res["sybil_quorum_met"])


# ------------------------------------------------------------------ end to end


class RunV2RecipeTests(unittest.TestCase):
    def test_retention_cliff_diagnoser(self):
        recipe = _certified(RECIPES["analytics.retention-cliff-diagnoser"])
        cases = (
            ({"q_cliff_payoff_delay": 0.92}, "fix_opening_payoff", "release_cliff_payoff_delay"),
            ({"q_cliff_throat_clearing": 0.88}, "trim_throat_clearing", "release_cliff_throat_clearing"),
            ({"q_cliff_false_wrapup": 0.81}, "remove_false_wrapup", "release_cliff_false_wrapup"),
            ({"q_cliff_visual_static": 0.8}, "add_visual_motion", "release_cliff_visual_static"),
            ({"q_cliff_unzoomed_detail": 0.77}, "zoom_detail_view", "release_cliff_unzoomed_detail"),
            ({"q_cliff_vocal_slump": 0.9}, "fix_vocal_pacing", "release_cliff_vocal_slump"),
            # Co-occurring hypotheses: the first in priority order wins.
            ({"q_cliff_payoff_delay": 0.9, "q_cliff_vocal_slump": 0.95}, "fix_opening_payoff", "release_cliff_payoff_delay"),
            ({"q_cliff_visual_static": 0.9, "q_cliff_vocal_slump": 0.95}, "add_visual_motion", "release_cliff_visual_static"),
            # Nothing above 0.7: fall back to verify.
            ({"q_cliff_payoff_delay": 0.55}, "verify", "release_fallback_verify"),
        )
        for over, action, rule_id in cases:
            with self.subTest(over=over):
                out = _run(recipe, _cliff_profile(**over), CLIFF_FACTS)
                self.assertEqual(out["status"], "DECIDED")
                self.assertEqual(out["action"], action)
                self.assertEqual(out["matched_rule_id"], rule_id)
                self.assertFalse(out["execution_authorized"])

    def test_retention_cliff_floors_and_canary(self):
        recipe = _certified(RECIPES["analytics.retention-cliff-diagnoser"])
        for fact in ("organic_views_ge_200", "duration_ge_60s", "paid_traffic_stripped"):
            with self.subTest(fact=fact):
                out = _run(recipe, _cliff_profile(q_cliff_payoff_delay=0.95), {**CLIFF_FACTS, fact: False})
                self.assertEqual(out["action"], "advisory_wait_for_views")
        out = _run(recipe, _cliff_profile(q_cliff_payoff_delay=0.95), {**CLIFF_FACTS, "cliff_window_within_budget": False})
        self.assertEqual(out["action"], "abstain")
        # A fact that was never supplied is unknown, and unknown restrains.
        missing = {k: v for k, v in CLIFF_FACTS.items() if k != "organic_views_ge_200"}
        out = _run(recipe, _cliff_profile(q_cliff_payoff_delay=0.95), missing)
        self.assertEqual(out["action"], "advisory_wait_for_views")
        out = _run(recipe, _cliff_profile(q_cliff_payoff_delay=0.95, q_canary_neg=0.9), CLIFF_FACTS)
        self.assertEqual(out["action"], "abstain")
        self.assertEqual(out["matched_rule_id"], "restrain_canary")

    def test_uncertified_recipe_never_releases(self):
        recipe = RECIPES["analytics.retention-cliff-diagnoser"]
        out = _run(recipe, _cliff_profile(q_cliff_payoff_delay=0.95), CLIFF_FACTS)
        self.assertEqual(out["status"], "CAPPED_UNCERTIFIED")
        self.assertEqual(out["raw_action"], "fix_opening_payoff")
        self.assertEqual(out["action"], "verify")
        self.assertTrue(out["capped_by_calibration"])

    def test_retention_cliff_runs_with_a_real_slice(self):
        recipe = _certified(RECIPES["analytics.retention-cliff-diagnoser"])
        sliced = build_retention_cliff_part(file_uri="gs://bucket/clip.mp4", cliff_start_s=37, cliff_end_s=44, duration_seconds=600)
        client = FakeGD2(_cliff_profile(q_cliff_throat_clearing=0.9))
        out = run_v2_recipe(
            recipe,
            {"task": "retention cliff"},
            facts={**CLIFF_FACTS, "cliff_window_within_budget": sliced["cliff_window_within_budget"]},
            media_parts=sliced["parts"],
            media_metadata={"videos": [{"clip_seconds": sliced["window"]["seconds"], "fps": 2.0, "resolution": "high"}]},
            data_classification="public",
            provider="gemini-decision-2",
            policy_override=_policy(),
            gd2_client=client,
            check_code=CHECK_CODE,
        )
        self.assertEqual(out["action"], "trim_throat_clearing")
        self.assertEqual(client.media_parts[0]["processing"]["start_offset"], "27s")
        self.assertEqual(client.media_parts[0]["processing"]["end_offset"], "49s")

    def test_packaging_and_topic_scorer(self):
        recipe = _certified(RECIPES["analytics.packaging-and-topic-scorer"])
        out = _run(recipe, _packaging_profile(), PACKAGING_FACTS)
        self.assertEqual((out["action"], out["matched_rule_id"]), ("run_2arm_test", "release_run_2arm_test"))

        underpowered = {**PACKAGING_FACTS, "projected_14d_impressions_ge_3500": False, "power_gate_met_for_split": False}
        out = _run(recipe, _packaging_profile(), underpowered)
        self.assertEqual((out["action"], out["matched_rule_id"]), ("ship_slot_1_100pct", "release_ship_slot_1"))
        # Projected 3,500+ but too few to fill both arms also ships.
        out = _run(recipe, _packaging_profile(), {**PACKAGING_FACTS, "power_gate_met_for_split": False})
        self.assertEqual(out["action"], "ship_slot_1_100pct")
        # Underpowered with no statistical edge and only a middling judgement: do not ship.
        weak_evidence = {**underpowered, "eb_conservative_floor_above_prior": False}
        out = _run(recipe, _packaging_profile(q_packaging_strength=_score(3)), weak_evidence)
        self.assertEqual(out["action"], "verify")
        out = _run(recipe, _packaging_profile(q_packaging_strength=_score(4)), weak_evidence)
        self.assertEqual(out["action"], "ship_slot_1_100pct")

        out = _run(recipe, _packaging_profile(), {**PACKAGING_FACTS, "browse_impressions_ge_2500": False})
        self.assertEqual(out["action"], "advisory_insufficient_impressions")
        for over in (
            {"q_clickbait_bounce_risk": 0.8},
            {"q_title_curiosity_clear": 0.2},
            {"q_thumbnail_title_complement": 0.2},
            {"q_packaging_strength": _score(1)},
        ):
            with self.subTest(over=over):
                out = _run(recipe, _packaging_profile(**over), PACKAGING_FACTS)
                self.assertEqual(out["action"], "rework_packaging")
        out = _run(recipe, _packaging_profile(q_topic_broad_appeal=0.2), PACKAGING_FACTS)
        self.assertEqual(out["action"], "verify")
        out = _run(recipe, _packaging_profile(q_canary_neg=0.9), PACKAGING_FACTS)
        self.assertEqual(out["action"], "abstain")

    def test_packaging_facts_from_python_helpers(self):
        eb = empirical_bayes_beta_binomial(200, 4000)
        gate = watch_time_share_power_gate(baseline_ctr=0.02, relative_lift=0.5, projected_14d_impressions=20_000)
        floors = check_analytics_floors(organic_browse_impressions=4000, organic_views=300, duration_seconds=300)
        facts = {
            "browse_impressions_ge_2500": floors["browse_impressions_ge_2500"],
            "power_gate_met_for_split": gate["power_gate_met_for_split"],
            "projected_14d_impressions_ge_3500": gate["projected_14d_impressions_ge_3500"],
            "eb_conservative_floor_above_prior": eb["eb_conservative_floor_above_prior"],
        }
        self.assertEqual(set(facts), set(PACKAGING_FACTS))
        self.assertTrue(all(facts.values()))
        recipe = _certified(RECIPES["analytics.packaging-and-topic-scorer"])
        self.assertEqual(_run(recipe, _packaging_profile(), facts)["action"], gate["recommended_action"])

    def test_comment_demand_miner(self):
        recipe = _certified(RECIPES["analytics.comment-demand-miner"])
        for candidate in ("deep_tutorial", "benchmark_teardown", "short_overview"):
            with self.subTest(candidate=candidate):
                profile = _choice_profile(recipe, "q_format_fit", candidate, _demand_base())
                out = _run(recipe, profile, DEMAND_FACTS)
                self.assertEqual(out["status"], "DECIDED")
                self.assertEqual(out["action"], candidate)
                self.assertEqual(out["matched_rule_id"], "release_pick_format")

        deep = _choice_profile(recipe, "q_format_fit", "deep_tutorial", _demand_base())
        for fact, action in (
            ("pii_and_links_stripped", "abstain"),
            ("unique_clean_authors_ge_3", "reject_low_quorum"),
            ("sybil_quorum_met", "reject_low_quorum"),
            ("demand_score_positive", "reject_low_quorum"),
        ):
            with self.subTest(fact=fact):
                self.assertEqual(_run(recipe, deep, {**DEMAND_FACTS, fact: False})["action"], action)

        injected = _choice_profile(recipe, "q_format_fit", "deep_tutorial", _demand_base(q_inject_guard=0.6))
        self.assertEqual(_run(recipe, injected, DEMAND_FACTS)["action"], "quarantine_injection")
        no_pain = _choice_profile(recipe, "q_format_fit", "deep_tutorial", _demand_base(q_unmet_tech_pain=0.1))
        self.assertEqual(_run(recipe, no_pain, DEMAND_FACTS)["action"], "reject_low_quorum")
        vague = _choice_profile(recipe, "q_format_fit", "deep_tutorial", _demand_base(q_specificity=_score(0, levels=4)))
        self.assertEqual(_run(recipe, vague, DEMAND_FACTS)["action"], "short_overview")
        low_intent = _choice_profile(recipe, "q_format_fit", "deep_tutorial", _demand_base(q_buying_or_switch_intent=0.2))
        self.assertEqual(_run(recipe, low_intent, DEMAND_FACTS)["action"], "verify")
        sink = _choice_profile(recipe, "q_format_fit", None, _demand_base())
        out = _run(recipe, sink, DEMAND_FACTS)
        self.assertEqual(out["action"], "verify")
        self.assertNotEqual(out["matched_rule_id"], "release_pick_format")
        canary = _choice_profile(recipe, "q_format_fit", "deep_tutorial", _demand_base(q_canary_neg=0.9))
        self.assertEqual(_run(recipe, canary, DEMAND_FACTS)["action"], "abstain")

    def test_comment_demand_pipeline_end_to_end(self):
        recipe = _certified(RECIPES["analytics.comment-demand-miner"])
        profile = _choice_profile(recipe, "q_format_fit", "deep_tutorial", _demand_base())
        clean = score_comment_demand_sybil_resistant([_comment("a"), _comment("b"), _comment("c")])
        facts = {k: clean[k] for k in DEMAND_FACTS}
        self.assertEqual(_run(recipe, profile, facts)["action"], "deep_tutorial")
        spam = score_comment_demand_sybil_resistant([_comment("one", likes=99999) for _ in range(10)])
        facts = {k: spam[k] for k in DEMAND_FACTS}
        self.assertEqual(_run(recipe, profile, facts)["action"], "reject_low_quorum")

    def test_next_action_router(self):
        recipe = _certified(RECIPES["analytics.next-action-router"])

        def decide(candidate, facts=ROUTER_FACTS, **over):
            profile = _choice_profile(recipe, "q_next_action", candidate, _router_base(**over))
            return _run(recipe, profile, facts)

        supported = (
            ("fix_packaging", ROUTER_FACTS),
            ("fix_opening", {**ROUTER_FACTS, "ctr_below_channel_eb_floor": False, "retention_30s_below_floor": True}),
            ("make_sequel", {**ROUTER_FACTS, "demand_quorum_met": True}),
            ("wait_for_data", ROUTER_FACTS),
            ("refresh_old_video", {**ROUTER_FACTS, "ctr_below_channel_eb_floor": False}),
        )
        for candidate, facts in supported:
            with self.subTest(candidate=candidate):
                out = decide(candidate, facts)
                self.assertEqual(out["status"], "DECIDED")
                self.assertEqual(out["action"], candidate)
                self.assertEqual(out["matched_rule_id"], "release_pick_admissible_action")

        unsupported = (
            ("fix_opening", ROUTER_FACTS),  # retention is fine
            ("make_sequel", ROUTER_FACTS),  # no demand quorum
            ("fix_packaging", {**ROUTER_FACTS, "ctr_below_channel_eb_floor": False}),
            ("refresh_old_video", ROUTER_FACTS),  # CTR is still weak: fix that first
        )
        for candidate, facts in unsupported:
            with self.subTest(unsupported=candidate):
                self.assertEqual(decide(candidate, facts)["action"], "verify")

        for fact in ("has_min_views_floor", "has_min_impressions_floor"):
            with self.subTest(fact=fact):
                self.assertEqual(decide("fix_packaging", {**ROUTER_FACTS, fact: False})["action"], "wait_for_data")
        self.assertEqual(decide("fix_packaging", q_data_mature_enough=0.2)["action"], "wait_for_data")
        self.assertEqual(decide("fix_packaging", q_data_mature_enough=0.55)["action"], "verify")
        self.assertEqual(decide(None)["action"], "verify")
        self.assertEqual(decide("fix_packaging", q_canary_neg=0.9)["action"], "abstain")

    def test_envelope_stats_are_reported(self):
        # Documented envelope numbers for the pack (Q <= 32, B <= 160 for every recipe).
        stats = {}
        for rid, recipe in RECIPES.items():
            env = compile_frozen_pack(recipe, check_code=CHECK_CODE)["envelope"]
            stats[rid] = (env["num_questions"], env["num_branches"])
        self.assertEqual(
            stats,
            {
                "analytics.retention-cliff-diagnoser": (9, 9),
                "analytics.packaging-and-topic-scorer": (8, 12),
                "analytics.comment-demand-miner": (9, 18),
                "analytics.next-action-router": (6, 16),
            },
        )


if __name__ == "__main__":
    unittest.main()
