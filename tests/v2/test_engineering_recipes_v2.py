"""Offline contract and composition tests for the four engineering adl.recipe.v2 packs.

Loads each recipe from recipes_v2/engineering and from recipe_catalog_v2.json.
Composition uses compile_frozen_pack plus compose_decision only. No provider calls.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
ENGINEERING = ROOT / "recipes_v2" / "engineering"
CATALOG = RUNTIME / "recipe_catalog_v2.json"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jev_auto.v2.compose import compose_decision  # noqa: E402
from jev_auto.v2.schema import (  # noqa: E402
    DECISION_SINK_KEY,
    GREEN_MAX_BRANCHES,
    GREEN_MAX_QUESTIONS,
    SENTINEL_NEG_KEY,
    SENTINEL_POS_KEY,
    compile_frozen_pack,
)
from tools.recipe_contract_v2 import v2_recipe_problems  # noqa: E402

ENGINEERING_IDS = (
    "engineering.claim-evidence-check",
    "engineering.diff-blast-and-test-selector",
    "engineering.ship-readiness-gate",
    "engineering.uncertainty-and-loop-breaker",
)
CHECK_CODE = "a1b2c3"
_UNCERTIFIED = "SPECIFICATION_NOT_MODEL_EVALUATED"
_PEAK0 = {"0": 0.92, "1": 0.05, "2": 0.02, "3": 0.01}
_BIMODAL = {"0": 0.50, "1": 0.0, "2": 0.0, "3": 0.50}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sources() -> dict[str, dict]:
    found: dict[str, dict] = {}
    for path in sorted(ENGINEERING.glob("*.json")):
        recipe = _read_json(path)
        found[recipe["id"]] = recipe
    return found


def _pack(recipe: dict) -> dict:
    return compile_frozen_pack(recipe, check_code=CHECK_CODE)


def _noul(**values: float) -> dict[str, dict]:
    return {key: {"type": "noul", "noul": value} for key, value in values.items()}


def _sentinels(*, pos: float = 0.99, neg: float = 0.01) -> dict[str, dict]:
    return {
        SENTINEL_POS_KEY: {"type": "noul", "noul": pos},
        SENTINEL_NEG_KEY: {"type": "noul", "noul": neg},
    }


def _score(probabilities: dict[str, float], score: float) -> dict:
    return {"type": "score", "score": score, "probabilities": probabilities}


def _choice_twins(
    compiled: dict,
    qid: str,
    candidate: str,
    *,
    other: str | None = None,
    sink: bool = False,
) -> dict[str, dict]:
    """Build a forward/reverse choice pair from the compiled key maps."""
    rev_qid = compiled["twin_configs"][qid]["rev_qid"]
    key_map = compiled["key_maps"][qid]
    twin_map = compiled["twin_maps"][qid]
    fwd_keys = list(compiled["compiled_questions"][qid]["criteria"])
    rev_keys = list(compiled["compiled_questions"][rev_qid]["criteria"])

    def fwd_key_for(label: str) -> str:
        return next(key for key, mapped in key_map.items() if mapped == label)

    def rev_key_for(forward_key: str) -> str:
        return next(key for key, mapped in twin_map.items() if mapped == forward_key)

    if sink:
        fchoice = DECISION_SINK_KEY
        rchoice = DECISION_SINK_KEY
        top = 0.80
        sink_p = 0.80
    else:
        fchoice = fwd_key_for(candidate)
        rchoice = rev_key_for(fwd_key_for(other) if other else fchoice)
        top = 0.72
        sink_p = 0.04

    def probs(keys: list[str], top_key: str, top_p: float) -> dict[str, float]:
        if top_key == DECISION_SINK_KEY:
            rest = (1.0 - top_p) / (len(keys) - 1)
            return {key: (top_p if key == top_key else rest) for key in keys}
        rest = (1.0 - top_p - sink_p) / (len(keys) - 2)
        out: dict[str, float] = {}
        for key in keys:
            if key == top_key:
                out[key] = top_p
            elif key == DECISION_SINK_KEY:
                out[key] = sink_p
            else:
                out[key] = rest
        return out

    rev_top = 0.80 if sink else 0.70
    return {
        qid: {"type": "choice", "choice": fchoice, "probabilities": probs(fwd_keys, fchoice, top)},
        rev_qid: {
            "type": "choice",
            "choice": rchoice,
            "probabilities": probs(rev_keys, rchoice, rev_top),
        },
    }


def _decide(recipe: dict, answers: dict, facts: dict, calibration: str) -> dict:
    compiled = _pack(recipe)
    return compose_decision(compiled, answers, facts=facts, calibration_status=calibration)


def _assert_not_authorized(test: unittest.TestCase, verdict: dict) -> None:
    test.assertFalse(verdict["execution_authorized"])


class EngineeringCatalogTests(unittest.TestCase):
    def test_sources_catalog_contract_and_check(self):
        sources = _sources()
        expected_ids = tuple(sorted(list(ENGINEERING_IDS) + ["engineering.policy-sweep", "engineering.request-intake-router",
            # 2.0.2+ gates and suggestions in the engineering pack
            "engineering.acceptance-check", "engineering.changelog-category", "engineering.dependency-and-security-review",
            "engineering.failure-triage", "engineering.injection-triage", "engineering.patch-review",
            "engineering.retry-decision", "engineering.semantic-lint", "engineering.systems-language-router"]))
        self.assertEqual(tuple(sorted(sources)), expected_ids)
        catalog = _read_json(CATALOG)
        self.assertEqual(catalog["schema_version"], "adl.catalog.v2")
        by_id = {recipe["id"]: recipe for recipe in catalog["recipes"]}
        for rid in ENGINEERING_IDS:
            self.assertEqual(by_id[rid], sources[rid])
            problems = v2_recipe_problems(sources[rid], public_repo=True)
            self.assertEqual(problems, [])
            self.assertEqual(v2_recipe_problems(by_id[rid], public_repo=True), [])
            compiled = _pack(sources[rid])
            env = compiled["envelope"]
            self.assertTrue(env["in_green_envelope"])
            self.assertLessEqual(env["num_questions"], GREEN_MAX_QUESTIONS)
            self.assertLessEqual(env["num_branches"], GREEN_MAX_BRANCHES)
            self.assertEqual(catalog["shapes"][rid], compiled["shape_sha256"])
            self.assertEqual(catalog["envelopes"][rid]["num_questions"], env["num_questions"])
            self.assertEqual(catalog["envelopes"][rid]["num_branches"], env["num_branches"])
            self.assertTrue(catalog["envelopes"][rid]["in_green_envelope"])
        self.assertEqual(catalog["envelopes"]["engineering.uncertainty-and-loop-breaker"]["num_questions"], 9)
        self.assertEqual(catalog["envelopes"]["engineering.uncertainty-and-loop-breaker"]["num_branches"], 21)
        self.assertEqual(catalog["envelopes"]["engineering.claim-evidence-check"]["num_questions"], 7)
        self.assertEqual(catalog["envelopes"]["engineering.claim-evidence-check"]["num_branches"], 7)
        self.assertEqual(catalog["envelopes"]["engineering.diff-blast-and-test-selector"]["num_questions"], 7)
        self.assertEqual(catalog["envelopes"]["engineering.diff-blast-and-test-selector"]["num_branches"], 10)
        self.assertEqual(catalog["envelopes"]["engineering.ship-readiness-gate"]["num_questions"], 7)
        self.assertEqual(catalog["envelopes"]["engineering.ship-readiness-gate"]["num_branches"], 7)
        blob = CATALOG.read_text(encoding="utf-8")
        self.assertNotIn("/Users/", blob)
        self.assertNotIn("/home/", blob)
        proc = subprocess.run(
            [sys.executable, "tools/build_recipes_v2.py", "--check"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("/Users/", proc.stderr)
        self.assertNotIn("/home/", proc.stderr)


class UncertaintyCompositionTests(unittest.TestCase):
    def setUp(self):
        self.recipe = _sources()["engineering.uncertainty-and-loop-breaker"]
        self.compiled = _pack(self.recipe)

    def _answers(self, **phase_flags: object) -> dict:
        flags = {"candidate": "IMPLEMENT", "other": None, "sink": False}
        flags.update(phase_flags)
        return {
            **_choice_twins(
                self.compiled,
                "q_phase",
                str(flags["candidate"]),
                other=flags["other"] if isinstance(flags["other"], str) else None,
                sink=bool(flags["sink"]),
            ),
            **_noul(
                q_coherence_collapse=0.05,
                q_fruitless_explore=0.05,
                q_search_recall_gap=0.90,
                q_productive_grind=0.10,
                q_canary_neg=0.02,
            ),
            **_sentinels(),
        }

    def _facts(self, *, breaks: int = 0, oscillation: bool = False) -> dict:
        return {"break_count": breaks, "phase_oscillation": oscillation}

    def test_nominal_release_is_capped_until_certified(self):
        answers = self._answers()
        facts = self._facts()
        capped = _decide(self.recipe, answers, facts, _UNCERTIFIED)
        self.assertEqual(capped["status"], "CAPPED_UNCERTIFIED")
        self.assertEqual(capped["action"], "verify")
        self.assertEqual(capped["raw_action"], "parallel_localize")
        self.assertTrue(capped["capped_by_calibration"])
        self.assertEqual(capped["matched_rule_id"], "release_parallel_localize")
        _assert_not_authorized(self, capped)
        certified = _decide(self.recipe, answers, facts, "CERTIFIED")
        self.assertEqual(certified["status"], "DECIDED")
        self.assertEqual(certified["action"], "parallel_localize")
        self.assertEqual(certified["raw_action"], "parallel_localize")
        self.assertFalse(certified["capped_by_calibration"])
        self.assertEqual(certified["twins"]["q_phase"]["reason"], "OK")
        _assert_not_authorized(self, certified)

    def test_break_count_restrains_before_search_gap_release(self):
        verdict = _decide(self.recipe, self._answers(), self._facts(breaks=4), "CERTIFIED")
        self.assertEqual(verdict["action"], "ask_user")
        self.assertEqual(verdict["matched_rule_id"], "restrain_break_count")
        self.assertEqual(verdict["rule_kind"], "restrain")
        self.assertNotIn("RESTRAIN_TRIGGERED_ON_UNKNOWN", verdict["reasons"])
        _assert_not_authorized(self, verdict)

    def test_sentinel_failure_abstains(self):
        answers = self._answers()
        answers[SENTINEL_POS_KEY]["noul"] = 0.40
        verdict = _decide(self.recipe, answers, self._facts(), "CERTIFIED")
        self.assertEqual(verdict["status"], "ABSTAIN_SENTINEL_FAILED")
        self.assertEqual(verdict["action"], "abstain")
        _assert_not_authorized(self, verdict)

    def test_twin_disagreement_and_sink_abstain(self):
        disagreed = _decide(
            self.recipe,
            self._answers(other="REPORT"),
            self._facts(),
            "CERTIFIED",
        )
        self.assertEqual(disagreed["twins"]["q_phase"]["reason"], "TWIN_ARGMAX_DISAGREEMENT")
        self.assertEqual(disagreed["action"], "abstain")
        self.assertEqual(disagreed["matched_rule_id"], "restrain_phase_unresolved")
        self.assertIn("RESTRAIN_TRIGGERED_ON_UNKNOWN", disagreed["reasons"])
        sink = _decide(self.recipe, self._answers(sink=True), self._facts(), "CERTIFIED")
        self.assertEqual(sink["twins"]["q_phase"]["reason"], "DECISION_SINK_SELECTED")
        self.assertEqual(sink["action"], "abstain")
        self.assertEqual(sink["matched_rule_id"], "restrain_phase_unresolved")
        self.assertIn("RESTRAIN_TRIGGERED_ON_UNKNOWN", sink["reasons"])
        _assert_not_authorized(self, sink)


class ClaimEvidenceCompositionTests(unittest.TestCase):
    def setUp(self):
        self.recipe = _sources()["engineering.claim-evidence-check"]

    def _answers(self) -> dict:
        return {
            **_noul(
                q_entailed=0.95,
                q_contradicted=0.02,
                q_stateful_invariant=0.05,
                q_missing_qualifier=0.05,
                q_canary_neg=0.01,
            ),
            **_sentinels(),
        }

    def _facts(self, *, span: bool = True, certified_bin: bool = True) -> dict:
        return {"span_exists": span, "bin_certified": certified_bin}

    def test_nominal_accept_is_capped_until_certified(self):
        answers = self._answers()
        facts = self._facts()
        capped = _decide(self.recipe, answers, facts, _UNCERTIFIED)
        self.assertEqual(capped["status"], "CAPPED_UNCERTIFIED")
        self.assertEqual(capped["action"], "verify")
        self.assertEqual(capped["raw_action"], "accept")
        self.assertTrue(capped["capped_by_calibration"])
        _assert_not_authorized(self, capped)
        certified = _decide(self.recipe, answers, facts, "CERTIFIED")
        self.assertEqual(certified["status"], "DECIDED")
        self.assertEqual(certified["action"], "accept")
        self.assertEqual(certified["matched_rule_id"], "release_accept")
        self.assertEqual(certified["rule_kind"], "release")
        _assert_not_authorized(self, certified)

    def test_missing_span_restrains_to_verify(self):
        verdict = _decide(self.recipe, self._answers(), self._facts(span=False), "CERTIFIED")
        self.assertEqual(verdict["action"], "verify")
        self.assertEqual(verdict["matched_rule_id"], "restrain_span_missing")
        self.assertEqual(verdict["rule_kind"], "restrain")
        self.assertNotEqual(verdict["matched_rule_id"], "release_fallback_verify")
        _assert_not_authorized(self, verdict)

    def test_sentinel_failure_abstains(self):
        answers = self._answers()
        answers[SENTINEL_POS_KEY]["noul"] = 0.40
        verdict = _decide(self.recipe, answers, self._facts(), "CERTIFIED")
        self.assertEqual(verdict["status"], "ABSTAIN_SENTINEL_FAILED")
        self.assertEqual(verdict["action"], "abstain")


class DiffBlastCompositionTests(unittest.TestCase):
    def setUp(self):
        self.recipe = _sources()["engineering.diff-blast-and-test-selector"]

    def _answers(self, *, probabilities: dict[str, float] | None = None, score: float = 0.12, integration: float = 0.05) -> dict:
        return {
            **_noul(
                q_widens_blast_radius=0.05,
                q_needs_integration_suite=integration,
                q_needs_security_review=0.05,
                q_canary_neg=0.01,
            ),
            "q_risk_tier": _score(probabilities or _PEAK0, score),
            **_sentinels(),
        }

    def test_nominal_minimum_is_capped_until_certified(self):
        answers = self._answers()
        facts = {"deterministic_requires_full": False}
        capped = _decide(self.recipe, answers, facts, _UNCERTIFIED)
        self.assertEqual(capped["status"], "CAPPED_UNCERTIFIED")
        self.assertEqual(capped["action"], "verify")
        self.assertEqual(capped["raw_action"], "run_deterministic_minimum")
        self.assertTrue(capped["capped_by_calibration"])
        _assert_not_authorized(self, capped)
        certified = _decide(self.recipe, answers, facts, "CERTIFIED")
        self.assertEqual(certified["status"], "DECIDED")
        self.assertEqual(certified["action"], "run_deterministic_minimum")
        self.assertEqual(certified["matched_rule_id"], "release_deterministic_minimum")
        self.assertTrue(certified["score_gates"]["q_risk_tier"]["passed"])
        _assert_not_authorized(self, certified)

    def test_score_dispersion_falls_through_to_verify(self):
        verdict = _decide(
            self.recipe,
            self._answers(probabilities=_BIMODAL, score=0.0),
            {"deterministic_requires_full": False},
            "CERTIFIED",
        )
        self.assertFalse(verdict["score_gates"]["q_risk_tier"]["passed"])
        self.assertEqual(verdict["action"], "verify")
        self.assertNotEqual(verdict["action"], "run_deterministic_minimum")
        self.assertEqual(verdict["matched_rule_id"], "release_fallback_verify")
        _assert_not_authorized(self, verdict)

    def test_deterministic_floor_never_narrows(self):
        tempting = self._answers(integration=0.95)
        forced = _decide(self.recipe, tempting, {"deterministic_requires_full": True}, "CERTIFIED")
        self.assertEqual(forced["action"], "run_full_and_security")
        self.assertEqual(forced["matched_rule_id"], "restrain_deterministic_floor")
        self.assertEqual(forced["rule_kind"], "restrain")
        self.assertFalse(forced["capped_by_calibration"])
        missing = _decide(self.recipe, self._answers(), {}, "CERTIFIED")
        self.assertEqual(missing["action"], "run_full_and_security")
        self.assertEqual(missing["matched_rule_id"], "restrain_deterministic_floor")
        self.assertIn("RESTRAIN_TRIGGERED_ON_UNKNOWN", missing["reasons"])
        self.assertNotEqual(missing["action"], "run_deterministic_minimum")
        self.assertNotEqual(missing["action"], "widen_to_integration")
        _assert_not_authorized(self, forced)

    def test_sentinel_failure_abstains(self):
        answers = self._answers()
        answers[SENTINEL_POS_KEY]["noul"] = 0.40
        verdict = _decide(self.recipe, answers, {"deterministic_requires_full": False}, "CERTIFIED")
        self.assertEqual(verdict["status"], "ABSTAIN_SENTINEL_FAILED")
        self.assertEqual(verdict["action"], "abstain")


class ShipReadinessCompositionTests(unittest.TestCase):
    def setUp(self):
        self.recipe = _sources()["engineering.ship-readiness-gate"]

    def _answers(self, *, blockers: float = 0.05, scope: float = 0.05) -> dict:
        return {
            **_noul(
                q_evidence_complete=0.95,
                q_unresolved_blockers=blockers,
                q_rollback_clear=0.90,
                q_scope_creep=scope,
                q_canary_neg=0.01,
            ),
            **_sentinels(),
        }

    def _facts(self, *, tests_passed: bool = True, fresh: bool = True) -> dict:
        return {"tests_passed": tests_passed, "has_fresh_receipt": fresh}

    def test_nominal_ready_is_capped_until_certified(self):
        answers = self._answers()
        facts = self._facts()
        capped = _decide(self.recipe, answers, facts, _UNCERTIFIED)
        self.assertEqual(capped["status"], "CAPPED_UNCERTIFIED")
        self.assertEqual(capped["action"], "verify")
        self.assertEqual(capped["raw_action"], "ready_for_human_go")
        self.assertTrue(capped["capped_by_calibration"])
        _assert_not_authorized(self, capped)
        certified = _decide(self.recipe, answers, facts, "CERTIFIED")
        self.assertEqual(certified["status"], "DECIDED")
        self.assertEqual(certified["action"], "ready_for_human_go")
        self.assertEqual(certified["matched_rule_id"], "release_ready")
        self.assertEqual(certified["rule_kind"], "release")
        _assert_not_authorized(self, certified)

    def test_failed_tests_and_scope_creep_restrain_first(self):
        failed = _decide(self.recipe, self._answers(), self._facts(tests_passed=False), "CERTIFIED")
        self.assertEqual(failed["action"], "fix_first")
        self.assertEqual(failed["matched_rule_id"], "restrain_tests_failed")
        self.assertEqual(failed["rule_kind"], "restrain")
        creep = _decide(self.recipe, self._answers(scope=0.80), self._facts(), "CERTIFIED")
        self.assertEqual(creep["action"], "fix_first")
        self.assertEqual(creep["matched_rule_id"], "restrain_scope_creep")
        self.assertEqual(creep["rule_kind"], "restrain")
        _assert_not_authorized(self, failed)

    def test_sentinel_failure_abstains(self):
        answers = self._answers()
        answers[SENTINEL_POS_KEY]["noul"] = 0.40
        verdict = _decide(self.recipe, answers, self._facts(), "CERTIFIED")
        self.assertEqual(verdict["status"], "ABSTAIN_SENTINEL_FAILED")
        self.assertEqual(verdict["action"], "abstain")


class ScoreSignalAndEnvelopeTests(unittest.TestCase):
    def test_score_signal_table_across_k_3_4_5_6(self):
        from jev_auto.v2.compose import K3, score_signal_k3

        # Audit example: {L2: 0.55, L3: 0.45} at K=4, cut=3, m_min=0.80 -> U (upper tail 0.45 < 0.80)
        self.assertIs(score_signal_k3([0.0, 0.0, 0.55, 0.45], cut=3, m_min=0.80), K3.U)
        # Same distribution at cut=2 -> upper tail 1.00 >= 0.80 -> T (adjacent 50/50 passes dispersion!)
        self.assertIs(score_signal_k3([0.0, 0.0, 0.55, 0.45], cut=2, m_min=0.80), K3.T)

        # Table 1.1 across K in {3, 4, 5, 6}
        cases = [
            # K=3
            ([0.0, 0.05, 0.95], 2, 0.80, K3.T),
            ([0.90, 0.10, 0.0], 2, 0.80, K3.F),
            ([0.50, 0.0, 0.50], 1, 0.80, K3.U),  # polarized fails dispersion
            # K=4
            ([0.0, 0.0, 0.10, 0.90], 3, 0.80, K3.T),
            ([0.05, 0.85, 0.10, 0.0], 2, 0.80, K3.F),
            ([0.85, 0.0, 0.0, 0.15], 2, 0.80, K3.U),  # extreme tail fails dispersion
            ([0.25, 0.25, 0.25, 0.25], 2, 0.80, K3.U),  # uniform fails dispersion
            # K=5
            ([0.0, 0.0, 0.50, 0.50, 0.0], 2, 0.80, K3.T),  # adjacent 50/50 passes K-scaled dispersion
            ([0.0, 0.0, 0.50, 0.50, 0.0], 3, 0.80, K3.U),  # split across cut -> U
            ([0.0, 0.50, 0.0, 0.50, 0.0], 2, 0.80, K3.U),  # skip-1 fails dispersion
            # K=6
            ([0.0, 0.0, 0.0, 0.05, 0.85, 0.10], 4, 0.80, K3.T),
            ([0.85, 0.0, 0.0, 0.0, 0.0, 0.15], 3, 0.80, K3.U),
        ]
        for probs, cut, m_min, expected in cases:
            with self.subTest(k=len(probs), probs=probs, cut=cut):
                self.assertIs(score_signal_k3(probs, cut=cut, m_min=m_min), expected)

    def test_score_k2_prohibited_by_schema_lint_and_score_tail_ge_compiles(self):
        from jev_auto.common import AutoError
        from jev_auto.v2.schema import (
            HARD_MAX_TOKENS_INTERACTIVE,
            enforce_envelope,
            validate_v2_recipe,
        )

        self.assertEqual(HARD_MAX_TOKENS_INTERACTIVE, 32_768)

        k2_recipe = {
            "schema_version": "adl.recipe.v2",
            "id": "test.k2-score",
            "version": "1.0.0",
            "title": "K2 prohibited test",
            "allowed_actions": ["pass", "abstain"],
            "questions": {
                "q_bad": {"type": "score", "instructions": "rate", "criteria": ["low", "high"]},
            },
            "rules": [
                {"id": "r1", "kind": "release", "when": {"op": "score_tail_ge", "question": "q_bad", "cut": 1, "m_min": 0.8}, "action": "pass"},
            ],
        }
        with self.assertRaises(AutoError) as ctx:
            validate_v2_recipe(k2_recipe)
        self.assertEqual(str(ctx.exception), "V2_SCORE_K2_PROHIBITED")

        tail_recipe = {
            "schema_version": "adl.recipe.v2",
            "id": "test.score-tail",
            "version": "1.0.0",
            "title": "Score tail test",
            "allowed_actions": ["pass", "verify", "abstain"],
            "questions": {
                "q_qual": {"type": "score", "instructions": "rate", "criteria": ["L0", "L1", "L2", "L3"]},
            },
            "rules": [
                {"id": "rel", "kind": "release", "when": {"op": "score_tail_ge", "question": "q_qual", "cut": 3, "m_min": 0.80}, "action": "pass"},
            ],
        }
        compiled = compile_frozen_pack(tail_recipe, check_code=CHECK_CODE)
        # {L2: 0.55, L3: 0.45} -> U -> release does not fire
        ans_u = {"q_qual": _score({"0": 0.0, "1": 0.0, "2": 0.55, "3": 0.45}, 2.45), **_sentinels()}
        v_u = compose_decision(compiled, ans_u, calibration_status="CERTIFIED")
        self.assertEqual(v_u["action"], "abstain")
        # {L2: 0.10, L3: 0.90} -> T -> release fires
        ans_t = {"q_qual": _score({"0": 0.0, "1": 0.0, "2": 0.10, "3": 0.90}, 2.90), **_sentinels()}
        v_t = compose_decision(compiled, ans_t, calibration_status="CERTIFIED")
        self.assertEqual(v_t["action"], "pass")

        # Envelope enforcement: 33K interactive raises; 20K emits WARN_PACK_ENVELOPE
        with self.assertRaises(AutoError) as ctx2:
            enforce_envelope(compiled, est_tokens_with_media=33_000, interactive=True)
        self.assertEqual(str(ctx2.exception), "V2_ENVELOPE_TOKENS_EXCEEDED")
        warn_env = enforce_envelope(compiled, est_tokens_with_media=20_000, interactive=True)
        self.assertIn("WARN_PACK_ENVELOPE", warn_env["warnings"])


if __name__ == "__main__":
    unittest.main()
