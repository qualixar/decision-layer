"""Tests for the claim-level certification gate (`jev_auto.v2.claim_gate`)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2.claim_gate import (  # noqa: E402
    BinStats,
    classify_claim_criticality,
    evaluate_bin_risk,
    evaluate_claim,
    evaluate_claims_batch,
    min_zero_error_n,
    select_bin_for_prob,
    span_exists,
)
from jev_auto.v2.math_kernel import clopper_pearson_ucb  # noqa: E402

SOURCE = "The   gateway retries\ttwice.\nTimeouts default to 30 seconds."

# A calibration table where the top bin is large and clean, the middle bin is small, and the
# lower bin is noisy.
GOOD_BINS = [
    {"bin_id": "b_low", "prob_low": 0.0, "prob_high": 0.8, "n": 500, "errors": 100},
    {"bin_id": "b_mid", "prob_low": 0.8, "prob_high": 0.95, "n": 400, "errors": 0},
    {"bin_id": "b_top", "prob_low": 0.95, "prob_high": 1.0, "n": 400, "errors": 0},
]

PROSE = "The retry behaviour is friendly and easy to follow"


def _claim(**kw):
    base = {"id": "c1", "text": PROSE}
    base.update(kw)
    return base


class SampleSizeTableTests(unittest.TestCase):
    def test_zero_error_sample_sizes_match_calibration_table(self):
        self.assertEqual(evaluate_bin_risk(0, 0, delta_0=0.05, kappa=1.0)["min_zero_error_n"], 59)
        self.assertEqual(evaluate_bin_risk(0, 0, delta_0=0.05, kappa=2.5)["min_zero_error_n"], 149)
        self.assertEqual(evaluate_bin_risk(0, 0, delta_0=0.05, kappa=5.0)["min_zero_error_n"], 299)
        self.assertEqual(evaluate_bin_risk(0, 0, delta_0=0.10, kappa=1.0)["min_zero_error_n"], 29)
        self.assertEqual(evaluate_bin_risk(0, 0, delta_0=0.04, kappa=5.0)["min_zero_error_n"], 373)

    def test_boundary_n_certifies_and_one_less_does_not(self):
        for delta_0, kappa, n_min in [(0.05, 1.0, 59), (0.05, 2.5, 149), (0.05, 5.0, 299),
                                      (0.10, 1.0, 29), (0.04, 5.0, 373)]:
            ok = evaluate_bin_risk(n_min, 0, delta_0=delta_0, kappa=kappa)
            below = evaluate_bin_risk(n_min - 1, 0, delta_0=delta_0, kappa=kappa)
            self.assertTrue(ok["certified"], (delta_0, kappa))
            self.assertFalse(below["certified"], (delta_0, kappa))
            self.assertLessEqual(ok["ucb"], ok["delta_eff"])
            self.assertGreater(below["ucb"], below["delta_eff"])

    def test_min_zero_error_n_matches_helper(self):
        self.assertEqual(min_zero_error_n(0.05), 59)
        self.assertEqual(min_zero_error_n(1.5), 1)

    def test_result_fields_and_ucb_from_kernel(self):
        r = evaluate_bin_risk(200, 1, delta_0=0.05, kappa=1.0, alpha=0.05)
        for key in ("certified", "ucb", "delta_eff", "delta_0", "kappa", "alpha", "n", "errors", "min_zero_error_n"):
            self.assertIn(key, r)
        self.assertEqual(r["ucb"], clopper_pearson_ucb(1, 200, alpha=0.05))
        self.assertAlmostEqual(r["delta_eff"], 0.05)

    def test_kappa_scales_budget(self):
        r = evaluate_bin_risk(100, 0, delta_0=0.05, kappa=5.0)
        self.assertAlmostEqual(r["delta_eff"], 0.01)
        self.assertFalse(r["certified"])  # 100 < 299
        self.assertTrue(evaluate_bin_risk(100, 0, delta_0=0.05, kappa=1.0)["certified"])

    def test_empty_bin_never_certifies(self):
        r = evaluate_bin_risk(0, 0)
        self.assertFalse(r["certified"])
        self.assertEqual(r["ucb"], 1.0)

    def test_errors_push_ucb_over_budget(self):
        self.assertFalse(evaluate_bin_risk(1000, 40, delta_0=0.05)["certified"])
        self.assertTrue(evaluate_bin_risk(1000, 10, delta_0=0.05)["certified"])

    def test_invalid_arguments_raise(self):
        bad = [
            dict(n=-1, errors=0), dict(n=5, errors=6), dict(n=5, errors=-1),
            dict(n=True, errors=0), dict(n=5.0, errors=0), dict(n=5, errors=0, kappa=0.0),
            dict(n=5, errors=0, kappa=float("nan")), dict(n=5, errors=0, delta_0=0.0),
            dict(n=5, errors=0, delta_0=1.0), dict(n=5, errors=0, alpha=0.0),
            dict(n=5, errors=0, alpha=float("inf")),
        ]
        for kw in bad:
            with self.assertRaises(ValueError, msg=str(kw)):
                evaluate_bin_risk(**kw)


class SpanExistsTests(unittest.TestCase):
    def test_exact_match_offsets_refer_to_original(self):
        r = span_exists("Timeouts default", SOURCE)
        self.assertTrue(r["exists"])
        self.assertEqual(r["reason"], "EXACT_MATCH")
        self.assertFalse(r["normalized"])
        self.assertEqual(SOURCE[r["match_start"]:r["match_end"]], "Timeouts default")

    def test_whitespace_normalization(self):
        r = span_exists("gateway retries twice.", SOURCE)
        self.assertTrue(r["exists"])
        self.assertTrue(r["normalized"])
        self.assertEqual(r["reason"], "NORMALIZED_MATCH")
        self.assertEqual(SOURCE[r["match_start"]:r["match_end"]], "gateway retries\ttwice.")

    def test_whitespace_not_normalized_when_disabled(self):
        self.assertFalse(span_exists("gateway retries twice.", SOURCE, normalize_ws=False)["exists"])
        self.assertTrue(span_exists("gateway", SOURCE, normalize_ws=False)["exists"])

    def test_case_sensitivity(self):
        self.assertTrue(span_exists("timeouts DEFAULT", SOURCE)["exists"])
        self.assertFalse(span_exists("timeouts DEFAULT", SOURCE, case_sensitive=True)["exists"])
        self.assertTrue(span_exists("Timeouts default", SOURCE, case_sensitive=True)["exists"])

    def test_hallucinated_span_not_found(self):
        r = span_exists("Timeouts default to 60 seconds", SOURCE)
        self.assertFalse(r["exists"])
        self.assertEqual(r["reason"], "SPAN_NOT_FOUND")
        self.assertIsNone(r["match_start"])
        self.assertIsNone(r["match_end"])

    def test_empty_and_whitespace_quotes(self):
        for q in ("", "   ", "\n\t "):
            r = span_exists(q, SOURCE)
            self.assertFalse(r["exists"])
            self.assertEqual(r["reason"], "EMPTY_QUOTE")

    def test_empty_whitespace_quote_never_matches_even_unnormalized(self):
        self.assertEqual(span_exists("  ", "a  b", normalize_ws=False)["reason"], "EMPTY_QUOTE")

    def test_malformed_inputs_fail_closed(self):
        self.assertEqual(span_exists(None, SOURCE)["reason"], "EMPTY_QUOTE")  # type: ignore[arg-type]
        self.assertEqual(span_exists("x", None)["reason"], "INVALID_SOURCE")  # type: ignore[arg-type]
        self.assertEqual(span_exists("x", "   ")["reason"], "EMPTY_SOURCE")

    def test_quote_with_surrounding_whitespace_still_matches(self):
        r = span_exists("  gateway  ", SOURCE)
        self.assertTrue(r["exists"])
        self.assertEqual(SOURCE[r["match_start"]:r["match_end"]], "gateway")

    def test_partial_overlap_is_not_a_match(self):
        self.assertFalse(span_exists("retries three times", SOURCE)["exists"])


class CriticalityTests(unittest.TestCase):
    def tier(self, text, explicit=None):
        return classify_claim_criticality(text, explicit)

    def test_prose(self):
        r = self.tier("The onboarding flow feels welcoming to new users")
        self.assertEqual((r["tier"], r["kappa"]), ("prose", 1.0))
        self.assertFalse(r["requires_deterministic_verification"])

    def test_technical_signals(self):
        cases = {
            "Config lives in src/app/config.yaml": "file_path",
            "The function returns version 3.4.1": "number_or_version",
            "Pass the --dry-run flag to preview changes": "cli_flag",
            "The pipeline improves precision on the held-out set": "metric",
            "Call parse_payload before validation": "code_symbol",
            "The handler uses `retryPolicy` internally": "code_symbol",
        }
        for text, signal in cases.items():
            r = self.tier(text)
            self.assertEqual((r["tier"], r["kappa"]), ("technical", 2.5), text)
            self.assertIn(signal, r["signals"], text)

    def test_equation_is_technical(self):
        r = self.tier("The loss satisfies x >= y at convergence")
        self.assertEqual(r["tier"], "technical")

    def test_critical_negations(self):
        for text in (
            "The service never drops a message",
            "Guaranteed delivery for every client",
            "There is none left to migrate",
            "Zero downtime during rollout",
        ):
            r = self.tier(text)
            self.assertEqual((r["tier"], r["kappa"]), ("critical", 5.0), text)

    def test_critical_security_legal_financial(self):
        for text in (
            "The login flow rejects forged authentication tokens",
            "Passwords are encrypted at rest",
            "The patch fixes a vulnerability in the parser",
            "This release meets GDPR compliance requirements",
            "Customer payment data is handled separately",
            "A production outage affected checkout",
        ):
            r = self.tier(text)
            self.assertEqual(r["tier"], "critical", text)
            self.assertEqual(r["kappa"], 5.0, text)

    def test_critical_beats_technical(self):
        r = self.tier("Version 2.1 never leaks credentials")
        self.assertEqual(r["tier"], "critical")

    def test_author_is_not_auth(self):
        self.assertEqual(self.tier("The author wrote a warm note")["tier"], "prose")

    def test_explicit_tier_overrides_heuristic(self):
        r = self.tier("The onboarding flow feels welcoming", "critical")
        self.assertEqual((r["tier"], r["kappa"], r["source"]), ("critical", 5.0, "explicit"))
        self.assertEqual(r["heuristic_tier"], "prose")
        r2 = self.tier("The service never drops a message", "prose")
        self.assertEqual((r2["tier"], r2["kappa"]), ("prose", 1.0))

    def test_invalid_explicit_tier_raises(self):
        for bad in ("urgent", "", "Critical", "CRITICAL", 5, ["critical"]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.tier("anything", bad)  # type: ignore[arg-type]

    def test_non_string_claim_raises_type_error(self):
        with self.assertRaises(TypeError):
            classify_claim_criticality(None)  # type: ignore[arg-type]

    def test_deterministic_routing_flags(self):
        cases = {
            "A race condition can corrupt the counter": "concurrency",
            "The lookup has O(n log n) time complexity": "complexity",
            "All tests pass on the main branch": "test_result",
            "The build succeeds on a clean checkout": "build_output",
            "The new path is 3x faster than the old one": "runtime_benchmark",
            "The reducer is idempotent": "stateful_invariant",
        }
        for text, signal in cases.items():
            r = self.tier(text)
            self.assertTrue(r["requires_deterministic_verification"], text)
            self.assertIn(signal, r["deterministic_signals"], text)

    def test_deterministic_flag_independent_of_explicit_tier(self):
        r = self.tier("All tests pass on the main branch", "prose")
        self.assertEqual(r["tier"], "prose")
        self.assertTrue(r["requires_deterministic_verification"])

    def test_plain_prose_not_routed(self):
        self.assertFalse(self.tier("The author likes the design")["requires_deterministic_verification"])


class BinSelectionTests(unittest.TestCase):
    def test_selects_covering_bin_half_open(self):
        self.assertEqual(select_bin_for_prob(0.85, GOOD_BINS)["bin_id"], "b_mid")
        self.assertEqual(select_bin_for_prob(0.80, GOOD_BINS)["bin_id"], "b_mid")
        self.assertEqual(select_bin_for_prob(0.95, GOOD_BINS)["bin_id"], "b_top")
        self.assertEqual(select_bin_for_prob(0.0, GOOD_BINS)["bin_id"], "b_low")

    def test_top_bin_includes_one(self):
        self.assertEqual(select_bin_for_prob(1.0, GOOD_BINS)["bin_id"], "b_top")

    def test_non_final_upper_edge_is_exclusive(self):
        bins = [{"bin_id": "a", "prob_low": 0.0, "prob_high": 0.5, "n": 1, "errors": 0}]
        self.assertIsNone(select_bin_for_prob(0.5, bins))

    def test_no_match_and_invalid_probs(self):
        self.assertIsNone(select_bin_for_prob(0.5, []))
        self.assertIsNone(select_bin_for_prob(0.5, [{"bin_id": "x", "prob_low": 0.6, "prob_high": 0.9}]))
        for bad in (float("nan"), -0.1, 1.1, True, None, "0.9"):
            self.assertIsNone(select_bin_for_prob(bad, GOOD_BINS), repr(bad))  # type: ignore[arg-type]

    def test_malformed_bins_never_match(self):
        bins = [{"bin_id": "x"}, {"bin_id": "y", "prob_low": 0.9, "prob_high": 0.1},
                {"bin_id": "z", "prob_low": "a", "prob_high": 1.0}]
        self.assertIsNone(select_bin_for_prob(0.95, bins))

    def test_binstats_dataclass_supported(self):
        bins = [BinStats("d", 0.0, 1.0, 400, 0)]
        self.assertEqual(select_bin_for_prob(0.9, bins).bin_id, "d")  # type: ignore[union-attr]
        r = evaluate_claim(_claim(), noul={"p_entailed": 0.9, "p_contradicted": 0.01}, bin_table=bins)
        self.assertEqual(r["status"], "CERTIFIED")


class EvaluateClaimTests(unittest.TestCase):
    NOUL_GOOD = {"p_entailed": 0.97, "p_contradicted": 0.01}

    def ev(self, claim=None, **kw):
        kw.setdefault("noul", self.NOUL_GOOD)
        kw.setdefault("bin_table", GOOD_BINS)
        return evaluate_claim(claim or _claim(), **kw)

    def test_certified_happy_path(self):
        r = self.ev()
        self.assertEqual((r["status"], r["action"]), ("CERTIFIED", "accept"))
        self.assertTrue(r["certified"])
        self.assertEqual(r["bin_id"], "b_top")
        self.assertTrue(r["risk"]["certified"])
        self.assertFalse(r["execution_authorized"])

    def test_missing_span_rejects_before_any_model_probability(self):
        c = _claim(quote="Timeouts default to 90 seconds", source_text=SOURCE)
        r = self.ev(c, noul={"p_entailed": 0.999, "p_contradicted": 0.0})
        self.assertEqual(r["status"], "REJECT_MISSING_SPAN")
        self.assertEqual(r["action"], "reject")
        self.assertFalse(r["certified"])

    def test_present_span_allows_progress(self):
        c = _claim(quote="gateway retries twice.", source_text=SOURCE)
        r = self.ev(c)
        self.assertEqual(r["status"], "CERTIFIED")
        self.assertTrue(r["span"]["exists"])

    def test_quote_without_source_fails_closed(self):
        r = self.ev(_claim(quote="anything"))
        self.assertEqual(r["status"], "REJECT_MISSING_SPAN")
        self.assertFalse(r["certified"])

    def test_source_text_kwarg_used_when_claim_has_none(self):
        r = self.ev(_claim(quote="Timeouts default"), source_text=SOURCE)
        self.assertEqual(r["status"], "CERTIFIED")

    def test_empty_quote_is_rejected_not_skipped(self):
        r = self.ev(_claim(quote="", source_text=SOURCE))
        self.assertEqual(r["status"], "REJECT_MISSING_SPAN")
        self.assertEqual(r["reason"], "EMPTY_QUOTE")

    def test_multiple_quotes_all_must_exist(self):
        ok = self.ev(_claim(quote=["gateway", "Timeouts"], source_text=SOURCE))
        bad = self.ev(_claim(quote=["gateway", "invented"], source_text=SOURCE))
        self.assertEqual(ok["status"], "CERTIFIED")
        self.assertEqual(bad["status"], "REJECT_MISSING_SPAN")

    def test_deterministic_claim_is_routed_even_with_perfect_nli(self):
        c = _claim(text="All tests pass on the main branch")
        r = self.ev(c, noul={"p_entailed": 0.999, "p_contradicted": 0.0})
        self.assertEqual((r["status"], r["action"]), ("ROUTE_DETERMINISTIC", "verify"))
        self.assertTrue(r["requires_deterministic_verification"])

    def test_deterministic_verified_flag_unblocks_but_must_be_exactly_true(self):
        text = "All tests pass on the main branch"
        for val in ("yes", 1, "true", None):
            r = self.ev(_claim(text=text, deterministic_verified=val), bin_table=GOOD_BINS)
            self.assertEqual(r["status"], "ROUTE_DETERMINISTIC", repr(val))
        r = self.ev(_claim(text=text, deterministic_verified=True, tier="technical"),
                    bin_table=GOOD_BINS)
        self.assertEqual(r["status"], "CERTIFIED")

    def test_deterministic_precedes_contradiction(self):
        c = _claim(text="All tests pass on the main branch")
        r = self.ev(c, noul={"p_entailed": 0.1, "p_contradicted": 0.9})
        self.assertEqual(r["status"], "ROUTE_DETERMINISTIC")

    def test_contradiction_vetoes_even_when_entailment_is_high(self):
        # Adversarial: model says both "entailed" and "contradicted" with high mass.
        r = self.ev(noul={"p_entailed": 0.99, "p_contradicted": 0.15})
        self.assertEqual((r["status"], r["action"]), ("CONTRADICTED", "reject"))
        r2 = self.ev(noul={"p_entailed": 0.99, "p_contradicted": 0.60})
        self.assertEqual(r2["status"], "CONTRADICTED")
        self.assertFalse(r2["certified"])

    def test_contradiction_just_below_threshold_does_not_veto(self):
        r = self.ev(noul={"p_entailed": 0.85, "p_contradicted": 0.1499})
        self.assertEqual(r["status"], "CERTIFIED")

    def test_contradiction_vetoes_when_entailment_missing(self):
        r = self.ev(noul={"p_contradicted": 0.9})
        self.assertEqual(r["status"], "CONTRADICTED")

    def test_unverified_when_entailment_missing_or_low(self):
        for noul in (None, {}, {"p_contradicted": 0.01}, {"p_entailed": 0.79, "p_contradicted": 0.01}):
            r = self.ev(noul=noul)
            self.assertEqual((r["status"], r["action"]), ("UNVERIFIED", "verify"), repr(noul))

    def test_entailed_min_boundary_is_inclusive(self):
        bins = [{"bin_id": "all", "prob_low": 0.0, "prob_high": 1.0, "n": 400, "errors": 0}]
        r = self.ev(noul={"p_entailed": 0.80, "p_contradicted": 0.0}, bin_table=bins)
        self.assertEqual(r["status"], "CERTIFIED")

    def test_malformed_probabilities_fail_closed(self):
        for noul in (
            {"p_entailed": float("nan"), "p_contradicted": 0.0},
            {"p_entailed": 0.95, "p_contradicted": float("nan")},
            {"p_entailed": 1.5, "p_contradicted": 0.0},
            {"p_entailed": "0.95", "p_contradicted": 0.0},
            {"p_entailed": True, "p_contradicted": 0.0},
            {"p_entailed": 0.95, "p_contradicted": -0.2},
            {"p_entailed": 0.95},  # no contradiction evidence at all
            {"p_entailed": 0.95, "p_contradicted": 0.10},  # mass sums to 1.05
        ):
            r = self.ev(noul=noul)
            self.assertNotEqual(r["status"], "CERTIFIED", repr(noul))
            self.assertFalse(r["certified"], repr(noul))
            self.assertIn(r["action"], ("verify", "reject"), repr(noul))

    def test_uncertified_bin_insufficient_n_fails_closed(self):
        bins = [{"bin_id": "tiny", "prob_low": 0.0, "prob_high": 1.0, "n": 20, "errors": 0}]
        r = self.ev(bin_table=bins)
        self.assertEqual((r["status"], r["action"]), ("UNCERTIFIED_BIN", "verify"))
        self.assertEqual(r["bin_id"], "tiny")

    def test_uncertified_bin_too_many_errors(self):
        bins = [{"bin_id": "noisy", "prob_low": 0.0, "prob_high": 1.0, "n": 1000, "errors": 80}]
        r = self.ev(bin_table=bins)
        self.assertEqual(r["status"], "UNCERTIFIED_BIN")

    def test_no_bin_table_or_no_covering_bin_never_passes(self):
        for table in (None, [], [{"bin_id": "x", "prob_low": 0.0, "prob_high": 0.5, "n": 999, "errors": 0}]):
            r = self.ev(bin_table=table)
            self.assertEqual((r["status"], r["action"]), ("UNCERTIFIED_BIN", "verify"), repr(table))

    def test_invalid_bin_stats_fail_closed(self):
        for bad in (
            {"bin_id": "b", "prob_low": 0.0, "prob_high": 1.0, "n": 10, "errors": 11},
            {"bin_id": "b", "prob_low": 0.0, "prob_high": 1.0, "n": "400", "errors": 0},
            {"bin_id": "b", "prob_low": 0.0, "prob_high": 1.0},
        ):
            r = self.ev(bin_table=[bad])
            self.assertEqual(r["status"], "UNCERTIFIED_BIN", repr(bad))

    def test_overlapping_bins_require_all_certified(self):
        bins = [
            {"bin_id": "wide_good", "prob_low": 0.0, "prob_high": 1.0, "n": 500, "errors": 0},
            {"bin_id": "narrow_bad", "prob_low": 0.9, "prob_high": 1.0, "n": 5, "errors": 0},
        ]
        r = self.ev(bin_table=bins)
        self.assertEqual(r["status"], "UNCERTIFIED_BIN")
        self.assertEqual(r["bin_id"], "narrow_bad")

    def test_criticality_raises_required_sample_size(self):
        bins = [{"bin_id": "b", "prob_low": 0.0, "prob_high": 1.0, "n": 100, "errors": 0}]
        prose = self.ev(_claim(text=PROSE), bin_table=bins)
        technical = self.ev(_claim(text="The handler calls parse_payload"), bin_table=bins)
        critical = self.ev(_claim(text="The service never drops a message"), bin_table=bins)
        self.assertEqual(prose["status"], "CERTIFIED")
        self.assertEqual(technical["status"], "UNCERTIFIED_BIN")  # needs 149
        self.assertEqual(critical["status"], "UNCERTIFIED_BIN")   # needs 299
        self.assertEqual(critical["kappa"], 5.0)
        self.assertEqual(critical["risk"]["min_zero_error_n"], 299)

    def test_explicit_tier_changes_gate(self):
        bins = [{"bin_id": "b", "prob_low": 0.0, "prob_high": 1.0, "n": 100, "errors": 0}]
        r = self.ev(_claim(tier="critical"), bin_table=bins)
        self.assertEqual(r["status"], "UNCERTIFIED_BIN")
        self.assertEqual(r["tier"], "critical")

    def test_invalid_tier_and_claim_are_rejected_not_raised(self):
        r = self.ev(_claim(tier="urgent"))
        self.assertEqual((r["status"], r["action"]), ("INVALID_CLAIM", "reject"))
        for bad in (_claim(text=None), {"id": "x"}, "not a claim", None):
            r = evaluate_claim(bad)  # type: ignore[arg-type]
            self.assertEqual((r["status"], r["action"]), ("INVALID_CLAIM", "reject"))

    def test_custom_thresholds(self):
        r = self.ev(noul={"p_entailed": 0.97, "p_contradicted": 0.05}, contradicted_max=0.05)
        self.assertEqual(r["status"], "CONTRADICTED")
        r = self.ev(noul={"p_entailed": 0.97, "p_contradicted": 0.0}, entailed_min=0.99)
        self.assertEqual(r["status"], "UNVERIFIED")
        r = self.ev(delta_0=0.01, bin_table=[{"bin_id": "b", "prob_low": 0.0, "prob_high": 1.0,
                                              "n": 100, "errors": 0}])
        self.assertEqual(r["status"], "UNCERTIFIED_BIN")

    def test_claim_embedded_noul_is_used(self):
        r = evaluate_claim(_claim(noul=self.NOUL_GOOD), bin_table=GOOD_BINS)
        self.assertEqual(r["status"], "CERTIFIED")

    def test_never_returns_accept_without_certified(self):
        statuses = set()
        for noul in (None, {"p_entailed": 0.99, "p_contradicted": 0.9}, self.NOUL_GOOD):
            r = self.ev(noul=noul)
            statuses.add(r["status"])
            self.assertEqual(r["action"] == "accept", r["status"] == "CERTIFIED")
        self.assertIn("CERTIFIED", statuses)


class BatchTests(unittest.TestCase):
    NOUL_GOOD = {"p_entailed": 0.97, "p_contradicted": 0.01}

    def batch(self, claims, **kw):
        kw.setdefault("bin_table", GOOD_BINS)
        return evaluate_claims_batch(claims, **kw)

    def good(self, cid):
        return {"id": cid, "text": PROSE, "noul": dict(self.NOUL_GOOD)}

    def test_all_certified_accepts(self):
        r = self.batch([self.good("a"), self.good("b")])
        self.assertEqual(r["overall_action"], "accept")
        self.assertTrue(r["all_certified"])
        self.assertEqual(r["counts"], {"accept": 2, "verify": 0, "reject": 0, "total": 2})
        self.assertFalse(r["execution_authorized"])
        self.assertEqual(len(r["claims"]), 2)

    def test_empty_batch_never_accepts(self):
        r = self.batch([])
        self.assertEqual(r["overall_action"], "verify")
        self.assertFalse(r["all_certified"])
        self.assertFalse(r["execution_authorized"])

    def test_single_verify_claim_downgrades_batch(self):
        weak = {"id": "w", "text": PROSE, "noul": {"p_entailed": 0.5, "p_contradicted": 0.1}}
        r = self.batch([self.good("a"), weak, self.good("c")])
        self.assertEqual(r["overall_action"], "verify")
        self.assertFalse(r["all_certified"])
        self.assertEqual(r["counts"]["accept"], 2)
        self.assertEqual(r["counts"]["verify"], 1)

    def test_single_reject_vetoes_batch_over_verify(self):
        contradicted = {"id": "x", "text": PROSE, "noul": {"p_entailed": 0.99, "p_contradicted": 0.8}}
        weak = {"id": "w", "text": PROSE}
        r = self.batch([self.good("a"), weak, contradicted])
        self.assertEqual(r["overall_action"], "reject")
        self.assertEqual(r["status_counts"]["CONTRADICTED"], 1)
        self.assertFalse(r["execution_authorized"])

    def test_hallucinated_quote_vetoes_batch(self):
        bad = {"id": "q", "text": PROSE, "quote": "never said this", "source_text": SOURCE,
               "noul": dict(self.NOUL_GOOD)}
        r = self.batch([self.good("a"), bad])
        self.assertEqual(r["overall_action"], "reject")
        self.assertFalse(r["all_certified"])

    def test_malformed_claim_vetoes_batch(self):
        r = self.batch([self.good("a"), "garbage"])  # type: ignore[list-item]
        self.assertEqual(r["overall_action"], "reject")

    def test_noul_by_id_and_shared_source_text(self):
        claims = [{"id": "a", "text": PROSE, "quote": "gateway retries"},
                  {"id": "b", "text": PROSE}]
        r = self.batch(
            claims,
            noul_by_id={"a": self.NOUL_GOOD, "b": self.NOUL_GOOD},
            source_text=SOURCE,
        )
        self.assertEqual(r["overall_action"], "accept")
        r2 = self.batch(claims, noul_by_id={"a": self.NOUL_GOOD}, source_text=SOURCE)
        self.assertEqual(r2["overall_action"], "verify")  # claim b has no NOUL

    def test_accepts_generator_input(self):
        r = self.batch(self.good(c) for c in "ab")
        self.assertEqual(r["counts"]["total"], 2)
        self.assertEqual(r["overall_action"], "accept")

    def test_results_are_independent_of_order(self):
        weak = {"id": "w", "text": PROSE}
        a = self.batch([self.good("a"), weak])
        b = self.batch([weak, self.good("a")])
        self.assertEqual(a["overall_action"], b["overall_action"])
        self.assertEqual(a["counts"], b["counts"])


class HygieneTests(unittest.TestCase):
    def test_module_has_no_third_party_imports_or_private_identifiers(self):
        src = (RUNTIME / "jev_auto" / "v2" / "claim_gate.py").read_text(encoding="utf-8")
        for needle in ("/" + "Users/", "numpy", "scipy", "requests", "sk-", "@" + "gmail"):
            self.assertNotIn(needle, src)
        self.assertTrue(math.isfinite(1.0))


if __name__ == "__main__":
    unittest.main()
