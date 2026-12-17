"""Outcome Flywheel: tiered outcome resolvers for automatic calibration labels (STRAT-01).

Certification (`CERTIFIED`) counts Tier A outcomes ONLY (`deterministic_test`,
`human_ui`, `human_selection`). Tier B outcomes (`deferred_metric`,
`host_completion`) move a cell to `SHADOW` and populate the readiness meter
without ever certifying alone.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Mapping, Protocol

from ..common import AutoError, canonical
from .claim_gate import min_zero_error_n
from .receipt import CalibrationLedger


@dataclass(frozen=True)
class ResolvedOutcome:
    correct: bool
    source: str
    trust_tier: str  # "A" or "B"
    evidence_sha256: str
    observed_outcome: str


class OutcomeResolver(Protocol):
    name: str
    trust_tier: str

    def resolve(self, receipt: Mapping[str, Any], context: Mapping[str, Any]) -> ResolvedOutcome | None:
        ...


def wilson_lower_bound(k: int, n: int, *, z: float = 1.959963984540054) -> float:
    """Two-sided 95% Wilson score interval lower bound."""
    if n <= 0 or k < 0 or k > n:
        return 0.0
    phat = k / float(n)
    denom = 1.0 + (z * z) / n
    center = phat + (z * z) / (2.0 * n)
    rad = z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)
    return max(0.0, (center - rad) / denom)


class DeterministicTestResolver:
    """Tier-A resolver backed by a console-registered broker verification contract (F-003)."""

    name = "deterministic_test"
    trust_tier = "A"

    def resolve(self, receipt: Mapping[str, Any], context: Mapping[str, Any]) -> ResolvedOutcome | None:
        ev = context.get("test_evidence")
        if not isinstance(ev, Mapping):
            return None
        if not ev.get("eligible_for_certification", True) or ev.get("derived_correct") is None:
            return None
        return ResolvedOutcome(
            correct=bool(ev["derived_correct"]),
            source=self.name,
            trust_tier=self.trust_tier,
            evidence_sha256=str(ev.get("evidence_hash") or ""),
            observed_outcome=f"exit_code={ev.get('exit_code')}",
        )


class HumanSelectionResolver:
    """Tier-A resolver backed by verified console shortlist picks & ui:// widget choices (F-012)."""

    name = "human_selection"
    trust_tier = "A"

    def resolve(self, receipt: Mapping[str, Any], context: Mapping[str, Any]) -> ResolvedOutcome | None:
        picked = context.get("picked_id")
        top_id = context.get("stage1_top_id")
        if not isinstance(picked, str) or not picked or not isinstance(top_id, str) or not top_id:
            return None
        ev_sha = hashlib.sha256(
            canonical({"receipt": receipt.get("receipt_sha256"), "picked": picked, "top": top_id})
        ).hexdigest()
        return ResolvedOutcome(
            correct=(picked == top_id),
            source=self.name,
            trust_tier=self.trust_tier,
            evidence_sha256=ev_sha,
            observed_outcome=f"picked:{picked}",
        )


class DeferredMetricResolver:
    """Tier-B pull resolver comparing observed post-decision arm metrics via 95% Wilson CI."""

    name = "deferred_metric"
    trust_tier = "B"

    def resolve(self, receipt: Mapping[str, Any], context: Mapping[str, Any]) -> ResolvedOutcome | None:
        metric = context.get("deferred_metric")
        if not isinstance(metric, Mapping):
            return None
        k_win = int(metric.get("chosen_successes", 0))
        n_win = int(metric.get("chosen_trials", 0))
        k_ref = int(metric.get("baseline_successes", 0))
        n_ref = int(metric.get("baseline_trials", 0))
        if n_win <= 0 or n_ref <= 0:
            return None
        win_lcb = wilson_lower_bound(k_win, n_win)
        ref_rate = k_ref / float(n_ref)
        predicted_positive = str(receipt.get("raw_action") or receipt.get("action") or "") not in ("abstain", "reject")
        observed_better = win_lcb > ref_rate
        correct = (observed_better == predicted_positive)
        ev_sha = hashlib.sha256(canonical(dict(metric))).hexdigest()
        return ResolvedOutcome(
            correct=correct,
            source=self.name,
            trust_tier=self.trust_tier,
            evidence_sha256=ev_sha,
            observed_outcome=f"wilson_lcb={win_lcb:.4f}_vs_ref={ref_rate:.4f}",
        )


class HostCompletionResolver:
    """Tier-B resolver for host-reported task outcomes (moves to SHADOW, never certifies alone)."""

    name = "host_completion"
    trust_tier = "B"

    def resolve(self, receipt: Mapping[str, Any], context: Mapping[str, Any]) -> ResolvedOutcome | None:
        if "task_succeeded" not in context:
            return None
        ok = bool(context["task_succeeded"])
        ev_sha = hashlib.sha256(
            canonical({"receipt": receipt.get("receipt_sha256"), "task_succeeded": ok})
        ).hexdigest()
        return ResolvedOutcome(
            correct=ok,
            source=self.name,
            trust_tier=self.trust_tier,
            evidence_sha256=ev_sha,
            observed_outcome="host_task_succeeded" if ok else "host_task_failed",
        )


def record_resolved_outcome(
    ledger: CalibrationLedger,
    receipt_sha256: str,
    outcome: ResolvedOutcome,
    *,
    auto_shadow: bool = True,
) -> dict[str, Any]:
    """Sign and persist a broker-resolved outcome (Tier A or Tier B) into CalibrationLedger."""
    if outcome.source == "deterministic_test":
        att = {"evidence_hash": outcome.evidence_sha256}
    else:
        att = ledger.mint_human_ui_attestation(
            receipt_sha256,
            correct=outcome.correct,
            observed_outcome=outcome.observed_outcome,
        )
    res = ledger.record_outcome(
        receipt_sha256=receipt_sha256,
        observed_outcome=outcome.observed_outcome,
        correct=outcome.correct,
        label_source=outcome.source,
        attestation=att,
    )
    if auto_shadow:
        cid = res["cell_id"]
        if ledger.get_cell_status(cid) == "SPECIFICATION_NOT_MODEL_EVALUATED":
            try:
                ledger.set_cell_status(cid, "SHADOW")
            except AutoError:
                pass
    return res


def compute_cell_readiness(
    ledger: CalibrationLedger,
    cell_id: str,
    *,
    target_precision: float = 0.95,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute Tier-A vs Tier-B readiness summary for Calibration Studio."""
    all_rows = ledger.get_cell_outcomes_with_receipts(cell_id, for_certification=False)
    tier_a = [r for r in all_rows if r.get("trust_tier") == "A"]
    tier_b = [r for r in all_rows if r.get("trust_tier") != "A"]
    n_min = min_zero_error_n(1.0 - target_precision, alpha=alpha)
    return {
        "cell_id": cell_id,
        "labels_tier_a": len(tier_a),
        "labels_tier_b": len(tier_b),
        "n_min": n_min,
        "ready_for_certification_check": len(tier_a) >= n_min,
    }
