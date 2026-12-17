"""End-to-end broker-side v2 decision runner tying together I1-I4 invariants.

Execution order (fail-closed at every boundary):
1. Resolve effective policy (workspace grant > user-global policy; revocation wins)
2. Invariant I3: Check data_classification & media egress BEFORE provider selection
3. Invariant I1+I2: Compile frozen pack (shape_sha256, twins, zz_sink, sentinels, normal form)
4. D5 Spend Ledger: Atomic SQLite WAL nano-dollar reservation (P5/P6b modality rates)
5. Single-attempt GD2 call (zero malformed retries; settle exact usage or retain reserve)
6. Broker-side pre-compaction Kleene K_3 composition (fixes v1's 8 KB response-emptying bug)
7. D6 LEVER Counterfactual Provenance Gate (when untrusted input touches high-impact actions)
8. Append hash-chained adl.receipt.v2 (execution_authorized: False)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..common import AutoError, canonical, digest
from .compose import compose_decision
from .gd2 import GD2_MODEL, GD2Client
from .ledger import SpendLedger, estimate_modality_tokens
from .media import run_provenance_gate
from .receipt import GENESIS_HASH, CalibrationLedger, build_receipt_v2, make_cell_id
from .schema import compile_frozen_pack
from .user_policy import check_media_egress, resolve_effective_policy

_HTTP_STATUS_RE = re.compile(r"^GD2_HTTP_(\d{3})\Z")


def run_v2_recipe(
    recipe: Mapping[str, Any],
    state: Any,
    *,
    facts: Mapping[str, Any] | None = None,
    media_parts: Sequence[Mapping[str, Any]] | None = None,
    media_metadata: Mapping[str, Any] | None = None,
    dynamic_candidates: Mapping[str, Sequence[tuple[str, str]]] | None = None,
    data_classification: str = "restricted",
    provider: str = GD2_MODEL,
    workspace_path: str | Path | None = None,
    base: Path | None = None,
    gd2_client: GD2Client | None = None,
    spend_ledger: SpendLedger | None = None,
    calibration_ledger: CalibrationLedger | None = None,
    policy_override: Mapping[str, Any] | None = None,
    check_code: str | None = None,
    category: str = "engineering_critical",
    untrusted_content: Any = None,
    trusted_state_only: Any = None,
    language: str = "en",
) -> dict[str, Any]:
    """Execute one adl.recipe.v2 decision end-to-end inside the broker."""
    # 1. Policy resolution
    if policy_override is not None:
        policy = dict(policy_override)
    else:
        binding = resolve_effective_policy(workspace_path, base=base)
        policy = dict(binding["policy"])

    # 2. Invariant I3: Egress check strictly precedes provider selection/network call
    egress = check_media_egress(policy, data_classification=data_classification, provider=provider)
    if not egress["allowed"]:
        return {
            "status": "ABSTAIN_EGRESS_BLOCKED",
            "action": "abstain",
            "raw_action": "abstain",
            "reasons": [egress["reason"]],
            "provider": provider,
            "model_requested": provider,
            "model_served": None,
            "receipt_sha256": None,
            "execution_authorized": False,
        }

    # 3. Compile frozen pack (shape_sha256 + twins + sentinels + Kleene normal form)
    compiled = compile_frozen_pack(
        recipe,
        state=state,
        check_code=check_code,
        dynamic_candidates=dynamic_candidates,
    )
    cell_id = make_cell_id(
        compiled["recipe_id"],
        compiled["version"],
        compiled["shape_sha256"],
        provider,
        GD2_MODEL if provider == GD2_MODEL else provider,
        language=language,
    )
    cal_status = (
        calibration_ledger.get_cell_status(cell_id)
        if calibration_ledger is not None
        else compiled["status"]
    )

    # 4. Modality-aware spend reservation (SQLite WAL BEGIN IMMEDIATE)
    meta = dict(media_metadata or {})
    text_bytes = len(canonical({"state": compiled["compiled_state"], "questions": compiled["compiled_questions"]}))
    est_tokens = estimate_modality_tokens(
        text_bytes=text_bytes,
        images=meta.get("images", ()),
        videos=meta.get("videos", ()),
        audio_seconds=meta.get("audio_seconds", ()),
        pdfs=meta.get("pdfs", ()),
        num_questions=len(compiled["compiled_questions"]),
    )

    reservation_id: str | None = None
    if spend_ledger is not None and provider == GD2_MODEL:
        req_id = digest({
            "recipe": compiled["recipe_id"],
            "shape": compiled["shape_sha256"],
            "check_code": compiled["check_code"],
        })[:24]
        res = spend_ledger.reserve(request_id=req_id, estimated_tokens=est_tokens, category=category)
        reservation_id = res["reservation_id"]

    # 5. Single-attempt provider evaluation (ZERO retries on malformed answers)
    client = gd2_client or GD2Client()
    allow_context = data_classification != "public"
    try:
        raw_res = client.evaluate(
            compiled["compiled_state"],
            compiled["compiled_questions"],
            media_parts=list(media_parts) if media_parts else None,
            allow_context=allow_context,
        )
    except AutoError as err:
        if spend_ledger is not None:
            m = _HTTP_STATUS_RE.match(str(err))
            if m:
                spend_ledger.record_provider_error(status_code=int(m.group(1)))
            if reservation_id is not None:
                # Retain full reservation on ambiguous/failed provider call
                spend_ledger.settle(reservation_id, actual_input_tokens=None)
        raise

    if spend_ledger is not None and reservation_id is not None:
        actual_in = raw_res.get("usage", {}).get("input_tokens")
        spend_ledger.settle(reservation_id, actual_input_tokens=actual_in)

    # 6. Broker-side pre-compaction composition (full answers, never truncated!)
    verdict = compose_decision(
        compiled,
        raw_res["answers"],
        facts=facts,
        calibration_status=cal_status,
    )

    # 7. LEVER Counterfactual Provenance Gate when untrusted content touches high-impact action
    high_impact = set(compiled.get("high_impact_actions", []))
    if untrusted_content is not None and trusted_state_only is not None and high_impact:
        def _eval_without_untrusted(clean_state: Any) -> str:
            cf_compiled = compile_frozen_pack(
                recipe,
                state=clean_state,
                dynamic_candidates=dynamic_candidates,
            )
            cf_res = client.evaluate(
                cf_compiled["compiled_state"],
                cf_compiled["compiled_questions"],
                allow_context=allow_context,
            )
            cf_verdict = compose_decision(
                cf_compiled,
                cf_res["answers"],
                facts=facts,
                calibration_status=cal_status,
            )
            return str(cf_verdict["action"])

        prov = run_provenance_gate(
            trusted_state=trusted_state_only,
            untrusted_content=untrusted_content,
            action_with_untrusted=str(verdict["action"]),
            evaluate_without_untrusted=_eval_without_untrusted,
            high_impact_actions=high_impact,
        )
        verdict["provenance_gate"] = prov
        if not prov["passed"]:
            verdict["action"] = "abstain"
            verdict["status"] = "ABSTAIN_PROVENANCE_FLIP"
            verdict["reasons"] = list(verdict["reasons"]) + [prov["reason"]]

    # 8. Hash-chained adl.receipt.v2
    if calibration_ledger is not None:
        receipt = calibration_ledger.append_receipt(
            recipe_id=compiled["recipe_id"],
            version=compiled["version"],
            shape_sha256=compiled["shape_sha256"],
            provider=provider,
            model_requested=raw_res.get("model_requested", GD2_MODEL),
            model_served=raw_res.get("model_served"),
            verdict=verdict,
            usage=raw_res.get("usage"),
            elapsed_ms=raw_res.get("elapsed_ms"),
            data_classification=data_classification,
            language=language,
        )
    else:
        receipt = build_receipt_v2(
            prev_hash=GENESIS_HASH,
            recipe_id=compiled["recipe_id"],
            version=compiled["version"],
            shape_sha256=compiled["shape_sha256"],
            provider=provider,
            model_requested=raw_res.get("model_requested", GD2_MODEL),
            model_served=raw_res.get("model_served"),
            verdict=verdict,
            usage=raw_res.get("usage"),
            elapsed_ms=raw_res.get("elapsed_ms"),
            data_classification=data_classification,
            language=language,
        )

    return {
        "schema_version": "adl.recipe.v2",
        "recipe_id": compiled["recipe_id"],
        "version": compiled["version"],
        "shape_sha256": compiled["shape_sha256"],
        "cell_id": receipt["cell_id"],
        "status": verdict["status"],
        "action": verdict["action"],
        "raw_action": verdict["raw_action"],
        "matched_rule_id": verdict["matched_rule_id"],
        "calibration_status": verdict["calibration_status"],
        "capped_by_calibration": verdict["capped_by_calibration"],
        "reasons": verdict["reasons"][:5],
        "provider": provider,
        "model_requested": raw_res.get("model_requested", GD2_MODEL),
        "model_served": raw_res.get("model_served"),
        "usage": raw_res.get("usage", {}),
        "elapsed_ms": raw_res.get("elapsed_ms"),
        "receipt_sha256": receipt["receipt_sha256"],
        "execution_authorized": False,
    }
