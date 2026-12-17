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
import secrets
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..common import AutoError, canonical, digest
from .approvals import ApprovalStore, compute_request_digest, resolve_approvals_db_path
from .calibration import recalibrate_noul_answers
from .compose import compose_decision
from .gd2 import GD2_MODEL, GD2Client
from .ledger import SpendLedger, estimate_modality_tokens
from .media import run_provenance_gate
from .pack_glue import apply_trust_partitioning, post_process_verdict
from .providers_v2 import LAYA_PROVIDER, LayaV2Adapter, select_provider as _select_provider_v2
from .receipt import GENESIS_HASH, CalibrationLedger, build_receipt_v2, make_cell_id
from .schema import compile_frozen_pack, enforce_envelope
from .user_policy import check_media_egress, resolve_effective_policy

_HTTP_STATUS_RE = re.compile(r"^GD2_HTTP_(\d{3})\Z")


def select_provider(
    policy: Mapping[str, Any],
    data_classification: str,
    pack_tokens: int,
    *,
    media_present: bool = False,
    base: Path | None = None,
    laya_socket_path: Path | None = None,
) -> str:
    """Post-egress provider selector routing restricted decisions to local Laya when available."""
    return _select_provider_v2(
        policy,
        data_classification,
        pack_tokens,
        media_present=media_present,
        base=base,
        laya_socket_path=laya_socket_path,
    )


def _has_media_metadata(meta: Mapping[str, Any]) -> bool:
    return bool(
        meta.get("images")
        or meta.get("videos")
        or meta.get("audio_seconds")
        or meta.get("pdfs")
    )


def _compose_fenced_state(trusted_state: Any, untrusted_content: Any) -> dict[str, Any]:
    return {
        "trusted_state": trusted_state,
        "untrusted_content_fenced": untrusted_content,
    }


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
    approval_id: str | None = None,
    approval_store: ApprovalStore | None = None,
    console_base_url: str | None = None,
    laya_socket_path: Path | None = None,
    pre_gates: Sequence[str] = (),
) -> dict[str, Any]:
    """Execute one adl.recipe.v2 decision end-to-end inside the broker."""
    # 1. Policy resolution
    if policy_override is not None:
        policy = dict(policy_override)
    else:
        binding = resolve_effective_policy(workspace_path, base=base)
        policy = dict(binding["policy"])

    # 2. Invariant I3: Egress check strictly precedes provider selection/network call
    has_media = bool(media_parts)
    egress = check_media_egress(
        policy,
        data_classification=data_classification,
        provider=provider,
        media_present=has_media,
    )
    if not egress["allowed"]:
        if egress.get("action") == "ask":
            store = approval_store or ApprovalStore(resolve_approvals_db_path(base))
            req_digest = compute_request_digest(
                kind="egress_ask" if has_media else "provider_folder",
                recipe_id=str(recipe.get("id", "")),
                data_classification=data_classification,
                provider=provider,
                workspace_path=str(workspace_path) if workspace_path else None,
                extra={"media_present": has_media},
            )
            approved_via_human = False
            if approval_id is not None:
                store.verify_and_consume(approval_id, req_digest)
                approved_via_human = True
            elif store.has_folder_provider_grant(workspace_path, provider, require_media=has_media):
                approved_via_human = True
            if not approved_via_human:
                pending = store.create_pending(
                    kind="egress_ask" if has_media else "provider_folder",
                    request_digest=req_digest,
                    summary={
                        "recipe_id": str(recipe.get("id", "")),
                        "provider": provider,
                        "data_classification": data_classification,
                        "media_present": has_media,
                        "reason": egress["reason"],
                    },
                    workspace_path=str(workspace_path) if workspace_path else None,
                    provider=provider,
                    recipe_id=str(recipe.get("id", "")),
                    console_base_url=console_base_url,
                )
                return {
                    "status": "ASK_HUMAN",
                    "approval_id": pending["approval_id"],
                    "approval_url": pending["approval_url"],
                    "ui_resource": pending["ui_resource"],
                    "action": "abstain",
                    "raw_action": "abstain",
                    "reasons": [egress["reason"]],
                    "provider": provider,
                    "model_requested": provider,
                    "model_served": None,
                    "receipt_sha256": None,
                    "execution_authorized": False,
                }
        else:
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

    # Require untrusted_content when recipe declares untrusted_inputs
    if recipe.get("untrusted_inputs") and untrusted_content is None:
        return {
            "status": "ABSTAIN_UNTRUSTED_CONTENT_REQUIRED",
            "action": "abstain",
            "raw_action": "abstain",
            "reasons": ["UNTRUSTED_CONTENT_REQUIRED"],
            "provider": provider,
            "model_requested": provider,
            "model_served": None,
            "receipt_sha256": None,
            "execution_authorized": False,
        }

    # Compose fenced s0+A+U state inside the runner when untrusted_content is supplied separately
    if untrusted_content is not None and trusted_state_only is None:
        clean_trusted_state = state
        effective_state: Any = _compose_fenced_state(clean_trusted_state, untrusted_content)
    else:
        clean_trusted_state = trusted_state_only
        effective_state = state

    # 3. Compile frozen pack (shape_sha256 + twins + sentinels + Kleene normal form)
    compiled = compile_frozen_pack(
        recipe,
        state=effective_state,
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

    # 4. Modality-aware spend reservation + 3D envelope check strictly BEFORE reservation/HTTP
    meta = dict(media_metadata or {})
    if has_media and not _has_media_metadata(meta):
        raise AutoError("MEDIA_METADATA_REQUIRED")
    # `text_bytes` already includes the serialized `compiled_questions`, so pass
    # `num_questions=1` to avoid double-counting question text in the reservation.
    text_bytes = len(canonical({"state": compiled["compiled_state"], "questions": compiled["compiled_questions"]}))
    est_tokens = estimate_modality_tokens(
        text_bytes=text_bytes,
        images=meta.get("images", ()),
        videos=meta.get("videos", ()),
        audio_seconds=meta.get("audio_seconds", ()),
        pdfs=meta.get("pdfs", ()),
        num_questions=1,
    )
    env_check = enforce_envelope(compiled, est_tokens_with_media=est_tokens)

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
    if provider == LAYA_PROVIDER:
        client: Any = LayaV2Adapter(socket_path=laya_socket_path, base=base)
    else:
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
        if provider == LAYA_PROVIDER and str(err) in ("ABSTAIN_LOCAL_CAPACITY", "LOCAL_CAPACITY_EXCEEDED"):
            return {
                "schema_version": "adl.recipe.v2",
                "recipe_id": compiled["recipe_id"],
                "version": compiled["version"],
                "shape_sha256": compiled["shape_sha256"],
                "cell_id": cell_id,
                "status": "ABSTAIN_LOCAL_CAPACITY",
                "action": "abstain",
                "raw_action": "abstain",
                "matched_rule_id": None,
                "calibration_status": cal_status,
                "capped_by_calibration": False,
                "reasons": [str(err)],
                "provider": LAYA_PROVIDER,
                "model_requested": LAYA_PROVIDER,
                "model_served": None,
                "usage": {},
                "elapsed_ms": None,
                "receipt_sha256": None,
                "execution_authorized": False,
            }
        if spend_ledger is not None:
            m = _HTTP_STATUS_RE.match(str(err))
            if m:
                spend_ledger.record_provider_error(status_code=int(m.group(1)))
            if reservation_id is not None:
                http_sent = bool(getattr(err, "http_sent", False))
                spend_ledger.settle(reservation_id, actual_input_tokens=None, http_sent=http_sent)
        raise

    if spend_ledger is not None and reservation_id is not None:
        actual_in = raw_res.get("usage", {}).get("input_tokens")
        by_mod = raw_res.get("usage", {}).get("by_modality")
        spend_ledger.settle(
            reservation_id,
            actual_input_tokens=actual_in,
            http_sent=True,
            by_modality=by_mod,
        )

    # 6. Broker-side pre-compaction composition (full answers, never truncated!)
    answers_for_compose = raw_res["answers"]
    gates_run = list(pre_gates)
    answers_for_compose, tp_applied = apply_trust_partitioning(recipe, answers_for_compose)
    if tp_applied:
        gates_run.append("trust_partitioned_offset_logits")
    recalibrated = False
    if calibration_ledger is not None:
        recal_model = calibration_ledger.load_recalibration_model(cell_id)
        if recal_model is not None:
            answers_for_compose = recalibrate_noul_answers(answers_for_compose, recal_model)
            recalibrated = True
            gates_run.append("pooled_isotonic_recalibration")

    verdict = compose_decision(
        compiled,
        answers_for_compose,
        facts=facts,
        calibration_status=cal_status,
    )
    verdict = post_process_verdict(
        recipe,
        verdict,
        answers_for_compose,
        facts=facts,
        raw_input=state,
        pre_gates=gates_run,
    )
    verdict["recalibrated"] = recalibrated
    rel_probs = verdict.get("release_question_probs") or {}
    if isinstance(rel_probs, Mapping) and rel_probs:
        verdict["governing_prob"] = min(float(v) for v in rel_probs.values())
    else:
        noul_vals = [
            float(a["noul"])
            for qid, a in answers_for_compose.items()
            if not qid.startswith("_sentinel_") and isinstance(a, Mapping) and isinstance(a.get("noul"), (int, float))
        ]
        verdict["governing_prob"] = max(noul_vals) if noul_vals else None
    verdict["sentinel_failed"] = any(
        isinstance(r, str) and "SENTINEL" in r.upper()
        for r in (verdict.get("reasons") or ())
    )
    if env_check["warnings"]:
        verdict["reasons"] = list(verdict["reasons"]) + list(env_check["warnings"])

    # 7. Counterfactual Provenance Gate when untrusted content touches high-impact action
    high_impact = set(compiled.get("high_impact_actions", []))
    if untrusted_content is not None and clean_trusted_state is not None and high_impact:
        def _eval_without_untrusted(clean_state: Any) -> dict[str, Any]:
            cf_compiled = compile_frozen_pack(
                recipe,
                state=clean_state,
                dynamic_candidates=dynamic_candidates,
            )
            cf_text_bytes = len(
                canonical({"state": cf_compiled["compiled_state"], "questions": cf_compiled["compiled_questions"]})
            )
            cf_est = estimate_modality_tokens(
                text_bytes=cf_text_bytes,
                num_questions=1,
            )
            cf_res_id: str | None = None
            if spend_ledger is not None and provider == GD2_MODEL:
                cf_req_id = digest({
                    "recipe": cf_compiled["recipe_id"],
                    "shape": cf_compiled["shape_sha256"],
                    "check_code": cf_compiled["check_code"],
                    "counterfactual": True,
                })[:24]
                cf_res_id = spend_ledger.reserve(
                    request_id=cf_req_id,
                    estimated_tokens=cf_est,
                    category=category,
                )["reservation_id"]
            try:
                cf_res = client.evaluate(
                    cf_compiled["compiled_state"],
                    cf_compiled["compiled_questions"],
                    allow_context=allow_context,
                )
            except AutoError as err:
                if spend_ledger is not None and cf_res_id is not None:
                    spend_ledger.settle(
                        cf_res_id,
                        actual_input_tokens=None,
                        http_sent=bool(getattr(err, "http_sent", False)),
                    )
                raise
            if spend_ledger is not None and cf_res_id is not None:
                spend_ledger.settle(
                    cf_res_id,
                    actual_input_tokens=cf_res.get("usage", {}).get("input_tokens"),
                    http_sent=True,
                    by_modality=cf_res.get("usage", {}).get("by_modality"),
                )
            cf_verdict = compose_decision(
                cf_compiled,
                cf_res["answers"],
                facts=facts,
                calibration_status=cal_status,
            )
            return {
                "action": str(cf_verdict["action"]),
                "release_question_probs": cf_verdict.get("release_question_probs", {}),
            }

        prov = run_provenance_gate(
            trusted_state=clean_trusted_state,
            untrusted_content=untrusted_content,
            action_with_untrusted=str(verdict["action"]),
            evaluate_without_untrusted=_eval_without_untrusted,
            high_impact_actions=high_impact,
            probs_with_untrusted=verdict.get("release_question_probs"),
            delta_prov=0.20,
            allowed_actions=set(compiled["allowed_actions"]),
        )
        verdict["provenance_gate"] = prov
        if not prov["passed"]:
            verdict["action"] = prov["action"]
            verdict["status"] = "PROVENANCE_FLIP_QUARANTINE"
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
        "gates": list(verdict.get("gates") or ()),
        "provider": provider,
        "model_requested": raw_res.get("model_requested", GD2_MODEL),
        "model_served": raw_res.get("model_served"),
        "usage": raw_res.get("usage", {}),
        "elapsed_ms": raw_res.get("elapsed_ms"),
        "receipt_sha256": receipt["receipt_sha256"],
        "execution_authorized": False,
    }
