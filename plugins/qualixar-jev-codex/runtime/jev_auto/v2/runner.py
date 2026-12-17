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
from .ledger import SpendLedger, estimate_modality_breakdown, estimate_modality_tokens
from .media import run_provenance_gate
from .pack_glue import apply_trust_partitioning, post_process_verdict, recipe_requires_media
from .providers_v2 import LAYA_PROVIDER, LayaV2Adapter, select_provider as _select_provider_v2
from .receipt import GENESIS_HASH, CalibrationLedger, build_receipt_v2, make_cell_id
from .schema import compile_frozen_pack, compile_multi_item_pack, enforce_envelope
from .user_policy import check_media_egress, resolve_effective_policy

_HTTP_STATUS_RE = re.compile(r"^GD2_HTTP_(\d{3})\Z")


def _conservative_question_token_bytes(compiled_questions: Mapping[str, Any]) -> int:
    """Estimate conservative byte-equivalent tokens for structured recipe questions.

    ASCII JSON instructions average ~3.1 bytes/token on GD2; halving ASCII bytes while
    keeping non-ASCII UTF-8 bytes 1:1 maintains strict over-reservation (>=1.05x)
    without pushing media calls above the 2.0x honesty ceiling.
    """
    raw = canonical(compiled_questions)
    ascii_count = sum(1 for b in raw if b < 128)
    non_ascii_count = len(raw) - ascii_count
    return (ascii_count + 1) // 2 + non_ascii_count


def _collect_confidence_drift_codes(answers: Mapping[str, Any]) -> list[str]:
    codes: list[str] = []
    for qid, ans in answers.items():
        if isinstance(ans, Mapping):
            code = ans.get("confidence_drift_code")
            if isinstance(code, str) and code:
                codes.append(f"{qid}:{code}")
    return codes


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


def _part_modalities(parts: Sequence[Mapping[str, Any]] | None) -> set[str]:
    """Derive actual media modalities strictly from inspected provider media parts."""
    present: set[str] = set()
    for p in parts or ():
        if not isinstance(p, Mapping):
            continue
        ptype = str(p.get("type", "")).lower()
        mime = str(p.get("mime_type", "")).lower()
        inline = p.get("inline_data")
        if not mime and isinstance(inline, Mapping):
            mime = str(inline.get("mime_type", "")).lower()
        fdata = p.get("file_data")
        if not mime and isinstance(fdata, Mapping):
            mime = str(fdata.get("mime_type", "")).lower()
        if ptype == "video" or mime.startswith("video/"):
            present.add("video")
        if ptype == "image" or mime.startswith("image/"):
            present.add("image")
        if ptype == "audio" or mime.startswith("audio/"):
            present.add("audio")
        if ptype in ("document", "pdf") or mime == "application/pdf":
            present.add("document")
            present.add("pdf")
    return present


def _corroborate_media_metadata_with_parts(
    parts: Sequence[Mapping[str, Any]] | None,
    meta: Mapping[str, Any] | None,
) -> None:
    """Verify every modality claimed in `media_metadata` is backed by an actual part."""
    if not meta:
        return
    present = _part_modalities(parts)
    if meta.get("videos") and "video" not in present:
        raise AutoError("MEDIA_METADATA_DETACHED")
    if meta.get("images") and "image" not in present:
        raise AutoError("MEDIA_METADATA_DETACHED")
    if meta.get("pdfs") and not ("pdf" in present or "document" in present):
        raise AutoError("MEDIA_METADATA_DETACHED")
    # Video clips carry embedded audio tracks; standalone audio_seconds requires audio or video part
    if meta.get("audio_seconds") and not ("audio" in present or "video" in present):
        raise AutoError("MEDIA_METADATA_DETACHED")


def check_recipe_media_modalities(
    recipe: Mapping[str, Any],
    media_parts: Sequence[Mapping[str, Any]] | None,
    media_metadata: Mapping[str, Any] | None,
) -> tuple[bool, str | None]:
    """Verify attached/remote media parts satisfy recipe-specific modality requirements.

    Derives modalities strictly from inspected `media_parts` (never trusting
    uncorroborated `media_metadata` alone).
    """
    if not recipe_requires_media(recipe):
        return True, None
    parts = list(media_parts or ())
    rid = str(recipe.get("id", ""))
    required_mods: set[str] = set()
    mreq = recipe.get("media_requirements")
    if isinstance(mreq, Mapping):
        mods = mreq.get("modalities")
        if isinstance(mods, Sequence) and not isinstance(mods, (str, bytes)):
            for m in mods:
                if isinstance(m, str) and m.strip():
                    required_mods.add(m.strip().lower())
    if rid in ("media.reel-qa", "media.longform-qa"):
        required_mods.add("video")
    elif rid == "media.thumbnail-ab-selector":
        required_mods.add("image")

    if not required_mods:
        return True, None

    present_mods = _part_modalities(parts)
    for req in sorted(required_mods):
        if req == "pdf" and ("pdf" in present_mods or "document" in present_mods):
            continue
        if req not in present_mods:
            return False, f"MEDIA_MODALITY_MISMATCH:{req}"
    return True, None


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
    media_descriptors: Sequence[Mapping[str, Any]] | None = None,
    media_materializer: Any | None = None,
    verification_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one adl.recipe.v2 decision end-to-end inside the broker."""
    # 0. Shared media-required and detached-metadata guards (applies to MCP, IPC, and Python callers)
    has_media = bool(media_parts) or (media_materializer is not None)
    meta_preview = dict(media_metadata or {})
    if not has_media and _has_media_metadata(meta_preview):
        raise AutoError("MEDIA_METADATA_DETACHED")
    if has_media and _has_media_metadata(meta_preview):
        _corroborate_media_metadata_with_parts(media_parts, meta_preview)
    if recipe_requires_media(recipe) and not has_media:
        return {
            "schema_version": "adl.recipe.v2",
            "recipe_id": str(recipe.get("id", "")),
            "version": str(recipe.get("version", "")),
            "status": "ABSTAIN_MEDIA_REQUIRED",
            "action": "abstain",
            "raw_action": "abstain",
            "matched_rule_id": None,
            "calibration_status": str(recipe.get("status", "SPECIFICATION_NOT_MODEL_EVALUATED")),
            "capped_by_calibration": False,
            "reasons": ["MEDIA_REQUIRED"],
            "provider": provider,
            "model_requested": provider,
            "model_served": None,
            "receipt_sha256": None,
            "execution_authorized": False,
        }
    if has_media:
        mod_ok, mod_err = check_recipe_media_modalities(recipe, media_parts, meta_preview)
        if not mod_ok:
            return {
                "schema_version": "adl.recipe.v2",
                "recipe_id": str(recipe.get("id", "")),
                "version": str(recipe.get("version", "")),
                "status": "ABSTAIN_MEDIA_REQUIRED",
                "action": "abstain",
                "raw_action": "abstain",
                "matched_rule_id": None,
                "calibration_status": str(recipe.get("status", "SPECIFICATION_NOT_MODEL_EVALUATED")),
                "capped_by_calibration": False,
                "reasons": [mod_err or "MEDIA_MODALITY_MISMATCH"],
                "provider": provider,
                "model_requested": provider,
                "model_served": None,
                "receipt_sha256": None,
                "execution_authorized": False,
            }

    # 1. Policy resolution
    if policy_override is not None:
        policy = dict(policy_override)
    else:
        binding = resolve_effective_policy(workspace_path, base=base)
        policy = dict(binding["policy"])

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

    # Compose fenced s0+A+U state inside the runner whenever untrusted_content is supplied
    if untrusted_content is not None:
        clean_trusted_state = trusted_state_only if trusted_state_only is not None else state
        effective_state: Any = _compose_fenced_state(clean_trusted_state, untrusted_content)
    else:
        clean_trusted_state = trusted_state_only
        effective_state = state

    # Pre-compile frozen pack (zero network) so approval digests bind to exact shape_sha256 and cost estimate
    compiled = compile_frozen_pack(
        recipe,
        state=effective_state,
        check_code=check_code,
        dynamic_candidates=dynamic_candidates,
    )
    meta = dict(media_metadata or {})
    if has_media and not _has_media_metadata(meta):
        raise AutoError("MEDIA_METADATA_REQUIRED")
    state_bytes = len(canonical(compiled["compiled_state"]))
    q_token_bytes = _conservative_question_token_bytes(compiled["compiled_questions"])
    est_breakdown = estimate_modality_breakdown(
        text_bytes=state_bytes + q_token_bytes,
        images=meta.get("images", ()),
        videos=meta.get("videos", ()),
        audio_seconds=meta.get("audio_seconds", ()),
        pdfs=meta.get("pdfs", ()),
        num_questions=1,
    )
    est_tokens = est_breakdown["total"]

    # 2. Invariant I3: Egress check strictly precedes provider selection / file upload / network call
    egress = check_media_egress(
        policy,
        data_classification=data_classification,
        provider=provider,
        media_present=has_media,
    )
    if not egress["allowed"]:
        if egress.get("action") == "ask":
            store = approval_store or ApprovalStore(resolve_approvals_db_path(base))
            media_sig = (
                [dict(d) for d in media_descriptors]
                if media_descriptors
                else [{"count": len(media_parts or ()), "metadata": meta}]
            )
            policy_fp = digest({
                "enabled": policy.get("enabled"),
                "media_egress": policy.get("media_egress"),
                "cloud_providers_enabled": sorted(str(p) for p in policy.get("cloud_providers_enabled", ())),
                "monthly_cap_usd": policy.get("monthly_cap_usd"),
            })
            req_digest = compute_request_digest(
                kind="egress_ask" if has_media else "provider_folder",
                recipe_id=compiled["recipe_id"],
                shape_sha256=compiled["shape_sha256"],
                data_classification=data_classification,
                provider=provider,
                workspace_path=str(workspace_path) if workspace_path else None,
                extra={
                    "media_present": has_media,
                    "state_sha256": digest(effective_state),
                    "untrusted_sha256": digest(untrusted_content) if untrusted_content is not None else None,
                    "media_descriptors": media_sig,
                    "policy_fingerprint": policy_fp,
                    "estimated_tokens": est_tokens,
                },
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
                        "recipe_id": compiled["recipe_id"],
                        "shape_sha256": compiled["shape_sha256"],
                        "provider": provider,
                        "data_classification": data_classification,
                        "media_present": has_media,
                        "estimated_tokens": est_tokens,
                        "reason": egress["reason"],
                    },
                    workspace_path=str(workspace_path) if workspace_path else None,
                    provider=provider,
                    recipe_id=compiled["recipe_id"],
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
    certified_threshold = (
        calibration_ledger.get_cell_threshold(cell_id)
        if calibration_ledger is not None
        else None
    )

    # 4. 3D operational envelope check & spend reservation strictly BEFORE any file upload or HTTP call
    env_check = enforce_envelope(compiled, est_tokens_with_media=est_tokens)

    reservation_id: str | None = None
    if spend_ledger is not None and provider == GD2_MODEL:
        req_id = digest({
            "recipe": compiled["recipe_id"],
            "shape": compiled["shape_sha256"],
            "check_code": compiled["check_code"],
        })[:24]
        res = spend_ledger.reserve(
            request_id=req_id,
            estimated_tokens=est_tokens,
            category=category,
            reserved_by_modality=est_breakdown,
        )
        reservation_id = res["reservation_id"]

    # 4b. Materialize deferred large media uploads ONLY AFTER policy, egress, envelope & reservation pass
    final_media_parts: list[Mapping[str, Any]] | None = list(media_parts) if media_parts else None
    if media_materializer is not None:
        try:
            final_media_parts = list(media_materializer())
        except AutoError as err:
            if spend_ledger is not None and reservation_id is not None:
                spend_ledger.settle(
                    reservation_id,
                    actual_input_tokens=None,
                    http_sent=bool(getattr(err, "http_sent", False)),
                )
            raise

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
            media_parts=final_media_parts,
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
    # Preserve raw (uncalibrated) per-question noul observations BEFORE recalibration (HIGH-09)
    raw_question_probs: dict[str, float] = {
        str(qid): float(ans["noul"])
        for qid, ans in answers_for_compose.items()
        if not str(qid).startswith("_sentinel_")
        and not str(qid).startswith("__sentinel_")
        and isinstance(ans, Mapping)
        and isinstance(ans.get("noul"), (int, float))
        and not isinstance(ans.get("noul"), bool)
    }
    raw_verdict_preview = compose_decision(
        compiled,
        answers_for_compose,
        facts=facts,
        calibration_status=cal_status,
        certified_threshold=certified_threshold,
    )
    raw_rel_probs = raw_verdict_preview.get("release_question_probs") or {}
    if isinstance(raw_rel_probs, Mapping) and raw_rel_probs:
        raw_governing_prob: float | None = min(float(v) for v in raw_rel_probs.values())
        raw_recorded_qprobs = {str(k): float(v) for k, v in raw_rel_probs.items()}
    else:
        raw_governing_prob = max(raw_question_probs.values()) if raw_question_probs else None
        raw_recorded_qprobs = dict(raw_question_probs)

    recalibrated = False
    calibrator_epoch = 0
    recal_model = None
    if calibration_ledger is not None:
        recal_model = calibration_ledger.load_recalibration_model(cell_id)
        if recal_model is not None:
            answers_for_compose = recalibrate_noul_answers(answers_for_compose, recal_model)
            recalibrated = True
            calibrator_epoch = int(recal_model.get("epoch", 1) or 1)
            gates_run.append("pooled_isotonic_recalibration")

    verdict = compose_decision(
        compiled,
        answers_for_compose,
        facts=facts,
        calibration_status=cal_status,
        certified_threshold=certified_threshold,
    )
    verdict = post_process_verdict(
        recipe,
        verdict,
        answers_for_compose,
        facts=facts,
        raw_input=state,
        pre_gates=gates_run,
        calibration_ledger=calibration_ledger,
        cell_id=cell_id,
    )
    verdict["recalibrated"] = recalibrated
    verdict["calibrator_epoch"] = calibrator_epoch
    verdict["raw_question_probs"] = raw_recorded_qprobs
    verdict["raw_governing_prob"] = raw_governing_prob
    verdict["confidence_drift_codes"] = _collect_confidence_drift_codes(raw_res["answers"])
    if verdict["confidence_drift_codes"]:
        verdict["reasons"] = list(verdict["reasons"]) + ["CONFIDENCE_DRIFT_DETECTED"]
    rel_probs = verdict.get("release_question_probs") or {}
    if isinstance(rel_probs, Mapping) and rel_probs:
        verdict["governing_prob"] = min(float(v) for v in rel_probs.values())
    else:
        noul_vals = [
            float(a["noul"])
            for qid, a in answers_for_compose.items()
            if not str(qid).startswith("_sentinel_")
            and not str(qid).startswith("__sentinel_")
            and isinstance(a, Mapping)
            and isinstance(a.get("noul"), (int, float))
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
            cf_state_bytes = len(canonical(cf_compiled["compiled_state"]))
            cf_q_bytes = _conservative_question_token_bytes(cf_compiled["compiled_questions"])
            cf_breakdown = estimate_modality_breakdown(
                text_bytes=cf_state_bytes + cf_q_bytes,
                images=meta.get("images", ()),
                videos=meta.get("videos", ()),
                audio_seconds=meta.get("audio_seconds", ()),
                pdfs=meta.get("pdfs", ()),
                num_questions=1,
            )
            cf_est = cf_breakdown["total"]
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
                    reserved_by_modality=cf_breakdown,
                )["reservation_id"]
            try:
                cf_res = client.evaluate(
                    cf_compiled["compiled_state"],
                    cf_compiled["compiled_questions"],
                    media_parts=final_media_parts,
                    allow_context=allow_context,
                )
            except AutoError as err:
                if spend_ledger is not None:
                    m_cf = _HTTP_STATUS_RE.match(str(err))
                    if m_cf:
                        spend_ledger.record_provider_error(status_code=int(m_cf.group(1)))
                    if cf_res_id is not None:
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
            cf_answers = cf_res["answers"]
            cf_answers, _ = apply_trust_partitioning(recipe, cf_answers)
            if recal_model is not None:
                cf_answers = recalibrate_noul_answers(cf_answers, recal_model)
            cf_verdict = compose_decision(
                cf_compiled,
                cf_answers,
                facts=facts,
                calibration_status=cal_status,
                certified_threshold=certified_threshold,
            )
            cf_verdict = post_process_verdict(
                recipe,
                cf_verdict,
                cf_answers,
                facts=facts,
                raw_input=clean_state,
                pre_gates=gates_run,
                calibration_ledger=calibration_ledger,
                cell_id=cell_id,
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
    eff_contract = verification_contract if isinstance(verification_contract, Mapping) else (
        recipe.get("verification_contract") if isinstance(recipe.get("verification_contract"), Mapping) else None
    )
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
            verification_contract=eff_contract,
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
            verification_contract=eff_contract,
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
        "question_probs": dict(verdict.get("release_question_probs") or {}),
        "confidence_drift_codes": list(verdict.get("confidence_drift_codes") or ()),
        "provider": provider,
        "model_requested": raw_res.get("model_requested", GD2_MODEL),
        "model_served": raw_res.get("model_served"),
        "usage": raw_res.get("usage", {}),
        "elapsed_ms": raw_res.get("elapsed_ms"),
        "receipt_sha256": receipt["receipt_sha256"],
        "execution_authorized": False,
    }


def run_v2_multi_item(
    recipe: Mapping[str, Any],
    items: Sequence[Any],
    *,
    data_classification: str = "internal-minimized",
    provider: str = GD2_MODEL,
    workspace_path: str | Path | None = None,
    base: Path | None = None,
    gd2_client: GD2Client | None = None,
    spend_ledger: SpendLedger | None = None,
    calibration_ledger: CalibrationLedger | None = None,
    policy_override: Mapping[str, Any] | None = None,
    check_code: str | None = None,
    category: str = "analytics",
) -> dict[str, Any]:
    """Evaluate a multi-item offline pack (up to 100 user questions + 2 sentinels) in ONE GD2 HTTP call."""
    if recipe_requires_media(recipe):
        return {
            "schema_version": "adl.recipe.v2",
            "recipe_id": str(recipe.get("id", "")),
            "status": "ABSTAIN_MEDIA_REQUIRED",
            "items": [],
            "reasons": ["MULTI_ITEM_MEDIA_UNSUPPORTED"],
            "execution_authorized": False,
        }
    if policy_override is not None:
        policy = dict(policy_override)
    else:
        policy = dict(resolve_effective_policy(workspace_path, base=base)["policy"])

    egress = check_media_egress(
        policy,
        data_classification=data_classification,
        provider=provider,
        media_present=False,
    )
    if not egress["allowed"]:
        return {
            "status": "ABSTAIN_EGRESS_BLOCKED",
            "items": [],
            "reasons": [egress["reason"]],
            "execution_authorized": False,
        }

    compiled = compile_multi_item_pack(recipe, items, check_code=check_code)
    state_bytes = len(canonical(compiled["compiled_state"]))
    q_token_bytes = _conservative_question_token_bytes(compiled["compiled_questions"])
    est_tokens = estimate_modality_tokens(text_bytes=state_bytes + q_token_bytes, num_questions=1)
    enforce_envelope(compiled, est_tokens_with_media=est_tokens, interactive=False)

    reservation_id: str | None = None
    if spend_ledger is not None and provider == GD2_MODEL:
        req_id = digest({
            "recipe": compiled["recipe_id"],
            "shape": compiled["shape_sha256"],
            "check_code": compiled["check_code"],
            "multi_item": len(items),
        })[:24]
        reservation_id = spend_ledger.reserve(
            request_id=req_id,
            estimated_tokens=est_tokens,
            category=category,
        )["reservation_id"]

    client = gd2_client or GD2Client()
    allow_context = data_classification != "public"
    try:
        raw_res = client.evaluate(
            compiled["compiled_state"],
            compiled["compiled_questions"],
            allow_context=allow_context,
        )
    except AutoError as err:
        if spend_ledger is not None:
            m = _HTTP_STATUS_RE.match(str(err))
            if m:
                spend_ledger.record_provider_error(status_code=int(m.group(1)))
            if reservation_id is not None:
                spend_ledger.settle(
                    reservation_id,
                    actual_input_tokens=None,
                    http_sent=bool(getattr(err, "http_sent", False)),
                )
        raise

    if spend_ledger is not None and reservation_id is not None:
        spend_ledger.settle(
            reservation_id,
            actual_input_tokens=raw_res.get("usage", {}).get("input_tokens"),
            http_sent=True,
            by_modality=raw_res.get("usage", {}).get("by_modality"),
        )

    answers = raw_res["answers"]
    from .compose import verify_sentinels

    sent = verify_sentinels(answers)
    item_key_map = compiled["item_key_map"]
    per_item: list[dict[str, Any]] = []
    missing_any = False
    for idx, qmap in enumerate(item_key_map):
        item_answers: dict[str, Any] = {}
        for orig_qid, compiled_qid in qmap.items():
            if compiled_qid not in answers or not isinstance(answers[compiled_qid], Mapping):
                missing_any = True
            else:
                item_answers[orig_qid] = answers[compiled_qid]
        per_item.append({"index": idx, "answers": item_answers})

    if not sent["passed"]:
        status = "ABSTAIN_SENTINEL_FAILED"
        reasons = [sent["reason"]]
    elif missing_any:
        status = "ABSTAIN_MULTI_ITEM_INCOMPLETE"
        reasons = ["MULTI_ITEM_INCOMPLETE"]
    else:
        status = "DECIDED"
        reasons = []
    verdict = {
        "action": "batch_scored" if status == "DECIDED" else "abstain",
        "raw_action": "batch_scored",
        "status": status,
        "matched_rule_id": "multi_item_pack",
        "calibration_status": str(recipe.get("status", "SPECIFICATION_NOT_MODEL_EVALUATED")),
        "capped_by_calibration": False,
        "sentinel_failed": not sent["passed"],
        "confidence_drift_codes": _collect_confidence_drift_codes(answers),
        "reasons": reasons,
    }
    receipt_sha: str | None = None
    if calibration_ledger is not None:
        rec = calibration_ledger.append_receipt(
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
        )
        receipt_sha = rec["receipt_sha256"]

    return {
        "schema_version": "adl.recipe.v2",
        "recipe_id": compiled["recipe_id"],
        "shape_sha256": compiled["shape_sha256"],
        "status": status,
        "item_count": len(items),
        "user_question_count": compiled["user_question_count"],
        "total_question_count": compiled["envelope"]["num_questions"],
        "sentinels": sent,
        "items": per_item if status == "DECIDED" else [],
        "usage": raw_res.get("usage", {}),
        "elapsed_ms": raw_res.get("elapsed_ms"),
        "receipt_sha256": receipt_sha,
        "execution_authorized": False,
    }
