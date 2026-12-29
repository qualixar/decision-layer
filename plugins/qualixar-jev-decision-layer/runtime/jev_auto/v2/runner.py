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

from ..common import AutoError, canonical, digest, require_clean
from .approvals import ApprovalStore, compute_request_digest, resolve_approvals_db_path
from .calibration import apply_pooled_isotonic
from .compose import compose_decision, verify_sentinels
from .decision_cache import DecisionCache, build_decision_cache_key
from .gd2 import GD2_MODEL, GD2Client
from .jev_v2 import JEV_MODEL, JEV_NANO_USD_PER_INPUT_TOKEN, JEV_PROVIDER, JevV2Client
from .ledger import GD2_NANO_USD_PER_INPUT_TOKEN, SpendLedger, estimate_modality_breakdown, estimate_modality_tokens
from .media import (
    delete_file_from_gemini_files_api,
    run_provenance_gate,
    screen_raw_html_directives,
)
from .pack_glue import apply_trust_partitioning, post_process_verdict, recipe_requires_media
from .providers_v2 import CLOUD_ENGINES, LAYA_PROVIDER, LayaV2Adapter, select_provider as _select_provider_v2
from .receipt import (
    GENESIS_HASH,
    CalibrationLedger,
    build_receipt_v2,
    compute_git_tree_sha256,
    make_cell_id,
)
from .schema import (
    BATCH_INJECTION_KEY,
    aggregate_sweep_answers,
    SENTINEL_MODE_HEX,
    SENTINEL_MODE_LOCAL_SEMANTIC,
    compile_frozen_pack,
    compile_multi_item_pack,
    compile_sweep_pack,
    enforce_envelope,
)
from .user_policy import _canonical_fs_path, check_media_egress, resolve_effective_policy, user_policy_path

_HTTP_STATUS_RE = re.compile(r"^GD2_HTTP_(\d{3})\Z")



def _model_for(provider: str) -> str:
    """The pinned model id an engine is asked for; part of every calibration cell id."""
    return {GD2_MODEL: GD2_MODEL, JEV_PROVIDER: JEV_MODEL}.get(provider, provider)


def _rate_for(provider: str) -> int:
    """Nano-USD per input token, so a reservation and its settlement use one rate."""
    return JEV_NANO_USD_PER_INPUT_TOKEN if provider == JEV_PROVIDER else GD2_NANO_USD_PER_INPUT_TOKEN


def _cloud_client(provider: str, gd2_client: Any | None, jev_client: Any | None) -> Any:
    """The client for a cloud engine; tests inject either one."""
    if provider == JEV_PROVIDER:
        return jev_client or JevV2Client()
    return gd2_client or GD2Client()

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
    if rid in ("media.reel-qa", "media.longform-qa", "media.temporal-defect-sweep"):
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
    jev_client: JevV2Client | None = None,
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
    uploaded_file_names: list[str] | None = None,
    fact_provenance: Mapping[str, Any] | None = None,
    verification_contract: Mapping[str, Any] | None = None,
    verification_contract_id: str | None = None,
    decision_cache: DecisionCache | None = None,
    cascade: bool = False,
    cascade_band: tuple[float, float] = (0.35, 0.75),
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
    sentinel_mode = SENTINEL_MODE_LOCAL_SEMANTIC if provider == LAYA_PROVIDER else SENTINEL_MODE_HEX
    compiled = compile_frozen_pack(
        recipe,
        state=effective_state,
        check_code=check_code,
        dynamic_candidates=dynamic_candidates,
        sentinel_mode=sentinel_mode,
    )
    # Resolve pre-registered verification_contract_id from CalibrationLedger (F-003)
    resolved_contract: dict[str, Any] | None = None
    if verification_contract_id is not None:
        if calibration_ledger is None:
            raise AutoError("VERIFICATION_CONTRACT_UNKNOWN")
        c_row = calibration_ledger.get_verification_contract(verification_contract_id)
        if c_row is None:
            raise AutoError("VERIFICATION_CONTRACT_UNKNOWN")
        if str(c_row["recipe_id"]) != str(recipe.get("id", "")):
            raise AutoError("VERIFICATION_CONTRACT_SCOPE")
        if workspace_path is not None:
            ws_canon = str(_canonical_fs_path(workspace_path))
            if ws_canon != str(c_row["workspace_path"]):
                raise AutoError("VERIFICATION_CONTRACT_SCOPE")
        tree_sha = compute_git_tree_sha256(c_row["cwd"])
        resolved_contract = {
            **c_row,
            "git_tree_sha256": tree_sha,
        }
    elif isinstance(verification_contract, Mapping):
        resolved_contract = dict(verification_contract)
    elif isinstance(recipe.get("verification_contract"), Mapping):
        resolved_contract = dict(recipe["verification_contract"])

    # Compute adaptive margins from ledger (F-009)
    margins_map = spend_ledger.adaptive_margins() if (spend_ledger is not None and hasattr(spend_ledger, "adaptive_margins")) else None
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
        margins_by_modality=margins_map,
    )
    est_tokens = est_breakdown["total"]
    policy_fp = digest({
        "enabled": policy.get("enabled"),
        "media_egress": policy.get("media_egress"),
        "cloud_providers_enabled": sorted(str(p) for p in policy.get("cloud_providers_enabled", ())),
        "monthly_cap_usd": policy.get("monthly_cap_usd"),
        "default_data_classification": policy.get("default_data_classification"),
    })
    pol_mtime: float | None = None
    try:
        pp = user_policy_path(base)
        if pp.is_file():
            pol_mtime = pp.stat().st_mtime
    except OSError:
        pol_mtime = None

    # 2. Invariant I3: Egress check strictly precedes provider selection / file upload / network call
    pending_approval_to_consume: tuple[ApprovalStore, str, str] | None = None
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
                # F-037: Verify BEFORE call, consume ONLY AFTER provider response/refusal!
                store.verify_approval(approval_id, req_digest)
                pending_approval_to_consume = (store, approval_id, req_digest)
                approved_via_human = True
            elif store.has_folder_provider_grant(workspace_path, provider, require_media=has_media):
                approved_via_human = True
            if not approved_via_human:
                media_files_summary = [
                    {
                        "name": Path(str(d.get("source_path") or d.get("path") or d.get("uri") or "")).name,
                        "size_bytes": d.get("size_bytes", d.get("size", 0)),
                        "sha256": str(d.get("sha256", ""))[:12],
                        "masked": bool(d.get("masked", False)),
                    }
                    for d in (media_descriptors or ())
                ]
                pending = store.create_pending(
                    kind="egress_ask" if has_media else "provider_folder",
                    request_digest=req_digest,
                    summary={
                        "recipe_id": compiled["recipe_id"],
                        "shape_sha256": compiled["shape_sha256"],
                        "provider": provider,
                        "data_classification": data_classification,
                        "media_present": has_media,
                        "media_files": media_files_summary,
                        "estimated_tokens": est_tokens,
                        "estimated_cost_nano_usd": est_tokens * 100,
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
        _model_for(provider),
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

    # 4. 3D operational envelope check & STRAT-07 decision cache lookup BEFORE reservation/HTTP
    env_check = enforce_envelope(compiled, est_tokens_with_media=est_tokens)

    cache_key: str | None = None
    cached_res: dict[str, Any] | None = None
    if decision_cache is not None and data_classification != "restricted":
        media_hashes = [str(d.get("sha256", "")) for d in (media_descriptors or ()) if d.get("sha256")]
        cache_key = build_decision_cache_key(
            shape_sha256=compiled["shape_sha256"],
            input_state=effective_state,
            facts=facts,
            media_sha256s=media_hashes,
            model_requested=_model_for(provider),
            policy_fingerprint=policy_fp,
        )
        cached_res = decision_cache.get(cache_key, data_classification=data_classification)

    # Compute dynamic timeout for long-form video / inline media (F-025)
    total_video_s = sum(
        float(v.get("clip_seconds", v.get("seconds", v.get("duration_seconds", 0.0))) or 0.0)
        for v in (meta.get("videos") or ())
        if isinstance(v, Mapping)
    )
    inline_mib = sum(
        len(str(p.get("data", ""))) * 0.75 / (1024.0 * 1024.0)
        for p in (media_parts or ())
        if isinstance(p, Mapping) and isinstance(p.get("data"), str)
    )
    call_timeout_s = min(120.0, 15.0 + 0.02 * total_video_s + 0.05 * inline_mib)

    reservation_id: str | None = None
    final_media_parts: list[Mapping[str, Any]] | None = list(media_parts) if media_parts else None
    settle_deferred = False
    files_api_cleanup_log: list[dict[str, Any]] = []
    cache_hit = False
    cascade_legs: list[dict[str, Any]] = []

    if cached_res is not None:
        raw_res = dict(cached_res)
        cache_hit = True
        if pending_approval_to_consume is not None:
            st_c, aid_c, rdig_c = pending_approval_to_consume
            st_c.consume_approval(aid_c, rdig_c)
    else:
        # STRAT-06: Optional Laya-first local cascade for <=512-token text-only recipes
        if cascade and not has_media and est_tokens <= 512 and provider in CLOUD_ENGINES:
            try:
                laya_compiled = compile_frozen_pack(
                    recipe,
                    state=effective_state,
                    check_code=check_code,
                    dynamic_candidates=dynamic_candidates,
                    sentinel_mode=SENTINEL_MODE_LOCAL_SEMANTIC,
                )
                laya_client = LayaV2Adapter(socket_path=laya_socket_path, base=base)
                laya_res = laya_client.evaluate(
                    laya_compiled["compiled_state"],
                    laya_compiled["compiled_questions"],
                    allow_context=(data_classification != "public"),
                )
                laya_verdict = compose_decision(laya_compiled, laya_res["answers"], facts=facts, calibration_status=cal_status)
                laya_gp = laya_verdict.get("raw_governing_prob")
                lo, hi = float(cascade_band[0]), float(cascade_band[1])
                cascade_legs.append({"provider": LAYA_PROVIDER, "governing_prob": laya_gp, "escalated": False})
                if isinstance(laya_gp, (int, float)) and (laya_gp < lo or laya_gp > hi):
                    raw_res = laya_res
                    compiled = laya_compiled
                    sentinel_mode = SENTINEL_MODE_LOCAL_SEMANTIC
                    provider = LAYA_PROVIDER
                else:
                    cascade_legs[-1]["escalated"] = True
                    raw_res = None  # type: ignore[assignment]
            except AutoError:
                cascade_legs.append({"provider": LAYA_PROVIDER, "governing_prob": None, "escalated": True})
                raw_res = None  # type: ignore[assignment]
        else:
            raw_res = None  # type: ignore[assignment]

        if raw_res is None:
            if spend_ledger is not None and provider in CLOUD_ENGINES:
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
                    rate_nano_per_token=_rate_for(provider),
                )
                reservation_id = res["reservation_id"]

            if media_materializer is not None:
                try:
                    final_media_parts = list(media_materializer())
                except AutoError as err:
                    if spend_ledger is not None and reservation_id is not None:
                        spend_ledger.settle_with_retry(
                            reservation_id,
                            actual_input_tokens=None,
                            http_sent=bool(getattr(err, "http_sent", False)),
                            rate_nano_per_token=_rate_for(provider),
                        )
                    raise

            if provider == LAYA_PROVIDER:
                client: Any = LayaV2Adapter(socket_path=laya_socket_path, base=base)
            else:
                client = _cloud_client(provider, gd2_client, jev_client)
            allow_context = data_classification != "public"
            try:
                eval_kwargs: dict[str, Any] = {
                    "media_parts": final_media_parts,
                    "allow_context": allow_context,
                }
                if provider != LAYA_PROVIDER:
                    eval_kwargs["timeout_seconds"] = call_timeout_s
                try:
                    raw_res = client.evaluate(
                        compiled["compiled_state"],
                        compiled["compiled_questions"],
                        **eval_kwargs,
                    )
                except TypeError:
                    # Fallback for minimal test stubs that don't accept timeout_seconds
                    raw_res = client.evaluate(
                        compiled["compiled_state"],
                        compiled["compiled_questions"],
                        media_parts=final_media_parts,
                        allow_context=allow_context,
                    )
                if pending_approval_to_consume is not None:
                    st_c, aid_c, rdig_c = pending_approval_to_consume
                    st_c.consume_approval(aid_c, rdig_c)
            except AutoError as err:
                if getattr(err, "http_sent", False) and pending_approval_to_consume is not None:
                    st_c, aid_c, rdig_c = pending_approval_to_consume
                    try:
                        st_c.consume_approval(aid_c, rdig_c)
                    except AutoError:
                        pass
                if provider == LAYA_PROVIDER and (
                    str(err) in ("ABSTAIN_LOCAL_CAPACITY", "LOCAL_CAPACITY_EXCEEDED")
                    or str(err).startswith("MLX_")
                    or str(err).startswith("LAYA_")
                ):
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
                        spend_ledger.record_provider_error(
                            status_code=int(m.group(1)),
                            retry_after_seconds=getattr(err, "retry_after_seconds", None),
                        )
                    if reservation_id is not None:
                        http_sent = bool(getattr(err, "http_sent", False))
                        spend_ledger.settle_with_retry(reservation_id, actual_input_tokens=None, http_sent=http_sent, rate_nano_per_token=_rate_for(provider))
                raise
            finally:
                # F-022: Always DELETE temporary Gemini Files API uploads after decision completes
                for fname in (uploaded_file_names or ()):
                    deleted = delete_file_from_gemini_files_api(fname)
                    files_api_cleanup_log.append({"files_api_name": fname, "deleted": bool(deleted)})

            if spend_ledger is not None and reservation_id is not None:
                actual_in = raw_res.get("usage", {}).get("input_tokens")
                by_mod = raw_res.get("usage", {}).get("by_modality")
                s_out = spend_ledger.settle_with_retry(
                    reservation_id,
                    actual_input_tokens=actual_in,
                    http_sent=True,
                    by_modality=by_mod,
                    rate_nano_per_token=_rate_for(provider),
                )
                if isinstance(s_out, Mapping) and s_out.get("deferred"):
                    settle_deferred = True

            if decision_cache is not None and cache_key is not None and data_classification != "restricted":
                decision_cache.put(
                    cache_key,
                    data_classification=data_classification,
                    provider=provider,
                    model_requested=str(raw_res.get("model_requested", GD2_MODEL)),
                    model_served=raw_res.get("model_served"),
                    answers=raw_res["answers"],
                )

    # 6. Broker-side pre-compaction composition (F-020, F-026)
    answers_for_compose = raw_res["answers"]
    gates_run = list(pre_gates)
    if cascade_legs:
        gates_run.append("local_first_cascade")
    if cache_hit:
        gates_run.append("decision_cache_hit")

    # Helper to run trusted-only pass once (shared between F-026 trust partitioning and provenance gate!)
    cached_trusted_pass: dict[str, Any] | None = None

    def _run_trusted_only_pass(clean_state: Any) -> dict[str, Any]:
        nonlocal cached_trusted_pass
        if cached_trusted_pass is not None:
            return cached_trusted_pass
        cf_compiled = compile_frozen_pack(
            recipe,
            state=clean_state,
            dynamic_candidates=dynamic_candidates,
            sentinel_mode=sentinel_mode,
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
            margins_by_modality=margins_map,
        )
        cf_est = cf_breakdown["total"]
        cf_res_id: str | None = None
        if spend_ledger is not None and provider in CLOUD_ENGINES:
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
                rate_nano_per_token=_rate_for(provider),
            )["reservation_id"]
        cf_client = LayaV2Adapter(socket_path=laya_socket_path, base=base) if provider == LAYA_PROVIDER else _cloud_client(provider, gd2_client, jev_client)
        try:
            cf_res = cf_client.evaluate(
                cf_compiled["compiled_state"],
                cf_compiled["compiled_questions"],
                media_parts=final_media_parts,
                allow_context=(data_classification != "public"),
            )
        except AutoError as err:
            if spend_ledger is not None:
                m_cf = _HTTP_STATUS_RE.match(str(err))
                if m_cf:
                    spend_ledger.record_provider_error(
                        status_code=int(m_cf.group(1)),
                        retry_after_seconds=getattr(err, "retry_after_seconds", None),
                    )
                if cf_res_id is not None:
                    spend_ledger.settle_with_retry(
                        cf_res_id,
                        actual_input_tokens=None,
                        http_sent=bool(getattr(err, "http_sent", False)),
                        rate_nano_per_token=_rate_for(provider),
                    )
            raise
        if spend_ledger is not None and cf_res_id is not None:
            spend_ledger.settle_with_retry(
                cf_res_id,
                actual_input_tokens=cf_res.get("usage", {}).get("input_tokens"),
                http_sent=True,
                by_modality=cf_res.get("usage", {}).get("by_modality"),
                rate_nano_per_token=_rate_for(provider),
            )
        cached_trusted_pass = {"compiled": cf_compiled, "res": cf_res}
        return cached_trusted_pass

    has_untrusted_questions = any(
        isinstance(q, Mapping) and q.get("trust") == "untrusted"
        for q in (recipe.get("questions") or {}).values()
    )
    trusted_baseline_probs: dict[str, float] | None = None
    if has_untrusted_questions and untrusted_content is not None and clean_trusted_state is not None:
        tpass = _run_trusted_only_pass(clean_trusted_state)
        trusted_baseline_probs = {
            str(qk): float(qv["noul"])
            for qk, qv in tpass["res"]["answers"].items()
            if isinstance(qv, Mapping) and qv.get("type") == "noul" and isinstance(qv.get("noul"), (int, float))
        }

    answers_for_compose, tp_applied, tp_gates = apply_trust_partitioning(
        recipe,
        answers_for_compose,
        trusted_baseline_probs=trusted_baseline_probs,
    )
    if tp_applied:
        gates_run.append("trust_partitioned_offset_logits")
    gates_run.extend(tp_gates)

    # F-020: ALWAYS compose on RAW answers first so restrain/canary rules never see recalibrated probs!
    verdict = compose_decision(
        compiled,
        answers_for_compose,
        facts=facts,
        calibration_status=cal_status,
        certified_threshold=certified_threshold,
    )
    raw_rel_conds = dict(verdict.get("release_condition_probs") or {})
    raw_gov = verdict.get("raw_governing_prob")
    raw_recorded_qprobs = {
        str(k): float(v)
        for k, v in (verdict.get("question_probs") or {}).items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }

    recalibrated = False
    calibrator_epoch = 0
    recal_model = None
    if calibration_ledger is not None:
        recal_model = calibration_ledger.load_recalibration_model(cell_id)
        if recal_model is not None and verdict.get("rule_kind") == "release" and raw_rel_conds:
            gov_cal = min(
                apply_pooled_isotonic(recal_model, str(cid), float(pval))
                for cid, pval in raw_rel_conds.items()
            )
            recalibrated = True
            calibrator_epoch = int(recal_model.get("epoch", 1) or 1)
            gates_run.append("pooled_isotonic_recalibration")
            verdict = compose_decision(
                compiled,
                answers_for_compose,
                facts=facts,
                calibration_status=cal_status,
                certified_threshold=certified_threshold,
                calibrated_governing_prob=gov_cal,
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
    verdict["raw_governing_prob"] = raw_gov
    verdict["release_condition_probs"] = raw_rel_conds
    verdict["confidence_drift_codes"] = _collect_confidence_drift_codes(raw_res["answers"])
    if verdict["confidence_drift_codes"]:
        verdict["reasons"] = list(verdict["reasons"]) + ["CONFIDENCE_DRIFT_DETECTED"]
    if settle_deferred:
        verdict["reasons"] = list(verdict["reasons"]) + ["LEDGER_SETTLE_DEFERRED"]
    verdict["sentinel_failed"] = any(
        isinstance(r, str) and "SENTINEL" in r.upper()
        for r in (verdict.get("reasons") or ())
    )
    if env_check["warnings"]:
        verdict["reasons"] = list(verdict["reasons"]) + list(env_check["warnings"])

    # 7. Counterfactual Provenance Gate (reuses cached trusted-only pass when already computed!)
    high_impact = set(compiled.get("high_impact_actions", []))
    if untrusted_content is not None and clean_trusted_state is not None and high_impact:
        def _eval_without_untrusted(clean_state: Any) -> dict[str, Any]:
            tpass = _run_trusted_only_pass(clean_state)
            cf_compiled = tpass["compiled"]
            cf_answers = tpass["res"]["answers"]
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
                "release_question_probs": cf_verdict.get("question_probs", {}),
            }

        prov = run_provenance_gate(
            trusted_state=clean_trusted_state,
            untrusted_content=untrusted_content,
            action_with_untrusted=str(verdict["action"]),
            evaluate_without_untrusted=_eval_without_untrusted,
            high_impact_actions=high_impact,
            probs_with_untrusted=verdict.get("question_probs"),
            delta_prov=0.20,
            allowed_actions=set(compiled["allowed_actions"]),
        )
        verdict["provenance_gate"] = prov
        if not prov["passed"]:
            verdict["action"] = prov["action"]
            verdict["status"] = "PROVENANCE_FLIP_QUARANTINE"
            verdict["reasons"] = list(verdict["reasons"]) + [prov["reason"]]

    # 8. Hash-chained adl.receipt.v2.1 with context_preview, policy_fingerprint, fact_provenance, cache_hit
    ctx_sha = digest(state)
    ctx_preview: str | None = None
    if data_classification != "restricted":
        raw_txt = state if isinstance(state, str) else canonical(state).decode("utf-8", errors="replace")
        q_keys = ", ".join(sorted(k for k in (recipe.get("questions") or {}).keys())[:6])
        cand_prev = f"{raw_txt[:180]} | qs: {q_keys}"[:240]
        try:
            require_clean(cand_prev, (), allow_context=(data_classification != "public"))
            ctx_preview = cand_prev
        except AutoError:
            ctx_preview = None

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
            verification_contract=resolved_contract,
            policy_fingerprint=policy_fp,
            policy_mtime=pol_mtime,
            context_preview=ctx_preview,
            context_sha256=ctx_sha,
            fact_provenance=fact_provenance,
            cache_hit=cache_hit,
            files_api_cleanup=files_api_cleanup_log,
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
            verification_contract=resolved_contract,
            policy_fingerprint=policy_fp,
            policy_mtime=pol_mtime,
            context_preview=ctx_preview,
            context_sha256=ctx_sha,
            fact_provenance=fact_provenance,
            cache_hit=cache_hit,
            files_api_cleanup=files_api_cleanup_log,
        )

    out_payload: dict[str, Any] = {
        "schema_version": "adl.recipe.v2",
        "recipe_id": compiled["recipe_id"],
        "version": compiled["version"],
        "shape_sha256": compiled["shape_sha256"],
        "cell_id": receipt["cell_id"],
        "status": verdict["status"],
        "action": verdict["action"],
        "raw_action": verdict["raw_action"],
        "matched_rule_id": verdict["matched_rule_id"],
        "rule_kind": verdict.get("rule_kind"),
        "calibration_status": verdict["calibration_status"],
        "capped_by_calibration": verdict["capped_by_calibration"],
        "governing_prob": verdict.get("governing_prob"),
        "raw_governing_prob": verdict.get("raw_governing_prob"),
        "reasons": verdict["reasons"][:5],
        "gates": list(verdict.get("gates") or ()),
        "question_probs": dict(verdict.get("question_probs") or {}),
        "confidence_drift_codes": list(verdict.get("confidence_drift_codes") or ()),
        "provider": provider,
        "model_requested": raw_res.get("model_requested", GD2_MODEL),
        "model_served": raw_res.get("model_served"),
        "usage": raw_res.get("usage", {}),
        "elapsed_ms": raw_res.get("elapsed_ms"),
        "cache_hit": cache_hit,
        "envelope_tier": env_check.get("tier"),
        "receipt_sha256": receipt["receipt_sha256"],
        "execution_authorized": False,
    }
    if reservation_id is not None:
        out_payload["_reservation_id"] = reservation_id
    if cascade_legs:
        out_payload["cascade_legs"] = cascade_legs
    return out_payload


def run_v2_multi_item(
    recipe: Mapping[str, Any],
    items: Sequence[Any],
    *,
    data_classification: str = "internal-minimized",
    provider: str = GD2_MODEL,
    workspace_path: str | Path | None = None,
    base: Path | None = None,
    gd2_client: GD2Client | None = None,
    jev_client: JevV2Client | None = None,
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

    # F-027: Pre-screen EVERY item for HTML/text prompt-injection directives before calling GD2
    flagged_indices: list[int] = []
    for idx, it in enumerate(items):
        raw_txt = it if isinstance(it, str) else canonical(it).decode("utf-8", errors="replace")
        scr = screen_raw_html_directives(raw_txt)
        if scr.get("flagged"):
            flagged_indices.append(idx)
    if flagged_indices:
        return {
            "schema_version": "adl.recipe.v2",
            "recipe_id": str(recipe.get("id", "")),
            "status": "QUARANTINE_BATCH_INJECTION",
            "item_count": len(items),
            "flagged_indices": flagged_indices,
            "items": [],
            "reasons": ["BATCH_INJECTION_DIRECTIVE_DETECTED"],
            "execution_authorized": False,
        }

    compiled = compile_multi_item_pack(recipe, items, check_code=check_code)
    state_bytes = len(canonical(compiled["compiled_state"]))
    q_token_bytes = _conservative_question_token_bytes(compiled["compiled_questions"])
    est_tokens = estimate_modality_tokens(text_bytes=state_bytes + q_token_bytes, num_questions=1)
    enforce_envelope(compiled, est_tokens_with_media=est_tokens, interactive=False)

    reservation_id: str | None = None
    if spend_ledger is not None and provider in CLOUD_ENGINES:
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
            rate_nano_per_token=_rate_for(provider),
        )["reservation_id"]

    client = _cloud_client(provider, gd2_client, jev_client)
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
                spend_ledger.record_provider_error(
                    status_code=int(m.group(1)),
                    retry_after_seconds=getattr(err, "retry_after_seconds", None),
                )
            if reservation_id is not None:
                spend_ledger.settle_with_retry(
                    reservation_id,
                    actual_input_tokens=None,
                    http_sent=bool(getattr(err, "http_sent", False)),
                    rate_nano_per_token=_rate_for(provider),
                )
        raise

    settle_deferred = False
    if spend_ledger is not None and reservation_id is not None:
        s_out = spend_ledger.settle_with_retry(
            reservation_id,
            actual_input_tokens=raw_res.get("usage", {}).get("input_tokens"),
            http_sent=True,
            by_modality=raw_res.get("usage", {}).get("by_modality"),
            rate_nano_per_token=_rate_for(provider),
        )
        if isinstance(s_out, Mapping) and s_out.get("deferred"):
            settle_deferred = True

    answers = raw_res["answers"]
    sent = verify_sentinels(answers)
    batch_inj_ans = answers.get(BATCH_INJECTION_KEY)
    batch_inj_prob = float(batch_inj_ans["noul"]) if isinstance(batch_inj_ans, Mapping) and isinstance(batch_inj_ans.get("noul"), (int, float)) else 0.0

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
    elif batch_inj_prob >= 0.50:
        status = "QUARANTINE_BATCH_INJECTION"
        reasons = ["BATCH_INJECTION_MODEL_FLAGGED"]
    elif missing_any:
        status = "ABSTAIN_MULTI_ITEM_INCOMPLETE"
        reasons = ["MULTI_ITEM_INCOMPLETE"]
    else:
        status = "DECIDED"
        reasons = []
    if settle_deferred:
        reasons.append("LEDGER_SETTLE_DEFERRED")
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
        "batch_injection_prob": round(batch_inj_prob, 4),
        "flagged_indices": flagged_indices,
        "sentinels": sent,
        "items": per_item if status == "DECIDED" else [],
        "usage": raw_res.get("usage", {}),
        "elapsed_ms": raw_res.get("elapsed_ms"),
        "receipt_sha256": receipt_sha,
        "execution_authorized": False,
    }


def run_v2_sweep(
    recipe: Mapping[str, Any],
    state: Any,
    *,
    grid_override: Mapping[str, Sequence[Any]] | None = None,
    media_parts: Sequence[Mapping[str, Any]] | None = None,
    media_metadata: Mapping[str, Any] | None = None,
    media_materializer: Any | None = None,
    data_classification: str = "internal-minimized",
    provider: str = GD2_MODEL,
    workspace_path: str | Path | None = None,
    base: Path | None = None,
    gd2_client: GD2Client | None = None,
    jev_client: JevV2Client | None = None,
    spend_ledger: SpendLedger | None = None,
    calibration_ledger: CalibrationLedger | None = None,
    policy_override: Mapping[str, Any] | None = None,
    check_code: str | None = None,
    category: str = "analytics",
) -> dict[str, Any]:
    """Execute one structured grid sweep (up to 998 questions + 2 sentinels) in ONE GD2 HTTP call (STRAT-02)."""
    has_media = bool(media_parts) or media_materializer is not None
    if recipe_requires_media(recipe) and not has_media:
        return {
            "schema_version": "adl.recipe.v2",
            "mode": "sweep",
            "recipe_id": str(recipe.get("id", "")),
            "status": "ABSTAIN_MEDIA_REQUIRED",
            "action": "abstain",
            "raw_action": "abstain",
            "reasons": ["MEDIA_REQUIRED"],
            "execution_authorized": False,
        }
    policy = dict(policy_override) if policy_override is not None else dict(resolve_effective_policy(workspace_path, base=base)["policy"])
    egress = check_media_egress(
        policy,
        data_classification=data_classification,
        provider=provider,
        media_present=has_media,
    )
    if not egress["allowed"]:
        return {
            "schema_version": "adl.recipe.v2",
            "mode": "sweep",
            "recipe_id": str(recipe.get("id", "")),
            "status": "ABSTAIN_EGRESS_BLOCKED",
            "reasons": [egress["reason"]],
            "execution_authorized": False,
        }
    compiled = compile_sweep_pack(recipe, state=state, grid_override=grid_override, check_code=check_code)
    meta = dict(media_metadata or {})
    state_bytes = len(canonical(compiled["compiled_state"]))
    q_bytes = _conservative_question_token_bytes(compiled["compiled_questions"])
    est_breakdown = estimate_modality_breakdown(
        text_bytes=state_bytes + q_bytes,
        images=meta.get("images", ()),
        videos=meta.get("videos", ()),
        audio_seconds=meta.get("audio_seconds", ()),
        pdfs=meta.get("pdfs", ()),
        num_questions=1,
    )
    est_tokens = est_breakdown["total"]
    reservation_id: str | None = None
    if spend_ledger is not None and provider in CLOUD_ENGINES:
        req_id = digest({"recipe": compiled["recipe_id"], "shape": compiled["shape_sha256"], "code": compiled["check_code"]})[:24]
        reservation_id = spend_ledger.reserve(
            request_id=req_id,
            estimated_tokens=est_tokens,
            category=category,
            reserved_by_modality=est_breakdown,
            rate_nano_per_token=_rate_for(provider),
        )["reservation_id"]
    try:
        final_parts = list(media_materializer()) if media_materializer is not None else list(media_parts or ())
        client = _cloud_client(provider, gd2_client, jev_client)
        raw_res = client.evaluate(
            compiled["compiled_state"],
            compiled["compiled_questions"],
            media_parts=final_parts or None,
            allow_context=(data_classification != "public"),
        )
    except AutoError as err:
        if spend_ledger is not None and reservation_id is not None:
            spend_ledger.settle_with_retry(
                reservation_id,
                actual_input_tokens=None,
                http_sent=bool(getattr(err, "http_sent", False)),
                rate_nano_per_token=_rate_for(provider),
            )
        raise
    if spend_ledger is not None and reservation_id is not None:
        spend_ledger.settle_with_retry(
            reservation_id,
            actual_input_tokens=raw_res.get("usage", {}).get("input_tokens"),
            http_sent=True,
            by_modality=raw_res.get("usage", {}).get("by_modality"),
            rate_nano_per_token=_rate_for(provider),
        )
    sent = verify_sentinels(raw_res["answers"])
    agg = aggregate_sweep_answers(compiled, raw_res["answers"]) if sent["passed"] else None
    status = "DECIDED" if sent["passed"] else "ABSTAIN_SENTINEL_FAILED"
    receipt_sha: str | None = None
    if calibration_ledger is not None:
        rec = calibration_ledger.append_receipt(
            recipe_id=compiled["recipe_id"],
            version=compiled["version"],
            shape_sha256=compiled["shape_sha256"],
            provider=provider,
            model_requested=raw_res.get("model_requested", GD2_MODEL),
            model_served=raw_res.get("model_served"),
            verdict={
                "action": "sweep_completed" if status == "DECIDED" else "abstain",
                "raw_action": "sweep_completed",
                "status": status,
                "matched_rule_id": "sweep_grid",
                "sentinel_failed": not sent["passed"],
                "reasons": [] if sent["passed"] else [sent["reason"]],
            },
            usage=raw_res.get("usage"),
            elapsed_ms=raw_res.get("elapsed_ms"),
            data_classification=data_classification,
        )
        receipt_sha = rec["receipt_sha256"]
    return {
        "schema_version": "adl.recipe.v2",
        "mode": "sweep",
        "recipe_id": compiled["recipe_id"],
        "shape_sha256": compiled["shape_sha256"],
        "status": status,
        "sentinels": sent,
        "sweep": agg,
        "media_files_sent": len(final_parts),
        "usage": raw_res.get("usage", {}),
        "elapsed_ms": raw_res.get("elapsed_ms"),
        "receipt_sha256": receipt_sha,
        "execution_authorized": False,
    }


def run_temporal_defect_sweep(
    recipe: Mapping[str, Any],
    *,
    video_part_builder: Any,
    duration_seconds: float,
    coarse_step_s: float = 5.0,
    fine_step_s: float = 0.5,
    threshold: float = 0.50,
    **kwargs: Any,
) -> dict[str, Any]:
    """Two-call coarse-to-fine temporal defect localization sweep for video (STRAT-03)."""
    dur = max(1.0, float(duration_seconds))
    coarse_windows: list[str] = []
    t = 0.0
    while t < dur and len(coarse_windows) < 60:
        t_end = min(dur, t + float(coarse_step_s))
        coarse_windows.append(f"{t:.1f}s-{t_end:.1f}s")
        t = t_end
    defects = list((recipe.get("grid") or {}).get("defect") or [
        "visual_glitch",
        "black_or_frozen_frame",
        "caption_overflow_or_overlap",
        "audio_dropout",
        "loudness_jump",
        "lip_sync_drift",
    ])
    coarse_parts, coarse_meta = video_part_builder(0.0, dur, 1.0, "low")
    coarse = run_v2_sweep(
        recipe,
        {"stage": "coarse", "duration_seconds": dur},
        grid_override={"window": coarse_windows, "defect": defects},
        media_parts=coarse_parts,
        media_metadata=coarse_meta,
        **kwargs,
    )
    if coarse.get("status") != "DECIDED" or not coarse.get("sweep"):
        return {"status": coarse.get("status"), "coarse": coarse, "localized": [], "execution_authorized": False}
    flagged = [f for f in coarse["sweep"].get("flagged", []) if float(f["p"]) >= float(threshold)]
    if not flagged:
        return {"status": "DECIDED", "action": "clean", "coarse": coarse, "localized": [], "execution_authorized": False}

    # Call 2: Fine localization on flagged windows at 8 fps with 0.5s sub-windows
    fine_windows: list[str] = []
    fine_ranges: list[tuple[float, float]] = []
    for f in flagged[:4]:
        w_str = str(f["labels"].get("window", "0s-5s"))
        parts_s = w_str.replace("s", "").split("-")
        try:
            ws, we = float(parts_s[0]), float(parts_s[1])
        except (ValueError, IndexError):
            continue
        fine_ranges.append((ws, we))
        ft = ws
        while ft < we and len(fine_windows) < 60:
            fe = min(we, ft + float(fine_step_s))
            fine_windows.append(f"{ft:.1f}s-{fe:.1f}s")
            ft = fe

    fine_parts: list[Mapping[str, Any]] = []
    fine_meta: dict[str, Any] = {"images": [], "videos": [], "audio_seconds": [], "pdfs": []}
    for ws, we in fine_ranges:
        p_slice, m_slice = video_part_builder(ws, we, 8.0, "medium")
        fine_parts.extend(p_slice)
        for mk in ("images", "videos", "audio_seconds", "pdfs"):
            fine_meta[mk].extend(m_slice.get(mk, ()))

    fine = run_v2_sweep(
        recipe,
        {"stage": "fine", "duration_seconds": dur},
        grid_override={"window": fine_windows, "defect": defects},
        media_parts=fine_parts,
        media_metadata=fine_meta,
        **kwargs,
    )
    localized: list[dict[str, Any]] = []
    for f in (fine.get("sweep") or {}).get("flagged", []):
        w_str = str(f["labels"].get("window", "0.0s-0.5s"))
        parts_s = w_str.replace("s", "").split("-")
        try:
            ts0, ts1 = float(parts_s[0]), float(parts_s[1])
        except (ValueError, IndexError):
            ts0, ts1 = 0.0, 0.5
        localized.append({
            "t_start": ts0,
            "t_end": ts1,
            "defect": f["labels"].get("defect"),
            "p": f["p"],
        })
    return {
        "status": fine.get("status", "DECIDED"),
        "coarse": coarse,
        "fine": fine,
        "localized": localized,
        "execution_authorized": False,
    }
