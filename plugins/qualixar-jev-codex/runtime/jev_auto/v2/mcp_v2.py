"""Lean 3-tool MCP surface for Qualixar Decision Layer v2.0.

Default profile (`profile="v2"`) exposes exactly 3 compact tools:
  - `decide_route`: Stage 0 SkillSight + Stage 1 Frozen 16Q routing (<=120 tok)
  - `decide_run`:   Run a built-in or user-overlay adl.recipe.v2 decision (<=200 tok)
  - `decide_record`: Record an audited local outcome into the Calibration Ledger

Legacy `jev_*` tools remain available via opt-in `profile="legacy"` (or env
`DECISION_LAYER_MCP_PROFILE=legacy`) through v2.x. Catalog inspection, status,
and self-tests belong in the CLI (`qdecide`), not the LLM tool budget.
"""

from __future__ import annotations

import collections
import json
import math
import os
import re
import select
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .. import __version__
from ..common import AutoError, canonical, decode, digest, home_root, require_clean
from .approvals import (
    ApprovalStore,
    build_elicitation_request,
    compute_request_digest,
    render_ui_approval_widget,
    resolve_approvals_db_path,
    supports_elicitation,
)
from .decision_cache import DecisionCache, resolve_cache_db_path
from .gd2 import GD2_MODEL, GD2Client
from . import ledger as _ledger_mod
from .ledger import SpendLedger
from .media import validate_media_path
from .outcomes import HumanSelectionResolver, record_resolved_outcome
from .pack_glue import prepare_recipe_inputs, recipe_requires_media
from .providers_v2 import CLOUD_ENGINES, resolve_escalation_engine, select_provider
from .receipt import ALLOWED_LABEL_SOURCES, FORBIDDEN_LABEL_SOURCES, CalibrationLedger, resolve_cal_db_path
from .router import FROZEN_16Q_SHAPE_SHA256, ROUTER_VERSION, build_route_approval_extra, decide_route
from .runner import run_v2_multi_item, run_v2_recipe, run_v2_sweep
from .runtime_integrity import verify_runtime_manifest
from .schema import (
    compile_frozen_pack,
    compile_sweep_pack,
    load_overlay_packs,
    sweep_grid_for_duration,
    validate_v2_recipe,
)
from .user_policy import (
    DEFAULT_MONTHLY_CAP_USD,
    _canonical_fs_path,
    _is_equal_or_inside,
    check_media_egress,
    effective_classification,
    normalize_policy,
    resolve_effective_policy,
)

MCP_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
MCP_PROFILES = ("v2", "legacy")
V2_TOOL_NAMES = ("decide_route", "decide_run", "decide_record")

_LOCAL_WRITE = {"readOnlyHint": False, "openWorldHint": False}
_PROVIDER_CALL = {"readOnlyHint": False, "openWorldHint": True}

_V2_HINTS = {
    "MCP_ARGUMENTS": "Check required arguments and remove unknown fields.",
    "RECIPE_NOT_FOUND": "Check the recipe id in built-in catalog or user overlay packs.",
    "WORKSPACE_NOT_ENROLLED": "Enable user-global policy or enroll this workspace first.",
    "OUTCOME_SELF_LABELING_FORBIDDEN": "Outcomes must come from a human or deterministic test, never from GD2 or a synthesizer.",
    "RECEIPT_NOT_FOUND": "Pass the exact 64-hex receipt_sha256 returned by decide_route or decide_run.",
    "OUTCOME_LABEL_SOURCE_INVALID": "label_source must be deterministic_test or human_ui.",
    "OUTCOME_ATTESTATION_INVALID": "The attestation is missing, wrong, or already used. Labels come from the local Decision Console or broker-observed test evidence.",
    "MEDIA_TOO_LARGE": "Inline media is capped at 100 MB (50 MB for PDFs). Trim or compress the file.",
    "MEDIA_DURATION_UNKNOWN": "Pass facts.duration_seconds for media whose length cannot be read.",
    "APPROVAL_INVALID": "The approval_id is missing, forged, expired, denied, already used, or bound to a different request. Approve in the local Decision Console.",
}


def default_catalog_v2_path() -> Path:
    return Path(__file__).resolve().parents[2] / "recipe_catalog_v2.json"


def load_v2_catalog_and_overlays(
    *,
    catalog_path: Path | str | None = None,
    overlay_dir: Path | str | None = None,
    quarantined_out: list[dict[str, str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load built-in recipe_catalog_v2.json plus validated user overlay packs.

    User overlay packs NEVER shadow built-in recipe IDs. Malformed or unsafe
    sibling overlay files are quarantined so healthy packs keep loading.
    """
    cpath = Path(catalog_path) if catalog_path is not None else default_catalog_v2_path()
    recipes: dict[str, dict[str, Any]] = {}
    if cpath.is_file() and not cpath.is_symlink():
        try:
            doc = json.loads(cpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise AutoError("V2_CATALOG_INVALID") from None
        entries = doc.get("recipes") if isinstance(doc, dict) else None
        if not isinstance(entries, list):
            raise AutoError("V2_CATALOG_INVALID")
        for item in entries:
            validated = validate_v2_recipe(item)
            recipes[validated["id"]] = validated

    builtin_ids = frozenset(recipes.keys())
    for overlay in load_overlay_packs(
        overlay_dir,
        reserved_ids=builtin_ids,
        quarantine_invalid=True,
        quarantined_out=quarantined_out,
    ):
        recipes[overlay["id"]] = overlay
    return recipes


def v2_tool_definitions() -> list[dict[str, Any]]:
    """Return the lean 3-tool MCP schema (<3 KB total)."""
    wp = {"type": "string", "minLength": 1, "maxLength": 4096}
    dc = {"type": "string", "enum": ["public", "internal-minimized", "restricted"]}
    cand = {
        "type": "object",
        "properties": {
            "id": {"type": "string", "minLength": 1, "maxLength": 128},
            "name": {"type": "string", "minLength": 1, "maxLength": 160},
            "description": {"type": "string", "minLength": 1, "maxLength": 300},
            "required_args": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 64}},
            "companion_ids": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 128}},
            "args_schema": {"type": "object"},
            "action_class": {"type": "string", "maxLength": 64},
            "risk_level": {"type": "string", "maxLength": 32},
            "side_effects": {"type": "array", "items": {"type": "string", "maxLength": 64}},
        },
        "required": ["id", "description"],
        "additionalProperties": False,
    }
    return [
        {
            "name": "decide_route",
            "title": "Route a need to one tool or skill",
            "description": (
                "Route a user need across candidate tools or skills using Stage 0 SkillSight "
                "plus Stage 1 Frozen 16Q dual-choice/pointwise checks. Returns a compact "
                "DISPATCH, MUST_ASK, SHORTLIST, or ABSTAIN recommendation with a SHA-256 receipt "
                "and never executes tools."
            ),
            "annotations": dict(_PROVIDER_CALL),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "need": {"type": "string", "minLength": 1, "maxLength": 4000},
                    "candidates": {"type": "array", "minItems": 0, "maxItems": 250, "items": cand},
                    "workspace_path": wp,
                    "provided_args": {"type": "object"},
                    "context_summary": {"type": "string", "maxLength": 1200},
                    "data_classification": dc,
                    "approval_id": {"type": "string", "minLength": 8, "maxLength": 64},
                },
                "required": ["need"],
                "additionalProperties": False,
            },
        },
        {
            "name": "decide_run",
            "title": "Run a v2 decision recipe",
            "description": (
                "Evaluate one built-in or user-overlay adl.recipe.v2 decision recipe through "
                "the fail-closed broker (egress gate, Kleene K_3 rules, spend ledger, hash-chained "
                "receipt). Advisory only: execution_authorized is always false."
            ),
            "annotations": dict(_PROVIDER_CALL),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "recipe": {"type": "string", "minLength": 2, "maxLength": 128},
                    "input": {"type": ["string", "object", "array"]},
                    "facts": {"type": "object"},
                    "files": {"type": "array", "maxItems": 16, "items": {"type": "string", "minLength": 1, "maxLength": 4096}},
                    "media_uri": {"type": "string", "minLength": 8, "maxLength": 4096},
                    "items": {"type": "array", "minItems": 1, "maxItems": 100},
                    "data_classification": dc,
                    "workspace_path": wp,
                    "untrusted_content": {"type": ["string", "object", "array"]},
                    "trusted_state_only": {"type": ["string", "object", "array"]},
                    "verification_contract_id": {"type": "string", "pattern": "^[a-z0-9][a-z0-9._-]{2,63}$"},
                    "interactive_only": {"type": "boolean"},
                    "cascade": {"type": "boolean"},
                    "approval_id": {"type": "string", "minLength": 8, "maxLength": 64},
                },
                "required": ["recipe", "input"],
                "additionalProperties": False,
            },
        },
        {
            "name": "decide_record",
            "title": "Record an audited decision outcome",
            "description": (
                "Record a ground-truth outcome for an earlier receipt in the local "
                "Calibration Ledger. label_source must be human_ui (single-use token from "
                "the local Decision Console) or deterministic_test (broker-observed test "
                "evidence), each with its attestation. Local write only."
            ),
            "annotations": dict(_LOCAL_WRITE),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "receipt": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                    "outcome": {"type": "string", "minLength": 1, "maxLength": 512},
                    "correct": {"type": "boolean"},
                    "label_source": {"type": "string", "enum": sorted(ALLOWED_LABEL_SOURCES)},
                    "attestation": {"type": "object"},
                    "workspace_path": wp,
                },
                "required": ["receipt", "outcome", "correct", "label_source"],
                "additionalProperties": False,
            },
        },
    ]


def definitions_v2(*, profile: str | None = None, legacy: Any = None) -> list[dict[str, Any]]:
    """Return MCP tool definitions for `v2` (3 tools) or opt-in `legacy` (3 + jev_*)."""
    chosen = (profile or os.environ.get("DECISION_LAYER_MCP_PROFILE") or "v2").strip().lower()
    if chosen not in MCP_PROFILES:
        raise AutoError("MCP_PROFILE_INVALID")
    tools = v2_tool_definitions()
    if chosen == "legacy":
        if legacy is None:
            from jevkit import mcp_server as legacy_mod
            legacy = legacy_mod
        from ..mcp import definitions as legacy_definitions
        tools = tools + legacy_definitions(legacy)
    return tools


def _validate_args(args: Any, schema: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(args, dict):
        raise AutoError("MCP_ARGUMENTS")
    props = schema["properties"]
    required = set(schema.get("required", ()))
    if set(args) - set(props) or required - set(args):
        raise AutoError("MCP_ARGUMENTS")
    for key, val in args.items():
        spec = props[key]
        kind = spec.get("type")
        if isinstance(kind, list):
            ok = any(
                (item == "string" and isinstance(val, str))
                or (item == "object" and isinstance(val, dict))
                or (item == "array" and isinstance(val, list))
                for item in kind
            )
            if not ok:
                raise AutoError("MCP_ARGUMENT_TYPE")
        elif kind == "string" and not isinstance(val, str):
            raise AutoError("MCP_ARGUMENT_TYPE")
        elif kind == "boolean" and not isinstance(val, bool):
            raise AutoError("MCP_ARGUMENT_TYPE")
        elif kind == "integer" and (not isinstance(val, int) or isinstance(val, bool)):
            raise AutoError("MCP_ARGUMENT_TYPE")
        elif kind == "number" and (not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val)):
            raise AutoError("MCP_ARGUMENT_TYPE")
        elif kind == "object" and not isinstance(val, dict):
            raise AutoError("MCP_ARGUMENT_TYPE")
        elif kind == "array" and not isinstance(val, list):
            raise AutoError("MCP_ARGUMENT_TYPE")

        if isinstance(val, str):
            if len(val) < spec.get("minLength", 0) or len(val) > spec.get("maxLength", 100_000):
                raise AutoError("MCP_ARGUMENT_TYPE")
            if "pattern" in spec and re.fullmatch(spec["pattern"], val) is None:
                raise AutoError("MCP_ARGUMENT_TYPE")
        if isinstance(val, list):
            if len(val) < spec.get("minItems", 0) or len(val) > spec.get("maxItems", 100_000):
                raise AutoError("MCP_ARGUMENT_TYPE")
        if "enum" in spec and val not in spec["enum"]:
            raise AutoError("MCP_ARGUMENT_ENUM")
    return dict(args)


def _compact_run_result(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Keep decide_run responses strictly compact (<=200 tokens) and advisory."""
    out = {
        "recipe_id": raw.get("recipe_id"),
        "status": raw.get("status"),
        "action": raw.get("action", "abstain"),
        "raw_action": raw.get("raw_action", "abstain"),
        "provider": raw.get("provider"),
        "calibration_status": raw.get("calibration_status"),
        "capped_by_calibration": bool(raw.get("capped_by_calibration", False)),
        "reasons": list(raw.get("reasons") or ())[:5],
        "receipt_sha256": raw.get("receipt_sha256"),
        "execution_authorized": False,
    }
    if raw.get("gates"):
        out["gates"] = list(raw["gates"])
    rid = str(raw.get("recipe_id") or "")
    include_evidence = rid.startswith(("media.", "slm."))
    if include_evidence and isinstance(raw.get("question_probs"), Mapping) and raw["question_probs"]:
        out["question_probs"] = {
            str(k): round(float(v), 4)
            for k, v in raw["question_probs"].items()
            if isinstance(v, (int, float))
        }
    usage = raw.get("usage")
    if include_evidence and isinstance(usage, Mapping) and usage:
        compact_usage: dict[str, Any] = {}
        if isinstance(usage.get("input_tokens"), int):
            compact_usage["input_tokens"] = usage["input_tokens"]
        if isinstance(usage.get("by_modality"), Mapping):
            compact_usage["by_modality"] = dict(usage["by_modality"])
        if compact_usage:
            out["usage"] = compact_usage
    _forward_approval(raw, out)
    return out


def _forward_approval(raw: Mapping[str, Any], out: dict[str, Any]) -> None:
    for key in ("approval_id", "approval_url", "ui_resource"):
        if raw.get(key):
            out[key] = raw[key]


def _compact_route_result(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Keep decide_route responses strictly compact (<=120 tokens) and advisory."""
    out: dict[str, Any] = {
        "mode": raw.get("mode", "ABSTAIN"),
        "selected_id": raw.get("selected_id"),
        "candidates": list(raw.get("candidates") or ())[:3],
        "stage": raw.get("stage"),
        "reasons": list(raw.get("reasons") or ())[:3],
        "receipt_sha256": raw.get("receipt_sha256"),
        "execution_authorized": False,
    }
    companions = list(raw.get("companions") or ())[:5]
    if companions:
        out["companions"] = companions
    missing = list(raw.get("missing_args") or ())[:5]
    if missing:
        out["missing_args"] = missing
    if raw.get("status"):
        out["status"] = raw["status"]
    _forward_approval(raw, out)
    return out


def _default_ledgers(
    base: Path | None,
    policy: Mapping[str, Any] | None = None,
) -> tuple[SpendLedger, CalibrationLedger]:
    root = Path(base) if base is not None else home_root()
    pol = policy or {}
    spend_name = getattr(_ledger_mod, "DEFAULT_SPEND_DB", "v2_spend_ledger.sqlite3")
    return (
        SpendLedger(
            root / spend_name,
            monthly_cap_usd=float(pol.get("monthly_cap_usd", DEFAULT_MONTHLY_CAP_USD)),
            soft_cap_ratio=float(pol.get("soft_cap_ratio", 0.80)),
        ),
        CalibrationLedger(resolve_cal_db_path(root)),
    )


def _egress_stop(recipe_id: str, egress: Mapping[str, Any]) -> dict[str, Any]:
    """Compact result for an egress gate that did not allow the call."""
    asking = egress.get("action") == "ask"
    action = "ask" if asking else "abstain"
    return _compact_run_result({
        "recipe_id": recipe_id,
        "status": "ASK_HUMAN" if asking else "ABSTAIN_EGRESS_BLOCKED",
        "action": action,
        "raw_action": action,
        "reasons": [egress["reason"]],
        "approval_id": egress.get("approval_id"),
        "approval_url": egress.get("approval_url"),
        "ui_resource": egress.get("ui_resource"),
    })


def _compact_multi_item_result(res: Mapping[str, Any]) -> dict[str, Any]:
    """Compact multi-item output to `{index: {qid: round(p, 4)}}` + status + receipt (F-039)."""
    compact_items: dict[str, dict[str, Any]] = {}
    for item in res.get("items") or ():
        if not isinstance(item, Mapping):
            continue
        idx_k = str(item.get("index", len(compact_items)))
        ans_map = item.get("answers") or {}
        row: dict[str, Any] = {}
        if isinstance(ans_map, Mapping):
            for qid, aval in ans_map.items():
                if isinstance(aval, Mapping):
                    if isinstance(aval.get("noul"), (int, float)):
                        row[str(qid)] = round(float(aval["noul"]), 4)
                    elif "choice" in aval:
                        row[str(qid)] = aval["choice"]
                    elif isinstance(aval.get("score"), (int, float)):
                        row[str(qid)] = round(float(aval["score"]), 4)
        compact_items[idx_k] = row
    out: dict[str, Any] = {
        "recipe_id": res.get("recipe_id"),
        "status": res.get("status"),
        "item_count": res.get("item_count"),
        "items": compact_items,
        "receipt_sha256": res.get("receipt_sha256"),
        "execution_authorized": False,
    }
    if res.get("flagged_indices"):
        out["flagged_indices"] = list(res["flagged_indices"])
    if res.get("reasons"):
        out["reasons"] = list(res["reasons"])[:4]
    return out


def dispatch_v2(
    name: str,
    args: Mapping[str, Any],
    *,
    profile: str | None = None,
    legacy: Any = None,
    base: Path | None = None,
    catalog_path: Path | str | None = None,
    overlay_dir: Path | str | None = None,
    gd2_client: GD2Client | None = None,
    spend_ledger: SpendLedger | None = None,
    calibration_ledger: CalibrationLedger | None = None,
    policy_override: Mapping[str, Any] | None = None,
    stage0_shortlister: Any = None,
    house_companions: Mapping[str, Sequence[str]] | None = None,
    approval_store: ApprovalStore | None = None,
    console_base_url: str | None = None,
    laya_socket_path: Path | None = None,
    allowed_roots: Sequence[Path] | None = None,
    default_workspace: Path | None = None,
    decision_cache: DecisionCache | None = None,
) -> dict[str, Any]:
    """Validate and dispatch one v2 MCP tool call (or legacy call if profile='legacy')."""
    chosen = (profile or os.environ.get("DECISION_LAYER_MCP_PROFILE") or "v2").strip().lower()
    if chosen not in MCP_PROFILES:
        raise AutoError("MCP_PROFILE_INVALID")

    v2_defs = {t["name"]: t for t in v2_tool_definitions()}
    if name not in v2_defs:
        if chosen == "legacy":
            if legacy is None:
                from jevkit import mcp_server as legacy_mod
                legacy = legacy_mod
            from ..mcp import dispatch as legacy_dispatch
            return legacy_dispatch(name, dict(args) if isinstance(args, Mapping) else args, legacy)
        raise AutoError("MCP_TOOL_NAME")

    if name == "decide_record" and isinstance(args, Mapping) and isinstance(args.get("label_source"), str):
        # A wrong label source is a ledger-level refusal, not a schema typo.
        if args["label_source"].strip().lower() in FORBIDDEN_LABEL_SOURCES:
            raise AutoError("OUTCOME_SELF_LABELING_FORBIDDEN")
        if args["label_source"].strip() not in ALLOWED_LABEL_SOURCES:
            raise AutoError("OUTCOME_LABEL_SOURCE_INVALID")

    clean = _validate_args(args, v2_defs[name]["inputSchema"])
    workspace_path = clean.get("workspace_path")
    if workspace_path is None and default_workspace is not None:
        workspace_path = str(default_workspace)
    # F-007: Enforce workspace_path is inside server launch_cwd or client-declared MCP roots
    if allowed_roots is not None and workspace_path is not None:
        canon_ws = _canonical_fs_path(workspace_path)
        if not any(_is_equal_or_inside(canon_ws, _canonical_fs_path(r)) for r in allowed_roots):
            raise AutoError("WORKSPACE_OUTSIDE_HOST_ROOTS")

    if name == "decide_record":
        s_ledger = spend_ledger
        c_ledger = calibration_ledger
        if s_ledger is None or c_ledger is None:
            default_s, default_c = _default_ledgers(base)
            s_ledger = s_ledger or default_s
            c_ledger = c_ledger or default_c
        recorded = c_ledger.record_outcome(
            receipt_sha256=clean["receipt"],
            observed_outcome=clean["outcome"],
            correct=clean["correct"],
            label_source=clean["label_source"],
            attestation=clean.get("attestation"),
        )
        # F-015: Never return pooled unsplit Clopper-Pearson LCB or sample counts from decide_record
        return {
            "recorded": True,
            "receipt_sha256": recorded["receipt_sha256"],
            "cell_id": recorded["cell_id"],
            "cell_status": c_ledger.get_cell_status(recorded["cell_id"]),
            "execution_authorized": False,
        }

    eff_policy = dict(normalize_policy(policy_override)) if policy_override is not None else dict(
        resolve_effective_policy(workspace_path, base=base)["policy"]
    )
    s_ledger = spend_ledger
    c_ledger = calibration_ledger
    if s_ledger is None or c_ledger is None:
        default_s, default_c = _default_ledgers(base, eff_policy)
        s_ledger = s_ledger or default_s
        c_ledger = c_ledger or default_c

    a_store = approval_store or ApprovalStore(resolve_approvals_db_path(base))

    if name == "decide_route":
        req_approval_id = clean.get("approval_id")
        provided_args = dict(clean.get("provided_args") or {})
        raw_cands = list(clean.get("candidates") or ())
        candidate_source = "caller"
        if not raw_cands:
            from .skill_discovery import discover_skill_candidates

            raw_cands, candidate_source = discover_skill_candidates(clean["need"], limit=25)
            if not raw_cands:
                raise AutoError("ROUTE_NO_CANDIDATES")
        clean = {**clean, "candidates": raw_cands}
        route_data_class, route_clamped = effective_classification(eff_policy, clean.get("data_classification"))
        route_bound_extra = build_route_approval_extra(
            clean["need"],
            clean["candidates"],
            provided_args=provided_args,
            context_summary=clean.get("context_summary"),
            policy=eff_policy,
        )
        route_choice_digest = compute_request_digest(
            kind="shortlist",
            recipe_id="router.frozen16q",
            shape_sha256=FROZEN_16Q_SHAPE_SHA256,
            data_classification=route_data_class,
            workspace_path=str(workspace_path) if workspace_path else None,
            extra=route_bound_extra,
        )
        route_args_digest = compute_request_digest(
            kind="must_ask",
            recipe_id="router.frozen16q",
            shape_sha256=FROZEN_16Q_SHAPE_SHA256,
            data_classification=route_data_class,
            workspace_path=str(workspace_path) if workspace_path else None,
            extra=route_bound_extra,
        )
        pass_egress_approval_id = req_approval_id
        if req_approval_id is not None:
            existing = a_store.get_approval(req_approval_id)
            if existing is None:
                raise AutoError("APPROVAL_INVALID")
            if existing["kind"] == "shortlist":
                consumed = a_store.verify_and_consume(req_approval_id, route_choice_digest)
                picked_id = str((consumed.get("payload") or {}).get("selected_id", "")).strip()
                valid_ids = {c["id"] for c in clean["candidates"]}
                if not picked_id or picked_id not in valid_ids:
                    raise AutoError("APPROVAL_INVALID")
                # F-012 + STRAT-01: Append router.human_selection receipt AND label Stage-1 receipt!
                existing_sum = existing.get("summary") or {}
                stage1_rsha = existing_sum.get("stage1_receipt_sha256")
                stage1_top = existing_sum.get("stage1_top_id")
                hs_rec = c_ledger.append_receipt(
                    recipe_id="router.human_selection",
                    version=ROUTER_VERSION,
                    shape_sha256=FROZEN_16Q_SHAPE_SHA256,
                    provider="human_console",
                    model_requested="human_console",
                    model_served="human_console",
                    verdict={
                        "action": picked_id,
                        "raw_action": picked_id,
                        "status": "HUMAN_SELECTED",
                        "matched_rule_id": "human_shortlist_pick",
                        "rule_kind": "human_selection",
                        "reasons": ["HUMAN_SHORTLIST_SELECTED", f"stage1:{stage1_rsha or 'none'}"],
                    },
                    data_classification=route_data_class,
                )
                if isinstance(stage1_rsha, str) and len(stage1_rsha) == 64 and isinstance(stage1_top, str) and stage1_top:
                    resolved_out = HumanSelectionResolver().resolve(
                        {"receipt_sha256": stage1_rsha},
                        {"picked_id": picked_id, "stage1_top_id": stage1_top},
                    )
                    if resolved_out is not None:
                        try:
                            record_resolved_outcome(c_ledger, stage1_rsha, resolved_out)
                        except AutoError:
                            pass
                out_hs = _compact_route_result({
                    "mode": "DISPATCH",
                    "status": "HUMAN_SELECTED",
                    "selected_id": picked_id,
                    "candidates": [{"id": picked_id, "score": 1.0}],
                    "companions": [],
                    "missing_args": [],
                    "stage": "human_console_choice",
                    "reasons": ["HUMAN_SHORTLIST_SELECTED"],
                    "receipt_sha256": hs_rec["receipt_sha256"],
                    "execution_authorized": False,
                })
                if route_clamped:
                    out_hs["classification_clamped"] = True
                return out_hs
            if existing["kind"] == "must_ask":
                consumed = a_store.verify_and_consume(req_approval_id, route_args_digest)
                supplied = (consumed.get("payload") or {}).get("args")
                if isinstance(supplied, Mapping):
                    provided_args.update(supplied)
                pass_egress_approval_id = None

        # Stage 0 SkillSight always runs unless the caller supplied its own shortlister.
        s0_index = None
        if stage0_shortlister is None:
            try:
                from .skillsight import SkillSightIndex
                s0_index = SkillSightIndex.build(clean["candidates"])
            except ImportError:
                s0_index = None

        res = decide_route(
            clean["need"],
            clean["candidates"],
            stage0_index=s0_index,
            stage0_shortlister=stage0_shortlister,
            provided_args=provided_args or None,
            context_summary=clean.get("context_summary"),
            house_companions=house_companions,
            data_classification=route_data_class,
            workspace_path=workspace_path,
            base=base,
            gd2_client=gd2_client,
            spend_ledger=s_ledger,
            calibration_ledger=c_ledger,
            policy_override=eff_policy,
            approval_id=pass_egress_approval_id,
            approval_store=a_store,
            console_base_url=console_base_url,
        )
        # F-035: Safe need_preview (omitted for restricted) + candidate descriptions in approval summary
        safe_need_preview: str | None = None
        if route_data_class != "restricted":
            raw_np = str(clean["need"])[:240]
            try:
                require_clean(raw_np, (), allow_context=(route_data_class != "public"))
                safe_need_preview = raw_np
            except AutoError:
                safe_need_preview = None
        desc_by_id = {
            str(c.get("id", "")): str(c.get("description", ""))[:160]
            for c in clean["candidates"]
            if isinstance(c, Mapping)
        }
        if res.get("mode") == "MUST_ASK" and not res.get("approval_id"):
            ma_summary: dict[str, Any] = {
                "selected_id": res.get("selected_id"),
                "missing_args": list(res.get("missing_args") or ()),
                "need_sha256": digest(clean["need"]),
                "data_classification": route_data_class,
                "stage1_receipt_sha256": res.get("receipt_sha256"),
                "reason": "MUST_ASK_REQUIRED_ARGS",
            }
            if safe_need_preview is not None:
                ma_summary["need_preview"] = safe_need_preview
            pending = a_store.create_pending(
                kind="must_ask",
                request_digest=route_args_digest,
                summary=ma_summary,
                workspace_path=str(workspace_path) if workspace_path else None,
                recipe_id="router.frozen16q",
                console_base_url=console_base_url,
            )
            res = {
                **res,
                "approval_id": pending["approval_id"],
                "approval_url": pending["approval_url"],
                "ui_resource": pending["ui_resource"],
            }
        elif res.get("mode") == "SHORTLIST" and not res.get("approval_id"):
            enriched_cands = [
                {
                    **dict(c),
                    "description": desc_by_id.get(str(c.get("id", "")), ""),
                }
                for c in (res.get("candidates") or ())
                if isinstance(c, Mapping)
            ]
            top_id = str(enriched_cands[0]["id"]) if enriched_cands else None
            sl_summary: dict[str, Any] = {
                "candidates": enriched_cands,
                "need_sha256": digest(clean["need"]),
                "data_classification": route_data_class,
                "stage1_receipt_sha256": res.get("receipt_sha256"),
                "stage1_top_id": top_id,
                "reason": "HUMAN_SHORTLIST_SELECTION",
            }
            if safe_need_preview is not None:
                sl_summary["need_preview"] = safe_need_preview
            pending = a_store.create_pending(
                kind="shortlist",
                request_digest=route_choice_digest,
                summary=sl_summary,
                workspace_path=str(workspace_path) if workspace_path else None,
                recipe_id="router.frozen16q",
                console_base_url=console_base_url,
            )
            res = {
                **res,
                "approval_id": pending["approval_id"],
                "approval_url": pending["approval_url"],
                "ui_resource": pending["ui_resource"],
            }
        out_r = _compact_route_result(res)
        if route_clamped:
            out_r["classification_clamped"] = True
        if candidate_source != "caller":
            out_r["candidate_source"] = candidate_source
            out_r["discovered_candidates_count"] = len(clean["candidates"])
        return out_r

    # name == "decide_run"
    eff_overlay_dir = overlay_dir if overlay_dir is not None else eff_policy.get("overlay_packs_dir")
    catalog = load_v2_catalog_and_overlays(catalog_path=catalog_path, overlay_dir=eff_overlay_dir)
    recipe = catalog.get(clean["recipe"])
    if recipe is None:
        raise AutoError("RECIPE_NOT_FOUND")
    if clean.get("interactive_only") is True and recipe.get("interactive", True) is False:
        raise AutoError("RECIPE_OFFLINE_ONLY")

    # Validate any caller-supplied file paths through symlink-safe media gate (F-007 confinement!)
    files = clean.get("files") or ()
    validated_files: list[str] = []
    if files:
        deny_globs = eff_policy.get("deny_globs", ())
        deny_dirs = [Path(p) for p in eff_policy.get("deny_paths", ())]
        policy_allow = [Path(p) for p in eff_policy.get("allow_paths", ())]
        if policy_allow:
            allow_dirs = policy_allow
        elif workspace_path:
            allow_dirs = [Path(workspace_path)]
        else:
            allow_dirs = []
        for raw_file in files:
            resolved = validate_media_path(
                raw_file,
                deny_globs=deny_globs,
                deny_dirs=deny_dirs,
                allow_dirs=allow_dirs,
            )
            validated_files.append(str(resolved))

    data_class, run_clamped = effective_classification(eff_policy, clean.get("data_classification"))
    media_uri = clean.get("media_uri")
    has_any_media = bool(validated_files) or bool(media_uri)

    def _media_missing() -> dict[str, Any]:
        out_m = _compact_run_result({
            "recipe_id": recipe["id"],
            "status": "ABSTAIN_MEDIA_REQUIRED",
            "action": "abstain",
            "raw_action": "abstain",
            "reasons": ["MEDIA_REQUIRED"],
        })
        if run_clamped:
            out_m["classification_clamped"] = True
        return out_m

    is_sweep = recipe.get("mode") == "sweep"
    if is_sweep and not has_any_media:
        if recipe_requires_media(recipe):
            return _media_missing()
        sw_res = run_v2_sweep(
            recipe,
            clean["input"],
            data_classification=data_class,
            workspace_path=workspace_path,
            base=base,
            gd2_client=gd2_client,
            spend_ledger=s_ledger,
            calibration_ledger=c_ledger,
            policy_override=eff_policy,
        )
        if run_clamped:
            sw_res["classification_clamped"] = True
        return sw_res

    if clean.get("items") is not None:
        if has_any_media or recipe_requires_media(recipe):
            return _compact_run_result({
                "recipe_id": recipe["id"],
                "status": "ABSTAIN_MEDIA_REQUIRED",
                "action": "abstain",
                "raw_action": "abstain",
                "reasons": ["MULTI_ITEM_MEDIA_UNSUPPORTED"],
            })
        mi_res = run_v2_multi_item(
            recipe,
            clean["items"],
            data_classification=data_class,
            workspace_path=workspace_path,
            base=base,
            gd2_client=gd2_client,
            spend_ledger=s_ledger,
            calibration_ledger=c_ledger,
            policy_override=eff_policy,
        )
        compact_mi = _compact_multi_item_result(mi_res)
        if run_clamped:
            compact_mi["classification_clamped"] = True
        return compact_mi

    # Single canonical local-only preparation snapshot (ZERO network uploads because defer_upload=True).
    prepared = prepare_recipe_inputs(
        recipe,
        clean["input"],
        validated_files,
        clean.get("facts"),
        eff_policy,
        media_uri=media_uri,
        defer_upload=True,
        calibration_ledger=c_ledger,
        workspace_path=workspace_path,
    )
    if prepared["media_required_missing"]:
        return _media_missing()
    if has_any_media:
        from .runner import check_recipe_media_modalities

        mod_ok, mod_err = check_recipe_media_modalities(
            recipe,
            prepared["media_parts"],
            prepared["media_metadata"],
        )
        if not mod_ok:
            return _compact_run_result({
                "recipe_id": recipe["id"],
                "status": "ABSTAIN_MEDIA_REQUIRED",
                "action": "abstain",
                "raw_action": "abstain",
                "reasons": [mod_err or "MEDIA_MODALITY_MISMATCH"],
            })

    # Provider selection respects data classification (restricted -> local laya-mlx when available).
    rough_tokens = max(1, len(canonical(prepared["state"])) // 3)
    selected_provider = select_provider(
        eff_policy,
        data_class,
        rough_tokens,
        media_present=has_any_media,
        base=base,
        laya_socket_path=laya_socket_path,
    )
    if bool(clean.get("cascade", False)) and not has_any_media and selected_provider in CLOUD_ENGINES:
        # Laya answers first; an unsure answer escalates to the cloud engine the user chose.
        # The egress gate below checks that engine before anything leaves the machine.
        selected_provider = resolve_escalation_engine(eff_policy)

    # Egress is decided before any media upload or provider call; compute canonical snapshot
    # binding shape_sha256, input, facts, trusted_state_only, untrusted_content, media SHA-256s,
    # estimated cost, and policy fingerprint.
    egress = check_media_egress(
        eff_policy,
        data_classification=data_class,
        provider=selected_provider,
        media_present=has_any_media,
    )
    run_approval_id = clean.get("approval_id")
    from .ledger import estimate_modality_tokens, tokens_to_nano_usd
    from .runner import _compose_fenced_state, _conservative_question_token_bytes

    media_file_descriptors = [
        {
            "path": str(d.get("path") or d.get("uri") or ""),
            "size_bytes": int(d.get("size_bytes", 0)),
            "sha256": str(d.get("sha256") or digest(str(d.get("uri") or ""))),
        }
        for d in (prepared.get("media_descriptors") or ())
        if isinstance(d, Mapping)
    ]
    untrusted = clean.get("untrusted_content")
    trusted_only = clean.get("trusted_state_only")
    effective_preview_state = (
        _compose_fenced_state(trusted_only if trusted_only is not None else prepared["state"], untrusted)
        if untrusted is not None
        else prepared["state"]
    )
    sweep_grid: dict[str, list[Any]] | None = None
    if is_sweep:
        clips = prepared["media_metadata"].get("videos") or ()
        if clips:
            sweep_grid = sweep_grid_for_duration(recipe["grid"], float(clips[0].get("clip_seconds") or 0.0))
        pre_compiled = compile_sweep_pack(recipe, state=effective_preview_state, grid_override=sweep_grid)
    else:
        pre_compiled = compile_frozen_pack(recipe, state=effective_preview_state)
    meta_snap = prepared["media_metadata"] if has_any_media else {}
    est_tokens = estimate_modality_tokens(
        text_bytes=len(canonical(pre_compiled["compiled_state"]))
        + _conservative_question_token_bytes(pre_compiled["compiled_questions"]),
        images=meta_snap.get("images", ()),
        videos=meta_snap.get("videos", ()),
        audio_seconds=meta_snap.get("audio_seconds", ()),
        pdfs=meta_snap.get("pdfs", ()),
        num_questions=1,
    )
    from .runner import _rate_for
    est_cost_nano = (tokens_to_nano_usd(est_tokens, rate_nano_per_token=_rate_for(selected_provider))
                     if selected_provider in CLOUD_ENGINES else 0)
    policy_fp = digest({
        "enabled": eff_policy.get("enabled"),
        "media_egress": eff_policy.get("media_egress"),
        "allow_files_api_upload": eff_policy.get("allow_files_api_upload"),
        "allow_remote_media_uris": eff_policy.get("allow_remote_media_uris"),
        "cloud_providers_enabled": sorted(str(p) for p in eff_policy.get("cloud_providers_enabled", ())),
        "monthly_cap_usd": eff_policy.get("monthly_cap_usd"),
    })

    approved_egress = False
    pending_mcp_consume: tuple[str, str] | None = None
    if not egress["allowed"]:
        if egress.get("action") == "ask":
            kind = "egress_ask" if has_any_media else "provider_folder"
            req_digest = compute_request_digest(
                kind=kind,
                recipe_id=recipe["id"],
                shape_sha256=pre_compiled["shape_sha256"],
                data_classification=data_class,
                provider=selected_provider,
                media_files=media_file_descriptors,
                reserved_nano_usd=est_cost_nano,
                workspace_path=str(workspace_path) if workspace_path else None,
                extra={
                    "media_present": has_any_media,
                    "input_sha256": digest(prepared["state"]),
                    "facts_sha256": digest(prepared["facts"]),
                    "trusted_state_only_sha256": digest(trusted_only) if trusted_only is not None else None,
                    "untrusted_sha256": digest(untrusted) if untrusted is not None else None,
                    "policy_fingerprint": policy_fp,
                },
            )
            if run_approval_id is not None:
                # F-037: Verify before call, consume ONLY after provider call completes
                a_store.verify_approval(run_approval_id, req_digest)
                pending_mcp_consume = (run_approval_id, req_digest)
                approved_egress = True
            elif a_store.has_folder_provider_grant(
                workspace_path, selected_provider, require_media=has_any_media
            ):
                approved_egress = True
            if not approved_egress:
                pending = a_store.create_pending(
                    kind=kind,
                    request_digest=req_digest,
                    summary={
                        "recipe_id": recipe["id"],
                        "shape_sha256": pre_compiled["shape_sha256"],
                        "provider": selected_provider,
                        "data_classification": data_class,
                        "media_present": has_any_media,
                        "media_files": [
                            {
                                **mf,
                                "name": Path(mf["path"]).name if mf.get("path") else "",
                                "masked": bool(d.get("masked", False)),
                            }
                            for mf, d in zip(media_file_descriptors, prepared.get("media_descriptors") or ())
                        ] or media_file_descriptors,
                        "estimated_tokens": est_tokens,
                        "estimated_cost_nano_usd": est_cost_nano,
                        "reason": egress["reason"],
                    },
                    workspace_path=str(workspace_path) if workspace_path else None,
                    provider=selected_provider,
                    recipe_id=recipe["id"],
                    console_base_url=console_base_url,
                )
                stop_out = _egress_stop(
                    recipe["id"],
                    {
                        **egress,
                        "approval_id": pending["approval_id"],
                        "approval_url": pending["approval_url"],
                        "ui_resource": pending["ui_resource"],
                    },
                )
                if run_clamped:
                    stop_out["classification_clamped"] = True
                return stop_out
        else:
            stop_out = _egress_stop(recipe["id"], egress)
            if run_clamped:
                stop_out["classification_clamped"] = True
            return stop_out

    runner_policy = dict(eff_policy)
    if approved_egress:
        providers_enabled = list(runner_policy.get("cloud_providers_enabled") or [])
        if selected_provider not in providers_enabled:
            providers_enabled.append(selected_provider)
        runner_policy["cloud_providers_enabled"] = providers_enabled
        if has_any_media:
            runner_policy["media_egress"] = "allow_paid_cloud"

    if is_sweep:
        sw_media = run_v2_sweep(
            recipe,
            effective_preview_state,
            grid_override=sweep_grid,
            media_parts=prepared["media_parts"] or None,
            media_metadata=prepared["media_metadata"],
            media_materializer=prepared.get("materialize_media_parts"),
            data_classification=data_class,
            provider=selected_provider,
            workspace_path=workspace_path,
            base=base,
            gd2_client=gd2_client,
            spend_ledger=s_ledger,
            calibration_ledger=c_ledger,
            policy_override=runner_policy,
        )
        if pending_mcp_consume is not None:
            a_store.consume_approval(pending_mcp_consume[0], pending_mcp_consume[1])
        if run_clamped:
            sw_media["classification_clamped"] = True
        return sw_media

    res = run_v2_recipe(
        recipe,
        prepared["state"],
        facts=prepared["facts"],
        media_parts=prepared["media_parts"] or None,
        media_metadata=prepared["media_metadata"] if has_any_media else None,
        media_descriptors=prepared.get("media_descriptors"),
        media_materializer=prepared.get("materialize_media_parts"),
        uploaded_file_names=prepared.get("uploaded_file_names"),
        fact_provenance=prepared.get("fact_provenance"),
        data_classification=data_class,
        provider=selected_provider,
        workspace_path=workspace_path,
        base=base,
        gd2_client=gd2_client,
        spend_ledger=s_ledger,
        calibration_ledger=c_ledger,
        policy_override=runner_policy,
        untrusted_content=untrusted,
        trusted_state_only=trusted_only,
        approval_store=a_store,
        console_base_url=console_base_url,
        laya_socket_path=laya_socket_path,
        pre_gates=prepared.get("gates_run") or (),
        verification_contract_id=clean.get("verification_contract_id"),
        decision_cache=decision_cache,
        cascade=bool(clean.get("cascade", False)),
    )
    if pending_mcp_consume is not None:
        a_store.consume_approval(pending_mcp_consume[0], pending_mcp_consume[1])
    out_run = _compact_run_result(res)
    if run_clamped:
        out_run["classification_clamped"] = True
    return out_run


def _drain_oversized_line(stream) -> bool:
    remaining = 4_194_304
    while remaining > 0:
        chunk = stream.readline(min(65_536, remaining))
        if not chunk:
            return True
        if chunk.endswith(b"\n"):
            return True
        remaining -= len(chunk)
    return False


_DEFAULT_ELICITATION_TIMEOUT_S = 30.0
_MAX_MCP_LINE_BYTES = 512_000


class _FramedStdioReader:
    """Non-buffering line reader supporting select()-based deadlines with zero lost frames."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._buf = bytearray()
        self._eof = False
        try:
            self._fd: int | None = int(stream.fileno())
        except Exception:
            self._fd = None

    def _pop_line(self) -> tuple[bytes | None, bool]:
        """Return `(line, oversized)` if a complete line (or EOF remainder) is buffered."""
        nl = self._buf.find(b"\n")
        if nl != -1:
            line = bytes(self._buf[: nl + 1])
            del self._buf[: nl + 1]
            return line, len(line) > _MAX_MCP_LINE_BYTES
        if len(self._buf) > _MAX_MCP_LINE_BYTES:
            oversized_head = bytes(self._buf[: _MAX_MCP_LINE_BYTES + 1])
            self._buf.clear()
            return oversized_head, True
        if self._eof and self._buf:
            line = bytes(self._buf)
            self._buf.clear()
            return line, len(line) > _MAX_MCP_LINE_BYTES
        return None, False

    def read_line(self, *, timeout: float | None = None) -> tuple[bytes | None, bool, bool]:
        """Read one newline-delimited frame.

        Returns `(line, oversized, timed_out)`.
        """
        line, over = self._pop_line()
        if line is not None:
            return line, over, False
        if self._eof:
            return None, False, False
        if self._fd is None:
            raw = self._stream.readline(_MAX_MCP_LINE_BYTES + 1)
            if not raw:
                self._eof = True
                return None, False, False
            return raw, len(raw) > _MAX_MCP_LINE_BYTES, False

        deadline = (time.monotonic() + max(0.0, float(timeout))) if timeout is not None else None
        while True:
            wait: float | None = None
            if deadline is not None:
                wait = deadline - time.monotonic()
                if wait <= 0:
                    return None, False, True
            try:
                ready, _, _ = select.select([self._fd], [], [], wait)
            except (InterruptedError, OSError):
                ready = []
            if not ready:
                if deadline is not None and time.monotonic() >= deadline:
                    return None, False, True
                continue
            chunk = os.read(self._fd, 65_536)
            if not chunk:
                self._eof = True
                line, over = self._pop_line()
                return line, over, False
            self._buf.extend(chunk)
            line, over = self._pop_line()
            if line is not None:
                return line, over, False


def _elicitation_timeout_seconds() -> float:
    raw = os.environ.get("DECISION_LAYER_ELICITATION_TIMEOUT_S")
    if raw:
        try:
            val = float(raw)
            if math.isfinite(val):
                return max(0.05, min(300.0, val))
        except ValueError:
            pass
    return _DEFAULT_ELICITATION_TIMEOUT_S


def serve_v2(*, profile: str | None = None, base: Path | None = None) -> None:
    """Stdio JSON-RPC 2.0 MCP server loop with multiplexed elicitation & deadlines."""
    chosen = (profile or os.environ.get("DECISION_LAYER_MCP_PROFILE") or "v2").strip().lower()
    if chosen not in MCP_PROFILES:
        raise AutoError("MCP_PROFILE_INVALID")
    legacy = None
    if chosen == "legacy":
        from jevkit import mcp_server as legacy_mod
        legacy = legacy_mod

    initialized = False
    client_elicitation = False
    client_roots_capable = False
    launch_cwd = Path.cwd().resolve()
    cached_roots: list[Path] = [launch_cwd]
    # When user-global policy (`scope=user`, `enabled=true`) is active and the MCP host
    # does not advertise `roots/list` (e.g. global plugin launch from Antigravity/Codex),
    # allow workspaces under `$HOME` (still bounded by policy `deny_paths` / `allow_paths`).
    try:
        _init_binding = resolve_effective_policy(None, base=base)
        if (
            _init_binding.get("scope") == "user"
            and isinstance(_init_binding.get("policy"), Mapping)
            and _init_binding["policy"].get("enabled") is True
        ):
            _home_resolved = Path.home().resolve()
            if _home_resolved not in cached_roots:
                cached_roots.append(_home_resolved)
    except Exception:
        pass
    integrity = verify_runtime_manifest()
    runtime_tampered = not bool(integrity.get("ok", True))
    reader = _FramedStdioReader(sys.stdin.buffer)
    pending_requests: collections.deque[dict[str, Any]] = collections.deque()

    def _send(obj: Mapping[str, Any]) -> None:
        print(canonical(obj).decode(), flush=True)

    def _parse_root_paths(roots_list: Any) -> list[Path]:
        from urllib.parse import unquote, urlparse

        out: list[Path] = [launch_cwd]
        if isinstance(roots_list, list):
            for entry in roots_list:
                uri = entry.get("uri") if isinstance(entry, Mapping) else None
                if isinstance(uri, str) and uri.startswith("file://"):
                    p = Path(unquote(urlparse(uri).path)).resolve()
                    if p not in out:
                        out.append(p)
        return out

    def _refresh_client_roots() -> None:
        nonlocal cached_roots
        if not client_roots_capable:
            return
        req_id = f"roots-{int(time.time() * 1000)}"
        _send({"jsonrpc": "2.0", "id": req_id, "method": "roots/list", "params": {}})
        reply = _await_elicitation_reply(req_id, 5.0)
        if isinstance(reply, Mapping) and isinstance(reply.get("result"), Mapping):
            cached_roots = _parse_root_paths(reply["result"].get("roots"))

    def _handle_non_tool(req: Mapping[str, Any]) -> bool:
        """Handle control/read JSON-RPC methods immediately; return True if handled."""
        nonlocal initialized, client_elicitation, client_roots_capable
        rid = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}
        if not isinstance(params, dict):
            _send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "MCP_PARAMS"}})
            return True
        try:
            if method == "initialize":
                proto = params.get("protocolVersion")
                caps = params.get("capabilities") or {}
                client_elicitation = supports_elicitation(caps)
                client_roots_capable = isinstance(caps, Mapping) and ("roots" in caps)
                initialized = True
                result: Any = {
                    "protocolVersion": proto if proto in MCP_VERSIONS else MCP_VERSIONS[0],
                    "serverInfo": {"name": "qualixar-decision-layer", "version": __version__},
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "instructions": (
                        "Qualixar Decision Layer v2.0 advisory control plane. "
                        "Use decide_route, decide_run, and decide_record. "
                        "All responses are advisory (execution_authorized: false)."
                    ),
                }
                _send({"jsonrpc": "2.0", "id": rid, "result": result})
                if client_roots_capable:
                    _refresh_client_roots()
                return True
            elif method == "ping":
                result = {}
            elif not initialized:
                raise AutoError("MCP_INITIALIZE_FIRST")
            elif method == "tools/list":
                result = {"tools": definitions_v2(profile=chosen, legacy=legacy)}
            elif method == "resources/list":
                store = ApprovalStore(resolve_approvals_db_path(base))
                items = store.list_pending()
                result = {
                    "resources": [
                        {
                            "uri": f"ui://qualixar-decision/approval/{item['approval_id']}",
                            "name": f"Approval {item['approval_id']} ({item['kind']})",
                            "mimeType": "text/html",
                        }
                        for item in items
                    ]
                }
            elif method == "resources/read":
                uri = str(params.get("uri", ""))
                prefix = "ui://qualixar-decision/approval/"
                if not uri.startswith(prefix):
                    raise AutoError("MCP_RESOURCE_NOT_FOUND")
                aid = uri[len(prefix):].strip()
                store = ApprovalStore(resolve_approvals_db_path(base))
                row = store.get_approval(aid)
                if row is None:
                    raise AutoError("MCP_RESOURCE_NOT_FOUND")
                html_doc = render_ui_approval_widget(
                    row, console_url=store.approval_preview_url(aid)
                )
                result = {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "text/html",
                            "text": html_doc,
                        }
                    ]
                }
            elif method == "tools/call":
                return False
            else:
                _send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "Method not found"}})
                return True
            _send({"jsonrpc": "2.0", "id": rid, "result": result})
            return True
        except AutoError as err:
            _send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": str(err)}})
            return True
        except Exception:
            _send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": "Internal error"}})
            return True

    def _await_elicitation_reply(elicit_id: str, timeout_s: float) -> Mapping[str, Any] | None:
        """Multiplex incoming MCP traffic until `elicit_id` reply arrives or deadline expires."""
        deadline = time.monotonic() + timeout_s
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                _send({
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": elicit_id, "reason": "ELICITATION_TIMEOUT"},
                })
                return None
            line, oversized, timed_out = reader.read_line(timeout=rem)
            if timed_out:
                _send({
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": elicit_id, "reason": "ELICITATION_TIMEOUT"},
                })
                return None
            if line is None:
                return None
            if oversized:
                _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32602, "message": "MCP_MESSAGE_SIZE"}})
                continue
            try:
                msg = decode(line)
            except Exception:
                continue
            if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
                continue
            if "method" not in msg and msg.get("id") == elicit_id:
                return msg
            if "id" not in msg:
                continue
            if "method" in msg:
                if not _handle_non_tool(msg):
                    pending_requests.append(msg)

    while True:
        if pending_requests:
            req = pending_requests.popleft()
        else:
            line, oversized, _ = reader.read_line(timeout=None)
            if line is None:
                break
            if oversized:
                _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32602, "message": "MCP_MESSAGE_SIZE"}})
                continue
            try:
                req = decode(line)
                if not isinstance(req, dict) or req.get("jsonrpc") != "2.0":
                    raise AutoError("MCP_REQUEST")
            except AutoError as err:
                _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32602, "message": str(err)}})
                continue
            except Exception:
                _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": "Internal error"}})
                continue

        if "id" not in req:
            if req.get("method") == "notifications/roots/list_changed":
                _refresh_client_roots()
            continue
        if "method" not in req:
            continue
        if _handle_non_tool(req):
            continue

        rid = req["id"]
        params = req.get("params") or {}
        if runtime_tampered:
            _send({
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "content": [{"type": "text", "text": "RUNTIME_MODIFIED"}],
                    "isError": True,
                },
            })
            continue
        try:
            output = dispatch_v2(
                params.get("name", ""),
                params.get("arguments", {}),
                profile=chosen,
                legacy=legacy,
                base=base,
                allowed_roots=cached_roots,
                default_workspace=launch_cwd,
            )
            if client_elicitation and output.get("approval_id"):
                store = ApprovalStore(resolve_approvals_db_path(base))
                row = store.get_approval(str(output["approval_id"]))
                if row is not None:
                    elicit_payload = build_elicitation_request(row)
                    if os.environ.get("DECISION_LAYER_MCP_DISABLE_ELICITATION") != "1":
                        elicit_id = f"elicit-{row['approval_id']}"
                        _send({
                            "jsonrpc": "2.0",
                            "id": elicit_id,
                            "method": elicit_payload["method"],
                            "params": elicit_payload["params"],
                        })
                        elicit_resp = _await_elicitation_reply(elicit_id, _elicitation_timeout_seconds())
                        if elicit_resp is None:
                            output = {**output, "elicitation_timed_out": True}
                        else:
                            el_res = elicit_resp.get("result")
                            output = {**output, "elicitation_response": el_res}
                            if (
                                isinstance(el_res, Mapping)
                                and el_res.get("action") == "accept"
                                and isinstance(el_res.get("content"), Mapping)
                            ):
                                content_map = el_res["content"]
                                kind = str(row.get("kind", ""))
                                try:
                                    if kind == "shortlist" and content_map.get("selected_id"):
                                        store.grant_approval(
                                            row["approval_id"],
                                            "shortlist_pick",
                                            payload={"selected_id": str(content_map["selected_id"])},
                                            granted_via="elicitation",
                                        )
                                        output = {**output, "elicitation_granted": True}
                                    elif kind == "must_ask" and content_map:
                                        store.grant_approval(
                                            row["approval_id"],
                                            "must_ask_args",
                                            payload={"args": dict(content_map)},
                                            granted_via="elicitation",
                                        )
                                        output = {**output, "elicitation_granted": True}
                                    elif content_map.get("decision") in ("allow_once", "deny"):
                                        store.grant_approval(
                                            row["approval_id"],
                                            str(content_map["decision"]),
                                            granted_via="elicitation",
                                        )
                                        output = {
                                            **output,
                                            "elicitation_granted": content_map["decision"] != "deny",
                                        }
                                    elif "decision" in content_map:
                                        # F-006: Never allow elicitation to mint persistent folder/provider grants!
                                        output = {
                                            **output,
                                            "elicitation_granted": False,
                                            "reason": "PERSISTENT_GRANT_REQUIRES_CONSOLE",
                                        }
                                except AutoError:
                                    pass
                    output = {**output, "elicitation_hint": elicit_payload}
            result = {"content": [{"type": "text", "text": canonical(output).decode()}], "isError": False}
        except Exception as err:
            safe = str(err) if isinstance(err, AutoError) else "DECISION_TOOL_UNAVAILABLE"
            content = [{"type": "text", "text": safe}]
            if safe in _V2_HINTS:
                content.append({"type": "text", "text": "Hint: " + _V2_HINTS[safe]})
            result = {"content": content, "isError": True}
        _send({"jsonrpc": "2.0", "id": rid, "result": result})
