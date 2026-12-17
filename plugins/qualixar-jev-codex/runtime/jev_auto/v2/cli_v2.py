"""Primary CLI entrypoint (`qdecide`) for Qualixar Decision Layer v2.0.

Pure Python standard library. Keeps catalog inspection, doctor diagnostics,
overlay validation, policy configuration, dry-run calibration, canary replays,
Laya worker management, Decision Console launch, and offline self-tests in the
CLI rather than consuming the LLM's MCP tool schema budget.

Human-approval and certification promotion remain UI-only via the local loopback
Decision Console (`qdecide ui`), never via CLI flags.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from ..common import AutoError, home_root
from .calibration import certify_cell
from .canary import run_canary
from .claim_gate import min_zero_error_n
from .gd2 import inspect_gd2_key_source
from .laya_worker import LayaUDSClient, default_socket_path
from .ledger import SpendLedger
from .mcp_v2 import (
    MCP_PROFILES,
    default_catalog_v2_path,
    dispatch_v2,
    load_v2_catalog_and_overlays,
    serve_v2,
)
from .receipt import CalibrationLedger, resolve_cal_db_path
from .schema import compile_frozen_pack
from .skillsight import SkillSightIndex
from .user_policy import (
    DATA_CLASSIFICATIONS,
    MEDIA_EGRESS_MODES,
    VALID_PROVIDERS,
    default_user_policy,
    load_user_policy,
    save_user_policy,
    user_policy_path,
)


def _scan_legacy_grants(base: Path) -> list[dict[str, Any]]:
    """Read-only scan for legacy v1 workspace grants (never modifies or deletes)."""
    found: list[dict[str, Any]] = []
    if not base.is_dir() or base.is_symlink():
        return found
    for child in sorted(base.iterdir()):
        if child.name == "retired" or not child.is_dir() or child.is_symlink():
            continue
        for fname in ("policy.json", "grant.json"):
            candidate = child / fname
            if not candidate.is_file() or candidate.is_symlink():
                continue
            try:
                doc = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(doc, dict):
                continue
            provider = str(doc.get("provider", ""))
            mode = str(doc.get("mode", doc.get("data_level", "")))
            if provider == "typesafe" or "maximum" in mode.lower():
                found.append({
                    "workspace_hash": child.name,
                    "file": fname,
                    "provider": provider or "unknown",
                    "mode": mode or "unknown",
                    "enabled": bool(doc.get("enabled", False)),
                })
    return found


def run_doctor(
    *,
    base: Path | None = None,
    catalog_path: Path | None = None,
    overlay_dir: Path | None = None,
    credential_store: Any | None = None,
) -> dict[str, Any]:
    """Run non-destructive health, policy, credential, overlay, Laya UDS, and legacy diagnostics."""
    state_root = Path(base) if base is not None else home_root()
    cpath = Path(catalog_path) if catalog_path is not None else default_catalog_v2_path()

    # 1. Built-in v2 catalog
    catalog_ok = True
    catalog_error = None
    builtin_count = 0
    try:
        builtins = load_v2_catalog_and_overlays(catalog_path=cpath, overlay_dir=state_root / "__no_overlay__")
        builtin_count = len(builtins)
    except AutoError as err:
        catalog_ok = False
        catalog_error = str(err)
        builtins = {}

    # 2. User policy
    pol_path = user_policy_path(state_root)
    policy_status: dict[str, Any]
    try:
        pol = load_user_policy(state_root)
        if pol is None:
            policy_status = {"present": False, "enabled": False, "path": str(pol_path)}
        else:
            policy_status = {
                "present": True,
                "enabled": bool(pol.get("enabled")),
                "scope": pol.get("scope"),
                "default_data_classification": pol.get("default_data_classification"),
                "media_egress": pol.get("media_egress"),
                "cloud_providers_enabled": list(pol.get("cloud_providers_enabled", [])),
                "monthly_cap_usd": pol.get("monthly_cap_usd"),
            }
    except AutoError as err:
        policy_status = {"present": True, "valid": False, "error": str(err)}
        pol = None

    # 3. GD2 API key source (Keychain -> env -> missing)
    gd2_key_source = inspect_gd2_key_source(credential_store=credential_store)

    # 4. User overlay packs
    eff_overlay = (
        Path(overlay_dir)
        if overlay_dir is not None
        else Path((pol or default_user_policy())["overlay_packs_dir"])
    )
    overlay_status: dict[str, Any]
    quarantined_overlays: list[dict[str, str]] = []
    try:
        combined = load_v2_catalog_and_overlays(
            catalog_path=cpath,
            overlay_dir=eff_overlay,
            quarantined_out=quarantined_overlays,
        )
        overlay_ids = sorted(set(combined) - set(builtins))
        all_green = all(
            compile_frozen_pack(combined[rid], check_code="a1b2c3")["envelope"]["in_green_envelope"]
            for rid in overlay_ids
        )
        overlay_status = {
            "ok": True,
            "count": len(overlay_ids),
            "ids": overlay_ids,
            "all_in_green_envelope": all_green,
            "quarantined": quarantined_overlays,
        }
    except AutoError as err:
        overlay_status = {"ok": False, "error": str(err), "quarantined": quarantined_overlays}

    # 5. Shared warm Laya UDS socket (read-only: never creates socket dir during doctor)
    laya_alive = False
    sock_exists = False
    sock_error = None
    try:
        sock = state_root / "laya-uds" / "laya-v2.sock"
        sock_exists = sock.exists()
        if sock_exists:
            client = LayaUDSClient(sock, timeout=0.3)
            ping = client.ping()
            laya_alive = bool(ping.get("pong"))
    except AutoError as err:
        laya_alive = False
        sock_error = str(err)

    # 6. Legacy grants inspection (read-only)
    legacy_grants = _scan_legacy_grants(state_root)

    return {
        "ok": catalog_ok and overlay_status.get("ok", False),
        "gd2_key_source": gd2_key_source,
        "catalog": {
            "ok": catalog_ok,
            "builtin_recipes": builtin_count,
            "error": catalog_error,
        },
        "user_policy": policy_status,
        "overlays": overlay_status,
        "shared_laya_uds": {
            "socket_exists": sock_exists,
            "warm_reachable": laya_alive,
            **({"error": sock_error} if sock_error else {}),
        },
        "legacy_grants": {
            "count": len(legacy_grants),
            "grants": legacy_grants,
        },
    }


def run_selftest(*, catalog_path: Path | None = None) -> dict[str, Any]:
    """Offline deterministic v2 contract self-test (zero network, zero API key)."""
    cpath = Path(catalog_path) if catalog_path is not None else default_catalog_v2_path()
    recipes = load_v2_catalog_and_overlays(catalog_path=cpath, overlay_dir=cpath.parent / "__none__")
    compiled_count = 0
    for rid, rec in sorted(recipes.items()):
        compiled = compile_frozen_pack(rec, check_code="a1b2c3")
        if not compiled["envelope"]["in_green_envelope"]:
            raise AutoError(f"SELFTEST_ENVELOPE_FAILED:{rid}")
        compiled_count += 1

    expected_cp = {
        (0.10, 1.0): 29,
        (0.05, 1.0): 59,
        (0.05, 2.5): 149,
        (0.05, 5.0): 299,
        (0.02, 2.5): 373,
    }
    for (delta0, kappa), expected_n in expected_cp.items():
        actual_n = min_zero_error_n(delta0 / kappa, alpha=0.05)
        if actual_n != expected_n:
            raise AutoError(f"SELFTEST_CP_MISMATCH:{actual_n}!={expected_n}")

    idx = SkillSightIndex.build([
        {"id": "tool_a", "description": "Common enterprise tool to inspect git diffs and hunks."},
        {"id": "tool_b", "description": "Common enterprise tool to run pytest unit test suites."},
        {"id": "tool_c", "description": "Common enterprise tool to probe video frame rate."},
        {"id": "tool_d", "description": "Common enterprise tool to query local SQLite databases."},
    ])
    hit = idx.shortlist("inspect git diffs and hunks")
    if not hit.candidates or hit.candidates[0].id != "tool_a":
        raise AutoError("SELFTEST_SKILLSIGHT_FAILED")

    return {
        "ok": True,
        "offline": True,
        "builtin_v2_recipes_verified": compiled_count,
        "clopper_pearson_checks": len(expected_cp),
        "skillsight_smoke": "passed",
    }


def _parse_json_or_text(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="qdecide",
        description="Qualixar Decision Layer v2.0 CLI (primary CLI; `jev` alias preserved).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    doc = sub.add_parser("doctor", help="Inspect catalog, user policy, key source, overlays, Laya UDS, and legacy grants.")
    doc.add_argument("--base", type=Path, default=None)
    doc.add_argument("--overlay-dir", type=Path, default=None)

    cat = sub.add_parser("catalog", help="List built-in v2 recipes and user overlay packs.")
    cat.add_argument("--recipe", type=str, default=None)
    cat.add_argument("--overlay-dir", type=Path, default=None)

    ov = sub.add_parser("overlays", help="Validate user overlay packs without shadowing built-ins.")
    ov.add_argument("--overlay-dir", type=Path, default=None)

    st = sub.add_parser("status", help="Show local spend ledger, receipt chain, and policy summary.")
    st.add_argument("--base", type=Path, default=None)

    pol = sub.add_parser("policy", help="Inspect or configure user-global policy (scope: user).")
    pol_sub = pol.add_subparsers(dest="policy_cmd", required=True)
    pol_show = pol_sub.add_parser("show", help="Show current user_policy.json.")
    pol_show.add_argument("--base", type=Path, default=None)
    pol_init = pol_sub.add_parser("set", help="Write validated user_policy.json (0600).")
    pol_init.add_argument("--base", type=Path, default=None)
    pol_init.add_argument("--enable", action="store_true")
    pol_init.add_argument("--disable", action="store_true")
    pol_init.add_argument("--classification", choices=DATA_CLASSIFICATIONS, default=None)
    pol_init.add_argument("--media-egress", choices=MEDIA_EGRESS_MODES, default=None)
    pol_init.add_argument("--provider", action="append", choices=VALID_PROVIDERS, default=None)
    pol_init.add_argument("--monthly-cap", type=float, default=None)
    pol_init.add_argument("--overlay-dir", type=str, default=None)

    run_p = sub.add_parser("run", help="Evaluate one built-in or overlay v2 decision recipe.")
    run_p.add_argument("--recipe", required=True, type=str)
    run_p.add_argument("--input", required=True, type=str)
    run_p.add_argument("--items", type=str, default=None, help="JSON array of items for offline multi-item batch evaluation.")
    run_p.add_argument("--facts", type=str, default=None)
    run_p.add_argument("--file", dest="files", action="append", default=[])
    run_p.add_argument("--classification", choices=DATA_CLASSIFICATIONS, default=None)
    run_p.add_argument("--workspace", type=str, default=None)
    run_p.add_argument("--base", type=Path, default=None)

    route_p = sub.add_parser("route", help="Route a need across candidate tools/skills.")
    route_p.add_argument("--need", required=True, type=str)
    route_p.add_argument("--candidates", required=True, type=str, help="JSON string or path to JSON candidate list.")
    route_p.add_argument("--classification", choices=DATA_CLASSIFICATIONS, default=None)
    route_p.add_argument("--workspace", type=str, default=None)
    route_p.add_argument("--base", type=Path, default=None)

    cal_p = sub.add_parser("calibrate", help="Inspect cell certification readiness (dry-run only; promotion is UI-only).")
    cal_p.add_argument("--cell", type=str, default=None)
    cal_p.add_argument("--dry-run", action="store_true", default=True)
    cal_p.add_argument("--target-precision", type=float, default=0.95)
    cal_p.add_argument("--base", type=Path, default=None)

    can_p = sub.add_parser("canary", help="Run pinned N=30 silent-model-drift canary checks.")
    can_sub = can_p.add_subparsers(dest="canary_cmd", required=True)
    can_run = can_sub.add_parser("run", help="Run the pinned canary suite against GD2 (or --stub for offline dry run).")
    can_run.add_argument("--suite", type=Path, default=None)
    can_run.add_argument("--cell", type=str, default=None)
    can_run.add_argument("--stub", action="store_true", help="Explicit offline synthetic dry-run against baseline probs.")
    can_run.add_argument("--stub-delta", type=float, default=0.0)
    can_run.add_argument("--base", type=Path, default=None)
    can_inst = can_sub.add_parser("install-agent", help="Install the weekly macOS LaunchAgent plist for canary runs.")
    can_inst.add_argument("--qdecide-path", type=Path, default=None)
    can_inst.add_argument("--launch-agents-dir", type=Path, default=None)
    can_inst.add_argument("--load", action="store_true", help="Also bootstrap the LaunchAgent via launchctl.")
    can_media = can_sub.add_parser("run-media", help="Run the multimodal media QA smoke check and log result.")
    can_media.add_argument("--mode", choices=("stub", "live"), default="stub")
    can_media.add_argument("--base", type=Path, default=None)
    can_minst = can_sub.add_parser("install-media-agent", help="Install the weekly macOS LaunchAgent plist for media smoke.")
    can_minst.add_argument("--qdecide-path", type=Path, default=None)
    can_minst.add_argument("--launch-agents-dir", type=Path, default=None)
    can_minst.add_argument("--load", action="store_true", help="Also bootstrap the LaunchAgent via launchctl.")

    laya_p = sub.add_parser("laya", help="Manage the shared warm local Laya-MLX UDS worker.")
    laya_sub = laya_p.add_subparsers(dest="laya_cmd", required=True)
    for lcmd in ("serve", "stop", "status"):
        lp = laya_sub.add_parser(lcmd, help=f"{lcmd.capitalize()} the shared Laya-MLX UDS worker.")
        lp.add_argument("--socket", type=Path, default=None)
        lp.add_argument("--base", type=Path, default=None)
        if lcmd == "serve":
            lp.add_argument("--idle-timeout", type=float, default=600.0)
    laya_inst = laya_sub.add_parser("install-agent", help="Install the macOS LaunchAgent plist for the shared Laya worker.")
    laya_inst.add_argument("--qdecide-path", type=Path, default=None)
    laya_inst.add_argument("--launch-agents-dir", type=Path, default=None)
    laya_inst.add_argument("--load", action="store_true", help="Also bootstrap the LaunchAgent via launchctl.")

    tr_p = sub.add_parser("test-run", help="Execute a pre-bound deterministic test contract as broker and record receipt-bound evidence.")
    tr_p.add_argument("--receipt", required=True, type=str, help="Receipt SHA-256 carrying the pre-decision verification contract.")
    tr_p.add_argument("--base", type=Path, default=None)
    tr_p.add_argument("command", nargs=argparse.REMAINDER)

    ui_p = sub.add_parser("ui", help="Open the local loopback Decision Console in your browser.")
    ui_p.add_argument("--route", type=str, default="/v2/policy")
    ui_p.add_argument("--approve", type=str, default=None, help="Open a single-approval scoped browser session for this approval_id.")
    ui_p.add_argument("--workspace", type=Path, default=Path.cwd())
    ui_p.add_argument("--base", type=Path, default=None)
    ui_p.add_argument("--print-url-only", action="store_true", help="Start check and exit immediately (for tests).")

    sub.add_parser("selftest", help="Run offline deterministic v2 contract self-test (zero network).")

    mcp_p = sub.add_parser("mcp", help="Start the stdio JSON-RPC 2.0 MCP server.")
    mcp_p.add_argument("--profile", choices=MCP_PROFILES, default=None)
    mcp_p.add_argument("--base", type=Path, default=None)

    leg = sub.add_parser("legacy", help="Forward arguments to the legacy v1 jev CLI.")
    leg.add_argument("args", nargs=argparse.REMAINDER)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if ns.cmd == "doctor":
            out = run_doctor(base=ns.base, overlay_dir=ns.overlay_dir)
            print(json.dumps(out, indent=2, sort_keys=True))
            return 0 if out["ok"] else 1

        if ns.cmd == "selftest":
            out = run_selftest()
            print(json.dumps(out, indent=2, sort_keys=True))
            return 0

        if ns.cmd == "catalog":
            builtins = load_v2_catalog_and_overlays(overlay_dir=default_catalog_v2_path().parent / "__none__")
            combined = load_v2_catalog_and_overlays(overlay_dir=ns.overlay_dir)
            if ns.recipe:
                rec = combined.get(ns.recipe)
                if rec is None:
                    raise AutoError("RECIPE_NOT_FOUND")
                compiled = compile_frozen_pack(rec, check_code="a1b2c3")
                out = {
                    "id": rec["id"],
                    "version": rec["version"],
                    "pack": rec.get("pack", "custom"),
                    "source": "builtin" if rec["id"] in builtins else "overlay",
                    "status": rec.get("status"),
                    "shape_sha256": compiled["shape_sha256"],
                    "envelope": compiled["envelope"],
                    "allowed_actions": rec["allowed_actions"],
                    "high_impact_actions": rec.get("high_impact_actions", []),
                }
            else:
                out = {
                    "count": len(combined),
                    "builtin_count": len(builtins),
                    "overlay_count": len(combined) - len(builtins),
                    "recipes": [
                        {
                            "id": rid,
                            "pack": rec.get("pack", "custom"),
                            "version": rec["version"],
                            "source": "builtin" if rid in builtins else "overlay",
                            "status": rec.get("status"),
                        }
                        for rid, rec in sorted(combined.items())
                    ],
                }
            print(json.dumps(out, indent=2, sort_keys=True))
            return 0

        if ns.cmd == "overlays":
            builtins = load_v2_catalog_and_overlays(overlay_dir=default_catalog_v2_path().parent / "__none__")
            combined = load_v2_catalog_and_overlays(overlay_dir=ns.overlay_dir)
            overlay_ids = sorted(set(combined) - set(builtins))
            rows = []
            for rid in overlay_ids:
                c = compile_frozen_pack(combined[rid], check_code="a1b2c3")
                rows.append({
                    "id": rid,
                    "pack": combined[rid].get("pack"),
                    "shape_sha256": c["shape_sha256"],
                    "envelope": c["envelope"],
                })
            print(json.dumps({"ok": True, "count": len(rows), "overlays": rows}, indent=2, sort_keys=True))
            return 0

        if ns.cmd == "status":
            root = Path(ns.base) if ns.base is not None else home_root()
            pol = load_user_policy(root)
            spend = SpendLedger.from_policy(root, pol)
            cal = CalibrationLedger(resolve_cal_db_path(root))
            out = {
                "user_policy_enabled": bool(pol and pol.get("enabled")),
                "gd2_key_source": inspect_gd2_key_source(),
                "spend": spend.summary(),
                "receipt_chain": cal.verify_chain(),
            }
            print(json.dumps(out, indent=2, sort_keys=True))
            return 0

        if ns.cmd == "policy":
            root = Path(ns.base) if ns.base is not None else home_root()
            if ns.policy_cmd == "show":
                pol = load_user_policy(root)
                print(json.dumps({"present": pol is not None, "policy": pol or default_user_policy()}, indent=2, sort_keys=True))
                return 0
            cur = load_user_policy(root) or default_user_policy()
            if ns.enable and ns.disable:
                raise AutoError("USER_POLICY_INVALID")
            if ns.enable:
                cur["enabled"] = True
            elif ns.disable:
                cur["enabled"] = False
            if ns.classification is not None:
                cur["default_data_classification"] = ns.classification
            if ns.media_egress is not None:
                cur["media_egress"] = ns.media_egress
            if ns.provider is not None:
                cur["cloud_providers_enabled"] = list(dict.fromkeys(ns.provider))
            if ns.monthly_cap is not None:
                cur["monthly_cap_usd"] = float(ns.monthly_cap)
            if ns.overlay_dir is not None:
                cur["overlay_packs_dir"] = ns.overlay_dir
            save_user_policy(cur, root)
            print(json.dumps({"saved": True, "policy": cur}, indent=2, sort_keys=True))
            return 0

        if ns.cmd == "run":
            args: dict[str, Any] = {
                "recipe": ns.recipe,
                "input": _parse_json_or_text(ns.input),
            }
            if ns.items is not None:
                parsed_items = _parse_json_or_text(ns.items)
                if not isinstance(parsed_items, list):
                    raise AutoError("V2_MULTI_ITEM_INVALID")
                args["items"] = parsed_items
            if ns.facts:
                parsed_facts = _parse_json_or_text(ns.facts)
                if not isinstance(parsed_facts, dict):
                    raise AutoError("MCP_ARGUMENT_TYPE")
                args["facts"] = parsed_facts
            if ns.files:
                args["files"] = list(ns.files)
            if ns.classification:
                args["data_classification"] = ns.classification
            if ns.workspace:
                args["workspace_path"] = ns.workspace
            out = dispatch_v2("decide_run", args, base=ns.base)
            print(json.dumps(out, indent=2, sort_keys=True))
            return 0

        if ns.cmd == "route":
            cand_path = Path(ns.candidates)
            if cand_path.is_file():
                cands = json.loads(cand_path.read_text(encoding="utf-8"))
            else:
                cands = json.loads(ns.candidates)
            args = {"need": ns.need, "candidates": cands}
            if ns.classification:
                args["data_classification"] = ns.classification
            if ns.workspace:
                args["workspace_path"] = ns.workspace
            out = dispatch_v2("decide_route", args, base=ns.base)
            print(json.dumps(out, indent=2, sort_keys=True))
            return 0

        if ns.cmd == "calibrate":
            root = Path(ns.base) if ns.base is not None else home_root()
            cal_path = resolve_cal_db_path(root)
            if not cal_path.exists():
                print(json.dumps({"ok": True, "dry_run": True, "cells": []}, indent=2, sort_keys=True))
                return 0
            cal = CalibrationLedger(cal_path)
            if ns.cell:
                rep = certify_cell(
                    cal,
                    ns.cell,
                    target_precision=float(ns.target_precision),
                    promote=False,
                    dry_run=True,
                )
                print(json.dumps(rep, indent=2, sort_keys=True))
                return 0
            reports = [
                certify_cell(
                    cal,
                    c["cell_id"],
                    target_precision=float(ns.target_precision),
                    promote=False,
                    dry_run=True,
                )
                for c in cal.list_cells()
            ]
            print(json.dumps({"ok": True, "dry_run": True, "cells": reports}, indent=2, sort_keys=True))
            return 0

        if ns.cmd == "canary":
            if ns.canary_cmd == "install-agent":
                from .canary import install_launch_agent, render_weekly_canary_launchd_plist
                import shutil as _shutil

                exe = ns.qdecide_path or Path(_shutil.which("qdecide") or (Path.home() / ".local" / "bin" / "qdecide"))
                plist = render_weekly_canary_launchd_plist(exe)
                dst = install_launch_agent(
                    plist,
                    "ai.qualixar.decision-layer.canary",
                    launch_agents_dir=ns.launch_agents_dir,
                    bootstrap=bool(ns.load),
                )
                print(json.dumps({"ok": True, "installed": str(dst), "executable": str(exe), "bootstrapped": bool(ns.load)}, indent=2, sort_keys=True))
                return 0
            if ns.canary_cmd == "install-media-agent":
                from .canary import install_launch_agent, render_weekly_media_smoke_launchd_plist
                import shutil as _shutil

                exe = ns.qdecide_path or Path(_shutil.which("qdecide") or (Path.home() / ".local" / "bin" / "qdecide"))
                plist = render_weekly_media_smoke_launchd_plist(exe)
                dst = install_launch_agent(
                    plist,
                    "ai.qualixar.decision-layer.media-smoke",
                    launch_agents_dir=ns.launch_agents_dir,
                    bootstrap=bool(ns.load),
                )
                print(json.dumps({"ok": True, "installed": str(dst), "executable": str(exe), "bootstrapped": bool(ns.load)}, indent=2, sort_keys=True))
                return 0
            if ns.canary_cmd == "run-media":
                from .media_harness import run_media_e2e_harness

                root = Path(ns.base) if ns.base is not None else home_root()
                report_obj = run_media_e2e_harness(
                    mode=ns.mode,
                    base=root,
                    isolated_smoke=(ns.mode == "stub"),
                )
                drifted = not bool(report_obj.get("ok"))
                if ns.mode == "live":
                    cal = CalibrationLedger(resolve_cal_db_path(root))
                    cal.record_canary_run(
                        "media-smoke-weekly",
                        {
                            "severity": "OK" if not drifted else "MEDIA_SMOKE_FAILED",
                            "drifted": drifted,
                            "linf": 0.0,
                            "mean_abs_diff": 0.0,
                            "t_stat": 0.0,
                            "media_smoke": report_obj,
                        },
                    )
                print(json.dumps(report_obj, indent=2, sort_keys=True))
                return 0 if not drifted else 1
            if ns.stub:
                # Offline synthetic dry-run MUST NOT create or mutate any SQLite ledgers!
                rep = run_canary(
                    suite_path=ns.suite,
                    calibration_ledger=None,
                    spend_ledger=None,
                    policy_override=None,
                    base=None,
                    cell_id=ns.cell,
                    stub_delta=float(ns.stub_delta),
                    dry_run=True,
                )
                print(json.dumps(rep, indent=2, sort_keys=True))
                return 0 if not rep.get("drifted") else 1
            root = Path(ns.base) if ns.base is not None else home_root()
            cal = CalibrationLedger(resolve_cal_db_path(root))
            pol = load_user_policy(root)
            spend = SpendLedger.from_policy(root, pol)
            rep = run_canary(
                suite_path=ns.suite,
                calibration_ledger=cal,
                spend_ledger=spend,
                policy_override=pol,
                base=root,
                cell_id=ns.cell,
                stub_delta=None,
                dry_run=False,
            )
            print(json.dumps(rep, indent=2, sort_keys=True))
            return 0 if not rep.get("drifted") else 1

        if ns.cmd == "laya":
            if ns.laya_cmd == "install-agent":
                from .canary import install_launch_agent, render_laya_launchd_plist
                import shutil as _shutil

                exe = ns.qdecide_path or Path(_shutil.which("qdecide") or (Path.home() / ".local" / "bin" / "qdecide"))
                plist = render_laya_launchd_plist(exe)
                dst = install_launch_agent(
                    plist,
                    "ai.qualixar.decision-layer.laya",
                    launch_agents_dir=ns.launch_agents_dir,
                    bootstrap=bool(ns.load),
                )
                print(json.dumps({"ok": True, "installed": str(dst), "executable": str(exe), "bootstrapped": bool(ns.load)}, indent=2, sort_keys=True))
                return 0
            sock = Path(ns.socket) if ns.socket is not None else default_socket_path(ns.base)
            if ns.laya_cmd == "status":
                alive = False
                info: dict[str, Any] = {"socket": str(sock), "exists": sock.exists()}
                if sock.exists():
                    try:
                        client = LayaUDSClient(sock, timeout=0.5)
                        info["status"] = client.status()
                        alive = True
                    except AutoError as err:
                        info["error"] = str(err)
                info["alive"] = alive
                print(json.dumps(info, indent=2, sort_keys=True))
                return 0 if alive else 1
            if ns.laya_cmd == "stop":
                client = LayaUDSClient(sock, timeout=1.0)
                res = client.shutdown()
                print(json.dumps({"stopped": True, "socket": str(sock), "response": res}, indent=2, sort_keys=True))
                return 0
            if ns.laya_cmd == "serve":
                from .laya_worker import serve_laya_uds
                serve_laya_uds(socket_path=sock, idle_timeout_seconds=float(ns.idle_timeout))
                return 0

        if ns.cmd == "test-run":
            cmd_args = list(ns.command)
            if cmd_args and cmd_args[0] == "--":
                cmd_args = cmd_args[1:]
            if not cmd_args:
                raise AutoError("TEST_COMMAND_REQUIRED")
            root = Path(ns.base) if ns.base is not None else home_root()
            cal = CalibrationLedger(resolve_cal_db_path(root))
            res = cal.run_broker_test_command(
                cmd_args,
                receipt_sha256=str(ns.receipt),
            )
            print(json.dumps(res, indent=2, sort_keys=True))
            return int(res["exit_code"])

        if ns.cmd == "ui":
            from src.adl.api.setup_server import SetupServer, _announce, _open_browser, build_controller
            from .approvals import ApprovalStore, resolve_approvals_db_path

            root = Path(ns.base) if ns.base is not None else home_root()
            if ns.approve:
                store = ApprovalStore(resolve_approvals_db_path(root))
                url = store.approval_launch_url(str(ns.approve))
                if ns.print_url_only:
                    print(json.dumps({"ok": True, "approval_id": str(ns.approve), "scoped": True}, indent=2))
                    return 0
                if not _announce(url, _open_browser(url)):
                    return 4
                return 0
            controller = build_controller(ns.workspace)
            with SetupServer(("127.0.0.1", 0), controller, state_base=ns.base) as server:
                url = server.console_launch_url(ns.route)
                if ns.print_url_only:
                    print(json.dumps({"ok": True, "route": ns.route, "port": server.server_port}, indent=2))
                    return 0
                if not _announce(url, _open_browser(url)):
                    return 4
                server.serve_forever(poll_interval=0.2)
            return 0

        if ns.cmd == "mcp":
            serve_v2(profile=ns.profile, base=ns.base)
            return 0

        if ns.cmd == "legacy":
            from ..cli import main as legacy_main
            return int(legacy_main(ns.args))

    except AutoError as err:
        print(json.dumps({"ok": False, "error": str(err)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
