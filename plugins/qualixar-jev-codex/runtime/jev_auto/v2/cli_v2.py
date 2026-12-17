"""Primary CLI entrypoint (`qdecide`) for Qualixar Decision Layer v2.0.

Pure Python standard library. Keeps catalog inspection, doctor diagnostics,
overlay validation, policy configuration, and offline self-tests in the CLI
rather than consuming the LLM's MCP tool schema budget (`LD-16`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from ..common import AutoError, home_root
from .claim_gate import min_zero_error_n
from .laya_worker import LayaUDSClient, default_socket_path
from .ledger import SpendLedger
from .mcp_v2 import (
    MCP_PROFILES,
    default_catalog_v2_path,
    load_v2_catalog_and_overlays,
    serve_v2,
)
from .receipt import CalibrationLedger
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
        if not child.is_dir() or child.is_symlink():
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
) -> dict[str, Any]:
    """Run non-destructive health, policy, overlay, Laya UDS, and legacy-grant diagnostics."""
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

    # 3. User overlay packs
    eff_overlay = (
        Path(overlay_dir)
        if overlay_dir is not None
        else Path((pol or default_user_policy())["overlay_packs_dir"])
    )
    overlay_status: dict[str, Any]
    try:
        combined = load_v2_catalog_and_overlays(catalog_path=cpath, overlay_dir=eff_overlay)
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
        }
    except AutoError as err:
        overlay_status = {"ok": False, "error": str(err)}

    # 4. Shared warm Laya UDS socket (read-only: never creates socket dir during doctor)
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

    # 5. Legacy grants inspection (read-only)
    legacy_grants = _scan_legacy_grants(state_root)

    return {
        "ok": catalog_ok and overlay_status.get("ok", False),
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

    # Verify exact Clopper-Pearson zero-error sample sizes match the mathematical spec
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

    # Verify Stage 0 SkillSight pure-stdlib smoke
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


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="qdecide",
        description="Qualixar Decision Layer v2.0 CLI (primary CLI; `jev` alias preserved).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    doc = sub.add_parser("doctor", help="Inspect catalog, user policy, overlays, Laya UDS, and legacy grants.")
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
            spend = SpendLedger(root / "v2_spend_ledger.sqlite3")
            cal = CalibrationLedger(root / "v2_calibration_ledger.sqlite3")
            pol = load_user_policy(root)
            out = {
                "user_policy_enabled": bool(pol and pol.get("enabled")),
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
