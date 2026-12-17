"""Loopback Decision Console UI routes (`/v2/*`) for Qualixar Decision Layer v2.0.

Extends the existing loopback `SetupServer` security boundary (127.0.0.1 only,
one-time launch token, HttpOnly SameSite=Strict session cookie, Host/Origin/
Sec-Fetch-Site validation, CSRF tokens, bounded form bodies, strict CSP).

Human-only control plane:
- /v2/policy       : user-global scope, classification, separate text & media egress, cap, paths
- /v2/keys         : Gemini Decision 2 Keychain storage (never echoes keys)
- /v2/approvals    : pending approvals queue (Allow once / Always / Deny / MUST_ASK / SHORTLIST)
- /v2/calibration  : Calibration Studio (per-receipt & bulk human_ui labels, SVG reliability, Promote/Suspend)
- /v2/ledger       : spend breakdown, reservation honesty ratio, latches & confirmed Clear Latch
- /v2/overlays     : list, validate, envelope status, permissions fix (0600/0700)
- /v2/legacy       : retire detected legacy v1 grants to `retired/` backup (never touches ~/.superlocalmemory/)
- /v2/receipts     : Receipt Explorer & SHA-256 chain integrity check
"""

from __future__ import annotations

import html
import json
import os
import shutil
import stat
import time
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qs

from jev_auto.common import AutoError, decode, home_root, private_dir
from jev_auto.v2.approvals import ALLOWED_DECISIONS_BY_KIND, DECISION_KINDS, ApprovalStore, resolve_approvals_db_path
from jev_auto.v2.gd2 import GD2_MODEL, inspect_gd2_key_source
from jev_auto.v2.ledger import SpendLedger, resolve_spend_db_path
from jev_auto.v2.mcp_v2 import default_catalog_v2_path, load_v2_catalog_and_overlays
from jev_auto.v2.receipt import CalibrationLedger, resolve_cal_db_path
from jev_auto.v2.schema import compile_frozen_pack
from jev_auto.v2.user_policy import (
    DATA_CLASSIFICATIONS,
    DEFAULT_MONTHLY_CAP_USD,
    MEDIA_EGRESS_MODES,
    V2_SUPPORTED_PROVIDERS,
    default_user_policy,
    load_user_policy,
    save_user_policy,
)

V2_CONSOLE_ROUTES = (
    "/v2",
    "/v2/policy",
    "/v2/keys",
    "/v2/approvals",
    "/v2/calibration",
    "/v2/ledger",
    "/v2/overlays",
    "/v2/laya",
    "/v2/legacy",
    "/v2/receipts",
)

_MAX_V2_BODY = 65_536
_V2_NAV = (
    ("/v2/policy", "Policy"),
    ("/v2/keys", "Keys"),
    ("/v2/approvals", "Approvals"),
    ("/v2/calibration", "Calibration"),
    ("/v2/ledger", "Ledger"),
    ("/v2/overlays", "Overlays"),
    ("/v2/laya", "Laya"),
    ("/v2/legacy", "Legacy"),
    ("/v2/receipts", "Receipts"),
    ("/setup", "v1 Setup"),
)


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _console_page(title: str, active_path: str, body: str, *, notice: str = "", show_nav: bool = True) -> bytes:
    nav_html = ""
    if show_nav:
        nav_links = "".join(
            f"<a href='{_esc(href)}' class='{'active' if active_path.startswith(href) else ''}'>{_esc(label)}</a>"
            for href, label in _V2_NAV
        )
        nav_html = f"<nav aria-label='Decision Console'>{nav_links}</nav>"
    banner = f"<div class='notice' role='status'>{_esc(notice)}</div>" if notice else ""
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{_esc(title)} · Qualixar Decision Console</title>"
        "<style>"
        "body{background:#0e1220;color:#eef2ff;font:15px/1.55 system-ui;margin:0;padding:1.5rem}"
        "main{max-width:960px;margin:auto;background:#161d2f;border:1px solid #2e3b59;border-radius:16px;padding:1.75rem}"
        "nav{display:flex;flex-wrap:wrap;gap:.5rem;margin-bottom:1.25rem;padding-bottom:.75rem;border-bottom:1px solid #2e3b59}"
        "nav a{color:#c9d6f0;text-decoration:none;padding:.35rem .7rem;border-radius:8px;background:#1f2940;font-weight:600}"
        "nav a.active{background:#f59e0b;color:#111827}"
        "h1{margin:.2rem 0 1rem;font-size:1.55rem}h2{margin:1.25rem 0 .5rem;font-size:1.15rem}"
        "label{display:block;margin:.6rem 0}.hint{color:#9eb0d1;font-size:.9rem}"
        ".card{background:#1c253b;border:1px solid #2e3b59;border-radius:12px;padding:1rem;margin:.85rem 0}"
        ".notice{background:#233554;border-left:4px solid #f59e0b;padding:.75rem 1rem;border-radius:8px;margin-bottom:1rem}"
        "table{width:100%;border-collapse:collapse;margin:.5rem 0;font-size:.92rem}"
        "th,td{text-align:left;padding:.5rem;border-bottom:1px solid #2a3652;vertical-align:top}"
        "input,select,textarea,button{font:inherit;padding:.45rem .65rem;border-radius:8px;border:1px solid #3a4a6e;background:#101726;color:#eef2ff}"
        "textarea{width:100%;box-sizing:border-box}"
        "button{background:#f59e0b;color:#111827;border:0;font-weight:700;cursor:pointer;margin-right:.4rem}"
        "button.danger{background:#ef4444;color:#fff}button.secondary{background:#334155;color:#eef2ff}"
        "button:disabled{opacity:.45;cursor:not-allowed}"
        ".badge{display:inline-block;padding:.15rem .5rem;border-radius:6px;font-size:.8rem;font-weight:700;background:#334155}"
        ".badge.ok{background:#16a34a;color:#fff}.badge.warn{background:#d97706;color:#fff}.badge.bad{background:#dc2626;color:#fff}"
        "code{overflow-wrap:anywhere;background:#0e1424;padding:.1rem .3rem;border-radius:4px}"
        "</style></head><body><main>"
        f"{nav_html}"
        f"<h1>{_esc(title)}</h1>{banner}{body}</main></body></html>"
    ).encode("utf-8")


def _scan_legacy_v1_grants(base: Path) -> list[dict[str, Any]]:
    """Read-only scan of legacy v1 workspace grants under `base` (never touches ~/.superlocalmemory/)."""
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
            mode = str(doc.get("mode", doc.get("decision_mode", doc.get("data_level", ""))))
            found.append({
                "workspace_hash": child.name,
                "file": fname,
                "provider": provider or "unknown",
                "mode": mode or "unknown",
                "enabled": bool(doc.get("enabled", True)),
            })
    return found


def retire_legacy_grant(base: Path, workspace_hash: str, filename: str) -> Path:
    """Move one legacy grant into `<base>/retired/<workspace_hash>/<filename>` (backup preserved).

    Refuses path traversal and symlinks, and never touches any directory outside `base`.
    """
    if (
        not workspace_hash
        or "/" in workspace_hash
        or "\\" in workspace_hash
        or ".." in workspace_hash
        or workspace_hash == "retired"
        or filename not in ("policy.json", "grant.json")
    ):
        raise AutoError("LEGACY_GRANT_INVALID")
    root = Path(base).expanduser().resolve()
    src = root / workspace_hash / filename
    if src.is_symlink() or not src.is_file():
        raise AutoError("LEGACY_GRANT_NOT_FOUND")
    if src.resolve().parent.parent != root:
        raise AutoError("LEGACY_GRANT_INVALID")
    dest_dir = private_dir(root / "retired" / workspace_hash)
    dest = dest_dir / f"{filename}.{int(time.time())}.bak"
    shutil.move(str(src), str(dest))
    if os.name != "nt":
        dest.chmod(0o600)
    return dest


def _reliability_svg(bins: list[tuple[float, float, int]]) -> str:
    """Render a minimal inline SVG reliability diagram (zero external assets, CSP-safe)."""
    w, h, pad = 340, 200, 30
    inner_w, inner_h = w - 2 * pad, h - 2 * pad
    parts = [
        f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' role='img' aria-label='Reliability diagram' "
        "style='background:#0e1424;border-radius:8px;border:1px solid #2a3652'>",
        f"<line x1='{pad}' y1='{h - pad}' x2='{w - pad}' y2='{pad}' stroke='#64748b' stroke-dasharray='4 4'/>",
        f"<line x1='{pad}' y1='{h - pad}' x2='{w - pad}' y2='{h - pad}' stroke='#94a3b8'/>",
        f"<line x1='{pad}' y1='{pad}' x2='{pad}' y2='{h - pad}' stroke='#94a3b8'/>",
    ]
    for pred, emp, count in bins:
        cx = pad + max(0.0, min(1.0, pred)) * inner_w
        cy = (h - pad) - max(0.0, min(1.0, emp)) * inner_h
        r = min(10, max(3, 2 + count // 3))
        parts.append(f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='{r}' fill='#f59e0b'/>")
    parts.append("</svg>")
    return "".join(parts)


class DecisionConsole:
    """Controller for all `/v2/*` routes mounted on the loopback `SetupServer`."""

    def __init__(
        self,
        *,
        state_base: Path | None = None,
        credential_store: Any | None = None,
        approval_credential_store: Any | None = None,
        catalog_path: Path | None = None,
    ) -> None:
        self.base = Path(state_base).expanduser().absolute() if state_base is not None else home_root()
        self.credential_store = credential_store
        self.approval_credential_store = approval_credential_store
        self.catalog_path = catalog_path

    def _spend_ledger(self, pol: Mapping[str, Any] | None = None) -> SpendLedger:
        policy = pol if pol is not None else (load_user_policy(self.base) or default_user_policy())
        return SpendLedger.from_policy(self.base, policy)

    def _cal_ledger(self) -> CalibrationLedger:
        return CalibrationLedger(resolve_cal_db_path(self.base))

    def _approval_store(self) -> ApprovalStore:
        return ApprovalStore(resolve_approvals_db_path(self.base), credential_store=self.approval_credential_store)

    def allowed_decisions_for_approval(self, approval_id: str) -> frozenset[str]:
        row = self._approval_store().get_approval(approval_id)
        if row is None:
            return frozenset()
        return ALLOWED_DECISIONS_BY_KIND.get(str(row.get("kind", "")), DECISION_KINDS)

    def parse_form(self, raw_bytes: bytes) -> dict[str, list[str]]:
        if len(raw_bytes) > _MAX_V2_BODY:
            raise AutoError("CONSOLE_BODY_TOO_LARGE")
        try:
            text = raw_bytes.decode("utf-8")
            return parse_qs(text, keep_blank_values=True, strict_parsing=True, max_num_fields=128)
        except (UnicodeDecodeError, ValueError):
            raise AutoError("CONSOLE_FORM_INVALID") from None

    @staticmethod
    def _first(form: Mapping[str, list[str]], key: str, default: str = "") -> str:
        vals = form.get(key)
        return vals[0] if vals else default

    def verify_approval_launch_token(self, approval_id: str, token: str) -> bool:
        """Verify and consume a single-use per-approval launch token from `/v2/approvals/<id>?t=...`."""
        return self._approval_store().verify_and_consume_launch_token(approval_id, token)

    def handle_get(
        self,
        path: str,
        csrf: str,
        *,
        notice: str = "",
        readonly: bool = False,
        single_scope_id: str | None = None,
    ) -> tuple[int, bytes]:
        clean_path = path.split("?", 1)[0].rstrip("/") or "/v2"
        if clean_path == "/v2":
            return 200, self._render_overview(csrf, notice=notice)
        if clean_path == "/v2/policy":
            return 200, self._render_policy(csrf, notice=notice)
        if clean_path == "/v2/keys":
            return 200, self._render_keys(csrf, notice=notice)
        if clean_path == "/v2/approvals":
            return 200, self._render_approvals(
                csrf, focus_id=single_scope_id, notice=notice, readonly=readonly, single_scope_id=single_scope_id
            )
        if clean_path.startswith("/v2/approvals/"):
            aid = clean_path[len("/v2/approvals/"):]
            return 200, self._render_approvals(
                csrf, focus_id=aid, notice=notice, readonly=readonly, single_scope_id=single_scope_id
            )
        if clean_path == "/v2/calibration":
            return 200, self._render_calibration(csrf, notice=notice)
        if clean_path == "/v2/ledger":
            return 200, self._render_ledger(csrf, notice=notice)
        if clean_path == "/v2/overlays":
            return 200, self._render_overlays(csrf, notice=notice)
        if clean_path == "/v2/laya":
            return 200, self._render_laya(csrf, notice=notice)
        if clean_path == "/v2/legacy":
            return 200, self._render_legacy(csrf, notice=notice)
        if clean_path == "/v2/receipts":
            return 200, self._render_receipts(csrf, notice=notice)
        return 404, _console_page("Not Found", "/v2", "<p>Unknown Decision Console route.</p>")

    def handle_post(
        self,
        path: str,
        form: Mapping[str, list[str]],
        csrf: str,
        *,
        single_scope_id: str | None = None,
    ) -> tuple[int, bytes]:
        clean_path = path.split("?", 1)[0].rstrip("/")
        try:
            if clean_path == "/v2/policy":
                return self._post_policy(form, csrf)
            if clean_path == "/v2/keys":
                return self._post_keys(form, csrf)
            if clean_path == "/v2/approvals" or clean_path.startswith("/v2/approvals/"):
                return self._post_approvals(clean_path, form, csrf, single_scope_id=single_scope_id)
            if clean_path == "/v2/calibration":
                return self._post_calibration(form, csrf)
            if clean_path == "/v2/ledger":
                return self._post_ledger(form, csrf)
            if clean_path == "/v2/overlays":
                return self._post_overlays(form, csrf)
            if clean_path == "/v2/laya":
                return self._post_laya(form, csrf)
            if clean_path == "/v2/legacy":
                return self._post_legacy(form, csrf)
            return 404, _console_page("Not Found", "/v2", "<p>Unknown Decision Console action.</p>")
        except AutoError as err:
            return 400, _console_page("Action refused", clean_path, f"<p role='alert'><code>{_esc(err)}</code></p>")

    # ------------------------------------------------------------------
    # Overview
    # ------------------------------------------------------------------
    def _render_overview(self, csrf: str, *, notice: str = "") -> bytes:
        _ = csrf
        pol = load_user_policy(self.base) or default_user_policy()
        spend = self._spend_ledger(pol).summary()
        pending = self._approval_store().list_pending()
        chain = self._cal_ledger().verify_chain()
        key_src = inspect_gd2_key_source(credential_store=self.credential_store)
        spent_usd = float(spend.get("spent_nano_usd", 0)) / 1e9
        cap_usd = float(spend.get("monthly_cap_nano_usd", int(DEFAULT_MONTHLY_CAP_USD * 1e9))) / 1e9
        body = (
            "<div class='card'><h2>System Summary</h2>"
            f"<p>User-global policy: <strong>{'Enabled' if pol.get('enabled') else 'Disabled'}</strong> · "
            f"Classification: <code>{_esc(pol.get('default_data_classification'))}</code> · "
            f"Media egress: <code>{_esc(pol.get('media_egress'))}</code></p>"
            f"<p>GD2 API key source: <code>{_esc(key_src)}</code> · "
            f"Pending approvals: <strong>{len(pending)}</strong> · "
            f"Month spend: <strong>${spent_usd:.4f} / ${cap_usd:.2f}</strong></p>"
            f"<p>Receipt chain: <strong>{'VALID' if chain['valid'] else 'BROKEN'}</strong> ({chain['count']} receipts)</p>"
            "</div>"
        )
        return _console_page("Qualixar Decision Console", "/v2", body, notice=notice)

    # ------------------------------------------------------------------
    # /v2/policy
    # ------------------------------------------------------------------
    def _render_policy(self, csrf: str, *, notice: str = "") -> bytes:
        pol = load_user_policy(self.base) or default_user_policy()
        spend = self._spend_ledger(pol).summary()
        enabled_providers = set(pol.get("cloud_providers_enabled") or ())
        cls_opts = "".join(
            f"<option value='{_esc(c)}'{' selected' if pol.get('default_data_classification') == c else ''}>{_esc(c)}</option>"
            for c in DATA_CLASSIFICATIONS
        )
        media_radios = "".join(
            f"<label><input type='radio' name='media_egress' value='{_esc(m)}'"
            f"{' checked' if pol.get('media_egress') == m else ''}> {_esc(m)}</label>"
            for m in MEDIA_EGRESS_MODES
        )
        provider_boxes = "".join(
            f"<label><input type='checkbox' name='providers' value='{_esc(p)}'"
            f"{' checked' if p in enabled_providers else ''}> {_esc(p)}</label>"
            for p in V2_SUPPORTED_PROVIDERS
        )
        deny_paths_text = "\n".join(pol.get("deny_paths") or ())
        allow_paths_text = "\n".join(pol.get("allow_paths") or ())
        spent_usd = float(spend.get("spent_nano_usd", 0)) / 1e9
        cap_usd = float(spend.get("monthly_cap_nano_usd", int(DEFAULT_MONTHLY_CAP_USD * 1e9))) / 1e9
        body = (
            f"<div class='card'><p>Month-to-date spend: <strong>${spent_usd:.4f}</strong> of "
            f"<strong>${cap_usd:.2f}</strong> cap.</p></div>"
            "<form method='post' action='/v2/policy' autocomplete='off'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<div class='card'><h2>Global Scope &amp; Classification</h2>"
            f"<label><input type='checkbox' name='enabled' value='yes'{' checked' if pol.get('enabled') else ''}> "
            "Enable user-global Decision Layer policy (applies to folders without an explicit workspace grant)</label>"
            f"<label>Default data classification <select name='default_data_classification'>{cls_opts}</select></label>"
            "</div>"
            "<div class='card'><h2>Text Cloud Providers</h2>"
            f"{provider_boxes}</div>"
            "<div class='card'><h2>Media Egress Policy (Images / Video / Audio / PDF)</h2>"
            f"{media_radios}"
            f"<label><input type='checkbox' name='allow_files_api_upload' value='yes'{' checked' if pol.get('allow_files_api_upload') else ''}> "
            "Allow Gemini Files API upload for large media (&gt;100 MB video/audio or &gt;50 MB PDF, strictly after envelope and budget checks)</label>"
            f"<label><input type='checkbox' name='allow_remote_media_uris' value='yes'{' checked' if pol.get('allow_remote_media_uris') else ''}> "
            "Allow external signed HTTPS / YouTube media URIs (explicit bounds &amp; provider slicing enforced)</label>"
            "</div>"
            "<div class='card'><h2>Spend Budget &amp; Path Boundaries</h2>"
            f"<label>Monthly cap (USD) <input name='monthly_cap_usd' type='number' step='0.5' min='0' max='1000' value='{_esc(pol.get('monthly_cap_usd', DEFAULT_MONTHLY_CAP_USD))}'></label>"
            f"<label>Soft-cap alert ratio <input name='soft_cap_ratio' type='number' step='0.05' min='0.1' max='1.0' value='{_esc(pol.get('soft_cap_ratio', 0.8))}'></label>"
            f"<label>Overlay packs directory <input name='overlay_packs_dir' type='text' style='width:100%' value='{_esc(pol.get('overlay_packs_dir', ''))}'></label>"
            f"<label>Deny paths (one per line) <textarea name='deny_paths' rows='3'>{_esc(deny_paths_text)}</textarea></label>"
            f"<label>Allow paths (optional allowlist, one per line) <textarea name='allow_paths' rows='3'>{_esc(allow_paths_text)}</textarea></label>"
            "</div>"
            "<button type='submit'>Save v2 Policy</button></form>"
        )
        return _console_page("User-Global Policy", "/v2/policy", body, notice=notice)

    def _post_policy(self, form: Mapping[str, list[str]], csrf: str) -> tuple[int, bytes]:
        cur = load_user_policy(self.base) or default_user_policy()
        cur["enabled"] = self._first(form, "enabled") == "yes"
        cls_val = self._first(form, "default_data_classification", cur["default_data_classification"])
        cur["default_data_classification"] = cls_val
        cur["media_egress"] = self._first(form, "media_egress", cur["media_egress"])
        cur["allow_files_api_upload"] = self._first(form, "allow_files_api_upload") == "yes"
        cur["allow_remote_media_uris"] = self._first(form, "allow_remote_media_uris") == "yes"
        providers = [p for p in form.get("providers", []) if p in V2_SUPPORTED_PROVIDERS]
        cur["cloud_providers_enabled"] = list(dict.fromkeys(providers))
        try:
            cur["monthly_cap_usd"] = float(self._first(form, "monthly_cap_usd", str(cur["monthly_cap_usd"])))
            cur["soft_cap_ratio"] = float(self._first(form, "soft_cap_ratio", str(cur["soft_cap_ratio"])))
        except ValueError:
            raise AutoError("USER_POLICY_INVALID") from None
        overlay_dir = self._first(form, "overlay_packs_dir", cur["overlay_packs_dir"]).strip()
        if overlay_dir:
            cur["overlay_packs_dir"] = overlay_dir
        cur["deny_paths"] = [
            line.strip() for line in self._first(form, "deny_paths", "").splitlines() if line.strip()
        ]
        cur["allow_paths"] = [
            line.strip() for line in self._first(form, "allow_paths", "").splitlines() if line.strip()
        ]
        save_user_policy(cur, self.base)
        return 200, self._render_policy(csrf, notice="User policy saved (mode 0600).")

    # ------------------------------------------------------------------
    # /v2/keys
    # ------------------------------------------------------------------
    def _render_keys(self, csrf: str, *, notice: str = "") -> bytes:
        source = inspect_gd2_key_source(credential_store=self.credential_store)
        body = (
            "<div class='card'><h2>Gemini Decision 2 Credential</h2>"
            f"<p>Current key source: <span class='badge {'ok' if source != 'missing' else 'warn'}'>{_esc(source)}</span></p>"
            "<p class='hint'>Keys are stored directly in your OS credential store "
            "(macOS Keychain service <code>ai.qualixar.adl.gemini-decision-2</code>). "
            "Keys are never echoed back to the browser, disk logs, or MCP tools.</p>"
            "<form method='post' action='/v2/keys' autocomplete='off'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<input type='hidden' name='op' value='save'>"
            "<label>Gemini API Key <input name='api_key' type='password' autocomplete='new-password' required></label>"
            "<button type='submit'>Store in Keychain</button></form>"
            "<form method='post' action='/v2/keys' style='margin-top:.75rem'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<input type='hidden' name='op' value='delete'>"
            "<button type='submit' class='danger'>Remove from Keychain</button></form>"
            "</div>"
            "<div class='card'><h2>Paid Tier 1 Cost Preview</h2>"
            "<p>Gemini Decision 2 billing: <strong>$0.10 per 1,000,000 input tokens</strong> (~$0.0001 per typical 1,000-token decision).</p>"
            "</div>"
        )
        return _console_page("Provider Keys", "/v2/keys", body, notice=notice)

    def _post_keys(self, form: Mapping[str, list[str]], csrf: str) -> tuple[int, bytes]:
        op = self._first(form, "op", "save")
        store = self.credential_store
        if store is None:
            from .credential_store import credential_store_for_platform
            store = credential_store_for_platform(interactive=True)
        if op == "delete":
            try:
                store.delete(GD2_MODEL)
            except Exception:
                raise AutoError("KEYCHAIN_DELETE_FAILED") from None
            return 200, self._render_keys(csrf, notice="Removed gemini-decision-2 key from Keychain.")
        key = self._first(form, "api_key", "").strip()
        if not key or len(key) < 8:
            raise AutoError("CREDENTIAL_INVALID")
        try:
            store.put(GD2_MODEL, key)
        except Exception:
            raise AutoError("KEYCHAIN_WRITE_FAILED") from None
        return 200, self._render_keys(csrf, notice="Stored gemini-decision-2 key in OS Keychain (masked).")

    # ------------------------------------------------------------------
    # /v2/approvals
    # ------------------------------------------------------------------
    def _render_approvals(
        self,
        csrf: str,
        *,
        focus_id: str | None = None,
        notice: str = "",
        readonly: bool = False,
        single_scope_id: str | None = None,
    ) -> bytes:
        store = self._approval_store()
        if single_scope_id:
            focused = store.get_approval(single_scope_id)
            rows = [focused] if focused is not None else []
        else:
            rows = store.list_pending(include_decided=False)
            if focus_id:
                focused = store.get_approval(focus_id)
                if focused is not None and all(r["approval_id"] != focus_id for r in rows):
                    rows = [focused] + rows
        show_nav = not readonly and not single_scope_id
        if not rows:
            return _console_page(
                "Pending Approvals", "/v2/approvals", "<p>No pending human approvals.</p>", notice=notice, show_nav=show_nav
            )

        cards: list[str] = []
        for row in rows:
            aid = row["approval_id"]
            kind = row["kind"]
            summary = row.get("summary") or {}
            status = row["status"]
            est_nano = summary.get("estimated_cost_nano_usd")
            cost_str = f" · <strong>Est. cost:</strong> ${float(est_nano)/1e9:.6f}" if isinstance(est_nano, (int, float)) else ""
            meta = (
                f"<p><strong>ID:</strong> <code>{_esc(aid)}</code> · "
                f"<strong>Kind:</strong> <code>{_esc(kind)}</code> · "
                f"<strong>Status:</strong> <span class='badge'>{_esc(status)}</span></p>"
                f"<p><strong>Recipe:</strong> <code>{_esc(row.get('recipe_id') or summary.get('selected_id') or '')}</code> · "
                f"<strong>Provider:</strong> <code>{_esc(row.get('provider') or 'local')}</code>{cost_str} · "
                f"<strong>Reason:</strong> {_esc(summary.get('reason', ''))}</p>"
            )
            if status != "pending":
                cards.append(f"<div class='card'>{meta}<p class='hint'>Already decided ({_esc(row.get('decision_kind'))}).</p></div>")
                continue
            if readonly:
                cards.append(
                    f"<div class='card' data-role='read-only-preview'>{meta}"
                    "<p class='hint'><strong>Read-only approval preview.</strong> "
                    "Agent-provided links cannot grant approval or establish a console session. "
                    f"To confirm as a human, run <code>qdecide ui --approve {_esc(aid)}</code> in your terminal "
                    "or open your signed-in Decision Console tab (<code>qdecide ui</code>).</p></div>"
                )
                continue

            if kind == "must_ask":
                missing = list(summary.get("missing_args") or ())
                fields = "".join(
                    f"<label>Argument <code>{_esc(arg)}</code> <input name='arg_{_esc(arg)}' type='text' required></label>"
                    for arg in missing
                )
                form_html = (
                    f"<form method='post' action='/v2/approvals/{_esc(aid)}' autocomplete='off'>"
                    f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
                    f"<input type='hidden' name='approval_id' value='{_esc(aid)}'>"
                    f"<input type='hidden' name='decision_kind' value='must_ask_args'>"
                    f"{fields}<button type='submit'>Submit Arguments</button></form>"
                    f"<form method='post' action='/v2/approvals/{_esc(aid)}' style='margin-top:.4rem'>"
                    f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
                    f"<input type='hidden' name='approval_id' value='{_esc(aid)}'>"
                    "<input type='hidden' name='decision_kind' value='deny'>"
                    "<button type='submit' class='danger'>Deny</button></form>"
                )
            elif kind == "shortlist":
                cands = list(summary.get("candidates") or ())
                radios = "".join(
                    f"<label><input type='radio' name='selected_id' value='{_esc(c.get('id') if isinstance(c, Mapping) else c)}' required> "
                    f"<code>{_esc(c.get('id') if isinstance(c, Mapping) else c)}</code>"
                    f"{' (score ' + _esc(c.get('score')) + ')' if isinstance(c, Mapping) and 'score' in c else ''}</label>"
                    for c in cands
                )
                form_html = (
                    f"<form method='post' action='/v2/approvals/{_esc(aid)}' autocomplete='off'>"
                    f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
                    f"<input type='hidden' name='approval_id' value='{_esc(aid)}'>"
                    "<input type='hidden' name='decision_kind' value='shortlist_pick'>"
                    f"{radios}<button type='submit'>Select Option</button></form>"
                    f"<form method='post' action='/v2/approvals/{_esc(aid)}' style='margin-top:.4rem'>"
                    f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
                    f"<input type='hidden' name='approval_id' value='{_esc(aid)}'>"
                    "<input type='hidden' name='decision_kind' value='deny'>"
                    "<button type='submit' class='danger'>Deny</button></form>"
                )
            else:
                form_html = (
                    f"<form method='post' action='/v2/approvals/{_esc(aid)}' autocomplete='off'>"
                    f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
                    f"<input type='hidden' name='approval_id' value='{_esc(aid)}'>"
                    "<button type='submit' name='decision_kind' value='allow_once'>Allow once</button>"
                    "<button type='submit' name='decision_kind' value='always_folder_provider' class='secondary'>Always for this folder + provider</button>"
                    "<button type='submit' name='decision_kind' value='deny' class='danger'>Deny</button>"
                    "</form>"
                )
            cards.append(f"<div class='card'>{meta}{form_html}</div>")
        return _console_page("Pending Approvals", "/v2/approvals", "".join(cards), notice=notice, show_nav=show_nav)

    def _post_approvals(
        self,
        clean_path: str,
        form: Mapping[str, list[str]],
        csrf: str,
        *,
        single_scope_id: str | None = None,
    ) -> tuple[int, bytes]:
        aid = self._first(form, "approval_id").strip()
        if not aid and clean_path.startswith("/v2/approvals/"):
            aid = clean_path[len("/v2/approvals/"):].strip()
        if single_scope_id and aid != single_scope_id:
            raise AutoError("APPROVAL_SESSION_ID_MISMATCH")
        decision_kind = self._first(form, "decision_kind").strip()
        payload: dict[str, Any] = {}
        if decision_kind == "must_ask_args":
            supplied = {
                k[len("arg_"):]: vals[0]
                for k, vals in form.items()
                if k.startswith("arg_") and vals
            }
            payload = {"args": supplied}
        elif decision_kind == "shortlist_pick":
            payload = {"selected_id": self._first(form, "selected_id").strip()}
        res = self._approval_store().grant_approval(aid, decision_kind, payload=payload)
        return 200, self._render_approvals(
            csrf,
            focus_id=aid,
            notice=f"Recorded human decision '{res['decision_kind']}' for approval {aid}.",
            single_scope_id=single_scope_id,
        )

    # ------------------------------------------------------------------
    # /v2/calibration (Calibration Studio)
    # ------------------------------------------------------------------
    def _render_calibration(self, csrf: str, *, notice: str = "") -> bytes:
        cal = self._cal_ledger()
        cells = cal.list_cells() if hasattr(cal, "list_cells") else []
        try:
            from jev_auto.v2.calibration import certify_cell, pooled_isotonic_with_shift
        except Exception:
            certify_cell = None
            pooled_isotonic_with_shift = None

        cell_rows: list[str] = []
        bins: list[tuple[float, float, int]] = []
        pooled_preview_html = ""
        pooled_obs: dict[str, list[tuple[float, float]]] = {}
        for cell in cells:
            cid = cell["cell_id"]
            if certify_cell is not None:
                ev = certify_cell(cal, cid, promote=False)
                n_tot = ev["n_total"]
                k_tot = ev["k_total"]
                lcb = ev["cert_lcb"]
                eligible = ev["eligible"]
                s_rate = ev["sentinel_failure_rate"]
                bins.extend(ev.get("reliability_bins") or ())
                recs = cal.get_cell_outcomes_with_receipts(cid)
                if recs:
                    pooled_obs[cell["recipe_id"]] = [
                        (float(r["governing_prob"]), 1.0 if r["correct"] else 0.0)
                        for r in recs
                        if isinstance(r.get("governing_prob"), (int, float))
                    ]
            else:
                ev = cal.evaluate_certification(cid, promote=False)
                n_tot, k_tot, lcb, eligible, s_rate = ev["n"], ev["k"], ev["clopper_pearson_lcb"], ev["eligible"], 0.0
            status = cell["status"]
            promote_disabled = "" if eligible else " disabled"
            cell_rows.append(
                "<tr>"
                f"<td><code>{_esc(cell['recipe_id'])}</code><br><span class='hint'>{_esc(cid[:12])}</span></td>"
                f"<td>{n_tot} ({k_tot} ok)</td>"
                f"<td>{lcb:.4f}</td>"
                f"<td>{s_rate:.3f}</td>"
                f"<td><span class='badge'>{_esc(status)}</span></td>"
                "<td>"
                "<form method='post' action='/v2/calibration' style='display:inline'>"
                f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
                f"<input type='hidden' name='cell_id' value='{_esc(cid)}'>"
                "<button type='submit' name='op' value='shadow' class='secondary'>Shadow</button>"
                f"<button type='submit' name='op' value='promote'{promote_disabled}>Promote</button>"
                "<button type='submit' name='op' value='suspend' class='danger'>Suspend</button>"
                "</form></td></tr>"
            )
        if pooled_isotonic_with_shift is not None and pooled_obs:
            try:
                fit = pooled_isotonic_with_shift(pooled_obs)
                pooled_preview_html = (
                    f"<p class='hint'>Pooled isotonic preview: {fit['m_questions']} group(s), "
                    f"{len(fit['knots'])} monotone knots, lambda_shift={fit['lambda_shift']:.4f}.</p>"
                )
            except Exception:
                pooled_preview_html = ""

        recent = cal.list_recent_receipts(limit=25) if hasattr(cal, "list_recent_receipts") else []
        label_rows = "".join(
            "<tr>"
            f"<td><code>{_esc(r['receipt_sha256'][:12])}</code></td>"
            f"<td>{_esc(r['recipe_id'])}</td>"
            f"<td>{_esc(r.get('action'))}</td>"
            "<td>"
            "<form method='post' action='/v2/calibration' style='display:inline'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<input type='hidden' name='op' value='label'>"
            f"<input type='hidden' name='receipt_sha256' value='{_esc(r['receipt_sha256'])}'>"
            "<input name='observed_outcome' type='text' value='verified' size='12'>"
            "<button type='submit' name='correct' value='true'>Correct</button>"
            "<button type='submit' name='correct' value='false' class='danger'>Incorrect</button>"
            "</form></td></tr>"
            for r in recent
        )

        canary_rows = "".join(
            "<tr>"
            f"<td><code>{_esc(ch['cell_id'][:12])}</code></td>"
            f"<td>{_esc(ch['tier'])}</td>"
            f"<td>{ch['linf']:.4f}</td>"
            f"<td>{ch['t_stat']:.3f}</td>"
            f"<td>{'DRIFT' if ch['drifted'] else 'OK'}</td>"
            "</tr>"
            for ch in (cal.list_canary_history(limit=15) if hasattr(cal, "list_canary_history") else [])
        )
        body = (
            "<div class='card'><h2>Calibration Cells</h2>"
            "<table><thead><tr><th>Cell</th><th>Samples</th><th>Cert CP-LCB</th><th>Sentinel Fail</th><th>Status</th><th>Actions</th></tr></thead>"
            f"<tbody>{''.join(cell_rows) or '<tr><td colspan=6>No cells recorded yet.</td></tr>'}</tbody></table></div>"
            "<div class='card'><h2>Reliability Diagram &amp; Pooled Isotonic Preview</h2>"
            f"{_reliability_svg(bins)}{pooled_preview_html}</div>"
            "<div class='card'><h2>Weekly Drift Canary History &amp; LaunchAgent</h2>"
            "<table><thead><tr><th>Cell</th><th>Tier</th><th>L_inf</th><th>t-stat</th><th>Result</th></tr></thead>"
            f"<tbody>{canary_rows or '<tr><td colspan=5>No canary runs recorded yet.</td></tr>'}</tbody></table>"
            "<form method='post' action='/v2/calibration' style='margin-top:.75rem'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<input type='hidden' name='op' value='install_canary_agent'>"
            "<button type='submit' class='secondary'>Install Weekly Canary LaunchAgent</button></form></div>"
            "<div class='card'><h2>Human Outcome Labeling (Single &amp; Bulk — server-side HMAC attestation)</h2>"
            "<form method='post' action='/v2/calibration' style='margin-bottom:1rem'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<input type='hidden' name='op' value='bulk_label'>"
            "<label>Bulk label receipts (one per line: <code>receipt_sha256,true|false,outcome</code>)"
            "<textarea name='bulk_lines' rows='3'></textarea></label>"
            "<button type='submit' class='secondary'>Record Bulk Labels</button></form>"
            "<table><thead><tr><th>Receipt</th><th>Recipe</th><th>Action</th><th>Label</th></tr></thead>"
            f"<tbody>{label_rows or '<tr><td colspan=4>No receipts available to label.</td></tr>'}</tbody></table></div>"
        )
        return _console_page("Calibration Studio", "/v2/calibration", body, notice=notice)

    def _post_calibration(self, form: Mapping[str, list[str]], csrf: str) -> tuple[int, bytes]:
        op = self._first(form, "op")
        cal = self._cal_ledger()
        if op == "install_canary_agent":
            from jev_auto.v2.canary import install_launch_agent, render_weekly_canary_launchd_plist

            exe = Path(shutil.which("qdecide") or (Path.home() / ".local" / "bin" / "qdecide"))
            dst = install_launch_agent(
                render_weekly_canary_launchd_plist(exe),
                "ai.qualixar.decision-layer.canary",
                launch_agents_dir=self.base / "LaunchAgents" if self.base != home_root() else None,
            )
            return 200, self._render_calibration(csrf, notice=f"Installed weekly canary LaunchAgent at {dst}.")
        if op == "bulk_label":
            raw_lines = self._first(form, "bulk_lines", "").splitlines()
            count = 0
            for raw in raw_lines:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 2:
                    raise AutoError("BULK_LABEL_LINE_INVALID")
                rsha = parts[0]
                correct = parts[1].lower() in ("true", "1", "yes")
                outcome = parts[2] if len(parts) >= 3 and parts[2] else "human_bulk_verified"
                att = cal.mint_human_ui_attestation(rsha)
                cal.record_outcome(
                    receipt_sha256=rsha,
                    observed_outcome=outcome,
                    correct=correct,
                    label_source="human_ui",
                    attestation=att,
                )
                count += 1
            return 200, self._render_calibration(csrf, notice=f"Recorded {count} bulk human_ui label(s).")
        if op == "label":
            rsha = self._first(form, "receipt_sha256").strip()
            outcome = self._first(form, "observed_outcome", "human_verified").strip() or "human_verified"
            correct = self._first(form, "correct", "true").lower() == "true"
            att = cal.mint_human_ui_attestation(rsha)
            cal.record_outcome(
                receipt_sha256=rsha,
                observed_outcome=outcome,
                correct=correct,
                label_source="human_ui",
                attestation=att,
            )
            return 200, self._render_calibration(csrf, notice=f"Recorded human_ui outcome for {rsha[:12]}.")
        cid = self._first(form, "cell_id").strip()
        if op == "shadow":
            cal.set_cell_status(cid, "SHADOW")
            return 200, self._render_calibration(csrf, notice=f"Transitioned cell {cid[:12]} to SHADOW.")
        if op == "suspend":
            cal.set_cell_status(cid, "SUSPENDED", suspend_reason="HUMAN_UI_SUSPEND")
            return 200, self._render_calibration(csrf, notice=f"Suspended cell {cid[:12]}.")
        if op == "promote":
            from jev_auto.v2.calibration import certify_cell
            res = certify_cell(cal, cid, promote=True)
            if not res["promoted"]:
                raise AutoError("CALIBRATION_NOT_ELIGIBLE")
            return 200, self._render_calibration(
                csrf,
                notice=f"Promoted cell {cid[:12]} to CERTIFIED (LCB={res['cert_lcb']:.4f}, tau*={res.get('tau_star')}).",
            )
        raise AutoError("CALIBRATION_OP_INVALID")

    # ------------------------------------------------------------------
    # /v2/ledger
    # ------------------------------------------------------------------
    def _render_ledger(self, csrf: str, *, notice: str = "") -> bytes:
        ledger = self._spend_ledger()
        summary = ledger.summary()
        cat_rows = "".join(
            f"<tr><td>{_esc(cat)}</td><td>${nano / 1e9:.6f}</td></tr>"
            for cat, nano in sorted((summary.get("by_category_nano_usd") or {}).items())
        )
        latch_block = ""
        if summary.get("latched"):
            latch_block = (
                f"<div class='card'><h2>Active Spend Latch</h2>"
                f"<p role='alert'>Latched: <code>{_esc(summary.get('latch_reason'))}</code></p>"
                "<form method='post' action='/v2/ledger'>"
                f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
                "<input type='hidden' name='op' value='clear_latch'>"
                f"<input type='hidden' name='month' value='{_esc(summary['month'])}'>"
                "<label><input type='checkbox' name='confirm_clear' value='yes' required> Confirm clearing this latch for the current month</label>"
                "<button type='submit' class='danger'>Clear Latch</button></form></div>"
            )
        spent_usd = float(summary.get("spent_nano_usd", 0)) / 1e9
        cap_usd = float(summary.get("monthly_cap_nano_usd", int(DEFAULT_MONTHLY_CAP_USD * 1e9))) / 1e9
        honesty = summary.get("honesty_telemetry") or {}
        hist = honesty.get("ratio_histogram") or {}
        mod_rows = "".join(
            f"<tr><td>{_esc(mk)}</td><td>{mv['count']}</td><td>{mv['min_ratio']}</td>"
            f"<td>{mv['median_ratio']}</td><td>{mv['max_ratio']}</td></tr>"
            for mk, mv in sorted((honesty.get("by_modality_ratios") or {}).items())
        )
        alert_banner = (
            "<p role='alert'><strong>ALERT:</strong> One or more reservations settled below 1.05x headroom.</p>"
            if honesty.get("alert_below_1_05")
            else ""
        )
        honesty_html = (
            f"{alert_banner}"
            f"<p class='hint'>Reservation honesty (T_reserve / T_billed): "
            f"median={_esc(honesty.get('median_ratio'))}, min={_esc(honesty.get('min_ratio'))}, "
            f"max={_esc(honesty.get('max_ratio'))}, below 1.05x={int(honesty.get('below_1_05_count', 0))} · "
            f"Histogram: &lt;1.05={int(hist.get('below_1_05', 0))}, 1.05-1.50={int(hist.get('1_05_to_1_50', 0))}, "
            f"1.50-2.00={int(hist.get('1_50_to_2_00', 0))}, &gt;2.00={int(hist.get('above_2_00', 0))}</p>"
        )
        body = (
            "<div class='card'><h2>Spend Overview</h2>"
            f"<p>Month: <code>{_esc(summary['month'])}</code> · "
            f"Spent: <strong>${spent_usd:.6f}</strong> · "
            f"Open reservations: <strong>{int(summary.get('open_reservations', 0))}</strong> · "
            f"Cap: <strong>${cap_usd:.2f}</strong></p>{honesty_html}"
            "<form method='post' action='/v2/ledger'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<input type='hidden' name='op' value='sweep'>"
            "<button type='submit' class='secondary'>Sweep Stale Reservations (&gt;15 min)</button></form></div>"
            f"{latch_block}"
            "<div class='card'><h2>Per-Modality Reservation Honesty</h2>"
            "<table><thead><tr><th>Modality</th><th>Count</th><th>Min</th><th>Median</th><th>Max</th></tr></thead>"
            f"<tbody>{mod_rows or '<tr><td colspan=5>No settled calls yet.</td></tr>'}</tbody></table></div>"
            "<div class='card'><h2>Spend by Category</h2>"
            "<table><thead><tr><th>Category</th><th>Spent (USD)</th></tr></thead>"
            f"<tbody>{cat_rows or '<tr><td colspan=2>No spend recorded this month.</td></tr>'}</tbody></table></div>"
        )
        return _console_page("Spend Ledger", "/v2/ledger", body, notice=notice)

    def _render_laya(self, csrf: str, *, notice: str = "") -> bytes:
        from jev_auto.v2.laya_worker import LayaUDSClient, default_socket_path

        alive = False
        status_text = "stopped"
        sock_display = ""
        try:
            sock = default_socket_path(self.base)
            sock_display = str(sock)
            if sock.exists():
                try:
                    info = LayaUDSClient(sock, timeout=0.5).status()
                    alive = True
                    status_text = f"running (loaded={info.get('model_loaded')})"
                except Exception as err:
                    status_text = f"unreachable ({err})"
        except AutoError as err:
            sock_display = str(self.base / "laya-uds" / "laya-v2.sock")
            status_text = f"unavailable ({err})"
        body = (
            "<div class='card'><h2>Shared Warm Local Laya-MLX Worker</h2>"
            f"<p>Socket: <code>{_esc(sock_display)}</code> · Status: <span class='badge {'ok' if alive else 'warn'}'>{_esc(status_text)}</span></p>"
            "<form method='post' action='/v2/laya' style='display:inline'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<label style='display:inline;margin-right:10px'><input type='checkbox' name='bootstrap' value='1'> Load via launchctl bootstrap</label>"
            "<button type='submit' name='op' value='install_agent'>Install Laya LaunchAgent</button> "
            "<button type='submit' name='op' value='stop' class='danger'>Stop Worker</button>"
            "</form></div>"
        )
        return _console_page("Local Laya Worker", "/v2/laya", body, notice=notice)

    def _post_laya(self, form: Mapping[str, list[str]], csrf: str) -> tuple[int, bytes]:
        op = self._first(form, "op")
        if op == "install_agent":
            from jev_auto.v2.canary import install_launch_agent, render_laya_launchd_plist

            exe = Path(shutil.which("qdecide") or (Path.home() / ".local" / "bin" / "qdecide"))
            do_bootstrap = self._first(form, "bootstrap") == "1"
            dst = install_launch_agent(
                render_laya_launchd_plist(exe),
                "ai.qualixar.decision-layer.laya",
                launch_agents_dir=self.base / "LaunchAgents" if self.base != home_root() else None,
                bootstrap=do_bootstrap,
            )
            state_note = " and bootstrapped via launchctl" if do_bootstrap else ""
            return 200, self._render_laya(csrf, notice=f"Installed Laya LaunchAgent at {dst}{state_note}.")
        if op == "stop":
            from jev_auto.v2.laya_worker import LayaUDSClient, default_socket_path

            sock = default_socket_path(self.base)
            if sock.exists():
                LayaUDSClient(sock, timeout=1.0).shutdown()
            return 200, self._render_laya(csrf, notice="Requested shared Laya worker shutdown.")
        raise AutoError("LAYA_OP_INVALID")

    def _post_ledger(self, form: Mapping[str, list[str]], csrf: str) -> tuple[int, bytes]:
        op = self._first(form, "op")
        ledger = self._spend_ledger()
        if op == "clear_latch":
            if self._first(form, "confirm_clear") != "yes":
                raise AutoError("CONFIRMATION_REQUIRED")
            month = self._first(form, "month") or None
            ledger.clear_latch(month=month)
            return 200, self._render_ledger(csrf, notice="Cleared spend ledger latch.")
        if op == "sweep":
            swept = ledger.sweep_stale_reservations()
            return 200, self._render_ledger(csrf, notice=f"Swept {swept} stale reservation(s).")
        raise AutoError("LEDGER_OP_INVALID")

    # ------------------------------------------------------------------
    # /v2/overlays
    # ------------------------------------------------------------------
    def _render_overlays(self, csrf: str, *, notice: str = "") -> bytes:
        pol = load_user_policy(self.base) or default_user_policy()
        ov_dir = Path(pol["overlay_packs_dir"]).expanduser()
        cpath = self.catalog_path or default_catalog_v2_path()
        builtins = load_v2_catalog_and_overlays(catalog_path=cpath, overlay_dir=self.base / "__none__")
        rows_html = []
        error_html = ""
        try:
            combined = load_v2_catalog_and_overlays(catalog_path=cpath, overlay_dir=ov_dir)
            for rid in sorted(set(combined) - set(builtins)):
                rec = combined[rid]
                comp = compile_frozen_pack(rec, check_code="a1b2c3")
                env = comp["envelope"]
                rows_html.append(
                    f"<tr><td><code>{_esc(rid)}</code></td><td>{_esc(rec.get('pack', 'overlay'))}</td>"
                    f"<td>{'GREEN' if env['in_green_envelope'] else 'WARN'} ({env['num_questions']}Q)</td></tr>"
                )
        except AutoError as err:
            error_html = f"<p role='alert'>Overlay error: <code>{_esc(err)}</code></p>"
        body = (
            f"<div class='card'><p>Overlay directory: <code>{_esc(ov_dir)}</code></p>{error_html}"
            "<form method='post' action='/v2/overlays'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<input type='hidden' name='op' value='chmod'>"
            "<button type='submit' class='secondary'>Enforce 0700 / 0600 Permissions</button></form></div>"
            "<div class='card'><h2>Discovered Overlay Packs</h2>"
            "<table><thead><tr><th>Recipe ID</th><th>Pack</th><th>Envelope</th></tr></thead>"
            f"<tbody>{''.join(rows_html) or '<tr><td colspan=3>No user overlays found.</td></tr>'}</tbody></table></div>"
        )
        return _console_page("User Overlay Packs", "/v2/overlays", body, notice=notice)

    def _post_overlays(self, form: Mapping[str, list[str]], csrf: str) -> tuple[int, bytes]:
        op = self._first(form, "op")
        pol = load_user_policy(self.base) or default_user_policy()
        ov_dir = Path(pol["overlay_packs_dir"]).expanduser()
        if op == "chmod":
            fixed = 0
            if ov_dir.is_dir() and not ov_dir.is_symlink() and os.name != "nt":
                ov_dir.chmod(0o700)
                for p in ov_dir.rglob("*"):
                    if p.is_symlink():
                        continue
                    if p.is_dir():
                        p.chmod(0o700)
                    elif p.is_file():
                        p.chmod(0o600)
                        fixed += 1
            return 200, self._render_overlays(csrf, notice=f"Tightened permissions on {fixed} overlay file(s).")
        raise AutoError("OVERLAY_OP_INVALID")

    # ------------------------------------------------------------------
    # /v2/legacy
    # ------------------------------------------------------------------
    def _render_legacy(self, csrf: str, *, notice: str = "") -> bytes:
        grants = _scan_legacy_v1_grants(self.base)
        rows = []
        for g in grants:
            rows.append(
                "<tr>"
                f"<td><code>{_esc(g['workspace_hash'])}</code></td>"
                f"<td><code>{_esc(g['file'])}</code></td>"
                f"<td>{_esc(g['provider'])}</td>"
                f"<td>{_esc(g['mode'])}</td>"
                "<td><form method='post' action='/v2/legacy'>"
                f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
                f"<input type='hidden' name='workspace_hash' value='{_esc(g['workspace_hash'])}'>"
                f"<input type='hidden' name='file' value='{_esc(g['file'])}'>"
                "<label style='display:inline'><input type='checkbox' name='confirm_retire' value='yes' required> Backup &amp; retire</label> "
                "<button type='submit' class='danger'>Retire</button></form></td></tr>"
            )
        body = (
            "<div class='card'><p class='hint'>Retiring a legacy grant moves it to "
            "<code>retired/</code> as a 0600 backup inside Decision Layer state. "
            "It never deletes files permanently and never touches <code>~/.superlocalmemory/</code>.</p>"
            "<table><thead><tr><th>Workspace Hash</th><th>File</th><th>Provider</th><th>Mode</th><th>Action</th></tr></thead>"
            f"<tbody>{''.join(rows) or '<tr><td colspan=5>No legacy workspace grants found.</td></tr>'}</tbody></table></div>"
        )
        return _console_page("Legacy Workspace Grants", "/v2/legacy", body, notice=notice)

    def _post_legacy(self, form: Mapping[str, list[str]], csrf: str) -> tuple[int, bytes]:
        if self._first(form, "confirm_retire") != "yes":
            raise AutoError("CONFIRMATION_REQUIRED")
        ws_hash = self._first(form, "workspace_hash").strip()
        fname = self._first(form, "file").strip()
        backup_path = retire_legacy_grant(self.base, ws_hash, fname)
        return 200, self._render_legacy(csrf, notice=f"Retired grant to backup: {backup_path.name}")

    # ------------------------------------------------------------------
    # /v2/receipts (Receipt Explorer)
    # ------------------------------------------------------------------
    def _render_receipts(self, csrf: str, *, notice: str = "") -> bytes:
        _ = csrf
        cal = self._cal_ledger()
        chain = cal.verify_chain()
        recent = cal.list_recent_receipts(limit=50) if hasattr(cal, "list_recent_receipts") else []
        rows = "".join(
            "<tr>"
            f"<td>{r.get('seq')}</td>"
            f"<td><code>{_esc(r.get('recipe_id'))}</code></td>"
            f"<td>{_esc(r.get('action'))}</td>"
            f"<td>{_esc(r.get('status'))}</td>"
            f"<td>{_esc(r.get('calibration_status'))}</td>"
            f"<td><code>{_esc(str(r.get('receipt_sha256', ''))[:16])}</code></td>"
            "</tr>"
            for r in recent
        )
        body = (
            "<div class='card'><h2>Hash-Chain Integrity</h2>"
            f"<p>Status: <span class='badge {'ok' if chain['valid'] else 'bad'}'>{'VALID' if chain['valid'] else 'BROKEN'}</span> · "
            f"Total receipts: <strong>{chain['count']}</strong> · Head: <code>{_esc(str(chain.get('head_hash', ''))[:24])}</code></p></div>"
            "<div class='card'><h2>Recent Receipts</h2>"
            "<table><thead><tr><th>#</th><th>Recipe</th><th>Action</th><th>Status</th><th>Calibration</th><th>SHA-256</th></tr></thead>"
            f"<tbody>{rows or '<tr><td colspan=6>No receipts recorded yet.</td></tr>'}</tbody></table></div>"
        )
        return _console_page("Receipt Explorer", "/v2/receipts", body, notice=notice)
