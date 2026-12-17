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
from jev_auto.v2.jev_v2 import JEV_PROVIDER, inspect_jev_key_source
from jev_auto.v2.ledger import SpendLedger, resolve_spend_db_path
from jev_auto.v2.mcp_v2 import default_catalog_v2_path, load_v2_catalog_and_overlays
from jev_auto.v2.presence import presence_status
from jev_auto.v2.receipt import CalibrationLedger, resolve_cal_db_path
from jev_auto.v2.runtime_integrity import verify_runtime_manifest
from jev_auto.v2.schema import compile_frozen_pack
from jev_auto.v2.scorecard import build_reliability_scorecard
from jev_auto.v2.tools_path import resolved_qdecide_script
from jev_auto.v2.user_policy import (
    DATA_CLASSIFICATIONS,
    DEFAULT_MONTHLY_CAP_USD,
    MEDIA_EGRESS_MODES,
    CASCADE_ESCALATION_CHOICES,
    DECISION_ENGINES,
    DEFAULT_ENGINE,
    V2_SUPPORTED_PROVIDERS,
    default_user_policy,
    load_user_policy,
    save_user_policy,
    user_policy_path,
)

V2_CONSOLE_ROUTES = (
    "/v2",
    "/v2/policy",
    "/v2/keys",
    "/v2/approvals",
    "/v2/calibration",
    "/v2/calibration/contracts",
    "/v2/scorecard",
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
    ("/v2/scorecard", "Scorecard"),
    ("/v2/ledger", "Ledger"),
    ("/v2/overlays", "Overlays"),
    ("/v2/laya", "Laya"),
    ("/v2/legacy", "Legacy"),
    ("/v2/receipts", "Receipts"),
    ("/setup", "v1 Setup"),
)


ENGINE_LABELS = {
    "gemini-decision-2": ("Gemini Decision 2", "Google cloud. Reads text, images and video. The default."),
    "typesafe": ("Jev", "TypeSafe cloud, model jev-1.16.0. Fast and low-cost. Text only."),
    "laya-mlx": ("Laya", "Runs on this Mac. No cost, nothing leaves the machine. Text only; the only engine allowed for restricted data."),
}
KEY_ENGINES = {"gemini-decision-2": "Gemini Decision 2", "typesafe": "Jev"}


def _engine_label(engine: str) -> str:
    return ENGINE_LABELS.get(engine, (engine, ""))[0]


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
    try:
        integrity = verify_runtime_manifest()
    except Exception:
        integrity = {"ok": True, "modified": []}
    integrity_banner = ""
    if not integrity.get("ok"):
        mod_files = ", ".join(str(x) for x in (integrity.get("modified") or []))
        integrity_banner = (
            "<div class='notice' style='border-left-color:#ef4444;background:#3a1820' role='alert'>"
            "<strong>RUNTIME_MODIFIED:</strong> Runtime integrity mismatch detected against "
            f"<code>RUNTIME_MANIFEST.json</code>. Modified file(s): <code>{_esc(mod_files)}</code>."
            "</div>"
        )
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
        f"<h1>{_esc(title)}</h1>{integrity_banner}{banner}{body}</main></body></html>"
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
        if clean_path in ("/v2/calibration", "/v2/calibration/contracts"):
            return 200, self._render_calibration(csrf, notice=notice)
        if clean_path == "/v2/scorecard":
            return 200, self._render_scorecard(csrf, notice=notice)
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
            if clean_path == "/v2/calibration/contracts":
                return self._post_calibration_contract(form, csrf)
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
        jev_key_src = inspect_jev_key_source(credential_store=self.credential_store, env={})
        spent_usd = float(spend.get("spent_nano_usd", 0)) / 1e9
        cap_usd = float(spend.get("monthly_cap_nano_usd", int(DEFAULT_MONTHLY_CAP_USD * 1e9))) / 1e9
        pres = presence_status(self.base)
        banners = ""
        if pres.get("mode") != "presence_bound":
            banners += (
                "<div class='card' style='border-color:#dc2626'>"
                "<p role='alert'><span class='badge bad'>CONSENT MODE</span> "
                "OS presence verification is not active. Approvals, labels, and policy resist MCP-only agents "
                "and accidental egress, but an agent with an unrestricted shell on your user account can forge local files.</p></div>"
            )
        if "default_engine" not in pol or pol.get("console_saved_at") is None:
            banners += (
                "<div class='card' style='border-color:#2563eb'>"
                "<p><strong>Choose your decision engine.</strong> Gemini Decision 2 is selected until you choose. "
                "Jev is faster and cheaper for text; Laya keeps everything on this Mac. "
                "<a href='/v2/policy'>Choose on the Policy page</a>.</p></div>"
            )
        pol_path = user_policy_path(self.base)
        if pol_path.is_file():
            try:
                mtime = pol_path.stat().st_mtime
                saved_at = pol.get("console_saved_at")
                if saved_at is None or (mtime - float(saved_at)) > 2.0:
                    ts_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime))
                    banners += (
                        "<div class='card' style='border-color:#d97706'>"
                        f"<p role='alert'><strong>Policy changed outside the console at {_esc(ts_str)}.</strong> "
                        "Review settings on <a href='/v2/policy'>/v2/policy</a>.</p></div>"
                    )
            except OSError:
                pass
        body = (
            banners
            + "<div class='card'><h2>System Summary</h2>"
            f"<p>User-global policy: <strong>{'Enabled' if pol.get('enabled') else 'Disabled'}</strong> · "
            f"Classification: <code>{_esc(pol.get('default_data_classification'))}</code> · "
            f"Media egress: <code>{_esc(pol.get('media_egress'))}</code></p>"
            f"<p>Default engine: <strong>{_esc(_engine_label(pol.get('default_engine', DEFAULT_ENGINE)))}</strong> · "
            f"Gemini Decision 2 key: <code>{_esc(key_src)}</code> · Jev key: <code>{_esc(jev_key_src)}</code> · "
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
            f"{' checked' if p in enabled_providers else ''}> <strong>{_esc(_engine_label(p))}</strong> "
            f"<span class='hint'>{_esc(ENGINE_LABELS[p][1])}</span></label>"
            for p in V2_SUPPORTED_PROVIDERS
        )
        current_engine = pol.get("default_engine", DEFAULT_ENGINE)
        engine_radios = "".join(
            f"<label><input type='radio' name='default_engine' value='{_esc(e)}'"
            f"{' checked' if e == current_engine else ''}> <strong>{_esc(_engine_label(e))}</strong> "
            f"<span class='hint'>{_esc(ENGINE_LABELS[e][1])}</span></label>"
            for e in DECISION_ENGINES
        )
        current_escalation = pol.get("cascade_escalation_engine", "default")
        escalation_opts = "".join(
            f"<option value='{_esc(c)}'{' selected' if c == current_escalation else ''}>"
            f"{_esc('My default engine' if c == 'default' else _engine_label(c))}</option>"
            for c in CASCADE_ESCALATION_CHOICES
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
            f"<label><input type='checkbox' name='allow_agent_classification_downgrade' value='yes'{' checked' if pol.get('allow_agent_classification_downgrade') else ''}> "
            "Allow agents to downgrade data classification below this default "
            "<span class='hint'>(WARNING: weakens the restricted-local-only floor; leave unchecked unless needed)</span></label>"
            "</div>"
            "<div class='card'><h2>Decision engine</h2>"
            "<p class='hint'>Which engine answers your decisions. Restricted data always stays on Laya, "
            "and images or video always go to Gemini Decision 2, whatever you choose here.</p>"
            f"{engine_radios}"
            "<label>When Laya is unsure, ask <select name='cascade_escalation_engine'>"
            f"{escalation_opts}</select></label></div>"
            "<div class='card'><h2>Engines allowed to run</h2>"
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
        cur["allow_agent_classification_downgrade"] = self._first(form, "allow_agent_classification_downgrade") == "yes"
        cur["console_saved_at"] = time.time()
        providers = [p for p in form.get("providers", []) if p in V2_SUPPORTED_PROVIDERS]
        engine = self._first(form, "default_engine", cur.get("default_engine", DEFAULT_ENGINE))
        escalation = self._first(form, "cascade_escalation_engine", cur.get("cascade_escalation_engine", "default"))
        if engine not in DECISION_ENGINES or escalation not in CASCADE_ESCALATION_CHOICES:
            raise AutoError("USER_POLICY_INVALID")
        cur["default_engine"] = engine
        cur["cascade_escalation_engine"] = escalation
        # Choosing an engine as the default also allows it to run.
        cur["cloud_providers_enabled"] = list(dict.fromkeys([*providers, engine]))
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
        sources = {
            GD2_MODEL: inspect_gd2_key_source(credential_store=self.credential_store),
            JEV_PROVIDER: inspect_jev_key_source(credential_store=self.credential_store, env={}),
        }
        prices = {
            GD2_MODEL: "$0.10 per 1,000,000 input tokens (about $0.0001 for a 1,000-token decision).",
            JEV_PROVIDER: "$0.042 per 1,000,000 input tokens; output tokens are free (TypeSafe standard rate).",
        }
        cards = ""
        for engine, name in KEY_ENGINES.items():
            source = sources[engine]
            cards += (
                f"<div class='card'><h2>{_esc(name)} key</h2>"
                f"<p>Current key source: <span class='badge {'ok' if source != 'missing' else 'warn'}'>{_esc(source)}</span></p>"
                f"<p class='hint'>Stored in your OS credential store (macOS Keychain service "
                f"<code>ai.qualixar.adl.{_esc(engine)}</code>). Never shown again in the browser, logs or MCP tools. "
                f"Price: {_esc(prices[engine])}</p>"
                "<form method='post' action='/v2/keys' autocomplete='off'>"
                f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
                "<input type='hidden' name='op' value='save'>"
                f"<input type='hidden' name='engine' value='{_esc(engine)}'>"
                f"<label>{_esc(name)} API key <input name='api_key' type='password' autocomplete='new-password' required></label>"
                "<button type='submit'>Store in Keychain</button></form>"
                "<form method='post' action='/v2/keys' style='margin-top:.75rem'>"
                f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
                "<input type='hidden' name='op' value='delete'>"
                f"<input type='hidden' name='engine' value='{_esc(engine)}'>"
                "<button type='submit' class='danger'>Remove from Keychain</button></form>"
                "</div>"
            )
        cards += ("<div class='card'><h2>Laya</h2><p>Runs on this Mac and needs no key. "
                  "Set it up on the <a href='/v2/laya'>Laya page</a>.</p></div>")
        return _console_page("Engine Keys", "/v2/keys", cards, notice=notice)

    def _post_keys(self, form: Mapping[str, list[str]], csrf: str) -> tuple[int, bytes]:
        op = self._first(form, "op", "save")
        engine = self._first(form, "engine", GD2_MODEL)
        if engine not in KEY_ENGINES:
            raise AutoError("ENGINE_INVALID")
        name = KEY_ENGINES[engine]
        store = self.credential_store
        if store is None:
            from .credential_store import credential_store_for_platform
            store = credential_store_for_platform(interactive=True)
        if op == "delete":
            try:
                store.delete(engine)
            except Exception:
                raise AutoError("KEYCHAIN_DELETE_FAILED") from None
            return 200, self._render_keys(csrf, notice=f"Removed the {name} key from Keychain.")
        key = self._first(form, "api_key", "").strip()
        if not key or len(key) < 8:
            raise AutoError("CREDENTIAL_INVALID")
        try:
            store.put(engine, key)
        except Exception:
            raise AutoError("KEYCHAIN_WRITE_FAILED") from None
        return 200, self._render_keys(csrf, notice=f"Stored the {name} key in OS Keychain (masked).")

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
        standing_html = ""
        if not readonly and not single_scope_id:
            grants = store.list_folder_grants(include_expired=False)
            g_rows = "".join(
                "<tr>"
                f"<td><code>{_esc(g['folder_path'])}</code></td>"
                f"<td><code>{_esc(g['provider'])}</code></td>"
                f"<td>{'yes' if g['allow_media'] else 'no'}</td>"
                f"<td>{_esc(g['granted_via'])}</td>"
                f"<td>{_esc(time.strftime('%Y-%m-%d', time.localtime(g['expires_at'])))}</td>"
                "<td><form method='post' action='/v2/approvals' style='display:inline'>"
                f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
                "<input type='hidden' name='op' value='revoke_grant'>"
                f"<input type='hidden' name='folder_path' value='{_esc(g['folder_path'])}'>"
                f"<input type='hidden' name='provider' value='{_esc(g['provider'])}'>"
                "<button type='submit' class='danger'>Revoke</button></form></td></tr>"
                for g in grants
            )
            standing_html = (
                "<div class='card'><h2>Standing Grants</h2>"
                "<table><thead><tr><th>Folder</th><th>Provider</th><th>Media</th><th>Source</th><th>Expires</th><th>Action</th></tr></thead>"
                f"<tbody>{g_rows or '<tr><td colspan=6>No active standing folder/provider grants.</td></tr>'}</tbody></table></div>"
            )
        if not rows:
            return _console_page(
                "Pending Approvals",
                "/v2/approvals",
                "<p>No pending human approvals.</p>" + standing_html,
                notice=notice,
                show_nav=show_nav,
            )

        cards: list[str] = []
        for row in rows:
            aid = row["approval_id"]
            kind = row["kind"]
            summary = row.get("summary") or {}
            status = row["status"]
            est_nano = summary.get("estimated_cost_nano_usd")
            cost_str = f" · <strong>Est. cost:</strong> ${float(est_nano)/1e9:.6f}" if isinstance(est_nano, (int, float)) else ""
            ws_disp = row.get("workspace_path") or summary.get("workspace_path") or "(none)"
            cls_disp = summary.get("data_classification") or "restricted"
            tok_disp = summary.get("estimated_tokens")
            tok_str = f" · <strong>Est. tokens:</strong> {_esc(tok_disp)}" if tok_disp is not None else ""
            media_block = ""
            mfiles = summary.get("media_files")
            if isinstance(mfiles, list) and mfiles:
                mrows = ""
                for mf in mfiles:
                    if isinstance(mf, Mapping):
                        bname = mf.get("name") or Path(str(mf.get("path", ""))).name
                        sz = mf.get("size_bytes", "")
                        sha = str(mf.get("sha256", ""))[:12]
                        masked = "yes" if mf.get("masked") else "no"
                    else:
                        bname = Path(str(mf)).name
                        sz = ""
                        sha = ""
                        masked = "no"
                    mrows += f"<tr><td><code>{_esc(bname)}</code></td><td>{_esc(sz)}</td><td><code>{_esc(sha)}</code></td><td>{masked}</td></tr>"
                media_block = (
                    "<table><thead><tr><th>File</th><th>Size</th><th>SHA-256</th><th>Masked</th></tr></thead>"
                    f"<tbody>{mrows}</tbody></table>"
                )
            need_block = ""
            if cls_disp != "restricted" and isinstance(summary.get("need_preview"), str) and summary["need_preview"]:
                need_block = f"<p><strong>Need:</strong> {_esc(summary['need_preview'][:240])}</p>"
            meta = (
                f"<p><strong>ID:</strong> <code>{_esc(aid)}</code> · "
                f"<strong>Kind:</strong> <code>{_esc(kind)}</code> · "
                f"<strong>Status:</strong> <span class='badge'>{_esc(status)}</span></p>"
                f"<p><strong>Recipe:</strong> <code>{_esc(row.get('recipe_id') or summary.get('selected_id') or '')}</code> · "
                f"<strong>Provider:</strong> <code>{_esc(row.get('provider') or 'local')}</code>{cost_str}{tok_str}</p>"
                f"<p><strong>Folder:</strong> <code>{_esc(ws_disp)}</code> · "
                f"<strong>Classification:</strong> <code>{_esc(cls_disp)}</code> · "
                f"<strong>Reason:</strong> {_esc(summary.get('reason', ''))}</p>"
                f"{need_block}{media_block}"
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
                    f"{' (score ' + _esc(c.get('score')) + ')' if isinstance(c, Mapping) and 'score' in c else ''}"
                    f"{' — ' + _esc(str(c.get('description', ''))[:160]) if isinstance(c, Mapping) and c.get('description') else ''}</label>"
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
        return _console_page(
            "Pending Approvals", "/v2/approvals", "".join(cards) + standing_html, notice=notice, show_nav=show_nav
        )

    def _post_approvals(
        self,
        clean_path: str,
        form: Mapping[str, list[str]],
        csrf: str,
        *,
        single_scope_id: str | None = None,
    ) -> tuple[int, bytes]:
        if self._first(form, "op") == "revoke_grant":
            if single_scope_id:
                raise AutoError("APPROVAL_SESSION_SCOPE_DENIED")
            folder_p = self._first(form, "folder_path").strip()
            prov = self._first(form, "provider").strip()
            revoked = self._approval_store().revoke_folder_grant(folder_p, prov)
            msg = f"Revoked standing grant for {folder_p} ({prov})." if revoked else "Standing grant not found."
            return 200, self._render_approvals(csrf, notice=msg)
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
        from jev_auto.v2.canary import load_canary_baseline
        from jev_auto.v2.claim_gate import min_zero_error_n

        n_min_req = min_zero_error_n(0.05, alpha=0.05)
        scorecard = build_reliability_scorecard(self.base)
        cell_sc_map = {c["cell_id"]: c for c in scorecard.get("cells", [])}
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
                recs = cal.get_cell_outcomes_with_receipts(cid, for_certification=True)
                if recs:
                    pooled_obs[cell["recipe_id"]] = [
                        (float(r["raw_governing_prob"]), 1.0 if r["correct"] else 0.0)
                        for r in recs
                        if isinstance(r.get("raw_governing_prob"), (int, float))
                    ]
            else:
                ev = cal.evaluate_certification(cid, promote=False)
                n_tot, k_tot, lcb, eligible, s_rate = ev["n"], ev["k"], ev["clopper_pearson_lcb"], ev["eligible"], 0.0
            status = cell["status"]
            promote_disabled = "" if eligible else " disabled"
            sc_c = cell_sc_map.get(cid, {})
            la = int(sc_c.get("labels_tier_a", n_tot))
            est_d = sc_c.get("estimated_days_to_certification")
            readiness_str = f"{la} / {n_min_req}" + (f" (~{est_d}d)" if est_d is not None else "")
            cell_rows.append(
                "<tr>"
                f"<td><code>{_esc(cell['recipe_id'])}</code><br><span class='hint'>{_esc(cid[:12])}</span></td>"
                f"<td>{n_tot} ({k_tot} ok)</td>"
                f"<td>{readiness_str}</td>"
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
            f"<td>{_esc(r.get('context_preview') or ('sha256:' + str(r.get('context_sha256') or '')[:12] if r.get('context_sha256') else ''))}</td>"
            "<td>"
            "<form method='post' action='/v2/calibration' style='display:inline'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<input type='hidden' name='op' value='label'>"
            f"<input type='hidden' name='receipt_sha256' value='{_esc(r['receipt_sha256'])}'>"
            "<input name='observed_outcome' type='text' value='verified' size='12'>"
            "<button type='submit' name='correct' value='true'>Correct (y)</button>"
            "<button type='submit' name='correct' value='false' class='danger'>Incorrect (n)</button>"
            "</form></td></tr>"
            for r in recent
        )

        baseline = load_canary_baseline(self.base)
        baseline_html = (
            f"<p class='hint'>Captured baseline: model=<code>{_esc(baseline.get('model_served') or baseline.get('model_requested'))}</code> · "
            f"shape=<code>{_esc(str(baseline.get('batch_shape_sha256', ''))[:12])}</code> · "
            f"k={_esc(baseline.get('k_runs'))} · "
            f"captured_at={_esc(time.strftime('%Y-%m-%d %H:%M', time.localtime(float(baseline.get('captured_at', 0)))))}</p>"
            if baseline
            else "<p class='hint'>No live canary baseline captured yet (weekly live runs will report BASELINE_REQUIRED).</p>"
        )

        contracts = cal.list_verification_contracts() if hasattr(cal, "list_verification_contracts") else []
        contract_rows = "".join(
            f"<tr><td><code>{_esc(ct['contract_id'])}</code></td><td><code>{_esc(ct['recipe_id'])}</code></td>"
            f"<td><code>{_esc(' '.join(ct['command_argv']))}</code></td><td><code>{_esc(ct['workspace_path'])}</code></td></tr>"
            for ct in contracts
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
            "<table><thead><tr><th>Cell</th><th>Samples</th><th>Readiness</th><th>Cert CP-LCB</th><th>Sentinel Fail</th><th>Status</th><th>Actions</th></tr></thead>"
            f"<tbody>{''.join(cell_rows) or '<tr><td colspan=7>No cells recorded yet.</td></tr>'}</tbody></table></div>"
            "<div class='card'><h2>Reliability Diagram &amp; Pooled Isotonic Preview</h2>"
            f"{_reliability_svg(bins)}{pooled_preview_html}</div>"
            "<div class='card'><h2>Verification Contracts (F-003)</h2>"
            "<table><thead><tr><th>ID</th><th>Recipe</th><th>Command</th><th>Workspace</th></tr></thead>"
            f"<tbody>{contract_rows or '<tr><td colspan=4>No verification contracts registered.</td></tr>'}</tbody></table>"
            "<form method='post' action='/v2/calibration/contracts' autocomplete='off'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<label>Contract ID <input name='contract_id' type='text' placeholder='ship-unit-tests' required></label>"
            "<label>Recipe ID <input name='recipe_id' type='text' value='engineering.ship-readiness-gate' required></label>"
            "<label>Workspace path <input name='workspace_path' type='text' required></label>"
            "<label>Command (JSON array or space-separated argv) <input name='command_argv' type='text' placeholder='pytest -q tests/unit' required></label>"
            "<label>Expected exit code <input name='expected_exit_code' type='number' value='0'></label>"
            "<button type='submit'>Register Verification Contract</button></form></div>"
            "<div class='card'><h2>Weekly Drift Canary History &amp; Baseline</h2>"
            f"{baseline_html}"
            "<table><thead><tr><th>Cell</th><th>Tier</th><th>L_inf</th><th>t-stat</th><th>Result</th></tr></thead>"
            f"<tbody>{canary_rows or '<tr><td colspan=5>No canary runs recorded yet.</td></tr>'}</tbody></table>"
            "<form method='post' action='/v2/calibration' style='margin-top:.75rem;display:inline'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<input type='hidden' name='op' value='capture_canary_baseline'>"
            "<button type='submit'>Capture canary baseline (3 live calls, ~$0.0002)</button></form> "
            "<form method='post' action='/v2/calibration' style='margin-top:.75rem;display:inline'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<input type='hidden' name='op' value='install_canary_agent'>"
            "<button type='submit' class='secondary'>Install Weekly Canary LaunchAgent</button></form></div>"
            "<div class='card'><h2>Human Outcome Labeling (Single &amp; Bulk — server-side HMAC attestation)</h2>"
            "<form method='post' action='/v2/calibration' style='margin-bottom:1rem'>"
            f"<input type='hidden' name='csrf' value='{_esc(csrf)}'>"
            "<input type='hidden' name='op' value='bulk_label'>"
            "<label>Bulk label receipts (one per line: <code>receipt_sha256,y|n|s,outcome</code>)"
            "<textarea name='bulk_lines' rows='3'></textarea></label>"
            "<button type='submit' class='secondary'>Record Bulk Labels</button></form>"
            "<table><thead><tr><th>Receipt</th><th>Recipe</th><th>Action</th><th>Context</th><th>Label</th></tr></thead>"
            f"<tbody>{label_rows or '<tr><td colspan=5>No receipts available to label.</td></tr>'}</tbody></table></div>"
        )
        return _console_page("Calibration Studio", "/v2/calibration", body, notice=notice)

    def _render_scorecard(self, csrf: str, *, notice: str = "") -> bytes:
        _ = csrf
        sc = build_reliability_scorecard(self.base)
        totals = sc.get("totals", {})
        r_rows = "".join(
            f"<tr><td><code>{_esc(r['recipe_id'])}</code></td><td>{r['decisions']}</td>"
            f"<td>{r['abstain_rate']:.2%}</td><td>{r['capped_rate']:.2%}</td>"
            f"<td>{r['quarantine_rate']:.2%}</td><td>{r['cache_hits']}</td></tr>"
            for r in sc.get("recipes", [])
        )
        body = (
            "<div class='card'><h2>Reliability Scorecard (Local-Only)</h2>"
            f"<p>Total decisions: <strong>{totals.get('decisions', 0)}</strong> · "
            f"Cache hit rate: <strong>{float(totals.get('cache_hit_rate', 0.0)):.2%}</strong> · "
            f"Mean latency: <strong>{_esc(totals.get('mean_latency_ms'))} ms</strong></p>"
            "<table><thead><tr><th>Recipe</th><th>Decisions</th><th>Abstain</th><th>Capped</th><th>Quarantine</th><th>Cache Hits</th></tr></thead>"
            f"<tbody>{r_rows or '<tr><td colspan=6>No decisions recorded yet.</td></tr>'}</tbody></table></div>"
        )
        return _console_page("Reliability Scorecard", "/v2/scorecard", body, notice=notice)

    def _post_calibration_contract(self, form: Mapping[str, list[str]], csrf: str) -> tuple[int, bytes]:
        import shlex

        cal = self._cal_ledger()
        cid = self._first(form, "contract_id").strip()
        rid = self._first(form, "recipe_id").strip()
        ws = self._first(form, "workspace_path").strip()
        raw_cmd = self._first(form, "command_argv").strip()
        if raw_cmd.startswith("["):
            try:
                argv = json.loads(raw_cmd)
            except ValueError:
                raise AutoError("VERIFICATION_CONTRACT_INVALID") from None
        else:
            argv = shlex.split(raw_cmd)
        try:
            exp_rc = int(self._first(form, "expected_exit_code", "0"))
        except ValueError:
            raise AutoError("VERIFICATION_CONTRACT_INVALID") from None
        cal.create_verification_contract(
            contract_id=cid,
            recipe_id=rid,
            workspace_path=ws,
            command_argv=argv,
            expected_exit_code=exp_rc,
            created_by="console",
        )
        return 200, self._render_calibration(csrf, notice=f"Registered verification contract '{cid}'.")

    def _post_calibration(self, form: Mapping[str, list[str]], csrf: str) -> tuple[int, bytes]:
        op = self._first(form, "op")
        cal = self._cal_ledger()
        if op == "capture_canary_baseline":
            from jev_auto.v2.canary import capture_canary_baseline

            cap = capture_canary_baseline(k_runs=3, base=self.base, spend_ledger=self._spend_ledger())
            return 200, self._render_calibration(
                csrf,
                notice=f"Captured live canary baseline (k={cap['k_runs']}, shape={cap['batch_shape_sha256'][:12]}).",
            )
        if op == "install_canary_agent":
            from jev_auto.v2.canary import install_launch_agent, render_weekly_canary_launchd_plist

            exe = resolved_qdecide_script()
            dst = install_launch_agent(
                render_weekly_canary_launchd_plist(exe, base=self.base),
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
                verdict_tok = parts[1].lower()
                if verdict_tok in ("s", "skip"):
                    continue
                correct = verdict_tok in ("true", "1", "yes", "y")
                outcome = parts[2] if len(parts) >= 3 and parts[2] else "human_bulk_verified"
                att = cal.mint_human_ui_attestation(rsha, correct=correct, observed_outcome=outcome)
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
            att = cal.mint_human_ui_attestation(rsha, correct=correct, observed_outcome=outcome)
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

            exe = resolved_qdecide_script()
            do_bootstrap = self._first(form, "bootstrap") == "1"
            dst = install_launch_agent(
                render_laya_launchd_plist(exe, base=self.base),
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
