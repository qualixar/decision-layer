"""Wave 2A tests: Loopback Decision Console UI, HMAC approvals, GD2 Keychain, legacy retire, MCP UI resources."""

from __future__ import annotations

import http.client
import json
import sys
import threading
import urllib.parse
from pathlib import Path

import pytest

RUNTIME = Path(__file__).resolve().parents[2] / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.common import AutoError  # noqa: E402
from jev_auto.v2.approvals import (  # noqa: E402
    HOST_RENDER_MATRIX,
    ApprovalStore,
    build_elicitation_request,
    compute_request_digest,
    resolve_approvals_db_path,
)
from jev_auto.v2.cli_v2 import run_doctor  # noqa: E402
from jev_auto.v2.gd2 import GD2_MODEL, resolve_gd2_api_key_with_source  # noqa: E402
from jev_auto.v2.ledger import SpendLedger  # noqa: E402
from jev_auto.v2.mcp_v2 import dispatch_v2  # noqa: E402
from jev_auto.v2.receipt import CalibrationLedger, resolve_cal_db_path  # noqa: E402
from jev_auto.v2.user_policy import default_user_policy, load_user_policy, save_user_policy  # noqa: E402
from src.adl.api.decision_console import V2_CONSOLE_ROUTES  # noqa: E402
from src.adl.api.setup_controller import SetupController  # noqa: E402
from src.adl.api.setup_server import SetupServer  # noqa: E402


class _MockKeychain:
    _SERVICES = {
        "typesafe": "ai.qualixar.adl.typesafe",
        "openrouter": "ai.qualixar.adl.openrouter",
        "gemini-decision-2": "ai.qualixar.adl.gemini-decision-2",
        "approval-hmac": "ai.qualixar.adl.approval-hmac",
        "attestation-hmac": "ai.qualixar.adl.attestation-hmac",
    }

    def __init__(self, initial: dict[str, str] | None = None) -> None:
        self.items: dict[str, str] = dict(initial or {})

    def available(self) -> bool:
        return True

    def put(self, provider: str, value: str) -> None:
        self.items[provider] = value

    def get(self, provider: str) -> str:
        if provider not in self.items:
            raise KeyError(provider)
        return self.items[provider]

    def delete(self, provider: str) -> None:
        self.items.pop(provider, None)


class _StubGD2:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, state, questions, *, media_parts=None, allow_context=False, timeout_seconds=None):
        self.calls += 1
        answers = {}
        for qid, q in questions.items():
            kind = q["type"]
            if qid == "_sentinel_pos":
                answers[qid] = {"type": "noul", "noul": 0.99}
            elif qid == "_sentinel_neg":
                answers[qid] = {"type": "noul", "noul": 0.01}
            elif kind == "noul":
                answers[qid] = {"type": "noul", "noul": 0.91}
            elif kind == "choice":
                opts = list(q["criteria"].keys()) if isinstance(q["criteria"], dict) else list(q["criteria"])
                probs = {k: (0.9 if i == 0 else 0.1 / max(1, len(opts) - 1)) for i, k in enumerate(opts)}
                answers[qid] = {"type": "choice", "choice": opts[0], "probabilities": probs, "confidence": 0.9}
            elif kind == "score":
                levels = len(q["criteria"])
                probs = {str(i): (0.95 if i == levels - 1 else 0.05 / max(1, levels - 1)) for i in range(levels)}
                score = sum(int(k) * v for k, v in probs.items())
                answers[qid] = {"type": "score", "score": score, "probabilities": probs, "confidence": 0.9}
        return {
            "provider": GD2_MODEL,
            "model_requested": GD2_MODEL,
            "model_served": None,
            "answers": answers,
            "usage": {"input_tokens": 350, "output_tokens": 0, "by_modality": {"text": 350}},
            "elapsed_ms": 12,
        }


def _start_console(tmp_path: Path, kc: _MockKeychain):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    state_base = tmp_path / "state"
    state_base.mkdir(exist_ok=True)
    ctrl = SetupController(ws, credential_store=kc)
    server = SetupServer(("127.0.0.1", 0), ctrl, state_base=state_base)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    return server, thread, state_base, ws


def _http_get(port: int, path: str, cookie: str | None = None) -> tuple[int, str, dict[str, str]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Host": f"127.0.0.1:{port}"}
    if cookie:
        headers["Cookie"] = cookie
    conn.request("GET", path, headers=headers)
    resp = conn.getresponse()
    body = resp.read().decode("utf-8", errors="replace")
    hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, body, hdrs


def _http_post(port: int, path: str, data: dict[str, str], cookie: str) -> tuple[int, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    encoded = urllib.parse.urlencode(data).encode("utf-8")
    headers = {
        "Host": f"127.0.0.1:{port}",
        "Origin": f"http://127.0.0.1:{port}",
        "Sec-Fetch-Site": "same-origin",
        "Content-Type": "application/x-www-form-urlencoded",
        "Content-Length": str(len(encoded)),
        "Cookie": cookie,
    }
    conn.request("POST", path, body=encoded, headers=headers)
    resp = conn.getresponse()
    body = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, body


def test_all_v2_console_routes_and_setup_link(tmp_path: Path) -> None:
    kc = _MockKeychain()
    server, thread, _, _ = _start_console(tmp_path, kc)
    try:
        status, body, hdrs = _http_get(server.server_port, server.launch_path)
        assert status == 200
        assert "/v2/policy" in body
        cookie = hdrs["set-cookie"].split(";", 1)[0]

        for route in V2_CONSOLE_ROUTES:
            st, html_body, _ = _http_get(server.server_port, route, cookie=cookie)
            assert st == 200, f"{route} returned {st}"
            assert "Qualixar Decision Console" in html_body
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_e2e_ask_human_console_approve_and_forged_rejection(tmp_path: Path) -> None:
    kc = _MockKeychain({"gemini-decision-2": "AIzaSyMockConsoleKey12345"})
    server, thread, state_base, ws = _start_console(tmp_path, kc)
    try:
        # Enable user policy with media_egress="ask"
        pol = default_user_policy()
        pol["enabled"] = True
        pol["default_data_classification"] = "internal-minimized"
        pol["media_egress"] = "ask"
        pol["cloud_providers_enabled"] = [GD2_MODEL]
        pol["overlay_packs_dir"] = str(tmp_path / "empty_overlays")
        save_user_policy(pol, state_base)

        # Create dummy PNG inside allowed workspace
        img = ws / "thumb.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)

        stub = _StubGD2()
        store = ApprovalStore(resolve_approvals_db_path(state_base), credential_store=kc)
        first = dispatch_v2(
            "decide_run",
            {
                "recipe": "media.thumbnail-ab-selector",
                "input": "compare thumbnails",
                "files": [str(img)],
                "workspace_path": str(ws),
            },
            base=state_base,
            gd2_client=stub,
            approval_store=store,
            console_base_url=f"http://127.0.0.1:{server.server_port}",
        )
        assert first["status"] == "ASK_HUMAN"
        assert first["approval_id"]
        assert first["approval_url"].startswith(f"http://127.0.0.1:{server.server_port}/v2/approvals/")
        assert first["ui_resource"] == f"ui://qualixar-decision/approval/{first['approval_id']}"
        assert stub.calls == 0

        # Forged approval_id MUST fail closed with APPROVAL_INVALID
        with pytest.raises(AutoError, match="APPROVAL_INVALID"):
            dispatch_v2(
                "decide_run",
                {
                    "recipe": "media.thumbnail-ab-selector",
                    "input": "compare thumbnails",
                    "files": [str(img)],
                    "workspace_path": str(ws),
                    "approval_id": "deadbeef12345678",
                },
                base=state_base,
                gd2_client=stub,
                approval_store=store,
            )

        # Human opens console via one-time launch token and approves once via CSRF-protected POST
        st, _, hdrs = _http_get(server.server_port, f"/v2/approvals/{first['approval_id']}?t={server._launch_token}")
        assert st == 200
        cookie = hdrs["set-cookie"].split(";", 1)[0]
        csrf = server.setup_session.csrf

        st_post, post_body = _http_post(
            server.server_port,
            f"/v2/approvals/{first['approval_id']}",
            {"csrf": csrf, "approval_id": first["approval_id"], "decision_kind": "allow_once"},
            cookie=cookie,
        )
        assert st_post == 200
        assert "allow_once" in post_body

        # Re-call with the human-signed approval_id succeeds!
        second = dispatch_v2(
            "decide_run",
            {
                "recipe": "media.thumbnail-ab-selector",
                "input": "compare thumbnails",
                "files": [str(img)],
                "workspace_path": str(ws),
                "approval_id": first["approval_id"],
            },
            base=state_base,
            gd2_client=stub,
            approval_store=store,
        )
        assert second["status"] != "ASK_HUMAN"
        assert stub.calls == 1

        # Replaying the single-use approval_id MUST fail closed
        with pytest.raises(AutoError, match="APPROVAL_INVALID"):
            dispatch_v2(
                "decide_run",
                {
                    "recipe": "media.thumbnail-ab-selector",
                    "input": "compare thumbnails",
                    "files": [str(img)],
                    "workspace_path": str(ws),
                    "approval_id": first["approval_id"],
                },
                base=state_base,
                gd2_client=stub,
                approval_store=store,
            )
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_keychain_resolution_and_keys_post_never_echoes_secret(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    kc = _MockKeychain()
    server, thread, state_base, _ = _start_console(tmp_path, kc)
    try:
        st, _, hdrs = _http_get(server.server_port, f"/v2/keys?t={server._launch_token}")
        assert st == 200
        cookie = hdrs["set-cookie"].split(";", 1)[0]
        secret_key = "AIzaSySuperSecretKeyNeverEcho99"
        st2, body2 = _http_post(
            server.server_port,
            "/v2/keys",
            {"csrf": server.setup_session.csrf, "op": "save", "api_key": secret_key},
            cookie=cookie,
        )
        assert st2 == 200
        assert secret_key not in body2
        assert kc.get(GD2_MODEL) == secret_key

        resolved_key, source = resolve_gd2_api_key_with_source(credential_store=kc)
        assert resolved_key == secret_key
        assert source == "keychain"

        doc = run_doctor(base=state_base, overlay_dir=tmp_path / "none", credential_store=kc)
        assert doc["gd2_key_source"] == "keychain"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_console_policy_ledger_latch_clear_and_legacy_retire(tmp_path: Path) -> None:
    kc = _MockKeychain()
    server, thread, state_base, _ = _start_console(tmp_path, kc)
    try:
        st, _, hdrs = _http_get(server.server_port, f"/v2/policy?t={server._launch_token}")
        assert st == 200
        cookie = hdrs["set-cookie"].split(";", 1)[0]
        csrf = server.setup_session.csrf

        # Update policy via /v2/policy
        st_pol, _ = _http_post(
            server.server_port,
            "/v2/policy",
            {
                "csrf": csrf,
                "enabled": "yes",
                "default_data_classification": "internal-minimized",
                "media_egress": "allow_paid_cloud",
                "providers": GD2_MODEL,
                "monthly_cap_usd": "4.5",
                "soft_cap_ratio": "0.75",
            },
            cookie=cookie,
        )
        assert st_pol == 200
        loaded = load_user_policy(state_base)
        assert loaded is not None
        assert loaded["enabled"] is True
        assert loaded["monthly_cap_usd"] == 4.5
        assert loaded["media_egress"] == "allow_paid_cloud"

        # Trip spend latch and clear via /v2/ledger
        ledger = SpendLedger.from_policy(state_base, loaded)
        ledger.record_provider_error(status_code=402)
        assert ledger.summary()["latched"] is True
        st_l, body_l = _http_post(
            server.server_port,
            "/v2/ledger",
            {"csrf": csrf, "op": "clear_latch", "confirm_clear": "yes"},
            cookie=cookie,
        )
        assert st_l == 200
        assert "Cleared spend ledger latch" in body_l
        assert ledger.summary()["latched"] is False

        # Create a legacy grant under state_base and retire it to retired/
        legacy_dir = state_base / "ws_hash_abc123"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        (legacy_dir / "policy.json").write_text(json.dumps({"provider": "typesafe", "mode": "jev-maximum"}))
        st_leg, body_leg = _http_post(
            server.server_port,
            "/v2/legacy",
            {"csrf": csrf, "workspace_hash": "ws_hash_abc123", "file": "policy.json", "confirm_retire": "yes"},
            cookie=cookie,
        )
        assert st_leg == 200
        assert "Retired grant" in body_leg
        assert not (legacy_dir / "policy.json").exists()
        backups = list((state_base / "retired" / "ws_hash_abc123").glob("policy.json.*.bak"))
        assert len(backups) == 1
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_console_calibration_ui_labeling_and_elicitation_helpers(tmp_path: Path) -> None:
    kc = _MockKeychain()
    server, thread, state_base, _ = _start_console(tmp_path, kc)
    try:
        cal = CalibrationLedger(resolve_cal_db_path(state_base))
        rec = cal.append_receipt(
            recipe_id="engineering.ship-readiness-gate",
            version="2.0.0",
            shape_sha256="a" * 64,
            provider=GD2_MODEL,
            model_requested=GD2_MODEL,
            model_served=None,
            verdict={"action": "verify", "raw_action": "ship", "status": "DECIDED", "governing_prob": 0.92},
        )
        st, _, hdrs = _http_get(server.server_port, f"/v2/calibration?t={server._launch_token}")
        assert st == 200
        cookie = hdrs["set-cookie"].split(";", 1)[0]
        csrf = server.setup_session.csrf

        # Label through UI (server mints human_ui HMAC internally)
        st_lbl, body_lbl = _http_post(
            server.server_port,
            "/v2/calibration",
            {
                "csrf": csrf,
                "op": "label",
                "receipt_sha256": rec["receipt_sha256"],
                "observed_outcome": "shipped_clean",
                "correct": "true",
            },
            cookie=cookie,
        )
        assert st_lbl == 200
        assert "Recorded human_ui outcome" in body_lbl

        # Attempting to promote with n=1 MUST be refused
        st_prom, body_prom = _http_post(
            server.server_port,
            "/v2/calibration",
            {"csrf": csrf, "op": "promote", "cell_id": rec["cell_id"]},
            cookie=cookie,
        )
        assert st_prom == 400
        assert "CALIBRATION_NOT_ELIGIBLE" in body_prom

        # Check elicitation helper & host render matrix
        req = build_elicitation_request({
            "approval_id": "ap123",
            "kind": "shortlist",
            "summary": {"candidates": [{"id": "tool_a"}, {"id": "tool_b"}]},
        })
        assert req["method"] == "elicitation/create"
        assert set(HOST_RENDER_MATRIX) == {"claude-code", "antigravity", "codex", "vscode"}
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
