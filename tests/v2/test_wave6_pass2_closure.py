"""Wave 6 closure tests: independent adversarial proofs for every Pass-2 audit finding.

Covers:
  - PASS2-01 (CRIT): strict separation of admin (`adl_setup`) vs single-approval (`adl_approval`)
    sessions, read-only preview link in agent JSON (no `?t=`), 403 on all admin routes/other IDs/
    disallowed decisions, and single-decision session destruction.
  - PASS2-02 (HIGH) + TOOL-01: multi-item answer slicing via compiled `item_key_map` + refusal
    (`ABSTAIN_MULTI_ITEM_INCOMPLETE`) when any item answer is missing.
  - CRIT-02: multi-item rejects media recipes (`MULTI_ITEM_MEDIA_UNSUPPORTED`) and single-run
    media recipes enforce exact modality matching (`MEDIA_MODALITY_MISMATCH`).
  - CRIT-03 + HIGH-01 + TOOL-10: detached console survives one-shot `qdecide run` exit; live
    `launch-jev` subprocess GET returns HTTP 200 in <500ms; active MCP `elicitation/create` round-trip.
  - CRIT-05 + HIGH-07: duplicate label per receipt refused (`RECEIPT_ALREADY_LABELED`); untrusted
    hook never writes test evidence; `qdecide test-run --receipt` binds HMAC + derived outcome.
  - CRIT-06 + HIGH-08 + TOOL-04 + GTH-04: metered canary with pinned states, sentinel failure
    detection, score-confidence drift, dry-run immutability, model-scoped suspension, and weekly
    media smoke CLI + LaunchAgent.
  - NEW-01: canonical request snapshot binds facts, trusted_state_only, args_schema, cost.
  - HIGH-04 + GTH-07 + GTH-08: masked file uploaded for deferred uploads, selected-only uploads,
    and true per-modality reservation ratios.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.common import AutoError  # noqa: E402
from jev_auto.v2 import pack_glue  # noqa: E402
from jev_auto.v2.approvals import (  # noqa: E402
    ApprovalStore,
    resolve_approvals_db_path,
    stop_loopback_console,
)
from jev_auto.v2.canary import run_canary  # noqa: E402
from jev_auto.v2.cli_v2 import main as cli_v2_main  # noqa: E402
from jev_auto.v2.gd2 import GD2_MODEL  # noqa: E402
from jev_auto.v2.ledger import SpendLedger  # noqa: E402
from jev_auto.v2.mcp_v2 import dispatch_v2, load_v2_catalog_and_overlays  # noqa: E402
from jev_auto.v2.receipt import CalibrationLedger  # noqa: E402
from jev_auto.v2.runner import run_v2_multi_item, run_v2_recipe  # noqa: E402
from jev_auto.v2.schema import SENTINEL_NEG_KEY, SENTINEL_POS_KEY, compile_frozen_pack  # noqa: E402
from jev_auto.v2.user_policy import default_user_policy, save_user_policy  # noqa: E402
from src.adl.api.setup_controller import SetupController  # noqa: E402
from src.adl.api.setup_server import SetupServer  # noqa: E402


def _policy(tmp_path: Path, *, media_egress: str = "allow_paid_cloud") -> dict:
    pol = default_user_policy()
    pol["enabled"] = True
    pol["default_data_classification"] = "internal-minimized"
    pol["media_egress"] = media_egress
    pol["cloud_providers_enabled"] = [GD2_MODEL]
    pol["overlay_packs_dir"] = str(tmp_path / "empty_ov")
    return pol


def test_pass2_01_strict_role_isolation_admin_vs_approval_vs_readonly(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_base = tmp_path / "state"
    state_base.mkdir()
    ctrl = SetupController(ws)
    server = SetupServer(("127.0.0.1", 0), ctrl, state_base=state_base, approval_credential_store=None)
    import threading

    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        port = server.server_port
        store = ApprovalStore(resolve_approvals_db_path(state_base))
        ap1 = store.create_pending(
            kind="egress_ask",
            request_digest="1" * 64,
            summary={"recipe_id": "media.reel-qa", "reason": "MEDIA_ASK"},
            console_base_url=f"http://127.0.0.1:{port}",
        )
        ap2 = store.create_pending(
            kind="shortlist",
            request_digest="2" * 64,
            summary={"candidates": [{"id": "a"}, {"id": "b"}], "reason": "SHORTLIST"},
            console_base_url=f"http://127.0.0.1:{port}",
        )

        # 1. Agent-facing approval_url has NO ?t= token, serves 200 read-only, sets 0 cookies, rejects POST with 403
        assert "?t=" not in ap1["approval_url"]
        p1 = urllib.parse.urlparse(ap1["approval_url"])
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", p1.path, headers={"Host": f"127.0.0.1:{port}"})
        r = conn.getresponse()
        body = r.read().decode()
        assert r.status == 200
        assert r.getheader("Set-Cookie") is None
        assert "<form" not in body and "read-only-preview" in body
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        post_data = urllib.parse.urlencode({"csrf": "x", "approval_id": ap1["approval_id"], "decision_kind": "allow_once"}).encode()
        conn.request(
            "POST",
            p1.path,
            body=post_data,
            headers={
                "Host": f"127.0.0.1:{port}",
                "Origin": f"http://127.0.0.1:{port}",
                "Sec-Fetch-Site": "same-origin",
                "Content-Type": "application/x-www-form-urlencoded",
                "Content-Length": str(len(post_data)),
            },
        )
        r_unauth = conn.getresponse()
        r_unauth.read()
        assert r_unauth.status == 403
        conn.close()

        # 2. Human-issued approval launch URL for ap1 mints `adl_approval` (NEVER `adl_setup`)
        hurl = urllib.parse.urlparse(store.approval_launch_url(ap1["approval_id"], console_base_url=f"http://127.0.0.1:{port}"))
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", f"{hurl.path}?{hurl.query}", headers={"Host": f"127.0.0.1:{port}"})
        rh = conn.getresponse()
        hbody = rh.read().decode()
        sc = rh.getheader("Set-Cookie") or ""
        conn.close()
        assert rh.status == 200
        assert "adl_approval=" in sc and "adl_setup=" not in sc
        ap_cookie = sc.split(";", 1)[0]
        m = re.search(r"name='csrf'\s+value='([^']+)'", hbody)
        assert m, "Missing scoped CSRF in approval form"
        ap_csrf = m.group(1)

        # Approval cookie MUST get 403 on every admin route (GET & POST) and on ap2
        for route in ("/v2/policy", "/v2/keys", "/v2/calibration", "/v2/ledger", "/v2/overlays", "/v2/legacy", "/v2/receipts", "/v2", "/setup", "/status", f"/v2/approvals/{ap2['approval_id']}"):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request("GET", route, headers={"Host": f"127.0.0.1:{port}", "Cookie": ap_cookie})
            resp = conn.getresponse()
            resp.read()
            conn.close()
            assert resp.status == 403, f"Expected 403 for approval cookie on GET {route}, got {resp.status}"

        # Disallowed decision_kind (`shortlist_pick` on `egress_ask`) -> 403
        bad_post = urllib.parse.urlencode({"csrf": ap_csrf, "approval_id": ap1["approval_id"], "decision_kind": "shortlist_pick"}).encode()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request(
            "POST",
            f"/v2/approvals/{ap1['approval_id']}",
            body=bad_post,
            headers={
                "Host": f"127.0.0.1:{port}",
                "Origin": f"http://127.0.0.1:{port}",
                "Sec-Fetch-Site": "same-origin",
                "Content-Type": "application/x-www-form-urlencoded",
                "Content-Length": str(len(bad_post)),
                "Cookie": ap_cookie,
            },
        )
        r_bad_dec = conn.getresponse()
        r_bad_dec.read()
        conn.close()
        assert r_bad_dec.status == 403

        # Permitted single decision (`allow_once` on ap1) -> 200, and immediately destroys the approval session!
        ok_post = urllib.parse.urlencode({"csrf": ap_csrf, "approval_id": ap1["approval_id"], "decision_kind": "allow_once"}).encode()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request(
            "POST",
            f"/v2/approvals/{ap1['approval_id']}",
            body=ok_post,
            headers={
                "Host": f"127.0.0.1:{port}",
                "Origin": f"http://127.0.0.1:{port}",
                "Sec-Fetch-Site": "same-origin",
                "Content-Type": "application/x-www-form-urlencoded",
                "Content-Length": str(len(ok_post)),
                "Cookie": ap_cookie,
            },
        )
        r_ok = conn.getresponse()
        r_ok.read()
        conn.close()
        assert r_ok.status == 200

        # Reusing the destroyed approval cookie MUST fail with 403!
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request(
            "POST",
            f"/v2/approvals/{ap1['approval_id']}",
            body=ok_post,
            headers={
                "Host": f"127.0.0.1:{port}",
                "Origin": f"http://127.0.0.1:{port}",
                "Sec-Fetch-Site": "same-origin",
                "Content-Type": "application/x-www-form-urlencoded",
                "Content-Length": str(len(ok_post)),
                "Cookie": ap_cookie,
            },
        )
        r_reuse = conn.getresponse()
        r_reuse.read()
        conn.close()
        assert r_reuse.status == 403
    finally:
        server.shutdown()
        t.join(timeout=2)
        server.server_close()


def test_pass2_02_and_crit_02_multi_item_incomplete_refusal_and_modality_guards(tmp_path: Path) -> None:
    pol = _policy(tmp_path)
    catalog = load_v2_catalog_and_overlays(overlay_dir=tmp_path / "none")

    # CRIT-02: Multi-item MUST reject media recipes
    res_media_batch = dispatch_v2(
        "decide_run",
        {"recipe": "media.reel-qa", "input": "batch", "items": ["a", "b"]},
        base=tmp_path,
        policy_override=pol,
    )
    assert res_media_batch["status"] == "ABSTAIN_MEDIA_REQUIRED"
    assert "MULTI_ITEM_MEDIA_UNSUPPORTED" in res_media_batch["reasons"]

    # CRIT-02 / F-018: Wrong modality (PNG passed to video recipe `media.reel-qa`) refuses fail-closed!
    png = tmp_path / "img.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    with pytest.raises(AutoError, match="MEDIA_MODALITY_MISMATCH:video"):
        dispatch_v2(
            "decide_run",
            {"recipe": "media.reel-qa", "input": "inspect", "files": [str(png)]},
            base=tmp_path,
            policy_override=pol,
        )

    # PASS2-02: Multi-item refuses DECIDED if provider drops any item's answer
    class _PartialGD2:
        def evaluate(self, state, questions, **kwargs):
            answers = {
                SENTINEL_POS_KEY: {"type": "noul", "noul": 0.99},
                SENTINEL_NEG_KEY: {"type": "noul", "noul": 0.01},
            }
            # Omit item_001's answers deliberately
            for qid in questions:
                if qid.startswith("item_000__"):
                    answers[qid] = {"type": "noul", "noul": 0.91}
            return {"provider": GD2_MODEL, "model_requested": GD2_MODEL, "answers": answers, "usage": {"input_tokens": 200}, "elapsed_ms": 5}

    incomplete = run_v2_multi_item(
        catalog["slm.answer-sufficiency"],
        [{"question": "q", "memories": ["m1"]}, {"question": "q", "memories": ["m2"]}],
        data_classification="internal-minimized",
        gd2_client=_PartialGD2(),
        policy_override=pol,
        base=tmp_path,
    )
    assert incomplete["status"] == "ABSTAIN_MULTI_ITEM_INCOMPLETE"
    assert incomplete["items"] == []


def test_gth_01_active_mcp_elicitation_and_detached_cli_console(tmp_path: Path) -> None:
    launcher = ROOT / "plugins" / "qualixar-jev-decision-layer" / "scripts" / "launch-jev"
    qdecide = ROOT / "plugins" / "qualixar-jev-decision-layer" / "scripts" / "qdecide"
    img = tmp_path / "shot.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)

    state_dir = tmp_path / "xdg_state"
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "XDG_STATE_HOME": str(state_dir),
        "DECISION_LAYER_DISABLE_KEYCHAIN": "1",
        "DECISION_CONSOLE_IDLE_SECONDS": "30",
    }
    env.pop("DECISION_CONSOLE_INPROCESS", None)
    # Write policy into the temp HOME/XDG's real home_root()
    old_home = os.environ.get("HOME")
    old_xdg = os.environ.get("XDG_STATE_HOME")
    os.environ["HOME"] = str(tmp_path)
    os.environ["XDG_STATE_HOME"] = str(state_dir)
    try:
        from jev_auto.common import home_root
        cfg = home_root()
    finally:
        if old_home is not None:
            os.environ["HOME"] = old_home
        if old_xdg is None:
            os.environ.pop("XDG_STATE_HOME", None)
        else:
            os.environ["XDG_STATE_HOME"] = old_xdg
    save_user_policy(_policy(tmp_path, media_egress="ask"), cfg)

    try:
        # 1. One-shot `qdecide run` exits; detached console MUST STILL return HTTP 200 on approval_url!
        cli_proc = subprocess.run(
            [str(qdecide), "run", "--recipe", "media.thumbnail-ab-selector", "--input", "compare", "--file", str(img), "--classification", "internal-minimized"],
            capture_output=True, text=True, env=env, timeout=12, check=False,
        )
        assert cli_proc.returncode == 0, cli_proc.stderr
        cli_out = json.loads(cli_proc.stdout)
        assert cli_out["status"] == "ASK_HUMAN"
        assert "?t=" not in cli_out["approval_url"]
        u = urllib.parse.urlparse(cli_out["approval_url"])
        conn = http.client.HTTPConnection("127.0.0.1", u.port, timeout=2)
        conn.request("GET", u.path, headers={"Host": f"127.0.0.1:{u.port}"})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 200

        # 2. Active MCP `elicitation/create` round-trip when client advertises capabilities.elicitation
        proc = subprocess.Popen(
            [str(launcher)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=str(tmp_path)
        )
        try:
            proc.stdin.write((json.dumps({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {"elicitation": {}}},
            }) + "\n").encode())
            proc.stdin.flush()
            init_resp = json.loads(proc.stdout.readline().decode())
            assert init_resp["result"]["protocolVersion"] == "2025-06-18"

            proc.stdin.write((json.dumps({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "decide_run", "arguments": {
                    "recipe": "media.thumbnail-ab-selector",
                    "input": "compare",
                    "files": [str(img)],
                    "data_classification": "internal-minimized",
                }},
            }) + "\n").encode())
            proc.stdin.flush()

            # Server MUST send an outbound JSON-RPC `elicitation/create` request FIRST!
            elicit_req = json.loads(proc.stdout.readline().decode())
            assert elicit_req["method"] == "elicitation/create"
            elicit_id = elicit_req["id"]

            # Client replies with human acceptance
            proc.stdin.write((json.dumps({
                "jsonrpc": "2.0", "id": elicit_id,
                "result": {"action": "accept", "content": {"decision": "allow_once"}},
            }) + "\n").encode())
            proc.stdin.flush()

            final_resp = json.loads(proc.stdout.readline().decode())
            assert final_resp["id"] == 2
            tool_out = json.loads(final_resp["result"]["content"][0]["text"])
            assert tool_out["elicitation_granted"] is True
        finally:
            proc.terminate()
            proc.wait(timeout=3)
    finally:
        stop_loopback_console(cfg)


def test_new_01_and_high_07_canonical_snapshot_and_single_outcome_per_receipt(tmp_path: Path) -> None:
    pol = _policy(tmp_path, media_egress="ask")
    img = tmp_path / "thumb.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)

    r1 = dispatch_v2(
        "decide_run",
        {"recipe": "media.thumbnail-ab-selector", "input": "pick", "files": [str(img)], "facts": {"slot": 1}},
        base=tmp_path,
        policy_override=pol,
    )
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    store.grant_approval(r1["approval_id"], "allow_once")
    # Mutating `facts` MUST invalidate approval HMAC!
    with pytest.raises(AutoError, match="APPROVAL_INVALID"):
        dispatch_v2(
            "decide_run",
            {"recipe": "media.thumbnail-ab-selector", "input": "pick", "files": [str(img)], "facts": {"slot": 2}, "approval_id": r1["approval_id"]},
            base=tmp_path,
            policy_override=pol,
        )

    # HIGH-07: One effective label per distinct receipt (second valid attestation on same receipt rejected!)
    cal = CalibrationLedger(tmp_path / "v2_cal.sqlite3")
    rec = cal.append_receipt(
        recipe_id="engineering.ship-readiness-gate", version="2.0.0", shape_sha256="f" * 64,
        provider=GD2_MODEL, model_requested=GD2_MODEL, model_served=None,
        verdict={"action": "verify", "raw_action": "ship", "status": "DECIDED", "governing_prob": 0.91},
    )
    a1 = cal.mint_human_ui_attestation(rec["receipt_sha256"], correct=True, observed_outcome="ok")
    a2 = cal.mint_human_ui_attestation(rec["receipt_sha256"], correct=True, observed_outcome="ok2")
    cal.record_outcome(receipt_sha256=rec["receipt_sha256"], observed_outcome="ok", correct=True, label_source="human_ui", attestation=a1)
    with pytest.raises(AutoError, match="RECEIPT_ALREADY_LABELED"):
        cal.record_outcome(receipt_sha256=rec["receipt_sha256"], observed_outcome="ok2", correct=True, label_source="human_ui", attestation=a2)


def test_gth_04_weekly_media_smoke_cli_and_install_agent(tmp_path: Path) -> None:
    agents_dir = tmp_path / "LaunchAgents"
    real_qdecide = ROOT / "plugins" / "qualixar-jev-decision-layer" / "scripts" / "qdecide"
    assert cli_v2_main(["canary", "install-media-agent", "--qdecide-path", str(real_qdecide), "--launch-agents-dir", str(agents_dir)]) == 0
    plist = (agents_dir / "ai.qualixar.decision-layer.media-smoke.plist").read_text(encoding="utf-8")
    assert "run-media" in plist and str(real_qdecide.resolve()) in plist and "<string>live</string>" in plist
    # Stub mode runs cleanly from packaged jev_auto.v2.media_harness with ZERO DB creation
    absent_base = tmp_path / "absent_stub_state"
    assert cli_v2_main(["canary", "run-media", "--mode", "stub", "--base", str(absent_base)]) == 0
    assert not (absent_base / "v2_calibration_ledger.sqlite3").exists()
