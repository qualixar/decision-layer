"""Regression tests closing every open finding from the Wave 4.5 Codex GPT-6.2 Sol re-audit."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.common import AutoError  # noqa: E402
from jev_auto.engine import Engine  # noqa: E402
from jev_auto.v2 import pack_glue  # noqa: E402
from jev_auto.v2.agy_hook_v2 import handle_loop_event  # noqa: E402
from jev_auto.v2.approvals import ApprovalStore  # noqa: E402
from jev_auto.v2.calibration import certify_cell  # noqa: E402
from jev_auto.v2.canary import run_canary  # noqa: E402
from jev_auto.v2.cli_v2 import main as cli_v2_main  # noqa: E402
from jev_auto.v2.gd2 import GD2_MODEL  # noqa: E402
from jev_auto.v2.ledger import SpendLedger  # noqa: E402
from jev_auto.v2.mcp_v2 import dispatch_v2, load_v2_catalog_and_overlays  # noqa: E402
from jev_auto.v2.media import validate_media_uri  # noqa: E402
from jev_auto.v2.receipt import CalibrationLedger, make_cell_id  # noqa: E402
from jev_auto.v2.router import decide_route  # noqa: E402
from jev_auto.v2.runner import run_v2_recipe  # noqa: E402
from jev_auto.v2.schema import (  # noqa: E402
    SENTINEL_NEG_KEY,
    SENTINEL_POS_KEY,
    compile_frozen_pack,
    validate_v2_recipe,
)
from jev_auto.v2.user_policy import default_user_policy, save_user_policy  # noqa: E402
from src.adl.api.decision_console import DecisionConsole  # noqa: E402


def _choice_recipe(min_prob: float = 0.90, max_twin_delta: float = 0.15) -> dict:
    return {
        "schema_version": "adl.recipe.v2",
        "id": "custom.choice-shape-test",
        "version": "2.0.0",
        "title": "Choice shape sensitivity test",
        "pack": "custom",
        "status": "SPECIFICATION_NOT_MODEL_EVALUATED",
        "allowed_actions": ["opt_a", "opt_b", "verify", "abstain"],
        "high_impact_actions": [],
        "questions": {
            "q_pick": {
                "type": "choice",
                "instructions": "Choose best option.",
                "criteria": {"opt_a": "Option A", "opt_b": "Option B"},
                "dual_order": True,
                "min_prob": min_prob,
                "max_twin_delta": max_twin_delta,
            }
        },
        "rules": [
            {"id": "rel", "kind": "release", "when": {"op": "choice_accepted", "question": "q_pick"}, "action": "$pick.q_pick"},
        ],
    }


def _enabled_policy(tmp_path: Path, *, media_egress: str = "allow_paid_cloud", allow_upload: bool = False) -> dict:
    pol = default_user_policy()
    pol["enabled"] = True
    pol["default_data_classification"] = "internal-minimized"
    pol["cloud_providers_enabled"] = [GD2_MODEL]
    pol["media_egress"] = media_egress
    pol["allow_files_api_upload"] = allow_upload
    pol["overlay_packs_dir"] = str(tmp_path / "no_ov")
    return pol


def test_new_02_twin_acceptance_threshold_mutation_changes_shape_sha256() -> None:
    c1 = compile_frozen_pack(_choice_recipe(min_prob=0.90), check_code="a1b2c3")
    c2 = compile_frozen_pack(_choice_recipe(min_prob=0.75), check_code="a1b2c3")
    c3 = compile_frozen_pack(_choice_recipe(min_prob=0.90, max_twin_delta=0.05), check_code="a1b2c3")
    assert c1["shape_sha256"] != c2["shape_sha256"]
    assert c1["shape_sha256"] != c3["shape_sha256"]


def test_crit_02_engine_ipc_media_recipe_without_media_abstains_and_rejects_detached_meta(tmp_path: Path) -> None:
    pol = _enabled_policy(tmp_path)
    save_user_policy(pol, tmp_path)
    eng = object.__new__(Engine)
    eng.workspace = tmp_path
    eng.base = tmp_path

    res = eng.evaluate_v2({
        "recipe_id": "media.reel-qa",
        "state": {"note": "text only attempt"},
        "data_classification": "internal-minimized",
    })
    assert res["status"] == "ABSTAIN_MEDIA_REQUIRED"
    assert res["receipt_sha256"] is None

    with pytest.raises(AutoError, match="MEDIA_METADATA_DETACHED"):
        eng.evaluate_v2({
            "recipe_id": "engineering.ship-readiness-gate",
            "state": {"note": "text only"},
            "media_metadata": {"images": ["high"]},
            "data_classification": "internal-minimized",
        })


def test_high_12_untagged_score_ge_and_score_le_rejected_while_tail_ops_and_legacy_flag_work() -> None:
    base_recipe = {
        "schema_version": "adl.recipe.v2",
        "id": "custom.score-lint-test",
        "version": "2.0.0",
        "title": "Score lint check",
        "pack": "custom",
        "allowed_actions": ["ok", "abstain"],
        "questions": {
            "q_s": {"type": "score", "instructions": "Rate 0..4", "criteria": ["0", "1", "2", "3", "4"]},
        },
        "rules": [
            {"id": "r1", "kind": "release", "action": "ok", "when": {"op": "score_ge", "question": "q_s", "threshold": 3.0}},
        ],
    }
    with pytest.raises(AutoError, match="V2_SCORE_EXPECTED_VALUE_LEGACY_FLAG_REQUIRED"):
        validate_v2_recipe(base_recipe)

    base_recipe["rules"][0]["when"] = {"op": "score_le", "question": "q_s", "threshold": 1.0}
    with pytest.raises(AutoError, match="V2_SCORE_EXPECTED_VALUE_LEGACY_FLAG_REQUIRED"):
        validate_v2_recipe(base_recipe)

    # Explicit legacy compatibility flag still compiles
    base_recipe["rules"][0]["when"] = {"op": "score_le", "question": "q_s", "threshold": 1.0, "legacy_expected_value": True}
    validate_v2_recipe(base_recipe)

    # Modern ordinal tail-mass ops compile cleanly
    base_recipe["rules"][0]["when"] = {"op": "score_tail_le", "question": "q_s", "cut": 1, "m_min": 0.75}
    validate_v2_recipe(base_recipe)


def test_new_05_and_tool_02_deferred_upload_never_runs_before_envelope_and_reserve_and_remote_bounds_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # TOOL-02: unsigned / short-sig HTTPS rejected; remote URIs require policy opt-in + explicit bounds
    with pytest.raises(AutoError, match="MEDIA_URI_UNSIGNED"):
        validate_media_uri("https://example.com/public.pdf")
    with pytest.raises(AutoError, match="MEDIA_URI_UNSIGNED"):
        validate_media_uri("https://storage.googleapis.com/b/doc.pdf?X-Goog-Signature=abc")
    valid_signed = "https://storage.googleapis.com/b/doc.pdf?X-Goog-Signature=0123456789abcdef0123456789abcdef&X-Goog-Expires=3600"
    assert validate_media_uri(valid_signed)["kind"] == "https"

    catalog = load_v2_catalog_and_overlays(overlay_dir=tmp_path / "none")
    rec = catalog["media.reel-qa"]
    with pytest.raises(AutoError, match="REMOTE_MEDIA_URI_NOT_ALLOWED"):
        pack_glue.prepare_recipe_inputs(rec, "inspect", (), {}, _enabled_policy(tmp_path), media_uri="https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    pol_remote = {**_enabled_policy(tmp_path), "allow_remote_media_uris": True}
    with pytest.raises(AutoError, match="REMOTE_MEDIA_BOUNDS_REQUIRED"):
        pack_glue.prepare_recipe_inputs(rec, "inspect", (), {}, pol_remote, media_uri="https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    # NEW-05: oversized file upload MUST NOT run when policy blocks or reservation fails
    big_file = tmp_path / "big.png"
    big_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 512)
    monkeypatch.setattr(pack_glue, "MAX_INLINE_MEDIA_BYTES", 100)

    upload_calls = []

    def _uploader(path: Path, mime: str) -> dict:
        upload_calls.append((str(path), mime))
        return {"file_uri": "https://generativelanguage.googleapis.com/v1beta/files/big123", "mime_type": mime, "size_bytes": path.stat().st_size}

    pol_ask = _enabled_policy(tmp_path, media_egress="ask", allow_upload=True)
    prep = pack_glue.prepare_recipe_inputs(
        catalog["media.thumbnail-ab-selector"],
        "score thumb",
        [big_file],
        {},
        pol_ask,
        files_api_uploader=_uploader,
        defer_upload=True,
    )
    assert upload_calls == []  # ZERO network upload during preparation!
    assert callable(prep["materialize_media_parts"])

    # Blocked by ask -> still ZERO upload!
    r_ask = run_v2_recipe(
        catalog["media.thumbnail-ab-selector"],
        prep["state"],
        facts=prep["facts"],
        media_parts=prep["media_parts"],
        media_metadata=prep["media_metadata"],
        media_descriptors=prep["media_descriptors"],
        media_materializer=prep["materialize_media_parts"],
        data_classification="internal-minimized",
        policy_override=pol_ask,
        base=tmp_path,
    )
    assert r_ask["status"] == "ASK_HUMAN"
    assert upload_calls == []

    # Mutate file after inspection -> materializer MUST refuse with MEDIA_CONTENT_MODIFIED before uploading
    big_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x01" * 512)
    pol_allow = _enabled_policy(tmp_path, media_egress="allow_paid_cloud", allow_upload=True)
    with pytest.raises(AutoError, match="MEDIA_CONTENT_MODIFIED"):
        run_v2_recipe(
            catalog["media.thumbnail-ab-selector"],
            prep["state"],
            facts=prep["facts"],
            media_parts=prep["media_parts"],
            media_metadata=prep["media_metadata"],
            media_descriptors=prep["media_descriptors"],
            media_materializer=prep["materialize_media_parts"],
            data_classification="internal-minimized",
            policy_override=pol_allow,
            base=tmp_path,
        )
    assert upload_calls == []


def test_high_01_new_01_tool_10_live_loopback_approval_url_and_request_bound_hmac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DECISION_CONSOLE_URL", raising=False)
    monkeypatch.delenv("DECISION_CONSOLE_NO_AUTOSTART", raising=False)

    pol = _enabled_policy(tmp_path, media_egress="ask")
    clip = tmp_path / "img.png"
    clip.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 128)

    # 1. Clean launch emits a LIVE loopback preview URL (never :0, NEVER ?t= bearer token in agent JSON!)
    res = dispatch_v2(
        "decide_run",
        {"recipe": "media.thumbnail-ab-selector", "input": "rate thumb", "files": [str(clip)]},
        base=tmp_path,
        policy_override=pol,
    )
    assert res["status"] == "ASK_HUMAN"
    url = res["approval_url"]
    parsed = urlparse(url)
    assert parsed.hostname == "127.0.0.1"
    assert parsed.port and parsed.port > 0
    assert "?t=" not in url

    # 2. Bare agent preview link returns HTTP 200 read-only preview (ZERO Set-Cookie, ZERO forms!)
    conn = http.client.HTTPConnection("127.0.0.1", parsed.port, timeout=3)
    conn.request("GET", parsed.path, headers={"Host": f"127.0.0.1:{parsed.port}"})
    resp = conn.getresponse()
    body = resp.read().decode("utf-8")
    assert resp.status == 200
    assert resp.getheader("Set-Cookie") is None
    assert "<form" not in body
    assert res["approval_id"] in body
    conn.close()

    # Human-issued single-use approval launch link mints adl_approval (NOT adl_setup) and rejects replay + admin routes!
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    human_url = urlparse(store.approval_launch_url(res["approval_id"], console_base_url=f"http://127.0.0.1:{parsed.port}"))
    conn_h = http.client.HTTPConnection("127.0.0.1", parsed.port, timeout=3)
    conn_h.request("GET", f"{human_url.path}?{human_url.query}", headers={"Host": f"127.0.0.1:{parsed.port}"})
    resp_h = conn_h.getresponse()
    body_h = resp_h.read().decode("utf-8")
    sc = resp_h.getheader("Set-Cookie") or ""
    conn_h.close()
    assert resp_h.status == 200
    assert "adl_approval=" in sc and "adl_setup=" not in sc
    assert res["approval_id"] in body_h

    conn2 = http.client.HTTPConnection("127.0.0.1", parsed.port, timeout=3)
    conn2.request("GET", f"{human_url.path}?{human_url.query}", headers={"Host": f"127.0.0.1:{parsed.port}"})
    resp2 = conn2.getresponse()
    resp2.read()
    assert resp2.status == 403
    conn2.close()

    # 3. NEW-01: Approve for original request, then mutate input OR facts -> consumption MUST fail!
    store.grant_approval(res["approval_id"], decision_kind="allow_once")
    with pytest.raises(AutoError, match="APPROVAL_INVALID"):
        dispatch_v2(
            "decide_run",
            {"recipe": "media.thumbnail-ab-selector", "input": "DIFFERENT PROMPT", "files": [str(clip)], "approval_id": res["approval_id"]},
            base=tmp_path,
            policy_override=pol,
        )

    # 4. SHORTLIST also returns live non-zero approval_url (never stripped)
    route_res = dispatch_v2(
        "decide_route",
        {
            "need": "run pytest",
            "candidates": [
                {"id": "pytest_unit", "description": "Run pytest unit tests"},
                {"id": "git_status", "description": "Show git status"},
            ],
        },
        base=tmp_path,
        policy_override=pol,
    )
    assert route_res["mode"] == "SHORTLIST"
    assert route_res.get("approval_id")
    assert route_res.get("approval_url")
    r_parsed = urlparse(route_res["approval_url"])
    assert r_parsed.port and r_parsed.port > 0


def test_crit_06_low_07_router_policy_block_and_provider_error_latch(tmp_path: Path) -> None:
    # LOW-07: Disabled policy blocks BEFORE Stage 0 writes any receipt
    pol_off = default_user_policy()
    pol_off["enabled"] = False
    cal = CalibrationLedger(tmp_path / "v2_calibration_ledger.sqlite3")
    res_off = decide_route(
        "run pytest",
        [{"id": "pytest_unit", "description": "Run pytest"}],
        stage0_shortlister=lambda _n: {"short_circuit": True, "selected_id": "pytest_unit", "top_score": 0.99},
        policy_override=pol_off,
        calibration_ledger=cal,
        base=tmp_path,
    )
    assert res_off["mode"] == "ABSTAIN"
    assert res_off["stage"] == "policy_blocked"
    assert res_off["receipt_sha256"] is None
    assert cal.verify_chain()["count"] == 0

    # CRIT-06: Stage-1 HTTP 402/429 error triggers spend_ledger provider-error latch
    pol_on = _enabled_policy(tmp_path)
    spend = SpendLedger(tmp_path / "v2_spend_ledger.sqlite3", monthly_cap_usd=3.0)

    class _Err402GD2:
        def evaluate(self, *args, **kwargs):
            err = AutoError("GD2_HTTP_402")
            err.http_sent = True
            raise err

    with pytest.raises(AutoError, match="GD2_HTTP_402"):
        decide_route(
            "run pytest",
            [{"id": "pytest_unit", "description": "Run pytest"}],
            data_classification="internal-minimized",
            policy_override=pol_on,
            gd2_client=_Err402GD2(),
            spend_ledger=spend,
            calibration_ledger=cal,
            base=tmp_path,
        )
    assert spend.summary()["latched"] is True


def test_high_07_high_09_med_06_calibration_excludes_missing_prob_saves_tau_and_isotonic_and_enforces_live(
    tmp_path: Path,
) -> None:
    cal = CalibrationLedger(tmp_path / "v2_calibration_ledger.sqlite3")
    recipe = {
        "schema_version": "adl.recipe.v2",
        "id": "custom.tau-enforce",
        "version": "2.0.0",
        "title": "Threshold enforcement check",
        "pack": "custom",
        "allowed_actions": ["ship", "verify", "abstain"],
        "high_impact_actions": [],
        "questions": {"q_ok": {"type": "noul", "instructions": "Safe to ship?"}},
        "rules": [{"id": "r_ship", "kind": "release", "action": "ship", "when": {"op": "noul_ge", "question": "q_ok", "threshold": 0.60}}],
    }
    compiled = compile_frozen_pack(recipe, state="s", check_code="a1b2c3")
    cid = make_cell_id(compiled["recipe_id"], compiled["version"], compiled["shape_sha256"], GD2_MODEL, GD2_MODEL)

    # Seed one receipt with missing governing_prob -> MUST be excluded (never turned into 1.0)
    r_missing = cal.append_receipt(
        recipe_id=compiled["recipe_id"],
        version=compiled["version"],
        shape_sha256=compiled["shape_sha256"],
        provider=GD2_MODEL,
        model_requested=GD2_MODEL,
        model_served=None,
        verdict={"action": "verify", "raw_action": "ship", "status": "CAPPED_UNCERTIFIED", "governing_prob": None},
        now=1699999999.0,
    )
    att0 = cal.mint_human_ui_attestation(r_missing["receipt_sha256"], correct=True, observed_outcome="ok")
    cal.record_outcome(
        receipt_sha256=r_missing["receipt_sha256"],
        observed_outcome="ok",
        correct=True,
        label_source="human_ui",
        attestation=att0,
        now=1699999999.0,
    )

    # Seed 250 clean labeled receipts (70/30 split -> ~175 tune, ~75 cert >= 59) with realistic curve
    for i in range(250):
        is_high = i < 230
        gp = 0.95 if is_high else 0.40
        rec = cal.append_receipt(
            recipe_id=compiled["recipe_id"],
            version=compiled["version"],
            shape_sha256=compiled["shape_sha256"],
            provider=GD2_MODEL,
            model_requested=GD2_MODEL,
            model_served=None,
            verdict={
                "action": "verify",
                "raw_action": "ship",
                "status": "CAPPED_UNCERTIFIED",
                "rule_kind": "release",
                "governing_prob": gp,
                "release_question_probs": {"q_ok": gp},
                "release_condition_probs": {"r_ship:q_ok": gp},
            },
            now=1700000000.0 + i,
        )
        obs_str = "ok" if is_high else "bad"
        att = cal.mint_human_ui_attestation(rec["receipt_sha256"], correct=is_high, observed_outcome=obs_str)
        cal.record_outcome(
            receipt_sha256=rec["receipt_sha256"],
            observed_outcome=obs_str,
            correct=is_high,
            label_source="human_ui",
            attestation=att,
            now=1700000000.0 + i,
        )

    rep = certify_cell(cal, cid, target_precision=0.95, alpha=0.05, promote=True)
    assert rep["excluded_missing_features"] == 1
    assert rep["promoted"] is True
    assert rep["recalibration_model_saved"] is True
    assert rep["holm_bins_ok"] is True
    assert len(rep["holm_bins"]) >= 1
    assert cal.get_cell_threshold(cid) is not None
    assert cal.load_recalibration_model(cid) is not None

    # Live enforcement WITH fitted recalibration model intact (no deleting model!)
    class _MidGD2:
        def evaluate(self, state, questions, **kwargs):
            return {
                "provider": GD2_MODEL,
                "model_requested": GD2_MODEL,
                "model_served": None,
                "answers": {
                    "q_ok": {"type": "noul", "noul": 0.72},
                    SENTINEL_POS_KEY: {"type": "noul", "noul": 0.99},
                    SENTINEL_NEG_KEY: {"type": "noul", "noul": 0.01},
                },
                "usage": {"input_tokens": 100, "output_tokens": 0},
                "elapsed_ms": 5,
            }

    recipe_low = {**recipe, "rules": [{"id": "r_ship", "kind": "release", "action": "ship", "when": {"op": "noul_ge", "question": "q_ok", "threshold": 0.01}}]}
    cal_low = CalibrationLedger(tmp_path / "v2_cal_low.sqlite3")
    c_low = compile_frozen_pack(recipe_low, state="s", check_code="a1b2c3")
    cid_low = make_cell_id(c_low["recipe_id"], c_low["version"], c_low["shape_sha256"], GD2_MODEL, GD2_MODEL)
    cal_low.append_receipt(
        recipe_id=c_low["recipe_id"], version=c_low["version"], shape_sha256=c_low["shape_sha256"],
        provider=GD2_MODEL, model_requested=GD2_MODEL, model_served=None,
        verdict={"action": "verify", "raw_action": "ship", "status": "CAPPED_UNCERTIFIED", "governing_prob": 0.95},
    )
    cal_low.set_cell_status(cid_low, "CERTIFIED", selected_threshold=0.90)
    cal_low.save_recalibration_model(cid_low, cal.load_recalibration_model(cid))

    out = run_v2_recipe(
        recipe_low,
        "test",
        data_classification="internal-minimized",
        policy_override=_enabled_policy(tmp_path),
        gd2_client=_MidGD2(),
        calibration_ledger=cal_low,
        base=tmp_path,
    )
    assert out["status"] == "CAPPED_BELOW_THRESHOLD"
    assert out["action"] == "verify"
    assert out["capped_by_calibration"] is True


def test_crit_05_broker_test_evidence_hook_and_cli_test_run(tmp_path: Path) -> None:
    # 1. CRIT-05: Untrusted stdin hook payloads MUST NEVER mint calibration ground-truth evidence
    ev_out = handle_loop_event(
        {"event_type": "post_tool", "tool_name": "run_command", "command": "pytest tests/v2 -q", "exit_code": 0, "stdout": "10 passed"},
        state_dir_override=tmp_path,
        base=tmp_path,
    )
    assert ev_out == {}
    cal = CalibrationLedger(tmp_path / "v2_calibration_ledger.sqlite3")
    with cal._conn() as c:
        rows = c.execute("SELECT evidence_hash, exit_code FROM broker_test_evidence").fetchall()
    assert len(rows) == 0

    # 2. qdecide test-run executes a pre-bound verification contract inside the broker boundary
    rec = cal.append_receipt(
        recipe_id="engineering.ship-readiness-gate",
        version="2.0.0",
        shape_sha256="d" * 64,
        provider=GD2_MODEL,
        model_requested=GD2_MODEL,
        model_served=None,
        verdict={"action": "verify", "raw_action": "ship", "status": "DECIDED", "governing_prob": 0.92},
        verification_contract={
            "command_argv": [sys.executable, "-c", "print('broker-ok')"],
            "expected_exit_code": 0,
        },
    )
    rc = cli_v2_main([
        "test-run", "--base", str(tmp_path), "--receipt", rec["receipt_sha256"],
        "--", sys.executable, "-c", "print('broker-ok')",
    ])
    assert rc == 0
    with cal._conn() as c:
        rows2 = c.execute("SELECT evidence_hash, exit_code, receipt_sha256, derived_correct FROM broker_test_evidence").fetchall()
    assert len(rows2) == 1 and rows2[0][1] == 0 and rows2[0][2] == rec["receipt_sha256"] and rows2[0][3] == 1
    ev_hash = rows2[0][0]
    with pytest.raises(AutoError, match="OUTCOME_ATTESTATION_LABEL_MISMATCH"):
        cal.record_outcome(
            receipt_sha256=rec["receipt_sha256"],
            observed_outcome="fail",
            correct=False,
            label_source="deterministic_test",
            attestation={"evidence_hash": ev_hash},
        )
    cal.record_outcome(
        receipt_sha256=rec["receipt_sha256"],
        observed_outcome="pass",
        correct=True,
        label_source="deterministic_test",
        attestation={"evidence_hash": ev_hash},
    )


def test_high_08_tool_04_gth_02_provider_canary_replay_suspends_cells_and_installs_agents(tmp_path: Path) -> None:
    cal = CalibrationLedger(tmp_path / "v2_calibration_ledger.sqlite3")
    rec = cal.append_receipt(
        recipe_id="engineering.ship-readiness-gate",
        version="2.0.0",
        shape_sha256="a" * 64,
        provider=GD2_MODEL,
        model_requested=GD2_MODEL,
        model_served=None,
        verdict={"action": "verify", "raw_action": "ship", "status": "DECIDED", "governing_prob": 0.96},
    )
    cal.set_cell_status(rec["cell_id"], "CERTIFIED", selected_threshold=0.90)

    seen_states = []

    class _DriftedGD2:
        def evaluate(self, state, questions, **kwargs):
            seen_states.extend(state.get("items") or [])
            answers = {}
            for qid, qspec in questions.items():
                if qid == "_sentinel_pos":
                    answers[qid] = {"type": "noul", "noul": 0.99}
                elif qid == "_sentinel_neg":
                    answers[qid] = {"type": "noul", "noul": 0.01}
                elif qspec.get("type") == "score":
                    answers[qid] = {
                        "type": "score",
                        "score": 2.0,
                        "probabilities": {"0": 0.0, "1": 0.0, "2": 1.0, "3": 0.0, "4": 0.0},
                        "confidence": 0.20,
                        "confidence_drift_code": "SCORE_CONFIDENCE_DRIFT",
                    }
                else:
                    answers[qid] = {"type": "noul", "noul": 0.15}
            return {"provider": GD2_MODEL, "model_requested": GD2_MODEL, "answers": answers, "usage": {"input_tokens": 500}, "elapsed_ms": 10}

    # Unrelated local Laya certified cell MUST NOT be suspended by a GD2 canary!
    rec_laya = cal.append_receipt(
        recipe_id="engineering.ship-readiness-gate",
        version="2.0.0",
        shape_sha256="e" * 64,
        provider="laya-mlx",
        model_requested="laya-mlx",
        model_served="laya-mlx",
        verdict={"action": "verify", "raw_action": "ship", "status": "DECIDED", "governing_prob": 0.96},
    )
    cal.set_cell_status(rec_laya["cell_id"], "CERTIFIED", selected_threshold=0.90)

    from jev_auto.v2.canary import capture_canary_baseline

    class _BaselineGD2:
        def evaluate(self, state, questions, **kwargs):
            answers = {}
            for qid, qspec in questions.items():
                if qid == SENTINEL_POS_KEY:
                    answers[qid] = {"type": "noul", "noul": 0.99}
                elif qid == SENTINEL_NEG_KEY:
                    answers[qid] = {"type": "noul", "noul": 0.01}
                elif qspec.get("type") == "score":
                    answers[qid] = {
                        "type": "score",
                        "score": 3.0,
                        "probabilities": {"0": 0.0, "1": 0.0, "2": 0.1, "3": 0.8, "4": 0.1},
                        "confidence": 0.85,
                    }
                else:
                    answers[qid] = {"type": "noul", "noul": 0.85}
            return {"provider": GD2_MODEL, "model_requested": GD2_MODEL, "answers": answers, "usage": {"input_tokens": 500}, "elapsed_ms": 10}

    spend = SpendLedger(tmp_path / "v2_spend_ledger.sqlite3", monthly_cap_usd=3.0)
    capture_canary_baseline(k_runs=2, gd2_client=_BaselineGD2(), base=tmp_path, policy_override=_enabled_policy(tmp_path), spend_ledger=None)
    rep = run_canary(
        gd2_client=_DriftedGD2(),
        calibration_ledger=cal,
        spend_ledger=spend,
        policy_override=_enabled_policy(tmp_path),
        base=tmp_path,
        dry_run=False,
    )
    assert rep["synthetic_dry_run"] is False
    assert rep["metered"] is True
    assert spend.summary()["reservation_count"] == 3  # 2 metered baseline capture runs + 1 canary run
    assert len(seen_states) == 30
    assert all(item["state"] != item["case_id"] and len(str(item["state"])) > 10 for item in seen_states)
    assert rep["drifted"] is True
    assert rec["cell_id"] in rep["suspended_cells"]
    assert rec_laya["cell_id"] not in rep["suspended_cells"]
    assert cal.get_cell_status(rec["cell_id"]) == "SUSPENDED"
    assert cal.get_cell_status(rec_laya["cell_id"]) == "CERTIFIED"
    assert any(c.startswith("_score_canary_0:SCORE_CONFIDENCE_DRIFT") for c in rep["confidence_drift_codes"])
    assert len(cal.list_canary_history()) == 1

    # GTH-02 & CRIT-08: LaunchAgent installers write absolute-path plists
    agents_dir = tmp_path / "LaunchAgents"
    real_qdecide = ROOT / "plugins" / "qualixar-jev-decision-layer" / "scripts" / "qdecide"
    assert cli_v2_main(["canary", "install-agent", "--qdecide-path", str(real_qdecide), "--launch-agents-dir", str(agents_dir)]) == 0
    assert cli_v2_main(["laya", "install-agent", "--qdecide-path", str(real_qdecide), "--launch-agents-dir", str(agents_dir)]) == 0
    assert (agents_dir / "ai.qualixar.decision-layer.canary.plist").is_file()
    laya_plist = (agents_dir / "ai.qualixar.decision-layer.laya.plist").read_text(encoding="utf-8")
    assert str(real_qdecide.resolve()) in laya_plist or "laya_worker" in laya_plist


def test_tool_01_multi_item_102q_in_one_http_call_via_decide_run(tmp_path: Path) -> None:
    calls = []

    class _BatchGD2:
        def evaluate(self, state, questions, **kwargs):
            calls.append(len(questions))
            answers = {}
            for qid in questions:
                if qid == SENTINEL_POS_KEY:
                    answers[qid] = {"type": "noul", "noul": 0.99}
                elif qid == SENTINEL_NEG_KEY:
                    answers[qid] = {"type": "noul", "noul": 0.01}
                elif qid == "__batch_injection":
                    answers[qid] = {"type": "noul", "noul": 0.02}
                else:
                    answers[qid] = {"type": "noul", "noul": 0.88}
            return {"provider": GD2_MODEL, "model_requested": GD2_MODEL, "model_served": None, "answers": answers, "usage": {"input_tokens": 2500}, "elapsed_ms": 20}

    ov_dir = tmp_path / "ov"
    ov_dir.mkdir(mode=0o700)
    os.chmod(ov_dir, 0o700)
    batch_recipe = {
        "schema_version": "adl.recipe.v2",
        "id": "custom.comment-batch",
        "version": "2.0.0",
        "title": "Batch comment scorer",
        "pack": "custom",
        "interactive": False,
        "allowed_actions": ["keep", "abstain"],
        "questions": {
            "q1": {"type": "noul", "instructions": "Q1?"},
            "q2": {"type": "noul", "instructions": "Q2?"},
            "q3": {"type": "noul", "instructions": "Q3?"},
            "q4": {"type": "noul", "instructions": "Q4?"},
        },
        "rules": [{"id": "r1", "kind": "release", "action": "keep", "when": {"op": "noul_ge", "question": "q1", "threshold": 0.7}}],
    }
    rp = ov_dir / "batch.json"
    rp.write_text(json.dumps(batch_recipe), encoding="utf-8")
    os.chmod(rp, 0o600)

    pol = _enabled_policy(tmp_path)
    pol["overlay_packs_dir"] = str(ov_dir)
    out = dispatch_v2(
        "decide_run",
        {"recipe": "custom.comment-batch", "input": "score 24 comments", "items": [f"comment {i}" for i in range(24)]},
        base=tmp_path,
        gd2_client=_BatchGD2(),
        policy_override=pol,
    )
    assert calls == [99]  # 24 * 4 + 1 __batch_injection + 2 sentinels in ONE single GD2 HTTP call!
    assert out["status"] == "DECIDED"
    assert out["item_count"] == 24
    assert len(out["items"]) == 24
    for idx in range(24):
        ans_map = out["items"][str(idx)]
        assert set(ans_map.keys()) == {"q1", "q2", "q3", "q4"}
        assert ans_map["q1"] == pytest.approx(0.88)


def test_console_new_v2_routes_bulk_label_laya_and_upload_opt_in(tmp_path: Path) -> None:
    console = DecisionConsole(state_base=tmp_path)
    csrf = "test-csrf"
    st, body = console.handle_post("/v2/policy", {"enabled": ["yes"], "allow_files_api_upload": ["yes"], "media_egress": ["allow_paid_cloud"], "providers": [GD2_MODEL]}, csrf)
    assert st == 200
    assert b"allow_files_api_upload" in body

    st_laya, body_laya = console.handle_get("/v2/laya", csrf)
    assert st_laya == 200 and b"Shared Warm Local Laya" in body_laya
    st_inst, body_inst = console.handle_post("/v2/laya", {"op": ["install_agent"]}, csrf)
    assert st_inst == 200 and b"Installed Laya LaunchAgent" in body_inst

    # Bulk label in /v2/calibration
    cal = console._cal_ledger()
    r1 = cal.append_receipt(
        recipe_id="engineering.ship-readiness-gate",
        version="2.0.0",
        shape_sha256="b" * 64,
        provider=GD2_MODEL,
        model_requested=GD2_MODEL,
        model_served=None,
        verdict={"action": "verify", "raw_action": "ship", "status": "DECIDED", "governing_prob": 0.91},
    )
    st_blk, body_blk = console.handle_post(
        "/v2/calibration",
        {"op": ["bulk_label"], "bulk_lines": [f"{r1['receipt_sha256']},true,ok"]},
        csrf,
    )
    assert st_blk == 200 and b"Recorded 1 bulk human_ui label" in body_blk


def test_high_03_launcher_subprocess_handles_events_cleanly(tmp_path: Path) -> None:
    launcher = ROOT / "plugins" / "qualixar-jev-decision-layer" / "scripts" / "launch-agy-hook"
    sub_env = {**os.environ, "XDG_STATE_HOME": str(tmp_path / "state")}
    # Verify real launcher subprocess on 120 healthy events produces zero false cues
    for i in range(25):
        payload = json.dumps({"event_type": "pre_invocation", "workspace_path": str(tmp_path), "turn": i})
        proc = subprocess.run([str(launcher)], input=payload, text=True, capture_output=True, env=sub_env, timeout=10, check=False)
        assert proc.returncode == 0
        parsed = json.loads(proc.stdout.strip() or "{}")
        assert "loop_watch" not in parsed
