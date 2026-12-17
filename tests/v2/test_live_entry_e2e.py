"""Live-entry and wiring tests: launcher tool surface, media forwarding, egress, label attestation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

PLUGIN = (
    Path(__file__).resolve().parents[2]
    / "plugins"
    / "qualixar-jev-decision-layer"
)
RUNTIME = PLUGIN / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.common import AutoError  # noqa: E402
from jev_auto.v2 import mcp_v2  # noqa: E402
from jev_auto.v2.ledger import SpendLedger, estimate_modality_tokens  # noqa: E402
from jev_auto.v2.mcp_v2 import V2_TOOL_NAMES, dispatch_v2  # noqa: E402
from jev_auto.v2.pack_glue import prepare_recipe_inputs  # noqa: E402
from jev_auto.v2.receipt import (  # noqa: E402
    DEFAULT_CAL_DB,
    LEGACY_CAL_DB,
    CalibrationLedger,
    resolve_cal_db_path,
)
from jev_auto.v2.user_policy import (  # noqa: E402
    check_cloud_egress,
    check_media_egress,
    default_user_policy,
)

LAUNCHER = PLUGIN / "scripts" / "launch-jev"
_MP4_HEAD = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
_PNG_HEAD = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24


class _StopCall(AutoError):
    """Raised by the stub after it has captured what the model would have received."""


class _CapturingGD2:
    def __init__(self) -> None:
        self.calls = 0
        self.media_parts: list[dict[str, Any]] | None = None

    def evaluate(self, state, questions, *, media_parts=None, allow_context=True):
        self.calls += 1
        self.media_parts = [dict(p) for p in media_parts] if media_parts else None
        raise _StopCall("E2E_STUB_STOP")


def _policy(*, media_egress: str = "allow_paid_cloud", providers=("gemini-decision-2",)) -> dict[str, Any]:
    pol = default_user_policy()
    pol["enabled"] = True
    pol["default_data_classification"] = "internal-minimized"
    pol["media_egress"] = media_egress
    pol["cloud_providers_enabled"] = list(providers)
    return pol


def _ledgers(tmp_path: Path) -> tuple[SpendLedger, CalibrationLedger]:
    return (
        SpendLedger(tmp_path / "spend.sqlite3", monthly_cap_usd=3.0),
        CalibrationLedger(tmp_path / "cal.sqlite3"),
    )


def _run(tmp_path: Path, args: dict[str, Any], *, policy: dict[str, Any], gd2) -> dict[str, Any]:
    spend, cal = _ledgers(tmp_path)
    return dispatch_v2(
        "decide_run",
        args,
        base=tmp_path,
        overlay_dir=tmp_path / "no_overlays",
        gd2_client=gd2,
        spend_ledger=spend,
        calibration_ledger=cal,
        policy_override=policy,
    )


def _rpc(profile: str | None) -> list[str]:
    env = dict(os.environ)
    env.pop("DECISION_LAYER_MCP_PROFILE", None)
    if profile is not None:
        env["DECISION_LAYER_MCP_PROFILE"] = profile
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    proc = subprocess.run(
        [str(LAUNCHER)],
        input="".join(json.dumps(line) + "\n" for line in lines),
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    for raw in proc.stdout.splitlines():
        reply = json.loads(raw)
        if reply.get("id") == 2:
            return [tool["name"] for tool in reply["result"]["tools"]]
    raise AssertionError(f"no tools/list reply; stderr={proc.stderr!r}")


# ----------------------------------------------------------------------- Live entry point


@pytest.mark.skipif(os.name == "nt", reason="POSIX launcher")
def test_launcher_serves_three_tools_by_default():
    assert _rpc(None) == list(V2_TOOL_NAMES) == ["decide_route", "decide_run", "decide_record"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX launcher")
def test_launcher_legacy_profile_serves_23_tools():
    names = _rpc("legacy")
    assert names[:3] == ["decide_route", "decide_run", "decide_record"]
    assert len(names) == 23
    assert sum(1 for n in names if n.startswith("jev_")) == 20


# ----------------------------------------------------------------------- Media forwarding


def test_decide_run_forwards_static_media_parts(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(_MP4_HEAD + b"x" * 2048)
    stub = _CapturingGD2()
    with pytest.raises(AutoError, match="E2E_STUB_STOP"):
        _run(
            tmp_path,
            {
                "recipe": "media.reel-qa",
                "input": {"title": "demo"},
                "files": [str(video)],
                "facts": {"duration_seconds": 20},
            },
            policy=_policy(),
            gd2=stub,
        )
    assert stub.calls == 1
    parts = stub.media_parts
    assert parts is not None and len(parts) == 2
    hook = parts[0]
    assert hook["type"] == "video"
    assert hook["mime_type"] == "video/mp4"
    assert hook["data"]  # inline base64, never a local path
    assert "uri" not in hook and "path" not in hook
    assert {k: hook["processing"][k] for k in ("type", "start_offset", "end_offset", "fps")} == {
        "type": "static",
        "start_offset": "0s",
        "end_offset": "3s",
        "fps": 8,
    }
    assert parts[1]["processing"]["start_offset"] == "3s"
    assert parts[1]["processing"]["fps"] == 1


def test_media_metadata_reaches_the_runner_and_reserves_tokens(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(_MP4_HEAD + b"x" * 2048)
    seen: dict[str, Any] = {}

    def fake_run(recipe, state, **kwargs):
        seen.update(kwargs)
        return {"recipe_id": recipe["id"], "status": "OK", "action": "verify", "raw_action": "verify"}

    monkeypatch.setattr(mcp_v2, "run_v2_recipe", fake_run)
    _run(
        tmp_path,
        {
            "recipe": "media.reel-qa",
            "input": "check",
            "files": [str(video)],
            "facts": {"duration_seconds": 20},
        },
        policy=_policy(),
        gd2=object(),
    )
    meta = seen["media_metadata"]
    assert len(seen["media_parts"]) == 2
    assert [v["fps"] for v in meta["videos"]] == [8.0, 1.0]
    assert meta["audio_seconds"] == [20.0]
    assert meta["images"] == [] and meta["pdfs"] == []
    with_media = estimate_modality_tokens(text_bytes=100, num_questions=12, **meta)
    assert with_media > estimate_modality_tokens(text_bytes=100, num_questions=12)


def test_media_recipe_without_media_abstains(tmp_path):
    stub = _CapturingGD2()
    for recipe_id in ("media.reel-qa", "media.longform-qa", "media.thumbnail-ab-selector"):
        res = _run(
            tmp_path,
            {"recipe": recipe_id, "input": "check"},
            policy=_policy(),
            gd2=stub,
        )
        assert res["recipe_id"] == recipe_id
        assert res["status"] == "ABSTAIN_MEDIA_REQUIRED"
        assert res["action"] == "abstain" and res["raw_action"] == "abstain"
        assert res["reasons"] == ["MEDIA_REQUIRED"]
        assert res["execution_authorized"] is False
    assert stub.calls == 0


def test_pack_glue_caps_types_and_real_mime(tmp_path, monkeypatch):
    from jev_auto.v2 import pack_glue

    recipe = {"id": "custom.thing", "requires_media": True}
    assert prepare_recipe_inputs(recipe, "x")["media_required_missing"] is True
    assert prepare_recipe_inputs({"id": "custom.text"}, "x")["media_required_missing"] is False

    # Header wins over a misleading extension.
    disguised = tmp_path / "shot.jpg"
    disguised.write_bytes(_PNG_HEAD)
    prepared = prepare_recipe_inputs({"id": "custom.thing"}, "x", [str(disguised)])
    assert prepared["media_parts"][0]["mime_type"] == "image/png"
    assert prepared["media_metadata"]["images"] == ["medium"]

    # Unsupported types and oversize files are refused.
    odd = tmp_path / "notes.txt"
    odd.write_text("hello", encoding="utf-8")
    with pytest.raises(AutoError, match="MEDIA_TYPE_UNSUPPORTED"):
        prepare_recipe_inputs({"id": "custom.thing"}, "x", [str(odd)])
    monkeypatch.setattr(pack_glue, "MAX_INLINE_PDF_BYTES", 10)
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.7\n/Type /Page\n" + b"a" * 64)
    with pytest.raises(AutoError, match="MEDIA_TOO_LARGE"):
        prepare_recipe_inputs({"id": "custom.thing"}, "x", [str(pdf)])
    monkeypatch.setattr(pack_glue, "MAX_INLINE_PDF_BYTES", 50 * 1024 * 1024)
    ok = prepare_recipe_inputs({"id": "custom.thing"}, "x", [str(pdf)])
    assert ok["media_metadata"]["pdfs"][0]["pages"] == 1
    assert ok["media_parts"][0]["mime_type"] == "application/pdf"


def test_thumbnail_recipe_builds_image_parts(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(_PNG_HEAD)
    prepared = prepare_recipe_inputs({"id": "media.thumbnail-ab-selector"}, "x", [str(img), str(img)])
    assert [p["type"] for p in prepared["media_parts"]] == ["image", "image"]
    assert prepared["media_metadata"]["images"] == ["high", "high"]


# ----------------------------------------------------------------------- Egress: text vs media, v1 grants


def test_probe_b_text_only_with_ask_policy_is_allowed(tmp_path, monkeypatch):
    seen: dict[str, Any] = {}

    def fake_run(recipe, state, **kwargs):
        seen["called"] = True
        return {"recipe_id": recipe["id"], "status": "OK", "action": "verify", "raw_action": "verify"}

    monkeypatch.setattr(mcp_v2, "run_v2_recipe", fake_run)
    res = _run(
        tmp_path,
        {"recipe": "engineering.ship-readiness-gate", "input": "ready?"},
        policy=_policy(media_egress="ask"),
        gd2=object(),
    )
    assert seen.get("called") is True
    assert res["status"] == "OK"


def test_probe_b_media_with_ask_policy_asks_a_human(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(_MP4_HEAD + b"x" * 512)
    stub = _CapturingGD2()
    res = _run(
        tmp_path,
        {
            "recipe": "media.reel-qa",
            "input": "check",
            "files": [str(video)],
            "facts": {"duration_seconds": 10},
        },
        policy=_policy(media_egress="ask"),
        gd2=stub,
    )
    assert res["status"] == "ASK_HUMAN"
    assert res["action"] == "ask"
    assert res["reasons"] == ["MEDIA_EGRESS_APPROVAL_REQUIRED"]
    assert res["execution_authorized"] is False
    assert stub.calls == 0


def test_probe_b_v1_typesafe_grant_does_not_enable_gd2(tmp_path):
    grant = {"schema_version": 1, "provider": "typesafe", "mode": "maximum", "enabled": True}
    for media_present in (False, True):
        verdict = check_media_egress(
            grant,
            data_classification="internal-minimized",
            provider="gemini-decision-2",
            media_present=media_present,
        )
        assert verdict["reason"] == "PROVIDER_NOT_APPROVED_FOR_FOLDER"
        assert verdict["action"] == "ask" and verdict["allowed"] is False
    assert check_cloud_egress(
        grant, data_classification="public", provider="gemini-decision-2"
    )["reason"] == "PROVIDER_NOT_APPROVED_FOR_FOLDER"

    stub = _CapturingGD2()
    res = _run(
        tmp_path,
        {
            "recipe": "engineering.ship-readiness-gate",
            "input": "ready?",
            "data_classification": "internal-minimized",
        },
        policy=grant,
        gd2=stub,
    )
    assert res["status"] == "ASK_HUMAN"
    assert res["reasons"] == ["PROVIDER_NOT_APPROVED_FOR_FOLDER"]
    assert stub.calls == 0


def test_run_defaults_to_policy_classification_not_internal(tmp_path):
    pol = _policy()
    pol["default_data_classification"] = "restricted"
    stub = _CapturingGD2()
    res = _run(
        tmp_path,
        {"recipe": "engineering.ship-readiness-gate", "input": "ready?"},
        policy=pol,
        gd2=stub,
    )
    assert res["status"] == "ABSTAIN_EGRESS_BLOCKED"
    assert res["reasons"] == ["ABSTAIN_RESTRICTED_CLOUD_BLOCKED"]
    assert stub.calls == 0


# ----------------------------------------------------------------------- Policy defaults and Stage 0


def test_route_defaults_to_policy_classification_and_builds_skillsight(tmp_path, monkeypatch):
    seen: dict[str, Any] = {}

    def fake_route(need, candidates, **kwargs):
        seen.update(kwargs)
        return {
            "mode": "SHORTLIST",
            "status": "ASK_HUMAN",
            "approval_id": "ap-1",
            "approval_url": "http://127.0.0.1:1/approve/ap-1",
            "stage": "stage1",
            "reasons": ["X"],
        }

    monkeypatch.setattr(mcp_v2, "decide_route", fake_route)
    pol = _policy()
    pol["default_data_classification"] = "restricted"
    spend, cal = _ledgers(tmp_path)
    res = dispatch_v2(
        "decide_route",
        {
            "need": "run tests",
            "candidates": [
                {"id": "a", "description": "Run the unit tests"},
                {"id": "b", "description": "Show the diff"},
            ],
        },
        base=tmp_path,
        spend_ledger=spend,
        calibration_ledger=cal,
        policy_override=pol,
    )
    assert seen["data_classification"] == "restricted"
    assert seen["stage0_index"] is not None  # built even with only 2 candidates
    assert res["status"] == "ASK_HUMAN"
    assert res["approval_id"] == "ap-1"
    assert res["approval_url"].endswith("/ap-1")


def test_default_ledgers_use_policy_cap_and_single_cal_db(tmp_path):
    pol = _policy()
    pol["monthly_cap_usd"] = 1.5
    pol["soft_cap_ratio"] = 0.5
    legacy = tmp_path / LEGACY_CAL_DB
    CalibrationLedger(legacy)  # an old database to migrate
    spend, cal = mcp_v2._default_ledgers(tmp_path, pol)
    assert spend.monthly_cap_nano_usd == 1_500_000_000
    assert spend.soft_cap_ratio == 0.5
    assert cal.path == tmp_path / DEFAULT_CAL_DB
    assert not legacy.exists()
    default_spend, _ = mcp_v2._default_ledgers(tmp_path)
    assert default_spend.monthly_cap_nano_usd == 3_000_000_000
    assert resolve_cal_db_path(tmp_path) == tmp_path / DEFAULT_CAL_DB


# ----------------------------------------------------------------------- Outcome label attestation


def _receipt(cal: CalibrationLedger, tag: str = "a") -> str:
    receipt = cal.append_receipt(
        recipe_id="custom.local-check",
        version="1.0.0",
        shape_sha256=(tag * 64)[:64],
        provider="gemini-decision-2",
        model_requested="gemini-decision-2",
        model_served=None,
        verdict={"action": "verify", "raw_action": "verify", "status": "OK"},
    )
    return receipt["receipt_sha256"]


def _record(tmp_path: Path, cal: CalibrationLedger, args: dict[str, Any]) -> dict[str, Any]:
    spend, _ = _ledgers(tmp_path)
    return dispatch_v2("decide_record", args, base=tmp_path, spend_ledger=spend, calibration_ledger=cal)


def test_decide_record_schema_requires_label_source():
    tool = next(t for t in mcp_v2.v2_tool_definitions() if t["name"] == "decide_record")
    schema = tool["inputSchema"]
    assert "label_source" in schema["required"]
    assert set(schema["properties"]["label_source"]["enum"]) >= {"deterministic_test", "human_ui", "human_selection", "deferred_metric", "host_completion"}
    assert "attestation" in schema["properties"]
    assert "rejects model self-labeling" not in tool["description"]


def test_probe_f_missing_label_source(tmp_path):
    spend, cal = _ledgers(tmp_path)
    rid = _receipt(cal)
    with pytest.raises(AutoError, match="MCP_ARGUMENTS"):
        _record(tmp_path, cal, {"receipt": rid, "outcome": "ok", "correct": True})


def test_probe_f_unknown_label_source(tmp_path):
    _, cal = _ledgers(tmp_path)
    rid = _receipt(cal)
    for source in ("claude-opus", "human_audit", ""):
        with pytest.raises(AutoError, match="OUTCOME_LABEL_SOURCE_INVALID"):
            _record(tmp_path, cal, {"receipt": rid, "outcome": "ok", "correct": True, "label_source": source})
    with pytest.raises(AutoError, match="OUTCOME_SELF_LABELING_FORBIDDEN"):
        _record(
            tmp_path,
            cal,
            {"receipt": rid, "outcome": "ok", "correct": True, "label_source": "gemini-decision-2"},
        )
    with pytest.raises(AutoError, match="OUTCOME_LABEL_SOURCE_INVALID"):
        cal.record_outcome(receipt_sha256=rid, observed_outcome="ok", correct=True, label_source="claude-opus")
    assert cal.evaluate_certification(_cell_of(cal, rid))["n"] == 0


def _cell_of(cal: CalibrationLedger, rid: str) -> str:
    with cal._conn() as c:
        return c.execute("SELECT cell_id FROM receipts WHERE receipt_sha256 = ?", (rid,)).fetchone()[0]


def test_probe_f_human_ui_needs_a_valid_single_use_token(tmp_path):
    _, cal = _ledgers(tmp_path)
    rid = _receipt(cal)
    other = _receipt(cal, "b")
    base = {"receipt": rid, "outcome": "shipped", "correct": True, "label_source": "human_ui"}

    with pytest.raises(AutoError, match="OUTCOME_ATTESTATION_INVALID"):
        _record(tmp_path, cal, base)
    with pytest.raises(AutoError, match="OUTCOME_ATTESTATION_INVALID"):
        _record(tmp_path, cal, {**base, "attestation": {"nonce": "n", "hmac": "0" * 64}})
    # A token minted for another receipt does not transfer.
    with pytest.raises(AutoError, match="OUTCOME_ATTESTATION_INVALID"):
        _record(tmp_path, cal, {**base, "attestation": cal.mint_human_ui_attestation(other)})
    # A token minted with a different key is refused.
    with pytest.raises(AutoError, match="OUTCOME_ATTESTATION_INVALID"):
        _record(
            tmp_path,
            cal,
            {**base, "attestation": cal.mint_human_ui_attestation(rid, secret_key=b"k" * 32)},
        )

    token = cal.mint_human_ui_attestation(rid, correct=True, observed_outcome="shipped")
    first = _record(tmp_path, cal, {**base, "attestation": token})
    assert first["recorded"] is True
    assert "clopper_pearson_lcb" not in first and "cell_samples" not in first
    with pytest.raises(AutoError, match="OUTCOME_ATTESTATION_INVALID"):
        _record(tmp_path, cal, {**base, "attestation": token})
    assert cal.evaluate_certification(_cell_of(cal, rid))["n"] == 1


def test_attestation_is_not_consumed_by_a_failed_write(tmp_path):
    _, cal = _ledgers(tmp_path)
    missing = "f" * 64
    token = cal.mint_human_ui_attestation(missing, correct=True, observed_outcome="ok")
    with pytest.raises(AutoError, match="RECEIPT_NOT_FOUND"):
        cal.record_outcome(
            receipt_sha256=missing,
            observed_outcome="ok",
            correct=True,
            label_source="human_ui",
            attestation=token,
        )
    with cal._conn() as c:
        assert c.execute("SELECT COUNT(*) FROM used_attestations").fetchone()[0] == 0


def test_deterministic_test_needs_unused_broker_evidence(tmp_path):
    _, cal = _ledgers(tmp_path)
    rid = _receipt(cal)
    args = {"receipt": rid, "outcome": "tests_green", "correct": True, "label_source": "deterministic_test"}

    with pytest.raises(AutoError, match="OUTCOME_ATTESTATION_INVALID"):
        _record(tmp_path, cal, args)
    with pytest.raises(AutoError, match="OUTCOME_ATTESTATION_INVALID"):
        _record(tmp_path, cal, {**args, "attestation": {"evidence_hash": "e" * 64}})

    # Unbound evidence (no receipt_sha256) is refused
    unbound = cal.record_broker_test_evidence(command_digest="c" * 64, exit_code=0, output_hash="o" * 64)
    with pytest.raises(AutoError, match="OUTCOME_ATTESTATION_RECEIPT_MISMATCH"):
        _record(tmp_path, cal, {**args, "attestation": {"evidence_hash": unbound}})

    # Receipt-bound evidence with mismatched outcome (exit_code=1 vs correct=True) is refused
    failed_ev = cal.record_broker_test_evidence(
        command_digest="c" * 64, exit_code=1, output_hash="o" * 64, receipt_sha256=rid
    )
    with pytest.raises(AutoError, match="OUTCOME_ATTESTATION_LABEL_MISMATCH"):
        _record(tmp_path, cal, {**args, "attestation": {"evidence_hash": failed_ev}})

    # Receipt-bound passing evidence succeeds once, then replay is refused
    evidence = cal.record_broker_test_evidence(
        command_digest="c" * 64, exit_code=0, output_hash="o" * 64, receipt_sha256=rid
    )
    ok = _record(tmp_path, cal, {**args, "attestation": {"evidence_hash": evidence}})
    assert ok["recorded"] is True
    with pytest.raises(AutoError, match="OUTCOME_ATTESTATION_INVALID"):
        _record(tmp_path, cal, {**args, "attestation": {"evidence_hash": evidence}})


def test_local_attestation_key_is_private(tmp_path):
    _, cal = _ledgers(tmp_path)
    cal.mint_human_ui_attestation("a" * 64)
    key_path = cal._key_path()
    assert key_path.is_file()
    if os.name != "nt":
        assert (key_path.stat().st_mode & 0o777) == 0o600
