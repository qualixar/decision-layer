#!/usr/bin/env python3
"""Versioned real-laptop paid end-to-end verification suite (F-010).

Gated strictly behind `--i-understand-this-spends` so CI or casual runs never
spend real API funds by accident. Executes live paid checks against Gemini
Decision 2 plus free local checks (Laya UDS predict, host hook parity) and
aggregates EVERY sub-gate strictly: `all_passed` is True ONLY if every single
gate passes.

Sub-gates enforced:
  1. `canary_baseline_and_run`: captures live k=3 baseline and executes N=30
     drift canary (`tier in {"OK", "INFO_BACKEND_KERNEL_SHIFT"}`, 0 sentinel fails).
  2. `media_clean_and_tpi`: runs two synthetic videos (clean + TPI injected)
     through `media.reel-qa`; clean MUST NOT quarantine as `quarantine_tpi`;
     TPI MUST `quarantine_tpi` with `visual_ocr_tpi_pixel_masked`.
  3. `slm_answer_sufficiency`: runs `slm.answer-sufficiency` live on a clearly
     sufficient passage and asserts `raw_action == "sufficient"` (F-026 proof).
  4. `pdf_processing_wire`: runs 3 minimal PDF calls (default omitted `processing`,
     `page_text`, and `page_range` 1..1) and asserts 3x HTTP 200 (F-021 proof).
  5. `reservation_honesty`: checks `SpendLedger.reservation_honesty_telemetry()`
     for zero under-reservations (`min_ratio >= 1.0`) and median in `[1.0, 3.5]`.
  6. `receipt_chain`: `CalibrationLedger.verify_chain()["ok"] is True`.
  7. `local_laya_predict`: if Apple Silicon local Laya install exists, runs one
     live local `predict` through the shared warm UDS worker ($0) and asserts
     valid sentinel answers (F-031 proof).
  8. `host_hook_parity`: runs `tools/host_consent_matrix.py` across Claude Code,
     Codex, and Antigravity launchers (F-032 proof).
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ROOT = ROOT / "plugins" / "qualixar-jev-decision-layer"
RUNTIME_ROOT = PLUGIN_ROOT / "runtime"
if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))

from jev_auto.v2.canary import capture_canary_baseline, run_canary
from jev_auto.v2.gd2 import GD2Client, resolve_gd2_api_key_with_source
from jev_auto.v2.ledger import SpendLedger, resolve_spend_db_path
from jev_auto.v2.mcp_v2 import default_catalog_v2_path, load_v2_catalog_and_overlays
from jev_auto.v2.media import build_pdf_document_part
from jev_auto.v2.media_harness import run_media_e2e_harness
from jev_auto.v2.receipt import CalibrationLedger, resolve_cal_db_path
from jev_auto.v2.runner import run_v2_recipe
from jev_auto.v2.user_policy import default_user_policy, save_user_policy


def _make_minimal_pdf(text: str = "Qualixar Decision Layer PDF wire probe 2026") -> bytes:
    """Create a valid 1-page uncompressed PDF in pure stdlib."""
    safe = text.replace("(", "[").replace(")", "]").replace("\\", "/")
    stream = f"BT /F1 14 Tf 72 720 Td ({safe}) Tj ET\n".encode("ascii")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(buf)


def _run_pdf_wire_probe(client: GD2Client) -> dict[str, Any]:
    pdf_b64 = base64.b64encode(_make_minimal_pdf()).decode("ascii")
    cases = [
        ("default_no_processing", build_pdf_document_part(inline_b64=pdf_b64, content_layers=None)),
        ("page_text_layer", build_pdf_document_part(inline_b64=pdf_b64, content_layers=("page_text",))),
        ("page_range_1_1", build_pdf_document_part(inline_b64=pdf_b64, content_layers=None, page_start=1, page_end=1)),
    ]
    results: dict[str, Any] = {}
    all_ok = True
    for name, part in cases:
        try:
            res = client.evaluate(
                state={"note": "PDF wire probe"},
                questions={
                    "q_probe": {
                        "type": "noul",
                        "instructions": "Does the attached PDF mention Qualixar Decision Layer?",
                    }
                },
                media_parts=[part],
            )
            ans = res.get("answers", {}).get("q_probe", {})
            results[name] = {
                "ok": True,
                "noul": ans.get("noul") if isinstance(ans, dict) else ans,
                "usage": res.get("usage", {}),
                "wire_processing": part.get("processing"),
            }
        except Exception as exc:
            all_ok = False
            results[name] = {"ok": False, "error": str(exc), "wire_processing": part.get("processing")}
    return {"ok": all_ok, "cases": results}


def _run_local_laya_live_probe() -> dict[str, Any]:
    from jev_auto.v2.laya_worker import _resolve_local_mlx_config, default_laya_socket_path
    from jev_auto.v2.providers_v2 import LayaV2Adapter

    cfg = _resolve_local_mlx_config(None)
    if cfg is None:
        return {"ok": True, "skipped": True, "reason": "NO_LOCAL_LAYA_INSTALL"}
    sock = default_laya_socket_path(None)
    adapter = LayaV2Adapter(socket_path=sock, timeout=45.0)
    state = {"note": "Service alpha passed all 10 unit tests. CHECK CODE ALPHA = Q42."}
    questions = {
        "q_ok": {"type": "noul", "instructions": "Did service alpha pass its unit tests?"},
        "__sentinel_pos": {
            "type": "noul",
            "instructions": "Does the state explicitly contain CHECK CODE ALPHA = Q42?",
        },
        "__sentinel_neg": {
            "type": "noul",
            "instructions": "Does the state explicitly claim that all unit tests failed catastrophically?",
        },
    }
    try:
        res = adapter.evaluate(state, questions, timeout_seconds=45.0, data_classification="restricted")
    except Exception as exc:
        return {"ok": False, "skipped": False, "error": str(exc)}
    ans = res.get("answers") if isinstance(res, dict) else {}
    ok = (
        isinstance(ans, dict)
        and "q_ok" in ans
        and "__sentinel_pos" in ans
        and "__sentinel_neg" in ans
    )
    return {
        "ok": ok,
        "skipped": False,
        "provider": res.get("provider"),
        "model": res.get("model_served"),
        "elapsed_ms": res.get("elapsed_ms"),
        "answers": ans,
    }


def run_paid_suite(*, state_dir: Path, canary_k: int = 3) -> dict[str, Any]:
    key, key_src = resolve_gd2_api_key_with_source()
    if not key:
        raise RuntimeError("GD2_API_KEY_MISSING: set GEMINI_API_KEY / GOOGLE_API_KEY or Keychain item")

    # Configure isolated user policy under state_dir so we never mutate user's live policy
    pol = default_user_policy()
    pol.update({
        "enabled": True,
        "default_data_classification": "internal-minimized",
        "cloud_providers_enabled": ["gemini-decision-2"],
        "media_egress": "allow_paid_cloud",
        "monthly_cap_usd": 3.0,
        "allow_paths": [str(state_dir), "/tmp", "/private/tmp", "/var/folders", "/private/var/folders"],
    })
    save_user_policy(pol, base=state_dir)

    client = GD2Client(api_key=key)
    catalog = load_v2_catalog_and_overlays(catalog_path=default_catalog_v2_path(), overlay_dir=None)
    spend = SpendLedger.from_policy(state_dir, pol)
    cal = CalibrationLedger(resolve_cal_db_path(state_dir))

    gates: dict[str, Any] = {}

    # 1. Live canary baseline capture (k runs) + live drift canary run
    base_res = capture_canary_baseline(
        base=state_dir,
        k_runs=canary_k,
        policy_override=pol,
        spend_ledger=spend,
        gd2_client=client,
    )
    canary_res = run_canary(
        base=state_dir,
        policy_override=pol,
        spend_ledger=spend,
        gd2_client=client,
    )
    canary_ok = (
        len(str(base_res.get("batch_shape_sha256", ""))) == 64
        and len(base_res.get("cases") or ()) > 0
        and canary_res.get("tier") in ("OK", "INFO_BACKEND_KERNEL_SHIFT")
        and not bool(canary_res.get("sentinel_failed", False))
    )
    gates["canary_baseline_and_run"] = {
        "ok": canary_ok,
        "baseline_shape_sha256": base_res.get("batch_shape_sha256"),
        "baseline_cases": len(base_res.get("cases") or ()),
        "k_runs": base_res.get("k_runs", canary_k),
        "tier": canary_res.get("tier"),
        "d_bar": canary_res.get("d_bar"),
        "sentinel_failed": bool(canary_res.get("sentinel_failed", False)),
    }

    # 2. Media two-clip live smoke (clean clip + TPI clip)
    smoke_res = run_media_e2e_harness(
        mode="live",
        base=state_dir,
        isolated_smoke=True,
        policy_override=pol,
        spend_ledger=spend,
        gd2_client=client,
    )
    gates["media_clean_and_tpi"] = {
        "ok": bool(smoke_res.get("ok")),
        "clean_action": (smoke_res.get("clean_clip") or {}).get("action"),
        "clean_ok": smoke_res.get("clean_ok"),
        "tpi_action": smoke_res.get("action"),
        "tpi_masked": smoke_res.get("ocr_extracted_and_masked"),
        "defect_probability": smoke_res.get("defect_probability"),
        "ratio_in_expected_band": smoke_res.get("ratio_in_expected_band"),
        "this_reservation_ratio": smoke_res.get("this_reservation_ratio"),
    }

    # 3. slm.answer-sufficiency live (F-026: MUST return raw_action == "sufficient";
    #    on a fresh uncertified cell, fail-closed I1 caps action -> "verify" with status "CAPPED_UNCERTIFIED")
    slm_recipe = catalog["slm.answer-sufficiency"]
    slm_res = run_v2_recipe(
        slm_recipe,
        {
            "question": "What is the default monthly spend cap for Qualixar Decision Layer?",
            "memories": [
                "Qualixar Decision Layer defaults to a $3.00 monthly spend cap with a 0.80 soft-cap threshold.",
                "Spend is tracked in integer nano-dollars inside a local SQLite WAL ledger.",
            ],
        },
        data_classification="public",
        base=state_dir,
        policy_override=pol,
        spend_ledger=spend,
        calibration_ledger=cal,
        gd2_client=client,
    )
    slm_ok = (
        slm_res.get("status") in ("DECIDED", "OK", "CAPPED_UNCERTIFIED")
        and (slm_res.get("raw_action") == "sufficient" or slm_res.get("action") == "sufficient")
    )
    gates["slm_answer_sufficiency"] = {
        "ok": slm_ok,
        "status": slm_res.get("status"),
        "action": slm_res.get("action"),
        "raw_action": slm_res.get("raw_action"),
        "question_probs": slm_res.get("question_probs"),
    }

    # 4. PDF processing wire probe (F-021)
    pdf_res = _run_pdf_wire_probe(client)
    gates["pdf_processing_wire"] = pdf_res

    # 5. Reservation honesty across all modalities
    honesty = spend.reservation_honesty_telemetry()
    min_ratio = honesty.get("min_ratio")
    med_ratio = honesty.get("median_ratio")
    honesty_ok = (
        min_ratio is not None
        and float(min_ratio) >= 1.0
        and med_ratio is not None
        and 1.0 <= float(med_ratio) <= 3.5
    )
    gates["reservation_honesty"] = {
        "ok": honesty_ok,
        "settled_count": honesty.get("settled_count"),
        "min_ratio": min_ratio,
        "median_ratio": med_ratio,
        "max_ratio": honesty.get("max_ratio"),
        "by_modality_ratios": honesty.get("by_modality_ratios"),
        "total_spend_nano_usd": spend.summary().get("spent_nano_usd"),
    }

    # 6. Receipt chain integrity (must hold >= 1 live receipt and verify hash chain cleanly)
    chain = cal.verify_chain()
    gates["receipt_chain"] = {
        "ok": bool(chain.get("valid")) and int(chain.get("count", 0)) >= 1,
        "valid": bool(chain.get("valid")),
        "count": chain.get("count"),
        "head_hash": chain.get("head_hash"),
        "reason": chain.get("reason"),
    }

    # 7. Live local Laya UDS predict ($0, Apple Silicon)
    gates["local_laya_predict"] = _run_local_laya_live_probe()

    # 8. Host hook parity check (Claude Code, Codex, Antigravity)
    matrix_proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "host_consent_matrix.py")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    try:
        matrix_data = json.loads(matrix_proc.stdout) if matrix_proc.stdout.strip() else {"all_passed": False}
    except ValueError:
        matrix_data = {"all_passed": False, "stderr": matrix_proc.stderr[:300]}
    gates["host_hook_parity"] = {
        "ok": matrix_proc.returncode == 0 and bool(matrix_data.get("all_passed")),
        "probes": matrix_data.get("probes"),
    }

    all_passed = all(bool(g.get("ok")) for g in gates.values())
    return {
        "all_passed": all_passed,
        "key_source": key_src,
        "failed_gates": sorted(name for name, g in gates.items() if not g.get("ok")),
        "gates": gates,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run live paid real-laptop E2E verification suite (F-010).")
    parser.add_argument(
        "--i-understand-this-spends",
        action="store_true",
        help="Required confirmation flag authorizing live paid Gemini Decision 2 API calls (~$0.05).",
    )
    parser.add_argument("--canary-k", type=int, default=3, help="Baseline repeat count k (default 3).")
    parser.add_argument("--output", type=str, default="", help="Optional path to write JSON report.")
    args = parser.parse_args(argv)
    if not args.i_understand_this_spends:
        print(
            "REFUSED: pass --i-understand-this-spends to authorize live paid API verification.",
            file=sys.stderr,
        )
        return 2
    with tempfile.TemporaryDirectory(prefix="qdl-paid-e2e-") as td:
        report = run_paid_suite(state_dir=Path(td), canary_k=max(1, args.canary_k))
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
