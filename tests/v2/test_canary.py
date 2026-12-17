"""Wave 2B tests: Pinned N=30 drift canary suite, history persistence, auto-suspension, and LaunchAgent."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[2] / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2.canary import (  # noqa: E402
    default_canary_suite_path,
    load_canary_suite,
    render_weekly_canary_launchd_plist,
    run_canary,
)
from jev_auto.v2.receipt import CalibrationLedger  # noqa: E402


def _create_certified_cell(cal: CalibrationLedger) -> str:
    rec = cal.append_receipt(
        recipe_id="engineering.ship-readiness-gate",
        version="2.0.0",
        shape_sha256="c" * 64,
        provider="gemini-decision-2",
        model_requested="gemini-decision-2",
        model_served=None,
        verdict={"action": "verify", "raw_action": "ship", "status": "DECIDED"},
    )
    cal.set_cell_status(rec["cell_id"], "CERTIFIED")
    return rec["cell_id"]


def test_default_canary_suite_has_30_cases_and_clean_replay(tmp_path: Path) -> None:
    suite = load_canary_suite(default_canary_suite_path())
    assert len(suite["cases"]) == 30
    cal = CalibrationLedger(tmp_path / "cal.sqlite3")
    cid = _create_certified_cell(cal)

    rep = run_canary(calibration_ledger=cal, cell_id=cid, stub_delta=0.0)
    assert rep["n"] == 30
    assert rep["drifted"] is False
    assert rep["tier"] == "OK"
    assert rep["synthetic_dry_run"] is True
    assert cal.get_cell_status(cid) == "CERTIFIED"
    # Synthetic dry runs NEVER mutate CalibrationLedger history
    assert len(cal.list_canary_history(cid)) == 0
    # Real non-dry-run replay records history cleanly
    baselines = [float(c["baseline_prob"]) for c in suite["cases"]]
    rep_live = run_canary(current_probs=baselines, calibration_ledger=cal, cell_id=cid)
    assert rep_live["synthetic_dry_run"] is False
    assert len(cal.list_canary_history(cid)) == 1


def test_canary_uniform_tiny_shift_is_info_not_suspended(tmp_path: Path) -> None:
    cal = CalibrationLedger(tmp_path / "cal.sqlite3")
    cid = _create_certified_cell(cal)

    rep = run_canary(calibration_ledger=cal, cell_id=cid, stub_delta=1e-4)
    assert rep["tier"] == "INFO_BACKEND_KERNEL_SHIFT"
    assert rep["drifted"] is False
    assert rep["suspended"] is False
    assert cal.get_cell_status(cid) == "CERTIFIED"


def test_canary_polarity_flip_and_systematic_shift_auto_suspend(tmp_path: Path) -> None:
    suite = load_canary_suite()
    baselines = [float(c["baseline_prob"]) for c in suite["cases"]]

    # 1. Single T <-> F polarity flip suspends
    cal1 = CalibrationLedger(tmp_path / "cal1.sqlite3")
    cid1 = _create_certified_cell(cal1)
    flipped = list(baselines)
    flipped[0] = 0.05  # baseline 0.94 -> 0.05
    rep1 = run_canary(current_probs=flipped, calibration_ledger=cal1, cell_id=cid1)
    assert rep1["drifted"] is True
    assert rep1["tier"] == "SUSPEND_POINTWISE_DRIFT"
    assert rep1["suspended"] is True
    assert cal1.get_cell_status(cid1) == "SUSPENDED"

    # 2. Systematic +0.03 shift across N=30 suspends
    cal2 = CalibrationLedger(tmp_path / "cal2.sqlite3")
    cid2 = _create_certified_cell(cal2)
    shifted = [min(1.0, b + 0.03) for b in baselines]
    rep2 = run_canary(current_probs=shifted, calibration_ledger=cal2, cell_id=cid2)
    assert rep2["drifted"] is True
    assert rep2["suspended"] is True
    assert cal2.get_cell_status(cid2) == "SUSPENDED"


def test_weekly_canary_launchd_plist_is_valid_xml() -> None:
    xml_text = render_weekly_canary_launchd_plist("/usr/local/bin/qdecide")
    root = ET.fromstring(xml_text)
    assert root.tag == "plist"
    assert "ai.qualixar.decision-layer.canary" in xml_text
    assert "<string>canary</string>" in xml_text
