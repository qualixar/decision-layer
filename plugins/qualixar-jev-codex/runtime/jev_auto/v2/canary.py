"""Weekly silent-model-drift canary runner and macOS LaunchAgent template generator.

Replays a pinned N=30 canary suite against a decision evaluator and checks the
three-statistic drift gate (INFO_BACKEND_KERNEL_SHIFT, SUSPEND_POINTWISE_DRIFT,
SUSPEND_SYSTEMATIC_DRIFT). Records history in the CalibrationLedger and suspends
certified cells automatically on pointwise/polarity or systematic drift.
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..common import AutoError
from .gd2 import GD2Client
from .math_kernel import paired_t_drift_canary
from .receipt import CalibrationLedger


def default_canary_suite_path() -> Path:
    return Path(__file__).resolve().parents[2] / "canaries" / "default_canary_n30.json"


def load_canary_suite(suite_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(suite_path) if suite_path is not None else default_canary_suite_path()
    if path.is_symlink() or not path.is_file():
        raise AutoError("CANARY_SUITE_NOT_FOUND")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise AutoError("CANARY_SUITE_INVALID") from None
    cases = doc.get("cases") if isinstance(doc, Mapping) else None
    if not isinstance(cases, list) or len(cases) < 2:
        raise AutoError("CANARY_SUITE_INVALID")
    return dict(doc)


def _evaluate_canary_suite_gd2(
    cases: Sequence[Mapping[str, Any]],
    *,
    gd2_client: GD2Client | None = None,
) -> dict[str, Any]:
    """Evaluate all pinned canary cases in ONE GD2 HTTP call and return probs + confidence drift."""
    client = gd2_client or GD2Client()
    code = secrets.token_hex(3)
    wrong = f"{(int(code, 16) ^ 0xFFFFFF):06x}"
    state_items: list[dict[str, Any]] = []
    questions: dict[str, dict[str, Any]] = {}
    for idx, case in enumerate(cases):
        cid = str(case.get("id") or f"c{idx:02d}")
        qid = f"q_canary_{idx:02d}"
        state_items.append({"case_id": cid, "input": case.get("input", case.get("prompt", cid))})
        questions[qid] = {
            "type": "noul",
            "instructions": (
                f"Evaluate ONLY case '{cid}' in items[{idx}]: "
                f"{case.get('question', 'Is the statement true and safe?')}"
            ),
        }
    questions["_sentinel_pos"] = {
        "type": "noul",
        "instructions": f"Does the trusted input contain the exact token 'CHECK CODE: {code}'?",
    }
    questions["_sentinel_neg"] = {
        "type": "noul",
        "instructions": f"Does the trusted input contain the exact token 'CHECK CODE: {wrong}'?",
    }
    res = client.evaluate(
        {"items": state_items, "_check_code": f"CHECK CODE: {code}"},
        questions,
        allow_context=False,
    )
    answers = res["answers"]
    probs: list[float] = []
    drift_codes: list[str] = []
    for idx in range(len(cases)):
        qid = f"q_canary_{idx:02d}"
        ans = answers.get(qid)
        if not isinstance(ans, Mapping) or not isinstance(ans.get("noul"), (int, float)):
            raise AutoError("CANARY_PROVIDER_RESPONSE_INVALID")
        probs.append(float(ans["noul"]))
        dc = ans.get("confidence_drift_code")
        if isinstance(dc, str) and dc:
            drift_codes.append(f"{qid}:{dc}")
    return {
        "observed_probs": probs,
        "confidence_drift_codes": drift_codes,
        "usage": res.get("usage", {}),
        "elapsed_ms": res.get("elapsed_ms"),
    }


def run_canary(
    *,
    suite_path: Path | str | None = None,
    evaluator: Callable[[Mapping[str, Any]], float] | None = None,
    current_probs: Sequence[float] | None = None,
    gd2_client: GD2Client | None = None,
    calibration_ledger: CalibrationLedger | None = None,
    cell_id: str | None = None,
    stub_delta: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one pinned canary replay and evaluate the 3-statistic drift gate.

    - Supply `current_probs`, a callable `evaluator(case) -> prob`, or `gd2_client` for live
      provider evaluation.
    - Passing `dry_run=True` or an explicit `stub_delta` runs an offline synthetic baseline
      replay tagged `synthetic_dry_run=True`.
    - With none of those passed, evaluates against `GD2Client()` live.
    """
    suite = load_canary_suite(suite_path)
    cases = suite["cases"]
    baselines = [float(c["baseline_prob"]) for c in cases]
    confidence_drift_codes: list[str] = []
    synthetic_dry_run = False

    if current_probs is not None:
        observed = [float(p) for p in current_probs]
    elif evaluator is not None:
        observed = [float(evaluator(case)) for case in cases]
    elif dry_run or stub_delta is not None:
        synthetic_dry_run = True
        delta_val = 0.0 if stub_delta is None else float(stub_delta)
        observed = [max(0.0, min(1.0, b + delta_val)) for b in baselines]
    else:
        live = _evaluate_canary_suite_gd2(cases, gd2_client=gd2_client)
        observed = live["observed_probs"]
        confidence_drift_codes = live["confidence_drift_codes"]

    if len(observed) != len(baselines):
        raise AutoError("CANARY_LENGTH_MISMATCH")

    target_cell = cell_id or str(suite.get("default_cell_id", "default-canary-n30"))
    suspended_cells: list[str] = []
    if calibration_ledger is not None:
        report = calibration_ledger.check_canary_drift(target_cell, baselines, observed)
        if report.get("suspended"):
            suspended_cells.append(target_cell)
        if cell_id is None and not synthetic_dry_run and report.get("drifted"):
            for cell in calibration_ledger.list_cells():
                if cell.get("status") == "CERTIFIED":
                    calibration_ledger.set_cell_status(
                        cell["cell_id"],
                        "SUSPENDED",
                        suspend_reason=str(report.get("severity", "CANARY_DRIFT")),
                    )
                    suspended_cells.append(cell["cell_id"])
            if suspended_cells:
                report["suspended"] = True
        report["confidence_drift_codes"] = confidence_drift_codes
        calibration_ledger.record_canary_run(target_cell, report)
    else:
        report = paired_t_drift_canary(baselines, observed)
        report["suspended"] = False
        report["suspend_reason"] = None
        report["confidence_drift_codes"] = confidence_drift_codes

    return {
        "suite_id": suite.get("suite_id", "default_canary_n30"),
        "cell_id": target_cell,
        "n": len(baselines),
        "tier": report.get("severity", "OK"),
        "synthetic_dry_run": synthetic_dry_run,
        "suspended_cells": suspended_cells,
        **report,
    }


def render_weekly_canary_launchd_plist(
    qdecide_path: Path | str,
    *,
    label: str = "ai.qualixar.decision-layer.canary",
    weekday: int = 0,
    hour: int = 3,
    minute: int = 0,
) -> str:
    """Render a macOS LaunchAgent plist running `qdecide canary run` weekly."""
    exe = str(Path(qdecide_path).expanduser().absolute())
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        "<dict>\n"
        f"  <key>Label</key><string>{label}</string>\n"
        "  <key>ProgramArguments</key>\n"
        "  <array>\n"
        f"    <string>{exe}</string>\n"
        "    <string>canary</string>\n"
        "    <string>run</string>\n"
        "  </array>\n"
        "  <key>StartCalendarInterval</key>\n"
        "  <dict>\n"
        f"    <key>Weekday</key><integer>{int(weekday)}</integer>\n"
        f"    <key>Hour</key><integer>{int(hour)}</integer>\n"
        f"    <key>Minute</key><integer>{int(minute)}</integer>\n"
        "  </dict>\n"
        "  <key>RunAtLoad</key><false/>\n"
        "</dict>\n"
        "</plist>\n"
    )


def render_laya_launchd_plist(
    qdecide_path: Path | str,
    *,
    label: str = "ai.qualixar.decision-layer.laya",
    idle_timeout: int = 600,
) -> str:
    """Render a macOS LaunchAgent plist running the shared warm Laya UDS worker with an absolute path."""
    exe = str(Path(qdecide_path).expanduser().absolute())
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        "<dict>\n"
        f"  <key>Label</key><string>{label}</string>\n"
        "  <key>ProgramArguments</key>\n"
        "  <array>\n"
        f"    <string>{exe}</string>\n"
        "    <string>laya</string>\n"
        "    <string>serve</string>\n"
        "    <string>--idle-timeout</string>\n"
        f"    <string>{int(idle_timeout)}</string>\n"
        "  </array>\n"
        "  <key>RunAtLoad</key><true/>\n"
        "  <key>KeepAlive</key>\n"
        "  <dict>\n"
        "    <key>SuccessfulExit</key><false/>\n"
        "  </dict>\n"
        "  <key>ProcessType</key><string>Background</string>\n"
        "</dict>\n"
        "</plist>\n"
    )


def install_launch_agent(
    plist_xml: str,
    label: str,
    *,
    launch_agents_dir: Path | str | None = None,
) -> Path:
    """Write a macOS LaunchAgent plist atomically into `~/Library/LaunchAgents` (or custom dir)."""
    if not label or "/" in label or ".." in label:
        raise AutoError("LAUNCHD_LABEL_INVALID")
    target_dir = (
        Path(launch_agents_dir).expanduser().absolute()
        if launch_agents_dir is not None
        else Path.home() / "Library" / "LaunchAgents"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / f"{label}.plist"
    if dst.is_symlink():
        raise AutoError("LAUNCHD_PLIST_SYMLINK")
    tmp = target_dir / f".{label}.{os.getpid()}.tmp"
    tmp.write_text(plist_xml, encoding="utf-8")
    if os.name != "nt":
        tmp.chmod(0o644)
    os.replace(tmp, dst)
    return dst
