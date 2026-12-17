"""Weekly silent-model-drift canary runner and macOS LaunchAgent template generator.

Replays a pinned N=30 canary suite against a decision evaluator and checks the
three-statistic drift gate (INFO_BACKEND_KERNEL_SHIFT, SUSPEND_POINTWISE_DRIFT,
SUSPEND_SYSTEMATIC_DRIFT). Records history in the CalibrationLedger and suspends
certified cells automatically on pointwise/polarity or systematic drift.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..common import AutoError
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


def run_canary(
    *,
    suite_path: Path | str | None = None,
    evaluator: Callable[[Mapping[str, Any]], float] | None = None,
    current_probs: Sequence[float] | None = None,
    calibration_ledger: CalibrationLedger | None = None,
    cell_id: str | None = None,
    stub_delta: float = 0.0,
) -> dict[str, Any]:
    """Run one pinned canary replay and evaluate the 3-statistic drift gate.

    Provide either `current_probs`, a callable `evaluator(case) -> prob`, or neither
    (offline stub replay shifting baselines by `stub_delta` for CI/dry checks).
    """
    suite = load_canary_suite(suite_path)
    cases = suite["cases"]
    baselines = [float(c["baseline_prob"]) for c in cases]

    if current_probs is not None:
        observed = [float(p) for p in current_probs]
    elif evaluator is not None:
        observed = [float(evaluator(case)) for case in cases]
    else:
        observed = [max(0.0, min(1.0, b + float(stub_delta))) for b in baselines]

    if len(observed) != len(baselines):
        raise AutoError("CANARY_LENGTH_MISMATCH")

    target_cell = cell_id or str(suite.get("default_cell_id", "default-canary-n30"))
    if calibration_ledger is not None:
        report = calibration_ledger.check_canary_drift(target_cell, baselines, observed)
        calibration_ledger.record_canary_run(target_cell, report)
    else:
        report = paired_t_drift_canary(baselines, observed)
        report["suspended"] = False
        report["suspend_reason"] = None

    return {
        "suite_id": suite.get("suite_id", "default_canary_n30"),
        "cell_id": target_cell,
        "n": len(baselines),
        "tier": report.get("severity", "OK"),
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
    exe = str(Path(qdecide_path).expanduser())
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
