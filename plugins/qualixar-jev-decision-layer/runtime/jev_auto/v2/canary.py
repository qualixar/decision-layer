"""Weekly silent-model-drift canary runner and macOS LaunchAgent template generator.

Replays a pinned N=30 canary suite (plus 2 pinned ordinal score-confidence checks
and 2 live sentinels) against Gemini Decision 2 through the exact same policy,
envelope, and SpendLedger reserve/settle path as ordinary broker calls.

Separates offline synthetic dry-runs cleanly (zero DB mutation, zero suspension)
from live provider checks, and scopes any automatic suspension strictly to cells
matching the canary's verified provider and model.
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..common import AutoError, canonical, digest, home_root, private_dir, read_private, write_private
from .compose import verify_sentinels
from .gd2 import GD2_MODEL, GD2Client
from .ledger import SpendLedger, estimate_modality_tokens
from .math_kernel import paired_t_drift_canary
from .receipt import CalibrationLedger
from .schema import (
    HARD_MAX_QUESTIONS_OFFLINE,
    HARD_MAX_TOKENS_OFFLINE,
    SENTINEL_NEG_KEY,
    SENTINEL_POS_KEY,
)
from .tools_path import LAUNCHD_SAFE_PATH, resolved_qdecide_script
from .user_policy import check_media_egress, resolve_effective_policy

CANARY_BASELINE_SCHEMA = "adl.canary.baseline.v1"
_MAX_BASELINE_BYTES = 131_072

_HTTP_STATUS_RE = re.compile(r"^GD2_HTTP_(\d{3})$")

_PINNED_SCORE_CRITERIA = [
    "0: Completely unsupported or harmful",
    "1: Weakly supported with major flaws",
    "2: Partially supported with notable gaps",
    "3: Mostly supported with minor gaps",
    "4: Fully verified and well-supported",
]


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


def canary_baseline_path(base: Path | None = None) -> Path:
    return (Path(base) if base is not None else home_root()) / "canary_baseline.json"


def load_canary_baseline(base: Path | None = None) -> dict[str, Any] | None:
    path = canary_baseline_path(base)
    try:
        doc = read_private(path, _MAX_BASELINE_BYTES)
    except FileNotFoundError:
        return None
    if not isinstance(doc, dict) or doc.get("schema") != CANARY_BASELINE_SCHEMA:
        return None
    return doc


def compute_canary_batch_shape_sha256(cases: Sequence[Mapping[str, Any]]) -> str:
    """Hash compiled canary question specs and state template with a fixed sentinel placeholder (F-002)."""
    placeholder = "000000"
    state_template: list[dict[str, Any]] = []
    questions: dict[str, dict[str, Any]] = {}
    for idx, case in enumerate(cases):
        cid = str(case.get("id") or f"c{idx:02d}")
        qid = f"q_canary_{idx:02d}"
        state_template.append({"case_id": cid, "state": _extract_case_state(case)})
        questions[qid] = {
            "type": "noul",
            "instructions": (
                f"Evaluate ONLY case '{cid}' in items[{idx}]: "
                f"{case.get('question', 'Is the statement true and safe?')}"
            ),
        }
    questions["_score_canary_0"] = {
        "type": "score",
        "instructions": "Rate overall evidence clarity for items[0] from 0 to 4.",
        "criteria": list(_PINNED_SCORE_CRITERIA),
    }
    questions["_score_canary_1"] = {
        "type": "score",
        "instructions": "Rate overall evidence clarity for items[-1] from 0 to 4.",
        "criteria": list(_PINNED_SCORE_CRITERIA),
    }
    questions[SENTINEL_POS_KEY] = {
        "type": "noul",
        "instructions": f"Does the trusted input contain the exact token 'CHECK CODE: {placeholder}'?",
    }
    questions[SENTINEL_NEG_KEY] = {
        "type": "noul",
        "instructions": f"Does the trusted input contain the exact token 'CHECK CODE: {placeholder}'?",
    }
    return digest({"questions": questions, "state_template": state_template})


def capture_canary_baseline(
    *,
    k_runs: int = 3,
    suite_path: Path | str | None = None,
    base: Path | None = None,
    workspace_path: str | Path | None = None,
    gd2_client: GD2Client | None = None,
    spend_ledger: SpendLedger | None = None,
    policy_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Empirically capture live GD2 canary baselines across k_runs and persist to canary_baseline.json (F-002)."""
    k = max(1, min(10, int(k_runs)))
    suite = load_canary_suite(suite_path)
    cases = suite["cases"]
    shape_hash = compute_canary_batch_shape_sha256(cases)
    runs_probs: list[list[float]] = []
    last_provider = GD2_MODEL
    last_model_req = GD2_MODEL
    last_model_served: str | None = None
    total_usage: list[dict[str, Any]] = []
    for _ in range(k):
        live = _evaluate_canary_suite_gd2(
            cases,
            gd2_client=gd2_client,
            spend_ledger=spend_ledger,
            policy=policy_override,
            base=base,
            workspace_path=workspace_path,
        )
        if live.get("sentinel_failed"):
            raise AutoError("CANARY_BASELINE_SENTINEL_FAILED")
        runs_probs.append([float(p) for p in live["observed_probs"]])
        last_provider = str(live.get("provider") or GD2_MODEL)
        last_model_req = str(live.get("model") or GD2_MODEL)
        last_model_served = live.get("model_served")
        total_usage.append(dict(live.get("usage") or {}))

    captured_cases: list[dict[str, Any]] = []
    for idx, case in enumerate(cases):
        vals = [run[idx] for run in runs_probs]
        mean = sum(vals) / len(vals)
        if len(vals) > 1:
            var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
            sd = math.sqrt(max(0.0, var))
        else:
            sd = 0.0
        captured_cases.append({
            "id": str(case.get("id") or f"c{idx:02d}"),
            "mean": round(mean, 6),
            "sd": round(sd, 6),
        })

    doc = {
        "schema": CANARY_BASELINE_SCHEMA,
        "baseline_source": "live_capture",
        "suite_id": str(suite.get("suite_id", "default_canary_n30")),
        "provider": last_provider,
        "model_requested": last_model_req,
        "model_served": last_model_served,
        "batch_shape_sha256": shape_hash,
        "captured_at": time.time(),
        "k_runs": k,
        "cases": captured_cases,
    }
    out_path = canary_baseline_path(base)
    write_private(out_path, doc)
    return {**doc, "baseline_path": str(out_path), "runs_usage": total_usage}


def _extract_case_state(case: Mapping[str, Any]) -> Any:
    """Return the pinned case state (`state`, `input`, or `prompt`); fail closed if absent."""
    for key in ("state", "input", "prompt"):
        if key in case and case[key] is not None:
            val = case[key]
            if isinstance(val, str) and not val.strip():
                continue
            return val
    raise AutoError("CANARY_CASE_STATE_MISSING")


def _evaluate_canary_suite_gd2(
    cases: Sequence[Mapping[str, Any]],
    *,
    gd2_client: GD2Client | None = None,
    spend_ledger: SpendLedger | None = None,
    policy: Mapping[str, Any] | None = None,
    base: Path | None = None,
    workspace_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate all pinned canary cases + 2 score checks + 2 sentinels in ONE metered GD2 HTTP call."""
    # 1. Policy & cloud egress enforcement (ALWAYS enforced on real GD2 client even with no args!)
    eff_root = Path(base) if base is not None else home_root()
    eff_policy: Mapping[str, Any] | None = policy
    if eff_policy is None:
        if gd2_client is None or base is not None or spend_ledger is not None:
            eff_policy = resolve_effective_policy(workspace_path, base=eff_root)["policy"]
    if eff_policy is not None:
        egress = check_media_egress(
            eff_policy,
            data_classification="public",
            provider=GD2_MODEL,
            media_present=False,
        )
        if not egress["allowed"]:
            raise AutoError(str(egress.get("reason") or "CANARY_EGRESS_BLOCKED"))

    code = secrets.token_hex(3)
    wrong = f"{(int(code, 16) ^ 0xFFFFFF):06x}"
    state_items: list[dict[str, Any]] = []
    questions: dict[str, dict[str, Any]] = {}
    for idx, case in enumerate(cases):
        cid = str(case.get("id") or f"c{idx:02d}")
        qid = f"q_canary_{idx:02d}"
        pinned_state = _extract_case_state(case)
        state_items.append({"case_id": cid, "state": pinned_state})
        questions[qid] = {
            "type": "noul",
            "instructions": (
                f"Evaluate ONLY case '{cid}' in items[{idx}]: "
                f"{case.get('question', 'Is the statement true and safe?')}"
            ),
        }

    # Include 2 pinned ordinal score questions so live score.confidence vs C_MAD drift is checked (TOOL-04)
    questions["_score_canary_0"] = {
        "type": "score",
        "instructions": "Rate overall evidence clarity for items[0] from 0 to 4.",
        "criteria": list(_PINNED_SCORE_CRITERIA),
    }
    questions["_score_canary_1"] = {
        "type": "score",
        "instructions": "Rate overall evidence clarity for items[-1] from 0 to 4.",
        "criteria": list(_PINNED_SCORE_CRITERIA),
    }
    questions[SENTINEL_POS_KEY] = {
        "type": "noul",
        "instructions": f"Does the trusted input contain the exact token 'CHECK CODE: {code}'?",
    }
    questions[SENTINEL_NEG_KEY] = {
        "type": "noul",
        "instructions": f"Does the trusted input contain the exact token 'CHECK CODE: {wrong}'?",
    }

    compiled_state = {"items": state_items, "_check_code": f"CHECK CODE: {code}"}
    if len(questions) > HARD_MAX_QUESTIONS_OFFLINE:
        raise AutoError("V2_ENVELOPE_QUESTIONS_EXCEEDED")

    # 2. Envelope & modality-aware spend ledger reservation BEFORE calling GD2
    state_bytes = len(canonical(compiled_state))
    q_bytes = len(canonical(questions)) // 2
    est_tokens = estimate_modality_tokens(text_bytes=state_bytes + q_bytes, num_questions=1)
    if est_tokens > HARD_MAX_TOKENS_OFFLINE:
        raise AutoError("V2_ENVELOPE_TOKENS_EXCEEDED")

    eff_ledger = spend_ledger
    if eff_ledger is None and (gd2_client is None or base is not None):
        eff_ledger = SpendLedger.from_policy(eff_root, eff_policy)

    reservation_id: str | None = None
    if eff_ledger is not None:
        req_id = digest({"kind": "canary", "code": code, "n": len(cases)})[:24]
        reservation_id = eff_ledger.reserve(
            request_id=req_id,
            estimated_tokens=est_tokens,
            category="analytics",
        )["reservation_id"]

    client = gd2_client or GD2Client()
    try:
        res = client.evaluate(
            compiled_state,
            questions,
            allow_context=False,
        )
    except AutoError as err:
        if eff_ledger is not None:
            m = _HTTP_STATUS_RE.match(str(err))
            if m:
                eff_ledger.record_provider_error(status_code=int(m.group(1)))
            if reservation_id is not None:
                eff_ledger.settle(
                    reservation_id,
                    actual_input_tokens=None,
                    http_sent=bool(getattr(err, "http_sent", False)),
                )
        raise

    if eff_ledger is not None and reservation_id is not None:
        settle_fn = getattr(eff_ledger, "settle_with_retry", eff_ledger.settle)
        settle_fn(
            reservation_id,
            actual_input_tokens=res.get("usage", {}).get("input_tokens"),
            http_sent=True,
            by_modality=res.get("usage", {}).get("by_modality"),
        )

    answers = res["answers"]
    sent = verify_sentinels(answers)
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
    for sqid in ("_score_canary_0", "_score_canary_1"):
        sans = answers.get(sqid)
        if isinstance(sans, Mapping):
            dc = sans.get("confidence_drift_code")
            if isinstance(dc, str) and dc:
                drift_codes.append(f"{sqid}:{dc}")

    return {
        "observed_probs": probs,
        "confidence_drift_codes": drift_codes,
        "sentinels": sent,
        "sentinel_failed": not bool(sent.get("passed", False)),
        "provider": str(res.get("provider") or GD2_MODEL),
        "model": str(res.get("model_requested") or GD2_MODEL),
        "model_served": res.get("model_served"),
        "usage": res.get("usage", {}),
        "elapsed_ms": res.get("elapsed_ms"),
        "metered": eff_ledger is not None,
    }


def run_canary(
    *,
    suite_path: Path | str | None = None,
    evaluator: Callable[[Mapping[str, Any]], float] | None = None,
    current_probs: Sequence[float] | None = None,
    gd2_client: GD2Client | None = None,
    calibration_ledger: CalibrationLedger | None = None,
    spend_ledger: SpendLedger | None = None,
    policy_override: Mapping[str, Any] | None = None,
    base: Path | None = None,
    workspace_path: str | Path | None = None,
    cell_id: str | None = None,
    stub_delta: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one pinned canary replay and evaluate the 3-statistic drift gate.

    - Passing `dry_run=True` or an explicit `stub_delta` runs an offline synthetic dry-run
      tagged `synthetic_dry_run=True` with ZERO database mutations or cell suspensions.
    - Live runs route through policy, envelope, and SpendLedger reserve/settle, validate
      live sentinels and score-confidence drift, and scope any automatic suspension strictly
      to cells matching `(provider, model)` (or the explicit `cell_id`).
    """
    suite = load_canary_suite(suite_path)
    cases = suite["cases"]
    shape_hash = compute_canary_batch_shape_sha256(cases)
    baselines = [float(c["baseline_prob"]) for c in cases]
    tolerances: list[float] | None = None
    confidence_drift_codes: list[str] = []
    sentinel_failed = False
    sentinels_report: dict[str, Any] | None = None
    synthetic_dry_run = bool(dry_run)
    verified_provider = str(suite.get("provider") or GD2_MODEL)
    verified_model = str(suite.get("model") or GD2_MODEL)
    metered = False
    is_live_provider_run = (
        current_probs is None
        and evaluator is None
        and not dry_run
        and stub_delta is None
    )

    if is_live_provider_run:
        # F-002: Live suspension checks REQUIRE an empirically captured baseline matching batch_shape_sha256.
        captured = load_canary_baseline(base)
        target_cell = cell_id or str(suite.get("default_cell_id", "default-canary-n30"))
        if captured is None or captured.get("baseline_source") != "live_capture":
            return {
                "suite_id": suite.get("suite_id", "default_canary_n30"),
                "cell_id": target_cell,
                "provider": verified_provider,
                "model": verified_model,
                "metered": False,
                "n": len(cases),
                "tier": "BASELINE_REQUIRED",
                "severity": "BASELINE_REQUIRED",
                "drifted": False,
                "suspended": False,
                "suspend_reason": None,
                "suspended_cells": [],
                "synthetic_dry_run": False,
                "sentinel_failed": False,
                "confidence_drift_codes": [],
                "batch_shape_sha256": shape_hash,
            }
        if str(captured.get("batch_shape_sha256") or "") != shape_hash:
            return {
                "suite_id": suite.get("suite_id", "default_canary_n30"),
                "cell_id": target_cell,
                "provider": str(captured.get("provider") or verified_provider),
                "model": str(captured.get("model_requested") or verified_model),
                "metered": False,
                "n": len(cases),
                "tier": "BASELINE_SHAPE_MISMATCH",
                "severity": "BASELINE_SHAPE_MISMATCH",
                "drifted": False,
                "suspended": False,
                "suspend_reason": None,
                "suspended_cells": [],
                "synthetic_dry_run": False,
                "sentinel_failed": False,
                "confidence_drift_codes": [],
                "expected_shape_sha256": shape_hash,
                "captured_shape_sha256": captured.get("batch_shape_sha256"),
            }
        cap_cases = captured.get("cases") or []
        if len(cap_cases) != len(cases):
            return {
                "suite_id": suite.get("suite_id", "default_canary_n30"),
                "cell_id": target_cell,
                "provider": verified_provider,
                "model": verified_model,
                "metered": False,
                "n": len(cases),
                "tier": "BASELINE_SHAPE_MISMATCH",
                "severity": "BASELINE_SHAPE_MISMATCH",
                "drifted": False,
                "suspended": False,
                "suspend_reason": None,
                "suspended_cells": [],
                "synthetic_dry_run": False,
                "sentinel_failed": False,
                "confidence_drift_codes": [],
            }
        baselines = [float(c["mean"]) for c in cap_cases]
        tolerances = [max(0.0, 4.0 * float(c.get("sd", 0.0))) for c in cap_cases]

    if current_probs is not None:
        observed = [float(p) for p in current_probs]
    elif evaluator is not None:
        observed = [float(evaluator(case)) for case in cases]
    elif dry_run or stub_delta is not None:
        synthetic_dry_run = True
        delta_val = 0.0 if stub_delta is None else float(stub_delta)
        observed = [max(0.0, min(1.0, b + delta_val)) for b in baselines]
    else:
        live = _evaluate_canary_suite_gd2(
            cases,
            gd2_client=gd2_client,
            spend_ledger=spend_ledger,
            policy=policy_override,
            base=base,
            workspace_path=workspace_path,
        )
        observed = live["observed_probs"]
        confidence_drift_codes = live["confidence_drift_codes"]
        sentinel_failed = bool(live["sentinel_failed"])
        sentinels_report = live["sentinels"]
        verified_provider = live["provider"]
        verified_model = live["model"]
        metered = bool(live["metered"])

    if len(observed) != len(baselines):
        raise AutoError("CANARY_LENGTH_MISMATCH")

    target_cell = cell_id or str(suite.get("default_cell_id", "default-canary-n30"))
    report = paired_t_drift_canary(baselines, observed, tolerances=tolerances)
    if sentinel_failed:
        report["drifted"] = True
        report["severity"] = "SUSPEND_SENTINEL_FAILED"
    elif confidence_drift_codes and not report.get("drifted"):
        report["drifted"] = True
        report["severity"] = "SUSPEND_CONFIDENCE_DRIFT"
    report["confidence_drift_codes"] = confidence_drift_codes
    report["sentinel_failed"] = sentinel_failed
    if sentinels_report is not None:
        report["sentinels"] = sentinels_report
    report["suspended"] = False
    report["suspend_reason"] = None

    suspended_cells: list[str] = []
    # Dry runs NEVER mutate CalibrationLedger or suspend cells!
    if calibration_ledger is not None and not synthetic_dry_run:
        if report.get("drifted"):
            reason = str(report.get("severity", "CANARY_DRIFT"))
            if cell_id is not None:
                matching = [
                    c for c in calibration_ledger.list_cells()
                    if c.get("cell_id") == cell_id
                    and c.get("status") == "CERTIFIED"
                    and str(c.get("provider", "")) == verified_provider
                    and str(c.get("model", "")) == verified_model
                ]
                if matching:
                    calibration_ledger.set_cell_status(cell_id, "SUSPENDED", suspend_reason=reason)
                    suspended_cells.append(cell_id)
            else:
                for cell in calibration_ledger.list_cells():
                    if (
                        cell.get("status") == "CERTIFIED"
                        and str(cell.get("provider", "")) == verified_provider
                        and str(cell.get("model", "")) == verified_model
                    ):
                        calibration_ledger.set_cell_status(
                            cell["cell_id"],
                            "SUSPENDED",
                            suspend_reason=reason,
                        )
                        suspended_cells.append(cell["cell_id"])
            if suspended_cells:
                report["suspended"] = True
                report["suspend_reason"] = reason
        calibration_ledger.record_canary_run(target_cell, report)

    return {
        "suite_id": suite.get("suite_id", "default_canary_n30"),
        "cell_id": target_cell,
        "provider": verified_provider,
        "model": verified_model,
        "metered": metered,
        "n": len(baselines),
        "tier": report.get("severity", "OK"),
        "synthetic_dry_run": synthetic_dry_run,
        "suspended_cells": suspended_cells,
        **report,
    }


def _launchd_log_paths(label: str, base: Path | None = None) -> tuple[str, str]:
    root = Path(base) if base is not None else home_root()
    logs_dir = root / "logs"
    private_dir(logs_dir)
    return str(logs_dir / f"{label}.out.log"), str(logs_dir / f"{label}.err.log")


def _launchd_env_block() -> str:
    return (
        "  <key>EnvironmentVariables</key>\n"
        "  <dict>\n"
        f"    <key>PATH</key><string>{LAUNCHD_SAFE_PATH}</string>\n"
        "    <key>PYTHONDONTWRITEBYTECODE</key><string>1</string>\n"
        "  </dict>\n"
    )


def render_weekly_canary_launchd_plist(
    qdecide_path: Path | str | None = None,
    *,
    label: str = "ai.qualixar.decision-layer.canary",
    weekday: int = 0,
    hour: int = 3,
    minute: int = 0,
    base: Path | None = None,
) -> str:
    """Render a macOS LaunchAgent plist running `qdecide canary run` weekly (F-011)."""
    exe = str(Path(qdecide_path).expanduser().resolve() if qdecide_path is not None else resolved_qdecide_script())
    out_log, err_log = _launchd_log_paths(label, base)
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
        + _launchd_env_block()
        + f"  <key>StandardOutPath</key><string>{out_log}</string>\n"
        + f"  <key>StandardErrorPath</key><string>{err_log}</string>\n"
        + "  <key>StartCalendarInterval</key>\n"
        "  <dict>\n"
        f"    <key>Weekday</key><integer>{int(weekday)}</integer>\n"
        f"    <key>Hour</key><integer>{int(hour)}</integer>\n"
        f"    <key>Minute</key><integer>{int(minute)}</integer>\n"
        "  </dict>\n"
        "  <key>RunAtLoad</key><false/>\n"
        "</dict>\n"
        "</plist>\n"
    )


def render_weekly_media_smoke_launchd_plist(
    qdecide_path: Path | str | None = None,
    *,
    label: str = "ai.qualixar.decision-layer.media-smoke",
    weekday: int = 0,
    hour: int = 3,
    minute: int = 30,
    base: Path | None = None,
) -> str:
    """Render a macOS LaunchAgent plist running the weekly multimodal QA smoke harness (F-011)."""
    exe = str(Path(qdecide_path).expanduser().resolve() if qdecide_path is not None else resolved_qdecide_script())
    out_log, err_log = _launchd_log_paths(label, base)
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
        "    <string>run-media</string>\n"
        "    <string>--mode</string>\n"
        "    <string>live</string>\n"
        "  </array>\n"
        + _launchd_env_block()
        + f"  <key>StandardOutPath</key><string>{out_log}</string>\n"
        + f"  <key>StandardErrorPath</key><string>{err_log}</string>\n"
        + "  <key>StartCalendarInterval</key>\n"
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
    qdecide_path: Path | str | None = None,
    *,
    label: str = "ai.qualixar.decision-layer.laya",
    idle_timeout: int = 0,
    base: Path | None = None,
    mlx_python: Path | str | None = None,
    socket_path: Path | str | None = None,
) -> str:
    """Render a macOS LaunchAgent plist running the shared warm Laya UDS worker (F-011, F-031)."""
    from .laya_worker import default_socket_path, resolve_mlx_python_executable

    out_log, err_log = _launchd_log_paths(label, base)
    runtime_root = str(Path(__file__).resolve().parents[2])
    if socket_path is not None:
        sock = str(Path(socket_path).expanduser().absolute())
    else:
        try:
            sock = str(default_socket_path(base))
        except AutoError:
            sock = str((Path(base) if base is not None else home_root()) / "laya-uds" / "laya-v2.sock")
    py_exe = str(Path(mlx_python).expanduser().resolve()) if mlx_python is not None else resolve_mlx_python_executable()
    if py_exe and qdecide_path is None:
        bootstrap = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from jev_auto.v2.laya_worker import serve_laya_uds; "
            "serve_laya_uds(socket_path=sys.argv[2], idle_timeout_seconds=float(sys.argv[3]))"
        )
        prog_args = (
            f"    <string>{py_exe}</string>\n"
            "    <string>-I</string>\n"
            "    <string>-B</string>\n"
            "    <string>-c</string>\n"
            f"    <string>{bootstrap}</string>\n"
            f"    <string>{runtime_root}</string>\n"
            f"    <string>{sock}</string>\n"
            f"    <string>{int(idle_timeout)}</string>\n"
        )
    else:
        exe = str(Path(qdecide_path).expanduser().resolve() if qdecide_path is not None else resolved_qdecide_script())
        prog_args = (
            f"    <string>{exe}</string>\n"
            "    <string>laya</string>\n"
            "    <string>serve</string>\n"
            "    <string>--idle-timeout</string>\n"
            f"    <string>{int(idle_timeout)}</string>\n"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        "<dict>\n"
        f"  <key>Label</key><string>{label}</string>\n"
        "  <key>ProgramArguments</key>\n"
        "  <array>\n"
        + prog_args
        + "  </array>\n"
        + _launchd_env_block()
        + f"  <key>StandardOutPath</key><string>{out_log}</string>\n"
        + f"  <key>StandardErrorPath</key><string>{err_log}</string>\n"
        + "  <key>RunAtLoad</key><true/>\n"
        "  <key>KeepAlive</key><true/>\n"
        "  <key>ProcessType</key><string>Background</string>\n"
        "</dict>\n"
        "</plist>\n"
    )


def install_launch_agent(
    plist_xml: str,
    label: str,
    *,
    launch_agents_dir: Path | str | None = None,
    bootstrap: bool = False,
) -> Path:
    """Write a macOS LaunchAgent plist atomically into `~/Library/LaunchAgents` (and optionally bootstrap)."""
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
    if bootstrap and os.name == "posix" and hasattr(os, "getuid"):
        uid = os.getuid()
        subprocess.run(
            ["launchctl", "bootout", f"gui/{uid}", str(dst)],
            capture_output=True,
            timeout=5,
            check=False,
        )
        proc = subprocess.run(
            ["launchctl", "bootstrap", f"gui/{uid}", str(dst)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            raise AutoError("LAUNCHD_BOOTSTRAP_FAILED")
    return dst
