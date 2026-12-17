#!/usr/bin/env python3
"""End-to-end media QA regression harness (3s 60fps glitch clip -> media.reel-qa).

Supports:
  --mode stub : Offline CI check using a deterministic stub GD2 client (zero network)
  --mode live : Paid live GD2 check (requires configured GD2 key & user consent)

Synthesizes a 3.0s 60fps MP4 clip containing a 0.35s black-frame glitch at 0.80-1.15s
(using ffmpeg when available, or a minimal MP4 header fallback in stub mode), runs
`dispatch_v2("decide_run", {"recipe": "media.reel-qa", ...})`, and verifies:
  - native StaticMediaProcessing 0-3s @ 8fps part forwarded
  - defect probability >= 0.95 (or expected quarantine/defect action)
  - reservation honesty ratio T_reserve / T_billed in [1.05, 2.0]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2.gd2 import GD2_MODEL, GD2Client  # noqa: E402
from jev_auto.v2.ledger import SpendLedger  # noqa: E402
from jev_auto.v2.mcp_v2 import dispatch_v2  # noqa: E402
from jev_auto.v2.user_policy import default_user_policy  # noqa: E402


def generate_glitch_clip(out_path: Path, *, allow_stub_fallback: bool = True) -> dict[str, Any]:
    """Generate a 3.0s 60fps MP4 clip with a 0.35s black-frame glitch (0.80s-1.15s)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-f", "lavfi",
            "-i", "color=c=#2563EB:size=640x360:rate=60:duration=3",
            "-f", "lavfi",
            "-i", "sine=frequency=440:duration=3",
            "-vf", "drawbox=x='100+120*t':y=120:w=120:h=120:color=white@1.0:t=fill,drawbox=x=0:y=0:w=iw:h=ih:color=black@1.0:t=fill:enable='between(t,0.80,1.25)'",
            "-af", "loudnorm=I=-14:TP=-2.0:LRA=7",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-shortest",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
        if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 1000:
            return {"generator": "ffmpeg", "duration_seconds": 3.0, "fps": 60, "glitch_window_s": [0.80, 1.15]}
    if not allow_stub_fallback:
        raise RuntimeError("FFMPEG_UNAVAILABLE_FOR_LIVE_HARNESS")
    # Minimal valid ftyp header for stub-mode CI when ffmpeg is absent
    out_path.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 512)
    return {"generator": "stub_mp4", "duration_seconds": 3.0, "fps": 60, "glitch_window_s": [0.80, 1.15]}


class _StubGlitchGD2:
    def __init__(self) -> None:
        self.last_media_parts: list[dict[str, Any]] | None = None

    def evaluate(self, state, questions, *, media_parts=None, allow_context=False, timeout_seconds=None):
        self.last_media_parts = list(media_parts or ())
        answers: dict[str, Any] = {}
        for qid, q in questions.items():
            if "sentinel" in qid and "pos" in qid:
                answers[qid] = {"type": "noul", "noul": 0.99}
            elif "sentinel" in qid and "neg" in qid:
                answers[qid] = {"type": "noul", "noul": 0.01}
            elif q["type"] == "noul":
                is_glitch = "glitch" in qid.lower()
                is_positive = any(tok in qid.lower() for tok in ("legible", "clean", "sustained"))
                answers[qid] = {"type": "noul", "noul": 0.97 if is_glitch else (0.90 if is_positive else 0.05)}
            elif q["type"] == "choice":
                opts = list(q["criteria"].keys()) if isinstance(q["criteria"], dict) else list(q["criteria"])
                probs = {k: (0.92 if i == 0 else 0.08 / max(1, len(opts) - 1)) for i, k in enumerate(opts)}
                answers[qid] = {"type": "choice", "choice": opts[0], "probabilities": probs, "confidence": 0.92}
            elif q["type"] == "score":
                levels = len(q["criteria"])
                # Consistent polarity twins for a glitched clip: low positive quality (1), high defect severity (3)
                target_bucket = (levels - 2) if qid.endswith("_neg") else (1 if qid.endswith("_pos") else levels - 1)
                probs = {str(i): (0.92 if i == target_bucket else 0.08 / max(1, levels - 1)) for i in range(levels)}
                score = sum(int(k) * v for k, v in probs.items())
                answers[qid] = {"type": "score", "score": score, "probabilities": probs, "confidence": 0.92}
        # Realistic billed tokens matching live GD2 breakdown (~3,329 tokens for 3s 8fps low-res reel)
        return {
            "provider": GD2_MODEL,
            "model_requested": GD2_MODEL,
            "model_served": None,
            "answers": answers,
            "usage": {"input_tokens": 3329, "output_tokens": 0, "by_modality": {"image": 1584, "audio": 319, "text": 1426}},
            "elapsed_ms": 18,
        }


def run_harness(*, mode: str = "stub", archive_path: Path | None = None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="qdl-media-e2e-") as td:
        tmp = Path(td)
        clip = tmp / "glitch_3s_60fps.mp4"
        clip_meta = generate_glitch_clip(clip, allow_stub_fallback=(mode == "stub"))

        pol = default_user_policy()
        pol["enabled"] = True
        pol["default_data_classification"] = "internal-minimized"
        pol["media_egress"] = "allow_paid_cloud"
        pol["cloud_providers_enabled"] = [GD2_MODEL]
        pol["overlay_packs_dir"] = str(tmp / "no_ov")

        spend = SpendLedger(tmp / "v2_spend_ledger.sqlite3", monthly_cap_usd=3.0)
        client: Any = _StubGlitchGD2() if mode == "stub" else GD2Client()
        res = dispatch_v2(
            "decide_run",
            {
                "recipe": "media.reel-qa",
                "input": "Inspect the 0-3s opening hook for any visual glitch, black frames, or abrupt frame drops.",
                "files": [str(clip)],
                "facts": {
                    "duration_seconds": 3.0,
                    "ocr_boxes": [],
                    "opening_blink_detected": False,
                    "safe_zone_violation": False,
                    "polarity_twin_failed": False,
                },
            },
            base=tmp,
            gd2_client=client,
            spend_ledger=spend,
            policy_override=pol,
        )
        honesty = spend.reservation_honesty_telemetry()
        ratio = honesty.get("median_ratio")
        # Locked acceptance interval [1.05, 2.00]
        ratio_ok = ratio is not None and 1.05 <= float(ratio) <= 2.0
        q_probs = res.get("question_probs") or {}
        defect_prob = q_probs.get("q_hook_visual_glitch")
        defect_detected = isinstance(defect_prob, (int, float)) and float(defect_prob) >= 0.95
        by_mod = (res.get("usage") or {}).get("by_modality") or {}
        if isinstance(client, _StubGlitchGD2):
            parts = client.last_media_parts or []
            media_forwarded = bool(
                parts
                and parts[0].get("type") == "video"
                and parts[0].get("processing", {}).get("type") == "static"
                and parts[0].get("processing", {}).get("fps") == 8.0
                and int(by_mod.get("image", 0)) > 0
            )
        else:
            # In live mode, verify native video frames were actually billed by GD2.
            media_forwarded = int(by_mod.get("image", 0)) > 0
        action_ok = res.get("action") in ("fix_hook", "fix_visuals", "fix_audio")
        report = {
            "ok": bool(
                media_forwarded
                and res.get("receipt_sha256")
                and ratio_ok
                and defect_detected
                and action_ok
            ),
            "mode": mode,
            "clip": clip_meta,
            "result": res,
            "defect_probability": defect_prob,
            "defect_detected": defect_detected,
            "media_forwarded": media_forwarded,
            "honesty_telemetry": honesty,
            "ratio_in_expected_band": ratio_ok,
        }
        if archive_path is not None:
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            archive_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Qualixar Decision Layer media.reel-qa E2E harness")
    parser.add_argument("--mode", choices=("stub", "live"), default="stub")
    parser.add_argument("--archive", type=Path, default=None)
    ns = parser.parse_args(argv)
    report = run_harness(mode=ns.mode, archive_path=ns.archive)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
