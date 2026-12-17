"""Broker Fact Registry, Fact Provenance, and Declarative Measurement Producers (F-016, STRAT-04).

Every rule fact referenced by a built-in v2 recipe or user overlay MUST be
declared in `BROKER_FACTS`, `CALLER_FACTS_ALLOWED`, or the overlay's explicit
`caller_facts` list. Release rules targeting `high_impact_actions` cannot rely
on `caller_asserted` facts (STRAT-04).
"""

from __future__ import annotations

import hashlib
import os
import re
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..common import AutoError, canonical
from .tools_path import find_tool

PROVENANCE_BROKER_MEASURED = "broker_measured"
PROVENANCE_BROKER_TEST = "broker_test"
PROVENANCE_HUMAN = "human"
PROVENANCE_CALLER_ASSERTED = "caller_asserted"

VALID_PROVENANCES = frozenset({
    PROVENANCE_BROKER_MEASURED,
    PROVENANCE_BROKER_TEST,
    PROVENANCE_HUMAN,
    PROVENANCE_CALLER_ASSERTED,
})


@dataclass(frozen=True)
class FactSpec:
    name: str
    producer: str
    expected_type: type | tuple[type, ...]
    high_impact_safe: bool = True
    provenance: str = PROVENANCE_BROKER_MEASURED


BROKER_FACTS: dict[str, FactSpec] = {
    # Media QA & Thumbnail facts
    "ocr_tpi_flagged": FactSpec("ocr_tpi_flagged", "ocr_tpi_gate", bool),
    "polarity_twin_failed": FactSpec("polarity_twin_failed", "polarity_twin_gate", bool),
    "opening_blink_detected": FactSpec("opening_blink_detected", "ffmpeg_blackdetect", bool),
    "safe_zone_violation": FactSpec("safe_zone_violation", "ocr_safe_zone_gate", bool),
    "clipping_detected": FactSpec("clipping_detected", "ffmpeg_dsp_gate", bool),
    "lufs_out_of_range": FactSpec("lufs_out_of_range", "ffmpeg_dsp_gate", bool),
    "silence_gap_detected": FactSpec("silence_gap_detected", "ffmpeg_dsp_gate", bool),
    "budget_within_offline_cap": FactSpec("budget_within_offline_cap", "media_budget_gate", bool),
    "meets_4k_spec": FactSpec("meets_4k_spec", "image_dimensions", bool),
    "mobile_preview_legible": FactSpec("mobile_preview_legible", "ocr_mobile_legibility", bool),
    "candidate_count": FactSpec("candidate_count", "media_asset_counter", int),
    # Analytics facts
    "browse_impressions_ge_2500": FactSpec("browse_impressions_ge_2500", "analytics_statistical_floors", bool),
    "projected_14d_impressions_ge_3500": FactSpec("projected_14d_impressions_ge_3500", "analytics_statistical_floors", bool),
    "power_gate_met_for_split": FactSpec("power_gate_met_for_split", "analytics_power_gate", bool),
    "eb_conservative_floor_above_prior": FactSpec("eb_conservative_floor_above_prior", "empirical_bayes_shrinkage", bool),
    "cliff_window_within_budget": FactSpec("cliff_window_within_budget", "retention_cliff_builder", bool),
    "duration_ge_60s": FactSpec("duration_ge_60s", "analytics_statistical_floors", bool),
    "organic_views_ge_200": FactSpec("organic_views_ge_200", "analytics_statistical_floors", bool),
    "paid_traffic_stripped": FactSpec("paid_traffic_stripped", "analytics_organic_strip", bool),
    "ctr_below_channel_eb_floor": FactSpec("ctr_below_channel_eb_floor", "empirical_bayes_shrinkage", bool),
    "demand_quorum_met": FactSpec("demand_quorum_met", "comment_demand_gate", bool),
    "has_min_impressions_floor": FactSpec("has_min_impressions_floor", "analytics_statistical_floors", bool),
    "has_min_views_floor": FactSpec("has_min_views_floor", "analytics_statistical_floors", bool),
    "retention_30s_below_floor": FactSpec("retention_30s_below_floor", "analytics_retention_gate", bool),
    "demand_score_positive": FactSpec("demand_score_positive", "comment_demand_gate", bool),
    "pii_and_links_stripped": FactSpec("pii_and_links_stripped", "comment_demand_gate", bool),
    "sybil_quorum_met": FactSpec("sybil_quorum_met", "comment_demand_gate", bool),
    "unique_clean_authors_ge_3": FactSpec("unique_clean_authors_ge_3", "comment_demand_gate", bool),
    # Engineering facts
    "tests_passed": FactSpec("tests_passed", "broker_test_evidence", bool, True, PROVENANCE_BROKER_TEST),
    "has_fresh_receipt": FactSpec("has_fresh_receipt", "calibration_ledger", bool, True, PROVENANCE_BROKER_MEASURED),
    "deterministic_requires_full": FactSpec("deterministic_requires_full", "diff_blast_pregate", bool),
    "phase_oscillation": FactSpec("phase_oscillation", "loop_watch", bool),
    "break_count": FactSpec("break_count", "loop_watch", int),
    "bin_certified": FactSpec("bin_certified", "certified_holm_bins", bool),
    "span_exists": FactSpec("span_exists", "claim_span_verifier", bool),
}

CALLER_FACTS_ALLOWED: frozenset[str] = frozenset({
    "cliff_start_s",
    "cliff_end_s",
    "duration_seconds",
    "claims",
    "source_text",
    "changed_files",
    "comments",
    "organic_browse_impressions",
    "browse_impressions",
    "projected_14d_impressions",
    "organic_views",
    "impressions",
    "views",
    "clicks",
    "paid_impressions",
    "paid_views",
    "baseline_ctr",
    "mde_rel",
    "retention_30s",
    "retention_30s_floor",
    "prior_mean",
    "prior_concentration",
    "volumedetect_stderr",
    "ebur128_stderr",
    "silencedetect_stderr",
    "ocr_boxes",
    "ocr_lines",
    "video_duration_seconds",
    "hook_fps",
    "body_fps",
    "media_resolution",
})

_BLACK_START_RE = re.compile(r"black_start:([0-9.]+)\s+black_end:([0-9.]+)\s+black_duration:([0-9.]+)")
_FREEZE_DUR_RE = re.compile(r"freeze_duration:\s*([0-9.]+)")
_EBUR_I_RE = re.compile(r"^\s*I:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*LUFS", re.MULTILINE)
_SSIM_ALL_RE = re.compile(r"All:([0-9.]+)")


def extract_fact_names_from_condition(cond: Any, out: set[str] | None = None) -> set[str]:
    acc = out if out is not None else set()
    if not isinstance(cond, Mapping):
        return acc
    op = cond.get("op", "")
    if isinstance(op, str) and op.startswith("fact_") and isinstance(cond.get("fact"), str):
        acc.add(cond["fact"])
    for child in cond.get("conditions") or ():
        extract_fact_names_from_condition(child, acc)
    if "condition" in cond:
        extract_fact_names_from_condition(cond["condition"], acc)
    return acc


def probe_image_dimensions(file_path: Path) -> tuple[int, int] | None:
    """Read image (width, height) from PNG/JPEG header or ffprobe without external Python libs."""
    try:
        head = file_path.read_bytes()[:65536]
    except OSError:
        return None
    # PNG: bytes 16..24 big-endian w, h
    if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", head[16:24])
        if w > 0 and h > 0:
            return int(w), int(h)
    # JPEG: parse SOF0..SOF3 markers
    if len(head) >= 4 and head[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(head):
            if head[i] != 0xFF:
                i += 1
                continue
            marker = head[i + 1]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3):
                h, w = struct.unpack(">HH", head[i + 5 : i + 9])
                if w > 0 and h > 0:
                    return int(w), int(h)
                break
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                i += 2
                continue
            seg_len = struct.unpack(">H", head[i + 2 : i + 4])[0]
            if seg_len < 2:
                break
            i += 2 + seg_len
    ffprobe = find_tool("ffprobe")
    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe, "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0",
                    str(file_path),
                ],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if proc.returncode == 0 and "x" in proc.stdout:
                parts = proc.stdout.strip().splitlines()[0].split("x")
                if len(parts) == 2:
                    return int(parts[0]), int(parts[1])
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    return None


def producer_image_dimensions(file_path: Path, *, min_w: int = 3840, min_h: int = 2160) -> dict[str, Any]:
    dims = probe_image_dimensions(file_path)
    if dims is None:
        return {"value": False, "measured": False, "width": 0, "height": 0}
    w, h = dims
    return {
        "value": bool(w >= int(min_w) and h >= int(min_h)),
        "measured": True,
        "width": w,
        "height": h,
    }


def producer_ffmpeg_black_frames(
    file_path: Path,
    *,
    max_window_s: float = 0.6,
    min_duration: float = 0.05,
    pix_th: float = 0.10,
    max_start_s: float = 0.5,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Detect opening blink / black frames via `ffmpeg blackdetect` (F-016, STRAT-04)."""
    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        return {"value": None, "measured": False, "reason": "FFMPEG_UNAVAILABLE"}
    cmd = [
        ffmpeg, "-hide_banner", "-nostats", "-t", f"{float(max_window_s):.3f}",
        "-i", str(file_path),
        "-vf", f"blackdetect=d={float(min_duration):.3f}:pix_th={float(pix_th):.3f}",
        "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=float(timeout_s), check=False)
    except (OSError, subprocess.TimeoutExpired):
        return {"value": None, "measured": False, "reason": "FFMPEG_TIMEOUT"}
    stderr = proc.stderr or ""
    hits = [
        (float(m.group(1)), float(m.group(2)), float(m.group(3)))
        for m in _BLACK_START_RE.finditer(stderr)
    ]
    detected = any(start < float(max_start_s) for start, _end, _dur in hits)
    return {
        "value": detected,
        "measured": True,
        "hits": hits[:10],
        "evidence_sha256": hashlib.sha256(stderr.encode("utf-8", errors="ignore")).hexdigest(),
    }


def producer_ffmpeg_freeze(
    file_path: Path,
    *,
    min_duration: float = 0.5,
    noise_db: float = -60.0,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        return {"value": None, "measured": False, "reason": "FFMPEG_UNAVAILABLE"}
    cmd = [
        ffmpeg, "-hide_banner", "-nostats", "-i", str(file_path),
        "-vf", f"freezedetect=n={float(noise_db)}dB:d={float(min_duration):.3f}",
        "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=float(timeout_s), check=False)
    except (OSError, subprocess.TimeoutExpired):
        return {"value": None, "measured": False, "reason": "FFMPEG_TIMEOUT"}
    stderr = proc.stderr or ""
    durs = [float(m.group(1)) for m in _FREEZE_DUR_RE.finditer(stderr)]
    return {
        "value": bool(durs),
        "measured": True,
        "freeze_durations": durs[:10],
        "evidence_sha256": hashlib.sha256(stderr.encode("utf-8", errors="ignore")).hexdigest(),
    }


def producer_ffmpeg_loudness(
    file_path: Path,
    *,
    target_lufs: float = -14.0,
    tolerance: float = 2.5,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        return {"value": None, "measured": False, "reason": "FFMPEG_UNAVAILABLE"}
    cmd = [
        ffmpeg, "-hide_banner", "-nostats", "-i", str(file_path),
        "-af", "ebur128=peak=true", "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=float(timeout_s), check=False)
    except (OSError, subprocess.TimeoutExpired):
        return {"value": None, "measured": False, "reason": "FFMPEG_TIMEOUT"}
    stderr = proc.stderr or ""
    matches = list(_EBUR_I_RE.finditer(stderr))
    if not matches:
        return {"value": None, "measured": False, "reason": "NO_AUDIO_LOUDNESS"}
    lufs = float(matches[-1].group(1))
    ok = abs(lufs - float(target_lufs)) <= float(tolerance)
    return {
        "value": ok,
        "measured": True,
        "integrated_lufs": lufs,
        "evidence_sha256": hashlib.sha256(stderr.encode("utf-8", errors="ignore")).hexdigest(),
    }


def _rgb_to_hsv(r: int, g: int, b: int) -> tuple[float, float, float]:
    rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
    mx = max(rf, gf, bf)
    mn = min(rf, gf, bf)
    df = mx - mn
    if df == 0.0:
        h = 0.0
    elif mx == rf:
        h = (60.0 * ((gf - bf) / df) + 360.0) % 360.0
    elif mx == gf:
        h = (60.0 * ((bf - rf) / df) + 120.0) % 360.0
    else:
        h = (60.0 * ((rf - gf) / df) + 240.0) % 360.0
    s = 0.0 if mx == 0.0 else (df / mx)
    return h, s, mx


def producer_ffmpeg_color_fraction(
    file_path: Path,
    *,
    hue_range: Sequence[float] = (150.0, 195.0),
    sat_min: float = 0.35,
    val_min: float = 0.25,
    exclude_bboxes: Sequence[Sequence[float]] = (),
    sample_fps: float = 1.0,
    max_fraction: float = 0.002,
    invert_for_ok: bool = False,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Measure fraction of sampled pixels inside an HSV hue band outside excluded boxes (STRAT-04)."""
    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        return {"value": None, "measured": False, "reason": "FFMPEG_UNAVAILABLE"}
    w_s, h_s = 160, 90
    vf = f"fps={max(0.1, float(sample_fps)):.3f},scale={w_s}:{h_s}:flags=area"
    if file_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".heic", ".heif"):
        vf = f"scale={w_s}:{h_s}:flags=area"
    cmd = [
        ffmpeg, "-hide_banner", "-v", "error", "-i", str(file_path),
        "-vf", vf, "-frames:v", "12", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=float(timeout_s), check=False)
    except (OSError, subprocess.TimeoutExpired):
        return {"value": None, "measured": False, "reason": "FFMPEG_TIMEOUT"}
    raw = proc.stdout or b""
    frame_bytes = w_s * h_s * 3
    if len(raw) < frame_bytes:
        return {"value": None, "measured": False, "reason": "NO_VIDEO_FRAMES"}
    n_frames = len(raw) // frame_bytes
    h_lo, h_hi = float(hue_range[0]), float(hue_range[1])
    total_px = 0
    matched_px = 0
    norm_boxes = [
        (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        for b in exclude_bboxes
        if isinstance(b, Sequence) and len(b) == 4
    ]
    for fi in range(n_frames):
        base = fi * frame_bytes
        for y in range(h_s):
            yn = y / float(h_s)
            row_off = base + y * w_s * 3
            for x in range(w_s):
                xn = x / float(w_s)
                if any(bx0 <= xn <= bx1 and by0 <= yn <= by1 for bx0, by0, bx1, by1 in norm_boxes):
                    continue
                idx = row_off + x * 3
                hv, sv, vv = _rgb_to_hsv(raw[idx], raw[idx + 1], raw[idx + 2])
                total_px += 1
                if sv >= float(sat_min) and vv >= float(val_min):
                    in_band = (h_lo <= hv <= h_hi) if h_lo <= h_hi else (hv >= h_lo or hv <= h_hi)
                    if in_band:
                        matched_px += 1
    frac = (matched_px / float(total_px)) if total_px > 0 else 0.0
    exceeded = frac > float(max_fraction)
    val = (not exceeded) if invert_for_ok else exceeded
    return {
        "value": bool(val),
        "measured": True,
        "fraction": round(frac, 6),
        "matched_pixels": matched_px,
        "total_pixels": total_px,
        "params": {
            "hue_range": [h_lo, h_hi],
            "sat_min": float(sat_min),
            "val_min": float(val_min),
            "max_fraction": float(max_fraction),
        },
        "evidence_sha256": hashlib.sha256(canonical({"frac": round(frac, 6), "frames": n_frames})).hexdigest(),
    }


def producer_ffmpeg_ssim_to_reference(
    file_path: Path,
    *,
    reference_path: str | Path,
    window: Sequence[float] | None = None,
    min_ssim: float = 0.92,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Compare a media file (or time window) against a reference frame using FFmpeg SSIM (STRAT-04)."""
    ffmpeg = find_tool("ffmpeg")
    ref = Path(reference_path).expanduser()
    if not ffmpeg or not ref.is_file():
        return {"value": False, "measured": False, "reason": "SSIM_INPUT_UNAVAILABLE"}
    cmd = [ffmpeg, "-hide_banner", "-nostats"]
    if window and len(window) == 2:
        cmd += ["-ss", f"{float(window[0]):.3f}", "-t", f"{max(0.1, float(window[1]) - float(window[0])):.3f}"]
    cmd += [
        "-i", str(file_path), "-i", str(ref),
        "-lavfi", "[0:v]scale=320:180[a];[1:v]scale=320:180[b];[a][b]ssim",
        "-frames:v", "1", "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=float(timeout_s), check=False)
    except (OSError, subprocess.TimeoutExpired):
        return {"value": False, "measured": False, "reason": "FFMPEG_TIMEOUT"}
    stderr = proc.stderr or ""
    m = _SSIM_ALL_RE.search(stderr)
    if not m:
        return {"value": False, "measured": False, "reason": "SSIM_PARSE_FAILED"}
    score = float(m.group(1))
    return {
        "value": bool(score >= float(min_ssim)),
        "measured": True,
        "ssim": score,
        "evidence_sha256": hashlib.sha256(stderr.encode("utf-8", errors="ignore")).hexdigest(),
    }


def producer_ocr_region_text(
    file_path: Path,
    *,
    bbox_fraction: Sequence[float] = (0.0, 0.0, 1.0, 1.0),
    pattern: str = "",
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Run Tesseract OCR on a normalized region of an image and match a regex pattern (STRAT-04)."""
    tesseract = find_tool("tesseract")
    ffmpeg = find_tool("ffmpeg")
    if not tesseract or not ffmpeg:
        return {"value": None, "measured": False, "reason": "OCR_TOOL_UNAVAILABLE"}
    import tempfile

    x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in bbox_fraction[:4]]
    w_f = max(0.01, x1 - x0)
    h_f = max(0.01, y1 - y0)
    with tempfile.TemporaryDirectory(prefix="qdl-ocr-reg-") as td:
        crop = Path(td) / "crop.png"
        vf = f"crop=iw*{w_f:.4f}:ih*{h_f:.4f}:iw*{x0:.4f}:ih*{y0:.4f},scale=iw*3:ih*3:flags=lanczos,format=gray"
        try:
            subprocess.run(
                [ffmpeg, "-hide_banner", "-v", "error", "-y", "-i", str(file_path), "-vf", vf, "-frames:v", "1", str(crop)],
                capture_output=True,
                timeout=float(timeout_s),
                check=False,
            )
            if not crop.is_file():
                return {"value": None, "measured": False, "reason": "CROP_FAILED"}
            proc = subprocess.run(
                [tesseract, str(crop), "stdout", "--psm", "6"],
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return {"value": None, "measured": False, "reason": "OCR_TIMEOUT"}
        txt = (proc.stdout or "").strip()
        matched = bool(re.search(pattern, txt, re.IGNORECASE)) if pattern else bool(txt)
        return {
            "value": matched,
            "measured": True,
            "text_len": len(txt),
            "evidence_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
        }


def run_declarative_producers(
    recipe: Mapping[str, Any],
    admitted_media_paths: Sequence[Path],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Execute declarative `fact_producers` declared on an overlay or recipe (STRAT-04).

    Runs ONLY on already-admitted local media files. Returns `(facts, provenance_map)`.
    """
    specs = recipe.get("fact_producers")
    if not isinstance(specs, Mapping) or not specs or not admitted_media_paths:
        return {}, {}
    primary = admitted_media_paths[0]
    facts_out: dict[str, Any] = {}
    prov_out: dict[str, dict[str, Any]] = {}
    for fact_name, cfg in specs.items():
        if not isinstance(fact_name, str) or not isinstance(cfg, Mapping):
            continue
        ptype = str(cfg.get("type", ""))
        params = dict(cfg.get("params") or {})
        res: dict[str, Any] | None = None
        if ptype == "ffmpeg_color_fraction":
            res = producer_ffmpeg_color_fraction(primary, **params)
        elif ptype == "ffmpeg_black_frames":
            res = producer_ffmpeg_black_frames(primary, **params)
        elif ptype == "ffmpeg_freeze":
            res = producer_ffmpeg_freeze(primary, **params)
        elif ptype == "ffmpeg_loudness":
            res = producer_ffmpeg_loudness(primary, **params)
        elif ptype == "ffmpeg_ssim_to_reference":
            res = producer_ffmpeg_ssim_to_reference(primary, **params)
        elif ptype == "image_dimensions":
            res = producer_image_dimensions(primary, **params)
        elif ptype == "ocr_region_text":
            res = producer_ocr_region_text(primary, **params)
        else:
            raise AutoError(f"UNKNOWN_FACT_PRODUCER:{ptype}")
        if res is not None and res.get("measured"):
            facts_out[fact_name] = res["value"]
            prov_out[fact_name] = {
                "value": res["value"],
                "provenance": PROVENANCE_BROKER_MEASURED,
                "producer": ptype,
                "params": params,
                "evidence_sha256": res.get("evidence_sha256"),
            }
    return facts_out, prov_out
