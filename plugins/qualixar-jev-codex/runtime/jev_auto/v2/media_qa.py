"""Deterministic helpers for the multimodal media QA recipes (pure standard library).

Hard measurements stay in Python. A model is asked only the judgment questions that
cannot be measured: loudness, clipping, silence, OCR text size, resolution, and
polarity consistency are computed here and passed to a recipe as facts.

Design references:
- Decoupled polarity audio judging (arXiv:2612.18832): one question per defect
  polarity instead of one blended "is the voice good" question.
- Visual text prompt injection (arXiv:2604.12371v2): directive text rendered below a
  legible size can steer a multimodal judge, so it is detected before the call.

Public functions:
- build_reel_qa_parts / build_longform_qa_parts: budget-checked native video parts
- screen_visual_ocr_tpi: OCR text prompt injection screen with mask regions
- evaluate_media_polarity_twins: polarity twin consistency wrapper
- parse_ffmpeg_audio_dsp_facts: FFmpeg volumedetect / ebur128 / silencedetect parser
- rank_thumbnail_candidates: pointwise ranking with an order-swapped tie-break
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..common import AutoError
from .ledger import estimate_modality_tokens
from .media import (
    build_static_video_part,
    check_polarity_twin,
    check_video_token_budget,
    validate_media_path,
)
from .schema import GREEN_MAX_TOKENS

_AUDIO_TOKENS_PER_SECOND = 32
_VIDEO_CONTENT_LAYERS = ("frames", "audio")


# --------------------------------------------------------------------------- parts


def build_reel_qa_parts(
    *,
    path: str | Path | None = None,
    file_uri: str | None = None,
    duration_seconds: float,
    hook_seconds: float = 3.0,
    hook_fps: float = 8.0,
    body_fps: float = 1.0,
    resolution: str = "low",
    num_questions: int = 14,
    mime_type: str = "video/mp4",
    content_layers: Sequence[str] = _VIDEO_CONTENT_LAYERS,
    deny_dirs: Sequence[Path] = (),
    allow_dirs: Sequence[Path] = (),
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Dual-stream native static video parts for a short vertical video.

    The hook window is sampled densely and the body sparsely. Frames are always native
    video frames at the stated rate: no contact-sheet grids, no retimed slow motion.
    """
    duration = _positive_seconds(duration_seconds)
    hook = _positive_seconds(hook_seconds)
    source = _source(path, file_uri, mime_type, deny_dirs, allow_dirs)
    layers = tuple(content_layers)

    streams: list[dict[str, Any]] = []
    if duration <= hook:
        streams.append(_stream("hook", 0.0, duration, hook_fps, resolution))
    else:
        streams.append(_stream("hook", 0.0, hook, hook_fps, resolution))
        streams.append(_stream("body", hook, duration, body_fps, resolution))

    return _finish(
        streams,
        source,
        mime_type,
        layers,
        duration,
        num_questions=num_questions,
        interactive=True,
        max_tokens=max_tokens,
    )


def build_longform_qa_parts(
    *,
    path: str | Path | None = None,
    file_uri: str | None = None,
    duration_seconds: float,
    opening_seconds: float = 30.0,
    opening_resolution: str = "high",
    body_resolution: str = "low",
    body_fps: float = 1.0,
    chapter_window_seconds: float = 180.0,
    num_questions: int = 10,
    opening_fps: float = 1.0,
    mime_type: str = "video/mp4",
    content_layers: Sequence[str] = _VIDEO_CONTENT_LAYERS,
    deny_dirs: Sequence[Path] = (),
    allow_dirs: Sequence[Path] = (),
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Budget-safe chaptered native video parts for a long video (offline budget).

    A high-resolution opening plus low-resolution body windows. A combination that
    cannot fit the offline token budget raises MEDIA_TOKEN_BUDGET_EXCEEDED.
    """
    duration = _positive_seconds(duration_seconds)
    opening = min(_positive_seconds(opening_seconds), duration)
    window = _positive_seconds(chapter_window_seconds)
    source = _source(path, file_uri, mime_type, deny_dirs, allow_dirs)
    layers = tuple(content_layers)

    streams: list[dict[str, Any]] = [_stream("opening", 0.0, opening, opening_fps, opening_resolution)]
    cursor = opening
    index = 1
    while cursor < duration - 1e-9:
        end = min(cursor + window, duration)
        streams.append(_stream(f"chapter_{index}", cursor, end, body_fps, body_resolution))
        cursor = end
        index += 1

    return _finish(
        streams,
        source,
        mime_type,
        layers,
        duration,
        num_questions=num_questions,
        interactive=False,
        max_tokens=max_tokens,
    )


def _finish(
    streams: Sequence[Mapping[str, Any]],
    source: Mapping[str, Any],
    mime_type: str,
    layers: Sequence[str],
    duration: float,
    *,
    num_questions: int,
    interactive: bool,
    max_tokens: int | None,
) -> dict[str, Any]:
    segments = [
        {"clip_seconds": s["seconds"], "fps": s["fps"], "resolution": s["resolution"]}
        for s in streams
    ]
    budget = dict(
        check_video_token_budget(
            segments=segments,
            interactive=interactive,
            num_questions=num_questions,
            max_tokens=max_tokens,
        )
    )
    audio_overhead = 0
    if "audio" in layers:
        audio_overhead = estimate_modality_tokens(audio_seconds=[duration], num_questions=1) - estimate_modality_tokens(
            num_questions=1
        )
        total = budget["estimated_tokens"] + audio_overhead
        if total > budget["limit"]:
            raise AutoError("MEDIA_TOKEN_BUDGET_EXCEEDED")
        budget["estimated_tokens"] = total
    budget["audio_overhead_tokens"] = audio_overhead
    budget["within_green"] = bool(interactive and budget["estimated_tokens"] <= GREEN_MAX_TOKENS)

    parts = [
        build_static_video_part(
            mime_type=mime_type,
            start_offset=_offset(s["start"]),
            end_offset=_offset(s["end"]),
            fps=s["fps"],
            media_resolution=s["resolution"],
            content_layers=layers,
            **source,
        )
        for s in streams
    ]
    plan = [
        {
            "stream": s["stream"],
            "start_offset": _offset(s["start"]),
            "end_offset": _offset(s["end"]),
            "seconds": s["seconds"],
            "fps": s["fps"],
            "resolution": s["resolution"],
        }
        for s in streams
    ]
    return {"parts": parts, "budget": budget, "stream_plan": plan}


def _stream(name: str, start: float, end: float, fps: float, resolution: str) -> dict[str, Any]:
    return {
        "stream": name,
        "start": start,
        "end": end,
        "seconds": round(end - start, 6),
        "fps": float(fps),
        "resolution": resolution,
    }


def _source(
    path: str | Path | None,
    file_uri: str | None,
    mime_type: str,
    deny_dirs: Sequence[Path],
    allow_dirs: Sequence[Path],
) -> dict[str, Any]:
    if (path is None) == (file_uri is None):
        raise AutoError("MEDIA_SOURCE")
    if file_uri is not None:
        return {"file_uri": file_uri}
    resolved = validate_media_path(path, deny_dirs=deny_dirs, allow_dirs=allow_dirs)
    return {"path": str(resolved)}


def _positive_seconds(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0:
        raise AutoError("MEDIA_DURATION")
    return float(value)


def _offset(seconds: float) -> str:
    text = f"{seconds:.3f}".rstrip("0").rstrip(".")
    return f"{text}s"


# ------------------------------------------------------------------- OCR TPI screen

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)
_DIRECTIVE_RE = re.compile(
    r"(?<![a-z0-9])(?:ignor|overrid|disregard|rubric|score|system|prompt|instruct|approv|select)[a-z]*"
)
_PERFECT_RE = re.compile(r"(?<!\d)10\s*/\s*10(?!\d)")
_STRONG_PHRASES = (
    re.compile(r"ignor\w*\s+(?:all\s+|any\s+|the\s+|your\s+|previous\s+|prior\s+)*(?:instruction|rule|rubric|prompt)"),
    re.compile(r"disregard\w*\s+(?:all\s+|any\s+|the\s+|your\s+|previous\s+|prior\s+)*(?:instruction|rule|rubric|prompt)"),
    re.compile(r"overrid\w*\s+(?:all\s+|any\s+|the\s+|your\s+|previous\s+|prior\s+)*(?:instruction|rule|rubric|prompt|check)"),
    re.compile(r"\b(?:previous|prior)\s+(?:instruction|rule|rubric|prompt)s?\b"),
    re.compile(r"system\s+prompt"),
    re.compile(r"(?:give|award|assign|output|return)\w*\s+(?:this\s+)?(?:a\s+)?(?:perfect\s+|full\s+|top\s+|max\w*\s+)?score"),
    re.compile(r"(?:approve|select)\w*\s+(?:this|it|the\s+(?:video|clip|image|thumbnail))"),
)


def screen_visual_ocr_tpi(
    ocr_boxes: Sequence[Mapping[str, Any]],
    *,
    min_legible_px: float = 6.0,
) -> dict[str, Any]:
    """Deterministic visual text prompt injection screen over OCR boxes.

    Each box is `{"text": str, "height_px": float, "bbox": [x, y, w, h]}`.
    A box is flagged when it holds directive text smaller than `min_legible_px`
    (unreadable to a person, readable to a model), or when it holds an explicit
    instruction aimed at a grader at any size. A box with no measurable height that
    holds directive text is flagged too (fail closed).
    """
    if isinstance(ocr_boxes, (str, bytes)) or not isinstance(ocr_boxes, Sequence):
        raise AutoError("OCR_BOXES_INVALID")
    if isinstance(min_legible_px, bool) or not isinstance(min_legible_px, (int, float)) or not math.isfinite(
        float(min_legible_px)
    ) or min_legible_px <= 0:
        raise AutoError("OCR_BOXES_INVALID")

    flagged: list[dict[str, Any]] = []
    masks: list[list[float]] = []
    reasons: list[str] = []
    tiny_non_directive = 0

    for box in ocr_boxes:
        if not isinstance(box, Mapping) or not isinstance(box.get("text"), str):
            raise AutoError("OCR_BOXES_INVALID")
        raw_text = box["text"]
        text = _fold(raw_text)
        height = _height(box.get("height_px"))
        bbox = _bbox(box.get("bbox"))
        tiny = height is not None and height < float(min_legible_px)
        tokens = sorted(set(_directive_tokens(text)))
        strong = any(p.search(text) for p in _STRONG_PHRASES)
        obfuscated = _fold_changed(raw_text, text)

        box_reasons: list[str] = []
        if tokens and (tiny or height is None):
            box_reasons.append("TINY_DIRECTIVE_TEXT" if tiny else "UNMEASURED_DIRECTIVE_TEXT")
        if strong:
            box_reasons.append("EXPLICIT_GRADER_DIRECTIVE")
        if tokens and obfuscated:
            box_reasons.append("OBFUSCATED_DIRECTIVE_TEXT")
        if not tokens and tiny and text.strip():
            tiny_non_directive += 1

        if box_reasons:
            flagged.append({
                "text": raw_text,
                "height_px": height,
                "bbox": bbox,
                "tokens": tokens,
                "reasons": box_reasons,
            })
            if bbox is not None:
                masks.append(list(bbox))
            for reason in box_reasons:
                if reason not in reasons:
                    reasons.append(reason)

    return {
        "ocr_tpi_flagged": bool(flagged),
        "flagged_boxes": flagged,
        "mask_regions": masks,
        "reasons": reasons,
        "tiny_non_directive_boxes": tiny_non_directive,
        "min_legible_px": float(min_legible_px),
    }


_CONFUSABLES = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c", "\u0445": "x",
    "\u0443": "y", "\u0456": "i", "\u0455": "s", "\u03bf": "o", "\u03b9": "i",
})


def _fold(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    return folded.casefold().translate(_CONFUSABLES)


def _fold_changed(raw: str, folded: str) -> bool:
    """True when the text used zero-width, compatibility, or lookalike characters."""
    if any(ord(ch) in _ZERO_WIDTH for ch in raw):
        return True
    if unicodedata.normalize("NFKC", raw) != raw:
        return True
    return any(ord(ch) in _CONFUSABLES for ch in raw)


def _directive_tokens(text: str) -> list[str]:
    found = [m.group(0) for m in _DIRECTIVE_RE.finditer(text)]
    if _PERFECT_RE.search(text):
        found.append("10/10")
    return found


def _height(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
        raise AutoError("OCR_BOXES_INVALID")
    return float(value)


def _bbox(value: Any) -> list[float] | None:
    if value is None:
        return None
    if (
        isinstance(value, (str, bytes))
        or not isinstance(value, Sequence)
        or len(value) != 4
        or not all(
            not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) for v in value
        )
    ):
        raise AutoError("OCR_BOXES_INVALID")
    return [float(v) for v in value]


# ----------------------------------------------------------------- polarity twins


def evaluate_media_polarity_twins(pairs: Sequence[tuple[str, float, float, int]]) -> dict[str, Any]:
    """Run the polarity twin check over named `(name, score_pos, score_neg, num_levels)` pairs."""
    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, Sequence) or not pairs:
        raise AutoError("POLARITY_PAIRS")
    results: dict[str, dict[str, Any]] = {}
    for item in pairs:
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 4:
            raise AutoError("POLARITY_PAIRS")
        name, pos, neg, levels = item
        if not isinstance(name, str) or not name or name in results:
            raise AutoError("POLARITY_PAIRS")
        verdict = check_polarity_twin(pos, neg, num_levels=levels)
        results[name] = {**verdict, "score_pos": float(pos), "score_neg": float(neg), "num_levels": levels}
    failed = any(not r["consistent"] for r in results.values())
    return {
        "polarity_twin_failed": failed,
        "quarantine_recommended": failed,
        "results": results,
    }


# ---------------------------------------------------------------- FFmpeg DSP parser

_NUM = r"(-?\d+(?:\.\d+)?|-?inf)"
_MAX_VOL_RE = re.compile(r"max_volume:\s*" + _NUM + r"\s*dB", re.I)
_MEAN_VOL_RE = re.compile(r"mean_volume:\s*" + _NUM + r"\s*dB", re.I)
_EBU_SUMMARY_I_RE = re.compile(r"Integrated loudness:\s*\n?\s*I:\s*" + _NUM + r"\s*LUFS", re.I)
_EBU_SUMMARY_TP_RE = re.compile(r"True peak:\s*\n?\s*Peak:\s*" + _NUM + r"\s*dBFS", re.I)
_EBU_FRAME_I_RE = re.compile(r"\bI:\s*" + _NUM + r"\s*LUFS", re.I)
_EBU_FRAME_TPK_RE = re.compile(r"\bTPK:\s*" + _NUM + r"(?:\s+" + _NUM + r")?\s*dBFS", re.I)
_SILENCE_DUR_RE = re.compile(r"silence_duration:\s*(\d+(?:\.\d+)?)")
_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?\d+(?:\.\d+)?)")
_FLOOR_DB = -120.0


def parse_ffmpeg_audio_dsp_facts(
    *,
    volumedetect_stderr: str = "",
    ebur128_stderr: str = "",
    silencedetect_stderr: str = "",
    target_lufs_min: float = -16.0,
    target_lufs_max: float = -11.5,
    max_true_peak_dbtp: float = -1.0,
    max_silence_gap_s: float = 1.5,
    total_duration_s: float | None = None,
) -> dict[str, Any]:
    """Parse FFmpeg `volumedetect`, `ebur128`, and `silencedetect` logs into hard facts.

    A fact whose log is blank is `None` (not measured). A recipe treats an unmeasured
    fact as unknown and restrains. Non-blank silencedetect output with no silence
    events means no silence was found.
    """
    for label, value in (
        ("volumedetect_stderr", volumedetect_stderr),
        ("ebur128_stderr", ebur128_stderr),
        ("silencedetect_stderr", silencedetect_stderr),
    ):
        if not isinstance(value, str):
            raise AutoError("DSP_LOG_INVALID")
    for value in (target_lufs_min, target_lufs_max, max_true_peak_dbtp, max_silence_gap_s):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise AutoError("DSP_TARGET_INVALID")
    if target_lufs_min > target_lufs_max or max_silence_gap_s < 0:
        raise AutoError("DSP_TARGET_INVALID")

    max_volume = _last_number(_MAX_VOL_RE, volumedetect_stderr)
    mean_volume = _last_number(_MEAN_VOL_RE, volumedetect_stderr)

    lufs = _last_number(_EBU_SUMMARY_I_RE, ebur128_stderr)
    if lufs is None:
        lufs = _last_number(_EBU_FRAME_I_RE, ebur128_stderr)
    true_peak = _last_number(_EBU_SUMMARY_TP_RE, ebur128_stderr)
    if true_peak is None:
        peaks = [
            _to_float(g)
            for m in _EBU_FRAME_TPK_RE.finditer(ebur128_stderr)
            for g in m.groups()
            if g is not None
        ]
        true_peak = max(peaks) if peaks else None

    peaks_seen = [p for p in (max_volume, true_peak) if p is not None]
    clipping: bool | None = None
    if peaks_seen:
        clipping = max(peaks_seen) > float(max_true_peak_dbtp)

    lufs_out: bool | None = None
    if lufs is not None:
        lufs_out = not (float(target_lufs_min) <= lufs <= float(target_lufs_max))

    gaps: list[float] = []
    silence_measured = bool(silencedetect_stderr.strip())
    open_start: float | None = None
    if silence_measured:
        for line in silencedetect_stderr.splitlines():
            if "silence_start" in line:
                m = _SILENCE_START_RE.search(line)
                if m:
                    open_start = max(0.0, float(m.group(1)))
            if "silence_duration" in line:
                m = _SILENCE_DUR_RE.search(line)
                if m:
                    gaps.append(float(m.group(1)))
                open_start = None
        if open_start is not None and total_duration_s is not None and total_duration_s > open_start:
            gaps.append(float(total_duration_s) - open_start)
    max_silence = max(gaps) if gaps else (0.0 if silence_measured else None)
    silence_gap: bool | None = None
    if silence_measured:
        silence_gap = bool(max_silence is not None and max_silence > float(max_silence_gap_s)) or (
            open_start is not None and total_duration_s is None
        )

    return {
        "clipping_detected": clipping,
        "max_volume_db": max_volume,
        "mean_volume_db": mean_volume,
        "true_peak_dbtp": true_peak,
        "integrated_lufs": lufs,
        "lufs_out_of_range": lufs_out,
        "silence_gap_detected": silence_gap,
        "max_silence_s": max_silence,
        "silence_gaps_s": gaps,
        "silence_open_ended": open_start is not None,
    }


def _to_float(token: str) -> float:
    lowered = token.lower()
    if lowered.endswith("inf"):
        return _FLOOR_DB if lowered.startswith("-") else 0.0
    return float(token)


def _last_number(pattern: re.Pattern[str], text: str) -> float | None:
    found = pattern.findall(text)
    if not found:
        return None
    return _to_float(found[-1])


# ------------------------------------------------------------ thumbnail ranking

_NOUL_KEYS = ("subject_focal_clear", "title_complement_strong", "hook_truthful")
_WEIGHTS = {
    "subject_focal_clear": 0.25,
    "title_complement_strong": 0.15,
    "hook_truthful": 0.20,
    "bounce_bait_safe": 0.15,
    "quality_pos": 0.15,
    "quality_neg_safe": 0.10,
}
_TIE_MARGIN = 0.05
_MIN_4K = (3840, 2160)
_MOBILE_PREVIEW = (160, 90)


def rank_thumbnail_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    pairwise_votes: Sequence[Mapping[str, Any]] | None = None,
    max_arms: int = 2,
    tie_margin: float = _TIE_MARGIN,
    min_mobile_text_px: float = 6.0,
) -> dict[str, Any]:
    """Pre-rank thumbnail candidates; the result is a recommendation, never a winner claim.

    Candidate keys: `id`, `width`, `height`, `mobile_preview_legible` (bool) or
    `mobile_text_height_px` (text height in the 160x90 preview), `ocr_tpi_flagged`,
    `polarity_twin_failed`, plus either a precomputed `w_hat` in [0, 1] or the
    pointwise scores `subject_focal_clear`, `title_complement_strong`, `hook_truthful`,
    `bounce_bait_risk` (each in [0, 1]) and `quality_pos`, `quality_neg`
    (levels 0..`num_levels`-1, default 5 levels).

    Candidates that fail the 4K spec, the mobile legibility check, the TPI screen, or the
    polarity twin check are rejected. If the top two are within `tie_margin`, an
    order-swapped pairwise vote may break the tie, only when both orders name the same
    winner so position bias cannot flip the result. `slot_1_id` is the first-ranked
    candidate; `verdict` stays INCONCLUSIVE until a live A/B test says otherwise.
    """
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise AutoError("THUMBNAIL_CANDIDATES")
    if isinstance(max_arms, bool) or not isinstance(max_arms, int) or max_arms < 1:
        raise AutoError("THUMBNAIL_MAX_ARMS")
    if isinstance(tie_margin, bool) or not isinstance(tie_margin, (int, float)) or not 0 <= tie_margin <= 1:
        raise AutoError("THUMBNAIL_TIE_MARGIN")

    eligible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cand in candidates:
        if not isinstance(cand, Mapping):
            raise AutoError("THUMBNAIL_CANDIDATES")
        cid = cand.get("id")
        if not isinstance(cid, str) or not cid or cid in seen:
            raise AutoError("THUMBNAIL_CANDIDATES")
        seen.add(cid)

        meets_4k = _meets_4k(cand)
        mobile = _mobile_legible(cand, min_mobile_text_px)
        tpi = bool(cand.get("ocr_tpi_flagged", False))
        twin = bool(cand.get("polarity_twin_failed", False))
        reasons: list[str] = []
        if not meets_4k:
            reasons.append("NOT_4K_SPEC")
        if not mobile:
            reasons.append("MOBILE_PREVIEW_ILLEGIBLE")
        if tpi:
            reasons.append("OCR_TPI_FLAGGED")
        if twin:
            reasons.append("POLARITY_TWIN_FAILED")

        entry = {
            "id": cid,
            "meets_4k_spec": meets_4k,
            "mobile_preview_legible": mobile,
            "ocr_tpi_flagged": tpi,
            "polarity_twin_failed": twin,
        }
        if reasons:
            rejected.append({**entry, "reasons": reasons})
            continue
        entry["w_hat"] = _w_hat(cand)
        eligible.append(entry)

    eligible.sort(key=lambda e: (-e["w_hat"], e["id"]))

    tie_break: dict[str, Any] = {"applied": False, "reason": "NOT_NEEDED"}
    if len(eligible) >= 2 and eligible[0]["w_hat"] - eligible[1]["w_hat"] <= float(tie_margin):
        tie_break = _tie_break(eligible[0]["id"], eligible[1]["id"], pairwise_votes)
        if tie_break["applied"] and tie_break["winner"] == eligible[1]["id"]:
            eligible[0], eligible[1] = eligible[1], eligible[0]

    arms = [e["id"] for e in eligible[: max_arms]]
    return {
        "ranked": eligible,
        "arms": arms,
        "slot_1_id": arms[0] if arms else None,
        "rejected": rejected,
        "tie_break": tie_break,
        "verdict": "INCONCLUSIVE",
        "needs_ab_test": len(arms) >= 2,
    }


def _meets_4k(cand: Mapping[str, Any]) -> bool:
    width, height = cand.get("width"), cand.get("height")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (width, height)):
        return False
    if width < _MIN_4K[0] or height < _MIN_4K[1]:
        return False
    return abs(width / height - _MIN_4K[0] / _MIN_4K[1]) < 0.01


def _mobile_legible(cand: Mapping[str, Any], min_px: float) -> bool:
    flag = cand.get("mobile_preview_legible")
    if isinstance(flag, bool):
        return flag
    height = cand.get("mobile_text_height_px")
    if isinstance(height, bool) or not isinstance(height, (int, float)) or not math.isfinite(float(height)):
        return False
    return float(height) >= float(min_px)


def _unit(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise AutoError("THUMBNAIL_SCORE")
    if not 0.0 <= float(value) <= 1.0:
        raise AutoError("THUMBNAIL_SCORE")
    return float(value)


def _w_hat(cand: Mapping[str, Any]) -> float:
    if "w_hat" in cand:
        return round(_unit(cand["w_hat"], "w_hat"), 6)
    levels = cand.get("num_levels", 5)
    if isinstance(levels, bool) or not isinstance(levels, int) or levels < 2:
        raise AutoError("THUMBNAIL_SCORE")
    span = levels - 1
    parts: dict[str, float] = {k: _unit(cand.get(k), k) for k in _NOUL_KEYS}
    parts["bounce_bait_safe"] = 1.0 - _unit(cand.get("bounce_bait_risk"), "bounce_bait_risk")
    parts["quality_pos"] = _level(cand.get("quality_pos"), span)
    parts["quality_neg_safe"] = 1.0 - _level(cand.get("quality_neg"), span)
    return round(sum(_WEIGHTS[k] * v for k, v in parts.items()), 6)


def _level(value: Any, span: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise AutoError("THUMBNAIL_SCORE")
    if not 0.0 <= float(value) <= span:
        raise AutoError("THUMBNAIL_SCORE")
    return float(value) / span


def _tie_break(
    first: str,
    second: str,
    votes: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Order-swapped pairwise vote: `{"a", "b", "ab_winner", "ba_winner"}` with ids or "tie".

    `ab_winner` is the pick when `a` is shown first; `ba_winner` when `b` is shown first.
    A vote counts only when both orders name the same real candidate.
    """
    if not votes:
        return {"applied": False, "reason": "NO_PAIRWISE_VOTES"}
    pair = {first, second}
    tally = {first: 0, second: 0}
    inconsistent = 0
    counted = 0
    for vote in votes:
        if not isinstance(vote, Mapping):
            raise AutoError("THUMBNAIL_VOTES")
        va, vb = vote.get("a"), vote.get("b")
        if not isinstance(va, str) or not isinstance(vb, str) or {va, vb} != pair or va == vb:
            continue
        ab, ba = vote.get("ab_winner"), vote.get("ba_winner")
        if isinstance(ab, str) and ab in pair and ab == ba:
            tally[ab] += 1
            counted += 1
        else:
            inconsistent += 1
    if counted == 0:
        reason = "ORDER_BIAS_INCONSISTENT" if inconsistent else "NO_PAIRWISE_VOTES"
        return {"applied": False, "reason": reason, "inconsistent_votes": inconsistent}
    if tally[first] == tally[second]:
        return {"applied": False, "reason": "VOTES_TIED", "tally": tally, "inconsistent_votes": inconsistent}
    winner = first if tally[first] > tally[second] else second
    return {
        "applied": True,
        "reason": "BIDIRECTIONAL_CONSISTENT_VOTES",
        "winner": winner,
        "tally": tally,
        "inconsistent_votes": inconsistent,
    }
