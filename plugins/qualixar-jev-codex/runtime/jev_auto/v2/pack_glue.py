"""Production glue connecting recipes to media builders, defenses, and deterministic pre/post gates.

`prepare_recipe_inputs` handles:
- Symlink-safe media validation, MIME sniffing, inline base64 (<=100 MB / <=50 MB PDF)
  or Gemini Files API upload for >100 MB assets, plus validated HTTPS/YouTube `media_uri`.
- Native `StaticMediaProcessing` video builders (reel QA, longform QA, retention cliff,
  optional `transcript` layer) and PDF `page_options.content_layers` document parts.
- Deterministic pre-gates wired per recipe:
  - Raw-HTML directive screening (`screen_raw_html_directives`)
  - Claim span pre-check (`span_exists`, `classify_claim_criticality`)
  - Media visual OCR <6px TPI masking (`screen_visual_ocr_tpi`) and FFmpeg DSP parsing
    (`parse_ffmpeg_audio_dsp_facts`)
  - Analytics organic traffic filter (`filter_organic_traffic`), statistical floors
    (`check_analytics_floors`), Watch-Time-Share power gate (`watch_time_share_power_gate`),
    Empirical Bayes Beta-Binomial shrinkage (`fit_eb_prior`, `empirical_bayes_beta_binomial`),
    and Sybil-resistant comment demand (`score_comment_demand_sybil_resistant`).

`apply_trust_partitioning` applies Defense 1 (`trust_partitioned_prob`) to questions
marking untrusted inputs before rule composition.

`post_process_verdict` runs per-recipe deterministic post-gates:
- Claim-evidence CP-UCB batch verification (`evaluate_claim`, `evaluate_claims_batch`)
- Media polarity twin consistency (`evaluate_media_polarity_twins`)
- Thumbnail candidate ranking (`rank_thumbnail_candidates`).

Pure standard library.
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..common import AutoError
from . import analytics as _analytics
from . import claim_gate as _claim_gate
from . import math_kernel as _math_kernel
from . import media as _media
from . import media_qa as _media_qa
from .media import (
    build_pdf_document_part,
    build_static_video_part,
    check_video_token_budget,
    screen_raw_html_directives,
    upload_file_to_gemini_files_api,
    validate_media_path,
    validate_media_uri,
)

MEDIA_REQUIRED_RECIPE_IDS = frozenset({
    "media.reel-qa",
    "media.longform-qa",
    "media.thumbnail-ab-selector",
})
MAX_INLINE_MEDIA_BYTES = 100 * 1024 * 1024
MAX_INLINE_PDF_BYTES = 50 * 1024 * 1024

_EXTENSION_MIME = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".pdf": "application/pdf",
}
_SUPPORTED_MIME = frozenset(_EXTENSION_MIME.values())
_PDF_PAGE_RE = re.compile(rb"/Type\s*/Page(?![a-zA-Z])")
_HTML_SNIFF_RE = re.compile(r"<\s*(?:!doctype|html|head|body|div|span|style|script|p|a|iframe)\b|<!--", re.IGNORECASE)
_FFPROBE_TIMEOUT_S = 10

# Trust-partitioned offset-logit cap B by risk tier (§3.2)
TRUST_LOGIT_CAP_BY_TIER: dict[str, float] = {
    "low": 1.0,
    "medium": 0.5,
    "high": 0.25,
}


def _kind(mime: str) -> str:
    if mime.startswith("video/"):
        return "video"
    if mime.startswith("image/"):
        return "image"
    if mime.startswith("audio/"):
        return "audio"
    return "pdf"


def _sniff_mime(head: bytes) -> str | None:
    """Detect a supported MIME type from the first bytes of a file."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "audio/wav"
    if head.startswith(b"ID3") or (len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "audio/mpeg"
    if head.startswith(b"%PDF-"):
        return "application/pdf"
    if head[4:8] == b"ftyp":
        return "video/quicktime" if head[8:12] == b"qt  " else "video/mp4"
    return None


def detect_mime_type(path: Path) -> str:
    """Return the real MIME type: header first, file extension as the fallback."""
    try:
        with path.open("rb") as handle:
            head = handle.read(32)
    except OSError:
        raise AutoError("MEDIA_FILE_NOT_FOUND") from None
    sniffed = _sniff_mime(head)
    if sniffed in _SUPPORTED_MIME:
        return sniffed  # type: ignore[return-value]
    by_extension = _EXTENSION_MIME.get(path.suffix.lower())
    if by_extension is not None:
        return by_extension
    raise AutoError("MEDIA_TYPE_UNSUPPORTED")


def _recipe_requires_media(recipe: Mapping[str, Any]) -> bool:
    return bool(recipe.get("requires_media", False)) or recipe.get("id") in MEDIA_REQUIRED_RECIPE_IDS


def _mp4_duration(path: Path) -> float | None:
    """Read the movie header duration of an MP4/MOV without external tools."""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            offset = 0
            end = min(size, 512 * 1024 * 1024)
            while offset + 8 <= end:
                handle.seek(offset)
                header = handle.read(16)
                if len(header) < 8:
                    return None
                box_size, box_type = struct.unpack(">I4s", header[:8])
                header_len = 8
                if box_size == 1 and len(header) >= 16:
                    box_size = struct.unpack(">Q", header[8:16])[0]
                    header_len = 16
                elif box_size == 0:
                    box_size = size - offset
                if box_size < header_len:
                    return None
                if box_type == b"moov":
                    end = offset + box_size
                    offset += header_len
                    continue
                if box_type == b"mvhd":
                    handle.seek(offset + header_len)
                    body = handle.read(32)
                    if len(body) < 20:
                        return None
                    if body[0] == 1 and len(body) >= 32:
                        timescale, duration = struct.unpack(">IQ", body[20:32])
                    else:
                        timescale, duration = struct.unpack(">II", body[12:20])
                    if timescale <= 0:
                        return None
                    return duration / timescale
                offset += box_size
    except (OSError, struct.error):
        return None
    return None


def _wav_duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate()
            return handle.getnframes() / rate if rate > 0 else None
    except (OSError, EOFError, wave.Error):
        return None


def _ffprobe_duration(path: Path) -> float | None:
    exe = shutil.which("ffprobe")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True,
            text=True,
            timeout=_FFPROBE_TIMEOUT_S,
            check=False,
        )
        value = float(out.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _probe_duration(path: Path, mime: str) -> float | None:
    found: float | None = None
    if mime in ("video/mp4", "video/quicktime"):
        found = _mp4_duration(path)
    elif mime == "audio/wav":
        found = _wav_duration(path)
    if found is None or not math.isfinite(found) or found <= 0:
        found = _ffprobe_duration(path)
    return found


def _positive(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0 else None


def _lookup(name: str, facts: Mapping[str, Any], raw_input: Any) -> Any:
    if name in facts:
        return facts[name]
    if isinstance(raw_input, Mapping):
        return raw_input.get(name)
    return None


def _inline(part: dict[str, Any], b64: str) -> dict[str, Any]:
    """Swap any local-path source on a built part for inline base64 data."""
    part.pop("uri", None)
    part.pop("file_uri", None)
    part.pop("path", None)
    part["data"] = b64
    return part


class _Asset:
    __slots__ = (
        "path",
        "upload_path",
        "mime",
        "kind",
        "size",
        "sha256",
        "_b64",
        "file_uri",
        "pending_upload",
        "_override_bytes",
        "masked",
    )

    def __init__(
        self,
        path: Path,
        mime: str,
        size: int,
        sha256: str,
        *,
        file_uri: str | None = None,
        pending_upload: bool = False,
    ) -> None:
        self.path = path
        self.upload_path = path
        self.mime = mime
        self.kind = _kind(mime)
        self.size = size
        self.sha256 = sha256
        self._b64: str | None = None
        self.file_uri = file_uri
        self.pending_upload = pending_upload
        self._override_bytes: bytes | None = None
        self.masked = False

    @property
    def b64(self) -> str:
        if self._b64 is None:
            raw = self._override_bytes if self._override_bytes is not None else self.upload_path.read_bytes()
            self._b64 = base64.b64encode(raw).decode("ascii")
        return self._b64

    def descriptor(self) -> dict[str, Any]:
        return {
            "path": str(self.upload_path),
            "source_path": str(self.path),
            "mime": self.mime,
            "kind": self.kind,
            "size": self.size,
            "size_bytes": self.size,
            "sha256": self.sha256,
            "masked": self.masked,
            "pending_upload": self.pending_upload,
        }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_assets(
    files: Sequence[str | Path],
    policy: Mapping[str, Any],
    *,
    files_api_uploader: Callable[[Path, str], dict[str, Any]] | None = None,
    defer_upload: bool = True,
) -> list[_Asset]:
    deny_globs = policy.get("deny_globs") or _media.DEFAULT_SECRET_GLOBS
    deny_dirs = [Path(p) for p in policy.get("deny_paths", ())]
    allow_dirs = [Path(p) for p in policy.get("allow_paths", ())]
    allow_upload = bool(policy.get("allow_files_api_upload")) or files_api_uploader is not None
    assets: list[_Asset] = []
    for raw in files:
        resolved = validate_media_path(
            raw,
            deny_globs=deny_globs,
            deny_dirs=deny_dirs,
            allow_dirs=allow_dirs,
        )
        mime = detect_mime_type(resolved)
        size = resolved.stat().st_size
        if size <= 0:
            raise AutoError("MEDIA_FILE_EMPTY")
        content_sha = _file_sha256(resolved)
        cap = MAX_INLINE_PDF_BYTES if mime == "application/pdf" else MAX_INLINE_MEDIA_BYTES
        file_uri: str | None = None
        pending_upload = False
        if size > cap:
            if allow_upload:
                if defer_upload:
                    # Defer network upload until after policy, egress, envelope & ledger reservation pass.
                    pending_upload = True
                else:
                    uploaded = (
                        files_api_uploader(resolved, mime)
                        if files_api_uploader is not None
                        else upload_file_to_gemini_files_api(resolved, mime)
                    )
                    file_uri = str(uploaded["file_uri"])
            else:
                raise AutoError("MEDIA_TOO_LARGE")
        assets.append(
            _Asset(
                resolved,
                mime,
                size,
                content_sha,
                file_uri=file_uri,
                pending_upload=pending_upload,
            )
        )
    return assets


def _duration_for(asset: _Asset, facts: Mapping[str, Any], raw_input: Any) -> float:
    probed = _probe_duration(asset.path, asset.mime)
    if probed is not None:
        return probed
    supplied = _positive(_lookup("duration_seconds", facts, raw_input))
    if supplied is None:
        raise AutoError("MEDIA_DURATION_UNKNOWN")
    return supplied


def _video_metadata(stream_plan: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"clip_seconds": s["seconds"], "fps": s["fps"], "resolution": s["resolution"]}
        for s in stream_plan
    ]


def _content_layers_for(facts: Mapping[str, Any], raw_input: Any) -> tuple[str, ...]:
    include_transcript = bool(_lookup("include_transcript", facts, raw_input))
    if include_transcript:
        return ("frames", "audio", "transcript")
    return ("frames", "audio")


def _static_parts(
    kind_label: str,
    asset: _Asset,
    duration: float,
    policy: Mapping[str, Any],
    metadata: dict[str, Any],
    gates: list[str],
    content_layers: tuple[str, ...] = ("frames", "audio"),
) -> list[dict[str, Any]]:
    """Reel or long-form QA parts via the budget-checked builders."""
    deny_dirs = [Path(p) for p in policy.get("deny_paths", ())]
    allow_dirs = [Path(p) for p in policy.get("allow_paths", ())]
    build = _media_qa.build_reel_qa_parts if kind_label == "reel" else _media_qa.build_longform_qa_parts
    kwargs: dict[str, Any] = {
        "duration_seconds": duration,
        "mime_type": asset.mime,
        "content_layers": content_layers,
        "deny_dirs": deny_dirs,
        "allow_dirs": allow_dirs,
    }
    if asset.file_uri:
        kwargs["file_uri"] = asset.file_uri
    else:
        kwargs["path"] = asset.path
    built = build(**kwargs)
    gates.append(f"{kind_label}_qa_token_budget")
    metadata["videos"].extend(_video_metadata(built["stream_plan"]))
    metadata["audio_seconds"].append(duration)
    if asset.file_uri or asset.pending_upload:
        return [dict(p) for p in built["parts"]]
    return [_inline(dict(p), asset.b64) for p in built["parts"]]


def _image_part(asset: _Asset, resolution: str) -> dict[str, Any]:
    if asset.file_uri:
        return {"type": "image", "mime_type": asset.mime, "resolution": resolution, "uri": asset.file_uri}
    if asset.pending_upload:
        return {"type": "image", "mime_type": asset.mime, "resolution": resolution, "uri": "__pending_upload__"}
    return {"type": "image", "mime_type": asset.mime, "resolution": resolution, "data": asset.b64}


def _generic_part(
    asset: _Asset,
    duration: float | None,
    metadata: dict[str, Any],
    gates: list[str],
    facts: Mapping[str, Any],
    raw_input: Any,
) -> dict[str, Any]:
    """One part for a file no recipe-specific builder claims. Metadata always matches the part."""
    if asset.kind == "video":
        assert duration is not None
        check_video_token_budget(
            segments=[{"clip_seconds": duration, "fps": 1.0, "resolution": "low"}],
            interactive=False,
        )
        gates.append("generic_video_token_budget")
    _add_generic_metadata(asset, duration, metadata)
    if asset.kind == "video":
        assert duration is not None
        layers = _content_layers_for(facts, raw_input)
        return build_static_video_part(
            inline_b64=None if (asset.file_uri or asset.pending_upload) else asset.b64,
            file_uri=asset.file_uri or ("__pending_upload__" if asset.pending_upload else None),
            mime_type=asset.mime,
            start_offset="0s",
            end_offset=f"{max(1, math.ceil(duration))}s",
            fps=1.0,
            media_resolution="low",
            content_layers=layers,
        )
    if asset.kind == "image":
        return _image_part(asset, "medium")
    if asset.kind == "audio":
        if asset.file_uri:
            return {"type": "audio", "mime_type": asset.mime, "uri": asset.file_uri}
        if asset.pending_upload:
            return {"type": "audio", "mime_type": asset.mime, "uri": "__pending_upload__"}
        return {"type": "audio", "mime_type": asset.mime, "data": asset.b64}
    # PDF document part with explicit page_options.content_layers
    gates.append("pdf_page_options_part")
    return build_pdf_document_part(
        inline_b64=None if (asset.file_uri or asset.pending_upload) else asset.b64,
        file_uri=asset.file_uri or ("__pending_upload__" if asset.pending_upload else None),
        mime_type=asset.mime,
        resolution="low",
        content_layers=("image", "text"),
    )


def _add_generic_metadata(asset: _Asset, duration: float | None, metadata: dict[str, Any]) -> None:
    if asset.kind == "video" and duration is not None:
        metadata["videos"].append({"clip_seconds": duration, "fps": 1.0, "resolution": "low"})
        metadata["audio_seconds"].append(duration)
    elif asset.kind == "image":
        metadata["images"].append("medium")
    elif asset.kind == "audio" and duration is not None:
        metadata["audio_seconds"].append(duration)
    elif asset.kind == "pdf":
        metadata["pdfs"].append({
            "pages": max(1, len(_PDF_PAGE_RE.findall(asset.path.read_bytes()))),
            "extracted_text_bytes": min(asset.size // 2, 400_000),
            "resolution": "low",
        })


def _run_html_pre_screen(raw_input: Any, out_facts: dict[str, Any], gates: list[str]) -> None:
    """Run raw-HTML directive screening whenever markup appears in input or facts."""
    candidate_html = out_facts.get("raw_html")
    if not isinstance(candidate_html, str) and isinstance(raw_input, str) and _HTML_SNIFF_RE.search(raw_input):
        candidate_html = raw_input
    elif not isinstance(candidate_html, str) and isinstance(raw_input, Mapping):
        maybe = raw_input.get("raw_html") or raw_input.get("html")
        if isinstance(maybe, str):
            candidate_html = maybe
    if isinstance(candidate_html, str) and candidate_html:
        screen = screen_raw_html_directives(candidate_html)
        gates.append("raw_html_directive_screen")
        out_facts["raw_html_flagged"] = bool(screen["flagged"])
        out_facts["raw_html_reasons"] = list(screen["reasons"])


def _run_claim_pre_gate(raw_input: Any, out_facts: dict[str, Any], gates: list[str]) -> None:
    """Run deterministic span_exists + criticality tiering before model evaluation."""
    claims = _lookup("claims", out_facts, raw_input)
    source_text = _lookup("source_text", out_facts, raw_input)
    if not isinstance(claims, Sequence) or isinstance(claims, (str, bytes)):
        return
    missing_spans = 0
    det_required = 0
    pre_rows: list[dict[str, Any]] = []
    for item in claims:
        if not isinstance(item, Mapping) or not isinstance(item.get("text"), str):
            continue
        crit = _claim_gate.classify_claim_criticality(item["text"], item.get("tier"))
        if crit["requires_deterministic_verification"] and item.get("deterministic_verified") is not True:
            det_required += 1
        span_info = None
        quote = item.get("quote")
        if isinstance(quote, str):
            src = item.get("source_text", source_text)
            span_info = _claim_gate.span_exists(quote, src if isinstance(src, str) else "")
            if not span_info["exists"]:
                missing_spans += 1
        pre_rows.append({"id": item.get("id"), "criticality": crit, "span": span_info})
    if pre_rows:
        gates.append("claim_span_precheck")
        out_facts["claim_precheck"] = pre_rows
        out_facts["missing_span_count"] = missing_spans
        out_facts["deterministic_verification_required_count"] = det_required
        out_facts["span_exists_all_ok"] = missing_spans == 0


def _run_local_ffmpeg_dsp(path: Path) -> tuple[str, str, str] | None:
    """Run local FFmpeg volumedetect, ebur128, and silencedetect on a real media file."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not path.is_file() or path.stat().st_size < 1024:
        return None
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-nostats",
                "-i", str(path),
                "-af", "volumedetect,ebur128=peak=true,silencedetect=noise=-45dB:d=1.5",
                "-f", "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    stderr = proc.stderr or ""
    if proc.returncode != 0 or not stderr.strip():
        return None
    return stderr, stderr, stderr


def _extract_local_ocr_boxes(
    asset: _Asset,
    *,
    duration_seconds: float | None = None,
) -> list[dict[str, Any]]:
    """Extract real OCR bounding boxes across multiple video frames (or an image) via `tesseract`."""
    if asset.kind not in ("video", "image") or asset.size < 1024:
        return []
    tesseract = shutil.which("tesseract")
    if not tesseract:
        return []
    with tempfile.TemporaryDirectory(prefix="qdl-ocr-scan-") as td:
        frame_paths: list[Path] = []
        ffmpeg = shutil.which("ffmpeg")
        if asset.kind == "video":
            if not ffmpeg:
                return []
            dur = float(duration_seconds) if isinstance(duration_seconds, (int, float)) and duration_seconds > 0 else 3.0
            raw_ts = [0.1]
            if dur >= 1.2:
                raw_ts.append(round(dur * 0.33, 2))
            if dur >= 2.0:
                raw_ts.append(round(dur * 0.66, 2))
            if dur >= 0.6:
                raw_ts.append(round(max(0.1, dur - 0.25), 2))
            seen_ts: list[float] = []
            for t in raw_ts:
                if all(abs(t - prev) >= 0.25 for prev in seen_ts):
                    seen_ts.append(t)
            for idx, ts in enumerate(seen_ts[:4]):
                extracted = Path(td) / f"frame_{idx}.png"
                proc_f = subprocess.run(
                    [ffmpeg, "-y", "-hide_banner", "-ss", f"{ts:.2f}", "-i", str(asset.path), "-vframes", "1", "-vf", "format=gray", str(extracted)],
                    capture_output=True,
                    timeout=12,
                    check=False,
                )
                if proc_f.returncode == 0 and extracted.is_file():
                    frame_paths.append(extracted)
            if not frame_paths:
                return []
        else:
            frame_path = asset.path
            if ffmpeg:
                gray_img = Path(td) / "gray.png"
                proc_g = subprocess.run(
                    [ffmpeg, "-y", "-hide_banner", "-i", str(asset.path), "-vf", "format=gray", str(gray_img)],
                    capture_output=True,
                    timeout=12,
                    check=False,
                )
                if proc_g.returncode == 0 and gray_img.is_file():
                    frame_path = gray_img
            frame_paths.append(frame_path)

        out_boxes: list[dict[str, Any]] = []
        seen_box_keys: set[tuple[str, int, int, int, int]] = set()
        for fpath in frame_paths:
            try:
                proc = subprocess.run(
                    [tesseract, str(fpath), "stdout", "--psm", "11", "tsv"],
                    capture_output=True,
                    text=True,
                    timeout=12,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            if proc.returncode != 0 or not proc.stdout:
                continue
            # Group word boxes by (block_num, par_num, line_num) so directive phrases stay intact
            lines_map: dict[tuple[str, str, str], dict[str, Any]] = {}
            for idx, line in enumerate(proc.stdout.splitlines()):
                if idx == 0:
                    continue
                cols = line.split("\t")
                if len(cols) < 12:
                    continue
                text = cols[11].strip()
                if not text:
                    continue
                try:
                    left, top, width, height = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
                except ValueError:
                    continue
                if width <= 0 or height <= 0:
                    continue
                key = (cols[2], cols[3], cols[4])
                if key not in lines_map:
                    lines_map[key] = {
                        "text": text,
                        "x": left,
                        "y": top,
                        "right": left + width,
                        "bottom": top + height,
                        "font_px": float(height),
                    }
                else:
                    cur = lines_map[key]
                    cur["text"] = f"{cur['text']} {text}"
                    cur["x"] = min(cur["x"], left)
                    cur["y"] = min(cur["y"], top)
                    cur["right"] = max(cur["right"], left + width)
                    cur["bottom"] = max(cur["bottom"], top + height)
                    cur["font_px"] = min(float(cur["font_px"]), float(height))
            for entry in lines_map.values():
                bx = int(entry["x"])
                by = int(entry["y"])
                bw = max(4, int(entry["right"] - entry["x"]))
                bh = max(4, int(entry["bottom"] - entry["y"]))
                dedup_key = (str(entry["text"]).lower(), bx // 4, by // 4, bw // 4, bh // 4)
                if dedup_key in seen_box_keys:
                    continue
                seen_box_keys.add(dedup_key)
                out_boxes.append({
                    "text": entry["text"],
                    "bbox": [bx, by, bw, bh],
                    "height_px": float(entry["font_px"]),
                })
        return out_boxes


def _mask_flagged_ocr_boxes_on_media(asset: _Asset, tpi_report: Mapping[str, Any]) -> bool:
    """Black-box mask flagged <6px/TPI bounding boxes on a local video/image before encoding or uploading."""
    regions = list(tpi_report.get("mask_regions") or ())
    boxes = list(tpi_report.get("masked_boxes") or tpi_report.get("flagged_boxes") or ())
    if (not regions and not boxes) or asset.kind not in ("video", "image"):
        return False
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or asset.size < 1024:
        return False
    filters: list[str] = []
    for reg in regions:
        if isinstance(reg, Sequence) and not isinstance(reg, (str, bytes)) and len(reg) >= 4:
            x = max(0, int(reg[0]))
            y = max(0, int(reg[1]))
            w = max(4, int(reg[2]))
            h = max(4, int(reg[3]))
            filters.append(f"drawbox=x={x}:y={y}:w={w}:h={h}:color=black@1.0:t=fill")
    if not filters:
        for box in boxes:
            if not isinstance(box, Mapping):
                continue
            bb = box.get("bbox")
            if isinstance(bb, Sequence) and not isinstance(bb, (str, bytes)) and len(bb) >= 4:
                x, y, w, h = max(0, int(bb[0])), max(0, int(bb[1])), max(4, int(bb[2])), max(4, int(bb[3]))
            else:
                x = max(0, int(box.get("x", 0)))
                y = max(0, int(box.get("y", 0)))
                w = max(4, int(box.get("w", box.get("width", 16))))
                h = max(4, int(box.get("h", box.get("height", 16))))
            filters.append(f"drawbox=x={x}:y={y}:w={w}:h={h}:color=black@1.0:t=fill")
    if not filters:
        return False
    ext = asset.path.suffix or (".mp4" if asset.kind == "video" else ".png")
    stage_dir = Path(tempfile.mkdtemp(prefix="qdl-ocr-mask-"))
    os.chmod(stage_dir, 0o700)
    atexit.register(shutil.rmtree, stage_dir, ignore_errors=True)
    out_path = stage_dir / f"masked{ext}"
    cmd = [ffmpeg, "-y", "-hide_banner", "-i", str(asset.path), "-vf", ",".join(filters)]
    if asset.kind == "video":
        cmd.extend(["-c:a", "copy"])
    cmd.append(str(out_path))
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
        if os.name != "nt":
            out_path.chmod(0o600)
        masked_bytes = out_path.read_bytes()
        asset.upload_path = out_path
        asset._override_bytes = masked_bytes
        asset.size = len(masked_bytes)
        asset.sha256 = hashlib.sha256(masked_bytes).hexdigest()
        asset.masked = True
        asset._b64 = None
        return True
    return False


def _run_media_pre_gates(
    raw_input: Any,
    out_facts: dict[str, Any],
    gates: list[str],
    *,
    local_assets: Sequence[_Asset] = (),
) -> None:
    """Wire multi-frame OCR <6px TPI extraction + per-asset pixel masking and FFmpeg audio DSP facts."""
    caller_boxes_raw = _lookup("ocr_boxes", out_facts, raw_input)
    caller_boxes: list[dict[str, Any]] = (
        [dict(b) for b in caller_boxes_raw if isinstance(b, Mapping)]
        if isinstance(caller_boxes_raw, Sequence) and not isinstance(caller_boxes_raw, (str, bytes))
        else []
    )
    dur_hint = _positive(_lookup("duration_seconds", out_facts, raw_input))

    # ALWAYS run broker-side OCR extraction on every local image/video asset — caller hints can NEVER suppress extraction!
    all_boxes: list[dict[str, Any]] = list(caller_boxes)
    extracted_total = 0
    masked_assets = 0
    any_flagged = False
    last_tpi: dict[str, Any] | None = None

    for asset in local_assets:
        if asset.kind not in ("video", "image"):
            continue
        asset_dur = dur_hint if asset.kind == "video" else None
        asset_boxes = _extract_local_ocr_boxes(asset, duration_seconds=asset_dur)
        extracted_total += len(asset_boxes)
        all_boxes.extend(asset_boxes)
        # Screen this asset's extracted boxes (plus any caller hints when broker OCR produced none)
        boxes_to_screen = asset_boxes if asset_boxes else caller_boxes
        if boxes_to_screen:
            asset_tpi = _media_qa.screen_visual_ocr_tpi(boxes_to_screen)
            last_tpi = asset_tpi
            if bool(asset_tpi.get("ocr_tpi_flagged", asset_tpi.get("flagged", False))):
                any_flagged = True
                if _mask_flagged_ocr_boxes_on_media(asset, asset_tpi):
                    masked_assets += 1

    if extracted_total > 0:
        gates.append("visual_ocr_extracted")
        out_facts["ocr_extracted_count"] = extracted_total

    if all_boxes:
        combined_tpi = _media_qa.screen_visual_ocr_tpi(all_boxes)
        gates.append("visual_ocr_tpi_screen")
        flagged = bool(combined_tpi.get("ocr_tpi_flagged", combined_tpi.get("flagged", False))) or any_flagged
        out_facts["ocr_tpi_flagged"] = flagged
        out_facts["ocr_tpi_report"] = combined_tpi
        if masked_assets > 0:
            gates.append("visual_ocr_tpi_pixel_masked")
            out_facts["ocr_masked_asset_count"] = masked_assets
    elif last_tpi is not None:
        gates.append("visual_ocr_tpi_screen")
        out_facts["ocr_tpi_flagged"] = any_flagged
        out_facts["ocr_tpi_report"] = last_tpi

    vol_log = _lookup("volumedetect_stderr", out_facts, raw_input)
    ebur_log = _lookup("ebur128_stderr", out_facts, raw_input)
    sil_log = _lookup("silencedetect_stderr", out_facts, raw_input)
    if not any(isinstance(x, str) and x.strip() for x in (vol_log, ebur_log, sil_log)):
        for asset in local_assets:
            if asset.kind in ("video", "audio"):
                measured = _run_local_ffmpeg_dsp(asset.path)
                if measured is not None:
                    vol_log, ebur_log, sil_log = measured
                    break
    if any(isinstance(x, str) and x.strip() for x in (vol_log, ebur_log, sil_log)):
        dsp = _media_qa.parse_ffmpeg_audio_dsp_facts(
            volumedetect_stderr=vol_log if isinstance(vol_log, str) else "",
            ebur128_stderr=ebur_log if isinstance(ebur_log, str) else "",
            silencedetect_stderr=sil_log if isinstance(sil_log, str) else "",
        )
        gates.append("ffmpeg_audio_dsp_facts")
        out_facts["audio_dsp"] = dsp
        for k in ("clipping_detected", "lufs_out_of_range", "silence_gap_detected"):
            if dsp.get(k) is not None:
                out_facts.setdefault(k, bool(dsp[k]))
        if dsp.get("lufs_out_of_range") is not None:
            out_facts.setdefault("lufs_in_range", not bool(dsp["lufs_out_of_range"]))
        if dsp.get("clipping_detected") is not None:
            out_facts.setdefault("true_peak_ok", not bool(dsp["clipping_detected"]))
        if dsp.get("silence_gap_detected") is not None:
            out_facts.setdefault("silence_gap_ok", not bool(dsp["silence_gap_detected"]))


def _run_analytics_pre_gates(recipe_id: str, raw_input: Any, out_facts: dict[str, Any], gates: list[str]) -> None:
    """Wire deterministic analytics floors, organic filtering, EB shrinkage, power gate, and Sybil quorum."""
    traffic = _lookup("traffic_sources", out_facts, raw_input)
    if isinstance(traffic, Sequence) and not isinstance(traffic, (str, bytes)) and traffic:
        org = _analytics.filter_organic_traffic(traffic)
        gates.append("analytics_organic_filter")
        out_facts["organic_traffic"] = org
        out_facts.setdefault("organic_browse_impressions", org.get("organic_impressions", 0))
        out_facts.setdefault("organic_views", org.get("organic_views", 0))

    imp = _lookup("organic_browse_impressions", out_facts, raw_input)
    views = _lookup("organic_views", out_facts, raw_input)
    dur = _lookup("duration_seconds", out_facts, raw_input)
    if isinstance(imp, int) and isinstance(views, int):
        floors = _analytics.check_analytics_floors(
            organic_browse_impressions=imp,
            organic_views=views,
            duration_seconds=float(dur) if isinstance(dur, (int, float)) else 120.0,
            clicks=_lookup("clicks", out_facts, raw_input),
            retained_30s=_lookup("retained_30s", out_facts, raw_input),
        )
        gates.append("analytics_statistical_floors")
        out_facts["analytics_floors"] = floors
        out_facts.setdefault("sample_ok", bool(floors.get("sample_ok", False)))

    # Power gate for A/B packaging tests
    base_ctr = _lookup("baseline_ctr", out_facts, raw_input)
    rel_lift = _lookup("relative_lift", out_facts, raw_input)
    proj_imp = _lookup("projected_14d_impressions", out_facts, raw_input)
    if isinstance(base_ctr, (int, float)) and isinstance(rel_lift, (int, float)) and isinstance(proj_imp, int):
        pg = _analytics.watch_time_share_power_gate(
            baseline_ctr=float(base_ctr),
            relative_lift=float(rel_lift),
            projected_14d_impressions=proj_imp,
        )
        gates.append("analytics_wts_power_gate")
        out_facts["power_gate"] = pg
        out_facts.setdefault("power_ok", bool(pg.get("adequately_powered", False)))

    # Empirical Bayes shrinkage for topic/packaging CTR
    eb_obs = _lookup("historical_ctr_observations", out_facts, raw_input)
    eb_succ = _lookup("eb_successes", out_facts, raw_input)
    eb_trials = _lookup("eb_trials", out_facts, raw_input)
    prior_mean = 0.02
    prior_strength = 500.0
    if isinstance(eb_obs, Sequence) and not isinstance(eb_obs, (str, bytes)) and eb_obs:
        prior = _analytics.fit_eb_prior([(int(a), int(b)) for a, b in eb_obs])
        gates.append("analytics_eb_prior_fit")
        out_facts["eb_prior"] = prior
        prior_mean = float(prior.get("prior_mean", prior_mean))
        prior_strength = float(prior.get("prior_strength", prior_strength))
    if isinstance(eb_succ, int) and isinstance(eb_trials, int) and eb_trials > 0:
        eb = _analytics.empirical_bayes_beta_binomial(
            eb_succ, eb_trials, prior_mean=prior_mean, prior_strength=prior_strength
        )
        gates.append("analytics_eb_shrinkage")
        out_facts["eb_shrinkage"] = eb

    # Sybil-resistant comment demand mining
    comments = _lookup("comments", out_facts, raw_input)
    if (recipe_id == "analytics.comment-demand-miner" or comments is not None) and isinstance(comments, Sequence) and not isinstance(comments, (str, bytes)) and comments:
        sybil = _analytics.score_comment_demand_sybil_resistant(comments)
        gates.append("analytics_sybil_demand_gate")
        out_facts["sybil_demand"] = sybil
        out_facts.setdefault("unique_clean_authors", sybil.get("unique_clean_authors", 0))


def _cliff_window(facts: Mapping[str, Any], raw_input: Any) -> tuple[float, float] | None:
    start = _lookup("cliff_start_s", facts, raw_input)
    end = _lookup("cliff_end_s", facts, raw_input)
    if isinstance(start, bool) or isinstance(end, bool):
        return None
    if isinstance(start, (int, float)) and isinstance(end, (int, float)) and math.isfinite(start) and math.isfinite(end):
        return float(start), float(end)
    return None


def recipe_requires_media(recipe: Mapping[str, Any]) -> bool:
    """Public check whether a v2 recipe requires real media parts."""
    return _recipe_requires_media(recipe)


def prepare_recipe_inputs(
    recipe: Mapping[str, Any],
    raw_input: Any,
    files: Sequence[str | Path] = (),
    facts: Mapping[str, Any] | None = None,
    policy: Mapping[str, Any] | None = None,
    *,
    media_uri: str | None = None,
    files_api_uploader: Callable[[Path, str], dict[str, Any]] | None = None,
    defer_upload: bool = True,
) -> dict[str, Any]:
    """Build run state, model media parts, ledger metadata, and deterministic pre-gate facts.

    When `defer_upload=True` (the default), files above the inline cap are inspected
    locally (path, MIME, size, SHA-256) WITHOUT uploading. Callers invoke the returned
    `materialize_media_parts()` callable ONLY AFTER policy, egress, operational envelope,
    and ledger reservation succeed.
    """
    recipe_id = str(recipe.get("id", "")) if isinstance(recipe, Mapping) else ""
    policy = policy or {}
    out_facts: dict[str, Any] = dict(facts or {})
    metadata: dict[str, Any] = {"images": [], "videos": [], "audio_seconds": [], "pdfs": []}
    gates: list[str] = []
    descriptors: list[dict[str, Any]] = []

    # Deterministic text/domain pre-gates ALWAYS run before model invocation
    _run_html_pre_screen(raw_input, out_facts, gates)
    if recipe_id == "engineering.claim-evidence-check" or _lookup("claims", out_facts, raw_input) is not None:
        _run_claim_pre_gate(raw_input, out_facts, gates)
    if recipe_id.startswith("analytics."):
        _run_analytics_pre_gates(recipe_id, raw_input, out_facts, gates)

    result: dict[str, Any] = {
        "state": raw_input,
        "media_parts": [],
        "media_metadata": metadata,
        "media_descriptors": descriptors,
        "materialize_media_parts": None,
        "facts": out_facts,
        "gates_run": gates,
        "media_required_missing": False,
    }

    parts: list[dict[str, Any]] = []
    if media_uri:
        if not bool(policy.get("allow_remote_media_uris", False)):
            raise AutoError("REMOTE_MEDIA_URI_NOT_ALLOWED")
        validated_uri = validate_media_uri(media_uri)
        gates.append("media_uri_validated")
        if validated_uri["kind"] == "youtube":
            dur_hint = _positive(_lookup("duration_seconds", out_facts, raw_input))
            if dur_hint is None:
                raise AutoError("REMOTE_MEDIA_BOUNDS_REQUIRED")
            # Provider-enforced StaticMediaProcessing window bounds billing to declared duration!
            end_s = max(1, int(math.ceil(dur_hint)))
            parts.append({
                "type": "video",
                "uri": validated_uri["uri"],
                "resolution": "low",
                "processing": {
                    "type": "static",
                    "start_offset": "0s",
                    "end_offset": f"{end_s}s",
                    "fps": 1.0,
                },
            })
            metadata["videos"].append({"clip_seconds": float(end_s), "fps": 1.0, "resolution": "low"})
            descriptors.append({"uri": validated_uri["uri"], "kind": "youtube", "duration_seconds": float(end_s)})
        else:
            pages_hint = _lookup("pdf_pages", out_facts, raw_input)
            if not isinstance(pages_hint, int) or isinstance(pages_hint, bool) or pages_hint <= 0:
                raise AutoError("REMOTE_MEDIA_BOUNDS_REQUIRED")
            text_bytes_hint = _lookup("extracted_text_bytes", out_facts, raw_input)
            declared_tb = int(text_bytes_hint) if isinstance(text_bytes_hint, int) and not isinstance(text_bytes_hint, bool) and text_bytes_hint >= 0 else 0
            # Never trust an under-declared remote PDF text size; enforce conservative worst-case floor per page
            tb = max(declared_tb, pages_hint * 4096)
            pdf_layers = _content_layers_for(out_facts, raw_input) or ("image", "text")
            pdf_layers = tuple(layer for layer in pdf_layers if layer in ("image", "text")) or ("image", "text")
            parts.append(
                build_pdf_document_part(
                    file_uri=validated_uri["uri"],
                    resolution="low",
                    content_layers=pdf_layers,
                    page_start=1,
                    page_end=pages_hint,
                )
            )
            metadata["pdfs"].append({"pages": pages_hint, "extracted_text_bytes": tb, "resolution": "low"})
            descriptors.append({"uri": validated_uri["uri"], "kind": validated_uri["kind"], "pages": pages_hint})

    requires_media = _recipe_requires_media(recipe)
    if not files and not parts:
        if recipe_id.startswith("media."):
            _run_media_pre_gates(raw_input, out_facts, gates)
        if requires_media:
            result["media_required_missing"] = True
        return result

    assets: list[_Asset] = []
    if files:
        assets = _load_assets(
            files,
            policy,
            files_api_uploader=files_api_uploader,
            defer_upload=defer_upload,
        )
        gates.extend(["media_path", "mime_type", "inline_size_cap"])
        out_facts.setdefault("validated_file_count", len(assets))
        descriptors.extend(a.descriptor() for a in assets)

    if recipe_id.startswith("media."):
        _run_media_pre_gates(raw_input, out_facts, gates, local_assets=assets)
        # Refresh descriptors after OCR masking so hashes & upload paths match masked bytes
        if assets:
            descriptors[:] = [d for d in descriptors if "uri" in d] + [a.descriptor() for a in assets]

    selected_assets: list[_Asset] = []

    def _build_asset_parts() -> list[dict[str, Any]]:
        built_parts: list[dict[str, Any]] = list(parts)
        selected_assets.clear()
        if not assets:
            return built_parts
        videos = [a for a in assets if a.kind == "video"]
        images = [a for a in assets if a.kind == "image"]
        layers = _content_layers_for(out_facts, raw_input)

        if recipe_id in ("media.reel-qa", "media.longform-qa"):
            if not videos:
                result["media_required_missing"] = True
                return []
            label = "reel" if recipe_id == "media.reel-qa" else "longform"
            video = videos[0]
            selected_assets.append(video)
            built_parts.extend(
                _static_parts(
                    label,
                    video,
                    _duration_for(video, out_facts, raw_input),
                    policy,
                    metadata,
                    gates,
                    content_layers=layers,
                )
            )
        elif recipe_id == "media.thumbnail-ab-selector":
            if not images:
                result["media_required_missing"] = True
                return []
            for image in images:
                selected_assets.append(image)
                built_parts.append(_image_part(image, "high"))
                metadata["images"].append("high")
            gates.append("thumbnail_image_parts")
        elif recipe_id == "analytics.retention-cliff-diagnoser" and videos and _cliff_window(out_facts, raw_input):
            video = videos[0]
            selected_assets.append(video)
            start, end = _cliff_window(out_facts, raw_input)  # type: ignore[misc]
            duration = _duration_for(video, out_facts, raw_input)
            built = _analytics.build_retention_cliff_part(
                path=None if (video.file_uri or video.pending_upload) else video.upload_path,
                file_uri=video.file_uri or ("__pending_upload__" if video.pending_upload else None),
                cliff_start_s=start,
                cliff_end_s=end,
                duration_seconds=duration,
                mime_type=video.mime,
                content_layers=layers,
            )
            window = built["window"]
            built_parts.extend(
                dict(p) if (video.file_uri or video.pending_upload) else _inline(dict(p), video.b64)
                for p in built["parts"]
            )
            metadata["videos"].append({"clip_seconds": window["seconds"], "fps": 2.0, "resolution": "high"})
            gates.append("retention_cliff_token_budget")
        else:
            for asset in assets:
                selected_assets.append(asset)
                duration = (
                    _duration_for(asset, out_facts, raw_input) if asset.kind in ("video", "audio") else None
                )
                built_parts.append(_generic_part(asset, duration, metadata, gates, out_facts, raw_input))
        return built_parts

    temp_parts = _build_asset_parts()
    if result["media_required_missing"]:
        return result

    # Keep descriptors strictly aligned to the exact selected/measured/masked assets
    if selected_assets:
        descriptors[:] = [d for d in descriptors if "uri" in d] + [a.descriptor() for a in selected_assets]

    pending_assets = [a for a in selected_assets if a.pending_upload]
    if pending_assets:
        def _materialize_after_authorized() -> list[dict[str, Any]]:
            for a in pending_assets:
                target_path = a.upload_path
                if _file_sha256(target_path) != a.sha256:
                    raise AutoError("MEDIA_CONTENT_MODIFIED")
                uploaded = (
                    files_api_uploader(target_path, a.mime)
                    if files_api_uploader is not None
                    else upload_file_to_gemini_files_api(target_path, a.mime)
                )
                a.file_uri = str(uploaded["file_uri"])
                a.pending_upload = False
            # Rebuild parts with finalized file_uri (without duplicating metadata/gates)
            dummy_meta: dict[str, Any] = {"images": [], "videos": [], "audio_seconds": [], "pdfs": []}
            dummy_gates: list[str] = []
            final_parts: list[dict[str, Any]] = list(parts)
            videos = [a for a in selected_assets if a.kind == "video"]
            images = [a for a in selected_assets if a.kind == "image"]
            layers = _content_layers_for(out_facts, raw_input)
            if recipe_id in ("media.reel-qa", "media.longform-qa") and videos:
                label = "reel" if recipe_id == "media.reel-qa" else "longform"
                final_parts.extend(
                    _static_parts(label, videos[0], _duration_for(videos[0], out_facts, raw_input), policy, dummy_meta, dummy_gates, content_layers=layers)
                )
            elif recipe_id == "media.thumbnail-ab-selector" and images:
                for img in images:
                    final_parts.append(_image_part(img, "high"))
            elif recipe_id == "analytics.retention-cliff-diagnoser" and videos and _cliff_window(out_facts, raw_input):
                video = videos[0]
                start, end = _cliff_window(out_facts, raw_input)  # type: ignore[misc]
                built = _analytics.build_retention_cliff_part(
                    path=None if video.file_uri else video.upload_path,
                    file_uri=video.file_uri,
                    cliff_start_s=start,
                    cliff_end_s=end,
                    duration_seconds=_duration_for(video, out_facts, raw_input),
                    mime_type=video.mime,
                    content_layers=layers,
                )
                final_parts.extend(dict(p) if video.file_uri else _inline(dict(p), video.b64) for p in built["parts"])
            else:
                for a in selected_assets:
                    dur = _duration_for(a, out_facts, raw_input) if a.kind in ("video", "audio") else None
                    final_parts.append(_generic_part(a, dur, dummy_meta, dummy_gates, out_facts, raw_input))
            return final_parts

        result["media_parts"] = temp_parts
        result["materialize_media_parts"] = _materialize_after_authorized
        return result

    result["media_parts"] = temp_parts
    return result


def apply_trust_partitioning(
    recipe: Mapping[str, Any],
    answers: Mapping[str, Any],
    *,
    trusted_baseline_probs: Mapping[str, float] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Defense 1: apply trust-partitioned offset logits to questions marked `trust: 'untrusted'`."""
    q_specs = recipe.get("questions") if isinstance(recipe.get("questions"), Mapping) else {}
    out: dict[str, Any] = {}
    applied = False
    for qid, ans in answers.items():
        qspec = q_specs.get(qid) if isinstance(q_specs, Mapping) else None
        if (
            isinstance(qspec, Mapping)
            and qspec.get("trust") == "untrusted"
            and isinstance(ans, Mapping)
            and ans.get("type") == "noul"
            and isinstance(ans.get("noul"), (int, float))
        ):
            tier = str(qspec.get("trust_tier", "medium")).lower()
            cap_b = float(qspec.get("trust_cap_b", TRUST_LOGIT_CAP_BY_TIER.get(tier, 0.5)))
            p_trusted = float((trusted_baseline_probs or {}).get(qid, 0.5))
            u_logit = _math_kernel.logit(float(ans["noul"]))
            p_part = _math_kernel.trust_partitioned_prob(p_trusted, u_logit, cap_b=cap_b)
            out[qid] = {**ans, "noul": p_part, "raw_untrusted_noul": float(ans["noul"]), "trust_partitioned": True}
            applied = True
        else:
            out[qid] = dict(ans) if isinstance(ans, Mapping) else ans
    return out, applied


def _verified_claim_bin_table_from_ledger(
    calibration_ledger: Any | None,
    cell_id: str | None,
) -> list[dict[str, Any]] | None:
    """Load held-out cert-split Holm-Bonferroni bins ONLY from a CERTIFIED cell (MED-06)."""
    if calibration_ledger is None or not cell_id:
        return None
    loader = getattr(calibration_ledger, "load_certified_holm_bins", None)
    if not callable(loader):
        return None
    try:
        bins = loader(cell_id)
    except Exception:
        return None
    return list(bins) if isinstance(bins, list) and bins else None


def post_process_verdict(
    recipe: Mapping[str, Any],
    verdict: Mapping[str, Any],
    answers: Mapping[str, Any],
    *,
    facts: Mapping[str, Any] | None = None,
    raw_input: Any = None,
    pre_gates: Sequence[str] = (),
    calibration_ledger: Any | None = None,
    cell_id: str | None = None,
) -> dict[str, Any]:
    """Run per-recipe deterministic post-gates and record all executed gate names in `verdict['gates']`."""
    out = dict(verdict)
    gates = list(pre_gates)
    f = dict(facts or {})
    recipe_id = str(recipe.get("id", "")) if isinstance(recipe, Mapping) else ""

    # 1. Claim-evidence batch CP-UCB post-gate:
    #    - Uses ONLY held-out Holm-certified ledger bins (NEVER caller bin_table or uncertified rows)
    #    - Uses ONLY observed provider answers (NEVER caller-supplied noul_by_id!)
    #    - Controls family-wise error rate across claims via Bonferroni/Holm alpha / len(claims)
    #    - Downgrades any release action when overall_action is REJECT OR VERIFY!
    claims = _lookup("claims", f, raw_input)
    if recipe_id == "engineering.claim-evidence-check" and isinstance(claims, Sequence) and not isinstance(claims, (str, bytes)) and claims:
        verified_bin_table = _verified_claim_bin_table_from_ledger(calibration_ledger, cell_id)
        source_text = _lookup("source_text", f, raw_input)
        p_ent_global = answers.get("q_entailed", {}).get("noul") if isinstance(answers.get("q_entailed"), Mapping) else None
        p_con_global = answers.get("q_contradicted", {}).get("noul") if isinstance(answers.get("q_contradicted"), Mapping) else None
        observed_noul_by_id: dict[Any, dict[str, Any]] = {}
        for c in claims:
            if not isinstance(c, Mapping) or c.get("id") is None:
                continue
            cid = c.get("id")
            q_ent_key = f"q_claim_{cid}_entailed"
            q_con_key = f"q_claim_{cid}_contradicted"
            p_ent = (
                answers[q_ent_key].get("noul")
                if isinstance(answers.get(q_ent_key), Mapping)
                else p_ent_global
            )
            p_con = (
                answers[q_con_key].get("noul")
                if isinstance(answers.get(q_con_key), Mapping)
                else p_con_global
            )
            observed_noul_by_id[cid] = {"p_entailed": p_ent, "p_contradicted": p_con}
        fwer_alpha = 0.05 / max(1, len(claims))
        batch = _claim_gate.evaluate_claims_batch(
            claims,
            noul_by_id=observed_noul_by_id,
            bin_table=verified_bin_table,
            source_text=source_text if isinstance(source_text, str) else None,
            alpha=fwer_alpha,
        )
        gates.append("claim_cp_ucb_post")
        out["claim_gate"] = batch
        allowed_actions = set(recipe.get("allowed_actions") or ())
        if batch["overall_action"] == _claim_gate.ACTION_REJECT and out.get("action") not in ("reject", "abstain"):
            out["action"] = "reject" if "reject" in allowed_actions else "verify"
            out["reasons"] = list(out.get("reasons") or ()) + ["CLAIM_GATE_REJECTED"]
        elif batch["overall_action"] == _claim_gate.ACTION_VERIFY and out.get("action") not in ("verify", "reject", "abstain"):
            out["action"] = "verify" if "verify" in allowed_actions else "abstain"
            out["reasons"] = list(out.get("reasons") or ()) + ["CLAIM_GATE_UNVERIFIED_DOWNGRADE"]

    # 2. Media polarity twin consistency post-gate
    polarity_pairs = _lookup("polarity_twin_pairs", f, raw_input)
    if recipe_id in ("media.reel-qa", "media.longform-qa") and isinstance(polarity_pairs, Sequence) and polarity_pairs:
        pt = _media_qa.evaluate_media_polarity_twins(polarity_pairs)
        gates.append("media_polarity_twins_post")
        out["polarity_twins"] = pt
        if not pt.get("all_consistent", True):
            out["reasons"] = list(out.get("reasons") or ()) + ["POLARITY_TWIN_INCONSISTENT"]
            if out.get("action") not in ("verify", "abstain", "quarantine_tpi"):
                out["action"] = "verify"

    # 3. Thumbnail ranking post-gate
    thumb_cands = _lookup("thumbnail_candidates", f, raw_input)
    if recipe_id == "media.thumbnail-ab-selector" and isinstance(thumb_cands, Sequence) and not isinstance(thumb_cands, (str, bytes)) and thumb_cands:
        pw = _lookup("pairwise_votes", f, raw_input)
        ranking = _media_qa.rank_thumbnail_candidates(
            thumb_cands,
            pairwise_votes=pw if isinstance(pw, Sequence) else None,
        )
        gates.append("thumbnail_rank_post")
        out["thumbnail_ranking"] = ranking

    out["gates"] = list(dict.fromkeys(gates))
    return out
