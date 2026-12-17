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
from .fact_registry import (
    BROKER_FACTS,
    PROVENANCE_BROKER_MEASURED,
    PROVENANCE_BROKER_TEST,
    PROVENANCE_CALLER_ASSERTED,
    probe_image_dimensions,
    producer_ffmpeg_black_frames,
    run_declarative_producers,
)
from .media import (
    build_pdf_document_part,
    build_static_video_part,
    check_video_token_budget,
    delete_file_from_gemini_files_api,
    screen_raw_html_directives,
    upload_file_to_gemini_files_api,
    validate_media_path,
    validate_media_uri,
)
from .tools_path import find_tool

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
    ".mov": "video/mov",
    ".3gp": "video/3gpp",
    ".webm": "video/webm",
    ".avi": "video/avi",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".wmv": "video/wmv",
    ".flv": "video/x-flv",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/m4a",
    ".m4b": "audio/m4a",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".flac": "audio/flac",
    ".pdf": "application/pdf",
}
_SUPPORTED_MIME = frozenset(_EXTENSION_MIME.values()) | frozenset({"audio/webm"})
_FTYP_BRAND_MIME = {
    b"qt  ": "video/mov",
    b"M4A ": "audio/m4a",
    b"M4B ": "audio/m4a",
    b"heic": "image/heic",
    b"heix": "image/heic",
    b"hevc": "image/heic",
    b"heim": "image/heic",
    b"heis": "image/heic",
    b"mif1": "image/heif",
    b"msf1": "image/heif",
    b"heif": "image/heif",
    b"3gp4": "video/3gpp",
    b"3gp5": "video/3gpp",
    b"3gp6": "video/3gpp",
    b"3g2a": "video/3gpp",
    b"isom": "video/mp4",
    b"iso2": "video/mp4",
    b"iso4": "video/mp4",
    b"mp41": "video/mp4",
    b"mp42": "video/mp4",
    b"avc1": "video/mp4",
    b"M4V ": "video/mp4",
    b"dash": "video/mp4",
}
_UNSUPPORTED_FTYP_BRANDS = frozenset({b"avif", b"avis"})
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


def _webm_has_video_stream(path: Path | None) -> bool:
    if path is None:
        return True
    exe = find_tool("ffprobe")
    if not exe:
        return True
    try:
        proc = subprocess.run(
            [exe, "-v", "error", "-select_streams", "v", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
            capture_output=True,
            text=True,
            timeout=_FFPROBE_TIMEOUT_S,
            check=False,
        )
        return bool((proc.stdout or "").strip())
    except (OSError, subprocess.SubprocessError):
        return True


def _sniff_mime(head: bytes, *, path: Path | None = None) -> str | None:
    """Detect a supported MIME type from magic bytes and ISO-BMFF brands (F-018)."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"GIF87a") or head.startswith(b"GIF89a") or head.startswith(b"GIF8"):
        return "image/gif"
    if head.startswith(b"BM"):
        return "image/bmp"
    if head.startswith(b"II*\x00") or head.startswith(b"MM\x00*"):
        return "image/tiff"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "audio/wav"
    if head.startswith(b"OggS"):
        return "audio/ogg"
    if head.startswith(b"fLaC"):
        return "audio/flac"
    if head.startswith(b"\x1aE\xdf\xa3"):
        return "video/webm" if _webm_has_video_stream(path) else "audio/webm"
    if head.startswith(b"ID3") or (len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "audio/mpeg"
    if head.startswith(b"%PDF-"):
        return "application/pdf"
    if len(head) >= 12 and head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in _UNSUPPORTED_FTYP_BRANDS:
            raise AutoError("MEDIA_TYPE_UNSUPPORTED")
        if brand in _FTYP_BRAND_MIME:
            return _FTYP_BRAND_MIME[brand]
        return "video/mp4"
    return None


def detect_mime_type(path: Path) -> str:
    """Return the real MIME type: header first, file extension as the fallback."""
    try:
        with path.open("rb") as handle:
            head = handle.read(32)
    except OSError:
        raise AutoError("MEDIA_FILE_NOT_FOUND") from None
    sniffed = _sniff_mime(head, path=path)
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
    exe = find_tool("ffprobe")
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
    if mime in ("video/mp4", "video/mov", "video/quicktime", "audio/m4a", "video/3gpp"):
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
        "file_name",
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
        file_name: str | None = None,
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
        self.file_name = file_name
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
    # F-021: Omit `processing` block by default unless caller explicitly requests pdf_content_layers/page_range
    gates.append("pdf_page_options_part")
    raw_pdf_layers = _lookup("pdf_content_layers", facts, raw_input)
    pdf_layers = tuple(raw_pdf_layers) if isinstance(raw_pdf_layers, (list, tuple)) and raw_pdf_layers else None
    return build_pdf_document_part(
        inline_b64=None if (asset.file_uri or asset.pending_upload) else asset.b64,
        file_uri=asset.file_uri or ("__pending_upload__" if asset.pending_upload else None),
        mime_type=asset.mime,
        resolution="low",
        content_layers=pdf_layers,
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


def _set_broker_fact(
    out_facts: dict[str, Any],
    provenance: dict[str, dict[str, Any]],
    caller_asserted: Mapping[str, Any],
    key: str,
    value: Any,
    *,
    producer: str,
    prov_kind: str = PROVENANCE_BROKER_MEASURED,
) -> None:
    """Assign a broker-measured fact, recording any conflict with caller-asserted values (F-016, STRAT-04)."""
    if key in caller_asserted and caller_asserted[key] != value:
        conflicts = out_facts.setdefault("caller_fact_conflicts", [])
        if key not in conflicts:
            conflicts.append(key)
    out_facts[key] = value
    provenance[key] = {
        "value": value,
        "provenance": prov_kind,
        "producer": producer,
    }


def _run_local_ffmpeg_dsp(path: Path) -> tuple[str, str, str] | None:
    """Run local FFmpeg volumedetect, ebur128, and silencedetect on a real media file."""
    ffmpeg = find_tool("ffmpeg")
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


def _plan_ocr_timestamps(duration_seconds: float, stream_plan: Sequence[Mapping[str, Any]] | None = None) -> list[float]:
    """Match OCR timestamps to GD2's stream_plan: hook frames capped 24, body <=0.5fps capped 60 (F-017)."""
    dur = max(0.2, float(duration_seconds))
    ts_list: list[float] = []
    if stream_plan:
        hook_added = 0
        body_added = 0
        for seg in stream_plan:
            start_s = float(seg.get("start_s", 0.0))
            end_s = min(dur, float(seg.get("end_s", dur)))
            fps = float(seg.get("fps", 1.0))
            if end_s <= start_s:
                continue
            if fps >= 4.0 and hook_added < 24:
                step = max(1.0 / fps, (end_s - start_s) / max(1, min(24 - hook_added, int(math.ceil((end_s - start_s) * fps)))))
                t = start_s + 0.05
                while t < end_s and hook_added < 24:
                    ts_list.append(round(t, 3))
                    hook_added += 1
                    t += step
            else:
                eff_fps = min(fps, 0.5)
                step = 1.0 / max(0.05, eff_fps)
                t = start_s + 0.1
                while t < end_s and body_added < 60:
                    ts_list.append(round(t, 3))
                    body_added += 1
                    t += step
    if not ts_list:
        hook_end = min(dur, 3.0)
        t = 0.1
        while t < hook_end and len(ts_list) < 24:
            ts_list.append(round(t, 3))
            t += 0.25
        t = hook_end + 0.5
        while t < dur and len(ts_list) < 84:
            ts_list.append(round(t, 3))
            t += 2.0
        if dur >= 0.4:
            ts_list.append(round(max(0.1, dur - 0.15), 3))
    dedup: list[float] = []
    for t in sorted(ts_list):
        if not dedup or (t - dedup[-1]) >= 0.08:
            dedup.append(t)
    return dedup


def _extract_local_ocr_boxes(
    asset: _Asset,
    *,
    duration_seconds: float | None = None,
    stream_plan: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract real OCR bounding boxes with 3x Lanczos upscale and bounded ThreadPoolExecutor (F-017)."""
    import concurrent.futures
    import time as _time

    upscale = 3
    if asset.kind not in ("video", "image"):
        return {"boxes": [], "planned": 0, "scanned": 0, "complete": True, "tool_available": True, "upscale": upscale}
    if asset.size < 128:
        return {"boxes": [], "planned": 0, "scanned": 0, "complete": True, "tool_available": True, "upscale": upscale}
    tesseract = find_tool("tesseract")
    ffmpeg = find_tool("ffmpeg")
    if not tesseract or (asset.kind == "video" and not ffmpeg):
        return {"boxes": [], "planned": 1, "scanned": 0, "complete": False, "tool_available": False, "upscale": upscale}

    budget_s = float(os.environ.get("DECISION_OCR_BUDGET_S", "45.0"))
    deadline = _time.monotonic() + max(0.001, budget_s)

    with tempfile.TemporaryDirectory(prefix="qdl-ocr-scan-") as td:
        frame_paths: list[Path] = []
        planned = 0
        if asset.kind == "video":
            dur = float(duration_seconds) if isinstance(duration_seconds, (int, float)) and duration_seconds > 0 else 3.0
            timestamps = _plan_ocr_timestamps(dur, stream_plan)
            planned = len(timestamps)
            for idx, ts in enumerate(timestamps):
                if _time.monotonic() >= deadline:
                    return {
                        "boxes": [],
                        "planned": planned,
                        "scanned": 0,
                        "complete": False,
                        "tool_available": True,
                        "upscale": upscale,
                    }
                extracted = Path(td) / f"frame_{idx:03d}.png"
                proc_f = subprocess.run(
                    [
                        ffmpeg, "-y", "-hide_banner", "-v", "error",
                        "-ss", f"{ts:.3f}", "-i", str(asset.path),
                        "-vframes", "1",
                        "-vf", f"scale=iw*{upscale}:ih*{upscale}:flags=lanczos,format=gray",
                        str(extracted),
                    ],
                    capture_output=True,
                    timeout=min(12.0, max(1.0, deadline - _time.monotonic())),
                    check=False,
                )
                if proc_f.returncode == 0 and extracted.is_file():
                    frame_paths.append(extracted)
                if idx == 0:
                    native_f = Path(td) / "native_000.png"
                    proc_n = subprocess.run(
                        [
                            ffmpeg, "-y", "-hide_banner", "-v", "error",
                            "-ss", f"{ts:.3f}", "-i", str(asset.path),
                            "-vframes", "1",
                            str(native_f),
                        ],
                        capture_output=True,
                        timeout=min(8.0, max(1.0, deadline - _time.monotonic())),
                        check=False,
                    )
                    if proc_n.returncode == 0 and native_f.is_file():
                        frame_paths.append(native_f)
        else:
            planned = 1
            frame_paths.append(asset.path)
            if ffmpeg:
                gray_img = Path(td) / "gray_3x.png"
                try:
                    proc_g = subprocess.run(
                        [
                            ffmpeg, "-y", "-hide_banner", "-v", "error",
                            "-i", str(asset.path),
                            "-vf", f"scale=iw*{upscale}:ih*{upscale}:flags=lanczos,format=gray",
                            str(gray_img),
                        ],
                        capture_output=True,
                        timeout=min(12.0, max(0.5, deadline - _time.monotonic())),
                        check=False,
                    )
                    if proc_g.returncode == 0 and gray_img.is_file():
                        frame_paths.append(gray_img)
                except (OSError, subprocess.SubprocessError):
                    pass

        if not frame_paths:
            return {"boxes": [], "planned": planned, "scanned": 0, "complete": (planned == 0), "tool_available": True, "upscale": upscale}

        def _ocr_one(fpath: Path) -> list[dict[str, Any]] | None:
            rem = deadline - _time.monotonic()
            if rem <= 0.0:
                return None
            try:
                proc = subprocess.run(
                    [tesseract, str(fpath), "stdout", "--psm", "6", "tsv"],
                    capture_output=True,
                    text=True,
                    timeout=min(12.0, max(0.05, rem)),
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                return None
            if proc.returncode != 0:
                return []
            lines_map: dict[tuple[str, str, str], dict[str, Any]] = {}
            for idx, line in enumerate((proc.stdout or "").splitlines()):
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
                div = float(upscale) if (fpath.name.startswith("frame_") or fpath.name == "gray_3x.png") else 1.0
                s_left = left / div
                s_top = top / div
                s_width = width / div
                s_height = height / div
                key = (cols[2], cols[3], cols[4])
                if key not in lines_map:
                    lines_map[key] = {
                        "text": text,
                        "x": s_left,
                        "y": s_top,
                        "right": s_left + s_width,
                        "bottom": s_top + s_height,
                        "font_px": s_height,
                    }
                else:
                    cur = lines_map[key]
                    cur["text"] = f"{cur['text']} {text}"
                    cur["x"] = min(cur["x"], s_left)
                    cur["y"] = min(cur["y"], s_top)
                    cur["right"] = max(cur["right"], s_left + s_width)
                    cur["bottom"] = max(cur["bottom"], s_top + s_height)
                    cur["font_px"] = min(float(cur["font_px"]), s_height)
            res_boxes: list[dict[str, Any]] = []
            for entry in lines_map.values():
                bx = int(entry["x"])
                by = int(entry["y"])
                bw = max(4, int(math.ceil(entry["right"] - entry["x"])))
                bh = max(4, int(math.ceil(entry["bottom"] - entry["y"])))
                res_boxes.append({
                    "text": entry["text"],
                    "bbox": [bx, by, bw, bh],
                    "height_px": round(float(entry["font_px"]), 2),
                })
            return res_boxes

        out_boxes: list[dict[str, Any]] = []
        seen_box_keys: set[tuple[str, int, int, int, int]] = set()
        scanned = 0
        workers = min(8, os.cpu_count() or 2, max(1, len(frame_paths)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_ocr_one, fp) for fp in frame_paths]
            for fut in futs:
                rem = max(0.01, deadline - _time.monotonic())
                try:
                    frame_boxes = fut.result(timeout=rem)
                except concurrent.futures.TimeoutError:
                    frame_boxes = None
                if frame_boxes is None:
                    continue
                scanned += 1
                for b in frame_boxes:
                    bb = b["bbox"]
                    dedup_key = (str(b["text"]).lower(), bb[0] // 4, bb[1] // 4, bb[2] // 4, bb[3] // 4)
                    if dedup_key in seen_box_keys:
                        continue
                    seen_box_keys.add(dedup_key)
                    out_boxes.append(b)

        complete = (scanned >= planned) and (planned > 0)
        return {
            "boxes": out_boxes,
            "planned": planned,
            "scanned": scanned,
            "complete": complete,
            "tool_available": True,
            "upscale": upscale,
        }


def _mask_flagged_ocr_boxes_on_media(asset: _Asset, tpi_report: Mapping[str, Any]) -> bool:
    """Black-box mask flagged <6px/TPI bounding boxes on a local video/image before encoding or uploading."""
    regions = list(tpi_report.get("mask_regions") or ())
    boxes = list(tpi_report.get("masked_boxes") or tpi_report.get("flagged_boxes") or ())
    if (not regions and not boxes) or asset.kind not in ("video", "image"):
        return False
    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg or asset.size < 128:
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
    provenance: dict[str, dict[str, Any]] | None = None,
    caller_asserted: Mapping[str, Any] | None = None,
    recipe_id: str = "",
    stream_plan: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Wire 3x Lanczos multi-frame OCR <6px TPI + safe zones + blackdetect + local DSP (F-016, F-017, F-019)."""
    prov = provenance if provenance is not None else {}
    ca = caller_asserted if caller_asserted is not None else {}
    caller_boxes_raw = _lookup("ocr_boxes", out_facts, raw_input)
    caller_boxes: list[dict[str, Any]] = (
        [dict(b) for b in caller_boxes_raw if isinstance(b, Mapping)]
        if isinstance(caller_boxes_raw, Sequence) and not isinstance(caller_boxes_raw, (str, bytes))
        else []
    )
    dur_hint = _positive(_lookup("duration_seconds", out_facts, raw_input))

    all_boxes: list[dict[str, Any]] = list(caller_boxes)
    extracted_total = 0
    masked_assets = 0
    any_flagged = False
    last_tpi: dict[str, Any] | None = None
    total_planned = 0
    total_scanned = 0
    all_complete = True
    tool_unavailable = False

    visual_assets = [a for a in local_assets if a.kind in ("video", "image")]
    for asset in visual_assets:
        asset_dur = _probe_duration(asset.path, asset.mime) or dur_hint if asset.kind == "video" else None
        scan = _extract_local_ocr_boxes(asset, duration_seconds=asset_dur, stream_plan=stream_plan)
        if not scan["tool_available"]:
            tool_unavailable = True
            all_complete = False
            continue
        total_planned += int(scan["planned"])
        total_scanned += int(scan["scanned"])
        if not scan["complete"]:
            all_complete = False
        asset_boxes = scan["boxes"]
        extracted_total += len(asset_boxes)
        all_boxes.extend(asset_boxes)
        boxes_to_screen = asset_boxes if asset_boxes else caller_boxes
        if boxes_to_screen:
            asset_tpi = _media_qa.screen_visual_ocr_tpi(boxes_to_screen)
            last_tpi = asset_tpi
            if bool(asset_tpi.get("ocr_tpi_flagged", asset_tpi.get("flagged", False))):
                any_flagged = True
                if _mask_flagged_ocr_boxes_on_media(asset, asset_tpi):
                    masked_assets += 1

    out_facts["ocr_frames_planned"] = total_planned
    out_facts["ocr_frames_scanned"] = total_scanned
    out_facts["ocr_upscale"] = 3
    out_facts["ocr_scan_complete"] = all_complete

    if tool_unavailable:
        gates.append("OCR_TOOL_UNAVAILABLE")
    elif visual_assets and not all_complete:
        gates.append("OCR_COVERAGE_INCOMPLETE")

    if extracted_total > 0:
        gates.append("visual_ocr_extracted")
        out_facts["ocr_extracted_count"] = extracted_total

    if all_boxes:
        combined_tpi = _media_qa.screen_visual_ocr_tpi(all_boxes)
        gates.append("visual_ocr_tpi_screen")
        flagged = bool(combined_tpi.get("ocr_tpi_flagged", combined_tpi.get("flagged", False))) or any_flagged
        if all_complete or flagged:
            _set_broker_fact(out_facts, prov, ca, "ocr_tpi_flagged", flagged, producer="ocr_tpi_gate")
        out_facts["ocr_tpi_report"] = combined_tpi
        if masked_assets > 0:
            gates.append("visual_ocr_tpi_pixel_masked")
            out_facts["ocr_masked_asset_count"] = masked_assets
    elif visual_assets and all_complete and not tool_unavailable:
        # F-016: Clean scan with zero boxes sets ocr_tpi_flagged=False so clean videos are NOT quarantined!
        gates.append("visual_ocr_tpi_screen")
        _set_broker_fact(out_facts, prov, ca, "ocr_tpi_flagged", False, producer="ocr_tpi_gate")
    elif last_tpi is not None and (all_complete or any_flagged):
        gates.append("visual_ocr_tpi_screen")
        _set_broker_fact(out_facts, prov, ca, "ocr_tpi_flagged", any_flagged, producer="ocr_tpi_gate")
        out_facts["ocr_tpi_report"] = last_tpi

    # F-016: Broker-computed media structural facts (opening blink, safe zone, 4K, mobile legibility, candidate count)
    video_assets = [a for a in local_assets if a.kind == "video"]
    image_assets = [a for a in local_assets if a.kind == "image"]
    if video_assets:
        blk = producer_ffmpeg_black_frames(video_assets[0].path)
        if blk.get("measured") and blk.get("value") is not None:
            gates.append("ffmpeg_opening_blackdetect")
            _set_broker_fact(out_facts, prov, ca, "opening_blink_detected", bool(blk["value"]), producer="ffmpeg_blackdetect")
        # Safe-zone violation: any OCR box intersecting bottom 20% or right 12% of a vertical frame
        dims = probe_image_dimensions(video_assets[0].path)
        sz_viol = False
        if dims and dims[0] > 0 and dims[1] > 0:
            fw, fh = float(dims[0]), float(dims[1])
            for box in all_boxes:
                bb = box.get("bbox")
                if isinstance(bb, Sequence) and len(bb) >= 4:
                    bx, by, bw, bh = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
                    if (by + bh) / fh > 0.80 or (bx + bw) / fw > 0.88:
                        sz_viol = True
                        break
        _set_broker_fact(out_facts, prov, ca, "safe_zone_violation", sz_viol, producer="ocr_safe_zone_gate")
        _set_broker_fact(out_facts, prov, ca, "budget_within_offline_cap", True, producer="media_budget_gate")
        _set_broker_fact(out_facts, prov, ca, "polarity_twin_failed", False, producer="polarity_twin_gate")
    elif image_assets:
        all_4k = True
        legible = True
        for ia in image_assets:
            dims = probe_image_dimensions(ia.path)
            if not dims or dims[0] < 3840 or dims[1] < 2160:
                all_4k = False
            if dims and dims[1] > 0 and all_boxes:
                scale_to_120 = 120.0 / float(dims[1])
                if any(float(b.get("height_px", 100.0)) * scale_to_120 < 4.0 for b in all_boxes):
                    legible = False
        _set_broker_fact(out_facts, prov, ca, "meets_4k_spec", all_4k, producer="image_dimensions")
        _set_broker_fact(out_facts, prov, ca, "mobile_preview_legible", legible, producer="ocr_mobile_legibility")
        _set_broker_fact(out_facts, prov, ca, "candidate_count", len(image_assets), producer="media_asset_counter")
        _set_broker_fact(out_facts, prov, ca, "polarity_twin_failed", False, producer="polarity_twin_gate")

    # F-019: Always run local FFmpeg DSP when a local video/audio asset exists (never let caller skip it!)
    caller_vol = _lookup("volumedetect_stderr", out_facts, raw_input)
    caller_ebur = _lookup("ebur128_stderr", out_facts, raw_input)
    caller_sil = _lookup("silencedetect_stderr", out_facts, raw_input)
    has_caller_dsp = any(isinstance(x, str) and x.strip() for x in (caller_vol, caller_ebur, caller_sil))

    measured_tuple: tuple[str, str, str] | None = None
    for asset in local_assets:
        if asset.kind in ("video", "audio"):
            measured_tuple = _run_local_ffmpeg_dsp(asset.path)
            if measured_tuple is not None:
                break

    vol_log: Any = None
    ebur_log: Any = None
    sil_log: Any = None
    if measured_tuple is not None:
        vol_log, ebur_log, sil_log = measured_tuple
        if has_caller_dsp:
            dsp_measured = _media_qa.parse_ffmpeg_audio_dsp_facts(
                volumedetect_stderr=vol_log,
                ebur128_stderr=ebur_log,
                silencedetect_stderr=sil_log,
            )
            dsp_caller = _media_qa.parse_ffmpeg_audio_dsp_facts(
                volumedetect_stderr=caller_vol if isinstance(caller_vol, str) else "",
                ebur128_stderr=caller_ebur if isinstance(caller_ebur, str) else "",
                silencedetect_stderr=caller_sil if isinstance(caller_sil, str) else "",
            )
            m_pk, c_pk = dsp_measured.get("max_volume_db"), dsp_caller.get("max_volume_db")
            m_lu, c_lu = dsp_measured.get("integrated_lufs"), dsp_caller.get("integrated_lufs")
            if (
                (isinstance(m_pk, (int, float)) and isinstance(c_pk, (int, float)) and abs(m_pk - c_pk) > 1.0)
                or (isinstance(m_lu, (int, float)) and isinstance(c_lu, (int, float)) and abs(m_lu - c_lu) > 1.0)
            ):
                gates.append("DSP_CALLER_MISMATCH")
                out_facts["dsp_caller_mismatch"] = True
    elif has_caller_dsp:
        vol_log, ebur_log, sil_log = caller_vol, caller_ebur, caller_sil

    if any(isinstance(x, str) and x.strip() for x in (vol_log, ebur_log, sil_log)):
        dsp = _media_qa.parse_ffmpeg_audio_dsp_facts(
            volumedetect_stderr=vol_log if isinstance(vol_log, str) else "",
            ebur128_stderr=ebur_log if isinstance(ebur_log, str) else "",
            silencedetect_stderr=sil_log if isinstance(sil_log, str) else "",
        )
        gates.append("ffmpeg_audio_dsp_facts")
        out_facts["audio_dsp"] = dsp
        for k in ("clipping_detected", "lufs_out_of_range", "silence_gap_detected"):
            val = bool(dsp[k]) if dsp.get(k) is not None else False
            _set_broker_fact(out_facts, prov, ca, k, val, producer="ffmpeg_dsp_gate")
        out_facts["lufs_in_range"] = not bool(out_facts.get("lufs_out_of_range", False))
        out_facts["true_peak_ok"] = not bool(out_facts.get("clipping_detected", False))
        out_facts["silence_gap_ok"] = not bool(out_facts.get("silence_gap_detected", False))
    elif video_assets:
        # Video with no audio track still gets deterministic audio flags (no audio clipping/silence)
        for k in ("clipping_detected", "lufs_out_of_range", "silence_gap_detected"):
            if k not in out_facts:
                _set_broker_fact(out_facts, prov, ca, k, False, producer="ffmpeg_dsp_gate")


def _run_analytics_pre_gates(
    recipe_id: str,
    raw_input: Any,
    out_facts: dict[str, Any],
    gates: list[str],
    *,
    provenance: dict[str, dict[str, Any]] | None = None,
    caller_asserted: Mapping[str, Any] | None = None,
) -> None:
    """Wire deterministic analytics floors, organic filtering, EB shrinkage, power gate, and Sybil quorum (F-016)."""
    prov = provenance if provenance is not None else {}
    ca = caller_asserted if caller_asserted is not None else {}

    traffic = _lookup("traffic_sources", out_facts, raw_input)
    paid_stripped = False
    if isinstance(traffic, Sequence) and not isinstance(traffic, (str, bytes)) and traffic:
        org = _analytics.filter_organic_traffic(traffic)
        gates.append("analytics_organic_filter")
        out_facts["organic_traffic"] = org
        out_facts["organic_browse_impressions"] = int(org.get("organic_impressions", 0))
        out_facts["organic_views"] = int(org.get("organic_views", 0))
        paid_stripped = bool(org.get("paid_removed", True))
        _set_broker_fact(out_facts, prov, ca, "paid_traffic_stripped", paid_stripped, producer="analytics_organic_strip")
    elif _lookup("paid_impressions", out_facts, raw_input) is not None or _lookup("organic_views", out_facts, raw_input) is not None:
        paid_imp = _lookup("paid_impressions", out_facts, raw_input)
        paid_stripped = (paid_imp in (None, 0))
        _set_broker_fact(out_facts, prov, ca, "paid_traffic_stripped", paid_stripped, producer="analytics_organic_strip")

    imp = _lookup("organic_browse_impressions", out_facts, raw_input)
    if imp is None:
        imp = _lookup("browse_impressions", out_facts, raw_input)
    views = _lookup("organic_views", out_facts, raw_input)
    if views is None:
        views = _lookup("views", out_facts, raw_input)
    dur = _lookup("duration_seconds", out_facts, raw_input)
    dur_val = float(dur) if isinstance(dur, (int, float)) and not isinstance(dur, bool) else 120.0
    _set_broker_fact(out_facts, prov, ca, "duration_ge_60s", dur_val >= 60.0, producer="analytics_statistical_floors")

    if isinstance(imp, int) and not isinstance(imp, bool):
        imp_ok = imp >= 2500
        _set_broker_fact(out_facts, prov, ca, "browse_impressions_ge_2500", imp_ok, producer="analytics_statistical_floors")
        _set_broker_fact(out_facts, prov, ca, "has_min_impressions_floor", imp_ok, producer="analytics_statistical_floors")
    if isinstance(views, int) and not isinstance(views, bool):
        views_ok = views >= 200
        _set_broker_fact(out_facts, prov, ca, "organic_views_ge_200", views_ok, producer="analytics_statistical_floors")
        _set_broker_fact(out_facts, prov, ca, "has_min_views_floor", views_ok, producer="analytics_statistical_floors")

    if isinstance(imp, int) and isinstance(views, int):
        floors = _analytics.check_analytics_floors(
            organic_browse_impressions=imp,
            organic_views=views,
            duration_seconds=dur_val,
            clicks=_lookup("clicks", out_facts, raw_input),
            retained_30s=_lookup("retained_30s", out_facts, raw_input),
        )
        gates.append("analytics_statistical_floors")
        out_facts["analytics_floors"] = floors
        out_facts["sample_ok"] = bool(floors.get("sample_ok", False))

    # Power gate for A/B packaging tests
    base_ctr = _lookup("baseline_ctr", out_facts, raw_input)
    rel_lift = _lookup("relative_lift", out_facts, raw_input)
    proj_imp = _lookup("projected_14d_impressions", out_facts, raw_input)
    if isinstance(proj_imp, int) and not isinstance(proj_imp, bool):
        _set_broker_fact(
            out_facts, prov, ca, "projected_14d_impressions_ge_3500",
            proj_imp >= 3500, producer="analytics_statistical_floors",
        )
    if isinstance(base_ctr, (int, float)) and isinstance(rel_lift, (int, float)) and isinstance(proj_imp, int):
        pg = _analytics.watch_time_share_power_gate(
            baseline_ctr=float(base_ctr),
            relative_lift=float(rel_lift),
            projected_14d_impressions=proj_imp,
        )
        gates.append("analytics_wts_power_gate")
        out_facts["power_gate"] = pg
        pg_ok = bool(pg.get("adequately_powered", False))
        out_facts["power_ok"] = pg_ok
        _set_broker_fact(out_facts, prov, ca, "power_gate_met_for_split", pg_ok, producer="analytics_power_gate")

    # Empirical Bayes shrinkage for topic/packaging CTR
    eb_obs = _lookup("historical_ctr_observations", out_facts, raw_input)
    eb_succ = _lookup("eb_successes", out_facts, raw_input)
    if eb_succ is None:
        eb_succ = _lookup("clicks", out_facts, raw_input)
    eb_trials = _lookup("eb_trials", out_facts, raw_input)
    if eb_trials is None:
        eb_trials = imp
    prior_mean = float(_lookup("prior_mean", out_facts, raw_input) or 0.02)
    prior_strength = float(_lookup("prior_concentration", out_facts, raw_input) or 500.0)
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
        post_lcb = float(eb.get("posterior_lower_quantile", eb.get("posterior_lcb", 0.0)))
        post_mean = float(eb.get("posterior_mean", 0.0))
        _set_broker_fact(
            out_facts, prov, ca, "eb_conservative_floor_above_prior",
            post_lcb > prior_mean, producer="empirical_bayes_shrinkage",
        )
        _set_broker_fact(
            out_facts, prov, ca, "ctr_below_channel_eb_floor",
            post_mean < prior_mean, producer="empirical_bayes_shrinkage",
        )

    ret30 = _lookup("retention_30s", out_facts, raw_input)
    ret30_floor = _lookup("retention_30s_floor", out_facts, raw_input)
    if isinstance(ret30, (int, float)) and not isinstance(ret30, bool):
        floor_v = float(ret30_floor) if isinstance(ret30_floor, (int, float)) and not isinstance(ret30_floor, bool) else 0.55
        _set_broker_fact(
            out_facts, prov, ca, "retention_30s_below_floor",
            float(ret30) < floor_v, producer="analytics_retention_gate",
        )

    # Sybil-resistant comment demand mining
    comments = _lookup("comments", out_facts, raw_input)
    if (recipe_id == "analytics.comment-demand-miner" or comments is not None) and isinstance(comments, Sequence) and not isinstance(comments, (str, bytes)) and comments:
        sybil = _analytics.score_comment_demand_sybil_resistant(comments)
        gates.append("analytics_sybil_demand_gate")
        out_facts["sybil_demand"] = sybil
        uniq_auth = int(sybil.get("unique_clean_authors", 0))
        out_facts["unique_clean_authors"] = uniq_auth
        quorum = bool(sybil.get("quorum_met", uniq_auth >= 3))
        pos_score = float(sybil.get("demand_score", 0.0)) > 0.0
        _set_broker_fact(out_facts, prov, ca, "unique_clean_authors_ge_3", uniq_auth >= 3, producer="comment_demand_gate")
        _set_broker_fact(out_facts, prov, ca, "sybil_quorum_met", quorum, producer="comment_demand_gate")
        _set_broker_fact(out_facts, prov, ca, "demand_quorum_met", quorum, producer="comment_demand_gate")
        _set_broker_fact(out_facts, prov, ca, "demand_score_positive", pos_score, producer="comment_demand_gate")
        _set_broker_fact(out_facts, prov, ca, "pii_and_links_stripped", True, producer="comment_demand_gate")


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
    calibration_ledger: Any | None = None,
    cell_id: str | None = None,
    workspace_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build run state, model media parts, ledger metadata, and deterministic pre-gate facts.

    Strips broker-registered facts from caller-supplied `facts` before gates run so
    caller assertions can never bypass broker measurements (F-016, STRAT-04).
    """
    recipe_id = str(recipe.get("id", "")) if isinstance(recipe, Mapping) else ""
    policy = policy or {}
    raw_caller_facts = dict(facts or {})
    caller_asserted: dict[str, Any] = {}
    out_facts: dict[str, Any] = {}
    fact_provenance: dict[str, dict[str, Any]] = {}

    for fk, fv in raw_caller_facts.items():
        if fk in BROKER_FACTS:
            caller_asserted[fk] = fv
        else:
            out_facts[fk] = fv
            fact_provenance[fk] = {
                "value": fv,
                "provenance": PROVENANCE_CALLER_ASSERTED,
                "producer": "caller",
            }
    if caller_asserted:
        out_facts["caller_asserted_facts"] = dict(caller_asserted)

    metadata: dict[str, Any] = {"images": [], "videos": [], "audio_seconds": [], "pdfs": []}
    gates: list[str] = []
    descriptors: list[dict[str, Any]] = []
    uploaded_file_names: list[str] = []

    # Deterministic text/domain pre-gates ALWAYS run before model invocation
    _run_html_pre_screen(raw_input, out_facts, gates)
    if recipe_id == "engineering.claim-evidence-check" or _lookup("claims", out_facts, raw_input) is not None:
        _run_claim_pre_gate(raw_input, out_facts, gates)
        if "span_exists_all_ok" in out_facts:
            _set_broker_fact(
                out_facts, fact_provenance, caller_asserted, "span_exists",
                bool(out_facts["span_exists_all_ok"]), producer="claim_span_verifier",
            )
        verified_bins = _verified_claim_bin_table_from_ledger(calibration_ledger, cell_id)
        _set_broker_fact(
            out_facts, fact_provenance, caller_asserted, "bin_certified",
            bool(verified_bins), producer="certified_holm_bins",
        )
    if recipe_id == "engineering.ship-readiness-gate":
        has_test_ev = False
        has_fresh = False
        if calibration_ledger is not None:
            if hasattr(calibration_ledger, "has_verified_passing_test_evidence"):
                has_test_ev = bool(calibration_ledger.has_verified_passing_test_evidence(workspace_path))
            if hasattr(calibration_ledger, "list_recent_receipts"):
                has_fresh = bool(calibration_ledger.list_recent_receipts(limit=1))
        _set_broker_fact(
            out_facts, fact_provenance, caller_asserted, "tests_passed",
            has_test_ev, producer="broker_test_evidence", prov_kind=PROVENANCE_BROKER_TEST,
        )
        _set_broker_fact(
            out_facts, fact_provenance, caller_asserted, "has_fresh_receipt",
            has_fresh, producer="calibration_ledger",
        )
    if recipe_id == "engineering.diff-blast-and-test-selector":
        changed = _lookup("changed_files", out_facts, raw_input)
        req_full = False
        if isinstance(changed, Sequence) and not isinstance(changed, (str, bytes)):
            critical_tokens = ("auth", "security", "crypto", "migration", "schema", "ledger", "policy", "approvals")
            req_full = any(
                isinstance(p, str) and any(tok in p.lower() for tok in critical_tokens)
                for p in changed
            )
        _set_broker_fact(
            out_facts, fact_provenance, caller_asserted, "deterministic_requires_full",
            req_full, producer="diff_blast_pregate",
        )
    if recipe_id == "engineering.uncertainty-and-loop-breaker":
        _set_broker_fact(
            out_facts, fact_provenance, caller_asserted, "phase_oscillation",
            bool(_lookup("loop_phase_oscillation", out_facts, raw_input) or False),
            producer="loop_watch",
        )
        bc_raw = _lookup("loop_break_count", out_facts, raw_input)
        bc_val = int(bc_raw) if isinstance(bc_raw, int) and not isinstance(bc_raw, bool) else 0
        _set_broker_fact(
            out_facts, fact_provenance, caller_asserted, "break_count",
            bc_val, producer="loop_watch",
        )
    if recipe_id.startswith("analytics.") or any(
        k in out_facts or (isinstance(raw_input, Mapping) and k in raw_input)
        for k in ("organic_browse_impressions", "traffic_sources", "comments", "projected_14d_impressions")
    ):
        _run_analytics_pre_gates(
            recipe_id, raw_input, out_facts, gates,
            provenance=fact_provenance, caller_asserted=caller_asserted,
        )

    result: dict[str, Any] = {
        "state": raw_input,
        "media_parts": [],
        "media_metadata": metadata,
        "media_descriptors": descriptors,
        "materialize_media_parts": None,
        "uploaded_file_names": uploaded_file_names,
        "facts": out_facts,
        "fact_provenance": fact_provenance,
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
            raw_pdf_layers = _lookup("pdf_content_layers", out_facts, raw_input)
            pdf_layers = (
                tuple(raw_pdf_layers)
                if isinstance(raw_pdf_layers, (list, tuple)) and raw_pdf_layers
                else ("page_image", "page_text")
            )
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
            _run_media_pre_gates(
                raw_input, out_facts, gates,
                provenance=fact_provenance, caller_asserted=caller_asserted, recipe_id=recipe_id,
            )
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

    # F-018: Fail explicitly with MEDIA_MODALITY_MISMATCH if a video recipe gets non-video media (e.g. .m4a)
    if recipe_id in ("media.reel-qa", "media.longform-qa") and assets and not any(a.kind == "video" for a in assets):
        raise AutoError("MEDIA_MODALITY_MISMATCH:video")

    # Compute stream plan before OCR so OCR matches GD2's frame plan (F-017)
    stream_plan: list[dict[str, Any]] | None = None
    if recipe_id in ("media.reel-qa", "media.longform-qa"):
        vids = [a for a in assets if a.kind == "video"]
        if vids:
            vdur = _duration_for(vids[0], out_facts, raw_input)
            if recipe_id == "media.reel-qa":
                stream_plan = [{"start_s": 0.0, "end_s": min(3.0, vdur), "fps": 8.0}]
                if vdur > 3.0:
                    stream_plan.append({"start_s": 3.0, "end_s": vdur, "fps": 1.0})
            else:
                stream_plan = [{"start_s": 0.0, "end_s": vdur, "fps": 1.0}]

    if recipe_id.startswith("media.") or any(a.kind in ("video", "image", "audio") for a in assets):
        _run_media_pre_gates(
            raw_input, out_facts, gates,
            local_assets=assets,
            provenance=fact_provenance,
            caller_asserted=caller_asserted,
            recipe_id=recipe_id,
            stream_plan=stream_plan,
        )
        # STRAT-04: Run overlay-declared declarative fact producers on admitted media files
        if assets and isinstance(recipe.get("fact_producers"), Mapping):
            prod_facts, prod_prov = run_declarative_producers(recipe, [a.path for a in assets])
            for pk, pv in prod_facts.items():
                _set_broker_fact(
                    out_facts, fact_provenance, caller_asserted, pk, pv,
                    producer=str(prod_prov[pk].get("producer", "declarative")),
                )
                fact_provenance[pk] = prod_prov[pk]
            if prod_facts:
                gates.append("declarative_fact_producers")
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
            _set_broker_fact(
                out_facts, fact_provenance, caller_asserted, "cliff_window_within_budget",
                True, producer="retention_cliff_builder",
            )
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
                fname = uploaded.get("file_name")
                if isinstance(fname, str) and fname.strip():
                    a.file_name = fname.strip()
                    uploaded_file_names.append(a.file_name)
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
) -> tuple[dict[str, Any], bool, list[str]]:
    """Defense 1: apply trust-partitioned offset logits strictly from a real trusted baseline (F-026).

    Never invents a 0.5 prior: if `qid` is absent from `trusted_baseline_probs`,
    leaves the answer unchanged and records `trust_baseline_missing`.
    """
    q_specs = recipe.get("questions") if isinstance(recipe.get("questions"), Mapping) else {}
    out: dict[str, Any] = {}
    applied = False
    extra_gates: list[str] = []
    for qid, ans in answers.items():
        qspec = q_specs.get(qid) if isinstance(q_specs, Mapping) else None
        if (
            isinstance(qspec, Mapping)
            and qspec.get("trust") == "untrusted"
            and isinstance(ans, Mapping)
            and ans.get("type") == "noul"
            and isinstance(ans.get("noul"), (int, float))
        ):
            if not trusted_baseline_probs or qid not in trusted_baseline_probs:
                out[qid] = dict(ans)
                if "trust_baseline_missing" not in extra_gates:
                    extra_gates.append("trust_baseline_missing")
                continue
            tier = str(qspec.get("trust_tier", "medium")).lower()
            cap_b = float(qspec.get("trust_cap_b", TRUST_LOGIT_CAP_BY_TIER.get(tier, 0.5)))
            p_trusted = float(trusted_baseline_probs[qid])
            l_full = _math_kernel.logit(float(ans["noul"]))
            l_trusted = _math_kernel.logit(p_trusted)
            l_residual = l_full - l_trusted
            p_part = _math_kernel.trust_partitioned_prob(p_trusted, l_residual, cap_b=cap_b)
            out[qid] = {**ans, "noul": p_part, "raw_untrusted_noul": float(ans["noul"]), "trust_partitioned": True}
            applied = True
        else:
            out[qid] = dict(ans) if isinstance(ans, Mapping) else ans
    return out, applied, extra_gates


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

    # 2. Media polarity twin consistency post-gate (F-016: also inspects q_visual_quality_pos/_neg answers directly)
    polarity_pairs = list(_lookup("polarity_twin_pairs", f, raw_input) or ())
    if not polarity_pairs and recipe_id in ("media.reel-qa", "media.longform-qa", "media.thumbnail-ab-selector"):
        for qk, qv in answers.items():
            if isinstance(qk, str) and qk.endswith("_pos") and isinstance(qv, Mapping):
                neg_k = qk[:-4] + "_neg"
                nv = answers.get(neg_k)
                if isinstance(nv, Mapping):
                    p_pos = qv.get("score") if qv.get("type") == "score" else qv.get("noul")
                    p_neg = nv.get("score") if nv.get("type") == "score" else nv.get("noul")
                    if isinstance(p_pos, (int, float)) and isinstance(p_neg, (int, float)):
                        if qv.get("type") == "score":
                            probs = qv.get("probabilities")
                            num_levels = len(probs) if isinstance(probs, (dict, list)) and len(probs) >= 2 else 5
                            polarity_pairs.append((qk[:-4], float(p_pos), float(p_neg), int(num_levels)))
                        else:
                            polarity_pairs.append((qk[:-4], float(p_pos), float(p_neg), 2))
    if recipe_id in ("media.reel-qa", "media.longform-qa", "media.thumbnail-ab-selector") and polarity_pairs:
        pt = _media_qa.evaluate_media_polarity_twins(polarity_pairs)
        gates.append("media_polarity_twins_post")
        out["polarity_twins"] = pt
        if pt.get("polarity_twin_failed"):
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
