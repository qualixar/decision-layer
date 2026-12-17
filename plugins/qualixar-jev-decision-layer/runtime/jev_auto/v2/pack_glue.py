"""Glue between a decision recipe and the media parts the model call needs.

`prepare_recipe_inputs` turns caller-supplied local files into native model parts
(inline base64, real MIME type, size caps) and the exact metadata the spend ledger
needs to reserve tokens for them. A recipe that cannot run without media and got
none is reported as `media_required_missing`; the caller must then abstain without
calling the model.

Pure standard library.
"""

from __future__ import annotations

import base64
import math
import re
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..common import AutoError
from . import media as _media
from .media import build_static_video_part, check_video_token_budget, validate_media_path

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
_FFPROBE_TIMEOUT_S = 10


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
    __slots__ = ("path", "mime", "kind", "size", "_b64")

    def __init__(self, path: Path, mime: str, size: int) -> None:
        self.path = path
        self.mime = mime
        self.kind = _kind(mime)
        self.size = size
        self._b64: str | None = None

    @property
    def b64(self) -> str:
        if self._b64 is None:
            self._b64 = base64.b64encode(self.path.read_bytes()).decode("ascii")
        return self._b64


def _load_assets(files: Sequence[str | Path], policy: Mapping[str, Any]) -> list[_Asset]:
    deny_globs = policy.get("deny_globs") or _media.DEFAULT_SECRET_GLOBS
    deny_dirs = [Path(p) for p in policy.get("deny_paths", ())]
    allow_dirs = [Path(p) for p in policy.get("allow_paths", ())]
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
        cap = MAX_INLINE_PDF_BYTES if mime == "application/pdf" else MAX_INLINE_MEDIA_BYTES
        if size > cap:
            raise AutoError("MEDIA_TOO_LARGE")
        if size <= 0:
            raise AutoError("MEDIA_FILE_EMPTY")
        assets.append(_Asset(resolved, mime, size))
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


def _static_parts(
    kind_label: str,
    asset: _Asset,
    duration: float,
    policy: Mapping[str, Any],
    metadata: dict[str, Any],
    gates: list[str],
) -> list[dict[str, Any]]:
    """Reel or long-form QA parts via the budget-checked builders."""
    from . import media_qa

    deny_dirs = [Path(p) for p in policy.get("deny_paths", ())]
    allow_dirs = [Path(p) for p in policy.get("allow_paths", ())]
    build = media_qa.build_reel_qa_parts if kind_label == "reel" else media_qa.build_longform_qa_parts
    built = build(
        path=asset.path,
        duration_seconds=duration,
        mime_type=asset.mime,
        deny_dirs=deny_dirs,
        allow_dirs=allow_dirs,
    )
    gates.append(f"{kind_label}_qa_token_budget")
    metadata["videos"].extend(_video_metadata(built["stream_plan"]))
    metadata["audio_seconds"].append(duration)
    return [_inline(dict(p), asset.b64) for p in built["parts"]]


def _image_part(asset: _Asset, resolution: str) -> dict[str, Any]:
    return {"type": "image", "mime_type": asset.mime, "resolution": resolution, "data": asset.b64}


def _generic_part(asset: _Asset, duration: float | None, metadata: dict[str, Any], gates: list[str]) -> dict[str, Any]:
    """One part for a file no recipe-specific builder claims. Metadata always matches the part."""
    if asset.kind == "video":
        assert duration is not None
        check_video_token_budget(
            segments=[{"clip_seconds": duration, "fps": 1.0, "resolution": "low"}],
            interactive=False,
        )
        gates.append("generic_video_token_budget")
    _add_generic_metadata(asset, duration, metadata)
    builder = getattr(_media, "build_media_part", None)
    if callable(builder):
        try:
            return dict(builder(inline_b64=asset.b64, mime_type=asset.mime))
        except TypeError:
            pass
    if asset.kind == "video":
        assert duration is not None
        return build_static_video_part(
            inline_b64=asset.b64,
            mime_type=asset.mime,
            start_offset="0s",
            end_offset=f"{max(1, math.ceil(duration))}s",
            fps=1.0,
            media_resolution="low",
            content_layers=("frames", "audio"),
        )
    if asset.kind == "image":
        return _image_part(asset, "medium")
    if asset.kind == "audio":
        return {"type": "audio", "mime_type": asset.mime, "data": asset.b64}
    return {"type": "document", "mime_type": asset.mime, "data": asset.b64, "resolution": "medium"}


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
            "resolution": "medium",
        })


def prepare_recipe_inputs(
    recipe: Mapping[str, Any],
    raw_input: Any,
    files: Sequence[str | Path] = (),
    facts: Mapping[str, Any] | None = None,
    policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the run state, model media parts and ledger metadata for one recipe call."""
    recipe_id = recipe.get("id") if isinstance(recipe, Mapping) else None
    policy = policy or {}
    out_facts: dict[str, Any] = dict(facts or {})
    metadata: dict[str, Any] = {"images": [], "videos": [], "audio_seconds": [], "pdfs": []}
    gates: list[str] = []
    result: dict[str, Any] = {
        "state": raw_input,
        "media_parts": [],
        "media_metadata": metadata,
        "facts": out_facts,
        "gates_run": gates,
        "media_required_missing": False,
    }

    requires_media = _recipe_requires_media(recipe)
    if not files:
        if requires_media:
            result["media_required_missing"] = True
        return result

    assets = _load_assets(files, policy)
    gates.extend(["media_path", "mime_type", "inline_size_cap"])
    out_facts.setdefault("validated_file_count", len(assets))

    videos = [a for a in assets if a.kind == "video"]
    images = [a for a in assets if a.kind == "image"]
    parts: list[dict[str, Any]] = []

    if recipe_id == "media.reel-qa" or recipe_id == "media.longform-qa":
        if not videos:
            result["media_required_missing"] = True
            return result
        label = "reel" if recipe_id == "media.reel-qa" else "longform"
        video = videos[0]
        parts.extend(
            _static_parts(label, video, _duration_for(video, out_facts, raw_input), policy, metadata, gates)
        )
    elif recipe_id == "media.thumbnail-ab-selector":
        if not images:
            result["media_required_missing"] = True
            return result
        for image in images:
            parts.append(_image_part(image, "high"))
            metadata["images"].append("high")
        gates.append("thumbnail_image_parts")
    elif recipe_id == "analytics.retention-cliff-diagnoser" and videos and _cliff_window(out_facts, raw_input):
        from .analytics import build_retention_cliff_part

        video = videos[0]
        start, end = _cliff_window(out_facts, raw_input)  # type: ignore[misc]
        duration = _duration_for(video, out_facts, raw_input)
        built = build_retention_cliff_part(
            path=video.path,
            cliff_start_s=start,
            cliff_end_s=end,
            duration_seconds=duration,
            mime_type=video.mime,
        )
        window = built["window"]
        parts.extend(_inline(dict(p), video.b64) for p in built["parts"])
        metadata["videos"].append({"clip_seconds": window["seconds"], "fps": 2.0, "resolution": "high"})
        metadata["audio_seconds"].append(window["seconds"])
        gates.append("retention_cliff_token_budget")
    else:
        for asset in assets:
            duration = (
                _duration_for(asset, out_facts, raw_input) if asset.kind in ("video", "audio") else None
            )
            parts.append(_generic_part(asset, duration, metadata, gates))

    result["media_parts"] = parts
    return result


def _cliff_window(facts: Mapping[str, Any], raw_input: Any) -> tuple[float, float] | None:
    start = _lookup("cliff_start_s", facts, raw_input)
    end = _lookup("cliff_end_s", facts, raw_input)
    if isinstance(start, bool) or isinstance(end, bool):
        return None
    if isinstance(start, (int, float)) and isinstance(end, (int, float)) and math.isfinite(start) and math.isfinite(end):
        return float(start), float(end)
    return None
