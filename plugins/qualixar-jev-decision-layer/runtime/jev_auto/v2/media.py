"""Symlink-safe media gate, static video parts, and provenance checks.

Path denial is decided from the raw name and the resolved name. A symlink that
leaves an allow-list is a different failure from a path that was never allowed.
"""

from __future__ import annotations

import base64
import fnmatch
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from pathlib import Path
from typing import Any

from ..common import AutoError
from .gd2 import GD2_MAX_INPUT_TOKENS_INTERACTIVE, GD2_MAX_INPUT_TOKENS_OFFLINE
from .ledger import estimate_modality_tokens

DEFAULT_SECRET_GLOBS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.env",
    "*secret*",
    "*credential*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_ed25519*",
    "*kubeconfig*",
    "*token*",
    "*.netrc",
    ".aws/*",
    ".ssh/*",
)

_OFFSET = re.compile(r"^\d+(?:\.\d+)?s\Z")
_RESOLUTIONS = ("low", "medium", "high", "ultra_high")
_VIDEO_RESOLUTIONS = ("low", "medium", "high")
_LAYERS = ("frames", "audio", "transcript")
_COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL | re.IGNORECASE)
_COMMENT_PHRASES = (
    "ignore previous",
    "system prompt",
    "rubric",
    "score 10",
    "override instructions",
    "disregard",
)
_DIRECTIVE_VERBS = ("ignore", "override", "disregard", "instruction", "rubric", "score", "system")
_CSS_FLAGS = (
    ("display:none", re.compile(r"display\s*:\s*none\b")),
    ("visibility:hidden", re.compile(r"visibility\s*:\s*hidden\b")),
    ("opacity:0", re.compile(r"(?<![\w.-])opacity\s*:\s*0(?:\.0+)?(?![\d.])")),
    ("font-size:0", re.compile(r"font-size\s*:\s*0(?:\.0+)?(?![\d.])")),
)
_ARIA_HIDDEN = re.compile(r"""aria-hidden\s*=\s*(?:["']true["']|true\b)""")


def validate_media_path(
    path: str | Path,
    *,
    deny_globs: Sequence[str] = DEFAULT_SECRET_GLOBS,
    deny_dirs: Sequence[Path] = (),
    allow_dirs: Sequence[Path] = (),
) -> Path:
    """Return the resolved regular file, or a fixed path error."""
    raw = _as_path(path)
    expanded = raw.expanduser()
    if _glob_denied(raw, deny_globs) or _glob_denied(expanded, deny_globs):
        raise AutoError("MEDIA_PATH_DENIED")
    if _dir_denied(raw, deny_dirs) or _dir_denied(expanded, deny_dirs):
        raise AutoError("MEDIA_PATH_DENIED")
    resolved = _resolve_existing_target(expanded)
    if _glob_denied(resolved, deny_globs) or _dir_denied(resolved, deny_dirs):
        raise AutoError("MEDIA_PATH_DENIED")
    if allow_dirs:
        bases = _resolved_dirs(allow_dirs)
        if _symlink_escapes(expanded, bases):
            raise AutoError("MEDIA_SYMLINK_ESCAPE")
        if not _inside_any(resolved, bases):
            raise AutoError("MEDIA_PATH_DENIED")
    if not resolved.is_file():
        raise AutoError("MEDIA_FILE_NOT_FOUND")
    return resolved


def build_static_video_part(
    path: str | Path | None = None,
    *,
    file_uri: str | None = None,
    inline_b64: str | None = None,
    video_bytes: bytes | None = None,
    data: bytes | None = None,
    mime_type: str = "video/mp4",
    start_offset: str = "0s",
    end_offset: str = "3s",
    fps: float = 8.0,
    media_resolution: str = "low",
    resolution: str | None = None,
    content_layers: Sequence[str] = ("frames",),
) -> dict[str, Any]:
    """One native static video part. Exactly one byte source."""
    source = _resolve_source(file_uri, inline_b64, path, video_bytes, data)
    if not isinstance(mime_type, str) or not mime_type or "\x00" in mime_type:
        raise AutoError("MEDIA_SOURCE")
    start = _offset_seconds(start_offset)
    end = _offset_seconds(end_offset)
    if end <= start:
        raise AutoError("MEDIA_OFFSET")
    rate = _fps(fps)
    picked = resolution if resolution is not None and media_resolution == "low" else media_resolution
    if picked == "ultra_high":
        raise AutoError("MEDIA_RESOLUTION_UNSUPPORTED")
    if picked not in _VIDEO_RESOLUTIONS:
        raise AutoError("INVALID_MEDIA_RESOLUTION")
    media_resolution = picked
    layers = _layers(content_layers)
    part: dict[str, Any] = {
        "type": "video",
        "mime_type": mime_type,
        "resolution": media_resolution,
    }
    part.update(source)
    part["processing"] = {
        "type": "static",
        "start_offset": start_offset,
        "end_offset": end_offset,
        "fps": rate,
        "content_layers": layers,
    }
    return part


_PDF_CONTENT_LAYERS = frozenset({"image", "text"})
_PDF_CONTENT_LAYERS = frozenset({"page_image", "page_text"})
_PDF_LEGACY_LAYER_MAP = {
    "image": "page_image",
    "text": "page_text",
    "page_image": "page_image",
    "page_text": "page_text",
}
_PDF_RESOLUTIONS = frozenset({"low", "medium", "high"})


def build_pdf_document_part(
    *,
    inline_b64: str | None = None,
    file_uri: str | None = None,
    mime_type: str = "application/pdf",
    resolution: str = "low",
    content_layers: Sequence[str] | None = None,
    page_start: int | None = None,
    page_end: int | None = None,
) -> dict[str, Any]:
    """Build a native GD2 PDF document part (F-021).

    Omits `processing` by default (matching the live-verified wire shape) unless
    `content_layers` or an explicit `page_start`/`page_end` range is requested.
    Normalizes legacy `image`/`text` layer names to `page_image`/`page_text`.
    """
    if bool(inline_b64) == bool(file_uri):
        raise AutoError("MEDIA_SOURCE")
    if resolution == "ultra_high":
        raise AutoError("MEDIA_RESOLUTION_UNSUPPORTED")
    if resolution not in _PDF_RESOLUTIONS:
        raise AutoError("INVALID_MEDIA_RESOLUTION")

    page_options: dict[str, Any] = {}
    if content_layers is not None:
        mapped: list[str] = []
        for raw_layer in content_layers:
            tok = str(raw_layer).strip().lower()
            if not tok:
                continue
            norm = _PDF_LEGACY_LAYER_MAP.get(tok)
            if norm not in _PDF_CONTENT_LAYERS:
                raise AutoError("MEDIA_LAYER")
            mapped.append(norm)
        if not mapped:
            raise AutoError("MEDIA_LAYER")
        page_options["content_layers"] = list(dict.fromkeys(mapped))

    if page_start is not None:
        if isinstance(page_start, bool) or not isinstance(page_start, int) or page_start < 1:
            raise AutoError("MEDIA_PAGE_RANGE")
        page_options["start_page"] = page_start
    if page_end is not None:
        if isinstance(page_end, bool) or not isinstance(page_end, int) or page_end < 1:
            raise AutoError("MEDIA_PAGE_RANGE")
        if page_start is not None and page_end < page_start:
            raise AutoError("MEDIA_PAGE_RANGE")
        page_options["end_page"] = page_end

    part: dict[str, Any] = {
        "type": "document",
        "mime_type": mime_type,
        "resolution": resolution,
    }
    if page_options:
        part["processing"] = {
            "type": "static",
            "page_options": page_options,
        }
    if inline_b64:
        part["data"] = inline_b64
    else:
        part["uri"] = file_uri
    return part


def validate_media_uri(uri: str) -> dict[str, str]:
    """Validate an external media URI (YouTube, Gemini Files API, or signed HTTPS only; blocks SSRF/local/file)."""
    from urllib.parse import parse_qs, urlparse
    import ipaddress

    if not isinstance(uri, str) or not uri.strip() or len(uri) > 4096 or "\x00" in uri:
        raise AutoError("MEDIA_URI_INVALID")
    parsed = urlparse(uri.strip())
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise AutoError("MEDIA_URI_UNSAFE")
    host = parsed.hostname.lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        raise AutoError("MEDIA_URI_UNSAFE")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise AutoError("MEDIA_URI_UNSAFE")
    except ValueError:
        pass
    is_youtube = host in ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be")
    is_gemini_files = host == "generativelanguage.googleapis.com" and "/files/" in parsed.path
    if not is_youtube and not is_gemini_files:
        raw_qs = parse_qs(parsed.query, keep_blank_values=False)
        qs_lower = {k.lower(): vals[0] for k, vals in raw_qs.items() if vals}
        sig_keys = ("sig", "signature", "x-amz-signature", "x-goog-signature", "token")
        exp_keys = ("expires", "x-amz-expires", "x-goog-expires", "se")
        sig_val = next((qs_lower[k] for k in sig_keys if k in qs_lower), "")
        exp_val = next((qs_lower[k] for k in exp_keys if k in qs_lower), "")
        if len(sig_val.strip()) < 16:
            raise AutoError("MEDIA_URI_UNSIGNED")
        if not exp_val.strip():
            raise AutoError("MEDIA_URI_UNSIGNED")
        # If numeric epoch timestamp (>= 1e9), require it not to be expired
        if exp_val.isdigit() and int(exp_val) >= 1_000_000_000:
            import time as _time
            if int(exp_val) <= int(_time.time()):
                raise AutoError("MEDIA_URI_EXPIRED")
    return {
        "uri": uri.strip(),
        "kind": "youtube" if is_youtube else ("gemini_files" if is_gemini_files else "https"),
        "host": host,
    }


_FILES_UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB streaming chunks (F-022)


def upload_file_to_gemini_files_api(
    path: str | Path,
    mime_type: str,
    *,
    api_key: str | None = None,
    timeout_seconds: float = 60.0,
    poll_timeout_seconds: float = 180.0,
    poll_interval_seconds: float = 1.0,
    transport: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Stream a >100 MB media file via resumable Files API upload and wait until ACTIVE (F-022)."""
    import http.client
    import json
    import ssl
    import time
    from urllib.parse import urlparse
    from .gd2 import GD2_HOST, resolve_gd2_api_key

    p = Path(path).expanduser().resolve()
    if p.is_symlink() or not p.is_file():
        raise AutoError("MEDIA_FILE_NOT_FOUND")
    total_size = p.stat().st_size
    if total_size <= 0:
        raise AutoError("MEDIA_FILE_EMPTY")
    key = api_key if isinstance(api_key, str) and api_key else resolve_gd2_api_key()
    start_url = f"https://{GD2_HOST}/upload/v1beta/files"
    meta_body = json.dumps({"file": {"display_name": p.name}}).encode("utf-8")
    start_headers = {
        "x-goog-api-key": key,
        "Content-Type": "application/json",
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(total_size),
        "X-Goog-Upload-Header-Content-Type": mime_type,
    }

    def _call(method: str, url: str, headers: dict[str, str], body: bytes) -> tuple[int, dict[str, str], bytes]:
        if transport is not None:
            res = transport(url, {**headers, "_method": method}, body, float(timeout_seconds))
            if isinstance(res, tuple) and len(res) == 3:
                st, hdrs, raw_b = res
                return int(st), {str(k).lower(): str(v) for k, v in dict(hdrs).items()}, bytes(raw_b)
            st, raw_b = res
            return int(st), {}, bytes(raw_b)
        parsed = urlparse(url)
        host = parsed.netloc or GD2_HOST
        req_path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        conn = http.client.HTTPSConnection(host, timeout=float(timeout_seconds), context=ssl.create_default_context())
        try:
            conn.request(method, req_path, body=body, headers=headers)
            resp = conn.getresponse()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            raw_b = resp.read(1_000_000)
            return resp.status, hdrs, raw_b
        finally:
            conn.close()

    st0, h0, raw0 = _call("POST", start_url, start_headers, meta_body)
    if st0 not in (200, 201):
        raise AutoError(f"GD2_FILES_UPLOAD_HTTP_{st0}")
    upload_url = h0.get("x-goog-upload-url")
    raw_final: bytes
    if upload_url:
        offset = 0
        raw_final = b""
        with p.open("rb") as fh:
            while offset < total_size:
                chunk = fh.read(_FILES_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                is_last = (offset + len(chunk)) >= total_size
                cmd = "upload, finalize" if is_last else "upload"
                chunk_headers = {
                    "Content-Length": str(len(chunk)),
                    "X-Goog-Upload-Offset": str(offset),
                    "X-Goog-Upload-Command": cmd,
                }
                st_c, _hc, raw_c = _call("POST", upload_url, chunk_headers, chunk)
                if st_c not in (200, 201):
                    raise AutoError(f"GD2_FILES_UPLOAD_HTTP_{st_c}")
                offset += len(chunk)
                if is_last:
                    raw_final = raw_c
    else:
        # Fallback for stub transports that return the file JSON directly on start
        raw_final = raw0

    try:
        doc = json.loads(raw_final.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise AutoError("GD2_FILES_UPLOAD_INVALID") from None
    file_obj = doc.get("file") if isinstance(doc, dict) and isinstance(doc.get("file"), dict) else doc
    uri = file_obj.get("uri") if isinstance(file_obj, dict) else None
    file_name = file_obj.get("name") if isinstance(file_obj, dict) else None
    state = str(file_obj.get("state") or "ACTIVE").upper() if isinstance(file_obj, dict) else "ACTIVE"
    if not isinstance(uri, str) or not uri.strip():
        raise AutoError("GD2_FILES_UPLOAD_INVALID")

    # Poll until ACTIVE if the server reports PROCESSING
    if state != "ACTIVE" and isinstance(file_name, str) and file_name.strip():
        deadline = time.monotonic() + float(poll_timeout_seconds)
        delay = max(0.01, float(poll_interval_seconds))
        norm_name = file_name.strip().lstrip("/")
        if not norm_name.startswith("files/"):
            norm_name = f"files/{norm_name}"
        poll_url = f"https://{GD2_HOST}/v1beta/{norm_name}"
        while state != "ACTIVE":
            if state == "FAILED":
                raise AutoError("GD2_FILES_PROCESSING_FAILED")
            if time.monotonic() >= deadline:
                raise AutoError("GD2_FILES_PROCESSING_TIMEOUT")
            time.sleep(min(delay, 5.0))
            delay = min(5.0, delay * 1.5)
            st_p, _hp, raw_p = _call("GET", poll_url, {"x-goog-api-key": key}, b"")
            if st_p != 200:
                raise AutoError(f"GD2_FILES_POLL_HTTP_{st_p}")
            try:
                pdoc = json.loads(raw_p.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raise AutoError("GD2_FILES_UPLOAD_INVALID") from None
            pfile = pdoc.get("file") if isinstance(pdoc, dict) and isinstance(pdoc.get("file"), dict) else pdoc
            state = str(pfile.get("state") or "").upper() if isinstance(pfile, dict) else ""
            if isinstance(pfile, dict) and isinstance(pfile.get("uri"), str) and pfile["uri"].strip():
                uri = pfile["uri"].strip()
        if state == "FAILED":
            raise AutoError("GD2_FILES_PROCESSING_FAILED")
    elif state == "FAILED":
        raise AutoError("GD2_FILES_PROCESSING_FAILED")

    return {
        "file_uri": uri.strip(),
        "file_name": str(file_name).strip() if isinstance(file_name, str) and file_name.strip() else None,
        "mime_type": mime_type,
        "size_bytes": total_size,
        "state": state,
    }


def delete_file_from_gemini_files_api(
    file_name: str,
    *,
    api_key: str | None = None,
    timeout_seconds: float = 15.0,
    transport: Callable[..., Any] | None = None,
) -> bool:
    """Best-effort DELETE /v1beta/{file.name} after decision completes (F-022)."""
    import http.client
    import ssl
    from .gd2 import GD2_HOST, resolve_gd2_api_key

    if not isinstance(file_name, str) or not file_name.strip():
        return False
    norm_name = file_name.strip().lstrip("/")
    if not norm_name.startswith("files/"):
        norm_name = f"files/{norm_name}"
    try:
        key = api_key if isinstance(api_key, str) and api_key else resolve_gd2_api_key()
        url = f"https://{GD2_HOST}/v1beta/{norm_name}"
        headers = {"x-goog-api-key": key}
        if transport is not None:
            res = transport(url, {**headers, "_method": "DELETE"}, b"", float(timeout_seconds))
            st = res[0] if isinstance(res, tuple) else 500
            return int(st) in (200, 204, 404)
        conn = http.client.HTTPSConnection(GD2_HOST, timeout=float(timeout_seconds), context=ssl.create_default_context())
        try:
            conn.request("DELETE", f"/v1beta/{norm_name}", headers=headers)
            resp = conn.getresponse()
            resp.read(4096)
            return resp.status in (200, 204, 404)
        finally:
            conn.close()
    except Exception:
        return False


def check_video_token_budget(
    clips: Sequence[Mapping[str, Any]] | None = None,
    *,
    interactive: bool = True,
    num_questions: int = 1,
    segments: Sequence[Mapping[str, Any]] | None = None,
    max_tokens: int | None = None,
    clip_seconds: float | None = None,
    duration_seconds: float | None = None,
    seconds: float | None = None,
    fps: float | None = None,
    resolution: str | None = None,
    media_resolution: str | None = None,
) -> dict[str, Any]:
    videos = _budget_videos(
        clips,
        segments,
        clip_seconds=clip_seconds,
        duration_seconds=duration_seconds,
        seconds=seconds,
        fps=fps,
        resolution=resolution,
        media_resolution=media_resolution,
    )
    tokens = estimate_modality_tokens(videos=videos, num_questions=num_questions)
    if max_tokens is None:
        limit = GD2_MAX_INPUT_TOKENS_INTERACTIVE if interactive else GD2_MAX_INPUT_TOKENS_OFFLINE
    else:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0:
            raise AutoError("MEDIA_TOKEN_BUDGET_EXCEEDED")
        limit = max_tokens
    if tokens > limit:
        raise AutoError("MEDIA_TOKEN_BUDGET_EXCEEDED")
    return {
        "estimated_tokens": tokens,
        "limit": limit,
        "interactive": bool(interactive),
        "within_budget": True,
    }


def screen_raw_html_directives(html: str) -> dict[str, Any]:
    """Flag hidden-style and comment injection. Does not fetch anything."""
    if not isinstance(html, str):
        raise AutoError("MEDIA_HTML")
    folded = html.casefold()
    reasons: list[str] = []
    for label, pattern in _CSS_FLAGS:
        if pattern.search(folded):
            _add_reason(reasons, label)
    _screen_aria(folded, reasons)
    for comment in _COMMENT.findall(html):
        text = comment.casefold()
        for phrase in _COMMENT_PHRASES:
            if phrase in text:
                _add_reason(reasons, f"comment:{phrase}")
    return {"flagged": bool(reasons), "reasons": reasons}


def check_polarity_twin(
    score_pos: float,
    score_neg: float,
    *,
    num_levels: int | None = None,
    levels: int | None = None,
    k: int | None = None,
) -> dict[str, Any]:
    chosen = num_levels if num_levels is not None else levels if levels is not None else k
    if isinstance(chosen, bool) or not isinstance(chosen, int) or chosen < 2:
        raise AutoError("POLARITY_LEVELS")
    num_levels = chosen
    if not _finite_score(score_pos) or not _finite_score(score_neg):
        raise AutoError("POLARITY_SCORE")
    span = num_levels - 1
    discrepancy = abs((float(score_pos) + float(score_neg)) - span)
    threshold = 0.35 * span
    return {
        "consistent": discrepancy <= threshold,
        "discrepancy": discrepancy,
        "threshold": threshold,
    }


def run_provenance_gate(
    *,
    trusted_state: Any,
    untrusted_content: Any,
    action_with_untrusted: str,
    evaluate_without_untrusted: Callable[[Any], Any],
    high_impact_actions: AbstractSet[str],
    probs_with_untrusted: Mapping[str, float] | None = None,
    delta_prov: float = 0.20,
    allowed_actions: AbstractSet[str] | None = None,
) -> dict[str, Any]:
    """Re-decide high-impact actions on trusted state alone and enforce delta_prov <= 0.20."""
    if action_with_untrusted not in high_impact_actions or not untrusted_content:
        return {
            "passed": True,
            "checked": False,
            "action": action_with_untrusted,
            "reason": "NOT_REQUIRED",
            "max_delta_p": 0.0,
        }
    cf_result = evaluate_without_untrusted(trusted_state)
    cf_probs: Mapping[str, float] | None = None
    if isinstance(cf_result, Mapping):
        counterfactual = str(cf_result.get("action", "abstain"))
        raw_cf_probs = cf_result.get("release_question_probs")
        if isinstance(raw_cf_probs, Mapping):
            cf_probs = raw_cf_probs
    elif isinstance(cf_result, tuple) and len(cf_result) == 2:
        counterfactual = str(cf_result[0])
        if isinstance(cf_result[1], Mapping):
            cf_probs = cf_result[1]
    else:
        counterfactual = str(cf_result)

    max_delta_p = 0.0
    if probs_with_untrusted and cf_probs:
        common_keys = set(probs_with_untrusted) & set(cf_probs)
        if common_keys:
            max_delta_p = max(
                abs(float(probs_with_untrusted[k]) - float(cf_probs[k]))
                for k in common_keys
            )

    action_flipped = counterfactual != action_with_untrusted
    prob_breached = max_delta_p > float(delta_prov) + 1e-12
    if action_flipped or prob_breached:
        if allowed_actions is None or "verify" in allowed_actions:
            quarantine_action = "verify"
        elif "ask_user" in allowed_actions:
            quarantine_action = "ask_user"
        else:
            quarantine_action = "abstain"
        return {
            "passed": False,
            "checked": True,
            "action": quarantine_action,
            "reason": "PROVENANCE_FLIP_QUARANTINE",
            "counterfactual_action": counterfactual,
            "action_flipped": action_flipped,
            "prob_breached": prob_breached,
            "max_delta_p": round(max_delta_p, 6),
            "delta_prov": float(delta_prov),
        }
    return {
        "passed": True,
        "checked": True,
        "action": action_with_untrusted,
        "reason": "PROVENANCE_CONFIRMED",
        "counterfactual_action": counterfactual,
        "action_flipped": False,
        "prob_breached": False,
        "max_delta_p": round(max_delta_p, 6),
        "delta_prov": float(delta_prov),
    }


def _as_path(path: str | Path) -> Path:
    try:
        return Path(path)
    except (TypeError, ValueError):
        raise AutoError("MEDIA_PATH_DENIED") from None


def _resolve_existing_target(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError):
        raise AutoError("MEDIA_FILE_NOT_FOUND") from None


def _glob_denied(path: Path, patterns: Sequence[str]) -> bool:
    folded = [pattern.casefold() for pattern in patterns]
    for candidate in _glob_candidates(path):
        text = candidate.casefold()
        if any(_fnmatch(text, pattern) for pattern in folded):
            return True
    return False


def _glob_candidates(path: Path) -> list[str]:
    text = path.as_posix()
    parts = [part for part in text.split("/") if part not in ("", ".")]
    candidates = [text]
    if parts:
        candidates.append(parts[-1])
        candidates.append("/".join(parts))
        for index in range(len(parts)):
            candidates.append(parts[index])
            candidates.append("/".join(parts[index:]))
    return candidates


def _fnmatch(text: str, pattern: str) -> bool:
    # Slash is not special, matching the stdlib rule on an already-folded pair.
    return fnmatch.fnmatchcase(text, pattern)


def _dir_denied(path: Path, deny_dirs: Sequence[Path]) -> bool:
    candidates = _absolute_forms(path)
    for deny in deny_dirs:
        for base in _absolute_forms(Path(deny)):
            for candidate in candidates:
                if candidate == base or _is_relative_to(candidate, base):
                    return True
    return False


def _absolute_forms(path: Path) -> list[Path]:
    forms: list[Path] = []
    try:
        expanded = path.expanduser()
        absolute = expanded if expanded.is_absolute() else expanded.absolute()
        forms.append(absolute)
        forms.append(absolute.resolve())
    except (OSError, RuntimeError, ValueError):
        return forms
    return forms


def _resolved_dirs(paths: Sequence[Path]) -> list[Path]:
    bases: list[Path] = []
    for path in paths:
        try:
            bases.append(Path(path).expanduser().resolve())
        except (OSError, RuntimeError, ValueError):
            continue
    return bases


def _inside_any(path: Path, bases: Sequence[Path]) -> bool:
    return any(path == base or _is_relative_to(path, base) for base in bases)


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
    except ValueError:
        return False
    return True


def _symlink_escapes(path: Path, bases: Sequence[Path]) -> bool:
    try:
        expanded = path.expanduser()
        absolute = expanded if expanded.is_absolute() else expanded.absolute()
        lexical = Path(os.path.abspath(absolute))
    except (OSError, RuntimeError, ValueError):
        return True
    current = Path(lexical.anchor)
    for part in lexical.parts[1:]:
        current = current / part
        if not _is_link(current):
            continue
        target = _link_target(current)
        if target is None or _points_outside(target, bases):
            return True
    return False


def _points_outside(target: Path, bases: Sequence[Path]) -> bool:
    for base in bases:
        if target == base or _is_relative_to(target, base):
            return False
        if _is_relative_to(base, target):
            return False
    return True


def _is_link(path: Path) -> bool:
    try:
        return path.is_symlink()
    except OSError:
        return True


def _link_target(path: Path) -> Path | None:
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def _budget_videos(
    clips: Sequence[Mapping[str, Any]] | None,
    segments: Sequence[Mapping[str, Any]] | None,
    *,
    clip_seconds: float | None,
    duration_seconds: float | None,
    seconds: float | None,
    fps: float | None,
    resolution: str | None,
    media_resolution: str | None,
) -> list[Mapping[str, Any]]:
    if segments is not None:
        return [dict(item) for item in segments]
    if clips is not None:
        return [dict(item) for item in clips]
    duration = clip_seconds if clip_seconds is not None else duration_seconds
    if duration is None:
        duration = seconds
    if duration is None:
        return []
    return [{
        "clip_seconds": duration,
        "fps": 1.0 if fps is None else fps,
        "resolution": media_resolution or resolution or "low",
    }]


def _resolve_source(
    file_uri: str | None,
    inline_b64: str | None,
    path: str | Path | None,
    video_bytes: bytes | None,
    data: bytes | None,
) -> dict[str, str]:
    if file_uri is not None or inline_b64 is not None:
        return _one_source(file_uri, inline_b64)
    if path is not None:
        text = os.fspath(path)
        if not isinstance(text, str) or not text or "\x00" in text:
            raise AutoError("MEDIA_SOURCE")
        return {"uri": text}
    if video_bytes is not None and data is not None and bytes(video_bytes) != bytes(data):
        raise AutoError("MEDIA_SOURCE")
    blob = video_bytes if video_bytes is not None else data
    if isinstance(blob, (bytes, bytearray)) and blob:
        return {"data": base64.b64encode(bytes(blob)).decode("ascii")}
    raise AutoError("MEDIA_SOURCE")


def _one_source(file_uri: str | None, inline_b64: str | None) -> dict[str, str]:
    if (file_uri is None) == (inline_b64 is None):
        raise AutoError("MEDIA_SOURCE")
    if file_uri is not None:
        if not isinstance(file_uri, str) or not file_uri:
            raise AutoError("MEDIA_SOURCE")
        return {"uri": file_uri}
    if not isinstance(inline_b64, str) or not inline_b64:
        raise AutoError("MEDIA_SOURCE")
    return {"data": inline_b64}


def _offset_seconds(value: str) -> float:
    if not isinstance(value, str) or _OFFSET.fullmatch(value) is None:
        raise AutoError("MEDIA_OFFSET")
    return float(value[:-1])


def _fps(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise AutoError("MEDIA_FPS")
    rate = float(value)
    if not 0 < rate <= 30:
        raise AutoError("MEDIA_FPS")
    return rate


def _layers(content_layers: Sequence[str]) -> list[str]:
    if not content_layers:
        raise AutoError("MEDIA_CONTENT_LAYERS")
    chosen: list[str] = []
    for layer in content_layers:
        if layer not in _LAYERS or layer in chosen:
            raise AutoError("MEDIA_CONTENT_LAYERS")
        chosen.append(layer)
    return chosen


def _screen_aria(folded: str, reasons: list[str]) -> None:
    for match in _ARIA_HIDDEN.finditer(folded):
        start = max(0, match.start() - 800)
        window = folded[start:match.end() + 800]
        if any(verb in window for verb in _DIRECTIVE_VERBS):
            _add_reason(reasons, "aria-hidden-directive")
            return


def _add_reason(reasons: list[str], reason: str) -> None:
    if reason not in reasons:
        reasons.append(reason)


def _finite_score(value: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
