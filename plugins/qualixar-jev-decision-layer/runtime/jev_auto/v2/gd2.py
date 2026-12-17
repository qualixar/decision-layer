"""Gemini Decision 2 stdlib HTTPS adapter. One attempt, no silent retry.

The public decision endpoint is fixed. The caller-supplied transport is only
for tests; production posts once over HTTPS and never repeats a call that may
already have been billed or that returned a malformed answer.
"""

from __future__ import annotations

import http.client
import os
import re
import socket
import ssl
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..common import AutoError, canonical, decode, number, require_clean
from .math_kernel import ordinal_dispersion_metrics
from .schema import HARD_MAX_TOKENS_INTERACTIVE, HARD_MAX_TOKENS_OFFLINE

GD2_HOST = "generativelanguage.googleapis.com"
GD2_PATH = "/v1beta/decisions"
GD2_MODEL = "gemini-decision-2"
GD2_MAX_INPUT_TOKENS_INTERACTIVE = HARD_MAX_TOKENS_INTERACTIVE
GD2_MAX_INPUT_TOKENS_OFFLINE = HARD_MAX_TOKENS_OFFLINE

_SAFETY_ERROR_TOKENS = frozenset({
    "SAFETY",
    "PROHIBITED_CONTENT",
    "RECITATION",
    "BLOCKLIST",
    "SPII",
    "IMAGE_SAFETY",
    "BLOCKED",
    "CONTENT_FILTER",
    "HARM_CATEGORY",
})
_CODE_CLEAN_RE = re.compile(r"[^A-Z0-9_]+")


def _gd2_error(code: str, *, http_sent: bool) -> AutoError:
    err = AutoError(code)
    err.http_sent = http_sent  # type: ignore[attr-defined]
    return err


def _classify_http_error(status: int, raw_body: bytes) -> str:
    """Classify HTTP error without echoing provider body text."""
    if status != 400:
        return f"GD2_HTTP_{status}"
    try:
        doc = decode(raw_body, _RESPONSE_READ_LIMIT)
    except AutoError:
        return "GD2_INVALID_REQUEST"
    if not isinstance(doc, Mapping):
        return "GD2_INVALID_REQUEST"
    err_obj = doc.get("error") if isinstance(doc.get("error"), Mapping) else doc
    candidates: list[str] = []
    for field in ("code", "status", "reason"):
        val = err_obj.get(field)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip().upper())
    details = err_obj.get("details")
    if isinstance(details, list):
        for item in details:
            if isinstance(item, Mapping):
                for field in ("reason", "code", "blockReason"):
                    val = item.get(field)
                    if isinstance(val, str) and val.strip():
                        candidates.append(val.strip().upper())
    for raw_tok in candidates:
        tok = _CODE_CLEAN_RE.sub("_", raw_tok).strip("_")
        if not tok:
            continue
        if any(s in tok for s in _SAFETY_ERROR_TOKENS):
            return f"GD2_BLOCKED_{tok}"
    return "GD2_INVALID_REQUEST"

_KEY_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
_KEY_LINE = re.compile(
    r"^\s*(?:export\s+)?(GEMINI_API_KEY|GOOGLE_API_KEY)\s*=\s*(.*?)\s*$"
)
_SECRETS_READ_LIMIT = 1_048_576
_RESPONSE_READ_LIMIT = 1_000_000
_SWEEP_RESPONSE_READ_LIMIT = 8_000_000
_GD2_QUESTION_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}\Z")


def _read_gd2_from_credential_store(credential_store: Any | None = None) -> tuple[str, str] | None:
    """Attempt non-interactive Keychain / OS credential store lookup for gemini-decision-2."""
    store = credential_store
    if store is None:
        if os.environ.get("DECISION_LAYER_DISABLE_KEYCHAIN") == "1":
            return None
        try:
            from src.adl.api.credential_store import credential_store_for_platform
            store = credential_store_for_platform(interactive=False)
        except Exception:
            return None
    try:
        available = getattr(store, "available", None)
        if callable(available) and not available():
            return None
        value = store.get(GD2_MODEL)
    except Exception:
        return None
    if isinstance(value, str) and value.strip():
        source_label = "keychain" if getattr(store, "_SERVICES", None) is not None else "os_store"
        return value.strip(), source_label
    return None


def resolve_gd2_api_key_with_source(
    env: Mapping[str, str] | None = None,
    secrets_file: Path | None = None,
    *,
    credential_store: Any | None = None,
    use_keychain: bool = True,
) -> tuple[str, str]:
    """Return `(key, source)` using order: OS Keychain -> env -> optional secrets_file."""
    if credential_store is not None or (use_keychain and env is None):
        found_kc = _read_gd2_from_credential_store(credential_store)
        if found_kc is not None:
            return found_kc
    source = os.environ if env is None else env
    found = _key_from_mapping(source)
    if found:
        return found, "env"
    if secrets_file is not None:
        found = _key_from_secrets_file(Path(secrets_file))
        if found:
            return found, "secrets_file"
    raise _gd2_error("GD2_API_KEY_MISSING", http_sent=False)


def inspect_gd2_key_source(
    *,
    env: Mapping[str, str] | None = None,
    credential_store: Any | None = None,
    use_keychain: bool = True,
) -> str:
    """Return 'keychain', 'os_store', 'env', or 'missing' without returning the secret."""
    try:
        _, source = resolve_gd2_api_key_with_source(
            env=env,
            credential_store=credential_store,
            use_keychain=use_keychain,
        )
        return source
    except AutoError:
        return "missing"


def resolve_gd2_api_key(
    env: Mapping[str, str] | None = None,
    secrets_file: Path | None = None,
    *,
    credential_store: Any | None = None,
    use_keychain: bool = True,
) -> str:
    """Return the first configured key (Keychain -> env -> secrets_file). Never include the key in an error."""
    key, _ = resolve_gd2_api_key_with_source(
        env=env,
        secrets_file=secrets_file,
        credential_store=credential_store,
        use_keychain=use_keychain,
    )
    return key


def validate_gd2_response(raw: Any, questions: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one decision payload. A missing model field is allowed."""
    if not isinstance(raw, dict):
        raise AutoError("GD2_RESPONSE_SHAPE")
    model_served = raw.get("model") if isinstance(raw.get("model"), str) else None
    answers = raw.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise AutoError("ANSWER_IDS")
    validated: dict[str, Any] = {}
    for key, question in questions.items():
        validated[key] = _validate_answer(answers[key], question)
    return {
        "model_requested": GD2_MODEL,
        "model_served": model_served,
        "answers": validated,
        "usage": _usage(raw.get("usage")),
    }


_BINARY_MEDIA_TYPES = frozenset({"image", "video", "audio", "document"})
_BINARY_MIME_PREFIXES = ("image/", "video/", "audio/", "application/pdf")


def _screen_gd2_payload(payload: Mapping[str, Any], key: str, *, allow_context: bool) -> None:
    """Screen text, questions, and media metadata for secrets without false-blocking binary base64.

    Compressed image/video/audio/PDF base64 payloads contain pseudo-random ASCII bytes that
    match short token regexes by chance. Binary media files are already screened at the file
    gate (`media_file_gate`); here we screen all text blocks, questions, and media metadata
    via `require_clean`, and verify the active API key (raw or base64) is absent from `data`.
    """
    import base64

    key_b64 = base64.b64encode(key.encode("utf-8")).decode("ascii") if key else ""
    screened_blocks: list[Any] = []
    for block in payload.get("input", ()):
        if (
            isinstance(block, Mapping)
            and block.get("type") in _BINARY_MEDIA_TYPES
            and isinstance(block.get("mime_type"), str)
            and block["mime_type"].startswith(_BINARY_MIME_PREFIXES)
            and isinstance(block.get("data"), str)
        ):
            raw_b64 = block["data"]
            if (key and key in raw_b64) or (key_b64 and key_b64 in raw_b64):
                raise AutoError("SENSITIVE_PAYLOAD_NOT_SENT")
            screened_blocks.append({k: v for k, v in block.items() if k != "data"})
        else:
            screened_blocks.append(block)
    screened_payload = {
        **payload,
        "input": screened_blocks,
    }
    require_clean(screened_payload, (key,), allow_context=allow_context)


class GD2Client:
    """Single-shot client. Transport errors and bad answers are not retried."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 15.0,
        api_key: str | None = None,
        transport: Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]] | None = None,
        credential_store: Any | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._api_key = api_key
        self._transport = transport
        self._credential_store = credential_store

    def build_payload(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        media_parts: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        # F-030: Validate every compiled question key locally before reservation or HTTP
        if not isinstance(questions, Mapping) or not questions:
            raise _gd2_error("GD2_QUESTION_KEY_INVALID", http_sent=False)
        for qkey in questions:
            if not isinstance(qkey, str) or not _GD2_QUESTION_KEY_RE.fullmatch(qkey):
                raise _gd2_error("GD2_QUESTION_KEY_INVALID", http_sent=False)
        text = state if isinstance(state, str) else canonical(state).decode("utf-8")
        blocks: list[Any] = [{"type": "text", "text": text}]
        if media_parts:
            for part in media_parts:
                if not isinstance(part, Mapping):
                    raise AutoError("MEDIA_PART")
                blocks.append(dict(part))
        return {"model": GD2_MODEL, "input": blocks, "questions": dict(questions)}

    def evaluate(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        media_parts: Sequence[Mapping[str, Any]] | None = None,
        allow_context: bool = False,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        try:
            key = (
                self._api_key
                if isinstance(self._api_key, str) and self._api_key
                else resolve_gd2_api_key(credential_store=self._credential_store)
            )
            payload = self.build_payload(state, questions, media_parts=media_parts)
            _screen_gd2_payload(payload, key, allow_context=allow_context)
            body = canonical(payload)
        except AutoError as err:
            if not hasattr(err, "http_sent"):
                err.http_sent = False  # type: ignore[attr-defined]
            raise
        headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
        url = f"https://{GD2_HOST}{GD2_PATH}"
        timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        read_limit = _SWEEP_RESPONSE_READ_LIMIT if len(questions) > 102 else _RESPONSE_READ_LIMIT
        started = time.monotonic()
        try:
            status, raw_body, retry_after = self._exchange_ext(url, headers, body, float(timeout), read_limit=read_limit)
            elapsed_ms = int((time.monotonic() - started) * 1000)
            if status != 200:
                err = _gd2_error(_classify_http_error(status, raw_body), http_sent=True)
                if retry_after is not None:
                    err.retry_after_seconds = retry_after  # type: ignore[attr-defined]
                raise err
            validated = validate_gd2_response(decode(raw_body, read_limit), questions)
            result = {**validated, "provider": "gemini-decision-2", "elapsed_ms": elapsed_ms}
            require_clean(result, (key,), allow_context=allow_context)
            return result
        except AutoError as err:
            if not hasattr(err, "http_sent"):
                err.http_sent = True  # type: ignore[attr-defined]
            raise

    def _exchange_ext(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
        *,
        read_limit: int = _RESPONSE_READ_LIMIT,
    ) -> tuple[int, bytes, float | None]:
        retry_after: float | None = None
        try:
            if self._transport is not None:
                res = self._transport(url, headers, body, timeout)
                if isinstance(res, tuple) and len(res) == 3:
                    status, payload, ra = res
                    retry_after = float(ra) if isinstance(ra, (int, float)) else None
                else:
                    status, payload = res
            else:
                status, payload, retry_after = _https_post_with_headers(headers, body, timeout, read_limit=read_limit)
        except AutoError as err:
            err.http_sent = True  # type: ignore[attr-defined]
            raise
        except TimeoutError:
            raise _gd2_error("GD2_TIMEOUT", http_sent=True) from None
        except Exception:
            raise _gd2_error("GD2_TRANSPORT_FAILURE_NO_RETRY", http_sent=True) from None
        if isinstance(status, bool) or not isinstance(status, int) or not isinstance(payload, (bytes, bytearray)):
            raise _gd2_error("GD2_TRANSPORT_FAILURE_NO_RETRY", http_sent=True)
        return status, bytes(payload), retry_after

    def _exchange(self, url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
        status, payload, _ = self._exchange_ext(url, headers, body, timeout)
        return status, payload


def _key_from_mapping(source: Mapping[str, str]) -> str:
    for name in _KEY_NAMES:
        value = source.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _key_from_secrets_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        return ""
    try:
        size = path.stat().st_size
        if size > _SECRETS_READ_LIMIT:
            return ""
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise _gd2_error("GD2_API_KEY_MISSING", http_sent=False) from None
    found: dict[str, str] = {}
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        match = _KEY_LINE.match(line)
        if match is None:
            continue
        value = _unquote(match.group(2).strip())
        if value and match.group(1) not in found:
            found[match.group(1)] = value
    return _key_from_mapping(found)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _validate_answer(answer: Any, question: Any) -> dict[str, Any]:
    if not isinstance(question, dict):
        raise AutoError("QUESTION_SHAPE")
    kind = question.get("type")
    if isinstance(answer, dict) and "type" in answer and answer.get("type") != kind:
        raise AutoError("ANSWER_TYPE")
    if kind == "noul":
        return _validate_noul(answer)
    if kind == "choice":
        return _validate_choice(answer, question)
    if kind == "score":
        return _validate_score(answer, question)
    raise AutoError("ANSWER_TYPE")


def _validate_noul(answer: Any) -> dict[str, Any]:
    value = answer.get("noul") if isinstance(answer, dict) else answer
    if not number(value):
        raise AutoError("NOUL_RANGE")
    out: dict[str, Any] = {"type": "noul", "noul": value}
    if isinstance(answer, dict) and "confidence" in answer and answer.get("confidence") is not None:
        out["confidence"] = _confidence(answer.get("confidence"))
    return out


def _validate_choice(answer: Any, question: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(answer, dict):
        raise AutoError("ANSWER_TYPE")
    labels = _choice_labels(question.get("criteria"))
    probabilities = _probabilities(answer.get("probabilities"), labels)
    _check_sum(probabilities, len(labels))
    choice = answer.get("choice")
    if choice not in labels or probabilities[choice] < max(probabilities.values()) - 1e-4:
        raise AutoError("CHOICE_ARGMAX")
    out: dict[str, Any] = {"type": "choice", "choice": choice, "probabilities": probabilities}
    if "confidence" in answer:
        out["confidence"] = _confidence(answer.get("confidence"))
    return out


def _validate_score(answer: Any, question: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(answer, dict):
        raise AutoError("ANSWER_TYPE")
    criteria = question.get("criteria")
    if not isinstance(criteria, (list, tuple)) or len(criteria) < 2:
        raise AutoError("SCORE_LEVELS")
    levels = len(criteria)
    labels = {str(index) for index in range(levels)}
    probabilities = _probabilities(answer.get("probabilities"), labels)
    _check_sum(probabilities, levels)
    score = answer.get("score")
    if not number(score, 0, levels - 1):
        raise AutoError("SCORE_EXPECTATION")
    expected = sum(int(key) * float(value) for key, value in probabilities.items())
    if abs(float(score) - expected) > 0.01 + 1e-9:
        raise AutoError("SCORE_EXPECTATION")
    if "confidence" not in answer:
        raise AutoError("CONFIDENCE_RANGE")
    conf = _confidence(answer.get("confidence"))
    ordered_probs = [float(probabilities[str(index)]) for index in range(levels)]
    _, _, _, local_c_mad, _ = ordinal_dispersion_metrics(ordered_probs)
    conf_delta = abs(float(conf) - local_c_mad)
    out: dict[str, Any] = {
        "type": "score",
        "score": score,
        "probabilities": probabilities,
        "confidence": conf,
        "local_c_mad": round(local_c_mad, 6),
    }
    if conf_delta >= 1e-3:
        out["confidence_drift"] = True
        out["confidence_delta"] = round(conf_delta, 6)
        out["confidence_drift_code"] = "GD2_CONFIDENCE_DRIFT"
    return out


def _choice_labels(criteria: Any) -> set[Any]:
    if isinstance(criteria, (dict, list, tuple, set)) and criteria:
        return set(criteria)
    raise AutoError("CHOICE_OPTIONS")


def _probabilities(raw: Any, labels: set[Any]) -> dict[Any, Any]:
    if not isinstance(raw, dict) or set(raw) != labels or not all(number(value) for value in raw.values()):
        raise AutoError("PROBABILITIES")
    return dict(raw)


def _check_sum(probabilities: Mapping[Any, Any], count: int) -> None:
    total = sum(float(value) for value in probabilities.values())
    if abs(total - 1.0) > max(1e-4, count * 1e-5):
        raise AutoError("PROBABILITY_SUM")


def _confidence(value: Any) -> Any:
    if not number(value):
        raise AutoError("CONFIDENCE_RANGE")
    return value


def _usage(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {"input_tokens": None, "output_tokens": None, "by_modality": {}}
    if not isinstance(raw, dict):
        raise AutoError("USAGE_SHAPE")
    return {
        "input_tokens": _usage_int(raw, ("total_input_tokens", "input_tokens")),
        "output_tokens": _usage_int(raw, ("output_tokens", "total_output_tokens")),
        "by_modality": _usage_by_modality(raw.get("input_tokens_by_modality")),
    }


def _usage_by_modality(raw: Any) -> dict[str, int]:
    if raw is None:
        return {}
    out: dict[str, int] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                out[str(k).lower()] = v
        return out
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            mod = item.get("modality")
            cnt = item.get("token_count", item.get("tokens", item.get("count")))
            if isinstance(mod, str) and mod.strip() and isinstance(cnt, int) and not isinstance(cnt, bool) and cnt >= 0:
                out[mod.strip().lower()] = cnt
    return out


def _usage_int(raw: Mapping[str, Any], names: tuple[str, ...]) -> int | None:
    for name in names:
        if name not in raw or raw[name] is None:
            continue
        value = raw[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise AutoError("USAGE_VALUE")
        return value
    return None


def _parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    raw = header_val.strip()
    try:
        val = float(raw)
        return val if val > 0 else None
    except ValueError:
        return None


def _https_post_with_headers(
    headers: dict[str, str],
    body: bytes,
    timeout: float,
    *,
    read_limit: int = _RESPONSE_READ_LIMIT,
) -> tuple[int, bytes, float | None]:
    connection = http.client.HTTPSConnection(
        GD2_HOST, timeout=timeout, context=ssl.create_default_context()
    )
    try:
        connection.request("POST", GD2_PATH, body=body, headers=headers)
        response = connection.getresponse()
        retry_after = _parse_retry_after(response.getheader("Retry-After"))
        return response.status, response.read(read_limit + 1), retry_after
    except TimeoutError:
        raise AutoError("GD2_TIMEOUT") from None
    except (http.client.HTTPException, socket.timeout, ssl.SSLError, OSError):
        raise AutoError("GD2_TRANSPORT_FAILURE_NO_RETRY") from None
    finally:
        connection.close()


def _https_post(headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
    status, payload, _ = _https_post_with_headers(headers, body, timeout)
    return status, payload
