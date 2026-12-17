"""Jev (TypeSafe System One) stdlib HTTPS adapter for v2 recipes. One attempt, no silent retry.

Jev and Gemini Decision 2 take the same question pack (`noul`, `choice`, `score`
with `instructions` and `criteria`) and return the same answer shape, so this
adapter reuses the v2 answer validators unchanged and the decision maths sees
identical data whichever engine answered. The endpoint and model are pinned; the
caller-supplied transport is only for tests. Jev reads text only.
"""

from __future__ import annotations

import http.client
import os
import socket
import ssl
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..common import AutoError, canonical, decode, require_clean
from .gd2 import _usage, _validate_answer

JEV_PROVIDER = "typesafe"
JEV_DISPLAY_NAME = "Jev"
JEV_HOST = "api.typesafe.ai"
JEV_PATH = "/v1/systemone"
JEV_URL = f"https://{JEV_HOST}{JEV_PATH}"
# Jev 1.16 is TypeSafe's first long-term-support model (24 months from 16 Dec 2026).
JEV_MODEL = "jev-1.16.0"
# Standard rate $0.042 per million input tokens; output tokens are free.
JEV_NANO_USD_PER_INPUT_TOKEN = 42
JEV_ENV_KEY = "TYPESAFE_API_KEY"
_RESPONSE_READ_LIMIT = 1_000_000

_HTTP_ERRORS = {
    400: "JEV_INVALID_REQUEST",
    401: "JEV_AUTH_FAILED",
    402: "JEV_PAYMENT_REQUIRED",
    403: "JEV_AUTH_FAILED",
    408: "JEV_TIMEOUT",
    413: "JEV_REQUEST_TOO_LARGE",
    422: "JEV_INVALID_REQUEST",
    429: "JEV_RATE_LIMITED",
}

Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]


def _jev_error(code: str, *, http_sent: bool) -> AutoError:
    err = AutoError(code)
    err.http_sent = http_sent  # type: ignore[attr-defined]
    return err


def _read_store(credential_store: Any | None) -> str | None:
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
        value = store.get(JEV_PROVIDER)
    except Exception:
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def resolve_jev_api_key_with_source(
    *, credential_store: Any | None = None, env: Mapping[str, str] | None = None
) -> tuple[str, str]:
    """Return `(key, source)`: OS Keychain first, then `TYPESAFE_API_KEY`. Never put the key in an error."""
    found = _read_store(credential_store)
    if found:
        return found, "keychain"
    source = os.environ if env is None else env
    value = source.get(JEV_ENV_KEY, "")
    if isinstance(value, str) and value.strip():
        return value.strip(), "env"
    raise _jev_error("JEV_API_KEY_MISSING", http_sent=False)


def inspect_jev_key_source(
    *, credential_store: Any | None = None, env: Mapping[str, str] | None = None
) -> str:
    """Return 'keychain', 'env' or 'missing' without returning the secret."""
    try:
        return resolve_jev_api_key_with_source(credential_store=credential_store, env=env)[1]
    except AutoError:
        return "missing"


def _served_model_ok(served: Any) -> bool:
    """The pinned model, or the pinned model plus a dated snapshot suffix (`-YYYYMMDD`)."""
    if served == JEV_MODEL:
        return True
    if not isinstance(served, str) or not served.startswith(JEV_MODEL + "-"):
        return False
    suffix = served[len(JEV_MODEL) + 1:]
    return len(suffix) == 8 and suffix.isdigit()


def validate_jev_response(raw: Any, questions: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one Jev answer with the shared v2 answer validators."""
    if not isinstance(raw, dict):
        raise AutoError("JEV_RESPONSE_SHAPE")
    if not _served_model_ok(raw.get("model")):
        raise AutoError("JEV_MODEL_MISMATCH")
    answers = raw.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise AutoError("ANSWER_IDS")
    validated = {key: _validate_answer(answers[key], question) for key, question in questions.items()}
    usage = _usage(raw.get("usage"))
    if usage.get("input_tokens") is not None and not usage.get("by_modality"):
        usage["by_modality"] = {"text": int(usage["input_tokens"])}
    return {
        "model_requested": JEV_MODEL,
        "model_served": raw["model"],
        "answers": validated,
        "usage": usage,
    }


class JevV2Client:
    """Single-shot client with the same `evaluate` contract as `GD2Client`."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 15.0,
        transport: Transport | None = None,
        credential_store: Any | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self._credential_store = credential_store
        self._env = env

    def evaluate(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        media_parts: Sequence[Mapping[str, Any]] | None = None,
        allow_context: bool = False,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        if media_parts:
            raise _jev_error("JEV_MEDIA_UNSUPPORTED", http_sent=False)
        if not isinstance(questions, Mapping) or not questions:
            raise _jev_error("JEV_QUESTIONS_INVALID", http_sent=False)
        try:
            key, _ = resolve_jev_api_key_with_source(credential_store=self._credential_store, env=self._env)
            payload = {"model": JEV_MODEL, "state": state, "questions": dict(questions)}
            require_clean(payload, (key,), allow_context=allow_context)
            body = canonical(payload)
        except AutoError as err:
            if not hasattr(err, "http_sent"):
                err.http_sent = False  # type: ignore[attr-defined]
            raise
        headers = {
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
            "User-Agent": "Qualixar-Decision-Layer/2",
        }
        timeout = self.timeout_seconds if timeout_seconds is None else float(timeout_seconds)
        started = time.monotonic()
        status, raw_body = self._exchange(headers, body, timeout)
        if status != 200:
            code = _HTTP_ERRORS.get(status, "JEV_PROVIDER_ERROR" if status >= 500 else "JEV_INVALID_REQUEST")
            raise _jev_error(code, http_sent=True)
        try:
            validated = validate_jev_response(decode(raw_body, _RESPONSE_READ_LIMIT), questions)
            result = {**validated, "provider": JEV_PROVIDER,
                      "elapsed_ms": int((time.monotonic() - started) * 1000)}
            require_clean(result, (key,), allow_context=allow_context)
            return result
        except AutoError as err:
            err.http_sent = True  # type: ignore[attr-defined]
            raise

    def _exchange(self, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
        try:
            if self._transport is not None:
                status, payload = self._transport(JEV_URL, headers, body, timeout)[:2]
            else:
                status, payload = _https_post(headers, body, timeout)
        except AutoError as err:
            err.http_sent = True  # type: ignore[attr-defined]
            raise
        except TimeoutError:
            raise _jev_error("JEV_TIMEOUT", http_sent=True) from None
        except Exception:
            raise _jev_error("JEV_TRANSPORT_FAILURE_NO_RETRY", http_sent=True) from None
        if isinstance(status, bool) or not isinstance(status, int) or not isinstance(payload, (bytes, bytearray)):
            raise _jev_error("JEV_TRANSPORT_FAILURE_NO_RETRY", http_sent=True)
        return status, bytes(payload)


def _https_post(headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
    """POST once to the pinned origin: no proxy, no redirect, verified TLS."""
    connection = http.client.HTTPSConnection(JEV_HOST, timeout=timeout, context=ssl.create_default_context())
    try:
        connection.request("POST", JEV_PATH, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, response.read(_RESPONSE_READ_LIMIT + 1)
    except TimeoutError:
        raise AutoError("JEV_TIMEOUT") from None
    except (http.client.HTTPException, socket.timeout, ssl.SSLError, OSError):
        raise AutoError("JEV_TRANSPORT_FAILURE_NO_RETRY") from None
    finally:
        connection.close()
