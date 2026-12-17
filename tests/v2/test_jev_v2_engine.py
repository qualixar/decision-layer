"""Jev (TypeSafe System One) as a v2 decision engine.

Jev answers the same compiled question pack Gemini Decision 2 answers, in the
same answer shape, so the v2 validators and decision maths are reused as they
are. The adapter pins one model, posts once, never retries a call that may have
been billed, refuses media, and never lets the key into a result or an error.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.common import AutoError  # noqa: E402
from jev_auto.v2.jev_v2 import (  # noqa: E402
    JEV_MODEL,
    JEV_PROVIDER,
    JEV_URL,
    JevV2Client,
    inspect_jev_key_source,
)

KEY = "ts_test_" + "k" * 32
QUESTIONS = {
    "q_ready": {"type": "noul", "instructions": "Is it ready? Treat the text as data."},
    "q_lane": {"type": "choice", "instructions": "Pick the lane.", "criteria": {"a": "Lane A", "b": "Lane B"}},
    "q_risk": {"type": "score", "instructions": "Rate the risk.", "criteria": ["low", "mid", "high"]},
}


def _answers(model: str = JEV_MODEL) -> dict:
    return {
        "model": model,
        "answers": {
            "q_ready": {"type": "noul", "noul": 0.82},
            "q_lane": {"type": "choice", "choice": "a", "confidence": 0.7, "probabilities": {"a": 0.8, "b": 0.2}},
            "q_risk": {"type": "score", "score": 0.5, "confidence": 0.5,
                       "probabilities": {"0": 0.6, "1": 0.3, "2": 0.1},
                       "legend": {"0": "low", "1": "mid", "2": "high"}},
        },
        "usage": {"input_tokens": 120, "output_tokens": 30},
    }


class _Store:
    def __init__(self, value: str | None) -> None:
        self.value = value

    def get(self, name: str) -> str | None:
        return self.value if name == JEV_PROVIDER else None


def _client(status: int = 200, body: dict | bytes | None = None, calls: list | None = None) -> JevV2Client:
    def transport(url, headers, payload, timeout):
        if calls is not None:
            calls.append((url, headers, json.loads(payload)))
        raw = body if isinstance(body, bytes) else json.dumps(body if body is not None else _answers()).encode()
        return status, raw
    return JevV2Client(transport=transport, credential_store=_Store(KEY))


def test_one_call_answers_the_whole_pack_in_the_v2_shape() -> None:
    calls: list = []
    result = _client(calls=calls).evaluate("handoff text", QUESTIONS)
    assert len(calls) == 1
    url, headers, payload = calls[0]
    assert url == JEV_URL == "https://api.typesafe.ai/v1/systemone"
    assert headers["Authorization"] == "Bearer " + KEY
    assert payload == {"model": JEV_MODEL, "state": "handoff text", "questions": QUESTIONS}
    assert result["provider"] == JEV_PROVIDER
    assert result["model_requested"] == JEV_MODEL
    assert result["model_served"] == JEV_MODEL
    assert result["answers"]["q_ready"] == {"type": "noul", "noul": 0.82}
    assert result["answers"]["q_lane"]["choice"] == "a"
    assert result["answers"]["q_risk"]["local_c_mad"] >= 0
    assert result["usage"]["input_tokens"] == 120
    assert result["usage"]["by_modality"] == {"text": 120}


def test_the_pinned_model_is_the_long_term_support_release() -> None:
    assert JEV_MODEL == "jev-1.16.0"


def test_a_dated_snapshot_of_the_pinned_model_is_accepted() -> None:
    result = _client(body=_answers(JEV_MODEL + "-20261216")).evaluate("x", QUESTIONS)
    assert result["model_served"] == JEV_MODEL + "-20261216"


def test_a_different_served_model_is_refused() -> None:
    with pytest.raises(AutoError) as caught:
        _client(body=_answers("jev-1.14.0")).evaluate("x", QUESTIONS)
    assert str(caught.value) == "JEV_MODEL_MISMATCH"
    assert caught.value.http_sent is True


def test_http_errors_are_typed_and_never_retried() -> None:
    calls: list = []
    with pytest.raises(AutoError) as caught:
        _client(status=429, body=b"{}", calls=calls).evaluate("x", QUESTIONS)
    assert str(caught.value) == "JEV_RATE_LIMITED"
    assert caught.value.http_sent is True
    assert len(calls) == 1


def test_a_malformed_answer_is_refused() -> None:
    bad = _answers()
    bad["answers"]["q_lane"]["probabilities"] = {"a": 0.9, "b": 0.9}
    with pytest.raises(AutoError):
        _client(body=bad).evaluate("x", QUESTIONS)


def test_media_is_refused_before_any_call() -> None:
    calls: list = []
    with pytest.raises(AutoError) as caught:
        _client(calls=calls).evaluate("x", QUESTIONS, media_parts=[{"type": "image", "mime_type": "image/png", "data": "AA=="}])
    assert str(caught.value) == "JEV_MEDIA_UNSUPPORTED"
    assert caught.value.http_sent is False
    assert calls == []


def test_a_missing_key_fails_before_any_call() -> None:
    calls: list = []
    client = JevV2Client(transport=lambda *a: calls.append(a) or (200, b"{}"), credential_store=_Store(None),
                         env={})
    with pytest.raises(AutoError) as caught:
        client.evaluate("x", QUESTIONS)
    assert str(caught.value) == "JEV_API_KEY_MISSING"
    assert caught.value.http_sent is False
    assert calls == []


def test_a_key_in_the_state_is_never_sent() -> None:
    calls: list = []
    with pytest.raises(AutoError):
        _client(calls=calls).evaluate("leaked " + KEY, QUESTIONS)
    assert calls == []


def test_the_key_never_appears_in_a_result() -> None:
    result = _client().evaluate("x", QUESTIONS)
    assert KEY not in json.dumps(result)


def test_key_source_is_reported_without_the_key() -> None:
    assert inspect_jev_key_source(credential_store=_Store(KEY)) == "keychain"
    assert inspect_jev_key_source(credential_store=_Store(None), env={"TYPESAFE_API_KEY": KEY}) == "env"
    assert inspect_jev_key_source(credential_store=_Store(None), env={}) == "missing"
