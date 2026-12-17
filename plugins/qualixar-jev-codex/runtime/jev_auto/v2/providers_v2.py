"""Post-egress provider selection and local Laya-MLX v2 adapter.

Routes `restricted` decisions strictly to the shared warm local `laya-mlx` UDS
worker (never to a cloud provider). When local capacity is exceeded (>512 tokens,
>8 choice branches, or media present) or the worker is offline, fails closed with
`ABSTAIN_LOCAL_CAPACITY` and zero cloud network calls.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..common import AutoError
from .gd2 import GD2_MODEL
from .laya_worker import (
    MAX_LAYA_TOKENS,
    LayaUDSClient,
    check_local_capacity,
    default_laya_socket_path,
)
from .user_policy import normalize_policy

LAYA_PROVIDER = "laya-mlx"


def select_provider(
    policy: Mapping[str, Any],
    data_classification: str,
    pack_tokens: int,
    *,
    media_present: bool = False,
    base: Path | None = None,
    laya_socket_path: Path | None = None,
) -> str:
    """Select the v2 decision provider after classification without breaking Invariant I3.

    - `restricted`: routes to `laya-mlx` whenever a local Laya UDS socket is present
      or `laya-mlx` is enabled in policy; never allows cloud egress (falls back to
      `GD2_MODEL` only so the egress gate blocks with `ABSTAIN_RESTRICTED_CLOUD_BLOCKED`
      when no local worker is configured).
    - `public` / `internal-minimized`: prefers `gemini-decision-2` when enabled, or
      `laya-mlx` if explicitly the only enabled v2 provider and within local capacity.
    """
    pol = normalize_policy(policy)
    raw_enabled = pol.get("cloud_providers_enabled", ())
    enabled = set(raw_enabled) if isinstance(raw_enabled, (list, tuple, set, frozenset)) else set()
    if data_classification == "restricted":
        sock_present = False
        try:
            sock = Path(laya_socket_path) if laya_socket_path is not None else default_laya_socket_path(base)
            sock_present = sock.exists()
        except Exception:
            sock_present = False
        if sock_present or LAYA_PROVIDER in enabled:
            return LAYA_PROVIDER
        return GD2_MODEL
    if pol.get("_v1_grant_adapted"):
        # Legacy workspace grants never silently enable GD2; keep GD2 selected so
        # check_cloud_egress emits PROVIDER_NOT_APPROVED_FOR_FOLDER + ASK_HUMAN.
        return GD2_MODEL
    if GD2_MODEL in enabled:
        return GD2_MODEL
    if LAYA_PROVIDER in enabled and not media_present and pack_tokens <= MAX_LAYA_TOKENS:
        return LAYA_PROVIDER
    if enabled and GD2_MODEL not in enabled and LAYA_PROVIDER not in enabled:
        # Preserve explicit unsupported v1 provider (e.g. typesafe-only) so egress gate reports it clearly.
        return sorted(enabled)[0]
    return GD2_MODEL


class LayaV2Adapter:
    """Evaluates v2 decision questions against the shared warm `LayaUDSServer`."""

    def __init__(
        self,
        *,
        socket_path: Path | None = None,
        base: Path | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._socket_path = Path(socket_path) if socket_path is not None else default_laya_socket_path(base)
        self._timeout = float(timeout)

    @property
    def socket_path(self) -> Path:
        return self._socket_path

    def evaluate(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        media_parts: Sequence[Mapping[str, Any]] | None = None,
        allow_context: bool = False,
        timeout_seconds: float | None = None,
        data_classification: str = "restricted",
    ) -> dict[str, Any]:
        """Call local Laya UDS worker; abstain cleanly on media, >512 tok, or offline worker."""
        _ = allow_context
        if media_parts:
            raise AutoError("ABSTAIN_LOCAL_CAPACITY")
        cap = check_local_capacity(state, questions, data_classification=data_classification)
        if not cap["ok"]:
            raise AutoError(str(cap.get("reason") or "ABSTAIN_LOCAL_CAPACITY"))
        started = time.monotonic()
        client = LayaUDSClient(self._socket_path, timeout=timeout_seconds or self._timeout)
        try:
            res = client.predict(state, questions, data_classification=data_classification)
        except AutoError as err:
            code = str(err)
            if code in ("LAYA_WORKER_UNAVAILABLE", "LAYA_WORKER_TIMEOUT", "LAYA_UDS_UNSUPPORTED"):
                raise AutoError("ABSTAIN_LOCAL_CAPACITY") from None
            raise
        elapsed_ms = int((time.monotonic() - started) * 1000)
        if not res.get("ok"):
            raise AutoError(str(res.get("reason") or "ABSTAIN_LOCAL_CAPACITY"))
        output = res.get("output") if isinstance(res.get("output"), Mapping) else {}
        answers = output.get("answers") if isinstance(output.get("answers"), Mapping) else output
        return {
            "provider": LAYA_PROVIDER,
            "model_requested": LAYA_PROVIDER,
            "model_served": output.get("model") or LAYA_PROVIDER,
            "answers": dict(answers),
            "usage": {
                "input_tokens": int(res.get("estimated_tokens", cap["estimated_tokens"])),
                "output_tokens": 0,
                "by_modality": {"text": int(res.get("estimated_tokens", cap["estimated_tokens"]))},
            },
            "elapsed_ms": elapsed_ms,
        }
