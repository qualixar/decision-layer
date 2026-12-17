"""Post-egress provider selection and local Laya-MLX v2 adapter.

Routes `restricted` decisions strictly to the shared warm local `laya-mlx` UDS
worker (never to a cloud provider). When local capacity is exceeded (>512 tokens,
>8 choice branches, or media present) or the worker is offline, fails closed with
`ABSTAIN_LOCAL_CAPACITY` and zero cloud network calls.
"""

from __future__ import annotations

import os
import subprocess
import sys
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
from .jev_v2 import JEV_PROVIDER
from .user_policy import DEFAULT_ENGINE, normalize_policy

LAYA_PROVIDER = "laya-mlx"
CLOUD_ENGINES = (GD2_MODEL, JEV_PROVIDER)


def resolve_escalation_engine(policy: Mapping[str, Any]) -> str:
    """The cloud engine the Laya-first cascade escalates to, as the user chose.

    `default` means the user's default engine when that is a cloud engine; Laya
    cannot escalate to itself, so a Laya default escalates to Gemini Decision 2.
    """
    pol = normalize_policy(policy)
    choice = pol.get("cascade_escalation_engine", "default")
    if choice in CLOUD_ENGINES:
        return choice
    default = pol.get("default_engine", DEFAULT_ENGINE)
    return default if default in CLOUD_ENGINES else GD2_MODEL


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
        agent_installed = False
        try:
            sock = Path(laya_socket_path) if laya_socket_path is not None else default_laya_socket_path(base)
            sock_present = sock.exists()
        except Exception:
            sock_present = False
        if os.environ.get("DECISION_LAYA_NO_AUTOSTART") != "1":
            try:
                if base is not None:
                    plist_path = Path(base).expanduser() / "LaunchAgents" / "ai.qualixar.decision-layer.laya.plist"
                else:
                    plist_path = Path.home() / "Library" / "LaunchAgents" / "ai.qualixar.decision-layer.laya.plist"
                agent_installed = plist_path.is_file() and not plist_path.is_symlink()
            except Exception:
                agent_installed = False
        if sock_present or agent_installed or LAYA_PROVIDER in enabled:
            return LAYA_PROVIDER
        return GD2_MODEL
    if pol.get("_v1_grant_adapted"):
        # Legacy workspace grants never silently enable GD2; keep GD2 selected so
        # check_cloud_egress emits PROVIDER_NOT_APPROVED_FOR_FOLDER + ASK_HUMAN.
        return GD2_MODEL
    if media_present:
        # Gemini Decision 2 is the only engine that reads images and video.
        return GD2_MODEL
    default = pol.get("default_engine", DEFAULT_ENGINE)
    if default in enabled and (default != LAYA_PROVIDER or pack_tokens <= MAX_LAYA_TOKENS):
        return default
    if GD2_MODEL in enabled:
        return GD2_MODEL
    if LAYA_PROVIDER in enabled and not media_present and pack_tokens <= MAX_LAYA_TOKENS:
        return LAYA_PROVIDER
    if enabled and GD2_MODEL not in enabled and LAYA_PROVIDER not in enabled:
        # Preserve explicit unsupported v1 provider (e.g. typesafe-only) so egress gate reports it clearly.
        return sorted(enabled)[0]
    return GD2_MODEL


def wake_laya_worker(
    socket_path: Path,
    *,
    base: Path | None = None,
    idle_timeout: float = 600.0,
    wait_seconds: float = 2.5,
) -> bool:
    """Attempt on-demand wake of the shared warm Laya UDS worker (launchctl kickstart or detached process).

    Returns True iff the socket responds to a status ping within `wait_seconds`.
    Disabled when `DECISION_LAYA_NO_AUTOSTART=1`.
    """
    if os.environ.get("DECISION_LAYA_NO_AUTOSTART") == "1":
        return False
    sock = Path(socket_path).expanduser().absolute()
    if sock.exists():
        try:
            LayaUDSClient(sock, timeout=0.3).status()
            return True
        except AutoError:
            pass
    # 1. Try macOS launchctl kickstart if installed
    if os.name == "posix" and hasattr(os, "getuid"):
        try:
            subprocess.run(
                ["launchctl", "kickstart", f"gui/{os.getuid()}/ai.qualixar.decision-layer.laya"],
                capture_output=True,
                timeout=1.5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        if sock.exists():
            try:
                LayaUDSClient(sock, timeout=0.3).status()
                return True
            except AutoError:
                pass
    # 2. Spawn detached worker subprocess using mlx-env interpreter (-I -B, no -S; F-031)
    from .laya_worker import resolve_mlx_python_executable

    runtime_root = Path(__file__).resolve().parents[2]
    mlx_py = resolve_mlx_python_executable() or sys.executable
    py_flags = ["-I", "-B"] if mlx_py != sys.executable else ["-I", "-S", "-B"]
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from pathlib import Path; "
        "from jev_auto.v2.laya_worker import serve_laya_uds; "
        "serve_laya_uds(socket_path=Path(sys.argv[2]), idle_timeout_seconds=float(sys.argv[3]))"
    )
    try:
        sock.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        subprocess.Popen(
            [mlx_py, *py_flags, "-c", code, str(runtime_root), str(sock), str(idle_timeout)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
    except OSError:
        return False
    deadline = time.monotonic() + max(0.2, float(wait_seconds))
    while time.monotonic() < deadline:
        if sock.exists():
            try:
                LayaUDSClient(sock, timeout=0.3).status()
                return True
            except AutoError:
                pass
        time.sleep(0.05)
    return False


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
            if code in ("LAYA_WORKER_UNAVAILABLE", "LAYA_WORKER_TIMEOUT"):
                # On-demand wake if worker exited on idle or was not yet started
                if wake_laya_worker(self._socket_path):
                    try:
                        res = client.predict(state, questions, data_classification=data_classification)
                    except AutoError as err2:
                        code2 = str(err2)
                        if code2.startswith("MLX_") or code2.startswith("LAYA_"):
                            e = AutoError("ABSTAIN_LOCAL_CAPACITY")
                            e.original_code = code2  # type: ignore[attr-defined]
                            raise e from None
                        raise
                else:
                    raise AutoError("ABSTAIN_LOCAL_CAPACITY") from None
            elif code.startswith("MLX_") or code.startswith("LAYA_"):
                # F-031: Map EVERY MLX_* / LAYA_* error cleanly to ABSTAIN_LOCAL_CAPACITY
                e = AutoError("ABSTAIN_LOCAL_CAPACITY")
                e.original_code = code  # type: ignore[attr-defined]
                raise e from None
            else:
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
