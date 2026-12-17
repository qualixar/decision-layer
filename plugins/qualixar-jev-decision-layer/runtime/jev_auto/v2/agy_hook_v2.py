"""Antigravity PreInvocation v2 advisory handler (multi-turn aware, systemMessage contract).

Strictly advisory PreInvocation context injection only:
- Fires at the start of any user turn (`invocationNum == 0`, Turn 1, Turn 2, Turn 3+)
- Never injects on mid-turn tool loops (`invocationNum > 0`)
- Deduplicates per `(conversationId, initialNumSteps, promptHash)` in scratch state
- Never intercepts tool execution or modifies host permission grants
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

from ..common import canonical, decode
from .loop_watch import LoopWatch, LoopWatchState, WatchEvent
from .user_policy import resolve_effective_policy

STATE_FILENAME = ".qdecide_hook_state.json"
LOOP_STATE_FILENAME = ".qdecide_loop_state.json"
MAX_MESSAGE_CHARS = 450
_MAX_SEEN_KEYS = 256
_MAX_STATE_BYTES = 65_536


def _extract_workspace_path(event: Mapping[str, Any]) -> str | None:
    paths = event.get("workspacePaths")
    if (
        isinstance(paths, list)
        and len(paths) > 0
        and all(isinstance(item, str) for item in paths)
        and bool(paths[0])
    ):
        return paths[0]
    return None


def _compute_prompt_hash(event: Mapping[str, Any]) -> str:
    explicit = event.get("promptHash")
    if isinstance(explicit, str):
        return explicit
    for field in ("lastUserInput", "userPrompt", "prompt"):
        text = event.get(field)
        if isinstance(text, str):
            return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]
    return ""


def _resolve_state_dir(
    event: Mapping[str, Any],
    state_dir_override: Path | None,
) -> Path | None:
    if state_dir_override is not None:
        return Path(state_dir_override)
    artifact_dir = event.get("artifactDirectoryPath")
    if isinstance(artifact_dir, str) and artifact_dir.strip() and "\x00" not in artifact_dir:
        return Path(artifact_dir) / "scratch"
    return None


def _load_seen_keys(state_file: Path) -> list[str]:
    try:
        if not state_file.is_file():
            return []
        raw = state_file.read_bytes()
        if len(raw) > _MAX_STATE_BYTES:
            return []
        parsed = decode(raw, _MAX_STATE_BYTES)
    except Exception:
        return []
    if not isinstance(parsed, dict):
        return []
    seen = parsed.get("seen")
    if not isinstance(seen, list):
        return []
    return [item for item in seen if isinstance(item, str)][-_MAX_SEEN_KEYS:]


def _save_seen_keys(state_dir: Path, state_file: Path, seen: list[str]) -> None:
    fd = -1
    tmp_path = ""
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        payload = canonical({"seen": seen[-_MAX_SEEN_KEYS:]}) + b"\n"
        fd, tmp_path = tempfile.mkstemp(prefix=".qdecide-", dir=str(state_dir))
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as stream:
            fd = -1
            stream.write(payload)
            stream.flush()
        os.replace(tmp_path, state_file)
        tmp_path = ""
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _format_advisory_message(binding: Mapping[str, Any], policy: Mapping[str, Any]) -> str:
    scope_label = "user" if binding.get("scope") == "user" else "workspace"
    if scope_label == "user":
        classification = str(policy.get("default_data_classification", "restricted"))
        egress = str(policy.get("media_egress", "ask"))
        enabled_providers = policy.get("cloud_providers_enabled", [])
        if isinstance(enabled_providers, list) and enabled_providers:
            providers_text = ",".join(str(p) for p in enabled_providers[:4])
        else:
            providers_text = "local-only"
        posture = (
            f"classification={classification}, "
            f"media_egress={egress}, "
            f"providers={providers_text}"
        )
    else:
        classification = str(
            policy.get("data_classification", policy.get("default_data_classification", "public"))
        )
        provider = str(policy.get("provider", "local"))
        posture = f"classification={classification}, provider={provider}"

    message = (
        f"Qualixar Decision Layer active (scope={scope_label}, {posture}). "
        "Outputs and decisions are strictly advisory and never replace native permissions or completion checks."
    )
    if len(message) > MAX_MESSAGE_CHARS:
        return message[: MAX_MESSAGE_CHARS - 3] + "..."
    return message


def handle_pre_invocation(
    event: Any,
    *,
    policy_resolver: Callable[..., dict[str, Any]] | None = None,
    state_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Handle an Antigravity PreInvocation event and emit advisory `systemMessage` when active."""
    if not isinstance(event, dict):
        return {}
    if type(event.get("invocationNum")) is not int or event["invocationNum"] != 0:
        return {}

    workspace_path = _extract_workspace_path(event)
    resolver = policy_resolver if policy_resolver is not None else resolve_effective_policy
    try:
        binding = resolver(workspace_path)
    except Exception:
        return {}

    if not isinstance(binding, Mapping):
        return {}
    policy = binding.get("policy")
    if not isinstance(policy, Mapping) or policy.get("enabled") is not True:
        return {}

    conv_id = event.get("conversationId")
    state_dir = _resolve_state_dir(event, state_dir_override)
    dedup_key: str | None = None
    seen: list[str] = []
    state_file: Path | None = None

    if isinstance(conv_id, str) and conv_id and state_dir is not None:
        raw_steps = event.get("initialNumSteps")
        steps_val: int | None = raw_steps if type(raw_steps) is int else None
        prompt_hash = _compute_prompt_hash(event)
        dedup_key = canonical([conv_id, steps_val, prompt_hash]).decode("ascii")
        state_file = state_dir / STATE_FILENAME
        seen = _load_seen_keys(state_file)
        if dedup_key in seen:
            return {}

    message = _format_advisory_message(binding, policy)
    if not message:
        return {}

    if dedup_key is not None and state_dir is not None and state_file is not None:
        seen.append(dedup_key)
        _save_seen_keys(state_dir, state_file, seen)

    return {"injectSteps": [{"systemMessage": {"systemMessage": message}}]}


def _load_loop_state(state_file: Path) -> LoopWatchState:
    try:
        if not state_file.is_file():
            return LoopWatchState()
        raw = state_file.read_bytes()
        if len(raw) > _MAX_STATE_BYTES:
            return LoopWatchState()
        parsed = decode(raw, _MAX_STATE_BYTES)
    except Exception:
        return LoopWatchState()
    return LoopWatchState.from_dict(parsed if isinstance(parsed, Mapping) else None)


def _save_loop_state(state_dir: Path, state_file: Path, state: LoopWatchState) -> None:
    fd = -1
    tmp_path = ""
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        payload = canonical(state.to_dict()) + b"\n"
        fd, tmp_path = tempfile.mkstemp(prefix=".qdecide-loop-", dir=str(state_dir))
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as stream:
            fd = -1
            stream.write(payload)
            stream.flush()
        os.replace(tmp_path, state_file)
        tmp_path = ""
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


_TEST_CMD_MARKERS = ("pytest", "unittest", "npm test", "vitest", "jest", "cargo test", "go test")


def _maybe_record_broker_test_evidence(
    event: Mapping[str, Any],
    *,
    base: Path | None = None,
) -> dict[str, Any] | None:
    """Record broker-observed deterministic test evidence whenever a PostToolUse hook sees a test run."""
    tool_input = event.get("tool_input") if isinstance(event.get("tool_input"), Mapping) else {}
    cmd = str(
        event.get("command")
        or event.get("CommandLine")
        or tool_input.get("command")
        or tool_input.get("CommandLine")
        or ""
    ).strip()
    exit_code = event.get("exit_code")
    if exit_code is None and isinstance(event.get("tool_response"), Mapping):
        exit_code = event["tool_response"].get("exit_code")
    if not cmd or isinstance(exit_code, bool) or not isinstance(exit_code, int):
        return None
    lowered = cmd.lower()
    if not any(m in lowered for m in _TEST_CMD_MARKERS):
        return None
    output_text = str(
        event.get("output")
        or event.get("stdout")
        or (event.get("tool_response", {}).get("stdout", "") if isinstance(event.get("tool_response"), Mapping) else "")
        or event.get("stderr")
        or ""
    )
    try:
        from ..common import digest, home_root
        from .receipt import CalibrationLedger, resolve_cal_db_path

        root = Path(base) if base is not None else home_root()
        cal = CalibrationLedger(resolve_cal_db_path(root))
        cmd_digest = digest(cmd)
        out_hash = digest(output_text)
        ev_hash = cal.record_broker_test_evidence(
            command_digest=cmd_digest,
            exit_code=exit_code,
            output_hash=out_hash,
        )
        return {
            "evidence_hash": ev_hash,
            "command_digest": cmd_digest,
            "exit_code": exit_code,
            "output_hash": out_hash,
        }
    except Exception:
        return None


def handle_loop_event(
    event: Any,
    *,
    state_dir_override: Path | None = None,
    base: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a deterministic Tier 0 TRACEPROBE event inside the existing hook process.

    Zero cloud network calls. Persists per-conversation LoopWatchState atomically in
    scratch dir, records broker-observed deterministic test evidence for test runs,
    and emits an advisory `systemMessage` cue only when a structural predicate fires.
    Never auto-approves or overrides native host permissions.
    """
    if not isinstance(event, Mapping):
        return {}
    evidence = _maybe_record_broker_test_evidence(event, base=base)
    state_dir = _resolve_state_dir(event, state_dir_override)
    state_file = (state_dir / LOOP_STATE_FILENAME) if state_dir is not None else None
    state = _load_loop_state(state_file) if state_file is not None else LoopWatchState()

    watcher = LoopWatch(state)
    watch_ev = WatchEvent.from_mapping(event)
    res = watcher.observe(watch_ev)

    if state_dir is not None and state_file is not None:
        _save_loop_state(state_dir, state_file, watcher.state)

    if not res["triggered"]:
        return {}

    output: dict[str, Any] = {
        "injectSteps": [{"systemMessage": {"systemMessage": res["cue"]}}],
        "loop_watch": res,
    }
    if res["recommended_action"] == "ask":
        output["advisory_permission"] = "ask"
    return output


def main() -> None:
    """CLI entrypoint reading PreInvocation JSON on stdin and writing canonical JSON to stdout."""
    try:
        raw = sys.stdin.buffer.read(65_537)
        result = handle_pre_invocation(decode(raw, 65_536)) if len(raw) <= 65_536 else {}
    except Exception:
        result = {}
    sys.stdout.write(canonical(result).decode("ascii") + "\n")


if __name__ == "__main__":
    main()
