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

from ..common import canonical, decode, home_root as _home_root
from .loop_watch import LoopWatch, LoopWatchState, WatchEvent
from .user_policy import resolve_effective_policy

STATE_FILENAME = ".qdecide_hook_state.json"
LOOP_STATE_FILENAME = ".qdecide_loop_state.json"
PENDING_CUE_FILENAME = "pending_agy_cue.txt"
MAX_MESSAGE_CHARS = 650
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


_MAX_LANE_ENTRIES = 200
FALLBACK_STATE_FILENAME = "front_door_state.json"


def _load_lanes(state_file: Path) -> dict[str, str]:
    """``{conversationId: last lane}`` (2.0.4, A10); empty when the file is absent or unreadable."""
    try:
        raw = state_file.read_bytes()
        if len(raw) > _MAX_STATE_BYTES:
            return {}
        parsed = decode(raw, _MAX_STATE_BYTES)
    except Exception:
        return {}
    lanes = parsed.get("lanes") if isinstance(parsed, dict) else None
    if not isinstance(lanes, dict):
        return {}
    return {str(k): v for k, v in lanes.items() if isinstance(v, str)}


def _save_lanes(state_dir: Path, state_file: Path, lanes: dict[str, str]) -> None:
    """Write the lanes, keeping the newest ``_MAX_LANE_ENTRIES`` conversations."""
    kept = dict(list(lanes.items())[-_MAX_LANE_ENTRIES:])
    fd = -1
    tmp_path = ""
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".qdecide-", dir=str(state_dir))
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as stream:
            fd = -1
            stream.write(canonical({"lanes": kept}) + b"\n")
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


def _extract_prompt_text(event: Mapping[str, Any]) -> str:
    for field in ("lastUserInput", "userPrompt", "prompt"):
        text = event.get(field)
        if isinstance(text, str) and text.strip():
            return text.strip()
    return ""


def _format_advisory_message(
    binding: Mapping[str, Any],
    policy: Mapping[str, Any],
    *,
    prompt_text: str = "",
) -> str:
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

    hint_suffix = ""
    if prompt_text:
        try:
            from .skill_discovery import detect_front_door_intent

            intent = detect_front_door_intent(
                prompt_text, overlay_dir=policy.get("overlay_packs_dir")
            )
            if intent is not None:
                hint_suffix = (
                    f" Front-door lane={intent['lane']}: consider decide_run(recipe='{intent['recipe']}') "
                    f"or decide_route(need=...) (auto-discovers local skills)."
                )
        except Exception:
            hint_suffix = ""

    message = (
        f"Qualixar Decision Layer active (scope={scope_label}, {posture}).{hint_suffix} "
        "Outputs and decisions are strictly advisory and never replace native permissions or completion checks."
    )
    if len(message) > MAX_MESSAGE_CHARS:
        return message[: MAX_MESSAGE_CHARS - 3] + "..."
    return message


def handle_session_start(
    event: Any,
    *,
    policy_resolver: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Emit one compact session-start advisory when Decision Layer v2 is active."""
    if not isinstance(event, dict):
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
    scope_label = "user" if binding.get("scope") == "user" else "workspace"
    if scope_label == "user":
        classification = str(policy.get("default_data_classification", "restricted"))
        enabled_providers = policy.get("cloud_providers_enabled", [])
        providers_text = (
            ",".join(str(p) for p in enabled_providers[:4])
            if isinstance(enabled_providers, list) and enabled_providers
            else "local-only"
        )
        posture = f"classification={classification}, providers={providers_text}"
    else:
        classification = str(
            policy.get("data_classification", policy.get("default_data_classification", "public"))
        )
        provider = str(policy.get("provider", "local"))
        posture = f"classification={classification}, provider={provider}"
    message = (
        f"Qualixar Decision Layer v2 active (scope={scope_label}, {posture}). "
        "Use decide_route, decide_run, and decide_record for bounded choices and recipes. "
        "Strictly advisory; never replaces native permissions or completion checks."
    )
    if len(message) > MAX_MESSAGE_CHARS:
        message = message[: MAX_MESSAGE_CHARS - 3] + "..."
    return {"injectSteps": [{"systemMessage": {"systemMessage": message}}]}


def handle_pre_invocation(
    event: Any,
    *,
    policy_resolver: Callable[..., dict[str, Any]] | None = None,
    state_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Handle an Antigravity PreInvocation event and emit advisory `systemMessage` when active."""
    if not isinstance(event, dict):
        return {}
    pending_cue = consume_pending_cue(event, state_dir_override=state_dir_override)
    steps: list[dict[str, Any]] = []
    if pending_cue:
        steps.append({"systemMessage": {"systemMessage": pending_cue}})

    if type(event.get("invocationNum")) is not int or event["invocationNum"] != 0:
        # Mid-turn tool loops (invocationNum > 0) flush only deferred LoopWatch cues.
        return {"injectSteps": steps} if steps else {}

    workspace_path = _extract_workspace_path(event)
    resolver = policy_resolver if policy_resolver is not None else resolve_effective_policy
    try:
        binding = resolver(workspace_path)
    except Exception:
        return {"injectSteps": steps} if steps else {}

    if not isinstance(binding, Mapping):
        return {"injectSteps": steps} if steps else {}
    policy = binding.get("policy")
    if not isinstance(policy, Mapping) or policy.get("enabled") is not True:
        return {"injectSteps": steps} if steps else {}

    # 2.0.4 (A10): the banner appears when the conversation's lane CHANGES, not at every turn and
    # not on a repeat of the same prompt. No lane (the gate abstained) means no banner.
    prompt_text = _extract_prompt_text(event)
    try:
        from .skill_discovery import detect_front_door_intent

        intent = detect_front_door_intent(prompt_text, overlay_dir=policy.get("overlay_packs_dir"))
    except Exception:
        intent = None
    if intent is None:
        return {"injectSteps": steps} if steps else {}

    conv_id = event.get("conversationId")
    state_dir = _resolve_state_dir(event, state_dir_override)
    if state_dir is not None:
        state_file = state_dir / STATE_FILENAME
    else:  # no artifact folder: one small file in the user's home, newest 200 conversations
        state_dir = Path.home() / ".qualixar-jev"
        state_file = state_dir / FALLBACK_STATE_FILENAME
    lanes: dict[str, str] = {}
    if isinstance(conv_id, str) and conv_id:
        lanes = _load_lanes(state_file)
        if lanes.get(conv_id) == intent["lane"]:
            return {"injectSteps": steps} if steps else {}

    message = _format_advisory_message(binding, policy, prompt_text=prompt_text)
    if not message:
        return {"injectSteps": steps} if steps else {}

    if isinstance(conv_id, str) and conv_id:
        lanes.pop(conv_id, None)          # re-insert so the newest conversation is last
        lanes[conv_id] = intent["lane"]
        _save_lanes(state_dir, state_file, lanes)

    steps.append({"systemMessage": {"systemMessage": message}})
    return {"injectSteps": steps}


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


def _resolve_loop_state_dir(
    event: Mapping[str, Any],
    state_dir_override: Path | None,
    base: Path | None = None,
) -> Path:
    """Resolve persistent per-session directory for LoopWatchState across hook subprocesses (F-032)."""
    explicit = _resolve_state_dir(event, state_dir_override)
    if explicit is not None:
        return explicit
    env_dir = os.environ.get("JEV_HOOK_STATE_DIR", "").strip()
    if env_dir and "\x00" not in env_dir:
        root = Path(env_dir)
    else:
        root = (Path(base) if base is not None else _home_root()) / "hook_watch"
    sess = str(
        event.get("session_id")
        or event.get("sessionId")
        or event.get("conversationId")
        or event.get("turn_id")
        or event.get("cwd")
        or event.get("workspacePath")
        or "default"
    )
    key = hashlib.sha256(sess.encode("utf-8", errors="replace")).hexdigest()[:16]
    return root / key


def _pending_cue_path(
    event: Mapping[str, Any],
    state_dir_override: Path | None = None,
    base: Path | None = None,
) -> Path:
    return _resolve_loop_state_dir(event, state_dir_override, base=base) / PENDING_CUE_FILENAME


def write_pending_cue(
    event: Mapping[str, Any],
    cue: str,
    *,
    state_dir_override: Path | None = None,
    base: Path | None = None,
) -> None:
    """Atomically persist an advisory LoopWatch cue (0600) for the next PreInvocation."""
    if not isinstance(cue, str) or not cue.strip():
        return
    target = _pending_cue_path(event, state_dir_override=state_dir_override, base=base)
    fd = -1
    tmp_path = ""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".qdecide-cue-", dir=str(target.parent))
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            fd = -1
            stream.write(cue.strip()[:MAX_MESSAGE_CHARS] + "\n")
            stream.flush()
        os.replace(tmp_path, target)
        tmp_path = ""
    except OSError:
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


def consume_pending_cue(
    event: Mapping[str, Any],
    *,
    state_dir_override: Path | None = None,
    base: Path | None = None,
) -> str:
    """Read and remove any deferred LoopWatch cue for this Antigravity conversation."""
    target = _pending_cue_path(event, state_dir_override=state_dir_override, base=base)
    try:
        if not target.is_file():
            return ""
        text = target.read_text(encoding="utf-8").strip()
        try:
            target.unlink()
        except OSError:
            pass
        return text
    except OSError:
        return ""


def handle_loop_event(
    event: Any,
    *,
    state_dir_override: Path | None = None,
    base: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a deterministic Tier 0 TRACEPROBE event inside the existing hook process.

    Zero cloud network calls. Persists per-conversation LoopWatchState atomically in
    scratch dir (or persistent hook_watch dir) and emits an advisory `systemMessage` cue
    only when a structural predicate fires. Never auto-approves, never overrides native
    host permissions, and NEVER mints calibration ground-truth evidence from untrusted
    stdin hook JSON.
    """
    if not isinstance(event, Mapping):
        return {}
    state_dir = _resolve_loop_state_dir(event, state_dir_override, base=base)
    state_file = state_dir / LOOP_STATE_FILENAME
    state = _load_loop_state(state_file)

    watcher = LoopWatch(state)
    watch_ev = WatchEvent.from_mapping(event)
    res = watcher.observe(watch_ev)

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
