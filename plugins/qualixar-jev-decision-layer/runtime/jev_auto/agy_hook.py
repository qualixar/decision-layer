"""Antigravity lifecycle hook adapter: strictly advisory, protojson-compliant.

Antigravity's documented hook wire contract:
- `SessionStart` / `PreInvocation`: accepts `{"injectSteps": [{"systemMessage": ...}]}`.
- `PostToolUse`: accepts `{}` only (never `injectSteps` or unknown keys).
- `Stop`: accepts `{}` to let the turn end normally (never `injectSteps` or unknown keys).
- `PreToolUse` is deliberately NOT registered (G-M7): it controls tool permissions.

Tier-0 LoopWatch runs on `PostToolUse` and `Stop`, persists any triggered advisory cue
atomically (0600) to the conversation's scratch state, and returns `{}`. The very next
`PreInvocation` (including mid-turn `invocationNum > 0`) flushes that cue via valid
`injectSteps` with zero extra top-level keys.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from .claude_hook import guidance
from .common import canonical, decode, workspace
from .settings import enrollment_binding, expired_grant

_ADVISORY = " Its answers are advisory and never replace native permissions or completion checks."


def _event_name(event: dict[str, Any]) -> str:
    val = (
        event.get("hookEventName")
        or event.get("hook_event_name")
        or event.get("eventName")
        or event.get("event_type")
        or ""
    )
    return str(val).strip()


def _is_loop_watch_event(event: dict[str, Any]) -> bool:
    ev_name = _event_name(event)
    if ev_name in ("PostToolUse", "Stop"):
        return True
    if ev_name in ("SessionStart", "PreInvocation"):
        return False
    if any(k in event for k in ("tool_name", "toolName", "toolInput", "tool_input", "event_type", "loopWatchEvent")):
        return True
    return False


def handle(event: Any, *, binding_loader: Callable[[Path], dict[str, Any]] = enrollment_binding) -> dict[str, Any]:
    if not isinstance(event, dict):
        return {}
    ev_name = _event_name(event)

    if ev_name == "SessionStart":
        try:
            from .v2.agy_hook_v2 import handle_session_start

            return handle_session_start(event)
        except Exception:
            return {}

    if _is_loop_watch_event(event):
        if ev_name == "Stop" and (event.get("continuationActive") is True or event.get("stop_hook_active") is True):
            return {}
        try:
            from .v2.agy_hook_v2 import handle_loop_event, write_pending_cue

            res = handle_loop_event(event)
            lw = res.get("loop_watch") if isinstance(res, dict) else None
            if isinstance(lw, dict) and lw.get("triggered") and isinstance(lw.get("cue"), str):
                write_pending_cue(event, lw["cue"])
        except Exception:
            pass
        # Antigravity PostToolUse and Stop protojson contracts reject injectSteps/loop_watch.
        return {}

    # PreInvocation: flush any deferred LoopWatch cue even on mid-turn tool loops (invocationNum > 0).
    pending_steps: list[dict[str, Any]] = []
    try:
        from .v2.agy_hook_v2 import consume_pending_cue

        cue = consume_pending_cue(event)
        if cue:
            pending_steps.append({"systemMessage": {"systemMessage": cue}})
    except Exception:
        pass

    if type(event.get("invocationNum")) is not int or event["invocationNum"] != 0:
        return {"injectSteps": pending_steps} if pending_steps else {}

    paths = event.get("workspacePaths")
    if not isinstance(paths, list) or not 1 <= len(paths) <= 16 or not isinstance(paths[0], str):
        return {"injectSteps": pending_steps} if pending_steps else {}

    try:
        path = workspace(paths[0])
        binding = binding_loader(path)
        if binding["policy"].get("enabled") is not True:
            return {"injectSteps": pending_steps} if pending_steps else {}
        # The short form carries the exact arguments; the full form is too
        # long for a one-step ephemeral message.
        hint = guidance("UserPromptSubmit", binding, path)
    except Exception as err:
        if str(err) == "WORKSPACE_NOT_ENROLLED" or (
            str(err) == "AUTO_DISABLED_OR_EXPIRED" and expired_grant(path) is not None
        ):
            try:
                from .v2.agy_hook_v2 import handle_pre_invocation

                v2_out = handle_pre_invocation(event)
                v2_steps = v2_out.get("injectSteps") if isinstance(v2_out, dict) else None
                combined = list(pending_steps) + (list(v2_steps) if isinstance(v2_steps, list) else [])
                return {"injectSteps": combined} if combined else {}
            except Exception:
                return {"injectSteps": pending_steps} if pending_steps else {}
        return {"injectSteps": pending_steps} if pending_steps else {}

    if hint:
        combined = list(pending_steps) + [{"ephemeralMessage": hint + _ADVISORY}]
        return {"injectSteps": combined}
    return {"injectSteps": pending_steps} if pending_steps else {}


def main() -> None:
    try:
        raw = sys.stdin.buffer.read(65_537)
        result = handle(decode(raw, 65_536)) if len(raw) <= 65_536 else {}
    except Exception:
        result = {}
    sys.stdout.write(canonical(result).decode("ascii") + "\n")


if __name__ == "__main__":
    main()
