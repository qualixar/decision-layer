"""Codex v2 hook adapter: preserves v1 advisory hooks and adds Tier-0 LoopWatch (F-032).

Strict advisory contract:
- Never exits 2, never blocks tool execution, never alters host permissions.
- `PostToolUse`: runs Tier-0 LoopWatch and emits Codex `hookSpecificOutput.additionalContext`
  when a structural loop predicate fires (merging cleanly with v1 sieve context if present).
- `Stop`: honours `stop_hook_active`, persists any triggered cue to `pending_codex_cue.txt`
  (0600), and emits nothing on `Stop` (never forces continuation).
- `UserPromptSubmit`: consumes any pending cue and includes it in `additionalContext`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from .common import decode, home_root as _home_root
from .hooks import handle as v1_handle


def _pending_cue_path(event: dict[str, Any]) -> Path:
    env_dir = os.environ.get("JEV_HOOK_STATE_DIR", "").strip()
    root = Path(env_dir) if (env_dir and "\x00" not in env_dir) else (_home_root() / "hook_watch")
    sess = str(
        event.get("session_id")
        or event.get("sessionId")
        or event.get("turn_id")
        or event.get("cwd")
        or "default"
    )
    key = hashlib.sha256(sess.encode("utf-8", errors="replace")).hexdigest()[:16]
    return root / key / "pending_codex_cue.txt"


def _write_pending_cue(event: dict[str, Any], cue: str) -> None:
    target = _pending_cue_path(event)
    fd = -1
    tmp = ""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".codex-cue-", dir=str(target.parent))
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = -1
            fh.write(cue.strip() + "\n")
            fh.flush()
        os.replace(tmp, target)
        tmp = ""
    except OSError:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _consume_pending_cue(event: dict[str, Any]) -> str:
    target = _pending_cue_path(event)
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


def handle(event: Any, base: Path | None = None, caller: Any = None, starter: Any = None) -> dict[str, Any] | None:
    if not isinstance(event, dict):
        return None
    name = event.get("hook_event_name")

    if name == "Stop":
        if event.get("stop_hook_active") is True:
            return None
        try:
            from .v2.agy_hook_v2 import handle_loop_event
            res = handle_loop_event(event, base=base)
            lw = res.get("loop_watch") if isinstance(res, dict) else None
            if isinstance(lw, dict) and lw.get("triggered") and isinstance(lw.get("cue"), str):
                _write_pending_cue(event, lw["cue"])
        except Exception:
            pass
        return None

    v1_res = v1_handle(event, base=base, caller=caller, starter=starter)

    if name == "PostToolUse":
        cue = ""
        try:
            from .v2.agy_hook_v2 import handle_loop_event
            res = handle_loop_event(event, base=base)
            lw = res.get("loop_watch") if isinstance(res, dict) else None
            if isinstance(lw, dict) and lw.get("triggered") and isinstance(lw.get("cue"), str):
                cue = lw["cue"]
        except Exception:
            cue = ""
        if cue:
            if isinstance(v1_res, dict):
                hso = v1_res.get("hookSpecificOutput")
                if isinstance(hso, dict) and isinstance(hso.get("additionalContext"), str):
                    return {
                        "hookSpecificOutput": {
                            "hookEventName": "PostToolUse",
                            "additionalContext": f"{cue}\n{hso['additionalContext']}",
                        }
                    }
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUse",
                    "additionalContext": cue,
                }
            }
        return v1_res

    if name in ("SessionStart", "UserPromptSubmit"):
        pending = _consume_pending_cue(event) if name == "UserPromptSubmit" else ""
        v2_note = ""
        try:
            from .v2.user_policy import resolve_effective_policy

            raw_cwd = event.get("cwd") if isinstance(event.get("cwd"), str) else None
            binding = resolve_effective_policy(raw_cwd, base=base)
            pol = binding.get("policy") if isinstance(binding, dict) else None
            if binding.get("scope") == "user" and isinstance(pol, dict) and pol.get("enabled") is True:
                cls = str(pol.get("default_data_classification", "restricted"))
                egress = str(pol.get("media_egress", "ask"))
                provs = pol.get("cloud_providers_enabled", [])
                prov_text = ",".join(str(p) for p in provs[:4]) if isinstance(provs, list) and provs else "local-only"
                hint = ""
                prompt_text = ""
                for field in ("prompt", "user_prompt", "userPrompt", "lastUserInput"):
                    val = event.get(field)
                    if isinstance(val, str) and val.strip():
                        prompt_text = val.strip()
                        break
                if prompt_text:
                    from .v2.skill_discovery import detect_front_door_intent

                    intent = detect_front_door_intent(prompt_text, overlay_dir=pol.get("overlay_packs_dir"))
                    if intent is not None:
                        hint = (
                            f" Front-door lane={intent['lane']}: consider decide_run(recipe={json.dumps(intent['recipe'])}) "
                            "or decide_route(need=...) (auto-discovers local skills)."
                        )
                v2_note = (
                    f"Qualixar Decision Layer v2 active globally (scope=user, classification={cls}, "
                    f"media_egress={egress}, providers={prov_text}). Use decide_route, decide_run, decide_record.{hint} "
                    "Strictly advisory; never replaces native permissions or completion checks."
                )
        except Exception:
            v2_note = ""

        parts = [p for p in (pending, v2_note) if p]
        if isinstance(v1_res, dict):
            hso = v1_res.get("hookSpecificOutput")
            if isinstance(hso, dict) and isinstance(hso.get("additionalContext"), str) and hso["additionalContext"].strip():
                parts.append(hso["additionalContext"].strip())
        if parts:
            return {
                "hookSpecificOutput": {
                    "hookEventName": name,
                    "additionalContext": "\n".join(parts),
                }
            }

    return v1_res


def main() -> None:
    try:
        event = decode(sys.stdin.buffer.read(512_001))
        result = handle(event)
        if result is not None:
            print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    except Exception:
        pass


if __name__ == "__main__":
    main()
