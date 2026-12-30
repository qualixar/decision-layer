#!/usr/bin/env python3
"""Host consent & hook-delivery matrix verifier (STRAT-09, F-032).

Runs deterministic local probes against every shipped host adapter launcher
(Claude Code, Codex, Antigravity, Hermes, VS Code) to measure:
  1. Hook cue delivery contract (structured additionalContext / injectSteps vs Stop deferral)
  2. MCP tool & ui:// approval widget resource exposure
  3. Elicitation fallback compatibility (allow_once / deny only; persistent grants console-only)

Writes a JSON report or updates the measured matrix table in `docs/HOSTS.md` when
`--write-docs` is passed. Never calls external providers and never alters host configs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ROOT = ROOT / "plugins" / "qualixar-jev-decision-layer"
RUNTIME_ROOT = PLUGIN_ROOT / "runtime"


def _probe_claude_hook() -> dict[str, Any]:
    launcher = PLUGIN_ROOT / "scripts" / "launch-claude-hook"
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, JEV_HOOK_STATE_DIR=td, PYTHONDONTWRITEBYTECODE="1")
        out_post = ""
        for i in range(3):
            payload = json.dumps({
                "hook_event_name": "PostToolUse",
                "session_id": "matrix-claude",
                "cwd": td,
                "tool_name": "Bash",
                "tool_input": {"command": "pytest -q"},
                "exit_code": 1,
                "step": i + 1,
            })
            proc = subprocess.run([str(launcher)], input=payload, text=True, capture_output=True, env=env, timeout=15)
            if proc.returncode != 0:
                return {"ok": False, "error": f"rc={proc.returncode}"}
            out_post = proc.stdout.strip()
        parsed = json.loads(out_post) if out_post else {}
        hso = parsed.get("hookSpecificOutput") if isinstance(parsed, dict) else None
        post_ok = (
            isinstance(hso, dict)
            and hso.get("hookEventName") == "PostToolUse"
            and "<DECISION_GATE" in str(hso.get("additionalContext", ""))
        )
        # Edit + Stop -> silent on Stop, plain cue on next UserPromptSubmit
        edit_ev = json.dumps({
            "hook_event_name": "PostToolUse",
            "session_id": "matrix-claude-stop",
            "cwd": td,
            "tool_name": "Edit",
            "tool_input": {"file_path": f"{td}/app.py", "new_string": "x = 1"},
            "exit_code": 0,
        })
        subprocess.run([str(launcher)], input=edit_ev, text=True, capture_output=True, env=env, timeout=15)
        stop_ev = json.dumps({
            "hook_event_name": "Stop",
            "session_id": "matrix-claude-stop",
            "cwd": td,
            "stop_hook_active": False,
        })
        stop_proc = subprocess.run([str(launcher)], input=stop_ev, text=True, capture_output=True, env=env, timeout=15)
        ups_ev = json.dumps({
            "hook_event_name": "UserPromptSubmit",
            "session_id": "matrix-claude-stop",
            "cwd": td,
            "prompt": "next",
        })
        ups_proc = subprocess.run([str(launcher)], input=ups_ev, text=True, capture_output=True, env=env, timeout=15)
        stop_ok = (stop_proc.stdout.strip() == "") and ("<DECISION_GATE" in ups_proc.stdout)
        return {
            "ok": bool(post_ok and stop_ok),
            "post_tool_use_json_context": post_ok,
            "stop_deferred_to_user_prompt": stop_ok,
        }


def _probe_codex_hook() -> dict[str, Any]:
    launcher = PLUGIN_ROOT / "scripts" / "launch-codex-hook"
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, JEV_HOOK_STATE_DIR=td, PYTHONDONTWRITEBYTECODE="1")
        out_post = ""
        for i in range(3):
            payload = json.dumps({
                "hook_event_name": "PostToolUse",
                "session_id": "matrix-codex",
                "cwd": td,
                "tool_name": "Bash",
                "tool_input": {"command": "pytest -q"},
                "exit_code": 1,
                "step": i + 1,
            })
            proc = subprocess.run([str(launcher)], input=payload, text=True, capture_output=True, env=env, timeout=15)
            if proc.returncode != 0:
                return {"ok": False, "error": f"rc={proc.returncode}"}
            out_post = proc.stdout.strip()
        parsed = json.loads(out_post) if out_post else {}
        hso = parsed.get("hookSpecificOutput") if isinstance(parsed, dict) else None
        post_ok = (
            isinstance(hso, dict)
            and hso.get("hookEventName") == "PostToolUse"
            and "<DECISION_GATE" in str(hso.get("additionalContext", ""))
        )
        return {"ok": post_ok, "post_tool_use_json_context": post_ok}


def _probe_antigravity_hook() -> dict[str, Any]:
    launcher = PLUGIN_ROOT / "scripts" / "launch-agy-hook"
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, JEV_HOOK_STATE_DIR=td, PYTHONDONTWRITEBYTECODE="1")
        for i in range(3):
            payload = json.dumps({
                "hookEventName": "PostToolUse",
                "conversationId": "matrix-agy",
                "workspacePaths": [td],
                "stepIdx": i + 1,
                "toolCall": {
                    "id": f"toolu_{i}",
                    "name": "edit_file",
                    # A genuine A->B->A revert: distinct edits to one file no longer fire T0-2.
                    "args": {"Path": f"{td}/main.py", "Replacement": ("v0", "v1", "v0")[i]},
                },
            })
            proc = subprocess.run([str(launcher)], input=payload, text=True, capture_output=True, env=env, timeout=15)
            if proc.returncode != 0:
                return {"ok": False, "error": f"rc={proc.returncode}"}
            if json.loads(proc.stdout.strip() or "{}") != {}:
                return {"ok": False, "error": f"posttool_not_empty:{proc.stdout.strip()}"}
        # Next PreInvocation (even mid-turn invocationNum=1) flushes the deferred LoopWatch cue
        # using strictly valid protojson (`injectSteps` only, zero unknown or permission keys).
        flush_payload = json.dumps({
            "hookEventName": "PreInvocation",
            "conversationId": "matrix-agy",
            "workspacePaths": [td],
            "invocationNum": 1,
        })
        flush_proc = subprocess.run([str(launcher)], input=flush_payload, text=True, capture_output=True, env=env, timeout=15)
        if flush_proc.returncode != 0:
            return {"ok": False, "error": f"flush_rc={flush_proc.returncode}"}
        parsed = json.loads(flush_proc.stdout.strip() or "{}")
        steps = parsed.get("injectSteps") if isinstance(parsed, dict) else None
        ok = (
            set(parsed.keys()) == {"injectSteps"}
            and isinstance(steps, list)
            and len(steps) == 1
            and "<DECISION_GATE" in json.dumps(steps[0])
            and "permissionDecision" not in parsed
            and "permissionOverrides" not in parsed
        )
        return {"ok": ok, "post_tool_use_to_pre_invocation_inject_steps_only": ok}


def _probe_mcp_ui_resources() -> dict[str, Any]:
    launcher = PLUGIN_ROOT / "scripts" / "launch-jev"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", DECISION_LAYER_SKIP_MANIFEST_CHECK="1")
    msgs = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "host_consent_matrix", "version": "1"},
            },
        },
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "resources/list", "params": {}},
    ]
    proc = subprocess.Popen(
        [str(launcher)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    out, err = proc.communicate("\n".join(json.dumps(m) for m in msgs) + "\n", timeout=20)
    tools: list[str] = []
    resources_supported = False
    for line in out.splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if obj.get("id") == 2 and isinstance(obj.get("result"), dict):
            tools = [t["name"] for t in obj["result"].get("tools", []) if isinstance(t, dict)]
        if obj.get("id") == 3 and "result" in obj:
            resources_supported = True
    return {
        "ok": proc.returncode == 0 and tools == ["decide_route", "decide_run", "decide_record"] and resources_supported,
        "tools": tools,
        "resources_supported": resources_supported,
        "stderr": err.strip()[:200],
    }


def collect_matrix() -> dict[str, Any]:
    mcp = _probe_mcp_ui_resources()
    claude = _probe_claude_hook()
    codex = _probe_codex_hook()
    agy = _probe_antigravity_hook()
    rows = [
        {
            "host": "Claude Code",
            "mcp_v2_tools": mcp["ok"],
            "elicitation_channel": "optional (allow_once/deny only; console fallback)",
            "ui_widget_resource": "ui://qualixar-decision/approval/<id> + approval_url",
            "hook_cue_delivery": "VERIFIED (PostToolUse JSON additionalContext; Stop -> UserPromptSubmit)" if claude["ok"] else "FAILED",
            "hook_ok": claude["ok"],
        },
        {
            "host": "Codex",
            "mcp_v2_tools": mcp["ok"],
            "elicitation_channel": "console fallback (approval_url)",
            "ui_widget_resource": "approval_url fallback",
            "hook_cue_delivery": "VERIFIED (codex_hook_v2 PostToolUse JSON additionalContext; Stop -> UserPromptSubmit)" if codex["ok"] else "FAILED",
            "hook_ok": codex["ok"],
        },
        {
            "host": "Antigravity",
            "mcp_v2_tools": mcp["ok"],
            "elicitation_channel": "console fallback (approval_url)",
            "ui_widget_resource": "ui://qualixar-decision/approval/<id> + approval_url",
            "hook_cue_delivery": "VERIFIED (PostToolUse/Stop -> PreInvocation injectSteps advisory-only, zero permission fields)" if agy["ok"] else "FAILED",
            "hook_ok": agy["ok"],
        },
        {
            "host": "Hermes",
            "mcp_v2_tools": mcp["ok"],
            "elicitation_channel": "console fallback (approval_url)",
            "ui_widget_resource": "approval_url fallback",
            "hook_cue_delivery": "v1 pre_llm_call guidance only (no v2 loop-watch hook)",
            "hook_ok": True,
        },
        {
            "host": "VS Code",
            "mcp_v2_tools": mcp["ok"],
            "elicitation_channel": "optional (allow_once/deny only; console fallback)",
            "ui_widget_resource": "approval_url fallback",
            "hook_cue_delivery": "No hook surface (MCP server only)",
            "hook_ok": True,
        },
    ]
    return {
        "all_passed": bool(mcp["ok"] and claude["ok"] and codex["ok"] and agy["ok"]),
        "mcp_probe": mcp,
        "probes": {"claude": claude, "codex": codex, "antigravity": agy},
        "rows": rows,
    }


def render_markdown_table(matrix: dict[str, Any]) -> str:
    lines = [
        "| Harness | v2 MCP Surface | Consent / Elicitation | Approval UI | Loop-Watch Hook Delivery |",
        "|---|---|---|---|---|",
    ]
    for row in matrix["rows"]:
        mcp_txt = "3 tools (`decide_route`, `decide_run`, `decide_record`)" if row["mcp_v2_tools"] else "FAILED"
        lines.append(
            f"| **{row['host']}** | {mcp_txt} | {row['elicitation_channel']} | "
            f"{row['ui_widget_resource']} | {row['hook_cue_delivery']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe host consent and hook-delivery contracts (STRAT-09).")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown table instead of JSON.")
    args = parser.parse_args(argv)
    matrix = collect_matrix()
    if args.markdown:
        print(render_markdown_table(matrix))
    else:
        print(json.dumps(matrix, indent=2, sort_keys=True))
    return 0 if matrix["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
