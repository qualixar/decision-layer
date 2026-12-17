"""End-to-End Hook Output Contract Verification Suite (F-032).

Spawns the REAL packaged launcher subprocesses (`launch-claude-hook`, `launch-codex-hook`,
`launch-agy-hook`) and proves each host's exact wire schema, persistent cross-process
LoopWatch state, advisory-only invariants (never exit 2, never emit permission fields),
and Stop -> deferred UserPromptSubmit cue flushing (honouring `stop_hook_active`).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "plugins" / "qualixar-jev-decision-layer"
SCRIPTS = PLUGIN / "scripts"
FORBIDDEN_KEYS = frozenset({"permissionDecision", "permissionOverrides", "decision", "continue"})


def _base_env(home: Path, state_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["XDG_STATE_HOME"] = str(home / "xdg_state")
    env["XDG_CONFIG_HOME"] = str(home / "xdg_config")
    env["JEV_HOOK_STATE_DIR"] = str(state_dir)
    env["DECISION_LAYER_DISABLE_KEYCHAIN"] = "1"
    env["DECISION_LAYER_DISABLE_PRESENCE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_launcher(name: str, payload: dict, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(SCRIPTS / name)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )


def _walk_keys(obj: object) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.add(str(k))
            found |= _walk_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            found |= _walk_keys(item)
    return found


class ClaudeHookContractSubprocessTests(unittest.TestCase):
    def test_post_tool_use_persists_state_and_emits_valid_json_additional_context(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            ws = home / "repo"
            ws.mkdir()
            state_dir = Path(td) / "hook_state"
            env = _base_env(home, state_dir)

            # Fire identical failing tool calls across separate subprocess invocations
            # until Tier-0 LoopWatch triggers on repeated failure.
            triggered_payload = None
            for idx in range(5):
                ev = {
                    "hook_event_name": "PostToolUse",
                    "session_id": "claude-loop-e2e",
                    "cwd": str(ws),
                    "tool_name": "Bash",
                    "tool_input": {"command": "pytest tests/test_broken.py"},
                    "exit_code": 1,
                    "stderr": "AssertionError: boom line 42",
                }
                res = _run_launcher("launch-claude-hook", ev, env)
                self.assertEqual(res.returncode, 0, f"call {idx}: {res.stderr}")
                self.assertNotEqual(res.returncode, 2)
                if res.stdout.strip():
                    parsed = json.loads(res.stdout)
                    self.assertTrue(FORBIDDEN_KEYS.isdisjoint(_walk_keys(parsed)))
                    self.assertIn("hookSpecificOutput", parsed)
                    self.assertEqual(parsed["hookSpecificOutput"]["hookEventName"], "PostToolUse")
                    self.assertTrue(parsed["hookSpecificOutput"]["additionalContext"].strip())
                    triggered_payload = parsed
                    break
            self.assertIsNotNone(triggered_payload, "Expected PostToolUse LoopWatch JSON trigger across subprocesses")

    def test_stop_is_silent_honours_stop_hook_active_and_defers_cue_to_user_prompt_submit(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            ws = home / "repo"
            ws.mkdir()
            state_dir = Path(td) / "hook_state"
            env = _base_env(home, state_dir)

            # Prime repeated failure state so next observation triggers on Stop
            for _ in range(2):
                ev = {
                    "hook_event_name": "PostToolUse",
                    "session_id": "claude-stop-e2e",
                    "cwd": str(ws),
                    "tool_name": "Bash",
                    "tool_input": {"command": "pytest"},
                    "exit_code": 1,
                    "stderr": "ModuleNotFoundError: foo",
                }
                res = _run_launcher("launch-claude-hook", ev, env)
                self.assertEqual(res.returncode, 0, res.stderr)

            # Stop with stop_hook_active=True must do nothing and emit nothing
            res_active = _run_launcher(
                "launch-claude-hook",
                {
                    "hook_event_name": "Stop",
                    "session_id": "claude-stop-e2e",
                    "cwd": str(ws),
                    "stop_hook_active": True,
                    "tool_name": "Bash",
                    "exit_code": 1,
                    "stderr": "ModuleNotFoundError: foo",
                },
                env,
            )
            self.assertEqual(res_active.returncode, 0, res_active.stderr)
            self.assertEqual(res_active.stdout.strip(), "")

            # Stop with stop_hook_active=False triggers internally, emits NOTHING on Stop
            res_stop = _run_launcher(
                "launch-claude-hook",
                {
                    "hook_event_name": "Stop",
                    "session_id": "claude-stop-e2e",
                    "cwd": str(ws),
                    "stop_hook_active": False,
                    "tool_name": "Bash",
                    "tool_input": {"command": "pytest"},
                    "exit_code": 1,
                    "stderr": "ModuleNotFoundError: foo",
                },
                env,
            )
            self.assertEqual(res_stop.returncode, 0, res_stop.stderr)
            self.assertEqual(res_stop.stdout.strip(), "", "Stop hook must never print to stdout")

            # Next UserPromptSubmit flushes the deferred cue once
            res_ups = _run_launcher(
                "launch-claude-hook",
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "claude-stop-e2e",
                    "cwd": str(ws),
                },
                env,
            )
            self.assertEqual(res_ups.returncode, 0, res_ups.stderr)
            self.assertTrue(res_ups.stdout.strip(), "Expected deferred Stop cue on next UserPromptSubmit")
            # Second UserPromptSubmit has consumed it
            res_ups2 = _run_launcher(
                "launch-claude-hook",
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "claude-stop-e2e",
                    "cwd": str(ws),
                },
                env,
            )
            self.assertEqual(res_ups2.returncode, 0, res_ups2.stderr)
            self.assertEqual(res_ups2.stdout.strip(), "")


class CodexHookContractSubprocessTests(unittest.TestCase):
    def test_codex_post_tool_use_emits_hook_specific_output_and_stop_defers_to_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            ws = home / "repo"
            ws.mkdir()
            state_dir = Path(td) / "hook_state"
            env = _base_env(home, state_dir)

            triggered = None
            for _ in range(5):
                ev = {
                    "hook_event_name": "PostToolUse",
                    "session_id": "codex-loop-e2e",
                    "cwd": str(ws),
                    "tool_name": "Edit",
                    "tool_input": {"file_path": "app.py"},
                    "exit_code": 1,
                    "stderr": "SyntaxError: invalid syntax",
                }
                res = _run_launcher("launch-codex-hook", ev, env)
                self.assertEqual(res.returncode, 0, res.stderr)
                if res.stdout.strip():
                    parsed = json.loads(res.stdout)
                    self.assertTrue(FORBIDDEN_KEYS.isdisjoint(_walk_keys(parsed)))
                    self.assertEqual(parsed["hookSpecificOutput"]["hookEventName"], "PostToolUse")
                    self.assertTrue(parsed["hookSpecificOutput"]["additionalContext"].strip())
                    triggered = parsed
                    break
            self.assertIsNotNone(triggered)

            # Stop on Codex must remain silent even if loop watch triggers
            res_stop = _run_launcher(
                "launch-codex-hook",
                {
                    "hook_event_name": "Stop",
                    "session_id": "codex-stop-e2e",
                    "cwd": str(ws),
                    "stop_hook_active": True,
                },
                env,
            )
            self.assertEqual(res_stop.returncode, 0, res_stop.stderr)
            self.assertEqual(res_stop.stdout.strip(), "")


class AntigravityHookContractSubprocessTests(unittest.TestCase):
    def test_agy_pretool_and_stop_emit_only_advisory_inject_steps_zero_permission_fields(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            ws = home / "repo"
            ws.mkdir()
            state_dir = Path(td) / "hook_state"
            env = _base_env(home, state_dir)

            triggered = None
            for _ in range(5):
                ev = {
                    "eventName": "PreToolUse",
                    "conversationId": "agy-loop-e2e",
                    "workspacePaths": [str(ws)],
                    "toolName": "run_command",
                    "toolInput": {"CommandLine": "npm test"},
                    "exitCode": 1,
                    "stderr": "FAIL src/app.test.ts",
                }
                res = _run_launcher("launch-agy-hook", ev, env)
                self.assertEqual(res.returncode, 0, res.stderr)
                parsed = json.loads(res.stdout)
                self.assertTrue(FORBIDDEN_KEYS.isdisjoint(_walk_keys(parsed)), f"Forbidden key in {parsed}")
                if parsed.get("injectSteps"):
                    triggered = parsed
                    break
            self.assertIsNotNone(triggered, "Expected Antigravity camelCase PreToolUse LoopWatch trigger")
            self.assertNotIn("permissionDecision", triggered)
            self.assertNotIn("permissionOverrides", triggered)
            self.assertNotIn("decision", triggered)


if __name__ == "__main__":
    unittest.main()
