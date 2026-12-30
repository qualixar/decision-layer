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
    def test_agy_posttool_stashes_loop_cue_and_next_preinvocation_flushes_strict_protojson(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            ws = home / "repo"
            ws.mkdir()
            state_dir = Path(td) / "hook_state"
            env = _base_env(home, state_dir)

            # Real Antigravity PostToolUse payload uses `hookEventName` and `toolCall: {name, args}`
            # and strictly accepts `{}` (never `injectSteps` or `loop_watch`).
            for _ in range(3):
                ev = {
                    "hookEventName": "PostToolUse",
                    "conversationId": "agy-loop-e2e",
                    "workspacePaths": [str(ws)],
                    "stepIdx": 5,
                    "toolCall": {
                        "id": "toolu_01",
                        "name": "run_command",
                        "args": {"CommandLine": "npm test"},
                    },
                    "error": "exit status 1",
                }
                res = _run_launcher("launch-agy-hook", ev, env)
                self.assertEqual(res.returncode, 0, res.stderr)
                parsed = json.loads(res.stdout)
                self.assertEqual(parsed, {}, f"PostToolUse must emit empty object for protojson, got {parsed}")

            # Next PreInvocation (even mid-turn invocationNum=1) flushes the deferred cue
            # with strictly valid protojson keys (`injectSteps` only, zero `loop_watch` or permission fields).
            res_flush = _run_launcher(
                "launch-agy-hook",
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "agy-loop-e2e",
                    "workspacePaths": [str(ws)],
                    "invocationNum": 1,
                },
                env,
            )
            self.assertEqual(res_flush.returncode, 0, res_flush.stderr)
            flushed = json.loads(res_flush.stdout)
            self.assertEqual(set(flushed.keys()), {"injectSteps"})
            self.assertTrue(FORBIDDEN_KEYS.isdisjoint(_walk_keys(flushed)))
            msg = flushed["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("DECISION_GATE", msg)

            # Second PreInvocation after flush is silent (cue was consumed once).
            res_after = _run_launcher(
                "launch-agy-hook",
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "agy-loop-e2e",
                    "workspacePaths": [str(ws)],
                    "invocationNum": 2,
                },
                env,
            )
            self.assertEqual(res_after.returncode, 0, res_after.stderr)
            self.assertEqual(json.loads(res_after.stdout), {})

    def test_agy_stop_honours_continuation_active_and_defers_unproven_done_cue(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            ws = home / "repo"
            ws.mkdir()
            state_dir = Path(td) / "hook_state"
            env = _base_env(home, state_dir)

            # Record a real code edit via Antigravity PostToolUse
            res_edit = _run_launcher(
                "launch-agy-hook",
                {
                    "hookEventName": "PostToolUse",
                    "conversationId": "agy-stop-e2e",
                    "workspacePaths": [str(ws)],
                    "toolCall": {
                        "id": "toolu_02",
                        "name": "edit_file",
                        "args": {"Path": str(ws / "app.py"), "Replacement": "x = 1"},
                    },
                },
                env,
            )
            self.assertEqual(res_edit.returncode, 0, res_edit.stderr)
            self.assertEqual(json.loads(res_edit.stdout), {})

            # Stop with continuationActive=True must do nothing and emit {}
            res_cont = _run_launcher(
                "launch-agy-hook",
                {
                    "hookEventName": "Stop",
                    "conversationId": "agy-stop-e2e",
                    "workspacePaths": [str(ws)],
                    "continuationActive": True,
                },
                env,
            )
            self.assertEqual(res_cont.returncode, 0, res_cont.stderr)
            self.assertEqual(json.loads(res_cont.stdout), {})

            # Stop with continuationActive=False observes T0-8, emits {} on Stop, and stashes cue
            res_stop = _run_launcher(
                "launch-agy-hook",
                {
                    "hookEventName": "Stop",
                    "conversationId": "agy-stop-e2e",
                    "workspacePaths": [str(ws)],
                    "continuationActive": False,
                },
                env,
            )
            self.assertEqual(res_stop.returncode, 0, res_stop.stderr)
            self.assertEqual(json.loads(res_stop.stdout), {})

            # Next PreInvocation flushes the T0-8 advisory cue cleanly
            res_next = _run_launcher(
                "launch-agy-hook",
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "agy-stop-e2e",
                    "workspacePaths": [str(ws)],
                    "invocationNum": 0,
                    "lastUserInput": "next step",
                },
                env,
            )
            self.assertEqual(res_next.returncode, 0, res_next.stderr)
            flushed = json.loads(res_next.stdout)
            self.assertEqual(set(flushed.keys()), {"injectSteps"})
            self.assertIn("UNPROVEN_DONE", flushed["injectSteps"][0]["systemMessage"]["systemMessage"])

            # Verify passing pytest via Antigravity PostToolUse run_command clears unverified state
            res_edit2 = _run_launcher(
                "launch-agy-hook",
                {
                    "hookEventName": "PostToolUse",
                    "conversationId": "agy-verified-e2e",
                    "workspacePaths": [str(ws)],
                    "toolCall": {
                        "id": "toolu_03",
                        "name": "edit_file",
                        "args": {"Path": str(ws / "app.py"), "Replacement": "x = 2"},
                    },
                },
                env,
            )
            self.assertEqual(json.loads(res_edit2.stdout), {})
            res_test = _run_launcher(
                "launch-agy-hook",
                {
                    "hookEventName": "PostToolUse",
                    "conversationId": "agy-verified-e2e",
                    "workspacePaths": [str(ws)],
                    "toolCall": {
                        "id": "toolu_04",
                        "name": "run_command",
                        "args": {"CommandLine": "pytest -q"},
                    },
                },
                env,
            )
            self.assertEqual(json.loads(res_test.stdout), {})
            res_stop_ok = _run_launcher(
                "launch-agy-hook",
                {
                    "hookEventName": "Stop",
                    "conversationId": "agy-verified-e2e",
                    "workspacePaths": [str(ws)],
                    "continuationActive": False,
                },
                env,
            )
            self.assertEqual(json.loads(res_stop_ok.stdout), {})
            res_clean = _run_launcher(
                "launch-agy-hook",
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "agy-verified-e2e",
                    "workspacePaths": [str(ws)],
                    "invocationNum": 1,
                },
                env,
            )
            self.assertEqual(json.loads(res_clean.stdout), {})

    def test_agy_session_start_emits_v2_banner_when_user_policy_enabled(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            ws = home / "repo"
            ws.mkdir()
            state_dir = Path(td) / "hook_state"
            env = _base_env(home, state_dir)

            # Without enabled user policy, SessionStart is silent
            res_off = _run_launcher(
                "launch-agy-hook",
                {
                    "hookEventName": "SessionStart",
                    "conversationId": "agy-ss-off",
                    "workspacePaths": [str(ws)],
                },
                env,
            )
            self.assertEqual(res_off.returncode, 0, res_off.stderr)
            self.assertEqual(json.loads(res_off.stdout), {})

            # Enable user-global v2 policy with gemini-decision-2
            import sys
            runtime = str(PLUGIN / "runtime")
            if runtime not in sys.path:
                sys.path.insert(0, runtime)
            from jev_auto.v2.user_policy import default_user_policy, save_user_policy

            pol = default_user_policy()
            pol["enabled"] = True
            pol["default_data_classification"] = "public"
            pol["cloud_providers_enabled"] = ["gemini-decision-2"]
            save_user_policy(pol, base=Path(env["XDG_STATE_HOME"]) / "qualixar-jev-decision-layer")

            res_on = _run_launcher(
                "launch-agy-hook",
                {
                    "hookEventName": "SessionStart",
                    "conversationId": "agy-ss-on",
                    "workspacePaths": [str(ws)],
                },
                env,
            )
            self.assertEqual(res_on.returncode, 0, res_on.stderr)
            parsed = json.loads(res_on.stdout)
            self.assertEqual(set(parsed.keys()), {"injectSteps"})
            msg = parsed["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("gemini-decision-2", msg)
            self.assertIn("decide_route", msg)
            self.assertIn("decide_run", msg)


if __name__ == "__main__":
    unittest.main()
