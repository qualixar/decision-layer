"""Regression tests for auto-skill discovery, front-door intake router, and v2 global hooks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto import claude_hook, codex_hook_v2  # noqa: E402
from jev_auto.v2 import agy_hook_v2, mcp_v2, skill_discovery  # noqa: E402
from jev_auto.v2.schema import compile_frozen_pack  # noqa: E402
from jev_auto.v2.user_policy import default_user_policy, save_user_policy  # noqa: E402


class FrontDoorAndSkillDiscoveryTests(unittest.TestCase):
    def test_builtin_request_intake_router_compiles_in_green_envelope(self):
        cat = mcp_v2.load_v2_catalog_and_overlays(
            overlay_dir=mcp_v2.default_catalog_v2_path().parent / "__none__"
        )
        self.assertIn("engineering.request-intake-router", cat)
        compiled = compile_frozen_pack(cat["engineering.request-intake-router"], check_code="a1b2c3")
        self.assertTrue(compiled["envelope"]["in_green_envelope"])

    def test_detect_front_door_intent_respects_public_vs_private_overlays(self):
        with tempfile.TemporaryDirectory() as td:
            empty_ov = Path(td) / "empty_overlays"
            empty_ov.mkdir()
            hit_pub = skill_discovery.detect_front_door_intent(
                "Please deploy and release v2.0.0 to PyPI and npm after checking tests",
                overlay_dir=empty_ov,
            )
            self.assertIsNotNone(hit_pub)
            self.assertEqual(hit_pub["lane"], "deployment_release")
            self.assertEqual(hit_pub["recipe"], "engineering.ship-readiness-gate")
            self.assertEqual(hit_pub["intake_recipe"], "engineering.request-intake-router")

            priv_ov = Path(td) / "priv_overlays"
            priv_ov.mkdir()
            (priv_ov / "dep.json").write_text(
                json.dumps({"id": "custom.deployment-and-release-guard"}), encoding="utf-8"
            )
            (priv_ov / "fd.json").write_text(
                json.dumps({"id": "custom.front-door-request-and-workflow-router"}), encoding="utf-8"
            )
            hit_priv = skill_discovery.detect_front_door_intent(
                "Please deploy and release v2.0.0 to PyPI and npm after checking tests",
                overlay_dir=priv_ov,
            )
            self.assertEqual(hit_priv["recipe"], "custom.deployment-and-release-guard")
            self.assertEqual(hit_priv["intake_recipe"], "custom.front-door-request-and-workflow-router")

    def test_discover_skill_candidates_via_custom_finder_cli(self):
        with tempfile.TemporaryDirectory() as td:
            finder = Path(td) / "fake_arsenal"
            finder.write_text(
                "#!/bin/sh\n"
                'printf \'[{"name":"docker-deploy","description":"Deploy containers safely"},{"name":"pytest-runner","description":"Run python tests"}]\'\n',
                encoding="utf-8",
            )
            finder.chmod(0o755)
            old_finder = os.environ.get("DECISION_LAYER_SKILL_FINDER")
            old_dis = os.environ.get("DECISION_LAYER_DISABLE_SKILL_DISCOVERY")
            try:
                os.environ["DECISION_LAYER_SKILL_FINDER"] = str(finder)
                os.environ.pop("DECISION_LAYER_DISABLE_SKILL_DISCOVERY", None)
                cands, src = skill_discovery.discover_skill_candidates("deploy docker service", limit=5)
                self.assertEqual(src, "local_finder")
                self.assertEqual([c["id"] for c in cands], ["docker-deploy", "pytest-runner"])
            finally:
                if old_finder is None:
                    os.environ.pop("DECISION_LAYER_SKILL_FINDER", None)
                else:
                    os.environ["DECISION_LAYER_SKILL_FINDER"] = old_finder
                if old_dis is not None:
                    os.environ["DECISION_LAYER_DISABLE_SKILL_DISCOVERY"] = old_dis

    def test_claude_codex_and_agy_hooks_honor_v2_user_global_policy_and_emit_front_door_hint(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            ws = home / "any-project"
            ws.mkdir()
            xdg_state = home / ".local" / "state"
            pol = default_user_policy()
            pol["enabled"] = True
            pol["default_data_classification"] = "internal-minimized"
            pol["cloud_providers_enabled"] = ["gemini-decision-2", "laya-mlx"]
            old_env = {k: os.environ.get(k) for k in ("HOME", "XDG_STATE_HOME", "XDG_CONFIG_HOME")}
            try:
                os.environ["HOME"] = str(home)
                os.environ["XDG_STATE_HOME"] = str(xdg_state)
                os.environ["XDG_CONFIG_HOME"] = str(home / ".config")
                save_user_policy(pol)

                # Claude Code SessionStart + UserPromptSubmit
                out_cc = claude_hook.handle(
                    {
                        "hook_event_name": "UserPromptSubmit",
                        "cwd": str(ws),
                        "prompt": "Create a 9:16 instagram reel video with blender 3d and captions",
                    }
                )
                self.assertIn("Qualixar Decision Layer v2 active globally", out_cc)
                self.assertNotIn("WORKSPACE_NOT_ENROLLED", out_cc)
                self.assertIn("lane=video_production", out_cc)

                # Codex UserPromptSubmit
                out_cx = codex_hook_v2.handle(
                    {
                        "hook_event_name": "UserPromptSubmit",
                        "cwd": str(ws),
                        "prompt": "Deploy and release package v2.0.0 to PyPI and npm",
                    }
                )
                self.assertIsInstance(out_cx, dict)
                ctx_cx = out_cx["hookSpecificOutput"]["additionalContext"]
                self.assertIn("Qualixar Decision Layer v2 active globally", ctx_cx)
                self.assertIn("lane=deployment_release", ctx_cx)

                # Antigravity PreInvocation
                out_ag = agy_hook_v2.handle_pre_invocation(
                    {
                        "invocationNum": 0,
                        "conversationId": "c-frontdoor",
                        "initialNumSteps": 0,
                        "workspacePaths": [str(ws)],
                        "lastUserInput": "Analyze YouTube analytics retention cliff and monetization sprint",
                    }
                )
                msg_ag = out_ag["injectSteps"][0]["systemMessage"]["systemMessage"]
                self.assertIn("lane=youtube_analytics", msg_ag)
                self.assertLessEqual(len(msg_ag), agy_hook_v2.MAX_MESSAGE_CHARS)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_explicit_allowed_roots_still_enforces_f007(self):
        with tempfile.TemporaryDirectory() as td:
            root_a = Path(td) / "a"
            root_b = Path(td) / "b"
            root_a.mkdir()
            root_b.mkdir()
            with self.assertRaises(Exception) as ctx:
                mcp_v2.dispatch_v2(
                    "decide_route",
                    {
                        "need": "run tests",
                        "candidates": [{"id": "pytest", "description": "run unit tests"}],
                        "workspace_path": str(root_b),
                    },
                    allowed_roots=[root_a],
                )
            self.assertIn("WORKSPACE_OUTSIDE_HOST_ROOTS", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
