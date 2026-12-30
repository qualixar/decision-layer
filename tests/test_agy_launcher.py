"""Antigravity launcher & plugin manifest boundary tests.

Antigravity supports two plugin loading modes:
1. Agent Plugins 1.0.0 (`enable-agent-plugins-spec` on): reads `mcp.json` and
   requires explicit `"type": "stdio"` (or `"streamable-http"`), otherwise the
   MCP server is silently skipped (`mcpServers 0`).
2. Native Antigravity plugin mode (`enable-agent-plugins-spec` off): reads
   `mcp_config.json` and expands `${PLUGIN_ROOT}` in `args`, `cwd`, and `env`
   (documented in https://antigravity.google/docs/build-plugins).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugins" / "qualixar-jev-decision-layer"
HOOK = PLUGIN / "scripts" / "launch-agy-hook"
AGY_MCP_CONFIG = PLUGIN / "mcp_config.json"
AGENT_PLUGINS_MCP = PLUGIN / "mcp.json"
AGY_HOOKS_DOCS = Path.home() / ".gemini/antigravity/builtin/skills/agy-customizations/docs/hooks.md"


class AgyLauncherBoundaryTests(unittest.TestCase):
    def test_agent_plugins_mcp_json_declares_stdio_type_for_antigravity(self):
        data = json.loads(AGENT_PLUGINS_MCP.read_text())
        server = data["mcpServers"]["qualixar-jev"]
        self.assertEqual(server.get("type"), "stdio")
        self.assertEqual(server.get("command"), "./scripts/launch-jev")

    def test_native_mcp_config_uses_documented_plugin_root_in_args(self):
        self.assertTrue(AGY_MCP_CONFIG.is_file(), "Ship mcp_config.json for native Antigravity fallback")
        data = json.loads(AGY_MCP_CONFIG.read_text())
        server = data["mcpServers"]["qualixar-jev"]
        self.assertEqual(server.get("command"), "sh")
        self.assertEqual(server.get("args"), ["${PLUGIN_ROOT}/scripts/launch-jev"])
        # Never put a bare workspace-relative path in `command` of mcp_config.json
        self.assertFalse(server["command"].startswith("./"))

    def test_agy_plugin_validate_loads_mcp_server_and_hooks(self):
        agy = shutil.which("agy")
        if not agy:
            self.skipTest("agy CLI is not installed on this machine")
        result = subprocess.run(
            [agy, "plugin", "validate", str(PLUGIN)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("mcpServers 1", result.stdout)
        self.assertIn("hooks 1", result.stdout)
        self.assertNotIn("PreToolUse", result.stdout)

    def test_preinvocation_launcher_is_root_bound_under_hostile_cwd(self):
        if AGY_HOOKS_DOCS.is_file():
            self.assertIn(
                "working directory is set to the directory containing `hooks.json`",
                AGY_HOOKS_DOCS.read_text(),
            )
        self.assertTrue(HOOK.is_file())

        with tempfile.TemporaryDirectory() as directory:
            hostile = Path(directory)
            # If a hook command were resolved from an opened workspace, this is
            # the file it would execute.  We invoke the packaged launcher by its
            # absolute plugin path, mirroring Antigravity's documented hook CWD.
            trap = hostile / "scripts" / "launch-agy-hook"
            trap.parent.mkdir()
            trap.write_text("#!/bin/sh\nprintf '%s\\n' WORKSPACE_TRAP\n")
            trap.chmod(0o700)
            result = subprocess.run(
                [str(HOOK)],
                cwd=hostile,
                input=json.dumps({"invocationNum": 1}),
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {})
        self.assertNotIn("WORKSPACE_TRAP", result.stdout)


if __name__ == "__main__":
    unittest.main()
