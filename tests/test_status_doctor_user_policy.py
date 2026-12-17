"""`jev status` and `jev doctor` report coverage by the v2 user-global policy.

Regression for 2026-12-17: with the v2 user policy enabled and active in every
host, both commands still answered from the v1 per-folder grant only and said
`enrolled: false` / NOT_ENROLLED, sending agents to re-enrol a folder the hooks
already covered.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
sys.path.insert(0, str(RUNTIME))

import jev_auto.cli as cli  # noqa: E402
import jev_auto.doctor as doctor  # noqa: E402
from jev_auto.v2.user_policy import default_user_policy, save_user_policy  # noqa: E402


def _status(workspace: Path) -> dict:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cli.main(["status", "--workspace", str(workspace)])
    assert rc == 0, err.getvalue()
    return json.loads(out.getvalue())


class UserPolicyCoverageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        root = Path(self._dir.name)
        self.state = root / "state"
        self.workspace = root / "project"
        self.workspace.mkdir()
        self._env = patch.dict(os.environ, {"XDG_STATE_HOME": str(self.state)})
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()
        self._dir.cleanup()

    def _save(self, **changes) -> None:
        policy = default_user_policy()
        policy.update(enabled=True, cloud_providers_enabled=["gemini-decision-2", "laya-mlx"],
                      default_data_classification="internal-minimized")
        policy.update(changes)
        save_user_policy(policy, self.state / "qualixar-jev-decision-layer")

    def test_status_reports_user_policy_coverage(self) -> None:
        self._save()
        body = _status(self.workspace)
        self.assertEqual(body["enrolled"], True)
        self.assertEqual(body["enrollment_scope"], "user")
        self.assertEqual(body["policy_schema"], 2)
        self.assertEqual(body["providers"], ["gemini-decision-2", "laya-mlx"])
        self.assertEqual(body["default_data_classification"], "internal-minimized")

    def test_status_stays_false_when_user_policy_is_disabled(self) -> None:
        self._save(enabled=False)
        self.assertEqual(_status(self.workspace), {"enrolled": False})

    def test_status_stays_false_for_a_denied_path(self) -> None:
        self._save(deny_paths=[str(self.workspace)])
        self.assertEqual(_status(self.workspace), {"enrolled": False, "user_policy": "USER_POLICY_PATH_DENIED"})

    def test_doctor_passes_the_policy_check_under_user_policy(self) -> None:
        self._save()
        check, document = doctor._policy(self.workspace)
        self.assertEqual(check["status"], "PASS")
        self.assertEqual(check["enrollment_scope"], "user")
        self.assertEqual(check["providers"], ["gemini-decision-2", "laya-mlx"])
        self.assertIsNone(document)
        result = doctor.diagnose(self.workspace, claude_policy=lambda: None)
        self.assertNotEqual(result["next_action"] and result["next_action"].get("reason"), "NOT_ENROLLED")

    def test_doctor_names_a_denied_path_instead_of_asking_to_enrol(self) -> None:
        self._save(deny_paths=[str(self.workspace)])
        check, _document = doctor._policy(self.workspace)
        self.assertEqual(check, {"id": "workspace_policy", "status": "ACTION_REQUIRED",
                                 "code": "USER_POLICY_PATH_DENIED"})

    def test_doctor_without_any_policy_still_asks_to_enrol(self) -> None:
        check, _document = doctor._policy(self.workspace)
        self.assertEqual(check, {"id": "workspace_policy", "status": "ACTION_REQUIRED", "code": "NOT_ENROLLED"})

    def test_a_folder_with_its_own_grant_is_not_reported_as_user_policy(self) -> None:
        """A v1 per-folder grant wins over the user policy, so it is not 'user' coverage."""
        own_grant = {"scope": "exact", "policy": {"provider": "typesafe"}, "workspace": self.workspace}
        with patch("jev_auto.v2.user_policy.resolve_effective_policy", return_value=own_grant):
            self.assertEqual(doctor.user_policy_coverage(self.workspace), (None, None))


if __name__ == "__main__":
    unittest.main()
