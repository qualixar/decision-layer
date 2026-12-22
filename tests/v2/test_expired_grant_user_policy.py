"""An expired folder grant must not switch off the user-wide policy.

Withdrawal is different: a revoked or refused folder, or one inside it, stays off.
The expired grant's data classification still holds, so the fallback never
loosens what the folder's own approval said.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto import doctor  # noqa: E402
from jev_auto.common import AutoError, state_dir, write_private  # noqa: E402
from jev_auto.settings import make_policy, revoke, save_policy_new  # noqa: E402
from jev_auto.v2.user_policy import (  # noqa: E402
    default_user_policy,
    effective_classification,
    resolve_effective_policy,
    save_user_policy,
)

OFF = "AUTO_DISABLED_OR_EXPIRED"


class ExpiredGrantUserPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, {"XDG_STATE_HOME": str(self.root / "state-home")})
        env.start()
        self.addCleanup(env.stop)
        self.parent = self.root / "parent"
        self.folder = self.parent / "project"
        for path in (self.parent, self.folder):
            path.mkdir()
            subprocess.run(["git", "-C", str(path), "init", "-q"], check=True, capture_output=True)

    def _user_policy(self, **changes) -> None:
        policy = {
            **default_user_policy(),
            "enabled": True,
            "default_data_classification": "public",
            "cloud_providers_enabled": ["gemini-decision-2"],
            **changes,
        }
        save_user_policy(policy)

    def _grant(self, path: Path, **changes) -> None:
        save_policy_new(path, make_policy(path, "typesafe"))
        self._rewrite(path, **changes)

    def _rewrite(self, path: Path, **changes) -> None:
        policy_file = state_dir(path) / "policy.json"
        write_private(policy_file, {**json.loads(policy_file.read_text()), **changes})

    def _assert_off(self, path: Path) -> None:
        with self.assertRaises(AutoError) as caught:
            resolve_effective_policy(path)
        self.assertEqual(str(caught.exception), OFF)

    def test_an_expired_folder_uses_the_user_policy(self) -> None:
        self._user_policy()
        self._grant(self.folder, expires_at=time.time() - 5, data_classification="public")
        binding = resolve_effective_policy(self.folder)
        self.assertEqual(binding["scope"], "user")
        self.assertEqual(binding["policy"]["cloud_providers_enabled"], ["gemini-decision-2"])
        self.assertEqual(binding["policy"]["default_data_classification"], "public")

    def test_a_file_in_an_expired_folder_uses_the_user_policy(self) -> None:
        self._user_policy()
        self._grant(self.folder, expires_at=time.time() - 5, data_classification="public")
        target = self.folder / "notes.md"
        target.write_text("x", encoding="utf-8")
        self.assertEqual(resolve_effective_policy(target)["scope"], "user")

    def test_the_expired_grants_stricter_classification_still_holds(self) -> None:
        self._user_policy(allow_agent_classification_downgrade=True)
        self._grant(self.folder, expires_at=time.time() - 5, data_classification="restricted")
        policy = resolve_effective_policy(self.folder)["policy"]
        self.assertEqual(policy["default_data_classification"], "restricted")
        self.assertEqual(effective_classification(policy, "public"), ("restricted", True))

    def test_the_fallback_never_loosens_a_stricter_user_policy(self) -> None:
        self._user_policy(default_data_classification="restricted")
        self._grant(self.folder, expires_at=time.time() - 5, data_classification="public")
        policy = resolve_effective_policy(self.folder)["policy"]
        self.assertEqual(policy["default_data_classification"], "restricted")

    def test_the_saved_user_policy_is_not_changed(self) -> None:
        self._user_policy()
        self._grant(self.folder, expires_at=time.time() - 5, data_classification="restricted")
        resolve_effective_policy(self.folder)
        self.assertEqual(resolve_effective_policy(None)["policy"]["default_data_classification"], "public")

    def test_a_revoked_folder_stays_off_even_after_its_expiry(self) -> None:
        self._user_policy()
        self._grant(self.folder)
        revoke(self.folder)
        self._assert_off(self.folder)
        self._rewrite(self.folder, expires_at=time.time() - 5)
        self._assert_off(self.folder)

    def test_a_refused_folder_stays_off_after_its_expiry(self) -> None:
        self._user_policy()
        self._grant(self.folder, expires_at=time.time() - 5, consent="refused")
        self._assert_off(self.folder)

    def test_an_expired_folder_inside_a_revoked_folder_stays_off(self) -> None:
        self._user_policy()
        self._grant(self.parent)
        revoke(self.parent)
        self._grant(self.folder, expires_at=time.time() - 5)
        self._assert_off(self.folder)

    def test_deny_paths_still_apply_to_an_expired_folder(self) -> None:
        self._user_policy(deny_paths=[str(self.folder.resolve())])
        self._grant(self.folder, expires_at=time.time() - 5)
        with self.assertRaises(AutoError) as caught:
            resolve_effective_policy(self.folder)
        self.assertEqual(str(caught.exception), "USER_POLICY_PATH_DENIED")

    def test_without_an_enabled_user_policy_the_folder_still_reads_as_expired(self) -> None:
        self._grant(self.folder, expires_at=time.time() - 5)
        self._assert_off(self.folder)
        self._user_policy(enabled=False)
        self._assert_off(self.folder)

    def test_doctor_reports_the_user_policy_for_an_expired_folder_only(self) -> None:
        self._user_policy()
        self._grant(self.folder, expires_at=time.time() - 5, data_classification="public")
        check, _ = doctor._policy(self.folder)
        self.assertEqual((check["status"], check["enrollment_scope"]), ("PASS", "user"))
        revoke(self.folder)
        check, _ = doctor._policy(self.folder)
        self.assertEqual(check["status"], "ACTION_REQUIRED")


if __name__ == "__main__":
    unittest.main()
