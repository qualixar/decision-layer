"""Verify GitHub Actions CI installs pytest before running unittest discover."""

from __future__ import annotations

import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"


class TestCiWorkflowPytest(unittest.TestCase):
    def test_pytest_installed_before_unittest_discover(self) -> None:
        text = CI_WORKFLOW.read_text(encoding="utf-8")
        unittest_idx = text.find("python3 -m unittest discover")
        self.assertGreater(unittest_idx, -1, "unittest discover step missing from ci.yml")
        prefix = text[:unittest_idx]
        self.assertIn(
            "pytest",
            prefix,
            "ci.yml must install pytest before running python3 -m unittest discover "
            "because tests/v2 modules import pytest",
        )


if __name__ == "__main__":
    unittest.main()
