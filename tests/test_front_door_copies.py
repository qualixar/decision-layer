"""A11: the Codex package carries byte-identical copies of the front-door files."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JEV = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime" / "jev_auto" / "v2"
JEVC = ROOT / "plugins" / "qualixar-jev-codex" / "runtime" / "jev_auto" / "v2"
FILES = ("skill_discovery.py", "skillsight.py", "front_door.py", "front_door_lanes.json")


class FrontDoorCopiesTests(unittest.TestCase):
    def test_two_copies_are_byte_equal(self):
        for name in FILES:
            self.assertTrue((JEV / name).is_file(), name)
            self.assertTrue((JEVC / name).is_file(), f"{name} missing in the Codex package: run tools/build_codex_package.py")
            self.assertEqual((JEV / name).read_bytes(), (JEVC / name).read_bytes(), name)


if __name__ == "__main__":
    unittest.main()
