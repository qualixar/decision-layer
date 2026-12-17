"""Private overlay recipes never enter this repository or a shipped package.

User overlay packs live only in ~/.config/qualixar-decision-layer/packs/ (0600
files in a 0700 folder) and are loaded at run time. This guard fails the build
if any tracked or untracked file in the repository names a private pack or a
recipe in the private namespace, so a copy made by mistake cannot be released.
The patterns are assembled at run time so this file does not match itself.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv"}
PRIVATE_NAMESPACE = "varun"
PRIVATE_PACK = PRIVATE_NAMESPACE + "-arsenal"
PRIVATE_ID = re.compile(r"\b" + PRIVATE_NAMESPACE + r"\.[a-z0-9][a-z0-9-]{2,}")
TEXT_SUFFIXES = {".py", ".json", ".md", ".txt", ".yaml", ".yml", ".toml", ".html", ".js", ".mjs", ".sh", ".cmd"}


def _repository_text_files():
    for path in ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts) or not path.is_file():
            continue
        if path.suffix in TEXT_SUFFIXES or path.name in {"jev", "qdecide", "launch-jev"}:
            yield path


class PrivatePackNeverShips(unittest.TestCase):
    def test_no_file_names_a_private_recipe_or_pack(self) -> None:
        offenders = []
        for path in _repository_text_files():
            if path == Path(__file__):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if PRIVATE_PACK in text or PRIVATE_ID.search(text):
                offenders.append(str(path.relative_to(ROOT)))
        self.assertEqual(offenders, [], "private overlay content found in the repository")

    def test_the_guard_patterns_match_what_they_should(self) -> None:
        self.assertTrue(PRIVATE_ID.search(PRIVATE_NAMESPACE + ".front-door-router"))
        self.assertIsNone(PRIVATE_ID.search("engineering.ship-readiness-gate"))


if __name__ == "__main__":
    unittest.main()
