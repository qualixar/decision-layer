"""Executable lookup helpers resilient to minimal LaunchAgent PATHs."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

_EXTRA_BIN_DIRS = (
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "/usr/bin",
    "/bin",
)

LAUNCHD_SAFE_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"


def find_tool(name: str) -> str | None:
    """Locate an executable on PATH or standard macOS/Homebrew directories."""
    if not isinstance(name, str) or not name.strip() or "/" in name or "\x00" in name:
        return None
    found = shutil.which(name)
    if found:
        return found
    for directory in _EXTRA_BIN_DIRS:
        candidate = Path(directory) / name
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        except OSError:
            continue
    return None


def resolved_qdecide_script() -> Path:
    """Return the absolute path to this plugin's `scripts/qdecide` launcher."""
    plugin_root = Path(__file__).resolve().parents[3]
    script = plugin_root / "scripts" / "qdecide"
    if script.is_file():
        return script.resolve()
    # Fallback for packaged layouts where runtime sits directly under plugin root
    alt = Path(__file__).resolve().parents[2].parent / "scripts" / "qdecide"
    if alt.is_file():
        return alt.resolve()
    return script.resolve()
