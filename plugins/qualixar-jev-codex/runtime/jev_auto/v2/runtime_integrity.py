"""Start-up runtime manifest integrity check (STRAT-10).

Verifies `RUNTIME_MANIFEST.json` SHA-256 hashes of `jev_auto/v2/*.py` before serving.
Catches accidental edits, partial upgrades, and drift across installed plugin copies.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def verify_runtime_manifest(runtime_root: Path | None = None) -> dict[str, Any]:
    """Verify SHA-256 hashes of `jev_auto/v2/*.py` against `RUNTIME_MANIFEST.json`."""
    if os.environ.get("DECISION_LAYER_SKIP_MANIFEST_CHECK") == "1":
        return {"ok": True, "skipped": True, "modified": [], "checked": 0}
    root = Path(runtime_root).resolve() if runtime_root is not None else Path(__file__).resolve().parents[2]
    manifest_path = root / "RUNTIME_MANIFEST.json"
    if not manifest_path.is_file():
        return {"ok": True, "skipped": True, "reason": "MANIFEST_NOT_FOUND", "modified": [], "checked": 0}
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"ok": False, "modified": ["RUNTIME_MANIFEST.json"], "checked": 0}
    entries = doc.get("files") if isinstance(doc, dict) else None
    if not isinstance(entries, dict):
        return {"ok": True, "skipped": True, "modified": [], "checked": 0}
    modified: list[str] = []
    checked = 0
    for rel_path, expected_sha in entries.items():
        if not isinstance(rel_path, str) or not rel_path.startswith("jev_auto/v2/") or not rel_path.endswith(".py"):
            continue
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            continue
        target = root / rel_path
        checked += 1
        if not target.is_file():
            modified.append(rel_path)
            continue
        actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            modified.append(rel_path)
    return {
        "ok": len(modified) == 0,
        "modified": sorted(modified),
        "checked": checked,
    }
