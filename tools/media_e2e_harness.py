#!/usr/bin/env python3
"""CLI wrapper for the packaged `jev_auto.v2.media_harness` regression check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2.media_harness import generate_glitch_clip, run_media_e2e_harness  # noqa: E402


def run_harness(*, mode: str = "stub", archive_path: Path | None = None, isolated_smoke: bool = True, base: Path | None = None):
    return run_media_e2e_harness(
        mode=mode,
        base=base,
        isolated_smoke=isolated_smoke,
        archive_path=archive_path,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Qualixar Decision Layer multimodal media QA E2E harness.")
    parser.add_argument("--mode", choices=("stub", "live"), default="stub")
    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument(
        "--use-installed-policy",
        action="store_true",
        help="Enforce the installed user policy and spend ledger instead of isolated smoke state.",
    )
    parser.add_argument("--archive", type=Path, default=None, help="Optional JSON path to write results.")
    args = parser.parse_args()
    report = run_media_e2e_harness(
        mode=args.mode,
        base=args.base,
        isolated_smoke=not bool(args.use_installed_policy),
        archive_path=args.archive,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
