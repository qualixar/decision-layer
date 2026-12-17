#!/usr/bin/env python3
"""Build plugins/.../runtime/recipe_catalog_v2.json from recipes_v2/**/*.json.

Pure stdlib. Validates every recipe with v2_recipe_problems(public_repo=True),
compiles shape_sha256 and the 3D envelope, and writes a canonical catalog.
`--check` exits 0 only when the on-disk catalog matches that output byte for byte.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RECIPES_DIR = ROOT / "recipes_v2"
CATALOG_PATH = (
    ROOT
    / "plugins"
    / "qualixar-jev-decision-layer"
    / "runtime"
    / "recipe_catalog_v2.json"
)
CATALOG_REL = "plugins/qualixar-jev-decision-layer/runtime/recipe_catalog_v2.json"
CHECK_CODE = "a1b2c3"
_PRIVATE_HOME_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|C:\\Users\\[A-Za-z0-9._-]+)"
)

import recipe_contract_v2  # noqa: E402  — puts the runtime package on sys.path

from jev_auto.common import AutoError  # noqa: E402
from jev_auto.v2.schema import compile_frozen_pack, compile_sweep_pack  # noqa: E402
from recipe_contract_v2 import v2_recipe_problems  # noqa: E402


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _safe(text: str) -> str:
    return _PRIVATE_HOME_RE.sub("[path]", text)


def _fail(message: str) -> None:
    print(f"build_recipes_v2: {_safe(message)}", file=sys.stderr)
    raise SystemExit(1)


def _recipe_files() -> list[Path]:
    if RECIPES_DIR.is_symlink() or not RECIPES_DIR.is_dir():
        _fail("recipes_v2 is missing or is a symlink")
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(RECIPES_DIR, followlinks=False):
        parent = Path(dirpath)
        for name in list(dirnames):
            child = parent / name
            if child.is_symlink():
                _fail(f"symlink directory rejected: {_rel(child)}")
        for name in filenames:
            if not name.endswith(".json"):
                continue
            path = parent / name
            if path.is_symlink():
                _fail(f"symlink file rejected: {_rel(path)}")
            found.append(path)
    if not found:
        _fail("recipes_v2 contains no recipe files")
    return sorted(found)


def _load_one(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        _fail(f"{_rel(path)}: invalid JSON ({_safe(str(err))})")
    if not isinstance(data, dict):
        _fail(f"{_rel(path)}: recipe must be a JSON object")
    problems = v2_recipe_problems(data, public_repo=True)
    if problems:
        _fail(f"{_rel(path)}: {_safe('; '.join(problems))}")
    return data


def _collect() -> list[tuple[str, dict[str, Any], str, dict[str, Any]]]:
    rows: list[tuple[str, dict[str, Any], str, dict[str, Any]]] = []
    seen: dict[str, Path] = {}
    for path in _recipe_files():
        recipe = _load_one(path)
        rid = recipe.get("id")
        if not isinstance(rid, str) or not rid:
            _fail(f"{_rel(path)}: missing id")
        if rid in seen:
            _fail(f"duplicate id {rid}: {_rel(path)} and {_rel(seen[rid])}")
        seen[rid] = path
        try:
            if recipe.get("mode") == "sweep":
                compiled = compile_sweep_pack(recipe, check_code=CHECK_CODE)
            else:
                compiled = compile_frozen_pack(recipe, check_code=CHECK_CODE)
        except AutoError as err:
            _fail(f"{_rel(path)}: compile failed ({_safe(str(err))})")
        rows.append((rid, recipe, str(compiled["shape_sha256"]), dict(compiled["envelope"])))
    rows.sort(key=lambda row: row[0])
    return rows


def render_catalog(rows: list[tuple[str, dict[str, Any], str, dict[str, Any]]]) -> str:
    catalog = {
        "schema_version": "adl.catalog.v2",
        "recipes": [row[1] for row in rows],
        "shapes": {row[0]: row[2] for row in rows},
        "envelopes": {row[0]: row[3] for row in rows},
    }
    return json.dumps(catalog, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def _read_catalog() -> str:
    if CATALOG_PATH.is_symlink():
        _fail(f"{CATALOG_REL} is a symlink")
    if not CATALOG_PATH.is_file():
        _fail(f"{CATALOG_REL} is missing")
    try:
        return CATALOG_PATH.read_text(encoding="utf-8")
    except OSError as err:
        _fail(f"{CATALOG_REL}: read failed ({_safe(str(err))})")
        return ""


def main(argv: list[str]) -> None:
    check = "--check" in argv
    text = render_catalog(_collect())
    if check:
        if _read_catalog() != text:
            _fail(f"{CATALOG_REL} does not match freshly built output")
        print(f"ok {text.count(chr(10))} lines")
        return
    if CATALOG_PATH.is_symlink():
        _fail(f"{CATALOG_REL} is a symlink")
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_PATH.write_text(text, encoding="utf-8")
    print(f"wrote {CATALOG_REL}")


if __name__ == "__main__":
    main(sys.argv[1:])
