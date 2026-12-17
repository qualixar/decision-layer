"""Local skill discovery & deterministic front-door intent hints (zero cloud calls).

Used by:
1. `decide_route` when the caller omits `candidates` (auto-discovers up to 25
   top-matching local skills from an installed skill finder or standard skill
   directories, then passes them into Stage 0 SkillSight + Stage 1 Frozen 16Q).
2. Host hooks (`agy_hook_v2`, `claude_hook`, `codex_hook_v2`, `hermes_hook`) to
   provide a <15ms zero-network advisory hint naming the detected workflow lane
   and the best matching Decision Layer recipe (preferring any installed user
   overlay matching that lane, falling back to built-in starter recipes).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]{1,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "this", "that", "from", "into", "your", "our",
    "have", "will", "need", "want", "make", "just", "here", "there", "about",
    "what", "when", "where", "which", "should", "could", "would", "please",
    "can", "you", "all", "are", "was", "were", "not", "but", "now", "how",
})

# Generic workflow intent rules (ordered by specificity / risk).
# Each tuple: (lane, prompt_keywords, builtin_recipe, overlay_match_tokens)
_INTENT_RULES: tuple[tuple[str, tuple[str, ...], str, tuple[str, ...]], ...] = (
    (
        "publish_social",
        ("publish", "post to", "instagram", "linkedin", "twitter", "x thread", "facebook", "upload to youtube"),
        "engineering.policy-sweep",
        ("publish-guard", "channel-separation"),
    ),
    (
        "deployment_release",
        ("deploy", "release", "pypi", "npm publish", "tag v", "ship", "rollout", "production", "github release", "push tag", "upgrade plugin"),
        "engineering.ship-readiness-gate",
        ("deployment-and-release", "release-guard", "deploy-guard"),
    ),
    (
        "thumbnail_packaging",
        ("thumbnail", "ctr", "title optimizer", "packaging", "browse ctr", "a/b test thumbnail"),
        "media.thumbnail-ab-selector",
        ("thumbnail-and-brand", "thumbnail-gate"),
    ),
    (
        "video_production",
        ("video", "reel", "short", "blender", "motion graphic", "voiceover", "storyboard", "captions", "3d cinema", "render mp4"),
        "media.reel-qa",
        ("video-pipeline", "effects-router"),
    ),
    (
        "youtube_analytics",
        ("youtube analytics", "retention", "watch time", "monetiz", "subscriber", "youtube studio", "competitor", "comment demand", "views"),
        "analytics.next-action-router",
        ("monetization-sprint", "analytics-router"),
    ),
    (
        "code_architecture",
        ("refactor", "architect", "concurrency", "security", "bug", "pytest", "test suite", "subagent", "codebase", "implement"),
        "engineering.diff-blast-and-test-selector",
        ("5lane-router", "model-router"),
    ),
    (
        "memory_research",
        ("memory", "recall", "remember", "research", "deep research", "knowledge graph"),
        "slm.answer-sufficiency",
        ("memory-hygiene", "slm-memory"),
    ),
)

_INTAKE_OVERLAY_TOKENS: tuple[str, ...] = ("front-door", "request-and-workflow-router", "intake-router")


def _sanitize_candidate(cid: str, name: str, desc: str) -> dict[str, Any] | None:
    clean_id = re.sub(r"[^A-Za-z0-9._:/-]", "-", str(cid or "").strip())[:128].strip("-")
    if not clean_id:
        return None
    clean_name = " ".join(str(name or clean_id).split())[:160] or clean_id
    clean_desc = " ".join(str(desc or clean_name).split())[:300] or clean_name
    return {
        "id": clean_id,
        "name": clean_name,
        "description": clean_desc,
    }


def _discover_via_finder_cli(need: str, limit: int, timeout_s: float = 5.0) -> list[dict[str, Any]]:
    """Query an installed local skill finder CLI if present (fail-open)."""
    finder = os.environ.get("DECISION_LAYER_SKILL_FINDER", "").strip()
    if not finder:
        default_bin = Path.home() / ".local" / "bin" / "arsenal"
        if default_bin.is_file() and os.access(default_bin, os.X_OK):
            finder = str(default_bin)
    if not finder:
        return []
    try:
        proc = subprocess.run(
            [finder, "find", need[:500], "--json", "--limit", str(max(1, min(limit, 50)))],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        raw = json.loads(proc.stdout)
        if not isinstance(raw, list):
            return []
    except Exception:
        return []

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("name") or item.get("id") or "").strip()
        desc = str(item.get("description") or "").strip()
        cand = _sanitize_candidate(cid, cid, desc)
        if cand is None or cand["id"] in seen:
            continue
        seen.add(cand["id"])
        out.append(cand)
        if len(out) >= limit:
            break
    return out


def _parse_skill_frontmatter(skill_md: Path) -> tuple[str, str]:
    """Read lightweight name + description from a SKILL.md header (first 2 KB)."""
    try:
        head = skill_md.read_bytes()[:2048].decode("utf-8", errors="ignore")
    except OSError:
        return skill_md.parent.name, ""
    name = skill_md.parent.name
    desc = ""
    if head.startswith("---"):
        parts = head.split("---", 2)
        if len(parts) >= 2:
            for line in parts[1].splitlines():
                low = line.strip()
                if low.lower().startswith("name:"):
                    val = low.split(":", 1)[1].strip().strip("\"'")
                    if val:
                        name = val
                elif low.lower().startswith("description:"):
                    val = low.split(":", 1)[1].strip().strip("\"'")
                    if val:
                        desc = val
    if not desc:
        for line in head.splitlines():
            s = line.strip()
            if s and not s.startswith("#") and not s.startswith("---"):
                desc = s
                break
    return name, desc


def _discover_via_skill_dirs(need: str, limit: int) -> list[dict[str, Any]]:
    """Fallback: scan standard user skill directories without external CLIs."""
    home = Path.home()
    roots = [
        home / ".gemini" / "config" / "skills",
        home / ".agents" / "skills",
        home / ".codex" / "skills",
        home / ".hermes" / "skills",
    ]
    need_tokens = {
        tok for tok in _TOKEN_RE.findall(need.lower()) if tok not in _STOPWORDS
    }
    scored: list[tuple[int, dict[str, Any]]] = []
    seen: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        try:
            entries = sorted(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            skill_md = entry / "SKILL.md"
            if not skill_md.is_file():
                continue
            name, desc = _parse_skill_frontmatter(skill_md)
            cand = _sanitize_candidate(name, name, desc)
            if cand is None or cand["id"] in seen:
                continue
            seen.add(cand["id"])
            hay = f"{cand['id']} {cand['description']}".lower()
            hay_tokens = set(_TOKEN_RE.findall(hay))
            overlap = len(need_tokens & hay_tokens)
            substr_bonus = sum(1 for tok in need_tokens if tok in hay)
            score = overlap * 3 + substr_bonus
            scored.append((score, cand))
    scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    top = [cand for sc, cand in scored if sc > 0][:limit]
    if not top:
        top = [cand for _, cand in scored[: min(limit, 12)]]
    return top


def discover_skill_candidates(
    need: str,
    *,
    limit: int = 25,
    allow_finder_cli: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """Discover local skill candidates for `decide_route` when caller omits `candidates`.

    Returns `(candidates, source)` where source is `"local_finder"`, `"skill_dirs"`, or `"none"`.
    """
    if not isinstance(need, str) or not need.strip():
        return [], "none"
    cap = max(1, min(int(limit), 50))
    if allow_finder_cli and os.environ.get("DECISION_LAYER_DISABLE_SKILL_DISCOVERY") != "1":
        hits = _discover_via_finder_cli(need, cap)
        if hits:
            return hits, "local_finder"
    if os.environ.get("DECISION_LAYER_DISABLE_SKILL_DISCOVERY") != "1":
        hits = _discover_via_skill_dirs(need, cap)
        if hits:
            return hits, "skill_dirs"
    return [], "none"


def _installed_overlay_ids(overlay_dir: str | Path | None = None) -> list[str]:
    """Fast local scan for installed user overlay recipe IDs (zero network)."""
    found: list[str] = []
    root: Path | None = None
    if overlay_dir:
        root = Path(str(overlay_dir)).expanduser()
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
        base = Path(xdg) if xdg else (Path.home() / ".config")
        root = base / "qualixar-decision-layer" / "packs"
    if not root or not root.is_dir():
        return found
    try:
        for path in sorted(root.rglob("*.json")):
            try:
                head = path.read_bytes()[:1024].decode("utf-8", errors="ignore")
                m = re.search(r'"id"\s*:\s*"([^"]+)"', head)
                if m and m.group(1) not in found:
                    found.append(m.group(1))
            except OSError:
                continue
    except OSError:
        return found
    return found


def _match_overlay(overlay_ids: list[str], tokens: tuple[str, ...]) -> str | None:
    for oid in overlay_ids:
        low = oid.lower()
        if any(tok in low for tok in tokens):
            return oid
    return None


def detect_front_door_intent(
    prompt: str | None,
    *,
    overlay_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Fast (<5ms), zero-network front-door intent classifier for advisory hook cues.

    Returns a compact dict `{"lane", "recipe", "intake_recipe"}` when a clear
    workflow signal matches, or `None` for trivial/conversational prompts.
    """
    if not isinstance(prompt, str):
        return None
    text = " ".join(prompt.lower().split())
    if len(text) < 16:
        return None

    overlays = _installed_overlay_ids(overlay_dir)
    intake_recipe = (
        _match_overlay(overlays, _INTAKE_OVERLAY_TOKENS)
        or "engineering.request-intake-router"
    )

    best_lane: str | None = None
    best_hits = 0
    best_recipe = intake_recipe
    for lane, keywords, builtin_recipe, overlay_tokens in _INTENT_RULES:
        hits = sum(1 for kw in keywords if kw in text)
        if hits > best_hits:
            best_hits = hits
            best_lane = lane
            best_recipe = _match_overlay(overlays, overlay_tokens) or builtin_recipe

    if best_lane is None or best_hits == 0:
        return None
    return {
        "lane": best_lane,
        "recipe": best_recipe,
        "intake_recipe": intake_recipe,
    }
