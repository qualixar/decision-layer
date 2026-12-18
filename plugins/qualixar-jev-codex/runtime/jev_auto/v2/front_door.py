"""Front-door gate: which workflow lane, if any, a prompt is about (2.0.4, gate maths A1-A7).

The old gate counted keyword substrings in the raw prompt, so a pasted log, a past reference
("we made a video last week") or a refusal ("do not make a video") could pick a lane. This gate:

1. cleans the prompt (pasted blocks and code fences go);
2. splits it into clauses and weighs each one: a past reference counts 0.3, a negated clause 0,
   an aside 0.5, an order or the first or last clause 1.0, any other 0.7;
3. scores every lane by its best exemplar (SkillSight, 0.65 cosine + 0.35 keyword coverage) and
   compares DISTINCT lanes, so ten near-copies of one lane cannot make a false margin;
4. abstains unless the best lane clears ``tau`` and leads the second lane by ``delta``;
5. (2.0.5) when that fails, asks the trained model (``front_door_model``): Naive Bayes and a
   logistic regression must agree on a real lane with mean probability >= the model's ``tau``.

``tau`` and ``delta`` are read from ``front_door_lanes.json`` (calibrated by
``tools/calibrate_front_door.py``). Pure standard library plus SkillSight; no network.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import front_door_model
from .skillsight import SkillSightIndex, ToolDescriptor

W_SEM = 0.65
W_LEX = 0.35
MIN_CLEAN_CHARS = 16
MAX_CLEAN_CHARS = 2000
LANES_FILE = Path(__file__).with_name("front_door_lanes.json")
LANE_KIND = "front_door_lane"

_PASTE = re.compile(r"<pasted_content\b[^>]*>.*?</pasted_content[^>]*>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```.*?```", re.DOTALL)
_SPLIT = re.compile(r"[.!?;\n]+|,\s+(?=(?:but|then|now|so|also|and then)\b)", re.IGNORECASE)

PAST = re.compile(
    r"\b(last time|yesterday|earlier|previously|before that|we (made|created|built|did|shipped|wrote)"
    r"|you (made|created|built|wrote)|already (made|built|created|done|shipped))\b", re.IGNORECASE)
NEG = re.compile(r"\b(don'?t|do not|never|no need to|stop|without|not now)\b", re.IGNORECASE)
ASIDE = re.compile(r"^\s*(\(|btw\b|by the way\b|fyi\b|ps\b|note:)", re.IGNORECASE)
IMPERATIVE = re.compile(
    r"^\s*(please\s+)?(fix|make|build|write|create|run|add|remove|update|check|deploy|publish|render"
    r"|post|debug|refactor|test|review|find|show|explain|ship|release|edit|design)\b", re.IGNORECASE)

#: Product and host names carry no lane: a prompt about "slm retrieval" is about code, not memory.
FRONT_DOOR_STOPWORDS = frozenset({
    "superlocalmemory", "slm", "jev", "qualixar", "antigravity", "neon", "codex", "claude",
    "hermes", "arsenal", "gemini", "decision", "layer",
})


@dataclass(frozen=True)
class FrontDoorDecision:
    lane: str | None
    score: float
    margin: float
    reason: str


def clean_prompt(text: str) -> str:
    """The prompt without pasted blocks and code fences, whitespace collapsed, cut to 2000 chars."""
    out = _FENCE.sub(" ", _PASTE.sub(" ", text or ""))
    return " ".join(out.split())[:MAX_CLEAN_CHARS]


def split_clauses(text: str) -> tuple[str, ...]:
    """Clauses of a text: split at . ! ? ; newline and at ", but|then|now|so|also|and then"."""
    return tuple(part.strip() for part in _SPLIT.split(text or "") if part and part.strip())


def clause_weight(clause: str, index: int, count: int) -> float:
    """How much a clause says about what is asked now (0.0 means: ignore it)."""
    if PAST.search(clause):
        return 0.3
    if NEG.search(clause):
        return 0.0
    if ASIDE.search(clause):
        return 0.5
    if index == 0 or index == count - 1 or IMPERATIVE.match(clause):
        return 1.0
    return 0.7


def _without_names(clause: str) -> str:
    return " ".join(w for w in clause.split()
                    if re.sub(r"\W+", "", w).lower() not in FRONT_DOOR_STOPWORDS)


def weighted_clauses(text: str) -> list[tuple[str, float]]:
    """``(clause without product names, weight)`` for every clause with weight above 0."""
    clauses = split_clauses(text)
    out = []
    for i, clause in enumerate(clauses):
        weight = clause_weight(clause, i, len(clauses))
        body = _without_names(clause)
        if weight > 0 and body:
            out.append((body, weight))
    return out


_CACHE: dict[str, tuple[float, dict[str, Any], SkillSightIndex]] = {}


def load_lanes(path: Path | str = LANES_FILE) -> dict[str, Any]:
    """The lanes file, parsed (cached by file modification time)."""
    return _load(Path(path))[0]


def _load(path: Path) -> tuple[dict[str, Any], SkillSightIndex]:
    mtime = path.stat().st_mtime
    hit = _CACHE.get(str(path))
    if hit and hit[0] == mtime:
        return hit[1], hit[2]
    data = json.loads(path.read_text(encoding="utf-8"))
    tools = []
    for lane, spec in sorted(data["lanes"].items()):
        tools.append(ToolDescriptor(id=f"lane.{lane}.d", description=spec["description"], kind=LANE_KIND))
        for n, text in enumerate(spec["exemplars"]):
            tools.append(ToolDescriptor(id=f"lane.{lane}.{n}", description=text, kind=LANE_KIND))
    index = SkillSightIndex.build(tools)
    _CACHE[str(path)] = (mtime, data, index)
    return data, index


def build_index(lanes: Mapping[str, Any]) -> SkillSightIndex:
    """An index over a lanes mapping (used by the calibration script, which builds its own)."""
    tools = []
    for lane, spec in sorted(lanes["lanes"].items()):
        tools.append(ToolDescriptor(id=f"lane.{lane}.d", description=spec["description"], kind=LANE_KIND))
        for n, text in enumerate(spec["exemplars"]):
            tools.append(ToolDescriptor(id=f"lane.{lane}.{n}", description=text, kind=LANE_KIND))
    return SkillSightIndex.build(tools)


def _abstain(reason: str, score: float = 0.0, margin: float = 0.0) -> FrontDoorDecision:
    return FrontDoorDecision(None, round(score, 6), round(margin, 6), reason)


def lane_scores(index: SkillSightIndex, clauses: Sequence[tuple[str, float]]) -> list[tuple[str, float, float]]:
    """``(lane, score, lexical)`` best first: a lane's score is its best document's score."""
    res = index.shortlist_weighted(clauses, top_k=len(index.tools))
    best: dict[str, tuple[float, float]] = {}
    for cand in res.candidates:
        lane = cand.id.split(".")[1]
        score = W_SEM * cand.semantic + W_LEX * cand.lexical  # the exact flag is ignored
        if lane not in best or score > best[lane][0]:
            best[lane] = (score, cand.lexical)
    return sorted(((lane, s, lex) for lane, (s, lex) in best.items()), key=lambda t: (-t[1], t[0]))


def decide(prompt: str, lanes: Mapping[str, Any] | None = None,
           index: SkillSightIndex | None = None) -> FrontDoorDecision:
    """The lane a prompt is clearly about, or an abstention with its reason.

    The trained model is asked only on the default call (no ``lanes`` or ``index`` given), so a
    test or a caller with its own catalogue sees the exemplar rule alone."""
    use_model = lanes is None and index is None
    if lanes is None or index is None:
        lanes, index = _load(LANES_FILE)
    cleaned = clean_prompt(prompt if isinstance(prompt, str) else "")
    if len(cleaned) < MIN_CLEAN_CHARS:
        return _abstain("TOO_SHORT")
    clauses = weighted_clauses(cleaned)
    if not clauses:
        return _abstain("ALL_NEGATED")
    ranked = lane_scores(index, clauses)
    if not ranked:
        return _abstain("EMPTY_CATALOG")
    top_lane, top, lex_top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = top - second
    if lex_top <= 0:
        refusal = _abstain("NO_LEXICAL_EVIDENCE", top, margin)
    elif top < float(lanes["tau"]):
        refusal = _abstain("LOW_SCORE", top, margin)
    elif margin < float(lanes["delta"]):
        refusal = _abstain("NARROW_MARGIN", top, margin)
    else:
        return FrontDoorDecision(top_lane, round(top, 6), round(margin, 6), "CLEAR_MARGIN")
    if use_model:
        model = front_door_model.load()
        if model is not None:
            lane, mean, gap = front_door_model.pick(model, front_door_model.features(clauses))
            if lane is not None:
                return FrontDoorDecision(lane, round(mean, 6), round(gap, 6), "MODEL_AGREE")
    return refusal
