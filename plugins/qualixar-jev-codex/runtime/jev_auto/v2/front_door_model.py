"""Trained lane scorer for the front door (2.0.5, gate maths A6).

SkillSight scores a prompt against ten short exemplars per lane. On real, chatty prompts it cannot
tell a lane prompt from chatter: lane prompts scored 0.09 and "none" prompts 0.08 (median), so the
2.0.4 gate stayed silent. This module is the second signal: two small models trained on labelled
prompts (``tools/train_front_door.py``) that must AGREE on the lane before it is named:

* a multinomial Naive Bayes over words and word pairs;
* a softmax (logistic) regression over the same features.

The lane is named when both models pick it, it is not ``none``, and the mean of their two
probabilities reaches ``tau`` (chosen by cross-validation grouped by conversation, so a model is
scored on conversations it never saw). Pure standard library; no network; one JSON file.

Privacy: the model file holds numbers for single words and word pairs that occur in at least two
different conversations (or in a hand-written exemplar). It holds no prompt and no sentence.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

MODEL_FILE = Path(__file__).with_name("front_door_model.json")
NONE_LANE = "none"
MIN_CLAUSE_WEIGHT = 0.5  # a negated clause (0) and a past reference (0.3) give no features

_WORD = re.compile(r"[a-z]{3,}")
_PATHLIKE = re.compile(r"\S*[/\\]\S*|\bhttps?\S*|\bwww\.\S+|\S+@\S+")
#: Personal and private names never become features (the file is public).
PRIVATE = frozenset({
    # people, employers and private projects
    "varun", "varunpratap", "varunpratapbhardwaj", "vamika", "accenture",
    # internal tools, hosts and model codenames: routing recipes stay generic
    "hydrogen", "helium", "neon", "fable", "muse", "grok", "codex", "claude", "gemini", "hermes",
    "antigravity", "arsenal", "qualixar", "jev", "slm", "superlocalmemory", "modstage", "omnivoice",
    "higgsfield", "camofox", "qbrowse", "opencode", "hyperframes", "heygen",
    "pratap", "artcraft", "photocraft", "filmcraft", "soundcraft", "astra", "argon", "carbon", "spark",
    "gravity", "sol", "banana", "nano", "dsa", "monsoon", "openrouter", "rea", "mod", "devto", "stage",
    "opus", "sonnet", "gpt", "anthropic", "vercel", "memeories", "bcoz",
})
#: Profanity and anger words carry real signal (a swearing prompt is chat, not a lane request) but
#: the words themselves are not shipped: each one becomes the single category feature below.
EXPLETIVES = frozenset({"fuck", "fucked", "fucking", "hell", "crazy", "mad", "frustrated", "shit", "damn"})
EXPLETIVE_FEATURE = "expletive"
STOP = frozenset(
    "the and but then for with from this that these those you your our their was were are been have "
    "has had not yes okay please can could would should will just also very more most some any all "
    "than too why what how when where which who whom there here into about out over again now still "
    "already really actually let lets get got make made want need".split()
)


def features(clauses: Sequence[tuple[str, float]]) -> frozenset[str]:
    """Words and word pairs of the clauses that count (weight >= ``MIN_CLAUSE_WEIGHT``)."""
    out: set[str] = set()
    for text, weight in clauses:
        if weight < MIN_CLAUSE_WEIGHT:
            continue
        plain = _PATHLIKE.sub(" ", text.lower())
        raw = _WORD.findall(plain)
        if any(w in EXPLETIVES for w in raw):
            out.add(EXPLETIVE_FEATURE)
        words = [w for w in raw if w not in STOP and w not in PRIVATE and w not in EXPLETIVES]
        out.update(words)
        out.update(f"{a}_{b}" for a, b in zip(words, words[1:]))
    return frozenset(out)


@dataclass(frozen=True)
class LaneModel:
    lanes: tuple[str, ...]
    tau: float
    nb_prior: tuple[float, ...]
    lr_bias: tuple[float, ...]
    vocab: Mapping[str, tuple[tuple[float, ...], tuple[float, ...]]]  # token -> (nb, lr) per lane


def _softmax(scores: Sequence[float]) -> list[float]:
    top = max(scores)
    exps = [math.exp(s - top) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def posteriors(model: LaneModel, feats: frozenset[str]) -> tuple[list[float], list[float]]:
    """``(naive_bayes, regression)`` probabilities per lane, in ``model.lanes`` order."""
    n = len(model.lanes)
    nb = list(model.nb_prior)
    lr = list(model.lr_bias)
    for token in feats:
        entry = model.vocab.get(token)
        if entry is None:
            continue
        for i in range(n):
            nb[i] += entry[0][i]
            lr[i] += entry[1][i]
    return _softmax(nb), _softmax(lr)


def pick(model: LaneModel, feats: frozenset[str]) -> tuple[str | None, float, float]:
    """``(lane, mean probability, margin)``; lane is None unless both models agree on a real lane."""
    if not feats:
        return None, 0.0, 0.0
    a, b = posteriors(model, feats)
    mean = [(x + y) / 2.0 for x, y in zip(a, b)]
    order = sorted(range(len(mean)), key=lambda i: -mean[i])
    top = order[0]
    margin = mean[top] - (mean[order[1]] if len(order) > 1 else 0.0)
    if a.index(max(a)) != top or b.index(max(b)) != top:
        return None, mean[top], margin
    lane = model.lanes[top]
    if lane == NONE_LANE or mean[top] < model.tau:
        return None, mean[top], margin
    return lane, mean[top], margin


_CACHE: dict[str, tuple[float, LaneModel | None]] = {}


def load(path: Path = MODEL_FILE) -> LaneModel | None:
    """The model in ``path`` (cached by modification time), or None when it is absent or broken."""
    key = str(path)
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return None
    cached = _CACHE.get(key)
    if cached and cached[0] == stamp:
        return cached[1]
    model: LaneModel | None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        n = len(raw["lanes"])
        vocab = {t: (tuple(v[:n]), tuple(v[n:])) for t, v in raw["vocab"].items()}
        model = LaneModel(tuple(raw["lanes"]), float(raw["tau"]), tuple(raw["nb_prior"]),
                          tuple(raw["lr_bias"]), vocab)
    except (OSError, ValueError, KeyError, TypeError):
        model = None
    _CACHE[key] = (stamp, model)
    return model
