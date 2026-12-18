"""Stage 0 tool and skill shortlisting with generic-content calibration (v2.0).

Tool descriptions share a lot of wording ("Use this when the user wants to...").
That wording raises every similarity and hides the few words that tell two
tools apart. This index estimates the shared background once, offline, and
scores queries in its orthogonal complement:

    d_perp = d - B (B^T d),   q_perp = q - B (B^T q),   B^T B = I

`B` spans the leading directions of the catalog restricted to generic terms,
which are identified by document frequency. Background calibration follows
"SkillSight: Calibrating Generic Content Bias for Skill Retrieval"
(arXiv:2607.18785v3); this is an independent sparse TF-IDF adaptation in the
standard library, not the paper's dense-embedding implementation.

Because `B` is orthonormal, q_perp . d_perp = q . d - (B^T q) . (B^T d). Queries
therefore use a sparse inverted index plus `rank` multiplications per tool.

Descriptions are untrusted data. They can influence a ranking; they are never
followed, and a shortlist never authorizes a call.
"""

from __future__ import annotations

import math
import random
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Container, Iterable, Mapping, Sequence

from ..common import AutoError

MAX_TOOLS = 5_000
MAX_QUERY_CHARS = 8_000
MAX_DESCRIPTION_CHARS = 8_000
MAX_BOILERPLATE_RANK = 16
GENERIC_DOCUMENT_RATIO = 0.05
SEMANTIC_WEIGHT = 0.65
LEXICAL_WEIGHT = 0.35
DESCRIPTION_MATCH = 0.8  # lexical credit for a word found only in the description
LENGTH_NORMALIZATION = 0.5  # as `b` in BM25: long descriptions match more words by chance
NAME_TERM_COUNT = 2.0  # a word in a name, alias or tag counts as two mentions

_SEED = 20_260_718
_POWER_ITERATIONS = 24
_EPSILON = 1e-9
_WORD = re.compile(r"[^\W_]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_COMPOUND = re.compile(r"[^\W_]+(?:[-_.:/]+[^\W_]+)*")
_MARKED = re.compile(r"`([^`\n]{1,200})`|(?<!\S)[/@$]([^\s`]{1,200})")
_NEGATION = re.compile(
    r"\b(?:not|never|no|without|avoid|except|excluding|instead|cannot|\w+n['’]?t)\b"
)
_STOPWORDS = frozenset(
    "a an and are as at be by can could do for from i in into is it its me my of on or our "
    "please that the their then there these this those to us want was we will with would you your".split()
)

SparseVector = dict[int, float]


@dataclass(frozen=True)
class ToolDescriptor:
    """What the index knows about one tool or skill."""

    id: str
    name: str = ""
    description: str = ""
    aliases: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    required_args: tuple[str, ...] = ()
    kind: str = "tool"
    companion_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ShortlistCandidate:
    id: str
    name: str
    kind: str
    score: float
    semantic: float
    lexical: float
    exact: bool
    required_args: tuple[str, ...]
    companion_ids: tuple[str, ...]


@dataclass(frozen=True)
class ShortlistResult:
    """`selected_id` is set only when `short_circuit` is True."""

    short_circuit: bool
    mode: str
    selected_id: str | None
    candidates: tuple[ShortlistCandidate, ...]
    ambiguous: bool
    reason: str
    top_score: float
    margin: float

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["candidates"] = [asdict(candidate) for candidate in self.candidates]
        return result


def _strings(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, Sequence) or not all(isinstance(v, str) for v in value):
        raise AutoError("SKILLSIGHT_TOOL_INVALID")
    return tuple(value)


def _descriptor(item: Any) -> ToolDescriptor:
    """Accept a ToolDescriptor, a mapping or an object with the same fields."""
    def field(key: str, default: Any) -> Any:
        value = item.get(key) if isinstance(item, Mapping) else getattr(item, key, None)
        return default if value is None else value

    tool_id = field("id", "")
    name, description, kind = field("name", tool_id), field("description", ""), field("kind", "tool")
    if not all(isinstance(value, str) for value in (tool_id, name, description, kind)) or not tool_id.strip():
        raise AutoError("SKILLSIGHT_TOOL_INVALID")
    return ToolDescriptor(
        id=tool_id, name=name or tool_id, description=description, kind=kind,
        aliases=_strings(field("aliases", ())), tags=_strings(field("tags", ())),
        required_args=_strings(field("required_args", ())),
        companion_ids=_strings(field("companion_ids", ())),
    )


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------

def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _words(text: str, whole: Container[str] = ()) -> list[str]:
    """Lowercased words, with camelCase, kebab-case and snake_case split.

    A camelCase word whose joined form is in `whole` stays in one piece.
    """
    words = []
    for word in _WORD.findall(text):
        joined = word.lower()
        words.extend([joined] if joined in whole else _CAMEL.sub(" ", word).lower().split())
    return words


def _joined_words(text: str) -> list[str]:
    """`github` for `GitHub`: people type such names both ways."""
    return [word.lower() for word in _WORD.findall(text) if _CAMEL.search(word)]


def _bigrams(words: Sequence[str]) -> list[str]:
    return [f"{left} {right}" for left, right in zip(words, words[1:])]


def _identifier_terms(text: str) -> list[str]:
    words = _words(text)
    return [word for word in words if word not in _STOPWORDS] + _bigrams(words) + _joined_words(text)


def _description_terms(text: str) -> list[str]:
    """All content words, plus bigrams inside identifiers such as `git-commit`."""
    terms = [word for word in _words(text) if word not in _STOPWORDS] + _joined_words(text)
    for compound in _COMPOUND.findall(text):
        terms.extend(_bigrams(_words(compound)))
    return terms


def _spelling(text: str) -> str:
    """One form per identifier, so `Git_Commit` and `/git-commit` can be compared."""
    return "-".join(_WORD.findall(_normalize(text).lower()))


# --------------------------------------------------------------------------
# Boilerplate subspace
# --------------------------------------------------------------------------

def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return math.fsum(a * b for a, b in zip(left, right))


def _orthonormalize(columns: Iterable[list[float]]) -> list[list[float]]:
    """Modified Gram-Schmidt, run twice per column, dropping dependent columns."""
    basis: list[list[float]] = []
    for column in columns:
        original = math.sqrt(_dot(column, column))
        for _ in range(2):
            for unit in basis:
                overlap = _dot(unit, column)
                column = [value - overlap * part for value, part in zip(column, unit)]
        norm = math.sqrt(_dot(column, column))
        if norm > max(_EPSILON, 1e-7 * original):
            basis.append([value / norm for value in column])
    return basis


def estimate_boilerplate_basis(
    vectors: Sequence[Mapping[int, float]],
    rank: int,
    *,
    generic_terms: Iterable[int] | None = None,
    seed: int = _SEED,
) -> list[SparseVector]:
    """Return up to `rank` orthonormal directions of the shared background.

    Runs randomized subspace iteration on A^T A, where the rows of A are the
    document vectors restricted to `generic_terms` (default: every term). A
    fixed seed makes the result reproducible. Fewer directions come back when
    the restricted matrix has a lower rank.
    """
    allowed = None if generic_terms is None else set(generic_terms)
    terms = sorted({t for vector in vectors for t in vector if allowed is None or t in allowed})
    rank = min(rank, len(terms), len(vectors))
    if rank <= 0:
        return []
    position = {term: i for i, term in enumerate(terms)}
    rows = [[(position[t], w) for t, w in sorted(vector.items()) if t in position] for vector in vectors]
    generator = random.Random(seed)
    # Two spare columns speed up convergence of the ones that are kept.
    width = min(rank + 2, len(terms), len(vectors))
    basis = _orthonormalize([[generator.random() - 0.5 for _ in terms] for _ in range(width)])
    for _ in range(_POWER_ITERATIONS):
        images = []
        for unit in basis:
            image = [0.0] * len(terms)
            for row in rows:
                activation = sum(weight * unit[i] for i, weight in row)
                for i, weight in row:
                    image[i] += activation * weight
            images.append(image)
        basis = _orthonormalize(images)
    return [{terms[i]: value for i, value in enumerate(unit) if value} for unit in basis[:rank]]


def _default_rank(count: int) -> int:
    return min(6, max(1, count // 10)) if count >= 4 else 0


def _unit(vector: SparseVector) -> SparseVector:
    norm = math.sqrt(math.fsum(weight * weight for weight in vector.values()))
    return {term: weight / norm for term, weight in vector.items()} if norm > 0 else {}


def _valid_unit_interval(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1


# --------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class _Scored:
    score: float
    semantic: float
    lexical: float
    position: int


class SkillSightIndex:
    """Immutable after `build`, so threads can share one index."""

    def __init__(self, tools: tuple[ToolDescriptor, ...]):
        self.tools = tools
        self.vocabulary: dict[str, int] = {}
        self.idf: list[float] = []
        self.evidence: list[float] = []  # IDF times the share not explained by `basis`
        self.basis: list[SparseVector] = []
        self._unseen_idf = math.log(1 + len(tools)) + 1.0
        self._postings: dict[int, list[tuple[int, float]]] = {}
        self._lexical_postings: dict[int, list[tuple[int, float]]] = {}
        self._term_loadings: dict[int, tuple[float, ...]] = {}
        self._tool_loadings: list[tuple[float, ...]] = []
        self._tool_norms: list[float] = []
        self._identifiers: dict[str, frozenset[int]] = {}

    @property
    def boilerplate_rank(self) -> int:
        return len(self.basis)

    @classmethod
    def build(
        cls,
        tools: Iterable[ToolDescriptor | Mapping[str, Any]],
        *,
        boilerplate_rank: int | None = None,
        max_vocab: int = 4096,
    ) -> SkillSightIndex:
        """Index a catalog. `boilerplate_rank=0` turns calibration off."""
        descriptors = tuple(_descriptor(tool) for tool in tools)
        if len(descriptors) > MAX_TOOLS:
            raise AutoError("SKILLSIGHT_TOO_MANY_TOOLS")
        if len({tool.id for tool in descriptors}) != len(descriptors):
            raise AutoError("SKILLSIGHT_DUPLICATE_ID")
        rank = _default_rank(len(descriptors)) if boilerplate_rank is None else boilerplate_rank
        if type(rank) is not int or not 0 <= rank <= MAX_BOILERPLATE_RANK:
            raise AutoError("SKILLSIGHT_RANK_INVALID")
        if type(max_vocab) is not int or max_vocab < 1:
            raise AutoError("SKILLSIGHT_VOCAB_INVALID")
        index = cls(descriptors)
        index._fit(rank, max_vocab)
        index._index_identifiers()
        return index

    def _fit(self, rank: int, max_vocab: int) -> None:
        count = len(self.tools)
        names, bodies = [], []
        for tool in self.tools:
            labels = (tool.id, tool.name, *tool.aliases, *tool.tags)
            # A set: an id repeated as the name is not extra evidence.
            names.append({term for label in labels for term in _identifier_terms(_normalize(label))})
            bodies.append(Counter(_description_terms(_normalize(tool.description[:MAX_DESCRIPTION_CHARS]))))
        frequency = Counter(term for name, body in zip(names, bodies) for term in name | body.keys())
        in_names = set().union(*names)
        # When the vocabulary is full, keep name terms, then words, then common phrases.
        kept = sorted(frequency, key=lambda t: (t not in in_names, " " in t, -frequency[t], t))[:max_vocab]
        self.vocabulary = {term: i for i, term in enumerate(sorted(kept))}
        ordered = list(self.vocabulary)
        self.idf = [math.log((1 + count) / (1 + frequency[term])) + 1.0 for term in ordered]

        vectors = [self._tool_vector(name, body) for name, body in zip(names, bodies)]
        floor = max(2, math.ceil(GENERIC_DOCUMENT_RATIO * count))
        generic = [i for i, term in enumerate(ordered) if frequency[term] >= floor]
        self.basis = estimate_boilerplate_basis(vectors, rank, generic_terms=generic)
        self._term_loadings = {
            term: tuple(unit.get(term, 0.0) for unit in self.basis)
            for term in sorted({t for unit in self.basis for t in unit})
        }
        lengths = [sum(body.values()) for body in bodies]
        average = max(1.0, sum(lengths) / max(1, count))
        for position, (vector, name) in enumerate(zip(vectors, names)):
            stretch = 1.0 - LENGTH_NORMALIZATION + LENGTH_NORMALIZATION * lengths[position] / average
            self._add_tool(position, vector, name, ordered, DESCRIPTION_MATCH / max(1.0, stretch))
        self._calibrate_evidence(vectors)

    def _tool_vector(self, name: set[str], body: Counter) -> SparseVector:
        vector = {}
        for term in sorted(name | body.keys()):
            i = self.vocabulary.get(term)
            if i is not None:
                mentions = body[term] + (NAME_TERM_COUNT if term in name else 0.0)
                vector[i] = (1.0 + math.log(mentions)) * self.idf[i]
        return _unit(vector)

    def _calibrate_evidence(self, vectors: Sequence[SparseVector]) -> None:
        """Discount each word by how much of its catalog weight is shared wording.

        A word that occurs only inside a repeated template is almost fully
        explained by the subspace. An equally frequent word that occurs across
        templates is not, and keeps its IDF.
        """
        present = [0.0] * len(self.idf)
        remaining = [0.0] * len(self.idf)
        for vector, loadings in zip(vectors, self._tool_loadings):
            for term, weight in vector.items():
                shared = sum(a * b for a, b in zip(loadings, self._term_loadings.get(term, ())))
                present[term] += weight * weight
                remaining[term] += (weight - shared) ** 2
        self.evidence = [
            idf * min(1.0, left / total) if total > 0 else idf
            for idf, left, total in zip(self.idf, remaining, present)
        ]

    def _add_tool(self, position: int, vector: SparseVector, name: set[str], ordered: Sequence[str],
                  description_credit: float) -> None:
        loadings = self._loadings(vector)
        self._tool_loadings.append(loadings)
        self._tool_norms.append(math.sqrt(max(0.0, 1.0 - _dot(loadings, loadings))) if vector else 0.0)
        for i, weight in vector.items():
            self._postings.setdefault(i, []).append((position, weight))
            if " " not in ordered[i]:
                credit = 1.0 if ordered[i] in name else description_credit
                self._lexical_postings.setdefault(i, []).append((position, credit))

    def _loadings(self, vector: Mapping[int, float]) -> tuple[float, ...]:
        """B^T v."""
        totals = [0.0] * len(self.basis)
        for term, weight in vector.items():
            for j, loading in enumerate(self._term_loadings.get(term, ())):
                totals[j] += weight * loading
        return tuple(totals)

    def _index_identifiers(self) -> None:
        """Map each spelling to its owners. An id outranks a name, and a name an alias."""
        for labels in (lambda t: (t.id,), lambda t: (t.name,), lambda t: t.aliases):
            level: dict[str, set[int]] = {}
            for position, tool in enumerate(self.tools):
                for label in labels(tool):
                    if spelling := _spelling(label):
                        level.setdefault(spelling, set()).add(position)
            for spelling, owners in level.items():
                self._identifiers.setdefault(spelling, frozenset(owners))

    # -- queries -----------------------------------------------------------

    def _clause_counts(self, text: str) -> tuple[Counter, set[str]]:
        """Term counts (words and catalog bigrams) and the distinct non-stopword words of one text."""
        words = _words(text, self.vocabulary)
        counts = Counter(word for word in words if word not in _STOPWORDS)
        counts.update(pair for pair in _bigrams(words) if pair in self.vocabulary)
        return counts, {word for word in words if word not in _STOPWORDS}

    def _vector_from_weights(self, weights: Mapping[str, float]) -> SparseVector:
        """Unit-norm sparse vector from per-term weights; unseen words stay in the norm."""
        known: SparseVector = {}
        unseen = 0.0
        for term in sorted(weights):
            weight = weights[term]
            i = self.vocabulary.get(term)
            if i is None:
                unseen += (weight * self._unseen_idf) ** 2
            else:
                known[i] = weight * self.idf[i]
        norm = math.sqrt(unseen + math.fsum(w * w for w in known.values()))
        if norm == 0:
            return {}
        return {i: weight / norm for i, weight in known.items()}

    def _query_vector(self, text: str) -> SparseVector:
        """Return the known terms of a query whose full norm is 1.

        Words the catalog has never seen stay in the norm. A query that is
        mostly about something else therefore cannot look like a close match.
        """
        counts, _words_seen = self._clause_counts(text)
        return self._vector_from_weights({t: 1.0 + math.log(c) for t, c in counts.items()})

    def _weighted_inputs(self, clauses: Sequence[tuple[str, float]]) -> tuple[SparseVector, dict[str, float], str]:
        """``(vector, word weights, joined text)`` of clauses ``(text, weight)``.

        A term's weight is the sum over clauses of ``w * (1 + ln count)``; a word's lexical weight
        is the largest ``w`` of the clauses that contain it. One clause with weight 1 gives
        exactly what ``shortlist`` uses for the same text.
        """
        tf: dict[str, float] = {}
        word_weight: dict[str, float] = {}
        kept: list[str] = []
        for raw, weight in clauses:
            if not weight > 0:
                continue
            text = _normalize(raw[:MAX_QUERY_CHARS])
            kept.append(text)
            counts, words_seen = self._clause_counts(text)
            for term, count in counts.items():
                tf[term] = tf.get(term, 0.0) + weight * (1.0 + math.log(count))
            for word in words_seen:
                word_weight[word] = max(word_weight.get(word, 0.0), weight)
        return self._vector_from_weights(tf), word_weight, " ".join(kept)

    def project_query(self, query: str) -> SparseVector:
        """Return q_perp over the index vocabulary, before its final scaling."""
        vector = self._query_vector(_normalize(query[:MAX_QUERY_CHARS]))
        result = dict(vector)
        for loading, unit in zip(self._loadings(vector), self.basis):
            for term, weight in unit.items():
                result[term] = result.get(term, 0.0) - loading * weight
        return result

    def _semantic_scores(self, vector: SparseVector) -> list[float]:
        """Cosine of q_perp and every d_perp, clamped to [0, 1]."""
        loadings = self._loadings(vector)
        query_norm = math.sqrt(max(0.0, 1.0 - _dot(loadings, loadings)))
        scores = [0.0] * len(self.tools)
        if not vector or query_norm < 1e-6:
            return scores
        for term, weight in vector.items():
            for position, tool_weight in self._postings.get(term, ()):
                scores[position] += weight * tool_weight
        for position, norm in enumerate(self._tool_norms):
            if norm < 1e-6:
                scores[position] = 0.0
                continue
            shared = sum(a * b for a, b in zip(loadings, self._tool_loadings[position]))
            scores[position] = min(1.0, max(0.0, (scores[position] - shared) / (query_norm * norm)))
        return scores

    def _lexical_scores(self, text: str) -> list[float]:
        """Share of the query's distinctive words that each tool contains."""
        _counts, words_seen = self._clause_counts(text)
        return self._lexical_scores_weighted({word: 1.0 for word in words_seen})

    def _lexical_scores_weighted(self, word_weight: Mapping[str, float]) -> list[float]:
        """As ``_lexical_scores``, each word counting by its clause weight."""
        scores = [0.0] * len(self.tools)
        total = 0.0
        for word in sorted(word_weight):
            weight = word_weight[word]
            i = self.vocabulary.get(word)
            if i is None:
                total += weight * self._unseen_idf
                continue
            evidence = self.evidence[i] * weight
            total += evidence
            for position, credit in self._lexical_postings.get(i, ()):
                scores[position] += evidence * credit
        # At least one full word of evidence: shared wording alone cannot score high.
        total = max(total, 1.0)
        return [score / total for score in scores]

    def _exact_matches(self, text: str) -> frozenset[int]:
        """Tools the query names explicitly.

        The whole query may be an identifier. Inside a sentence only a compound
        identifier (`git-commit`) or a marked one (`/search`) counts, because a
        plain word such as "search" is usually just a word.
        """
        whole = self._identifiers.get(_spelling(text))
        if whole:
            return whole
        mentions = [match for match in _COMPOUND.findall(text) if not match.isalnum()]
        mentions += [marked or prefixed for marked, prefixed in _MARKED.findall(text)]
        found: set[int] = set()
        for mention in mentions:
            found |= self._identifiers.get(_spelling(mention), frozenset())
        return frozenset(found)

    def shortlist(
        self,
        query: str,
        *,
        top_k: int = 12,
        margin_threshold: float = 0.22,
        score_threshold: float = 0.55,
    ) -> ShortlistResult:
        """Rank the catalog and say whether one tool is unmistakable."""
        if not isinstance(query, str):
            raise AutoError("SKILLSIGHT_QUERY_INVALID")
        if type(top_k) is not int or top_k < 1:
            raise AutoError("SKILLSIGHT_TOP_K_INVALID")
        if not _valid_unit_interval(margin_threshold) or not _valid_unit_interval(score_threshold):
            raise AutoError("SKILLSIGHT_THRESHOLD_INVALID")
        text = _normalize(query[:MAX_QUERY_CHARS])
        vector = self._query_vector(text)
        exact = self._exact_matches(text)
        ranked = []
        for position, (semantic, lexical) in enumerate(zip(self._semantic_scores(vector), self._lexical_scores(text))):
            score = 1.0 if position in exact else SEMANTIC_WEIGHT * semantic + LEXICAL_WEIGHT * lexical
            ranked.append(_Scored(score, semantic, lexical, position))
        ranked.sort(key=lambda item: (-round(item.score, 12), self.tools[item.position].id))

        top = ranked[0].score if ranked else 0.0
        margin = top - (ranked[1].score if len(ranked) > 1 else 0.0)
        reason = self._gate(ranked, exact, margin, margin_threshold, score_threshold)
        # A refusal ("do not run X") or an unread tail must reach the next stage.
        if reason in ("EXACT_MATCH", "CLEAR_MARGIN"):
            if len(query) > MAX_QUERY_CHARS:
                reason = "QUERY_TRUNCATED"
            elif _NEGATION.search(text.lower()) and _spelling(text) not in self._identifiers:
                reason = "NEGATION_PRESENT"
        dispatch = reason in ("EXACT_MATCH", "CLEAR_MARGIN")
        return ShortlistResult(
            short_circuit=dispatch,
            mode="DISPATCH" if dispatch else "STAGE1_ROUTE",
            selected_id=self.tools[ranked[0].position].id if dispatch else None,
            candidates=tuple(self._candidate(item, item.position in exact) for item in ranked[:top_k]),
            ambiguous=not dispatch,
            reason=reason,
            top_score=round(top, 6),
            margin=round(margin, 6),
        )

    def shortlist_weighted(
        self,
        clauses: Sequence[tuple[str, float]],
        *,
        top_k: int = 12,
        margin_threshold: float = 0.22,
        score_threshold: float = 0.55,
    ) -> ShortlistResult:
        """``shortlist`` over clauses that count by weight (a past reference counts less).

        ``shortlist_weighted([(q, 1.0)])`` gives the same ranking and scores as ``shortlist(q)``.
        """
        if type(top_k) is not int or top_k < 1:
            raise AutoError("SKILLSIGHT_TOP_K_INVALID")
        if not _valid_unit_interval(margin_threshold) or not _valid_unit_interval(score_threshold):
            raise AutoError("SKILLSIGHT_THRESHOLD_INVALID")
        if not all(isinstance(text, str) for text, _w in clauses):
            raise AutoError("SKILLSIGHT_QUERY_INVALID")
        vector, word_weight, text = self._weighted_inputs(clauses)
        exact = self._exact_matches(text)
        ranked = []
        for position, (semantic, lexical) in enumerate(
                zip(self._semantic_scores(vector), self._lexical_scores_weighted(word_weight))):
            score = 1.0 if position in exact else SEMANTIC_WEIGHT * semantic + LEXICAL_WEIGHT * lexical
            ranked.append(_Scored(score, semantic, lexical, position))
        ranked.sort(key=lambda item: (-round(item.score, 12), self.tools[item.position].id))
        top = ranked[0].score if ranked else 0.0
        margin = top - (ranked[1].score if len(ranked) > 1 else 0.0)
        reason = self._gate(ranked, exact, margin, margin_threshold, score_threshold)
        dispatch = reason in ("EXACT_MATCH", "CLEAR_MARGIN")
        return ShortlistResult(
            short_circuit=dispatch,
            mode="DISPATCH" if dispatch else "STAGE1_ROUTE",
            selected_id=self.tools[ranked[0].position].id if dispatch else None,
            candidates=tuple(self._candidate(item, item.position in exact) for item in ranked[:top_k]),
            ambiguous=not dispatch,
            reason=reason,
            top_score=round(top, 6),
            margin=round(margin, 6),
        )

    @staticmethod
    def _gate(ranked: Sequence[_Scored], exact: frozenset[int], margin: float,
              margin_threshold: float, score_threshold: float) -> str:
        if not ranked:
            return "EMPTY_CATALOG"
        if exact:
            return "EXACT_MATCH" if len(exact) == 1 else "MULTIPLE_EXACT_MATCHES"
        top = ranked[0]
        if top.lexical <= 0:
            return "NO_LEXICAL_EVIDENCE"
        if top.score < score_threshold:
            return "LOW_SCORE"
        return "CLEAR_MARGIN" if margin >= margin_threshold else "NARROW_MARGIN"

    def _candidate(self, item: _Scored, exact: bool) -> ShortlistCandidate:
        tool = self.tools[item.position]
        return ShortlistCandidate(
            id=tool.id, name=tool.name, kind=tool.kind, score=round(item.score, 6),
            semantic=round(item.semantic, 6), lexical=round(item.lexical, 6), exact=exact,
            required_args=tool.required_args, companion_ids=tool.companion_ids,
        )
