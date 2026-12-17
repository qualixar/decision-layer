"""Tests for the Stage 0 SkillSight index (pure stdlib, no model, no network)."""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.common import AutoError  # noqa: E402
from jev_auto.v2 import skillsight  # noqa: E402
from jev_auto.v2.skillsight import (  # noqa: E402
    SkillSightIndex,
    ToolDescriptor,
    estimate_boilerplate_basis,
)

# Five wordings that real catalogs repeat. Each tool uses one of them.
TEMPLATES = (
    "Use this skill whenever the user asks to work with files or data in the current project workspace. "
    "It helps you complete the task safely and returns a clear summary of the result.",
    "This tool provides a simple interface to run an operation against the connected service account. "
    "Always check the required input before calling this tool and report any error to the user.",
    "Helps agents automate common developer workflows with best practices and step by step guidance. "
    "Trigger when the user mentions a related request or needs expert support for the workflow.",
    "A comprehensive assistant for teams that need reliable high quality output in production systems. "
    "Use when planning reviewing or improving existing work across the whole organization.",
    "Executes the requested action through the server and returns structured JSON output for the agent. "
    "Supports optional parameters filters and pagination when the user needs more results.",
)
OBJECTS = (
    "invoice", "calendar", "database", "container", "spreadsheet", "podcast", "firewall", "thumbnail",
    "contract", "payroll", "repository", "telescope", "warehouse", "passport", "satellite", "recipe",
    "dashboard", "certificate", "subtitle", "battery",
)
VERBS = ("archive", "translate", "validate", "merge", "schedule", "encrypt", "compare", "publish", "rotate", "rename")


def boilerplate_catalog() -> list[dict]:
    """200 tools. Wording, object and verb are each shared; only the pair is unique."""
    return [
        {
            "id": f"t{number:03d}",
            "name": f"tool {number}",
            "description": f"{TEMPLATES[(i + 3 * j) % 5]} Can {verb} one {noun}.",
        }
        for number, (i, noun, j, verb) in enumerate(
            (i, noun, j, verb) for i, noun in enumerate(OBJECTS) for j, verb in enumerate(VERBS)
        )
    ]


def wordy_queries(catalog: list[dict]) -> list[tuple[str, str]]:
    """Each request borrows six words of wording that its own target does not use."""
    queries = []
    for number, tool in enumerate(catalog):
        verb, noun = re.search(r"Can (\w+) one (\w+)\.", tool["description"]).groups()
        others = [t for t in TEMPLATES if not tool["description"].startswith(t)]
        words = others[number % 4].split()[number % 8:number % 8 + 6]
        queries.append((f"{' '.join(words)} {verb} {noun}", tool["id"]))
    return queries


class RawTfIdf:
    """Plain TF-IDF cosine baseline, written independently of the index."""

    def __init__(self, catalog: list[dict]):
        self.ids = [tool["id"] for tool in catalog]
        documents = [Counter(self.words(f"{tool['name']} {tool['description']}")) for tool in catalog]
        frequency = Counter(word for document in documents for word in document)
        self.idf = {w: math.log((1 + len(catalog)) / (1 + n)) + 1 for w, n in frequency.items()}
        self.vectors = [self.vector(document) for document in documents]

    @staticmethod
    def words(text: str) -> list[str]:
        return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in skillsight._STOPWORDS]

    def vector(self, counts: Counter) -> dict[str, float]:
        raw = {w: (1 + math.log(n)) * self.idf[w] for w, n in counts.items() if w in self.idf}
        norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
        return {w: v / norm for w, v in raw.items()}

    def rank(self, query: str) -> list[str]:
        vector = self.vector(Counter(self.words(query)))
        scores = [sum(v * d.get(w, 0.0) for w, v in vector.items()) for d in self.vectors]
        return [tool for _, tool in sorted(zip(scores, self.ids), key=lambda pair: (-pair[0], pair[1]))]


def accuracy(rankings: list[tuple[list[str], str]], k: int) -> float:
    return sum(target in ranking[:k] for ranking, target in rankings) / len(rankings)


SMALL = [
    ToolDescriptor("git-commit", "Git Commit", "Record staged changes in the repository", aliases=("gc-save",),
                   required_args=("message",), companion_ids=("git-push",)),
    ToolDescriptor("git-push", "Git Push", "Upload local commits to the remote repository"),
    ToolDescriptor("search", "search", "Find text in the project", kind="skill"),
    ToolDescriptor("weather_lookup", "Weather", "Report the forecast for a city", tags=("meteorology",)),
]


@pytest.fixture(scope="module")
def catalog() -> list[dict]:
    return boilerplate_catalog()


@pytest.fixture(scope="module")
def index(catalog) -> SkillSightIndex:
    return SkillSightIndex.build(catalog)


@pytest.fixture(scope="module")
def small() -> SkillSightIndex:
    return SkillSightIndex.build(SMALL)


def sparse_dot(left, right) -> float:
    return sum(weight * right.get(term, 0.0) for term, weight in left.items())


# -- boilerplate subspace ---------------------------------------------------

def test_basis_is_orthonormal(index):
    assert index.boilerplate_rank == 6
    for i, left in enumerate(index.basis):
        for j, right in enumerate(index.basis):
            assert sparse_dot(left, right) == pytest.approx(float(i == j), abs=1e-9)


def test_projected_query_is_orthogonal_to_the_basis(index, catalog):
    for query, _ in wordy_queries(catalog)[::17]:
        projected = index.project_query(query)
        assert any(abs(weight) > 0.01 for weight in projected.values())
        for unit in index.basis:
            assert sparse_dot(unit, projected) == pytest.approx(0.0, abs=1e-9)


def test_basis_finds_the_dominant_shared_direction():
    shared = {0: 0.6, 1: 0.8}
    vectors = [{**{t: 0.9 * w for t, w in shared.items()}, 2 + i: 0.43} for i in range(8)]
    (unit,) = estimate_boilerplate_basis(vectors, 1)
    assert abs(sparse_dot(unit, shared)) > 0.98


def test_basis_stays_on_generic_terms_and_respects_the_true_rank():
    vectors = [{0: 1.0, 1: 1.0, 2 + i: 5.0} for i in range(5)]
    basis = estimate_boilerplate_basis(vectors, 3, generic_terms=[0, 1])
    assert len(basis) == 1 and set(basis[0]) == {0, 1}
    assert estimate_boilerplate_basis(vectors, 0) == []
    assert estimate_boilerplate_basis([], 3) == []


def test_factored_scores_equal_an_explicit_projection(index, catalog):
    """The inverted-index shortcut must match cosine(q_perp, d_perp) computed in full."""
    query = wordy_queries(catalog)[42][0]
    fast = index._semantic_scores(index._query_vector(query))
    vectors = [{} for _ in catalog]
    for term, postings in index._postings.items():
        for position, weight in postings:
            vectors[position][term] = weight
    projected_query = index.project_query(query)
    query_norm = math.sqrt(sum(w * w for w in projected_query.values()))
    for position in range(0, 200, 13):
        document = dict(vectors[position])
        for unit in index.basis:
            overlap = sparse_dot(unit, vectors[position])
            for term, weight in unit.items():
                document[term] = document.get(term, 0.0) - overlap * weight
        norm = math.sqrt(sum(w * w for w in document.values()))
        expected = max(0.0, sparse_dot(projected_query, document) / (query_norm * norm))
        assert fast[position] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("count,rank", [(1, 0), (3, 0), (4, 1), (20, 2), (200, 6)])
def test_default_rank(count, rank):
    assert skillsight._default_rank(count) == rank


# -- retrieval quality -------------------------------------------------------

def test_calibration_beats_raw_tfidf(index, catalog):
    queries = wordy_queries(catalog)
    baseline = RawTfIdf(catalog)
    raw = [(baseline.rank(query), target) for query, target in queries]
    ours = [([c.id for c in index.shortlist(query).candidates], target) for query, target in queries]
    print(f"\ntop-1 raw={accuracy(raw, 1):.3f} skillsight={accuracy(ours, 1):.3f} | "
          f"recall@12 raw={accuracy(raw, 12):.3f} skillsight={accuracy(ours, 12):.3f}")
    assert accuracy(ours, 1) > accuracy(raw, 1)
    assert accuracy(ours, 12) > accuracy(raw, 12)
    assert accuracy(ours, 12) >= 0.95


def test_projection_itself_improves_the_semantic_score(index, catalog):
    """Same index, same terms: only the rank differs, so the gain is the projection's."""
    uncalibrated = SkillSightIndex.build(catalog, boilerplate_rank=0)
    assert uncalibrated.boilerplate_rank == 0

    def rankings(which):
        for query, target in wordy_queries(catalog):
            scores = which._semantic_scores(which._query_vector(query))
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            yield [catalog[i]["id"] for i in order[:12]], target

    before, after = list(rankings(uncalibrated)), list(rankings(index))
    print(f"\nsemantic only: top-1 {accuracy(before, 1):.3f} -> {accuracy(after, 1):.3f}, "
          f"recall@12 {accuracy(before, 12):.3f} -> {accuracy(after, 12):.3f}")
    assert accuracy(after, 1) > accuracy(before, 1)
    assert accuracy(after, 12) > accuracy(before, 12)


# -- dispatch gate -----------------------------------------------------------

@pytest.mark.parametrize("query", [
    "git-commit", "Git Commit", "gc-save", "run git-commit now", "please use /git_commit.", "call `GC-Save` on this",
])
def test_explicit_names_dispatch(small, query):
    result = small.shortlist(query)
    assert (result.mode, result.selected_id, result.reason) == ("DISPATCH", "git-commit", "EXACT_MATCH")
    assert result.short_circuit and not result.ambiguous
    assert result.candidates[0].exact and result.candidates[0].score == 1.0
    assert result.candidates[0].required_args == ("message",)
    assert result.candidates[0].companion_ids == ("git-push",)


def test_exact_id_dispatches_in_the_large_catalog(index):
    result = index.shortlist("t137")
    assert result.mode == "DISPATCH" and result.selected_id == "t137"


def test_clear_margin_dispatches_without_an_exact_name(small):
    result = small.shortlist("weather forecast for a city")
    assert (result.selected_id, result.reason) == ("weather_lookup", "CLEAR_MARGIN")
    assert result.margin >= 0.22 and result.top_score >= 0.55


def test_a_plain_word_in_a_sentence_is_not_an_exact_name(small):
    assert not any(c.exact for c in small.shortlist("we search for meaning in old poems").candidates)
    assert small.shortlist("search").selected_id == "search"
    assert small.shortlist("use /search here").selected_id == "search"


@pytest.mark.parametrize("query", [
    "do not run git-commit", "don't use git-commit", "never call git-commit", "anything except git-commit",
])
def test_a_negated_name_goes_to_stage_1(small, query):
    result = small.shortlist(query)
    assert result.mode == "STAGE1_ROUTE" and result.selected_id is None
    assert result.reason == "NEGATION_PRESENT"


def test_two_explicit_names_are_ambiguous(small):
    result = small.shortlist("git-commit then git-push")
    assert result.ambiguous and result.reason == "MULTIPLE_EXACT_MATCHES"
    assert {c.id for c in result.candidates[:2]} == {"git-commit", "git-push"}


def test_an_alias_cannot_take_over_another_tools_id():
    index = SkillSightIndex.build([
        {"id": "deploy-app", "description": "Ship a release"},
        {"id": "other", "description": "Unrelated helper", "aliases": ["deploy-app"]},
    ])
    assert index.shortlist("deploy-app").selected_id == "deploy-app"


def test_a_shared_alias_is_ambiguous():
    index = SkillSightIndex.build([
        {"id": "one", "description": "First", "aliases": ["ship-it"]},
        {"id": "two", "description": "Second", "aliases": ["ship-it"]},
    ])
    assert index.shortlist("ship-it").reason == "MULTIPLE_EXACT_MATCHES"


def test_ambiguous_query_routes_twelve_ordered_candidates(index):
    result = index.shortlist("do something with an invoice")
    assert (result.mode, result.short_circuit, result.ambiguous) == ("STAGE1_ROUTE", False, True)
    assert result.selected_id is None and len(result.candidates) == 12
    scores = [candidate.score for candidate in result.candidates]
    assert scores == sorted(scores, reverse=True)
    assert {c.id for c in result.candidates[:10]} == {f"t{n:03d}" for n in range(10)}


@pytest.mark.parametrize("query", [
    "", "   ", "\n\t", "???!!", "the of and", "zxqv blorptang fnord", "\x00", "🙂🙂", "मौसम कैसा है",
    "use this skill whenever the user asks",
])
def test_empty_or_meaningless_queries_never_dispatch(index, small, query):
    for which in (index, small):
        result = which.shortlist(query)
        assert result.mode == "STAGE1_ROUTE" and result.ambiguous and result.selected_id is None
        assert len(result.candidates) == min(12, len(which.tools))


def test_no_lexical_evidence_means_no_dispatch_even_at_zero_thresholds(small):
    result = small.shortlist("zxqv", score_threshold=0, margin_threshold=0)
    assert result.reason == "NO_LEXICAL_EVIDENCE" and not result.short_circuit


def test_unseen_words_hold_back_a_dispatch(small):
    assert small.shortlist("weather forecast").short_circuit
    assert not small.shortlist("weather forecast quarterly revenue of my bakery chain").short_circuit


def test_an_overlong_query_is_bounded_and_never_dispatches(small):
    result = small.shortlist("git-commit " + "x" * 100_000 + " do not run it")
    assert result.mode == "STAGE1_ROUTE" and result.reason == "QUERY_TRUNCATED"


# -- inputs ------------------------------------------------------------------

def test_small_catalogs():
    empty = SkillSightIndex.build([]).shortlist("anything")
    assert empty.candidates == () and empty.reason == "EMPTY_CATALOG" and empty.ambiguous
    single = SkillSightIndex.build([{"id": "only", "description": "Resize an image"}])
    assert single.shortlist("resize image").selected_id == "only"
    assert single.shortlist("bake bread").selected_id is None


def test_identical_descriptions_never_dispatch_and_tie_by_id():
    index = SkillSightIndex.build([{"id": i, "description": "Resize an image"} for i in "dbeca"])
    result = index.shortlist("resize image")
    assert not result.short_circuit and [c.id for c in result.candidates] == list("abcde")


@pytest.mark.parametrize("tools,code", [
    ([{"id": "a"}, {"id": "a"}], "SKILLSIGHT_DUPLICATE_ID"),
    ([{"id": " "}], "SKILLSIGHT_TOOL_INVALID"),
    ([{"name": "no id"}], "SKILLSIGHT_TOOL_INVALID"),
    ([{"id": 7}], "SKILLSIGHT_TOOL_INVALID"),
    ([{"id": "a", "description": 1}], "SKILLSIGHT_TOOL_INVALID"),
    ([{"id": "a", "aliases": "abc"}], "SKILLSIGHT_TOOL_INVALID"),
    ([{"id": "a", "tags": [1]}], "SKILLSIGHT_TOOL_INVALID"),
])
def test_invalid_tools_are_refused(tools, code):
    with pytest.raises(AutoError, match=code):
        SkillSightIndex.build(tools)


@pytest.mark.parametrize("options,code", [
    ({"boilerplate_rank": -1}, "SKILLSIGHT_RANK_INVALID"),
    ({"boilerplate_rank": True}, "SKILLSIGHT_RANK_INVALID"),
    ({"max_vocab": 0}, "SKILLSIGHT_VOCAB_INVALID"),
])
def test_invalid_build_options_are_refused(options, code):
    with pytest.raises(AutoError, match=code):
        SkillSightIndex.build(SMALL, **options)


def test_too_many_tools_are_refused(monkeypatch):
    monkeypatch.setattr(skillsight, "MAX_TOOLS", 3)
    with pytest.raises(AutoError, match="SKILLSIGHT_TOO_MANY_TOOLS"):
        SkillSightIndex.build(SMALL)


@pytest.mark.parametrize("query,options,code", [
    (None, {}, "SKILLSIGHT_QUERY_INVALID"),
    ("x", {"top_k": 0}, "SKILLSIGHT_TOP_K_INVALID"),
    ("x", {"margin_threshold": math.nan}, "SKILLSIGHT_THRESHOLD_INVALID"),
    ("x", {"score_threshold": 2}, "SKILLSIGHT_THRESHOLD_INVALID"),
])
def test_invalid_shortlist_options_are_refused(small, query, options, code):
    with pytest.raises(AutoError, match=code):
        small.shortlist(query, **options)


def test_vocabulary_cap_keeps_name_terms(catalog):
    index = SkillSightIndex.build([*SMALL, *catalog], max_vocab=450)
    assert len(index.vocabulary) == 450
    assert {"commit", "weather", "meteorology"} <= set(index.vocabulary)


def test_joined_and_split_spellings_find_the_same_tool():
    index = SkillSightIndex.build([
        {"id": "a", "description": "Open issues on GitHub"}, {"id": "b", "description": "Bake sourdough bread"},
    ])
    lower, camel = (index.shortlist(query).candidates[0] for query in ("github issues", "GitHub issues"))
    assert lower == camel
    assert lower.id == "a" and lower.lexical > 0.6


def test_shared_wording_loses_its_lexical_evidence(index):
    weight = {word: index.evidence[index.vocabulary[word]] for word in ("workspace", "organization", "invoice")}
    assert weight["workspace"] < 0.01 and weight["organization"] < 0.01
    assert weight["invoice"] > 3


def test_camel_kebab_and_snake_names_share_terms():
    index = SkillSightIndex.build([{"id": "createIssueComment"}, {"id": "delete_branch"}])
    assert {"create", "issue", "comment", "create issue", "delete branch"} <= set(index.vocabulary)
    assert index.shortlist("create an issue comment").candidates[0].id == "createIssueComment"


def test_result_serializes_to_json(small):
    data = json.loads(json.dumps(small.shortlist("git-push").to_dict()))
    assert data["selected_id"] == "git-push" and data["candidates"][0]["id"] == "git-push"


# -- determinism, dependencies, speed ----------------------------------------

def test_results_do_not_depend_on_hash_order():
    script = (
        "import sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]\n"
        "from tests.v2.test_skillsight import boilerplate_catalog, wordy_queries, SkillSightIndex\n"
        "tools = boilerplate_catalog(); index = SkillSightIndex.build(tools)\n"
        "print([index.shortlist(q).to_dict() for q, _ in wordy_queries(tools)[:20]], index.basis)\n"
    )
    outputs = {
        subprocess.run([sys.executable, "-c", script, str(ROOT), str(RUNTIME)], capture_output=True, check=True,
                       env={**os.environ, "PYTHONHASHSEED": seed}).stdout
        for seed in ("0", "1", "4242")
    }
    assert len(outputs) == 1 and len(outputs.pop()) > 1000


def test_module_imports_only_the_standard_library():
    tree = ast.parse(Path(skillsight.__file__).read_text())
    absolute = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    absolute |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0}
    assert absolute <= set(sys.stdlib_module_names)


def test_average_query_latency_is_under_three_milliseconds(index, catalog):
    queries = [query for query, _ in wordy_queries(catalog)]
    index.shortlist(queries[0])
    samples = []
    for query in queries:
        started = time.perf_counter()
        index.shortlist(query)
        samples.append((time.perf_counter() - started) * 1000)
    samples.sort()
    average = sum(samples) / len(samples)
    print(f"\nlatency over {len(samples)} queries, 200 tools: avg={average:.3f} ms "
          f"p50={samples[100]:.3f} ms p95={samples[190]:.3f} ms max={samples[-1]:.3f} ms")
    assert average < 3.0
