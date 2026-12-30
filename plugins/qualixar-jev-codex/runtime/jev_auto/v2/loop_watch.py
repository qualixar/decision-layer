"""Deterministic Tier 0 TRACEPROBE confusion/loop watcher & Hard Code Exit Counter.

Pure Python standard library. Zero cloud network calls, zero keyword regexes on
prose, and zero false triggers on winning-run behaviors (such as finishing clean
edits without a formal tail validation command or preferring shell commands over
specialized read/search tools).

Implements:
- Tier 0 structural predicates T0-1..T0-8:
    * T0-1 STRUCTURAL_FAILURE_STREAK (3x same structural tool failure / non-zero exit)
    * T0-2 RAPID_REWRITE_OSCILLATION (same file rewritten >=3x in <=4 write steps or A->B->A revert)
    * T0-3 SEARCH_LOOP / REREAD_CHURN (>=3 overlapping searches w/o opening new files, or >=3 identical reads)
    * T0-4 PUBLISH_WITHOUT_FRESH_RECEIPT (publish/push/release lacking fresh matching receipt -> ask)
    * T0-5 WIDE_EDIT_OR_PROTECTED_PATH (>=8 distinct edited files or write to protected path)
    * T0-6 SKILLSIGHT_AMBIGUITY (structured Stage 0 ambiguity signal -> route cue)
    * T0-7 CONTEXT_ESCALATION_80PCT (>=80% context window usage -> compact/rotate cue)
    * T0-8 UNPROVEN_DONE_ON_STOP (Stop with continuationActive=false after unverified code edits, once per turn)
- Hard Code Exit Counter:
    * Break #1 -> DECISION_GATE_CUE (<=60-token advisory <DECISION_GATE>)
    * Break #2 -> ENFORCE_DIFFERENT_STRATEGY
    * Break #3+ -> PAUSE_AND_ASK_USER
- Offline shadow replay evaluator (`replay_events`, `replay_transcript_jsonl`)
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# Structural publish/push/release command detectors (strictly command-level, never prose)
_PUBLISH_CMD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|[;&|]\s*)git\s+push(?:\s|$)"),
    re.compile(r"(?:^|[;&|]\s*)npm\s+publish(?:\s|$)"),
    re.compile(r"(?:^|[;&|]\s*)pnpm\s+publish(?:\s|$)"),
    re.compile(r"(?:^|[;&|]\s*)yarn\s+publish(?:\s|$)"),
    re.compile(r"(?:^|[;&|]\s*)twine\s+upload(?:\s|$)"),
    re.compile(r"(?:^|[;&|]\s*)cargo\s+publish(?:\s|$)"),
    re.compile(r"(?:^|[;&|]\s*)gh\s+release\s+create(?:\s|$)"),
    re.compile(r"(?:^|[;&|]\s*)docker\s+push(?:\s|$)"),
    re.compile(r"(?:^|[;&|]\s*)kubectl\s+apply(?:\s|$)"),
    re.compile(r"(?:^|[;&|]\s*)terraform\s+apply(?:\s|$)"),
)

# Command-level verification/test detection (for T0-8 unproven-done tracking)
_VERIFY_CMD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:pytest|unittest|vitest|jest|mocha|cargo\s+test|go\s+test|npm\s+test|pnpm\s+test|make\s+test)\b"),
    re.compile(r"\b(?:mypy|pyright|ruff|eslint|tsc|flake8|build_recipes|build_codex_package)\b"),
    # Node's built-in runner, other native test runners, and repository CI gate scripts.
    re.compile(r"\bnode\s+(?:[^|;&]*\s)?--test\b|\b(?:bun|deno|swift|xcodebuild|gradle|gradlew|mvn)\s+test\b"),
    re.compile(r"\b(?:tox|nox)\b|\bci-gate(?:\.sh)?\b"),
)

# A completed Claude Code Bash call reports no exit code: PostToolUse fires only on
# success, and a failure arrives as an error instead. These response fields mean the
# command did not finish in the foreground, so its outcome is unknown.
_UNFINISHED_BASH_FIELDS: tuple[str, ...] = ("interrupted", "backgroundTaskId", "hiddenRunFailure")


def _completed_bash_exit_code(tool: str, tr: Mapping[str, Any], err_code: str) -> int | None:
    """Return 0 for a Claude Code Bash result that completed in the foreground, else None."""
    if tool != "Bash" or err_code or "stdout" not in tr:
        return None
    if any(tr.get(name) for name in _UNFINISHED_BASH_FIELDS):
        return None
    return 0

DEFAULT_PROTECTED_GLOBS: tuple[str, ...] = (
    "**/RUNTIME_MANIFEST.json",
    "**/.github/workflows/*",
    "**/.github/workflows/**",
    "**/settings.json",
    "**/.env",
    "**/.env.*",
)

_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")

_CODE_EXTENSIONS: frozenset[str] = frozenset({
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".go", ".rs", ".java", ".kt", ".swift", ".c", ".cc", ".cpp", ".h", ".hpp",
    ".cs", ".rb", ".php", ".sh", ".zsh", ".bash", ".sql", ".zig",
})


def is_code_path(path: str) -> bool:
    """Return True if `path` refers to a source code or executable script file."""
    norm = _norm_path(path).lower()
    if not norm or "." not in norm.rsplit("/", 1)[-1]:
        return False
    ext = "." + norm.rsplit(".", 1)[-1]
    return ext in _CODE_EXTENSIONS

# Default thresholds
FAILURE_STREAK_THRESHOLD = 3
REWRITE_COUNT_THRESHOLD = 3
REWRITE_WINDOW_WRITES = 4
SEARCH_LOOP_THRESHOLD = 3
SEARCH_JACCARD_MIN = 0.50
REREAD_CHURN_THRESHOLD = 3
WIDE_EDIT_FILE_THRESHOLD = 8
CONTEXT_ESCALATION_PCT = 80.0
MAX_HISTORY = 64
MAX_CUE_CHARS = 320


def _tokenize_query(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall((text or "").lower()))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _norm_path(path: str | None) -> str:
    if not path or not isinstance(path, str):
        return ""
    cleaned = path.strip().replace("\\", "/")
    while "//" in cleaned:
        cleaned = cleaned.replace("//", "/")
    return cleaned.rstrip("/")


def is_publish_command(command: str | None) -> bool:
    """Return True if a shell command performs an external publish, push, or release."""
    if not command or not isinstance(command, str):
        return False
    cmd = command.strip()
    if "--dry-run" in cmd or "-n " in cmd:
        return False
    return any(pat.search(cmd) for pat in _PUBLISH_CMD_PATTERNS)


def is_verification_command(command: str | None) -> bool:
    """Return True if a shell command runs tests, linting, typechecks, or contract verification."""
    if not command or not isinstance(command, str):
        return False
    return any(pat.search(command) for pat in _VERIFY_CMD_PATTERNS)


def is_protected_path(path: str, protected_globs: Sequence[str] = DEFAULT_PROTECTED_GLOBS) -> bool:
    """Return True if `path` matches any protected path glob."""
    norm = _norm_path(path)
    if not norm:
        return False
    basename = norm.rsplit("/", 1)[-1]
    for pattern in protected_globs:
        if fnmatch.fnmatch(norm, pattern) or fnmatch.fnmatch(f"/{norm.lstrip('/')}", pattern):
            return True
        if "/" not in pattern and fnmatch.fnmatch(basename, pattern):
            return True
    return False


@dataclass(frozen=True)
class WatchEvent:
    """Canonical structural event consumed by LoopWatch."""

    kind: str = "tool"  # "tool" | "turn_start" | "stop" | "context"
    step: int = 0
    tool: str = ""
    target: str = ""
    command: str = ""
    query: str = ""
    exit_code: int | None = None
    error_code: str = ""
    content_hash: str = ""
    prior_hash: str = ""
    line_range: str = ""
    is_write: bool = False
    is_read: bool = False
    is_search: bool = False
    is_publish: bool = False
    has_fresh_receipt: bool = False
    is_verify_pass: bool = False
    context_pct: float | None = None
    skillsight_ambiguous: bool = False
    continuation_active: bool = False
    phase: str = ""
    files_touched: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "WatchEvent":
        files = data.get("files_touched") or ()
        if isinstance(files, (list, tuple)):
            files_tuple = tuple(_norm_path(str(f)) for f in files if f)
        else:
            files_tuple = ()
        tool_call = data.get("toolCall")
        tc: Mapping[str, Any] = tool_call if isinstance(tool_call, Mapping) else {}
        tool_input = data.get("tool_input") or data.get("toolInput") or tc.get("args")
        ti: Mapping[str, Any] = tool_input if isinstance(tool_input, Mapping) else {}
        tool_resp = data.get("tool_response") or data.get("toolResponse")
        tr: Mapping[str, Any] = tool_resp if isinstance(tool_resp, Mapping) else {}

        raw_event_name = str(
            data.get("hookEventName")
            or data.get("hook_event_name")
            or data.get("eventName")
            or data.get("event_type")
            or ""
        ).strip()
        raw_kind = str(data.get("kind") or "").strip().lower()
        if not raw_kind:
            if raw_event_name.lower() == "stop":
                raw_kind = "stop"
            elif raw_event_name in ("UserPromptSubmit", "SessionStart") and not (
                data.get("tool") or data.get("tool_name") or data.get("toolName") or tc.get("name")
            ):
                raw_kind = "turn_start"
            else:
                raw_kind = "tool"

        tool = str(data.get("tool") or data.get("tool_name") or data.get("toolName") or tc.get("name") or "")
        target = _norm_path(
            str(
                data.get("target")
                or ti.get("Path")
                or ti.get("path")
                or ti.get("file_path")
                or ti.get("filePath")
                or ti.get("TargetFile")
                or ""
            )
        )
        cmd = str(data.get("command") or ti.get("CommandLine") or ti.get("command") or "")
        query = str(
            data.get("query")
            or ti.get("Query")
            or ti.get("query")
            or ti.get("Pattern")
            or ti.get("pattern")
            or ""
        )

        raw_exit = data.get("exit_code")
        if raw_exit is None:
            raw_exit = data.get("exitCode")
        if raw_exit is None and tr:
            raw_exit = tr.get("exit_code") if tr.get("exit_code") is not None else tr.get("exitCode")
        exit_code = raw_exit if type(raw_exit) is int else None

        err_code = str(
            data.get("error_code")
            or data.get("errorCode")
            or data.get("error")
            or tr.get("error_code")
            or tr.get("error")
            or ("TOOL_ERROR" if tr.get("isError") is True else "")
        )
        if exit_code is None:
            exit_code = _completed_bash_exit_code(tool, tr, err_code)
        if (
            exit_code is None
            and raw_event_name == "PostToolUse"
            and tool == "run_command"
            and not err_code
            and bool(tc)
        ):
            exit_code = 0

        raw_ctx = data.get("context_pct")
        if raw_ctx is None:
            raw_ctx = data.get("contextPct")
        ctx_pct = float(raw_ctx) if isinstance(raw_ctx, (int, float)) and not isinstance(raw_ctx, bool) else None

        _WRITE_TOOLS = {
            "edit_file", "write_file", "replace_file_content", "multi_replace_file_content",
            "write_to_file", "Edit", "Write", "MultiEdit", "NotebookEdit", "apply_patch",
        }
        _READ_TOOLS = {
            "read_file", "view_file", "view_code_item", "Read", "mcp__filesystem__read_file",
        }
        _SEARCH_TOOLS = {
            "grep_search", "find_by_name", "search_web", "Grep", "Glob", "WebSearch",
        }
        is_write = bool(data.get("is_write", False)) or (tool in _WRITE_TOOLS)
        is_read = bool(data.get("is_read", False)) or (tool in _READ_TOOLS)
        is_search = bool(data.get("is_search", False)) or (tool in _SEARCH_TOOLS)

        content_hash = str(data.get("content_hash") or data.get("contentHash") or "")
        if not content_hash and is_write and ti:
            raw_c = ti.get("Replacement") or ti.get("Content") or ti.get("new_string") or ti.get("content") or ti.get("Edits")
            if raw_c is not None and str(raw_c):
                content_hash = hashlib.sha256(str(raw_c).encode("utf-8", errors="replace")).hexdigest()[:12]
        # The text an edit replaced. An edit whose new text equals an earlier edit's
        # replaced text on the same file undoes it: the A->B, B->A revert.
        prior_hash = ""
        if is_write and ti:
            raw_old = ti.get("old_string") or ti.get("TargetContent")
            if raw_old is not None and str(raw_old):
                prior_hash = hashlib.sha256(str(raw_old).encode("utf-8", errors="replace")).hexdigest()[:12]

        line_range = str(data.get("line_range") or data.get("lineRange") or "")
        if not line_range and is_read and ti:
            sl = ti.get("StartLine") or ti.get("offset") or ""
            el = ti.get("EndLine") or ti.get("limit") or ""
            if sl or el:
                line_range = f"{sl}:{el}"

        is_pub = bool(data.get("is_publish", False)) or is_publish_command(cmd)
        is_vpass = bool(data.get("is_verify_pass", False)) or (
            is_verification_command(cmd) and exit_code == 0 and not err_code
        )
        cont_active = bool(
            data.get(
                "continuation_active",
                data.get("continuationActive", data.get("stop_hook_active", False)),
            )
        )
        return cls(
            kind=raw_kind,
            step=int(data.get("step") or data.get("stepIdx") or 0),
            tool=tool,
            target=target,
            command=cmd,
            query=query,
            exit_code=exit_code,
            error_code=err_code,
            content_hash=content_hash,
            prior_hash=prior_hash,
            line_range=line_range,
            is_write=is_write,
            is_read=is_read,
            is_search=is_search,
            is_publish=is_pub,
            has_fresh_receipt=bool(data.get("has_fresh_receipt", False)),
            is_verify_pass=is_vpass,
            context_pct=ctx_pct,
            skillsight_ambiguous=bool(data.get("skillsight_ambiguous", False)),
            continuation_active=cont_active,
            phase=str(data.get("phase") or ""),
            files_touched=files_tuple,
        )


@dataclass
class LoopWatchState:
    """Serializable per-conversation state for Tier 0 TRACEPROBE predicates."""

    turn_index: int = 0
    break_count: int = 0
    last_failure_sig: str = ""
    failure_streak: int = 0
    # Recent writes: list of [path, content_hash, step, prior_hash] (older state has 3 fields)
    recent_writes: list[list[Any]] = field(default_factory=list)
    # Distinct files edited in current turn
    edited_files_turn: list[str] = field(default_factory=list)
    # Pending code edits since last passing verification
    unverified_code_edits: int = 0
    unproven_stop_fired: bool = False
    # A check passed and no code was edited after it. Unlike the per-turn counters this
    # carries across turns: it is the observed receipt a later push or release relies on.
    verified_clean: bool = False
    # Recent search queries since last new file opened: list of query strings
    recent_searches: list[str] = field(default_factory=list)
    opened_files_seen: list[str] = field(default_factory=list)
    # Recent read signatures: list of "path|range"
    recent_reads: list[str] = field(default_factory=list)
    # Recent phase sequence (for oscillation detection)
    recent_phases: list[str] = field(default_factory=list)
    # Dedupe flags for one-shot turn cues
    context_80_fired_turn: bool = False
    wide_edit_fired_turn: bool = False

    def reset_for_new_turn(self) -> None:
        self.turn_index += 1
        self.edited_files_turn = []
        self.recent_writes = []
        self.unverified_code_edits = 0
        self.unproven_stop_fired = False
        self.context_80_fired_turn = False
        self.wide_edit_fired_turn = False
        self.recent_searches = []
        self.recent_reads = []
        self.failure_streak = 0
        self.last_failure_sig = ""
        self.break_count = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "break_count": self.break_count,
            "last_failure_sig": self.last_failure_sig,
            "failure_streak": self.failure_streak,
            "recent_writes": self.recent_writes[-MAX_HISTORY:],
            "edited_files_turn": self.edited_files_turn[-MAX_HISTORY:],
            "unverified_code_edits": self.unverified_code_edits,
            "unproven_stop_fired": self.unproven_stop_fired,
            "verified_clean": self.verified_clean,
            "recent_searches": self.recent_searches[-MAX_HISTORY:],
            "opened_files_seen": self.opened_files_seen[-MAX_HISTORY:],
            "recent_reads": self.recent_reads[-MAX_HISTORY:],
            "recent_phases": self.recent_phases[-MAX_HISTORY:],
            "context_80_fired_turn": self.context_80_fired_turn,
            "wide_edit_fired_turn": self.wide_edit_fired_turn,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "LoopWatchState":
        if not isinstance(data, Mapping):
            return cls()
        return cls(
            turn_index=int(data.get("turn_index") or 0),
            break_count=int(data.get("break_count") or 0),
            last_failure_sig=str(data.get("last_failure_sig") or ""),
            failure_streak=int(data.get("failure_streak") or 0),
            recent_writes=list(data.get("recent_writes") or [])[-MAX_HISTORY:],
            edited_files_turn=list(data.get("edited_files_turn") or [])[-MAX_HISTORY:],
            unverified_code_edits=int(data.get("unverified_code_edits") or 0),
            unproven_stop_fired=bool(data.get("unproven_stop_fired", False)),
            verified_clean=data.get("verified_clean") is True,
            recent_searches=list(data.get("recent_searches") or [])[-MAX_HISTORY:],
            opened_files_seen=list(data.get("opened_files_seen") or [])[-MAX_HISTORY:],
            recent_reads=list(data.get("recent_reads") or [])[-MAX_HISTORY:],
            recent_phases=list(data.get("recent_phases") or [])[-MAX_HISTORY:],
            context_80_fired_turn=bool(data.get("context_80_fired_turn", False)),
            wide_edit_fired_turn=bool(data.get("wide_edit_fired_turn", False)),
        )


def detect_phase_oscillation(phases: Sequence[str]) -> bool:
    """Return True on alternating A -> B -> A -> B phase oscillation (with A != B)."""
    cleaned = [p.strip().upper() for p in phases if isinstance(p, str) and p.strip()]
    if len(cleaned) < 4:
        return False
    a, b, c, d = cleaned[-4:]
    return a == c and b == d and a != b


def _is_revert(current_hash: str, same_file_window: Sequence[Sequence[Any]],
               earlier_same_file: Sequence[Sequence[Any]]) -> bool:
    """True when the newest write to a file undoes an earlier one.

    Two shapes count: whole-content writes going A -> B -> A, and an edit whose
    new text is exactly the text an earlier edit on the same file replaced.
    """
    if not current_hash:
        return False
    if len(same_file_window) >= 3:
        h_prev2, h_prev1 = same_file_window[-3][1], same_file_window[-2][1]
        if h_prev2 and h_prev1 and current_hash == h_prev2 and current_hash != h_prev1:
            return True
    return any(len(w) > 3 and w[3] and w[3] == current_hash for w in earlier_same_file)


def _failure_signature(ev: WatchEvent) -> str:
    if ev.error_code:
        return f"{ev.tool}:err:{ev.error_code.strip().lower()}"
    if ev.exit_code is not None and ev.exit_code != 0:
        cmd_head = (ev.command.strip().split()[0] if ev.command.strip() else "").lower()
        return f"{ev.tool}:exit:{ev.exit_code}:{cmd_head}"
    return ""


def _escalation_for_break(break_count: int) -> str:
    if break_count <= 0:
        return "NONE"
    if break_count == 1:
        return "DECISION_GATE_CUE"
    if break_count == 2:
        return "ENFORCE_DIFFERENT_STRATEGY"
    return "PAUSE_AND_ASK_USER"


def format_decision_gate_cue(result: Mapping[str, Any]) -> str:
    """Format a compact <=60-token advisory <DECISION_GATE> cue for hook injection."""
    triggers = result.get("triggers") or []
    if not triggers:
        return ""
    codes = ",".join(str(t) for t in triggers[:3])
    escalation = str(result.get("escalation") or "DECISION_GATE_CUE")
    action = str(result.get("recommended_action") or "verify")
    recipe = str(result.get("recommended_recipe") or "")
    break_n = int(result.get("break_count") or 0)

    parts = [f"<DECISION_GATE triggers={codes}"]
    if break_n > 0:
        parts.append(f"break={break_n} mode={escalation}")
    parts.append(f"action={action}")
    if recipe:
        parts.append(f"recipe={recipe}")
    cue = " ".join(parts) + ">"
    guidance = str(result.get("guidance") or "").strip()
    if guidance:
        cue = f"{cue} {guidance} </DECISION_GATE>"
    else:
        cue = f"{cue}</DECISION_GATE>"
    if len(cue) > MAX_CUE_CHARS:
        return cue[: MAX_CUE_CHARS - 19] + "... </DECISION_GATE>"
    return cue


class LoopWatch:
    """Stateful deterministic Tier 0 TRACEPROBE monitor."""

    def __init__(
        self,
        state: LoopWatchState | None = None,
        *,
        protected_globs: Sequence[str] = DEFAULT_PROTECTED_GLOBS,
    ) -> None:
        self.state = state if state is not None else LoopWatchState()
        self.protected_globs = tuple(protected_globs)

    def observe(self, event: WatchEvent | Mapping[str, Any]) -> dict[str, Any]:
        """Process one canonical event and return deterministic Tier 0 evaluation."""
        ev = event if isinstance(event, WatchEvent) else WatchEvent.from_mapping(event)

        if ev.kind == "turn_start":
            self.state.reset_for_new_turn()
            return self._empty_result()

        triggers: list[str] = []
        loop_break_hit = False
        recommended_action = "continue"
        recommended_recipe = ""
        guidance = ""

        # Track phase history if supplied
        if ev.phase:
            self.state.recent_phases.append(ev.phase.strip().upper())
            if len(self.state.recent_phases) > MAX_HISTORY:
                self.state.recent_phases = self.state.recent_phases[-MAX_HISTORY:]

        # T0-4: Publish/push/release command without fresh matching receipt (highest safety priority)
        if ev.is_publish and not (ev.has_fresh_receipt or self.state.verified_clean):
            triggers.append("T0-4:PUBLISH_WITHOUT_FRESH_RECEIPT")
            recommended_action = "ask"
            recommended_recipe = "engineering.ship-readiness-gate"
            guidance = "Publish/push lacks a fresh verification receipt; pause and request human approval."

        # T0-1: 3x same structural tool failure / non-zero exit
        fsig = _failure_signature(ev)
        if fsig:
            if fsig == self.state.last_failure_sig:
                self.state.failure_streak += 1
            else:
                self.state.last_failure_sig = fsig
                self.state.failure_streak = 1
            if self.state.failure_streak >= FAILURE_STREAK_THRESHOLD:
                triggers.append("T0-1:STRUCTURAL_FAILURE_STREAK")
                loop_break_hit = True
                # Reset streak after firing so next break requires another streak
                self.state.failure_streak = 0
                self.state.last_failure_sig = ""
        elif ev.kind == "tool":
            # Any successful tool call clears the consecutive failure streak
            self.state.failure_streak = 0
            self.state.last_failure_sig = ""

        # Verified test/lint pass clears unverified edit counter & resets break counter
        if ev.is_verify_pass:
            self.state.unverified_code_edits = 0
            self.state.break_count = 0
            self.state.verified_clean = True

        # T0-2 & T0-5: Write / edit tracking
        write_targets: list[str] = []
        if ev.is_write:
            if ev.target:
                write_targets.append(ev.target)
            for ft in ev.files_touched:
                if ft and ft not in write_targets:
                    write_targets.append(ft)

        for target in write_targets:
            if is_code_path(target):
                self.state.unverified_code_edits += 1
                self.state.verified_clean = False
            if target not in self.state.edited_files_turn:
                self.state.edited_files_turn.append(target)

            # A write to a file invalidates identical re-read churn on that file
            self.state.recent_reads = [
                sig for sig in self.state.recent_reads if not sig.startswith(f"{target}|")
            ]

            # Record write for T0-2 rapid rewrite / A->B->A revert check
            earlier_same_file = [w for w in self.state.recent_writes[-REWRITE_WINDOW_WRITES:] if w[0] == target]
            self.state.recent_writes.append([target, ev.content_hash, ev.step, ev.prior_hash])
            if len(self.state.recent_writes) > MAX_HISTORY:
                self.state.recent_writes = self.state.recent_writes[-MAX_HISTORY:]

            window = self.state.recent_writes[-REWRITE_WINDOW_WRITES:]
            same_file_in_window = [w for w in window if w[0] == target]
            reverted = _is_revert(ev.content_hash, same_file_in_window, earlier_same_file)
            # Several distinct edits to one file are ordinary work. Count alone is only a
            # signal when the writes carry no content to compare.
            blind_churn = (
                not ev.content_hash
                and len(same_file_in_window) >= REWRITE_COUNT_THRESHOLD
                and not any(w[1] for w in same_file_in_window)
            )

            if blind_churn or reverted:
                if "T0-2:RAPID_REWRITE_OSCILLATION" not in triggers:
                    triggers.append("T0-2:RAPID_REWRITE_OSCILLATION")
                    loop_break_hit = True
                    # Trim window for this target so it doesn't fire on every single subsequent edit
                    self.state.recent_writes = [w for w in self.state.recent_writes if w[0] != target]

            # T0-5: Protected path write
            if is_protected_path(target, self.protected_globs):
                if "T0-5:PROTECTED_PATH_EDIT" not in triggers:
                    triggers.append("T0-5:PROTECTED_PATH_EDIT")

        if (
            len(self.state.edited_files_turn) >= WIDE_EDIT_FILE_THRESHOLD
            and not self.state.wide_edit_fired_turn
        ):
            self.state.wide_edit_fired_turn = True
            triggers.append("T0-5:WIDE_EDIT_BLAST_RADIUS")

        # T0-3: Search Loop (>=3 overlapping searches without opening new files) & Re-read Churn
        if ev.is_read and ev.target:
            if ev.target not in self.state.opened_files_seen:
                self.state.opened_files_seen.append(ev.target)
                # Opening a genuinely new file breaks any search loop streak
                self.state.recent_searches = []
            read_sig = f"{ev.target}|{ev.line_range}"
            self.state.recent_reads.append(read_sig)
            if len(self.state.recent_reads) > MAX_HISTORY:
                self.state.recent_reads = self.state.recent_reads[-MAX_HISTORY:]
            if self.state.recent_reads.count(read_sig) >= REREAD_CHURN_THRESHOLD:
                triggers.append("T0-3:REREAD_CHURN")
                loop_break_hit = True
                self.state.recent_reads = [s for s in self.state.recent_reads if s != read_sig]

        if ev.is_search and ev.query.strip():
            q_norm = ev.query.strip()
            q_toks = _tokenize_query(q_norm)
            overlapping = sum(
                1 for prev in self.state.recent_searches
                if prev.lower() == q_norm.lower() or _jaccard(_tokenize_query(prev), q_toks) >= SEARCH_JACCARD_MIN
            )
            self.state.recent_searches.append(q_norm)
            if len(self.state.recent_searches) > MAX_HISTORY:
                self.state.recent_searches = self.state.recent_searches[-MAX_HISTORY:]
            if overlapping >= SEARCH_LOOP_THRESHOLD - 1:
                triggers.append("T0-3:SEARCH_LOOP")
                loop_break_hit = True
                self.state.recent_searches = []

        # Phase oscillation (structured phase signal)
        if ev.phase and detect_phase_oscillation(self.state.recent_phases):
            triggers.append("T0-2:PHASE_OSCILLATION")
            loop_break_hit = True
            self.state.recent_phases = self.state.recent_phases[-1:]

        # T0-6: SkillSight ambiguity cue
        if ev.skillsight_ambiguous:
            triggers.append("T0-6:SKILLSIGHT_AMBIGUITY")

        # T0-7: >=80% context escalation cue (once per turn)
        if (
            ev.context_pct is not None
            and ev.context_pct >= CONTEXT_ESCALATION_PCT
            and not self.state.context_80_fired_turn
        ):
            self.state.context_80_fired_turn = True
            triggers.append("T0-7:CONTEXT_ESCALATION_80PCT")

        # T0-8: Unproven "done" on Stop (continuationActive == false, fires ONCE per turn)
        if (
            ev.kind == "stop"
            and not ev.continuation_active
            and self.state.unverified_code_edits > 0
            and not self.state.unproven_stop_fired
        ):
            self.state.unproven_stop_fired = True
            triggers.append("T0-8:UNPROVEN_DONE_ON_STOP")

        if not triggers:
            return self._empty_result()

        # Hard Code Exit Counter escalation for structural loop breaks
        if loop_break_hit:
            self.state.break_count += 1
        escalation = _escalation_for_break(self.state.break_count) if loop_break_hit else "ADVISORY_CUE"

        # Determine recommended action & recipe without overriding T0-4 ask gate
        if recommended_action != "ask":
            if loop_break_hit:
                recommended_recipe = "engineering.uncertainty-and-loop-breaker"
                if self.state.break_count == 1:
                    recommended_action = "decision_gate"
                    guidance = "Run loop-breaker before repeating the same action."
                elif self.state.break_count == 2:
                    recommended_action = "change_strategy"
                    guidance = "Switch strategy or localize fresh files before editing again."
                else:
                    recommended_action = "ask_user"
                    guidance = "3 loop breaks reached; pause and ask user with concrete evidence."
            elif "T0-5:WIDE_EDIT_BLAST_RADIUS" in triggers or "T0-5:PROTECTED_PATH_EDIT" in triggers:
                recommended_action = "widen_tests"
                recommended_recipe = "engineering.diff-blast-and-test-selector"
                guidance = "Wide or protected edit detected; widen test/verification scope."
            elif "T0-6:SKILLSIGHT_AMBIGUITY" in triggers:
                recommended_action = "route"
                recommended_recipe = "decide_route"
                guidance = "Candidate tools ambiguous; invoke decide_route before acting."
            elif "T0-7:CONTEXT_ESCALATION_80PCT" in triggers:
                recommended_action = "compact_or_rotate"
                guidance = "Context >=80%; checkpoint state and compact or rotate subagent."
            elif "T0-8:UNPROVEN_DONE_ON_STOP" in triggers:
                recommended_action = "verify"
                recommended_recipe = "engineering.ship-readiness-gate"
                guidance = "Code edited without a passing verification run; verify before finishing."

        result: dict[str, Any] = {
            "triggered": True,
            "triggers": triggers,
            "loop_break_hit": loop_break_hit,
            "break_count": self.state.break_count,
            "escalation": escalation,
            "recommended_action": recommended_action,
            "recommended_recipe": recommended_recipe,
            "guidance": guidance,
            "execution_authorized": False,
        }
        result["cue"] = format_decision_gate_cue(result)
        return result

    def _empty_result(self) -> dict[str, Any]:
        return {
            "triggered": False,
            "triggers": [],
            "loop_break_hit": False,
            "break_count": self.state.break_count,
            "escalation": "NONE",
            "recommended_action": "continue",
            "recommended_recipe": "",
            "guidance": "",
            "cue": "",
            "execution_authorized": False,
        }


def _unwrap_arg(val: Any) -> str:
    """Unwrap Antigravity transcript tool_call argument values (often JSON-encoded strings)."""
    if val is None:
        return ""
    if isinstance(val, str):
        s = val.strip()
        if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
            try:
                parsed = json.loads(s)
                if isinstance(parsed, str):
                    return parsed
            except ValueError:
                pass
        return val
    return str(val)


def _tool_call_to_event(
    tool: str,
    args: Mapping[str, Any],
    step: int,
    *,
    exit_code: int | None = None,
    error_code: str = "",
    has_fresh_receipt: bool = False,
) -> WatchEvent:
    target = _unwrap_arg(args.get("Path") or args.get("path") or args.get("TargetFile"))
    cmd = _unwrap_arg(args.get("CommandLine") or args.get("command"))
    query = _unwrap_arg(args.get("Query") or args.get("query") or args.get("Pattern"))
    is_write = tool in (
        "edit_file",
        "write_file",
        "replace_file_content",
        "multi_replace_file_content",
        "write_to_file",
    )
    is_read = tool in ("read_file", "view_file", "view_code_item")
    is_search = tool in ("grep_search", "find_by_name", "search_web")
    content_raw = _unwrap_arg(args.get("Replacement") or args.get("Content") or args.get("Edits"))
    content_hash = hashlib.sha256(content_raw.encode("utf-8")).hexdigest()[:12] if (is_write and content_raw) else ""
    start_line = _unwrap_arg(args.get("StartLine"))
    end_line = _unwrap_arg(args.get("EndLine"))
    byte_offset = _unwrap_arg(args.get("ByteOffset"))
    if start_line or end_line or byte_offset:
        line_range = f"{start_line}:{end_line}@{byte_offset}" if byte_offset else f"{start_line}:{end_line}"
    else:
        line_range = ""
    return WatchEvent.from_mapping({
        "kind": "tool",
        "step": step,
        "tool": tool,
        "target": target,
        "command": cmd,
        "query": query,
        "exit_code": exit_code if type(exit_code) is int else None,
        "error_code": error_code,
        "content_hash": content_hash,
        "line_range": line_range,
        "is_write": is_write,
        "is_read": is_read,
        "is_search": is_search,
        "has_fresh_receipt": has_fresh_receipt,
    })


def normalize_transcript_records(record: Mapping[str, Any], step: int) -> list[WatchEvent]:
    """Convert an Antigravity or generic transcript.jsonl entry into zero or more WatchEvents."""
    rtype = str(record.get("type") or "")
    if rtype == "USER_INPUT":
        return [WatchEvent(kind="turn_start", step=step)]

    if rtype == "PLANNER_RESPONSE":
        out: list[WatchEvent] = []
        inp = record.get("input_tokens") or 0
        cache = record.get("cache_read_tokens") or 0
        total = int(inp) + int(cache)
        model = str(record.get("model") or "").lower()
        if total > 0:
            if "neon" in model or "helium" in model:
                limit = 512_000  # Both Neon and Helium have 512K context windows (verified via antigravity.google/docs/models.md)
            elif "claude" in model or "sonnet" in model or "opus" in model:
                limit = 200_000
            else:
                limit = 1_000_000
            pct = (100.0 * total) / limit
            if pct >= CONTEXT_ESCALATION_PCT:
                out.append(WatchEvent(kind="context", step=step, context_pct=pct))
        for tc in record.get("tool_calls") or ():
            if not isinstance(tc, Mapping):
                continue
            tool = str(tc.get("name") or tc.get("tool") or "")
            args = tc.get("args") or tc.get("arguments") or {}
            if not isinstance(args, Mapping):
                args = {}
            out.append(_tool_call_to_event(tool, args, step))
        return out

    if rtype in ("TOOL_CALL", "TOOL_RESULT"):
        tool = str(record.get("tool") or record.get("name") or "")
        args = record.get("arguments") or record.get("args") or {}
        if not isinstance(args, Mapping):
            args = {}
        exit_code = record.get("exit_code")
        if exit_code is None and isinstance(record.get("result"), Mapping):
            exit_code = record["result"].get("exit_code")
        err = str(record.get("error") or record.get("error_code") or "")
        return [
            _tool_call_to_event(
                tool,
                args,
                step,
                exit_code=exit_code if type(exit_code) is int else None,
                error_code=err,
                has_fresh_receipt=bool(record.get("has_fresh_receipt", False)),
            )
        ]

    return []


def normalize_transcript_record(record: Mapping[str, Any], step: int) -> WatchEvent | None:
    """Backward-compatible single-event normalizer (returns first extracted WatchEvent or None)."""
    events = normalize_transcript_records(record, step)
    return events[0] if events else None


def replay_events(
    events: Iterable[WatchEvent | Mapping[str, Any]],
    *,
    protected_globs: Sequence[str] = DEFAULT_PROTECTED_GLOBS,
) -> dict[str, Any]:
    """Run offline shadow replay over structured events and report trigger rates."""
    watcher = LoopWatch(protected_globs=protected_globs)
    turns = 0
    total_events = 0
    cue_count = 0
    max_break_count = 0
    predicate_counts: dict[str, int] = {}
    fired_events: list[dict[str, Any]] = []

    for idx, raw in enumerate(events):
        ev = raw if isinstance(raw, WatchEvent) else WatchEvent.from_mapping(raw)
        if ev.kind == "turn_start":
            turns += 1
        total_events += 1
        res = watcher.observe(ev)
        if res["triggered"]:
            cue_count += 1
            max_break_count = max(max_break_count, int(res["break_count"]))
            for trig in res["triggers"]:
                predicate_counts[trig] = predicate_counts.get(trig, 0) + 1
            fired_events.append({
                "index": idx,
                "step": ev.step,
                "triggers": res["triggers"],
                "break_count": res["break_count"],
                "escalation": res["escalation"],
                "recommended_action": res["recommended_action"],
                "cue": res["cue"],
            })

    denom_turns = max(turns, 1)
    return {
        "total_turns": denom_turns,
        "total_events": total_events,
        "cue_count": cue_count,
        "cues_per_100_turns": (100.0 * cue_count) / denom_turns,
        "max_break_count": max_break_count,
        "predicate_counts": predicate_counts,
        "fired_events": fired_events,
    }


def replay_transcript_jsonl(
    path: Path | str,
    *,
    protected_globs: Sequence[str] = DEFAULT_PROTECTED_GLOBS,
    max_lines: int = 20_000,
) -> dict[str, Any]:
    """Run offline shadow replay directly over an Antigravity transcript.jsonl file."""
    p = Path(path)
    events: list[WatchEvent] = []
    with p.open("r", encoding="utf-8", errors="ignore") as fh:
        for step, line in enumerate(fh):
            if step >= max_lines:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if not isinstance(obj, Mapping):
                continue
            extracted = normalize_transcript_records(obj, step)
            if extracted:
                events.extend(extracted)
    return replay_events(events, protected_globs=protected_globs)
