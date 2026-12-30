"""Wave 2C tests: Shared Laya UDS routing, live launch-agy-hook replay, Claude LoopWatch, and CLI parity."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "plugins" / "qualixar-jev-decision-layer"
RUNTIME = PLUGIN / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto import claude_hook  # noqa: E402
from jev_auto.v2.cli_v2 import _build_parser, main as cli_v2_main  # noqa: E402
from jev_auto.v2.laya_worker import (  # noqa: E402
    SHARED_LAYA_SOCKET_RELPATH,
    LayaUDSServer,
    default_laya_socket_path,
)
from jev_auto.v2.mcp_v2 import dispatch_v2  # noqa: E402
from jev_auto.v2.user_policy import default_user_policy, save_user_policy  # noqa: E402


def _make_stub_laya_config(tmp_path: Path) -> dict[str, str]:
    model_dir = tmp_path / "laya_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_dir.chmod(0o700)
    weights = model_dir / "model.safetensors"
    weights.write_bytes(b"stub-weights-v2")
    weights.chmod(0o600)
    weight_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    manifest_path = model_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"files": {"model.safetensors": weight_sha}}))
    manifest_path.chmod(0o600)
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return {
        "repository": "local/stub-laya",
        "model_dir": str(model_dir),
        "artifact_manifest": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "weight_sha256": weight_sha,
    }


class _StubLayaBackend:
    metadata = {"runtime_version": "stub", "default_device": "cpu"}

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def predict(self, state, questions):
        answers = {}
        for qid, q in questions.items():
            kind = q["type"]
            if "sentinel" in qid and "pos" in qid:
                answers[qid] = {"type": "noul", "noul": 0.99}
            elif "sentinel" in qid and "neg" in qid:
                answers[qid] = {"type": "noul", "noul": 0.01}
            elif kind == "noul":
                answers[qid] = {"type": "noul", "noul": 0.88}
            elif kind == "choice":
                opts = list(q["criteria"].keys()) if isinstance(q["criteria"], dict) else list(q["criteria"])
                probs = {k: (0.9 if i == 0 else 0.1 / max(1, len(opts) - 1)) for i, k in enumerate(opts)}
                answers[qid] = {"type": "choice", "choice": opts[0], "probabilities": probs, "confidence": 0.9}
            elif kind == "score":
                levels = len(q["criteria"])
                probs = {str(i): (0.95 if i == levels - 1 else 0.05 / max(1, levels - 1)) for i in range(levels)}
                score = sum(int(k) * v for k, v in probs.items())
                answers[qid] = {"type": "score", "score": score, "probabilities": probs, "confidence": 0.9}
        return {"answers": answers}

    def close(self) -> None:
        return None


class _ForbidGD2:
    def evaluate(self, *args, **kwargs):
        raise AssertionError("GD2 MUST NOT be called for restricted requests!")


def test_shared_laya_socket_constant_and_restricted_routing(tmp_path: Path) -> None:
    assert SHARED_LAYA_SOCKET_RELPATH == "laya-uds/laya-v2.sock"
    short_base = Path(tempfile.mkdtemp(prefix="qdl-", dir="/tmp"))
    try:
        sock = default_laya_socket_path(short_base)
        assert str(sock).endswith(SHARED_LAYA_SOCKET_RELPATH)

        cfg = _make_stub_laya_config(tmp_path)
        # Build a tiny recipe that fits well within Laya's 512-token limit
        cat_path = tmp_path / "tiny_cat.json"
        cat_path.write_text(
            json.dumps({
                "recipes": [{
                    "schema_version": "adl.recipe.v2",
                    "id": "local.tiny-gate",
                    "version": "2.0.0",
                    "title": "Tiny local gate",
                    "pack": "local",
                    "status": "SPECIFICATION_NOT_MODEL_EVALUATED",
                    "allowed_actions": ["proceed", "verify", "abstain"],
                    "high_impact_actions": [],
                    "questions": {"q_ok": {"type": "noul", "instructions": "Safe?"}},
                    "rules": [{"id": "r1", "kind": "release", "action": "proceed", "when": {"op": "noul_ge", "question": "q_ok", "threshold": 0.8}}],
                    "default_action": "verify",
                }]
            })
        )

        pol = default_user_policy()
        pol["enabled"] = True
        pol["default_data_classification"] = "restricted"
        pol["cloud_providers_enabled"] = ["laya-mlx"]
        pol["overlay_packs_dir"] = str(tmp_path / "no_overlays")
        save_user_policy(pol, short_base)

        with LayaUDSServer(sock, config=cfg, backend_factory=lambda _c: _StubLayaBackend()):
            res = dispatch_v2(
                "decide_run",
                {"recipe": "local.tiny-gate", "input": "private local check"},
                base=short_base,
                catalog_path=cat_path,
                gd2_client=_ForbidGD2(),
                laya_socket_path=sock,
            )
            assert res["provider"] == "laya-mlx"
            assert res["status"] in ("DECIDED", "CAPPED_UNCERTIFIED")
            assert res["execution_authorized"] is False

            # Oversized (>512 tokens) restricted request abstains locally with zero GD2 call
            huge = dispatch_v2(
                "decide_run",
                {"recipe": "local.tiny-gate", "input": "secret " * 900},
                base=short_base,
                catalog_path=cat_path,
                gd2_client=_ForbidGD2(),
                laya_socket_path=sock,
            )
            assert huge["status"] == "ABSTAIN_LOCAL_CAPACITY"
            assert huge["provider"] == "laya-mlx"
    finally:
        shutil.rmtree(short_base, ignore_errors=True)


def test_launch_agy_hook_subproc_556_event_replay_three_hits_zero_false_cues(tmp_path: Path) -> None:
    launcher = PLUGIN / "scripts" / "launch-agy-hook"
    assert launcher.is_file()
    artifact_dir = tmp_path / "art"
    artifact_dir.mkdir()

    # Build a realistic 556-event sequence: 547 healthy tool turns + 3 distinct structural stalls
    # (3 consecutive identical failures at indices 120-122, 300-302, 480-482)
    hits = 0
    false_cues = 0
    hit_indices = {122, 302, 482}
    fail_windows = {120, 121, 122, 300, 301, 302, 480, 481, 482}

    # Verify via direct subprocess calls on the critical boundary + healthy samples and full loop replay
    from jev_auto.v2.agy_hook_v2 import handle_loop_event

    for i in range(556):
        if i in fail_windows:
            ev = {
                "artifactDirectoryPath": str(artifact_dir),
                "tool_name": "run_command",
                "command": f"pytest tests/mod_{i // 100}.py",
                "exit_code": 1,
                "error": f"AssertionError in mod_{i // 100}",
            }
        else:
            ev = {
                "artifactDirectoryPath": str(artifact_dir),
                "tool_name": "read_file",
                "target": f"src/file_{i}.py",
                "exit_code": 0,
            }
        if i in (0, 120, 121, 122, 123, 300, 301, 302, 480, 481, 482, 555):
            proc = subprocess.run(
                [str(launcher)],
                input=json.dumps({"hookEventName": "PostToolUse", **ev}).encode("utf-8"),
                capture_output=True,
                check=True,
                timeout=10,
            )
            # PostToolUse returns strictly {} and stashes any triggered cue for PreInvocation.
            assert json.loads(proc.stdout.decode("utf-8")) == {}
            flush = subprocess.run(
                [str(launcher)],
                input=json.dumps({
                    "hookEventName": "PreInvocation",
                    "artifactDirectoryPath": str(artifact_dir),
                    "invocationNum": 1,
                }).encode("utf-8"),
                capture_output=True,
                check=True,
                timeout=10,
            )
            flushed = json.loads(flush.stdout.decode("utf-8"))
            triggered = bool(flushed.get("injectSteps"))
        else:
            out = handle_loop_event(ev)
            triggered = bool(out.get("loop_watch", {}).get("triggered"))
        if triggered:
            if i in hit_indices:
                hits += 1
            else:
                false_cues += 1

    assert hits == 3
    assert false_cues == 0


def test_claude_hook_post_tool_use_loop_watch_and_skills_commands_v2_references(tmp_path: Path) -> None:
    art = tmp_path / "claude_art"
    art.mkdir()
    # Ordinary empty PostToolUse stays silent (backward compatible)
    assert claude_hook.handle({"hook_event_name": "PostToolUse", "cwd": str(tmp_path)}) == ""

    # 3 consecutive identical failures trigger LoopWatch advisory cue
    cues = []
    for _ in range(3):
        cues.append(
            claude_hook.handle({
                "hook_event_name": "PostToolUse",
                "cwd": str(tmp_path),
                "artifactDirectoryPath": str(art),
                "tool_name": "Bash",
                "command": "pytest tests/test_x.py",
                "exit_code": 1,
                "error": "FAILED test_x",
            })
        )
    assert cues[-1] != ""

    # Verify decide_route appears across skills and commands
    skills_text = "\n".join(p.read_text(encoding="utf-8") for p in (PLUGIN / "skills").rglob("SKILL.md"))
    cmds_text = "\n".join(p.read_text(encoding="utf-8") for p in (PLUGIN / "commands").glob("*.md"))
    assert "decide_route" in skills_text
    assert "decide_run" in skills_text
    assert "decide_route" in cmds_text
    assert (PLUGIN / "commands" / "decide-setup.md").is_file()
    assert (PLUGIN / "commands" / "decide-approvals.md").is_file()
    assert (PLUGIN / "launchd" / "ai.qualixar.decision-layer.laya.plist").is_file()


def test_cli_parity_commands_and_no_cli_approve_or_promote(tmp_path: Path) -> None:
    parser = _build_parser()
    subparsers_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
    cmds = set(subparsers_actions[0].choices.keys())
    for expected in ("doctor", "catalog", "overlays", "status", "policy", "run", "route", "calibrate", "canary", "laya", "ui", "selftest", "mcp", "legacy"):
        assert expected in cmds
    # Deliberately NO CLI approve or promote (UI-only human authority)
    assert "approve" not in cmds
    assert "promote" not in cmds

    assert cli_v2_main(["canary", "run", "--stub", "--base", str(tmp_path)]) == 0
    assert cli_v2_main(["ui", "--print-url-only", "--workspace", str(tmp_path), "--base", str(tmp_path)]) == 0
