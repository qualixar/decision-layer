"""Tests for the warm Laya-MLX worker. No model, no MLX, no network: only a local socket."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

if os.name == "nt":
    pytest.skip("Unix domain sockets only", allow_module_level=True)

from jev_auto.common import AutoError, canonical  # noqa: E402
from jev_auto.v2 import laya_worker as lw  # noqa: E402
from jev_auto.v2.laya_worker import LayaUDSClient, LayaUDSServer, check_local_capacity  # noqa: E402

QUESTIONS = {"pick": {"type": "choice", "instructions": "Pick one", "criteria": {"a": "first", "b": "second"}}}
LONG_STATE = "word " * 600


def choice(count: int) -> dict:
    return {"pick": {"type": "choice", "instructions": "Pick", "criteria": {f"o{i}": "" for i in range(count)}}}


class FakeBackend:
    """Stands in for laya_mlx and records which threads call it."""

    metadata = {"runtime_version": "fake"}

    def __init__(self, config):
        self.config = config
        self.calls = []
        self.threads = {threading.get_ident()}
        self.closed = threading.Event()
        self.active = 0
        self.overlapped = False
        self.hook = lambda state: None

    def predict(self, state, questions):
        self.active += 1
        self.overlapped = self.overlapped or self.active > 1
        self.threads.add(threading.get_ident())
        self.calls.append(state)
        self.hook(state)
        time.sleep(0.002)
        self.active -= 1
        return {"model": self.config["model_dir"], "answers": {"pick": {"type": "choice", "choice": "a"}},
                "echo": state}

    def close(self):
        self.threads.add(threading.get_ident())
        self.closed.set()


@pytest.fixture
def home():
    """A short private folder: pytest's own can exceed the socket path limit."""
    folder = Path(tempfile.mkdtemp(prefix="lw")).resolve()
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def config(home) -> dict:
    return make_artifacts(home)


def make_artifacts(home: Path) -> dict:
    model = home / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights" * 1000)
    (model / "config.json").write_text("{}")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in model.iterdir()}
    manifest = home / "manifest.json"
    write_manifest(manifest, {"files": hashes})
    return {"model_dir": str(model), "artifact_manifest": str(manifest), "repository": "example/laya",
            "weight_sha256": hashes["model.safetensors"],
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}


def write_manifest(path: Path, value) -> str:
    path.write_bytes(canonical(value))
    path.chmod(0o600)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Rig:
    def __init__(self, home, config, **options):
        self.backends = []
        self.server = LayaUDSServer(lw.default_socket_path(home), config=config,
                                    backend_factory=options.pop("backend_factory", self.build), **options)
        self.path = self.server.socket_path
        self.client = LayaUDSClient(self.path, timeout=5)

    def build(self, config):
        self.backends.append(FakeBackend(config))
        return self.backends[-1]


@pytest.fixture
def rig(home, config):
    rig = Rig(home, config)
    with rig.server:
        yield rig


def wait_until(condition, seconds=3.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return False


def raw_exchange(path: Path, data: bytes) -> bytes:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(3)
        sock.connect(str(path))
        try:
            sock.sendall(data)
        except (BrokenPipeError, ConnectionResetError):
            pass
        received = b""
        while chunk := sock.recv(65536):
            received += chunk
        return received


# -- socket permissions and identity -----------------------------------------

def test_socket_is_0600_in_a_0700_folder(rig):
    assert stat.S_IMODE(rig.path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(rig.path.lstat().st_mode) == 0o600
    assert stat.S_ISSOCK(rig.path.lstat().st_mode)


def test_default_path_uses_private_state(home, monkeypatch):
    monkeypatch.setattr(lw, "home_root", lambda: home / "state")
    path = lw.default_socket_path()
    assert path.parent == home / "state" / "laya-uds"
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_default_path_too_long(home, monkeypatch):
    deep = home / ("d" * 90)
    with pytest.raises(AutoError, match="SOCKET_PATH_TOO_LONG"):
        lw.default_socket_path(deep)
    monkeypatch.setattr(lw, "home_root", lambda: deep)
    from jev_auto import ipc
    monkeypatch.setattr(ipc, "_private_socket_folder", lambda root, uid: home)
    assert lw.default_socket_path() == home / lw.SOCKET_NAME


def test_symlinked_folder_is_refused(home, config):
    (home / "real").mkdir(mode=0o700)
    (home / "laya-uds").symlink_to(home / "real")
    with pytest.raises(AutoError, match="SYMLINK_NOT_ALLOWED"):
        lw.default_socket_path(home)
    with pytest.raises(AutoError, match="SYMLINK_NOT_ALLOWED"):
        LayaUDSServer(home / "laya-uds" / "s.sock", config=config).start()


def test_symlinked_socket_is_refused(home, config):
    folder = home / "run"
    folder.mkdir(mode=0o700)
    target = home / "target"
    target.write_text("keep")
    (folder / "s.sock").symlink_to(target)
    with pytest.raises(AutoError, match="UNSAFE_SOCKET"):
        LayaUDSServer(folder / "s.sock", config=config).start()
    with pytest.raises(AutoError, match="UNSAFE_SOCKET"):
        LayaUDSClient(folder / "s.sock").ping()
    assert target.read_text() == "keep"


def test_regular_file_at_the_socket_path_is_kept(home, config):
    (home / "s.sock").write_text("keep")
    with pytest.raises(AutoError, match="UNSAFE_SOCKET"):
        LayaUDSServer(home / "s.sock", config=config).start()
    assert (home / "s.sock").read_text() == "keep"


def test_shared_folder_is_refused(home, config):
    folder = home / "open"
    folder.mkdir()
    folder.chmod(0o755)
    with pytest.raises(AutoError, match="PRIVATE_DIRECTORY_OWNER"):
        LayaUDSServer(folder / "s.sock", config=config).start()
    assert stat.S_IMODE(folder.stat().st_mode) == 0o755


def test_client_refuses_a_socket_others_can_open(rig):
    rig.path.chmod(0o666)
    with pytest.raises(AutoError, match="UNSAFE_SOCKET"):
        rig.client.ping()


def test_stale_socket_is_replaced_whatever_its_mode(home, config):
    path = lw.default_socket_path(home)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as crashed:
        crashed.bind(str(path))
    path.chmod(0o755)  # a crash between bind and chmod leaves this behind
    rig = Rig(home, config)
    with rig.server:
        assert rig.client.ping()["pong"] is True


def test_second_worker_is_refused_and_the_first_survives(home, config, rig):
    with pytest.raises(AutoError, match="LAYA_WORKER_ALREADY_RUNNING"):
        Rig(home, config).server.start()
    assert rig.client.ping()["pid"] == os.getpid()


def test_real_peer_uid_is_this_user():
    left, right = socket.socketpair()
    with left, right:
        assert lw.peer_uid(left) == os.geteuid()
        lw.verify_peer(left)


@pytest.mark.parametrize("uid", [os.geteuid() + 1, None, -1, True])
def test_wrong_peer_uid_is_refused(monkeypatch, uid):
    monkeypatch.setattr(lw, "peer_uid", lambda sock: uid)
    with pytest.raises(AutoError, match="IPC_PEER_UID"):
        lw.verify_peer(None)


def test_peer_that_cannot_be_identified_is_refused(monkeypatch):
    monkeypatch.setattr(lw.sys, "platform", "darwin")
    monkeypatch.setattr(lw.ctypes, "CDLL", lambda *a, **k: types.SimpleNamespace())
    with pytest.raises(AutoError, match="IPC_PEER_UNVERIFIED"):
        lw.verify_peer(None)
    monkeypatch.setattr(lw, "peer_uid", lambda sock: 1 / 0)
    with pytest.raises(AutoError, match="IPC_PEER_UNVERIFIED"):
        lw.verify_peer(None)


def test_linux_peer_credentials(monkeypatch):
    monkeypatch.setattr(lw.sys, "platform", "linux")
    monkeypatch.setattr(lw.socket, "SO_PEERCRED", 17, raising=False)
    sock = types.SimpleNamespace(getsockopt=lambda *a: lw.struct.pack("3i", 10, 4242, 20))
    assert lw.peer_uid(sock) == 4242
    sock.getsockopt = lambda *a: b"short"
    with pytest.raises(AutoError, match="IPC_PEER_UNVERIFIED"):
        lw.peer_uid(sock)


def test_server_tells_a_foreign_peer_nothing(rig, monkeypatch):
    monkeypatch.setattr(lw, "peer_uid", lambda sock: os.geteuid() + 1)
    assert raw_exchange(rig.path, b'{"op":"load"}\n') == b""
    assert rig.backends == []


def test_client_sends_nothing_to_a_foreign_server(rig, monkeypatch):
    sent = []
    real = lw.peer_uid
    server_threads = {"laya-client", "laya-accept"}
    monkeypatch.setattr(lw, "peer_uid", lambda sock: real(sock) + (threading.current_thread().name not in server_threads))
    monkeypatch.setattr(rig.server, "_dispatch", lambda request: sent.append(request) or {})
    with pytest.raises(AutoError, match="IPC_PEER_UID"):
        rig.client.ping()
    time.sleep(0.05)
    assert sent == []


# -- framing -----------------------------------------------------------------

@pytest.mark.parametrize("data,code", [
    (b'{"op": "ping"}\n', "FRAME_NOT_CANONICAL"),
    (b'{"op":"ping","op":"shutdown"}\n', "FRAME_NOT_CANONICAL"),
    (b"[]\n", "FRAME_NOT_CANONICAL"),
    (b"nonsense\n", "INVALID_JSON"),
    (b'{"op":NaN}\n', "NONFINITE_JSON"),
    (b'{"op":"ping"}\n{"op":"ping"}\n', "IPC_ONE_REQUEST_PER_CONNECTION"),
    (b"x" * (lw.MAX_FRAME_BYTES + 1), "FRAME_TOO_LARGE"),
    (b'{"op":"exec"}\n', "LAYA_OP_UNKNOWN"),
    (b'{"op":["ping"]}\n', "LAYA_OP_UNKNOWN"),
    (b'{"config":{},"op":"load"}\n', "LAYA_REQUEST_INVALID"),
    (b'{"op":"predict","state":"x"}\n', "LAYA_REQUEST_INVALID"),
    (b'{"op":"predict","questions":{},"state":"x"}\n', "QUESTION_COUNT"),
])
def test_bad_frames_get_a_fixed_error(rig, data, code):
    assert json.loads(raw_exchange(rig.path, data)) == {"ok": False, "error": code}
    assert rig.client.ping()["pong"] is True


def test_client_checks_the_frame_size_before_connecting(home):
    with pytest.raises(AutoError, match="FRAME_TOO_LARGE"):
        LayaUDSClient(home / "absent.sock").predict("x" * lw.MAX_FRAME_BYTES, QUESTIONS)


def test_a_slow_sender_is_cut_off(rig, monkeypatch):
    monkeypatch.setattr(lw, "FRAME_READ_SECONDS", 0.1)
    assert json.loads(raw_exchange(rig.path, b'{"op":')) == {"ok": False, "error": "IPC_READ_TIMEOUT"}


# -- artifact integrity --------------------------------------------------------

def test_load_pins_every_file(rig):
    assert rig.client.load() == {"loaded": True, "already_loaded": False, "runtime_version": "fake"}
    assert rig.client.load() == {"loaded": True, "already_loaded": True}
    assert rig.client.status()["pinned_files"] == 3
    assert len(rig.backends) == 1


def test_tampered_weights_are_refused_before_loading(rig, config):
    weights = Path(config["model_dir"]) / "model.safetensors"
    weights.write_bytes(b"WEIGHTS" * 1000)  # same size
    for call in (rig.client.load, lambda: rig.client.predict("x", QUESTIONS)):
        with pytest.raises(AutoError, match="MLX_ARTIFACT_HASH"):
            call()
    assert rig.backends == [] and rig.client.status()["loaded"] is False


def test_tampered_manifest_is_refused(config):
    write_manifest(Path(config["artifact_manifest"]), {"files": {}})
    with pytest.raises(AutoError, match="MLX_MANIFEST_CHANGED"):
        lw.verify_artifacts(config)


@pytest.mark.parametrize("change,code", [
    ({"manifest_sha256": None}, "MLX_MANIFEST_UNBOUND"),
    ({"manifest_sha256": "z" * 64}, "MLX_MANIFEST_UNBOUND"),
    ({"weight_sha256": "0" * 64}, "MLX_WEIGHT_HASH"),
    ({"weight_sha256": None}, "MLX_MANIFEST_INVALID"),
    ({"model_dir": None}, "MLX_CONFIG_INVALID"),
    ({"model_dir": "/nonexistent-model"}, "MLX_MODEL_DIRECTORY"),
])
def test_bad_configuration_is_refused(config, change, code):
    with pytest.raises(AutoError, match=code):
        lw.verify_artifacts({**config, **change})


@pytest.mark.parametrize("name", ["../outside", "/etc/hosts", "", "a\x00b"])
def test_manifest_cannot_name_files_outside_the_model(config, name):
    manifest = {"files": {"model.safetensors": config["weight_sha256"], name: "0" * 64}}
    sha256 = write_manifest(Path(config["artifact_manifest"]), manifest)
    with pytest.raises(AutoError, match="MLX_ARTIFACT_PATH"):
        lw.verify_artifacts({**config, "manifest_sha256": sha256})


def test_links_and_special_files_are_refused(home):
    real = home / "real"
    real.write_bytes(b"x")
    (home / "soft").symlink_to(real)
    with pytest.raises(AutoError, match="SYMLINK_NOT_ALLOWED"):
        lw.hash_artifact(home / "soft")
    os.link(real, home / "hard")
    os.mkfifo(home / "fifo")
    for name in ("real", "hard", "fifo", "missing"):
        with pytest.raises(AutoError, match="MLX_ARTIFACT_UNSAFE"):
            lw.hash_artifact(home / name)


def swap_with_identical_copy(path: Path) -> None:
    copy = path.with_name("copy")
    shutil.copy2(path, copy)
    os.replace(copy, path)


def edit_and_restore_mtime(path: Path) -> None:
    before = path.stat()
    path.write_bytes(b"WEIGHTS" * 1000)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


@pytest.mark.parametrize("change", [
    swap_with_identical_copy, edit_and_restore_mtime, Path.unlink,
    lambda path: os.link(path, path.with_name("second-name")),
])
def test_changed_file_fails_the_next_prediction(rig, config, change):
    assert rig.client.predict("one", QUESTIONS)["ok"] is True
    change(Path(config["model_dir"]) / "model.safetensors")
    with pytest.raises(AutoError, match="MLX_ARTIFACT_CHANGED"):
        rig.client.predict("two", QUESTIONS)
    assert rig.backends[0].calls == ["one"] and rig.backends[0].closed.is_set()


def test_unchanged_content_is_rehashed_and_recovers(rig, config):
    rig.client.load()
    swap_with_identical_copy(Path(config["model_dir"]) / "config.json")
    with pytest.raises(AutoError, match="MLX_ARTIFACT_CHANGED"):
        rig.server.verify_artifact_inodes()
    assert rig.client.predict("again", QUESTIONS)["ok"] is True
    assert rig.client.status()["loads"] == 2


def test_change_while_loading_or_predicting_discards_the_result(home, config):
    weights = Path(config["model_dir"]) / "model.safetensors"
    rig = Rig(home, config)

    def load_and_swap(cfg):
        swap_with_identical_copy(weights)
        return rig.build(cfg)

    rig.server._model._factory = load_and_swap
    with rig.server:
        with pytest.raises(AutoError, match="MLX_ARTIFACT_CHANGED"):
            rig.client.load()
        rig.server._model._factory = rig.build
        rig.client.load()
        rig.backends[-1].hook = lambda state: swap_with_identical_copy(weights)
        with pytest.raises(AutoError, match="MLX_ARTIFACT_CHANGED"):
            rig.client.predict("x", QUESTIONS)


def test_file_check_needs_a_loaded_model(rig):
    with pytest.raises(AutoError, match="MLX_LOAD_FIRST"):
        rig.server.verify_artifact_inodes()


def test_per_call_check_reads_no_file_content(config, monkeypatch):
    pinned = lw.verify_artifacts(config)
    monkeypatch.setattr(lw.os, "open", lambda *a, **k: pytest.fail("opened a file"))
    lw.verify_artifact_inodes(pinned)


# -- APFS clone ----------------------------------------------------------------

def test_clone_copies_content_to_a_private_single_link_file(home):
    source, target = home / "a", home / "b"
    source.write_bytes(os.urandom(200_000))
    made_by_clone = lw.clone_weights_apfs(source, target)
    assert made_by_clone is (sys.platform == "darwin")
    info = target.lstat()
    assert target.read_bytes() == source.read_bytes()
    assert stat.S_IMODE(info.st_mode) == 0o600 and info.st_nlink == 1
    target.write_bytes(b"changed")
    assert len(source.read_bytes()) == 200_000
    assert sorted(p.name for p in home.iterdir()) == ["a", "b"]


@pytest.mark.parametrize("failure", [
    lambda *a, **k: subprocess.CompletedProcess(a, 1),
    lambda *a, **k: (_ for _ in ()).throw(OSError()),
    lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired("cp", 1)),
])
def test_clone_falls_back_to_a_regular_copy(home, monkeypatch, failure):
    (home / "a").write_bytes(b"data" * 1000)
    monkeypatch.setattr(lw.sys, "platform", "darwin")
    monkeypatch.setattr(lw.subprocess, "run", failure)
    assert lw.clone_weights_apfs(home / "a", home / "b") is False
    assert (home / "b").read_bytes() == b"data" * 1000


def test_clone_never_uses_a_shell(home, monkeypatch):
    seen = {}
    monkeypatch.setattr(lw.sys, "platform", "darwin")
    monkeypatch.setattr(lw.subprocess, "run",
                        lambda args, **k: seen.update(args=args, **k) or subprocess.CompletedProcess(args, 1))
    (home / "a; touch pwned").write_bytes(b"x")
    lw.clone_weights_apfs(home / "a; touch pwned", home / "b")
    assert isinstance(seen["args"], list) and seen["args"][:2] == ["/bin/cp", "-c"] and "shell" not in seen


def test_clone_refuses_unsafe_paths(home):
    (home / "a").write_bytes(b"x")
    (home / "link").symlink_to(home / "a")
    (home / "taken").write_bytes(b"keep")
    (home / "dir").mkdir()
    (home / "dirlink").symlink_to(home / "dir")
    for source, target, code in [
        ("link", "b", "SYMLINK_NOT_ALLOWED"), ("a", "dirlink/b", "SYMLINK_NOT_ALLOWED"),
        ("a", "link", "SYMLINK_NOT_ALLOWED"), ("a", "dir/../b", "CLONE_PATH_UNSAFE"),
        ("dir/../a", "b", "CLONE_PATH_UNSAFE"), ("a", "no-folder/b", "CLONE_PATH_UNSAFE"),
        ("a", "taken", "CLONE_DESTINATION_EXISTS"), ("dir", "b", "MLX_ARTIFACT_UNSAFE"),
    ]:
        with pytest.raises(AutoError, match=code):
            lw.clone_weights_apfs(home / source, home / target)
    assert (home / "taken").read_bytes() == b"keep" and not (home / "b").exists()


def test_clone_detects_a_source_that_changes_and_a_destination_race(home, monkeypatch):
    source, target = home / "a", home / "b"
    source.write_bytes(b"x" * 10)
    monkeypatch.setattr(lw, "_run_clone", lambda src, dst: bool(dst.write_bytes(b"x" * 10)) and bool(src.write_bytes(b"y" * 10)))
    with pytest.raises(AutoError, match="MLX_ARTIFACT_CHANGED"):
        lw.clone_weights_apfs(source, target)
    monkeypatch.setattr(lw, "_run_clone", lambda src, dst: bool(dst.write_bytes(b"x" * 10)) and bool(target.write_bytes(b"first")))
    with pytest.raises(AutoError, match="CLONE_DESTINATION_EXISTS"):
        lw.clone_weights_apfs(source, target)
    assert target.read_bytes() == b"first" and not list(home.glob(".*"))


# -- capacity and the restricted boundary ----------------------------------------

def test_small_request_fits():
    result = check_local_capacity("short", QUESTIONS)
    assert result["ok"] is True and 0 < result["estimated_tokens"] <= lw.MAX_LAYA_TOKENS


@pytest.mark.parametrize("state,questions", [(LONG_STATE, QUESTIONS), ("short", choice(9))])
def test_restricted_overflow_never_escalates(state, questions):
    for result in (check_local_capacity(state, questions),
                   check_local_capacity(state, questions, data_classification="restricted")):
        assert result["ok"] is False and result["action"] == "abstain"
        assert result["reason"] == "ABSTAIN_LOCAL_CAPACITY" and result["may_escalate_cloud"] is False
        assert result["estimated_tokens"] > 0


@pytest.mark.parametrize("classification", ["public", "internal-minimized"])
@pytest.mark.parametrize("state,questions", [(LONG_STATE, QUESTIONS), ("short", choice(9))])
def test_other_overflow_may_escalate(classification, state, questions):
    result = check_local_capacity(state, questions, data_classification=classification)
    assert result["ok"] is False and result["action"] == "abstain"
    assert result["reason"] == "LOCAL_CAPACITY_EXCEEDED" and result["may_escalate_cloud"] is True


@pytest.mark.parametrize("classification", ["Public", "", None, ["public"], "secret"])
def test_unknown_classification_abstains_without_escalation(classification):
    result = check_local_capacity("short", QUESTIONS, data_classification=classification)
    assert result["reason"] == "ABSTAIN_INVALID_DATA_CLASSIFICATION"
    assert result["ok"] is False and result["may_escalate_cloud"] is False


def test_limits_are_inclusive():
    assert check_local_capacity("x", choice(8))["ok"] is True
    assert check_local_capacity("x", choice(9))["choice_branches"] == 9
    overhead = check_local_capacity("", QUESTIONS, token_counter=lambda text: 0)["estimated_tokens"]

    def state_tokens(count):
        return lambda text: count if text == "state" else 0

    assert check_local_capacity("state", QUESTIONS, token_counter=state_tokens(512 - overhead))["ok"] is True
    over = check_local_capacity("state", QUESTIONS, token_counter=state_tokens(513 - overhead))
    assert over["ok"] is False and over["estimated_tokens"] == 513


def test_each_question_is_its_own_sequence():
    one = check_local_capacity("state", QUESTIONS)["estimated_tokens"]
    two = check_local_capacity("state", {**QUESTIONS, "other": QUESTIONS["pick"]})["estimated_tokens"]
    assert one == two


@pytest.mark.parametrize("counter", [lambda t: -1, lambda t: 1.5, lambda t: math.nan, lambda t: True, lambda t: 1 / 0])
def test_broken_token_counter_fails_closed(counter):
    with pytest.raises(AutoError, match="TOKEN_COUNTER_INVALID"):
        check_local_capacity("x", QUESTIONS, token_counter=counter)


def test_estimate_counts_dense_text():
    assert lw.estimate_tokens("") == 0
    assert lw.estimate_tokens("word") == 1
    assert lw.estimate_tokens("123456") == 3
    assert lw.estimate_tokens("नमस्ते") == 6
    assert lw.estimate_tokens("{}[]();") == 7


def test_worker_applies_the_boundary_without_calling_the_model(rig):
    restricted = rig.client.predict(LONG_STATE, QUESTIONS)
    assert restricted["reason"] == "ABSTAIN_LOCAL_CAPACITY" and restricted["may_escalate_cloud"] is False
    public = rig.client.predict(LONG_STATE, QUESTIONS, data_classification="public")
    assert public["reason"] == "LOCAL_CAPACITY_EXCEEDED" and public["may_escalate_cloud"] is True
    assert rig.client.predict("x", choice(9))["reason"] == "ABSTAIN_LOCAL_CAPACITY"
    assert rig.backends[0].calls == []


def test_tokenizer_and_preflight_of_the_backend_decide(rig):
    rig.client.load()
    backend = rig.backends[0]
    backend.count_tokens = lambda text: 600
    assert rig.client.predict("short", QUESTIONS)["reason"] == "ABSTAIN_LOCAL_CAPACITY"
    backend.count_tokens = lambda text: 1

    def refuse(state, questions):
        raise AutoError("MLX_STATE_WOULD_TRUNCATE")

    backend.preflight = refuse
    result = rig.client.predict("short", QUESTIONS)
    assert (result["reason"], result["detail"]) == ("ABSTAIN_LOCAL_CAPACITY", "MLX_STATE_WOULD_TRUNCATE")
    assert result["may_escalate_cloud"] is False
    assert rig.client.predict("short", QUESTIONS, data_classification="public")["may_escalate_cloud"] is True

    def other(state, questions):
        raise AutoError("MLX_OTHER")

    backend.preflight = other
    with pytest.raises(AutoError, match="MLX_OTHER"):
        rig.client.predict("short", QUESTIONS)
    assert backend.calls == []


# -- serving -------------------------------------------------------------------

def test_prediction_reports_the_repository_not_the_local_path(rig, home):
    result = rig.client.predict({"k": "v"}, QUESTIONS)
    assert result["ok"] is True and result["action"] == "answer"
    assert result["output"]["model"] == "example/laya" and result["output"]["echo"] == {"k": "v"}
    assert str(home) not in json.dumps(result)


def test_concurrent_clients_share_one_warm_model(rig):
    results, errors = {}, []

    def work(number):
        try:
            for step in range(5):
                state = f"{number}-{step}"
                results[state] = rig.client.predict(state, QUESTIONS, timeout=20)["output"]["echo"]
        except Exception as error:  # reported below
            errors.append(error)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(24)]  # more than MAX_CLIENTS
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert errors == []
    assert len(results) == 120 and all(state == echo for state, echo in results.items())
    (backend,) = rig.backends
    assert not backend.overlapped and len(backend.threads) == 1
    assert rig.client.status()["predictions"] == 120


def test_status_answers_while_a_prediction_runs(rig):
    entered, release = threading.Event(), threading.Event()
    rig.client.load()
    rig.backends[0].hook = lambda state: (entered.set(), release.wait(5))
    worker = threading.Thread(target=rig.client.predict, args=("slow", QUESTIONS))
    worker.start()
    try:
        assert entered.wait(3)
        assert rig.client.status()["loaded"] is True
        with pytest.raises(AutoError, match="LAYA_WORKER_TIMEOUT"):
            rig.client.predict("queued", QUESTIONS, timeout=0.05)
    finally:
        release.set()
        worker.join(5)


def test_full_worker_says_busy(rig, monkeypatch):
    monkeypatch.setattr(rig.server, "_slots", threading.BoundedSemaphore(1))
    rig.server._slots.acquire()
    started = time.monotonic()
    with pytest.raises(AutoError, match="LAYA_WORKER_BUSY"):
        rig.client.request({"op": "ping"}, timeout=0.2)
    assert time.monotonic() - started < 1
    rig.server._slots.release()
    assert rig.client.ping()["pong"] is True


@pytest.mark.parametrize("error", [RuntimeError("secret /path"), SystemExit(1)])
def test_backend_crash_is_masked_and_the_model_reloads(rig, error):
    rig.client.load()

    def crash(state):
        raise error

    rig.backends[0].hook = crash
    with pytest.raises(AutoError) as caught:
        rig.client.predict("x", QUESTIONS)
    assert str(caught.value) == "MLX_RUNTIME_FAILURE"
    assert rig.backends[0].closed.is_set()
    assert rig.client.predict("y", QUESTIONS)["ok"] is True and len(rig.backends) == 2


def test_unserializable_output_is_an_error(rig):
    rig.client.load()
    rig.backends[0].predict = lambda state, questions: {"score": math.nan}
    with pytest.raises(AutoError, match="INVALID_FINITE_JSON"):
        rig.client.predict("x", QUESTIONS)


# -- eviction and shutdown -------------------------------------------------------

def test_idle_model_is_evicted_then_reloaded(home, config):
    rig = Rig(home, config, idle_timeout_seconds=0.15)
    with rig.server:
        rig.client.predict("x", QUESTIONS)
        assert rig.client.status()["loaded"] is True
        assert rig.backends[0].closed.wait(3)
        assert wait_until(lambda: rig.client.status()["idle_evictions"] == 1)
        assert rig.client.status()["loaded"] is False
        assert rig.client.predict("y", QUESTIONS)["ok"] is True
        assert len(rig.backends) == 2


def test_activity_postpones_eviction_and_status_does_not(home, config):
    rig = Rig(home, config, idle_timeout_seconds=0.4)
    with rig.server:
        for _ in range(8):
            rig.client.predict("x", QUESTIONS)
            time.sleep(0.08)
        assert len(rig.backends) == 1 and not rig.backends[0].closed.is_set()
        assert wait_until(lambda: not rig.client.status()["loaded"])


def test_evicted_backend_is_really_freed(rig):
    import gc
    import weakref
    rig.client.load()
    reference = weakref.ref(rig.backends.pop())
    assert rig.client.evict() == {"evicted": True}
    assert rig.client.evict() == {"evicted": False}
    gc.collect()
    assert reference() is None


def test_shutdown_request_cleans_up(home, config):
    rig = Rig(home, config)
    server = threading.Thread(target=rig.server.serve_forever)
    server.start()
    assert wait_until(rig.path.exists) and wait_until(lambda: rig.server._started_at > 0)
    rig.client.load()
    assert rig.client.shutdown() == {"stopping": True}
    server.join(5)
    assert not server.is_alive() and not rig.path.exists() and rig.backends[0].closed.is_set()
    with pytest.raises(AutoError, match="LAYA_WORKER_UNAVAILABLE"):
        rig.client.ping()
    again = Rig(home, config)  # the lock was released
    with again.server:
        assert again.client.ping()["pong"] is True


def test_close_fails_queued_work_and_is_repeatable(home, config):
    rig = Rig(home, config)
    rig.server.close()  # before start: nothing to do
    rig.server.start()
    with pytest.raises(AutoError, match="LAYA_WORKER_ALREADY_STARTED"):
        rig.server.start()
    rig.client.load()
    entered, release = threading.Event(), threading.Event()
    rig.backends[0].hook = lambda state: (entered.set(), release.wait(5))
    outcomes = {}

    def predict(name):
        try:
            outcomes[name] = rig.client.predict(name, QUESTIONS)["ok"]
        except AutoError as error:
            outcomes[name] = str(error)

    running, queued = (threading.Thread(target=predict, args=(n,)) for n in ("running", "queued"))
    running.start()
    assert entered.wait(3)
    queued.start()
    assert wait_until(lambda: rig.server._model._jobs.qsize() == 1)
    closer = threading.Thread(target=rig.server.close)
    closer.start()
    assert wait_until(lambda: rig.server._model._stopping)
    release.set()
    for thread in (closer, running, queued):
        thread.join(5)
    assert outcomes == {"running": True, "queued": "LAYA_WORKER_STOPPING"}
    with pytest.raises(AutoError, match="LAYA_WORKER_STOPPING"):
        rig.server._model.call(lambda: None)
    rig.server.close()


def test_close_leaves_a_socket_it_does_not_own(home, config):
    rig = Rig(home, config)
    rig.server.start()
    rig.path.unlink()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as other:
        other.bind(str(rig.path))
        rig.server.close()
        assert rig.path.exists()


def test_missing_worker_is_reported_quickly(home):
    started = time.monotonic()
    with pytest.raises(AutoError, match="LAYA_WORKER_UNAVAILABLE"):
        LayaUDSClient(home / "absent.sock").ping()
    assert time.monotonic() - started < 1


@pytest.mark.parametrize("seconds", [0, -1, math.nan, math.inf, "5", True, None])
def test_invalid_timeouts_are_refused(home, config, seconds):
    with pytest.raises(AutoError, match="LAYA_TIMEOUT_INVALID"):
        LayaUDSServer(home / "s", config=config, idle_timeout_seconds=seconds)


# -- the real loader, with stand-in modules ----------------------------------------

def test_real_loader_limits_the_cache_and_checks_the_device(monkeypatch):
    calls = []
    agent = types.SimpleNamespace(
        cfg={}, predict=lambda state, questions: {"answers": {}},
        tok=type("Tok", (), {"mask_token": "[MASK]",
                             "__call__": lambda self, text, **k: {"input_ids": text.split()}})(),
    )
    core = types.ModuleType("mlx.core")
    core.set_cache_limit = lambda limit: calls.append(("limit", limit))
    core.clear_cache = lambda: calls.append("clear")
    core.default_device = lambda: "Device(gpu, 0)"
    package = types.ModuleType("mlx")
    package.core = core
    laya = types.ModuleType("laya_mlx")
    laya.load = lambda folder, **options: calls.append(("load", folder)) or agent
    for name, module in (("mlx", package), ("mlx.core", core), ("laya_mlx", laya)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(lw.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(lw.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(lw.importlib.metadata, "version", lambda name: "9.9")

    backend = lw.load_mlx_backend({"model_dir": "folder"})
    assert calls == [("limit", 128 * 1024 * 1024), ("load", "folder")]
    assert backend.metadata["default_device"] == "gpu"
    assert backend.count_tokens("a [MASK] b") == 2
    backend.preflight("state", QUESTIONS)
    assert backend.predict("state", QUESTIONS) == {"answers": {}}
    backend.close()
    assert calls[-1] == "clear"

    core.default_device = lambda: "something else"
    del core.set_cache_limit
    with pytest.raises(AutoError, match="MLX_DEVICE_UNKNOWN"):
        lw.load_mlx_backend({"model_dir": "folder"})


def test_real_loader_refuses_other_machines_and_missing_packages(monkeypatch):
    monkeypatch.setattr(lw.platform, "system", lambda: "Linux")
    with pytest.raises(AutoError, match="MLX_APPLE_SILICON_REQUIRED"):
        lw.load_mlx_backend({})
    monkeypatch.setattr(lw.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(lw.platform, "machine", lambda: "arm64")
    monkeypatch.setitem(sys.modules, "laya_mlx", None)
    with pytest.raises(AutoError, match="MLX_NOT_INSTALLED"):
        lw.load_mlx_backend({})


# -- process entry point --------------------------------------------------------------

def test_worker_process_serves_and_stops_on_sigterm(home, config):
    config_path = home / "config.json"
    write_manifest(config_path, config)
    path = lw.default_socket_path(home)
    process = subprocess.Popen(
        [sys.executable, "-m", "jev_auto.v2.laya_worker", "--config", str(config_path), "--socket", str(path)],
        env={**os.environ, "PYTHONPATH": str(RUNTIME), "PYTHONDONTWRITEBYTECODE": "1"}, stderr=subprocess.PIPE)
    try:
        client = LayaUDSClient(path)

        def ready():
            try:
                return client.ping()["pid"] == process.pid
            except AutoError:
                return False

        assert wait_until(ready, 10)
        process.send_signal(signal.SIGTERM)
        assert process.wait(10) == 0
        assert not path.exists()
    finally:
        process.kill()
        process.communicate()


def test_main_reports_fixed_codes(home, capsys):
    assert lw.main(["--config", str(home / "absent.json")]) == 1
    write_manifest(home / "list.json", [])
    assert lw.main(["--config", str(home / "list.json")]) == 1
    assert capsys.readouterr().err.split() == ["MLX_CONFIG_UNREADABLE", "MLX_CONFIG_INVALID"]


def test_third_party_imports_happen_only_in_the_real_loader():
    tree = ast.parse(Path(lw.__file__).read_text())
    loader = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_mlx_backend")
    inside = set(ast.walk(loader))

    def outsiders(nodes):
        names = {a.name.split(".")[0] for n in nodes if isinstance(n, ast.Import) for a in n.names}
        names |= {n.module.split(".")[0] for n in nodes if isinstance(n, ast.ImportFrom) and n.level == 0}
        return names - set(sys.stdlib_module_names)

    assert outsiders(n for n in ast.walk(tree) if n not in inside) == set()
    assert outsiders(inside) == {"laya_mlx", "mlx"}
