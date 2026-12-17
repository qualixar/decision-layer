"""Shared warm Laya-MLX worker on a private Unix domain socket (v2.0).

One process keeps the local model warm and answers every client of this user.
It never listens on TCP and never calls a provider.

- Transport: one canonical-JSON line per connection, at most `MAX_FRAME_BYTES`,
  on a 0600 socket inside a 0700 folder. The kernel must confirm that the peer
  runs as this user; a peer it cannot identify is refused.
- Integrity: the artifact manifest and every file it lists are hashed when the
  model loads. Each prediction then compares file identity (device, inode,
  size, mtime, ctime), which takes microseconds instead of rehashing weights.
- Data boundary: a restricted request that does not fit the local model
  abstains. It is never marked as eligible for a cloud provider.

The model configuration is fixed when the server is built, so a client cannot
point the worker at other weights.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import queue
import re
import secrets
import selectors
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple

from ..common import AutoError, canonical, decode, home_root, private_dir, read_private, safe_path, write_private
from ..mlx_preflight import options, preflight
from ..platform_fs import file_lock, verify_private_dir
from ..protocol import validate_questions
from .user_policy import DATA_CLASSIFICATIONS

MAX_FRAME_BYTES = 150_000
MAX_SOCKET_PATH_BYTES = 100
MAX_CLIENTS = 16
MAX_LAYA_TOKENS = 512
MAX_LAYA_CHOICE_BRANCHES = 8
MLX_CACHE_LIMIT_BYTES = 128 * 1024 * 1024
DEFAULT_IDLE_TIMEOUT_SECONDS = 600.0
FRAME_READ_SECONDS = 10.0
STOP_JOIN_SECONDS = 10.0
SOCKET_NAME = "laya-v2.sock"
SHARED_LAYA_SOCKET_RELPATH = f"laya-uds/{SOCKET_NAME}"

_MAX_MANIFEST_BYTES = 100_000
_MAX_CONFIG_BYTES = 32_000
_SHA256 = re.compile(r"[0-9a-f]{64}")
_REQUEST_FIELDS = {
    "ping": frozenset(),
    "status": frozenset(),
    "load": frozenset(),
    "evict": frozenset(),
    "shutdown": frozenset(),
    "predict": frozenset({"state", "questions", "data_classification"}),
}

TokenCounter = Callable[[str], int]
BackendFactory = Callable[[Mapping[str, Any]], Any]


# --------------------------------------------------------------------------
# Socket location and peer identity
# --------------------------------------------------------------------------

def _require_unix_sockets() -> None:
    if os.name == "nt" or not hasattr(socket, "AF_UNIX"):
        raise AutoError("LAYA_UDS_UNSUPPORTED")


def _checked_length(path: Path) -> Path:
    if len(os.fsencode(path)) > MAX_SOCKET_PATH_BYTES:
        raise AutoError("SOCKET_PATH_TOO_LONG")
    return path


def default_socket_path(base: Path | None = None) -> Path:
    """Return the worker socket path inside a private (0700) folder.

    Without `base`, a state folder too long for a socket address falls back to
    the short per-user folder the broker uses.
    """
    _require_unix_sockets()
    folder = (Path(base) if base is not None else home_root()) / "laya-uds"
    try:
        return _checked_length(private_dir(folder) / SOCKET_NAME)
    except AutoError as error:
        if base is not None or str(error) != "SOCKET_PATH_TOO_LONG":
            raise
    from ..ipc import _private_socket_folder

    temp_root = Path("/private/tmp" if sys.platform == "darwin" else "/tmp")
    return _checked_length(_private_socket_folder(temp_root, os.getuid()) / SOCKET_NAME)


def default_laya_socket_path(base: Path | None = None) -> Path:
    """Canonical shared Laya UDS path (`<state_root>/laya-uds/laya-v2.sock`)."""
    return default_socket_path(base)


def _verify_socket(path: Path) -> os.stat_result:
    """Require a real 0600 socket owned by this user in a private folder."""
    verify_private_dir(path.parent)
    info = path.lstat()
    if (
        not stat.S_ISSOCK(info.st_mode)
        or stat.S_IMODE(info.st_mode) & 0o177
        or info.st_uid != os.getuid()
    ):
        raise AutoError("UNSAFE_SOCKET")
    return info


def peer_uid(sock: socket.socket) -> int:
    """Ask the kernel which user is on the other end of a connected socket."""
    if sys.platform.startswith("linux"):  # other systems order this struct differently
        try:
            raw = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            return struct.unpack("3i", raw)[1]
        except (AttributeError, OSError, struct.error):
            raise AutoError("IPC_PEER_UNVERIFIED") from None
    try:
        getpeereid = ctypes.CDLL(None, use_errno=True).getpeereid
    except (AttributeError, OSError, TypeError):
        raise AutoError("IPC_PEER_UNVERIFIED") from None
    getpeereid.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
    getpeereid.restype = ctypes.c_int
    uid, gid = ctypes.c_uint(), ctypes.c_uint()
    if getpeereid(sock.fileno(), ctypes.byref(uid), ctypes.byref(gid)) != 0:
        raise AutoError("IPC_PEER_UNVERIFIED")
    return uid.value


def verify_peer(sock: socket.socket) -> None:
    """Refuse a peer that is another user or that the kernel cannot identify."""
    try:
        uid = peer_uid(sock)
    except AutoError:
        raise
    except Exception:
        raise AutoError("IPC_PEER_UNVERIFIED") from None
    if type(uid) is not int or uid != os.geteuid():
        raise AutoError("IPC_PEER_UID")


# --------------------------------------------------------------------------
# Framing
# --------------------------------------------------------------------------

def _encode_frame(value: Any) -> bytes:
    data = canonical(value) + b"\n"
    if len(data) > MAX_FRAME_BYTES:
        raise AutoError("FRAME_TOO_LARGE")
    return data


def _remaining(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError
    return left


def _read_frame(sock: socket.socket, deadline: float) -> dict[str, Any]:
    """Read exactly one canonical JSON object. The deadline covers the whole frame."""
    data = bytearray()
    while b"\n" not in data:
        sock.settimeout(_remaining(deadline))
        chunk = sock.recv(min(65_536, MAX_FRAME_BYTES + 1 - len(data)))
        if not chunk:
            raise AutoError("IPC_EOF")
        data.extend(chunk)
        if len(data) > MAX_FRAME_BYTES:
            raise AutoError("FRAME_TOO_LARGE")
    line, extra = bytes(data).split(b"\n", 1)
    if extra:
        raise AutoError("IPC_ONE_REQUEST_PER_CONNECTION")
    value = decode(line, MAX_FRAME_BYTES)
    # Also refuses duplicate keys, which two readers could interpret differently.
    if not isinstance(value, dict) or canonical(value) != line:
        raise AutoError("FRAME_NOT_CANONICAL")
    return value


# --------------------------------------------------------------------------
# Artifact integrity
# --------------------------------------------------------------------------

class FileIdentity(NamedTuple):
    """What changes when a file is replaced or modified. ctime cannot be set back."""

    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int


@dataclass(frozen=True)
class PinnedArtifacts:
    """Files whose SHA-256 was verified, with the identity each had then."""

    files: tuple[tuple[Path, FileIdentity], ...]


def _identity(info: os.stat_result) -> FileIdentity:
    return FileIdentity(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@contextlib.contextmanager
def _open_regular(path: Path):
    """Open a regular, single-link file without following a link at its name."""
    try:
        # O_NONBLOCK: a FIFO swapped in at this name must not hang the open.
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        raise AutoError("MLX_ARTIFACT_UNSAFE") from None
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise AutoError("MLX_ARTIFACT_UNSAFE")
        yield descriptor, _identity(info)
    finally:
        os.close(descriptor)


def hash_artifact(path: Path) -> tuple[str, FileIdentity]:
    """Return the SHA-256 and identity of a file that did not change while read."""
    path = safe_path(Path(path))
    with _open_regular(path) as (descriptor, before):
        digest = hashlib.sha256()
        while part := os.read(descriptor, 1 << 20):
            digest.update(part)
        try:
            unchanged = before == _identity(os.fstat(descriptor)) == _identity(path.lstat())
        except OSError:
            unchanged = False
        if not unchanged:
            raise AutoError("MLX_ARTIFACT_CHANGED")
        return digest.hexdigest(), before


def _artifact_path(folder: Path, name: Any) -> Path:
    if not isinstance(name, str) or not name or "\x00" in name:
        raise AutoError("MLX_ARTIFACT_PATH")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise AutoError("MLX_ARTIFACT_PATH")
    return safe_path(folder / relative)


def verify_artifacts(config: Mapping[str, Any]) -> PinnedArtifacts:
    """Hash the manifest and every file it lists, and record their identities."""
    expected = config.get("manifest_sha256")
    if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
        raise AutoError("MLX_MANIFEST_UNBOUND")
    try:
        folder = safe_path(Path(config["model_dir"]))
        manifest_path = safe_path(Path(config["artifact_manifest"]))
        weight_sha256 = config["weight_sha256"]
    except (KeyError, TypeError, ValueError):
        raise AutoError("MLX_CONFIG_INVALID") from None
    if not folder.is_dir():
        raise AutoError("MLX_MODEL_DIRECTORY")
    actual, manifest_identity = hash_artifact(manifest_path)
    if actual != expected:
        raise AutoError("MLX_MANIFEST_CHANGED")
    manifest = read_private(manifest_path, _MAX_MANIFEST_BYTES)
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict) or not isinstance(weight_sha256, str):
        raise AutoError("MLX_MANIFEST_INVALID")
    if files.get("model.safetensors") != weight_sha256:
        raise AutoError("MLX_WEIGHT_HASH")
    pinned = [(manifest_path, manifest_identity)]
    for name, sha256 in files.items():
        path = _artifact_path(folder, name)
        actual, identity = hash_artifact(path)
        if actual != sha256:
            raise AutoError("MLX_ARTIFACT_HASH")
        pinned.append((path, identity))
    result = PinnedArtifacts(tuple(pinned))
    verify_artifact_inodes(result)  # the manifest was also read outside its hash
    return result


def verify_artifact_inodes(pinned: PinnedArtifacts) -> None:
    """Raise MLX_ARTIFACT_CHANGED unless every pinned file is still the same one."""
    for path, identity in pinned.files:
        try:
            info = path.lstat()
        except OSError:
            raise AutoError("MLX_ARTIFACT_CHANGED") from None
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or _identity(info) != identity:
            raise AutoError("MLX_ARTIFACT_CHANGED")


def _run_clone(source: Path, target: Path) -> bool:
    """Ask macOS cp for a copy-on-write clone. False means the caller must copy."""
    if sys.platform != "darwin":
        return False
    try:
        done = subprocess.run(
            ["/bin/cp", "-c", str(source), str(target)],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def _copy_bytes(descriptor: int, target: Path) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(target, flags, 0o600), "wb") as output:
        while part := os.read(descriptor, 1 << 20):
            output.write(part)
        output.flush()
        os.fsync(output.fileno())


def clone_weights_apfs(src: Path, dst: Path) -> bool:
    """Duplicate a weight file to `dst`, sharing its blocks on APFS when possible.

    Returns True when `cp -c` made the file and False when a regular copy did.
    An unsafe path, an existing destination or a failed copy raises AutoError,
    and no partial file is left at `dst`.
    """
    src, dst = Path(src), Path(dst)
    if ".." in src.parts or ".." in dst.parts:
        raise AutoError("CLONE_PATH_UNSAFE")
    src, dst = safe_path(src), safe_path(dst)
    if not dst.parent.is_dir():
        raise AutoError("CLONE_PATH_UNSAFE")
    if os.path.lexists(dst):
        raise AutoError("CLONE_DESTINATION_EXISTS")
    temporary = dst.parent / f".{secrets.token_hex(8)}.clone"
    try:
        with _open_regular(src) as (descriptor, before):
            cloned = _run_clone(src, temporary)
            if not cloned:
                temporary.unlink(missing_ok=True)
                _copy_bytes(descriptor, temporary)
            if _identity(src.lstat()) != before or temporary.lstat().st_size != before.size:
                raise AutoError("MLX_ARTIFACT_CHANGED")
        temporary.chmod(0o600)
        os.link(temporary, dst)  # unlike rename, never replaces an existing file
        return cloned
    except FileExistsError:
        raise AutoError("CLONE_DESTINATION_EXISTS") from None
    except OSError:
        raise AutoError("CLONE_FAILED") from None
    finally:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# Local capacity and the restricted-data boundary
# --------------------------------------------------------------------------

_TOKEN_PIECES = re.compile(r"[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]")


def estimate_tokens(text: str) -> int:
    """Estimate a subword count when no tokenizer is available.

    Counts four letters or two digits per token and every other visible
    character as one. The loaded model's own tokenizer replaces this estimate.
    """
    total = 0
    for piece in _TOKEN_PIECES.findall(text):
        if piece.isascii() and piece.isalpha():
            total += (len(piece) + 3) // 4
        elif piece.isascii() and piece.isdigit():
            total += (len(piece) + 1) // 2
        else:
            total += 1
    return total


def _count(counter: TokenCounter, text: str) -> int:
    try:
        value = counter(text)
    except Exception:
        raise AutoError("TOKEN_COUNTER_INVALID") from None
    if type(value) is not int or value < 0:
        raise AutoError("TOKEN_COUNTER_INVALID")
    return value


def _longest_sequence(state: Any, questions: Mapping[str, Any], counter: TokenCounter) -> int:
    """Token length of the longest encoded question.

    The model encodes each question with the full state as its own sequence:
    [CLS] head [SEP] ([MASK] option)... [SEP] state [SEP].
    """
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    state_tokens = _count(counter, text)
    longest = 0
    for question in questions.values():
        head = _count(counter, f"{question['type']} question: {question['instructions']}")
        rubric = sum(1 + _count(counter, " " + option) for option in options(question))
        longest = max(longest, 1 + head + 1 + rubric + 1 + state_tokens + 1)
    return longest


def _abstention(reason: str, *, may_escalate_cloud: bool, **details: Any) -> dict[str, Any]:
    return {"ok": False, "action": "abstain", "reason": reason,
            "may_escalate_cloud": may_escalate_cloud, **details}


def _capacity_abstention(data_classification: str, **details: Any) -> dict[str, Any]:
    if data_classification == "restricted":
        return _abstention("ABSTAIN_LOCAL_CAPACITY", may_escalate_cloud=False, **details)
    return _abstention("LOCAL_CAPACITY_EXCEEDED", may_escalate_cloud=True, **details)


def check_local_capacity(
    state: Any,
    questions: Mapping[str, Any],
    *,
    data_classification: str = "restricted",
    token_counter: TokenCounter | None = None,
) -> dict[str, Any]:
    """Decide whether the local model can take this request whole.

    `may_escalate_cloud` only says that capacity is not a reason to keep the
    request local. Egress policy still has to allow any cloud call.
    Malformed questions raise AutoError.
    """
    validate_questions(questions)
    canonical(state)
    tokens = _longest_sequence(state, questions, token_counter or estimate_tokens)
    branches = max((len(q["criteria"]) for q in questions.values() if q["type"] == "choice"), default=0)
    details = {"estimated_tokens": tokens, "max_tokens": MAX_LAYA_TOKENS,
               "choice_branches": branches, "max_choice_branches": MAX_LAYA_CHOICE_BRANCHES}
    if not isinstance(data_classification, str) or data_classification not in DATA_CLASSIFICATIONS:
        return _abstention("ABSTAIN_INVALID_DATA_CLASSIFICATION", may_escalate_cloud=False, **details)
    if tokens > MAX_LAYA_TOKENS or branches > MAX_LAYA_CHOICE_BRANCHES:
        return _capacity_abstention(data_classification, **details)
    return {"ok": True, "action": "local", "reason": "WITHIN_LOCAL_CAPACITY",
            "may_escalate_cloud": False, **details}


# --------------------------------------------------------------------------
# Model backends
# --------------------------------------------------------------------------

class LayaMLXBackend:
    """The real laya_mlx agent. Build it with `load_mlx_backend`."""

    def __init__(self, agent: Any, mlx: Any, metadata: Mapping[str, Any]):
        self._agent = agent
        self._mlx = mlx
        self.metadata = dict(metadata)

    def count_tokens(self, text: str) -> int:
        tokenizer = self._agent.tok
        text = text.replace(tokenizer.mask_token, " ")
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    def preflight(self, state: Any, questions: Mapping[str, Any]) -> None:
        preflight(self._agent.tok, self._agent.cfg, state, questions)

    def predict(self, state: Any, questions: Mapping[str, Any]) -> dict[str, Any]:
        return self._agent.predict(state, questions)

    def close(self) -> None:
        self._agent = None
        gc.collect()
        clear_cache = getattr(self._mlx, "clear_cache", None)
        if callable(clear_cache):
            clear_cache()


def _device_name(mlx: Any) -> str:
    device = str(mlx.default_device()).lower()
    found = [name for name in ("gpu", "cpu") if name in device]
    if len(found) != 1:
        raise AutoError("MLX_DEVICE_UNKNOWN")
    return found[0]


def load_mlx_backend(config: Mapping[str, Any]) -> LayaMLXBackend:
    """Load laya_mlx on Apple silicon. Third-party imports happen only here."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise AutoError("MLX_APPLE_SILICON_REQUIRED")
    try:
        import laya_mlx
        import mlx.core as mlx
    except ImportError:
        raise AutoError("MLX_NOT_INSTALLED") from None
    set_cache_limit = getattr(mlx, "set_cache_limit", None)
    if callable(set_cache_limit):
        set_cache_limit(MLX_CACHE_LIMIT_BYTES)
    agent = laya_mlx.load(str(config["model_dir"]), dtype="float16", batch_size=16,
                          compile=False, cache_prompts=True)
    return LayaMLXBackend(agent, mlx, {
        "runtime_version": importlib.metadata.version("laya-mlx"),
        "default_device": _device_name(mlx),
        "cache_limit_bytes": MLX_CACHE_LIMIT_BYTES if callable(set_cache_limit) else None,
    })


class _ModelOwner:
    """Runs every backend call on one thread and evicts the model when idle.

    MLX streams belong to the thread that made them, and one thread also
    serializes inference. Waiting for the next job doubles as the idle timer,
    so an eviction can never overlap a prediction.
    """

    def __init__(self, config: Mapping[str, Any], factory: BackendFactory, idle_seconds: float):
        self._config = dict(config)
        self._factory = factory
        self._idle_seconds = idle_seconds
        self._jobs: queue.Queue[tuple[Callable[[], Any], Future] | None] = queue.Queue()
        self._gate = threading.Lock()
        self._stopping = False
        self._backend: Any = None
        self._pinned: PinnedArtifacts | None = None
        self._last_used = 0.0
        self._counters = {"loads": 0, "predictions": 0, "evictions": 0, "idle_evictions": 0}
        self._thread = threading.Thread(target=self._run, name="laya-model", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> bool:
        """Refuse new work, then wait for the current call. False if it is still running."""
        with self._gate:
            if not self._stopping:
                self._stopping = True
                self._jobs.put(None)
        self._thread.join(STOP_JOIN_SECONDS)
        return not self._thread.is_alive()

    def call(self, work: Callable[[], Any]) -> Any:
        future: Future = Future()
        with self._gate:
            if self._stopping:
                raise AutoError("LAYA_WORKER_STOPPING")
            self._jobs.put((work, future))
        return future.result()

    def snapshot(self) -> dict[str, Any]:
        """Current state, readable while a prediction runs."""
        pinned = self._pinned
        return {"loaded": self._backend is not None,
                "pinned_files": len(pinned.files) if pinned is not None else 0,
                **self._counters}

    def _run(self) -> None:
        while True:
            wait = None
            if self._backend is not None:
                wait = max(0.0, self._last_used + self._idle_seconds - time.monotonic())
            try:
                job = self._jobs.get(timeout=wait)
            except queue.Empty:
                self._discard()
                self._counters["idle_evictions"] += 1
                continue
            if job is None:
                self._discard()
                return
            self._perform(*job)

    def _perform(self, work: Callable[[], Any], future: Future) -> None:
        if self._stopping:
            future.set_exception(AutoError("LAYA_WORKER_STOPPING"))
            return
        try:
            result = work()
        except AutoError as error:
            future.set_exception(error)
        except BaseException:  # even SystemExit must not end this thread and hang callers
            # The backend is in an unknown state. Its message may hold paths or
            # request text, so only a fixed code leaves this thread.
            self._discard()
            future.set_exception(AutoError("MLX_RUNTIME_FAILURE"))
        else:
            future.set_result(result)
        self._last_used = time.monotonic()

    def _discard(self) -> bool:
        backend, self._backend, self._pinned = self._backend, None, None
        if backend is None:
            return False
        self._counters["evictions"] += 1
        close = getattr(backend, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):
                close()
        return True

    # The methods below run on the model thread only.

    def verify_artifact_inodes(self) -> None:
        """Check the pinned files, dropping the model when any of them changed."""
        if self._pinned is None:
            raise AutoError("MLX_LOAD_FIRST")
        try:
            verify_artifact_inodes(self._pinned)
        except AutoError:
            self._discard()
            raise

    def load(self) -> dict[str, Any]:
        if self._backend is not None:
            self.verify_artifact_inodes()
            return {"loaded": True, "already_loaded": True}
        pinned = verify_artifacts(self._config)
        self._backend = self._factory(dict(self._config))
        self._pinned = pinned
        self.verify_artifact_inodes()  # nothing changed while the loader read it
        self._counters["loads"] += 1
        return {"loaded": True, "already_loaded": False,
                **getattr(self._backend, "metadata", {})}

    def evict(self) -> dict[str, Any]:
        return {"evicted": self._discard()}

    def predict(self, state: Any, questions: dict[str, Any], classification: Any) -> dict[str, Any]:
        self.load()
        backend = self._backend
        capacity = check_local_capacity(state, questions, data_classification=classification,
                                        token_counter=getattr(backend, "count_tokens", None))
        if not capacity["ok"]:
            return capacity
        check = getattr(backend, "preflight", None)
        if callable(check):
            try:
                check(state, questions)
            except AutoError as error:
                if not str(error).endswith("_WOULD_TRUNCATE"):
                    raise
                return _capacity_abstention(classification, detail=str(error),
                                            estimated_tokens=capacity["estimated_tokens"])
        output = backend.predict(state, questions)
        self.verify_artifact_inodes()  # weights are memory-mapped, so check again
        self._counters["predictions"] += 1
        # The loader may name the model by its local folder; report the repository.
        return {"ok": True, "action": "answer", "estimated_tokens": capacity["estimated_tokens"],
                "output": {**output, "model": self._config.get("repository")}}


# --------------------------------------------------------------------------
# Server
# --------------------------------------------------------------------------

def _valid_seconds(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1e7:
        raise AutoError("LAYA_TIMEOUT_INVALID")
    return float(value)


class LayaUDSServer:
    """One warm worker per socket. Use `start`/`close`, `with`, or `serve_forever`."""

    def __init__(
        self,
        socket_path: Path | None = None,
        *,
        config: Mapping[str, Any],
        backend_factory: BackendFactory | None = None,
        idle_timeout_seconds: float = DEFAULT_IDLE_TIMEOUT_SECONDS,
    ):
        _require_unix_sockets()
        self._path = _checked_length(Path(socket_path).absolute()) if socket_path else default_socket_path()
        self._idle_seconds = _valid_seconds(idle_timeout_seconds)
        self._model = _ModelOwner(config, backend_factory or load_mlx_backend, self._idle_seconds)
        self._slots = threading.BoundedSemaphore(MAX_CLIENTS)
        self._handlers: set[threading.Thread] = set()
        self._handlers_gate = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._listener: socket.socket | None = None
        self._socket_identity: tuple[int, int] | None = None
        self._wake_writer: socket.socket | None = None
        self._resources = contextlib.ExitStack()
        self._started_at = 0.0

    @property
    def socket_path(self) -> Path:
        return self._path

    def __enter__(self) -> LayaUDSServer:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.close()

    def start(self) -> LayaUDSServer:
        """Bind the socket and serve on background threads."""
        if self._thread is not None:
            raise AutoError("LAYA_WORKER_ALREADY_STARTED")
        with contextlib.ExitStack() as resources:
            self._bind(resources)
            self._resources = resources.pop_all()
        self._started_at = time.monotonic()
        self._model.start()
        self._thread = threading.Thread(target=self._accept_loop, name="laya-accept", daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        """Serve until a client asks for shutdown or `request_stop` is called."""
        self.start()
        self._stop.wait()
        self.close()

    def request_stop(self) -> None:
        """Ask the server to stop without waiting. Safe in a signal handler."""
        self._stop.set()
        if self._wake_writer is not None:
            with contextlib.suppress(OSError):
                self._wake_writer.send(b"\0")

    def close(self) -> None:
        """Stop serving, free the model and remove the socket."""
        if self._thread is None:
            return
        self.request_stop()
        self._thread.join()

    def _bind(self, resources: contextlib.ExitStack) -> None:
        folder = self._path.parent
        if os.path.lexists(folder):
            verify_private_dir(folder)
        else:
            private_dir(folder)
        lock = file_lock(folder / (self._path.name + ".lock"), blocking=False)
        if not resources.enter_context(lock):
            raise AutoError("LAYA_WORKER_ALREADY_RUNNING")
        self._remove_stale_socket()
        self._wake_reader, self._wake_writer = socket.socketpair()
        resources.callback(self._wake_reader.close)
        resources.callback(self._wake_writer.close)
        self._wake_writer.setblocking(False)
        listener = resources.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
        try:
            # The folder is already 0700, so nobody else can connect before chmod.
            listener.bind(str(self._path))
            resources.callback(self._unlink_socket)
            info = self._path.lstat()
            self._socket_identity = (info.st_dev, info.st_ino)
            os.chmod(self._path, 0o600)
            _verify_socket(self._path)
            listener.listen(MAX_CLIENTS)
            listener.setblocking(False)
        except OSError:
            raise AutoError("LAYA_SOCKET_BIND_FAILED") from None
        self._listener = listener

    def _remove_stale_socket(self) -> None:
        """Clear a socket left by a crash. The held lock proves nobody serves it."""
        try:
            info = self._path.lstat()
        except FileNotFoundError:
            return
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
            raise AutoError("UNSAFE_SOCKET")
        self._path.unlink()

    def _unlink_socket(self) -> None:
        with contextlib.suppress(OSError):
            info = self._path.lstat()
            if (info.st_dev, info.st_ino) == self._socket_identity:
                self._path.unlink()

    def _accept_loop(self) -> None:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(self._listener, selectors.EVENT_READ)
                selector.register(self._wake_reader, selectors.EVENT_READ)
                while not self._stop.is_set():
                    selector.select()
                    if not self._stop.is_set():
                        self._accept_one()
        finally:
            self._stop.set()
            self._listener.close()
            self._unlink_socket()
            self._model.stop()
            with self._handlers_gate:
                handlers = list(self._handlers)
            deadline = time.monotonic() + FRAME_READ_SECONDS
            for handler in handlers:
                handler.join(max(0.0, deadline - time.monotonic()))
            self._resources.close()

    def _accept_one(self) -> None:
        try:
            connection, _ = self._listener.accept()
        except BlockingIOError:
            return
        except OSError:
            self._stop.wait(0.05)  # out of descriptors: do not spin
            return
        if not self._slots.acquire(blocking=False):
            with connection, contextlib.suppress(AutoError, OSError):
                connection.settimeout(0.2)
                verify_peer(connection)
                connection.sendall(_encode_frame({"ok": False, "error": "LAYA_WORKER_BUSY"}))
                connection.shutdown(socket.SHUT_WR)
                # Keep peer connected briefly until client drains the busy frame (avoids macOS getpeereid ENOTCONN/ECONNRESET race)
                connection.settimeout(0.05)
                connection.recv(1024)
            return
        handler = threading.Thread(target=self._handle, args=(connection,), name="laya-client", daemon=True)
        with self._handlers_gate:
            self._handlers.add(handler)
        try:
            handler.start()
        except RuntimeError:  # no thread available: drop this client, keep serving
            self._forget(handler)
            connection.close()

    def _forget(self, handler: threading.Thread) -> None:
        with self._handlers_gate:
            self._handlers.discard(handler)
        self._slots.release()

    def _handle(self, connection: socket.socket) -> None:
        stop_after = False
        try:
            with connection, contextlib.suppress(OSError):
                connection.settimeout(FRAME_READ_SECONDS)
                try:
                    verify_peer(connection)
                except AutoError:
                    return  # tell an unverified peer nothing
                try:
                    request = _read_frame(connection, time.monotonic() + FRAME_READ_SECONDS)
                    result = self._dispatch(request)
                    stop_after = request["op"] == "shutdown"
                    reply = _encode_frame({"ok": True, "result": result})
                except AutoError as error:
                    reply = _encode_frame({"ok": False, "error": str(error)})
                except TimeoutError:
                    reply = _encode_frame({"ok": False, "error": "IPC_READ_TIMEOUT"})
                except Exception:
                    reply = _encode_frame({"ok": False, "error": "LAYA_WORKER_FAILURE"})
                connection.settimeout(FRAME_READ_SECONDS)
                connection.sendall(reply)
        finally:
            self._forget(threading.current_thread())
            if stop_after:
                self.request_stop()

    def _dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        allowed = _REQUEST_FIELDS.get(op) if isinstance(op, str) else None
        if allowed is None:
            raise AutoError("LAYA_OP_UNKNOWN")
        if not set(request) - {"op"} <= allowed:
            raise AutoError("LAYA_REQUEST_INVALID")
        if op == "ping":
            return {"pong": True, "pid": os.getpid()}
        if op == "status":
            return self.status()
        if op == "shutdown":
            return {"stopping": True}
        if op == "load":
            return self._model.call(self._model.load)
        if op == "evict":
            return self._model.call(self._model.evict)
        if "state" not in request or "questions" not in request:
            raise AutoError("LAYA_REQUEST_INVALID")
        state, questions = request["state"], request["questions"]
        validate_questions(questions)
        classification = request.get("data_classification", "restricted")
        return self._model.call(lambda: self._model.predict(state, questions, classification))

    def status(self) -> dict[str, Any]:
        return {"pid": os.getpid(), "uptime_seconds": round(time.monotonic() - self._started_at, 3),
                "idle_timeout_seconds": self._idle_seconds, **self._model.snapshot()}

    def verify_artifact_inodes(self) -> None:
        """Run the per-prediction file check now; raises MLX_ARTIFACT_CHANGED."""
        self._model.call(self._model.verify_artifact_inodes)


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------

class LayaUDSClient:
    """Calls the worker, one connection per request. Safe to share across threads.

    Failures raise AutoError with a fixed code. An abstention is an ordinary
    result with `ok: False` and `action: "abstain"`.
    """

    def __init__(self, socket_path: Path | None = None, *, timeout: float = 30.0, load_timeout: float = 120.0):
        _require_unix_sockets()
        self._path = Path(socket_path).absolute() if socket_path else default_socket_path()
        self._timeout = _valid_seconds(timeout)
        self._load_timeout = _valid_seconds(load_timeout)

    def ping(self) -> dict[str, Any]:
        return self.request({"op": "ping"})

    def status(self) -> dict[str, Any]:
        return self.request({"op": "status"})

    def load(self) -> dict[str, Any]:
        return self.request({"op": "load"}, timeout=self._load_timeout)

    def evict(self) -> dict[str, Any]:
        return self.request({"op": "evict"})

    def shutdown(self) -> dict[str, Any]:
        return self.request({"op": "shutdown"})

    def predict(self, state: Any, questions: Mapping[str, Any], *,
                data_classification: str = "restricted", timeout: float | None = None) -> dict[str, Any]:
        """Ask the local model, loading it first when it was evicted."""
        return self.request({"op": "predict", "state": state, "questions": questions,
                             "data_classification": data_classification}, timeout=timeout)

    def request(self, message: Mapping[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        """Send one request. `timeout` bounds connect, send and receive together."""
        data = _encode_frame(message)
        deadline = time.monotonic() + (self._timeout if timeout is None else _valid_seconds(timeout))
        pause = 0.02
        while True:
            reply = self._exchange(data, deadline)
            # A busy worker refused the request before running it: ask again.
            if reply.get("error") != "LAYA_WORKER_BUSY" or time.monotonic() + pause >= deadline:
                break
            time.sleep(pause)
            pause = min(pause * 2, 0.5)
        if reply.get("ok") is True and isinstance(reply.get("result"), dict):
            return reply["result"]
        error = reply.get("error")
        raise AutoError(error if isinstance(error, str) else "LAYA_WORKER_PROTOCOL")

    def _exchange(self, data: bytes, deadline: float) -> dict[str, Any]:
        try:
            _verify_socket(self._path)
        except OSError:
            raise AutoError("LAYA_WORKER_UNAVAILABLE") from None
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            try:
                sock.settimeout(_remaining(deadline))
                sock.connect(str(self._path))
                verify_peer(sock)
                sock.settimeout(_remaining(deadline))
                # A worker may answer and close without reading: its reply still counts.
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    sock.sendall(data)
                return _read_frame(sock, deadline)
            except TimeoutError:
                raise AutoError("LAYA_WORKER_TIMEOUT") from None
            except OSError:
                raise AutoError("LAYA_WORKER_UNAVAILABLE") from None
            except AutoError as error:
                if str(error) == "IPC_EOF":
                    raise AutoError("LAYA_WORKER_UNAVAILABLE") from None
                raise


def _laya_binding_path(base: Path | None = None) -> Path:
    root = Path(base) if base is not None else home_root()
    return root / "laya-uds" / "laya-binding.json"


def _bind_local_mlx_manifest(cfg: dict[str, Any], *, base: Path | None = None) -> dict[str, Any]:
    """TOFU-bind `manifest_sha256` from installer's `artifact_manifest` + `weight_sha256` (F-031)."""
    if isinstance(cfg.get("manifest_sha256"), str) and len(cfg["manifest_sha256"]) == 64:
        return dict(cfg)
    raw_manifest = cfg.get("artifact_manifest")
    expected_weight = cfg.get("weight_sha256")
    if not isinstance(raw_manifest, str) or not raw_manifest.strip():
        raise AutoError("MLX_MANIFEST_UNBOUND")
    manifest_p = Path(raw_manifest).expanduser()
    if manifest_p.is_symlink() or not manifest_p.is_file():
        raise AutoError("MLX_MANIFEST_UNBOUND")
    manifest_bytes = manifest_p.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    try:
        manifest_doc = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise AutoError("MLX_MANIFEST_INVALID") from None
    files_map = manifest_doc.get("files") if isinstance(manifest_doc, dict) else None
    if isinstance(expected_weight, str) and expected_weight:
        manifest_weight = files_map.get("model.safetensors") if isinstance(files_map, dict) else None
        if not isinstance(manifest_weight, str) or manifest_weight != expected_weight:
            raise AutoError("MLX_MANIFEST_CHANGED")

    binding_path = _laya_binding_path(base)
    if binding_path.is_file() and not binding_path.is_symlink():
        stored = read_private(binding_path, 4096)
        if isinstance(stored, dict):
            stored_sha = stored.get("manifest_sha256")
            if isinstance(stored_sha, str) and stored_sha != manifest_sha:
                raise AutoError("MLX_MANIFEST_CHANGED")
    else:
        private_dir(binding_path.parent)
        write_private(
            binding_path,
            {
                "manifest_sha256": manifest_sha,
                "weight_sha256": str(expected_weight or ""),
                "bound_at": time.time(),
            },
        )
    return {**cfg, "manifest_sha256": manifest_sha}


def resolve_mlx_python_executable(
    *,
    config_path: Path | None = None,
    base: Path | None = None,
) -> str | None:
    """Return the validated `mlx-env/bin/python` recorded by the local MLX installer (F-031)."""
    try:
        cfg = _resolve_local_mlx_config(config_path=config_path, base=base, bind_manifest=False)
    except AutoError:
        return None
    py_raw = cfg.get("python")
    if not isinstance(py_raw, str) or not py_raw.strip():
        return None
    py_path = Path(py_raw).expanduser()
    # Allow symlinks inside mlx-env/bin/ (venv python points to base interpreter), verify regular target
    try:
        resolved_parent = py_path.parent.resolve()
        if not (py_path.exists() and os.access(py_path, os.X_OK) and py_path.resolve().is_file()):
            return None
        if "mlx-env" not in str(resolved_parent):
            return None
        return str(py_path)
    except OSError:
        return None


def _resolve_local_mlx_config(
    config_path: Path | None = None,
    base: Path | None = None,
    *,
    bind_manifest: bool = True,
) -> dict[str, Any]:
    candidates: list[Path] = []
    if config_path is not None:
        candidates.append(Path(config_path))
    else:
        root = Path(base) if base is not None else home_root()
        candidates.append(root / "mlx-installation.json")
        candidates.append(Path.home() / ".local" / "state" / "qualixar-jev-auto" / "mlx-installation.json")
    for cand in candidates:
        if cand.is_file() and not cand.is_symlink():
            cfg = read_private(cand, _MAX_CONFIG_BYTES)
            if isinstance(cfg, dict):
                return _bind_local_mlx_manifest(cfg, base=base) if bind_manifest else cfg
    raise AutoError("MLX_CONFIG_NOT_FOUND")


def serve_laya_uds(
    *,
    socket_path: Path | None = None,
    config_path: Path | None = None,
    idle_timeout_seconds: float = DEFAULT_IDLE_TIMEOUT_SECONDS,
    base: Path | None = None,
) -> None:
    """Start the shared warm Laya-MLX UDS service with 10-minute idle eviction."""
    config = _resolve_local_mlx_config(config_path=config_path, base=base)
    sock = Path(socket_path) if socket_path is not None else default_socket_path(base)
    server = LayaUDSServer(sock, config=config, idle_timeout_seconds=idle_timeout_seconds)
    for number in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(ValueError, OSError):
            signal.signal(number, lambda *_: server.request_stop())
    server.serve_forever()


def main(argv: list[str] | None = None) -> int:
    """Run the worker in the foreground with a private JSON model configuration."""
    parser = argparse.ArgumentParser(prog="laya_worker", description="Shared warm Laya-MLX worker")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--socket", type=Path)
    parser.add_argument("--idle-timeout", type=float, default=DEFAULT_IDLE_TIMEOUT_SECONDS)
    args = parser.parse_args(argv)
    try:
        config = read_private(args.config, _MAX_CONFIG_BYTES)
        if not isinstance(config, dict):
            raise AutoError("MLX_CONFIG_INVALID")
        server = LayaUDSServer(args.socket, config=config, idle_timeout_seconds=args.idle_timeout)
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, lambda *_: server.request_stop())
        server.serve_forever()
    except (AutoError, OSError) as error:
        print(str(error) if isinstance(error, AutoError) else "MLX_CONFIG_UNREADABLE", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
