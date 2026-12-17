"""Human-in-the-loop approval store and HMAC grant protocol for Decision Layer v2.

Agents can create pending requests (egress ask, MUST_ASK arguments, SHORTLIST
candidate selection, cap overrides) but ONLY a human action through the local
loopback Decision Console can mint the HMAC grant bound to the exact request
digest. No tool argument can self-grant approval.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import hmac
import html
import json
import os
import secrets
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from ..common import AutoError, canonical, decode, digest, home_root, private_dir, trusted_path

DEFAULT_APPROVALS_DB = "approvals.sqlite3"
DEFAULT_APPROVAL_TTL_SECONDS = 600.0
CONSOLE_RUNTIME_FILENAME = "console_runtime.json"
_HMAC_KEY_BYTES = 32
_AUTO_CONSOLE_LOCK = threading.Lock()
_AUTO_CONSOLES: dict[Path, Any] = {}

APPROVAL_KINDS = frozenset({
    "egress_ask",
    "provider_folder",
    "must_ask",
    "shortlist",
    "cap_override",
})
DECISION_KINDS = frozenset({
    "allow_once",
    "always_folder_provider",
    "deny",
    "must_ask_args",
    "shortlist_pick",
})
ALLOWED_DECISIONS_BY_KIND: dict[str, frozenset[str]] = {
    "egress_ask": frozenset({"allow_once", "always_folder_provider", "deny"}),
    "provider_folder": frozenset({"allow_once", "always_folder_provider", "deny"}),
    "cap_override": frozenset({"allow_once", "deny"}),
    "must_ask": frozenset({"must_ask_args", "deny"}),
    "shortlist": frozenset({"shortlist_pick", "deny"}),
}

# Host capability matrix for in-host rendering vs loopback Decision Console fallback.
HOST_RENDER_MATRIX: dict[str, dict[str, Any]] = {
    "claude-code": {
        "elicitation": True,
        "mcp_apps_ui": False,
        "fallback": "approval_url",
    },
    "antigravity": {
        "elicitation": True,
        "mcp_apps_ui": True,
        "fallback": "approval_url",
    },
    "codex": {
        "elicitation": False,
        "mcp_apps_ui": False,
        "fallback": "approval_url",
    },
    "vscode": {
        "elicitation": True,
        "mcp_apps_ui": True,
        "fallback": "approval_url",
    },
}


def resolve_approvals_db_path(base: Path | str | None = None) -> Path:
    root = Path(base).expanduser() if base is not None else home_root()
    return root / DEFAULT_APPROVALS_DB


def _is_loopback_port_open(base_url: str) -> bool:
    try:
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or not parsed.port or parsed.port <= 0:
            return False
        with socket.create_connection(("127.0.0.1", int(parsed.port)), timeout=0.15):
            return True
    except OSError:
        return False


def discover_console_base_url(state_base: Path | str | None = None) -> str | None:
    """Discover a live loopback Decision Console from `<state_base>/console_runtime.json`."""
    root = Path(state_base).expanduser().absolute() if state_base is not None else home_root()
    rt = root / CONSOLE_RUNTIME_FILENAME
    if not rt.is_file() or rt.is_symlink():
        return None
    try:
        data = json.loads(rt.read_text(encoding="utf-8"))
        base_url = str(data.get("base_url") or "").rstrip("/")
        pid = int(data.get("pid") or 0)
        if pid > 0:
            try:
                os.kill(pid, 0)
            except OSError:
                return None
        if base_url and _is_loopback_port_open(base_url):
            return base_url
    except Exception:
        return None
    return None


def _shutdown_auto_consoles() -> None:
    with _AUTO_CONSOLE_LOCK:
        servers = list(_AUTO_CONSOLES.values())
        _AUTO_CONSOLES.clear()
    for srv in servers:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass


atexit.register(_shutdown_auto_consoles)


def stop_loopback_console(state_base: Path | str | None = None) -> bool:
    """Stop an auto-started loopback Decision Console (in-process or detached) for `state_base`."""
    root = Path(state_base).expanduser().absolute() if state_base is not None else home_root()
    stopped = False
    with _AUTO_CONSOLE_LOCK:
        srv = _AUTO_CONSOLES.pop(root, None)
    if srv is not None:
        try:
            srv.shutdown()
            srv.server_close()
            stopped = True
        except Exception:
            pass
    rt = root / CONSOLE_RUNTIME_FILENAME
    if rt.is_file() and not rt.is_symlink():
        try:
            data = json.loads(rt.read_text(encoding="utf-8"))
            pid = int(data.get("pid") or 0)
            if pid > 0 and pid != os.getpid():
                try:
                    os.kill(pid, signal.SIGTERM)
                    stopped = True
                except OSError:
                    pass
        except Exception:
            pass
        try:
            rt.unlink(missing_ok=True)
        except OSError:
            pass
    return stopped


def _spawn_detached_console(root: Path, *, idle_seconds: float = 600.0) -> str | None:
    """Spawn a detached loopback Decision Console subprocess that survives one-shot CLI exit."""
    runtime_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from pathlib import Path; "
        "from src.adl.api.setup_server import run_console_daemon; "
        "run_console_daemon(Path(sys.argv[2]), idle_seconds=float(sys.argv[3]))"
    )
    cmd = [sys.executable, "-I", "-S", "-B", "-c", code, str(runtime_root), str(root), str(idle_seconds)]
    env = dict(os.environ)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    try:
        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
            env=env,
        )
    except OSError:
        return None
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        found = discover_console_base_url(root)
        if found:
            return found
        time.sleep(0.04)
    return None


def ensure_loopback_console(state_base: Path | str | None = None) -> str | None:
    """Discover or lazily start a persistent loopback Decision Console bound to `127.0.0.1:<port>`.

    Spawns a detached daemon by default so approval links remain live even after a one-shot
    `qdecide run` CLI exits. Set `DECISION_CONSOLE_INPROCESS=1` to run an in-process thread.
    """
    root = Path(state_base).expanduser().absolute() if state_base is not None else home_root()
    found = discover_console_base_url(root)
    if found:
        return found
    if os.environ.get("DECISION_CONSOLE_NO_AUTOSTART") == "1":
        return None
    with _AUTO_CONSOLE_LOCK:
        found = discover_console_base_url(root)
        if found:
            return found
        if os.environ.get("DECISION_CONSOLE_INPROCESS") != "1":
            private_dir(root)
            try:
                idle_s = float(os.environ.get("DECISION_CONSOLE_IDLE_SECONDS", "600"))
            except ValueError:
                idle_s = 600.0
            spawned = _spawn_detached_console(root, idle_seconds=max(10.0, idle_s))
            if spawned:
                return spawned
        existing = _AUTO_CONSOLES.get(root)
        if existing is not None:
            url = f"http://127.0.0.1:{existing.server_port}"
            if _is_loopback_port_open(url):
                return url
            try:
                existing.server_close()
            except Exception:
                pass
            _AUTO_CONSOLES.pop(root, None)
        try:
            from src.adl.api.setup_server import SetupController, SetupServer

            private_dir(root)
            controller = SetupController(root)
            server = SetupServer(
                ("127.0.0.1", 0),
                controller,
                state_base=root,
                approval_credential_store=None,
            )
            thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.1},
                daemon=True,
                name="qdl-auto-console",
            )
            thread.start()
            _AUTO_CONSOLES[root] = server
            return f"http://127.0.0.1:{server.server_port}"
        except Exception:
            return None


def resolve_console_base_url(
    *,
    console_base_url: str | None = None,
    state_base: Path | str | None = None,
) -> str:
    """Resolve a live loopback Decision Console base URL (never returns port 0)."""
    for candidate in (console_base_url, os.environ.get("DECISION_CONSOLE_URL")):
        if isinstance(candidate, str) and candidate.strip():
            cleaned = candidate.strip().rstrip("/")
            parsed = urlparse(cleaned)
            if parsed.port != 0:
                return cleaned
    started = ensure_loopback_console(state_base)
    if started:
        return started.rstrip("/")
    raise AutoError("DECISION_CONSOLE_UNAVAILABLE")


def compute_request_digest(
    *,
    kind: str,
    recipe_id: str | None = None,
    shape_sha256: str | None = None,
    data_classification: str | None = None,
    provider: str | None = None,
    media_files: Sequence[Mapping[str, Any]] = (),
    reserved_nano_usd: int = 0,
    workspace_path: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Canonical SHA-256 binding an approval grant to the exact request parameters."""
    norm_media = sorted(
        (
            {
                "path": str(item.get("path", "")),
                "size_bytes": int(item.get("size_bytes", item.get("size", 0))),
                "sha256": str(item.get("sha256", "")),
            }
            for item in media_files
            if isinstance(item, Mapping)
        ),
        key=lambda x: (x["path"], x["size_bytes"], x["sha256"]),
    )
    payload = {
        "kind": str(kind),
        "recipe_id": recipe_id or "",
        "shape_sha256": shape_sha256 or "",
        "data_classification": data_classification or "",
        "provider": provider or "",
        "media_files": norm_media,
        "reserved_nano_usd": int(reserved_nano_usd),
        "workspace_path": str(workspace_path or ""),
        "extra": dict(extra or {}),
    }
    return digest(payload)


def _grant_mac(
    key: bytes,
    approval_id: str,
    request_digest: str,
    decision_kind: str,
    payload_hash: str,
) -> str:
    msg = f"{approval_id}:{request_digest}:{decision_kind}:{payload_hash}".encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def _load_keychain_secret(service_provider: str, credential_store: Any | None = None) -> bytes | None:
    if os.environ.get("DECISION_LAYER_DISABLE_KEYCHAIN") == "1":
        return None
    store = credential_store
    if store is None:
        try:
            from src.adl.api.credential_store import credential_store_for_platform
            store = credential_store_for_platform(interactive=False)
        except Exception:
            return None
    try:
        available = getattr(store, "available", None)
        if callable(available) and not available():
            return None
        val = store.get(service_provider)
        if isinstance(val, str) and len(val) >= 32:
            return bytes.fromhex(val) if len(val) == 64 else val.encode("utf-8")
    except Exception:
        return None
    return None


def _save_keychain_secret(service_provider: str, raw_key: bytes, credential_store: Any | None = None) -> bool:
    if os.environ.get("DECISION_LAYER_DISABLE_KEYCHAIN") == "1":
        return False
    store = credential_store
    if store is None:
        try:
            from src.adl.api.credential_store import credential_store_for_platform
            store = credential_store_for_platform(interactive=False)
        except Exception:
            return False
    try:
        available = getattr(store, "available", None)
        if callable(available) and not available():
            return False
        store.put(service_provider, raw_key.hex())
        return True
    except Exception:
        return False


def supports_elicitation(client_capabilities: Mapping[str, Any] | None) -> bool:
    """Return True when the MCP client advertised elicitation support."""
    if not isinstance(client_capabilities, Mapping):
        return False
    return isinstance(client_capabilities.get("elicitation"), Mapping)


def build_elicitation_request(approval: Mapping[str, Any]) -> dict[str, Any]:
    """Build an MCP 2025-06-18 `elicitation/create` payload for MUST_ASK, SHORTLIST, or egress."""
    kind = str(approval.get("kind", "egress_ask"))
    summary = approval.get("summary") if isinstance(approval.get("summary"), Mapping) else {}
    approval_id = str(approval.get("approval_id", ""))
    if kind == "must_ask":
        missing = list(summary.get("missing_args") or ())
        props = {
            str(arg): {"type": "string", "title": str(arg), "minLength": 1}
            for arg in missing
            if isinstance(arg, str) and arg
        }
        return {
            "method": "elicitation/create",
            "params": {
                "message": (
                    f"Supply missing required arguments for {summary.get('selected_id', 'tool')} "
                    f"(approval {approval_id}). Submit via the local Decision Console."
                ),
                "requestedSchema": {
                    "type": "object",
                    "properties": props,
                    "required": list(props.keys()),
                },
            },
        }
    if kind == "shortlist":
        cands = list(summary.get("candidates") or ())
        enum_vals = [str(c.get("id") if isinstance(c, Mapping) else c) for c in cands if c]
        return {
            "method": "elicitation/create",
            "params": {
                "message": f"Choose one shortlisted option (approval {approval_id}).",
                "requestedSchema": {
                    "type": "object",
                    "properties": {
                        "selected_id": {
                            "type": "string",
                            "enum": enum_vals or ["cancel"],
                        }
                    },
                    "required": ["selected_id"],
                },
            },
        }
    return {
        "method": "elicitation/create",
        "params": {
            "message": (
                f"Approve {summary.get('provider', 'cloud provider')} for "
                f"{summary.get('recipe_id', 'decision')} ({summary.get('reason', kind)})?"
            ),
            "requestedSchema": {
                "type": "object",
                "properties": {
                    "decision": {
                        "type": "string",
                        "enum": ["allow_once", "deny"],
                    }
                },
                "required": ["decision"],
            },
        },
    }


def render_ui_approval_widget(approval: Mapping[str, Any], *, console_url: str) -> str:
    """Self-contained HTML widget for MCP Apps `ui://qualixar-decision/approval/<id>`.

    Always submits human choice to the loopback Decision Console; never through the model.
    """
    aid = html.escape(str(approval.get("approval_id", "")), quote=True)
    kind = html.escape(str(approval.get("kind", "")), quote=True)
    summary = approval.get("summary") if isinstance(approval.get("summary"), Mapping) else {}
    recipe = html.escape(str(summary.get("recipe_id") or summary.get("selected_id") or "decision"), quote=True)
    provider = html.escape(str(summary.get("provider") or "local"), quote=True)
    reason = html.escape(str(summary.get("reason") or kind), quote=True)
    ws = html.escape(str(approval.get("workspace_path") or summary.get("workspace_path") or "(none)"), quote=True)
    cls_val = html.escape(str(summary.get("data_classification") or "restricted"), quote=True)
    est_tok = html.escape(str(summary.get("estimated_tokens") or 0), quote=True)
    link = html.escape(console_url, quote=True)
    extra_parts: list[str] = []
    media_files = summary.get("media_files")
    if isinstance(media_files, list) and media_files:
        items = "".join(
            f"<li><code>{html.escape(str(m.get('name', m) if isinstance(m, Mapping) else m), quote=True)}</code></li>"
            for m in media_files[:10]
        )
        extra_parts.append(f"<p><strong>Media files:</strong></p><ul>{items}</ul>")
    need_preview = summary.get("need_preview")
    if isinstance(need_preview, str) and need_preview and cls_val != "restricted":
        extra_parts.append(f"<p><strong>Request:</strong> {html.escape(need_preview, quote=True)}</p>")
    cands = summary.get("candidates")
    if isinstance(cands, list) and cands:
        citems = "".join(
            f"<li><code>{html.escape(str(c.get('id', '')), quote=True)}</code>"
            + (
                f" — {html.escape(str(c.get('description', ''))[:160], quote=True)}"
                if isinstance(c, Mapping) and c.get("description")
                else ""
            )
            + "</li>"
            for c in cands[:8]
            if isinstance(c, Mapping)
        )
        if citems:
            extra_parts.append(f"<p><strong>Candidates:</strong></p><ul>{citems}</ul>")
    extra_html = "".join(extra_parts)
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<title>Qualixar Approval Request</title>"
        "<style>body{background:#0e1220;color:#eef2ff;font:14px/1.5 system-ui;padding:16px}"
        ".card{background:#1a2234;border:1px solid #354260;border-radius:12px;padding:16px;max-width:560px}"
        "a.btn{display:inline-block;background:#f59e0b;color:#111827;padding:8px 14px;border-radius:8px;"
        "font-weight:700;text-decoration:none;margin-top:8px}</style></head><body><div class='card'>"
        f"<h2>Human Approval Required</h2><p><strong>ID:</strong> <code>{aid}</code></p>"
        f"<p><strong>Kind:</strong> {kind} · <strong>Target:</strong> <code>{recipe}</code> · "
        f"<strong>Provider:</strong> <code>{provider}</code></p>"
        f"<p><strong>Folder:</strong> <code>{ws}</code> · <strong>Classification:</strong> <code>{cls_val}</code> · "
        f"<strong>Est. Tokens:</strong> {est_tok}</p>"
        f"<p><strong>Reason:</strong> {reason}</p>{extra_html}"
        f"<p>Approvals are granted only in the local Decision Console and never through chat.</p>"
        f"<a class='btn' href='{link}' target='_blank' rel='noreferrer'>Open Local Decision Console</a>"
        "</div></body></html>"
    )


class ApprovalStore:
    """Private 0600 SQLite WAL store for pending approvals and HMAC-signed human grants."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        secret_key: bytes | None = None,
        credential_store: Any | None = None,
    ) -> None:
        self.path = Path(db_path).expanduser().absolute()
        self._explicit_key = secret_key
        self._credential_store = credential_store
        private_dir(self.path.parent)
        trusted_path(self.path)
        self._init_schema()

    @contextlib.contextmanager
    def _conn(self):
        trusted_path(self.path)
        old = os.umask(0o077)
        try:
            conn = sqlite3.connect(self.path, timeout=5.0, isolation_level=None)
        finally:
            os.umask(old)
        if os.name != "nt" and self.path.exists():
            self.path.chmod(0o600)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS pending_approvals (
                    approval_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    request_digest TEXT NOT NULL,
                    summary_json BLOB NOT NULL,
                    workspace_path TEXT,
                    provider TEXT,
                    recipe_id TEXT,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    status TEXT NOT NULL,
                    decision_kind TEXT,
                    decision_payload BLOB,
                    grant_hmac TEXT,
                    decided_at REAL,
                    consumed_at REAL
                );
                CREATE TABLE IF NOT EXISTS folder_provider_grants (
                    folder_path TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    allow_media INTEGER NOT NULL DEFAULT 0,
                    granted_at REAL NOT NULL,
                    expires_at REAL NOT NULL DEFAULT 0,
                    granted_via TEXT NOT NULL DEFAULT 'console',
                    PRIMARY KEY (folder_path, provider)
                );
                CREATE TABLE IF NOT EXISTS used_launch_tokens (
                    token_hash TEXT PRIMARY KEY,
                    used_at REAL NOT NULL
                );
                """
            )
            c.execute("BEGIN IMMEDIATE")
            try:
                fcols = {r[1] for r in c.execute("PRAGMA table_info(folder_provider_grants)").fetchall()}
                if "expires_at" not in fcols:
                    try:
                        c.execute("ALTER TABLE folder_provider_grants ADD COLUMN expires_at REAL NOT NULL DEFAULT 0")
                    except sqlite3.OperationalError as err:
                        if "duplicate column name" not in str(err).lower():
                            raise
                if "granted_via" not in fcols:
                    try:
                        c.execute("ALTER TABLE folder_provider_grants ADD COLUMN granted_via TEXT NOT NULL DEFAULT 'console'")
                    except sqlite3.OperationalError as err:
                        if "duplicate column name" not in str(err).lower():
                            raise
                pcols = {r[1] for r in c.execute("PRAGMA table_info(pending_approvals)").fetchall()}
                if "presence_proof" not in pcols:
                    try:
                        c.execute("ALTER TABLE pending_approvals ADD COLUMN presence_proof BLOB")
                    except sqlite3.OperationalError as err:
                        if "duplicate column name" not in str(err).lower():
                            raise
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise

    def mint_launch_token(self, approval_id: str) -> str:
        """Mint an HMAC-bound single-use browser launch token for `/v2/approvals/<id>?t=...`."""
        key = self._hmac_key()
        return hmac.new(key, f"console-launch:{approval_id}".encode("utf-8"), hashlib.sha256).hexdigest()[:40]

    def verify_and_consume_launch_token(self, approval_id: str, supplied: str, *, now: float | None = None) -> bool:
        """Verify and consume a single-use per-approval console launch token."""
        if not isinstance(approval_id, str) or not approval_id or not isinstance(supplied, str) or not supplied.isascii():
            return False
        row = self.get_approval(approval_id)
        if row is None:
            return False
        ts = time.time() if now is None else float(now)
        if ts > float(row["expires_at"]):
            return False
        expected = self.mint_launch_token(approval_id)
        if not hmac.compare_digest(supplied.encode("ascii"), expected.encode("ascii")):
            return False
        tok_hash = hashlib.sha256(f"{approval_id}:{supplied}".encode("ascii")).hexdigest()
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                seen = c.execute(
                    "SELECT 1 FROM used_launch_tokens WHERE token_hash = ?",
                    (tok_hash,),
                ).fetchone()
                if seen is not None:
                    c.execute("ROLLBACK")
                    return False
                c.execute(
                    "INSERT INTO used_launch_tokens(token_hash, used_at) VALUES (?, ?)",
                    (tok_hash, ts),
                )
                c.execute("COMMIT")
                return True
            except Exception:
                c.execute("ROLLBACK")
                return False

    def approval_preview_url(self, approval_id: str, *, console_base_url: str | None = None) -> str:
        """Read-only preview link returned in agent tool payloads (NEVER includes a bearer token)."""
        base_url = resolve_console_base_url(
            console_base_url=console_base_url,
            state_base=self.path.parent,
        )
        return f"{base_url}/v2/approvals/{approval_id}"

    def approval_launch_url(self, approval_id: str, *, console_base_url: str | None = None) -> str:
        """Human-only single-use approval-scoped link (for `qdecide ui --approve <id>`, NEVER agent JSON)."""
        base_url = resolve_console_base_url(
            console_base_url=console_base_url,
            state_base=self.path.parent,
        )
        launch_tok = self.mint_launch_token(approval_id)
        return f"{base_url}/v2/approvals/{approval_id}?t={launch_tok}"

    def _key_path(self) -> Path:
        return self.path.with_name(self.path.name + ".hmac.key")

    def _hmac_key(self) -> bytes:
        if self._explicit_key is not None:
            return self._explicit_key
        # Use Keychain only when an explicit credential_store was injected; otherwise
        # keep the per-DB 0600 key deterministic across tests and multi-process brokers.
        if self._credential_store is not None:
            kc = _load_keychain_secret("approval-hmac", self._credential_store)
            if kc is not None:
                return kc
            fresh = secrets.token_bytes(_HMAC_KEY_BYTES)
            if _save_keychain_secret("approval-hmac", fresh, self._credential_store):
                return fresh
        key_path = self._key_path()
        if key_path.is_symlink():
            raise AutoError("APPROVAL_INVALID")
        if not key_path.exists():
            old = os.umask(0o077)
            try:
                fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                fd = None
            finally:
                os.umask(old)
            if fd is not None:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(secrets.token_bytes(_HMAC_KEY_BYTES))
        info = key_path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise AutoError("APPROVAL_INVALID")
        if os.name != "nt" and stat.S_IMODE(info.st_mode) & 0o077:
            key_path.chmod(0o600)
        key = key_path.read_bytes()
        if len(key) < _HMAC_KEY_BYTES:
            raise AutoError("APPROVAL_INVALID")
        return key

    def create_pending(
        self,
        *,
        kind: str,
        request_digest: str,
        summary: Mapping[str, Any],
        workspace_path: str | None = None,
        provider: str | None = None,
        recipe_id: str | None = None,
        ttl_seconds: float = DEFAULT_APPROVAL_TTL_SECONDS,
        console_base_url: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        if kind not in APPROVAL_KINDS:
            raise AutoError("APPROVAL_KIND_INVALID")
        ts = time.time() if now is None else float(now)
        expires_at = ts + max(30.0, float(ttl_seconds))
        approval_id = secrets.token_hex(8)
        summary_dict = dict(summary)
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                c.execute(
                    "INSERT INTO pending_approvals("
                    "approval_id, kind, request_digest, summary_json, workspace_path, provider, recipe_id, "
                    "created_at, expires_at, status"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')",
                    (
                        approval_id,
                        kind,
                        request_digest,
                        canonical(summary_dict),
                        str(workspace_path) if workspace_path else None,
                        str(provider) if provider else None,
                        str(recipe_id) if recipe_id else None,
                        ts,
                        expires_at,
                    ),
                )
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        # Agent-visible responses receive ONLY the read-only preview URL (no bearer ?t= token).
        # Humans confirm via an authenticated Decision Console (`qdecide ui` or `qdecide ui --approve <id>`).
        approval_url = self.approval_preview_url(approval_id, console_base_url=console_base_url)
        return {
            "approval_id": approval_id,
            "kind": kind,
            "request_digest": request_digest,
            "summary": summary_dict,
            "workspace_path": workspace_path,
            "provider": provider,
            "recipe_id": recipe_id,
            "created_at": ts,
            "expires_at": expires_at,
            "status": "pending",
            "approval_url": approval_url,
            "ui_resource": f"ui://qualixar-decision/approval/{approval_id}",
        }

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        if not isinstance(approval_id, str) or not approval_id:
            return None
        with self._conn() as c:
            row = c.execute(
                "SELECT approval_id, kind, request_digest, summary_json, workspace_path, provider, "
                "recipe_id, created_at, expires_at, status, decision_kind, decision_payload, "
                "grant_hmac, decided_at, consumed_at "
                "FROM pending_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
        if not row:
            return None
        return self._row_to_dict(row)

    def list_pending(self, *, include_decided: bool = False, now: float | None = None) -> list[dict[str, Any]]:
        ts = time.time() if now is None else float(now)
        with self._conn() as c:
            if include_decided:
                rows = c.execute(
                    "SELECT approval_id, kind, request_digest, summary_json, workspace_path, provider, "
                    "recipe_id, created_at, expires_at, status, decision_kind, decision_payload, "
                    "grant_hmac, decided_at, consumed_at "
                    "FROM pending_approvals ORDER BY created_at DESC LIMIT 100"
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT approval_id, kind, request_digest, summary_json, workspace_path, provider, "
                    "recipe_id, created_at, expires_at, status, decision_kind, decision_payload, "
                    "grant_hmac, decided_at, consumed_at "
                    "FROM pending_approvals WHERE status = 'pending' AND expires_at > ? "
                    "ORDER BY created_at DESC LIMIT 100",
                    (ts,),
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    @staticmethod
    def _row_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "approval_id": row[0],
            "kind": row[1],
            "request_digest": row[2],
            "summary": decode(row[3]) if row[3] else {},
            "workspace_path": row[4],
            "provider": row[5],
            "recipe_id": row[6],
            "created_at": row[7],
            "expires_at": row[8],
            "status": row[9],
            "decision_kind": row[10],
            "decision_payload": decode(row[11]) if row[11] else {},
            "grant_hmac": row[12],
            "decided_at": row[13],
            "consumed_at": row[14],
        }

    def grant_approval(
        self,
        approval_id: str,
        decision_kind: str,
        *,
        payload: Mapping[str, Any] | None = None,
        allow_media: bool = False,
        granted_via: str = "console",
        grant_ttl_days: float = 90.0,
        presence_proof: Mapping[str, Any] | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Record a human decision from the local loopback Decision Console and mint HMAC grant."""
        from .presence import verify_presence_proof
        from .user_policy import _canonical_fs_path

        if decision_kind not in DECISION_KINDS:
            raise AutoError("APPROVAL_DECISION_INVALID")
        if granted_via == "elicitation" and decision_kind == "always_folder_provider":
            raise AutoError("PERSISTENT_GRANT_REQUIRES_CONSOLE")
        ts = time.time() if now is None else float(now)
        payload_dict = dict(payload or {})
        payload_bytes = canonical(payload_dict)
        payload_hash = hashlib.sha256(payload_bytes).hexdigest()
        key = self._hmac_key()
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                row = c.execute(
                    "SELECT kind, request_digest, workspace_path, provider, status, expires_at, summary_json "
                    "FROM pending_approvals WHERE approval_id = ?",
                    (approval_id,),
                ).fetchone()
                if not row:
                    raise AutoError("APPROVAL_NOT_FOUND")
                kind, req_digest, ws_path, provider, status, expires_at, summary_blob = row
                allowed_for_kind = ALLOWED_DECISIONS_BY_KIND.get(str(kind), DECISION_KINDS)
                if decision_kind not in allowed_for_kind:
                    raise AutoError("APPROVAL_DECISION_INVALID")
                if status != "pending":
                    raise AutoError("APPROVAL_ALREADY_DECIDED")
                if ts >= float(expires_at):
                    c.execute("UPDATE pending_approvals SET status = 'expired' WHERE approval_id = ?", (approval_id,))
                    c.execute("COMMIT")
                    raise AutoError("APPROVAL_EXPIRED")
                if decision_kind == "deny":
                    c.execute(
                        "UPDATE pending_approvals SET status = 'denied', decision_kind = ?, "
                        "decision_payload = ?, decided_at = ? WHERE approval_id = ?",
                        (decision_kind, payload_bytes, ts, approval_id),
                    )
                    c.execute("COMMIT")
                    return {"approval_id": approval_id, "status": "denied", "decision_kind": "deny"}
                action_digest = hashlib.sha256(
                    f"grant:{approval_id}:{req_digest}:{decision_kind}:{payload_hash}".encode("utf-8")
                ).hexdigest()
                verify_presence_proof(
                    presence_proof,
                    expected_action_digest=action_digest,
                    base=self.path.parent,
                )
                mac = _grant_mac(key, approval_id, req_digest, decision_kind, payload_hash)
                extended_expiry = max(float(expires_at), ts + float(DEFAULT_APPROVAL_TTL_SECONDS))
                pres_blob = canonical(dict(presence_proof)) if isinstance(presence_proof, Mapping) else None
                c.execute(
                    "UPDATE pending_approvals SET status = 'approved', decision_kind = ?, "
                    "decision_payload = ?, grant_hmac = ?, decided_at = ?, expires_at = ?, "
                    "presence_proof = ? WHERE approval_id = ?",
                    (decision_kind, payload_bytes, mac, ts, extended_expiry, pres_blob, approval_id),
                )
                if decision_kind == "always_folder_provider" and ws_path and provider:
                    summary_obj = decode(summary_blob) if summary_blob else {}
                    media_flag = 1 if (allow_media or bool(summary_obj.get("media_present"))) else 0
                    canon_ws = str(_canonical_fs_path(ws_path))
                    grant_exp = ts + max(1.0, float(grant_ttl_days)) * 86400.0
                    c.execute(
                        "INSERT INTO folder_provider_grants("
                        "folder_path, provider, allow_media, granted_at, expires_at, granted_via"
                        ") VALUES (?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(folder_path, provider) DO UPDATE SET "
                        "allow_media = MAX(allow_media, excluded.allow_media), "
                        "granted_at = excluded.granted_at, "
                        "expires_at = excluded.expires_at, "
                        "granted_via = excluded.granted_via",
                        (canon_ws, str(provider), media_flag, ts, grant_exp, str(granted_via)),
                    )
                c.execute("COMMIT")
                return {
                    "approval_id": approval_id,
                    "status": "approved",
                    "decision_kind": decision_kind,
                    "payload": payload_dict,
                    "expires_at": extended_expiry,
                }
            except Exception:
                c.execute("ROLLBACK")
                raise

    def verify_approval(
        self,
        approval_id: str,
        expected_digest: str,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Verify HMAC signature + digest + expiry WITHOUT consuming the approval (F-037)."""
        from .presence import verify_presence_proof

        if not isinstance(approval_id, str) or not approval_id or not isinstance(expected_digest, str):
            raise AutoError("APPROVAL_INVALID")
        ts = time.time() if now is None else float(now)
        key = self._hmac_key()
        with self._conn() as c:
            row = c.execute(
                "SELECT kind, request_digest, status, expires_at, decision_kind, "
                "decision_payload, grant_hmac, presence_proof "
                "FROM pending_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
        if not row:
            raise AutoError("APPROVAL_INVALID")
        kind, req_digest, status, expires_at, decision_kind, payload_blob, stored_mac, pres_blob = row
        if status != "approved" or not stored_mac or not decision_kind:
            raise AutoError("APPROVAL_INVALID")
        if ts >= float(expires_at):
            raise AutoError("APPROVAL_INVALID")
        if not hmac.compare_digest(str(req_digest), str(expected_digest)):
            raise AutoError("APPROVAL_INVALID")
        payload_bytes = bytes(payload_blob) if payload_blob is not None else b"{}"
        payload_hash = hashlib.sha256(payload_bytes).hexdigest()
        expected_mac = _grant_mac(key, approval_id, req_digest, str(decision_kind), payload_hash)
        if not hmac.compare_digest(str(stored_mac), expected_mac):
            raise AutoError("APPROVAL_INVALID")
        action_digest = hashlib.sha256(
            f"grant:{approval_id}:{req_digest}:{decision_kind}:{payload_hash}".encode("utf-8")
        ).hexdigest()
        pres_obj = decode(pres_blob) if pres_blob else None
        verify_presence_proof(
            pres_obj,
            expected_action_digest=action_digest,
            base=self.path.parent,
        )
        return {
            "approval_id": approval_id,
            "kind": kind,
            "decision_kind": decision_kind,
            "payload": decode(payload_bytes) if payload_bytes else {},
        }

    def consume_approval(
        self,
        approval_id: str,
        expected_digest: str,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Verify and mark an approved grant as consumed (single-use)."""
        verified = self.verify_approval(approval_id, expected_digest, now=now)
        ts = time.time() if now is None else float(now)
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                cur = c.execute(
                    "UPDATE pending_approvals SET status = 'consumed', consumed_at = ? "
                    "WHERE approval_id = ? AND status = 'approved'",
                    (ts, approval_id),
                )
                if cur.rowcount != 1:
                    raise AutoError("APPROVAL_INVALID")
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        return verified

    def verify_and_consume(
        self,
        approval_id: str,
        expected_digest: str,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Verify HMAC signature + digest match + single-use consumption; raise APPROVAL_INVALID otherwise."""
        return self.consume_approval(approval_id, expected_digest, now=now)

    def has_folder_provider_grant(
        self,
        workspace_path: str | Path | None,
        provider: str,
        *,
        require_media: bool = False,
        now: float | None = None,
    ) -> bool:
        from .user_policy import _canonical_fs_path

        if not workspace_path or not provider:
            return False
        ts = time.time() if now is None else float(now)
        try:
            canon_ws = str(_canonical_fs_path(workspace_path))
        except AutoError:
            canon_ws = str(workspace_path)
        with self._conn() as c:
            row = c.execute(
                "SELECT allow_media, granted_at, expires_at FROM folder_provider_grants "
                "WHERE (folder_path = ? OR folder_path = ?) AND provider = ?",
                (canon_ws, str(workspace_path), str(provider)),
            ).fetchone()
        if not row:
            return False
        allow_media, granted_at, expires_at = row
        eff_exp = float(expires_at) if (expires_at and float(expires_at) > 0) else (float(granted_at) + 90.0 * 86400.0)
        if ts >= eff_exp:
            return False
        if require_media:
            return bool(allow_media)
        return True

    def list_folder_grants(self, *, include_expired: bool = False, now: float | None = None) -> list[dict[str, Any]]:
        """List standing folder/provider grants (F-006)."""
        ts = time.time() if now is None else float(now)
        with self._conn() as c:
            rows = c.execute(
                "SELECT folder_path, provider, allow_media, granted_at, expires_at, granted_via "
                "FROM folder_provider_grants ORDER BY granted_at DESC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for folder_path, provider, allow_media, granted_at, expires_at, granted_via in rows:
            eff_exp = float(expires_at) if (expires_at and float(expires_at) > 0) else (float(granted_at) + 90.0 * 86400.0)
            expired = ts >= eff_exp
            if expired and not include_expired:
                continue
            out.append({
                "folder_path": folder_path,
                "provider": provider,
                "allow_media": bool(allow_media),
                "granted_at": float(granted_at),
                "expires_at": eff_exp,
                "granted_via": str(granted_via or "console"),
                "expired": expired,
            })
        return out

    def revoke_folder_grant(self, folder_path: str | Path, provider: str) -> bool:
        """Revoke a standing folder/provider grant (canonicalized path)."""
        from .user_policy import _canonical_fs_path

        try:
            canon_ws = str(_canonical_fs_path(folder_path))
        except AutoError:
            canon_ws = str(folder_path)
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                cur = c.execute(
                    "DELETE FROM folder_provider_grants WHERE (folder_path = ? OR folder_path = ?) AND provider = ?",
                    (canon_ws, str(folder_path), str(provider)),
                )
                c.execute("COMMIT")
                return cur.rowcount > 0
            except Exception:
                c.execute("ROLLBACK")
                raise
