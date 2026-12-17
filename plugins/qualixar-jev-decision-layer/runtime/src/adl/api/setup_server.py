"""Private one-session loopback wizard for first-run workspace setup.

The server does not expose consent creation through MCP. It keeps session and
CSRF values in process memory, accepts bounded form bodies, and never logs or
reflects a credential. The page opens only from a one-time launch link that is
handed to the browser opener, so another local program that finds the port
gets no session. A same-user process that can read the browser's history or
memory is still outside this boundary.
"""

from __future__ import annotations

import argparse
import atexit
import dataclasses
import hashlib
import html
import hmac
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs

from . import SetupSession
from .decision_console import DecisionConsole
from .host_inventory import inventory_hosts
from .local_attestor import attest_local_config
from .setup_controller import SetupChoice, SetupController, SetupError
from jev_auto.host_policy import notice as claude_policy_notice
from jev_auto.settings import descendant_root_allowed


_MAX_BODY = 16_384
_FORM_KEYS = frozenset({"csrf", "provider", "mode", "classification", "days", "daily_calls", "daily_bytes", "generic", "auto_prepare", "local_laya", "confirm", "confirm_external_scope", "confirm_descendants", "cover_descendants", "credential", "review_nonce"})
_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "Pragma": "no-cache",
    "Referrer-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "default-src 'none'; form-action 'self'; style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'",
}

_SETUP_ERROR_HELP = {
    "SECRET_SERVICE_DEPENDENCY_MISSING": (
        "Linux hosted setup requires libsecret's secret-tool and an active user D-Bus Secret Service session. "
        "Install the system tool or start the desktop keyring, then reopen setup."
    ),
    "SECRET_SERVICE_UNAVAILABLE": (
        "The current user's Secret Service session is unavailable. Start or reconnect the desktop keyring, then retry setup."
    ),
    "SECRET_SERVICE_LOCKED": (
        "The current user's Secret Service is locked or did not answer in time. Unlock the desktop keyring and retry setup."
    ),
    "CREDENTIAL_STORE_UNAVAILABLE": "The operating system credential manager is unavailable. Check the signed-in user session, then retry setup.",
    "CREDENTIAL_STORE_UNSUPPORTED": "Hosted credential storage is not supported on this operating system.",
    "SETUP_LINK_REQUIRED": (
        "Setup opens only from the private link it opened in your browser, and that link works once. "
        "Return to that browser window, or open setup again for a new link."
    ),
}

# The only lines a non-terminal caller (the MCP server) ever reads. Neither
# carries the launch link: that goes to the browser opener alone.
SETUP_OPENED_LINE = "Qualixar setup opened in your browser. Enter keys only in the local browser, never in chat."
SETUP_NO_BROWSER_LINE = ("Qualixar setup could not open a browser. "
                         "Run open-setup in a terminal to get a private link.")


def _safe(value: object) -> str:
    return html.escape(str(value), quote=True)


_HARNESS_SCOPE = (
    "One approval covers every harness: this grant applies wherever the Jev plugin is installed "
    "(Claude Code, Codex, VS Code, Antigravity and Hermes)."
)


def _expiry(value: object) -> str:
    """Render a policy expiry; zero, negative, or beyond the validator's 10**12 bound is unknown."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value != value:
        return "unknown"
    if not 0 < value <= 10**12:
        return "unknown"
    try:
        return time.strftime("%Y-%m-%d", time.localtime(value))
    except (OverflowError, OSError, ValueError):
        return "unknown"


def _is_plain_folder(root: Path) -> bool:
    """True only when Git positively reports that `root` is not inside a repository.

    A work tree, a bare repository, an unreadable or dubious-ownership repository,
    a missing folder, or Git being unavailable are all "not known to be plain".
    """
    try:
        if not root.is_dir():
            return False
        # Git reports an unreadable `.git` as "not a git repository", so a
        # `.git` entry here or in any parent is never treated as plain.
        if any(os.path.lexists(folder / ".git") for folder in (root, *root.parents)):
            return False
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "--git-dir"],
                                capture_output=True, timeout=3, check=False,
                                env={**os.environ, "LC_ALL": "C", "LANG": "C"})
    except (OSError, subprocess.SubprocessError):
        return False
    if result.returncode == 0:
        return False
    return b"not a git repository" in (result.stderr or b"")


def _suggest_coverage(root: Path, current: dict, exists: bool) -> bool:
    """Pre-tick child coverage only for a folder known to be a plain parent folder.

    An existing grant keeps its own choice. This only sets the initial checkbox:
    saving still needs the review screen and its separate descendant confirmation.
    """
    if exists:
        return isinstance(current, dict) and current.get("covers_descendants") is True
    try:
        if not descendant_root_allowed(root):
            return False
    except Exception:
        return False
    return _is_plain_folder(root)


def _laya_unavailable_hint() -> str:
    """Say why Laya cannot be chosen yet, and how to fix it on this computer."""
    import platform

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return ("<p class='hint'>Laya runs on this computer only with an Apple-Silicon Mac, so the Laya modes are "
                "unavailable here. Jev modes work normally.</p>")
    jev = Path(__file__).resolve().parents[4] / "scripts" / "jev"
    home = str(Path.home())
    shown = "~" + str(jev)[len(home):] if str(jev).startswith(home + os.sep) else str(jev)
    return ("<p class='hint'><strong>Laya is not installed yet.</strong> Laya is free and runs on this Mac. "
            f"To install it, run <code>{_safe(shown)} laya-install</code> in Terminal, or ask Claude to run it, "
            "then reopen this page. It needs macOS 14 or later, Python 3.11 or later, and git.</p>")


def _with_code(text: object) -> str:
    """Escape text, showing `backticked` spans as code. Unbalanced backticks stay literal."""
    parts = str(text).split("`")
    if len(parts) % 2 == 0:
        return _safe(text)
    return "".join(f"<code>{_safe(part)}</code>" if index % 2 else _safe(part) for index, part in enumerate(parts))


def _page(title: str, content: str) -> bytes:
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{_safe(title)} · Qualixar</title>"
        "<style>body{background:#0e1220;color:#eef2ff;font:16px/1.5 system-ui;margin:0;padding:2rem}"
        "main{max-width:740px;margin:auto;background:#1a2234;border:1px solid #354260;border-radius:18px;padding:2rem}"
        "h1{margin-top:0}label{display:block;margin:1rem 0}.hint{color:#b9c8e2}input,select,button{font:inherit;padding:.6rem;border-radius:8px}"
        "input,select{max-width:100%}select[name=mode]{width:100%}select[name=mode] option{padding:.3rem}button{background:#75e3b0;color:#10231b;border:0;font-weight:700;cursor:pointer}"
        "button:focus,input:focus,select:focus{outline:3px solid #f6d365}code{overflow-wrap:anywhere}</style></head>"
        f"<body><main><h1>{_safe(title)}</h1>{content}</main></body></html>"
    ).encode("utf-8")


class SetupServer(ThreadingHTTPServer):
    # One thread per connection, so an idle or slow connection (a browser's
    # speculative preconnect, or any local program) cannot hold up the page.
    # Connections beyond the bound are closed at once.
    daemon_threads = True
    max_connections = 16

    def __init__(self, address: tuple[str, int], controller: SetupController,
                 *, host_inventory: Callable[[], list[dict[str, object]]] = inventory_hosts,
                 claude_policy: Callable[[], dict[str, object] | None] = claude_policy_notice,
                 state_base: Path | None = None,
                 catalog_path: Path | None = None,
                 approval_credential_store: object = ...,
                 session_ttl_seconds: float | None = None):
        if address[0] != "127.0.0.1":
            raise ValueError("SETUP_LOOPBACK_ONLY")
        self._connection_slots = threading.BoundedSemaphore(self.max_connections)
        self.state_lock = threading.Lock()
        super().__init__(address, _SetupHandler)
        self.controller = controller
        ctrl_store = getattr(controller, "credential_store", None)
        if approval_credential_store is ...:
            # Keep broker and console HMAC keys strictly unified and free of blocking
            # OS Keychain prompts during HTTP GETs: use explicit injected mock stores in
            # tests, and deterministic 0600 per-DB keys everywhere else.
            if (
                ctrl_store is not None
                and type(ctrl_store).__name__ not in ("MacCredentialStore", "MacKeychain")
                and os.environ.get("DECISION_LAYER_DISABLE_KEYCHAIN") != "1"
            ):
                eff_approval_store = ctrl_store
            else:
                eff_approval_store = None
        else:
            eff_approval_store = approval_credential_store
        self.console = DecisionConsole(
            state_base=state_base,
            credential_store=ctrl_store,
            approval_credential_store=eff_approval_store,
            catalog_path=catalog_path,
        )
        self.host_inventory = host_inventory
        self.claude_policy = claude_policy
        ttl = 600 if session_ttl_seconds is None else max(5, min(3600, int(session_ttl_seconds)))
        self.setup_session = SetupSession.create(port=self.server_port, lifetime_seconds=ttl)
        # 256-bit, single use, exchanged for the ADMIN session cookie on the first GET.
        self._launch_token = secrets.token_urlsafe(32)
        self._launch_used = False
        self._launch_lock = threading.Lock()
        # Separate single-approval sessions minted ONLY by per-approval launch tokens.
        # These sessions can NEVER access admin routes or other approval IDs, and expire
        # immediately after recording one decision.
        self._approval_sessions: dict[str, dict[str, object]] = {}
        self.applied = False
        self.request_count = 0
        self.review: tuple[str, str, float] | None = None
        self._watch_stop = threading.Event()
        self._runtime_file = self._register_console_runtime(state_base)

    def _register_console_runtime(self, state_base: Path | None) -> Path | None:
        if state_base is None:
            return None
        try:
            root = Path(state_base).expanduser().absolute()
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            rt = root / "console_runtime.json"
            payload = json.dumps({
                "base_url": f"http://127.0.0.1:{self.server_port}",
                "pid": os.getpid(),
                "port": int(self.server_port),
                "started_at": time.time(),
            }).encode("utf-8")
            old = os.umask(0o077)
            try:
                tmp = root / f".console_runtime.{os.getpid()}.{self.server_port}.tmp"
                tmp.write_bytes(payload)
                if os.name != "nt":
                    tmp.chmod(0o600)
                os.replace(tmp, rt)
            finally:
                os.umask(old)
            return rt
        except Exception:
            return None

    def server_close(self) -> None:
        rt = getattr(self, "_runtime_file", None)
        if isinstance(rt, Path) and rt.is_file():
            try:
                data = json.loads(rt.read_text(encoding="utf-8"))
                if int(data.get("pid") or 0) == os.getpid() and int(data.get("port") or 0) == int(self.server_port):
                    rt.unlink(missing_ok=True)
            except Exception:
                pass
        super().server_close()

    @property
    def launch_path(self) -> str:
        return f"/setup?t={self._launch_token}"

    @property
    def launch_url(self) -> str:
        """The private link for the browser opener. Never print it to a pipe or return it over MCP."""
        return f"http://127.0.0.1:{self.server_port}{self.launch_path}"

    def console_launch_url(self, route: str = "/v2/policy") -> str:
        """One-time launch link opening directly into a Decision Console v2 route."""
        clean = route if route.startswith("/v2") else "/v2/policy"
        return f"http://127.0.0.1:{self.server_port}{clean}?t={self._launch_token}"

    def create_approval_session(self, approval_id: str, allowed_decisions: frozenset[str]) -> tuple[str, str]:
        """Mint a strictly scoped approval-only session bound to ONE approval_id and ONE decision."""
        sid = secrets.token_urlsafe(32)
        csrf = secrets.token_urlsafe(24)
        with self._launch_lock:
            self._approval_sessions[sid] = {
                "approval_id": approval_id,
                "csrf": csrf,
                "allowed_decisions": frozenset(allowed_decisions),
                "expires_at": time.monotonic() + 300.0,
                "consumed": False,
            }
        return sid, csrf

    def get_approval_session(self, session_id: str) -> dict[str, object] | None:
        if not isinstance(session_id, str) or not session_id or not session_id.isascii():
            return None
        with self._launch_lock:
            rec = self._approval_sessions.get(session_id)
            if rec is None:
                return None
            if rec.get("consumed") or time.monotonic() >= float(rec.get("expires_at", 0.0)):
                self._approval_sessions.pop(session_id, None)
                return None
            return dict(rec)

    def consume_approval_session(self, session_id: str) -> None:
        with self._launch_lock:
            rec = self._approval_sessions.pop(session_id, None)
            if rec is not None:
                rec["consumed"] = True

    def redeem_launch_token(self, supplied: str) -> bool:
        """True exactly once, for the exact token; every replay is refused."""
        if not isinstance(supplied, str) or not supplied.isascii():
            return False
        with self._launch_lock:
            if self._launch_used or not hmac.compare_digest(supplied.encode("ascii"), self._launch_token.encode("ascii")):
                return False
            self._launch_used = True
            return True

    def process_request(self, request, client_address) -> None:
        if not self._connection_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._connection_slots.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            self.last_activity = time.monotonic()
            super().process_request_thread(request, client_address)
        finally:
            self._connection_slots.release()

    def serve_forever(self, poll_interval: float = 0.2) -> None:
        if not hasattr(self, "last_activity"):
            self.last_activity = time.monotonic()
        if not hasattr(self, "started_at"):
            self.started_at = time.monotonic()
        idle_ttl = float(getattr(self, "idle_ttl_seconds", 0.0) or 0.0)
        max_life = float(getattr(self, "max_lifetime_seconds", 8.0 * 3600.0))

        def expire_session() -> None:
            while not self._watch_stop.wait(0.05):
                now_mono = time.monotonic()
                if idle_ttl > 0.0:
                    expired = (now_mono - self.last_activity >= idle_ttl) or (now_mono - self.started_at >= max_life)
                else:
                    expired = now_mono >= self.setup_session.expires_at
                if expired:
                    # A save already in progress finishes first; a new one is
                    # refused, because the session no longer matches.
                    with self.state_lock:
                        self.shutdown()
                    return

        watcher = threading.Thread(target=expire_session, daemon=True, name="adl-setup-expiry")
        watcher.start()
        try:
            super().serve_forever(poll_interval=poll_interval)
        finally:
            self._watch_stop.set()
            watcher.join(timeout=1)


def _choice_digest(choice: SetupChoice) -> str:
    encoded = json.dumps(dataclasses.asdict(choice), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _requires_external_scope_confirmation(choice: SetupChoice) -> bool:
    """Keep the hosted-data acknowledgement independent of client payload shape."""
    return choice.provider != "laya-mlx" and choice.data_classification == "restricted"


class _SetupHandler(BaseHTTPRequestHandler):
    server: SetupServer
    # A connection that sends nothing, or stalls mid-request, is closed.
    timeout = 5

    def log_message(self, _format: str, *_args: object) -> None:
        # Never log request paths, form data, cookies, or credentials.
        return

    def _send(
        self,
        status: int,
        body: bytes,
        *,
        cookie: bool = False,
        approval_cookie: str | None = None,
        clear_approval_cookie: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for name, value in _SECURITY_HEADERS.items():
            self.send_header(name, value)
        if cookie:
            self.send_header("Set-Cookie", f"adl_setup={self.server.setup_session.session}; HttpOnly; SameSite=Strict; Path=/; Max-Age=600")
        if approval_cookie is not None:
            self.send_header("Set-Cookie", f"adl_approval={approval_cookie}; HttpOnly; SameSite=Strict; Path=/v2/approvals; Max-Age=300")
        elif clear_approval_cookie:
            self.send_header("Set-Cookie", "adl_approval=; HttpOnly; SameSite=Strict; Path=/v2/approvals; Max-Age=0")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, code: str) -> None:
        help_text = _SETUP_ERROR_HELP.get(code)
        guidance = f"<p>{_safe(help_text)}</p>" if help_text else ""
        self._send(status, _page("Setup needs attention", f"<p role='alert'>{_safe(code)}</p>{guidance}"))

    def _host_ok(self) -> bool:
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def _cookie_values(self, name: str) -> list[str]:
        prefix = f"{name}="
        return [
            part.strip()[len(prefix):]
            for header in self.headers.get_all("Cookie", [])
            for part in header.split(";")
            if part.strip().startswith(prefix)
        ]

    def _session_cookie_ok(self) -> bool:
        values = self._cookie_values("adl_setup")
        return (len(values) == 1 and values[0].isascii()
                and self.server.setup_session.matches(session=values[0], csrf=self.server.setup_session.csrf))

    def _approval_session_from_cookie(self) -> tuple[str, dict[str, object]] | None:
        values = self._cookie_values("adl_approval")
        if len(values) != 1 or not values[0].isascii():
            return None
        rec = self.server.get_approval_session(values[0])
        if rec is None:
            return None
        return values[0], rec

    def _redeem_admin_launch_link(self) -> bool:
        """Accept `/setup?t=<admin_token>` or `/v2/*?t=<admin_token>`, once. Admin role ONLY."""
        _route, separator, query = self.path.partition("?")
        if not separator:
            return False
        try:
            fields = parse_qs(query, keep_blank_values=True, strict_parsing=True, max_num_fields=1)
        except ValueError:
            return False
        tokens = fields.get("t", [])
        if set(fields) != {"t"} or len(tokens) != 1:
            return False
        return self.server.redeem_launch_token(tokens[0])

    def _redeem_approval_launch_link(self, approval_id: str) -> tuple[str, str] | None:
        """Redeem a single-use per-approval `?t=` token and mint an APPROVAL-SCOPED session ONLY."""
        _route, separator, query = self.path.partition("?")
        if not separator or not approval_id:
            return None
        try:
            fields = parse_qs(query, keep_blank_values=True, strict_parsing=True, max_num_fields=1)
        except ValueError:
            return None
        tokens = fields.get("t", [])
        if set(fields) != {"t"} or len(tokens) != 1:
            return None
        tok = tokens[0]
        if not hasattr(self.server.console, "verify_approval_launch_token"):
            return None
        if not self.server.console.verify_approval_launch_token(approval_id, tok):
            return None
        allowed = self.server.console.allowed_decisions_for_approval(approval_id)
        return self.server.create_approval_session(approval_id, allowed)

    def _redeem_launch_link(self) -> bool:
        return self._redeem_admin_launch_link()

    def _limited(self) -> bool:
        now_mono = time.monotonic()
        self.server.last_activity = now_mono
        self.server.request_count += 1
        timestamps = getattr(self.server, "_post_timestamps", None)
        if timestamps is None:
            timestamps = []
            self.server._post_timestamps = timestamps
        # F-038: 60 POSTs per rolling 60-second window (instead of 100 lifetime cap)
        cutoff = now_mono - 60.0
        timestamps[:] = [t for t in timestamps if t > cutoff]
        if len(timestamps) >= 60:
            self._error(429, "SETUP_REQUEST_LIMIT")
            return False
        timestamps.append(now_mono)
        return True

    def _is_v2_route(self, path: str) -> bool:
        route = path.split("?", 1)[0]
        return route == "/v2" or route.startswith("/v2/")

    def _parse_v2_post_body(self) -> dict[str, list[str]] | None:
        fetch_sites = self.headers.get_all("Sec-Fetch-Site", [])
        if (not self._host_ok() or self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}"
                or len(fetch_sites) > 1 or (fetch_sites and fetch_sites[0] != "same-origin")):
            self._error(403, "CROSS_ORIGIN_REJECTED")
            return None
        if self.headers.get("Transfer-Encoding") or self.headers.get("Content-Type") != "application/x-www-form-urlencoded":
            self._error(415, "SETUP_FORM_REQUIRED")
            return None
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._error(411, "SETUP_LENGTH_REQUIRED")
            return None
        if length < 1 or length > 65_536:
            self._error(413, "SETUP_BODY_TOO_LARGE")
            return None
        self.connection.settimeout(3)
        try:
            raw = self.rfile.read(length)
            return self.server.console.parse_form(raw)
        except Exception:
            self._error(400, "SETUP_FORM_INVALID")
            return None

    def _v2_form(self) -> tuple[dict[str, list[str]], str, str | None] | None:
        """Authenticate a v2 POST and enforce strict admin vs single-approval role boundaries."""
        parsed = self._parse_v2_post_body()
        if parsed is None:
            return None
        clean_route = self.path.split("?", 1)[0].rstrip("/")
        csrf = (parsed.get("csrf") or [""])[0]
        # 1. Full admin session
        if self._session_cookie_ok():
            if not csrf.isascii() or not self.server.setup_session.matches(
                session=self.server.setup_session.session, csrf=csrf
            ):
                self._error(403, "SESSION_INVALID")
                return None
            return parsed, "admin", None
        # 2. Scoped single-approval session (strictly /v2/approvals/<aid>, matching ID + allowed decision)
        ap_sess = self._approval_session_from_cookie()
        if ap_sess is not None:
            sid, rec = ap_sess
            if not (clean_route == "/v2/approvals" or clean_route.startswith("/v2/approvals/")):
                self._error(403, "APPROVAL_SESSION_SCOPE_DENIED")
                return None
            form_aid = (parsed.get("approval_id") or [""])[0].strip()
            path_aid = clean_route[len("/v2/approvals/"):].strip() if clean_route.startswith("/v2/approvals/") else ""
            target_aid = form_aid or path_aid
            if not target_aid or target_aid != rec["approval_id"] or (path_aid and path_aid != rec["approval_id"]):
                self._error(403, "APPROVAL_SESSION_ID_MISMATCH")
                return None
            expected_csrf = str(rec["csrf"])
            if not csrf.isascii() or not hmac.compare_digest(csrf.encode("ascii"), expected_csrf.encode("ascii")):
                self._error(403, "SESSION_INVALID")
                return None
            decision_kind = (parsed.get("decision_kind") or [""])[0].strip()
            allowed_decisions = rec.get("allowed_decisions") or frozenset()
            if decision_kind not in allowed_decisions:
                self._error(403, "APPROVAL_DECISION_SCOPE_DENIED")
                return None
            return parsed, "approval", sid
        # 3. Unauthenticated POST refused
        if clean_route == "/v2/approvals" or clean_route.startswith("/v2/approvals/"):
            self._error(403, "HUMAN_SESSION_REQUIRED")
        else:
            self._error(403, "SESSION_INVALID")
        return None

    def do_GET(self) -> None:
        if not self._host_ok():
            self._error(403, "CROSS_ORIGIN_REJECTED")
            return
        if self._is_v2_route(self.path):
            if not self.server.setup_session.matches(
                session=self.server.setup_session.session, csrf=self.server.setup_session.csrf
            ):
                self._error(410, "SETUP_SESSION_EXPIRED")
                return
            clean_route, has_q, _query = self.path.partition("?")
            clean_route = clean_route.rstrip("/") or "/v2"
            # Case A: Authenticated ADMIN session -> full console access
            if self._session_cookie_ok():
                status, body = self.server.console.handle_get(self.path, self.server.setup_session.csrf)
                self._send(status, body)
                return
            # Case B: Redeeming the server's ADMIN launch token (`qdecide ui`)
            if has_q and self._redeem_admin_launch_link():
                status, body = self.server.console.handle_get(self.path, self.server.setup_session.csrf)
                self._send(status, body, cookie=True)
                return
            # Case C: Single-approval route `/v2/approvals/<aid>`
            if clean_route.startswith("/v2/approvals/"):
                aid = clean_route[len("/v2/approvals/"):].strip()
                if aid and "/" not in aid:
                    # C1: Redeeming a human-issued single-use approval launch token (`qdecide ui --approve <aid>`)
                    if has_q:
                        minted = self._redeem_approval_launch_link(aid)
                        if minted is None:
                            self._error(403, "SETUP_LINK_REQUIRED")
                            return
                        sid, ap_csrf = minted
                        status, body = self.server.console.handle_get(
                            self.path, ap_csrf, single_scope_id=aid
                        )
                        self._send(status, body, approval_cookie=sid)
                        return
                    # C2: Existing scoped approval cookie for THIS exact approval_id
                    ap_sess = self._approval_session_from_cookie()
                    if ap_sess is not None:
                        _sid, rec = ap_sess
                        if rec["approval_id"] != aid:
                            self._error(403, "APPROVAL_SESSION_ID_MISMATCH")
                            return
                        status, body = self.server.console.handle_get(
                            self.path, str(rec["csrf"]), single_scope_id=aid
                        )
                        self._send(status, body)
                        return
                    # C3: Bare read-only preview link (safe for agent tool JSON: zero cookie, zero forms!)
                    status, body = self.server.console.handle_get(
                        self.path, "", readonly=True, single_scope_id=aid
                    )
                    self._send(status, body)
                    return
            # Case D: Scoped approval cookie attempting to access any non-matching or admin route
            if self._approval_session_from_cookie() is not None:
                self._error(403, "APPROVAL_SESSION_SCOPE_DENIED")
                return
            self._error(403, "SETUP_LINK_REQUIRED")
            return
        if self.path == "/status":
            if not self._session_cookie_ok():
                if self._approval_session_from_cookie() is not None:
                    self._error(403, "APPROVAL_SESSION_SCOPE_DENIED")
                else:
                    self._error(403, "SESSION_INVALID")
                return
            try:
                policy = self.server.controller.load_existing()
            except Exception:
                self._send(200, _page("Jev workspace status", "<p>Not enrolled. Return to <a href='/setup'>setup</a>.</p>"))
                return
            provider = {"typesafe": "TypeSafe", "openrouter": "OpenRouter", "laya-mlx": "Laya local"}.get(
                policy.get("provider"), "Unknown")
            content = (
                f"<p>Provider: <strong>{_safe(provider)}</strong>.</p>"
                f"<p>Decision mode: <strong>{_safe(policy.get('decision_mode') or 'legacy reviewed scope')}</strong>.</p>"
                f"<p>Reviewed text scope: <strong>{_safe(policy.get('data_classification', 'unknown'))}</strong>.</p>"
                f"<p>Limit: {_safe(policy.get('max_calls_per_day', 'unknown'))} attempts/day; "
                f"{_safe(policy.get('max_bytes_per_day', 'unknown'))} request bytes/day.</p>"
                f"<p>Automatic prompt guidance: {'Enabled' if policy.get('auto_prepare_jev') is True else 'Disabled'}. "
                f"Optional local Laya: {'Enabled' if policy.get('local_laya_enabled') is True else 'Disabled'}.</p>"
                f"<p>Generic typed queries: <strong>{'Enabled' if policy.get('generic_query_enabled') is True else 'Disabled'}</strong>.</p>"
                f"<p>Covers child folders and projects: <strong>{'Yes' if policy.get('covers_descendants') is True else 'No'}</strong>.</p>"
                f"<p>Expires: <strong>{_safe(_expiry(policy.get('expires_at')))}</strong>.</p>"
                f"<p>{_HARNESS_SCOPE}</p>"
                "<p>No provider key or prompt text is shown here. <a href='/setup'>Review settings</a>.</p>"
            )
            self._send(200, _page("Jev workspace status", content))
            return
        if self.path != "/setup" and not self.path.startswith("/setup?"):
            self._error(404, "ROUTE_NOT_FOUND")
            return
        if not self.server.setup_session.matches(session=self.server.setup_session.session, csrf=self.server.setup_session.csrf):
            self._error(410, "SETUP_SESSION_EXPIRED")
            return
        # The browser that holds the cookie may reload; anyone else needs the
        # unused launch link. A stale cookie from an earlier wizard falls
        # through to the link check.
        if not self._session_cookie_ok() and not self._redeem_launch_link():
            self._error(403, "SETUP_LINK_REQUIRED")
            return
        workspace_name = _safe(self.server.controller.workspace.name or self.server.controller.workspace)
        csrf = _safe(self.server.setup_session.csrf)
        local_check = getattr(self.server.controller, "local_ready", None)
        local_available = bool(local_check()) if callable(local_check) else getattr(self.server.controller, "local_attestor", None) is not None
        local_disabled = "" if local_available else " disabled"
        try:
            current = self.server.controller.load_existing() if self.server.controller.policy_exists() else {}
        except Exception:
            current = {}
        selected_mode = current.get("decision_mode")
        if selected_mode not in ("jev-public", "jev-internal", "jev-maximum", "hybrid", "laya-only"):
            selected_mode = ("laya-only" if current.get("provider") == "laya-mlx" else
                             "hybrid" if current.get("local_laya_enabled") is True else
                             "jev-maximum" if current.get("data_classification") == "restricted" else
                             "jev-internal" if current.get("data_classification") == "internal-minimized" else
                             "jev-public")
        selected_provider = current.get("provider") if current.get("provider") in ("typesafe", "openrouter") else "typesafe"
        generic_on = current.get("generic_query_enabled", True) is True
        auto_on = current.get("auto_prepare_jev", False) is True
        cover_on = _suggest_coverage(self.server.controller.workspace, current,
                                     self.server.controller.policy_exists())
        def selected(value: str, actual: str) -> str:
            return " selected" if value == actual else ""
        mode_options = (
            f"<option value='jev-public'{selected('jev-public', selected_mode)}>Jev public — public text only</option>"
            f"<option value='jev-internal'{selected('jev-internal', selected_mode)}>Jev reviewed internal — minimized internal text</option>"
            f"<option value='jev-maximum'{selected('jev-maximum', selected_mode)}>Jev maximum — reviewed workspace text to hosted Jev</option>"
            f"<option value='hybrid'{local_disabled}{selected('hybrid', selected_mode)}>Jev + Laya — private decisions local when selected</option>"
            f"<option value='laya-only'{local_disabled}{selected('laya-only', selected_mode)}>Laya only — local decisions, no Jev calls</option>"
        )
        provider_options = (
            f"<option value='typesafe'{selected('typesafe', selected_provider)}>TypeSafe</option>"
            f"<option value='openrouter'{selected('openrouter', selected_provider)}>OpenRouter</option>"
        )
        generic_options = (
            f"<option value='on'{' selected' if generic_on else ''}>On (recommended)</option>"
            f"<option value='off'{' selected' if not generic_on else ''}>Off</option>"
        )
        auto_options = (
            f"<option value='off'{' selected' if not auto_on else ''}>Off (default)</option>"
            f"<option value='on'{' selected' if auto_on else ''}>On for eligible Jev prompts</option>"
        )
        try:
            hosts = self.server.host_inventory()
        except Exception:
            hosts = []
        host_rows = "".join(
            f"<li><strong>{_safe(host.get('label', 'Unknown host'))}</strong>: "
            f"{'Detected' if host.get('detected') is True else 'Not detected'}. "
            "Uses this grant once the Jev plugin is installed there (native session not yet verified).</li>"
            for host in hosts if isinstance(host, dict)
        )
        content = (
            "<p class='hint'>Step 1 of 2 · Choose how Jev will answer decisions in this workspace. "
            "<a href='/v2/policy'>Open Decision Layer v2 Console</a></p>"
            + ("<p><a href='/status'>View current workspace settings</a></p>" if self.server.controller.policy_exists() else "") +
            f"<p><strong>{_HARNESS_SCOPE}</strong> You do not approve again per harness.</p>"
            + self._claude_policy_notice() +
            "<p>This does not change any agent's own hook trust or permissions, and it does not grant access to your whole computer. "
            "Your provider key is entered only after you review this setup.</p>"
            f"<p><strong>Workspace:</strong> <code>{workspace_name}</code> "
            "<span class='hint'>Full folder path appears before you confirm.</span></p>"
            "<form method='post' action='/preview' autocomplete='off'>"
            f"<input type='hidden' name='csrf' value=\"{csrf}\">"
            f"<label>Decision mode <select name='mode' size='5' required>{mode_options}</select></label>"
            f"<label>Hosted Jev provider (unused for Laya-only) <select name='provider'>{provider_options}</select></label>"
            + ("" if local_available else _laya_unavailable_hint())
            +
            "<p class='hint'>Hosted setup uses the device's credential manager: macOS Keychain, Linux Secret Service "
            "(libsecret's secret-tool plus an active user D-Bus session), or Windows Credential Manager. "
            "Optional Laya needs a verified Apple-Silicon installation.</p>"
            f"<label>Advisory Jev tools <select name='generic'>{generic_options}</select></label>"
            f"<label>Automatic Jev prompt guidance <select name='auto_prepare'>{auto_options}</select>. Turning this on sends minimized prompt terms and candidate titles to your selected provider and uses your daily call budget; it never executes a tool. Laya-only makes no Jev call.</label>"
            f"<label><input name='cover_descendants' type='checkbox' value='yes'{' checked' if cover_on else ''}> "
            "Cover every folder and project under this one, in every harness. "
            "Pre-selected for a parent folder such as Documents; a single project leaves it off. "
            "A child folder with its own consent keeps it.</label>"
            "<p class='hint'>The next screen shows your exact choices before saving.</p>"
            "<details><summary>Advanced limits</summary>"
            "<label>Permission days <input name='days' type='number' min='1' max='365' value='365' required> "
            "<span class='hint'>One year, the maximum. Jev tells the agent when a grant has expired.</span></label>"
            "<label>Maximum attempts per day <input name='daily_calls' type='number' min='1' max='100000' value='100' required></label>"
            "<label>Maximum bytes per day <input name='daily_bytes' type='number' min='1000' value='2000000' required></label>"
            "</details>"
            "<p class='hint'>The selected Jev mode sends reviewed text to your chosen hosted provider. Credentials and obvious secrets are screened only on a best-effort basis, not by comprehensive DLP; do not submit credentials. Jev-only never silently switches to Laya."
            " Each agent's own permissions and hook trust are separate and unchanged.</p><button type='submit'>Review before saving</button></form>"
            "<details><summary>Other agent integrations</summary><section aria-label='Agent frameworks'>"
            "<h2>Agent frameworks on this computer</h2>"
            f"<ul>{host_rows}</ul><p class='hint'>Detection is not native adapter proof. No Auto mode is enabled by this page.</p></section></details>"
        )
        self._send(200, _page("Qualixar decision setup", content), cookie=True)

    def _claude_policy_notice(self) -> str:
        """Explain a Claude Code organization policy, or add nothing."""
        try:
            policy = self.server.claude_policy()
        except Exception:
            policy = None
        if not isinstance(policy, dict):
            return ""
        items = "".join(f"<li>{_with_code(line)}</li>" for line in [*policy.get("effects", []), *policy.get("options", [])])
        return (
            "<section aria-label='Claude Code organization policy'>"
            f"<p><strong>Claude Code on this computer.</strong> {_safe(policy.get('summary', ''))}</p>"
            f"<ul>{items}</ul><p class='hint'>{_safe(policy.get('unaffected', ''))} "
            "You can still save this setup; it applies wherever the Jev plugin runs.</p></section>"
        )

    def _form(self) -> dict[str, str] | None:
        # A browser labels every request with Sec-Fetch-Site; a form post from
        # this page is always same-origin. A client that omits it still has to
        # pass the Origin, cookie and CSRF checks.
        fetch_sites = self.headers.get_all("Sec-Fetch-Site", [])
        if (not self._host_ok() or self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}"
                or len(fetch_sites) > 1 or (fetch_sites and fetch_sites[0] != "same-origin")):
            self._error(403, "CROSS_ORIGIN_REJECTED")
            return None
        if self.headers.get("Transfer-Encoding") or self.headers.get("Content-Type") != "application/x-www-form-urlencoded":
            self._error(415, "SETUP_FORM_REQUIRED")
            return None
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._error(411, "SETUP_LENGTH_REQUIRED")
            return None
        if length < 1 or length > _MAX_BODY:
            self._error(413, "SETUP_BODY_TOO_LARGE")
            return None
        self.connection.settimeout(3)
        try:
            raw = self.rfile.read(length).decode("utf-8")
            parsed = parse_qs(raw, keep_blank_values=True, strict_parsing=True, max_num_fields=16)
        except (OSError, UnicodeDecodeError, ValueError):
            self._error(400, "SETUP_FORM_INVALID")
            return None
        if set(parsed) - _FORM_KEYS or any(len(values) != 1 for values in parsed.values()):
            self._error(400, "SETUP_FORM_INVALID")
            return None
        csrf = parsed.get("csrf", [""])[0]
        if not self._session_cookie_ok() or not csrf.isascii() or not self.server.setup_session.matches(
                session=self.server.setup_session.session, csrf=csrf):
            self._error(403, "SESSION_INVALID")
            return None
        return {name: values[0] for name, values in parsed.items()}

    @staticmethod
    def _choice(form: dict[str, str]) -> SetupChoice:
        try:
            mode = form.get("mode")
            shapes = {
                "jev-public": ("public", False),
                "jev-internal": ("internal-minimized", False),
                "jev-maximum": ("restricted", False),
                "hybrid": ("internal-minimized", True),
                "laya-only": ("restricted", False),
            }
            if mode is not None and mode not in shapes:
                raise ValueError("invalid mode")
            if mode is not None and ("classification" in form or "local_laya" in form):
                raise ValueError("conflicting scope")
            classification, local_laya = shapes[mode] if mode is not None else (
                form["classification"], form.get("local_laya") == "on")
            return SetupChoice(
                provider="laya-mlx" if mode == "laya-only" else form["provider"],
                data_classification=classification,
                days=int(form["days"]),
                daily_calls=int(form["daily_calls"]),
                daily_bytes=int(form["daily_bytes"]),
                generic_query_enabled=form.get("generic", "on" if mode else "") == "on",
                auto_prepare_jev=mode != "laya-only" and form.get("auto_prepare") == "on",
                local_laya_enabled=local_laya,
                decision_mode=mode,
                cover_descendants=form.get("cover_descendants") == "yes",
            )
        except (KeyError, TypeError, ValueError) as error:
            raise SetupError("SETUP_SCOPE_INVALID") from error

    def do_POST(self) -> None:
        if self._is_v2_route(self.path):
            auth = self._v2_form()
            if auth is None:
                return
            v2_form, role, approval_sid = auth
            with self.server.state_lock:
                if self._limited():
                    if role == "approval":
                        status, body = self.server.console.handle_post(
                            self.path, v2_form, "", single_scope_id=str(
                                (self.server.get_approval_session(approval_sid or "") or {}).get("approval_id", "")
                            ),
                        )
                        if status == 200 and approval_sid is not None:
                            self.server.consume_approval_session(approval_sid)
                            self._send(status, body, clear_approval_cookie=True)
                        else:
                            self._send(status, body)
                    else:
                        status, body = self.server.console.handle_post(
                            self.path, v2_form, self.server.setup_session.csrf
                        )
                        self._send(status, body)
            return
        if self.path not in ("/preview", "/apply"):
            self._error(404, "ROUTE_NOT_FOUND")
            return
        if not self._session_cookie_ok() and self._approval_session_from_cookie() is not None:
            self._error(403, "APPROVAL_SESSION_SCOPE_DENIED")
            return
        form = self._form()
        if form is None:
            return
        # Only posts that carry this browser's session count toward the limit,
        # so another local program cannot lock the user out. One post at a
        # time, so two posts cannot race the review or the save.
        with self.server.state_lock:
            if self._limited():
                self._post(form)

    def _post(self, form: dict[str, str]) -> None:
        if self.path == "/preview" and ("credential" in form or "confirm" in form):
            self._error(400, "SETUP_FORM_INVALID")
            return
        try:
            choice = self._choice(form)
            if self.path == "/preview":
                plan = self.server.controller.preview(choice)
                nonce = secrets.token_urlsafe(24)
                self.server.review = (nonce, _choice_digest(choice), time.monotonic() + 300)
                csrf = _safe(self.server.setup_session.csrf)
                inputs = "".join(
                    f"<input type='hidden' name='{name}' value=\"{_safe(form[name])}\">"
                    for name in (("provider", "mode", "days", "daily_calls", "daily_bytes") if "mode" in form else
                                 ("provider", "classification", "days", "daily_calls", "daily_bytes"))
                )
                if "mode" in form:
                    for name in ("generic", "auto_prepare"):
                        if name in form:
                            inputs += f"<input type='hidden' name='{name}' value=\"{_safe(form[name])}\">"
                else:
                    if choice.generic_query_enabled:
                        inputs += "<input type='hidden' name='generic' value='on'>"
                    if choice.auto_prepare_jev:
                        inputs += "<input type='hidden' name='auto_prepare' value='on'>"
                if choice.local_laya_enabled and "mode" not in form:
                    inputs += "<input type='hidden' name='local_laya' value='on'>"
                if choice.cover_descendants:
                    inputs += "<input type='hidden' name='cover_descendants' value='yes'>"
                if choice.provider == "laya-mlx":
                    credential_step = "<p class='hint'>Step 2 of 2 · Check the local model and scope.</p>"
                    credential_field = "<p>No provider key needed for local Laya. Its model must be prepared and verified before setup can finish.</p>"
                elif plan["upgrade"]:
                    credential_step = "<p class='hint'>Step 2 of 2 · Review the existing workspace permission change.</p>"
                    credential_field = "<p>The existing provider key stays in the device credential manager; this review does not replace it.</p>"
                else:
                    credential_step = "<p class='hint'>Step 2 of 2 · Check the scope and add your provider key.</p>"
                    credential_field = (
                        "<label>Provider key (leave blank only if already stored in the device credential manager) "
                        "<input name='credential' type='password' autocomplete='new-password'></label>"
                    )
                external_scope_field = (
                    "<p role='alert'>Jev maximum can send reviewed workspace text, including client or confidential material, to the selected hosted provider. Only use it when you have authority to share that material. Secret screening is best-effort and cannot catch everything.</p>"
                    "<label><input name='confirm_external_scope' type='checkbox' value='yes' required> I understand this broader hosted-data scope.</label>"
                    if _requires_external_scope_confirmation(choice) else ""
                )
                descendant_field = (
                    "<p>Every folder and project under this root uses this grant, in every harness where the Jev plugin is installed, unless it has its own consent.</p>"
                    "<label><input name='confirm_descendants' type='checkbox' value='yes' required> I approve descendant coverage for this root.</label>"
                    if choice.cover_descendants else
                    "<p>Descendant coverage: not requested.</p>"
                )
                content = (
                    credential_step +
                    f"<p><strong>Workspace:</strong> <code>{_safe(plan['workspace'])}</code></p>"
                    + (f"<p><strong>Current scope: {_safe(plan['current_data_classification'])}</strong>. "
                       f"<strong>New scope: {_safe(choice.data_classification)}</strong>.</p>" if plan["upgrade"] else "") +
                    f"<p><strong>Provider:</strong> {_safe(plan['provider'])}. "
                    f"Decision mode: {_safe(choice.decision_mode or 'legacy reviewed scope')}. "
                    f"Data scope: {_safe(choice.data_classification)}. Limit: {_safe(choice.daily_calls)} attempts/day for {_safe(choice.days)} days; "
                    f"{_safe(f'{choice.daily_bytes:,}')} bytes per day.</p>"
                    f"<p>Generic typed queries: {'Enabled' if choice.generic_query_enabled else 'Disabled'}.</p>"
                    f"<p>Automatic Jev prompt guidance: {'Enabled' if choice.auto_prepare_jev else 'Disabled'}. "
                    "When enabled, eligible coding prompts send up to 24 short terms and 12 candidate titles to the provider; the answer is advisory, not permission to act.</p>"
                    f"<p>Optional local Laya: {'Enabled for private routing and local context reduction' if choice.local_laya_enabled else 'Disabled'}.</p>"
                    f"<p>{_HARNESS_SCOPE} Each agent's own hook trust and permissions are separate and unchanged. No live call has run.</p>"
                    "<form method='post' action='/apply' autocomplete='off'>"
                    f"<input type='hidden' name='csrf' value=\"{csrf}\">"
                    f"<input type='hidden' name='review_nonce' value=\"{_safe(nonce)}\">{inputs}"
                    f"{credential_field}{external_scope_field}{descendant_field}"
                    "<label><input name='confirm' type='checkbox' value='yes' required> I approve this exact workspace, provider, data scope and budget.</label>"
                    "<button type='submit'>Confirm setup</button></form>"
                )
                self._send(200, _page("Review Qualixar setup", content))
                return
            if self.server.applied:
                self._error(409, "SETUP_ALREADY_APPLIED")
                return
            review = self.server.review
            supplied_nonce = form.get("review_nonce", "")
            if (
                review is None
                or time.monotonic() >= review[2]
                or not hmac.compare_digest(supplied_nonce, review[0])
                or not hmac.compare_digest(_choice_digest(choice), review[1])
            ):
                self._error(403, "SETUP_REVIEW_REQUIRED")
                return
            if _requires_external_scope_confirmation(choice) and form.get("confirm_external_scope") != "yes":
                self._error(400, "EXTERNAL_SCOPE_CONFIRMATION_REQUIRED")
                return
            if choice.cover_descendants and form.get("confirm_descendants") != "yes":
                self._error(400, "DESCENDANT_APPROVAL_REQUIRED")
                return
            self.server.review = None
            result = self.server.controller.apply(
                choice, credential=form.get("credential") or None, confirmed=form.get("confirm") == "yes",
                descendants_confirmed=form.get("confirm_descendants") == "yes",
            )
            self.server.applied = True
        except SetupError as error:
            code = str(error)
            status = 409 if code == "EXISTING_POLICY_REVIEW_REQUIRED" else 503 if code.startswith((
                "SETUP_PARTIAL", "KEYCHAIN_", "CREDENTIAL_STORE_", "CREDENTIAL_", "SECRET_SERVICE_"
            )) else 400
            self._error(status, code)
            return
        except Exception:
            self.server.review = None
            self._error(500, "SETUP_INTERNAL_FAILURE")
            return
        self._send(200, _page("Setup saved", f"<p>Provider: {_safe(result['provider'])}.</p><p>{_HARNESS_SCOPE} Review each agent's own hook-trust prompt the first time it appears. Native host checks remain unverified until they pass.</p>"))
        threading.Thread(target=self.server.shutdown, daemon=True, name="adl-setup-finished").start()


def build_controller(workspace: Path) -> SetupController:
    return SetupController(workspace, local_attestor=attest_local_config)


def open_private_link(url: str) -> bool:
    """Open the one-time link in the browser without putting it on a command line.

    On Linux the browser opener is a separate process whose arguments other
    local accounts can read, so a private page that forwards to the link is
    opened instead. macOS hands the link to the browser over a pipe.
    """
    if os.environ.get("ADL_SETUP_NO_BROWSER") == "1":
        return False
    target = url
    if sys.platform.startswith("linux"):
        try:
            target = _private_forwarding_page(url)
        except OSError:
            return False
    try:
        return bool(webbrowser.open(target))
    except Exception:
        return False


def _private_forwarding_page(url: str) -> str:
    folder = Path(tempfile.mkdtemp(prefix="jev-open-"))  # 0700
    page = folder / "open.html"
    descriptor = os.open(page, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    link = html.escape(url, quote=True)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={link}">'
                     f'<a href="{link}">Open Qualixar setup</a>\n')
    # The link works once; the page is not needed after the browser has read it.
    # The timer must not keep a finished command alive, so the exit removes it too.
    cleanup = threading.Timer(120, shutil.rmtree, args=(folder,), kwargs={"ignore_errors": True})
    cleanup.daemon = True
    cleanup.start()
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return page.as_uri()


_open_browser = open_private_link


_AGENT_ENV_VARS = (
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CODEX_SANDBOX",
    "CODEX_MANAGED_BY_NPM",
    "ANTIGRAVITY_AGENT",
    "MODSTAGE_RUN_ID",
    "GEMINI_CLI",
)


def _agent_env_present() -> bool:
    return any(bool(os.environ.get(var)) for var in _AGENT_ENV_VARS)


def _announce(url: str, opened: bool) -> bool:
    """Tell the caller where setup is. Return False when nobody could reach it.

    Only a person at a terminal (with no agent env markers) sees the private link,
    so they can paste it if no browser window appeared. A pipe or an agent shell
    gets a fixed line without it (F-004 A2).
    """
    try:
        interactive = sys.stdout.isatty() and not _agent_env_present()
    except (AttributeError, ValueError, OSError):
        interactive = False
    if interactive:
        state = "opened in your browser" if opened else "is ready"
        print(f"Qualixar setup {state}. If no browser window appeared, paste this private link into your browser "
              "(it works once):", flush=True)
        print(url, flush=True)
        print("Enter keys only in the local browser, never in chat.", flush=True)
        return True
    print(SETUP_OPENED_LINE if opened else SETUP_NO_BROWSER_LINE, flush=True)
    return opened


def run_console_daemon(state_base: Path, *, idle_seconds: float = 600.0) -> None:
    """Run a detached loopback Decision Console bound to `127.0.0.1:0` until idle expiry (F-038)."""
    root = Path(state_base).expanduser().absolute()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    controller = SetupController(root)
    max_life = 8.0 * 3600.0
    with SetupServer(
        ("127.0.0.1", 0),
        controller,
        state_base=root,
        approval_credential_store=None,
        session_ttl_seconds=max(float(idle_seconds), max_life),
    ) as server:
        server.idle_ttl_seconds = float(idle_seconds)
        server.max_lifetime_seconds = max_life
        server.started_at = time.monotonic()
        server.last_activity = server.started_at
        server.serve_forever(poll_interval=0.1)


def main() -> None:
    if os.name == "nt":
        raise SystemExit("WINDOWS_UNSUPPORTED_IN_1_0_8")
    parser = argparse.ArgumentParser(description="Open private Qualixar setup in your browser")
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    controller = build_controller(args.workspace)
    with SetupServer(("127.0.0.1", 0), controller) as server:
        url = server.launch_url
        if not _announce(url, _open_browser(url)):
            raise SystemExit(4)
        server.serve_forever(poll_interval=0.2)


if __name__ == "__main__":
    main()
