"""OS user-presence verification for human-only trust anchors (STRAT-05).

On macOS, when the signed helper binary `bin/macos/qdl-presence` is present and
presence enforcement is enabled, high-trust console actions (approval grants,
policy escalations, human labels, cell promotion, standing grants) are signed
with a Touch ID / `.userPresence`-protected key and verified against the
enrolled public key. On Linux, `pkcheck --allow-user-interaction` is supported.
When unavailable, the console clearly reports "consent mode" (MCP-only boundary).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import secrets
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

from ..common import AutoError, home_root, read_private, write_private

_PRESENCE_FILE = "presence_enrollment.json"
_MAX_PRESENCE_BYTES = 8192
_LINUX_POLKIT_ACTION = "ai.qualixar.decision-layer.human-action"


def default_helper_path() -> Path:
    plugin_root = Path(__file__).resolve().parents[3]
    return plugin_root / "bin" / "macos" / "qdl-presence"


def presence_enrollment_path(base: Path | None = None) -> Path:
    return (Path(base) if base is not None else home_root()) / _PRESENCE_FILE


def presence_status(base: Path | None = None) -> dict[str, Any]:
    """Return current OS presence enforcement capability and mode."""
    if os.environ.get("DECISION_LAYER_DISABLE_PRESENCE") == "1":
        return {
            "mode": "consent_mode",
            "available": False,
            "enforced": False,
            "backend": "disabled",
            "reason": "PRESENCE_DISABLED_BY_ENV",
        }
    sys_name = platform.system().lower()
    enrollment = load_presence_enrollment(base)
    if sys_name == "darwin":
        helper = default_helper_path()
        helper_ok = helper.is_file() and os.access(helper, os.X_OK)
        enforced = bool(enrollment and enrollment.get("enforced") and enrollment.get("public_key_pem"))
        return {
            "mode": "presence_bound" if (helper_ok and enforced) else "consent_mode",
            "available": helper_ok,
            "enforced": enforced,
            "backend": "macos_qdl_presence",
            "helper_path": str(helper),
            "enrolled": bool(enrollment),
        }
    if sys_name == "linux":
        pkcheck = shutil.which("pkcheck")
        enforced = bool(enrollment and enrollment.get("enforced"))
        return {
            "mode": "presence_bound" if (pkcheck and enforced) else "consent_mode",
            "available": bool(pkcheck),
            "enforced": enforced,
            "backend": "linux_polkit",
            "helper_path": pkcheck,
            "enrolled": bool(enrollment),
        }
    return {
        "mode": "consent_mode",
        "available": False,
        "enforced": False,
        "backend": "unsupported",
        "enrolled": False,
    }


def load_presence_enrollment(base: Path | None = None) -> dict[str, Any] | None:
    path = presence_enrollment_path(base)
    try:
        data = read_private(path, _MAX_PRESENCE_BYTES)
    except FileNotFoundError:
        return None
    if not isinstance(data, dict):
        return None
    return data


def save_presence_enrollment(
    enrollment: Mapping[str, Any],
    *,
    base: Path | None = None,
) -> Path:
    path = presence_enrollment_path(base)
    write_private(path, dict(enrollment))
    return path


def request_presence_signature(
    action_digest: str,
    *,
    reason: str = "Confirm Qualixar Decision Layer action",
    base: Path | None = None,
    nonce: str | None = None,
    helper_path: Path | None = None,
) -> dict[str, Any]:
    """Invoke the OS presence helper to produce a signed presence attestation."""
    if os.environ.get("DECISION_LAYER_DISABLE_PRESENCE") == "1":
        raise AutoError("PRESENCE_UNAVAILABLE")
    tok_nonce = nonce or secrets.token_hex(16)
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        helper = helper_path or default_helper_path()
        if not (helper.is_file() and os.access(helper, os.X_OK)):
            raise AutoError("PRESENCE_UNAVAILABLE")
        try:
            proc = subprocess.run(
                [str(helper), "sign", "--nonce", tok_nonce, "--digest", action_digest, "--reason", reason],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise AutoError("PRESENCE_CANCELLED") from None
        if proc.returncode != 0:
            raise AutoError("PRESENCE_CANCELLED")
        try:
            out = json.loads(proc.stdout)
        except ValueError:
            raise AutoError("PRESENCE_INVALID") from None
        if not isinstance(out, dict) or not out.get("signature_b64"):
            raise AutoError("PRESENCE_INVALID")
        return {
            "backend": "macos_qdl_presence",
            "nonce": tok_nonce,
            "action_digest": action_digest,
            "signature_b64": str(out["signature_b64"]),
            "public_key_pem": str(out.get("public_key_pem", "")),
            "signed_at": time.time(),
        }
    if sys_name == "linux":
        pkcheck = shutil.which("pkcheck")
        if not pkcheck:
            raise AutoError("PRESENCE_UNAVAILABLE")
        proc = subprocess.run(
            [pkcheck, "--action-id", _LINUX_POLKIT_ACTION, "--process", str(os.getpid()), "--allow-user-interaction"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            raise AutoError("PRESENCE_CANCELLED")
        return {
            "backend": "linux_polkit",
            "nonce": tok_nonce,
            "action_digest": action_digest,
            "polkit_ok": True,
            "signed_at": time.time(),
        }
    raise AutoError("PRESENCE_UNAVAILABLE")


def verify_presence_proof(
    proof: Mapping[str, Any] | None,
    *,
    expected_action_digest: str,
    base: Path | None = None,
    require_enforced: bool = False,
    verifier: Any | None = None,
) -> dict[str, Any]:
    """Verify a presence proof against enrolled public key (fail closed when enforced)."""
    status = presence_status(base)
    must_verify = require_enforced or bool(status.get("enforced"))
    if not must_verify:
        return {"verified": False, "mode": "consent_mode", "enforced": False}
    if not isinstance(proof, Mapping):
        raise AutoError("PRESENCE_REQUIRED")
    if str(proof.get("action_digest", "")) != str(expected_action_digest):
        raise AutoError("APPROVAL_INVALID")
    nonce = str(proof.get("nonce", ""))
    if not nonce:
        raise AutoError("APPROVAL_INVALID")
    enrollment = load_presence_enrollment(base)
    if not enrollment:
        raise AutoError("PRESENCE_REQUIRED")

    if verifier is not None:
        if not verifier(proof, enrollment, expected_action_digest):
            raise AutoError("APPROVAL_INVALID")
        return {"verified": True, "mode": "presence_bound", "enforced": True}

    backend = str(proof.get("backend", ""))
    if backend == "macos_qdl_presence":
        sig_b64 = proof.get("signature_b64")
        pub_pem = enrollment.get("public_key_pem")
        if not isinstance(sig_b64, str) or not sig_b64 or not isinstance(pub_pem, str) or not pub_pem:
            raise AutoError("APPROVAL_INVALID")
        message = f"{nonce}||{expected_action_digest}".encode("utf-8")
        if not _verify_p256_openssl(pub_pem, message, sig_b64):
            raise AutoError("APPROVAL_INVALID")
        return {"verified": True, "mode": "presence_bound", "enforced": True}
    if backend == "linux_polkit" and proof.get("polkit_ok") is True:
        return {"verified": True, "mode": "presence_bound", "enforced": True}
    raise AutoError("APPROVAL_INVALID")


def _verify_p256_openssl(public_key_pem: str, message: bytes, signature_b64: str) -> bool:
    """Verify an ECDSA-SHA256 signature using system openssl (zero external Python deps)."""
    import tempfile

    openssl = shutil.which("openssl") or "/usr/bin/openssl"
    if not Path(openssl).exists():
        return False
    try:
        sig_bytes = base64.b64decode(signature_b64, validate=True)
    except Exception:
        return False
    with tempfile.TemporaryDirectory(prefix="qdl-pres-") as td:
        tdir = Path(td)
        pub_p = tdir / "pub.pem"
        msg_p = tdir / "msg.bin"
        sig_p = tdir / "sig.bin"
        pub_p.write_text(public_key_pem, encoding="utf-8")
        msg_p.write_bytes(message)
        sig_p.write_bytes(sig_bytes)
        proc = subprocess.run(
            [openssl, "dgst", "-sha256", "-verify", str(pub_p), "-signature", str(sig_p), str(msg_p)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
