"""User-global safe-by-default and user-configurable policy (`scope: "user"`).

Preserves all v1 workspace and descendant invariants (`settings.descendant_root_allowed`
is untouched and workspace revocations/refusals strictly override user-global fallback).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from ..common import (
    AutoError,
    canonical,
    home_root,
    on_disk,
    read_private,
    write_private,
)
from ..settings import enrollment_binding, expired_grant

USER_POLICY_SCHEMA_VERSION = 2
MEDIA_EGRESS_MODES = ("deny", "ask", "allow_paid_cloud")
DATA_CLASSIFICATIONS = ("public", "internal-minimized", "restricted")
CLASSIFICATION_RANK = {"public": 0, "internal-minimized": 1, "restricted": 2}
VALID_PROVIDERS = ("gemini-decision-2", "typesafe", "openrouter", "laya-mlx")
# Providers with a working v2 adapter. A v1 workspace grant for any other provider
# never silently enables a v2 cloud call.
V2_SUPPORTED_PROVIDERS = ("gemini-decision-2", "typesafe", "laya-mlx")
# The three engines a user can choose. `typesafe` is the engine named Jev.
DECISION_ENGINES = V2_SUPPORTED_PROVIDERS
DEFAULT_ENGINE = "gemini-decision-2"
# Where the Laya-first cascade sends an unsure answer: the user's default cloud engine,
# or a named cloud engine.
CASCADE_ESCALATION_CHOICES = ("default", "gemini-decision-2", "typesafe")
DEFAULT_MONTHLY_CAP_USD = 3.0
DEFAULT_SOFT_CAP_RATIO = 0.80
DEFAULT_SECRET_GLOBS = (
    ".env",
    ".env.*",
    "*.env",
    "*secret*",
    "*credential*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_ed25519*",
    "*kubeconfig*",
    "*token*",
    "*.netrc",
    ".aws/*",
    ".ssh/*",
)
DEFAULT_OVERLAY_DIR_NAME = ".config/qualixar-decision-layer/packs"

_MAX_USER_POLICY_BYTES = 32_000
_MAX_PATH_LIST_ITEMS = 200


def default_user_policy() -> dict[str, Any]:
    """Return a safe-by-default user-global policy (`enabled: False`, `restricted`, `ask`)."""
    return {
        "schema_version": USER_POLICY_SCHEMA_VERSION,
        "scope": "user",
        "enabled": False,
        "default_data_classification": "restricted",
        "media_egress": "ask",
        "cloud_providers_enabled": [],
        "default_engine": DEFAULT_ENGINE,
        "cascade_escalation_engine": "default",
        "monthly_cap_usd": DEFAULT_MONTHLY_CAP_USD,
        "soft_cap_ratio": DEFAULT_SOFT_CAP_RATIO,
        "deny_globs": list(DEFAULT_SECRET_GLOBS),
        "deny_paths": [],
        "allow_paths": [],
        "allow_files_api_upload": False,
        "allow_remote_media_uris": False,
        "allow_agent_classification_downgrade": False,
        "overlay_packs_dir": str(Path.home() / DEFAULT_OVERLAY_DIR_NAME),
    }


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_valid_string_list(value: Any, *, max_items: int = _MAX_PATH_LIST_ITEMS) -> bool:
    if not isinstance(value, list) or len(value) > max_items:
        return False
    return all(
        isinstance(item, str) and bool(item.strip()) and "\x00" not in item
        for item in value
    )


def validate_user_policy(policy: Any) -> dict[str, Any]:
    """Validate exact schema v2 types and bounds; raise AutoError('USER_POLICY_INVALID') on failure."""
    if not isinstance(policy, dict):
        raise AutoError("USER_POLICY_INVALID")

    schema_version = policy.get("schema_version")
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version != USER_POLICY_SCHEMA_VERSION
    ):
        raise AutoError("USER_POLICY_INVALID")

    if policy.get("scope") != "user" or not isinstance(policy.get("scope"), str):
        raise AutoError("USER_POLICY_INVALID")

    if not isinstance(policy.get("enabled"), bool):
        raise AutoError("USER_POLICY_INVALID")

    classification = policy.get("default_data_classification")
    if not isinstance(classification, str) or classification not in DATA_CLASSIFICATIONS:
        raise AutoError("USER_POLICY_INVALID")

    egress = policy.get("media_egress")
    if not isinstance(egress, str) or egress not in MEDIA_EGRESS_MODES:
        raise AutoError("USER_POLICY_INVALID")

    providers = policy.get("cloud_providers_enabled")
    if not isinstance(providers, list) or not all(
        isinstance(p, str) and p in VALID_PROVIDERS for p in providers
    ):
        raise AutoError("USER_POLICY_INVALID")

    monthly_cap = policy.get("monthly_cap_usd")
    if not _is_finite_number(monthly_cap) or not (0.0 <= float(monthly_cap) <= 1000.0):
        raise AutoError("USER_POLICY_INVALID")

    soft_cap = policy.get("soft_cap_ratio")
    if not _is_finite_number(soft_cap) or not (0.0 < float(soft_cap) <= 1.0):
        raise AutoError("USER_POLICY_INVALID")

    for list_field in ("deny_globs", "deny_paths", "allow_paths"):
        if not _is_valid_string_list(policy.get(list_field)):
            raise AutoError("USER_POLICY_INVALID")

    allow_upload = policy.get("allow_files_api_upload", False)
    if not isinstance(allow_upload, bool):
        raise AutoError("USER_POLICY_INVALID")

    allow_remote = policy.get("allow_remote_media_uris", False)
    if not isinstance(allow_remote, bool):
        raise AutoError("USER_POLICY_INVALID")

    allow_downgrade = policy.get("allow_agent_classification_downgrade", False)
    if not isinstance(allow_downgrade, bool):
        raise AutoError("USER_POLICY_INVALID")

    console_saved_at = policy.get("console_saved_at")
    if console_saved_at is not None and not _is_finite_number(console_saved_at):
        raise AutoError("USER_POLICY_INVALID")

    # Optional: a policy saved before 2.0.2 has neither field and keeps its old behaviour.
    if "default_engine" in policy and policy["default_engine"] not in DECISION_ENGINES:
        raise AutoError("USER_POLICY_INVALID")
    if ("cascade_escalation_engine" in policy
            and policy["cascade_escalation_engine"] not in CASCADE_ESCALATION_CHOICES):
        raise AutoError("USER_POLICY_INVALID")

    overlay_dir = policy.get("overlay_packs_dir")
    if (
        not isinstance(overlay_dir, str)
        or not overlay_dir.strip()
        or "\x00" in overlay_dir
    ):
        raise AutoError("USER_POLICY_INVALID")

    try:
        encoded = canonical(policy)
    except AutoError:
        raise AutoError("USER_POLICY_INVALID") from None
    if len(encoded) > _MAX_USER_POLICY_BYTES:
        raise AutoError("USER_POLICY_INVALID")

    return dict(policy)


def user_policy_path(base: Path | None = None) -> Path:
    """Return the path to the private user-global policy JSON file."""
    return (Path(base) if base is not None else home_root()) / "user_policy.json"


def load_user_policy(base: Path | None = None) -> dict[str, Any] | None:
    """Read and validate `user_policy.json` via private storage, or return None if absent."""
    path = user_policy_path(base)
    try:
        raw = read_private(path, _MAX_USER_POLICY_BYTES)
    except FileNotFoundError:
        return None
    return validate_user_policy(raw)


def save_user_policy(policy: dict[str, Any], base: Path | None = None) -> Path:
    """Validate and atomically write `user_policy.json` with 0600 permissions."""
    validated = validate_user_policy(policy)
    path = user_policy_path(base)
    write_private(path, validated)
    return path


def _canonical_fs_path(raw: str | Path) -> Path:
    """Resolve symlinks, `~`, and filesystem letter-case on case-insensitive volumes."""
    try:
        resolved = Path(raw).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        raise AutoError("USER_POLICY_PATH_DENIED") from None
    if resolved.exists():
        return on_disk(resolved)
    tail: list[str] = []
    cur = resolved
    while cur != cur.parent and not cur.exists():
        tail.append(cur.name)
        cur = cur.parent
    anchor = on_disk(cur) if cur.exists() else cur
    for part in reversed(tail):
        anchor = anchor / part
    return anchor


def _is_equal_or_inside(target: Path, boundary: Path) -> bool:
    try:
        target.relative_to(boundary)
        return True
    except ValueError:
        return False


def v1_grant_to_v2_policy(grant: Mapping[str, Any]) -> dict[str, Any]:
    """Explicitly adapt a v1 workspace grant into a v2 policy dict.

    A v1 grant approves one named provider for one folder. It never enables
    `gemini-decision-2`, and it never approves media egress: both need their own
    explicit v2 policy.
    """
    provider = grant.get("provider") if isinstance(grant, Mapping) else None
    enabled_providers = [provider] if isinstance(provider, str) and provider else []
    raw_cls = grant.get("data_classification") if isinstance(grant, Mapping) else None
    raw_mode = str(grant.get("mode") or "").strip().lower() if isinstance(grant, Mapping) else ""
    if raw_cls in CLASSIFICATION_RANK:
        v1_default_cls = str(raw_cls)
    elif raw_mode == "public":
        v1_default_cls = "public"
    elif raw_mode in ("internal", "internal-minimized", "maximum"):
        v1_default_cls = "internal-minimized"
    else:
        v1_default_cls = "restricted"
    base = default_user_policy()
    adapted: dict[str, Any] = {
        "schema_version": USER_POLICY_SCHEMA_VERSION,
        "scope": "workspace",
        "enabled": bool(grant.get("enabled", True)) if isinstance(grant, Mapping) else False,
        "default_data_classification": v1_default_cls,
        "media_egress": "deny",
        "cloud_providers_enabled": enabled_providers,
        "monthly_cap_usd": DEFAULT_MONTHLY_CAP_USD,
        "soft_cap_ratio": DEFAULT_SOFT_CAP_RATIO,
        "deny_globs": list(base["deny_globs"]),
        "deny_paths": [],
        "allow_paths": [],
        "overlay_packs_dir": base["overlay_packs_dir"],
        "_v1_grant_adapted": True,
        "_v1_provider": provider if isinstance(provider, str) else None,
        # Kept so status lines that name the folder's provider keep working.
        "provider": provider if isinstance(provider, str) else None,
    }
    return adapted


def normalize_policy(policy: Mapping[str, Any]) -> Mapping[str, Any]:
    """Adapt a raw v1 grant passed directly; leave v2 and adapted policies untouched."""
    if (
        isinstance(policy, Mapping)
        and not policy.get("_v1_grant_adapted")
        and policy.get("schema_version") != USER_POLICY_SCHEMA_VERSION
        and "provider" in policy
    ):
        return v1_grant_to_v2_policy(policy)
    return policy


def _with_classification_floor(policy: dict[str, Any], grant: Mapping[str, Any]) -> dict[str, Any]:
    """Keep an expired grant's stricter data classification on top of the user policy."""
    floor = v1_grant_to_v2_policy(grant)["default_data_classification"]
    if CLASSIFICATION_RANK[floor] <= CLASSIFICATION_RANK[policy["default_data_classification"]]:
        return policy
    return {
        **policy,
        "default_data_classification": floor,
        "allow_agent_classification_downgrade": False,
    }


def resolve_effective_policy(
    workspace_path: str | Path | None = None,
    *,
    base: Path | None = None,
) -> dict[str, Any]:
    """Resolve active policy with strict precedence:

    1. Explicit v1 workspace or ancestor descendant grant wins if enrolled.
    2. Explicit workspace revocation/refusal (`AUTO_DISABLED_OR_EXPIRED`) ALWAYS wins
       and never falls back to user-global policy.
    3. On `WORKSPACE_NOT_ENROLLED` (or `workspace_path is None`), fall back to
       enabled user-global policy subject to `deny_paths` and `allow_paths`.
    4. A folder grant that only expired falls back the same way. It is not a
       withdrawal, and its stricter data classification still holds.
    """
    expired: Mapping[str, Any] | None = None
    has_workspace = workspace_path is not None
    if has_workspace:
        if isinstance(workspace_path, str) and (not workspace_path or "\x00" in workspace_path):
            raise AutoError("WORKSPACE_REQUIRED")
        try:
            binding = dict(enrollment_binding(workspace_path, base))
            raw_policy = binding.get("policy")
            if isinstance(raw_policy, Mapping) and raw_policy.get("schema_version") != USER_POLICY_SCHEMA_VERSION:
                binding["raw_v1_policy"] = raw_policy
                binding["policy"] = v1_grant_to_v2_policy(raw_policy)
            return binding
        except AutoError as err:
            if str(err) == "AUTO_DISABLED_OR_EXPIRED":
                expired = expired_grant(workspace_path, base)
            if str(err) != "WORKSPACE_NOT_ENROLLED" and expired is None:
                # Explicit revocation/refusal (`AUTO_DISABLED_OR_EXPIRED`) or unsafe
                # symlink/workspace error must never be bypassed by user-global policy.
                raise

    user_policy = load_user_policy(base)
    if user_policy is None or user_policy.get("enabled") is not True:
        raise AutoError("WORKSPACE_NOT_ENROLLED" if expired is None else "AUTO_DISABLED_OR_EXPIRED")
    if expired is not None:
        user_policy = _with_classification_floor(user_policy, expired)

    resolved_workspace: Path | None = None
    if has_workspace and workspace_path is not None:
        canonical_target = _canonical_fs_path(workspace_path)
        for denied_raw in user_policy["deny_paths"]:
            denied_bound = _canonical_fs_path(denied_raw)
            if _is_equal_or_inside(canonical_target, denied_bound):
                raise AutoError("USER_POLICY_PATH_DENIED")

        allow_list = user_policy["allow_paths"]
        if allow_list:
            allowed_any = any(
                _is_equal_or_inside(canonical_target, _canonical_fs_path(allowed_raw))
                for allowed_raw in allow_list
            )
            if not allowed_any:
                raise AutoError("USER_POLICY_PATH_DENIED")

        resolved_workspace = Path(workspace_path).expanduser().resolve()

    return {
        "scope": "user",
        "workspace": resolved_workspace,
        "policy": user_policy,
    }


def effective_classification(
    policy: Mapping[str, Any],
    requested: str | None = None,
) -> tuple[str, bool]:
    """Return `(effective_classification, was_clamped)` enforcing the policy floor.

    By default, an agent may upgrade sensitivity (e.g. `public` -> `restricted`)
    but cannot downgrade below `policy['default_data_classification']` unless
    `policy['allow_agent_classification_downgrade'] is True`.
    """
    pol = normalize_policy(policy)
    default_cls = str(pol.get("default_data_classification") or "restricted")
    if default_cls not in CLASSIFICATION_RANK:
        default_cls = "restricted"
    if requested is None or not str(requested).strip():
        return default_cls, False
    req = str(requested).strip()
    if req not in CLASSIFICATION_RANK:
        return req, False
    if pol.get("allow_agent_classification_downgrade") is True:
        return req, False
    if CLASSIFICATION_RANK[req] < CLASSIFICATION_RANK[default_cls]:
        return default_cls, True
    return req, False


def check_cloud_egress(
    policy: Mapping[str, Any],
    *,
    data_classification: str,
    provider: str,
) -> dict[str, Any]:
    """Egress gate for text-only calls: policy enabled first, classification next, then provider."""
    policy = normalize_policy(policy)
    if policy.get("enabled") is not True and provider != "laya-mlx":
        return {
            "allowed": False,
            "action": "deny",
            "reason": "POLICY_DISABLED",
        }
    if not isinstance(data_classification, str) or data_classification not in DATA_CLASSIFICATIONS:
        return {
            "allowed": False,
            "action": "abstain",
            "reason": "ABSTAIN_INVALID_DATA_CLASSIFICATION",
        }

    if data_classification == "restricted" and provider != "laya-mlx":
        return {
            "allowed": False,
            "action": "abstain",
            "reason": "ABSTAIN_RESTRICTED_CLOUD_BLOCKED",
        }

    if provider == "laya-mlx":
        return {"allowed": True, "action": "allow", "reason": "LOCAL_ONLY"}

    raw_enabled = policy.get("cloud_providers_enabled", [])
    enabled = raw_enabled if isinstance(raw_enabled, (list, tuple, set, frozenset)) else ()

    if policy.get("_v1_grant_adapted") and provider not in enabled:
        return {
            "allowed": False,
            "action": "ask",
            "reason": "PROVIDER_NOT_APPROVED_FOR_FOLDER",
        }
    if provider not in V2_SUPPORTED_PROVIDERS:
        return {
            "allowed": False,
            "action": "deny",
            "reason": "PROVIDER_ADAPTER_UNAVAILABLE",
        }
    if provider in enabled:
        return {"allowed": True, "action": "allow", "reason": "CLOUD_EGRESS_ALLOWED"}
    return {"allowed": False, "action": "deny", "reason": "PROVIDER_NOT_ENABLED"}


def check_media_egress(
    policy: Mapping[str, Any],
    *,
    data_classification: str,
    provider: str,
    media_present: bool = True,
) -> dict[str, Any]:
    """Evaluate Invariant I3 (Egress Precedes Model Selection).

    Text-only calls follow the cloud-provider gate alone. Media adds the separate
    `media_egress` approval on top of it.
    """
    policy = normalize_policy(policy)
    cloud = check_cloud_egress(policy, data_classification=data_classification, provider=provider)
    if not cloud["allowed"] or not media_present:
        return cloud
    if provider == "laya-mlx":
        return cloud

    mode = policy.get("media_egress", "ask")
    if mode == "allow_paid_cloud":
        return {"allowed": True, "action": "allow", "reason": "MEDIA_EGRESS_ALLOWED"}
    if mode == "ask":
        return {
            "allowed": False,
            "action": "ask",
            "reason": "MEDIA_EGRESS_APPROVAL_REQUIRED",
        }
    return {"allowed": False, "action": "deny", "reason": "MEDIA_EGRESS_DENIED"}
