"""Tests for v2 user-global policy (`scope: "user"`) and Antigravity PreInvocation v2 hook."""

from __future__ import annotations

import ast
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.common import AutoError  # noqa: E402
from jev_auto.settings import (  # noqa: E402
    DESCENDANT_COVERAGE_APPROVED,
    descendant_root_allowed,
    make_policy,
    revoke,
    save_policy,
)
from jev_auto.v2 import agy_hook_v2  # noqa: E402
from jev_auto.v2.agy_hook_v2 import STATE_FILENAME, handle_pre_invocation  # noqa: E402
from jev_auto.v2.user_policy import (  # noqa: E402
    DATA_CLASSIFICATIONS,
    DEFAULT_MONTHLY_CAP_USD,
    DEFAULT_OVERLAY_DIR_NAME,
    DEFAULT_SECRET_GLOBS,
    MEDIA_EGRESS_MODES,
    USER_POLICY_SCHEMA_VERSION,
    V2_SUPPORTED_PROVIDERS,
    check_cloud_egress,
    check_media_egress,
    default_user_policy,
    load_user_policy,
    resolve_effective_policy,
    save_user_policy,
    user_policy_path,
    v1_grant_to_v2_policy,
    validate_user_policy,
)


class UserPolicyTests(unittest.TestCase):
    def test_default_user_policy_is_safe_by_default(self) -> None:
        p1 = default_user_policy()
        p2 = default_user_policy()
        self.assertEqual(p1["schema_version"], USER_POLICY_SCHEMA_VERSION)
        self.assertEqual(p1["schema_version"], 2)
        self.assertEqual(p1["scope"], "user")
        self.assertIs(p1["enabled"], False)
        self.assertEqual(p1["default_data_classification"], "restricted")
        self.assertEqual(p1["media_egress"], "ask")
        self.assertEqual(p1["cloud_providers_enabled"], [])
        self.assertEqual(p1["monthly_cap_usd"], 3.0)
        self.assertEqual(p1["monthly_cap_usd"], DEFAULT_MONTHLY_CAP_USD)
        self.assertEqual(p1["soft_cap_ratio"], 0.80)
        self.assertEqual(p1["deny_globs"], list(DEFAULT_SECRET_GLOBS))
        self.assertIn(".env", p1["deny_globs"])
        self.assertIn("*secret*", p1["deny_globs"])
        self.assertIn(".ssh/*", p1["deny_globs"])
        self.assertEqual(p1["deny_paths"], [])
        self.assertEqual(p1["allow_paths"], [])
        self.assertEqual(p1["overlay_packs_dir"], str(Path.home() / DEFAULT_OVERLAY_DIR_NAME))

        # Ensure fresh mutable lists on each call
        p1["deny_globs"].append("*.custom")
        p1["cloud_providers_enabled"].append("gemini-decision-2")
        self.assertNotIn("*.custom", p2["deny_globs"])
        self.assertEqual(p2["cloud_providers_enabled"], [])

        validated = validate_user_policy(p2)
        self.assertEqual(validated, p2)

    def test_validate_user_policy_rejects_invalid_fields(self) -> None:
        base = default_user_policy()

        bad_mutations: list[dict[str, object]] = [
            {"schema_version": 1},
            {"schema_version": 3},
            {"schema_version": True},
            {"schema_version": 2.0},
            {"schema_version": "2"},
            {"scope": "workspace"},
            {"scope": "exact"},
            {"scope": None},
            {"enabled": 1},
            {"enabled": "true"},
            {"enabled": None},
            {"default_data_classification": "secret"},
            {"default_data_classification": ""},
            {"media_egress": "allow"},
            {"media_egress": "cloud"},
            {"cloud_providers_enabled": "gemini-decision-2"},
            {"cloud_providers_enabled": ["unknown-model"]},
            {"cloud_providers_enabled": [123]},
            {"monthly_cap_usd": -0.01},
            {"monthly_cap_usd": 1000.01},
            {"monthly_cap_usd": math.nan},
            {"monthly_cap_usd": math.inf},
            {"monthly_cap_usd": True},
            {"monthly_cap_usd": "5.0"},
            {"soft_cap_ratio": 0.0},
            {"soft_cap_ratio": -0.1},
            {"soft_cap_ratio": 1.01},
            {"soft_cap_ratio": math.nan},
            {"soft_cap_ratio": False},
            {"deny_globs": "not-a-list"},
            {"deny_globs": [""]},
            {"deny_globs": [f"g{i}" for i in range(201)]},
            {"deny_paths": [123]},
            {"deny_paths": ["bad\x00path"]},
            {"deny_paths": [f"/p/{i}" for i in range(201)]},
            {"allow_paths": [""]},
            {"allow_paths": [f"/a/{i}" for i in range(201)]},
            {"overlay_packs_dir": ""},
            {"overlay_packs_dir": "   "},
            {"overlay_packs_dir": None},
            {"overlay_packs_dir": "bad\x00overlay"},
        ]

        for patch in bad_mutations:
            candidate = {**base, **patch}
            with self.subTest(patch=patch):
                with self.assertRaises(AutoError) as ctx:
                    validate_user_policy(candidate)
                self.assertEqual(str(ctx.exception), "USER_POLICY_INVALID")

        for non_dict in (None, [], "policy", 42):
            with self.assertRaises(AutoError) as ctx:
                validate_user_policy(non_dict)
            self.assertEqual(str(ctx.exception), "USER_POLICY_INVALID")

        # Valid boundary values pass
        valid_edges = {
            **base,
            "enabled": True,
            "default_data_classification": "internal-minimized",
            "media_egress": "allow_paid_cloud",
            "cloud_providers_enabled": ["gemini-decision-2", "typesafe", "openrouter", "laya-mlx"],
            "monthly_cap_usd": 0.0,
            "soft_cap_ratio": 1.0,
        }
        self.assertEqual(validate_user_policy(valid_edges)["monthly_cap_usd"], 0.0)
        valid_cap_max = {**valid_edges, "monthly_cap_usd": 1000.0, "soft_cap_ratio": 0.01}
        self.assertEqual(validate_user_policy(valid_cap_max)["monthly_cap_usd"], 1000.0)

    def test_save_and_load_user_policy_private_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_base = Path(tmp) / "state"
            self.assertIsNone(load_user_policy(state_base))

            policy = default_user_policy()
            policy["enabled"] = True
            policy["cloud_providers_enabled"] = ["gemini-decision-2"]
            saved_path = save_user_policy(policy, state_base)

            self.assertEqual(saved_path, user_policy_path(state_base))
            self.assertTrue(saved_path.is_file())
            if os.name != "nt":
                self.assertEqual(saved_path.stat().st_mode & 0o777, 0o600)

            loaded = load_user_policy(state_base)
            self.assertEqual(loaded, policy)

    def test_resolve_effective_policy_precedence_and_revocation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_base = root / "state"
            ws_enrolled = root / "workspaces" / "alpha"
            ws_unenrolled = root / "workspaces" / "beta"
            ws_revoked = root / "workspaces" / "revoked"
            ws_parent = root / "workspaces" / "suite"
            ws_child_ok = ws_parent / "child_ok"
            ws_child_refused = ws_parent / "child_refused"
            for folder in (ws_enrolled, ws_unenrolled, ws_revoked, ws_child_ok, ws_child_refused):
                folder.mkdir(parents=True, exist_ok=True)

            # 1. Nothing configured -> WORKSPACE_NOT_ENROLLED
            with self.assertRaises(AutoError) as ctx:
                resolve_effective_policy(ws_unenrolled, base=state_base)
            self.assertEqual(str(ctx.exception), "WORKSPACE_NOT_ENROLLED")

            # 2. User policy saved but disabled -> still WORKSPACE_NOT_ENROLLED
            up = default_user_policy()
            save_user_policy(up, state_base)
            with self.assertRaises(AutoError) as ctx:
                resolve_effective_policy(ws_unenrolled, base=state_base)
            self.assertEqual(str(ctx.exception), "WORKSPACE_NOT_ENROLLED")

            # 3. Enable user policy -> unenrolled workspace & None both resolve to user scope
            up["enabled"] = True
            up["default_data_classification"] = "internal-minimized"
            save_user_policy(up, state_base)

            res_unenrolled = resolve_effective_policy(ws_unenrolled, base=state_base)
            self.assertEqual(res_unenrolled["scope"], "user")
            self.assertEqual(res_unenrolled["workspace"], ws_unenrolled.resolve())
            self.assertEqual(res_unenrolled["policy"]["scope"], "user")

            res_global = resolve_effective_policy(None, base=state_base)
            self.assertEqual(res_global["scope"], "user")
            self.assertIsNone(res_global["workspace"])

            # 4. Enrolled v1 workspace policy takes precedence over user-global policy
            ws_pol = make_policy(ws_enrolled, "typesafe", days=30)
            save_policy(ws_enrolled, ws_pol, state_base)
            res_ws = resolve_effective_policy(ws_enrolled, base=state_base)
            self.assertEqual(res_ws["scope"], "exact")
            self.assertEqual(res_ws["policy"]["provider"], "typesafe")
            # A v1 grant is adapted explicitly: it never enables GD2 or media egress.
            self.assertIs(res_ws["policy"]["_v1_grant_adapted"], True)
            self.assertEqual(res_ws["policy"]["cloud_providers_enabled"], ["typesafe"])
            self.assertEqual(res_ws["policy"]["media_egress"], "deny")
            self.assertEqual(res_ws["policy"]["schema_version"], 2)
            self.assertEqual(res_ws["raw_v1_policy"]["schema_version"], 1)

            # 5. Explicitly revoked workspace NEVER falls back to enabled user-global policy
            rev_pol = make_policy(ws_revoked, "typesafe", days=30)
            save_policy(ws_revoked, rev_pol, state_base)
            revoke(ws_revoked, state_base)
            with self.assertRaises(AutoError) as ctx:
                resolve_effective_policy(ws_revoked, base=state_base)
            self.assertEqual(str(ctx.exception), "AUTO_DISABLED_OR_EXPIRED")

            # 6. Descendant grant wins for child_ok, and refused child_refused NEVER falls back to user policy
            parent_pol = make_policy(
                ws_parent,
                "openrouter",
                days=30,
                covers_descendants=True,
                descendant_approval=DESCENDANT_COVERAGE_APPROVED,
            )
            save_policy(ws_parent, parent_pol, state_base)
            res_child_ok = resolve_effective_policy(ws_child_ok, base=state_base)
            self.assertEqual(res_child_ok["scope"], "descendant")
            self.assertEqual(res_child_ok["policy"]["provider"], "openrouter")

            revoke(ws_child_refused, state_base)
            with self.assertRaises(AutoError) as ctx:
                resolve_effective_policy(ws_child_refused, base=state_base)
            self.assertEqual(str(ctx.exception), "AUTO_DISABLED_OR_EXPIRED")

    def test_resolve_effective_policy_enforces_deny_and_allow_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_base = root / "state"
            allowed_zone = root / "allowed"
            allowed_proj = allowed_zone / "proj_a"
            denied_inside_allowed = allowed_zone / "vault"
            denied_child = denied_inside_allowed / "nested"
            sibling_prefix = allowed_zone / "vault_public"
            outside_zone = root / "outside"
            for folder in (allowed_proj, denied_child, sibling_prefix, outside_zone):
                folder.mkdir(parents=True, exist_ok=True)

            up = default_user_policy()
            up["enabled"] = True
            up["allow_paths"] = [str(allowed_zone)]
            up["deny_paths"] = [str(denied_inside_allowed)]
            save_user_policy(up, state_base)

            # Allowed project & sibling prefix ("vault_public" != "vault") succeed
            self.assertEqual(
                resolve_effective_policy(allowed_proj, base=state_base)["scope"],
                "user",
            )
            self.assertEqual(
                resolve_effective_policy(sibling_prefix, base=state_base)["scope"],
                "user",
            )

            # Exact deny_path and nested child inside deny_path are blocked
            for blocked in (denied_inside_allowed, denied_child):
                with self.assertRaises(AutoError) as ctx:
                    resolve_effective_policy(blocked, base=state_base)
                self.assertEqual(str(ctx.exception), "USER_POLICY_PATH_DENIED")

            # Workspace outside allow_paths is blocked
            with self.assertRaises(AutoError) as ctx:
                resolve_effective_policy(outside_zone, base=state_base)
            self.assertEqual(str(ctx.exception), "USER_POLICY_PATH_DENIED")

    def test_check_media_egress_invariant_i3(self) -> None:
        self.assertEqual(MEDIA_EGRESS_MODES, ("deny", "ask", "allow_paid_cloud"))
        self.assertEqual(DATA_CLASSIFICATIONS, ("public", "internal-minimized", "restricted"))

        permissive = {
            **default_user_policy(),
            "enabled": True,
            "media_egress": "allow_paid_cloud",
            "cloud_providers_enabled": ["gemini-decision-2", "typesafe", "openrouter"],
        }

        # I3: restricted data NEVER egresses to any cloud provider even under allow_paid_cloud
        for cloud in ("gemini-decision-2", "typesafe", "openrouter"):
            verdict = check_media_egress(
                permissive,
                data_classification="restricted",
                provider=cloud,
            )
            self.assertEqual(
                verdict,
                {
                    "allowed": False,
                    "action": "abstain",
                    "reason": "ABSTAIN_RESTRICTED_CLOUD_BLOCKED",
                },
            )

        # Local laya-mlx is allowed across all valid classifications, even when media_egress="deny"
        strict_deny = {
            **default_user_policy(),
            "enabled": True,
            "media_egress": "deny",
            "cloud_providers_enabled": ["gemini-decision-2"],
        }
        for classification in DATA_CLASSIFICATIONS:
            verdict = check_media_egress(
                strict_deny,
                data_classification=classification,
                provider="laya-mlx",
            )
            self.assertEqual(
                verdict,
                {"allowed": True, "action": "allow", "reason": "LOCAL_ONLY"},
            )

        # Mode = deny
        self.assertEqual(
            check_media_egress(
                strict_deny,
                data_classification="public",
                provider="gemini-decision-2",
            ),
            {"allowed": False, "action": "deny", "reason": "MEDIA_EGRESS_DENIED"},
        )

        # Mode = ask
        ask_pol = {
            **default_user_policy(),
            "enabled": True,
            "media_egress": "ask",
            "cloud_providers_enabled": ["gemini-decision-2"],
        }
        self.assertEqual(
            check_media_egress(
                ask_pol,
                data_classification="internal-minimized",
                provider="gemini-decision-2",
            ),
            {
                "allowed": False,
                "action": "ask",
                "reason": "MEDIA_EGRESS_APPROVAL_REQUIRED",
            },
        )

        # Mode = allow_paid_cloud: enabled vs non-enabled provider
        partial_cloud = {
            **default_user_policy(),
            "enabled": True,
            "media_egress": "allow_paid_cloud",
            "cloud_providers_enabled": ["gemini-decision-2"],
        }
        self.assertEqual(
            check_media_egress(
                partial_cloud,
                data_classification="public",
                provider="gemini-decision-2",
            ),
            {"allowed": True, "action": "allow", "reason": "MEDIA_EGRESS_ALLOWED"},
        )
        self.assertEqual(
            check_media_egress(
                partial_cloud,
                data_classification="public",
                provider="openrouter",
            ),
            {"allowed": False, "action": "deny", "reason": "PROVIDER_ADAPTER_UNAVAILABLE"},
        )

    def test_text_only_cloud_egress_is_independent_of_media_egress(self) -> None:
        # 2.0.2: three engines (Gemini Decision 2, Jev, Laya). OpenRouter stays a v1-only route.
        self.assertEqual(V2_SUPPORTED_PROVIDERS, ("gemini-decision-2", "typesafe", "laya-mlx"))
        ask_gd2 = {
            **default_user_policy(),
            "enabled": True,
            "media_egress": "ask",
            "cloud_providers_enabled": ["gemini-decision-2"],
        }
        text_only = check_media_egress(
            ask_gd2,
            data_classification="internal-minimized",
            provider="gemini-decision-2",
            media_present=False,
        )
        self.assertEqual(
            text_only,
            {"allowed": True, "action": "allow", "reason": "CLOUD_EGRESS_ALLOWED"},
        )
        self.assertEqual(
            check_cloud_egress(
                ask_gd2, data_classification="internal-minimized", provider="gemini-decision-2"
            ),
            text_only,
        )
        with_media = check_media_egress(
            ask_gd2,
            data_classification="internal-minimized",
            provider="gemini-decision-2",
            media_present=True,
        )
        self.assertEqual(with_media["action"], "ask")
        self.assertEqual(with_media["reason"], "MEDIA_EGRESS_APPROVAL_REQUIRED")

        # Restricted and invalid classifications stop before any provider logic.
        self.assertEqual(
            check_cloud_egress(ask_gd2, data_classification="restricted", provider="gemini-decision-2")["reason"],
            "ABSTAIN_RESTRICTED_CLOUD_BLOCKED",
        )
        self.assertEqual(
            check_cloud_egress(ask_gd2, data_classification="secret", provider="gemini-decision-2")["reason"],
            "ABSTAIN_INVALID_DATA_CLASSIFICATION",
        )
        # Enabled provider without a v2 adapter is refused; a disabled one is refused.
        self.assertEqual(
            check_cloud_egress(
                {**ask_gd2, "cloud_providers_enabled": ["openrouter"]},
                data_classification="public",
                provider="openrouter",
            )["reason"],
            "PROVIDER_ADAPTER_UNAVAILABLE",
        )
        self.assertEqual(
            check_cloud_egress(
                {**ask_gd2, "cloud_providers_enabled": []},
                data_classification="public",
                provider="gemini-decision-2",
            )["reason"],
            "PROVIDER_NOT_ENABLED",
        )

    def test_v1_grant_never_silently_enables_gemini_decision_2(self) -> None:
        raw_grant = {"schema_version": 1, "provider": "typesafe", "mode": "maximum", "enabled": True}
        adapted = v1_grant_to_v2_policy(raw_grant)
        self.assertIs(adapted["_v1_grant_adapted"], True)
        self.assertEqual(adapted["_v1_provider"], "typesafe")
        self.assertEqual(adapted["cloud_providers_enabled"], ["typesafe"])
        self.assertEqual(adapted["media_egress"], "deny")
        self.assertEqual(adapted["monthly_cap_usd"], 3.0)
        self.assertEqual(adapted["soft_cap_ratio"], 0.80)
        self.assertEqual(adapted["default_data_classification"], "internal-minimized")
        expected = {
            "allowed": False,
            "action": "ask",
            "reason": "PROVIDER_NOT_APPROVED_FOR_FOLDER",
        }
        for policy in (adapted, raw_grant, {"provider": "typesafe", "mode": "maximum", "enabled": True}):
            for media_present in (False, True):
                self.assertEqual(
                    check_media_egress(
                        policy,
                        data_classification="internal-minimized",
                        provider="gemini-decision-2",
                        media_present=media_present,
                    ),
                    expected,
                )
            self.assertEqual(
                check_cloud_egress(
                    policy, data_classification="public", provider="gemini-decision-2"
                ),
                expected,
            )
        # The local provider stays allowed for restricted data even on a v1 grant.
        self.assertEqual(
            check_cloud_egress(raw_grant, data_classification="restricted", provider="laya-mlx")["reason"],
            "LOCAL_ONLY",
        )

    def test_v1_descendant_root_allowed_invariant_unchanged(self) -> None:
        self.assertFalse(descendant_root_allowed(Path.home()))
        self.assertFalse(descendant_root_allowed(Path("/")))
        self.assertFalse(descendant_root_allowed(Path("/Users")))
        self.assertFalse(descendant_root_allowed(Path("/tmp")))
        with tempfile.TemporaryDirectory() as tmp:
            project_dir = Path(tmp) / "workspace_group" / "repo"
            project_dir.mkdir(parents=True, exist_ok=True)
            self.assertTrue(descendant_root_allowed(project_dir))


class AgyHookV2Tests(unittest.TestCase):
    def test_multi_turn_firing_mid_turn_suppression_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact_dir = root / "artifacts"
            ws_dir = root / "project"
            ws_dir.mkdir(parents=True, exist_ok=True)

            resolver = lambda _wp: {
                "scope": "user",
                "workspace": ws_dir,
                "policy": {
                    **default_user_policy(),
                    "enabled": True,
                    "default_data_classification": "restricted",
                    "media_egress": "ask",
                },
            }

            turn1 = {
                "conversationId": "conv-multi-turn-1",
                "invocationNum": 0,
                "initialNumSteps": 0,
                "lastUserInput": "fix the failing pytest in the retrieval module please",
                "workspacePaths": [str(ws_dir)],
                "artifactDirectoryPath": str(artifact_dir),
            }
            out1 = handle_pre_invocation(turn1, policy_resolver=resolver)
            self.assertEqual(set(out1.keys()), {"injectSteps"})
            self.assertEqual(len(out1["injectSteps"]), 1)
            step1 = out1["injectSteps"][0]
            self.assertEqual(set(step1.keys()), {"systemMessage"})
            self.assertIsInstance(step1["systemMessage"], dict)
            msg1 = step1["systemMessage"]["systemMessage"]
            self.assertLessEqual(len(msg1), 450)
            self.assertIn("scope=user", msg1)
            self.assertIn("advisory", msg1.lower())
            self.assertIn("native permissions", msg1.lower())

            # Scratch state file persisted automatically under artifactDirectoryPath/scratch
            state_file = artifact_dir / "scratch" / STATE_FILENAME
            self.assertTrue(state_file.is_file())

            # Duplicate (conversationId, initialNumSteps, promptHash) is deduped -> {}
            dup1 = handle_pre_invocation(turn1, policy_resolver=resolver)
            self.assertEqual(dup1, {})

            # Mid-turn tool-call loops (invocationNum > 0) return {}
            mid_turn = {**turn1, "invocationNum": 1, "initialNumSteps": 4}
            self.assertEqual(handle_pre_invocation(mid_turn, policy_resolver=resolver), {})
            self.assertEqual(
                handle_pre_invocation({**turn1, "invocationNum": 2, "initialNumSteps": 7}, policy_resolver=resolver),
                {},
            )

            # Turn 2 start (invocationNum == 0, new initialNumSteps == 10) FIRES cleanly
            turn2 = {
                **turn1,
                "invocationNum": 0,
                "initialNumSteps": 10,
                "lastUserInput": "make a reel from these clips and add captions",
            }
            out2 = handle_pre_invocation(turn2, policy_resolver=resolver)
            self.assertIn("injectSteps", out2)
            self.assertIn("systemMessage", out2["injectSteps"][0]["systemMessage"])

            # Duplicate Turn 2 is deduped
            self.assertEqual(handle_pre_invocation(turn2, policy_resolver=resolver), {})

            # Turn 3: same lane again (2.0.4, A10: the banner shows when the lane CHANGES) is silent
            turn3 = {**turn2, "initialNumSteps": 18}
            self.assertEqual(handle_pre_invocation(turn3, policy_resolver=resolver), {})
            # ... and a switch back to the first lane fires again
            turn4 = {**turn3, "initialNumSteps": 25,
                     "lastUserInput": "fix the failing pytest in the retrieval module please"}
            self.assertIn("injectSteps", handle_pre_invocation(turn4, policy_resolver=resolver))

    def test_workspace_scope_and_graceful_diskless_or_disabled_fallback(self) -> None:
        ws_resolver = lambda _wp: {
            "scope": "exact",
            "workspace": Path("/tmp"),
            "policy": {
                "enabled": True,
                "data_classification": "internal-minimized",
                "provider": "typesafe",
            },
        }
        # No artifactDirectoryPath and no state_dir_override -> skips disk state gracefully
        event = {
            "conversationId": "conv-diskless",
            "invocationNum": 0,
            "initialNumSteps": 0,
            "workspacePaths": [],
            "lastUserInput": "fix the failing pytest in the retrieval module please",
        }
        with tempfile.TemporaryDirectory() as fake_home, mock.patch.object(
                Path, "home", classmethod(lambda cls: Path(fake_home))):
            res = handle_pre_invocation(event, policy_resolver=ws_resolver)
        msg = res["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("scope=workspace", msg)
        self.assertIn("provider=typesafe", msg)
        self.assertLessEqual(len(msg), 450)

        # Disabled, unenrolled, non-dict, or bool invocationNum all return {}
        self.assertEqual(
            handle_pre_invocation(
                event,
                policy_resolver=lambda _wp: {"scope": "user", "policy": {"enabled": False}},
            ),
            {},
        )
        self.assertEqual(
            handle_pre_invocation(
                event,
                policy_resolver=lambda _wp: (_ for _ in ()).throw(AutoError("WORKSPACE_NOT_ENROLLED")),
            ),
            {},
        )
        self.assertEqual(handle_pre_invocation("not-a-dict", policy_resolver=ws_resolver), {})
        self.assertEqual(
            handle_pre_invocation({**event, "invocationNum": False}, policy_resolver=ws_resolver),
            {},
        )

    def test_state_dir_override_and_main_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_base = root / "policy_state"
            hook_state = root / "hook_scratch"
            up = default_user_policy()
            up["enabled"] = True
            save_user_policy(up, state_base)

            event = {
                "conversationId": "conv-override",
                "invocationNum": 0,
                "initialNumSteps": 3,
                "promptHash": "hash-a",
                "lastUserInput": "fix the failing pytest in the retrieval module please",
            }
            first = handle_pre_invocation(
                event,
                policy_resolver=lambda wp: resolve_effective_policy(wp, base=state_base),
                state_dir_override=hook_state,
            )
            self.assertIn("injectSteps", first)
            second = handle_pre_invocation(
                event,
                policy_resolver=lambda wp: resolve_effective_policy(wp, base=state_base),
                state_dir_override=hook_state,
            )
            self.assertEqual(second, {})

            # Test main() stdin -> stdout JSON contract
            raw_in = json.dumps({"invocationNum": 1}).encode("utf-8")
            stdout_buf = io.StringIO()
            with mock.patch.object(sys, "stdin", mock.Mock(buffer=io.BytesIO(raw_in))), mock.patch.object(
                sys, "stdout", stdout_buf
            ):
                agy_hook_v2.main()
            self.assertEqual(json.loads(stdout_buf.getvalue()), {})

    def test_session_start_and_pending_cue_in_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scratch = root / "scratch"
            user_resolver = lambda _wp: {
                "scope": "user",
                "policy": {
                    **default_user_policy(),
                    "enabled": True,
                    "default_data_classification": "public",
                    "cloud_providers_enabled": ["gemini-decision-2"],
                },
            }
            ws_resolver = lambda _wp: {
                "scope": "exact",
                "policy": {
                    "enabled": True,
                    "data_classification": "internal-minimized",
                    "provider": "typesafe",
                },
            }
            # Non-dict, disabled, and raising resolvers stay silent
            self.assertEqual(agy_hook_v2.handle_session_start("bad", policy_resolver=user_resolver), {})
            self.assertEqual(
                agy_hook_v2.handle_session_start({}, policy_resolver=lambda _wp: {"scope": "user", "policy": {"enabled": False}}),
                {},
            )
            self.assertEqual(
                agy_hook_v2.handle_session_start({}, policy_resolver=lambda _wp: (_ for _ in ()).throw(AutoError("WORKSPACE_NOT_ENROLLED"))),
                {},
            )
            # User-scope and workspace-scope SessionStart emit compact advisory systemMessage
            out_u = agy_hook_v2.handle_session_start({"workspacePaths": [str(root)]}, policy_resolver=user_resolver)
            msg_u = out_u["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("gemini-decision-2", msg_u)
            self.assertIn("decide_route", msg_u)
            out_w = agy_hook_v2.handle_session_start({"workspacePaths": [str(root)]}, policy_resolver=ws_resolver)
            msg_w = out_w["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("scope=workspace", msg_w)
            self.assertIn("provider=typesafe", msg_w)

            # Write and consume pending LoopWatch cue in-process
            ev = {"conversationId": "inproc-cue", "invocationNum": 1, "workspacePaths": [str(root)]}
            agy_hook_v2.write_pending_cue(ev, "   ", state_dir_override=scratch)
            self.assertEqual(agy_hook_v2.consume_pending_cue(ev, state_dir_override=scratch), "")
            agy_hook_v2.write_pending_cue(ev, "<DECISION_GATE> check loop </DECISION_GATE>", state_dir_override=scratch)
            flushed = agy_hook_v2.handle_pre_invocation(ev, policy_resolver=user_resolver, state_dir_override=scratch)
            self.assertEqual(set(flushed.keys()), {"injectSteps"})
            self.assertIn("DECISION_GATE", flushed["injectSteps"][0]["systemMessage"]["systemMessage"])
            # Consumed once -> empty on second call
            self.assertEqual(
                agy_hook_v2.handle_pre_invocation(ev, policy_resolver=user_resolver, state_dir_override=scratch),
                {},
            )

    def test_hook_source_zero_forbidden_pretool_or_ephemeral_tokens(self) -> None:
        hook_file = Path(agy_hook_v2.__file__).resolve()
        source = hook_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(hook_file))

        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        string_consts = {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }

        forbidden_identifiers = {
            "PreToolUse",
            "decision",
            "permissionOverrides",
            "permissionDecision",
            "ephemeralMessage",
            "force_ask",
            "toolCall",
            "overwrite",
            "overwriteResult",
        }
        self.assertTrue(
            forbidden_identifiers.isdisjoint(names | attrs),
            sorted((names | attrs) & forbidden_identifiers),
        )
        for token in (
            "PreToolUse",
            "permissionOverrides",
            "permissionDecision",
            "ephemeralMessage",
            "force_ask",
            "overwriteResult",
        ):
            self.assertNotIn(token, source)
            self.assertTrue(all(token not in literal for literal in string_consts))
        self.assertNotIn("decision", string_consts)
        self.assertIn("systemMessage", string_consts)
        self.assertIn("injectSteps", string_consts)


if __name__ == "__main__":
    unittest.main()
