---
name: decision-layer-guide
description: Set up or upgrade Qualixar Decision Layer, or use bounded task, tool, skill, recipe, review, and context decisions; automatic prompt guidance is separately consented and selective.
---

# Qualixar Decision Layer v2.0

This independent Qualixar integration adds calibrated, advisory decision control alongside your coding model. By default the MCP server exposes three lean tools:

- **`decide_route`** — Stage 0 SkillSight + Stage 1 Frozen 16Q routing across candidate tools or skills (`DISPATCH`, `MUST_ASK`, `SHORTLIST`, or `ABSTAIN`). Omit `candidates` to auto-discover top matching local skills from your installed skill library.
- **`decide_run`** — Run one built-in (55 recipes: 32 gates and 23 suggestions, including front-door `engineering.request-intake-router`, `engineering.systems-language-router`, and `media.3d-render-engine-router`) or user-overlay `adl.recipe.v2` decision recipe with egress gating, Kleene K3 rules, nano-dollar spend ledger, and SHA-256 receipts.
- **`decide_record`** — Record an attested ground-truth outcome (`human_ui` from the Decision Console or broker-observed `deterministic_test`).

Legacy `jev_*` tools remain available only when `DECISION_LAYER_MCP_PROFILE=legacy` is explicitly enabled.

1. Open the local Decision Console (`qdecide ui` or `/decide-setup`) to enable user-global policy, store your Gemini Decision 2 key in macOS Keychain, configure separate text and media egress rules, or approve pending requests (`/decide-approvals`). Never ask for a provider key in chat and never instruct the user to hand-edit policy JSON files.
2. When `decide_route` or `decide_run` returns `status: "ASK_HUMAN"` (or `MUST_ASK` / `SHORTLIST`) with an `approval_id` and `approval_url`, present the local Decision Console link (or host elicitation picker) so the human can approve once, approve always for that folder and provider, supply missing arguments, or pick a candidate. Re-call the tool with the returned `approval_id` after human approval.
3. Under `data_classification: "restricted"`, decisions stay strictly local on the shared warm Laya-MLX UDS worker (`qdecide laya status`) and never leave the machine. If local capacity (>512 tokens or media) is exceeded, the broker abstains with `ABSTAIN_LOCAL_CAPACITY`.
4. All decisions are strictly advisory (`execution_authorized: false`). Uncertified cells are capped to `SHORTLIST` or `verify` until certified in the Calibration Studio (`/v2/calibration`).
5. Use `qdecide doctor`, `qdecide status`, `qdecide catalog`, `qdecide calibrate --dry-run`, and `qdecide canary run` from the CLI for diagnostics and dry runs. Never bypass native host permissions or completion checks.
