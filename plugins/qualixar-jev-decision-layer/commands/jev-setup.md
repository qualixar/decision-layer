---
description: Open the private local setup wizard to enrol this workspace for Jev decisions
argument-hint: '[workspace path, defaults to the current directory]'
allowed-tools: Bash(pwd), AskUserQuestion
---

Enrol or configure Qualixar Decision Layer v2 using the private local Decision Console (`qdecide ui --route /v2/policy` or `/decide-setup`).

Arguments: `$ARGUMENTS`

1. Check current status with `qdecide doctor` (or `jev_auto_status` under `legacy` profile).
2. Open the local browser Decision Console (`qdecide ui`) so the user can configure user-global scope, separate text and media egress, monthly cap, and Keychain credentials. Never ask for a provider key in chat and never instruct the user to hand-edit JSON files.
3. For workspace-specific v1 grants under `legacy` profile, `jev_setup` remains available and links directly to `/v2/policy`.
