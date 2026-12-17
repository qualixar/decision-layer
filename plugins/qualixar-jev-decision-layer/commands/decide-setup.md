---
description: Open the local loopback Decision Console to configure v2 policy, Keychain keys, media egress, overlays, and legacy grant retirement
argument-hint: '[route: /v2/policy | /v2/keys | /v2/calibration | /v2/ledger | /v2/overlays | /v2/legacy]'
allowed-tools: Bash(pwd)
---

Open the local Qualixar Decision Console in the user's browser (`qdecide ui --route ${ARGUMENTS:-/v2/policy}`).

- Configure user-global policy, separate text and media egress, monthly spend cap, deny/allow paths, and Gemini Decision 2 Keychain credentials strictly through the local browser console.
- Never ask for API keys in chat and never tell the user to hand-edit JSON files.
- Use `decide_route`, `decide_run`, and `decide_record` for advisory decisions after setup.
