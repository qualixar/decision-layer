---
description: Open the local loopback Decision Console pending approvals queue to approve egress, MUST_ASK arguments, or SHORTLIST choices
argument-hint: '[optional approval_id]'
allowed-tools: Bash(pwd)
---

Open the local Decision Console approvals queue (`qdecide ui --route /v2/approvals`).

- Pending egress asks, `MUST_ASK` missing-argument forms, and `SHORTLIST` candidate pickers are signed by the human in the local loopback console with a single-use HMAC bound to the exact request digest.
- Once approved, re-call `decide_route` or `decide_run` with the returned `approval_id`.
- No tool argument can self-grant approval.
