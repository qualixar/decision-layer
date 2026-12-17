---
description: Ask Jev to pick one option from a closed candidate list, with a confidence score
argument-hint: '<what you are choosing between, or the task to route>'
allowed-tools: Bash(pwd), Read, Glob, Grep
---

Use `decide_route` (default v2 MCP tool; `jev_route` under `legacy` profile) to choose among a closed list of candidates.

Arguments: `$ARGUMENTS`

1. Build a candidate list of entries `{"id": ..., "description": ...}` (with optional `required_args`).
2. Call `decide_route` on the `qualixar-jev` MCP server with `need`, `candidates`, and `workspace_path` (plus `provided_args` if known).
3. If `decide_route` returns `ASK_HUMAN`, `MUST_ASK`, or `SHORTLIST`, surface the returned `approval_url` (or open `/decide-approvals`) so the user decides in the local Decision Console, then re-call with `approval_id`.
4. All outputs are strictly advisory (`execution_authorized: false`). Uncertified routing cells are capped to `SHORTLIST`.

Reading the answer:

- **Gate on the confidence, not on the top probability.** They are different signals; a 0.85 probability with 0.55 confidence is not a confident answer.
- `status: ABSTAIN_UNKNOWN` (with `candidate_id` null), a low confidence, or a provider error is a **handoff to your own judgment** — not a reason to guess, and not a reason to retry in a loop. `ROUTE_CANDIDATES_INVALID` means the candidate shape is wrong: fix it once, do not resend it unchanged.
- The result is **advisory**. It never authorises running anything. Decide and act as you normally would, using it as evidence.

State the recommendation, its confidence, the receipt ID, and what you are going to do — including when you are overriding it.
