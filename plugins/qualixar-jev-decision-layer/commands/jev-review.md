---
description: Triage a diff with Jev to suggest review focus and risk areas
argument-hint: '[base ref, defaults to the unstaged working tree]'
allowed-tools: Bash(git diff:*), Bash(git status:*), Bash(pwd), Read
---

Use `decide_run` with recipe `engineering.diff-blast-and-test-selector` (or `jev_review_diff` under `legacy` profile) to triage diff blast radius and test focus.

Arguments: `$ARGUMENTS`

1. Collect the diff (`git diff $ARGUMENTS`).
2. Call `decide_run` with `recipe: "engineering.diff-blast-and-test-selector"`, `input: <diff>`, and `workspace_path`. Use `decide_route` if you need to select among candidate review tools.
3. **Advisory only (`execution_authorized: false`).** Run the relevant tests and independent review yourself.
