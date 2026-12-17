---
description: List the 53 built-in decision recipes (gates and suggestions), or run one against an input
argument-hint: '[recipe id and input, or blank to list all]'
allowed-tools: Bash(pwd), Read
---

Work with Qualixar Decision Layer v2 recipes (`decide_run`) and inspect available packs offline via `qdecide catalog`.

Arguments: `$ARGUMENTS`

- **No arguments** — run `qdecide catalog` to list the built-in `adl.recipe.v2` recipes (each marked `gate` or `suggestion`) and any user overlay packs.
- **A recipe id plus input** — call `decide_run` with `recipe`, `input`, optional `files`, and `workspace_path`. If `decide_run` returns `ASK_HUMAN`, direct the user to the local Decision Console `approval_url` (never edit JSON manually) and re-call with `approval_id`.

For open candidate routing, use `decide_route`. Every decision is strictly advisory (`execution_authorized: false`) and uncertified recipes cap release actions to `verify`.
