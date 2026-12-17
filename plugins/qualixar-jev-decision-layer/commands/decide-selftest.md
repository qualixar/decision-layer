---
description: Replay the shipped synthetic fixtures through the local gate — offline, no provider call, no key
argument-hint: '[recipe id and variant, e.g. qualixar.patch-review adversarial]'
---

Check the Qualixar Decision Layer gates without spending anything.

Arguments: `$ARGUMENTS`

Run `${CLAUDE_PLUGIN_ROOT}/scripts/qdecide selftest` for the v2 layer: it verifies the built-in `adl.recipe.v2` recipes, the Clopper-Pearson checks and the SkillSight smoke test, and returns `ok` with counts. Then run `${CLAUDE_PLUGIN_ROOT}/scripts/jev selftest` for the legacy recipe catalog: it replays every shipped fixture (three per recipe: nominal, uncertain and adversarial) and returns `all_passed` with counts. Given a recipe id and optionally a variant, pass them to `jev selftest --recipe <id> --variant <variant>` to replay that single case and show expected against observed. The MCP tool `jev_recipe_selftest` exists only under `DECISION_LAYER_MCP_PROFILE=legacy`.

This is fully offline: no provider is contacted, no key is used, and the workspace does not need to be enrolled. Run it when adopting the layer, or when a live gate result looks wrong and you need to know whether the gate itself is sound.

Report what both return. If `ok` and `all_passed` are true, say so and give the counts. If any case failed, show its `expected` and `observed` blocks and the `reasons` — a failure means the shipped gate no longer matches its recorded contract, which is a defect in the layer, not in the caller's input.

**This is a contract check, not a benchmark.** The fixtures are hand-authored synthetic cases. Never present a passing run as evidence of the Decision Layer's accuracy, or as a measured token, cost or time saving.
