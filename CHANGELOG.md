# Changelog

All notable changes to this project are recorded here. This project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.1.0] - 2027-01-02

### Added
- **55 built-in recipes (`32` gates and `23` suggestions):** added two rule-based `adl.recipe.v2` suggestion routers with negative-canary vetoes and green interactive envelopes:
  - `engineering.systems-language-router` — advises bounded implementation-language routing across `rust_production`, `blood_deterministic_tool_or_film`, and `python_or_ts_app`, restraining tasks that touch cryptography, TLS, secrets, or an existing shipped daemon to Rust.
  - `media.3d-render-engine-router` — advises local render-engine selection across live timeline video editors, interactive Three.js WebGL, Bloodshot Apple Silicon MetalRT procedural path tracing, headless Blender, and 2D HyperFrames HTML/GSAP.

## [2.0.10] - 2026-12-31

### Fixed
- **Antigravity MCP server loading (`mcp.json` + `mcp_config.json`).** Under Antigravity's Agent Plugins 1.0.0 loader, `mcp.json` skipped `"qualixar-jev"` (`mcpServers 0`) because `"type": "stdio"` was missing. Added `"type": "stdio"` to `mcp.json` (and `tools/host_mcp/codex.json` for Codex parity) and shipped `mcp_config.json` using Antigravity's documented `${PLUGIN_ROOT}` args expansion so both Agent Plugins and native Antigravity plugin modes mount `decide_route`, `decide_run`, and `decide_record` cleanly. Added `agy plugin validate` regression coverage to `tests/test_agy_launcher.py`.
- **Antigravity hook schema & strict protojson wire contract (`hooks.json`, `agy_hook.py`, `agy_hook_v2.py`).** Replaced the malformed flat `PreToolUse` entry in `hooks.json` with properly grouped `PostToolUse` (`{"matcher": ".*", "hooks": [...]}`), `SessionStart`, `PreInvocation`, and `Stop` — matching Claude Code and Codex parity with zero `PreToolUse` surface. `PostToolUse` and `Stop` now observe Tier-0 LoopWatch, persist any triggered advisory cue atomically (`0600`), and emit `{}` (never invalid `injectSteps` or `loop_watch` keys). The next `PreInvocation` (including mid-turn `invocationNum > 0`) flushes the cue via valid `injectSteps` only. `Stop` honours `continuationActive`.
- **Antigravity native `PostToolUse` payload parsing (`loop_watch.py`).** `WatchEvent.from_mapping` now unpacks Antigravity's `toolCall` (`name`, `args`), `hookEventName`, and `stepIdx`, and infers `exit_code = 0` for clean `PostToolUse` `run_command` executions so passing test runs clear unverified code edits and T0-8 `UNPROVEN_DONE_ON_STOP` fires accurately.
- **FFmpeg 9.x `drawbox` compatibility (`media_harness.py`).** Replaced the unsupported time-variable `x='100+...*t'` expression in `generate_glitch_clip` with constant `x=100` so synthetic media-smoke clips build cleanly on FFmpeg 9.1+ as well as earlier releases.

### Added
- **Antigravity `SessionStart` v2 banner & plugin icon.** `SessionStart` announces active Decision Layer v2 policy (`decide_route`, `decide_run`, `decide_record`) once per conversation (respecting revoked/refused folders), while `PreInvocation` preserves A10 lane-change precision. Added `"logo": "assets/jev-mark.svg"` to `plugin.json`.

## [2.0.9] - 2026-12-30

### Fixed
- **Sweep recipes now send the file you attach.** `decide_run` with a sweep recipe, such as `media.temporal-defect-sweep`, dropped the attached video or picture and still answered `DECIDED`. The answer was about the text alone. Treat any earlier result of a sweep that had a file attached as not checked, and run it again. A sweep with a file now takes the same path as every other recipe: file checks, masking, price reservation, your media policy and approvals.
- **A sweep that needs a file refuses to answer without one** (`ABSTAIN_MEDIA_REQUIRED`), and `media.temporal-defect-sweep` refuses a file that is not a video.
- **Time windows follow the length of the video.** The defect sweep always asked about 0 to 60 seconds, so a short clip was asked about seconds it did not have and a long video was not checked past its first minute.

### Added
- Sweep results report `media_files_sent`, so you can see whether the model received a file.

## [2.0.8] - 2026-12-29

### Fixed
- **Antigravity hook now falls back to your user-wide policy when a 1.x folder grant expires.** `2.0.7` fixed expired folder approvals for the MCP tools and `jev doctor`, but `jev_auto/agy_hook.py` still fell through to v2 only on `WORKSPACE_NOT_ENROLLED`, silencing the Antigravity PreInvocation advisory in folders with an expired 1.x grant. It now uses `expired_grant(path)` to fall through to `v2.agy_hook_v2.handle_pre_invocation` (preserving the expired grant's stricter classification), while revoked and refused folders stay off as before.
- **Antigravity `hookEventName` recognition.** `jev_auto/agy_hook.py` now recognises Antigravity's documented camelCase `hookEventName` alongside `eventName` and `hook_event_name` when routing advisory LoopWatch events, with zero permission decision keys.

## [2.0.7] - 2026-12-22

### Fixed
- **An expired folder approval no longer switches off your user-wide policy.** A 1.x folder approval that had run out made every decision tool answer `AUTO_DISABLED_OR_EXPIRED` in that folder, although the session note said the layer was active everywhere. The folder now uses the user-wide policy. The old approval's data classification still holds when it is stricter. A folder you revoked or refused, and everything inside it, stays off as before.
- `jev doctor` reports the user-wide policy for such a folder instead of asking you to approve it again.

## [2.0.6] - 2026-12-19

### Fixed
- **Helium context window.** Updated `jev_auto/v2/loop_watch.py` to treat Gemini Helium as a `512K` context window (matching Gemini Neon, verified against `https://antigravity.google/docs/models.md`), replacing the `200K` assumption in `2.0.5`.
- **GitHub Actions CI (`source-and-package`).** Installed `pytest==9.0.2` before `python3 -m unittest discover -s tests -q` in `.github/workflows/ci.yml` so `tests/v2` modules importing `pytest` run cleanly on fresh runners, guarded by `tests/test_ci_workflow_pytest.py`.

## [2.0.5] - 2026-12-18

The front-door gate now has a trained second signal. In 2.0.4 the gate was correct but nearly silent: on 662 labelled real prompts (131 conversations) the exemplar score for a prompt that has a lane (median 0.11) was almost the same as for chatter (0.10), so lane prompts were rarely named. Doubling the exemplars did not change that; the scorer was the limit.

### Added
- **Trained lane model (A6).** `jev_auto/v2/front_door_model.py` and `front_door_model.json`: a Naive Bayes and a softmax regression over words and word pairs. A lane is named only when both models pick the same real lane and their mean probability reaches `tau` (0.995). Five-fold cross-validation grouped by conversation (a model is scored on conversations it never saw): 41 emits, 37 correct, precision 0.90 [0.77, 0.96], coverage 0.12 of the lane prompts. The 2.0.4 gate named a wrong lane on 69% of its emits at 100% coverage (49 emits, precision 0.31) before its rewrite; the exemplar rule is kept and still decides first.
- **Repeatable training.** `python3 tools/train_front_door.py --labels <labelled.jsonl> --seed 7 [--write]`. The labels stay private (git-ignored); the script prints no prompt text.
- **Privacy of the model file.** It holds numbers for single words and word pairs seen in at least two conversations. Paths, URLs, e-mail addresses, digits, personal and internal names, model codenames and profanity never become features; profanity counts as one category feature (`expletive`), because a swearing prompt is chat.

### Changed
- **Helium.** The loop watch treats the Helium model as Sonnet-class (200K context window), so the context warning fires at the right point. Hydrogen keeps the default.

### Known limit
- Coverage is 12% at precision 0.90: most real prompts are mixed chat, and the gate stays silent on them by design. The YouTube analytics, memory and code lanes have 18, 18 and 13 labelled prompts; more labels move the coverage, so rerun the trainer when they grow.

## [2.0.4] - 2026-12-18

The front-door gate is rebuilt so a prompt is routed by what it asks now, not by keyword substrings. On a 64-prompt held-out set of real prompts the 2.0.3 gate fired on 49 and was right 31% of the time; the 2.0.4 gate stays silent unless one lane is clear (it fired on none of those 64: see Calibration).

### Fixed
- **A1/A2 Lane exemplars and a lane-level gate.** `jev_auto/v2/front_door.py` scores each lane by its best exemplar (SkillSight, 0.65 cosine + 0.35 keyword coverage) and compares distinct lanes, so near-copies of one lane cannot fake a margin. `tau` and `delta` live in `front_door_lanes.json`. `detect_front_door_intent` keeps its return shape and adds `score` and `margin`.
- **A3/A4 Clause weights and negation.** A past reference counts 0.3, an aside 0.5, an order or the first and last clause 1.0, any other clause 0.7; a negated clause counts 0. New `SkillSightIndex.shortlist_weighted`; one clause with weight 1.0 gives exactly the scores of `shortlist`.
- **A5 Clean before scoring.** Pasted blocks and code fences no longer decide the lane.
- **A7 Product names.** `slm`, `jev`, `claude`, `codex` and similar names are removed before scoring.
- **A9 No alphabetical fallback.** A request with no overlap now returns no candidates; finder hits under the finder's calibrated floor are dropped (`--min-norm` when the finder has it).
- **A10 Banner on a lane change.** The Antigravity hook shows the banner when a conversation's lane changes, not on every turn; no lane, no banner. State: the newest 200 conversations.
- **A11 Two copies.** `tests/test_front_door_copies.py` checks the Codex package carries byte-identical front-door files.

### Calibration (A6)
`tools/calibrate_front_door.py` on 314 labelled real prompts (labels by an LLM, human review pending; the file stays private and is not shipped). No `tau`/`delta` point reaches precision 0.90, with either lane aggregation (best exemplar, mean of the top two). The shipped `tau=0.40`, `delta=0.10` favour silence: on the 64-row test split the old gate fired on 49 prompts with precision 0.31 [0.20, 0.45]; the new gate fired on 0. Lanes with few labelled prompts: code_architecture 9, memory_research 9, youtube_analytics 12.

### Changed
- The Antigravity hook no longer shows a generic "Decision Layer active" banner on every conversation start; it shows the lane banner only.

## [2.0.3] - 2026-12-17

Local Laya sentinel reliability for restricted data, test-suite isolation, and enforced v2 module coverage floors. Cloud decision maths (`gemini-decision-2` and `typesafe`) and plugin/marketplace IDs are unchanged so existing installs upgrade without breakage.

### Fixed
- **Local Laya (`laya-mlx`) sentinel abstains on `restricted` recipes.** ModernBERT-large uses `T = 1.9834` logit softening on `noul` questions and cannot negate random 6-character hex strings (`CHECK CODE: ...`), causing `0/50` text recipes to pass local sentinels. `compile_frozen_pack` now supports `sentinel_mode="local_semantic"` automatically when running on `laya-mlx`, using a dynamic mutually-exclusive natural-language entailment pool with temperature-equivalent thresholds (`pos >= 0.80`, `neg <= 0.15`, corresponding to raw logits `+2.75 / -3.44`) and isolated `shape_sha256` calibration cells. Cloud engines (`gemini-decision-2` and `typesafe`) keep the exact hex `CHECK CODE` sentinel and strict `0.90 / 0.10` thresholds untouched.
- **Test-suite Keychain isolation.** `tests/v2/test_ledger_invariants.py` (`test_probe_e_pre_send_missing_key_refunds_to_zero`) now disables macOS Keychain lookup during the missing-key check instead of reading a developer's real Keychain entry.
- **False-positive version-parity flag on receipt schema version.** `jev_auto/v2/mcp_v2.py` now imports `ROUTER_VERSION` from `jev_auto/v2/router.py` for `router.human_selection` receipts instead of hardcoding `"2.0.0"`, keeping `ServerReportsItsOwnVersion` clean across releases.
- **Deterministic calibration split test.** `tests/v2/test_wave5_reaudit_fixes.py` now pins `now=` on every seeded receipt and outcome in the hash chain, removing the ~1-in-10 wall-clock flake in the 70/30 tune/cert split.
- **State-directory isolation and v2 coverage floors.** Isolated tests that wrote outside their temporary state roots and recorded line-coverage floors for all `jev_auto/v2/*` modules in `coverage-floor.json` so `tools/coverage_gate.py --check` passes cleanly.

## [2.0.2] - 2026-12-17

One product, one catalog, three decision engines. The decision maths, calibration and thresholds are unchanged.

### Added
- **Three decision engines.** Gemini Decision 2 (the default), Jev (TypeSafe System One, pinned to the long-term-support model `jev-1.16.0`, text only) and Laya (on your Mac). Setup asks which engine to use; the policy stores `default_engine` and `cascade_escalation_engine`, so you also choose which cloud engine takes over when Laya is unsure. Restricted data still goes to Laya only and media still goes to Gemini Decision 2. Each engine is billed at its own rate in the spend ledger and has its own calibration track record.
- **Decision Console engine controls.** A "Decision engine" card, a "When Laya is unsure, ask" choice, "Engines allowed to run", a first-run prompt until you have saved an engine, and a key slot for each engine.
- **53 built-in recipes in one catalog** (32 gates and 21 suggestions). Sixteen new gates cover engineering (injection triage, patch review, failure triage, retry decision, dependency and security review, acceptance check), docs (documentation drift), research (context sieve, citation and source check, summary faithfulness, next-evidence ranking), memory admission and content (publication gate, translation fidelity, comment moderation, repurpose and freshness). Each ships with a normal, an unsure and an adversarial test case. Twenty-one 1.x recipes became suggestions: they route, rank or triage and can never recommend a high-impact action.
- **A veto on every rule-based recipe.** A canary question (`q_canary_neg`) at 0.15 or higher forces an abstain. `tools/recipe_contract_v2.py` refuses a recipe without it. The one exception is `slm.answer-sufficiency`, whose calibration is keyed to its original shape.
- **Private-recipe leak guard.** A test fails the build if a private overlay recipe or pack name appears anywhere in the repository.

### Changed
- **Commands and skills are named for the product.** `/decide-status`, `/decide-route`, `/decide-recipes`, `/decide-review`, `/decide-selftest` and `/decide-vscode` replace the `/jev-*` commands, and `/jev-setup` is gone: `/decide-setup` covers every folder with one policy. The skills are now `decision-layer-guide`, `decision-recipes` and `decision-browser-choice`. Agent-facing hook messages say "Decision Layer"; "Jev" names only the TypeSafe engine. The plugin identifier, MCP server name, marketplace name, `jev` alias and state folders are unchanged.
- `qdecide status` and `qdecide doctor` report your user-wide policy, and no longer ask you to approve a folder the policy already covers.
- The README, getting-started guide, hosts guide and use-case docs describe the user-wide policy and the engine choice instead of the per-folder approval flow. The 165 synthetic fixtures of the 1.x catalog remain available under the `legacy` profile.

### Fixed
- **False gate cues in Claude Code.** A completed Claude Code Bash result carries no exit code, so a passing test run was never counted. The loop watch now recognises it, and `node --test`, `tox`, `nox` and `ci-gate` as verification, and a clean run clears the "publish without a fresh receipt" cue.
- **"Rewritten back and forth" cue.** It now fires only on a real revert (A to B to A), not on distinct sequential edits to one file.
- **Comment moderation.** An unsure answer can no longer trigger a public report of a commenter; it hides the comment and leaves reporting to you.

## [2.0.1] - 2026-12-17

### Added
- **Front-door request intake router (`engineering.request-intake-router`)**: brings built-in starter recipes to 16 (13 single-shot + 3 sweeps) so incoming tasks are classified cleanly across deployment, coding, research, video/media, analytics, publishing, and memory workflows before choosing tools or gates.
- **Automatic local skill discovery on `decide_route`**: omitting `candidates` on `decide_route` (or `qdecide route --need ...`) now discovers up to 25 top-matching local skills from an installed skill finder or standard skill directories and feeds them directly into Stage 0 SkillSight + Stage 1 Frozen 16Q.
- **Global v2 hook parity across all four harnesses**: Antigravity, Claude Code, Codex, and Hermes hooks now honor global `scope=user` policy across every folder and emit fast zero-network front-door workflow hints.

### Fixed
- Allow `$HOME` workspaces under `scope=user` global policy when an MCP host launches without advertising `roots/list` (still enforcing `deny_paths`, `allow_paths`, and explicit `allowed_roots` confinement).

## [2.0.0] - 2026-12-17

Jev Decision Layer is now **Qualixar Decision Layer**. It works with Gemini Decision 2, Local Laya, and TypeSafe Jev. Existing approvals, Keychain items and local state are read in place, so nothing needs to be re-approved.

### Added

- **A second runtime for `adl.recipe.v2`**, written in the Python standard library only. Recipes compose with Kleene three-valued logic and tail-mass `score_tail_ge` thresholds, so more doubt can only make a result more cautious. Packets have a frozen shape (`shape_sha256`, padded slots, reversed-order twin questions, a `zz_sink` option and two dynamic `CHECK CODE` sentinels), with offline multi-item pack support up to 100 questions (plus 2 sentinels) in a single HTTP request.
- **Loopback Decision Console UI (`qdecide ui`, `/v2/*`).** Private local web UI for user policy, macOS Keychain keys (`ai.qualixar.adl.gemini-decision-2`), single-use HMAC approvals (`/v2/approvals`), calibration and pooled isotonic previews (`/v2/calibration`), spend ledger and latch recovery (`/v2/ledger`), overlay validation (`/v2/overlays`), legacy grant retirement (`/v2/legacy`), and receipt chain verification (`/v2/receipts`). Supports MCP elicitation and `ui://qualixar-decision/approval/<id>` widgets with `approval_url` fallback.
- **Real-time routing.** A local SkillSight shortlist (`arXiv:2607.18785v3`), a frozen 16-question router (`decide_route`) that returns `DISPATCH`, `MUST_ASK`, `SHORTLIST` or `ABSTAIN` (capped by calibration status), and deterministic TRACEPROBE loop-watch predicates wired into Antigravity `PreInvocation` and Claude Code `PostToolUse` / `Stop` hooks.
- **A shared warm Laya worker** on a private Unix domain socket (`laya-uds/laya-v2.sock`, `0700` folder, `0600` socket, `getpeereid` user check) shared with SuperLocalMemory, with load-time model hashing, a per-call file-identity check, a 128 MB MLX cache cap, ten-minute idle eviction, and an optional LaunchAgent. A `restricted` request that does not fit returns `ABSTAIN_LOCAL_CAPACITY`.
- **A lean MCP surface.** `launch-jev` and `qdecide mcp` serve three tools by default: `decide_route`, `decide_run` (supporting local files, `media_uri`, and `approval_id`) and `decide_record`.
- **A `qdecide` command** with `doctor`, `catalog`, `overlays`, `status`, `policy`, `selftest`, `route`, `run`, `record`, `calibrate --dry-run`, `canary run`, `laya serve|stop|status`, and `ui`. Deliberately omits CLI `approve` and `promote` commands so consent and certification stay UI-only. `jev` remains as an alias.
- **16 generic starter recipes** in `recipes_v2/`: six for engineering (`request-intake-router`, `uncertainty-and-loop-breaker`, `claim-evidence-check`, `diff-blast-and-test-selector`, `ship-readiness-gate`, `policy-sweep`), four for media (`reel-qa`, `longform-qa`, `temporal-defect-sweep`, `thumbnail-ab-selector`), four for analytics (`retention-cliff-diagnoser`, `packaging-and-topic-scorer`, `comment-demand-miner`, `next-action-router`), one for docs (`claim-sweep`), and one for memory sufficiency (`slm.answer-sufficiency`). All ship as `SPECIFICATION_NOT_MODEL_EVALUATED`.
- **Automatic local skill discovery & v2 global hooks**: `decide_route` can auto-discover local skills (from an installed skill finder or standard skill directories) when `candidates` is omitted, and Antigravity, Claude Code, Codex, and Hermes hooks honor global `scope=user` policy with zero-network front-door workflow hints.
- **Media, PDF, and analytics pre/post gates** wired through `pack_glue.py`: dual-rate native video split (8 fps for the first three seconds, 1 fps for the rest), 3x upscaled OCR screen over every frame the model sees (catching directive text down to 5 px), FFmpeg audio DSP facts, polarity-twin audio judging, declarative local measurement producers (`ffmpeg_color_fraction`, `ffmpeg_ssim_to_reference`, `image_dimensions`), PDF document parts (defaulting `processing` off, optional `page_options` `page_image`/`page_text` and `page_range`), streaming resumable Files API upload over 100 MB with automatic post-call DELETE cleanup, organic traffic filtering, analytics sample floors, Empirical Bayes shrinkage, Watch-Time Share power gate, and Sybil-resistant comment scoring.
- **A user-level policy** (`scope: "user"`) that ships off, `restricted`, and separate cloud text vs. `media_egress` (`ask` default) gates, with a `$3.00/mo` default cap, allowed/denied paths, and a default secret-file deny floor.
- **User overlay packs.** Validated `adl.recipe.v2` JSON files (`0600` inside `0700`, owner-checked) in `~/.config/qualixar-decision-layer/packs/` add your own recipes without shadowing a built-in one; malformed sibling files are quarantined without blocking valid packs. See [User overlay packs](docs/USER_OVERLAYS.md).
- **A spend ledger** (SQLite write-ahead log, integer nano-dollars, modality-aware reservation before each paid call, clean `refunded_pre_send` on pre-send errors, `UNDER_RESERVATION` latch, stale reservation sweeper, and per-modality `T_reserve / T_billed` reservation honesty telemetry) and **hash-chained receipts** that carry `"execution_authorized": false`.
- **A counterfactual provenance gate** that composes a trusted-only counterfactual call (separately ledgered) for high-impact actions and quarantines to `verify` / `ask_user` (`PROVENANCE_FLIP_QUARANTINE`) on any action flip or `>= 0.20` probability shift.
- **Calibration lifecycle and drift canary.** Deterministic 70/30 tune/cert split, Learn-Then-Test threshold selection, pooled isotonic recalibration with centered question shifts, Clopper-Pearson and Empirical Bernstein + Holm–Bonferroni bounds, HMAC-attested outcome labels (no self-labeling), and a weekly `N=30` drift canary (`qdecide canary run`).

### Changed

- The repository moved from `qualixar/jev-decision-layer` to `qualixar/decision-layer`. GitHub redirects the old address permanently.
- The default MCP profile now offers the three v2 tools. The 20 `jev_*` tools from 1.x stay available through 2.x as an opt-in `legacy` profile (`qdecide mcp --profile legacy` or `DECISION_LAYER_MCP_PROFILE=legacy`).
- Composition now runs inside the broker on complete answers. Version 1 compacted a long response before checking it, which could empty the answer.
- [Security and data handling](docs/SECURITY.md) has a new section on the v2 invariants, and the README describes the v2 runtime.

### Unchanged

- All 55 v1 recipes and 165 synthetic offline fixtures, and the v1 secret screen, consent flow, grants and receipts.
- The macOS Keychain service names and the state folder under `~/.local/state/qualixar-jev-decision-layer/`.
- Supported and verified on macOS; Linux experimental; Windows hosted runtime disabled.

## [1.0.15] — 2026-10-02

### Fixed

- Decisions sent through OpenRouter are no longer refused. OpenRouter names the dated version of the model that answered, and Jev treated that as a different model. A dated version of the requested model is now accepted, nothing else is, and the local receipt records which version answered.

## [1.0.14] — 2026-10-02

### Fixed

- On Linux, the setup and workbench commands exit as soon as they finish.

## [1.0.13] — 2026-10-01

### Added

- `jev laya-install` sets up and verifies local Laya on an Apple-Silicon Mac.
- Seventeen new recipes for content creators, managers and developers: 55 recipes and 165 synthetic offline examples in all.
- A guide to working with Jev, and a security page for IT reviewers.

### Changed

- Security and reliability hardening across consent, data screening and the local service. Upgrading is recommended.
- Hooks respond much faster, and parallel decisions no longer wait on one another.
- Codex, Antigravity and Hermes give the same exact tool arguments as Claude Code, and every tool states its inputs.
- Recipes were rewritten so every label is checkable, and every recipe fits local Laya.
- Launchers find Python 3.11 or later on `PATH`. Upgrade with `claude plugin update`.

### Unchanged

- Existing grants, tool names and required fields. Nothing needs to be re-approved.

## [1.0.12] — 2026-09-30

### Added

- **Jev says when an organization's Claude Code policy stops the plugin.** Managed settings can block plugin hooks (`allowManagedHooksOnly`), keep the plugin from loading (a marketplace allowlist or blocklist), turn it off (`enabledPlugins`), or leave its MCP server off an allowlist (`allowedMcpServers`). Before this, the plugin simply went quiet in Claude Code and nothing said why. `jev doctor` now adds a `claude_code_policy` check with status `NOTICE`, `jev_auto_status` adds a `claude_code_policy` field, and step 1 of the setup wizard shows a short notice. Each names the affected source, what it stops, and what an administrator or you can do. The check is read-only and reads only the documented managed sources. It returns fixed codes and advice and never repeats any other policy value. A plugin force-enabled in managed `enabledPlugins` is recognised as keeping its hooks, and a malformed allowlist is reported the way Claude Code enforces it: as an empty list.
- **An "Enterprise-managed Claude Code" section in the host guide.** It lists the managed settings an administrator can add to allow the Jev plugin, and a `CLAUDE.md` section that makes the Jev tools usable in the Claude desktop app in the meantime.

### Changed

- **`jev host-register --host claude-desktop` prints the quit-the-app reminder only after it actually changed the file.** A preview or an already-current entry no longer tells you to quit the app.

### Unchanged

- **Computers without such a policy see no difference.** `jev doctor`, `jev_auto_status` and the wizard produce the same output as 1.0.11, and a notice never changes the doctor's overall result or exit code. Hooks, consent, grants and routing are unchanged for every host. 20 MCP tools, 38 recipes, 114 synthetic offline fixtures. Supported and verified on macOS; Linux experimental; Windows hosted runtime disabled.

## [1.0.11] — 2026-09-30

### Changed

- **Claude Code guidance tells the model how to call Jev, and only what will work.** In an enrolled workspace the hook names the exact `workspace_path`, `data_classification` and `provider` the grant accepts, and warns that absolute home paths in content fields are rejected by the secret screen. It lists `jev_route`, `jev_typed_decide`, `jev_verify`, `jev_rerank`, `jev_review_diff` and `jev_recipe_try` only when the grant enables generic typed queries. Otherwise it says they will return `GENERIC_QUERY_NOT_ENROLLED` and points to the tools that do work. A folder covered by a parent grant is told which grant covers it.
- **Claude Code subagents receive the same guidance.** The plugin now registers `SubagentStart` and returns the session guidance as `hookSpecificOutput.additionalContext`. A subagent does not inherit SessionStart context, so before this every subagent ran without knowing Jev was there. `SubagentStart` cannot block, and no permission field is ever emitted. `PreToolUse` stays unregistered.
- **A Claude Code session with no active grant is told so once.** Before this, a folder with no grant, or one whose grant had expired, produced no output at all, so Jev went dark after thirty days with nothing to say why. Session start now gets one line saying no active grant covers the folder, that its tools will return `WORKSPACE_NOT_ENROLLED`, and that the model must not enroll it. Prompts and subagents stay silent. A folder you revoked or refused stays fully silent, as before.
- **One approval, every harness, for a year — and the setup wizard says so.** Step 1 now states that one grant applies wherever the Jev plugin is installed (Claude Code, Codex, VS Code, Antigravity and Hermes) and that you do not approve again per harness. For a folder Git positively reports as outside any repository, such as `~/Documents`, child coverage is pre-selected; for a project, a bare repository, or any folder Git cannot answer for, it stays off, and an existing grant keeps its own choice. Permission now defaults to 365 days, the maximum, in the wizard and in `jev enroll`. The review screen repeats the scope, and child coverage still needs its own confirmation box before anything is saved. The status page now shows child coverage, generic typed queries and the expiry date. The Claude Code no-grant line points to `/jev-setup <parent folder>`. Wizard text, including the saved page, no longer names Codex as if it were the only host.
- **An expired child grant no longer switches off a folder its parent covers.** An exact grant that simply passed its expiry now falls through to an approved ancestor grant. A child you revoked, and a recorded refusal, still block the ancestor, so `jev revoke` keeps meaning "not here". This applies to every host. **Upgrade note:** a child whose own grant had already expired before this release starts using its covering parent's grant as soon as 1.0.11 is installed, with no new prompt. Run `jev revoke` on that child first if it must stay off.
- **`jev host-register` can upgrade its own entry.** The plugin cache path carries the release number, and registration refused its own previous entry as a conflict, so the Claude desktop app kept launching the old release after every upgrade. An entry that is the same launcher at an older release in the same cache — compared after resolving symlinks and `..` segments — is now replaced. A newer release, a different location, or an entry carrying your own `env` or `args` is still refused. This applies to every host `host-register` supports.
- **A missing `workspace_path` falls back to `CLAUDE_PROJECT_DIR`** when Claude Code set it for the server. Advertised schemas are unchanged for every host, and a host that does not set the variable still gets `MCP_ARGUMENTS`. The server cannot tell which host exported the variable, so a value exported globally applies to any host that passes its environment through; consent is still checked on the resolved folder, and an explicit `workspace_path` always wins.
- **Enrollment messages no longer name Codex** when you enroll from another host.
- **Hermes looks at the folder Hermes is actually working in.** Hermes passes no `cwd` to `pre_llm_call`, so the hook used the process launch directory. Hermes itself resolves its working directory as a session override, then `TERMINAL_CWD`, then the launch directory, and worktree mode and the messaging gateway set `TERMINAL_CWD` while the process stays elsewhere. The hook now asks Hermes's own resolver when Hermes has already loaded it (it never imports it, so a stray `agent` package on the path cannot run inside Hermes), then `TERMINAL_CWD`, then the launch directory; each step must be an existing absolute directory. If Hermes runs the hook on a worker thread that does not carry the session's working directory, the hook uses `TERMINAL_CWD`. A deleted launch directory yields no guidance instead of an error.

### Fixed

- **The test suite no longer writes grants into your own state directory.** Three setup-wizard test classes did not isolate `XDG_STATE_HOME`, so every run of the suite saved a one-day `jev-public` wizard grant for a temporary folder into the developer's real state directory. They now isolate it, and `tools/coverage_gate.py` runs the suite against a private state directory, compares the real state directories before and after, and fails naming the entry if any test wrote to either.

### Removed

- **Code that could never run.** The Windows named-pipe dispatch in the broker, unreachable since 1.0.8 closed the Windows runtime ahead of it, and the Hermes tool adapter's re-checks after path normalisation, which repeated checks already made on the raw value. The raw-value checks stay authoritative, because normalisation can turn a relative `./C:/x` into an absolute `C:\x`; a differential test holds the adapter's accept/reject behaviour identical to 1.0.10 across 40,000 generated paths.

### Tests

- **Per-module coverage floors hold again.** Modules below their recorded floor went from 18 to none, floors were recorded for six modules that had none, and no floor was lowered. The new tests assert the exact refusal on error paths, and a sample was checked by removing the guard and confirming the test fails.

### Unchanged

- **20 MCP tools, 38 recipes, and 114 synthetic offline fixtures.** Codex, Antigravity and VS Code hook files and adapters are unchanged; the Hermes change is limited to how its hook finds the working directory. Supported and verified on macOS; Linux experimental; Windows hosted runtime disabled.

## [1.0.10] — 2026-09-29

### Fixed

- **Session-start failures are no longer silent.** When a workspace is enrolled but the local broker cannot start, the Codex hook names the reason on stderr (`qualixar-jev: local service unavailable (<code>)`) and continues without guidance. Exit stays 0; unenrolled workspaces stay fully silent. The failure that motivated this was a half-replaced 1.0.8 hook cache during a mid-session marketplace upgrade, which no in-repo code can survive; this change makes the remaining failure class, an enrolled workspace with an unreachable broker, diagnosable instead of invisible.
- **No consent or routing changes.** Counts stay 20 tools, 38 recipes, 114 fixtures. Supported and verified on macOS; Linux experimental; Windows hosted runtime disabled.

## [1.0.9] — 2026-09-29

### Added

- **Hierarchical workspace enrollment.** A reviewed root can cover child directories and nested repositories. The setup wizard asks for that coverage separately, and `jev enroll --cover-descendants` requires the additional `COVER CHILDREN` confirmation. An exact child policy wins. Revoking a covered child records a local refusal and leaves the root grant in place. Home directories and filesystem tops cannot be descendant roots. Codex, Claude Code, Hermes, Antigravity, and VS Code resolve that consent through one binding, and the broker and budget stay on the grant root.
- **Host enrollment parity tests** for those five adapters. `native_status` remains `NOT_RUN`; an in-process adapter test is not a native host session.

### Unchanged

- **20 MCP tools, 38 recipes, and 114 synthetic offline fixtures.** Published launch figures stay as recorded.
- **Platform scope.** 1.0.9 is supported and verified on macOS. Linux remains experimental and unverified. Windows hosted runtime entry points stay closed. Local Laya-MLX stays on supported Apple-Silicon Macs.

## [1.0.8] — 2026-09-29

This release strengthens the live recipe gate, adds a local workbench, and gives managers and creators two more bounded decision recipes. Platform and host evidence is recorded in [the host guide](docs/HOSTS.md).

### Added

- **Two audience-specific recipes**, taking the source catalog to 38 recipes and 114 synthetic fixtures: `qualixar.work-item-priority` helps a manager compare one item against an explicit rubric and supplied priorities; `qualixar.content-repurpose` selects among creator-provided content formats. Both return advice for a human or host to review.
- **A local recipe workbench** with form-based recipe inputs, offline synthetic examples, and a separately reviewed live path. It runs on loopback and does not execute recommendations.
- **Supported platform scope:** 1.0.8 is supported and verified on macOS. Linux remains experimental and unverified. Windows hosted runtime entry points fail closed because the native private-state contract did not pass CI; the Windows CI lane has been removed until that contract is deliberately revalidated. Local Laya-MLX stays Apple-Silicon macOS only.

### Changed

- **Live recipe answers are now evaluated by the packaged local policy gate.** `jev_recipe_try` returns the gate outcome, `host_action`, and a `policy_receipt_id` linked to the provider receipt. The response is advisory and sets `execution_authorized` to false.
- **Every would-be passing recipe answer is capped to `VERIFY`** while its status is `SPECIFICATION_NOT_MODEL_EVALUATED`. An explicit `unknown` can return `IGNORE`; malformed or below-threshold answers remain `VERIFY`. This does not establish provider accuracy.
- **Score gates now check probability mass on the side of the configured score threshold**, rather than accepting an unrelated distribution summary.
- **Choice gates now reject truncated probability distributions**, including missing alternatives or a total mass outside a small rounding tolerance. The Laya-specific confidence-floor override and the cross-field confidence-shortfall rule from 1.0.7 were removed: the repository does not ship the labeled evidence needed to justify that override, and TypeSafe defines confidence as a statistic derived from the same distribution. Every provider now uses the recipe's unvalidated floor; no profile claims calibrated thresholds.
- **Host adapter documentation distinguishes each native surface and its evidence.** Codex hook configuration is separate from Claude hook configuration; Antigravity remains PreInvocation advisory only; Hermes exposes its explicit tool allow-list; VS Code registers an MCP server. The adapters do not claim equal native verification.
- **Hermes now registers `jev_verify` and `jev_rerank` and accepts validated Windows local-drive workspace paths.** The earlier 1.0.4 changelog entry described those tools as fixed, but the shipped Hermes allow-list and manifest still omitted them; this candidate repairs that actual installed surface and tests schema parity.

### Platform and host notes

- Linux hosted support remains experimental until native Secret Service, broker, host, and provider integration is verified. Windows hosted support remains disabled until native private-state and broker contracts pass CI.
- Native model/tool turns remain host-specific evidence; a staged manifest, plugin validator, or MCP handshake alone is not a live-turn verification.

## [1.0.7] — 2026-09-26

### Added

- **Provider-specific threshold override and a confidence-shortfall rule** were introduced in this release. This entry is retained to describe the historical code, not to endorse its evidence: a later audit found only ten unlabeled probability/confidence pairs in the repository, rather than a reproducible labeled set for the earlier fourteen-sample and correctness claims. It also found that TypeSafe computes confidence from the reported distribution, so treating their difference as two independent signals was wrong. Both rules are removed in the 1.0.8 candidate above.

- **Nine defects found while raising test coverage**, each reproduced before being fixed: a bare `ValueError` escaping the typed-error contract on a malformed workspace path; a config write that crashed instead of refusing when its directory was unwritable; a recipe fallback that could never run because the module it imported has never existed; falsy rubric values silently replaced by boilerplate, so the model read a different question than the author wrote; a size check that a file could grow past between measurement and read; a credential store that wrote a key file it then refused to read back; a type guard that ran after the code it guarded; `--state-base` ignored by every typed tool; and `UNKNOWN_CASE` masked as an internal broker error.

- **A coverage floor** (`tools/coverage_gate.py`) recorded per module and never lowered automatically, plus guards that every shipped runtime file is named in the tamper manifest and that no host-facing file ships unreferenced.

### Fixed

- **The portable package still handed Codex a Claude variable.** 1.0.6 repaired the generated Codex package; the portable package's Codex overlay still pointed at the Claude connection descriptor, so installing it into Codex failed exactly as before — a command containing `${CLAUDE_PLUGIN_ROOT}`, which Codex does not expand. Both packages now name one Codex descriptor, so the shared overlay cannot point at the wrong host's file.

- **The server reported 1.0.0 from every release since 1.0.0.** The runtime stated its release in a module docstring and in a value beside it, and only the docstring was ever updated. A host asking which version answered — the fastest way to find a package whose server never started — was told 1.0.0 whatever it had installed. Each package now states its release once and everything that reports a version reads it from there. A test starts both launchers and compares what they say against what shipped.

- **The Hermes manifest under-declared its own tools.** `plugin.yaml` listed nine while the adapter served twelve. The allow-list had been pinned against the served surface since 1.0.4, but nothing pinned the manifest an operator actually reads.

- **A Claude hook file shipped inside the Codex package**, and an MCP descriptor shipped that no manifest named. Neither was reachable, and both were the same shape as the defect above: a file a host could find and act on, belonging to a different host.

### Added

- **A test that fails when any host is handed something it cannot resolve.** It reads each package's manifests, follows what they point at, and checks every variable against the vocabulary that host expands, so this class of defect cannot return in a file nobody thought to check. Run against the 1.0.5 tree it names the original Codex failure in one line. Nothing host-facing may ship unreferenced, and every version literal must be declared as either product identity or a frozen contract — the broker handshake and the on-disk document versions are pinned as contracts and deliberately do not move with the release.

- **`tools/release.py`** sets the release across every declared site and regenerates the Codex package, the recipe catalog and the runtime manifest, printing each runtime file it re-seals. `--check` verifies without changing anything. Five host adapters cannot be version-bumped by hand, and the evidence that they cannot is the previous six releases.

## [1.0.6] — 2026-09-26

### Fixed

- The Codex package now has its own MCP connection descriptor instead of copying Claude's `${CLAUDE_PLUGIN_ROOT}` command. Both packages still launch the same bundled server. A package test starts each launcher and checks its offline tool list.
- MCP tool discovery no longer creates a legacy state directory before the host can list tools. A read-only or restricted host can discover the same twenty tools without a workspace grant or provider call.

### Upgrade

- Finish the active Codex task, fully quit Codex Desktop, refresh the marketplace and installed plugin, then reopen it. A running task may still hold a hook path from the previous version's removed cache; the [setup guide](docs/GETTING_STARTED.md) covers that recovery.

## [1.0.5] — 2026-09-26

### Fixed

- **`jev_rerank` scored each passage against its neighbours instead of the question.** Found by running it against a live provider, not by reading it. The instruction said "judge the passage on its own", but every passage sits in the shared state, and the model read them together anyway.

  Measured: *"The team agreed in Q2 to add a caching layer"*, asked "what invalidates a cache entry?", scored **0.73** in a set containing no answer and **2.72** in a set containing one. Identical passage, identical question. In the second set it ranked **first**, above the passage that actually answered, and all three came back `usable`.

  Each per-passage question now restates the question and names its own passage, so it stands alone, and the scale names the case that was scoring too high — background, history, configuration and "we decided to build it" are level 1, explicitly. Re-measured on the same two sets: the drift fell to **0.03**, the answering passage moved from last to **first at 2.95**, and `usable_count` fell from 3 to 1.

  The retrieval inversion is now stark: retrieval ranked the answering passage **last** at 0.62; this ranks it **first**.

  `should_abstain` was correct throughout and is unchanged — 0.07/0.08 on the unanswering set, 0.91 on the answering one. The set-level question was never the problem.

## [1.0.4] — 2026-09-26

### Fixed

- **Hermes could not reach `jev_verify` or `jev_rerank`.** Every other host spawns the same launcher and gets the whole tool surface automatically; Hermes filters through its own allow-list, and the two new tools were never added to it. They were reachable from four hosts and invisible from the fifth, with nothing failing. A test now pins that allow-list against the served surface, with a documented reason for each deliberate exclusion, so adding a tool forces a decision rather than relying on memory.

### Added

- The README states the shipped version, host count, tool count and fixture count, and a test checks each against what actually ships.

## [1.0.3] — 2026-09-26

### Added

**Verification and reranking now ship inside the product.** Both existed only in a private lab, which meant nobody but their author could install them. They are the two capabilities the layer was missing, and they are the two a host most often answers expensively in its own context.

- **`jev_verify`** — check a structured extraction against the source it claims to come from. One Noul per field in a single call, returning a per-field probability that the field is **wrong**. A populated field is asked whether the source contradicts it; an empty one whether the source actually states a value. Those are deliberately different questions: measured against jev-1.13, a single phrasing scored a correctly-empty field at p_wrong 0.98, because "absent from the source" is trivially true of an empty value.
- **`jev_rerank`** — score retrieved passages on an absolute scale and answer the question a retriever cannot: does this set contain the answer at all? A retrieval score ranks within a set, so the best of five irrelevant passages still ranks first. When `should_abstain` is true, the honest answer is "I do not have this", not the top hit.

**Absence of evidence is never a pass.** In both tools an unmeasured result is explicit. A field the model did not answer is `unknown`, never `ok`, and always blocks `trustworthy` — so a provider outage cannot look like a clean record. A passage with no score is not usable, and a set whose answer could not be measured abstains. Callers branch on `trustworthy` and `should_abstain`, never on an empty suspect list, which is also empty when nothing could be measured.

Both route through the same broker as every other tool: workspace consent, secret screening, daily budget, and a local receipt.

### Changed

- The catalog is now **20 tools**.
- The standalone lab MCP server is retired. One install, one server, everything included.

## [1.0.2] — 2026-09-26

### Fixed

An external audit of the 1.0.1 gate found, and this session reproduced, twelve ways a typed answer could reach `host_action: act` when nothing should have acted on it. `act` is the promise that the host need not think again, so every one of these was the most expensive failure the layer can produce. **The gate now fails closed in all of them.**

- **An unreadable threshold no longer drops the gate.** A policy with `min_confidence: "high"` silently discarded the floor and cleared a confidence of 0.1. A threshold that cannot be read is a broken gate, not an absent one.
- **Values outside their own domain are refused** — a Noul of 1.5 or −2, a confidence of 999 clearing a floor of 0.7, a probability of −0.5.
- **Self-contradictory answers are refused** — a label the model scored below another, a distribution holding more than one unit of mass, a label that is not a string.
- **`act` is never returned with nothing to act on**, and inverted Noul bands, malformed thresholds, a confidence floor on a Noul, and a gate whose two outcomes are identical are now rejected when the catalog loads rather than surfacing later as a bad decision.
- **`evaluate` no longer raises on content**, as its contract always claimed: an unhashable label or a non-dict policy returns a verdict instead of crashing.
- **The offline proof is no longer tautological.** A replay only compared the gate against the expectation recorded beside it, so an `uncertain` case that confidently cleared the gate — with `act` written next to it — reported a pass. Each variant's intent is now checked independently of what was recorded, and one broken case no longer aborts the other hundred and seven.
- **A plan no longer prints other servers' secrets.** Registering with a host returned the whole merged config, including every `env` block in it. Only our own entry is reported now, and a secret under our own name is masked.
- **Host config writes are atomic** and cannot be redirected by swapping the path between the symlink check and the write.

### Added

- **Four new decision surfaces**, taking the catalog to 36 recipes and 108 fixtures: `release-readiness` (does this evidence satisfy a release requirement), `retry-decision` (is this failure worth retrying, or is retrying waste), `disclosure-check` (does this message say more than the change requires), and `output-relevance` (is this tool result worth reading at all).
- **Antigravity MCP registration.** Antigravity supports a global `mcp_config.json`, which this package never shipped into. `jev host-register --host antigravity` now writes it with an absolute launcher path. A plugin-relative command is deliberately still not shipped: Antigravity does not document how it resolves one.
- **Hermes** can now reach `jev_recipe_selftest`, which is offline and workspace-free.
- **`host-register`** covers VS Code, Antigravity and the Claude desktop config from one table, because each keys and shapes its server entry differently and every wrong shape fails silently.

### Known limitations

- The Claude desktop app holds its config in memory and flushes it on exit, overwriting an external edit made while it is running. Register before starting it, or use its own settings UI.
- Everything listed under 1.0.1 still applies.

## [1.0.1] — 2026-09-26

### Added

- **Offline fixtures.** Every recipe now ships three synthetic cases — nominal, uncertain and adversarial — in `fixtures/<recipe-id>.json`. Replaying all of them runs the real gate with no provider call, no key and no workspace enrolment, so the layer can be checked before anything is spent on it. Available as `jev_recipe_selftest` or `plugins/qualixar-jev-decision-layer/scripts/jev selftest`.
- **VS Code host support.** VS Code exposes no hook surface, so its adapter registers the same stdio launcher the other hosts use as a workspace MCP server in `.vscode/mcp.json`. An existing file is merged — one entry added or updated, every other key kept — and one that does not parse is refused rather than overwritten. Plan mode is the default; writing takes an explicit flag. Available as `/jev-vscode` or `plugins/qualixar-jev-decision-layer/scripts/jev vscode`.
- **`jev-use-cases` skill** covering the twenty decision contracts: when to reach for one, the catalog → describe → fixture → evaluate sequence, and how to read a gated answer.
- **Two commands**, `/jev-selftest` and `/jev-vscode`, bringing the total to seven.
- **`docs/HOSTS.md`** — per-harness adapters, install, verified evidence against stated boundaries, and the checklist for adding a sixth harness.
- **`offline_fixtures`** in the capability manifest; manifest schema moves to version 2.

### Fixed

- **A verified-clean answer no longer costs a review.** Five recipes returned `request_review` in both directions: a document with no drift, a listing with no conflict, and copy that already matched the style guide all sent the host to a review it did not need, discarding the judgment the decision model had just settled. They now report a passed check. A catalog-wide test refuses any gate whose two outcomes are identical.

### Changed

- Documentation is host-neutral throughout. Getting started, rollback, security, use cases and the contributor guide no longer read as single-host documents, and per-host mechanics moved to the host guide.
- The host inventory reports a shipped adapter for VS Code. This states what the package contains and remains separate from conformance, which is still `NOT_RUN` for every host.
- The capability manifest corrects the Claude Code and VS Code rows, which claimed no installed adapter.

### Known limitations

- Plugin-provided MCP servers do not load in the Claude desktop app's **Code tab**. This affects every plugin on that surface, not this one: enabled plugins shipping MCP servers are equally absent there, with no error and no failed entry. Commands and skills load normally. Register the launcher directly for that surface — see the install notes.
- No live Copilot agent-mode turn has been run for VS Code. Registration is the whole integration; no extension ships.
- Recipe thresholds remain `UNVALIDATED_DEMONSTRATION_DEFAULT` and every recipe remains `SPECIFICATION_NOT_MODEL_EVALUATED`. A passing fixture run is a contract check on the local gate, never evidence of provider accuracy.
- Internal adapter, protocol and policy schema versions are contracts with data already on disk and are deliberately unchanged by this release.

## [1.0.0] — 2026-09-25

Initial public release: twenty reviewed decision contracts, thirty-two recipe specifications, typed Choice/Score/Noul answers with local receipts, five decision modes, the optional local Laya route (off by default), and host adapters for Codex, Claude Code, Antigravity and Hermes.
