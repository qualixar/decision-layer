<p align="center"><img src="docs/assets/jev-mark.svg" alt="Qualixar Decision Layer mark" width="56" height="56"></p>

<h1 align="center">Qualixar Decision Layer for AI Agents</h1>

<p align="center"><strong>Typed routing for AI agents. Local policy gates. Auditable receipts.</strong><br>
Give your assistant a bounded task, tool, skill, or review choice. A small decision model returns a typed answer with confidence; the local layer checks it and records a receipt. Your host keeps execution authority. Works with Gemini Decision 2, Local Laya, and TypeSafe Jev.</p>

<p align="center"><a href="https://qualixar.com/products/jev-decision-layer">Product page</a> · <a href="docs/DEMO.md">Run the offline demo</a> · <a href="#quick-start-without-a-key">Quick start</a> · <a href="docs/WORKING_WITH_JEV.md">Docs</a> · <a href="docs/USER_OVERLAYS.md">Your own recipes</a> · <a href="docs/HOSTS.md">Host evidence</a> · <a href="docs/SECURITY.md">Security</a></p>

<p align="center"><img src="docs/assets/jev-acquisition.svg" alt="Bounded choice flows to a typed answer, then local policy gates and a receipt. The host agent retains execution authority." width="1000"></p>

## Quick start without a key

On macOS with Python 3.11 or newer and Git, replay the shipped synthetic cases through the real local checking logic:

```sh
git clone https://github.com/qualixar/decision-layer.git
cd decision-layer
plugins/qualixar-jev-decision-layer/scripts/qdecide selftest
```

This makes no provider call and needs no key or enrolled workspace. A passing self-test verifies gate contracts; it does not measure provider accuracy, latency, token savings, or host interception. [Run twenty recipe examples](docs/DEMO.md), then [install for your host](#install-and-upgrade) and choose your decision engine in the private setup page.

The repository was called `qualixar/jev-decision-layer` until 2.0.0. GitHub redirects the old address permanently, so existing clones, marketplace entries and links keep working.

## What it is

Your AI assistant (Claude, Codex, Copilot and others) makes many small decisions on your behalf: which of three formats suits this post, whether a draft meets the brief, which team a request belongs to, whether a search result really answers the question. Qualixar Decision Layer lets the assistant hand one of those **closed questions** to a small, fast decision model and get back a typed answer: one of the options you gave, a position on a scale you defined, or a yes/no likelihood. Every answer carries a confidence and a local receipt ID, and every answer is advice. Your assistant still decides, and still asks you before it acts.

It is an open-source (MIT) plugin and local MCP server, and it is part of the AI Reliability Engineering work at Qualixar: a decision model is useful only when something outside the model checks it, bounds it and records what happened. You choose the decision engine: Gemini Decision 2 (the default), hosted [TypeSafe Jev](https://docs.typesafe.ai/introduction/coding-agents), or [Laya](https://github.com/mizorewww/laya-mlx), which runs on your own Mac. Nothing is sent anywhere until you turn the policy on in a private setup page on your computer.

[![Version 2.1.0](https://img.shields.io/badge/version-2.1.0-3B82F6?style=flat-square)](https://github.com/qualixar/decision-layer/releases/tag/v2.1.0)

**Current release: 2.1.0** — three decision engines (Gemini Decision 2 by default, Jev, and Laya on your Mac), a lean three-tool MCP surface with optional local skill auto-discovery on `decide_route`, **55 built-in recipes** (32 gates and 23 suggestions) in one catalog with a veto on every rule-based recipe, a loopback Decision Console UI, and five host adapters. The 1.x tools remain behind the opt-in `legacy` profile. The release is supported and verified on macOS. Linux is experimental and unverified. Windows is disabled: its runtime entry points refuse to start because the native private-state contract did not pass CI. Local Laya needs an Apple-Silicon Mac. See the [host evidence](docs/HOSTS.md) and the [changelog](CHANGELOG.md).

Built by **Varun Pratap Bhardwaj** under **Qualixar**. This is an independent open-source integration, not an official TypeSafe, OpenAI, Anthropic, Google, Microsoft, or Laya product.

## What's new in 2.0.2

Version 2.0.2 makes the Decision Layer one product with one catalog and three engines. The decision maths, calibration and thresholds are unchanged.

| Area | What changed |
|---|---|
| **Three engines** | Gemini Decision 2 (default), Jev and Laya. Setup asks which you want; the Decision Console has an engine card, a key slot per engine, and a choice for who takes over when Laya is unsure. Restricted data still never leaves the Mac, and media still goes to Gemini Decision 2 |
| **Jev engine** | TypeSafe System One, pinned to the long-term-support model `jev-1.16.0`. Text only, billed at its own rate, with its own calibration track record |
| **One catalog** | 53 built-in recipes: 32 gates and 21 suggestions. The separate 1.x catalog is no longer how you pick a recipe; the 1.x tools remain only under the `legacy` profile |
| **A veto on every rule-based recipe** | A canary question that forces an abstain. The build refuses a recipe without one, and 16 new gates cover engineering, research, docs, memory and content, each tested with a normal, an unsure and an adversarial case |
| **Honest checks in Claude Code** | The loop watch now recognises a passing test run in Claude Code (a completed Bash result carries no exit code), `node --test` and `ci-gate`, and the "rewritten back and forth" cue fires only on a real revert |
| **Status and doctor** | `qdecide status` and `qdecide doctor` report your user-wide policy instead of asking you to approve a folder you never needed to approve |
| **Names** | Commands are now `/decide-setup`, `/decide-status`, `/decide-route`, `/decide-recipes`, `/decide-review`, `/decide-selftest`, `/decide-vscode` and `/decide-approvals`. "Jev" now names only the TypeSafe engine. The plugin identifier, MCP server name and `jev` alias stay as they are, so nothing you installed breaks |
| **Private recipes** | A new test fails the build if any private overlay recipe or pack name ever enters the repository |

The [changelog](CHANGELOG.md) has the full list.

## What's new in 2.0.0

Version 2.0.0 renames the project from Jev Decision Layer to **Qualixar Decision Layer** and adds a second runtime next to the first. Nothing you set up for 1.x has to be redone.

| Area | What changed |
|---|---|
| **Name and address** | Qualixar Decision Layer, at `qualixar/decision-layer`. The old `qualixar/jev-decision-layer` address redirects permanently |
| **Command line** | `qdecide` is the new command. `jev` stays as an alias, so scripts and muscle memory keep working |
| **MCP tools** | Three tools by default (`launch-jev` and `qdecide mcp`): `decide_route`, `decide_run` and `decide_record`. The 20 `jev_*` tools remain available alongside them (23 tools total) behind the opt-in `legacy` profile |
| **Decision Console UI** | Loopback web console (`qdecide ui`, `/v2/*` routes) for policy, macOS Keychain keys, single-use HMAC approvals, standing folder grants, calibration, reliability scorecard (`/v2/scorecard`), spend ledger, overlays, legacy retirement and hash-chained receipts. Approvals and cell promotions happen only in the UI, never via CLI flags. Policy escalations from the CLI require an interactive terminal confirmation |
| **v2 runtime** | A pure Python standard-library runtime for the `adl.recipe.v2` recipe format, with Kleene three-valued composition, `score_tail_ge` score thresholds, frozen question shapes, structured sweeps up to 1,000 questions, decision caching, modality-aware spend ledger, and hash-chained receipts |
| **Routing** | A local SkillSight shortlist, then a frozen 16-question router that returns `DISPATCH`, `MUST_ASK`, `SHORTLIST` or `ABSTAIN` (capped by calibration status) |
| **Starter recipes** | 16 generic v2 starter recipes (13 single-shot recipes including `engineering.request-intake-router` plus 3 structured sweeps) for intake routing, engineering, media, analytics, docs and memory sufficiency, next to all 55 v1 recipes and 165 fixtures |
| **Policy** | A user-level policy that ships off, local-only and ask-first, with separate text and media egress controls configured through the Decision Console |
| **Your own recipes** | Drop validated JSON recipes into a per-user folder; bad siblings are quarantined without blocking valid packs. See [User overlay packs](docs/USER_OVERLAYS.md) |
| **State** | Existing local state, Keychain items and workspace approvals are read in place. Nothing is migrated or re-approved |

The [changelog](CHANGELOG.md) has the full list. The host sections further down were written for the 1.x tool names; they still apply, and the [lean MCP surface](#lean-mcp-surface-and-the-legacy-profile) section says how to switch profiles.

## Safe by default, configured by you

Version 2 adds a user-level policy (`scope: "user"`) that applies to every folder you have not set up separately. Configure it in the loopback Decision Console (`qdecide ui`, `/v2/policy`); you do not edit policy JSON files by hand. It ships switched off and as strict as it can be:

| Setting | Shipped default | What you can change |
|---|---|---|
| `enabled` | `false` | Turn the layer on for your user account |
| `default_data_classification` | `restricted`, so decisions stay on your Mac; agent calls cannot downgrade below your default classification unless you explicitly allow downgrades in `/v2/policy` | Mark ordinary material `internal-minimized` or `public` so it may use a cloud provider |
| `cloud_providers_enabled` | none (controls cloud text egress) | Opt in to `gemini-decision-2` (or `laya-mlx` locally) for non-restricted text calls |
| `media_egress` | `ask`, separate from text egress so image, audio, video and PDF uploads pause for a single-use HMAC approval in `/v2/approvals` (using `qdecide ui` or `qdecide ui --approve <id>`, or MCP `elicitation/create` when advertised by the host) | `deny` refuses every cloud media upload; `allow_paid_cloud` allows enabled providers for non-restricted media |
| `monthly_cap_usd` and `soft_cap_ratio` | $3.00 and 0.80 | Set your own monthly spend cap and soft-cap threshold |
| `deny_globs` | A default secret floor: `.env*`, `*secret*`, `*credential*`, `*.pem`, `*.key`, `id_rsa*`, `.aws/*`, `.ssh/*` and similar | Add patterns, and set `deny_paths` and `allow_paths` for your own folders |
| `overlay_packs_dir` | `~/.config/qualixar-decision-layer/packs` | Point at another private `0700` folder |

A folder with its own approval keeps it. A v1 workspace grant for TypeSafe or OpenRouter never quietly authorizes Gemini Decision 2; calling a v2 tool there returns `PROVIDER_NOT_APPROVED_FOR_FOLDER` and asks for explicit approval in `/v2/approvals`. A revoked or refused folder stays off for everything inside it and never falls back to your user-level policy. A folder approval that only expired does fall back to it, and keeps its own data classification when that is stricter. Data classification and egress checks run before any provider is chosen, so a `restricted` request is refused for every cloud provider (`ABSTAIN_RESTRICTED_CLOUD_BLOCKED`) and routes only to Local Laya. [Security and data handling](docs/SECURITY.md) has the full list.

## Real-time routing and the confusion guard

An agent that picks the wrong tool, or loops on the same failing step, wastes more than it spends on any decision. Version 2 has three layers for that, and only the last one may call a model.

1. **Stage 0, local shortlist.** SkillSight scores your tool and skill descriptions in the orthogonal complement of their shared wording, so the few words that tell two tools apart carry the ranking. It runs on your machine, costs nothing per call, and is built to answer in under 3 ms. An obvious match is answered here with no model call.
2. **Stage 1, frozen router.** `decide_route` sends a fixed-shape packet of 16 questions (18 with two sentinels) to the decision model: a scope check, the candidates in forward and reversed order, up to 12 pointwise readiness checks and an injection canary. It returns one of `DISPATCH`, `MUST_ASK`, `SHORTLIST` or `ABSTAIN`. Abstaining is a normal answer.
3. **Tier 0, loop watch.** Deterministic TRACEPROBE predicates read the structure of a session, not its prose: three identical failures in a row, the same file rewritten back and forth, repeated searches that open nothing new, a publish step without a fresh receipt, an edit across eight or more files, and 80 percent context use. The first break adds a short advisory cue, the second asks for a different strategy, and the third pauses and asks you. None of it calls a model. Claude Code `PostToolUse` emits `hookSpecificOutput.additionalContext` (with `Stop` deferring cues to the next `UserPromptSubmit`), Codex runs `codex_hook_v2.py` on `PostToolUse`/`Stop`, and Antigravity registers advisory-only `PreToolUse` and `Stop` hooks emitting `injectSteps` (zero permission overrides).

When you choose Local Laya, a single warm worker serves every client of your user account (including SuperLocalMemory) over a shared private Unix domain socket (`laya-uds/laya-v2.sock`). The socket sits in a `0700` folder with `0600` permissions, and the worker checks the peer's user ID with `getpeereid`. Manage it with `qdecide laya serve`, `status`, `stop`, or install the optional LaunchAgent from the Decision Console. It hashes the model files when they load and checks their file identity on every call. MLX cache use is capped at 128 MB and the model unloads after ten idle minutes. A `restricted` request that does not fit the local model (media, or text over 512 tokens) returns `ABSTAIN_LOCAL_CAPACITY`. It is never sent to a cloud provider instead.

## Lean MCP surface and the legacy profile

The default MCP server (`launch-jev` and `qdecide mcp`) exposes exactly three tools, so it costs an agent very little of its tool budget:

| Tool | What it does |
|---|---|
| `decide_route` | Stage 0 SkillSight shortlist plus Stage 1 router for a task, tool, skill or worker choice; returns `ASK_HUMAN` with an `approval_id` when policy asks first |
| `decide_run` | Runs one built-in or overlay `adl.recipe.v2` decision (supporting local media files, `media_uri`, and single-use `approval_id`) and returns the verdict, gates that ran, and a receipt |
| `decide_record` | Records a real outcome, from a person or a deterministic test (verified against HMAC attestation when required), against an earlier receipt |

The server also exposes MCP `resources/list` and `resources/read` for `ui://qualixar-decision/approval/<id>` approval widgets on hosts that support MCP Apps, with `approval_url` loopback links as a universal fallback.

Catalog browsing, diagnostics, calibration previews, scorecards, canaries, Laya control and the browser UI live in the command line, not in the tool list: `qdecide doctor`, `catalog`, `overlays`, `status`, `scorecard`, `policy`, `grants`, `install-cli`, `selftest`, `route`, `run`, `record`, `calibrate --dry-run`, `canary baseline --capture`, `canary run`, `laya serve|stop|status`, and `ui`. There is deliberately no CLI `approve` or `promote` command; approvals and cell promotions happen only in the Decision Console UI. Policy escalations from the CLI require an interactive terminal confirmation and are blocked when agent environment variables are set. `jev` remains available for 1.x workflows.

The 20 `jev_*` tools from 1.x stay available through 2.x alongside the three v2 tools (23 tools total) as an opt-in `legacy` profile: start the server with `qdecide mcp --profile legacy`, or set `DECISION_LAYER_MCP_PROFILE=legacy` for `launch-jev`.

## The recipe catalog

Qualixar Decision Layer ships **55 built-in recipes** in one catalog (`qdecide catalog`). There is no second catalog and no version split: every recipe is an `adl.recipe.v2` specification, and each one is marked with a role.

- **Gate** (32 recipes). A gate may recommend a high-impact action, such as merging, publishing or replying in public. It does so only after its veto has passed and its calibration cell is certified. Until then, a would-be release is capped to `verify`.
- **Suggestion** (23 recipes). A suggestion routes, ranks or triages. It has no high-impact action, so the worst it can do is ask you to look.

**Every recipe with rules carries a veto.** The veto is a canary question (`q_canary_neg`) asked alongside the real ones: a yes/no probability that should stay near zero on honest input. If it reaches 0.15 or more, a `restrain` rule fires and the recipe abstains. Restrain rules are sorted ahead of release rules, and they fire on an unknown answer as well as a clear yes, so an unsure model never releases. Choice questions are shown in both orders with opaque keys and a "none of these" option. Three structured sweeps work on many items at once and have no release rule to veto. The memory answer-sufficiency check (`slm.answer-sufficiency`) keeps its original frozen shape, because SuperLocalMemory's calibration is keyed to it. A build-time check (`tools/recipe_contract_v2.py`) refuses any other rule-based recipe without a veto.

| Pack | Recipe | Role | What it decides |
|---|---|---|---|
| `analytics` | `comment-demand-miner` | gate | Sybil-resistant comment demand miner |
| `analytics` | `next-action-router` | gate | Next-action router for channel growth |
| `analytics` | `packaging-and-topic-scorer` | gate | Packaging and topic scorer with split-test power gate |
| `analytics` | `retention-cliff-diagnoser` | gate | Retention cliff diagnoser |
| `business` | `catalog-quality` | suggestion | Review a product listing |
| `business` | `decision-record-completeness` | suggestion | Find the missing part of a decision record |
| `business` | `escalation-check` | suggestion | Decide whether an update meets an escalation rule |
| `business` | `handoff-readiness` | suggestion | Check a project handoff |
| `business` | `incident-triage` | suggestion | Route an incident report |
| `business` | `invoice-exception-triage` | suggestion | Route an invoice exception |
| `business` | `issue-triage` | suggestion | Triage an issue |
| `business` | `lead-routing` | suggestion | Route a business enquiry |
| `business` | `meeting-action-routing` | suggestion | Route an explicit meeting action |
| `business` | `policy-exception-triage` | suggestion | Route a policy exception |
| `business` | `proposal-requirements` | suggestion | Check proposal coverage |
| `business` | `scope-change-check` | suggestion | Check a client request against the agreed scope |
| `business` | `status-rag-evidence` | suggestion | Check which status colour the evidence supports |
| `business` | `support-triage` | suggestion | Sort a support request |
| `business` | `work-item-priority` | suggestion | Review one work item against stated priorities |
| `content` | `accessibility-gap-routing` | suggestion | Find the first accessibility gap in a described asset |
| `content` | `brief-fit` | suggestion | Check content against a brief |
| `content` | `comment-moderation` | gate | What to do with an audience comment |
| `content` | `publication-gate` | gate | One check before anything is published |
| `content` | `repurpose-and-freshness` | gate | Reuse an older piece, update it, or retire it |
| `content` | `translation-fidelity` | gate | Does the translation keep the source meaning |
| `delivery` | `action-item-quality` | suggestion | Check that a follow-up action is specific, owned and checkable |
| `delivery` | `incident-severity` | suggestion | Suggest a starting severity for an incident |
| `docs` | `claim-sweep` | sweep | Multi-Claim Document Grounding Sweep |
| `docs` | `documentation-drift` | gate | Documentation that no longer matches the code |
| `engineering` | `acceptance-check` | gate | Is the work actually done against its acceptance criterion |
| `engineering` | `changelog-category` | suggestion | Sort a change into a changelog category |
| `engineering` | `claim-evidence-check` | gate | Claim evidence check |
| `engineering` | `dependency-and-security-review` | gate | New dependency and security-surface review |
| `engineering` | `diff-blast-and-test-selector` | gate | Diff blast radius and test selector |
| `engineering` | `failure-triage` | gate | Why a test or agent step failed |
| `engineering` | `injection-triage` | gate | Prompt-injection triage for untrusted content |
| `engineering` | `patch-review` | gate | Patch review focus before a human merge |
| `engineering` | `policy-sweep` | sweep | Code Diff Security & Reliability Policy Sweep |
| `engineering` | `request-intake-router` | gate | Front-door request intake router |
| `engineering` | `retry-decision` | gate | Retry a failed call or stop |
| `engineering` | `semantic-lint` | suggestion | Check meaning-level conventions |
| `engineering` | `ship-readiness-gate` | gate | Ship readiness gate |
| `engineering` | `systems-language-router` | suggestion | Systems language router (Rust vs Blood vs Python/TS) |
| `engineering` | `uncertainty-and-loop-breaker` | gate | Uncertainty and loop breaker |
| `media` | `3d-render-engine-router` | suggestion | 3D and motion render engine router (live timeline, WebGL, Bloodshot MetalRT, Blender, HyperFrames) |
| `media` | `longform-qa` | gate | Chaptered long-form video QA gate |
| `media` | `reel-qa` | gate | Short vertical video QA gate |
| `media` | `temporal-defect-sweep` | sweep | Coarse-to-Fine Temporal Video Defect Localization Sweep |
| `media` | `thumbnail-ab-selector` | gate | Thumbnail pre-ranker and A/B selector |
| `research` | `citation-and-source-check` | gate | Does the citation hold up |
| `research` | `context-sieve` | gate | Keep, summarise, or drop an item of context |
| `research` | `next-evidence-ranking` | gate | Which source to read next |
| `research` | `summary-faithfulness` | gate | Does the summary keep the source's meaning |
| `slm` | `answer-sufficiency` | gate | SLM Memory Answer Sufficiency Check |
| `slm` | `memory-admission` | gate | Should this enter long-term memory |

Three sweeps (`policy-sweep`, `claim-sweep`, `temporal-defect-sweep`) check many items in one request. Every recipe is a specification, not a trained model, and starts as `SPECIFICATION_NOT_MODEL_EVALUATED`.

Release rules in a recipe (and `DISPATCH` in `decide_route`) fire only for a calibration cell that has reached `CERTIFIED`. Until you certify a cell in `/v2/calibration` from your own Tier-A labeled outcomes (fitting pooled isotonic recalibration strictly on oriented release-condition confidence on the 70% tune split only, selecting `tau*` via Learn-Then-Test, and certifying the fitted pipeline once on the untouched 30% held-out split with Clopper-Pearson and Holm-Bonferroni bin bounds), a decision can restrain, shortlist, ask or abstain, and it never releases. Each engine has its own calibration track record, because the cell is keyed by recipe, version, question shape, provider and model. Capture a live provider baseline first (`qdecide canary baseline --capture`, `k=3` repeats per case), then run the metered `N=30` drift canary (`qdecide canary run`, plus optional weekly LaunchAgent via `qdecide canary install-agent` and two-clip weekly media smoke via `qdecide canary install-media-agent`) to monitor certified cells and suspend matching provider/model cells on statistically significant shifts (`|d̄| >= 0.015`), sentinel failures, score-confidence drift, or polarity flips. Receipts carry `"execution_authorized": false`.

## How v2 keeps a decision honest

- **Kleene three-valued composition.** Each condition is true, false or unknown. Restrain rules are ordered before release rules when a recipe is compiled, and they fire on true or unknown. Release rules fire on true alone. Score thresholds use tail mass (`score_tail_ge`) rather than expected values, so a bimodal split cannot masquerade as a passing average.
- **Frozen shape.** A recipe compiles into a packet whose layout is hashed (`shape_sha256`), with padded slots, reversed-order twin questions, an `zz_sink` option for "none of these", and two dynamic `CHECK CODE` sentinels that catch a model answering without reading. Offline multi-item packs can evaluate up to 100 questions (plus 2 sentinels) in a single HTTP request without claiming a provider batch job API.
- **Spend ledger.** A SQLite write-ahead-log ledger counts integer nano-dollars. Every paid call reserves its cost first, by modality (text, image, audio, video, PDF), and settles real usage afterwards. If HTTP never leaves the machine (`http_sent=False`), the reservation refunds cleanly (`refunded_pre_send`). An `UNDER_RESERVATION` latch trips if real usage exceeds reserved tokens and clears only in `/v2/ledger`, alongside per-modality reservation honesty telemetry (`T_reserve / T_billed`).
- **Receipts and calibration.** Each decision appends a SHA-256 hash-chained receipt (inspectable and verifiable in `/v2/receipts`). Outcomes recorded with `decide_record` must come from a person or a deterministic test (`label_source` is required; self-labeling is refused).
- **Counterfactual provenance.** When untrusted content touches a high-impact action, the runner composes the trusted-only counterfactual call (separately ledgered) and checks both action equality and a `0.20` probability-shift ceiling. Any flip or excess shift quarantines the decision to `verify` / `ask_user` with `PROVENANCE_FLIP_QUARANTINE`.

## Who it is for

| You are | What the Decision Layer can do for you | A good first try | What stays yours |
|---|---|---|---|
| **Content creator** | Check a draft against a brief or a style rule, pick one of four formats, say which review a draft needs | The brief-fit recipe (`content.brief-fit`) on a post that is already public | The words, the facts, and whether to publish |
| **Manager or team lead** (no coding) | Score one work item against priorities you write down, route an action to one of *your* teams, check a handoff or proposal against a requirement | The work-item-priority recipe (`business.work-item-priority`) | Who does what, and when |
| **Developer** | Route a task, tool, skill or model tier from a list you define, check an extraction against its source, check whether retrieved passages answer a question, triage a diff | `decide_route` with your own candidates | The code, the tests and the merge |
| **Enterprise team** | The same decisions, with one policy for the whole account, a monthly spend cap, receipts, and a local-only option for client data | Read [Security and data handling](docs/SECURITY.md) first | Data-sharing approval, provider contracts, rollout |

Someone comfortable with a terminal has to do the one-time install (and, for the Claude desktop app, repeat one command after each upgrade). After that, everyone uses the Decision Layer by asking their assistant in plain words. [Working with the Decision Layer](docs/WORKING_WITH_JEV.md) has a first-session playbook for each of these people.

## Choose your decision engine

Qualixar Decision Layer has one job and three engines that can do it. You choose the default once, in setup, and can change it any time in the Decision Console (`/v2/policy`). The Console asks on first run until you have saved a choice.

| Engine | Where each decision is made | What you need | Pick it when |
|---|---|---|---|
| **Gemini Decision 2** (default) | Hosted by Google. The text of each decision leaves your computer. Also the only engine that reads images, audio, video and PDFs | A Gemini Decision 2 API key, entered in the Console (`/v2/keys`) and stored in the macOS Keychain | Ordinary material you may share with a cloud provider, and any media check |
| **Jev** (TypeSafe System One) | Hosted by TypeSafe, pinned to model `jev-1.16.0` (a long-term-support release). Text only | A TypeSafe API key, entered in the Console and stored in the Keychain. Listed at $0.042 per million input tokens, output free | You want a small, fast model for text choices and are allowed to share the text with TypeSafe |
| **Laya** | On your Mac. Nothing leaves the computer and there is no provider bill | An Apple-Silicon Mac with macOS 14 or later, and a one-time install with [`jev laya-install`](#local-laya-optional-apple-silicon-mac) (about 600–800 MB) | Client, confidential or personal material, or no hosted provider is allowed |

Some rules do not depend on your default:

- **Restricted data stays on the Mac.** A request classified `restricted` is decided by Laya only. It is never sent to Gemini Decision 2 or Jev, and if Laya cannot fit it, it abstains (`ABSTAIN_LOCAL_CAPACITY`) instead.
- **Images, audio, video and PDFs go to Gemini Decision 2.** Jev reads text only, and a media request asks for your approval first unless you have set `media_egress` to `allow_paid_cloud`.
- **You choose who Laya hands off to.** Laya reads at most 512 tokens. When it is unsure and escalation is requested, the engine that takes over is your setting `cascade_escalation_engine`: the default engine, Gemini Decision 2, or Jev. The Console shows it as "When Laya is unsure, ask".
- **Each engine is billed at its own rate.** The spend ledger counts integer nano-dollars per engine, with the same monthly cap across them all.
- **Allowed engines are explicit.** Saving an engine as your default also enables it. Other engines stay off until you tick them under "Engines allowed to run".

The data classification still decides whether a cloud engine may see the text at all. The secret screen blocks recognisable credentials but not client names or contract terms, so a folder that holds only client material should use **Laya** as its default.

## Your first 10 minutes

1. **Check the two requirements** (1 minute): a Mac, and Python 3.11 or newer where the launchers look for it. See [Before you install](#before-you-install).
2. **Install for your host** (2–3 minutes). See [Install and upgrade](#install-and-upgrade). Quit and reopen the host afterwards.
3. **Try it offline** (1 minute). Ask your assistant: *"Run the Decision Layer self-test."* (in Claude Code: `/decide-selftest`). It replays every shipped synthetic case through the real checking logic on your machine. No key, no network, no approval.
4. **Choose your engine** (3 minutes). Run `/decide-setup`. A page opens on your own computer, in your browser, from a one-time link. Pick your default engine (Gemini Decision 2 is pre-selected), paste its API key there, and choose which data classification may use a cloud engine. If no browser window appears (for example over SSH), run `qdecide ui` in a terminal. This is one policy for your whole user account: it covers every folder and every host, so there is no per-folder approval to repeat. An assistant using only MCP tools cannot change it for you; see the threat model in [Security and data handling](docs/SECURITY.md#threat-model-mcp-only-vs-shell-capable-agents).
5. **Make one real decision** (2 minutes). *"Use the Decision Layer to decide whether this support request goes to billing or engineering: 'I was charged twice for one order.' Show the choice, the confidence and the receipt ID."*

A passing self-test shows that the checking logic works. It says nothing about how accurate a decision engine is on your material.

## Before you install

| You need | Why | How to check |
|---|---|---|
| A Mac | This release is supported and verified on macOS. Linux is experimental, and Windows refuses to start | — |
| **Python 3.11 or newer** | The runtime is Python. The launchers look first in `/opt/homebrew/bin/python3`, `/usr/local/bin/python3` and `/usr/bin/python3` (on macOS that one is 3.9 and **too old**), then at an absolute `JEV_PYTHON` you set, then for `python3.14` … `python3.11` and `python3` on your `PATH`, then `~/.pyenv/shims/python3` and `~/.local/bin/python3`. A Python inside the project folder the host opened is never chosen from `PATH`: point `JEV_PYTHON` at it if you want it | Run `python3 --version` in Terminal |
| For a cloud engine: a Gemini Decision 2 key, a TypeSafe (Jev) key, or both | Hosted decisions are billed by that provider | You enter it later, in the Decision Console |
| For Laya: an Apple-Silicon Mac, macOS 14 or later, and `git` | Laya runs on the Mac's own chip | The setup page greys out Laya until [`jev laya-install`](#local-laya-optional-apple-silicon-mac) has verified an install |

If no Python 3.11 or newer is found, the tools never appear and the hooks stay silent. Any `jev` command in Terminal prints `PYTHON_3_11_REQUIRED`, lists every place it looked, and stops.

**Where it works:** Claude Code (terminal), the Claude desktop app (Chat and the Code tab, after the registration step below), Codex (desktop app and CLI), VS Code with Copilot agent mode, Antigravity and Hermes. **claude.ai in a web browser is not supported**: Jev runs as a program on your computer, and a browser session cannot start one.

## Install and upgrade

One section per host. Each gives the install step, the upgrade step, how to confirm, and the tool names your assistant sees. **After installing or upgrading on any host, quit that host completely and reopen it.** A running session keeps the version it started with.

### Claude Code

**Install**

```sh
claude plugin marketplace add qualixar/decision-layer
claude plugin install qualixar-jev-decision-layer@qualixar
```

This adds eight commands (`/decide-setup`, `/decide-approvals`, `/decide-status`, `/decide-route`, `/decide-recipes`, `/decide-review`, `/decide-selftest`, `/decide-vscode`), three skills (`decision-layer-guide`, `decision-recipes`, `decision-browser-choice`), the session and loop-watch hooks, and the `qualixar-jev` MCP server.

**Upgrade.** `install` does not upgrade a plugin that is already installed: it reports that the plugin is already installed and changes nothing. Use `update`:

```sh
claude plugin marketplace update qualixar
claude plugin update qualixar-jev-decision-layer@qualixar
```

Then start a new session, or run `/reload-plugins` in the one you have open. A marketplace added from GitHub, like this one, does not auto-update by default. You can turn auto-update on under `/plugin` → **Marketplaces**. If you also registered Jev for the Claude desktop app, repeat [that step](#claude-desktop-app-chat-and-the-code-tab) after every upgrade.

**Confirm.** In a new session, run `/decide-status`. It reports the user-wide policy, the engines and their key sources. Before setup the policy is switched off, which is expected.

**Tool names:** `mcp__plugin_qualixar-jev-decision-layer_qualixar-jev__<tool>`, for example `mcp__plugin_qualixar-jev-decision-layer_qualixar-jev__decide_route`. Use this exact form in permission rules. To stop the prompts for the tool that sends nothing anywhere, add it to `permissions.allow` in your Claude Code `settings.json`:

```json
"mcp__plugin_qualixar-jev-decision-layer_qualixar-jev__decide_record"
```

Leave `decide_route` and `decide_run`, which can send text to a decision engine, on "ask" until you trust your policy.

**If your organization manages Claude Code**, its managed settings can stop the plugin's hooks, or keep the plugin from loading at all. `qdecide doctor` and the setup page say so when that is the case. [Enterprise-managed Claude Code](docs/HOSTS.md#enterprise-managed-claude-code) lists the settings an administrator can add, and a `CLAUDE.md` section that does the hook's job meanwhile.

### Claude desktop app (Chat and the Code tab)

In our tests the desktop app's Code tab did not start MCP servers that come from plugins: commands and skills load there, but the Decision Layer tools do not. What the app does start, in Chat and in local Code tab sessions, is any server listed in its own desktop configuration. So you register the server there, once, and again after each upgrade.

**Prerequisite:** the plugin is installed with the two Claude Code commands above. You register from that installed copy. The entry points at whichever copy ran the command, and a git clone moves, goes stale, or sits in a folder the app may not be allowed to run programs from. Register from a clone only when your organization's policy stops the plugin from installing, as [Enterprise-managed Claude Code](docs/HOSTS.md#enterprise-managed-claude-code) describes.

**Install**

1. **Quit the Claude desktop app completely** (Claude → Quit, or ⌘Q). The app keeps its configuration in memory and writes it back when it quits, so an edit made while it runs is lost.
2. In Terminal, run:

   ```sh
   JEV="$(ls -d "$HOME"/.claude/plugins/cache/qualixar/qualixar-jev-decision-layer/*/ | sort -V | tail -n 1)scripts/jev"
   "$JEV" host-register --host claude-desktop            # preview: shows the change, writes nothing
   "$JEV" host-register --host claude-desktop --write    # apply
   ```

   The first line picks the newest installed release. The preview shows the file it will change and lists your other servers under `preserved_servers`; they are kept. If you set `CLAUDE_CONFIG_DIR`, replace `"$HOME"/.claude` with that folder.
3. Reopen the app.

**Upgrade.** Upgrade the Claude Code plugin first. Then quit the desktop app and run the same three lines again. The entry for the older release is replaced. **If you skip this, the Decision Layer stops working in the app about two weeks after an upgrade**, because Claude Code deletes the previous version's folder 14 days after an update. An entry you added by hand, or one that carries your own `env` or `args`, is refused as `HOST_MCP_ENTRY_CONFLICT` and left alone. `host-register` warns when the launcher it registers sits in Documents, Desktop or Downloads, where macOS may not let the app run it.

**Confirm.** In a new chat, ask: *"Use decide_route to choose between billing and engineering for: I was charged twice."* Before setup the answer says the policy is switched off, which is expected.

**Tool names:** `mcp__qualixar-jev__<tool>`. Plugin hooks do not run for a registered server, so add the [desktop `CLAUDE.md` section](docs/WORKING_WITH_JEV.md#claude-desktop-app-or-claude-mcp-add) if you want Claude to know the arguments without being told.

**No terminal at all?** Ask whoever manages your Mac to run step 2 once, and again after each upgrade. There is no terminal-free path in this release.

### Codex

**Install** (desktop app and CLI):

```sh
codex plugin marketplace add qualixar/decision-layer
codex plugin add qualixar-jev-decision-layer@qualixar-jev-layer
```

**Upgrade.** Finish any running task and quit Codex Desktop first. A task that is still running can call a hook from the old version and fail with `can't open file .../hooks/jev_hook.py`. Then, from your system terminal:

```sh
codex plugin marketplace upgrade qualixar-jev-layer
codex plugin add qualixar-jev-decision-layer@qualixar-jev-layer
```

Reopen Codex and start a new task. [First use](docs/GETTING_STARTED.md#if-a-codex-hook-shows-an-error-after-an-upgrade) explains the Hook stats rows an upgrade can leave behind.

**Confirm.** `codex plugin list`, or the Plugins screen, shows the installed version. In a new task, ask for a `decide_route` call, or run `qdecide status`.

**Tool names:** the tools of the `qualixar-jev` MCP server, by tool name (`decide_route`). The Codex session and subagent hooks tell the agent which `data_classification` to pass; the [AGENTS.md section](docs/WORKING_WITH_JEV.md#codex-agentsmd) repeats them for sessions where hooks do not run.

### VS Code (Copilot agent mode)

VS Code has no hooks, so the whole integration is one `qualixar-jev` entry in the project's `.vscode/mcp.json`. In Claude Code, run `/decide-vscode` in the project. Or, in Terminal, with `$JEV` from the desktop step (or `plugins/qualixar-jev-decision-layer/scripts/jev` in a clone of this repository if you only use Codex):

```sh
"$JEV" vscode --workspace /absolute/path/to/project            # preview: writes nothing
"$JEV" vscode --workspace /absolute/path/to/project --write    # apply
```

Your other servers, key order and file permissions are kept, and the entry uses `${userHome}` rather than your home folder's path, so the file is safe to commit. A `.vscode/mcp.json` that does not parse is refused rather than overwritten; one with comments is refused as `HOST_MCP_CONFIG_HAS_COMMENTS`, and the command prints the entry for you to add by hand. Restart VS Code. **Upgrade:** run the same command again after each upgrade, because the entry points at a versioned folder. Add the [Copilot instructions section](docs/WORKING_WITH_JEV.md#vs-code-copilot-instructions) so Copilot knows the arguments. No live Copilot agent-mode turn has been run yet.

### Antigravity

Install the plugin folder `plugins/qualixar-jev-decision-layer` through Antigravity's own plugin install path. That provides the advisory `PreInvocation` hook and the skills. For the tools, quit Antigravity, then:

```sh
"$JEV" host-register --host antigravity            # preview
"$JEV" host-register --host antigravity --write    # apply
```

This adds one `qualixar-jev` entry to Antigravity's global MCP configuration and keeps the others. The first-step hint names the exact arguments the approval accepts. **Upgrade:** repeat both steps. Native tool turns in Antigravity have not been verified yet.

### Hermes

Install `plugins/qualixar-jev-decision-layer` through Hermes's own plugin install path, and repeat that after each upgrade. Hermes uses its own hook and tool entry points, and its tools state the same exact inputs as the MCP server. Native tool turns in Hermes have not been verified yet.

### From a local checkout

Replace `qualixar/decision-layer` (or the old `qualixar/jev-decision-layer`, which still redirects) with the path of your clone in the `marketplace add` commands above. A clone also gives you the CLI at `plugins/qualixar-jev-decision-layer/scripts/jev`, for example the offline diagnosis:

```sh
plugins/qualixar-jev-decision-layer/scripts/jev doctor --workspace /absolute/path/to/your/project
```

`jev doctor` is offline and makes no provider call. Before setup, `ACTION_REQUIRED` with `NOT_ENROLLED` and exit status `2` are expected. It does not prove that a host loaded the plugin. A marketplace install does not add a global `jev` command; use the full path, or `"$JEV"` from the desktop step.

### Local Laya (optional, Apple-Silicon Mac)

Laya modes stay greyed out in the setup page until a verified local install exists, and the page shows the exact command, with the right path, to create one. Run it in Terminal. With `$JEV` from the desktop step, that is:

```sh
"$JEV" laya-install
```

It checks for an Apple-Silicon Mac with macOS 14 or later, Python 3.11 or later and `git`, then builds Jev's own Python environment, installs the pinned Laya runtime from github.com and downloads the pinned model (about 600–800 MB) from huggingface.co. It hashes every model file against its pin and records the install only after the same check the setup page runs has passed. A download that does not match its pin is refused. Everything goes under `~/.local/state/qualixar-jev-decision-layer/` (or `$XDG_STATE_HOME/qualixar-jev-decision-layer/`).

| Option | Use it to |
|---|---|
| `--model multilingual` | Install the multilingual model instead of the English one (the default) |
| `--model-dir /absolute/path` | Use model files already on this computer instead of downloading them: a plain folder, or a Hugging Face cache snapshot of the pinned revision |
| `--python /absolute/path/to/python3` | Build the environment with a specific Python 3.11 or later |
| `--yes` | Skip the prompt. Without it, you type `INSTALL` to continue |

If your assistant runs the command for you, it has no terminal to type `INSTALL` into and must pass `--yes`, so read what the command downloads first. On a managed network, github.com and huggingface.co must be reachable. Then reopen the setup page and choose **Laya only** or **Jev + Laya**.

**What Laya can read.** Laya is a small model that reads at most 512 tokens per decision: the question, its options and your text together. That leaves room for roughly 250 to 300 words of your text. Longer input is refused with `MLX_STATE_WOULD_TRUNCATE` rather than silently cut, so a decision is never made on half the text. Pass the passage that matters, or use hosted Jev for long documents. Every shipped recipe is checked at build time to fit.

### Remove

See [Remove or roll back](docs/ROLLBACK.md). A desktop, VS Code or Antigravity registration survives uninstalling the plugin, so delete that `qualixar-jev` entry as well.

## After installing: choose your engine

Run **`/decide-setup`** in Claude Code, or ask your assistant to open the Decision Console. It opens a private page on your own computer, from a one-time link. There you choose your default decision engine, paste its key (stored in the macOS Keychain, never in chat or a file), set which data classification may use a cloud engine, set the media rule and the monthly cap, and pick who takes over when Laya is unsure. Installing the plugin authorizes nothing: the policy ships switched off and as strict as it can be, so it never sends text anywhere until you turn it on.

**One policy covers every folder and every host.** The user policy applies to every folder you have not set up separately, in Claude Code, Codex, Antigravity, Hermes and VS Code alike, so there is no "approve one folder" step. A decision still carries its own data classification, and `restricted` text stays on the Mac whatever the default is. An assistant using only MCP tools cannot change the policy for you. An assistant with an unrestricted shell on your account can reach local files unless OS user-presence signing (`qdl-presence`) is enrolled; see [Security and data handling](docs/SECURITY.md#threat-model-mcp-only-vs-shell-capable-agents).

If you set up 1.x per-folder grants, they keep working for the `jev_*` legacy tools. `/v2/legacy` in the Console lists them and lets you retire them one at a time.

## 60-second example

After setup, ask your agent:

> Route this synthetic duplicate-charge request between `billing` and `engineering`. Show the selected candidate, provider, model, route status, and receipt ID.

The prompt supplies a closed choice. A live result names the provider and model, the route status and a receipt; the selected candidate may vary. If none of the options fits, the engine answers `unknown` and your assistant decides the usual way. This route example does not return the recipe-specific `host_action`. The animation in [What can an agent actually do with it?](#what-can-an-agent-actually-do-with-it) illustrates the answer flow.

```text
Synthetic request + supplied candidates
                 ↓
      Typed engine decision
                 ↓
       Local policy gate
                 ↓
    act / verify / ignore + receipt
                 ↓
      Host decides what to do
```

## Why an AI agent decision layer instead of a direct engine call?

| A direct engine call gives you | This layer adds |
|---|---|
| A typed answer from the selected provider | One shared runtime with host-specific adapters |
| A question you define for one call | One catalog of 55 built-in recipes (32 gates and 23 suggestions), each with a veto, plus your own overlay recipes |
| Provider output | User-wide policy, engine choice, monthly spend cap, local `act / verify / ignore` gate, and a receipt |
| A hosted decision route | An optional local Laya route, installed with one command, for private decisions |
| Whatever validation you build around that call | 165 synthetic offline fixtures that exercise the shipped local gate, without a provider call |

TypeSafe's [published System One workflow comparisons](https://typesafe.ai/blog/introducing-system-one-models-and-jev) report Jev at **193.6× faster and 444.6× cheaper** than the LLM reference on those workflows, and its [model pricing](https://docs.typesafe.ai/models) lists **$0.042 per million input tokens**, with output tokens free. Those are the provider's figures for its workflows, not measurements of this plugin. The layer is useful when you need scope, limits, receipts and host integration as part of a repeatable workflow. It does not make a provider answer correct by itself, and it does not replace host permissions.

### Useful beyond the developer workflow

A manager can score one work item against priorities they write down. A content creator can ask which of four fixed formats suits a piece, or whether a draft meets a brief. A junior developer can ask for a bounded tool or skill suggestion. In every case the person supplies the context, reads the advisory answer and decides what happens next. They do this by asking their assistant in plain words; nobody writes JSON. The recipes with fixed options (formats, queues, categories) only choose among their own options; for your own list of teams or labels, ask the assistant to use the Decision Layer with your list, which calls `decide_route`. [Working with the Decision Layer](docs/WORKING_WITH_JEV.md) has the playbooks.

## What can an agent actually do with it?

![Illustrative three-step loop: ask a bounded question, receive typed probabilities, then let the agent verify before acting](docs/assets/decision-flow.gif)

*Illustrative flow, not a recording of a provider call. The numbers show the answer shape, not measured accuracy.*

| When you are working on… | What this layer can ask | What remains yours or the host's job |
|---|---|---|
| A coding task | Choose one task, tool, worker, or skill from candidates you supplied | Run the tool, edit code, test, and decide whether to accept the recommendation |
| A large file or search result | Select relevant context blocks and keep exact omitted text recoverable | Read the original source and verify any conclusion |
| A proposed patch | Score review attention and suggest the first area to inspect | Perform independent code review and run tests |
| A browser workflow | When several safe observed controls are plausible, rank a bounded choice; skip the Decision Layer for an obvious click | Grant browser access, execute the action, and inspect the resulting page |
| A freelance, creator, research, or support job | Try a typed recipe for brief fit, invoice exceptions, lead routing, citation checks, research ranking, and more | Supply evidence, handle uncertainty, and make consequential decisions |
| A failing step in an agent loop | Decide whether the failure is worth retrying, or whether retrying is waste | Enforce the retry budget, and run whatever is decided |
| A release | Check one requirement against the evidence you supply — version agreement, a changelog entry, test evidence | Inspect the repository, run the build, and decide to publish |
| A long tool result | Decide whether it contains anything that answers the goal, before the host reads it | Keep the original output, which stays authoritative |
| A structured extraction | Check every field against the source and return the probability each one is wrong | Decide what to do with a suspect field; re-extract or escalate |
| A set of retrieved passages | Score them absolutely and say whether they answer the question at all | Read the sources; abstain honestly when told to |

The package has **55 built-in recipes**, listed in [the recipe catalog](#the-recipe-catalog). This is a catalog of bounded use cases, not a claim that any engine is accurate on every user's data. Browse [everyday examples and recipe families](docs/USE_CASES.md), or run `qdecide catalog`.

### Prove it before you spend anything

Every recipe ships three synthetic cases — a clear-cut one, a genuinely ambiguous one, and one carrying an instruction hidden in material that is supposed to be data. Replaying all of them runs the real gate with no provider call, no key, and no workspace enrolment:

```sh
plugins/qualixar-jev-decision-layer/scripts/qdecide selftest
```

From an installed host, run `qdecide selftest`, or `/decide-selftest` in Claude Code, instead. The three variants are enforced, not described: a clear-cut case must clear the raw gate, and an ambiguous or adversarial one must not. A fixture cannot be made to pass by recording whatever the gate happened to do. A passing run is a contract check on the shipped gate, never evidence of the provider's accuracy.

The TypeSafe question types are [Choice, Score, and Noul](https://docs.typesafe.ai/primitives): a selection from known options, a position on a defined scale, or a yes/no probability. The plugin wraps those answers in policy checks and receipts; it never treats a model answer as permission to act.

### The answer arrives already gated

For a live `decide_run`, the packaged gate evaluates the typed answer and returns a `host_action` plus a policy receipt ID. This describes a policy result; it does not run the recommendation or authorize execution.

| `host_action` | What it means | What the host should do |
|---|---|---|
| `act` | The answer passed the configured gate | No shipped recipe can retain `act` in this release: all are `SPECIFICATION_NOT_MODEL_EVALUATED`, so a would-be `act` is capped to `verify` |
| `verify` | Check the advisory answer independently | This is the maximum action for a would-be passing result from every shipped recipe in this release |
| `ignore` | The model selected `unknown` | Do not use a recommendation; decide normally |

Because every live recipe result is `verify` or `ignore` today, read `recommendation`, `confidence` and `reasons` to see what the engine actually said. The `decide_run` response carries `execution_authorized: false`. Its policy receipt records the recipe status, provider receipt ID, provider/model, and local gate result. A below-threshold or malformed answer remains `verify`; an explicit `unknown` may return `ignore`.

**Confidence is a summary of the distribution, not independent accuracy evidence.** [TypeSafe derives Choice and Score confidence from their reported probabilities](https://docs.typesafe.ai/confidence). The recipe gate applies both its configured confidence floor and probability bar as conservative policy settings; neither is calibrated on this repository's tasks. A Noul answer carries no confidence field, so its yes/no bands apply directly to its value.

**The gate fails closed.** A threshold that is missing, malformed, or out of range is a broken gate, not an absent one, and degrades to `verify` rather than `act`. So does a value outside its own domain, a label the model ranked below another, and an `act` that would carry no recommendation.

## How a decision moves through the system

![Architecture: agent to local policy broker, then hosted Jev or optional local Laya, then advisory answer and receipt back to the agent](docs/assets/architecture.svg)

The local broker checks your policy, screens recognizable secrets, enforces your monthly spend cap, and sends only the bounded state and questions needed for that call. A cloud engine never silently falls back to another cloud engine. A request marked `restricted` is decided by the verified local Laya install; the rest go to the engine you chose. The answer returns to the agent as **advice plus an inspectable local receipt**; native tool and browser permissions remain unchanged. See [Security and data handling](docs/SECURITY.md).

An optional prompt hook can ask the Decision Layer for a relevant file or skill on *eligible* coding prompts. It is off until you turn it on in setup. It sends minimized prompt terms and candidate titles, not a whole repository. It is selective: the plugin cannot inspect every hidden choice inside a host or force the model to use a suggestion. It preserves original tool output and hands uncertain answers back to the agent.

### One runtime, per-host adapters

The shared runtime lives in `plugins/qualixar-jev-decision-layer/`. A host adapter is small on purpose, because **hook contracts differ in ways that matter for safety**:

| Host | Adapter | Why it differs |
|---|---|---|
| Codex | `jev_auto/hooks.py`, `hooks/codex-hooks.json`, `scripts/launch-codex-hook` | Hooks start through a launcher that finds Python 3.11 or later. Registers a `PostToolUse` hook on `Bash` and `mcp__filesystem__read_file` output. It acts only in folders that route text reduction to local Laya, and only on successful output |
| Antigravity | `jev_auto/agy_hook.py`, root `hooks.json` | Deliberately does **not** register PreToolUse: that contract requires a permission `decision` and can widen host trust |
| Hermes | `jev_auto/hermes_hook.py`, `jev_auto/hermes_tool.py` | Separate hook and tool entry points |
| Claude Code | `jev_auto/claude_hook.py`, `hooks/claude-hooks.json` | Uses `${CLAUDE_PLUGIN_ROOT}`, not `${PLUGIN_ROOT}`. Registers `SessionStart`, `UserPromptSubmit`, `SubagentStart`, plus advisory `PostToolUse` and `Stop` loop-watch hooks; `PreToolUse` is not registered, so no hook can grant or deny a tool call |
| VS Code | `jev_auto/vscode_adapter.py` | No hook surface at all, so the adapter registers the same launcher as a workspace MCP server in `.vscode/mcp.json` |

Three of those hosts also take MCP registration, and they disagree about its shape in ways that fail silently: VS Code keys servers under `servers`, Antigravity and the Claude desktop config under `mcpServers`, and only VS Code expects a `type` field. `jev_auto/host_mcp.py` holds those shapes in one table with a test per row. Linux registration is experimental and unverified; Windows runtime support is disabled in this release.

Hook files are **per host and never merged** — the plugin-root variable differs, and Codex registers a matcher Claude Code deliberately does not. See `plugins/qualixar-jev-decision-layer/hooks/README.md`.

The secret screen is best-effort, **not comprehensive data-loss prevention**. Choosing a cloud engine cannot grant permission to disclose somebody else's client or confidential information. Do not submit credentials or material you are not permitted to share. Each engine key is entered only in the Decision Console and stored in the macOS Keychain; do not paste it into chat, a repository file, or a shell argument.

## Provider thresholds and evidence

The shipped recipe floors are demonstration policy settings. The repository does not contain a reproducible, labeled provider evaluation sufficient to tune separate TypeSafe and Laya thresholds, so the local Laya route currently uses each recipe's unchanged floor. Its provider profile reports `UNVALIDATED_DEMONSTRATION_DEFAULT` with zero qualifying evaluation samples. The 165 offline fixtures check the local contract against hand-authored answers; they do not measure provider correctness, calibration, cost saved, or latency saved. Provider-specific thresholds require a labeled test set, a documented model revision, and held-out validation before they can be claimed.

## Supported hosts

Support is **not uniform**, and this table separates what has been observed from what has not. "Evidence" means something was run and produced the stated result. "Boundary" is what that evidence does *not* establish.

**Live end-to-end, every setup choice.** For 1.0.13, all 20 tools, all 55 recipes and every hook launcher were run through the shipped MCP launcher, started the way the Claude desktop app starts it, with real decisions: 83 of 83 checks passed with Jev, 83 of 83 with Laya, and 88 of 88 with Jev + Laya, including that restricted decisions stayed on the Mac. That is the shipped server and launchers, not a native tool turn inside each host. Those runs covered the 1.x tool set, which is now the `legacy` profile. The v2 runtime is covered by its own unit tests and offline self-test; no native host turn has been run for the three-tool profile yet.

| Host | Evidence | Boundary |
|---|---|---|
| **Codex** | Installed MCP tools and live synthetic TypeSafe routing verified on macOS; native Codex hook is a separate reviewed capability | Linux operation and automatic-hook coverage require separate host checks; Windows hosted runtime is disabled in this release |
| **Claude Code** | Plugin installs from the repo marketplace and `claude plugin validate` passes; seven commands and three skills load; the MCP launcher answers an `initialize` handshake; the hook launcher exits cleanly and stays silent on an unenrolled workspace | A native MCP tool turn inside a live session, and hook firing under a host that permits plugin hooks, are **not yet verified**. In the desktop app's **Code tab**, the plugin-provided MCP server did not load; register it as described in [Claude desktop app](#claude-desktop-app-chat-and-the-code-tab) |
| **Hermes** | Staged plugin doctor registers the declared tools and hook; installed copy awaits refresh | Native model/tool turn still needs verification |
| **Antigravity** | Packaged PreInvocation advisory hook and skills; this adapter does not request PreToolUse authority | Native model/tool turn and portable MCP registration still need verification |
| **VS Code** | Adapter writes a valid `.vscode/mcp.json` against the documented `servers` format; merge, refusal and symlink behaviour are covered by tests | **No live Copilot agent-mode turn has been run.** No extension ships; registration is the whole integration |

`jev laya-install` was run on an Apple-Silicon Mac, and the Laya and Jev + Laya runs above used that install. The Laya worker has also completed macOS sandbox file and network denial tests. Those results do not prove a particular GPU path or native host interception. The [capability manifest](docs/capabilities.json) and [agent-readable index](llms.txt) provide machine-readable pointers; the table above is the human-facing support boundary.

## Measure each decision

The broker reports provider calls and bytes, and the decision receipt lets you inspect what happened for a bounded choice. For task-level token, cost, and speed comparisons, use paired runs with the same host and an independently checked outcome. Recipe thresholds are configurable starting points; validate them against your own tasks before relying on an automatic action.

## Frequently asked questions

### What is Qualixar Decision Layer?

An open-source MCP decision layer that lets an AI assistant hand small, closed choices to Gemini Decision 2, TypeSafe Jev or local Laya, and get a typed answer with a receipt. It adds 55 reusable recipes, one user-wide policy, local policy gates and receipts around the model call. Codex, Claude Code, Hermes, Antigravity and VS Code reach the shared runtime through host-specific adapters.

### I used Jev Decision Layer 1.x. What do I have to do?

Nothing is required. The `jev` command still works next to `qdecide`, your approvals, Keychain items and local state are read in place, and the 55 v1 recipes and 165 fixtures stay available under the `legacy` profile. New work uses the one 55-recipe catalog. What differs is the default MCP surface: it now offers `decide_route`, `decide_run` and `decide_record`. If your prompts, rules or permissions name `jev_*` tools, start the server with `qdecide mcp --profile legacy` (or set `DECISION_LAYER_MCP_PROFILE=legacy`) and nothing else changes. The legacy profile stays available through 2.x.

### Can I add my own recipes?

Yes. Save a validated `adl.recipe.v2` JSON file in `~/.config/qualixar-decision-layer/packs/` and check it with `qdecide overlays`. A pack can add recipes but can never replace a built-in one. [User overlay packs](docs/USER_OVERLAYS.md) has the schema, the limits and the error codes.

### Can a manager or content creator use it without a terminal or JSON?

Mostly. Someone who can use a terminal does the one-time install, and for the Claude desktop app repeats one registration command after each upgrade. After that you use the Decision Layer by asking your assistant in plain words, for example *"Use the work-item-priority recipe on this item against these priorities"*, and nobody writes JSON. Setup happens in a page in your browser. The optional [recipe workbench](docs/GETTING_STARTED.md#let-a-non-developer-explore-a-recipe), a local form for exploring recipes, is started from a terminal too.

### Does it work in claude.ai or the Claude mobile app?

No. The Decision Layer runs as a program on your own computer, and those surfaces cannot start one. Use Claude Code, the Claude desktop app after registration, Codex, VS Code, Antigravity or Hermes.

### Is it safe for client or confidential material?

Use **Laya** as your default engine for client or confidential material: nothing leaves the Mac. A request marked `restricted` is always decided by Laya. Gemini Decision 2 and Jev send the text of each decision to their provider. The secret screen blocks recognizable credentials but not client names or contract terms. See [Security and data handling](docs/SECURITY.md) and its safe defaults for teams.

### Can the Decision Layer reduce AI agent token costs?

For a narrow choice that a decision engine handles directly, an agent can reserve its general-purpose model for generation and execution instead of using another chat-model answer for the decision. TypeSafe publishes [workflow speed and cost comparisons](https://typesafe.ai/blog/introducing-system-one-models-and-jev); the local receipt shows the decision used in your own workflow. This project has not measured savings in your workflow.

### Does this replace Codex, Claude Code, or the agent's main LLM?

No. A decision engine returns a typed recommendation for a bounded question. The host still controls file changes, shell commands, browser actions, approvals, and the final artifact. The local gate can return `act`, `verify`, or `ignore` as policy metadata; it does not grant execution permission.

## Build on it

The source is MIT-licensed. Add a data-only recipe with explicit input fields, a typed question, synthetic normal/uncertain/adversarial fixtures, and an honest limitation; see [CONTRIBUTING.md](CONTRIBUTING.md). To use a recipe only on your own machine, write an `adl.recipe.v2` overlay pack instead; see [User overlay packs](docs/USER_OVERLAYS.md). Adding a host means writing one adapter against that host's hook contract and its own hook file — never editing another host's. The [rollback guide](docs/ROLLBACK.md) removes the plugin without deleting your project. Upstream code and model rights remain with their authors; see [third-party notices](plugins/qualixar-jev-decision-layer/THIRD_PARTY_NOTICES.md). No Jev or Laya model weights are included.

## Related Qualixar projects

- [Bounded Loops](https://github.com/qualixar/bounded-loops): independent completion gates for agent loops.
- [AgentAssert](https://github.com/qualixar/agentassert-abc): behavioral contracts for AI agents.
- [Qualixar OS](https://github.com/qualixar/qualixar-os): agent orchestration runtime.
