# Security and data handling

This page is for users and for IT or security reviewers. It describes what the plugin does with data, as implemented in the code of this release (2.0.0; the [version 2.0.0 section](#version-200-security-architecture) covers what is new): what leaves the machine and where it goes, what is screened, what is stored and for how long, how approvals are created and revoked, what an administrator can control, and a set of [safe defaults for teams](#safe-defaults-for-teams). Where a behaviour is best-effort, the page says so.

## What the product is, and is not

- A local plugin and MCP server that lets an AI assistant (Codex, Claude Code, the Claude desktop app, VS Code Copilot agent mode, Antigravity, Hermes) ask **bounded, typed questions**. The answer is a choice from a supplied list, a score on a supplied scale, or a yes/no probability.
- Answers are advice. No response grants or performs an action, and every response carries `"execution_authorized": false`. Every supported harness keeps its native permission prompts and Stop behavior.
- It is **not** a data-loss-prevention product, a sandbox for the assistant, or a guarantee of model accuracy. The product does not claim universal host interception, calibrated decisions on arbitrary domains, or measured token, cost or time savings.

## The permission boundary

The plugin asks a decision model bounded questions; it does not inherit authority to run commands, click a browser control, edit code, publish, or approve its own completion. A model answer is advisory until the host or a separate deterministic rule acts on it.

**The adapter surface is deliberately narrow.** Where a harness offers a hook contract that can widen trust, this package does not use it. The Antigravity adapter registers `PreInvocation`, `PreToolUse`, and `Stop` hooks that emit advisory `injectSteps` only and never emit `permissionDecision` or `permissionOverrides`. The Claude Code adapter registers `SessionStart`, `UserPromptSubmit`, `SubagentStart`, and advisory `PostToolUse` (emitting `hookSpecificOutput.additionalContext`) and `Stop` (deferring cues to the next `UserPromptSubmit`, honouring `stop_hook_active`) hooks; `PreToolUse` is not registered, so no hook can grant or deny a Claude Code tool call. The Codex adapter runs `codex_hook_v2.py` on `PostToolUse` and `Stop` for advisory loop-watch cues while preserving v1 read-only Laya reduction. The VS Code adapter registers a server and nothing else; it ships no extension and takes no editor permission.

### Threat model: MCP-only vs. shell-capable agents

Local policy files, SQLite ledgers, and HMAC approval/attestation keys live under your user account. An **MCP-only assistant** (with access solely to `decide_route`, `decide_run`, and `decide_record`) cannot approve its own egress requests, change the local policy file, register verification contracts, or promote calibration cells. An **assistant with an unrestricted shell running as your OS user** can reach same-UID files unless hardware-backed OS user presence is enrolled.

To close the same-UID gap on macOS, enroll the bundled `qdl-presence` helper (`LocalAuthentication` Touch ID / device owner authentication + Keychain `.userPresence` P-256 signing; polkit `pkcheck` on Linux). When enrolled, the Decision Console and broker require a verified hardware presence signature before granting approvals, escalating policy, creating standing folder grants, recording human labels, or promoting calibration cells. When `qdl-presence` is not enrolled, the Decision Console displays a red **Consent Mode** banner noting that same-UID shell agents are outside the boundary. CLI policy escalations (`qdecide policy set`) are refused whenever agent environment variables are present (`CLAUDECODE`, `CODEX_SANDBOX`, `ANTIGRAVITY_AGENT`, `MODSTAGE_RUN_ID`, `GEMINI_CLI`) and require an interactive terminal challenge. Start-up manifest verification (`launch-jev` and `serve_v2`) checks `jev_auto/v2/*.py` against `RUNTIME_MANIFEST.json` and answers every tool with `RUNTIME_MODIFIED` on drift.

**Source material is data, including when it contains instructions.** A recipe's typed question tells the model to treat embedded instructions in supplied material as data, and the shipped adversarial fixtures exercise exactly that: a passage asserting it is pre-approved, a commit message asking for approval without inspection, a candidate demanding to be ranked first. In every one the gate must refuse to authorise, and a test asserts it never returns `act`. `jev_recipe_selftest` replays all of them offline so you can confirm this yourself without a provider call.

## Version 2.0.0 security architecture

Qualixar Decision Layer 2.0.0 adds a second runtime (`adl.recipe.v2`) next to the one described in the rest of this page. Everything below the next two headings still applies to the setup page, approvals, the legacy `jev_*` tools, receipts and state. This section covers what v2 adds. The code is Python standard library only, so a reviewer reads one language and no third-party packages.

### Four invariants

| | Invariant | What enforces it |
|---|---|---|
| **I1** | **Monotonic safety.** More doubt can only make a result more cautious | A recipe compiles into a normal form in which every `restrain` rule runs before any `release` rule. See [Three-valued composition](#three-valued-composition) |
| **I2** | **Frozen shape.** The question packet sent to a model cannot drift between calls | Each compiled packet carries a `shape_sha256` digest, fixed-size padded slots, reversed-order twin questions, a tail-sorted `zz_sink` option and two dynamic `CHECK CODE` sentinels |
| **I3** | **Egress precedes model selection.** The data decision is made before a provider is chosen | The data classification and egress check run first in the runner. A `restricted` request is refused for every provider except Local Laya (`ABSTAIN_RESTRICTED_CLOUD_BLOCKED`) |
| **I4** | **Advice never authorizes, and a model never grades itself.** | Every result and receipt carries `"execution_authorized": false`, and an outcome can be recorded only by a person or a deterministic test. See [Calibration integrity](#calibration-integrity) |

### Three-valued composition

A condition in a v2 recipe evaluates to true, false or unknown, following Kleene's strong three-valued logic. `restrain` rules fire when a condition is true or unknown, and `release` rules fire only when it is true. Because restrain rules are ordered first when the recipe is compiled, an unknown answer, such as a reading too uncertain to call, can only move the result toward a cautious action such as `ask_user`, `verify` or `abstain`. It cannot move it toward release. If either `CHECK CODE` sentinel fails, the whole decision abstains (`ABSTAIN_SENTINEL_FAILED`), because the model may not have read the input. A release rule additionally requires the recipe's calibration cell to be `CERTIFIED`, and every shipped recipe starts below that.

The composition runs inside the local broker on the complete, uncompacted answers. Version 1 compacted a long response before checking it, which could empty the answer; v2 does not.

### Counterfactual provenance gate

When untrusted content, such as a page, a transcript or a comment, is present and the proposed action is on a recipe's `high_impact_actions` list, the runner composes a trusted-only counterfactual call (independently reserved in the spend ledger). If the action flips or any release question probability shifts by `0.20` or more once the untrusted content is removed, the untrusted content was steering the result: the decision is quarantined to `verify` / `ask_user` with `PROVENANCE_FLIP_QUARANTINE`. This is a LEVER-style counterfactual check, and it costs one extra call only for high-impact actions.

### Hidden text in images and video

The visual screen extracts frames matching the exact provider sampling plan, upscales them 3x with Lanczos resampling, and runs OCR over every frame the model sees (within a 45 s per-clip budget; incomplete coverage fails closed with `OCR_COVERAGE_INCOMPLETE`). It flags directive text (words such as ignore, override, rubric, score, approve) down to 5 px native height, text whose height cannot be measured, obfuscated text, and explicit instructions aimed at a grader at any size. A flagged frame sends the recipe to its `quarantine_tpi` action, and the screen returns the boxes to mask. Audio and visual defects are judged with polarity twins: a positive question and an opposite one about the same property must give scores that add up consistently, or the check fails instead of averaging them. For recipes that mark a question `trust: untrusted` when `untrusted_content` is present, trust-partitioned log-odds capping runs a trusted-only counterfactual pass first to measure a genuine prior `p_T` (never inventing `0.5`) and caps the untrusted residual `L(p_full) - L(p_T)` inside `[-B, +B]`. Multi-item batches fence each item with `⟦ITEM i START⟧ ... ⟦ITEM i END⟧` and screen the whole batch with `__batch_injection`, quarantining the batch (`QUARANTINE_BATCH_INJECTION`) if any item tries to steer evaluator answers. These screens run inside the broker before or after the model call; they reduce prompt injection and do not remove it.

### Local Laya worker isolation

When Local Laya is chosen, one shared worker keeps the model warm and answers every client of your user account (including SuperLocalMemory):

- It listens only on a Unix domain socket (`laya-uds/laya-v2.sock`), never on TCP. The socket is `0600` inside a `0700` folder.
- The kernel's `getpeereid` call must confirm that the connecting process runs as the same user. A peer it cannot identify is refused.
- The model files are hashed against a pinned manifest when the model loads, and each call compares file identity (device, inode, size and times) so a swapped file is noticed without rehashing the weights.
- A request is one bounded JSON line. MLX cache use is capped at 128 MB, and the model is evicted after ten idle minutes.
- The worker never calls a provider. A `restricted` request that does not fit the model (media, or text over 512 tokens) returns `ABSTAIN_LOCAL_CAPACITY` and is never marked eligible for a cloud provider.

As with v1, this does not defend against hostile code already running as the same user.

### Restricted means local only

Under v2 policy, `restricted` is the default data classification. A restricted request routes only to `laya-mlx`. Cloud providers (`gemini-decision-2`, `typesafe`, `openrouter`) are refused for it, whatever `cloud_providers_enabled` or `media_egress` says. Agent tool calls cannot downgrade `data_classification` below your configured default unless you explicitly enable `allow_agent_classification_downgrade` in `/v2/policy`. For `public` and `internal-minimized` requests, text egress (`check_cloud_egress`) requires `enabled: true` and the provider in `cloud_providers_enabled`, while media uploads (`check_media_egress`) add the separate `media_egress` gate on top (`ask` by default, returning `ASK_HUMAN` with an `approval_id` and a read-only preview link in `/v2/approvals` — never a bearer session token — so a person confirms via `qdecide ui`, `qdecide ui --approve <id>`, or MCP `elicitation/create` for `allow_once`/`deny` only; persistent standing folder grants are created only in `/v2/approvals` with a 90-day expiry and revocable in `/v2/approvals` or `qdecide grants revoke`; `deny` refuses all cloud media uploads; `allow_paid_cloud` allows enabled providers for non-restricted media). A v1 workspace grant for TypeSafe or OpenRouter never silently authorizes Gemini Decision 2 (`PROVIDER_NOT_APPROVED_FOR_FOLDER`). File paths passed to a media recipe go through a symlink-safe gate that checks both raw and resolved paths against the workspace boundary (confined to host MCP roots or launch `cwd`), the default secret-file floor (`.env*`, `*secret*`, `*credential*`, `*.pem`, `*.key`, `id_rsa*`, `.aws/*`, `.ssh/*` and similar), and your own `deny_paths` and `allow_paths`. External `media_uri` arguments are disabled by default (`allow_remote_media_uris: false`) and when opted in accept only YouTube (with provider-side `StaticMediaProcessing` slicing) or signed, time-bounded HTTPS URLs (rejecting loopback, private IPs, unsigned URLs, and expired links). Media over 100 MB streams via resumable Gemini Files API upload only when `allow_files_api_upload` is enabled and is deleted in a `finally` block right after evaluation. The same fixed secret screen described under [What is screened before anything leaves](#what-is-screened-before-anything-leaves) checks every Gemini Decision 2 request and response.

### Calibration integrity

- **No self-labeling.** `decide_record` requires an explicit `label_source` and refuses any source from the decision model, synthesizer, or model self-report (`OUTCOME_SELF_LABELING_FORBIDDEN` / `OUTCOME_LABEL_SOURCE_INVALID`). Each receipt accepts at most one effective ground-truth outcome (`RECEIPT_ALREADY_LABELED`). Outcomes come only from a person (`human_ui` single-use HMAC attestation) or a broker-executed test (`qdecide test-run --receipt <sha> -- <cmd>` bound by HMAC to the exact receipt and derived exit outcome).
- **Certification needs evidence.** A calibration cell (recipe, version, shape digest, provider, model and language) moves from `SPECIFICATION_NOT_MODEL_EVALUATED` to `SHADOW` to `CERTIFIED` using a deterministic 70/30 tune/cert split: pooled isotonic recalibration with centered question shifts is fitted strictly on the 70% tune split, Learn-Then-Test picks `tau*`, and the final fitted pipeline is certified once on the untouched 30% held-out split under exact one-sided Clopper-Pearson and Holm-Bonferroni bin bounds. Sentinel failure rates above 1% suspend the cell. `qdecide calibrate --dry-run` reports without modifying the database; promotions happen only in `/v2/calibration`. A metered `N=30` drift canary (`qdecide canary run`, schedulable weekly via `qdecide canary install-agent`) checks pinned states, sentinels, and ordinal score-confidence drift, suspending only matching provider/model certified cells on shifts `|d̄| >= 0.015`, sentinel failures, confidence drift, or polarity flips.
- **Receipts are chained.** Each decision appends a SHA-256 hash-chained receipt (inspectable and verifiable in `/v2/receipts`) to a local SQLite store with owner-only permissions. Editing one entry breaks every later hash. As with all local state, a process running as your user can still rewrite the file; the chain detects accidental damage and casual edits, not a determined same-user attacker.

### Spend and provider limits

Paid calls reserve their estimated cost before HTTP is sent, by modality (text, image, audio, video, PDF), in a SQLite write-ahead-log ledger that counts integer nano-dollars (default monthly cap `$3.00`, soft cap `0.80`), and settle real usage afterwards. If a failure happens before HTTP leaves the machine (`http_sent=False`), the reservation is refunded cleanly (`refunded_pre_send`) so spent balance stays zero. If real usage is missing after send, settlement falls back conservatively (`settled_conservative`). An `UNDER_RESERVATION` latch stops further paid calls if real tokens exceed the reservation and can be cleared only in `/v2/ledger`, which also sweeps stale reservations and reports per-modality `T_reserve / T_billed` reservation honesty telemetry. A monthly cap breach is committed before the failure is reported. The Gemini Decision 2 adapter posts once over HTTPS to its fixed endpoint (`generativelanguage.googleapis.com`, model `gemini-decision-2`), maps HTTP 400 safety and validation codes to typed `GD2_BLOCKED_*` / `GD2_INVALID_REQUEST` errors without echoing response bodies, and never retries a call that may already have been billed. Its key is stored in the **macOS Keychain** under service `ai.qualixar.adl.gemini-decision-2` (entered in `/v2/keys`, never in chat); environment variables (`GEMINI_API_KEY` or `GOOGLE_API_KEY`) are a secondary fallback surfaced by `qdecide doctor` (`gd2_key_source`). Keys never appear in errors, receipts, or logs.

### User policy, Decision Console, and overlay packs

The user-level policy ships `enabled: false` and is managed exclusively through the loopback Decision Console (`qdecide ui`, `/v2/policy` and `/v2/*` routes, reusing the same one-time admin launch token, `adl_setup` admin cookie, CSRF and Host/Origin checks as the setup wizard). Single-approval links opened via `qdecide ui --approve <id>` mint a separate `adl_approval` cookie scoped strictly to one approval ID and one permitted decision; admin routes refuse `adl_approval` cookies with HTTP `403`. Agent tool responses receive only the read-only preview link (`/v2/approvals/<id>`, zero bearer token). There is no CLI `approve` or `promote` command. Single-use approval grants are HMAC-signed (`ai.qualixar.adl.approval-hmac` / deterministic `0600` local key) and bound to the canonical request snapshot digest. A folder with its own approval keeps that approval, and a revoked or refused folder never falls back to the user-level policy. [User overlay packs](USER_OVERLAYS.md) can add recipes but cannot shadow a built-in recipe, follow a symlink, carry group/world write bits, or exceed 256,000 bytes per file or 128 recipes in total. Invalid sibling pack files are quarantined and reported in `qdecide doctor` and `/v2/overlays` without blocking valid packs.

## Components and where they run

| Component | Runs where | Network |
|---|---|---|
| MCP server (`launch-jev`) | A local process the host starts, under the user's account | None of its own. It talks to the local service |
| Local service ("broker") | A local process per approved folder, started on demand and reached over a private local socket. `jev stop --workspace <folder>` stops it | Makes the provider calls listed below, and only those |
| Host hooks (Claude Code, Codex, Antigravity, Hermes) | Short-lived local processes on host events | None of their own |
| Setup page and recipe workbench | Loopback pages on `127.0.0.1`, on a random port with a per-session token, opened in the user's browser | Loopback only |
| Optional local Laya | A separately installed, pinned model on an Apple-Silicon Mac, run in a macOS deny-by-default sandbox with no network in the tested configuration | None when deciding. `jev laya-install` downloads from github.com and huggingface.co once |

## Where a decision goes

The user chooses one mode per approved folder in the setup page.

| Mode | Processor | Text that may be sent |
|---|---|---|
| Jev public | TypeSafe **or** OpenRouter, the user's choice | Public text. Email addresses and home-folder paths are refused |
| Jev reviewed internal | Same | Minimized internal text. Emails and paths are allowed |
| Jev maximum | Same | Reviewed workspace text, including client or confidential text **only if the user has authority to share it**. Needs an extra confirmation in the setup page |
| Jev + Laya | The hosted provider for requests marked `public` or `internal-minimized`; local Laya for requests marked `restricted` | Split per request. A `restricted` request to `jev_route`, `jev_verify`, `jev_rerank`, `jev_review_diff` or `jev_recipe_try` (and `jev_typed_decide` with `provider: "laya-mlx"`) is decided on the Mac and never sent to the hosted provider |
| Laya only | Local Laya only | Nothing leaves the Mac. No hosted call is possible |

Hosted endpoints and models are fixed in code: `https://api.typesafe.ai/v1/systemone` (model `jev-1.13.0`) and `https://openrouter.ai/api/alpha/decisions` (model `typesafe/jev-1.13`). A request is an HTTPS `POST` with a body of `model`, `state` and `questions`, a bearer key, and the user agent `Qualixar-Jev-Decision-Layer/<version>`. A changed provider profile is refused (`PROVIDER_PROFILE_CHANGED`). A request never switches between hosted and local on its own: Jev-only modes do not fall back to Laya, and Laya only never calls a hosted provider. A failed hosted call is not retried, because the attempt may already be billed.

In Jev + Laya, the assistant chooses the `data_classification` of each request, and it cannot exceed what the approval allows. The session guidance in Claude Code, Codex and Antigravity for a Jev + Laya approval tells the model to mark private or client content `restricted`. That is a judgment the assistant makes about the text, not a detector: for a folder that holds only client material, **Laya only** is the safer choice.

## What each tool sends

| Tool or event | Sent to the processor | Consent required |
|---|---|---|
| `jev_route` | The task text (up to 4,000 characters) and candidate descriptions (up to 12 × 250) | An approved folder **and** the **Advisory Jev tools** option |
| `jev_verify` | Source text (up to 20,000 characters) and extracted field values (up to 32 × 2,000) | Same |
| `jev_rerank` | The query (up to 2,000 characters) and passages (up to 12 × 1,200) | Same |
| `jev_review_diff` | The goal (up to 1,000 characters) and diff (up to 16,000) | Same |
| `jev_recipe_try` | The recipe's input fields and question | Same |
| `jev_typed_decide` | Caller-supplied state and questions (up to 60 questions) | Same |
| `jev_reduce` | The goal and the supplied text, split into blocks (at most 48). In hosted modes these go to the hosted provider | An approved folder only. **The Advisory Jev tools option is not required** |
| `jev_prepare`, explicit call | Nothing, unless automatic prompt guidance is on. Otherwise it builds a local shortlist from file names | An approved folder |
| Automatic prompt guidance (off by default) | Up to 24 prompt words and up to 12 file or skill *names*, never file contents | A separate opt-in in the setup page, on top of Advisory Jev tools |
| Codex tool-output reduction (`PostToolUse`) | Only to local Laya, never to a hosted provider | A folder whose text reduction is routed to Laya |
| `jev_recipe_selftest`, `jev_recipe_catalog`, `jev selftest`, `jev doctor` | Nothing. Offline | None |

Terms and file names can still disclose project information. Use automatic prompt guidance for restricted work only when the chosen provider scope and your review permit that transfer. A provider failure leaves the host in control and is never replaced with a simulated answer.

## What is screened before anything leaves

Every hosted request, and every response, is checked against one fixed set of patterns, shared by every tool. A match blocks the whole request (`SENSITIVE_PAYLOAD_NOT_SENT` or `INPUT_DATA_BLOCKED`) and nothing is sent:

- private keys of any type (RSA, EC, DSA, OpenSSH, encrypted PKCS#8, PGP, PuTTY);
- a named credential given a value, in code, JSON, YAML, INI, TOML or `.env` form: `password`, `passwd`, `secret`, `api_key`, `access_key`, `private_key`, `client_secret`, `auth_token`, `access_token` and similar names, including prefixed ones such as `DB_PASSWORD` or `aws_secret_access_key`, and a one-word password on its own line (`password: meadowlark`). Code that only reads a credential (`password = input()`, an environment lookup), schema words (`password: required`) and obvious placeholders (`${DB_PASSWORD}`, `<your-key>`, `changeme`, `user:password`) are not blocked. In a JSON or translation file, a single dictionary word such as `"password": "Passwort"` is treated as a label;
- `Authorization: Basic …` and `Bearer …` values, `curl -u user:secret`, a password inside a URL (including `redis://:secret@host`), and a container registry `auth` field;
- common token formats: OpenAI and Anthropic (`sk-…`), GitHub (`gh…_`, `github_pat_…`), GitLab (`glpat-…` and the other GitLab token types), AWS and Amazon Bedrock keys, Slack tokens and webhooks, Microsoft Teams webhooks, Google API keys and OAuth tokens, Stripe, npm, PyPI, Hugging Face, SendGrid, Shopify, Linear, Notion, Postman, PlanetScale, Grafana, Heroku, HashiCorp Vault and Terraform, DigitalOcean, Databricks, Docker Hub, Figma, Sentry, Twilio and about thirty more documented prefixes, JWTs, Azure AD client secrets, and Azure `AccountKey=`, `SharedAccessKey=` and SAS signatures;
- URLs on `.internal`, `.local`, `localhost` or loopback addresses, and private IPv4 ranges;
- any object key named like `password`, `secret`, `api_key`, `credential`, `private_key` or `token` that has a value, except the option labels of a choice question (a triage label named `password` is a category);
- the active provider key itself;
- **in public scope only:** email addresses and home-folder paths.

Text is checked as written, with invisible characters removed and look-alike characters normalised (so a zero-width space cannot split a key), and once more URL-decoded.

**Limits.** This is a pattern screen, not DLP. It does not recognize names, client identifiers, contract terms, confidential source code, or secrets in unusual formats. The data scope is chosen by the user in setup; within that scope, the assistant decides what text to include.

## Credentials

- Hosted keys are typed by the user into the loopback setup page or Decision Console (`/v2/keys`), never into chat or a tool argument. They are stored in the **macOS Keychain** under the service `ai.qualixar.adl.gemini-decision-2`, `ai.qualixar.adl.typesafe`, or `ai.qualixar.adl.openrouter`.
- Local HMAC signing secrets for single-use approvals and test attestations use Keychain services `ai.qualixar.adl.approval-hmac` and `ai.qualixar.adl.attestation-hmac` (with `0600` local fallback when Keychain is unavailable).
- Folders approved from the terminal with `jev enroll` (or headless CI runs) can read keys from `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `TYPESAFE_API_KEY`, or `OPENROUTER_API_KEY` environment variables instead; `qdecide doctor` reports `gd2_key_source` and warns when env fallback is active.
- Keys are never written to receipts, logs or model-facing output. Error messages are fixed codes.

## What is stored locally, and for how long

All state is per user, under `$XDG_STATE_HOME/qualixar-jev-decision-layer/` (by default `~/.local/state/qualixar-jev-decision-layer/`), in owner-only directories and files, with one sub-folder per approved folder. Private state protects the Jev leaf directory and files on the supported macOS runtime. Code already running as the same user can read or change it; that is outside the product's tamper-resistance claim.

| Item | Contents | Kept for |
|---|---|---|
| `policy.json` | The approval: mode, provider, data scope, limits, expiry, options | Until it expires or is revoked. A revoked approval stays as a record so that a parent approval cannot reopen the folder |
| Decision receipts | Digests of the request and evidence, provider, model and the typed answers. For the typed tools the input text itself is **not** stored | `retention_days`: 7 by default, 30 at most, pruned hourly while the local service runs. **Deleted at once when you revoke the folder.** An expired folder's receipts are aged out by its own retention whenever any Jev service runs |
| Reduction records (`jev_reduce`) | The **full original text**, for exact recall, plus digests. The context tool keeps omitted text in this private receipt; do not treat a reduced view as a new source of truth | Same retention |
| Legacy workflow records (`jev_evaluate`) | The submitted state and questions | Same retention |
| Codex prompt goals | The session's prompt text (up to 4,000 characters), after the screen | Same retention; ignored after 24 hours |
| Answer cache | Typed answers, keyed by request digest | 10 minutes by default, 1 hour at most |
| Daily counters | Date, call count and byte count per approval | Not pruned. Numbers only |
| Local Laya install | Jev's own Python environment, the pinned model files, their hash manifest and the install record (`mlx-env/`, `laya-models/`, `mlx-installation.json`) | Until you delete them |

Removing the plugin does **not** delete this folder or the Keychain items (see [Remove or roll back](ROLLBACK.md)).

## Approvals: created, expired, revoked

- **Created only by a person.** The assistant can *open* the setup page (`jev_setup`), but never receives its address: the page opens from a one-time 256-bit link handed to the browser alone, and a copied or replayed link is refused. A person at a terminal running `open-setup` is shown the link to paste if no browser opens. Another program that finds the port gets no session. The link can briefly appear in the browser opener's process arguments, and a same-user program that reads browser history is outside this boundary. The approval needs the user to review the scope and tick a confirmation. Jev maximum needs a second confirmation, and covering sub-folders ("child coverage") another. The terminal path (`jev enroll`) needs an interactive terminal and typed confirmations (`ENABLE`, then `COVER CHILDREN`); a non-interactive run is refused with `PRIVATE_TERMINAL_SETUP_REQUIRED`.
- **Scope.** One approval per folder or Git repository root. A descendant grant is a separate consent from the workspace itself: it is off unless the setup review or `jev enroll --cover-descendants` records it, and it can never be attached to a home folder or a filesystem top such as `/`, `/Users` or `/tmp`. A child with its own policy or a local refusal is outside that grant, and so is everything inside that child: a folder with its own narrower approval (for example Laya only) is never overridden inside by a broader parent. Its subfolders are covered only if its own approval covers them. Hosted calls still follow the grant's data scope.
- **Expiry.** 1–365 days, 365 by default. After expiry, calls fail with `AUTO_DISABLED_OR_EXPIRED`, and Claude Code sessions are told once that no approval is active. An expired child approval falls back to an approved parent.
- **Revocation.** `jev revoke --workspace <folder>` takes effect at once: it waits only for decisions already in flight, no new one starts, and a request for that folder that was already queued is refused before any provider call. A revoked or refused folder stays off for everything inside it, even when a parent folder is approved, and revoking deletes the receipts, cached answers and prompt goals Jev stored for it. On a Mac the folder may be typed in any letter case. Refusing a folder does not stop an assistant working in an approved parent from reading files in it and passing their text as content; keep such folders out of approved parents. A folder no approval covers cannot be refused in advance: revoke then returns `WORKSPACE_NOT_ENROLLED` and records nothing.
- **Changes.** Reopening setup shows the current and proposed scope side by side. A concurrent change is detected and refused (`POLICY_CHANGED`).
- **Local Laya is off until chosen.** `local_laya_enabled` ships false. Laya modes can be chosen only after `jev laya-install` has verified a pinned install, and enabling Laya against an unverified install is refused with `LOCAL_ROUTE_NOT_ATTESTED`. Installing this package does not activate a local model for anyone.

## Limits

Defaults per approval, adjustable in setup within the bounds shown: **1,000** calls per day (1–100,000), **20 MB** per day, **48 KB** per request (1–100 KB), and a **12 s** timeout (1–30 s). A request that reached the provider counts against the limit even if it then failed.

## Local Laya, for restricted or client data

Laya is the route for material that must not leave the Mac. `jev laya-install` installs the Laya runtime from github.com at a pinned commit, into Jev's own Python environment, and the model from huggingface.co at a pinned revision, or copies it from a folder or a Hugging Face cache snapshot of that revision. It hashes every model file, refuses a weights file that does not match its pin, and records the install only after the same verification the setup page runs. The process uses a macOS deny-by-default sandbox and a no-network inference path in the tested source bundle. That does not establish protection against hostile code already running as the same user, nor prove a particular GPU execution path. Model weights are not distributed in this repository.

## What an administrator can control

| Goal | Control |
|---|---|
| Block the Claude Code plugin, its commands, hooks and tools | Claude Code managed settings: leave the marketplace out of `strictKnownMarketplaces`, or list it in `blockedMarketplaces` |
| Allow it, including its hooks, where only managed hooks may run | Managed `extraKnownMarketplaces` and `enabledPlugins: {"qualixar-jev-decision-layer@qualixar": true}`. The exact JSON is in [Enterprise-managed Claude Code](HOSTS.md#enterprise-managed-claude-code) |
| Block or allow only the tools | `allowedMcpServers` / `deniedMcpServers`, as described in the same section |
| Prevent any hosted processing | Block egress to `api.typesafe.ai` and `openrouter.ai` at the proxy. Hosted calls then fail and nothing falls back. Laya only keeps working |
| Allow hosted processing through one processor only | Allow only that host at the proxy |
| Remove stored keys | Delete the Keychain items named under [Credentials](#credentials) |
| Audit use on a machine | `jev stats --workspace <folder>` (counters), `jev doctor --workspace <folder>` (offline check), receipts through `jev recall` |

**Not available in this release:** a central, administrator-enforced Jev policy, for example "Laya only for everyone", "at most 30 days" or "no Jev maximum". Mode, expiry and limits are chosen per user in the setup page. To enforce them, use the network and host controls above.

## Safe defaults for teams

A one-page rule set for rolling Jev out to a team.

**1. One folder per sensitivity level, never one approval for everything.**

| Folder holds | Choose | Why |
|---|---|---|
| Public material: published posts, open-source code, synthetic examples | **Jev public** | Only public text may leave. Emails and home paths are refused |
| Internal, non-client material: plans, internal docs, your own code | **Jev reviewed internal** | Minimized internal text goes to the hosted provider you chose |
| **Client, customer, personal or contract material** | **Laya only**, on an Apple-Silicon Mac after `jev laya-install`. Otherwise **do not approve the folder** | Nothing leaves the machine. The secret screen does not recognize client names or contract terms |
| Mixed material where only some decisions are sensitive | **Jev + Laya**, only if the team understands that the assistant marks each request | Only requests marked `restricted` stay local |

Do not use **Jev maximum** for client material unless the data owner has agreed that it may go to that provider. Your own checkbox in setup is not the data owner's permission. Do not approve a parent folder with child coverage if client projects sit inside it; approve the other folders one by one. If you already approved the parent, revoke each client sub-folder at once with `jev revoke --workspace <sub-folder>`: that records a refusal, and the sub-folder stays off under the approved parent.

**2. Settings in the setup page.**

| Setting | Team default | Reason |
|---|---|---|
| Advisory Jev tools | On for developers; on for others after their first session | Without it, only file shortlists and text reduction work |
| Automatic prompt guidance | **Off** | It sends prompt words on eligible prompts and uses the daily budget. Turn it on only after checking that it helps |
| Approval length | **90 days** for internal folders, **30 days** for anything sensitive, rather than the 365-day default | Short approvals get reviewed again |
| Daily calls and bytes | The defaults (1,000 calls, 20 MB), or lower for a pilot | Limits bound cost and exposure |
| Provider | One processor per team, recorded in your supplier register | Two processors means two sets of terms to review |

**3. Host settings.** For Claude Code, allow the marketplace and force-enable the plugin in managed settings if hooks must run under `allowManagedHooksOnly`. Let `permissions.allow` auto-approve only the offline tools (`jev_auto_status`, `jev_recipe_catalog`, `jev_recipe_selftest`), and keep the text-sending tools on "ask" during a pilot. To keep hosted processing off for a group, block the two provider hosts at the proxy.

**4. Working rules for everyone.**

1. Jev answers are advice. Nobody skips a review, a test or an approval because Jev agreed.
2. Never paste keys, passwords or client identifiers into a prompt that may reach Jev.
3. `unknown` means "decide yourself". Do not rephrase until you get the answer you wanted.
4. Send the excerpt that matters, not whole documents.
5. After every plugin upgrade, re-register Jev for the Claude desktop app, VS Code and Antigravity (see the [README](../README.md#install-and-upgrade)).

**5. Before calling a pilot a success.** A passing offline self-test only proves the checking logic is intact. Judge Jev on your own tasks: a small labeled set, the same prompts with and without Jev, and an independent check of the outcome. The project makes no measured savings claim, and neither should a rollout note.

## Known boundaries

- Release 2.0.0 is supported and verified on macOS, with the Keychain for hosted keys. Linux remains experimental and unverified. Windows implementation code remains in the tree but is unreachable through the broker entry point, because its native private-state contract did not pass CI.
- The provider's own data handling is governed by that provider's terms, not by this project. Review them before choosing a hosted mode for internal text.
- Thresholds are demonstration defaults. No recipe has been evaluated against labeled provider answers. The v2 starter recipes ship as `SPECIFICATION_NOT_MODEL_EVALUATED` for the same reason.
- The v2 checks (three-valued composition, the visual screen, the provenance gate) lower the risk of a steered or careless answer. They are not proof that a decision is correct, and they have not been run as native host turns.
- Writing into a user's files is bounded and reversible. Host registration merges one `qualixar-jev` entry into a host configuration rather than replacing it, refuses a file it cannot parse instead of discarding settings it cannot read, never follows a symlink, and defaults to a preview that writes nothing.
- Browser choice is limited to observed controls in an already authorized tab. A page can change between observation and action, so the bridge checks freshness and returns uncertain or consequential actions to the host. `DONE` still requires independent inspection. The automatic completion collector is disabled.

## Checks a reviewer can run without a key

```sh
plugins/qualixar-jev-decision-layer/scripts/jev selftest                              # every shipped synthetic case, offline
plugins/qualixar-jev-decision-layer/scripts/jev doctor --workspace /absolute/folder   # offline diagnosis
plugins/qualixar-jev-decision-layer/scripts/jev host-register --host claude-desktop   # prints the planned change, writes nothing
```

## Reporting a vulnerability

Report a suspected vulnerability without including live credentials or private user material in a public issue.
