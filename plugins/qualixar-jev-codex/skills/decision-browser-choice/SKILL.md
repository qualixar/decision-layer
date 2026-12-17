---
name: decision-browser-choice
description: Use the Decision Layer selectively to choose among safe, observed controls in an authorized host browser tab; works with the current native browser interface without a separate browser runtime.
---

# Selective browser choice

Use the host's available native browser or Computer Use interface to observe the live tab. The user and host authorize browser access; this skill grants no new permission. Never pass cookies, credentials, hidden fields, full-page dumps, screenshots, or account details to the Decision Layer.

**No Decision Layer call** when one visible safe control clearly serves the goal, or when a deterministic rule already decides it. For example, a cart-flow test calls for “Add to Cart,” not “Buy Now.” Calling a model for that choice adds overhead. Use the Decision Layer only when at least two plausible, safe observed controls need semantic judgment and a wrong turn could cost more work than one bounded request.

For a single ambiguous choice, call `decide_route` (or `jev_route` in `legacy` profile) with a concise `need` and candidates copied from the current visible safe controls, each with `{"id", "description"}`. If `decide_route` returns `SHORTLIST` or `MUST_ASK`, present the Decision Console `approval_url` (or host elicitation picker) so the human picks the control directly; never invent missing inputs or auto-click consequential controls.

Keep an in-turn table from each candidate ID to its *observed* native browser control. A Decision Layer answer is advice, never a selector, coordinate, script, permission, or instruction to execute. Reject unknown, blocked, unavailable, unsafe, or stale choices. Before acting, re-observe enough of the page to confirm that the selected control still exists with the same label and purpose; after acting, re-observe the result. If the page changed, rebuild the table or hand control back to the host—never click an old element index.

Do not offer purchase, checkout, payment, credential, account-permission, or irreversible submission controls to the Decision Layer as executable candidates. The host's normal confirmation rules still apply to any consequential action, including an explicitly requested cart mutation. Text entry uses only user-provided or independently verified text through the native browser tool; the Decision Layer does not generate form values. Stop when the stated browser goal is visibly verified, and preserve the original browser state when the task calls for a temporary test.

The older `bridge.mjs` remains an optional, navigation-link-only compatibility artifact for environments that support it; it cannot auto-click cart, form, account, checkout, or payment controls. It is not required for this skill or evidence of current Codex Desktop browser interception. A smaller decision payload may reduce model context, but token, cost, and time savings require matched end-to-end measurements.
