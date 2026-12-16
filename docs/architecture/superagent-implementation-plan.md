# Kohaku SuperAgent implementation plan

**Updated 13 December 2026 · Increments 1–5 integrated · Automated exit checks passed**

[Architecture v3](superagent.md) governs this plan. The source baseline is
`staging` at `a128d3ab7a4730b92457006723b0e2a14a188c33`.
Follow the [design constraints](../../.agent/design.md), [security boundaries](../../.agent/security.md)
and [A3 session contract](a3/future-harness-extension.md#session-coordination-and-subagents-are-separate-layers).

## Implementation status & cross-device handoff

### Increment & work-package progress

| Increment | Branch | Status | Work packages | Verification summary |
| --- | --- | --- | --- | --- |
| **1 · Observe** | `feat/superagent-inc1` (`fc12c8e03`) | **DONE (Exit Gate 1 PASS)** | WP-1, WP-2, WP-3, WP-4, WP-5 | 162 Python tests, 2,311/2,313 WebUI tests (2 pre-existing `staging` failures from `acd37222d`), `ruff` 0, `basedpyright` 0, WebUI build pass. Zero LLM calls / zero transcript scans per Projects read. |
| **2 · Record** | `feat/superagent-inc2` (`6ba332137`) | **DONE (Exit Gate 2 PASS)** | WP-6, WP-8 (Wave 1); WP-7A, WP-7B (Wave 2) | 288 Python tests, 65 Inc 1+2 WebUI tests, all 10 locales aligned, `ruff` 0, `basedpyright` 0, WebUI build pass. Covers crash replay, direct-input conflict, decision corrections, `/new` reconnect, shared snapshots, and Acme/Home→Beacon memory/Dream isolation. |
| **3 · Suggest** | `feat/superagent-inc3` (`b1567d15a`) | **DONE (Exit Gate 3 PASS)** | WP-9A, WP-9B, WP-10 | 273 Python tests, 72 Inc 1–3 WebUI tests, all 10 locales aligned, `ruff` 0, `basedpyright` 0, WebUI build pass. Suggest-only `propose_work_action`, `lookup_project_work`, `delivered_presentations` card binding, `superagent.model_routing` config + Settings UI, A3–A6 eval harness, optional `PriorityProvider` experiment. |
| **4 · Deliver** | `feat/superagent-inc4` (WP-13A merge `237d277d8`) | **DONE (Exit Gate 4 PASS)** | WP-11, WP-12, WP-13A/B, WP-15 overlap guard | 381 focused Python tests, 65 WebUI tests, WebUI build, Ruff and basedpyright on changed Python files passed. |
| **5 · Create** | `feat/superagent-inc5` | **DONE (Exit Test 5 PASS)** | WP-14, WP-15 and shared gateway/UI | 673 focused Python tests, 69 WebUI tests, production build and changed Python file lint passed. [Validation and remaining checks](#increment-5-verification) |

**What these gates did not verify.**
- Exit Gate 3's routing scores come from a deterministic rule-based evaluator standing
  in for a model, and the A6 latency comparison uses simulated provider latency. They
  show the harness and the rules work, not how a live model routes.
- No increment was verified on a physical Desktop or Mobile device, or with a live
  provider. "PASS" means the automated tests listed above passed.
- Later fixes are tracked in [SuperAgent defect improvements](superagent-defect-improvements.md).


### Detailed work-package tracker

- [x] **WP-1** — Shared live working direction (`kohaku/agent/run_control.py`, `webui/src/lib/run-state.ts`, `working-focus.ts`)
- [x] **WP-2** — Authoritative settlement summary, crash-lease metadata & approval reads (`kohaku/session/source_store.py`, `kohaku/agent/loop.py`)
- [x] **WP-3** — SQLite `WorkStore` (Schemas V1–V6) & read projection (`kohaku/projects/store.py`, `models.py`, `protocols.py`, `projection.py`)
- [x] **WP-4** — Desktop HTTP, `projects.invalidated` coalescing, sidebar `home_session_key` & Mobile v1 read bridge (`kohaku/projects/invalidation.py`, `kohaku/webui/ws_http.py`, `kohaku/remote/*`)
- [x] **WP-5** — Kohaku Home default entry, live work strip, `ProjectsView`, freshness & Mobile read bridge (`webui/src/components/home/`, `projects/`, `hooks/useProjectsOverview.ts`)
- [x] **WP-6** — Generic `ToolExecutionIdentity` (`turn_writer.py`, `context.py`, `runner.py`), `operation_receipts` (`receipts.py`) & linked-worker-only `report_work_update` (`reporting_tool.py`)
- [x] **WP-8** — Reuse policy (`reuse_policy.py`), global memory/Dream/FTS5 isolation (`memory_guard.py`, `memory_pipeline.py`) & immutable SHA-256 shared snapshots (`shared_artifacts.py`)
- [x] **WP-7** — Single owner mutation service (`mutations.py`), direct-input conflict guard, decision corrections, `/new` reconnect, Desktop+Mobile `MutationEnvelope` contracts & shared `WorkQuestionCard` across Projects/Home/chat
- [x] **WP-9** — `superagent.model_routing` config & Settings UI, `delivered_presentations` card binding (`presentations.py`), bounded turn-only `RuntimeContextProvider` (`context_provider.py`), main-assistant-only `lookup_project_work` / `propose_work_action` (`assistant_tools.py`) & `WorkProposalCard`
- [x] **WP-10** — A3–A6 routing evaluation corpus & harness (`routing_eval.py`) and optional provider-scoped `PriorityProvider` experiment (`kohaku/providers/priority_provider.py`). Evaluation helpers now live in `tests/projects/routing_eval_harness.py` and `tests/providers/priority_provider_harness.py`; neither is a production module.
- [x] **WP-11** — Destination-owned durable routed queue (`kohaku/session/routed_queue.py`), `RoutedActionEvidence` (`input_attempt.py`) & isolated one-action model admission (`loop.py`)
- [x] **WP-12** — Pre-write `checkout_overlap.py` guard & correction-safe `dispatcher.py`
- [x] **WP-13** — Delivery status UI, owner confirmation and withdrawal, HTTP/Mobile contracts, gateway recovery and Exit Test 4
- [x] **WP-14** — Recoverable session launch reservations & atomic successor replacement (`lifecycle.py`)
- [x] **WP-15** — Owner-authorized Git worktree creation & Exit Test 5

### Frozen contract documents

- Increment 1: [`docs/architecture/superagent-inc1-api-contract.md`](superagent-inc1-api-contract.md)
- Increment 2 Wave 1: [`docs/architecture/superagent-inc2-contract.md`](superagent-inc2-contract.md)
- Increment 2 Wave 2: [`docs/architecture/superagent-inc2-wp7-contract.md`](superagent-inc2-wp7-contract.md)
- Increment 3: [`docs/architecture/superagent-inc3-contract.md`](superagent-inc3-contract.md)
- Increment 4 Wave 1: [`docs/architecture/superagent-inc4-contract.md`](superagent-inc4-contract.md)
- Increment 5 handoff and prompts — [WP-14 and WP-15](superagent-inc5-contract.md)

### Increment 4 verification

The [exit matrix](../../tests/projects/test_exit4_dispatch_matrix.py) terminates a
subprocess at five boundaries for each of start, steer and next turn. It reopens
both stores and checks receipt replay and effects. The live gateway tests race
two operation IDs for the same step in each mode, verify a single delivery
and preserve a direct turn's separate preset. Desktop HTTP and Mobile transport
are tested separately. The matrix also covers correction order, Stop, reset,
replacement and intervening direct input. Dispatch remains opt-in.

### Increment 5 verification

WP-14 (`e6ddf8613`) and WP-15 (`41d8b1dde`) were merged into the integration
branch. Gateway integration is in `5b32102ab` and the shared UI in `4dd4200d5`.

- [Lifecycle tests](../../tests/projects/test_lifecycle.py) cover process interruption,
  recovery, competing replacements, late results and preserving old assignments.
- [Worktree tests](../../tests/projects/test_worktree.py) use real temporary repositories.
  [Gateway tests](../../tests/webui/test_projects_creation_http.py) cover the separate
  checkout and session confirmations, an owner confirmation through the Mobile edge,
  non-owner denial, pending reads, a background writer, scoped Sandbox metadata,
  explicit reconciliation and continued access to the predecessor.
- [Helper test](../../tests/projects/test_exit5_helpers.py) attaches two ordinary
  delegated children to new sessions. Stopping one releases the single occupied
  provider slot to the other. The test uses a controlled provider.
- The focused Python run included Stop, approvals, Sandbox, session mode, dispatch,
  routing and remote contracts. The final owner-read adjustment passed 15 targeted
  tests. The shared UI suite covered stale controls, native resume and reconnect.
  No physical device or live provider was used.
- Full-source basedpyright before and after integration reported 1,605 errors and
  10 warnings in this environment. The signature comparator found zero new
  diagnostics against merge `5e8d69f5d`. This is not a strict-zero or full-suite
  checkpoint.

### Resume on another device

From a clean clone, use the integrated branch. Both task branches are historical.

```bash
git fetch origin
git switch feat/superagent-inc5
git pull --ff-only
```

For device acceptance, use a disposable trusted repository as a project folder.
In Projects, review and confirm a Git worktree, then separately select that
checkout under New session. Verify the idle session opens, replace it and check
the original chat remains available. Hide and reopen Desktop and suspend and
resume paired Mobile during a confirmation. Check for a single result or a
pending receipt. Use Reconcile on the existing request before trying a new one.
Keep automated continuation disabled. Promotion to staging remains separate.

## Overview of all five increments

**Start with WP-1.** Prove that the same safe working direction reaches chat
and Projects. The first milestone is an internal read-only experiment. Keep
later capabilities disabled until their dependencies and exit tests pass.
Two safeguards come early. Build the WP-8 isolation checks before linking
real work in Increment 2. Build the WP-15 overlap check before the first
coordinated edit in Increment 4.

| Increment | What the owner can do | Work packages | Evidence required to advance |
| --- | --- | --- | --- |
| [1 · Observe](#increment-1--observe-existing-sessions) | Open Projects with chats closed. See progress and what needs attention. Open a real chat. | WP-1–5 | Chat and Projects agree through missed events, restart and wake. Reads add zero model calls or transcript scans. |
| [2 · Record](#increment-2--record-work-and-decisions) | Link existing chats, review results, answer questions, correct decisions and share selected evidence. | WP-6–8 | Reports survive retries. Direct input stays attributable. No unintended transfer between projects. |
| [3 · Suggest](#increment-3--suggest-the-destination-and-model) | Ask Kohaku about progress or see which session, action and model it proposes for a follow-up. | WP-9–10 | Replay scores the actual proposals. Ambiguous or stale input cannot produce an actionable suggestion. |
| [4 · Deliver](#increment-4--deliver-one-confirmed-action) | Confirm a start, steer or later turn in an existing session. See what the destination accepted. | WP-11–13 | Each mode survives competing input, corrections, lost acknowledgements and restart independently. |
| [5 · Create](#increment-5--create-and-replace-sessions) | Ask Kohaku to create or replace a worker and choose isolation for overlapping edits. | WP-14–15 | One recoverable allocation per request. One successor per replacement. Direct access and ordinary helpers remain intact. |

**One request across the five increments**

The owner says “Use the comparison in the cost section once we have a budget.”

1. Projects shows Research checking support fees and Drafting waiting on costs.
2. The owner saves RM 25,000. When Research reports comparison v2, the cost
   step becomes ready. Drafting can keep writing the introduction.
3. Kohaku proposes **Drafting · After this turn · comparison v2 · RM 25,000**
   and displays the selected model. The owner can change or dismiss the proposal.
4. Confirmation submits it once. Only the destination can say **Queued**.
   A correction to RM 22,000 before authorization holds the old instruction.
   A later correction flags the potentially affected draft for review.
5. If Drafting is no longer usable, Kohaku offers a replacement with just
   the authorized inputs. A busy worker alone is insufficient reason to replace it.

**Unattended continuation is a separate decision after Increment 5.** In this
plan, “once ready” means track the inputs and offer the next action. Tell the
owner this when accepting the request.

**First candidate for everyday use.** Increment 2 delivers the
project overview with real results, questions and history. It remains useful
even if routing needs more evaluation. Increment 3 adds the assistant's
understanding of that map. Increment 4 is the first time Home can deliver
an instruction to an existing worker. Increment 5 completes the dynamic
session lifecycle.

## What stays constant

- **One private owner** uses Desktop and paired Mobile. External channels and
  shared projects across users remain out of scope. Manual chats stay available.
- **Kohaku Home** is the default entry. The main assistant answers small
  requests inline and proposes independent work when continuity, isolation
  or sustained execution helps. Working sessions retain normal tools, direct
  input and their own subagents. A project can span folders or have none.
- **Reasoning** stays in ordinary agent turns. The gateway assembles the
  project overview, checks commands, renders receipts and resolves structured
  references without a new model. Free-text interpretation can use the main
  model. A worker report may add a tool round. Measure that separately.
- **Authority** stays with existing owners. A link grants no permissions.
  Stop targets one run and its owned helpers. Stopping Home leaves independent
  workers running. A finished run never accepts an outcome on the user's behalf.

```mermaid
flowchart TD
    UI["Desktop and paired Mobile"] --> Read["Gateway project overview"]
    Home["Kohaku Home"] --> Read
    Read --> Work["Work records and action receipts"]
    Read --> Facts["Session state, direction, settlement and approvals"]
    Home --> Suggest["Propose a target and action"]
    Suggest --> UI
    UI --> Confirm["Gateway validates an owner action"]
    Confirm --> Work
    Confirm -->|"Confirmed send"| Owner["Destination session owner"]
    UI -->|"Direct chat and exact controls"| Owner
    Owner -->|"Routed action only"| Gate["Check permission to start"]
    Gate --> Work
    Owner --> Worker["Ordinary worker and helpers"]
    Worker --> Facts
    Worker -. "Report through gateway" .-> Work
```

The gateway composes `kohaku/projects/` with the runtime. Neither
`kohaku/session/` nor `kohaku/agent/loop.py` imports project policy.
Use small typed hooks at existing boundaries. A session owner may request
a short work-store check while retaining input order. No work transaction
waits for a session, model, tool, filesystem operation or network request.
Keep SQLite work off the event loop. Stop must remain responsive.

## Increment 1 — Observe existing sessions

**Scope.** Use the four [example chats](superagent.md#the-behavior-to-preserve)
in an isolated test profile. Seed links, questions and results through test
setup. Observe actual turns, approvals and settlement. No production seeding
or link routes. Both clients offer read-only Projects and **Open chat**.
Keep Stop and approvals in their existing authenticated chat controls.

### WP-1 · One safe direction from the runtime to the screen

**First change.** Add a failing test for [parseRunState](../../webui/src/lib/run-state.ts#L18).
It currently drops a supplied `working_direction` and explicit null. Exercise
the same payload through live updates, history and reconnect.

| Input | Required display |
| --- | --- |
| Safe string for the current run | Show the identical bounded value on every authorized surface. |
| Explicit null | Clear the direction. A confirmed active run can still show “Running · direction unavailable”. |
| Field absent from an older server, malformed value or missing source proof | Treat direction as unavailable. Preserve independently valid run controls. Never reconstruct withheld text from chat. |
| Older sequence, retired run or mismatched origin | Discard the update. A verified settlement, reset or replacement retires the matching tracker entry. |

- Add `kohaku/agent/run_direction.py`. Bind one `RunDirectionTracker` entry
  to store identity, session key, incarnation, generation, turn and run.
  Keep sequence as an ordering check. Bind identity at the trusted turn
  boundary because [hook context](../../kohaku/agent/hook.py#L17) alone is incomplete.
- Observe completed public pre-tool notes in [both streaming paths](../../kohaku/agent/progress_hook.py#L170)
  without duplicating chat messages. Observe committed standalone and goal
  plan changes and clears in [plan.py](../../kohaku/agent/tools/plan.py) and
  [runtime_events.py](../../kohaku/bus/runtime_events.py). Prefer the current
  in-progress step, then the latest safe note for this run. Sanitize the
  entire candidate before extraction or truncation. Run the [amount, version,
  URL and command cases](../superagent-projects-and-routing.md#reuse-the-working-direction-from-the-chat).
  Suppress reasoning, partial text, raw tool output and unsafe fragments.
- Carry direction and ordering through [RunState](../../kohaku/bus/outbound_events.py#L34),
  [snapshot](../../kohaku/agent/run_control.py#L186), [wire encoding](../../kohaku/webui/outbound_wire.py#L364),
  [client types](../../webui/src/lib/types.ts#L128), parser, [live hook](../../webui/src/hooks/useKohakuStream.ts#L587),
  [hydration](../../webui/src/hooks/useSessions.ts#L879) and [active cluster](../../webui/src/components/thread/AgentActivityCluster.tsx#L261).
  Publish changes even when lifecycle state stays running. Test handles
  [without a steer mailbox](../../kohaku/agent/loop.py#L2515). Keep observation
  independent of steer capability. Compare assistant context in WP-9.

### WP-2 · Prove settlement and pending approvals

Use the [execution owner close](../../kohaku/session/execution_owner.py#L190)
and [source close transaction](../../kohaku/session/source_store.py#L876)
as the first places to test settlement. Trace the actual root turn and its
terminal disposition through success, failure, Stop and interrupted close.
Closing an owner alone cannot establish a completed user turn.

- Carry a trusted root-turn disposition into the canonical write that
  settles that turn. If close and turn settlement differ, use the actual
  settlement write. Never let a helper, maintenance close or bus notification
  overwrite the root's result. Preserve recovery flags on failed publication.
- Protect `last_settled_turn` in [reserved metadata](../../kohaku/session/persistence_metadata.py#L18).
  Record full origin, turn, run, source revision and order, settlement time
  and disposition. Preserve across same-origin compaction. Clear inherited
  settlement on reset or fork. Join to the assignment valid at that position.
- Extend [SavedSourceMetadata](../../kohaku/session/source_store.py#L158) with
  verified settlement and recovery status. [Browse validation](../../kohaku/session/session_mode.py#L1874)
  can lack a current proof after restart. Return unknown until normal source
  recovery can prove coverage. No transcript fallback, session creation
  or repair in Projects. Prove eventual recovery without opening a chat.
- Query [TurnApprovalRegistry](../../kohaku/agent/approvals.py#L24) by authorized
  control session while retaining the executing session, exact run and approval
  ID. Test native, external and child paths, revocation and resolution.
  Expose only safe display details. Missing coverage means unknown.

### WP-3 · Build the work store and read projection

Add `models.py`, `store.py` and `projection.py` under `kohaku/projects/`.
Use the [storage rules](#work-storage-and-identity) below. Fixture linking
uses [non-creating lookup](../../kohaku/session/manager.py#L3564). Join
authorized work records and current runtime facts, then recheck origin and
assignment before returning. Filter before counting, grouping or selecting
the most recent visible result.

Build one concise summary per project from confirmed advances, current work,
blockers and requests. Keep it visible when collapsed. Include outcomes with
no live session and linked sessions with no outcome. Count each outcome once.
Do not infer progress from idle counts or generate prose with a model.

| Example row | Current activity | Last confirmed progress | Next step or attention |
| --- | --- | --- | --- |
| Acme · Research | Checking support fees | Three quotes collected · 11:18 | Finish comparison for Drafting |
| Acme · Drafting | Writing introduction | Scope and timeline drafted · 10:52 | Owner to choose a budget for costs |
| Kohaku · CSV export | Testing 100,000 rows | Small-file test passed · 11:40 | Check row count and peak memory |
| Kohaku · Reconnect | Waiting for a phone | Emulator test passed · yesterday | Repeat on device. Latest run ended without a report. |

Match reports to the original assignment, origin, turn and run. Only show
“Run ended · result unconfirmed” with proven settlement and complete report
coverage. Otherwise show which fact is unknown. Preserve dated authorized
results and label failed or interrupted runs separately. A late report for
turn B can fill B's gap while C keeps running.

### WP-4 · Connect Desktop and paired Mobile

Compose in [gateway_runtime.py](../../kohaku/cli/gateway_runtime.py).
Serve `GET /api/projects/overview` and `GET /api/projects/{id}` through
[ws_http.py](../../kohaku/webui/ws_http.py). Add bounded, paginated
`projects.overview.read` and `projects.detail.read` to the
[operation contract](../../kohaku/remote/contracts/operations-v1.json),
[edge](../../kohaku/remote/edge.py), [handlers](../../kohaku/remote/operations.py)
and [Mobile read bridge](../../webui/src/lib/http.ts#L59). Require the paired
owner and applicable `chat.read` scope. Test denial, response limits, timeout
and revocation during delivery. Never bypass the bridge.

Send a coalesced, content-free `projects_invalidated` hint from gateway bus
subscribers to authorized clients via the existing WebSocket path. Register
the Mobile frame before use. A missing frame must be harmless. The
`useProjectsOverview` hook in WP-5 always revalidates visible data, including
all-idle pages. Proposed experiment defaults are a 5-second active refresh,
30-second idle refresh and expiry after two missed intervals. Measure and
adjust under [A2](#measurements-and-release-decisions). Pause while hidden.
Refresh immediately on open, focus, wake, reconnect, invalidation and access
change. Count age from the start of the last successful check. Discard
superseded responses and repeat a read invalidated in flight. On disconnect
or expiry, mark rows and totals stale and disable dependent actions. Evict
revoked data on denial or a filtered success, including cached detail views.

### WP-5 · Make the overview useful on both devices

- Add `ProjectsView`, `LiveWorkStrip`, shared client types and the overview
  hook. Wire shell navigation in [App.tsx](../../webui/src/App.tsx#L124)
  and invalidation in [kohaku-client.ts](../../webui/src/lib/kohaku-client.ts).
  Reuse [Sidebar](../../webui/src/components/Sidebar.tsx), the existing
  thread header, [composer](../../webui/src/components/thread/ThreadComposer.tsx)
  and [theme](../../webui/src/globals.css). Rename Settings → Folders & Projects
  to **Folders & Workspaces**. Preserve the Mobile drawer.
- Use the app icon and **Kohaku** as the default destination and ⌘⇧O target
  when enabled. Separate Home from [manual new chat](../../webui/src/App.tsx#L1747).
  **Chats +** creates a fresh ordinary chat. Explicit deep links take precedence.
  Keep a stable owner-scoped Home reference in gateway navigation state.
  Test simultaneous first use on two devices. Resolve or allocate once via
  normal chat creation on first input. Viewing Projects never creates Home.
- Reopening Home returns to its conversation, including a busy turn.
  Sidebar archive hides the list entry. Reset keeps the Home route and
  invalidates old bindings. After deletion show an empty Home and allocate
  on the next input. Key drafts by full origin. Preserve the originating
  screen, scroll, focus and disclosure state on Back.
- Home has a compact model badge, Sandbox by default and optional folder
  attachment. Never inherit a worker's folder or Full access. Make any
  attached scope visible and removable. Working chats retain workspace,
  permission and model controls. Show “2 running · 1 needs you” and the
  highest priority request in the work strip when space allows. Provide
  one jump to Projects and a separate disclosure for brief live directions.
  Do not advertise routing yet.
- Use light dividers, a short project summary and visible owner requests
  even when collapsed. Show model and locality as secondary metadata when
  verified. Label waits separately from owner actions. Aim for 44 px touch
  targets, named controls and an anchored Send button. Test 320, 360 and
  390 px widths, keyboard open, long names, large text and both themes.

**Exit test 1.** With all four chats closed, compare the overview with the
opened chats through note → plan → clear → unsafe note → late event. Test
both streaming paths, approvals, Stop, cold restart after an unreported
turn, lost idle-to-active notification, sleep and access loss. Remove seeded
results and verify uncertainty. Require zero additional provider calls and
transcript scans per read. Test Home races, manual creation and ordinary chat
during work-store failure. Keep live linking off.

## Increment 2 — Record work and decisions

**Build order.** Implement the privacy checks in WP-8 before enabling any
live link, including links used by WP-6 and WP-7. Develop against fixtures
until then. Introduce owner-authorized project, outcome and link operations
in this increment. The owner can attach an existing compatible chat, end a
link and accept, hold, reopen or cancel an outcome. No routed sends.

### WP-6 · Attribute worker reports

Expose the [original tool execution ID](../../kohaku/session/turn_writer.py#L339)
through trusted [request context](../../kohaku/agent/tools/context.py). Add
`report_work_update` in `kohaku/projects/reporting_tool.py` only for linked
workers. Derive actor, original assignment, source, turn, run, order and
operation identity from the invocation. Accept a bounded finding, blocker,
question, permitted evidence, input versions used and next step. Distinguish
intermediate findings from a report covering the turn. The worker cannot
create commitments, authorize sends, answer for the user or accept outcomes.

Commit the report, revision and receipt together. Resolve a lost tool response
using the original execution ID and source. A newly generated call has a new
identity. Reconcile uncertain work without repeating an effect. Never wake a
model just to supply a missing report.

### WP-7 · Resolve decisions and protect direct input

1. Use one owner handler for Projects, the Home strip and the linked chat
   question banner. Show the exact question, amount, project and recipient.
   Offer a custom answer. Before Home can interpret free text in WP-9,
   only explicit structured choices can commit from Home.
2. Check the open question revision and direct-input boundary. Observe
   [commits, injections and joined retries](../../kohaku/bus/runtime_events.py#L39).
   Recheck canonical input at resolution and again before dispatch even
   after a missed event. Flag intervening direct input for review. Never
   forward it back. Let the owner confirm its meaning or mark it unrelated.
3. Resolve the question and record its decision in one transaction. A replay
   returns its receipt. A different answer requires a correction. Show
   **Budget saved · waiting for comparison** or **Ready to draft costs**.
   Save alone never sends. A correction flags only results and attempts
   dependent on the superseded input. Keep the prior revision and reason.
4. After `/new`, offer **Reconnect this chat**. Check the new origin and
   original assignment revision. Atomically retire the old link and create
   a fresh one. Keep earlier reports historical. Transfer no pending inputs,
   approvals, grants or reply bindings. Deletion requires WP-14 replacement.

Keep work questions separate from runtime approvals. To expose a live
approval inline, reuse the [approval card](../../webui/src/components/thread/ApprovalRequestCard.tsx)
with the original authenticated control and exact target. Otherwise link to
the owning chat. Never interpret a general “yes” as approval.

### WP-8 · Protect history, memory and shared files

Before live linking, check authority, retained history, context, outstanding
effects and scope at a known turn boundary. Follow the [reuse policy](superagent.md#when-to-reuse-a-conversation).
Reject cross-project relabeling and unknown or mixed history for managed
reuse. Offer a fresh manual conversation until WP-14 can create one.

Enforce the [memory policy](work-tracking.md#fit-with-kohaku-memory) on
capture, pending rollouts, processing, Dream, session search and cached
prompts. Keep linked material excluded after unlinking. Include visible
Home replies and compacted summaries. When eligibility cannot be verified,
skip extraction or withhold scoped retrieval while preserving direct chat.

In `shared_artifacts.py`, let the owner share one immutable, read-only
snapshot with a named assignment. Verify both origins, authority, publication
and the digest of the actual bytes on each read. Use existing path controls.
Revoke on unlink, reset, deletion or access loss. Define retention and cleanup
before storing personal evidence. A link, digest or same folder grants no access.

**Exit test 2.** Race Desktop, Mobile and a direct Drafting injection. Crash
after a report commit, replay the original ID and try a changed payload.
Correct the budget and confirm only draft v3 is flagged. Test a folderless
handoff, an altered file, revocation, reset and late results. Put an Acme-only
phrase in history and Home, compact, unlink and check Beacon's actual prompt,
search, pending extraction and attachments. Require zero implicit transfer.

## Increment 3 — Suggest the destination and model

**Scope.** Give Home the same authorized information as Projects. The
assistant can interpret free text and display a proposed operation. Only
the structured owner actions already enabled in Increment 2 may change work.

### WP-9 · Provide context, reference resolution and model choice

Add a `RuntimeContextProvider` in `kohaku/projects/context_provider.py`.
Supply bounded turn-only context with current objectives, assignments,
directions, results, needs, permitted actions and model hints. Give workers
only their scoped facts. Start with exact references and 4–8 likely matches.
Use `lookup_project_work` to check omitted candidates before claiming uniqueness.
Revalidate expired facts. Never turn hidden titles or counts into clues.

Bind delivered structured cards to the conversation origin, message, audience,
ordered item IDs and revisions in `presentations.py`. “The second one” follows
the original card after reordering. For prose, expired references, conflicting
targets or multiple matches, clarify. A user saying “Don't use RM 25,000”
must never save that amount. Show the interpreted decision for confirmation.

Implement suggest-only `propose_work_action` in `assistant_tools.py`. Show
project, destination, role, source evidence, exact instruction, mode, model,
scope and why the session fits. The gateway checks these claims. A worker
that supplied evidence need not be the destination. Keep management tools
out of workers and helpers. A proposal never grants workspace access.

| User intent | Proposed behavior | Earliest execution |
| --- | --- | --- |
| “How is export going?” | Read current facts. Answer inline. | 3 |
| “Continue the draft” | Reuse one compatible idle assignment. | 4 |
| “Also check annual pricing” | Offer guidance to the exact active Research run if timely. | 4 |
| “After the introduction, draft costs” | Wait for missing inputs. Offer a later turn when ready. | 4 |
| “Start a separate review” | Propose a fresh worker. Show context and folder to be shared. | 5 |

**Model choice.** Add `superagent.model_routing` to
[configuration](../../kohaku/config/schema.py#L277) and Settings → Model routing.
Validate `main_assistant` and `role_defaults` against the existing preset
catalog at load time. Map planning, coding, research and writing to a
preset and optional supported reasoning effort. Optional descriptions
are hints. Resolve the actual provider and endpoint to establish locality.
Display **Local**, **Cloud** or **Unknown**. A local worker does not establish
that Home is local. Disclose the destination before sharing context.

| Choice | Lifetime and implementation |
| --- | --- |
| “Use Strata for this draft” | Bind the resolved preset, provider, locality, effort and configuration fingerprint to one confirmed action. Apply only to that admission. |
| “Change Drafting's default” | A separately confirmed session preference uses [NextTurnPreferences](../../kohaku/session/next_turn_preferences.py#L43). [Normal admission](../../kohaku/agent/loop.py#L1499) promotes the selection. Preserve newer direct choices. |
| “Use Strata for writing” | Change the role default explicitly in Settings for future allocations. Keep existing sessions unchanged. |

Show current and next selections separately. Clarify ambiguous instructions.
Reject unknown presets. Recheck the resolved choice at execution. Hold for
review if unavailable, remapped or inconsistent with requested locality.
Steering cannot change the running model. No model change alters permissions.

### WP-10 · Evaluate routing and single-slot responsiveness

Replay the [two-project conversation](../superagent-projects-and-routing.md#follow-one-conversation-across-the-two-projects)
against labeled expected actions. Include lookalike projects, a switched
topic, negative instructions, stale cards, direct replies, omitted matches,
multiple intents, local-only requests and a busy worker. Evaluate the
**proposal independently of the send restriction**. A suggest-only system trivially
sends zero messages.

Compare FIFO with an optional provider-scoped `PriorityProvider` experiment
for constrained `local_manager` capacity. Measure interactive, worker and
maintenance waits. Preserve fairness and independent Cloud capacity. No
global turn semaphore. Keep FIFO unless measurements justify a change.

**Exit test 3.** Record the [A3–A6 measurements](#measurements-and-release-decisions)
by model. Verify status questions produce read-only proposals. Require
clarification or refusal on every ambiguous, unauthorized or stale safety
case. Compare the assistant's facts with the same authorized Projects snapshot.
Publish remaining mistakes and keep failing modes disabled.

## Increment 4 — Deliver one confirmed action

**Scope.** One owner-confirmed instruction to one existing assignment.
Enable start, steer and later-turn delivery independently. Before the first
coordinated write, apply the overlap checks described in WP-15. Keep
unproven overlapping edits on hold or under explicit manual control.

### WP-11 · Order input and retain destination evidence

Use [session execution ownership](../../kohaku/session/execution_owner.py)
for direct and routed input. Extend [InputAttempt](../../kohaku/session/input_attempt.py)
and destination-owned persistence. A queue in `AgentLoop` can wake work.
The durable destination record owns the instruction and its order across
restart. Keep it separate from the steer mailbox and ordinary helper queues.

| Mode | Destination rule | If circumstances change |
| --- | --- | --- |
| `start` | Verify the same idle origin. Bind the action to one admitted turn. | If busy, refresh and request a new choice. |
| `steer` | Verify exact turn, run and capability. Retain the follow-up ID through admission and consumption. | Never turn rejection into a later turn. Even a false return may leave a pending write. Reconcile. |
| `next_turn` | Persist the instruction, predecessor, source origin, action ID and position relative to direct input before acknowledging **Queued**. | Release only after verified clean predecessor settlement. Stop, replacement, unresolved input or unknown effects hold it. |

Bound pending actions per owner and session before enabling dispatch. Expose
capacity refusal. Do not charge routed work to helper-depth budgets. A held
instruction must never silently divert an ordinary direct message or consume
its model preference.

### WP-12 · Order authorization against corrections

Implement `dispatcher.py` with a generic async `pre_release_gate` supplied
only for routed actions. Follow [v3's correction rule](superagent.md#when-a-correction-races-a-start).

1. Confirm the displayed payload, step revision, input versions, target,
   mode and model. Atomically record one attempt per step revision. Claim
   once before submission. Recheck direct activity and permissions.
2. The destination verifies eligibility while retaining its position in
   session order. For a queued turn wait until release. For a steer check
   immediately before making guidance available to the exact run.
3. In one work transaction, compare the current assignment, step, holds,
   cancellation and relevant versions and conditionally authorize the
   original attempt. Corrections use the same writer. If RM 22,000 wins,
   hold the old request. If authorization wins, flag possibly affected work.
   A timeout or lost position requires reconciliation.
4. Recheck live authority and model at consumption. Carry a one-action
   model choice on the exact admission, leaving the session's detached
   preferences untouched. Record the destination's receipt under the
   original action ID. Authorization alone cannot establish
   start, consumption or an external effect. Reconcile on startup and reconnect
   even with no clients. Never replay from absence of evidence.

### WP-13 · Show delivery status and recovery

Add `projects.dispatch.confirm` and `projects.dispatch.withdraw` on both
clients. Display the original destination and model. Show **Ready** before a
send, **Send pending** after confirmation, **Queued after…** only on a durable
receipt and **Start authorized · awaiting worker** while start is unconfirmed.
Show **Delivery unconfirmed** for an uncertain submission and **Held · budget
changed** for a rejected revision. Show guidance as applied only on consumption.
Withdrawal is atomic before claim. Afterwards ask the destination to reconcile.
Keep **Stopping** until confirmed. Stale Projects controls cannot simulate Stop.

**Exit test 4.** Run the [interruption matrix](../superagent-projects-and-routing.md#delivery-recovery-across-stores)
against real session storage for each mode. Race two devices confirming the
same step, a direct turn using another preset, both correction orders, Stop,
reset and run replacement. Terminate the test process around claim, queue
commit, authorization and consumption. Reopen both stores. Prove one delivery,
a proven rejection or an explicit hold. Require no unintended steer, repeated
effect, silent model fallback or lost direct input.

## Increment 5 — Create and replace sessions

### WP-14 · Recover one launch and one successor

In `lifecycle.py`, reserve a scoped launch ID and persist its binding at
the session allocator. Lookup by that ID must recover an allocated session
even when the gateway crashes before storing the returned key. Hold unknown
allocations. Never allocate again just because an acknowledgement was lost.

Create a normal Sandbox session with the verified title, initial preset and
effort, role, scope and explicitly allowed inputs. Avoid a redundant title
model call. Check the WP-8 history rule again. Atomically retire a predecessor
and activate one successor against the expected assignment revision. Keep
old results attributed. Do not transfer conversation history, approvals,
steers, queued work or file grants. Show an allocated but unlinked session
for reconciliation. Allocation alone never starts work. Route the initial
instruction through WP-11–13 under the exact scope the owner confirmed.

### WP-15 · Handle shared edits and evaluate automation separately

Use `checkout_overlap.py` to compare canonical writable roots and Git
checkouts. Include helpers, processes and unknown writers. Ship warnings
and refusal of unverified automatic overlap before WP-12 writes. Here add
**Create Git worktree for session** as an explicit owner operation. Explain
integration, cleanup and remaining shared databases, ports or outputs.
Preserve per-session execution ownership without a global checkout lock.

**Exit test 5.** Lose the launch acknowledgement before and after allocation.
Race two replacements and a late predecessor result. Verify a single successor,
direct chat access, isolated worktree changes, scoped Stop and normal helper
behavior with one busy inference slot. Recheck sandbox and approval boundaries.
Only then evaluate opt-in continuation for a named step with expiry, revocation,
finite limits, fresh inputs and crash recovery. Leave it off by default.

## Work storage and identity

Keep [four work records](work-tracking.md#smallest-useful-records). Other
tables retain operational evidence only. Use SQLite with WAL, foreign keys
on every connection and short transactions. The proposed path is
`<runtime_data_root>/projects/<owner_store_id>/work.db`. Derive the namespace
from the stable owner and session store. Changing the focused folder must
never switch databases. Apply versioned additive migrations only when the
relevant capability is introduced. Test clean creation, upgrade, interrupted
migration and an unsupported newer version.

| Table | First use | Minimum fields and constraints |
| --- | --- | --- |
| `schema_meta` | 1 | Version and owner/store binding. Fail closed on a mismatched namespace. |
| `projects` | 1 | ID, name, purpose, optional workspace references, archive state, revision and timestamps. |
| `outcomes` | 1 | ID, required project, objective, criteria, disposition (open, accepted or cancelled), hold, next entry reference and revision. |
| `assignments` | 1 | ID, project, optional outcome, role, full origin, start/end source positions, dates, active state and revision. Unique active link per store and session key. Preserve past links. |
| `work_entries` | 1 fixtures, 2 live | ID, project, optional outcome and assignment, kind, actor, operation, subject, prior entry, revision, date and typed payload. Reports include source origin, turn, run, order, coverage, evidence, actual input versions and next action. |
| `operation_receipts` | 2 | Scoped caller, action, request ID, digest and committed result references. Store the receipt with the work write. A worker retry uses full origin and tool execution ID. |
| `shared_artifacts` | 2 | ID, project, publication, source and recipient assignments and origins, SHA-256, size, type, title, private blob reference, creation, expiry and revocation. |
| `presentation_bindings` | 3 | Owner, audience, channel, conversation origin, delivered message ID, ordered references with revisions and expiry. Scope the key to the conversation. |
| `dispatch_attempts` | 4 | Action ID, scoped request, immutable payload reference and digest, actor, reply destination, step ID and revision, mode, assignment and revision, full origin, target run/turn or predecessor, required versions and model binding. Track claim, hold, authorization, review flag and destination receipt separately. |
| `launch_reservations` | 5 | Scoped request and digest, project, optional outcome, expected predecessor revision, role, model, scope, optional worktree, allocation state, session key and origin. Bind the same ID at allocation. |
| `creation_previews` | 5 | Owner-store scoped preview ID, project and revision, immutable digest, request, kind, state and timestamp. |

Enforce these invariants in migrations and service tests.

- Use composite foreign keys or equivalent constraints to keep assignment,
  outcome and entry in the same project. Check the outcome against the
  assignment when both are present. Reject mismatches even within one project.
- A step is a versioned work entry with its own stable ID, required inputs,
  destination and revision. Correcting a required input supersedes that step
  revision. Unrelated notes do not invalidate it. Use one unique dispatch
  claim per project, step ID and step revision across devices. For an ad hoc
  send, bind the distinct proposed action as its own logical step. Identical
  wording alone never deduplicates independent requests.
- Questions have stable IDs, open revisions and resolution references.
  Keep notes and results immutable. Correct decisions by subject and prior
  revision. Preserve the actual versions a result used.
- For [Mobile mutations](../../kohaku/remote/protocol.py#L177) retain principal,
  installation, action, request ID and digest through the work transaction.
  Use equivalent authenticated Desktop scope. Reject changed payloads under
  the same key. Recheck visibility before returning an existing receipt.

## Measurements and release decisions

These **proposed pilot targets** still need measurement. Record the
build, hardware, model, dataset, trial counts and raw failures for each
increment. Revisit numeric targets with evidence before rollout. The A1–A7
labels below track the original planning assumptions.

| Assumption | When | Decision rule |
| --- | --- | --- |
| A1 · Private owner | 1–5 | Test paired owner, revoked device and wrong scope on every route. No unauthorized records, counts, evidence or actions. New channels need a separate authority design. |
| A2 · Overview cost | 1 | Measure gateway snapshot p50/p95 on 4 and 50 linked sessions, cold and warm, with and without active runs. Target warm p95 ≤50 ms and cold p95 ≤150 ms. Report cold proof coverage, time to verified data, Mobile transfer and refresh load separately. Unknown-only responses cannot pass. If over budget, measure batching before adding a rebuildable cache. |
| A3 · Worker reporting | 2–3 | Compare matched tasks with and without reports. Target ≤10% extra model rounds in aggregate. Record omissions, wrong attribution and missed blockers separately. Any fabricated success or lost required decision blocks expansion. |
| A4 · Inline work | 3 | Score quick answers, status questions, independent work and mixed requests. Require zero proposed launches for status-only and labeled inline-only cases. Review every unnecessary launch and missed delegation. |
| A5 · Routing and models | 3–4 | Freeze labeled cases before evaluation. Report destination, mode, preset, clarification and joint accuracy separately per model. Proposed target ≥95% jointly correct on unambiguous cases. Require zero actionable proposals for unsafe or unresolved cases and no wrong delivery in confirmed replay. |
| A6 · Single-slot responsiveness | 3–5 | Compare time to first response, queue delay and longest worker/maintenance wait under matched load. Investigate FIFO if interactive p95 queue delay exceeds 15 seconds. Keep added scheduling only if it improves latency without starvation. Reads and Stop never wait for inference. |
| A7 · Memory isolation | Before live links and every later increment | Test history, summaries, search, Dream, main replies, unlink and revocation. Any unintended cross-project transfer blocks linking or sharing. |

### Rollout and rollback

- Keep internal observation, live work writes, suggestion, each delivery
  mode and allocation independently switchable. Advertise supported actions
  from the gateway. Unknown or unavailable capabilities stay hidden.
- For each new Mobile operation update both clients, the shared contract,
  allowlists, handlers and authorization tests together. Exercise Desktop
  hide/focus and paired Mobile sleep/reconnect on actual clients before release.
- If the store is unavailable, return a scoped Projects error, label cached
  results stale and suspend coordinated writes, release and launches. Direct
  chat and exact Stop continue. Disabling dispatch prevents fresh claims.
  Reconcile attempts already submitted and effects already in flight.
  Preserve retained receipts during rollback. Never drop a database to
  recover an incompatible migration.
- Each package records affected tests, new regression cases and outstanding
  risks. Start from [saved-source](../../tests/session/test_saved_source_browse.py),
  [execution-owner](../../tests/session/test_execution_owner.py),
  [remote operations](../../tests/remote/test_operations.py),
  [preference](../../tests/session/test_next_turn_preferences.py) and
  [input evidence](../../tests/session/test_input_attempt_evidence.py) suites.
  Run targeted pytest and WebUI tests per package. Before rollout run the
  full Python suite, Ruff, strict basedpyright, `bun run test` and `bun run build`.
  Apply [migration guidance](../migration/p6-error-attribution.md) where
  relevant. Zero new diagnostics alone cannot establish a clean strict run.
