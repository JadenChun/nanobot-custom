# SuperAgent compared with herdr

Status: research note, 2026-12-16. Source: herdr at `fc0f99a` (github.com/herdrdev/herdr),
read only; nothing from it was built or run. SuperAgent at `codex/superagent` `d471d730a`.

## What herdr is

herdr is a Rust terminal workspace that owns the terminals of existing coding agents
(Claude Code, Codex, OpenCode and others). It keeps them running in a background server,
marks every pane working, blocked or idle, restores layouts after restarts, and gives
agents a socket API to spawn panes, prompt each other and wait for each other.

It sits one layer below SuperAgent. It does not know about projects, outcomes, decisions,
owner confirmation or delivery ledgers. SuperAgent's core design (owner-confirmed
dispatch, claim and delivery ledger, operation receipts, durable work entries, memory
exclusions) has no counterpart there and does not need to change. The lessons are about
how workers are observed, how waits finish, and how restarts and cleanup behave.

## Lessons and recommended changes

### 1. A dispatch should finish, not just start (dropped, see Outcome)

herdr: `agent prompt --wait` records the target's occupant identity (terminal id and
agent) before sending, requires observed working or blocked activity within 5 s or reports
the prompt as not taking effect, then waits until the agent is idle or blocked, failing if
the occupant changed (`src/api/wait.rs:177-260`).

SuperAgent: a routed input ends at `consumed`, labelled "Started" or "Guidance applied"
(`kohaku/projects/dispatcher.py:47`, `:232`). Nothing links that row to the turn it
started, so the source never learns that the work finished, stopped for an answer or
failed. Results only reach the parent when the worker calls `report_work_update` and the
parent's next turn reads project context (`kohaku/projects/context_provider.py:444`).
Withdrawing a consumed row does not stop the run.

Change: record the started turn id and source incarnation on the routed row when it is
consumed, and add a settlement step: `finished`, `needs_answer`, `needs_approval`,
`failed` or `interrupted`, written when that turn settles and only if the incarnation
still matches (herdr's occupant check). Show it on the dispatch card and offer the
source session a "result ready" item. Add an optional owner-set deadline that flags, not
cancels, a dispatch with no settlement.

### 2. One state arbiter with a real "stopped" state (optional, see Outcome)

herdr: a single function picks pane state by fixed precedence (agent-reported status,
then a fresh visible blocker, then lifecycle hooks, then screen fallback), and a fallback
to idle is rechecked three times within 700 ms before it is shown
(`src/terminal/state.rs:2576`, `src/pane/agent_detection.rs:39`).

SuperAgent: `_derive_live_activity` already reads one run-state source and checks the
incarnation, which is good (`kohaku/projects/projection.py:1368`). But every doubtful case
becomes `unknown`: lost lease, `recovery_required`, a missing snapshot while a lease is
held. The owner cannot tell "busy elsewhere" from "the run died".

Change: split `unknown` into `interrupted` (execution lease held by no live owner, or
`recovery_required` after a restart) and `unknown` (no reliable signal). Keep the
precedence in one place and debounce the move to `idle` the same way, so a worker that
pauses between tool calls does not flicker on Home.

### 3. Restart: say what was lost and offer a resume (optional / deferred)

herdr: it separates layout restore, optional screen history and native agent resume, and
says plainly that ordinary processes do not survive. A pane whose directory is missing
stays in place with an error instead of disappearing. Unreadable or newer
`session.json` files are copied to `session-backups/` before anything overwrites them,
and up to 48 layout snapshots are kept.

SuperAgent: SQLite state, reservations and receipts survive, and startup reconciles
without replaying work (`kohaku/projects/gateway_dispatch.py:74`). Interrupted worker runs
are not resumed and show as `unknown`. The WorkStore refuses a newer schema
(`kohaku/projects/store.py:1055`) but migrates in place with no copy first, even though
v9 rebuilds two tables.

Change: keep "no automatic resume". It is the safe choice. Show interrupted workers
explicitly (from item 2) with an owner-confirmed "Continue" that sends a normal routed
input, so it goes through the same ledger. Before running any migration on an existing
`work.db`, write a `work.db.pre-vN` copy (SQLite backup API) and keep the last few.

### 4. Finish the worktree lifecycle (planned)

herdr: git does the creating and removing, `--force` is a separate explicit choice,
branches survive removal, and leftover cleanup first checks that the path really belongs
to the repository (`src/worktree.rs:346`).

SuperAgent: creation is careful (confirmed previews, identity receipts, overlap checks),
but discard only removes empty reservations (`kohaku/projects/worktree.py:197`). Worktrees
of finished assignments are never cleaned up, so they accumulate beside the repository.

Change: add "Remove worktree" for ended assignments. Run `git worktree remove` without
force; when files are dirty or untracked, list them and require a second, explicit
confirmation. Keep the branch. Before removing, check that the path appears in
`git worktree list --porcelain` for the project repository and matches the stored identity.

### 5. Tell the owner when a worker is waiting (dropped for now)

herdr: notifications fire on state transitions, with a per-pane delay and replacement so
a brief block does not alert and a pane never stacks alerts (`src/app/actions.rs:1883`).

SuperAgent: questions and approvals appear as Home cards, but there is no push alert for
project questions, so a worker can wait unseen while Desktop is hidden or Mobile is asleep.

Change: send a Desktop/Mobile notification when a worker enters `needs_answer` or
`needs_approval`, after a short delay (about 10 s), keyed per worker so a newer alert
replaces an older one, and withdrawn when the wait clears.

### 6. External CLI agents as workers (later, product decision)

herdr's integrations install hooks into each agent, which report over a local socket with
an inherited pane id and sequence numbers so stale reports are dropped
(`src/integration/assets/claude/herdr-agent-state.sh:68`). SuperAgent workers are native
sessions or bound Claude SDK sessions, and their identity is bound by trusted origin and
execution ids, which is stronger. Supporting Codex CLI or arbitrary terminals as workers
would need a hook-based reporter like herdr's. Worth doing only if that is a product goal.

### Not adopted

- Multiple machines with independent reconnect supervisors: SuperAgent has no remote
  workers, and the Mobile edge only controls the local gateway.
- Screen scraping: SuperAgent owns its runs and has exact state, so it does not need it.
- herdr's waits return agent metadata, not answers; SuperAgent's durable work entries are
  already richer.

## Outcome

Each lesson was checked against the current code in
[superagent-herdr-improvements-plan.md](superagent-herdr-improvements-plan.md). Only
worktree removal (4) is planned; the interrupted state (2, 3) is optional; dispatch
settlement (1) and alerts (5) are dropped because existing views and alert rules already
cover them; the migration copy (3) is deferred to the next schema change.
