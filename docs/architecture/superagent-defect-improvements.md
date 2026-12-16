# SuperAgent defect improvements

**2026-12-14 · against `codex/superagent` working tree (after the five merge-blocker fixes)**

This plan covers every defect the review left open. Each claim was re-checked
against the code; three claims changed on re-check and are marked. Items are
ordered by risk, not size. Nothing here is implemented yet.

| # | Defect | Verdict | Priority |
| --- | --- | --- | --- |
| 0 | Media retention registry can be written but not read back | Confirmed, **also on `staging`** | P0 |
| 1 | Delivery status has two owners | Confirmed | P1 |
| 2 | Launch and worktree reservations can get stuck | Confirmed | P1 |
| 3 | Moving the sessions folder orphans `work.db` | Confirmed | P1 |
| 4 | Dream threshold counts skipped rollouts | Confirmed | P2 |
| 5 | Artifact share isn't atomic | Confirmed | P2 |
| 6 | No retention or deletion policy | Confirmed | P2 |
| 7 | Projection builds everything before paginating; polling too broad | Partly (no transcript scan) | P2 |
| 8 | Request limits and dead Mobile mutation path | Partly (sockets already capped) | P3 |
| 9 | Runtime-unused code in `kohaku/projects` | Confirmed | P3 |
| 10 | UX defects | 8 confirmed, 2 partly | P1–P3 |
| 11 | Docs overstate verification | Confirmed | P3 |

## 0. Media retention registry (P0, staging-wide)

**Defect.** `declarations()` rejects a registry with more than 1,024 roots
(`kohaku/attachments/_media.py:362`), but the append path writes without any size
check (`_media.py:480`). Once a 1,025th root is declared, the next session
construction raises (`kohaku/session/manager.py:1177`) and blocks startup. Tests
declare roots in the real HOME because nothing isolates media config globally
(`tests/projects/dispatch_support.py:23`; no root autouse fixture). The live
registry on the development machine already holds 1,025 entries.

**Fix.**
- Enforce the limit on append. Before refusing, prune roots that are provably
  stale under the registry lock (path gone, or identity marker mismatched).
- Make an oversized registry recoverable on read: prune proven-stale roots; if it
  is still over the limit, keep sessions working and disable media GC for that run
  with a visible diagnostic, instead of raising.
- Add a root `tests/conftest.py` autouse fixture that points HOME and media config
  at a per-test temp directory (under `/private/tmp`, because the media fence
  rejects the `/tmp` symlink).

**Belongs on `staging`**, not the SuperAgent branch. The owner must prune the live
registry by hand; tooling should not edit `~/.kohaku`.

## 1. One owner for delivery status (P1)

**Defect.** A dispatch's status lives in SQLite `dispatch_attempts` (written by
`kohaku/projects/dispatcher.py:497`, `lifecycle.py:275` and a trigger at
`store.py:571`) and in the destination ledger `.routed-queue.json`
(`kohaku/session/routed_queue.py:168`). They are synced at startup, at submission,
at the gate, on withdrawal and by gateway callbacks; background sync failures only
log. Projection reads (`projection.py:944`) never reconcile, and consumption
callbacks have crash gaps (`gateway_dispatch.py:225`, `agent/loop.py:8715`). Every
stuck state fixed on 2026-12-14 came from these copies drifting.

**Design: split by phase, one owner per fact.**
- **SQLite owns the claim and the owner's authorization**: `pending_claim`,
  `claimed`, withdrawn before send, rejected before send. Add a separate
  `claim_state` column (`active` / `released`) and move
  `idx_dispatch_attempts_step_claim` onto it, so the one-claim-per-step guarantee
  across Desktop and Mobile no longer depends on a mirrored delivery status.
- **The destination ledger owns delivery**: queued, gate authorized, consumed,
  unconfirmed, held, withdrawn, rejected. SQLite keeps only `receipt_id` and the
  payload digest.
- **Projection reads delivery from the destination receipt**, for the current page
  only, under the session-files lock and without awaiting under it.
- **Claim release is derived and idempotent**: when the receipt is terminal, the
  claim is released lazily on read, on withdraw and at startup. All
  fire-and-forget sync tasks are removed.
- Nothing is replayed automatically; owner exits ("Withdraw", "Mark as not sent")
  stay as they are.

**Migration.** Pause confirmations. For each attempt with a receipt, verify the
receipt identity and digest, keep the claim, and drop the mirrored delivery
fields. Quarantine mismatches as held with the owner exits available.

**Tests.** `tests/projects/test_dispatcher.py`, `test_exit4_dispatch_matrix.py`,
`test_dispatch_owner_exits.py`, `tests/session/test_routed_queue.py`. Add
failed-publication, partial-withdrawal, source-commit-crash cases.

## 2. Launch and worktree stuck states (P1)

**Defect.**
- Launch moves `reserved → unknown → allocated → linked`. `unknown` commits before
  a session exists (`kohaku/projects/lifecycle.py:379`); afterwards recovery is
  lookup-only (`:414`). A launch whose session never appeared stays `unknown` and
  keeps holding the role/predecessor uniqueness slot.
- A worktree preview moves `preview → pending → ready`. `_claim` sets `pending`
  (`kohaku/projects/creation.py:184`) before the receipt file and directory are
  created (`kohaku/projects/worktree.py:187`), so any failure after the claim
  strands `pending` permanently.

**Fix.**
- Launch: owner **"Abandon launch"** on `reserved`/`unknown` → `abandoned`.
  Update both uniqueness constraints (`store.py:549`) to exclude `abandoned`. A
  session that appears later is fenced: it is not linked and shows as an ordinary
  chat. Startup sweep: lookup succeeds and finds the session → link; lookup
  succeeds and finds nothing → `abandoned`; lookup error → leave as is.
- Preview: any exception after the claim moves the row to `failed` with a reason.
  Startup sweep: `pending` with no receipt → `failed`; receipt but no worktree →
  `failed` and remove the empty reserved directory; worktree present → `ready`.
  Owner **"Discard"** on `pending`/`failed`.
- Exits must stay available after project revisions, archival or an
  authorization refusal. Startup never allocates, creates worktrees or resends.
- The held-launch error should be `launch_held` with "Check creation status", not
  `revision_conflict` (`kohaku/webui/ws_http.py:3704`), see UX item 5.

## 3. Moving the sessions folder (P1)

**Defect.** The store id is a hash of the resolved sessions path
(`kohaku/cli/gateway_runtime.py:628`). Moving or renaming the folder relocates both
`work.db` and the memory-exclusion marker lookup, so an empty store appears and
previously linked chats become eligible for global memory again.

**Fix.**
- Persist the id in a small file inside the sessions directory, so it travels
  with the folder. On first start, write the current hash-derived id there.
- Use the persisted id for both the Projects store and the source identity in
  session origins.
- Orphan adoption: if the sessions folder has no id file and exactly one existing
  `projects/<id>/work.db` has assignments whose session keys exist in this folder,
  adopt that id. With zero or several candidates, don't guess: show an owner notice,
  and keep memory fail-closed by honouring every orphan marker file.

## 4. Dream threshold (P2)

**Defect.** `_record` returns `len(state.pending_rollouts)`, counting every pending
rollout (`kohaku/context/memory_pipeline.py:338`). `_prepare` filters out
ineligible ones (`:370`), and completion removes only processed entries. Skipped
rollouts stay pending forever, so after four of them every eligible extraction
reaches the default threshold of five. A batch that is entirely skipped makes no
LLM call, but every mixed batch does.

**Fix.** Count only eligible rollouts. Move ineligible pending rollouts to a durable
`quarantined` map so they stop counting. If a session is later unlinked, its
quarantined rollouts can be re-queued.

## 5. Artifact share atomicity (P2)

**Defect.** Snapshot files are already written with temp/fsync/rename
(`kohaku/projects/shared_artifacts.py:398`). But cancellation during preparation
can orphan the file; cancellation while awaiting the DB worker can unlink the
snapshot while the worker commits (`:654`); and the share row and its receipt are
written in separate transactions (`kohaku/projects/mutations.py:2504`), so a crash
leaves an unreceipted share and a cancel during the receipt write can revoke an
already-receipted share.

**Fix.** Write the share row and its receipt in one transaction. On cancellation,
await the worker's outcome before any compensation. Startup sweep: delete snapshot
files with no row; mark rows whose file is missing as unavailable.

## 6. Retention and deletion (P2)

**Defect.** Twelve tables (`store.py:182`) plus `work.db`/WAL, snapshot blobs, the
marker file and `.routed-queue.json` grow without limit. Deleting a session does
not touch its Projects data (`agent/loop.py:4219`). Only artifact cleanup
(`shared_artifacts.py:947`) and preview expiry (`creation.py:159`) exist.

**Fix (durations need the owner's decision).**
- Daily cleanup: delivered presentations after 7 days; terminal dispatch and
  launch payloads after 30 days, keeping their digests and status for audit;
  terminal routed-queue rows compacted to a receipt stub.
- Always keep unresolved actions, operation receipts needed for deduplication,
  and memory-exclusion tombstones.
- Session deletion ends active assignments, withdraws the session's queued and
  held routed rows, and keeps the exclusion tombstone.
- Owner controls in Projects settings: export, and purge a project.

**Decision (implementation).** Dispatch-attempt and launch-reservation payloads
and the routed queue are not compacted. Replay recomputes their payload digests
from the stored payload (`lifecycle.py` `lookup`, dispatcher receipt
verification), so clearing them would fail valid retries or weaken that check.
Their size is bounded by the request field limits from item 8 instead. Delivered
presentations are swept after 7 days (configurable), and session deletion effects
are implemented as listed above.

## 7. Projection cost and polling (P2)

**Re-check.** The full-transcript claim is refuted: cold reads refuse instead of
scanning (`kohaku/session/session_mode.py:1876`). Still confirmed: pagination
happens after every project is built (`projection.py:845`), and the overview polls
every 5 s (`webui/src/hooks/useProjectsOverview.ts:18`) in every visible chat,
including unlinked Mobile chats (`App.tsx:1410`).

**Fix.** Select the page's project ids first, and compute global aggregates
separately. Build one bounded header projection per session: origin,
lease/recovery, title/preset, event count, settled summary. Poll only while Home,
Projects or a linked chat is visible; discover new links through invalidation, and
back off while hidden or backgrounded.

## 8. Request limits and the dead Mobile mutation path (P3)

**Re-check.** Mobile and Desktop mutations go through `webui_request`, and the
shared dispatcher already caps them at 65,536 bytes
(`kohaku/webui/inbound_commands.py:3055`). Still confirmed: the raw HTTP Projects
routes (`kohaku/webui/ws_http.py:3769`) have no body cap, and no route enforces
field maximums. The edge's `mutation_handler` path is never wired
(`kohaku/remote/composition.py:173`) and its replay turns a cached failure into
`ok: true` (`kohaku/remote/edge.py:955`).

**Fix.** One shared bounded validator (body cap plus per-field maximums in the
request models) used by both HTTP and socket paths. Delete the dead edge mutation
branch and its tests; if it is kept, replay the cached status and body exactly.

## 9. Runtime-unused code (P3)

`kohaku/projects/routing_eval.py` (2,425 lines) and `PriorityProvider` have no
runtime import. Move the evaluation harness to `scripts/` or test helpers and
delete the production copies. No other Projects module is test-only.

## 10. UX (ranked by user impact)

1. **Proposal flow unreachable.** Nothing in `App.tsx:3035` supplies proposals, and
   the tool payload lacks dispatch context (`kohaku/projects/assistant_tools.py:128`).
   Extract proposals from Home tool results, enrich them with revisions and origin,
   and wire Home and Projects. Without this, dispatch can't be used from the UI.
2. **Approval from Projects fails silently.** `ProjectsView.tsx:981` drops the
   promise; the card stays locked (`ApprovalRequestCard.tsx:43`). Await, show the
   error, unlock.
3. **Expanded details go stale unmarked.** The detail cache survives overview
   refreshes (`useProjectsOverview.ts:279`). Refresh expanded details with the
   overview and track freshness per detail.
4. **One-tap destructive actions.** Cancel outcome, Reopen and End link run
   immediately (`ProjectsView.tsx:1968`). Add confirmation and keep Cancel apart
   from Accept.
5. **Held launch reported as `revision_conflict`** (`ws_http.py:3704`). Return
   `launch_held` with "Check creation status".
6. **Polling in unlinked chats.** See item 7.
7. **"Held · budget changed" for every input** (`en/common.json:2164`). The backend
   already names the subject; show "Required information changed" or the subject.
8. **Times without dates** (`project-format.ts:83`). Show a localized date when
   not today.
9. **Jargon.** "Reconcile" still in `ProjectCreationControls.tsx:104`; "Origin"
   (`ProjectsView.tsx:2143`), "Freshness expired" (`:119`), raw reason codes
   (`:1309`, `DispatchStatusBadge.tsx:49`). Replace with plain labels.
10. **Hard-coded English.** 100 text sites, 84 distinct strings: ProjectsView 52,
    project-format 27, LiveWorkStrip 19, creation and proposal one each. Move them
    through `t()`.

Keep 44 px touch targets, refresh on focus/resume as read-only, and never replay a
confirmation.

## 11. Docs (P3)

State plainly that Exit Gate 3 was scored with a rule-based stand-in and simulated
latency, and that no increment was verified on a device or with a live provider.

## Suggested order

1. Item 0 on `staging`, in its own change.
2. Items 1 and 2 together (they share the store and the owner-exit pattern), then
   UX 1 so dispatch is actually reachable.
3. Item 3, then UX 2–5.
4. Items 4, 5, 6 (after the owner picks retention durations), 7.
5. Items 8, 9, 11 and the remaining UX polish.
