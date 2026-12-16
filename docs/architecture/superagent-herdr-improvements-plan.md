# SuperAgent improvements from the herdr comparison: triage and plan

Status: plan, not started. 2026-12-16. Base: `codex/superagent` at `d471d730a`.
Background: [superagent-herdr-comparison.md](superagent-herdr-comparison.md).

The comparison listed six ideas from herdr. Each was checked against what SuperAgent
already does and how often the problem would really occur. Most are already covered or
too rare to justify the work. Nothing here is required for the architecture to be
sound; one item is worth doing, one is optional, and the rest are dropped or deferred with
the reason recorded so they are not reopened without new evidence.

## Verdicts

| Idea | Verdict | Why |
|---|---|---|
| H5. Remove worktrees of finished work | **Do (simplified)** | Every launch with a new worktree leaves a sibling folder forever, and git refuses `git checkout <branch>` in the main checkout while that worktree exists. Only empty reserved folders can be discarded today (`kohaku/projects/worktree.py:197`). |
| H2 + H3. Show workers cut off by a crash, with a way to continue | **Optional (small)** | Only after a hard kill, crash or power loss. A normal shutdown cancels the run and settles it as interrupted, removing the lease (`kohaku/session/execution_owner.py:268-280`), so the row already shows "Interrupted" and "Idle". After a hard kill the row says "Activity unknown" until someone sends the chat input. |
| H1. Track how each dispatch ended | **Drop** | Every dispatch targets an assigned worker (`dispatcher.py:181`), and the worker's row already shows live state, how its last turn ended (`last_settled_disposition`), its latest result and open questions (`projection.py:173`, `ProjectsView.tsx:2348-2513`). Stop is available in the worker's chat. A per-dispatch link would only help when several dispatches are queued to one worker. |
| H6. Alert when a worker is waiting | **Drop for now** | Alerts are suppressed while the window is focused and while the Desktop window is closed (`task-notifications.ts:159`, commit `7f49c5ea7`), and Mobile has no push. That leaves only "Desktop open behind other apps". Home already refreshes on a timer (`App.tsx:1482`), so new questions appear without an alert. Revisit if owners report missing waiting workers. |
| H4. Back up the store before migrating | **Defer to the next migration** | Migrations already run in one `BEGIN IMMEDIATE` transaction (`store.py:996`), so a failing migration rolls back fully. A copy only guards against a migration that succeeds but is wrong. Cheap, so add it in the same change as the next schema migration (none is planned; H5 as simplified needs none). |
| H1 "late dispatch" deadline, Codex CLI workers, multiple machines, screen detection | **Out of scope** | No current need; see the comparison note. |

---

## Do: H5. Remove the worktrees of finished work (simplified)

### Today

Worktrees are created as sibling `<root>-<branch>` folders (`creation.py:143`,
`worktree.py:270`) with an identity receipt in the git common directory
(`worktree.py:166`). Reconcile already verifies registration, common dir, receipt, branch,
base and cleanliness (`worktree.py:280`). The git wrapper scrubs `GIT_*`, disables hooks,
prompts and fsmonitor, with a 120 s timeout (`worktree.py:66`). Reservations link the
workspace and branch to the successor assignment (`store.py:539`); an ended assignment
has `active=0` (`mutations.py:1498`). Active writers per workspace are inventoried in
`gateway_dispatch.py:123`.

### Design

1. New owner mutation `projects.worktree.remove` for a reservation whose assignment has
   ended. Guards, in order: owner; assignment ended; no active run, process or helper in
   that workspace (writer inventory); full identity reconcile (listed in
   `git worktree list --porcelain` of the project repository, common dir and receipt
   match, not a symlink, not the main checkout).
2. Clean worktree: `git worktree remove <path>` without force. The branch is kept.
3. Dirty or untracked files: refuse with 409 `worktree_dirty`, returning the folder path
   and up to 50 file paths. The owner commits, moves or deletes them, then tries again.
   No forced removal from the app. This avoids a second confirmation flow and the
   Desktop/Mobile split.
4. No schema change. The operation receipt records the result and replays it; a later
   reconcile sees the worktree is no longer registered.
5. UI: ended assignments with a worktree show "Remove worktree", with a confirmation
   naming the folder and saying the branch is kept. The dirty refusal lists the files and
   the folder path. Same behaviour on Desktop and Mobile.
6. Contracts: owner mutation in `kohaku/remote/contracts/operations-v1.json`,
   `mobile/contracts/operations-v1.json` and `desktop-parity.json`; the `edge.py` /
   `operations.py` allowlists; `_PROJECTS_MUTATION_ACTION_PATHS` and the request-limit
   route table test.

### Files

`kohaku/projects/{worktree,mutations}.py`, `kohaku/webui/ws_http.py`, contracts and
allowlists, `tests/webui/test_projects_request_limits.py`,
`webui/src/components/projects/*`, `webui/src/lib/api.ts`, locales.

### Tests

Against real temporary git repositories: clean removal deletes the folder and keeps the
branch; dirty and untracked files refuse with the list and leave everything in place; an
active writer blocks; an active assignment blocks; an unregistered folder, a symlink, the
main checkout, and a worktree of a different repository all refuse; replay returns the
stored result; a non-owner is refused. WebUI: confirmation and dirty-list rendering on a
narrow layout, single submit.

### Done when

The owner can remove a finished worktree from Projects in one confirmed step, the branch
survives, and uncommitted work is never deleted by the app.

---

## Optional: H2 + H3. Workers cut off by a crash

Only worth doing if hard crashes turn out to be common in practice (for example the
Desktop app being force-quit while workers run).

### Design

1. In `_derive_live_activity` (`projection.py:1368`), when a lease is held and this
   gateway has no run for the session: if the lease's `acquired_at`
   (`source_store.py:659`) is earlier than this gateway's start time and a non-blocking
   lock attempt succeeds (as `execution_lock_guard` does with `timeout=0`,
   `execution_owner.py:413`), return a new state `interrupted`. A lease taken before this
   process started cannot be held by it, so the lock check is safe here. Every other doubtful
   case stays `unknown`. The probe lives in the session layer and is exposed through
   `kohaku/projects/protocols.py`; it never writes metadata.
2. UI: "Stopped when Kohaku closed unexpectedly", with "Open to continue", which opens
   the worker chat where the existing recovery notice (`RecoveryNotice.tsx:99`) offers
   Continue. No automatic resume and no new mutation.
3. `interrupted` is added to `projects-types.ts`, `project-format.ts`, `ProjectsView`,
   `LiveWorkStrip` and the locales; Mobile reads it through the existing read contract.

### Tests

A lease from before start with a free lock shows `interrupted`; a lease from before start
with a held lock (another process) stays `unknown`; a lease taken after start stays
`unknown`; the button opens the right chat and sends nothing.

---

## Not doing, and when to reconsider

- **H1 per-dispatch settlement:** reconsider if owners queue several dispatches to one
  worker and cannot tell which result belongs to which.
- **H6 worker alerts:** reconsider if owners miss waiting workers, or if the rule that a
  closed Desktop window stays silent changes, or if Mobile gains push.
- **H4 migration backup:** add with the next schema migration.
