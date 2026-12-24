# Home and Standalone Sessions: Implementation Plan

Status: implemented · See the local verification record for coverage and limits.
Area: superagent | permissions | mcp | webui | mobile
Updated: 2026-12-24

This plan builds the decisions in [SuperAgent Home: Standard Permissions, MCP Access & Ad-hoc Session Dispatch](../architecture/superagent-home-permissions-and-adhoc-sessions.md) ("the design"). The design says what and why. This plan says in what order, where in the code, and how each part is checked. If the two disagree, the design wins.

## Order at a Glance

| Stage | Result for the owner | Needs | Status |
| --- | --- | --- | --- |
| 1. Message delivery | "Send now" works on chats Home started; Claude Code chats stay out of shared memory | — | done and reviewed, not tried in the running app |
| 2. Remove goals and decisions | They are gone from Home, the Board, the phone and the code | — | done and reviewed, not tried in the running app |
| 3. Optional Projects in saved data | Nothing visible; the empty goal tables go too | 2 | done and reviewed, not tried on a copy of the owner's `work.db` |
| 4. "Other chats" | Standalone chats appear in Work status and on the Board, on Desktop and phone | 3 | done and reviewed, checked with made-up data at Desktop and phone width, not tried in the running app or on a phone |
| 5. One switch and one chat tool | Home can start, send to, stop, archive and delete chats, with or without a Project | 1, 4 | implemented locally, tested with temporary stores and browser previews |
| 6. Home as a normal session | Access choice, MCP status, adding MCP servers, Project search, instant "remember this" | see stage | implemented and checked with temporary configuration, owner routing tests and browser previews |

- **"Other chats" comes before the chat tool**, so Home can never start a chat that Work status does not show.
- **6a (access choice) and 6b (MCP status) need none of the other stages.** They address the original complaint about Home, so they are good candidates to ship first.
- Each numbered item below is meant to be one reviewable pull request, unless it says otherwise.

## What Was Checked for This Plan

Read in the code, plus one throwaway test on a temporary database and one read-only count of the owner's work database. Nothing was run in the app, and no real data was changed.

- **The obvious way to change the database fails.** Replacing the `assignments` table inside today's migration stops with a foreign key error, even with deferred checks, because four other tables point to it.
- **A safer way worked in the test:** turn foreign keys off for the migration connection, rebuild the tables in one transaction, check every reference, then commit. A simulated crash halfway left the database unchanged, and all tables, indexes and triggers came back.
- **The test showed two rules the database will no longer enforce by itself** once a Project is optional. Stage 3 lists them.
- **The owner's work database is empty** (counted on 2026-12-24): no goals, decisions, questions, Projects, tracked chats or cards. That is why goals and decisions can be removed in one step instead of being phased out.
- **"Needs your answer" in Work status comes only from the old question records**, not from `ask_user`. Removing those records without a replacement would leave the label with nothing behind it.
- **`memory_search` does not read `raw_memories.md`**, where notes wait for Dream. An instant "remember this" needs search to cover it.

## Stage 1: Message Delivery

Small fixes that later stages rely on. Start with tests, because the design is based on reading the code only.

1. **Test sending to Claude Code chats.** Cover an idle chat, a running chat the owner started, and Stop. Use the fake SDK already used in `tests/harness` and `tests/webui/test_direct_claude_sessions.py`.
2. **Accept mid-turn messages on turns Home started**, in every kind of chat.
   - Today [`loop.py`](../../kohaku/agent/loop.py) marks a turn `steerable` only when it arrives through the normal message path. Home's turns already get a message queue from `_bus_turn_scope`, so the change should be small.
   - Keep the edit in `loop.py` minimal, and prove that a message arriving as the turn ends is either delivered once or refused, never lost.
3. **Keep Claude Code chats out of shared memory.** Add the check in `capture_rollout` ([`memory_pipeline.py`](../../kohaku/context/memory_pipeline.py)), so `/compact`, idle compaction and `/new` are all covered.

**Done when:** the new tests pass, and a compacted Claude Code chat leaves nothing in the memory folder.

## Stage 2: Remove Goals and Decisions

A full cutover: no hidden leftovers, no compatibility layer. "Goals" are called `outcomes` in the code. The old question records go as well, because answering one only ever created a decision. `ask_user` and its `/api/questions` routes are a different feature and stay.

Do it in one pull request, or in two that ship together, so the app and the gateway never disagree.

1. **Agent tools and instructions**
   - `manage_projects`: goal creation and the `outcomes` input ([`home_management_tool.py`](../../kohaku/projects/home_management_tool.py)).
   - `propose_work_action`: `confirm_decision` and every goal, question and decision input ([`assistant_tools.py`](../../kohaku/projects/assistant_tools.py)).
   - The report tool: the leftover question handling ([`reporting_tool.py`](../../kohaku/projects/reporting_tool.py)).
   - Home's summary and the worker instructions ([`context_provider.py`](../../kohaku/projects/context_provider.py)).
2. **Gateway code**
   - The four actions `projects.outcome.create`, `projects.outcome.update`, `projects.question.resolve` and `projects.decision.correct`, with their routes ([`mutations.py`](../../kohaku/projects/mutations.py), [`ws_http.py`](../../kohaku/webui/ws_http.py)).
   - Goal grouping and "needs review because a decision changed" in the overview ([`projection.py`](../../kohaku/projects/projection.py)). Sessions are listed directly under their Project.
   - Goal checks when reusing, starting, sending to and cleaning up chats (`reuse_policy.py`, `lifecycle.py`, `dispatcher.py`, `creation.py`, `retention.py`), and goal and decision references in `presentations.py`.
3. **App:** the goal, decision and old question parts of `ProjectsView.tsx`, `HomeView.tsx`, `ThreadShell.tsx`, `WorkProposalCard.tsx`, `WorkQuestionCard.tsx`, `ProjectCreationControls.tsx` and the Board, with their types and translations in every language.
4. **"Needs your answer".** Feed the label from open `ask_user` questions, which the gateway already lists at `/api/questions`. Today a chat waiting on one shows "Running", because Work status never reads them. The label must come before "Running" in `sessionState` (`session-status.ts`).
5. **Phone.** Remove the four rows from the inventory (`mobile/contracts/desktop-parity.json`), regenerate both contract files with `mobile/scripts/build-operations-contract.py`, and run `check-desktop-parity.py`. Rebuild the phone app with this stage: an older one still shows the old buttons, and pressing one is refused.
6. **Tests and docs.** Delete tests that only cover the removed features, and rewrite the ones that used a goal as setup. Update `superagent.md`, `work-tracking.md` and `board.md`.

The word "outcome" also means the result of a run elsewhere, for example in `delegation.py`, `native_admission.py` and `kohaku/cron/`. Leave those alone, and do not use a blanket search and replace.

The empty tables and columns stay in the database, unread, until version 12 in stage 3 drops them. That way the tables are rebuilt once, not twice.

**Done when:**

- Creating a Project, starting a chat in it, reporting, and the Board all work without goals.
- A search for the four action names, `confirm_decision` and `outcome_id` finds nothing outside old database migrations and history documents.
- A chat waiting on `ask_user` shows "Needs your answer" in Work status.

## Stage 3: Optional Projects in Saved Data

The riskiest stage for the code, although the owner's database is empty today. It is split so the database change can be reviewed alone. The safe upgrade steps stay, because work may be saved before this ships and other installations may have data.

### 3a. Database Version 12

In [`store.py`](../../kohaku/projects/store.py):

1. **Back up first.** Before any upgrade, copy `work.db` with SQLite's backup function to a file named after the old version. If the copy fails, stop and leave the database as it is.
2. **Rebuild with foreign keys off**, as tested. The setting cannot change inside a transaction, so `_migrate_sync` has to turn it off before it begins, run `PRAGMA foreign_key_check` before the commit, and turn it back on in every case.
3. **Make `project_id` optional** in `assignments`, `work_entries`, `dispatch_attempts`, `launch_reservations`, `creation_previews` and `work_proposals`. `shared_artifacts` stays Project-only.
4. **Drop goals and decisions in the same rebuild:** the `outcomes` table, every `outcome_id` column and the keys and indexes that use it, the `decision` and `question` report kinds, and the `dispatch_review_on_decision` trigger. If a database does hold such rows, they are deleted, and its chats, results and notes stay under their Project. The backup keeps the old rows. The unused decision inputs column of `dispatch_attempts` goes too.
   - *Saved cards and previews.* The models that read `work_proposals.payload` and `creation_previews.preview` refuse unknown fields, and stage 2 removed some. Take the retired fields out during the upgrade, or a card saved before stage 2 cannot be read.
5. **Put back the protection that empty Projects lose:**
   - *A report must match its chat.* The composite key is ignored when the Project is empty. Add a single-column key to `assignments(id)`, plus a trigger that refuses a row whose Project differs from its chat's. The test showed that the key alone lets a Project-less report attach to a Project chat.
   - *No duplicate sends or launches.* `idx_dispatch_attempts_step_claim` and `launch_pending_role` treat empty Projects as all different. Rebuild both for standalone rows, and update the matching `ON CONFLICT` clause in [`dispatcher.py`](../../kohaku/projects/dispatcher.py).

**Going back:** an older version refuses a version 12 database. The way back is to restore the backup, which loses work tracked after the upgrade. Say so in the release notes.

### 3b. Code Paths

1. **Models and queries** accept an empty Project in the dispatcher, lifecycle, reporting, retention and projection code. Use `IS ?` rather than `= ?` when matching a Project.
2. **Reporting.** The report tool and a short set of worker instructions work for a tracked standalone chat ([`reporting_tool.py`](../../kohaku/projects/reporting_tool.py), `_build_worker_block`).
3. **Memory.** Exclude only chats that belong to a Project, in all three places: [`memory_guard.py`](../../kohaku/projects/memory_guard.py), the marker query in `store.py`, and the rows written in [`mutations.py`](../../kohaku/projects/mutations.py).
4. **Joining a Project.** `attach_assignment` learns to move a tracked standalone chat. The chat record, its reports, sends and memory exclusion change together in one transaction.
5. **Cleanup.** Auto-archive and session deletion cover standalone chats.

**Done when:**

- A version 11 test database with every kind of row upgrades with everything except goals, decisions and questions intact, and a failure at any table leaves it unchanged.
- Deleting, archiving, reporting and joining a Project work for a standalone chat in tests.
- A standalone chat stays in shared memory, and leaves it when it joins a Project.
- The upgrade was tried on a **copy** of the owner's `work.db`, with their agreement. Never the live file.

**Settled in the review:**

- A delivered send no longer blocks archiving a chat or deleting its Project. Before, a chat that Home had messaged once could never be archived, because the send keeps its claim for good. A queued or unverified send still blocks both.
- Starting a chat without a Project, and cards without one, were left for stages 4 and 5.
- A preview saved before the upgrade with a goal in it is refused when confirmed. It has to be created again. The owner had none.

## Stage 4: "Other Chats"

1. **Overview.** Add an "Other chats" list to the existing overview ([`projection.py`](../../kohaku/projects/projection.py)), and include it in the running and needs-attention counts. Work status shows chats that are running, waiting, or finished today or yesterday; the Board shows them until they are archived.
2. **Home's summary** gets the same group, in the same short format and with a limit.
3. **App.** Show the group in `WorkMonitor.tsx` and `Board.tsx`. Check narrow phone screens, returning to the window, and reconnecting.
4. **Cards without a Project.** `project_id` becomes optional when deciding or withdrawing a card ([`ws_http.py`](../../kohaku/webui/ws_http.py), [`creation.py`](../../kohaku/projects/creation.py), `api.ts`). The card is found by its own ID and must belong to the current Home. Older apps can keep sending the Project.
5. **Finish notifications** also cover turns Home started ([`kohaku-client.ts`](../../webui/src/lib/kohaku-client.ts)), once per turn, and still only while the app is not focused.
6. **Phone.** No new phone action is planned. Regenerate the contract with `mobile/scripts/build-operations-contract.py` only if a row changes, and run `check-desktop-parity.py`. Build the phone app with this stage, and check what an older one does with a card that has no Project.

**Done when:** a standalone chat created in a test appears in Work status, on the Board and on a phone-sized screen, and moves out when it joins a Project.

**Settled in the review:**

- The gateway never sends an old finish event again when a chat is reopened, so a Home turn notifies once. The app already subscribes to running chats, so one it has not opened still notifies.
- An interruption names no turn. The app matches it to the turn that was running, and notifies once for a Home turn.
- A phone app from before this stage shows a card without a Project, but its Accept button does nothing. The phone app has to be built again before stage 5 is used from the phone.

## Stage 5: One Switch and One Chat Tool

### 5a. Rules and Switch

1. **One place decides whether a card is needed**, from the design's [Approval Rules](../architecture/superagent-home-permissions-and-adhoc-sessions.md#approval-rules). Neither the model nor the app can skip it.
2. **Folder rule.** Follow [A Folder Already in Use](../architecture/superagent-home-permissions-and-adhoc-sessions.md#a-folder-already-in-use), comparing real paths, and check again just before the chat starts.
3. **Check again at delivery.** `pre_release_gate` in the dispatcher reads the chat's current access and the current switch. If a queued message would now need a card, hold it and show one.
4. **New setting, off for everyone.** Use a new name so an old "on" is never carried over. Old config files with `start`, `steer`, `next_turn` and `autoApprove` still load, and those values do nothing. The settings request also accepts the old field from older phone apps and ignores it; today an unknown field is an error.
5. **The switch applies at once**, without a restart, with wording that covers starting and sending. Pick its place in Settings with a screenshot in the pull request.

### 5b. The `manage_chats` Tool

1. **Start and send**, with or without a Project, following [One Tool for Chats](../architecture/superagent-home-permissions-and-adhoc-sessions.md#one-tool-for-chats). The gateway picks the delivery. "Now" falls back to the queue, and Home says so.
2. **Track on first contact.** Home's first message to an untracked chat creates its record.
3. **Claude Code chats** can be messaged. A tracked one gets the short reporting instructions with its message, since it never sees Kohaku's extra context. Home starts only Kohaku chats.
4. **"Sent by Home"** appears on the message in the target chat, and "Sent to *chat*" with a link appears in Home.
5. **Remove `propose_work_action`** and update Home's instructions. Old cards must still open, so [`workProposals.ts`](../../webui/src/lib/workProposals.ts) and [`transcript.py`](../../kohaku/webui/transcript.py) accept both names. Linking a chat to a Project moves to `manage_projects`.

### 5c. Stop, Archive, Restore and Delete

1. Reuse the paths the app uses today: `stop_run_target`, the archive action, and `session.delete`. Move any logic that lives only in the web handler to a place both can call.
2. Stop, archive and delete always show a card. Remove the archive action without a card from `manage_projects`.
3. Stopping Home never stops the chats it started.

**Done when** tests cover each row of the approval table with the switch on and off, plus:

- a chat that switches to Full access while a message waits
- the switch turned off while a message waits
- a folder link that points outside the allowed folder
- a chat reset between lookup and send
- the same card accepted on two devices, which sends once
- a request that starts with "don't", which arrives as written

## Stage 6: Home as a Normal Session

| Item | Needs |
| --- | --- |
| 6a. Access choice | nothing |
| 6b. MCP status tool | nothing |
| 6c. Adding MCP servers | 6b |
| 6d. Project search and "remember this" | stage 3 for the search rule |

**6a. Access choice.** Replace the fixed Sandbox badge with the normal access control in `App.tsx`, `ThreadShell.tsx` and `ThreadComposer.tsx`. Home still starts in Sandbox. Full access applies to Home's own work only: chats it starts stay in Sandbox, and the approval rules do not change.

**6b. MCP status tool.** Record a reason from the fixed list where the connection fails ([`mcp.py`](../../kohaku/agent/tools/mcp.py)), and show it in Settings and to Home. The tool can list, test and reconnect. Reconnect retries one server with its approved setup and does not call `reload()`, which reads the whole config. Test that keys, arguments, address paths and raw errors never reach the model.

**6c. Adding MCP servers.** A card for adding, changing or removing a server, which saves through the existing Settings path. Keys are typed into the card and never enter the chat or its history. Auto-approve never covers it. Check on the phone too.

**6d. Project search and "remember this".** Only Home may include Project chats in `memory_search`, with the Project named in each result. "Remember this" saves a dated note for Dream to tidy. Make search read waiting notes, or the note will not be found until Dream runs.

### Local verification on 2026-12-24

#### Stages 1–5 and 6d

- The switch is in Settings under Model routing. Old launch-only settings do not opt anyone in. The gateway reads the saved setting again at delivery. A changed consent requirement holds the message and issues a new card. Dismissing that card withdraws the held message.
- Temporary gateway tests exercised standalone launches, first contact via `list_sessions`, automatic and confirmed sends, Project linking, archive, restore and deletion. A Home delete card does not cover attached automations. The owner must manage those in the app. Queue tests covered two devices approving the same card, delayed approvals and access changes.
- Home searches current Project chat sources in a separate in-memory index. Shared memory and Dream keep their normal eligibility checks. The `remember` tool writes a dated note through the existing Dream queue and checks that the request quote occurs in the current owner message. The assistant still has to recognize the owner's intent.
- Browser checks used the actual settings and card components with example data on desktop and at 375 px. The installed app, a physical phone, real Claude Code delivery and a copy of the owner's database were not exercised.
- All 496 Projects tests and 2,684 WebUI tests passed. Ruff, TypeScript, an isolated Vite production build and the 173-row mobile parity check passed. The broader Python run had 12,122 passing tests, 55 skips, 154 failures and 57 errors. No failing IDs were new against the review and stage-start lists. The frozen strict comparison found 1,009 diagnostics before and after with zero new signatures.

#### Integrated stages 6a–6d

- Home starts in Sandbox and can use Full access for its own work. Tests covered switching modes, preserving the saved choice and keeping Home and worker settings separate.
- Home can list, test and reconnect an approved MCP server. Changes use the Settings save path after the owner answers a card. Tests covered catalog and custom servers, stale Home and server identities, cancellation, repeat answers, and credential handling. A change to the saved target before activation prevents the replacement from connecting through that approval.
- Mobile gateway tests covered owner reads, write scopes and stale replies. The browser preview at desktop and 375 px used a dummy key and a simulated reply. No installed desktop build, physical phone, live third-party sign-in or real credentials were used.
- All 2,692 WebUI tests and 67 additional transcript tests passed. Ruff, TypeScript, an isolated Vite production build and all 175 mobile parity rows passed. The broad Python run had 12,143 passes, 55 skips, 154 failures and 57 errors. All failing IDs were in the frozen baselines. Strict checking still reported 1,009 diagnostics, with zero new signatures.

## Checks for Every Pull Request

1. Save the results from before the change, and compare. The repository has known type errors and failing tests, so the rule is **nothing new**.
2. `ruff check kohaku tests`. Do not run `ruff format`.
3. Strict types through `scripts/check_type_regressions.py`, which must report no new problems.
4. `pytest` for the changed area, always including `tests/projects`, `tests/harness`, `tests/remote`, `tests/webui`, `tests/agent`, `tests/context` and `tests/session`.
5. For app changes: `bun run test` and `bun run build` in `webui/`, plus a look at desktop and phone sizes.
6. For anything the owner will use: try it in the running app and say what was not tried.

Start from a branch that already has the folder access and background terminal fixes (`a5d89844f`, `8752c38d7`), because stage 5 and 6a touch the same permission behavior.

## Choices Made in This Plan

The design leaves these open. They stand unless the owner objects.

1. **The old question records go with goals and decisions**, since their only use was to create a decision. `ask_user` stays.
2. **One backup per upgrade**, kept until the owner deletes it.

## Not in This Plan

- Channel chats such as Telegram and Slack
- Starting Claude Code chats from Home
- Skipping the card for Full access chats
- Allowing local addresses for MCP servers
- Home posting its own message when a chat finishes
