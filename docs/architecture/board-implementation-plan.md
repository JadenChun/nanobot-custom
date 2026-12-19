# Kohaku Board v1 implementation plan

**Board v1 is available for local verification. Packaged client checks remain open.**

Set `gateway.board` to `true` in the gateway configuration. Restart the gateway and reconnect the client.
The default is `false`. This setting also controls the reminder worker. If you disable Board, the gateway stops reminder delivery.
The gateway retains the database. Check pending device alarms before you disable Board.

Board uses the existing Projects route. It shows projects, editable notes and reminders on one page.
The agent can request saved records through owner tools. The client does not send a stream of Board actions to the agent.
The Mobile contract has 147 operations. The parity checker covers 169 rows.

The checks used a local gateway, Chromium and a scripted model adapter.
They covered note edits, checklist persistence, owner tool calls and a due notice in the source chat.
The local test environment blocked native alert delivery. Verify packaged Desktop and physical Android delivery before general release.
Check permissions, sleep, reconnection, alarm cancellation and notification taps on the devices.

The following review and work packages describe the original design at `fedee21cd`. See the [Board design](board.md) for the target behavior.

## Review findings

| Area | Current code | Decision |
| --- | --- | --- |
| Navigation | [App.tsx](../../webui/src/App.tsx) redirects the Projects route, provides sidebar actions and mounts the view only with SuperAgent. | Separate Board availability from Projects. Keep the existing route and one scroll container. |
| Projects | [ProjectsView](../../webui/src/components/projects/ProjectsView.tsx) already renders decisions on collapsed rows and loads expanded details. | Reuse the list and its handlers. Keep decisions visible. Avoid a second list or nested page. |
| Tool authority | [RequestContext](../../kohaku/agent/tools/context.py) includes session and execution data. [Mobile frames](../../kohaku/remote/operations.py) allow ordinary messages from chat-only devices. | Carry verified owner authority from admission to tool execution. A chat ID cannot prove ownership. |
| Tool choice | [Agent instructions](../../kohaku/agent/context.py) and the [cron skill](../../kohaku/skills/cron/SKILL.md) currently direct reminders to cron. | Distinguish a personal alert from a scheduled agent task. Preserve existing Telegram behavior. |
| Chat history | [Source writes](../../kohaku/session/turn_writer.py) belong to a turn. The [WebUI transcript](../../kohaku/webui/transcript.py) is a separate display projection. | Read notices from occurrences in the source chat. Keep them outside both message logs. |
| Desktop | [Task notifications](../../webui/src/lib/task-notifications.ts) stop when the window hides. The [native command](../../kohaku/webui/ws_http.py) sits inside a local request handler. | Share the native notifier with the worker. Preserve authentication on the public handler. |
| Android | The [bridge](../../mobile/mobile-bootstrap.js) submits immediate task alerts and opens chats. | Add future scheduling, reconciliation and Board links. Do not depend on a running WebView. |

### Mobile contract findings before repair

The checked-in [server](../../kohaku/remote/contracts/operations-v1.json) and [Mobile](../../mobile/contracts/operations-v1.json) copies match byte for byte.
The [parity checker](../../mobile/scripts/check-desktop-parity.py) reported 23 errors across 165 inventory rows before Board changes.
They concern Projects mutations, provider deletion and local file preview.

An isolated run of the [generator](../../mobile/scripts/build-operations-contract.py) produced 145 operations, the same count as the checked-in copies.
It removed 18 Projects action names and dropped `ws_type` from `projects.project.purge`.
The [inventory](../../mobile/contracts/desktop-parity.json) omits fields that the generator reads from each API entry.
A count comparison alone would miss the regression. No checked-in contract was regenerated during review.

## Work packages

Each package below defines an observable completion condition. Packages 1 and 2 can proceed independently.
Package 3 needs both. Package 4 uses the same service boundary as package 3. Packages 5 and 6 complete delivery and integration.

### 1. Preserve Projects inside the Board shell

- Extract the section from ProjectsView. Move the header, scroll container and return target into the Board shell.
- Keep [Sidebar](../../webui/src/components/Sidebar.tsx), the document title and hash routing consistent. Retain `#/projects` and existing chat return links.
- Keep a single [overview hook](../../webui/src/hooks/useProjectsOverview.ts). Preserve the badge, proposals, refresh, confirmations, stale state and owner controls.
- Introduce the Board capability in [settings](../../kohaku/webui/settings_api.py), gateway startup, [Mobile bootstrap](../../kohaku/remote/edge.py) and the [client provider](../../webui/src/providers/ClientProvider.tsx).
- If the capability is absent, keep the old Projects behavior. If present, render personal sections only for owners. Preserve legacy project access.
- Keep the capability off in release builds until the required services are available. Use the existing theme, translations and touch controls.

**Exit check.** Open a decision link, expand two rows, open a session and return to the same position.
Check Desktop and narrow Mobile layouts. With SuperAgent off, Board must work without project requests.

### 2. Establish the owner boundary and repair contract generation

- Reconcile the 19 changed definitions against live handlers. Classify the provider deletion and local preview routes without widening current access.
- Regenerate both contracts in isolation. Compare every existing action, path, scope, replay rule and bound before adding Board rows.
- Trace the production [Mobile composition](../../kohaku/remote/composition.py) and [WebUI ingress](../../kohaku/webui/inbound_commands.py). Use the authenticated local client or the verified owner installation.
- Carry a server-issued, turn-scoped grant to eligible tools. Exclude it from model input, stored messages and child requests.
- Check the current grant on lookup, write and replay. Deny access after revocation or when a resumed request lacks proof.
- Verify both discovery and execution through the [tool surface](../../kohaku/context/tool_surface.py) and [registry](../../kohaku/agent/tools/registry.py).
- Keep Board records, reminder notices and change events owner-only. Existing chat replies remain visible to readers of that conversation.
- Check what legacy clients can read from tool traces. Exclude private Board results from unauthorized live frames and history responses before enabling tools.

**Exit check.** The parity checker passes. Existing contracts regenerate without unintended differences.
A legacy device can retain its normal chat rights without gaining a Board query, tool, change event or notice.
Verify the same restrictions on a direct tool call, after a reconnect and after revocation.

### 3. Deliver Notes from chat through inline editing

1. Add a small `kohaku/board/` package for storage, operations and receipts. Resolve identity after [gateway preparation](../../kohaku/cli/gateway_runtime.py).
2. Pass the services through [ChannelManager](../../kohaku/channels/manager.py) and [GatewayServices](../../kohaku/webui/gateway_services.py) outside the SuperAgent branch.
3. Implement versioned note storage and the common receipt rules in the design. Fail independently of chat and Projects on database errors.
4. Add owner reads and mutations through [ws_http](../../kohaku/webui/ws_http.py). Use the contract below on Desktop and paired Mobile.
5. Add a deferred `notes` tool with list, search, get, create, update and pin actions. Register it independently of the Home project tools.
6. Send content-free invalidations through the [WebSocket runtime](../../kohaku/channels/websocket/runtime.py). Filter recipients before delivery. Refresh via the [shared client](../../webui/src/lib/kohaku-client.ts).
7. Implement inline notes with stable keys, keyboard editing, Markdown checklists, pinning and one pending save per note.
8. Keep drafts in memory across Board navigation. Reconcile on focus and resume. Warn before discarding an unsaved draft.

**Exit check.** Ask Kohaku to create a list. Edit it on Board and retrieve the saved version through chat.
Retry a timed-out create and verify one note. Change that note from another client during typing and verify that both versions remain recoverable.
Opening, editing or scrolling Board must never add a model request or attach view state to a later message.

### 4. Deliver reminders on Board and Desktop

- Implement one-time, interval and local calendar schedules with [next_fire](../../kohaku/cron/schedule.py). Preserve the original time zone.
- Add reminder, occurrence and delivery tables. Store a schedule version separately from the record revision and the alert generation.
- Start one worker per active gateway store. Wake it on schedule changes, startup and clock recovery. Stop it before closing storage.
- Process overdue occurrences in bounded batches. Commit due work before native calls. Retry interrupted deliveries by stable identity.
- Advance a series from its original schedule. Recheck cancellation and generation after a worker claims an alert. Group missed Desktop alerts after wake.
- Extract the local notifier from the Desktop handler. Retain platform support checks and tag replacement. Keep the existing test notification action local.
- Add a deferred `reminders` tool. Update conditional [instructions](../../kohaku/agent/context.py), [template guidance](../../kohaku/templates/AGENTS.md), [tool guidance](../../kohaku/templates/TOOLS.md) and cron skill routing.
- Implement inline reminders, history and occurrence actions. Link successful chat receipts to the saved item. Show notification failures separately from save status.

**Exit check.** Create an alert by chat. Hide the window and make the provider unavailable. Verify a native alert and one overdue occurrence.
Check restart, sleep, ambiguous time, a repeated local hour, snooze, completion and cancellation during retry.
Confirm that personal reminders work with gateway cron disabled and that existing Telegram jobs retain their contract.

### 5. Show reminders in the original conversation

- Resolve the chat from its authenticated [source origin](../../kohaku/session/source_store.py). Never accept a destination supplied by the model.
- Add an owner-only notice query and a small notice list within [ThreadShell](../../webui/src/components/thread/ThreadShell.tsx). Use the occurrence as the durable source.
- Refresh on thread open, invalidation and reconnect. Deduplicate by occurrence ID. Retain completed notices and update snoozed ones.
- Keep notices separate from turn grouping, provider messages, fork input, token counts, history cursors and task completion sounds.
- Route note and reminder links to the correct section and item. Validate the ID and current access before display.

**Exit check.** Let an alert fire during an active turn. Reopen the chat after a missed event.
Verify one notice, unchanged turn history and no second notification. A reset, deleted, forked or reused chat must not inherit the notice.

### 6. Synchronize Android alarms and qualify the release

- Add a bounded schedule read for paired owners. Return upcoming UTC alarm times and stable occurrence identities from the gateway.
- Extend the Capacitor bridge with pending-alarm inspection, scheduling, cancellation and tap handling. Keep task notifications and service IDs separate.
- Schedule one native alarm per future occurrence. Preserve the mapping to native IDs across restarts and handle collisions.
- Reconcile on sync, resume, reconnect and schedule changes. Ignore incomplete or older responses. Remove this owner's alarms on logout or revocation.
- Check the native permission state. Show whether alerts are blocked, delayed or waiting for synchronization. Do not promise exact timing.

**Exit check.** On a physical Android device, test a locked screen, app closure, reboot, offline delivery, denied permission and a changed time zone.
Cancel from Desktop while the phone is offline. Verify reconciliation after reconnect and disclose that a previously scheduled alert can fire before sync.
Check that an alarm tap opens the correct record. Confirm normal task alerts still work.

## Client contract

The client reads `GET /api/board?kind=…&offset=…`. The gateway checks owner access.
The client uses `board.change` for writes. The remote route is `/api/board/change`.
The payload includes an action and an operation ID. Changes to existing records include a revision.

| Read kind | Actions or scope |
| --- | --- |
| `notes` | `note.create`, `note.update`, `note.pin` |
| `reminders`, `history` | `reminder.create`, `reminder.reschedule`, `reminder.cancel`, `reminder.complete`, `reminder.snooze` |
| `notices` | The `session` parameter selects the source chat. |
| `alarms` | The paired client can read up to 48 alarms per page. |

Use the standard owner read path in [http.ts](../../webui/src/lib/http.ts). Keep personal data out of the legacy chat read allowlist.
Register each action in the WebUI route map and inventory. Apply scope and payload checks in [operations.py](../../kohaku/remote/operations.py) and [edge.py](../../kohaku/remote/edge.py).
Use [shared WebUI dispatch](../../kohaku/webui/inbound_commands.py) for production writes. The isolated [data server](../../kohaku/remote/data_server.py) cannot establish production behavior.

The UI creates an operation ID before sending a write. Keep it stable across uncertain retries.
Use the same ID for the payload and transport request. Expose the client's optional request ID in the [transport interface](../../webui/src/lib/api.ts).
For tools, use the trusted execution identity for retries of the same invocation. A fresh invocation after an uncertain result must first check the saved outcome.
Return a conflict for stale revisions or changed input under an existing ID. Return an explicit unavailable state on storage failure.
Send `board_invalidated` with kind, record ID and revision only. A missing event must never prevent recovery on the next read.

## Verification and rollout

Use the [repository validation rules](../../AGENTS.md) for each implementation package.
Derive new behavior cases in an isolated requirements-only session. Apply the [migration gates](../migration/p6-error-attribution.md) to applicable Python repairs.
Run the relevant existing checks with each affected package. Add coverage for the new outcomes above.

| Area | Existing checks |
| --- | --- |
| Projects and navigation | [Projects view](../../webui/src/tests/projects-view.test.tsx), [overview](../../webui/src/tests/use-projects-overview.test.tsx), [app layout](../../webui/src/tests/app-layout.test.tsx) |
| Authority and tools | [Tool surface](../../tests/context/test_tool_surface.py), [project context](../../tests/projects/test_context_provider.py), [owner permissions](../../tests/remote/test_owner_permissions.py) |
| Mobile registry | [Operations](../../tests/remote/test_operations.py), [Mobile reads](../../tests/remote/test_mobile_projects_read.py), [mutation replay](../../tests/remote/test_projects_mutation_replay.py) |
| Reminders | [Schedule arithmetic](../../tests/cron/test_schedule.py), [gateway cron](../../tests/cron/test_gateway_cron.py), [notifications](../../tests/webui/test_notification_contract.py) |
| Client delivery | [Task alerts](../../webui/src/tests/task-notifications.test.ts), [Mobile alerts](../../webui/src/tests/mobile-task-notifications.test.ts), [socket recovery](../../webui/src/tests/mobile-socket-recovery.test.ts) |

Run `python mobile/scripts/check-desktop-parity.py` after inventory changes. Check both generated copies and review changes to operation counts in the registry tests.
Build the shared client with `bun run build` from `webui/`. Verify the owner workflow through the gateway and the packaged clients.
Enable Board only after the owner, recovery and device checks pass. Record the tested platforms and notification limits.

**Rollback.** Check active reminders before rollback. Keep the gateway worker active until you resolve pending reminders.
Reconcile device alarms before a downgrade. Preserve the database.

### Local verification record

The production WebUI build and 214 focused client tests passed. Chromium showed no horizontal overflow at 360 px.
The focused Python checks passed. The Mobile parity check and its self-test passed.
Python 3.14.10 and basedpyright 1.40.2 used the same virtual environment for both runs.
Each run used `.venv/bin/basedpyright --outputjson`. The repository comparator found 772 diagnostics in each report and zero new signatures.
Strict checking still fails on existing diagnostics.

| Python source manifest | SHA-256 |
| --- | --- |
| Before, tracked files | `99cd9661edf043f39a025ed22003a2972ac410694e4b2de41e2e0058c2b69dfb` |
| After, including new files | `08736a51c1452246f902555f04bab6becdaa2d979d264e287639448873ae64bd` |
