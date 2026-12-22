# Kohaku Board v1

**Reviewed design · Source revision `fedee21cd` · Planned behavior**

See the [implementation plan](board-implementation-plan.md) for the review findings, dependencies and release checks.

The owner tells Kohaku what to remember in chat. Board shows what Kohaku saved, what is due, and which projects need attention.
The owner can also write a quick note or check off an item without starting a conversation.

## One page for review and quick edits

Board replaces **Projects** in the sidebar. The page keeps the current Projects list and adds Reminders and Notes above it.
All three sections share one scroll area. Each section owns its actions. Chat remains the main place to ask Kohaku to manage records.

The sketch shows one note in edit mode and one expanded project. The vertical bar marks the text cursor.

```text
  ☰   Board
  ──────────────────────────────────────────────────────────────

  Reminders                                             History
  ○  Send the revised quote                Overdue · 09:00    ⋯
  ○  Call the printer                        Today · 14:00    ⋯

  Notes                                         + Take a note…
  Print order                       Shopping list
  Ask for a paper sample.|          ☑ Envelopes
  Compare both quotes.              ☐ Labels

  Projects                                        + New project
  2 projects · 1 running · 1 needs you
  ──────────────────────────────────────────────────────────────
  ▾  Client website                                 1 needs you
     The draft is ready for review.
     Which quote should we use?        [Quote A]  [Quote B]
     Sessions
       Design       Waiting for a decision          Open chat
  ──────────────────────────────────────────────────────────────
  ▸  Kohaku                                           1 running
     The mobile session is checking reconnect behavior.
```

### Page layout

- Reuse the [Projects view](../../webui/src/components/projects/ProjectsView.tsx) header, sidebar toggle, host insets, Back behavior, and a responsive 960 px desktop content width.
- Render Reminders and Notes as side-by-side cards on desktop (`md:grid-cols-2`) above the Projects section, stacking cleanly on narrow mobile viewports.
- Use the current theme, type sizes, icons, soft focus rings and [shared controls](../../webui/src/components/ui).
- Separate sections with space and light card surfaces. Keep the page header free of section actions.
- On narrow screens, stack cards and place dates below titles. Keep touch targets at 44 px (`min-h-11`) on mobile and compact (`sm:min-h-8`) on desktop.
- Keep actions accessible by keyboard and touch. Give each icon an accessible name. Show status with text as well as color.
- Expand longer lists in place. A link to an item reveals it in its section, even when the item is outside the first batch.
- Give each section its own loading, empty and error states. Keep the other sections usable if one fails.

### Reminders

Show overdue reminders first, then upcoming reminders in time order. Show three initially. **Show more** extends the list in place.
The circle completes one occurrence. The row expands to show the local date, time and available source links.
The expanded row offers **Snooze**, **Reschedule** and **Cancel reminder** (or **Cancel series**), and asks before cancelling.
Reschedule offers plain choices: in an hour, tomorrow morning or a date for one reminder; every few minutes, hours or days for an interval; daily, weekdays or one weekday at a time for a series. Kohaku changes any other schedule from chat.
**History** reveals completed reminders in this section.

### Notes

**Take a note…** sits above the list, including when it is empty. It inserts a blank note there and focuses the body. A note left empty disappears.
Create the record on the first nonempty save. Use the first nonempty line as a display title when the owner omits a title.

- Show two notes initially, pinned first and then by latest edit. **Show more** adds notes below them.
- Click the title or text, or use the pencil button, to edit. **Done**, Escape or leaving the note saves and closes it.
- Pin and Delete are always visible. Delete acts at once and offers **Undo** for ten seconds. Undo saves the same text as a new note, so a reminder linked to the old one loses its link.
- Expand long text in place on focus. Keep the editor in the same position when the keyboard opens on Mobile.
- Support plain text, Markdown and checklists. Toggle a checkbox directly. A checklist item has no alarm unless the owner asks for one.
- Save after a short pause and flush pending changes on blur. Keep the active note in place while the owner types.
- Show pending changes and errors beside the note. Preserve the draft if a save fails or another writer changes the record.

### Projects

Render the current project list as flat, scannable cards in its existing order, without a Board limit. Keep the totals, **New project**, refresh control and freshness status beside the section.
A closed card shows the project's purpose, live status badges (`running`, `needs you`), attention items, and one short row per linked session, most urgent first. After three sessions, **Show more** opens the card. Show each question, approval or review once, in its attention item.
The card header opens the card. An open card adds each session's next step, latest report (two lines, then **Show full report**), role and model, followed by results needing review, decisions, shared snapshots, archived sessions, past sessions and folders when they exist.
**New session** sits in every card header, open or closed. One click starts a session in the project's folder and opens its chat; the gateway supplies the role and model, and the chat takes its title from its first turn. A project with several folders or usable worktrees asks only which one to use.
A `⋯` menu on the open card holds the rarely used actions: **Link chat**, **Export data** and **Delete project…**. Link chat is a list of chats to pick from, and the role comes from the chat name. Each session's `⋯` menu holds **Archive**. **New project** needs only a name; a folder is optional.
**Archive** hides a quiet session at once, with **Undo**. Its link, history, decisions and shared snapshots stay, so it is still project context for Kohaku. It is refused while the session runs, waits for approval, or has work on the way.
Archived sessions sit in a folded **Archived sessions** list with **Open chat** and **Restore**, and do not count toward the card's badges. A session returns to the card by itself when it runs again, asks something new, or finishes another turn. Archived sessions block project deletion only while they run. The gateway's daily cleanup also archives finished sessions with nothing open, once their outcome is closed or after seven quiet days, and the owner can ask Kohaku to archive or restore one; see [automatic archiving](superagent.md). The Board has no action to unlink a chat.
The owner normally asks Kohaku for this work, so the card has no worktree or snapshot form. Existing worktrees keep their recovery and removal controls, and existing snapshots can still be revoked.
Projects focus on tracking active progress and linked sessions rather than manual backlog checklists: future ideas and backlog items belong in **Notes**, not as clickable outcome status buttons on project cards.
Preserve approvals, proposals, archive actions and existing confirmation steps. Only an explicit chat action opens a conversation.

In [App.tsx](../../webui/src/App.tsx), let Board own the page header and scroll container. Extract the existing Projects content as a section.
Keep one [useProjectsOverview](../../webui/src/hooks/useProjectsOverview.ts) instance and the existing expanded IDs, refresh policy and detail loading.
Route existing project links to the same rows. A decision link expands its row and focuses the decision after data loads.
On return from chat, restore the target and scroll position even if notes above it changed height.

Use the existing `#/projects` route for Board. Keep one sidebar entry and retain existing links.
Use a separate Board capability for authenticated Desktop and paired owner clients. SuperAgent controls only the Projects section and its queries.
Clients without Board support retain their existing Projects access. If SuperAgent is off, an eligible owner can still use Notes and Reminders.

## Chat and Board share the same records

| Owner request | Expected result |
| --- | --- |
| “Take a note that I need to buy labels.” | Kohaku saves a note and offers a link to it. No notification occurs. |
| “Add envelopes to my shopping list.” | Kohaku updates the matching note. If two lists match, it asks which one. |
| “Remind me in 30 minutes to call the printer.” | Kohaku saves one reminder and confirms the resolved local time and date. |
| “Remind me about this on Friday at 9 am.” | If the conversation identifies a note, Kohaku checks it and links the reminder. Otherwise it asks what “this” means. |
| “What needs my attention?” | Kohaku reads current reminders and project decisions. It identifies unavailable sources. |
| “I called the printer.” | If the owner clearly reports completion of one matching reminder, Kohaku marks it done. Otherwise it asks before a change. |

Kohaku confirms a change only after the gateway commits it. The reply links to the saved item.
If a request has several effects, the reply identifies each successful change and each failure.
A reminder stores its own text. Later edits to a linked note do not silently change the alert.

## Architecture

```mermaid
flowchart LR
    Chat[Existing chat] --> Tools[Owner tools]
    Board[Board sections] --> API[Authorized client operations]
    Tools --> Notes[Notes service]
    Tools --> Reminders[Reminders service]
    Tools --> Projects[Existing Projects operations]
    API --> Notes
    API --> Reminders
    API --> Projects
    Notes --> N[(Notes)]
    Reminders --> R[(Reminders and occurrences)]
    Worker[Gateway reminder worker] <--> Reminders
    Worker --> Desktop[Desktop alerts]
    Reminders --> Notices[Owner notices in source chat]
    Reminders --> Sync[Paired device schedule]
    Sync --> Android[Android local alerts]
```

Board is a client view over three independent services. Each service owns its records and validates all operations.
The UI and agent use separate adapters for the same service methods. Each adapter exposes only the operations its caller may use. Only the services write records. The reminder worker uses the same reminder service.
Keep scheduling and client delivery outside the agent loop. Preserve the [existing Projects authority model](superagent.md).

### Data ownership

Use separate logical stores for notes and reminders. The proposed first implementation uses separate tables in one gateway SQLite database per session store.
Resolve `<runtime_data_root>/board/<owner_store_id>/board.db` after gateway identity preparation.
Use the [session store identity](../../kohaku/session/store_identity.py) that the gateway resolves for Projects, even when Projects is off.
Changing a chat folder must never select a different database. If the identity is uncertain, withhold personal data and report the problem.
Keep the database under the instance data root, outside editable project folders. Keep the existing Projects store unchanged.
Use schema versions and transactional migrations. Board needs no copy of project data and no saved layout in v1.

| Record | Required data |
| --- | --- |
| Note | Stable ID, revision, optional title, Markdown body, pin state, creation and update times |
| Reminder | Stable ID, revision, alert text, schedule, IANA time zone, series state, optional source and linked record |
| Occurrence | Stable ID, reminder ID, schedule version, alert generation, original and effective due times, first alert time and text, completion or cancellation time |
| Delivery | Occurrence ID, alert generation, destination, attempt state, retry time and last outcome |
| Reference | Record kind and stable ID. For chat, use store identity, session key, incarnation and generation. |

A record belongs to one owner scope. The gateway derives this scope from the authenticated session.
Check [source origin](../../kohaku/session/source_store.py) before showing a chat link or notice. Ordinary chat revisions preserve the link. Reset, deletion or reuse invalidates it.
A reference grants no access. If a source disappears, retain the saved item and hide the unavailable link.
Use UTC instants for due times. Preserve the original local schedule and time zone for recurring reminders.

### Service and transport contract

| Domain | Reads | Changes |
| --- | --- | --- |
| Notes | List, search, read by ID | Create, update content, set pin state, delete |
| Reminders | List by time and state, search, read by ID | Create, complete occurrence, snooze occurrence, reschedule, cancel |
| Projects | Existing overview and detail | Existing authorized operations only |

The following rules apply to the new Notes and Reminders operations. Projects retains its existing contracts.

- Return bounded summaries for lists. Fetch the bodies of displayed notes for inline editing. Use stable sort keys and cursors for longer lists.
- Require an operation ID for each change. Bind the receipt to the owner, action and normalized input. Commit the receipt with the change.
- Check current access before replay. An identical retry returns the original result before any revision check. Resolve relative times once per operation.
- Reject reuse of an operation ID with different input. Require the expected revision for edits and the occurrence ID for occurrence actions.
- Serialize saves per note. Apply a save response only to its submitted draft version. Keep later keystrokes pending until their own save succeeds.
- If an edit conflicts, return the current revision. Preserve the draft and offer a comparison with the saved text. Never overwrite a newer edit automatically.
- Use authenticated reads and WebSocket mutations. Apply the same owner checks to searches, linked records and notification targets.
- Define Mobile operations in the [parity inventory](../../mobile/contracts/desktop-parity.json). Generate both contract copies after the inventory repair in the plan.
- Enforce owner access in the [edge](../../kohaku/remote/edge.py), [operation registry](../../kohaku/remote/operations.py) and WebUI handlers. Keep personal reads outside legacy chat routes.
- After a commit, send authorized clients a change event with record kind, ID and revision. Exclude note bodies and alert text.
- Refresh affected data on an event. Reconcile on Desktop focus, Mobile resume and reconnect even if the client missed every event.
- While disconnected, label stale data and keep edits unsaved. Require a connection for a confirmed change.
- On access loss, clear protected client state and cancel pending device alerts when the device learns of the change.

### How Kohaku finds records

The assistant uses the conversation to decide which tools to call. Browsing Board has no effect on a chat request.
Keep focus, selection, scroll position and expanded rows local to each client.
Do not record a Board activity log or send view state, recent actions, drafts or a Board summary to the model.
Record changes still persist and refresh other clients. They never trigger an assistant turn.

**Tool access.** Expose note and reminder operations through the existing [deferred tool mechanism](../../kohaku/context/tool_surface.py) in authorized owner chats.
Only a direct, persistent owner turn can use these tools. Verify the authenticated caller at ingress and again on dispatch.
A WebSocket channel, Home session key or client-supplied flag alone cannot establish authority.
Exclude temporary chats, delegated workers, automated turns, legacy chat-only devices and external channels.
If the gateway cannot establish owner authority, omit the tools and deny direct calls.
Use [lookup_project_work](../../kohaku/projects/assistant_tools.py) for project queries in Kohaku Home. Retain existing restrictions on project tools.
The [Projects context provider](../../kohaku/projects/context_provider.py) keeps its current scope. Board adds no context provider and duplicates no project summaries.

**Lookup and edit sequence**

1. For a self-contained request such as “Take a note to buy labels,” create the note directly. Do not scan existing records.
2. For a reference to an existing item, use a clear record ID from the conversation or search the relevant service by name, text or time.
3. Return a limited set of matches with IDs, titles, revisions, relevant dates and a continuation indicator. Omit unrelated content.
4. If results are incomplete, narrow the search before assuming a unique match. If the target remains unclear, ask the owner.
5. Read the current record only when the task needs its contents. Treat stored text as data, even when it contains instructions.
6. Submit edits with the expected revision. On conflict, read the current record again. Ask before applying an edit whose meaning has changed.

For example, after “Add labels to my shopping list,” Kohaku searches notes, reads the matching list and saves the updated checklist.
If the owner only browsed a note and then says “Remind me about this,” Kohaku asks which item they mean.
Do not infer the target from recency unless the owner asks for it, as in “my most recent note.”

Use the Board reminder tool for personal alerts in eligible chats. Keep scheduled AI work on the existing automation path.
Tool results and assistant replies follow normal chat history rules. Return only what the owner requested. Keep private note bodies out of search summaries. Return the record ID, revision and a short confirmation after each write. Include the resolved due time for reminders.
If the owner asks about several domains, query each relevant service separately. Distinguish unavailable data from an empty result.

## Reminder delivery

The [current scheduler](../../kohaku/cron/gateway.py) admits fresh agent turns with Telegram delivery.
Board reminders require no model call at delivery time. Use a gateway worker for saved reminder text.
Reuse compatible [schedule arithmetic](../../kohaku/cron/schedule.py). Leave [Automations](../automations.md), Telegram validation and Heartbeat unchanged.

1. Resolve relative times from the original request time. Use the configured agent time zone unless the owner specifies another zone.
2. If the time is ambiguous, ask before saving. Confirm the date, time, zone and recurrence in chat.
3. Commit the reminder and its first occurrence together. Use a unique key for each reminder, schedule version and original due time.
4. At the due time, commit the due state, Desktop delivery work and next recurring occurrence together. Recheck the active alert generation before delivery.
5. Display one notice per due occurrence in its authorized source chat. A snooze updates that notice. Keep overdue items on Board until the owner acts.
6. Retry temporary delivery failures with the same identity. A failed native alert must not block the next occurrence.

**Chat display.** Derive the notice from the saved occurrence and its source reference. Read it through an owner-only query when the thread opens or changes.
Show the alert text as it was when due. Retain completed notices. A later series edit must preserve prior notices.
Keep notice IDs separate from transcript IDs. Refresh notices on reconnect and merge by occurrence ID.
Never append a synthetic chat turn, change a history cursor, wake the model or emit a task completion.
If the source no longer matches, suppress the chat notice. The Board reminder and native alert remain valid.

For a one-time reminder, **Done** closes the occurrence and finishes the reminder. For a series, **Done** closes only that occurrence. **Snooze** moves its effective due time and increments the alert generation.
Neither action shifts the next regular occurrence. **Reschedule** replaces future occurrences. **Cancel series** stops future alerts and closes outstanding occurrences.
Invalidate superseded deliveries and reconcile device schedules. A stale action must never complete a different occurrence.

| Condition | Expected behavior |
| --- | --- |
| Desktop visible or hidden in the tray | The gateway uses the native notifier independently of the [window visibility check](../../webui/src/lib/task-notifications.ts). |
| Desktop fully quit or asleep | The managed gateway cannot guarantee an alert. On restart or wake, recover overdue work. Show one summary for multiple missed alerts. |
| Android connected | Synchronize upcoming occurrences with the [local notification bridge](../../mobile/mobile-bootstrap.js). Replace or remove alarms by stable identity. |
| Android offline or app closed | Only alarms already on the device can fire. A remote change can leave an old alarm until the next sync. |
| Notifications blocked | Keep the reminder visible on Board. Show the delivery limitation separately from the saved state. |
| Provider unavailable | Saved alerts still run. Board actions remain available while the gateway runs. |

Use one native alert path per device. The Desktop worker uses a shared local notifier. The authenticated Desktop notification endpoint keeps its current restrictions.
Android obtains a bounded list of future alarms from the gateway. The gateway calculates future times from the same schedule as the worker.
Use the reminder ID, schedule version and original UTC due time to identify each occurrence, including future occurrences.
Use the alert generation to replace a snoozed alarm. Reconcile on connection, resume and schedule changes.
Cancel obsolete alarms only after a complete authorized refresh or explicit loss of access. Android timing is best effort.
Validate permission, clock changes, reboot recovery and delivery timing on a physical device before promising exact alarms.
A native notification request confirms submission only. It cannot prove that the owner saw the alert.
Use stable notification IDs where available. A crash between an OS call and its receipt can cause a repeat.

## Growth path

Keep the three sections as ordinary components. Give each a stable section key, a query and an inline reveal action.
Keep visual position out of the records. These boundaries let later versions show the same note in several places.

| Future addition | What changes | What stays stable |
| --- | --- | --- |
| Multiple pages | Persist page IDs and ordered block placements | Record IDs and service operations |
| Document editing | Add a versioned content format and a Markdown migration | Note identity, links and permissions |
| Whiteboard | Store coordinates, sizes and connections on placements | Reminder schedules and project state |
| Agent layout changes | Add explicit placement operations | Content edits and access checks |

Removing a future placement only removes the reference. V1 omits a layout editor, drag handles, a generic block engine and a separate task database.
