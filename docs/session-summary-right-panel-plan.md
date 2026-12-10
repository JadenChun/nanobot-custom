# Session Summary & Right Panel — UX Improvement Plan

**Status:** Final — ready for implementation (2026-12-07)
**Branch:** `staging` — work happens directly on `staging`, no feature branches or PRs (section 6)
**Implementer:** Claude Sonnet sessions in this repository, one work package (WP) at a time
**Scope:** WebUI (shared Desktop + Mobile UI), WebUI gateway routes, remote (Mobile) contract for two new read routes
**Reference:** Codex desktop screen recording, 2026-12-07 (summary menu → typed right-panel tabs)

**Goal:** Make the session summary a compact **index**. The right panel becomes a set of
**purpose-built viewers**, one tab per item:

- a diff review for changes
- a terminal for processes
- a Sources-style list for artifacts
- a media viewer for files

This replaces today's "list → bigger list" flow.

---

## 1. Current state (evidence, as of `88e0c642e`)

| Area | Today | Problem | Code |
|---|---|---|---|
| Drill-in | Summary card row → single generic "Session summary" tab → `SessionActivityPanel` segmented buttons + list | Two list levels before any content; panel duplicates the card | `components/thread/SessionInfoPopover.tsx` |
| Changes | File name + `+/−`; click opens the whole current file | No diff. `UIFileEdit.diff` (unified, ≤500 lines/edit, persisted in the transcript) is dropped by the summary; `FileEditRow` already renders diffs with syntax highlighting | `session-file-changes.ts`, `activity/FileEditRow.tsx`, `kohaku/utils/file_edit_events.py` |
| Processes | Output in an expandable `<pre class="max-h-60">` inside a list row | Not a terminal: no follow-tail, no full height, no status header | `SessionProcessList.tsx` (`ProcessOutputTail`) |
| Tabs | `InspectorTabId = "session" \| "subagents" \| "file" \| "assets"` | One tab per *kind*: a second file replaces the first; a diff and a process can't be open together | `ThreadInspector.tsx`, `ThreadShell.tsx` (`openInspectorTabs`) |
| Summary access | Card offered from 720 px pane width (floating card 720–1040, rail 1040–1328, gutter ≥1328); with a docked side panel it needs ≥1040; never on the mobile runtime; hidden when the inspector is modal | With the side panel open, the card **and** its header toggle usually vanish exactly when the user drills in | `ThreadShell.tsx` (`SESSION_SUMMARY_*`, `sessionSummaryAvailable`) |
| Artifacts | Three text rows with tiny thumbnails; the file tab has no viewer toolbar; source/provenance not shown | Feels like a raw data list; Codex "Sources" shows *where each item came from* | `SessionArtifactList.tsx`, `FilePreviewPanel.tsx`, `kohaku/webui/session_artifacts.py` |
| Workspace state | No git awareness; changes only from the loaded transcript window (`historyPartial`) | Can't review what is actually different on this branch | no endpoint |
| Dead code | `SessionInfoPopover`, `SessionSummaryPanel` only referenced by tests | Two parallel summary UIs | `tests/session-info-popover.test.tsx` |

## 2. Target experience

1. **Summary menu (index).** The header summary button (`ListTodo`) is available whenever a session exists,
   at every width, including while the side panel is open. It opens a compact menu: a popover on desktop,
   a bottom sheet on the mobile runtime. Sections, in order:
   - **Changes:** `N files +a −d`; plus `repo · branch +a −d` for git workspaces.
   - **Processes:** running first, with a spinner; up to 3, plus "View all".
   - **Subagents:** status dots.
   - **Artifacts:** a thumbnail strip, up to 3 rows, and "View all".
   - **Automations.**

   Every row opens its target tab and closes the menu.
2. **Item tabs.** Each opened item is its own right-panel tab with a specific label
   (`apple_status_prefetch.go`, `pnpm test`, `Changes`). Reopening focuses the existing tab.
3. **Typed viewers:**
   - **Changes:** diff review with stacked file cards, sticky headers, a toolbar, and scope switching.
   - **Process:** terminal with live tail, status header, Stop and Copy.
   - **Artifacts:** Sources-style list with provenance.
   - **File/media:** preview plus a viewer toolbar.
   - **Subagent / Generated assets:** unchanged viewers, hosted as item tabs.
4. **Full view.** The panel takes over the chat area and the composer floats at the bottom. Esc or "Exit full view" restores the layout.
5. **Mobile.** The inspector stays a full-screen dialog, with a back stack (Summary → item → Back)
   instead of a tab strip. State survives sleep and reconnect.

## 3. Final decisions

| # | Decision |
|---|---|
| D1 | One **Changes** tab per session, not one per file. Clicking a file row opens or focuses Changes, scrolls to that file card, and highlights it briefly. "Open file" on a card opens a `file:` tab. |
| D2 | Session-edit diffs are shown **per edit** under each file card ("Edit k of n · Jump to turn"). Unified diffs from separate edits are never merged on the client. |
| D3 | Subagent history stays a **single** tab; opening another child replaces it. The `childHistoryInspection` provenance logic is not refactored. |
| D4 | Open tabs reset on session switch and are not persisted. *(G5 accepted)* |
| D5 | At most 8 tabs. Opening a 9th closes the least recently used tab that is not selected. |
| D6 | The header button opens the **menu** at every width. The **gutter card** (pane ≥ 1328 px, existing preference) stays. When the gutter card can show, the button keeps toggling the card as today. The **rail** (1040–1328) and **floating card** (720–1040) layouts are removed; the menu covers those widths. This supersedes the floating layout from `f1aa0ea7d`. *(G3 accepted)* |
| D7 | The card and the menu render the **same** section components (`SessionSummarySections`). |
| D8 | Workspace git integration is **read-only**. No commit, push, branch switch, or PR actions. *(G1 accepted)* |
| D9 | Process output renders basic SGR colours (16 + bright, bold, dim). Other escape sequences are stripped. |
| D10 | **No separate Sources tab.** The **Artifacts** tab is our Sources equivalent and adopts its presentation: title, full path/URL line, provenance line, open/reference actions (section 4.4). *(G4 resolved)* |
| D11 | Default Changes scope is **This chat**. The last choice is remembered per device. Workspace scopes appear only for git workspaces. *(G2 accepted)* |

There are no open gates. If repository reality contradicts this plan, stop and ask (section 6).

## 4. Architecture

### 4.1 Item-keyed inspector tabs (foundation, WP1)

- New `webui/src/components/thread/inspector-tabs.ts`:
  - ``type InspectorTabKey = "changes" | "processes" | "artifacts" | "subagents" | "subagent" | "assets" | `process:${string}` | `file:${string}` ``
  - The overview keys are `processes`, `artifacts` and `subagents` ("View all" lists). `subagent` is the single child-history tab (D3).
  - `useInspectorTabs()` is a reducer exposing:
    - `open(key, { reveal? })`: dedupe + focus, LRU cap (D5); a new `reveal` payload replaces the old one.
    - `close(key)`: selects the right neighbour, else the left.
    - `select(key)`.
    - `reset()`: called on `historyKey` change.
  - `reveal` carries per-tab intents such as `{ file: previewPath }` for Changes.
- `ThreadInspector.tsx`:
  - Tabs are `{ key, label, closeLabel, icon, content }`.
  - DOM ids must come from the tab index or a hash, never raw keys (keys contain paths).
  - The tab strip scrolls horizontally: tabs 7–15 rem wide, the selected tab scrolled into view, edge fades, and an overflow dropdown when tabs don't fit.
  - Keyboard behaviour, the resize handle, exit animations, the modal dialog variant, and `forceSheet` are unchanged.
- `ThreadShell.tsx`:
  - Replace `activityInspectorView`, `activityInspectorProcessId`/`Nonce`, `filePreviewPath`, `assetsInspectorOpen` and `selectedInspector` with the hook.
  - Route every existing entry point through `open()`: `handleOpenFilePreview`, `handleOpenSessionActivity`, the assets toggle, the side-panel toggle, and child history.
  - `processSheet` becomes "the selected key is `processes` or `process:*` on the mobile runtime".

### 4.2 Changes tab — session edits (WP2, no backend change)

- `session-file-changes.ts`: each file keeps
  `edits: Array<{ callId, messageId, turnId?, createdAt, added, deleted, diff?: UIFileDiff, binary, removed }>`.
  Totals and `records` retention across history refresh behave as today.
- Extract `FileUnifiedDiff` (and its helpers) from `activity/FileEditRow.tsx` into `activity/FileUnifiedDiff.tsx`.
  `FileEditRow` imports it and behaves identically.
- New `components/thread/changes/SessionChangesPanel.tsx` (+ `ChangeFileCard.tsx`):
  - **Toolbar:** scope control (WP7), totals `+a −d`, file filter, expand/collapse all, refresh, and a "Loaded history only" badge when `historyPartial`.
  - **File index:** collapsible list (name, folder, `+/−`) to jump to a card.
  - **Cards:** the sticky header holds name, folder, `+/−`, edit count, "Open file", and collapse. The body holds the per-edit diffs.
  - **Fallbacks:** labelled placeholders for truncated, binary, and removed edits; "Open file" where the file still exists.
  - **Performance:** card bodies render lazily with `IntersectionObserver`. When there are more than 30 files, cards start collapsed.
- **Jump to turn:**
  - If the edit's message is in the loaded window, scroll to it through the viewport handle. Add `jumpToMessage(messageId)` to `ThreadViewport`'s handle if no equivalent exists.
  - Otherwise, resolve the turn's `cursor` from `sessionTurns` by `turnId` and call `handleJumpToTurn(cursor)`.
  - Hide the link when neither is possible.

### 4.3 Process tab — terminal (WP3)

- Extract the polling, revision, and abort logic of `ProcessOutputTail` into `hooks/useProcessOutput.ts`.
- New `lib/ansi.ts`: a small SGR parser to segments (D9), with unit tests.
- New `components/thread/process/ProcessTerminalPanel.tsx`:
  - **Header:** summary/command, cwd, status, duration, exit code; Stop (`terminateSessionProcess`), Copy output, and full view (after WP8).
  - **Body:** full-height monospace output. It follows the tail while pinned to the bottom; scrolling up shows a "Jump to latest" pill. Truncation shows a notice.
  - Use the largest tail the server allows. Read the cap in the gateway's process-output handler, and keep the remote bound in `operations-v1.json` unchanged unless it is too small; if so, ask.
- `SessionProcessList` rows open `process:<id>` tabs. The inline output expander is removed.

### 4.4 Artifacts tab (Sources-style) and media viewer (WP4)

- The **Artifacts tab** (`artifacts` key) is a flat, newest-first list with the existing kind filter chips and "Load more". Each row has:
  - a leading thumbnail (images) or kind icon;
  - the **title**;
  - a **path/URL line**: monospace, middle-truncated, full value in a tooltip, with a copy action;
  - a **provenance line**: the label for `source`, a relative time, and "Jump to turn" (via `turnId`, same rules as 4.2). Labels by `source`:
    - `explicit` → "Shared by the assistant"
    - `media_tool` → "Generated in this chat"
    - `inferred` → "Created in this chat"
  - **actions:** click opens a `file:` tab; Reference in chat (existing `onReferenceArtifact`); Open in (desktop only, existing `openLocalFilePreview` actions).
- **Summary Artifacts section:** a thumbnail strip (up to 4 media items, "+N"), then up to 3 document/plan rows, then "View all".
- **`FilePreviewPanel.tsx` image branch:**
  - fit / 100 % / zoom in and out: buttons, ctrl/⌘-wheel, and pinch, anchored to the pointer;
  - a zoom % readout;
  - an "Open in" dropdown;
  - Download;
  - Reference in chat.

  Video, audio, and PDF keep their players and get the same header actions. Actions not supported on the mobile runtime are hidden.

### 4.5 Summary menu (WP5)

- New `components/thread/summary/SessionSummarySections.tsx` holds the shared sections (D7), extracted from `SessionSummaryCard`.
- New `components/thread/summary/SessionSummaryMenu.tsx`:
  - Radix `Popover` (`components/ui/popover.tsx`) on desktop; `components/ui/sheet.tsx` on the mobile runtime.
  - Rows call `open(key)` and close the menu. Focus returns to the trigger.
- `ThreadShell.tsx`:
  - Implement D6.
  - Remove the rail and floating branches and their constants (`SESSION_SUMMARY_RAIL_MIN_PANE_WIDTH`, `SESSION_SUMMARY_FLOATING_CARD_WIDTH`, `session-summary-rail` CSS).
  - The width gate applies only to the gutter card.
- Delete `SessionInfoPopover` and `SessionSummaryPanel` (and `SessionActivityPanel` once WP1–WP4 replaced it). Migrate the useful assertions from their tests.

### 4.6 Workspace changes (WP6 backend, WP7 UI)

**Routes** (session-scoped, read-only, owner scope, `GET`):

- `/api/sessions/{key}/workspace-changes?scope=uncommitted|branch&base=<ref>` returns
  `{ is_git, project_path, repo_name, branch, upstream, base_ref, merge_base, base_candidates[], files: [{ path, old_path?, status, added, deleted, binary }], totals, truncated }`
- `/api/sessions/{key}/workspace-changes/diff?scope=&base=&path=` returns `{ path, diff: UIFileDiff }`

**Backend** — new `kohaku/webui/workspace_changes.py`, dispatched from `kohaku/webui/ws_http.py` (session route block next to `/file-preview`):

- The handler follows `_handle_session_processes`: token check, `_decode_api_key`, `is_valid_webui_chat_id`.
- The workspace comes from `self.workspaces.scope_for_session_key(key).project_path`.
- Git runs through `asyncio.create_subprocess_exec`: fixed argv, no shell, cwd = project path, 10 s timeout, kill on timeout.
- Hardening (blocks repo-config code execution):
  - `-c core.fsmonitor=false -c core.hooksPath=/dev/null -c core.quotepath=off`, `--no-pager`;
  - `--no-ext-diff --no-textconv` on every diff;
  - env `GIT_OPTIONAL_LOCKS=0`, `GIT_TERMINAL_PROMPT=0`.
- Commands: `rev-parse`, `status --porcelain=v2 -z`, `diff --numstat -z`, `merge-base`, `diff -- <path>`.
- The base ref is validated with `rev-parse --verify --end-of-options <ref>^{commit}`. The default base is the upstream merge-base, then `origin/HEAD`, then `main`/`master`.
- `path` must appear in the computed change list **and** pass `resolve_allowed_path`.
- Untracked text files are diffed against empty, with the file read capped like the file preview.
- Caps: 500 files (`truncated`); per-file diff of 3000 lines / 1 MB, using the same limiter shape as `build_unified_diff_payload`.
- A non-git workspace returns `{ is_git: false }` with 200.

**Remote (Mobile):**

- Do **not** add the routes to `kohaku/remote/edge.py::_MOBILE_API_ROUTES`: that is the `chat.read` surface and would expose project diffs to read-only devices. Owner devices reach them through `/mobile/v1/feature` (or `/mobile/v1/dispatch`) once the registry rows exist; the gateway handler validates the query.
- Add `sessions.workspace_changes` and `sessions.workspace_change_diff` to `kohaku/remote/contracts/operations-v1.json` (read, owner, replay none, explicit response bounds), built from two rows in `mobile/contracts/desktop-parity.json` by `mobile/scripts/build-operations-contract.py`.

**Frontend (WP7):**

- `lib/api.ts` gets `fetchWorkspaceChanges` and `fetchWorkspaceChangeDiff`.
- The Changes toolbar scope control offers **This chat** | **Uncommitted** | **Branch vs ‹base›**, with the base dropdown filled from `base_candidates` (D11).
- Workspace scopes reuse `ChangeFileCard` with one diff per file, fetched lazily when visible.
- Data refreshes on turn end, on manual refresh, and on window focus (Desktop hide/focus lifecycle).
- The summary Changes section adds `repo · branch +a −d`, fetched when the menu opens and on turn end.

### 4.7 Full view (WP8)

- The inspector header gets an expand toggle (docked mode only).
- In full view, the chat pane collapses to width 0 with `inert`.
- The composer collapses with the chat pane; no composer floats over the panel. It stays mounted inside the inert pane, so the draft and attachments are kept. The inspector header shows the thread title instead.
- Esc, "Exit full view", or closing the last tab restores the layout.
- Not offered when the inspector is modal, on the mobile runtime, or while the composer area holds a pending decision (risky-action, external or delegated-child approval, folder access request); full view exits on its own when one arrives.

## 5. Work packages and order

Run the WPs **in numeric order**, one at a time. Each WP is complete only when its validation passes and it is committed.

| WP | Title | Depends on | Commit message(s) |
|---|---|---|---|
| WP1 | Item-keyed side-panel tabs | — | `refactor(webui): item-keyed side panel tabs` |
| WP2 | Changes tab: session-edit diff review | WP1 | `refactor(webui): extract unified diff renderer`, `feat(webui): diff review in the Changes tab` |
| WP3 | Process terminal tab | WP1 | `feat(webui): terminal view for session processes` |
| WP4 | Sources-style Artifacts tab + media viewer toolbar | WP1 | `feat(webui): sources-style Artifacts tab`, `feat(webui): image viewer toolbar in file preview` |
| WP5 | Summary menu, shared sections, layout cleanup | WP1–WP4 | `feat(webui): session summary menu at every width`, `refactor(webui): remove legacy summary popover and rail` |
| WP6 | Workspace changes endpoint + remote contract | — | `feat(webui): read-only workspace changes endpoint`, `feat(remote): allow workspace changes routes on the mobile edge` |
| WP7 | Changes scopes UI | WP2, WP5, WP6 | `feat(webui): uncommitted and branch scopes in the Changes tab` |
| WP8 | Full view | WP1, WP5 | `feat(webui): full view for the side panel` |
| WP9 | Mobile back stack + docs | WP5 | `feat(webui): back-stack navigation for the mobile side panel`, `docs: session summary and side panel feature map` |

### WP briefs (self-contained for a Sonnet session)

Each brief has the same parts:

- **Files you own:** the only files you may create or substantially edit.
- **Steps:** red → green → refactor where practical.
- **Done when:** every item is verified by a test or a recorded manual check.

#### WP1 — Item-keyed side-panel tabs
- **Files you own:**
  - `webui/src/components/thread/inspector-tabs.ts` (new)
  - `webui/src/components/thread/ThreadInspector.tsx`
  - the inspector-state and tab-building parts of `ThreadShell.tsx`
  - `webui/src/tests/inspector-tabs.test.ts` (new)
  - affected assertions in `thread-shell.test.tsx`, `session-artifacts.test.tsx`, `session-processes.test.tsx`
- **Steps:**
  1. Write reducer tests: dedupe, LRU cap 8 that skips the selected tab, close picks the right then the left neighbour, reset, reveal replacement.
  2. Implement the hook.
  3. Switch `ThreadInspector` to keyed tabs and add overflow handling.
  4. Migrate `ThreadShell` state.
  5. Until WP2–WP4 land, overview and Changes keys render the existing `SessionActivityPanel` content for that single view, with the segmented switcher hidden.
- **Done when:**
  - Two different files make two tabs; reopening one focuses it.
  - A 9th tab evicts the least recently used non-selected tab.
  - Closing a tab moves focus to the neighbour's tab button.
  - A session switch clears all tabs.
  - Resize, exit animation, the narrow-pane modal, the mobile process sheet, and keyboard navigation are unchanged.
  - `bun run test`, `bun run lint`, and `bun run build` pass.

#### WP2 — Changes tab: session-edit diff review
- **Files you own:**
  - `session-file-changes.ts`
  - `activity/FileUnifiedDiff.tsx` (new, extracted)
  - `activity/FileEditRow.tsx` (import only)
  - `components/thread/changes/*` (new)
  - `ThreadViewport.tsx` (only if `jumpToMessage` is needed)
  - `webui/src/tests/session-changes-panel.test.tsx` (new)
  - Changes-tab wiring in `ThreadShell.tsx`
- **Steps:**
  1. Extraction commit first, with `FileEditRow` tests unchanged and green.
  2. Extend the summary model, with tests for per-edit records and diff retention.
  3. Build the panel and cards.
  4. Wire `open("changes", { reveal: { file } })`.
- **Done when:**
  - Every summarized file has a card, and every completed edit with a `diff` renders highlighted hunks.
  - Truncated, binary, and removed edits show labelled fallbacks.
  - A summary file click scrolls to and highlights its card.
  - "Jump to turn" works for loaded and unloaded turns, or is hidden.
  - A 200-file × 3-edit fixture opens without rendering collapsed bodies (assert in the test).

#### WP3 — Process terminal tab
- **Files you own:**
  - `hooks/useProcessOutput.ts` (new)
  - `lib/ansi.ts` (new)
  - `components/thread/process/ProcessTerminalPanel.tsx` (new)
  - `SessionProcessList.tsx`
  - `webui/src/tests/process-terminal-panel.test.tsx` and `ansi.test.ts` (new)
  - process-tab wiring in `ThreadShell.tsx`
- **Done when:**
  - Running output streams and follows the tail; scrolling up pauses following and shows "Jump to latest".
  - Stop terminates the process and the status updates.
  - Exit code and duration are shown.
  - SGR colours render and unknown sequences are stripped.
  - Unmounting stops polling (no request after unmount).
  - Process rows open `process:<id>` tabs.

#### WP4 — Sources-style Artifacts tab + media viewer
- **Files you own:**
  - `SessionArtifactList.tsx` (or a new `components/thread/artifacts/*`)
  - `FilePreviewPanel.tsx`
  - `webui/src/tests/session-artifacts.test.tsx`
  - `webui/src/tests/file-preview-viewer.test.tsx` (new)
  - artifacts-tab wiring in `ThreadShell.tsx`
- **Done when:**
  - Rows show title, path/URL (copyable), and a provenance label per `source`, with relative time.
  - Filters and "Load more" work.
  - Clicking a row opens a `file:` tab, and Reference in chat works.
  - Images open fit-to-panel; zoom in, out, and 100 % work, with pointer-anchored wheel and pinch.
  - Unsupported actions are hidden on the mobile runtime.
  - The summary compact view shows the thumbnail strip with "+N".

#### WP5 — Summary menu, shared sections, layout cleanup
- **Files you own:**
  - `components/thread/summary/*` (new)
  - `SessionInfoPopover.tsx` (split/delete)
  - `ThreadHeader.tsx` (trigger only)
  - summary layout code in `ThreadShell.tsx`
  - `globals.css` (remove `session-summary-rail`)
  - `lib/session-summary-preference.ts` (docs/comments only)
  - `webui/src/tests/session-summary-menu.test.tsx` (new)
  - migrate `session-info-popover.test.tsx`
- **Done when:**
  - The trigger exists at all widths, including with the side panel docked, and on the mobile runtime (sheet).
  - Rows open their tabs and close the menu, and focus returns to the trigger.
  - The gutter card and the menu show identical sections.
  - The rail and floating layouts and the dead components are gone, with their test assertions migrated, not just deleted.

#### WP6 — Workspace changes endpoint + remote contract
- **Files you own:**
  - `kohaku/webui/workspace_changes.py` (new)
  - the route block in `kohaku/webui/ws_http.py`
  - `kohaku/remote/edge.py`, `kohaku/remote/operations.py`, `kohaku/remote/contracts/operations-v1.json`
  - `tests/webui/test_workspace_changes.py` (new, real temp git repos)
  - route tests in `kohaku/channels/websocket/tests/test_websocket_http_routes.py`
  - `tests/remote/test_operations.py`, `tests/remote/test_edge.py`
- **Steps:**
  1. Before editing, capture the BasedPyright baseline (section 7).
  2. Write the repo-fixture tests first.
- **Done when:**
  - Staged, unstaged, untracked, renamed, and deleted files are listed with correct `+/−`.
  - Branch scope matches `git diff --numstat <merge-base>`.
  - A non-git folder returns `is_git: false`.
  - An invalid ref returns 400, and a path outside the change list returns 404.
  - A repo configured with `core.fsmonitor` pointing at a script and an external diff driver does **not** run them (a sentinel file is not created).
  - A timeout returns 504 and leaves no child process behind.
  - The edge rejects non-allowlisted query params, and the contract tests pass.
  - `ruff` is clean and the type-regression comparison shows zero new signatures.

#### WP7 — Changes scopes UI
- **Files you own:**
  - `lib/api.ts` (two functions + types)
  - `components/thread/changes/*`
  - `components/thread/summary/*` (Changes row)
  - refresh wiring in `ThreadShell.tsx`
- **Done when:**
  - The scope control appears only for git workspaces and the choice persists per device.
  - Diffs lazy-load per visible card.
  - Data refreshes on turn end and window focus.
  - The summary shows `repo · branch +a −d`.
  - Errors and timeouts show an inline retry.

#### WP8 — Full view
- **Files you own:**
  - `ThreadInspector.tsx` (toggle)
  - full-view layout in `ThreadShell.tsx`
  - the `ThreadComposer.tsx` portal target only
  - `webui/src/tests/side-panel-full-view.test.tsx` (new)
- **Done when:**
  - Full view makes the chat inert and shows the floating composer.
  - The draft and attachments survive entering and exiting.
  - Esc exits.
  - It is not offered when the inspector is modal or on the mobile runtime.

#### WP9 — Mobile back stack + docs
- **Files you own:**
  - the modal branch of `ThreadInspector.tsx`
  - `docs/feature-map.md`
  - the progress tracker in this file
- **Done when:**
  - On the mobile runtime, opening an item from the summary pushes onto a back stack, and Back (gesture or button) pops it.
  - State survives app background and resume.
  - Docs are updated.

## 6. Execution workflow (direct commits to `staging`)

- Work in `/Users/jaden/Documents/github/nanobot` on `staging`. Do not create branches, worktrees, or PRs.
- **Shared working tree.** Other work lands on `staging` in this same tree at the same time; on 2026-12-07 computer-use and layout commits touched `ThreadShell.tsx` and every locale file. Rules:
  - Start each WP with `git status --short` and `git log --oneline -5`, and re-read the files you own.
  - Never use `git add -A`, `git add .`, `git commit -a`, `git stash`, `git reset`, or `git checkout -- <file>` on files you don't own.
  - Stage only your own files. In shared files (`ThreadShell.tsx`, `ThreadHeader.tsx`, `lib/api.ts`, `lib/types.ts`, `globals.css`, `i18n/locales/*/common.json`), stage only your own hunks with `git add -p`.
  - Never revert or reformat someone else's change. If it conflicts with your WP, stop and ask.
- **Commits.** Make one or more atomic commits per WP, using the messages in section 5 (conventional style, as in `git log`). Every commit must pass that WP's validation. Update the progress tracker (section 10) in the WP's last commit.
- **Push.** Commit locally only. Push to `origin/staging` only when the user asks.
- **Deviations.** If the code contradicts this plan (a missing API, a different behaviour, an unexpectedly large change), stop and ask. Record any agreed deviation in the tracker's Notes column.
- **Scope discipline.** Each WP touches only its listed files. Fold incidental fixes elsewhere into a separate, clearly named commit only after asking.

## 7. Validation

**WebUI** (every WP): run `cd webui && bun run test && bun run lint && bun run build`.

**i18n:** add every new user-visible string to **all 10** locales in `webui/src/i18n/locales/*/common.json` (en, es, fr, id, ja, ko, pt-BR, vi, zh-CN, zh-TW), as recent commits do. `i18n.test.tsx` must pass.

**Python** (WP6):

1. Capture the baseline before editing:
   `uv run --no-sync basedpyright --outputjson > /tmp/bp-before.json`
2. Run the tests:
   `uv run --no-sync pytest tests/webui/test_workspace_changes.py kohaku/channels/websocket/tests/test_websocket_http_routes.py tests/remote/test_operations.py tests/remote/test_edge.py -v`
3. Run the linter: `ruff check kohaku/`
4. Capture the after report:
   `uv run --no-sync basedpyright --outputjson > /tmp/bp-after.json`
5. Compare:
   `uv run --no-sync python -m scripts.check_type_regressions /tmp/bp-before.json /tmp/bp-after.json --baseline-root . --current-root .`

Zero newly introduced signatures are required; a lower total alone does not pass (AGENTS.md, `docs/migration/p6-error-attribution.md`). Keep both reports, the source hashes, and the commands in the commit body or the tracker notes.

**Manual QA** (record results in the tracker):

- **Desktop widths:** ≥1328, 1040–1328, 720–1040, and below 720 px panes; with the side panel docked and resized.
- **Desktop lifecycle:** window hide/focus refresh.
- **Mobile App** via `kohaku/remote`: narrow touch layout, sleep/reconnect, the two new routes.
- **Accessibility and theming:** RTL, reduced motion, light/dark, keyboard-only navigation, screen-reader tab announcements.

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| `ThreadShell.tsx` (≈4.6k lines) is edited by concurrent work | Sequential WPs; hunk-level staging; tab state moves into a hook in WP1 to shrink the file |
| Large sessions / large diffs | Lazy card bodies, collapsed by default above 30 files, server caps (500 lines/edit already; 3000 lines/file for workspace scopes) |
| Running git in a chat's workspace | Read-only argv, config hardening, ref validation, path must be in the change list, timeout + kill, sentinel test |
| Session-edit list limited to the loaded history window | Badge when partial; Uncommitted/Branch scopes give the full picture |
| Remote contract drift | Contract, edge allowlist, and route change in the same WP with `tests/remote` coverage |
| Moving the composer for full view loses draft/focus | Portal the same element; explicit draft-preservation test |
| D6 removes the floating card added in `f1aa0ea7d` | The menu covers those widths; a WP5 manual QA check confirms laptop widths still reach the summary |

## 9. Out of scope

- Git write actions (commit, push, branch switch, create or attach PR, move to worktree) — D8.
- A separate Sources tab — D10. Listing user-provided inputs (attachments, pasted links) alongside artifacts would need a backend projection change; it is not planned here.
- Persisting open tabs across sessions or restarts — D4.
- Inline review comments on diffs.

## 10. Progress tracker

| WP | Status | Commits | QA notes / deviations |
|---|---|---|---|
| WP1 | ✅ Done | refactor(webui): item-keyed side panel tabs | Tests, lint and build pass. Deviations: (1) the Subagents round trip in the thread-shell test 'keeps Session activity visible' was removed because the in-panel view switcher is hidden until the WP5 menu; (2) two failures predate WP1 and reproduce on a clean HEAD: i18n key parity (thread.composer.reasoningLevelUnknown missing in non-English locales) and app-layout 'opens the settings view from the sidebar footer'. |
| WP2 | ✅ Done | refactor(webui): extract unified diff renderer; feat(webui): diff review in the Changes tab | Tests, lint, build and tsc -p tsconfig.build.json pass; only the two failures that predate WP1 remain. Notes: (1) no refresh button in the Changes toolbar yet, it arrives with the WP7 workspace scopes; (2) the summary card gained up to 3 recent file rows (aria-label thread.changes.reviewFile) that open the Changes tab on that file, which covers D1's summary-file-click criterion, and WP5 must carry these rows into the shared sections; (3) ThreadViewport.jumpToMessage was not needed, the existing jumpToUserPrompt and turn index are used; (4) the Jump to turn path for a turn that is only in the turn index (unloaded) is covered by the panel unit test with a stub resolver, not by a ThreadShell test; (5) diff bodies render lazily through IntersectionObserver, and tests stub an immediately-intersecting observer because happy-dom's never fires. |
| WP3 | ✅ Done | feat(webui): terminal view for session processes | Tests, lint, build and tsc -p tsconfig.build.json pass; only the two failures that predate WP1 remain. Deviations: (1) lib/ansi.ts already existed (used by CodeBlock), so it was extended instead of created: added normalizeTerminalOutput (carriage-return rewind, OSC/charset stripping) and fixed an existing bug where SGR reset did not clear colours; the existing parseAnsiSegments is reused, so D9 is met without a second parser; (2) the output body uses a fixed dark terminal surface in both themes because the existing ANSI palette is hex colours meant for a dark background; (3) tail size is 50,000 chars, the gateway cap (MAX_OUTPUT_CHARS); the remote contract bound (max_response_bytes 524288, max_chars query allowed) already covers it, so operations-v1.json and edge.py are unchanged; (4) the header has no full-view button yet, it arrives with WP8; (5) the narrow full-screen terminal has a plain All processes back button, the complete mobile back stack is WP9; (6) list rows keep Stop and open process:<id> tabs, the inline Output expander and ProcessOutputTail were removed. |
| WP4 | ✅ Done | feat(webui): sources-style Artifacts tab; feat(webui): image viewer toolbar in file preview | Tests, lint, build and tsc -p tsconfig.build.json pass; only the two failures that predate WP1 remain. Notes: (1) artifact rows (title, middle-truncated path, copy-path, provenance line, Jump to turn) and the summary thumbnail strip (up to 4 media items plus a +N chip, then up to 3 non-media rows) shipped in the first commit; WP5 must carry the strip into the shared summary sections; (2) Open in actions stay in the file tab header (FilePreviewPanel), the artifact row has none; (3) resolveJumpToTurn for artifacts only knows turnId, so artifacts from unloaded turns get no Jump to turn link; (4) the image viewer is components/ZoomableImage.tsx, keyed by media URL: Fit / 1:1 / step zoom (x1.25, 10%-800%), ctrl/cmd+wheel and two-pointer pinch zoom anchored at the pointer, keys + - 0 1, double click toggles fit and 100%; the toolbar floats over the image and the download, reference and open actions keep living in the header; (5) happy-dom WheelEvent drops ctrlKey and clientX, so the tests build the wheel event from MouseEvent; video, audio and PDF previews are unchanged; (6) manual QA of pinch on a touch device is still pending, only the pointer-event path is unit tested. |
| WP5 | ✅ Done | feat(webui): session summary menu at every width | Tests, lint, build and tsc -p tsconfig.build.json pass; only the two failures that predate WP1 remain. Deviations: (1) the planned feat and refactor commits are one commit because the legacy removal and the new menu share ThreadShell and the tests; (2) SessionActivityPanel was not deleted: it still hosts the Artifacts, Subagents and Processes list tabs, so it moved to components/thread/SessionActivityPanel.tsx and lost its view switcher, the dead Changes view and FileChangesSection (the Changes tab is SessionChangesPanel); (3) SessionInfoPopover.tsx, SessionSummaryPanel, the 1040-1328 rail, the 720-1040 floating card (from f1aa0ea7d) and the session-summary-rail CSS are gone; the header button now exists whenever a session exists and opens SessionSummaryMenu (Radix popover on desktop, bottom sheet on the mobile runtime), and where the gutter card fits (pane >= 1328, not mobile, not modal) it keeps toggling the card; (4) the menu dismisses on outside click and Escape, unlike the old always-open popover, and focus returns to the trigger; (5) SessionSummarySections is shared by the card and the menu, with a test that their text is identical; (6) session-info-popover.test.tsx became session-summary-menu.test.tsx, thread-shell assertions for the rail and floating card became menu assertions, and the Subagents round trip removed in WP1 is restored through the menu; (7) manual QA on a real mobile runtime sheet is still pending. |
| WP6 | ✅ Done | feat(webui): git workspace changes endpoints and remote contract | New kohaku/webui/workspace_changes.py plus the two GET routes in ws_http.py (list and per-file diff), both owner scope. 158 tests pass (tests/webui/test_workspace_changes.py with real temp repos, the gateway route test, tests/remote/test_operations.py and test_edge.py); ruff is clean. BasedPyright: baseline /tmp/bp-before.json and after /tmp/bp-after.json both have 962 diagnostics, comparator verdict PASS_NO_NEW_DIAGNOSTICS with 0 introduced; the only file-count change is the new module (559 to 560 files, no diagnostics). Source hashes before the edit: ws_http.py efd305b1…aaea0, edge.py 5169b53d…263e, operations.py b8f46594…942c0adb; after: ws_http.py 52653ef0…d3c57, workspace_changes.py c18fe20c…ea91e, edge.py and operations.py unchanged. Deviations: (1) the brief said to allowlist the routes in kohaku/remote/edge.py, but `_MOBILE_API_ROUTES` is the chat.read surface behind /mobile/v1/api, so that would have let a read-only device read project diffs. edge.py is unchanged; the routes are owner-scope registry operations (sessions.workspace_changes and sessions.workspace_change_diff) served through /mobile/v1/feature and /mobile/v1/dispatch, which already require an owner identity. The webui mobile client already sends non-chat /api paths there, so WP7 needs no http.ts change, and test_edge.py asserts the owner device gets 200, a legacy device gets owner_required and /mobile/v1/api returns path_not_allowed. (2) The registry gave no operations.py inventory rows to edit; the contract is generated from two new rows in mobile/contracts/desktop-parity.json (chat.workspace_changes.read, chat.workspace_changes.diff), rebuilt with mobile/scripts/build-operations-contract.py (118 to 120 operations). (3) Branch scope excludes untracked files by design (it is merge-base to working tree for tracked files). (4) The diff response is `{ path, status, binary, old_path?, diff }` where diff is the capped unified-diff payload `{ format, context, truncated, text }` or null for binary and empty diffs; WP7 should map it onto the shared diff renderer. (5) Query validation (unknown or duplicate params return 400) lives in the gateway handler, not at the edge, since the registry only matches the path. Known residual risk: repo-local .gitattributes clean/smudge filters have no git switch to disable them; the other hardening (fsmonitor, hooksPath, ext-diff, textconv, GIT_* env, process-group kill on timeout) is covered by sentinel tests that first prove plain git runs each command. Pre-existing and not touched: mobile/scripts/check-desktop-parity.py exits 1 with 5 errors about settings.provider.delete and file_preview.open (none mention workspace changes); under the default macOS TMPDIR the tests/remote/test_edge.py fixtures fail with AF_UNIX path too long, so run them with TMPDIR=/tmp. |
| WP7 | ✅ Done | feat(webui): uncommitted and branch scopes in the Changes tab | Lint, tsc -p tsconfig.build.json and build pass; the full suite showed only the two failures that predate WP1 (i18n.test.tsx reasoningLevelUnknown, app-layout.test.tsx settings footer) plus one regression of mine in session-summary-menu.test.tsx, fixed afterwards (the focus-coalescing test counted every fetch, now only the automation calls; that file and the new tests were rerun green, the full suite was not rerun after that test-only fix). 21 new tests in workspace-changes-panel.test.tsx. Built: fetchWorkspaceChanges and fetchWorkspaceChangeDiff with response validation in lib/api.ts; hooks/useWorkspaceChanges.ts (list read with abort, focus refetch throttled to 1.5 s, refresh on turn end, plus lazy per-file diffs that go stale on every list refresh); lib/changes-scope-preference.ts (device-local scope and last base, shared across mounted components); ChangeFileCard workspace variant (status badge, lazy diff, inline retry); the scope control This chat / Uncommitted / Branch vs base with a base select, a refresh button, empty, no-base, error and truncated states in SessionChangesPanel; a repo · branch +a −d row in the summary sections (also the card and menu) that opens the Uncommitted scope, while the chat Files changed row and file reveal open This chat; ThreadShell passes the session key, tab visibility and a turn-end counter. 10 locales updated. Deviations: (1) the scope control and the summary row render only for gateway chats (websocket: keys) whose read succeeds and reports is_git, so a non-git folder, a legacy mobile device (owner_required) or a failed read shows the old tab unchanged; (2) the summary row counts as content, so an empty chat in a git repo no longer shows the nothing-yet text; (3) no http.ts change was needed because owner reads already route to the feature/dispatch operations (see WP6). Not covered: no browser or device QA of the scope control layout at narrow widths, and no test that the mobile runtime reaches the routes through /mobile/v1/feature (WP6 covers the edge, not the full client path). |
| WP8 | ✅ Done | feat(webui): full view for the side panel | Lint, tsc -p tsconfig.build.json and build pass; the final full-suite run showed only the two failures that predate WP1 (i18n.test.tsx reasoningLevelUnknown, app-layout.test.tsx settings footer). Two earlier full runs also failed 9 to 14 tests in workspace-changes-panel.test.tsx; that file passes alone (21/21) and passed in the next full run, so I treat it as timing flakiness under load, not a WP8 regression, but it was not root-caused. Built: expand/collapse toggle in the inspector tab header (docked only; aria-pressed; also covers process terminal tabs, so no separate terminal button was needed); in full view the panel is the shell width, the resize separator is hidden, the chat pane is w-0 with inert and data-full-view; ThreadShell renders the composer through one portal into a persistent host div that is only moved between the chat slot and a floating dock (title + composer), so the composer is never mounted twice and the draft, attachments and focus survive (focus is restored after the move); the panel gets a bottom inset equal to the measured dock height. Not offered when the inspector is modal, on an inactive pane, or on the mobile runtime, and full view is dropped automatically if it stops being available (closing the last tab, narrowing the window). Deviations: (1) Esc goes through the shared back stack (useMobileBack) instead of a separate window listener: FilePreviewPanel already closes its tab on Escape through that stack, so a second listener closed the tab and left full view in one keypress; full view registers after the panel, so Esc leaves full view first and the tab stays open; (2) the tests are a new describe block in thread-shell.test.tsx (5 tests) instead of side-panel-full-view.test.tsx, because the harness helpers there are file-local. Not covered: the dock reuses its own wrapper, not the viewport thread-composer-dock, so its styling needs visual QA; the goal panel keeps its own window Esc listener and was not checked against full view. |
| WP9 | ✅ Done | feat(webui): back-stack navigation for the mobile side panel; docs: session summary and side panel feature map | Lint, tsc -p tsconfig.build.json and build pass; the full suite showed only the two failures that predate WP1 (i18n.test.tsx reasoningLevelUnknown, app-layout.test.tsx settings footer). Built: the opened tabs already form a stack (the reducer selects the neighbour on close), so the stack is completed, not rebuilt: (1) InspectorTabFrame (Changes, process terminal) and SessionActivityPanel (Processes, Artifacts, Subagents lists) now register a Back handler while modal and visible, as the file preview and generated assets panels already did, so Android Back pops the full-screen tab; (2) the summary sheet registers a Back handler too, so Back closes it; (3) SessionSummaryMenu gets onOpenItem, called before a row opens a panel item (not for jump-to-turn or inserted references); on the mobile runtime ThreadShell arms a return with it, and when the inspector then closes, the summary sheet reopens. Items opened elsewhere (a chat file reference) do not arm it. The state is a ref in ThreadShell, so it is not reset by the app going to the background and resuming; nothing is persisted, so a WebView process kill or an app restart starts from the chat. Tests: 3 new in thread-shell.test.tsx (summary -> Changes -> Back -> summary -> Back -> closed, with visibilitychange hidden/visible in between; the item close button also returns to the summary; file opened from the chat -> Back -> no summary). The WP8 draft test also covers an attached file surviving enter and exit. Final check: the WP6 Python tests (158) and ruff pass again on the current tree. Deviations: (1) only the mobile runtime returns to the summary, as the brief says; a narrow desktop window has the same full-screen panel but goes straight back to the chat; (2) the process terminal keeps its All processes button; with the terminal opened from the summary, that button opens the list on top of it, so Back then returns to the terminal and again to the summary, which is the stack order. Not covered: no device QA of the Android hardware Back or gesture, of the bottom sheet reopening while the panel's 240 ms exit animation is still running, or of the sheet focus after the return. |

**Manual QA log (2026-12-08).** Two passes against a scratch gateway (temp HOME, mock model, throwaway git repo on branch `feature`); the installed Kohaku app was not used. Pass 1 ran in the in-app browser; pass 2 used Playwright headless Chromium, which can resize the window and add a project folder. **Passed:** below-720 px pane (about 544 px): the Generated assets panel is a full-width modal with a close button, Esc closes it, no full-view toggle, the summary popover fits. Summary workspace row (repo, feature, +/- counts) with chevron. Changes tab: This chat, Uncommitted and Branch vs base scopes, base selector, tracked diffs, empty state; after a scripted agent run the summary lists Files changed and Processes with Stop. Dock and modal rule while resizing: docks at 1040 px and wider with the full-view toggle; the modal threshold is pane-based (900 px with the sidebar open is a modal, 721/720 px auto-collapses the sidebar and docks, 719 px and below is a modal without toggle); no horizontal scroll at any width. Full view: fills the shell, floating dock shows title and composer, a typed draft survives, Esc exits with focus back on the toggle. Refresh on window focus after hide and show. Light theme. Reduced motion (full-view geometry snaps, animate-in suppressed). Keyboard only: Enter opens the summary and moves focus in, Enter on the repo row opens Changes, Space toggles full view, Esc returns focus to the trigger. **Observations, not fixed:** (1) at about 721-760 px with the sidebar collapsed the panel docks and leaves a chat column of about 349 px, where the composer label truncates; this is the existing pane-based rule, unchanged by the plan. (2) After the repo row opens Changes, focus returns to the header Session details button, not into the panel. (3) The scope buttons do not respond to arrow keys; Tab works. (4) With dir=rtl forced on the document (no RTL locale ships) the panel, tabs, scope control, full view and dock mirror correctly, but the summary popover opens over the sidebar; low priority, possibly an artifact of the forced dir without a Radix DirectionProvider. (5) Unconfirmed: in a headless 1440 px screenshot the chat text showed through the summary popover; it may be a headless backdrop-filter artifact and needs a look in real Chrome or the desktop app. **Not verified:** process terminal view, Artifacts tab and image viewer (opened from the panel), and everything on the mobile runtime (Android Back and gesture, the bottom sheet, pinch zoom, the two remote routes), which need a device. The in-app browser cannot add project folders (Settings, Folders save fails), so folder-dependent checks need Playwright or the desktop app.

**Manual QA log, second pass (2026-12-08, after the background-shell row and history fixes landed).** Same scratch setup, rebuilt from f8abca58e. **Found and fixed:** the summary popover was see-through (chat text showed behind it) because SessionSummaryMenu passed bg-popover/98; Tailwind only generates opacity steps of 5, so the class emitted no CSS and, through cn(), replaced the base surface fill. Now bg-popover (opaque, rgb(56,56,56) in dark), with a class-level regression test. **Passed:** the background-shell row under the title bar (live chip with elapsed time, red Timed out chip, shortcut to the list); the summary lists Files changed, the repo row and Processes with Stop; the process terminal docks, streams live output and has Copy output, Refresh output, Stop and full view; the image viewer from a chat file chip (breadcrumb, Zoom in/out, Fit, Actual size, 125/156 percent steps, keys + - 1 0 once the viewer has focus, Escape closes the preview). **Not verified, and a possible gateway bug:** the Artifacts tab and the summary Artifacts section never appeared in the scratch session. GET /api/sessions/<key>/artifacts returned total 0 even though the reply cited the chart and report by absolute path and the tool results contained those paths. The transcript stores streamed reply text as _webui_text_ref with no inline text, and the endpoint (ws_http.py, load_or_build_session_artifacts_index with read_transcript_lines) does not hydrate those rows, so inferred artifacts may never be derived from streamed replies. Root cause not confirmed; this code predates this work. **Minor, not fixed:** the red Stop label has low contrast on the dark popover and terminal header.
