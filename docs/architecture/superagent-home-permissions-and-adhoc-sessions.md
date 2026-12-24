# SuperAgent Home: Standard Permissions, MCP Access & Ad-hoc Session Dispatch

Status: **implemented** · Updated 2026-12-24

Related: [Implementation plan](../roadmap/home-and-standalone-sessions-plan.md) · [SuperAgent architecture](superagent.md) · [Permission model review](permission-model-review.md) · [Orca Bots and T3 Code comparison](../superagent-orca-t3code.md) · [Security boundaries](../../.agent/security.md)

## Purpose

Capture the context, concerns, and locked product direction for making **Kohaku Home** work as a true single-window assistant (closer to Orca's bot model), along with the exact code gaps found during review. The [implementation plan](../roadmap/home-and-standalone-sessions-plan.md) records the implementation and verification limits. References to prior behavior describe the starting point for this design.

## Context, Concerns & Discussion Summary

### Goal: Single-Window SuperAgent Experience
The initial goal for SuperAgent is a **single main window** where the user can simply tell Kohaku what they need and let Kohaku handle the rest — checking available capabilities/services, running quick work directly, dispatching longer work to separate sessions while staying responsive, and asking the user inline when input or approval is genuinely needed.

### Concerns Raised
1. **Home felt overly restricted and unlike a normal session.**
   - Home only showed a static `Sandbox` mode with no permission toggle, making it noticeably more blocked than a standard chat — including when working with MCP.
   - This blocked the single-window goal because the user had to leave Home or fight permission walls to do routine assistant work.
2. **MCP checks stalled halfway.**
   - In a real case study (*"check what MCP we can use for this and handle it"*), Home got stuck halfway: config files are masked in Sandbox, `auto_review` blocks commands touching `.kohaku` / `.nanobot`, `tool_search` only shows already-connected tools (no health/discovery view), local HTTP MCPs hit SSRF blocks, and adding/enabling an MCP server cannot be self-applied.
   - From the user's perspective, MCP is a **shared service provided to the agent**, not something limited to a specific session.
3. **Unclear boundary for "what counts as doing work" and keeping Home responsive.**
   - Dispatching work into a separate session is currently tied to Projects (`Project` → `Outcome` → `Assignment`).
   - It was unclear whether creating/dispatching a session should only happen inside Projects, and how to balance doing work vs. keeping Home responsive (since an inline turn blocks Home, while hardcoded classification rules are brittle).
4. **Consistency of inline prompts in the single window.**
   - Earlier in this same session, `ask_user` (`SessionQuestions`) was found displaying as a full-width top bar instead of in the **composer dock** (where `ApprovalRequestCard`, `FolderAccessRequestCard`, and `RecoveryNotice` live). That placement was fixed separately so questions and approvals share one consistent interaction surface, with `Projects` view using a compact floating bottom overlay.

### Discussion Takeaways
- **Lean toward Orca's bot model first:** Give Home the same selectable permission modes (`WorkspacePermissionV2Control`) and shared MCP capability as a standard session, while keeping passive background checks read-only.
- **Let the model decide inline vs. dispatch, without forcing Projects:** Quick checks and Q&A run inline; longer/multi-step work dispatches to a standalone session (ad-hoc, no Project required) and Home acknowledges immediately so it stays responsive. Projects remain optional for grouping related sessions over time.
- **Preserve safety without creating dead ends:** Keep `~/.kohaku/config.json` self-trust protected behind explicit one-click owner confirmation rather than silent edits, and add read-only MCP introspection so discovery works reliably even in Sandbox.
- **Next step:** Keep these notes as context only (no backend/permission code changes yet) and draft the full design and implementation plan with a stronger model.

## Locked Product Decisions

1. **Home supports standard selectable permission modes (Orca-style).**
   - Home should not be hardcoded to Sandbox (`restricted`).
   - Like standard sessions (and Orca bots), the owner should be able to choose the permission mode (`Sandbox` / `Full access`) on Home via `WorkspacePermissionV2Control` (keeping Sandbox as a safe default if desired, rather than removing the toggle).
2. **MCP is treated as a shared service available to the agent, not locked to specific sessions.**
   - Home should have standard access to configured MCP servers and be able to inspect/diagnose MCP availability and failure states cleanly without hitting Sandbox dead ends.
   - Mutating `~/.kohaku/config.json` to add/trust a new MCP server or local SSRF endpoint must still require explicit owner confirmation (e.g., via a one-click composer-dock card), never silent self-trust.
3. **Projects are optional. A session belongs to a Project or stands alone.**
   - Home can start and manage a standalone session **without** a Project, and without a hidden Project created behind the scenes.
   - Projects remain an optional container for grouping related sessions over time.
   - Keep the model small: no separate ad-hoc subsystem.
4. **Keep Home responsive by design.**
   - Quick/conversational/diagnostic work runs inline in Home (Q&A, status checks, MCP checks, routing decisions).
   - Long-running, stateful, or multi-step work dispatches to a task session; Home acknowledges dispatch with a link/status card and ends its turn promptly instead of stalling.
   - Let the model decide between inline, continuing an existing session, or starting a new session, while always honoring explicit user overrides (*"do it here"* vs. *"open a separate chat"*).
5. **Home can manage every chat, whoever started it.**
   - This is full follow-up control (read, check status, send, steer, queue, stop), not only a link and a status.
   - It covers chats the user started as well as chats Home started.
6. **One auto-approve switch covers both starting and sending.** See [Approval Rules](#approval-rules).
7. **App chats first.** "Every chat" means chats in the Kohaku app (WebUI, Desktop, Mobile). Channel chats such as Telegram and Slack are out of scope for the first version.
8. **Home starts in Sandbox.** Full access stays selectable (decision 1).
9. **Finished sessions use the existing notification and work status.** Home does not post its own message when a session finishes. This needs the fix in [gap 6](#6-finish-notifications-skip-chats-home-starts).
10. **A standalone session is a normal session, tracked like a Project session.** It has reports and appears in Work status and on the Board under "Other chats". See [Tracking Standalone Sessions](#tracking-standalone-sessions).
11. **Home can add any MCP server, always with a card.** See [MCP From Home](#mcp-from-home).
12. **Project goals and decisions are removed completely**, in one cutover. There is no saved data to keep. See [Removing Project Goals and Decisions](#removing-project-goals-and-decisions).
13. **Home knows the broad picture and looks up the detail.** The live summary covers standalone chats too, only Home can search Project chats, and "remember this" saves immediately. See [What Home Remembers About Other Work](#what-home-remembers-about-other-work).
14. **Home works the same from the phone.** Cards and chats no longer need a Project, using the existing phone actions. See [Mobile and Remote](#mobile-and-remote).
15. **Home can send to and stop Claude Code chats, but starts only Kohaku chats at first.** Claude Code chats stay out of shared memory. See [Claude Code Chats](#claude-code-chats).

## Approval Rules

Two checks stay separate: *may Home send this message?* (the rules below) and *may that chat do this action?* (the target chat's existing permission checks, unchanged).

| Home wants to | Auto-approve off | Auto-approve on |
| --- | --- | --- |
| Read a chat or check its status | No card | No card |
| Start a new Sandbox chat in a folder already in use | Card | Goes through |
| Send to a Sandbox chat | Card | Goes through |
| Send to a Full access chat | Card | Card |
| Stop, archive, or delete a chat | Card | Card |

- **No per-chat memory.** There is no "approve once for this chat" state to store or reset.
- **Full access always asks, to start with.** A message from Home runs as a turn in the target chat with that chat's access. A separate setting to skip this card can come later if it proves annoying.
- **Show sends in both places.** Home shows "Sent to *chat*" with a link; the target chat labels the message "Sent by Home".
- **Ask when unsure.** If more than one chat could match, Home asks which one is meant.
- **Check access when the message runs, not only when it is queued.** If the chat has switched to Full access in the meantime, show a card instead of running it.

What this changes in the code today:

- `superagent.dispatch.auto_approve` covers only a new session that replaces nothing, in the default workspace ([`creation.py`](../../kohaku/projects/creation.py#L185-L186)). Follow-ups always show a card. The rule in [A Folder Already in Use](#a-folder-already-in-use) is wider.
- `start`, `steer`, `next_turn`, and `auto_approve` are separate settings, all off by default ([`schema.py`](../../kohaku/config/schema.py#L1074-L1084)). [One Switch](#one-switch) replaces them.
- No access-mode check was found in the dispatcher or the destination queue, so the Full access rule is new work. The queue's `pre_release_gate` looks like the natural place to check again before a queued message runs.
- No "sent by Home" label was found on messages delivered to another chat.

### A Folder Already in Use

Decided on 2026-12-24.

Starting a chat in a folder also lets that chat change files there. A chat Home starts is saved as if the owner had picked its folder ([`creation.py`](../../kohaku/projects/creation.py#L513)), and Sandbox allows writes in a folder the owner picked. So auto-approve must never open a folder the owner has not already chosen.

With auto-approve on, a new Sandbox chat starts without a card when its folder is one of these, or inside one:

- the default workspace
- the "Working in" folder the owner picked for an app chat that is not archived

It shows a card when:

- **The folder is only listed on a Project.** Home can create a Project and set its folders without a card, so counting those would let Home approve its own folder. Once the owner approves one chat there, the folder counts.
- **The agent moved to the folder itself** (`selection_source == "tool"`).
- **The folder is the owner's home folder or above it**, or is marked read-only.
- **Another chat may be changing the same files.** The existing overlap check already stops these starts and asks.
- **The chat needs a new worktree**, or would replace an existing session.

Compare real paths, so a link cannot point somewhere else, and check again just before the chat starts. Chats that Home started automatically can count too: they can only be in folders that already passed this rule.

### One Switch

Decided on 2026-12-24.

Today there are four settings, and they get in each other's way:

- `start`, `steer`, and `next_turn` decide whether Home may start or send at all, even with a card. All are off by default, no control for them was found in the app, and a change needs a gateway restart ([`gateway_dispatch.py`](../../kohaku/projects/gateway_dispatch.py#L70)).
- `auto_approve` is the only one with a switch in the app. With `start` off, turning it on does nothing.
- The switch says chats in "already-authorized folders" start automatically, but the code allows only the default workspace.

What changes:

1. **Keep one switch.** Off: Home can start chats and send to them, and always shows a card. On: the [Approval Rules](#approval-rules) decide what goes through.
2. **Retire `start`, `steer`, and `next_turn`.** Existing config files that contain them must still load, but the values no longer do anything. Nothing new is sent without a click, because the card remains.
3. **The new switch starts off for everyone.** The current one covers only new chats. Carrying an "on" value over would also approve sending, which the owner never agreed to.
4. **Changes apply at once**, without a restart, and are checked again just before a message is delivered.
5. **Update the wording** to cover both starting and sending. It now sits in the model routing settings; the plan should pick a better place.

### One Tool for Chats

Decided on 2026-12-24.

What exists today ([`assistant_tools.py`](../../kohaku/projects/assistant_tools.py)):

- `propose_work_action` has 24 inputs and 8 modes. Starting or sending always needs a Project, and it can only send to a chat already linked to one.
- Several inputs exist only for goals and decisions, which are being removed.
- Home has to pick between "reuse", "steer", and "queue". If the chat's state does not match, the tool refuses and asks the owner.
- **Some ordinary requests are refused.** A request that begins with "don't", or says something like "don't include the tests", is treated as unclear, even when the rest is clear.
- Home has no way to stop a chat. It can archive a Project chat, and does so without a card.

A new tool, `manage_chats`, replaces `propose_work_action`.

| Action | What Home gives |
| --- | --- |
| Start | Message, title, short summary for the card; optionally a folder, Project, or model |
| Send | Which chat, message, short summary; optionally "now" or "after the current work" |
| Stop, archive, restore, delete | Which chat |
| Cancel a card | Which card |

1. **One tool, with or without a Project.** A second tool only for standalone chats would make Home choose between two ways to do the same thing.
2. **The gateway picks the delivery.** An idle chat starts working. A busy chat gets the message after its current work, unless Home says "now". If it cannot take a message right then, the message is queued and Home says so.
3. **The gateway decides whether a card is needed**, from the [Approval Rules](#approval-rules). Home cannot ask to skip one.
4. **Home names a chat by the handle it already sees** in `list_sessions`. If the chat was reset or replaced since, nothing is sent and Home looks again.
5. **Drop the "don't" filter for messages.** The message reaches the chat as written, so its limits stay in it.
6. **Keep the existing delivery path** (saved cards, retries, overlap check, queue). Only the tool in front of it changes, plus the optional Project.
7. **Linking a chat to a Project moves to `manage_projects`** and keeps its card. Archiving moves here and gains a card, to match the Approval Rules.
8. **Old cards must still open.** The app finds cards by the tool name ([`workProposals.ts`](../../webui/src/lib/workProposals.ts), [`transcript.py`](../../kohaku/webui/transcript.py)), so it has to accept both names.

## MCP From Home

| Home wants to | Ask? |
| --- | --- |
| List servers, see status and why one failed | No |
| Test or reconnect a server already added | No |
| Add a server, from the catalog or custom | Card, every time |
| Change or remove a server | Card, every time |

- **Any server can be proposed.** Custom servers are clearly marked as not from the built-in catalog.
- **Auto-approve never covers these.** Adding a server is the trust decision: configured servers are trusted from then on and shared by every chat.
- **The card shows what is being trusted:** the name, whether it comes from the built-in catalog, and the exact command it runs or address it connects to. It also says when it replaces a server with the same name, because the current save overwrites silently.
- **Keys are typed into the card, not the chat.** They go to the gateway and never reach the model or chat history.
- **Reuse the Settings path.** The gateway can already save a catalog or custom server, sign in with OAuth, and reload without a restart ([`mcp_presets_api.py`](../../kohaku/webui/mcp_presets_api.py#L1674)). The card should call that path; Home never edits `config.json`.
- **Leave local addresses out at first.** The SSRF whitelist also applies to other web tools, so an exception reaches further than one server. Home explains the block and does not offer to change it.

### MCP Status Tool

Decided on 2026-12-24.

What exists today:

- Settings can already list, test, and reconnect servers ([`mcp_presets_api.py`](../../kohaku/webui/mcp_presets_api.py)). Home has no tool for it.
- **The reason for a failure is lost.** The live status is only connecting, connected, or failed. When a server is blocked, needs sign-in, or cannot be reached, the reason goes to the gateway log and the connection code returns only "failed" ([`mcp.py`](../../kohaku/agent/tools/mcp.py)). Testing from Settings then says "MCP handshake failed" for those cases too.
- **The Settings connection text is not safe to give the model.** It includes the first two command arguments and the full address apart from its query, and any of those can hold a key.

Home gets one tool that can list, test, and reconnect servers.

| Shown to Home | Never shown to Home |
| --- | --- |
| Name, and whether it is built-in, custom, or from a plugin | Keys, headers, environment values |
| Local program or remote service | Command arguments |
| Program name, or the host name of the address | Address path, query, user name, or password |
| State: connected, connecting, failed, or turned off | Raw error text and server output |
| Reason and next step, when it is not working | |
| Number of tools, and their names for one chosen server | |

1. **Use a fixed list of reasons:** key missing, sign-in needed, program not found, address blocked, cannot reach the server, timed out, wrong setup, unknown. Each has a plain next step, such as "Sign in from Settings".
2. **Record the reason where the connection fails**, so Home and Settings show the same one. This also fixes the vague message in Settings.
3. **Keep raw errors out.** Error text comes from the server and could contain keys or instructions aimed at the model. Home points to the gateway log for the details.
4. **Reconnect retries only the named server, with the setup the owner already approved.** Today it reloads the whole config: working servers with no changes are left alone, but new or changed entries are loaded too. From Home, that could bring in a server that never had a card.
5. **Home only at first.** Other chats keep using the MCP tools they already have.

## Tracking Standalone Sessions

A standalone session is tracked like a Project session, without the Project.

| | Project session | Standalone session |
| --- | --- | --- |
| Chat and permissions | Normal chat | Normal chat |
| Status: running, approvals, questions | Yes | Yes |
| Reports | Yes | Yes |
| Work status and Board | Under its Project | Under "Other chats" |
| Shared memory | Excluded | Included, like any normal chat ([Claude Code chats](#claude-code-chats) are excluded) |

- **"Other chats" lists only standalone chats Home started or messaged.** Every other chat stays in the sidebar, so Work status stays short. Home can still look those up.
- **Recently finished chats stay visible.** In Work status, "Other chats" shows anything running or waiting for the owner, plus chats that finished today or yesterday, newest first. Older ones leave Work status but stay on the Board until they are archived; the existing cleanup archives finished sessions after seven quiet days by default.
- **Tracking starts when Home starts or first messages the chat.** From then on the chat has the report tool.
- **Joining a Project** moves the chat out of "Other chats". It then stops feeding shared memory; anything memory already learned stays. `projects.assignment.attach` already links a chat to a Project, but it must learn to move a chat that is already tracked.

What this means for the code:

- Reports, Work status, the Board, and sending all read the same per-session record (`assignments`). Reusing it with an optional `project_id` gives standalone sessions all four without a second system. This is the change described in [gap 4](#4-what-optional-projects-needs-in-the-work-store).
- The overview the Board and Work status use groups sessions by Project, so it needs an "Other chats" group.
- The worker instructions, report tool, and memory guard assume a Project and need a standalone path.
- `SendSessionMessageTool` exists but is not registered. It sends without a card or an access check, so it should not simply be switched on.

## What Home Remembers About Other Work

Researched and decided on 2026-12-24: **option B** (decision 13).

### Today

| Source | What Home gets | What is missing |
| --- | --- | --- |
| Live summary, rebuilt every turn ([`context_provider.py`](../../kohaku/projects/context_provider.py)) | Up to 8 Projects with their sessions, state, and last result | Standalone chats |
| Opening a chat (`list_sessions`, `read_session`) | Titles, status, and visible messages | Home has to know which chat to open |
| `memory_search` | Saved memory, chat summaries, and past chats | Project chats. The rule that keeps them out of shared memory also hides them from search. |
| Shared memory (Dream) | Lasting facts and preferences | Anything recent (see below) |

- **Shared memory is slow.** A chat is summarized for memory only when it is compacted or reset with `/new`. Dream then runs once five summaries are waiting, or when the owner runs `/dream`. A short chat that simply ends is never summarized, though search can still find it.
- **"Remember this" has the same delay**, so Home can promise to remember something and not have it in the next conversation.
- **Search needs every word to match.** Asking with different words finds nothing.
- **Tracking would hide standalone chats.** Any chat with an `assignments` record is excluded from memory and search. The rule is applied in three places: the guard ([`memory_guard.py`](../../kohaku/projects/memory_guard.py)), the marker file query in `store.py`, and the exclusion rows written in `mutations.py`. All three must apply only to chats that belong to a Project, or the "Included" row in [Tracking Standalone Sessions](#tracking-standalone-sessions) will not hold.

### How other tools do it

- **Orca bots** keep lasting facts, rules, and preferences in a `MEMORY.md` file that the bot writes itself, with a nightly tidy-up. Bots are told to check live work before relying on memory for its state. To learn about other work they look up the work list, then read that chat's last answer or ask it. ([bot instructions](https://github.com/stablyai/orca/blob/e7e60ad4dbdb41db9762ae211497e3aeef4ba50a/src/main/bots/bot-preamble.ts), [bot docs](https://github.com/stablyai/orca/blob/e7e60ad4dbdb41db9762ae211497e3aeef4ba50a/docs/site/content/docs/bots/index.mdx))
- **ChatGPT and Claude** separate saved memory from searching past chats, and both can keep a project's memory apart from other chats. This comes from search summaries of mostly third-party guides, not checked against official pages.

### Options

| Option | Result | Cost |
| --- | --- | --- |
| A. Live summary and lookup only | Home knows what is going on now and opens chats for detail | "Remember this" stays slow and Project chats stay unsearchable |
| **B. A, plus Project search for Home and instant "remember this" (chosen)** | Home can also find past Project work and keep what the owner tells it | One Home-only search rule and one small save action |
| C. Put Project chats into shared memory | Every chat knows about every Project | Mixes Projects together, goes stale, and reverses the current separation |

### What Option B Means

1. **Current state always comes from the live summary, never from memory.** Add the "Other chats" group to it, with the same short format and limits as Projects. Removing goals and decisions frees some of the space.
2. **Details are looked up when needed.** Home sees a chat's title, state, and last result, and opens the chat for more. Worker conversations are not copied into Home.
3. **Home can search Project chats; other chats cannot.** Results name the Project they came from. Project chats still stay out of chat summaries and Dream.
4. **"Remember this" saves immediately** as a short dated note, and Home says what it saved. Dream tidies it later. Home does not save things on its own at first.

One limit remains: Home's own conversation feeds shared memory, so a Project detail that Home repeats in a reply can end up there. That is already true today, but searching Project chats would make it more likely.

## Mobile and Remote

Decided on 2026-12-24, from reading the code. Nothing here was run or tried in the app.

What the code does today:

- **The phone connection does not require a Project.** The contract and [`edge.py`](../../kohaku/remote/edge.py) check the action, the owner, the permission scope, and the size. No `project_id` check was found there.
- **The shared gateway handler does.** Accepting or dismissing a card needs a `project_id` ([`ws_http.py`](../../kohaku/webui/ws_http.py)), and the card is looked up by its own ID plus the Project ([`creation.py`](../../kohaku/projects/creation.py)). Desktop has the same limit.
- **Stop already works from the phone** through the existing `run.stop` action.
- **The phone app ships its own copy of the WebUI**, so an older phone app will not know about cards or chats without a Project.

What changes:

1. Make `project_id` optional when deciding or withdrawing a card, and find the card by its own ID. Keep the check that it belongs to the current Home.
2. Keep the existing actions and add "Other chats" to the existing overview. That needs no new phone permission.
3. Keep accepting `project_id` from older apps. Update the phone app together with this work, and check what an older one shows for a card without a Project.

## Claude Code Chats

Decided on 2026-12-24, from reading the code. Updated the same day after stage 1. Nothing here was tried in the app.

What the code does today:

- **An idle Claude Code chat can take a message from Home.** Delivery uses a turn source these chats accept. Tests with a fake SDK cover it since stage 1; it was not tried with the real Claude Code.
- **A running one can take a message mid-turn**, whether the owner or Home started that turn. Turns Home started are open to it since stage 1 ([`loop.py`](../../kohaku/agent/loop.py), `steerable`).
- **Claude Code chats never see the reporting instructions.** A new turn receives only the message text, not the extra context Kohaku adds for its own chats. A message sent while a turn runs does carry Kohaku's runtime context and format hints, but not these instructions. The report tool is passed to them, but nothing tells them when to use it.
- **The memory rule is enforced since stage 1.** The [harness design](coding-harness-session-design.md) keeps direct Claude Code chats out of Dream. `capture_rollout` now skips them, so `/compact` and idle compaction no longer let one in.
- **Home can start only Kohaku's own chats.** No way to choose Claude Code was found in the Project code.

What changes:

1. Home can send to and stop Claude Code chats under the same [Approval Rules](#approval-rules).
2. Home starts only Kohaku chats at first. Starting Claude Code chats can come later.
3. Give tracked Claude Code chats the short reporting instructions. If one still does not report, show its status and last reply.
4. Keep Claude Code chats out of shared memory, as the harness design says. Home can still open and read them.
5. Home-started turns take mid-turn messages (done in stage 1). When a chat cannot take a message "now", queue it and say so instead of failing.
6. Test sending to an idle and a running Claude Code chat before relying on any of this.

## Removing Project Goals and Decisions

The owner does not use them: larger work already has a plan before it starts, and a choice usually belongs to one piece of work, where the agent asks in that chat. The code is partly there already:

- Session agents are told to use `ask_user` for questions. The report tool no longer offers a question field, and answering such a question is how new decisions were made.
- The Board shows decisions only when old ones exist, and it has no control for creating a goal.
- Home can still create goals through `manage_projects` ([`home_management_tool.py`](../../kohaku/projects/home_management_tool.py)), and its instructions still list goal and decision actions.

**Decided on 2026-12-24: a full cutover.** The owner's work database holds no goals, decisions or old questions, so nothing needs to be phased out or kept.

This comes before the standalone session work, so that nothing new is built on top of them:

1. Remove them from the tools, instructions, app, gateway routes and Mobile contract together. An older phone app may still show the old buttons, and pressing one is refused.
2. Remove the old Project question records too, since answering one only created a decision. `ask_user` stays, and "Needs your answer" in Work status is fed from it instead.
3. Drop the empty tables and columns in the same database upgrade that makes Projects optional. A database that does hold such rows is backed up first; its chats, results and notes stay.

## Codebase Gaps Identified Before Implementation

### 1. Home Is Hardcoded to Sandbox
- [`webui/src/App.tsx`](../../webui/src/App.tsx#L1926-L1944): `onCreateHomeChat` forces `scopeWithAccessMode(..., "restricted")` when allocating Home.
- [`webui/src/components/thread/ThreadShell.tsx`](../../webui/src/components/thread/ThreadShell.tsx#L4243): hardcodes `draftAccessMode={homeMode ? "restricted" : draftAccessMode}`.
- [`webui/src/components/thread/ThreadComposer.tsx`](../../webui/src/components/thread/ThreadComposer.tsx#L3167-L3179): renders a static `home-sandbox-indicator` (`"Sandbox"`) instead of `WorkspacePermissionV2Control`.

### 2. Case Study: Asking Home to "Check What MCP We Can Use" Gets Blocked Halfway
1. **Config masking & auto-review hard-stop:** `~/.kohaku` and `config.json` are masked in Sandbox, and Stage 1 of [`kohaku/agent/auto_review.py`](../../kohaku/agent/auto_review.py#L202-L206) hard-stops commands touching `.kohaku` / `.nanobot`.
2. **No structured MCP introspection tool:** `tool_search` only surfaces *already-connected* MCP tools. When a server fails to connect, is disabled, or has a stale preset, there is no read-only tool returning sanitized server names, transport, connection state, tool names, and redacted error reasons.
3. **SSRF boundary on local/private HTTP MCP endpoints:** Blocked unless explicitly listed in `tools.ssrf_whitelist` (see [`.agent/security.md`](../../.agent/security.md#L21-L26)).
4. **Overlapping WebUI `restrict_to_workspace` coupling:** [`webui/src/App.tsx`](../../webui/src/App.tsx#L522) and [`webui/src/lib/workspace.ts`](../../webui/src/lib/workspace.ts#L20) still set `restrict_to_workspace: accessMode === "restricted"` (tracked as Phase 2 cleanup in [permission-model-review.md](permission-model-review.md#L72-L73)).
5. **Host-process approval stops & read-only child MCP:** Tools with `launches_host_process = True` trigger `_sandbox_crossing_reason` prompts in Sandbox ([`kohaku/agent/policy.py`](../../kohaku/agent/policy.py#L746-L760)), and delegated subagents only receive `is_read_only_mcp_tool` tools ([`kohaku/agent/delegation.py`](../../kohaku/agent/delegation.py#L1266-L1276)).

Note: The old static `MANAGED_WEBUI_TOOL_NAMES` allowlist has already been removed ([`kohaku/agent/tools/registry.py`](../../kohaku/agent/tools/registry.py#L45-L53)); configured MCP servers are trusted on configuration (`launches_host_process = False` by default).

### 3. Session Dispatch Is Currently Project-Scoped
- `HOME_ASSISTANT_TOOL_NAMES` (`lookup_project_work`, `propose_work_action`, `manage_projects` in [`kohaku/projects/assistant_tools.py`](../../kohaku/projects/assistant_tools.py#L56-L61)) require the `Project` → `Outcome` → `Assignment` hierarchy.
- Outside a Project, Home has no formal "dispatch standalone session and return immediately" action — it must either run inline (blocking Home's turn) or spawn an in-session subagent.

### 4. What Optional Projects Needs in the Work Store
From reading the code; nothing here has been built or tested.

- Eight tables in `work.db` currently require a `project_id`. Make it optional for assignments, work entries, dispatch attempts, launch reservations, work proposals, and possibly creation previews. Shared artifacts stay Project-only, and outcomes are dropped.
- SQLite treats empty values as distinct, so an empty `project_id` weakens the duplicate check on `(project_id, step_id, step_revision)` and the composite foreign keys. Standalone rows need keys based on the session instead.
- Queries that filter or join on the Project (dispatcher, reporting, lifecycle) need a standalone path.
- `assignments` is referenced by other tables, so rebuilding it is the riskiest step. Older versions refuse a newer schema, so back up `work.db` before migrating.
- Moving a standalone session into a Project needs a new action.
- The memory guard excludes any session with an assignment. It should exclude only sessions linked to a Project.

### 5. Findings That Narrow the Work
- No backend rule was found that forces Home to Sandbox; the restriction is in the WebUI (gap 1).
- Sessions launched from Home always start in Sandbox ([`creation.py`](../../kohaku/projects/creation.py#L513), [`lifecycle.py`](../../kohaku/projects/lifecycle.py#L283)), so changing Home's mode does not reach them.
- File tools in managed WebUI chats already ignore `restrict_to_workspace`, so that cleanup does not block this work.
- Settings already shows MCP status and has a connection test that redacts secrets. The agent has no equivalent tool, and failure reasons are logged rather than kept.
- Reports from finished sessions are saved and update status, but nothing was found that makes Home speak when one finishes.

### 6. Finish Notifications Skip Chats Home Starts
From reading the code; not tried in the running app.

- The app raises a finish, failure, or interruption notification only for a turn sent from that same window. `ownRun` is called only when the window sends a message, and `emitTaskNotificationForEvent` ignores every other turn ([`kohaku-client.ts`](../../webui/src/lib/kohaku-client.ts#L1053-L1060)).
- A turn dispatched by Home is sent by the gateway, so it would finish without a notification.
- The app already subscribes to running chats ([`App.tsx`](../../webui/src/App.tsx#L1723-L1732)), so the likely fix is to also notify for turns Home dispatched.
- Notifications are off by default and appear only while the app is not focused. While it is focused, work status is the signal.

## Comparison With Orca Bots

| Aspect | Orca Bots (`stablyai/orca`) | Kohaku Home (today) | Target direction |
| --- | --- | --- | --- |
| Permission mode | Same selectable modes as normal chats (*Ask*, *Accept edits*, *Approve for me*, *Full access*) | Hardcoded `Sandbox` with static badge | Selectable `Sandbox` / `Full access` via `WorkspacePermissionV2Control` (Sandbox default) |
| Background scanning | Separate read-only mode (*Look around*) | N/A | Keep passive/background checks read-only; interactive turns obey chosen mode |
| MCP access | Shared centralized MCP config injected into bots/agents | Registry already shared, but no introspection tool and Sandbox blocks config inspection | Keep MCP shared; add read-only status/discovery tool + one-click confirmation for adding/enabling servers |
| Session creation | Bot can spin up independent worker chats/worktrees directly | Project-scoped via `propose_work_action` | Support ad-hoc standalone sessions without mandatory Project; Projects optional for grouping |

## Additional Gaps Reviewed & Scope Decisions

Captured from follow-up discussion so the full design and research can reason across the whole Kohaku architecture without over-building v1:

| # | Area | Decision / Direction |
| --- | --- | --- |
| 1 | **Cross-session approvals in Home** | **Not a priority for now.** Tool approvals are usually work-specific and worth inspecting in context, so opening the specific worker session is acceptable. Work status and the Board already surface when a session needs attention. |
| 2 | **Proactive completion/failure feedback to Home** | **Use the existing notification and work status.** Home does not post its own message (decision 9). |
| 3 | **Workspace / folder scope for ad-hoc sessions** | **Reuse standard session scope.** An ad-hoc session is just a normal session, so it should use the standard workspace/folder scoping rather than inventing a separate scope mechanism. |
| 4 | **Broader capability discovery (skills, plugins, CLI apps, browser/device)** | **Expected.** Home should be treated like a standard session with visibility into enabled capabilities; reference how Orca bots handle capability exposure and discovery. |
| 5 | **Ad-hoc session lifecycle & Stop isolation** | **Stop isolation is required** (stopping Home must not stop dispatched worker sessions). **No separate ad-hoc session subsystem:** creating an ad-hoc session should reuse normal session creation, naming, and lifecycle as much as possible. |
| 6 | **Memory boundary (Home vs. working sessions)** | **Decided: option B** (decision 13). Home knows broadly what is going on and looks up the detail. See [What Home Remembers About Other Work](#what-home-remembers-about-other-work). |
| 7 | **Concurrent inference / slot limits** | **Not a concern for now.** Allow concurrent work like a normal harness; let the provider handle requests without adding harness-level hard limits. |
| 8 | **Desktop & Mobile parity** | **Keep in sync using existing mechanisms.** Any new Home permission/MCP/dispatch surfaces follow the existing Desktop/Mobile lifecycle and `kohaku/remote/` contract sync. |

### Unifying Principle
> Both **Kohaku Home** and **dispatched non-project sessions** should be **standard sessions** under the hood (standard permission modes, standard MCP/capability access, standard workspace scope, standard creation/naming/lifecycle), with only the coordinator-specific behaviors layered cleanly on top (routing, Stop isolation from workers, and broad cross-session awareness/memory).

## Still to Discuss

None left. All product choices and plan details above are decided. The work is laid out in the [implementation plan](../roadmap/home-and-standalone-sessions-plan.md).
