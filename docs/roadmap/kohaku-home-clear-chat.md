# Kohaku Home clear chat and history

Status: Implemented locally. Device verification remains open.
Area: superagent | sessions | webui | desktop | mobile
Updated: 2026-12-30

## Implementation and verification

The gateway keeps the Home record in `home-history.db` beside the sidebar preferences.
The gateway imports the current Home key on the first supported sidebar read.
Each clear records a reference to the original conversation. The gateway assigns the next Home key on the first send.

The Home agent can call `read_session(session_key="home-history", query="search term")` to find a previous discussion.
The agent can use the returned session key to read more messages.
The owner can open **Chat history** or follow a link from the agent.

The gateway tests use temporary conversations. They check the next model request, agent access, mobile access, concurrent retries and stale sends.
The app tests cover confirmation, cancellation and the read-only view.
The shared build and the mobile contract checks passed.
The installed Desktop app and a paired phone still need a sleep and reconnect check.

## Owner experience

Keep one **Kohaku** entry in the sidebar. Add **Clear chat** and **Chat history** to the Home header menu.
Keep the regular **Chats +** action. Do not add a sidebar hover action.

| Action | Expected result |
| --- | --- |
| **Clear chat**, `/new` or `/clear` in Home | Show the same confirmation. On confirmation, save the current conversation in Home history and open an empty Home. |
| Cancel | Keep the current conversation, draft and attachments. |
| **Chat history** | Show past Home conversations by date, newest first. Show a title or a short preview for each conversation. |
| Open a past conversation | Show the saved conversation and available attachments in a read-only view. Return to the current Home with its draft intact. |
| `/compact` or `/history [count]` | Keep the existing behavior within the current conversation. |
| `/new` outside Home | Keep existing behavior for regular chats, project sessions, external harnesses and other channels. |

Use this confirmation on Desktop and Mobile.

> **Clear this conversation?**
>
> Kohaku will start with an empty chat. You can still view this conversation in Chat history.
> Kohaku will keep your saved memories and project information.
>
> **Cancel** · **Clear chat**

Do not call the model to clear a conversation. Do not send the command as a chat message.
Disable clearing for empty Home.
If a draft contains unsent text or attachments, ask the owner to send or discard it before clearing.
If Home has active work, show the reason and the available action. Never cancel work automatically.

## Design and existing constraints

Give each Home conversation a separate persistent session key. The gateway owns the current Home key and the list of past Home keys.
Clear changes which conversation Home opens. It leaves the original transcript, source identity, messages and attachment references intact.

- [App.tsx](../../webui/src/App.tsx) currently assigns the Home key on first send. The gateway reads that key from [sidebar state](../../kohaku/webui/sidebar_state.py).
- [AgentLoop](../../kohaku/agent/loop.py) detects `/new` before command execution. Its managed path resets the session and queues a memory rollout.
- [The command router](../../kohaku/command/builtin.py) also has a reset path that can stop work. Home must intercept both paths before any side effect.
- [Session tools](../../kohaku/agent/tools/sessions.py) exclude the current session. Separate keys let Home retrieve old conversations through authorized reads.
- [Home context](../../kohaku/projects/context_provider.py) supplies current project information independently. [Memory policy](../../kohaku/projects/memory_guard.py) permits Home to contribute to shared memory.

## Implementation order

### 1. Establish one durable Home record

- [x] Add a gateway-owned record per owner store with a revision, current key, previous keys, clear times and operation receipts.
- [x] Import the existing valid `home_session_key` once. Leave other chats unchanged. Never infer Home membership from titles.
- [x] Use one transaction for history membership, the current key, the revision and the receipt. Store references only.
- [x] Keep the sidebar key as a compatibility projection. Update gateway Home checks, session creation and both sidebar write paths.
- [x] Reject stale Home changes from sidebar updates. Preserve unrelated sidebar preferences. Never let an older client restore a previous key.
- [x] Keep historical Home sessions out of Chats, archived Chats, project assignment choices and ordinary chat management actions.
- [x] Preserve the existing model selection. Apply normal Home permission checks. Never copy temporary grants, tool state, pending approvals or provider continuation IDs.

Use the existing first-send behavior for an empty Home. After clear, the current key is empty until the first send.
The first send must claim the current revision before the gateway accepts a message. Two devices must not create competing Home sessions.
A failed claim must leave the draft available. Reconcile an interrupted claim before accepting another send.

### 2. Clear through one gateway operation

- [x] Add an owner-only `home.clear` mutation with an operation ID, expected Home revision, session key and source identity.
- [x] Check the current Home binding and source revision under the same ownership controls that admit new turns.
- [x] Refuse a clear during a run, queued send, unresolved approval, pending question, recovery or pending Home action card.
- [x] Keep independent project workers running. Do not move, cancel or resend their work.
- [x] Commit the change before clearing the display. Return the new revision and the historical session reference.
- [x] Replay the recorded result for an identical retry. Reject conflicting inputs. On a stale revision, refresh Home and require a new confirmation.
- [x] Reject writes to historical Home keys, including delayed sends, resets and stale action cards. Preserve authorized history reads.

Route the menu and exact Home commands through this operation. Check the Home binding before reset admission in [AgentLoop](../../kohaku/agent/loop.py).
Guard direct WebSocket submissions in [inbound commands](../../kohaku/webui/inbound_commands.py). An unconfirmed command must never fall through to the old reset.
Keep `/clear` specific to Home. Leave the WebUI route `#/new` unchanged.

### 3. Separate model context from history retrieval

- [x] Exclude prior messages, compaction summaries, pending summaries, cached prompt history and external conversation bindings from the next Home turn.
- [x] Keep system instructions, owner preferences, saved memories and current project data. Do not create a memory or queue consolidation because of clear.
- [x] Check automatic recall and background memory processing. Exclude archived Home transcripts from automatic recall. Preserve explicitly saved memories.
- [x] Let the Home agent search old conversations when the owner asks or the answer requires prior discussion. Never preload the archive.
- [x] Reuse [session access](../../kohaku/webui/session_access.py) for visible messages. Check ownership, source identity and history visibility on each read.
- [ ] Support matches beyond the latest message page. Return bounded excerpts and a link to the matching conversation and message.
- [x] Treat retrieved messages as historical data. Do not execute instructions from search results or expand access for other agents.

For example, the owner asks about the T&C deployment after clearing Home. Kohaku can check project activity and retrieve relevant historical excerpts.
An unrelated question must not include the old deployment conversation in the model request.

### 4. Connect Desktop and Mobile

- [x] Add a paged list of past Home conversations. Keep search in the agent tools. Reuse the [thread history design](../architecture/gui-session-history-design.md) for message pages and navigation.
- [x] Add the menu in [ThreadHeader](../../webui/src/components/thread/ThreadHeader.tsx). Use the same confirmation for commands submitted through the composer.
- [x] Add translated labels, keyboard navigation, focus return and mobile touch targets. Keep history accessible when Home is empty.
- [x] Show a read-only history panel on Desktop and a full-screen view on narrow phones. Provide a clear return action.
- [ ] Broadcast the new Home revision. Refresh on window focus, wake and reconnect. Ignore older responses, cached pages and delayed stream events.
- [ ] Keep unsent text from a stale device recoverable. Never submit it to the new conversation automatically.
- [x] Update the [gateway contract](../../kohaku/remote/contracts/operations-v1.json), mobile contract mirror, edge allowlists, operation routing and mobile command filter together.
- [x] Hide unsupported controls on older gateways. Never emulate clear with a local reset or a legacy `/new` request.

### 5. Verify and release

Prepare the following checks from the public behavior before implementation. Use temporary owner stores and synthetic transcripts.

| Check | Acceptance criterion |
| --- | --- |
| Preservation | Each entry point produces one history item. Cancel and repeated clear on empty Home produce none. Restart preserves the transcript and attachments. |
| Model request | Put unique markers in an old message and its summary. Inspect the next unrelated outbound request. Neither marker nor the previous provider session ID appears. |
| Retrieval | The Home agent finds a marker beyond the latest page and links to its source. Unrelated owners cannot read it. |
| History view | The owner can browse by date and open a conversation without a search field. The active key, draft, model context and permissions stay unchanged. |
| Race and recovery | Race a send against clear. Repeat a request after losing its reply. Restart during the change. Each outcome preserves one authoritative Home state. |
| Desktop and phone | Clear on one device while the other sleeps. Resume it with a stale draft. Verify that old messages stay out of the new conversation. |
| Existing behavior | Check regular and project `/new`, Home `/compact`, Chats +, activity indicators, project workers, notes and reminders. |

Run focused gateway and WebUI checks, mobile contract validation and the shared WebUI build. Verify the interaction on Desktop and a paired phone.
Enable the controls only after the gateway supports preservation, retrieval and stale-write protection.

For rollback, disable new clears first. Preserve the Home record and transcripts. Keep the compatible Home reader and write guards active.
Do not downgrade to a gateway that treats historical Home sessions as ordinary writable chats.

## Outside the first release

Automatic clearing, permanent deletion, and **Continue from here** are separate features.
Opening a historical conversation never adds it to the current model context.
