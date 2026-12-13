# Kohaku projects, work tracking and session routing

Supporting research · Updated 2026-12-13 · [Research](superagent-orca-t3code.md) · [A3 constraints](architecture/a3/future-harness-extension.md)

**Start with the [consolidated architecture](architecture/superagent.md).**
Its decisions and delivery order govern the examples below. The experiments
cover isolated mechanisms. They do not establish end-to-end reliability.

A user should be able to open **Projects** before sending a message and see what
changed, what is underway, what is blocked and what needs a decision. The main
assistant should use the same records when deciding where a follow-up belongs.
This proposal describes future behavior. It leaves existing manual topics,
subagent behavior and the frozen A3 plan intact.

## What a project should tell us

**A person opening Projects should understand the work without reading another
chat.** Give each project a short account of what changed, what the sessions
are doing now, what remains and any specific decision needed. Show the underlying
session summaries together. Opening a session is for inspecting evidence or
giving instructions. Use the following two illustrative projects as the first
acceptance test. The wording and measurements are sample data.

### Client proposal

Three vendor quotes are in. Research is checking whether the prices include
support. The first draft covers scope and timeline. **Choose a budget ceiling**
so the writer can finish the cost section.

| Session | Current status and direction | Last confirmed progress | Next step |
| --- | --- | --- | --- |
| Research | Running · Checking support costs across three quotes | Three quotes collected | Finish the comparison for Drafting |
| Drafting | Waiting for you · Which budget ceiling should the proposal use? | Scope and timeline drafted | Write the cost section once the comparison and budget are ready |

Both sessions contribute to one proposal. Research can continue while drafting
waits. After the user answers, clear the question and show whether drafting has
actually resumed. If the comparison is missing, show that wait. When research ends,
retain its comparison in the overview until superseded. The proposal is still
unfinished.

### Kohaku application

CSV export works for small files. The feature session is testing large exports.
The mobile reconnect fix passed the emulator test. **A physical device is
unavailable**, so verification is pending. No decision is needed from you.

| Session | Current status and direction | Last confirmed progress | Next step |
| --- | --- | --- | --- |
| CSV export | Running · Testing a 100,000-row export | Small-file test passed | Check peak memory and exported row count |
| Mobile reconnect | Waiting for a device · No active run | Fix passed the emulator test | Repeat sleep and reconnect on a phone |

These outcomes can finish independently. If export passes, the project summary
should say what shipped or was verified and still name the outstanding phone
test. Neither an idle session nor an external wait means the user owes a reply.

### Where status comes from

| Fact | What it belongs to | What a person should see |
| --- | --- | --- |
| Current direction | A specific run in a session | The same short, user-visible direction as the working header, with live state and freshness |
| Last result and next step | A linked session's contribution to the project or outcome | The most recent confirmed change, outstanding dependency or handoff, retained after the run ends |
| Open, accepted or cancelled | A tracked outcome | Whether the commitment is still outstanding, including work with no active session |
| Overall progress | A query across the project's authorized session links, outcomes and decisions | A concise account of concrete advances, current work, blockers and questions |

A session can belong directly to a project. A conversation exploring options
should show up with its current direction even if it creates no outstanding
commitment. Apply the [tracking policy](architecture/work-tracking.md#when-does-a-conversation-become-tracked-work)
when a durable outcome is needed. Group sessions contributing to that outcome
while keeping each direction visible. An explicit project link can come from
the user's selection or the initiating assignment. Sharing a folder is insufficient.

Build the overview from the same facts used in the session rows. Include all
current linked sessions, recent results from ended assignments and unresolved
items without live runs. Group by outcome where available. Deduplicate results
and questions by identity. Put decisions and blockers first, then current work
and verified changes. Keep a short line per distinct effort with a last confirmed
time. For large projects, show how many additional efforts exist and make the
full list available in the project. A noisy session must never displace an
unresolved question. Do not average session percentages or infer completion
from the number of idle sessions.

The gateway can assemble these lines from structured fields without a model
call. A direction states intent. Only a separate result can establish what
was achieved. When [settlement and report coverage](#recovering-progress-without-opening-chat)
establish that a run ended without a report, say “Run ended · result
unconfirmed” and keep the prior result dated. Reading a project never changes
folder focus, starts a model call or acknowledges a decision.

### Reuse the working direction from the chat

The [working header](../webui/src/components/thread/AgentActivityCluster.tsx#L254)
currently computes its direction in the client. The
[selector](../webui/src/components/thread/activity/working-focus.ts#L15)
prefers an in-progress plan step, then the last sentence of the latest finished
progress note. The [agent prompt](../kohaku/templates/agent/_snippets/format_hint.md#L17)
already asks for a short note when focus changes. The
[session list preview](../kohaku/webui/session_list_index.py#L614) excludes
progress notes from its answer fallback. A preview cannot substitute for this
direction.

**Proposed read path.** For Desktop and paired owner Mobile, read the
current assignment, full source origin and [run snapshot](../kohaku/agent/run_control.py#L186).
The snapshot identifies the turn and run. Join origin from the session owner
because the snapshot alone cannot establish the generation. Drop a mixed
observation if the assignment or origin changes during the read.

1. The proposed in-memory `RunDirectionTracker` observes completed public
   notes immediately before tool execution. [Streaming](../kohaku/agent/progress_hook.py#L170)
   skips the ordinary progress note event. Verify the completed display text
   against the chat timeline for both paths. Never publish raw response text,
   reasoning, tool hints or a final answer as progress.
2. Observe committed [plan updates](../kohaku/agent/tools/plan.py#L183) and
   clears for standalone and goal plans. The [goal snapshot](../kohaku/session/goal_state.py#L226)
   omits standalone plans. Match plan ownership to the current run or its
   explicitly resumed context. Do not revive an unrelated prior step.
3. Keep the bounded, sanitized step and latest finished note with source
   order per active run. Apply the same formatter to both. Select the
   current step first. With no step, extract the last complete direction
   from the note. Send one value to chat, Projects and main context. A
   missing tracker entry leaves direction unknown. Never load a transcript
   to fill it or fall back to raw client text.
4. Join [live approvals](../kohaku/channels/websocket/runtime.py#L524) with
   actual run state. The callback reads a cache of approval frames. Verify
   native, external and delegated paths individually, including cleared
   approvals and parent controls. If coverage is incomplete, show uncertainty
   and link to the owning session. Projects never issues fresh approval IDs.
5. On confirmed settlement, unregister, reset or replacement, retire the
   matching direction. Keep stopping distinct from stopped. Reject late
   notes. Refresh after wake and recheck ownership even without an open chat.

**First experiment.** Use the four linked chats with seeded results and
questions. With all chats closed, run a streaming worker with no goal, a
standalone plan, a goal plan and a plan clear. Repeat without streaming.
Check chat parity, approval targets, Stop, late events, restart, Mobile
wake and Desktop focus. Measure provider calls and transcript reads added
by the projection. Both must be zero. Remove the seeded results to check
that unknown progress stays visible. A cached direction cannot prove success.

**Selector check, 2026-12-13.** Eight isolated cases against the existing
TypeScript selector covered last-sentence extraction, ignoring an unfinished
note, plan precedence, plan clearing, streaming alone, tool-only activity,
the length bound and home-path masking. These are reference behaviors for
the proposed server value. No server or device parity test has run yet.

**Exceptions found in the second review.** The current selector extracts a
sentence before [redaction](../webui/src/components/thread/activity/activity-text.ts#L1).
The following are actual selector outputs for synthetic finished notes.
Keep the input cases as regression tests for the gateway.

| Public note | Current header | Required shared behavior |
| --- | --- | --- |
| Checking the RM 22,000.00 ceiling. | 00 ceiling | Preserve the full amount and action. |
| Reviewing proposal v1.2.3. | 3 | Preserve the version and action. |
| A URL with query value `token=demo.SENTINEL` after “Checking support.” | SENTINEL | Suppress the URL and every token fragment. |
| Running `git status --short` | Running git status --short | Omit the command. With no meaningful direction left, return unavailable. |

Accept only completed public notes and committed plan text belonging to
this run. Reject oversized or incomplete input before extraction. Remove
sensitive spans, URLs and commands from the whole candidate before splitting
sentences, stripping markup or truncating. Test inline and fenced commands,
decimals, dotted identifiers and multilingual punctuation. If a safe phrase
cannot be isolated, omit it. Never preserve raw input in the tracker or send
it to another surface for formatting.

### Recovering progress without opening chat

The [live snapshot](../kohaku/agent/run_control.py#L186) covers an active run.
[Saved metadata](../kohaku/session/source_store.py#L158) contains no turn events.
The [browse path](../kohaku/session/session_mode.py#L1874) can reject an
unverified source. Neither a missing snapshot nor a new source revision
identifies the last settled turn.

Require the [session-owned settlement record](architecture/superagent.md#what-survives-a-restart)
to be committed with canonical settlement or recoverable from it. A derived
index must prove coverage through the relevant source position. If it lags,
show uncertainty while the session owner recovers. Keep recovery outside
Projects reads. A cold read cannot create a session, repair history, scan
the transcript or invoke a model. The first experiment must prove this
boundary with real session persistence even when work reports are fixtures.

1. Give Drafting a dated result from turn A. Settle turn B without a
   report, lose its notification, restart the gateway and open Projects.
   Once verified, show B as unconfirmed and retain A with its date.
2. Repeat with a crash between settlement and any index update. During
   recovery show unknown. If B failed or stopped, preserve that disposition.
   A note, intermediate finding or result from A cannot close B's gap.
3. Deliver B's matching result late while C is active. Update B without
   clearing C's direction. Repeat after a reset under the same key. Only
   the original assignment's authorized history may change.
4. Revoke evidence access and repeat. Show only permitted facts. Never
   infer a missing report from an inaccessible one or reveal hidden counts.

## Current architecture and the missing responsibilities

Source review at Kohaku staging `9e4eb9e67`. These are integration points to
verify during implementation. No new runtime behavior is implied.

| Existing owner | What it can establish | Proposed boundary |
| --- | --- | --- |
| [Folders and projects](../webui/src/components/settings/folders/FoldersProjectsManager.tsx) | Folder role, label, purpose and access | A project has a stable identity across path changes, several folders or no folder. Link existing entries where useful. A link grants no access. |
| [SessionManager](../kohaku/session/manager.py) and [execution owner](../kohaku/session/execution_owner.py) | Load a known session and serialize its work | Keep storage and execution here. A separate coordinator resolves intent and chooses the target before calling these owners. Never use a create-on-miss lookup to validate a follow-up. |
| [Goal and plan state](../kohaku/session/goal_state.py) | Session-local objective and plan steps | Use as attributed progress reports. Replacing a plan must leave project history intact. |
| [Run control](../kohaku/agent/run_control.py#L261) and [agent loop](../kohaku/agent/loop.py#L5280) | Validate live steering and reject a changed target | The main assistant proposes a delivery mode. Only the destination can accept it. |
| [Pending follow-ups](../kohaku/session/pending_followups.py) and [WebUI queue tests](../webui/src/tests/queued-guidance-admission.test.tsx) | Existing input journals and client safeguards, including cancellation and offscreen completion | Verify which server paths support durable deferred input. A composer draft or locally queued message is insufficient evidence of server admission. |
| [Typed events](../kohaku/bus/outbound_events.py), [session projection](../kohaku/webui/session_projection.py) and [session refresh](../webui/src/hooks/useSessions.ts) | Live activity, admission, turn outcomes and session snapshots | Add a permission-filtered project view across sessions. The live bus alone cannot reconstruct missed updates. |

## What to record and who can change it

Use the [work records and owners](architecture/superagent.md#one-new-owner-inside-the-gateway)
from the consolidated proposal. The [tracking policy](architecture/work-tracking.md#smallest-useful-records)
covers the minimum durable fields. For the routing scenarios, the following
details matter.

- A work item is an outcome. A session link is an assignment. A link can
  target the project directly. There is no mandatory primary session.
- A question belongs to an attributed update. Keep the open revision,
  responsible party, reply target and resolution together. The attention
  list reads these updates and exact runtime controls. Dismissing a
  notification never grants approval.
- A dispatch attempt records one confirmed action and its receipt. A direct
  message already admitted in the working session needs no return delivery.
  See [one answer through three entry points](architecture/superagent.md#one-answer-through-three-entry-points).

## How the main assistant uses the project map

The main assistant and Projects read the same authorized records. The UI can
show all the work. The assistant receives just enough for this turn and can
look up the rest. A reply should still work after switching projects, closing
the original chat or compacting the main conversation.

### Follow one conversation across the two projects

| Input to the main assistant | What the assistant should do |
| --- | --- |
| “How are both projects going?” | Read all four session summaries from the examples above. Mention the pending budget, ongoing research, large export test and unavailable phone. Do not wake any session. |
| “Does that include support?” in reply to the research update | Read the comparison and available evidence. If the research has not established this yet, say so. A question about known facts does not automatically commission more work. |
| “Check whether the quotes include support.” | Address Research. If this check is already underway, confirm that and avoid duplicating the instruction. |
| “Use RM 25,000” in reply to the budget question after discussing CSV export | Propose the answer for Drafting's question. On confirmation, save it once and name any remaining wait. Research receives no budget message. |
| “Use the comparison in the draft.” | Address Drafting using the authorized Research result. If the cost section already awaits that comparison, confirm the existing plan. If the user means another section, clarify or update the scope before dispatch. |
| “How is the export going? Also cap the proposal at RM 25,000.” | Answer the export question here. Offer the budget decision separately if still open. Send neither session the unrelated clause. |
| “Go ahead” in reply to an overview covering both projects | Ask which action the user means if more than one is plausible. A generic affirmation never substitutes for a required approval. |
| “How did that test go?” after an automatic research update | Use the user's last relevant exchange about the export test if unambiguous. Background notifications do not change conversational focus. If the phone test is also plausible, name both choices. |

### Preserve what the user replied to

The gateway records the actual rendered order for a structured summary or
question card under the owner's conversation and delivered message ID.
Bind each item to its assignment, question or result and relevant revision.
Bound retention by age and count. Expiry removes the shortcut. “The second
one” can only authorize target selection when that ordered binding survives.
If the assistant reordered candidates in prose or the binding is missing,
ask which item. Never replay the pre-generation candidate order.

Resolve selected rows and exact references before conversational focus.
Recheck the current owner and revision. A conflicting explicit target calls
for clarification. A background result or folder change cannot retarget
input. Preserve the original reply destination even after a topic switch.
The first version accepts only owner WebUI interactions. Channel examples
below are research for a possible later extension.

### Direct input and question resolution

A linked chat can show the same structured question action as Projects.
Submit the question ID, expected revision and owner answer to the same
gateway handler. Only the winner resolves the question and records its
decision. Return the prior receipt on a retry. A different value needs a
correction. A structured answer alone never sends a worker message.

When opening a question, bind its source origin and the last committed
direct input observed there. Observe [new turns and injections](../kohaku/bus/runtime_events.py#L39)
to signal later owner activity. Exclude joined retries, routed copies,
automation and helper messages using trusted admission evidence. A user
role alone cannot prove origin. Recheck canonical input since the saved
boundary before resolving and again before dispatch. Do not rely on a
timestamp or bus delivery alone. If attribution or ordering is uncertain,
require review.

For example, the user types “Use RM 25,000 and write the cost section” in
Drafting. The worker can propose an answer citing the exact committed user
event. Verify the event, actor, assignment and question revision. Ask the
owner to confirm the interpretation. Without a report, still show “Drafting
received new input. Check whether the budget was answered.” The user can
mark the input unrelated, confirm the answer or correct it. Never echo that
input back to Drafting. If the worker may have done the work, check for a
result before offering another turn.

A [Mobile mutation](../kohaku/remote/protocol.py#L177) carries a request ID,
principal, installation, action and digest. Preserve the authenticated scope
and payload binding through the work transaction and its receipt. A replay
after gateway restart must join the original committed result even if an
edge cache entry expired, subject to current authorization. Reject changed
payloads under the same identity. Recheck the question revision for a second
device with an independent request ID.

### Keep the main turn small

1. Resolve exact reply references and authorized mentions first. Query the
   selected project or relevant outcomes for other candidates. Include the
   role, current direction, last confirmed result, open question, next step and
   freshness when relevant. Keep private routing IDs and authority checks in
   the gateway. The model can use short references scoped to this turn.
2. Fit whole entries into the remaining prompt budget. Reserve space for exact
   targets first. Indicate omitted matches and offer a scoped lookup for more.
   Never infer that the one visible match is unique when results were truncated.
   A broad progress request should query all requested projects and summarize
   by effort before limiting detail. Say which parts were unavailable.
3. Load evidence only when needed. A claim such as “the export passed” needs a
   reported result. “Testing exports” only establishes direction. Keep a status
   read free of dispatch, steering, queueing and implicit acknowledgements.
4. Refresh the selected record at the point of action. The model proposes the
   operation and target. Existing owners validate and apply them. A project
   or session reference supplies context only. It grants no new access.

### Research and fit with Kohaku

The [A2A specification](https://a2a-protocol.org/latest/specification/) distinguishes
the conversation, the task being continued and related tasks supplied as context.
This distinction explains the Research-to-Drafting example. [Slack threads](https://docs.slack.dev/messaging/retrieving-messages/)
identify the parent conversation. [Matrix reply relationships](https://spec.matrix.org/latest/client-server-api/#threading)
also illustrate why a thread fallback may point to a different event from a
deliberate reply. These are design references. No new protocol is required.

- [WebUI sends](../webui/src/lib/kohaku-client.ts#L1875) a quoted excerpt,
  session mentions and turn controls as different fields. [Quotes](../kohaku/runtime_context.py#L94)
  and [mentions](../kohaku/webui/session_access.py#L284) provide context.
  Add a distinct reply reference for project updates. Keep steering's turn
  target specific to a live turn. [Telegram](../kohaku/channels/telegram/runtime.py#L1725)
  already extracts a reply message ID. Verify outbound ID retention per channel
  before relying on it after restart.
- Reuse the [runtime context provider path](../kohaku/agent/loop.py#L3192)
  for bounded, escaped metadata on eligible main-assistant turns. Use
  [turn-only retention](../kohaku/runtime_context.py#L156) for changing facts.
  Keep reply references durable outside the prompt. Do not inject the whole
  project list into worker, automation or subagent prompts.

**Small lookup experiment, 2026-12-13.** An in-memory SQLite sketch put the
budget question outside the four most recent sessions. Looking up the reply
first recovered Drafting. The overview returned both proposal sessions. Revoking
Drafting access removed the budget match. With 10, 100 and 1,000 visible rows,
the full serialized lists occupied 546, 5,316 and 53,016 characters. One exact
match plus three fixed-width recent examples occupied 299 characters in a
wrapped context block at each size. The existing history helper omitted that
turn-only block and retained the quote. This checks lookup order and retention
on synthetic data. Four entries is an example, not a production limit. The
experiment did not measure tokens, retrieval latency or model accuracy.

## Routing is two decisions

### 1. Locate the work and choose a session

First check [who initiated the request](architecture/work-tracking.md#who-can-create-an-obligation).
A forwarded assignment carries the original project or work target. A later reply timeout
does not trigger another search for work. For an original request that needs
matching, the assistant reads a bounded list of authorized candidates with project, objective,
aliases, open questions, current assignments, recent decisions, next action and
freshness. Fetch detail only for plausible matches. Search completed work by
reference or name too. Do not load every transcript into the main conversation.

1. **Identify the operation.** A status request reads project records. An ordinary
   question stays in the main conversation. A decision reply resolves its exact
   question. Approval and Stop use their existing targeted controls. None of
   these should create a session merely because a project is mentioned.
2. **Honor the user's target.** Distinguish referenced sources from the destination
   of each action. Prefer an explicit correction or named destination, then a
   bound reply, then the current direct session. If an explicit target
   conflicts with a bound approval or would move private context, ask before
   transferring anything. A stale or inaccessible target cannot silently become
   a new session.
3. **Find the objective.** Narrow by project and active or unresolved work.
   A matching deliverable plus a relevant open step or decision can identify a
   unique continuation. Recency, folder and word similarity only rank candidates.
   If two outcomes plausibly fit, ask one question with named choices and
   “Start separate work”. Preserve the original request pending the answer.
4. **Select the assignment.** Use an explicitly addressed project session or,
   within the chosen outcome, the addressed role or
   the session responsible for that step. For general guidance, use a
   designated owner only when one is explicit. Otherwise clarify the
   destination if needed. Never broadcast by default.
5. **Create only what is missing.** A distinct outcome that needs tracking gets
   a work item. A project decision can be recorded without one. Start a normal
   session when the outcome needs ongoing execution and is ready to run. A new independent
   review of the same deliverable can get a second session under the same item.
   Apply the [conversation reuse rules](architecture/superagent.md#when-to-reuse-a-conversation)
   before selecting an existing worker. A busy session alone is
   no reason to create another. If the session is gone, preserve the work and
   ask before replacing it. Respect holds and require an explicit continuation
   for interrupted work. A sidebar archive only changes chat visibility.
6. **Confirm the decision visibly.** Show “Continuing Startup time · validation”
   or “Starting separate work · Mobile restore” with an open link and a change
   action. Keep the routing reason and candidate IDs for diagnosis without
   storing hidden model reasoning.

The model proposes a target and cites the matching work facts. The gateway
validates identity, audience, authority, assignment revision and capacity.
Serialize competing claims on the same assignment. Recheck after a conflict.
Look up a lost launch acknowledgement by the original request ID before retrying.
Two distinct requests that merely sound alike must retain both inputs.

### 2. Decide how to deliver

Read live state again at admission. Bind a steer to the exact source origin,
turn and run. Use the session's canonical input path for both direct and routed
messages. The first dispatch version requires owner confirmation of the exact action.

| Request and target state | Action |
| --- | --- |
| Idle, open assignment | Propose a start. Before admission show send pending. After admission use the destination state, including any wait for inference. |
| Running, “use the cold-start numbers instead” changes the current step | Steer if supported and still timely. Confirm consumption separately from admission. |
| Running, “after profiling, write a comparison” | Record the dependency on the next step. Offer continuation when ready. Do not alter the current step. |
| Running, “don't publish that” | Treat as urgent control. Target Stop where unambiguous, reconcile effects and report uncertainty. A steer cannot undo an effect. |
| Waiting for approval | Route an actual decision to the exact approval. Ordinary guidance cannot approve. Revalidate any affected pending action before execution. |
| Non-steerable, stale run, stopping, failed or disconnected | Refresh. Hold time-sensitive guidance and show why. Never silently convert a rejected steer into a later turn. |
| “Also test Windows” could change current work or be a separate pass | If ordering matters and is unclear, offer “Adjust current run” or “Run afterward”. |

**Separate later input from steering.** The [active queue](../kohaku/agent/loop.py#L5427)
supports mid-turn injection and [can be the steer mailbox](../kohaku/agent/loop.py#L7155).
A [busy WebUI start](../kohaku/webui/inbound_commands.py#L1573) can be refused.
[Automation deferral](../kohaku/agent/automation_turns.py#L127) is a useful
precedent, with its own authority and in-memory queue. None establishes a
durable next-turn guarantee for a routed instruction.

Propose a distinct `next_turn` mode at normal session admission. Return a
queued receipt only after the destination durably owns the instruction and
its place relative to accepted direct input. Associate the predecessor run,
original action and expected origin. Do not inject the payload into the active
run or leave a runnable copy in the gateway. After the predecessor settles,
check its outcome and obtain [start authorization](architecture/superagent.md#when-a-correction-races-a-start).
If the session is held or the checks cannot run, suspend execution. Do not
promise queued delivery until recovery works after restart.

## The handoff from assistant to runtime

Design exercise against `a128d3ab7`. The JSON below illustrates information
crossing a boundary. It is not an installed tool or WebSocket schema.

The [foreground manifest](../kohaku/agent/tools/fork_factories.py#L66)
registers session reads. Its [loader test](../tests/tools/test_tool_loader.py#L493)
explicitly excludes `send_session_message`. The [optional sender](../kohaku/agent/tools/session_messages.py#L335)
publishes text to the bus. The [session input fixture](../tests/agent/test_session_inputs.py#L61)
expects the reply on the destination channel. Enabling that tool alone would
leave admission evidence, mode selection and reply audience unresolved.
Start with ordinary sessions under the same private user and gateway. Extend
to shared or external channels only after proving who can read the input,
the destination history and the result independently.

| Supplied by | Information |
| --- | --- |
| Gateway before reasoning | Authorized choices with short references, role, objective, current direction, available actions, freshness and whether matches were omitted |
| Main assistant | Selected reference, proposed operation, relevant instruction and any evidence references or prerequisite |
| Gateway at admission | Original actor and input, stable per-action identity, reply audience, assignment revision, source origin, relevant versions and exact run when required |
| Destination | A receipt tied to the same action, with the strongest confirmed state or a specific refusal |

An assignment reference is scoped to the current request. Only the gateway
can resolve it into a destination. Retain the resolved identity for recovery.
Never reinterpret an expired reference against a newly sorted list.

### What the main assistant sees

The user says “Make sure the comparison includes subscription pricing too.”
The conversation is about the Acme proposal. Supply relevant choices as
turn-only data. A short reference selects a particular observed assignment,
not a position in a list.

| Reference | Role and purpose | Current facts | Available actions at read time |
| --- | --- | --- | --- |
| R7 | Acme · Research · Compare vendor costs | Checking support fees. Subscription pricing absent from scope. | Steer this run or queue a later step |
| D3 | Acme · Drafting · Write the proposal | Idle, waiting for a budget ceiling | Answer the budget question |
| B8 | Beacon · Research · Compare vendor costs | Separate proposal, no active run | Continue |

The assistant selects R7 because the request changes the comparison currently
underway. The active project and assignment both matter. With no project
context and two matching comparisons, ask “Acme or Beacon?” first.

```json
{
  "operation": "steer",
  "target": "R7",
  "instruction": "Include subscription pricing in the current vendor comparison."
}
```

The runtime keeps the user's original words with the request. The instruction
may isolate a relevant clause but cannot silently drop constraints, change the
audience or add permission. Only the validated clause and permitted context
go to Research. A message containing unrelated client details must not be
forwarded wholesale.

### What the gateway checks

The model output above is a proposal. Show the exact action to the owner.
Only proceed with a confirmed send after rechecking the following facts.

1. Resolve R7 in the originating turn's authorized choices. Recheck the actor,
   project membership, assignment revision, source origin and destination
   audience. A handle, display title or quoted string alone is insufficient.
2. Bind the operation to its original request and recorded action. Return a
   matching previous receipt on retry. Reject a changed operation or payload
   under a reused identity. Distinct requests with identical wording stay distinct.
3. For a steer, derive the session key and exact run target from the same
   binding. Validate again at the destination's serialized admission point.
   The current [steering entry point](../kohaku/agent/loop.py#L2544) is specific
   to authenticated WebUI controls. Routed input needs its original attribution.
   Never synthesize a privileged WebUI user to reuse that entry point.
4. Return an explicit result. The model can explain the receipt to the user.
   A notification or UI can render it without waiting for a model response.

| What changed during reasoning? | Result and next action |
| --- | --- |
| The same run can still accept guidance | Record admission when confirmed. Show “Guidance received by Acme Research”. Claim the report changed only with evidence. |
| Research finished or was replaced | Refuse the stale steer. Refresh the result. If pricing is already present, answer from it. Otherwise offer a follow-up on the original assignment. |
| The user added pricing directly | If a matching commitment is already confirmed, show it. Similar wording alone cannot suppress a distinct request. |
| Access was revoked | Return unavailable without exposing private titles or suggesting a different recipient. |
| The send timed out after submission | Return unconfirmed and reconcile the same action. Never switch to queue or create a replacement session automatically. |

### Other operations use the same boundary

- **Continue** targets an idle assignment. If it became busy, refresh before
  choosing steer or queue. **Queue** applies to an already confirmed step
  with available inputs. “After the comparison, draft a recommendation”
  remains a proposed next action until its inputs are ready and confirmed.
- **Create** targets an authorized project and describes the independent
  objective or role. Recheck competing assignment claims before allocation.
  A matching claim returns a conflict for review. The runtime never decides
  two requests mean the same thing based on a title.
- **Read** returns permitted evidence and no action. “Use Research's findings
  in Drafting” can reference a result from R7 while targeting D3. An unresolved
  budget question stays open unless the user actually answers it.

This borrows the separation between a destination and related context from
the [A2A specification](https://a2a-protocol.org/latest/specification/) and the
idea of a validated, structured tool result from the
[MCP tools specification](https://modelcontextprotocol.io/specification/2025-11-25/server/tools).
No new transport or separate router model is required.

### What the steering checks establish

An isolated check of [SessionRunController](../kohaku/agent/run_control.py#L261)
used stubbed logging and bus types plus a mock adapter. The matching target
reached the adapter once. No run, wrong turn, wrong run, wrong incarnation,
disabled steering, stopping and replacement all failed before the adapter.
This covers the controller's check before the adapter runs.

The next [admission step](../kohaku/agent/loop.py#L2577) takes a per-run lock.
With a source owner present, it awaits a pending-input write and rechecks the
active run before placing guidance in its mailbox. An isolated Python probe
executed the extracted method with a simulated write and an in-memory mailbox.

| Cancellation timing | Simulated pending write | Mailbox entries | Return |
| --- | --- | --- | --- |
| Before admission | No | 0 | False |
| During the write, before the method resumes | Yes | 0 | False |
| No cancellation | Yes | 1 | True |

The two false returns carry different evidence. If submission began, check the
original follow-up identity with the session owner before reporting rejection
or retrying. A pending entry may still be discarded by Stop. Preserve the
association between the routing action and the destination's follow-up ID
through cancellation and recovery. Neither probe establishes disk persistence,
final consumption, full Stop cleanup or model accuracy.

For the first live-model evaluation, replay the same request with R7 and B8
in reversed order, rename the sessions, change the active proposal, omit
context and include a conflicting quoted instruction. Save only the proposed
recipient, operation and applicable reference for scoring. Keep dispatch
disabled. Score wrong recipients separately from refusals and unnecessary
clarifications. A valid tool call can still be the wrong decision.

## Delivery recovery across stores

**“Budget saved” and “Drafting received it” are separate facts.** Answering
alone updates the work record. A distinct owner action confirms the displayed
target, mode and specific input versions. If a single control explicitly
confirms both, save the decision and dispatch attempt together using the
[transactional outbox principle](https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html).
For separate actions a failed dispatch cannot undo the earlier answer.

Store a [caller-scoped identity](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)
and a reference to the authorized instruction with its digest, actor, audience,
mode, destination assignment, full source origin and relevant versions.
For steering, include the exact turn and run. Missing payloads require review.
Use a unique claim before submission. Once claimed, an interrupted attempt
may already have reached the destination. Never infer rejection from silence.

| Interruption | What the user sees | Recovery |
| --- | --- | --- |
| Budget committed, no dispatch requested | Ready to continue if all inputs are available | No dispatch to recover. |
| Confirmed attempt recorded, unclaimed | Send pending | Revalidate, claim once and submit. An unclaimed attempt can be withdrawn atomically. |
| Claimed, no definitive receipt | Delivery unconfirmed | Look up the same action. Hold on missing evidence. |
| Destination refused or committed, acknowledgement lost | Rejected, queued or admitted only as proven | Join the original receipt. A queued turn is the destination's responsibility. |
| Correction wins before authorization | Held · budget changed | Refuse release even if the queue has not received an invalidation. Require a newly confirmed revision. |
| Authorization committed, destination start unknown | Start authorized · execution unconfirmed | Inspect the original destination receipt. Never issue a second authorization or infer start from the work record. |
| Destination confirms start or steer consumption, then inputs change | In progress or consumed · check changed inputs | Preserve the actual inputs, reconcile effects and offer an explicit correction. |
| Worker may have acted, result missing | Effect uncertain | Reconcile the original effect separately before any repeated operation. |

Current [WebUI input attempts](../kohaku/webui/inbound_commands.py#L1506)
cover a restricted new-message path. [Evidence lookup](../kohaku/session/input_attempt.py#L166)
is positive-only. Neither establishes general recovery for session creation,
steering or queued cross-session delivery. Extend destination evidence to
cover the action ID, origin, intent and payload at durable acceptance. Recover
the queued-to-started transition by the same identity. Keep different modes
disabled until each has a crash test. The [process completion runtime](../kohaku/process_completion.py#L465)
already distinguishes ready work from interrupted dispatch. Reuse that lesson
without borrowing its process-specific authority.

For steering, a false return can occur before a pending write or after one
when cancellation races admission. The [isolated steering checks](#what-the-steering-checks-establish)
show why the handoff must retain the destination follow-up identity. Require
positive evidence before reporting that guidance was applied or discarded.

**Required interleavings.** Pause after destination validation, commit a
budget correction on another connection, then resume. The old attempt must
fail the conditional work write. Reverse the order and lose the reply to
that write. The correction must identify a possibly in-flight attempt.
Crash again just after the destination records consumption. Reopen both
stores and reconcile by action ID. Never inject twice or automatically
start a held turn. Repeat with Stop, replacement and a competing direct
message. Losing the original position in session order requires a fresh
check of the destination and reconciliation of any prior authorization.
Keep each mode disabled if its owner cannot enforce this ordering.

**Isolated authorization check, 2026-12-13.** Two SQLite connections
modeled one budget revision and one attempt. One transaction conditionally
authorized the matching version. The other changed the budget and marked
any earlier authorization for review. Both forced orders and 100 concurrent
trials produced only two outcomes after reopening the database. Either
the attempt stayed unauthorized or it was authorized and flagged for
review. A repeated authorization changed no rows. This covers work-store
ordering only. It leaves destination ordering, crash recovery, permissions
and actual effects unproven.

The [Mobile completion handler](../webui/src/hooks/useTaskNotifications.ts#L22)
already rechecks an unknown send when a turn ends, even with notifications
muted. [Returning to a chat](../webui/src/components/thread/ThreadShell.tsx#L3264)
can also trigger a receipt refresh. Use these occasions to reconcile a pending
project reply. The gateway must still recover with every client disconnected.

**Isolated experiment, 2026-12-13.** A Python subprocess used separate temporary
SQLite files for the work and destination records. It exited abruptly at six
points. Reopening both files showed no partial answer before commit, one ready
delivery after commit, uncertainty after claiming or interrupting the destination
write, and one confirmed input after destination commit or acknowledgement.
This validates the proposed recovery distinctions in a sketch. Kohaku uses
different session storage. End-to-end crash recovery remains unverified.

## Resuming and replacing a working session

### A cold return to the proposal

Three weeks later the main chat is fresh. The user asks “Where did we leave
Acme?” The gateway can answer from authorized project facts and current run
observations. For example, assuming the prior runs settled, it might show

> **Acme proposal** · Scope and timeline drafted. Research finished the
> support comparison. You set a budget of RM 25,000. The cost section is
> still open. No session is running.

“Finish it” refers to that cost section. Check for missing inputs and any
existing attempt before proposing a start. If already
admitted, show its receipt and current activity. If its effect is uncertain,
reconcile before retrying. Otherwise the assistant proposes the existing
Drafting assignment when eligible. A read of this overview never starts work.

Build the next turn from the latest authorized facts already recorded for
this assignment. Include the objective and remaining step, the accepted
budget revision, the comparison version and the last verified draft reference.
Tell the worker what is unknown. If the old chat mentions RM 20,000, the
newer confirmed decision governs. If someone edited the draft outside Kohaku,
inspect the changes before applying edits. If a required source is unavailable,
show exactly what must be recovered. Never reconstruct missing numbers from
an old summary.

Later, the user lowers the ceiling to RM 22,000. The
[decision and evidence rules](architecture/work-tracking.md#how-a-correction-works)
let a fresh assistant explain why Draft v3 used RM 25,000 while the current
budget is lower. “What did we use?” reads the draft's recorded inputs.
“What should we use now?” reads the current decision. Neither question
requests another drafting turn.

### What survives each transition

The [Codex App Server](https://developers.openai.com/codex/app-server/)
separates unloading an idle thread from archiving its persisted history.
The [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/sessions)
distinguishes resuming an identified conversation from forking its history.
The files can still change independently. In Kohaku, use the existing owners
to answer three questions before continuing.

1. **Is this still the same conversation?** For managed WebUI sessions,
   [saved source metadata](../kohaku/session/manager.py#L3564) can supply
   browse facts without loading history. An absent result can also mean this
   read is unsupported or persistence is disabled. Treat it as unverified.
   Never call [get_or_create](../kohaku/session/manager.py#L3684) to test
   existence. At admission use the [existing origin check](../kohaku/agent/loop.py#L6406)
   under execution ownership. The origin includes store identity, session key,
   incarnation and generation. [Reset](../kohaku/session/source_store.py#L1165)
   advances generation. [Deletion and recreation](../tests/session/test_session_mode_operations.py#L23)
   can reuse a key and generation with a new incarnation. A [fork](../kohaku/webui/forking.py#L56)
   has a different key. None inherits the old assignment automatically.
2. **Can the conversation still do this step?** Recheck authority, scope,
   available files, current decisions, execution recovery and available context.
   A [checkpoint commit](../kohaku/session/source_store.py#L1018) changes the
   revision within the same origin. Let [checkpoint admission](../kohaku/session/checkpoint_admission.py#L67)
   validate dependencies and the runtime handle normal context pressure.
   If the required facts still cannot fit or history cannot be recovered,
   propose a fresh session with the minimum verified inputs. A new session
   cannot repair lost evidence or missing access.
3. **Is the work still requested?** The [sidebar archive action](../webui/src/App.tsx#L1969)
   changes sidebar state and navigation. It leaves assignment and execution
   ownership untouched. Expose a hold alongside a linked chat so users can
   suspend future dispatch intentionally. Stopping a run uses the existing
   control. Ending an assignment removes it from future routing. Neither
   action accepts the outcome. Retain only independently authorized project
   facts after deletion. Remove inaccessible evidence and any summaries that
   depended on the deleted content under the applicable retention policy.

### Reconnecting after an intentional reset

Offer a single explicit reconnect action for an owner resetting a linked
chat. Validate the new origin and original work revision. Close the previous
link and assign the new generation to the same outcome in one work transaction.
Keep prior reports, approvals and attempts bound to the earlier origin.
Require fresh authorization for files and pending steps. Reconnecting a chat
does not itself start a turn.

### Replacing just the drafting session

Use the existing assignment and launch records. No project-specific agent
or periodic cleanup model is needed.

1. Show the reason and the exact work that can continue. Get a clear request
   for replacement. Hold old deliveries, resolve outstanding admissions and
   settle live writers before the new owner may execute. An uncertain effect
   keeps the affected step on hold.
2. Reserve the change against the current assignment revision before allocation.
   Recover the same launch by request identity after a restart. A competing
   request must refresh. If allocation cannot be confirmed, keep the reservation
   visible and reconcile it. Never allocate again solely because a reply timed out.
3. Verify the new session's origin. In one work transaction, check the
   reservation, retire the old link, activate its successor and record the
   authorized next instruction if requested. Recheck before delivery as usual.
   Keep history attributed to the old link. A late report may supply evidence
   for review but cannot change the successor's current direction.
4. Transfer only the authorized facts needed for this step. Leave old approvals,
   pending steers, execution leases and file permissions with their owners.
   A still-open project decision can be answered by its own reference. A reply
   to an old assignment-specific question needs a fresh target before use.
   Show “Original drafting session ended. Apply RM 25,000 to the new draft?”
   only if both targets are visible. Never forward a stale control.

After replacement, the overview still contains one proposal and the existing
Research contribution. Until admission, show “New Drafting session linked ·
cost section pending.” A new chat alone establishes no progress.

### Isolated lifecycle checks, 2026-12-13

- Exercised the extracted `SourceState.same_origin`, `_read_expected_source`
  and `_acquire_source_execution_owner` code with a simulated store and
  acquisition callback. Changed the source between lookup and admission.
  Unchanged state, a revision advance and a new checkpoint passed. Reset,
  recreation, changed store, changed key and a missing source were rejected
  both on fresh lookup and at the simulated admission check.
- A temporary SQLite sketch raced two replacements of the same link. After
  reopening, one successor was current, Research remained linked and the old
  delivery was held. An old question could not be answered through the
  retired link. A late contribution remained historical.

These checks cover identity and the work transaction only. Verify real locks,
lost launch receipts, permission changes and interrupted transfers against
Kohaku storage before allowing automated replacement.

## Coordinating independent sessions

This section expands the [two-session proposal example](architecture/superagent.md#coordination-between-working-sessions).
Research supplies evidence. Drafting owns the next action. The user who
requested the draft remains the intended recipient.

### From waiting to ready to confirmed

For “Write the cost section once Research finishes and we pick a budget”,
acknowledge what the first version can do. “I’ll track both inputs and show
you when the cost section is ready to start.” Do not promise unattended work.

1. Record the next action and its required references on the relevant work
   entry. Only the cost section waits. Drafting can still edit the introduction.
   A failed producer leaves a visible blocker. A missing input consumes no
   inference slot, session lock or checkout reservation.
2. Derive readiness on read or refresh. Require the named finished result,
   its accessible version and the current budget decision. A partial file,
   finished turn or generic approval does not qualify. Either input can
   arrive first. No change event can start another turn.
3. Offer “Draft costs using comparison v2 and RM 25,000” with the exact
   destination and mode. If an input, permission or target changes before
   confirmation, refresh the proposal. Check direct activity in Drafting.
   If the section already exists, inspect it before proposing more work.
4. Both devices refer to the same step and revision, even with distinct
   request IDs. At confirmation, atomically check that revision and record
   one [dispatch attempt](#delivery-recovery-across-stores). A second
   confirmation joins the same action or conflicts if its content differs.
   Independent requests with similar wording remain distinct.
5. Check inputs at admission. When the destination is ready, [order start
   authorization against corrections](architecture/superagent.md#when-a-correction-races-a-start).
   Preserve the original evidence and distinguish the inputs actually used
   from today's budget.

**Later automation.** An explicit request to continue unattended should be
possible after the dispatch path is proven. Bind authorization to one step,
the original actor, destination, allowed input revisions or named future
deliverable, expiry and limits. Show the authorization and let the owner
revoke it. An ambiguous change, replacement, unknown effect or unavailable
source requires review. Do not introduce recursive triggers or chained
launches in the first version.

### What a follow-up changes while work is waiting

Suppose Drafting is writing the introduction and the cost section is waiting
for Research. The assistant needs both facts to choose the right action.

| User input | Target and effect |
| --- | --- |
| “Make the introduction shorter.” | Steer the current Drafting run if it still owns the introduction and accepts guidance. Keep the cost section unchanged. |
| “Actually cap it at RM 22,000.” in reply to the saved budget | Propose a correction to that decision. Once authorized, refresh the suggested cost step and hold any outdated queued action. Preserve the earlier revision. Do not interrupt the introduction. |
| “Check annual pricing too.” in reply to the comparison update | Address Research. If this changes the required comparison, hold the old handoff until the revised result is confirmed. |
| “Skip the cost section.” | Retire the suggestion or request cancellation from the owner of any admitted input. Leave the introduction and Research running. Close a linked question only if it served solely that instruction. |

Check the previous revision when saving a change. If dispatch has already
started, reconcile the original receipt before promising a correction or
cancellation. A changed budget cannot retroactively change a delivered draft.

### What can cross the session boundary?

The minimum useful handoff is an authorized, bounded finding with its evidence
reference. If Drafting cannot access the supporting document, expose that
limitation. A summary is sufficient only if the original request permits it.
When the exact document is required, use an independently authorized shared
source or hold for an explicit transfer. Check the source, destination and
result audience separately. Never expose private paths or copy the transcript.

**Proposed transfer for projects without a folder.** Let the owner choose
one published version and the recipient assignment. Check source access and
the recipient origin. Create an immutable snapshot through the artifact owner
and expose only an opaque, read-only reference through a narrowly scoped
reader. Verify bytes and binding each time. Revoke the reference on unlink,
reset, deletion or permission loss. Define retention and cleanup for snapshots
before enabling transfer. A work entry citing a file cannot itself authorize
copying. No broad folder grant, implicit sibling access or automatic transfer
to a replacement session is needed.

- Kohaku's [session artifact ID](../kohaku/utils/artifacts.py#L135) identifies
  a path. [Publishing new content](../kohaku/utils/artifacts.py#L223) can reuse
  the path. Retain a publication or source event reference and the digest of
  the authorized bytes. Verify the same bytes the consumer reads. If the old
  version is gone, report it unavailable. A digest alone grants no access.
- [Filesystem tools](../kohaku/agent/tools/filesystem.py#L375) restrict access
  to another chat's managed artifacts. The [artifact grants](../kohaku/session/artifact_grants.py)
  for parent and child execution are invocation-local. Do not extend them
  implicitly to two independent sessions. For the first slice, hold any
  transfer that would require new access.
- [GitHub Actions dependencies](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#jobsjob_idneeds)
  and [artifact digest checks](https://docs.github.com/en/actions/tutorials/store-and-share-data)
  illustrate two separate checks. Did the required work succeed? Are these
  the expected bytes? In Kohaku, the particular deliverable must be ready
  even if the producing session is continuing with unrelated work.

### Two coding sessions in one checkout

Suppose CSV export and the reconnect fix both need to change a shared client
file. [Execution ownership](../kohaku/session/execution_owner.py#L41) is per
session. The [file registry](../kohaku/agent/write_guard.py#L66) guards resolved
paths within a registry instance during [individual mutations](../kohaku/agent/tools/filesystem.py#L223).
Neither establishes exclusive ownership of a checkout across multiple turns.

Compare authorized checkout identities and overlapping writable roots at
the gateway. Surface known overlap in Projects and turn context. Never claim
that the absence of a warning proves exclusive access. Preserve the session
owner's existing Stop and helper behavior. A gateway mutex held across turns
cannot safely cover independent shell commands, test processes, external
harnesses or manual edits.

For coordinated work, offer to wait or explicitly isolate edits. Keep
automatic parallel changes disabled when shared effects cannot be bounded.
Before editing after a wait, reread the files and discard stale prepared
edits. Check for helpers and outstanding processes even after the foreground
turn ends. Direct manual work remains subject to ordinary permissions and
tool checks.

[Git worktrees](https://git-scm.com/docs/git-worktree#_refs) separate working
files but share many refs and usually repository configuration. Also account
for shared databases, ports and generated outputs. Defer simultaneous edits
to disjoint files within one checkout until every mutating path can enforce
the narrower scope. Worktree creation and integration remain explicit operations.

### Isolated checks, 2026-12-13

**Revised confirmation rule.** A temporary SQLite sketch replayed all six
orderings of two identical comparison updates and two identical budget
updates. No arrival or restart created an attempt. A simulated direct-input
conflict blocked stale and unresolved confirmations. After resolution, two
connections raced to confirm the same step revision. Only one attempt was
recorded. Changing the budget made it ineligible without erasing it. This
tests work-store state with a supplied conflict flag. It does not test
detection of real messages, destination admission or execution.

The earlier SQLite experiments below assumed automatic release. They
remain evidence about duplicate input handling only. The revised design
requires owner confirmation before the first dispatch attempt.

- A SQLite sketch started with one request to draft the cost section. It
  applied the same recognized budget answer from main chat, Projects and
  Drafting, plus the completed comparison, in all 24 arrival orders. Replaying
  each sequence left one resolved question and one ready cost instruction.
  A later conflicting answer could not overwrite the decision. This tested
  serialized work transactions with a known question ID. It cannot detect
  overlapping free-text requests or prevent a directly admitted turn from
  doing the work itself. Recheck the result before releasing pending work.
- The real `WriteScope` and `FileLockRegistry` recognized a directory and a
  symlinked file inside it as overlapping. A second owner was refused by the
  same registry and admitted by a separate one. After release, the first
  registry admitted the second owner. The extracted `session_artifact_id`
  function returned the same ID after replacing file contents at the same
  path, while the SHA-256 digest changed.
- A temporary SQLite sketch produced one eligible delivery for each of six
  orderings of duplicate budget and comparison events. Two concurrent writers
  also produced one entry. A hold, access revocation, assignment replacement
  or changed comparison each prevented the original entry from qualifying at
  a subsequent read. This tests eligibility only. Real cross-store dispatch,
  artifact access, cycle checks and checkout enforcement remain unverified.

## Progress that survives the conversation

Track three dimensions independently.

- **Work** stays open until accepted or cancelled. Record scope changes,
  acceptance evidence and explicit reopening. A dependency can delay one
  step while another proceeds. A hold prevents further dispatch until resumed.
- **Execution** reports each assignment's admitted, live, awaiting approval,
  stopping or settled attempt. An absent live handle after a restart means
  reconciliation is needed until an outcome is known. Never infer success from
  silence, elapsed time or a closed tab.
- **Attention** records decisions, approvals, review requests and actionable
  failures. Keep an unresolved question visible across unrelated progress.
  A worker's “finished” report cannot settle another owner's approval.

### Working session reporting contract

At assignment start, supply the role, current objective, criteria, prior result
and open questions. Use the [existing turn context](../kohaku/runtime_context.py#L30)
to make these available when work resumes. Keep this guidance short.

> Report a finding when it changes the next step. If blocked, say what would
> unblock you. Ask the user only for decisions they own. When a result is ready,
> link the evidence and say what remains. Skip routine activity already visible
> in the working stream.

#### What can be collected without a report?

| Source | Safe interpretation | Limit |
| --- | --- | --- |
| [Tool progress sink](../kohaku/agent/hook.py#L78) and [working header](../webui/src/components/thread/activity/working-focus.ts#L15) | Live activity on a matching run | Ephemeral progress can disappear. A direction expresses intent. |
| [Plan updates](../kohaku/agent/tools/plan.py#L183) | Current session checklist when available | Plans can be replaced or cleared. A pending step has not started. |
| [Committed tool results](../kohaku/session/turn_writer.py#L476) | Whether a particular tool was dispatched and what outcome was recorded | A successful command does not establish that the project requirement was met. |
| [Published artifact](../kohaku/agent/tools/publish_artifact.py#L78) | A particular deliverable is available when the committed reference is still accessible | Check the version and audience on read. A draft can still need review. |
| [Turn completion and persistence](../kohaku/bus/runtime_events.py#L82) | Signals to refresh execution state and check the source | Saving a turn, returning a response and accepting an outcome are distinct facts. |

The [MCP progress specification](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/progress)
allows an operation to omit progress notifications. The
[A2A specification](https://a2a-protocol.org/latest/specification/) distinguishes
status updates from artifact updates. Retain these distinctions in Kohaku's
existing event paths. A quiet stream cannot establish failure.

**Plan availability check, 2026-12-13.** With the session manager import
stubbed, a probe exercised the existing [plan reader](../kohaku/session/goal_state.py#L167)
and [WebSocket projection](../kohaku/session/goal_state.py#L226). Matching active
and blocked goals exposed their plans. Replacing the goal hid the old plan.
A standalone plan was readable from metadata but absent from the goal snapshot.
The [plan tool](../kohaku/agent/tools/plan.py#L44) can also be disabled.
Keep the chat and project direction consistent when no plan is visible. Fall
back to a finished progress note or disclose that direction is unavailable.
Do not start a sustained goal for reporting.

#### What the agent contributes

The proposed reporting operation accepts the following fields from the
working agent for its current assignment. A finding is stored as a result
or note. A blocker identifies the affected step and what would unblock it.
Only a confirmed owner action can turn a proposed answer into a decision.

```json
{
  "kind": "finding",
  "summary": "Cold start measured at 2.4 s across five launches.",
  "evidence": ["artifact:benchmark-5"],
  "next_action": "Identify the slowest initialization step."
}
```

Accept a short summary and optional permitted references. A dependency needs
a release condition and next step. A question needs the exact decision requested.
A result ready for review needs a reference to the deliverable or an explicit
description of missing evidence. Keep observations attributed to their author.
An artifact's existence verifies publication only. Content claims remain
reported until the acceptance rule or reviewer confirms them.

Example persisted observation after the gateway binds trusted fields.

```json
{
  "event_id": "update-78",
  "operation_id": "op-16",
  "recorded_at": "2026-12-13T10:30:00+08:00",
  "actor": "profiling-session",
  "work_id": "startup",
  "assignment_id": "profile-1",
  "source": {
    "store_identity": "store1", "session_key": "s4", "incarnation": "i2",
    "generation": 3, "turn": "t5", "run": "r8", "intent_event": "e92"
  },
  "kind": "finding",
  "summary": "Cold start measured at 2.4 s across five launches.",
  "evidence": ["artifact:benchmark-5"],
  "next_action": "Identify the slowest initialization step.",
  "expected_work_revision": 12,
  "accepted_work_revision": 13
}
```

#### Recording and recovery

1. Derive actor, original assignment, turn, run, source identity, time and observed
   revision from trusted context. Validate evidence access and the permitted
   audience before storing a summary. An unlinked session cannot name a target
   in its report to gain access.
2. Use the original source identity and a stable per-operation ID. Deduplicate
   retries, reject changed content under the same ID and return the original
   receipt. For an outstanding question, preserve its ID across repeated
   presentation. Never merge two questions solely because their wording matches.
3. Commit the work update, revision and receipt together. A crash after this
   commit but before recording the tool result requires a receipt lookup.
   The [source writer](../kohaku/session/turn_writer.py#L344) allocates execution
   IDs, but its current explicit intent bindings cover child operations.
   Expose the original tool execution ID through trusted read-only invocation
   context. Bind the report to that ID and the source origin. Recovery looks
   up the receipt for the original execution before requesting another call.
   A freshly generated call has a different ID. If the original intent cannot
   be recovered, flag uncertainty. A model-supplied ID is insufficient.
4. Keep independent observations from different sessions. Order each assignment
   by its own source sequence, never by arrival time or the spelling of UUIDs.
   Reject stale changes to decisions. A late authorized observation belongs to
   the original assignment's history. It cannot replace the new owner's result,
   reopen a question or resume work.
5. On turn settlement or reconnect, [match the latest settlement](#recovering-progress-without-opening-chat)
   to the reported work. Show prior dated results, known failures and
   unresolved dependencies even if no new report arrived.
   Show uncertainty where facts are missing. Feed the gap into the next
   ordinary turn if work resumes. Never retry an external action to rebuild
   a progress report.

**Isolated replay check, 2026-12-13.** A temporary SQLite sketch used synthetic
per-assignment sequence numbers. It ignored transient progress, deduplicated a
finding, rejected conflicting reuse and kept an older finding historical. A
forced exception between inserting an observation and updating the current
result rolled both back. After reopening, replay succeeded. A late Research
update left the previous result and Drafting's budget answer intact. This
tested storage rules only. Real source ordering, model reporting quality,
permission changes and crash recovery across stores still need integration tests.

### Project progress

Count each outcome once. For the proposal, two sessions contribute to one
draft. For Kohaku, the feature and fix can finish independently. Keep both
visible. A blocked requirement prompts review of its impact. If milestones
become necessary later, define the required outcomes before calculating
a percentage. Removing a requirement changes scope and cannot count as
completion.

## Synchronization without asking the assistant

Use [snapshots and invalidation](architecture/superagent.md#how-long-to-trust-the-overview).
Read authorized facts from each owner. Refresh visible pages even when
every row was idle. A cheap unchanged response can extend freshness only
if it covers membership, access, work, live activity, approvals and settlement.
A work revision alone misses a new run. Start with bounded snapshot reads.
Choose finite intervals from measured read cost and acceptable staleness.

Count freshness from the start of a successful check. A timeout, an old
response or an unrelated notification cannot extend it. Discard superseded
responses, including those from an earlier access scope. If a change arrives
during a read, schedule a follow-up even when refreshes are coalesced.
Suspend polling while hidden. On return, recheck before enabling actions.
Check the exact question, approval or run again at use time. Preserve the
independent session control path when Projects is stale.

**Acceptance test.** Keep Desktop focused on an idle page. Start a worker
elsewhere, drop the only invalidation and leave it waiting for approval.
Without a focus change, require the approval or a stale indication by the
freshness deadline. Restore connectivity and require convergence on the
next successful check. Repeat for a missed completion, revoked access,
out-of-order responses and Mobile wake. Verify the project summary and
assistant never present expired activity as current.

If measurements later justify a persisted summary, keep it rebuildable.
A change stream would need a snapshot cursor, gap recovery, duplicate
suppression and access-aware invalidation. These costs are reasons to
measure snapshot latency and freshness first.

## Model usage and verification

| Interaction | Main assistant | Working session | Gateway and UI |
| --- | --- | --- | --- |
| Open Projects, refresh or reconnect | Idle | No wake-up | Read records, join live activity and render the overview |
| Ask “How is the proposal going?” in chat | Interpret and answer from current facts | No wake-up | Supply summaries and evidence on request |
| Ask “Check if support is included” in main chat | Find Research and propose reuse, steer or queue | Investigate only if work remains | Check identity, current run and permissions. Return an admission receipt |
| Submit an answer on the exact budget question | Bypass on the structured action | No automatic turn | Resolve the question once and refresh readiness |
| Send an instruction directly in Drafting | Idle | Interpret and execute | Use normal admission and reflect progress |
| Research reports a result or needs a decision | No automatic turn | Report during its own turn | Persist and surface the update to authorized clients |
| Press Stop, approve an exact action or check a receipt | No inference | No inference to apply the control | Use the existing owner. Resuming work may later require inference |

**A turn can make several model requests.** The [runner loop](../kohaku/agent/runner.py#L1071)
can call the [provider](../kohaku/agent/runner.py#L2362) again after a tool
result, as in the [function calling flow](https://developers.openai.com/api/docs/guides/function-calling).
Supplying relevant facts up front can avoid an extra lookup round. Prefer
recording an update alongside a normal response or an already-needed tool
call. A reporting tool can still add a round. Count that cost. The zero-call
promise applies to reading, validating, storing and distributing the update.

### Existing inference outside those roles

This boundary covers additions for SuperAgent. Current Kohaku also has
conditional model use for [WebUI titles](../kohaku/session/webui_turns.py#L314),
[compaction summaries](../kohaku/agent/memory.py#L1521),
[memory extraction](../kohaku/context/memory_pipeline.py#L215),
[Dream consolidation](../kohaku/agent/loop.py#L1268) and
[optional transcript correction](../kohaku/audio/transcript_correction.py).
Ordinary subagents, scheduled work and process continuations can also run
agent turns. These paths retain their existing policies. An idle project
record triggers none of them. For newly managed sessions, use the assignment
name as the initial title and verify that this avoids redundant generation.

With a single local inference slot, an ordinary chat question may wait behind a
running generation. Project reads, explicit controls and receipt checks must
still work. Never keep the main turn waiting for another session's model output
while occupying the only slot. Acknowledge the handoff and release capacity.

**Proposed scheduling experiment.** Compare ordinary scheduling with
interactive, background and maintenance priorities at a constrained provider.
Classify each request by origin, including required compaction on a foreground
turn. Bound waiting for lower priorities. A priority change affects the next
available request and cannot promise to interrupt a running generation.
Measure time to first response, longest wait by class, tool rounds and
report omissions with two looping workers. Retain the simpler policy unless
measurements justify a change.

**Measure inference at the provider boundary.** Use a counting test provider
with a single slot. Check a cold project read, repeated refreshes, background
updates, notification opens, receipt reconciliation and Stop with no agent
turn started. Each should add zero requests. Then run the interaction table
and attribute each model round and retry to its initiating turn or maintenance
operation. Compare a linked session with the same work in a manual session.
The [existing usage categories](../kohaku/llm_usage/context.py) describe
request origin. They cannot by themselves distinguish main and working roles.
Include an offline run to verify that stale evidence remains labeled and no
client waits for generated prose before showing known facts.

## Delivery sequence and checks

These scenarios span the [consolidated delivery order](architecture/superagent.md#delivery-order-and-evidence-needed).
Read-only checks use prepared examples.
Tests that send input require the corresponding delivery capability.

| Slice | Demonstrate before expanding |
| --- | --- |
| Project records and manual links | Link two existing sessions to one outcome and a third to another. Rename a folder, change focus and archive one session. Project identity, evidence and counts survive. |
| Live project summaries | Run both examples above with all chats closed. Compare each live direction with the working header after opening the session. Answer the budget question on Mobile, delay the drafting turn and complete research. Verify the answer clears once, readiness never implies a queued action and the comparison survives. Include a project-only session and a stale note from a prior run. |
| Read-only project view and attention inbox | Drop the sole start notification while idle. Test [expiry and refresh](#synchronization-without-asking-the-assistant), [unsafe notes](#reuse-the-working-direction-from-the-chat) and a [restart without a report](#recovering-progress-without-opening-chat). Require zero additional model calls and transcript scans. |
| Conversation reuse | Try to reuse Acme's compacted chat for Beacon. Run the [isolation test](architecture/work-tracking.md#fit-with-kohaku-memory). Preserve compatible reuse within Acme. |
| Reply continuity | Show a structured card with Research then Drafting. Reverse live order, compact and restart. “The second one” still identifies Drafting. Repeat with prose only and require clarification. Answer the budget question on Mobile, then reply to the stale Desktop question. Verify no duplicate delivery. Revoke access and repeat without revealing the old answer. |
| Suggested routing | Replay the two-project conversation above without dispatch. Score source selection, action destination and delivery mode separately. Include similar names, corrections and multi-part requests. Require zero dispatches on status reads, ambiguous actions or stale controls. |
| Controlled delivery | Race direct and routed messages, replace a run just before steering, lose an acknowledgement and stop a queued predecessor. Verify exact admission, no repeated dispatch of the same action, no stale steer and no unintended restart. Distinguish independent messages from retries. |
| Dependent work | Answer first, then finish Research, and repeat in reverse order. Correct the budget while Drafting writes the introduction. Verify that Projects and the assistant agree on what is missing at each step. Require zero sends before confirmation and one attempt after confirmation. Repeat with changed inputs, cancellation and lost acknowledgements. |
| Multi-device and capacity | Sleep Mobile, hide Desktop, answer elsewhere, change permissions and reconnect with a single busy model slot. Verify the same authorized facts, cleared decisions, working Stop and no extra model request. |

The proposed first version uses explicit owner acceptance and confirmation
of routed actions. Keep suggestions useful even if automation never ships.
Evaluate opt-in routing against owner corrections and missed ambiguities.
Before expanding beyond the private owner, revisit audience separation,
evidence retention and cross-channel reply identity.
