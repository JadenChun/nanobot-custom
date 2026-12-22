# SuperAgent architecture for Kohaku

**Design draft v3 · 2026-12-13 · Reviewed against staging `a128d3ab7`**

Use this document for design decisions and implementation order. The linked
studies contain alternatives, code references and experiments. The
[A3 extension contract](a3/future-harness-extension.md) still governs
execution, permissions and subagents.

**Turning it off.** SuperAgent is the default gateway mode. The whole feature
sits behind `superagent.enabled` in `~/.kohaku/config.json`, which is on by
default; set it to `false` and restart the gateway to roll back. While it is off, the gateway builds no Projects store, tools, context
provider or dispatch runtime, the agent loop publishes the same run events as
before, and the WebUI shows its ordinary chat landing (the
`runtime_capabilities.superagent` flag tells clients which mode they are in).
Routed sends are a separate opt-in, one mode at a time, under
`superagent.dispatch.start`, `.steer` and `.next_turn`. Sessions already linked
to a project stay out of ordinary memory, Dream and search even when the work
store is off or unreadable: the store keeps `memory-excluded-sessions.json`
beside `work.db`, and the memory guard falls back to that file.

**Presentation retention.** The gateway sweeps delivered display cards after
startup recovery and every 24 hours. These are configurable defaults; both values
must be integers of at least 1, and changes require a gateway restart.
`autoArchiveSessionsDays` belongs to automatic archiving, described below:

```json
{
  "superagent": {
    "retention": {
      "deliveredPresentationsDays": 7,
      "cleanupIntervalHours": 24,
      "autoArchiveSessionsDays": 7
    }
  }
}
```

Cards older than the window can be deleted. Cards tied to open questions, held
outcomes, active dispatch claims, incomplete launches or unresolved suggestions
are kept regardless of age or display expiry. Unknown action bindings are kept
conservatively. The sweep never prunes operation receipts, memory-exclusion
markers/tombstones, dispatch or launch payloads, or routed receipts: replay still
verifies their original payload digests. No payload compaction is performed.

**Automatic archiving.** The same sweep archives finished project sessions, which
hides them on the Board and keeps their links and history. A session qualifies after
`autoArchiveSessionsDays` without activity (default 7; 0 turns this off), or once its
outcome was accepted or cancelled after its last activity. It is skipped while it runs,
after a failed or interrupted run, when its chat was reset, or while it has an open
question, approval, review, external wait, held outcome or dispatch. Restoring
a session or answering its question counts as activity. New activity brings an archived session back.

When a session is deleted, Projects asynchronously ends its assignments through
the usual retirement mutation, revokes the target artifacts with reason
`session_deleted`, and withdraws queued/held routed input through the existing
public withdrawal paths. Uncertain delivery remains for owner review. Memory
exclusions survive deletion. Maintenance stops with the gateway and is inactive
when SuperAgent is disabled; failures are logged without failing session deletion
or gateway startup. These sweeps reclaim logical card data, not database file
space or all historical Projects data.

**Give the user one main assistant and direct access to every working
session.** Add one work module to the gateway. The assistant and Projects
read the same work records and live session facts. Only the agent turns
interpret language. Existing runtime owners admit input and execute work.

**Review decision.** Design the read-only experiment first. Confirmed dispatch
and unattended work have separate proof requirements. In the initial design
Projects serves one private owner through Desktop and paired Mobile. External
channels, shared projects across users and automatic chains are out of scope.
The existing app continues to handle ordinary chats independently.

## The behavior to preserve

Imagine opening Projects with all four chats closed. These are sample facts.

| Project | What is happening | What needs you |
| --- | --- | --- |
| Acme proposal | Research collected three quotes and is checking support fees. Drafting finished scope and timeline. The cost section needs the comparison and a budget. | Choose the budget ceiling. |
| Kohaku | CSV export passed the small-file test and is testing 100,000 rows. The reconnect fix passed on the emulator and awaits a phone test. | Nothing. The device is unavailable. |

“How are both projects going?” reads these facts. “Use RM 25,000” in reply
to the Acme question still belongs to Drafting after a discussion about CSV.
The user can open Research directly to change the comparison. The overview
shows the resulting activity without routing that message through main chat.

## One new owner inside the gateway

```mermaid
flowchart TD
    A["Main assistant"] --> Q["Read project map"]
    U["Desktop and paired Mobile"] --> Q
    Q --> W["Work records"]
    Q --> R["Run state, live direction, approvals and last settled turn"]
    A -->|"Propose"| C["Gateway validates owner action"]
    U -->|"Answer or confirm"| C
    C -->|"Record decision or authorize one start"| W
    C -->|"Confirmed dispatch"| I["Session admission and receipt"]
    I -->|"Recheck routed action at release"| C
    U -->|"Direct input"| I
    I --> T["Ordinary working session"]
    T --> R
    T -. "Authorized report" .-> W
```

The gateway joins work records with current session facts. It validates
requested actions. The work module has no task runner, filesystem locks,
provider client or copy of the session queue. Four records describe the work.

| Record | Owns | Example |
| --- | --- | --- |
| Project | Stable identity, purpose, archive state and optional folder references | Acme can have no repository. |
| Outcome | Exactly one project, objective, criteria, disposition, hold, next action and revision | Finish the proposal. A hold suspends future dispatch. |
| Assignment | Dated link from one session origin to a project and optionally an outcome in that project, with a role and stable ID | Drafting owns the cost section. |
| WorkEntry | Attributed result or note, versioned decision, or question with a stable reply target and resolution | Comparison v2, the current budget and a request for owner input. |

An outcome is optional. Ordinary exploration may have no assignment at all.
A tracked outcome must have a project. A result can name a blocker, a next
step or a review need. A later entry can resolve it by reference. The
attention list combines unresolved entries with live approvals. The
[tracking policy](work-tracking.md#smallest-useful-records) specifies the
lifetimes. The runtime's sustained goal controls an individual session's
iterations. Creating an outcome never activates one.

Only explicit dispatch introduces a separate operational record,
`DispatchAttempt`. It records a single authorized send and its receipt for
recovery. It cannot schedule dependent work or become another input queue.

### How links are established

- Give each managed session one current assignment. A quick exploration can
  link directly to a project. Manual chats may remain unassigned. An outcome
  may have no session yet or several contributing sessions.
- Research and Drafting contribute to one proposal. CSV export and the
  reconnect fix can be accepted separately, so they are two outcomes.
  Count each once. A [shared folder](../../kohaku/context_repo/catalog.py#L19)
  suggests candidates and grants no authority.
- Create an outcome for an explicit tracking request, a handoff or a remaining
  commitment. A quick answer or a project decision can stand alone. Internal
  messages and retries cannot originate new commitments. See the
  [tracking criteria](work-tracking.md#when-does-a-conversation-become-tracked-work).
- When an assignment changes, end its link at a known turn boundary and retain
  history. Verify the [source origin](../../kohaku/session/source_store.py#L151)
  at linking and admission. It comprises store, session key, incarnation and
  generation. Resetting a session can advance the generation while preserving
  its key and incarnation. Ordinary writes can advance the revision within
  the same origin.

### What the main assistant may change directly

**2026-12-21 update.** The main assistant in the Kohaku conversation can
create, archive, or unarchive a project (and add an outcome when needed) when
the owner asks. It uses [`manage_projects`](../../kohaku/projects/home_management_tool.py).
These are records only: they start no session, send nothing and grant no folder
access. Archiving is reversible (`unarchive_project`) and hides finished or
unwanted projects from the active Board without deleting their history;
permanent deletion still requires owner purge confirmation. For future ideas
and backlog items, Kohaku Home writes **Board Notes** (`notes` tool) instead of
creating project outcomes, keeping Projects focused on active/linked sessions
and live progress.

- It refuses a second active project with the same name and points to the
  existing one. Archiving and unarchiving are idempotent (`already_archived` /
  `already_active`). Repeating an outcome request reuses an open outcome with
  the same objective. If an outcome fails after the project exists, the result
  names the project and the missing outcomes so a retry does not create it again.
- A project's folders later bound where sessions for it can be launched. The
  owner still confirms every launch, so folder choice is reviewed on that card.
- Starting, steering or queueing work in a session still goes through
  `propose_work_action` and owner confirmation, whatever the dispatch settings.
- Other sessions' history is read with the existing read-only tools
  (`memory_search`, `list_sessions`, `read_session`), for example to suggest
  projects from past work.

The Kohaku conversation feeds shared memory the same way an ordinary chat
does. It is eligible for normal rollout extraction, Dream consolidation and
`memory_search`. A request to "remember this" follows the same pipeline;
durable memory updates happen when Dream runs. Sessions linked to a project
stay excluded, and so does any session with an explicit exclusion
(`memory_exclusions` row or marker file), Home included. Until 2026-12-18 the
current Home conversation was excluded just for being Home. That rule is gone
from [`ProjectMemoryGuard.is_session_memory_eligible`](../../kohaku/projects/memory_guard.py).

Starting a new Kohaku conversation clears the Home key. The previous
conversation becomes an ordinary chat in the sidebar: it loses the Home
tools and its proposal cards. Projects and shared memory keep the long-lived
context.

### When to reuse a conversation

Changing a link leaves [history and summaries](../../kohaku/agent/loop.py#L8343)
in the conversation. The assistant proposes a destination. The gateway
checks the following rules for managed workers at linking and admission.

| Destination | Default |
| --- | --- |
| Same project and outcome | Reuse the session if its role, context, scope and current work remain compatible. Choose delivery mode separately. |
| Same project, new outcome | Check retained history, files, outstanding effects and permissions. Change the assignment at a turn boundary only when the context fits. Otherwise start fresh. |
| Different project, mixed or unknown history | Use a fresh conversation. Carry only explicitly shared, verified inputs. Never relabel Acme's conversation for Beacon because they share a folder. |
| Reset or replaced session | Require [explicit reconnection or replacement](#returning-to-a-project-after-several-weeks). |

Check known assignment history and scope, including earlier links for this
origin. If the assistant suspects a change of project, clarify before
reusing a worker. The gateway cannot infer topic changes from every direct
message. The owner can still open any authorized original chat. The main assistant
can discuss several projects. Its conversation is never copied wholesale
into a worker. A fresh session also needs [scoped memory and search](work-tracking.md#fit-with-kohaku-memory).

## Read the map

Every [session row](../superagent-projects-and-routing.md#what-a-project-should-tell-us)
answers three questions independently. A session can be writing the introduction
while the cost section waits for a decision.

| Question | Source | If unavailable |
| --- | --- | --- |
| What is running now? | Current run, active plan step or latest finished public progress note | Show “Running · direction unavailable” only if the run is confirmed. Otherwise mark activity unknown. |
| What changed and what comes next? | Dated result, evidence and next step on the assignment or outcome | Retain the previous result with its date. Mark an ended run without a report unconfirmed. |
| What needs me? | Open decisions, reviews, actionable failures and exact runtime approvals | Distinguish an external wait from a question the user can answer. |

Filter for the viewer and reply audience before grouping or counting. Include
unfinished outcomes with no live session. Preserve every visible direction
under its outcome. Open, accepted and cancelled describe the outcome only.
A successful turn cannot accept it. Show concrete results and remaining work
without inventing a percentage.

**First experiment.** [Reconnect hydration](../../kohaku/webui/session_projection.py#L112)
can report a live turn. The [list preview](../../kohaku/webui/session_list_index.py#L80)
excludes progress. Add an in-memory `RunDirectionTracker` at the gateway
event boundary. It observes finished public progress notes in streaming and
non-streaming turns, plus committed standalone and goal plans. Prefer the
current in-progress step, then a complete direction from the latest finished
note. One gateway formatter sanitizes the **whole** candidate before extracting
or shortening it. Preserve amounts and versions. Suppress commands, private
reasoning, partial text and raw tool output. If safety or meaning is uncertain,
return “Direction unavailable”.

Publish the same value to chat, Projects and assistant context. Use the
[existing chat selector](../../webui/src/components/thread/activity/working-focus.ts#L15)
for [reference cases and known exceptions](../superagent-projects-and-routing.md#reuse-the-working-direction-from-the-chat).
Bind activity to the full origin, turn and run. Check the
current assignment before displaying it. Ignore stale events, retire the
direction on settlement and show stopping until Stop is confirmed. Missing
in-memory state after restart means unknown pending reconciliation.

Read run status and pending approvals from existing owners. Preserve the
exact target of each approval, including child controls. Verify coverage
with the [closed-chat experiment](../superagent-projects-and-routing.md#reuse-the-working-direction-from-the-chat).
Neither a missing event nor an empty cache proves that nothing needs attention.

### How long to trust the overview

Every visible overview has a finite freshness deadline, **including an
all-idle page**. Refresh on [invalidation](../../kohaku/bus/queue.py#L122),
open, Desktop focus, Mobile wake, reconnect and access changes. Revalidate
visible facts periodically, faster for active work. Pause checks while hidden.
Expiry or disconnection marks observations stale and disables dependent
actions until refreshed. Evict revoked details. Apply the same freshness
rules to project totals and the assistant's [read of the map](../superagent-projects-and-routing.md#synchronization-without-asking-the-assistant).

### What survives a restart

The session owner exposes a bounded, durable record of the latest settled
turn for a linked assignment. Include the full origin, turn, run, source
order, settlement time and disposition. Bind it to the assignment in effect
at that turn. Reuse canonical settlement evidence or a verified projection
of it. Never derive this record from a disappearing live run or a bus event
alone. It contains no generated summary and creates no new work entity.

| Evidence available to Projects | What the user sees |
| --- | --- |
| Current run confirmed | Live activity alongside the last dated result, even if a prior report is missing. |
| Latest settlement and a matching report covering the turn | The result, its date, verification status and next step. Show failure or interruption separately if applicable. |
| Latest settlement verified, report lookup complete, no matching result | “Run ended · result unconfirmed” alongside the prior dated result. A late matching report can fill the gap. |
| Source, access or report coverage uncertain | Mark the affected fact unknown. Retain only independently authorized, dated results. |

Compare identities and source order within the original assignment. A
checkpoint, a newer timestamp or a report from an earlier run cannot prove
completion. [Recovery checks](../superagent-projects-and-routing.md#recovering-progress-without-opening-chat)
must work with every chat closed.

### How a working session reports progress

Observe execution state, effects and artifacts at their owners. For meaning
only the worker can supply, accept a [short report](../superagent-projects-and-routing.md#working-session-reporting-contract)
during its existing turn. The worker supplies the finding, permitted evidence
and next step. The gateway binds actor, assignment, run and operation identity.
This grants no power to create obligations, approve work or dispatch sessions.
A report may add a tool round. Never wake a model solely to fill a gap.
Use the original source tool execution ID to recover a committed report.
A newly generated call has a new ID and needs separate reconciliation.

### What the project remembers

Suppose the user reduces Acme's ceiling from RM 25,000 to RM 22,000 to reserve
money for support. Draft v3 already used the earlier amount. Record the new
decision against the prior revision and keep the stated reason. The result
names the inputs actually used. Projects can flag the cost section for review
and leave the support comparison alone. Missing evidence means the draft
needs checking.

“What applies now?” reads the current decision. “Why was the draft higher?”
follows its recorded inputs. Keep documents with their owners and recheck
access. [Memory and search](work-tracking.md#project-knowledge-over-time)
can locate evidence. Never substitute an old visible value for an inaccessible
or unverified current decision.

## Where the LLM runs

The main assistant interprets free text, answers questions and proposes a
target and operation. Working sessions reason about their assignments.
Both use the ordinary agent runtime. No classifier, polling agent or summary
model is required. The session manager handles persistence and lookup.

Reading Projects, recording a structured answer, checking receipts and
applying exact controls require zero model calls. Main chat can answer questions
and handle small requests inline. Propose a working session when work needs
continuity or independent context. A resumed worker may call the model. A [single turn](../../kohaku/agent/runner.py#L1071)
can make several provider requests. [Existing maintenance inference](../superagent-projects-and-routing.md#existing-inference-outside-those-roles)
retains its own policies. Measure latency under load before adding priority
at a constrained provider. Give interactive requests a turn between worker
rounds while preserving fairness and necessary maintenance. No gateway-wide
inference lock.

## Interpret and deliver a reply

### Minimum handoff contract

Give the main assistant two capabilities. It can look up relevant work and
request one action on a chosen target. A multipart message can produce
several actions. The [worked contract](../superagent-projects-and-routing.md#the-handoff-from-assistant-to-runtime)
defines what each party supplies.

1. **Resolve references.** The gateway binds an exact question or the ordered
   items on a delivered structured card to its message ID. “The second one”
   can survive a reordered dashboard. If only prose remains or a reference
   expired, ask which item. Never infer order from the model's input list.
   Background updates cannot redirect the conversation.
2. **Read the authorized map.** Supply bounded [turn-only context](../../kohaku/runtime_context.py#L156)
   with roles, objectives, current direction, pending needs and available
   actions. Look up omitted matches before inferring uniqueness. Keep the
   evidence source, destination and reply audience separate.
3. **Choose visibly.** The assistant proposes the operation below. Show the
   target and operation for owner confirmation before a routed send. The
   gateway validates identity, authority, assignment revision, inputs and
   capacity. It can reject a stale target but cannot detect every wrong
   choice among valid sessions.
4. **Admit once.** Direct and routed messages share the destination's normal
   ordering and [execution owner](../../kohaku/session/execution_owner.py).
   Bind each action to its original actor, request, payload, mode, target
   and audience. Report only what the destination has confirmed.

| Intent | Proposed action |
| --- | --- |
| “How is export going?” | Read. No dispatch. |
| “Finish the proposal” with one eligible idle Drafting assignment | Continue that session. With two plausible proposals, ask which one. |
| “Include subscriptions too” while Research is comparing prices | Steer that exact turn and run if supported. If it ends first, refresh. Never convert a failed steer into a later turn automatically. |
| “Use the comparison in the draft” | Research supplies the result. Drafting owns the next step. Show the step as ready when its inputs are available. Offer a later turn if busy. |
| “Start a separate review” | Create a normal session for independent context. A busy session alone does not justify another. Recover allocation by launch request before retrying. |
| Stop or approve a specific action | Use [existing controls](../../kohaku/agent/run_control.py#L29) with the exact target. A generic “yes” cannot approve an unrelated action. |

### One answer through three entry points

| Where the user answers the budget question | What happens |
| --- | --- |
| Main chat | Interpret the reply and show the proposed answer against the exact question. A structured confirmation can commit it without another main turn. |
| Question in Projects or a linked chat | Both use the same owner action. Check the question ID and open revision, record the decision and close the question in one transaction. |
| Ordinary free text in Drafting | The input already reached Drafting. Mark intervening activity for review. Never forward it back or infer that a particular question was answered. |

A worker can suggest a resolution citing the original direct user event.
The event proves attribution. The owner confirms its meaning. If an answer
races with direct input, show the conflict before sending more work. Recheck
committed input at action time even if a notification was missed. A different
second answer is a possible correction. One resolved question cannot guarantee
one model turn across independent messages. See [direct input and recovery](../superagent-projects-and-routing.md#direct-input-and-question-resolution).

### Returning to a project after several weeks

Reuse a compatible open assignment after eviction or compaction. Recheck
current files and decisions. Sidebar archive changes visibility. A hold
blocks future dispatch. Stopping the main turn leaves independent sessions
intact. Stopping a worker targets its run and ordinary helper subtree.
Reconcile interrupted effects before an explicit continuation. Cancelling
an outcome prevents future work. Reopening requires clear intent.

After an intentional reset, offer **Reconnect this chat**. Verify the new
origin, retire the old link and create a fresh assignment to the same work.
Keep old results attributed to their source. For deletion or unusable history,
hold affected actions and offer an authorized [replacement](../superagent-projects-and-routing.md#resuming-and-replacing-a-working-session).
Neither path transfers pending input, approvals or file grants.

## Coordination between working sessions

**A next step can be ready without being queued.** Drafting can write the
introduction while the cost section needs a finished comparison and budget.
Record the unmet requirements on the step as references to the expected
result and question. Compute readiness from current facts in either arrival
order. No model waits, schedules work or polls the other session.

| What the user sees | What it means |
| --- | --- |
| Budget saved · waiting for comparison | The decision is recorded. An interim file is insufficient. |
| Ready to draft costs · comparison v2 and RM 25,000 | Both inputs are available. Offer a specific action. No send has occurred. |
| Send pending | The owner confirmed the action. Submission has not started. |
| Delivery unconfirmed | Submission may have begun. Reconcile this attempt before trying again. |
| Queued after the introduction | The destination durably accepted a later turn. The current run received no guidance. |
| Start authorized · awaiting confirmation from Drafting | The work module committed permission for this attempt. Execution is still unconfirmed. |
| Writing the cost section | The new run reports that direction. |
| Draft ready for review | A result identifies the draft and inputs used. The owner decides whether to accept it. |

The first dispatch version tells the user up front when continuation will
need confirmation. Keep the longer-term goal of **explicitly authorized
automatic follow-through**. Before enabling it, prove revocable authorization
for a named step, bounded execution, fresh inputs, cancellation and recovery.
Readiness alone can never authorize work.

If the budget changes before [start authorization](#when-a-correction-races-a-start),
invalidate the old proposal or hold the queued request at its owner. Later
changes require reconciliation. Never substitute the new value silently.
If direct work already finished the section, retire the suggestion on evidence.
If uncertain, reconcile. See the [worked handoff](../superagent-projects-and-routing.md#coordinating-independent-sessions).

**Evidence without a repository.** Offer explicit sharing of one verified,
read-only snapshot with the named assignment. Recheck access and digest on
read. Linking or reporting alone cannot share private files. Keep linked
work out of global memory extraction until its scope is verified. Account
for visible main-chat answers and search separately in the
[memory policy](work-tracking.md#fit-with-kohaku-memory).

**Shared edits.** Warn about overlapping work and offer [explicit worktrees](../superagent-projects-and-routing.md#two-coding-sessions-in-one-checkout).
Keep hard execution ownership per session. A warning cannot isolate writes.
Do not automatically launch overlapping edits where isolation is unproven.
Account for helpers, background processes and shared resources.

An idle project link does not reserve a folder, even when the Board hides the session.
The gateway checks current work before it creates a session and again before it delivers the instruction.
A paused approval alone does not reserve the folder. The gateway still checks queued work, helpers and background processes.

If another session can write to the same folder or Git checkout, Home shows a warning.
Select **Retry** to check again after the other work stops.
Select **Start anyway** to accept the reported overlap for this proposal.
If Kohaku cannot verify a writer or folder, it withholds this option.
Kohaku cannot detect all edits from other applications.

## Failure boundary to prove first

Track one confirmed action with its caller-scoped identity, authorized payload
reference and digest, destination origin, assignment revision, mode, input
versions and receipt. Keep the original actor and reply destination. A changed
payload under the same identity is a conflict. Never treat missing evidence
as permission to retry.

- **Start** goes to an eligible idle session. Recheck if it becomes busy.
- **Steer** targets the exact live turn and run. A rejected steer cannot
  silently become a later turn. [A false return](../superagent-projects-and-routing.md#what-the-steering-checks-establish)
  can leave a pending write. Consumption still cannot prove a completed effect.
- **Next turn** needs a distinct, durable admission path at the session owner.
  Request start authorization only after the predecessor settles. Stop,
  replacement, changed inputs or unknown effects hold the dependent step.

The gateway can withdraw an unclaimed attempt. Once submission begins,
reconcile at the destination. Only the session owner orders direct and
routed input. Preserve one receipt per action and distinguish admission
from execution and external effects. The [interruption matrix](../superagent-projects-and-routing.md#delivery-recovery-across-stores)
describes the missing evidence. If tracking fails, expose the gap and
suspend coordinated sends. Preserve ordinary chat and targeted Stop.

### When a correction races a start

**One short work transaction orders a correction against permission to
start.** The session owner orders direct and routed input. When ready to
start a turn or release a steer to its exact run, it verifies the destination,
intervening direct input, predecessor and live authority. While retaining
that position in session order, it asks the gateway to authorize the
original attempt. Queuing alone never obtains this permission. The gateway
supplies this check only for routed actions. Direct chat and Stop have no
dependency on the work store.

The work module checks the confirmed step, assignment, holds, cancellation
and relevant input revisions, then conditionally records authorization on
that attempt in the same transaction. Corrections use the same writer and
identify any affected authorizations as part of the change. A failed check
or timeout leaves the instruction held. No work transaction waits for the
session, model or tools.

- **RM 22,000 commits first.** The RM 25,000 attempt cannot proceed. Show
  the changed input and require a fresh confirmation.
- **Authorization commits first.** The old input may be in flight. Flag the
  affected step for review. Ask the destination to hold it if still possible.
  Only its receipt can establish whether the worker actually started or
  consumed guidance. Live permissions, Stop and tool approvals still apply.
- **Acknowledgement lost.** Reconcile the same attempt with the session
  owner. Permission alone proves neither execution nor a safe retry. Hold
  ambiguous work, including after restart.

This orders decisions inside the work store. The destination still owns
durable consumption and effects. [Race and crash tests](../superagent-projects-and-routing.md#delivery-recovery-across-stores)
must establish both sides before enabling each mode.

## Delivery order and evidence needed

The [implementation plan](superagent-implementation-plan.md#overview-of-all-five-increments)
maps these five increments to 15 work packages. Begin with the read-only
experiment. Later packages depend on the preceding evidence. None has passed end to end.
“Read-only” describes Projects. It cannot write work, trigger a turn or
repair a session. The session owner may need to expose settlement evidence
as part of normal turn persistence. Proving that path belongs in increment 1.

| Increment | Required evidence before expanding |
| --- | --- |
| 1. Read existing sessions | Run the [closed-chat checks](../superagent-projects-and-routing.md#reuse-the-working-direction-from-the-chat) for all four examples. Lose the only start notification on an idle page, test unsafe text and restart after an unreported turn. Compare Desktop, paired Mobile and chat. Remove fixtures. Require zero additional model calls or transcript scans for reads. |
| 2. Record work | Commit attributed reports and decisions. Race a direct reply against Mobile, recover a tool write after a crash, correct the budget, share a version without a repo and reconnect a reset chat. Test history isolation across projects before and after compaction. |
| 3. Suggest routes | Replay the [two-project conversation](../superagent-projects-and-routing.md#follow-one-conversation-across-the-two-projects) without dispatch. Measure wrong targets, unnecessary launches, clarification, worker reporting costs and main-chat latency with one busy model slot. |
| 4. Confirm one action | Prove start, steer and next-turn admission independently against real session storage. Race corrections on both sides of authorization, interleave direct input and interrupt acknowledgements. No stale authorization, duplicate effect or unintended steer. |
| 5. Create and replace sessions | Recover one launch after lost acknowledgement, race replacements and test overlap warnings and isolation. Preserve direct access and ordinary subagent behavior. Evaluate opt-in automation separately. |

Before Mobile exposure, align the [operation contract](../../kohaku/remote/contracts/operations-v1.json),
[edge allowlist](../../kohaku/remote/edge.py) and [handlers](../../kohaku/remote/operations.py).
Set finite admission limits from measured workloads. Keep provider capacity,
subagent limits and pending work separate. Define retention and deletion
before storing personal evidence.

## Supporting research

- [Original direction and DeepSeek study](../superagent-research-and-session-direction.md)
- [Orca Bots and T3 Code source comparison](../superagent-orca-t3code.md)
- [Tracking policy and storage experiments](work-tracking.md)
- [Detailed examples, context selection and routing scenarios](../superagent-projects-and-routing.md)
