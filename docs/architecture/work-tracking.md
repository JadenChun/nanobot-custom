# What Kohaku needs to remember about work

Architecture research · Updated 2026-12-13 · Proposed direction for discussion

The [consolidated SuperAgent architecture](superagent.md) sets the proposed
boundaries and delivery order. This note explains the tracking criteria and experiments.

**Keep enough information to resume work after every session has closed.**
For each project, Kohaku should be able to explain the intended outcomes, the
last confirmed changes, what remains and who needs to act. The assistant and
clients can read those facts even when the model is offline.

This narrows the initial implementation described in the
[project and routing draft](../superagent-projects-and-routing.md). It preserves
the [A3 session boundaries](a3/future-harness-extension.md). No runtime or
storage change has been made.

## What the user means by status

Start with the [proposal and software examples](../superagent-projects-and-routing.md#what-a-project-should-tell-us).
The main question is “What is each session working on, how far has it got,
and what needs me?” Show the session's live working direction alongside its
last confirmed result and next step. Keep open, accepted and cancelled for
the longer-lived commitment. Those labels alone cannot answer this question.

A project can have sessions before anyone defines a task. Use one session
link with a single target, either the project itself or a tracked outcome
within it. When research becomes a deliverable in the same project, check
[context compatibility](superagent.md#when-to-reuse-a-conversation) before
keeping the session. Change the link at a known turn boundary. Preserve
previous results and count the session once. Resolve in-flight events against
their original link. A folder switch cannot move work between projects.

The overview combines current activity with durable results, including work
that has paused or finished. Rebuild it from authorized facts. Avoid maintaining
a second project status that can drift from the sessions. A manually recorded
health assessment can add context, with its own author and date.

The session owner establishes [which turn settled](superagent.md#what-survives-a-restart).
The work module establishes what that turn reported. Match results by the
original assignment, full source origin, turn and run. A recorded finding
can describe partial progress. Only a result explicitly covering the turn's
work can resolve a missing final report. Keep reported claims distinct from
verified results and owner acceptance.

The [main assistant uses that same map](../superagent-projects-and-routing.md#how-the-main-assistant-uses-the-project-map).
Keep two things separate. The original message tells us which question the
user saw. The live project records tell us whether the question still needs
an answer and which session owns it now. A status query reads those records.
A decision can be saved without contacting a session. Dispatch requires a
separately confirmed action.

## Compare three designs

| Design | Two sessions on one outcome | All sessions archived | Maintenance cost |
| --- | --- | --- | --- |
| Group conversations by folder and derive progress | Requires guessing which work overlaps | Depends on retaining and interpreting history | Small initial change. Each new client and router needs the same inference rules. |
| Keep work records and link sessions | Both reference one outcome | Outcome and decisions remain readable | One new owner for work facts. Existing owners still answer execution questions. |
| Put sessions, scheduling, dependencies and project state behind a workflow engine | Can model explicit parallel steps | Durable if workflows capture all decisions | Requires defining workflow versions, replay, cancellation and migration alongside existing runtime owners. |

Choose the middle design. Its main cost is keeping links and reports trustworthy.
A missing report must appear as a gap. Inferring completion would hide that gap.
Reconsider a workflow engine if users need unattended, multi-stage execution with
durable dependencies and compensation across independent systems.

## What the research changes

- [Linear projects](https://linear.app/docs/projects) group issues around an
  outcome across teams. [Project updates](https://linear.app/docs/initiative-and-project-updates)
  carry a dated health assessment. For Kohaku, a long-lived project can contain
  several releases. Keep a stated assessment with author, time and rationale.
  A blocked optional investigation alone cannot establish that a release is at risk.
- [GitHub's linked issues and pull requests](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/linking-a-pull-request-to-an-issue)
  connect an outstanding request to the change that addresses it. A merge into
  the default branch can close a linked issue. The useful principle for Kohaku
  is to state which evidence satisfies which request. A successful session
  turn by itself says nothing about whether the user got the requested result.
- [Getting Things Done](https://store.gettingthingsdone.com/wp-content/uploads/2025/04/GTD_Paper_Organizers_SAMPLE.pdf#page=7)
  distinguishes a desired outcome from the next concrete action. This lets
  Kohaku hand work to a fresh session without carrying over an entire old plan.
- [Orca and T3 Code](../superagent-orca-t3code.md) inform how an assistant
  finds and contacts workers. Their dispatch mechanisms can be added after
  people can track and link work manually.
- Microsoft's [CQRS guidance](https://learn.microsoft.com/en-us/azure/architecture/patterns/cqrs)
  allows reads and writes to share a database. Its [event sourcing guidance](https://learn.microsoft.com/en-us/azure/architecture/patterns/event-sourcing)
  identifies costs in replay, schema evolution and concurrency. Start with current
  records and a short history of meaningful changes in the same transaction.
  A dashboard query should require no event replay.

## When does a conversation become tracked work?

Ask **what will someone still owe the user after this exchange?** Track a
requested outcome if the user explicitly wants it tracked, it needs a handoff
or it remains outstanding. Ordinary questions, brainstorming and internal plan
steps stay in the conversation by default. A useful fact can outlive the turn
without creating an open obligation.

| Example | Durable effect |
| --- | --- |
| “Could we support Windows?” | Discuss the idea. Leave work unchanged. |
| “Remember that I prefer short replies.” | Use the existing [memory policy](../memory.md). No project task. |
| “We've decided to support Windows for this release.” | Record a project decision if authorized. Do not infer an implementation request. |
| “Fix this typo” and the edit succeeds immediately | Retain the ordinary session result. If this satisfies existing tracked work, attach the evidence there. |
| “Fix this typo” but the user must supply the missing file | Preserve the accepted request and the specific dependency if the fix is still owed. |
| “Keep track of the mobile regression but leave it for later.” | Record an open, held outcome. No session launch. |

Use one test for splitting work. **Could the user accept, defer or cancel this
outcome independently?** If so, it can merit a separate record. A new session,
repository or assignee alone does not change the answer.

| Conversation in the same project | What Kohaku retains |
| --- | --- |
| “Why does startup take so long?” answered immediately | No outstanding commitment. |
| “Investigate and come back with a benchmark tomorrow.” | One outcome with a reporting obligation. Record delivery separately from measuring. Only promise a timed return if scheduling succeeds. |
| “Include Windows in that comparison.” | Amend the evidence required for the same outcome. A second session can supply it. |
| “Also fix the sidebar width.” | An independent outcome that can be accepted on its own. |
| “Skip Windows for this report.” | Record the scope decision. A late Windows result cannot restore that requirement. |

This policy describes what deserves a record. It grants no permission to run
tools, schedule work or reopen a closed assignment.

### Who can create an obligation?

Kohaku's [input role](../../kohaku/bus/events.py#L136) controls how a message
enters a conversation. [Session messages](../../kohaku/agent/tools/session_messages.py#L335),
[reply timeouts](../../kohaku/agent/tools/session_messages.py#L432) and
[subagent assignments](../../kohaku/agent/loop.py#L1741) can all carry the user
role. A listener that treats every such message as a fresh request could turn
one instruction into several obligations.

Use the existing turn to interpret intent. The assistant can propose a work
change alongside its normal response. The gateway checks the following before
writing. This needs no extra classifier call on every chat message.

1. **Origin.** Require an authorized initiating request and its stable identity
   for automatic creation. Derive them from trusted admission context. Text,
   role, sender labels and arbitrary metadata alone are insufficient. Where
   origin cannot be established, keep automatic creation off for that path.
2. **Continuity.** A routed copy keeps the original work reference. Workers,
   process completions and scheduled runs can contribute evidence to their
   authorized assignment. A timeout is a delivery fact. None independently
   creates a commitment. A newly discovered issue can be reported for a decision.
3. **Uniqueness.** Save the accepted mapping from the original request to its
   outcomes. One request can create several. On a retry, return that mapping
   before interpreting text again. A [joined input](../../kohaku/agent/loop.py#L7190)
   can refer to a past admission. Check the work write separately. If its
   outcome is uncertain, reconcile before creating or dispatching more work.
4. **Scope.** A direct user follow-up may narrow the objective, add evidence
   requirements or introduce independent work. Apply changes against the
   current revision. Ask only when the ambiguity changes what will be done.
   A worker report cannot expand the user's request.

For a known handoff or explicit tracking request, persist the outcome before
promising follow-up. For work expected to finish inline, check for remaining
obligations at a pause or before the final response. If the turn crashes before
that check, use existing session recovery and flag the gap on resume. A failed
write must never produce a claim that Kohaku will remember or resume the work.
An open record alone cannot activate a [sustained session goal](../../kohaku/agent/loop.py#L4886).

### Check the policy before automating it

Replay the same words, “Check Windows too”, in four contexts. With an explicit
reply to the benchmark request, amend its scope. As a forwarded assignment,
keep the existing association. As quoted text in a document, make no change.
With two equally plausible active projects, clarify before writing. A repeated
delivery of the first input must leave exactly one amendment.

For an initial evaluation, compare proposed changes with human-labeled outcomes
without persisting proposals as work. Count unwanted records, missed obligations,
wrong associations and duplicate writes separately. Include examples where a
completed task is merely mentioned and where a direct session edit supersedes
an earlier instruction. Require zero writes from untrusted origins or retries
in these cases before enabling automatic creation.

### Keep the record useful with minimal upkeep

1. **At acceptance**, retain the user's objective and what would count as done.
   Leave unresolved details explicit. Assign a stable identity once so a retry,
   handoff or session replacement can refer to the same work.
2. **During execution**, record only changes that affect a future decision or
   handoff. Examples include new evidence, a changed requirement, a blocker or
   a request for input. The session keeps its detailed plan and tool history.
   Workers can submit these updates as part of their existing turns.
3. **At a pause**, retain the next useful action, who can take it, or what
   event would unblock it. If the session ends without a report, keep the last
   confirmed facts and mark the next step unknown. A missing report alone is
   insufficient reason to ask the user for help.
4. **At completion**, check evidence against the current scope. A benchmark is
   sufficient for “measure startup” and insufficient for “reduce startup below
   two seconds”. Show the evidence to the owner for explicit
   acceptance. Defer automatic acceptance even for measurable criteria.
5. **On return**, retrieve open commitments, unresolved decisions and relevant
   recent results within the authorized project. Derive the project summary
   from those records. A new session should be able to say what it will do
   next and why before loading any detailed history.

There is no board order, mandatory sequence of stages or manual status ritual
in this policy. Keep just one disposition per outcome initially (open, accepted
or cancelled). Derive waiting, review needs and activity from their own facts.
An open question and an active run can coexist. No project percentage is
meaningful until someone defines a finite scope.

**Test the method without a UI.** Replay the conversation above, duplicate the
benchmark request with the same input ID, replace the profiling session and
deliver an old Windows result. Expect two outcomes, one current benchmark
scope and no duplicated obligation. After the report is delivered and its
criteria are met, only the sidebar fix remains open. Verify this with a fresh
reader using work records and permitted evidence, without model inference or
transcript access.

## One new owner

Keep a small work module in the gateway process. Its inputs are typed operations
such as record progress, link a session, ask a question, resolve a question and
accept an outcome. The user interface and assistant tools call the same operations.
The module needs no knowledge of prompts, provider APIs or WebSocket payloads.

| Question | Authoritative answer |
| --- | --- |
| What are we trying to achieve, what changed and what needs a decision? | Work records, including attributed reports and acceptance criteria |
| Which conversation is responsible for validation? | A role on a session link, checked against the current session identity |
| What ran, was admitted, failed or still needs approval? | Existing session, run, approval and process owners |
| What can this actor see or change? | Existing access checks at each owner, including evidence access |
| What should I see on the project page? | A filtered query combining the above, with freshness on live activity |

Keep dependency direction simple. A gateway handler can read the work module
and request permitted runtime facts for visible links. The session manager
does not import project policy. A normal chat without a link continues to
work if work storage is unavailable. Surface failed progress writes explicitly.
Never block Stop behind a dashboard query.

### Smallest useful records

- **Project** has a stable ID, purpose and optional resource references. Folder
  selection stays with [workspace scope](../architecture.md#agent-owned-state-vs-effective-project-context).
- **Outcome** (work item) has exactly one owning project, an objective,
  criteria, disposition, hold, next action and revision. Count it once.
  If ownership is unclear, leave the chat unassigned and clarify before
  recording the outcome. A sustained goal is a separate session control.
- **Assignment** (session link) records the project, optional outcome in that
  project, [source origin](../../kohaku/session/source_store.py#L151) (store,
  session key, incarnation and generation), role and active dates. Preserve
  historical links when reconnecting or replacing a chat.
- **WorkEntry** (update) records author, source reference, time, scope and
  evidence. Results and notes are immutable. They can describe a finding,
  blocker, next step, required inputs or review need. Reference an earlier
  entry when correcting or resolving it. Decisions have a stable subject,
  current authorized value, revision and optional rationale. A question is
  open, awaiting confirmation or resolved by a named decision. Runtime
  approvals remain with their existing owner.

The next action on an outcome references the relevant entry. A proposed
step has a stable identity within that entry's history. Revising the
instruction, target or required inputs supersedes that step revision.
Independent contributions can coexist. A new note about the introduction
does not invalidate the cost step. Derive readiness from current entries.
No work entry enqueues a turn.
A separate dispatch attempt records only an authorized send when that
capability is introduced. See [delivery recovery](../superagent-projects-and-routing.md#delivery-recovery-across-stores).

These are logical concepts. A separate service, repository interface and event
type for each would add little value. Add milestones when users need a scoped
denominator. Until then show counts and recent changes. Keep a dated summary
for important decisions so losing access to a transcript does not erase the
decision. Only retain summaries authorized for the project audience. Recheck
linked evidence on every read and honor deletion and revocation.

## Project knowledge over time

The [Acme example](superagent.md#what-the-project-remembers) needs three
answers months later. What applies now? Why was it chosen? What did the
worker actually use? Keep the answers in the same work records that drive
the project overview. A folder, chat transcript or generated summary alone
cannot reliably distinguish these questions.

### What belongs where

| Information | Owner | When to read it |
| --- | --- | --- |
| “Use RM 22,000 for Acme to reserve money for support.” | Authorized project decision, or a decision scoped to one outcome if stated | Current constraint for the affected work. Read the reason and earlier revisions on request. |
| “Vendor A excludes support.” | Attributed Research finding with the quote version, date and applicable terms | Use for that comparison. Recheck if the quote changes or expires. |
| Proposal v3 and the cost section's inputs | Actual document with its existing owner. The reported result links to the version and inputs used. | Inspect the affected section on review or edit. A link alone cannot prove that the agent used the input. |
| “Testing 100,000 rows.” | Active run | Live direction only. Keep a dated test result separately when available. |
| “Prefer concise proposals.” | Workspace memory if the preference is general. A project decision if limited to Acme. | Apply only within the stated scope. An explicit request for Acme says nothing about Beacon. |

Use the [decision record practice](https://learn.microsoft.com/en-us/azure/well-architected/architect-role/architecture-decision-record)
of retaining a short rationale and distinguishing proposed, accepted and
superseded decisions. The [W3C provenance model](https://www.w3.org/TR/prov-dm/#term-revision)
also distinguishes revising a source from deriving a different result from
it. Here the new ceiling replaces the earlier ceiling. The draft used the
earlier ceiling. Those two links explain the discrepancy without a general
graph or a document for every decision.

### How a correction works

Capture the original decision during the exchange where it matters. A
structured budget answer already identifies its question. For free text,
the main assistant or the directly addressed worker can propose the update
in its normal turn. Cite the original user event. Require owner confirmation
before resolving the question. See [direct input](../superagent-projects-and-routing.md#direct-input-and-question-resolution).
A research note saying “the client might accept RM 22,000” remains a finding.
It cannot set the budget.

1. **Identify the subject.** A reply to the budget question already names
   the decision. Reuse that stable reference as it changes. An unrelated
   outcome can have a different budget. If “lower it” could mean the overall
   ceiling or a line item, identify which one before writing. Avoid matching
   solely by title or asking the model to invent database keys.
2. **Record the change once.** The authorized user can correct the decision
   through the main chat, a linked session or a structured answer. Check the
   current revision, preserve the previous value and record who changed it,
   when, a reference to the request and any stated reason. Leave absent reasons
   unknown. A suggestion stays attributed to its author. A conflicting edit
   from a stale device needs reconciliation.
3. **Find affected work.** Compare the decision revision to the input versions
   recorded on proposed steps, accepted later turns and results. Refresh
   outdated suggestions and hold stale inputs at the execution owner. Mark
   the cost section prepared under the earlier decision for review. Preserve
   the old draft and any prior acceptance as historical
   facts. Leave the independent support comparison alone. Without recorded
   inputs, say the draft needs checking and avoid claiming which value it used.
4. **Show the next useful action.** Both surfaces can say “Budget reduced to
   RM 22,000. Draft v3 uses RM 25,000. Review costs.” A correction alone
   grants no permission to rewrite or publish. A separately authorized revision
   can target Drafting. Clear the review only when a replacement result covers
   the new inputs or an authorized reviewer resolves it.

If Drafting is already running, a saved correction does not prove the worker
saw it. Use the [normal routing rules](superagent.md#interpret-and-deliver-a-reply)
for an explicit request to change the active step. Check the input revisions
again when recording results. A late draft based on RM 25,000 stays visible
with a review flag even if it arrives after the correction. Where a pending
publication depends on that decision, recheck before dispatch. Reconcile
any effect already in flight separately.

Facts have different lifetimes. A confirmed budget can remain current for
months. A vendor price may have an explicit expiry. A passing reconnect test
applies to a particular build and device. Recheck those conditions when
reading or acting. Avoid a blanket age cutoff or periodic model refresh.
When two findings disagree, show the discrepancy and the sources available
to the viewer. Only a verified resolution can settle it.

### Fit with Kohaku memory

- [Session history and pending summaries](../../kohaku/agent/loop.py#L8343)
  survive assignment changes. Treat unknown or mixed prior project scope
  as incompatible for managed reuse. Changing the folder, unlinking a chat
  or compacting history cannot remove that constraint. For another project,
  begin with a fresh worker and pass only selected, permitted facts.
- The [prompt builder](../../kohaku/agent/context.py#L413) can include agent
  memory and repository memory in a session snapshot. The [cache test](../../tests/context/test_wp3_prompt_compiler.py#L111)
  illustrates how a changed memory file can leave an existing snapshot intact.
  The [repository catalog](../../kohaku/context_repo/catalog.py#L19) links
  folders to knowledge repositories. A shared folder need not imply shared
  decisions. Keep current project decisions out of the cached prompt template.
- [Memory search](../../kohaku/context/memory_pipeline.py#L406) collects
  permitted sources by category. Its [query](../../kohaku/context/memory_pipeline.py#L478)
  ranks text matches with [SQLite FTS5](https://www.sqlite.org/fts5.html#the_bm25_function).
  Use it for discovery within the caller's permitted scope. It has no
  SuperAgent project selector. For scoped evidence, start with the selected
  project's permitted references and read through their owners. Never send
  broad results to a worker and rely on it to discard other projects.
- For a normal turn, supply the selected objective, relevant current decisions,
  remaining step and evidence references as bounded [turn-only context](../../kohaku/runtime_context.py#L156).
  Encode quoted material as data. Return exact versions through the same
  work lookup when needed. For a historical question, label earlier values
  explicitly. If a necessary fact does not fit, fetch it before acting.
  Opening Projects or resolving an exact reference requires no inference.
- Resolve the current revision within the work owner and filter for the
  authorized audience before returning anything. If the current value is
  inaccessible, never promote an older visible answer. Expose no hidden
  titles, counts or reasons. Independently authorized decisions may remain
  readable when the supporting document is unavailable. Recheck authorization
  before attaching evidence or passing a finding to another session.
- Turn-only metadata limits replay. It cannot prevent a visible answer from
  repeating a fact. [Rollout capture](../../kohaku/context/memory_pipeline.py#L185)
  can include visible user and assistant text, and the [existing background
  path](../../kohaku/agent/loop.py#L1286) can send eligible text for extraction.
  For the initial private-owner design, exclude linked session content from
  global extraction and Dream. Check eligibility both when scheduling and
  when processing a rollout. Preserve the exclusion for historical linked
  material after unlinking. A project tag alone cannot enforce isolation.
  Test direct session search, visible main-chat answers, cached prompts,
  pending rollouts and existing summaries separately. A new exclusion cannot
  retract prior copies. Before enabling sharing or promising isolation, define
  how to scope or exclude those paths and honor revocation and deletion.

**Isolation test.** Put a distinctive private phrase in Acme's visible chat,
then compact, unlink and request a Beacon draft in the same folder. Inspect
the actual worker prompt, summaries, available search results and attachments.
Repeat with the phrase quoted in main chat and a pending memory extraction.
Require no implicit carryover. Explicitly share one comparison version and
verify that only its approved content crosses. Revoke the reference and
verify future reads fail. If scope cannot be enforced, hold the handoff.

### Isolated knowledge checks, 2026-12-13

A temporary FTS5 index contained an old Acme budget, a Beacon template
mentioning Acme and “Reduce the ceiling to RM 22,000 to leave room for
support.” Matching both “Acme” and “budget” returned the first two and missed
the correction. This illustrates a limit of word matching on synthetic text.

A separate work query in the same SQLite sketch followed a current revision
per project and decision. After 10,000 unrelated updates and reopening the
database, Acme returned RM 22,000, its prior revision returned RM 25,000 and
Beacon returned RM 40,000. A stale correction failed. Only Acme's cost draft
referenced the outdated budget. Hiding the current revision yielded no current
answer. The experiment used supplied references and visibility flags. It did
not evaluate model selection or real permissions.

The real runtime context helpers removed the project block from both public
and model history projections for text and multipart inputs. Mixed retention
kept the separate compact block. A visible assistant answer repeating the
budget survived both projections. Full persistence and extraction still need
an end-to-end check.

## Trace one change end to end

Suppose two sessions investigate startup time. Profiling reports 2.4 seconds.
Validation is still running. The user has yet to choose a target.

1. Profiling submits a measurement with work ID, assignment, update ID,
   expected revision and evidence. The gateway checks the caller and link.
2. Commit the report and work revision together. Return the original receipt
   for an identical retry. Reject conflicting reuse of an update ID. If another
   session changed the record, reread before applying a state change. Independent
   observations can coexist.
3. Notify visible clients that the project changed. A query shows the measurement,
   the open question and validation activity. The measurement establishes a
   baseline. Acceptance still requires the agreed test against a target.
4. The user answers on Mobile. Resolve that question once. A stale Desktop
   answer receives the current decision. An explicit send to a
   running session requires its own confirmation and admission receipt.
5. Archive both chats in the sidebar. The decision, measurement and current
   assignments remain. If the user later ends both assignments, a fresh main
   conversation can still explain the work and propose a
   [successor](../superagent-projects-and-routing.md#replacing-just-the-drafting-session).

## Keep synchronization small

[Kohaku's bus](../../kohaku/bus/queue.py#L122) awaits local subscribers and logs
handler failures. Keep callbacks cheap. Use notifications to invalidate visible
data. Read a fresh authorized snapshot on first open, focus, wake, reconnect and
a bounded periodic refresh while visible, even for an idle page. Follow the
[freshness rules](../superagent-projects-and-routing.md#synchronization-without-asking-the-assistant)
for missed events, elapsed deadlines and superseded responses.

Read the work page first. Enrich only visible links using
[verified browse metadata](../../kohaku/session/manager.py#L3564), settlement and
[live run state](../../kohaku/agent/run_control.py#L186). A work revision cannot
order independent run events. Mark unavailable activity unknown. Never scan a
transcript to open Projects. If the request cost becomes significant, measure
batching before maintaining a second persistent view.

A local SQLite file is a candidate for work data. Kohaku already uses SQLite
for [process completion](../../kohaku/process_completion.py). Keep separate
ownership and short transactions given SQLite's [single writer](https://www.sqlite.org/lang_transaction.html).
A work commit cannot atomically submit a session turn. For every confirmed
send, [order permission to start](superagent.md#when-a-correction-races-a-start)
against corrections in the work store. Record that permission once on the
attempt for the confirmed step revision. Preserve the destination's receipt
separately. [Input attempt evidence](../../kohaku/session/input_attempt.py)
is positive-only. Missing evidence cannot authorize another send.

## Small experiment and remaining tests

A temporary SQLite 3.55.0 database with two connections modeled two work items,
one accepted. The open item had two session links and the accepted item had one.
Counting the joined rows produced **1/3**. Counting work items produced **1/2**.
A forced exception between the state write and history insert rolled back both.
Two writers read the same revision and only the first conditional update succeeded.
Reopening the database without a notification showed **2/2** and one update.
Removing the links left the total unchanged.

This exercised SQL behavior with synthetic data. It did not test Kohaku
concurrency, UI delivery, permissions, process crashes or routing accuracy.

An additional in-memory SQL sketch used preclassified inputs. One request
created two outcomes. Retrying it returned both original IDs. Retrying a scope
change applied it once. An older report left the newer scope intact, and a
stale revision rolled back the entire batch. Internal inputs were excluded by
the supplied labels. This leaves real origin validation and intent recognition
to test against Kohaku.

The [first two increments](superagent.md#delivery-order-and-evidence-needed)
separate reading existing sessions from writing progress. Start with prepared
facts. Then record a finding, ask and resolve a question and accept an outcome.
Test reads with the model offline, a missed notification, revoked access
and a replaced session. Race two devices answering the same question when
writes are available. Also test one folder shared by unrelated
projects and one project without a folder. Apply the existing
[Desktop and Mobile requirements](../../.agent/design.md) to every new surface.

Add automatic routing only after the assistant can explain which item and role
match a request using these records. Start by measuring suggestions against
user choices. Keep a new scheduler, graph database, persistent dashboard cache
and full event replay outside the first implementation. Each needs a specific
failure or measured cost that simpler operations cannot address.
