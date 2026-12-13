# Independent architecture review of Kohaku SuperAgent

**Review target v3** · [SuperAgent architecture for Kohaku](superagent.md) · 13 December 2026

**Source baseline** · `staging` at `a128d3ab7a4730b92457006723b0e2a14a188c33`

## Request for the reviewer

Read the [architecture proposal](superagent.md) in full. Decide whether its
responsibilities and guarantees are sound enough to begin implementation
design. Challenge the design independently, including its first increment.
Return a review in chat. Leave the files unchanged.

Use the supplied draft even if it is absent from Git history. The commit
identifies the runtime used for comparison. Read the [A3 extension contract](a3/future-harness-extension.md#session-coordination-and-subagents-are-separate-layers)
for constraints that still apply. When research notes disagree with the
proposal, review the proposal and flag consequential discrepancies.

## What the user wants

Kohaku is a Python agent runtime with a shared React UI for Desktop and
Mobile. The user wants one assistant to manage several projects while
preserving direct access to each ordinary working conversation.

- Open Projects with every chat closed and see what each session is doing
  in the same terms as its working stream. Show concrete progress, remaining
  work and decisions that need the user. A project may span folders or have
  none. Two projects may share a folder.
- Reply naturally to an older update, even after switching projects. The
  assistant should recognize the relevant work, reuse or create a session,
  and choose whether to steer current work or queue a later step.
- Keep ordinary subagents working inside their existing sessions. Preserve
  direct input, Stop, permissions and approvals. Keep controls and project
  reads usable with one busy local inference slot.
- Keep the system easy to maintain. GitHub Projects inspired the idea of
  tracking outcomes. The user does not want a Kanban workflow to maintain.
  Orca Bots and T3 Code are comparisons, not required implementations.

## What is open to challenge

The proposal adds one gateway work module. It derives the project view from
work records and live runtime facts. The main assistant and working sessions
use the existing agent runtime. Gateway checks and status reads require no
new reasoning model. Test whether these boundaries are sufficient.

Recheck the revised proposal against the earlier review. Challenge the
four work records, one current assignment per session, one owning project
per outcome and the separate single-action dispatch receipt. Test whether
explicit confirmation, overlap warnings and optional isolation preserve the
user's autonomy goals without making unsupported safety promises. Identify
any duplicated source of truth, unnecessary abstraction or missing owner.
Consider whether a simpler design meets the same user needs.

### Challenge the five revisions

| Boundary | Counterexample to try |
| --- | --- |
| [Start authorization](superagent.md#when-a-correction-races-a-start) | Pause after validation, correct the budget and resume. Reverse the order and crash after authorization but before the destination confirms start. Which owner can prove what happened? |
| [Visible freshness](superagent.md#how-long-to-trust-the-overview) | Drop the only invalidation after an all-idle snapshot. Leave Desktop focused and start an approval elsewhere. When must the old answer expire? |
| [Shared direction](../superagent-projects-and-routing.md#reuse-the-working-direction-from-the-chat) | Try decimal amounts, versions, inline commands and sensitive URL fragments in both notes and plan steps. Can any surface reintroduce unsafe text? |
| [Conversation reuse](superagent.md#when-to-reuse-a-conversation) | After compaction, try to move Acme's chat to Beacon in the same folder. What can reach the new prompt through summaries, memory, search or main chat? |
| [Settlement](superagent.md#what-survives-a-restart) | Lose the completion event and restart with an older confirmed result. Can Projects distinguish an unreported turn from unavailable evidence without reading a transcript? |

## Walk through these cases

For each case, trace what the user sees, what the assistant knows, who may
act and what evidence makes the next action safe. Look for a counterexample.

| Case | Question to resolve |
| --- | --- |
| Acme proposal and Kohaku development | Research and Drafting share a proposal. CSV export and the reconnect fix can finish separately. Can the overview distinguish a live direction, a verified result, a missing report, a budget question and a wait for a phone after Mobile wakes? |
| Reply after switching projects | The user replies “RM 25,000” to an old Acme question while discussing CSV. They also answer directly in Drafting. Can the system distinguish a retry, an independent message and a correction without forwarding an admitted message again? |
| Work changes during dispatch | Research finishes while Drafting edits the introduction. The budget changes to RM 22,000 after queuing. The gateway loses an acknowledgement. What can it safely retry, hold or report? |
| Session lifetime and privacy | A session is compacted, then reset under the same key. A replacement takes over, an old result arrives and evidence access is revoked. What remains visible or actionable? |
| Contention and control | Two sessions need the same checkout and a helper is still writing. The user stops one run with the only model slot busy. What warnings or isolation are possible, what needs to wait and which other work continues? |

For a project with no folder, ask how Drafting receives the exact comparison
without inheriting broader access. Check whether a later memory lookup,
an old artifact link or an unconfirmed answer can bypass the intended scope.
Compare a structured “second one” reply with the same words after a prose list.

## Requested review

1. Give a verdict on starting implementation design and a separate verdict
   on the read-only first increment. Explain the most important reason for each.
2. Rank findings by impact. For each, cite a document section or source
   location, give a concrete failure sequence, explain the user-visible
   consequence and suggest the smallest correction and a test for it.
3. Separate architectural blockers from details that can wait for implementation
   design, such as exact tables, APIs and class names. Call out unresolved
   product decisions and any assumptions you could not verify.
4. Name what should stay, what can be removed or deferred, and the smallest
   experiment that would change your verdict. If no blockers emerge, say so.

The proposal is unimplemented. The notes describe isolated checks using
synthetic records, extracted functions and simulated dependencies. They
provide no end-to-end guarantee of routing accuracy, recovery, access
isolation or cost. If you lack the checkout, label runtime claims unverified.

## Evidence to consult as needed

| Question | Reference |
| --- | --- |
| Which facts belong to the project? | [Work tracking and decision history](work-tracking.md) |
| What are the proposed interactions and failure cases? | [Two-project conversation](../superagent-projects-and-routing.md#follow-one-conversation-across-the-two-projects), [delivery recovery](../superagent-projects-and-routing.md#delivery-recovery-across-stores), [coordination](../superagent-projects-and-routing.md#coordinating-independent-sessions) |
| What already exists? | [Runtime architecture](../architecture.md), [design constraints](../../.agent/design.md), [security boundaries](../../.agent/security.md) |
| Where can I check the code? | [Working direction](../../webui/src/components/thread/activity/working-focus.ts), [reconnect state](../../kohaku/webui/session_projection.py), [origin check](../../kohaku/session/source_store.py#L151), [execution ownership](../../kohaku/session/execution_owner.py), [run controls](../../kohaku/agent/run_control.py) |
| Why were these ideas considered? | [Orca and T3 Code comparison](../superagent-orca-t3code.md), [original research](../superagent-research-and-session-direction.md) |
