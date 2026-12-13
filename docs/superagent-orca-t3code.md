# One Kohaku assistant managing working sessions

See the [consolidated architecture](architecture/superagent.md) for the current
design and implementation order. This study preserves the upstream comparisons.

Research update, 2026-12-12 · [Original direction](superagent-research-and-session-direction.md#future-interaction-direction) · [A3 constraints](architecture/a3/future-harness-extension.md)

**Recommendation for discussion.** Give the user one default assistant. Borrow
Orca's practice of finding the work that already owns a request and T3 Code's
separation between independent conversations and delegated helpers. Let the
assistant decide when separate context is useful. Keep the destination visible
and let the user open or correct it. This proposal leaves the frozen A3 plan unchanged.

The [project and routing proposal](superagent-projects-and-routing.md) develops
the next layer of this design, including project-wide progress and live status
independent of the main chat.

## What the user would experience

| In the main conversation | Proposed behavior |
| --- | --- |
| “What does the sidebar setting do?” | Answer here. No task to track. |
| “Fix the sidebar losing its width on restart.” | Find existing work or open **Sidebar width**. Acknowledge with a link once accepted. |
| “Also investigate slow startup in the same repo.” | Open **Startup time** separately. Show queued if the only model slot is occupied. |
| “Check the sidebar on mobile too.” | Show **Continuing Sidebar width** and deliver once to the original session. |
| “Does that happen on Windows?” with both issues in focus | Ask which issue. A reply to a specific task card would resolve the target. |
| The user opens **Sidebar width** and answers a question there | Update the main view from the session event. Clear the answered question without forwarding it again. |
| “Stop startup investigation.” | Stop only the named work. Keep the sidebar session available. |

## Orca Bots — how a user-created bot manages work

A user creates a bot with a purpose, memory and a home folder. Chat, scheduled
work and connected conversations can reach it. A bot can own several chats.
For code work, the user can open the worker's workspace from the sidebar.
[Bot setup and navigation](https://github.com/stablyai/orca/blob/e7e60ad4dbdb41db9762ae211497e3aeef4ba50a/docs/site/content/docs/bots/index.mdx)

Three mechanisms explain the continuity.

1. **Choosing a worker.** The [bot instructions](https://github.com/stablyai/orca/blob/e7e60ad4dbdb41db9762ae211497e3aeef4ba50a/src/main/bots/bot-preamble.ts#L113-L119)
   direct the model to inspect current work, contact the live worker for the same job,
   continue in the appropriate existing workspace when relevant, or create a fresh
   worktree for unrelated code changes. The bot can acknowledge dispatch and end
   its turn. Its owner can change the default behavior. This is model guidance,
   so routing accuracy needs evaluation.
2. **Remembering the origin.** The [worker start recorder](https://github.com/stablyai/orca/blob/e7e60ad4dbdb41db9762ae211497e3aeef4ba50a/src/main/bots/bot-work-start.ts#L7-L50)
   captures the initiating conversation before launch and records the task, dispatch
   and host after start. A message arriving during launch cannot redirect that
   record. A failed write is logged. Kohaku should reconcile an uncertain launch
   before trying to start another session.
3. **Tracking the outcome.** The [item instructions](https://github.com/stablyai/orca/blob/e7e60ad4dbdb41db9762ae211497e3aeef4ba50a/src/main/bots/bot-preamble.ts#L73-L78)
   group workers and review under a deliverable with a completion criterion.
   A question for the owner can stay visible while work continues. Waiting on
   something external such as CI has a separate reason and wake-up path.
   This explains why a list of busy sessions alone cannot tell the user what to do.

Orca's [evaluation scenarios](https://github.com/stablyai/orca/blob/e7e60ad4dbdb41db9762ae211497e3aeef4ba50a/src/cli/bot-orchestration-eval/bot-orchestration-eval-scenarios.ts#L125-L168)
check ordinary questions, status, follow-ups both inside and outside the original
thread, and collecting a result. The cross-thread case is especially relevant
when the user remembers the problem but has forgotten where it started.

## T3 Code — which kind of conversation to create

| Operation | Upstream behavior | Kohaku application |
| --- | --- | --- |
| [Launch](https://github.com/pingdotgg/t3code/blob/04c911946d4a3367454782ed3858c04514d1f8e5/apps/server/src/mcp/toolkits/project/tools.ts#L138-L145) or [create several](https://github.com/pingdotgg/t3code/blob/04c911946d4a3367454782ed3858c04514d1f8e5/apps/server/src/mcp/toolkits/orchestrator/tools.ts#L232-L244) | An agent can start independent top-level threads and return links. A single launch can select a workspace. | A managed task opens as a normal conversation with its own composer and history. |
| [List, read, send, wait, interrupt](https://github.com/pingdotgg/t3code/blob/04c911946d4a3367454782ed3858c04514d1f8e5/apps/server/src/mcp/toolkits/orchestrator/tools.ts#L246-L340) | A send can start an idle thread, steer active work or queue input. Waiting and interruption can target a run. | Bind the destination first. Use the session's existing input controls and show whether a message was queued or applied. |
| [Retry launch](https://github.com/pingdotgg/t3code/blob/04c911946d4a3367454782ed3858c04514d1f8e5/apps/server/src/mcp/toolkits/project/handlers.ts#L338-L409) | A caller-scoped request ID produces stable command, thread and message IDs. An accepted launch can be recovered after a lost reply. A retry against a different project is rejected. | Keep the original request identity across reconnects. A correction needs an explicit target change. |
| [Delegate](https://github.com/pingdotgg/t3code/blob/04c911946d4a3367454782ed3858c04514d1f8e5/docs/user/subagents.md) | T3 also offers interactive delegated children and provider-native helpers. Stopping the parent stops delegated work. | Keep Kohaku's existing helper controls. Linking an independent session must neither consume helper depth nor cause a cascading stop. |

T3's [routing evaluations](https://github.com/pingdotgg/t3code/blob/04c911946d4a3367454782ed3858c04514d1f8e5/evals/mcp-tool-use/cases/threads-vs-tasks.ndjson)
specifically distinguish a request for a separate thread from a request for help.
Kohaku goes one step further by proposing a session even when the user never
mentions threads. Neither source establishes how reliably that inference will work.

## Proposed first Kohaku experiment

This early scenario spans several steps in the
[consolidated delivery order](architecture/superagent.md#delivery-order-and-evidence-needed).
Verify read-only status before enabling delivery.

Start with one built-in assistant and two ordinary task sessions in the same
project. Let the user work from the main conversation or either session.
Leave custom bot profiles, mandatory worktrees and external connectors for
separate decisions. Include a research task that needs no repository.

1. **Choose a destination.** Honor an explicit target or correction first, then
   a reply binding. Otherwise compare the request with active task objectives
   and recent decisions. Ask when credible targets conflict. Answer routine
   questions inline. Create a session for independent work that needs its own
   ongoing history. A folder match alone never decides ownership.
2. **Record and deliver once.** Retain the original input ID, actor, authorized
   reply destination, task, session and execution attempt separately. Validate
   access on delivery. Direct and routed messages enter the same ordered session
   input path. If a correction arrives after execution started, show what already
   happened before offering to stop or redirect it.
3. **Reflect actual work.** Show the objective, session link, latest result and
   any decision needed. Keep execution state separate from attention. A queued
   job can be awaiting input, and a finished run can leave a task unresolved.
   Derive updates from session records and keep only summaries in the main chat.

At [Kohaku staging 9e4eb9e67](../kohaku/session/manager.py), review the existing
[session lookup tools](../kohaku/agent/tools/sessions.py),
[handle-based messaging](../kohaku/agent/tools/session_messages.py) and
[execution ownership](../kohaku/session/execution_owner.py) before adding APIs.
A lookup by key assumes the destination is already known. The design still needs
an owner for task associations, access checks, admission limits and recovery.
Tool definitions alone do not establish registration or safe delivery in every client.

### Checks before enabling automatic routing

- Replay the conversation above with one inference slot. Record wrong destinations,
  unnecessary sessions, clarification requests and whether status and Stop remain usable.
- Switch to B while A launches. Drop A's acknowledgement and reconnect from mobile.
  Recover one A, one accepted input and the original authorized destination.
- Send a direct instruction and a routed follow-up together. Verify both appear
  once in canonical order. Answer a pending question directly while Desktop is
  hidden and check that it clears on focus.
- Stop the main turn while A and B exist. Then stop A explicitly. Verify B survives,
  A's ordinary helpers obey existing Stop rules and delayed events cannot revive A.
- After compaction, ask about a completed task by name. Recover its evidence.
  Distinguish a status question from permission to reopen work.

**Evidence limits.** Reviewed upstream documentation, prompts, source and evaluation
definitions at [Orca e7e60ad](https://github.com/stablyai/orca/tree/e7e60ad4dbdb41db9762ae211497e3aeef4ba50a) and [T3 Code 04c9119](https://github.com/pingdotgg/t3code/tree/04c911946d4a3367454782ed3858c04514d1f8e5). No upstream apps,
evaluations or Kohaku routing trials were run. The scenarios above are proposed
checks. Cross-channel disclosure rules and the threshold for automatic session
creation remain open.
