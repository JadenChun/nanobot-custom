# Response stream cleanup and live checklist revisions

Status: in-progress

Area: agent, sessions, webui, desktop, mobile

Updated: 2026-12-30

## User outcome

During longer tasks, the user can see the approach, completed work, current step, and remaining checks in one card.
The agent can revise that card when the user changes direction or a finding invalidates the approach.
Quick replies stay inline. A task can have a checklist without a formal implementation plan.

## Implementation status

The gateway saves the checklist owner and revision. The WebUI accepts newer snapshots and restores the checklist for the active turn.
The timer omits a direction that repeats the current step or the preceding inline note.
Steering supplies the active checklist to the agent. The agent decides which results remain valid and when to revise a linked plan.
The gateway does not rewrite implementation documents automatically.

Automated checks cover steering context, checklist replacement, reconnect isolation, replay order, and timer labels.
Live model checks and Desktop and Mobile verification remain open before rollout.

## Initial behavior and gaps

The runner delivers steering at checkpoints. A tool that already started can finish before the agent receives a change.
The installed agent instructions ask the model to revise remaining steps when findings change the approach.
The `update_plan` tool replaces the entire checklist. An incomplete replacement can remove verified work.
The `publish_artifact` tool can revise a saved text plan by ID. The two tools operate independently.

The WebUI reads goal snapshots for sustained goals and successful tool events for ordinary turns.
A completed checklist can still enter the model context on later turns.
The working timer can repeat the current step or an inline note.

## When the agent shows a checklist

| Request | Expected behavior |
| --- | --- |
| Quick answer or single lookup | Give the answer inline. Keep any tool details in Activity. |
| Longer investigation with several outcomes | Show a checklist as soon as the approach is clear. Include a final check. |
| Quick lookup that reveals more work | Introduce the checklist when the scope grows. Preserve the earlier conversation. |
| Request for an implementation plan only | Publish the plan for review. Do not mark implementation as underway. |
| Execution of an approved plan | Use the approved outcomes and checks to populate one live checklist. Keep the document available separately. |

Use the same criteria in the app instructions and the checklist tool description.
Base the decision on the work that remains. A series of commands alone never creates a checklist.
If the agent omits the checklist on a qualifying task, record a missed trigger during validation.
If the tool is unavailable, keep progress notes visible and leave the card absent.

## Response stream cleanup

1. **Opening message.** For longer work, briefly state the approach. Avoid repeating the full checklist in the message.
2. **Working steps.** Render one card for the active task. Update it in place when the agent reports progress.
   Show verified outcomes, the current step, and remaining work. Keep pending steps visible across inline notes and tool calls.
3. **Progress notes.** Report a useful finding, change of direction, blocker, or milestone once.
   Skip notes that only repeat the current step. Preserve the order of meaningful notes.
4. **Timer and Activity.** When the card or a note already explains the work, show the elapsed time with a short status.
   Preserve distinct retry, approval, and error messages. Keep commands, reasoning, and tool details in collapsible Activity rows.
   Respect the user's Activity detail setting. Never turn command labels into checklist items.
5. **Final answer.** Stream one answer with the result, verification, and unresolved work.
   Retire the live card and timer when the run ends. Keep the final answer, Activity history, and saved plan accessible.

### Prevent stale state

Separate the checklist for an ordinary task from the checklist for a sustained goal.
Exclude a completed ordinary checklist from subsequent model context, including after compaction or reconnect.
Keep unfinished work available for an explicit resume. Do not attach it to an unrelated request.
Keep an active sustained goal across turns until the user or agent closes it.
When the user switches chats, display only the selected chat's state.

## Revision rules

| Event | Agent action | Visible result |
| --- | --- | --- |
| Long task starts or a quick task grows | Identify outcomes and a final check as soon as the approach is clear. | One card shows the current step and pending work. |
| User steers the active run | At the next checkpoint, compare the accepted instruction with the remaining work before starting more affected actions. | The same card reflects the new scope. |
| Agent finds a failed assumption | Identify which results remain valid. Replace obsolete work and add any required checks. | One short note explains the change and its cause. |
| A previous result becomes invalid | Reopen the affected step or replace it. Check dependent results again. | Only verified results retain a check mark. |
| Work cannot continue | Explain the blocker and the required decision. Leave the affected step open. | The user sees what remains unresolved. |
| User clarifies a detail without changing the work | Continue with the existing checklist. | No duplicate card or revision note appears. |
| Work finishes or stops | Report the actual result. Retire the live card and preserve the activity history. | A stopped run shows no false completion. |

For example, the user changes the storage requirement from SQLite to PostgreSQL after the agent inspects the application.
The agent keeps the completed inspection if its findings still apply.
It replaces the SQLite work with PostgreSQL setup, migration, and verification.
If a SQLite command already changed files, the agent checks those changes before it continues.

## Formal implementation plans

The implementation plan records scope, design decisions, and acceptance criteria. The checklist tracks execution.
When execution starts, the agent derives the checklist from the applicable plan and includes its verification steps.
Routine progress changes only the checklist.

If steering or a finding changes the design, scope, or acceptance criteria, the agent explains the difference.
For a linked, editable text plan, the agent revises the same artifact by ID and checks that the revision succeeded.
The agent identifies the new revision as proposed if it still needs approval under the existing workflow.
The agent never treats approval of an earlier design as approval of a different design.
If the plan is unavailable or the write fails, the agent reports the mismatch and keeps the original plan accessible.
The agent does not create a formal plan solely because a checklist changed.

## Implementation sequence

1. **Align checklist triggers and clean up the stream.** Review `format_hint.md`, `plan.py`, `ThreadMessages.tsx`, and `AgentActivityCluster.tsx`.
   Apply the request criteria above. Check the timer with and without a server direction.
   Preserve the server's decision to withhold a direction. Never substitute raw tool arguments.
2. **Handle changes at the next checkpoint.** Review `kohaku/agent/loop.py`, `runner.py`, and the app instructions in `format_hint.md`.
   Give the agent the latest accepted instructions and checklist before it selects the next action.
   Account for any tools that finished during steering. Keep queued follow-ups separate from steering.
3. **Preserve verified work.** Review `kohaku/agent/tools/plan.py` and `kohaku/session/goal_state.py`.
   Require a complete replacement with at most one current step. Keep the last accepted checklist if an update fails.
   Prevent stale updates from replacing a newer revision. Exclude finished ordinary checklists from unrelated turns.
   Preserve the checklist for an active sustained goal.
4. **Coordinate formal revisions.** Reuse `kohaku/agent/tools/publish_artifact.py` and the existing artifact ID.
   Confirm the active task owns the plan before editing it. Keep a failed document update distinct from successful checklist progress.
5. **Reconcile live and saved state.** Review `ThreadShell.tsx`, `useKohakuStream.ts`, and `webui/src/lib/goal-plan.ts`.
   Use the latest accepted checklist for the active task. Ignore late events from previous runs.
   Restore the same state after Desktop hide and restore, Mobile sleep, and reconnection.
   Check remote contracts and allowlists if the implementation changes the wire format.

## Acceptance checks

### Response stream and task boundaries

| Scenario | Pass condition |
| --- | --- |
| Quick reply, single lookup, or several commands for one lookup | No checklist appears. The user receives one final answer. |
| Long investigation without a formal plan | The card shows upcoming outcomes before the agent completes them. No row says “Ran command”. |
| Quick lookup grows into an investigation | One card appears when the scope changes. Earlier notes remain in order. |
| Agent publishes a plan and waits for review | The document remains available. No implementation step appears active until execution starts. |
| A note, timer, and step describe the same work | The user sees the direction once. The timer remains visible. |
| Retry, approval, or tool failure | The status remains visible. The affected step stays open. The user can inspect Activity. |
| Checklist tool unavailable | The stream continues with useful inline updates. No fabricated steps appear. |
| Final answer streams across a reconnect | The answer appears once. The live card and timer disappear at turn end. |
| Completed task followed by compaction and a new question | The new model request contains no stale checklist context. The header and card show no previous task. |
| Stop, switch chats, then explicitly resume | The other chat stays independent. The resumed task retains valid steps without false completion. |
| Sustained goal continues across turns | Its active checklist survives. Closing the goal clears it from later unrelated work. |

### Steering and formal plans

- Steer a running task twice during one tool call. Verify that the next action respects both instructions and resolves conflicts in favor of the latest.
- Introduce a failed assumption without steering. Verify that the card retains valid work and reopens invalid work.
- Change an approved design. Verify that the same plan ID shows the revision and that the agent respects existing approval requirements.
- Reject a checklist update and fail a plan write separately. Verify that the agent reports each result accurately.
- Reconnect after a revision. Replay an older event. Verify that one card shows the latest accepted steps on Desktop and Mobile.

Use focused runner, plan, artifact, and stream tests. Verify one live steering sequence and one discovery-driven revision before rollout.
Record the observed card, progress note, saved plan revision, and final response for each applicable case.
