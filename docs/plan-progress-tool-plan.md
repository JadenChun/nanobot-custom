# Plan/Progress Tool (update_plan) — Implementation Plan

Status: implemented · Base: staging @ 2b2d15f43

Where the implementation differs from the draft below:
- The publish_artifact sentence appears only in mode=on. Under auto, update_plan stays
  deferred on ordinary turns, so naming it there would point at a tool the model cannot see.
- update_goal block keeps the plan, so work can resume. complete, cancel, and replace clear
  it, and create_goal clears a leftover plan that has no goal.
- The plan tool lives in kohaku/agent/tools/plan.py, together with PlanToolConfig.
- Forked, copied, and temporary chats drop plan_state and do not offer update_plan.
- The remote pass-through test is not included: the edge filters only inbound frame types,
  so the outbound goal_state fields need no contract change.

## 1. Why

On long tasks the agent loses track of where it is: after compaction or a
continuation it re-derives the next step from the summary. Sustained goals store a
"current step" (goal_state.current_step), and the runtime context reads it
(kohaku/session/goal_state.py:113), but nothing ever writes it. So every resumed
turn says "Continue from the saved context."

What other harnesses do (researched earlier):

| Harness | Plan tool | Default |
|---|---|---|
| Codex | update_plan | Off since 0.152.0 (#41744). When off, its guidance is removed from every prompt. |
| Claude Code | TodoWrite / Task tools | Off on newer models (v2.1.268+). On in background and cloud sessions. |
| OpenCode | todo | Behind experimental.todo, off (#56947). Models ignore it without prompt guidance (#59259). |
| Antigravity | task_boundary + task.md | On. The prompt says to skip it for simple work. |

The common pattern: the tool helps long or background work, costs context on short
work, and only gets used when the prompt says when to use it. Our design follows
that pattern.

## 2. Decisions (approved)

1. **Activation.** The tool is on automatically while a sustained goal is active
   (or one has been requested). Otherwise it is off. The config setting
   tools.plan.mode = auto | on | off can override this.
2. **The prompt matches availability.** When the tool is exposed, its description
   carries the when-to-use and when-not-to guidance. When it is not exposed, no
   prompt, template, or tool description mentions it.
3. **Single plan.** The checklist is the goal's progress. The text of the
   in_progress item becomes goal_state.current_step. The plan is re-injected with
   the goal on every turn, including after compaction and continuation.
   publish_artifact(kind="plan") stays as the reviewable design document.
4. **Measure before widening.** Run an on/off evaluation with Sol 6.2 (medium and
   high reasoning effort) before changing any default beyond auto.

Out of scope for v1: subagent access, extra plan files (task.md and similar), and
a separate planning or execution mode.

## 3. Tool contract

Name: update_plan. We use Codex's name and schema on purpose, because Sol/GPT models
are trained on this exact tool.

    update_plan(
      explanation?: string,          # optional, <= 300 chars
      plan: [{ step: string,         # 1..200 chars, whitespace-collapsed
               status: "pending" | "in_progress" | "completed" }]
    )

- Every call sends the full list, which replaces the stored one. There are no
  partial or patch operations.
- Bounds: up to 20 items, and at most one item can be in_progress. A violation
  returns ToolResult.error with a one-line fix hint. The tool never silently fixes
  the input.
- An empty list clears the plan.
- On success it returns a short acknowledgement, "Plan updated (3/7 completed)."
  It does not echo the plan, to save context.
- The tool is concurrency-safe = false. Its effects are recorded as metadata
  writes, not workspace writes.

Description text (the only place the guidance lives, so it is present exactly when
the tool is):

> Use for multi-step work that will span many tool calls or may be resumed after
> compaction: write 3-8 outcome-level steps, keep exactly one in_progress, and mark
> steps completed as soon as they are verified. Skip it for single-step or quick
> tasks, and do not update it after every tool call. For a design or plan the user
> should review, use publish_artifact(kind="plan") instead.

## 4. Storage and lifecycle

- New session-metadata key PLAN_STATE_KEY = "plan_state":
  {goal_id | null, items: [...], explanation, updated_at}.
- The plan is bound to a goal: when a goal is active, goal_id is set. A plan whose
  goal_id no longer matches the active goal is treated as stale. It is not
  rendered and is removed on the next write.
- Atomic write. We generalise _GoalToolsMixin._save_source_goal into
  _save_source_metadata(keys) (long_task.py:~100). A single
  upsert_session_metadata(updates={goal_state, plan_state}, fsync=True) then
  commits the plan and goal_state.current_step together. upsert_session_metadata
  already accepts several keys. The rollback and SessionWriteConflict behaviour
  does not change.
- current_step is set from the in_progress item. If no item is in_progress, it is
  set from the first pending item. If everything is completed, it is cleared.
- update_goal complete, cancel, and replace remove plan_state in the same commit.
  When a goal completes, the recap may mention "N/M steps completed".
- A GoalStateChanged event is published after the commit, using the existing path
  (runtime_events.py:109). This keeps the UI live without a new event type.

## 5. Activation and config

- New PlanToolConfig {mode: "auto" | "on" | "off" = "auto"} in ToolsConfig
  (schema.py:821), defined next to the tool through _lazy_default. It gets a
  camelCase alias, and docs/configuration.md is updated.
- The tool is registered with exposure="deferred", namespace="goals", next to
  CreateGoalTool and UpdateGoalTool in the foreground factory.
- auto: update_plan is added to both existing surface.activate([...]) calls,
  loop.py:~4230 (sustained-goal turn) and ~3144 (explicit /goal). Deferred tools
  are appended in activation order, so the prompt cache prefix stays stable.
- on: also activated on every persistent-session turn.
- off: not registered, so the tool and its guidance never appear.
- fork_factories.py:67: subagents do not get the tool in v1.

## 6. Runtime context and continuation

- New active_plan_runtime_lines(metadata) in goal_state.py. It returns a bounded
  view: the "Plan (3/7 completed)" header, the in_progress item, the next 3 pending
  items, and the last 2 completed items. Each item is at most 120 chars, and the
  whole block is at most 900 chars.
- CreateGoalTool._provide_runtime_context (long_task.py:~205) appends these lines
  after active_goal_runtime_lines. The retention is still turn_only, so the plan
  survives compaction.
- The same lines are added to both continuation prompts: loop.py:~4888
  (_goal_continue) and session/turn_continuation.py:~241
  (_goal_continuation_prompt).
- In on mode with no goal active, a separate small provider (source="plan")
  renders the same lines.
- goal_runtime.md does not change. The guidance lives in the tool description, so
  "no mention when off" holds by construction. Note that the template's "Execute
  sustained work" section only renders on the goal-start turn.
- compaction_summary.md does not change, because the plan is re-injected anyway.

## 7. publish_artifact wording

Add one sentence to the kind="plan" description: "For a live progress checklist
during execution, use update_plan when available." This sentence names a tool that
may be off. To keep the "no mention when off" rule, the sentence is added only when
plan mode != off, through the description builder.

## 8. WebUI, WS, and remote

- goal_state_ws_blob (goal_state.py:122) gains plan: [{step, status}] (at most 20
  items, step at most 120 chars) and plan_progress: {completed, total}. The blob is
  a full snapshot, so persisted replay (webui/session_projection.py:115-162) and
  reconnect reconciliation pick it up with no extra work.
- Frontend: add the fields to GoalStateWsPayload (lib/types.ts); parse them in
  kohaku-client.ts and useKohakuStream.ts; in ThreadComposer.tsx, show "3/7" in the
  goal strip and the checklist in the goal sheet (~794-1042).
- Layout requirements:
  - Narrow mobile layout: the checklist scrolls inside the sheet.
  - Desktop hide/focus: state comes from the latest snapshot, with no timers.
  - Mobile sleep/reconnect: the snapshot is replayed.
- Remote: there is no contract change. The edge only filters inbound frame types
  (attachment, mutation, logout, edge.py:849). goal_state frames pass through, and
  operations-v1.json contains no goal entries. A test will confirm that the new
  fields pass through.

## 9. Tests

- tests/tools/test_update_plan.py:
  - schema validation: bounds, at most one in_progress, empty list clears
  - full replacement
  - the acknowledgement text
  - current_step derivation
  - the atomic write, plus rollback on SessionWriteConflict
  - stale goal_id handling
  - clearing on complete, cancel, and replace
- Surface tests:
  - auto: hidden on a normal turn; active on a goal turn and on /goal
  - on: always active
  - off: never registered, and the strings update_plan and "update_plan" appear
    nowhere in the compiled prompt or the tool list
  - the cache-prefix order is unchanged
- Runtime context and continuation:
  - plan lines are present and bounded
  - they survive a compaction round-trip
  - _goal_continue and _goal_continuation_prompt include the plan
- WS blob and projection: the bounded fields, and persisted replay.
- WebUI (bun run test): goal strip progress, checklist rendering, narrow layout,
  and reconnect replay.

## 10. Evaluation (before changing defaults)

- Compare plan off against auto on 6-10 real long tasks: multi-file refactor, a
  migration with tests, a research -> implement -> verify task, and a task forced
  through compaction. Run each with Sol 6.2 at medium and high reasoning effort.
- Metrics:
  - task completion against the objective's done-criteria
  - wasted tool calls (repeated reads and retries)
  - total tokens
  - number of update_plan calls (churn)
  - correctness of the step resumed after compaction
- Keep auto if it is neutral or better on completion and resumption, with less than
  5% token overhead. Revisit on or off-by-default based on the results.

## 11. Commits (one logical change each, gated)

1. feat(tools): add update_plan tool, plan_state storage, and PlanToolConfig
2. feat(agent): activate update_plan with sustained goals; re-inject the plan in
   runtime context and continuation
3. feat(webui): show goal plan progress in the goal strip and sheet
4. docs: describe update_plan in configuration.md and feature-map.md

Gates for each commit:
- ruff: no new findings compared with the baseline worktree
- basedpyright with check_type_regressions: must report PASS_NO_NEW_DIAGNOSTICS
- the pytest suite set: no new failure ids compared with /tmp/fb5.txt
- bun run test, for commit 3
