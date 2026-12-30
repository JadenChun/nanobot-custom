import type {
  GoalPlanProgress,
  GoalPlanStep,
  GoalPlanStepStatus,
  GoalStateWsPayload,
  ToolProgressEvent,
  UIMessage,
} from "@/lib/types";

/** Server caps the checklist at 20 items; mirror it so a bad frame cannot flood the sheet. */
export const GOAL_PLAN_MAX_STEPS = 20;

const GOAL_PLAN_STATUSES: ReadonlySet<string> = new Set<GoalPlanStepStatus>([
  "pending",
  "in_progress",
  "completed",
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function normalizePlanSteps(raw: unknown): GoalPlanStep[] {
  if (!Array.isArray(raw)) return [];
  const steps: GoalPlanStep[] = [];
  for (const entry of raw) {
    if (steps.length >= GOAL_PLAN_MAX_STEPS) break;
    if (!isRecord(entry)) continue;
    const { step, status } = entry;
    if (typeof step !== "string" || !step.trim()) continue;
    if (typeof status !== "string" || !GOAL_PLAN_STATUSES.has(status)) continue;
    steps.push({ step: step.trim(), status: status as GoalPlanStepStatus });
  }
  return steps;
}

function normalizePlanProgress(raw: unknown): GoalPlanProgress | undefined {
  if (!isRecord(raw)) return undefined;
  const { completed, total } = raw;
  if (!Number.isInteger(completed) || !Number.isInteger(total)) return undefined;
  const done = completed as number;
  const all = total as number;
  if (all <= 0 || done < 0 || done > all) return undefined;
  return { completed: done, total: all };
}

/**
 * Validate the optional `plan` / `plan_progress` fields of a `goal_state` snapshot.
 *
 * Malformed steps and unknown statuses are dropped; invalid plan progress is
 * derived from the remaining steps; an empty plan is omitted so the goal renders
 * exactly as it does without a plan.
 * An ordinary checklist requires an explicit turn owner.
 */
export function normalizeGoalState(goal: GoalStateWsPayload): GoalStateWsPayload;
export function normalizeGoalState(goal: undefined): undefined;
export function normalizeGoalState(
  goal: GoalStateWsPayload | undefined,
): GoalStateWsPayload | undefined;
export function normalizeGoalState(
  goal: GoalStateWsPayload | undefined,
): GoalStateWsPayload | undefined {
  if (!goal || typeof goal !== "object") return goal;
  if (!("plan" in goal) && !("plan_progress" in goal)) return goal;
  const { plan: rawPlan, plan_progress: rawProgress, ...rest } = goal as GoalStateWsPayload & {
    plan?: unknown;
    plan_progress?: unknown;
  };
  if (!goal.active && !(typeof goal.plan_turn_id === "string" && goal.plan_turn_id.trim())) return rest;
  const next: GoalStateWsPayload = { ...rest };
  const plan = normalizePlanSteps(rawPlan);
  if (plan.length > 0) {
    next.plan = plan;
    // Prefer the server's count; derive it from the visible steps when it is missing or bad.
    next.plan_progress = normalizePlanProgress(rawProgress) ?? {
      completed: plan.filter((item) => item.status === "completed").length,
      total: plan.length,
    };
  }
  return next;
}

export function reconcileGoalState(
  previous: GoalStateWsPayload | undefined,
  incoming: GoalStateWsPayload,
): GoalStateWsPayload {
  if (previous?.plan_revision !== undefined && incoming.plan_revision !== undefined
      && incoming.plan_revision < previous.plan_revision) return previous;
  return normalizeGoalState(incoming);
}

// Older gateways and external agents can report steps only through tool events.
export function liveWorkSteps(messages: UIMessage[], turnId: string): GoalPlanStep[] {
  const calls = new Map<string, ToolProgressEvent>();
  for (const message of messages) {
    if (message.turnId !== turnId || message.kind !== "trace") continue;
    for (const event of message.toolEvents ?? []) {
      if (event.name !== "update_plan" && event.name !== "update_steps") continue;
      if (!event.call_id || event.phase === "progress") continue;
      const previous = calls.get(event.call_id);
      if (previous?.phase === "end" || previous?.phase === "error") continue;
      calls.set(event.call_id, { ...previous, ...event });
    }
  }

  for (const event of Array.from(calls.values()).reverse()) {
    if (event.phase !== "end" || !isRecord(event.arguments)) continue;
    const { plan, steps } = event.arguments;
    if (event.name === "update_plan" && Array.isArray(plan)) return normalizePlanSteps(plan);
    if (event.name === "update_steps" && Array.isArray(steps)) {
      return normalizePlanSteps(steps.filter(isRecord).map(({ title, status }) => ({
        step: title,
        status: status === "done" ? "completed" : status,
      })));
    }
  }
  return [];
}
