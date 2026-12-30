import { describe, expect, it } from "vitest";
import { liveWorkSteps, reconcileGoalState } from "@/lib/goal-plan";
import type { ToolProgressEvent as Event, UIMessage as Message } from "@/lib/types";

const trace = (turnId: string, createdAt: number, toolEvents: Event[]): Message => ({
  id: `trace-${createdAt}`,
  role: "assistant",
  kind: "trace",
  content: "",
  createdAt,
  turnId,
  toolEvents,
});

const success = (call_id: string, name: string, args: unknown): Event[] => [
  { call_id, name, phase: "start", arguments: args },
  { call_id, name, phase: "end" },
];

const statuses = (messages: Message[]) =>
  liveWorkSteps(messages, "turn-1").map((step) => step.status);

describe("liveWorkSteps", () => {
  it("uses the latest successful update_plan for the requested turn", () => {
    const messages = [
      trace("turn-1", 1, [
        ...success("a", "update_plan", {
          plan: [{ step: "Inspect", status: "pending" }],
        }),
        ...success("b", "update_plan", {
          plan: [
            { step: "Inspect", status: "completed" },
            { step: "Search", status: "in_progress" },
            { step: "Review", status: "pending" },
          ],
        }),
        {
          call_id: "c",
          name: "update_plan",
          phase: "start",
          arguments: { plan: [{ step: "Retry", status: "pending" }] },
        },
        { call_id: "c", name: "update_plan", phase: "error" },
      ]),
      trace("turn-2", 2, success("d", "update_plan", {
        plan: [{ step: "Other", status: "completed" }],
      })),
    ];

    expect(statuses(messages)).toEqual(["completed", "in_progress", "pending"]);
  });

  it("returns no plan steps for ordinary tool calls", () => {
    const messages: Message[] = [{
      id: "trace-1",
      role: "tool",
      kind: "trace",
      createdAt: 1,
      content: "",
      turnId: "turn-1",
      toolEvents: [
        { call_id: "call-1", name: "exec", phase: "start" },
        { call_id: "call-1", name: "exec", phase: "end" },
        { call_id: "call-2", name: "exec", phase: "start" },
        { call_id: "call-2", name: "exec", phase: "end" },
      ],
    }];

    expect(liveWorkSteps(messages, "turn-1")).toEqual([]);
  });

  it("maps done to completed for a successful update_steps", () => {
    const messages = [
      trace("turn-1", 1, success("a", "update_steps", {
        steps: [{ title: "Inspect", status: "done" }],
      })),
    ];

    expect(statuses(messages)).toEqual(["completed"]);
  });
});

function snapshot(plan_revision: number, step: string) {
  return {
    active: false as const,
    plan_turn_id: "t",
    plan_revision,
    plan: [{ step, status: "in_progress" as const }],
    plan_progress: { completed: 0, total: 1 },
  };
}

describe("reconcileGoalState", () => {
  it("retains newer steps after an older revision is replayed", () => {
    const older = snapshot(1, "Old step");
    const newer = snapshot(2, "New step");
    const accepted = reconcileGoalState(older, newer);
    expect(accepted).toEqual(newer);
    expect(reconcileGoalState(accepted, older)).toEqual(newer);
  });

  it("retains a newer clear after an older plan is replayed", () => {
    const older = snapshot(1, "Old step");
    const clear = { active: false as const, plan_revision: 2 };
    const accepted = reconcileGoalState(older, clear);
    expect(accepted).toEqual(clear);
    expect(reconcileGoalState(accepted, older)).toEqual(clear);
  });
});
