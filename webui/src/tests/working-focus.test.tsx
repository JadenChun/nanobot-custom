import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { AgentActivityCluster } from "@/components/thread/AgentActivityCluster";
import { describeWorkingDirection, lastSentence } from "@/components/thread/activity/working-focus";
import { LivePlanContext } from "@/components/thread/live-plan-context";
import type { GoalPlanStep, ToolProgressEvent, UIMessage } from "@/lib/types";

function note(id: string, content: string, extra: Partial<UIMessage> = {}): UIMessage {
  return { id, role: "assistant", content, activityKind: "model", createdAt: 1, ...extra };
}

function toolRow(id: string, events: ToolProgressEvent[]): UIMessage {
  return { id, role: "tool", kind: "trace", content: "", toolEvents: events, createdAt: 2 };
}

const shellStart = (callId: string, args: Record<string, unknown>): ToolProgressEvent => ({
  phase: "start",
  call_id: callId,
  name: "exec",
  arguments: args,
});

const PLAN: GoalPlanStep[] = [
  { step: "Find the header code", status: "completed" },
  { step: "Build the status line", status: "in_progress" },
  { step: "Run the gates", status: "pending" },
];

describe("lastSentence", () => {
  it("takes the direction from the end of a note that first reports findings", () => {
    expect(lastSentence("The header lives in the cluster. Next, checking how the plan reaches it."))
      .toBe("Next, checking how the plan reaches it");
  });

  it("drops markdown, code and a trailing colon", () => {
    expect(lastSentence("Found **two** spots in `ThreadShell.tsx`.\n\nNow reading [the shell](./a.tsx):"))
      .toBe("Now reading the shell");
    expect(lastSentence("```ts\nconst a = 1;\n```")).toBeUndefined();
  });

  it("splits CJK sentences", () => {
    expect(lastSentence("找到了入口。现在检查计划卡片。")).toBe("现在检查计划卡片");
  });
});

describe("describeWorkingDirection", () => {
  it("keeps the latest finished note as direction across many tool calls", () => {
    expect(describeWorkingDirection([
      note("n1", "Checking the activity module."),
      toolRow("t1", [
        shellStart("c1", { command: "cat a.ts", summary: "Read a" }),
        { phase: "end", call_id: "c1", name: "exec" },
        shellStart("c2", { command: "cat b.ts", summary: "Read b" }),
      ]),
    ])).toBe("Checking the activity module");
  });

  it("ignores a note that is still streaming", () => {
    expect(describeWorkingDirection([
      note("n1", "Checking the activity module."),
      note("n2", "Now che", { isStreaming: true }),
    ])).toBe("Checking the activity module");
  });

  it("prefers the in-progress plan step over notes", () => {
    expect(describeWorkingDirection([note("n1", "Checking the activity module.")], PLAN))
      .toBe("Build the status line");
  });

  it("has no direction without a note or plan", () => {
    expect(describeWorkingDirection([toolRow("t1", [shellStart("c1", { command: "ls" })])]))
      .toBeUndefined();
  });
});

describe("live working header", () => {
  it("shows the direction and time but not the step running now", () => {
    vi.useFakeTimers();
    try {
      const start = 1_800_000_000_000;
      vi.setSystemTime(start + 12_000);
      render(
        <AgentActivityCluster
          messages={[
            note("n1", "Checking the activity module.", { createdAt: start }),
            toolRow("t1", [shellStart("c1", { command: "ls", summary: "List the thread folder" })]),
          ]}
          isTurnStreaming
          hasBodyBelow={false}
          startedAtMs={start}
        />,
      );
      expect(screen.getByRole("button", { name: "Checking the activity module · 12s" }))
        .toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("says Working while no direction is known", () => {
    vi.useFakeTimers();
    try {
      const start = 1_800_000_000_000;
      vi.setSystemTime(start + 5_000);
      render(
        <AgentActivityCluster
          messages={[toolRow("t1", [shellStart("c1", { command: "ls", summary: "List files" })])]}
          isTurnStreaming
          hasBodyBelow={false}
          startedAtMs={start}
        />,
      );
      expect(screen.getByRole("button", { name: "Working · 5s" })).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("falls back to the finished label once the turn ends", () => {
    render(
      <AgentActivityCluster
        messages={[note("n1", "Checking the activity module.", { latencyMs: 5_000 })]}
        isTurnStreaming={false}
        hasBodyBelow
        turnLatencyMs={5_000}
      />,
    );
    expect(screen.getByRole("button", { name: "Worked for 5s" })).toBeInTheDocument();
  });
});

describe("live plan card", () => {
  const messages = [toolRow("t1", [shellStart("c1", { command: "ls", summary: "List files" })])];

  it("renders the plan above the live fold with the current step marked", () => {
    render(
      <LivePlanContext.Provider value={PLAN}>
        <AgentActivityCluster messages={messages} isTurnStreaming hasBodyBelow={false} />
      </LivePlanContext.Provider>,
    );
    const card = screen.getByTestId("live-plan-card");
    const items = within(card).getAllByRole("listitem");
    expect(items.map((item) => item.dataset.status)).toEqual(["completed", "in_progress", "pending"]);
    expect(items[1]).toHaveAttribute("aria-current", "step");
    expect(card.compareDocumentPosition(screen.getByRole("button", { name: /^Build the status line/ }))
      & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("stays out of settled folds and threads without a plan", () => {
    const { rerender } = render(
      <LivePlanContext.Provider value={PLAN}>
        <AgentActivityCluster messages={messages} isTurnStreaming={false} hasBodyBelow />
      </LivePlanContext.Provider>,
    );
    expect(screen.queryByTestId("live-plan-card")).toBeNull();
    rerender(<AgentActivityCluster messages={messages} isTurnStreaming hasBodyBelow={false} />);
    expect(screen.queryByTestId("live-plan-card")).toBeNull();
  });
});
