import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { AgentActivityCluster } from "@/components/thread/AgentActivityCluster";
import { describeWorkingDirection, lastSentence } from "@/components/thread/activity/working-focus";
import { LivePlanContext, LiveRunStateContext } from "@/components/thread/live-plan-context";
import type { GoalPlanStep, RunState, ToolProgressEvent, UIMessage } from "@/lib/types";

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

const BASE_RUN_STATE: RunState = {
  state: "running",
  turn_id: "turn-parity",
  run_id: "run-parity",
  source_incarnation: "inc-parity",
  started_at: 1_800_000_000,
  can_stop: true,
  can_steer: true,
};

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
          runState={{ ...BASE_RUN_STATE, working_direction: "Checking the activity module" }}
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

  it("does not repeat the preceding inline note beside the timer", () => {
    render(
      <AgentActivityCluster
        messages={[]}
        fallbackDirectionNote="Inspect."
        runState={{ ...BASE_RUN_STATE, working_direction: "Inspect" }}
        isTurnStreaming
        hasBodyBelow={false}
      />,
    );
    expect(screen.getByText("Working")).toBeInTheDocument();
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
        <AgentActivityCluster
          messages={messages}
          runState={{ ...BASE_RUN_STATE, working_direction: "Build the status line" }}
          isTurnStreaming
          hasBodyBelow={false}
        />
      </LivePlanContext.Provider>,
    );
    const card = screen.getByTestId("live-plan-card");
    const items = within(card).getAllByRole("listitem");
    expect(items.map((item) => item.dataset.status)).toEqual(["completed", "in_progress", "pending"]);
    expect(items[1]).toHaveAttribute("aria-current", "step");
    expect(card.compareDocumentPosition(screen.getByRole("button", { name: /^Working/ }))
      & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("keeps the live header label stable when toggling expanded and collapsed", () => {
    render(
      <AgentActivityCluster
        messages={[toolRow("t1", [{
          phase: "start",
          call_id: "c-mcp",
          name: "mcp_comfy_generate_video",
          arguments: { workflow: "wan" },
        }])]}
        isTurnStreaming
        hasBodyBelow={false}
        mcpPresets={[{
          name: "comfy",
          display_name: "ComfyUI",
          category: "media",
          description: "",
          docs_url: "",
          transport: "stdio",
          requires: "",
          note: "",
          install_supported: true,
          installed: true,
          configured: true,
          available: true,
          status: "configured",
          logo_url: null,
          brand_color: null,
          required_fields: [],
          connection_summary: "",
        }]}
      />,
    );

    const toggle = screen.getByRole("button", { name: /Running ComfyUI · Generating video · wan/i });
    const initialText = toggle.textContent;
    expect(toggle).toHaveAttribute("aria-expanded", "false");

    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(toggle.textContent).toBe(initialText);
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

describe("server working_direction parity", () => {
  const baseRunState = BASE_RUN_STATE;

  it("prefers live server working_direction over local chat heuristic and context plan", () => {
    vi.useFakeTimers();
    try {
      const start = 1_800_000_000_000;
      vi.setSystemTime(start + 7_000);
      render(
        <LivePlanContext.Provider value={PLAN}>
          <LiveRunStateContext.Provider
            value={{
              ...baseRunState,
              working_direction: "Checking the RM 22,000.00 ceiling",
              direction_sequence: 3,
            }}
          >
            <AgentActivityCluster
              messages={[note("n1", "Stale client note.", { createdAt: start })]}
              isTurnStreaming
              hasBodyBelow={false}
              startedAtMs={start}
            />
          </LiveRunStateContext.Provider>
        </LivePlanContext.Provider>,
      );
      expect(
        screen.getByRole("button", { name: "Checking the RM 22,000.00 ceiling · 7s" }),
      ).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("clears direction on explicit null without reconstructing withheld text from chat", () => {
    vi.useFakeTimers();
    try {
      const start = 1_800_000_000_000;
      vi.setSystemTime(start + 9_000);
      render(
        <LivePlanContext.Provider value={PLAN}>
          <AgentActivityCluster
            messages={[note("n1", "Checking support.", { createdAt: start })]}
            runState={{
              ...baseRunState,
              working_direction: null,
              direction_sequence: 4,
            }}
            isTurnStreaming
            hasBodyBelow={false}
            startedAtMs={start}
          />
        </LivePlanContext.Provider>,
      );
      expect(screen.getByRole("button", { name: "Working · 9s" })).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("keeps the timer without repeating the current checklist step", () => {
    // A gateway with SuperAgent off never adds the field; the header stays as in base.
    vi.useFakeTimers();
    try {
      const start = 1_800_000_000_000;
      vi.setSystemTime(start + 4_000);
      const messages = [note("n1", "Reviewing proposal v1.2.3.", { createdAt: start })];
      render(
        <LivePlanContext.Provider value={PLAN}>
          <AgentActivityCluster
            messages={messages}
            runState={baseRunState}
            isTurnStreaming
            hasBodyBelow={false}
            startedAtMs={start}
          />
        </LivePlanContext.Provider>,
      );
      expect(screen.getByRole("button", { name: "Working · 4s" })).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("SuperAgent working header never leaks raw note content", () => {
  // The backend sanitizer (kohaku/agent/run_direction.py) fails closed and sends a
  // null direction for these; the header must not reconstruct one from the raw note.
  const UNSAFE_NOTES: Array<[string, string, string]> = [
    [
      "a URL carrying a token",
      "Checking the webhook. https://hooks.example.com/services/T000/B000?token=SENTINELURL123",
      "SENTINELURL123",
    ],
    [
      "an sk- API key",
      "Using key sk-proj-SENTINELKEY0123456789abcdef to call the API.",
      "SENTINELKEY",
    ],
    [
      "a Bearer Authorization header",
      "Sending Authorization: Bearer SENTINELBEARER.abc.def to the gateway.",
      "SENTINELBEARER",
    ],
    [
      "an exported environment secret",
      "Setting it up now.\n\nexport FOO=SENTINELEXPORT",
      "SENTINELEXPORT",
    ],
    [
      "a fenced code block",
      "Here is the plan.\n\n```sh\ncurl -H 'X-Api-Key: SENTINELFENCE' https://api.example.com\n```",
      "SENTINELFENCE",
    ],
  ];

  it.each(UNSAFE_NOTES)("shows Working instead of %s", (_label, content, sentinel) => {
    vi.useFakeTimers();
    try {
      const start = 1_800_000_000_000;
      vi.setSystemTime(start + 3_000);
      const unsafeStep: GoalPlanStep[] = [{ step: content, status: "in_progress" }];
      // The backend withheld it: an explicit null keeps the header generic.
      render(
        <LivePlanContext.Provider value={unsafeStep}>
          <AgentActivityCluster
            messages={[note("n1", content, { createdAt: start })]}
            runState={{ ...BASE_RUN_STATE, working_direction: null, direction_sequence: 1 }}
            isTurnStreaming
            hasBodyBelow={false}
            startedAtMs={start}
          />
        </LivePlanContext.Provider>,
      );
      expect(screen.getByRole("button", { name: "Working · 3s" }).textContent ?? "")
        .not.toContain(sentinel);
    } finally {
      vi.useRealTimers();
    }
  });

  it("still shows a plain safe sentence delivered as working_direction", () => {
    vi.useFakeTimers();
    try {
      const start = 1_800_000_000_000;
      vi.setSystemTime(start + 3_000);
      render(
        <AgentActivityCluster
          messages={[note("n1", "Checking how the plan reaches the header.", { createdAt: start })]}
          runState={{
            ...BASE_RUN_STATE,
            working_direction: "Checking how the plan reaches the header",
            direction_sequence: 1,
          }}
          isTurnStreaming
          hasBodyBelow={false}
          startedAtMs={start}
        />,
      );
      expect(
        screen.getByRole("button", { name: "Checking how the plan reaches the header · 3s" }),
      ).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });
});
