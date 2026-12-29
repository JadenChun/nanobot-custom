import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  assistantForkFlags,
  buildDisplayUnits,
  ThreadMessages,
  unitKeysForDisplay,
} from "@/components/thread/ThreadMessages";
import { preloadMarkdownText } from "@/components/MarkdownText";
import { LiveRunStateContext } from "@/components/thread/live-plan-context";
import type { RunState, UIMessage } from "@/lib/types";
import type { ReactNode } from "react";

/**
 * Supplies the gateway's sanitized `working_direction` the way ThreadShell does.
 * The working header never derives a direction from raw notes on the client.
 */
function serverDirection(initial: string | null = null) {
  const current = { direction: initial };
  const runState: Omit<RunState, "working_direction"> = {
    state: "running",
    turn_id: null,
    run_id: "run-live",
    source_incarnation: "inc-live",
    started_at: null,
    can_stop: true,
    can_steer: true,
  };
  return {
    wrapper: ({ children }: { children: ReactNode }) => (
      <LiveRunStateContext.Provider value={{ ...runState, working_direction: current.direction }}>
        {children}
      </LiveRunStateContext.Provider>
    ),
    set(direction: string | null) {
      current.direction = direction;
    },
  };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("ThreadMessages", () => {
  it("keeps the latest activity readable and collapsible when a run stops", async () => {
    await preloadMarkdownText();
    vi.useFakeTimers();
    const turnId = "stopped-activity";
    const details = "Checking which records support the assessment.";
    const messages: UIMessage[] = [
      { id: "prompt", role: "user", content: "Assess the evidence", turnId, createdAt: 1000 },
      { id: "thinking", role: "assistant", content: "", reasoning: details,
        isStreaming: true, reasoningStreaming: true, turnId, createdAt: 2000 },
    ];
    const { rerender } = render(<ThreadMessages messages={messages} isStreaming activeTurnId={turnId} />);
    expect(screen.getByText(details)).toBeVisible();

    rerender(<ThreadMessages messages={[
      messages[0],
      { ...messages[1], isStreaming: false, reasoningStreaming: false },
      { id: "stopped", role: "system", kind: "run_stopped", content: "", turnId, createdAt: 3000 },
    ]} />);
    act(() => vi.advanceTimersByTime(1000));
    expect(screen.getByText(details)).toBeVisible();
    const activity = screen.getByRole("button", { name: /^Worked/ });
    expect(activity).toHaveAttribute("aria-expanded", "true");
    fireEvent.click(activity);
    expect(activity).toHaveAttribute("aria-expanded", "false");
  });

  it("keeps one timer through interleaved work and freezes the full duration on completion", () => {
    vi.useFakeTimers();
    const startedAt = 1_800_000_000_000;
    const turnId = "staged-work";
    const search = 'web_search({"query":"stage handoff"})';
    const read = 'read_file({"path":"frame.png"})';
    const messages: UIMessage[] = [
      { id: "prompt", role: "user", content: "Inspect the clip", turnId, createdAt: startedAt },
      { id: "plan", role: "assistant", content: "Planning", turnId, createdAt: startedAt + 5_000 },
      { id: "search", role: "tool", kind: "trace", content: search, turnId, createdAt: startedAt + 10_000 },
      { id: "check", role: "assistant", content: "Checking", turnId, createdAt: startedAt + 18_000 },
      { id: "read", role: "tool", kind: "trace", content: read, turnId, createdAt: startedAt + 25_000 },
      { id: "write", role: "assistant", content: "Writing", turnId, createdAt: startedAt + 34_000 },
    ];
    vi.setSystemTime(startedAt + 7_000);
    const live = serverDirection();
    const { rerender } = render(
      <ThreadMessages messages={messages.slice(0, 2)} isStreaming activeTurnId={turnId} />,
      { wrapper: live.wrapper },
    );
    // Before the first activity row the pending fold already says "Working", so
    // the request never looks idle while it is processing.
    expect(screen.getByRole("status", { name: /^Working(?: · |$)/ })).toBeInTheDocument();

    act(() => { vi.advanceTimersByTime(10_000); });
    live.set("Planning");
    rerender(<ThreadMessages messages={messages.slice(0, 3)} isStreaming activeTurnId={turnId} />);
    // The server's direction for the progress note shows beside the timer.
    expect(screen.getByRole("button", { name: /^Planning · \d+s$/ })).toHaveAttribute("aria-expanded", "false");
    expect(screen.getByText("Planning", { selector: "p" })).toBeVisible();

    act(() => { vi.advanceTimersByTime(10_000); });
    live.set("Checking");
    rerender(<ThreadMessages messages={messages.slice(0, 5)} isStreaming activeTurnId={turnId} />);
    expect(screen.getAllByRole("button", { name: /^Checking · \d+s$/ })).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Searched the web" })).toHaveAttribute("aria-expanded", "false");
    expect(screen.getByText("Planning", { selector: "p" })).toBeVisible();
    expect(screen.getByText("Checking", { selector: "p" })).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: /^Checking · \d+s$/ }));
    const work = screen.getByTestId("agent-activity-scroll");
    expect(within(work).getByTestId("activity-read-file-reference")).toHaveTextContent("frame.png");

    act(() => { vi.advanceTimersByTime(10_000); });
    rerender(<ThreadMessages messages={messages} isStreaming activeTurnId={turnId} />);
    // The server keeps its last direction until it publishes another one.
    const tailStatus = screen.getByRole("status", { name: /^Checking(?: · |$)/ });
    expect(screen.queryByRole("button", { name: /^(?:Working|Checking)(?: · |$)/ })).toBeNull();
    expect(screen.getByText("Writing").compareDocumentPosition(tailStatus) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBe(Node.DOCUMENT_POSITION_FOLLOWING);

    rerender(<ThreadMessages messages={[
      ...messages.slice(0, -1),
      { ...messages[5], content: "Done", latencyMs: 42_000, createdAt: startedAt + 42_000 },
    ]} />);
    expect(screen.getByRole("button", { name: "Worked for 42s" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^Working(?: · |$)/ })).toBeNull();
    expect(screen.queryByRole("status", { name: /^Working(?: · |$)/ })).toBeNull();
    expect(screen.queryByRole("status", { name: /^Checking(?: · |$)/ })).toBeNull();
  });

  it("shows one historical duration for each completed run", () => {
    const startedAt = 1_800_000_000_000;
    const messages = [32_000, 72_000].flatMap((latencyMs, index): UIMessage[] => {
      const turnId = `history-${index}`;
      const time = startedAt + index * 100_000;
      return [
        { id: `${turnId}-prompt`, role: "user", content: `Prompt ${index}`, turnId, createdAt: time },
        { id: `${turnId}-tool`, role: "tool", kind: "trace", content: "search()", turnId, createdAt: time + 1_000 },
        { id: `${turnId}-answer`, role: "assistant", content: `Result ${index}`, turnId, latencyMs, createdAt: time + latencyMs },
      ];
    });
    render(<ThreadMessages messages={messages} />);
    expect(screen.getAllByRole("button", { name: /^Worked for / }).map((button) => button.textContent))
      .toEqual(["Worked for 32s", "Worked for 1m 12s"]);
  });

  it.each([0, -13_000, -14_000, -15_000, 15_000])(
    "keeps one live Working state through acknowledgement and output with %i ms server clock skew",
    (clockSkewMs) => {
      vi.useFakeTimers();
      const now = new Date("2026-08-13T10:00:05.000Z").getTime();
      vi.setSystemTime(now);
      const prompt: UIMessage = {
        id: "u-optimistic",
        role: "user",
        content: "check this",
        turnId: "turn-optimistic",
        turnPhase: "user",
        deliveryStatus: "sending",
        createdAt: now,
      };
      const { rerender } = render(
        <ThreadMessages
          messages={[prompt]}
          isStreaming
          activeTurnId="turn-optimistic"
        />,
      );

      expect(screen.getByRole("status", { name: /^Working(?: · |$)/ })).toBeInTheDocument();

      rerender(
        <ThreadMessages
          messages={[{ ...prompt, deliveryStatus: "accepted" }]}
          isStreaming
          activeTurnId="turn-optimistic"
          runStartedAt={(now + clockSkewMs) / 1000}
        />,
      );
      expect(screen.getByRole("status", { name: /^Working(?: · |$)/ })).toBeInTheDocument();
      act(() => { vi.advanceTimersByTime(1000); });

      rerender(
        <ThreadMessages
          messages={[
            { ...prompt, deliveryStatus: "accepted" },
            {
              id: "t-optimistic",
              role: "tool",
              kind: "trace",
              content: "web_search()",
              traces: ["web_search()"],
              turnId: "turn-optimistic",
              turnPhase: "activity",
              createdAt: now,
            },
          ]}
          isStreaming
          activeTurnId="turn-optimistic"
          runStartedAt={(now + clockSkewMs) / 1000}
        />,
      );

      expect(screen.getByRole("button", { name: /^Working(?: · |$)/ })).toBeInTheDocument();
    },
  );

  it("restores pending progress from the original prompt when guidance arrives", () => {
    vi.useFakeTimers();
    const now = 1_800_000_000_000;
    vi.setSystemTime(now);
    render(
      <ThreadMessages
        messages={[
          {
            id: "original", role: "user", content: "research this",
            turnId: "original-turn", createdAt: now - 30_000,
          },
          {
            id: "guidance", role: "user", content: "also check this",
            turnId: "guidance-turn", createdAt: now,
          },
        ]}
        isStreaming
        activeTurnId="original-turn"
        runStartedAt={(now - 43_000) / 1000}
      />,
    );
    expect(screen.getByRole("status", { name: /^Working(?: · |$)/ })).toBeInTheDocument();
  });

  it("opens child history from its canonical row and marks disconnected state unavailable", () => {
    const child = {
      child_session_key: "child-session",
      child_id: "child-id",
      profile: "research",
      state: "running",
      task_label: "Compare release notes",
      result_summary: null,
      runtime_generation: 2,
    };
    const onOpenChildHistory = vi.fn();
    render(
      <ThreadMessages
        messages={[{
          id: "child-row",
          role: "system",
          kind: "delegated_child",
          content: "",
          createdAt: 1,
          delegatedChild: child,
        }]}
        onOpenChildHistory={onOpenChildHistory}
        delegatedStatusAvailable={false}
      />,
    );

    expect(screen.getByText("Compare release notes")).toBeInTheDocument();
    expect(screen.getByText("Status unavailable (last known Working)")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Wait" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Steer" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Stop" })).not.toBeInTheDocument();

    const button = screen.getByRole("button", { name: "Inspect Compare release notes activity" });
    fireEvent.click(button);
    expect(onOpenChildHistory).toHaveBeenCalledWith(child, button);
  });

  it("keeps a mounted tail answer eagerly rendered on the next turn", () => {
    const completed: UIMessage[] = [
      { id: "u1", role: "user", content: "question", createdAt: 1 },
      { id: "a1", role: "assistant", content: "latest answer", createdAt: 2 },
    ];
    const { rerender } = render(
      <ThreadMessages messages={completed} isStreaming={false} />,
    );

    expect(screen.getByText("latest answer").closest(".thread-render-unit")).toBeNull();

    rerender(
      <ThreadMessages
        messages={[
          ...completed,
          { id: "u2", role: "user", content: "next question", createdAt: 3 },
        ]}
        isStreaming
      />,
    );

    expect(screen.getByText("latest answer").closest(".thread-render-unit")).toBeNull();
  });

  it("renders historical answers eagerly so estimated heights cannot shift the scroll position", () => {
    render(
      <ThreadMessages
        messages={[
          { id: "u1", role: "user", content: "old question", createdAt: 1 },
          { id: "a1", role: "assistant", content: "historical answer", createdAt: 2 },
          { id: "u2", role: "user", content: "latest question", createdAt: 3 },
        ]}
        isStreaming={false}
      />,
    );

    expect(screen.getByText("historical answer").closest(".thread-render-unit")).toBeNull();
  });

  it("preserves an answer's markdown tree across completion and the next prompt", async () => {
    await act(async () => {
      await preloadMarkdownText();
    });
    const turnId = "turn-1";
    const streaming: UIMessage[] = [
      {
        id: "u1",
        role: "user",
        content: "question",
        createdAt: 1,
        turnId,
        turnPhase: "prompt",
      },
      {
        id: "live-answer",
        role: "assistant",
        content: "stable final answer",
        createdAt: 2,
        isStreaming: true,
        turnId,
        turnPhase: "answer",
      },
    ];
    const { container, rerender } = render(
      <ThreadMessages messages={streaming} isStreaming />,
    );
    await waitFor(
      () => expect(container.querySelector(".markdown-content")).not.toBeNull(),
      { timeout: 3_000 },
    );
    const paragraph = screen.getByText("stable final answer").closest("p");
    expect(paragraph).not.toBeNull();

    rerender(
      <ThreadMessages
        messages={[
          streaming[0],
          {
            ...streaming[1],
            id: "canonical-answer",
            isStreaming: false,
          },
        ]}
        isStreaming={false}
      />,
    );

    expect(screen.getByText("stable final answer").closest("p")).toBe(paragraph);

    rerender(
      <ThreadMessages
        messages={[
          streaming[0],
          {
            ...streaming[1],
            id: "canonical-answer",
            isStreaming: false,
          },
          {
            id: "u2",
            role: "user",
            content: "next question",
            createdAt: 3,
            turnId: "turn-2",
            turnPhase: "prompt",
          },
        ]}
        isStreaming
      />,
    );

    expect(screen.getByText("stable final answer").closest("p")).toBe(paragraph);
  });

  it("moves live Markdown into activity when a later tool starts", async () => {
    await act(async () => {
      await preloadMarkdownText();
    });
    const turnId = "turn-live-order";
    const prompt: UIMessage = {
      id: "u-live",
      role: "user",
      content: "research this",
      createdAt: 1,
      turnId,
      turnPhase: "prompt",
      turnSeq: 0,
    };
    const commentary: UIMessage = {
      id: "a-commentary",
      role: "assistant",
      content: "**I will check that.**",
      createdAt: 2,
      isStreaming: true,
      turnId,
      turnPhase: "answer",
      turnSeq: 1,
    };
    const { rerender } = render(
      <ThreadMessages
        messages={[prompt, commentary]}
        isStreaming
        activeTurnId={turnId}
      />,
    );
    const paragraph = await screen.findByText("I will check that.");
    expect(paragraph.closest("[data-testid='activity-model-message']")).toBeNull();

    rerender(
      <ThreadMessages
        messages={[
          prompt,
          commentary,
          {
            id: "tool-live",
            role: "tool",
            kind: "trace",
            content: "web_search()",
            traces: ["web_search()"],
            createdAt: 3,
            turnId,
            turnPhase: "activity",
            turnSeq: 2,
          },
        ]}
        isStreaming
        activeTurnId={turnId}
      />,
    );

    const note = screen.getByText("I will check that.");
    expect(note.tagName).toBe("STRONG");
    expect(note.closest("[data-testid='activity-model-message']")).toBeNull();
    expect(screen.getAllByText("I will check that.")).toHaveLength(1);
    expect(screen.getByRole("button", { name: /^Working/ })).toHaveAttribute("aria-expanded", "false");
    expect(note.closest("[data-thread-display-unit]")?.querySelector("[data-assistant-footer]"))
      .toBeNull();
  });

  it("projects a turn in causal order independently of streaming state", () => {
    const turnId = "turn-causal-order";
    const messages: UIMessage[] = [
      {
        id: "u1",
        role: "user",
        content: "inspect this",
        turnId,
        turnPhase: "user",
        turnSeq: 0,
        createdAt: 1,
      },
      {
        id: "a1",
        role: "assistant",
        content: "I will inspect it.",
        turnId,
        turnPhase: "answer",
        turnSeq: 1,
        createdAt: 2,
      },
      {
        id: "a2",
        role: "assistant",
        content: "Inspection complete.",
        turnId,
        turnPhase: "answer",
        turnSeq: 4,
        createdAt: 5,
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "shell()",
        traces: ["shell()"],
        turnId,
        turnPhase: "activity",
        turnSeq: 2,
        createdAt: 3,
      },
      {
        id: "r1",
        role: "assistant",
        content: "",
        reasoning: "checking output",
        turnId,
        turnPhase: "reasoning",
        turnSeq: 3,
        createdAt: 4,
      },
    ];

    const units = buildDisplayUnits(messages);
    const order = (units: ReturnType<typeof buildDisplayUnits>) => units.map((unit) => (
      unit.type === "activity"
        ? `activity:${unit.messages.map((message) => message.id).join(",")}`
        : unit.message.id
    ));

    expect(order(units)).toEqual([
      "u1",
      "a1",
      "activity:t1,r1",
      "a2",
    ]);

    const { rerender } = render(
      <ThreadMessages messages={messages} isStreaming activeTurnId={turnId} />,
    );
    const firstAnswer = screen.getByText("I will inspect it.");
    const finalAnswer = screen.getByText("Inspection complete.");
    const earlierActivity = screen.getByRole("button", { name: "Ran command" });
    const tailWorking = screen.getByRole("status", { name: /^Working(?: · |$)/ });
    expect(firstAnswer.closest("[data-testid='activity-model-message']")).toBeNull();
    expect(firstAnswer.compareDocumentPosition(earlierActivity) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBeTruthy();
    expect(earlierActivity.compareDocumentPosition(finalAnswer) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBeTruthy();
    expect(finalAnswer.compareDocumentPosition(tailWorking) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBeTruthy();

    rerender(<ThreadMessages messages={messages} isStreaming={false} activeTurnId={null} />);
    const completedActivity = screen.getByRole("button", { name: /worked/i });
    expect(firstAnswer.compareDocumentPosition(completedActivity) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBeTruthy();
    expect(completedActivity.compareDocumentPosition(finalAnswer) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBeTruthy();
    expect(screen.queryByRole("status", { name: /^Working(?: · |$)/ })).toBeNull();
  });

  it("ignores a completed empty answer frame without splitting contiguous activity", () => {
    const turnId = "turn-empty-answer-frame";
    const segmentId = "activity-1";
    const messages: UIMessage[] = [
      {
        id: "user",
        role: "user",
        content: "reply ok, then check",
        turnId,
        turnPhase: "user",
        turnSeq: 1,
        createdAt: 1,
      },
      {
        id: "reasoning-before",
        role: "assistant",
        content: "",
        reasoning: "Planning confirmation",
        activitySegmentId: segmentId,
        turnId,
        turnPhase: "reasoning",
        turnSeq: 3,
        createdAt: 2,
      },
      {
        id: "ok",
        role: "assistant",
        content: "ok",
        reasoning: "Preparing first query",
        activitySegmentId: segmentId,
        turnId,
        turnPhase: "answer",
        turnSeq: 7,
        createdAt: 3,
      },
      {
        id: "first-tool",
        role: "tool",
        kind: "trace",
        content: "first()",
        traces: ["first()"],
        activitySegmentId: segmentId,
        turnId,
        turnPhase: "activity",
        turnSeq: 9,
        createdAt: 4,
      },
      {
        id: "empty-answer-frame",
        role: "assistant",
        content: "",
        isStreaming: false,
        turnId,
        turnPhase: "answer",
        turnSeq: 10,
        createdAt: 5,
      },
      {
        id: "second-tool",
        role: "tool",
        kind: "trace",
        content: "second()",
        traces: ["second()"],
        activitySegmentId: segmentId,
        turnId,
        turnPhase: "activity",
        turnSeq: 12,
        createdAt: 6,
      },
      {
        id: "final",
        role: "assistant",
        content: "finished",
        reasoning: "Summarizing result",
        activitySegmentId: segmentId,
        turnId,
        turnPhase: "answer",
        turnSeq: 113,
        createdAt: 7,
      },
    ];

    const units = buildDisplayUnits(messages);
    expect(units.map((unit) => (
      unit.type === "activity"
        ? `activity:${unit.messages.map((message) => message.id).join(",")}`
        : unit.message.id
    ))).toEqual([
      "user",
      "activity:reasoning-before,ok-reasoning",
      "ok",
      "activity:first-tool,second-tool,final-reasoning",
      "final",
    ]);
    expect(units.map((unit) => unit.sourceMessageCount)).toEqual([1, 1, 1, 3, 1]);

    render(<ThreadMessages messages={messages} isStreaming={false} />);
    const activity = screen.getByRole("button", { name: /^Worked/ });
    expect(activity).toHaveAttribute("aria-expanded", "false");
    expect(screen.getByText("ok")).toBeVisible();
    expect(activity.compareDocumentPosition(screen.getByText("finished")) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBeTruthy();
  });

  it("keeps empty frame source counts on the nearest visible unit", () => {
    const emptyFrame: UIMessage = {
      id: "empty",
      role: "assistant",
      content: "",
      isStreaming: false,
      turnPhase: "answer",
      createdAt: 2,
    };
    const answerUnits = buildDisplayUnits([
      { id: "a1", role: "assistant", content: "first", createdAt: 1 },
      emptyFrame,
      { id: "a2", role: "assistant", content: "second", createdAt: 3 },
    ]);
    expect(answerUnits).toMatchObject([{
      type: "message",
      message: { content: "first\n\nsecond" },
      sourceMessageCount: 3,
    }]);

    const emptyTurnUnits = buildDisplayUnits([
      { id: "user", role: "user", content: "hello", createdAt: 1 },
      emptyFrame,
    ]);
    expect(emptyTurnUnits).toMatchObject([{
      type: "message",
      message: { id: "user" },
      sourceMessageCount: 2,
    }]);

    const streamingUnits = buildDisplayUnits([{
      ...emptyFrame,
      id: "streaming-placeholder",
      isStreaming: true,
    }]);
    expect(streamingUnits).toMatchObject([{
      type: "activity",
      messages: [{ id: "streaming-placeholder" }],
      sourceMessageCount: 1,
    }]);
  });

  it("offers a follow-up action for text selected within one completed answer", async () => {
    const onQuoteSelection = vi.fn();
    render(
      <ThreadMessages
        messages={[{
          id: "a1",
          role: "assistant",
          content: "The selected answer excerpt",
          createdAt: 1,
        }]}
        isStreaming={false}
        onQuoteSelection={onQuoteSelection}
      />,
    );

    const textNode = screen.getByText("The selected answer excerpt").firstChild!;
    const range = document.createRange();
    range.setStart(textNode, 4);
    range.setEnd(textNode, 19);
    vi.spyOn(range, "getBoundingClientRect").mockReturnValue({
      left: 100,
      right: 240,
      top: 100,
      bottom: 120,
      width: 140,
      height: 20,
      x: 100,
      y: 100,
      toJSON: () => ({}),
    });
    const removeAllRanges = vi.fn();
    vi.spyOn(window, "getSelection").mockReturnValue({
      isCollapsed: false,
      rangeCount: 1,
      getRangeAt: () => range,
      toString: () => "selected answer",
      removeAllRanges,
    } as unknown as Selection);

    document.dispatchEvent(new Event("selectionchange"));
    const action = await screen.findByRole("button", { name: "Ask about this" });
    fireEvent.click(action);

    await waitFor(() => expect(onQuoteSelection).toHaveBeenCalledWith("selected answer"));
    expect(removeAllRanges).toHaveBeenCalled();
  });

  it("groups consecutive reasoning and tool rows into one timeline before the answer", () => {
    const messages: UIMessage[] = [
      {
        id: "r1",
        role: "assistant",
        content: "",
        reasoning: "thinking",
        reasoningStreaming: false,
        isStreaming: true,
        createdAt: Date.now(),
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "search()",
        traces: ["search()"],
        createdAt: Date.now(),
      },
      {
        id: "r2",
        role: "assistant",
        content: "",
        reasoning: "more thinking",
        reasoningStreaming: false,
        isStreaming: true,
        createdAt: Date.now(),
      },
      {
        id: "a1",
        role: "assistant",
        content: "final answer",
        createdAt: Date.now(),
      },
    ];

    const { container } = render(
      <ThreadMessages messages={messages} isStreaming={false} />,
    );
    const rows = Array.from(container.firstElementChild?.children ?? []);

    expect(rows).toHaveLength(2);
    expect(rows[0]).not.toHaveClass("mt-2", "mt-3", "mt-4", "mt-5");
    expect(rows[1]).toHaveClass("mt-3");
  });

  it("renders a fork boundary divider after the copied history", () => {
    const messages: UIMessage[] = [
      { id: "u1", role: "user", content: "original", createdAt: 1 },
      { id: "a1", role: "assistant", content: "first answer", createdAt: 2 },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "search()",
        traces: ["search()"],
        createdAt: 3,
      },
      { id: "a2", role: "assistant", content: "second answer", createdAt: 4 },
      { id: "u2", role: "user", content: "branch prompt", createdAt: 5 },
    ];

    const { container } = render(
      <ThreadMessages
        messages={messages}
        forkBoundaryMessageCount={4}
      />,
    );

    const rows = Array.from(container.firstElementChild?.children ?? []);
    const dividerIndex = rows.findIndex((row) => row.textContent?.includes("Forked from history"));
    const branchPromptIndex = rows.findIndex((row) => row.textContent?.includes("branch prompt"));
    expect(dividerIndex).toBeGreaterThan(0);
    expect(dividerIndex).toBe(branchPromptIndex - 1);
  });

  it("keeps turn unit keys stable across replayed ids and mutable turn sequence", () => {
    const liveUnits = buildDisplayUnits([
      { id: "optimistic-user", role: "user", content: "go", turnId: "turn-1", turnPhase: "user", turnSeq: 0, createdAt: 1 },
      {
        id: "live-a1",
        role: "assistant",
        content: "first answer slice",
        turnId: "turn-1",
        turnPhase: "answer",
        turnSeq: 2,
        createdAt: 2,
      },
      {
        id: "live-a2",
        role: "assistant",
        content: "second answer slice",
        turnId: "turn-1",
        turnPhase: "answer",
        turnSeq: 20,
        createdAt: 3,
      },
    ]);
    const replayUnits = buildDisplayUnits([
      { id: "replayed-user", role: "user", content: "go", turnId: "turn-1", turnPhase: "user", turnSeq: 10, createdAt: 10 },
      { id: "replayed-a1", role: "assistant", content: "first answer slice", turnId: "turn-1", turnPhase: "answer", turnSeq: 11, createdAt: 11 },
      { id: "replayed-a2", role: "assistant", content: "second answer slice", turnId: "turn-1", turnPhase: "answer", turnSeq: 99, createdAt: 12 },
    ]);

    expect(unitKeysForDisplay(liveUnits)).toEqual(unitKeysForDisplay(replayUnits));
    expect(unitKeysForDisplay(liveUnits)).toEqual([
      "turn-turn-1-user",
      "turn-turn-1-answer-1",
    ]);
  });

  it("keeps file edits inside the single activity surface for a turn", () => {
    const messages: UIMessage[] = [
      {
        id: "r1",
        role: "assistant",
        content: "",
        reasoning: "first pass",
        activitySegmentId: "seg-1",
        createdAt: 1,
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "edit_file()",
        traces: ["edit_file()"],
        fileEdits: [{
          call_id: "call-edit",
          tool: "edit_file",
          path: "foo.txt",
          phase: "end",
          added: 2,
          deleted: 1,
          status: "done",
        }],
        activitySegmentId: "seg-1",
        createdAt: 2,
      },
      {
        id: "r2",
        role: "assistant",
        content: "",
        reasoning: "second pass",
        activitySegmentId: "seg-2",
        createdAt: 3,
      },
    ];

    const units = buildDisplayUnits(messages);

    expect(units).toHaveLength(1);
    expect(units[0].type).toBe("activity");
    expect(units[0].type === "activity" ? units[0].messages.map((m) => m.id) : []).toEqual([
      "r1",
      "t1",
      "r2",
    ]);
  });

  it("keeps ordinary tool activity in one activity block across segment ids", () => {
    const messages: UIMessage[] = [
      {
        id: "r1",
        role: "assistant",
        content: "",
        reasoning: "first pass",
        activitySegmentId: "seg-1",
        createdAt: 1,
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "read_file()",
        traces: ["read_file()"],
        activitySegmentId: "seg-1",
        createdAt: 2,
      },
      {
        id: "r2",
        role: "assistant",
        content: "",
        reasoning: "second pass",
        activitySegmentId: "seg-2",
        createdAt: 3,
      },
      {
        id: "t2",
        role: "tool",
        kind: "trace",
        content: "grep()",
        traces: ["grep()"],
        activitySegmentId: "seg-2",
        createdAt: 4,
      },
    ];

    const units = buildDisplayUnits(messages);

    expect(units).toHaveLength(1);
    expect(units[0].type === "activity" ? units[0].messages.map((m) => m.id) : []).toEqual([
      "r1",
      "t1",
      "r2",
      "t2",
    ]);
  });

  it("keeps trailing activity after the completed assistant answer", () => {
    const messages: UIMessage[] = [
      {
        id: "r1",
        role: "assistant",
        content: "",
        reasoning: "I should do a fresh search.",
        activitySegmentId: "seg-1",
        createdAt: 1,
      },
      {
        id: "a1",
        role: "assistant",
        content: "Let me search the latest data.",
        createdAt: 2,
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "Searching query: HKUDS/nanobot GitHub stars",
        traces: ["Searching query: HKUDS/nanobot GitHub stars"],
        activitySegmentId: "seg-2",
        createdAt: 3,
      },
    ];

    const units = buildDisplayUnits(messages);

    expect(units).toHaveLength(3);
    expect(units[0].type === "activity" ? units[0].messages.map((m) => m.id) : []).toEqual([
      "r1",
    ]);
    expect(units[1]).toMatchObject({
      type: "message",
      message: {
        id: "a1",
        content: "Let me search the latest data.",
      },
    });
    expect(units[2].type === "activity" ? units[2].messages.map((m) => m.id) : []).toEqual([
      "t1",
    ]);
  });

  it("only marks the current activity timeline as live while streaming", () => {
    const messages: UIMessage[] = [
      {
        id: "r1",
        role: "assistant",
        content: "",
        reasoning: "first pass",
        reasoningStreaming: true,
        activitySegmentId: "seg-1",
        createdAt: 1,
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "edit_file()",
        traces: ["edit_file()"],
        fileEdits: [{
          call_id: "call-edit",
          tool: "edit_file",
          path: "foo.txt",
          phase: "start",
          added: 4,
          deleted: 1,
          approximate: true,
          status: "editing",
        }],
        activitySegmentId: "seg-1",
        createdAt: 2,
      },
      {
        id: "r2",
        role: "assistant",
        content: "",
        reasoning: "second pass",
        reasoningStreaming: true,
        activitySegmentId: "seg-2",
        createdAt: 3,
      },
    ];

    render(<ThreadMessages messages={messages} isStreaming />);

    expect(screen.getByLabelText(/editing foo\.txt/i)).toBeInTheDocument();
    expect(screen.queryByLabelText(/edited foo\.txt/i)).not.toBeInTheDocument();
  });

  it("anchors live activity to the user turn start", () => {
    vi.useFakeTimers();
    const startedAt = 1_700_000_000_000;
    vi.setSystemTime(startedAt + 230_000);
    const messages: UIMessage[] = [
      {
        id: "u1",
        role: "user",
        content: "run it",
        turnId: "turn-1",
        turnPhase: "user",
        turnSeq: 1,
        createdAt: startedAt,
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "exec()",
        traces: ["exec()"],
        turnId: "turn-1",
        turnPhase: "activity",
        turnSeq: 2,
        createdAt: startedAt + 220_000,
      },
    ];

    const units = buildDisplayUnits(messages);

    expect(
      units[1].type === "activity" ? units[1].startedAtMs : undefined,
    ).toBe(startedAt);

    render(<ThreadMessages messages={messages} isStreaming />);

    expect(screen.getByRole("button", { name: /^Working(?: · |$)/ })).toBeInTheDocument();
  });

  it("keeps the original turn start after guidance and more activity", () => {
    vi.useFakeTimers();
    const startedAt = 1_700_000_000_000;
    vi.setSystemTime(startedAt + 300_000);
    const messages: UIMessage[] = [
      {
        id: "u-original",
        role: "user",
        content: "research this",
        turnId: "turn-original",
        turnPhase: "user",
        turnSeq: 0,
        createdAt: startedAt,
      },
      {
        id: "t-original",
        role: "tool",
        kind: "trace",
        content: "web_search()",
        traces: ["web_search()"],
        turnId: "turn-original",
        turnPhase: "activity",
        turnSeq: 1,
        createdAt: startedAt + 500,
      },
      {
        id: "a-original",
        role: "assistant",
        content: "Continuing the search.",
        latencyMs: 1_000,
        turnId: "turn-original",
        turnPhase: "answer",
        turnSeq: 2,
        createdAt: startedAt + 1_000,
      },
      {
        id: "u-guidance",
        role: "user",
        content: "How is it going?",
        turnId: "turn-guidance",
        turnPhase: "user",
        turnSeq: 0,
        createdAt: startedAt + 310_000,
      },
      {
        id: "t-after-guidance",
        role: "tool",
        kind: "trace",
        content: "read_file()",
        turnId: "turn-original",
        turnSeq: 3,
        createdAt: startedAt + 315_000,
      },
    ];

    const renderRun = (visibleMessages: UIMessage[]) => (
      <ThreadMessages messages={visibleMessages} isStreaming activeTurnId="turn-original"
        runStartedAt={startedAt / 1000} />
    );
    const { rerender } = render(renderRun(messages.slice(0, 3)));
    expect(screen.getByRole("status", { name: /^Working(?: · |$)/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Searched the web" })).toBeInTheDocument();

    act(() => { vi.advanceTimersByTime(20_000); });
    rerender(renderRun(messages));
    // Guidance and later work move the live fold to the bottom; the state is
    // named once, so the transcript cannot show two progress claims at once.
    expect(screen.getAllByRole("button", { name: /^Working(?: · |$)/ })).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Searched the web" })).toBeInTheDocument();
  });

  it("folds final answer reasoning into the preceding activity timeline", () => {
    const messages: UIMessage[] = [
      {
        id: "r1",
        role: "assistant",
        content: "",
        reasoning: "search plan",
        reasoningStreaming: false,
        createdAt: 1,
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "web_search()",
        traces: ["web_search()"],
        createdAt: 2,
      },
      {
        id: "a1",
        role: "assistant",
        content: "final answer",
        reasoning: "summarize results",
        reasoningStreaming: false,
        latencyMs: 9_200,
        createdAt: 3,
      },
    ];

    const units = buildDisplayUnits(messages);

    expect(units).toHaveLength(2);
    expect(units[0]).toMatchObject({ type: "activity" });
    expect(units[0].type === "activity" ? units[0].messages.map((m) => m.id) : []).toEqual([
      "r1",
      "t1",
      "a1-reasoning",
    ]);
    expect(units[0].type === "activity" ? units[0].messages.at(-1)?.latencyMs : undefined).toBe(9_200);
    expect(units[1]).toMatchObject({
      type: "message",
      message: {
        id: "a1",
        content: "final answer",
      },
    });
    if (units[1].type === "message") {
      expect(units[1].message).not.toHaveProperty("reasoning");
    }

    render(<ThreadMessages messages={messages} isStreaming={false} />);
    expect(screen.queryByRole("button", { name: /^thinking$/i })).not.toBeInTheDocument();
    expect(screen.getByText("Worked for 9s")).toBeInTheDocument();
    expect(screen.getByText("final answer")).toBeInTheDocument();
  });

  it("uses final turn latency when an earlier reasoning segment has its own latency", () => {
    const messages: UIMessage[] = [
      {
        id: "r1",
        role: "assistant",
        content: "",
        reasoning: "plan",
        reasoningStreaming: false,
        latencyMs: 3_000,
        createdAt: 1,
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "shell()",
        traces: ["shell()"],
        createdAt: 2,
      },
      {
        id: "a1",
        role: "assistant",
        content: "done",
        latencyMs: 20_000,
        createdAt: 3,
      },
    ];

    const units = buildDisplayUnits(messages);

    expect(units[0].type === "activity" ? units[0].turnLatencyMs : undefined).toBe(20_000);

    render(<ThreadMessages messages={messages} isStreaming={false} />);
    expect(screen.getByText("Worked for 20s")).toBeInTheDocument();
    expect(screen.queryByText("Worked for 3s")).not.toBeInTheDocument();
  });

  it("keeps a streamed answer outside late activity when the prompt snapshot is absent", () => {
    const messages: UIMessage[] = [
      {
        id: "t0",
        role: "tool",
        kind: "trace",
        content: "Thinking",
        traces: ["Thinking"],
        activitySegmentId: "seg-live",
        createdAt: 1,
      },
      {
        id: "a1",
        role: "assistant",
        content: "partial answer",
        isStreaming: true,
        createdAt: 2,
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "Reading api.github.com/repos/NousResearch/hermes-agent",
        traces: ["Reading api.github.com/repos/NousResearch/hermes-agent"],
        activitySegmentId: "seg-live",
        createdAt: 3,
      },
    ];

    const units = buildDisplayUnits(messages);

    expect(units).toHaveLength(3);
    expect(units[0].type === "activity" ? units[0].messages.map((m) => m.id) : []).toEqual([
      "t0",
    ]);
    expect(units[1]).toMatchObject({
      type: "message",
      message: { id: "a1", content: "partial answer" },
    });
    expect(units[2].type === "activity" ? units[2].messages.map((m) => m.id) : []).toEqual([
      "t1",
    ]);

    render(<ThreadMessages messages={messages} isStreaming />);

    const answer = screen.getByText("partial answer");
    const liveActivity = screen.getByRole("button", { name: /working/i });
    expect(answer.closest("[data-testid='activity-model-message']")).toBeNull();
    expect(answer.compareDocumentPosition(liveActivity) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("keeps late activity after a completed assistant answer", () => {
    const messages: UIMessage[] = [
      {
        id: "r1",
        role: "assistant",
        content: "",
        reasoning: "checking weather",
        activitySegmentId: "seg-late",
        createdAt: 1,
      },
      {
        id: "a1",
        role: "assistant",
        content: "Hong Kong is hot today.",
        latencyMs: 161_000,
        createdAt: 2,
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "Reading hko.gov.hk/en/wxinfo/currwx/current.htm",
        traces: ["Reading hko.gov.hk/en/wxinfo/currwx/current.htm"],
        activitySegmentId: "seg-late",
        createdAt: 3,
      },
    ];

    const units = buildDisplayUnits(messages);

    expect(units).toHaveLength(3);
    expect(units[0].type === "activity" ? units[0].messages.map((m) => m.id) : []).toEqual(["r1"]);
    expect(units[1]).toMatchObject({
      type: "message",
      message: {
        id: "a1",
        content: "Hong Kong is hot today.",
      },
    });
    expect(units[2].type === "activity" ? units[2].messages.map((m) => m.id) : []).toEqual(["t1"]);

    render(<ThreadMessages messages={messages} isStreaming={false} />);

    const answer = screen.getByText("Hong Kong is hot today.");
    const laterActivity = screen.getAllByRole("button", { name: /worked/i }).at(-1);
    expect(laterActivity).toBeTruthy();
    expect(answer.compareDocumentPosition(laterActivity!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("keeps completed web-search activity on both sides of an answer", () => {
    const messages: UIMessage[] = [
      {
        id: "user",
        role: "user",
        content: "最近科隆major开打了，你知道不？",
        createdAt: 1,
      },
      {
        id: "thought",
        role: "assistant",
        content: "",
        reasoning: "I should verify the current event details.",
        activitySegmentId: "seg-major",
        createdAt: 2,
      },
      {
        id: "answer",
        role: "assistant",
        content: "知道，IEM Cologne Major 2026 今天开打了。",
        latencyMs: 18_000,
        createdAt: 3,
      },
      {
        id: "web",
        role: "tool",
        kind: "trace",
        content: "Searching query: 2026 Cologne Major esports started 科隆 Major 开打了 2026",
        traces: ["Searching query: 2026 Cologne Major esports started 科隆 Major 开打了 2026"],
        activitySegmentId: "seg-major",
        createdAt: 4,
      },
    ];

    render(<ThreadMessages messages={messages} isStreaming={false} />);

    const activities = screen.getAllByRole("button", { name: /^(?:Activity|Worked)/ });
    const answer = screen.getByText("知道，IEM Cologne Major 2026 今天开打了。");
    expect(activities).toHaveLength(2);
    expect(activities[0].compareDocumentPosition(answer) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(answer.compareDocumentPosition(activities[1]) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("preserves a completed prior turn's order while the next turn is streaming", () => {
    const messages: UIMessage[] = [
      {
        id: "thought",
        role: "assistant",
        content: "",
        reasoning: "I should verify the current event details.",
        activitySegmentId: "seg-major",
        createdAt: 1,
      },
      {
        id: "answer",
        role: "assistant",
        content: "Yep — IEM Cologne Major 2026 is in Cologne.",
        latencyMs: 20_000,
        createdAt: 2,
      },
      {
        id: "web",
        role: "tool",
        kind: "trace",
        content: "Searching query: site:counter-strike.net majors 2026",
        traces: ["Searching query: site:counter-strike.net majors 2026"],
        activitySegmentId: "seg-major",
        createdAt: 3,
      },
      {
        id: "next-user",
        role: "user",
        content: "看一下目前的赛果，整个表哥",
        createdAt: 4,
      },
    ];

    const units = buildDisplayUnits(messages);

    expect(units).toHaveLength(4);
    expect(units[0].type === "activity" ? units[0].messages.map((m) => m.id) : []).toEqual([
      "thought",
    ]);
    expect(units[1]).toMatchObject({
      type: "message",
      message: { id: "answer" },
    });
    expect(units[2].type === "activity" ? units[2].messages.map((m) => m.id) : []).toEqual([
      "web",
    ]);
    expect(units[3]).toMatchObject({
      type: "message",
      message: { id: "next-user" },
    });
  });

  it("orders live turn activity by causal turn sequence before the final answer", () => {
    const messages: UIMessage[] = [
      {
        id: "web-1",
        role: "tool",
        kind: "trace",
        content: "Searching query: 2026 Counter-Strike 2 Major location",
        traces: ["Searching query: 2026 Counter-Strike 2 Major location"],
        turnId: "turn-major",
        turnSeq: 3,
        activitySegmentId: "seg-1",
        createdAt: 1,
      },
      {
        id: "answer",
        role: "assistant",
        content: "Yep — IEM Cologne Major 2026 is in Cologne.",
        isStreaming: true,
        turnId: "turn-major",
        turnSeq: 84,
        createdAt: 3,
      },
      {
        id: "web-2",
        role: "tool",
        kind: "trace",
        content: "Searching query: site:counter-strike.net majors 2026",
        traces: ["Searching query: site:counter-strike.net majors 2026"],
        turnId: "turn-major",
        turnSeq: 83,
        activitySegmentId: "seg-2",
        createdAt: 2,
      },
    ];

    const units = buildDisplayUnits(messages);

    expect(units).toHaveLength(2);
    expect(units[0].type === "activity" ? units[0].messages.map((m) => m.id) : []).toEqual([
      "web-1",
      "web-2",
    ]);
    expect(units[1]).toMatchObject({
      type: "message",
      message: { id: "answer" },
    });
  });

  it("renders interrupted pre-tool text as activity before the final answer", () => {
    const messages: UIMessage[] = [
      {
        id: "prelude",
        role: "assistant",
        content: "",
        reasoning: "I will inspect first.",
        isStreaming: false,
        activitySegmentId: "seg-1",
        createdAt: 1,
      },
      {
        id: "tool",
        role: "tool",
        kind: "trace",
        content: 'exec({"cmd":"ls"})',
        traces: ['exec({"cmd":"ls"})'],
        activitySegmentId: "seg-1",
        createdAt: 2,
      },
      {
        id: "final",
        role: "assistant",
        content: "Done. Open index.html to play.",
        createdAt: 3,
      },
    ];

    const units = buildDisplayUnits(messages);

    expect(units).toHaveLength(2);
    expect(units[0].type === "activity" ? units[0].messages.map((m) => m.id) : []).toEqual([
      "prelude",
      "tool",
    ]);
    expect(units[1]).toMatchObject({
      type: "message",
      message: {
        id: "final",
        content: "Done. Open index.html to play.",
      },
    });
  });

  it("passes assistant turn latency to the preceding completed activity timeline", () => {
    const messages: UIMessage[] = [
      {
        id: "r1",
        role: "assistant",
        content: "",
        reasoning: "search plan",
        reasoningStreaming: false,
        createdAt: 1,
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "web_search()",
        traces: ["web_search()"],
        createdAt: 1,
      },
      {
        id: "a1",
        role: "assistant",
        content: "final answer",
        latencyMs: 14_800,
        createdAt: 1,
      },
    ];

    render(<ThreadMessages messages={messages} isStreaming={false} />);

    expect(screen.getByText("Worked for 15s")).toBeInTheDocument();
    expect(screen.queryByText("Worked for 0s")).not.toBeInTheDocument();
  });

  it("folds pre-tool prose without adding a second copy or fork action", () => {
    const messages: UIMessage[] = [
      {
        id: "early",
        role: "assistant",
        content: "starting…",
        createdAt: 1,
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "search()",
        traces: ["search()"],
        createdAt: 2,
      },
      {
        id: "late",
        role: "assistant",
        content: "final reply",
        createdAt: 3,
      },
    ];

    const units = buildDisplayUnits(messages);
    expect(units).toHaveLength(3);
    expect(units[0]).toMatchObject({
      type: "message",
      message: { id: "early", content: "starting…", isStreaming: false },
      sourceMessageCount: 1,
    });
    expect(units[1]).toMatchObject({
      type: "activity",
      messages: [{ id: "t1" }],
      sourceMessageCount: 1,
    });
    expect(units[2]).toMatchObject({
      type: "message",
      message: { id: "late", content: "final reply" },
      sourceMessageCount: 1,
    });

    render(
      <ThreadMessages
        messages={messages}
        isStreaming={false}
        onForkFromMessage={vi.fn()}
      />,
    );

    expect(screen.getAllByRole("button", { name: "Copy" })).toHaveLength(1);
    expect(screen.getAllByRole("button", { name: "Fork" })).toHaveLength(1);
    const note = screen.getByText("starting…");
    expect(note).toBeVisible();
    expect(note.closest("[data-testid='activity-model-message']")).toBeNull();
    expect(note.closest("[data-thread-display-unit]")?.querySelector("[data-assistant-footer]")).toBeNull();
    expect(screen.getByText("final reply").closest("[data-testid='activity-model-message']")).toBeNull();
  });

  it("keeps a media-only answer slice outside the activity surface", () => {
    const messages: UIMessage[] = [
      {
        id: "early",
        role: "assistant",
        content: "generated the file",
        turnPhase: "answer",
        createdAt: 1,
      },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "write_file()",
        traces: ["write_file()"],
        turnPhase: "activity",
        createdAt: 2,
      },
      {
        id: "attachment",
        role: "assistant",
        content: "",
        media: [{ kind: "file", url: "/api/media/result.csv", name: "result.csv" }],
        turnPhase: "answer",
        isStreaming: false,
        createdAt: 3,
      },
    ];

    const units = buildDisplayUnits(messages);

    expect(units).toHaveLength(3);
    expect(units[0]).toMatchObject({
      type: "message",
      message: { id: "early", content: "generated the file", isStreaming: false },
    });
    expect(units[1]).toMatchObject({
      type: "activity",
      messages: [{ id: "t1" }],
    });
    expect(units[2]).toMatchObject({
      type: "message",
      message: {
        id: "attachment",
        content: "",
        media: [{ kind: "file", url: "/api/media/result.csv", name: "result.csv" }],
      },
      sourceMessageCount: 1,
    });

    render(<ThreadMessages messages={messages} isStreaming={false} />);
    expect(screen.getByText("result.csv")).toBeInTheDocument();
  });

  it("hides current turn actions until turn_end", () => {
    const activeTurnId = "turn-2";
    const messages: UIMessage[] = [
      { id: "u1", role: "user", content: "old question", turnId: "turn-1", createdAt: 1 },
      { id: "a1", role: "assistant", content: "old answer", turnId: "turn-1", createdAt: 2 },
      { id: "u2", role: "user", content: "new question", turnId: activeTurnId, createdAt: 3 },
      {
        id: "a2",
        role: "assistant",
        content: "first answer slice",
        turnId: activeTurnId,
        createdAt: 4,
      },
      {
        id: "t2",
        role: "tool",
        kind: "trace",
        content: "search()",
        traces: ["search()"],
        turnId: activeTurnId,
        createdAt: 5,
      },
      {
        id: "a3",
        role: "assistant",
        content: "second answer slice",
        turnId: activeTurnId,
        createdAt: 6,
      },
    ];
    const props = { messages, onForkFromMessage: vi.fn() };
    const { container, rerender } = render(
      <ThreadMessages {...props} isStreaming activeTurnId={activeTurnId} />,
    );

    expect(container.querySelectorAll('[data-assistant-footer] [aria-label="Copy"]')).toHaveLength(1);
    expect(container.querySelectorAll('[data-assistant-footer] [aria-label="Fork"]')).toHaveLength(1);

    rerender(<ThreadMessages {...props} isStreaming={false} activeTurnId={null} />);

    expect(container.querySelectorAll('[data-assistant-footer] [aria-label="Copy"]')).toHaveLength(2);
    expect(container.querySelectorAll('[data-assistant-footer] [aria-label="Fork"]')).toHaveLength(2);
  });

  it("keeps active turn actions hidden across guidance and failed user rows", () => {
    const activeTurnId = "turn-active";
    const messages: UIMessage[] = [
      { id: "old-user", role: "user", content: "old question", turnId: "turn-old", createdAt: 1 },
      { id: "old", role: "assistant", content: "old answer", turnId: "turn-old", createdAt: 2 },
      { id: "active-user", role: "user", content: "new question", turnId: activeTurnId, createdAt: 3 },
      { id: "live", role: "assistant", content: "live slice", createdAt: 4 },
      { id: "guide", role: "user", content: "focus", turnId: "turn-guide", createdAt: 5 },
      {
        id: "failed",
        role: "user",
        content: "retry",
        turnId: "turn-failed",
        deliveryStatus: "failed",
        createdAt: 6,
      },
    ];
    const { container } = render(
      <ThreadMessages
        messages={messages}
        isStreaming
        activeTurnId={activeTurnId}
        onForkFromMessage={vi.fn()}
      />,
    );

    expect(container.querySelectorAll('[data-assistant-footer] [aria-label="Copy"]')).toHaveLength(1);
    expect(container.querySelectorAll('[data-assistant-footer] [aria-label="Fork"]')).toHaveLength(1);
  });

  it("only hides the active assistant-only automation turn", () => {
    const { container } = render(
      <ThreadMessages
        messages={[
          { id: "old", role: "assistant", content: "old answer", turnId: "turn-old", createdAt: 1 },
          {
            id: "automation",
            role: "assistant",
            content: "automation result",
            turnId: "turn-automation",
            createdAt: 2,
          },
        ]}
        isStreaming
        activeTurnId="turn-automation"
        onForkFromMessage={vi.fn()}
      />,
    );

    expect(container.querySelectorAll('[data-assistant-footer] [aria-label="Copy"]')).toHaveLength(1);
    expect(container.querySelectorAll('[data-assistant-footer] [aria-label="Fork"]')).toHaveLength(0);
  });

  it("falls back to the latest user boundary for untagged active slices", () => {
    const { container } = render(
      <ThreadMessages
        messages={[
          { id: "user", role: "user", content: "question", createdAt: 1 },
          { id: "live", role: "assistant", content: "live slice", createdAt: 2 },
        ]}
        isStreaming
        activeTurnId="turn-active"
        onForkFromMessage={vi.fn()}
      />,
    );

    expect(container.querySelector('[data-assistant-footer] [aria-label="Copy"]'))
      .not.toBeInTheDocument();
    expect(container.querySelector('[data-assistant-footer] [aria-label="Fork"]'))
      .not.toBeInTheDocument();
  });

  it("falls back to the latest user boundary while the active turn id is pending", () => {
    const { container } = render(
      <ThreadMessages
        messages={[
          { id: "old-user", role: "user", content: "old question", turnId: "old", createdAt: 1 },
          { id: "old", role: "assistant", content: "old answer", turnId: "old", createdAt: 2 },
          { id: "new-user", role: "user", content: "new question", turnId: "new", createdAt: 3 },
          { id: "live", role: "assistant", content: "live slice", turnId: "new", createdAt: 4 },
        ]}
        isStreaming
        activeTurnId={null}
        onForkFromMessage={vi.fn()}
      />,
    );

    expect(container.querySelectorAll('[data-assistant-footer] [aria-label="Copy"]'))
      .toHaveLength(1);
    expect(container.querySelectorAll('[data-assistant-footer] [aria-label="Fork"]'))
      .toHaveLength(1);
  });

  it("projects adjacent assistant text slices into one answer", () => {
    const messages: UIMessage[] = [
      { id: "a1", role: "assistant", content: "part one", createdAt: 1 },
      { id: "a2", role: "assistant", content: "part two", createdAt: 2 },
    ];
    render(<ThreadMessages messages={messages} isStreaming={false} />);
    expect(screen.getAllByRole("button", { name: "Copy" })).toHaveLength(1);
    expect(screen.getByText("part one")).toBeInTheDocument();
    expect(screen.getByText("part two")).toBeInTheDocument();
  });

  it("does not count failed optimistic messages in assistant fork indices", () => {
    const onForkFromMessage = vi.fn();
    const messages: UIMessage[] = [
      { id: "u1", role: "user", content: "one", createdAt: 1 },
      { id: "a1", role: "assistant", content: "answer one", createdAt: 2 },
      {
        id: "u-failed",
        role: "user",
        content: "not persisted",
        deliveryStatus: "failed",
        createdAt: 3,
      },
      { id: "u2", role: "user", content: "two", createdAt: 4 },
      { id: "a2", role: "assistant", content: "answer two", createdAt: 5 },
    ];

    render(
      <ThreadMessages
        messages={messages}
        isStreaming={false}
        onForkFromMessage={onForkFromMessage}
      />,
    );

    fireEvent.click(screen.getAllByRole("button", { name: "Fork" }).at(-1)!);
    expect(onForkFromMessage).toHaveBeenCalledWith(2);
  });

  it("uses turn ids as activity grouping boundaries when available", () => {
    const units = buildDisplayUnits([
      { id: "u1", role: "user", content: "one", turnId: "turn-1", createdAt: 1 },
      { id: "a1", role: "assistant", content: "answer one", turnId: "turn-1", createdAt: 2 },
      {
        id: "t2",
        role: "tool",
        kind: "trace",
        content: "search()",
        traces: ["search()"],
        turnId: "turn-2",
        createdAt: 3,
      },
      { id: "a2", role: "assistant", content: "answer two", turnId: "turn-2", createdAt: 4 },
    ]);

    expect(units.map((unit) => unit.type === "message" ? unit.message.id : "activity")).toEqual([
      "u1",
      "a1",
      "activity",
      "a2",
    ]);
  });

  it("computes final assistant fork flags with user-boundary semantics", () => {
    const units = buildDisplayUnits([
      { id: "u1", role: "user", content: "one", createdAt: 1 },
      { id: "a1", role: "assistant", content: "draft", createdAt: 2 },
      {
        id: "t1",
        role: "tool",
        kind: "trace",
        content: "tool()",
        traces: ["tool()"],
        createdAt: 3,
      },
      { id: "a2", role: "assistant", content: "final", createdAt: 4 },
      { id: "u2", role: "user", content: "two", createdAt: 5 },
      { id: "a3", role: "assistant", content: "next", createdAt: 6 },
    ]);

    const flags = assistantForkFlags(units);
    const assistantFlags = units
      .map((unit, index) =>
        unit.type === "message" && unit.message.role === "assistant"
          ? [unit.message.id, flags[index]]
          : null,
      )
      .filter(Boolean);

    expect(assistantFlags).toEqual([
      ["a1", false],
      ["a2", true],
      ["a3", true],
    ]);
  });

  it("keeps compaction notices out of assistant fork selection", () => {
    const units = buildDisplayUnits([
      { id: "u1", role: "user", content: "one", createdAt: 1 },
      { id: "a1", role: "assistant", content: "answer", createdAt: 2 },
      {
        id: "compaction-1",
        role: "assistant",
        content: "",
        kind: "compaction",
        createdAt: 3,
        compaction: {
          id: "compact-1",
          phase: "succeeded",
        },
      },
    ]);

    const flags = assistantForkFlags(units);
    expect(units.map((unit, index) => [
      unit.type === "message" ? unit.message.id : "activity",
      flags[index],
    ])).toEqual([
      ["u1", true],
      ["a1", true],
      ["compaction-1", false],
    ]);
  });

  it("keeps activity display unit keys stable across reasoning vs page-relative activitySegmentId", () => {
    const liveUnits = buildDisplayUnits([
      { id: "u1", role: "user", content: "q", turnId: "t-1", createdAt: 1 },
      {
        id: "r1",
        role: "assistant",
        content: "",
        reasoning: "thinking",
        turnId: "t-1",
        turnPhase: "reasoning",
        createdAt: 2,
      },
      { id: "a1", role: "assistant", content: "a", turnId: "t-1", createdAt: 3 },
    ]);
    const pagedReplayUnits = buildDisplayUnits([
      { id: "u1", role: "user", content: "q", turnId: "t-1", createdAt: 1 },
      {
        id: "tr1",
        role: "tool",
        kind: "trace",
        content: "search()",
        traces: ["search()"],
        turnId: "t-1",
        turnPhase: "activity",
        activitySegmentId: "activity-14",
        createdAt: 2,
      },
      { id: "a1", role: "assistant", content: "a", turnId: "t-1", createdAt: 3 },
    ]);

    expect(unitKeysForDisplay(liveUnits)).toEqual(unitKeysForDisplay(pagedReplayUnits));
    expect(unitKeysForDisplay(liveUnits)[1]).toBe("turn-t-1-activity-1");
  });

  it("keeps live ComfyUI MCP progress below the note in the same fold", () => {
    vi.useFakeTimers();
    const startedAt = 1_800_000_000_000;
    const turnId = "turn-comfy";
    vi.setSystemTime(startedAt + 45_000);

    const prompt: UIMessage = {
      id: "u1",
      role: "user",
      content: "Render style probes for video #2",
      turnId,
      turnPhase: "user",
      turnSeq: 0,
      createdAt: startedAt,
    };
    const inspectTrace: UIMessage = {
      id: "t1",
      role: "tool",
      kind: "trace",
      content: 'read_file({"path":"tiktok-test/v1look/montage.png"})',
      traces: ['read_file({"path":"tiktok-test/v1look/montage.png"})'],
      turnId,
      turnPhase: "activity",
      turnSeq: 1,
      createdAt: startedAt + 5_000,
    };
    const intermediate: UIMessage = {
      id: "a1",
      role: "assistant",
      content: "Checked the project state first. Rendering style probes now.",
      isStreaming: true,
      turnId,
      turnPhase: "answer",
      turnSeq: 2,
      createdAt: startedAt + 30_000,
    };
    const comfyTrace: UIMessage = {
      id: "t2",
      role: "tool",
      kind: "trace",
      content: 'mcp_comfy_generate_image({"workflow":"flux"})',
      traces: ['mcp_comfy_generate_image({"workflow":"flux"})'],
      toolEvents: [
        {
          phase: "start",
          call_id: "comfy-1",
          name: "mcp_comfy_generate_image",
          arguments: { workflow: "flux" },
        },
        {
          phase: "progress",
          call_id: "comfy-1",
          name: "mcp_comfy_generate_image",
          arguments: { workflow: "flux" },
          progress: 45,
          total: 100,
          message: "Sampling step 9/20",
        },
      ],
      turnId,
      turnPhase: "activity",
      turnSeq: 3,
      createdAt: startedAt + 50_000,
    };
    const finalAnswer: UIMessage = {
      id: "a2",
      role: "assistant",
      content: "All three style probes are ready.",
      latencyMs: 188_000,
      turnId,
      turnPhase: "answer",
      turnSeq: 4,
      createdAt: startedAt + 188_000,
    };

    const mcpPresets = [{ name: "comfy", display_name: "ComfyUI" }];
    const live = serverDirection();
    const { rerender } = render(
      <ThreadMessages
        messages={[prompt, inspectTrace, intermediate]}
        isStreaming
        activeTurnId={turnId}
        runStartedAt={startedAt / 1000}
        mcpPresets={mcpPresets}
      />,
      { wrapper: live.wrapper },
    );

    // Phase 2: after intermediate commentary and before the ComfyUI tool trace
    // arrives, earlier inspection shows its contextual summary above the text and Working stays at the bottom.
    const earlierFold = screen.getByRole("button", { name: "Explored file" });
    const commentary = screen.getByText("Checked the project state first. Rendering style probes now.");
    const pendingBottom = screen.getByRole("status", { name: "Working · 45s" });
    expect(earlierFold.compareDocumentPosition(commentary) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBeTruthy();
    expect(commentary.compareDocumentPosition(pendingBottom) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBeTruthy();

    // Phase 3: the tool starts, keeping the progress note visible inline above the live fold.
    act(() => { vi.advanceTimersByTime(143_000); });
    live.set("Rendering style probes now");
    rerender(
      <ThreadMessages
        messages={[prompt, inspectTrace, intermediate, comfyTrace]}
        isStreaming
        activeTurnId={turnId}
        runStartedAt={startedAt / 1000}
        mcpPresets={mcpPresets}
      />,
    );

    const liveComfyFold = screen.getByRole("button", { name: "Rendering style probes now · 3m 8s" });
    expect(liveComfyFold).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("status", { name: /^Working(?: · |$)/ })).toBeNull();
    expect(screen.getByRole("button", { name: "Explored file" })).toBeInTheDocument();
    expect(commentary.compareDocumentPosition(liveComfyFold) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBeTruthy();
    fireEvent.click(liveComfyFold);
    const work = within(screen.getByTestId("agent-activity-scroll"));
    const progress = work.getByText(/Sampling step 9\/20/);
    expect(progress).toBeVisible();
    expect(screen.getByTestId("activity-progress-bar")).toHaveAttribute("aria-valuenow", "45");

    // Phase 4: turn completes — chronological order is preserved and only the
    // final activity fold carries the total turn duration.
    rerender(
      <ThreadMessages
        messages={[
          prompt,
          inspectTrace,
          { ...intermediate, isStreaming: false },
          {
            ...comfyTrace,
            toolEvents: [
              ...(comfyTrace.toolEvents ?? []),
              {
                phase: "end",
                call_id: "comfy-1",
                name: "mcp_comfy_generate_image",
                arguments: { workflow: "flux" },
              },
            ],
          },
          finalAnswer,
        ]}
        isStreaming={false}
        mcpPresets={mcpPresets}
      />,
    );

    expect(screen.queryByRole("button", { name: /^Working(?: · |$)/ })).toBeNull();
    expect(screen.queryByRole("status", { name: /^Working(?: · |$)/ })).toBeNull();
    expect(screen.getByRole("button", { name: "Explored file" })).toBeInTheDocument();
    const completedComfy = screen.getByRole("button", { name: "Worked for 3m 8s" });
    const doneText = screen.getByText("All three style probes are ready.");
    expect(commentary.compareDocumentPosition(completedComfy) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBeTruthy();
    expect(completedComfy.compareDocumentPosition(doneText) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBeTruthy();
  });

  it("keeps intermediate media inline with its caption instead of pulling it below later text", () => {
    const turnId = "turn-inline-media";
    const messages: UIMessage[] = [
      {
        id: "u1",
        role: "user",
        content: "Generate icon previews",
        turnId,
        turnPhase: "user",
        turnSeq: 0,
        createdAt: 1,
      },
      {
        id: "a1",
        role: "assistant",
        content: "Here are the monochrome previews:",
        media: [{ kind: "image", url: "/api/media/sig/preview.png", name: "preview.png" }],
        turnId,
        turnPhase: "answer",
        turnSeq: 1,
        createdAt: 2,
      },
      {
        id: "a2",
        role: "assistant",
        content: "Two things to confirm before finalizing.",
        turnId,
        turnPhase: "answer",
        turnSeq: 2,
        createdAt: 3,
      },
    ];

    const units = buildDisplayUnits(messages);
    expect(units).toHaveLength(3);
    expect(units[1]).toMatchObject({
      type: "message",
      message: {
        content: "Here are the monochrome previews:",
        media: [{ kind: "image", url: "/api/media/sig/preview.png", name: "preview.png" }],
      },
    });
    expect(units[2]).toMatchObject({
      type: "message",
      message: {
        content: "Two things to confirm before finalizing.",
      },
    });

    render(<ThreadMessages messages={messages} isStreaming={false} />);
    const caption = screen.getByText("Here are the monochrome previews:");
    const img = screen.getByRole("img", { name: "preview.png" });
    const followup = screen.getByText("Two things to confirm before finalizing.");
    expect(caption.compareDocumentPosition(img) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(img.compareDocumentPosition(followup) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("does not start the pending timer while sending before runStartedAt arrives", () => {
    vi.useFakeTimers();
    const sentAt = 1_800_000_000_000;
    vi.setSystemTime(sentAt);
    const prompt: UIMessage = {
      id: "u-send",
      role: "user",
      content: "hello",
      turnId: "turn-send",
      turnPhase: "user",
      deliveryStatus: "sending",
      createdAt: sentAt,
    };

    const { rerender } = render(
      <ThreadMessages
        messages={[prompt]}
        isStreaming
        activeTurnId="turn-send"
        runStartedAt={null}
      />,
    );

    // Even if sending/uploading takes 4s, show plain "Working" without a timer
    // that would jump back to 0s once the server starts the turn.
    act(() => { vi.advanceTimersByTime(4_000); });
    expect(screen.getByRole("status", { name: "Working" })).toBeInTheDocument();

    // Once the server reports runStartedAt, the timer begins cleanly from 0s.
    const serverStartSec = (sentAt + 4_000) / 1000;
    rerender(
      <ThreadMessages
        messages={[{ ...prompt, deliveryStatus: "accepted" }]}
        isStreaming
        activeTurnId="turn-send"
        runStartedAt={serverStartSec}
      />,
    );
    expect(screen.getByRole("status", { name: "Working" })).toBeInTheDocument();

    act(() => { vi.advanceTimersByTime(3_000); });
    expect(screen.getByRole("status", { name: "Working · 3s" })).toBeInTheDocument();
  });

  it("does not reserve an answer footer under an activity note", () => {
    const messages: UIMessage[] = [
      { id: "u1", role: "user", content: "so what next?", turnId: "t1", createdAt: 1 },
      {
        id: "tr1",
        role: "tool",
        kind: "trace",
        content: 'exec({"command":"echo 1"})',
        traces: ['exec({"command":"echo 1"})'],
        turnId: "t1",
        createdAt: 2,
      },
      {
        id: "a1",
        role: "assistant",
        content: "First intermediate update.",
        turnId: "t1",
        createdAt: 3,
      },
      {
        id: "tr2",
        role: "tool",
        kind: "trace",
        content: 'exec({"command":"echo 2"})',
        traces: ['exec({"command":"echo 2"})'],
        turnId: "t1",
        createdAt: 4,
      },
    ];

    const { container } = render(
      <ThreadMessages messages={messages} isStreaming activeTurnId="t1" />,
    );

    const units = Array.from(container.querySelectorAll("[data-thread-display-unit]"));
    expect(units).toHaveLength(4);
    expect(units[2].querySelector("[data-assistant-footer]")).not.toBeInTheDocument();
    expect(within(units[2]).getByText("First intermediate update.")).toBeVisible();
  });

  it("keeps the Working shell mounted without remounting when the first activity step arrives", () => {
    const turnId = "turn-continuous";
    const prompt: UIMessage = {
      id: "u-continuous",
      role: "user",
      content: "check files",
      turnId,
      turnPhase: "user",
      deliveryStatus: "sending",
      createdAt: 1_800_000_000_000,
    };

    const { container, rerender } = render(
      <ThreadMessages
        messages={[prompt]}
        isStreaming
        activeTurnId={turnId}
        runStartedAt={1_800_000_000}
      />,
    );

    const pendingStatus = screen.getByRole("status", { name: /^Working/ });
    const shell = pendingStatus.closest<HTMLElement>("[data-state='thinking']");
    expect(shell).not.toBeNull();
    // Freshly sent prompt receives the compositor entrance animation.
    const promptUnit = container.querySelector<HTMLElement>("[data-user-prompt-id='u-continuous']");
    expect(promptUnit).toHaveClass("thread-user-message-enter");

    // Delivery acknowledgement must not cut off the prompt entrance animation.
    rerender(
      <ThreadMessages
        messages={[{ ...prompt, deliveryStatus: "accepted" }]}
        isStreaming
        activeTurnId={turnId}
        runStartedAt={1_800_000_000}
      />,
    );
    expect(promptUnit).toHaveClass("thread-user-message-enter");
    fireEvent.animationEnd(promptUnit!);

    // First tool trace arrives: the exact same ThinkingReasoningShell stays mounted.
    rerender(
      <ThreadMessages
        messages={[
          { ...prompt, deliveryStatus: "accepted" },
          {
            id: "tr-first",
            role: "tool",
            kind: "trace",
            content: 'read_file({"path":"README.md"})',
            traces: ['read_file({"path":"README.md"})'],
            turnId,
            turnPhase: "activity",
            createdAt: 1_800_000_001_000,
          },
        ]}
        isStreaming
        activeTurnId={turnId}
        runStartedAt={1_800_000_000}
      />,
    );

    const liveButton = screen.getByRole("button", { name: /^Working/ });
    expect(liveButton.closest("[data-state='thinking']")).toBe(shell);
  });

  it("replaces the reserved assistant footer slot with pending Working while streaming text", () => {
    const turnId = "turn-direct-stream";
    const prompt: UIMessage = {
      id: "u-direct",
      role: "user",
      content: "hi",
      turnId,
      createdAt: 1_800_000_000_000,
    };
    const streamingReply: UIMessage = {
      id: "a-direct",
      role: "assistant",
      content: "Hello there",
      isStreaming: true,
      turnId,
      createdAt: 1_800_000_000_500,
    };

    const { container, rerender } = render(
      <ThreadMessages
        messages={[prompt, streamingReply]}
        isStreaming
        activeTurnId={turnId}
        runStartedAt={1_800_000_000}
      />,
    );

    expect(container.querySelector("[data-assistant-footer]")).toBeNull();
    const pendingStatus = screen.getByRole("status", { name: /^Working/ });
    expect(pendingStatus).toHaveClass("min-h-8");

    rerender(
      <ThreadMessages
        messages={[prompt, { ...streamingReply, isStreaming: false, completedAt: 1_800_000_002_000 }]}
        isStreaming={false}
        activeTurnId={null}
      />,
    );

    expect(screen.queryByRole("status", { name: /^Working/ })).toBeNull();
    const footer = container.querySelector("[data-assistant-footer]");
    expect(footer).toHaveAttribute("data-state", "visible");
    expect(footer).toHaveClass("min-h-8");
  });
});
