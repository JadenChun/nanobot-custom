import { describe, expect, it } from "vitest";

import {
  applyChildStreamFrame,
  closedLiveRowIds,
  isLiveChildRow,
  reconcileLiveRows,
} from "@/lib/delegated-child-stream";
import type { DelegatedChildStreamFrame, UIMessage } from "@/lib/types";

function frame(
  kind: DelegatedChildStreamFrame["kind"],
  fields: Partial<DelegatedChildStreamFrame> = {},
): DelegatedChildStreamFrame {
  return {
    event: "delegated_child_stream",
    chat_id: "parent",
    child_session_key: "delegated:child",
    child_id: "child",
    child_run_id: "run",
    kind,
    ...fields,
  };
}

function play(frames: DelegatedChildStreamFrame[], rows: UIMessage[] = []): UIMessage[] {
  let id = 0;
  return frames.reduce(
    (current, next) => applyChildStreamFrame(current, next, {
      turnId: "turn-1",
      now: 1_000,
      nextId: () => String((id += 1)),
    }),
    rows,
  );
}

const tool = (callId: string, phase: string, name = "read_file") => ({
  phase,
  call_id: callId,
  name,
  arguments: { path: "a.ts" },
});

describe("applyChildStreamFrame", () => {
  it("streams reasoning and then the answer into one assistant row", () => {
    const rows = play([
      frame("reasoning_delta", { text: "Let me " }),
      frame("reasoning_delta", { text: "think." }),
      frame("reasoning_end"),
      frame("delta", { text: "Hello " }),
      frame("delta", { text: "there" }),
    ]);
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({
      role: "assistant",
      reasoning: "Let me think.",
      reasoningStreaming: false,
      content: "Hello there",
      isStreaming: true,
      turnId: "turn-1",
    });
    expect(isLiveChildRow(rows[0]!)).toBe(true);

    const closed = play([frame("stream_end")], rows);
    expect(closed[0]).toMatchObject({ content: "Hello there", isStreaming: false });
  });

  it("drops an empty answer row when its segment ends", () => {
    expect(play([frame("delta", { text: "" }), frame("stream_end")])).toEqual([]);
  });

  it("collects tool calls into one trace row and updates their phase", () => {
    const rows = play([
      frame("delta", { text: "Checking." }),
      frame("progress", { tool_events: [tool("call_1", "start")] }),
      frame("progress", { tool_events: [tool("call_1", "end")] }),
      frame("progress", { tool_events: [tool("call_2", "start", "grep")] }),
    ]);
    expect(rows.map((row) => row.kind ?? row.role)).toEqual(["assistant", "trace"]);
    expect(rows[0]!.isStreaming).toBe(false);
    const trace = rows[1]!;
    expect(trace.toolEvents?.map((event) => [event.call_id, event.phase])).toEqual([
      ["call_1", "end"],
      ["call_2", "start"],
    ]);
    expect(trace.traces).toHaveLength(2);
  });

  it("applies live progress to the running call without adding rows", () => {
    const rows = play([
      frame("progress", { tool_events: [tool("call_1", "start")] }),
      frame("progress", { tool_events: [{ ...tool("call_1", "progress"), message: "Halfway" }] }),
    ]);
    expect(rows).toHaveLength(1);
    expect(rows[0]!.toolEvents?.[0]).toMatchObject({ phase: "progress", message: "Halfway" });
  });

  it("starts a new trace row after answer text", () => {
    const rows = play([
      frame("progress", { tool_events: [tool("call_1", "start")] }),
      frame("delta", { text: "Found it." }),
      frame("stream_end"),
      frame("progress", { tool_events: [tool("call_2", "start")] }),
    ]);
    expect(rows.map((row) => row.kind ?? row.role)).toEqual(["trace", "assistant", "trace"]);
  });
});

describe("reconcileLiveRows", () => {
  it("drops rows the refreshed history covers and keeps the rest", () => {
    const live = play([
      frame("delta", { text: "Checking." }),
      frame("stream_end"),
      frame("progress", { tool_events: [tool("call_1|fc_1", "start")] }),
      frame("delta", { text: "Still typing" }),
    ]);
    const closed = closedLiveRowIds(live);
    expect(closed.size).toBe(2);
    const canonical: UIMessage[] = [{
      id: "tool-1",
      role: "tool",
      kind: "trace",
      content: "",
      createdAt: 0,
      toolEvents: [{ phase: "end", call_id: "call_1|fc_9", name: "read_file" }],
    }];
    const next = reconcileLiveRows(live, canonical, { historyChanged: true, closedBeforeRefresh: closed });
    expect(next.map((row) => row.content)).toEqual(["Still typing"]);
  });

  it("keeps everything when the history did not change", () => {
    const live = play([frame("delta", { text: "Done." }), frame("stream_end")]);
    expect(reconcileLiveRows(live, [], {
      historyChanged: false,
      closedBeforeRefresh: closedLiveRowIds(live),
    })).toBe(live);
  });
});
