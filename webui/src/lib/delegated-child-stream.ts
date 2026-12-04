import { closeReasoningStream, mergeFileEdits } from "@/lib/thread-event-projection";
import {
  applyToolProgressPatches,
  mergeToolProgressEvents,
  mergeToolProgressTraceLines,
  normalizeToolProgressEvents,
  toolTraceLinesFromEvents,
} from "@/lib/tool-traces";
import type { DelegatedChildStreamFrame, UIMessage } from "@/lib/types";

/**
 * Live rows for a running delegated child, built from its relayed output the
 * same way the main chat builds rows from its own stream. They are display
 * only: the child's persisted history stays canonical and replaces them as
 * soon as it covers the same output.
 */
export interface ChildStreamContext {
  /** Turn the live rows belong to, so they group with the canonical turn. */
  turnId?: string;
  now: number;
  nextId: () => string;
}

const LIVE_ID_PREFIX = "delegated-child-live:";

export function isLiveChildRow(message: UIMessage): boolean {
  return message.id.startsWith(LIVE_ID_PREFIX);
}

function isOpenAnswer(message: UIMessage | undefined): message is UIMessage {
  return !!message && message.role === "assistant" && message.kind !== "trace" && !!message.isStreaming;
}

/** Close the trailing open answer row; an empty one is dropped. */
function closeOpenAnswer(rows: UIMessage[], now: number): UIMessage[] {
  const last = rows[rows.length - 1];
  if (!isOpenAnswer(last)) return rows;
  const closed = closeReasoningStream(rows, now);
  const row = closed[closed.length - 1]!;
  if (!row.content.trim() && !row.reasoning?.trim()) return closed.slice(0, -1);
  return [...closed.slice(0, -1), { ...row, isStreaming: false, reasoningStreaming: false }];
}

export function applyChildStreamFrame(
  rows: UIMessage[],
  frame: DelegatedChildStreamFrame,
  { turnId, now, nextId }: ChildStreamContext,
): UIMessage[] {
  const turn = turnId ? { turnId } : {};
  const last = rows[rows.length - 1];
  const newAnswer = (fields: Partial<UIMessage>): UIMessage => ({
    id: LIVE_ID_PREFIX + nextId(),
    role: "assistant",
    content: "",
    isStreaming: true,
    createdAt: now,
    ...turn,
    ...fields,
  });
  switch (frame.kind) {
    case "reasoning_delta": {
      if (!frame.text) return rows;
      if (isOpenAnswer(last) && !last.content) {
        return [...rows.slice(0, -1), {
          ...last,
          reasoning: (last.reasoning ?? "") + frame.text,
          reasoningStreaming: true,
        }];
      }
      return [...rows, newAnswer({ reasoning: frame.text, reasoningStreaming: true })];
    }
    case "reasoning_end":
      return closeReasoningStream(rows, now);
    case "delta": {
      if (!frame.text) return rows;
      if (isOpenAnswer(last)) {
        const base = last.reasoningStreaming ? closeReasoningStream(rows, now) : rows;
        const open = base[base.length - 1]!;
        return [...base.slice(0, -1), { ...open, content: open.content + frame.text }];
      }
      return [...rows, newAnswer({ content: frame.text })];
    }
    case "stream_end":
      return closeOpenAnswer(rows, now);
    case "progress":
      return applyProgress(closeOpenAnswer(rows, now), frame, turn, now, nextId);
  }
  return rows;
}

function applyProgress(
  rows: UIMessage[],
  frame: DelegatedChildStreamFrame,
  turn: { turnId?: string },
  now: number,
  nextId: () => string,
): UIMessage[] {
  const incoming = normalizeToolProgressEvents(frame.tool_events);
  const patches = incoming.filter((event) => event.phase === "progress");
  const structured = incoming.filter((event) => event.phase !== "progress");
  const fileEdits = frame.file_edit_events ?? [];
  const last = rows[rows.length - 1];
  const lastTrace = last && last.kind === "trace" && isLiveChildRow(last) ? last : null;
  if (structured.length === 0 && fileEdits.length === 0) {
    if (patches.length > 0) {
      // Live progress refreshes the running call in place; it never adds a row.
      if (!lastTrace) return rows;
      const toolEvents = applyToolProgressPatches(lastTrace.toolEvents, patches);
      return toolEvents === lastTrace.toolEvents
        ? rows
        : [...rows.slice(0, -1), { ...lastTrace, toolEvents }];
    }
    if (!frame.tool_hint || !frame.text) return rows;
  }
  const lines = structured.length > 0
    ? toolTraceLinesFromEvents(structured)
    : frame.tool_hint && frame.text ? [frame.text] : [];
  if (lastTrace) {
    const previous = lastTrace.traces?.length
      ? lastTrace.traces
      : lastTrace.content ? [lastTrace.content] : [];
    const traces = structured.length > 0
      ? mergeToolProgressTraceLines(previous, lastTrace.toolEvents, lines, structured)
      : [...previous, ...lines.filter((line) => !previous.includes(line))];
    const toolEvents = structured.length > 0
      ? applyToolProgressPatches(mergeToolProgressEvents(lastTrace.toolEvents, structured), patches)
      : lastTrace.toolEvents;
    return [...rows.slice(0, -1), {
      ...lastTrace,
      traces,
      content: traces[traces.length - 1] ?? lastTrace.content,
      ...(toolEvents ? { toolEvents } : {}),
      ...(fileEdits.length ? { fileEdits: mergeFileEdits(lastTrace.fileEdits, fileEdits) } : {}),
    }];
  }
  if (lines.length === 0 && fileEdits.length === 0) return rows;
  return [...rows, {
    id: LIVE_ID_PREFIX + nextId(),
    role: "tool",
    kind: "trace",
    content: lines[lines.length - 1] ?? "",
    traces: lines,
    ...(structured.length ? { toolEvents: applyToolProgressPatches(structured, patches) } : {}),
    ...(fileEdits.length ? { fileEdits: mergeFileEdits(undefined, fileEdits) } : {}),
    createdAt: now,
    ...turn,
  }];
}

function baseCallId(callId: string): string {
  return callId.split("|")[0] ?? callId;
}

/**
 * Drop live rows the canonical history now covers. A refresh that changed the
 * history covers every live row that was already closed when it started; a
 * live trace is also covered once history records any of its calls.
 */
export function reconcileLiveRows(
  live: UIMessage[],
  canonical: UIMessage[],
  { historyChanged, closedBeforeRefresh }: {
    historyChanged: boolean;
    closedBeforeRefresh: ReadonlySet<string>;
  },
): UIMessage[] {
  if (live.length === 0) return live;
  const canonicalCalls = new Set<string>();
  for (const message of canonical) {
    for (const event of message.toolEvents ?? []) {
      if (event.call_id) canonicalCalls.add(baseCallId(event.call_id));
    }
  }
  const next = live.filter((row) => {
    if (historyChanged && closedBeforeRefresh.has(row.id)) return false;
    if (row.kind === "trace" && row.toolEvents?.some(
      (event) => !!event.call_id && canonicalCalls.has(baseCallId(event.call_id)),
    )) return false;
    return true;
  });
  return next.length === live.length ? live : next;
}

/** Ids of live rows that no further frame will change. */
export function closedLiveRowIds(live: UIMessage[]): Set<string> {
  const closed = new Set<string>();
  live.forEach((row, index) => {
    if (row.kind === "trace") {
      // The trailing trace still collects calls until something follows it.
      if (index < live.length - 1) closed.add(row.id);
      return;
    }
    if (!row.isStreaming && !row.reasoningStreaming) closed.add(row.id);
  });
  return closed;
}
