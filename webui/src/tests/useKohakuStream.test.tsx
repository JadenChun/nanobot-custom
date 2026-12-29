import { act, renderHook } from "@testing-library/react";
import type { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";

import { useKohakuStream } from "@/hooks/useKohakuStream";
import { normalizeActivityTimeline } from "@/lib/activity-timeline";
import type { StreamError } from "@/lib/kohaku-client";
import type {
  ConnectionStatus,
  DelegatedChildPayload,
  DelegatedChildSummaryPayload,
  GoalStateWsPayload,
  InboundEvent,
  RunState,
  StopExpectation,
  UIMessage,
} from "@/lib/types";
import { ClientProvider } from "@/providers/ClientProvider";
import projectionFixture from "./fixtures/live-replay-event-projection.json";

const EMPTY_MESSAGES: UIMessage[] = [];

interface ProjectionFixtureCase {
  name: string;
  chat_id: string;
  initial_messages: UIMessage[];
  live_events: InboundEvent[];
  expected: Array<Record<string, unknown>>;
}

const PROJECTION_FIXTURE_CASES = (
  projectionFixture as unknown as { cases: ProjectionFixtureCase[] }
).cases;
const SEMANTIC_MESSAGE_FIELDS = [
  "role",
  "content",
  "kind",
  "traces",
  "toolEvents",
  "fileEdits",
  "images",
  "media",
  "cliApps",
  "mcpPresets",
  "sessionMentions",
  "reasoning",
  "latencyMs",
  "source",
  "turnId",
  "turnPhase",
  "turnSeq",
] as const satisfies ReadonlyArray<keyof UIMessage>;

function normalizeProjection(messages: UIMessage[]): Array<Record<string, unknown>> {
  const segmentAliases = new Map<string, string>();
  return messages.map((message) => {
    const row: Record<string, unknown> = {};
    for (const field of SEMANTIC_MESSAGE_FIELDS) {
      const value = message[field];
      if (value !== undefined && value !== null) row[field] = value;
    }
    if (message.activitySegmentId) {
      let alias = segmentAliases.get(message.activitySegmentId);
      if (!alias) {
        alias = `segment-${segmentAliases.size + 1}`;
        segmentAliases.set(message.activitySegmentId, alias);
      }
      row.activitySegmentId = alias;
    }
    return row;
  });
}

function fakeClient() {
  const handlers = new Map<string, Set<(ev: InboundEvent) => void>>();
  const statusHandlers = new Set<(status: ConnectionStatus) => void>();
  const runStatusHandlers = new Set<(chatId: string, startedAt: number | null) => void>();
  const errorHandlers = new Set<(error: StreamError) => void>();
  const runStartedAtByChatId = new Map<string, number>();
  const unsettledRunByChatId = new Map<string, boolean>();
  const goalStateByChatId = new Map<string, GoalStateWsPayload>();
  const requestMutation = vi.fn().mockResolvedValue({});
  const runTurnIdByChatId = new Map<string, string>();
  let status: ConnectionStatus = "open";

  function recordGoalStatusForRunStrip(chatId: string, ev: InboundEvent) {
    if (ev.event === "turn_end") {
      runStartedAtByChatId.delete(chatId);
      return;
    }
    if (ev.event !== "goal_status") return;
    if (ev.status === "running" && typeof ev.started_at === "number") {
      runStartedAtByChatId.set(chatId, ev.started_at);
    } else {
      runStartedAtByChatId.delete(chatId);
    }
  }

  function recordGoalStateSnapshot(chatId: string, ev: InboundEvent) {
    if (ev.event === "goal_state") {
      goalStateByChatId.set(chatId, ev.goal_state);
      return;
    }
    if (ev.event === "turn_end" && ev.goal_state != null && typeof ev.goal_state === "object") {
      goalStateByChatId.set(chatId, ev.goal_state);
    }
  }

  return {
    client: {
      get status() {
        return status;
      },
      defaultChatId: null as string | null,
      onStatus(handler: (nextStatus: ConnectionStatus) => void) {
        statusHandlers.add(handler);
        handler(status);
        return () => statusHandlers.delete(handler);
      },
      onRunStatus(handler: (chatId: string, startedAt: number | null) => void) {
        runStatusHandlers.add(handler);
        for (const [chatId, startedAt] of runStartedAtByChatId) handler(chatId, startedAt);
        return () => runStatusHandlers.delete(handler);
      },
      onError(handler: (error: StreamError) => void) {
        errorHandlers.add(handler);
        return () => errorHandlers.delete(handler);
      },
      getRunStartedAt(chatId: string) {
        const v = runStartedAtByChatId.get(chatId);
        return v === undefined ? null : v;
      },
      getRunTurnId(chatId: string) {
        return runTurnIdByChatId.get(chatId) ?? null;
      },
      hydrateActiveRun(chatId: string, state?: { turn_id: string | null; started_at: number | null } | null) {
        if (!state?.turn_id) return;
        runTurnIdByChatId.set(chatId, state.turn_id);
        if (state.started_at !== null) runStartedAtByChatId.set(chatId, state.started_at);
      },
      getGoalState(chatId: string) {
        return goalStateByChatId.get(chatId);
      },
      hasUnknownMessageSend() { return false; },
      hasUnsettledRun(chatId: string) {
        return unsettledRunByChatId.get(chatId) === true;
      },
      onChat(chatId: string, h: (ev: InboundEvent) => void) {
        let set = handlers.get(chatId);
        if (!set) {
          set = new Set();
          handlers.set(chatId, set);
        }
        set.add(h);
        return () => set!.delete(h);
      },
      sendMessage: vi.fn((chatId: string, _content: string, _media: unknown, options?: { turnId?: string; startsNewRun?: boolean }) => {
        if (options?.turnId && options.startsNewRun !== false) {
          runTurnIdByChatId.set(chatId, options.turnId);
        }
      }),
      requestMutation,
      finishRunLocally: vi.fn(),
      newChat: vi.fn(),
      forkChat: vi.fn(),
      attach: vi.fn(),
      connect: vi.fn(),
      close: vi.fn(),
      updateUrl: vi.fn(),
    },
    emit(chatId: string, ev: InboundEvent) {
      recordGoalStatusForRunStrip(chatId, ev);
      recordGoalStateSnapshot(chatId, ev);
      const set = handlers.get(chatId);
      set?.forEach((h) => h(ev));
    },
    emitStatus(nextStatus: ConnectionStatus) {
      status = nextStatus;
      statusHandlers.forEach((handler) => handler(status));
    },
    emitRunStatus(chatId: string, startedAt: number | null) {
      if (startedAt === null) runStartedAtByChatId.delete(chatId);
      else runStartedAtByChatId.set(chatId, startedAt);
      runStatusHandlers.forEach((handler) => handler(chatId, startedAt));
    },
    emitError(error: StreamError) {
      errorHandlers.forEach((handler) => handler(error));
    },
    setUnsettled(chatId: string, unsettled: boolean) {
      unsettledRunByChatId.set(chatId, unsettled);
    },
    requestMutation,
  };
}

function wrap(client: ReturnType<typeof fakeClient>["client"]) {
  return function Wrapper({ children }: { children: ReactNode }) {
    return (
      <ClientProvider
        client={client as unknown as import("@/lib/kohaku-client").KohakuClient}
        token="tok"
      >
        {children}
      </ClientProvider>
    );
  };
}

function ownedStopFixture(chatId: string) {
  const root = {
    store_identity: "root-store",
    session_key: chatId,
    incarnation: "root-incarnation",
    generation: 0,
  };
  const childSources = [
    {
      childId: "child-alpha",
      sessionKey: "delegated:child-alpha",
      storeIdentity: "store-child-alpha",
      incarnation: "incarnation-child-alpha",
      parentSessionKey: chatId,
      parent: root,
      parentRunId: "parent-run",
    },
    {
      childId: "child-beta",
      sessionKey: "delegated:child-beta",
      storeIdentity: "store-child-beta",
      incarnation: "incarnation-child-beta",
      parentSessionKey: chatId,
      parent: root,
      parentRunId: "parent-run",
    },
    {
      childId: "child-nested",
      sessionKey: "delegated:child-nested",
      storeIdentity: "store-child-nested",
      incarnation: "incarnation-child-nested",
      parentSessionKey: "delegated:child-alpha",
      parent: {
        store_identity: "store-child-alpha",
        session_key: "delegated:child-alpha",
        incarnation: "incarnation-child-alpha",
        generation: 0,
      },
      parentRunId: "run-child-alpha",
    },
  ];
  const children = childSources.map((child) => ({
    history_kind: "canonical",
    parent_session_key: child.parentSessionKey,
    child_session_key: child.sessionKey,
    child_id: child.childId,
    profile: "delegated",
    state: "active",
    task_label: child.childId,
    task_label_truncated: false,
    result_summary: null,
    result_summary_truncated: false,
    outcome: null,
    runtime_generation: 0,
    turn_id: null,
    parent_run_id: child.parentRunId,
    child_run_id: `run-${child.childId}`,
    parent_store_identity: child.parent.store_identity,
    parent_incarnation: child.parent.incarnation,
    parent_generation: child.parent.generation,
    root_key: chatId,
    root_store_identity: root.store_identity,
    root_incarnation: root.incarnation,
    root_generation: root.generation,
    child_store_identity: child.storeIdentity,
    child_incarnation: child.incarnation,
    child_generation: 0,
    run_sequence: 1,
    state_sequence: 1,
    control_epoch: 1,
    holds_capacity: true,
    can_stop: true,
    owned_work: true,
    pending_approval_id: null,
    blocked_run_id: null,
    result_disposition: "pending",
  })) satisfies DelegatedChildPayload[];
  const stopTarget: StopExpectation = {
    version: 1,
    source: root,
    control_epoch: 1,
    active_root_present: false,
    active_turn_id: null,
    active_root_run_ids: [],
    children: childSources.map((child) => ({
      child_id: child.childId,
      source: {
        store_identity: child.storeIdentity,
        session_key: child.sessionKey,
        incarnation: child.incarnation,
        generation: 0,
      },
      child_run_id: `run-${child.childId}`,
      run_sequence: 1,
      control_epoch: 1,
    })),
    pending_work_digest: "a".repeat(64),
  };
  const events: Array<Extract<InboundEvent, { event: "delegated_child" }>> = children.map(
    (child) => ({ event: "delegated_child", chat_id: chatId, ...child }),
  );
  const messages: UIMessage[] = children.map((delegatedChild) => ({
    id: `delegated-child-${delegatedChild.child_id}`,
    role: "assistant",
    kind: "delegated_child",
    content: "",
    createdAt: 0,
    delegatedChild,
  }));

  return { children, events, messages, stopTarget };
}

async function flushStreamFrame() {
  await act(async () => {
    // Streamed updates are throttled to ~30 fps. Let the trailing throttle
    // timer fire before waiting for the paint frame that applies the batch.
    await new Promise<void>((resolve) => {
      window.setTimeout(resolve, 40);
    });
    await new Promise<void>((resolve) => {
      requestAnimationFrame(() => resolve());
    });
  });
}

describe("useKohakuStream", () => {
  it.each(["succeeded", "cancelled"] as const)("updates one stable compaction row to %s", (phase) => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-compaction", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );

    act(() => {
      fake.emit("chat-compaction", {
        event: "context_compaction",
        chat_id: "chat-compaction",
        compaction_id: "compact-1",
        phase: "started",
      });
    });

    expect(result.current.messages).toHaveLength(1);
    const createdAt = result.current.messages[0].createdAt;
    expect(result.current.messages[0]).toMatchObject({
      id: "compaction-compact-1",
      kind: "compaction",
      compaction: {
        id: "compact-1",
        phase: "started",
        announce: true,
      },
    });

    act(() => {
      fake.emit("chat-compaction", {
        event: "context_compaction",
        chat_id: "chat-compaction",
        compaction_id: "compact-1",
        phase,
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0]).toMatchObject({
      id: "compaction-compact-1",
      createdAt,
      compaction: {
        phase,
        announce: true,
      },
    });
  });

  it("keeps a hydrated terminal compaction when a queued start arrives", () => {
    const fake = fakeClient();
    const initial = [{ id: "compaction-c1", role: "assistant" as const, content: "",
      kind: "compaction" as const, createdAt: 123,
      compaction: { id: "c1", phase: "succeeded" as const } }];
    const { result } = renderHook(() => useKohakuStream("chat", initial), {
      wrapper: wrap(fake.client),
    });
    act(() => fake.emit("chat", { event: "context_compaction", chat_id: "chat",
      compaction_id: "c1", phase: "started" }));
    expect(result.current.messages).toEqual(initial);
  });

  it("batches answer deltas into one animation-frame update", async () => {
    const fake = fakeClient();
    const requestFrame = vi.spyOn(window, "requestAnimationFrame");
    const { result } = renderHook(() => useKohakuStream("chat-batch", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-batch", {
        event: "delta",
        chat_id: "chat-batch",
        text: "Hello",
      });
      fake.emit("chat-batch", {
        event: "delta",
        chat_id: "chat-batch",
        text: " world",
      });
    });

    expect(requestFrame).toHaveBeenCalledTimes(1);
    expect(result.current.messages).toHaveLength(0);

    await flushStreamFrame();

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "Hello world",
      isStreaming: true,
    });
    requestFrame.mockRestore();
  });

  it("throttles streamed flushes to one per interval", () => {
    vi.useFakeTimers({
      toFake: [
        "setTimeout",
        "clearTimeout",
        "setInterval",
        "clearInterval",
        "requestAnimationFrame",
        "cancelAnimationFrame",
        "performance",
        "Date",
      ],
    });
    try {
      const fake = fakeClient();
      const { result } = renderHook(
        () => useKohakuStream("chat-throttle", EMPTY_MESSAGES),
        { wrapper: wrap(fake.client) },
      );

      act(() => {
        fake.emit("chat-throttle", {
          event: "delta",
          chat_id: "chat-throttle",
          text: "A",
        });
      });
      act(() => {
        vi.advanceTimersByTime(16);
      });
      expect(result.current.messages[0]?.content).toBe("A");

      act(() => {
        fake.emit("chat-throttle", {
          event: "delta",
          chat_id: "chat-throttle",
          text: "B",
        });
      });
      act(() => {
        vi.advanceTimersByTime(16);
      });
      expect(result.current.messages[0]?.content).toBe("A");

      act(() => {
        vi.advanceTimersByTime(32);
      });
      expect(result.current.messages[0]?.content).toBe("AB");
    } finally {
      vi.useRealTimers();
    }
  });

  it("coalesces hidden-tab deltas without scheduling paint frames", () => {
    vi.useFakeTimers();
    const visibilityDescriptor = Object.getOwnPropertyDescriptor(document, "visibilityState");
    Object.defineProperty(document, "visibilityState", {
      configurable: true,
      value: "hidden",
    });
    const requestFrame = vi.spyOn(window, "requestAnimationFrame");

    try {
      const fake = fakeClient();
      const { result } = renderHook(
        () => useKohakuStream("chat-background", EMPTY_MESSAGES),
        { wrapper: wrap(fake.client) },
      );

      act(() => {
        fake.emit("chat-background", {
          event: "delta",
          chat_id: "chat-background",
          text: "Quiet",
        });
        fake.emit("chat-background", {
          event: "delta",
          chat_id: "chat-background",
          text: " background",
        });
      });

      expect(requestFrame).not.toHaveBeenCalled();
      expect(result.current.messages).toHaveLength(0);

      act(() => vi.advanceTimersByTime(1_000));

      expect(result.current.messages[0]).toMatchObject({
        content: "Quiet background",
        isStreaming: true,
      });
    } finally {
      requestFrame.mockRestore();
      if (visibilityDescriptor) {
        Object.defineProperty(document, "visibilityState", visibilityDescriptor);
      } else {
        delete (document as Document & { visibilityState?: DocumentVisibilityState }).visibilityState;
      }
      vi.useRealTimers();
    }
  });

  it("keeps the turn pending on disconnect without breaking a resumed stream", async () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-reconnect", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );

    act(() => {
      fake.emit("chat-reconnect", {
        event: "goal_status",
        chat_id: "chat-reconnect",
        status: "running",
        started_at: 1_700,
      });
      fake.emit("chat-reconnect", {
        event: "delta",
        chat_id: "chat-reconnect",
        text: "partial",
      });
    });
    await flushStreamFrame();
    const assistantId = result.current.messages[0].id;
    expect(result.current.isStreaming).toBe(true);

    act(() => fake.emitStatus("reconnecting"));
    expect(result.current.runStartedAt).toBe(1_700);
    expect(result.current.isStreaming).toBe(true);
    expect(result.current.messages[0]).toMatchObject({
      id: assistantId,
      content: "partial",
      isStreaming: true,
    });

    act(() => {
      fake.emitStatus("open");
      fake.emit("chat-reconnect", {
        event: "goal_status",
        chat_id: "chat-reconnect",
        status: "running",
        started_at: 1_800,
      });
      fake.emit("chat-reconnect", {
        event: "delta",
        chat_id: "chat-reconnect",
        text: " resumed",
      });
    });
    await flushStreamFrame();

    expect(result.current.runStartedAt).toBe(1_800);
    expect(result.current.isStreaming).toBe(true);
    expect(result.current.messages[0]).toMatchObject({
      id: assistantId,
      content: "partial resumed",
      isStreaming: true,
    });
  });

  it("clears stale stream state when the transport resets a run", async () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-reconnect-reset", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );

    act(() => {
      fake.emit("chat-reconnect-reset", {
        event: "goal_status",
        chat_id: "chat-reconnect-reset",
        status: "running",
        started_at: 1_700,
      });
      fake.emit("chat-reconnect-reset", {
        event: "delta",
        chat_id: "chat-reconnect-reset",
        text: "partial",
      });
    });
    await flushStreamFrame();
    expect(result.current.isStreaming).toBe(true);

    act(() => fake.emitRunStatus("chat-reconnect-reset", null));

    expect(result.current.runStartedAt).toBeNull();
    expect(result.current.isStreaming).toBe(false);
    expect(result.current.messages[0]).toMatchObject({
      content: "partial",
      isStreaming: false,
    });
  });

  it("flushes pending delta text before turn_end finalizes the turn", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-flush", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-flush", {
        event: "delta",
        chat_id: "chat-flush",
        text: "final chunk",
      });
      fake.emit("chat-flush", {
        event: "turn_end",
        chat_id: "chat-flush",
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "final chunk",
      isStreaming: false,
    });
    expect(result.current.isStreaming).toBe(false);
  });

  it("does not duplicate a completed answer after stream_end", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-complete-after-stream", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-complete-after-stream", {
        event: "delta",
        chat_id: "chat-complete-after-stream",
        text: "Hello",
        turn_id: "turn-complete-after-stream",
      });
      fake.emit("chat-complete-after-stream", {
        event: "stream_end",
        chat_id: "chat-complete-after-stream",
        text: "Hello",
        turn_id: "turn-complete-after-stream",
      });
      fake.emit("chat-complete-after-stream", {
        event: "message",
        chat_id: "chat-complete-after-stream",
        text: "Hello",
        turn_id: "turn-complete-after-stream",
      });
      fake.emit("chat-complete-after-stream", {
        event: "turn_end",
        chat_id: "chat-complete-after-stream",
        turn_id: "turn-complete-after-stream",
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "Hello",
      isStreaming: false,
    });
  });

  it("stamps provider usage and latest context on the completed answer", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-usage", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-usage", {
        event: "delta",
        chat_id: "chat-usage",
        text: "done",
        turn_id: "turn-usage",
      });
      fake.emit("chat-usage", {
        event: "turn_end",
        chat_id: "chat-usage",
        turn_id: "turn-usage",
        latency_ms: 18_200,
        context_window_tokens: 128_000,
        usage: {
          prompt_tokens: 12_400,
          completion_tokens: 823,
          cached_tokens: 9_672,
          context_tokens: 8_100,
          request_count: 3,
        },
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0]).toMatchObject({
      content: "done",
      isStreaming: false,
      latencyMs: 18_200,
      contextWindowTokens: 128_000,
      usage: {
        prompt_tokens: 12_400,
        completion_tokens: 823,
        cached_tokens: 9_672,
        context_tokens: 8_100,
        request_count: 3,
      },
    });
  });

  it("keeps context tri-state on the exact user carrier and drops it on chat reset", () => {
    const fake = fakeClient();
    const initial: UIMessage[] = [
      { id: "old-answer", role: "assistant", content: "old", createdAt: 1000, turnId: "old",
        contextUsage: { contextTokens: 5000, contextWindowTokens: 12000, completionTurnSeq: 3 } },
      { id: "current-user", role: "user", content: "new", createdAt: 2000, turnId: "current" },
    ];
    const { result, rerender } = renderHook(({ chatId, rows }: { chatId: string; rows: UIMessage[] }) => (
      useKohakuStream(chatId, rows)
    ), { wrapper: wrap(fake.client), initialProps: { chatId: "context", rows: initial } });
    act(() => fake.emit("context", { event: "turn_end", chat_id: "context", turn_id: "current", turn_seq: 4 }));
    expect(result.current.messages[0].contextUsage?.contextTokens).toBe(5000);
    expect(result.current.messages[1].contextUsage).toBeUndefined();
    act(() => fake.emit("context", {
      event: "turn_end", chat_id: "context", turn_id: "current", turn_seq: 5,
      context_usage: { context_tokens: -1, context_window_tokens: 12000 },
      usage: { context_tokens: 9000 }, latency_ms: 100,
    }));
    expect(result.current.messages[1].contextUsage).toEqual({
      contextTokens: null, contextWindowTokens: null, completionTurnSeq: 5,
    });
    expect(result.current.messages[1].usage).toBeUndefined();
    expect(result.current.messages[1].latencyMs).toBeUndefined();
    const hydrated = result.current.messages;
    rerender({ chatId: "other", rows: EMPTY_MESSAGES });
    expect(result.current.messages).toEqual([]);
    // Reconnect/hydration retains the explicit barrier, not a synthesized count.
    rerender({ chatId: "context", rows: hydrated });
    expect(result.current.messages[1].contextUsage?.contextTokens).toBeNull();
    expect(result.current.messages[0].contextUsage?.contextTokens).toBe(5000);
  });

  it("exposes typed recovery state and validates actions with its recovery id", async () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-recovery", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-recovery", {
        event: "goal_status",
        chat_id: "chat-recovery",
        status: "running",
        started_at: 1_700,
      });
    });
    expect(result.current.runStartedAt).toBe(1_700);

    act(() => {
      fake.emit("chat-recovery", {
        event: "recovery_state",
        chat_id: "chat-recovery",
        recovery_id: "recovery-1",
        status: "awaiting_user",
        reason: "tool_state_uncertain",
        can_continue: false,
      });
    });

    expect(result.current.recoveryState).toEqual({
      recovery_id: "recovery-1",
      status: "awaiting_user",
      reason: "tool_state_uncertain",
      can_continue: false,
    });
    expect(result.current.isStreaming).toBe(false);
    expect(result.current.runStartedAt).toBeNull();
    expect(fake.client.finishRunLocally).toHaveBeenCalledWith("chat-recovery");

    act(() => {
      fake.emit("chat-recovery", {
        event: "recovery_state",
        chat_id: "chat-recovery",
        recovery_id: "recovery-1",
        status: "awaiting_user",
        reason: "tool_state_uncertain",
        can_continue: true,
      });
    });

    await act(async () => result.current.continueRecovery());
    expect(fake.requestMutation).toHaveBeenCalledWith("recovery.continue", {
      chat_id: "chat-recovery",
      recovery_id: "recovery-1",
    });

    act(() => {
      fake.emit("chat-recovery", {
        event: "recovery_state",
        chat_id: "chat-recovery",
        recovery_id: "recovery-1",
        status: "recovered",
      });
    });
    expect(result.current.isStreaming).toBe(false);
    expect(fake.client.finishRunLocally).toHaveBeenCalledWith("chat-recovery");
  });

  it("does not let historical recovered state clear a later active turn", () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-recovered-history", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );

    act(() => {
      fake.emit("chat-recovered-history", {
        event: "goal_status",
        chat_id: "chat-recovered-history",
        status: "running",
        started_at: 1_700,
      });
      fake.emit("chat-recovered-history", {
        event: "attached",
        chat_id: "chat-recovered-history",
        recovery_state: {
          recovery_id: "old-recovery",
          status: "recovered",
        },
      });
    });

    expect(result.current.isStreaming).toBe(true);
    expect(result.current.runStartedAt).toBe(1_700);
    expect(fake.client.finishRunLocally).not.toHaveBeenCalled();
  });

  it("preserves proactive automation source metadata on complete assistant messages", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-cron", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-cron", {
        event: "message",
        chat_id: "chat-cron",
        text: "Time to drink water.",
        source: { kind: "cron", label: "drink water" },
      });
    });

    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "Time to drink water.",
      source: { kind: "cron", label: "drink water" },
    });
  });

  it("preserves proactive automation source metadata on streamed assistant messages", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-cron-stream", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });
    const source = { kind: "cron", label: "Repo check" };

    act(() => {
      fake.emit("chat-cron-stream", {
        event: "delta",
        chat_id: "chat-cron-stream",
        text: "Repo ",
        source,
      });
      fake.emit("chat-cron-stream", {
        event: "stream_end",
        chat_id: "chat-cron-stream",
        source,
      });
      fake.emit("chat-cron-stream", {
        event: "turn_end",
        chat_id: "chat-cron-stream",
      });
    });

    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "Repo ",
      isStreaming: false,
      source,
    });
  });

  it("preserves proactive automation source metadata on stream_end final text", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-cron-stream-end", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });
    const source = { kind: "cron", label: "Repo check" };

    act(() => {
      fake.emit("chat-cron-stream-end", {
        event: "stream_end",
        chat_id: "chat-cron-stream-end",
        text: "Repo clean.",
        source,
      });
    });

    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "Repo clean.",
      isStreaming: true,
      source,
    });
  });

  it("does not start streaming from completed trailing activity after an answer", () => {
    const fake = fakeClient();
    const initialMessages = [
      {
        id: "a1",
        role: "assistant" as const,
        content: "Cron test",
        turnId: "cron:run",
        createdAt: Date.now(),
      },
      {
        id: "t1",
        role: "tool" as const,
        kind: "trace" as const,
        content: "message({})",
        traces: ["message({})"],
        turnId: "cron:run",
        createdAt: Date.now(),
      },
    ];

    const { result } = renderHook(
      () => useKohakuStream("chat-cron-done", initialMessages),
      { wrapper: wrap(fake.client) },
    );

    expect(result.current.messages.at(-1)?.kind).toBe("trace");
    expect(result.current.isStreaming).toBe(false);
  });

  it("drops pending stream work when switching chats", async () => {
    const fake = fakeClient();
    const { result, rerender } = renderHook(
      ({ chatId }: { chatId: string }) => useKohakuStream(chatId, EMPTY_MESSAGES),
      {
        wrapper: wrap(fake.client),
        initialProps: { chatId: "chat-old" },
      },
    );

    act(() => {
      fake.emit("chat-old", {
        event: "delta",
        chat_id: "chat-old",
        text: "stale",
      });
    });

    rerender({ chatId: "chat-new" });

    act(() => {
      fake.emit("chat-new", {
        event: "delta",
        chat_id: "chat-new",
        text: "fresh",
      });
    });
    await flushStreamFrame();

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "fresh",
    });
  });

  it("starts in streaming mode when history shows pending tool calls", () => {
    const fake = fakeClient();
    const initialMessages = [{
      id: "m1",
      role: "assistant" as const,
      content: "Using tools",
      createdAt: Date.now(),
    }];
    const { result } = renderHook(
      () => useKohakuStream("chat-p", initialMessages, true),
      {
        wrapper: wrap(fake.client),
      },
    );

    expect(result.current.isStreaming).toBe(true);
  });

  it("collapses consecutive tool_hint frames into one trace row", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-t", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-t", {
        event: "message",
        chat_id: "chat-t",
        text: 'weather("get")',
        kind: "tool_hint",
      });
      fake.emit("chat-t", {
        event: "message",
        chat_id: "chat-t",
        text: 'search "hk weather"',
        kind: "tool_hint",
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].kind).toBe("trace");
    expect(result.current.messages[0].role).toBe("tool");
    expect(result.current.messages[0].traces).toEqual([
      'weather("get")',
      'search "hk weather"',
    ]);

    act(() => {
      fake.emit("chat-t", {
        event: "message",
        chat_id: "chat-t",
        text: "## Summary",
      });
    });

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[1].role).toBe("assistant");
    expect(result.current.messages[1].kind).toBeUndefined();
  });

  it("treats progress with arbitrary agent_ui like ordinary trace text", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-au", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });
    act(() => {
      fake.emit("chat-au", {
        event: "message",
        chat_id: "chat-au",
        text: "progress · panel tick",
        kind: "progress",
        agent_ui: {
          kind: "panel",
          data: { version: 1, event: "tick", id: "x1" },
        },
      });
    });
    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].kind).toBe("trace");
    expect(result.current.messages[0].content).toContain("panel tick");
  });

  it("renders live tool traces from structured tool events", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-tool-events", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-tool-events", {
        event: "message",
        chat_id: "chat-tool-events",
        text: 'search "hermes"',
        kind: "tool_hint",
        tool_events: [
          {
            phase: "start",
            name: "web_search",
            arguments: { query: "NousResearch hermes-agent", count: 8 },
          },
          {
            phase: "start",
            name: "web_search",
            arguments: { query: "hermes-agent GitHub stars", count: 8 },
          },
        ],
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].traces).toEqual([
      'web_search({"query":"NousResearch hermes-agent","count":8})',
      'web_search({"query":"hermes-agent GitHub stars","count":8})',
    ]);
    expect(result.current.messages[0].content).toBe(
      'web_search({"query":"hermes-agent GitHub stars","count":8})',
    );
  });

  it("dedupes finish-phase tool events after their start trace", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-tool-finish", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-tool-finish", {
        event: "message",
        chat_id: "chat-tool-finish",
        text: 'exec({"cmd":"ls"})',
        kind: "tool_hint",
        tool_events: [{
          phase: "start",
          call_id: "call-exec",
          name: "exec",
          arguments: { cmd: "ls" },
        }],
      });
      fake.emit("chat-tool-finish", {
        event: "message",
        chat_id: "chat-tool-finish",
        text: "",
        kind: "progress",
        tool_events: [
          {
            phase: "end",
            call_id: "call-exec",
            name: "exec",
            arguments: { cmd: "ls" },
            result: "ok",
          },
          {
            phase: "error",
            call_id: "call-read",
            name: "read_file",
            arguments: { path: "notes.md" },
            error: "missing",
          },
        ],
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].traces).toEqual([
      'exec({"cmd":"ls"})',
      'read_file({"path":"notes.md"})',
    ]);
    expect(result.current.messages[0].toolEvents).toMatchObject([
      { phase: "end", call_id: "call-exec", name: "exec" },
      { phase: "error", call_id: "call-read", name: "read_file", error: "missing" },
    ]);
  });

  it("updates a running tool row from progress frames without adding rows", () => {
    const fake = fakeClient();
    const chatId = "chat-tool-progress";
    const { result } = renderHook(() => useKohakuStream(chatId, EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit(chatId, {
        event: "message",
        chat_id: chatId,
        text: 'mcp_comfy_generate_video({"workflow":"wan"})',
        kind: "tool_hint",
        tool_events: [{
          phase: "start",
          call_id: "comfy-1",
          name: "mcp_comfy_generate_video",
          arguments: { workflow: "wan" },
        }],
      });
      fake.emit(chatId, {
        event: "message",
        chat_id: chatId,
        text: "",
        kind: "progress",
        tool_events: [{
          phase: "progress",
          call_id: "comfy-1",
          name: "mcp_comfy_generate_video",
          progress: 35,
          total: 100,
          message: "Starting ComfyUI",
        }],
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].toolEvents).toEqual([
      expect.objectContaining({
        phase: "progress",
        call_id: "comfy-1",
        progress: 35,
        total: 100,
        message: "Starting ComfyUI",
      }),
    ]);

    act(() => {
      fake.emit(chatId, {
        event: "message",
        chat_id: chatId,
        text: "",
        kind: "progress",
        tool_events: [{
          phase: "progress",
          call_id: "comfy-1",
          name: "mcp_comfy_generate_video",
          progress: 62,
          total: 100,
          message: "ComfyUI is generating prompt...",
        }],
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].toolEvents).toEqual([
      expect.objectContaining({
        call_id: "comfy-1",
        progress: 62,
        message: "ComfyUI is generating prompt...",
      }),
    ]);

    act(() => {
      fake.emit(chatId, {
        event: "message",
        chat_id: chatId,
        text: "",
        kind: "progress",
        tool_events: [{
          phase: "end",
          call_id: "comfy-1",
          name: "mcp_comfy_generate_video",
          arguments: { workflow: "wan" },
          result: { status: "completed" },
        }],
      });
    });
    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].toolEvents).toEqual([
      expect.objectContaining({ phase: "end", call_id: "comfy-1" }),
    ]);
    expect(result.current.messages[0].toolEvents?.[0].message).toBeUndefined();
  });

  it("replaces a hosted search placeholder when its query arrives", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-hosted-search", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-hosted-search", {
        event: "message",
        chat_id: "chat-hosted-search",
        text: "web_search()",
        kind: "tool_hint",
        tool_events: [{
          phase: "start",
          call_id: "ws-1",
          name: "web_search",
          arguments: {},
        }],
      });
      fake.emit("chat-hosted-search", {
        event: "message",
        chat_id: "chat-hosted-search",
        text: "",
        kind: "progress",
        tool_events: [{
          phase: "end",
          call_id: "ws-1",
          name: "web_search",
          arguments: { query: "nanobot news" },
          result: { status: "completed" },
        }],
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].traces).toEqual([
      'web_search({"query":"nanobot news"})',
    ]);
    expect(result.current.messages[0].toolEvents).toMatchObject([{
      phase: "end",
      call_id: "ws-1",
      arguments: { query: "nanobot news" },
    }]);
  });

  it("keeps phase updates when a tool event trace line is deduped", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-tool-phase", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    const args = { name: "github", args: ["repo", "view"], json: "true" };
    act(() => {
      fake.emit("chat-tool-phase", {
        event: "message",
        chat_id: "chat-tool-phase",
        text: "",
        kind: "tool_hint",
        tool_events: [{
          phase: "start",
          call_id: "call-cli",
          name: "run_cli_app",
          arguments: args,
        }],
      });
      fake.emit("chat-tool-phase", {
        event: "message",
        chat_id: "chat-tool-phase",
        text: "",
        kind: "progress",
        tool_events: [{
          phase: "error",
          call_id: "call-cli",
          name: "run_cli_app",
          arguments: args,
          error: "Error: CLI app 'github' not found",
        }],
      });
    });

    expect(result.current.messages[0].traces).toEqual([
      'run_cli_app({"name":"github","args":["repo","view"],"json":"true"})',
    ]);
    expect(result.current.messages[0].toolEvents).toMatchObject([
      {
        phase: "error",
        call_id: "call-cli",
        name: "run_cli_app",
        error: "Error: CLI app 'github' not found",
      },
    ]);
  });

  it("renders live file_edit events as their own activity trace", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-file-edit", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-file-edit", {
        event: "message",
        chat_id: "chat-file-edit",
        text: 'write_file({"path":"foo.txt"})',
        kind: "tool_hint",
      });
      fake.emit("chat-file-edit", {
        event: "file_edit",
        chat_id: "chat-file-edit",
        edits: [{
          call_id: "call-write",
          tool: "write_file",
          path: "foo.txt",
          phase: "start",
          added: 1,
          deleted: 0,
          approximate: true,
          status: "editing",
        }],
      });
      fake.emit("chat-file-edit", {
        event: "file_edit",
        chat_id: "chat-file-edit",
        edits: [{
          call_id: "call-write",
          tool: "write_file",
          path: "foo.txt",
          phase: "end",
          added: 3,
          deleted: 1,
          approximate: false,
          status: "done",
        }],
      });
    });

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[0]).toMatchObject({
      role: "tool",
      kind: "trace",
      traces: ['write_file({"path":"foo.txt"})'],
    });
    expect(result.current.messages[1]).toMatchObject({
      role: "tool",
      kind: "trace",
      fileEdits: [{
        call_id: "call-write",
        status: "done",
        added: 3,
        deleted: 1,
        approximate: false,
      }],
    });
    expect(result.current.messages[1].activitySegmentId).toBeTruthy();
    expect(result.current.messages[1].activitySegmentId).not.toBe(
      result.current.messages[0].activitySegmentId,
    );
  });

  it("replaces matching write_file tool events with live file edit activity", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-file-edit-events", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-file-edit-events", {
        event: "message",
        chat_id: "chat-file-edit-events",
        text: 'write_file({"path":"foo.txt"})',
        kind: "tool_hint",
        tool_events: [{
          phase: "start",
          call_id: "call-write",
          name: "write_file",
          arguments: { path: "foo.txt", content: "hello\n" },
        }],
      });
      fake.emit("chat-file-edit-events", {
        event: "file_edit",
        chat_id: "chat-file-edit-events",
        edits: [{
          call_id: "call-write",
          tool: "write_file",
          path: "foo.txt",
          phase: "start",
          added: 1,
          deleted: 0,
          approximate: true,
          status: "editing",
        }],
      });
      fake.emit("chat-file-edit-events", {
        event: "message",
        chat_id: "chat-file-edit-events",
        text: "",
        kind: "progress",
        tool_events: [{
          phase: "end",
          call_id: "call-write",
          name: "write_file",
          arguments: { path: "foo.txt", content: "hello\n" },
          result: "ok",
        }],
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0]).toMatchObject({
      role: "tool",
      kind: "trace",
      traces: [],
      fileEdits: [{
        call_id: "call-write",
        tool: "write_file",
        path: "foo.txt",
        status: "editing",
      }],
    });
    expect(result.current.messages[0].toolEvents).toBeUndefined();
  });

  it("keeps live file edits separate from mixed non-file tool traces", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-file-edit-mixed-tools", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-file-edit-mixed-tools", {
        event: "message",
        chat_id: "chat-file-edit-mixed-tools",
        text: "",
        kind: "tool_hint",
        tool_events: [
          {
            phase: "start",
            call_id: "call-read",
            name: "read_file",
            arguments: { path: "quicksort.py" },
          },
          {
            phase: "start",
            call_id: "call-write",
            name: "write_file",
            arguments: { path: "sorting/quicksort.py", content: "def quicksort():\n" },
          },
        ],
      });
      fake.emit("chat-file-edit-mixed-tools", {
        event: "file_edit",
        chat_id: "chat-file-edit-mixed-tools",
        edits: [{
          call_id: "call-write",
          tool: "write_file",
          path: "sorting/quicksort.py",
          phase: "end",
          added: 3,
          deleted: 0,
          approximate: false,
          status: "done",
        }],
      });
    });

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[0]).toMatchObject({
      role: "tool",
      kind: "trace",
      traces: ['read_file({"path":"quicksort.py"})'],
    });
    expect(result.current.messages[0].toolEvents?.map((event) => event.name)).toEqual(["read_file"]);
    expect(result.current.messages[0].fileEdits).toBeUndefined();
    expect(result.current.messages[1]).toMatchObject({
      role: "tool",
      kind: "trace",
      traces: [],
      fileEdits: [{
        call_id: "call-write",
        tool: "write_file",
        path: "sorting/quicksort.py",
        status: "done",
      }],
    });
    expect(result.current.messages[1].toolEvents).toBeUndefined();
  });

  it("keeps every file from one apply_patch call", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-apply-patch-many", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-apply-patch-many", {
        event: "message",
        chat_id: "chat-apply-patch-many",
        text: "apply_patch()",
        kind: "tool_hint",
        tool_events: [{
          phase: "start",
          call_id: "call-patch",
          name: "apply_patch",
          arguments: { edits: [] },
        }],
      });
      fake.emit("chat-apply-patch-many", {
        event: "file_edit",
        chat_id: "chat-apply-patch-many",
        edits: [
          {
            call_id: "call-patch",
            tool: "apply_patch",
            path: "USER.md",
            phase: "end",
            added: 0,
            deleted: 3,
            approximate: false,
            status: "done",
          },
          {
            call_id: "call-patch",
            tool: "apply_patch",
            path: "MEMORY.md",
            phase: "end",
            added: 0,
            deleted: 4,
            approximate: false,
            status: "done",
          },
        ],
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].traces).toEqual([]);
    expect(result.current.messages[0].toolEvents).toBeUndefined();
    expect(result.current.messages[0].fileEdits?.map((edit) => edit.path)).toEqual([
      "USER.md",
      "MEMORY.md",
    ]);
  });

  it("upgrades pending file_edit placeholders when the path arrives", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-file-edit-pending", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-file-edit-pending", {
        event: "file_edit",
        chat_id: "chat-file-edit-pending",
        edits: [{
          call_id: "call-write",
          tool: "write_file",
          path: "",
          phase: "start",
          added: 1,
          deleted: 0,
          approximate: true,
          status: "editing",
          pending: true,
        }],
      });
      fake.emit("chat-file-edit-pending", {
        event: "file_edit",
        chat_id: "chat-file-edit-pending",
        edits: [{
          call_id: "call-write",
          tool: "write_file",
          path: "foo.txt",
          phase: "start",
          added: 12,
          deleted: 0,
          approximate: true,
          status: "editing",
        }],
      });
    });

    const fileEditMessages = result.current.messages.filter((message) => message.fileEdits?.length);
    expect(fileEditMessages).toHaveLength(1);
    expect(fileEditMessages[0].fileEdits).toEqual([{
      call_id: "call-write",
      tool: "write_file",
      path: "foo.txt",
      phase: "start",
      added: 12,
      deleted: 0,
      approximate: true,
      status: "editing",
    }]);
  });

  it("merges file_edit updates after interleaved progress events", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-file-edit-progress", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-file-edit-progress", {
        event: "message",
        chat_id: "chat-file-edit-progress",
        text: 'write_file({"path":"foo.txt"})',
        kind: "tool_hint",
      });
      fake.emit("chat-file-edit-progress", {
        event: "file_edit",
        chat_id: "chat-file-edit-progress",
        edits: [{
          call_id: "call-write",
          tool: "write_file",
          path: "foo.txt",
          phase: "start",
          added: 12,
          deleted: 0,
          approximate: true,
          status: "editing",
        }],
      });
      fake.emit("chat-file-edit-progress", {
        event: "message",
        chat_id: "chat-file-edit-progress",
        text: "still working",
        kind: "progress",
      });
      fake.emit("chat-file-edit-progress", {
        event: "file_edit",
        chat_id: "chat-file-edit-progress",
        edits: [{
          call_id: "call-write",
          tool: "write_file",
          path: "foo.txt",
          phase: "end",
          added: 30,
          deleted: 0,
          approximate: false,
          status: "done",
        }],
      });
    });

    const fileEditMessages = result.current.messages.filter((message) => message.fileEdits?.length);
    expect(fileEditMessages).toHaveLength(1);
    expect(fileEditMessages[0].fileEdits).toEqual([{
      call_id: "call-write",
      tool: "write_file",
      path: "foo.txt",
      phase: "end",
      added: 30,
      deleted: 0,
      approximate: false,
      status: "done",
    }]);
  });

  it("keeps interrupted pre-tool text as assistant output before activity", async () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-stream-segments", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-stream-segments", {
        event: "delta",
        chat_id: "chat-stream-segments",
        text: "I created the files.",
      });
      fake.emit("chat-stream-segments", {
        event: "stream_end",
        chat_id: "chat-stream-segments",
      });
      fake.emit("chat-stream-segments", {
        event: "message",
        chat_id: "chat-stream-segments",
        text: 'write_file({"path":"minecraft-fps/options.txt"})',
        kind: "tool_hint",
      });
      fake.emit("chat-stream-segments", {
        event: "delta",
        chat_id: "chat-stream-segments",
        text: "Now I will summarize the edits.",
      });
    });

    await flushStreamFrame();

    expect(result.current.messages).toHaveLength(3);
    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "I created the files.",
    });
    expect(result.current.messages[1]).toMatchObject({
      role: "tool",
      kind: "trace",
      traces: ['write_file({"path":"minecraft-fps/options.txt"})'],
    });
    expect(result.current.messages[2]).toMatchObject({
      role: "assistant",
      content: "Now I will summarize the edits.",
    });
  });

  it("does not replace interrupted pre-tool text with final stream_end text", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-stream-end-final", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-stream-end-final", {
        event: "delta",
        chat_id: "chat-stream-end-final",
        text: "I will inspect the project first.",
      });
      fake.emit("chat-stream-end-final", {
        event: "stream_end",
        chat_id: "chat-stream-end-final",
      });
      fake.emit("chat-stream-end-final", {
        event: "message",
        chat_id: "chat-stream-end-final",
        text: 'exec({"cmd":"ls"})',
        kind: "tool_hint",
      });
      fake.emit("chat-stream-end-final", {
        event: "stream_end",
        chat_id: "chat-stream-end-final",
        text: "Done. Open index.html to play.",
      });
    });

    expect(result.current.messages).toHaveLength(3);
    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "I will inspect the project first.",
    });
    expect(result.current.messages[1]).toMatchObject({
      role: "tool",
      kind: "trace",
      traces: ['exec({"cmd":"ls"})'],
    });
    expect(result.current.messages[2]).toMatchObject({
      role: "assistant",
      content: "Done. Open index.html to play.",
      isStreaming: true,
    });
  });

  it("splits live assistant output around tool hints without moving it into reasoning", async () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-live-segments", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-live-segments", {
        event: "delta",
        chat_id: "chat-live-segments",
        text: "Lint passed; now rendering the video.",
      });
      fake.emit("chat-live-segments", {
        event: "message",
        chat_id: "chat-live-segments",
        text: 'exec({"cmd":"hyperframes render"})',
        kind: "tool_hint",
      });
      fake.emit("chat-live-segments", {
        event: "delta",
        chat_id: "chat-live-segments",
        text: "Rendered successfully.",
      });
    });

    await flushStreamFrame();

    expect(result.current.messages).toHaveLength(3);
    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "Lint passed; now rendering the video.",
    });
    expect(result.current.messages[0].reasoning).toBeUndefined();
    expect(result.current.messages[1]).toMatchObject({
      role: "tool",
      kind: "trace",
      traces: ['exec({"cmd":"hyperframes render"})'],
    });
    expect(result.current.messages[2]).toMatchObject({
      role: "assistant",
      content: "Rendered successfully.",
    });
    expect(result.current.messages[2].reasoning).toBeUndefined();
  });

  it("opens a new activity segment for reasoning after file edit activity", async () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-file-segments", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-file-segments", {
        event: "reasoning_delta",
        chat_id: "chat-file-segments",
        text: "Plan.",
      });
      fake.emit("chat-file-segments", {
        event: "reasoning_end",
        chat_id: "chat-file-segments",
      });
      fake.emit("chat-file-segments", {
        event: "message",
        chat_id: "chat-file-segments",
        text: 'edit_file({"path":"foo.txt"})',
        kind: "tool_hint",
      });
      fake.emit("chat-file-segments", {
        event: "file_edit",
        chat_id: "chat-file-segments",
        edits: [{
          call_id: "call-edit",
          tool: "edit_file",
          path: "foo.txt",
          phase: "start",
          added: 1,
          deleted: 1,
          approximate: true,
          status: "editing",
        }],
      });
      fake.emit("chat-file-segments", {
        event: "reasoning_delta",
        chat_id: "chat-file-segments",
        text: "Review result.",
      });
    });

    await flushStreamFrame();

    expect(result.current.messages).toHaveLength(4);
    const firstSegment = result.current.messages[0].activitySegmentId;
    expect(firstSegment).toBeTruthy();
    expect(result.current.messages[1].activitySegmentId).toBe(firstSegment);
    expect(result.current.messages[2].activitySegmentId).toBeTruthy();
    expect(result.current.messages[2].activitySegmentId).not.toBe(firstSegment);
    expect(result.current.messages[3].activitySegmentId).toBeTruthy();
    expect(result.current.messages[3].activitySegmentId).not.toBe(result.current.messages[2].activitySegmentId);
  });

  it("keeps file edit blocks ordered across a new reasoning phase", async () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-file-order", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-file-order", {
        event: "file_edit",
        chat_id: "chat-file-order",
        edits: [{
          call_id: "call-one",
          tool: "write_file",
          path: "one.txt",
          phase: "start",
          added: 10,
          deleted: 0,
          approximate: true,
          status: "editing",
        }],
      });
      fake.emit("chat-file-order", {
        event: "reasoning_delta",
        chat_id: "chat-file-order",
        text: "Check the next file.",
      });
    });

    await flushStreamFrame();

    act(() => {
      fake.emit("chat-file-order", {
        event: "file_edit",
        chat_id: "chat-file-order",
        edits: [{
          call_id: "call-two",
          tool: "write_file",
          path: "two.txt",
          phase: "start",
          added: 20,
          deleted: 0,
          approximate: true,
          status: "editing",
        }],
      });
    });

    expect(result.current.messages.map((message) => message.fileEdits?.[0]?.path ?? message.reasoning)).toEqual([
      "one.txt",
      "Check the next file.",
      "two.txt",
    ]);
    const fileEditSegments = result.current.messages
      .filter((message) => message.fileEdits?.length)
      .map((message) => message.activitySegmentId);
    expect(fileEditSegments).toHaveLength(2);
    expect(fileEditSegments[0]).not.toBe(fileEditSegments[1]);
  });

  it("accumulates reasoning_delta chunks on a placeholder until reasoning_end", async () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-r", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-r", {
        event: "reasoning_delta",
        chat_id: "chat-r",
        text: "Let me think ",
      });
      fake.emit("chat-r", {
        event: "reasoning_delta",
        chat_id: "chat-r",
        text: "step by step.",
      });
    });

    await flushStreamFrame();

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].role).toBe("assistant");
    expect(result.current.messages[0].reasoning).toBe("Let me think step by step.");
    expect(result.current.messages[0].reasoningStreaming).toBe(true);

    act(() => {
      fake.emit("chat-r", { event: "reasoning_end", chat_id: "chat-r" });
    });

    expect(result.current.messages[0].reasoningStreaming).toBe(false);
    expect(result.current.messages[0].reasoning).toBe("Let me think step by step.");
  });

  it("absorbs a streaming reasoning placeholder into the answer turn that follows", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-r2", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-r2", {
        event: "reasoning_delta",
        chat_id: "chat-r2",
        text: "Plan first.",
      });
      fake.emit("chat-r2", { event: "reasoning_end", chat_id: "chat-r2" });
      fake.emit("chat-r2", {
        event: "delta",
        chat_id: "chat-r2",
        text: "The answer is 42.",
      });
      fake.emit("chat-r2", { event: "stream_end", chat_id: "chat-r2" });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].content).toBe("The answer is 42.");
    expect(result.current.messages[0].reasoning).toBe("Plan first.");
    expect(result.current.messages[0].reasoningStreaming).toBe(false);
  });

  it("ignores empty reasoning_delta frames", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-r3", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-r3", {
        event: "reasoning_delta",
        chat_id: "chat-r3",
        text: "",
      });
    });

    expect(result.current.messages).toHaveLength(0);
  });

  it("treats legacy kind=reasoning messages as a complete delta + end pair", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-r4", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-r4", {
        event: "message",
        chat_id: "chat-r4",
        text: "one-shot reasoning",
        kind: "reasoning",
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].reasoning).toBe("one-shot reasoning");
    expect(result.current.messages[0].reasoningStreaming).toBe(false);
  });

  it("starts a new Thought block when reasoning arrives after visible output", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-r5", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-r5", {
        event: "delta",
        chat_id: "chat-r5",
        text: "hi~",
      });
      fake.emit("chat-r5", { event: "stream_end", chat_id: "chat-r5" });
      fake.emit("chat-r5", {
        event: "reasoning_delta",
        chat_id: "chat-r5",
        text: "This reasoning arrived after the answer stream.",
      });
      fake.emit("chat-r5", { event: "reasoning_end", chat_id: "chat-r5" });
    });

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[0].content).toBe("hi~");
    expect(result.current.messages[0].reasoning).toBeUndefined();
    expect(result.current.messages[1].content).toBe("");
    expect(result.current.messages[1].reasoning).toBe(
      "This reasoning arrived after the answer stream.",
    );
    expect(result.current.messages[1].reasoningStreaming).toBe(false);
  });

  it("stamps completed live Thought blocks with their own latency", async () => {
    const dateNow = vi.spyOn(Date, "now");
    let now = Date.UTC(2026, 5, 1, 0, 0, 0);
    dateNow.mockImplementation(() => now);
    try {
      const fake = fakeClient();
      const { result } = renderHook(() => useKohakuStream("chat-r5-lat", EMPTY_MESSAGES), {
        wrapper: wrap(fake.client),
      });
      await act(async () => {});

      act(() => {
        fake.emit("chat-r5-lat", {
          event: "reasoning_delta",
          chat_id: "chat-r5-lat",
          text: "Thinking through the tests.",
        });
      });
      await act(async () => {
        await new Promise<void>((resolve) => window.requestAnimationFrame(() => resolve()));
      });

      expect(result.current.messages[0].createdAt).toBe(now);
      now += 2100;
      act(() => {
        fake.emit("chat-r5-lat", { event: "reasoning_end", chat_id: "chat-r5-lat" });
      });

      expect(result.current.messages[0].reasoningStreaming).toBe(false);
      expect(result.current.messages[0].latencyMs).toBe(2100);
    } finally {
      dateNow.mockRestore();
    }
  });

  it("keeps alternating reasoning and answer deltas in separate ordered blocks", async () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-r5b", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-r5b", {
        event: "reasoning_delta",
        chat_id: "chat-r5b",
        text: "Plan first.",
      });
      fake.emit("chat-r5b", {
        event: "delta",
        chat_id: "chat-r5b",
        text: "Visible progress.",
      });
      fake.emit("chat-r5b", {
        event: "reasoning_delta",
        chat_id: "chat-r5b",
        text: "Think again.",
      });
      fake.emit("chat-r5b", {
        event: "delta",
        chat_id: "chat-r5b",
        text: "Final visible text.",
      });
    });

    await flushStreamFrame();

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      reasoning: "Plan first.",
      content: "Visible progress.",
    });
    expect(result.current.messages[1]).toMatchObject({
      role: "assistant",
      reasoning: "Think again.",
      content: "Final visible text.",
    });
    expect(result.current.messages[1].activitySegmentId).not.toBe(
      result.current.messages[0].activitySegmentId,
    );
  });

  it("does not attach a new turn's reasoning across the latest user boundary", async () => {
    const fake = fakeClient();
    const initialMessages = [
      {
        id: "a-prev",
        role: "assistant" as const,
        content: "Previous answer.",
        reasoning: "Previous thought.",
        createdAt: Date.now(),
      },
      {
        id: "u-next",
        role: "user" as const,
        content: "Next question",
        createdAt: Date.now(),
      },
    ];
    const { result } = renderHook(
      () => useKohakuStream("chat-r6", initialMessages),
      { wrapper: wrap(fake.client) },
    );

    act(() => {
      fake.emit("chat-r6", {
        event: "reasoning_delta",
        chat_id: "chat-r6",
        text: "New turn thinking.",
      });
    });

    await flushStreamFrame();

    expect(result.current.messages).toHaveLength(3);
    expect(result.current.messages[0].reasoning).toBe("Previous thought.");
    expect(result.current.messages[2].role).toBe("assistant");
    expect(result.current.messages[2].content).toBe("");
    expect(result.current.messages[2].reasoning).toBe("New turn thinking.");
    expect(result.current.messages[2].reasoningStreaming).toBe(true);
  });

  it("does not attach reasoning across a tool trace boundary", async () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-r7", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-r7", {
        event: "reasoning_delta",
        chat_id: "chat-r7",
        text: "First reasoning.",
      });
      fake.emit("chat-r7", { event: "reasoning_end", chat_id: "chat-r7" });
      fake.emit("chat-r7", {
        event: "message",
        chat_id: "chat-r7",
        text: "web_search({\"query\":\"OpenClaw\"})",
        kind: "tool_hint",
      });
      fake.emit("chat-r7", {
        event: "reasoning_delta",
        chat_id: "chat-r7",
        text: "Second reasoning.",
      });
    });

    await flushStreamFrame();

    expect(result.current.messages).toHaveLength(3);
    expect(result.current.messages.map((m) => m.kind ?? "message")).toEqual([
      "message",
      "trace",
      "message",
    ]);
    expect(result.current.messages[0].reasoning).toBe("First reasoning.");
    expect(result.current.messages[1].traces).toEqual([
      "web_search({\"query\":\"OpenClaw\"})",
    ]);
    expect(result.current.messages[2].reasoning).toBe("Second reasoning.");
  });

  it("preserves closed reasoning slices when the tool trace is unavailable", async () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-r8", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-r8", {
        event: "reasoning_delta",
        chat_id: "chat-r8",
        text: "First reasoning.",
        turn_id: "turn-r8",
        turn_phase: "reasoning",
        turn_seq: 1,
      });
      fake.emit("chat-r8", {
        event: "reasoning_end",
        chat_id: "chat-r8",
        turn_id: "turn-r8",
        turn_phase: "reasoning",
        turn_seq: 2,
      });
      fake.emit("chat-r8", {
        event: "reasoning_delta",
        chat_id: "chat-r8",
        text: "Second reasoning.",
        turn_id: "turn-r8",
        turn_phase: "reasoning",
        turn_seq: 3,
      });
      fake.emit("chat-r8", {
        event: "reasoning_end",
        chat_id: "chat-r8",
        turn_id: "turn-r8",
        turn_phase: "reasoning",
        turn_seq: 4,
      });
      fake.emit("chat-r8", {
        event: "message",
        chat_id: "chat-r8",
        text: "Final answer.",
        turn_id: "turn-r8",
        turn_phase: "answer",
        turn_seq: 5,
      });
      fake.emit("chat-r8", {
        event: "turn_end",
        chat_id: "chat-r8",
        turn_id: "turn-r8",
        turn_phase: "complete",
        turn_seq: 6,
      });
    });

    await flushStreamFrame();

    expect(result.current.messages.map((message) => ({
      reasoning: message.reasoning,
      content: message.content,
    }))).toEqual([
      { reasoning: "First reasoning.", content: "" },
      { reasoning: "Second reasoning.", content: "Final answer." },
    ]);

    const units = normalizeActivityTimeline(result.current.messages);
    expect(units).toHaveLength(2);
    expect(units[0].type === "activity" ? units[0].messages.map((message) => (
      message.reasoning || message.traces?.[0]
    )) : []).toEqual([
      "First reasoning.",
      "Second reasoning.",
    ]);
    expect(units[1]).toMatchObject({
      type: "message",
      message: { content: "Final answer." },
    });
  });

  it("keeps tool-call reasoning before the matching live tool trace", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-tool-reasoning", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-tool-reasoning", {
        event: "reasoning_delta",
        chat_id: "chat-tool-reasoning",
        text: "I should search first.",
      });
      fake.emit("chat-tool-reasoning", {
        event: "reasoning_end",
        chat_id: "chat-tool-reasoning",
      });
      fake.emit("chat-tool-reasoning", {
        event: "message",
        chat_id: "chat-tool-reasoning",
        text: "web_search({\"query\":\"hermes\"})",
        kind: "tool_hint",
      });
      fake.emit("chat-tool-reasoning", {
        event: "turn_end",
        chat_id: "chat-tool-reasoning",
      });
    });

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "",
      reasoning: "I should search first.",
      reasoningStreaming: false,
      isStreaming: false,
    });
    expect(result.current.messages[1]).toMatchObject({
      role: "tool",
      kind: "trace",
      traces: ["web_search({\"query\":\"hermes\"})"],
    });
  });

  it("absorbs non-streamed final answers into the preceding reasoning placeholder", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-final-reasoning", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-final-reasoning", {
        event: "message",
        chat_id: "chat-final-reasoning",
        text: "web_search({\"query\":\"hermes\"})",
        kind: "tool_hint",
      });
      fake.emit("chat-final-reasoning", {
        event: "reasoning_delta",
        chat_id: "chat-final-reasoning",
        text: "Got results; now summarize.",
      });
      fake.emit("chat-final-reasoning", {
        event: "reasoning_end",
        chat_id: "chat-final-reasoning",
      });
      fake.emit("chat-final-reasoning", {
        event: "message",
        chat_id: "chat-final-reasoning",
        text: "Hermes is an open-source agent project.",
      });
      fake.emit("chat-final-reasoning", {
        event: "turn_end",
        chat_id: "chat-final-reasoning",
      });
    });

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[0]).toMatchObject({
      role: "tool",
      kind: "trace",
    });
    expect(result.current.messages[1]).toMatchObject({
      role: "assistant",
      content: "Hermes is an open-source agent project.",
      reasoning: "Got results; now summarize.",
      reasoningStreaming: false,
      isStreaming: false,
    });
  });

  it("preserves reasoning-only output when a turn ends without an answer", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-empty-thinking", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-empty-thinking", {
        event: "reasoning_delta",
        chat_id: "chat-empty-thinking",
        text: "thinking without final text",
      });
      fake.emit("chat-empty-thinking", {
        event: "reasoning_end",
        chat_id: "chat-empty-thinking",
      });
      fake.emit("chat-empty-thinking", {
        event: "turn_end",
        chat_id: "chat-empty-thinking",
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "",
      reasoning: "thinking without final text",
      reasoningStreaming: false,
      isStreaming: false,
    });
    expect(result.current.isStreaming).toBe(false);
  });

  it("keeps earlier reasoning before sending the next user turn", () => {
    const fake = fakeClient();
    const initialMessages = [
      {
        id: "stale-thinking",
        role: "assistant" as const,
        content: "",
        reasoning: "leftover thinking",
        reasoningStreaming: false,
        createdAt: Date.now(),
      },
    ];
    const { result } = renderHook(
      () => useKohakuStream("chat-stale-thinking", initialMessages),
      { wrapper: wrap(fake.client) },
    );

    act(() => {
      result.current.send("fine");
    });

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      reasoning: "leftover thinking",
    });
    expect(result.current.messages[1].role).toBe("user");
    expect(result.current.messages[1].content).toBe("fine");
    expect(result.current.messages[1].turnId).toEqual(expect.any(String));
    expect(result.current.messages[1].turnPhase).toBe("user");
    expect(result.current.messages[1].deliveryStatus).toBe("sending");
  });

  it("returns the submitted turn identity used by the optimistic row and wire frame", () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-submitted-turn", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );

    let submitted: ReturnType<typeof result.current.send> = null;
    act(() => {
      submitted = result.current.send("bind the camera");
    });

    expect(submitted).not.toBeNull();
    expect(submitted?.sideChannel).toBe(false);
    expect(result.current.messages[0]).toMatchObject({
      id: submitted?.userMessageId,
      turnId: submitted?.turnId,
      role: "user",
    });
    expect(fake.client.sendMessage).toHaveBeenCalledWith(
      "chat-submitted-turn",
      "bind the camera",
      undefined,
      expect.objectContaining({ turnId: submitted?.turnId }),
    );
  });

  it("marks an optimistic turn accepted when its acknowledgement arrives", () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-accept-one", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );
    let submitted: ReturnType<typeof result.current.send> = null;
    act(() => {
      submitted = result.current.send("hello");
    });

    act(() => {
      fake.emit("chat-accept-one", {
        event: "message_accepted",
        chat_id: "chat-accept-one",
        turn_id: submitted!.turnId,
      });
    });

    expect(result.current.messages).toEqual([
      expect.objectContaining({
        id: submitted!.userMessageId,
        deliveryStatus: "accepted",
      }),
    ]);
  });

  it("resolves queued admission only on the owner receipt, not the route acceptance", async () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-admission-receipt", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );
    let submitted: ReturnType<typeof result.current.send> = null;
    act(() => {
      submitted = result.current.send("hold until admitted");
    });
    let admitted: boolean | null = null;
    void submitted!.admission!.then((value) => {
      admitted = value;
    });

    act(() => {
      fake.emit("chat-admission-receipt", {
        event: "message_accepted",
        chat_id: "chat-admission-receipt",
        turn_id: submitted!.turnId,
        starts_turn: true,
      });
    });
    await act(async () => { await Promise.resolve(); });
    expect(admitted).toBeNull();

    act(() => {
      fake.emit("chat-admission-receipt", {
        event: "message_admitted",
        chat_id: "chat-admission-receipt",
        turn_id: submitted!.turnId,
        attempt_id: submitted!.turnId,
        starts_turn: true,
      });
    });
    await act(async () => { await Promise.resolve(); });
    expect(admitted).toBe(true);
  });

  it("reconciles a pending queued attempt from an owner run status after reconnect", async () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-admission-reconnect", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );
    let submitted: ReturnType<typeof result.current.send> = null;
    act(() => {
      submitted = result.current.send("reconnect proof");
    });
    let admitted: boolean | null = null;
    void submitted!.admission!.then((value) => {
      admitted = value;
    });

    act(() => {
      fake.emit("chat-admission-reconnect", {
        event: "goal_status",
        chat_id: "chat-admission-reconnect",
        status: "running",
        turn_id: submitted!.turnId,
        started_at: 1234,
      });
    });
    await act(async () => { await Promise.resolve(); });
    expect(admitted).toBe(true);
  });

  it("projects a user turn submitted from another attached client exactly once", () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-shared", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );
    const event: InboundEvent = {
      event: "user_message",
      chat_id: "chat-shared",
      text: "hello from terminal A",
      turn_id: "remote-turn",
      active_turn_id: "remote-turn",
      starts_turn: true,
      started_at: 1_700_000_000,
      media_urls: [{ kind: "file", url: "/api/media/sig/report", name: "report.pdf" }],
      cli_apps: [{ name: "drawio", display_name: "Draw.io" }],
      mcp_presets: [{ name: "github", display_name: "GitHub" }],
      session_mentions: [{
        name: "pricing",
        session_key: "websocket:pricing",
        title: "Pricing",
      }],
    };

    act(() => {
      fake.emit("chat-shared", event);
      fake.emit("chat-shared", event);
    });

    expect(result.current.messages).toEqual([
      expect.objectContaining({
        role: "user",
        content: "hello from terminal A",
        turnId: "remote-turn",
        deliveryStatus: "accepted",
        createdAt: expect.any(Number),
        media: [{ kind: "file", url: "/api/media/sig/report", name: "report.pdf" }],
        cliApps: [{ name: "drawio", display_name: "Draw.io" }],
        mcpPresets: [{ name: "github", display_name: "GitHub" }],
        sessionMentions: [{
          name: "pricing",
          session_key: "websocket:pricing",
          title: "Pricing",
        }],
      }),
    ]);
    expect(result.current.isStreaming).toBe(true);
    expect(result.current.runStartedAt).toBe(1_700_000_000);
  });

  it("deduplicates Home inputs against live and replayed prompt IDs", () => {
    const fake = fakeClient();
    const saved: UIMessage[] = [{ id: "saved", promptId: "p1", role: "user", content: "Review", createdAt: 1 }];
    const { result } = renderHook(() => useKohakuStream("chat-target", saved), { wrapper: wrap(fake.client) });
    act(() => {
      for (const id of ["p1", "p2", "p2"]) {
        fake.emit("chat-target", { event: "user_message", chat_id: "chat-target", text: "Review",
          starts_turn: false, provenance: { home_prompt_id: id } });
      }
    });
    expect(result.current.messages).toEqual([saved[0], expect.objectContaining({
      source: { kind: "home" }, promptId: "p2", content: "Review",
    })]);
  });

  it("projects a cross-session input with its public handle exactly once", () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-target", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );
    const event: InboundEvent = {
      event: "user_message",
      chat_id: "chat-target",
      text: "Please review this.",
      created_at_ms: 1_700_000_000_123,
      starts_turn: false,
      provenance: {
        session_message: {
          message_id: "message-1",
          session: {
            id: "handle_0123456789abcdef0123456789abcdef",
            name: "mira-0123456789",
          },
        },
      },
    };

    act(() => {
      fake.emit("chat-target", event);
      fake.emit("chat-target", event);
    });

    expect(result.current.messages).toEqual([expect.objectContaining({
      id: "session-message:message-1",
      role: "user",
      content: "Please review this.",
      createdAt: 1_700_000_000_123,
      sessionMessage: event.provenance?.session_message,
    })]);
    expect(result.current.isStreaming).toBe(true);
  });

  it("marks only the optimistic turn named by a correlated rejection as failed", () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-reject-one", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );
    let first: ReturnType<typeof result.current.send> = null;
    let second: ReturnType<typeof result.current.send> = null;
    act(() => {
      first = result.current.send("first");
      second = result.current.send("second");
    });
    fake.setUnsettled("chat-reject-one", true);

    act(() => {
      fake.emitError({
        kind: "turn_rejected",
        detail: "message_rejected",
        chatId: "chat-reject-one",
        turnId: first!.turnId,
      });
    });

    expect(result.current.messages).toEqual([
      expect.objectContaining({
        id: first!.userMessageId,
        turnId: first!.turnId,
        content: "first",
        deliveryStatus: "failed",
        deliveryErrorKind: "turn_rejected",
      }),
      expect.objectContaining({
        id: second!.userMessageId,
        turnId: second!.turnId,
        content: "second",
        deliveryStatus: "sending",
      }),
    ]);
    expect(result.current.isStreaming).toBe(true);
    expect(result.current.streamError).toMatchObject({
      kind: "turn_rejected",
      turnId: first!.turnId,
    });
  });

  it("marks only the matching sending row unknown and preserves partial turn activity on disconnect", () => {
    const fake = fakeClient();
    const partialMessages: UIMessage[] = [
      {
        id: "u-uncertain",
        role: "user",
        content: "question",
        createdAt: 1,
        turnId: "turn-uncertain",
        deliveryStatus: "sending",
      },
      {
        id: "a-partial",
        role: "assistant",
        content: "partial answer",
        createdAt: 2,
        turnId: "turn-uncertain",
        isStreaming: true,
      },
      {
        id: "tool-partial",
        role: "tool",
        content: "tool activity",
        createdAt: 3,
        turnId: "turn-uncertain",
      },
      {
        id: "u-other-turn",
        role: "user",
        content: "another question",
        createdAt: 4,
        turnId: "turn-other",
        deliveryStatus: "sending",
      },
      {
        id: "a-activity",
        role: "assistant",
        kind: "trace",
        content: "working",
        createdAt: 5,
        turnId: "turn-uncertain",
      },
    ];
    const { result } = renderHook(
      () => useKohakuStream("chat-uncertain", partialMessages),
      { wrapper: wrap(fake.client) },
    );
    fake.setUnsettled("chat-uncertain", true);

    act(() => {
      fake.emitError({
        kind: "connection_closed",
        chatId: "another-chat",
        turnId: "turn-uncertain",
      });
      fake.emitError({
        kind: "connection_closed",
        chatId: "chat-uncertain",
        turnId: "turn-missing",
      });
    });

    expect(result.current.messages).toEqual(partialMessages);
    expect(result.current.isStreaming).toBe(true);

    act(() => {
      fake.emitError({
        kind: "connection_closed",
        chatId: "chat-uncertain",
        turnId: "turn-uncertain",
      });
      fake.emitError({
        kind: "connection_closed",
        chatId: "chat-uncertain",
        turnId: "turn-uncertain",
      });
    });

    expect(result.current.messages).toEqual([
      expect.objectContaining({
        id: "u-uncertain",
        deliveryStatus: "unknown",
        deliveryErrorKind: "connection_closed",
      }),
      partialMessages[1],
      partialMessages[2],
      partialMessages[3],
      partialMessages[4],
    ]);
    expect(result.current.streamError).toMatchObject({
      kind: "connection_closed",
      chatId: "chat-uncertain",
      turnId: "turn-uncertain",
    });
    expect(result.current.isStreaming).toBe(true);
  });

  it("repairs only unknown or legacy connection-closed rows from owner or live-turn proof", () => {
    const fake = fakeClient();
    const initial: UIMessage[] = [
      {
        id: "u-unknown",
        role: "user",
        content: "unknown send",
        createdAt: 1,
        turnId: "turn-unknown",
        deliveryStatus: "unknown",
        deliveryErrorKind: "connection_closed",
      },
      {
        id: "u-legacy-unknown",
        role: "user",
        content: "legacy unknown send",
        createdAt: 2,
        turnId: "turn-legacy-unknown",
        deliveryStatus: "failed",
        deliveryErrorKind: "connection_closed",
      },
      {
        id: "u-refused",
        role: "user",
        content: "refused send",
        createdAt: 3,
        turnId: "turn-refused",
        deliveryStatus: "failed",
        deliveryErrorKind: "turn_rejected",
      },
    ];
    const { result } = renderHook(
      () => useKohakuStream("chat-repair", initial),
      { wrapper: wrap(fake.client) },
    );

    act(() => {
      fake.emit("chat-repair", {
        event: "message_accepted",
        chat_id: "chat-repair",
        turn_id: "turn-unknown",
      });
      fake.emit("chat-repair", {
        event: "user_message",
        chat_id: "chat-repair",
        text: "unknown send",
        turn_id: "turn-unknown",
        starts_turn: true,
      });
    });
    expect(result.current.messages[0]).toMatchObject({
      deliveryStatus: "unknown",
      deliveryErrorKind: "connection_closed",
    });

    act(() => {
      fake.emit("chat-repair", {
        event: "message_admitted",
        chat_id: "chat-repair",
        turn_id: "turn-unknown",
      });
      fake.emit("chat-repair", {
        event: "goal_status",
        chat_id: "chat-repair",
        status: "running",
        turn_id: "turn-legacy-unknown",
        started_at: 5,
      });
      fake.emit("chat-repair", {
        event: "message_admitted",
        chat_id: "chat-repair",
        turn_id: "turn-refused",
      });
      fake.emitError({
        kind: "connection_closed",
        chatId: "chat-repair",
        turnId: "turn-unknown",
      });
      fake.emitError({
        kind: "connection_closed",
        chatId: "chat-repair",
        turnId: "turn-refused",
      });
    });

    expect(result.current.messages).toEqual([
      expect.objectContaining({
        id: "u-unknown",
        deliveryStatus: "accepted",
        deliveryErrorKind: undefined,
      }),
      expect.objectContaining({
        id: "u-legacy-unknown",
        deliveryStatus: "accepted",
        deliveryErrorKind: undefined,
      }),
      expect.objectContaining({
        id: "u-refused",
        deliveryStatus: "failed",
        deliveryErrorKind: "turn_rejected",
      }),
    ]);
  });

  it("falls back to the previous running turn when the newer turn is rejected", () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-reject-new", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );
    let first: ReturnType<typeof result.current.send> = null;
    let second: ReturnType<typeof result.current.send> = null;
    act(() => {
      first = result.current.send("first");
      fake.emit("chat-reject-new", {
        event: "goal_status",
        chat_id: "chat-reject-new",
        status: "running",
        started_at: 1234,
        turn_id: first!.turnId,
      });
      second = result.current.send("second");
    });

    act(() => {
      fake.emitError({
        kind: "turn_rejected",
        detail: "attachment_rejected",
        chatId: "chat-reject-new",
        turnId: second!.turnId,
      });
    });

    expect(result.current.messages).toEqual([
      expect.objectContaining({
        id: first!.userMessageId,
        turnId: first!.turnId,
        deliveryStatus: "accepted",
      }),
      expect.objectContaining({
        id: second!.userMessageId,
        turnId: second!.turnId,
        deliveryStatus: "failed",
      }),
    ]);
    expect(result.current.runStartedAt).toBe(1234);
    expect(result.current.isStreaming).toBe(true);
  });

  it("ends the spinner and drops pending stream work when the only turn is rejected", async () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-reject-only", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );
    let submitted: ReturnType<typeof result.current.send> = null;
    act(() => {
      submitted = result.current.send("only");
      fake.emit("chat-reject-only", {
        event: "delta",
        chat_id: "chat-reject-only",
        turn_id: submitted!.turnId,
        text: "must not survive",
      });
    });

    act(() => {
      fake.emitError({
        kind: "turn_rejected",
        detail: "access_denied",
        chatId: "chat-reject-only",
        turnId: submitted!.turnId,
      });
    });
    await flushStreamFrame();

    expect(result.current.messages).toEqual([
      expect.objectContaining({
        id: submitted!.userMessageId,
        deliveryStatus: "failed",
        deliveryErrorKind: "turn_rejected",
      }),
    ]);
    expect(result.current.runStartedAt).toBeNull();
    expect(result.current.isStreaming).toBe(false);
  });

  it("applies a correlated rejection replayed through the chat event queue", () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-replayed-reject", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );
    let submitted: ReturnType<typeof result.current.send> = null;
    act(() => {
      submitted = result.current.send("queued optimistic row");
    });

    act(() => {
      fake.emit("chat-replayed-reject", {
        event: "error",
        detail: "message_rejected",
        reason: "policy",
        chat_id: "chat-replayed-reject",
        turn_id: submitted!.turnId,
      });
    });

    expect(result.current.messages).toEqual([
      expect.objectContaining({
        id: submitted!.userMessageId,
        deliveryStatus: "failed",
      }),
    ]);
    expect(result.current.streamError).toMatchObject({
      kind: "turn_rejected",
      chatId: "chat-replayed-reject",
      turnId: submitted!.turnId,
    });
  });

  it("does not show or apply an error correlated to another chat", () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-visible", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );
    let submitted: ReturnType<typeof result.current.send> = null;
    act(() => {
      submitted = result.current.send("stay");
    });

    act(() => {
      fake.emitError({
        kind: "turn_rejected",
        detail: "message_rejected",
        chatId: "chat-background",
        turnId: submitted!.turnId,
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].content).toBe("stay");
    expect(result.current.streamError).toBeNull();
  });

  it("shows an uncorrelated 1009 fault without rolling back the current turn", () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-generic-1009", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );
    act(() => {
      result.current.send("stay visible");
      fake.emitError({ kind: "message_too_big" });
    });

    expect(result.current.messages).toEqual([
      expect.objectContaining({ role: "user", content: "stay visible" }),
    ]);
    expect(result.current.streamError).toEqual({ kind: "message_too_big" });
  });

  it("marks rejected side-channel guidance failed without stopping the main run", () => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream("chat-side-reject", EMPTY_MESSAGES),
      { wrapper: wrap(fake.client) },
    );
    let main: ReturnType<typeof result.current.send> = null;
    let side: ReturnType<typeof result.current.send> = null;
    act(() => {
      main = result.current.send("main");
      fake.emit("chat-side-reject", {
        event: "goal_status",
        chat_id: "chat-side-reject",
        status: "running",
        started_at: 9876,
        turn_id: main!.turnId,
      });
      side = result.current.send("guidance", undefined, { sideChannel: true });
    });

    act(() => {
      fake.emitError({
        kind: "turn_rejected",
        detail: "message_rejected",
        chatId: "chat-side-reject",
        turnId: side!.turnId,
      });
    });

    expect(result.current.messages).toEqual([
      expect.objectContaining({
        id: main!.userMessageId,
        turnId: main!.turnId,
        deliveryStatus: "accepted",
      }),
      expect.objectContaining({
        id: side!.userMessageId,
        turnId: side!.turnId,
        deliveryStatus: "failed",
      }),
    ]);
    expect(result.current.runStartedAt).toBe(9876);
    expect(result.current.isStreaming).toBe(true);
  });

  it("adds optimistic user file attachments as media", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-file-send", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });
    const attachment = {
      media: {
        data_url: "data:application/pdf;base64,JVBERi0xLjQ=",
        name: "report.pdf",
      },
      preview: {
        kind: "file" as const,
        url: "data:application/pdf;base64,JVBERi0xLjQ=",
        name: "report.pdf",
      },
    };

    act(() => {
      result.current.send("summarize", [attachment]);
    });

    expect(result.current.messages[0].media).toEqual([attachment.preview]);
    expect(result.current.messages[0].images).toBeUndefined();
    expect(fake.client.sendMessage).toHaveBeenCalledWith(
      "chat-file-send",
      "summarize",
      [attachment.media],
      expect.objectContaining({ turnId: expect.any(String) }),
    );
  });

  it("inlines quoted context into the optimistic and outbound user message", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-quote", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      result.current.send("What about this?", undefined, {
        quotedContext: "selected assistant excerpt",
      });
    });

    const expectedContent = "> [!QUOTE]\n> selected assistant excerpt\n\nWhat about this?";
    expect(result.current.messages[0].content).toBe(expectedContent);
    const outbound = fake.client.sendMessage.mock.calls.at(-1)!;
    expect(outbound[1]).toBe(expectedContent);
    expect(outbound[3]).not.toHaveProperty("quotedContext");
  });

  it("attaches assistant media_urls to complete messages", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-m", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-m", {
        event: "message",
        chat_id: "chat-m",
        text: "video ready",
        media_urls: [{ url: "/api/media/sig/payload", name: "demo.mp4" }],
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].media).toEqual([
      { kind: "video", url: "/api/media/sig/payload", name: "demo.mp4" },
    ]);
  });

  it("keeps assistant html media as a file attachment", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-html-media", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-html-media", {
        event: "message",
        chat_id: "chat-html-media",
        text: "file ready",
        media_urls: [{ url: "/api/media/sig/html", name: "index.html" }],
      });
    });

    expect(result.current.messages[0].media).toEqual([
      { kind: "file", url: "/api/media/sig/html", name: "index.html" },
    ]);
  });

  it("infers assistant svg media as an image attachment", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-svg-media", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-svg-media", {
        event: "message",
        chat_id: "chat-svg-media",
        text: "chart ready",
        media_urls: [{ url: "/api/media/sig/svg", name: "growth.svg" }],
      });
    });

    expect(result.current.messages[0].media).toEqual([
      { kind: "image", url: "/api/media/sig/svg", name: "growth.svg" },
    ]);
  });

  it("corrects explicit image media when the name is a non-image file", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-mislabelled-html", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-mislabelled-html", {
        event: "message",
        chat_id: "chat-mislabelled-html",
        text: "file ready",
        media_urls: [{ kind: "image", url: "/api/media/sig/html", name: "index.html" }],
      });
    });

    expect(result.current.messages[0].media).toEqual([
      { kind: "file", url: "/api/media/sig/html", name: "index.html" },
    ]);
  });

  it("deduplicates repeated caption after assistant media while keeping post-media activity visible", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-img-result", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-img-result", {
        event: "message",
        chat_id: "chat-img-result",
        text: "image ready",
        media_urls: [{ url: "/api/media/sig/image", name: "generated.png" }],
      });
      fake.emit("chat-img-result", {
        event: "delta",
        chat_id: "chat-img-result",
        text: "image ready",
      });
      fake.emit("chat-img-result", {
        event: "stream_end",
        chat_id: "chat-img-result",
      });
      fake.emit("chat-img-result", {
        event: "reasoning_delta",
        chat_id: "chat-img-result",
        text: "Inspecting the output next.",
      });
      fake.emit("chat-img-result", {
        event: "reasoning_end",
        chat_id: "chat-img-result",
      });
      fake.emit("chat-img-result", {
        event: "message",
        chat_id: "chat-img-result",
        text: 'read_file({"path":"generated.png"})',
        kind: "tool_hint",
      });
      fake.emit("chat-img-result", {
        event: "turn_end",
        chat_id: "chat-img-result",
      });
    });

    expect(result.current.messages).toHaveLength(3);
    expect(result.current.messages[0].content).toBe("image ready");
    expect(result.current.messages[0].media).toHaveLength(1);
    expect(result.current.messages[1].reasoning).toBe("Inspecting the output next.");
    expect(result.current.messages[2].kind).toBe("trace");
    expect(result.current.messages[2].content).toBe('read_file({"path":"generated.png"})');
  });

  it("keeps legacy Stop pending until cancellation without adding a slash command bubble", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-stop", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      result.current.send("long task");
    });
    const activeTurnId = fake.client.sendMessage.mock.calls.at(-1)![3]?.turnId;
    expect(activeTurnId).toBeTruthy();
    expect(result.current.messages).toHaveLength(1);
    expect(result.current.isStreaming).toBe(true);
    expect(result.current.stopCanBeSent).toBe(true);

    act(() => {
      result.current.stop();
    });

    expect(fake.client.sendMessage).toHaveBeenLastCalledWith(
      "chat-stop",
      "/stop",
      undefined,
      { targetTurnId: activeTurnId },
    );
    expect(fake.client.finishRunLocally).not.toHaveBeenCalled();
    expect(result.current.isStreaming).toBe(true);
    expect(result.current.stopPending).toBe(true);
    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].content).toBe("long task");

    act(() => fake.emit("chat-stop", {
      event: "turn_end",
      chat_id: "chat-stop",
      turn_id: activeTurnId,
      outcome: "cancelled",
    }));

    expect(result.current.isStreaming).toBe(false);
    expect(result.current.stopPending).toBe(false);
    expect(result.current.messages[0].content).toBe("long task");
    expect(result.current.messages.some((message) => message.kind === "run_stopped")).toBe(true);
  });

  it("C6 restores attached run identity after reconnect and targets Stop to that run", () => {
    const fake = fakeClient();
    const chatId = "chat-attached-run-state";
    const activeRun: RunState = {
      state: "running",
      turn_id: "attached-turn",
      run_id: "attached-run",
      source_incarnation: "attached-incarnation",
      started_at: 1_700_000_000,
      can_stop: true,
      can_steer: true,
    };
    const { result } = renderHook(
      () => useKohakuStream(
        chatId,
        EMPTY_MESSAGES,
        false,
        undefined,
        chatId,
        null,
        undefined,
        true,
        false,
        activeRun,
      ),
      { wrapper: wrap(fake.client) },
    );

    expect(result.current.runState).toEqual(activeRun);
    act(() => fake.emitStatus("reconnecting"));
    act(() => fake.emitStatus("open"));
    act(() => fake.emit(chatId, {
      event: "attached",
      chat_id: chatId,
      run_state: activeRun,
      stop_target: null,
    }));

    expect(result.current.runState).toEqual(activeRun);
    expect(result.current.isStreaming).toBe(true);
    expect(result.current.stopCanBeSent).toBe(true);

    act(() => result.current.stop());

    expect(fake.requestMutation).toHaveBeenCalledWith("run.stop", {
      chat_id: chatId,
      source_incarnation: "attached-incarnation",
      turn_id: "attached-turn",
      run_id: "attached-run",
    });
    expect(result.current.runState?.state).toBe("stopping");
    expect(result.current.stopPending).toBe(true);

    act(() => fake.emit(chatId, {
      event: "turn_end",
      chat_id: chatId,
      turn_id: "attached-turn",
      outcome: "cancelled",
    }));
    expect(result.current.messages.filter((message) => message.kind === "run_stopped")).toHaveLength(1);
  });

  it("C2 keeps a delayed R1 Stop bound to R1 after R2 becomes active", async () => {
    const fake = fakeClient();
    const chatId = "chat-replaced-run";
    const r1: RunState = {
      state: "running",
      turn_id: "turn-r1",
      run_id: "run-r1",
      source_incarnation: "same-incarnation",
      started_at: 1_700_000_000,
      can_stop: true,
      can_steer: true,
    };
    const r2: RunState = {
      ...r1,
      turn_id: "turn-r2",
      run_id: "run-r2",
      started_at: 1_700_000_001,
    };
    let rejectR1Stop: ((error: unknown) => void) | undefined;
    fake.requestMutation.mockImplementationOnce(() => new Promise((_resolve, reject) => {
      rejectR1Stop = reject;
    }));
    const { result } = renderHook(
      () => useKohakuStream(chatId, EMPTY_MESSAGES, false, undefined, chatId),
      { wrapper: wrap(fake.client) },
    );

    act(() => fake.emit(chatId, {
      event: "attached",
      chat_id: chatId,
      run_state: r1,
      stop_target: null,
    }));
    act(() => result.current.stop());
    expect(fake.requestMutation).toHaveBeenCalledWith("run.stop", {
      chat_id: chatId,
      source_incarnation: "same-incarnation",
      turn_id: "turn-r1",
      run_id: "run-r1",
    });

    act(() => fake.emit(chatId, {
      event: "run_state",
      chat_id: chatId,
      run_state: r2,
    }));
    await act(async () => {
      rejectR1Stop?.({ status: 409, message: "stale_stop_target" });
    });

    expect(result.current.runState).toEqual(r2);
    expect(result.current.stopCanBeSent).toBe(true);
    expect(result.current.stopPending).toBe(false);
    expect(fake.requestMutation).toHaveBeenCalledTimes(1);
    expect(fake.client.sendMessage).not.toHaveBeenCalled();
    expect(result.current.messages.some((message) => message.kind === "run_stopped")).toBe(false);
  });

  it("C3 keeps streamed partial output after the current run is cancelled", () => {
    const fake = fakeClient();
    const chatId = "chat-cancelled-partial-output";
    const activeRun: RunState = {
      state: "running",
      turn_id: "partial-turn",
      run_id: "partial-run",
      source_incarnation: "partial-incarnation",
      started_at: 1_700_000_000,
      can_stop: true,
      can_steer: true,
    };
    const { result } = renderHook(
      () => useKohakuStream(chatId, EMPTY_MESSAGES, false, undefined, chatId),
      { wrapper: wrap(fake.client) },
    );

    act(() => fake.emit(chatId, {
      event: "attached",
      chat_id: chatId,
      run_state: activeRun,
      stop_target: null,
    }));
    act(() => fake.emit(chatId, {
      event: "delta",
      chat_id: chatId,
      text: "partial model output",
      turn_id: "partial-turn",
    }));
    act(() => result.current.stop());

    expect(fake.requestMutation).toHaveBeenCalledWith("run.stop", {
      chat_id: chatId,
      source_incarnation: "partial-incarnation",
      turn_id: "partial-turn",
      run_id: "partial-run",
    });
    expect(result.current.stopPending).toBe(true);

    act(() => fake.emit(chatId, {
      event: "turn_end",
      chat_id: chatId,
      turn_id: "partial-turn",
      outcome: "cancelled",
    }));

    expect(result.current.isStreaming).toBe(false);
    expect(result.current.messages.some((message) => (
      message.role === "assistant" && message.content === "partial model output"
    ))).toBe(true);
    expect(result.current.messages.filter((message) => message.kind === "run_stopped")).toHaveLength(1);

    let followUp: ReturnType<typeof result.current.send> | null = null;
    act(() => {
      followUp = result.current.send("follow-up");
    });
    expect(followUp).not.toBeNull();
    act(() => fake.emit(chatId, {
      event: "message_admitted",
      chat_id: chatId,
      turn_id: followUp!.turnId,
      starts_turn: true,
      active_turn_id: followUp!.turnId,
      started_at: 1_700_000_001,
    }));
    expect(result.current.messages.some((message) => (
      message.role === "user"
      && message.turnId === followUp!.turnId
      && message.deliveryStatus === "accepted"
    ))).toBe(true);
  });

  it.each(["attached", "stop_target"] as const)(
    "does not downgrade explicit modern %s null to legacy Stop",
    (eventName) => {
      const fake = fakeClient();
      const chatId = `chat-modern-null-${eventName}`;
      const { result } = renderHook(
        () => useKohakuStream(chatId, EMPTY_MESSAGES, false, undefined, chatId),
        { wrapper: wrap(fake.client) },
      );

      act(() => result.current.send("long task"));
      expect(result.current.isStreaming).toBe(true);
      expect(result.current.stopCanBeSent).toBe(true);
      const liveTurnId = fake.client.sendMessage.mock.calls.at(-1)?.[3]?.turnId;
      expect(liveTurnId).toBeTruthy();

      const event: InboundEvent = eventName === "attached"
        ? { event: "attached", chat_id: chatId, stop_target: null }
        : { event: "stop_target", chat_id: chatId, stop_target: null };
      act(() => fake.emit(chatId, event));

      expect(result.current.stopCanBeSent).toBe(false);
      expect(result.current.stopNotice).toBeNull();
      act(() => result.current.stop());
      expect(fake.client.sendMessage).toHaveBeenCalledTimes(1);
      expect(fake.client.finishRunLocally).not.toHaveBeenCalled();
      expect(result.current.stopPending).toBe(false);
      expect(result.current.stopNotice).toBe("unavailable");
    },
  );

  it("does not downgrade an explicit modern null from authenticated history", () => {
    const fake = fakeClient();
    const chatId = "chat-history-modern-null";
    const { result } = renderHook(
      () => useKohakuStream(
        chatId,
        EMPTY_MESSAGES,
        false,
        undefined,
        chatId,
        null,
        undefined,
        true,
      ),
      { wrapper: wrap(fake.client) },
    );

    act(() => result.current.send("long task"));
    expect(result.current.isStreaming).toBe(true);
    expect(result.current.stopCanBeSent).toBe(false);

    act(() => result.current.stop());

    expect(fake.client.sendMessage).toHaveBeenCalledTimes(1);
    expect(fake.client.finishRunLocally).not.toHaveBeenCalled();
    expect(result.current.stopNotice).toBe("unavailable");
  });

  it("does not show an unavailable notice for an idle attach or normal null settlement", () => {
    const fake = fakeClient();
    const chatId = "chat-idle-null-target";
    const { result } = renderHook(
      () => useKohakuStream(chatId, EMPTY_MESSAGES, false, undefined, chatId),
      { wrapper: wrap(fake.client) },
    );

    act(() => fake.emit(chatId, {
      event: "attached",
      chat_id: chatId,
      stop_target: null,
    }));
    expect(result.current.stopNotice).toBeNull();

    act(() => fake.emit(chatId, {
      event: "turn_end",
      chat_id: chatId,
      turn_id: "finished-turn",
    }));
    act(() => fake.emit(chatId, {
      event: "stop_target",
      chat_id: chatId,
      stop_target: null,
    }));
    expect(result.current.stopNotice).toBeNull();
  });

  it.each([
    { name: "null before terminal events in separate batches", batching: "separate" as const, nullFirst: true },
    { name: "terminal events before null in one batch", batching: "together" as const, nullFirst: false },
    { name: "null before terminal events in one batch", batching: "together" as const, nullFirst: true },
  ])("passively settles an accepted null after $name", ({ batching, nullFirst }) => {
    const fake = fakeClient();
    const chatId = `chat-passive-null-${batching}-${nullFirst}`;
    const fixture = ownedStopFixture(chatId);
    const refresh = vi.fn();
    const { result } = renderHook(() => useKohakuStream(
      chatId,
      fixture.messages,
      false,
      undefined,
      chatId,
      fixture.stopTarget,
      refresh,
    ), {
      wrapper: wrap(fake.client),
    });
    const terminalEvents = fixture.events.map((event) => ({
      ...event,
      state: "stopped",
      outcome: "stopped",
      state_sequence: 2,
      holds_capacity: false,
      can_stop: false,
      owned_work: false,
      result_disposition: "cancelled",
    }));
    const emitNull = () => fake.emit(chatId, {
      event: "stop_target",
      chat_id: chatId,
      stop_target: null,
    });
    const emitTerminalEvents = () => terminalEvents.forEach((event) => (
      fake.emit(chatId, event)
    ));

    expect(result.current.messages).toHaveLength(3);
    expect(result.current.hasOwnedWork).toBe(true);
    expect(result.current.stopCanBeSent).toBe(true);
    act(() => result.current.stop());
    expect(fake.client.sendMessage).toHaveBeenCalledTimes(1);
    expect(fake.client.sendMessage).toHaveBeenCalledWith(
      chatId,
      "/stop",
      undefined,
      { stopExpectation: fixture.stopTarget },
    );

    if (batching === "separate") {
      act(emitNull);
      for (const event of terminalEvents) {
        act(() => fake.emit(chatId, event));
      }
    } else {
      act(() => {
        if (nullFirst) emitNull();
        emitTerminalEvents();
        if (!nullFirst) emitNull();
      });
    }

    expect(result.current.messages).toHaveLength(3);
    expect(result.current.messages.map((message) => message.delegatedChild?.state)).toEqual([
      "stopped",
      "stopped",
      "stopped",
    ]);
    expect(result.current.hasOwnedWork).toBe(false);
    expect(result.current.stopPending).toBe(false);
    expect(result.current.stopCanBeSent).toBe(false);
    expect(result.current.stopNotice).toBeNull();
    expect(refresh).toHaveBeenCalledTimes(1);
    expect(fake.client.sendMessage).toHaveBeenCalledTimes(1);
  });

  it("keeps stale Stop refusal through late settlement and recovers from a fresh history target", () => {
    const fake = fakeClient();
    const chatId = "chat-stale-null-recovery";
    const fixture = ownedStopFixture(chatId);
    const refresh = vi.fn();
    const { result, rerender } = renderHook(
      ({ target }: { target: StopExpectation | null }) => useKohakuStream(
        chatId,
        fixture.messages,
        false,
        undefined,
        chatId,
        target,
        refresh,
      ),
      {
        initialProps: { target: fixture.stopTarget },
        wrapper: wrap(fake.client),
      },
    );
    const terminalEvents = fixture.events.map((event) => ({
      ...event,
      state: "stopped",
      outcome: "stopped",
      state_sequence: 2,
      holds_capacity: false,
      can_stop: false,
      owned_work: false,
      result_disposition: "cancelled",
    }));

    act(() => result.current.stop());
    expect(fake.client.sendMessage).toHaveBeenCalledTimes(1);
    act(() => fake.emit(chatId, {
      event: "error",
      chat_id: chatId,
      detail: "not_admitted",
      reason: "stale_stop_target",
    }));
    expect(result.current.stopNotice).toBe("stale_target");
    expect(result.current.stopTarget).toBeNull();
    expect(result.current.stopCanBeSent).toBe(false);

    act(() => {
      fake.emit(chatId, {
        event: "stop_target",
        chat_id: chatId,
        stop_target: null,
      });
      terminalEvents.forEach((event) => fake.emit(chatId, event));
    });
    expect(result.current.messages.map((message) => message.delegatedChild?.state)).toEqual([
      "stopped",
      "stopped",
      "stopped",
    ]);
    expect(result.current.hasOwnedWork).toBe(false);
    expect(result.current.stopPending).toBe(false);
    expect(result.current.stopCanBeSent).toBe(false);
    expect(result.current.stopNotice).toBe("stale_target");
    expect(fake.client.sendMessage).toHaveBeenCalledTimes(1);

    act(() => result.current.dismissStopNotice());
    expect(result.current.stopNotice).toBeNull();
    expect(result.current.stopCanBeSent).toBe(false);

    rerender({ target: fixture.stopTarget });
    expect(result.current.stopTarget).toBeNull();
    expect(result.current.stopCanBeSent).toBe(false);
    act(() => result.current.stop());
    expect(fake.client.sendMessage).toHaveBeenCalledTimes(1);
    expect(result.current.stopNotice).toBe("unavailable");

    const refreshedTarget = { ...fixture.stopTarget };
    rerender({ target: refreshedTarget });
    expect(result.current.stopTarget).toBe(refreshedTarget);
    expect(result.current.stopNotice).toBeNull();
    expect(result.current.stopCanBeSent).toBe(true);
    expect(fake.client.sendMessage).toHaveBeenCalledTimes(1);

    act(() => result.current.stop());
    expect(fake.client.sendMessage).toHaveBeenCalledTimes(2);
    expect(fake.client.sendMessage).toHaveBeenLastCalledWith(
      chatId,
      "/stop",
      undefined,
      { stopExpectation: refreshedTarget },
    );
  });

  it("keeps an explicit unavailable Stop attempt visible through passive null and settlement", () => {
    const fake = fakeClient();
    const chatId = "chat-explicit-unavailable-null";
    const fixture = ownedStopFixture(chatId);
    const { result } = renderHook(
      () => useKohakuStream(
        chatId,
        fixture.messages,
        false,
        undefined,
        chatId,
        null,
        undefined,
        true,
      ),
      { wrapper: wrap(fake.client) },
    );
    const terminalEvents = fixture.events.map((event) => ({
      ...event,
      state: "stopped",
      outcome: "stopped",
      state_sequence: 2,
      holds_capacity: false,
      can_stop: false,
      owned_work: false,
      result_disposition: "cancelled",
    }));

    expect(result.current.hasOwnedWork).toBe(true);
    expect(result.current.stopCanBeSent).toBe(false);
    act(() => result.current.stop());
    expect(result.current.stopNotice).toBe("unavailable");
    expect(fake.client.sendMessage).not.toHaveBeenCalled();

    act(() => {
      fake.emit(chatId, {
        event: "stop_target",
        chat_id: chatId,
        stop_target: null,
      });
      terminalEvents.forEach((event) => fake.emit(chatId, event));
    });

    expect(result.current.messages.map((message) => message.delegatedChild?.state)).toEqual([
      "stopped",
      "stopped",
      "stopped",
    ]);
    expect(result.current.hasOwnedWork).toBe(false);
    expect(result.current.stopCanBeSent).toBe(false);
    expect(result.current.stopNotice).toBe("unavailable");
    expect(fake.client.sendMessage).not.toHaveBeenCalled();
  });

  it("keeps a dismissed Stop notice hidden while passive null leaves the target fenced", () => {
    const fake = fakeClient();
    const chatId = "chat-dismissed-null-stop";
    const fixture = ownedStopFixture(chatId);
    const { result } = renderHook(
      () => useKohakuStream(
        chatId,
        fixture.messages,
        false,
        undefined,
        chatId,
        null,
        undefined,
        true,
      ),
      { wrapper: wrap(fake.client) },
    );

    act(() => result.current.stop());
    expect(result.current.stopNotice).toBe("unavailable");
    act(() => result.current.dismissStopNotice());
    expect(result.current.stopNotice).toBeNull();

    act(() => fake.emit(chatId, {
      event: "stop_target",
      chat_id: chatId,
      stop_target: null,
    }));

    expect(result.current.stopNotice).toBeNull();
    expect(result.current.stopCanBeSent).toBe(false);
    expect(result.current.stopTarget).toBeNull();
    expect(fake.client.sendMessage).not.toHaveBeenCalled();
  });

  it("refuses legacy Stop without a live turn ID and does not finish locally", () => {
    const fake = fakeClient();
    const chatId = "chat-no-live-turn-id";
    const { result } = renderHook(() => useKohakuStream(chatId, EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => fake.emit(chatId, {
      event: "goal_status",
      chat_id: chatId,
      status: "running",
      started_at: 1_700_000_000,
    }));

    expect(result.current.isStreaming).toBe(true);
    expect(result.current.stopCanBeSent).toBe(false);
    act(() => result.current.stop());

    expect(fake.client.sendMessage).not.toHaveBeenCalled();
    expect(fake.client.finishRunLocally).not.toHaveBeenCalled();
    expect(result.current.stopNotice).toBe("unavailable");
  });

  it("requires refreshed Stop identity after a source change or stale refusal", () => {
    const fake = fakeClient();
    const refresh = vi.fn();
    const makeTarget = (incarnation: string): StopExpectation => ({
      version: 1,
      source: {
        store_identity: "root-store",
        session_key: "root-chat",
        incarnation,
        generation: 0,
      },
      control_epoch: 1,
      active_root_present: false,
      active_turn_id: null,
      active_root_run_ids: [],
      children: [],
      pending_work_digest: "a".repeat(64),
    });
    const { result, rerender } = renderHook(({ target }) => useKohakuStream(
      "root-chat",
      EMPTY_MESSAGES,
      false,
      undefined,
      "root-chat",
      target,
      refresh,
    ), {
      initialProps: { target: makeTarget("incarnation-a") },
      wrapper: wrap(fake.client),
    });
    act(() => fake.emit("root-chat", {
      event: "goal_status",
      chat_id: "root-chat",
      status: "running",
      started_at: 1_700_000_000,
    }));

    act(() => fake.emit("root-chat", {
      event: "stop_target",
      chat_id: "root-chat",
      stop_target: makeTarget("incarnation-b"),
    }));
    expect(result.current.stopTarget).toBeNull();
    expect(result.current.stopCanBeSent).toBe(false);
    expect(refresh).toHaveBeenCalled();
    act(() => result.current.stop());
    expect(fake.client.sendMessage).not.toHaveBeenCalled();

    rerender({ target: makeTarget("incarnation-b") });
    expect(result.current.stopTarget?.source.incarnation).toBe("incarnation-b");
    expect(result.current.stopNotice).toBeNull();
    act(() => result.current.stop());
    expect(fake.client.sendMessage).toHaveBeenCalledTimes(1);
    expect(fake.client.sendMessage.mock.calls[0]?.[3]).toEqual({
      stopExpectation: makeTarget("incarnation-b"),
    });

    act(() => fake.emit("root-chat", {
      event: "error",
      chat_id: "root-chat",
      detail: "not_admitted",
      reason: "stale_stop_target",
    }));
    expect(result.current.stopTarget).toBeNull();
    expect(result.current.stopCanBeSent).toBe(false);
    act(() => result.current.stop());
    expect(fake.client.sendMessage).toHaveBeenCalledTimes(1);

    rerender({ target: makeTarget("incarnation-c") });
    expect(result.current.stopTarget?.source.incarnation).toBe("incarnation-c");
    expect(result.current.stopNotice).toBeNull();
    expect(fake.client.sendMessage).toHaveBeenCalledTimes(1);
  });

  it("refuses an unaddressed stop command when no owned work is present", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-stop", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      result.current.stop();
    });

    expect(fake.client.sendMessage).not.toHaveBeenCalled();
    expect(result.current.stopNotice).toBe("unavailable");
  });

  it("keeps streaming while a stop is in progress", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-stopping", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      result.current.send("long task");
    });
    expect(result.current.isStreaming).toBe(true);

    act(() => {
      fake.emit("chat-stopping", {
        event: "goal_status",
        chat_id: "chat-stopping",
        status: "stopping",
        started_at: 1_700,
      });
    });
    expect(result.current.isStreaming).toBe(true);

    act(() => {
      fake.emit("chat-stopping", {
        event: "goal_status",
        chat_id: "chat-stopping",
        status: "interrupted",
      });
    });
    expect(result.current.isStreaming).toBe(false);
  });

  it("does not mark side-channel slash commands as streaming", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-status", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      result.current.send("/status", undefined, { sideChannel: true });
    });

    const call = fake.client.sendMessage.mock.calls.at(-1)!;
    const turnId = call[3]?.turnId;
    expect(call[3]).toMatchObject({ sideChannel: true, startsNewRun: false });
    expect(result.current.isStreaming).toBe(false);

    act(() => {
      fake.emit("chat-status", {
        event: "message",
        chat_id: "chat-status",
        text: "status reply",
        turn_id: turnId,
      });
    });

    expect(result.current.isStreaming).toBe(false);
    expect(result.current.messages.map((message) => message.content)).toEqual([
      "/status",
      "status reply",
    ]);
  });

  it("finalizes active streaming before turn-ending side-channel commands", async () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-new", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      result.current.send("long task");
    });
    const activeTurnId = fake.client.sendMessage.mock.calls.at(-1)![3]?.turnId;

    act(() => {
      fake.emit("chat-new", {
        event: "delta",
        chat_id: "chat-new",
        text: "partial answer",
        turn_id: activeTurnId,
      });
    });
    await flushStreamFrame();

    expect(result.current.isStreaming).toBe(true);
    expect(result.current.messages.find((message) => message.content === "partial answer"))
      .toMatchObject({ isStreaming: true });

    act(() => {
      result.current.send("/new", undefined, {
        sideChannel: true,
        finalizeActiveTurn: true,
      });
    });

    const newCall = fake.client.sendMessage.mock.calls.at(-1)!;
    expect(newCall[3]).toMatchObject({ sideChannel: true });
    expect(newCall[3]).not.toHaveProperty("finalizeActiveTurn");
    expect(result.current.isStreaming).toBe(false);
    expect(result.current.messages.find((message) => message.content === "partial answer"))
      .toMatchObject({ isStreaming: false });

    act(() => {
      fake.emit("chat-new", {
        event: "message",
        chat_id: "chat-new",
        text: "New session started.",
        turn_id: newCall[3]?.turnId,
      });
    });

    expect(result.current.isStreaming).toBe(false);
    expect(result.current.messages.map((message) => message.content)).toEqual([
      "long task",
      "partial answer",
      "/new",
      "New session started.",
    ]);
  });

  it("keeps the turn active after stream_end while side-channel replies arrive", () => {
    vi.useFakeTimers();
    try {
      const fake = fakeClient();
      const { result } = renderHook(() => useKohakuStream("chat-status-loop", EMPTY_MESSAGES), {
        wrapper: wrap(fake.client),
      });

      act(() => {
        result.current.send("write normally");
      });
      const promptTurnId = fake.client.sendMessage.mock.calls.at(-1)![3]?.turnId;

      act(() => {
        fake.emit("chat-status-loop", {
          event: "stream_end",
          chat_id: "chat-status-loop",
          text: "done",
          turn_id: promptTurnId,
        });
      });

      act(() => {
        result.current.send("/status", undefined, { sideChannel: true });
      });
      const statusTurnId = fake.client.sendMessage.mock.calls.at(-1)![3]?.turnId;

      act(() => {
        fake.emit("chat-status-loop", {
          event: "message",
          chat_id: "chat-status-loop",
          text: "status reply",
          turn_id: statusTurnId,
        });
      });

      expect(result.current.isStreaming).toBe(true);

      act(() => {
        vi.advanceTimersByTime(1000);
      });

      expect(result.current.isStreaming).toBe(true);
      expect(result.current.messages.find((message) => message.content === "done")).toMatchObject({
        isStreaming: true,
      });

      act(() => {
        fake.emit("chat-status-loop", {
          event: "turn_end",
          chat_id: "chat-status-loop",
          turn_id: promptTurnId,
        });
      });

      expect(result.current.isStreaming).toBe(false);
      expect(result.current.messages.find((message) => message.content === "done")).toMatchObject({
        isStreaming: false,
      });
    } finally {
      vi.useRealTimers();
    }
  });

  it("keeps guided output in place while the active turn resumes", async () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-guide", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      result.current.send("research this");
    });
    const activeTurnId = fake.client.sendMessage.mock.calls.at(-1)![3]?.turnId;

    act(() => {
      fake.emit("chat-guide", {
        event: "delta",
        chat_id: "chat-guide",
        text: "Initial findings",
        turn_id: activeTurnId,
      });
    });
    await flushStreamFrame();

    act(() => {
      result.current.send("focus on primary sources", undefined, {
        continueActiveTurn: true,
      });
    });

    const guideCall = fake.client.sendMessage.mock.calls.at(-1)!;
    expect(guideCall[3]).not.toHaveProperty("continueActiveTurn");
    expect(guideCall[3]).toMatchObject({
      startsNewRun: false,
      requestIntent: "steer",
      targetTurnId: activeTurnId,
    });
    expect(result.current.messages.map((message) => message.content)).toEqual([
      "research this",
      "Initial findings",
      "focus on primary sources",
    ]);

    act(() => {
      fake.emit("chat-guide", {
        event: "stream_end",
        chat_id: "chat-guide",
        text: "Initial findings",
        resuming: true,
        turn_id: activeTurnId,
      });
    });

    expect(result.current.isStreaming).toBe(true);
    expect(result.current.messages).toHaveLength(3);
    expect(result.current.messages[1]).toMatchObject({
      content: "Initial findings",
      isStreaming: true,
    });

    act(() => {
      fake.emit("chat-guide", {
        event: "delta",
        chat_id: "chat-guide",
        text: "Updated with primary sources",
        turn_id: activeTurnId,
      });
    });
    await flushStreamFrame();

    expect(result.current.messages.map((message) => message.content)).toEqual([
      "research this",
      "Initial findings",
      "focus on primary sources",
      "Updated with primary sources",
    ]);
    expect(result.current.messages[3]).toMatchObject({ isStreaming: true });

    act(() => {
      fake.emit("chat-guide", {
        event: "turn_end",
        chat_id: "chat-guide",
        turn_id: activeTurnId,
      });
    });

    expect(result.current.isStreaming).toBe(false);
    expect(result.current.messages.every((message) => !message.isStreaming)).toBe(true);
  });

  it("keeps length-recovery segments in one assistant message", async () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-length", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      result.current.send("give a long answer");
    });
    const activeTurnId = fake.client.sendMessage.mock.calls.at(-1)![3]?.turnId;

    act(() => {
      fake.emit("chat-length", {
        event: "delta",
        chat_id: "chat-length",
        text: "first ",
        turn_id: activeTurnId,
      });
    });
    await flushStreamFrame();
    const assistantId = result.current.messages[1].id;

    act(() => {
      fake.emit("chat-length", {
        event: "stream_end",
        chat_id: "chat-length",
        text: "first ",
        resuming: true,
        merge_next: true,
        turn_id: activeTurnId,
      });
    });

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[1]).toMatchObject({
      id: assistantId,
      content: "first ",
      isStreaming: true,
    });

    act(() => {
      fake.emit("chat-length", {
        event: "delta",
        chat_id: "chat-length",
        text: "second",
        turn_id: activeTurnId,
      });
    });
    await flushStreamFrame();

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[1]).toMatchObject({
      id: assistantId,
      content: "first second",
      isStreaming: true,
    });

    act(() => {
      fake.emit("chat-length", {
        event: "turn_end",
        chat_id: "chat-length",
        turn_id: activeTurnId,
      });
    });

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[1]).toMatchObject({
      id: assistantId,
      content: "first second",
      isStreaming: false,
    });
  });

  it("keeps cumulative rewritten length-recovery text in one answer across compactions", () => {
    const fake = fakeClient();
    const chatId = "chat-length-rewritten-compaction";
    const { result } = renderHook(() => useKohakuStream(chatId, EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => { result.current.send("give a long illustrated answer"); });
    const turnId = fake.client.sendMessage.mock.calls.at(-1)![3]?.turnId;
    const chunks = ["# first_segment\n![Diagram](diagram.png)", "second_segment", "final_segment"];
    // Signing can change the earlier URL on every cumulative replacement. The
    // continuation contract, not a matching text prefix, identifies the answer.
    const replacements = [
      "# first_segment\n![Diagram](/api/media/signed-1?publication=one)",
      "# first_segment\n![Diagram](/api/media/signed-2?publication=two)second_segment",
      "# first_segment\n![Diagram](/api/media/signed-3?publication=three)second_segmentfinal_segment",
    ];
    let assistantId: string | undefined;
    for (let index = 0; index < chunks.length; index += 1) {
      act(() => {
        if (index > 0) {
          fake.emit(chatId, {
            event: "context_compaction", chat_id: chatId,
            compaction_id: `length-${index}`, phase: "started",
          });
          fake.emit(chatId, {
            event: "context_compaction", chat_id: chatId, turn_id: turnId,
            compaction_id: `length-${index}`, phase: "succeeded",
          });
        }
        fake.emit(chatId, {
          event: "delta", chat_id: chatId, turn_id: turnId,
          stream_id: "length-stream", text: chunks[index],
        });
        fake.emit(chatId, {
          event: "stream_end", chat_id: chatId, turn_id: turnId,
          stream_id: "length-stream", text: replacements[index],
          ...(index < chunks.length - 1 ? { resuming: true, merge_next: true } : {}),
        });
      });
      assistantId ??= result.current.messages.find((message) => message.role === "assistant")?.id;
    }
    act(() => { fake.emit(chatId, { event: "turn_end", chat_id: chatId, turn_id: turnId }); });

    const answers = result.current.messages.filter((message) => (
      message.role === "assistant" && !message.kind
    ));
    expect(answers).toHaveLength(1);
    expect(answers[0]).toMatchObject({
      id: assistantId, content: replacements[2], turnId, isStreaming: false,
    });
    expect(result.current.messages.filter((message) => message.kind === "compaction"))
      .toMatchObject([
        { compaction: { id: "length-1", phase: "succeeded" } },
        { compaction: { id: "length-2", phase: "succeeded" } },
      ]);
  });

  it("keeps a closed non-merged answer separate across a compaction notice", () => {
    const fake = fakeClient();
    const chatId = "chat-closed-stream-compaction";
    const { result } = renderHook(() => useKohakuStream(chatId, EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });
    act(() => {
      fake.emit(chatId, { event: "delta", chat_id: chatId, text: "Before compaction" });
      fake.emit(chatId, { event: "stream_end", chat_id: chatId });
    });
    const firstId = result.current.messages[0].id;
    act(() => {
      fake.emit(chatId, {
        event: "context_compaction", chat_id: chatId,
        compaction_id: "between-streams", phase: "started",
      });
      fake.emit(chatId, {
        event: "context_compaction", chat_id: chatId,
        compaction_id: "between-streams", phase: "succeeded",
      });
      fake.emit(chatId, { event: "delta", chat_id: chatId, text: "After compaction" });
      fake.emit(chatId, {
        event: "stream_end", chat_id: chatId, text: "After compaction: final text",
      });
      fake.emit(chatId, { event: "turn_end", chat_id: chatId });
    });

    const answers = result.current.messages.filter((message) => (
      message.role === "assistant" && !message.kind
    ));
    expect(answers).toHaveLength(2);
    expect(answers[0]).toMatchObject({ id: firstId, content: "Before compaction", isStreaming: false });
    expect(answers[1]).toMatchObject({ content: "After compaction: final text", isStreaming: false });
    expect(answers[1].id).not.toBe(firstId);
  });

  it("keeps streaming across tool activity and projects pre-tool text as a progress note", async () => {
    const fake = fakeClient();
    const chatId = "chat-s";
    const turn = { chat_id: chatId, turn_id: "active-turn" };
    const onTurnEnd = vi.fn();
    const { result } = renderHook(() => useKohakuStream(chatId, EMPTY_MESSAGES, false, onTurnEnd), {
      wrapper: wrap(fake.client),
    });

    act(() => fake.emit(chatId, { ...turn, event: "delta", text: "I'll read that", turn_seq: 1 }));
    await flushStreamFrame();
    expect(result.current.isStreaming).toBe(true);
    expect(normalizeActivityTimeline(result.current.messages)).toMatchObject([{
      type: "message", message: { content: "I'll read that", isStreaming: true },
    }]);

    act(() => fake.emit(chatId, { ...turn, event: "stream_end", turn_seq: 2 }));
    expect(result.current.isStreaming).toBe(true);
    expect(result.current.messages[0].isStreaming).toBe(true);

    const call = { call_id: "read-1", name: "read_file", arguments: { path: "README.md" } };
    act(() => fake.emit(chatId, {
      ...turn, event: "message", kind: "tool_hint", text: "", turn_seq: 3,
      tool_events: [{ ...call, phase: "start" }],
    }));
    const interimUnits = [
      {
        type: "message",
        message: { content: "I'll read that", isStreaming: false },
      },
      {
        type: "activity",
        messages: [{ role: "tool", kind: "trace" }],
      },
    ];
    expect(result.current.isStreaming).toBe(true);
    expect(normalizeActivityTimeline(result.current.messages)).toMatchObject(interimUnits);

    act(() => fake.emit(chatId, {
      ...turn, event: "message", kind: "progress", text: "", turn_seq: 4,
      tool_events: [{ ...call, phase: "progress", progress: 40, total: 100 }],
    }));
    expect(normalizeActivityTimeline(result.current.messages)).toMatchObject(interimUnits);

    act(() => {
      fake.emit(chatId, {
        ...turn, event: "message", kind: "tool_hint", text: "", turn_seq: 5,
        tool_events: [{ ...call, phase: "end" }],
      });
      fake.emit(chatId, { ...turn, event: "message", text: "The README describes the setup.", turn_seq: 6 });
      fake.emit(chatId, { ...turn, event: "turn_end", turn_seq: 7 });
    });

    expect(result.current.isStreaming).toBe(false);
    expect(result.current.messages.every((message) => !message.isStreaming)).toBe(true);
    expect(onTurnEnd).toHaveBeenCalledTimes(1);
    expect(normalizeActivityTimeline(result.current.messages)).toMatchObject([
      interimUnits[0],
      {
        type: "activity",
        messages: [
          { role: "tool", kind: "trace" },
          { role: "tool", kind: "trace", toolEvents: [{ call_id: "read-1", phase: "end" }] },
        ],
      },
      { type: "message", message: { content: "The README describes the setup.", isStreaming: false } },
    ]);
  });

  it("replaces streamed content with final stream_end text when provided", async () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-stream-final", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-stream-final", {
        event: "delta",
        chat_id: "chat-stream-final",
        text: "![Diagram](diagram.png)",
      });
    });

    await flushStreamFrame();

    act(() => {
      fake.emit("chat-stream-final", {
        event: "stream_end",
        chat_id: "chat-stream-final",
        text: "![Diagram](/api/media/sig/payload)",
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "![Diagram](/api/media/sig/payload)",
      isStreaming: true,
    });
  });

  it("creates an assistant bubble from final stream_end text without prior delta", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-stream-end-only", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-stream-end-only", {
        event: "stream_end",
        chat_id: "chat-stream-end-only",
        text: "![Diagram](/api/media/sig/payload)",
      });
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0]).toMatchObject({
      role: "assistant",
      content: "![Diagram](/api/media/sig/payload)",
      isStreaming: true,
    });
  });

  it("stamps completion time and latency on the last assistant bubble from turn_end", () => {
    const completedAt = Date.UTC(2026, 6, 25, 12, 34, 56);
    const dateNow = vi.spyOn(Date, "now").mockReturnValue(completedAt);
    try {
      const fake = fakeClient();
      const { result } = renderHook(() => useKohakuStream("chat-lat", EMPTY_MESSAGES), {
        wrapper: wrap(fake.client),
      });

      act(() => {
        fake.emit("chat-lat", {
          event: "delta",
          chat_id: "chat-lat",
          text: "Hi",
        });
      });

      act(() => {
        fake.emit("chat-lat", {
          event: "turn_end",
          chat_id: "chat-lat",
          latency_ms: 2400,
        });
      });

      const lastAssistant = [...result.current.messages]
        .reverse()
        .find((m) => m.role === "assistant");
      expect(lastAssistant?.latencyMs).toBe(2400);
      expect(lastAssistant?.completedAt).toBe(completedAt);
    } finally {
      dateNow.mockRestore();
    }
  });

  it("tracks goal_status running and clears on idle", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-g", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    expect(result.current.runStartedAt).toBeNull();
    expect(result.current.isStreaming).toBe(false);

    act(() => {
      fake.emit("chat-g", {
        event: "goal_status",
        chat_id: "chat-g",
        status: "running",
        started_at: 1700,
      });
    });
    expect(result.current.runStartedAt).toBe(1700);
    expect(result.current.isStreaming).toBe(true);

    act(() => {
      fake.emit("chat-g", {
        event: "goal_status",
        chat_id: "chat-g",
        status: "idle",
      });
    });
    expect(result.current.runStartedAt).toBeNull();
    expect(result.current.isStreaming).toBe(false);
  });

  it("clears retry status and exposes a terminal model failure at turn end", () => {
    const dateNow = vi.spyOn(Date, "now").mockReturnValue(120_000);
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-retry", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-retry", {
        event: "retry_status",
        chat_id: "chat-retry",
        turn_id: "turn-1",
        state: "waiting",
        attempt: 2,
        max_attempts: 4,
        error_kind: "connection",
        retry_after_s: 3.5,
      });
    });
    expect(result.current.retryStatus).toEqual({
      state: "waiting",
      attempt: 2,
      max_attempts: 4,
      error_kind: "connection",
      next_retry_at: 123.5,
      turn_id: "turn-1",
    });
    expect(result.current.isStreaming).toBe(true);

    act(() => {
      fake.emit("chat-retry", {
        event: "retry_status",
        chat_id: "chat-retry",
        turn_id: "turn-1",
        state: "cleared",
        attempt: 2,
        max_attempts: 4,
        error_kind: "connection",
      });
    });
    expect(result.current.retryStatus).toBeNull();

    act(() => {
      fake.emit("chat-retry", {
        event: "turn_end",
        chat_id: "chat-retry",
        turn_id: "turn-1",
        outcome: "failed",
        failure_kind: "model",
        failure_error_kind: "connection",
        failure_attempts: 4,
        failure_message: "Unlocalized server failure",
      });
    });
    expect(result.current.retryStatus).toBeNull();
    expect(result.current.isStreaming).toBe(false);
    expect(result.current.streamError).toEqual({
      kind: "model_request_failed",
      chatId: "chat-retry",
      turnId: "turn-1",
      errorKind: "connection",
      attempts: 4,
    });
    dateNow.mockRestore();
  });

  it("clears runStartedAt on turn_end even without idle", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-g", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });

    act(() => {
      fake.emit("chat-g", {
        event: "goal_status",
        chat_id: "chat-g",
        status: "running",
        started_at: 1700,
      });
    });
    expect(result.current.runStartedAt).toBe(1700);
    expect(result.current.isStreaming).toBe(true);

    act(() => {
      fake.emit("chat-g", {
        event: "turn_end",
        chat_id: "chat-g",
      });
    });
    expect(result.current.runStartedAt).toBeNull();
    expect(result.current.isStreaming).toBe(false);
  });

  it("restores runStartedAt after switching away and back when goal_status was recorded without a subscriber", () => {
    const fake = fakeClient();
    const { result, rerender } = renderHook(
      ({ chatId }: { chatId: string }) => useKohakuStream(chatId, EMPTY_MESSAGES),
      {
        wrapper: wrap(fake.client),
        initialProps: { chatId: "chat-a" },
      },
    );

    act(() => {
      fake.emit("chat-a", {
        event: "goal_status",
        chat_id: "chat-a",
        status: "running",
        started_at: 4242,
      });
    });
    expect(result.current.runStartedAt).toBe(4242);
    expect(result.current.isStreaming).toBe(true);

    rerender({ chatId: "chat-b" });
    expect(result.current.runStartedAt).toBeNull();
    expect(result.current.isStreaming).toBe(false);

    act(() => {
      fake.emit("chat-a", {
        event: "goal_status",
        chat_id: "chat-a",
        status: "running",
        started_at: 9001,
      });
    });

    rerender({ chatId: "chat-a" });
    expect(result.current.runStartedAt).toBe(9001);
    expect(result.current.isStreaming).toBe(true);
  });

  it("tracks goal_state per chat and restores after switching sessions", () => {
    const fake = fakeClient();
    const { result, rerender } = renderHook(
      ({ chatId }: { chatId: string }) => useKohakuStream(chatId, EMPTY_MESSAGES),
      {
        wrapper: wrap(fake.client),
        initialProps: { chatId: "chat-a" },
      },
    );

    act(() => {
      fake.emit("chat-a", {
        event: "goal_state",
        chat_id: "chat-a",
        goal_state: { active: true, ui_summary: "Alpha" },
      });
    });
    expect(result.current.goalState).toEqual({ active: true, ui_summary: "Alpha" });

    act(() => {
      fake.emit("chat-b", {
        event: "goal_state",
        chat_id: "chat-b",
        goal_state: { active: true, objective: "Beta task" },
      });
    });

    rerender({ chatId: "chat-b" });
    expect(result.current.goalState).toEqual({ active: true, objective: "Beta task" });

    rerender({ chatId: "chat-a" });
    expect(result.current.goalState).toEqual({ active: true, ui_summary: "Alpha" });

    act(() => {
      fake.emit("chat-a", {
        event: "goal_state",
        chat_id: "chat-a",
        goal_state: { active: false },
      });
    });
    expect(result.current.goalState).toEqual({ active: false });
  });

  it("carries goal plan fields, replaces them per snapshot and drops malformed entries", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream("chat-plan", EMPTY_MESSAGES), {
      wrapper: wrap(fake.client),
    });
    const plan = [
      { step: "Read the failing test", status: "completed" as const },
      { step: "Patch the parser", status: "in_progress" as const },
    ];

    act(() => {
      fake.emit("chat-plan", {
        event: "goal_state",
        chat_id: "chat-plan",
        goal_state: { active: true, plan, plan_progress: { completed: 1, total: 2 } },
      });
    });
    expect(result.current.goalState).toEqual({
      active: true,
      plan,
      plan_progress: { completed: 1, total: 2 },
    });

    // A turn_end snapshot is authoritative as well and is validated the same way.
    act(() => {
      fake.emit("chat-plan", {
        event: "turn_end",
        chat_id: "chat-plan",
        goal_state: {
          active: true,
          plan: [
            ...plan,
            { step: "Bad status", status: "done" },
            { status: "pending" },
          ],
          plan_progress: { completed: 1, total: 2 },
        } as unknown as GoalStateWsPayload,
      });
    });
    expect(result.current.goalState?.plan).toEqual(plan);

    // Snapshots replace wholesale: no plan means no checklist.
    act(() => {
      fake.emit("chat-plan", {
        event: "goal_state",
        chat_id: "chat-plan",
        goal_state: { active: true, objective: "Fix parser" },
      });
    });
    expect(result.current.goalState).toEqual({ active: true, objective: "Fix parser" });
  });

  it("keeps live delivery for the revisited chat after switching away and back", () => {
    const fake = fakeClient();
    const { result, rerender } = renderHook(
      ({ chatId }: { chatId: string }) => useKohakuStream(chatId, EMPTY_MESSAGES),
      {
        wrapper: wrap(fake.client),
        initialProps: { chatId: "chat-a" },
      },
    );

    act(() => {
      fake.emit("chat-a", {
        event: "goal_status",
        chat_id: "chat-a",
        status: "running",
        started_at: 777,
        turn_id: "turn-a",
      });
    });
    expect(result.current.isStreaming).toBe(true);

    rerender({ chatId: "chat-b" });
    rerender({ chatId: "chat-a" });

    // The restarted stream still consumes live events for the revisited chat.
    // A warm reconnect does not drop the subscription or leave a stale run.
    act(() => {
      fake.emit("chat-a", {
        event: "turn_end",
        chat_id: "chat-a",
        turn_id: "turn-a",
      });
    });
    expect(result.current.isStreaming).toBe(false);
    expect(result.current.runStartedAt).toBeNull();
  });

  it("projects and updates a typed delegated child row", () => {
    const fake = fakeClient();
    const { result } = renderHook(() => useKohakuStream(
      "chat-child",
      EMPTY_MESSAGES,
      false,
      undefined,
      "chat-child",
    ), {
      wrapper: wrap(fake.client),
    });

    const activeEvent: Extract<InboundEvent, { event: "delegated_child" }> = {
      event: "delegated_child",
      chat_id: "chat-child",
      parent_session_key: "chat-child",
      child_session_key: "delegated:child-a",
      child_id: "child-a",
      profile: "delegated",
      state: "active",
      task_label: "Inspect task",
      task_label_truncated: false,
      result_summary: null,
      result_summary_truncated: false,
      outcome: null,
      runtime_generation: 0,
      turn_id: "turn-a",
      parent_run_id: "parent-run",
      child_run_id: "child-run",
      parent_incarnation: "root-inc",
      parent_store_identity: "root-store",
      parent_generation: 0,
      root_key: "chat-child",
      root_store_identity: "root-store",
      root_incarnation: "root-inc",
      root_generation: 0,
      child_incarnation: "child-inc",
      child_store_identity: "child-store",
      child_generation: 0,
      run_sequence: 2,
      state_sequence: 5,
      control_epoch: 1,
      holds_capacity: true,
      can_stop: true,
      owned_work: true,
      pending_approval_id: null,
      blocked_run_id: null,
      result_disposition: "pending",
    };

    act(() => {
      fake.emit("chat-child", activeEvent);
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.hasOwnedWork).toBe(true);
    expect(result.current.stopCanBeSent).toBe(false);
    expect(result.current.messages[0]).toMatchObject({
      kind: "delegated_child",
      role: "assistant",
      delegatedChild: {
        child_id: "child-a",
        state: "active",
        parent_run_id: "parent-run",
        child_run_id: "child-run",
        parent_incarnation: "root-inc",
        child_incarnation: "child-inc",
        run_sequence: 2,
        state_sequence: 5,
        control_epoch: 1,
        holds_capacity: true,
        can_stop: true,
        owned_work: true,
        result_disposition: "pending",
      },
      turnId: "turn-a",
    });

    const completedEvent: Extract<InboundEvent, { event: "delegated_child" }> = {
      ...activeEvent,
      state: "completed",
      outcome: "completed",
      holds_capacity: false,
      can_stop: false,
      owned_work: false,
      state_sequence: 6,
    };
    act(() => fake.emit("chat-child", completedEvent));

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0]).toMatchObject({
      kind: "delegated_child",
      role: "assistant",
      delegatedChild: {
        child_id: "child-a",
        state: "completed",
        outcome: "completed",
        can_stop: false,
        holds_capacity: false,
        owned_work: false,
      },
      turnId: "turn-a",
    });
  });

  it("does not treat source-less child summaries as owned Stop work", () => {
    const fake = fakeClient();
    const chatId = "chat-summary-stop";
    const summary: DelegatedChildSummaryPayload = {
      history_kind: "summary",
      parent_session_key: chatId,
      child_session_key: "delegated:legacy-child",
      child_id: "legacy-child",
      profile: "delegated",
      state: "completed",
      task_label: null,
      task_label_truncated: false,
      result_summary: "Retained source-less result.",
      result_summary_truncated: false,
      outcome: null,
      runtime_generation: null,
      parent_run_id: null,
      child_run_id: null,
      parent_store_identity: null,
      parent_incarnation: null,
      parent_generation: null,
      root_key: chatId,
      root_store_identity: null,
      root_incarnation: null,
      root_generation: null,
      child_store_identity: null,
      child_incarnation: null,
      child_generation: null,
      run_sequence: null,
      state_sequence: null,
      control_epoch: null,
      can_stop: false,
    };
    const initial: UIMessage[] = [{
      id: "legacy-child-summary",
      role: "assistant",
      kind: "delegated_child",
      content: "",
      createdAt: 0,
      delegatedChild: summary,
    }];
    const { result } = renderHook(
      () => useKohakuStream(chatId, initial, false, undefined, chatId),
      { wrapper: wrap(fake.client) },
    );

    expect(result.current.hasOwnedWork).toBe(false);
    expect(result.current.stopCanBeSent).toBe(false);
  });

  it("hydrates cached live run_state before mount without letting stale history null disable steer", () => {
    const fake = fakeClient();
    const chatId = "chat-cached-live-run-state";
    const activeRun: RunState = {
      state: "running",
      turn_id: "turn-cached",
      run_id: "run-cached",
      source_incarnation: "inc-cached",
      started_at: 1_700_000_123,
      can_stop: true,
      can_steer: true,
    };
    (fake.client as unknown as { getRunState?: (id: string) => RunState | null | undefined }).getRunState =
      (id: string) => (id === chatId ? activeRun : undefined);

    const { result, rerender } = renderHook(
      ({ initialRunState }: { initialRunState: RunState | null | undefined }) =>
        useKohakuStream(
          chatId,
          EMPTY_MESSAGES,
          false,
          undefined,
          chatId,
          null,
          undefined,
          false,
          false,
          initialRunState,
        ),
      {
        initialProps: { initialRunState: undefined as RunState | null | undefined },
        wrapper: wrap(fake.client),
      },
    );

    expect(result.current.isStreaming).toBe(true);
    expect(result.current.runState).toEqual(activeRun);

    rerender({ initialRunState: null });
    expect(result.current.runState).toEqual(activeRun);
  });

  it("updates working_direction monotonically, clears on explicit null, and ignores stale sequence", () => {
    const fake = fakeClient();
    const chatId = "chat-direction-seq";
    const baseRun: RunState = {
      state: "running",
      turn_id: "turn-dir",
      run_id: "run-dir",
      source_incarnation: "inc-dir",
      started_at: 1_700_000_500,
      can_stop: true,
      can_steer: false,
    };

    const { result } = renderHook(
      () => useKohakuStream(chatId, EMPTY_MESSAGES, false, undefined, chatId),
      { wrapper: wrap(fake.client) },
    );

    act(() => fake.emit(chatId, {
      event: "run_state",
      chat_id: chatId,
      run_state: {
        ...baseRun,
        working_direction: "Checking the RM 22,000.00 ceiling",
        direction_sequence: 2,
      },
    }));
    expect(result.current.runState?.working_direction).toBe("Checking the RM 22,000.00 ceiling");
    expect(result.current.runState?.can_steer).toBe(false);

    // Older sequence for the same run must be discarded.
    act(() => fake.emit(chatId, {
      event: "run_state",
      chat_id: chatId,
      run_state: {
        ...baseRun,
        working_direction: "Stale earlier direction",
        direction_sequence: 1,
      },
    }));
    expect(result.current.runState?.working_direction).toBe("Checking the RM 22,000.00 ceiling");
    expect(result.current.runState?.direction_sequence).toBe(2);

    // Explicit null with a newer sequence clears the direction.
    act(() => fake.emit(chatId, {
      event: "run_state",
      chat_id: chatId,
      run_state: {
        ...baseRun,
        working_direction: null,
        direction_sequence: 3,
      },
    }));
    expect(result.current.runState?.working_direction).toBeNull();
    expect(result.current.runState?.direction_sequence).toBe(3);

    // Reconnect attached frame with an older sequence keeps newer direction state.
    act(() => fake.emit(chatId, {
      event: "attached",
      chat_id: chatId,
      run_state: {
        ...baseRun,
        working_direction: "Stale reconnect direction",
        direction_sequence: 1,
      },
      stop_target: null,
    }));
    expect(result.current.runState?.working_direction).toBeNull();
    expect(result.current.runState?.direction_sequence).toBe(3);
  });

  it("does not resurrect a stuck Working timer when run_state is authoritatively null despite unfinished transcript tail", () => {
    const fake = fakeClient();
    const chatId = "chat-interrupted-restart";
    const interruptedHistory: UIMessage[] = [
      {
        id: "u-1",
        role: "user",
        content: "check status",
        turnId: "turn-interrupted",
        createdAt: 1_700_000_000_000,
      },
      {
        id: "t-1",
        role: "tool",
        kind: "trace",
        content: "Completed Propose work action",
        turnId: "turn-interrupted",
        createdAt: 1_700_000_010_000,
      },
    ];

    // Case 1: attached arrives with run_state: null, then history arrives with hasPendingToolCalls: true
    const { result, rerender } = renderHook(
      ({
        msgs,
        pending,
        initialRunState,
      }: {
        msgs: UIMessage[];
        pending: boolean;
        initialRunState: RunState | null | undefined;
      }) =>
        useKohakuStream(
          chatId,
          msgs,
          pending,
          undefined,
          chatId,
          null,
          undefined,
          false,
          false,
          initialRunState,
        ),
      {
        initialProps: {
          msgs: EMPTY_MESSAGES,
          pending: false,
          initialRunState: undefined as RunState | null | undefined,
        },
        wrapper: wrap(fake.client),
      },
    );

    act(() => fake.emit(chatId, {
      event: "attached",
      chat_id: chatId,
      run_state: null,
      stop_target: null,
    }));
    expect(result.current.isStreaming).toBe(false);

    rerender({ msgs: interruptedHistory, pending: true, initialRunState: null });
    expect(result.current.isStreaming).toBe(false);
    expect(result.current.runStartedAt).toBeNull();
  });

});

describe("live/replay projection before canonical-event revision migration", () => {
  it.each(PROJECTION_FIXTURE_CASES)("matches the shared $name fixture", (fixtureCase) => {
    const fake = fakeClient();
    const { result } = renderHook(
      () => useKohakuStream(fixtureCase.chat_id, fixtureCase.initial_messages),
      { wrapper: wrap(fake.client) },
    );

    for (const event of fixtureCase.live_events) {
      act(() => {
        fake.emit(fixtureCase.chat_id, event);
      });
    }

    expect(normalizeProjection(result.current.messages)).toEqual(fixtureCase.expected);
  });
});
