import { act, renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { sessionTitle, useSessionHistory, useSessions } from "@/hooks/useSessions";
import * as api from "@/lib/api";
import type { ProjectsInvalidatedEvent } from "@/lib/projects-types";
import { ClientProvider } from "@/providers/ClientProvider";
import { folderAccessThreadFixture } from "@/tests/fixtures/folder-access-request";
import { resetSessionPageCache } from "@/lib/session-page-cache";


vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return {
    ...actual,
    listSessions: vi.fn(),
    deleteSession: vi.fn(),
    fetchWebuiThread: vi.fn(),
    fetchWebuiThreadControls: vi.fn(),
    fetchDelegatedChildren: vi.fn(),
    fetchSessionTurns: vi.fn(),
  };
});

function fakeClient() {
  const workHandlers = new Set<(event: ProjectsInvalidatedEvent) => void>();
  const sessionUpdateHandlers = new Set<(chatId: string, scope?: string) => void>();
  const chatHandlers = new Map<string, Set<(event: { event: string; [key: string]: unknown }) => void>>();
  return {
    status: "open" as const,
    defaultChatId: null as string | null,
    onStatus: () => () => {},
    onError: () => () => {},
    onChat: (chatId: string, handler: (event: { event: string; [key: string]: unknown }) => void) => {
      let handlers = chatHandlers.get(chatId);
      if (!handlers) {
        handlers = new Set();
        chatHandlers.set(chatId, handlers);
      }
      handlers.add(handler);
      return () => handlers?.delete(handler);
    },
    emitChat: (chatId: string, event: { event: string; [key: string]: unknown }) => {
      for (const handler of chatHandlers.get(chatId) ?? []) handler(event);
    },
    getRunStartedAt: () => null,
    onProjectsInvalidated: (handler: (event: ProjectsInvalidatedEvent) => void) => {
      workHandlers.add(handler);
      return () => workHandlers.delete(handler);
    },
    emitWork: (projectIds: string[] | null) => {
      for (const handler of workHandlers) {
        handler({ event: "projects_invalidated", reason: "work", project_ids: projectIds });
      }
    },
    onSessionUpdate: (handler: (chatId: string, scope?: string) => void) => {
      sessionUpdateHandlers.add(handler);
      return () => sessionUpdateHandlers.delete(handler);
    },
    emitSessionUpdate: (chatId: string, scope?: string) => {
      for (const handler of sessionUpdateHandlers) handler(chatId, scope);
    },
    sendMessage: vi.fn(),
    newChat: vi.fn(),
    forkChat: vi.fn(),
    attach: vi.fn(),
    connect: vi.fn(),
    close: vi.fn(),
    updateUrl: vi.fn(),
  };
}

function wrap(
  client: ReturnType<typeof fakeClient>,
  tokenSource: string | { current: string } = "tok",
) {
  return function Wrapper({ children }: { children: ReactNode }) {
    const token = typeof tokenSource === "string" ? tokenSource : tokenSource.current;
    return (
      <ClientProvider
        client={client as unknown as import("@/lib/kohaku-client").KohakuClient}
        token={token}
      >
        {children}
      </ClientProvider>
    );
  };
}

describe("useSessions", () => {
  beforeEach(() => {
    vi.mocked(api.listSessions).mockReset();
    vi.mocked(api.deleteSession).mockReset();
    vi.mocked(api.fetchWebuiThread).mockReset();
    vi.mocked(api.fetchWebuiThreadControls).mockReset();
    vi.mocked(api.fetchDelegatedChildren).mockReset();
    vi.mocked(api.fetchSessionTurns).mockReset();
    // The renderer page cache is module-level, so each case must start empty.
    resetSessionPageCache();
  });

  it("does not use low-information greetings as fallback session titles", () => {
    expect(sessionTitle({
      key: "websocket:chat-hi",
      channel: "websocket",
      chatId: "chat-hi",
      createdAt: "2026-04-16T10:00:00Z",
      updatedAt: "2026-04-16T10:00:00Z",
      title: "",
      preview: "hi",
    })).toBe("New topic");

    expect(sessionTitle({
      key: "websocket:chat-work",
      channel: "websocket",
      chatId: "chat-work",
      createdAt: "2026-04-16T10:00:00Z",
      updatedAt: "2026-04-16T10:00:00Z",
      title: "",
      preview: "帮我优化 WebUI 性能",
    })).toBe("帮我优化 WebUI 性能");
  });

  it("removes a session from the local list after delete succeeds", async () => {
    vi.mocked(api.listSessions).mockResolvedValue([
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Alpha",
      },
      {
        key: "websocket:chat-b",
        channel: "websocket",
        chatId: "chat-b",
        createdAt: "2026-04-16T11:00:00Z",
        updatedAt: "2026-04-16T11:00:00Z",
        preview: "Beta",
      },
    ]);
    vi.mocked(api.deleteSession).mockResolvedValue({ deleted: true });

    const client = fakeClient();
    const { result } = renderHook(() => useSessions(), {
      wrapper: wrap(client),
    });

    await waitFor(() => expect(result.current.sessions).toHaveLength(2));

    await act(async () => {
      await result.current.deleteChat("websocket:chat-a");
    });

    expect(api.deleteSession).toHaveBeenCalledWith(client, "websocket:chat-a", undefined);
    expect(result.current.sessions.map((s) => s.key)).toEqual(["websocket:chat-b"]);
  });

  it("removes an optimistic chat when the gateway no longer has its draft", async () => {
    vi.mocked(api.listSessions).mockResolvedValue([]);
    vi.mocked(api.deleteSession).mockResolvedValue({ deleted: false });
    const client = fakeClient();
    client.newChat.mockResolvedValue("chat-empty");

    const { result } = renderHook(() => useSessions(), {
      wrapper: wrap(client),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    await act(async () => {
      await result.current.createChat();
    });
    expect(result.current.sessions.map((s) => s.key)).toEqual(["websocket:chat-empty"]);

    let deleteResult: Awaited<ReturnType<typeof result.current.deleteChat>> | undefined;
    await act(async () => {
      deleteResult = await result.current.deleteChat("websocket:chat-empty");
    });

    expect(deleteResult?.deleted).toBe(true);
    expect(result.current.sessions).toEqual([]);
  });

  it("keeps an optimistic chat when delete is blocked by bound automations", async () => {
    vi.mocked(api.listSessions).mockResolvedValue([]);
    vi.mocked(api.deleteSession).mockResolvedValue({
      deleted: false,
      blocked_by_automations: true,
      automations: [],
    });
    const client = fakeClient();
    client.newChat.mockResolvedValue("chat-empty");

    const { result } = renderHook(() => useSessions(), {
      wrapper: wrap(client),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    await act(async () => {
      await result.current.createChat();
    });

    let deleteResult: Awaited<ReturnType<typeof result.current.deleteChat>> | undefined;
    await act(async () => {
      deleteResult = await result.current.deleteChat("websocket:chat-empty");
    });

    expect(deleteResult?.blocked_by_automations).toBe(true);
    expect(result.current.sessions.map((s) => s.key)).toEqual(["websocket:chat-empty"]);
  });

  it("keeps a session when delete is blocked by bound automations", async () => {
    vi.mocked(api.listSessions).mockResolvedValue([
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Alpha",
      },
    ]);
    vi.mocked(api.deleteSession).mockResolvedValue({
      deleted: false,
      blocked_by_automations: true,
      automations: [],
    });

    const { result } = renderHook(() => useSessions(), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.sessions).toHaveLength(1));

    let deleteResult: Awaited<ReturnType<typeof result.current.deleteChat>> | undefined;
    await act(async () => {
      deleteResult = await result.current.deleteChat("websocket:chat-a");
    });

    expect(deleteResult?.blocked_by_automations).toBe(true);
    expect(result.current.sessions.map((s) => s.key)).toEqual(["websocket:chat-a"]);
  });

  it("refreshes sessions when the websocket reports a session update", async () => {
    vi.mocked(api.listSessions)
      .mockResolvedValueOnce([
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "",
      },
      ])
      .mockResolvedValueOnce([
        {
          key: "websocket:chat-a",
          channel: "websocket",
          chatId: "chat-a",
          createdAt: "2026-04-16T10:00:00Z",
          updatedAt: "2026-04-16T10:01:00Z",
          title: "生成的小标题",
          preview: "用户第一句话",
        },
      ]);
    const client = fakeClient();

    const { result } = renderHook(() => useSessions(), {
      wrapper: wrap(client),
    });

    await waitFor(() => expect(result.current.sessions[0]?.title).toBeUndefined());

    act(() => {
      client.emitSessionUpdate("chat-a");
    });

    await waitFor(() => expect(result.current.sessions[0]?.title).toBe("生成的小标题"));
    expect(api.listSessions).toHaveBeenCalledTimes(2);
  });

  const chat = (id: string) => ({
    key: `websocket:${id}`, channel: "websocket", chatId: id, title: id, preview: "",
    createdAt: "2026-04-16T10:00:00Z", updatedAt: "2026-04-16T10:00:00Z",
  });
  const projectChat = {
    ...chat("B"),
    workspaceScope: { project_path: "/projects/P", project_name: "P", access_mode: "restricted" as const },
  };

  it.each([
    { ids: ["P"], worker: projectChat },
    { ids: null, worker: chat("C") },
  ])("lists dispatched work without opening the chat ($ids)", async ({ ids, worker }) => {
    const client = fakeClient();
    vi.mocked(api.listSessions).mockResolvedValueOnce([chat("A")])
      .mockResolvedValueOnce([chat("A"), worker]);
    const { result } = renderHook(() => useSessions(), { wrapper: wrap(client) });
    await waitFor(() => expect(result.current.loading).toBe(false));
    act(() => client.emitWork(ids));
    await waitFor(() => expect(result.current.sessions).toEqual([chat("A"), worker]));
  });

  it("keeps work announced during the initial sidebar load", async () => {
    const client = fakeClient();
    let release!: (rows: ReturnType<typeof chat>[]) => void;
    const initial = new Promise<ReturnType<typeof chat>[]>((resolve) => { release = resolve; });
    const rows = [chat("A"), projectChat, chat("C")];
    vi.mocked(api.listSessions).mockReturnValueOnce(initial).mockResolvedValue(rows);
    const { result } = renderHook(() => useSessions(), { wrapper: wrap(client) });
    await act(async () => {
      client.emitWork(["P"]);
      client.emitWork(null);
      release([chat("A")]);
    });
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.sessions).toEqual(rows);
  });

  it("coalesces a same-task burst of session updates into one refresh", async () => {
    vi.mocked(api.listSessions).mockResolvedValue([]);
    const client = fakeClient();

    const { result } = renderHook(() => useSessions(), {
      wrapper: wrap(client),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(api.listSessions).toHaveBeenCalledTimes(1);

    await act(async () => {
      client.emitSessionUpdate("chat-a", "metadata");
      client.emitSessionUpdate("chat-a", "thread");
      client.emitSessionUpdate("chat-b", "metadata");
      await Promise.resolve();
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(api.listSessions).toHaveBeenCalledTimes(2);
  });

  it("runs one trailing refresh when an update arrives during a session request", async () => {
    let resolveInFlight!: (rows: []) => void;
    vi.mocked(api.listSessions)
      .mockResolvedValueOnce([])
      .mockImplementationOnce(() => new Promise((resolve) => {
        resolveInFlight = resolve;
      }))
      .mockResolvedValueOnce([
        {
          key: "websocket:chat-a",
          channel: "websocket",
          chatId: "chat-a",
          createdAt: "2026-04-16T10:00:00Z",
          updatedAt: "2026-04-16T10:01:00Z",
          title: "Latest title",
          preview: "Latest preview",
        },
      ]);
    const client = fakeClient();

    const { result } = renderHook(() => useSessions(), {
      wrapper: wrap(client),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));

    await act(async () => {
      client.emitSessionUpdate("chat-a", "metadata");
      await Promise.resolve();
    });
    await waitFor(() => expect(api.listSessions).toHaveBeenCalledTimes(2));

    await act(async () => {
      client.emitSessionUpdate("chat-a", "thread");
      await Promise.resolve();
    });
    expect(api.listSessions).toHaveBeenCalledTimes(2);

    await act(async () => {
      resolveInFlight([]);
      await Promise.resolve();
    });

    await waitFor(() => expect(api.listSessions).toHaveBeenCalledTimes(3));
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.sessions[0]?.title).toBe("Latest title");
  });

  it("keeps a newly created chat visible until the server session list catches up", async () => {
    vi.mocked(api.listSessions)
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([
        {
          key: "websocket:chat-new",
          channel: "websocket",
          chatId: "chat-new",
          createdAt: "2026-05-20T10:00:00Z",
          updatedAt: "2026-05-20T10:01:00Z",
          title: "Generated title",
          preview: "First message",
        },
      ]);
    const client = fakeClient();
    client.newChat.mockResolvedValue("chat-new");

    const { result } = renderHook(() => useSessions(), {
      wrapper: wrap(client),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.sessions).toEqual([]);

    await act(async () => {
      await result.current.createChat();
    });

    expect(client.newChat).toHaveBeenCalledWith(60_000, undefined);
    expect(result.current.sessions.map((s) => s.key)).toEqual(["websocket:chat-new"]);

    await act(async () => {
      await result.current.refresh();
    });

    expect(result.current.sessions.map((s) => s.key)).toEqual(["websocket:chat-new"]);
    expect(result.current.sessions[0]?.preview).toBe("");

    await act(async () => {
      await result.current.refresh();
    });

    expect(result.current.sessions.map((s) => s.key)).toEqual(["websocket:chat-new"]);
    expect(result.current.sessions[0]?.preview).toBe("First message");
    expect(result.current.sessions[0]?.title).toBe("Generated title");
  });

  it("stores optimistic workspace scope when creating a chat", async () => {
    vi.mocked(api.listSessions).mockResolvedValue([]);
    const client = fakeClient();
    client.newChat.mockResolvedValue("chat-workspace");
    const workspaceScope = {
      project_path: "/tmp/project",
      project_name: "project",
      access_mode: "restricted" as const,
      restrict_to_workspace: true,
    };

    const { result } = renderHook(() => useSessions(), {
      wrapper: wrap(client),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    await act(async () => {
      await result.current.createChat(workspaceScope);
    });

    expect(client.newChat).toHaveBeenCalledWith(60_000, workspaceScope);
    expect(result.current.sessions[0]?.workspaceScope).toEqual(workspaceScope);
  });

  it("stores an optimistic model preset when creating a chat", async () => {
    vi.mocked(api.listSessions).mockResolvedValue([]);
    const client = fakeClient();
    client.newChat.mockResolvedValue("chat-fast");

    const { result } = renderHook(() => useSessions(), {
      wrapper: wrap(client),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    await act(async () => {
      await result.current.createChat(null, "fast");
    });

    expect(result.current.sessions[0]?.modelPreset).toBe("fast");
  });

  it("passes through WebUI transcript user media as images and media", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValue({
      schemaVersion: 3,
      messages: [
        {
          id: "u1",
          role: "user",
          content: "what's this?",
          createdAt: 1,
          images: [
            { url: "/api/media/sig-1/payload-1", name: "snap.png" },
            { url: "/api/media/sig-2/payload-2", name: "diag.jpg" },
          ],
          media: [
            { kind: "image", url: "/api/media/sig-1/payload-1", name: "snap.png" },
            { kind: "image", url: "/api/media/sig-2/payload-2", name: "diag.jpg" },
          ],
        },
        { id: "a1", role: "assistant", content: "it's a cat", createdAt: 2 },
        { id: "u2", role: "user", content: "follow-up without images", createdAt: 3 },
      ],
    });

    const { result } = renderHook(() => useSessionHistory("websocket:chat-media"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    const [first, second, third] = result.current.messages;
    expect(first.role).toBe("user");
    expect(first.images).toEqual([
      { url: "/api/media/sig-1/payload-1", name: "snap.png" },
      { url: "/api/media/sig-2/payload-2", name: "diag.jpg" },
    ]);
    expect(first.media).toEqual([
      { kind: "image", url: "/api/media/sig-1/payload-1", name: "snap.png" },
      { kind: "image", url: "/api/media/sig-2/payload-2", name: "diag.jpg" },
    ]);
    expect(second.role).toBe("assistant");
    expect(second.images).toBeUndefined();
    expect(third.role).toBe("user");
    expect(third.images).toBeUndefined();
  });

  it("merges every delegated-child page and updates an existing activity row", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValue({
      schemaVersion: 3,
      messages: [
        {
          id: "delegated-child-child-a",
          role: "assistant",
          kind: "delegated_child",
          content: "",
          createdAt: 1,
          delegatedChild: {
            parent_session_key: "websocket:chat-child",
            child_session_key: "delegated:child-a",
            child_id: "child-a",
            profile: "delegated",
            task_label: "Inspect task",
            task_label_truncated: false,
            state: "active",
            outcome: null,
            runtime_generation: 0,
            parent_run_id: "root-run",
            child_run_id: "child-run",
            parent_store_identity: "root-store",
            parent_incarnation: "root-incarnation",
            parent_generation: 0,
            root_key: "websocket:chat-child",
            root_store_identity: "root-store",
            root_incarnation: "root-incarnation",
            root_generation: 0,
            child_store_identity: "child-store-a",
            child_incarnation: "child-incarnation-a",
            child_generation: 0,
            run_sequence: 1,
            state_sequence: 1,
            control_epoch: 2,
            holds_capacity: true,
            can_stop: true,
            owned_work: true,
            pending_approval_id: null,
            blocked_run_id: null,
            result_disposition: null,
            result_summary: null,
            result_summary_truncated: false,
          },
        },
      ],
    });
    vi.mocked(api.fetchDelegatedChildren)
      .mockResolvedValueOnce({
        schemaVersion: 3,
        parentSessionKey: "websocket:chat-child",
        children: [
          {
            parent_session_key: "websocket:chat-child",
            child_session_key: "delegated:child-a",
            child_id: "child-a",
            profile: "delegated",
            task_label: "Inspect task",
            task_label_truncated: false,
            state: "waiting_approval",
            outcome: null,
            runtime_generation: 0,
            parent_run_id: "root-run",
            child_run_id: "child-run",
            parent_store_identity: "root-store",
            parent_incarnation: "root-incarnation",
            parent_generation: 0,
            root_key: "websocket:chat-child",
            root_store_identity: "root-store",
            root_incarnation: "root-incarnation",
            root_generation: 0,
            child_store_identity: "child-store-a",
            child_incarnation: "child-incarnation-a",
            child_generation: 0,
            run_sequence: 1,
            state_sequence: 2,
            control_epoch: 2,
            holds_capacity: true,
            can_stop: true,
            owned_work: true,
            pending_approval_id: "approval-1",
            blocked_run_id: "child-run",
            result_disposition: null,
            result_summary: null,
            result_summary_truncated: false,
          },
        ],
        page: {
          before_cursor: "older-page",
          has_more_before: true,
          loaded_message_count: 1,
        },
      })
      .mockResolvedValueOnce({
        schemaVersion: 3,
        parentSessionKey: "websocket:chat-child",
        children: [
          {
            parent_session_key: "websocket:chat-child",
            child_session_key: "delegated:child-b",
            child_id: "child-b",
            profile: "delegated",
            task_label: "Read the release notes",
            task_label_truncated: false,
            state: "completed",
            outcome: "completed",
            runtime_generation: 0,
            turn_id: null,
            parent_run_id: "root-run",
            child_run_id: "child-run-b",
            parent_store_identity: "root-store",
            parent_incarnation: "root-incarnation",
            parent_generation: 0,
            root_key: "websocket:chat-child",
            root_store_identity: "root-store",
            root_incarnation: "root-incarnation",
            root_generation: 0,
            child_store_identity: "child-store-b",
            child_incarnation: "child-incarnation-b",
            child_generation: 0,
            run_sequence: 1,
            state_sequence: 1,
            control_epoch: 0,
            holds_capacity: false,
            can_stop: false,
            owned_work: false,
            pending_approval_id: null,
            blocked_run_id: null,
            result_disposition: "delivered",
            result_summary: "Notes were reviewed",
            result_summary_truncated: false,
          },
        ],
        page: {
          before_cursor: null,
          has_more_before: false,
          loaded_message_count: 1,
        },
      });

    const { result } = renderHook(() => useSessionHistory("websocket:chat-child"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.delegatedChildrenLoading).toBe(false));
    expect(result.current.delegatedChildren).toHaveLength(2);
    expect(result.current.delegatedChildren.find((child) => child.child_id === "child-a"))
      .toMatchObject({
        state: "waiting_approval",
        state_sequence: 2,
        turn_id: null,
        pending_approval_id: "approval-1",
        can_stop: true,
      });
    expect(result.current.delegatedChildren.find((child) => child.child_id === "child-b"))
      .toMatchObject({ result_summary: "Notes were reviewed" });
    expect(result.current.delegatedChildrenError).toBe(false);
    expect(api.fetchDelegatedChildren).toHaveBeenNthCalledWith(
      2,
      "tok",
      "websocket:chat-child",
      expect.objectContaining({ limit: 120, before: "older-page" }),
    );
  });

  it("passes through assistant video media from transcript replay", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValue({
      schemaVersion: 3,
      messages: [
        {
          id: "a1",
          role: "assistant",
          content: "clip ready",
          createdAt: 1,
          media: [{ kind: "video", url: "/api/media/sig-v/payload-v", name: "clip.mp4" }],
        },
      ],
    });

    const { result } = renderHook(() => useSessionHistory("websocket:chat-video"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.messages[0]!.role).toBe("assistant");
    expect(result.current.messages[0]!.images).toBeUndefined();
    expect(result.current.messages[0]!.media).toEqual([
      { kind: "video", url: "/api/media/sig-v/payload-v", name: "clip.mp4" },
    ]);
  });

  it("passes through assistant reasoning from transcript replay", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValue({
      schemaVersion: 3,
      messages: [
        {
          id: "a1",
          role: "assistant",
          content: "final answer",
          createdAt: 1,
          reasoning: "hidden but persisted reasoning",
        },
      ],
    });

    const { result } = renderHook(() => useSessionHistory("websocket:chat-reasoning"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0]!.role).toBe("assistant");
    expect(result.current.messages[0]!.content).toBe("final answer");
    expect(result.current.messages[0]!.reasoning).toBe("hidden but persisted reasoning");
  });

  it("accepts transcript rows produced by the server replay reducer", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValue({
      schemaVersion: 3,
      messages: [
        { id: "u1", role: "user", content: "research this", createdAt: 1 },
        {
          id: "t1",
          role: "tool",
          kind: "trace",
          content: "web_fetch({})",
          traces: ["web_search({\"query\":\"agents\"})", "web_fetch({\"url\":\"https://example.com\"})"],
          createdAt: 2,
        },
        { id: "a1", role: "assistant", content: "summary", createdAt: 3 },
      ],
    });

    const { result } = renderHook(() => useSessionHistory("websocket:chat-tools"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.messages.map((m) => m.role)).toEqual(["user", "tool", "assistant"]);
    const trace = result.current.messages[1]!;
    expect(trace.kind).toBe("trace");
    expect(trace.traces).toEqual([
      "web_search({\"query\":\"agents\"})",
      "web_fetch({\"url\":\"https://example.com\"})",
    ]);
    expect(result.current.messages[2]!.content).toBe("summary");
  });

  it("flags transcript ending with a trace row as pending", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValue({
      schemaVersion: 3,
      messages: [
        {
          id: "t1",
          role: "tool",
          kind: "trace",
          content: "Using 2 tools",
          traces: ["Using 2 tools"],
          createdAt: 1,
        },
      ],
    });

    const { result } = renderHook(() => useSessionHistory("websocket:chat-pending"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.hasPendingToolCalls).toBe(true);
  });

  it("uses the server pending flag for completed tails that still end with trace rows", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValue({
      schemaVersion: 3,
      has_pending_tool_calls: false,
      messages: [
        {
          id: "a1",
          role: "assistant",
          content: "Cron test",
          turnId: "cron:run",
          createdAt: 1,
        },
        {
          id: "t1",
          role: "tool",
          kind: "trace",
          content: "message({})",
          traces: ["message({})"],
          turnId: "cron:run",
          createdAt: 2,
        },
      ],
    });

    const { result } = renderHook(() => useSessionHistory("websocket:chat-cron-done"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.messages.at(-1)?.kind).toBe("trace");
    expect(result.current.hasPendingToolCalls).toBe(false);
  });

  it("exposes turn ids backed by persisted completion events", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValue({
      schemaVersion: 3,
      has_pending_tool_calls: false,
      completed_turn_ids: ["turn-empty", "", "turn-empty"],
      messages: [
        {
          id: "u1",
          role: "user",
          content: "stop",
          turnId: "turn-empty",
          createdAt: 1,
        },
      ],
    });

    const { result } = renderHook(() => useSessionHistory("websocket:chat-empty"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.completedTurnIds).toEqual(["turn-empty"]);
    expect(result.current.hasPendingToolCalls).toBe(false);
  });

  it("does not flag transcript as pending when last row is not a trace", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValue({
      schemaVersion: 3,
      messages: [
        { id: "a1", role: "assistant", content: "All done", createdAt: 1 },
      ],
    });

    const { result } = renderHook(() => useSessionHistory("websocket:chat-done"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.hasPendingToolCalls).toBe(false);
  });

  it("treats missing transcript (404) as empty history", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValue(null);

    const { result } = renderHook(() => useSessionHistory("websocket:new-chat"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.messages).toEqual([]);
    expect(result.current.hasPendingToolCalls).toBe(false);
    expect(result.current.activitySnapshotAvailable).toBe(false);
  });

  it.each([
    ["idle root", { sessionKey: "websocket:activity", active_turn_id: null, has_pending_tool_calls: false }, true],
    ["active root", {
      active_turn_id: "live",
      has_pending_tool_calls: true,
      run_state: {
        state: "running",
        turn_id: "live",
        run_id: "run-live",
        source_incarnation: "incarnation-live",
        started_at: 1_700_000_000,
        can_stop: true,
        can_steer: true,
      },
    }, true],
    ["null Stop only", { stop_target: null }, false],
    ["missing pending", { active_turn_id: null }, false],
    ["invalid pending", { active_turn_id: null, has_pending_tool_calls: "false" }, false],
    ["invalid active", { active_turn_id: 12, has_pending_tool_calls: false }, false],
    ["other session", { sessionKey: "websocket:other", active_turn_id: null, has_pending_tool_calls: false }, false],
    ["child summary", { history_kind: "summary", active_turn_id: null, has_pending_tool_calls: false }, false],
  ])("exposes root activity availability only for a valid %s response", async (_label, fields, expected) => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValue({
      schemaVersion: 3, messages: [], ...fields,
    } as Awaited<ReturnType<typeof api.fetchWebuiThread>>);
    const { result } = renderHook(() => useSessionHistory("websocket:activity"), {
      wrapper: wrap(fakeClient()),
    });
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.activitySnapshotAvailable).toBe(expected);
    if ("run_state" in fields) expect(result.current.runState).toEqual(fields.run_state);
  });

  it("preserves an explicit null Stop target from authenticated history", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValue({
      schemaVersion: 3,
      stop_target: null,
      messages: [],
    });

    const { result } = renderHook(() => useSessionHistory("websocket:modern-null-stop"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.stopTarget).toBeNull();
    expect(result.current.stopTargetSnapshotAvailable).toBe(true);
  });

  it("preserves working_direction and explicit null from history and rejects malformed direction without breaking controls", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValue({
      schemaVersion: 3,
      sessionKey: "websocket:dir-history",
      active_turn_id: "turn-dir",
      has_pending_tool_calls: false,
      run_state: {
        state: "running",
        turn_id: "turn-dir",
        run_id: "run-dir",
        source_incarnation: "inc-dir",
        started_at: 1_700_000_000,
        can_stop: true,
        can_steer: false,
        working_direction: "Reviewing proposal v1.2.3",
        direction_sequence: 4,
      },
      messages: [],
    });

    const { result } = renderHook(() => useSessionHistory("websocket:dir-history"), {
      wrapper: wrap(fakeClient()),
    });
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.runState?.working_direction).toBe("Reviewing proposal v1.2.3");
    expect(result.current.runState?.direction_sequence).toBe(4);

    // Stale controls refresh must not regress direction_sequence.
    vi.mocked(api.fetchWebuiThreadControls).mockResolvedValue({
      sessionKey: "websocket:dir-history",
      run_state: {
        state: "running",
        turn_id: "turn-dir",
        run_id: "run-dir",
        source_incarnation: "inc-dir",
        started_at: 1_700_000_000,
        can_stop: true,
        can_steer: false,
        working_direction: "Older direction",
        direction_sequence: 2,
      },
    } as Awaited<ReturnType<typeof api.fetchWebuiThreadControls>>);
    await act(async () => {
      await result.current.refreshLiveControls();
    });
    expect(result.current.runState?.working_direction).toBe("Reviewing proposal v1.2.3");
    expect(result.current.runState?.direction_sequence).toBe(4);

    // Newer explicit null clears working_direction; malformed direction leaves controls intact.
    vi.mocked(api.fetchWebuiThreadControls).mockResolvedValue({
      sessionKey: "websocket:dir-history",
      run_state: {
        state: "running",
        turn_id: "turn-dir",
        run_id: "run-dir",
        source_incarnation: "inc-dir",
        started_at: 1_700_000_000,
        can_stop: true,
        can_steer: true,
        working_direction: null,
        direction_sequence: 5,
      },
    } as Awaited<ReturnType<typeof api.fetchWebuiThreadControls>>);
    await act(async () => {
      await result.current.refreshLiveControls();
    });
    expect(result.current.runState?.working_direction).toBeNull();
    expect(result.current.runState?.can_steer).toBe(true);
  });

  it("does not reload history when only the auth token rotates", async () => {
    const tokenSource = { current: "tok-old" };
    vi.mocked(api.fetchWebuiThread).mockResolvedValue({
      schemaVersion: 3,
      messages: [
        { id: "a1", role: "assistant", content: "stable", createdAt: 1 },
      ],
    });

    const { result, rerender } = renderHook(
      () => useSessionHistory("websocket:token-rotation"),
      { wrapper: wrap(fakeClient(), tokenSource) },
    );

    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(api.fetchWebuiThread).toHaveBeenCalledTimes(1);
    expect(api.fetchWebuiThread).toHaveBeenLastCalledWith(
      "tok-old",
      "websocket:token-rotation",
      expect.any(Object),
    );

    tokenSource.current = "tok-new";
    rerender();
    await act(async () => Promise.resolve());
    expect(api.fetchWebuiThread).toHaveBeenCalledTimes(1);

    act(() => result.current.refresh());
    await waitFor(() => expect(api.fetchWebuiThread).toHaveBeenCalledTimes(2));
    expect(api.fetchWebuiThread).toHaveBeenLastCalledWith(
      "tok-new",
      "websocket:token-rotation",
      expect.any(Object),
    );
  });

  it("aborts a superseded latest-history request without surfacing an error", async () => {
    let firstSignal: AbortSignal | undefined;
    vi.mocked(api.fetchWebuiThread)
      .mockImplementationOnce((_token, _key, optionsOrBase) => new Promise((_resolve, reject) => {
        if (typeof optionsOrBase !== "string") firstSignal = optionsOrBase?.signal;
        firstSignal?.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      }))
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: [
          { id: "a2", role: "assistant", content: "latest", createdAt: 2 },
        ],
      });

    const { result } = renderHook(
      () => useSessionHistory("websocket:superseded"),
      { wrapper: wrap(fakeClient()) },
    );

    await waitFor(() => expect(firstSignal).toBeDefined());
    act(() => result.current.refresh());

    await waitFor(() => expect(api.fetchWebuiThread).toHaveBeenCalledTimes(2));
    expect(firstSignal?.aborted).toBe(true);
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.error).toBeNull();
    expect(result.current.messages.map((message) => message.id)).toEqual(["a2"]);
  });

  it("loads older transcript pages before the current history", async () => {
    vi.mocked(api.fetchWebuiThread)
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: [
          { id: "u2", role: "user", content: "new question", createdAt: 2 },
          { id: "a2", role: "assistant", content: "new answer", createdAt: 3 },
        ],
        page: {
          before_cursor: "cursor-2",
          has_more_before: true,
          loaded_message_count: 2,
          user_message_offset: 1,
        },
      })
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: [
          { id: "u1", role: "user", content: "old question", createdAt: 0 },
          { id: "a1", role: "assistant", content: "old answer", createdAt: 1 },
        ],
        page: {
          before_cursor: null,
          has_more_before: false,
          loaded_message_count: 2,
          user_message_offset: 0,
        },
      });

    const { result } = renderHook(() => useSessionHistory("websocket:paged"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(api.fetchWebuiThread).toHaveBeenCalledWith(
      "tok",
      "websocket:paged",
      expect.objectContaining({
        limit: 40,
        direction: "latest",
        signal: expect.any(AbortSignal),
      }),
    );
    expect(result.current.hasMoreBefore).toBe(true);
    expect(result.current.userMessageOffset).toBe(1);
    const latestVersion = result.current.version;
    const latestLineage = result.current.lineage;
    expect(result.current.continuity).toBe("initial");

    await act(async () => {
      await result.current.loadOlder();
    });

    expect(api.fetchWebuiThread).toHaveBeenLastCalledWith(
      "tok",
      "websocket:paged",
      expect.objectContaining({
        limit: 120,
        before: "cursor-2",
        signal: expect.any(AbortSignal),
      }),
    );
    expect(result.current.messages.map((message) => message.content)).toEqual([
      "old question",
      "old answer",
      "new question",
      "new answer",
    ]);
    expect(result.current.hasMoreBefore).toBe(false);
    expect(result.current.userMessageOffset).toBe(0);
    expect(result.current.version).toBe(latestVersion);
    expect(result.current.lineage).toBe(latestLineage);
    expect(result.current.continuity).toBe("initial");
  });

  it("aborts an older-history request when the consumer unmounts", async () => {
    let olderSignal: AbortSignal | undefined;
    vi.mocked(api.fetchWebuiThread)
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: [
          { id: "u2", role: "user", content: "latest question", createdAt: 2 },
        ],
        page: {
          before_cursor: "cursor-2",
          has_more_before: true,
          loaded_message_count: 1,
          user_message_offset: 1,
        },
      })
      .mockImplementationOnce((_token, _key, optionsOrBase) => new Promise((_resolve, reject) => {
        if (typeof optionsOrBase !== "string") olderSignal = optionsOrBase?.signal;
        olderSignal?.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      }));

    const { result, unmount } = renderHook(
      () => useSessionHistory("websocket:unmount-older"),
      { wrapper: wrap(fakeClient()) },
    );

    await waitFor(() => expect(result.current.loading).toBe(false));
    let olderRequest!: Promise<void>;
    act(() => {
      olderRequest = result.current.loadOlder();
    });
    await waitFor(() => expect(olderSignal).toBeDefined());

    unmount();

    expect(olderSignal?.aborted).toBe(true);
    await expect(olderRequest).resolves.toBeUndefined();
  });

  it("preserves a loaded prefix when a canonical latest window overlaps its tail", async () => {
    vi.mocked(api.fetchWebuiThread)
      .mockResolvedValueOnce({
        schemaVersion: 3,
        has_pending_tool_calls: true,
        messages: [
          { id: "u2", role: "user", content: "middle question", createdAt: 2 },
          { id: "a2", role: "assistant", content: "middle answer", createdAt: 3 },
        ],
        page: {
          before_cursor: "cursor-middle",
          has_more_before: true,
          loaded_message_count: 2,
          user_message_offset: 1,
        },
      })
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: [
          { id: "u1", role: "user", content: "old question", createdAt: 0 },
          { id: "a1", role: "assistant", content: "old answer", createdAt: 1 },
        ],
        page: {
          before_cursor: null,
          has_more_before: false,
          loaded_message_count: 2,
          user_message_offset: 0,
        },
      })
      .mockResolvedValueOnce({
        schemaVersion: 3,
        has_pending_tool_calls: false,
        completed_turn_ids: ["turn-3"],
        messages: [
          { id: "a2-replayed", role: "assistant", content: "middle answer", createdAt: 3 },
          {
            id: "u3",
            role: "user",
            content: "latest question",
            turnId: "turn-3",
            createdAt: 4,
          },
          {
            id: "a3",
            role: "assistant",
            content: "latest answer",
            turnId: "turn-3",
            createdAt: 5,
          },
        ],
        page: {
          before_cursor: "cursor-shifted",
          has_more_before: true,
          loaded_message_count: 3,
          user_message_offset: 1,
        },
      });

    const { result } = renderHook(() => useSessionHistory("websocket:paged-refresh"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    await act(async () => {
      await result.current.loadOlder();
    });
    const loadedVersion = result.current.version;
    const loadedLineage = result.current.lineage;

    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.version).toBeGreaterThan(loadedVersion));

    expect(result.current.messages.map((message) => message.id)).toEqual([
      "u1",
      "a1",
      "u2",
      "a2-replayed",
      "u3",
      "a3",
    ]);
    expect(result.current.hasMoreBefore).toBe(false);
    expect(result.current.userMessageOffset).toBe(0);
    expect(result.current.hasPendingToolCalls).toBe(false);
    expect(result.current.completedTurnIds).toEqual(["turn-3"]);
    expect(result.current.continuity).toBe("overlap");
    expect(result.current.lineage).toBe(loadedLineage);
  });

  it("starts a new lineage when more than 160 new rows remove all latest-page overlap", async () => {
    const oldWindow = Array.from({ length: 160 }, (_, index) => ({
      id: `old-${index}`,
      role: index % 2 === 0 ? "user" as const : "assistant" as const,
      content: `old window row ${index}`,
      turnId: `old-turn-${Math.floor(index / 2)}`,
      createdAt: index,
    }));
    const newWindow = Array.from({ length: 160 }, (_, index) => ({
      id: `new-${index}`,
      role: index % 2 === 0 ? "user" as const : "assistant" as const,
      content: `new window row ${index}`,
      turnId: `new-turn-${Math.floor(index / 2)}`,
      createdAt: 1_000 + index,
    }));
    vi.mocked(api.fetchWebuiThread)
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: oldWindow,
        page: {
          before_cursor: "old-window-cursor",
          has_more_before: true,
        },
      })
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: newWindow,
        page: {
          before_cursor: "new-window-cursor",
          has_more_before: true,
        },
      });

    const { result } = renderHook(() => useSessionHistory("websocket:window-reset"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    const initialLineage = result.current.lineage;
    expect(result.current.messages[0]?.id).toBe("old-0");

    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.messages[0]?.id).toBe("new-0"));

    expect(result.current.messages).toHaveLength(160);
    expect(result.current.messages.at(-1)?.id).toBe("new-159");
    expect(result.current.continuity).toBe("reset");
    expect(result.current.lineage).toBeGreaterThan(initialLineage);
    expect(result.current.hasMoreBefore).toBe(true);
  });

  it("bridges a long completed turn back to the loaded window instead of resetting", async () => {
    // A single tool-heavy turn can fill the whole latest page, so its first
    // row is newer than anything already shown. The hook must read the gap
    // rather than discard the loaded older window.
    const longTurn = [
      { id: "u2", role: "user" as const, content: "long task", turnId: "turn-2", createdAt: 10 },
      ...Array.from({ length: 45 }, (_, index) => ({
        id: `a2-${index}`,
        role: "assistant" as const,
        content: `long task step ${index}`,
        turnId: "turn-2",
        createdAt: 11 + index,
      })),
    ];
    vi.mocked(api.fetchWebuiThread)
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: [
          { id: "u0", role: "user", content: "first question", turnId: "turn-0", createdAt: 0 },
          { id: "a0", role: "assistant", content: "first answer", turnId: "turn-0", createdAt: 1 },
          { id: "u1", role: "user", content: "second question", turnId: "turn-1", createdAt: 2 },
          { id: "a1", role: "assistant", content: "second answer", turnId: "turn-1", createdAt: 3 },
        ],
        page: {
          before_cursor: "cursor-loaded",
          has_more_before: true,
          user_message_offset: 3,
        },
      })
      .mockResolvedValueOnce({
        schemaVersion: 3,
        completed_turn_ids: ["turn-2"],
        messages: longTurn,
        page: {
          before_cursor: "cursor-long-turn",
          has_more_before: true,
          user_message_offset: 5,
        },
      })
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: [
          { id: "u1", role: "user", content: "second question", turnId: "turn-1", createdAt: 2 },
          { id: "a1", role: "assistant", content: "second answer", turnId: "turn-1", createdAt: 3 },
        ],
        page: {
          before_cursor: "cursor-gap",
          has_more_before: true,
          user_message_offset: 4,
        },
      });

    const { result } = renderHook(() => useSessionHistory("websocket:long-turn"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    const loadedLineage = result.current.lineage;
    const loadedVersion = result.current.version;

    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.version).toBeGreaterThan(loadedVersion));

    expect(api.fetchWebuiThread).toHaveBeenLastCalledWith(
      expect.any(String),
      "websocket:long-turn",
      expect.objectContaining({ direction: "before", before: "cursor-long-turn" }),
    );
    expect(result.current.messages.map((message) => message.id)).toEqual([
      "u0",
      "a0",
      "u1",
      "a1",
      ...longTurn.map((message) => message.id),
    ]);
    expect(result.current.continuity).toBe("overlap");
    expect(result.current.lineage).toBe(loadedLineage);
    expect(result.current.hasMoreBefore).toBe(true);
    expect(result.current.userMessageOffset).toBe(3);
    expect(result.current.completedTurnIds).toEqual(["turn-2"]);
  });

  it("uses the longest consecutive semantic overlap for legacy unstable replay metadata", async () => {
    vi.mocked(api.fetchWebuiThread)
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: [
          { id: "repeat-1-old", role: "user", content: "repeat", createdAt: 10 },
          { id: "answer-1-old", role: "assistant", content: "first answer", createdAt: 11 },
          { id: "repeat-2-old", role: "user", content: "repeat", createdAt: 12 },
          { id: "answer-2-old", role: "assistant", content: "second answer", createdAt: 13 },
        ],
        page: {
          before_cursor: "legacy-cursor",
          has_more_before: true,
        },
      })
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: [
          { id: "old-prefix", role: "user", content: "old prefix", createdAt: 1 },
        ],
        page: {
          before_cursor: null,
          has_more_before: false,
        },
      })
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: [
          { id: "repeat-2-new", role: "user", content: "repeat", createdAt: 9_012 },
          { id: "answer-2-new", role: "assistant", content: "second answer", createdAt: 9_013 },
          { id: "new-tail", role: "assistant", content: "new tail", createdAt: 9_014 },
        ],
        page: {
          before_cursor: "shifted-legacy-cursor",
          has_more_before: true,
        },
      });

    const { result } = renderHook(() => useSessionHistory("websocket:legacy-overlap"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    await act(async () => {
      await result.current.loadOlder();
    });
    const lineage = result.current.lineage;

    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.messages.at(-1)?.id).toBe("new-tail"));

    expect(result.current.messages.map((message) => message.id)).toEqual([
      "old-prefix",
      "repeat-1-old",
      "answer-1-old",
      "repeat-2-new",
      "answer-2-new",
      "new-tail",
    ]);
    expect(result.current.continuity).toBe("overlap");
    expect(result.current.lineage).toBe(lineage);
  });

  it("ignores an older-page response after a latest refresh resets its lineage", async () => {
    let resolveOlder:
      | ((value: Awaited<ReturnType<typeof api.fetchWebuiThread>>) => void)
      | null = null;
    vi.mocked(api.fetchWebuiThread)
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: [
          { id: "old-latest", role: "assistant", content: "old latest", createdAt: 10 },
        ],
        page: {
          before_cursor: "cursor-old-lineage",
          has_more_before: true,
        },
      })
      .mockImplementationOnce(() => new Promise((resolve) => {
        resolveOlder = resolve;
      }))
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: [
          { id: "new-latest", role: "assistant", content: "new latest", createdAt: 20 },
        ],
        page: {
          before_cursor: "cursor-new-lineage",
          has_more_before: true,
        },
      });

    const { result } = renderHook(() => useSessionHistory("websocket:paged-race"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    const oldLineage = result.current.lineage;
    let olderRequest: Promise<void> | undefined;
    act(() => {
      olderRequest = result.current.loadOlder();
    });
    await waitFor(() => expect(api.fetchWebuiThread).toHaveBeenCalledTimes(2));

    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.messages[0]?.id).toBe("new-latest"));
    expect(result.current.continuity).toBe("reset");
    expect(result.current.lineage).toBeGreaterThan(oldLineage);

    await act(async () => {
      resolveOlder?.({
        schemaVersion: 3,
        messages: [
          { id: "stale-prefix", role: "user", content: "stale prefix", createdAt: 1 },
        ],
        page: {
          before_cursor: null,
          has_more_before: false,
        },
      });
      await olderRequest;
    });

    expect(result.current.messages.map((message) => message.id)).toEqual(["new-latest"]);
    expect(result.current.hasMoreBefore).toBe(true);
  });

  it("preserves authoritative active state while prepending older history", async () => {
    vi.mocked(api.fetchWebuiThread)
      .mockResolvedValueOnce({
        schemaVersion: 3,
        has_pending_tool_calls: true,
        messages: [
          { id: "u2", role: "user", content: "current question", createdAt: 2 },
          { id: "a2", role: "assistant", content: "partial answer", createdAt: 3 },
        ],
        page: {
          before_cursor: "cursor-active",
          has_more_before: true,
          loaded_message_count: 2,
          user_message_offset: 1,
        },
      })
      .mockResolvedValueOnce({
        schemaVersion: 3,
        has_pending_tool_calls: false,
        messages: [
          { id: "u1", role: "user", content: "old question", createdAt: 0 },
          { id: "a1", role: "assistant", content: "old answer", createdAt: 1 },
        ],
        page: {
          before_cursor: null,
          has_more_before: false,
          loaded_message_count: 2,
          user_message_offset: 0,
        },
      });

    const { result } = renderHook(() => useSessionHistory("websocket:paged-active"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.hasPendingToolCalls).toBe(true);
    const latestVersion = result.current.version;

    await act(async () => {
      await result.current.loadOlder();
    });

    expect(result.current.hasPendingToolCalls).toBe(true);
    expect(result.current.version).toBe(latestVersion);
  });

  it("preserves authoritative completed state while prepending trace history", async () => {
    vi.mocked(api.fetchWebuiThread)
      .mockResolvedValueOnce({
        schemaVersion: 3,
        has_pending_tool_calls: false,
        messages: [
          {
            id: "t2",
            role: "tool",
            kind: "trace",
            content: "completed trace",
            traces: ["completed trace"],
            createdAt: 2,
          },
        ],
        page: {
          before_cursor: "cursor-complete",
          has_more_before: true,
          loaded_message_count: 1,
          user_message_offset: 1,
        },
      })
      .mockResolvedValueOnce({
        schemaVersion: 3,
        messages: [
          { id: "u1", role: "user", content: "old question", createdAt: 0 },
          { id: "a1", role: "assistant", content: "old answer", createdAt: 1 },
        ],
        page: {
          before_cursor: null,
          has_more_before: false,
          loaded_message_count: 2,
          user_message_offset: 0,
        },
      });

    const { result } = renderHook(() => useSessionHistory("websocket:paged-complete"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.hasPendingToolCalls).toBe(false);

    await act(async () => {
      await result.current.loadOlder();
    });

    expect(result.current.hasPendingToolCalls).toBe(false);
  });

  it("retains a recovery request and exposes a failed authoritative refresh", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValueOnce(folderAccessThreadFixture);
    const { result } = renderHook(() => useSessionHistory("websocket:chat-title"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.workspaceAccessRequest?.access_request_id)
      .toBe(folderAccessThreadFixture.workspace_access_request?.access_request_id));
    vi.mocked(api.fetchWebuiThreadControls).mockRejectedValueOnce(new Error("offline"));

    await act(async () => {
      result.current.markWorkspaceAccessRequestStale();
      await expect(result.current.refreshWorkspaceAccessRequest()).rejects.toThrow("offline");
    });

    expect(result.current.workspaceAccessRequest?.access_request_id)
      .toBe(folderAccessThreadFixture.workspace_access_request?.access_request_id);
    expect(result.current.workspaceAccessRequestLoading).toBe(false);
    expect(result.current.workspaceAccessRequestError).toBe(true);
  });

  it("does not request delegated children when the page has no child rows", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValueOnce(folderAccessThreadFixture);
    const { result } = renderHook(() => useSessionHistory("websocket:chat-title"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    // A conversation with no delegated activity has nothing to hydrate, so the
    // most expensive read in the gateway must not be issued at all.
    expect(api.fetchDelegatedChildren).not.toHaveBeenCalled();
    expect(result.current.delegatedChildren).toEqual([]);
    expect(result.current.delegatedChildrenLoading).toBe(false);
  });

  it("paints a previously loaded session from the renderer cache before the revisit fetch settles", async () => {
    const wrapper = wrap(fakeClient());
    vi.mocked(api.fetchWebuiThread).mockResolvedValueOnce(folderAccessThreadFixture);
    const first = renderHook(() => useSessionHistory("websocket:chat-revisit"), {
      wrapper,
    });
    await waitFor(() => expect(first.result.current.loading).toBe(false));
    const loadedIds = first.result.current.messages.map((message) => message.id);
    expect(loadedIds.length).toBeGreaterThan(0);
    first.unmount();

    // Hold the revisit request open: the cached window must render anyway, which
    // is the whole point of keeping the loaded page in the renderer.
    let resolveThread!: (value: unknown) => void;
    vi.mocked(api.fetchWebuiThread).mockReturnValueOnce(
      new Promise((resolve) => { resolveThread = resolve; }) as never,
    );
    const second = renderHook(() => useSessionHistory("websocket:chat-revisit"), {
      wrapper,
    });

    await waitFor(() => expect(second.result.current.messages.map((message) => message.id))
      .toEqual(loadedIds));
    resolveThread(null);
  });

  it("does not paint a cached page for a new authenticated client with the same session key", async () => {
    const key = "websocket:chat-title";
    vi.mocked(api.fetchWebuiThread).mockResolvedValueOnce(folderAccessThreadFixture);
    const first = renderHook(() => useSessionHistory(key), { wrapper: wrap(fakeClient(), "first") });
    await waitFor(() => expect(first.result.current.messages.length).toBeGreaterThan(0));
    first.unmount();

    vi.mocked(api.fetchWebuiThread).mockReturnValueOnce(new Promise(() => {}));
    const second = renderHook(() => useSessionHistory(key), { wrapper: wrap(fakeClient(), "second") });
    expect(api.fetchWebuiThread).toHaveBeenLastCalledWith("second", key, expect.any(Object));
    expect(second.result.current.messages).toEqual([]);
  });

  it("does not paint a cached page after its session has been deleted", async () => {
    const key = "websocket:chat-title";
    const wrapper = wrap(fakeClient());
    vi.mocked(api.fetchWebuiThread).mockResolvedValueOnce(folderAccessThreadFixture);
    const first = renderHook(() => useSessionHistory(key), { wrapper });
    await waitFor(() => expect(first.result.current.messages.length).toBeGreaterThan(0));
    first.unmount();

    vi.mocked(api.listSessions).mockResolvedValueOnce([]);
    vi.mocked(api.deleteSession).mockResolvedValueOnce({ deleted: true });
    const catalog = renderHook(useSessions, { wrapper });
    await act(async () => { await catalog.result.current.deleteChat(key); });

    vi.mocked(api.fetchWebuiThread).mockReturnValueOnce(new Promise(() => {}));
    const second = renderHook(() => useSessionHistory(key), { wrapper });
    expect(second.result.current.messages).toEqual([]);
  });

  it("keeps the settled window when a warm refresh loses transport", async () => {
    const key = "websocket:chat-title";
    vi.mocked(api.fetchWebuiThread)
      .mockResolvedValueOnce(folderAccessThreadFixture)
      .mockRejectedValueOnce(new TypeError("offline"));
    const { result } = renderHook(() => useSessionHistory(key), { wrapper: wrap(fakeClient()) });
    await waitFor(() => expect(result.current.messages.length).toBeGreaterThan(0));
    const settled = result.current.messages;

    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.error).toBe("offline"));
    expect(result.current.messages).toBe(settled);
    expect(result.current.loading).toBe(false);
    expect(result.current.historyAccessDenied).toBe(false);
  });

  it.each(["switch", "refusal"])("discards a late turn index after a history %s", async (change) => {
    const key = "websocket:chat-title";
    const otherKey = "websocket:other-chat";
    vi.mocked(api.fetchWebuiThread).mockResolvedValueOnce(folderAccessThreadFixture);
    const { result, rerender } = renderHook(
      ({ selected }) => useSessionHistory(selected),
      { initialProps: { selected: key }, wrapper: wrap(fakeClient()) },
    );
    await waitFor(() => expect(result.current.messages.length).toBeGreaterThan(0));

    let finishIndex!: () => void;
    vi.mocked(api.fetchSessionTurns).mockReturnValueOnce(new Promise((resolve) => {
      finishIndex = () => resolve({
        schemaVersion: 3,
        sessionKey: key,
        turns: [{ ordinal: 0, label: "Prompt from the old grant", created_at: null, cursor: "p0" }],
        total_turn_count: 1,
      });
    }));
    let indexRead!: ReturnType<typeof result.current.loadTurnIndex>;
    act(() => { indexRead = result.current.loadTurnIndex(); });

    if (change === "refusal") {
      vi.mocked(api.fetchWebuiThread).mockRejectedValueOnce(new api.ApiError(403, "refused"));
      act(() => result.current.refresh());
      await waitFor(() => expect(result.current.historyAccessDenied).toBe(true));
    } else {
      vi.mocked(api.fetchWebuiThread).mockResolvedValueOnce({
        ...folderAccessThreadFixture, sessionKey: otherKey,
      });
      rerender({ selected: otherKey });
      await waitFor(() => expect(result.current.loading).toBe(false));
    }
    await act(async () => { finishIndex(); await indexRead; });
    expect(result.current.turnIndex).toEqual([]);
  });

  it("commits the root page and permissions before delegated activity settles", async () => {
    const key = "websocket:chat-title";
    const permissions = {
      version: 1 as const,
      runtime_id: "a".repeat(32),
      revision: 4,
      mode: "restricted" as const,
      state: "active" as const,
      can_enable_full: true,
      full_access_unavailable_reason: null,
      task_access: null,
      retirement: null,
    };
    // Delegated children are only fetched when the page renders a child row,
    // so this case needs one to exercise "root commits before children settle".
    vi.mocked(api.fetchWebuiThread).mockResolvedValueOnce({
      ...folderAccessThreadFixture,
      workspace_permissions: permissions,
      stop_target: null,
      messages: [
        ...folderAccessThreadFixture.messages,
        {
          id: "delegated-child-settle",
          role: "assistant",
          content: "",
          createdAt: 1,
          kind: "delegated_child",
          delegatedChild: {
            parent_session_key: key,
            child_session_key: "delegated:settle-a",
            child_id: "settle-a",
            profile: "delegated",
            task_label: "Inspect task",
            task_label_truncated: false,
            state: "active",
            outcome: null,
            runtime_generation: 0,
            parent_run_id: "root-run",
            child_run_id: "child-run",
            parent_store_identity: "root-store",
            parent_incarnation: "root-incarnation",
            parent_generation: 0,
            root_key: key,
            root_store_identity: "root-store",
            root_incarnation: "root-incarnation",
            root_generation: 0,
            child_store_identity: "child-store-a",
            child_incarnation: "child-incarnation-a",
            child_generation: 0,
            run_sequence: 1,
            state_sequence: 1,
            control_epoch: 2,
            holds_capacity: true,
            can_stop: true,
            owned_work: true,
            pending_approval_id: null,
            blocked_run_id: null,
            result_disposition: null,
            result_summary: null,
            result_summary_truncated: false,
          },
        },
      ],
    });
    let finishChildren!: (value: Awaited<ReturnType<typeof api.fetchDelegatedChildren>>) => void;
    vi.mocked(api.fetchDelegatedChildren).mockReturnValueOnce(new Promise((resolve) => {
      finishChildren = resolve;
    }));

    const { result } = renderHook(() => useSessionHistory(key), { wrapper: wrap(fakeClient()) });
    await waitFor(() => expect(api.fetchDelegatedChildren).toHaveBeenCalledTimes(1));
    expect(result.current.messages).toEqual(folderAccessThreadFixture.messages);
    expect(result.current.loading).toBe(false);
    expect(result.current.workspaceAccessRequest).toEqual(folderAccessThreadFixture.workspace_access_request);
    expect(result.current.workspaceAccessRequestLoading).toBe(false);
    expect(result.current.workspacePermissions).toEqual(permissions);
    expect(result.current.workspacePermissionsLoading).toBe(false);
    expect(result.current.delegatedChildrenLoading).toBe(true);
    expect(result.current.stopTargetSnapshotAvailable).toBe(true);
    const version = result.current.version;

    act(() => result.current.updateWorkspacePermissions({ ...permissions, revision: 5 }));
    await act(async () => finishChildren(null));
    expect(result.current.delegatedChildrenLoading).toBe(false);
    expect(result.current.workspacePermissions).toEqual({ ...permissions, revision: 5 });
    expect(result.current.version).toBe(version);
  });

  it("does not revive an older request revision or clear its stale loading guard", async () => {
    vi.mocked(api.fetchWebuiThread).mockResolvedValueOnce(folderAccessThreadFixture);
    const { result } = renderHook(() => useSessionHistory("websocket:chat-title"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.workspaceAccessRequest).not.toBeNull());
    const cancelled = {
      ...folderAccessThreadFixture.workspace_access_request!,
      revision: 4,
      status: "cancelled" as const,
      can_continue: false,
    };
    act(() => result.current.updateWorkspaceAccessRequest(cancelled));
    act(() => result.current.markWorkspaceAccessRequestStale());
    act(() => result.current.updateWorkspaceAccessRequest({
      ...folderAccessThreadFixture.workspace_access_request!,
      revision: 3,
      status: "ready",
      can_continue: true,
    }));

    expect(result.current.workspaceAccessRequest).toEqual(cancelled);
    expect(result.current.workspaceAccessRequestLoading).toBe(true);
  });

  it("keeps confirmed access during foreground refresh without carrying it to another chat", async () => {
    const full = {
      version: 1 as const, runtime_id: "a".repeat(32), revision: 1,
      mode: "full" as const, state: "active" as const, can_enable_full: false,
      full_access_unavailable_reason: null, task_access: null, retirement: null,
    };
    const restricted = { ...full, revision: 2, mode: "restricted" as const, can_enable_full: true };
    const page = { schemaVersion: 1, sessionKey: "websocket:a", view: "history" as const, messages: [] };
    let release!: () => void;
    const pause = new Promise<void>((resolve) => { release = resolve; });
    vi.mocked(api.fetchWebuiThread)
      .mockResolvedValueOnce(page)
      .mockImplementationOnce(async () => { await pause; return page; })
      .mockResolvedValueOnce({ ...page, sessionKey: "websocket:b" });
    vi.mocked(api.fetchWebuiThreadControls)
      .mockResolvedValueOnce({ view: "controls", workspace_permissions: full })
      .mockImplementationOnce(async () => {
        await pause;
        return { view: "controls", workspace_permissions: restricted };
      })
      .mockReturnValueOnce(new Promise(() => {}));
    const { result, rerender } = renderHook((key) => useSessionHistory(key), {
      initialProps: page.sessionKey, wrapper: wrap(fakeClient()),
    });
    await waitFor(() => expect(result.current.workspacePermissions?.mode).toBe("full"));
    act(() => result.current.refresh());
    expect(result.current.workspacePermissions?.mode).toBe("full");
    expect(result.current.workspacePermissionsLoading).toBe(false);
    expect(result.current.workspacePermissionsError).toBe(false);
    release();
    await waitFor(() => expect(result.current.workspacePermissions?.mode).toBe("restricted"));
    rerender("websocket:b");
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.workspacePermissions).toBeNull();
  });

  it("keeps permission revisions monotonic within a runtime and rereads a changed runtime", async () => {
    const current = {
      version: 1 as const,
      runtime_id: "a".repeat(32),
      revision: 4,
      mode: "restricted" as const,
      state: "active" as const,
      can_enable_full: true,
      full_access_unavailable_reason: null,
      task_access: null,
      retirement: null,
    };
    const restarted = { ...current, runtime_id: "b".repeat(32), revision: 1 };
    vi.mocked(api.fetchWebuiThread).mockResolvedValueOnce({
      ...folderAccessThreadFixture,
      workspace_permissions: current,
    });
    const { result } = renderHook(() => useSessionHistory("websocket:chat-permissions"), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.workspacePermissions).toEqual(current));
    act(() => result.current.updateWorkspacePermissions({ ...current, revision: 3 }));
    expect(result.current.workspacePermissions).toEqual(current);

    vi.mocked(api.fetchWebuiThreadControls).mockResolvedValueOnce({
      workspace_permissions: restarted,
    });
    act(() => result.current.updateWorkspacePermissions(restarted));
    await waitFor(() => expect(result.current.workspacePermissions).toEqual(restarted));
    expect(api.fetchWebuiThread).toHaveBeenCalledTimes(1);
    expect(api.fetchWebuiThreadControls).toHaveBeenCalledWith(
      "tok",
      "websocket:chat-permissions",
    );
  });

  it("hydrates live controls and permissions when a newly created chat materializes after an initial 404", async () => {
    const client = fakeClient();
    const permissions = {
      version: 1 as const,
      runtime_id: "c".repeat(32),
      revision: 1,
      mode: "restricted" as const,
      state: "active" as const,
      can_enable_full: true,
      full_access_unavailable_reason: null,
      task_access: null,
      retirement: null,
    };
    vi.mocked(api.fetchWebuiThread).mockResolvedValueOnce(null);
    vi.mocked(api.fetchWebuiThreadControls).mockResolvedValueOnce({
      view: "controls",
      sessionKey: "websocket:fresh-chat",
      workspace_permissions: permissions,
      workspace_access_request: null,
    });

    const { result } = renderHook(() => useSessionHistory("websocket:fresh-chat"), {
      wrapper: wrap(client),
    });

    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.workspacePermissions).toBeNull();
    expect(api.fetchWebuiThreadControls).not.toHaveBeenCalled();

    act(() => {
      client.emitChat("fresh-chat", { event: "message_admitted", chat_id: "fresh-chat", turn_id: "t-1" });
      client.emitChat("fresh-chat", { event: "run_state", chat_id: "fresh-chat", run_state: null });
    });

    await waitFor(() => expect(result.current.workspacePermissions).toEqual(permissions));
    expect(result.current.workspacePermissionsLoading).toBe(false);
    expect(result.current.workspacePermissionsError).toBe(false);
    expect(result.current.separateControls).toBe(true);
    expect(api.fetchWebuiThreadControls).toHaveBeenCalledTimes(1);
    expect(api.fetchWebuiThreadControls).toHaveBeenCalledWith("tok", "websocket:fresh-chat", undefined);
  });

  it("hydrates live controls when a newly created chat materializes before its stale 404 history response settles", async () => {
    const client = fakeClient();
    const permissions = {
      version: 1 as const,
      runtime_id: "d".repeat(32),
      revision: 1,
      mode: "restricted" as const,
      state: "active" as const,
      can_enable_full: true,
      full_access_unavailable_reason: null,
      task_access: null,
      retirement: null,
    };
    let resolveHistory!: (value: Awaited<ReturnType<typeof api.fetchWebuiThread>>) => void;
    vi.mocked(api.fetchWebuiThread).mockReturnValueOnce(new Promise((resolve) => {
      resolveHistory = resolve;
    }));
    vi.mocked(api.fetchWebuiThreadControls).mockResolvedValueOnce({
      view: "controls",
      sessionKey: "websocket:fresh-race",
      workspace_permissions: permissions,
      workspace_access_request: null,
    });

    const { result } = renderHook(() => useSessionHistory("websocket:fresh-race"), {
      wrapper: wrap(client),
    });

    await waitFor(() => expect(api.fetchWebuiThread).toHaveBeenCalledTimes(1));
    act(() => {
      client.emitChat("fresh-race", { event: "message_admitted", chat_id: "fresh-race", turn_id: "t-1" });
    });
    await act(async () => {
      resolveHistory(null);
    });

    await waitFor(() => expect(result.current.workspacePermissions).toEqual(permissions));
    expect(result.current.workspacePermissionsLoading).toBe(false);
    expect(result.current.workspacePermissionsError).toBe(false);
    expect(api.fetchWebuiThreadControls).toHaveBeenCalledTimes(1);
  });

  it("keeps the session in the list when delete fails", async () => {
    vi.mocked(api.listSessions).mockResolvedValue([
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Alpha",
      },
    ]);
    vi.mocked(api.deleteSession).mockRejectedValue(new Error("boom"));

    const { result } = renderHook(() => useSessions(), {
      wrapper: wrap(fakeClient()),
    });

    await waitFor(() => expect(result.current.sessions).toHaveLength(1));

    await expect(
      act(async () => {
        await result.current.deleteChat("websocket:chat-a");
      }),
    ).rejects.toThrow("boom");

    expect(result.current.sessions.map((s) => s.key)).toEqual(["websocket:chat-a"]);
  });

  it("loads bounded prompt summary ranges on demand without eagerly draining the index", async () => {
    const key = "websocket:prompt-index";
    vi.mocked(api.fetchWebuiThread).mockResolvedValueOnce({
      schemaVersion: 3,
      view: "history",
      sessionKey: key,
      messages: [
        { id: "u120", promptId: "evt-120", role: "user", content: "Prompt 120", createdAt: 120 },
        { id: "a120", role: "assistant", content: "Reply 120", createdAt: 121 },
      ],
      page: {
        before_cursor: "b-119",
        has_more_before: true,
        has_more_after: false,
        total_turn_count: 120,
        total_prompt_count: 121,
        coverage: "indexed",
      },
    });
    vi.mocked(api.fetchSessionTurns)
      .mockResolvedValueOnce({
        schemaVersion: 3,
        sessionKey: key,
        turns: [{ ordinal: 119, label: "Prompt 120", created_at: 120, cursor: "c-119" }],
        prompts: [
          {
            prompt_id: "evt-119",
            turn_ordinal: 118,
            prompt_ordinal: 119,
            label: "Prompt 119",
            created_at: 119,
            locator: "loc-119",
          },
          {
            prompt_id: "evt-120",
            turn_ordinal: 119,
            prompt_ordinal: 120,
            label: "Prompt 120",
            created_at: 120,
            locator: "loc-120",
          },
        ],
        total_turn_count: 120,
        total_prompt_count: 121,
        page: { before_cursor: "idx-before-118", has_more_before: true, loaded_prompt_count: 2 },
      })
      .mockResolvedValueOnce({
        schemaVersion: 3,
        sessionKey: key,
        turns: [{ ordinal: 15, label: "Prompt 15", created_at: 15, cursor: "c-15" }],
        prompts: [
          {
            prompt_id: "evt-u-15",
            turn_ordinal: 15,
            prompt_ordinal: 15,
            label: "Prompt 15",
            created_at: 15,
            locator: "loc-u-15",
          },
          {
            prompt_id: "evt-steer-15",
            turn_ordinal: 15,
            prompt_ordinal: 16,
            label: "Steer 15",
            created_at: 16,
            locator: "loc-steer-15",
          },
        ],
        total_turn_count: 120,
        total_prompt_count: 121,
        page: { before_cursor: null, has_more_before: false, loaded_prompt_count: 2 },
      });

    const { result } = renderHook(() => useSessionHistory(key), {
      wrapper: wrap(fakeClient()),
    });
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.totalTurnCount).toBe(120);
    expect(result.current.totalPromptCount).toBe(121);

    await act(async () => {
      await result.current.loadTurnIndex();
    });
    expect(api.fetchSessionTurns).toHaveBeenCalledTimes(1);
    expect(result.current.promptIndexHasMoreBefore).toBe(true);
    expect(result.current.promptIndex.map((p) => p.prompt_id)).toEqual(["evt-119", "evt-120"]);

    await act(async () => {
      await result.current.loadMorePromptIndex();
    });
    expect(api.fetchSessionTurns).toHaveBeenCalledTimes(2);
    expect(result.current.promptIndexHasMoreBefore).toBe(false);
    expect(result.current.promptIndex.map((p) => p.prompt_id)).toEqual([
      "evt-u-15",
      "evt-steer-15",
      "evt-119",
      "evt-120",
    ]);
  });

  it("reveals an exact prompt, pages backward and forward without duplicates, and isolates tail refreshes", async () => {
    const key = "websocket:reveal-flow";
    const origin = {
      store_identity: "store-1",
      session_key: key,
      incarnation: "inc-1",
      generation: 0,
    };
    vi.mocked(api.fetchWebuiThread)
      // 1. Initial latest window
      .mockResolvedValueOnce({
        schemaVersion: 3,
        view: "history",
        sessionKey: key,
        source: origin,
        messages: [
          { id: "u99", promptId: "evt-99", role: "user", content: "Prompt 99", createdAt: 99 },
          { id: "a99", role: "assistant", content: "Reply 99", createdAt: 100 },
        ],
        page: {
          before_cursor: "b-98",
          after_cursor: null,
          has_more_before: true,
          has_more_after: false,
          total_turn_count: 100,
          total_prompt_count: 101,
        },
      })
      // 2. Reveal around Steer 15
      .mockResolvedValueOnce({
        schemaVersion: 3,
        view: "history",
        sessionKey: key,
        source: origin,
        messages: [
          { id: "u15", promptId: "evt-u-15", role: "user", content: "Prompt 15", createdAt: 15 },
          { id: "a15a", role: "assistant", content: "First reply", createdAt: 16 },
          { id: "u15b", promptId: "evt-steer-15", role: "user", content: "Steer 15", createdAt: 17 },
          { id: "a15b", role: "assistant", content: "After steer", createdAt: 18 },
        ],
        page: {
          before_cursor: "b-14",
          after_cursor: "a-16",
          has_more_before: true,
          has_more_after: true,
          target_prompt_id: "evt-steer-15",
        },
      })
      // 3. loadOlder from revealed window
      .mockResolvedValueOnce({
        schemaVersion: 3,
        view: "history",
        sessionKey: key,
        source: origin,
        messages: [
          { id: "u14", promptId: "evt-14", role: "user", content: "Prompt 14", createdAt: 14 },
        ],
        page: {
          before_cursor: "b-13",
          has_more_before: true,
          has_more_after: true,
        },
      })
      // 4. loadNewer from revealed window
      .mockResolvedValueOnce({
        schemaVersion: 3,
        view: "history",
        sessionKey: key,
        source: origin,
        messages: [
          { id: "u16", promptId: "evt-16", role: "user", content: "Prompt 16", createdAt: 19 },
        ],
        page: {
          after_cursor: "a-17",
          has_more_before: true,
          has_more_after: true,
        },
      })
      // 5. Background refresh while away from tail (same source origin)
      .mockResolvedValueOnce({
        schemaVersion: 3,
        view: "history",
        sessionKey: key,
        source: origin,
        active_turn_id: "turn-101",
        has_pending_tool_calls: true,
        messages: [
          { id: "u100", promptId: "evt-100", role: "user", content: "Prompt 100", createdAt: 200 },
        ],
        page: {
          before_cursor: "b-99",
          has_more_before: true,
          has_more_after: false,
          total_turn_count: 101,
          total_prompt_count: 102,
        },
      })
      // 6. Explicit goToLatest
      .mockResolvedValueOnce({
        schemaVersion: 3,
        view: "history",
        sessionKey: key,
        source: origin,
        messages: [
          { id: "u100", promptId: "evt-100", role: "user", content: "Prompt 100", createdAt: 200 },
          { id: "a100", role: "assistant", content: "Reply 100", createdAt: 201 },
        ],
        page: {
          before_cursor: "b-99",
          after_cursor: null,
          has_more_before: true,
          has_more_after: false,
          total_turn_count: 101,
          total_prompt_count: 102,
        },
      });

    const { result } = renderHook(() => useSessionHistory(key), {
      wrapper: wrap(fakeClient()),
    });
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.isAtTail).toBe(true);

    await act(async () => {
      const ok = await result.current.revealPrompt({
        promptId: "evt-steer-15",
        locator: "loc-steer-15",
      });
      expect(ok).toBe(true);
    });
    expect(result.current.isAtTail).toBe(false);
    expect(result.current.hasMoreBefore).toBe(true);
    expect(result.current.hasMoreAfter).toBe(true);
    expect(result.current.pendingReveal?.status).toBe("ready");
    expect(result.current.pendingReveal?.promptId).toBe("evt-steer-15");

    await act(async () => {
      await result.current.loadOlder();
      await result.current.loadNewer();
    });
    expect(result.current.messages.map((m) => m.id)).toEqual([
      "u14", "u15", "a15a", "u15b", "a15b", "u16",
    ]);

    // Background refresh must not clobber the detached historical window.
    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.tailActivityPending).toBe(true));
    expect(result.current.messages.map((m) => m.id)).toEqual([
      "u14", "u15", "a15a", "u15b", "a15b", "u16",
    ]);
    expect(result.current.isAtTail).toBe(false);
    expect(result.current.totalTurnCount).toBe(101);

    // Explicit goToLatest returns cleanly to the tail.
    await act(async () => {
      const ok = await result.current.goToLatest();
      expect(ok).toBe(true);
    });
    expect(result.current.isAtTail).toBe(true);
    expect(result.current.tailActivityPending).toBe(false);
    expect(result.current.messages.map((m) => m.id)).toEqual(["u100", "a100"]);
  });

  it("cancels a superseded reveal and leaves the current view intact on 409 stale cursor", async () => {
    const key = "websocket:reveal-race";
    vi.mocked(api.fetchWebuiThread).mockResolvedValueOnce({
      schemaVersion: 3,
      view: "history",
      sessionKey: key,
      messages: [
        { id: "u-current", promptId: "evt-current", role: "user", content: "Current prompt", createdAt: 10 },
      ],
      page: { has_more_before: true, has_more_after: false },
    });

    const { result } = renderHook(() => useSessionHistory(key), {
      wrapper: wrap(fakeClient()),
    });
    await waitFor(() => expect(result.current.loading).toBe(false));

    let resolveFirst!: (val: Awaited<ReturnType<typeof api.fetchWebuiThread>>) => void;
    vi.mocked(api.fetchWebuiThread)
      .mockReturnValueOnce(new Promise((resolve) => { resolveFirst = resolve; }))
      .mockResolvedValueOnce({
        schemaVersion: 3,
        view: "history",
        sessionKey: key,
        messages: [
          { id: "u-second", promptId: "evt-second", role: "user", content: "Second target", createdAt: 2 },
        ],
        page: { has_more_before: false, has_more_after: true, target_prompt_id: "evt-second" },
      });

    let firstPromise!: Promise<boolean>;
    let secondPromise!: Promise<boolean>;
    act(() => {
      firstPromise = result.current.revealPrompt({ promptId: "evt-first", locator: "loc-first" });
      secondPromise = result.current.revealPrompt({ promptId: "evt-second", locator: "loc-second" });
    });
    await act(async () => {
      expect(await secondPromise).toBe(true);
    });
    await act(async () => {
      resolveFirst({
        schemaVersion: 3,
        view: "history",
        sessionKey: key,
        messages: [
          { id: "u-first", promptId: "evt-first", role: "user", content: "First target", createdAt: 1 },
        ],
        page: { has_more_before: false, has_more_after: true, target_prompt_id: "evt-first" },
      });
      expect(await firstPromise).toBe(false);
    });
    expect(result.current.messages.map((m) => m.id)).toEqual(["u-second"]);
    expect(result.current.pendingReveal?.promptId).toBe("evt-second");

    // 409 stale_history_cursor must keep the current window in place.
    vi.mocked(api.fetchWebuiThread).mockRejectedValueOnce(
      new api.ApiError(409, "stale_history_cursor"),
    );
    await act(async () => {
      expect(await result.current.revealPrompt({ promptId: "evt-old", locator: "stale-loc" })).toBe(false);
    });
    expect(result.current.messages.map((m) => m.id)).toEqual(["u-second"]);
    expect(result.current.pendingReveal?.status).toBe("error");
    expect(result.current.pendingReveal?.errorCode).toBe("stale_history_cursor");
  });
});
