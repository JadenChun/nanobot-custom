import { afterEach, describe, expect, it, vi } from "vitest";

import { createMobileRuntime, type MobileEvent, type MobileTransport } from "@/lib/mobile-runtime";
import { KohakuClient } from "@/lib/kohaku-client";

async function flushSocketWork(): Promise<void> {
  for (let index = 0; index < 40; index += 1) await Promise.resolve();
}

afterEach(() => vi.useRealTimers());

describe("KohakuClient with the actual mobile socket adapter", () => {
  it.each(["recover", "renew"] as const)("owns reconnect after %s and never replays an unacknowledged message", async (operation) => {
    vi.useFakeTimers();
    let listener: ((event: MobileEvent) => void) | null = null;
    let nextId = 0;
    let activeId = 0;
    let finishClose!: () => void;
    const nativeClose = new Promise<void>((resolve) => { finishClose = resolve; });
    const transport: MobileTransport = {
      start: vi.fn(async () => undefined),
      status: vi.fn(async () => ({})),
      http: vi.fn(async () => 1),
      cancel: vi.fn(async () => undefined),
      onEvent: vi.fn(async (callback) => {
        listener = callback;
        return () => { listener = null; };
      }),
      openLogin: vi.fn(async () => undefined),
      refresh: vi.fn(async () => true),
      wsOpen: vi.fn(async () => {
        if (activeId) throw new Error("single native socket still occupied");
        activeId = ++nextId;
        // The real native event pump may deliver ready before wsOpen returns.
        listener?.({ type: "ws_frame", ws_id: activeId,
          data_base64: btoa(JSON.stringify({ event: "ready", chat_id: "mobile-chat" })) });
        return activeId;
      }),
      wsSend: vi.fn(async () => undefined),
      wsClose: vi.fn(async (id) => {
        if (id === 1) await nativeClose;
        if (activeId === id) activeId = 0;
      }),
      wsPing: vi.fn(async () => false),
      stop: vi.fn(async () => undefined),
    };
    const runtime = createMobileRuntime(transport);
    const adapters: WebSocket[] = [];
    const client = new KohakuClient({
      url: "wss://host/mobile/v1/ws",
      maxBackoffMs: 50,
      socketFactory: (url) => {
        const socket = runtime.createWebSocket(url);
        adapters.push(socket);
        return socket;
      },
    });
    const statuses: string[] = [];
    client.onStatus((status) => statuses.push(status));
    try {
      client.connect();
      await flushSocketWork();
      expect(client.status).toBe("open");
      expect(client.defaultChatId).toBe("mobile-chat");
      client.onChat("mobile-chat", () => undefined);
      client.sendMessage("mobile-chat", "do not duplicate", undefined, { turnId: "mobile-attempt" });
      const generation = client.getRunGeneration("mobile-chat");
      const idleSnapshot = { observedTurnIds: [], hasPendingToolCalls: false, activeTurnId: null };
      const canSettleFromIdle = () => client.canReconcileCanonicalCompletion(
        "mobile-chat", generation, [], idleSnapshot,
      );
      // Read-only fixture inspection, not a new transport admission authority.
      const pendingAttempt = () => [...client["pendingMessageSends"].values()]
        .find(({ chatId, turnId }) => chatId === "mobile-chat" && turnId === "mobile-attempt");
      // No owner ACK was emitted: this is still sent, not accepted or unknown.
      expect(pendingAttempt()).toMatchObject({ state: "sent" });
      expect(canSettleFromIdle()).toBe(false);

      const maintenance = runtime[operation]();
      await flushSocketWork();
      expect(adapters[0].readyState).toBe(3);
      expect(client.status).toBe("reconnecting");
      expect(pendingAttempt()).toMatchObject({ state: "unknown" });
      // Idle/absent history alone cannot resolve the attempt's admission.
      expect(canSettleFromIdle()).toBe(false);
      expect(client.hasUnsettledRun("mobile-chat")).toBe(true);
      expect(adapters).toHaveLength(1);
      expect(transport.wsOpen).toHaveBeenCalledTimes(1);

      await vi.advanceTimersByTimeAsync(50);
      expect(adapters).toHaveLength(2);
      expect(client.status).toBe("connecting");
      expect(transport.wsOpen).toHaveBeenCalledTimes(1);
      finishClose();
      await maintenance;
      await flushSocketWork();
      expect(client.status).toBe("open");
      expect(statuses).toEqual(["idle", "connecting", "open", "reconnecting", "connecting", "open"]);
      expect(transport.wsClose).toHaveBeenCalledTimes(1);
      expect(transport.wsClose).toHaveBeenCalledWith(1);
      expect(transport.wsOpen).toHaveBeenCalledTimes(2);
      expect(pendingAttempt()).toMatchObject({ state: "unknown" });
      expect(canSettleFromIdle()).toBe(false);
      expect(client.hasUnsettledRun("mobile-chat")).toBe(true);

      const sends = vi.mocked(transport.wsSend).mock.calls.map(([id, bytes]) => ({
        id, frame: JSON.parse(new TextDecoder().decode(bytes)) as Record<string, unknown>,
      }));
      expect(sends.filter(({ id }) => id === 2)).toEqual([
        { id: 2, frame: { type: "attach", chat_id: "mobile-chat" } },
      ]);
      expect(sends.filter(({ frame }) => frame.type === "message")).toHaveLength(1);
      expect(sends.find(({ frame }) => frame.type === "message")).toMatchObject({
        id: 1, frame: { turn_id: "mobile-attempt", content: "do not duplicate" },
      });
    } finally {
      finishClose();
      client.close();
      runtime.dispose();
      await flushSocketWork();
    }
  });

  it("skips a duplicate refresh on handshake immediately after recover() or markAccessFresh()", async () => {
    let listener: ((event: MobileEvent) => void) | null = null;
    const transport: MobileTransport = {
      start: vi.fn(async () => undefined),
      status: vi.fn(async () => ({})),
      http: vi.fn(async () => {
        queueMicrotask(() => {
          listener?.({
            type: "http_response",
            request_id: 1,
            status: 200,
            headers: {},
            body_base64: btoa(JSON.stringify({ capabilities: {} })),
          });
        });
        return 1;
      }),
      cancel: vi.fn(async () => undefined),
      onEvent: vi.fn(async (callback) => {
        listener = callback;
        return () => { listener = null; };
      }),
      openLogin: vi.fn(async () => undefined),
      refresh: vi.fn(async () => true),
      wsOpen: vi.fn(async () => 1),
      wsSend: vi.fn(async () => undefined),
      wsClose: vi.fn(async () => undefined),
      wsPing: vi.fn(async () => false),
      stop: vi.fn(async () => undefined),
    };
    const runtime = createMobileRuntime(transport);
    try {
      const socket = runtime.createWebSocket("wss://host/mobile/v1/ws");
      await flushSocketWork();
      expect(socket.readyState).toBe(1);

      await runtime.recover();
      expect(transport.refresh).toHaveBeenCalledTimes(1);

      await runtime.handshake();
      expect(transport.refresh).toHaveBeenCalledTimes(1);

      runtime.markAccessFresh?.();
      await runtime.handshake();
      expect(transport.refresh).toHaveBeenCalledTimes(1);
    } finally {
      runtime.dispose();
    }
  });
});

describe("authenticated Android foreground recovery", () => {
  function gateway() {
    let listener: ((event: MobileEvent) => void) | undefined;
    let access = 0;
    let expires = 0;
    let id = 0;
    const sockets = new Map<number, number>();
    const delivered: string[] = [];
    const read = { operation: "mobile_read", method: "GET", path: "/mobile/v1/read" } as const;
    const valid = (token: number | undefined) => token === access && Date.now() < expires;
    const transport: MobileTransport = {
      start: async () => {}, status: async () => ({}), cancel: async () => {},
      openLogin: async () => {}, stop: async () => {},
      onEvent: async (callback) => {
        listener = callback;
        return () => { listener = undefined; };
      },
      refresh: async () => {
        access++;
        expires = Date.now() + 600_000;
        return true;
      },
      http: async ({ operation }) => {
        const request_id = ++id;
        const status = valid(access) ? 200 : 401;
        const body = operation === "mobile_handshake"
          ? { limits: { access_ttl_seconds: 600 } } : { sessions: [] };
        queueMicrotask(() => listener?.({ type: "http_response", request_id, status,
          body_base64: btoa(JSON.stringify(status === 200 ? body : {})) }));
        return request_id;
      },
      wsOpen: async () => {
        if (!valid(access)) throw new Error("Expired access");
        sockets.set(++id, access);
        return id;
      },
      wsClose: async (socket) => { sockets.delete(socket); },
      wsPing: async (socket) => sockets.has(socket),
      wsRefreshAuth: async (socket) => {
        if (!sockets.has(socket) || !valid(access)) return false;
        sockets.set(socket, access);
        return true;
      },
      wsSend: async (socket, bytes) => {
        const frame = JSON.parse(new TextDecoder().decode(bytes));
        if (valid(sockets.get(socket)) && frame.type === "message") delivered.push(frame.content);
      },
    };
    const runtime = createMobileRuntime(transport);
    const client = new KohakuClient({
      url: "wss://host/mobile/v1/ws", maxBackoffMs: 50,
      socketFactory: (url) => runtime.createWebSocket(url),
      onReauth: async () => { await runtime.handshake(); return "wss://host/mobile/v1/ws"; },
    });
    return { runtime, transport, client, delivered, read };
  }

  it.each(["resume", "concurrent reads", "send during recovery"])("restores chat after sleep with %s", async (scenario) => {
    vi.useFakeTimers();
    const { runtime, transport, client, delivered, read } = gateway();
    try {
      expect(await runtime.handshake()).toMatchObject({ limits: { access_ttl_seconds: 600 } });
      client.connect();
      await flushSocketWork();
      expect(client.status).toBe("open");
      if (scenario === "send during recovery") {
        client.sendMessage("chat", "A", undefined, { turnId: "a" });
        await flushSocketWork();
      }
      // Android suspends JavaScript timers while the access credential ages.
      vi.setSystemTime(Date.now() + 601_000);
      if (scenario === "concurrent reads") {
        const results = await Promise.all([runtime.request(read), runtime.request(read)]);
        for (const result of results) {
          expect(result.status).toBe(200);
          expect(JSON.parse(atob(result.bodyBase64))).toEqual({ sessions: [] });
        }
      } else if (scenario === "send during recovery") {
        let release!: () => void;
        const paused = new Promise<void>((resolve) => { release = resolve; });
        const refresh = transport.refresh;
        transport.refresh = async () => { await paused; return refresh(); };
        const recovery = runtime.recover();
        await flushSocketWork();
        client.sendMessage("chat", "B", undefined, { turnId: "b" });
        release();
        await recovery;
      } else {
        await runtime.recover();
      }
      await vi.advanceTimersByTimeAsync(100);
      expect(client.status).toBe("open");
      if (scenario !== "send during recovery") client.sendMessage("chat", "B", undefined, { turnId: "b" });
      await flushSocketWork();
      expect(delivered).toEqual(scenario === "send during recovery" ? ["A", "B"] : ["B"]);
      if (scenario === "resume") expect((await runtime.request(read)).status).toBe(200);
    } finally {
      client.close();
      runtime.dispose();
      await flushSocketWork();
    }
  });
});
