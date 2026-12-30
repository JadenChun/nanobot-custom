import { request } from "node:http";
import { connect as openSocket, Server } from "node:net";
import { afterEach, describe, expect, it, vi } from "vitest";
import WebSocket from "ws";
import { Bridge, tokenEquals } from "../src/main/browser/bridge";
import {
  type BridgeBackend,
  BrowserHostError,
  type DebuggerLike,
  type FrameOptions,
  type PageTarget,
  type ViewEvent,
  type ViewState,
} from "../src/main/browser/types";

const OWN = "OWN-PAGE";

class FakeDebugger implements DebuggerLike {
  readonly sent: { method: string; params: Record<string, unknown>; sessionId?: string }[] = [];
  readonly #listeners = new Set<(method: string, params: unknown, sessionId?: string) => void>();
  respond: (method: string, params: Record<string, unknown>) => unknown = () => ({});

  send(method: string, params: Record<string, unknown>, sessionId?: string): Promise<unknown> {
    this.sent.push({ method, params, ...(sessionId === undefined ? {} : { sessionId }) });
    try {
      return Promise.resolve(this.respond(method, params));
    } catch (error) {
      return Promise.reject(error);
    }
  }

  subscribe(listener: (method: string, params: unknown, sessionId?: string) => void): () => void {
    this.#listeners.add(listener);
    return () => void this.#listeners.delete(listener);
  }

  emit(method: string, params: unknown, sessionId?: string): void {
    for (const listener of this.#listeners) listener(method, params, sessionId);
  }

  get listenerCount(): number {
    return this.#listeners.size;
  }
}

class FakeBackend implements BridgeBackend {
  readonly debuggers = new Map<string, FakeDebugger>();
  readonly controlled = new Set<string>();
  readonly frameStarts: { viewId: string; options: FrameOptions; push: (jpeg: Uint8Array) => boolean; stopped: boolean }[] = [];
  readonly #views = new Map<string, ViewState & { token: string }>();
  readonly #listeners = new Set<(event: ViewEvent) => void>();
  #counter = 0;
  openFails: Error | null = null;

  async openView(sessionKey: string) {
    if (this.openFails) throw this.openFails;
    for (const [viewId, view] of this.#views) {
      if (view.session_key === sessionKey) return { viewId, pageToken: view.token };
    }
    const viewId = `v${++this.#counter}`;
    const token = `page-token-${viewId}-${"x".repeat(24)}`;
    const view = {
      view_id: viewId,
      session_key: sessionKey,
      url: "about:blank",
      title: "",
      loading: false,
      can_go_back: false,
      can_go_forward: false,
      user_control: false,
      crashed: false,
      last_used_at: 0,
      token,
    };
    this.#views.set(viewId, view);
    this.debuggers.set(viewId, new FakeDebugger());
    this.emit({ type: "view_opened", view: this.#state(view) });
    return { viewId, pageToken: token };
  }

  closeView(viewId: string): boolean {
    const view = this.#views.get(viewId);
    if (view === undefined) return false;
    this.#views.delete(viewId);
    this.emit({ type: "view_closed", view_id: viewId, session_key: view.session_key });
    return true;
  }

  setViewport(viewId: string): boolean {
    return this.#views.has(viewId) && !this.controlled.has(viewId);
  }

  async setUserControl(viewId: string, held: boolean): Promise<boolean> {
    if (!this.#views.has(viewId)) return false;
    if (held) this.controlled.add(viewId);
    else this.controlled.delete(viewId);
    return true;
  }

  #state({ token: _token, ...view }: ViewState & { token: string }): ViewState {
    return view;
  }

  getView(viewId: string): ViewState | undefined {
    const view = this.#views.get(viewId);
    return view && this.#state(view);
  }

  listViews(): ViewState[] {
    return [...this.#views.values()].map((view) => this.#state(view));
  }

  pageTokens() {
    return [...this.#views].map(([viewId, view]) => ({ viewId, token: view.token }));
  }

  pageTarget(viewId: string): PageTarget | undefined {
    const debuggerLike = this.debuggers.get(viewId);
    if (!this.#views.has(viewId) || debuggerLike === undefined) return undefined;
    return {
      ownTargetId: OWN,
      debugger: debuggerLike,
      urlAllowed: (url) => url.startsWith("https://"),
      isUserControlled: () => this.controlled.has(viewId),
    };
  }

  startFrames(viewId: string, options: FrameOptions, onFrame: (jpeg: Uint8Array) => boolean) {
    if (!this.#views.has(viewId)) return undefined;
    const start = { viewId, options, push: onFrame, stopped: false };
    this.frameStarts.push(start);
    return () => void (start.stopped = true);
  }

  subscribe(listener: (event: ViewEvent) => void): () => void {
    this.#listeners.add(listener);
    return () => void this.#listeners.delete(listener);
  }

  emit(event: ViewEvent): void {
    for (const listener of this.#listeners) listener(event);
  }

  view(viewId: string): ViewState & { token: string } {
    const view = this.#views.get(viewId);
    if (view === undefined) throw new Error("no view");
    return view;
  }
}

type Started = { bridge: Bridge; backend: FakeBackend; url: string; token: string };
const bridges: Bridge[] = [];
const sockets: WebSocket[] = [];

async function started(): Promise<Started> {
  const backend = new FakeBackend();
  const bridge = new Bridge(backend);
  bridges.push(bridge);
  const { url, token } = await bridge.start();
  return { bridge, backend, url, token };
}

afterEach(async () => {
  for (const socket of sockets.splice(0)) socket.terminate();
  await Promise.all(bridges.splice(0).map((bridge) => bridge.stop()));
});

type Reply = { status: number; body: string };

function http(
  base: string,
  method: string,
  path: string,
  options: { token?: string; headers?: Record<string, string>; body?: string } = {},
): Promise<Reply> {
  return new Promise((resolve, reject) => {
    const req = request(
      base + path,
      {
        method,
        headers: {
          ...(options.token === undefined ? {} : { authorization: `Bearer ${options.token}` }),
          ...options.headers,
        },
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (chunk: Buffer) => chunks.push(chunk));
        res.on("end", () => resolve({ status: res.statusCode ?? 0, body: Buffer.concat(chunks).toString() }));
      },
    );
    req.on("error", reject);
    req.end(options.body);
  });
}

const openView = async (s: Started, key = "session-a") => {
  const reply = await http(s.url, "POST", "/views", {
    token: s.token,
    body: JSON.stringify({ session_key: key }),
  });
  return { reply, json: JSON.parse(reply.body || "{}") as { view_id: string; ws_url: string } };
};

class Client {
  readonly socket: WebSocket;
  readonly #queue: string[] = [];
  readonly #waiters: ((text: string) => void)[] = [];
  closed: Promise<number>;

  constructor(socket: WebSocket) {
    this.socket = socket;
    sockets.push(socket);
    socket.on("message", (data) => {
      const text = data.toString();
      const waiter = this.#waiters.shift();
      if (waiter) waiter(text);
      else this.#queue.push(text);
    });
    this.closed = new Promise((resolve) => socket.on("close", (code) => resolve(code)));
  }

  next<T = Record<string, unknown>>(): Promise<T> {
    const text = this.#queue.shift();
    if (text !== undefined) return Promise.resolve(JSON.parse(text) as T);
    return new Promise((resolve) => this.#waiters.push((value) => resolve(JSON.parse(value) as T)));
  }

  send(message: unknown): void {
    this.socket.send(JSON.stringify(message));
  }

  async call(id: number, method: string, params: unknown = {}, sessionId?: string) {
    this.send({ id, method, params, ...(sessionId ? { sessionId } : {}) });
    for (;;) {
      const message = await this.next<{ id?: number }>();
      if (message.id === id) return message as { id: number; result?: unknown; error?: { code: number; message: string } };
    }
  }
}

function connect(url: string, headers: Record<string, string> = {}): Promise<Client | { status: number }> {
  return new Promise((resolve) => {
    const socket = new WebSocket(url, { headers });
    socket.on("open", () => resolve(new Client(socket)));
    socket.on("unexpected-response", (_req, res) => {
      resolve({ status: res.statusCode ?? 0 });
      socket.terminate();
    });
    socket.on("error", () => resolve({ status: 0 }));
  });
}

const connected = async (url: string, headers?: Record<string, string>): Promise<Client> => {
  const result = await connect(url, headers);
  if (!(result instanceof Client)) throw new Error(`refused with ${(result as { status: number }).status}`);
  return result;
};

const refusedWith = async (url: string, headers?: Record<string, string>): Promise<number> => {
  const result = await connect(url, headers);
  if (result instanceof Client) throw new Error("connected");
  return result.status;
};

describe("bridge: control routes", () => {
  it("creates_a_view_and_returns_a_page_socket_address", async () => {
    const s = await started();
    const { reply, json } = await openView(s);
    expect(reply.status).toBe(200);
    expect(json.view_id).toBe("v1");
    expect(json.ws_url).toBe(`ws://127.0.0.1:${s.bridge.port}/devtools/page/${s.backend.view("v1").token}`);
    expect((await openView(s)).json.view_id).toBe("v1");
    expect((await openView(s, "session-b")).json.view_id).toBe("v2");
  });

  it("names_known_failures_and_hides_the_rest", async () => {
    const s = await started();
    const answer = async (error: Error) => {
      s.backend.openFails = error;
      const { reply, json } = await openView(s);
      return [reply.status, json];
    };
    // The gateway reads 503 as "every view is busy".
    expect(await answer(new BrowserHostError("view_limit"))).toEqual([503, { error: "view_limit" }]);
    expect(await answer(new BrowserHostError("attach_failed"))).toEqual([502, { error: "attach_failed" }]);
    expect(await answer(new Error("secret /path"))).toEqual([500, { error: "internal_error" }]);
  });

  it("requires_the_host_token", async () => {
    const s = await started();
    const body = JSON.stringify({ session_key: "a" });
    expect((await http(s.url, "POST", "/views", { body })).status).toBe(401);
    expect((await http(s.url, "POST", "/views", { token: "wrong", body })).status).toBe(401);
    expect((await http(s.url, "POST", "/views", { token: `${s.token}x`, body })).status).toBe(401);
    expect(s.backend.listViews()).toEqual([]);
  });

  it("refuses_other_hosts_and_any_origin", async () => {
    const s = await started();
    const body = JSON.stringify({ session_key: "a" });
    const rebind = await http(s.url, "POST", "/views", { token: s.token, body, headers: { host: "evil.example" } });
    expect(rebind.status).toBe(403);
    const wrongPort = await http(s.url, "POST", "/views", { token: s.token, body, headers: { host: "127.0.0.1:1" } });
    expect(wrongPort.status).toBe(403);
    const page = await http(s.url, "POST", "/views", { token: s.token, body, headers: { origin: "https://evil.example" } });
    expect(page.status).toBe(403);
    expect(s.backend.listViews()).toEqual([]);
  });

  it("validates_the_request_body", async () => {
    const s = await started();
    const post = (body: string) => http(s.url, "POST", "/views", { token: s.token, body });
    expect((await post("not json")).status).toBe(400);
    expect((await post("{}")).status).toBe(400);
    expect((await post(JSON.stringify({ session_key: "" }))).status).toBe(400);
    expect((await post(JSON.stringify({ session_key: "bad\nkey" }))).status).toBe(400);
    expect((await post(JSON.stringify({ session_key: "x".repeat(257) }))).status).toBe(400);
    expect((await post(JSON.stringify({ session_key: "x".repeat(9000) }))).status).toBe(413);
    expect((await post(JSON.stringify({ session_key: "x".repeat(256) }))).status).toBe(200);
  });

  it("answers_404_for_everything_else_including_devtools_discovery", async () => {
    const s = await started();
    for (const path of ["/", "/json", "/json/version", "/json/list", "/json/new", "/devtools/browser/x", "//evil.example/views", "/views/"]) {
      expect((await http(s.url, "GET", path, { token: s.token })).status, path).toBe(404);
    }
    expect((await http(s.url, "GET", "/views", { token: s.token })).status).toBe(405);
  });

  it("reads_and_closes_a_view", async () => {
    const s = await started();
    const { json } = await openView(s);
    const read = await http(s.url, "GET", `/views/${json.view_id}`, { token: s.token });
    expect(JSON.parse(read.body)).toMatchObject({ view_id: "v1", session_key: "session-a" });
    expect(read.body).not.toContain("token");
    expect((await http(s.url, "GET", "/views/nope", { token: s.token })).status).toBe(404);
    expect((await http(s.url, "DELETE", `/views/${json.view_id}`, { token: s.token })).status).toBe(204);
    expect((await http(s.url, "DELETE", `/views/${json.view_id}`, { token: s.token })).status).toBe(404);
  });
});

describe("bridge: take over", () => {
  it("takes_a_view_for_the_user_and_hands_it_back", async () => {
    const s = await started();
    const { json } = await openView(s);
    const post = (body: string, path = `/views/${json.view_id}/control`, token: string | undefined = s.token) =>
      http(s.url, "POST", path, { token, body });
    expect((await post(JSON.stringify({ held: true }))).status).toBe(204);
    expect(s.backend.controlled.has(json.view_id)).toBe(true);
    expect((await post(JSON.stringify({ held: false }))).status).toBe(204);
    expect(s.backend.controlled.has(json.view_id)).toBe(false);
  });

  it("validates_authorizes_and_knows_its_views", async () => {
    const s = await started();
    const { json } = await openView(s);
    const path = `/views/${json.view_id}/control`;
    const post = (body: string, p = path, token: string | undefined = s.token) =>
      http(s.url, "POST", p, { token, body });
    expect((await http(s.url, "POST", path, { body: JSON.stringify({ held: true }) })).status).toBe(401);
    expect((await post(JSON.stringify({ held: true }), path, "wrong")).status).toBe(401);
    expect((await post("not json")).status).toBe(400);
    expect((await post("{}")).status).toBe(400);
    expect((await post(JSON.stringify({ held: "yes" }))).status).toBe(400);
    expect((await post(JSON.stringify({ held: true }), "/views/nope/control")).status).toBe(404);
    expect((await http(s.url, "GET", path, { token: s.token })).status).toBe(405);
    const origin = await http(s.url, "POST", path, {
      token: s.token, body: JSON.stringify({ held: true }), headers: { origin: "https://evil.example" },
    });
    expect(origin.status).toBe(403);
    expect(s.backend.controlled.size).toBe(0);
  });
});

describe("bridge: events", () => {
  it("sends_a_snapshot_then_each_event", async () => {
    const s = await started();
    await openView(s);
    const events = await connected(`ws://127.0.0.1:${s.bridge.port}/events`, { authorization: `Bearer ${s.token}` });
    expect(await events.next()).toMatchObject({ type: "snapshot", views: [{ view_id: "v1" }] });
    await openView(s, "session-b");
    expect(await events.next()).toMatchObject({ type: "view_opened", view: { view_id: "v2" } });
    s.backend.emit({ type: "download_blocked", view_id: "v1", url: "https://example.com/a.zip" });
    expect(await events.next()).toMatchObject({ type: "download_blocked" });
  });

  it("refuses_the_stream_without_the_host_token_or_with_an_origin", async () => {
    const s = await started();
    const url = `ws://127.0.0.1:${s.bridge.port}/events`;
    expect(await refusedWith(url)).toBe(401);
    expect(await refusedWith(url, { authorization: "Bearer nope" })).toBe(401);
    expect(await refusedWith(url, { authorization: `Bearer ${s.token}`, origin: "https://evil.example" })).toBe(403);
  });
});

describe("bridge: page socket", () => {
  async function page(s: Started, key = "session-a") {
    const { json } = await openView(s, key);
    return { url: json.ws_url, viewId: json.view_id, debug: s.backend.debuggers.get(json.view_id) as FakeDebugger };
  }

  it("refuses_a_wrong_token_an_origin_and_a_host_token", async () => {
    const s = await started();
    const { url } = await page(s);
    const base = `ws://127.0.0.1:${s.bridge.port}/devtools/page`;
    expect(await refusedWith(`${base}/${"y".repeat(40)}`)).toBe(403);
    expect(await refusedWith(`${base}/${s.token}`)).toBe(403);
    expect(await refusedWith(url, { origin: "https://evil.example" })).toBe(403);
    expect(await refusedWith(`ws://127.0.0.1:${s.bridge.port}/json/version`)).toBe(404);
    expect(await refusedWith(`ws://127.0.0.1:${s.bridge.port}/devtools/browser/x`)).toBe(404);
  });

  it("forwards_allowed_commands_and_answers_refused_ones_itself", async () => {
    const s = await started();
    const { url, debug } = await page(s);
    debug.respond = (method) => (method === "Runtime.evaluate" ? { result: { value: 4 } } : {});
    const client = await connected(url);

    expect(await client.call(1, "Runtime.evaluate", { expression: "2+2" })).toMatchObject({ id: 1, result: { result: { value: 4 } } });
    const refused = await client.call(2, "DOM.setFileInputFiles", { files: ["/etc/passwd"] });
    expect(refused.error?.code).toBe(-32601);
    const navigate = await client.call(3, "Page.navigate", { url: "file:///etc/passwd" });
    expect(navigate.error?.code).toBe(-32602);
    expect(debug.sent.map((entry) => entry.method)).toEqual(["Runtime.evaluate"]);
  });

  it("returns_debugger_failures_as_errors", async () => {
    const s = await started();
    const { url, debug } = await page(s);
    debug.respond = () => {
      throw new Error("Cannot find context");
    };
    const client = await connected(url);
    expect((await client.call(1, "Runtime.evaluate")).error).toEqual({ code: -32000, message: "Cannot find context" });
  });

  it("shows_only_the_views_own_target", async () => {
    const s = await started();
    const { url, debug } = await page(s);
    debug.respond = (method) =>
      method === "Target.getTargets"
        ? { targetInfos: [{ targetId: OWN, type: "page" }, { targetId: "CHAT", type: "page", title: "KOHAKU CHAT" }] }
        : {};
    const client = await connected(url);
    const reply = await client.call(1, "Target.getTargets");
    expect(reply.result).toEqual({ targetInfos: [{ targetId: OWN, type: "page" }] });
    expect((await client.call(2, "Target.attachToTarget", { targetId: "CHAT", flatten: true })).error?.code).toBe(-32602);
    debug.emit("Target.targetCreated", { targetInfo: { targetId: "CHAT", type: "page" } });
    debug.emit("Page.frameNavigated", { frame: { id: "f" } });
    expect(await client.next()).toMatchObject({ method: "Page.frameNavigated" });
  });

  it("lets_the_newest_connection_win_and_resets_the_debugger", async () => {
    const s = await started();
    const { url, debug } = await page(s);
    const first = await connected(url);
    await first.call(1, "Runtime.enable");
    await first.call(2, "Page.enable");
    await first.call(3, "Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: false, flatten: true });
    debug.emit("Target.attachedToTarget", { sessionId: "S1", targetInfo: { targetId: "CHILD", type: "iframe" } });
    await first.next();
    debug.sent.length = 0;

    const second = await connected(url);
    expect(await first.closed).toBeTypeOf("number");
    const methods = debug.sent.map((entry) => `${entry.method}${entry.sessionId ? "@" + entry.sessionId : ""}`);
    expect(methods).toEqual([
      "Target.detachFromTarget",
      "Runtime.disable",
      "Page.disable",
      "Target.setAutoAttach",
      "Target.setDiscoverTargets",
    ]);
    expect(debug.sent[0]?.params).toEqual({ sessionId: "S1" });
    expect(debug.listenerCount).toBe(1);

    // The new client does not see the old child session.
    const stale = await second.call(10, "Runtime.evaluate", {}, "S1");
    expect(stale.error?.code).toBe(-32001);
    expect((await second.call(11, "Runtime.evaluate")).result).toEqual({});
  });

  it("resets_the_debugger_after_an_ordinary_disconnect", async () => {
    const s = await started();
    const { url, debug } = await page(s);
    const first = await connected(url);
    await first.call(1, "Runtime.enable");
    await first.call(2, "Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: true, flatten: true });
    debug.emit("Target.attachedToTarget", { sessionId: "S1", targetInfo: { targetId: "CHILD", type: "worker" } });
    await first.next();
    debug.sent.length = 0;

    first.socket.close();
    await first.closed;
    for (let i = 0; i < 100 && debug.sent.length < 4; i++) await new Promise((r) => setTimeout(r, 10));
    expect(debug.sent.map((entry) => entry.method)).toEqual([
      "Target.detachFromTarget",
      "Runtime.disable",
      "Target.setAutoAttach",
      "Target.setDiscoverTargets",
    ]);
    expect(debug.listenerCount).toBe(0);
    expect((await (await connected(url)).call(3, "Runtime.evaluate")).result).toEqual({});
  });

  it("keeps_serving_after_a_client_leaves_while_it_waits_for_a_reset", async () => {
    const s = await started();
    const { url, debug } = await page(s);
    await connected(url);
    let release!: () => void;
    const held = new Promise<void>((resolve) => (release = resolve));
    debug.respond = (method) => (method === "Target.setAutoAttach" ? held : {});
    const { hostname, port, pathname, host } = new URL(url);
    const waiting = openSocket({ host: hostname, port: Number(port) });
    waiting.on("error", () => {});
    waiting.write(
      `GET ${pathname} HTTP/1.1\r\nHost: ${host}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n` +
        `Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: ${Buffer.alloc(16).toString("base64")}\r\n\r\n`,
    );
    for (let i = 0; i < 100 && debug.sent.length === 0; i++) await new Promise((r) => setTimeout(r, 10));
    // A reset, unlike an ordinary close, destroys the server's socket before its turn comes.
    waiting.resetAndDestroy();
    await new Promise((r) => setTimeout(r, 50));
    debug.respond = () => ({});
    release();
    expect((await (await connected(url)).call(1, "Runtime.evaluate")).result).toEqual({});
  });

  it("serves_two_quick_reconnects_in_order", async () => {
    const s = await started();
    const { url } = await page(s);
    const [a, b, c] = await Promise.all([connected(url), connected(url), connected(url)]);
    await Promise.all([a.closed, b.closed]);
    expect((await c.call(1, "Runtime.evaluate")).result).toEqual({});
  });

  it("keeps_serving_after_a_malformed_handshake", async () => {
    const s = await started();
    const { url } = await page(s);
    const bad = await new Promise<number>((resolve) => {
      const req = request(url.replace("ws://", "http://"), {
        headers: { connection: "Upgrade", upgrade: "websocket", "sec-websocket-version": "13" },
      });
      req.on("response", (res) => resolve(res.statusCode ?? 0));
      req.on("error", () => resolve(0));
      req.on("upgrade", () => resolve(101));
      req.end();
    });
    expect(bad).not.toBe(101);
    expect((await (await connected(url)).call(1, "Runtime.evaluate")).result).toEqual({});
  });

  it("ends_the_agent_connection_when_the_user_takes_over", async () => {
    const s = await started();
    const { url, viewId, debug } = await page(s);
    const client = await connected(url);
    await client.call(1, "Runtime.enable");
    s.backend.controlled.add(viewId);
    debug.sent.length = 0;
    await s.bridge.takeOver(viewId);
    expect(await client.closed).toBeTypeOf("number");
    expect(debug.sent.map((entry) => entry.method)).toContain("Runtime.disable");
    expect(debug.listenerCount).toBe(0);

    // The agent can reconnect while the user holds control, but every command is refused.
    const again = await connected(url);
    expect((await again.call(2, "Runtime.evaluate")).error).toMatchObject({ code: -32000, message: "user_has_control" });
    debug.emit("Page.frameNavigated", {});
    s.backend.controlled.delete(viewId);
    expect((await again.call(3, "Runtime.evaluate")).result).toEqual({});
  });

  it("answers_a_command_that_finishes_after_the_user_took_over_without_its_result", async () => {
    const s = await started();
    const { url, viewId, debug } = await page(s);
    let finish: (value: unknown) => void = () => {};
    debug.respond = (method) =>
      method === "Runtime.evaluate" ? new Promise((resolve) => (finish = resolve)) : {};
    const client = await connected(url);
    const pending = client.call(1, "Runtime.evaluate", { expression: "document.title" });
    await new Promise((resolve) => setTimeout(resolve, 30));
    s.backend.controlled.add(viewId);
    finish({ result: { value: "typed-password" } });
    const reply = await Promise.race([pending, client.closed.then(() => "closed")]);
    expect(JSON.stringify(reply)).not.toContain("typed-password");
  });

  it("closes_the_socket_when_the_view_closes_or_crashes", async () => {
    const s = await started();
    const { url, viewId, debug } = await page(s);
    const client = await connected(url);
    debug.sent.length = 0;
    s.backend.emit({ type: "crashed", view: s.backend.view(viewId) });
    expect(await client.closed).toBeTypeOf("number");
    expect(debug.sent).toEqual([]);

    const other = await page(s, "session-b");
    const second = await connected(other.url);
    s.backend.closeView(other.viewId);
    expect(await second.closed).toBeTypeOf("number");
    expect(await refusedWith(other.url)).toBe(403);
  });

  it("stops_serving_after_stop", async () => {
    const s = await started();
    const { url } = await page(s);
    const client = await connected(url);
    await s.bridge.stop();
    expect(await client.closed).toBeTypeOf("number");
  });
});

describe("bridge: frames", () => {
  type FrameClient = { socket: WebSocket; frames: Buffer[]; closed: Promise<number>; opened: Promise<void> };

  function frameClient(url: string, headers: Record<string, string> = {}): Promise<FrameClient | { status: number }> {
    return new Promise((resolve) => {
      const socket = new WebSocket(url, { headers });
      sockets.push(socket);
      const frames: Buffer[] = [];
      socket.on("message", (data, isBinary) => {
        if (isBinary) frames.push(data as Buffer);
      });
      const closed = new Promise<number>((done) => socket.on("close", (code) => done(code)));
      socket.on("open", () => resolve({ socket, frames, closed, opened: Promise.resolve() }));
      socket.on("unexpected-response", (_req, res) => {
        resolve({ status: res.statusCode ?? 0 });
        socket.terminate();
      });
      socket.on("error", () => resolve({ status: 0 }));
    });
  }

  const framesUrl = (s: Started, viewId: string, query = "") =>
    `ws://127.0.0.1:${s.bridge.port}/views/${viewId}/frames${query}`;
  const auth = (s: Started) => ({ authorization: `Bearer ${s.token}` });
  const until = async (check: () => boolean) => {
    for (let i = 0; i < 100 && !check(); i++) await new Promise((r) => setTimeout(r, 10));
    expect(check()).toBe(true);
  };

  async function streaming(s: Started, query = "") {
    const { json } = await openView(s);
    const result = await frameClient(framesUrl(s, json.view_id, query), auth(s));
    if (!("frames" in result)) throw new Error(`refused with ${result.status}`);
    await until(() => s.backend.frameStarts.length === 1);
    return { client: result, viewId: json.view_id, start: s.backend.frameStarts[0]! };
  }

  it("sends_the_pictures_the_host_produces_as_binary_messages", async () => {
    const s = await started();
    const { client, start } = await streaming(s);
    expect(start.options).toEqual({ maxEdge: 640, fps: 1.5 });
    start.push(new Uint8Array([1, 2, 3]));
    start.push(new Uint8Array([4, 5]));
    await until(() => client.frames.length === 2);
    expect([...client.frames[0]!]).toEqual([1, 2, 3]);
    expect([...client.frames[1]!]).toEqual([4, 5]);
  });

  it("passes_the_requested_size_and_rate_within_bounds", async () => {
    const s = await started();
    const { start } = await streaming(s, "?max_edge=320&fps=4");
    expect(start.options).toEqual({ maxEdge: 320, fps: 4 });
  });

  it("refuses_out_of_range_or_malformed_parameters", async () => {
    const s = await started();
    const { json } = await openView(s);
    for (const query of ["?max_edge=99", "?max_edge=5000", "?max_edge=1.5", "?fps=0", "?fps=99", "?fps=abc", "?fps=1e1"]) {
      const result = await frameClient(framesUrl(s, json.view_id, query), auth(s));
      expect(result, query).toEqual({ status: 400 });
    }
    expect(s.backend.frameStarts).toHaveLength(0);
  });

  it("needs_the_host_token_and_no_origin", async () => {
    const s = await started();
    const { json } = await openView(s);
    expect(await frameClient(framesUrl(s, json.view_id))).toEqual({ status: 401 });
    expect(await frameClient(framesUrl(s, json.view_id), { authorization: "Bearer nope" })).toEqual({ status: 401 });
    // The page token opens the agent's CDP socket only; it is not a host token.
    const pageToken = new URL(json.ws_url).pathname.split("/").pop() as string;
    expect(await frameClient(framesUrl(s, json.view_id), { authorization: `Bearer ${pageToken}` })).toEqual({ status: 401 });
    expect(await frameClient(framesUrl(s, json.view_id), { ...auth(s), origin: "https://evil.example" })).toEqual({ status: 403 });
    expect(s.backend.frameStarts).toHaveLength(0);
  });

  it("answers_404_for_an_unknown_view_and_for_other_shapes_of_the_path", async () => {
    const s = await started();
    expect(await frameClient(framesUrl(s, "v99"), auth(s))).toEqual({ status: 404 });
    expect(await frameClient(`ws://127.0.0.1:${s.bridge.port}/views/v1/frames/extra`, auth(s))).toEqual({ status: 404 });
    expect(await frameClient(`ws://127.0.0.1:${s.bridge.port}/views/frames`, auth(s))).toEqual({ status: 404 });
  });

  it("stops_capturing_when_the_gateway_disconnects", async () => {
    const s = await started();
    const { client, start } = await streaming(s);
    client.socket.close();
    await until(() => start.stopped);
  });

  it("ends_the_stream_when_the_view_closes_or_crashes", async () => {
    const s = await started();
    const closing = await streaming(s);
    s.backend.closeView(closing.viewId);
    expect(await closing.client.closed).toBe(1001);
    await until(() => closing.start.stopped);

    const other = await started();
    const crashing = await streaming(other);
    other.backend.emit({ type: "crashed", view: other.backend.view(crashing.viewId) });
    expect(await crashing.client.closed).toBe(1001);
    await until(() => crashing.start.stopped);
  });

  it("does_not_keep_a_capture_running_when_the_bridge_stops", async () => {
    const s = await started();
    const { start, client } = await streaming(s);
    await s.bridge.stop();
    await client.closed;
    await until(() => start.stopped);
  });

  it("ignores_what_the_gateway_sends", async () => {
    const s = await started();
    const { client, start } = await streaming(s);
    client.socket.send("hello");
    start.push(new Uint8Array([9]));
    await until(() => client.frames.length === 1);
  });
});

describe("bridge: start", () => {
  it("can_start_again_after_it_failed_to_listen", async () => {
    const bridge = new Bridge(new FakeBackend());
    bridges.push(bridge);
    const listen = vi.spyOn(Server.prototype, "listen").mockImplementationOnce(function (this: Server) {
      queueMicrotask(() => this.emit("error", new Error("EADDRNOTAVAIL")));
      return this;
    });
    try {
      await expect(bridge.start()).rejects.toThrow("EADDRNOTAVAIL");
      expect(bridge.port).toBe(0);
      const { url } = await bridge.start();
      expect(bridge.port).toBeGreaterThan(0);
      expect(url).toBe(`http://127.0.0.1:${bridge.port}`);
    } finally {
      listen.mockRestore();
    }
  });
});

describe("bridge: helpers", () => {
  it("compares_tokens_without_caring_about_length", () => {
    expect(tokenEquals("abc", "abc")).toBe(true);
    expect(tokenEquals("abc", "abd")).toBe(false);
    expect(tokenEquals("abc", "abcd")).toBe(false);
    expect(tokenEquals("", "x")).toBe(false);
  });
});
