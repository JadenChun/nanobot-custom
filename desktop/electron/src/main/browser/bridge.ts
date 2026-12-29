// The loopback endpoint the gateway and the agent-browser CLI talk to.
//
//   POST   /views                  {session_key} -> {view_id, ws_url}     host token
//   GET    /views/<id>             view state                             host token
//   DELETE /views/<id>             close the view                         host token
//   POST   /views/<id>/viewport    {width, height} preview size           host token
//   POST   /views/<id>/control     {held} take over or hand back          host token
//   WS     /events                 snapshot, then view events             host token
//   WS     /views/<id>/frames      JPEG pictures of one view (binary)     host token
//   WS     /devtools/page/<token>  one view's filtered CDP socket         page token
//
// Nothing else exists: every other path, `/json/*` included, is a 404. A web page must not be
// able to reach any of it, so upgrades need a loopback Host and no Origin header, and every
// secret is compared in constant time. No log line may contain a token.

import { createHash, randomBytes, timingSafeEqual } from "node:crypto";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { Duplex } from "node:stream";
import { WebSocketServer, type WebSocket } from "ws";
import { MAX_MESSAGE_BYTES } from "./cdp-filter";
import { PageSlot } from "./page-connection";
import { isLoopbackHost } from "./policy";
import { type BridgeBackend, BrowserHostError, validSessionKey, type ViewEvent } from "./types";

const MAX_BODY_BYTES = 4096;
const MAX_DRAIN_BYTES = 1024 * 1024;
const MAX_EVENT_BACKLOG = 1024 * 1024;
const PAGE_PATH = /^\/devtools\/page\/([A-Za-z0-9_-]{16,128})$/;
const VIEW_PATH = /^\/views\/([A-Za-z0-9_-]{1,64})$/;
const FRAMES_PATH = /^\/views\/([A-Za-z0-9_-]{1,64})\/frames$/;
const VIEWPORT_PATH = /^\/views\/([A-Za-z0-9_-]{1,64})\/viewport$/;
const CONTROL_PATH = /^\/views\/([A-Za-z0-9_-]{1,64})\/control$/;
/** A picture is dropped, not queued, while this much is still waiting to be sent. */
const MAX_FRAME_BACKLOG = 2 * 1024 * 1024;
const MAX_FRAME_SOCKETS = 16;
const FRAME_EDGE = { min: 160, max: 1280, fallback: 640 } as const;
const FRAME_FPS = { min: 0.2, max: 10, fallback: 1.5 } as const;

const digest = (value: string): Buffer => createHash("sha256").update(value).digest();

/** The request path, or "" when the target is not a plain absolute path (`//host/x`, `*`). */
function pathOf(req: IncomingMessage): string {
  const target = req.url ?? "";
  if (!target.startsWith("/") || target.startsWith("//")) return "";
  return URL.parse(target, "http://bridge")?.pathname ?? "";
}

/** Equal-length digests make the comparison constant-time whatever the input lengths. */
export function tokenEquals(a: string, b: string): boolean {
  return timingSafeEqual(digest(a), digest(b));
}

export function newToken(bytes = 32): string {
  return randomBytes(bytes).toString("hex");
}

export type BridgeAddress = { url: string; token: string };

export class Bridge {
  readonly #backend: BridgeBackend;
  readonly #hostToken = newToken();
  readonly #slots = new Map<string, PageSlot>();
  readonly #eventSockets = new Set<WebSocket>();
  readonly #frameSockets = new Map<WebSocket, string>();
  readonly #sockets = new WebSocketServer({ noServer: true, maxPayload: MAX_MESSAGE_BYTES });
  #server: Server | null = null;
  #starting: Promise<number> | null = null;
  #port = 0;
  #unsubscribe: (() => void) | null = null;

  constructor(backend: BridgeBackend) {
    this.#backend = backend;
  }

  /** The port, once started. Zero before then. */
  get port(): number {
    return this.#port;
  }

  /** Starts on first use and returns what the gateway needs to reach it. */
  async start(): Promise<BridgeAddress> {
    this.#starting ??= this.#listen().catch((error: unknown) => {
      this.#starting = null; // let the next call try again
      throw error;
    });
    const port = await this.#starting;
    return { url: `http://127.0.0.1:${port}`, token: this.#hostToken };
  }

  async #listen(): Promise<number> {
    const server = createServer((req, res) => void this.#request(req, res));
    server.on("upgrade", (req, socket, head) => void this.#upgrade(req, socket, head));
    server.on("clientError", (_error, socket) => socket.destroy());
    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", () => resolve());
    });
    const address = server.address();
    if (address === null || typeof address === "string") throw new Error("bridge has no port");
    this.#server = server;
    this.#port = address.port;
    this.#unsubscribe = this.#backend.subscribe((event) => this.#onEvent(event));
    return address.port;
  }

  async stop(): Promise<void> {
    this.#unsubscribe?.();
    this.#unsubscribe = null;
    for (const slot of this.#slots.values()) void slot.close();
    this.#slots.clear();
    for (const socket of this.#eventSockets) socket.terminate();
    this.#eventSockets.clear();
    for (const socket of this.#frameSockets.keys()) socket.terminate();
    this.#frameSockets.clear();
    const server = this.#server;
    this.#server = null;
    this.#starting = null;
    this.#port = 0;
    if (server) await new Promise<void>((resolve) => server.close(() => resolve()));
  }

  /** The user took control of a view: end the agent's connection and reset the debugger. */
  takeOver(viewId: string): Promise<void> {
    return this.#slots.get(viewId)?.takeOver() ?? Promise.resolve();
  }

  #onEvent(event: ViewEvent): void {
    if (event.type === "view_closed") {
      void this.#slots.get(event.view_id)?.close();
      this.#slots.delete(event.view_id);
      this.#endFrames(event.view_id);
    } else if (event.type === "crashed") {
      void this.#slots.get(event.view.view_id)?.close();
      this.#endFrames(event.view.view_id);
    }
    const text = JSON.stringify(event);
    for (const socket of this.#eventSockets) {
      if (socket.bufferedAmount > MAX_EVENT_BACKLOG) socket.terminate();
      else socket.send(text);
    }
  }

  #hostAllowed(header: string | undefined): boolean {
    if (header === undefined) return false;
    const url = URL.parse(`http://${header}`);
    return url !== null && isLoopbackHost(url.hostname) && Number(url.port || 80) === this.#port;
  }

  #authorized(req: IncomingMessage): boolean {
    const header = req.headers.authorization;
    if (typeof header !== "string" || !header.startsWith("Bearer ")) return false;
    return tokenEquals(header.slice("Bearer ".length), this.#hostToken);
  }

  #pageViewFor(token: string): string | undefined {
    let found: string | undefined;
    // Every entry is compared, so the time does not say which view matched.
    for (const entry of this.#backend.pageTokens()) {
      if (tokenEquals(entry.token, token)) found = entry.viewId;
    }
    return found;
  }

  // ---- HTTP

  async #request(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const reply = (status: number, body?: unknown): void => {
      res.writeHead(status, { "content-type": "application/json", "cache-control": "no-store" });
      res.end(body === undefined ? undefined : JSON.stringify(body));
    };
    try {
      const path = pathOf(req);
      const known = path === "/views" || VIEW_PATH.test(path) || CONTROL_PATH.test(path) || VIEWPORT_PATH.test(path);
      if (!known) return reply(404, { error: "not_found" });
      if (!this.#hostAllowed(req.headers.host) || req.headers.origin !== undefined) {
        return reply(403, { error: "forbidden" });
      }
      if (!this.#authorized(req)) return reply(401, { error: "unauthorized" });

      if (path === "/views") {
        if (req.method !== "POST") return reply(405, { error: "method_not_allowed" });
        const body = await readJson(req);
        if (!body.ok) return reply(body.status, { error: body.error });
        const key = (body.value as { session_key?: unknown } | null)?.session_key;
        if (!validSessionKey(key)) return reply(400, { error: "invalid_session_key" });
        const { viewId, pageToken } = await this.#backend.openView(key);
        return reply(200, {
          view_id: viewId,
          ws_url: `ws://127.0.0.1:${this.#port}/devtools/page/${pageToken}`,
        });
      }

      const viewport = VIEWPORT_PATH.exec(path)?.[1];
      if (viewport !== undefined) {
        if (req.method !== "POST") return reply(405, { error: "method_not_allowed" });
        const body = await readJson(req);
        if (!body.ok) return reply(body.status, { error: body.error });
        const { width, height } = (body.value ?? {}) as { width?: unknown; height?: unknown };
        const valid = (n: unknown): n is number =>
          typeof n === "number" && Number.isInteger(n) && n >= 1 && n <= 4096;
        if (!valid(width) || !valid(height)) return reply(400, { error: "invalid_viewport" });
        if (!this.#backend.getView(viewport)) return reply(404, { error: "not_found" });
        return this.#backend.setViewport(viewport, width, height)
          ? reply(204)
          : reply(409, { error: "viewport_unavailable" });
      }

      const controlled = CONTROL_PATH.exec(path)?.[1];
      if (controlled !== undefined) {
        if (req.method !== "POST") return reply(405, { error: "method_not_allowed" });
        const body = await readJson(req);
        if (!body.ok) return reply(body.status, { error: body.error });
        const held = (body.value as { held?: unknown } | null)?.held;
        if (typeof held !== "boolean") return reply(400, { error: "invalid_held" });
        return (await this.#backend.setUserControl(controlled, held))
          ? reply(204)
          : reply(404, { error: "not_found" });
      }

      const viewId = VIEW_PATH.exec(path)?.[1] ?? "";
      if (req.method === "GET") {
        const view = this.#backend.getView(viewId);
        return view ? reply(200, view) : reply(404, { error: "not_found" });
      }
      if (req.method === "DELETE") {
        return this.#backend.closeView(viewId) ? reply(204) : reply(404, { error: "not_found" });
      }
      return reply(405, { error: "method_not_allowed" });
    } catch (error) {
      // Only a known code: any other error message could carry a token or a path. The gateway
      // reads 503 as "every view is busy".
      if (!res.headersSent && error instanceof BrowserHostError) {
        reply(error.code === "view_limit" ? 503 : 502, { error: error.code });
      } else if (!res.headersSent) reply(500, { error: "internal_error" });
      else res.destroy();
    }
  }

  // ---- WebSocket

  #refuse(socket: Duplex, status: 400 | 401 | 403 | 404): void {
    const text = { 400: "Bad Request", 401: "Unauthorized", 403: "Forbidden", 404: "Not Found" }[status];
    socket.end(`HTTP/1.1 ${status} ${text}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n`);
  }

  async #upgrade(req: IncomingMessage, socket: Duplex, head: Buffer): Promise<void> {
    socket.on("error", () => {});
    try {
      const path = pathOf(req);
      const page = PAGE_PATH.exec(path);
      const frames = FRAMES_PATH.exec(path);
      if (path !== "/events" && page === null && frames === null) return this.#refuse(socket, 404);
      if (!this.#hostAllowed(req.headers.host) || req.headers.origin !== undefined) {
        return this.#refuse(socket, 403);
      }
      if (path === "/events") {
        if (!this.#authorized(req)) return this.#refuse(socket, 401);
        const ws = await this.#accept(req, socket, head);
        return this.#adoptEventSocket(ws);
      }

      if (frames !== null) {
        if (!this.#authorized(req)) return this.#refuse(socket, 401);
        return await this.#serveFrames(req, socket, head, frames[1] ?? "");
      }

      const viewId = this.#pageViewFor(page?.[1] ?? "");
      const target = viewId === undefined ? undefined : this.#backend.pageTarget(viewId);
      if (viewId === undefined || target === undefined) return this.#refuse(socket, 403);
      let slot = this.#slots.get(viewId);
      if (slot === undefined) {
        slot = new PageSlot(target);
        this.#slots.set(viewId, slot);
      }
      await slot.connect(() => this.#accept(req, socket, head));
    } catch {
      socket.destroy();
    }
  }

  #accept(req: IncomingMessage, socket: Duplex, head: Buffer): Promise<WebSocket> {
    // `ws` aborts a malformed handshake by closing the socket without calling back. Without the
    // rejection, that would leave the view's connection queue waiting forever.
    return new Promise((resolve, reject) => {
      // The client may have left while an earlier reset was running; its "close" has passed.
      if (socket.destroyed) return reject(new Error("upgrade aborted"));
      socket.once("close", () => reject(new Error("upgrade aborted")));
      this.#sockets.handleUpgrade(req, socket, head, resolve);
    });
  }

  async #serveFrames(req: IncomingMessage, socket: Duplex, head: Buffer, viewId: string): Promise<void> {
    const query = URL.parse(req.url ?? "", "http://bridge")?.searchParams;
    const maxEdge = boundedNumber(query?.get("max_edge"), FRAME_EDGE, true);
    const fps = boundedNumber(query?.get("fps"), FRAME_FPS, false);
    if (maxEdge === null || fps === null) return this.#refuse(socket, 400);
    if (this.#frameSockets.size >= MAX_FRAME_SOCKETS) return this.#refuse(socket, 403);
    // The socket is accepted first and the capture started after it: a refused upgrade must not
    // leave a capture running.
    if (this.#backend.getView(viewId) === undefined) return this.#refuse(socket, 404);
    const ws = await this.#accept(req, socket, head);
    const stop = this.#backend.startFrames(viewId, { maxEdge, fps }, (jpeg) => {
      if (ws.readyState !== ws.OPEN || ws.bufferedAmount > MAX_FRAME_BACKLOG) return false;
      ws.send(jpeg);
      return true;
    });
    if (stop === undefined) {
      ws.close(1011, "unavailable");
      return;
    }
    this.#frameSockets.set(ws, viewId);
    const end = (): void => {
      stop();
      this.#frameSockets.delete(ws);
    };
    ws.on("close", end);
    ws.on("error", end);
    // One way: anything the gateway sends is ignored.
    ws.on("message", () => {});
  }

  #endFrames(viewId: string): void {
    for (const [socket, id] of this.#frameSockets) {
      if (id === viewId) socket.close(1001, "view_gone");
    }
  }

  #adoptEventSocket(ws: WebSocket): void {
    this.#eventSockets.add(ws);
    const drop = (): void => void this.#eventSockets.delete(ws);
    ws.on("close", drop);
    ws.on("error", drop);
    // The events stream is one way. Anything the gateway sends is ignored.
    ws.on("message", () => {});
    ws.send(JSON.stringify({ type: "snapshot", views: this.#backend.listViews() }));
  }
}

/** A query value inside `range`, the fallback when absent, null when present but unusable. */
function boundedNumber(
  raw: string | null | undefined,
  range: { min: number; max: number; fallback: number },
  integer: boolean,
): number | null {
  if (raw === null || raw === undefined) return range.fallback;
  if (!/^\d{1,6}(\.\d{1,3})?$/.test(raw)) return null;
  const value = Number(raw);
  if (integer && !Number.isInteger(value)) return null;
  return value >= range.min && value <= range.max ? value : null;
}

type JsonBody = { ok: true; value: unknown } | { ok: false; status: number; error: string };

function readJson(req: IncomingMessage): Promise<JsonBody> {
  return new Promise((resolve) => {
    const chunks: Buffer[] = [];
    let size = 0;
    req.on("data", (chunk: Buffer) => {
      size += chunk.length;
      // Read past the limit so the 413 reaches a client that is still sending; give up on a flood.
      if (size > MAX_DRAIN_BYTES) req.destroy();
      else if (size <= MAX_BODY_BYTES) chunks.push(chunk);
    });
    req.on("end", () => {
      if (size > MAX_BODY_BYTES) return resolve({ ok: false, status: 413, error: "too_large" });
      try {
        resolve({ ok: true, value: JSON.parse(Buffer.concat(chunks).toString("utf8")) });
      } catch {
        resolve({ ok: false, status: 400, error: "invalid_json" });
      }
    });
    req.on("error", () => resolve({ ok: false, status: 400, error: "invalid_request" }));
  });
}
