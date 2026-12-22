// One view's agent connection. The agent-browser daemon keeps its socket open between commands
// and reconnects to the same address, so the address is stable and the newest connection wins:
// the old socket is closed, the view's debugger state is reset, and only then does the new
// connection start. Without the reset the new client would inherit enabled domains and child
// sessions it knows nothing about.

import type { WebSocket } from "ws";
import { CdpFilter, ERROR_COMMAND_FAILED, ERROR_USER_CONTROL, MAX_MESSAGE_BYTES } from "./cdp-filter";
import type { PageTarget } from "./types";

const RESET_STEP_TIMEOUT = 2_000;
/** A client this far behind has stalled; ending it stops the queue from growing without bound. */
const MAX_CLIENT_BACKLOG = 64 * 1024 * 1024;

type Connection = {
  socket: WebSocket;
  filter: CdpFilter;
  /** Root-session domains the client enabled; a child session's are gone with its session. */
  enabled: Set<string>;
  unsubscribe: () => void;
};

function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T | undefined> {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(undefined), ms);
    promise.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      () => {
        clearTimeout(timer);
        resolve(undefined);
      },
    );
  });
}

export class PageSlot {
  readonly #target: PageTarget;
  #current: Connection | null = null;
  /** Connections, resets and take-overs run one at a time. */
  #queue: Promise<unknown> = Promise.resolve();

  constructor(target: PageTarget) {
    this.#target = target;
  }

  #enqueue<T>(task: () => Promise<T>): Promise<T> {
    const run = this.#queue.then(task, task);
    this.#queue = run.catch(() => {});
    return run;
  }

  /**
   * Replaces any current connection, then upgrades the new one. `accept` performs the WebSocket
   * upgrade; it runs after the reset, so the client sees nothing of its predecessor.
   */
  connect(accept: () => Promise<WebSocket>): Promise<void> {
    return this.#enqueue(async () => {
      await this.#teardown(true);
      this.#adopt(await accept());
    });
  }

  /** The user took control: end the agent's connection and clear what it left enabled. */
  takeOver(): Promise<void> {
    return this.#enqueue(() => this.#teardown(true));
  }

  /** The view is gone or crashed: nothing to reset. */
  close(): Promise<void> {
    return this.#enqueue(() => this.#teardown(false));
  }

  async #teardown(reset: boolean): Promise<void> {
    const old = this.#current;
    if (old === null) return;
    this.#current = null;
    old.unsubscribe();
    old.socket.terminate();
    if (!reset) return;
    const send = (method: string, params: Record<string, unknown>, sessionId?: string) =>
      withTimeout(this.#target.debugger.send(method, params, sessionId), RESET_STEP_TIMEOUT);
    for (const sessionId of old.filter.sessionIds) {
      await send("Target.detachFromTarget", { sessionId });
    }
    for (const domain of old.enabled) await send(`${domain}.disable`, {});
    await send("Target.setAutoAttach", { autoAttach: false, waitForDebuggerOnStart: false, flatten: true });
    await send("Target.setDiscoverTargets", { discover: false });
  }

  #adopt(socket: WebSocket): void {
    const filter = new CdpFilter({
      ownTargetId: this.#target.ownTargetId,
      urlAllowed: (url) => this.#target.urlAllowed(url),
      isUserControlled: () => this.#target.isUserControlled(),
    });
    const connection: Connection = {
      socket,
      filter,
      enabled: new Set(),
      unsubscribe: this.#target.debugger.subscribe((method, params, sessionId) => {
        const out = filter.event(method, params, sessionId);
        if (out !== null) this.#write(connection, out);
      }),
    };
    this.#current = connection;
    socket.on("message", (data, isBinary) => {
      if (isBinary) return;
      void this.#handle(connection, data.toString("utf8"));
    });
    const gone = (): void => {
      connection.unsubscribe();
      // An ordinary disconnect needs the same reset as a replacement: enabled domains and child
      // sessions (workers paused for the debugger among them) would otherwise outlive the client.
      void this.#enqueue(async () => {
        if (this.#current === connection) await this.#teardown(true);
      });
    };
    socket.on("close", gone);
    socket.on("error", gone);
  }

  #write(connection: Connection, text: string): void {
    // A replaced connection must not answer: its client is already gone.
    if (this.#current !== connection || connection.socket.readyState !== connection.socket.OPEN) return;
    if (connection.socket.bufferedAmount > MAX_CLIENT_BACKLOG) connection.socket.terminate();
    else connection.socket.send(text);
  }

  async #handle(connection: Connection, text: string): Promise<void> {
    if (text.length > MAX_MESSAGE_BYTES) return;
    const decision = connection.filter.inbound(text);
    if (decision.action === "drop") return;
    if (decision.action === "reply") {
      this.#write(connection, decision.response);
      return;
    }
    const { request } = decision;
    let outcome: { result: unknown } | { error: { code: number; message: string } };
    try {
      outcome = { result: await this.#target.debugger.send(request.method, request.params, request.sessionId) };
    } catch (error) {
      outcome = { error: { code: ERROR_COMMAND_FAILED, message: error instanceof Error ? error.message : "command failed" } };
    }
    if (!request.sessionId && "result" in outcome && request.method.endsWith(".enable")) {
      connection.enabled.add(request.method.slice(0, -".enable".length));
    }
    const response = connection.filter.response(request, outcome);
    if (response !== null) {
      this.#write(connection, response);
      return;
    }
    // The result is withheld (finished after the user took over, or named a foreign target). The
    // agent still gets an answer, so it does not wait on a command that will never complete.
    const control = this.#target.isUserControlled();
    const error = control
      ? { code: ERROR_USER_CONTROL, message: "user_has_control" }
      : { code: ERROR_COMMAND_FAILED, message: "result withheld" };
    this.#write(
      connection,
      JSON.stringify({ id: request.id, error, ...(request.sessionId ? { sessionId: request.sessionId } : {}) }),
    );
  }
}
