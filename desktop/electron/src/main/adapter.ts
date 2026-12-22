// The shell's side of the desktop protocol. The peer is kohaku/desktop/protocol.py and
// kohaku/desktop/adapter.py: newline-delimited JSON, one outstanding request at a time.
//
// There is no `Drop` here: whoever discards an adapter must call `shutdown()`.

import { spawn, type ChildProcess } from "node:child_process";
import { statSync } from "node:fs";
import { isAbsolute } from "node:path";
import type { Writable } from "node:stream";

export const MAX_FRAME_BYTES = 65_536;
export const BACKEND_VERSION = "0.3.0";
export const BACKEND_CAPABILITY = "managed-gateway-v1";
export const FOREGROUND_CONNECTION_HANDLE = "foreground-connection-v1";

const SHUTDOWN_GRACE_MS = 2_000;

/** `code` is always safe to show: either a local constant or a validated peer code. */
export class AdapterFailure extends Error {
  readonly code: string;

  constructor(code: string) {
    super(code);
    this.name = "AdapterFailure";
    this.code = code;
  }
}

export type HelloResult = {
  protocol_version: number;
  backend_version: string;
  python_executable: string;
  capabilities: string[];
  config_path: string;
  workspace: string;
};

export type LifecycleResult = {
  state: string;
  code: string;
  origin: string | null;
  handle: string | null;
};

export type BrowserHostAddress = { url: string; token: string; pid: number };

export type BootstrapResult = {
  origin: string;
  secret: string;
  ws_url: string;
};

/** `deadline` is in `performance.now()` milliseconds. */
export type PendingResponse = Readonly<{ id: number; deadline: number }>;

export type BeginFailure =
  | { kind: "before_dispatch"; failure: AdapterFailure }
  /** The request may have reached the peer; `pending` is still outstanding. */
  | { kind: "dispatch_uncertain"; pending: PendingResponse; failure: AdapterFailure };

export type Dispatch = { kind: "dispatched"; pending: PendingResponse } | BeginFailure;

export type AdapterChild = Pick<
  ChildProcess,
  "pid" | "stdin" | "stdout" | "stderr" | "exitCode" | "signalCode" | "kill" | "on" | "once"
>;

export type SpawnAdapterChild = (
  command: string,
  args: string[],
  options: {
    cwd: string;
    env: NodeJS.ProcessEnv;
    stdio: ["pipe", "pipe", "pipe"];
    detached?: boolean;
  },
) => AdapterChild;

export type PipeAdapterOptions = {
  spawnChild?: SpawnAdapterChild;
  platform?: NodeJS.Platform;
};

export class PipeAdapter {
  private readonly child: AdapterChild;
  private readonly interpreter: string;
  private readonly platform: NodeJS.Platform;
  private readonly exited: Promise<void>;
  private stdin: Writable | null;
  private requestId = 0;
  private outstanding: PendingResponse | null = null;
  private foregroundAttach = false;
  private browserHost = false;
  /** Frames and the single terminal failure, in arrival order. */
  private readonly inbox: Array<Buffer | AdapterFailure> = [];
  private inputEnded = false;
  private wake: (() => void) | null = null;
  private closing: Promise<void> | null = null;

  private constructor(child: AdapterChild, interpreter: string, platform: NodeJS.Platform) {
    this.child = child;
    this.interpreter = interpreter;
    this.platform = platform;
    this.stdin = child.stdin;
    this.exited = new Promise((resolve) => {
      child.once("exit", () => resolve());
    });
    // Write failures are reported through the write callback.
    child.stdin?.on("error", () => {});
    child.stderr?.on("error", () => {});
    child.stderr?.resume();
    this.readResponses();
  }

  static spawn(interpreter: string, options: PipeAdapterOptions = {}): PipeAdapter {
    if (!isAbsolute(interpreter) || !isFile(interpreter)) {
      throw new AdapterFailure("interpreter_invalid");
    }
    const env = { ...process.env };
    delete env.PYTHONPATH;
    const spawnChild: SpawnAdapterChild = options.spawnChild ?? spawn;
    let child: AdapterChild;
    try {
      child = spawnChild(interpreter, ["-I", "-m", "kohaku.desktop"], {
        cwd: "/",
        env,
        stdio: ["pipe", "pipe", "pipe"],
        // Its own process group, so that Ctrl+C in a terminal reaches only the app, which
        // still needs the adapter to stop the gateway. It exits when its input closes.
        detached: true,
      });
    } catch {
      throw new AdapterFailure("adapter_start_failed");
    }
    // A failed spawn also emits `error` later, which must not go unhandled.
    child.on("error", () => {});
    if (child.pid === undefined || !child.stdin || !child.stdout || !child.stderr) {
      // Never signal without a pid: after a failed spawn Node's `kill` can target pid 0,
      // which is the whole process group, this process included.
      if (child.pid !== undefined) child.kill("SIGKILL");
      throw new AdapterFailure("adapter_start_failed");
    }
    return new PipeAdapter(child, interpreter, options.platform ?? process.platform);
  }

  async prepareDefaultConfig(expected: string): Promise<void> {
    let response: unknown;
    try {
      response = await this.request("prepare_default_config", {}, 5_000);
    } catch (error) {
      if (error instanceof AdapterFailure && error.code === "operation_unsupported") {
        throw new AdapterFailure("default_config_backend_unsupported");
      }
      throw error;
    }
    const path = isObject(response) ? response.config_path : undefined;
    if (typeof path !== "string" || !samePath(path, expected)) {
      throw new AdapterFailure("config_invalid");
    }
  }

  async hello(configPath: string, workspace: string | null = null): Promise<HelloResult> {
    const params = { config_path: configPath, workspace };
    const value = parseHello(await this.request("hello", params, 5_000));
    if (value.protocol_version !== 1) throw new AdapterFailure("protocol_version_unsupported");
    if (value.backend_version !== BACKEND_VERSION) {
      throw new AdapterFailure("backend_version_unsupported");
    }
    if (value.python_executable !== this.interpreter) {
      throw new AdapterFailure("interpreter_mismatch");
    }
    if (
      !value.capabilities.includes(BACKEND_CAPABILITY) ||
      (this.platform === "darwin" && !value.capabilities.includes("darwin-identity-stop-v1"))
    ) {
      throw new AdapterFailure("backend_capability_unsupported");
    }
    if (!isAbsolute(value.config_path) || !isAbsolute(value.workspace)) {
      throw new AdapterFailure("protocol_invalid");
    }
    this.foregroundAttach = value.capabilities.includes("foreground-attach-v1");
    this.browserHost = value.capabilities.includes("browser-host-v1");
    return value;
  }

  async connectForeground(): Promise<LifecycleResult | null> {
    // Older adapters close the pipe on unknown operations.
    if (!this.foregroundAttach) return null;
    const result = await this.lifecycle("connect_foreground", {}, 3_000);
    if (
      result.state === "stopped" &&
      result.code === "gateway_external_offline" &&
      result.handle === null &&
      result.origin === null
    ) {
      return null;
    }
    if (
      result.state === "starting" &&
      result.code === "gateway_external_connecting" &&
      result.handle === FOREGROUND_CONNECTION_HANDLE
    ) {
      return result;
    }
    throw new AdapterFailure("protocol_invalid");
  }

  start(handle: string | null = null): Promise<LifecycleResult> {
    return this.lifecycle("start", handle === null ? {} : { handle }, 5_000);
  }

  async beginStart(): Promise<PendingResponse> {
    const dispatch = await this.dispatchStart();
    if (dispatch.kind !== "dispatched") throw dispatch.failure;
    return dispatch.pending;
  }

  dispatchStart(): Promise<Dispatch> {
    return this.dispatch("start", {}, performance.now() + 5_000);
  }

  dispatchStopUntil(handle: string, deadline: number): Promise<Dispatch> {
    return this.dispatch("stop", { handle }, deadline);
  }

  beginStatusUntil(handle: string, deadline: number): Promise<Dispatch> {
    return this.dispatch("status", { handle }, deadline);
  }

  /**
   * Non-blocking: null until the response has arrived. Does not enforce
   * `pending.deadline`; the caller compares it with `performance.now()`.
   */
  pollLifecycle(pending: PendingResponse): LifecycleResult | null {
    this.requireOutstanding(pending);
    const item = this.take();
    if (item === undefined) return null;
    if (item instanceof AdapterFailure) {
      this.outstanding = null;
      throw item;
    }
    return parseLifecycle(this.decodeResponse(pending.id, item));
  }

  status(handle: string): Promise<LifecycleResult> {
    return this.lifecycle("status", { handle }, 3_000);
  }

  /** Whether the backend can hand the in-app browser to the gateway. Known after `hello`. */
  get browserHostSupported(): boolean {
    return this.browserHost;
  }

  /** Publishes where the gateway finds the in-app browser. Older backends have no such op. */
  async publishBrowserHost(handle: string, host: BrowserHostAddress): Promise<void> {
    if (!this.browserHost) return;
    await this.request("browser_host", { handle, ...host }, 3_000);
  }

  async clearBrowserHost(handle: string): Promise<void> {
    if (!this.browserHost) return;
    await this.request("browser_host", { handle, clear: true }, 3_000);
  }

  async bootstrap(handle: string): Promise<BootstrapResult> {
    return parseBootstrap(await this.request("bootstrap", { handle }, 3_000));
  }

  stop(handle: string): Promise<LifecycleResult> {
    return this.lifecycle("stop", { handle }, 25_000);
  }

  /** Closes stdin, then kills the child if it has not exited within two seconds. */
  shutdown(): Promise<void> {
    this.closing ??= this.close();
    return this.closing;
  }

  private async close(): Promise<void> {
    this.stdin?.destroy();
    this.stdin = null;
    if (this.child.exitCode === null && this.child.signalCode === null) {
      const timer = setTimeout(() => this.child.kill("SIGKILL"), SHUTDOWN_GRACE_MS);
      await this.exited;
      clearTimeout(timer);
    }
    this.endInput("adapter_unavailable");
    this.child.stdout?.destroy();
    this.child.stderr?.destroy();
  }

  private async lifecycle(op: string, params: object, timeout: number): Promise<LifecycleResult> {
    return parseLifecycle(await this.request(op, params, timeout));
  }

  private async request(op: string, params: object, timeout: number): Promise<unknown> {
    const dispatch = await this.dispatch(op, params, performance.now() + timeout);
    if (dispatch.kind !== "dispatched") throw dispatch.failure;
    return this.waitRequest(dispatch.pending);
  }

  /** `outstanding` is set before the first await, so overlapping calls see `operation_busy`. */
  private async dispatch(op: string, params: object, deadline: number): Promise<Dispatch> {
    const refuse = (code: string): Dispatch => ({
      kind: "before_dispatch",
      failure: new AdapterFailure(code),
    });
    if (this.outstanding) return refuse("operation_busy");
    const id = ++this.requestId;
    const frame = Buffer.from(`${JSON.stringify({ v: 1, id, op, params })}\n`);
    if (frame.length > MAX_FRAME_BYTES) return refuse("protocol_invalid");
    if (!this.stdin) return refuse("adapter_unavailable");
    const pending: PendingResponse = { id, deadline };
    this.outstanding = pending;
    try {
      await writeDeadline(this.stdin, frame, deadline);
    } catch (error) {
      return { kind: "dispatch_uncertain", pending, failure: error as AdapterFailure };
    }
    return { kind: "dispatched", pending };
  }

  private async waitRequest(pending: PendingResponse): Promise<unknown> {
    this.requireOutstanding(pending);
    const remaining = pending.deadline - performance.now();
    if (remaining < 0) throw new AdapterFailure("adapter_timeout");
    let item = this.take();
    if (item === undefined) {
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, remaining);
        this.wake = () => {
          clearTimeout(timer);
          resolve();
        };
      });
      this.wake = null;
      item = this.take();
    }
    if (item === undefined) throw new AdapterFailure("adapter_timeout");
    if (item instanceof AdapterFailure) throw item;
    return this.decodeResponse(pending.id, item);
  }

  private requireOutstanding(pending: PendingResponse): void {
    if (this.outstanding?.id !== pending.id || this.outstanding.deadline !== pending.deadline) {
      throw new AdapterFailure("protocol_invalid");
    }
  }

  private take(): Buffer | AdapterFailure | undefined {
    const item = this.inbox.shift();
    if (item === undefined && this.inputEnded) return new AdapterFailure("adapter_unavailable");
    return item;
  }

  private decodeResponse(id: number, frame: Buffer): unknown {
    this.outstanding = null;
    const invalid = new AdapterFailure("protocol_invalid");
    let value: unknown;
    try {
      value = JSON.parse(new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(frame));
    } catch {
      throw invalid;
    }
    if (!hasOnly(value, ["v", "id", "ok", "result", "error"])) throw invalid;
    if (value.v !== 1 || value.id !== id || typeof value.ok !== "boolean") throw invalid;
    const result = value.result ?? null;
    const error = value.error ?? null;
    if (value.ok) {
      if (error !== null || result === null) throw invalid;
      return result;
    }
    if (result !== null || !hasOnly(error, ["code"])) throw invalid;
    if (typeof error.code !== "string" || !validErrorCode(error.code)) throw invalid;
    throw new AdapterFailure(error.code);
  }

  private readResponses(): void {
    const stdout = this.child.stdout;
    if (!stdout) return;
    const decoder = new FrameDecoder();
    stdout.on("data", (chunk: Buffer) => {
      if (this.inputEnded) return;
      const accepted = decoder.push(chunk, (frame) => this.deliver(frame));
      if (!accepted) {
        this.endInput("protocol_invalid");
        stdout.destroy();
      }
    });
    stdout.on("end", () => {
      this.endInput(decoder.partial ? "protocol_invalid" : "adapter_unavailable");
    });
    stdout.on("error", () => this.endInput("protocol_invalid"));
    stdout.on("close", () => this.endInput("adapter_unavailable"));
  }

  private deliver(item: Buffer | AdapterFailure): void {
    this.inbox.push(item);
    this.wake?.();
  }

  private endInput(code: string): void {
    if (this.inputEnded) return;
    this.deliver(new AdapterFailure(code));
    this.inputEnded = true;
  }
}

/** Splits stdout into newline-terminated frames of at most `MAX_FRAME_BYTES`. */
export class FrameDecoder {
  private chunks: Buffer[] = [];
  private length = 0;

  /** True when bytes of an unterminated frame are buffered. */
  get partial(): boolean {
    return this.length > 0;
  }

  /** Returns false when a frame exceeds the limit, after delivering the frames before it. */
  push(chunk: Buffer, onFrame: (frame: Buffer) => void): boolean {
    let start = 0;
    while (start < chunk.length) {
      const newline = chunk.indexOf(0x0a, start);
      const end = newline < 0 ? chunk.length : newline + 1;
      if (this.length + end - start > MAX_FRAME_BYTES) return false;
      this.chunks.push(chunk.subarray(start, end));
      this.length += end - start;
      start = end;
      if (newline >= 0) {
        const frame = Buffer.concat(this.chunks, this.length);
        this.chunks = [];
        this.length = 0;
        onFrame(frame);
      }
    }
    return true;
  }
}

/**
 * Writes all of `bytes` before `deadline` (`performance.now()` milliseconds). A write that
 * misses it destroys `input`, so the buffered remainder cannot reach the peer later.
 */
export function writeDeadline(input: Writable, bytes: Uint8Array, deadline: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const remaining = deadline - performance.now();
    if (remaining < 0) {
      reject(new AdapterFailure("adapter_timeout"));
      return;
    }
    if (!input.writable) {
      reject(new AdapterFailure("adapter_unavailable"));
      return;
    }
    const timer = setTimeout(() => {
      reject(new AdapterFailure("adapter_timeout"));
      input.destroy();
    }, remaining);
    input.write(bytes, (error) => {
      clearTimeout(timer);
      if (error) reject(new AdapterFailure("adapter_unavailable"));
      else resolve();
    });
  });
}

export function validErrorCode(value: string): boolean {
  return /^[a-z][a-z0-9_]{0,63}$/.test(value);
}

function isFile(path: string): boolean {
  try {
    return statSync(path).isFile();
  } catch {
    return false;
  }
}

/** Component equality like Rust's `Path`: ignores repeated and trailing separators and `.`. */
function samePath(left: string, right: string): boolean {
  const normal = (path: string) =>
    `${isAbsolute(path)}:${path
      .split("/")
      .filter((part) => part !== "" && part !== ".")
      .join("/")}`;
  return normal(left) === normal(right);
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasOnly(value: unknown, keys: readonly string[]): value is Record<string, unknown> {
  return isObject(value) && Object.keys(value).every((key) => keys.includes(key));
}

function parseHello(value: unknown): HelloResult {
  const keys = [
    "protocol_version",
    "backend_version",
    "python_executable",
    "capabilities",
    "config_path",
    "workspace",
  ];
  if (hasOnly(value, keys)) {
    const { protocol_version, backend_version, python_executable, capabilities } = value;
    const { config_path, workspace } = value;
    if (
      typeof protocol_version === "number" &&
      Number.isInteger(protocol_version) &&
      protocol_version >= 0 &&
      protocol_version <= 255 &&
      typeof backend_version === "string" &&
      typeof python_executable === "string" &&
      Array.isArray(capabilities) &&
      capabilities.every((item): item is string => typeof item === "string") &&
      typeof config_path === "string" &&
      typeof workspace === "string"
    ) {
      return {
        protocol_version,
        backend_version,
        python_executable,
        capabilities,
        config_path,
        workspace,
      };
    }
  }
  throw new AdapterFailure("protocol_invalid");
}

function parseLifecycle(value: unknown): LifecycleResult {
  if (hasOnly(value, ["state", "code", "origin", "handle"])) {
    const { state, code } = value;
    const origin = value.origin ?? null;
    const handle = value.handle ?? null;
    if (
      typeof state === "string" &&
      typeof code === "string" &&
      (origin === null || typeof origin === "string") &&
      (handle === null || typeof handle === "string")
    ) {
      return { state, code, origin, handle };
    }
  }
  throw new AdapterFailure("protocol_invalid");
}

function parseBootstrap(value: unknown): BootstrapResult {
  if (hasOnly(value, ["origin", "secret", "ws_url"])) {
    const { origin, secret, ws_url } = value;
    if (typeof origin === "string" && typeof secret === "string" && typeof ws_url === "string") {
      return { origin, secret, ws_url };
    }
  }
  throw new AdapterFailure("protocol_invalid");
}
