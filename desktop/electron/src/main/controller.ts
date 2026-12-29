// The controller, ported from the earlier Rust shell.
//
// Rust ran it on one worker thread fed by a channel. Here one async loop takes
// jobs from a queue, so adapter requests never overlap. As in Rust, `quit()` and the admission
// checks of the other operations run outside that loop and may happen between any two awaits.
//
// There is no `Drop`: every place Rust drops a `PipeAdapter` awaits `shutdown()` instead.
// Deadlines are in `now()` milliseconds, which must be the adapter's `performance.now()`
// clock outside tests.

import { existsSync, realpathSync, statSync } from "node:fs";
import {
  AdapterFailure,
  FOREGROUND_CONNECTION_HANDLE,
  PipeAdapter,
  type BootstrapResult,
  type LifecycleResult,
  type PendingResponse,
} from "./adapter";
import type { BackendSelection, DesktopController, Snapshot } from "./controller-api";
import type { GatewayOrigin } from "./navigation";
import * as preferencesFile from "./preferences";
import type { Preferences, Roots } from "./preferences";
import type { ShellHost } from "./shell-host";

/** Normal interval between lifecycle status polls of a known gateway. */
export const STATUS_POLL_INTERVAL = 1_000;
/** Faster interval while waiting for a newly started gateway to become ready. */
export const STARTING_STATUS_POLL_INTERVAL = 200;
/** Upper bound for the poll interval while status checks keep failing. */
export const STATUS_POLL_MAX_BACKOFF = 8_000;
/** Consecutive failed polls before an outage becomes user-visible. */
export const STATUS_FAILURE_THRESHOLD = 3;

/** How long `select` and `retry` wait for their reply. */
const OPERATION_TIMEOUT = 40_000;
/** How long `openChat` and `changeSelection` wait for their reply. */
const SHORT_OPERATION_TIMEOUT = 8_000;
const TICK = 100;
const QUIT_TIMEOUT = 25_000;
const STOP_TIMEOUT = 25_000;
const READINESS_TIMEOUT = 30_000;
const CHAT_LOAD_TIMEOUT = 5_000;

export type ControllerAdapter = Pick<
  PipeAdapter,
  | "prepareDefaultConfig"
  | "hello"
  | "connectForeground"
  | "dispatchStart"
  | "dispatchStopUntil"
  | "pollLifecycle"
  | "status"
  | "bootstrap"
  | "browserHostSupported"
  | "publishBrowserHost"
  | "clearBrowserHost"
  | "shutdown"
>;

/** Where the gateway finds this app's in-app browser. Starts it on first use. */
export type BrowserHostPublisher = {
  address(): Promise<{ url: string; token: string }>;
  /** The Electron main process id, which proves the host is alive. */
  pid: number;
};

/** The outcome of loading the saved selection, like Rust's `Result<Option<Preferences>, _>`. */
export type InitialSelection = { preferences: Preferences | null } | { error: string };

export type ControllerOptions = {
  host: ShellHost;
  gateway: Pick<GatewayOrigin, "allow" | "clear">;
  initial: InitialSelection;
  /** False when another desktop instance may own the backend. */
  instanceVerified?: boolean;
  platform?: NodeJS.Platform;
  roots?: Roots;
  spawnAdapter?: (interpreter: string) => ControllerAdapter;
  now?: () => number;
  /** Absent in tests and builds without the in-app browser. */
  browserHost?: BrowserHostPublisher;
};

/**
 * Separates a transient status miss from a real gateway outage.
 *
 * A single slow health probe, a timed-out adapter request, or an adapter process that the OS
 * throttled while the app was in the background is not evidence that the gateway stopped. Only
 * consecutive failures are published, and polling backs off while they continue so a real
 * outage is not hammered.
 */
export class StatusHealth {
  #consecutiveFailures = 0;

  reset(): void {
    this.#consecutiveFailures = 0;
  }

  /** Records one failed poll and reports whether the outage should be published. */
  recordFailure(): boolean {
    this.#consecutiveFailures += 1;
    return this.#consecutiveFailures >= STATUS_FAILURE_THRESHOLD;
  }

  pollInterval(): number {
    if (this.#consecutiveFailures === 0) return STATUS_POLL_INTERVAL;
    const exponent = Math.min(this.#consecutiveFailures - 1, 16);
    return Math.min(STATUS_POLL_INTERVAL * 2 ** exponent, STATUS_POLL_MAX_BACKOFF);
  }
}

/** 0 idle, 1 a start is admitted, 2 quit latched (final). */
export class AdmissionGate {
  #state: 0 | 1 | 2 = 0;

  get state(): number {
    return this.#state;
  }

  tryBegin(): boolean {
    if (this.#state !== 0) return false;
    this.#state = 1;
    return true;
  }

  latchQuit(): void {
    this.#state = 2;
  }

  releaseIfPending(): void {
    if (this.#state === 1) this.#state = 0;
  }
}

export function allowedState(state: string): Snapshot["state"] | null {
  return ["starting", "running", "unavailable", "stopped"].includes(state) ? state : null;
}

export function validCode(value: string): boolean {
  return /^[a-z][a-z0-9_]{0,63}$/.test(value);
}

export function validHandle(value: string): boolean {
  return value !== "" && Buffer.byteLength(value) <= 2048 && !/\p{Cc}/u.test(value);
}

export function isBoundLifecycle(result: LifecycleResult, originalHandle: string): boolean {
  return (
    validCode(result.code) &&
    allowedState(result.state) !== null &&
    result.handle === originalHandle
  );
}

/**
 * A well-formed "unavailable" answer about the gateway we already track is a candidate for
 * debouncing. Anything else (protocol errors, identity changes, confirmed stops) is applied
 * immediately.
 */
export function isTransientStatus(result: LifecycleResult, handle: string): boolean {
  return result.state === "unavailable" && isBoundLifecycle(result, handle);
}

export function capturedStartHandle(result: LifecycleResult): string | null {
  if (!validCode(result.code) || allowedState(result.state) === null) return null;
  return result.handle !== null && validHandle(result.handle) ? result.handle : null;
}

export function isStartConflict(result: LifecycleResult): boolean {
  return (
    result.state === "unavailable" &&
    result.handle === null &&
    [
      "gateway_identity_conflict",
      "gateway_listener_conflict",
      "gateway_selector_conflict",
    ].includes(result.code)
  );
}

export function managedStopHandle(handle: string | null): string | null {
  return handle === FOREGROUND_CONNECTION_HANDLE ? null : handle;
}

export function confirmsStopped(result: LifecycleResult, originalHandle: string): boolean {
  return result.state === "stopped" && isBoundLifecycle(result, originalHandle);
}

/** Throws `gateway_origin_mismatch` unless `value` is a bare `http` loopback origin. */
export function parseLoopbackOrigin(value: string): URL {
  const url = URL.parse(value);
  if (
    url === null ||
    url.protocol !== "http:" ||
    url.username !== "" ||
    url.password !== "" ||
    url.pathname !== "/" ||
    // `search` and `hash` are empty for a bare `?` or `#`, which are still rejected.
    /[?#]/.test(url.href) ||
    !isLoopbackHost(url.hostname)
  ) {
    throw "gateway_origin_mismatch";
  }
  return url;
}

// `hostname` is already normalized: lowercase, dotted-quad IPv4 and bracketed IPv6.
function isLoopbackHost(hostname: string): boolean {
  return hostname === "localhost" || hostname === "[::1]" || /^127(\.\d{1,3}){3}$/.test(hostname);
}

function normalizeSelection(value: Preferences, roots: Roots): Preferences {
  preferencesFile.validate(value);
  const normalized = { ...value };
  if (!preferencesFile.missingDefaultConfig(value.config_path, roots)) {
    const config = canonicalize(value.config_path, "config_invalid");
    if (!isFile(config)) throw "config_invalid";
    normalized.config_path = config;
  }
  if (value.workspace !== null && existsSync(value.workspace)) {
    normalized.workspace = canonicalize(value.workspace, "workspace_invalid");
  }
  return normalized;
}

function canonicalize(path: string, code: string): string {
  try {
    return realpathSync.native(path);
  } catch {
    throw code;
  }
}

function isFile(path: string): boolean {
  try {
    return statSync(path).isFile();
  } catch {
    return false;
  }
}

function samePreferences(left: Preferences, right: Preferences): boolean {
  return (
    left.config_path === right.config_path &&
    left.interpreter_path === right.interpreter_path &&
    left.workspace === right.workspace
  );
}

/** The string code of a failure. Anything unexpected is not shown to the page. */
function codeOf(error: unknown): string {
  if (error instanceof AdapterFailure) return error.code;
  return typeof error === "string" ? error : "desktop_unavailable";
}

const TRAY_LABELS: Record<string, string> = {
  setup: "Setup required",
  starting: "Starting",
  running: "Running",
  stopping: "Stopping",
  stopped: "Stopped",
};

type Reply = { resolve: (snapshot: Snapshot) => void; reject: (code: string) => void };

type SimpleKind = "retry" | "open_chat" | "change_selection";

type Job =
  | { kind: "select"; preferences: Preferences; reply: Reply }
  | { kind: SimpleKind; reply: Reply }
  | { kind: "quit"; deadline: number };

export class Controller implements DesktopController {
  private readonly host: ShellHost;
  private readonly gateway: Pick<GatewayOrigin, "allow" | "clear">;
  private readonly instanceVerified: boolean;
  private readonly platform: NodeJS.Platform;
  private readonly roots: Roots;
  private readonly spawnAdapter: (interpreter: string) => ControllerAdapter;
  private readonly now: () => number;
  private readonly browserHost: BrowserHostPublisher | null;
  /** The gateway handle the descriptor was published for, until it is cleared. */
  private publishedHandle: string | null = null;

  // Shared state: read and written both by callers and by the worker loop.
  private current: Snapshot;
  private readonly listeners = new Set<(snapshot: Snapshot) => void>();
  private readonly jobs: Job[] = [];
  private wake: (() => void) | null = null;
  private stopped = false;
  private busy = false;
  private quitRequested = false;
  private quitQueued = false;
  private windowIsOpen = true;
  private readonly lifecycleGate = new AdmissionGate();
  private readonly finished: Promise<void>;

  // Worker state.
  private preferences: Preferences | null = null;
  private adapter: ControllerAdapter | null = null;
  private handle: string | null = null;
  private origin: URL | null = null;
  private effectiveWorkspace: string | null = null;
  private pendingStart: PendingResponse | null = null;
  private admissionPending = false;
  private admissionUnknown = false;
  private readinessDeadline: number | null = null;
  private lastStatusPoll: number;
  private readonly statusHealth = new StatusHealth();
  private uncertainStop = false;
  private pendingStop: PendingResponse | null = null;
  private stopHandle: string | null = null;
  private quitDeadline: number | null = null;
  private quitUiExpired = false;
  private exitRequested = false;
  private loadChatWhenReady = true;
  private chatOrigin: URL | null = null;

  constructor(options: ControllerOptions) {
    this.host = options.host;
    this.gateway = options.gateway;
    this.instanceVerified = options.instanceVerified ?? true;
    this.platform = options.platform ?? process.platform;
    this.roots = options.roots ?? preferencesFile.defaultRoots();
    this.spawnAdapter = options.spawnAdapter ?? ((interpreter) => PipeAdapter.spawn(interpreter));
    this.now = options.now ?? (() => performance.now());
    this.browserHost = options.browserHost ?? null;
    this.current = this.emptySnapshot();
    this.lastStatusPoll = this.now();
    this.finished = this.run(options.initial);
  }

  snapshot(): Snapshot {
    return { ...this.current };
  }

  subscribe(listener: (snapshot: Snapshot) => void): () => void {
    this.listeners.add(listener);
    return () => void this.listeners.delete(listener);
  }

  async select(selection: BackendSelection): Promise<Snapshot> {
    if (!this.instanceVerified) throw "singleton_guard";
    if (this.quitRequested || this.current.selection_locked) throw "operation_busy";
    return this.reserveJob(
      (reply) => ({ kind: "select", preferences: { ...selection }, reply }),
      OPERATION_TIMEOUT,
    );
  }

  retry(): Promise<Snapshot> {
    return this.enqueueSimple("retry", OPERATION_TIMEOUT);
  }

  openChat(): Promise<Snapshot> {
    return this.enqueueSimple("open_chat", SHORT_OPERATION_TIMEOUT);
  }

  changeSelection(): Promise<Snapshot> {
    return this.enqueueSimple("change_selection", SHORT_OPERATION_TIMEOUT);
  }

  async quit(): Promise<Snapshot> {
    this.lifecycleGate.latchQuit();
    this.quitRequested = true;
    if (!this.quitQueued) {
      this.quitQueued = true;
      this.replaceSnapshot({
        ...this.current,
        state: "stopping",
        code: "gateway_stopping",
        selection_locked: true,
        retry_allowed: false,
      });
      this.send({ kind: "quit", deadline: this.now() + QUIT_TIMEOUT });
    }
    return this.snapshot();
  }

  setTrayAvailable(available: boolean): void {
    this.replaceSnapshot({ ...this.current, tray_available: available });
  }

  get trayAvailable(): boolean {
    return this.current.tray_available;
  }

  setWindowOpen(open: boolean): void {
    this.windowIsOpen = open;
  }

  get windowOpen(): boolean {
    return this.windowIsOpen;
  }

  setError(code: string): void {
    this.replaceSnapshot({ ...this.current, state: "unavailable", code });
  }

  /** Also needed once after the tray is created. */
  refreshTrayLabel(): void {
    const { state } = this.current;
    this.host.setTrayStatus(TRAY_LABELS[state] ?? "Unavailable", state === "running");
  }

  /** Stops the worker loop and its adapter without touching the gateway. */
  dispose(): Promise<void> {
    this.stopped = true;
    this.wake?.();
    return this.finished;
  }

  private async enqueueSimple(kind: SimpleKind, timeout: number): Promise<Snapshot> {
    if (!this.instanceVerified) throw "singleton_guard";
    if (this.quitRequested) {
      if (kind !== "retry" || !this.current.retry_allowed) throw "operation_busy";
    } else if (this.current.selection_locked && kind === "change_selection") {
      throw "operation_busy";
    }
    return this.reserveJob((reply) => ({ kind, reply }), timeout);
  }

  private reserveJob(job: (reply: Reply) => Job, timeout: number): Promise<Snapshot> {
    if (this.busy) throw "operation_busy";
    if (this.stopped) throw "desktop_unavailable";
    this.busy = true;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject("adapter_timeout"), timeout);
      this.send(
        job({
          resolve: (snapshot) => {
            clearTimeout(timer);
            resolve(snapshot);
          },
          reject: (code) => {
            clearTimeout(timer);
            reject(code);
          },
        }),
      );
    });
  }

  private send(job: Job): void {
    if (this.stopped) return;
    this.jobs.push(job);
    this.wake?.();
  }

  private async nextJob(): Promise<Job | undefined> {
    if (this.jobs.length === 0 && !this.stopped) {
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, TICK);
        this.wake = () => {
          clearTimeout(timer);
          resolve();
        };
      });
      this.wake = null;
    }
    return this.jobs.shift();
  }

  private async run(initial: InitialSelection): Promise<void> {
    await this.guard(() => this.startInitial(initial));
    while (!this.stopped) {
      const job = await this.nextJob();
      if (this.stopped) {
        if (job) this.jobs.unshift(job);
        break;
      }
      if (job && (await this.handleJob(job))) break;
      await this.guard(() => this.advance());
      if (this.exitRequested) break;
    }
    this.stopped = true;
    for (const job of this.jobs.splice(0)) {
      if (job.kind !== "quit") job.reply.reject("desktop_unavailable");
    }
    await this.guard(() => this.dropAdapter());
  }

  // An unexpected failure in one step must not end the loop. The error is not printed: it
  // could quote a path or the chat URL.
  private async guard(step: () => Promise<void>): Promise<void> {
    try {
      await step();
    } catch (error) {
      console.error(`kohaku-desktop: controller step failed: ${codeOf(error)}`);
    }
  }

  private async startInitial(initial: InitialSelection): Promise<void> {
    // Publishes the tray label for the starting state.
    this.refreshTrayLabel();
    if ("error" in initial) {
      this.setError(initial.error);
      return;
    }
    if (initial.preferences !== null) {
      if (this.instanceVerified) await this.startSelected(initial.preferences, false);
      else this.setError("singleton_guard");
      return;
    }
    if (!this.instanceVerified) return;
    const defaults = preferencesFile.setupDefaults(this.roots);
    if (defaults?.interpreter_path) {
      await this.startSelected(
        {
          config_path: defaults.config_path,
          interpreter_path: defaults.interpreter_path,
          workspace: null,
        },
        true,
      );
    }
  }

  /** Returns true when the loop should end. */
  private async handleJob(job: Job): Promise<boolean> {
    if (job.kind === "quit") {
      this.quitDeadline = job.deadline;
      await this.guard(() => this.advanceQuit());
      return this.exitRequested;
    }
    try {
      switch (job.kind) {
        case "select":
          if (this.quitRequested) throw "operation_busy";
          await this.selectAndStart(job.preferences);
          break;
        case "retry":
          if (this.quitRequested) await this.reconcileQuit();
          else await this.retryGateway();
          break;
        case "open_chat":
          await this.loadChat();
          this.host.revealWindow();
          break;
        case "change_selection":
          await this.changeCurrentSelection();
          break;
      }
      this.busy = false;
      job.reply.resolve(this.snapshot());
    } catch (error) {
      this.busy = false;
      job.reply.reject(codeOf(error));
    }
    return false;
  }

  private async selectAndStart(selection: Preferences): Promise<void> {
    if (this.isSelectionLocked()) throw "gateway_conflict";
    const preferences = normalizeSelection(selection, this.roots);
    if (this.preferences !== null && !samePreferences(this.preferences, preferences)) {
      await this.clearBrowserHost();
      this.returnToSetup();
      this.chatOrigin = null;
    }
    await this.dropAdapter();
    await this.startSelected(preferences, true);
    this.requireStartingOrRunning();
  }

  private requireStartingOrRunning(): void {
    const { state, code } = this.current;
    if (state !== "starting" && state !== "running") throw code;
  }

  private async startSelected(preferences: Preferences, persist: boolean): Promise<void> {
    if (!this.instanceVerified) {
      this.setError("singleton_guard");
      return;
    }
    if (
      this.quitRequested ||
      this.pendingStart !== null ||
      this.admissionUnknown ||
      this.handle !== null
    ) {
      this.publish("unavailable", "operation_busy");
      return;
    }
    this.preferences = { ...preferences };
    this.statusHealth.reset();
    this.markSelection(preferences, "starting", "gateway_starting");
    const fail = (error: unknown): void => {
      this.admissionPending = false;
      this.publish("unavailable", codeOf(error));
    };
    try {
      await this.ensureNewAdapter(preferences, persist);
    } catch (error) {
      // An adapter that already exists is kept.
      fail(error);
      return;
    }
    try {
      if (persist) preferencesFile.store(preferences, this.roots);
      // A failed attach is read-only, not an uncertain process start.
      if (await this.connectForeground()) return;
    } catch (error) {
      await this.dropAdapter();
      fail(error);
      return;
    }
    if (!this.lifecycleGate.tryBegin()) {
      await this.dropAdapter();
      this.admissionPending = false;
      this.publish("stopping", "gateway_stopping");
      return;
    }
    this.admissionPending = true;
    this.admissionUnknown = false;
    this.loadChatWhenReady = true;
    this.publish("starting", "gateway_starting");
    const dispatch = await this.requireAdapter().dispatchStart();
    switch (dispatch.kind) {
      case "dispatched":
        this.pendingStart = dispatch.pending;
        this.readinessDeadline = this.now() + READINESS_TIMEOUT;
        break;
      case "before_dispatch":
        this.admissionPending = false;
        this.lifecycleGate.releaseIfPending();
        this.publish("unavailable", dispatch.failure.code);
        break;
      case "dispatch_uncertain":
        this.pendingStart = dispatch.pending;
        this.admissionUnknown = true;
        this.admissionPending = false;
        this.publish("unavailable", "stop_unconfirmed");
        break;
    }
  }

  private async connectForeground(): Promise<boolean> {
    const result = await this.requireAdapter().connectForeground();
    if (result === null) return false;
    this.loadChatWhenReady = true;
    await this.applyLifecycle(result);
    return true;
  }

  private async ensureNewAdapter(
    preferences: Preferences,
    allowDefaultCreation: boolean,
  ): Promise<void> {
    let mode: number;
    try {
      const metadata = statSync(preferences.interpreter_path);
      if (!metadata.isFile()) throw "interpreter_invalid";
      mode = metadata.mode;
    } catch {
      throw "interpreter_invalid";
    }
    if ((mode & 0o111) === 0) throw "interpreter_invalid";
    const config = preferences.config_path;
    const createDefault =
      allowDefaultCreation && preferencesFile.missingDefaultConfig(config, this.roots);
    if (!createDefault && !isFile(config)) throw "config_invalid";
    const adapter = this.spawnAdapter(preferences.interpreter_path);
    let workspace: string;
    try {
      if (createDefault) await adapter.prepareDefaultConfig(config);
      const hello = await adapter.hello(config, preferences.workspace);
      if (hello.config_path !== canonicalize(config, "config_invalid")) throw "config_invalid";
      workspace = hello.workspace;
    } catch (error) {
      await adapter.shutdown();
      throw error;
    }
    this.effectiveWorkspace = workspace;
    const previous = this.adapter;
    this.adapter = adapter;
    await previous?.shutdown();
  }

  private async ensureAdapter(): Promise<void> {
    if (this.adapter !== null) return;
    if (this.preferences === null) throw "setup_required";
    await this.ensureNewAdapter(this.preferences, false);
  }

  private requireAdapter(): ControllerAdapter {
    if (this.adapter === null) throw "adapter_unavailable";
    return this.adapter;
  }

  private async dropAdapter(): Promise<void> {
    const adapter = this.adapter;
    this.adapter = null;
    await adapter?.shutdown();
  }

  /** A status request whose failure retires the adapter. */
  private async statusOrDrop(handle: string): Promise<LifecycleResult> {
    const adapter = this.requireAdapter();
    try {
      return await adapter.status(handle);
    } catch (error) {
      await this.dropAdapter();
      throw error;
    }
  }

  private async retryGateway(): Promise<void> {
    if (!this.instanceVerified) throw "singleton_guard";
    if (this.pendingStart !== null || this.admissionUnknown) throw "stop_unconfirmed";
    const preferences = this.preferences;
    if (preferences === null) throw "setup_required";
    if (this.uncertainStop) {
      const handle = this.handle;
      if (handle === null) throw "stop_unconfirmed";
      await this.ensureAdapter();
      const status = await this.statusOrDrop(handle);
      if (confirmsStopped(status, handle)) {
        this.handle = null;
        this.uncertainStop = false;
        this.lifecycleGate.releaseIfPending();
        this.publish("stopped", "gateway_stopped");
        return;
      }
      await this.applyLifecycle(status);
      if (this.uncertainStop) this.publish("unavailable", "stop_unconfirmed");
      return;
    }
    const handle = this.handle;
    if (handle !== null) {
      await this.ensureAdapter();
      const status = await this.requireAdapter().status(handle);
      if (status.state === "running") {
        // applyLifecycle reloads chat itself when leaving a non-running state; only an
        // already-running window needs an explicit load.
        const reloadPending = this.current.state !== "running";
        await this.applyLifecycle(status);
        if (!reloadPending && !this.chatWindowOnOrigin()) await this.loadChat();
        return;
      }
      if (status.state !== "stopped") {
        await this.applyLifecycle(status);
        return;
      }
      if (status.handle !== handle) {
        this.admissionUnknown = true;
        this.publish("unavailable", "gateway_identity_mismatch");
        throw "gateway_identity_mismatch";
      }
      this.handle = null;
      this.admissionUnknown = false;
      this.lifecycleGate.releaseIfPending();
    }
    await this.startSelected(preferences, false);
    this.requireStartingOrRunning();
  }

  private async reconcileQuit(): Promise<void> {
    if (this.pendingStart !== null || this.pendingStop !== null || this.admissionUnknown) {
      throw "stop_unconfirmed";
    }
    if (!this.uncertainStop) throw "operation_busy";
    const handle = this.handle;
    if (handle === null) throw "stop_unconfirmed";
    await this.ensureAdapter();
    const result = await this.statusOrDrop(handle);
    if (confirmsStopped(result, handle)) {
      this.handle = null;
      this.uncertainStop = false;
      this.publish("stopped", "gateway_stopped");
      await this.exitAfterQuit();
      return;
    }
    await this.applyLifecycle(result);
    this.uncertainStop = true;
    this.publish("unavailable", "stop_unconfirmed");
    throw "stop_unconfirmed";
  }

  private async loadChat(): Promise<void> {
    if (this.current.state !== "running") throw "gateway_unavailable";
    const handle = this.handle;
    if (handle === null) throw "gateway_identity_unavailable";
    // A transient status miss may have retired the adapter while the gateway itself kept
    // running; recreate it rather than failing.
    await this.ensureAdapter();
    let bootstrap: BootstrapResult;
    try {
      bootstrap = await this.requireAdapter().bootstrap(handle);
    } catch (error) {
      await this.dropAdapter();
      this.publish("unavailable", codeOf(error));
      throw error;
    }
    await this.loadBootstrappedChat(bootstrap);
  }

  private chatWindowOnOrigin(): boolean {
    return this.chatOrigin !== null && this.host.isOnOrigin(this.chatOrigin.origin);
  }

  // Gateway readiness can arrive after the user switches away or closes the window. Load the
  // page without changing that window's presentation.
  private async loadBootstrappedChat({ origin, secret, ws_url }: BootstrapResult): Promise<void> {
    if (this.quitRequested) throw "operation_busy";
    const expected = this.origin;
    if (
      expected === null ||
      secret === "" ||
      Buffer.byteLength(secret) > 4096 ||
      /\p{Cc}/u.test(secret)
    ) {
      throw "gateway_origin_mismatch";
    }
    const selected = parseLoopbackOrigin(origin);
    if (selected.origin !== expected.origin) throw "gateway_origin_mismatch";
    const ws = URL.parse(ws_url);
    if (
      ws === null ||
      ws.protocol !== "ws:" ||
      ws.hostname !== selected.hostname ||
      // Both schemes default to port 80, which `port` reports as empty.
      ws.port !== selected.port ||
      ws.username !== "" ||
      ws.password !== "" ||
      /[?#]/.test(ws.href)
    ) {
      throw "gateway_origin_mismatch";
    }
    if (this.chatOrigin?.origin === selected.origin && this.host.isOnOrigin(selected.origin)) {
      // A long outage can exhaust the page's WebSocket retries. Wake the existing client
      // without navigating or losing drafts.
      try {
        this.host.notifyGatewayReady();
      } catch {
        throw "chat_window_unavailable";
      }
      return;
    }
    // Form encoding, as `url::form_urlencoded::byte_serialize` does.
    const encoded = new URLSearchParams({ s: secret }).toString().slice(2);
    try {
      // Redirects during the load are checked too, so the origin is allowed first.
      this.gateway.allow(selected);
    } catch {
      throw "navigation_policy_install_failed";
    }
    try {
      await this.navigateToChat(`${selected.href}#/?bootstrapSecret=${encoded}`);
    } catch (error) {
      // Electron's error page keeps the failed URL, so a window on this origin may not hold
      // a chat page. The next attempt must load it again.
      this.chatOrigin = null;
      throw error;
    }
    this.chatOrigin = selected;
    this.publish("running", "gateway_ready");
    await this.publishBrowserHost();
  }

  /** True while the gateway knows where the in-app browser is. */
  get browserPublished(): boolean {
    return this.publishedHandle !== null;
  }

  /**
   * Tells the gateway where the in-app browser is. Best effort: without it the agent keeps its
   * own browser. A failed request leaves the pipe unusable, so that adapter is retired.
   */
  private async publishBrowserHost(): Promise<void> {
    const publisher = this.browserHost;
    const adapter = this.adapter;
    const handle = this.handle;
    if (publisher === null || adapter === null || handle === null) return;
    if (!adapter.browserHostSupported) return;
    if (this.publishedHandle !== handle) this.publishedHandle = null;
    let address: { url: string; token: string };
    try {
      address = await publisher.address();
    } catch {
      return; // the bridge could not listen; the adapter is fine
    }
    try {
      await adapter.publishBrowserHost(handle, { ...address, pid: publisher.pid });
      this.publishedHandle = handle;
    } catch {
      await this.dropAdapter();
    }
  }

  /** Removes the descriptor before the gateway changes or the app quits. Best effort. */
  private async clearBrowserHost(): Promise<void> {
    const adapter = this.adapter;
    const handle = this.publishedHandle;
    if (adapter === null || handle === null) return;
    this.publishedHandle = null;
    try {
      await adapter.clearBrowserHost(handle);
    } catch {
      await this.dropAdapter();
    }
  }

  /**
   * Each load settles exactly once. A load abandoned at its deadline stays pending in the host
   * until the next navigation aborts it, and that late failure must not clear the origin the
   * newer load was allowed. Loads run one at a time, so only a settled load can be stale.
   */
  private navigateToChat(url: string): Promise<void> {
    return new Promise((resolve, reject) => {
      let settled = false;
      const settle = (finish: () => void): void => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        finish();
      };
      const abandon = () => reject("chat_window_unavailable");
      const failed = () =>
        settle(() => {
          this.gateway.clear();
          abandon();
        });
      // The load may still finish, so the deadline leaves the origin allowed.
      const timer = setTimeout(() => settle(abandon), CHAT_LOAD_TIMEOUT);
      try {
        this.host.loadChat(url).then(() => settle(resolve), failed);
      } catch {
        failed();
      }
    });
  }

  private returnToSetup(): void {
    this.gateway.clear();
    this.host.returnToSetup();
  }

  private async applyLifecycle(result: LifecycleResult): Promise<void> {
    if (!validCode(result.code)) {
      this.publish("unavailable", "protocol_invalid");
      return;
    }
    const state = allowedState(result.state);
    if (state === null) {
      this.publish("unavailable", "protocol_invalid");
      return;
    }
    if (result.handle !== null) {
      if (!validHandle(result.handle)) {
        this.publish("unavailable", "protocol_invalid");
        return;
      }
      if (this.handle !== null && this.handle !== result.handle) {
        this.admissionUnknown = true;
        this.publish("unavailable", "gateway_identity_mismatch");
        return;
      }
      this.handle = result.handle;
    } else if (this.handle !== null || state !== "stopped") {
      this.publish("unavailable", "gateway_identity_unavailable");
      return;
    }
    // A definitive answer ends any run of transient status failures.
    if (state !== "unavailable") this.statusHealth.reset();
    switch (state) {
      case "running": {
        if (result.origin === null) {
          this.publish("unavailable", "gateway_origin_mismatch");
          return;
        }
        try {
          this.origin = parseLoopbackOrigin(result.origin);
        } catch (error) {
          this.publish("unavailable", codeOf(error));
          return;
        }
        this.admissionPending = false;
        this.admissionUnknown = false;
        this.uncertainStop = false;
        this.readinessDeadline = null;
        if (this.quitRequested) {
          this.publish("stopping", "gateway_stopping");
          return;
        }
        // Returning from any non-running state (startup, or a sustained outage of a managed
        // or attached gateway) brings the chat back. When the window still shows chat,
        // loadChat only wakes the page's WebSocket client and never navigates away from
        // drafts.
        if (this.current.state !== "running") this.loadChatWhenReady = true;
        this.publish("running", result.code);
        if (this.loadChatWhenReady && !this.quitRequested) {
          try {
            await this.loadChat();
            this.loadChatWhenReady = false;
          } catch {
            this.publish("unavailable", "gateway_bootstrap_failed");
          }
        }
        break;
      }
      case "stopped":
        if (this.handle === null) {
          this.admissionUnknown = true;
          this.publish("unavailable", "gateway_identity_unavailable");
          return;
        }
        this.handle = null;
        this.origin = null;
        this.admissionPending = false;
        this.admissionUnknown = false;
        this.uncertainStop = false;
        this.readinessDeadline = null;
        this.lifecycleGate.releaseIfPending();
        this.publish("stopped", result.code);
        break;
      default:
        if (state === "starting") {
          this.admissionPending = false;
          this.admissionUnknown = false;
          this.readinessDeadline ??= this.now() + READINESS_TIMEOUT;
        }
        if (this.quitRequested) this.publish("stopping", "gateway_stopping");
        else this.publish(state, result.code);
    }
    this.replaceSnapshot({ ...this.current, effective_workspace: this.effectiveWorkspace });
  }

  private markSelection(preferences: Preferences, state: string, code: string): void {
    this.replaceSnapshot({
      ...this.current,
      state,
      code,
      selected_config: preferences.config_path,
      selected_interpreter: preferences.interpreter_path,
      selected_workspace: preferences.workspace,
      effective_workspace: this.effectiveWorkspace,
      selection_locked: true,
      admission_pending: true,
      admission_unknown: false,
      stop_unconfirmed: false,
      retry_allowed: false,
    });
  }

  private async changeCurrentSelection(): Promise<void> {
    if (this.isSelectionLocked()) throw "gateway_conflict";
    preferencesFile.remove(this.roots);
    await this.clearBrowserHost();
    await this.dropAdapter();
    this.preferences = null;
    this.chatOrigin = null;
    this.effectiveWorkspace = null;
    this.statusHealth.reset();
    this.lifecycleGate.releaseIfPending();
    this.replaceSnapshot({ ...this.emptySnapshot(), tray_available: this.current.tray_available });
    this.returnToSetup();
  }

  private async advance(): Promise<void> {
    await this.advanceStartResponse();
    await this.advanceStopResponse();

    const now = this.now();
    const basePollInterval = this.statusHealth.pollInterval();
    const pollInterval =
      this.current.state === "starting" && basePollInterval === STATUS_POLL_INTERVAL
        ? STARTING_STATUS_POLL_INTERVAL
        : basePollInterval;
    if (
      this.pendingStart === null &&
      this.pendingStop === null &&
      !this.quitRequested &&
      !this.uncertainStop &&
      this.handle !== null &&
      now - this.lastStatusPoll >= pollInterval
    ) {
      await this.pollKnownStatus();
    }

    await this.advanceQuit();
    if (this.quitDeadline !== null && now >= this.quitDeadline && !this.quitUiExpired) {
      this.quitUiExpired = true;
      if (this.quitRequested && !this.exitRequested) {
        this.publish("unavailable", "stop_unconfirmed");
        // Fedora retains its explicit Quit failure recovery window.
        if (this.platform === "linux" && this.windowIsOpen) this.host.showSetup();
      }
    }
    if (
      this.readinessDeadline !== null &&
      now >= this.readinessDeadline &&
      this.handle !== null &&
      !this.quitRequested
    ) {
      this.readinessDeadline = null;
      this.publish("unavailable", "gateway_unavailable");
    }
  }

  private async advanceStartResponse(): Promise<void> {
    const pending = this.pendingStart;
    if (pending === null) return;
    if (this.admissionPending && this.now() >= pending.deadline) {
      this.admissionPending = false;
      this.admissionUnknown = true;
      this.publish("unavailable", "stop_unconfirmed");
    }
    let result: LifecycleResult | null;
    try {
      result = this.requireAdapter().pollLifecycle(pending);
    } catch {
      this.pendingStart = null;
      this.admissionPending = false;
      this.admissionUnknown = true;
      this.publish("unavailable", "stop_unconfirmed");
      return;
    }
    if (result === null) return;
    this.pendingStart = null;
    this.admissionPending = false;
    if (isStartConflict(result)) {
      this.admissionUnknown = false;
      this.lifecycleGate.releaseIfPending();
      // A CLI gateway could have claimed the profile since our first attach check. Recheck
      // without starting anything.
      if (!this.quitRequested) {
        try {
          if (await this.connectForeground()) return;
        } catch (error) {
          await this.dropAdapter();
          this.publish("unavailable", codeOf(error));
          return;
        }
      }
      this.publish("unavailable", result.code);
      return;
    }
    if (capturedStartHandle(result) === null) {
      this.admissionUnknown = true;
      this.publish("unavailable", "stop_unconfirmed");
      return;
    }
    this.admissionUnknown = false;
    await this.applyLifecycle(result);
    if (this.quitRequested) {
      this.loadChatWhenReady = false;
      await this.advanceQuit();
    }
  }

  private async advanceStopResponse(): Promise<void> {
    const pending = this.pendingStop;
    if (pending === null) return;
    let result: LifecycleResult | null;
    try {
      result = this.requireAdapter().pollLifecycle(pending);
    } catch {
      this.pendingStop = null;
      this.uncertainStop = true;
      await this.dropAdapter();
      this.publish("unavailable", "stop_unconfirmed");
      return;
    }
    if (result === null) {
      if (this.now() >= pending.deadline) {
        this.uncertainStop = true;
        this.publish("unavailable", "stop_unconfirmed");
      }
      return;
    }
    this.pendingStop = null;
    if (this.stopHandle === null || !isBoundLifecycle(result, this.stopHandle)) {
      this.uncertainStop = true;
      this.publish("unavailable", "stop_unconfirmed");
      return;
    }
    if (result.state === "stopped") {
      this.handle = null;
      this.stopHandle = null;
      this.uncertainStop = false;
      this.admissionUnknown = false;
      this.readinessDeadline = null;
      if (this.quitRequested) await this.exitAfterQuit();
      else this.publish("stopped", "gateway_stopped");
      return;
    }
    await this.applyLifecycle(result);
    this.uncertainStop = true;
    this.publish("unavailable", "stop_unconfirmed");
  }

  private async pollKnownStatus(): Promise<void> {
    this.lastStatusPoll = this.now();
    const handle = this.handle;
    if (handle === null) return;
    // An adapter crash or timeout is not the same as a gateway exit. For both desktop-managed
    // and attached gateways, recreate the private adapter pipe using the same saved profile
    // and ask again.
    let result: LifecycleResult;
    try {
      await this.ensureAdapter();
      // A failed request may still owe a late response, so the pipe is never reused.
      result = await this.statusOrDrop(handle);
    } catch (error) {
      await this.recordStatusFailure(null, codeOf(error));
      return;
    }
    if (isTransientStatus(result, handle)) await this.recordStatusFailure(result, result.code);
    else await this.applyLifecycle(result);
  }

  /**
   * Publish a failed poll only once it is a sustained outage. Until then the last published
   * state (normally "running") stays in place, so the tray, the chat window, and activation of
   * the app are not disturbed by a blip.
   */
  private async recordStatusFailure(result: LifecycleResult | null, code: string): Promise<void> {
    if (!this.statusHealth.recordFailure()) return;
    if (result === null) this.publish("unavailable", code);
    else await this.applyLifecycle(result);
  }

  private async advanceQuit(): Promise<void> {
    if (!this.quitRequested || this.exitRequested) return;
    if (this.admissionUnknown) {
      this.publish("unavailable", "stop_unconfirmed");
      return;
    }
    if (this.pendingStart !== null || this.admissionPending || this.pendingStop !== null) {
      if (this.pendingStart !== null || this.admissionPending) {
        this.publish("stopping", "gateway_stopping");
      }
      return;
    }
    if (this.uncertainStop) {
      this.publish("unavailable", "stop_unconfirmed");
      return;
    }
    const handle = managedStopHandle(this.handle);
    if (handle === null) {
      await this.exitAfterQuit();
      return;
    }
    try {
      await this.ensureAdapter();
    } catch (error) {
      this.uncertainStop = true;
      this.stopHandle = handle;
      this.publish("unavailable", codeOf(error));
      return;
    }
    const dispatch = await this.requireAdapter().dispatchStopUntil(
      handle,
      this.now() + STOP_TIMEOUT,
    );
    this.stopHandle = handle;
    switch (dispatch.kind) {
      case "dispatched":
        this.pendingStop = dispatch.pending;
        this.publish("stopping", "gateway_stopping");
        break;
      case "dispatch_uncertain":
        this.pendingStop = dispatch.pending;
        this.uncertainStop = true;
        this.publish("stopping", "gateway_stopping");
        break;
      case "before_dispatch":
        this.uncertainStop = true;
        this.publish("unavailable", "stop_unconfirmed");
        break;
    }
  }

  private isSelectionLocked(): boolean {
    return (
      this.handle !== null ||
      this.pendingStart !== null ||
      this.admissionPending ||
      this.admissionUnknown ||
      this.pendingStop !== null ||
      this.uncertainStop ||
      this.quitRequested
    );
  }

  private publish(state: string, code: string): void {
    this.replaceSnapshot({
      ...this.current,
      state,
      code,
      selection_locked: this.isSelectionLocked(),
      admission_pending: this.admissionPending || this.pendingStart !== null,
      admission_unknown: this.admissionUnknown,
      stop_unconfirmed: this.admissionUnknown || this.uncertainStop || this.quitUiExpired,
      retry_allowed:
        this.preferences !== null &&
        this.pendingStart === null &&
        this.pendingStop === null &&
        !this.admissionPending &&
        !this.admissionUnknown &&
        (this.quitRequested ? this.uncertainStop : state === "unavailable" || state === "stopped"),
      effective_workspace: this.effectiveWorkspace,
    });
  }

  private emptySnapshot(): Snapshot {
    return {
      state: "setup",
      code: "setup_required",
      selected_config: null,
      selected_interpreter: null,
      selected_workspace: null,
      setup_defaults: preferencesFile.setupDefaults(this.roots),
      effective_workspace: null,
      tray_available: false,
      selection_locked: false,
      admission_pending: false,
      admission_unknown: false,
      stop_unconfirmed: false,
      retry_allowed: false,
    };
  }

  /** Listeners hear only real changes: the loop republishes the same state every tick. */
  private replaceSnapshot(snapshot: Snapshot): void {
    const previous = this.current;
    this.current = snapshot;
    if (JSON.stringify(previous) === JSON.stringify(snapshot)) return;
    if (previous.state !== snapshot.state) this.refreshTrayLabel();
    for (const listener of this.listeners) listener(this.snapshot());
  }

  private async exitAfterQuit(): Promise<void> {
    await this.clearBrowserHost();
    await this.dropAdapter();
    this.busy = false;
    this.quitQueued = false;
    this.exitRequested = true;
    // Deferred so that a pending reply is delivered before the process ends.
    setImmediate(() => this.host.exit(0));
  }
}
