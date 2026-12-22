import { EventEmitter } from "node:events";
import { chmodSync, existsSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  AdapterFailure,
  FOREGROUND_CONNECTION_HANDLE,
  type BootstrapResult,
  type Dispatch,
  type HelloResult,
  type LifecycleResult,
  type PendingResponse,
} from "../src/main/adapter";
import {
  AdmissionGate,
  capturedStartHandle,
  confirmsStopped,
  Controller,
  isStartConflict,
  isTransientStatus,
  managedStopHandle,
  parseLoopbackOrigin,
  STATUS_FAILURE_THRESHOLD,
  STATUS_POLL_INTERVAL,
  STATUS_POLL_MAX_BACKOFF,
  StatusHealth,
  type ControllerAdapter,
  type ControllerOptions,
} from "../src/main/controller";
import { redactFragments, redactWarnings } from "../src/main/electron-host";
import { load, store, type Preferences, type Roots } from "../src/main/preferences";
import type { ShellHost } from "../src/main/shell-host";

const ORIGIN = "http://127.0.0.1:18991";
const HANDLE = "managed-handle";

function lifecycle(
  state: string,
  code: string,
  handle: string | null = HANDLE,
  origin: string | null = ORIGIN,
): LifecycleResult {
  return { state, code, handle, origin };
}

const running = (handle = HANDLE) => lifecycle("running", "gateway_ready", handle);
const starting = (handle = HANDLE) => lifecycle("starting", "gateway_starting", handle);
const stopped = (handle = HANDLE) => lifecycle("stopped", "gateway_stopped", handle, null);
const unavailable = (handle = HANDLE) => lifecycle("unavailable", "gateway_unavailable", handle);

const goodBootstrap: BootstrapResult = {
  origin: ORIGIN,
  secret: "s3 cret&=/",
  ws_url: "ws://127.0.0.1:18991/ws",
};

/** What the fake adapters answer, shared by every adapter the controller creates. */
class World {
  readonly log: string[] = [];
  readonly adapters: FakeAdapter[] = [];
  now = () => Date.now();
  helloError: string | null = null;
  helloWait: Promise<void> | null = null;
  foreground: LifecycleResult | null | string = null;
  startDispatch: "dispatched" | "before_dispatch" | "dispatch_uncertain" = "dispatched";
  /** Null means the response has not arrived yet. */
  startResponse: LifecycleResult | null | string = starting();
  stopResponse: LifecycleResult | null | string = stopped();
  statusResponse: LifecycleResult | string = running();
  statusTimes: number[] = [];
  bootstrapResponse: BootstrapResult | string = goodBootstrap;
  bootstrapWait: Promise<void> | null = null;

  count(entry: string): number {
    return this.log.filter((item) => item === entry).length;
  }

  live(): FakeAdapter[] {
    return this.adapters.filter((adapter) => !adapter.closed);
  }
}

class FakeAdapter implements ControllerAdapter {
  closed = false;
  private pending: "start" | "stop" | null = null;

  constructor(private readonly world: World) {}

  private use(entry: string): void {
    if (this.closed) throw new Error(`used after shutdown: ${entry}`);
    this.world.log.push(entry);
  }

  private answer<T>(value: T | string): T {
    if (typeof value === "string") throw new AdapterFailure(value);
    return value;
  }

  async prepareDefaultConfig(path: string): Promise<void> {
    this.use("prepare");
    writeFileSync(path, "{}");
  }

  async hello(configPath: string, workspace: string | null = null): Promise<HelloResult> {
    this.use("hello");
    await this.world.helloWait;
    if (this.world.helloError) throw new AdapterFailure(this.world.helloError);
    return {
      protocol_version: 1,
      backend_version: "0.3.0",
      python_executable: "/python",
      capabilities: [],
      config_path: configPath,
      workspace: workspace ?? "/workspace",
    };
  }

  async connectForeground(): Promise<LifecycleResult | null> {
    this.use("connect_foreground");
    return this.answer<LifecycleResult | null>(this.world.foreground);
  }

  async dispatchStart(): Promise<Dispatch> {
    this.use("start");
    return this.dispatch("start", this.world.startDispatch, this.world.now() + 5_000);
  }

  async dispatchStopUntil(handle: string, deadline: number): Promise<Dispatch> {
    this.use(`stop ${handle}`);
    return this.dispatch("stop", "dispatched", deadline);
  }

  private dispatch(
    operation: "start" | "stop",
    kind: World["startDispatch"],
    deadline: number,
  ): Dispatch {
    const failure = new AdapterFailure("adapter_timeout");
    if (kind === "before_dispatch") return { kind, failure };
    this.pending = operation;
    const pending: PendingResponse = { id: 1, deadline };
    return kind === "dispatched" ? { kind, pending } : { kind, pending, failure };
  }

  pollLifecycle(_pending: PendingResponse): LifecycleResult | null {
    if (this.closed) throw new Error("polled after shutdown");
    const response =
      this.pending === "stop" ? this.world.stopResponse : this.world.startResponse;
    if (response !== null) this.pending = null;
    return this.answer<LifecycleResult | null>(response);
  }

  async status(_handle: string): Promise<LifecycleResult> {
    this.use("status");
    this.world.statusTimes.push(this.world.now());
    return this.answer<LifecycleResult>(this.world.statusResponse);
  }

  async bootstrap(_handle: string): Promise<BootstrapResult> {
    this.use("bootstrap");
    await this.world.bootstrapWait;
    return this.answer<BootstrapResult>(this.world.bootstrapResponse);
  }

  browserHostSupported = false;
  readonly browserHostCalls: string[] = [];
  browserHostFails = false;

  async publishBrowserHost(handle: string, host: { url: string; token: string; pid: number }): Promise<void> {
    this.use(`browser_host ${handle}`);
    this.browserHostCalls.push(`publish ${handle} ${host.url} ${host.pid}`);
    if (this.browserHostFails) throw new AdapterFailure("adapter_timeout");
  }

  async clearBrowserHost(handle: string): Promise<void> {
    this.use(`browser_host_clear ${handle}`);
    this.browserHostCalls.push(`clear ${handle}`);
  }

  async shutdown(): Promise<void> {
    if (!this.closed) this.world.log.push("shutdown");
    this.closed = true;
  }
}

class FakeHost implements ShellHost {
  url: string | null = null;
  readonly loaded: string[] = [];
  readonly exits: number[] = [];
  readonly tray: Array<[string, boolean]> = [];
  loadResult: () => Promise<void> = async () => {};

  constructor(private readonly log: string[]) {}

  revealWindow(): void {
    this.log.push("reveal");
  }
  showSetup(): void {
    this.log.push("show_setup");
  }
  returnToSetup(): void {
    this.log.push("return_to_setup");
    this.url = "kohaku-setup://app/index.html";
  }
  loadChat(url: string): Promise<void> {
    this.log.push("load_chat");
    this.loaded.push(url);
    return this.loadResult().then(() => {
      this.url = url;
    });
  }
  isOnOrigin(origin: string): boolean {
    return this.url !== null && URL.parse(this.url)?.origin === origin;
  }
  notifyGatewayReady(): void {
    this.log.push("notify_ready");
  }
  setTrayStatus(label: string, visible: boolean): void {
    this.tray.push([label, visible]);
  }
  exit(code: number): void {
    this.exits.push(code);
  }
}

let directory: string;
let roots: Roots;
let selection: Preferences;
let world: World;
let host: FakeHost;
const controllers: Controller[] = [];

beforeEach(() => {
  vi.useFakeTimers();
  directory = realpathSync(mkdtempSync(join(tmpdir(), "kohaku-controller-")));
  roots = {
    env: { HOME: directory, XDG_CONFIG_HOME: join(directory, "xdg") },
    platform: process.platform,
    bundleDirectories: [],
  };
  const interpreter = join(directory, "python");
  writeFileSync(interpreter, "");
  chmodSync(interpreter, 0o755);
  const config = join(directory, "config.json");
  writeFileSync(config, "{}");
  selection = { config_path: config, interpreter_path: interpreter, workspace: null };
  world = new World();
  host = new FakeHost(world.log);
});

afterEach(async () => {
  await Promise.all(controllers.splice(0).map((controller) => controller.dispose()));
  // Whatever happened, no adapter outlives its controller.
  expect(world.live()).toEqual([]);
  vi.useRealTimers();
  rmSync(directory, { recursive: true, force: true });
});

function create(options: Partial<ControllerOptions> = {}): Controller {
  const controller = new Controller({
    host,
    gateway: {
      allow: (origin) => void world.log.push(`allow ${origin.origin}`),
      clear: () => void world.log.push("clear"),
    },
    initial: { preferences: null },
    platform: "darwin",
    roots,
    spawnAdapter: () => {
      const adapter = new FakeAdapter(world);
      world.adapters.push(adapter);
      return adapter;
    },
    now: world.now,
    ...options,
  });
  controllers.push(controller);
  return controller;
}

const advance = (milliseconds = 200) => vi.advanceTimersByTimeAsync(milliseconds);

/** Runs timers until `operation` settles and returns its result. */
async function settle<T>(operation: Promise<T>): Promise<T> {
  const result = operation.then(
    (value) => ({ value }),
    (error: unknown) => ({ error }),
  );
  await advance();
  const settled = await result;
  if ("error" in settled) throw settled.error;
  return settled.value;
}

/** A controller with a managed gateway running and its chat page loaded. */
async function connected(options: Partial<ControllerOptions> = {}): Promise<Controller> {
  const controller = create(options);
  await settle(controller.select(selection));
  await advance(1_200);
  expect(controller.snapshot()).toMatchObject({ state: "running", code: "gateway_ready" });
  expect(host.loaded).toHaveLength(1);
  return controller;
}

// The ten tests of controller.rs, in the same order.
describe("controller.rs rules", () => {
  it("selected origin is loopback only and exact http", () => {
    for (const origin of [
      "http://127.0.0.1:8765/",
      "http://[::1]:8765/",
      "http://localhost:8765/",
      "http://127.1.2.3/",
    ]) {
      expect(parseLoopbackOrigin(origin).protocol).toBe("http:");
    }
    for (const origin of [
      "https://127.0.0.1:8765/",
      "http://example.invalid:8765/",
      "http://user:pass@127.0.0.1:8765/",
      "http://127.0.0.1:8765/path",
      "http://127.0.0.1:8765/?",
      "http://127.0.0.1:8765/#",
      "http://127.0.0.1.example.invalid/",
      "http://[::2]:8765/",
      "http://0.0.0.0:8765/",
      "not a url",
    ]) {
      expect(() => parseLoopbackOrigin(origin), origin).toThrow("gateway_origin_mismatch");
    }
  });

  it("quit latch prevents a start after quit and survives late admission", () => {
    const gate = new AdmissionGate();
    gate.latchQuit();
    expect(gate.tryBegin()).toBe(false);

    const racing = new AdmissionGate();
    expect(racing.tryBegin()).toBe(true);
    expect(racing.tryBegin()).toBe(false);
    racing.latchQuit();
    racing.releaseIfPending();
    expect(racing.state).toBe(2);
    expect(racing.tryBegin()).toBe(false);
  });

  it("initial start response must carry a valid identity", () => {
    const result = lifecycle("starting", "gateway_starting", null, null);
    expect(capturedStartHandle(result)).toBeNull();
    result.handle = "process-birth-selector-fingerprint";
    expect(capturedStartHandle(result)).toBe(result.handle);
    for (const handle of ["bad\nhandle", "", "x".repeat(2049)]) {
      expect(capturedStartHandle({ ...result, handle })).toBeNull();
    }
    expect(capturedStartHandle({ ...result, code: "Bad Code" })).toBeNull();
    expect(capturedStartHandle({ ...result, state: "exploded" })).toBeNull();
  });

  it("quit confirmation requires the original handle", () => {
    const result = stopped("original");
    expect(confirmsStopped(result, "original")).toBe(true);
    expect(confirmsStopped(result, "replacement")).toBe(false);
  });

  it("foreground connection does not have stop authority", () => {
    expect(managedStopHandle(null)).toBeNull();
    expect(managedStopHandle(FOREGROUND_CONNECTION_HANDLE)).toBeNull();
    expect(managedStopHandle("managed-handle")).toBe("managed-handle");
  });

  it("only unowned start conflicts can retry attachment", () => {
    const result = lifecycle("unavailable", "gateway_identity_conflict", null, null);
    for (const code of [
      "gateway_identity_conflict",
      "gateway_listener_conflict",
      "gateway_selector_conflict",
    ]) {
      expect(isStartConflict({ ...result, code })).toBe(true);
    }
    expect(isStartConflict({ ...result, handle: "maybe-owned" })).toBe(false);
    expect(isStartConflict({ ...result, code: "gateway_start_failed" })).toBe(false);
  });

  it("a single failed poll is not published", () => {
    const health = new StatusHealth();
    for (let poll = 1; poll < STATUS_FAILURE_THRESHOLD; poll += 1) {
      expect(health.recordFailure()).toBe(false);
    }
    expect(health.recordFailure()).toBe(true);
    // A sustained outage keeps publishing so the failure code stays current.
    expect(health.recordFailure()).toBe(true);
  });

  it("a definitive status resets the failure run", () => {
    const health = new StatusHealth();
    expect(health.recordFailure()).toBe(false);
    expect(health.recordFailure()).toBe(false);
    health.reset();
    for (let poll = 1; poll < STATUS_FAILURE_THRESHOLD; poll += 1) {
      expect(health.recordFailure()).toBe(false);
    }
  });

  it("status polling backs off while failing and recovers", () => {
    const health = new StatusHealth();
    expect(health.pollInterval()).toBe(STATUS_POLL_INTERVAL);
    for (const interval of [1_000, 2_000, 4_000, 8_000]) {
      health.recordFailure();
      expect(health.pollInterval()).toBe(interval);
    }
    for (let poll = 0; poll < 64; poll += 1) health.recordFailure();
    expect(health.pollInterval()).toBe(STATUS_POLL_MAX_BACKOFF);
    health.reset();
    expect(health.pollInterval()).toBe(STATUS_POLL_INTERVAL);
  });

  it("only bound unavailable answers are debounced", () => {
    expect(isTransientStatus(unavailable(), HANDLE)).toBe(true);
    // Attached CLI gateways share the same debounce.
    expect(
      isTransientStatus(unavailable(FOREGROUND_CONNECTION_HANDLE), FOREGROUND_CONNECTION_HANDLE),
    ).toBe(true);
    // An answer about another gateway is an identity change, not a blip.
    expect(isTransientStatus(unavailable("replacement"), HANDLE)).toBe(false);
    expect(isTransientStatus({ ...unavailable(), handle: null }, HANDLE)).toBe(false);
    // A confirmed stop or a malformed code is applied immediately.
    expect(isTransientStatus(stopped(), HANDLE)).toBe(false);
    expect(isTransientStatus({ ...unavailable(), code: "Bad Code" }, HANDLE)).toBe(false);
  });
});

describe("startup", () => {
  it("selects, starts, reaches running and allows the origin before loading chat", async () => {
    const controller = create();
    const states: string[] = [];
    controller.subscribe(({ state }) => {
      if (states.at(-1) !== state) states.push(state);
    });
    const selected = await settle(controller.select(selection));
    expect(selected).toMatchObject({
      state: "starting",
      selected_config: selection.config_path,
      selected_interpreter: selection.interpreter_path,
      effective_workspace: "/workspace",
      selection_locked: true,
    });
    expect(load(roots)).toEqual(selection);

    await advance(1_200);

    expect(controller.snapshot()).toMatchObject({
      state: "running",
      code: "gateway_ready",
      selection_locked: true,
      admission_pending: false,
      retry_allowed: false,
    });
    expect(states).toEqual(["starting", "running"]);
    expect(host.loaded).toEqual([`${ORIGIN}/#/?bootstrapSecret=s3+cret%26%3D%2F`]);
    expect(world.log.indexOf(`allow ${ORIGIN}`)).toBeGreaterThanOrEqual(0);
    expect(world.log.indexOf(`allow ${ORIGIN}`)).toBeLessThan(world.log.indexOf("load_chat"));
    expect(host.tray.at(-1)).toEqual(["Running", true]);
  });

  it("publishes only changes, not every tick", async () => {
    const controller = await connected();
    const listener = vi.fn();
    controller.subscribe(listener);
    await advance(10_000);
    expect(listener).not.toHaveBeenCalled();
  });

  it("starts the saved selection without rewriting it", async () => {
    create({ initial: { preferences: selection } });
    await advance(1_200);
    expect(world.count("start")).toBe(1);
    expect(load(roots)).toBeNull();
  });

  it("starts from the installed defaults and creates the default config", async () => {
    const withBundle = { ...roots, bundleDirectories: [directory] };
    const python = join(directory, "venv", "bin", "python");
    const { mkdirSync } = await import("node:fs");
    mkdirSync(join(directory, "venv", "bin"), { recursive: true });
    mkdirSync(join(directory, ".kohaku"));
    writeFileSync(python, "");
    chmodSync(python, 0o755);

    const controller = create({ roots: withBundle });
    await advance();

    const config = join(directory, ".kohaku", "config.json");
    expect(world.log).toContain("prepare");
    expect(controller.snapshot()).toMatchObject({ state: "starting", selected_config: config });
    expect(load(roots)).toEqual({
      config_path: config,
      interpreter_path: python,
      workspace: null,
    });
  });

  it.each([
    [{ initial: { error: "preferences_invalid" } }, "preferences_invalid"],
    [{ instanceVerified: false, initial: { preferences: null } }, "setup_required"],
  ])("does not start for %j", async (options, code) => {
    const controller = create(options);
    await advance();
    expect(controller.snapshot().code).toBe(code);
    expect(world.adapters).toHaveLength(0);
  });

  it("refuses every operation but quit without the instance guard", async () => {
    const controller = create({ instanceVerified: false, initial: { preferences: selection } });
    await advance();
    expect(controller.snapshot().code).toBe("singleton_guard");
    for (const operation of [
      controller.select(selection),
      controller.retry(),
      controller.openChat(),
      controller.changeSelection(),
    ]) {
      await expect(operation).rejects.toBe("singleton_guard");
    }
  });

  it("rejects a selection with a missing config before changing anything", async () => {
    rmSync(selection.config_path);
    const controller = create();
    await expect(settle(controller.select(selection))).rejects.toBe("config_invalid");
    expect(controller.snapshot()).toMatchObject({ state: "setup", code: "setup_required" });
    expect(world.adapters).toHaveLength(0);
  });

  it("reports a saved selection whose config is gone", async () => {
    rmSync(selection.config_path);
    const controller = create({ initial: { preferences: selection } });
    await advance();
    expect(controller.snapshot()).toMatchObject({ state: "unavailable", code: "config_invalid" });
    expect(world.adapters).toHaveLength(0);
  });

  it.each([
    ["interpreter_invalid", () => chmodSync(selection.interpreter_path, 0o644)],
    ["provider_unavailable", () => (world.helloError = "provider_unavailable")],
    ["adapter_timeout", () => (world.foreground = "adapter_timeout")],
  ])("reports %s and stays unlocked", async (code, arrange) => {
    arrange();
    const controller = create();
    await expect(settle(controller.select(selection))).rejects.toBe(code);
    expect(controller.snapshot()).toMatchObject({
      state: "unavailable",
      code,
      selection_locked: false,
      admission_pending: false,
    });
    expect(world.live()).toEqual([]);
    expect(world.count("start")).toBe(0);
  });

  it("shuts the adapter down when the selection cannot be stored", async () => {
    writeFileSync(join(directory, "xdg"), "not a directory");
    const controller = create();
    await expect(settle(controller.select(selection))).rejects.toBe("preferences_unavailable");
    expect(world.adapters).toHaveLength(1);
    expect(world.live()).toEqual([]);
  });

  it("releases admission when the start was never dispatched", async () => {
    world.startDispatch = "before_dispatch";
    const controller = create();
    await expect(settle(controller.select(selection))).rejects.toBe("adapter_timeout");
    expect(controller.snapshot()).toMatchObject({ selection_locked: false, retry_allowed: true });
  });

  it.each([
    ["an uncertain dispatch", () => (world.startDispatch = "dispatch_uncertain")],
    ["a response without identity", () => (world.startResponse = { ...starting(), handle: null })],
    ["a lost response", () => (world.startResponse = "adapter_unavailable")],
  ])("locks the selection after %s", async (_name, arrange) => {
    arrange();
    world.startResponse = world.startDispatch === "dispatched" ? world.startResponse : null;
    const controller = create();
    await settle(controller.select(selection)).catch(() => {});
    await advance(1_000);
    expect(controller.snapshot()).toMatchObject({
      state: "unavailable",
      code: "stop_unconfirmed",
      selection_locked: true,
      admission_unknown: true,
      stop_unconfirmed: true,
      retry_allowed: false,
    });
    await expect(settle(controller.retry())).rejects.toBe("stop_unconfirmed");
  });

  it("gives up waiting for a start response at its deadline", async () => {
    world.startResponse = null;
    const controller = create();
    await settle(controller.select(selection));
    expect(controller.snapshot().state).toBe("starting");
    await advance(5_000);
    expect(controller.snapshot()).toMatchObject({
      code: "stop_unconfirmed",
      admission_unknown: true,
    });
  });

  it("attaches after a start conflict instead of starting again", async () => {
    world.startResponse = null;
    const controller = create();
    await settle(controller.select(selection));
    world.startResponse = lifecycle("unavailable", "gateway_listener_conflict", null, null);
    world.foreground = lifecycle(
      "starting",
      "gateway_external_connecting",
      FOREGROUND_CONNECTION_HANDLE,
    );
    world.statusResponse = running(FOREGROUND_CONNECTION_HANDLE);
    await advance(1_500);
    expect(controller.snapshot().state).toBe("running");
    expect(world.count("start")).toBe(1);
  });

  it("reports a start conflict that has nothing to attach to", async () => {
    world.startResponse = lifecycle("unavailable", "gateway_selector_conflict", null, null);
    const controller = create();
    await settle(controller.select(selection));
    await advance();
    expect(controller.snapshot()).toMatchObject({
      code: "gateway_selector_conflict",
      selection_locked: false,
      retry_allowed: true,
    });
    expect(world.count("connect_foreground")).toBe(2);
  });

  it("shuts the adapter down when attaching after a conflict fails", async () => {
    world.startResponse = null;
    const controller = create();
    await settle(controller.select(selection));
    world.startResponse = lifecycle("unavailable", "gateway_identity_conflict", null, null);
    world.foreground = "gateway_busy";
    await advance();
    expect(controller.snapshot()).toMatchObject({ code: "gateway_busy", selection_locked: false });
    expect(world.live()).toEqual([]);
  });

  it("reports a gateway that does not become ready in time", async () => {
    world.statusResponse = starting();
    const controller = create();
    const codes: string[] = [];
    controller.subscribe(({ code }) => codes.push(code));
    await settle(controller.select(selection));
    await advance(29_000);
    expect(codes).not.toContain("gateway_unavailable");
    await advance(1_200);
    expect(codes).toContain("gateway_unavailable");
  });
});

describe("credential redaction", () => {
  it("removes the chat URL's secret from process warnings", () => {
    const source = new EventEmitter();
    const printed: string[] = [];
    source.on("warning", (warning: Error) => printed.push(warning.message));
    redactWarnings(source, (line) => printed.push(line));
    const warning = new Error(
      `Failed to load URL: ${ORIGIN}/#/?bootstrapSecret=a+b%29 with error: ERR_FAILED`,
    );
    warning.name = "electron";
    source.emit("warning", warning);
    expect(printed).toEqual([
      `electron: Failed to load URL: ${ORIGIN}/#[redacted] with error: ERR_FAILED`,
    ]);
    expect(redactFragments(`[renderer error] x (${ORIGIN}/#/?bootstrapSecret=s:12)`)).toBe(
      `[renderer error] x (${ORIGIN}/#[redacted]:12)`,
    );
  });
});

describe("status debounce", () => {
  it("publishes only after three failures and backs off", async () => {
    const controller = await connected();
    world.statusResponse = unavailable();
    world.statusTimes = [];

    while (world.statusTimes.length < 2) await advance(100);
    expect(controller.snapshot().state).toBe("running");
    while (world.statusTimes.length < 3) await advance(100);
    expect(controller.snapshot()).toMatchObject({
      state: "unavailable",
      code: "gateway_unavailable",
      retry_allowed: true,
    });
    await advance(30_000);

    const gaps = world.statusTimes.slice(1).map((time, index) => time - world.statusTimes[index]!);
    expect(gaps.slice(0, 5)).toEqual([1_000, 2_000, 4_000, 8_000, 8_000]);
    // The bound answers came over a healthy pipe.
    expect(world.adapters).toHaveLength(1);
  });

  it("replaces and shuts down the adapter after each failed request", async () => {
    const controller = await connected();
    world.statusResponse = "adapter_timeout";
    await advance(1_000);
    await advance(1_000);
    expect(controller.snapshot().state).toBe("running");
    await advance(3_000);
    expect(controller.snapshot()).toMatchObject({ state: "unavailable", code: "adapter_timeout" });
    expect(world.adapters.length).toBeGreaterThanOrEqual(3);
    expect(world.live().length).toBeLessThanOrEqual(1);

    // Recovery reloads chat only by waking the page that is still showing it.
    world.statusResponse = running();
    await advance(9_000);
    expect(controller.snapshot().state).toBe("running");
    expect(host.loaded).toHaveLength(1);
    expect(world.count("notify_ready")).toBe(1);
  });

  it("applies a confirmed stop immediately", async () => {
    const controller = await connected();
    world.statusResponse = stopped();
    await advance(1_000);
    expect(controller.snapshot()).toMatchObject({
      state: "stopped",
      code: "gateway_stopped",
      selection_locked: false,
      retry_allowed: true,
    });
  });

  it("treats another handle as an identity change", async () => {
    const controller = await connected();
    world.statusResponse = running("replacement");
    await advance(1_000);
    expect(controller.snapshot()).toMatchObject({
      code: "gateway_identity_mismatch",
      admission_unknown: true,
      selection_locked: true,
    });
  });
});

describe("quit", () => {
  it("stops a managed gateway, shuts the adapter down and exits", async () => {
    const controller = await connected();
    const snapshot = await controller.quit();
    expect(snapshot).toMatchObject({ state: "stopping", selection_locked: true });
    await advance();
    expect(world.count(`stop ${HANDLE}`)).toBe(1);
    expect(host.exits).toEqual([0]);
    expect(world.live()).toEqual([]);
    await expect(controller.openChat()).rejects.toBe("operation_busy");
  });

  it("while starting waits for the identity, then stops without loading chat", async () => {
    world.startResponse = null;
    const controller = create();
    await settle(controller.select(selection));
    await controller.quit();
    await advance(1_000);
    expect(controller.snapshot().state).toBe("stopping");
    expect(world.count(`stop ${HANDLE}`)).toBe(0);
    expect(host.exits).toEqual([]);

    world.startResponse = starting();
    await advance();

    expect(world.count(`stop ${HANDLE}`)).toBe(1);
    expect(host.exits).toEqual([0]);
    expect(host.loaded).toEqual([]);
  });

  it("before dispatch never sends start", async () => {
    let release = () => {};
    world.helloWait = new Promise((resolve) => (release = resolve));
    const controller = create();
    const selected = controller.select(selection).catch((code: unknown) => code);
    await advance();
    await controller.quit();
    release();
    await advance();
    expect(await selected).toBe("gateway_stopping");
    expect(world.count("start")).toBe(0);
    expect(host.exits).toEqual([0]);
  });

  it("stays open when the stop is unconfirmed, then exits after retry confirms it", async () => {
    const controller = await connected();
    world.stopResponse = unavailable();
    await controller.quit();
    await advance();
    expect(controller.snapshot()).toMatchObject({
      code: "stop_unconfirmed",
      stop_unconfirmed: true,
      retry_allowed: true,
    });
    expect(host.exits).toEqual([]);

    world.statusResponse = unavailable();
    await expect(settle(controller.retry())).rejects.toBe("stop_unconfirmed");

    world.statusResponse = stopped();
    await expect(settle(controller.retry())).resolves.toMatchObject({ state: "stopped" });
    await advance();
    expect(host.exits).toEqual([0]);
  });

  it("publishes stop_unconfirmed when the stop never answers", async () => {
    const controller = await connected({ platform: "linux" });
    world.stopResponse = null;
    await controller.quit();
    await advance(25_500);
    expect(controller.snapshot()).toMatchObject({
      state: "unavailable",
      code: "stop_unconfirmed",
    });
    expect(world.count("show_setup")).toBe(1);
    expect(host.exits).toEqual([]);
  });

  it("shuts the adapter down when the stop response is lost", async () => {
    const controller = await connected();
    world.stopResponse = "adapter_unavailable";
    await controller.quit();
    await advance();
    expect(controller.snapshot().code).toBe("stop_unconfirmed");
    expect(world.live()).toEqual([]);

    world.statusResponse = "adapter_timeout";
    await expect(settle(controller.retry())).rejects.toBe("adapter_timeout");
    expect(world.live()).toEqual([]);
  });

  it("exits at once when nothing was started", async () => {
    const controller = create();
    await controller.quit();
    await controller.quit();
    await advance();
    expect(host.exits).toEqual([0]);
  });
});

describe("foreground attach", () => {
  it("never sends start or stop", async () => {
    world.foreground = lifecycle(
      "starting",
      "gateway_external_connecting",
      FOREGROUND_CONNECTION_HANDLE,
    );
    world.statusResponse = running(FOREGROUND_CONNECTION_HANDLE);
    const controller = create();
    await settle(controller.select(selection));
    await advance(1_200);
    expect(controller.snapshot().state).toBe("running");
    expect(host.loaded).toHaveLength(1);

    await controller.quit();
    await advance();

    expect(world.log.filter((entry) => entry === "start" || entry.startsWith("stop"))).toEqual([]);
    expect(host.exits).toEqual([0]);
  });
});

describe("chat bootstrap", () => {
  it.each([
    ["an empty secret", { secret: "" }],
    ["a long secret", { secret: "é".repeat(2049) }],
    ["a control character in the secret", { secret: "a\u0085b" }],
    ["another origin", { origin: "http://127.0.0.1:18992" }],
    ["a remote origin", { origin: "http://example.invalid:18991" }],
    ["an origin with a path", { origin: `${ORIGIN}/path` }],
    ["a wss URL", { ws_url: "wss://127.0.0.1:18991/ws" }],
    ["another ws host", { ws_url: "ws://localhost:18991/ws" }],
    ["another ws port", { ws_url: "ws://127.0.0.1:18992/ws" }],
    ["ws credentials", { ws_url: "ws://u:p@127.0.0.1:18991/ws" }],
    ["a ws query", { ws_url: "ws://127.0.0.1:18991/ws?" }],
    ["a ws fragment", { ws_url: "ws://127.0.0.1:18991/ws#x" }],
    ["an unparsable ws URL", { ws_url: "/ws" }],
  ])("rejects %s", async (_name, change) => {
    const controller = await connected();
    world.bootstrapResponse = { ...goodBootstrap, ...change };
    host.url = null;
    world.log.length = 0;

    await expect(settle(controller.openChat())).rejects.toBe("gateway_origin_mismatch");

    expect(world.log.filter((entry) => entry.startsWith("allow"))).toEqual([]);
    expect(host.loaded).toHaveLength(1);
  });

  it("shows a failed automatic bootstrap as unavailable", async () => {
    world.bootstrapResponse = { ...goodBootstrap, secret: "" };
    world.statusResponse = running();
    const controller = create();
    await settle(controller.select(selection));
    await advance(1_000);
    expect(controller.snapshot()).toMatchObject({
      state: "unavailable",
      code: "gateway_bootstrap_failed",
    });
    expect(host.loaded).toEqual([]);
  });

  it("shuts the adapter down when the bootstrap request fails", async () => {
    const controller = await connected();
    world.bootstrapResponse = "gateway_unavailable";
    await expect(settle(controller.openChat())).rejects.toBe("gateway_unavailable");
    expect(controller.snapshot().state).toBe("unavailable");
    expect(world.live()).toEqual([]);
  });

  it("wakes a page already on the origin, and reloads one that left it", async () => {
    const controller = await connected();
    await settle(controller.openChat());
    expect(host.loaded).toHaveLength(1);
    expect(world.count("notify_ready")).toBe(1);
    expect(world.count("reveal")).toBe(1);

    host.url = "kohaku-setup://app/index.html";
    await settle(controller.openChat());
    expect(host.loaded).toHaveLength(2);
  });

  it("clears the origin when the navigation fails", async () => {
    const controller = await connected();
    host.url = null;
    host.loadResult = () => Promise.reject(new Error("ERR_CONNECTION_REFUSED"));
    world.log.length = 0;
    await expect(settle(controller.openChat())).rejects.toBe("chat_window_unavailable");
    expect(world.log).toEqual(["bootstrap", `allow ${ORIGIN}`, "load_chat", "clear"]);

    // The window may now show an error page on the same origin: load again, do not just wake.
    host.url = `${ORIGIN}/`;
    host.loadResult = async () => {};
    await settle(controller.openChat());
    expect(host.loaded).toHaveLength(3);
    expect(world.count("notify_ready")).toBe(0);
  });
});

describe("abandoned chat loads", () => {
  type PendingLoad = { resolve: () => void; reject: (reason: unknown) => void };

  const gatewayCalls = () =>
    world.log.filter((entry) => entry === "clear" || entry.startsWith("allow"));

  /** A connected controller whose chat loads stay pending until the test settles them. */
  async function withPendingLoads() {
    const controller = await connected();
    const loads: PendingLoad[] = [];
    host.loadResult = () => new Promise<void>((resolve, reject) => loads.push({ resolve, reject }));
    host.url = null;
    world.log.length = 0;
    return { controller, loads };
  }

  /** Starts the first load and lets it run past its five seconds. */
  async function abandonFirstLoad(controller: Controller) {
    const first = controller.openChat().catch((code: unknown) => code);
    await advance(5_200);
    expect(await first).toBe("chat_window_unavailable");
    // The load may still finish, so its origin stays allowed.
    expect(gatewayCalls()).toEqual([`allow ${ORIGIN}`]);
  }

  it("keeps the newer origin allowed when an abandoned load fails late", async () => {
    const { controller, loads } = await withPendingLoads();
    await abandonFirstLoad(controller);
    const second = controller.openChat();
    await advance();
    expect(loads).toHaveLength(2);

    // The second navigation aborts the first.
    loads[0]!.reject(new Error("ERR_ABORTED"));
    await advance();
    loads[1]!.resolve();

    await expect(settle(second)).resolves.toMatchObject({ state: "running" });
    expect(gatewayCalls()).toEqual([`allow ${ORIGIN}`, `allow ${ORIGIN}`]);
  });

  it("still clears the origin when the current load fails", async () => {
    const { controller, loads } = await withPendingLoads();
    await abandonFirstLoad(controller);
    const second = controller.openChat().catch((code: unknown) => code);
    await advance();

    loads[0]!.reject(new Error("ERR_ABORTED"));
    loads[1]!.reject(new Error("ERR_CONNECTION_REFUSED"));
    await advance();

    expect(await second).toBe("chat_window_unavailable");
    expect(gatewayCalls()).toEqual([`allow ${ORIGIN}`, `allow ${ORIGIN}`, "clear"]);
  });

  it("ignores an abandoned load that fails after a newer one has finished", async () => {
    const { controller, loads } = await withPendingLoads();
    await abandonFirstLoad(controller);
    host.loadResult = async () => {};
    await settle(controller.openChat());
    world.log.length = 0;

    loads[0]!.reject(new Error("ERR_ABORTED"));
    await advance();

    expect(gatewayCalls()).toEqual([]);
    expect(controller.snapshot()).toMatchObject({ state: "running", code: "gateway_ready" });
  });
});

describe("selection changes", () => {
  it("is locked while a gateway is known", async () => {
    const controller = await connected();
    await expect(controller.changeSelection()).rejects.toBe("operation_busy");
    await expect(controller.select(selection)).rejects.toBe("operation_busy");
  });

  it("forgets the saved selection and returns to setup", async () => {
    const controller = await connected();
    controller.setTrayAvailable(true);
    world.statusResponse = stopped();
    await advance(1_000);
    world.log.length = 0;

    const snapshot = await settle(controller.changeSelection());

    expect(snapshot).toMatchObject({
      state: "setup",
      code: "setup_required",
      selected_config: null,
      tray_available: true,
    });
    expect(world.log).toEqual(["shutdown", "clear", "return_to_setup"]);
    expect(load(roots)).toBeNull();
    expect(existsSync(selection.config_path)).toBe(true);
    await expect(settle(controller.retry())).rejects.toBe("setup_required");
  });

  it("shuts the old adapter down and returns to setup for a different selection", async () => {
    store(selection, roots);
    world.helloError = "provider_unavailable";
    const controller = create();
    await expect(settle(controller.select(selection))).rejects.toBe("provider_unavailable");
    world.helloError = null;
    const other = join(directory, "other.json");
    writeFileSync(other, "{}");

    await settle(controller.select({ ...selection, config_path: other }));

    expect(world.count("return_to_setup")).toBe(1);
    expect(world.live()).toHaveLength(1);
    expect(load(roots)?.config_path).toBe(other);
  });

  it("restarts after a stop and keeps one adapter", async () => {
    const controller = await connected();
    world.statusResponse = stopped();
    await advance(1_000);
    await settle(controller.retry());
    expect(world.count("start")).toBe(2);
    expect(world.adapters).toHaveLength(2);
    expect(world.live()).toHaveLength(1);
  });
});

describe("operation replies", () => {
  /** Records how `operation` settles without waiting for it. */
  function watch(operation: Promise<unknown>) {
    const outcome: { value?: unknown } = {};
    operation.then(
      () => (outcome.value = "resolved"),
      (code: unknown) => (outcome.value = code),
    );
    return outcome;
  }

  it("allows one operation at a time and gives up on select after forty seconds", async () => {
    let release = () => {};
    world.helloWait = new Promise((resolve) => (release = resolve));
    const controller = create();
    const selected = watch(controller.select(selection));
    await expect(controller.retry()).rejects.toBe("operation_busy");
    await advance(39_900);
    expect(selected.value).toBeUndefined();
    await advance(200);
    expect(selected.value).toBe("adapter_timeout");
    // The worker is still on that job.
    await expect(controller.retry()).rejects.toBe("operation_busy");
    release();
    await advance(1_200);
    await expect(settle(controller.openChat())).resolves.toMatchObject({ state: "running" });
  });

  it("gives up on a short operation after eight seconds", async () => {
    const controller = await connected();
    let release = () => {};
    world.bootstrapWait = new Promise((resolve) => (release = resolve));
    const opened = watch(controller.openChat());
    await advance(7_900);
    expect(opened.value).toBeUndefined();
    await advance(200);
    expect(opened.value).toBe("adapter_timeout");
    release();
    await advance();
  });

  it("gives up on a chat load after five seconds", async () => {
    const controller = await connected();
    host.url = null;
    host.loadResult = () => new Promise(() => {});
    const opened = watch(controller.openChat());
    await advance(4_900);
    expect(opened.value).toBeUndefined();
    await advance(200);
    expect(opened.value).toBe("chat_window_unavailable");
  });

  it("answers desktop_unavailable once the worker has ended", async () => {
    const controller = create();
    await controller.quit();
    await advance();
    await expect(controller.retry()).rejects.toBe("operation_busy");

    const disposed = create();
    await disposed.dispose();
    await expect(disposed.openChat()).rejects.toBe("desktop_unavailable");
  });
});

describe("in-app browser descriptor", () => {
  const spawnWith = (supported: boolean, setup?: (adapter: FakeAdapter) => void) => () => {
    const adapter = new FakeAdapter(world);
    adapter.browserHostSupported = supported;
    setup?.(adapter);
    world.adapters.push(adapter);
    return adapter;
  };
  const publisher = () => {
    const calls: string[] = [];
    return {
      calls,
      browserHost: {
        pid: 777,
        address: async () => {
          calls.push("address");
          return { url: "http://127.0.0.1:5000", token: "t".repeat(64) };
        },
      },
    };
  };

  it("publishes the host once the chat page is running", async () => {
    const { calls, browserHost } = publisher();
    await connected({ browserHost, spawnAdapter: spawnWith(true) });

    expect(calls).toEqual(["address"]);
    expect(world.adapters[0]?.browserHostCalls).toEqual([
      expect.stringMatching(/^publish .+ http:\/\/127\.0\.0\.1:5000 777$/),
    ]);
  });

  it("does not start the host for a backend without the capability", async () => {
    const { calls, browserHost } = publisher();
    await connected({ browserHost, spawnAdapter: spawnWith(false) });

    expect(calls).toEqual([]);
    expect(world.adapters[0]?.browserHostCalls).toEqual([]);
  });

  it("keeps the chat running when publishing fails, and retires only that adapter", async () => {
    const { browserHost } = publisher();
    const controller = await connected({
      browserHost,
      spawnAdapter: spawnWith(true, (adapter) => {
        adapter.browserHostFails = true;
      }),
    });

    expect(controller.snapshot()).toMatchObject({ state: "running", code: "gateway_ready" });
    expect(world.adapters[0]?.closed).toBe(true);
  });

  it("keeps the adapter when the in-app browser itself cannot start", async () => {
    const controller = await connected({
      browserHost: { pid: 777, address: () => Promise.reject(new Error("no port")) },
      spawnAdapter: spawnWith(true),
    });

    expect(controller.snapshot()).toMatchObject({ state: "running", code: "gateway_ready" });
    expect(controller.browserPublished).toBe(false);
    expect(world.adapters[0]?.closed).toBe(false);
    expect(world.adapters[0]?.browserHostCalls).toEqual([]);
  });

  it("clears the descriptor before the app exits", async () => {
    const { browserHost } = publisher();
    const controller = await connected({ browserHost, spawnAdapter: spawnWith(true) });
    const adapter = world.adapters[0]!;

    await controller.quit();
    await advance();

    expect(adapter.browserHostCalls.at(-1)).toMatch(/^clear /);
    expect(host.exits).toEqual([0]);
  });
});
