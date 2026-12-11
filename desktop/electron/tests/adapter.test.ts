import { spawn, type ChildProcess } from "node:child_process";
import { EventEmitter } from "node:events";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  AdapterFailure,
  BACKEND_CAPABILITY,
  BACKEND_VERSION,
  FOREGROUND_CONNECTION_HANDLE,
  FrameDecoder,
  MAX_FRAME_BYTES,
  PipeAdapter,
  validErrorCode,
  writeDeadline,
  type AdapterChild,
  type PipeAdapterOptions,
  type SpawnAdapterChild,
} from "../src/main/adapter";

// Any absolute path to a file passes the interpreter check; the fake never runs it.
const INTERPRETER = process.execPath;

type Request = { v: number; id: number; op: string; params: Record<string, unknown> };

class FakeChild extends EventEmitter {
  pid: number | undefined = 4242;
  exitCode: number | null = null;
  signalCode: NodeJS.Signals | null = null;
  stdin = new PassThrough();
  stdout = new PassThrough();
  stderr = new PassThrough();
  requests: Request[] = [];
  kill = vi.fn(() => true);

  constructor(respond: (request: Request, child: FakeChild) => void = () => {}) {
    super();
    this.stdin.on("data", (chunk: Buffer) => {
      const request = JSON.parse(chunk.toString()) as Request;
      this.requests.push(request);
      respond(request, this);
    });
    this.stdin.on("close", () => this.exit());
  }

  send(value: unknown): void {
    this.stdout.write(`${JSON.stringify(value)}\n`);
  }

  ok(request: Request, result: unknown): void {
    this.send({ v: 1, id: request.id, ok: true, result });
  }

  exit(): void {
    if (this.exitCode !== null) return;
    this.exitCode = 0;
    this.stdout.end();
    queueMicrotask(() => this.emit("exit", 0, null));
  }
}

const adapters: PipeAdapter[] = [];
const children: ChildProcess[] = [];

afterEach(async () => {
  vi.useRealTimers();
  await Promise.all(adapters.splice(0).map((adapter) => adapter.shutdown()));
  for (const child of children.splice(0)) {
    // Never signal without a pid: Node's kill() would target pid 0 (the whole process group).
    if (child.pid !== undefined) child.kill("SIGKILL");
  }
});

function open(child: FakeChild, options: PipeAdapterOptions = {}): PipeAdapter {
  const adapter = PipeAdapter.spawn(INTERPRETER, {
    platform: "linux",
    spawnChild: () => child as unknown as AdapterChild,
    ...options,
  });
  adapters.push(adapter);
  return adapter;
}

/** A real child that never reads its stdin and ignores its closing. */
const stalled: SpawnAdapterChild = (_command, _args, options) => {
  const child = spawn(process.execPath, ["-e", "setInterval(() => {}, 1000)"], options);
  children.push(child);
  return child;
};

function lifecycle(state: string, code: string, handle: string | null = "h", origin?: string) {
  return { state, code, handle, origin: origin ?? null };
}

function hello(overrides: Record<string, unknown> = {}) {
  return {
    protocol_version: 1,
    backend_version: BACKEND_VERSION,
    python_executable: INTERPRETER,
    capabilities: [BACKEND_CAPABILITY, "foreground-attach-v1"],
    config_path: "/c/config.json",
    workspace: "/c/workspace",
    ...overrides,
  };
}

async function failureCode(promise: Promise<unknown>): Promise<string> {
  const error = await promise.then(
    () => {
      throw new Error("expected a failure");
    },
    (reason: unknown) => reason,
  );
  expect(error).toBeInstanceOf(AdapterFailure);
  return (error as AdapterFailure).code;
}

const tick = () => new Promise((resolve) => setImmediate(resolve));

describe("frames", () => {
  function decode(...chunks: string[]) {
    const decoder = new FrameDecoder();
    const frames: number[] = [];
    const accepted = chunks.map((chunk) =>
      decoder.push(Buffer.from(chunk), (frame) => frames.push(frame.length)),
    );
    return { frames, accepted, partial: decoder.partial };
  }

  it("accepts the limit and rejects over the limit", () => {
    expect(decode(`${"x".repeat(MAX_FRAME_BYTES - 1)}\n`).frames).toEqual([MAX_FRAME_BYTES]);
    expect(decode(`${"x".repeat(MAX_FRAME_BYTES)}\n`).accepted).toEqual([false]);
  });

  it("decides on the byte after a full unterminated buffer", () => {
    const full = decode("x".repeat(MAX_FRAME_BYTES));
    expect(full).toMatchObject({ accepted: [true], partial: true });
    expect(decode("x".repeat(MAX_FRAME_BYTES), "\n").accepted).toEqual([true, false]);
  });

  it("splits and joins chunks", () => {
    expect(decode("ab", "c\nd\ne").frames).toEqual([4, 2]);
  });
});

it("bounds and sanitizes error codes", () => {
  expect(validErrorCode("gateway_unavailable")).toBe(true);
  expect(validErrorCode("a".repeat(64))).toBe(true);
  for (const value of ["https://example.invalid", "", "a".repeat(65), "1a", "_a", "a\n"]) {
    expect(validErrorCode(value), value).toBe(false);
  }
});

describe("spawn", () => {
  it("passes isolated arguments, root cwd and no PYTHONPATH", () => {
    vi.stubEnv("PYTHONPATH", "/injected");
    const child = new FakeChild();
    const spawnChild = vi.fn<SpawnAdapterChild>(() => child as unknown as AdapterChild);
    open(child, { spawnChild });
    vi.unstubAllEnvs();
    const [command, args, options] = spawnChild.mock.calls[0]!;
    expect(command).toBe(INTERPRETER);
    expect(args).toEqual(["-I", "-m", "kohaku.desktop"]);
    expect(options.cwd).toBe("/");
    expect(options.stdio).toEqual(["pipe", "pipe", "pipe"]);
    // Out of reach of a terminal's Ctrl+C, which signals the app's process group.
    expect(options.detached).toBe(true);
    expect(options.env).not.toHaveProperty("PYTHONPATH");
    expect(options.env.PATH).toBe(process.env.PATH);
  });

  it("rejects a relative path, a directory and a missing file", () => {
    for (const path of ["python", tmpdir(), "/nonexistent/python"]) {
      expect(() => PipeAdapter.spawn(path), path).toThrow("interpreter_invalid");
    }
  });

  it("never signals a child that has no pid", () => {
    const child = new FakeChild();
    child.pid = undefined;
    expect(() => open(child)).toThrow("adapter_start_failed");
    expect(child.kill).not.toHaveBeenCalled();
  });

  it("reports a file that cannot be executed", () => {
    const directory = mkdtempSync(join(tmpdir(), "kohaku-adapter-"));
    const file = join(directory, "python");
    writeFileSync(file, "", { mode: 0o600 });
    try {
      expect(() => PipeAdapter.spawn(file)).toThrow("adapter_start_failed");
    } finally {
      rmSync(directory, { recursive: true });
    }
  });
});

describe("requests", () => {
  it("numbers requests and matches response ids", async () => {
    const child = new FakeChild((request, self) => self.ok(request, lifecycle("running", "ok")));
    const adapter = open(child);
    await expect(adapter.status("h")).resolves.toEqual(lifecycle("running", "ok"));
    await adapter.start();
    await adapter.start("h");
    expect(child.requests).toEqual([
      { v: 1, id: 1, op: "status", params: { handle: "h" } },
      { v: 1, id: 2, op: "start", params: {} },
      { v: 1, id: 3, op: "start", params: { handle: "h" } },
    ]);
  });

  it("rejects malformed envelopes", async () => {
    const result = lifecycle("running", "ok");
    const envelopes: Array<(id: number) => unknown> = [
      (id) => ({ v: 1, id: id + 1, ok: true, result }),
      (id) => ({ v: 2, id, ok: true, result }),
      (id) => ({ v: 1, id, ok: true, result, extra: 1 }),
      (id) => ({ v: 1, id, ok: true }),
      (id) => ({ v: 1, id, ok: true, result, error: { code: "x" } }),
      (id) => ({ v: 1, id, ok: false, result, error: { code: "x" } }),
      (id) => ({ v: 1, id, ok: false, error: { code: "Not Safe" } }),
      (id) => ({ v: 1, id, ok: false, error: { code: "x", detail: "y" } }),
      (id) => ({ v: 1, id, ok: true, result: { ...result, extra: 1 } }),
      () => "text",
    ];
    for (const [index, envelope] of envelopes.entries()) {
      const adapter = open(new FakeChild((request, self) => self.send(envelope(request.id))));
      await expect(failureCode(adapter.status("h")), `case ${index}`).resolves.toBe(
        "protocol_invalid",
      );
    }
  });

  it("passes a peer error code through and stays usable", async () => {
    const child = new FakeChild((request, self) => {
      if (request.id > 1) return self.ok(request, lifecycle("running", "ok"));
      self.send({ v: 1, id: request.id, ok: false, error: { code: "hello_required" } });
    });
    const adapter = open(child);
    await expect(failureCode(adapter.status("h"))).resolves.toBe("hello_required");
    await expect(adapter.status("h")).resolves.toMatchObject({ state: "running" });
  });

  it("times out and keeps the unanswered request outstanding", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
    const adapter = open(new FakeChild());
    const status = failureCode(adapter.status("h"));
    await vi.advanceTimersByTimeAsync(3_000);
    await expect(status).resolves.toBe("adapter_timeout");
    await expect(failureCode(adapter.status("h"))).resolves.toBe("operation_busy");
  });

  it("fails when the child exits before answering", async () => {
    const adapter = open(new FakeChild((_request, self) => self.exit()));
    await expect(failureCode(adapter.status("h"))).resolves.toBe("adapter_unavailable");
  });

  it("fails on an over-limit frame and then reports the pipe unavailable", async () => {
    const child = new FakeChild((_request, self) => {
      self.stdout.write(Buffer.alloc(MAX_FRAME_BYTES + 1, "x"));
    });
    const adapter = open(child);
    await expect(failureCode(adapter.status("h"))).resolves.toBe("protocol_invalid");
    expect(child.stdout.destroyed).toBe(true);
  });

  it("fails on an unterminated final frame", async () => {
    const child = new FakeChild((_request, self) => {
      self.stdout.write('{"v":1');
      self.exit();
    });
    await expect(failureCode(open(child).status("h"))).resolves.toBe("protocol_invalid");
  });

  it("refuses an over-limit request before writing it", async () => {
    const child = new FakeChild();
    const handle = "h".repeat(MAX_FRAME_BYTES);
    await expect(failureCode(open(child).status(handle))).resolves.toBe("protocol_invalid");
    expect(child.requests).toEqual([]);
  });
});

describe("begin and poll", () => {
  it("polls without blocking and allows one outstanding request", async () => {
    const child = new FakeChild();
    const adapter = open(child);
    const pending = await adapter.beginStart();
    expect(adapter.pollLifecycle(pending)).toBeNull();
    await expect(adapter.dispatchStart()).resolves.toMatchObject({
      kind: "before_dispatch",
      failure: { code: "operation_busy" },
    });
    child.ok(child.requests[0]!, lifecycle("starting", "gateway_starting"));
    await tick();
    expect(adapter.pollLifecycle(pending)).toMatchObject({ state: "starting" });
    expect(() => adapter.pollLifecycle(pending)).toThrow("protocol_invalid");
  });

  it("keeps the caller's deadline and leaves expiry to the caller", async () => {
    const adapter = open(new FakeChild());
    const deadline = performance.now() + 20;
    const dispatch = await adapter.dispatchStopUntil("h", deadline);
    expect(dispatch).toEqual({ kind: "dispatched", pending: { id: 1, deadline } });
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(adapter.pollLifecycle({ id: 1, deadline })).toBeNull();
  });

  it("reports a closed pipe from poll", async () => {
    const child = new FakeChild();
    const adapter = open(child);
    const dispatch = await adapter.beginStatusUntil("h", performance.now() + 1_000);
    if (dispatch.kind !== "dispatched") throw new Error(dispatch.kind);
    child.exit();
    await tick();
    expect(() => adapter.pollLifecycle(dispatch.pending)).toThrow("adapter_unavailable");
  });

  it("separates certain and uncertain dispatch failures", async () => {
    const late = open(new FakeChild());
    await expect(late.dispatchStopUntil("h", performance.now() - 1)).resolves.toMatchObject({
      kind: "dispatch_uncertain",
      pending: { id: 1 },
      failure: { code: "adapter_timeout" },
    });

    const closed = open(new FakeChild());
    await closed.shutdown();
    await expect(closed.dispatchStart()).resolves.toMatchObject({
      kind: "before_dispatch",
      failure: { code: "adapter_unavailable" },
    });
  });
});

describe("blocked pipe", () => {
  it("makes a write obey its deadline", async () => {
    const child = stalled("", [], { cwd: "/", env: process.env, stdio: ["pipe", "pipe", "pipe"] });
    const payload = Buffer.alloc(8 * 1024 * 1024, "x");
    const started = performance.now();
    await expect(failureCode(writeDeadline(child.stdin!, payload, started + 100))).resolves.toBe(
      "adapter_timeout",
    );
    expect(performance.now() - started).toBeLessThan(1_000);
    expect(child.stdin!.destroyed).toBe(true);
  });

  it("kills a child that outlives stdin on shutdown", async () => {
    const adapter = PipeAdapter.spawn(INTERPRETER, { spawnChild: stalled });
    const child = children.at(-1)!;
    const started = performance.now();
    await adapter.shutdown();
    expect(child.signalCode).toBe("SIGKILL");
    expect(performance.now() - started).toBeGreaterThanOrEqual(1_900);
  });
});

describe("operations", () => {
  const answering = (result: unknown) =>
    new FakeChild((request, self) =>
      self.ok(request, request.op === "hello" ? hello() : result),
    );

  it("sends hello with a null workspace and returns the result", async () => {
    const child = answering(null);
    await expect(open(child).hello("/c/config.json")).resolves.toEqual(hello());
    expect(child.requests[0]!.params).toEqual({ config_path: "/c/config.json", workspace: null });
  });

  it("checks the hello result", async () => {
    const cases: Array<[Record<string, unknown>, string]> = [
      [{ protocol_version: 2 }, "protocol_version_unsupported"],
      [{ protocol_version: "1" }, "protocol_invalid"],
      [{ backend_version: "0.4.0" }, "backend_version_unsupported"],
      [{ python_executable: "/other/python" }, "interpreter_mismatch"],
      [{ capabilities: [] }, "backend_capability_unsupported"],
      [{ config_path: "config.json" }, "protocol_invalid"],
      [{ workspace: "workspace" }, "protocol_invalid"],
      [{ extra: true }, "protocol_invalid"],
    ];
    for (const [overrides, code] of cases) {
      const child = new FakeChild((request, self) => self.ok(request, hello(overrides)));
      await expect(failureCode(open(child).hello("/c/config.json")), code).resolves.toBe(code);
    }
  });

  it("requires identity-bound stop on macOS", async () => {
    const adapter = open(answering(null), { platform: "darwin" });
    await expect(failureCode(adapter.hello("/c/config.json"))).resolves.toBe(
      "backend_capability_unsupported",
    );
  });

  it("connects to a foreground gateway only when advertised", async () => {
    const silent = new FakeChild();
    await expect(open(silent).connectForeground()).resolves.toBeNull();
    expect(silent.requests).toEqual([]);

    const connecting = lifecycle(
      "starting",
      "gateway_external_connecting",
      FOREGROUND_CONNECTION_HANDLE,
      "http://127.0.0.1:8765",
    );
    for (const [result, expected] of [
      [lifecycle("stopped", "gateway_external_offline", null), null],
      [connecting, connecting],
    ] as const) {
      const adapter = open(answering(result));
      await adapter.hello("/c/config.json");
      await expect(adapter.connectForeground()).resolves.toEqual(expected);
    }

    const adapter = open(answering(lifecycle("running", "gateway_ready")));
    await adapter.hello("/c/config.json");
    await expect(failureCode(adapter.connectForeground())).resolves.toBe("protocol_invalid");
  });

  it("returns bootstrap and stop results", async () => {
    const bootstrap = { origin: "http://127.0.0.1:1", secret: "s", ws_url: "ws://127.0.0.1:1/" };
    await expect(open(answering(bootstrap)).bootstrap("h")).resolves.toEqual(bootstrap);
    await expect(failureCode(open(answering({ origin: "x" })).bootstrap("h"))).resolves.toBe(
      "protocol_invalid",
    );
    const stopped = lifecycle("stopped", "gateway_stopped");
    await expect(open(answering(stopped)).stop("h")).resolves.toEqual(stopped);
  });

  it("checks the prepared default config path", async () => {
    const adapter = open(answering({ config_path: "/home/.kohaku/config.json" }));
    await expect(
      adapter.prepareDefaultConfig("/home//.kohaku/./config.json"),
    ).resolves.toBeUndefined();
    await expect(failureCode(adapter.prepareDefaultConfig("/other.json"))).resolves.toBe(
      "config_invalid",
    );

    const old = new FakeChild((request, self) => {
      self.send({ v: 1, id: request.id, ok: false, error: { code: "operation_unsupported" } });
    });
    await expect(failureCode(open(old).prepareDefaultConfig("/c.json"))).resolves.toBe(
      "default_config_backend_unsupported",
    );
  });
});
