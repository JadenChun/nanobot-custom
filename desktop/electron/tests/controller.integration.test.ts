// Drives the real controller and Python adapter through a real managed gateway, using a temporary
// HOME, config and ports. It only ever stops the gateway it started, and only through the
// adapter's identity-checked `stop`.
import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { PipeAdapter, type SpawnAdapterChild } from "../src/main/adapter";
import { Controller } from "../src/main/controller";
import { GatewayOrigin } from "../src/main/navigation";
import { load, type Roots } from "../src/main/preferences";
import type { ShellHost } from "../src/main/shell-host";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const INTERPRETER = process.env.KOHAKU_TEST_PYTHON ?? join(REPO, ".venv/bin/python");
const WEBUI = join(REPO, "kohaku/web/dist/index.html");

async function freePort(taken: number[]): Promise<number> {
  for (;;) {
    const port = await new Promise<number>((resolve, reject) => {
      const server = createServer();
      server.once("error", reject);
      server.listen(0, "127.0.0.1", () => {
        const { port } = server.address() as { port: number };
        server.close(() => resolve(port));
      });
    });
    // 8765 is the default of a real installation.
    if (port !== 8765 && !taken.includes(port)) return port;
  }
}

/** The command line of `pid`, or "" once it is gone. Sends no signal. */
function commandOf(pid: number): string {
  try {
    return execFileSync("ps", ["-o", "command=", "-p", String(pid)], { encoding: "utf8" }).trim();
  } catch {
    return "";
  }
}

async function until(done: () => boolean, milliseconds: number, what: () => string) {
  const deadline = Date.now() + milliseconds;
  while (!done()) {
    if (Date.now() > deadline) throw new Error(`timed out: ${what()}`);
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
}

describe.skipIf(!existsSync(INTERPRETER) || !existsSync(WEBUI))(
  "controller with a real gateway",
  { timeout: 150_000 },
  () => {
    let home: string;
    let roots: Roots;
    let config: string;
    let workspace: string;
    let gatewayPort: number;
    let websocketPort: number;
    let controller: Controller | undefined;
    let gatewayPid: number | undefined;
    let handle: string | undefined;
    const children: ChildProcess[] = [];

    // Nothing is inherited, so no real credential, proxy or XDG directory reaches the peer.
    const isolated: SpawnAdapterChild = (command, args, options) => {
      const env = {
        PATH: process.env.PATH,
        LANG: "en_US.UTF-8",
        HOME: home,
        TMPDIR: join(home, "tmp"),
        XDG_CONFIG_HOME: join(home, "xdg-config"),
        XDG_DATA_HOME: join(home, "xdg-data"),
        XDG_CACHE_HOME: join(home, "xdg-cache"),
        XDG_STATE_HOME: join(home, "xdg-state"),
        XDG_RUNTIME_DIR: join(home, "xdg-runtime"),
      };
      const child = spawn(command, args, { ...options, env });
      children.push(child);
      return child;
    };

    const spawnAdapter = (interpreter: string): PipeAdapter => {
      const adapter = PipeAdapter.spawn(interpreter, { spawnChild: isolated });
      const poll = adapter.pollLifecycle.bind(adapter);
      // Remembered for cleanup if the test fails part way.
      adapter.pollLifecycle = (pending) => {
        const result = poll(pending);
        handle = result?.handle ?? handle;
        return result;
      };
      return adapter;
    };

    function recordedGatewayPid(): number | undefined {
      const run = join(home, "run");
      if (!existsSync(run)) return undefined;
      for (const name of readdirSync(run)) {
        if (!/^gateway.*\.json$/.test(name)) continue;
        const { pid } = JSON.parse(readFileSync(join(run, name), "utf8"));
        if (Number.isInteger(pid) && pid > 0) return pid;
      }
      return undefined;
    }

    beforeEach(async () => {
      home = realpathSync(mkdtempSync(join(tmpdir(), "kohaku-controller-it-")));
      for (const name of ["tmp", "workspace", "xdg-config", "xdg-runtime"]) {
        mkdirSync(join(home, name), { mode: 0o700 });
      }
      roots = {
        env: { HOME: home, XDG_CONFIG_HOME: join(home, "xdg-config") },
        platform: process.platform,
        bundleDirectories: [],
      };
      config = join(home, "config.json");
      workspace = join(home, "workspace");
      gatewayPort = await freePort([]);
      websocketPort = await freePort([gatewayPort]);
      writeFileSync(
        config,
        JSON.stringify({
          agents: { defaults: { provider: "custom", model: "test-model", workspace } },
          providers: { custom: { apiKey: "test-only", apiBase: "http://127.0.0.1:9/v1" } },
          gateway: { host: "127.0.0.1", port: gatewayPort },
          channels: {
            websocket: {
              enabled: true,
              host: "127.0.0.1",
              port: websocketPort,
              tokenIssueSecret: "test-only",
              websocketRequiresToken: true,
            },
          },
        }),
        { mode: 0o600 },
      );
    });

    afterEach(async () => {
      await controller?.dispose();
      gatewayPid ??= recordedGatewayPid();
      // A failed test may leave its gateway running; stop it by its own handle.
      if (gatewayPid !== undefined && commandOf(gatewayPid).includes(config) && handle) {
        const adapter = spawnAdapter(INTERPRETER);
        try {
          await adapter.hello(config);
          await adapter.stop(handle);
        } catch {
          // The leftover check below reports a gateway that is still running.
        } finally {
          await adapter.shutdown();
        }
      }
      const leftover = gatewayPid === undefined ? "" : commandOf(gatewayPid);
      for (const child of children.splice(0)) {
        if (child.pid !== undefined && child.exitCode === null) child.kill("SIGKILL");
      }
      rmSync(home, { recursive: true, force: true });
      expect(leftover).not.toContain(config);
    });

    it("selects, starts, loads chat, stops on quit and leaves no gateway behind", async () => {
      const gateway = new GatewayOrigin();
      const loaded: Array<{ url: string; allowed: string | undefined }> = [];
      const exits: number[] = [];
      const host: ShellHost = {
        revealWindow() {},
        showSetup() {},
        returnToSetup() {},
        // Stands in for the window: the chat page must be served at this moment.
        async loadChat(url) {
          const response = await fetch(new URL("/", url));
          if (!response.ok) throw new Error("chat page unavailable");
          loaded.push({ url, allowed: gateway.current?.origin });
        },
        isOnOrigin: (origin) => loaded.some((page) => new URL(page.url).origin === origin),
        notifyGatewayReady() {},
        setTrayStatus() {},
        exit: (code) => void exits.push(code),
      };
      controller = new Controller({
        host,
        gateway,
        initial: { preferences: null },
        roots,
        spawnAdapter,
      });
      const origin = `http://127.0.0.1:${websocketPort}`;

      const selected = await controller.select({
        config_path: config,
        interpreter_path: INTERPRETER,
        workspace: null,
      });
      expect(selected).toMatchObject({ state: "starting", effective_workspace: workspace });
      expect(load(roots)?.config_path).toBe(config);

      const describeState = () => JSON.stringify(controller?.snapshot());
      await until(() => loaded.length > 0, 90_000, describeState);
      await until(() => controller?.snapshot().state === "running", 10_000, describeState);

      gatewayPid = recordedGatewayPid();
      expect(gatewayPid).toBeDefined();
      expect(commandOf(gatewayPid!)).toContain("kohaku.desktop.gateway_child");
      expect(commandOf(gatewayPid!)).toContain(config);
      expect(loaded[0]).toEqual({ url: `${origin}/#/?bootstrapSecret=test-only`, allowed: origin });

      await controller.quit();
      await until(() => exits.length > 0, 40_000, describeState);

      expect(exits).toEqual([0]);
      await until(() => commandOf(gatewayPid!) === "", 10_000, () => commandOf(gatewayPid!));
      await expect(fetch(origin)).rejects.toThrow();
    });
  },
);
