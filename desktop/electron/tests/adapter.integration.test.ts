// Runs the real Python adapter for `hello` and shutdown only; no gateway is started.
import { spawn, type ChildProcess } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  BACKEND_CAPABILITY,
  BACKEND_VERSION,
  PipeAdapter,
  type SpawnAdapterChild,
} from "../src/main/adapter";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const INTERPRETER = process.env.KOHAKU_TEST_PYTHON ?? join(REPO, ".venv/bin/python");

describe.skipIf(!existsSync(INTERPRETER))("python desktop adapter", { timeout: 30_000 }, () => {
  let home: string;
  let child: ChildProcess | undefined;
  let adapter: PipeAdapter | undefined;

  // A temporary HOME keeps every `~` path of the peer away from real user state.
  const isolated: SpawnAdapterChild = (command, args, options) => {
    child = spawn(command, args, { ...options, env: { ...options.env, HOME: home } });
    return child;
  };

  beforeEach(() => {
    home = realpathSync(mkdtempSync(join(tmpdir(), "kohaku-adapter-it-")));
  });

  afterEach(async () => {
    await adapter?.shutdown();
    if (child?.pid !== undefined) child.kill("SIGKILL");
    rmSync(home, { recursive: true, force: true });
  });

  it("answers hello and exits cleanly on shutdown", async () => {
    const config = join(home, "config.json");
    const workspace = join(home, "workspace");
    mkdirSync(workspace);
    writeFileSync(
      config,
      JSON.stringify({
        agents: { defaults: { provider: "custom", model: "test-model" } },
        providers: { custom: { apiKey: "test-only", apiBase: "http://127.0.0.1:9/v1" } },
        gateway: { host: "127.0.0.1", port: 18_790 },
        channels: {
          websocket: {
            enabled: true,
            host: "127.0.0.1",
            port: 18_791,
            tokenIssueSecret: "test-only",
            websocketRequiresToken: true,
          },
        },
      }),
      { mode: 0o600 },
    );
    adapter = PipeAdapter.spawn(INTERPRETER, { spawnChild: isolated });

    const result = await adapter.hello(config, workspace);

    expect(result).toMatchObject({
      protocol_version: 1,
      backend_version: BACKEND_VERSION,
      python_executable: INTERPRETER,
      config_path: config,
      workspace,
    });
    expect(result.capabilities).toContain(BACKEND_CAPABILITY);
    await adapter.shutdown();
    expect(child?.exitCode).toBe(0);
    expect(child?.signalCode).toBeNull();
  });

  it("returns the peer's error code for a missing config", async () => {
    adapter = PipeAdapter.spawn(INTERPRETER, { spawnChild: isolated });

    await expect(adapter.hello(join(home, "missing.json"))).rejects.toMatchObject({
      code: "config_unavailable",
    });
  });
});
