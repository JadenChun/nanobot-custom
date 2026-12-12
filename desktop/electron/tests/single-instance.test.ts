import { type ChildProcess, spawn } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { App } from "electron";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  acquire,
  createPendingFocus,
  type SingleInstanceDeps,
} from "../src/main/single-instance";

// The wiring passes the real Electron app; this fails to compile if it stops fitting.
const _fits = (app: App): SingleInstanceDeps["app"] => app;

let root: string;

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "si-"));
});

afterEach(() => {
  rmSync(root, { recursive: true, force: true });
});

function fakeApp(locked = true) {
  let secondInstance: (() => void) | undefined;
  return {
    requestSingleInstanceLock: vi.fn(() => locked),
    on: vi.fn((_event: "second-instance", listener: () => void) => (secondInstance = listener)),
    launchAgain: () => secondInstance?.(),
  };
}

function deps(app = fakeApp()) {
  return { app, focus: vi.fn() } satisfies SingleInstanceDeps;
}

describe("single instance", () => {
  it("is primary with the lock, and focuses on a second launch", () => {
    const options = deps();
    expect(acquire(options)).toEqual({ kind: "primary" });
    expect(options.focus).not.toHaveBeenCalled();
    options.app.launchAgain();
    expect(options.focus).toHaveBeenCalledTimes(1);
  });

  it("applies a second launch that arrived before there was a window", () => {
    const pending = createPendingFocus();
    const options = { ...deps(), focus: pending.focus };
    acquire(options);
    options.app.launchAgain();
    options.app.launchAgain();
    const reveal = vi.fn();
    pending.attach(reveal);
    expect(reveal).toHaveBeenCalledOnce();
    options.app.launchAgain();
    expect(reveal).toHaveBeenCalledTimes(2);
  });

  it("reveals nothing on attach without an earlier second launch", () => {
    const reveal = vi.fn();
    createPendingFocus().attach(reveal);
    expect(reveal).not.toHaveBeenCalled();
  });

  it("is secondary when Electron's lock is taken", () => {
    const options = deps(fakeApp(false));
    expect(acquire(options)).toEqual({ kind: "secondary" });
    expect(options.app.on).not.toHaveBeenCalled();
  });
});

// The lock is Chromium's, so only real processes can show that it is held until its owner is
// gone.
const canRunElectron =
  process.platform === "darwin" || !!(process.env.DISPLAY ?? process.env.WAYLAND_DISPLAY);

describe.runIf(canRunElectron)("Electron's single-instance lock", () => {
  const children: ChildProcess[] = [];

  afterEach(async () => {
    await Promise.all(children.splice(0).map((child) => stop(child)));
  });

  const script = `
    const { app } = require("electron");
    app.setPath("userData", process.env.LOCK_TEST_DIR);
    app.dock?.hide();
    setTimeout(() => app.exit(1), 20000);
    if (!app.requestSingleInstanceLock()) {
      process.stdout.write("secondary\\n", () => app.exit(0));
    } else {
      app.on("second-instance", () => process.stdout.write("second-instance\\n"));
      app.whenReady().then(() => process.stdout.write("primary\\n"));
    }
  `;

  function launch() {
    const main = join(root, "main.cjs");
    writeFileSync(main, script);
    const env: NodeJS.ProcessEnv = { ...process.env, HOME: root, LOCK_TEST_DIR: join(root, "data") };
    delete env.ELECTRON_RUN_AS_NODE;
    const binary = createRequire(import.meta.url)("electron") as unknown as string;
    const child = spawn(binary, ["--use-mock-keychain", main], {
      env,
      stdio: ["ignore", "pipe", "ignore"],
    });
    children.push(child);
    let output = "";
    child.stdout!.on("data", (chunk) => (output += chunk));
    return { child, said: (line: string) => vi.waitFor(() => expect(output).toContain(line), 15000) };
  }

  async function stop(child: ChildProcess): Promise<void> {
    // Never signal without a pid: Node's kill() would target pid 0 (the whole process group).
    if (child.pid === undefined || child.exitCode !== null || child.signalCode !== null) return;
    const exited = new Promise((done) => child.once("exit", done));
    child.kill("SIGKILL");
    await exited;
  }

  it("is held until its owner is gone", { timeout: 60000 }, async () => {
    const owner = launch();
    await owner.said("primary");
    await launch().said("secondary");
    await owner.said("second-instance");
    await stop(owner.child);
    await launch().said("primary");
  });
});
