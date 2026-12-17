// Drives the built Electron app against a real managed gateway. Everything lives in a temporary
// directory: HOME, XDG dirs, Electron user data, config and ports. The main process is driven
// through its inspector, with smoke-hook.cjs preloaded. The only processes signalled are the Electron children spawned here.
//
// Needs `bun run build`, `../ui/dist`, `.venv` and `kohaku/web/dist`, and opens a window.
// KOHAKU_SMOKE_PYTHON runs an installed backend, with its own WebUI, instead of the checkout's.
import { execFile, execFileSync, spawn, type ChildProcess } from "node:child_process";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { createRequire } from "node:module";
import { connect, createServer } from "node:net";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { PipeAdapter } from "../src/main/adapter";

const APP = fileURLToPath(new URL("..", import.meta.url)).replace(/\/$/, "");
const REPO = resolve(APP, "..", "..");
const INSTALLED_PYTHON = process.env.KOHAKU_SMOKE_PYTHON;
const INTERPRETER = INSTALLED_PYTHON ?? join(REPO, ".venv", "bin", "python");
const HOOK = join(APP, "tests", "smoke-hook.cjs");
const ELECTRON = createRequire(import.meta.url)("electron") as unknown as string;
const MACOS = process.platform === "darwin";

for (const [what, path] of [
  ["the built app (bun run build)", join(APP, "dist", "main", "index.js")],
  ["the setup UI (cd ../ui && bun run build)", join(APP, "..", "ui", "dist", "index.html")],
  ["the interpreter", INTERPRETER],
  ...(INSTALLED_PYTHON
    ? []
    : [["the built WebUI", join(REPO, "kohaku", "web", "dist", "index.html")] as const]),
] as const) {
  if (!existsSync(path)) throw new Error(`the smoke test needs ${what}: ${path}`);
}

const sleep = (milliseconds: number) => new Promise((done) => setTimeout(done, milliseconds));

async function until<T>(
  probe: () => T | Promise<T>,
  what: string,
  milliseconds = 30_000,
): Promise<NonNullable<T>> {
  const deadline = Date.now() + milliseconds;
  let failure: unknown;
  while (Date.now() < deadline) {
    try {
      const value = await probe();
      if (value) return value as NonNullable<T>;
    } catch (error) {
      failure = error;
    }
    await sleep(100);
  }
  throw new Error(`timed out: ${what}${failure ? ` (${String(failure)})` : ""}`);
}

async function freePort(taken: number[]): Promise<number> {
  for (;;) {
    const port = await new Promise<number>((done, fail) => {
      const server = createServer();
      server.once("error", fail);
      server.listen(0, "127.0.0.1", () => {
        const { port } = server.address() as { port: number };
        server.close(() => done(port));
      });
    });
    // 8765 belongs to a real installation.
    if (port !== 8765 && !taken.includes(port)) return port;
  }
}

const listening = (port: number) =>
  new Promise<boolean>((done) => {
    const socket = connect(port, "127.0.0.1");
    socket.once("connect", () => (socket.destroy(), done(true)));
    socket.once("error", () => done(false));
  });

type Process = { pid: number; ppid: number; command: string };

/** Read-only. */
function processes(): Process[] {
  return execFileSync("ps", ["-axww", "-o", "pid=,ppid=,command="], { encoding: "utf8" })
    .split("\n")
    .flatMap((line) => {
      const match = /^\s*(\d+)\s+(\d+)\s+(.*)$/.exec(line);
      return match ? [{ pid: Number(match[1]), ppid: Number(match[2]), command: match[3]! }] : [];
    });
}

let root: string;
let home: string;
let config: string;
let secret: string;
let gatewayPort: number;
let websocketPort: number;
let env: Record<string, string>;

/** Every process ever seen below one of the app launches. */
const seen = new Map<number, string>();
const apps: App[] = [];

function recordDescendants(): void {
  const all = processes();
  const parents = new Set(
    apps.flatMap(({ child }) => (child.exitCode === null && child.pid ? [child.pid] : [])),
  );
  for (let grew = true; grew; ) {
    grew = false;
    for (const { pid, ppid, command } of all) {
      if (!parents.has(ppid) || parents.has(pid)) continue;
      parents.add(pid);
      seen.set(pid, command);
      grew = true;
    }
  }
}

/** Processes of this run that still exist: seen below the app, or naming the temporary root. */
function leftovers(): Process[] {
  return processes().filter(
    ({ pid, command }) => command.includes(root) || seen.get(pid) === command,
  );
}

const gatewayProcesses = () =>
  processes().filter(
    ({ command }) => command.includes("kohaku.desktop.gateway_child") && command.includes(config),
  );

type Exit = { code: number | null; signal: NodeJS.Signals | null };

class App {
  output = "";
  readonly exited: Promise<Exit>;
  private socket: WebSocket | null = null;
  private nextId = 0;
  private readonly replies = new Map<number, (message: any) => void>();

  private constructor(readonly child: ChildProcess) {
    const collect = (chunk: Buffer) => void (this.output += chunk.toString());
    child.stdout!.on("data", collect);
    child.stderr!.on("data", collect);
    this.exited = new Promise((done) => {
      child.once("exit", (code, signal) => done({ code, signal }));
    });
  }

  static spawn(args: string[]): App {
    const child = spawn(ELECTRON, args, { cwd: root, env, stdio: ["ignore", "pipe", "pipe"] });
    if (child.pid === undefined) throw new Error("electron did not start");
    const app = new App(child);
    apps.push(app);
    return app;
  }

  static switches(): string[] {
    return [
      "--use-fake-device-for-media-stream",
      "--use-mock-keychain",
      ...(MACOS ? [] : ["--password-store=basic"]),
    ];
  }

  /** The app with the hook, once its inspector and window are up. */
  static async launch(): Promise<App> {
    const app = App.spawn(["--inspect=127.0.0.1:0", ...App.switches(), "-r", HOOK, APP]);
    const url = await until(
      () => /Debugger listening on (ws:\/\/\S+)/.exec(app.output)?.[1],
      `the inspector: ${app.output}`,
    );
    const socket = new WebSocket(url);
    await new Promise((done, fail) => {
      socket.addEventListener("open", done, { once: true });
      socket.addEventListener("error", fail, { once: true });
    });
    socket.addEventListener("message", (event) => {
      const message = JSON.parse(String(event.data));
      app.replies.get(message.id)?.(message);
    });
    app.socket = socket;
    await until(
      () => app.main(`require("electron").BrowserWindow.getAllWindows().length === 1`),
      "the window",
    );
    return app;
  }

  /** Evaluates in the main process. */
  async main<T = any>(expression: string): Promise<T> {
    const id = ++this.nextId;
    const reply = await new Promise<any>((done, fail) => {
      const timer = setTimeout(() => fail(new Error(`no reply: ${expression}`)), 20_000);
      this.replies.set(id, (message) => (clearTimeout(timer), done(message)));
      this.socket!.send(
        JSON.stringify({
          id,
          method: "Runtime.evaluate",
          params: {
            expression,
            awaitPromise: true,
            returnByValue: true,
            includeCommandLineAPI: true,
          },
        }),
      );
    });
    this.replies.delete(id);
    const { error, result } = reply;
    if (error || result.exceptionDetails) {
      throw new Error(JSON.stringify(error ?? result.exceptionDetails.exception));
    }
    return result.result.value as T;
  }

  window<T = any>(expression: string): Promise<T> {
    return this.main<T>(
      `(({ BrowserWindow }) => {
        const w = BrowserWindow.getAllWindows()[0];
        return ${expression};
      })(require("electron"))`,
    );
  }

  /** Evaluates in the page, as if from a user gesture. */
  page<T = any>(expression: string): Promise<T> {
    return this.window<T>(`w.webContents.executeJavaScript(${JSON.stringify(expression)}, true)`);
  }

  trayLabel(): Promise<string | null> {
    return this.main(`globalThis.__smoke.trayMenu?.[0].label ?? null`);
  }

  /** An attached inspector would hold the process open after it asks to exit. */
  detach(): void {
    this.socket?.close();
    this.socket = null;
  }

  async exit(milliseconds = 40_000): Promise<Exit> {
    let timer: NodeJS.Timeout | undefined;
    const late = new Promise<never>((_done, fail) => {
      timer = setTimeout(() => fail(new Error(`still running: ${this.output}`)), milliseconds);
    });
    try {
      return await Promise.race([this.exited, late]);
    } finally {
      clearTimeout(timer);
    }
  }
}

/** Waits for the real WebUI to have rendered its composer. */
async function chatLoaded(app: App): Promise<void> {
  await until(
    async () =>
      (await app.window(`w.webContents.getURL()`)).startsWith(
        `http://127.0.0.1:${websocketPort}/`,
      ) && (await app.page(`document.querySelector("textarea") !== null`)),
    "the chat page",
    60_000,
  );
}

async function assertGatewayGone(): Promise<void> {
  await until(() => gatewayProcesses().length === 0, "the gateway to exit", 15_000);
  await until(async () => !(await listening(websocketPort)), "the port to close", 5_000);
  expect(await listening(gatewayPort)).toBe(false);
}

beforeAll(async () => {
  // Short, because macOS limits socket paths to about 100 bytes.
  root = realpathSync(mkdtempSync("/tmp/ks-"));
  home = join(root, "home");
  for (const name of ["home", "tmp", "data", "rt", "xdg-config", "xdg-data", "xdg-cache", "ws"]) {
    mkdirSync(join(root, name), { mode: 0o700 });
  }
  mkdirSync(join(root, "xdg-state"), { mode: 0o700 });

  // Nothing is inherited but what a program needs to run and to reach the display.
  env = {
    PATH: process.env.PATH!,
    LANG: "en_US.UTF-8",
    HOME: home,
    CFFIXED_USER_HOME: home,
    TMPDIR: join(root, "tmp"),
    XDG_CONFIG_HOME: join(root, "xdg-config"),
    XDG_DATA_HOME: join(root, "xdg-data"),
    XDG_CACHE_HOME: join(root, "xdg-cache"),
    XDG_STATE_HOME: join(root, "xdg-state"),
    XDG_RUNTIME_DIR: join(root, "rt"),
    KOHAKU_DESKTOP_TEST_USER_DATA: join(root, "data"),
  };
  for (const name of ["DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS"]) {
    if (process.env[name]) env[name] = process.env[name];
  }
  const wayland = process.env.WAYLAND_DISPLAY;
  if (wayland) env.WAYLAND_DISPLAY = resolve(process.env.XDG_RUNTIME_DIR ?? "/", wayland);

  // The config the app itself would create, then pointed at ports and a provider of our own.
  config = join(home, ".kohaku", "config.json");
  const adapter = PipeAdapter.spawn(INTERPRETER, {
    spawnChild: (command, args, options) => spawn(command, args, { ...options, env }),
  });
  try {
    await adapter.prepareDefaultConfig(config);
  } finally {
    await adapter.shutdown();
  }
  gatewayPort = await freePort([]);
  websocketPort = await freePort([gatewayPort]);
  const value = JSON.parse(readFileSync(config, "utf8"));
  secret = value.channels.websocket.tokenIssueSecret;
  value.gateway.port = gatewayPort;
  value.channels.websocket.port = websocketPort;
  value.agents = {
    defaults: { provider: "custom", model: "test-model", workspace: join(root, "ws") },
  };
  value.providers = { custom: { apiKey: "test-only", apiBase: "http://127.0.0.1:9/v1" } };
  writeFileSync(config, JSON.stringify(value), { mode: 0o600 });
});

afterAll(async () => {
  for (const app of apps) {
    app.detach();
    const { child } = app;
    if (child.pid === undefined || child.exitCode !== null || child.signalCode !== null) continue;
    // Lets the app stop its gateway; force only if it does not.
    child.kill("SIGTERM");
    await app.exit(35_000).catch(() => child.kill("SIGKILL"));
  }
  if (gatewayProcesses().length > 0) {
    // A failed run: the backend's own identity-checked stop, for this config only.
    const stop = ["-I", "-m", "kohaku", "gateway", "stop", "-c", config];
    await promisify(execFile)(INTERPRETER, stop, { env, cwd: root, timeout: 30_000 }).catch(
      () => {},
    );
  }
  await until(() => leftovers().length === 0, "all processes to exit", 15_000).catch(() => {});
  const remaining = leftovers();
  if (remaining.length === 0) rmSync(root, { recursive: true, force: true });
  expect(remaining, `left running, files kept in ${root}`).toEqual([]);
});

describe("built app", () => {
  it("answers --version and --check-install", async () => {
    for (const [flag, line] of [
      ["--version", /^kohaku-desktop \d+\.\d+\.\d+$/m],
      ["--check-install", /^kohaku-desktop install metadata available$/m],
    ] as const) {
      const app = App.spawn([APP, flag]);
      expect((await app.exit()).code, flag).toBe(0);
      expect(app.output).toMatch(line);
    }
  });

  it("runs from setup to chat and quits from the tray", async () => {
    const app = await App.launch();
    expect(await app.main(`require("electron").app.getPath("userData")`)).toBe(join(root, "data"));

    // The setup page.
    await until(() => app.page(`typeof window.kohakuSetup === "object"`), "the setup bridge");
    expect(await app.page(`typeof window.kohakuDesktop`)).toBe("undefined");
    const state = () => app.page(`window.kohakuSetup.invoke("desktop_state")`);
    expect(await state()).toMatchObject({
      state: "setup",
      ...(MACOS ? { tray_available: true } : {}),
    });
    // The macOS status icon exists only while the gateway runs.
    if (MACOS) expect(await app.trayLabel()).toBeNull();
    else expect(await app.trayLabel()).toBe("Setup required");

    const selected = await app.page(
      `window.kohakuSetup.invoke("select_backend", ${JSON.stringify({
        configPath: config,
        interpreterPath: INTERPRETER,
        workspace: null,
      })})`,
    );
    expect(selected).toMatchObject({ state: expect.stringMatching(/starting|running/) });

    // The chat page of the real WebUI.
    await chatLoaded(app);
    await until(async () => (await app.trayLabel()) === "Running", "the tray label");
    recordDescendants();
    expect(gatewayProcesses()).toHaveLength(1);
    // Functions cannot be returned from the page, so the bridge is described there.
    expect(
      await app.page(
        `Object.fromEntries(Object.entries(window.kohakuDesktop).map(
           ([name, value]) => [name, typeof value === "function" ? "function" : value]))`,
      ),
    ).toEqual({
      shell: "electron",
      platform: process.platform,
      windowControlsOverlay: true,
      setTheme: "function",
    });
    expect(await app.page(`typeof window.kohakuSetup`)).toBe("undefined");

    // Close hides; a second launch reveals.
    await app.page(
      `window.__events = [];
       for (const name of ["hide", "show"]) {
         window.addEventListener("nanobot:desktop-" + name, () => window.__events.push(name));
       }`,
    );
    // Linux always creates a tray, but hides only where a tray host is registered; otherwise it
    // minimizes, which needs a window manager.
    if (!MACOS) {
      await until(() => app.main(`globalThis.__smoke.trayHost !== null`), "the tray-host query");
    }
    const canHide = MACOS || (await app.main<boolean>(`globalThis.__smoke.trayHost`));
    await app.window(`w.close()`);
    await until(
      () => app.window(canHide ? `!w.isVisible()` : `w.isMinimized()`),
      "the window to be put away",
    );
    expect(await app.page(`window.__events`)).toContain("hide");

    const second = App.spawn([...App.switches(), APP]);
    expect((await second.exit()).code).toBe(0);
    await until(() => app.window(`w.isVisible() && !w.isMinimized()`), "the window to return");
    await until(async () => (await app.page(`window.__events`)).includes("show"), "the show event");

    // The same by the tray's Open Chat.
    await app.window(`w.close()`);
    await until(() => app.window(`!w.isVisible() || w.isMinimized()`), "the window to be put away");
    await app.main(`void globalThis.__smoke.trayMenu.find((item) => item.id === "open").click()`);
    await until(() => app.window(`w.isVisible() && !w.isMinimized()`), "the window to return");

    // The microphone: asked once on the first chat load, and again by the request handler when
    // the page wants audio, although the check handler had answered no. Asserted on macOS.
    const microphone = `navigator.mediaDevices.getUserMedia({ audio: true }).then(
      (stream) => (stream.getTracks().forEach((track) => track.stop()), "granted"),
      (error) => error.name)`;
    if (MACOS) {
      const asks = () => app.main<number>(`globalThis.__smoke.micAsks`);
      expect(await asks()).toBe(1);
      expect(await app.page(microphone)).toBe("NotAllowedError");
      expect(await asks()).toBe(2);
      await app.main(`void (globalThis.__smoke.micStatus = "granted")`);
      expect(await app.page(microphone)).toBe("granted");
      expect(await asks()).toBe(2);
    }
    const camera = `navigator.mediaDevices.getUserMedia({ video: true }).then(
      () => "granted",
      (error) => error.name)`;
    expect(await app.page(camera)).toBe("NotAllowedError");

    // A real click on an external link goes to the system browser.
    await app.page(
      `const link = Object.assign(document.createElement("a"), {
         href: "https://example.invalid/smoke", target: "_blank", textContent: "smoke",
       });
       link.style.cssText = "position:fixed;left:0;top:0;width:120px;height:60px;z-index:2147483647";
       document.body.append(link);`,
    );
    await sleep(300);
    for (const type of ["mouseDown", "mouseUp"]) {
      await app.window(
        `w.webContents.sendInputEvent({ type: "${type}", x: 20, y: 20, button: "left", clickCount: 1 })`,
      );
    }
    await until(
      async () => (await app.main(`globalThis.__smoke.external`)).length > 0,
      "the external link",
      5_000,
    );
    expect(await app.main(`globalThis.__smoke.external`)).toEqual(["https://example.invalid/smoke"]);

    // Neither page logged an error, and the credential was never printed. The probe shows that
    // messages from the chat page are being collected at all.
    await app.page(`console.info("smoke-probe")`);
    await sleep(2_000);
    const messages: Array<{ level: string; message: string; page: string }> = await app.main(
      `globalThis.__smoke.console`,
    );
    expect(messages.map((message) => message.message)).toContain("smoke-probe");
    expect(messages.filter((message) => message.level === "error")).toEqual([]);
    expect(app.output).not.toContain(secret);

    recordDescendants();
    await app.main(
      `void setTimeout(() => globalThis.__smoke.trayMenu.find((item) => item.id === "quit").click(), 100)`,
    );
    app.detach();
    expect(await app.exit()).toEqual({ code: 0, signal: null });
    await assertGatewayGone();
  });

  it("applies the theme chosen in Settings to every page after a restart", async () => {
    type Theme = "light" | "dark";
    const { background } = JSON.parse(
      readFileSync(join(APP, "..", "ui", "dist", "theme.json"), "utf8"),
    ) as { background: Record<Theme, string> };
    // XDG_CONFIG_HOME is set for this run, and the app prefers it on macOS too.
    const settings = join(root, "xdg-config", "kohaku-desktop");
    const saved = join(settings, "theme");

    /** What the window and its current page show. */
    const look = async (app: App) => ({
      window: (await app.window<string>(`w.getBackgroundColor()`)).toLowerCase(),
      ...(await app.page(
        `({
           dark: document.documentElement.classList.contains("dark"),
           prefersDark: matchMedia("(prefers-color-scheme: dark)").matches,
           page: getComputedStyle(document.body).backgroundColor,
         })`,
      )),
    });
    const expected = (theme: Theme) => {
      const channels = [1, 3, 5].map((at) => parseInt(background[theme].slice(at, at + 2), 16));
      return {
        window: background[theme],
        dark: theme === "dark",
        prefersDark: theme === "dark",
        page: `rgb(${channels.join(", ")})`,
      };
    };
    const startupPage = (app: App) =>
      until(
        () =>
          app.page(
            `typeof window.kohakuSetup === "object" && document.querySelector("#splash") !== null`,
          ),
        "the startup page",
      );
    const choose = async (app: App, theme: Theme) => {
      await app.page(`void (location.hash = "#/settings?section=appearance")`);
      await until(
        () =>
          app.page(
            `(() => {
               const button = [...document.querySelectorAll("button")].find(
                 (candidate) => candidate.textContent.trim() === "LightDark",
               );
               button?.click();
               return button !== undefined;
             })()`,
          ),
        "the theme control",
      );
      await until(() => existsSync(saved) && readFileSync(saved, "utf8") === theme, "the save");
      expect(statSync(saved).mode & 0o777).toBe(0o600);
      await expect.poll(() => look(app), { timeout: 5_000 }).toEqual(expected(theme));
    };
    const stop = async (app: App) => {
      recordDescendants();
      app.detach();
      app.child.kill("SIGTERM");
      expect(await app.exit()).toEqual({ code: 0, signal: null });
      await assertGatewayGone();
    };

    // Nothing is saved until the user chooses.
    let app = await App.launch();
    await chatLoaded(app);
    expect(existsSync(join(settings, "preferences.json"))).toBe(true);
    expect(existsSync(saved)).toBe(false);
    const initial: Theme = (await look(app)).dark ? "dark" : "light";
    const other: Theme = initial === "dark" ? "light" : "dark";
    expect(await look(app)).toEqual(expected(initial));
    await choose(app, other);
    await stop(app);

    // First against the system's theme, then back.
    for (const [theme, next] of [
      [other, initial],
      [initial, null],
    ] as const) {
      app = await App.launch();
      await startupPage(app);
      expect(await look(app), `${theme} startup page`).toEqual(expected(theme));
      await chatLoaded(app);
      expect(await look(app), `${theme} chat page`).toEqual(expected(theme));
      if (next !== null) await choose(app, next);
      await stop(app);
    }
  }, 240_000);

  it("stops the gateway on SIGTERM", async () => {
    // The saved selection starts the gateway by itself.
    const app = await App.launch();
    await chatLoaded(app);
    recordDescendants();
    expect(gatewayProcesses()).toHaveLength(1);
    app.detach();
    app.child.kill("SIGTERM");
    expect(await app.exit()).toEqual({ code: 0, signal: null });
    await assertGatewayGone();
  });

  it("leaves no gateway behind on SIGINT while one is starting", async () => {
    const app = await App.launch();
    await until(() => gatewayProcesses().length > 0, "the gateway process", 30_000);
    recordDescendants();
    // A terminal's Ctrl+C signals the app's whole process group. The adapter, which the app
    // needs in order to stop the gateway, must not be in it. (No group is signalled here.)
    const group = (pid: number) =>
      execFileSync("ps", ["-o", "pgid=", "-p", String(pid)], { encoding: "utf8" }).trim();
    const adapters = processes().filter(
      ({ pid, command }) => seen.get(pid) === command && command.endsWith("-m kohaku.desktop"),
    );
    expect(adapters.length).toBeGreaterThan(0);
    for (const { pid } of adapters) expect(group(pid)).not.toBe(group(app.child.pid!));
    app.detach();
    app.child.kill("SIGINT");
    expect(await app.exit()).toEqual({ code: 0, signal: null });
    await assertGatewayGone();
    // Nothing may turn up late.
    await sleep(3_000);
    expect(gatewayProcesses()).toEqual([]);
  });
});
