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
import { createServer as createHttpServer } from "node:http";
import { connect, createServer } from "node:net";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import WebSocket from "ws";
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

function hasAgentBrowser(): boolean {
  try {
    execFileSync("agent-browser", ["--version"], { stdio: "ignore" });
    return true;
  } catch {
    return false;
  }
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
        // The browser host parks its views in a blank window of its own: skip it.
        const all = BrowserWindow.getAllWindows();
        const w = all.find((win) => /^(file|https?):/.test(win.webContents.getURL())) ?? all[0];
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

/** From the setup page or a saved selection to a chat page whose gateway knows the browser host. */
async function openBrowserHost(app: App) {
  // Alone, a scenario starts on the setup page; after the others a saved selection starts the
  // gateway by itself, and selecting again would be refused as busy.
  const selectIfNeeded = () =>
    app.page(
      `(async () => {
        if (typeof window.kohakuSetup !== "object") return "chat";
        const { state } = await window.kohakuSetup.invoke("desktop_state");
        if (state !== "setup") return state;
        await window.kohakuSetup.invoke("select_backend", ${JSON.stringify({
          configPath: config,
          interpreterPath: INTERPRETER,
          workspace: null,
        })});
        return "selected";
      })()`,
    );
  await until(() => selectIfNeeded().then(() => true, () => false), "the backend selection");
  await chatLoaded(app).catch(async (error) => {
    const state = await app.page(`window.kohakuSetup?.invoke("desktop_state")`).catch(() => null);
    throw new Error(`${error.message}: ${JSON.stringify(state)}`);
  });
  recordDescendants();
  const descriptorFile = join(home, ".kohaku", "run", "gateway.browser.json");
  const descriptor: { pid: number; url: string; token: string } = await until(
    () => (existsSync(descriptorFile) ? JSON.parse(readFileSync(descriptorFile, "utf8")) : null),
    "the browser descriptor",
  );
  const auth = { authorization: `Bearer ${descriptor.token}` };
  const openView = async (sessionKey: string) => {
    const created = await fetch(`${descriptor.url}/views`, {
      method: "POST",
      headers: { ...auth, "content-type": "application/json" },
      body: JSON.stringify({ session_key: sessionKey }),
    });
    expect(created.status).toBe(200);
    return (await created.json()) as { view_id: string; ws_url: string };
  };
  return { descriptorFile, descriptor, auth, openView };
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
        `(function describe(object) {
           return Object.fromEntries(Object.entries(object).map(([name, value]) => [
             name,
             typeof value === "function" ? "function"
               : value !== null && typeof value === "object" ? describe(value) : value,
           ]));
         })(window.kohakuDesktop)`,
      ),
    ).toEqual({
      shell: "electron",
      platform: process.platform,
      windowControlsOverlay: true,
      setTheme: "function",
      browser: {
        available: "function",
        place: "function",
        navigate: "function",
        takeControl: "function",
        onEvent: "function",
      },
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

  it.skipIf(!hasAgentBrowser())("gives the agent a browser view that the filter confines", async () => {
    const page = createHttpServer((_request, response) => {
      response.setHeader("content-type", "text/html");
      response.end(
        `<title>smoke page</title><button id="go" onclick="document.title='clicked'">Go</button>`,
      );
    });
    await new Promise<void>((done) => page.listen(0, "127.0.0.1", done));
    const pagePort = (page.address() as { port: number }).port;
    const agent = (...args: string[]) =>
      promisify(execFile)("agent-browser", ["--session", "ksmoke", ...args], {
        env,
        cwd: root,
        timeout: 30_000,
      });
    const app = await App.launch();
    try {
      // The controller handed the host to the gateway: one descriptor beside its state file.
      const { descriptorFile, descriptor, openView } = await openBrowserHost(app);
      expect(descriptor.pid).toBe(app.child.pid);
      expect(descriptor.url).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/);
      if (process.platform !== "win32") expect(statSync(descriptorFile).mode & 0o777).toBe(0o600);

      // Without the token the host answers nothing.
      expect((await fetch(`${descriptor.url}/views`, { method: "POST" })).status).toBe(401);
      const view = await openView("smoke:1");
      expect(view.ws_url).toMatch(/^ws:\/\/127\.0\.0\.1:\d+\/devtools\/page\//);

      // The real agent-browser, through the production filter.
      const opened = await agent("--cdp", view.ws_url, "open", `http://127.0.0.1:${pagePort}/`);
      expect(opened.stdout + opened.stderr).not.toMatch(/error/i);
      const snapshot = await agent("--cdp", view.ws_url, "snapshot");
      expect(snapshot.stdout).toMatch(/Go/);
      const ref = /button "Go".*?\[ref=(e\d+)\]/.exec(snapshot.stdout)?.[1];
      expect(ref, snapshot.stdout).toBeDefined();
      await agent("--cdp", view.ws_url, "click", `@${ref}`);
      expect((await agent("--cdp", view.ws_url, "get", "title")).stdout).toMatch(/clicked/);
      const shot = join(root, "tmp", "smoke.png");
      await agent("--cdp", view.ws_url, "screenshot", shot);
      expect(statSync(shot).size).toBeGreaterThan(100);
      const tabs = await agent("--cdp", view.ws_url, "tab", "list");
      // Exactly one tab: the view itself.
      expect(tabs.stdout.split("\n").filter((line) => /\[t\d+\]/.test(line)), tabs.stdout).toHaveLength(1);

      // Kohaku's own services are not reachable from the page, whatever the address.
      for (const target of [
        `http://127.0.0.1:${websocketPort}/`,
        `http://localhost:${websocketPort}/`,
        `http://[::1]:${websocketPort}/`,
        new URL(descriptor.url).origin + "/views",
        "file:///etc/hosts",
      ]) {
        const refused = await agent("--cdp", view.ws_url, "open", target).then(
          () => false,
          () => true,
        );
        expect(refused, target).toBe(true);
      }
      expect((await agent("--cdp", view.ws_url, "get", "url")).stdout).toContain(`:${pagePort}/`);
    } finally {
      await agent("close").catch(() => {});
      page.close();
    }
    recordDescendants();
    app.detach();
    app.child.kill("SIGTERM");
    expect(await app.exit()).toEqual({ code: 0, signal: null });
    await assertGatewayGone();
    // The descriptor is removed with the gateway.
    expect(existsSync(join(home, ".kohaku", "run", "gateway.browser.json"))).toBe(false);
  }, 180_000);

  // The capture gate for the floating preview: a view must produce pictures wherever it is, with
  // no window of its own and without the chat window having to show it.
  it("captures frames of a view that is parked, shown and hidden again", async () => {
    const app = await App.launch();
    const { descriptor, auth, openView } = await openBrowserHost(app);
    const { view_id: viewId } = await openView("smoke:frames");

    // A frame as the gateway asks for it: a JPEG, at the tile size.
    const frame = (label: string) =>
      new Promise<Buffer>((resolveFrame, reject) => {
        const socket = new WebSocket(
          `${descriptor.url.replace("http", "ws")}/views/${viewId}/frames?max_edge=640&fps=5`,
          { headers: auth },
        );
        const timer = setTimeout(() => {
          socket.terminate();
          reject(new Error(`no frame while ${label}`));
        }, 15_000);
        socket.on("message", (data: Buffer) => {
          clearTimeout(timer);
          socket.close();
          resolveFrame(data);
        });
        socket.on("error", (error: Error) => {
          clearTimeout(timer);
          reject(error);
        });
      });
    const isJpeg = (data: Buffer) => data[0] === 0xff && data[1] === 0xd8;

    expect(isJpeg(await frame("parked")), "parked").toBe(true);
    const place = (visible: boolean) =>
      app.page(
        `window.kohakuDesktop.browser.place(${JSON.stringify({
          session_key: "smoke:frames",
          rect: { x: 120, y: 120, width: 480, height: 320 },
          visible,
        })})`,
      );
    await place(true);
    expect(isJpeg(await frame("shown")), "shown").toBe(true);
    await place(false);
    expect(isJpeg(await frame("hidden again")), "hidden again").toBe(true);
    // A client without the chat page (Mobile, through the gateway) can take the view over too.
    const control = (held: boolean) =>
      fetch(`${descriptor.url}/views/${viewId}/control`, {
        method: "POST",
        headers: { ...auth, "content-type": "application/json" },
        body: JSON.stringify({ held }),
      });
    const heldNow = async () =>
      ((await (await fetch(`${descriptor.url}/views/${viewId}`, { headers: auth })).json()) as {
        user_control: boolean;
      }).user_control;
    expect((await control(true)).status).toBe(204);
    expect(await heldNow()).toBe(true);
    expect((await control(false)).status).toBe(204);
    expect(await heldNow()).toBe(false);
    // Only the chat window can take focus. Linux must never map the preview host.
    if (process.platform === "linux") {
      expect(await app.main(
        `require("electron").BrowserWindow.getAllWindows().filter((w) => w.isVisible()).length`,
      )).toBe(1);
    }
    expect(
      await app.main(
        `require("electron").BrowserWindow.getAllWindows().filter((w) => w.isVisible() && w.isFocusable()).length`,
      ),
    ).toBe(1);
    // Hiding the chat window is what sleeping looks like to the view.
    await app.main(`require("electron").BrowserWindow.getAllWindows().forEach((w) => w.hide())`);
    expect(isJpeg(await frame("the window is hidden")), "the window is hidden").toBe(true);

    recordDescendants();
    app.detach();
    app.child.kill("SIGTERM");
    expect(await app.exit()).toEqual({ code: 0, signal: null });
    await assertGatewayGone();
  }, 180_000);

  // The one thing no unit test can show: the native view sits exactly on the panel's placeholder.
  it("shows a desktop preview in the Browser tab and expands the same page", async () => {
    const page = createHttpServer((_request, response) => {
      response.setHeader("content-type", "text/html");
      response.end(`<button style="position:fixed;top:50px;left:20px;width:100px;height:60px"
        onclick="this.textContent='1';document.title='clicked'">0</button>
        <input oninput="reportSize()"><script>
        function reportSize() {
          document.title = innerWidth + "x" + innerHeight + ":" + document.querySelector("input").value;
        }
        window.onresize = reportSize;
        reportSize();
      </script>`);
    });
    await new Promise<void>((done) => page.listen(0, "127.0.0.1", done));
    const pageUrl = `http://127.0.0.1:${(page.address() as { port: number }).port}/`;
    const app = await App.launch();
    try {
      const { descriptor, auth, openView } = await openBrowserHost(app);
      await app.window(`w.setContentSize(1400, 860)`);

      // A chat of its own. The model is unreachable, which does not matter here.
      // The composer may still be settling, so type and send again until the text has gone.
      const draft = () => app.page<string>(`document.querySelector("textarea").value`);
      const chatKey = () =>
        app.page<string | null>(
          `decodeURIComponent(/^#\\/chat\\/(websocket.+)$/.exec(location.hash)?.[1] ?? "") || null`,
        );
      await until(async () => {
        if ((await chatKey()) !== null) return true;
        await app.page(`document.querySelector("textarea").focus()`);
        if ((await draft()) === "") await app.window(`w.webContents.insertText("hello")`);
        await sleep(300);
        for (const type of ["keyDown", "char", "keyUp"]) {
          await app.window(`w.webContents.sendInputEvent({ type: "${type}", keyCode: "Enter" })`);
        }
        await sleep(1_000);
        return (await draft()) === "";
      }, "the message to be sent");
      const sessionKey = await until(chatKey, "the new chat");

      // The agent opens a page while the side panel is closed.
      const { view_id: viewId } = await openView(sessionKey);
      await until(
        () => app.page(`!!document.querySelector('[data-testid="browser-preview-pip"][data-placement="tr"] img')`),
        "the floating browser preview",
      );
      expect(await app.page(`!!document.querySelector('[data-testid="browser-panel"]')`)).toBe(false);
      await app.page(`document.querySelector('[data-testid="browser-preview-tile"]').click()`);
      await until(
        () => app.page(`document.querySelector('[data-testid="browser-view-placeholder"]') !== null`),
        "the Browser tab (is kohaku/web/dist up to date?)",
      );
      const placeholder = () =>
        app.page<{ x: number; y: number; width: number; height: number }>(
          `(() => {
             const box = document.querySelector('[data-testid="browser-view-placeholder"]').getBoundingClientRect();
             return { x: box.x, y: box.y, width: box.width, height: box.height };
           })()`,
        );
      const native = () =>
        app.window<{ visible: boolean; x: number; y: number; width: number; height: number } | null>(
          `(() => {
             const view = w.contentView.children.find((child) => child.webContents && child.webContents !== w.webContents);
             return view ? { visible: view.getVisible(), ...view.getBounds() } : null;
           })()`,
        );
      const aligned = async () => {
        const [box, view] = [await placeholder(), await native()];
        return (
          view !== null && view.visible && box.width > 100 && box.height > 100 &&
          (["x", "y", "width", "height"] as const).every((side) => Math.abs(view[side] - box[side]) <= 1)
        );
      };
      const hidden = async () => (await native())?.visible !== true;
      const describeBoth = async () => JSON.stringify([await placeholder(), await native()]);
      // The user's address bar drives the same page.
      await app.page(
        `(() => {
           const input = document.querySelector('[data-testid="browser-panel"] input');
           Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(input, ${JSON.stringify(pageUrl)});
           input.dispatchEvent(new Event("input", { bubbles: true }));
           input.form.requestSubmit();
         })()`,
      );
      const state = async () =>
        (await (await fetch(`${descriptor.url}/views/${viewId}`, { headers: auth })).json()) as {
          title: string;
          user_control: boolean;
        };
      const press = (label: string) =>
        until(
          () =>
            app.page(
              `(() => {
                 const button = [...document.querySelectorAll('[data-testid="browser-panel"] button')]
                   .find((candidate) => candidate.textContent.trim() === ${JSON.stringify(label)});
                 if (!button || button.disabled) return false;
                 button.click();
                 return true;
               })()`,
            ),
          `the ${label} button`,
          10_000,
        );
      const resize = (width: number, height: number) =>
        fetch(`${descriptor.url}/views/${viewId}/viewport`, {
          method: "POST", headers: auth, body: JSON.stringify({ width, height }),
        });
      const preview = () => app.page<boolean>(`(() => {
        const image = document.querySelector('[data-testid="browser-view-placeholder"] img');
        return image?.naturalWidth === 1280 && image.naturalHeight === 800;
      })()`);
      await until(async () => (await state()).title === "1280x800:", "the desktop page to load");
      await until(preview, "the desktop stream");
      if (process.platform === "linux") {
        const oldFrame = await app.page(`document.querySelector('[data-testid="browser-view-placeholder"] img').src`);
        await app.main(`(async () => {
          const wc = require("electron").webContents.getAllWebContents()
            .find(c => c.getURL() === ${JSON.stringify(pageUrl)});
          for (const type of ["mousePressed", "mouseReleased"]) {
            await wc.debugger.sendCommand("Input.dispatchMouseEvent", {
              type, x: 50, y: 70, button: "left", clickCount: 1,
            });
          }
        })()`);
        await until(async () => (await state()).title === "clicked", "the parked page to accept a click");
        await until(async () => await app.page(
          `document.querySelector('[data-testid="browser-view-placeholder"] img').src`,
        ) !== oldFrame, "the preview to update after the click");
      }
      const result = await promisify(execFile)(INTERPRETER, [
        "-I", "-c", `
import asyncio, sys
from pathlib import Path
from types import SimpleNamespace
from kohaku.agent.browser_host import configure_state_path
from kohaku.agent.tools.agent_browser import AgentBrowserTool

configure_state_path(Path.home() / ".kohaku/run/gateway.json")
print(asyncio.run(AgentBrowserTool(target="desktop").execute_with_context(
    SimpleNamespace(session_key=sys.argv[1]), args=["set", "viewport", "1440", "900"],
)))
`, sessionKey,
      ], { env, cwd: root });
      expect(JSON.parse(result.stdout).viewport).toEqual({ width: 1440, height: 900 });
      await until(async () => (await state()).title === "1440x900:", "the agent viewport");
      await app.window(`w.setContentSize(1350, 820)`);
      await until(preview, "the resized preview");
      expect((await state()).title).toBe("1440x900:");
      await press("Use browser");
      await until(aligned, "the view to cover the placeholder", 10_000).catch(async (error) => {
        throw new Error(`${error.message}: ${await describeBoth()}`);
      });

      expect((await resize(800, 600)).status).toBe(409);
      await app.window(`w.contentView.children.find((child) =>
        child.webContents && child.webContents !== w.webContents
      ).webContents.executeJavaScript('document.querySelector("input").focus()')`);
      await app.window(`w.contentView.children.find((child) =>
        child.webContents && child.webContents !== w.webContents
      ).webContents.insertText("kept")`);
      await until(async () => (await state()).title.endsWith(":kept"), "the page to accept text");

      // It follows a resize, and steps aside for a dialog.
      const before = await placeholder();
      await app.window(`w.setContentSize(1300, 760)`);
      await until(async () => (await placeholder()).height < before.height, "the panel to resize");
      await until(aligned, "the view to follow the resize", 10_000);
      await app.page(
        `document.body.append(Object.assign(document.createElement("div"), {
           id: "smoke-dialog", role: "dialog", ariaModal: "true", textContent: "dialog",
         }));
         document.querySelector("#smoke-dialog").style.cssText = "position:fixed;inset:0;z-index:9999;background:white";`,
      );
      await until(hidden, "the view to hide behind a dialog", 10_000);
      await app.page(`document.querySelector("#smoke-dialog").remove()`);
      await until(aligned, "the view to return after the dialog", 10_000);

      // Take over and hand back, with the panel's own button.
      await press("Take over");
      await until(async () => (await state()).user_control, "the user to have control", 10_000);
      await press("Hand back");
      await until(async () => !(await state()).user_control, "the agent to have control", 10_000);

      await press("Preview");
      await until(hidden, "the preview to return");
      await until(async () => (await state()).title === "1440x900:kept", "the desktop viewport and input");
      await until(preview, "the restored desktop stream");

      // Leaving the chat puts the view away.
      await app.page(`void (location.hash = "#/new")`);
      await until(hidden, "the view to leave with the chat", 10_000);
    } finally {
      page.close();
    }
    recordDescendants();
    app.detach();
    app.child.kill("SIGTERM");
    expect(await app.exit()).toEqual({ code: 0, signal: null });
    await assertGatewayGone();
  }, 180_000);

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
