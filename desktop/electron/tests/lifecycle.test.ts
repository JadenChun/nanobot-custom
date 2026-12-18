import type { BrowserWindow, Session } from "electron";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  createElectronHost,
  installPermissionPolicy,
  type MicrophoneHooks,
  windowPartition,
} from "../src/main/electron-host";
import {
  applicationMenuTemplate,
  createQuitFlow,
  finishHideCallback,
  HIDE_SCRIPT,
  HIDE_TIMEOUT,
  HideGuard,
  type HideDisposition,
  installHideOnClose,
  installQuitShortcut,
  installZoomShortcuts,
  type KeyInput,
  MAX_ZOOM_LEVEL,
  MIN_ZOOM_LEVEL,
  macosMenuTemplate,
  SHOW_SCRIPT,
  WindowLifecycle,
} from "../src/main/lifecycle";
import { GatewayOrigin } from "../src/main/navigation";
import { SETUP_PAGE_URL } from "../src/main/setup-scheme";

/** A window whose hide script finishes only when the test says so. */
function fakeWindow() {
  const scripts: string[] = [];
  const pending: { resolve: (value: unknown) => void; reject: (error: Error) => void }[] = [];
  const state = { visible: true, minimized: false, destroyed: false, url: SETUP_PAGE_URL };
  const window = {
    isDestroyed: () => state.destroyed,
    isMinimized: () => state.minimized,
    restore: vi.fn(() => void (state.minimized = false)),
    show: vi.fn(() => void (state.visible = true)),
    hide: vi.fn(() => void (state.visible = false)),
    minimize: vi.fn(() => void (state.minimized = true)),
    focus: vi.fn(),
    setTitle: vi.fn(),
    loadURL: vi.fn(async (url: string) => void (state.url = url)),
    webContents: {
      getURL: () => state.url,
      executeJavaScript: vi.fn((code: string): Promise<unknown> => {
        scripts.push(code);
        if (code === SHOW_SCRIPT) return Promise.resolve();
        return new Promise((resolve, reject) => pending.push({ resolve, reject }));
      }),
    },
  };
  return {
    window,
    state,
    scripts,
    /** Completes the oldest hide script. */
    async finish(value: unknown = true) {
      pending.shift()!.resolve(value);
      await vi.advanceTimersByTimeAsync(0);
    },
    async fail() {
      pending.shift()!.reject(new Error("render process gone"));
      await vi.advanceTimersByTimeAsync(0);
    },
  };
}

function setup(platform: NodeJS.Platform = "darwin", tray = true) {
  const fake = fakeWindow();
  const setWindowOpen = vi.fn();
  const lifecycle = new WindowLifecycle({
    getWindow: () => fake.window,
    platform,
    trayAvailable: () => tray,
    setWindowOpen,
  });
  return { ...fake, lifecycle, setWindowOpen };
}

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

describe("native.rs hide rules", () => {
  it("repeated close requests share one hide guard", () => {
    const guard = new HideGuard();
    expect(guard.tryBegin()).toBe(true);
    expect(guard.tryBegin()).toBe(false);
    guard.release();
    expect(guard.tryBegin()).toBe(true);
  });

  it("cleanup callback controls hide and late completion restores visibility", () => {
    const hide = vi.fn();
    const restore = vi.fn();
    const completed: { value: HideDisposition } = { value: "pending" };
    expect(finishHideCallback(completed, true, hide, restore)).toBe(true);
    expect(completed.value).toBe("hidden");
    expect(hide).toHaveBeenCalledTimes(1);
    expect(restore).not.toHaveBeenCalled();

    const failed: { value: HideDisposition } = { value: "pending" };
    expect(finishHideCallback(failed, false, hide, restore)).toBe(false);
    expect(failed.value).toBe("failed");
    expect(hide).toHaveBeenCalledTimes(1);
    expect(restore).toHaveBeenCalledTimes(1);

    const timedOut: { value: HideDisposition } = { value: "abandoned" };
    expect(finishHideCallback(timedOut, true, hide, restore)).toBe(false);
    expect(timedOut.value).toBe("abandoned");
    expect(hide).toHaveBeenCalledTimes(1);
    expect(restore).toHaveBeenCalledTimes(2);
  });
});

describe("window lifecycle", () => {
  it("hides only after the page has run the hide event", async () => {
    const { lifecycle, window, scripts, setWindowOpen, finish } = setup();
    const hidden = lifecycle.hide();
    expect(scripts).toEqual([`${HIDE_SCRIPT} true;`]);
    expect(setWindowOpen).toHaveBeenCalledExactlyOnceWith(false);
    expect(window.hide).not.toHaveBeenCalled();
    await finish();
    await hidden;
    expect(window.hide).toHaveBeenCalledOnce();
    expect(setWindowOpen).toHaveBeenCalledOnce();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("runs one hide at a time", async () => {
    const { lifecycle, window, scripts, finish } = setup();
    void lifecycle.hide();
    await lifecycle.hide();
    expect(scripts).toHaveLength(1);
    await finish();
    void lifecycle.hide();
    expect(scripts).toHaveLength(2);
    expect(window.hide).toHaveBeenCalledOnce();
  });

  it.each([
    ["the script returns something else", (f: ReturnType<typeof setup>) => f.finish("")],
    ["the script fails", (f: ReturnType<typeof setup>) => f.fail()],
  ])("keeps the window visible when %s", async (_name, complete) => {
    const fixture = setup();
    const hidden = fixture.lifecycle.hide();
    await complete(fixture);
    await hidden;
    expect(fixture.window.hide).not.toHaveBeenCalled();
    expect(fixture.window.show).toHaveBeenCalledOnce();
    expect(fixture.setWindowOpen).toHaveBeenLastCalledWith(true);
  });

  it("keeps the window visible after the timeout and ignores a late completion", async () => {
    const { lifecycle, window, state, scripts, setWindowOpen, finish } = setup();
    const hidden = lifecycle.hide();
    await vi.advanceTimersByTimeAsync(HIDE_TIMEOUT - 1);
    expect(window.show).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    await hidden;
    expect(state.visible).toBe(true);
    expect(setWindowOpen).toHaveBeenLastCalledWith(true);

    await finish();
    expect(window.hide).not.toHaveBeenCalled();
    expect(state.visible).toBe(true);

    // The guard is free again.
    void lifecycle.hide();
    expect(scripts).toHaveLength(2);
  });

  it("does not hide again when the script completes after a reveal", async () => {
    const { lifecycle, window, state, scripts, setWindowOpen, finish } = setup();
    const hidden = lifecycle.hide();
    lifecycle.reveal();
    await hidden;
    expect(scripts.at(-1)).toBe(SHOW_SCRIPT);
    expect(vi.getTimerCount()).toBe(0);
    await finish();
    expect(window.hide).not.toHaveBeenCalled();
    expect(state.visible).toBe(true);
    expect(setWindowOpen).toHaveBeenLastCalledWith(true);
  });

  it("can hide again right after a reveal cancelled a hide", async () => {
    const { lifecycle, window, finish } = setup();
    void lifecycle.hide();
    lifecycle.reveal();
    const hidden = lifecycle.hide();
    await finish();
    expect(window.hide).not.toHaveBeenCalled();
    await finish();
    await hidden;
    expect(window.hide).toHaveBeenCalledOnce();
  });

  it("reveals: unminimizes, shows, focuses and tells the page", () => {
    const { lifecycle, window, state, scripts, setWindowOpen } = setup();
    state.minimized = true;
    state.visible = false;
    lifecycle.reveal();
    expect(state).toMatchObject({ visible: true, minimized: false });
    expect(window.focus).toHaveBeenCalledOnce();
    expect(scripts).toEqual([SHOW_SCRIPT]);
    expect(setWindowOpen).toHaveBeenCalledExactlyOnceWith(true);
  });

  it("hides on macOS without a tray", async () => {
    const { lifecycle, window, finish } = setup("darwin", false);
    void lifecycle.hide();
    await finish();
    expect(window.hide).toHaveBeenCalledOnce();
    expect(window.minimize).not.toHaveBeenCalled();
  });

  it("minimizes on Linux without a tray, and reveals if the page does not answer", async () => {
    const { lifecycle, window, scripts, finish } = setup("linux", false);
    void lifecycle.hide();
    await finish();
    expect(window.minimize).toHaveBeenCalledOnce();
    expect(window.hide).not.toHaveBeenCalled();

    void lifecycle.hide();
    await finish(false);
    expect(window.focus).toHaveBeenCalledOnce();
    expect(scripts.at(-1)).toBe(SHOW_SCRIPT);
  });

  it("does nothing once the window is destroyed", async () => {
    const { lifecycle, window, state, scripts, finish } = setup();
    void lifecycle.hide();
    state.destroyed = true;
    await finish();
    await lifecycle.hide();
    lifecycle.reveal();
    expect(scripts).toHaveLength(1);
    expect(window.hide).not.toHaveBeenCalled();
    expect(window.show).not.toHaveBeenCalled();
  });
});

describe("close and quit", () => {
  function wire() {
    const quit = vi.fn();
    const exit = vi.fn();
    const quitFlow = createQuitFlow({ quit, exit });
    let close: ((event: { preventDefault: () => void }) => void) | undefined;
    const saveState = vi.fn();
    const hide = vi.fn();
    installHideOnClose(
      { on: (_event, listener) => void (close = listener) },
      { isQuitting: () => quitFlow.confirmed, saveState, hide },
    );
    const dispatch = (listener: (event: { preventDefault: () => void }) => void) => {
      const preventDefault = vi.fn();
      listener({ preventDefault });
      return preventDefault;
    };
    return {
      quit,
      exit,
      quitFlow,
      saveState,
      hide,
      close: () => dispatch(close!),
      beforeQuit: () => dispatch(quitFlow.beforeQuit),
    };
  }

  it("turns close into hide and saves the geometry", () => {
    const { close, hide, saveState, quit } = wire();
    expect(close()).toHaveBeenCalledOnce();
    expect(saveState).toHaveBeenCalledOnce();
    expect(hide).toHaveBeenCalledOnce();
    expect(quit).not.toHaveBeenCalled();
  });

  it("routes every quit to the controller until it confirms the exit", () => {
    const { beforeQuit, close, hide, quit, exit, quitFlow } = wire();
    expect(beforeQuit()).toHaveBeenCalledOnce();
    expect(beforeQuit()).toHaveBeenCalledOnce();
    expect(quit).toHaveBeenCalledTimes(2);
    // Quit asked for but unconfirmed: close still only hides, so the window survives.
    expect(close()).toHaveBeenCalledOnce();
    expect(hide).toHaveBeenCalledOnce();
    expect(exit).not.toHaveBeenCalled();

    quitFlow.exit(0);
    expect(exit).toHaveBeenCalledExactlyOnceWith(0);
    expect(beforeQuit()).not.toHaveBeenCalled();
    expect(close()).not.toHaveBeenCalled();
    expect(hide).toHaveBeenCalledOnce();
  });

  it("has an application menu on macOS only", () => {
    const labels = applicationMenuTemplate("darwin", vi.fn())?.map((menu) => menu.label);
    expect(labels).toEqual(["Kohaku", "Edit", "View", "Window"]);
    expect(applicationMenuTemplate("linux", vi.fn())).toBeNull();
  });

  it("builds a macOS menu whose only Quit goes through the controller", () => {
    const quit = vi.fn();
    const menus = macosMenuTemplate(quit);
    expect(menus.map((menu) => menu.label)).toEqual(["Kohaku", "Edit", "View", "Window"]);
    const items = menus.flatMap((menu) => menu.submenu as Electron.MenuItemConstructorOptions[]);
    expect(items.map((item) => item.role)).not.toContain("quit");
    const managed = items.find((item) => item.id === "managed-quit")!;
    expect(managed).toMatchObject({ label: "Quit Kohaku", accelerator: "Command+Q" });
    (managed.click as () => void)();
    expect(quit).toHaveBeenCalledOnce();
  });
});

describe("zoom", () => {
  it("offers the standard zoom items in the macOS View menu", () => {
    const view = macosMenuTemplate(vi.fn()).find((menu) => menu.label === "View")!;
    const items = view.submenu as Electron.MenuItemConstructorOptions[];
    expect(items.filter((item) => item.visible !== false).map((item) => item.role ?? item.type))
      .toEqual(["resetZoom", "zoomIn", "zoomOut", "separator", "togglefullscreen"]);
    expect(items.filter((item) => item.role === "zoomIn").map((item) => item.accelerator))
      .toEqual(["Command+=", "Command+Plus"]);
  });

  function zoomable(platform: NodeJS.Platform, start = 0) {
    type Listener = (event: { preventDefault: () => void }, input: KeyInput) => void;
    const listeners: Listener[] = [];
    let level = start;
    installZoomShortcuts(
      {
        on: (_event, listener) => listeners.push(listener),
        getZoomLevel: () => level,
        setZoomLevel: (next) => {
          level = next;
        },
      },
      platform,
    );
    const press = (key: string, input: Partial<KeyInput> = {}) => {
      const preventDefault = vi.fn();
      for (const listener of listeners) {
        listener({ preventDefault }, {
          type: "keyDown", key, control: true, alt: false, meta: false, shift: false, ...input,
        });
      }
      return preventDefault;
    };
    return { listeners, press, level: () => level };
  }

  it("zooms with Ctrl+=, Ctrl+- and Ctrl+0 on Linux, within bounds", () => {
    const zoom = zoomable("linux");
    expect(zoom.press("=")).toHaveBeenCalledOnce();
    zoom.press("+", { shift: true });
    expect(zoom.level()).toBe(1);
    zoom.press("0");
    expect(zoom.level()).toBe(0);
    for (let i = 0; i < 20; i += 1) zoom.press("-");
    expect(zoom.level()).toBe(MIN_ZOOM_LEVEL);
    for (let i = 0; i < 40; i += 1) zoom.press("=");
    expect(zoom.level()).toBe(MAX_ZOOM_LEVEL);
  });

  it("leaves other keys alone, and other platforms to the menu", () => {
    const zoom = zoomable("linux");
    expect(zoom.press("q")).not.toHaveBeenCalled();
    expect(zoom.press("=", { control: false })).not.toHaveBeenCalled();
    expect(zoom.press("=", { alt: true })).not.toHaveBeenCalled();
    expect(zoom.level()).toBe(0);
    expect(zoomable("darwin").listeners).toHaveLength(0);
  });
});

describe("electron host reveal rules", () => {
  const CHAT = "http://127.0.0.1:8765/";

  function host(running: boolean, url: string) {
    const { window, state } = fakeWindow();
    state.url = url;
    const reveal = vi.fn();
    const clearGateway = vi.fn();
    const setTrayStatus = vi.fn();
    const shell = createElectronHost({
      getWindow: () => window as unknown as BrowserWindow,
      lifecycle: { reveal },
      isRunning: () => running,
      clearGateway,
      setTrayStatus,
      exit: vi.fn(),
    });
    return { shell, window, reveal, clearGateway, setTrayStatus };
  }

  it("hands the status to the tray", () => {
    const { shell, setTrayStatus } = host(true, CHAT);
    shell.setTrayStatus("Running", true);
    expect(setTrayStatus).toHaveBeenCalledExactlyOnceWith("Running", true);
  });

  for (const method of ["revealWindow", "showSetup"] as const) {
    it(`${method} keeps the page while the gateway runs`, () => {
      const { shell, window, reveal, clearGateway } = host(true, CHAT);
      shell[method]();
      expect(window.loadURL).not.toHaveBeenCalled();
      expect(clearGateway).not.toHaveBeenCalled();
      expect(reveal).toHaveBeenCalledOnce();
    });

    it(`${method} returns to setup and clears the origin when it does not`, () => {
      const { shell, window, reveal, clearGateway } = host(false, CHAT);
      shell[method]();
      expect(clearGateway).toHaveBeenCalledOnce();
      expect(window.loadURL).toHaveBeenCalledExactlyOnceWith(SETUP_PAGE_URL);
      expect(window.setTitle).toHaveBeenCalledWith("Kohaku");
      expect(reveal).toHaveBeenCalledOnce();
    });

    it(`${method} does not reload a setup page already shown`, () => {
      const { shell, window, reveal, clearGateway } = host(false, SETUP_PAGE_URL);
      shell[method]();
      expect(window.loadURL).not.toHaveBeenCalled();
      expect(clearGateway).not.toHaveBeenCalled();
      expect(reveal).toHaveBeenCalledOnce();
    });
  }

  it("returnToSetup loads the setup page and reveals", () => {
    const { shell, window, reveal } = host(true, CHAT);
    shell.returnToSetup();
    expect(window.loadURL).toHaveBeenCalledExactlyOnceWith(SETUP_PAGE_URL);
    expect(reveal).toHaveBeenCalledOnce();
  });
});

describe("session policy", () => {
  const CHAT = "http://127.0.0.1:8765/";

  it("keeps web data in memory on macOS only", () => {
    expect(windowPartition("darwin")).not.toBeNull();
    expect(windowPartition("darwin")).not.toMatch(/^persist:/);
    expect(windowPartition("linux")).toBeNull();
  });

  type RequestHandler = (
    contents: null,
    permission: string,
    callback: (granted: boolean) => void,
    details: object,
  ) => void;
  type CheckHandler = (
    contents: null,
    permission: string,
    origin: string,
    details: object,
  ) => boolean;

  function policy(hooks?: MicrophoneHooks) {
    let request: RequestHandler;
    let check: CheckHandler;
    const gateway = new GatewayOrigin();
    gateway.allow(new URL(CHAT));
    installPermissionPolicy(
      {
        setPermissionRequestHandler: (handler: unknown) =>
          void (request = handler as RequestHandler),
        setPermissionCheckHandler: (handler: unknown) => void (check = handler as CheckHandler),
      } as unknown as Session,
      gateway,
      hooks,
    );
    const audio = {
      isMainFrame: true,
      requestingUrl: `${CHAT}chat`,
      securityOrigin: CHAT,
      mediaTypes: ["audio"],
    };
    return {
      gateway,
      audio,
      async request(permission = "media", details: object = audio) {
        const callback = vi.fn();
        request(null, permission, callback, details);
        await vi.advanceTimersByTimeAsync(0);
        expect(callback).toHaveBeenCalledOnce();
        return callback.mock.calls[0]![0] as boolean;
      },
      check(permission = "media", origin = CHAT, details: object = {}) {
        return check(null, permission, origin, {
          isMainFrame: true,
          mediaType: "audio",
          ...details,
        });
      },
    };
  }

  const allow = (): MicrophoneHooks => ({ request: vi.fn(() => true), check: vi.fn(() => true) });

  it("denies the microphone without hooks", async () => {
    const { request, check } = policy();
    expect(await request()).toBe(false);
    expect(check()).toBe(false);
  });

  it("asks the hooks only for audio from the current gateway", async () => {
    const hooks = allow();
    const { request, check } = policy(hooks);
    expect(await request()).toBe(true);
    expect(check()).toBe(true);
    expect(hooks.request).toHaveBeenCalledExactlyOnceWith({
      origin: "http://127.0.0.1:8765",
      allowedGatewayOrigin: "http://127.0.0.1:8765",
      mediaTypes: ["audio"],
    });
  });

  it("denies every other request without asking", async () => {
    const hooks = allow();
    const { request, check, audio, gateway } = policy(hooks);
    for (const permission of ["geolocation", "notifications", "clipboard-read", "openExternal"]) {
      expect(await request(permission), permission).toBe(false);
      expect(check(permission), permission).toBe(false);
    }
    for (const change of [
      { mediaTypes: ["video"] },
      { mediaTypes: ["audio", "video"] },
      { mediaTypes: [] },
      { mediaTypes: undefined },
      { isMainFrame: false },
      { requestingUrl: "http://127.0.0.1:9999/" },
      { securityOrigin: "https://example.invalid/" },
      { requestingUrl: undefined, securityOrigin: undefined },
    ]) {
      expect(await request("media", { ...audio, ...change }), JSON.stringify(change)).toBe(false);
    }
    expect(check("media", "http://localhost:8765/")).toBe(false);
    expect(check("media", CHAT, { mediaType: "video" })).toBe(false);
    expect(check("media", CHAT, { mediaType: "unknown" })).toBe(false);
    expect(check("media", CHAT, { isMainFrame: false })).toBe(false);
    gateway.clear();
    expect(await request()).toBe(false);
    expect(check()).toBe(false);
    expect(hooks.request).not.toHaveBeenCalled();
    expect(hooks.check).not.toHaveBeenCalled();
  });

  describe.each(["clipboard-sanitized-write", "fullscreen"])("%s", (permission) => {
    const details = (url: string) => ({ isMainFrame: true, requestingUrl: url });

    it("is allowed for the gateway without asking the microphone", async () => {
      const hooks = allow();
      const { request, check } = policy(hooks);
      expect(await request(permission, details(`${CHAT}chat`))).toBe(true);
      expect(check(permission, CHAT, { mediaType: undefined })).toBe(true);
      expect(
        check(permission, CHAT, { requestingUrl: `${CHAT}chat`, securityOrigin: CHAT }),
      ).toBe(true);
      expect(hooks.request).not.toHaveBeenCalled();
      expect(hooks.check).not.toHaveBeenCalled();
    });

    it("is denied for the setup page and foreign origins", async () => {
      const { request, check } = policy();
      for (const url of [
        SETUP_PAGE_URL,
        "https://example.invalid/",
        "http://127.0.0.1:9999/",
        "http://localhost:8765/",
        "about:srcdoc",
        "",
      ]) {
        expect(await request(permission, details(url)), url).toBe(false);
        expect(check(permission, url), url).toBe(false);
      }
    });

    it("is denied if any origin in the details is not the gateway", async () => {
      const { request, check, gateway } = policy();
      const foreign = "https://example.invalid/";
      const mixed = { ...details(CHAT), securityOrigin: foreign };
      expect(await request(permission, mixed)).toBe(false);
      for (const key of ["requestingUrl", "securityOrigin", "embeddingOrigin"]) {
        expect(check(permission, CHAT, { [key]: foreign }), key).toBe(false);
      }
      gateway.clear();
      expect(await request(permission, details(CHAT))).toBe(false);
      expect(check(permission)).toBe(false);
    });
  });

  it("denies when the prompt fails or the gateway changes while it is open", async () => {
    const failing = policy({ request: () => Promise.reject(new Error("no")), check: () => false });
    expect(await failing.request()).toBe(false);

    let answer: (granted: boolean) => void;
    let request: RequestHandler;
    const gateway = new GatewayOrigin();
    gateway.allow(new URL(CHAT));
    installPermissionPolicy(
      {
        setPermissionRequestHandler: (handler: unknown) =>
          void (request = handler as RequestHandler),
        setPermissionCheckHandler: () => {},
      } as unknown as Session,
      gateway,
      {
        request: () => new Promise((resolve) => void (answer = resolve)),
        check: () => false,
      },
    );
    const callback = vi.fn();
    request!(null, "media", callback, failing.audio);
    gateway.clear();
    answer!(true);
    await vi.advanceTimersByTimeAsync(0);
    expect(callback).toHaveBeenCalledExactlyOnceWith(false);
  });
});

describe("Linux quit shortcut", () => {
  type Listener = (event: { preventDefault: () => void }, input: KeyInput) => void;
  const ctrlQ: KeyInput = {
    type: "keyDown",
    key: "q",
    control: true,
    alt: false,
    meta: false,
    shift: false,
  };

  function shortcut(platform: NodeJS.Platform) {
    const listeners: Listener[] = [];
    const quit = vi.fn();
    installQuitShortcut({ on: (_event, listener) => listeners.push(listener) }, platform, quit);
    const press = (input: Partial<KeyInput> = {}) => {
      const preventDefault = vi.fn();
      for (const listener of listeners) listener({ preventDefault }, { ...ctrlQ, ...input });
      return preventDefault;
    };
    return { listeners, quit, press };
  }

  it("quits through the controller on Ctrl+Q", () => {
    const { quit, press } = shortcut("linux");
    expect(press()).toHaveBeenCalledOnce();
    press({ key: "Q" });
    expect(quit).toHaveBeenCalledTimes(2);
  });

  it("ignores every other key", () => {
    const { quit, press } = shortcut("linux");
    for (const input of [
      { type: "keyUp" },
      { key: "w" },
      { control: false },
      { alt: true },
      { meta: true },
      { shift: true },
    ]) {
      expect(press(input), JSON.stringify(input)).not.toHaveBeenCalled();
    }
    expect(quit).not.toHaveBeenCalled();
  });

  it("is left to the menu on macOS", () => {
    expect(shortcut("darwin").listeners).toEqual([]);
  });
});
