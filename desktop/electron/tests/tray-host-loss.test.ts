// A Linux tray host that disappears after the window was closed to the tray: the window must stay
// as it is, and launching the app again must bring it back. Everything between the fake window,
// tray and Electron app is the real code.
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Menu } from "electron";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Controller } from "../src/main/controller";
import { createElectronHost } from "../src/main/electron-host";
import { WindowLifecycle } from "../src/main/lifecycle";
import { acquire } from "../src/main/single-instance";
import { startAppTray, type AppTray } from "../src/main/tray";

let home: string;
let controller: Controller | undefined;
let tray: AppTray | null = null;

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "kohaku-tray-loss-"));
});

afterEach(async () => {
  tray?.destroy();
  await controller?.dispose();
  rmSync(home, { recursive: true, force: true });
});

describe("a disappearing tray host", () => {
  it("leaves a closed window closed until the app is launched again", async () => {
    const state = { visible: true, minimized: false, url: "" };
    const window = {
      isDestroyed: () => false,
      isMinimized: () => state.minimized,
      restore: vi.fn(() => void (state.minimized = false)),
      show: vi.fn(() => void (state.visible = true)),
      hide: vi.fn(() => void (state.visible = false)),
      minimize: vi.fn(() => void (state.minimized = true)),
      focus: vi.fn(),
      setTitle: vi.fn(),
      loadURL: vi.fn(async (url: string) => void (state.url = url)),
      webContents: {
        executeJavaScript: async () => true,
        getURL: () => state.url,
      },
    };
    const lifecycle = new WindowLifecycle({
      getWindow: () => window,
      platform: "linux",
      trayAvailable: () => controller!.trayAvailable,
      setWindowOpen: (open) => controller!.setWindowOpen(open),
    });
    const host = createElectronHost({
      getWindow: () => window as never,
      lifecycle,
      isRunning: () => controller?.snapshot().state === "running",
      clearGateway: () => {},
      setTrayStatus: (label, visible) => tray?.setStatus(label, visible),
      exit: () => {},
    });
    controller = new Controller({
      host,
      gateway: { allow: () => {}, clear: () => {} },
      initial: { preferences: null },
      platform: "linux",
      roots: { env: { HOME: home }, platform: "linux", bundleDirectories: [] },
    });

    let launchAgain = (): void => {};
    const instance = acquire({
      app: {
        requestSingleInstanceLock: () => true,
        on: (_event, listener) => void (launchAgain = listener),
      },
      focus: () => host.revealWindow(),
    });
    expect(instance).toEqual({ kind: "primary" });

    let hostRegistered = true;
    tray = startAppTray({
      controller,
      platform: "linux",
      icon: "icon.png",
      createTray: () => ({ setToolTip() {}, setContextMenu() {}, destroy() {} }),
      buildMenu: (template) => template as unknown as Menu,
      onOpen: () => host.revealWindow(),
      check: async () => hostRegistered,
      intervalMs: 5,
    });
    await vi.waitFor(() => expect(controller!.trayAvailable).toBe(true));

    await lifecycle.hide();
    expect(state).toMatchObject({ visible: false, minimized: false });
    expect(controller.windowOpen).toBe(false);

    hostRegistered = false;
    await vi.waitFor(() => expect(controller!.trayAvailable).toBe(false));
    // Several more polls and controller ticks.
    await new Promise((resolve) => setTimeout(resolve, 250));
    expect(state).toMatchObject({ visible: false, minimized: false });
    expect(window.show).not.toHaveBeenCalled();
    expect(controller.windowOpen).toBe(false);

    launchAgain();
    expect(state.visible).toBe(true);
    expect(window.focus).toHaveBeenCalled();
    expect(controller.windowOpen).toBe(true);

    // With no tray host left, closing now minimizes, so the window stays reachable.
    await lifecycle.hide();
    expect(state).toMatchObject({ visible: true, minimized: true });
  });
});
