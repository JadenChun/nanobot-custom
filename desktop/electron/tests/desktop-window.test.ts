import { EventEmitter } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { app, nativeTheme, type BrowserWindowConstructorOptions, type Session } from "electron";
import { expect, it, vi } from "vitest";
import { createDesktopWindow } from "../src/main/desktop-window";
import { GatewayOrigin } from "../src/main/navigation";
import { usesWindowControlsOverlay } from "../src/shared/window-controls";

vi.mock("electron", () => {
  const display = { workArea: { x: 0, y: 0, width: 1600, height: 1100 } };
  return {
    app: { getPath: vi.fn(), getAppPath: () => "/app" },
    nativeTheme: Object.assign(new EventEmitter(), { shouldUseDarkColors: false }),
    screen: { getAllDisplays: () => [display], getPrimaryDisplay: () => display },
    BrowserWindow: class extends EventEmitter {
      constructor(readonly options: BrowserWindowConstructorOptions) { super(); }
      webContents = new EventEmitter();
      isDestroyed = () => false;
      isMaximized = () => false;
      getNormalBounds = () => ({ x: 60, y: 80, width: 875, height: 645 });
    },
  };
});

it("restores the same window across gateway modes while isolating their sessions", () => {
  const dir = mkdtempSync(join(tmpdir(), "kohaku-window-"));
  vi.mocked(app.getPath).mockReturnValue(dir);
  try {
    for (const preload of ["setup", "remote", undefined] as const) {
      const session = {} as Session;
      const desktop = createDesktopWindow({
        session, preload, gateway: new GatewayOrigin(), backgrounds: null,
        quit: vi.fn(), isQuitting: () => true,
      });
      const { options } = desktop.window as unknown as { options: BrowserWindowConstructorOptions };
      if (preload !== "setup") expect(options).toMatchObject({ width: 875, height: 645 });
      expect(options.titleBarStyle === "hidden").toBe(usesWindowControlsOverlay(process.platform));
      expect(options.webPreferences?.session).toBe(session);
      expect(options.webPreferences?.preload).toBe(
        preload && join("/app", "dist", "preload", preload + ".js"),
      );
      expect(options.webPreferences).toMatchObject({
        contextIsolation: true, sandbox: true, nodeIntegration: false, webSecurity: true,
      });
      desktop.saveState();
      desktop.window.emit("closed");
      expect(nativeTheme.listenerCount("updated")).toBe(0);
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
