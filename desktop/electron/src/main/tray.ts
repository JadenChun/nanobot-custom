// The tray, and the watch for a Linux tray host. The status text comes from the controller.
//
// macOS: the status icon is shown only while the gateway is running. Electron cannot hide a
// Tray, so none exists while it should be hidden.
// Linux: Electron has no tray-host detection, so `gdbus` asks the StatusNotifierWatcher.

import { execFile } from "node:child_process";
import type { Menu, MenuItemConstructorOptions, NativeImage, Tray } from "electron";

export type TrayIcon = NativeImage | string;
export type TrayHandle = Pick<Tray, "setToolTip" | "setContextMenu" | "destroy">;

// macOS remembers the menu bar position of a status item by this id. The item is created anew
// each time the gateway starts running.
export const TRAY_GUID = "54cd288e-31d4-4613-96e7-daa83f47e808";

/** `createTray` for Electron's `Tray` class. Only macOS is given the id. */
export function trayFactory<T extends TrayHandle>(
  platform: NodeJS.Platform,
  Tray: new (icon: TrayIcon, guid?: string) => T,
): (icon: TrayIcon) => T {
  return (icon) => (platform === "darwin" ? new Tray(icon, TRAY_GUID) : new Tray(icon));
}

export type TrayDeps = {
  platform: NodeJS.Platform;
  icon: TrayIcon;
  createTray: (icon: TrayIcon) => TrayHandle;
  buildMenu: (template: MenuItemConstructorOptions[]) => Menu;
  onOpen: () => void;
  onRetry: () => void;
  onQuit: () => void;
};

export type AppTray = {
  /** `visible` only matters on macOS. */
  setStatus(label: string, visible: boolean): void;
  destroy(): void;
};

/** Throws on Linux if the tray cannot be created. */
export function createTray(deps: TrayDeps): AppTray {
  const macos = deps.platform === "darwin";
  let status = "Setup required";
  let tray: TrayHandle | null = null;
  let destroyed = false;

  function menu(): Menu {
    return deps.buildMenu([
      { id: "status", label: status, enabled: false },
      { id: "open", label: "Open Chat", enabled: true, click: () => deps.onOpen() },
      { id: "retry", label: "Retry", enabled: true, click: () => deps.onRetry() },
      { type: "separator" },
      { id: "quit", label: "Quit Kohaku", enabled: true, click: () => deps.onQuit() },
    ]);
  }

  // With a context menu set, macOS opens it on left click. No click handler is added, so
  // elsewhere the tray host decides how the menu is opened.
  function create(): TrayHandle {
    const created = deps.createTray(deps.icon);
    try {
      created.setToolTip("Kohaku gateway");
      created.setContextMenu(menu());
    } catch (error) {
      created.destroy();
      throw error;
    }
    return created;
  }

  function remove(): void {
    tray?.destroy();
    tray = null;
  }

  if (!macos) tray = create();

  return {
    setStatus(label, visible) {
      if (destroyed) return;
      const changed = label !== status;
      status = label;
      try {
        if (macos && !visible) remove();
        else if (tray === null) tray = create();
        // A changed label is not reliably redrawn in place, so the whole menu is replaced.
        else if (changed) tray.setContextMenu(menu());
      } catch {
        // Like the Rust shell, a status update that fails is not an error.
      }
    },
    destroy() {
      destroyed = true;
      remove();
    },
  };
}

export type ExecFile = (
  file: string,
  args: string[],
  options: { timeout: number; killSignal: NodeJS.Signals; encoding: "utf8" },
  callback: (error: Error | null, stdout: string) => void,
) => unknown;

const TRAY_HOST_QUERY = [
  "call",
  "--session",
  "--dest",
  "org.kde.StatusNotifierWatcher",
  "--object-path",
  "/StatusNotifierWatcher",
  "--method",
  "org.freedesktop.DBus.Properties.Get",
  "org.kde.StatusNotifierWatcher",
  "IsStatusNotifierHostRegistered",
];

/** Linux only. False unless a tray host says it is registered, including without `gdbus`. */
export function trayHostAvailable(exec: ExecFile = execFile): Promise<boolean> {
  return new Promise((resolve) => {
    try {
      exec(
        "gdbus",
        TRAY_HOST_QUERY,
        { timeout: 1000, killSignal: "SIGKILL", encoding: "utf8" },
        (error, stdout) => resolve(error === null && stdout.trim() === "(<true>,)"),
      );
    } catch {
      resolve(false);
    }
  });
}

export type TrayHostMonitorDeps = {
  /** The availability last recorded, which may have been set elsewhere. */
  current: () => boolean;
  onChange: (available: boolean) => void;
  check?: () => Promise<boolean>;
  intervalMs?: number;
};

/** Linux only. Polls the tray host and reports changes. Returns a function that stops it. */
export function startTrayHostMonitor(deps: TrayHostMonitorDeps): () => void {
  const { current, onChange, check = () => trayHostAvailable(), intervalMs = 500 } = deps;
  let stopped = false;
  let timer: NodeJS.Timeout;

  async function poll(): Promise<void> {
    const available = await check().catch(() => false);
    if (stopped) return;
    // A disappearing tray host must not pull a closed window back onto the desktop, so a
    // change is only recorded. The tray label still reflects the state, and relaunching the
    // app activates the existing hidden window if the user wants it back.
    if (available !== current()) onChange(available);
    schedule();
  }

  // The next poll is timed from the end of the last, so they never overlap.
  function schedule(): void {
    timer = setTimeout(() => void poll(), intervalMs);
  }

  schedule();
  return () => {
    stopped = true;
    clearTimeout(timer);
  };
}

export type TrayController = {
  retry(): Promise<unknown>;
  quit(): Promise<unknown>;
  readonly trayAvailable: boolean;
  setTrayAvailable(available: boolean): void;
};

export type AppTrayDeps = Omit<TrayDeps, "onRetry" | "onQuit"> & {
  controller: TrayController;
  /** The Linux tray-host query and its polling interval. */
  check?: () => Promise<boolean>;
  intervalMs?: number;
};

/**
 * The tray part of `initialize_primary`: creates the tray with the controller behind its menu
 * and keeps the controller told whether a tray can be seen. Null if no tray could be created.
 * `destroy` also stops the Linux tray-host monitor.
 */
export function startAppTray(deps: AppTrayDeps): AppTray | null {
  const { controller, platform, check = () => trayHostAvailable(), intervalMs } = deps;
  let tray: AppTray;
  try {
    tray = createTray({
      ...deps,
      // A refused retry is already visible in the state, as in `enqueue_retry_from_tray`.
      onRetry: () => void controller.retry().catch(() => {}),
      onQuit: () => void controller.quit().catch(() => {}),
    });
  } catch {
    controller.setTrayAvailable(false);
    return null;
  }
  if (platform !== "linux") {
    controller.setTrayAvailable(true);
    return tray;
  }

  let destroyed = false;
  let stopMonitor = (): void => {};
  void check()
    .catch(() => false)
    .then((available) => {
      if (destroyed) return;
      controller.setTrayAvailable(available);
      stopMonitor = startTrayHostMonitor({
        current: () => controller.trayAvailable,
        onChange: (value) => controller.setTrayAvailable(value),
        check,
        intervalMs,
      });
    });
  return {
    setStatus: tray.setStatus,
    destroy() {
      destroyed = true;
      stopMonitor();
      tray.destroy();
    },
  };
}
