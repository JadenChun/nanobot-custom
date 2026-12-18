// Hide-on-close, reveal and quit flow.
// Only types are imported from Electron, so everything here runs against fakes in tests.
import type { MenuItemConstructorOptions } from "electron";

export const HIDE_SCRIPT = "window.dispatchEvent(new Event('nanobot:desktop-hide'));";
export const SHOW_SCRIPT = "window.dispatchEvent(new Event('nanobot:desktop-show'));";
/** How long a hide waits for the page to run the hide event. */
export const HIDE_TIMEOUT = 3_000;

export type HideDisposition = "pending" | "hidden" | "abandoned" | "failed";

/** One hide at a time. */
export class HideGuard {
  #inProgress = false;

  tryBegin(): boolean {
    if (this.#inProgress) return false;
    this.#inProgress = true;
    return true;
  }

  release(): void {
    this.#inProgress = false;
  }
}

/**
 * Applies the result of the hide script. A completion that arrives after the attempt was
 * abandoned must keep the window reachable rather than hide it.
 */
export function finishHideCallback(
  disposition: { value: HideDisposition },
  succeeded: boolean,
  hide: () => void,
  restore: () => void,
): boolean {
  if (succeeded && disposition.value === "pending") {
    disposition.value = "hidden";
    hide();
    return true;
  }
  if (disposition.value === "pending") disposition.value = "failed";
  restore();
  return false;
}

export type LifecycleWindow = {
  isDestroyed(): boolean;
  isMinimized(): boolean;
  restore(): void;
  show(): void;
  hide(): void;
  minimize(): void;
  focus(): void;
  webContents: { executeJavaScript(code: string): Promise<unknown> };
};

export type WindowLifecycleOptions = {
  /** Null once the window has been closed. */
  getWindow: () => LifecycleWindow | null;
  platform: NodeJS.Platform;
  trayAvailable: () => boolean;
  /** Tells the controller whether the user can see the window. */
  setWindowOpen: (open: boolean) => void;
};

export class WindowLifecycle {
  readonly #options: WindowLifecycleOptions;
  readonly #guard = new HideGuard();
  #cancelPendingHide: (() => void) | null = null;

  constructor(options: WindowLifecycleOptions) {
    this.#options = options;
  }

  /** `reveal_window`: brings the window forward without changing its page. */
  reveal(): void {
    // A hide that is still waiting for the page must not undo this.
    this.#cancelPendingHide?.();
    const window = this.#live();
    if (window === null) return;
    if (window.isMinimized()) window.restore();
    window.show();
    window.focus();
    window.webContents.executeJavaScript(SHOW_SCRIPT).catch(() => {});
    this.#options.setWindowOpen(true);
  }

  /**
   * `hide_chat`: dispatches the hide event and hides once the page has run it. Without a
   * place to bring the window back from (a Linux session with no tray) it minimizes instead.
   * If the page does not run the event in time the window stays visible.
   */
  hide(): Promise<void> {
    const window = this.#live();
    if (window === null || !this.#guard.tryBegin()) return Promise.resolve();
    // macOS can always bring a hidden window back from the Dock.
    const canHide = this.#options.platform === "darwin" || this.#options.trayAvailable();
    // At once, so that a status change racing the hide cannot reveal the window again.
    this.#options.setWindowOpen(false);

    const disposition: { value: HideDisposition } = { value: "pending" };
    const restore = (): void => {
      const live = this.#live();
      if (live === null) return;
      if (live.isMinimized()) live.restore();
      live.show();
    };
    const hide = (): void => {
      const live = this.#live();
      if (live === null) return;
      if (canHide) live.hide();
      else live.minimize();
    };

    return new Promise((resolve) => {
      let settled = false;
      const settle = (outcome: "hidden" | "failed" | "revealed"): void => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        this.#cancelPendingHide = null;
        this.#guard.release();
        if (outcome === "failed") {
          this.#options.setWindowOpen(true);
          if (!canHide) this.reveal();
        }
        resolve();
      };
      const timer = setTimeout(() => {
        disposition.value = "abandoned";
        restore();
        settle("failed");
      }, HIDE_TIMEOUT);
      this.#cancelPendingHide = () => {
        disposition.value = "abandoned";
        settle("revealed");
      };
      // Runs even after the attempt has settled: a late completion then only restores.
      const finish = (succeeded: boolean): void => {
        settle(finishHideCallback(disposition, succeeded, hide, restore) ? "hidden" : "failed");
      };
      void (async () => window.webContents.executeJavaScript(`${HIDE_SCRIPT} true;`))().then(
        (value) => finish(value === true),
        () => finish(false),
      );
    });
  }

  #live(): LifecycleWindow | null {
    const window = this.#options.getWindow();
    return window === null || window.isDestroyed() ? null : window;
  }
}

export type ClosableWindow = {
  on(event: "close", listener: (event: { preventDefault: () => void }) => void): unknown;
};

export type HideOnCloseOptions = {
  /** True once a real quit is under way, when the window must be allowed to close. */
  isQuitting: () => boolean;
  /** The process may later end without a clean exit, so geometry is saved here too. */
  saveState: () => void;
  hide: () => unknown;
};

/** `install_hide_on_close`: closing the window hides it, whichever page it shows. */
export function installHideOnClose(
  window: ClosableWindow,
  { isQuitting, saveState, hide }: HideOnCloseOptions,
): void {
  window.on("close", (event) => {
    if (isQuitting()) return;
    event.preventDefault();
    saveState();
    void hide();
  });
}

export type QuitFlow = {
  /** True once the controller has asked the app to exit. */
  readonly confirmed: boolean;
  /** The controller's way out: from here on nothing holds the app open. */
  exit(code: number): void;
  /** Every other way of quitting goes through the controller first. */
  beforeQuit(event: { preventDefault: () => void }): void;
};

export function createQuitFlow({
  quit,
  exit,
}: {
  quit: () => unknown;
  exit: (code: number) => void;
}): QuitFlow {
  let confirmed = false;
  return {
    get confirmed() {
      return confirmed;
    },
    exit(code) {
      confirmed = true;
      exit(code);
    },
    beforeQuit(event) {
      if (confirmed) return;
      event.preventDefault();
      void quit();
    },
  };
}

export type KeyInput = {
  type: string;
  key: string;
  control: boolean;
  alt: boolean;
  meta: boolean;
  shift: boolean;
};

export type KeyboardContents = {
  on(
    event: "before-input-event",
    listener: (event: { preventDefault: () => void }, input: KeyInput) => void,
  ): unknown;
};

/**
 * Linux has no menu, so Ctrl+Q is handled on the window. Without it, a session with no tray
 * could only quit from the setup page. It goes through the controller like every other quit.
 */
export function installQuitShortcut(
  contents: KeyboardContents,
  platform: NodeJS.Platform,
  quit: () => unknown,
): void {
  if (platform !== "linux") return;
  contents.on("before-input-event", (event, { type, key, control, alt, meta, shift }) => {
    if (type !== "keyDown" || !control || alt || meta || shift || key.toLowerCase() !== "q") return;
    event.preventDefault();
    void quit();
  });
}

export type ZoomContents = {
  getZoomLevel(): number;
  setZoomLevel(level: number): void;
};

/** Chromium's zoom steps run from -8 to 9; these bounds keep the page usable. */
export const MIN_ZOOM_LEVEL = -3;
export const MAX_ZOOM_LEVEL = 5;
const ZOOM_STEP = 0.5;

/**
 * Linux has no menu, so the View menu's zoom shortcuts are handled on the window: Ctrl+= or
 * Ctrl++ zooms in, Ctrl+- zooms out and Ctrl+0 restores the actual size, as in other apps.
 */
export function installZoomShortcuts(
  contents: KeyboardContents & ZoomContents,
  platform: NodeJS.Platform,
): void {
  if (platform !== "linux") return;
  contents.on("before-input-event", (event, { type, key, control, alt, meta }) => {
    if (type !== "keyDown" || !control || alt || meta) return;
    const level = contents.getZoomLevel();
    let next: number;
    if (key === "=" || key === "+") next = Math.min(MAX_ZOOM_LEVEL, level + ZOOM_STEP);
    else if (key === "-" || key === "_") next = Math.max(MIN_ZOOM_LEVEL, level - ZOOM_STEP);
    else if (key === "0") next = 0;
    else return;
    event.preventDefault();
    contents.setZoomLevel(next);
  });
}

/** The application menu, or null for none: there is one on macOS only. */
export function applicationMenuTemplate(
  platform: NodeJS.Platform,
  quit: () => unknown,
): MenuItemConstructorOptions[] | null {
  return platform === "darwin" ? macosMenuTemplate(quit) : null;
}

/**
 * `macos_menu`. AppKit's built-in Quit would exit at once, so Quit and Cmd+Q are a plain item
 * that goes through the controller.
 */
export function macosMenuTemplate(quit: () => unknown): MenuItemConstructorOptions[] {
  return [
    {
      label: "Kohaku",
      submenu: [
        { role: "about", label: "About Kohaku" },
        { type: "separator" },
        { role: "hide", label: "Hide Kohaku" },
        { role: "hideOthers" },
        { role: "unhide" },
        { type: "separator" },
        {
          id: "managed-quit",
          label: "Quit Kohaku",
          accelerator: "Command+Q",
          click: () => void quit(),
        },
      ],
    },
    {
      label: "Edit",
      submenu: [
        { role: "undo" },
        { role: "redo" },
        { type: "separator" },
        { role: "cut" },
        { role: "copy" },
        { role: "paste" },
        { role: "selectAll" },
      ],
    },
    {
      // Text size is a WebUI setting; this zooms the whole window, as in other apps.
      label: "View",
      submenu: [
        { role: "resetZoom" },
        { role: "zoomIn", accelerator: "Command+=" },
        // Shift+= and the keypad's plus.
        { role: "zoomIn", accelerator: "Command+Plus", visible: false },
        { role: "zoomOut" },
        { type: "separator" },
        { role: "togglefullscreen" },
      ],
    },
    { label: "Window", submenu: [{ role: "minimize" }, { role: "zoom" }, { role: "close" }] },
  ];
}
