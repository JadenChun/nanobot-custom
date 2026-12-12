// ShellHost for the single BrowserWindow, and the policy of the session it uses. Only types
// are imported from Electron.
import type { BrowserWindow, Session } from "electron";
import type { WindowLifecycle } from "./lifecycle";
import type { GatewayOrigin } from "./navigation";
import { SETUP_PAGE_URL } from "./setup-scheme";
import type { ShellHost } from "./shell-host";

const GATEWAY_READY_SCRIPT = "window.dispatchEvent(new Event('nanobot:desktop-gateway-ready'));";

/** Removes URL fragments: the chat URL's fragment carries a credential. */
export function redactFragments(text: string): string {
  return text.replace(/#[^\s)]*?(?=:\d+\)|[\s)]|$)/g, "#[redacted]");
}

type WarningSource = {
  removeAllListeners(event: "warning"): unknown;
  on(event: "warning", listener: (warning: Error) => void): unknown;
};

/**
 * Electron emits a process warning quoting the full URL of every failed load, even when the
 * `loadURL` rejection is handled. This replaces Node's printer with one that redacts it.
 */
export function redactWarnings(
  source: WarningSource,
  print: (line: string) => void = console.warn,
): void {
  source.removeAllListeners("warning");
  source.on("warning", (warning) => {
    print(`${warning.name}: ${redactFragments(warning.message)}`);
  });
}

/**
 * The window's session partition, or null for the default persistent one. Tauri uses a
 * non-persistent web view store on macOS (`incognito: true`) and persists on Linux.
 */
export function windowPartition(platform: NodeJS.Platform): string | null {
  // A partition without the `persist:` prefix lives in memory.
  return platform === "darwin" ? "kohaku-desktop" : null;
}

export type MicrophoneAsk = {
  origin: string;
  allowedGatewayOrigin: string;
  mediaTypes: readonly string[];
};

/** Decides audio capture for the current gateway. Everything else is already denied. */
export type MicrophoneHooks = {
  request: (ask: MicrophoneAsk) => boolean | Promise<boolean>;
  /** Answers Chromium's synchronous permission checks. */
  check: (ask: MicrophoneAsk) => boolean;
};

const DENY_MICROPHONE: MicrophoneHooks = { request: () => false, check: () => false };

/** Null unless this is the main frame of the current gateway asking for audio and no more. */
function microphoneAsk(
  gateway: URL | null,
  permission: string,
  isMainFrame: boolean | undefined,
  mediaTypes: readonly string[],
  urls: readonly (string | undefined)[],
): MicrophoneAsk | null {
  if (gateway === null || permission !== "media" || isMainFrame !== true) return null;
  if (mediaTypes.length === 0 || mediaTypes.some((type) => type !== "audio")) return null;
  const present = urls.filter((url) => url !== undefined && url !== "") as string[];
  if (present.length === 0) return null;
  if (present.some((url) => URL.parse(url)?.origin !== gateway.origin)) return null;
  return { origin: gateway.origin, allowedGatewayOrigin: gateway.origin, mediaTypes };
}

// What the chat page uses beyond the microphone: copy buttons and the full-screen button of
// media controls. Tauri's web view allows both.
const GATEWAY_PERMISSIONS = new Set(["clipboard-sanitized-write", "fullscreen"]);

/** Whether the requester, and every other origin Electron names for it, is the gateway. */
function fromGateway(
  gateway: URL | null,
  requester: string | undefined,
  others: readonly (string | undefined)[],
): boolean {
  if (gateway === null || !requester) return false;
  return [requester, ...others].every(
    (url) => url === undefined || url === "" || URL.parse(url)?.origin === gateway.origin,
  );
}

/**
 * Denies every permission except, for the current gateway only, the microphone, sanitized
 * clipboard writes and full screen.
 */
export function installPermissionPolicy(
  session: Pick<Session, "setPermissionRequestHandler" | "setPermissionCheckHandler">,
  gateway: Pick<GatewayOrigin, "current">,
  microphone: MicrophoneHooks = DENY_MICROPHONE,
): void {
  session.setPermissionRequestHandler((_contents, permission, callback, details) => {
    const { isMainFrame, requestingUrl, securityOrigin, mediaTypes } = details as {
      isMainFrame?: boolean;
      requestingUrl?: string;
      securityOrigin?: string;
      mediaTypes?: string[];
    };
    if (GATEWAY_PERMISSIONS.has(permission)) {
      return callback(fromGateway(gateway.current, requestingUrl, [securityOrigin]));
    }
    const ask = microphoneAsk(
      gateway.current,
      permission,
      isMainFrame,
      mediaTypes ?? [],
      [requestingUrl, securityOrigin],
    );
    if (ask === null) return callback(false);
    new Promise<boolean>((resolve) => resolve(microphone.request(ask))).then(
      // The selection may have changed while the user was being asked.
      (granted) => callback(granted && gateway.current?.origin === ask.origin),
      () => callback(false),
    );
  });
  session.setPermissionCheckHandler((_contents, permission, requestingOrigin, details) => {
    const { isMainFrame, requestingUrl, securityOrigin, embeddingOrigin, mediaType } = details;
    if (GATEWAY_PERMISSIONS.has(permission)) {
      const others = [requestingUrl, securityOrigin, embeddingOrigin];
      return fromGateway(gateway.current, requestingOrigin, others);
    }
    const ask = microphoneAsk(
      gateway.current,
      permission,
      isMainFrame,
      mediaType === undefined ? [] : [mediaType],
      [requestingOrigin, requestingUrl, securityOrigin],
    );
    return ask !== null && microphone.check(ask);
  });
}

export type ElectronHostOptions = {
  /** Null once the window has been closed. */
  getWindow: () => BrowserWindow | null;
  lifecycle: Pick<WindowLifecycle, "reveal">;
  /** Whether the controller's state is `running`. */
  isRunning: () => boolean;
  clearGateway: () => void;
  /** The tray's `setStatus`. */
  setTrayStatus: (label: string, visible: boolean) => void;
  exit: (code: number) => void;
};

export function createElectronHost({
  getWindow,
  lifecycle,
  isRunning,
  clearGateway,
  setTrayStatus,
  exit,
}: ElectronHostOptions): ShellHost {
  const live = (): BrowserWindow | null => {
    const window = getWindow();
    return window === null || window.isDestroyed() ? null : window;
  };
  const loadSetup = (window: BrowserWindow): void => {
    // A later navigation may abort this one.
    window.loadURL(SETUP_PAGE_URL).catch(() => {});
    window.setTitle("Kohaku");
  };
  // `show_setup`: with no backend running, the window must not stay on a gateway page.
  const showSetup = (): void => {
    const window = live();
    if (window === null) return;
    if (!isRunning() && window.webContents.getURL() !== SETUP_PAGE_URL) {
      clearGateway();
      loadSetup(window);
    }
    lifecycle.reveal();
  };

  return {
    // `focus_control_window`.
    revealWindow() {
      if (isRunning()) lifecycle.reveal();
      else showSetup();
    },
    showSetup,
    returnToSetup() {
      const window = live();
      if (window === null) return;
      loadSetup(window);
      lifecycle.reveal();
    },
    loadChat(url) {
      const window = live();
      if (window === null) return Promise.reject("chat_window_unavailable");
      const contents = window.webContents;
      const origin = new URL(url).origin;
      return new Promise((resolve, reject) => {
        // `loadURL` resolves only after the whole page has loaded; the commit is enough.
        const committed = (_event: unknown, target: string) => {
          if (URL.parse(target)?.origin !== origin) return;
          contents.off("did-navigate", committed);
          resolve();
        };
        contents.on("did-navigate", committed);
        window.loadURL(url).then(
          () => {
            contents.off("did-navigate", committed);
            resolve();
          },
          () => {
            contents.off("did-navigate", committed);
            // Electron's error quotes the URL, which carries the credential.
            reject("chat_window_unavailable");
          },
        );
      });
    },
    isOnOrigin(origin) {
      return URL.parse(live()?.webContents.getURL() ?? "")?.origin === origin;
    },
    notifyGatewayReady() {
      const window = live();
      if (window === null) throw "chat_window_unavailable";
      window.webContents.executeJavaScript(GATEWAY_READY_SCRIPT).catch(() => {});
    },
    setTrayStatus,
    exit,
  };
}
