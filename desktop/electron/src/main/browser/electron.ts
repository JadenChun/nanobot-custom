// Builds the real browser runtime from Electron objects. host.ts holds the logic and is tested
// with fakes; this file only creates the views, the park window and the browser session.

import { BrowserWindow, Menu, session, WebContentsView, type Session } from "electron";
import { installEditContextMenu } from "../context-menu";
import { installQuitShortcut, installZoomShortcuts } from "../lifecycle";
import type { GatewayOrigin } from "../navigation";
import { Bridge } from "./bridge";
import {
  BrowserHost,
  DEFAULT_VIEW_SIZE,
  SWEEP_INTERVAL_MS,
  type ViewLike,
  type WindowLike,
} from "./host";
import {
  BrowserUrlPolicy,
  installBrowserContentsPolicy,
  installBrowserSessionPolicy,
  type BrowserSessionLike,
} from "./policy";

/** The agent's and the user's shared profile. Persistent, and never the chat window's session. */
export const BROWSER_PARTITION = "persist:kohaku-browser";

export type BrowserRuntime = {
  host: BrowserHost;
  bridge: Bridge;
  /** True for contents that belong to a browser view, so the chat policies skip them. */
  isBrowserContents(contents: { session: Session }): boolean;
  /** Closes every view and stops the bridge. Safe to call twice. */
  shutdown(): Promise<void>;
};

export type BrowserRuntimeOptions = {
  gateway: GatewayOrigin;
  /** The chat window, or null while there is none. */
  getWindow: () => BrowserWindow | null;
  quit: () => unknown;
};

function protectedPorts(gateway: GatewayOrigin, bridge: () => Bridge | null): number[] {
  const ports: number[] = [];
  const origin = gateway.current;
  if (origin !== null) {
    const port = origin.port !== "" ? Number(origin.port) : origin.protocol === "https:" ? 443 : 80;
    ports.push(port);
  }
  const bridgePort = bridge()?.port ?? 0;
  if (bridgePort !== 0) ports.push(bridgePort);
  return ports;
}

export function createBrowserRuntime(options: BrowserRuntimeOptions): BrowserRuntime {
  const { gateway, getWindow, quit } = options;
  const browserSession = session.fromPartition(BROWSER_PARTITION);
  let bridge: Bridge | null = null;

  const policy = new BrowserUrlPolicy({
    protectedLoopbackPorts: () => protectedPorts(gateway, () => bridge),
    // A gateway on a non-loopback address is protected by its exact host and port.
    protectedHostPorts: () => {
      const origin = gateway.current;
      if (origin === null) return [];
      const port = origin.port !== "" ? origin.port : origin.protocol === "https:" ? "443" : "80";
      return [`${origin.hostname}:${port}`];
    },
  });

  const createView = (): ViewLike => {
    const view = new WebContentsView({
      webPreferences: {
        session: browserSession,
        sandbox: true,
        contextIsolation: true,
        nodeIntegration: false,
        webSecurity: true,
        webviewTag: false,
        devTools: false,
        backgroundThrottling: false,
        // The page must not take keyboard focus from the chat on its own.
        focusOnNavigation: false,
      },
    });
    const contents = view.webContents;
    installBrowserContentsPolicy(contents, policy);
    installEditContextMenu(contents, (template) => {
      const owner = BrowserWindow.fromWebContents(contents) ?? getWindow();
      if (owner !== null) Menu.buildFromTemplate(template).popup({ window: owner });
    });
    installQuitShortcut(contents, process.platform, quit);
    installZoomShortcuts(contents, process.platform);
    return view as unknown as ViewLike;
  };

  // A view in a window that was never shown renders nothing and ignores input, so the park
  // window is shown, but cannot be seen, focused or clicked: transparent, frameless and
  // click-through, and (where the platform allows) fully transparent and off screen.
  const createParkWindow = (): WindowLike => {
    const park = new BrowserWindow({
      show: false,
      frame: false,
      transparent: true,
      hasShadow: false,
      skipTaskbar: true,
      focusable: false,
      resizable: false,
      width: DEFAULT_VIEW_SIZE.width,
      height: DEFAULT_VIEW_SIZE.height,
      ...(process.platform === "darwin" ? {} : { x: -20_000, y: -20_000 }),
      webPreferences: { backgroundThrottling: false, sandbox: true, contextIsolation: true },
    });
    park.setIgnoreMouseEvents(true);
    if (process.platform !== "linux") park.setOpacity(0);
    park.showInactive();
    return park as unknown as WindowLike;
  };

  const host = new BrowserHost({
    policy,
    createView,
    createParkWindow,
    mainWindow: () => getWindow() as unknown as WindowLike | null,
  });
  bridge = new Bridge(host);
  const activeBridge = bridge;
  host.onTakeOver((viewId) => activeBridge.takeOver(viewId));
  installBrowserSessionPolicy(browserSession as unknown as BrowserSessionLike, policy, {
    onDownloadBlocked: (url, contents) => host.downloadBlocked(contents, url),
  });

  const sweeper = setInterval(() => host.sweep(), SWEEP_INTERVAL_MS);
  sweeper.unref();

  return {
    host,
    bridge,
    isBrowserContents: (contents) => contents.session === browserSession,
    shutdown: async () => {
      clearInterval(sweeper);
      host.dispose();
      await activeBridge.stop();
    },
  };
}
