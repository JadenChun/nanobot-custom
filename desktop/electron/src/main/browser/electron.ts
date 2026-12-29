// Builds the real browser runtime from Electron objects. host.ts holds the logic and is tested
// with fakes; this file only creates the views, the park window and the browser session.

import { BrowserWindow, Menu, session, View, WebContentsView, type Session } from "electron";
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

  // A never-shown window can stall capture and page input. Wayland can also place a
  // shown helper anywhere. Keep Linux previews under a cover in the chat window
  // in a child view, which has no taskbar or window-switcher entry of its own.
  const createParkWindow = (): WindowLike => {
    if (process.platform === "linux") {
      const main = getWindow();
      if (!main || main.isDestroyed()) throw new Error("The chat window is unavailable.");
      const container = new View();
      const cover = new View();
      const corner = { x: 0, y: 0, width: 1, height: 1 };
      container.setBounds(corner);
      cover.setBounds(corner);
      cover.setBackgroundColor(main.getBackgroundColor());
      container.addChildView(cover);
      main.contentView.addChildView(container);
      return {
        contentView: {
          addChildView: (view) => container.addChildView(view as unknown as WebContentsView, 0),
          removeChildView: (view) => container.removeChildView(view as unknown as WebContentsView),
        },
        getContentBounds: () => container.getBounds(),
        isDestroyed: () => main.isDestroyed(),
        destroy: () => main.contentView.removeChildView(container),
      };
    }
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
      ...(process.platform === "win32" ? { x: -20_000, y: -20_000 } : {}),
      webPreferences: { backgroundThrottling: false, sandbox: true, contextIsolation: true },
    });
    park.setIgnoreMouseEvents(true);
    park.setOpacity(0);
    park.showInactive();
    return park as unknown as WindowLike;
  };

  const host = new BrowserHost({
    policy,
    createView,
    createParkWindow,
    parkInChat: process.platform === "linux",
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
