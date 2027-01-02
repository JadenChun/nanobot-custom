import { join } from "node:path";
import { app, BrowserWindow, Menu, nativeTheme, screen, type Session } from "electron";
import { usesWindowControlsOverlay } from "../shared/window-controls";
import { installEditContextMenu } from "./context-menu";
import {
  installHideOnClose,
  installQuitShortcut,
  installZoomShortcuts,
  WindowLifecycle,
} from "./lifecycle";
import { isGatewayPage, type GatewayOrigin } from "./navigation";
import { installPageLoadHooks } from "./page-load";
import { windowBackground, type WindowBackgrounds } from "./theme";
import {
  MIN_SIZE,
  placeWindow,
  readWindowState,
  saveWindowState,
} from "./window-state";

const useWindowControlsOverlay = usesWindowControlsOverlay(process.platform);
const TITLE_BAR_HEIGHT = 36;

// Older backends still serve a chat header inside the page. Give them a drag area
// above the page so the overlay cannot cover their controls.
const LEGACY_TITLE_BAR_CSS = `
  html:not(:has(#desktop-title-bar)) body {
    box-sizing: border-box;
    padding-top: env(titlebar-area-height, 0px);
  }
  html:not(:has(#desktop-title-bar)) body::before {
    content: "";
    position: fixed;
    top: 0;
    left: env(titlebar-area-x, 0px);
    width: env(titlebar-area-width, 100%);
    height: env(titlebar-area-height, 0px);
    -webkit-app-region: drag;
  }
`;

interface DesktopWindowOptions {
  session: Session;
  preload?: "setup" | "remote";
  title?: string;
  show?: boolean;
  bounds?: Electron.Rectangle;
  gateway: GatewayOrigin;
  backgrounds: WindowBackgrounds | null;
  quit: () => void;
  isQuitting: () => boolean;
  trayAvailable?: () => boolean;
  setWindowOpen?: (open: boolean) => void;
  requestMicrophone?: () => Promise<unknown>;
}

/** Gateway selection changes the session and its capabilities, not the window. */
export function createDesktopWindow(options: DesktopWindowOptions) {
  const statePath = join(app.getPath("userData"), "window-state.json");
  const { maximized, ...placedBounds } = placeWindow(
    readWindowState(statePath),
    screen.getAllDisplays().map((display) => display.workArea),
    screen.getPrimaryDisplay().workArea,
    process.platform,
  );
  const bounds = options.bounds ?? placedBounds;
  const window = new BrowserWindow({
    title: options.title ?? "Kohaku",
    ...bounds,
    show: options.show ?? true,
    // Painted before any page, so opening the window does not flash another colour.
    backgroundColor: windowBackground(options.backgrounds, nativeTheme.shouldUseDarkColors),
    minWidth: MIN_SIZE.width,
    minHeight: MIN_SIZE.height,
    ...(useWindowControlsOverlay && {
      titleBarStyle: "hidden",
      titleBarOverlay: {
        height: TITLE_BAR_HEIGHT,
        ...(process.platform === "linux" && { color: "#00000000", symbolColor: "#858585" }),
      },
    }),
    webPreferences: {
      session: options.session,
      preload: options.preload && join(app.getAppPath(), "dist", "preload", options.preload + ".js"),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
      webSecurity: true,
    },
  });
  if (maximized && options.show !== false) window.maximize();

  const saveState = () => saveWindowState(statePath, window, process.platform);
  const updateBackground = () => {
    const color = windowBackground(options.backgrounds, nativeTheme.shouldUseDarkColors);
    if (color !== undefined && !window.isDestroyed()) window.setBackgroundColor(color);
  };
  nativeTheme.on("updated", updateBackground);
  window.once("closed", () => nativeTheme.off("updated", updateBackground));

  const lifecycle = new WindowLifecycle({
    getWindow: () => window.isDestroyed() ? null : window,
    platform: process.platform,
    trayAvailable: options.trayAvailable ?? (() => false),
    setWindowOpen: options.setWindowOpen ?? (() => {}),
  });
  const contents = window.webContents;
  installQuitShortcut(contents, process.platform, options.quit);
  installZoomShortcuts(contents, process.platform);
  installEditContextMenu(contents, template => {
    if (!window.isDestroyed()) Menu.buildFromTemplate(template).popup({ window });
  });
  installPageLoadHooks(contents, {
    gateway: options.gateway,
    platform: process.platform,
    env: process.env,
    requestMicrophone: options.requestMicrophone ?? (async () => {}),
  });
  if (useWindowControlsOverlay) {
    contents.on("dom-ready", () => {
      const url = URL.parse(contents.getURL());
      if (url && isGatewayPage(url, options.gateway.current)) {
        void contents.insertCSS(LEGACY_TITLE_BAR_CSS).catch(() => {});
      }
    });
  }
  installHideOnClose(window, {
    isQuitting: options.isQuitting,
    saveState,
    hide: async () => {
      // The first-launch overlay can precede the first renderer navigation.
      if (contents.getURL()) return lifecycle.hide();
      if (process.platform === "darwin") window.hide();
      else window.minimize();
    },
  });
  return { window, lifecycle, saveState };
}
