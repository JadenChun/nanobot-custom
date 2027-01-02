import { Gateways, gatewayMenu } from "./gateways";
import { join } from "node:path";
import {
  app,
  BrowserWindow,
  dialog,
  ipcMain,
  Menu,
  nativeImage,
  nativeTheme,
  protocol,
  screen,
  session,
  shell,
  systemPreferences,
  Tray,
  type NativeImage,
  type Session,
} from "electron";
import { BROWSER_EVENT_CHANNEL } from "../shared/browser";
import { installBrowserChatBridge } from "./browser/chat-bridge";
import { createBrowserRuntime, type BrowserRuntime } from "./browser/electron";
import type { ChatWindowLike } from "./browser/host";
import { runCliCommand } from "./cli";
import { installEditContextMenu } from "./context-menu";
import { Controller, type InitialSelection } from "./controller";
import {
  createElectronHost,
  installPermissionPolicy,
  redactFragments,
  redactWarnings,
  windowPartition,
} from "./electron-host";
import { runtimeFiles, userDataDirectory } from "./install-manifest";
import { pushState, registerIpc } from "./ipc";
import {
  createQuitFlow,
  installHideOnClose,
  installQuitShortcut,
  installZoomShortcuts,
  WindowLifecycle,
} from "./lifecycle";
import { createMicrophone } from "./microphone";
import { GatewayOrigin, installNavigationPolicy, isGatewayPage, REMOTE_SCHEME } from "./navigation";
import { GATEWAY_SCHEME } from "./remote-scheme";
import { installPageLoadHooks } from "./page-load";
import { defaultRoots, load } from "./preferences";
import {
  serveSetupFile,
  SETUP_PAGE_URL,
  SETUP_SCHEME,
} from "./setup-scheme";
import { acquire, createPendingFocus, type InstanceResult } from "./single-instance";
import { testOverrides } from "./test-overrides";
import {
  installThemeBridge,
  readThemeChoice,
  readWindowBackgrounds,
  windowBackground,
  writeThemeChoice,
  type WindowBackgrounds,
} from "./theme";
import { startAppTray, trayFactory, type AppTray } from "./tray";
import {
  MIN_SIZE,
  placeWindow,
  readWindowState,
  saveWindowState,
} from "./window-state";

// `__dirname` is not used: `bun build` replaces it with the source directory.
const appRoot = app.getAppPath();
const { manifestPath, setupRoot, iconPath } = runtimeFiles({
  isPackaged: app.isPackaged,
  appRoot,
  resourcesPath: process.resourcesPath,
});

const overrides = testOverrides(app.isPackaged, process.env);
// Set before anything reads it: the single-instance lock is scoped to this directory.
app.setPath("userData", overrides.userData ?? userDataDirectory(app.getPath("appData")));

const useWindowControlsOverlay = process.platform === "linux" || process.platform === "darwin";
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

function createWindow(
  windowSession: Session,
  statePath: string,
  backgrounds: WindowBackgrounds | null,
): BrowserWindow {
  const { maximized, ...bounds } = placeWindow(
    readWindowState(statePath),
    screen.getAllDisplays().map((display) => display.workArea),
    screen.getPrimaryDisplay().workArea,
    process.platform,
  );
  const window = new BrowserWindow({
    title: "Kohaku",
    ...bounds,
    // Painted before any page, so opening the window does not flash another colour.
    backgroundColor: windowBackground(backgrounds, nativeTheme.shouldUseDarkColors),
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
      session: windowSession,
      preload: join(appRoot, "dist", "preload", "setup.js"),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
      webSecurity: true,
    },
  });
  if (maximized) window.maximize();
  // The controller may navigate to chat before this load finishes, which aborts it.
  window.loadURL(SETUP_PAGE_URL).catch(() => {});
  return window;
}

/** The menu bar does not scale icons, so macOS gets an 18 point one at twice the pixels. */
function trayIcon(): NativeImage {
  const icon = nativeImage.createFromPath(iconPath);
  if (process.platform !== "darwin" || icon.isEmpty()) return icon;
  const pixels = icon.resize({ width: 36, height: 36 }).toPNG();
  return nativeImage.createFromBuffer(pixels, { scaleFactor: 2 });
}

// `select_initial` in main.rs. Null means the single-instance check itself failed.
function selectInitial(instance: InstanceResult | null): InitialSelection {
  if (instance === null) return { error: "host_lock_unavailable" };
  try {
    return { preferences: load() };
  } catch (error) {
    return { error: typeof error === "string" ? error : "preferences_unavailable" };
  }
}

async function start(): Promise<void> {
  redactWarnings(process);
  // For machines whose GPU driver breaks rendering. Only possible before the app is ready.
  if (process.env.KOHAKU_DESKTOP_DISABLE_GPU === "1") app.disableHardwareAcceleration();

  protocol.registerSchemesAsPrivileged([
    { scheme: REMOTE_SCHEME, privileges: { standard: true, secure: true, supportFetchAPI: true, corsEnabled: true } },
    { scheme: GATEWAY_SCHEME, privileges: { standard: true, secure: true } },
    { scheme: SETUP_SCHEME, privileges: { standard: true, secure: true } },
  ]);

  // The controller allows the gateway origin before loading chat and clears it afterwards.
  const gateway = new GatewayOrigin();
  // Created after the app is ready. The agent's browser views have their own policy.
  let browser: BrowserRuntime | null = null;
  app.on("web-contents-created", (_event, contents) => {
    if (browser?.isBrowserContents(contents)) return;
    installNavigationPolicy(contents, {
      gateway,
      openExternal: (url) => shell.openExternal(url),
    });
    if (!app.isPackaged) {
      contents.on("console-message", ({ level, message, sourceId, lineNumber }) => {
        const line = `[renderer ${level}] ${message} (${sourceId}:${lineNumber})`;
        console.log(redactFragments(line));
      });
    }
  });

  // Before any window exists. A second launch may arrive before there is one to reveal.
  const secondLaunch = createPendingFocus();
  let instance: InstanceResult | null = null;
  try {
    instance = acquire({ app, focus: secondLaunch.focus });
  } catch {
    // Without a verified instance the controller starts nothing.
  }
  if (instance !== null && instance.kind !== "primary") {
    app.exit(0);
    return;
  }

  await app.whenReady();
  const partition = windowPartition(process.platform);
  const windowSession =
    partition === null ? session.defaultSession : session.fromPartition(partition);
  const roots = defaultRoots();
  // Before any window (including the gateway picker or remote chat): the saved theme decides `prefers-color-scheme`.
  nativeTheme.themeSource = readThemeChoice(roots);
  let window: BrowserWindow | null = null;
  const gateways = instance ? new Gateways(() => app.quit(), () => window, gateway) : null;
  if (gateways?.shouldChoose()) {
    secondLaunch.attach(() => gateways.reveal());
    gateways.startRemote();
    return;
  }
  const backgrounds = readWindowBackgrounds(join(setupRoot, "theme.json"));
  installThemeBridge({
    ipcMain,
    nativeTheme,
    gateway,
    save: (choice) => writeThemeChoice(roots, choice),
  });
  const microphone = createMicrophone({
    roots,
    systemPreferences,
    showMessageBox: (options) =>
      window ? dialog.showMessageBox(window, options) : dialog.showMessageBox(options),
  });
  installPermissionPolicy(windowSession, gateway, microphone);
  windowSession.protocol.handle(SETUP_SCHEME, (request) =>
    serveSetupFile(setupRoot, request.url),
  );
  windowSession.registerPreloadScript({
    type: "frame",
    filePath: join(appRoot, "dist", "preload", "chat.js"),
  });

  const statePath = join(app.getPath("userData"), "window-state.json");
  window = createWindow(windowSession, statePath, backgrounds);
  nativeTheme.on("updated", () => {
    const color = windowBackground(backgrounds, nativeTheme.shouldUseDarkColors);
    if (window !== null && color !== undefined) window.setBackgroundColor(color);
  });
  window.on("closed", () => {
    window = null;
  });
  const saveState = (): void => {
    if (window !== null) saveWindowState(statePath, window, process.platform);
  };

  // The closures below run only after `controller` exists.
  const quitFlow = createQuitFlow({
    quit: () => controller.quit(),
    exit: (code) => app.exit(code),
  });
  const lifecycle = new WindowLifecycle({
    getWindow: () => window,
    platform: process.platform,
    trayAvailable: () => controller.trayAvailable,
    setWindowOpen: (open) => controller.setWindowOpen(open),
  });
  let tray: AppTray | null = null;
  const browserRuntime = createBrowserRuntime({
    gateway,
    getWindow: () => window,
    quit: () => controller.quit(),
  });
  browser = browserRuntime;
  // Views belong to a gateway's sessions; a different gateway must not inherit them.
  const controllerGateway = {
    allow: (origin: URL): void => {
      if (gateway.current !== null && gateway.current.origin !== origin.origin) {
        browserRuntime.host.closeAll();
      }
      gateway.allow(origin);
    },
    clear: (): void => {
      gateway.clear();
      browserRuntime.host.closeAll();
    },
  };
  const host = createElectronHost({
    getWindow: () => window,
    lifecycle,
    isRunning: () => controller.snapshot().state === "running",
    clearGateway: () => controllerGateway.clear(),
    setTrayStatus: (label, visible) => tray?.setStatus(label, visible),
    exit: (code) => {
      tray?.destroy();
      saveState();
      void browserRuntime.shutdown();
      quitFlow.exit(code);
    },
  });
  browserRuntime.host.watchChatWindow(window as unknown as ChatWindowLike);
  app.on("will-quit", () => void browserRuntime.shutdown());
  const instanceVerified = instance !== null;
  const controller = new Controller({
    host,
    gateway: controllerGateway,
    browserHost: { address: () => browserRuntime.bridge.start(), pid: process.pid },
    initial: selectInitial(instance),
    instanceVerified,
  });
  // The WebUI's Browser tab places the session's native view over its own placeholder.
  installBrowserChatBridge({
    ipcMain,
    gateway,
    host: browserRuntime.host,
    available: () => controller.browserPublished,
    zoomFactor: () => window?.webContents.getZoomFactor() ?? 1,
    send: (event) => {
      if (window !== null && !window.isDestroyed()) {
        window.webContents.send(BROWSER_EVENT_CHANNEL, event);
      }
    },
  });
  // `focus_control_window`, for a second launch and the tray's Open Chat.
  const focus = (): void => {
    if (process.platform === "darwin") app.focus({ steal: true });
    host.revealWindow();
  };
  if (instanceVerified) {
    tray = startAppTray({
      controller,
      platform: process.platform,
      icon: trayIcon(),
      createTray: trayFactory(process.platform, Tray),
      buildMenu: (template) => Menu.buildFromTemplate(template),
      onOpen: focus,
    });
    controller.refreshTrayLabel();
  }
  installQuitShortcut(window.webContents, process.platform, () => controller.quit());
  installZoomShortcuts(window.webContents, process.platform);
  installEditContextMenu(window.webContents, (template) => {
    if (window !== null) Menu.buildFromTemplate(template).popup({ window });
  });
  installPageLoadHooks(window.webContents, {
    gateway,
    platform: process.platform,
    env: process.env,
    requestMicrophone: () => microphone.requestOnFirstChat(),
  });
  if (useWindowControlsOverlay) {
    const contents = window.webContents;
    contents.on("dom-ready", () => {
      const url = URL.parse(contents.getURL());
      if (url && isGatewayPage(url, gateway.current)) {
        void contents.insertCSS(LEGACY_TITLE_BAR_CSS).catch(() => {});
      }
    });
  }

  installHideOnClose(window, {
    isQuitting: () => quitFlow.confirmed,
    saveState,
    hide: () => lifecycle.hide(),
  });
  // Cmd+Q, the Dock's Quit and signals go through the controller, which stops a managed
  // gateway and then exits. An unconfirmed stop keeps the app running.
  app.on("before-quit", quitFlow.beforeQuit);
  // A click on the Dock icon.
  app.on("activate", () => host.revealWindow());
  // Replaces Electron's default menu, which offers Reload and DevTools.
  gatewayMenu(() => controller.quit(), () => gateways?.choose());
  registerIpc(ipcMain, {
    controller,
    showOpenDialog: (options) =>
      window ? dialog.showOpenDialog(window, options) : dialog.showOpenDialog(options),
  });
  window.on("closed", pushState(controller, window.webContents));
  // Last: a second launch seen during startup is applied to a fully wired window.
  secondLaunch.attach(focus);
}

// Before `start`: these flags must exit without taking the single-instance lock.
const cli = runCliCommand(process.argv.slice(app.isPackaged ? 1 : 2), {
  version: app.getVersion(),
  manifestPath,
});
if (cli) {
  if (cli.stdout) console.log(cli.stdout);
  if (cli.stderr) console.error(cli.stderr);
  app.exit(cli.exitCode);
} else {
  void start();
}
