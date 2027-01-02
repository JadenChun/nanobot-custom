import { app, type BrowserWindow, WebContentsView, dialog, ipcMain, Menu, powerMonitor, safeStorage, session, shell } from "electron";
import { existsSync, mkdirSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";
import { deleteChoiceFile, readChoiceFile, writeChoiceFile } from "./choice-file";
import { installEditContextMenu } from "./context-menu";
import { createDesktopWindow } from "./desktop-window";
import type { WindowBackgrounds } from "./theme";
import { applicationMenuTemplate } from "./lifecycle";
import { type GatewayOrigin, REMOTE_SCHEME } from "./navigation";
import { defaultRoots, preferencePath } from "./preferences";
import { createProfileStore } from "./profile-store";
import { serveRemoteMedia } from "./remote-media";
import { createProfile, gatewayName, normalizeGatewayName, parseTarget, RemoteClient, type Profile } from "./remote-client";
import {
  buildRemoteCsp,
  GATEWAY_PICKER_CSP,
  GATEWAY_PICKER_HOST,
  GATEWAY_PICKER_URL,
  GATEWAY_SCHEME,
  serveSchemeFile,
} from "./remote-scheme";

const roots = defaultRoots();
const scheme = REMOTE_SCHEME;
const selectionFile = "selected-gateway";

const SHARED_THEME_ASSETS = new Set(["/tokens.css", "/boot-splash.css", "/icon.png", "/theme.js"]);

export function gatewayMenu(quit: () => unknown, choose: () => void) {
  const menu = applicationMenuTemplate(process.platform, quit) ?? [];
  menu.push({ label: "Gateway", submenu: [
    { label: "Choose Gateway…", accelerator: "CmdOrCtrl+Shift+G", click: choose },
  ] });
  Menu.setApplicationMenu(Menu.buildFromTemplate(menu));
}

export class Gateways {
  private readonly selection = readChoiceFile(roots, selectionFile, 128);
  private activeId = this.selection ?? "";
  get active() { return this.activeId; }
  private draft?: Profile;
  private quitting = false;

  shouldChoose() {
    if (this.activeId || process.argv.includes("--choose-gateway")) return true;
    try {
      return app.isPackaged && this.selection === null && !existsSync(preferencePath(roots));
    } catch { return false; }
  }
  private picker?: WebContentsView;
  private pickerHost?: BrowserWindow;
  private chatProfile?: Profile;
  private desktop?: ReturnType<typeof createDesktopWindow>;
  private get chat() { return this.desktop?.window; }
  private connecting?: RemoteClient;
  private client?: RemoteClient;
  private opening = false;
  private switching = false;
  private remoteMode = false;
  private swapping = false;
  private readonly profileStore = createProfileStore({ roots, storage: safeStorage });
  private readonly base = app.getAppPath();
  private readonly pickerRoot = join(this.base, "gateway");
  private readonly directory = join(app.getPath("userData"), "tailnet");
  private readonly helper = join(app.isPackaged ? process.resourcesPath : join(this.base, "dist"), "kohaku-tsnet");

  constructor(
    private readonly quit: () => void,
    private readonly local: () => BrowserWindow | null,
    private readonly gateway: GatewayOrigin,
    private readonly backgrounds: WindowBackgrounds | null,
    private readonly setupRoot: string,
  ) {
    ipcMain.on("choose-gateway", event => {
      if (event.senderFrame === event.sender.mainFrame &&
          (event.sender === this.local()?.webContents || event.sender === this.chat?.webContents))
        this.choose();
    });
    ipcMain.handle("gateway-picker", async (event, action, value, code) => {
      if (event.sender !== this.picker?.webContents || event.senderFrame !== event.sender.mainFrame ||
          event.senderFrame.url.replace(/#.*$/, "") !== GATEWAY_PICKER_URL) throw Error("Invalid window");
      if (this.switching) return;
      if (action === "list") {
        const items = [{ id: "", name: "This computer", host: "Local gateway" }];
        try {
          for (const item of this.profileStore.load()) items.push({ id: item.id, name: gatewayName(item), host: new URL(item.origin).host });
        } catch { this.progress("Unlock your keychain to access saved gateways.", false, false); }
        return {
          active: this.activeId,
          connected: Boolean(this.client || this.local()),
          items,
        };
      }
      if (action === "dismiss" && (this.client || this.local())) return this.closePicker();
      if (action === "rename" && !this.connecting) {
        const items = this.profileStore.load();
        const item = items.find(entry => entry.id === value);
        if (!item) throw Error("Gateway no longer available.");
        item.displayName = normalizeGatewayName(code);
        this.profileStore.save(items);
        if (item.id === this.chatProfile?.id && this.chat) {
          this.chatProfile = item;
          this.chat.setTitle("Kohaku · " + gatewayName(item));
          this.chat.webContents.send("gateway-name", gatewayName(item));
        }
        return true;
      }
      if (action === "login") {
        const login = this.connecting?.login;
        if (login) await shell.openExternal(login);
      }
      if (action === "cancel") this.cancel();
      if (action === "ready" && this.opening) {
        this.opening = false;
        return this.connect(this.activeId);
      }
      if (action === "select") {
        if (value === this.activeId && (value ? this.client : this.local())) {
          this.closePicker();
          this.reveal();
        } else if (!value) this.switchTo("");
        else return this.connect(value);
      }
      if (action === "pair") return this.connect("", parseTarget(value, code));
      if (action === "forget" && value && (value !== this.activeId || !this.client)) {
        const items = this.profileStore.load();
        const item = items.find(entry => entry.id === value);
        if (!item || !this.pickerHost) return;
        const answer = await dialog.showMessageBox(this.pickerHost, {
          message: "Forget " + item.origin + " on this computer?",
          detail: "You’ll need to pair again. Revoke this device on the host to remove its access.",
          buttons: ["Cancel", "Forget"], cancelId: 0,
        });
        if (answer.response === 1 && !this.switching) {
          this.cancel();
          this.profileStore.save(this.profileStore.load().filter(entry => entry.id !== value));
          rmSync(join(this.directory, item.id), { recursive: true, force: true });
          if (value === this.activeId) {
            deleteChoiceFile(roots, selectionFile);
            this.activeId = "";
          }
        }
      }
    });
    ipcMain.handle("gateway-client", (event, op, target, data) => {
      if (!this.client || event.sender !== this.chat?.webContents ||
          event.senderFrame !== event.sender.mainFrame ||
          !event.senderFrame.url.startsWith(scheme + "://") ||
          !Number.isSafeInteger(target) || target < 0) throw Error("Invalid remote session");
      return this.client.transport(op, target, data);
    });
    app.on("will-quit", () => { this.cancel(); this.client?.stop(); });
    powerMonitor.on("resume", () => {
      void this.client?.transport("resume", 0, null).catch(() => {});
      this.chat?.webContents.send("gateway-resume");
    });
  }

  startRemote() {
    this.remoteMode = true;
    this.opening = !!this.active && !process.argv.includes("--choose-gateway");
    app.on("before-quit", () => {
      this.quitting = true;
      this.desktop?.saveState();
    });
    gatewayMenu(() => app.quit(), () => this.choose());
    app.on("activate", () => this.reveal());
    app.on("window-all-closed", () => {
      if (!this.swapping) app.quit();
    });
    // Use the same window for connection progress and the eventual chat.
    if (this.active) {
      let profile: Profile | undefined;
      try { profile = this.profileStore.load().find(item => item.id === this.active); }
      catch { /* The picker reports locked storage. */ }
      if (profile) this.createChat(profile);
    }
    if (!this.desktop) {
      // First launch has no paired session. Keep the picker in the same shell.
      this.desktop = createDesktopWindow({
        session: session.fromPartition("gateway-startup"),
        gateway: this.gateway,
        backgrounds: this.backgrounds,
        quit: this.quit,
        isQuitting: () => this.quitting,
      });
    }
    this.choose({ boot: this.opening });
  }

  reveal() {
    if (this.desktop) {
      this.desktop.lifecycle.reveal();
      this.picker?.webContents.focus();
      return;
    }
    const window = this.pickerHost ?? this.local();
    window?.show();
    window?.focus();
  }

  choose(options?: { boot?: boolean }) {
    if (this.picker) return this.reveal();
    const pickerSession = session.fromPartition("kohaku-gateway-picker");
    pickerSession.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
    pickerSession.setPermissionCheckHandler(() => false);
    if (pickerSession.protocol.isProtocolHandled(GATEWAY_SCHEME)) {
      pickerSession.protocol.unhandle(GATEWAY_SCHEME);
    }
    pickerSession.protocol.handle(GATEWAY_SCHEME, request => {
      let pathname = "";
      try { pathname = decodeURIComponent(new URL(request.url).pathname); } catch {}
      const root = SHARED_THEME_ASSETS.has(pathname) ? this.setupRoot : this.pickerRoot;
      return serveSchemeFile({
        scheme: GATEWAY_SCHEME,
        host: GATEWAY_PICKER_HOST,
        root,
        requestUrl: request.url,
        method: request.method,
        csp: GATEWAY_PICKER_CSP,
      });
    });
    const host = this.pickerHost = this.chat ?? this.local() ?? undefined;
    if (!host) {
      pickerSession.protocol.unhandle(GATEWAY_SCHEME);
      return;
    }
    const picker = this.picker = new WebContentsView({
      webPreferences: { session: pickerSession, sandbox: true, contextIsolation: true, nodeIntegration: false,
        preload: join(this.base, "dist/preload/gateways.js") },
    });
    picker.setBackgroundColor("#00000000");
    const fit = () => {
      const { width, height } = host.getContentBounds();
      picker.setBounds({ x: 0, y: 0, width, height });
    };
    host.contentView.addChildView(picker);
    fit();
    host.on("resize", fit);
    const closed = () => { if (!picker.webContents.isDestroyed()) picker.webContents.close(); };
    host.once("closed", closed);
    picker.webContents.once("destroyed", () => {
      host.off("resize", fit);
      host.off("closed", closed);
      pickerSession.protocol.unhandle(GATEWAY_SCHEME);
      this.picker = undefined;
      this.pickerHost = undefined;
      this.cancel();
      this.discardDraft();
      if (!host.isDestroyed()) {
        host.contentView.removeChildView(picker);
        host.webContents.focus();
      }
    });
    installEditContextMenu(picker.webContents, template =>
      Menu.buildFromTemplate(template).popup({ window: host }));
    this.reveal();
    const targetUrl = options?.boot ? `${GATEWAY_PICKER_URL}#boot` : GATEWAY_PICKER_URL;
    void picker.webContents.loadURL(targetUrl).then(() => {
      if (this.picker === picker) picker.webContents.focus();
    });
  }

  private closePicker() {
    this.picker?.webContents.close();
  }

  private progress(message: string, login = false, busy = true) {
    this.picker?.webContents.send("gateway-progress", message, login, busy);
  }

  private cancel() {
    const attempt = this.connecting;
    this.connecting = undefined;
    attempt?.stop();
  }

  private discardDraft() {
    if (this.draft) rmSync(join(this.directory, this.draft.id), { recursive: true, force: true });
    this.draft = undefined;
  }

  private async connect(id: string, target?: ReturnType<typeof parseTarget>) {
    this.cancel();
    const items = this.profileStore.load();

    if (target && items.some(item => item.origin === target.origin))
      throw Error("Already saved. Select this gateway or forget it before pairing again.");
    if (target) {
      this.profileStore.checkStorage();
      if (this.draft?.origin !== target.origin) this.discardDraft();
      this.draft ??= createProfile(target);
    }
    const profile = target ? this.draft : items.find(item => item.id === id);
    if (!profile) throw Error("Select a saved gateway or pair again.");
    const directory = join(this.directory, profile.id);
    mkdirSync(directory, { mode: 0o700, recursive: true });
    const attempt = this.connecting = new RemoteClient(profile, this.helper, directory);
    try {
      await attempt.connect((message, login) => {
        if (this.connecting === attempt) this.progress(message, login);
      }, target);
      if (attempt !== this.connecting) return;
      if (target) {
        this.profileStore.save([...items, profile]);
        this.draft = undefined;
      }
      if (this.chatProfile?.id !== profile.id) {
        if (this.remoteMode) {
          await this.switchRemoteInProcess(profile, attempt);
        } else {
          attempt.stop();
          this.switchTo(profile.id);
        }
      } else {
        this.connecting = undefined;
        this.client = attempt;
        await this.showChat(profile);
      }
    } catch (error) {
      if (this.connecting !== attempt && this.client !== attempt) return;
      this.cancel();
      if (this.client === attempt) this.client = undefined;
      attempt.stop();
      throw error;
    }
  }

  private async switchRemoteInProcess(profile: Profile, attempt: RemoteClient) {
    writeChoiceFile(roots, selectionFile, profile.id);
    if (readChoiceFile(roots, selectionFile, 128) !== profile.id) {
      throw Error("Could not save gateway selection.");
    }
    this.activeId = profile.id;
    const previousDesktop = this.desktop;
    const previousClient = this.client;
    const previousWindow = previousDesktop?.window;
    const previousBounds = previousWindow && !previousWindow.isDestroyed()
      ? previousWindow.getBounds()
      : undefined;
    const wasMaximized = previousWindow && !previousWindow.isDestroyed()
      ? previousWindow.isMaximized()
      : false;
    this.swapping = true;
    try {
      if (previousClient) {
        previousClient.onEvent = () => {};
        previousClient.onFailure = () => {};
        previousClient.stop();
      }
      this.connecting = undefined;
      this.client = attempt;
      this.progress("Loading Kohaku…", false, true);
      previousDesktop?.saveState();
      // Create the next window hidden at the exact same bounds so the handoff has no blank flash.
      this.createChat(profile, { show: false, bounds: previousBounds });
      await this.showChat(profile, { keepPicker: true });
      if (wasMaximized && this.chat && !this.chat.isDestroyed()) {
        this.chat.maximize();
      }
      this.reveal();
      this.closePicker();
      if (previousDesktop && !previousDesktop.window.isDestroyed()) {
        previousDesktop.window.destroy();
      }
    } finally {
      this.swapping = false;
    }
  }

  private switchTo(id: string) {
    writeChoiceFile(roots, selectionFile, id);
    if (readChoiceFile(roots, selectionFile, 128) !== id) throw Error("Could not save gateway selection.");
    this.switching = true;
    this.progress("Reopening Kohaku…", false, true);
    app.relaunch({ args: process.argv.slice(1).filter(arg => arg !== "--choose-gateway") });
    this.quit();
  }

  private createChat(profile: Profile, options?: { show?: boolean; bounds?: Electron.Rectangle }) {
    this.chatProfile = profile;
    const partition = session.fromPartition("remote-" + profile.id);
    const root = app.isPackaged ? join(this.base, "web") : resolve(this.base, "../../kohaku/web/dist");
    const host = new URL(profile.origin).host;
    const csp = buildRemoteCsp(join(root, "index.html"));
    partition.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
    partition.setPermissionCheckHandler(() => false);
    if (partition.protocol.isProtocolHandled(scheme)) {
      partition.protocol.unhandle(scheme);
    }
    partition.protocol.handle(scheme, request => {
      if (new URL(request.url).pathname.startsWith("/api/media/")) {
        return serveRemoteMedia(request, host, this.client);
      }
      return serveSchemeFile({
        scheme, host, root, requestUrl: request.url, method: request.method, csp,
      });
    });
    const desktop = createDesktopWindow({
      session: partition,
      preload: "remote",
      title: "Kohaku · " + gatewayName(profile),
      show: options?.show,
      bounds: options?.bounds,
      gateway: this.gateway,
      backgrounds: this.backgrounds,
      quit: this.quit,
      isQuitting: () => this.quitting,
    });
    this.desktop = desktop;
    const chat = desktop.window;
    chat.webContents.on("did-navigate", () => {
      if (this.desktop === desktop) void this.client?.retireSocket();
    });
    chat.webContents.on("render-process-gone", () => {
      if (this.desktop === desktop) void this.client?.retireSocket();
    });
    chat.on("page-title-updated", event => event.preventDefault());
    chat.webContents.on("did-finish-load", () => {
      if (this.desktop === desktop && this.chatProfile) {
        chat.webContents.send("gateway-name", gatewayName(this.chatProfile));
      }
    });
    chat.on("closed", () => {
      partition.protocol.unhandle(scheme);
      if (this.desktop === desktop) {
        this.gateway.clear();
        this.desktop = undefined;
        this.client?.stop();
        this.client = undefined;
      }
    });
    chat.on("show", () => {
      if (this.desktop === desktop) chat.webContents.send("gateway-resume");
    });
  }

  private async showChat(profile: Profile, options?: { keepPicker?: boolean }) {
    if (!this.chat) throw Error("Gateway window closed");
    const chat = this.chat;
    const host = new URL(profile.origin).host;
    const client = this.client!;
    client.onEvent = event => {
      if (this.client === client && !chat.isDestroyed()) chat.webContents.send("gateway-event", event);
    };
    client.onFailure = () => {
      if (this.client === client && !this.switching && !this.quitting && !chat.isDestroyed()) {
        this.client = undefined;
        this.choose();
        this.picker?.webContents.send("gateway-disconnected");
      }
    };
    this.progress("Loading Kohaku…", false, true);
    this.gateway.allow(new URL(`${scheme}://${host}/`));
    await chat.loadURL(`${scheme}://${host}/index.html`);
    if (this.client === client && !options?.keepPicker) this.closePicker();
  }
}
