import { app, BrowserWindow, dialog, ipcMain, Menu, net, powerMonitor, safeStorage, session, shell } from "electron";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, rmSync } from "node:fs";
import { join, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";
import { deleteChoiceFile, readChoiceFile, writeChoiceFile } from "./choice-file";
import { installEditContextMenu } from "./context-menu";
import { applicationMenuTemplate, installQuitShortcut, installZoomShortcuts } from "./lifecycle";
import { type GatewayOrigin, REMOTE_SCHEME } from "./navigation";
import { defaultRoots, preferencePath } from "./preferences";
import { createProfile, parseTarget, RemoteClient, type Profile } from "./remote-client";

const roots = defaultRoots();
const scheme = REMOTE_SCHEME;
const profileFile = "remote-gateways";
const selectionFile = "selected-gateway";
const maxProfilesSize = 128 * 1024;

function inlineScriptHashes(htmlPath: string): string[] {
  try {
    const html = readFileSync(htmlPath, "utf8");
    const hashes: string[] = [];
    const regex = /<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi;
    let match: RegExpExecArray | null;
    while ((match = regex.exec(html)) !== null) {
      const body = match[1] ?? "";
      if (body.length > 0) {
        const hash = createHash("sha256").update(body, "utf8").digest("base64");
        hashes.push(`'sha256-${hash}'`);
      }
    }
    return hashes;
  } catch {
    return [];
  }
}

function profiles(): Profile[] {
  const data = readChoiceFile(roots, profileFile, maxProfilesSize);
  if (!data) return [];
  return JSON.parse(safeStorage.decryptString(Buffer.from(data, "base64")));
}

function checkStorage() {
  if (!safeStorage.isEncryptionAvailable() ||
      (process.platform === "linux" && safeStorage.getSelectedStorageBackend() === "basic_text"))
    throw Error("Unlock the system keychain to save a gateway.");
}

function saveProfiles(items: Profile[]) {
  checkStorage();
  const data = safeStorage.encryptString(JSON.stringify(items)).toString("base64");
  if (data.length > maxProfilesSize) throw Error("Remove a saved gateway first.");
  writeChoiceFile(roots, profileFile, data);
  if (readChoiceFile(roots, profileFile, maxProfilesSize) !== data)
    throw Error("Could not save gateway credentials.");
}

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
  private picker?: BrowserWindow;
  private chat?: BrowserWindow;
  private connecting?: RemoteClient;
  private client?: RemoteClient;
  private opening = false;
  private switching = false;
  private readonly base = app.getAppPath();
  private readonly page = join(this.base, "gateway", "index.html");
  private readonly directory = join(app.getPath("userData"), "tailnet");
  private readonly helper = join(app.isPackaged ? process.resourcesPath : join(this.base, "dist"), "kohaku-tsnet");

  constructor(
    private readonly quit: () => void,
    private readonly local: () => BrowserWindow | null,
    private readonly gateway: GatewayOrigin,
  ) {
    ipcMain.on("choose-gateway", event => {
      if (event.senderFrame === event.sender.mainFrame &&
          (event.sender === this.local()?.webContents || event.sender === this.chat?.webContents))
        this.choose();
    });
    ipcMain.handle("gateway-picker", async (event, action, value, code) => {
      if (event.sender !== this.picker?.webContents || event.senderFrame !== event.sender.mainFrame ||
          event.senderFrame.url !== pathToFileURL(this.page).href) throw Error("Invalid window");
      if (this.switching) return;
      if (action === "list") {
        const items = [{ id: "", name: "This computer · Local" }];
        try {
          for (const item of profiles()) items.push({ id: item.id, name: new URL(item.origin).host });
        } catch { this.progress("Unlock your keychain to access saved gateways.", false, false); }
        return {
          active: this.activeId,
          connected: Boolean(this.activeId ? this.chat : this.local()),
          items,
        };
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
        if (value === this.activeId && (value ? this.chat : this.local())) {
          this.picker.close();
          this.reveal();
        } else if (!value) this.switchTo("");
        else return this.connect(value);
      }
      if (action === "pair") return this.connect("", parseTarget(value, code));
      if (action === "forget" && value && (value !== this.activeId || !this.chat)) {
        const items = profiles();
        const item = items.find(entry => entry.id === value);
        if (!item || !this.picker) return;
        const answer = await dialog.showMessageBox(this.picker, {
          message: "Forget " + item.origin + " on this computer?",
          detail: "You’ll need to pair again. Revoke this device on the host to remove its access.",
          buttons: ["Cancel", "Forget"], cancelId: 0,
        });
        if (answer.response === 1 && !this.switching) {
          this.cancel();
          saveProfiles(profiles().filter(entry => entry.id !== value));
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
    this.opening = !!this.active && !process.argv.includes("--choose-gateway");
    app.on("before-quit", () => { this.quitting = true; });
    gatewayMenu(() => app.quit(), () => this.choose());
    app.on("activate", () => this.reveal());
    app.on("window-all-closed", () => app.quit());
    this.choose();
  }

  reveal() {
    const window = this.picker ?? this.chat ?? this.local();
    window?.show();
    window?.focus();
  }

  choose() {
    if (this.picker) return this.reveal();
    const picker = this.picker = new BrowserWindow({
      width: 460, height: 560, minWidth: 360, minHeight: 420, autoHideMenuBar: true,
      webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false,
        preload: join(this.base, "dist/preload/gateways.js") },
    });
    picker.on("closed", () => { this.picker = undefined;
      this.cancel();
      this.discardDraft(); });
    installEditContextMenu(picker.webContents, template =>
      Menu.buildFromTemplate(template).popup({ window: picker }));
    void picker.loadFile(this.page);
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
    const items = profiles();

    if (target && items.some(item => item.origin === target.origin))
      throw Error("Already saved. Select this gateway or forget it before pairing again.");
    if (target) {
      checkStorage();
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
        saveProfiles([...items, profile]);
        this.draft = undefined;
      }
      if (this.active !== profile.id) {
        attempt.stop();
        this.switchTo(profile.id);
      } else {
        this.connecting = undefined;
        this.client = attempt;
        await this.showChat(profile);
      }
    } catch (error) {
      if (this.connecting !== attempt && this.client !== attempt) return;
      this.cancel();
      attempt.stop();
      throw error;
    }
  }

  private switchTo(id: string) {
    writeChoiceFile(roots, selectionFile, id);
    if (readChoiceFile(roots, selectionFile, 128) !== id) throw Error("Could not save gateway selection.");
    this.switching = true;
    this.progress("Reopening Kohaku…", false, false);
    app.relaunch({ args: process.argv.slice(1).filter(arg => arg !== "--choose-gateway") });
    this.quit();
  }

  private async showChat(profile: Profile) {
    const partition = session.fromPartition("remote-" + profile.id);
    const root = app.isPackaged ? join(this.base, "web") : resolve(this.base, "../../kohaku/web/dist");
    const host = new URL(profile.origin).host;
    const scriptHashes = inlineScriptHashes(join(root, "index.html"));
    const scriptSrc = ["'self'", ...scriptHashes].join(" ");
    const csp = `default-src 'self'; script-src ${scriptSrc}; connect-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; object-src 'none'; frame-src 'none'; base-uri 'none'; form-action 'none'`;
    partition.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
    partition.setPermissionCheckHandler(() => false);
    partition.protocol.handle(scheme, async request => {
      const url = new URL(request.url);
      let pathname: string;
      try {
        pathname = decodeURIComponent(url.pathname);
      } catch {
        return new Response(null, { status: 400 });
      }
      if (pathname === "/") pathname = "/index.html";
      if (pathname.includes("\0") || pathname.includes("\\"))
        return new Response(null, { status: 403 });
      const path = resolve(root, "." + pathname);
      if (url.host !== host || !path.startsWith(root + sep) || request.method !== "GET")
        return new Response(null, { status: 403 });
      if (!existsSync(path))
        return new Response(null, { status: 404, headers: { "Content-Security-Policy": csp } });
      try {
        const response = await net.fetch(pathToFileURL(path).href);
        const headers = new Headers(response.headers);
        headers.set("Content-Security-Policy", csp);
        return new Response(response.body, { status: response.status, headers });
      } catch {
        return new Response(null, { status: 404, headers: { "Content-Security-Policy": csp } });
      }
    });
    const chat = this.chat = new BrowserWindow({
      width: 1120, height: 780, minWidth: 480, minHeight: 380,
      title: "Kohaku · " + host, webPreferences: { session: partition, sandbox: true,
        contextIsolation: true, nodeIntegration: false, preload: join(this.base, "dist/preload/remote.js") },
    });
    installZoomShortcuts(chat.webContents, process.platform);
    installQuitShortcut(chat.webContents, process.platform, () => app.quit());
    installEditContextMenu(chat.webContents, template => {
      if (!chat.isDestroyed()) Menu.buildFromTemplate(template).popup({ window: chat });
    });
    const client = this.client!;
    client.onEvent = event => {
      if (!chat.isDestroyed()) chat.webContents.send("gateway-event", event);
    };
    client.onFailure = () => {
      if (!this.switching && !this.quitting && !chat.isDestroyed()) {
        this.choose();
        chat.destroy();
      }
    };
    chat.on("close", event => {
      if (!this.quitting && process.platform === "darwin") {
        event.preventDefault();
        chat.hide();
      }
    });
    chat.on("closed", () => {
      this.gateway.clear();
      partition.protocol.unhandle(scheme);
      this.chat = undefined;
      this.client = undefined;
      client.stop();
    });
    chat.on("show", () => chat.webContents.send("gateway-resume"));
    this.gateway.allow(new URL(`${scheme}://${host}/`));
    await chat.loadURL(`${scheme}://${host}/index.html`);
    this.picker?.close();
  }
}
