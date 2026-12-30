// The agent's browser views and their lifetime.
//
// One view per root Kohaku session, keyed by the session key. A view that is not in the panel
// lives in a hidden "park" window, so it keeps running and the agent can use it while the user is
// elsewhere. The host never trusts the page: policy.ts limits what it loads, cdp-filter.ts what
// the agent may do, and this file decides when views exist at all.
//
// Electron objects arrive through the narrow interfaces below, so the bookkeeping is tested
// without Electron. `electron.ts` builds the real ones.

import { newToken } from "./bridge";
import type { BrowserUrlPolicy } from "./policy";
import {
  type BridgeBackend,
  BrowserHostError,
  type DebuggerLike,
  type FrameOptions,
  type PageTarget,
  validSessionKey,
  type ViewEvent,
  type ViewState,
} from "./types";

export const MAX_LIVE_VIEWS = 6;
export const IDLE_CLOSE_MS = 15 * 60 * 1000;
export const CRASHED_CLOSE_MS = 2 * 60 * 1000;
export const SWEEP_INTERVAL_MS = 60 * 1000;
export const DEFAULT_VIEW_SIZE = { width: 1280, height: 800 } as const;

export type Rect = { x: number; y: number; width: number; height: number };

type Listener = (...args: unknown[]) => void;

export interface DebuggerObject {
  attach(protocolVersion?: string): void;
  detach(): void;
  isAttached(): boolean;
  sendCommand(method: string, params?: Record<string, unknown>, sessionId?: string): Promise<unknown>;
  on(event: "message", listener: Listener): unknown;
  removeListener(event: "message", listener: Listener): unknown;
}

/** The part of Electron's `NativeImage` the host uses. */
export interface CapturedImage {
  isEmpty(): boolean;
  getSize(): { width: number; height: number };
  resize(options: { width: number; height: number }): CapturedImage;
  toJPEG(quality: number): Uint8Array;
}

export interface ContentsLike {
  readonly debugger: DebuggerObject;
  readonly navigationHistory: {
    canGoBack(): boolean;
    canGoForward(): boolean;
    goBack(): void;
    goForward(): void;
  };
  loadURL(url: string): Promise<void>;
  reload(): void;
  stop(): void;
  /** The painted page. Rejects or is empty while nothing has been painted. */
  capturePage(): Promise<CapturedImage>;
  getURL(): string;
  getTitle(): string;
  isLoading(): boolean;
  isDestroyed(): boolean;
  close(): void;
  on(event: string, listener: Listener): unknown;
  removeListener(event: string, listener: Listener): unknown;
}

export interface ViewLike {
  readonly webContents: ContentsLike;
  setBounds(bounds: Rect): void;
}

export interface WindowLike {
  readonly contentView: { addChildView(view: ViewLike): void; removeChildView(view: ViewLike): void };
  getContentBounds(): Rect;
  isDestroyed(): boolean;
  destroy(): void;
}

export type HostDeps = {
  policy: BrowserUrlPolicy;
  createView: () => ViewLike;
  createParkWindow: () => WindowLike;
  /** Linux hosts parked pages in a clipped child of the chat window. */
  parkInChat?: boolean;
  /** The chat window, or null while there is none. */
  mainWindow: () => WindowLike | null;
  now?: () => number;
};

type Entry = {
  viewId: string;
  sessionKey: string;
  view: ViewLike;
  pageToken: string;
  ownTargetId: string;
  target: PageTarget;
  userControl: boolean;
  crashed: boolean;
  lastUsed: number;
  inflight: number;
  location: "park" | "main";
  viewport: { width: number; height: number };
  cleanup: () => void;
};

const FRAME_QUALITY = 60;

/** `image` scaled down so its longest edge is at most `maxEdge`. */
function tile(image: CapturedImage, maxEdge: number): CapturedImage {
  const { width, height } = image.getSize();
  const longest = Math.max(width, height);
  if (longest <= maxEdge) return image;
  const scale = maxEdge / longest;
  return image.resize({
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  });
}

/** A finite rectangle inside the window's content area, in whole pixels. Null if unusable. */
export function clampRect(rect: Rect, bounds: { width: number; height: number }): Rect | null {
  const values = [rect.x, rect.y, rect.width, rect.height];
  if (!values.every((value) => Number.isFinite(value))) return null;
  const x = Math.min(Math.max(Math.round(rect.x), 0), bounds.width);
  const y = Math.min(Math.max(Math.round(rect.y), 0), bounds.height);
  const width = Math.min(Math.max(Math.round(rect.width), 0), bounds.width - x);
  const height = Math.min(Math.max(Math.round(rect.height), 0), bounds.height - y);
  return width > 0 && height > 0 ? { x, y, width, height } : null;
}

export class BrowserHost implements BridgeBackend {
  readonly #deps: HostDeps;
  readonly #entries = new Map<string, Entry>();
  readonly #bySession = new Map<string, string>();
  readonly #opening = new Map<string, Promise<{ viewId: string; pageToken: string }>>();
  readonly #listeners = new Set<(event: ViewEvent) => void>();
  #park: WindowLike | null = null;
  #counter = 0;
  /** Views being created: they count toward the limit before they are in `#entries`. */
  #creating = 0;
  /** Raised by `closeAll`, so a view still being created then is not kept. */
  #generation = 0;
  #takeOver: (viewId: string) => Promise<void> = () => Promise.resolve();

  constructor(deps: HostDeps) {
    this.#deps = deps;
  }

  #now(): number {
    return (this.#deps.now ?? Date.now)();
  }

  /** The bridge ends the agent's connection when the user takes over. */
  onTakeOver(handler: (viewId: string) => Promise<void>): void {
    this.#takeOver = handler;
  }

  // ---- BridgeBackend

  openView(sessionKey: string): Promise<{ viewId: string; pageToken: string }> {
    if (!validSessionKey(sessionKey)) return Promise.reject(new BrowserHostError("invalid_session_key"));
    const pending = this.#opening.get(sessionKey);
    if (pending) return pending;
    const task = this.#open(sessionKey).finally(() => this.#opening.delete(sessionKey));
    this.#opening.set(sessionKey, task);
    return task;
  }

  /** Reserve the session before the first await. Never redirect an existing or pending agent page. */
  async openUserPage(sessionKey: string, url: string): Promise<string | null> {
    if (!validSessionKey(sessionKey) || !this.#deps.policy.navigationAllowed(url)
      || this.#bySession.has(sessionKey) || this.#opening.has(sessionKey)) return null;
    const task = this.#open(sessionKey, true).finally(() => this.#opening.delete(sessionKey));
    this.#opening.set(sessionKey, task);
    const { viewId } = await task;
    if (this.navigate(viewId, "go", url)) return viewId;
    this.closeView(viewId);
    return null;
  }

  async #open(sessionKey: string, userControl = false): Promise<{ viewId: string; pageToken: string }> {
    const existingId = this.#bySession.get(sessionKey);
    const existing = existingId === undefined ? undefined : this.#entries.get(existingId);
    if (existing && !existing.crashed && !existing.view.webContents.isDestroyed()) {
      existing.lastUsed = this.#now();
      return { viewId: existing.viewId, pageToken: existing.pageToken };
    }
    // A crashed view is replaced; the profile (cookies, storage) is shared, so little is lost.
    if (existing) this.#destroy(existing);

    if (this.#entries.size + this.#creating >= MAX_LIVE_VIEWS) {
      const victim = this.#leastRecentlyUsed();
      if (victim === undefined) throw new BrowserHostError("view_limit");
      this.#destroy(victim);
    }
    this.#creating++;
    try {
      const entry = await this.#create(sessionKey, userControl);
      return { viewId: entry.viewId, pageToken: entry.pageToken };
    } finally {
      this.#creating--;
    }
  }

  /** Not on screen, not mid-command: crashed first, then normal parked, then user-controlled. */
  #leastRecentlyUsed(): Entry | undefined {
    const rank = (entry: Entry): number => (entry.crashed ? 0 : entry.userControl ? 2 : 1);
    let oldest: Entry | undefined;
    for (const entry of this.#entries.values()) {
      if (entry.location === "main" || entry.inflight > 0) continue;
      if (
        oldest === undefined
        || rank(entry) < rank(oldest)
        || (rank(entry) === rank(oldest) && entry.lastUsed < oldest.lastUsed)
      ) {
        oldest = entry;
      }
    }
    return oldest;
  }

  async #create(sessionKey: string, userControl: boolean): Promise<Entry> {
    const generation = this.#generation;
    const view = this.#deps.createView();
    const contents = view.webContents;
    const park = this.#parkWindow();
    park.contentView.addChildView(view);
    this.#sizeParked(view, DEFAULT_VIEW_SIZE);

    let ownTargetId: string;
    try {
      contents.debugger.attach("1.3");
      const info = (await contents.debugger.sendCommand("Target.getTargetInfo")) as {
        targetInfo?: { targetId?: unknown };
      };
      if (typeof info.targetInfo?.targetId !== "string") throw new Error("no target id");
      ownTargetId = info.targetInfo.targetId;
      await contents.loadURL("about:blank");
    } catch {
      this.#dispose(view, park);
      throw new BrowserHostError("attach_failed");
    }
    if (generation !== this.#generation) {
      this.#dispose(view, park);
      throw new BrowserHostError("host_closed");
    }

    const viewId = `v${++this.#counter}`;
    const entry: Entry = {
      viewId,
      sessionKey,
      view,
      pageToken: newToken(24),
      ownTargetId,
      target: undefined as unknown as PageTarget,
      userControl,
      crashed: false,
      lastUsed: this.#now(),
      inflight: 0,
      location: "park",
      viewport: DEFAULT_VIEW_SIZE,
      cleanup: () => {},
    };
    entry.target = {
      ownTargetId,
      debugger: this.#debuggerFor(entry),
      urlAllowed: (url) => this.#deps.policy.navigationAllowed(url),
      isUserControlled: () => entry.userControl,
    };
    entry.cleanup = this.#watch(entry);
    this.#entries.set(viewId, entry);
    this.#bySession.set(sessionKey, viewId);
    this.#emit({ type: "view_opened", view: this.#state(entry) });
    return entry;
  }

  /** The debugger as the bridge sees it: every command counts as use. */
  #debuggerFor(entry: Entry): DebuggerLike {
    const contents = entry.view.webContents;
    return {
      send: async (method, params, sessionId) => {
        entry.lastUsed = this.#now();
        entry.inflight++;
        try {
          return await contents.debugger.sendCommand(method, params, sessionId);
        } finally {
          entry.inflight--;
          entry.lastUsed = this.#now();
        }
      },
      subscribe: (listener) => {
        const handler: Listener = (_event, method, params, sessionId) =>
          listener(method as string, params, sessionId as string | undefined);
        contents.debugger.on("message", handler);
        return () => void contents.debugger.removeListener("message", handler);
      },
    };
  }

  #watch(entry: Entry): () => void {
    const contents = entry.view.webContents;
    const changed: Listener = () => this.#emit({ type: "view_state", view: this.#state(entry) });
    const gone: Listener = () => {
      entry.crashed = true;
      entry.lastUsed = this.#now();
      this.#emit({ type: "crashed", view: this.#state(entry) });
    };
    const events = [
      "did-start-loading",
      "did-stop-loading",
      "did-navigate",
      "did-navigate-in-page",
      "page-title-updated",
    ];
    for (const event of events) contents.on(event, changed);
    contents.on("render-process-gone", gone);
    return () => {
      for (const event of events) contents.removeListener(event, changed);
      contents.removeListener("render-process-gone", gone);
    };
  }

  closeView(viewId: string): boolean {
    const entry = this.#entries.get(viewId);
    if (entry === undefined) return false;
    this.#destroy(entry);
    return true;
  }

  /** The view that belongs to a session, if it is live. */
  viewIdFor(sessionKey: string): string | undefined {
    const viewId = this.#bySession.get(sessionKey);
    const entry = viewId === undefined ? undefined : this.#entries.get(viewId);
    return entry !== undefined && !entry.view.webContents.isDestroyed() ? viewId : undefined;
  }

  /**
   * The user's own navigation from the panel. Allowed at any time, also while the agent works:
   * the agent sees the page change on its next snapshot. `go` passes the same policy as every
   * other navigation; a refused URL is dropped.
   */
  navigate(viewId: string, action: "back" | "forward" | "reload" | "stop" | "go", url?: string): boolean {
    const entry = this.#entries.get(viewId);
    if (entry === undefined || entry.crashed) return false;
    const contents = entry.view.webContents;
    if (contents.isDestroyed()) return false;
    entry.lastUsed = this.#now();
    switch (action) {
      case "back":
        if (contents.navigationHistory.canGoBack()) contents.navigationHistory.goBack();
        return true;
      case "forward":
        if (contents.navigationHistory.canGoForward()) contents.navigationHistory.goForward();
        return true;
      case "reload":
        contents.reload();
        return true;
      case "stop":
        contents.stop();
        return true;
      case "go":
        if (url === undefined || !this.#deps.policy.navigationAllowed(url)) return false;
        void contents.loadURL(url).catch(() => {});
        return true;
    }
  }

  /** The last painted page as a JPEG data URL, or null. Only meaningful while on screen. */
  async capture(viewId: string): Promise<string | null> {
    const entry = this.#entries.get(viewId);
    if (entry === undefined || entry.crashed || entry.location !== "main") return null;
    const contents = entry.view.webContents;
    if (contents.isDestroyed()) return null;
    try {
      const image = await contents.capturePage();
      if (image.isEmpty()) return null;
      return `data:image/jpeg;base64,${Buffer.from(image.toJPEG(60)).toString("base64")}`;
    } catch {
      return null;
    }
  }

  /**
   * Pictures of the page for the floating preview, at most `options.fps` a second and only when
   * the page changed. Taken in main, independently of the agent's CDP connection, and wherever the
   * view is: on screen or parked. A capture that comes back empty or fails is skipped, so the
   * consumer keeps showing the last picture. Watching is not use: it does not keep a view alive.
   */
  startFrames(
    viewId: string,
    options: FrameOptions,
    onFrame: (jpeg: Uint8Array) => boolean,
  ): (() => void) | undefined {
    const entry = this.#entries.get(viewId);
    if (entry === undefined || entry.crashed || entry.view.webContents.isDestroyed()) return undefined;
    const interval = Math.max(50, Math.round(1000 / options.fps));
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let last: Buffer | null = null;
    const stop = (): void => {
      stopped = true;
      if (timer !== undefined) clearTimeout(timer);
      timer = undefined;
    };
    const tick = async (): Promise<void> => {
      timer = undefined;
      if (stopped) return;
      const contents = entry.view.webContents;
      if (this.#entries.get(viewId) !== entry || entry.crashed || contents.isDestroyed()) return stop();
      try {
        const image = await contents.capturePage();
        if (!stopped && !image.isEmpty()) {
          const jpeg = Buffer.from(tile(image, options.maxEdge).toJPEG(FRAME_QUALITY));
          if ((last === null || !last.equals(jpeg)) && onFrame(jpeg)) last = jpeg;
        }
      } catch {
        // No picture this time.
      }
      if (!stopped) timer = setTimeout(() => void tick(), interval);
    };
    timer = setTimeout(() => void tick(), 0);
    return stop;
  }

  getView(viewId: string): ViewState | undefined {
    const entry = this.#entries.get(viewId);
    return entry && this.#state(entry);
  }

  listViews(): ViewState[] {
    return [...this.#entries.values()].map((entry) => this.#state(entry));
  }

  pageTokens(): { viewId: string; token: string }[] {
    return [...this.#entries.values()].map((entry) => ({ viewId: entry.viewId, token: entry.pageToken }));
  }

  pageTarget(viewId: string): PageTarget | undefined {
    const entry = this.#entries.get(viewId);
    return entry && !entry.crashed ? entry.target : undefined;
  }

  subscribe(listener: (event: ViewEvent) => void): () => void {
    this.#listeners.add(listener);
    return () => void this.#listeners.delete(listener);
  }

  // ---- user control

  /**
   * While the user holds control the agent can neither act nor read. The flag is set first, so
   * nothing new starts; then the agent's connection ends and its debugger state is reset; only
   * then is the take-over announced.
   */
  async setUserControl(viewId: string, held: boolean): Promise<boolean> {
    const entry = this.#entries.get(viewId);
    if (entry === undefined) return false;
    if (entry.userControl === held) return true;
    entry.userControl = held;
    if (held) await this.#takeOver(viewId);
    if (this.#entries.get(viewId) !== entry) return false;
    this.#emit({ type: "user_control", view: this.#state(entry) });
    return true;
  }

  // ---- placement

  #sizeParked(view: ViewLike, size: { width: number; height: number }): void {
    // Chromium stops rendering a fully clipped page. Leave one pixel under the cover.
    const { width, height } = size;
    const origin = this.#deps.parkInChat ? { x: 1 - width, y: 1 - height } : { x: 0, y: 0 };
    view.setBounds({ ...origin, width, height });
  }

  setViewport(viewId: string, width: number, height: number): boolean {
    const entry = this.#entries.get(viewId);
    if (!entry || entry.crashed || entry.userControl || entry.location !== "park") return false;
    entry.viewport = { width, height };
    this.#sizeParked(entry.view, entry.viewport);
    entry.lastUsed = this.#now();
    return true;
  }

  /** Moves a session's view into the chat window at `rect` (chat page coordinates). */
  showInMain(viewId: string, rect: Rect): boolean {
    const entry = this.#entries.get(viewId);
    const main = this.#deps.mainWindow();
    if (entry === undefined || main === null || main.isDestroyed()) return false;
    const { width, height } = main.getContentBounds();
    const bounds = clampRect(rect, { width, height });
    if (bounds === null) return false;
    for (const other of this.#entries.values()) {
      if (other !== entry && other.location === "main") this.#moveToPark(other);
    }
    if (entry.location === "park") {
      this.#park?.contentView.removeChildView(entry.view);
      main.contentView.addChildView(entry.view);
      entry.location = "main";
    }
    entry.view.setBounds(bounds);
    entry.lastUsed = this.#now();
    return true;
  }

  parkView(viewId: string): boolean {
    const entry = this.#entries.get(viewId);
    if (entry === undefined) return false;
    this.#moveToPark(entry);
    return true;
  }

  /** Every view off screen at once. Main calls this on its own when the chat page goes away. */
  parkAll(): void {
    for (const entry of this.#entries.values()) this.#moveToPark(entry);
  }

  #moveToPark(entry: Entry): void {
    if (entry.location === "park") return;
    const main = this.#deps.mainWindow();
    if (main !== null && !main.isDestroyed()) main.contentView.removeChildView(entry.view);
    this.#parkWindow().contentView.addChildView(entry.view);
    this.#sizeParked(entry.view, entry.viewport);
    entry.location = "park";
  }

  onScreen(viewId: string): boolean {
    return this.#entries.get(viewId)?.location === "main";
  }

  /**
   * Parks every view when the chat page leaves the gateway (including for the setup page),
   * crashes or reloads, or when the window hides, without waiting for the page to say so.
   */
  watchChatWindow(window: ChatWindowLike): void {
    const park: Listener = () => this.parkAll();
    window.webContents.on("did-start-navigation", (details) => {
      const { isMainFrame, isSameDocument } = details as { isMainFrame?: boolean; isSameDocument?: boolean };
      if (isMainFrame && !isSameDocument) this.parkAll();
    });
    window.webContents.on("render-process-gone", park);
    window.on("hide", park);
    window.on("minimize", park);
    window.on("closed", park);
  }

  // ---- lifetime

  /** Closes off-screen, idle views (sooner for crashed views) that are not mid-command. */
  sweep(): void {
    const now = this.#now();
    for (const entry of [...this.#entries.values()]) {
      if (entry.location === "main" || entry.inflight > 0) continue;
      if (
        (entry.crashed && now - entry.lastUsed >= CRASHED_CLOSE_MS)
        || now - entry.lastUsed >= IDLE_CLOSE_MS
      ) {
        this.#destroy(entry);
      }
    }
  }

  closeAll(): void {
    this.#generation++;
    for (const entry of [...this.#entries.values()]) this.#destroy(entry);
  }

  /** App quit: every view, then the park window. */
  dispose(): void {
    this.closeAll();
    if (this.#park !== null && !this.#park.isDestroyed()) this.#park.destroy();
    this.#park = null;
  }

  // ---- internals

  #parkWindow(): WindowLike {
    if (this.#park === null || this.#park.isDestroyed()) this.#park = this.#deps.createParkWindow();
    return this.#park;
  }

  #destroy(entry: Entry): void {
    if (this.#entries.get(entry.viewId) !== entry) return;
    this.#entries.delete(entry.viewId);
    if (this.#bySession.get(entry.sessionKey) === entry.viewId) this.#bySession.delete(entry.sessionKey);
    entry.cleanup();
    const main = this.#deps.mainWindow();
    if (entry.location === "main" && main !== null && !main.isDestroyed()) {
      try {
        main.contentView.removeChildView(entry.view);
      } catch {
        // Already gone with its window.
      }
      entry.location = "park";
    }
    this.#dispose(entry.view, this.#park);
    this.#emit({ type: "view_closed", view_id: entry.viewId, session_key: entry.sessionKey });
  }

  #dispose(view: ViewLike, park: WindowLike | null): void {
    const contents = view.webContents;
    try {
      if (park !== null && !park.isDestroyed()) park.contentView.removeChildView(view);
    } catch {
      // Not a child of the park window.
    }
    try {
      if (!contents.isDestroyed()) {
        if (contents.debugger.isAttached()) contents.debugger.detach();
        contents.close();
      }
    } catch {
      // A view that cannot be closed is already unusable.
    }
  }

  #state(entry: Entry): ViewState {
    const contents = entry.view.webContents;
    const live = !contents.isDestroyed();
    return {
      view_id: entry.viewId,
      session_key: entry.sessionKey,
      url: live ? contents.getURL() : "",
      title: live ? contents.getTitle() : "",
      loading: live && contents.isLoading(),
      can_go_back: live && contents.navigationHistory.canGoBack(),
      can_go_forward: live && contents.navigationHistory.canGoForward(),
      user_control: entry.userControl,
      crashed: entry.crashed,
      last_used_at: entry.lastUsed,
    };
  }

  #emit(event: ViewEvent): void {
    for (const listener of this.#listeners) listener(event);
  }

  /** A download was blocked in `contents`. Ignored when no view owns it. */
  downloadBlocked(contents: unknown, url: string): void {
    for (const entry of this.#entries.values()) {
      if (entry.view.webContents === contents) {
        this.#emit({ type: "download_blocked", view_id: entry.viewId, url });
        return;
      }
    }
  }
}

export type ChatWindowLike = {
  webContents: { on(event: string, listener: Listener): unknown };
  on(event: "hide" | "minimize" | "closed", listener: Listener): unknown;
};
