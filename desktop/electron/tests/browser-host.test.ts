import { afterEach, describe, expect, it, vi } from "vitest";
import {
  BrowserHost,
  clampRect,
  CRASHED_CLOSE_MS,
  IDLE_CLOSE_MS,
  MAX_LIVE_VIEWS,
  type CapturedImage,
  type ContentsLike,
  type Rect,
  type ViewLike,
  type WindowLike,
} from "../src/main/browser/host";
import { BrowserUrlPolicy } from "../src/main/browser/policy";
import { BrowserHostError, type ViewEvent } from "../src/main/browser/types";

type Listener = (...args: unknown[]) => void;

class FakeContents implements ContentsLike {
  destroyed = false;
  attached = false;
  url = "about:blank";
  loads: string[] = [];
  commands: { method: string; sessionId?: string }[] = [];
  listeners = new Map<string, Set<Listener>>();
  failAttach = false;
  holdCommand: Promise<unknown> | null = null;
  history: string[] = [];
  readonly navigationHistory = {
    canGoBack: () => false,
    canGoForward: () => true,
    goBack: () => void this.history.push("back"),
    goForward: () => void this.history.push("forward"),
  };
  reload() {
    this.history.push("reload");
  }
  stop() {
    this.history.push("stop");
  }
  captured: "empty" | "fail" | "ok" = "ok";
  /** What the next picture looks like: its size and the bytes `toJPEG` returns. */
  picture = { width: 1280, height: 800, jpeg: [1, 2, 3] };
  resized: { width: number; height: number }[] = [];
  async capturePage() {
    if (this.captured === "fail") throw new Error("no frame");
    const picture = { ...this.picture };
    const image = (width: number, height: number): CapturedImage => ({
      isEmpty: () => this.captured === "empty",
      getSize: () => ({ width, height }),
      resize: (size) => {
        this.resized.push(size);
        return image(size.width, size.height);
      },
      toJPEG: () => new Uint8Array(picture.jpeg),
    });
    return image(picture.width, picture.height);
  }
  readonly debugger = {
    attach: () => {
      if (this.failAttach) throw new Error("attach failed");
      this.attached = true;
    },
    detach: () => {
      this.attached = false;
    },
    isAttached: () => this.attached,
    sendCommand: async (method: string, _params?: Record<string, unknown>, sessionId?: string) => {
      this.commands.push({ method, sessionId });
      if (method === "Target.getTargetInfo") return { targetInfo: { targetId: `T${id++}` } };
      if (this.holdCommand) await this.holdCommand;
      return {};
    },
    on: (_event: "message", listener: Listener) => this.on("debugger", listener),
    removeListener: (_event: "message", listener: Listener) => this.removeListener("debugger", listener),
  };
  async loadURL(url: string) {
    this.loads.push(url);
    this.url = url;
  }
  getURL() {
    return this.url;
  }
  getTitle() {
    return "title";
  }
  isLoading() {
    return false;
  }
  isDestroyed() {
    return this.destroyed;
  }
  close() {
    this.destroyed = true;
  }
  on(event: string, listener: Listener) {
    if (!this.listeners.has(event)) this.listeners.set(event, new Set());
    this.listeners.get(event)!.add(listener);
    return this;
  }
  removeListener(event: string, listener: Listener) {
    this.listeners.get(event)?.delete(listener);
    return this;
  }
  emit(event: string, ...args: unknown[]) {
    for (const listener of [...(this.listeners.get(event) ?? [])]) listener(...args);
  }
}
let id = 1;

class FakeView implements ViewLike {
  readonly webContents = new FakeContents();
  bounds: Rect | null = null;
  setBounds(bounds: Rect) {
    this.bounds = bounds;
  }
}

class FakeWindow implements WindowLike {
  children = new Set<ViewLike>();
  destroyed = false;
  bounds = { x: 0, y: 0, width: 1000, height: 700 };
  readonly contentView = {
    addChildView: (view: ViewLike) => void this.children.add(view),
    removeChildView: (view: ViewLike) => void this.children.delete(view),
  };
  getContentBounds() {
    return this.bounds;
  }
  isDestroyed() {
    return this.destroyed;
  }
  destroy() {
    this.destroyed = true;
  }
}

function setup(now: { t: number } = { t: 0 }) {
  const views: FakeView[] = [];
  const parks: FakeWindow[] = [];
  const main = new FakeWindow();
  const host = new BrowserHost({
    policy: new BrowserUrlPolicy({ protectedLoopbackPorts: () => [8765] }),
    createView: () => {
      const view = new FakeView();
      views.push(view);
      return view;
    },
    createParkWindow: () => {
      const park = new FakeWindow();
      parks.push(park);
      return park;
    },
    mainWindow: () => main,
    now: () => now.t,
  });
  const events: ViewEvent[] = [];
  host.subscribe((event) => events.push(event));
  return { host, views, parks, main, events, now };
}

describe("clampRect", () => {
  it("rounds and clamps into the window", () => {
    expect(clampRect({ x: 10.4, y: 5.6, width: 5000, height: 100 }, { width: 800, height: 600 })).toEqual({
      x: 10,
      y: 6,
      width: 790,
      height: 100,
    });
  });

  it("rejects non-finite and empty rectangles", () => {
    const bounds = { width: 800, height: 600 };
    expect(clampRect({ x: Number.NaN, y: 0, width: 10, height: 10 }, bounds)).toBeNull();
    expect(clampRect({ x: 0, y: 0, width: Number.POSITIVE_INFINITY, height: 10 }, bounds)).toBeNull();
    expect(clampRect({ x: 0, y: 0, width: 0, height: 10 }, bounds)).toBeNull();
    expect(clampRect({ x: 900, y: 0, width: 10, height: 10 }, bounds)).toBeNull();
  });
});

describe("BrowserHost.openUserPage", () => {
  it("keeps the user's current page when opening a page in another chat", async () => {
    const { host } = setup();
    const first = await host.openUserPage("s1", "https://example.org");
    expect(first).toBeTruthy();
    expect(host.getView(first!)).toMatchObject({ user_control: true, url: "https://example.org" });
    const destination = "https://example.org/about";
    host.navigate(first!, "go", destination);
    await host.openUserPage("s2", "https://example.com");
    await host.openUserPage("s1", "https://example.net");
    expect(host.viewIdFor("s1")).toBe(first);
    expect(host.getView(first!)?.url).toBe(destination);
    expect(host.getView(host.viewIdFor("s2")!)?.url).toBe("https://example.com");
  });
});

describe("BrowserHost.openView", () => {
  it("creates one parked view per session and reuses it", async () => {
    const { host, views, parks, events } = setup();
    const [a, b] = await Promise.all([host.openView("s1"), host.openView("s1")]);
    expect(a).toEqual(b);
    expect(views).toHaveLength(1);
    expect(parks[0]!.children.has(views[0]!)).toBe(true);
    expect(views[0]!.webContents.attached).toBe(true);
    expect(views[0]!.webContents.loads).toEqual(["about:blank"]);
    expect(events.map((event) => event.type)).toEqual(["view_opened"]);
    expect(await host.openView("s1")).toEqual(a);
    expect(host.pageTokens()).toEqual([{ viewId: a.viewId, token: a.pageToken }]);
  });

  it("rejects invalid session keys", async () => {
    const { host } = setup();
    await expect(host.openView("")).rejects.toMatchObject({ code: "invalid_session_key" });
    await expect(host.openView("a\nb")).rejects.toBeInstanceOf(BrowserHostError);
  });

  it("cleans up when the debugger cannot attach", async () => {
    const { host, views } = setup();
    // The factory builds the view before attach, so make the next one fail.
    const original = views.length;
    const failing = setupFailing();
    await expect(failing.host.openView("s1")).rejects.toMatchObject({ code: "attach_failed" });
    expect(failing.views[0]!.webContents.destroyed).toBe(true);
    expect(failing.host.listViews()).toEqual([]);
    expect(original).toBe(0);
  });

  it("evicts the least recently used idle view at the limit", async () => {
    const { host, now } = setup();
    const first = await host.openView("k0");
    for (let i = 1; i < MAX_LIVE_VIEWS; i++) {
      now.t += 10;
      await host.openView(`k${i}`);
    }
    expect(host.listViews()).toHaveLength(MAX_LIVE_VIEWS);
    now.t += 10;
    await host.openView("extra");
    expect(host.listViews()).toHaveLength(MAX_LIVE_VIEWS);
    expect(host.getView(first.viewId)).toBeUndefined();
  });

  it("counts views still being created toward the limit", async () => {
    const { host, views } = setup();
    const results = await Promise.allSettled(
      Array.from({ length: MAX_LIVE_VIEWS + 2 }, (_, i) => host.openView(`k${i}`)),
    );
    expect(results.filter((result) => result.status === "fulfilled")).toHaveLength(MAX_LIVE_VIEWS);
    expect(results.at(-1)).toMatchObject({ reason: { code: "view_limit" } });
    expect(views).toHaveLength(MAX_LIVE_VIEWS);
    expect(host.listViews()).toHaveLength(MAX_LIVE_VIEWS);
  });

  it("does not keep a view that was being created when all views were closed", async () => {
    const { host, views, events } = setup();
    const opening = host.openView("s1");
    host.closeAll();
    await expect(opening).rejects.toMatchObject({ code: "host_closed" });
    expect(views[0]!.webContents.destroyed).toBe(true);
    expect(host.listViews()).toEqual([]);
    expect(events).toEqual([]);
    // The session can open a view again afterwards.
    await expect(host.openView("s1")).resolves.toMatchObject({ viewId: "v1" });
  });

  it("refuses to evict a view that is on screen or mid-command", async () => {
    const { host, views } = setup();
    const ids: string[] = [];
    for (let i = 0; i < MAX_LIVE_VIEWS; i++) ids.push((await host.openView(`k${i}`)).viewId);
    // Single view in main + remaining views mid-command: none may be evicted.
    host.showInMain(ids[0]!, { x: 0, y: 0, width: 100, height: 100 });
    let release!: () => void;
    const held = new Promise<void>((resolve) => (release = resolve));
    const busyCalls: Promise<unknown>[] = [];
    for (let i = 1; i < MAX_LIVE_VIEWS; i++) {
      views[i]!.webContents.holdCommand = held;
      busyCalls.push(host.pageTarget(ids[i]!)!.debugger.send("Page.reload", {}));
    }
    await expect(host.openView("extra")).rejects.toMatchObject({ code: "view_limit" });
    expect(views).toHaveLength(MAX_LIVE_VIEWS);
    release();
    await Promise.all(busyCalls);

    host.parkAll();
    let releaseOne!: () => void;
    views[0]!.webContents.holdCommand = new Promise<void>((resolve) => (releaseOne = resolve));
    const busy = host.pageTarget(ids[0]!)!.debugger.send("Page.reload", {});
    await host.openView("extra");
    expect(host.getView(ids[0]!)).toBeDefined();
    releaseOne();
    await busy;
  });

  it("evicts crashed views before normal parked views, and normal before user-controlled", async () => {
    const { host, views, now } = setup();
    const ids: string[] = [];
    for (let i = 0; i < MAX_LIVE_VIEWS; i++) {
      now.t += 10;
      ids.push((await host.openView(`k${i}`)).viewId);
    }
    // Make k0 user-controlled (oldest, but protected over normal parked views).
    await host.setUserControl(ids[0]!, true);
    // Make k3 crashed (newest, but evicted first).
    now.t += 10;
    views[3]!.webContents.emit("render-process-gone");

    // Opening one more evicts crashed k3 first, keeping k0 and k1.
    await host.openView("extra-1");
    expect(host.getView(ids[3]!)).toBeUndefined();
    expect(host.getView(ids[0]!)).toBeDefined();
    expect(host.getView(ids[1]!)).toBeDefined();

    // Next eviction picks oldest normal parked view (k1), still keeping user-controlled k0.
    await host.openView("extra-2");
    expect(host.getView(ids[1]!)).toBeUndefined();
    expect(host.getView(ids[0]!)).toBeDefined();
  });

  it("replaces a crashed view", async () => {
    const { host, views, events } = setup();
    const first = await host.openView("s1");
    views[0]!.webContents.emit("render-process-gone");
    expect(host.getView(first.viewId)?.crashed).toBe(true);
    expect(host.pageTarget(first.viewId)).toBeUndefined();
    expect(events.at(-1)?.type).toBe("crashed");
    const second = await host.openView("s1");
    expect(second.viewId).not.toBe(first.viewId);
    expect(second.pageToken).not.toBe(first.pageToken);
    expect(host.getView(first.viewId)).toBeUndefined();
    expect(views[0]!.webContents.destroyed).toBe(true);
  });
});

function setupFailing() {
  const views: FakeView[] = [];
  const host = new BrowserHost({
    policy: new BrowserUrlPolicy({ protectedLoopbackPorts: () => [] }),
    createView: () => {
      const view = new FakeView();
      view.webContents.failAttach = true;
      views.push(view);
      return view;
    },
    createParkWindow: () => new FakeWindow(),
    mainWindow: () => null,
  });
  return { host, views };
}

describe("BrowserHost placement", () => {
  it("moves a view between the park window and the chat window", async () => {
    const { host, views, parks, main } = setup();
    const { viewId } = await host.openView("s1");
    const view = views[0]!;
    expect(host.showInMain(viewId, { x: 20, y: 30, width: 400, height: 300 })).toBe(true);
    expect(main.children.has(view)).toBe(true);
    expect(parks[0]!.children.has(view)).toBe(false);
    expect(view.bounds).toEqual({ x: 20, y: 30, width: 400, height: 300 });
    expect(host.onScreen(viewId)).toBe(true);

    expect(host.showInMain(viewId, { x: Number.NaN, y: 0, width: 1, height: 1 })).toBe(false);
    expect(view.bounds).toEqual({ x: 20, y: 30, width: 400, height: 300 });

    expect(host.parkView(viewId)).toBe(true);
    expect(main.children.has(view)).toBe(false);
    expect(parks[0]!.children.has(view)).toBe(true);
    expect(view.bounds).toEqual({ x: 0, y: 0, width: 1280, height: 800 });
    expect(host.onScreen(viewId)).toBe(false);
  });

  it("parks every view when the chat page navigates away", async () => {
    const { host, main } = setup();
    const { viewId } = await host.openView("s1");
    host.showInMain(viewId, { x: 0, y: 0, width: 100, height: 100 });
    const chat = new FakeContents();
    const windowListeners = new Map<string, Listener>();
    host.watchChatWindow({
      webContents: chat,
      on: (event, listener) => void windowListeners.set(event, listener),
    });

    chat.emit("did-start-navigation", { isMainFrame: true, isSameDocument: true });
    expect(host.onScreen(viewId)).toBe(true);
    chat.emit("did-start-navigation", { isMainFrame: false, isSameDocument: false });
    expect(host.onScreen(viewId)).toBe(true);
    chat.emit("did-start-navigation", { isMainFrame: true, isSameDocument: false });
    expect(host.onScreen(viewId)).toBe(false);

    host.showInMain(viewId, { x: 0, y: 0, width: 100, height: 100 });
    windowListeners.get("hide")!();
    expect(host.onScreen(viewId)).toBe(false);
    host.showInMain(viewId, { x: 0, y: 0, width: 100, height: 100 });
    chat.emit("render-process-gone");
    expect(host.onScreen(viewId)).toBe(false);
    expect(main.children.size).toBe(0);
  });

  it("parks any previously shown view when another view enters main", async () => {
    const { host, views, parks, main } = setup();
    const first = await host.openView("s1");
    const second = await host.openView("s2");
    expect(host.showInMain(first.viewId, { x: 0, y: 0, width: 100, height: 100 })).toBe(true);
    expect(host.onScreen(first.viewId)).toBe(true);
    expect(host.showInMain(second.viewId, { x: 10, y: 10, width: 200, height: 200 })).toBe(true);
    expect(host.onScreen(first.viewId)).toBe(false);
    expect(host.onScreen(second.viewId)).toBe(true);
    expect(main.children.size).toBe(1);
    expect(main.children.has(views[1]!)).toBe(true);
    expect(parks[0]!.children.has(views[0]!)).toBe(true);
  });

  it("does not show anything without a usable chat window", async () => {
    const { host, main } = setup();
    const { viewId } = await host.openView("s1");
    main.destroyed = true;
    expect(host.showInMain(viewId, { x: 0, y: 0, width: 10, height: 10 })).toBe(false);
    expect(host.showInMain("nope", { x: 0, y: 0, width: 10, height: 10 })).toBe(false);
  });
});

describe("BrowserHost lifetime", () => {
  it("closes idle off-screen views on sweep", async () => {
    const { host, views, now, events } = setup();
    const idle = await host.openView("idle");
    const shown = await host.openView("shown");
    host.showInMain(shown.viewId, { x: 0, y: 0, width: 100, height: 100 });
    now.t = IDLE_CLOSE_MS - 1;
    host.sweep();
    expect(host.listViews()).toHaveLength(2);
    now.t = IDLE_CLOSE_MS + 1;
    host.sweep();
    expect(host.getView(idle.viewId)).toBeUndefined();
    expect(host.getView(shown.viewId)).toBeDefined();
    expect(views[0]!.webContents.destroyed).toBe(true);
    expect(events.at(-1)).toEqual({ type: "view_closed", view_id: idle.viewId, session_key: "idle" });
  });

  it("closes crashed off-screen views sooner than idle ones and reports last_used_at", async () => {
    const { host, views, now } = setup();
    const healthy = await host.openView("healthy");
    const crashed = await host.openView("crashed");
    expect(host.getView(healthy.viewId)?.last_used_at).toBe(now.t);
    now.t += 100;
    views[1]!.webContents.emit("render-process-gone");
    expect(host.getView(crashed.viewId)?.last_used_at).toBe(now.t);

    now.t += CRASHED_CLOSE_MS - 1;
    host.sweep();
    expect(host.getView(crashed.viewId)).toBeDefined();

    now.t += 1;
    host.sweep();
    expect(host.getView(crashed.viewId)).toBeUndefined();
    expect(host.getView(healthy.viewId)).toBeDefined();
  });

  it("counts commands as use", async () => {
    const { host, now } = setup();
    const { viewId } = await host.openView("s1");
    now.t = IDLE_CLOSE_MS - 5;
    await host.pageTarget(viewId)!.debugger.send("Page.reload", {});
    now.t = IDLE_CLOSE_MS + 5;
    host.sweep();
    expect(host.getView(viewId)).toBeDefined();
  });

  it("closeAll and dispose remove views and the park window", async () => {
    const { host, views, parks, events } = setup();
    await host.openView("a");
    await host.openView("b");
    host.closeAll();
    expect(host.listViews()).toEqual([]);
    expect(views.every((view) => view.webContents.destroyed)).toBe(true);
    expect(events.filter((event) => event.type === "view_closed")).toHaveLength(2);
    host.dispose();
    expect(parks[0]!.destroyed).toBe(true);
    await host.openView("c");
    expect(parks).toHaveLength(2);
  });

  it("closeView reports whether the view existed", async () => {
    const { host } = setup();
    const { viewId } = await host.openView("s1");
    expect(host.closeView(viewId)).toBe(true);
    expect(host.closeView(viewId)).toBe(false);
  });
});

describe("BrowserHost user control", () => {
  it("sets the flag before the take-over and announces afterwards", async () => {
    const { host, events } = setup();
    const { viewId } = await host.openView("s1");
    const order: string[] = [];
    host.onTakeOver(async (id) => {
      order.push(`takeover:${host.getView(id)?.user_control}`);
      await Promise.resolve();
      order.push("takeover-done");
    });
    host.subscribe((event) => order.push(event.type));
    expect(await host.setUserControl(viewId, true)).toBe(true);
    expect(order).toEqual(["takeover:true", "takeover-done", "user_control"]);
    expect(host.pageTarget(viewId)!.isUserControlled()).toBe(true);
    expect(events.at(-1)).toMatchObject({ type: "user_control", view: { user_control: true } });
  });

  it("releasing control does not call the take-over", async () => {
    const { host } = setup();
    const { viewId } = await host.openView("s1");
    let calls = 0;
    host.onTakeOver(async () => void calls++);
    await host.setUserControl(viewId, true);
    await host.setUserControl(viewId, false);
    expect(calls).toBe(1);
    expect(host.getView(viewId)?.user_control).toBe(false);
  });

  it("returns false for an unknown view", async () => {
    const { host } = setup();
    expect(await host.setUserControl("nope", true)).toBe(false);
  });
});

describe("BrowserHost events", () => {
  it("emits view_state on navigation and maps blocked downloads to the view", async () => {
    const { host, views, events } = setup();
    const { viewId } = await host.openView("s1");
    views[0]!.webContents.emit("did-navigate");
    expect(events.at(-1)).toMatchObject({ type: "view_state", view: { view_id: viewId, can_go_forward: true } });

    host.downloadBlocked(views[0]!.webContents, "https://example.com/a.zip");
    expect(events.at(-1)).toEqual({ type: "download_blocked", view_id: viewId, url: "https://example.com/a.zip" });
    const before = events.length;
    host.downloadBlocked({}, "https://example.com/b.zip");
    expect(events).toHaveLength(before);
  });

  it("applies the navigation policy to the agent's page target", async () => {
    const { host } = setup();
    const { viewId } = await host.openView("s1");
    const target = host.pageTarget(viewId)!;
    expect(target.urlAllowed("https://example.com/")).toBe(true);
    expect(target.urlAllowed("http://127.0.0.1:8765/")).toBe(false);
    expect(target.urlAllowed("file:///etc/passwd")).toBe(false);
    expect(target.ownTargetId).toMatch(/^T\d+$/);
  });
});

describe("BrowserHost panel actions", () => {
  it("finds a live view by session and forgets closed ones", async () => {
    const { host } = setup();
    const { viewId } = await host.openView("websocket:a");
    expect(host.viewIdFor("websocket:a")).toBe(viewId);
    expect(host.viewIdFor("websocket:b")).toBeUndefined();
    host.closeView(viewId);
    expect(host.viewIdFor("websocket:a")).toBeUndefined();
  });

  it("runs the user's navigation, applying the URL policy to go", async () => {
    const { host, views } = setup();
    const { viewId } = await host.openView("websocket:a");
    const contents = views[0]!.webContents;
    contents.loads.length = 0;

    expect(host.navigate(viewId, "reload")).toBe(true);
    expect(host.navigate(viewId, "stop")).toBe(true);
    // The fake can go forward but not back.
    expect(host.navigate(viewId, "back")).toBe(true);
    expect(host.navigate(viewId, "forward")).toBe(true);
    expect(contents.history).toEqual(["reload", "stop", "forward"]);

    expect(host.navigate(viewId, "go", "https://example.com/")).toBe(true);
    expect(contents.loads).toEqual(["https://example.com/"]);
    expect(host.navigate(viewId, "go", "file:///etc/hosts")).toBe(false);
    expect(host.navigate(viewId, "go", "http://127.0.0.1:8765/")).toBe(false);
    expect(host.navigate(viewId, "go")).toBe(false);
    expect(contents.loads).toEqual(["https://example.com/"]);
    expect(host.navigate("nope", "reload")).toBe(false);
  });

  it("refuses to navigate a crashed view", async () => {
    const { host, views } = setup();
    const { viewId } = await host.openView("websocket:a");
    views[0]!.webContents.listeners.get("render-process-gone")?.forEach((l) => l());
    expect(host.navigate(viewId, "reload")).toBe(false);
  });

  it("captures only a view that is on screen", async () => {
    const { host, views } = setup();
    const { viewId } = await host.openView("websocket:a");
    expect(await host.capture(viewId)).toBeNull();

    host.showInMain(viewId, { x: 0, y: 0, width: 100, height: 100 });
    expect(await host.capture(viewId)).toBe("data:image/jpeg;base64,AQID");
    views[0]!.webContents.captured = "empty";
    expect(await host.capture(viewId)).toBeNull();
    views[0]!.webContents.captured = "fail";
    expect(await host.capture(viewId)).toBeNull();
    expect(await host.capture("nope")).toBeNull();
  });
});

describe("BrowserHost frames", () => {
  afterEach(() => vi.useRealTimers());

  const options = { maxEdge: 640, fps: 2 };

  async function watched() {
    vi.useFakeTimers();
    const fixture = setup();
    const { viewId } = await fixture.host.openView("websocket:a");
    const frames: number[][] = [];
    const consumer = { full: false };
    const stop = fixture.host.startFrames(viewId, options, (jpeg) => {
      if (consumer.full) return false;
      frames.push([...jpeg]);
      return true;
    });
    return { ...fixture, consumer, viewId, frames, stop: stop! };
  }

  it("sends a picture of a parked view, scaled so the longest edge fits", async () => {
    const { frames, views, host, viewId } = await watched();
    expect(host.onScreen(viewId)).toBe(false);
    await vi.advanceTimersByTimeAsync(10);
    expect(frames).toEqual([[1, 2, 3]]);
    expect(views[0]!.webContents.resized).toEqual([{ width: 640, height: 400 }]);
  });

  it("does not scale a page that already fits", async () => {
    const { frames, views } = await watched();
    views[0]!.webContents.picture = { width: 300, height: 200, jpeg: [7] };
    await vi.advanceTimersByTimeAsync(10);
    expect(frames).toEqual([[7]]);
    expect(views[0]!.webContents.resized).toEqual([]);
  });

  it("sends again only when the picture changed, at most fps times a second", async () => {
    const { frames, views } = await watched();
    await vi.advanceTimersByTimeAsync(10);
    await vi.advanceTimersByTimeAsync(500);
    expect(frames).toHaveLength(1);
    views[0]!.webContents.picture = { width: 1280, height: 800, jpeg: [9, 9] };
    await vi.advanceTimersByTimeAsync(480);
    expect(frames).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(40);
    expect(frames).toEqual([[1, 2, 3], [9, 9]]);
  });

  it("offers a picture again when the consumer could not take it", async () => {
    const { frames, consumer } = await watched();
    consumer.full = true;
    await vi.advanceTimersByTimeAsync(10);
    expect(frames).toEqual([]);
    consumer.full = false; // the page has not changed since
    await vi.advanceTimersByTimeAsync(500);
    expect(frames).toEqual([[1, 2, 3]]);
  });

  it("skips an empty or failed capture and carries on", async () => {
    const { frames, views } = await watched();
    views[0]!.webContents.captured = "empty";
    await vi.advanceTimersByTimeAsync(10);
    views[0]!.webContents.captured = "fail";
    await vi.advanceTimersByTimeAsync(500);
    expect(frames).toEqual([]);
    views[0]!.webContents.captured = "ok";
    await vi.advanceTimersByTimeAsync(500);
    expect(frames).toEqual([[1, 2, 3]]);
  });

  it("stops when asked, when the view closes and when it crashes", async () => {
    const first = await watched();
    first.stop();
    await vi.advanceTimersByTimeAsync(2000);
    expect(first.frames).toEqual([]);

    const closed = await watched();
    await vi.advanceTimersByTimeAsync(10);
    closed.host.closeView(closed.viewId);
    closed.views[0]!.webContents.picture = { width: 1, height: 1, jpeg: [5] };
    await vi.advanceTimersByTimeAsync(2000);
    expect(closed.frames).toEqual([[1, 2, 3]]);

    const crashed = await watched();
    await vi.advanceTimersByTimeAsync(10);
    crashed.views[0]!.webContents.listeners.get("render-process-gone")?.forEach((l) => l());
    crashed.views[0]!.webContents.picture = { width: 1, height: 1, jpeg: [5] };
    await vi.advanceTimersByTimeAsync(2000);
    expect(crashed.frames).toEqual([[1, 2, 3]]);
  });

  it("refuses an unknown or crashed view", async () => {
    const { host, views, viewId } = await watched();
    expect(host.startFrames("nope", options, () => true)).toBeUndefined();
    views[0]!.webContents.listeners.get("render-process-gone")?.forEach((l) => l());
    expect(host.startFrames(viewId, options, () => true)).toBeUndefined();
  });

  it("is not use: a watched view is still closed when idle", async () => {
    const { host, now, viewId } = await watched();
    await vi.advanceTimersByTimeAsync(10);
    now.t = IDLE_CLOSE_MS;
    host.sweep();
    expect(host.getView(viewId)).toBeUndefined();
  });
});
