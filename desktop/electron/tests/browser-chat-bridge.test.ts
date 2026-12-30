import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  BROWSER_AVAILABLE_CHANNEL,
  BROWSER_CONTROL_CHANNEL,
  BROWSER_NAVIGATE_CHANNEL,
  BROWSER_PLACE_CHANNEL,
  parseControl,
  parseNavigate,
  parsePlace,
  type BrowserEvent,
} from "../src/shared/browser";
import { installBrowserChatBridge, MAX_STILL_LENGTH } from "../src/main/browser/chat-bridge";
import type { ViewEvent, ViewState } from "../src/main/browser/types";

const GATEWAY = new URL("http://127.0.0.1:8765");
const TOP = { url: "http://127.0.0.1:8765/chat", parent: null };
const RECT = { x: 10, y: 20, width: 300, height: 200 };

function viewState(overrides: Partial<ViewState> = {}): ViewState {
  return {
    view_id: "v1",
    session_key: "websocket:a",
    url: "https://example.com/",
    title: "Example",
    loading: false,
    can_go_back: false,
    can_go_forward: false,
    user_control: false,
    crashed: false,
    last_used_at: 0,
    ...overrides,
  };
}

function setup(options: { zoom?: number; available?: boolean } = {}) {
  const on = new Map<string, (event: unknown, value: unknown) => void>();
  const handlers = new Map<string, (event: unknown) => unknown>();
  const ipcMain = {
    on: (channel: string, listener: (event: never, value: unknown) => void) =>
      void on.set(channel, listener as (event: unknown, value: unknown) => void),
    handle: (channel: string, listener: (event: never) => unknown) =>
      void handlers.set(channel, listener as (event: unknown) => unknown),
  };
  let subscriber: ((event: ViewEvent) => void) | null = null;
  const onScreen = new Set<string>();
  const state = viewState();
  const calls: string[] = [];
  const host = {
    viewIdFor: (key: string) => (key === state.session_key ? state.view_id : undefined),
    getView: (id: string) => (id === state.view_id ? state : undefined),
    showInMain: vi.fn((id: string, rect: unknown) => {
      calls.push(`show ${JSON.stringify(rect)}`);
      onScreen.add(id);
      return true;
    }),
    parkView: vi.fn((id: string) => {
      calls.push("park");
      onScreen.delete(id);
      return true;
    }),
    onScreen: (id: string) => onScreen.has(id),
    navigate: vi.fn(() => true),
    setUserControl: vi.fn(async () => true),
    capture: vi.fn(async () => "data:image/jpeg;base64,AAAA"),
    subscribe: (listener: (event: ViewEvent) => void) => {
      subscriber = listener;
      return () => void (subscriber = null);
    },
  };
  const events: BrowserEvent[] = [];
  const gateway = { current: GATEWAY as URL | null };
  const bridge = installBrowserChatBridge({
    ipcMain,
    gateway,
    host: host as never,
    available: () => options.available ?? true,
    zoomFactor: () => options.zoom ?? 1,
    send: (event) => events.push(event),
    stillDelayMs: 100,
  });
  const send = (channel: string, value: unknown, frame: unknown = TOP) =>
    on.get(channel)?.({ senderFrame: frame }, value);
  return { host, events, gateway, send, handlers, bridge, state, calls, emit: (e: ViewEvent) => subscriber?.(e) };
}

const place = (overrides: Record<string, unknown> = {}) => ({
  session_key: "websocket:a",
  rect: RECT,
  visible: true,
  ...overrides,
});

describe("message validation", () => {
  it("accepts well-formed placements and rejects everything else", () => {
    expect(parsePlace(place())).toEqual({ ...place(), still: false });
    for (const bad of [
      null,
      "x",
      place({ session_key: "" }),
      place({ session_key: "a\nb" }),
      place({ visible: "yes" }),
      place({ still: 1 }),
      place({ extra: 1 }),
      place({ rect: { ...RECT, width: Number.NaN } }),
      place({ rect: { ...RECT, x: Infinity } }),
      place({ rect: { ...RECT, z: 1 } }),
      place({ rect: [1, 2, 3, 4] }),
    ]) {
      expect(parsePlace(bad)).toBeNull();
    }
  });

  it("navigation carries a url only for go", () => {
    expect(parseNavigate({ session_key: "k", action: "back" })).toEqual({ session_key: "k", action: "back" });
    expect(parseNavigate({ session_key: "k", action: "go", url: "https://a.b/" })).toEqual({
      session_key: "k",
      action: "go",
      url: "https://a.b/",
    });
    for (const bad of [
      { session_key: "k", action: "go" },
      { session_key: "k", action: "go", url: "" },
      { session_key: "k", action: "go", url: "x".repeat(2049) },
      { session_key: "k", action: "back", url: "https://a.b/" },
      { session_key: "k", action: "eval" },
      { session_key: "k", action: "go", url: 5 },
    ]) {
      expect(parseNavigate(bad)).toBeNull();
    }
  });

  it("control needs a boolean", () => {
    expect(parseControl({ session_key: "k", held: true })).toEqual({ session_key: "k", held: true });
    expect(parseControl({ session_key: "k", held: "true" })).toBeNull();
    expect(parseControl({ session_key: "k" })).toBeNull();
  });
});

describe("chat bridge", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("answers available only for the gateway's top frame", async () => {
    const { handlers } = setup();
    const ask = handlers.get(BROWSER_AVAILABLE_CHANNEL)!;
    expect(await ask({ senderFrame: TOP })).toBe(true);
    expect(await ask({ senderFrame: { ...TOP, url: "http://evil.test/" } })).toBe(false);
    expect(await ask({ senderFrame: { ...TOP, parent: {} } })).toBe(false);
    expect(await ask({ senderFrame: null })).toBe(false);
    expect(await setup({ available: false }).handlers.get(BROWSER_AVAILABLE_CHANNEL)!({ senderFrame: TOP })).toBe(false);
  });

  it("scales the placeholder by the page zoom and clamps in the host", () => {
    const { host, send, calls } = setup({ zoom: 1.5 });
    send(BROWSER_PLACE_CHANNEL, place());
    expect(host.showInMain).toHaveBeenCalledWith("v1", { x: 15, y: 30, width: 450, height: 300 });
    expect(calls).toEqual([`show ${JSON.stringify({ x: 15, y: 30, width: 450, height: 300 })}`]);
  });

  it("ignores senders that are not the gateway's top frame", () => {
    const { host, send } = setup();
    send(BROWSER_PLACE_CHANNEL, place(), { url: "http://127.0.0.1:9999/", parent: null });
    send(BROWSER_PLACE_CHANNEL, place(), { url: TOP.url, parent: {} });
    send(BROWSER_PLACE_CHANNEL, place(), null);
    send(BROWSER_NAVIGATE_CHANNEL, { session_key: "websocket:a", action: "reload" }, { url: "file:///x", parent: null });
    send(BROWSER_CONTROL_CHANNEL, { session_key: "websocket:a", held: true }, null);
    expect(host.showInMain).not.toHaveBeenCalled();
    expect(host.navigate).not.toHaveBeenCalled();
    expect(host.setUserControl).not.toHaveBeenCalled();
  });

  it("ignores the gateway once it is cleared", () => {
    const { host, send, gateway } = setup();
    gateway.current = null;
    send(BROWSER_PLACE_CHANNEL, place());
    expect(host.showInMain).not.toHaveBeenCalled();
  });

  it("drops messages for sessions without a live view and malformed messages", () => {
    const { host, send } = setup();
    send(BROWSER_PLACE_CHANNEL, place({ session_key: "websocket:other" }));
    send(BROWSER_PLACE_CHANNEL, place({ rect: { ...RECT, width: Number.NaN } }));
    send(BROWSER_NAVIGATE_CHANNEL, { session_key: "websocket:other", action: "back" });
    expect(host.showInMain).not.toHaveBeenCalled();
    expect(host.navigate).not.toHaveBeenCalled();
  });

  it("parks the view when the placeholder is unusable", () => {
    const { host, send } = setup();
    host.showInMain.mockReturnValueOnce(false);
    send(BROWSER_PLACE_CHANNEL, place());
    expect(host.parkView).toHaveBeenCalledWith("v1");
  });

  it("forwards navigation and take-over for the session's view", () => {
    const { host, send } = setup();
    send(BROWSER_NAVIGATE_CHANNEL, { session_key: "websocket:a", action: "go", url: "https://a.test/" });
    expect(host.navigate).toHaveBeenCalledWith("v1", "go", "https://a.test/");
    send(BROWSER_CONTROL_CHANNEL, { session_key: "websocket:a", held: true });
    expect(host.setUserControl).toHaveBeenCalledWith("v1", true);
  });

  it("relays host events and closes", () => {
    const { events, emit } = setup();
    emit({ type: "view_state", view: viewState({ loading: true, url: "https://x.test/" }) });
    emit({ type: "user_control", view: viewState({ user_control: true }) });
    emit({ type: "view_closed", view_id: "v1", session_key: "websocket:a" });
    emit({ type: "download_blocked", view_id: "v1", url: "https://x.test/f.zip" });
    expect(events).toHaveLength(3);
    expect(events[0]).toMatchObject({ session_key: "websocket:a", loading: true, url: "https://x.test/" });
    expect(events[1]).toMatchObject({ user_control: true });
    expect(events[2]).toEqual({ closed: true, session_key: "websocket:a", view_id: "v1" });
  });

  it("hides with the last picture, never waiting for a capture, and clears it on return", async () => {
    const { host, events, send, emit } = setup();
    send(BROWSER_PLACE_CHANNEL, place());
    emit({ type: "view_state", view: viewState() });
    await vi.advanceTimersByTimeAsync(150);
    expect(host.capture).toHaveBeenCalledTimes(1);
    events.length = 0;

    send(BROWSER_PLACE_CHANNEL, place({ visible: false, still: true }));
    expect(host.parkView).toHaveBeenCalled();
    expect(events).toHaveLength(1);
    expect(events[0]).toMatchObject({ still: "data:image/jpeg;base64,AAAA" });
    expect(host.capture).toHaveBeenCalledTimes(1);

    send(BROWSER_PLACE_CHANNEL, place());
    expect(events[events.length - 1]).toMatchObject({ still: null });
  });

  it("hides without a picture when none exists yet", () => {
    const { events, send } = setup();
    send(BROWSER_PLACE_CHANNEL, place());
    send(BROWSER_PLACE_CHANNEL, place({ visible: false, still: true }));
    expect(events[events.length - 1]).toMatchObject({ still: null });
  });

  it("drops oversized pictures", async () => {
    const { host, events, send, emit } = setup();
    host.capture.mockResolvedValueOnce("x".repeat(MAX_STILL_LENGTH + 1));
    send(BROWSER_PLACE_CHANNEL, place());
    emit({ type: "view_state", view: viewState() });
    await vi.advanceTimersByTimeAsync(150);
    events.length = 0;
    send(BROWSER_PLACE_CHANNEL, place({ visible: false, still: true }));
    expect(events[0]).toMatchObject({ still: null });
  });

  it("stops capturing after dispose", async () => {
    const { host, send, emit, bridge } = setup();
    send(BROWSER_PLACE_CHANNEL, place());
    emit({ type: "view_state", view: viewState() });
    bridge.dispose();
    await vi.advanceTimersByTimeAsync(500);
    expect(host.capture).not.toHaveBeenCalled();
  });
});
