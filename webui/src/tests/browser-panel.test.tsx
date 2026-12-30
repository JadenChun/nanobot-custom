import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { createElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { BrowserPanel } from "@/components/thread/browser/BrowserPanel";
import { BrowserPreviewPip } from "@/components/thread/browser/BrowserPreviewPip";
import { normalizeAddress, OVERLAY_SELECTOR } from "@/components/thread/browser/placement";
import {
  browserViewStatus,
  useBrowserViewFrame,
  useBrowserViews,
  useDesktopBrowserAvailable,
} from "@/hooks/useBrowserViews";
import type { DesktopBrowserApi, DesktopBrowserEvent } from "@/lib/desktop-host";
import { KohakuClient } from "@/lib/kohaku-client";
import type { BrowserViewState } from "@/lib/types";
import { ClientProvider } from "@/providers/ClientProvider";

const SESSION = "websocket:chat-a";

function viewState(over: Partial<BrowserViewState> = {}): BrowserViewState {
  return {
    view_id: "view-1",
    session_key: SESSION,
    url: "https://example.com/",
    title: "Example",
    loading: false,
    can_go_back: false,
    can_go_forward: false,
    user_control: false,
    crashed: false,
    ...over,
  };
}

interface Bridge {
  api: DesktopBrowserApi;
  place: ReturnType<typeof vi.fn>;
  navigate: ReturnType<typeof vi.fn>;
  takeControl: ReturnType<typeof vi.fn>;
  emit: (event: DesktopBrowserEvent) => void;
}

function installBridge(available = true): Bridge {
  const listeners = new Set<(event: DesktopBrowserEvent) => void>();
  const place = vi.fn();
  const navigate = vi.fn();
  const takeControl = vi.fn();
  const api: DesktopBrowserApi = {
    available: () => Promise.resolve(available),
    place,
    navigate,
    takeControl,
    onEvent: (callback) => {
      listeners.add(callback);
      return () => listeners.delete(callback);
    },
  };
  (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop = { browser: api };
  return { api, place, navigate, takeControl, emit: (event) => listeners.forEach((l) => l(event)) };
}

// Rectangles by element: the placeholder moves with `layout.placeholder`, anything with a
// `data-rect="x,y,w,h"` attribute reports that.
const layout = { placeholder: { left: 400, top: 80, width: 600, height: 500 } };
let frames: Array<() => void> = [];

function runFrame() {
  const pending = frames;
  frames = [];
  act(() => pending.forEach((callback) => callback()));
}

function domRect(left: number, top: number, width: number, height: number): DOMRect {
  return {
    x: left, y: top, left, top, width, height, right: left + width, bottom: top + height,
    toJSON: () => ({}),
  } as DOMRect;
}

beforeEach(() => {
  frames = [];
  layout.placeholder = { left: 400, top: 80, width: 600, height: 500 };
  vi.stubGlobal("requestAnimationFrame", (callback: () => void) => {
    frames.push(callback);
    return frames.length;
  });
  vi.stubGlobal("cancelAnimationFrame", () => { frames = []; });
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
    const explicit = this.getAttribute("data-rect");
    if (explicit) {
      const [x, y, w, h] = explicit.split(",").map(Number);
      return domRect(x, y, w, h);
    }
    if (this.dataset.testid === "browser-view-placeholder") {
      const { left, top, width, height } = layout.placeholder;
      return domRect(left, top, width, height);
    }
    // Everything else is as large as the window, so it clips nothing.
    return domRect(0, 0, window.innerWidth, window.innerHeight);
  });
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  delete (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop;
  document.body.innerHTML = "";
});

function renderPanel(props: Partial<Parameters<typeof BrowserPanel>[0]> = {}) {
  return render(
    <BrowserPanel
      sessionKey={SESSION}
      view={viewState()}
      docked
      visible
      onClose={() => undefined}
      {...props}
    />,
  );
}

// A macrotask: lets the MutationObserver deliver before the next animation frame runs.
const settle = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

const lastPlace = (bridge: Bridge) => bridge.place.mock.calls.at(-1)?.[0];

describe("BrowserPanel placement", () => {
  it("places the native view over the placeholder, once per change", () => {
    const bridge = installBridge();
    renderPanel();
    runFrame();
    expect(lastPlace(bridge)).toEqual({
      session_key: SESSION,
      rect: { x: 400, y: 80, width: 600, height: 500 },
      visible: true,
    });
    const calls = bridge.place.mock.calls.length;
    runFrame();
    runFrame();
    expect(bridge.place.mock.calls.length).toBe(calls);
    // A resize (or the panel sliding open) moves the placeholder; the next frame follows.
    layout.placeholder = { left: 300, top: 80, width: 700, height: 400 };
    runFrame();
    expect(lastPlace(bridge).rect).toEqual({ x: 300, y: 80, width: 700, height: 400 });
    expect(bridge.place.mock.calls.length).toBe(calls + 1);
  });

  it("clips the rect to the window", () => {
    const bridge = installBridge();
    layout.placeholder = { left: 800, top: 0, width: 600, height: 2000 };
    renderPanel();
    runFrame();
    expect(lastPlace(bridge).rect).toEqual({ x: 800, y: 0, width: window.innerWidth - 800, height: window.innerHeight });
  });

  it("hides when scrolled out of the window and returns", () => {
    const bridge = installBridge();
    renderPanel();
    runFrame();
    layout.placeholder = { left: 400, top: -900, width: 600, height: 500 };
    runFrame();
    expect(lastPlace(bridge)).toMatchObject({ visible: false });
    layout.placeholder = { left: 400, top: 80, width: 600, height: 500 };
    runFrame();
    expect(lastPlace(bridge)).toMatchObject({ visible: true });
  });

  it("hides while the desktop window is hidden and re-places on show", () => {
    const bridge = installBridge();
    renderPanel();
    runFrame();
    act(() => { window.dispatchEvent(new Event("nanobot:desktop-hide")); });
    expect(lastPlace(bridge)).toMatchObject({ visible: false });
    const calls = bridge.place.mock.calls.length;
    runFrame();
    expect(bridge.place.mock.calls.length).toBe(calls);
    act(() => { window.dispatchEvent(new Event("nanobot:desktop-show")); });
    runFrame();
    expect(lastPlace(bridge)).toMatchObject({ visible: true, rect: { x: 400, width: 600 } });
  });

  it("hides when the tab is not selected and when the panel unmounts", () => {
    const bridge = installBridge();
    const { rerender, unmount } = renderPanel();
    runFrame();
    rerender(
      <BrowserPanel sessionKey={SESSION} view={viewState()} docked visible={false} onClose={() => undefined} />,
    );
    expect(lastPlace(bridge)).toMatchObject({ visible: false });
    rerender(
      <BrowserPanel sessionKey={SESSION} view={viewState()} docked visible onClose={() => undefined} />,
    );
    runFrame();
    expect(lastPlace(bridge)).toMatchObject({ visible: true });
    unmount();
    expect(lastPlace(bridge)).toMatchObject({ visible: false });
  });

  it("never shows the native view in the narrow-window modal", () => {
    const bridge = installBridge();
    renderPanel({ docked: false });
    runFrame();
    expect(bridge.place).not.toHaveBeenCalledWith(expect.objectContaining({ visible: true }));
  });

  it("does not show a crashed page", () => {
    const bridge = installBridge();
    renderPanel({ view: viewState({ crashed: true }) });
    runFrame();
    expect(bridge.place).not.toHaveBeenCalledWith(expect.objectContaining({ visible: true }));
    expect(screen.getByText(/crashed/i)).toBeTruthy();
  });
});

describe("BrowserPanel overlays", () => {
  // One entry per kind of floating surface the selector covers. Modals hide the view wherever
  // they are; the rest only when they overlap it.
  const overlays: Array<[string, Record<string, string>]> = [
    ["dialog", { role: "dialog", "data-rect": "0,0,100,100" }],
    ["alertdialog", { role: "alertdialog", "data-rect": "0,0,100,100" }],
    ["menu", { role: "menu", "data-rect": "450,100,120,200" }],
    ["listbox", { role: "listbox", "data-rect": "450,100,120,200" }],
    ["tooltip", { role: "tooltip", "data-rect": "450,100,120,40" }],
    ["popper wrapper", { "data-radix-popper-content-wrapper": "", "data-rect": "450,100,120,200" }],
    ["toast", { "data-sonner-toast": "", "data-rect": "800,500,180,60" }],
  ];

  it.each(overlays)("hides the view for a %s and returns when it closes", (_name, attributes) => {
    const bridge = installBridge();
    renderPanel();
    runFrame();
    expect(lastPlace(bridge)).toMatchObject({ visible: true });

    const node = document.createElement("div");
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    document.body.appendChild(node);
    expect(node.matches(OVERLAY_SELECTOR)).toBe(true);
    // The MutationObserver flags the change; the next frame acts on it.
    return settle().then(() => {
      runFrame();
      expect(lastPlace(bridge)).toMatchObject({ visible: false, still: true });
      node.remove();
      return settle().then(() => {
        runFrame();
        expect(lastPlace(bridge)).toMatchObject({ visible: true });
      });
    });
  });

  it("leaves the view alone for a menu that does not overlap it", () => {
    const bridge = installBridge();
    renderPanel();
    runFrame();
    const node = document.createElement("div");
    node.setAttribute("role", "menu");
    node.setAttribute("data-rect", "0,0,100,100");
    document.body.appendChild(node);
    return settle().then(() => {
      runFrame();
      expect(lastPlace(bridge)).toMatchObject({ visible: true });
    });
  });

  it.each([
    ["aria-hidden", { role: "dialog", "aria-hidden": "true" }],
    ["data-state closed", { role: "dialog", "data-state": "closed" }],
    ["non-modal and apart", { role: "dialog", "aria-modal": "false", "data-rect": "0,0,100,100" }],
  ])("ignores a %s dialog", (_name, attributes) => {
    const bridge = installBridge();
    renderPanel();
    runFrame();
    const node = document.createElement("div");
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    document.body.appendChild(node);
    return settle().then(() => {
      runFrame();
      expect(lastPlace(bridge)).toMatchObject({ visible: true });
    });
  });

  it("hides for a non-modal dialog that overlaps it", () => {
    const bridge = installBridge();
    renderPanel();
    runFrame();
    const node = document.createElement("div");
    node.setAttribute("role", "dialog");
    node.setAttribute("aria-modal", "false");
    node.setAttribute("data-rect", "450,100,200,200");
    document.body.appendChild(node);
    return settle().then(() => {
      runFrame();
      expect(lastPlace(bridge)).toMatchObject({ visible: false, still: true });
    });
  });

  it("drops the still picture when the panel moves to another chat", async () => {
    const bridge = installBridge();
    const { container, rerender } = renderPanel();
    runFrame();
    const node = document.createElement("div");
    node.setAttribute("role", "dialog");
    document.body.appendChild(node);
    await settle();
    runFrame();
    act(() => bridge.emit({ session_key: SESSION, view_id: "view-1", url: "https://example.com/", still: "data:image/jpeg;base64,AAAA" }));
    expect(container.querySelector("img")).not.toBeNull();

    node.remove();
    const other = "websocket:chat-b";
    rerender(
      <BrowserPanel
        sessionKey={other} view={viewState({ session_key: other })} docked visible
        onClose={() => undefined}
      />,
    );
    await settle();
    runFrame();
    expect(lastPlace(bridge)).toMatchObject({ session_key: other, visible: true });
    expect(container.querySelector("img")).toBeNull();
  });

  it("shows the still picture in place of the hidden view", () => {
    const bridge = installBridge();
    const { container } = renderPanel();
    runFrame();
    const node = document.createElement("div");
    node.setAttribute("role", "dialog");
    document.body.appendChild(node);
    return settle().then(() => {
      runFrame();
      act(() => bridge.emit({ session_key: SESSION, view_id: "view-1", url: "https://example.com/", still: "data:image/jpeg;base64,AAAA" }));
      expect(container.querySelector("img")?.getAttribute("src")).toBe("data:image/jpeg;base64,AAAA");
    });
  });
});

describe("BrowserPanel controls", () => {
  it("navigates from the toolbar and the address bar", () => {
    const bridge = installBridge();
    renderPanel({ view: viewState({ can_go_back: true }) });
    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    expect(bridge.navigate).toHaveBeenLastCalledWith({ session_key: SESSION, action: "back" });
    expect(screen.getByRole("button", { name: "Forward" })).toHaveProperty("disabled", true);
    fireEvent.click(screen.getByRole("button", { name: "Reload" }));
    expect(bridge.navigate).toHaveBeenLastCalledWith({ session_key: SESSION, action: "reload" });

    const address = screen.getByRole("textbox", { name: "Address" }) as HTMLInputElement;
    expect(address.value).toBe("https://example.com/");
    fireEvent.change(address, { target: { value: "example.org/docs" } });
    fireEvent.submit(address.closest("form")!);
    expect(bridge.navigate).toHaveBeenLastCalledWith({
      session_key: SESSION, action: "go", url: "https://example.org/docs",
    });
  });

  it("follows live events from the desktop app", () => {
    const bridge = installBridge();
    renderPanel();
    act(() => bridge.emit({
      session_key: SESSION, view_id: "view-1", url: "https://example.com/next", title: "Next",
      loading: true, can_go_back: true, can_go_forward: false, user_control: false, crashed: false,
    }));
    expect((screen.getByRole("textbox", { name: "Address" }) as HTMLInputElement).value)
      .toBe("https://example.com/next");
    expect(screen.getByRole("button", { name: "Stop loading" })).toBeTruthy();
    // Another chat's page is not ours.
    act(() => bridge.emit({ session_key: "websocket:other", view_id: "view-9", url: "https://other/" }));
    expect((screen.getByRole("textbox", { name: "Address" }) as HTMLInputElement).value)
      .toBe("https://example.com/next");
  });

  it("takes over and hands back", () => {
    const bridge = installBridge();
    renderPanel();
    fireEvent.click(screen.getByRole("button", { name: "Take over" }));
    expect(bridge.takeControl).toHaveBeenLastCalledWith({ session_key: SESSION, held: true });
    act(() => bridge.emit({
      session_key: SESSION, view_id: "view-1", url: "https://example.com/", user_control: true,
    }));
    expect(screen.getByText(/agent is paused/i)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Hand back" }));
    expect(bridge.takeControl).toHaveBeenLastCalledWith({ session_key: SESSION, held: false });
  });

  const disabled = (name: string) => screen.getByRole("button", { name }).hasAttribute("disabled");
  const addressDisabled = () => screen.getByRole("textbox", { name: "Address" }).hasAttribute("disabled");

  it("disables every control while the view cannot show or is gone", () => {
    installBridge();
    const { rerender } = renderPanel({ docked: false, view: viewState({ can_go_back: true }) });
    expect([disabled("Back"), disabled("Reload"), disabled("Take over"), addressDisabled()])
      .toEqual([true, true, true, true]);
    rerender(
      <BrowserPanel
        sessionKey={SESSION} view={viewState({ can_go_back: true })} docked visible
        onClose={() => undefined}
      />,
    );
    expect([disabled("Back"), disabled("Reload"), disabled("Take over"), addressDisabled()])
      .toEqual([false, false, false, false]);
  });

  it("disables every control for a crashed page", () => {
    installBridge();
    renderPanel({ view: viewState({ crashed: true, can_go_back: true }) });
    expect([disabled("Back"), disabled("Reload"), disabled("Take over"), addressDisabled()])
      .toEqual([true, true, true, true]);
  });
});

describe("normalizeAddress", () => {
  it.each([
    ["", null],
    ["  ", null],
    ["https://a.test/x", "https://a.test/x"],
    ["example.com", "https://example.com"],
    ["example.com/a?b=1", "https://example.com/a?b=1"],
    ["localhost:3000", "http://localhost:3000"],
    ["127.0.0.1:8080/x", "http://127.0.0.1:8080/x"],
    ["how to cook rice", "https://duckduckgo.com/?q=how%20to%20cook%20rice"],
    ["javascript:alert(1)", "https://duckduckgo.com/?q=javascript%3Aalert(1)"],
  ])("%j -> %j", (input, expected) => {
    expect(normalizeAddress(input)).toBe(expected);
  });
});

class FakeSocket {
  static instances: FakeSocket[] = [];
  readyState = 0;
  sent: string[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: ((ev?: { code?: number }) => void) | null = null;
  constructor(public url: string) { FakeSocket.instances.push(this); }
  send(data: string) { this.sent.push(data); }
  close() { this.readyState = 3; this.onclose?.(); }
  fakeOpen() { this.readyState = 1; this.onopen?.(); }
  fakeMessage(payload: unknown) { this.onmessage?.({ data: JSON.stringify(payload) } as MessageEvent); }
}

function Probe() {
  const { gatewayAvailable, views } = useBrowserViews();
  const available = useDesktopBrowserAvailable(gatewayAvailable);
  return createElement(
    "output",
    { "data-testid": "probe" },
    `${gatewayAvailable}|${available}|${views.map((v) => v.session_key).join(",")}`,
  );
}

describe("useBrowserViews", () => {
  beforeEach(() => { FakeSocket.instances = []; });

  function mount() {
    const client = new KohakuClient({
      url: "ws://test",
      reconnect: false,
      socketFactory: (url) => new FakeSocket(url) as unknown as WebSocket,
    });
    render(<ClientProvider client={client} token="t"><Probe /></ClientProvider>);
    client.connect();
    const socket = FakeSocket.instances.at(-1)!;
    act(() => socket.fakeOpen());
    return socket;
  }

  it("lists the pages and reports the browser available", async () => {
    installBridge(true);
    const socket = mount();
    expect(socket.sent.map((raw) => JSON.parse(raw).type)).toContain("browser_view_subscribe");
    await act(async () => {
      socket.fakeMessage({ event: "browser_view_state", available: true, views: [viewState()] });
    });
    expect(screen.getByTestId("probe").textContent).toBe(`true|true|${SESSION}`);
  });

  it("is not available when the desktop app has no browser bridge", async () => {
    (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop = {};
    const socket = mount();
    expect(socket.sent.map((raw) => JSON.parse(raw).type)).not.toContain("browser_view_subscribe");
    expect(screen.getByTestId("probe").textContent).toBe("false|false|");
  });

  it("is not available when the desktop app has not published its browser", async () => {
    installBridge(false);
    const socket = mount();
    await act(async () => {
      socket.fakeMessage({ event: "browser_view_state", available: true, views: [viewState()] });
    });
    expect(screen.getByTestId("probe").textContent).toBe(`true|false|${SESSION}`);
  });

  it("keeps the pages across a socket reopen until the next snapshot", async () => {
    installBridge(true);
    const socket = mount();
    await act(async () => {
      socket.fakeMessage({ event: "browser_view_state", available: true, views: [viewState()] });
    });
    socket.sent = [];
    await act(async () => socket.fakeOpen());
    expect(socket.sent.map((raw) => JSON.parse(raw).type)).toContain("browser_view_subscribe");
    expect(screen.getByTestId("probe").textContent).toBe(`true|true|${SESSION}`);
    await act(async () => {
      socket.fakeMessage({ event: "browser_view_state", available: true, views: [] });
    });
    expect(screen.getByTestId("probe").textContent).toBe("true|true|");
  });

  it("is not available when the gateway has no host", async () => {
    installBridge(true);
    const socket = mount();
    await act(async () => {
      socket.fakeMessage({ event: "browser_view_state", available: false, views: [] });
    });
    expect(screen.getByTestId("probe").textContent).toBe("false|false|");
  });

  it("subscribes in stream-only mode outside the desktop shell", async () => {
    delete (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop;
    const socket = mount();
    expect(socket.sent.map((raw) => JSON.parse(raw).type)).toContain("browser_view_subscribe");
    await act(async () => {
      socket.fakeMessage({ event: "browser_view_state", available: true, views: [viewState()] });
    });
    expect(screen.getByTestId("probe").textContent).toBe(`true|false|${SESSION}`);
  });
});

function FrameProbe({ session, viewId, active }: { session: string; viewId: string; active: boolean }) {
  const src = useBrowserViewFrame(session, viewId, active);
  return createElement("output", { "data-testid": "frame-probe" }, src ?? "none");
}

describe("useBrowserViewFrame and BrowserPreviewPip", () => {
  beforeEach(() => {
    FakeSocket.instances = [];
    window.localStorage.clear();
  });

  function mountClient() {
    const client = new KohakuClient({
      url: "ws://test",
      reconnect: false,
      socketFactory: (url) => new FakeSocket(url) as unknown as WebSocket,
    });
    client.connect();
    const socket = FakeSocket.instances.at(-1)!;
    act(() => socket.fakeOpen());
    return { client, socket };
  }

  it("subscribes only to the active session and ignores other sessions or stale frames", async () => {
    const { client, socket } = mountClient();
    const { rerender, unmount } = render(
      <ClientProvider client={client} token="t">
        <FrameProbe session={SESSION} viewId="view-1" active />
      </ClientProvider>,
    );
    expect(socket.sent.map((raw) => JSON.parse(raw))).toContainEqual({
      type: "browser_view_frames_subscribe", session: SESSION,
    });

    await act(async () => {
      socket.fakeMessage({
        event: "browser_view_frame", view_id: "view-9", session: "websocket:other", jpeg_b64: "OTHER", ts: 5,
      });
    });
    expect(screen.getByTestId("frame-probe").textContent).toBe("none");

    await act(async () => {
      socket.fakeMessage({
        event: "browser_view_frame", view_id: "view-1", session: SESSION, jpeg_b64: "NEW", ts: 10,
      });
      socket.fakeMessage({
        event: "browser_view_frame", view_id: "view-1", session: SESSION, jpeg_b64: "OLD", ts: 5,
      });
    });
    expect(screen.getByTestId("frame-probe").textContent).toBe("data:image/jpeg;base64,NEW");

    // Reconnect clears the stale picture and re-subscribes.
    socket.sent = [];
    await act(async () => socket.fakeOpen());
    expect(screen.getByTestId("frame-probe").textContent).toBe("none");
    expect(socket.sent.map((raw) => JSON.parse(raw))).toContainEqual({
      type: "browser_view_frames_subscribe", session: SESSION,
    });

    rerender(
      <ClientProvider client={client} token="t">
        <FrameProbe session="websocket:chat-b" viewId="view-2" active />
      </ClientProvider>,
    );
    expect(socket.sent.map((raw) => JSON.parse(raw))).toContainEqual({
      type: "browser_view_frames_unsubscribe", session: SESSION,
    });
    expect(socket.sent.map((raw) => JSON.parse(raw))).toContainEqual({
      type: "browser_view_frames_subscribe", session: "websocket:chat-b",
    });

    unmount();
    expect(socket.sent.map((raw) => JSON.parse(raw))).toContainEqual({
      type: "browser_view_frames_unsubscribe", session: "websocket:chat-b",
    });
  });

  it("derives lifecycle state cleanly", () => {
    expect(browserViewStatus(viewState())).toBe("idle");
    expect(browserViewStatus(viewState({ loading: true }))).toBe("working");
    expect(browserViewStatus(viewState({ user_control: true, loading: true }))).toBe("paused");
    expect(browserViewStatus(viewState({ crashed: true, user_control: true }))).toBe("crashed");
    expect(browserViewStatus(viewState({ state: "working" }))).toBe("working");
  });

  it("renders BrowserPreviewPip controls for desktop and mobile stream-only", async () => {
    const { client, socket } = mountClient();
    const onOpenPanel = vi.fn();
    const onMinimize = vi.fn();
    const onCloseBrowser = vi.fn();
    const { rerender } = render(
      <ClientProvider client={client} token="t">
        <div className="relative">
          <BrowserPreviewPip
            sessionKey={SESSION}
            view={viewState({ state: "idle" })}
            nativeAvailable
            onOpenPanel={onOpenPanel}
            onMinimize={onMinimize}
            onCloseBrowser={onCloseBrowser}
          />
        </div>
      </ClientProvider>,
    );

    const pip = screen.getByTestId("browser-preview-pip");
    expect(pip).toHaveAttribute("data-placement", "tr");
    expect(pip).toHaveAttribute("data-browser-overlay");
    expect(screen.getByTestId("browser-preview-badge")).toHaveTextContent("Idle");
    expect(screen.queryByTestId("browser-preview-take-over")).toBeNull();

    await act(async () => {
      socket.fakeMessage({
        event: "browser_view_frame", view_id: "view-1", session: SESSION, jpeg_b64: "AAAA", ts: 1,
      });
    });
    expect(screen.getByAltText("Example")).toHaveAttribute("src", "data:image/jpeg;base64,AAAA");

    fireEvent.click(screen.getByRole("button", { name: "Enlarge preview" }));
    expect(pip).toHaveAttribute("data-size", "large");
    fireEvent.click(screen.getByRole("button", { name: "Shrink preview" }));
    expect(pip).toHaveAttribute("data-size", "compact");
    fireEvent.click(screen.getByTestId("browser-preview-tile"));
    expect(onOpenPanel).toHaveBeenCalledOnce();
    fireEvent.click(screen.getByRole("button", { name: "Hide preview" }));
    expect(onMinimize).toHaveBeenCalledOnce();
    fireEvent.click(screen.getByRole("button", { name: "Close browser" }));
    expect(onCloseBrowser).toHaveBeenCalledOnce();

    // Mobile / stream-only offers Take over / Hand back through the gateway.
    rerender(
      <ClientProvider client={client} token="t">
        <div className="relative">
          <BrowserPreviewPip
            sessionKey={SESSION}
            view={viewState({ user_control: false, state: "working" })}
            nativeAvailable={false}
            onOpenPanel={onOpenPanel}
            onMinimize={onMinimize}
            onCloseBrowser={onCloseBrowser}
          />
        </div>
      </ClientProvider>,
    );
    fireEvent.click(screen.getByTestId("browser-preview-take-over"));
    expect(socket.sent.map((raw) => JSON.parse(raw))).toContainEqual({
      type: "browser_take_control", session: SESSION, held: true,
    });
  });

  it("supports stream-only BrowserPanel with gateway take-over and explicit close", async () => {
    delete (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop;
    const { client, socket } = mountClient();
    const onClose = vi.fn();
    const onCloseBrowser = vi.fn();
    render(
      <ClientProvider client={client} token="t">
        <BrowserPanel
          sessionKey={SESSION}
          view={viewState({ can_go_back: true })}
          nativeAvailable={false}
          docked={false}
          visible
          onClose={onClose}
          onCloseBrowser={onCloseBrowser}
        />
      </ClientProvider>,
    );

    expect(screen.getByRole("button", { name: "Back" })).toBeDisabled();
    expect(screen.getByRole("textbox", { name: "Address" })).toBeDisabled();
    await act(async () => {
      socket.fakeMessage({
        event: "browser_view_frame", view_id: "view-1", session: SESSION, jpeg_b64: "BBBB", ts: 2,
      });
    });
    expect(screen.getByAltText("Example")).toHaveAttribute("src", "data:image/jpeg;base64,BBBB");
    fireEvent.click(screen.getByRole("button", { name: "Take over" }));
    expect(socket.sent.map((raw) => JSON.parse(raw))).toContainEqual({
      type: "browser_take_control", session: SESSION, held: true,
    });
    const closeButtons = screen.getAllByRole("button", { name: "Close browser" });
    fireEvent.click(closeButtons.at(-1)!);
    expect(onCloseBrowser).toHaveBeenCalledOnce();
    expect(onClose).not.toHaveBeenCalled();
  });
});
