import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  applyComputerUseEvent,
  clampPipOffset,
  ComputerUseHeaderButton,
  ComputerUsePip,
  ComputerUseProvider,
  nearestCorner,
  nextPipPlacement,
  parsePipPrefs,
  pickComputerUseTile,
  pipDropTarget,
  STOPPED_TILE_MS,
  type ComputerUseTile,
} from "@/components/thread/ComputerUseLiveView";
import { KohakuClient } from "@/lib/kohaku-client";
import type { ComputerUseFrameEvent, ComputerUseStateEvent } from "@/lib/types";
import { ClientProvider } from "@/providers/ClientProvider";

class FakeSocket {
  static instances: FakeSocket[] = [];
  readyState = 0;
  sent: string[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: ((ev?: { code?: number }) => void) | null = null;

  constructor(public url: string) {
    FakeSocket.instances.push(this);
  }

  send(data: string) {
    this.sent.push(data);
  }

  close() {
    this.readyState = 3;
    this.onclose?.();
  }

  fakeOpen() {
    this.readyState = 1;
    this.onopen?.();
  }

  fakeMessage(payload: unknown) {
    this.onmessage?.({ data: JSON.stringify(payload) } as MessageEvent);
  }

  frames(): Array<Record<string, unknown>> {
    return this.sent
      .map((raw) => JSON.parse(raw) as Record<string, unknown>)
      .filter((frame) => String(frame.type).startsWith("computer_use_"));
  }
}

function lastSocket(): FakeSocket {
  const socket = FakeSocket.instances.at(-1);
  if (!socket) throw new Error("no socket");
  return socket;
}

function makeClient(): KohakuClient {
  return new KohakuClient({
    url: "ws://test",
    reconnect: false,
    socketFactory: (url) => new FakeSocket(url) as unknown as WebSocket,
  });
}

function state(over: Partial<ComputerUseStateEvent> = {}): ComputerUseStateEvent {
  return {
    event: "computer_use_state",
    window_id: "100:1",
    session: "websocket:chat-a",
    app: "Safari",
    title: "Docs",
    state: "working",
    ...over,
  };
}

function frame(over: Partial<ComputerUseFrameEvent> = {}): ComputerUseFrameEvent {
  return {
    event: "computer_use_frame",
    window_id: "100:1",
    session: "websocket:chat-a",
    jpeg_b64: "AAAA",
    ts: 1,
    ...over,
  };
}

beforeEach(() => {
  FakeSocket.instances = [];
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("applyComputerUseEvent", () => {
  it("adds, updates, frames and removes tiles", () => {
    let tiles = applyComputerUseEvent({}, state());
    expect(tiles["100:1"]).toMatchObject({ state: "working", frame: null });
    tiles = applyComputerUseEvent(tiles, frame({ ts: 2 }));
    expect(tiles["100:1"].frame).toBe("AAAA");
    tiles = applyComputerUseEvent(tiles, frame({ ts: 1, jpeg_b64: "OLD" }));
    expect(tiles["100:1"].frame).toBe("AAAA");
    tiles = applyComputerUseEvent(tiles, state({ state: "paused" }));
    expect(tiles["100:1"]).toMatchObject({ state: "paused", frame: "AAAA" });
    tiles = applyComputerUseEvent(tiles, state({ state: "released" }));
    expect(tiles).toEqual({});
  });

  it("ignores frames without state and clears on reconnect", () => {
    expect(applyComputerUseEvent({}, frame())).toEqual({});
    const tiles = applyComputerUseEvent({}, state());
    expect(applyComputerUseEvent(tiles, null)).toEqual({});
  });
});

describe("KohakuClient computer use", () => {
  it("sends subscribe/unsubscribe, stop and stop_all frames", () => {
    const client = makeClient();
    client.connect();
    const socket = lastSocket();
    socket.fakeOpen();
    const unsubscribe = client.subscribeComputerUse(true);
    client.stopComputerUse("websocket:chat-a");
    client.stopAllComputerUse();
    unsubscribe();
    unsubscribe(); // idempotent
    expect(socket.frames()).toEqual([
      { type: "computer_use_subscribe", frames: true },
      { type: "computer_use_stop", session: "websocket:chat-a" },
      { type: "computer_use_stop_all" },
      { type: "computer_use_unsubscribe", frames: true },
    ]);
  });

  it("routes state and frame events to handlers", () => {
    const client = makeClient();
    client.connect();
    const socket = lastSocket();
    socket.fakeOpen();
    const seen: unknown[] = [];
    client.onComputerUse((event) => seen.push(event));
    socket.fakeMessage(state());
    socket.fakeMessage(frame());
    expect(seen).toEqual([state(), frame()]);
  });

  it("re-subscribes after reconnect and tells handlers to reset", () => {
    const client = new KohakuClient({
      url: "ws://test",
      reconnect: false,
      socketFactory: (url) => new FakeSocket(url) as unknown as WebSocket,
    });
    client.connect();
    const first = lastSocket();
    const seen: unknown[] = [];
    client.onComputerUse((event) => seen.push(event));
    client.subscribeComputerUse(false); // before open: nothing sent yet
    expect(first.frames()).toEqual([]);
    first.fakeOpen();
    expect(first.frames()).toEqual([{ type: "computer_use_subscribe", frames: false }]);
    expect(seen).toEqual([null]);
  });
});

describe("nearestCorner", () => {
  const parent = { left: 100, top: 50, width: 800, height: 600 };
  it("snaps to the closest corner of the container", () => {
    const card = { width: 200, height: 150, left: 0, top: 0 };
    expect(nearestCorner({ ...card, left: 110, top: 60 }, parent)).toBe("tl");
    expect(nearestCorner({ ...card, left: 690, top: 60 }, parent)).toBe("tr");
    expect(nearestCorner({ ...card, left: 110, top: 480 }, parent)).toBe("bl");
    expect(nearestCorner({ ...card, left: 690, top: 480 }, parent)).toBe("br");
  });
});

/** A DOMRect for mocking layout, which happy-dom does not compute. */
const rect = (left: number, top: number, width: number, height: number) =>
  ({
    left, top, width, height, right: left + width, bottom: top + height, x: left, y: top,
    toJSON: () => ({}),
  }) as DOMRect;

describe("preview placement helpers", () => {
  it("reads stored prefs, docking by default and keeping a corner picked in older builds", () => {
    const docked = { placement: "dock", size: "compact", collapsed: false };
    expect(parsePipPrefs(null)).toEqual(docked);
    expect(parsePipPrefs("not json")).toEqual(docked);
    expect(parsePipPrefs("null")).toEqual(docked);
    expect(parsePipPrefs('{"placement":"bl","size":"large","collapsed":true}'))
      .toEqual({ placement: "bl", size: "large", collapsed: true });
    // Older builds stored a corner; their default (top right) becomes the dock.
    expect(parsePipPrefs('{"corner":"tr"}')).toEqual(docked);
    expect(parsePipPrefs('{"corner":"bl","size":"large"}'))
      .toEqual({ placement: "bl", size: "large", collapsed: false });
    expect(parsePipPrefs('{"placement":"nope","corner":"br"}')).toMatchObject({ placement: "br" });
  });

  it("cycles placements, skipping the dock where there is none", () => {
    expect(nextPipPlacement("dock", true)).toBe("tr");
    expect(nextPipPlacement("tr", true)).toBe("br");
    expect(nextPipPlacement("tl", true)).toBe("dock");
    expect(nextPipPlacement("tl", false)).toBe("tr");
    expect(nextPipPlacement("dock", false)).toBe("tr");
  });

  it("keeps a dragged card inside the pane", () => {
    const start = { left: 100, top: 100, width: 200, height: 100 };
    const pane = { left: 0, top: 0, width: 800, height: 600 };
    expect(clampPipOffset(start, -500, -500, pane)).toEqual({ dx: -96, dy: -96 });
    expect(clampPipOffset(start, 1000, 1000, pane)).toEqual({ dx: 496, dy: 396 });
    expect(clampPipOffset(start, 10, -20, pane)).toEqual({ dx: 10, dy: -20 });
    // Bigger than the pane: pinned to the top-left margin.
    expect(clampPipOffset({ left: 0, top: 0, width: 900, height: 700 }, 50, 50, pane))
      .toEqual({ dx: 4, dy: 4 });
  });

  it("lands on the dock over the rail and on the nearest corner elsewhere", () => {
    const pane = { left: 0, top: 0, width: 1400, height: 900 };
    const at = (left: number, top: number) => ({ left, top, width: 288, height: 200 });
    const rail = { railWidth: 340, dock: true };
    expect(pipDropTarget(at(1150, 300), pane, rail)).toBe("dock");
    expect(pipDropTarget(at(20, 20), pane, rail)).toBe("tl");
    expect(pipDropTarget(at(700, 600), pane, rail)).toBe("br");
    // No dock to land on: the rail side counts as the right corners.
    expect(pipDropTarget(at(1150, 300), pane, { railWidth: 340 })).toBe("tr");
  });
});

describe("pickComputerUseTile", () => {
  const mk = (windowId: string, session: string, state: ComputerUseTile["state"]): ComputerUseTile => ({
    windowId, session, app: windowId, title: "", state, frame: null, ts: 0,
  });
  const list = [mk("a", "s1", "paused"), mk("b", "s2", "working"), mk("c", "s3", "paused")];
  it("prefers the user's pick, then the viewed chat, then active work, then the first", () => {
    expect(pickComputerUseTile(list, "c", "s2")?.windowId).toBe("c");
    expect(pickComputerUseTile(list, "gone", "s3")?.windowId).toBe("c");
    expect(pickComputerUseTile(list, null, "other")?.windowId).toBe("b");
    expect(pickComputerUseTile([list[0], list[2]], null, null)?.windowId).toBe("a");
    expect(pickComputerUseTile([], null, null)).toBeUndefined();
  });
});

describe("Computer use floating preview", () => {
  function setup(sessionKey: string | null = null) {
    const client = makeClient();
    client.connect();
    const socket = lastSocket();
    socket.fakeOpen();
    const view = render(
      <ClientProvider client={client} token="t">
        <ComputerUseProvider sessionKey={sessionKey}>
          <ComputerUseHeaderButton />
          <div className="relative">
            <ComputerUsePip />
          </div>
        </ComputerUseProvider>
      </ClientProvider>,
    );
    return { client, socket, view };
  }
  const lastFrameSub = (socket: FakeSocket) => socket.frames().at(-1);

  beforeEach(() => {
    window.localStorage.clear();
  });

  it("renders nothing without activity but watches state", () => {
    const { socket } = setup();
    expect(screen.queryByTestId("computer-use-open")).toBeNull();
    expect(screen.queryByTestId("computer-use-pip")).toBeNull();
    expect(socket.frames()).toEqual([{ type: "computer_use_subscribe", frames: false }]);
  });

  it("shows the preview by itself when a window appears and streams frames", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    expect(screen.getByTestId("computer-use-pip")).toBeInTheDocument();
    expect(screen.getByTestId("computer-use-pip")).toHaveAttribute("data-placement", "tr");
    expect(lastFrameSub(socket)).toEqual({ type: "computer_use_subscribe", frames: true });
    expect(screen.getByTestId("computer-use-badge")).toHaveTextContent("Working");
    expect(screen.getByText("Safari · Docs")).toBeInTheDocument();

    act(() => socket.fakeMessage(frame()));
    expect(screen.getByAltText("Docs")).toHaveAttribute("src", "data:image/jpeg;base64,AAAA");

    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    expect(lastFrameSub(socket)).toEqual({ type: "computer_use_stop", session: "websocket:chat-a" });
    expect(screen.queryByTestId("computer-use-stop-all")).toBeNull();
  });

  it("switches between windows, defaults to the viewed chat, and can stop all", () => {
    const { socket } = setup("websocket:chat-b");
    act(() => socket.fakeMessage(state()));
    act(() => socket.fakeMessage(state({ window_id: "200:7", app: "TextEdit", title: "", session: "websocket:chat-b", state: "paused" })));
    expect(screen.getByTestId("computer-use-badge")).toHaveTextContent("Paused");
    expect(screen.getByRole("tab", { name: "Show TextEdit" })).toHaveAttribute("aria-selected", "true");
    fireEvent.click(screen.getByRole("tab", { name: "Show Safari" }));
    expect(screen.getByTestId("computer-use-badge")).toHaveTextContent("Working");
    fireEvent.click(screen.getByTestId("computer-use-stop-all"));
    expect(lastFrameSub(socket)).toEqual({ type: "computer_use_stop_all" });
  });

  it("hides, restores from the header button, and reopens for a new window", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    fireEvent.click(screen.getByRole("button", { name: "Hide preview" }));
    expect(screen.queryByTestId("computer-use-pip")).toBeNull();
    expect(lastFrameSub(socket)).toEqual({ type: "computer_use_unsubscribe", frames: true });
    // The header entry point stays so the user can bring it back.
    fireEvent.click(screen.getByTestId("computer-use-open"));
    expect(screen.getByTestId("computer-use-pip")).toBeInTheDocument();
    expect(lastFrameSub(socket)).toEqual({ type: "computer_use_subscribe", frames: true });
    // Pressing it while fully shown hides it again.
    fireEvent.click(screen.getByTestId("computer-use-open"));
    expect(screen.queryByTestId("computer-use-pip")).toBeNull();
    // A window it has not seen before brings the preview back on its own.
    act(() => socket.fakeMessage(state({ window_id: "300:2", app: "Notes", session: "websocket:chat-c" })));
    expect(screen.getByTestId("computer-use-pip")).toBeInTheDocument();
  });

  it("collapses to a pill without capturing frames, and remembers it", () => {
    const { socket, view } = setup();
    act(() => socket.fakeMessage(state()));
    fireEvent.click(screen.getByRole("button", { name: "Minimize preview" }));
    expect(screen.getByTestId("computer-use-pip")).toHaveAttribute("data-collapsed", "true");
    expect(lastFrameSub(socket)).toEqual({ type: "computer_use_unsubscribe", frames: true });
    expect(JSON.parse(window.localStorage.getItem("kohaku.computerUse.pip.v1") ?? "{}").collapsed).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Restore preview" }));
    expect(screen.getByTestId("computer-use-pip")).not.toHaveAttribute("data-collapsed");
    expect(lastFrameSub(socket)).toEqual({ type: "computer_use_subscribe", frames: true });
    view.unmount();
  });

  it("moves between corners and resizes, persisting the choice", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    const pip = screen.getByTestId("computer-use-pip");
    fireEvent.click(screen.getByRole("button", { name: "Move preview to next corner" }));
    expect(pip).toHaveAttribute("data-placement", "br");
    fireEvent.click(screen.getByRole("button", { name: "Enlarge preview" }));
    expect(pip).toHaveAttribute("data-size", "large");
    expect(JSON.parse(window.localStorage.getItem("kohaku.computerUse.pip.v1") ?? "{}"))
      .toMatchObject({ placement: "br", size: "large" });
    cleanup();
    const second = setup();
    act(() => second.socket.fakeMessage(state()));
    expect(screen.getByTestId("computer-use-pip")).toHaveAttribute("data-placement", "br");
    expect(screen.getByTestId("computer-use-pip")).toHaveAttribute("data-size", "large");
  });

  it("pauses frame capture while the page is hidden", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    const setVisibility = (value: DocumentVisibilityState) => {
      Object.defineProperty(document, "visibilityState", { configurable: true, get: () => value });
      act(() => {
        document.dispatchEvent(new Event("visibilitychange"));
      });
    };
    try {
      setVisibility("hidden");
      expect(lastFrameSub(socket)).toEqual({ type: "computer_use_unsubscribe", frames: true });
      setVisibility("visible");
      expect(lastFrameSub(socket)).toEqual({ type: "computer_use_subscribe", frames: true });
    } finally {
      delete (document as unknown as Record<string, unknown>).visibilityState;
    }
  });

  it("uses a fixed, non-draggable card on narrow screens", () => {
    const original = window.matchMedia;
    window.matchMedia = ((query: string) => ({
      matches: query.includes("max-width: 639px"),
      media: query,
      addEventListener: () => {},
      removeEventListener: () => {},
    })) as unknown as typeof window.matchMedia;
    try {
      const { socket } = setup();
      act(() => socket.fakeMessage(state()));
      expect(screen.getByTestId("computer-use-pip")).toHaveAttribute("data-placement", "top");
      expect(screen.queryByRole("button", { name: "Move preview to next corner" })).toBeNull();
      expect(screen.getByRole("button", { name: "Minimize preview" })).toBeInTheDocument();
    } finally {
      window.matchMedia = original;
    }
  });

  it("enlarges the frame in a dialog", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    act(() => socket.fakeMessage(frame()));
    fireEvent.click(screen.getByRole("button", { name: "Enlarge Safari" }));
    expect(screen.getAllByAltText("Docs")).toHaveLength(2);
  });

  it("returns focus to the frame when the enlarged view closes", async () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    act(() => socket.fakeMessage(frame()));
    const tile = screen.getByTestId("computer-use-tile");
    tile.focus();
    fireEvent.click(tile);
    const dialog = await screen.findByRole("dialog");
    expect(dialog.contains(document.activeElement)).toBe(true);
    fireEvent.keyDown(dialog, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    // There is no dialog trigger, so without this focus would be dropped on <body>.
    await waitFor(() => expect(document.activeElement).toBe(tile));
  });

  it("does not reopen the enlarged view when the window comes back", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    act(() => socket.fakeMessage(frame()));
    fireEvent.click(screen.getByRole("button", { name: "Enlarge Safari" }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    // The window goes away while the enlarged view is open, then comes back.
    act(() => socket.fakeMessage(state({ state: "released" })));
    expect(screen.queryByRole("dialog")).toBeNull();
    act(() => socket.fakeMessage(state()));
    act(() => socket.fakeMessage(frame({ ts: 2 })));
    expect(screen.getByTestId("computer-use-pip")).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).toBeNull();
    // It still opens on request.
    fireEvent.click(screen.getByRole("button", { name: "Enlarge Safari" }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();
  });

  // happy-dom has no layout: give the pane and the card a size so a drag can start.
  function mockLayout(card: DOMRect) {
    vi.spyOn(screen.getByTestId("computer-use-pip-layer"), "getBoundingClientRect")
      .mockReturnValue(rect(0, 0, 1200, 800));
    vi.spyOn(screen.getByTestId("computer-use-pip"), "getBoundingClientRect").mockReturnValue(card);
  }

  it("drags by the frame, shows where it will land, and drops in that corner", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    act(() => socket.fakeMessage(frame()));
    mockLayout(rect(900, 12, 288, 200));
    const pip = screen.getByTestId("computer-use-pip");
    const tile = screen.getByTestId("computer-use-tile");
    fireEvent.pointerDown(tile, { pointerId: 1, button: 0, clientX: 1000, clientY: 100 });
    fireEvent.pointerMove(window, { pointerId: 1, clientX: 300, clientY: 600 });
    expect(pip).toHaveAttribute("data-dragging", "true");
    expect(pip).toHaveAttribute("data-drop-target", "bl");
    expect(pip.style.transform).not.toBe("");
    const ghost = screen.getByTestId("computer-use-pip-ghost");
    expect(ghost).toHaveAttribute("data-target", "bl");
    expect(ghost.style.left).toBe("12px");
    expect(ghost.style.top).toBe("488px");
    fireEvent.pointerUp(window, { pointerId: 1, clientX: 300, clientY: 600 });
    // The click that ends the drag does not open the enlarged view.
    fireEvent.click(tile);
    expect(screen.getAllByAltText("Docs")).toHaveLength(1);
    expect(pip).toHaveAttribute("data-placement", "bl");
    expect(pip).not.toHaveAttribute("data-dragging");
    expect(pip.style.transform).toBe("");
    expect(screen.queryByTestId("computer-use-pip-ghost")).toBeNull();
  });

  it("treats a press that barely moves as a click", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    act(() => socket.fakeMessage(frame()));
    mockLayout(rect(900, 12, 288, 200));
    const tile = screen.getByTestId("computer-use-tile");
    fireEvent.pointerDown(tile, { pointerId: 1, button: 0, clientX: 1000, clientY: 100 });
    fireEvent.pointerMove(window, { pointerId: 1, clientX: 1002, clientY: 101 });
    fireEvent.pointerUp(window, { pointerId: 1, clientX: 1002, clientY: 101 });
    expect(screen.getByTestId("computer-use-pip")).not.toHaveAttribute("data-dragging");
    fireEvent.click(tile);
    expect(screen.getAllByAltText("Docs")).toHaveLength(2);
  });

  it("cancels a drag with Escape and puts the card back", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    mockLayout(rect(900, 12, 288, 200));
    const pip = screen.getByTestId("computer-use-pip");
    fireEvent.pointerDown(screen.getByText("Safari · Docs"), {
      pointerId: 1, button: 0, clientX: 1000, clientY: 20,
    });
    fireEvent.pointerMove(window, { pointerId: 1, clientX: 400, clientY: 500 });
    expect(pip).toHaveAttribute("data-dragging", "true");
    const escape = fireEvent.keyDown(document.body, { key: "Escape" });
    expect(escape).toBe(false); // handled here, not by whatever else listens for Escape
    expect(pip).not.toHaveAttribute("data-dragging");
    expect(pip.style.transform).toBe("");
    // The rest of the gesture is ignored.
    fireEvent.pointerMove(window, { pointerId: 1, clientX: 200, clientY: 600 });
    expect(pip.style.transform).toBe("");
    fireEvent.pointerUp(window, { pointerId: 1, clientX: 200, clientY: 600 });
    expect(pip).toHaveAttribute("data-placement", "tr");
  });

  it("does not start a drag from the header buttons", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    mockLayout(rect(900, 12, 288, 200));
    fireEvent.pointerDown(screen.getByRole("button", { name: "Minimize preview" }), {
      pointerId: 1, button: 0, clientX: 1100, clientY: 20,
    });
    fireEvent.pointerMove(window, { pointerId: 1, clientX: 400, clientY: 500 });
    expect(screen.getByTestId("computer-use-pip")).not.toHaveAttribute("data-dragging");
    fireEvent.pointerUp(window, { pointerId: 1, clientX: 400, clientY: 500 });
  });

  it("removes stopped windows after a delay and goes away", () => {
    vi.useFakeTimers();
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    act(() => socket.fakeMessage(state({ state: "stopped" })));
    expect(screen.getByTestId("computer-use-pip")).toBeInTheDocument();
    act(() => {
      vi.advanceTimersByTime(STOPPED_TILE_MS + 1);
    });
    expect(screen.queryByTestId("computer-use-pip")).toBeNull();
    expect(screen.queryByTestId("computer-use-open")).toBeNull();
  });

  it("unsubscribes everything on unmount", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    cleanup();
    const tail = socket.frames().slice(-2);
    expect(tail).toEqual(expect.arrayContaining([
      { type: "computer_use_unsubscribe", frames: true },
      { type: "computer_use_unsubscribe", frames: false },
    ]));
  });

  it("renders nothing outside a provider", () => {
    render(
      <>
        <ComputerUseHeaderButton />
        <ComputerUsePip />
      </>,
    );
    expect(screen.queryByTestId("computer-use-open")).toBeNull();
    expect(screen.queryByTestId("computer-use-pip")).toBeNull();
  });
});

describe("Computer use preview docked under the session summary", () => {
  /** The thread's right rail in miniature: the preview docks in the slot inside it. */
  function DockedPane() {
    const [dock, setDock] = useState<HTMLDivElement | null>(null);
    return (
      <div className="relative">
        <ComputerUsePip dock={dock} rightInset={320} />
        <div data-testid="rail">
          <div data-testid="dock" ref={setDock} />
        </div>
      </div>
    );
  }

  function setupDocked() {
    const client = makeClient();
    client.connect();
    const socket = lastSocket();
    socket.fakeOpen();
    render(
      <ClientProvider client={client} token="t">
        <ComputerUseProvider sessionKey={null}>
          <DockedPane />
        </ComputerUseProvider>
      </ClientProvider>,
    );
    act(() => socket.fakeMessage(state()));
    act(() => socket.fakeMessage(frame()));
  }
  const moveButton = () => screen.getByRole("button", { name: "Move preview to next corner" });

  beforeEach(() => {
    window.localStorage.clear();
  });

  it("docks under the summary by default", () => {
    setupDocked();
    const pip = screen.getByTestId("computer-use-pip");
    expect(pip).toHaveAttribute("data-placement", "dock");
    expect(screen.getByTestId("dock")).toContainElement(pip);
    // The rail sets the width there, so there is no size toggle.
    expect(screen.queryByRole("button", { name: "Enlarge preview" })).toBeNull();
  });

  it("moves out to the corners and back to the dock, keeping focus on the move button", () => {
    setupDocked();
    moveButton().focus();
    fireEvent.click(moveButton());
    let pip = screen.getByTestId("computer-use-pip");
    expect(pip).toHaveAttribute("data-placement", "tr");
    expect(screen.getByTestId("computer-use-pip-layer")).toContainElement(pip);
    expect(moveButton()).toHaveFocus();
    for (let i = 0; i < 4; i += 1) fireEvent.click(moveButton());
    pip = screen.getByTestId("computer-use-pip");
    expect(pip).toHaveAttribute("data-placement", "dock");
    expect(screen.getByTestId("dock")).toContainElement(pip);
    expect(moveButton()).toHaveFocus();
  });

  it("collapses and restores in the dock without losing focus", () => {
    setupDocked();
    const minimize = screen.getByRole("button", { name: "Minimize preview" });
    minimize.focus();
    fireEvent.click(minimize);
    const pill = screen.getByTestId("computer-use-pip");
    expect(pill).toHaveAttribute("data-collapsed", "true");
    expect(screen.getByTestId("dock")).toContainElement(pill);
    expect(screen.getByRole("button", { name: "Restore preview" })).toHaveFocus();
    fireEvent.click(screen.getByRole("button", { name: "Restore preview" }));
    expect(screen.getByRole("button", { name: "Minimize preview" })).toHaveFocus();
  });

  it("drops a floating card back into the dock", () => {
    setupDocked();
    fireEvent.click(moveButton());
    const pip = screen.getByTestId("computer-use-pip");
    expect(pip).toHaveAttribute("data-placement", "tr");
    vi.spyOn(screen.getByTestId("computer-use-pip-layer"), "getBoundingClientRect")
      .mockReturnValue(rect(0, 0, 1200, 800));
    vi.spyOn(pip, "getBoundingClientRect").mockReturnValue(rect(580, 12, 288, 200));
    vi.spyOn(screen.getByTestId("rail"), "getBoundingClientRect")
      .mockReturnValue(rect(880, 0, 320, 800));
    const tile = screen.getByTestId("computer-use-tile");
    fireEvent.pointerDown(tile, { pointerId: 1, button: 0, clientX: 700, clientY: 100 });
    fireEvent.pointerMove(window, { pointerId: 1, clientX: 1100, clientY: 150 });
    expect(pip).toHaveAttribute("data-drop-target", "dock");
    const ghost = screen.getByTestId("computer-use-pip-ghost");
    expect(ghost).toHaveAttribute("data-target", "dock");
    expect(ghost.style.left).toBe("880px");
    expect(ghost.style.width).toBe("320px");
    fireEvent.pointerUp(window, { pointerId: 1, clientX: 1100, clientY: 150 });
    const docked = screen.getByTestId("computer-use-pip");
    expect(docked).toHaveAttribute("data-placement", "dock");
    expect(screen.getByTestId("dock")).toContainElement(docked);
  });
});

describe("Computer use preview with browser tiles", () => {
  const browser = (over: Partial<ComputerUseStateEvent> = {}) =>
    state({
      window_id: "browser:view-1",
      session: "websocket:chat-a",
      app: "Browser",
      title: "Sign in",
      ...over,
    });

  function setup() {
    const client = makeClient();
    client.connect();
    const socket = lastSocket();
    socket.fakeOpen();
    const openPanel = vi.fn();
    render(
      <ClientProvider client={client} token="t">
        <ComputerUseProvider sessionKey={null}>
          <div className="relative">
            <ComputerUsePip
              browserView={{
                view_id: "view-1", session_key: "websocket:chat-a",
                title: "Sign in", url: "https://example.com/",
                loading: false, can_go_back: false, can_go_forward: false,
                user_control: false, crashed: false,
              }}
              onOpenBrowser={openPanel}
            />
          </div>
        </ComputerUseProvider>
      </ClientProvider>,
    );
    return { socket, openPanel };
  }

  const takeControl = vi.fn();

  beforeEach(() => {
    window.localStorage.clear();
    takeControl.mockClear();
    (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop = {
      browser: { available: async () => true, place: vi.fn(), navigate: vi.fn(), takeControl, onEvent: () => () => {} },
    };
  });

  afterEach(() => {
    delete (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop;
  });

  it("opens the side panel from the preview without taking control", () => {
    const { socket, openPanel } = setup();
    act(() => socket.fakeMessage(browser()));
    act(() => socket.fakeMessage(frame({ window_id: "browser:view-1", ts: 1 })));
    expect(screen.queryByRole("button", { name: /Take over|Preview options|Stop/ })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Open in side panel" }));
    expect(openPanel).toHaveBeenCalledOnce();
    expect(takeControl).not.toHaveBeenCalled();
  });

  it("resizes and hides just the preview", () => {
    const { socket, openPanel } = setup();
    act(() => socket.fakeMessage(browser()));
    fireEvent.click(screen.getByRole("button", { name: "Enlarge preview" }));
    expect(screen.getByTestId("computer-use-pip")).toHaveAttribute("data-size", "large");
    fireEvent.click(screen.getByRole("button", { name: "Shrink preview" }));
    expect(screen.getByTestId("computer-use-pip")).toHaveAttribute("data-size", "compact");
    fireEvent.click(screen.getByRole("button", { name: "Hide preview" }));
    expect(screen.queryByTestId("computer-use-pip")).toBeNull();
    expect(openPanel).not.toHaveBeenCalled();
    expect(socket.frames().some((f) => f.type === "computer_use_stop")).toBe(false);
  });

  it("asks the gateway when there is no desktop bridge, as Mobile does", () => {
    delete (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop;
    const { socket } = setup();
    act(() => socket.fakeMessage(browser()));
    fireEvent.click(screen.getByTestId("computer-use-take-over"));
    expect(takeControl).not.toHaveBeenCalled();
    expect(socket.sent.map((raw) => JSON.parse(raw))).toContainEqual({
      type: "browser_take_control", session: "websocket:chat-a", held: true,
    });

    act(() => socket.fakeMessage(browser({ state: "paused" })));
    fireEvent.click(screen.getByTestId("computer-use-take-over"));
    expect(socket.sent.map((raw) => JSON.parse(raw)).at(-1)).toEqual({
      type: "browser_take_control", session: "websocket:chat-a", held: false,
    });
  });

  it("keeps Stop for screen windows and marks the card as an overlay", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    expect(screen.getByRole("button", { name: "Stop" })).toBeInTheDocument();
    expect(screen.queryByTestId("computer-use-take-over")).toBeNull();
    expect(screen.getByTestId("computer-use-pip")).toHaveAttribute("data-browser-overlay");
  });
});
