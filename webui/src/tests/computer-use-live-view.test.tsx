import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  applyComputerUseEvent,
  ComputerUseHeaderButton,
  ComputerUsePip,
  ComputerUseProvider,
  nearestCorner,
  pickComputerUseTile,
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
    expect(screen.getByTestId("computer-use-pip")).toHaveAttribute("data-corner", "tr");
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
    expect(pip).toHaveAttribute("data-corner", "br");
    fireEvent.click(screen.getByRole("button", { name: "Enlarge preview" }));
    expect(pip).toHaveAttribute("data-size", "large");
    expect(JSON.parse(window.localStorage.getItem("kohaku.computerUse.pip.v1") ?? "{}"))
      .toMatchObject({ corner: "br", size: "large" });
    cleanup();
    const second = setup();
    act(() => second.socket.fakeMessage(state()));
    expect(screen.getByTestId("computer-use-pip")).toHaveAttribute("data-corner", "br");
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
      expect(screen.getByTestId("computer-use-pip")).toHaveAttribute("data-corner", "top");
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
