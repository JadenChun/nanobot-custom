import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  applyComputerUseEvent,
  ComputerUseLiveView,
  STOPPED_TILE_MS,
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

describe("ComputerUseLiveView", () => {
  function setup() {
    const client = makeClient();
    client.connect();
    const socket = lastSocket();
    socket.fakeOpen();
    render(
      <ClientProvider client={client} token="t">
        <ComputerUseLiveView />
      </ClientProvider>,
    );
    return { client, socket };
  }

  it("is hidden without activity but watches state", () => {
    const { socket } = setup();
    expect(screen.queryByTestId("computer-use-open")).toBeNull();
    expect(socket.frames()).toEqual([{ type: "computer_use_subscribe", frames: false }]);
  });

  it("shows tiles, subscribes to frames while open, and stops", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    act(() => socket.fakeMessage(state({ window_id: "200:7", app: "TextEdit", title: "", session: "websocket:chat-b", state: "paused" })));
    fireEvent.click(screen.getByTestId("computer-use-open"));
    expect(screen.getAllByTestId("computer-use-tile")).toHaveLength(2);
    expect(socket.frames().at(-1)).toEqual({ type: "computer_use_subscribe", frames: true });
    expect(screen.getAllByTestId("computer-use-badge").map((el) => el.textContent))
      .toEqual(["Working", "Paused"]);

    act(() => socket.fakeMessage(frame()));
    expect(screen.getByAltText("Docs")).toHaveAttribute("src", "data:image/jpeg;base64,AAAA");

    fireEvent.click(screen.getAllByRole("button", { name: "Stop" })[0]);
    expect(socket.frames().at(-1)).toEqual({ type: "computer_use_stop", session: "websocket:chat-a" });
    fireEvent.click(screen.getByTestId("computer-use-stop-all"));
    expect(socket.frames().at(-1)).toEqual({ type: "computer_use_stop_all" });

    fireEvent.keyDown(document.activeElement ?? document.body, { key: "Escape" });
    expect(socket.frames().at(-1)).toEqual({ type: "computer_use_unsubscribe", frames: true });
  });

  it("enlarges a tile on click", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    act(() => socket.fakeMessage(frame()));
    fireEvent.click(screen.getByTestId("computer-use-open"));
    fireEvent.click(screen.getByRole("button", { name: "Enlarge Safari" }));
    expect(screen.getAllByAltText("Docs")).toHaveLength(2);
  });

  it("removes stopped tiles after a delay and hides again", () => {
    vi.useFakeTimers();
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    act(() => socket.fakeMessage(state({ state: "stopped" })));
    expect(screen.getByTestId("computer-use-open")).toBeInTheDocument();
    act(() => {
      vi.advanceTimersByTime(STOPPED_TILE_MS + 1);
    });
    expect(screen.queryByTestId("computer-use-open")).toBeNull();
  });

  it("unsubscribes everything on unmount", () => {
    const { socket } = setup();
    act(() => socket.fakeMessage(state()));
    fireEvent.click(screen.getByTestId("computer-use-open"));
    cleanup();
    const tail = socket.frames().slice(-2);
    expect(tail).toEqual(expect.arrayContaining([
      { type: "computer_use_unsubscribe", frames: true },
      { type: "computer_use_unsubscribe", frames: false },
    ]));
  });
});
