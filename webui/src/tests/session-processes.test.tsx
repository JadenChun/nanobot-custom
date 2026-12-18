import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ThreadShell } from "@/components/thread/ThreadShell";
import { KohakuClient } from "@/lib/kohaku-client";
import type { SessionProcess } from "@/lib/types";
import { ClientProvider } from "@/providers/ClientProvider";

const chatId = "chat/42";
const sessionKey = `websocket:${chatId}`;
const processPath = "/api/sessions/websocket%3Achat%2F42/processes";
const outputPath = processPath + "/proc%2F7/output?max_chars=50000";
const livePill = /^Processes · (1 shell running|Resuming…)/;
const now = 1_796_548_000_000;
const visibilityDescriptor = Object.getOwnPropertyDescriptor(document, "visibilityState");

function runningProcess(overrides: Partial<SessionProcess> = {}): SessionProcess {
  return {
    process_id: "proc/7",
    session_key: sessionKey,
    command: "npm run build",
    summary: "Build package",
    cwd: "/repo",
    state: "running",
    started_at_ms: now - 5_000,
    ended_at_ms: null,
    exit_code: null,
    notify_on_exit: true,
    continuation_state: "waiting",
    continuation_reason: null,
    has_output: true,
    ...overrides,
  };
}

function exitedProcess(overrides: Partial<SessionProcess> = {}): SessionProcess {
  return runningProcess({
    state: "exited", ended_at_ms: now, exit_code: 0, continuation_state: "done", ...overrides,
  });
}

class ProcessSocket {
  readyState = 0;
  sent: Array<{ type: string; action?: string; request_id?: string }> = [];
  onopen?: () => void;
  onclose?: (event: { code: number }) => void;
  onmessage?: (event: { data: string }) => void;

  send(data: string) {
    this.sent.push(JSON.parse(data));
  }

  open() {
    this.readyState = 1;
    this.onopen?.();
  }

  close() {
    this.readyState = 3;
    this.onclose?.({ code: 1006 });
  }

  receive(frame: unknown) {
    this.onmessage?.({ data: JSON.stringify(frame) });
  }

  attach() {
    expect(this.sent).toContainEqual({ type: "attach", chat_id: chatId });
    this.receive({ event: "attached", chat_id: chatId });
  }

  process(process: SessionProcess, owner = chatId) {
    this.receive({ event: "process_state", chat_id: owner, process });
  }
}

function gateway() {
  const sockets: ProcessSocket[] = [];
  const client = new KohakuClient({
    url: "ws://gateway/ws?token=test-token",
    socketFactory: () => {
      const socket = new ProcessSocket();
      sockets.push(socket);
      return socket as unknown as WebSocket;
    },
  });
  return { client, sockets };
}

function renderChat(client: KohakuClient, width: number) {
  vi.stubGlobal("ResizeObserver", undefined);
  const view = render(
    <ClientProvider client={client} token="test-token">
      <ThreadShell
        session={{ key: sessionKey, channel: "websocket", chatId, createdAt: null, updatedAt: null, preview: "" }}
        title="Build chat"
        onToggleSidebar={() => {}}
      />
    </ClientProvider>,
  );
  Object.defineProperty(view.container.firstElementChild, "clientWidth", { value: width });
  fireEvent(window, new Event("resize"));
}

function gatewayReads(snapshot: () => SessionProcess[] | Promise<SessionProcess[]>, output = () => "") {
  const fetch = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === processPath) return Response.json({ processes: await snapshot() });
    if (url === outputPath) {
      return Response.json({ process_id: "proc/7", output: output(), truncated: false, state: "running" });
    }
    if (url.includes("/webui-thread?")) {
      return Response.json({ schemaVersion: 3, active_turn_id: null, has_pending_tool_calls: false, messages: [] });
    }
    if (url.endsWith("/automations")) return Response.json({ jobs: [] });
    return new Response(null, { status: 404 });
  });
  vi.stubGlobal("fetch", fetch);
  return fetch;
}

function expectAuthenticatedRead(fetch: ReturnType<typeof gatewayReads>, path: string) {
  expect(fetch).toHaveBeenCalledWith(path, expect.objectContaining({
    headers: { Authorization: "Bearer test-token" },
  }));
}

describe("session processes", () => {
  let client: KohakuClient;
  let sockets: ProcessSocket[];

  beforeEach(() => {
    ({ client, sockets } = gateway());
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(now);
    client.connect();
    sockets[0].open();
  });

  afterEach(() => {
    cleanup();
    client.close();
    if (visibilityDescriptor) Object.defineProperty(document, "visibilityState", visibilityDescriptor);
    else Reflect.deleteProperty(document, "visibilityState");
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("upserts live shell and continuation updates for the attached chat", async () => {
    gatewayReads(() => []);
    renderChat(client, 320);
    await act(async () => sockets[0].attach());
    act(() => {
      sockets[0].process(runningProcess({ summary: "Other chat" }), "other-chat");
      sockets[0].process(runningProcess());
    });

    const titleEl = within(screen.getByTestId("thread-header")).getByText("Build chat");
    const strip = screen.getByTestId("session-process-strip");
    const pillEl = within(strip).getByRole("button", { name: livePill });
    expect(within(strip).getByTestId("session-process-chip")).toHaveTextContent("Build package");
    expect(titleEl.compareDocumentPosition(pillEl) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    fireEvent.click(pillEl);
    const dialog = within(screen.getByRole("dialog", { name: "Session" }));
    expect(dialog.getByText("Build package")).toBeVisible();
    expect(dialog.queryByText("Other chat")).not.toBeInTheDocument();

    act(() => {
      sockets[0].process(exitedProcess({ process_id: "proc-8", summary: "Notify chat", continuation_state: "ready" }));
      sockets[0].process(exitedProcess());
    });
    expect(dialog.getByText("Exited 0")).toBeVisible();
    expect(dialog.getByText("Resuming…")).toBeVisible();
    expect(dialog.getAllByRole("listitem")).toHaveLength(2);
    expect(within(screen.getByTestId("session-process-strip")).getByRole("button", { name: livePill, hidden: true }))
      .toHaveAttribute("aria-label", "Processes · Resuming…");

    act(() => sockets[0].process(exitedProcess({ process_id: "proc-8", summary: "Notify chat" })));
    expect(within(screen.queryByTestId("session-process-strip") ?? document.body).queryByRole("button", { name: livePill, hidden: true }))
      .not.toBeInTheDocument();
  });

  it("keeps a failed shell in the strip until it is opened and drops old successes", async () => {
    gatewayReads(() => []);
    renderChat(client, 320);
    await act(async () => sockets[0].attach());
    const ended = Date.now() - 60_000;
    act(() => {
      sockets[0].process(exitedProcess({ process_id: "ok-1", summary: "Lint", ended_at_ms: ended }));
      sockets[0].process(exitedProcess({
        process_id: "bad-1", summary: "Tests", state: "exited", exit_code: 2, ended_at_ms: ended,
      }));
    });

    const strip = screen.getByTestId("session-process-strip");
    const chips = within(strip).getAllByTestId("session-process-chip");
    expect(chips).toHaveLength(1);
    expect(chips[0]).toHaveTextContent("Tests");
    expect(chips[0]).toHaveTextContent("Failed (2)");
    expect(chips[0]).toHaveAttribute("data-state", "failed");

    fireEvent.click(chips[0]);
    expect(screen.queryByTestId("session-process-strip")).not.toBeInTheDocument();
  });

  it("reconciles on attach, reconnect, visibility restore and focus", async () => {
    let snapshot = [runningProcess()];
    const fetch = gatewayReads(() => snapshot);
    renderChat(client, 320);
    await act(async () => sockets[0].attach());
    expectAuthenticatedRead(fetch, processPath);
    fireEvent.click(screen.getByRole("button", { name: livePill }));
    const dialog = within(screen.getByRole("dialog", { name: "Session" }));
    expect(dialog.getByText("Running")).toBeVisible();

    await act(async () => {
      sockets[0].close();
      snapshot = [exitedProcess({ ended_at_ms: now + 5_000 })];
      await client.retry();
      sockets[1].open();
      sockets[1].attach();
    });
    expect(dialog.getByText("Exited 0")).toBeVisible();
    expect(dialog.getByText("10s")).toBeVisible();

    Object.defineProperty(document, "visibilityState", { configurable: true, value: "hidden" });
    fireEvent(document, new Event("visibilitychange"));
    snapshot = [exitedProcess({ state: "timed_out" })];
    Object.defineProperty(document, "visibilityState", { configurable: true, value: "visible" });
    fireEvent(document, new Event("visibilitychange"));
    expect(await dialog.findByText("Timed out")).toBeVisible();

    snapshot = [exitedProcess({ state: "terminated", continuation_state: "cancelled" })];
    fireEvent(window, new Event("focus"));
    expect(await dialog.findByText("Stopped")).toBeVisible();
  });

  it("keeps a live update that arrives during a snapshot read", async () => {
    let finishSnapshot!: (processes: SessionProcess[]) => void;
    const delayedSnapshot = new Promise<SessionProcess[]>((resolve) => { finishSnapshot = resolve; });
    gatewayReads(() => delayedSnapshot);
    renderChat(client, 320);
    act(() => {
      sockets[0].attach();
      sockets[0].process(runningProcess());
    });
    fireEvent.click(screen.getByRole("button", { name: livePill }));
    const dialog = within(screen.getByRole("dialog", { name: "Session" }));

    await act(async () => {
      sockets[0].process(exitedProcess());
      finishSnapshot([runningProcess()]);
    });
    expect(dialog.getByText("Exited 0")).toBeVisible();
  });

  it("shows the running summary and elapsed time in the summary card and docked inspector", async () => {
    gatewayReads(() => [runningProcess()]);
    renderChat(client, 2_000);
    await act(async () => sockets[0].attach());
    const card = within(screen.getByTestId("session-summary-card"));
    expect(card.getByText("Build package")).toBeVisible();
    expect(card.getByText("Running")).toBeVisible();
    expect(card.getByText("Resumes on exit")).toBeVisible();
    expect(card.getByText("5s")).toBeVisible();

    const titleEl = within(screen.getByTestId("thread-header")).getByText("Build chat");
    const strip = screen.getByTestId("session-process-strip");
    const pillEl = within(strip).getByRole("button", { name: livePill });
    expect(within(strip).getByTestId("session-process-chip")).toHaveTextContent("Build package");
    expect(titleEl.compareDocumentPosition(pillEl) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    fireEvent.click(pillEl);
    const tab = screen.getByRole("tab", { name: "Processes" });
    expect(tab).toHaveAttribute("aria-selected", "true");
    const panel = within(screen.getByRole("tabpanel", { name: "Processes" }));
    expect(panel.getByText("Build package")).toBeVisible();
    expect(panel.queryByText("npm run build")).not.toBeInTheDocument();
    vi.setSystemTime(now + 3_000);
    expect(await panel.findByText("8s", {}, { timeout: 2_000 })).toBeVisible();
  });

  it("pulls and refreshes output and stops one shell from the full-screen sheet at 320px", async () => {
    const summary = "Build-package-".repeat(30);
    let output = "build output\nartifact ready\n";
    const fetch = gatewayReads(() => [runningProcess({
      summary, command: "command".repeat(70), cwd: "/" + "directory".repeat(50),
    })], () => output);
    renderChat(client, 320);
    await act(async () => sockets[0].attach());
    fireEvent.click(screen.getByRole("button", { name: livePill }));
    const sheet = screen.getByRole("dialog", { name: "Session" });
    expect(sheet).toHaveClass("fixed", "inset-0");
    const dialog = within(sheet);
    expect(dialog.getByText(summary)).toBeVisible();
    expect(dialog.getByRole("button", { name: "Stop" })).toBeEnabled();
    expect(fetch.mock.calls.some(([url]) => url === outputPath)).toBe(false);

    // A row opens that process's own terminal view; the sheet gets a way back to the list.
    fireEvent.click(dialog.getByRole("button", { name: "Open output for " + summary }));
    const terminalSheet = screen.getByRole("dialog", { name: summary });
    const terminal = within(terminalSheet);
    expect(await terminal.findByText(/artifact ready/)).toBeVisible();
    expect(terminal.getByRole("button", { name: "All processes" })).toBeVisible();
    expectAuthenticatedRead(fetch, outputPath);
    output = "refreshed output";
    fireEvent.click(terminal.getByRole("button", { name: "Refresh output" }));
    expect(await terminal.findByText(output)).toBeVisible();
    expect(fetch.mock.calls.filter(([url]) => url === outputPath)).toHaveLength(2);

    fireEvent.click(terminal.getByRole("button", { name: "Stop" }));
    expect(terminal.getByRole("button", { name: "Stopping…" })).toBeDisabled();
    const request = sockets[0].sent.find(({ action }) => action === "process.terminate");
    expect(request).toEqual({
      type: "webui_request",
      request_id: expect.any(String),
      action: "process.terminate",
      payload: { chat_id: chatId, process_id: "proc/7" },
    });
    await act(async () => sockets[0].receive({
      event: "webui_response",
      request_id: request?.request_id,
      ok: true,
      result: { process: exitedProcess({ summary, state: "terminated", continuation_state: "cancelled" }) },
    }));
    expect(terminal.getByText("Stopped")).toBeVisible();
    await waitFor(() => expect(terminal.queryByRole("button", { name: "Stop" })).not.toBeInTheDocument());

    fireEvent.click(terminal.getByRole("button", { name: "All processes" }));
    expect(within(await screen.findByRole("dialog", { name: "Session" })).getByText(summary)).toBeVisible();
  });

  it("previews completed processes and keeps full history in the inspector", async () => {
    gatewayReads(() => [
      exitedProcess({
        process_id: "proc/7",
        summary: "Monitor benchmark",
        cwd: "/home/user/very-long-workspace-path",
        started_at_ms: now - 120_000,
        ended_at_ms: now,
        notify_on_exit: true,
      }),
      exitedProcess({
        process_id: "proc/8",
        summary: "Apply template",
        cwd: "/home/user/very-long-workspace-path",
        started_at_ms: now - 60_000,
        ended_at_ms: now - 59_000,
        exit_code: 1,
        notify_on_exit: true,
      }),
    ], () => "benchmark complete");
    renderChat(client, 2_000);
    await act(async () => sockets[0].attach());

    const card = within(screen.getByTestId("session-summary-card"));
    const header = card.getByRole("button", { name: "Processes (2)" });
    expect(header).toHaveTextContent("1 failed");
    expect(card.getByText("Monitor benchmark")).toBeVisible();
    expect(card.getByText("Apply template")).toBeVisible();
    expect(card.queryByText("/home/user/very-long-workspace-path")).not.toBeInTheDocument();
    expect(card.queryByText("Resumes on exit")).not.toBeInTheDocument();
    expect(card.queryByRole("button", { name: "Output" })).not.toBeInTheDocument();

    fireEvent.click(header);
    expect(card.queryByText("Monitor benchmark")).toBeNull();
    fireEvent.click(header);
    fireEvent.click(card.getByRole("button", { name: "View all processes" }));
    const panel = within(screen.getByRole("tabpanel", { name: "Processes" }));
    expect(panel.getByText("1 failed · 1 completed")).toBeVisible();
    expect(panel.getByText("Monitor benchmark")).toBeVisible();
    expect(panel.getByText("Apply template")).toBeVisible();
    expect(panel.getByText("Failed (1)")).toBeVisible();
    expect(panel.queryByText("Resumes on exit")).not.toBeInTheDocument();
    expect(panel.queryByText("/home/user/very-long-workspace-path")).not.toBeInTheDocument();

    expect(panel.queryByRole("button", { name: "Output" })).not.toBeInTheDocument();
    fireEvent.click(panel.getByRole("button", { name: "Open output for Monitor benchmark" }));
    const terminal = within(screen.getByRole("tabpanel", { name: "Monitor benchmark" }));
    expect(await terminal.findByText(/benchmark complete/)).toBeVisible();
    expect(terminal.getByText("/home/user/very-long-workspace-path")).toBeVisible();
    expect(terminal.getByText("$ npm run build")).toBeVisible();
    expect(terminal.getByTestId("process-terminal-exit-code")).toHaveTextContent("Exit code 0");
    expect(terminal.getByTestId("process-terminal-duration")).toHaveTextContent("2m");
  });

  it("shows active processes first in the summary card, and auto-expands output when clicked", async () => {
    let outputText = "server listening on :8765";
    gatewayReads(() => [
      exitedProcess({
        process_id: "proc/finished",
        summary: "Older finished job",
        started_at_ms: now - 1_000,
        ended_at_ms: now,
      }),
      runningProcess({
        process_id: "proc/7",
        summary: "Long running server",
        command: "bun run dev --port 8765",
        cwd: "/repo/server",
        started_at_ms: now - 20_000,
        notify_on_exit: false,
      }),
    ], () => outputText);
    renderChat(client, 2_000);
    await act(async () => sockets[0].attach());

    const card = within(screen.getByTestId("session-summary-card"));
    expect(card.getByRole("button", { name: "Processes (2)" })).toHaveTextContent("1 running");
    expect(card.getByText("Long running server")).toBeVisible();
    expect(card.queryByText("Resumes on exit")).not.toBeInTheDocument();
    expect(card.getByText("Older finished job")).toBeVisible();
    expect(card.queryByText("/repo/server")).not.toBeInTheDocument();
    expect(card.queryByRole("button", { name: "Output" })).not.toBeInTheDocument();

    fireEvent.click(card.getByRole("button", { name: /Long running server/ }));
    const panel = within(screen.getByRole("tabpanel", { name: "Long running server" }));
    expect(await panel.findByText(/server listening on :8765/)).toBeVisible();
    expect(panel.getByText("$ bun run dev --port 8765")).toBeVisible();
    expect(panel.getByText("/repo/server")).toBeVisible();

    // The Processes tab lists the running job first and its rows open the same tab.
    fireEvent.click(screen.getByRole("button", { name: "View all processes" }));
    const list = within(screen.getByRole("tabpanel", { name: "Processes" }));
    const rows = list.getAllByRole("listitem");
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent("Long running server");
    expect(rows[1]).toHaveTextContent("Older finished job");
    fireEvent.click(within(rows[0]).getByRole("button", { name: "Open output for Long running server" }));
    expect(screen.getByRole("tabpanel", { name: "Long running server" })).toBeVisible();
    expect(screen.getAllByRole("tab", { name: "Long running server" })).toHaveLength(1);

    // When the process exits while its terminal is open, the output refreshes automatically.
    outputText = "server listening on :8765\nshutting down cleanly";
    act(() => {
      sockets[0].process(exitedProcess({
        process_id: "proc/7",
        summary: "Long running server",
        command: "bun run dev --port 8765",
        cwd: "/repo/server",
        started_at_ms: now - 20_000,
        ended_at_ms: now,
        notify_on_exit: false,
      }));
    });
    expect(await panel.findByText(/shutting down cleanly/)).toBeVisible();
    expect(panel.getByTestId("process-terminal-status")).toHaveTextContent("Exited 0");
  });
});
