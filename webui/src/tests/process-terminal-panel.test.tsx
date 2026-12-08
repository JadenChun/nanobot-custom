import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ProcessTerminalPanel } from "@/components/thread/process/ProcessTerminalPanel";
import type { SessionProcessControls } from "@/components/thread/SessionProcessList";
import { LIVE_OUTPUT_POLL_MS, PROCESS_OUTPUT_TAIL_CHARS } from "@/hooks/useProcessOutput";
import { setAppLanguage } from "@/i18n";
import type { SessionProcess, SessionProcessOutput } from "@/lib/types";

const ESC = String.fromCharCode(27);
const NOW = 1_800_000_000_000;

function makeProcess(overrides: Partial<SessionProcess> = {}): SessionProcess {
  return {
    process_id: "proc-1",
    session_key: "websocket:chat",
    command: "npm run build",
    summary: "Build package",
    cwd: "/repo",
    state: "running",
    started_at_ms: NOW - 65_000,
    ended_at_ms: null,
    exit_code: null,
    notify_on_exit: false,
    continuation_state: null,
    continuation_reason: null,
    has_output: true,
    ...overrides,
  };
}

interface Harness {
  controls: SessionProcessControls;
  readOutput: ReturnType<typeof vi.fn>;
  stop: ReturnType<typeof vi.fn>;
  setOutput: (output: string, truncated?: boolean) => void;
  signals: AbortSignal[];
}

function makeControls(initial = "line 1\n"): Harness {
  let output = initial;
  let truncated = false;
  const signals: AbortSignal[] = [];
  const readOutput = vi.fn(async (processId: string, signal: AbortSignal): Promise<SessionProcessOutput> => {
    signals.push(signal);
    return { process_id: processId, output, truncated, state: "running" };
  });
  const stop = vi.fn(async () => {});
  return {
    controls: {
      processes: [],
      loadFailed: false,
      readOutput,
      stop,
      stopStatus: undefined,
      canStop: true,
    } as SessionProcessControls,
    readOutput,
    stop,
    signals,
    setOutput: (next, nextTruncated = false) => { output = next; truncated = nextTruncated; },
  };
}

function setScrollMetrics(element: HTMLElement, metrics: { scrollHeight: number; clientHeight: number; scrollTop: number }) {
  Object.defineProperty(element, "scrollHeight", { configurable: true, value: metrics.scrollHeight });
  Object.defineProperty(element, "clientHeight", { configurable: true, value: metrics.clientHeight });
  Object.defineProperty(element, "scrollTop", { configurable: true, writable: true, value: metrics.scrollTop });
}

const flush = async (ms = 0) => { await act(async () => { await vi.advanceTimersByTimeAsync(ms); }); };

describe("ProcessTerminalPanel", () => {
  beforeEach(async () => {
    await setAppLanguage("en");
    vi.useFakeTimers();
    vi.setSystemTime(NOW);
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  const renderPanel = (
    harness: Harness,
    process: SessionProcess | null = makeProcess(),
    extra: Partial<React.ComponentProps<typeof ProcessTerminalPanel>> = {},
  ) => render(
    <ProcessTerminalPanel
      processId="proc-1"
      process={process ?? undefined}
      controls={harness.controls}
      active
      {...extra}
    />,
  );

  it("reads the largest tail the gateway allows and streams new output while running", async () => {
    const harness = makeControls("first\n");
    renderPanel(harness);
    await flush();

    expect(harness.readOutput).toHaveBeenCalledWith("proc-1", expect.any(AbortSignal), PROCESS_OUTPUT_TAIL_CHARS);
    expect(PROCESS_OUTPUT_TAIL_CHARS).toBe(50_000);
    expect(screen.getByTestId("process-terminal-output")).toHaveTextContent("first");

    harness.setOutput("first\nsecond\n");
    await flush(LIVE_OUTPUT_POLL_MS);
    expect(screen.getByTestId("process-terminal-output")).toHaveTextContent("second");
    expect(harness.readOutput.mock.calls.length).toBeGreaterThanOrEqual(2);
  });

  it("follows the tail, pauses when scrolled up, and resumes from Jump to latest", async () => {
    const harness = makeControls("one\n");
    renderPanel(harness);
    await flush();
    const scroller = screen.getByTestId("process-terminal-output");
    setScrollMetrics(scroller, { scrollHeight: 1000, clientHeight: 200, scrollTop: 800 });
    expect(screen.queryByTestId("process-terminal-jump")).not.toBeInTheDocument();

    // New output while pinned moves to the end.
    harness.setOutput("one\ntwo\n");
    setScrollMetrics(scroller, { scrollHeight: 1200, clientHeight: 200, scrollTop: 800 });
    await flush(LIVE_OUTPUT_POLL_MS);
    expect(scroller.scrollTop).toBe(1200);

    // Scrolling up pauses following and offers a way back.
    scroller.scrollTop = 100;
    fireEvent.scroll(scroller);
    const jump = screen.getByRole("button", { name: "Jump to latest" });
    harness.setOutput("one\ntwo\nthree\n");
    setScrollMetrics(scroller, { scrollHeight: 1400, clientHeight: 200, scrollTop: 100 });
    await flush(LIVE_OUTPUT_POLL_MS);
    expect(scroller).toHaveTextContent("three");
    expect(scroller.scrollTop).toBe(100);

    fireEvent.click(jump);
    expect(scroller.scrollTop).toBe(1400);
    expect(screen.queryByRole("button", { name: "Jump to latest" })).not.toBeInTheDocument();
  });

  it("stops the process from the header and shows the new status when it is updated", async () => {
    const harness = makeControls();
    const { rerender } = renderPanel(harness);
    await flush();
    expect(screen.getByTestId("process-terminal-status")).toHaveTextContent("Running");

    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    expect(harness.stop).toHaveBeenCalledWith("proc-1");

    rerender(
      <ProcessTerminalPanel
        processId="proc-1"
        process={makeProcess({ state: "terminated", ended_at_ms: NOW })}
        controls={harness.controls}
        active
      />,
    );
    await flush();
    expect(screen.getByTestId("process-terminal-status")).toHaveTextContent("Stopped");
    expect(screen.queryByRole("button", { name: "Stop" })).not.toBeInTheDocument();
  });

  it("shows the exit code and total duration for a finished process, and its failure state", async () => {
    const harness = makeControls("boom\n");
    renderPanel(harness, makeProcess({ state: "exited", exit_code: 2, ended_at_ms: NOW - 5_000 }));
    await flush();

    expect(screen.getByTestId("process-terminal-exit-code")).toHaveTextContent("Exit code 2");
    expect(screen.getByTestId("process-terminal-duration")).toHaveTextContent("1m");
    expect(screen.getByTestId("process-terminal-status")).toHaveTextContent("Failed (2)");
    expect(screen.queryByRole("button", { name: "Stop" })).not.toBeInTheDocument();
    // A finished process is read once, never polled.
    const reads = harness.readOutput.mock.calls.length;
    await flush(LIVE_OUTPUT_POLL_MS * 3);
    expect(harness.readOutput.mock.calls.length).toBe(reads);
  });

  it("renders colours and strips escape sequences that are not colours", async () => {
    const raw = ESC + "[31mred" + ESC + "[0m plain" + ESC + "[2K" + ESC + "[?25l" + ESC + "]0;title" + String.fromCharCode(7) + "!";
    renderPanel(makeControls(raw));
    await flush();

    const output = screen.getByTestId("process-terminal-output");
    expect(output).toHaveTextContent("red plain!");
    expect(output.textContent).not.toContain(ESC);
    const red = within(output).getByText("red");
    expect(red).toHaveStyle({ color: "#cd3131" });
    expect(within(output).getByText(/plain/)).not.toHaveAttribute("style");
  });

  it("copies the output without escape sequences", async () => {
    const writeText = vi.fn(async () => {});
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } });
    renderPanel(makeControls(ESC + "[32mgreen" + ESC + "[0m text\n"));
    await flush();

    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Copy output" })); });
    expect(writeText).toHaveBeenCalledWith("green text\n");
    expect(screen.getByRole("button", { name: "Copied" })).toBeVisible();
    vi.unstubAllGlobals();
  });

  it("notes truncated output and an empty or failed read", async () => {
    const harness = makeControls("tail\n");
    harness.setOutput("tail\n", true);
    const { unmount } = renderPanel(harness);
    await flush();
    expect(screen.getByTestId("process-terminal-truncated")).toHaveTextContent("Showing the most recent output.");
    unmount();

    const empty = makeControls("");
    renderPanel(empty);
    await flush();
    expect(screen.getByText("No output yet.")).toBeVisible();
  });

  it("stops polling and aborts the in-flight read on unmount", async () => {
    const harness = makeControls();
    const { unmount } = renderPanel(harness);
    await flush(LIVE_OUTPUT_POLL_MS);
    const reads = harness.readOutput.mock.calls.length;
    expect(reads).toBeGreaterThanOrEqual(2);

    unmount();
    expect(harness.signals[harness.signals.length - 1].aborted).toBe(true);
    await flush(LIVE_OUTPUT_POLL_MS * 4);
    expect(harness.readOutput.mock.calls.length).toBe(reads);
  });

  it("does not poll while its tab is not on screen", async () => {
    const harness = makeControls();
    renderPanel(harness, makeProcess(), { active: false });
    await flush(LIVE_OUTPUT_POLL_MS * 3);
    expect(harness.readOutput).not.toHaveBeenCalled();
  });

  it("explains when the process is no longer listed and offers a way back", async () => {
    const harness = makeControls();
    const onBack = vi.fn();
    renderPanel(harness, null, { onBack });
    await flush();

    expect(screen.getByText("This process is no longer available.")).toBeVisible();
    expect(harness.readOutput).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "All processes" }));
    expect(onBack).toHaveBeenCalledTimes(1);
  });
});

