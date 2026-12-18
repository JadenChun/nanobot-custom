import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { processOutputPreview, type SessionProcessControls } from "@/components/thread/SessionProcessList";
import { SessionSummarySections } from "@/components/thread/summary/SessionSummarySections";
import { setAppLanguage } from "@/i18n";
import type { DelegatedChildPayload, SessionProcess } from "@/lib/types";

const sessionKey = "telegram:42";
const subagent: DelegatedChildPayload = {
  child_id: "sub-1", child_session_key: "delegated:sub-1", profile: "worker",
  state: "completed", runtime_generation: 0, task_label: "Survey docs",
};

function process(overrides: Partial<SessionProcess> = {}): SessionProcess {
  return {
    process_id: "proc-1",
    session_key: sessionKey,
    command: "npm run build",
    summary: "Build package",
    cwd: "/repo",
    state: "running",
    started_at_ms: Date.now() - 5_000,
    ended_at_ms: null,
    exit_code: null,
    notify_on_exit: false,
    continuation_state: null,
    continuation_reason: null,
    has_output: true,
    ...overrides,
  };
}

function controls(processes: SessionProcess[], output: string): SessionProcessControls {
  return {
    processes,
    loadFailed: false,
    canStop: true,
    stop: vi.fn(async () => {}),
    stopStatus: new Map(),
    readOutput: vi.fn(async (id: string) => ({
      process_id: id, output, truncated: false, state: "running" as const,
    })),
  };
}

describe("process output preview", () => {
  it("keeps the last non-blank plain-text lines", () => {
    const raw = "one\n\x1b[32mtwo\x1b[0m\n\n  \nthree\r\nfour   \n";
    expect(processOutputPreview(raw)).toEqual(["two", "three", "four"]);
    expect(processOutputPreview("50%\r100%\ndone", 2)).toEqual(["100%", "done"]);
    expect(processOutputPreview("")).toEqual([]);
  });
});

describe("processes in the session summary", () => {
  beforeEach(async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({ jobs: [] })));
    await setAppLanguage("en");
  });
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  function renderSections(processControls: SessionProcessControls, active = true) {
    render(
      <SessionSummarySections
        sessionKey={sessionKey}
        token="tok"
        active={active}
        onOpenActivity={vi.fn()}
        onOpenProcess={vi.fn()}
        processes={processControls}
        subagents={{
          entries: [{ child: subagent, createdAt: 1000 }],
          statusAvailable: true,
          onOpenHistory: vi.fn(),
        }}
      />,
    );
  }

  it("previews a running process's latest output", async () => {
    const running = controls([process()], "compiling a\ncompiling b\ncompiling c\nbundling\n");
    renderSections(running);
    const preview = await screen.findByTestId("session-process-preview");
    expect(preview.textContent).toBe("compiling bcompiling cbundling");
    expect(running.readOutput).toHaveBeenCalledWith("proc-1", expect.any(AbortSignal), 2_000);
  });

  it.each(["running", "exited", "timed_out", "terminated", "unknown"] as const)(
    "keeps the summary sections in order when a process is %s",
    async (state) => {
      const path = "report.md";
      render(
        <SessionSummarySections
          sessionKey={sessionKey}
          token="tok"
          active
          onOpenActivity={vi.fn()}
          onRevealFileChange={vi.fn()}
          fileChanges={{
            files: [{ key: path, path, previewPath: path, added: 1, deleted: 0, edits: [], removed: false, binary: false }],
            added: 1, deleted: 0,
          }}
          artifacts={{
            total: 1, onOpenArtifact: vi.fn(),
            artifacts: [{
              id: "report", kind: "document", title: "Report", path, previewPath: path,
              mime: "text/markdown", turnId: "1", createdAt: 1, updatedAt: 1, source: "explicit",
            }],
          }}
          subagents={{
            entries: [{ child: subagent, createdAt: 1000 }],
            statusAvailable: true,
            onOpenHistory: vi.fn(),
          }}
          processes={controls([process({ state })], "")}
        />,
      );
      const headings = await screen.findAllByRole("heading");
      expect(headings.map((heading) => within(heading).getByRole("button").getAttribute("aria-label")))
        .toEqual(["Files changed (1)", "Artifacts", "Subagents", "Processes (1)"]);
    },
  );

  it("reads no output for finished processes or while the surface is closed", async () => {
    const finished = controls([process({ state: "exited", exit_code: 0, ended_at_ms: Date.now() })], "x");
    renderSections(finished);
    await waitFor(() => expect(screen.getByRole("button", { name: "Processes (1)" })).toBeVisible());
    expect(screen.queryByTestId("session-process-preview")).toBeNull();
    expect(finished.readOutput).not.toHaveBeenCalled();
    cleanup();

    const closed = controls([process()], "x");
    renderSections(closed, false);
    expect(closed.readOutput).not.toHaveBeenCalled();
  });
});
