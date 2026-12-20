import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BoardAlarmSync, BoardNotices, BoardSections, parseNoteBlocks } from "@/components/board/Board";
import { ClientProvider } from "@/providers/ClientProvider";
import type { KohakuClient } from "@/lib/kohaku-client";

const readBoardSpy = vi.fn();
vi.mock("@/lib/api", () => ({
  readBoard: (...args: unknown[]) => readBoardSpy(...args),
}));

vi.mock("@/components/MarkdownText", () => ({
  MarkdownText: ({ children }: { children: string }) => (
    <div data-testid="md-block">{children}</div>
  ),
}));

describe("parseNoteBlocks", () => {
  it("keeps fenced code blocks intact and does not turn fenced checkboxes into tasks", () => {
    const body = [
      "Intro",
      "```md",
      "- [ ] not a real checkbox",
      "```",
      "- [ ] Buy milk",
      "- [x] Send **quote**",
      "Trailing paragraph",
    ].join("\n");
    const blocks = parseNoteBlocks(body);
    expect(blocks).toEqual([
      {
        kind: "markdown",
        startLine: 0,
        text: "Intro\n```md\n- [ ] not a real checkbox\n```",
      },
      { kind: "task", lineIndex: 4, checked: false, text: "Buy milk" },
      { kind: "task", lineIndex: 5, checked: true, text: "Send **quote**" },
      { kind: "markdown", startLine: 6, text: "Trailing paragraph" },
    ]);
  });
});

describe("Board components", () => {
  const requestMutation = vi.fn();
  const fakeClient = { requestMutation } as unknown as KohakuClient;

  beforeEach(() => {
    readBoardSpy.mockReset();
    requestMutation.mockReset();
    window.location.hash = "#/projects";
  });

  afterEach(() => {
    cleanup();
    delete window.syncBoardAlarms;
  });

  it("switches to history view when hash targets ?history=<id> and links completed notices to history", async () => {
    readBoardSpy.mockImplementation(async (_token: string, kind: string) => {
      if (kind === "notices") {
        return {
          items: [
            {
              id: "r-done",
              revision: 2,
              text: "Call printer",
              due: Date.now() - 1000,
              state: "done",
              schedule: { kind: "at", tz: "UTC" },
            },
          ],
          more: false,
        };
      }
      if (kind === "history") {
        return {
          items: [
            {
              id: "r-done",
              revision: 2,
              text: "Call printer",
              due: Date.now() - 1000,
              state: "done",
              schedule: { kind: "at", tz: "UTC" },
            },
          ],
          more: false,
        };
      }
      return { items: [], more: false };
    });

    const { unmount } = render(
      <ClientProvider client={fakeClient} token="tok" board>
        <BoardNotices session="websocket:chat-1" />
      </ClientProvider>,
    );

    const noticeLink = await screen.findByRole("link", { name: /Call printer · done/ });
    expect(noticeLink.getAttribute("href")).toBe("#/projects?history=r-done");
    unmount();

    window.location.hash = "#/projects?history=r-done";
    render(
      <ClientProvider client={fakeClient} token="tok" board>
        <BoardSections active />
      </ClientProvider>,
    );

    await waitFor(() => {
      expect(readBoardSpy).toHaveBeenCalledWith("tok", "history", 0, "");
    });
    expect(await screen.findByText("Call printer")).toBeTruthy();
  });

  it("triggers immediate note refresh on revision conflict and supports note deletion", async () => {
    let serverNote = {
      id: "n-1",
      revision: 1,
      title: "List",
      body: "Original",
      pinned: false,
    };
    readBoardSpy.mockImplementation(async (_token: string, kind: string) => {
      if (kind === "notes") return { items: [serverNote], more: false };
      return { items: [], more: false };
    });

    requestMutation.mockRejectedValueOnce(new Error("Revision conflict"));
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true);

    render(
      <ClientProvider client={fakeClient} token="tok" board>
        <BoardSections active />
      </ClientProvider>,
    );

    const titleInput = await screen.findByLabelText("Note title");
    // Simulate another writer advancing the server note
    serverNote = { ...serverNote, revision: 2, body: "Updated elsewhere" };

    fireEvent.change(titleInput, { target: { value: "My edit" } });
    fireEvent.blur(titleInput);

    // Conflict should immediately refresh notes and show saved version comparison
    expect(await screen.findByText(/Updated elsewhere/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Use saved version" })).toBeTruthy();

    // Accept saved version, then delete the note
    fireEvent.click(screen.getByRole("button", { name: "Use saved version" }));
    requestMutation.mockResolvedValueOnce({ id: "n-1", revision: 3, deleted: true });
    fireEvent.click(screen.getByRole("button", { name: "Delete note" }));

    await waitFor(() => {
      expect(requestMutation).toHaveBeenLastCalledWith(
        "board.change",
        expect.objectContaining({
          action: "note.delete",
          id: "n-1",
          revision: 2,
        }),
        20000,
        expect.any(String),
      );
    });
    confirmSpy.mockRestore();
  });

  it("ignores note board-change events in BoardAlarmSync", async () => {
    const syncSpy = vi.fn().mockResolvedValue(true);
    window.syncBoardAlarms = syncSpy;
    readBoardSpy.mockResolvedValue({ items: [], more: false });

    render(
      <ClientProvider client={fakeClient} token="tok" board>
        <BoardAlarmSync />
      </ClientProvider>,
    );

    await waitFor(() => expect(readBoardSpy).toHaveBeenCalledTimes(1));

    act(() => {
      window.dispatchEvent(new CustomEvent("board-change", { detail: { kind: "note" } }));
    });
    // Should not re-fetch alarms for note changes
    await new Promise((r) => setTimeout(r, 20));
    expect(readBoardSpy).toHaveBeenCalledTimes(1);

    act(() => {
      window.dispatchEvent(new CustomEvent("board-change", { detail: { kind: "reminder" } }));
    });
    await waitFor(() => expect(readBoardSpy).toHaveBeenCalledTimes(2));
  });
});
