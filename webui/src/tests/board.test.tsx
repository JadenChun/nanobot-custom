import { ProjectsView } from "@/components/projects/ProjectsView";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BoardAlarmSync, BoardNotices, BoardSections, parseNoteBlocks, parseRepeat } from "@/components/board/Board";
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

describe("parseRepeat", () => {
  it.each([
    ["0 9 * * *", { minute: 0, hour: 9, days: "*" }],
    ["30 18 * * 1-5", { minute: 30, hour: 18, days: "1-5" }],
    ["5 7 * * 7", { minute: 5, hour: 7, days: "0" }],
    ["*/15 9 * * *", null],
    ["0 9 1 * *", null],
    ["0 24 * * *", null],
    ["", null],
  ])("reads %s", (expr, expected) => expect(parseRepeat(expr)).toEqual(expected));
});

describe("Board components", () => {
  const requestMutation = vi.fn();
  const fakeClient = { requestMutation } as unknown as KohakuClient;

  beforeEach(() => {
    readBoardSpy.mockReset();
    requestMutation.mockReset();
    window.history.replaceState(null, "", "#/projects");
  });

  afterEach(() => {
    cleanup();
    delete window.syncBoardAlarms;
  });

  function renderBoard(showProjects = true) {
    readBoardSpy.mockResolvedValue({ items: [], more: false });
    return render(
      <ClientProvider client={fakeClient} token="tok" board>
        <ProjectsView board showProjects={showProjects} overview={null} loading={false}
          isStale={false} onRefresh={vi.fn()} onOpenChat={vi.fn()} onBack={vi.fn()} />
      </ClientProvider>,
    );
  }

  it("shows one compact panel, supports keyboard selection and keeps note drafts", async () => {
    renderBoard();
    expect(screen.queryByRole("button", { name: "Back" })).toBeNull();
    const projects = screen.getByRole("tab", { name: "Projects", selected: true });
    fireEvent.keyDown(projects, { key: "ArrowLeft" });
    const notes = screen.getByRole("tab", { name: "Notes", selected: true });
    expect(document.activeElement).toBe(notes);
    expect(screen.getByRole("tabpanel").id).toBe(notes.getAttribute("aria-controls"));
    fireEvent.click(await screen.findByRole("button", { name: /Take a note/ }));
    fireEvent.change(screen.getByLabelText("Note title"), { target: { value: "Draft" } });
    requestMutation.mockResolvedValueOnce({ id: "saved", revision: 1, title: "Draft", body: "", pinned: false });
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    await screen.findByText("Draft");
    fireEvent.click(projects);
    expect(screen.queryByRole("button", { name: "Edit note" })).toBeNull();
    fireEvent.click(notes);
    expect(screen.getByText("Draft")).toBeTruthy();
  });

  it("follows links between Board tabs when Projects is disabled", async () => {
    window.history.replaceState(null, "", "#/projects?notes=n1");
    renderBoard(false);
    expect(screen.getAllByRole("tab")).toHaveLength(2);
    expect(screen.getByRole("tabpanel", { name: "Notes" })).toBeTruthy();
    window.history.replaceState(null, "", "#/projects?history=r1");
    fireEvent(window, new Event("hashchange"));
    expect(await screen.findByRole("tabpanel", { name: "Reminders" })).toBeTruthy();
    expect(await screen.findByRole("button", { name: "Upcoming" })).toBeTruthy();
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

    render(
      <ClientProvider client={fakeClient} token="tok" board>
        <BoardSections active />
      </ClientProvider>,
    );

    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    const titleInput = screen.getByLabelText("Note title");
    // Simulate another writer advancing the server note
    serverNote = { ...serverNote, revision: 2, body: "Updated elsewhere" };

    fireEvent.change(titleInput, { target: { value: "My edit" } });
    fireEvent.click(screen.getByRole("button", { name: "Done" }));

    // Conflict should immediately refresh notes and show saved version comparison
    expect(await screen.findByText(/Updated elsewhere/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Use saved version" })).toBeTruthy();

    // Accept saved version, then delete the note
    fireEvent.click(screen.getByRole("button", { name: "Use saved version" }));
    requestMutation.mockResolvedValueOnce({ id: "n-1", revision: 3, deleted: true });
    fireEvent.click(screen.getByRole("button", { name: "Edit note" }));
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
  });

  const note = { id: "n-1", revision: 1, title: "List", body: "Buy milk", pinned: false };
  function showBoard(items: Record<string, unknown[]>) {
    readBoardSpy.mockImplementation(async (_token: string, kind: string) => ({ items: items[kind] ?? [], more: false }));
    return render(
      <ClientProvider client={fakeClient} token="tok" board>
        <BoardSections active />
      </ClientProvider>,
    );
  }
  const sent = () => requestMutation.mock.calls.map((call) => call[1]);

  it("creates a note from the bar and drops one that was left empty", async () => {
    showBoard({});
    await screen.findByText("No notes");
    const bar = screen.getByRole("button", { name: "Take a note…" });
    fireEvent.click(bar);
    fireEvent.keyDown(screen.getByLabelText("Note text"), { key: "Escape" });
    expect(screen.queryByLabelText("Note text")).not.toBeInTheDocument();
    expect(requestMutation).not.toHaveBeenCalled();

    requestMutation.mockResolvedValueOnce({ ...note, title: "" });
    fireEvent.click(bar);
    fireEvent.change(screen.getByLabelText("Note text"), { target: { value: "Buy milk" } });
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    await waitFor(() => expect(sent()).toEqual([
      expect.objectContaining({ action: "note.create", title: "", body: "Buy milk" }),
    ]));
    expect(await screen.findByText("Buy milk")).toBeTruthy();
    expect(screen.queryByLabelText("Note text")).not.toBeInTheDocument();
  });

  it("creates a checklist and reopens it as editable items", async () => {
    showBoard({});
    await screen.findByText("No notes");
    fireEvent.click(screen.getByRole("button", { name: "New checklist" }));
    const first = screen.getByLabelText("List item 1");
    fireEvent.change(first, { target: { value: "Milk" } });
    fireEvent.keyDown(first, { key: "Enter" });
    await waitFor(() => expect(screen.getByLabelText("List item 2")).toHaveFocus());
    fireEvent.change(screen.getByLabelText("List item 2"), { target: { value: "Tea" } });
    fireEvent.click(screen.getByRole("checkbox", { name: "Milk" }));
    const body = "- [x] Milk\n- [ ] Tea";
    requestMutation.mockResolvedValueOnce({ ...note, title: "", body });
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    await waitFor(() => expect(sent()[0]).toMatchObject({ action: "note.create", body }));
    fireEvent.click(screen.getByRole("button", { name: "Edit note" }));
    expect(screen.getByLabelText("List item 1")).toHaveValue("Milk");
    expect(screen.getByRole("checkbox", { name: "Milk" })).toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: "Remove item 1" }));
    expect(screen.getByLabelText("List item 1")).toHaveValue("Tea");
  });

  it("opens a note for editing from its text and saves on Done", async () => {
    showBoard({ notes: [note] });
    fireEvent.click(await screen.findByText("Buy milk"));
    fireEvent.change(screen.getByLabelText("Note text"), { target: { value: "Buy oat milk" } });
    requestMutation.mockResolvedValueOnce({ ...note, revision: 2, body: "Buy oat milk" });
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    await waitFor(() => expect(sent()).toEqual([
      expect.objectContaining({ action: "note.update", id: "n-1", revision: 1, body: "Buy oat milk" }),
    ]));
    await waitFor(() => expect(screen.getByRole("button", { name: "Edit note" })).toHaveFocus());
  });

  it("deletes at once and restores the note with Undo", async () => {
    const items = { notes: [note] };
    showBoard(items);
    requestMutation.mockImplementationOnce(async () => { items.notes = []; return { id: "n-1", deleted: true }; });
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.click(screen.getByRole("button", { name: "Delete note" }));
    expect(await screen.findByText("Note deleted")).toBeTruthy();
    expect(screen.queryByText("Buy milk")).not.toBeInTheDocument();

    requestMutation.mockResolvedValueOnce({ ...note, id: "n-2" });
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    expect(await screen.findByText("Buy milk")).toBeTruthy();
    expect(sent()[1]).toMatchObject({ action: "note.create", title: "List", body: "Buy milk", pinned: false });
    expect(screen.queryByText("Note deleted")).not.toBeInTheDocument();
  });

  it("waits for a save in progress before deleting", async () => {
    showBoard({ notes: [note] });
    let finish: (value: unknown) => void = () => {};
    requestMutation.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByLabelText("Note text"), { target: { value: "Changed" } });
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    fireEvent.click(screen.getByRole("button", { name: "Edit note" }));
    fireEvent.click(screen.getByRole("button", { name: "Delete note" }));
    expect(sent().map((call) => call.action)).toEqual(["note.update"]);
    requestMutation.mockResolvedValueOnce({ id: "n-1", deleted: true });
    await act(async () => finish({ ...note, revision: 2, body: "Changed" }));
    await waitFor(() => expect(sent()[1]).toMatchObject({ action: "note.delete", id: "n-1", revision: 2 }));
  });

  it("keeps the draft after a failed save and does not retry on its own", async () => {
    showBoard({ notes: [note] });
    requestMutation.mockRejectedValue(new Error("Connection lost"));
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByLabelText("Note text"), { target: { value: "Changed" } });
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(await screen.findByText("Connection lost")).toBeTruthy();
    await new Promise((r) => setTimeout(r, 50));
    expect(requestMutation).toHaveBeenCalledOnce();
    expect(screen.getByText("Changed")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(requestMutation).toHaveBeenCalledTimes(2));
  });

  const reminder = (schedule: Record<string, unknown>) => ({
    id: "r-1", revision: 4, text: "Call printer", due: Date.now() + 86400000, state: "active", schedule: { tz: "UTC", ...schedule },
  });
  async function openReminder(schedule: Record<string, unknown>) {
    const view = showBoard({ reminders: [reminder(schedule)] });
    await screen.findByText("Call printer");
    view.container.querySelectorAll("details").forEach((details) => { details.open = true; });
  }

  it("reschedules one reminder, an interval and a weekly schedule without raw values", async () => {
    requestMutation.mockResolvedValue({});
    await openReminder({ kind: "at" });
    fireEvent.click(screen.getByRole("button", { name: "Reschedule" }));
    // Only the form's own Cancel shows here, so it cannot be mistaken for cancelling the reminder.
    expect(screen.getAllByRole("button", { name: /^Cancel/ })).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: "In 1 hour" }));
    await waitFor(() => expect(sent()[0]).toMatchObject({ action: "reminder.reschedule", id: "r-1", revision: 4, in_seconds: 3600 }));
    cleanup();

    await openReminder({ kind: "every", everyMs: 7200000 });
    fireEvent.click(screen.getByRole("button", { name: "Reschedule" }));
    const amount = screen.getByRole("spinbutton", { name: "Every" });
    expect(amount).toHaveValue(2);
    expect(screen.getByRole("option", { name: "hours" })).toHaveProperty("selected", true);
    fireEvent.change(amount, { target: { value: "3" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(sent()[1]).toMatchObject({ every_seconds: 10800, tz: "UTC" }));
    cleanup();

    await openReminder({ kind: "cron", expr: "0 9 * * 1" });
    fireEvent.click(screen.getByRole("button", { name: "Reschedule" }));
    expect(screen.getByRole("option", { name: "Every Monday" })).toHaveProperty("selected", true);
    fireEvent.change(screen.getByLabelText("Repeats"), { target: { value: "1-5" } });
    fireEvent.change(screen.getByLabelText("Time"), { target: { value: "08:30" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(sent()[2]).toMatchObject({ cron_expr: "30 8 * * 1-5", tz: "UTC" }));
  });

  it("leaves unusual schedules to Kohaku and asks before cancelling a series", async () => {
    requestMutation.mockResolvedValue({});
    await openReminder({ kind: "cron", expr: "*/15 9-17 * * *" });
    expect(screen.getByText("Custom schedule. Ask Kohaku to change it.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Reschedule" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Cancel series" }));
    const dialog = screen.getByRole("alertdialog");
    expect(requestMutation).not.toHaveBeenCalled();
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel series" }));
    await waitFor(() => expect(sent()).toEqual([expect.objectContaining({ action: "reminder.cancel", id: "r-1" })]));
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
