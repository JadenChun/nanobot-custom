import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { SessionChangesPanel } from "@/components/thread/changes/SessionChangesPanel";
import { SessionSummarySections } from "@/components/thread/summary/SessionSummarySections";
import { setAppLanguage } from "@/i18n";
import type {
  WorkspaceChangeDiff,
  WorkspaceChangeFile,
  WorkspaceChangeList,
  WorkspaceChangesResult,
} from "@/lib/api";
const api = vi.hoisted(() => ({
  fetchWorkspaceChanges: vi.fn(),
  fetchWorkspaceChangeDiff: vi.fn(),
}));

vi.mock("@/lib/api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/api")>()),
  fetchWorkspaceChanges: api.fetchWorkspaceChanges,
  fetchWorkspaceChangeDiff: api.fetchWorkspaceChangeDiff,
}));

const DIFF = {
  format: "unified",
  text: "--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n context line\n-old line\n+new line\n",
};

function file(path: string, overrides: Partial<WorkspaceChangeFile> = {}): WorkspaceChangeFile {
  return { path, status: "modified", added: 2, deleted: 1, binary: false, ...overrides };
}

function list(
  files: WorkspaceChangeFile[],
  overrides: Partial<WorkspaceChangeList> = {},
): WorkspaceChangeList {
  return {
    is_git: true,
    scope: "uncommitted",
    project_path: "/work/repo",
    repo_name: "repo",
    branch: "feature",
    head: "abc1234",
    upstream: null,
    base_ref: null,
    merge_base: null,
    base_candidates: ["main", "develop"],
    files,
    totals: {
      files: files.length,
      added: files.reduce((sum, item) => sum + item.added, 0),
      deleted: files.reduce((sum, item) => sum + item.deleted, 0),
    },
    truncated: false,
    ...overrides,
  };
}

function diffFor(path: string, status: WorkspaceChangeFile["status"] = "modified"): WorkspaceChangeDiff {
  return { path, status, binary: false, diff: DIFF };
}

/** Reports every observed element as already near the viewport (happy-dom never fires). */
class ImmediateIntersectionObserver {
  private readonly callback: IntersectionObserverCallback;
  constructor(callback: IntersectionObserverCallback) { this.callback = callback; }
  observe(target: Element) {
    this.callback(
      [{ isIntersecting: true, target } as IntersectionObserverEntry],
      this as unknown as IntersectionObserver,
    );
  }
  unobserve() {}
  disconnect() {}
  takeRecords() { return []; }
}

const EMPTY_SUMMARY = { files: [], added: 0, deleted: 0 };

function renderPanel(props: Partial<React.ComponentProps<typeof SessionChangesPanel>> = {}) {
  const onOpenFile = vi.fn();
  const utils = render(
    <SessionChangesPanel
      summary={EMPTY_SUMMARY}
      partial={false}
      onOpenFile={onOpenFile}
      workspaceSource={{ token: "tok", sessionKey: "websocket:chat-1", active: true, refreshKey: 0 }}
      {...props}
    />,
  );
  return { ...utils, onOpenFile };
}

function answerWith(results: Partial<Record<string, WorkspaceChangesResult>>) {
  api.fetchWorkspaceChanges.mockImplementation(async (_token, _key, options: { scope: string }) => {
    const result = results[options.scope];
    if (!result) throw new Error("no answer for " + options.scope);
    return result;
  });
}

describe("workspace changes in the Changes tab", () => {
  beforeEach(async () => {
    vi.stubGlobal("IntersectionObserver", ImmediateIntersectionObserver);
    window.localStorage.clear();
    api.fetchWorkspaceChanges.mockReset();
    api.fetchWorkspaceChangeDiff.mockReset();
    api.fetchWorkspaceChangeDiff.mockImplementation(async (_token, _key, options: { path: string }) =>
      diffFor(options.path));
    await setAppLanguage("en");
  });
  afterEach(() => {
    // Unmount before restoring mocks. A test can end with a list read already resolved
    // but its render not yet committed; vitest 2's restoreAllMocks turns the hoisted
    // API mocks into undefined-returning fns, so that late commit would call `.then`
    // on undefined inside React's commit and wedge React for the rest of the file.
    // Unmounting first aborts the in-flight reads and drops their results.
    cleanup();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it("offers no scope control for a folder that is not a git repository", async () => {
    answerWith({ uncommitted: { is_git: false, project_path: "/work/plain" } });
    renderPanel();
    await waitFor(() => expect(api.fetchWorkspaceChanges).toHaveBeenCalled());
    expect(screen.queryByTestId("changes-scope-uncommitted")).toBeNull();
    expect(screen.getByText("Edited files, subagents, and automations", { exact: false })).toBeTruthy();
  });

  it("offers no scope control when the read fails", async () => {
    api.fetchWorkspaceChanges.mockRejectedValue(new Error("owner_required"));
    renderPanel();
    await waitFor(() => expect(api.fetchWorkspaceChanges).toHaveBeenCalled());
    expect(screen.queryByTestId("changes-scope-uncommitted")).toBeNull();
  });

  it("does not read git without a session or while the tab is hidden", () => {
    renderPanel({ workspaceSource: { token: "tok", sessionKey: null, active: true } });
    renderPanel({ workspaceSource: { token: "tok", sessionKey: "websocket:c", active: false } });
    expect(api.fetchWorkspaceChanges).not.toHaveBeenCalled();
  });

  it("shows one selected Git diff at 600px and stacks the diffs below that width", async () => {
    let resize = () => {};
    vi.stubGlobal("ResizeObserver", class {
      constructor(callback: () => void) { resize = callback; }
      observe() {}
      disconnect() {}
    });
    const commits = ["latest", "earlier"].map((sha) => ({
      sha, subject: sha, author: "Example", date: "2026-01-01T00:00:00Z",
    }));
    api.fetchWorkspaceChanges.mockImplementation(async (_token, _key, { scope, base }) => {
      const files = base === "earlier" ? [file("c.txt")] : [file("a.txt"), file("b.txt")];
      return scope === "history" ? list(files, { scope, commits, base_ref: base ?? "latest" }) : list(files);
    });
    renderPanel();
    const panel = screen.getByTestId("session-changes-panel");
    const size = (width: number) => {
      Object.defineProperty(panel, "clientWidth", { configurable: true, value: width });
      act(() => resize());
    };
    const cards = () => screen.getAllByTestId("change-file-card").map((card) => card.getAttribute("aria-label"));
    size(600);
    const index = await screen.findByTestId("change-file-index");
    expect(cards()).toEqual(["a.txt"]);
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "b.txt" } });
    expect(within(index).queryByText("a.txt")).toBeNull();
    fireEvent.click(within(index).getByText("b.txt"));
    expect(cards()).toEqual(["b.txt"]);
    fireEvent.click(screen.getByRole("button", { name: "History" }));
    fireEvent.click(await screen.findByText("b.txt"));
    expect(cards()).toEqual(["b.txt"]);
    fireEvent.click(screen.getByText("earlier"));
    await screen.findByRole("region", { name: "c.txt" });
    expect(cards()).toEqual(["c.txt"]);
    fireEvent.click(screen.getByRole("button", { name: "Changes" }));
    size(599);
    await screen.findByRole("region", { name: "a.txt" });
    expect(cards()).toEqual(["a.txt", "b.txt"]);
  });

  it("defaults to uncommitted changes and offers history", async () => {
    answerWith({ uncommitted: list([file("a.txt")]) });
    renderPanel();
    const pending = await screen.findByRole("button", { name: "Changes" });
    expect(pending).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "History" })).toBeVisible();
    expect(screen.queryByText(/This chat|Branch vs base/)).toBeNull();
  });

  it("lists uncommitted files with status and loads each diff lazily", async () => {
    answerWith({
      uncommitted: list([file("a.txt"), file("new.txt", { status: "untracked", added: 3, deleted: 0 })]),
    });
    renderPanel();
    fireEvent.click(await screen.findByTestId("changes-scope-uncommitted"));

    const cards = await screen.findAllByTestId("change-file-card");
    expect(cards.map((card) => card.getAttribute("aria-label"))).toEqual(["a.txt", "new.txt"]);
    expect(cards.map((card) => within(card).getByTestId("change-file-status").textContent))
      .toEqual(["Modified", "Untracked"]);
    await waitFor(() => expect(api.fetchWorkspaceChangeDiff).toHaveBeenCalledTimes(2));
    expect(api.fetchWorkspaceChangeDiff).toHaveBeenCalledWith(
      "tok", "websocket:chat-1", { scope: "uncommitted", base: null, path: "a.txt" }, expect.anything(),
    );
    await waitFor(() => expect(within(cards[0]).getByText("new line")).toBeTruthy());
  });

  it("does not fetch the diff of a collapsed card", async () => {
    answerWith({ uncommitted: list([file("a.txt")]) });
    renderPanel();
    const card = await screen.findByTestId("change-file-card");
    await waitFor(() => expect(api.fetchWorkspaceChangeDiff).toHaveBeenCalledTimes(1));
    fireEvent.click(within(card).getByRole("button", { name: /Collapse a\.txt/ }));
    api.fetchWorkspaceChangeDiff.mockClear();
    fireEvent.click(screen.getByLabelText("Refresh changes"));
    await waitFor(() => expect(api.fetchWorkspaceChanges).toHaveBeenCalledTimes(2));
    expect(api.fetchWorkspaceChangeDiff).not.toHaveBeenCalled();
  });

  it("switches between commit previews and pending edits", async () => {
    const commits = ["latest", "earlier"].map((sha) => ({
      sha, subject: sha, author: "Example", date: "2026-01-01T00:00:00Z",
    }));
    api.fetchWorkspaceChanges.mockImplementation(async (_token, _key, { scope, base }) =>
      scope === "history"
        ? list([file("a.txt")], { scope, commits, base_ref: base ?? "latest" })
        : list([file("a.txt")]));
    api.fetchWorkspaceChangeDiff.mockImplementation(async (_token, _key, { path, base }) => ({
      ...diffFor(path), diff: { ...DIFF, text: DIFF.text.replace("new line", base ?? "pending") },
    }));
    renderPanel();
    await waitFor(() => expect(screen.getByText("pending")).toBeVisible());
    fireEvent.click(screen.getByRole("button", { name: "History" }));
    await waitFor(() => expect(screen.getByText("latest", { selector: "span" })).toBeVisible());
    fireEvent.change(screen.getByRole("combobox", { name: "History" }), { target: { value: "earlier" } });
    await waitFor(() => expect(screen.getByText("earlier", { selector: "span" })).toBeVisible());
    fireEvent.click(screen.getByRole("button", { name: "Changes" }));
    await waitFor(() => expect(screen.getByText("pending")).toBeVisible());
  });

  it("explains an empty working tree", async () => {
    answerWith({ uncommitted: list([]) });
    renderPanel();
    expect((await screen.findByTestId("changes-workspace-empty")).textContent).toBe("No uncommitted changes.");
  });

  it("says when the list was capped", async () => {
    answerWith({ uncommitted: list([file("a.txt")], { truncated: true }) });
    renderPanel();
    expect((await screen.findByTestId("changes-workspace-truncated")).textContent)
      .toBe("Showing only 1 file.");
  });

  it("refreshes on the toolbar button and when a turn ends", async () => {
    answerWith({ uncommitted: list([file("a.txt")]) });
    const source = { token: "tok", sessionKey: "websocket:chat-1", active: true };
    const { rerender, onOpenFile } = renderPanel({ workspaceSource: { ...source, refreshKey: 0 } });
    await screen.findByTestId("change-file-card");
    expect(api.fetchWorkspaceChanges).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByLabelText("Refresh changes"));
    await waitFor(() => expect(api.fetchWorkspaceChanges).toHaveBeenCalledTimes(2));

    rerender(
      <SessionChangesPanel
        summary={EMPTY_SUMMARY}
        partial={false}
        onOpenFile={onOpenFile}
        workspaceSource={{ ...source, refreshKey: 1 }}
      />,
    );
    await waitFor(() => expect(api.fetchWorkspaceChanges).toHaveBeenCalledTimes(3));
  });

  it("refetches cached diffs after a refresh so an open card is never stale", async () => {
    answerWith({ uncommitted: list([file("a.txt")]) });
    renderPanel();
    await screen.findByTestId("change-file-card");
    await waitFor(() => expect(api.fetchWorkspaceChangeDiff).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByLabelText("Refresh changes"));
    await waitFor(() => expect(api.fetchWorkspaceChangeDiff).toHaveBeenCalledTimes(2));
  });

  it("refetches when the window regains focus, but not in a burst", async () => {
    answerWith({ uncommitted: list([file("a.txt")]) });
    const now = vi.spyOn(Date, "now");
    now.mockReturnValue(1_000_000);
    renderPanel();
    await screen.findByTestId("change-file-card");
    expect(api.fetchWorkspaceChanges).toHaveBeenCalledTimes(1);

    now.mockReturnValue(1_000_500);
    act(() => { window.dispatchEvent(new Event("focus")); });
    expect(api.fetchWorkspaceChanges).toHaveBeenCalledTimes(1);

    now.mockReturnValue(1_005_000);
    act(() => { window.dispatchEvent(new Event("focus")); });
    await waitFor(() => expect(api.fetchWorkspaceChanges).toHaveBeenCalledTimes(2));
  });

  it("shows an inline retry when the list cannot be read", async () => {
    answerWith({ uncommitted: list([file("a.txt")]) });
    renderPanel();
    fireEvent.click(await screen.findByTestId("changes-scope-uncommitted"));
    await screen.findByTestId("change-file-card");

    api.fetchWorkspaceChanges.mockReset();
    api.fetchWorkspaceChanges.mockRejectedValueOnce(new Error("boom"));
    fireEvent.click(screen.getByTestId("changes-scope-history"));
    const failed = await screen.findByTestId("changes-workspace-error");
    answerWith({ history: list([file("b.txt")], { scope: "history" }) });
    fireEvent.click(within(failed).getByRole("button", { name: "Retry" }));
    expect((await screen.findByTestId("change-file-card")).getAttribute("aria-label")).toBe("b.txt");
  });

  it("shows an inline retry when one diff cannot be read", async () => {
    answerWith({ uncommitted: list([file("a.txt")]) });
    api.fetchWorkspaceChangeDiff.mockRejectedValueOnce(new Error("timeout"));
    renderPanel();
    const failed = await screen.findByTestId("change-file-diff-error");
    expect(failed.textContent).toContain("Couldn’t load this diff.");
    fireEvent.click(within(failed).getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("new line")).toBeTruthy();
    expect(api.fetchWorkspaceChangeDiff).toHaveBeenCalledTimes(2);
  });

  it("opens a workspace file in the preview and hides it for deleted files", async () => {
    answerWith({
      uncommitted: list([file("a.txt"), file("gone.txt", { status: "deleted", added: 0, deleted: 3 })]),
    });
    const { onOpenFile } = renderPanel();
    const cards = await screen.findAllByTestId("change-file-card");
    fireEvent.click(within(cards[0]).getByTestId("change-file-open"));
    expect(onOpenFile).toHaveBeenCalledWith("a.txt");
    expect(within(cards[1]).queryByTestId("change-file-open")).toBeNull();
  });
});

describe("workspace row in the session summary", () => {
  beforeEach(async () => {
    window.localStorage.clear();
    api.fetchWorkspaceChanges.mockReset();
    vi.stubGlobal("fetch", vi.fn(async () => ({
      ok: true,
      headers: new Headers({ "content-type": "application/json" }),
      json: async () => ({ jobs: [] }),
    })));
    await setAppLanguage("en");
  });
  afterEach(() => {
    // Unmount before un-stubbing fetch so a late commit cannot reach the real one.
    cleanup();
    vi.unstubAllGlobals();
  });

  function renderSections(props: Partial<React.ComponentProps<typeof SessionSummarySections>> = {}) {
    const onOpenActivity = vi.fn();
    render(
      <SessionSummarySections
        sessionKey="websocket:chat-1"
        token="tok"
        active
        onOpenActivity={onOpenActivity}
        {...props}
      />,
    );
    return { onOpenActivity };
  }

  it("shows repo, branch and totals, and opens the uncommitted scope", async () => {
    answerWith({ uncommitted: list([file("a.txt"), file("b.txt", { added: 5, deleted: 0 })]) });
    const { onOpenActivity } = renderSections();
    const row = await screen.findByTestId("session-summary-workspace");
    expect(row.textContent).toContain("repo · feature");
    expect(row.textContent).toContain("+7");
    expect(row.textContent).toContain("1");
    expect(row.getAttribute("aria-label")).toBe("Workspace changes: repo on feature");
    fireEvent.click(row);
    expect(onOpenActivity).toHaveBeenCalledWith("changes");
    expect(screen.queryByTestId("session-summary-empty")).toBeNull();
  });

  it("shows only uncommitted totals and file previews in a Git workspace", async () => {
    answerWith({ uncommitted: list([file("a.txt")]) });
    const onRevealFileChange = vi.fn();
    const { onOpenActivity } = renderSections({
      onRevealFileChange,
      fileChanges: {
        files: [{
          key: "src/app.ts", path: "src/app.ts", previewPath: "src/app.ts",
          added: 4, deleted: 2, edits: [], removed: false, binary: false,
        }],
        added: 4,
        deleted: 2,
      },
    });
    const section = await screen.findByTestId("session-summary-changes");
    await within(section).findByTestId("session-summary-workspace");
    const heading = within(section).getByRole("button", { name: "repo · feature" });
    expect(heading).toHaveTextContent("+2");
    expect(section).not.toHaveTextContent("+4");
    expect(section).not.toHaveTextContent("app.ts");
    fireEvent.click(heading);
    expect(within(section).queryByText("a.txt")).toBeNull();
    fireEvent.click(heading);
    fireEvent.click(within(section).getByText("a.txt"));
    expect(onRevealFileChange).toHaveBeenCalledWith("a.txt");
    fireEvent.click(within(section).getByTestId("session-summary-workspace"));
    expect(onOpenActivity).toHaveBeenCalledWith("changes");
  });

  it("calls a repository without changes clean", async () => {
    answerWith({ uncommitted: list([]) });
    renderSections();
    expect((await screen.findByTestId("session-summary-workspace")).textContent).toContain("clean");
  });

  it("shows nothing for a non-git folder, a failed read or a non-gateway chat", async () => {
    answerWith({ uncommitted: { is_git: false, project_path: "/x" } });
    const first = renderSections();
    await waitFor(() => expect(api.fetchWorkspaceChanges).toHaveBeenCalled());
    expect(screen.queryByTestId("session-summary-workspace")).toBeNull();
    expect(first.onOpenActivity).not.toHaveBeenCalled();

    api.fetchWorkspaceChanges.mockClear();
    renderSections({ sessionKey: "telegram:42" });
    expect(api.fetchWorkspaceChanges).not.toHaveBeenCalled();
  });

  it("does not read git while the surface is closed", () => {
    renderSections({ active: false });
    expect(api.fetchWorkspaceChanges).not.toHaveBeenCalled();
  });

  it("re-reads the repository when a turn ends", async () => {
    answerWith({ uncommitted: list([file("a.txt")]) });
    const { rerender } = render(
      <SessionSummarySections
        sessionKey="websocket:chat-1" token="tok" active onOpenActivity={vi.fn()} workspaceRefreshKey={0}
      />,
    );
    await screen.findByTestId("session-summary-workspace");
    rerender(
      <SessionSummarySections
        sessionKey="websocket:chat-1" token="tok" active onOpenActivity={vi.fn()} workspaceRefreshKey={1}
      />,
    );
    await waitFor(() => expect(api.fetchWorkspaceChanges).toHaveBeenCalledTimes(2));
  });
});

