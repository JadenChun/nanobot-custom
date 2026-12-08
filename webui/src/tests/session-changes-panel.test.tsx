import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AUTO_COLLAPSE_FILE_COUNT, SessionChangesPanel } from "@/components/thread/changes/SessionChangesPanel";
import type {
  SessionFileChange,
  SessionFileChangeSummary,
  SessionFileEdit,
} from "@/components/thread/session-file-changes";
import { setAppLanguage } from "@/i18n";

const DIFF = {
  format: "unified",
  text: "--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n context line\n-old line\n+new line\n",
};

function makeEdit(overrides: Partial<SessionFileEdit> = {}): SessionFileEdit {
  return {
    callId: "call-1",
    messageId: "m1",
    turnId: "t1",
    createdAt: 1,
    added: 1,
    deleted: 1,
    diff: DIFF,
    binary: false,
    removed: false,
    ...overrides,
  };
}

function makeFile(path: string, edits: SessionFileEdit[] = [makeEdit()], overrides: Partial<SessionFileChange> = {}): SessionFileChange {
  return {
    key: "/repo/" + path,
    path,
    previewPath: "/repo/" + path,
    added: edits.reduce((sum, edit) => sum + edit.added, 0),
    deleted: edits.reduce((sum, edit) => sum + edit.deleted, 0),
    edits,
    removed: false,
    binary: false,
    ...overrides,
  };
}

function makeSummary(files: SessionFileChange[]): SessionFileChangeSummary {
  return {
    files,
    added: files.reduce((sum, file) => sum + file.added, 0),
    deleted: files.reduce((sum, file) => sum + file.deleted, 0),
  };
}

function renderPanel(
  files: SessionFileChange[],
  props: Partial<React.ComponentProps<typeof SessionChangesPanel>> = {},
) {
  const onOpenFile = vi.fn();
  const utils = render(
    <SessionChangesPanel summary={makeSummary(files)} partial={false} onOpenFile={onOpenFile} {...props} />,
  );
  return { ...utils, onOpenFile };
}

/** Reports every observed element as already near the viewport. */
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

describe("SessionChangesPanel", () => {
  beforeEach(async () => {
    vi.stubGlobal("IntersectionObserver", ImmediateIntersectionObserver);
    await setAppLanguage("en");
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("renders a card per file and each edit's highlighted diff", () => {
    renderPanel([
      makeFile("src/app.ts", [
        makeEdit({ callId: "a" }),
        makeEdit({ callId: "b", diff: { format: "unified", text: "@@ -5 +5 @@\n-x\n+y\n" } }),
      ]),
      makeFile("README.md"),
    ]);

    expect(screen.getAllByTestId("change-file-card").map((card) => card.getAttribute("aria-label")))
      .toEqual(["src/app.ts", "README.md"]);
    const app = within(screen.getByRole("region", { name: "src/app.ts" }));
    expect(app.getByText("Edit 1 of 2")).toBeVisible();
    expect(app.getByText("Edit 2 of 2")).toBeVisible();
    expect(app.getAllByTestId("file-edit-diff")).toHaveLength(2);
    expect(app.getByText("new line")).toBeVisible();
    expect(screen.getByText("Files changed (2)")).toBeVisible();
  });

  it("labels binary, removed, truncated and diff-less edits instead of leaving them blank", () => {
    renderPanel([
      makeFile("logo.png", [makeEdit({ binary: true, diff: undefined, added: 0, deleted: 0 })], { binary: true }),
      makeFile("old.txt", [makeEdit({ removed: true, diff: undefined, added: 0, deleted: 4 })], { removed: true }),
      makeFile("big.ts", [makeEdit({ diff: { format: "unified", truncated: true } })]),
      makeFile("plain.ts", [makeEdit({ diff: undefined })]),
    ]);

    expect(screen.getByTestId("change-edit-binary")).toHaveTextContent("Binary file changed");
    expect(screen.getByTestId("change-edit-removed")).toHaveTextContent("File removed in this edit.");
    expect(screen.getByTestId("change-edit-truncated")).toHaveTextContent("Diff truncated");
    expect(screen.getAllByTestId("change-edit-no-diff")).toHaveLength(2);
  });

  it("offers Open file for existing files only", () => {
    const { onOpenFile } = renderPanel([
      makeFile("src/app.ts"),
      makeFile("old.txt", [makeEdit({ removed: true, diff: undefined })], { removed: true }),
    ]);

    const opens = screen.getAllByTestId("change-file-open");
    expect(opens).toHaveLength(1);
    fireEvent.click(opens[0]);
    expect(onOpenFile).toHaveBeenCalledWith("/repo/src/app.ts");
  });

  it("shows the loaded-history badge only for partial history", () => {
    const { rerender, onOpenFile } = renderPanel([makeFile("a.ts")], { partial: true });
    expect(screen.getByText("From loaded history only")).toBeVisible();
    rerender(<SessionChangesPanel summary={makeSummary([makeFile("a.ts")])} partial={false} onOpenFile={onOpenFile} />);
    expect(screen.queryByText("From loaded history only")).not.toBeInTheDocument();
  });

  it("filters cards by path and says so when nothing matches", () => {
    renderPanel([makeFile("src/app.ts"), makeFile("docs/guide.md")]);

    fireEvent.change(screen.getByRole("searchbox", { name: "Filter changed files" }), { target: { value: "GUIDE" } });
    expect(screen.getAllByTestId("change-file-card").map((card) => card.getAttribute("aria-label")))
      .toEqual(["docs/guide.md"]);

    fireEvent.change(screen.getByRole("searchbox", { name: "Filter changed files" }), { target: { value: "zzz" } });
    expect(screen.queryByTestId("change-file-card")).not.toBeInTheDocument();
    expect(screen.getByText("No files match “zzz”.")).toBeVisible();
  });

  it("collapses and expands individual cards and all cards at once", () => {
    renderPanel([makeFile("a.ts"), makeFile("b.ts")]);
    expect(screen.getAllByTestId("change-file-body")).toHaveLength(2);

    fireEvent.click(screen.getByRole("button", { name: "Collapse a.ts" }));
    expect(screen.getAllByTestId("change-file-body")).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Expand a.ts" })).toHaveAttribute("aria-expanded", "false");

    // One card is still open, so the toolbar offers to expand the rest first.
    fireEvent.click(screen.getByRole("button", { name: "Expand all" }));
    expect(screen.getAllByTestId("change-file-body")).toHaveLength(2);

    fireEvent.click(screen.getByRole("button", { name: "Collapse all" }));
    expect(screen.queryByTestId("change-file-body")).not.toBeInTheDocument();
  });

  it("shows Jump to turn only for edits whose turn can be reached", () => {
    const jump = vi.fn();
    renderPanel(
      [makeFile("a.ts", [makeEdit({ callId: "loaded", turnId: "t1" }), makeEdit({ callId: "gone", turnId: "t9" })])],
      { resolveJumpToTurn: (edit) => (edit.turnId === "t1" ? jump : null) },
    );

    const links = screen.getAllByTestId("change-edit-jump");
    expect(links).toHaveLength(1);
    fireEvent.click(links[0]);
    expect(jump).toHaveBeenCalledTimes(1);
  });

  describe("reveal", () => {
    beforeEach(() => {
      vi.spyOn(window, "requestAnimationFrame").mockImplementation((callback) => {
        callback(0);
        return 0;
      });
    });

    it("scrolls to and briefly highlights the requested card, then clears the highlight", () => {
      vi.useFakeTimers();
      const scrollIntoView = vi.fn();
      Element.prototype.scrollIntoView = scrollIntoView;
      const files = [makeFile("a.ts"), makeFile("b.ts")];
      const { rerender, onOpenFile } = renderPanel(files);

      rerender(
        <SessionChangesPanel
          summary={makeSummary(files)}
          partial={false}
          onOpenFile={onOpenFile}
          reveal={{ file: "/repo/b.ts", nonce: 1 }}
        />,
      );
      act(() => { vi.advanceTimersByTime(20); });

      const card = screen.getByRole("region", { name: "b.ts" });
      expect(card).toHaveAttribute("data-highlighted", "true");
      expect(screen.getByRole("region", { name: "a.ts" })).not.toHaveAttribute("data-highlighted");
      expect(scrollIntoView).toHaveBeenCalled();

      act(() => { vi.advanceTimersByTime(2000); });
      expect(card).not.toHaveAttribute("data-highlighted");
    });

    it("expands a collapsed card, clears a filter that hides it, and re-highlights on a new request", () => {
      vi.useFakeTimers();
      Element.prototype.scrollIntoView = vi.fn();
      const files = Array.from({ length: AUTO_COLLAPSE_FILE_COUNT + 1 }, (_, index) => makeFile("f" + index + ".ts"));
      const { rerender, onOpenFile } = renderPanel(files);
      // Large sessions start collapsed.
      expect(screen.queryByTestId("change-file-body")).not.toBeInTheDocument();

      fireEvent.change(screen.getByRole("searchbox", { name: "Filter changed files" }), { target: { value: "f1.ts" } });
      expect(screen.getAllByTestId("change-file-card").length).toBeLessThan(files.length);

      const reveal = (nonce: number) => (
        <SessionChangesPanel
          summary={makeSummary(files)}
          partial={false}
          onOpenFile={onOpenFile}
          reveal={{ file: "/repo/f30.ts", nonce }}
        />
      );
      rerender(reveal(1));
      act(() => { vi.advanceTimersByTime(20); });

      expect(screen.getAllByTestId("change-file-card")).toHaveLength(files.length);
      const card = screen.getByRole("region", { name: "f30.ts" });
      expect(within(card).getByTestId("change-file-body")).toBeInTheDocument();
      expect(card).toHaveAttribute("data-highlighted", "true");

      act(() => { vi.advanceTimersByTime(2000); });
      expect(card).not.toHaveAttribute("data-highlighted");
      rerender(reveal(2));
      act(() => { vi.advanceTimersByTime(20); });
      expect(screen.getByRole("region", { name: "f30.ts" })).toHaveAttribute("data-highlighted", "true");
    });

    it("jumps from the file index", () => {
      Element.prototype.scrollIntoView = vi.fn();
      renderPanel([makeFile("a.ts"), makeFile("b.ts")]);
      fireEvent.click(screen.getByRole("button", { name: "File index" }));
      const index = within(screen.getByTestId("change-file-index"));
      fireEvent.click(index.getByRole("button", { name: /b\.ts/ }));
      expect(screen.getByRole("region", { name: "b.ts" })).toHaveAttribute("data-highlighted", "true");
    });
  });

  describe("scale and laziness", () => {
    it("opens a 200-file, 3-edit-per-file fixture without rendering any collapsed body", () => {
      const files = Array.from({ length: 200 }, (_, index) => makeFile(
        "pkg/file" + index + ".ts",
        [
          makeEdit({ callId: index + "-1" }),
          makeEdit({ callId: index + "-2" }),
          makeEdit({ callId: index + "-3" }),
        ],
      ));
      renderPanel(files);

      expect(screen.getAllByTestId("change-file-card")).toHaveLength(200);
      expect(screen.queryByTestId("change-file-body")).not.toBeInTheDocument();
      expect(screen.queryByTestId("change-edit")).not.toBeInTheDocument();
      expect(screen.queryByTestId("file-edit-diff")).not.toBeInTheDocument();

      fireEvent.click(screen.getByRole("button", { name: "Expand pkg/file7.ts" }));
      const card = within(screen.getByRole("region", { name: "pkg/file7.ts" }));
      expect(card.getAllByTestId("change-edit")).toHaveLength(3);
      expect(screen.getAllByTestId("change-edit")).toHaveLength(3);
    });

    it("renders an expanded body only once it nears the viewport", () => {
      const callbacks: IntersectionObserverCallback[] = [];
      vi.stubGlobal("IntersectionObserver", class {
        constructor(callback: IntersectionObserverCallback) { callbacks.push(callback); }
        observe() {}
        unobserve() {}
        disconnect() {}
        takeRecords() { return []; }
      });
      renderPanel([makeFile("a.ts", [makeEdit(), makeEdit({ callId: "b" })])]);

      expect(screen.getByTestId("change-file-body")).toBeInTheDocument();
      expect(screen.queryByTestId("change-edit")).not.toBeInTheDocument();

      act(() => {
        callbacks.forEach((callback) => callback(
          [{ isIntersecting: true } as IntersectionObserverEntry],
          {} as IntersectionObserver,
        ));
      });
      expect(screen.getAllByTestId("change-edit")).toHaveLength(2);
    });
  });
});
