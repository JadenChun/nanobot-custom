import { useState } from "react";
import { act, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { SessionActivityPanel } from "@/components/thread/SessionActivityPanel";
import { SessionSummaryCard } from "@/components/thread/summary/SessionSummaryCard";
import { ThreadComposer } from "@/components/thread/ThreadComposer";
import { useArtifactBrowser } from "@/hooks/useSessionArtifacts";
import { setAppLanguage } from "@/i18n";
import { formatArtifactReferencesMessage } from "@/lib/artifact-reference";
import type { SessionArtifact } from "@/lib/types";

function makeArtifact(overrides: Partial<SessionArtifact> = {}): SessionArtifact {
  return {
    id: "art-1",
    kind: "document",
    title: "Architecture Brief",
    path: "docs/brief.pdf",
    previewPath: "/repo/docs/brief.pdf",
    mime: "application/pdf",
    sizeBytes: 1024,
    url: null,
    turnId: "t1",
    createdAt: 1000,
    updatedAt: 2000,
    source: "inferred",
    ...overrides,
  };
}

describe("session artifacts", () => {
  beforeEach(async () => {
    await setAppLanguage("en");
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        headers: new Headers({ "content-type": "application/json" }),
        json: async () => ({ jobs: [] }),
      } as Response),
    );
  });

  it("formats single and multiple artifact references for outgoing prompts", () => {
    const plan = makeArtifact({ id: "a1", kind: "plan", title: "Migration Plan", path: "docs/plan.md" });
    const img = makeArtifact({ id: "a2", kind: "media", title: "hero.png", path: "media/hero.png" });

    expect(formatArtifactReferencesMessage("Update section 2", [plan])).toBe(
      "Referenced artifact:\n- Migration Plan: `docs/plan.md`\n\nUpdate section 2",
    );
    expect(formatArtifactReferencesMessage("Compare both", [plan, img])).toBe(
      "Referenced artifacts:\n- Migration Plan: `docs/plan.md`\n- `media/hero.png`\n\nCompare both",
    );
    expect(formatArtifactReferencesMessage("Plain message", [])).toBe("Plain message");
  });

  it("shows a media thumbnail strip and up to 3 plan or document rows in SessionSummaryCard", async () => {
    const user = userEvent.setup();
    const onOpenActivity = vi.fn();
    const onOpenArtifact = vi.fn();
    const onReferenceArtifact = vi.fn();
    const artifacts: SessionArtifact[] = [
      makeArtifact({ id: "a1", kind: "plan", title: "Auth Plan", path: "docs/plan.md" }),
      makeArtifact({ id: "a2", kind: "document", title: "Q4 Report", path: "exports/q4.pdf" }),
      makeArtifact({ id: "a3", kind: "media", title: "banner.png", path: "media/banner.png", mime: "image/png" }),
      makeArtifact({ id: "a4", kind: "document", title: "Older CSV", path: "exports/old.csv" }),
    ];

    render(
      <SessionSummaryCard
        sessionKey="websocket:chat-1"
        token="tok"
        active
        artifacts={{
          artifacts,
          total: 4,
          counts: { plan: 1, document: 2, media: 1 },
          onOpenArtifact,
          onReferenceArtifact,
        }}
        onOpenActivity={onOpenActivity}
      />,
    );

    const section = within(screen.getByRole("region", { name: "Artifacts (4)" }));
    // Media moves to the strip; the three document and plan rows follow.
    expect(section.getAllByRole("listitem")).toHaveLength(3);
    expect(section.getByText("Older CSV")).toBeVisible();
    expect(within(section.getByTestId("artifact-thumbnail-strip")).getByRole("button", { name: "Open banner.png" }))
      .toBeVisible();
    // Everything is on screen, so there is neither a "+N" chip nor a View all.
    expect(section.queryByRole("button", { name: /more media/ })).not.toBeInTheDocument();
    expect(section.queryByRole("button", { name: "View all artifacts" })).not.toBeInTheDocument();

    await user.click(section.getByRole("button", { name: "Open Auth Plan" }));
    expect(onOpenArtifact).toHaveBeenCalledWith(artifacts[0]);

    await user.click(section.getByRole("button", { name: "Reference Q4 Report in chat" }));
    expect(onReferenceArtifact).toHaveBeenCalledWith(artifacts[1]);

    await user.click(within(section.getByTestId("artifact-thumbnail-strip")).getByRole("button", { name: "Open banner.png" }));
    expect(onOpenArtifact).toHaveBeenLastCalledWith(artifacts[2]);
  });

  it("caps the strip at four thumbnails, counts the rest as +N, and opens the full list", async () => {
    const user = userEvent.setup();
    const onOpenActivity = vi.fn();
    const onFilterChange = vi.fn();
    const media = Array.from({ length: 6 }, (_, index) => makeArtifact({
      id: "m" + index,
      kind: "media",
      title: "shot-" + index + ".png",
      path: "media/shot-" + index + ".png",
      mime: "image/png",
    }));
    const docs = Array.from({ length: 4 }, (_, index) => makeArtifact({
      id: "d" + index, title: "Doc " + index, path: "docs/doc-" + index + ".md",
    }));

    render(
      <SessionSummaryCard
        sessionKey="websocket:chat-1"
        token="tok"
        active
        artifacts={{
          artifacts: [...media, ...docs],
          total: 10,
          onFilterChange,
          counts: { plan: 0, document: 4, media: 6 },
          onOpenArtifact: vi.fn(),
        }}
        onOpenActivity={onOpenActivity}
      />,
    );

    const section = within(screen.getByRole("region", { name: "Artifacts (10)" }));
    const strip = within(section.getByTestId("artifact-thumbnail-strip"));
    expect(strip.getAllByRole("button", { name: /^Open shot-/ })).toHaveLength(4);
    expect(section.getAllByRole("listitem")).toHaveLength(3);
    await user.click(strip.getByRole("button", { name: "View 2 more media items" }));
    expect(onOpenActivity).toHaveBeenCalledWith("artifacts");
    expect(onFilterChange).toHaveBeenLastCalledWith("media");
    await user.click(section.getByRole("button", { name: "View all artifacts" }));
    expect(onFilterChange).toHaveBeenLastCalledWith("all");
  });

  it("opens Media even when the first page contains only documents", async () => {
    const onFilterChange = vi.fn();
    const onOpenActivity = vi.fn();
    render(
      <SessionSummaryCard
        sessionKey="websocket:chat-1" token="tok" active
        artifacts={{
          artifacts: [makeArtifact()], total: 52, counts: { document: 50, media: 2 },
          onFilterChange, onOpenArtifact: vi.fn(),
        }}
        onOpenActivity={onOpenActivity}
      />,
    );
    await userEvent.setup().click(screen.getByRole("button", { name: /Media 2/ }));
    expect(onFilterChange).toHaveBeenCalledWith("media");
    expect(onOpenActivity).toHaveBeenCalledWith("artifacts");
  });

  it("pages by media kind without replacing the mixed summary or reusing its cursor", async () => {
    const doc = makeArtifact();
    const media = makeArtifact({ id: "hero", kind: "media", mime: "image/png" });
    const requests: URLSearchParams[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: string) => {
      const query = new URL(String(input), "http://localhost").searchParams;
      requests.push(query);
      const filtered = query.get("kind") === "media";
      const more = !!query.get("cursor");
      return Response.json({
        artifacts: filtered ? [{ ...media, id: more ? "second" : "hero" }] : [doc],
        total: filtered ? 2 : 52, counts: { media: 2, document: 50 },
        next: more ? null : filtered ? "one" : "fifty",
      });
    }));
    const { result } = renderHook(() => useArtifactBrowser(true, "tok", "chat", 0, true));
    await waitFor(() => expect(result.current.all.next).toBe("fifty"));
    act(() => result.current.panel.onFilterChange("media"));
    await waitFor(() => expect(result.current.panel.artifacts[0]?.id).toBe("hero"));
    act(() => result.current.panel.onLoadMore());
    await waitFor(() => expect(result.current.panel.artifacts).toHaveLength(2));
    expect(requests.at(-1)?.get("kind")).toBe("media");
    expect(requests.at(-1)?.get("cursor")).toBe("one");
    expect(result.current.panel.hasMore).toBe(false);
    expect(result.current.all.artifacts).toEqual([doc]);
    act(() => result.current.panel.onFilterChange("all"));
    expect(result.current.panel.artifacts).toEqual([doc]);
    expect(result.current.all.next).toBe("fifty");
  });

  describe("Artifacts tab rows", () => {
    function renderPanel(
      artifacts: SessionArtifact[],
      extra: Partial<React.ComponentProps<typeof SessionActivityPanel>["artifacts"] & object> = {},
    ) {
      const onOpenArtifact = vi.fn();
      const onReferenceArtifact = vi.fn();
      render(
        <SessionActivityPanel
          view="artifacts"
          artifacts={{
            artifacts,
            total: artifacts.length,
            counts: { plan: 0, document: artifacts.length, media: 0 },
            onOpenArtifact,
            onReferenceArtifact,
            ...extra,
          }}
          subagents={{ entries: [], statusAvailable: true, onOpenHistory: vi.fn() }}
          visible
          modal={false}
          onClose={vi.fn()}
        />,
      );
      return { onOpenArtifact, onReferenceArtifact };
    }

    it("shows the path line, the provenance label for each source, and a relative time", () => {
      const minutesAgo = (minutes: number) => Date.now() - minutes * 60_000;
      renderPanel([
        makeArtifact({ id: "a1", title: "Shared one", path: "docs/shared.md", source: "explicit", updatedAt: minutesAgo(3) }),
        makeArtifact({ id: "a2", title: "Generated one", path: "media/generated.png", source: "media_tool", updatedAt: minutesAgo(2 * 60) }),
        makeArtifact({ id: "a3", title: "Inferred one", path: "out/inferred.csv", source: "inferred", updatedAt: minutesAgo(3 * 24 * 60) }),
      ]);

      const rows = screen.getAllByRole("listitem");
      expect(rows[0]).toHaveTextContent("docs/shared.md");
      expect(within(rows[0]).getByTestId("artifact-provenance")).toHaveTextContent("Shared by the assistant");
      expect(within(rows[0]).getByTestId("artifact-provenance")).toHaveTextContent("3 minutes ago");
      expect(within(rows[1]).getByTestId("artifact-provenance")).toHaveTextContent("Generated in this chat");
      expect(within(rows[1]).getByTestId("artifact-provenance")).toHaveTextContent("2 hours ago");
      expect(within(rows[2]).getByTestId("artifact-provenance")).toHaveTextContent("Created in this chat");
      expect(within(rows[2]).getByTestId("artifact-provenance")).toHaveTextContent("3 days ago");
    });

    it("keeps the file name visible when a long path is cut in the middle", () => {
      const path = "packages/very/deep/nested/directory/structure/final-report-2026.pdf";
      renderPanel([makeArtifact({ path })]);
      const row = screen.getByRole("listitem");
      expect(row).toHaveTextContent(path);
      expect(within(row).getByText("final-report-2026.pdf", { exact: false })).toBeVisible();
    });

    it("copies the path, opens the file, and references it in chat", async () => {
      const user = userEvent.setup();
      const writeText = vi.fn(async () => {});
      vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } });
      const artifact = makeArtifact({ title: "Budget", path: "docs/budget.md" });
      const { onOpenArtifact, onReferenceArtifact } = renderPanel([artifact]);

      await user.click(screen.getByRole("button", { name: "Copy path of Budget" }));
      expect(writeText).toHaveBeenCalledWith("docs/budget.md");
      expect(await screen.findByRole("button", { name: "Path copied" })).toBeVisible();
      await user.click(screen.getByRole("button", { name: "Open Budget" }));
      expect(onOpenArtifact).toHaveBeenCalledWith(artifact);
      await user.click(screen.getByRole("button", { name: "Reference Budget in chat" }));
      expect(onReferenceArtifact).toHaveBeenCalledWith(artifact);
    });

    it("offers Jump to turn only for artifacts whose turn can be reached", async () => {
      const user = userEvent.setup();
      const jump = vi.fn();
      renderPanel(
        [
          makeArtifact({ id: "a1", title: "Loaded", turnId: "t-loaded" }),
          makeArtifact({ id: "a2", title: "Gone", turnId: "t-gone" }),
        ],
        { resolveJumpToTurn: (artifact) => (artifact.turnId === "t-loaded" ? jump : null) },
      );

      const links = screen.getAllByTestId("artifact-jump");
      expect(links).toHaveLength(1);
      expect(within(screen.getAllByRole("listitem")[0]).getByTestId("artifact-jump")).toBe(links[0]);
      await user.click(links[0]);
      expect(jump).toHaveBeenCalledTimes(1);
    });

    it("loads more rows from the end of the list", async () => {
      const user = userEvent.setup();
      const onLoadMore = vi.fn();
      renderPanel([makeArtifact()], { hasMore: true, onLoadMore });
      await user.click(screen.getByRole("button", { name: "Load more" }));
      expect(onLoadMore).toHaveBeenCalledTimes(1);
    });
  });

  it("shows media as a gallery with video frames above the file rows", () => {
    const artifacts: SessionArtifact[] = [
      makeArtifact({ id: "v1", kind: "media", title: "teaser.mp4", path: "out/teaser.mp4", mime: "video/mp4", url: "/media/teaser.mp4" }),
      makeArtifact({ id: "i1", kind: "media", title: "hero.png", path: "out/hero.png", mime: "image/png", url: "/media/hero.png" }),
      makeArtifact({ id: "d1", title: "Notes", path: "docs/notes.md", mime: "text/markdown" }),
    ];
    const { container } = render(
      <SessionActivityPanel
        view="artifacts"
        artifacts={{
          artifacts,
          total: 3,
          counts: { plan: 0, document: 1, media: 2 },
          onOpenArtifact: vi.fn(),
          onReferenceArtifact: vi.fn(),
        }}
        subagents={{ entries: [], statusAvailable: true, onOpenHistory: vi.fn() }}
        visible
        modal={false}
        onClose={vi.fn()}
      />,
    );

    const grid = screen.getByTestId("artifact-media-grid");
    expect(within(grid).getAllByRole("listitem")).toHaveLength(2);
    expect(within(grid).getByRole("button", { name: "Open teaser.mp4" })).toHaveTextContent("Video");
    expect(within(grid).getByRole("button", { name: "Open hero.png" })).toHaveTextContent("Image");
    expect(container.querySelector('video[src="/media/teaser.mp4"]')).not.toBeNull();
    expect(screen.getByRole("heading", { name: "Files" })).toBeInTheDocument();
    expect(within(grid).queryByText("Notes")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Open Notes" })).toBeInTheDocument();
  });

  it("filters artifacts by kind in SessionActivityPanel", async () => {
    const user = userEvent.setup();
    const artifacts: SessionArtifact[] = [
      makeArtifact({ id: "a1", kind: "plan", title: "Auth Plan", path: "docs/plan.md" }),
      makeArtifact({ id: "a2", kind: "media", title: "hero.png", path: "media/hero.png", mime: "image/png" }),
    ];

    render(
      <SessionActivityPanel
        view="artifacts"
        artifacts={{
          artifacts,
          total: 2,
          counts: { plan: 1, document: 0, media: 1 },
          onOpenArtifact: vi.fn(),
          onReferenceArtifact: vi.fn(),
        }}
        subagents={{ entries: [], statusAvailable: true, onOpenHistory: vi.fn() }}
        visible
        modal={false}
        onClose={vi.fn()}
      />,
    );

    expect(screen.getByText("Auth Plan")).toBeInTheDocument();
    expect(screen.getByText("hero.png")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Plans" }));
    expect(screen.getByText("Auth Plan")).toBeInTheDocument();
    expect(screen.queryByText("hero.png")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Media" }));
    expect(screen.queryByText("Auth Plan")).not.toBeInTheDocument();
    expect(screen.getByText("hero.png")).toBeInTheDocument();
  });

  it.each(["bud", "ledger", "Budget summary", "ledger-draft.md"])(
    "inserts and removes an artifact reference from @%s",
    async (query) => {
      const user = userEvent.setup();
      const artifact = makeArtifact({
        title: "Budget summary",
        path: "docs/ledger-draft.md",
      });

      function ComposerWithReferences() {
        const [references, setReferences] = useState<SessionArtifact[]>([]);
        return (
          <ThreadComposer
            onSend={vi.fn()}
            sessionArtifacts={[artifact]}
            referencedArtifacts={references}
            onReferenceArtifact={(item) => setReferences([item])}
            onRemoveReferencedArtifact={(id) => (
              setReferences((current) => current.filter((item) => item.id !== id))
            )}
          />
        );
      }

      render(<ComposerWithReferences />);
      const input = screen.getByRole("textbox");
      const prefix = `Before @${query}`;
      fireEvent.change(input, {
        target: { value: `${prefix} after`, selectionStart: prefix.length, selectionEnd: prefix.length },
      });
      const option = screen.getByRole("option", { name: /Reference Budget summary in chat/ });
      fireEvent.mouseDown(option);

      expect(input).toHaveValue("Before  after");
      const chips = screen.getByTestId("composer-referenced-artifacts");
      expect(within(chips).getByText("Budget summary")).toBeInTheDocument();
      await user.click(within(chips).getByRole("button", { name: "Remove Budget summary" }));
      expect(screen.queryByTestId("composer-referenced-artifacts")).not.toBeInTheDocument();
      expect(input).toHaveValue("Before  after");
    },
  );

  it("does not hijack an already-recognized @cli mention or leading space after @", async () => {
    const user = userEvent.setup();
    const onSend = vi.fn();
    const onReference = vi.fn();
    const artifact = makeArtifact({
      id: "claude-plan",
      kind: "plan",
      title: "Claude Plan",
      path: "docs/claude-plan.md",
    });

    render(
      <ThreadComposer
        onSend={onSend}
        cliApps={[
          {
            name: "claude",
            display_name: "Claude Code",
            installed: true,
            description: "Claude CLI",
          },
        ]}
        sessionArtifacts={[artifact]}
        onReferenceArtifact={onReference}
      />,
    );

    const input = screen.getByRole("textbox");
    fireEvent.change(input, { target: { value: "@ ", selectionStart: 2, selectionEnd: 2 } });
    expect(screen.queryByRole("option", { name: /Reference Claude Plan/ })).not.toBeInTheDocument();

    fireEvent.change(input, {
      target: { value: "@claude plan", selectionStart: 12, selectionEnd: 12 },
    });
    expect(screen.queryByRole("option", { name: /Reference Claude Plan/ })).not.toBeInTheDocument();

    await user.type(input, "{Enter}");
    expect(onReference).not.toHaveBeenCalled();
    expect(onSend).toHaveBeenCalledWith(
      "@claude plan",
      undefined,
      expect.objectContaining({ cliApps: [expect.objectContaining({ name: "claude" })] }),
    );
  });

  it("renders removable referenced artifact chips in ThreadComposer and prepends them on send", async () => {
    const user = userEvent.setup();
    const onSend = vi.fn();
    const onRemove = vi.fn();
    const onClear = vi.fn();
    const plan = makeArtifact({ id: "a1", kind: "plan", title: "Auth Plan", path: "docs/plan.md" });
    const pdf = makeArtifact({ id: "a2", kind: "document", title: "Summary PDF", path: "out/summary.pdf" });

    render(
      <ThreadComposer
        onSend={onSend}
        referencedArtifacts={[plan, pdf]}
        onRemoveReferencedArtifact={onRemove}
        onClearReferencedArtifacts={onClear}
      />,
    );

    const chips = screen.getByTestId("composer-referenced-artifacts");
    expect(within(chips).getByText("Auth Plan")).toBeInTheDocument();
    expect(within(chips).getByText("Summary PDF")).toBeInTheDocument();

    await user.click(within(chips).getByRole("button", { name: "Remove Summary PDF" }));
    expect(onRemove).toHaveBeenCalledWith("a2");

    const input = screen.getByRole("textbox");
    await user.type(input, "Please review these{Enter}");
    expect(onSend).toHaveBeenCalledWith(
      "Referenced artifacts:\n- Auth Plan: `docs/plan.md`\n- Summary PDF: `out/summary.pdf`\n\nPlease review these",
      undefined,
      undefined,
    );
    expect(onClear).toHaveBeenCalledTimes(1);
  });
});
