import { useState } from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { SessionActivityPanel, SessionSummaryCard } from "@/components/thread/SessionInfoPopover";
import { ThreadComposer } from "@/components/thread/ThreadComposer";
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

  it("shows top 3 artifacts in SessionSummaryCard with open, reference, and view-all actions", async () => {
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
    expect(section.getAllByRole("listitem")).toHaveLength(3);
    expect(section.queryByText("Older CSV")).not.toBeInTheDocument();

    await user.click(section.getByRole("button", { name: "Open Auth Plan" }));
    expect(onOpenArtifact).toHaveBeenCalledWith(artifacts[0]);

    await user.click(section.getByRole("button", { name: "Reference Q4 Report in chat" }));
    expect(onReferenceArtifact).toHaveBeenCalledWith(artifacts[1]);

    await user.click(section.getByRole("button", { name: "View all artifacts" }));
    expect(onOpenActivity).toHaveBeenCalledWith("artifacts");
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
        historyPartial={false}
        subagents={{ entries: [], statusAvailable: true, onOpenHistory: vi.fn() }}
        visible
        modal={false}
        onViewChange={vi.fn()}
        onOpenFile={vi.fn()}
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
