import { useState } from "react";
import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { SessionActivityPanel } from "@/components/thread/SessionActivityPanel";
import { SessionSummaryCard } from "@/components/thread/summary/SessionSummaryCard";
import {
  SessionSummaryMenu,
  type SessionSummaryMenuProps,
} from "@/components/thread/summary/SessionSummaryMenu";
import { setAppLanguage } from "@/i18n";
import type { DelegatedChildPayload } from "@/lib/types";

function automationJob(
  nextRunAt = Date.now() + 3_600_000,
  state: Record<string, unknown> = {},
) {
  return {
    id: "job-1",
    name: "Morning check",
    enabled: true,
    schedule: { kind: "every", every_ms: 3_600_000 },
    payload: { message: "Check the project status" },
    state: { next_run_at_ms: nextRunAt, ...state },
  };
}

function automationsResponse(jobs: unknown[]) {
  return {
    ok: true,
    headers: new Headers({ "content-type": "application/json" }),
    json: async () => ({
      jobs,
    }),
  } as Response;
}

function MenuHarness({
  mode = "menu",
  sheet = false,
  cardVisible = false,
  onToggleCard = vi.fn(),
  sections = {},
}: {
  mode?: SessionSummaryMenuProps["mode"];
  sheet?: boolean;
  cardVisible?: boolean;
  onToggleCard?: () => void;
  sections?: Partial<SessionSummaryMenuProps["sections"]>;
}) {
  const [open, setOpen] = useState(false);
  return (
    <SessionSummaryMenu
      mode={mode}
      cardVisible={cardVisible}
      onToggleCard={onToggleCard}
      open={open}
      onOpenChange={setOpen}
      sheet={sheet}
      sections={{
        sessionKey: "websocket:chat-1",
        token: "tok",
        onOpenActivity: vi.fn(),
        ...sections,
      }}
    />
  );
}

function fileSummary(count: number) {
  const files = Array.from({ length: count }, (_, index) => {
    const path = "src/f" + (index + 1) + ".py";
    return {
      key: "/repo/" + path, path, previewPath: "/repo/" + path,
      added: index + 1, deleted: 1, edits: [], removed: false, binary: false,
    };
  });
  return { files, added: 3, deleted: count };
}

describe("SessionSummaryMenu and shared sections", () => {
  beforeEach(async () => {
    await setAppLanguage("en");
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(automationsResponse([automationJob()])),
    );
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("keeps an opaque background on the popover so the chat never shows through", async () => {
    const user = userEvent.setup();
    render(<MenuHarness />);
    await user.click(screen.getByRole("button", { name: "Session details" }));
    const menu = await screen.findByTestId("session-summary-menu");
    // Tailwind only generates opacity steps of 5, so a step like /98 would emit no
    // CSS and, because it replaces the base surface fill, leave the popover see-through.
    expect(menu.className).toMatch(/(^|\s)bg-popover(\s|$)/);
    expect(menu.className).not.toMatch(/bg-popover\/(?!(?:\d*[05])(?:\s|$))/);
  });

  it("shows a structured loading state instead of an empty summary frame", () => {
    render(
      <SessionSummaryCard
        loading
        ariaLabel="Session details"
      />,
    );

    expect(screen.getByTestId("session-summary-loading")).toBeVisible();
    expect(screen.queryByTestId("session-summary-empty")).not.toBeInTheDocument();
  });

  it("lists session subagents newest first and opens each subagent directly on click", async () => {
    const user = userEvent.setup();
    const older: DelegatedChildPayload = {
      child_id: "old", child_session_key: "delegated:old", profile: "worker",
      state: "completed", runtime_generation: 0, task_label: "Review setup",
    };
    const newer: DelegatedChildPayload = {
      ...older, child_id: "new", child_session_key: "delegated:new", harness: "claude_sdk",
      task_label: "Trace recent work", outcome: "partial", duration_ms: 62_000, step_count: 0,
    };
    const onOpenHistory = vi.fn();
    render(
      <SessionActivityPanel view="subagents" visible modal={false}
        onClose={vi.fn()}
        subagents={{
          entries: [{ child: older, createdAt: 1000 }, { child: newer, createdAt: 2000 }],
          statusAvailable: true, onOpenHistory,
        }}
      />,
    );
    const section = within(screen.getByRole("region", { name: "Subagents (2)" }));
    const [first, second] = section.getAllByRole("listitem");
    expect(first).toHaveTextContent("Trace recent work");
    expect(first).toHaveTextContent("Claude");
    expect(first).toHaveTextContent("Partial");
    expect(first).toHaveTextContent("1m 2s");
    expect(first).toHaveTextContent("0 steps");
    expect(second).toHaveTextContent("Review setup");
    expect(second).toHaveTextContent("Kohaku");
    expect(second).not.toHaveTextContent(/\d steps/);
    expect(section.queryByText("Jump to")).not.toBeInTheDocument();
    expect(section.queryByText("Open history")).not.toBeInTheDocument();
    const openFirst = within(first).getByRole("button", { name: /Open history.*Trace recent work/ });
    await user.click(openFirst);
    expect(onOpenHistory).toHaveBeenCalledWith(newer, openFirst);
    const openSecond = within(second).getByRole("button", { name: /Open history.*Review setup/ });
    await user.click(openSecond);
    expect(onOpenHistory).toHaveBeenCalledWith(older, openSecond);
  });

  it("summarizes changes and gives active and failed subagents priority", async () => {
    const user = userEvent.setup();
    const onOpenActivity = vi.fn();
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(automationsResponse([automationJob()])));
    const files = Array.from({ length: 8 }, (_, index) => {
      const path = `src/f${index + 1}.py`;
      return {
        key: `/repo/${path}`, path, previewPath: `/repo/${path}`,
        added: index + 1, deleted: 1, edits: [], removed: false, binary: false,
      };
    });
    const entries = [
      { label: "Newest successful task", state: "completed", createdAt: 4000 },
      { label: "Running task", state: "running", createdAt: 3000 },
      { label: "Failed task", state: "failed", createdAt: 2000 },
      { label: "Older successful task", state: "completed", createdAt: 1000 },
    ].map(({ label, state, createdAt }) => ({
      createdAt,
      child: {
        child_id: label, child_session_key: `delegated:${createdAt}`,
        profile: "worker", state, runtime_generation: 0, task_label: label,
      },
    }));
    render(
      <SessionSummaryCard
        sessionKey="websocket:chat-1"
        token="tok"
        active
        fileChanges={{ files, added: 36, deleted: 8 }}
        subagents={{ entries, statusAvailable: true, onOpenHistory: vi.fn() }}
        historyPartial
        onOpenActivity={onOpenActivity}
      />,
    );

    const summary = within(screen.getByRole("region", { name: "Session" }));
    expect(summary.queryByText("Session")).not.toBeInTheDocument();
    const changes = await summary.findByRole("button", { name: "Files changed (8)" });
    expect(changes).toHaveTextContent("+36");
    expect(changes).toHaveTextContent("-8");
    expect(summary.queryByRole("button", { name: /^Open src\// })).not.toBeInTheDocument();

    const subagents = within(summary.getByRole("region", { name: "Subagents (4)" }));
    expect(subagents.queryByText(/needs attention/)).toBeNull();
    const heading = subagents.getByRole("button", { name: "Subagents" });
    await user.click(heading);
    expect(subagents.queryAllByRole("listitem")).toHaveLength(0);
    await user.click(heading);
    const rows = subagents.getAllByRole("listitem");
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent("Running task");
    expect(rows[1]).toHaveTextContent("Failed task");

    await user.click(changes);
    expect(onOpenActivity).toHaveBeenCalledWith("changes");
    await user.click(subagents.getByRole("button", { name: "View all subagents" }));
    expect(onOpenActivity).toHaveBeenCalledWith("subagents");
    expect(await screen.findByText("Morning check")).toBeInTheDocument();
  });

  it("collapses to a single hint when the session has nothing to summarize", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(automationsResponse([])));
    render(<SessionSummaryCard sessionKey="websocket:chat-1" token="tok" active onOpenActivity={vi.fn()} />);

    expect(await screen.findByTestId("session-summary-empty")).toHaveTextContent(
      "Edited files, subagents, and automations from this chat will show up here.",
    );
    expect(screen.queryByText("No automations in this session yet.")).not.toBeInTheDocument();
  });

  it("keeps automations visible when loading them fails", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));
    render(<SessionSummaryCard sessionKey="websocket:chat-1" token="tok" active onOpenActivity={vi.fn()} />);

    expect(await screen.findByText("Could not load automations.")).toBeInTheDocument();
    expect(screen.queryByTestId("session-summary-empty")).not.toBeInTheDocument();
  });

  it("loads and displays session automations when opened", async () => {
    const user = userEvent.setup();

    render(
      <MenuHarness />,
    );

    await user.click(screen.getByRole("button", { name: "Session details" }));

    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    await waitFor(() => {
      expect(fetch).toHaveBeenCalledWith(
        "/api/sessions/websocket%3Achat-1/automations",
        expect.objectContaining({
          headers: { Authorization: "Bearer tok" },
        }),
      );
    });
    expect(await screen.findByText("Morning check")).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: /Subagents/ })).not.toBeInTheDocument();
    expect(screen.getByText("Check the project status")).toBeInTheDocument();
  });

  it("localizes the panel chrome in Simplified Chinese", async () => {
    await setAppLanguage("zh-CN");
    const user = userEvent.setup();

    render(
      <MenuHarness />,
    );

    await user.click(screen.getByRole("button", { name: "会话详情" }));

    expect(await screen.findByText("会话")).toBeInTheDocument();
    expect(await screen.findByText("自动任务")).toBeInTheDocument();
    expect(screen.getByText("Morning check")).toBeInTheDocument();
    expect(screen.getByText(/下次/)).toBeInTheDocument();
    expect(screen.queryByText("Session")).not.toBeInTheDocument();
    expect(screen.queryByText("Automations")).not.toBeInTheDocument();
  });

  it("shows a short pending label for deferred automations", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        automationsResponse([automationJob(Date.now() - 1000, { pending: true })]),
      ),
    );
    const user = userEvent.setup();

    render(
      <MenuHarness />,
    );

    await user.click(screen.getByRole("button", { name: "Session details" }));

    expect(await screen.findByText("Runs shortly")).toBeInTheDocument();
    expect(screen.queryByText(/ago/i)).not.toBeInTheDocument();
  });

  it("shows the actual message received by a local trigger", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        automationsResponse([
          {
            id: "trg_123",
            name: "PR monitor",
            enabled: true,
            kind: "local_trigger",
            schedule: { kind: "local" },
            payload: {
              kind: "local_trigger",
              message: "Review PR #4591",
              command: 'kohaku trigger trg_123 "message"',
            },
            state: { pending: false },
          },
        ]),
      ),
    );
    const user = userEvent.setup();

    render(
      <MenuHarness />,
    );

    await user.click(screen.getByRole("button", { name: "Session details" }));

    expect(await screen.findByText("Review PR #4591")).toBeInTheDocument();
    expect(screen.queryByText('kohaku trigger trg_123 "message"')).not.toBeInTheDocument();
  });

  it("refreshes while open so completed one-shot automations disappear", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn()
        .mockResolvedValueOnce(automationsResponse([automationJob(Date.now() + 1000)]))
        .mockResolvedValue(automationsResponse([])),
    );
    const user = userEvent.setup();

    render(
      <MenuHarness />,
    );

    await user.click(screen.getByRole("button", { name: "Session details" }));
    expect(await screen.findByText("Morning check")).toBeInTheDocument();

    await waitFor(
      () => {
        expect(screen.queryByText("Morning check")).not.toBeInTheDocument();
      },
      { timeout: 4500 },
    );
    expect(screen.getByTestId("session-summary-empty")).toBeInTheDocument();
  }, 8000);

  it("coalesces focus refreshes while a session automation request is in flight", async () => {
    let resolveRequest!: (response: Response) => void;
    const pendingRequest = new Promise<Response>((resolve) => {
      resolveRequest = resolve;
    });
    const fetchMock = vi.fn<(input: RequestInfo | URL) => Promise<Response>>(() => pendingRequest);
    // The menu also reads the workspace once on open; this test is about automations.
    const automationCalls = () => fetchMock.mock.calls.filter(([input]) => String(input).includes("/automations"));
    vi.stubGlobal("fetch", fetchMock);
    const user = userEvent.setup();

    render(
      <MenuHarness />,
    );

    await user.click(screen.getByRole("button", { name: "Session details" }));
    await waitFor(() => expect(automationCalls()).toHaveLength(1));

    window.dispatchEvent(new Event("focus"));
    window.dispatchEvent(new Event("focus"));

    expect(automationCalls()).toHaveLength(1);
    await act(async () => {
      resolveRequest(automationsResponse([]));
      await pendingRequest;
    });
  });

  it("closes on outside click and toggles with the trigger", async () => {
    const user = userEvent.setup();

    render(
      <div>
        <button type="button">Outside target</button>
        <MenuHarness />
      </div>,
    );

    const toggle = screen.getByRole("button", { name: "Session details" });
    expect(toggle).toHaveAttribute("aria-pressed", "false");

    await user.click(toggle);
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    expect(toggle).toHaveAttribute("aria-pressed", "true");

    await user.click(screen.getByRole("button", { name: "Outside target" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());

    await user.click(toggle);
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    await user.click(toggle);
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(toggle).toHaveAttribute("aria-pressed", "false");
  });

  it("opens a row's tab, closes the menu and returns focus to the trigger", async () => {
    const user = userEvent.setup();
    const onOpenActivity = vi.fn();
    const onRevealFileChange = vi.fn();
    render(
      <MenuHarness
        sections={{ fileChanges: fileSummary(2), onOpenActivity, onRevealFileChange }}
      />,
    );
    const toggle = screen.getByRole("button", { name: "Session details" });

    await user.click(toggle);
    await user.click(await screen.findByRole("button", { name: "Review changes in src/f1.py" }));
    expect(onRevealFileChange).toHaveBeenCalledWith("/repo/src/f1.py");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    await waitFor(() => expect(toggle).toHaveFocus());

    await user.click(toggle);
    await user.click(await screen.findByRole("button", { name: "Changes" }));
    expect(onOpenActivity).toHaveBeenCalledWith("changes");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });

  it("renders the same sections in the menu and in the gutter card", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    const user = userEvent.setup();
    const sections = {
      sessionKey: "websocket:chat-1",
      token: "tok",
      fileChanges: fileSummary(4),
      onOpenActivity: vi.fn(),
      onRevealFileChange: vi.fn(),
    };
    const card = render(<SessionSummaryCard {...sections} active />);
    expect(await screen.findByText("Morning check")).toBeInTheDocument();
    const cardText = within(screen.getByTestId("session-summary-card"))
      .getByTestId("session-summary-sections").textContent;
    card.unmount();

    render(<MenuHarness sections={sections} />);
    await user.click(screen.getByRole("button", { name: "Session details" }));
    expect(await screen.findByText("Morning check")).toBeInTheDocument();
    const menuText = within(screen.getByTestId("session-summary-menu"))
      .getByTestId("session-summary-sections").textContent;
    expect(menuText).toBe(cardText);
    expect(menuText).toContain("Files changed");
    expect(within(screen.getByRole("button", { name: "Files changed (4)" })).getByText("4")).toBeVisible();
  });

  it("keeps toggling the gutter card instead of opening the menu when the card can show", async () => {
    const user = userEvent.setup();
    const onToggleCard = vi.fn();
    render(<MenuHarness mode="card" cardVisible onToggleCard={onToggleCard} />);

    const toggle = screen.getByRole("button", { name: "Session details" });
    expect(toggle).toHaveAttribute("aria-pressed", "true");
    await user.click(toggle);
    expect(onToggleCard).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalled();
  });

  it("shows file locations on mobile and closes the session view after a row action", async () => {
    const user = userEvent.setup();
    const onRevealFileChange = vi.fn();
    render(
      <MenuHarness sheet sections={{ fileChanges: fileSummary(1), onRevealFileChange }} />,
    );
    const toggle = screen.getByRole("button", { name: "Session details" });

    await user.click(toggle);
    const sheet = await screen.findByRole("dialog", { name: "Session" });
    expect(sheet).toHaveAttribute("data-testid", "session-summary-menu");
    expect(await within(sheet).findByText("src/")).toBeVisible();
    expect(await within(sheet).findByText("Morning check")).toBeInTheDocument();

    await user.click(within(sheet).getByRole("button", { name: "Review changes in src/f1.py" }));
    expect(onRevealFileChange).toHaveBeenCalledWith("/repo/src/f1.py");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });
});
