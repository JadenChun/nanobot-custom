import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { HomeView } from "@/components/home/HomeView";
import { ProjectsView } from "@/components/projects/ProjectsView";
import type { ProjectsOverviewResponse, SessionAssignmentRowPayload } from "@/lib/projects-types";

function makeHomeOverview(
  topAttentionOverrides: Partial<NonNullable<ProjectsOverviewResponse["top_attention"]>> = {},
): ProjectsOverviewResponse {
  return {
    observed_at: "2026-12-13T11:42:00Z",
    freshness: {
      active_refresh_ms: 5_000,
      idle_refresh_ms: 30_000,
      active_stale_ms: 10_000,
      idle_stale_ms: 60_000,
    },
    has_active_runs: true,
    active_run_count: 1,
    needs_attention_count: 1,
    top_attention: {
      id: "att_budget",
      kind: "question",
      project_id: "proj_acme",
      project_name: "Acme",
      assignment_id: "asg_drafting",
      session_key: "websocket:acme-drafting",
      chat_id: "acme-drafting",
      title: "Budget choice",
      prompt: "Choose a budget for the cost section",
      created_at: "2026-12-13T11:00:00Z",
      approval_target: null,
      ...topAttentionOverrides,
    },
    projects: [
      {
        id: "proj_acme",
        name: "Acme",
        purpose: "Enterprise proposal",
        workspace_refs: ["/workspaces/acme"],
        archived: false,
        revision: 4,
        summary: "Drafting waiting on budget choice.",
        counts: {
          active_runs: 1,
          needs_attention: 1,
        },
        attention_items: [],
        project_sessions: [],
      },
    ],
    next_cursor: null,
    total_projects: 1,
  };
}

/** A running chat that is waiting for an `ask_user` answer. */
function makeAskingOverview(): ProjectsOverviewResponse {
  const overview = makeHomeOverview();
  const question = { ...overview.top_attention!, id: "question:req_1", created_at: null };
  const row: SessionAssignmentRowPayload = {
    assignment_id: "asg_drafting",
    project_id: "proj_acme",
    role: "Drafting",
    session_key: "websocket:acme-drafting",
    chat_id: "acme-drafting",
    title: "Drafting",
    origin: {
      store_identity: "store-1",
      session_key: "websocket:acme-drafting",
      incarnation: "inc-1",
      generation: 1,
    },
    origin_status: "verified",
    model_preset: null,
    model_locality: "unknown",
    live_activity: {
      state: "running",
      direction: "Drafting costs",
      direction_sequence: 1,
      run_id: "run-1",
      turn_id: "turn-1",
      started_at: null,
      can_stop: true,
    },
    progress: {
      last_result_summary: null,
      last_result_at: null,
      next_action: null,
      settlement_status: "none",
      last_settled_at: null,
      last_settled_disposition: null,
      evidence_status: "none",
    },
    attention: { external_wait: null, open_questions: [question], pending_approvals: [] },
  };
  overview.top_attention = question;
  overview.projects[0]!.attention_items = [question];
  overview.projects[0]!.project_sessions = [row];
  return overview;
}

const views = {
  "Home rail": (overview: ProjectsOverviewResponse, onOpenChat: () => void) => (
    <HomeView overview={overview} isStale={false} layout="rail" onOpenProjects={vi.fn()} onOpenChat={onOpenChat} />
  ),
  "Work status": (overview: ProjectsOverviewResponse, onOpenChat: () => void) => (
    <HomeView overview={{ ...overview, work_proposals: [] }} isStale={false} layout="rail"
      onOpenProjects={vi.fn()} onOpenChat={onOpenChat} />
  ),
  Projects: (overview: ProjectsOverviewResponse, onOpenChat: () => void) => (
    <ProjectsView overview={overview} loading={false} isStale={false} onRefresh={vi.fn()} onOpenChat={onOpenChat} />
  ),
};

describe("HomeView", () => {
  afterEach(cleanup);

  it("offers opening the chat for the highest-priority open question", () => {
    const onOpenChat = vi.fn();
    render(<HomeView overview={makeHomeOverview()} isStale={false} onOpenProjects={vi.fn()} onOpenChat={onOpenChat} />);

    const notice = screen.getByTestId("home-question-notice");
    expect(notice).toHaveTextContent("Needs your answer · Acme");
    expect(notice).toHaveTextContent("Choose a budget for the cost section");
    expect(within(notice).getAllByRole("button")).toHaveLength(1);
    fireEvent.click(within(notice).getByRole("button", { name: "Open chat" }));
    expect(onOpenChat).toHaveBeenCalledWith("websocket:acme-drafting");
  });

  it.each(Object.entries(views))("%s shows Needs your answer for a running chat with an open question", (_name, view) => {
    const { container } = render(view(makeAskingOverview(), vi.fn()));

    expect(container).toHaveTextContent("Needs your answer");
    expect(container).toHaveTextContent("Choose a budget for the cost section");
    expect(container).not.toHaveTextContent("Drafting costs");
    expect(container).not.toHaveTextContent(/Running/);
  });

  it.each([
    ["Work status", "button[data-state]"],
    ["Projects", '[data-testid="session-row-asg_drafting"]'],
  ] as const)("%s puts a pending approval before an open question", (name, selector) => {
    const overview = makeAskingOverview();
    overview.top_attention = null;
    overview.projects[0]!.attention_items = [];
    overview.projects[0]!.project_sessions[0]!.live_activity.state = "waiting_approval";
    const { container } = render(views[name](overview, vi.fn()));

    expect(container.querySelector(selector)).toHaveAttribute("data-state", "approval");
  });

  it("keeps runtime approvals separate from questions", () => {
    const onOpenChat = vi.fn();

    render(
      <HomeView
        overview={makeHomeOverview({
          id: "att_exec",
          kind: "approval",
          title: "Run pytest",
          prompt: "Approve running shell command",
          approval_target: {
            approval_id: "apr_1",
            control_session_key: "websocket:acme-drafting",
            session_key: "websocket:acme-drafting",
            session_incarnation: "inc-1",
            run_id: "run-1",
            turn_id: "turn-1",
            effect_id: "eff-1",
            generation: 1,
            kind: "native",
            tool_name: "exec",
            summary: "Run pytest tests/projects",
            command: "pytest tests/projects",
            save_exclusion_command: null,
            child_id: null,
          },
        })}
        isStale={false}
        onOpenProjects={vi.fn()}
        onOpenChat={onOpenChat}
      />,
    );

    expect(screen.queryByTestId("home-question-notice")).not.toBeInTheDocument();
    const notice = screen.getByTestId("home-runtime-approval-notice");
    expect(notice).toHaveTextContent("Runtime approval · Acme");
    expect(notice).toHaveTextContent("Run pytest tests/projects");

    fireEvent.click(within(notice).getByRole("button", { name: "Open chat" }));
    expect(onOpenChat).toHaveBeenCalledWith("websocket:acme-drafting");
  });
});

describe("Other chats", () => {
  afterEach(cleanup);
  it.each(["rail", "pill"] as const)("limits recent results across projects and chats in the %s", layout => {
    const data = makeAskingOverview();
    const project = data.projects[0];
    const asking = project.project_sessions[0];
    const finished = (title: string, project_id: string | null, days: number, hour: number) => {
      const date = new Date();
      date.setDate(date.getDate() - days);
      date.setHours(hour, 0, 0, 0);
      return { ...asking, title, project_id, assignment_id: title, session_key: "websocket:" + title,
        attention: { ...asking.attention, open_questions: [] },
        live_activity: { ...asking.live_activity, state: "idle" as const },
        progress: { ...asking.progress, settlement_status: "covered" as const, last_settled_at: date.toISOString() } };
    };
    const running = { ...asking, title: "Running A", assignment_id: "active", session_key: "websocket:active",
      attention: { ...asking.attention, open_questions: [] } };
    project.project_sessions = [finished("Fourth", project.id, 1, 17), running, finished("First", project.id, 0, 10)];
    data.projects.push({ ...project, id: "b", name: "Second project", attention_items: [],
      project_sessions: [finished("Third", "b", 1, 18)] },
      { ...project, id: "c", name: "Empty", attention_items: [], project_sessions: [] });
    data.other_chats = [{ ...asking, project_id: null }, finished("Second", null, 0, 9)];
    data.work_proposals = [];
    render(<HomeView overview={data} layout={layout} isStale={false}
      onOpenChat={vi.fn()} onOpenProjects={vi.fn()} />);
    if (layout === "pill") fireEvent.click(screen.getByRole("button"));
    const sessions = screen.getAllByRole("button", { name: /^(Drafting|Running A|First|Second|Third|Fourth) / });
    expect(sessions).toHaveLength(5);
    ["Drafting", "Running A", "First", "Second", "Third"].forEach((title, index) => {
      expect(sessions[index]).toHaveAccessibleName(new RegExp("^" + title + " "));
    });
    expect(screen.queryByText("Empty")).toBeNull();
    expect(screen.queryByRole("button", { name: /Show .*more/ })).toBeNull();
  });

  it("keeps yesterday and waiting chats on Home and older work on the Board", () => {
    const data = makeAskingOverview();
    const row = { ...data.projects[0].project_sessions[0], project_id: null };
    const finished = (days: number) => {
      const date = new Date();
      date.setDate(date.getDate() - days);
      return { ...row, title: `Draft ${days}`, assignment_id: `chat${days}`,
        attention: { ...row.attention, open_questions: [] },
        live_activity: { ...row.live_activity, state: "idle" as const },
        progress: { ...row.progress, settlement_status: "covered" as const, last_settled_at: date.toISOString() } };
    };
    data.projects = [];
    data.other_chats = [finished(2), finished(1), row];
    const open = vi.fn();
    const view = render(views["Work status"](data, open));
    expect(screen.queryByRole("heading", { name: "Other chats" })).toBeNull();
    expect(screen.getByText("Draft 1")).toBeInTheDocument();
    expect(screen.queryByText("Draft 2")).toBeNull();
    fireEvent.click(screen.getByText("Drafting"));
    expect(open).toHaveBeenCalledWith(row.session_key);
    view.rerender(views.Projects(data, open));
    expect(screen.getByText("Draft 2")).toBeInTheDocument();
    view.rerender(views.Projects({ ...data, other_chats: [] }, open));
    expect(screen.queryByText("Other chats")).toBeNull();
  });
});
