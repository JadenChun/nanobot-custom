import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { HomeView } from "@/components/home/HomeView";
import { LiveWorkStrip } from "@/components/projects/LiveWorkStrip";
import { ProjectsView } from "@/components/projects/ProjectsView";
import { useProjectsOverview } from "@/hooks/useProjectsOverview";
import { KohakuClient } from "@/lib/kohaku-client";
import { ClientProvider } from "@/providers/ClientProvider";
import { ApiError, ProjectMutationError, fetchProjectsOverview, type WebUIMutationTransport } from "@/lib/api";
import { fetchWithTimeout } from "@/lib/http";
import {
  installMobileRuntime,
  resetMobileRuntime,
  setMobileOwnerCapability,
  setMobileStandardDispatchCapability,
  type MobileHttpResponse,
  type MobileRuntime,
} from "@/lib/mobile-runtime";
import type { ProjectDetailResponse, ProjectsOverviewResponse, WorkProposalPayload } from "@/lib/projects-types";
import type { ChatSummary, ConnectionStatus, SidebarStatePayload, UIMessage, WorkspaceScopePayload } from "@/lib/types";

const appConnectSpy = vi.fn();
const appCreateChatSpy = vi.fn();
const appDeleteChatSpy = vi.fn();
const appSendMessageSpy = vi.fn();
const appSendLiveApprovalDecisionSpy = vi.fn();
const appSetSidebarStateSpy = vi.fn();
const appRequestMutationSpy = vi.fn();
let appMockSessions: ChatSummary[] = [];
let appSidebarState: SidebarStatePayload | Record<string, unknown> = {};
let appHomeMessages: UIMessage[] = [];
let appProposalOverview: ProjectsOverviewResponse | null = null;

vi.mock("@/hooks/useSessions", async (importOriginal) => {
  const React = await import("react");
  const actual = await importOriginal<typeof import("@/hooks/useSessions")>();
  return {
    ...actual,
    useSessions: () => {
      const [sessions, setSessions] = React.useState(appMockSessions);
      React.useEffect(() => setSessions(appMockSessions), []);
      return {
        sessions,
        loading: false,
        error: null,
        refresh: vi.fn(),
        createChat: async (scope?: WorkspaceScopePayload | null) => {
          const chatId = await appCreateChatSpy(scope);
          const now = new Date().toISOString();
          setSessions((prev: ChatSummary[]) => [
            {
              key: `websocket:${chatId}`,
              channel: "websocket",
              chatId,
              createdAt: now,
              updatedAt: now,
              title: "",
              preview: "",
              workspaceScope: scope ?? null,
            },
            ...prev.filter((session) => session.chatId !== chatId),
          ]);
          return chatId;
        },
        forkChat: async () => "fork-chat",
        getSessionAutomations: vi.fn().mockResolvedValue([]),
        deleteChat: async (key: string) => {
          await appDeleteChatSpy(key);
          setSessions((prev: ChatSummary[]) => prev.filter((s) => s.key !== key));
          return { deleted: true };
        },
      };
    },
  };
});

vi.mock("@/lib/bootstrap", () => ({
  BootstrapAuthRequiredError: class BootstrapAuthRequiredError extends Error {},
  fetchBootstrap: vi.fn().mockResolvedValue({
    token: "tok",
    api_token: "api-tok",
    ws_path: "/",
    expires_in: 300,
    // Home and Projects are behind the SuperAgent master switch.
    runtime_capabilities: {
      can_restart_engine: false,
      can_pick_folder: false,
      can_open_logs: false,
      can_export_diagnostics: false,
      superagent: true,
    },
  }),
  deriveWsUrl: vi.fn(() => "ws://test"),
  consumeUrlBootstrapSecret: vi.fn(() => ""),
  loadSavedSecret: vi.fn(() => ""),
  saveSecret: vi.fn(),
  clearSavedSecret: vi.fn(),
}));

vi.mock("@/lib/kohaku-client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/kohaku-client")>();
  class MockClient {
    status: ConnectionStatus = "open";
    defaultChatId: string | null = null;
    connect = appConnectSpy;
    retry = vi.fn();
    onStatus = () => () => {};
    onRuntimeModelUpdate = () => () => {};
    onError = () => () => {};
    onChat = () => () => {};
    onSessionUpdate = () => () => {};
    onSidebarStateUpdate = () => () => {};
    onProjectsInvalidated = () => () => {};
    onSettingsUpdated = () => () => {};
    onComputerUse = () => () => {};
    subscribeComputerUse = () => () => {};
    onRunStatus = () => () => {};
    onTaskNotification = () => () => {};
    getRunStartedAt = () => null;
    getRunTurnId = () => null;
    getRunGeneration = () => 0;
    canReconcileCanonicalCompletion = () => false;
    hasUnsettledRun = () => false;
    hasUnknownMessageSend = () => false;
    getGoalState = () => undefined;
    sendMessage = appSendMessageSpy;
    sendLiveApprovalDecision = appSendLiveApprovalDecisionSpy;
    newChat = vi.fn();
    newTemporaryChat = vi.fn();
    attach = vi.fn();
    setSidebarState = appSetSidebarStateSpy;
    setWorkspaceScope = vi.fn();
    requestMutation = appRequestMutationSpy;
    discardTemporaryChat = vi.fn();
    close = vi.fn();
    updateUrl = vi.fn();
    updateMaxFrameBytes = vi.fn();
  }
  return { ...actual, KohakuClient: MockClient };
});

import App from "@/App";

function sampleOverview(): ProjectsOverviewResponse {
  return {
    observed_at: "2026-12-13T11:42:00Z",
    freshness: {
      active_refresh_ms: 5_000,
      idle_refresh_ms: 30_000,
      active_stale_ms: 10_000,
      idle_stale_ms: 60_000,
    },
    has_active_runs: true,
    active_run_count: 2,
    needs_attention_count: 1,
    top_attention: {
      id: "att_budget",
      kind: "question",
      project_id: "proj_acme",
      project_name: "Acme",
      outcome_id: "out_cost",
      assignment_id: "asg_drafting",
      session_key: "websocket:acme-drafting",
      chat_id: "acme-drafting",
      title: "Budget choice",
      prompt: "Choose a budget for the cost section",
      created_at: "2026-12-13T11:00:00Z",
      approval_target: null,
    },
    projects: [
      {
        id: "proj_acme",
        name: "Acme",
        purpose: "Enterprise proposal",
        workspace_refs: ["/workspaces/acme"],
        archived: false,
        revision: 4,
        summary: "Research checking support fees; Drafting waiting on budget choice.",
        counts: {
          open_outcomes: 1,
          accepted_outcomes: 0,
          cancelled_outcomes: 0,
          active_runs: 1,
          needs_attention: 1,
        },
        attention_items: [
          {
            id: "att_budget",
            kind: "question",
            project_id: "proj_acme",
            project_name: "Acme",
            outcome_id: "out_cost",
            assignment_id: "asg_drafting",
            session_key: "websocket:acme-drafting",
            chat_id: "acme-drafting",
            title: "Budget choice",
            prompt: "Choose a budget for the cost section",
            created_at: "2026-12-13T11:00:00Z",
            approval_target: null,
          },
        ],
        outcomes: [
          {
            id: "out_cost",
            project_id: "proj_acme",
            objective: "Prepare cost section",
            criteria: "Confirmed support fee comparison and budget ceiling",
            disposition: "open",
            held: false,
            next_action: "Finish comparison for Drafting",
            revision: 2,
            sessions: [
              {
                assignment_id: "asg_research",
                project_id: "proj_acme",
                outcome_id: "out_cost",
                role: "Research",
                session_key: "websocket:acme-research",
                chat_id: "acme-research",
                title: "Research",
                origin: {
                  store_identity: "store-1",
                  session_key: "websocket:acme-research",
                  incarnation: "inc-r1",
                  generation: 1,
                },
                origin_status: "verified",
                model_preset: "gemini-pro",
                model_locality: "cloud",
                live_activity: {
                  state: "running",
                  direction: "Checking support fees",
                  direction_sequence: 3,
                  run_id: "run_r1",
                  turn_id: "turn_r1",
                  started_at: 1797160000,
                  can_stop: true,
                },
                progress: {
                  last_result_summary: "Three quotes collected",
                  last_result_at: "2026-12-13T11:18:00Z",
                  next_action: "Finish comparison for Drafting",
                  settlement_status: "covered",
                  last_settled_at: "2026-12-13T11:18:00Z",
                  last_settled_disposition: "completed",
                  evidence_status: "available",
                },
                attention: {
                  external_wait: null,
                  open_questions: [],
                  pending_approvals: [],
                  needs_review_reason: null,
                },
              },
              {
                assignment_id: "asg_drafting",
                project_id: "proj_acme",
                outcome_id: "out_cost",
                role: "Drafting",
                session_key: "websocket:acme-drafting",
                chat_id: "acme-drafting",
                title: "Drafting",
                origin: {
                  store_identity: "store-1",
                  session_key: "websocket:acme-drafting",
                  incarnation: "inc-d1",
                  generation: 1,
                },
                origin_status: "verified",
                model_preset: "strata-local",
                model_locality: "local",
                live_activity: {
                  state: "running",
                  direction: null,
                  direction_sequence: null,
                  run_id: "run_d1",
                  turn_id: "turn_d1",
                  started_at: 1797160100,
                  can_stop: true,
                },
                progress: {
                  last_result_summary: "Scope and timeline drafted",
                  last_result_at: "2026-12-13T10:52:00Z",
                  next_action: "Draft costs once budget is chosen",
                  settlement_status: "covered",
                  last_settled_at: "2026-12-13T10:52:00Z",
                  last_settled_disposition: "completed",
                  evidence_status: "available",
                },
                attention: {
                  external_wait: null,
                  open_questions: [
                    {
                      id: "att_budget",
                      kind: "question",
                      project_id: "proj_acme",
                      project_name: "Acme",
                      outcome_id: "out_cost",
                      assignment_id: "asg_drafting",
                      session_key: "websocket:acme-drafting",
                      chat_id: "acme-drafting",
                      title: "Budget choice",
                      prompt: "Choose a budget for the cost section",
                      created_at: "2026-12-13T11:00:00Z",
                      approval_target: null,
                    },
                  ],
                  pending_approvals: [],
                  needs_review_reason: null,
                },
              },
            ],
          },
        ],
        project_sessions: [],
      },
      {
        id: "proj_kohaku",
        name: "Kohaku",
        purpose: "Framework reliability",
        workspace_refs: ["/workspaces/kohaku"],
        archived: false,
        revision: 7,
        summary: "CSV export testing 100,000 rows; Reconnect waiting on device.",
        counts: {
          open_outcomes: 0,
          accepted_outcomes: 0,
          cancelled_outcomes: 0,
          active_runs: 1,
          needs_attention: 0,
        },
        attention_items: [],
        outcomes: [],
        project_sessions: [
          {
            assignment_id: "asg_csv",
            project_id: "proj_kohaku",
            outcome_id: null,
            role: "CSV export",
            session_key: "websocket:kohaku-csv",
            chat_id: "kohaku-csv",
            title: "CSV export",
            origin: {
              store_identity: "store-1",
              session_key: "websocket:kohaku-csv",
              incarnation: "inc-c1",
              generation: 2,
            },
            origin_status: "verified",
            model_preset: null,
            model_locality: "unknown",
            live_activity: {
              state: "unknown",
              direction: null,
              direction_sequence: null,
              run_id: null,
              turn_id: null,
              started_at: null,
              can_stop: false,
            },
            progress: {
              last_result_summary: "Small-file test passed",
              last_result_at: "2026-12-13T11:40:00Z",
              next_action: "Check row count and peak memory",
              settlement_status: "covered",
              last_settled_at: "2026-12-13T11:40:00Z",
              last_settled_disposition: "completed",
              evidence_status: "available",
            },
            attention: {
              external_wait: null,
              open_questions: [],
              pending_approvals: [],
              needs_review_reason: null,
            },
          },
          {
            assignment_id: "asg_reconnect",
            project_id: "proj_kohaku",
            outcome_id: null,
            role: "Reconnect",
            session_key: "websocket:kohaku-reconnect",
            chat_id: "kohaku-reconnect",
            title: "Reconnect",
            origin: {
              store_identity: "store-1",
              session_key: "websocket:kohaku-reconnect",
              incarnation: "inc-rc1",
              generation: 1,
            },
            origin_status: "verified",
            model_preset: "edge-model",
            model_locality: "unknown",
            live_activity: {
              state: "idle",
              direction: null,
              direction_sequence: null,
              run_id: null,
              turn_id: null,
              started_at: null,
              can_stop: false,
            },
            progress: {
              last_result_summary: "Emulator test passed",
              last_result_at: "2026-12-12T15:00:00Z",
              next_action: "Repeat on device",
              settlement_status: "unconfirmed",
              last_settled_at: "2026-12-13T09:00:00Z",
              last_settled_disposition: "completed",
              evidence_status: "unavailable",
            },
            attention: {
              external_wait: "Waiting for a paired phone",
              open_questions: [],
              pending_approvals: [],
              needs_review_reason: null,
            },
          },
        ],
      },
    ],
    next_cursor: null,
    total_projects: 2,
  };
}

/** Opens a card or session menu and picks an item. Item names also carry a hint. */
function pickFromMenu(scope: HTMLElement, menu: string, item: string) {
  fireEvent.keyDown(within(scope).getByRole("button", { name: menu }), { key: "Enter" });
  fireEvent.click(screen.getByRole("menuitem", { name: new RegExp(`^${item}`) }));
}

describe("ProjectsView", () => {
  it("keeps a closed card short: purpose, one copy of the question, and one status per session", () => {
    const onOpenChat = vi.fn();
    const props = { overview: sampleOverview(), loading: false, isStale: false, onRefresh: vi.fn(), onOpenChat };
    const view = render(<ProjectsView {...props} />);
    const acmeRow = screen.getByTestId("project-row-proj_acme");
    const kohakuRow = screen.getByTestId("project-row-proj_kohaku");

    expect(within(acmeRow).getByText("Enterprise proposal")).toBeInTheDocument();
    expect(within(kohakuRow).getByText("Framework reliability")).toBeInTheDocument();
    // The gateway summary only repeats the session rows.
    expect(acmeRow).not.toHaveTextContent("Research checking support fees; Drafting");
    expect(within(acmeRow).getByTestId("attention-item-att_budget")).toBeInTheDocument();
    expect(within(acmeRow).getAllByText(/Choose a budget for the cost section/)).toHaveLength(1);

    expect(within(acmeRow).getByText("Checking support fees")).toBeInTheDocument();
    expect(within(acmeRow).getByTestId("session-row-asg_drafting")).toHaveAttribute("data-state", "running");
    expect(within(kohakuRow).getByTestId("session-row-asg_csv")).toHaveAttribute("data-state", "unknown");
    expect(within(kohakuRow).getByTestId("external-wait-asg_reconnect")).toHaveTextContent("Waiting for a paired phone");
    expect(acmeRow).not.toHaveTextContent("gemini-pro");
    expect(within(acmeRow).queryByRole("button", { name: /^More actions/ })).not.toBeInTheDocument();

    fireEvent.click(within(screen.getByTestId("session-row-asg_research")).getByRole("button", { name: "Open chat" }));
    expect(onOpenChat).toHaveBeenCalledWith("websocket:acme-research", "session:asg_research");

    // Opening adds the next step, model and an honest account of an unconfirmed run.
    view.rerender(<ProjectsView {...props} expandedProjectIds={new Set(["proj_acme", "proj_kohaku"])} />);
    expect(within(acmeRow).getByText("gemini-pro · Cloud")).toBeInTheDocument();
    expect(within(acmeRow).getByText("strata-local · Local")).toBeInTheDocument();
    expect(within(acmeRow).getByText("Next: Finish comparison for Drafting")).toBeInTheDocument();
    expect(within(kohakuRow).getByText(/Run ended · result unconfirmed/)).toBeInTheDocument();
    expect(within(kohakuRow).getByText("/workspaces/kohaku")).toBeInTheDocument();
  });

  it("folds sessions after three on a closed card and long reports on an open one", () => {
    const overview = sampleOverview();
    const project = overview.projects[1]!;
    const base = project.project_sessions[0]!;
    project.project_sessions = ["a", "b", "c", "d", "e"].map((id) => ({
      ...base, assignment_id: id, title: `Session ${id}`,
      live_activity: { ...base.live_activity, state: "idle" as const },
      progress: { ...base.progress, last_result_summary: id === "a" ? `Start ${"long report ".repeat(30)}end` : "Short" },
    }));
    const onToggleProject = vi.fn();
    const props = { overview, loading: false, isStale: false, onRefresh: vi.fn(), onOpenChat: vi.fn(), onToggleProject };
    const view = render(<ProjectsView {...props} expandedProjectIds={new Set()} />);
    const card = screen.getByTestId("project-row-proj_kohaku");
    expect(within(card).getAllByTestId(/^session-row-/)).toHaveLength(3);
    fireEvent.click(within(card).getByRole("button", { name: "Show 2 more" }));
    expect(onToggleProject).toHaveBeenCalledWith("proj_kohaku");

    view.rerender(<ProjectsView {...props} expandedProjectIds={new Set(["proj_kohaku"])} />);
    expect(within(card).getAllByTestId(/^session-row-/)).toHaveLength(5);
    const more = within(card).getByRole("button", { name: "Show full report" });
    expect(within(card).getByText(/^Start long report/)).toHaveClass("line-clamp-2");
    fireEvent.click(more);
    expect(within(card).getByText(/^Start long report/)).not.toHaveClass("line-clamp-2");
    expect(more).toHaveAttribute("aria-expanded", "true");
  });

  it("marks totals and rows Stale while keeping Open chat usable", () => {
    const onOpenChat = vi.fn();
    render(
      <ProjectsView
        overview={sampleOverview()}
        loading={false}
        isStale
        staleReason="disconnected"
        expandedProjectIds={new Set(["proj_acme"])}
        onToggleProject={vi.fn()}
        onRefresh={vi.fn()}
        onOpenChat={onOpenChat}
      />,
    );

    expect(screen.getByTestId("projects-stale-badge")).toHaveTextContent("Stale · Disconnected");
    expect(screen.getByTestId("projects-totals")).toHaveTextContent("2 projects · 2 running · 1 needs you · Stale");

    const openChatButton = within(screen.getByTestId("session-row-asg_research")).getByRole("button", {
      name: "Open chat",
    });
    expect(openChatButton).toBeEnabled();
    fireEvent.click(openChatButton);
    expect(onOpenChat).toHaveBeenCalledWith("websocket:acme-research", "session:asg_research");
  });

  it.each([false, true])("shows the owner store notice with cached overview=%s", (cached) => {
    const notice = "Multiple previous stores need owner review. Global memory remains excluded.";
    render(
      <ProjectsView
        overview={cached ? sampleOverview() : null}
        loading={false}
        unavailable
        isStale
        error={notice}
        onRefresh={vi.fn()}
        onOpenChat={vi.fn()}
      />,
    );
    expect(screen.getByTestId("projects-unavailable-detail")).toHaveTextContent(notice);
    if (cached) expect(screen.getByTestId("project-row-proj_acme")).toBeInTheDocument();
    else expect(screen.getByTestId("projects-unavailable")).toBeInTheDocument();
  });

  it("evicts all project rows when access is revoked", () => {
    render(
      <ProjectsView
        overview={sampleOverview()}
        loading={false}
        isStale={false}
        accessRevoked
        onRefresh={vi.fn()}
        onOpenChat={vi.fn()}
      />,
    );

    expect(screen.getByTestId("projects-revoked")).toBeInTheDocument();
    expect(screen.queryByTestId("project-row-proj_acme")).not.toBeInTheDocument();
  });
});

describe("ProjectsView detail freshness", () => {
  let visibilityDescriptor: PropertyDescriptor | undefined;
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-12-13T11:42:00Z"));
    visibilityDescriptor = Object.getOwnPropertyDescriptor(document, "visibilityState");
    Object.defineProperty(document, "visibilityState", { configurable: true, value: "visible" });
  });
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.unstubAllGlobals();
    if (visibilityDescriptor) Object.defineProperty(document, "visibilityState", visibilityDescriptor);
    else delete (document as Document & { visibilityState?: DocumentVisibilityState }).visibilityState;
  });

  function detailResponse(body: unknown, status = 200): Response {
    return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  }

  function detailFor(overview = sampleOverview()): ProjectDetailResponse {
    return {
      project: structuredClone(overview.projects[0]!), observed_at: overview.observed_at,
      freshness: overview.freshness, historical_assignments: [], mutations_enabled: true,
      decisions: [{ entry_id: "ent_detail", subject: "budget", value: "25,000", revision: 1,
        reason: null, prior_entry_id: null, updated_at: overview.observed_at }],
    };
  }

  it("uses newer overview names, counts, attention and summary after a cached project is collapsed", () => {
    const overview = sampleOverview();
    const detail = detailFor(overview);
    const fetchedAt = Date.now() - 5_000;
    const props = {
      loading: false, isStale: false, detailsByProjectId: { proj_acme: detail },
      detailFetchedAtByProjectId: { proj_acme: fetchedAt },
      onRefresh: vi.fn(), onOpenChat: vi.fn(),
    };
    const { rerender } = render(<ProjectsView {...props} overview={overview} lastUpdatedAt={fetchedAt}
      expandedProjectIds={new Set(["proj_acme"])} />);
    expect(screen.getByText("25,000")).toBeVisible();
    overview.projects[0] = { ...overview.projects[0]!, name: "Updated project", summary: "New overview summary",
      counts: { ...overview.projects[0]!.counts, active_runs: 3 }, attention_items: [], outcomes: [], project_sessions: [] };
    rerender(<ProjectsView {...props} overview={overview} lastUpdatedAt={Date.now()}
      expandedProjectIds={new Set()} />);
    const row = screen.getByTestId("project-row-proj_acme");
    expect(within(row).getByRole("heading", { name: "Updated project" })).toBeVisible();
    expect(row).toHaveTextContent("3 running");
    expect(row).toHaveTextContent("New overview summary");
    expect(within(row).queryByTestId("attention-item-att_budget")).toBeNull();
    expect(within(row).queryByText(detail.project.summary)).toBeNull();
    expect(within(row).queryByTestId("project-detail-stale-proj_acme")).toBeNull();
  });

  it("keeps overview attention controls usable when a cached detail is stale or reloading", () => {
    const overview = sampleOverview();
    const detail = detailFor(overview);
    overview.projects[0]!.attention_items = [{
      id: "att_approval", kind: "approval", project_id: "proj_acme", project_name: "Acme",
      outcome_id: "out_cost", assignment_id: "asg_research", session_key: "websocket:acme-research",
      chat_id: "acme-research", title: "Run tool", prompt: "Approve running shell command",
      created_at: "2026-12-13T11:05:00Z",
      approval_target: {
        approval_id: "apr_research_1", control_session_key: "websocket:acme-research",
        session_key: "websocket:acme-research", session_incarnation: "inc-r1", run_id: "run_r1",
        turn_id: "turn_r1", effect_id: "eff_1", generation: 1, kind: "native", tool_name: "exec",
        summary: "Run fee lookup script", command: "python lookup_fees.py",
        save_exclusion_command: null, child_id: null,
      },
    } as (typeof overview.projects)[number]["attention_items"][number]];
    const props = {
      overview, loading: false, isStale: false, lastUpdatedAt: Date.now(),
      detailsByProjectId: { proj_acme: detail },
      detailFetchedAtByProjectId: { proj_acme: Date.now() - 120_000 },
      onApproveRuntimeApproval: vi.fn(), onRefresh: vi.fn(), onOpenChat: vi.fn(),
    };
    const approve = () => within(screen.getByTestId("attention-item-att_approval"))
      .getByRole("button", { name: "Approve and continue" });
    const { rerender } = render(<ProjectsView {...props} expandedProjectIds={new Set()} />);
    expect(approve()).toBeEnabled();
    rerender(<ProjectsView {...props} expandedProjectIds={new Set(["proj_acme"])}
      detailLoadingByProjectId={{ proj_acme: true }} />);
    expect(approve()).toBeEnabled();
  });

  it("uses detail.project only when its request is at least as new as the overview", () => {
    const overview = sampleOverview();
    const detail = detailFor(overview);
    detail.project.name = "Detailed project name";
    const props = { overview, loading: false, isStale: false, detailsByProjectId: { proj_acme: detail },
      lastUpdatedAt: Date.now(), onRefresh: vi.fn(), onOpenChat: vi.fn() };
    const { rerender } = render(<ProjectsView {...props} detailFetchedAtByProjectId={{ proj_acme: Date.now() }} />);
    expect(screen.getByRole("heading", { name: "Detailed project name" })).toBeVisible();
    rerender(<ProjectsView {...props} detailFetchedAtByProjectId={{ proj_acme: Date.now() - 1 }} />);
    expect(screen.getByRole("heading", { name: "Acme" })).toBeVisible();
    expect(screen.queryByRole("heading", { name: "Detailed project name" })).toBeNull();
  });

  it.each([
    { activeRuns: 1, age: 9_999, stale: false },
    { activeRuns: 1, age: 10_000, stale: true },
    { activeRuns: 0, age: 59_999, stale: false },
    { activeRuns: 0, age: 60_000, stale: true },
  ])("marks only past-deadline details ($activeRuns active runs, $age ms old)", ({ activeRuns, age, stale }) => {
    const overview = sampleOverview();
    overview.projects[0]!.counts.active_runs = activeRuns;
    render(<ProjectsView overview={overview} loading={false} isStale={false}
      detailsByProjectId={{ proj_acme: detailFor(overview) }}
      detailFetchedAtByProjectId={{ proj_acme: Date.now() - age }}
      expandedProjectIds={new Set(["proj_acme"])}
      transport={{ requestMutation: vi.fn() }} mutationsEnabled
      onRefresh={vi.fn()} onOpenChat={vi.fn()} />);
    const marker = screen.queryByTestId("project-detail-stale-proj_acme");
    const correct = screen.getByTestId("correct-decision-btn-ent_detail");
    if (stale) {
      expect(marker).toHaveAttribute("role", "status");
      expect(marker).toHaveTextContent("These details may be out of date.");
      expect(within(marker!).getByRole("button", { name: "Refresh" })).toHaveClass("touch-target", "min-h-11");
      expect(correct).toBeDisabled();
    } else {
      expect(marker).toBeNull();
      expect(correct).toBeEnabled();
    }
  });

  it("does not show a stale marker during the first detail load", () => {
    render(<ProjectsView overview={sampleOverview()} loading={false} isStale={false}
      detailLoadingId="proj_acme" expandedProjectIds={new Set(["proj_acme"])}
      onRefresh={vi.fn()} onOpenChat={vi.fn()} />);
    expect(screen.getByText("Refreshing project details…")).toBeVisible();
    expect(screen.queryByTestId("project-detail-stale-proj_acme")).toBeNull();
  });

  function DetailsHarness() {
    const projects = useProjectsOverview({ expandedIds: new Set(["proj_acme"]) });
    return <ProjectsView {...projects} expandedProjectIds={new Set(["proj_acme"])}
      onRefresh={() => void projects.refresh({ force: true })}
      onRefreshProjectDetail={id => void projects.loadProjectDetail(id, { force: true })}
      onOpenChat={vi.fn()} transport={{ requestMutation: appRequestMutationSpy }} mutationsEnabled />;
  }

  function renderHarness() {
    const client = new KohakuClient("ws://test");
    return render(<DetailsHarness />, { wrapper: ({ children }) => (
      <ClientProvider client={client} token="tok">{children}</ClientProvider>
    ) });
  }

  it("force-refreshes expired details and removes the marker after success", async () => {
    const overview = sampleOverview();
    let resolveReload!: (response: Response) => void;
    const detailRead = vi.fn()
      .mockImplementationOnce(() => detailResponse(detailFor(overview)))
      .mockImplementationOnce(() => new Promise<Response>(resolve => { resolveReload = resolve; }));
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
      String(input).startsWith("/api/projects/overview")
        ? detailResponse(overview) : detailRead()));
    const { rerender } = renderHarness();
    await act(async () => {});
    expect(detailRead).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId("project-detail-stale-proj_acme")).toBeNull();
    expect(screen.getByTestId("correct-decision-btn-ent_detail")).toBeEnabled();
    vi.setSystemTime(Date.now() + 10_001);
    // An overview render is sufficient to re-evaluate detail age, without another detail read.
    rerender(<DetailsHarness />);
    const marker = screen.getByTestId("project-detail-stale-proj_acme");
    fireEvent.click(within(marker).getByRole("button", { name: "Refresh" }));
    expect(detailRead).toHaveBeenCalledTimes(2);
    expect(within(marker).getByRole("button", { name: "Refresh" })).toBeDisabled();
    expect(screen.getByTestId("correct-decision-btn-ent_detail")).toBeDisabled();
    await act(async () => { resolveReload(detailResponse(detailFor(overview))); });
    expect(screen.queryByTestId("project-detail-stale-proj_acme")).toBeNull();
    expect(screen.getByTestId("correct-decision-btn-ent_detail")).toBeEnabled();
  });

  it("keeps cached decisions after a failed reload, explains staleness without raw codes, and disables mutations", async () => {
    const overview = sampleOverview();
    let resolveRetry!: (response: Response) => void;
    const detailRead = vi.fn()
      .mockImplementationOnce(() => detailResponse(detailFor(overview)))
      .mockImplementationOnce(() => detailResponse({ error: "private_detail_read_failure" }, 500))
      .mockImplementationOnce(() => new Promise<Response>(resolve => { resolveRetry = resolve; }));
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
      String(input).startsWith("/api/projects/overview")
        ? detailResponse(overview) : detailRead()));
    renderHarness();
    await act(async () => {});
    // Reload fails while the cached detail is still within its freshness deadline.
    await act(async () => { window.dispatchEvent(new Event("nanobot-native-resume")); });
    expect(detailRead).toHaveBeenCalledTimes(2);
    const marker = screen.getByTestId("project-detail-stale-proj_acme");
    expect(marker).toHaveTextContent("These details may be out of date.");
    expect(screen.queryByText(/private_detail_read_failure/)).toBeNull();
    expect(screen.getByText("25,000")).toBeVisible();
    expect(screen.getByTestId("correct-decision-btn-ent_detail")).toBeDisabled();
    const menu = within(screen.getByTestId("project-row-proj_acme")).getByRole("button", { name: "More actions for Acme" });
    fireEvent.keyDown(menu, { key: "Enter" });
    for (const item of screen.getAllByRole("menuitem")) expect(item).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByRole("menuitem", { name: /^Link chat/ })).toBeInTheDocument();
    fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
    await act(async () => { fireEvent.click(within(marker).getByRole("button", { name: "Refresh" })); });
    expect(detailRead).toHaveBeenCalledTimes(3);
    expect(within(marker).getByRole("button", { name: "Refresh" })).toBeDisabled();
    expect(screen.getByTestId("correct-decision-btn-ent_detail")).toBeDisabled();
    await act(async () => { resolveRetry(detailResponse(detailFor(overview))); });
    expect(screen.queryByTestId("project-detail-stale-proj_acme")).toBeNull();
    expect(screen.getByTestId("correct-decision-btn-ent_detail")).toBeEnabled();
  });
});

describe("LiveWorkStrip", () => {
  it("renders summary counts, top attention, jump to Projects, and separate live-directions disclosure without write/routing actions", () => {
    const onOpenProjects = vi.fn();
    const onOpenChat = vi.fn();
    render(
      <LiveWorkStrip
        overview={sampleOverview()}
        isStale={false}
        onOpenProjects={onOpenProjects}
        onOpenChat={onOpenChat}
      />,
    );

    const strip = screen.getByTestId("live-work-strip");
    expect(strip).toHaveTextContent("2 running · 1 needs you");
    expect(strip).toHaveTextContent("Acme: Budget choice");
    expect(screen.queryByTestId("live-work-strip-details")).not.toBeInTheDocument();

    fireEvent.click(within(strip).getByRole("button", { name: "Show live directions" }));
    const details = screen.getByTestId("live-work-strip-details");
    expect(details).toHaveTextContent("Checking support fees");
    expect(details).toHaveTextContent("Running · direction unavailable");
    expect(details).toHaveTextContent("External wait: Waiting for a paired phone");
    expect(within(details).queryByRole("button", { name: /send|approve|route|answer/i })).not.toBeInTheDocument();

    fireEvent.click(within(details).getAllByRole("button", { name: "Open chat" })[0]!);
    expect(onOpenChat).toHaveBeenCalledWith("websocket:acme-drafting");
  });
});

describe("Projects Mobile read bridge", () => {
  afterEach(() => resetMobileRuntime());

  function encode(value: unknown): string {
    return btoa(JSON.stringify(value));
  }

  function installBridge(responses: Record<string, MobileHttpResponse>) {
    const request = vi.fn(async (input: { path: string }) => {
      const response = responses[input.path];
      if (!response) throw new Error(`unexpected mobile path: ${input.path}`);
      return response;
    });
    const runtime: MobileRuntime = {
      transport: {} as MobileRuntime["transport"],
      request,
      handshake: async () => ({}),
      read: async () => ({}),
      onEvent: async () => () => undefined,
      createWebSocket: () => ({}) as WebSocket,
      recover: async () => undefined,
      renew: async () => undefined,
    };
    installMobileRuntime(runtime);
    return request;
  }

  it("routes GET /api/projects/overview and GET /api/projects/{id} through mobile_api and passes 401/503 statuses", async () => {
    const overviewPath = "/mobile/v1/api?path=" + encodeURIComponent("/api/projects/overview?include_archived=false");
    const detailPath = "/mobile/v1/api?path=" + encodeURIComponent("/api/projects/proj_acme?include_history=true");
    const deniedPath = "/mobile/v1/api?path=" + encodeURIComponent("/api/projects/overview");
    const unavailPath = "/mobile/v1/api?path=" + encodeURIComponent("/api/projects/proj_503");

    const request = installBridge({
      [overviewPath]: {
        requestId: 1,
        status: 200,
        headers: {},
        bodyBase64: encode(sampleOverview()),
      },
      [detailPath]: {
        requestId: 2,
        status: 200,
        headers: {},
        bodyBase64: encode({ project: sampleOverview().projects[0], historical_assignments: [] }),
      },
      [deniedPath]: {
        requestId: 3,
        status: 401,
        headers: {},
        bodyBase64: encode({ error: "unauthorized" }),
      },
      [unavailPath]: {
        requestId: 4,
        status: 503,
        headers: {},
        bodyBase64: encode({ error: "projects_unavailable" }),
      },
    });

    const ovRes = await fetchWithTimeout("/api/projects/overview?include_archived=false");
    expect(ovRes.status).toBe(200);
    await expect(ovRes.json()).resolves.toMatchObject({ active_run_count: 2 });
    expect(request).toHaveBeenCalledWith({
      operation: "mobile_api",
      method: "GET",
      path: overviewPath,
    });

    const detRes = await fetchWithTimeout("/api/projects/proj_acme?include_history=true");
    expect(detRes.status).toBe(200);
    await expect(detRes.json()).resolves.toMatchObject({ project: { id: "proj_acme" } });

    const deniedRes = await fetchWithTimeout("/api/projects/overview");
    expect(deniedRes.status).toBe(401);

    const unavailRes = await fetchWithTimeout("/api/projects/proj_503");
    expect(unavailRes.status).toBe(503);
  });

  it("preserves the owner store notice through the existing mobile read bridge", async () => {
    const detail = "Multiple previous stores need owner review. Global memory remains excluded.";
    const path = "/mobile/v1/api?path=" + encodeURIComponent("/api/projects/overview");
    installBridge({
      [path]: {
        requestId: 1,
        status: 503,
        headers: {},
        bodyBase64: encode({ error: "projects_unavailable", detail }),
      },
    });
    await expect(fetchProjectsOverview("token")).rejects.toMatchObject({ status: 503, message: detail });
  });

  it("uses standard dispatch for owner mobile reads when negotiated", async () => {
    const dispatchPath = "/mobile/v1/dispatch?path=" + encodeURIComponent("/api/projects/overview");
    const request = installBridge({
      [dispatchPath]: {
        requestId: 1,
        status: 200,
        headers: {},
        bodyBase64: encode(sampleOverview()),
      },
    });
    setMobileOwnerCapability(true);
    setMobileStandardDispatchCapability(true);

    const res = await fetchWithTimeout("/api/projects/overview");
    expect(res.status).toBe(200);
    expect(request).toHaveBeenCalledWith({
      operation: "mobile_dispatch",
      method: "GET",
      path: dispatchPath,
    });
  });
});

describe("Kohaku Home, Projects navigation, and Chats + separation", () => {
  beforeEach(() => {
    window.localStorage.removeItem("kohaku:dismissed-work-proposals:v1");
    appMockSessions = [];
    appSidebarState = {};
    appHomeMessages = [];
    appProposalOverview = null;
    appConnectSpy.mockReset();
    appCreateChatSpy.mockReset();
    appDeleteChatSpy.mockReset();
    appSendMessageSpy.mockReset();
    appSendLiveApprovalDecisionSpy.mockReset();
    appSetSidebarStateSpy.mockReset().mockImplementation(async (state: SidebarStatePayload) => state);
    appRequestMutationSpy.mockReset();
    window.history.replaceState(null, "", "/");

    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/webui/sidebar-state") {
        return new Response(JSON.stringify(appSidebarState), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.startsWith("/api/projects/overview")) {
        return new Response(JSON.stringify(appProposalOverview ?? sampleOverview()), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/workspaces") {
        return new Response(JSON.stringify({
          schema_version: 2,
          default_access_mode: "full",
          default_scope: {
            project_path: "/agent/home",
            project_name: "Agent home",
            access_mode: "full",
            restrict_to_workspace: false,
          },
          controls: {
            can_change_project: true,
            can_use_full_access: true,
            permission_v2: true,
          },
        }), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url === "/api/settings") {
        return new Response(JSON.stringify({
          agent: {
            model: "openai/gpt-4o",
            provider: "auto",
            resolved_provider: "openai",
            has_api_key: true,
            model_preset: "default",
            max_tokens: 8192,
            context_window_tokens: 65536,
            temperature: 0.1,
            reasoning_effort: null,
            timezone: "UTC",
            tool_hint_max_length: 40,
          },
          model_presets: [{
            name: "default",
            label: "Default",
            active: true,
            is_default: true,
            model: "openai/gpt-4o",
            provider: "openai",
            resolved_provider: "openai",
            max_tokens: 8192,
            context_window_tokens: 65536,
            temperature: 0.1,
            reasoning_effort: null,
          }],
          model_call_order: [],
          model_call_order_editable: false,
          providers: [{ name: "openai", label: "OpenAI", configured: true }],
          web_search: { provider: "duckduckgo", max_results: 5, timeout: 30, providers: [] },
          web: {
            enable: true,
            search: { max_results: 5, timeout: 30 },
            fetch: { use_jina_reader: true, provider: "auto" },
            browser: { cdp_url: "", attached: false, pin_tab: false, session: "", launch_command: "", launch_wait_seconds: 5 },
          },
          image_generation: { enabled: false, provider: "", provider_configured: false, model: "", default_aspect_ratio: "1:1", default_image_size: "1K", max_images_per_turn: 1, save_dir: "", providers: [] },
          runtime: { config_path: "", workspace_path: "/agent/home", gateway_host: "127.0.0.1", gateway_port: 8765, heartbeat: { enabled: false, interval_s: 60 }, dream: { schedule: "" }, unified_session: false },
          advanced: { restrict_to_workspace: false, ssrf_whitelist_count: 0, webui_allow_local_service_access: false, webui_default_access_mode: "full", private_service_protection_enabled: false, mcp_server_count: 0, exec_enabled: true },
          requires_restart: false,
        }), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (/\/api\/sessions\/[^/]+\/webui-thread/.test(url)) {
        return new Response(JSON.stringify({
          view: "history",
          schemaVersion: 3,
          sessionKey: "websocket:home-1",
          messages: (url.indexOf(encodeURIComponent("websocket:home-1")) >= 0) ? appHomeMessages : [],
        }), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      return new Response("{}", { status: 404, headers: { "Content-Type": "application/json" } });
    }));
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  function seedHomeProposal(): WorkProposalPayload {
    appSidebarState = { home_session_key: "websocket:home-1" };
    appMockSessions = [{
      key: "websocket:home-1", channel: "websocket", chatId: "home-1",
      title: "Kohaku Home", preview: "", createdAt: "2026-12-13T11:00:00Z",
      updatedAt: "2026-12-13T11:00:00Z",
    }];
    const overview = sampleOverview();
    overview.top_attention = null;
    const project = overview.projects[0];
    const outcome = project.outcomes[0];
    const assignment = outcome.sessions.find(row => row.assignment_id === "asg_drafting")!;
    assignment.assignment_revision = 2;
    assignment.dispatch_capabilities = { start: true, steer: true, next_turn: true };
    const proposal: WorkProposalPayload = {
      proposal_id: "prop_from_home", presentation_id: null, mode: "reuse_idle", executable_in_inc3: false,
      project_id: project.id, project_name: project.name, outcome_id: outcome.id,
      outcome_objective: outcome.objective, destination_assignment_id: assignment.assignment_id,
      destination_session_key: assignment.session_key, destination_label: "Drafting", role: "writing",
      instruction: "Draft the cost section", source_evidence: [], model_choice: {
        preset: "strata", provider: "lm_studio", model: "qwen", locality: "local",
        reasoning_effort: null, config_fingerprint: "fingerprint", scope: "this_action",
        locality_disclosure: "Local model", matches_requested_locality: true,
      },
      workspace_scope: { folder_path: null, shared_context_summary: "Project decisions", grants_new_access: false },
      fit_rationale: "Idle worker", warnings: [], clarification_prompt: null, owner_action_hint: null,
      step_id: "prop_from_home", step_revision: 1, assignment_revision: 2,
      required_inputs: { budget_ceiling: 2 }, expected_origin: assignment.origin,
      target_run_id: null, target_turn_id: null, predecessor_turn_id: null,
    };
    appProposalOverview = overview;
    appHomeMessages = [{
      id: "tool-proposal", role: "tool", kind: "trace", content: "Proposed work", createdAt: 1,
      toolEvents: [{ call_id: "call-proposal", name: "propose_work_action", phase: "end", result: JSON.stringify(proposal) }],
    }];
    return proposal;
  }

  it("keeps same-role requests separate after refresh and explains a missing predecessor", async () => {
    const p = { ...seedHomeProposal(), managed: true };
    const overview = appProposalOverview!;
    const transport = { requestMutation: vi.fn().mockResolvedValue({ state: "sending" }) };
    const props = { transport, isStale: false, onOpenProjects: vi.fn(), onOpenChat: vi.fn() };
    const second = { ...p, step_id: "prop_b", proposal_id: "prop_b", work_summary: "Review estimates", instruction: "Review the cost estimates." };
    const blocked = { ...p, mode: "queue_next_turn" as const, proposal_id: "prop_c",
      blocked_reason: "No verified predecessor turn is available.", instruction: "Follow up" };
    const view = (items: WorkProposalPayload[]) => <HomeView {...props} layout="rail"
      overview={{ ...overview, work_proposals: items }} />;
    const { rerender } = render(view([p, second, blocked]));
    rerender(view([p, second, blocked]));
    expect(screen.getByText(blocked.blocked_reason)).toBeVisible();
    const buttons = screen.getAllByRole("button", { name: "Accept" });
    expect(buttons).toHaveLength(2);
    fireEvent.click(buttons[0]);
    await waitFor(() => expect(transport.requestMutation).toHaveBeenCalledTimes(1));
    rerender(view([second, blocked]));
    expect(screen.getByText("Review estimates")).toBeVisible();
    expect(screen.getByRole("button", { name: "Accept" })).toBeEnabled();
  });

  it("distinguishes approval waits from running sessions and keeps unknown mobile status visible", () => {
    const overview = sampleOverview();
    overview.work_proposals = [];
    const rows = overview.projects[0].outcomes[0].sessions;
    rows[1].live_activity.state = "waiting_approval";
    const props = { overview, isStale: false, onOpenProjects: vi.fn(), onOpenChat: vi.fn() };
    const { rerender } = render(<HomeView {...props} layout="rail" />);
    expect(screen.getByText(/1 running/)).toBeVisible();
    expect(screen.getByText("Needs tool approval")).toBeVisible();
    rows[0].live_activity.state = "unknown";
    rerender(<HomeView {...props} layout="pill" />);
    expect(screen.getByText(/Status unknown/)).toBeVisible();
    expect(screen.queryByText(/All idle/)).toBeNull();
  });

  it("surfaces every owner request, puts live work first, and keeps results of unsuccessful runs", () => {
    const overview = sampleOverview();
    overview.work_proposals = [];
    const [acme, kohaku] = overview.projects;
    const [research, drafting] = acme.outcomes[0].sessions;
    const csv = kohaku.project_sessions[0];
    acme.project_sessions = [];
    acme.outcomes[0].sessions = [
      { ...research, assignment_id: "failed", title: "Crawl", live_activity: { ...research.live_activity, state: "idle" },
        progress: { ...research.progress, settlement_status: "failed", last_result_summary: "Fetched 40 pages" } },
      { ...research, assignment_id: "review", title: "Fees", live_activity: { ...research.live_activity, state: "idle" },
        attention: { ...research.attention, needs_review_reason: "Budget changed" } },
      research,
      drafting,
    ];
    kohaku.project_sessions = [{ ...csv, live_activity: { ...csv.live_activity, state: "idle" } }];
    const empty = { ...kohaku, id: "proj_empty", name: "Empty", project_sessions: [], outcomes: [], summary: "Nothing linked" };
    overview.projects = [empty, kohaku, acme];
    const onOpenChat = vi.fn();
    render(<HomeView overview={overview} isStale={false} onOpenProjects={vi.fn()} onOpenChat={onOpenChat} layout="rail" />);

    // The question stays visible although the session is running.
    expect(screen.getByText("Needs your answer: Choose a budget for the cost section")).toBeVisible();
    expect(screen.getByText("Needs your review")).toBeVisible();
    expect(screen.getByText("Budget changed")).toBeVisible();
    expect(screen.getByText("Last report: Fetched 40 pages")).toBeVisible();
    expect(screen.getAllByRole("heading", { level: 3 }).map(h => h.textContent)).toEqual(["Acme", "Kohaku", "Empty"]);
    const states = screen.getAllByRole("button").map(b => b.getAttribute("data-state")).filter(Boolean);
    expect(states).toEqual(["review", "running", "running", "failed", "covered"]);
    fireEvent.click(screen.getByText("Crawl"));
    expect(onOpenChat).toHaveBeenCalledWith(research.session_key);
  });

  it("folds older finished sessions and shows requests for projects outside the loaded page", () => {
    const p = { ...seedHomeProposal(), managed: true };
    const overview = sampleOverview();
    const csv = overview.projects[1].project_sessions[0];
    overview.projects = [{ ...overview.projects[1], project_sessions: [1, 2, 3, 4, 5].map(day => ({
      ...csv, assignment_id: `done_${day}`, title: `Done ${day}`,
      live_activity: { ...csv.live_activity, state: "idle" as const },
      progress: { ...csv.progress, last_settled_at: `2026-12-0${day}T10:00:00Z` },
    })) }];
    overview.needs_attention_count = 0;
    overview.work_proposals = [{ ...p, project_id: "proj_far", project_name: "Far project", work_summary: "Remote request" }];
    render(<HomeView overview={overview} isStale={false} onOpenProjects={vi.fn()} onOpenChat={vi.fn()} layout="rail" />);

    expect(screen.getByRole("heading", { name: "Far project" })).toBeVisible();
    expect(screen.getByText("Remote request")).toBeVisible();
    // Its project cannot be checked, so it is withheld rather than counted as ready to accept.
    expect(screen.queryByRole("button", { name: "Accept" })).toBeNull();
    expect(screen.queryByText(/needs? you/)).toBeNull();
    expect(screen.getByText("Done 5")).toBeVisible();
    expect(screen.queryByText("Done 1")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Show 3 more" }));
    expect(screen.getByText("Done 1")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Show fewer" }));
    expect(screen.queryByText("Done 1")).toBeNull();
  });

  it("does not report idle or empty work before the first overview arrives", () => {
    const props = { overview: null, isStale: false, onOpenProjects: vi.fn(), onOpenChat: vi.fn(), layout: "rail" as const };
    const { rerender } = render(<HomeView {...props} />);
    expect(screen.getByText("Loading…")).toBeVisible();
    expect(screen.queryByText("All idle")).toBeNull();
    expect(screen.queryByText("No active projects.")).toBeNull();
    rerender(<HomeView {...props} accessRevoked />);
    expect(screen.getByText("You no longer have access to project status.")).toBeVisible();
    expect(screen.queryByText("Loading…")).toBeNull();
  });

  it.each([
    { label: "missing control chat", controlSessionKey: "", failure: null, missing: true },
    { label: "empty websocket chat", controlSessionKey: "websocket:", failure: null, missing: true },
    { label: "send failure", controlSessionKey: "websocket:acme-research", failure: new Error("Connection closed"), missing: false },
    { label: "success", controlSessionKey: "websocket:acme-research", failure: null, missing: false },
  ])("refreshes Projects and surfaces approval errors through App after $label", async ({ controlSessionKey, failure, missing }) => {
    appProposalOverview = sampleOverview();
    const project = appProposalOverview.projects[0]!;
    project.attention_items = [{
      ...project.attention_items[0]!,
      id: "att_runtime",
      kind: "approval",
      approval_target: {
        approval_id: "apr_app",
        control_session_key: controlSessionKey,
        session_key: "websocket:acme-research",
        session_incarnation: "inc-r1",
        run_id: "run_r1",
        turn_id: "turn_r1",
        effect_id: "eff_1",
        generation: 1,
        kind: "native",
        tool_name: "exec",
        summary: "Run fee lookup script",
        command: "python lookup_fees.py",
        save_exclusion_command: null,
        child_id: null,
      },
    }];
    appSendLiveApprovalDecisionSpy.mockImplementation(async () => {
      if (failure) throw failure;
      project.attention_items = [];
      return null;
    });
    render(<App />);
    const sidebar = await screen.findByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "Projects" }));
    const card = await screen.findByTestId("attention-item-att_runtime");
    const approve = within(card).getByRole("button", { name: "Approve and continue" });
    await waitFor(() => expect(approve).toBeEnabled());
    const overviewReadCount = () => vi.mocked(fetch).mock.calls.filter(
      ([input]) => String(input).startsWith("/api/projects/overview"),
    ).length;
    const readsBefore = overviewReadCount();
    fireEvent.click(approve);

    if (missing || failure) {
      expect(await within(card).findByRole("alert")).toHaveTextContent(missing
        ? "This approval can't be answered from Projects. Open the chat to answer it."
        : "Couldn't send your decision. Try again, or open the chat to answer it.");
      await waitFor(() => expect(approve).toBeEnabled());
    } else {
      await waitFor(() => expect(screen.queryByTestId("attention-item-att_runtime")).not.toBeInTheDocument());
      expect(screen.queryByTestId("attention-approval-error-att_runtime")).not.toBeInTheDocument();
    }
    await waitFor(() => expect(overviewReadCount()).toBeGreaterThan(readsBefore));
    expect(appSendLiveApprovalDecisionSpy).toHaveBeenCalledTimes(missing ? 0 : 1);
    if (!missing) {
      expect(appSendLiveApprovalDecisionSpy).toHaveBeenCalledWith("acme-research", {
        approval_id: "apr_app", decision: "approve", session_key: "websocket:acme-research",
        session_incarnation: "inc-r1", run_id: "run_r1", turn_id: "turn_r1",
        effect_id: "eff_1", generation: 1,
      });
    }
  });

  it("renders a confirmable card from the saved Home tool result and refreshes after a single owner dispatch", async () => {
    const proposal = seedHomeProposal();
    appRequestMutationSpy.mockResolvedValue({
      operation_id: "op-confirmed", action_id: "act-confirmed", project_id: proposal.project_id,
      assignment_id: proposal.destination_assignment_id, session_key: proposal.destination_session_key,
      mode: "start", status: "authorized", replayed: false,
      delivery_label: "Start authorized · awaiting worker", hold_reason: null, review_flagged: false,
      destination_label: "Drafting", model_label: "strata (Local)", overlap_warning: null,
      receipt: { receipt_id: "r", admitted_turn_id: null, followup_id: null },
    });
    render(<App />);
    const home = await screen.findByTestId("home-work-proposals");
    const confirm = await within(home).findByRole("button", { name: "Send to Drafting" });
    await waitFor(() => expect(confirm).toBeEnabled());
    expect(appRequestMutationSpy).not.toHaveBeenCalled();
    const readsBefore = vi.mocked(fetch).mock.calls.filter(([input]) => String(input).startsWith("/api/projects/overview")).length;
    fireEvent.click(confirm);
    await waitFor(() => expect(screen.queryByTestId("home-work-proposals")).toBeNull());
    expect(appRequestMutationSpy).toHaveBeenCalledTimes(1);
    expect(appRequestMutationSpy).toHaveBeenCalledWith("projects.dispatch.confirm", expect.objectContaining({
      operation_id: expect.stringMatching(/^op_/), step_id: proposal.step_id,
      step_revision: proposal.step_revision, assignment_revision: 2, expected_origin: proposal.expected_origin,
    }), expect.any(Number));
    await waitFor(() => expect(vi.mocked(fetch).mock.calls.filter(([input]) => String(input).startsWith("/api/projects/overview")).length).toBeGreaterThan(readsBefore));
    act(() => window.dispatchEvent(new Event("focus")));
    act(() => window.dispatchEvent(new Event("nanobot-native-resume")));
    expect(appRequestMutationSpy).toHaveBeenCalledTimes(1);
  });

  it("keeps the Home proposal under its project and shares dismiss across Projects and Home", async () => {
    seedHomeProposal();
    render(<App />);
    await screen.findByTestId("home-work-proposals");
    const sidebar = await screen.findByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "Projects" }));
    const row = await screen.findByTestId("project-row-proj_acme");
    fireEvent.click(within(row).getByRole("button", { name: /^Acme/ }));
    const projectCard = await within(row).findByTestId("work-proposal-card-prop_from_home");
    expect(projectCard).toHaveTextContent("Draft the cost section");
    expect(within(screen.getByTestId("project-row-proj_kohaku")).queryByTestId("work-proposal-card-prop_from_home")).toBeNull();
    fireEvent.click(within(projectCard).getByRole("button", { name: "Dismiss proposal" }));
    expect(within(row).queryByTestId("work-proposal-card-prop_from_home")).toBeNull();
    fireEvent.click(within(sidebar).getByRole("button", { name: "Kohaku" }));
    await waitFor(() => expect(screen.queryByTestId("home-work-proposals")).toBeNull());
    expect(appRequestMutationSpy).not.toHaveBeenCalled();
  });

  it.each(["outcome", "assignment"])("uses the current overview to mark a stale %s even when cached project details still match", revision => {
    const proposal = seedHomeProposal();
    const overview = appProposalOverview!;
    const detail: ProjectDetailResponse = {
      observed_at: overview.observed_at, freshness: overview.freshness,
      project: structuredClone(overview.projects[0]), historical_assignments: [], mutations_enabled: true,
    };
    if (revision === "outcome") overview.projects[0].outcomes[0].held = true;
    else overview.projects[0].outcomes[0].sessions.find(row => row.assignment_id === "asg_drafting")!.assignment_revision = 3;
    render(<ProjectsView overview={overview} proposals={[proposal]} loading={false} isStale={false}
      detailsByProjectId={{ proj_acme: detail }} expandedProjectIds={new Set(["proj_acme"])}
      transport={{ requestMutation: appRequestMutationSpy }} mutationsEnabled
      onRefresh={vi.fn()} onOpenChat={vi.fn()} />);
    const card = screen.getByTestId("work-proposal-card-prop_from_home");
    expect(within(card).getByTestId("work-proposal-stale")).toBeVisible();
    const confirm = within(card).getByRole("button", { name: "Send to Drafting" });
    expect(confirm).toBeDisabled();
    fireEvent.click(confirm);
    expect(appRequestMutationSpy).not.toHaveBeenCalled();
  });

  it("loads saved Home proposals using the existing history read when Projects opens directly", async () => {
    seedHomeProposal();
    window.history.replaceState(null, "", "/#/projects");
    render(<App />);
    const row = await screen.findByTestId("project-row-proj_acme");
    fireEvent.click(within(row).getByRole("button", { name: /^Acme/ }));
    expect(await within(row).findByTestId("work-proposal-card-prop_from_home")).toHaveTextContent("Draft the cost section");
    expect(vi.mocked(fetch).mock.calls.some(([input]) => String(input).indexOf("websocket%3Ahome-1/webui-thread") >= 0)).toBe(true);
    expect(appRequestMutationSpy).not.toHaveBeenCalled();
  });

  it.each(["outcome", "assignment"])("disables a proposal with a stale %s and refresh never confirms it", async revision => {
    seedHomeProposal();
    const outcome = appProposalOverview!.projects[0].outcomes[0];
    if (revision === "outcome") outcome.held = true;
    else outcome.sessions.find(row => row.assignment_id === "asg_drafting")!.assignment_revision = 3;
    render(<App />);
    const home = await screen.findByTestId("home-work-proposals");
    expect(await within(home).findByTestId("work-proposal-stale")).toHaveTextContent("ask Home for a new proposal");
    const confirm = within(home).getByRole("button", { name: "Send to Drafting" });
    expect(confirm).toBeDisabled();
    fireEvent.click(confirm);
    fireEvent.click(within(home).getByRole("button", { name: "Refresh" }));
    await waitFor(() => expect(confirm).toBeDisabled());
    expect(appRequestMutationSpy).not.toHaveBeenCalled();
  });

  it("never creates a session when viewing Home or Projects, lazily allocates Home once on first input in Sandbox, and keeps Chats + separate", async () => {
    appCreateChatSpy
      .mockResolvedValueOnce("home-1")
      .mockResolvedValueOnce("manual-1");

    render(<App />);
    await waitFor(() => expect(appConnectSpy).toHaveBeenCalled());

    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    expect(within(sidebar).getByRole("button", { name: "Kohaku" })).toHaveAttribute("aria-current", "page");
    expect(await screen.findByTestId("live-work-strip")).toHaveTextContent("2 running · 1 needs you");

    // Home uses Sandbox default indicator (never Full access).
    expect(await screen.findByTestId("home-sandbox-indicator")).toHaveTextContent("Sandbox");
    expect(screen.queryByRole("button", { name: /Workspace access mode: Full access/i })).not.toBeInTheDocument();

    // Viewing Projects creates zero sessions.
    fireEvent.click(within(sidebar).getByRole("button", { name: "Projects" }));
    expect(await screen.findByTestId("projects-view")).toBeVisible();
    expect(appCreateChatSpy).not.toHaveBeenCalled();

    // Expand Acme in Projects, then navigate back to Home: still zero sessions created.
    const acmeRow = screen.getByTestId("project-row-proj_acme");
    fireEvent.click(within(acmeRow).getByRole("button", { name: /^Acme/ }));
    expect(within(acmeRow).getByText("Checking support fees")).toBeInTheDocument();

    fireEvent.click(within(sidebar).getByRole("button", { name: "Kohaku" }));
    expect(appCreateChatSpy).not.toHaveBeenCalled();

    // Returning to Projects preserves Acme's expanded disclosure state.
    fireEvent.click(within(sidebar).getByRole("button", { name: "Projects" }));
    expect(within(screen.getByTestId("project-row-proj_acme")).getByText("Checking support fees")).toBeInTheDocument();

    // Return to Kohaku Home and send first user input -> allocates Home once in Sandbox & records home_session_key.
    fireEvent.click(within(sidebar).getByRole("button", { name: "Kohaku" }));
    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "Hello Kohaku Home" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(appCreateChatSpy).toHaveBeenCalledTimes(1));
    expect(appCreateChatSpy.mock.calls[0]?.[0]).toMatchObject({
      access_mode: "restricted",
      restrict_to_workspace: true,
    });
    await waitFor(() => expect(appSetSidebarStateSpy).toHaveBeenCalledWith(
      expect.objectContaining({ home_session_key: "websocket:home-1" }),
      expect.any(String),
    ));

    // Clicking Chats + opens a separate manual new chat (not Home) with full access controls.
    fireEvent.click(within(sidebar).getByTestId("sidebar-new-manual-chat"));
    await waitFor(() => expect(screen.queryByTestId("live-work-strip")).not.toBeInTheDocument());
    expect(screen.queryByTestId("home-sandbox-indicator")).not.toBeInTheDocument();
    expect(await screen.findByRole("button", { name: /Workspace access mode:/i })).toBeInTheDocument();

    // Sending in manual chat creates manual-1 without overwriting home_session_key.
    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "Manual chat task" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expect(appCreateChatSpy).toHaveBeenCalledTimes(2));
    const lastSidebarSave = appSetSidebarStateSpy.mock.calls.at(-1)?.[0] as SidebarStatePayload | undefined;
    expect(lastSidebarSave?.home_session_key).toBe("websocket:home-1");

    // The Kohaku nav item returns to the Home conversation (websocket:home-1).
    fireEvent.click(within(sidebar).getByRole("button", { name: "Kohaku" }));
    await waitFor(() => expect(window.location.hash).toBe("#/chat/websocket%3Ahome-1"));

    // Cmd/Ctrl+Shift+O stays "new chat" even with SuperAgent enabled.
    act(() => {
      fireEvent.keyDown(window, { key: "O", shiftKey: true, metaKey: true });
    });
    await waitFor(() => expect(window.location.hash).toBe("#/new"));
    expect(within(sidebar).getByRole("button", { name: "Kohaku" })).not.toHaveAttribute("aria-current");
    expect(screen.queryByTestId("live-work-strip")).not.toBeInTheDocument();
  });

  it("reopens archived Home via Kohaku button and never inherits a worker folder or Full access", async () => {
    appMockSessions = [
      {
        key: "websocket:home-1",
        channel: "websocket",
        chatId: "home-1",
        createdAt: "2026-12-13T10:00:00Z",
        updatedAt: "2026-12-13T10:00:00Z",
        title: "Kohaku Home",
        preview: "Home conversation",
      },
      {
        key: "websocket:worker-1",
        channel: "websocket",
        chatId: "worker-1",
        createdAt: "2026-12-13T10:01:00Z",
        updatedAt: "2026-12-13T10:01:00Z",
        title: "Worker chat",
        preview: "Worker task",
        workspaceScope: {
          project_path: "/workspaces/acme",
          project_name: "Acme",
          access_mode: "full",
          restrict_to_workspace: false,
        },
      },
    ];
    appSidebarState = {
      schema_version: 1,
      pinned_keys: [],
      archived_keys: ["websocket:home-1"],
      session_order: [],
      title_overrides: {},
      project_name_overrides: {},
      tags_by_key: {},
      collapsed_groups: {},
      home_session_key: "websocket:home-1",
      view: {
        density: "comfortable",
        show_previews: false,
        show_timestamps: false,
        show_archived: false,
        sort: "updated_desc",
      },
    };

    render(<App />);
    await waitFor(() => expect(appConnectSpy).toHaveBeenCalled());

    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    // Archived Home is hidden from the sidebar list, but clicking Kohaku still opens Home.
    expect(within(sidebar).queryByText("Kohaku Home")).not.toBeInTheDocument();

    // Open worker chat (which has /workspaces/acme + Full access), then click Kohaku -> Home never inherits worker's folder or Full access.
    fireEvent.click(within(sidebar).getByText("Worker chat"));
    await waitFor(() => expect(window.location.hash).toBe("#/chat/websocket%3Aworker-1"));

    fireEvent.click(within(sidebar).getByRole("button", { name: "Kohaku" }));
    await waitFor(() => expect(window.location.hash).toBe("#/chat/websocket%3Ahome-1"));
    expect(screen.getByTestId("home-sandbox-indicator")).toHaveTextContent("Sandbox");

    // Clicking Back from Projects returns cleanly and restores focus to the trigger control.
    const projectsButton = within(sidebar).getByRole("button", { name: "Projects" });
    projectsButton.focus();
    fireEvent.click(projectsButton);
    expect(await screen.findByTestId("projects-view")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    await waitFor(() => expect(window.location.hash).toBe("#/chat/websocket%3Ahome-1"));
    expect(document.activeElement).toBe(projectsButton);
  });

  it("starts a new Kohaku conversation and lets the previous one be deleted from Chats", async () => {
    appMockSessions = [
      {
        key: "websocket:home-1",
        channel: "websocket",
        chatId: "home-1",
        createdAt: "2026-12-13T10:00:00Z",
        updatedAt: "2026-12-13T10:00:00Z",
        title: "Kohaku Home",
        preview: "Home conversation",
      },
    ];
    appSidebarState = {
      schema_version: 1,
      pinned_keys: [],
      archived_keys: [],
      session_order: [],
      title_overrides: {},
      project_name_overrides: {},
      tags_by_key: {},
      collapsed_groups: {},
      home_session_key: "websocket:home-1",
      view: {
        density: "comfortable",
        show_previews: false,
        show_timestamps: false,
        show_archived: false,
        sort: "updated_desc",
      },
    };
    window.location.hash = "#/chat/websocket%3Ahome-1";

    render(<App />);
    await waitFor(() => expect(appConnectSpy).toHaveBeenCalled());

    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    // The current Kohaku conversation is reached from the Kohaku button, not the Chats list.
    expect(within(sidebar).queryByRole("button", {
      name: "Topic actions for Kohaku Home",
    })).not.toBeInTheDocument();

    fireEvent.click(await within(sidebar).findByTestId("sidebar-new-kohaku-conversation"));
    await waitFor(() => {
      const lastSidebarSave = appSetSidebarStateSpy.mock.calls.at(-1)?.[0] as SidebarStatePayload | undefined;
      expect(lastSidebarSave?.home_session_key).toBeNull();
    });
    expect(window.location.hash).not.toMatch(/^#\/chat\//);
    expect(await screen.findByTestId("live-work-strip")).toBeInTheDocument();
    expect(appCreateChatSpy).not.toHaveBeenCalled();

    // The previous conversation is now an ordinary chat that can be deleted.
    const actionsBtn = await within(sidebar).findByRole("button", {
      name: "Topic actions for Kohaku Home",
    });
    fireEvent.pointerDown(actionsBtn, { button: 0, ctrlKey: false });
    fireEvent.click(actionsBtn);
    fireEvent.click(await screen.findByRole("menuitem", { name: "Delete" }));
    fireEvent.click(await screen.findByRole("button", { name: "Delete" }));

    await waitFor(() => expect(appDeleteChatSpy).toHaveBeenCalledWith("websocket:home-1"));
    const lastSidebarSave = appSetSidebarStateSpy.mock.calls.at(-1)?.[0] as SidebarStatePayload | undefined;
    expect(lastSidebarSave?.home_session_key).toBeNull();
  });
});

describe("ProjectsView Increment 2 owner mutations", () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  function sampleInc2Overview(): ProjectsOverviewResponse {
    const base = sampleOverview();
    const acme = base.projects[0]!;
    acme.attention_items = [
      {
        ...acme.attention_items[0]!,
        question_entry_id: "ent_q1",
        question_revision: 1,
        question_subject: "budget_ceiling",
        recipient_label: "Drafting",
        amount_or_value: "RM 25,000",
        choices: [
          { id: "opt_25k", label: "RM 25,000", value: "RM 25,000" },
          { id: "opt_20k", label: "RM 20,000", value: "RM 20,000" },
        ],
        allow_custom_answer: true,
      },
      {
        id: "att_approval",
        kind: "approval",
        project_id: "proj_acme",
        project_name: "Acme",
        outcome_id: "out_cost",
        assignment_id: "asg_research",
        session_key: "websocket:acme-research",
        chat_id: "acme-research",
        title: "Run tool",
        prompt: "Approve running shell command",
        created_at: "2026-12-13T11:05:00Z",
        approval_target: {
          approval_id: "apr_research_1",
          control_session_key: "websocket:acme-research",
          session_key: "websocket:acme-research",
          session_incarnation: "inc-r1",
          run_id: "run_r1",
          turn_id: "turn_r1",
          effect_id: "eff_1",
          generation: 1,
          kind: "native",
          tool_name: "exec",
          summary: "Run fee lookup script",
          command: "python lookup_fees.py",
          save_exclusion_command: null,
          child_id: null,
        },
      },
    ];
    acme.outcomes[0]!.outcome_revision = 2;
    acme.outcomes[0]!.readiness_label = "Budget saved · waiting for comparison";
    acme.outcomes[0]!.flagged_review_count = 1;
    acme.outcomes[0]!.sessions[1]!.assignment_revision = 3;
    acme.outcomes[0]!.sessions[1]!.origin_status = "origin_reset";
    acme.outcomes[0]!.sessions[1]!.can_reconnect = true;
    acme.outcomes[0]!.sessions[1]!.current_live_origin = {
      store_identity: "store-1",
      session_key: "websocket:acme-drafting",
      incarnation: "inc-d2",
      generation: 2,
    };
    return base;
  }

  function sampleInc2Detail(overview = sampleInc2Overview()): ProjectDetailResponse {
    return {
      observed_at: "2026-12-13T11:42:00Z",
      freshness: overview.freshness,
      project: overview.projects[0]!,
      historical_assignments: [],
      mutations_enabled: true,
      decisions: [
        {
          entry_id: "ent_d1",
          subject: "budget_ceiling",
          value: "RM 25,000",
          revision: 1,
          reason: "Initial target",
          prior_entry_id: null,
          updated_at: "2026-12-13T11:10:00Z",
        },
      ],
      flagged_results: [
        {
          entry_id: "ent_draft_v3",
          assignment_id: "asg_drafting",
          summary: "Draft v3 needs review",
          stale_reason: "Budget ceiling changed after draft v3 was produced",
          superseded_subject: "budget_ceiling",
          used_revision: 1,
          current_revision: 2,
        },
      ],
      shared_artifacts: [
        {
          id: "shart_1",
          target_assignment_id: "asg_drafting",
          label: "Comparison v2",
          byte_size: 2048,
          media_type: "text/markdown",
          status: "active",
          created_at: "2026-12-13T11:20:00Z",
        },
      ],
    };
  }

  function manageView() {
    const overview = sampleInc2Overview();
    const detail = sampleInc2Detail(overview);
    const requestMutation = vi.fn().mockResolvedValue({ purged: true });
    const props = {
      overview, loading: false, isStale: false,
      detailsByProjectId: { proj_acme: detail },
      expandedProjectIds: new Set(["proj_acme"]),
      onRefresh: vi.fn(), onOpenChat: vi.fn(), onMutated: vi.fn(),
      transport: { requestMutation }, mutationsEnabled: true,
    };
    const view = render(<ProjectsView {...props} />);
    const open = () => pickFromMenu(screen.getByTestId("project-row-proj_acme"), "More actions for Acme", "Delete project…");
    return { ...view, props, requestMutation, open };
  }

  it("returns focus to the menu button after a confirmation closes", async () => {
    const { open } = manageView();
    open();
    fireEvent.keyDown(screen.getByRole("alertdialog"), { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument());
    await waitFor(() => expect(screen.getByRole("button", { name: "More actions for Acme" })).toHaveFocus());
  });

  it("purge requires the exact typed project name and submits once before refreshing", async () => {
    const { props, requestMutation, open } = manageView();
    open();
    const dialog = screen.getByRole("alertdialog", { name: "Delete this project?" });
    expect(dialog).toHaveTextContent("memory exclusions are kept");
    const input = within(dialog).getByRole("textbox", { name: "Type the project name exactly: Acme" });
    const confirm = within(dialog).getByRole("button", { name: "Delete project" });
    expect(confirm).toBeDisabled();
    fireEvent.change(input, { target: { value: "acme" } });
    expect(confirm).toBeDisabled();
    fireEvent.change(input, { target: { value: "Acme " } });
    expect(confirm).toBeDisabled();
    fireEvent.change(input, { target: { value: "Acme" } });
    expect(confirm).toBeEnabled();
    fireEvent.click(confirm);
    fireEvent.click(confirm);
    await waitFor(() => expect(props.onMutated).toHaveBeenCalledTimes(1));
    expect(requestMutation).toHaveBeenCalledTimes(1);
    expect(requestMutation).toHaveBeenCalledWith("projects.project.purge", expect.objectContaining({
      project_id: "proj_acme", confirm_name: "Acme", expected_revision: props.overview.projects[0]!.revision,
      operation_id: expect.any(String),
    }), expect.any(Number));
  });

  it("purge shows busy counts with what the owner must end first", async () => {
    const { requestMutation, open } = manageView();
    requestMutation.mockRejectedValueOnce(new ProjectMutationError(409, "project_busy", "Busy", {
      active_assignments: 2, active_dispatch_claims: 3, queued_or_held_rows: 4, incomplete_launch_reservations: 5,
    }));
    open();
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Acme" } });
    fireEvent.click(screen.getByRole("button", { name: "Delete project" }));
    expect(await screen.findByTestId("project-action-error-proj_acme"))
      .toHaveTextContent("Archive its sessions (2), withdraw dispatch claims (3) and queued or held work (4), and finish or abandon launches (5) before deleting.");
  });

  it("purge confirmation survives window focus so the owner can switch apps to copy the name", () => {
    const { requestMutation, open } = manageView();
    open();
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Acme" } });
    fireEvent(window, new Event("focus"));
    expect(screen.getByRole("button", { name: "Delete project" })).toBeEnabled();
    expect(requestMutation).not.toHaveBeenCalled();
  });

  it.each(["pageshow", "refresh", "nanobot-native-resume", "online", "nanobot:desktop-gateway-ready"])("purge confirmation is invalidated after %s and never replays", async reason => {
    const { props, rerender, requestMutation, open } = manageView();
    open();
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Acme" } });
    if (reason === "refresh") rerender(<ProjectsView {...props} isStale />);
    else fireEvent(window, new Event(reason));
    expect(screen.getByRole("button", { name: "Delete project" })).toBeDisabled();
    rerender(<ProjectsView {...props} />);
    expect(screen.getByRole("button", { name: "Delete project" })).toBeDisabled();
    expect(requestMutation).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Keep project" }));
    open();
    expect(screen.getByRole("textbox")).toHaveValue("");
  });

  it("export downloads through the authenticated client without a mutation", async () => {
    const overview = sampleInc2Overview();
    const detail = sampleInc2Detail(overview);
    const fetchMock = vi.fn().mockResolvedValue(new Response('{"format":"kohaku.project-export"}', {
      status: 200, headers: { "Content-Type": "application/json" },
    }));
    vi.stubGlobal("fetch", fetchMock);
    const createUrl = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:project-export");
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    try {
      render(<ClientProvider client={new KohakuClient({ url: "ws://test" })} token="owner-token">
        <ProjectsView overview={overview} loading={false} isStale={false}
          detailsByProjectId={{ proj_acme: detail }} expandedProjectIds={new Set(["proj_acme"])}
          mutationsEnabled onRefresh={vi.fn()} onOpenChat={vi.fn()} />
      </ClientProvider>);
      pickFromMenu(screen.getByTestId("project-row-proj_acme"), "More actions for Acme", "Export data");
      await waitFor(() => expect(click).toHaveBeenCalledTimes(1));
      expect(fetchMock).toHaveBeenCalledWith("/api/projects/export?project_id=proj_acme", expect.objectContaining({
        headers: { Authorization: "Bearer owner-token" }, cache: "no-store",
      }));
      expect(createUrl).toHaveBeenCalledWith(expect.any(Blob));
    } finally {
      click.mockRestore();
      createUrl.mockRestore();
    }
  });

  describe("archiving a session", () => {
    function archiveView(edit?: (detail: ProjectDetailResponse) => void) {
      const overview = sampleInc2Overview();
      const detail = sampleInc2Detail(overview);
      const drafting = detail.project.outcomes[0]!.sessions[1]!;
      drafting.live_activity = { ...drafting.live_activity, state: "idle" };
      edit?.(detail);
      const requestMutation = vi.fn(async (_action: string, payload?: Record<string, unknown>) => ({
        operation_id: "op", replayed: false, changed: true,
        assignment: { id: "asg_drafting", revision: Number(payload!.expected_revision) + 1, archived_at: null },
      }));
      const props = {
        overview, loading: false, isStale: false, detailsByProjectId: { proj_acme: detail },
        expandedProjectIds: new Set(["proj_acme"]), onRefresh: vi.fn(), onOpenChat: vi.fn(), onMutated: vi.fn(),
        transport: { requestMutation } as unknown as WebUIMutationTransport, mutationsEnabled: true,
      };
      const view = render(<ProjectsView {...props} />);
      const putAway = () => {
        const next = structuredClone(detail);
        const [row] = next.project.outcomes[0]!.sessions.splice(1, 1);
        next.archived_sessions = [{ ...row!, assignment_revision: 4 }];
        view.rerender(<ProjectsView {...props} detailsByProjectId={{ proj_acme: next }} />);
      };
      return { ...view, props, detail, requestMutation, putAway };
    }
    const archive = () => pickFromMenu(
      screen.getByTestId("session-row-asg_drafting"), "More actions for Drafting", "Archive");

    it("archives in one click, and Undo still works after the row has moved", async () => {
      const { props, requestMutation, putAway } = archiveView();
      archive();
      expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
      await waitFor(() => expect(props.onMutated).toHaveBeenCalledTimes(1));
      expect(requestMutation).toHaveBeenCalledWith("projects.assignment.archive", {
        project_id: "proj_acme", assignment_id: "asg_drafting", archived: true, expected_revision: 3,
        operation_id: expect.stringMatching(/^op_proj/),
      }, expect.any(Number));
      putAway();
      expect(screen.getByText("Archived Drafting.")).toBeInTheDocument();
      fireEvent.click(screen.getByRole("button", { name: "Undo" }));
      await waitFor(() => expect(props.onMutated).toHaveBeenCalledTimes(2));
      expect(requestMutation).toHaveBeenLastCalledWith("projects.assignment.archive",
        expect.objectContaining({ archived: false, expected_revision: 4 }), expect.any(Number));
      expect(screen.getByText("Restored Drafting.")).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Undo" })).not.toBeInTheDocument();
      const ids = requestMutation.mock.calls.map(call => call[1]!.operation_id);
      expect(new Set(ids).size).toBe(2);
    });

    it("lists archived sessions apart, with their chat and Restore", async () => {
      const { props, requestMutation, putAway } = archiveView();
      putAway();
      const group = screen.getByTestId("archived-sessions-proj_acme");
      expect(group).not.toHaveAttribute("open");
      expect(group).toHaveTextContent("Archived sessions (1)");
      const row = within(group).getByTestId("session-row-asg_drafting");
      expect(within(row).queryByText("Reconnect this chat")).not.toBeInTheDocument();
      fireEvent.click(within(row).getByText("Open chat"));
      expect(props.onOpenChat).toHaveBeenCalledWith("websocket:acme-drafting", "session:asg_drafting");
      fireEvent.click(within(row).getByText("Restore"));
      await waitFor(() => expect(requestMutation).toHaveBeenCalledWith("projects.assignment.archive",
        expect.objectContaining({ archived: false, expected_revision: 4 }), expect.any(Number)));
    });

    it.each(["running", "delivery"])("cannot archive with work in progress (%s)", (busy) => {
      const { requestMutation } = archiveView((detail) => {
        const row = detail.project.outcomes[0]!.sessions[1]!;
        if (busy === "running") row.live_activity.state = "running";
        else row.active_dispatches = [{ status: "queued" }] as typeof row.active_dispatches;
      });
      fireEvent.keyDown(within(screen.getByTestId("session-row-asg_drafting"))
        .getByRole("button", { name: "More actions for Drafting" }), { key: "Enter" });
      const item = screen.getByRole("menuitem", { name: /^Archive/ });
      expect(item).toHaveAttribute("aria-disabled", "true");
      expect(item).toHaveTextContent("Available when its current work is done.");
      fireEvent.click(item);
      expect(requestMutation).not.toHaveBeenCalled();
    });

    it("explains a refusal when the session started working meanwhile", async () => {
      const { props, requestMutation } = archiveView();
      requestMutation.mockRejectedValueOnce(new ProjectMutationError(409, "worker_busy", "Busy"));
      archive();
      expect(await screen.findByTestId("project-action-error-proj_acme"))
        .toHaveTextContent("Drafting still has work in progress. Try again when it is done.");
      expect(props.onMutated).not.toHaveBeenCalled();
    });
  });

  const confirmationCases = [
    {
      label: "Revoke",
      title: "Revoke this snapshot?",
      keep: "Keep snapshot",
      testId: "shared-artifact-shart_1",
      action: "projects.artifact.revoke",
      payload: { project_id: "proj_acme", artifact_id: "shart_1" },
      destructive: true,
    },
  ];

  function confirmationView(action: typeof confirmationCases[number]) {
    const overview = sampleInc2Overview();
    if (action.label === "Reopen") overview.projects[0]!.outcomes[0]!.disposition = "accepted";
    const detail = sampleInc2Detail(overview);
    const requestMutation = vi.fn().mockResolvedValue({});
    const props = {
      overview,
      loading: false,
      isStale: false,
      detailsByProjectId: { proj_acme: detail },
      expandedProjectIds: new Set(["proj_acme"]),
      onToggleProject: vi.fn(),
      onRefresh: vi.fn(),
      onOpenChat: vi.fn(),
      onMutated: vi.fn(),
      transport: { requestMutation },
      mutationsEnabled: true,
    };
    const view = render(<ProjectsView {...props} />);
    const open = () => {
      const target = screen.getByTestId(action.testId);
      fireEvent.click(within(target).getByRole("button", { name: action.label }));
    };
    open();
    return { ...view, props, detail, requestMutation, open };
  }

  describe.each(confirmationCases)("$label confirmation", (action) => {
    it("opens without sending, focuses Keep, and dismisses safely by Keep, Escape or backdrop", async () => {
      const { requestMutation, open } = confirmationView(action);
      let dialog = screen.getByRole("alertdialog", { name: action.title });
      const keep = within(dialog).getByRole("button", { name: action.keep });
      expect(keep).toHaveFocus();
      expect(keep).toHaveClass("min-h-11");
      const confirm = within(dialog).getByRole("button", { name: action.label });
      expect(confirm).toHaveClass("min-h-11");
      expect(confirm.classList.contains("bg-destructive")).toBe(action.destructive);
      if (action.label === "Revoke") expect(dialog).toHaveTextContent("Comparison v2");
      expect(requestMutation).not.toHaveBeenCalled();
      fireEvent.click(keep);
      expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
      open();
      dialog = screen.getByRole("alertdialog");
      fireEvent.keyDown(dialog, { key: "Escape" });
      expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
      open();
      fireEvent.pointerDown(document.body);
      expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
      await Promise.resolve();
      expect(requestMutation).not.toHaveBeenCalled();
    });

    it("sends the captured payload exactly once even when confirm is clicked twice", async () => {
      const { requestMutation, props } = confirmationView(action);
      let resolveMutation!: (value: object) => void;
      requestMutation.mockImplementation(() => new Promise((resolve) => { resolveMutation = resolve; }));
      const confirm = within(screen.getByRole("alertdialog")).getByRole("button", { name: action.label });
      act(() => {
        confirm.click();
        confirm.click();
      });
      expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
      expect(requestMutation).toHaveBeenCalledTimes(1);
      expect(requestMutation).toHaveBeenCalledWith(action.action, {
        ...action.payload,
        operation_id: expect.stringMatching(/^op_proj/),
      }, expect.any(Number));
      await act(async () => resolveMutation({}));
      expect(props.onMutated).toHaveBeenCalledTimes(1);
      fireEvent.focus(window);
      fireEvent(document, new Event("visibilitychange"));
      expect(requestMutation).toHaveBeenCalledTimes(1);
    });

    it("blocks a changed revision or snapshot record until closed and checked again", () => {
      const { props, detail, rerender, requestMutation } = confirmationView(action);
      const changedDetail = structuredClone(detail);
      if (action.label === "Revoke") {
        changedDetail.shared_artifacts![0]!.created_at = "2026-12-13T11:21:00Z";
      } else {
        changedDetail.project.outcomes[0]!.outcome_revision = 3;
      }
      rerender(<ProjectsView {...props} detailsByProjectId={{ proj_acme: changedDetail }} />);
      let dialog = screen.getByRole("alertdialog");
      expect(within(dialog).getByRole("button", { name: action.label })).toBeDisabled();
      expect(dialog).toHaveTextContent("This changed while you were deciding. Close and check again.");
      fireEvent.click(within(dialog).getByRole("button", { name: action.label }));
      // Even restoring the old data cannot revive this confirmation.
      rerender(<ProjectsView {...props} />);
      dialog = screen.getByRole("alertdialog");
      expect(within(dialog).getByRole("button", { name: action.label })).toBeDisabled();
      expect(requestMutation).not.toHaveBeenCalled();
    });

    it("blocks confirmation if its target disappears", () => {
      const { props, detail, rerender, requestMutation } = confirmationView(action);
      const changedDetail = structuredClone(detail);
      if (action.label === "Revoke") {
        changedDetail.shared_artifacts = [];
      } else {
        changedDetail.project.outcomes = [];
      }
      rerender(<ProjectsView {...props} detailsByProjectId={{ proj_acme: changedDetail }} />);
      const dialog = screen.getByRole("alertdialog");
      expect(within(dialog).getByRole("button", { name: action.label })).toBeDisabled();
      expect(dialog).toHaveTextContent("This changed while you were deciding. Close and check again.");
      fireEvent.click(within(dialog).getByRole("button", { name: action.label }));
      expect(requestMutation).not.toHaveBeenCalled();
    });

    it.each(["stale", "inactive"])("stays blocked after a %s view refreshes or resumes, without replaying", (state) => {
      const { props, rerender, requestMutation } = confirmationView(action);
      rerender(<ProjectsView {...props} isStale={state === "stale"} active={state !== "inactive"} />);
      let dialog = screen.getByRole("alertdialog");
      expect(within(dialog).getByRole("button", { name: action.label })).toBeDisabled();
      expect(dialog).toHaveTextContent("This changed while you were deciding. Close and check again.");
      rerender(<ProjectsView {...props} />);
      fireEvent.focus(window);
      fireEvent(document, new Event("visibilitychange"));
      dialog = screen.getByRole("alertdialog");
      expect(within(dialog).getByRole("button", { name: action.label })).toBeDisabled();
      fireEvent.click(within(dialog).getByRole("button", { name: action.label }));
      expect(requestMutation).not.toHaveBeenCalled();
    });

    it("keeps mutation errors in the project error path and preserves the operation ID on explicit retry", async () => {
      const { requestMutation, open } = confirmationView(action);
      requestMutation.mockRejectedValueOnce(new Error("Could not save this change"));
      fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: action.label }));
      expect(await screen.findByTestId("project-action-error-proj_acme")).toHaveTextContent("Could not save this change");
      expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
      const firstPayload: unknown = requestMutation.mock.calls[0]![1];
      fireEvent.focus(window);
      fireEvent(document, new Event("visibilitychange"));
      expect(requestMutation).toHaveBeenCalledTimes(1);
      open();
      expect(requestMutation).toHaveBeenCalledTimes(1);
      fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: action.label }));
      await waitFor(() => expect(requestMutation).toHaveBeenCalledTimes(2));
      expect(requestMutation.mock.calls[1]![1]).toEqual(firstPayload);
    });
  });

  it("renders WorkQuestionCard separately from runtime ApprovalRequestCard and resolves questions with stable operation_id", async () => {
    const onApproveRuntimeApproval = vi.fn();
    const transport: WebUIMutationTransport = {
      requestMutation: vi.fn(async (action, payload) => {
        if (action === "projects.question.resolve") {
          return {
            operation_id: String(payload?.operation_id ?? ""),
            replayed: false,
            question_entry_id: "ent_q1",
            decision_entry_id: "ent_d1",
            decision_subject: "budget_ceiling",
            decision_revision: 1,
            decision_value: String(payload?.answer_value ?? ""),
            readiness_label: "Ready to draft costs",
            dispatched: false,
          };
        }
        return {};
      }),
    };

    const overview = sampleInc2Overview();
    render(
      <ProjectsView
        overview={overview}
        loading={false}
        isStale={false}
        detailsByProjectId={{ proj_acme: sampleInc2Detail(overview) }}
        expandedProjectIds={new Set(["proj_acme"])}
        onToggleProject={vi.fn()}
        onRefresh={vi.fn()}
        onOpenChat={vi.fn()}
        transport={transport}
        mutationsEnabled
        onApproveRuntimeApproval={onApproveRuntimeApproval}
      />,
    );

    const questionCard = screen.getByTestId("attention-item-att_budget");
    expect(questionCard).toHaveTextContent("For Drafting");
    fireEvent.click(within(questionCard).getByRole("button", { name: "RM 25,000" }));
    await waitFor(() => expect(transport.requestMutation).toHaveBeenCalledWith(
      "projects.question.resolve",
      expect.objectContaining({
        project_id: "proj_acme",
        question_entry_id: "ent_q1",
        expected_revision: 1,
        answer_value: "RM 25,000",
      }),
      expect.any(Number),
    ));
    expect(await within(questionCard).findByTestId("work-question-receipt")).toHaveTextContent(
      "Ready to draft costs",
    );

    // Runtime approval card stays completely separate and uses the exact approval_target.
    const approvalCard = screen.getByTestId("attention-item-att_approval");
    expect(approvalCard).toHaveTextContent("Run fee lookup script");
    expect(approvalCard).toHaveTextContent("python lookup_fees.py");
    fireEvent.click(within(approvalCard).getByRole("button", { name: "Approve and continue" }));
    expect(onApproveRuntimeApproval).toHaveBeenCalledWith(
      expect.objectContaining({ approval_id: "apr_research_1" }),
      "approve",
    );
  });

  function approvalView(
    onApproveRuntimeApproval: NonNullable<React.ComponentProps<typeof ProjectsView>["onApproveRuntimeApproval"]>,
    overview = sampleInc2Overview(),
  ) {
    return (
      <ProjectsView
        overview={overview}
        loading={false}
        isStale={false}
        onRefresh={vi.fn()}
        onOpenChat={vi.fn()}
        onApproveRuntimeApproval={onApproveRuntimeApproval}
      />
    );
  }

  it.each([
    ["Allow once", "approve"],
    ["Allow & save lookup_fees", "approve_and_save"],
    ["Deny", "deny"],
  ])("unlocks all approval buttons after %s fails without replaying the decision", async (label, decision) => {
    const onApprove = vi.fn().mockRejectedValue(new Error("Connection closed"));
    const overview = sampleInc2Overview();
    overview.projects[0]!.attention_items[1]!.approval_target!.save_exclusion_command = "lookup_fees";
    render(approvalView(onApprove, overview));
    const card = screen.getByTestId("attention-item-att_approval");

    fireEvent.click(within(card).getByRole("button", { name: label }));
    const alert = await within(card).findByRole("alert");
    expect(alert).toHaveAttribute("data-testid", "attention-approval-error-att_approval");
    expect(alert).toHaveTextContent("Couldn't send your decision. Try again, or open the chat to answer it.");
    await waitFor(() => {
      for (const button of within(card).getAllByRole("button")) expect(button).toBeEnabled();
    });
    expect(onApprove).toHaveBeenCalledTimes(1);
    expect(onApprove).toHaveBeenCalledWith(
      expect.objectContaining({ approval_id: "apr_research_1" }), decision,
    );
  });

  it("clears an approval error when retry starts and keeps it cleared after a successful retry", async () => {
    let finishRetry!: () => void;
    const onApprove = vi.fn()
      .mockRejectedValueOnce(new Error("Connection closed"))
      .mockImplementationOnce(() => new Promise<void>((resolve) => { finishRetry = resolve; }));
    render(approvalView(onApprove));
    const card = screen.getByTestId("attention-item-att_approval");
    const approve = within(card).getByRole("button", { name: "Approve and continue" });
    fireEvent.click(approve);
    await within(card).findByRole("alert");
    await waitFor(() => expect(approve).toBeEnabled());

    fireEvent.click(approve);
    expect(within(card).queryByRole("alert")).not.toBeInTheDocument();
    expect(approve).toBeDisabled();
    await act(async () => finishRetry());
    expect(within(card).queryByRole("alert")).not.toBeInTheDocument();
    expect(onApprove).toHaveBeenCalledTimes(2);
  });

  it.each([
    { status: 409, message: "Conflict", outcome: "not_applied" },
    new Error("approval_stale"),
    new Error("invalid_approval_decision"),
    { outcome: "approval_stale" },
  ])("explains a stale approval rejection without exposing reason codes (%j)", async (error) => {
    const onApprove = vi.fn().mockRejectedValue(error);
    render(approvalView(onApprove));
    const card = screen.getByTestId("attention-item-att_approval");
    const approve = within(card).getByRole("button", { name: "Approve and continue" });
    fireEvent.click(approve);
    expect(await within(card).findByRole("alert")).toHaveTextContent(
      "This approval is no longer waiting. The list has been refreshed.",
    );
    await waitFor(() => expect(approve).toBeEnabled());
    expect(onApprove).toHaveBeenCalledTimes(1);
  });

  it("shows no alert for a successful approval", async () => {
    const onApprove = vi.fn().mockResolvedValue(undefined);
    render(approvalView(onApprove));
    const card = screen.getByTestId("attention-item-att_approval");
    await act(async () => fireEvent.click(within(card).getByRole("button", { name: "Approve and continue" })));
    expect(within(card).queryByRole("alert")).not.toBeInTheDocument();
    expect(onApprove).toHaveBeenCalledTimes(1);
  });

  it("keeps approval errors and reset counters local to each item", async () => {
    const overview = sampleInc2Overview();
    const first = overview.projects[0]!.attention_items[1]!;
    overview.projects[0]!.attention_items.push({
      ...first,
      id: "att_other_approval",
      approval_target: { ...first.approval_target!, approval_id: "apr_other" },
    });
    const onApprove = vi.fn().mockRejectedValue(new Error("Connection closed"));
    render(approvalView(onApprove, overview));
    const firstCard = screen.getByTestId("attention-item-att_approval");
    const otherCard = screen.getByTestId("attention-item-att_other_approval");
    fireEvent.click(within(firstCard).getByRole("button", { name: "Approve and continue" }));
    await within(firstCard).findByRole("alert");
    expect(within(otherCard).queryByRole("alert")).not.toBeInTheDocument();
    expect(within(otherCard).getByRole("button", { name: "Approve and continue" })).toBeEnabled();
    expect(onApprove).toHaveBeenCalledTimes(1);
  });

  it("ignores a late rejection after refresh replaces the approval with a new ID", async () => {
    let rejectSend!: (error: Error) => void;
    const onApprove = vi.fn(() => new Promise<void>((_resolve, reject) => { rejectSend = reject; }));
    const { rerender } = render(approvalView(onApprove));
    fireEvent.click(within(screen.getByTestId("attention-item-att_approval")).getByRole("button", {
      name: "Approve and continue",
    }));
    const refreshed = sampleInc2Overview();
    refreshed.projects[0]!.attention_items[1]!.approval_target!.approval_id = "apr_replacement";
    rerender(approvalView(onApprove, refreshed));
    await act(async () => rejectSend(new Error("Connection closed")));
    const card = screen.getByTestId("attention-item-att_approval");
    expect(within(card).queryByRole("alert")).not.toBeInTheDocument();
    expect(within(card).getByRole("button", { name: "Approve and continue" })).toBeEnabled();
    expect(onApprove).toHaveBeenCalledTimes(1);
  });

  it("supports projects.decision.correct and flags only dependent results/sessions for review", async () => {
    const onMutated = vi.fn();
    const transport: WebUIMutationTransport = {
      requestMutation: vi.fn(async (_action, payload) => ({
        operation_id: String(payload?.operation_id ?? ""),
        replayed: false,
        prior_decision_entry_id: "ent_d1",
        decision_entry_id: "ent_d2",
        decision_subject: "budget_ceiling",
        decision_revision: 2,
        previous_value: "RM 25,000",
        decision_value: String(payload?.new_value ?? ""),
        reason: String(payload?.reason ?? ""),
        flagged_entry_ids: ["ent_draft_v3"],
        readiness_label: "Decision updated · 1 result needs review",
        dispatched: false,
      })),
    };

    const overview = sampleInc2Overview();
    render(
      <ProjectsView
        overview={overview}
        loading={false}
        isStale={false}
        detailsByProjectId={{ proj_acme: sampleInc2Detail(overview) }}
        expandedProjectIds={new Set(["proj_acme"])}
        onToggleProject={vi.fn()}
        onRefresh={vi.fn()}
        onOpenChat={vi.fn()}
        transport={transport}
        mutationsEnabled
        onMutated={onMutated}
      />,
    );

    // The flagged result says why, without revision numbers, and ONLY Drafting is badged.
    const flagged = screen.getByTestId("flagged-result-ent_draft_v3");
    expect(flagged).toHaveTextContent("Draft v3 needs review");
    expect(flagged).toHaveTextContent("Budget ceiling changed after draft v3 was produced");
    expect(flagged).not.toHaveTextContent(/\brev\b/);
    expect(screen.getByTestId("session-needs-review-badge-asg_drafting")).toBeInTheDocument();
    expect(screen.queryByTestId("session-needs-review-badge-asg_research")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("correct-decision-btn-ent_d1"));
    const form = screen.getByTestId("correct-decision-form-ent_d1");
    fireEvent.change(within(form).getByLabelText("New value"), {
      target: { value: "RM 22,000" },
    });
    fireEvent.click(within(form).getByRole("button", { name: "Save correction" }));

    await waitFor(() => expect(transport.requestMutation).toHaveBeenCalledWith(
      "projects.decision.correct",
      expect.objectContaining({
        project_id: "proj_acme",
        decision_entry_id: "ent_d1",
        expected_revision: 1,
        new_value: "RM 22,000",
      }),
      expect.any(Number),
    ));
    expect(await screen.findByTestId("project-status-proj_acme")).toHaveTextContent(
      "Decision updated · 1 result needs review",
    );
    expect(onMutated).toHaveBeenCalledWith("proj_acme");
  });

  it("handles origin_reset Reconnect this chat, reuse_denied attach with Start a new chat, outcome controls, and artifacts", async () => {
    const onStartNewChat = vi.fn();
    const transport: WebUIMutationTransport = {
      requestMutation: vi.fn(async (action, payload) => {
        if (action === "projects.assignment.attach") {
          throw new ApiError(
            409,
            JSON.stringify({
              error: "reuse_denied",
              detail: "Session has unverified or cross-project history.",
              details: { reason_code: "mixed_history", requires_fresh_session: true },
            }),
          );
        }
        return { operation_id: String(payload?.operation_id ?? ""), replayed: false };
      }),
    };

    const overview = sampleInc2Overview();
    render(
      <ProjectsView
        overview={overview}
        loading={false}
        isStale={false}
        detailsByProjectId={{ proj_acme: sampleInc2Detail(overview) }}
        expandedProjectIds={new Set(["proj_acme"])}
        onToggleProject={vi.fn()}
        onRefresh={vi.fn()}
        onOpenChat={vi.fn()}
        transport={transport}
        mutationsEnabled
        onStartNewChat={onStartNewChat}
        availableSessions={[
          { key: "websocket:acme-research", title: "Already linked" },
          { key: "websocket:mixed-chat", title: "Drafting" },
        ] as ChatSummary[]}
      />,
    );

    // 1. Reconnect this chat on origin_reset session
    const draftingRow = screen.getByTestId("session-row-asg_drafting");
    expect(draftingRow).toHaveTextContent("Chat reset (/new)");
    fireEvent.click(within(draftingRow).getByRole("button", { name: "Reconnect this chat" }));
    await waitFor(() => expect(transport.requestMutation).toHaveBeenCalledWith(
      "projects.assignment.reconnect",
      expect.objectContaining({
        project_id: "proj_acme",
        assignment_id: "asg_drafting",
        expected_revision: 3,
        new_origin: expect.objectContaining({ generation: 2, incarnation: "inc-d2" }),
      }),
      expect.any(Number),
    ));

    // 2. Attach chat -> 409 reuse_denied -> "Start a new chat" action
    const acmeRow = screen.getByTestId("project-row-proj_acme");
    pickFromMenu(acmeRow, "More actions for Acme", "Link chat");
    const chats = screen.getByTestId("link-chat-proj_acme");
    expect(within(chats).queryByRole("button", { name: "Already linked" })).not.toBeInTheDocument();
    fireEvent.click(within(chats).getByRole("button", { name: "Drafting" }));
    // The role comes from the chat name, numbered because Drafting is taken.
    await waitFor(() => expect(transport.requestMutation).toHaveBeenCalledWith(
      "projects.assignment.attach",
      expect.objectContaining({ project_id: "proj_acme", session_key: "websocket:mixed-chat", role: "Drafting 2" }),
      expect.any(Number),
    ));

    const deniedBanner = await screen.findByTestId("reuse-denied-proj_acme");
    expect(deniedBanner).toHaveTextContent("Chat contains incompatible history");
    expect(deniedBanner).not.toHaveTextContent("mixed_history");
    expect(deniedBanner).toHaveTextContent("Session has unverified or cross-project history.");
    fireEvent.click(within(deniedBanner).getByRole("button", { name: "Start a new chat" }));
    expect(onStartNewChat).toHaveBeenCalledWith(expect.objectContaining({ id: "proj_acme" }));

    // 4. Revoke shared artifact
    const artifactRow = screen.getByTestId("shared-artifact-shart_1");
    fireEvent.click(within(artifactRow).getByRole("button", { name: "Revoke" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Revoke" }));
    await waitFor(() => expect(transport.requestMutation).toHaveBeenCalledWith(
      "projects.artifact.revoke",
      expect.objectContaining({
        project_id: "proj_acme",
        artifact_id: "shart_1",
      }),
      expect.any(Number),
    ));
  });

  it("renders compact WorkQuestionCard and Reconnect this chat banners in linked chat ThreadShell via App", async () => {
    const linkedOverview = sampleInc2Overview();
    linkedOverview.projects[0]!.outcomes[0]!.sessions[1]!.open_question =
      linkedOverview.projects[0]!.attention_items[0]!;

    appMockSessions = [
      {
        key: "websocket:acme-drafting",
        channel: "websocket",
        chatId: "acme-drafting",
        createdAt: "2026-12-13T10:00:00Z",
        updatedAt: "2026-12-13T11:00:00Z",
        title: "Drafting",
        preview: "Drafting cost section",
      },
    ];
    appSidebarState = {
      schema_version: 1,
      pinned_keys: [],
      archived_keys: [],
      session_order: [],
      title_overrides: {},
      project_name_overrides: {},
      tags_by_key: {},
      collapsed_groups: {},
      home_session_key: null,
      view: {
        density: "comfortable",
        show_previews: false,
        show_timestamps: false,
        show_archived: false,
        sort: "updated_desc",
      },
    };
    window.location.hash = "#/chat/websocket%3Aacme-drafting";

    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/webui/sidebar-state") {
        return new Response(JSON.stringify(appSidebarState), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.startsWith("/api/projects/overview")) {
        return new Response(JSON.stringify(linkedOverview), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/workspaces") {
        return new Response(JSON.stringify({
          schema_version: 2,
          default_access_mode: "full",
          default_scope: {
            project_path: "/agent/home",
            project_name: "Agent home",
            access_mode: "full",
            restrict_to_workspace: false,
          },
          controls: { can_change_project: true, can_use_full_access: true, permission_v2: true },
        }), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url === "/api/settings") {
        return new Response(JSON.stringify({
          agent: { model: "openai/gpt-4o", provider: "auto", resolved_provider: "openai", has_api_key: true, model_preset: "default", max_tokens: 8192, context_window_tokens: 65536, temperature: 0.1, reasoning_effort: null, timezone: "UTC", tool_hint_max_length: 40 },
          model_presets: [{ name: "default", label: "Default", active: true, is_default: true, model: "openai/gpt-4o", provider: "openai", resolved_provider: "openai", max_tokens: 8192, context_window_tokens: 65536, temperature: 0.1, reasoning_effort: null }],
          model_call_order: [],
          model_call_order_editable: false,
          providers: [{ name: "openai", label: "OpenAI", configured: true }],
          web_search: { provider: "duckduckgo", max_results: 5, timeout: 30, providers: [] },
          web: { enable: true, search: { max_results: 5, timeout: 30 }, fetch: { use_jina_reader: true, provider: "auto" }, browser: { cdp_url: "", attached: false, pin_tab: false, session: "", launch_command: "", launch_wait_seconds: 5 } },
          image_generation: { enabled: false, provider: "", provider_configured: false, model: "", default_aspect_ratio: "1:1", default_image_size: "1K", max_images_per_turn: 1, save_dir: "", providers: [] },
          runtime: { config_path: "", workspace_path: "/agent/home", gateway_host: "127.0.0.1", gateway_port: 8765, heartbeat: { enabled: false, interval_s: 60 }, dream: { schedule: "" }, unified_session: false },
          advanced: { restrict_to_workspace: false, ssrf_whitelist_count: 0, webui_allow_local_service_access: false, webui_default_access_mode: "full", private_service_protection_enabled: false, mcp_server_count: 0, exec_enabled: true },
          requires_restart: false,
        }), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (/\/api\/sessions\/[^/]+\/webui-thread/.test(url)) {
        return new Response(JSON.stringify({
          view: "history",
          schemaVersion: 3,
          sessionKey: "websocket:acme-drafting",
          messages: [],
        }), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      return new Response("{}", { status: 404, headers: { "Content-Type": "application/json" } });
    }));

    appRequestMutationSpy.mockImplementation(async (action: string, payload?: Record<string, unknown>) => {
      if (action === "projects.question.resolve") {
        return {
          operation_id: String(payload?.operation_id ?? ""),
          replayed: false,
          question_entry_id: "ent_q1",
          decision_entry_id: "ent_d1",
          decision_subject: "budget_ceiling",
          decision_revision: 1,
          decision_value: "RM 25,000",
          readiness_label: "Budget saved · waiting for comparison",
          dispatched: false,
        };
      }
      return { operation_id: String(payload?.operation_id ?? ""), replayed: false };
    });

    render(<App />);
    await waitFor(() => expect(appConnectSpy).toHaveBeenCalled());

    const reconnectBanner = await screen.findByTestId("linked-chat-reconnect-banner");
    expect(reconnectBanner).toHaveTextContent("Acme · Drafting");
    fireEvent.click(within(reconnectBanner).getByRole("button", { name: "Reconnect this chat" }));
    await waitFor(() => expect(appRequestMutationSpy).toHaveBeenCalledWith(
      "projects.assignment.reconnect",
      expect.objectContaining({
        project_id: "proj_acme",
        assignment_id: "asg_drafting",
        expected_revision: 3,
      }),
      expect.any(Number),
    ));

    const questionBanner = await screen.findByTestId("linked-chat-work-question-banner");
    expect(questionBanner).toHaveTextContent("Choose a budget for the cost section");
    fireEvent.click(within(questionBanner).getByRole("button", { name: "RM 25,000" }));
    await waitFor(() => expect(appRequestMutationSpy).toHaveBeenCalledWith(
      "projects.question.resolve",
      expect.objectContaining({
        project_id: "proj_acme",
        question_entry_id: "ent_q1",
        expected_revision: 1,
        answer_value: "RM 25,000",
      }),
      expect.any(Number),
    ));
    expect(await within(questionBanner).findByTestId("work-question-receipt")).toHaveTextContent(
      "Saved only · nothing was auto-sent.",
    );
  });

  it("creates a project from a name and an optional folder, and offers no snapshot form", async () => {
    const transport: WebUIMutationTransport = {
      requestMutation: vi.fn(async (action, payload) => {
        if (action === "projects.project.create") {
          return {
            operation_id: String(payload?.operation_id ?? ""),
            replayed: false,
            project: {
              ...sampleOverview().projects[0]!,
              id: "proj_new",
              name: String(payload?.name ?? "New"),
            },
          };
        }
        if (action === "projects.outcome.create") {
          return {
            operation_id: String(payload?.operation_id ?? ""),
            replayed: false,
            outcome: {
              id: "out_new",
              project_id: "proj_acme",
              objective: String(payload?.objective ?? ""),
              criteria: String(payload?.criteria ?? ""),
              disposition: "open",
              held: false,
              next_action: null,
              revision: 1,
              sessions: [],
            },
          };
        }
        return { operation_id: String(payload?.operation_id ?? ""), replayed: false };
      }),
    };

    const overview = sampleInc2Overview();
    overview.projects[0]!.outcomes.push({
      id: "out_done",
      project_id: "proj_acme",
      objective: "Initial scoping",
      criteria: "",
      disposition: "accepted",
      held: false,
      next_action: null,
      revision: 4,
      sessions: [],
    });

    render(
      <ProjectsView
        overview={overview}
        loading={false}
        isStale={false}
        detailsByProjectId={{ proj_acme: sampleInc2Detail(overview) }}
        expandedProjectIds={new Set(["proj_acme"])}
        onToggleProject={vi.fn()}
        onRefresh={vi.fn()}
        onOpenChat={vi.fn()}
        transport={transport}
        mutationsEnabled
      />,
    );

    // Create project
    fireEvent.click(screen.getByRole("button", { name: "New project" }));
    const projForm = screen.getByTestId("create-project-form");
    fireEvent.change(within(projForm).getByLabelText("Project name"), {
      target: { value: "Beacon" },
    });
    expect(within(projForm).getAllByRole("textbox")).toHaveLength(1);
    fireEvent.click(within(projForm).getByRole("button", { name: "Add a folder" }));
    fireEvent.change(within(projForm).getByLabelText("Folder path"), {
      target: { value: "/workspaces/beacon" },
    });
    fireEvent.click(within(projForm).getByRole("button", { name: "Create project" }));
    await waitFor(() => expect(transport.requestMutation).toHaveBeenCalledWith(
      "projects.project.create",
      expect.objectContaining({ name: "Beacon", workspace_refs: ["/workspaces/beacon"] }),
      expect.any(Number),
    ));

    const more = within(screen.getByTestId("project-row-proj_acme")).getByRole("button", { name: "More actions for Acme" });
    fireEvent.keyDown(more, { key: "Enter" });
    expect(screen.getAllByRole("menuitem").map((item) => item.textContent)).toEqual([
      expect.stringMatching(/^Link chat/), expect.stringMatching(/^Delete project/),
    ]);
  });
});
