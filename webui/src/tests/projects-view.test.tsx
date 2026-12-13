import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LiveWorkStrip } from "@/components/projects/LiveWorkStrip";
import { ProjectsView } from "@/components/projects/ProjectsView";
import { fetchWithTimeout } from "@/lib/http";
import {
  installMobileRuntime,
  resetMobileRuntime,
  setMobileOwnerCapability,
  setMobileStandardDispatchCapability,
  type MobileHttpResponse,
  type MobileRuntime,
} from "@/lib/mobile-runtime";
import type { ProjectsOverviewResponse } from "@/lib/projects-types";
import type { ChatSummary, ConnectionStatus, SidebarStatePayload, WorkspaceScopePayload } from "@/lib/types";

const appConnectSpy = vi.fn();
const appCreateChatSpy = vi.fn();
const appDeleteChatSpy = vi.fn();
const appSendMessageSpy = vi.fn();
const appSetSidebarStateSpy = vi.fn();
let appMockSessions: ChatSummary[] = [];
let appSidebarState: SidebarStatePayload | Record<string, unknown> = {};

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
    newChat = vi.fn();
    newTemporaryChat = vi.fn();
    attach = vi.fn();
    setSidebarState = appSetSidebarStateSpy;
    setWorkspaceScope = vi.fn();
    requestMutation = vi.fn();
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

describe("ProjectsView", () => {
  it("renders Acme and Kohaku summaries and attention items even when collapsed, and renders 3 facts + truthful uncertainty when expanded", () => {
    const onOpenChat = vi.fn();
    render(
      <ProjectsView
        overview={sampleOverview()}
        loading={false}
        isStale={false}
        onRefresh={vi.fn()}
        onOpenChat={onOpenChat}
      />,
    );

    const acmeRow = screen.getByTestId("project-row-proj_acme");
    const kohakuRow = screen.getByTestId("project-row-proj_kohaku");

    // Summaries and inline owner attention items visible while collapsed.
    expect(
      within(acmeRow).getByText("Research checking support fees; Drafting waiting on budget choice."),
    ).toBeInTheDocument();
    expect(
      within(kohakuRow).getByText("CSV export testing 100,000 rows; Reconnect waiting on device."),
    ).toBeInTheDocument();
    expect(within(acmeRow).getByTestId("attention-item-att_budget")).toBeInTheDocument();
    expect(within(acmeRow).queryByText("Checking support fees")).not.toBeInTheDocument();

    // Expand Acme and Kohaku.
    fireEvent.click(within(acmeRow).getByRole("button", { name: /Acme/ }));
    fireEvent.click(within(kohakuRow).getByRole("button", { name: /Kohaku/ }));

    // Outcome + sessions + 3 facts + model/locality metadata.
    expect(within(acmeRow).getByText("Prepare cost section")).toBeInTheDocument();
    expect(within(acmeRow).getByText("Checking support fees")).toBeInTheDocument();
    expect(within(acmeRow).getByText("gemini-pro · Cloud")).toBeInTheDocument();
    expect(within(acmeRow).getByText("strata-local · Local")).toBeInTheDocument();
    expect(within(acmeRow).getByText("Running · direction unavailable")).toBeInTheDocument();
    expect(within(acmeRow).getByTestId("owner-attention-asg_drafting")).toHaveTextContent(
      "Needs you · Question: Choose a budget for the cost section",
    );

    // Kohaku project-only sessions: Activity unknown, unconfirmed settlement, external wait separated from owner attention.
    expect(within(kohakuRow).getByText("Activity unknown")).toBeInTheDocument();
    expect(within(kohakuRow).getByText(/Run ended · result unconfirmed/)).toBeInTheDocument();
    expect(within(kohakuRow).getByText("edge-model · Unknown")).toBeInTheDocument();
    expect(within(kohakuRow).getByTestId("external-wait-asg_reconnect")).toHaveTextContent(
      "External wait: Waiting for a paired phone",
    );
    expect(within(kohakuRow).queryByTestId("owner-attention-asg_reconnect")).not.toBeInTheDocument();

    // Open chat works directly.
    fireEvent.click(within(screen.getByTestId("session-row-asg_research")).getByRole("button", { name: "Open chat" }));
    expect(onOpenChat).toHaveBeenCalledWith("websocket:acme-research", "session:asg_research");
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

    fireEvent.click(within(strip).getByRole("button", { name: "Projects" }));
    expect(onOpenProjects).toHaveBeenCalledTimes(1);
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
    appMockSessions = [];
    appSidebarState = {};
    appConnectSpy.mockReset();
    appCreateChatSpy.mockReset();
    appDeleteChatSpy.mockReset();
    appSendMessageSpy.mockReset();
    appSetSidebarStateSpy.mockReset().mockImplementation(async (state: SidebarStatePayload) => state);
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
        return new Response(JSON.stringify(sampleOverview()), {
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
          messages: [],
        }), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      return new Response("{}", { status: 404, headers: { "Content-Type": "application/json" } });
    }));
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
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
    fireEvent.click(within(acmeRow).getByRole("button", { name: /Acme/ }));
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

    // Pressing Cmd/Ctrl+Shift+O returns to Home conversation (websocket:home-1).
    act(() => {
      fireEvent.keyDown(window, { key: "O", shiftKey: true, metaKey: true });
    });
    await waitFor(() => expect(window.location.hash).toBe("#/chat/websocket%3Ahome-1"));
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

  it("clears home_session_key and shows empty Home when Home conversation is deleted", async () => {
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
    const actionsBtn = await within(sidebar).findByRole("button", {
      name: "Topic actions for Kohaku Home",
    });
    fireEvent.pointerDown(actionsBtn, { button: 0, ctrlKey: false });
    fireEvent.click(actionsBtn);
    const deleteItem = await screen.findByRole("menuitem", { name: "Delete" });
    fireEvent.click(deleteItem);

    const confirmBtn = await screen.findByRole("button", { name: "Delete" });
    fireEvent.click(confirmBtn);

    await waitFor(() => expect(appDeleteChatSpy).toHaveBeenCalledWith("websocket:home-1"));
    await waitFor(() => expect(window.location.hash).toBe("#/new"));
    const lastSidebarSave = appSetSidebarStateSpy.mock.calls.at(-1)?.[0] as SidebarStatePayload | undefined;
    expect(lastSidebarSave?.home_session_key).toBeNull();
    expect(await screen.findByTestId("live-work-strip")).toBeInTheDocument();
    expect(appCreateChatSpy).not.toHaveBeenCalled();
  });
});
