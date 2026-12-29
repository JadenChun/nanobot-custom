import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import i18n from "@/i18n";
import type { ProjectsInvalidatedEvent, ProjectsOverviewResponse, SessionAssignmentRowPayload } from "@/lib/projects-types";
import type {
  ChatSummary,
  ConnectionStatus,
  SessionAutomationJob,
  SidebarStatePayload,
  WorkspaceScopePayload,
} from "@/lib/types";

const connectSpy = vi.fn();
const retrySpy = vi.fn();
const refreshSpy = vi.fn();
const createChatSpy = vi.fn().mockResolvedValue("chat-1");
const deleteChatSpy = vi.fn();
const getSessionAutomationsSpy = vi.fn<(key: string) => Promise<SessionAutomationJob[]>>();
const toggleThemeSpy = vi.fn();
const updateUrlSpy = vi.fn();
const attachSpy = vi.fn();
const setSidebarStateSpy = vi.fn();
const requestMutationSpy = vi.fn();
const setWorkspaceScopeSpy = vi.fn();
const discardTemporaryChatSpy = vi.fn();
const newTemporaryChatSpy = vi.fn<() => Promise<string>>();
const sendMessageSpy = vi.fn();
const statusHandlers = new Set<(status: ConnectionStatus) => void>();
const projectsInvalidatedHandlers = new Set<(event: ProjectsInvalidatedEvent) => void>();
const runStatusHandlers = new Set<(chatId: string, startedAt: number | null) => void>();
const sessionUpdateHandlers = new Set<(
  chatId: string,
  scope?: string,
  workspaceScope?: WorkspaceScopePayload,
) => void>();
const sidebarStateUpdateHandlers = new Set<(state: SidebarStatePayload) => void>();
let mockSessions: ChatSummary[] = [];
let mockSessionsLoading = false;
let mockConnectionStatus: ConnectionStatus = "idle";
const HERO_GREETING_PATTERN =
  /What should we work on\?|Where should we start\?|What are we building today\?|What should we tackle together\?/;

function setNavigatorPlatform(platform: string): void {
  Object.defineProperty(window.navigator, "platform", {
    configurable: true,
    value: platform,
  });
}

function jsonResponse(body: unknown): Response {
  return {
    ok: true,
    status: 200,
    json: async () => body,
  } as Response;
}

function mockFetchRoutes(routes: Record<string, unknown>): void {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const route = routes[String(input)];
      const body =
        typeof route === "function"
          ? await (route as () => unknown | Promise<unknown>)()
          : route;
      return body === undefined
        ? ({ ok: false, status: 404, json: async () => ({}) } as Response)
        : jsonResponse(body);
    }),
  );
}

function baseSettingsPayload() {
  return {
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
      provider: "auto",
      max_tokens: 8192,
      context_window_tokens: 65536,
      temperature: 0.1,
      reasoning_effort: null,
    }],
    model_call_order: [],
    model_call_order_editable: false,
    providers: [],
    web_search: {
      provider: "duckduckgo",
      api_key_hint: null,
      base_url: null,
      max_results: 5,
      timeout: 30,
      providers: [{ name: "duckduckgo", label: "DuckDuckGo", credential: "none" }],
    },
    web: {
      enable: true,
      proxy: null,
      user_agent: null,
      search: { max_results: 5, timeout: 30 },
      fetch: { use_jina_reader: true, provider: "auto" },
      browser: {
        cdp_url: "",
        attached: false,
        target: "auto",
        desktop_available: false,
        pin_tab: true,
        session: "default",
        launch_command: "",
        launch_wait_seconds: 20,
      },
    },
    image_generation: {
      enabled: false,
      provider: "openrouter",
      provider_configured: false,
      model: "openai/gpt-5.4-image-2",
      default_aspect_ratio: "1:1",
      default_image_size: "1K",
      max_images_per_turn: 4,
      save_dir: "generated",
      providers: [],
    },
    runtime: {
      config_path: "/tmp/config.json",
      workspace_path: "/tmp/workspace",
      gateway_host: "127.0.0.1",
      gateway_port: 18790,
      heartbeat: {
        enabled: true,
        interval_s: 1800,
      },
      dream: {
        schedule: "every 2h",
      },
      unified_session: false,
    },
    advanced: {
      restrict_to_workspace: false,
      webui_allow_local_service_access: true,
      webui_default_access_mode: "default",
      private_service_protection_enabled: true,
      ssrf_whitelist_count: 0,
      mcp_server_count: 0,
      exec_enabled: true,
      exec_sandbox: null,
      exec_path_prepend_set: false,
      exec_path_append_set: false,
    },
    requires_restart: false,
  };
}

vi.mock("@/hooks/useSessions", async (importOriginal) => {
  const React = await import("react");
  const actual = await importOriginal<typeof import("@/hooks/useSessions")>();
  return {
    ...actual,
    useSessions: () => {
      const listedSessions = mockSessions;
      const [sessions, setSessions] = React.useState(listedSessions);
      React.useEffect(() => setSessions(listedSessions), [listedSessions]);
      return {
        sessions,
        loading: mockSessionsLoading,
        error: null,
        refresh: refreshSpy,
        createChat: async (scope?: WorkspaceScopePayload | null) => {
          const chatId = await createChatSpy(scope);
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
        getSessionAutomations: getSessionAutomationsSpy,
        deleteChat: async (key: string, options?: { deleteAutomations?: boolean }) => {
          if (options === undefined) await deleteChatSpy(key);
          else await deleteChatSpy(key, options);
          setSessions((prev: ChatSummary[]) => prev.filter((s) => s.key !== key));
          return { deleted: true };
        },
      };
    },
  };
});

vi.mock("@/hooks/useTheme", async () => {
  const React = await import("react");
  return {
    ThemeProvider: ({ children }: { children: React.ReactNode }) =>
      React.createElement(React.Fragment, null, children),
    useTheme: () => ({
      theme: "light" as const,
      toggle: toggleThemeSpy,
    }),
    useThemeValue: () => "light" as const,
  };
});

vi.mock("@/lib/bootstrap", () => ({
  BootstrapAuthRequiredError: class BootstrapAuthRequiredError extends Error {
    constructor(message = "bootstrap authentication required") {
      super(message);
      this.name = "BootstrapAuthRequiredError";
    }
  },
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
    get status(): ConnectionStatus {
      return mockConnectionStatus;
    }
    defaultChatId: string | null = null;
    connect = connectSpy;
    retry = retrySpy;
    onStatus = (handler: (status: ConnectionStatus) => void) => {
      statusHandlers.add(handler);
      return () => statusHandlers.delete(handler);
    };
    onProjectsInvalidated = (handler: (event: ProjectsInvalidatedEvent) => void) => {
      projectsInvalidatedHandlers.add(handler);
      return () => projectsInvalidatedHandlers.delete(handler);
    };
    onRuntimeModelUpdate = () => () => {};
    onError = () => () => {};
    onChat = () => () => {};
    onSessionUpdate = (handler: (
      chatId: string,
      scope?: string,
      workspaceScope?: WorkspaceScopePayload,
    ) => void) => {
      sessionUpdateHandlers.add(handler);
      return () => sessionUpdateHandlers.delete(handler);
    };
    onSidebarStateUpdate = (handler: (state: SidebarStatePayload) => void) => {
      sidebarStateUpdateHandlers.add(handler);
      return () => sidebarStateUpdateHandlers.delete(handler);
    };
    onSettingsUpdated = () => () => {};
    onComputerUse = () => () => {};
    subscribeComputerUse = () => () => {};
    onRunStatus = (handler: (chatId: string, startedAt: number | null) => void) => {
      runStatusHandlers.add(handler);
      return () => runStatusHandlers.delete(handler);
    };
    onTaskNotification = () => () => {};
    getRunStartedAt = () => null;
    getRunTurnId = () => null;
    getRunGeneration = () => 0;
    canReconcileCanonicalCompletion = () => false;
    hasUnsettledRun = () => false;
    hasUnknownMessageSend = () => false;
    getGoalState = () => undefined;
    sendMessage = sendMessageSpy;
    newChat = vi.fn();
    newTemporaryChat = newTemporaryChatSpy;
    attach = attachSpy;
    setSidebarState = setSidebarStateSpy;
    setWorkspaceScope = setWorkspaceScopeSpy;
    requestMutation = requestMutationSpy;
    discardTemporaryChat = discardTemporaryChatSpy;
    close = vi.fn();
    updateUrl = updateUrlSpy;
    updateMaxFrameBytes = vi.fn();
  }

  return { ...actual, KohakuClient: MockClient };
});

import {
  BootstrapAuthRequiredError,
  deriveWsUrl,
  fetchBootstrap,
} from "@/lib/bootstrap";
import App from "@/App";

describe("App layout", () => {
  beforeEach(async () => {
    await i18n.changeLanguage("en");
    mockSessions = [];
    mockSessionsLoading = false;
    mockConnectionStatus = "idle";
    connectSpy.mockClear();
    retrySpy.mockClear();
    updateUrlSpy.mockClear();
    refreshSpy.mockReset();
    createChatSpy.mockClear();
    deleteChatSpy.mockReset();
    getSessionAutomationsSpy.mockReset().mockResolvedValue([]);
    toggleThemeSpy.mockReset();
    attachSpy.mockReset();
    setSidebarStateSpy.mockReset().mockImplementation(
      async (state: SidebarStatePayload) => state,
    );
    requestMutationSpy.mockReset();
    setWorkspaceScopeSpy.mockReset();
    discardTemporaryChatSpy.mockReset();
    let temporaryChatCounter = 0;
    newTemporaryChatSpy.mockImplementation(async () => (
      `00000000-0000-4000-8000-${String(++temporaryChatCounter).padStart(12, "0")}`
    ));
    sendMessageSpy.mockReset();
    statusHandlers.clear();
    projectsInvalidatedHandlers.clear();
    runStatusHandlers.clear();
    sessionUpdateHandlers.clear();
    sidebarStateUpdateHandlers.clear();
    window.history.replaceState(null, "", "/");
    Reflect.deleteProperty(window, "nanobotHost");
    setNavigatorPlatform("Linux x86_64");
    localStorage.removeItem("nanobot-webui.sidebar");
    localStorage.removeItem("nanobot-webui.sidebar-width");
    localStorage.removeItem("nanobot-webui.sidebar.completed-runs.v1");
    localStorage.removeItem("nanobot-webui.sidebar.session-updates.v1");
    localStorage.removeItem("nanobot-webui.restartStartedAt");
    localStorage.removeItem("nanobot-webui.restartRoute");
    vi.mocked(fetchBootstrap).mockReset().mockResolvedValue({
      token: "tok",
      api_token: "api-tok",
      ws_path: "/",
      expires_in: 300,
    });
    vi.mocked(deriveWsUrl).mockReset().mockReturnValue("ws://test");
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 404,
      }),
    );
  });

  afterEach(() => {
    cleanup();
    Reflect.deleteProperty(window, "nanobotHost");
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it.each(["error", "closed", "reconnecting", "open"] as const)(
    "handles verified desktop gateway recovery while the WebSocket is %s",
    async (status) => {
      const { unmount } = render(<App />);
      await waitFor(() => expect(connectSpy).toHaveBeenCalledOnce());
      mockConnectionStatus = status;
      const notifyGatewayReady = () => {
        window.dispatchEvent(new Event("nanobot:desktop-gateway-ready"));
      };

      act(notifyGatewayReady);
      expect(retrySpy).toHaveBeenCalledTimes(status === "open" ? 0 : 1);

      unmount();
      act(notifyGatewayReady);
      expect(retrySpy).toHaveBeenCalledTimes(status === "open" ? 0 : 1);
    },
  );

  it("shows the auth form without an invalid-password error on first load", async () => {
    vi.mocked(fetchBootstrap).mockRejectedValueOnce(
      new Error("bootstrap failed: HTTP 401"),
    );

    render(<App />);

    expect(await screen.findByRole("heading", { level: 1, name: "Password" }))
      .toBeInTheDocument();
    const password = screen.getByLabelText("Password");
    expect(password).toHaveAttribute(
      "autocomplete",
      "current-password",
    );
    expect(password).not.toHaveAttribute("placeholder");
    expect(screen.queryByText("Authentication required")).not.toBeInTheDocument();
    expect(
      screen.queryByText("Incorrect password. Try again."),
    ).not.toBeInTheDocument();
    expect(connectSpy).not.toHaveBeenCalled();
  });

  it("toggles password visibility without changing the password", async () => {
    vi.mocked(fetchBootstrap).mockRejectedValueOnce(
      new Error("bootstrap failed: HTTP 401"),
    );
    const user = userEvent.setup();

    render(<App />);

    const password = await screen.findByLabelText("Password");
    await user.type(password, "correct horse battery staple");
    expect(password).toHaveAttribute("type", "password");

    await user.click(screen.getByRole("button", { name: "Show password" }));

    expect(password).toHaveAttribute("type", "text");
    expect(password).toHaveValue("correct horse battery staple");
    const hidePassword = screen.getByRole("button", { name: "Hide password" });
    expect(hidePassword).toHaveFocus();

    await user.click(hidePassword);

    expect(password).toHaveAttribute("type", "password");
    expect(password).toHaveValue("correct horse battery staple");
    expect(screen.getByRole("button", { name: "Show password" })).toHaveFocus();
  });

  it("explains and focuses an empty auth password", async () => {
    vi.mocked(fetchBootstrap).mockRejectedValue(
      new Error("bootstrap failed: HTTP 401"),
    );

    render(<App />);

    const password = await screen.findByLabelText("Password");
    const connect = screen.getByRole("button", { name: "Connect" });
    expect(connect).toBeEnabled();
    fireEvent.click(connect);

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Enter your password.",
    );
    expect(password).toHaveAttribute("aria-invalid", "true");
    expect(password).toHaveAttribute("aria-describedby", "webui-auth-error");
    expect(password).toHaveFocus();
    expect(fetchBootstrap).toHaveBeenCalledTimes(1);
  });

  it("shows the auth form when bootstrap does not issue an API token", async () => {
    vi.mocked(fetchBootstrap).mockRejectedValueOnce(
      new BootstrapAuthRequiredError(
        "bootstrap authentication required: missing api_token",
      ),
    );

    render(<App />);

    expect(await screen.findByRole("heading", { level: 1, name: "Password" }))
      .toBeInTheDocument();
    expect(
      screen.queryByText("Incorrect password. Try again."),
    ).not.toBeInTheDocument();
    expect(connectSpy).not.toHaveBeenCalled();
  });

  it("shows an invalid-password error after a submitted password is rejected", async () => {
    vi.mocked(fetchBootstrap).mockRejectedValue(
      new Error("bootstrap failed: HTTP 401"),
    );

    render(<App />);

    const password = await screen.findByLabelText("Password");
    fireEvent.change(password, { target: { value: "wrong-password" } });
    fireEvent.click(screen.getByRole("button", { name: "Connect" }));

    const retryPassword = await screen.findByLabelText("Password");
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Incorrect password. Try again.",
    );
    expect(retryPassword).toHaveAttribute("aria-invalid", "true");
    expect(retryPassword).toHaveFocus();
    expect(fetchBootstrap).toHaveBeenLastCalledWith("", "wrong-password");
    expect(connectSpy).not.toHaveBeenCalled();
  });

  it("keeps sidebar layout out of the main thread width contract", async () => {
    const { container } = render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());

    const main = container.querySelector("main");
    expect(main).toBeInTheDocument();
    expect(main).not.toHaveAttribute("style");
    expect(screen.getByTestId("sidebar-brand-row")).toHaveClass("pt-3");
    expect(screen.getByTestId("sidebar-brand-mark")).not.toHaveClass("mt-5");
    expect(screen.getByRole("button", { name: "Collapse sidebar" })).toHaveClass("mt-1");

    const asideClassNames = Array.from(container.querySelectorAll("aside")).map(
      (el) => el.className,
    );
    expect(asideClassNames.some((cls) => cls.includes("min-[900px]:block"))).toBe(true);
  });

  it("uses one main landmark and a page heading in desktop settings", async () => {
    mockFetchRoutes({ "/api/settings": baseSettingsPayload() });
    const { container } = render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "Settings" }));

    await act(async () => {
      await import("@/components/settings/SettingsView");
    });

    expect(
      screen.getByRole("navigation", { name: "Settings sections" }),
    ).toBeInTheDocument();
    const backButton = screen.getByRole("button", { name: "Back to chat" });
    expect(backButton.closest("aside")).toHaveClass("pt-4", "lg:pt-4");
    expect(backButton).not.toHaveClass("-ml-1");
    expect(container.querySelectorAll("main")).toHaveLength(1);
    expect(screen.getByRole("heading", { level: 1, name: "Settings" })).toBeInTheDocument();
  });

  it("opens the full Models settings directly from the first-run prompt", async () => {
    const user = userEvent.setup();
    const base = baseSettingsPayload();
    mockFetchRoutes({
      "/api/settings": {
        ...base,
        agent: {
          ...base.agent,
          model: "",
          resolved_provider: "",
          has_api_key: false,
          model_preset: "",
        },
        model_presets: [],
        model_call_order: [],
      },
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    await user.click(await screen.findByRole("button", { name: "Choose your AI" }));

    expect(
      await screen.findByRole("navigation", { name: "Settings sections" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Model providers")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add your own model provider" }))
      .toBeInTheDocument();
    expect(screen.queryByRole("dialog", { name: "Choose your AI" })).not.toBeInTheDocument();
  });

  it("places Automations in the main sidebar and moves Apps and Skills into Settings", async () => {
    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    const searchButton = within(sidebar).getByRole("button", { name: "Search" });
    const automationsButton = within(sidebar).getByRole("button", { name: "Automations" });

    expect(within(sidebar).queryByRole("button", { name: "Apps" })).not.toBeInTheDocument();
    expect(within(sidebar).queryByRole("button", { name: "Skills" })).not.toBeInTheDocument();
    expect(
      searchButton.compareDocumentPosition(automationsButton) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it("highlights the blank new-topic destination immediately", async () => {
    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    const newTopicButton = within(sidebar).getByRole("button", { name: "New topic" });

    expect(newTopicButton).toHaveAttribute("aria-current", "page");
    expect(newTopicButton).not.toHaveClass("bg-sidebar-accent");
    expect(newTopicButton).toHaveClass("transition-[width,padding,color]");
    expect(within(sidebar).getByTestId("actions-selection-highlight")).toHaveAttribute(
      "data-active-id",
      "new-chat",
    );
  });

  it("opens and edits a saved topic before the sidebar returns without enabling a draft send", async () => {
    const key = "websocket:linked-topic";
    const path = `#/chat/${encodeURIComponent(key)}`;
    mockSessionsLoading = true;
    window.history.replaceState(null, "", path);
    mockFetchRoutes({
      [`/api/sessions/${encodeURIComponent(key)}/webui-thread?limit=40&direction=latest&view=history`]: {
        view: "history",
        schemaVersion: 3,
        sessionKey: key,
        messages: [{ id: "saved", role: "assistant", content: "Saved topic reply", createdAt: 1 }],
      },
    });
    const { rerender } = render(<App />);

    expect(await screen.findByText("Saved topic reply")).toBeVisible();
    const input = screen.getByRole("textbox", { name: "Message input" });
    expect(input).toBeEnabled();
    fireEvent.change(input, { target: { value: "start a reply before the list settles" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(sendMessageSpy).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Send message" })).toBeDisabled();
    expect(window.location.hash).toBe(path);
    expect(createChatSpy).not.toHaveBeenCalled();

    mockSessions = [{
      key, channel: "websocket", chatId: "linked-topic", title: "Linked topic",
      preview: "", createdAt: null, updatedAt: null,
    }];
    rerender(<App />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Send message" })).toBeEnabled());
    expect(screen.getByRole("textbox", { name: "Message Linked topic" })).toBe(input);
    expect(input).toHaveValue("start a reply before the list settles");
  });

  it("uses one app-owned settings request while opening and switching saved chats", async () => {
    const first = "websocket:catalog-first";
    const second = "websocket:catalog-second";
    mockSessions = [
      { key: first, chatId: "catalog-first", title: "First topic" },
      { key: second, chatId: "catalog-second", title: "Second topic" },
    ].map((row) => ({ ...row, channel: "websocket", preview: "", createdAt: null, updatedAt: null }));
    window.history.replaceState(null, "", `#/chat/${encodeURIComponent(first)}`);
    let releaseSettings!: (payload: ReturnType<typeof baseSettingsPayload>) => void;
    const pendingSettings = new Promise<ReturnType<typeof baseSettingsPayload>>((resolve) => {
      releaseSettings = resolve;
    });
    const readSettings = vi.fn(() => pendingSettings);
    const history = (key: string, content: string) => ({
      view: "history", schemaVersion: 3, sessionKey: key,
      messages: [{ role: "assistant", id: key, content, createdAt: 1 }],
    });
    mockFetchRoutes({
      "/api/settings": readSettings,
      [`/api/sessions/${encodeURIComponent(first)}/webui-thread?limit=40&direction=latest&view=history`]:
        history(first, "First saved reply"),
      [`/api/sessions/${encodeURIComponent(second)}/webui-thread?limit=40&direction=latest&view=history`]:
        history(second, "Second saved reply"),
    });

    render(<App />);
    expect(await screen.findByText("First saved reply")).toBeVisible();
    expect(readSettings).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "Second topic" }));
    expect(await screen.findByText("Second saved reply")).toBeVisible();
    await act(async () => releaseSettings(baseSettingsPayload()));
    expect(readSettings).toHaveBeenCalledTimes(1);
  });

  it("keeps a just-created topic route while the session list catches up", async () => {
    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const firstMessage = "keep this first turn visible";
    fireEvent.change(screen.getByRole("textbox", { name: "Message input" }), {
      target: { value: firstMessage },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(createChatSpy).toHaveBeenCalledTimes(1));
    await waitFor(() =>
      expect(window.location.hash).toBe(
        `#/chat/${encodeURIComponent("websocket:chat-1")}`,
      ),
    );
    expect(await screen.findByText(firstMessage)).toBeInTheDocument();
  });

  it("creates a new temporary chat from the hero each time", async () => {
    const { unmount } = render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    expect(within(sidebar).queryByRole("button", { name: "Temporary chat" })).not.toBeInTheDocument();
    const firstToggle = screen.getByRole("button", { name: "Temporary chat" });
    expect(firstToggle).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(firstToggle);
    expect(firstToggle).toHaveAttribute("aria-pressed", "true");
    expect(window.location.hash).toBe("");

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "first private message" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(window.location.hash).toMatch(/^#\/temporary\/[0-9a-f-]+$/));
    const firstHash = window.location.hash;
    expect(firstHash).toMatch(/^#\/temporary\/[0-9a-f-]+$/);
    expect(screen.queryByRole("button", { name: "Temporary chat" })).not.toBeInTheDocument();
    expect(createChatSpy).not.toHaveBeenCalled();

    fireEvent.click(within(sidebar).getByRole("button", { name: "New topic" }));
    expect(discardTemporaryChatSpy).not.toHaveBeenCalled();
    const secondToggle = screen.getByRole("button", { name: "Temporary chat" });
    expect(secondToggle).toHaveAttribute("aria-pressed", "false");

    fireEvent.click(secondToggle);
    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "second private message" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expect(window.location.hash).toMatch(/^#\/temporary\/[0-9a-f-]+$/));
    const secondHash = window.location.hash;
    expect(secondHash).toMatch(/^#\/temporary\/[0-9a-f-]+$/);
    expect(secondHash).not.toBe(firstHash);
    expect(screen.queryByRole("button", { name: "Temporary chat" })).not.toBeInTheDocument();
    expect(discardTemporaryChatSpy).not.toHaveBeenCalled();

    expect(within(sidebar).getByText("Temporary chats")).toBeInTheDocument();
    expect(within(sidebar).getByRole("button", {
      name: "first private message",
    })).toBeInTheDocument();
    expect(within(sidebar).getByRole("button", {
      name: "second private message",
    })).toBeInTheDocument();

    fireEvent.click(within(sidebar).getByRole("button", {
      name: "first private message",
    }));
    await waitFor(() => expect(window.location.hash).toBe(firstHash));
    expect(within(screen.getByTestId("thread-header")).getByText(
      "first private message",
    )).toBeInTheDocument();
    await waitFor(() => expect(document.title).toBe("first private message · Kohaku"));
    expect(screen.queryByRole("button", { name: "Temporary chat" })).not.toBeInTheDocument();

    fireEvent.click(within(sidebar).getByRole("button", {
      name: "Close temporary chat: first private message",
    }));
    await waitFor(() => expect(window.location.hash).toBe(secondHash));
    expect(within(sidebar).queryByRole("button", {
      name: "first private message",
    })).not.toBeInTheDocument();
    expect(within(sidebar).getByRole("button", {
      name: "second private message",
    })).toBeInTheDocument();
    expect(discardTemporaryChatSpy).toHaveBeenCalledTimes(1);

    unmount();
    await waitFor(() => expect(discardTemporaryChatSpy).toHaveBeenCalledTimes(2));
    const discardedChatIds = discardTemporaryChatSpy.mock.calls.map(([chatId]) => chatId);
    expect(new Set(discardedChatIds).size).toBe(2);
    expect(discardedChatIds).toEqual([
      "00000000-0000-4000-8000-000000000001",
      "00000000-0000-4000-8000-000000000002",
    ]);
  });

  it("shows the temporary-chat control only on the new-topic hero", async () => {
    mockSessions = [{
      key: "websocket:existing-chat",
      channel: "websocket",
      chatId: "existing-chat",
      createdAt: "2026-08-06T10:00:00Z",
      updatedAt: "2026-08-06T10:00:00Z",
      preview: "Existing topic",
    }];
    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    const heroHeader = screen.getByTestId("thread-header");
    const heroTemporaryToggle = within(heroHeader).getByRole("button", {
      name: "Temporary chat",
    });
    // Theme switching moved to Settings → Appearance; the chat header omits it.
    expect(screen.queryByRole("button", {
      name: "Toggle theme from header",
    })).not.toBeInTheDocument();
    expect(within(sidebar).queryByRole("button", { name: "Temporary chat" })).not.toBeInTheDocument();
    expect(within(screen.getByTestId("thread-composer-motion")).queryByRole("button", {
      name: "Temporary chat",
    })).not.toBeInTheDocument();

    const user = userEvent.setup();
    await user.hover(heroTemporaryToggle);
    const temporaryTooltip = await screen.findByRole("tooltip");
    expect(temporaryTooltip).toHaveTextContent("Temporary chat");
    expect(temporaryTooltip).toHaveTextContent("Not saved to history or memory");
    expect(within(temporaryTooltip).getByText(
      "Reloading, closing, or losing the connection ends these chats.",
    )).toHaveClass("font-medium");
    await user.unhover(heroTemporaryToggle);

    fireEvent.click(within(sidebar).getByText("Existing topic"));
    expect(window.location.hash).toBe("#/chat/websocket%3Aexisting-chat");
    expect(screen.queryByRole("button", { name: "Temporary chat" })).not.toBeInTheDocument();

    fireEvent.click(within(sidebar).getByRole("button", { name: "New topic" }));
    const temporaryToggle = screen.getByRole("button", { name: "Temporary chat" });
    expect(temporaryToggle).toHaveClass("h-8", "w-8", "rounded-full");
    expect(within(temporaryToggle).queryByText("Temporary chat")).not.toBeInTheDocument();
    fireEvent.click(temporaryToggle);
    expect(temporaryToggle).toHaveAttribute("aria-pressed", "true");
    expect(temporaryToggle).toHaveClass("bg-transparent", "shadow-none", "hover:bg-transparent");
    expect(within(temporaryToggle).getByTestId("temporary-chat-icon")).toHaveClass(
      "motion-safe:duration-150",
      "text-[var(--temporary-control-active)]",
    );
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument();
    expect(screen.queryByTestId("temporary-chat-outline")).not.toBeInTheDocument();
    fireEvent.click(temporaryToggle);
    expect(temporaryToggle).toHaveAttribute("aria-pressed", "false");
    expect(within(temporaryToggle).getByTestId("temporary-chat-icon")).toHaveClass(
      "motion-safe:duration-75",
      "text-current",
    );
    fireEvent.click(temporaryToggle);
    expect(window.location.hash).toBe("#/new");
    expect(temporaryToggle).toHaveAttribute("aria-pressed", "true");

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "start temporary chat" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expect(window.location.hash).toMatch(/^#\/temporary\/[0-9a-f-]+$/));

    expect(screen.queryByText("Not saved")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Clear temporary chat" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Temporary chat" })).not.toBeInTheDocument();
  });

  it("allows leaving a page with temporary chats without blocking", async () => {
    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    fireEvent.click(screen.getByRole("button", { name: "Temporary chat" }));
    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "do not lose this" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expect(window.location.hash).toMatch(/^#\/temporary\/[0-9a-f-]+$/));

    const beforeUnload = new Event("beforeunload", { cancelable: true });
    act(() => window.dispatchEvent(beforeUnload));
    expect(beforeUnload.defaultPrevented).toBe(false);
  });

  it("ends temporary chats quietly after a connection interruption", async () => {
    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    act(() => {
      statusHandlers.forEach((handler) => handler("open"));
    });
    fireEvent.click(screen.getByRole("button", { name: "Temporary chat" }));
    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "connection-sensitive message" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expect(window.location.hash).toMatch(/^#\/temporary\/[0-9a-f-]+$/));

    act(() => {
      statusHandlers.forEach((handler) => handler("reconnecting"));
    });

    await waitFor(() => expect(window.location.hash).toBe("#/new"));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.queryByText("connection-sensitive message")).not.toBeInTheDocument();
  });

  it("changes folder focus on the current chat and reflects server scope updates", async () => {
    const homeScope: WorkspaceScopePayload = {
      project_path: "/agent/home",
      project_name: "Agent home",
      access_mode: "restricted",
      restrict_to_workspace: true,
      effective_access: {
        policy: "managed",
        source: "agent_home",
        grant_root: null,
        exists: true,
        read: true,
        write: true,
        commands: { requested: false, available: false, backend: "none", reason: null },
      },
    };
    const alphaScope: WorkspaceScopePayload = {
      ...homeScope,
      project_path: "/projects/alpha",
      project_name: "alpha",
      effective_access: {
        ...homeScope.effective_access!,
        source: "grant",
        grant_root: "/projects/alpha",
        write: false,
      },
    };
    const betaScope: WorkspaceScopePayload = {
      ...homeScope,
      project_path: "/projects/beta",
      project_name: "beta",
      effective_access: {
        ...alphaScope.effective_access!,
        grant_root: "/projects/beta",
        write: true,
        commands: { requested: true, available: true, backend: "bwrap", reason: null },
      },
    };
    mockSessions = [{
      key: "websocket:existing-chat",
      channel: "websocket",
      chatId: "existing-chat",
      createdAt: "2026-10-24T10:00:00Z",
      updatedAt: "2026-10-24T10:00:00Z",
      title: "Existing topic",
      preview: "Existing topic",
      workspaceScope: alphaScope,
    }];
    mockFetchRoutes({
      "/api/workspaces": {
        schema_version: 2,
        default_access_mode: "restricted",
        default_scope: homeScope,
        agent_home: "/agent/home",
        managed_access: true,
        controls: {
          can_change_project: true,
          can_use_full_access: false,
          can_manage_folders: false,
          can_manage_catalog: false,
          can_discover_repositories: false,
        },
        management: {
          grants_revision: 1,
          grants: [],
          repositories: [
            {
              name: "alpha",
              path: "/projects/alpha",
              purpose: "",
              kind: "project",
              knowledge_repos: [],
              auto_sync: false,
              sync_paths: [],
              exists: true,
              effective_access: {
                policy: "managed",
                source: "grant",
                grant_root: "/projects",
                exists: true,
                read: true,
                write: true,
                commands: {
                  requested: true,
                  available: true,
                  backend: "native",
                  reason: null,
                },
              },
            },
            {
              name: "beta",
              path: "/projects/beta",
              purpose: "",
              kind: "project",
              knowledge_repos: [],
              auto_sync: false,
              sync_paths: [],
              exists: true,
              effective_access: {
                policy: "managed",
                source: "grant",
                grant_root: "/projects",
                exists: true,
                read: true,
                write: true,
                commands: {
                  requested: true,
                  available: true,
                  backend: "native",
                  reason: null,
                },
              },
            },
          ],
        },
      },
    });
    window.history.replaceState(null, "", "/#/chat/websocket%3Aexisting-chat");
    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    act(() => {
      statusHandlers.forEach((handler) => handler("open"));
    });
    const folderControl = await screen.findByRole("button", { name: "Working in: alpha" });
    const messageInput = screen.getByRole("textbox", { name: "Message Existing topic" });
    fireEvent.change(messageInput, {
      target: { value: "keep this draft while switching folders" },
    });
    fireEvent.click(folderControl);
    fireEvent.click(await screen.findByRole("button", { name: /beta/ }));

    await waitFor(() => expect(setWorkspaceScopeSpy).toHaveBeenCalledWith("existing-chat", {
      project_path: "/projects/beta",
      project_name: "beta",
      access_mode: "restricted",
      restrict_to_workspace: true,
    }));
    expect(createChatSpy).not.toHaveBeenCalled();
    expect(messageInput).toHaveValue(
      "keep this draft while switching folders",
    );

    act(() => {
      sessionUpdateHandlers.forEach((handler) => handler("existing-chat", "metadata", betaScope));
    });
    expect(await screen.findByRole("button", { name: "Working in: beta" })).toBeInTheDocument();
    expect(messageInput).toHaveValue(
      "keep this draft while switching folders",
    );

    fireEvent.click(screen.getByRole("button", { name: "Clear project folder" }));
    await waitFor(() => expect(setWorkspaceScopeSpy).toHaveBeenLastCalledWith("existing-chat", {
      project_path: "/agent/home",
      project_name: "Agent home",
      access_mode: "restricted",
      restrict_to_workspace: true,
    }));
    act(() => {
      sessionUpdateHandlers.forEach((handler) => handler("existing-chat", "metadata", homeScope));
    });
    expect(await screen.findByRole("button", { name: "Choose project folder" })).toBeInTheDocument();

    // A tool-driven session_updated scope change follows the same active-chat update path.
    act(() => {
      sessionUpdateHandlers.forEach((handler) => handler("existing-chat", "metadata", alphaScope));
    });
    expect(await screen.findByRole("button", { name: "Working in: alpha" })).toBeInTheDocument();
    expect(createChatSpy).not.toHaveBeenCalled();
    expect(setWorkspaceScopeSpy).toHaveBeenCalledTimes(2);
  });

  it("uses the restricted default scope without offering project selection", async () => {
    mockFetchRoutes({
      "/api/workspaces": {
        schema_version: 1,
        default_access_mode: "full",
        default_scope: {
          project_path: "/tmp/workspace",
          project_name: "workspace",
          access_mode: "full",
          restrict_to_workspace: false,
        },
        controls: { can_change_project: true, can_use_full_access: true },
      },
    });
    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    expect(await screen.findByRole("button", { name: "Choose project folder" })).toBeInTheDocument();
    act(() => {
      sessionUpdateHandlers.forEach((handler) => handler("selected-chat", "metadata", {
        project_path: "/tmp/selected-project",
        project_name: "selected-project",
        access_mode: "full",
        restrict_to_workspace: false,
      }));
    });
    fireEvent.click(screen.getByRole("button", { name: "Temporary chat" }));

    expect(screen.queryByRole("button", { name: "Choose project folder" })).not.toBeInTheDocument();
    expect(screen.queryByText("Full access")).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "temporary project check" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expect(sendMessageSpy).toHaveBeenCalled());
    const options = sendMessageSpy.mock.calls.at(-1)?.[3];
    expect(options?.workspaceScope).toBeUndefined();
  });

  it("preserves the first message when the gateway rejects a project", async () => {
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => {});
    createChatSpy.mockRejectedValueOnce(
      new Error("workspace_scope_rejected:project_path must be an existing directory"),
    );
    mockFetchRoutes({
      "/api/workspaces": {
        schema_version: 2,
        default_access_mode: "restricted",
        default_scope: {
          project_path: "C:\\workspace",
          project_name: "workspace",
          access_mode: "restricted",
          restrict_to_workspace: true,
        },
        controls: { can_change_project: true, can_use_full_access: true },
        management: {
          grants_revision: 1,
          grants: [],
          repositories: [
            {
              name: "missing-project",
              path: "C:\\missing-project",
              purpose: "",
              kind: "project",
              knowledge_repos: [],
              auto_sync: false,
              sync_paths: [],
              exists: true,
              effective_access: {
                policy: "managed",
                source: "grant",
                grant_root: "C:\\",
                exists: true,
                read: true,
                write: true,
                commands: {
                  requested: true,
                  available: true,
                  backend: "native",
                  reason: null,
                },
              },
            },
          ],
        },
      },
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    fireEvent.click(await screen.findByRole("button", { name: "Choose project folder" }));
    fireEvent.click(await screen.findByRole("button", { name: /missing-project/ }));

    const message = screen.getByLabelText("Message input");
    fireEvent.change(message, { target: { value: "keep this first message" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(createChatSpy).toHaveBeenCalledTimes(1));
    expect(message).toHaveValue("keep this first message");
    const projectButton = screen.getByRole("button", { name: "Choose project folder" });
    await waitFor(() => expect(projectButton).toHaveFocus());
    expect(screen.getByRole("alert")).toHaveTextContent(
      "The gateway rejected this project or access mode. Choose an existing project or a different access mode, then try again.",
    );
    fireEvent.click(projectButton);
    expect(screen.getByRole("alert")).toHaveTextContent(
      "The gateway rejected this project or access mode. Choose an existing project or a different access mode, then try again.",
    );
    expect(window.location.hash).toBe("");
    consoleError.mockRestore();
  });

  it("restores the Settings route after a restart fallback hash", async () => {
    localStorage.setItem("nanobot-webui.restartStartedAt", String(Date.now()));
    localStorage.setItem("nanobot-webui.restartRoute", "#/settings?section=channels");
    window.history.replaceState(null, "", "/#/new");
    mockFetchRoutes({
      "/api/settings": baseSettingsPayload(),
      "/api/settings/nanobot-features": {
        features: [{
          name: "websocket",
          display_name: "Websocket",
          type: "channel",
          enabled: true,
          installed: true,
          ready: true,
          status: "enabled",
          install_supported: true,
          requires_restart: true,
        }],
        enabled_count: 1,
      },
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    expect(
      await screen.findByRole("navigation", { name: "Settings sections" }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Channels" })).not.toBeInTheDocument();
    expect(window.location.hash).toBe("#/settings?section=channels");
  });

  it("opens Skills from Settings", async () => {
    const longSkillDescription = [
      "Work with GitHub repositories, issues, pull requests, releases, workflows,",
      "and code search through the GitHub CLI.",
      "Use this skill for repository maintenance, review automation, release preparation,",
      "and other GitHub workflows that need authenticated command-line access.",
    ].join(" ");
    mockFetchRoutes({
      "/api/settings": baseSettingsPayload(),
      "/api/settings/cli-apps": { apps: [], installed_count: 0, catalog_updated_at: "2026-04-18" },
      "/api/settings/mcp-presets": { presets: [], installed_count: 0 },
      "/api/webui/skills": {
        skills: [
          {
            name: "cron",
            description: "Schedule reminders.",
            source: "builtin",
            enabled: true,
            deletable: false,
            available: true,
          },
          {
            name: "github",
            description: "Work with GitHub.",
            source: "builtin",
            enabled: true,
            deletable: false,
            available: false,
            unavailable_reason: "CLI: gh",
          },
          {
            name: "custom-skill",
            description: "A workspace skill.",
            source: "workspace",
            enabled: true,
            deletable: true,
            available: true,
          },
        ],
      },
      "/api/webui/skills/github": {
        name: "github",
        description: longSkillDescription,
        source: "builtin",
        enabled: true,
        deletable: false,
        available: false,
        unavailable_reason: "CLI: gh",
        requirements: {
          bins: ["gh"],
          env: [],
          missing_bins: ["gh"],
          missing_env: [],
        },
        install_options: [{
          id: "brew",
          kind: "brew",
          label: "Install GitHub CLI (brew)",
          command: "brew install gh",
        }],
        raw_markdown: "---\nname: github\n---\nUse GitHub CLI.",
      },
    });
    requestMutationSpy.mockResolvedValueOnce({
      skills: [
        {
          name: "cron",
          description: "Schedule reminders.",
          source: "builtin",
          enabled: true,
          deletable: false,
          available: true,
        },
        {
          name: "github",
          description: "Work with GitHub.",
          source: "builtin",
          enabled: false,
          deletable: false,
          available: false,
          unavailable_reason: "CLI: gh",
        },
        {
          name: "custom-skill",
          description: "A workspace skill.",
          source: "workspace",
          enabled: true,
          deletable: true,
          available: true,
        },
      ],
      last_action: { name: "github", enabled: false, deleted: false },
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "Settings" }));
    const settingsNav = await screen.findByRole("navigation", { name: "Settings sections" });
    fireEvent.click(within(settingsNav).getByRole("button", { name: "Skills" }));

    expect(await screen.findByRole("textbox", { name: "Search installed skills" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Workspace" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Built-in" })).toBeInTheDocument();
    expect(screen.getByText("cron")).toBeInTheDocument();
    expect(screen.getByText("github")).toBeInTheDocument();
    expect(screen.getByText("Needs setup")).toBeInTheDocument();
    expect(
      screen.queryByText("Review the instruction skills this agent can load during a conversation."),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole("navigation", { name: "Sidebar navigation" })).not.toBeInTheDocument();
    expect(within(settingsNav).getByRole("button", { name: "Skills" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(document.title).toBe("Settings · Kohaku");

    fireEvent.click(screen.getByRole("button", { name: "Back to chat" }));
    expect(await screen.findByText(HERO_GREETING_PATTERN)).toBeInTheDocument();

    fireEvent.click(
      within(screen.getByRole("navigation", { name: "Sidebar navigation" })).getByRole("button", {
        name: "Settings",
      }),
    );
    fireEvent.click(
      within(await screen.findByRole("navigation", { name: "Settings sections" })).getByRole(
        "button",
        { name: "Skills" },
      ),
    );
    expect(await screen.findByRole("textbox", { name: "Search installed skills" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Open details for github" }));

    expect(await screen.findByRole("heading", { name: "github" })).toBeInTheDocument();
    const showMore = await screen.findByRole("button", { name: "Show more" });
    expect(showMore).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(showMore);
    expect(screen.getByRole("button", { name: "Show less" })).toHaveAttribute(
      "aria-expanded",
      "true",
    );
    expect(screen.getByText("Setup required")).toBeInTheDocument();
    expect(
      screen.queryByText(
        "Allow the agent to load this skill when its requirements are ready.",
      ),
    ).not.toBeInTheDocument();
    expect(screen.getByText("brew install gh")).toBeInTheDocument();
    expect(screen.queryByText("Unavailable reason")).not.toBeInTheDocument();
    expect(screen.queryByText("Missing CLI")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Check again" })).toBeInTheDocument();
    fireEvent.click(screen.getByText("Skill instructions"));
    expect(screen.getByText(/Use GitHub CLI/)).toBeInTheDocument();
    const enabledSwitch = screen.getByRole("switch", { name: "Disable github" });
    expect(enabledSwitch).toHaveAttribute("aria-checked", "true");
    fireEvent.click(enabledSwitch);
    await waitFor(() => {
      expect(screen.getByRole("switch", { name: "Enable github" })).toHaveAttribute(
        "aria-checked",
        "false",
      );
    });
  });

  it("deletes a custom skill from its detail sheet", async () => {
    mockFetchRoutes({
      "/api/settings": baseSettingsPayload(),
      "/api/settings/cli-apps": { apps: [], installed_count: 0, catalog_updated_at: "2026-04-18" },
      "/api/settings/mcp-presets": { presets: [], installed_count: 0 },
      "/api/webui/skills": {
        skills: [
          {
            name: "custom-skill",
            description: "A workspace skill.",
            source: "workspace",
            enabled: true,
            deletable: true,
            available: true,
          },
        ],
      },
      "/api/webui/skills/custom-skill": {
        name: "custom-skill",
        description: "A workspace skill.",
        source: "workspace",
        enabled: true,
        deletable: true,
        available: true,
        requirements: {
          bins: [],
          env: [],
          missing_bins: [],
          missing_env: [],
        },
        raw_markdown: "---\nname: custom-skill\n---\nWorkspace instructions.",
      },
    });
    requestMutationSpy.mockResolvedValueOnce({
      skills: [],
      last_action: { name: "custom-skill", enabled: false, deleted: true },
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "Settings" }));
    const settingsNav = await screen.findByRole("navigation", { name: "Settings sections" });
    fireEvent.click(within(settingsNav).getByRole("button", { name: "Skills" }));
    fireEvent.click(
      await screen.findByRole("button", { name: "Open details for custom-skill" }),
    );
    expect(await screen.findByRole("heading", { name: "custom-skill" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    expect(screen.getByRole("heading", { name: "Delete custom-skill?" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Delete skill" }));

    await waitFor(() => {
      expect(
        screen.queryByRole("button", { name: "Open details for custom-skill" }),
      ).not.toBeInTheDocument();
    });
    expect(screen.getByText("No matching skills.")).toBeInTheDocument();
  });

  it("discovers and installs a skill from skills.sh", async () => {
    let finishInstall!: (value: unknown) => void;
    const pendingInstall = new Promise<unknown>((resolve) => {
      finishInstall = resolve;
    });
    const installedPayload = {
      skills: [
        {
          name: "react-testing",
          description: "Test React apps.",
          source: "workspace",
          available: true,
        },
        { name: "cron", description: "Schedule reminders.", source: "builtin", available: true },
      ],
      last_action: {
        installed: true,
        already_installed: false,
        name: "react-testing",
      },
    };
    mockFetchRoutes({
      "/api/settings": baseSettingsPayload(),
      "/api/settings/cli-apps": { apps: [], installed_count: 0, catalog_updated_at: "2026-04-18" },
      "/api/settings/mcp-presets": { presets: [], installed_count: 0 },
      "/api/webui/skills": {
        skills: [
          { name: "cron", description: "Schedule reminders.", source: "builtin", available: true },
        ],
      },
      "/api/webui/skills/trending?provider=all": {
        period: "mixed",
        provider: "all",
        install_supported: true,
        skills: [
          {
            id: "vercel-labs/skills/find-skills",
            skill_id: "find-skills",
            name: "find-skills",
            source: "vercel-labs/skills",
            provider: "skills_sh",
            installs: 14_481,
            url: "https://skills.sh/vercel-labs/skills/find-skills",
            installed: false,
            install_supported: true,
            metric: "installs_24h",
            rank: 18,
          },
          {
            id: "skillhub:ima-skills",
            skill_id: "ima-skills",
            name: "ima-skills",
            source: "@tencent-adm/ima-skills",
            provider: "skillhub",
            installs: 11_831,
            downloads: 142_525,
            url: "https://skillhub.cn/tencent-adm/ima-skills",
            installed: false,
            install_supported: true,
            metric: "installs_total",
            version: "1.1.8",
            verified: true,
            rank: 1,
          },
        ],
      },
      "/api/webui/skills/trends?id=vercel-labs%2Fskills%2Ffind-skills": {
        trends: {
          "vercel-labs/skills/find-skills": [20, 32, 28, 45, 41, 50, 62, 58],
        },
      },
      "/api/webui/skills/search?q=React&provider=all": {
        query: "React",
        provider: "all",
        install_supported: true,
        skills: [
          {
            id: "acme/agent-skills/react-testing",
            skill_id: "react-testing",
            name: "React Testing",
            source: "acme/agent-skills",
            provider: "skills_sh",
            installs: 42,
            url: "https://skills.sh/acme/agent-skills/react-testing",
            installed: false,
            install_supported: true,
            metric: "installs_total",
          },
          {
            id: "skillhub:react",
            skill_id: "react",
            name: "React",
            source: "@ivangdavila/react",
            provider: "skillhub",
            installs: 693,
            downloads: 7_718,
            url: "https://skillhub.cn/ivangdavila/react",
            installed: false,
            install_supported: true,
            metric: "installs_total",
            version: "1.0.4",
          },
        ],
      },
      "/api/webui/skills/trends?id=acme%2Fagent-skills%2Freact-testing": {
        trends: { "acme/agent-skills/react-testing": [] },
      },
    });
    requestMutationSpy.mockImplementationOnce(() => pendingInstall);

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "Settings" }));
    const settingsNav = await screen.findByRole("navigation", { name: "Settings sections" });
    fireEvent.click(within(settingsNav).getByRole("button", { name: "Skills" }));
    const discoverTab = await screen.findByRole("tab", { name: "Browse online" });
    expect(discoverTab.querySelector("svg")).toBeNull();
    fireEvent.click(discoverTab);
    expect(
      await screen.findByRole("heading", { name: "Trending by marketplace" }),
    ).toBeInTheDocument();
    expect(
      screen.queryByText("Each marketplace keeps its own ranking and install metrics."),
    ).not.toBeInTheDocument();
    expect(screen.getByText("find-skills")).toBeInTheDocument();
    expect(screen.getByText("ima-skills")).toBeInTheDocument();
    expect(screen.getAllByText("SkillHub")).toHaveLength(2);
    expect(screen.getAllByText("skills.sh")).toHaveLength(2);
    expect(screen.getByText(/14,481 installs \/ 24h/)).toBeInTheDocument();
    expect(screen.queryByText(/11,831 installs/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "SkillHub" }));
    expect(screen.getByText("ima-skills")).toBeInTheDocument();
    expect(screen.queryByText("find-skills")).not.toBeInTheDocument();
    expect(
      vi.mocked(fetch).mock.calls.some(
        ([input]) =>
          String(input) === "/api/webui/skills/trending?provider=skillhub",
      ),
    ).toBe(false);
    fireEvent.click(screen.getByRole("tab", { name: "All" }));
    expect(screen.getByText("find-skills")).toBeInTheDocument();
    expect(screen.getByText("ima-skills")).toBeInTheDocument();
    expect(
      await screen.findByRole("img", { name: "8-week install trend" }),
    ).toBeInTheDocument();
    fireEvent.change(screen.getByRole("textbox", { name: "Search skills" }), {
      target: { value: "React" },
    });

    expect(await screen.findByText("React Testing")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Install React Testing" }));
    expect(
      await screen.findByRole("heading", { name: "Install React Testing?" }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Install skill" }));

    await waitFor(() => {
      expect(requestMutationSpy).toHaveBeenCalledWith(
        "skill.install",
        {
          provider: "skills_sh",
          source: "acme/agent-skills",
          skill: "react-testing",
        },
        150_000,
      );
    });
    fireEvent.click(screen.getByRole("tab", { name: "Installed" }));
    fireEvent.click(screen.getByRole("tab", { name: "Browse online" }));
    expect(
      await screen.findByRole("button", { name: "Install find-skills" }),
    ).toBeDisabled();

    await act(async () => {
      finishInstall(installedPayload);
      await pendingInstall;
    });

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Install find-skills" })).toBeEnabled();
    });
    fireEvent.click(screen.getByRole("tab", { name: "Installed" }));
    expect(screen.getByText("react-testing")).toBeInTheDocument();
  });

  it("opens Automations from the main sidebar", async () => {
    mockFetchRoutes({
      "/api/settings": baseSettingsPayload(),
      "/api/webui/automations": {
        jobs: [
          {
            id: "job-1",
            name: "Daily repo check",
            enabled: true,
            protected: false,
            delete_after_run: false,
            schedule: { kind: "every", every_ms: 86_400_000 },
            payload: {
              message: "Check the repo status",
              kind: "agent_turn",
            },
            state: {
              next_run_at_ms: Date.UTC(2026, 3, 17, 10, 0, 0),
              last_status: "ok",
              pending: false,
              run_history: [],
            },
            origin: {
              session_key: "websocket:chat-a",
              channel: "websocket",
              chat_id: "chat-a",
              title: "Release prep",
              preview: "Check release blockers",
            },
          },
          {
            id: "external-quiz",
            name: "WeChat quiz",
            enabled: true,
            protected: false,
            delete_after_run: false,
            schedule: { kind: "cron", expr: "30 9-23 * * *", tz: "Asia/Shanghai" },
            payload: {
              message: "Send a quiz",
              kind: "agent_turn",
            },
            state: {
              next_run_at_ms: Date.UTC(2026, 3, 17, 11, 30, 0),
              last_status: "ok",
              pending: false,
              run_history: [],
            },
            origin: {
              channel: "weixin",
              title: "",
              preview: "",
            },
          },
          {
            id: "heartbeat",
            name: "heartbeat",
            enabled: true,
            protected: true,
            schedule: { kind: "every", every_ms: 60_000 },
            payload: { message: "", kind: "system_event" },
            state: { next_run_at_ms: null, pending: false, run_history: [] },
            origin: null,
          },
        ],
      },
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    const automationsButton = within(sidebar).getByRole("button", {
      name: "Automations",
    });

    fireEvent.click(automationsButton);

    const heading = await screen.findByRole("heading", { name: "Automations" });
    expect(heading).toBeInTheDocument();
    const automationsMain = heading.closest("main");
    expect(automationsMain).not.toBeNull();
    expect(within(automationsMain as HTMLElement).queryByText("Settings")).not.toBeInTheDocument();
    expect(screen.getAllByText("Daily repo check").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("Check the repo status").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("Release prep").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("WeChat quiz")).toBeInTheDocument();
    expect(screen.getByText("WeChat")).toBeInTheDocument();
    expect(screen.queryByText("weixin:wx-chat")).not.toBeInTheDocument();
    expect(screen.queryByText("memory with dream state")).not.toBeInTheDocument();
    expect(screen.getByText("heartbeat")).toBeInTheDocument();
    expect(within(sidebar).getByRole("button", { name: "Automations" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(document.title).toBe("Automations · Kohaku");

    const searchInput = within(automationsMain as HTMLElement).getByPlaceholderText(
      "Search task, message, linked chat, or schedule",
    );
    fireEvent.change(searchInput, { target: { value: "WeChat" } });
    await waitFor(() => expect(screen.queryByText("Daily repo check")).not.toBeInTheDocument());
    expect(screen.getAllByText("WeChat quiz").length).toBeGreaterThanOrEqual(1);

    fireEvent.change(searchInput, { target: { value: "09-23" } });
    await waitFor(() => expect(screen.queryByText("Daily repo check")).not.toBeInTheDocument());
    expect(screen.getAllByText("WeChat quiz").length).toBeGreaterThanOrEqual(1);
  });

  it("edits a past one-time automation without resubmitting its old schedule", async () => {
    const pastOneShot = {
      id: "past-one-shot",
      name: "Past one-shot",
      enabled: true,
      protected: false,
      delete_after_run: true,
      schedule: { kind: "at", at_ms: 1 },
      payload: {
        message: "Old one-shot message",
        kind: "agent_turn",
      },
      state: {
        next_run_at_ms: null,
        last_status: "ok",
        pending: false,
        run_history: [],
      },
      origin: {
        session_key: "websocket:chat-a",
        channel: "websocket",
        chat_id: "chat-a",
        title: "Release prep",
        preview: "Check release blockers",
      },
    };
    mockFetchRoutes({
      "/api/settings": baseSettingsPayload(),
      "/api/webui/automations": { jobs: [pastOneShot] },
    });
    requestMutationSpy.mockResolvedValueOnce({
      jobs: [{
        ...pastOneShot,
        payload: { ...pastOneShot.payload, message: "Updated one-shot message" },
      }],
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "Automations" }));

    expect((await screen.findAllByText("Past one-shot")).length).toBeGreaterThanOrEqual(1);
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    expect(screen.queryByText("Run time must be in the future.")).not.toBeInTheDocument();
    expect(
      screen.queryByText("Update the prompt and schedule. The linked chat stays unchanged."),
    ).not.toBeInTheDocument();
    expect(screen.getByDisplayValue("Old one-shot message")).toHaveClass(
      "min-h-[160px]",
      "resize-none",
    );

    fireEvent.change(screen.getByDisplayValue("Old one-shot message"), {
      target: { value: "Updated one-shot message" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(requestMutationSpy).toHaveBeenCalledWith(
        "automation.update",
        {
          id: "past-one-shot",
          values: {
            name: "Past one-shot",
            message: "Updated one-shot message",
          },
        },
        20_000,
      );
    });
  });

  it("keeps long automation details expandable without nested scrolling", async () => {
    const longMessage = [
      "Review the release plan and prepare a concise status update for the channel.",
      "Include blockers, owners, follow-up dates, and any risky assumptions that changed since yesterday.",
      "Keep the output actionable and avoid repeating context that the team already confirmed in the thread.",
      "If a dependency looks stale, call it out explicitly and ask for a fresh owner update.",
      "This message is intentionally long enough to require progressive disclosure in the automation details panel.",
      "The full content should remain available without forcing the user into a small nested scroll area.",
    ].join("\n");
    const history = [
      { run_at_ms: Date.UTC(2026, 3, 12, 10, 0, 0), status: "error", duration_ms: 900, error: "oldest failure" },
      { run_at_ms: Date.UTC(2026, 3, 13, 10, 0, 0), status: "error", duration_ms: 800, error: "second oldest failure" },
      { run_at_ms: Date.UTC(2026, 3, 14, 10, 0, 0), status: "ok", duration_ms: 700 },
      { run_at_ms: Date.UTC(2026, 3, 15, 10, 0, 0), status: "ok", duration_ms: 600 },
      { run_at_ms: Date.UTC(2026, 3, 16, 10, 0, 0), status: "ok", duration_ms: 500 },
      { run_at_ms: Date.UTC(2026, 3, 17, 10, 0, 0), status: "ok", duration_ms: 400 },
    ];
    mockFetchRoutes({
      "/api/settings": baseSettingsPayload(),
      "/api/webui/automations": {
        jobs: [
          {
            id: "long-details",
            name: "Long detail automation",
            enabled: true,
            protected: false,
            delete_after_run: false,
            schedule: { kind: "every", every_ms: 3_600_000 },
            payload: {
              message: longMessage,
              kind: "agent_turn",
            },
            state: {
              next_run_at_ms: Date.UTC(2026, 3, 18, 10, 0, 0),
              last_status: "ok",
              pending: false,
              run_history: history,
            },
            origin: {
              session_key: "websocket:chat-a",
              channel: "websocket",
              chat_id: "chat-a",
              title: "Release prep",
              preview: "Check release blockers",
            },
          },
        ],
      },
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "Automations" }));

    const detailHeading = await screen.findByRole("heading", { name: "Long detail automation" });
    const detailPanel = detailHeading.closest("article") as HTMLElement;
    expect(detailPanel).not.toBeNull();
    const message = Array.from(detailPanel.querySelectorAll("section div")).find(
      (node) => node.textContent === longMessage,
    ) as HTMLElement | undefined;
    expect(message).toBeTruthy();
    expect(message!).toHaveClass("line-clamp-6");

    fireEvent.click(within(detailPanel).getByRole("button", { name: "Show full message" }));
    expect(within(detailPanel).getByRole("button", { name: "Show less" })).toBeInTheDocument();
    expect(message!).not.toHaveClass("line-clamp-6");

    expect(within(detailPanel).queryByText("Recent health")).not.toBeInTheDocument();
    expect(within(detailPanel).queryByRole("button", { name: /Run history/ })).not.toBeInTheDocument();
    expect(within(detailPanel).queryByText(/oldest failure/)).not.toBeInTheDocument();
    expect(within(detailPanel).queryByText("No error recorded")).not.toBeInTheDocument();
  });

  it("localizes the Automations surface", async () => {
    await i18n.changeLanguage("zh-CN");
    mockFetchRoutes({
      "/api/settings": baseSettingsPayload(),
      "/api/webui/automations": {
        jobs: [
          {
            id: "job-zh",
            name: "每日检查",
            enabled: true,
            protected: false,
            delete_after_run: false,
            schedule: { kind: "every", every_ms: 86_400_000 },
            payload: {
              message: "检查仓库状态",
              kind: "agent_turn",
            },
            state: {
              next_run_at_ms: Date.UTC(2026, 3, 17, 10, 0, 0),
              last_run_at_ms: Date.UTC(2026, 3, 16, 10, 0, 0),
              last_status: "ok",
              pending: false,
              run_history: [
                {
                  run_at_ms: Date.UTC(2026, 3, 16, 10, 0, 0),
                  status: "ok",
                  duration_ms: 500,
                },
              ],
            },
            origin: {
              session_key: "websocket:chat-a",
              channel: "websocket",
              chat_id: "chat-a",
              title: "发布准备",
              preview: "检查发布阻塞项",
            },
          },
        ],
      },
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "侧边栏导航" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "自动任务" }));

    const heading = await screen.findByRole("heading", { name: "自动任务" });
    expect(heading).toBeInTheDocument();
    const automationsMain = heading.closest("main");
    expect(automationsMain).not.toBeNull();
    expect(within(automationsMain as HTMLElement).queryByText("设置")).not.toBeInTheDocument();
    expect(screen.getByRole("list", { name: "任务队列" })).toBeInTheDocument();
    expect(screen.getAllByText("每日检查").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("检查仓库状态").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("每 1天")).toBeInTheDocument();
    expect(screen.queryByText("最近健康状态")).not.toBeInTheDocument();
    expect(screen.queryByText("近期无问题")).not.toBeInTheDocument();
    expect(screen.queryByText("Workspace automations")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "刷新" })).not.toBeInTheDocument();
    expect(document.title).toBe("自动任务 · Kohaku");
  });

  it("uses the shared sidebar controls and rail on the native host", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Desktop chat",
      },
    ];
    vi.mocked(fetchBootstrap).mockResolvedValue({
      token: "tok",
      api_token: "api-tok",
      ws_path: "/",
      expires_in: 300,
      runtime_surface: "native",
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const flowSidebar = screen.getByTestId("host-sidebar-flow");
    expect(flowSidebar).toHaveStyle({ width: "232px" });
    expect(screen.getByTestId("sidebar-brand-row")).toHaveClass("pt-3");
    expect(screen.getByTestId("sidebar-brand-mark")).toHaveClass("mt-5");
    expect(screen.getByRole("button", { name: "Collapse sidebar" })).toHaveClass("mt-1");
    expect(screen.queryByTestId("host-sidebar-toggle")).not.toBeInTheDocument();
    expect(
      screen.getByRole("navigation", { name: "Sidebar navigation" }),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    await waitFor(() => expect(flowSidebar).toHaveStyle({ width: "56px" }));
    expect(
      screen.getByRole("navigation", { name: "Sidebar navigation" }),
    ).toBeInTheDocument();

    fireEvent.click(
      within(screen.getByRole("navigation", { name: "Sidebar navigation" }))
        .getByRole("button", { name: "Toggle sidebar" }),
    );
    await waitFor(() => expect(flowSidebar).toHaveStyle({ width: "232px" }));
  });

  it("resizes the docked sidebar, remembers the width, and keeps it within bounds", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Desktop chat",
      },
    ];
    localStorage.removeItem("nanobot-webui.sidebar-width");
    vi.mocked(fetchBootstrap).mockResolvedValue({
      token: "tok",
      api_token: "api-tok",
      ws_path: "/",
      expires_in: 300,
      runtime_surface: "native",
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const flowSidebar = screen.getByTestId("host-sidebar-flow");
    const handle = screen.getByRole("separator", { name: "Resize sidebar" });
    expect(flowSidebar).toHaveStyle({ width: "232px" });
    expect(handle).toHaveAttribute("aria-valuenow", "232");

    fireEvent.keyDown(handle, { key: "ArrowRight" });
    await waitFor(() => expect(flowSidebar).toHaveStyle({ width: "248px" }));
    expect(localStorage.getItem("nanobot-webui.sidebar-width")).toBe("248");

    fireEvent.keyDown(handle, { key: "ArrowLeft", shiftKey: true });
    await waitFor(() => expect(flowSidebar).toHaveStyle({ width: "200px" }));
    fireEvent.keyDown(handle, { key: "ArrowLeft" });
    expect(flowSidebar).toHaveStyle({ width: "200px" });

    fireEvent.keyDown(handle, { key: "End" });
    await waitFor(() => expect(flowSidebar).toHaveStyle({ width: "360px" }));
    expect(localStorage.getItem("nanobot-webui.sidebar-width")).toBe("360");

    fireEvent.doubleClick(handle);
    await waitFor(() => expect(flowSidebar).toHaveStyle({ width: "232px" }));
    expect(localStorage.getItem("nanobot-webui.sidebar-width")).toBe("232");

    // The collapsed rail keeps its fixed width and offers no resize handle.
    fireEvent.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    await waitFor(() => expect(flowSidebar).toHaveStyle({ width: "56px" }));
    expect(screen.queryByRole("separator", { name: "Resize sidebar" })).not.toBeInTheDocument();
  });

  it("restores a saved sidebar width and clamps out-of-range values", async () => {
    localStorage.setItem("nanobot-webui.sidebar-width", "300");
    vi.mocked(fetchBootstrap).mockResolvedValue({
      token: "tok",
      api_token: "api-tok",
      ws_path: "/",
      expires_in: 300,
      runtime_surface: "native",
    });

    const first = render(<App />);
    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    expect(screen.getByTestId("host-sidebar-flow")).toHaveStyle({ width: "300px" });
    first.unmount();

    localStorage.setItem("nanobot-webui.sidebar-width", "9999");
    render(<App />);
    await waitFor(() => expect(screen.getByTestId("host-sidebar-flow")).toHaveStyle({ width: "360px" }));
    localStorage.removeItem("nanobot-webui.sidebar-width");
  });

  it("aligns native settings navigation below the titlebar without extra top padding", async () => {
    vi.mocked(fetchBootstrap).mockResolvedValue({
      token: "tok",
      api_token: "api-tok",
      ws_path: "/",
      expires_in: 300,
      runtime_surface: "native",
    });
    mockFetchRoutes({ "/api/settings": baseSettingsPayload() });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "Settings" }));

    const backButton = await screen.findByRole("button", { name: "Back to chat" });
    expect(backButton.closest("aside")).toHaveClass("pt-10", "lg:pt-10");
    expect(backButton.closest("aside")).not.toHaveClass("pt-[4.25rem]");
    expect(backButton).toHaveClass("-ml-1");
  });

  it("uses native chrome when the host bridge overrides browser gateway metadata", async () => {
    Reflect.set(window, "nanobotHost", { pickFolder: vi.fn() });
    vi.mocked(fetchBootstrap).mockResolvedValue({
      token: "tok",
      api_token: "api-tok",
      ws_path: "/",
      expires_in: 300,
      runtime_surface: "browser",
    });
    mockFetchRoutes({
      "/api/settings": {
        ...baseSettingsPayload(),
        surface: "browser",
        runtime_surface: "browser",
      },
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    await waitFor(() => {
      expect(screen.getByTestId("sidebar-brand-mark")).toHaveClass("mt-5");
    });
    expect(document.documentElement).toHaveClass("native-host");
  });

  it("switches to the next session when deleting the active chat", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "First chat",
      },
      {
        key: "websocket:chat-b",
        channel: "websocket",
        chatId: "chat-b",
        createdAt: "2026-04-16T11:00:00Z",
        updatedAt: "2026-04-16T11:00:00Z",
        preview: "Second chat",
      },
    ];

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    await waitFor(() =>
      expect(
        within(sidebar).getByRole("button", { name: /^First chat$/ }),
      ).toBeInTheDocument(),
    );

    fireEvent.pointerDown(screen.getByLabelText("Topic actions for First chat"), {
      button: 0,
    });
    fireEvent.click(await screen.findByRole("menuitem", { name: "Delete" }));

    await waitFor(() =>
      expect(screen.getByText("Delete this topic?")).toBeInTheDocument(),
    );
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));

    await waitFor(() =>
      expect(deleteChatSpy).toHaveBeenCalledWith("websocket:chat-a"),
    );
    await waitFor(() =>
      expect(
        within(sidebar).getByRole("button", { name: /^Second chat$/ }),
      ).toBeInTheDocument(),
    );
    expect(screen.queryByText("Delete this topic?")).not.toBeInTheDocument();
    expect(document.body.style.pointerEvents).not.toBe("none");
  }, 15_000);

  it("deletes multiple selected topics through one confirmation", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "First chat",
      },
      {
        key: "websocket:chat-b",
        channel: "websocket",
        chatId: "chat-b",
        createdAt: "2026-04-16T11:00:00Z",
        updatedAt: "2026-04-16T11:00:00Z",
        preview: "Second chat",
      },
      {
        key: "websocket:chat-c",
        channel: "websocket",
        chatId: "chat-c",
        createdAt: "2026-04-16T12:00:00Z",
        updatedAt: "2026-04-16T12:00:00Z",
        preview: "Third chat",
      },
    ];

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.pointerDown(within(sidebar).getByLabelText(
      "Topic actions for First chat",
    ), { button: 0 });
    fireEvent.click(await screen.findByRole("menuitem", { name: "Select" }));
    fireEvent.click(within(sidebar).getByRole("button", { name: "Second chat" }));
    expect(within(sidebar).getByText("2 selected")).toBeInTheDocument();

    fireEvent.click(within(sidebar).getByRole("button", { name: "Delete" }));
    expect(await screen.findByText("Delete 2 conversations?")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));

    await waitFor(() => expect(deleteChatSpy).toHaveBeenCalledTimes(2));
    expect(deleteChatSpy.mock.calls.map(([key]) => key)).toEqual([
      "websocket:chat-a",
      "websocket:chat-b",
    ]);
    expect(getSessionAutomationsSpy).toHaveBeenCalledWith("websocket:chat-a");
    expect(getSessionAutomationsSpy).toHaveBeenCalledWith("websocket:chat-b");
    expect(within(sidebar).getByRole("button", { name: "Third chat" }))
      .toBeInTheDocument();
  }, 15_000);

  it("shows localized bound automations in the first delete confirmation", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "First chat",
      },
      {
        key: "websocket:chat-b",
        channel: "websocket",
        chatId: "chat-b",
        createdAt: "2026-04-16T11:00:00Z",
        updatedAt: "2026-04-16T11:00:00Z",
        preview: "Second chat",
      },
    ];
    getSessionAutomationsSpy.mockResolvedValue([
      {
        id: "job-1",
        name: "Daily repo check",
        enabled: true,
        schedule: { kind: "every", every_ms: 86_400_000 },
        payload: { message: "Check the repo" },
        state: { next_run_at_ms: Date.UTC(2026, 3, 17, 10, 0, 0) },
      },
    ]);
    await i18n.changeLanguage("zh-CN");

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "侧边栏导航" });
    await waitFor(() =>
      expect(
        within(sidebar).getByRole("button", { name: /^First chat$/ }),
      ).toBeInTheDocument(),
    );

    fireEvent.pointerDown(screen.getByLabelText(/First chat.*话题操作/), {
      button: 0,
    });
    fireEvent.click(await screen.findByRole("menuitem", { name: "删除" }));

    await waitFor(() =>
      expect(screen.getByText("Daily repo check")).toBeInTheDocument(),
    );
    expect(getSessionAutomationsSpy).toHaveBeenCalledWith("websocket:chat-a");
    expect(
      screen.getByText("这个话题有关联的自动任务。删除话题也会删除这些自动任务。"),
    ).toBeInTheDocument();
    expect(
      screen.queryByText("This chat has scheduled automations. Deleting it will also delete them."),
    ).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "删除" }));

    await waitFor(() =>
      expect(deleteChatSpy).toHaveBeenCalledWith("websocket:chat-a", {
        deleteAutomations: true,
      }),
    );
    expect(deleteChatSpy).toHaveBeenCalledTimes(1);
    expect(screen.queryByText("Daily repo check")).not.toBeInTheDocument();
  }, 15_000);

  it("keeps the mobile session action menu inside the sidebar sheet", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Existing chat",
      },
    ];
    vi.stubGlobal(
      "matchMedia",
      vi.fn().mockImplementation((query: string) => ({
        matches: !query.includes("900px"),
        media: query,
        onchange: null,
        addListener: vi.fn(),
        removeListener: vi.fn(),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        dispatchEvent: vi.fn(),
      })),
    );

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    fireEvent.click(screen.getByRole("button", { name: "Toggle sidebar" }));

    const sheet = await screen.findByRole("dialog");
    const mobileSidebar = within(sheet).getByRole("navigation", {
      name: "Sidebar navigation",
    });
    await waitFor(() =>
      expect(
        within(mobileSidebar).getByRole("button", { name: /^Existing chat$/ }),
      ).toBeInTheDocument(),
    );

    fireEvent.pointerDown(
      within(mobileSidebar).getByLabelText("Topic actions for Existing chat"),
      { button: 0 },
    );

    const deleteItem = await within(sheet).findByRole("menuitem", {
      name: "Delete",
    });
    expect(deleteItem).toBeInTheDocument();

    fireEvent.click(deleteItem);
    await waitFor(() =>
      expect(screen.getByText("Delete this topic?")).toBeInTheDocument(),
    );
  }, 15_000);

  it("applies persisted sidebar workspace state from the gateway", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "First chat",
      },
      {
        key: "websocket:chat-b",
        channel: "websocket",
        chatId: "chat-b",
        createdAt: "2026-04-16T11:00:00Z",
        updatedAt: "2026-04-16T11:00:00Z",
        preview: "Second chat",
      },
    ];
    const initialState = {
      schema_version: 1,
      pinned_keys: ["websocket:chat-b"],
      archived_keys: ["websocket:chat-a"],
      title_overrides: { "websocket:chat-b": "Roadmap" },
      tags_by_key: {},
      collapsed_groups: {},
      view: {
        density: "comfortable",
        show_previews: false,
        show_timestamps: false,
        show_archived: false,
        sort: "updated_desc",
      },
      updated_at: null,
    };
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(async (url: string | URL | Request) => {
        const href = String(url);
        if (href === "/api/webui/sidebar-state") {
          return { ok: true, json: async () => initialState };
        }
        return { ok: false, status: 404 };
      }),
    );

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    act(() => {
      statusHandlers.forEach((handler) => handler("open"));
    });
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    await waitFor(() =>
      expect(within(sidebar).getByText("Pinned")).toBeInTheDocument(),
    );
    expect(within(sidebar).getByRole("button", { name: /^Roadmap$/ })).toBeInTheDocument();
    expect(within(sidebar).queryByRole("button", { name: /^First chat$/ })).not.toBeInTheDocument();

    fireEvent.click(within(sidebar).getByRole("button", { name: "Show archived" }));
    await waitFor(() =>
      expect(within(sidebar).getByText("Archived")).toBeInTheDocument(),
    );
    expect(within(sidebar).getByRole("button", { name: /^First chat$/ })).toBeInTheDocument();
    expect(setSidebarStateSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        view: expect.objectContaining({ show_archived: true }),
      }),
      expect.any(String),
    );

    expect(within(sidebar).queryByRole("button", { name: "View" })).not.toBeInTheDocument();
  });

  it("sorts chats by displayed title when A-Z is persisted", async () => {
    mockSessions = [
      {
        key: "websocket:zulu",
        channel: "websocket",
        chatId: "zulu",
        createdAt: "2026-04-16T12:00:00Z",
        updatedAt: "2026-04-16T12:00:00Z",
        title: "Zulu work",
        preview: "later",
      },
      {
        key: "websocket:new",
        channel: "websocket",
        chatId: "new",
        createdAt: "2026-04-15T12:00:00Z",
        updatedAt: "2026-04-15T12:00:00Z",
        preview: "hi nanobot",
      },
      {
        key: "websocket:alpha",
        channel: "websocket",
        chatId: "alpha",
        createdAt: "2026-04-14T12:00:00Z",
        updatedAt: "2026-04-14T12:00:00Z",
        title: "Alpha plan",
        preview: "earlier",
      },
    ];
    const initialState = {
      schema_version: 1,
      pinned_keys: [],
      archived_keys: [],
      title_overrides: {},
      tags_by_key: {},
      collapsed_groups: {},
      view: {
        density: "comfortable",
        show_previews: false,
        show_timestamps: false,
        show_archived: false,
        sort: "title_asc",
      },
      updated_at: null,
    };
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(async (url: string | URL | Request) => {
        const href = String(url);
        if (href === "/api/webui/sidebar-state") {
          return { ok: true, json: async () => initialState };
        }
        return { ok: false, status: 404 };
      }),
    );

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    await waitFor(() =>
      expect(within(sidebar).getByText("Topics")).toBeInTheDocument(),
    );
    const group = within(sidebar).getByText("Topics").closest("section");
    expect(group).toBeTruthy();
    const labels = within(group as HTMLElement)
      .getAllByRole("button")
      .map((button) => button.textContent?.trim())
      .filter(Boolean);

    expect(labels).toEqual(["Alpha plan", "New topic", "Zulu work"]);
  });

  it("shows running and completed session indicators in the sidebar", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Working chat",
      },
      {
        key: "websocket:chat-b",
        channel: "websocket",
        chatId: "chat-b",
        createdAt: "2026-04-16T11:00:00Z",
        updatedAt: "2026-04-16T11:00:00Z",
        preview: "Quiet chat",
      },
    ];

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    await waitFor(() =>
      expect(
        within(sidebar).getByRole("button", { name: /^Working chat$/ }),
      ).toBeInTheDocument(),
    );

    act(() => {
      for (const handler of runStatusHandlers) handler("chat-a", 12_345);
    });
    expect(within(sidebar).getByRole("img", { name: "Agent running" })).toBeInTheDocument();

    act(() => {
      for (const handler of runStatusHandlers) handler("chat-a", null);
    });
    expect(within(sidebar).queryByRole("img", { name: "Agent running" }))
      .not.toBeInTheDocument();
    expect(within(sidebar).getByRole("img", { name: "New activity" })).toBeInTheDocument();

    await act(async () => {
      fireEvent.click(within(sidebar).getByRole("button", { name: /^Working chat$/ }));
    });
    expect(within(sidebar).queryByRole("img", { name: "New activity" }))
      .not.toBeInTheDocument();
  });

  it("does not show an updated dot later when the active session finishes", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Active work",
      },
      {
        key: "websocket:chat-b",
        channel: "websocket",
        chatId: "chat-b",
        createdAt: "2026-04-16T11:00:00Z",
        updatedAt: "2026-04-16T11:00:00Z",
        preview: "Other chat",
      },
    ];

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    await waitFor(() =>
      expect(
        within(sidebar).getByRole("button", { name: /^Active work$/ }),
      ).toBeInTheDocument(),
    );

    await act(async () => {
      fireEvent.click(within(sidebar).getByRole("button", { name: /^Active work$/ }));
    });
    await waitFor(() => expect(document.title).toContain("Active work"));

    act(() => {
      for (const handler of runStatusHandlers) handler("chat-a", 12_345);
    });
    expect(within(sidebar).getByRole("img", { name: "Agent running" })).toBeInTheDocument();

    act(() => {
      for (const handler of runStatusHandlers) handler("chat-a", null);
    });
    expect(within(sidebar).queryByRole("img", { name: "Agent running" }))
      .not.toBeInTheDocument();
    expect(within(sidebar).queryByRole("img", { name: "New activity" }))
      .not.toBeInTheDocument();

    await act(async () => {
      fireEvent.click(within(sidebar).getByRole("button", { name: /^Other chat$/ }));
    });
    expect(within(sidebar).queryByRole("img", { name: "New activity" }))
      .not.toBeInTheDocument();
  });

  it("marks inactive sessions when a thread update arrives", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Open chat",
      },
      {
        key: "websocket:chat-b",
        channel: "websocket",
        chatId: "chat-b",
        createdAt: "2026-04-16T11:00:00Z",
        updatedAt: "2026-04-16T11:00:00Z",
        preview: "Scheduled update target",
      },
    ];

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    await act(async () => {
      fireEvent.click(within(sidebar).getByRole("button", { name: /^Open chat$/ }));
    });

    act(() => {
      for (const handler of sessionUpdateHandlers) handler("chat-b", "thread");
    });

    expect(within(sidebar).getByRole("img", { name: "New activity" })).toBeInTheDocument();

    await act(async () => {
      fireEvent.click(within(sidebar).getByRole("button", { name: /^Scheduled update target$/ }));
    });

    expect(within(sidebar).queryByRole("img", { name: "New activity" }))
      .not.toBeInTheDocument();
  });

  it("restores sidebar run indicators after a page reload", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Running after reload",
        runStartedAt: 12_345,
      },
      {
        key: "websocket:chat-b",
        channel: "websocket",
        chatId: "chat-b",
        createdAt: "2026-04-16T11:00:00Z",
        updatedAt: "2026-04-16T11:00:00Z",
        preview: "Completed after reload",
      },
    ];
    localStorage.setItem(
      "nanobot-webui.sidebar.session-updates.v1",
      JSON.stringify(["chat-b"]),
    );

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    await waitFor(() =>
      expect(within(sidebar).getByRole("img", { name: "Agent running" })).toBeInTheDocument(),
    );
    expect(within(sidebar).getByRole("img", { name: "New activity" })).toBeInTheDocument();
    expect(attachSpy).toHaveBeenCalledWith("chat-a");
  });

  it("restores the active chat from the URL hash after a page reload", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Active after reload",
      },
      {
        key: "websocket:chat-b",
        channel: "websocket",
        chatId: "chat-b",
        createdAt: "2026-04-16T11:00:00Z",
        updatedAt: "2026-04-16T11:00:00Z",
        preview: "Other chat",
      },
    ];
    window.history.replaceState(
      null,
      "",
      `/#/chat/${encodeURIComponent("websocket:chat-a")}`,
    );

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    await waitFor(() => expect(document.title).toBe("Active after reload · Kohaku"));
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    expect(
      within(sidebar).getByRole("button", { name: /^Active after reload$/ }),
    ).toBeInTheDocument();
    expect(window.location.hash).toBe(
      `#/chat/${encodeURIComponent("websocket:chat-a")}`,
    );
  });

  it("opens the settings view from the sidebar footer", async () => {
    const user = userEvent.setup();
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Existing chat",
      },
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const href = String(input);
        if (href === "/api/settings/api-service") {
          return jsonResponse({
            installed: false,
            running: false,
            managed: false,
            host: "127.0.0.1",
            port: 8900,
            timeout: 120,
            endpoint: "http://127.0.0.1:8900/v1",
            command: "kohaku serve",
          });
        }
        if (href === "/api/settings/provider-models?provider=openai") {
          return jsonResponse({
            provider: "openai",
            label: "OpenAI",
            status: "available",
            catalog_kind: "official",
            models: [
              { id: "openai/gpt-4o", owned_by: "openai", context_window: 128000 },
              { id: "openai/gpt-4o-mini", owned_by: "openai", context_window: 128000 },
            ],
            model_count: 2,
            fetched_at: 1,
          });
        }
        if (href.includes("/api/settings")) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              agent: {
                model: "openai/gpt-4o",
                provider: "auto",
                resolved_provider: "openai",
                has_api_key: true,
                model_preset: "primary",
                max_tokens: 8192,
                context_window_tokens: 65536,
                temperature: 0.1,
                reasoning_effort: null,
                timezone: "UTC",
                tool_hint_max_length: 40,
              },
              model_presets: [
                {
                  name: "primary",
                  label: "Primary",
                  active: true,
                  is_default: false,
                  model: "openai/gpt-4o",
                  provider: "auto",
                  resolved_provider: "openai",
                  max_tokens: 8192,
                  context_window_tokens: 65536,
                  temperature: 0.1,
                  reasoning_effort: null,
                },
                {
                  name: "deep",
                  label: "deep",
                  active: false,
                  is_default: false,
                  model: "anthropic/claude-opus-4-5",
                  provider: "anthropic",
                  max_tokens: 8192,
                  context_window_tokens: 200000,
                  temperature: 0.1,
                  reasoning_effort: "high",
                },
              ],
              model_call_order: ["primary", "deep"],
              model_call_order_editable: true,
              providers: [
                {
                  name: "openai",
                  label: "OpenAI",
                  configured: true,
                  api_key_hint: "open••••-key",
                },
                {
                  name: "openrouter",
                  label: "OpenRouter",
                  configured: false,
                  api_key_required: true,
                  default_api_base: "https://openrouter.ai/api/v1",
                },
                {
                  name: "ant_ling",
                  label: "Ant Ling",
                  configured: false,
                  api_key_required: true,
                  default_api_base: "https://api.ant-ling.com/v1",
                },
                {
                  name: "azure_openai",
                  label: "Azure OpenAI",
                  configured: false,
                  api_key_required: true,
                },
                {
                  name: "huggingface",
                  label: "Hugging Face",
                  configured: false,
                  api_key_required: true,
                },
                {
                  name: "siliconflow",
                  label: "SiliconFlow",
                  configured: false,
                  api_key_required: true,
                },
                {
                  name: "volcengine",
                  label: "VolcEngine",
                  configured: false,
                  api_key_required: true,
                },
                {
                  name: "byteplus",
                  label: "BytePlus",
                  configured: false,
                  api_key_required: true,
                },
                {
                  name: "qianfan",
                  label: "Qianfan",
                  configured: false,
                  api_key_required: true,
                },
                {
                  name: "atomic_chat",
                  label: "Atomic Chat",
                  configured: false,
                  api_key_required: false,
                  default_api_base: "http://localhost:1337/v1",
                },
              ],
              web_search: {
                provider: "brave",
                api_key_hint: "BSAo••••ew20",
                base_url: null,
                max_results: 5,
                timeout: 30,
                providers: [
                  { name: "duckduckgo", label: "DuckDuckGo", credential: "none" },
                  { name: "brave", label: "Brave Search", credential: "api_key" },
                  { name: "tavily", label: "Tavily", credential: "api_key" },
                ],
              },
              web: {
                enable: true,
                proxy: null,
                user_agent: null,
                search: { max_results: 5, timeout: 30 },
                fetch: { use_jina_reader: true, provider: "auto" },
                browser: {
                  cdp_url: "",
                  attached: false,
                  target: "auto",
                  desktop_available: false,
                  pin_tab: true,
                  session: "default",
                  launch_command: "",
                  launch_wait_seconds: 20,
                },
              },
              image_generation: {
                enabled: false,
                provider: "openrouter",
                provider_configured: true,
                model: "openai/gpt-5.4-image-2",
                default_aspect_ratio: "1:1",
                default_image_size: "1K",
                max_images_per_turn: 4,
                save_dir: "generated",
                providers: [
                  {
                    name: "openrouter",
                    label: "OpenRouter",
                    configured: true,
                    api_key_hint: "sk-o••••test",
                    api_base: "https://openrouter.ai/api/v1",
                    default_api_base: "https://openrouter.ai/api/v1",
                  },
                  {
                    name: "gemini",
                    label: "Gemini",
                    configured: false,
                    api_key_hint: null,
                    api_base: null,
                    default_api_base: "https://generativelanguage.googleapis.com/v1beta/openai/",
                  },
                ],
              },
              runtime: {
                config_path: "/tmp/config.json",
                workspace_path: "/tmp/workspace",
                gateway_host: "127.0.0.1",
                gateway_port: 18790,
                heartbeat: {
                  enabled: true,
                  interval_s: 1800,
                },
                dream: {
                  schedule: "every 2h",
                },
                unified_session: false,
              },
              advanced: {
                restrict_to_workspace: false,
                webui_allow_local_service_access: true,
                webui_default_access_mode: "default",
                private_service_protection_enabled: true,
                ssrf_whitelist_count: 0,
                mcp_server_count: 0,
                exec_enabled: true,
                exec_sandbox: null,
                exec_path_prepend_set: false,
                exec_path_append_set: false,
              },
              requires_restart: false,
            }),
          };
        }
        return { ok: false, status: 404, json: async () => ({}) };
      }),
    );

    localStorage.setItem(
      "nanobot-webui.settings-preferences",
      JSON.stringify({ brandLogos: true }),
    );
    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    const searchButton = within(sidebar).getByRole("button", { name: "Search" });
    const automationsButton = within(sidebar).getByRole("button", { name: "Automations" });
    expect(
      searchButton.compareDocumentPosition(automationsButton) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    await user.click(within(sidebar).getByRole("button", { name: "Settings" }));

    expect(
      await screen.findByRole("navigation", { name: "Settings sections" }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Overview" })).not.toBeInTheDocument();
    expect(document.title).toBe("Settings · Kohaku");
    expect(screen.getByTestId("overview-logo-openai")).toBeInTheDocument();
    expect(screen.getByTestId("overview-logo-brave")).toBeInTheDocument();
    expect(screen.getByTestId("overview-logo-openrouter")).toBeInTheDocument();
    expect(screen.queryByTestId("overview-logo-kohaku-gateway")).not.toBeInTheDocument();
    expect(screen.queryByTestId("overview-logo-nanobot-workspace")).not.toBeInTheDocument();
    expect(screen.queryByRole("navigation", { name: "Sidebar navigation" })).not.toBeInTheDocument();
    const settingsNav = screen.getByRole("navigation", { name: "Settings sections" });
    expect(settingsNav.className).not.toContain("overflow-x-auto");
    expect(within(settingsNav).getByRole("button", { name: "Settings: Overview" })).toBeInTheDocument();
    expect(within(settingsNav).getByRole("button", { name: "Overview" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(within(settingsNav).getByRole("button", { name: "Models" })).toBeInTheDocument();
    expect(within(settingsNav).queryByRole("button", { name: "Providers" })).not.toBeInTheDocument();
    expect(within(settingsNav).getByRole("button", { name: "Image" })).toBeInTheDocument();
    expect(within(settingsNav).queryByRole("button", { name: "Files" })).not.toBeInTheDocument();
    expect(within(settingsNav).getByRole("button", { name: "Web" })).toBeInTheDocument();
    expect(within(settingsNav).getByRole("button", { name: "Apps" })).toBeInTheDocument();
    expect(within(settingsNav).getByRole("button", { name: "Skills" })).toBeInTheDocument();
    expect(within(settingsNav).getByRole("button", { name: "Security" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Sign out" })).not.toBeInTheDocument();
    fireEvent.pointerDown(within(settingsNav).getByRole("button", { name: "Settings: Overview" }));
    fireEvent.click(await screen.findByRole("menuitem", { name: "Appearance" }));
    expect(screen.getByText("Brand logos")).toBeInTheDocument();
    expect(screen.getByRole("switch", { name: "Brand logos" })).toBeInTheDocument();
    expect(
      screen.queryByText("Switch between light and dark appearance."),
    ).not.toBeInTheDocument();
    expect(screen.queryByText("Choose the language used by the WebUI.")).not.toBeInTheDocument();
    expect(screen.queryByText("Stored only in this browser.")).not.toBeInTheDocument();
    expect(within(settingsNav).getByRole("button", { name: "Settings: Appearance" })).toBeInTheDocument();
    fireEvent.pointerDown(within(settingsNav).getByRole("button", { name: "Settings: Appearance" }));
    fireEvent.click(await screen.findByRole("menuitem", { name: "Models" }));
    expect(screen.queryByText("AI")).not.toBeInTheDocument();
    expect(screen.getByText("Model presets")).toBeInTheDocument();
    expect(screen.queryByText("Model call order")).not.toBeInTheDocument();
    // Presets are enabled from the available-models list and edited inline;
    // settings-models.test.tsx covers that flow. Here, only check the page
    // lists the configured presets in call order.
    expect(screen.queryByRole("button", { name: "New model preset" })).not.toBeInTheDocument();
    expect(screen.getByTestId("model-call-order-row-primary")).toBeInTheDocument();
    expect(screen.getByTestId("model-call-order-row-deep")).toBeInTheDocument();
    expect(screen.queryByText("Unsaved changes.")).not.toBeInTheDocument();
    expect(screen.getByText("Model providers")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add your own model provider" })).toBeInTheDocument();
    expect(screen.queryByText("OpenRouter")).not.toBeInTheDocument();
    expect(screen.queryByText("Ant Ling")).not.toBeInTheDocument();
    expect(
      screen.queryByText(
        "Bring your own provider keys. Kohaku reads these values from the current config and only configured providers can be used in model presets.",
      ),
    ).not.toBeInTheDocument();
    expect(screen.queryByText("azure_openai")).not.toBeInTheDocument();
    expect(screen.getByTestId("provider-logo-openai")).toBeInTheDocument();
    expect(screen.queryByText(/Product names, logos, and brands/)).not.toBeInTheDocument();
    expect(screen.queryByText("Not configured")).not.toBeInTheDocument();
    const clickProviderRow = async (label: string) => {
      const providerLabel = (await screen.findAllByText(label))
        .find((element) => element.className.includes("font-semibold"));
      expect(providerLabel).toBeTruthy();
      fireEvent.click(providerLabel!);
    };
    const chooseProvider = async (label: string) => {
      fireEvent.pointerDown(
        screen.getByRole("button", { name: "Add your own model provider" }),
      );
      fireEvent.click(await screen.findByRole("menuitem", { name: label }));
    };
    await clickProviderRow("OpenAI");
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    fireEvent.change(screen.getByPlaceholderText("Leave blank to keep the current key"), {
      target: { value: "unsaved-openai-key" },
    });
    await clickProviderRow("OpenAI");
    await chooseProvider("OpenRouter");
    await clickProviderRow("OpenRouter");
    await clickProviderRow("OpenAI");
    expect(screen.getByText("open••••-key")).toBeInTheDocument();
    expect(screen.queryByDisplayValue("unsaved-openai-key")).not.toBeInTheDocument();
    await clickProviderRow("OpenAI");
    await chooseProvider("Ant Ling");
    expect(screen.getByDisplayValue("https://api.ant-ling.com/v1")).toBeInTheDocument();
    await clickProviderRow("Ant Ling");
    await chooseProvider("Atomic Chat");
    expect(screen.getByDisplayValue("http://localhost:1337/v1")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save provider" })).toBeEnabled();

    fireEvent.click(within(settingsNav).getByRole("button", { name: "Image" }));
    expect(screen.queryByRole("heading", { name: "Image" })).not.toBeInTheDocument();
    expect(screen.getByRole("switch", { name: "Image generation" })).toBeInTheDocument();
    expect(screen.getByText("Provider status")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "openai/gpt-5.4-image-2" })).toBeInTheDocument();
    expect(screen.getByText("Save directory")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled();
    expect(
      screen.queryByText(
        "Expose generate_image in chats when a configured image provider is available.",
      ),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByText("Choose a model supported by the selected image provider."),
    ).not.toBeInTheDocument();

    fireEvent.click(within(settingsNav).getByRole("button", { name: "Web" }));
    expect(screen.getByText("Search provider")).toBeInTheDocument();
    expect(screen.getByRole("switch", { name: "Jina reader" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Brave Search/ })).toBeInTheDocument();
    expect(screen.getByTestId("provider-picker-logo-brave")).toBeInTheDocument();
    expect(screen.getByText("BSAo••••ew20")).toBeInTheDocument();
    expect(
      screen.queryByText("Choose the backend used by the web search tool."),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByText("Results returned by each web_search call."),
    ).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    fireEvent.change(screen.getByPlaceholderText("Leave blank to keep the current key"), {
      target: { value: "unsaved-brave-key" },
    });
    fireEvent.pointerDown(screen.getByRole("button", { name: /Brave Search/ }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Tavily" }));
    fireEvent.pointerDown(screen.getByRole("button", { name: /Tavily/ }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Brave Search" }));
    expect(screen.getByText("BSAo••••ew20")).toBeInTheDocument();
    expect(screen.queryByDisplayValue("unsaved-brave-key")).not.toBeInTheDocument();

    fireEvent.click(within(settingsNav).getByRole("button", { name: "System" }));
    expect(screen.queryByText("Regional")).not.toBeInTheDocument();
    expect(screen.getByText("Timezone")).toBeInTheDocument();
    expect(
      screen.queryByText("Used for schedules and time-aware replies."),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByText("Restart Kohaku to apply runtime changes."),
    ).not.toBeInTheDocument();
    expect(screen.queryByText("Bot name")).not.toBeInTheDocument();
    expect(screen.queryByText("Bot icon")).not.toBeInTheDocument();
    expect(screen.queryByText("Tool hint length")).not.toBeInTheDocument();
    expect(screen.queryByText("Heartbeat")).not.toBeInTheDocument();
    expect(screen.queryByText("Dream")).not.toBeInTheDocument();
    expect(screen.queryByText("Unified session")).not.toBeInTheDocument();
    expect(screen.getByText("Agent home")).toBeInTheDocument();
    expect(screen.getByText("Stores agent instructions, memory, skills, and default outputs.")).toBeInTheDocument();
    const changeAgentHome = screen.getByText("Change agent home");
    expect(changeAgentHome.closest("details")).not.toHaveAttribute("open");
    fireEvent.click(changeAgentHome);
    expect(screen.getByText(/Update agents.defaults.workspace in the configuration file shown above/)).toBeVisible();
    expect(screen.getByText(/Existing agent files are not moved automatically/)).toBeVisible();
    expect(screen.queryByText("Default workspace")).not.toBeInTheDocument();
    expect(screen.getByText("UTC")).toBeInTheDocument();
    expect(screen.queryByPlaceholderText("Search timezone")).not.toBeInTheDocument();
    expect(screen.queryByRole("listbox", { name: "Select timezone" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "UTC" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Save" })).not.toBeInTheDocument();
    expect(
      screen.queryByText("Connect SDKs and agents through a local /v1 endpoint."),
    ).not.toBeInTheDocument();
    expect(screen.queryByText("The API uses this local port.")).not.toBeInTheDocument();
  });

  it("restores the settings section from the URL hash after a page reload", async () => {
    mockFetchRoutes({ "/api/settings": baseSettingsPayload() });
    window.history.replaceState(null, "", "/#/settings?section=voice");

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    expect(await screen.findByRole("heading", { name: "Voice input" })).toBeInTheDocument();
    expect(window.location.hash).toBe("#/settings?section=voice");
  });

  it("keeps the backend timezone without writing settings on mount", async () => {
    const initialSettings = baseSettingsPayload();
    mockFetchRoutes({
      "/api/settings": initialSettings,
    });
    window.history.replaceState(null, "", "/#/settings?section=runtime");

    render(<App />);

    expect(await screen.findByText("UTC")).toBeInTheDocument();
    expect(
      requestMutationSpy.mock.calls.some(([action]) => action === "settings.agent.update"),
    ).toBe(false);
    expect(screen.queryByRole("heading", { name: "Regional" })).not.toBeInTheDocument();
    expect(
      screen.queryByText("Used for schedules and time-aware replies."),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Save" })).not.toBeInTheDocument();
    expect(screen.queryByPlaceholderText("Search timezone")).not.toBeInTheDocument();
    const systemSection = screen.getByRole("heading", { name: "System" }).closest("section");
    expect(systemSection).not.toBeNull();
    const system = within(systemSection as HTMLElement);
    const timezoneLabel = system.getByText("Timezone");
    const restartButton = system.getByRole("button", { name: "Restart Kohaku" });
    expect(
      timezoneLabel.compareDocumentPosition(restartButton) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(
      system.queryByText("Restart Kohaku to apply runtime changes."),
    ).not.toBeInTheDocument();
  });

  it("falls back to Overview for the retired Files settings URL", async () => {
    mockFetchRoutes({ "/api/settings": baseSettingsPayload() });
    window.history.replaceState(null, "", "/#/settings?section=files");

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    expect(
      await screen.findByRole("navigation", { name: "Settings sections" }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Overview" })).not.toBeInTheDocument();
  });

  it("updates the URL hash when switching settings sections", async () => {
    mockFetchRoutes({ "/api/settings": baseSettingsPayload() });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "Settings" }));
    expect(
      await screen.findByRole("navigation", { name: "Settings sections" }),
    ).toBeInTheDocument();
    expect(window.location.hash).toBe("#/settings");

    const settingsNav = screen.getByRole("navigation", { name: "Settings sections" });
    const overviewButton = within(settingsNav).getByRole("button", {
      name: "Overview",
      exact: true,
    });
    const modelsButton = within(settingsNav).getByRole("button", {
      name: "Models",
      exact: true,
    });
    const settingsHighlight = within(settingsNav).getByTestId(
      "settings-selection-highlight",
    );

    expect(overviewButton).toHaveAttribute("aria-current", "page");
    expect(overviewButton).not.toHaveClass("bg-sidebar-accent");
    expect(overviewButton).toHaveClass("transition-[color]");
    expect(settingsHighlight).toHaveAttribute("data-active-id", "overview");

    fireEvent.click(modelsButton);

    expect(await screen.findByText("Model presets")).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Models" })).not.toBeInTheDocument();
    expect(window.location.hash).toBe("#/settings?section=models");
    expect(modelsButton).toHaveAttribute("aria-current", "page");
    expect(settingsHighlight).toHaveAttribute("data-active-id", "models");

    const voiceButton = within(settingsNav).getByRole("button", {
      name: "Voice",
      exact: true,
    });
    fireEvent.click(voiceButton);

    expect(await screen.findByRole("heading", { name: "Voice input" })).toBeInTheDocument();
    expect(window.location.hash).toBe("#/settings?section=voice");
    expect(voiceButton).toHaveAttribute("aria-current", "page");
    expect(settingsHighlight).toHaveAttribute("data-active-id", "voice");
  });

  it("transitions between Apps and Skills inside Settings", async () => {
    mockFetchRoutes({
      "/api/settings": baseSettingsPayload(),
      "/api/settings/cli-apps": { apps: [], installed_count: 0, catalog_updated_at: "2026-04-18" },
      "/api/settings/mcp-presets": { presets: [], installed_count: 0 },
      "/api/webui/skills": { skills: [] },
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "Settings" }));

    const settingsNav = await screen.findByRole("navigation", { name: "Settings sections" });
    fireEvent.click(within(settingsNav).getByRole("button", { name: "Apps" }));

    expect(screen.queryByRole("heading", { name: "Apps" })).not.toBeInTheDocument();
    expect(screen.queryByText("Add tools to Kohaku, then @ them in chat.")).not.toBeInTheDocument();
    expect(screen.queryByRole("navigation", { name: "Sidebar navigation" })).not.toBeInTheDocument();
    expect(within(settingsNav).getByRole("button", { name: "Apps" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(screen.getByTestId("settings-section-transition")).toHaveAttribute(
      "data-settings-section",
      "apps",
    );
    expect(screen.getByTestId("settings-section-transition")).toHaveClass(
      "animate-in",
      "fade-in-0",
      "duration-150",
      "motion-reduce:animate-none",
    );
    expect(screen.getByTestId("settings-section-transition")).not.toHaveClass(
      "slide-in-from-bottom-1",
    );
    expect(document.title).toBe("Settings · Kohaku");
    expect(window.location.hash).toBe("#/settings?section=apps");

    fireEvent.click(within(settingsNav).getByRole("button", { name: "Skills" }));

    await waitFor(() => {
      expect(screen.getByTestId("settings-section-transition")).toHaveAttribute(
        "data-settings-section",
        "skills",
      );
    });
    expect(within(settingsNav).getByRole("button", { name: "Skills" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(document.title).toBe("Settings · Kohaku");
    expect(window.location.hash).toBe("#/settings?section=skills");
  });

  it("returns from settings to the blank start page when no session was active", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "First chat",
      },
      {
        key: "websocket:chat-b",
        channel: "websocket",
        chatId: "chat-b",
        createdAt: "2026-04-16T11:00:00Z",
        updatedAt: "2026-04-16T11:00:00Z",
        preview: "Second chat",
      },
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes("/api/settings")) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              agent: {
                model: "openai/gpt-4o",
                provider: "openai",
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
              model_presets: [
                {
                  name: "default",
                  label: "Default",
                  active: true,
                  is_default: true,
                  model: "openai/gpt-4o",
                  provider: "openai",
                  max_tokens: 8192,
                  context_window_tokens: 65536,
                  temperature: 0.1,
                  reasoning_effort: null,
                },
              ],
              providers: [{ name: "openai", label: "OpenAI", configured: true }],
              web_search: {
                provider: "duckduckgo",
                api_key_hint: null,
                base_url: null,
                max_results: 5,
                timeout: 30,
                providers: [
                  { name: "duckduckgo", label: "DuckDuckGo", credential: "none" },
                  { name: "brave", label: "Brave Search", credential: "api_key" },
                ],
              },
              web: {
                enable: true,
                proxy: null,
                user_agent: null,
                search: { max_results: 5, timeout: 30 },
                fetch: { use_jina_reader: true, provider: "auto" },
                browser: {
                  cdp_url: "",
                  attached: false,
                  target: "auto",
                  desktop_available: false,
                  pin_tab: true,
                  session: "default",
                  launch_command: "",
                  launch_wait_seconds: 20,
                },
              },
              image_generation: {
                enabled: false,
                provider: "openrouter",
                provider_configured: false,
                model: "openai/gpt-5.4-image-2",
                default_aspect_ratio: "1:1",
                default_image_size: "1K",
                max_images_per_turn: 4,
                save_dir: "generated",
                providers: [
                  {
                    name: "openrouter",
                    label: "OpenRouter",
                    configured: false,
                    api_key_hint: null,
                    api_base: null,
                    default_api_base: "https://openrouter.ai/api/v1",
                  },
                ],
              },
              runtime: {
                config_path: "/tmp/config.json",
                workspace_path: "/tmp/workspace",
                gateway_host: "127.0.0.1",
                gateway_port: 18790,
                heartbeat: {
                  enabled: true,
                  interval_s: 1800,
                },
                dream: {
                  schedule: "every 2h",
                },
                unified_session: false,
              },
              advanced: {
                restrict_to_workspace: false,
                webui_allow_local_service_access: true,
                webui_default_access_mode: "default",
                private_service_protection_enabled: true,
                ssrf_whitelist_count: 0,
                mcp_server_count: 0,
                exec_enabled: true,
                exec_sandbox: null,
                exec_path_prepend_set: false,
                exec_path_append_set: false,
              },
              requires_restart: false,
            }),
          };
        }
        return { ok: false, status: 404, json: async () => ({}) };
      }),
    );

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "New topic" }));
    await waitFor(() => expect(document.title).toBe("Kohaku"));

    fireEvent.click(within(sidebar).getByRole("button", { name: "Settings" }));
    expect(
      await screen.findByRole("navigation", { name: "Settings sections" }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Back to chat" }));

    await waitFor(() => expect(document.title).toBe("Kohaku"));
    expect(screen.getByText(HERO_GREETING_PATTERN)).toBeInTheDocument();
  });

  it("filters sessions in the centered search dialog", async () => {
    mockSessions = [
      {
        key: "websocket:chat-alpha",
        channel: "websocket",
        chatId: "chat-alpha",
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        title: "Q2 roadmap",
        preview: "Project planning notes",
      },
      {
        key: "websocket:chat-beta",
        channel: "websocket",
        chatId: "chat-beta",
        createdAt: "2026-04-15T10:00:00Z",
        updatedAt: "2026-04-15T10:00:00Z",
        preview: "Travel ideas",
      },
    ];

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    expect(within(sidebar).getByText("Q2 roadmap")).toBeInTheDocument();
    expect(within(sidebar).getByText("Travel ideas")).toBeInTheDocument();
    const newChatButton = within(sidebar).getByRole("button", { name: "New topic" });
    const searchButton = within(sidebar).getByRole("button", { name: "Search" });
    expect(
      newChatButton.compareDocumentPosition(searchButton) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();

    fireEvent.click(searchButton);
    const dialog = await screen.findByRole("dialog", { name: "Search" });
    expect(dialog).toHaveClass("origin-center");
    expect(dialog.className).not.toContain("translate-x");
    expect(dialog.className).not.toContain("translate-y");
    expect(dialog.querySelector("kbd")).toBeNull();
    expect(within(dialog).getByText("Q2 roadmap")).toBeInTheDocument();
    expect(within(dialog).getByText("Travel ideas")).toBeInTheDocument();
    expect(within(dialog).queryByText("websocket")).not.toBeInTheDocument();
    expect(within(dialog).queryByText("#1")).not.toBeInTheDocument();

    fireEvent.change(within(dialog).getByRole("textbox", { name: "Search" }), {
      target: { value: "planning" },
    });

    expect(within(dialog).getByText("Q2 roadmap")).toBeInTheDocument();
    expect(within(dialog).queryByText("Travel ideas")).not.toBeInTheDocument();
    expect(within(sidebar).getByText("Travel ideas")).toBeInTheDocument();

    fireEvent.change(within(dialog).getByRole("textbox", { name: "Search" }), {
      target: { value: "road q2" },
    });

    expect(within(dialog).getByText("Q2 roadmap")).toBeInTheDocument();
    expect(within(dialog).queryByText("Travel ideas")).not.toBeInTheDocument();

    fireEvent.click(within(dialog).getByRole("button", { name: /Q2 roadmap/ }));

    await waitFor(() =>
      expect(screen.queryByRole("dialog", { name: "Search" })).not.toBeInTheDocument(),
    );
  });

  it("opens search from the keyboard shortcut", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Existing chat",
      },
    ];

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    fireEvent.keyDown(window, { key: "k", metaKey: true });

    const dialog = await screen.findByRole("dialog", { name: "Search" });
    expect(within(dialog).queryByText("Global actions")).not.toBeInTheDocument();
    expect(within(dialog).getByText("Existing chat")).toBeInTheDocument();

    const textbox = within(dialog).getByRole("textbox", { name: "Search" });
    fireEvent.change(textbox, { target: { value: "missing" } });
    expect(within(dialog).queryByText("Existing chat")).not.toBeInTheDocument();

    fireEvent.change(textbox, { target: { value: "existing" } });
    expect(within(dialog).getByText("Existing chat")).toBeInTheDocument();

    fireEvent.keyDown(textbox, { key: "Enter" });
    await waitFor(() =>
      expect(screen.queryByRole("dialog", { name: "Search" })).not.toBeInTheDocument(),
    );
    expect(createChatSpy).not.toHaveBeenCalled();
  });

  it.each([
    ["Command", { metaKey: true }],
    ["Control", { ctrlKey: true }],
  ])("starts a new chat from the %s keyboard shortcut", async (_label, modifier) => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Existing chat",
      },
    ];

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    fireEvent.keyDown(window, { key: "O", shiftKey: true, ...modifier });

    expect(window.location.hash).toBe("#/new");
  });

  it("closes search when starting a new chat from the keyboard shortcut", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Existing chat",
      },
    ];

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    fireEvent.keyDown(window, { key: "k", metaKey: true });
    expect(await screen.findByRole("dialog", { name: "Search" })).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "O", shiftKey: true, metaKey: true });

    await waitFor(() =>
      expect(screen.queryByRole("dialog", { name: "Search" })).not.toBeInTheDocument(),
    );
    expect(window.location.hash).toBe("#/new");
  });

  it("exposes the new chat keyboard shortcut in the sidebar title", async () => {
    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });

    const newChatButton = within(sidebar).getByRole("button", { name: "New topic" });
    expect(newChatButton).toHaveAttribute(
      "title",
      "New topic (Ctrl+Shift+O)",
    );
    expect(newChatButton).toHaveAttribute(
      "aria-keyshortcuts",
      "Meta+Shift+O Control+Shift+O",
    );
  });

  it("uses macOS shortcut glyphs in the sidebar title", async () => {
    setNavigatorPlatform("MacIntel");
    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });

    expect(within(sidebar).getByRole("button", { name: "New topic" })).toHaveAttribute(
      "title",
      "New topic (⌘⇧O)",
    );
  });

  it("keeps large sidebars light while search still covers every chat", async () => {
    mockSessions = Array.from({ length: 170 }, (_, index) => {
      const chatId = `chat-${index}`;
      return {
        key: `websocket:${chatId}`,
        channel: "websocket" as const,
        chatId,
        createdAt: new Date(Date.UTC(2026, 3, 16, 12, 0 - index)).toISOString(),
        updatedAt: new Date(Date.UTC(2026, 3, 16, 12, 0 - index)).toISOString(),
        title: index === 169 ? "Hidden target" : `Bulk chat ${index}`,
        preview: "",
      };
    });

    render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());
    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    await waitFor(() =>
      expect(within(sidebar).getByRole("button", { name: "Bulk chat 0" })).toBeInTheDocument(),
    );
    expect(within(sidebar).queryByText("Hidden target")).not.toBeInTheDocument();
    expect(within(sidebar).getByRole("button", { name: "Show 10 more" })).toBeInTheDocument();

    fireEvent.click(within(sidebar).getByRole("button", { name: "Search" }));
    const dialog = await screen.findByRole("dialog", { name: "Search" });
    fireEvent.change(within(dialog).getByRole("textbox", { name: "Search" }), {
      target: { value: "hidden" },
    });
    expect(within(dialog).getByText("Hidden target")).toBeInTheDocument();
  });

  it("opens a blank start page without creating an empty chat", async () => {
    mockSessions = [
      {
        key: "websocket:chat-a",
        channel: "websocket",
        chatId: "chat-a",
        createdAt: "2026-04-16T10:00:00Z",
        updatedAt: "2026-04-16T10:00:00Z",
        preview: "Existing chat",
      },
    ];

    const matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: query.includes("900px"),
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }));
    vi.stubGlobal("matchMedia", matchMedia);

    const { container } = render(<App />);

    await waitFor(() => expect(connectSpy).toHaveBeenCalled());

    fireEvent.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    const sidebarAside = container.querySelector('aside[data-testid="host-sidebar-flow"]') as HTMLElement;
    await waitFor(() => expect(sidebarAside.style.width).toBe("56px"));

    expect(screen.queryByRole("button", { name: "Start a new topic" })).not.toBeInTheDocument();
    const rail = screen.getByRole("navigation", { name: "Sidebar navigation" });
    expect(within(rail).getByRole("button", { name: "New topic" })).toBeInTheDocument();
    expect(within(rail).getByRole("button", { name: "Search" })).toBeInTheDocument();
    expect(within(rail).queryByRole("button", { name: "View" })).not.toBeInTheDocument();
    expect(within(rail).queryByText("Existing chat")).not.toBeInTheDocument();

    fireEvent.click(within(rail).getByRole("button", { name: "Toggle sidebar" }));
    await waitFor(() => expect(sidebarAside.style.width).toBe("232px"));

    const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
    fireEvent.click(within(sidebar).getByRole("button", { name: "New topic" }));
    expect(createChatSpy).not.toHaveBeenCalled();
    expect(screen.getByText(HERO_GREETING_PATTERN)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Start a new topic" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Toggle theme from header" })).not.toBeInTheDocument();
    expect(within(sidebar).getByRole("button", { name: "Settings" })).toBeInTheDocument();

    expect(within(sidebar).getByText("Existing chat")).toBeInTheDocument();
  });

  it("preserves the selected chat draft during automatic authentication refresh", async () => {
    vi.useFakeTimers();
    mockSessions = [{
      key: "websocket:existing-chat", channel: "websocket", chatId: "existing-chat",
      title: "Existing topic", preview: "", createdAt: null, updatedAt: null,
    }];
    window.history.replaceState(null, "", "/#/chat/websocket%3Aexisting-chat");
    vi.mocked(fetchBootstrap)
      .mockResolvedValueOnce({
        token: "tok-1",
        api_token: "token-A",
        ws_path: "/",
        expires_in: 30,
      })
      .mockResolvedValueOnce({
        token: "tok-2",
        api_token: "token-B",
        ws_path: "/",
        expires_in: 300,
      });
    vi.mocked(deriveWsUrl).mockImplementation(
      (_wsPath: string, token: string) => `ws://test?token=${token}`,
    );

    const { unmount } = render(<App />);
    await act(async () => {});

    expect(connectSpy).toHaveBeenCalled();
    expect(fetchBootstrap).toHaveBeenCalledTimes(1);
    const input = screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Message Existing topic" });
    fireEvent.change(input, { target: { value: "unsent draft" } });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000);
    });

    expect(fetchBootstrap).toHaveBeenCalledTimes(2);
    expect(updateUrlSpy).toHaveBeenCalledWith("ws://test?token=tok-2");
    const refreshedInput = screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Message Existing topic" });
    expect(refreshedInput).toBeEnabled();
    fireEvent.change(refreshedInput, { target: { value: `${refreshedInput.value} continued` } });
    expect(refreshedInput).toHaveValue("unsent draft continued");
    unmount();
  });

  it("reuses an in-flight pairing poll when the page becomes visible again", async () => {
    let resolvePairing!: (response: Response) => void;
    const pendingPairing = new Promise<Response>((resolve) => {
      resolvePairing = resolve;
    });
    const fetchMock = vi.fn((input: RequestInfo | URL) => (
      String(input) === "/api/settings/pairing"
        ? pendingPairing
        : Promise.resolve({ ok: false, status: 404 } as Response)
    ));
    vi.stubGlobal("fetch", fetchMock);
    const visibilityDescriptor = Object.getOwnPropertyDescriptor(document, "visibilityState");

    const setVisibility = (state: DocumentVisibilityState) => {
      Object.defineProperty(document, "visibilityState", {
        configurable: true,
        value: state,
      });
      document.dispatchEvent(new Event("visibilitychange"));
    };

    try {
      render(<App />);
      await waitFor(() => {
        expect(fetchMock.mock.calls.filter(([input]) => (
          String(input) === "/api/settings/pairing"
        ))).toHaveLength(1);
      });

      act(() => setVisibility("hidden"));
      act(() => setVisibility("visible"));

      expect(fetchMock.mock.calls.filter(([input]) => (
        String(input) === "/api/settings/pairing"
      ))).toHaveLength(1);
      await act(async () => {
        resolvePairing(jsonResponse({ requests: [] }));
        await pendingPairing;
      });
    } finally {
      if (visibilityDescriptor) {
        Object.defineProperty(document, "visibilityState", visibilityDescriptor);
      } else {
        delete (document as Document & {
          visibilityState?: DocumentVisibilityState;
        }).visibilityState;
      }
    }
  });

  describe("SuperAgent master switch", () => {
    const existingChat = {
      key: "websocket:chat-a",
      channel: "websocket" as const,
      chatId: "chat-a",
      createdAt: "2026-04-16T10:00:00Z",
      updatedAt: "2026-04-16T10:00:00Z",
      preview: "Existing chat",
    };
    const projectsRequests = () => vi.mocked(fetch).mock.calls.filter(
      ([input]) => String(input).startsWith("/api/projects"),
    );
    const enableSuperAgent = (superagent = true, board = false) => {
      vi.mocked(fetchBootstrap).mockResolvedValue({
        token: "tok",
        api_token: "api-tok",
        ws_path: "/",
        expires_in: 300,
        runtime_capabilities: {
          can_restart_engine: false,
          can_pick_folder: false,
          can_open_logs: false,
          can_export_diagnostics: false,
          superagent,
          board,
        },
      });
    };
    const stubDesktopMatchMedia = () => {
      vi.stubGlobal("matchMedia", vi.fn().mockImplementation((query: string) => ({
        matches: query.includes("900px"),
        media: query,
        onchange: null,
        addListener: vi.fn(),
        removeListener: vi.fn(),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        dispatchEvent: vi.fn(),
      })));
    };

    function pollingOverview(linked = false, matchChatId = false): ProjectsOverviewResponse {
      const row: SessionAssignmentRowPayload = {
        assignment_id: "assignment-1", project_id: "project-1",
        role: "Worker", session_key: matchChatId ? "websocket:other-key" : existingChat.key,
        chat_id: existingChat.chatId, title: "Worker",
        origin: { store_identity: "store-1", session_key: existingChat.key, incarnation: "inc-1", generation: 0 },
        origin_status: "verified", model_preset: null, model_locality: "unknown",
        live_activity: { state: "idle", direction: null, direction_sequence: null, run_id: null, turn_id: null, started_at: null, can_stop: false },
        progress: { last_result_summary: null, last_result_at: null, next_action: null, settlement_status: "none", last_settled_at: null, last_settled_disposition: null, evidence_status: "none" },
        attention: { external_wait: null, open_questions: [], pending_approvals: [] },
      };
      return {
        observed_at: "2026-12-13T10:00:00Z",
        freshness: { active_refresh_ms: 5_000, idle_refresh_ms: 30_000, active_stale_ms: 10_000, idle_stale_ms: 60_000 },
        has_active_runs: true, active_run_count: 1, needs_attention_count: 0, top_attention: null,
        next_cursor: null, total_projects: 1,
        projects: [{
          id: "project-1", name: "Project", purpose: "", workspace_refs: [], archived: false,
          revision: 1, summary: "Working", counts: { active_runs: 1, needs_attention: 0 },
          attention_items: [], project_sessions: linked ? [row] : [],
        }],
      };
    }

    it.each([false, true])("polls a chat only after it becomes linked (chat id match: %s)", async matchChatId => {
      vi.useFakeTimers();
      enableSuperAgent();
      mockSessions = [existingChat];
      window.history.replaceState(null, "", "/#/chat/websocket%3Achat-a");
      let overview = pollingOverview();
      mockFetchRoutes({ "/api/projects/overview?include_archived=false": () => overview });
      render(<App />);
      await act(async () => {});
      expect(projectsRequests()).toHaveLength(1);
      await act(async () => { await vi.advanceTimersByTimeAsync(90_000); });
      expect(projectsRequests()).toHaveLength(1);

      overview = pollingOverview(true, matchChatId);
      await act(async () => {
        projectsInvalidatedHandlers.forEach(handler => handler({
          event: "projects_invalidated", reason: "assignment", project_ids: ["project-1"],
        }));
      });
      expect(projectsRequests()).toHaveLength(2);
      await act(async () => { await vi.advanceTimersByTimeAsync(5_000); });
      expect(projectsRequests()).toHaveLength(3);

      overview = pollingOverview();
      await act(async () => {
        projectsInvalidatedHandlers.forEach(handler => handler({
          event: "projects_invalidated", reason: "assignment", project_ids: ["project-1"],
        }));
      });
      expect(projectsRequests()).toHaveLength(4);
      await act(async () => { await vi.advanceTimersByTimeAsync(90_000); });
      expect(projectsRequests()).toHaveLength(4);
    });

    it.each(["home", "projects"])("keeps timed overview polling on %s", async view => {
      vi.useFakeTimers();
      enableSuperAgent();
      window.history.replaceState(null, "", view === "projects" ? "/#/projects" : "/");
      mockFetchRoutes({ "/api/projects/overview?include_archived=false": pollingOverview() });
      render(<App />);
      await act(async () => {});
      expect(projectsRequests()).toHaveLength(1);
      await act(async () => { await vi.advanceTimersByTimeAsync(5_000); });
      expect(projectsRequests()).toHaveLength(2);
    });

    it("keeps Home, Projects and projects polling off when the capability is missing", async () => {
      mockSessions = [existingChat];
      // A gateway/Mobile bootstrap that lists capabilities without `superagent`.
      vi.mocked(fetchBootstrap).mockResolvedValue({
        token: "tok",
        api_token: "api-tok",
        ws_path: "/",
        expires_in: 300,
        runtime_capabilities: {
          can_restart_engine: false,
          can_pick_folder: false,
          can_open_logs: false,
          can_export_diagnostics: false,
        },
      });

      render(<App />);
      await waitFor(() => expect(connectSpy).toHaveBeenCalled());
      const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });

      // The empty route is an ordinary new chat, not Kohaku Home.
      expect(window.location.hash).not.toMatch(/^#\/chat\//);
      const newChatButton = within(sidebar).getByRole("button", { name: "New topic" });
      expect(newChatButton).toHaveAttribute("aria-current", "page");
      expect(newChatButton).toHaveAttribute("aria-keyshortcuts", "Meta+Shift+O Control+Shift+O");
      expect(within(sidebar).getByTestId("actions-selection-highlight")).toHaveAttribute(
        "data-active-id",
        "new-chat",
      );
      expect(within(sidebar).queryByRole("button", { name: "Kohaku" })).not.toBeInTheDocument();
      expect(within(sidebar).queryByRole("button", { name: "Projects" })).not.toBeInTheDocument();
      expect(within(sidebar).queryByTestId("sidebar-new-manual-chat")).not.toBeInTheDocument();
      expect(screen.queryByTestId("live-work-strip")).not.toBeInTheDocument();

      // Opening an ordinary chat does not look up linked project context either.
      fireEvent.click(within(sidebar).getByText("Existing chat"));
      await waitFor(() => expect(window.location.hash).toBe("#/chat/websocket%3Achat-a"));
      act(() => {
        window.dispatchEvent(new Event("focus"));
      });

      fireEvent.keyDown(window, { key: "O", shiftKey: true, ctrlKey: true });
      expect(window.location.hash).toBe("#/new");
      expect(projectsRequests()).toHaveLength(0);
      expect(setSidebarStateSpy).not.toHaveBeenCalledWith(
        expect.objectContaining({ home_session_key: expect.any(String) }),
        expect.anything(),
      );
    });

    it("sends a stale Projects link back to chat when the capability is off", async () => {
      window.history.replaceState(null, "", "/#/projects");

      render(<App />);
      await waitFor(() => expect(connectSpy).toHaveBeenCalled());

      await waitFor(() => expect(window.location.hash).not.toBe("#/projects"));
      expect(screen.queryByTestId("projects-view")).not.toBeInTheDocument();
      expect(screen.getByLabelText("Message input")).toBeInTheDocument();
      expect(projectsRequests()).toHaveLength(0);
    });

    it.each([
      { board: true, superagent: false },
      { board: true, superagent: true },
      { board: false, superagent: true },
    ])("shows the owner page for Board=$board and SuperAgent=$superagent", async ({ board, superagent }) => {
      enableSuperAgent(superagent, board);
      stubDesktopMatchMedia();
      if (!superagent) window.history.replaceState(null, "", "/#/projects");
      render(<App />);
      const sidebar = within(await screen.findByRole("navigation", { name: "Sidebar navigation" }));
      const button = sidebar.getByRole("button", { name: board ? "Board" : "Projects" });
      expect(sidebar.queryByRole("button", { name: board ? "Projects" : "Board" })).toBeNull();
      if (superagent) fireEvent.click(button);
      const page = within(await screen.findByRole("region", { name: board ? "Board" : "Projects" }));
      expect(window.location.hash).toContain("#/projects");
      if (board) {
        fireEvent.click(page.getByRole("tab", { name: "Notes" }));
        expect(page.getByRole("tabpanel", { name: "Notes" })).toBeInTheDocument();
        fireEvent.click(page.getByRole("tab", { name: "Reminders" }));
        expect(page.getByRole("tabpanel", { name: "Reminders" })).toBeInTheDocument();
        if (superagent) fireEvent.click(page.getByRole("tab", { name: "Projects" }));
      }
      expect(Boolean(page.queryByRole("heading", { name: "Projects" }))).toBe(superagent);
      expect(Boolean(page.queryByRole("button", { name: "New project" }))).toBe(superagent);
    });

    it("omits the extra collapsed rail New chat control and connection badge when SuperAgent is enabled", async () => {
      enableSuperAgent();
      mockSessions = [existingChat];
      stubDesktopMatchMedia();

      const { container } = render(<App />);
      await waitFor(() => expect(connectSpy).toHaveBeenCalled());
      const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });

      const homeButton = within(sidebar).getByRole("button", { name: "Kohaku" });
      expect(homeButton).toHaveAttribute("aria-current", "page");
      expect(within(sidebar).getByRole("button", { name: "Projects" })).toBeInTheDocument();
      expect(within(sidebar).getByTestId("sidebar-new-manual-chat")).toHaveAttribute(
        "aria-keyshortcuts",
        "Meta+Shift+O Control+Shift+O",
      );
      expect(within(sidebar).queryByRole("status")).not.toBeInTheDocument();

      fireEvent.click(screen.getByRole("button", { name: "Collapse sidebar" }));
      const sidebarAside = container.querySelector('aside[data-testid="host-sidebar-flow"]') as HTMLElement;
      await waitFor(() => expect(sidebarAside.style.width).toBe("56px"));

      const rail = screen.getByRole("navigation", { name: "Sidebar navigation" });
      expect(within(rail).queryByTestId("sidebar-new-manual-chat")).not.toBeInTheDocument();
      expect(within(rail).queryByRole("button", { name: "New chat" })).not.toBeInTheDocument();
      expect(within(rail).queryByRole("status")).not.toBeInTheDocument();
      expect(within(rail).getByRole("button", { name: "Kohaku" })).toHaveAttribute("aria-current", "page");
      expect(within(rail).getByRole("button", { name: "Projects" })).toBeInTheDocument();
      const railSearch = within(rail).getByRole("button", { name: "Search" });
      expect(railSearch).toHaveClass("touch-target", "h-8", "w-9");
    });

    it("shows the Kohaku conversation only on the Kohaku button and can start a fresh one", async () => {
      enableSuperAgent();
      const homeChat = {
        ...existingChat,
        key: "websocket:home-1",
        chatId: "home-1",
        preview: "Kohaku planning thread",
      };
      mockSessions = [existingChat, homeChat];
      mockFetchRoutes({
        "/api/webui/sidebar-state": { home_session_key: homeChat.key },
      });

      render(<App />);
      await waitFor(() => expect(connectSpy).toHaveBeenCalled());
      act(() => {
        statusHandlers.forEach((handler) => handler("open"));
      });
      const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });

      await waitFor(() => expect(window.location.hash).toBe("#/chat/websocket%3Ahome-1"));
      expect(within(sidebar).getByRole("button", { name: "Kohaku" })).toHaveAttribute(
        "aria-current",
        "page",
      );
      expect(within(sidebar).getByText("Existing chat")).toBeInTheDocument();
      expect(within(sidebar).queryByText("Kohaku planning thread")).not.toBeInTheDocument();

      fireEvent.click(within(sidebar).getByTestId("sidebar-new-kohaku-conversation"));

      await waitFor(() => expect(setSidebarStateSpy).toHaveBeenCalledWith(
        expect.objectContaining({ home_session_key: null }),
        expect.any(String),
      ));
      expect(window.location.hash).not.toMatch(/^#\/chat\//);
      expect(within(sidebar).getByRole("button", { name: "Kohaku" })).toHaveAttribute(
        "aria-current",
        "page",
      );
      // The previous Kohaku conversation is now an ordinary chat.
      expect(await within(sidebar).findByText("Kohaku planning thread")).toBeInTheDocument();
      expect(within(sidebar).queryByTestId("sidebar-new-kohaku-conversation")).not.toBeInTheDocument();
    });

    const homeAccessScope = (accessMode: "restricted" | "full") => ({
      project_path: "/agent/home",
      project_name: "Agent home",
      access_mode: accessMode,
      restrict_to_workspace: accessMode === "restricted",
    });
    const homeAccessWorkspaces = {
      default_scope: homeAccessScope("restricted"),
      controls: {
        can_change_project: false,
        can_use_full_access: true,
        workspace_scope: "restricted",
        permission_v2: true,
      },
    };

    it("tries to turn on Full for a new Home conversation that asked for it", async () => {
      const user = (await import("@testing-library/user-event")).default.setup();
      enableSuperAgent();
      mockFetchRoutes({ "/api/workspaces": homeAccessWorkspaces });

      render(<App />);
      await waitFor(() => expect(connectSpy).toHaveBeenCalled());
      act(() => {
        statusHandlers.forEach((handler) => handler("open"));
      });
      await user.click(await screen.findByRole("button", { name: "Workspace access mode: Sandbox" }));
      await user.click(screen.getByRole("menuitem", { name: /Full access/ }));
      fireEvent.change(screen.getByLabelText("Message input"), { target: { value: "hi Home" } });
      fireEvent.click(screen.getByRole("button", { name: "Send message" }));

      // The mock client cannot grant Full, so the new chat is removed again.
      // Creation itself is always asked for in Sandbox.
      expect(await screen.findByRole("alert")).toHaveTextContent("Full access could not be turned on");
      expect(createChatSpy).toHaveBeenCalledWith(expect.objectContaining({ access_mode: "restricted" }));
      expect(deleteChatSpy).toHaveBeenCalled();
    });

    it("keeps a Full Home conversation in Full when its folder changes", async () => {
      enableSuperAgent();
      const homeChat = {
        ...existingChat,
        key: "websocket:home-1",
        chatId: "home-1",
        workspaceScope: {
          ...homeAccessScope("full"),
          project_path: "/projects/alpha",
          project_name: "alpha",
        },
      };
      mockSessions = [homeChat];
      mockFetchRoutes({
        "/api/workspaces": {
          ...homeAccessWorkspaces,
          controls: { ...homeAccessWorkspaces.controls, can_change_project: true },
        },
        "/api/webui/sidebar-state": { home_session_key: homeChat.key },
      });

      render(<App />);
      await waitFor(() => expect(connectSpy).toHaveBeenCalled());
      act(() => {
        statusHandlers.forEach((handler) => handler("open"));
      });
      fireEvent.click(await screen.findByRole("button", { name: "Clear project folder" }));

      await waitFor(() => expect(setWorkspaceScopeSpy).toHaveBeenCalledWith(
        "home-1",
        expect.objectContaining({ project_path: "/agent/home", access_mode: "full" }),
      ));
    });

    it("keeps Cmd/Ctrl+Shift+O as new chat when SuperAgent is enabled", async () => {
      enableSuperAgent();

      render(<App />);
      await waitFor(() => expect(connectSpy).toHaveBeenCalled());
      const sidebar = screen.getByRole("navigation", { name: "Sidebar navigation" });
      expect(within(sidebar).getByRole("button", { name: "Kohaku" })).toHaveAttribute("aria-current", "page");

      fireEvent.keyDown(window, { key: "O", shiftKey: true, metaKey: true });

      await waitFor(() => expect(window.location.hash).toBe("#/new"));
      expect(within(sidebar).getByRole("button", { name: "Kohaku" })).not.toHaveAttribute("aria-current");
      expect(projectsRequests().length).toBeGreaterThan(0);
    });
  });
});
