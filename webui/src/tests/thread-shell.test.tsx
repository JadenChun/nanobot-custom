import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { flushSync } from "react-dom";
import { StrictMode, type ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { preloadMarkdownText } from "@/components/MarkdownText";
import { ThreadCameraController } from "@/components/thread/thread-camera";
import { ThreadShell } from "@/components/thread/ThreadShell";
import i18n from "@/i18n";
import { FullAccessSetupError } from "@/lib/api";
import { CLI_APPS_CHANGED_EVENT } from "@/lib/cli-app-events";
import { handleAppBack } from "@/lib/back-stack";
import { installMobileRuntime, resetMobileRuntime, type MobileRuntime } from "@/lib/mobile-runtime";
import type {
  CanonicalRunSnapshot,
  QueuedAttemptBinding,
  QueuedAttemptOutcome,
  StreamError,
} from "@/lib/kohaku-client";
import { ClientProvider } from "@/providers/ClientProvider";
import type {
  CliAppsPayload,
  ConnectionStatus,
  DelegatedChildPayload,
  FolderAccessRequest,
  InboundEvent,
  SettingsPayload,
  StopExpectation,
  UIFileEdit,
  UIMessage,
  WorkspacePermissionProjection,
  WorkspaceScopePayload,
  WorkspacesPayload,
  BrowserViewFrameEvent,
  BrowserViewStateEvent,
} from "@/lib/types";
import {
  folderAccessActionResultFixture,
  folderAccessRequestFixture,
  folderAccessThreadFixture,
} from "@/tests/fixtures/folder-access-request";

const HERO_GREETING_PATTERN =
  /What should we work on\?|Where should we start\?|What are we building today\?|What should we tackle together\?/;

// A reply can contain individual animated word spans. Assert the same exact
// paragraph text, regardless of whether it is split across child elements.
function replyText(expected: string) {
  return (text: string, element: Element | null) => {
    if (!element?.closest(".markdown-content")) return text === expected;
    return element.matches("p") && element.textContent?.replace(/\s+/g, " ").trim() === expected;
  };
}

function makeClient() {
  const errorHandlers = new Set<(err: StreamError) => void>();
  const browserViewHandlers = new Set<(event: BrowserViewStateEvent | null) => void>();
  const browserViewFrameHandlers = new Set<(event: BrowserViewFrameEvent | null) => void>();
  const browserFrameSubs: Array<{ action: "subscribe" | "unsubscribe"; session: string }> = [];
  const statusHandlers = new Set<(status: ConnectionStatus) => void>();
  const chatHandlers = new Map<string, Set<(ev: import("@/lib/types").InboundEvent) => void>>();
  const runtimeModelHandlers = new Set<
    (modelName: string | null, modelPreset?: string | null) => void
  >();
  const sessionUpdateHandlers = new Set<(
    chatId: string,
    scope?: string,
    workspaceScope?: WorkspaceScopePayload,
    accessRequest?: FolderAccessRequest,
    permissions?: WorkspacePermissionProjection,
  ) => void>();
  const runStatusHandlers = new Set<(chatId: string, startedAt: number | null) => void>();
  const runStartedAtByChatId = new Map<string, number>();
  const runGenerationByChatId = new Map<string, number>();
  const latestRunTurnIdByChatId = new Map<string, string>();
  const completedTurnIdsByChatId = new Map<string, Set<string>>();
  const queuedAttemptObservations = new Map<string, {
    chatId: string;
    binding: QueuedAttemptBinding;
    outcome?: QueuedAttemptOutcome;
    promise: Promise<QueuedAttemptOutcome>;
    resolve: (outcome: QueuedAttemptOutcome) => void;
    consumed: boolean;
  }>();
  const goalStateByChatId = new Map<string, import("@/lib/types").GoalStateWsPayload>();
  let approvalDecisionIndex = 0;
  let status: ConnectionStatus = "open";
  const advanceRunGeneration = (chatId: string, turnId?: string) => {
    runGenerationByChatId.set(chatId, (runGenerationByChatId.get(chatId) ?? 0) + 1);
    if (turnId) latestRunTurnIdByChatId.set(chatId, turnId);
    else latestRunTurnIdByChatId.delete(chatId);
  };
  const sendMessage = vi.fn((
    chatId: string,
    _content: string,
    _media?: unknown,
    options?: { turnId?: string; startsNewRun?: boolean },
  ) => {
    if (options?.turnId && options.startsNewRun !== false) {
      advanceRunGeneration(chatId, options.turnId);
    }
  });
  const queuedAttemptKey = (chatId: string, binding: QueuedAttemptBinding) => (
    `${chatId}\u0000${binding.turnId}`
  );
  const sameQueuedBinding = (left: QueuedAttemptBinding, right: QueuedAttemptBinding) => (
    left.queueKey === right.queueKey
    && left.promptId === right.promptId
    && left.turnId === right.turnId
  );
  const recordQueuedOutcome = (
    chatId: string,
    turnId: string,
    outcome: QueuedAttemptOutcome,
  ) => {
    const observation = queuedAttemptObservations.get(`${chatId}\u0000${turnId}`);
    if (!observation || observation.outcome) return;
    observation.outcome = outcome;
    observation.resolve(outcome);
  };
  const canReconcileCanonicalCompletion = vi.fn((
    chatId: string,
    expectedRunGeneration: number,
    completedTurnIds: readonly string[],
    snapshot?: CanonicalRunSnapshot,
  ) => {
    const existingFences = completedTurnIdsByChatId.get(chatId);
    const prospectiveFences = new Set(completedTurnIds);
    const observedTurnIds = new Set(snapshot?.observedTurnIds ?? []);
    const isRepresented = (turnId: string) => (
      prospectiveFences.has(turnId)
      || existingFences?.has(turnId) === true
      || (
        snapshot?.hasPendingToolCalls === false
        && observedTurnIds.has(turnId)
      )
    );
    const currentGeneration = runGenerationByChatId.get(chatId) ?? 0;
    const latestTurnId = latestRunTurnIdByChatId.get(chatId);
    return (
      currentGeneration === expectedRunGeneration
      || (typeof latestTurnId === "string" && isRepresented(latestTurnId))
    );
  });
  const reconcileCanonicalCompletion = vi.fn((
    chatId: string,
    expectedRunGeneration: number,
    completedTurnIds: readonly string[],
    snapshot?: CanonicalRunSnapshot,
  ) => {
    if (!canReconcileCanonicalCompletion(
      chatId,
      expectedRunGeneration,
      completedTurnIds,
      snapshot,
    )) {
      return false;
    }
    const fences = completedTurnIdsByChatId.get(chatId) ?? new Set<string>();
    for (const turnId of completedTurnIds) fences.add(turnId);
    completedTurnIdsByChatId.set(chatId, fences);
    runStartedAtByChatId.delete(chatId);
    return true;
  });
  return {
    get status() {
      return status;
    },
    defaultChatId: null as string | null,
    onStatus: (handler: (nextStatus: ConnectionStatus) => void) => {
      statusHandlers.add(handler);
      handler(status);
      return () => {
        statusHandlers.delete(handler);
      };
    },
    onComputerUse: () => () => {},
    subscribeComputerUse: () => () => {},
    onBrowserViews: (handler: (event: BrowserViewStateEvent | null) => void) => {
      browserViewHandlers.add(handler);
      return () => {
        browserViewHandlers.delete(handler);
      };
    },
    subscribeBrowserViews: () => () => {},
    emitBrowserViews: (event: BrowserViewStateEvent) => {
      for (const handler of browserViewHandlers) handler(event);
    },
    onBrowserViewFrame: (handler: (event: BrowserViewFrameEvent | null) => void) => {
      browserViewFrameHandlers.add(handler);
      return () => {
        browserViewFrameHandlers.delete(handler);
      };
    },
    subscribeBrowserViewFrames: (session: string) => {
      browserFrameSubs.push({ action: "subscribe", session });
      return () => {
        browserFrameSubs.push({ action: "unsubscribe", session });
      };
    },
    emitBrowserViewFrame: (event: BrowserViewFrameEvent | null) => {
      for (const handler of browserViewFrameHandlers) handler(event);
    },
    browserFrameSubs,
    closeBrowserView: vi.fn(),
    takeBrowserControl: vi.fn(),
    onRunStatus: (handler: (chatId: string, startedAt: number | null) => void) => {
      runStatusHandlers.add(handler);
      for (const [chatId, startedAt] of runStartedAtByChatId) handler(chatId, startedAt);
      return () => {
        runStatusHandlers.delete(handler);
      };
    },
    onRuntimeModelUpdate: (
      handler: (modelName: string | null, modelPreset?: string | null) => void,
    ) => {
      runtimeModelHandlers.add(handler);
      return () => {
        runtimeModelHandlers.delete(handler);
      };
    },
    getRunStartedAt: (chatId: string) => runStartedAtByChatId.get(chatId) ?? null,
    getRunTurnId: (chatId: string) => latestRunTurnIdByChatId.get(chatId) ?? null,
    finishRunLocally: vi.fn((chatId: string) => {
      runStartedAtByChatId.delete(chatId);
      latestRunTurnIdByChatId.delete(chatId);
    }),
    hasUnsettledRun: () => false,
    hasUnknownMessageSend: () => false,
    getRunGeneration: (chatId: string) => runGenerationByChatId.get(chatId) ?? 0,
    canReconcileCanonicalCompletion,
    reconcileCanonicalCompletion,
    getGoalState: (chatId: string) => goalStateByChatId.get(chatId),
    onChat: (chatId: string, handler: (ev: import("@/lib/types").InboundEvent) => void) => {
      let handlers = chatHandlers.get(chatId);
      if (!handlers) {
        handlers = new Set();
        chatHandlers.set(chatId, handlers);
      }
      handlers.add(handler);
      return () => {
        handlers?.delete(handler);
      };
    },
    onDelegatedChildStream: vi.fn(() => () => {}),
    onError: (handler: (err: StreamError) => void) => {
      errorHandlers.add(handler);
      return () => {
        errorHandlers.delete(handler);
      };
    },
    onSessionUpdate: (handler: (
      chatId: string,
      scope?: string,
      workspaceScope?: WorkspaceScopePayload,
      accessRequest?: FolderAccessRequest,
    ) => void) => {
      sessionUpdateHandlers.add(handler);
      return () => {
        sessionUpdateHandlers.delete(handler);
      };
    },
    _emitError(err: StreamError) {
      for (const h of errorHandlers) h(err);
    },
    _emitStatus(nextStatus: ConnectionStatus) {
      status = nextStatus;
      for (const h of statusHandlers) h(status);
    },
    _emitChat(chatId: string, ev: import("@/lib/types").InboundEvent) {
      const turnId = "turn_id" in ev && typeof ev.turn_id === "string" ? ev.turn_id : null;
      const completed = turnId !== null
        && completedTurnIdsByChatId.get(chatId)?.has(turnId) === true;
      if (turnId) {
        if (ev.event === "message_admitted") {
          recordQueuedOutcome(chatId, turnId, { kind: "admitted" });
        } else if (
          ev.event === "goal_status"
          && ev.status === "running"
          && typeof ev.started_at === "number"
          && !completed
        ) {
          recordQueuedOutcome(chatId, turnId, { kind: "admitted" });
        } else if (
          ev.event === "error"
          && ev.detail === "not_admitted"
          && typeof ev.reason === "string"
          && ev.reason.trim()
        ) {
          recordQueuedOutcome(chatId, turnId, {
            kind: "not_admitted",
            reason: ev.reason.trim(),
          });
        }
      }
      if (completed && ev.event !== "message_admitted" && ev.event !== "error") return;
      if (
        ev.event === "goal_status"
        && ev.status === "running"
        && typeof ev.started_at === "number"
      ) {
        advanceRunGeneration(chatId, ev.turn_id);
        runStartedAtByChatId.set(chatId, ev.started_at);
        for (const h of runStatusHandlers) h(chatId, ev.started_at);
      } else if (
        (ev.event === "goal_status" && ev.status === "idle")
        || ev.event === "turn_end"
      ) {
        runStartedAtByChatId.delete(chatId);
        for (const h of runStatusHandlers) h(chatId, null);
      }
      if (ev.event === "goal_state") {
        goalStateByChatId.set(chatId, ev.goal_state);
      }
      for (const h of chatHandlers.get(chatId) ?? []) h(ev);
    },
    _emitRuntimeModelUpdate(modelName: string | null, modelPreset?: string | null) {
      for (const h of runtimeModelHandlers) h(modelName, modelPreset);
    },
    _emitSessionUpdate(
      chatId: string,
      scope?: string,
      workspaceScope?: WorkspaceScopePayload,
      accessRequest?: FolderAccessRequest,
      permissions?: WorkspacePermissionProjection,
    ) {
      for (const h of sessionUpdateHandlers) h(chatId, scope, workspaceScope, accessRequest, permissions);
    },
    requestMutation: vi.fn(async <T,>(action: string, payload?: unknown): Promise<T> => {
      void action;
      void payload;
      return {} as T;
    }),
    prepareQueuedAttempt: vi.fn((chatId: string, binding: QueuedAttemptBinding) => {
      if (
        !chatId
        || (binding.queueKey !== null && binding.queueKey !== chatId)
        || !binding.promptId.trim()
        || !binding.turnId.trim()
      ) return false;
      const key = queuedAttemptKey(chatId, binding);
      if (queuedAttemptObservations.has(key)) return false;
      let resolve!: (outcome: QueuedAttemptOutcome) => void;
      const promise = new Promise<QueuedAttemptOutcome>((resolvePromise) => {
        resolve = resolvePromise;
      });
      queuedAttemptObservations.set(key, {
        chatId,
        binding: { ...binding },
        promise,
        resolve,
        consumed: false,
      });
      return true;
    }),
    waitForQueuedAttempt: vi.fn((chatId: string, binding: QueuedAttemptBinding) => {
      if (binding.queueKey !== null && binding.queueKey !== chatId) return null;
      const observation = queuedAttemptObservations.get(queuedAttemptKey(chatId, binding));
      if (
        !observation
        || observation.consumed
        || !sameQueuedBinding(observation.binding, binding)
      ) return null;
      return observation.promise;
    }),
    consumeQueuedAttempt: vi.fn((chatId: string, binding: QueuedAttemptBinding) => {
      const key = queuedAttemptKey(chatId, binding);
      const observation = queuedAttemptObservations.get(key);
      if (
        !observation
        || observation.chatId !== chatId
        || observation.consumed
        || !observation.outcome
        || !sameQueuedBinding(observation.binding, binding)
      ) return false;
      observation.consumed = true;
      queuedAttemptObservations.delete(key);
      return true;
    }),
    sendMessage,
    sendSystemCommand: vi.fn().mockResolvedValue(undefined),
    sendApprovalDecision: vi.fn(() => `approval-decision-${++approvalDecisionIndex}`),
    newChat: vi.fn(),
    forkChat: vi.fn(),
    attach: vi.fn(),
    connect: vi.fn(),
    close: vi.fn(),
    updateUrl: vi.fn(),
  };
}

function wrap(
  client: ReturnType<typeof makeClient>,
  children: ReactNode,
  modelName?: string | null,
  token = "tok",
) {
  return (
    <ClientProvider
      client={client as unknown as import("@/lib/kohaku-client").KohakuClient}
      token={token}
      modelName={modelName ?? null}
    >
      {children}
    </ClientProvider>
  );
}

function expectSendMessageWithTurn(
  client: ReturnType<typeof makeClient>,
  chatId: string,
  content: string,
  options: unknown = undefined,
) {
  expect(client.sendMessage).toHaveBeenCalledWith(
    chatId,
    content,
    options,
    expect.objectContaining({ turnId: expect.any(String) }),
  );
}

function session(chatId: string, modelPreset?: string | null) {
  return {
    key: `websocket:${chatId}`,
    channel: "websocket" as const,
    chatId,
    createdAt: null,
    updatedAt: null,
    preview: "",
    modelPreset,
  };
}

function transcriptFromSimpleMessages(
  rows: Array<{ role: "user" | "assistant"; content: string; turnId?: string }>,
): { schemaVersion: number; messages: UIMessage[]; active_turn_id: null; has_pending_tool_calls: boolean } {
  return {
    schemaVersion: 3,
    active_turn_id: null,
    has_pending_tool_calls: false,
    messages: rows.map((m, i) => ({
      id: `m-${i}`,
      role: m.role,
      content: m.content,
      ...(m.turnId ? { turnId: m.turnId } : {}),
      createdAt: 1000 + i,
    })),
  };
}

/**
 * A minimal delegated-child row.
 *
 * The client only asks for delegated children when the rendered page actually
 * contains one, so a test that exercises child loading must include a row.
 */
function delegatedChildRow(
  parentKey: string,
  childId: string,
  label: string,
): UIMessage {
  return {
    id: `delegated-child-${childId}`,
    role: "assistant",
    kind: "delegated_child",
    content: "",
    createdAt: 1000,
    delegatedChild: {
      history_kind: "row",
      parent_session_key: parentKey,
      root_key: parentKey,
      child_session_key: `delegated:${childId}`,
      child_id: childId,
      profile: "worker",
      state: "completed",
      outcome: "completed",
      task_label: label,
      task_label_truncated: false,
      result_summary: null,
      result_summary_truncated: false,
      runtime_generation: null,
      parent_run_id: null,
      child_run_id: null,
      parent_store_identity: null,
      parent_incarnation: null,
      parent_generation: null,
      root_store_identity: null,
      root_incarnation: null,
      root_generation: null,
      child_store_identity: null,
      child_incarnation: null,
      child_generation: null,
      run_sequence: null,
      state_sequence: null,
      control_epoch: null,
      holds_capacity: false,
      can_stop: false,
      owned_work: false,
      pending_approval_id: null,
      blocked_run_id: null,
      result_disposition: null,
    } as never,
  };
}

function httpJson(body: unknown) {
  return {
    ok: true,
    status: 200,
    json: async () => body,
  };
}

function managedRecoveryWorkspaces(): WorkspacesPayload {
  return {
    schema_version: 2,
    default_access_mode: "restricted",
    default_scope: folderAccessActionResultFixture.workspace_scope,
    managed_access: true,
    management: { grants_revision: 12, grants: [], repositories: [] },
    controls: {
      can_change_project: true,
      can_use_full_access: false,
      can_manage_folders: true,
      can_manage_catalog: true,
      can_discover_repositories: true,
    },
  };
}

function onceRecoveryFixtures(path = "/projects/freelance", runtimeId = "a".repeat(32)) {
  const initialScope = folderAccessThreadFixture.workspace_scope!;
  const initialPermissions: WorkspacePermissionProjection = {
    version: 1,
    runtime_id: runtimeId,
    revision: 1,
    mode: "restricted",
    state: "active",
    can_enable_full: true,
    full_access_unavailable_reason: null,
    task_access: null,
    retirement: null,
  };
  const selectedAccess = {
    policy: "managed" as const,
    source: "task" as const,
    grant_root: path,
    exists: true,
    read: true,
    write: false,
    boundary: "folder" as const,
    commands: { requested: false, available: false, backend: "none" as const, reason: "not_granted" as const },
  };
  const readyRequest: FolderAccessRequest = {
    ...folderAccessRequestFixture,
    revision: 2,
    status: "ready",
    selected_path: path,
    selected_access: selectedAccess,
    can_continue: true,
    selected_duration: "once",
    task_access_state: "active",
  };
  const readyScope: WorkspaceScopePayload = {
    ...initialScope,
    project_path: path,
    project_name: "freelance",
    access_mode: "restricted",
    effective_access: selectedAccess,
  };
  const readyPermissions: WorkspacePermissionProjection = {
    ...initialPermissions,
    revision: 2,
    task_access: {
      task_turn_id: folderAccessRequestFixture.task.turn_id,
      state: "active",
      folders: [{ path, file_access: "read_only", commands: false }],
    },
  };
  const onceResult = {
    workspace_access_request: readyRequest,
    workspace_scope: readyScope,
    workspace_permissions: readyPermissions,
    once_receipt: {
      version: 1 as const,
      duration: "once" as const,
      runtime_id: runtimeId,
      permission_revision: 2,
      access_request_id: folderAccessRequestFixture.access_request_id,
      request_revision: 2,
      task_turn_id: folderAccessRequestFixture.task.turn_id,
      submitted_path: path,
      canonical_path: path,
      file_access: "read_only" as const,
      commands: false,
    },
  };
  return { initialScope, initialPermissions, readyRequest, readyScope, readyPermissions, onceResult };
}

function legacyRecoveryWorkspaces(): WorkspacesPayload {
  const defaultScope: WorkspaceScopePayload = {
    project_path: "/agent/home",
    project_name: "Agent home",
    access_mode: "restricted",
    restrict_to_workspace: true,
    effective_access: {
      policy: "legacy",
      source: "agent_home",
      grant_root: "/agent/home",
      exists: true,
      read: true,
      write: true,
      boundary: "folder",
      commands: { requested: false, available: true, backend: "native", reason: null },
    },
  };
  return {
    schema_version: 2,
    default_access_mode: "default",
    default_scope: defaultScope,
    managed_access: false,
    management: { grants_revision: 0, grants: [], repositories: [] },
    controls: {
      can_change_project: true,
      can_use_full_access: true,
      can_manage_folders: true,
      can_manage_catalog: true,
      can_discover_repositories: true,
    },
  };
}

function freelanceGrantAcknowledgement(grantsRevision = 13) {
  return {
    management: {
      grants_revision: grantsRevision,
      grants: [{
        path: "/projects/freelance",
        file_access: "read_only" as const,
        commands: false,
        exists: true,
        effective_access: folderAccessActionResultFixture.workspace_access_request.selected_access!,
      }],
      repositories: [],
    },
    grant_receipt: {
      submitted_path: "/projects/freelance",
      canonical_path: "/projects/freelance",
      file_access: "read_only" as const,
      commands: false,
      grants_revision: grantsRevision,
    },
  };
}

function setDocumentVisibility(value: DocumentVisibilityState): void {
  Object.defineProperty(document, "visibilityState", {
    configurable: true,
    value,
  });
  document.dispatchEvent(new Event("visibilitychange"));
}

function restoreDocumentVisibility(
  descriptor: PropertyDescriptor | undefined,
): void {
  if (descriptor) {
    Object.defineProperty(document, "visibilityState", descriptor);
  } else {
    delete (document as Document & {
      visibilityState?: DocumentVisibilityState;
    }).visibilityState;
  }
}

interface ThreadResizeObserverInstance {
  elements: Element[];
  callback: ResizeObserverCallback;
}

function stubThreadResizeObserver() {
  const original = globalThis.ResizeObserver;
  const observers: ThreadResizeObserverInstance[] = [];
  class MockResizeObserver {
    elements: Element[] = [];
    callback: ResizeObserverCallback;

    constructor(callback: ResizeObserverCallback) {
      this.callback = callback;
      observers.push(this);
    }

    observe(element: Element) {
      this.elements.push(element);
    }

    disconnect() {}
  }
  vi.stubGlobal("ResizeObserver", MockResizeObserver);
  return {
    observers,
    restore: () => vi.stubGlobal("ResizeObserver", original),
  };
}

function modelSettings(model: string, provider: string): SettingsPayload {
  return {
    agent: {
      model,
      provider,
      resolved_provider: provider,
      has_api_key: true,
      model_preset: "default",
      max_tokens: 4096,
      context_window_tokens: 65536,
      temperature: 0.7,
      reasoning_effort: null,
      timezone: "UTC",
      tool_hint_max_length: 40,
    },
    model_presets: [{
      name: "default",
      label: "Default",
      active: true,
      is_default: true,
      model,
      provider,
      max_tokens: 4096,
      context_window_tokens: 65536,
      temperature: 0.7,
      reasoning_effort: null,
    }],
    model_call_order: [],
    model_call_order_editable: false,
    providers: [
      { name: "deepseek", label: "DeepSeek", configured: true },
      { name: "openai_codex", label: "OpenAI Codex", configured: true },
    ],
    web_search: {
      provider: "duckduckgo",
      api_key_hint: null,
      base_url: null,
      max_results: 5,
      timeout: 30,
      providers: [],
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

function settingsWithFastPreset(): SettingsPayload {
  const settings = modelSettings("deepseek-v4-pro", "deepseek");
  settings.model_presets.push({
    ...settings.model_presets[0]!,
    name: "fast",
    label: "Fast",
    active: false,
    is_default: false,
    model: "openai-codex/gpt-5.5",
    provider: "openai_codex",
  });
  return settings;
}

describe("ThreadShell", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 404,
        json: async () => ({}),
      }),
    );
  });

  it("paints saved text while controls are pending and withdraws it only when read access is refused", async () => {
    const client = makeClient();
    const chatId = "separate-controls";
    const key = `websocket:${chatId}`;
    let releaseControls!: () => void;
    const controls = new Promise<Response>((resolve) => {
      releaseControls = () => resolve(new Response("", { status: 503 }));
    });
    let readFailure: "offline" | "refused" | null = null;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), "https://example.test");
      if (!url.pathname.endsWith("/webui-thread")) return new Response(null, { status: 404 });
      if (url.searchParams.get("view") === "controls") return controls;
      if (readFailure === "offline") throw new TypeError("offline");
      if (readFailure === "refused") return new Response(null, { status: 403 });
      return Response.json({
        view: "history",
        sessionKey: key,
        schemaVersion: 3,
        active_turn_id: "running-turn",
        has_pending_tool_calls: true,
        messages: [{ id: "saved", role: "assistant", content: "Saved before the run", createdAt: 1 }],
      });
    });
    vi.stubGlobal("fetch", fetchMock);
    const showThread = (resolved: boolean) => wrap(client, <ThreadShell
      session={resolved ? session(chatId) : null}
      routeSessionKey={key}
      openingConversation={!resolved}
      title="Separate controls"
      onToggleSidebar={() => {}}
    />);
    const { rerender } = render(showThread(false));

    expect(await screen.findByText(replyText("Saved before the run"))).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining("/webui-thread?view=controls"),
      expect.anything(),
    );
    rerender(showThread(true));
    act(() => client._emitChat(chatId, {
      event: "goal_status",
      chat_id: chatId,
      status: "running",
      started_at: 1_700_000_000,
      turn_id: "running-turn",
    }));
    const stopButton = await screen.findByRole("button", { name: "Stop response" });
    expect(stopButton).toBeDisabled();
    await act(async () => releaseControls());
    expect(screen.getByText(replyText("Saved before the run"))).toBeInTheDocument();
    expect(stopButton).toBeDisabled();
    expect(client.finishRunLocally).not.toHaveBeenCalled();

    readFailure = "offline";
    await act(async () => { client._emitSessionUpdate(chatId, "thread"); });
    expect(screen.getByText(replyText("Saved before the run"))).toBeInTheDocument();

    readFailure = "refused";
    act(() => client._emitSessionUpdate(chatId, "thread"));
    await waitFor(() => expect(screen.queryByText(replyText("Saved before the run"))).toBeNull());
  });

  it("does not enable legacy Stop after authenticated history reports stop_target null", async () => {
    const client = makeClient();
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      if (String(input).includes("/api/sessions/websocket%3Amodern-null-stop/webui-thread")) {
        return Promise.resolve(httpJson({
          schemaVersion: 3,
          stop_target: null,
          messages: [],
        }));
      }
      return Promise.resolve({ ok: false, status: 404, json: async () => ({}) });
    }));

    render(wrap(client, <ThreadShell
      session={session("modern-null-stop")}
      title="Modern Stop target"
      onToggleSidebar={() => {}}
    />));

    expect(await screen.findByRole("textbox", { name: "Message input" })).toBeEnabled();
    act(() => client._emitChat("modern-null-stop", {
      event: "goal_status",
      chat_id: "modern-null-stop",
      status: "running",
      started_at: 1_700_000_000,
      turn_id: "modern-turn",
    }));

    const stopButton = await screen.findByRole("button", { name: "Stop response" });
    expect(stopButton).toBeDisabled();
    expect(client.sendMessage).not.toHaveBeenCalled();
    expect(client.finishRunLocally).not.toHaveBeenCalled();
  });

  it("shows plan progress from goal_state snapshots and clears it when a snapshot has no plan", async () => {
    const client = makeClient();
    vi.stubGlobal("fetch", vi.fn(() =>
      Promise.resolve({ ok: false, status: 404, json: async () => ({}) }),
    ));

    render(wrap(client, <ThreadShell
      session={session("goal-plan")}
      title="Goal plan"
      onToggleSidebar={() => {}}
    />));
    await screen.findByRole("textbox", { name: "Message input" });

    act(() => client._emitChat("goal-plan", {
      event: "goal_state",
      chat_id: "goal-plan",
      goal_state: {
        active: true,
        ui_summary: "Fixing parser",
        plan: [
          { step: "Read the failing test", status: "completed" },
          { step: "Patch the parser", status: "in_progress" },
          { step: "Run the suite", status: "pending" },
          { step: "Mystery", status: "done" },
        ],
        plan_progress: { completed: 1, total: 3 },
      } as unknown as import("@/lib/types").GoalStateWsPayload,
    }));
    expect(await screen.findByText("1/3")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Show full goal" }));
    const list = await screen.findByRole("list", { name: "Plan checklist" });
    expect(within(list).getAllByRole("listitem")).toHaveLength(3);

    act(() => client._emitChat("goal-plan", {
      event: "goal_state",
      chat_id: "goal-plan",
      goal_state: { active: true, ui_summary: "Fixing parser" },
    }));
    await waitFor(() => expect(screen.queryByText("1/3")).toBeNull());
    expect(screen.queryByRole("list", { name: "Plan checklist" })).toBeNull();
  });

  it("keeps settled child activity visible without a Stop notice after canonical refresh", async () => {
    const client = makeClient();
    const chatId = "gui-null-notice";
    const parentKey = `websocket:${chatId}`;
    const root = {
      store_identity: "root-store",
      session_key: parentKey,
      incarnation: "root-incarnation",
      generation: 0,
    };
    const child = {
      history_kind: "canonical" as const,
      parent_session_key: parentKey,
      child_session_key: "delegated:child-gui",
      child_id: "child-gui",
      profile: "delegated",
      state: "active",
      task_label: "Inspect GUI child",
      task_label_truncated: false,
      result_summary: null,
      result_summary_truncated: false,
      outcome: null,
      runtime_generation: 0,
      turn_id: null,
      parent_run_id: "parent-run",
      child_run_id: "child-run",
      parent_store_identity: root.store_identity,
      parent_incarnation: root.incarnation,
      parent_generation: root.generation,
      root_key: parentKey,
      root_store_identity: root.store_identity,
      root_incarnation: root.incarnation,
      root_generation: root.generation,
      child_store_identity: "child-store",
      child_incarnation: "child-incarnation",
      child_generation: 0,
      run_sequence: 1,
      state_sequence: 1,
      control_epoch: 1,
      holds_capacity: true,
      can_stop: true,
      owned_work: true,
      pending_approval_id: null,
      blocked_run_id: null,
      result_disposition: "pending",
    } satisfies DelegatedChildPayload;
    const stoppedChild = {
      ...child,
      state: "stopped",
      outcome: "stopped",
      state_sequence: 2,
      holds_capacity: false,
      can_stop: false,
      owned_work: false,
      result_disposition: "cancelled",
    } satisfies DelegatedChildPayload;
    const stopTarget: StopExpectation = {
      version: 1,
      source: root,
      control_epoch: 1,
      active_root_present: false,
      active_turn_id: null,
      active_root_run_ids: [],
      children: [{
        child_id: child.child_id,
        source: {
          store_identity: child.child_store_identity!,
          session_key: child.child_session_key,
          incarnation: child.child_incarnation!,
          generation: child.child_generation!,
        },
        child_run_id: child.child_run_id!,
        run_sequence: child.run_sequence!,
        control_epoch: child.control_epoch!,
      }],
      pending_work_digest: "b".repeat(64),
    };
    const childMessage = (delegatedChild: DelegatedChildPayload): UIMessage => ({
      id: `delegated-child-${delegatedChild.child_id}`,
      role: "assistant",
      kind: "delegated_child",
      content: "",
      createdAt: 1_700_000_000_000,
      delegatedChild,
    });
    const terminalEvent: Extract<InboundEvent, { event: "delegated_child" }> = {
      event: "delegated_child",
      chat_id: chatId,
      ...stoppedChild,
    };
    let threadRequests = 0;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes(`/api/sessions/${encodeURIComponent(parentKey)}/webui-thread`)) {
        threadRequests += 1;
        return Promise.resolve(httpJson({
          schemaVersion: 3,
          stop_target: threadRequests === 1 ? stopTarget : null,
          messages: [childMessage(threadRequests === 1 ? child : stoppedChild)],
        }));
      }
      if (url.includes(`/api/sessions/${encodeURIComponent(parentKey)}/delegated-children`)) {
        return Promise.resolve({ ok: false, status: 404, json: async () => ({}) });
      }
      return Promise.resolve({ ok: false, status: 404, json: async () => ({}) });
    }));

    render(wrap(client, <ThreadShell
      session={session(chatId)}
      title="GUI null recovery"
      onToggleSidebar={() => {}}
    />));

    expect(await screen.findByLabelText("Inspect GUI child")).toBeInTheDocument();
    expect(await screen.findByText("Working")).toBeInTheDocument();
    const stopButton = await screen.findByRole("button", { name: "Stop response" });
    expect(stopButton).toBeEnabled();
    fireEvent.click(stopButton);
    expect(client.sendMessage).toHaveBeenCalledTimes(1);
    expect(client.sendMessage).toHaveBeenLastCalledWith(
      chatId,
      "/stop",
      undefined,
      { stopExpectation: stopTarget },
    );

    act(() => {
      client._emitChat(chatId, terminalEvent);
      client._emitChat(chatId, {
        event: "stop_target",
        chat_id: chatId,
        stop_target: null,
      });
    });

    await waitFor(() => expect(threadRequests).toBeGreaterThan(1));
    expect(await screen.findByText("Stopped")).toBeInTheDocument();
    expect(screen.queryByText(
      "Stop is unavailable until the current owned-work identity can be verified.",
    )).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(client.sendMessage).toHaveBeenCalledTimes(1);
  });

  it("keeps both exact child approvals actionable while the parent is streaming", async () => {
    const client = makeClient();
    const parentKey = "websocket:approval-parent";
    const children = [
      { id: "child-a", label: "Inspect red", approvalId: "a".repeat(32), generation: 3 },
      { id: "child-b", label: "Inspect blue", approvalId: "b".repeat(32), generation: 5 },
      { id: "child-c", label: "Inspect green", approvalId: "c".repeat(32), generation: 7 },
      { id: "child-d", label: "Inspect amber", approvalId: "e".repeat(32), generation: 8 },
    ];
    const source = {
      store_identity: "root-store",
      session_key: parentKey,
      incarnation: "root-incarnation",
      generation: 0,
    };
    const stopTarget = {
      version: 1 as const,
      source,
      control_epoch: 2,
      active_root_present: false,
      active_turn_id: null,
      active_root_run_ids: [],
      children: children.map((child) => ({
        child_id: child.id,
        source: {
          store_identity: `store-${child.id}`,
          session_key: `delegated:${child.id}`,
          incarnation: `incarnation-${child.id}`,
          generation: child.generation,
        },
        child_run_id: `run-${child.id}`,
        run_sequence: 1,
        control_epoch: 2,
      })),
      pending_work_digest: "c".repeat(64),
    };
    const makeChild = (child: (typeof children)[number]) => ({
      event: "delegated_child" as const,
      chat_id: "approval-parent",
      parent_session_key: parentKey,
      child_session_key: `delegated:${child.id}`,
      child_id: child.id,
      profile: "delegated",
      state: "waiting_approval",
      task_label: child.label,
      task_label_truncated: false,
      result_summary: null,
      result_summary_truncated: false,
      outcome: null,
      runtime_generation: 0,
      turn_id: null,
      parent_run_id: "parent-run",
      child_run_id: `run-${child.id}`,
      parent_store_identity: source.store_identity,
      parent_incarnation: source.incarnation,
      parent_generation: source.generation,
      root_key: parentKey,
      root_store_identity: source.store_identity,
      root_incarnation: source.incarnation,
      root_generation: source.generation,
      child_store_identity: `store-${child.id}`,
      child_incarnation: `incarnation-${child.id}`,
      child_generation: child.generation,
      run_sequence: 1,
      state_sequence: 1,
      control_epoch: 2,
      holds_capacity: true,
      can_stop: true,
      owned_work: true,
      pending_approval_id: child.approvalId,
      blocked_run_id: `run-${child.id}`,
      result_disposition: null,
    });
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      const child = children.find((candidate) => (
        url.includes(encodeURIComponent(`delegated:${candidate.id}`))
      ));
      if (child && url.includes("/webui-thread")) {
        return Promise.resolve(httpJson({
          schemaVersion: 3,
          read_only: true,
          history_kind: "canonical",
          parent_session_key: parentKey,
          root_key: parentKey,
          source: {
            store_identity: `store-${child.id}`,
            session_key: `delegated:${child.id}`,
            incarnation: `incarnation-${child.id}`,
            generation: child.generation,
          },
          page: { before_cursor: null, has_more_before: false, loaded_message_count: 1 },
          messages: [{
            id: `approval-${child.id}`,
            role: "assistant",
            content: `I'm about to take a risky action and want your approval first. Planned action: write /tmp/${child.id}. Approval ID: ${child.approvalId}. Reply with the approval control to continue or deny.`,
            createdAt: 10,
            turnId: `turn-${child.id}`,
          }],
        }));
      }
      return Promise.resolve({ ok: false, status: 404, json: async () => ({}) });
    }));

    render(wrap(client, <ThreadShell
      session={session("approval-parent")}
      title="Approval parent"
      onToggleSidebar={() => {}}
    />));

    act(() => client._emitChat("approval-parent", {
      event: "goal_status",
      chat_id: "approval-parent",
      status: "running",
      started_at: 1_700_000_000,
    }));
    act(() => client._emitChat("approval-parent", {
      event: "stop_target",
      chat_id: "approval-parent",
      stop_target: stopTarget,
    }));
    for (const child of children) {
      act(() => client._emitChat("approval-parent", makeChild(child)));
    }

    await screen.findByLabelText("Approval for Inspect red");
    await screen.findByLabelText("Approval for Inspect blue");
    await screen.findByLabelText("Approval for Inspect green");
    await screen.findByLabelText("Approval for Inspect amber");
    await waitFor(() => {
      expect(within(screen.getByLabelText("Approval for Inspect red"))
        .getByRole("button", { name: "Approve and continue" })).toBeEnabled();
      expect(within(screen.getByLabelText("Approval for Inspect blue"))
        .getByRole("button", { name: "Approve and continue" })).toBeEnabled();
      expect(within(screen.getByLabelText("Approval for Inspect green"))
        .getByRole("button", { name: "Approve and continue" })).toBeEnabled();
      expect(within(screen.getByLabelText("Approval for Inspect amber"))
        .getByRole("button", { name: "Approve and continue" })).toBeEnabled();
    });

    fireEvent.click(within(screen.getByLabelText("Approval for Inspect red"))
      .getByRole("button", { name: "Approve and continue" }));
    fireEvent.click(within(screen.getByLabelText("Approval for Inspect blue"))
      .getByRole("button", { name: "Cancel" }));
    fireEvent.click(within(screen.getByLabelText("Approval for Inspect green"))
      .getByRole("button", { name: "Approve and continue" }));

    expect(client.sendApprovalDecision).toHaveBeenNthCalledWith(
      1,
      "approval-parent",
      children[0]!.approvalId,
      "approve",
      {
        sessionKey: "delegated:child-a",
        sessionIncarnation: "incarnation-child-a",
        runId: "run-child-a",
        generation: 3,
      },
    );
    expect(client.sendApprovalDecision).toHaveBeenNthCalledWith(
      2,
      "approval-parent",
      children[1]!.approvalId,
      "deny",
      {
        sessionKey: "delegated:child-b",
        sessionIncarnation: "incarnation-child-b",
        runId: "run-child-b",
        generation: 5,
      },
    );
    expect(client.sendApprovalDecision).toHaveBeenNthCalledWith(
      3,
      "approval-parent",
      children[2]!.approvalId,
      "approve",
      {
        sessionKey: "delegated:child-c",
        sessionIncarnation: "incarnation-child-c",
        runId: "run-child-c",
        generation: 7,
      },
    );

    act(() => client._emitChat("approval-parent", {
      event: "message_admitted",
      chat_id: "approval-parent",
      turn_id: "approval-decision-1",
      starts_turn: false,
    }));
    expect(within(screen.getByLabelText("Approval for Inspect red"))
      .getByRole("button", { name: "Approve and continue" })).toBeDisabled();

    act(() => client._emitChat("approval-parent", {
      event: "error",
      chat_id: "approval-parent",
      turn_id: "approval-decision-2",
      detail: "not_admitted",
      reason: "invalid_approval_decision",
    }));
    expect(await screen.findByText(
      "The approval decision was refused. Refresh the parent chat before deciding again.",
    )).toBeInTheDocument();
    expect(within(screen.getByLabelText("Approval for Inspect blue"))
      .getByRole("button", { name: "Approve and continue" })).toBeDisabled();

    act(() => client._emitStatus("reconnecting"));
    expect(await screen.findAllByText(
      "Approval outcome is unknown after disconnect. Refresh status before deciding again.",
    )).toHaveLength(2);
    act(() => client._emitStatus("open"));

    act(() => client._emitChat("approval-parent", {
      event: "turn_end",
      chat_id: "approval-parent",
      turn_id: "parent-turn",
    }));
    await waitFor(() => {
      expect(screen.getByRole("textbox", { name: "Message input" })).toBeEnabled();
      expect(screen.getByRole("button", { name: "Stop response" })).toBeEnabled();
    });
    fireEvent.click(screen.getByRole("button", { name: "Stop response" }));
    expect(client.sendMessage).toHaveBeenLastCalledWith(
      "approval-parent",
      "/stop",
      undefined,
      { stopExpectation: stopTarget },
    );
    expect(screen.getByRole("button", { name: "Stopping" })).toBeDisabled();
    expect(screen.getByLabelText("Approval for Inspect red")).toBeInTheDocument();
    expect(screen.getByLabelText("Approval for Inspect blue")).toBeInTheDocument();
    expect(screen.getByLabelText("Approval for Inspect green")).toBeInTheDocument();

    const staleAmberDecision = within(screen.getByLabelText("Approval for Inspect amber"))
      .getByRole("button", { name: "Approve and continue" });
    const replacedAmberApproval = {
      ...makeChild(children[3]!),
      pending_approval_id: "f".repeat(32),
      state_sequence: 2,
    };
    act(() => {
      flushSync(() => client._emitChat("approval-parent", replacedAmberApproval));
      expect(staleAmberDecision).toBeEnabled();
      fireEvent.click(staleAmberDecision);
    });
    expect(client.sendApprovalDecision).toHaveBeenCalledTimes(3);
  });

  it.each(["native", "claude_sdk"] as const)(
    "keeps the parent draft and focus after inspecting %s child history", async (harness) => {
    const client = makeClient();
    const parentKey = "websocket:inspect-parent";
    const rootSource = {
      store_identity: "root-store",
      session_key: parentKey,
      incarnation: "root-incarnation",
      generation: 0,
    };
    const child = {
      event: "delegated_child" as const,
      chat_id: "inspect-parent",
      parent_session_key: parentKey,
      child_session_key: "delegated:inspect-child",
      child_id: "inspect-child",
      profile: "worker",
      harness,
      state: "completed",
      task_label: "Inspect the migration",
      task_label_truncated: false,
      result_summary: "The migration notes were checked.",
      result_summary_truncated: false,
      outcome: "completed",
      runtime_generation: 0,
      turn_id: "parent-turn",
      parent_run_id: "parent-run",
      child_run_id: "child-run",
      parent_store_identity: rootSource.store_identity,
      parent_incarnation: rootSource.incarnation,
      parent_generation: rootSource.generation,
      root_key: parentKey,
      root_store_identity: rootSource.store_identity,
      root_incarnation: rootSource.incarnation,
      root_generation: rootSource.generation,
      child_store_identity: "child-store",
      child_incarnation: "child-incarnation",
      child_generation: 0,
      run_sequence: 1,
      state_sequence: 3,
      control_epoch: 0,
      holds_capacity: false,
      can_stop: false,
      owned_work: false,
      pending_approval_id: null,
      blocked_run_id: null,
      result_disposition: "delivered",
    };
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      value: vi.fn(() => "blob:thread-shell-inspection"),
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      configurable: true,
      value: vi.fn(),
    });
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/sessions/delegated%3Ainspect-child/webui-thread")) {
        const older = url.includes("before=older-child-page");
        const messages: UIMessage[] = older
          ? [{
              id: "child-tool-event",
              role: "tool",
              kind: "trace",
              content: 'read_file({"path":"README.md"})',
              traces: ['read_file({"path":"README.md"})'],
              createdAt: 1_000,
            }]
          : [{
              id: "child-answer",
              role: "assistant",
              content: "Newest child reply with complete details.",
              createdAt: 2_000,
            }];
        return Promise.resolve(httpJson({
          schemaVersion: 3,
          read_only: true,
          history_kind: "canonical",
          parent_session_key: parentKey,
          root_key: parentKey,
          source: {
            store_identity: "child-store",
            session_key: "delegated:inspect-child",
            incarnation: "child-incarnation",
            generation: 0,
          },
          page: {
            before_cursor: older ? null : "older-child-page",
            has_more_before: !older,
            loaded_message_count: messages.length,
          },
          messages,
        }));
      }
      if (url.includes("/api/sessions/websocket%3Ainspect-parent/webui-thread")) {
        return Promise.resolve(httpJson({
          schemaVersion: 3,
          messages: [
            { id: "parent-user", role: "user", content: "Parent prompt", createdAt: 1 },
            { id: "parent-answer", role: "assistant", content: "Parent answer", createdAt: 2 },
          ],
        }));
      }
      return Promise.resolve({ ok: false, status: 404, json: async () => ({}) });
    }));

    const { container } = render(wrap(client, <ThreadShell
      session={session("inspect-parent")}
      title="Inspection parent"
      onToggleSidebar={() => {}}
    />));
    expect(await screen.findByText(replyText("Parent answer"))).toBeInTheDocument();
    const composer = screen.getByRole("textbox", { name: "Message input" });
    fireEvent.change(composer, { target: { value: "Keep this parent draft" } });
    const fileInput = container.querySelector<HTMLInputElement>('input[type="file"]');
    expect(fileInput).toBeTruthy();
    fireEvent.change(fileInput!, {
      target: { files: [new File(["image"], "parent-draft.png", { type: "image/png" })] },
    });
    await screen.findByText("parent-draft.png");

    act(() => client._emitChat("inspect-parent", child));
    const inspect = await screen.findByRole("button", {
      name: "Inspect Inspect the migration activity",
    });
    if (harness === "claude_sdk") expect(within(inspect).getByText("Claude")).toBeInTheDocument();
    else expect(within(inspect).queryByText("Claude")).not.toBeInTheDocument();
    const parentScroller = screen.getByTestId("thread-message-region");
    Object.defineProperty(parentScroller, "scrollHeight", { configurable: true, value: 400 });
    Object.defineProperty(parentScroller, "clientHeight", { configurable: true, value: 100 });
    parentScroller.scrollTop = 120;
    fireEvent.wheel(parentScroller, { deltaY: -30 });
    fireEvent.scroll(parentScroller);
    inspect.focus();
    fireEvent.click(inspect);

    const dialog = await screen.findByRole("dialog", { name: "Inspect the migration" });
    if (harness === "claude_sdk") expect(within(dialog).getByText("Claude")).toBeInTheDocument();
    else expect(within(dialog).queryByText("Claude")).not.toBeInTheDocument();
    expect(within(dialog).getByText("Newest child reply with complete details.")).toBeInTheDocument();
    expect(within(dialog).getByRole("button", { name: "Load earlier activity" })).toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: "Message input" })).not.toBeInTheDocument();
    expect(within(dialog).queryByRole("button", { name: /Stop|Approve|Cancel/ })).not.toBeInTheDocument();

    fireEvent.click(within(dialog).getByRole("button", { name: "Load earlier activity" }));
    // Child activity opens unfolded, like a live turn in the main chat.
    expect(await within(dialog).findByRole("button", { name: /^Worked(?: for .+)?$/ }))
      .toHaveAttribute("aria-expanded", "true");
    expect(await within(dialog).findByText("Analyzed")).toBeInTheDocument();
    expect(within(dialog).getByTestId("activity-read-file-reference")).toHaveTextContent("README.md");
    fireEvent.keyDown(window, { key: "Escape" });

    await waitFor(() => expect(screen.getByRole("button", {
      name: "Inspect Inspect the migration activity",
    })).toHaveFocus());
    expect(screen.getByRole("textbox", { name: "Message input" })).toHaveValue("Keep this parent draft");
    expect(screen.getByText("parent-draft.png")).toBeInTheDocument();
    expect(parentScroller.scrollTop).toBe(120);
  });

  it("renders each logical round in a completed turn as its own usage bar", async () => {
    const client = makeClient();
    const settings = modelSettings("openai-codex/gpt-5.5", "openai_codex");
    settings.model_presets[0]!.context_window_tokens = 32_000;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Ausage-chart/webui-thread")) {
        return Promise.resolve(httpJson({
          schemaVersion: 3,
          messages: [
            {
              id: "assistant-1",
              role: "assistant",
              content: "First response",
              turnId: "turn-1",
              createdAt: 1_000,
              usage: {
                prompt_tokens: 18_000,
                completion_tokens: 280,
                cached_tokens: 12_000,
                request_count: 2,
              },
              roundUsages: [
                { prompt_tokens: 8_000, completion_tokens: 120, cached_tokens: 2_000 },
                { prompt_tokens: 10_000, completion_tokens: 160, cached_tokens: 10_000 },
              ],
            },
            {
              id: "assistant-2",
              role: "assistant",
              content: "Second response",
              turnId: "turn-2",
              createdAt: 2_000,
              contextWindowTokens: 200_000,
              usage: {
                prompt_tokens: 29_400,
                completion_tokens: 416,
                cached_tokens: 26_180,
                context_tokens: 14_700,
                request_count: 2,
              },
              roundUsages: [
                { prompt_tokens: 13_000, completion_tokens: 180, cached_tokens: 10_000 },
                { prompt_tokens: 16_400, completion_tokens: 236, cached_tokens: 16_180 },
              ],
            },
          ] satisfies UIMessage[],
        }));
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        json: async () => ({}),
      });
    }));

    render(wrap(
      client,
      <ThreadShell
        session={session("usage-chart")}
        title="Usage chart"
        onToggleSidebar={() => {}}
        settingsSnapshot={settings}
      />,
      "openai-codex/gpt-5.5",
    ));

    const trigger = await screen.findByTestId("composer-context-usage");
    fireEvent.click(trigger);
    const usage = within(await screen.findByRole("dialog", { name: "Context usage" }));
    expect(usage.getByText("Last known request")).toBeInTheDocument();
    expect(usage.getByText("14.7K / 200K")).toBeInTheDocument();
    expect(usage.getByRole("progressbar", { name: "Context 7%" })).toBeInTheDocument();
    expect(usage.getByText("Recent rounds")).toBeInTheDocument();
    expect(usage.getAllByTestId("round-usage-bar")).toHaveLength(4);
    expect(usage.queryByText("Configured model")).not.toBeInTheDocument();
    expect(usage.queryByText("Configured window")).not.toBeInTheDocument();
    expect(usage.queryByText("openai-codex/gpt-5.5")).not.toBeInTheDocument();
    expect(usage.queryByText("32K")).not.toBeInTheDocument();
    expect(screen.getByRole("img", {
      name: /input tokens 16,400.*KV cache hit rate 99%.*output tokens 236/i,
    })).toBeInTheDocument();
    expect(screen.getByTestId("composer-context-meter")).toBeInTheDocument();
    for (const phase of ["started", "failed", "cancelled"] as const) {
      act(() => client._emitChat("usage-chart", {
        event: "context_compaction", chat_id: "usage-chart", compaction_id: "failed", phase,
      }));
      expect(screen.getByTestId("composer-context-meter")).toBeInTheDocument();
    }
    act(() => client._emitChat("usage-chart", {
      event: "context_compaction", chat_id: "usage-chart",
      compaction_id: "success", phase: "succeeded",
    }));
    expect(trigger).toHaveAccessibleName("Open context usage");
    expect(screen.getAllByTestId("round-usage-bar")).toHaveLength(4);
  });

  it("refreshes context during a tool turn after compaction and reload", async () => {
    const chatId = "live-context-usage";
    const turnId = "tool-turn";
    const user: UIMessage = {
      id: "question", role: "user", content: "Check the build", createdAt: 1000, turnId, turnSeq: 1,
    };
    const compact: UIMessage = {
      id: "compact", role: "assistant", kind: "compaction", content: "", createdAt: 2000,
      turnId, turnSeq: 3, compaction: { id: "compact", phase: "succeeded" },
    };
    let history = [user];
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => Promise.resolve(
      String(input).includes(`websocket%3A${chatId}/webui-thread`)
        ? httpJson({ schemaVersion: 3, messages: history })
        : { ok: false, status: 404, json: async () => ({}) },
    )));
    async function openChat() {
      const client = makeClient();
      const view = render(wrap(client, <ThreadShell session={session(chatId)} title="Live context"
        onToggleSidebar={() => {}} settingsSnapshot={modelSettings("test-model", "deepseek")} />));
      await screen.findByText("Check the build");
      return { client, unmount: view.unmount, meter: screen.getByTestId("composer-context-usage") };
    }

    const first = await openChat();
    act(() => first.client._emitChat(chatId, {
      event: "context_usage", chat_id: chatId, turn_id: turnId, turn_seq: 2,
      context_usage: { context_tokens: 800, context_window_tokens: 1000 },
    }));
    expect(first.meter).toHaveAccessibleName("Context 80%. Open context usage");

    act(() => first.client._emitChat(chatId, {
      event: "context_compaction", chat_id: chatId, turn_id: turnId, turn_seq: 3,
      compaction_id: "compact", phase: "succeeded",
    }));
    expect(first.meter).toHaveAccessibleName("Open context usage");
    first.unmount();

    history = [{ ...user, contextUsage: {
      contextTokens: 800, contextWindowTokens: 1000, completionTurnSeq: 2,
    } }, compact];
    const second = await openChat();
    expect(second.meter).toHaveAccessibleName("Open context usage");
    act(() => second.client._emitChat(chatId, {
      event: "stream_end", chat_id: chatId, turn_id: turnId, turn_seq: 4, resuming: true,
    }));
    expect(second.meter).toHaveAccessibleName("Open context usage");

    act(() => second.client._emitChat(chatId, {
      event: "context_usage", chat_id: chatId, turn_id: turnId, turn_seq: 5,
      context_usage: { context_tokens: 202, context_window_tokens: 600 },
    }));
    expect(second.meter).toHaveAccessibleName("Context 34%. Open context usage");
    second.unmount();

    history = [user, { ...compact, contextUsage: {
      contextTokens: 202, contextWindowTokens: 600, completionTurnSeq: 5,
    } }];
    const third = await openChat();
    expect(third.meter).toHaveAccessibleName("Context 34%. Open context usage");
  });

  it.each([false, true])("restores context after compaction only with certified completion usage (%s)", async (newReply) => {
    const client = makeClient();
    const messages: UIMessage[] = [
      {
        id: "old", role: "assistant", content: "Before compact", createdAt: 1_000,
        contextWindowTokens: 1_000_000, usage: { context_tokens: 170_000 },
        roundUsages: [{ prompt_tokens: 170_000 }],
      },
      {
        turnId: "current", turnSeq: 2, id: "compact", role: "assistant", kind: "compaction", content: "", createdAt: 2_000,
        compaction: { id: "compact", phase: "succeeded" },
      },
    ];
    if (newReply) messages.push({
      turnId: "current", id: "new", role: "assistant", content: "After compact", createdAt: 3_000,
      contextWindowTokens: 1_000_000, usage: { context_tokens: 20_700 },
      contextUsage: { contextTokens: 20_700, contextWindowTokens: 1_000_000, completionTurnSeq: 4 },
    });
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => Promise.resolve(
      String(input).includes("websocket%3Acompact-usage/webui-thread")
        ? httpJson({ schemaVersion: 3, messages })
        : { ok: false, status: 404, json: async () => ({}) },
    )));
    render(wrap(client, <ThreadShell
      session={session("compact-usage")} title="Compact usage" onToggleSidebar={() => {}}
      settingsSnapshot={modelSettings("test-model", "deepseek")}
    />));
    await screen.findByText(replyText(newReply ? "After compact" : "Before compact"));
    const trigger = newReply
      ? await screen.findByRole("button", { name: "Context 2%. Open context usage" })
      : await screen.findByTestId("composer-context-usage");
    if (newReply) {
      expect(trigger).toHaveAccessibleName("Context 2%. Open context usage");
    } else {
      expect(trigger).toHaveAccessibleName("Open context usage");
    }
  });

  it.each([
    { name: "cumulative carrier before notice", phase: "succeeded", count: 2000, window: 12000, seq: 4, expected: "17%", carrier: "answer" },
    { name: "no observation is no update", noUpdate: true, count: null, window: null, seq: 4, expected: "42%", carrier: "user" },
    { name: "missing completion owner", completionNoOwner: true, phase: "succeeded", count: 2000, window: 12000, seq: 4, expected: null, carrier: "notice" },
    { name: "success owner mismatch", boundaryOtherOwner: true, phase: "succeeded", count: 2000, window: 12000, seq: 4, expected: null, carrier: "answer" },
    { name: "invalid completion sequence", phase: "succeeded", count: 2000, window: 12000, seq: 1.5, expected: null, carrier: "notice" },
    { name: "notice carrier", phase: "succeeded", count: 2000, window: 12000, seq: 4, expected: "17%", carrier: "notice" },
    { name: "no new answer user carrier", count: 2000, window: 12000, seq: 4, expected: "17%", carrier: "user" },
    { name: "silent invalidation user carrier", count: null, window: null, seq: 4, expected: null, carrier: "user" },
    { name: "null without notice blocks aggregate and older history", count: null, window: null, seq: 4, expected: null, carrier: "answer" },
    { name: "unknown route capacity never borrows primary", count: 2000, window: null, seq: 4, expected: null, carrier: "answer" },
    { name: "genuine zero", count: 0, window: 12000, seq: 4, expected: "0%", carrier: "answer" },
    { name: "same sequence cannot cross success", phase: "succeeded", count: 2000, window: 12000, seq: 2, expected: null, carrier: "notice" },
    { name: "missing completion sequence", phase: "succeeded", count: 2000, window: 12000, expected: null, carrier: "notice" },
    { name: "later success after completion", phase: "succeeded", count: 2000, window: 12000, seq: 4, laterSuccess: true, expected: null, carrier: "answer" },
    { name: "failed attempt preserves valid observation", phase: "failed", count: 2000, window: 12000, seq: 4, expected: "17%", carrier: "notice" },
  ] as const)("qualifies completion context live+reload: $name", async (testCase) => {
    const snapshot = {
      contextTokens: testCase.count, contextWindowTokens: testCase.window,
      ...("seq" in testCase ? { completionTurnSeq: testCase.seq } : {}),
    };
    const old: UIMessage[] = [
      { id: "old-user", role: "user", content: "Old question", createdAt: 1000, turnId: "old" },
      { id: "old-answer", role: "assistant", content: "Old answer", createdAt: 1100, turnId: "old",
        contextUsage: { contextTokens: 5000, contextWindowTokens: 12000, completionTurnSeq: 1 } },
    ];
    const rows: UIMessage[] = [
      ...old, { id: "current-user", role: "user", content: "Current question", createdAt: 2000, turnId: "current", turnSeq: 0 },
    ];
    if (testCase.carrier !== "user") rows.push({
      id: "answer", role: "assistant", content: "# Final canonical answer", createdAt: 2100, turnId: "current", turnSeq: 1,
      usage: { prompt_tokens: 12000, context_tokens: 9000 }, contextWindowTokens: 12000,
    });
    if ("phase" in testCase) rows.push({
      id: "notice", role: "assistant", content: "", kind: "compaction", createdAt: 2200,
      turnId: "boundaryOtherOwner" in testCase ? "other" : "current", turnSeq: 2, compaction: { id: "notice", phase: testCase.phase },
    });
    // Live completion prefers last assistant/notice. Reload deliberately also
    // exercises a canonical answer carrier *before* its compaction notice.
    for (const replay of [false, true]) {
      const client = makeClient();
      const history = rows.map((row) => ({ ...row }));
      if (replay && !("noUpdate" in testCase)) {
        const id = testCase.carrier === "answer" ? "answer" : testCase.carrier === "notice" ? "notice" : "current-user";
        history.find((row) => row.id === id)!.contextUsage = snapshot;
        if ("completionNoOwner" in testCase) history.find((row) => row.id === id)!.turnId = undefined;
        if ("laterSuccess" in testCase) history.push({
          id: "later", role: "assistant", content: "", kind: "compaction", createdAt: 2300,
          turnId: "current", turnSeq: 5, compaction: { id: "later", phase: "succeeded" },
        });
      }
      vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => Promise.resolve(
        String(input).includes("websocket%3Asnapshot-usage/webui-thread")
          ? httpJson({ schemaVersion: 3, messages: history })
          : { ok: false, status: 404, json: async () => ({}) },
      )));
      const mounted = render(wrap(client, <ThreadShell session={session("snapshot-usage")} title="Snapshot"
        onToggleSidebar={() => {}} settingsSnapshot={modelSettings("synthetic-model", "deepseek")} />));
      await screen.findByText("Current question");
      if (!replay) {
        act(() => client._emitChat("snapshot-usage", {
          event: "turn_end", chat_id: "snapshot-usage",
          ...("completionNoOwner" in testCase ? {} : { turn_id: "current" }),
          ...("seq" in testCase ? { turn_seq: testCase.seq } : {}),
          ...("noUpdate" in testCase ? {} : { context_usage: { context_tokens: testCase.count, context_window_tokens: testCase.window } }),
          usage: { prompt_tokens: 12000, context_tokens: 9000 }, context_window_tokens: 12000,
        }));
        if ("laterSuccess" in testCase) act(() => client._emitChat("snapshot-usage", {
          event: "context_compaction", chat_id: "snapshot-usage", turn_id: "current", turn_seq: 5,
          compaction_id: "later", phase: "succeeded",
        }));
      }
      expect(await screen.findByTestId("composer-context-usage")).toHaveAccessibleName(
        testCase.expected ? `Context ${testCase.expected}. Open context usage` : "Open context usage",
      );
      mounted.unmount();
    }
  });

  it.each([
    { rounds: false, replay: false },
    { rounds: false, replay: true },
    { rounds: true, replay: false },
    { rounds: true, replay: true },
  ])("shows usage unavailable after successful compaction (rounds=$rounds, replay=$replay)", async ({
    rounds,
    replay,
  }) => {
    const client = makeClient();
    const settings = modelSettings("global-model", "deepseek");
    settings.agent.context_window_tokens = 1_000_000;
    settings.model_presets[0] = {
      ...settings.model_presets[0]!,
      model: "global-model",
      context_window_tokens: 1_000_000,
    };
    settings.model_presets.push({
      ...settings.model_presets[0]!,
      name: "selected",
      label: "Selected",
      active: false,
      is_default: false,
      model: "selected-model",
      context_window_tokens: 65_536,
    });
    const messages: UIMessage[] = [{
      id: "old",
      role: "assistant",
      content: "Before compact",
      createdAt: 1_000,
      contextWindowTokens: 1_000_000,
      usage: { context_tokens: 170_000 },
      ...(rounds ? { roundUsages: [{ prompt_tokens: 170_000 }] } : {}),
    }];
    if (replay) messages.push({
      id: "compact",
      role: "assistant",
      kind: "compaction",
      content: "",
      createdAt: 2_000,
      compaction: { id: "compact", phase: "succeeded" },
    });
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => Promise.resolve(
      String(input).includes("websocket%3Aselected-capacity/webui-thread")
        ? httpJson({ schemaVersion: 3, messages })
        : { ok: false, status: 404, json: async () => ({}) },
    )));

    render(wrap(client, <ThreadShell
      session={session("selected-capacity", "selected")}
      title="Selected capacity"
      onToggleSidebar={() => {}}
      settingsSnapshot={settings}
    />));

    if (!replay) {
      await screen.findByText(replyText("Before compact"));
      expect(await screen.findByRole("button", {
        name: "Context 17%. Open context usage",
      })).toBeInTheDocument();
      act(() => client._emitChat("selected-capacity", {
        event: "context_compaction",
        chat_id: "selected-capacity",
        compaction_id: "compact",
        phase: "succeeded",
      }));
    }

    if (replay) await screen.findByText(replyText("Before compact"));
    const trigger = await screen.findByTestId("composer-context-usage");
    expect(trigger).toHaveAccessibleName("Open context usage");
    fireEvent.click(trigger);
    const usage = within(await screen.findByRole("dialog", { name: "Context usage" }));
    expect(usage.getByText("Usage unavailable")).toBeInTheDocument();
    expect(usage.queryByText("Configured model")).not.toBeInTheDocument();
    expect(usage.queryByText("Configured window")).not.toBeInTheDocument();
    expect(usage.queryByText("selected-model")).not.toBeInTheDocument();
    expect(usage.queryByText("65.5K")).not.toBeInTheDocument();
    expect(screen.queryByText("170K")).not.toBeInTheDocument();
    expect(screen.queryByText("1M")).not.toBeInTheDocument();
    expect(screen.queryByTestId("composer-context-meter")).not.toBeInTheDocument();
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
    if (rounds) expect(screen.getByText("Recent rounds")).toBeInTheDocument();
    else expect(screen.queryByText("Recent rounds")).not.toBeInTheDocument();
  });

  it("does not borrow a global preset when the selected preset is missing", async () => {
    const client = makeClient();
    const settings = modelSettings("global-model", "deepseek");
    settings.agent.context_window_tokens = 1_000_000;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => Promise.resolve(
      String(input).includes("websocket%3Aremoved-preset/webui-thread")
        ? httpJson({ schemaVersion: 3, messages: [] })
        : { ok: false, status: 404, json: async () => ({}) },
    )));

    render(wrap(client, <ThreadShell
      session={session("removed-preset", "removed")}
      title="Removed preset"
      onToggleSidebar={() => {}}
      settingsSnapshot={settings}
    />));

    await screen.findByRole("textbox", { name: "Message input" });
    expect(screen.queryByTestId("composer-context-usage")).not.toBeInTheDocument();
  });

  it("keeps the context control hidden when the selected model is blank", async () => {
    const client = makeClient();
    const settings = modelSettings("global-model", "deepseek");
    settings.model_presets.push({
      ...settings.model_presets[0]!,
      name: "blank-model",
      active: false,
      is_default: false,
      model: "  ",
    });
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => Promise.resolve(
      String(input).includes("websocket%3Ablank-model/webui-thread")
        ? httpJson({ schemaVersion: 3, messages: [] })
        : { ok: false, status: 404, json: async () => ({}) },
    )));

    render(wrap(client, <ThreadShell
      session={session("blank-model", "blank-model")}
      title="Blank model"
      onToggleSidebar={() => {}}
      settingsSnapshot={settings}
    />));

    await screen.findByRole("textbox", { name: "Message input" });
    expect(screen.queryByTestId("composer-context-usage")).not.toBeInTheDocument();
  });

  it.each([0, -1, Number.NaN, Number.POSITIVE_INFINITY, 65_536.5])(
    "shows usage unavailable while the selected model's capacity is invalid (%s)",
    async (contextWindowTokens) => {
      const client = makeClient();
      const settings = modelSettings("global-model", "deepseek");
      settings.agent.context_window_tokens = 1_000_000;
      settings.model_presets.push({
        ...settings.model_presets[0]!,
        name: "fractional",
        label: "Fractional",
        active: false,
        is_default: false,
        model: "selected-model",
        context_window_tokens: contextWindowTokens,
      });
      vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => Promise.resolve(
        String(input).includes("websocket%3Ainvalid-capacity/webui-thread")
          ? httpJson({ schemaVersion: 3, messages: [] })
          : { ok: false, status: 404, json: async () => ({}) },
      )));

      render(wrap(client, <ThreadShell
        session={session("invalid-capacity", "fractional")}
        title="Invalid capacity"
        onToggleSidebar={() => {}}
        settingsSnapshot={settings}
      />));

      fireEvent.click(await screen.findByTestId("composer-context-usage"));
      expect(await screen.findByText("Usage unavailable")).toBeInTheDocument();
      expect(screen.queryByText("1M")).not.toBeInTheDocument();
      expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
    },
  );

  it("moves the session handle into the pane only when the workbench is split", () => {
    const client = makeClient();
    const portal = document.createElement("div");
    document.body.append(portal);
    const activeSession = {
      ...session("pane-handle"),
      handle: {
        id: "handle_11111111111111111111111111111111",
        name: "soro",
      },
    };

    const { unmount } = render(wrap(
      client,
      <ThreadShell
        session={activeSession}
        title="Single pane"
        onToggleSidebar={() => {}}
        hideHeaderTitle
        headerPortalTarget={portal}
      />,
    ));

    expect(within(portal).getByText("@soro")).toBeInTheDocument();
    expect(screen.queryByLabelText("Session @soro")).not.toBeInTheDocument();

    unmount();
    const splitView = render(wrap(
      client,
      <ThreadShell
        session={activeSession}
        title="Split pane"
        onToggleSidebar={() => {}}
        hideHeaderTitle
        inlineHandle
        headerPortalTarget={portal}
      />,
    ));

    expect(screen.getByLabelText("Session @soro")).toHaveTextContent("@soro");
    expect(within(portal).queryByText("@soro")).not.toBeInTheDocument();

    splitView.unmount();
    portal.remove();
  });

  it("keeps inferred file paths non-interactive when the availability probe fails", async () => {
    await preloadMarkdownText();
    const client = makeClient();
    let resolveProbe!: (value: Response) => void;
    const probe = new Promise<Response>((resolve) => {
      resolveProbe = resolve;
    });
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("websocket%3Apreview-error/webui-thread")) {
        return Promise.resolve(httpJson(transcriptFromSimpleMessages([
          { role: "assistant", content: "Unreadable file: `prompts/dream.md`" },
        ])));
      }
      if (url.includes("websocket%3Apreview-error/file-preview?")) return probe;
      return Promise.resolve({
        ok: false,
        status: 404,
        json: async () => ({}),
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(wrap(
      client,
      <ThreadShell
        session={session("preview-error")}
        title="Preview error"
        onToggleSidebar={() => {}}
      />,
    ));

    const reference = await screen.findByTestId("inline-file-path");
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining("file-preview?path=prompts%2Fdream.md&probe=1"),
      expect.anything(),
    ));
    await act(async () => {
      resolveProbe({
        ok: false,
        status: 500,
        text: async () => "failed to read file",
        json: async () => ({}),
      } as Response);
      await probe;
      await Promise.resolve();
    });

    expect(reference).not.toHaveAttribute("role");
    expect(reference).not.toHaveAttribute("tabindex");
    fireEvent.click(reference);
    expect(screen.queryByText("failed to read file")).not.toBeInTheDocument();
  });

  it("rechecks a linked file when the same streaming reply finishes (CP-08)", async () => {
    await preloadMarkdownText();
    const client = makeClient();
    let available = false;
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("websocket%3Apreview-stream/webui-thread")) {
        return Promise.resolve(httpJson(transcriptFromSimpleMessages([
          { role: "user", content: "Show the file" },
        ])));
      }
      if (url.includes("/file-preview?") && url.includes("probe=1")) {
        return Promise.resolve(httpJson({ available }));
      }
      if (url.includes("/file-preview?")) {
        return Promise.resolve(httpJson({
          path: "/external/stream.txt", display_path: "stream.txt", project_path: "/project",
          language: "text", content: "stream-marker\n", size: 14, truncated: false,
        }));
      }
      return Promise.resolve({ ok: false, status: 404, json: async () => ({}) });
    });
    vi.stubGlobal("fetch", fetchMock);
    render(wrap(client, <ThreadShell
      session={session("preview-stream")} title="Streaming preview" onToggleSidebar={() => {}}
    />));
    await screen.findByText("Show the file");
    act(() => {
      client._emitChat("preview-stream", {
        event: "goal_status", chat_id: "preview-stream", status: "running",
        started_at: Date.now() / 1000, turn_id: "preview-turn",
      });
      client._emitChat("preview-stream", {
        event: "delta", chat_id: "preview-stream", text: "Open `files/stream.txt`",
        turn_id: "preview-turn",
      });
    });
    await screen.findByTestId("inline-file-path");
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining("file-preview?path=files%2Fstream.txt&probe=1"),
      expect.anything(),
    ));
    await act(async () => { await Promise.resolve(); });
    expect(screen.getByTestId("inline-file-path")).not.toHaveAttribute("role");

    available = true;
    act(() => client._emitChat("preview-stream", {
      event: "turn_end", chat_id: "preview-stream", turn_id: "preview-turn",
    }));

    await waitFor(() => expect(screen.getByTestId("inline-file-path")).toHaveAttribute("role", "button"));
    fireEvent.click(screen.getByTestId("inline-file-path"));
    await waitFor(() => expect(screen.getByTestId("file-preview-panel")).toHaveTextContent("stream-marker"));
    expect(screen.getAllByTestId("inline-file-path")).toHaveLength(1);
    expect(screen.getAllByText("Show the file")).toHaveLength(1);
  });

  it("hides actions for a complete assistant-only message until turn_end", async () => {
    const client = makeClient();
    vi.mocked(fetch).mockImplementation(async (input) => (
      String(input).includes("websocket%3Aassistant-only-actions/webui-thread")
        ? httpJson(transcriptFromSimpleMessages([
            { role: "assistant", content: "old automation", turnId: "turn-old" },
          ]))
        : { ok: false, status: 404, json: async () => ({}) }
    ) as Response);

    render(wrap(
      client,
      <ThreadShell
        session={session("assistant-only-actions")}
        title="Assistant-only actions"
        onToggleSidebar={() => {}}
      />,
    ));

    await waitFor(() => expect(screen.getAllByRole("button", { name: "Copy" })).toHaveLength(1));
    const turnId = "turn-automation";
    const startedAt = Date.now() / 1000;
    act(() => client._emitChat("assistant-only-actions", {
      event: "goal_status",
      chat_id: "assistant-only-actions",
      status: "running",
      started_at: startedAt,
      turn_id: turnId,
    }));
    expect(screen.getAllByRole("button", { name: "Copy" })).toHaveLength(1);

    act(() => client._emitChat("assistant-only-actions", {
      event: "message",
      chat_id: "assistant-only-actions",
      text: "new automation",
      turn_id: turnId,
    }));
    await waitFor(() => expect(screen.getByText("new automation")).toBeInTheDocument());
    expect(screen.getAllByRole("button", { name: "Copy" })).toHaveLength(1);

    act(() => client._emitChat("assistant-only-actions", {
      event: "turn_end",
      chat_id: "assistant-only-actions",
      turn_id: turnId,
    }));
    await waitFor(() => expect(screen.getAllByRole("button", { name: "Copy" })).toHaveLength(2));
  });

  it("does not navigate away when clicking the chat title", async () => {
    const client = makeClient();
    const onGoHome = vi.fn();
    render(wrap(
      client,
      <ThreadShell
        session={session("chat-title")}
        title="Important conversation"
        onToggleSidebar={() => {}}
        onGoHome={onGoHome}
        onNewChat={() => {}}
      />,
    ));

    await waitFor(() => expect(screen.getByText("Important conversation")).toBeInTheDocument());
    fireEvent.click(screen.getByText("Important conversation"));

    expect(onGoHome).not.toHaveBeenCalled();
  });

  it("updates the composer model logo when settings snapshot changes", async () => {
    const client = makeClient();
    const { rerender } = render(
      wrap(
        client,
        <ThreadShell
          session={session("model-logo")}
          title="Model logo"
          onToggleSidebar={() => {}}
          settingsSnapshot={modelSettings("deepseek-v4-pro", "deepseek")}
        />,
        "deepseek-v4-pro",
      ),
    );

    expect(await screen.findByTestId("composer-model-logo-deepseek")).toBeInTheDocument();

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("model-logo")}
            title="Model logo"
            onToggleSidebar={() => {}}
            settingsSnapshot={modelSettings("openai-codex/gpt-5.5", "openai_codex")}
          />,
          "openai-codex/gpt-5.5",
        ),
      );
    });

    expect(await screen.findByTestId("composer-model-logo-openai_codex")).toBeInTheDocument();
  });

  it("keeps the composer model name and provider on the same settings snapshot", async () => {
    const client = makeClient();
    render(
      wrap(
        client,
        <ThreadShell
          session={session("model-settings-sync")}
          title="Model settings sync"
          onToggleSidebar={() => {}}
          settingsSnapshot={modelSettings("openai-codex/gpt-5.5", "openai_codex")}
        />,
        "ling/ling-3.0-flash",
      ),
    );

    expect(await screen.findByTestId("composer-model-logo-openai_codex")).toBeInTheDocument();
    expect(screen.getByText("Default")).toBeInTheDocument();
    expect(screen.queryByText("ling-3.0-flash")).not.toBeInTheDocument();
  });

  it("resolves the composer model from the active session preset", async () => {
    const client = makeClient();
    render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-fast", "fast")}
          title="Fast session"
          onToggleSidebar={() => {}}
          settingsSnapshot={settingsWithFastPreset()}
        />,
        "deepseek-v4-pro",
      ),
    );

    expect(await screen.findByTitle("fast · gpt-5.5 · OpenAI Codex")).toBeInTheDocument();
    expect(screen.queryByTitle("Default · deepseek-v4-pro · DeepSeek")).not.toBeInTheDocument();
  });

  it("falls back to the current preset while a renamed session reference is stale", async () => {
    const client = makeClient();
    const settings = settingsWithFastPreset();
    settings.agent.model_preset = "fast";
    settings.model_presets = settings.model_presets.map((preset) => ({
      ...preset,
      active: preset.name === "fast",
    }));
    render(
      wrap(
        client,
        <ThreadShell
          session={session("renamed-preset", "old-fast")}
          title="Renamed preset"
          onToggleSidebar={() => {}}
          settingsSnapshot={settings}
        />,
        "openai-codex/gpt-5.5",
      ),
    );

    expect(await screen.findByTitle("fast · gpt-5.5 · OpenAI Codex")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Choose your AI" })).not.toBeInTheDocument();
  });

  it("switches through every named preset when the legacy call order is empty", async () => {
    const client = makeClient();
    const settings = settingsWithFastPreset();
    settings.model_presets.push({
      ...settings.model_presets.at(-1)!,
      name: "extra",
      label: "Extra",
      model: "deepseek/extra",
      provider: "deepseek",
      context_window_tokens: 88_888,
      active: false,
      is_default: false,
    });

    const view = (preset: string) => wrap(client, (
      <ThreadShell
        session={session("preset-order", preset)}
        title="Preset order"
        onToggleSidebar={() => {}}
        settingsSnapshot={settings}
      />
    ));
    const { rerender } = render(view("default"));

    const badge = await screen.findByRole("button", { name: "Default" });
    expect(badge).toHaveTextContent("Default");
    fireEvent.click(badge);
    fireEvent.click(await screen.findByRole("option", { name: /^fast\b/i }));

    expect(client.sendSystemCommand).toHaveBeenCalledWith(
      "preset-order",
      "/model fast",
    );
    expect(await screen.findByText("fast")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "fast" }));
    fireEvent.click(await screen.findByRole("option", { name: /^extra\b/i }));
    expect(client.sendSystemCommand).toHaveBeenLastCalledWith(
      "preset-order",
      "/model extra",
    );
    expect(await screen.findByText("extra")).toBeInTheDocument();
    const contextTrigger = await screen.findByTestId("composer-context-usage");
    fireEvent.click(contextTrigger);
    expect(await screen.findByText("Usage unavailable")).toBeInTheDocument();
    fireEvent.click(contextTrigger);

    rerender(view("fast"));
    expect(await screen.findByText("fast")).toBeInTheDocument();
  });

  it("shows chat model choices in call order and removes a model when it is disabled", async () => {
    const client = makeClient();
    const settings = settingsWithFastPreset();
    const preset = settings.model_presets.at(-1)!;
    settings.model_presets.push(
      { ...preset, name: "steady", model: "steady-model", active: false },
      { ...preset, name: "catalog", model: "catalog-model", active: false },
      { ...preset, name: "disabled", model: "disabled-model", active: false },
    );
    const view = (order: string[]) => wrap(client, (
      <ThreadShell
        session={session("catalog-preset-order", "fast")}
        title="Catalog preset order"
        onToggleSidebar={() => {}}
        settingsSnapshot={{ ...settings, model_call_order: order }}
      />
    ));
    const { rerender } = render(view(["fast", "steady"]));
    fireEvent.click(await screen.findByRole("button", { name: "fast" }));
    const picker = await screen.findByRole("dialog", { name: "Switch model for this chat" });
    const initialOptions = within(picker).getAllByRole("option");
    expect(initialOptions).toHaveLength(2);
    expect(initialOptions[0]).toHaveAccessibleName("fast");
    expect(initialOptions[0]).toHaveAttribute("aria-selected", "true");
    expect(within(picker).getByRole("option", { name: /^steady\b/ })).toBeInTheDocument();

    rerender(view(["fast", "catalog", "steady"]));
    await waitFor(() => {
      const options = within(picker).getAllByRole("option");
      expect(options).toHaveLength(3);
      expect(options[0]).toHaveAccessibleName("fast");
      expect(options[1]).toHaveAccessibleName("catalog");
      expect(options[2]).toHaveAccessibleName("steady");
    });

    rerender(view(["fast", "steady"]));
    await waitFor(() => {
      const options = within(picker).getAllByRole("option");
      expect(options).toHaveLength(2);
      expect(options[0]).toHaveAccessibleName("fast");
      expect(options[1]).toHaveAccessibleName("steady");
    });
    expect(within(picker).queryByRole("option", { name: /^catalog\b/ })).not.toBeInTheDocument();
  });

  it("uses the backend-resolved provider for an auto session preset", async () => {
    const client = makeClient();
    const settings = modelSettings("deepseek-v4-pro", "deepseek");
    settings.providers.push({
      name: "companyproxy",
      label: "Company Proxy",
      configured: true,
    });
    settings.model_presets.push({
      ...settings.model_presets[0]!,
      name: "fast",
      label: "Fast",
      active: false,
      is_default: false,
      model: "companyproxy/gpt-4",
      provider: "auto",
      resolved_provider: "companyproxy",
    });

    render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-auto", "fast")}
          title="Auto provider session"
          onToggleSidebar={() => {}}
          settingsSnapshot={settings}
        />,
        "deepseek-v4-pro",
      ),
    );

    expect(await screen.findByTitle("fast · gpt-4 · Company Proxy")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Choose your AI" })).not.toBeInTheDocument();
  });

  it("shows the effective fallback model in the composer badge", async () => {
    const client = makeClient();
    render(wrap(
      client,
      <ThreadShell
        session={session("fallback-model")}
        title="Fallback model"
        onToggleSidebar={() => {}}
        settingsSnapshot={modelSettings("openai-codex/gpt-5.5", "openai_codex")}
      />,
      "openai-codex/gpt-5.5",
    ));

    expect(await screen.findByText("Default")).toBeInTheDocument();
    const configuredLogo = await screen.findByTestId("composer-model-logo-openai_codex");
    const configuredBadge = configuredLogo.parentElement;
    expect(configuredBadge).not.toBeNull();
    expect(configuredBadge).toHaveClass("composer-model-badge");
    expect(configuredBadge).not.toHaveAttribute("data-fallback");

    act(() => {
      client._emitChat("fallback-model", {
        event: "turn_model_updated",
        chat_id: "fallback-model",
        model_name: "openai-codex/gpt-5.5",
        model_preset: "Default",
      });
    });

    expect(configuredBadge).not.toHaveAttribute("data-fallback");
    expect(screen.getByText("Default")).toBeInTheDocument();

    act(() => {
      client._emitChat("fallback-model", {
        event: "turn_model_updated",
        chat_id: "fallback-model",
        model_name: "deepseek/deepseek-chat",
        fallback: true,
      });
    });

    const logo = await screen.findByTestId("composer-model-logo-deepseek");
    const badge = logo.parentElement;
    expect(badge).not.toBeNull();
    expect(badge).toBe(configuredBadge);
    expect(screen.queryByText("Default")).not.toBeInTheDocument();
    expect(screen.getByText("deepseek-chat")).toBeInTheDocument();
    expect(badge).toHaveAttribute("data-fallback", "true");
    expect(badge).toHaveAttribute(
      "title",
      "Default · using deepseek/deepseek-chat",
    );
    expect(logo).toBeInTheDocument();

    act(() => {
      client._emitChat("fallback-model", {
        event: "turn_end",
        chat_id: "fallback-model",
      });
    });

    await waitFor(() => {
      expect(
        screen.getByTestId("composer-model-logo-openai_codex").parentElement,
      ).not.toHaveAttribute("data-fallback");
    });
    expect(screen.getByText("Default")).toBeInTheDocument();
  });

  it("opens model settings directly without clearing the draft", async () => {
    const client = makeClient();
    const settings = modelSettings("openai-codex/gpt-5.1-codex", "openai_codex");
    settings.agent.has_api_key = false;
    settings.providers = settings.providers.map((provider) =>
      provider.name === "openai_codex"
        ? { ...provider, auth_type: "oauth", configured: false }
        : provider,
    );
    settings.providers.push(
      {
        name: "xai_grok",
        label: "xAI Grok",
        auth_type: "oauth",
        configured: true,
      },
      {
        name: "ollama",
        label: "Ollama",
        configured: true,
        api_base: "http://127.0.0.1:11434",
      },
    );
    const onOpenModelSettings = vi.fn();

    render(
      wrap(
        client,
        <ThreadShell
          session={session("unconfigured-model")}
          title="Unconfigured model"
          onToggleSidebar={() => {}}
          settingsSnapshot={settings}
          onOpenModelSettings={onOpenModelSettings}
        />,
        "openai-codex/gpt-5.1-codex",
      ),
    );

    const badge = await screen.findByRole("button", { name: "Choose your AI" });
    expect(screen.queryByTestId("composer-model-setup-icon")).not.toBeInTheDocument();
    expect(badge.querySelector('[data-needs-setup="true"]')).toHaveClass(
      "composer-model-pill-setup",
    );
    expect(screen.getByTestId("composer-model-setup-label")).toHaveTextContent("Choose your AI");
    expect(badge).not.toHaveClass("border-amber-500/35");
    expect(screen.queryByTestId("composer-model-logo-openai_codex")).not.toBeInTheDocument();

    const input = screen.getByRole("textbox", { name: "Message input" });
    fireEvent.change(input, {
      target: { value: "hello" },
    });
    fireEvent.click(badge);

    expect(screen.queryByRole("dialog", { name: "Choose your AI" })).not.toBeInTheDocument();
    expect(onOpenModelSettings).toHaveBeenCalledTimes(1);
    expect(input).toHaveValue("hello");
    expect(client.sendMessage).not.toHaveBeenCalled();

    onOpenModelSettings.mockClear();
    const firstSetupPill = badge.querySelector('[data-needs-setup="true"]');
    fireEvent.keyDown(input, { key: "Enter", code: "Enter" });

    const secondSetupPill = badge.querySelector('[data-needs-setup="true"]');
    expect(onOpenModelSettings).not.toHaveBeenCalled();
    expect(secondSetupPill).not.toBe(firstSetupPill);
    expect(secondSetupPill).toHaveClass("composer-model-pill-setup-attention");
    expect(input).toHaveValue("hello");
    expect(client.sendMessage).not.toHaveBeenCalled();

    fireEvent.keyDown(input, { key: "Enter", code: "Enter" });
    expect(badge.querySelector('[data-needs-setup="true"]')).not.toBe(secondSetupPill);
  });

  it("keeps image generation controls out of the composer", async () => {
    const client = makeClient();
    const disabledSettings = modelSettings("deepseek-v4-pro", "deepseek");
    const enabledSettings: SettingsPayload = {
      ...disabledSettings,
      image_generation: {
        ...disabledSettings.image_generation,
        enabled: true,
        provider_configured: true,
      },
    };

    const { rerender } = render(
      wrap(
        client,
        <ThreadShell
          session={session("image-generation-disabled")}
          title="Image generation disabled"
          onToggleSidebar={() => {}}
          settingsSnapshot={disabledSettings}
        />,
        "deepseek-v4-pro",
      ),
    );

    await screen.findByLabelText("Message input");
    expect(screen.queryByRole("button", { name: "Toggle image generation mode" })).not.toBeInTheDocument();

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("image-generation-disabled")}
            title="Image generation disabled"
            onToggleSidebar={() => {}}
            settingsSnapshot={enabledSettings}
          />,
          "deepseek-v4-pro",
        ),
      );
    });

    expect(screen.queryByRole("button", { name: "Toggle image generation mode" })).not.toBeInTheDocument();
  });

  it("restores in-memory messages when switching away and back to a session", async () => {
    const client = makeClient();
    const onNewChat = vi.fn().mockResolvedValue("chat-a");

    const { rerender } = render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-a")}
          title="Chat chat-a"
          onToggleSidebar={() => {}}
          onGoHome={() => {}}
          onNewChat={onNewChat}
        />,
      ),
    );

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "persist me across tabs" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() =>
      expectSendMessageWithTurn(client, "chat-a", "persist me across tabs"),
    );
    expect(screen.getByText("persist me across tabs")).toBeInTheDocument();

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("chat-b")}
            title="Chat chat-b"
            onToggleSidebar={() => {}}
            onGoHome={() => {}}
            onNewChat={onNewChat}
          />,
        ),
      );
    });

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("chat-a")}
            title="Chat chat-a"
            onToggleSidebar={() => {}}
            onGoHome={() => {}}
            onNewChat={onNewChat}
          />,
        ),
      );
    });

    expect(screen.getByText("persist me across tabs")).toBeInTheDocument();
  });

  it("highlights sent skill references without skill metadata", async () => {
    const client = makeClient();
    render(wrap(
      client,
      <ThreadShell
        session={session("skill-reference")}
        title="Skill reference"
        onToggleSidebar={() => {}}
      />,
    ));

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "Use $github for this" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() =>
      expectSendMessageWithTurn(client, "skill-reference", "Use $github for this"),
    );
    expect(screen.getByTestId("message-skill-reference-github"))
      .toHaveTextContent(/^github$/);
  });

  it("clears the old thread when the active session is removed", async () => {
    const client = makeClient();
    const onNewChat = vi.fn().mockResolvedValue("chat-a");

    const { rerender } = render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-a")}
          title="Chat chat-a"
          onToggleSidebar={() => {}}
          onGoHome={() => {}}
          onNewChat={onNewChat}
        />,
      ),
    );

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "delete me cleanly" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() =>
      expectSendMessageWithTurn(client, "chat-a", "delete me cleanly"),
    );
    expect(screen.getByText("delete me cleanly")).toBeInTheDocument();

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={null}
            title="nanobot"
            onToggleSidebar={() => {}}
            onGoHome={() => {}}
            onNewChat={onNewChat}
          />,
        ),
      );
    });

    await waitFor(() => {
      expect(screen.queryByText("delete me cleanly")).not.toBeInTheDocument();
    });
    expect(screen.getByPlaceholderText("Ask anything...")).toBeInTheDocument();
  });

  it("creates a chat only when the blank landing sends a first message", async () => {
    const client = makeClient();
    const onNewChat = vi.fn();
    const onCreateChat = vi.fn().mockResolvedValue("chat-new");

    render(
      wrap(
        client,
        <ThreadShell
          session={null}
          title="nanobot"
          onToggleSidebar={() => {}}
          onGoHome={() => {}}
          onNewChat={onNewChat}
          onCreateChat={onCreateChat}
        />,
      ),
    );

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "start for real" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(onCreateChat).toHaveBeenCalledTimes(1));
    expect(onCreateChat).toHaveBeenCalledWith(null, "start for real", null);
    expect(onNewChat).not.toHaveBeenCalled();
  });

  it("applies the selected landing preset before sending the first prompt", async () => {
    const client = makeClient();
    const settings = settingsWithFastPreset();
    settings.model_call_order = ["fast"];
    let resolveModelCommand!: () => void;
    client.sendSystemCommand.mockImplementation(
      () => new Promise<void>((resolve) => {
        resolveModelCommand = resolve;
      }),
    );
    const onCreateChat = vi.fn().mockResolvedValue("chat-new");

    const view = (currentSession: ReturnType<typeof session> | null) => wrap(client, (
      <ThreadShell
        session={currentSession}
        title={currentSession ? "New chat" : "nanobot"}
        onToggleSidebar={() => {}}
        onCreateChat={onCreateChat}
        settingsSnapshot={settings}
      />
    ));
    const { rerender } = render(view(null));

    fireEvent.click(await screen.findByRole("button", { name: "Default" }));
    fireEvent.click(await screen.findByRole("option", { name: /^fast\b/i }));
    expect(await screen.findByText("fast")).toBeInTheDocument();
    expect(client.sendSystemCommand).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "use the selected model" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(client.sendSystemCommand).toHaveBeenCalledWith(
      "chat-new",
      "/model fast",
    ));
    expect(onCreateChat).toHaveBeenCalledWith(null, "use the selected model", "fast");

    await act(async () => {
      rerender(view(session("chat-new", "fast")));
    });
    expect(screen.getByTitle("fast · gpt-5.5 · OpenAI Codex")).toBeInTheDocument();
    expect(screen.queryByText("Default")).not.toBeInTheDocument();
    expect(client.sendMessage).not.toHaveBeenCalled();

    await act(async () => {
      resolveModelCommand();
    });
    await waitFor(() => {
      expectSendMessageWithTurn(client, "chat-new", "use the selected model");
    });
  });

  function fullDraftShell(
    client: ReturnType<typeof makeClient>,
    onCreateChat: NonNullable<Parameters<typeof ThreadShell>[0]["onCreateChat"]>,
    current: ReturnType<typeof session> | null = null,
    homeMode = false,
  ) {
    const workspaces = legacyRecoveryWorkspaces();
    workspaces.controls.permission_v2 = true;
    return {
      workspaces,
      element: wrap(client, (
        <ThreadShell
          session={current}
          title={current ? "New chat" : "nanobot"}
          onToggleSidebar={() => {}}
          onCreateChat={onCreateChat}
          workspaceScope={workspaces.default_scope}
          workspaceControls={workspaces.controls}
          workspaces={workspaces}
          homeMode={homeMode}
        />
      )),
    };
  }

  it("shows Home work beside the composer controls only while the rail is absent", async () => {
    const resize = stubThreadResizeObserver();
    try {
      const { container } = render(wrap(makeClient(), (
        <ThreadShell session={session("home")} homeMode title="Home" onToggleSidebar={() => {}}
          liveWorkStrip={<button>Work status</button>} homeWorkRail={<div>Recent work</div>} />
      )));
      const shell = container.querySelector("section")!;
      const observer = resize.observers.find(entry => entry.elements.includes(shell))!;
      const setWidth = (value: number) => {
        Object.defineProperty(shell, "clientWidth", { configurable: true, value });
        act(() => observer.callback([], observer as unknown as ResizeObserver));
      };
      for (const width of [390, 800]) {
        setWidth(width);
        const button = await screen.findByRole("button", { name: "Work status" });
        expect(button.closest(".thread-composer-context-row")).toBeInTheDocument();
        expect(screen.queryByText("Recent work")).toBeNull();
      }
      setWidth(1600);
      expect(await screen.findByText("Recent work")).toBeVisible();
      expect(screen.queryByRole("button", { name: "Work status" })).toBeNull();
    } finally {
      resize.restore();
    }
  });

  it("starts Home in Sandbox and lets the owner choose Full", async () => {
    const user = (await import("@testing-library/user-event")).default.setup();
    const client = makeClient();
    const onCreateChat = vi.fn().mockResolvedValue("new-home-chat");
    const { workspaces, element } = fullDraftShell(client, onCreateChat, null, true);
    render(element);

    await user.click(screen.getByRole("button", { name: "Workspace access mode: Sandbox" }));
    await user.click(screen.getByRole("menuitem", { name: /Full access/ }));
    fireEvent.change(screen.getByLabelText("Message input"), { target: { value: "hi Home" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(onCreateChat).toHaveBeenCalledWith(
      workspaces.default_scope, "hi Home", null, { fullAccess: true },
    ));
  });

  it.each([false, true])("does not carry a Full draft across Home (from Home: %s)", async (fromHome) => {
    const user = (await import("@testing-library/user-event")).default.setup();
    const client = makeClient();
    const onCreateChat = vi.fn().mockResolvedValue("new-chat");
    const { rerender } = render(fullDraftShell(client, onCreateChat, null, fromHome).element);

    await user.click(screen.getByRole("button", { name: "Workspace access mode: Sandbox" }));
    await user.click(screen.getByRole("menuitem", { name: /Full access/ }));
    rerender(fullDraftShell(client, onCreateChat, null, !fromHome).element);

    expect(screen.getByRole("button", { name: "Workspace access mode: Sandbox" })).toBeInTheDocument();
  });

  it("switches a new chat to Full without creating it until the first send", async () => {
    const user = (await import("@testing-library/user-event")).default.setup();
    const client = makeClient();
    const onCreateChat = vi.fn().mockResolvedValue("new-full-chat");
    const { workspaces, element } = fullDraftShell(client, onCreateChat);
    const { rerender } = render(element);

    await user.click(screen.getByRole("button", { name: "Workspace access mode: Sandbox" }));
    await user.click(screen.getByRole("menuitem", { name: /Full access/ }));
    expect(screen.getByRole("button", { name: "Workspace access mode: Full access" })).toBeInTheDocument();
    expect(onCreateChat).not.toHaveBeenCalled();

    // Switching back is just as local.
    await user.click(screen.getByRole("button", { name: "Workspace access mode: Full access" }));
    await user.click(screen.getByRole("menuitem", { name: /Sandbox/ }));
    expect(screen.getByRole("button", { name: "Workspace access mode: Sandbox" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Workspace access mode: Sandbox" }));
    await user.click(screen.getByRole("menuitem", { name: /Full access/ }));
    expect(onCreateChat).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("Message input"), { target: { value: "start in Full" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(onCreateChat).toHaveBeenCalledWith(
      workspaces.default_scope, "start in Full", null, { fullAccess: true },
    ));
    await act(async () => {
      rerender(fullDraftShell(client, onCreateChat, session("new-full-chat")).element);
    });
    await waitFor(() => expectSendMessageWithTurn(client, "new-full-chat", "start in Full"));
  });

  it("starts a new chat in Sandbox by default", async () => {
    const client = makeClient();
    const onCreateChat = vi.fn().mockResolvedValue("new-chat");
    render(fullDraftShell(client, onCreateChat).element);

    fireEvent.change(screen.getByLabelText("Message input"), { target: { value: "hello" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(onCreateChat).toHaveBeenCalledTimes(1));
    expect(onCreateChat.mock.calls[0]).toHaveLength(3);
  });

  it("hydrates Sandbox access after an initial 404 when the first message is admitted", async () => {
    const client = makeClient();
    const onCreateChat = vi.fn().mockResolvedValue("new-chat-race");
    let admitted = false;
    const controlsPermissions = {
      version: 1 as const,
      runtime_id: "e".repeat(32),
      revision: 1,
      mode: "restricted" as const,
      state: "active" as const,
      can_enable_full: true,
      full_access_unavailable_reason: null,
      task_access: null,
      retirement: null,
    };
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("websocket%3Anew-chat-race/webui-thread")) {
        if (url.includes("view=controls") && admitted) {
          return httpJson({
            view: "controls",
            sessionKey: "websocket:new-chat-race",
            workspace_permissions: controlsPermissions,
            workspace_access_request: null,
          });
        }
        return { ok: false, status: 404, json: async () => ({ error: "session not found" }) };
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));

    const { rerender } = render(fullDraftShell(client, onCreateChat).element);
    fireEvent.change(screen.getByLabelText("Message input"), { target: { value: "check status" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(onCreateChat).toHaveBeenCalledTimes(1));
    await act(async () => {
      rerender(fullDraftShell(client, onCreateChat, session("new-chat-race")).element);
    });
    await waitFor(() => expectSendMessageWithTurn(client, "new-chat-race", "check status"));

    admitted = true;
    await act(async () => {
      client._emitChat("new-chat-race", {
        event: "message_admitted",
        chat_id: "new-chat-race",
        turn_id: "t-first",
        starts_turn: true,
      });
    });

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Workspace access mode: Sandbox" })).toBeEnabled();
    });
  });

  it("keeps the message when Full cannot be applied at first send", async () => {
    const user = (await import("@testing-library/user-event")).default.setup();
    const client = makeClient();
    const onCreateChat = vi.fn().mockRejectedValue(new Error("creation failed"));
    render(fullDraftShell(client, onCreateChat).element);

    await user.click(screen.getByRole("button", { name: "Workspace access mode: Sandbox" }));
    await user.click(screen.getByRole("menuitem", { name: /Full access/ }));
    fireEvent.change(screen.getByLabelText("Message input"), { target: { value: "keep me" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Full access could not be turned on");
    expect(screen.getAllByRole("alert")).toHaveLength(1);
    expect((screen.getByLabelText("Message input") as HTMLTextAreaElement).value).toBe("keep me");
    expect(client.sendMessage).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("explains why Full could not be enabled for a new chat", async () => {
    const user = (await import("@testing-library/user-event")).default.setup();
    const client = makeClient();
    const onCreateChat = vi.fn().mockRejectedValue(
      new FullAccessSetupError("supervisor_unavailable"),
    );
    render(fullDraftShell(client, onCreateChat).element);

    await user.click(screen.getByRole("button", { name: "Workspace access mode: Sandbox" }));
    await user.click(screen.getByRole("menuitem", { name: /Full access/ }));
    fireEvent.change(screen.getByLabelText("Message input"), { target: { value: "hi" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Full access is unavailable because Kohaku cannot supervise commands safely.",
    );
  });

  it("binds a pending landing message to the chat created for it", async () => {
    const client = makeClient();
    let resolveCreate: ((chatId: string) => void) | null = null;
    const onCreateChat = vi.fn(() => new Promise<string>((resolve) => {
      resolveCreate = resolve;
    }));

    const { rerender } = render(
      wrap(
        client,
        <ThreadShell
          session={null}
          title="nanobot"
          onToggleSidebar={() => {}}
          onCreateChat={onCreateChat}
        />,
      ),
    );

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "must not leak" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(onCreateChat).toHaveBeenCalledTimes(1));

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("existing-chat")}
            title="Existing chat"
            onToggleSidebar={() => {}}
            onCreateChat={onCreateChat}
          />,
        ),
      );
    });

    await act(async () => {
      resolveCreate?.("chat-new");
    });

    expect(client.sendMessage).not.toHaveBeenCalled();

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("chat-new")}
            title="New chat"
            onToggleSidebar={() => {}}
            onCreateChat={onCreateChat}
          />,
        ),
      );
    });

    await waitFor(() =>
      expectSendMessageWithTurn(client, "chat-new", "must not leak"),
    );
  });

  it("keeps the first landing message when new chat history is still empty", async () => {
    const client = makeClient();
    const onCreateChat = vi.fn().mockResolvedValue("chat-new");
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: false,
        status: 404,
        json: async () => ({}),
      })),
    );

    const { rerender } = render(
      wrap(
        client,
        <ThreadShell
          session={null}
          title="nanobot"
          onToggleSidebar={() => {}}
          onCreateChat={onCreateChat}
        />,
      ),
    );

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "first message should stay" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(onCreateChat).toHaveBeenCalledTimes(1));

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("chat-new")}
            title="Chat chat-new"
            onToggleSidebar={() => {}}
            onCreateChat={onCreateChat}
          />,
        ),
      );
    });

    await waitFor(() =>
      expectSendMessageWithTurn(client, "chat-new", "first message should stay"),
    );
    await waitFor(() =>
      expect(screen.getByText("first message should stay")).toBeInTheDocument(),
    );
    expect(screen.queryByText(HERO_GREETING_PATTERN)).not.toBeInTheDocument();
  });

  it("hides a live first /model turn when the initial history snapshot is stale", async () => {
    const client = makeClient();
    const onCreateChat = vi.fn().mockResolvedValue("chat-new");
    let resolveThread:
      | ((value: { ok: boolean; status: number; json: () => Promise<unknown> }) => void)
      | null = null;
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Achat-new/webui-thread")) {
          return new Promise((resolve) => {
            resolveThread = resolve;
          });
        }
        return Promise.resolve({
          ok: false,
          status: 404,
          json: async () => ({}),
        });
      }),
    );

    const { rerender } = render(
      wrap(
        client,
        <ThreadShell
          session={null}
          title="nanobot"
          onToggleSidebar={() => {}}
          onCreateChat={onCreateChat}
        />,
      ),
    );

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "/model" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(onCreateChat).toHaveBeenCalledTimes(1));

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("chat-new")}
            title="Chat chat-new"
            onToggleSidebar={() => {}}
            onCreateChat={onCreateChat}
          />,
        ),
      );
    });

    await waitFor(() =>
      expectSendMessageWithTurn(client, "chat-new", "/model"),
    );

    await act(async () => {
      client._emitChat("chat-new", {
        event: "message",
        chat_id: "chat-new",
        text: "## Model\n- Current model: `Ring-2.6-1T`",
      });
      client._emitChat("chat-new", {
        event: "message",
        chat_id: "chat-new",
        text: "This unrelated reply stays visible.",
      });
    });
    expect(screen.queryByText("/model")).not.toBeInTheDocument();
    expect(screen.queryByText(/Current model/)).not.toBeInTheDocument();
    expect(screen.getByText("This unrelated reply stays visible.")).toBeInTheDocument();

    await act(async () => {
      resolveThread?.(
        httpJson(transcriptFromSimpleMessages([{ role: "user", content: "/model" }])),
      );
    });

    await waitFor(() => {
      expect(screen.queryByText("/model")).not.toBeInTheDocument();
      expect(screen.queryByText(/Current model/)).not.toBeInTheDocument();
      expect(screen.getByText("This unrelated reply stays visible.")).toBeInTheDocument();
    });
  });

  it("keeps the empty thread landing focused on the composer", async () => {
    const client = makeClient();
    render(
      wrap(
        client,
        <ThreadShell
          session={null}
          title="nanobot"
          onToggleSidebar={() => {}}
          onGoHome={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );
    await act(async () => {});

    const greeting = screen.getByRole("heading", { level: 1, name: HERO_GREETING_PATTERN });
    expect(greeting).toHaveAttribute("data-testid", "hero-greeting");
    expect(greeting).toHaveClass("select-none", "whitespace-nowrap");
    expect(screen.getByPlaceholderText("Ask anything...")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Write code" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Create a project plan" })).not.toBeInTheDocument();
  });

  it("does not leak the previous thread when opening a brand-new chat", async () => {
    const client = makeClient();
    const onNewChat = vi.fn().mockResolvedValue("chat-new");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Achat-a/webui-thread")) {
          return httpJson(
            transcriptFromSimpleMessages([
              { role: "user", content: "old question" },
              { role: "assistant", content: "old answer" },
            ]),
          );
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    const { rerender } = render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-a")}
          title="Chat chat-a"
          onToggleSidebar={() => {}}
          onGoHome={() => {}}
          onNewChat={onNewChat}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText(replyText("old answer"))).toBeInTheDocument());

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("chat-new")}
            title="Chat chat-new"
            onToggleSidebar={() => {}}
            onGoHome={() => {}}
            onNewChat={onNewChat}
          />,
        ),
      );
    });

    expect(screen.queryByText(replyText("old answer"))).not.toBeInTheDocument();
    await waitFor(() =>
      expect(screen.getByPlaceholderText("Ask anything...")).toBeInTheDocument(),
    );
    const input = screen.getByPlaceholderText("Ask anything...");
    expect(input.className).toContain("min-h-[78px]");
    expect(screen.queryByText(replyText("old answer"))).not.toBeInTheDocument();
  });

  it("forks assistant replies using the global user message index rather than the visible window index", async () => {
    const client = makeClient();
    const onForkChat = vi.fn().mockResolvedValue("chat-fork");
    const rows = [
      { role: "user" as const, content: "question 100" },
      { role: "assistant" as const, content: "answer 100" },
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Along-chat/webui-thread")) {
          return httpJson({
            ...transcriptFromSimpleMessages(rows),
            page: {
              before_cursor: "before-question-100",
              has_more_before: true,
              loaded_message_count: 2,
              user_message_offset: 100,
            },
          });
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("long-chat")}
          title="Long chat"
          onToggleSidebar={() => {}}
          onForkChat={onForkChat}
        />,
      ),
    );

    const targetText = await screen.findByText(replyText("answer 100"));
    fireEvent.click(within(targetText.closest(".w-full") as HTMLElement).getByRole("button", {
      name: "Fork",
    }));

    await waitFor(() =>
      expect(onForkChat).toHaveBeenCalledWith("long-chat", 101),
    );
  });

  it("does not cache optimistic messages under the next chat during a session switch", async () => {
    const client = makeClient();
    const onNewChat = vi.fn().mockResolvedValue("chat-b");

    const { rerender } = render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-a")}
          title="Chat chat-a"
          onToggleSidebar={() => {}}
          onGoHome={() => {}}
          onNewChat={onNewChat}
        />,
      ),
    );

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "only in chat a" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() =>
      expectSendMessageWithTurn(client, "chat-a", "only in chat a"),
    );
    expect(screen.getByText("only in chat a")).toBeInTheDocument();

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("chat-b")}
            title="Chat chat-b"
            onToggleSidebar={() => {}}
            onGoHome={() => {}}
            onNewChat={onNewChat}
          />,
        ),
      );
    });

    await waitFor(() => {
      expect(screen.queryByText("only in chat a")).not.toBeInTheDocument();
    });

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("chat-a")}
            title="Chat chat-a"
            onToggleSidebar={() => {}}
            onGoHome={() => {}}
            onNewChat={onNewChat}
          />,
        ),
      );
    });

    expect(screen.getByText("only in chat a")).toBeInTheDocument();

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("chat-b")}
            title="Chat chat-b"
            onToggleSidebar={() => {}}
            onGoHome={() => {}}
            onNewChat={onNewChat}
          />,
        ),
      );
    });

    await waitFor(() => {
      expect(screen.queryByText("only in chat a")).not.toBeInTheDocument();
    });
  });

  it("keeps live assistant replies after visiting the blank new-chat page", async () => {
    const client = makeClient();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Achat-a/webui-thread")) {
          return httpJson(transcriptFromSimpleMessages([{ role: "user", content: "hello" }]));
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    const { rerender } = render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-a")}
          title="Chat chat-a"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText("hello")).toBeInTheDocument());
    await act(async () => {
      client._emitChat("chat-a", {
        event: "message",
        chat_id: "chat-a",
        text: "live assistant reply",
      });
    });
    expect(screen.getByText(replyText("live assistant reply"))).toBeInTheDocument();

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={null}
            title="nanobot"
            onToggleSidebar={() => {}}
            onNewChat={() => {}}
          />,
        ),
      );
    });

    expect(screen.queryByText(replyText("live assistant reply"))).not.toBeInTheDocument();
    expect(screen.getByText(HERO_GREETING_PATTERN)).toBeInTheDocument();

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("chat-a")}
            title="Chat chat-a"
            onToggleSidebar={() => {}}
            onNewChat={() => {}}
          />,
        ),
      );
    });

    await waitFor(() => expect(screen.getByText(replyText("live assistant reply"))).toBeInTheDocument());
  });

  it("restores the stop control when returning to a running chat", async () => {
    const client = makeClient();
    const view = (chatId: string) => wrap(
      client,
      <ThreadShell
        session={session(chatId)}
        title={`Chat ${chatId}`}
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
      />,
    );
    const { rerender } = render(view("chat-a"));

    await act(async () => {
      client._emitChat("chat-a", {
        event: "goal_status",
        chat_id: "chat-a",
        status: "running",
        started_at: Date.now() / 1000,
      });
    });
    expect(screen.getByRole("button", { name: "Stop response" })).toBeInTheDocument();

    await act(async () => {
      rerender(view("chat-b"));
    });
    expect(screen.queryByRole("button", { name: "Stop response" })).not.toBeInTheDocument();

    await act(async () => {
      rerender(view("chat-a"));
    });
    expect(screen.getByRole("button", { name: "Stop response" })).toBeInTheDocument();
  });

  it("keeps live fork replies when a canonical refresh is missing an earlier assistant answer", async () => {
    const client = makeClient();
    let historyCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Achat-fork/webui-thread")) {
          historyCalls += 1;
          return httpJson(
            transcriptFromSimpleMessages(
              historyCalls === 1
                ? [{ role: "user", content: "first fork question" }]
                : [
                    { role: "user", content: "first fork question" },
                    { role: "user", content: "second fork question" },
                  ],
            ),
          );
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-fork")}
          title="Chat chat-fork"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText("first fork question")).toBeInTheDocument());
    await act(async () => {
      client._emitChat("chat-fork", {
        event: "message",
        chat_id: "chat-fork",
        text: "first fork answer",
      });
    });
    expect(screen.getByText("first fork answer")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "second fork question" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() =>
      expectSendMessageWithTurn(client, "chat-fork", "second fork question"),
    );
    expect(screen.getByText("second fork question")).toBeInTheDocument();

    await act(async () => {
      client._emitSessionUpdate("chat-fork");
    });

    await waitFor(() => expect(historyCalls).toBe(2));
    expect(screen.getByText("first fork question")).toBeInTheDocument();
    expect(screen.getByText("first fork answer")).toBeInTheDocument();
    expect(screen.getByText("second fork question")).toBeInTheDocument();
  });

  it("recovers a truncated streamed answer after reconnecting", async () => {
    const client = makeClient();
    let historyCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Aresume-chat/webui-thread")) {
          historyCalls += 1;
          return httpJson(
            transcriptFromSimpleMessages(
              historyCalls === 1
                ? [{ role: "user", content: "question" }]
                : [
                    { role: "user", content: "question" },
                    { role: "assistant", content: "partial answer completed while away" },
                  ],
            ),
          );
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("resume-chat")}
          title="Resume chat"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText("question")).toBeInTheDocument());
    act(() => {
      client._emitChat("resume-chat", {
        event: "goal_status",
        chat_id: "resume-chat",
        status: "running",
        started_at: 1_700,
      });
      client._emitChat("resume-chat", {
        event: "delta",
        chat_id: "resume-chat",
        text: "partial answer",
      });
    });
    await waitFor(() => expect(screen.getByText("partial answer")).toBeInTheDocument());
    expect(screen.getByRole("button", { name: "Stop response" })).toBeInTheDocument();
    expect(historyCalls).toBe(1);

    act(() => client._emitStatus("reconnecting"));
    expect(screen.getByRole("button", { name: "Stop response" })).toBeInTheDocument();
    act(() => client._emitStatus("open"));

    await waitFor(() => expect(historyCalls).toBe(2));
    await waitFor(() =>
      expect(screen.getByText("partial answer completed while away")).toBeInTheDocument(),
    );
    expect(screen.queryByText("partial answer")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Stop response" })).not.toBeInTheDocument();
  });

  it("refreshes after opening when mounted while the socket is reconnecting", async () => {
    const client = makeClient();
    client._emitStatus("reconnecting");
    let historyCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes("websocket%3Amount-during-reconnect/webui-thread")) {
          historyCalls += 1;
          return httpJson(transcriptFromSimpleMessages(
            historyCalls === 1
              ? [{ role: "user", content: "question before reconnect" }]
              : [
                  { role: "user", content: "question before reconnect" },
                  { role: "assistant", content: "answer completed before open" },
                ],
          ));
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("mount-during-reconnect")}
          title="Mount during reconnect"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText("question before reconnect")).toBeInTheDocument());
    expect(historyCalls).toBe(1);

    act(() => client._emitStatus("open"));

    await waitFor(() => expect(historyCalls).toBe(2));
    await waitFor(() =>
      expect(screen.getByText("answer completed before open")).toBeInTheDocument(),
    );
  });

  it("adopts a disjoint authoritative latest-window reset after overlap falls out", async () => {
    const client = makeClient();
    let historyCalls = 0;
    const canonicalTurnId = "turn-new-window";
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes("websocket%3Awindow-reset-chat/webui-thread")) {
          historyCalls += 1;
          return httpJson({
            ...transcriptFromSimpleMessages(
              historyCalls === 1
                ? [
                    {
                      role: "assistant",
                      content: "row from the expired latest window",
                      turnId: "turn-old-window",
                    },
                  ]
                : [
                    {
                      role: "user",
                      content: "question in the new latest window",
                      turnId: canonicalTurnId,
                    },
                    {
                      role: "assistant",
                      content: "answer in the new latest window",
                      turnId: canonicalTurnId,
                    },
                  ],
            ),
            active_turn_id: null, has_pending_tool_calls: false,
          });
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("window-reset-chat")}
          title="Window reset"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() =>
      expect(screen.getByText(replyText("row from the expired latest window"))).toBeInTheDocument(),
    );

    act(() => client._emitSessionUpdate("window-reset-chat", "thread"));

    await waitFor(() =>
      expect(screen.getByText("answer in the new latest window")).toBeInTheDocument(),
    );
    expect(screen.queryByText(replyText("row from the expired latest window"))).not.toBeInTheDocument();
    expect(client.reconcileCanonicalCompletion).toHaveBeenCalledWith(
      "window-reset-chat",
      expect.any(Number),
      expect.arrayContaining([canonicalTurnId]),
      {
        observedTurnIds: [canonicalTurnId],
        activitySnapshotAvailable: true,
        hasPendingToolCalls: false,
        activeTurnId: null,
      },
    );
  });

  it("recovers an uncommitted reset lineage on the next canonical hydrate", async () => {
    const client = makeClient();
    let chatACalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Alineage-chat-a/webui-thread")) {
          chatACalls += 1;
          return httpJson({
            ...transcriptFromSimpleMessages(
              chatACalls === 1
                ? [{ role: "assistant", content: "committed old lineage" }]
                : [{ role: "assistant", content: "disjoint new lineage" }],
            ),
            active_turn_id: null, has_pending_tool_calls: false,
          });
        }
        if (url.includes("websocket%3Alineage-chat-b/webui-thread")) {
          return httpJson(transcriptFromSimpleMessages([
            { role: "assistant", content: "other lineage chat" },
          ]));
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );
    const view = (chatId: string) => wrap(
      client,
      <ThreadShell
        session={session(chatId)}
        title={`Chat ${chatId}`}
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
      />,
    );
    const { rerender } = render(view("lineage-chat-a"));

    await waitFor(() => expect(screen.getByText(replyText("committed old lineage"))).toBeInTheDocument());
    rerender(view("lineage-chat-b"));
    await waitFor(() => expect(screen.getByText(replyText("other lineage chat"))).toBeInTheDocument());
    rerender(view("lineage-chat-a"));
    await waitFor(() => expect(chatACalls).toBe(2));

    expect(screen.getByText(replyText("committed old lineage"))).toBeInTheDocument();
    expect(screen.queryByText(replyText("disjoint new lineage"))).not.toBeInTheDocument();

    act(() => client._emitSessionUpdate("lineage-chat-a", "thread"));

    await waitFor(() => expect(chatACalls).toBe(3));
    await waitFor(() => expect(screen.getByText(replyText("disjoint new lineage"))).toBeInTheDocument());
    expect(screen.queryByText(replyText("committed old lineage"))).not.toBeInTheDocument();
  });

  it("does not reset away a durable UI tail that arrives after the request", async () => {
    const client = makeClient();
    let historyCalls = 0;
    let resolveRefresh:
      | ((value: ReturnType<typeof httpJson>) => void)
      | null = null;
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        if (!String(input).includes("websocket%3Areset-tail-race/webui-thread")) {
          return Promise.resolve({
            ok: false,
            status: 404,
            json: async () => ({}),
          });
        }
        historyCalls += 1;
        if (historyCalls === 1) {
          return Promise.resolve(httpJson(transcriptFromSimpleMessages([
            { role: "assistant", content: "old canonical row" },
          ])));
        }
        return new Promise((resolve) => {
          resolveRefresh = resolve;
        });
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("reset-tail-race")}
          title="Reset tail race"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText(replyText("old canonical row"))).toBeInTheDocument());
    act(() => client._emitSessionUpdate("reset-tail-race", "thread"));
    await waitFor(() => expect(historyCalls).toBe(2));

    act(() => {
      client._emitChat("reset-tail-race", {
        event: "message",
        chat_id: "reset-tail-race",
        text: "local durable row after request",
      });
    });
    await waitFor(() =>
      expect(screen.getByText("local durable row after request")).toBeInTheDocument(),
    );

    await act(async () => {
      resolveRefresh?.(httpJson({
        ...transcriptFromSimpleMessages([
          { role: "assistant", content: "disjoint canonical reset row" },
        ]),
        active_turn_id: null, has_pending_tool_calls: false,
      }));
      await Promise.resolve();
    });

    expect(screen.getByText(replyText("old canonical row"))).toBeInTheDocument();
    expect(screen.getByText("local durable row after request")).toBeInTheDocument();
    expect(screen.queryByText(replyText("disjoint canonical reset row"))).not.toBeInTheDocument();
  });

  it("safely commits an empty canonical reset for a rejected local turn", async () => {
    const client = makeClient();
    let historyCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes("websocket%3Aempty-reset-chat/webui-thread")) {
          historyCalls += 1;
          return httpJson(transcriptFromSimpleMessages([]));
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("empty-reset-chat")}
          title="Empty reset"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(historyCalls).toBe(1));
    const input = screen.getByRole("textbox", { name: "Message input" });
    fireEvent.change(input, { target: { value: "rejected local turn" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expect(screen.getByText("rejected local turn")).toBeInTheDocument());

    act(() => {
      const turnId = client.sendMessage.mock.calls[0]![3]!.turnId!;
      client._emitChat("empty-reset-chat", { event: "error", chat_id: "empty-reset-chat",
        turn_id: turnId, detail: "not_admitted", reason: "stale_turn" });
      client._emitSessionUpdate("empty-reset-chat", "thread");
    });

    await waitFor(() => expect(historyCalls).toBe(2));
    await waitFor(() =>
      expect(screen.queryByText("rejected local turn")).not.toBeInTheDocument(),
    );
    expect(client.reconcileCanonicalCompletion).toHaveBeenCalledWith(
      "empty-reset-chat",
      expect.any(Number),
      [],
      {
        observedTurnIds: [],
        activitySnapshotAvailable: true,
        hasPendingToolCalls: false,
        activeTurnId: null,
      },
    );
  });

  it("runs canonical reconciliation once when React replays state calculations", async () => {
    const client = makeClient();
    const turnId = "turn-strict-canonical";
    let canonicalComplete = false;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes("websocket%3Astrict-canonical/webui-thread")) {
          return httpJson({
            ...transcriptFromSimpleMessages(
              canonicalComplete
                ? [
                    { role: "user", content: "strict question", turnId },
                    { role: "assistant", content: "strict canonical answer", turnId },
                  ]
                : [{ role: "user", content: "strict question", turnId }],
            ),
            has_pending_tool_calls: !canonicalComplete,
          });
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <StrictMode>
          <ThreadShell
            session={session("strict-canonical")}
            title="Strict canonical"
            onToggleSidebar={() => {}}
            onNewChat={() => {}}
          />
        </StrictMode>,
      ),
    );

    await waitFor(() => expect(screen.getByText("strict question")).toBeInTheDocument());
    act(() => {
      client._emitChat("strict-canonical", {
        event: "goal_status",
        chat_id: "strict-canonical",
        status: "running",
        started_at: 2_100,
        turn_id: turnId,
      });
      client._emitChat("strict-canonical", {
        event: "delta",
        chat_id: "strict-canonical",
        text: "strict partial",
        turn_id: turnId,
      });
    });
    await waitFor(() => expect(screen.getByText("strict partial")).toBeInTheDocument());
    client.reconcileCanonicalCompletion.mockClear();
    const reconcileAfterCommit = client.reconcileCanonicalCompletion.getMockImplementation();
    client.reconcileCanonicalCompletion.mockImplementation((...args) => {
      expect(screen.getByText("strict canonical answer")).toBeInTheDocument();
      return reconcileAfterCommit?.(...args) ?? false;
    });
    canonicalComplete = true;

    act(() => client._emitSessionUpdate("strict-canonical", "thread"));

    await waitFor(() => expect(screen.getByText("strict canonical answer")).toBeInTheDocument());
    expect(client.reconcileCanonicalCompletion).toHaveBeenCalledTimes(1);
    expect(client.canReconcileCanonicalCompletion).toHaveBeenCalled();
  });

  it("rolls back a committed candidate when the final lifecycle recheck loses", async () => {
    const client = makeClient();
    const turnId = "turn-layout-recheck";
    let historyCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes("websocket%3Alayout-recheck/webui-thread")) {
          historyCalls += 1;
          return httpJson({
            ...transcriptFromSimpleMessages(
              historyCalls === 1
                ? [{ role: "user", content: "layout question", turnId }]
                : [
                    { role: "user", content: "layout question", turnId },
                    { role: "assistant", content: "layout canonical answer", turnId },
                  ],
            ),
            has_pending_tool_calls: historyCalls === 1,
          });
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("layout-recheck")}
          title="Layout recheck"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText("layout question")).toBeInTheDocument());
    act(() => {
      client._emitChat("layout-recheck", {
        event: "goal_status",
        chat_id: "layout-recheck",
        status: "running",
        started_at: 2_200,
        turn_id: turnId,
      });
      client._emitChat("layout-recheck", {
        event: "delta",
        chat_id: "layout-recheck",
        text: "layout partial",
        turn_id: turnId,
      });
    });
    await waitFor(() => expect(screen.getByText("layout partial")).toBeInTheDocument());

    const reconcileAfterReject = client.reconcileCanonicalCompletion.getMockImplementation();
    client.reconcileCanonicalCompletion
      .mockImplementationOnce(() => false)
      .mockImplementation((...args) => reconcileAfterReject?.(...args) ?? false);

    act(() => client._emitSessionUpdate("layout-recheck", "thread"));

    await waitFor(() => expect(historyCalls).toBe(2));
    await waitFor(() =>
      expect(client.reconcileCanonicalCompletion).toHaveBeenCalledTimes(1),
    );
    expect(screen.getByText("layout partial")).toBeInTheDocument();
    expect(screen.queryByText("layout canonical answer")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Stop response" })).toBeInTheDocument();

    act(() => client._emitSessionUpdate("layout-recheck", "thread"));

    await waitFor(() => expect(historyCalls).toBe(3));
    await waitFor(() => expect(screen.getByText("layout canonical answer")).toBeInTheDocument());
    expect(screen.queryByText("layout partial")).not.toBeInTheDocument();
    expect(client.reconcileCanonicalCompletion).toHaveBeenCalledTimes(2);
  });

  it("accepts the first reconnect refresh after switching away and back", async () => {
    const client = makeClient();
    const oldTurnId = "turn-old";
    let newTurnId = "";
    let chatACalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Achat-version-a/webui-thread")) {
          chatACalls += 1;
          const rows = chatACalls <= 2
            ? [
                { role: "user" as const, content: "old question", turnId: oldTurnId },
                { role: "assistant" as const, content: "old answer", turnId: oldTurnId },
              ]
            : [
                { role: "user" as const, content: "old question", turnId: oldTurnId },
                { role: "assistant" as const, content: "old answer", turnId: oldTurnId },
                { role: "user" as const, content: "new question", turnId: newTurnId },
                {
                  role: "assistant" as const,
                  content: "partial answer completed",
                  turnId: newTurnId,
                },
              ];
          return httpJson({
            ...transcriptFromSimpleMessages(rows),
            active_turn_id: null, has_pending_tool_calls: false,
          });
        }
        if (url.includes("websocket%3Achat-version-b/webui-thread")) {
          return httpJson(transcriptFromSimpleMessages([
            { role: "user", content: "other chat" },
          ]));
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );
    const view = (chatId: string) => wrap(
      client,
      <ThreadShell
        session={session(chatId)}
        title={`Chat ${chatId}`}
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
      />,
    );
    const { rerender } = render(view("chat-version-a"));

    await waitFor(() => expect(screen.getByText(replyText("old answer"))).toBeInTheDocument());
    act(() => client._emitSessionUpdate("chat-version-a"));
    await waitFor(() => expect(chatACalls).toBe(2));

    fireEvent.change(screen.getByRole("textbox", { name: "Message input" }), {
      target: { value: "new question" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expect(client.sendMessage).toHaveBeenCalledTimes(1));
    newTurnId = (
      client.sendMessage.mock.calls[0]?.[3] as { turnId?: string } | undefined
    )?.turnId ?? "";
    expect(newTurnId).not.toBe("");
    act(() => {
      client._emitChat("chat-version-a", {
        event: "goal_status",
        chat_id: "chat-version-a",
        status: "running",
        started_at: 2_000,
        turn_id: newTurnId,
      });
      client._emitChat("chat-version-a", {
        event: "delta",
        chat_id: "chat-version-a",
        text: "partial answer",
        turn_id: newTurnId,
      });
    });
    await waitFor(() => expect(screen.getByText("partial answer")).toBeInTheDocument());

    rerender(view("chat-version-b"));
    await waitFor(() => expect(screen.getByText("other chat")).toBeInTheDocument());
    rerender(view("chat-version-a"));
    await waitFor(() => expect(chatACalls).toBe(3));
    expect(screen.getByText("partial answer")).toBeInTheDocument();
    expect(screen.queryByText("partial answer completed")).not.toBeInTheDocument();

    act(() => client._emitStatus("reconnecting"));
    act(() => client._emitStatus("open"));

    await waitFor(() => expect(chatACalls).toBe(4));
    await waitFor(() =>
      expect(screen.getByText("partial answer completed")).toBeInTheDocument(),
    );
    expect(screen.queryByText("partial answer")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Stop response" })).not.toBeInTheDocument();
  });

  it("does not let an older completed snapshot clear a run that starts in flight", async () => {
    const client = makeClient();
    const oldTurnId = "turn-before-refresh";
    let historyCalls = 0;
    let resolveRefresh:
      | ((value: { ok: boolean; status: number; json: () => Promise<unknown> }) => void)
      | null = null;
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (!url.includes("websocket%3Arun-generation-chat/webui-thread")) {
          return Promise.resolve({
            ok: false,
            status: 404,
            json: async () => ({}),
          });
        }
        historyCalls += 1;
        if (historyCalls === 1) {
          return Promise.resolve(httpJson(transcriptFromSimpleMessages([
            { role: "user", content: "old question", turnId: oldTurnId },
            { role: "assistant", content: "old answer", turnId: oldTurnId },
          ])));
        }
        return new Promise((resolve) => {
          resolveRefresh = resolve;
        });
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("run-generation-chat")}
          title="Run generation chat"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText(replyText("old answer"))).toBeInTheDocument());
    act(() => client._emitSessionUpdate("run-generation-chat", "thread"));
    await waitFor(() => expect(historyCalls).toBe(2));

    const newTurnId = "turn-started-during-refresh";
    act(() => {
      client._emitChat("run-generation-chat", {
        event: "goal_status",
        chat_id: "run-generation-chat",
        status: "running",
        started_at: 3_000,
        turn_id: newTurnId,
      });
    });
    const input = screen.getByRole("textbox", { name: "Message input" });
    fireEvent.change(input, { target: { value: "queued for the new run" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(client.sendMessage).not.toHaveBeenCalled();

    await act(async () => {
      resolveRefresh?.(httpJson({
        ...transcriptFromSimpleMessages([
          { role: "user", content: "old question", turnId: oldTurnId },
          { role: "assistant", content: "old answer", turnId: oldTurnId },
        ]),
        active_turn_id: null, has_pending_tool_calls: false,
      }));
      await Promise.resolve();
    });

    expect(screen.getByRole("button", { name: "Stop response" })).toBeInTheDocument();
    expect(client.sendMessage).not.toHaveBeenCalled();
  });

  it("fences websocket frames that arrive after canonical completion", async () => {
    const client = makeClient();
    const turnId = "turn-http-won";
    let historyCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Alate-frame-chat/webui-thread")) {
          historyCalls += 1;
          return httpJson({
            ...transcriptFromSimpleMessages(
              historyCalls === 1
                ? [{ role: "user", content: "question", turnId }]
                : [
                    { role: "user", content: "question", turnId },
                    { role: "assistant", content: "canonical complete answer", turnId },
                  ],
            ),
            active_turn_id: null, has_pending_tool_calls: false,
          });
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("late-frame-chat")}
          title="Late frame chat"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText("question")).toBeInTheDocument());
    act(() => {
      client._emitChat("late-frame-chat", {
        event: "goal_status",
        chat_id: "late-frame-chat",
        status: "running",
        started_at: 4_000,
        turn_id: turnId,
      });
      client._emitChat("late-frame-chat", {
        event: "delta",
        chat_id: "late-frame-chat",
        text: "partial",
        turn_id: turnId,
      });
    });
    await waitFor(() => expect(screen.getByText("partial")).toBeInTheDocument());

    act(() => client._emitSessionUpdate("late-frame-chat", "thread"));
    await waitFor(() =>
      expect(screen.getByText("canonical complete answer")).toBeInTheDocument(),
    );

    act(() => {
      client._emitChat("late-frame-chat", {
        event: "delta",
        chat_id: "late-frame-chat",
        text: " delayed duplicate",
        turn_id: turnId,
      });
      client._emitChat("late-frame-chat", {
        event: "turn_end",
        chat_id: "late-frame-chat",
        turn_id: turnId,
      });
      client._emitSessionUpdate("late-frame-chat");
    });

    await waitFor(() => expect(historyCalls).toBe(3));
    expect(screen.getAllByText("canonical complete answer")).toHaveLength(1);
    expect(screen.queryByText(" delayed duplicate")).not.toBeInTheDocument();
    expect(screen.queryByText("canonical complete answer delayed duplicate")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Stop response" })).not.toBeInTheDocument();
  });

  it("refreshes and checks the receipt when a notification reopens the visible chat", async () => {
    const client = makeClient();
    vi.spyOn(client, "hasUnknownMessageSend").mockReturnValue(true);
    let reads = 0;
    installMobileRuntime({
      transport: {},
      request: async ({ operation }) => {
        if (operation !== "mobile_thread") throw new Error("Unexpected read");
        reads++;
        const body = {
          ...transcriptFromSimpleMessages([
            { role: "user", content: "question", turnId: "mobile-turn" },
            ...(reads > 1 ? [{ role: "assistant" as const, content: "mobile result", turnId: "mobile-turn" }] : []),
          ]),
          active_turn_id: null, has_pending_tool_calls: false,
        };
        return { requestId: reads, status: 200, headers: {}, bodyBase64: btoa(JSON.stringify(body)) };
      },
    } as MobileRuntime);
    try {
      render(wrap(client, <ThreadShell session={session("mobile-chat")} title="Mobile"
        onToggleSidebar={() => {}} onNewChat={() => {}} />));
      await screen.findByText("question");
      vi.mocked(client.attach).mockClear();
      act(() => { window.dispatchEvent(new CustomEvent("kohaku-task-open", { detail: "other" })); });
      expect(client.attach).not.toHaveBeenCalled();
      act(() => { window.dispatchEvent(new CustomEvent("kohaku-task-open", { detail: "mobile-chat" })); });
      expect(client.attach).toHaveBeenCalledWith("mobile-chat");
      await screen.findByText("mobile result");
    } finally {
      resetMobileRuntime();
    }
  });

  it("does not revive a canonically completed run after switching chats", async () => {
    const client = makeClient();
    const turnId = "turn-visibility-complete";
    let chatACalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Avisibility-complete-a/webui-thread")) {
          chatACalls += 1;
          return httpJson({
            ...transcriptFromSimpleMessages(
              chatACalls === 1
                ? [{ role: "user", content: "question", turnId }]
                : [
                    { role: "user", content: "question", turnId },
                    { role: "assistant", content: "completed while hidden", turnId },
                  ],
            ),
            active_turn_id: null, has_pending_tool_calls: false,
          });
        }
        if (url.includes("websocket%3Avisibility-complete-b/webui-thread")) {
          return httpJson(transcriptFromSimpleMessages([
            { role: "user", content: "other thread" },
          ]));
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );
    const view = (chatId: string) => wrap(
      client,
      <ThreadShell
        session={session(chatId)}
        title={`Chat ${chatId}`}
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
      />,
    );
    const { rerender } = render(view("visibility-complete-a"));

    await waitFor(() => expect(screen.getByText("question")).toBeInTheDocument());
    act(() => {
      client._emitChat("visibility-complete-a", {
        event: "goal_status",
        chat_id: "visibility-complete-a",
        status: "running",
        started_at: 5_000,
        turn_id: turnId,
      });
    });
    expect(screen.getByRole("button", { name: "Stop response" })).toBeInTheDocument();

    act(() => client._emitSessionUpdate("visibility-complete-a", "thread"));
    await waitFor(() => expect(screen.getByText(replyText("completed while hidden"))).toBeInTheDocument());
    expect(screen.queryByRole("button", { name: "Stop response" })).not.toBeInTheDocument();
    expect(client.getRunStartedAt("visibility-complete-a")).toBeNull();

    rerender(view("visibility-complete-b"));
    await waitFor(() => expect(screen.getByText("other thread")).toBeInTheDocument());
    rerender(view("visibility-complete-a"));
    await waitFor(() => expect(screen.getByText(replyText("completed while hidden"))).toBeInTheDocument());
    expect(screen.queryByRole("button", { name: "Stop response" })).not.toBeInTheDocument();
  });

  it("uses explicit completion ids when a completed turn has no assistant row", async () => {
    const client = makeClient();
    const turnId = "turn-empty-answer";
    let historyCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes("websocket%3Aempty-answer/webui-thread")) {
          historyCalls += 1;
          return httpJson({
            ...transcriptFromSimpleMessages([
              { role: "user", content: "stop", turnId },
            ]),
            has_pending_tool_calls: historyCalls === 1,
            completed_turn_ids: historyCalls === 1 ? [] : [turnId],
          });
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );
    render(
      wrap(
        client,
        <ThreadShell
          session={session("empty-answer")}
          title="Empty answer"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText("stop")).toBeInTheDocument());
    act(() => {
      client._emitChat("empty-answer", {
        event: "goal_status",
        chat_id: "empty-answer",
        status: "running",
        started_at: 5_000,
        turn_id: turnId,
      });
    });
    expect(screen.getByRole("button", { name: "Stop response" })).toBeInTheDocument();

    act(() => client._emitSessionUpdate("empty-answer", "thread"));

    await waitFor(() => expect(historyCalls).toBe(2));
    await waitFor(() => expect(client.reconcileCanonicalCompletion).toHaveBeenCalledWith(
      "empty-answer",
      expect.any(Number),
      expect.arrayContaining([turnId]),
      expect.objectContaining({
        observedTurnIds: [turnId],
        hasPendingToolCalls: false,
      }),
    ));
    expect(screen.queryByRole("button", { name: "Stop response" })).not.toBeInTheDocument();
  });

  it("converges after reconnecting before the first assistant delta", async () => {
    const client = makeClient();
    let historyCalls = 0;
    const turnId = "turn-resume-before-delta";
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Abefore-delta-chat/webui-thread")) {
          historyCalls += 1;
          const transcript = transcriptFromSimpleMessages(
            historyCalls === 1
              ? [{ role: "user", content: "question", turnId }]
              : [
                  { role: "user", content: "question", turnId },
                  {
                    role: "assistant",
                    content: historyCalls === 2
                      ? "missed prefix"
                      : "missed prefix resumed suffix",
                    turnId,
                  },
                ],
          );
          return httpJson({
            ...transcript,
            has_pending_tool_calls: historyCalls === 2,
          });
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("before-delta-chat")}
          title="Before delta chat"
          onToggleSidebar={() => {}}
          onGoHome={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText("question")).toBeInTheDocument());
    act(() => {
      client._emitChat("before-delta-chat", {
        event: "goal_status",
        chat_id: "before-delta-chat",
        status: "running",
        started_at: 1_700,
        turn_id: turnId,
      });
    });
    const input = screen.getByRole("textbox", { name: "Message input" });
    fireEvent.change(input, { target: { value: "queued guidance" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(client.sendMessage).not.toHaveBeenCalled();

    act(() => client._emitStatus("reconnecting"));
    act(() => client._emitStatus("open"));
    await waitFor(() => expect(historyCalls).toBe(2));
    expect(screen.queryByText("missed prefix")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Stop response" })).toBeInTheDocument();
    expect(client.sendMessage).not.toHaveBeenCalled();

    act(() => {
      client._emitChat("before-delta-chat", {
        event: "delta",
        chat_id: "before-delta-chat",
        text: "resumed suffix",
        turn_id: turnId,
      });
    });
    await waitFor(() => expect(screen.getByText("resumed suffix")).toBeInTheDocument());

    act(() => client._emitStatus("reconnecting"));
    act(() => client._emitStatus("open"));
    await waitFor(() => expect(historyCalls).toBe(3));
    await waitFor(() =>
      expect(screen.getByText("missed prefix resumed suffix")).toBeInTheDocument(),
    );
    expect(screen.queryByText("resumed suffix")).not.toBeInTheDocument();
    expect(client.sendMessage).not.toHaveBeenCalled();
    expect(screen.getByText("queued guidance")).toBeInTheDocument();
  });

  it("keeps the live answer cursor when a resumed turn is still running", async () => {
    const client = makeClient();
    let historyCalls = 0;
    const turnId = "turn-active-resume";
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Aactive-resume-chat/webui-thread")) {
          historyCalls += 1;
          const transcript = transcriptFromSimpleMessages(
            historyCalls === 1
              ? [{ role: "user", content: "question", turnId }]
              : [
                  { role: "user", content: "question", turnId },
                  {
                    role: "assistant",
                    content: historyCalls === 2
                      ? "partial answer missed"
                      : "partial answer missed resumed",
                    turnId,
                  },
                ],
          );
          return httpJson(
            historyCalls === 1
              ? transcript
              : { ...transcript, has_pending_tool_calls: historyCalls === 2 },
          );
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("active-resume-chat")}
          title="Active resume chat"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText("question")).toBeInTheDocument());
    act(() => {
      client._emitChat("active-resume-chat", {
        event: "goal_status",
        chat_id: "active-resume-chat",
        status: "running",
        started_at: 1_700,
        turn_id: turnId,
      });
      client._emitChat("active-resume-chat", {
        event: "delta",
        chat_id: "active-resume-chat",
        text: "partial answer",
        turn_id: turnId,
      });
    });
    await waitFor(() => expect(screen.getByText("partial answer")).toBeInTheDocument());
    const input = screen.getByRole("textbox", { name: "Message input" });
    fireEvent.change(input, { target: { value: "queued guidance" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(screen.getByText("queued guidance")).toBeInTheDocument();
    expect(client.sendMessage).not.toHaveBeenCalled();

    act(() => client._emitStatus("reconnecting"));
    expect(client.sendMessage).not.toHaveBeenCalled();
    act(() => client._emitStatus("open"));
    await waitFor(() => expect(historyCalls).toBe(2));
    expect(client.sendMessage).not.toHaveBeenCalled();

    act(() => {
      client._emitChat("active-resume-chat", {
        event: "delta",
        chat_id: "active-resume-chat",
        text: " resumed",
        turn_id: turnId,
      });
    });

    await waitFor(() => expect(screen.getByText("partial answer resumed")).toBeInTheDocument());
    expect(screen.queryByText(" resumed")).not.toBeInTheDocument();
    expect(client.sendMessage).not.toHaveBeenCalled();

    act(() => client._emitStatus("reconnecting"));
    expect(client.sendMessage).not.toHaveBeenCalled();
    act(() => client._emitStatus("open"));

    await waitFor(() => expect(historyCalls).toBe(3));
    await waitFor(() =>
      expect(screen.getByText("partial answer missed resumed")).toBeInTheDocument(),
    );
    expect(screen.queryByText("partial answer resumed")).not.toBeInTheDocument();
    expect(client.sendMessage).not.toHaveBeenCalled();
    expect(screen.getByText("queued guidance")).toBeInTheDocument();
  });

  it.each(["admitted", "refused"] as const)("shows a queued steer once when it is %s", async (outcome) => {
    const client = makeClient();
    const chatId = `timing-chat-${outcome}`;
    const turnId = "turn-active-timing";
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes(`websocket%3A${chatId}/webui-thread`)) {
          return httpJson(transcriptFromSimpleMessages([{
            role: "user",
            content: "research this",
            turnId,
          }]));
        }
        return { ok: false, status: 404, json: async () => ({}) };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session(chatId)}
          title="Timing chat"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText("research this")).toBeInTheDocument());
    act(() => {
      client._emitChat(chatId, {
        event: "goal_status",
        chat_id: chatId,
        status: "running",
        started_at: Date.now() / 1000 - 215,
        turn_id: turnId,
      });
      client._emitChat(chatId, {
        event: "message",
        chat_id: chatId,
        kind: "progress",
        text: "web_search()",
        turn_id: turnId,
      });
      client._emitChat(chatId, {
        event: "message",
        chat_id: chatId,
        text: "Continuing the search.",
        latency_ms: 1_000,
        turn_id: turnId,
      });
    });

    await waitFor(() => expect(screen.getByText("Continuing the search.")).toBeInTheDocument());
    const input = screen.getByRole("textbox", { name: "Message input" });
    const guidance = "Use the short answer format.";
    const followUp = "Include one example.";
    fireEvent.change(input, { target: { value: guidance } });
    fireEvent.keyDown(input, { key: "Enter" });
    fireEvent.keyDown(input, { key: "Enter" });
    if (outcome === "admitted") {
      fireEvent.change(input, { target: { value: followUp } });
      fireEvent.keyDown(input, { key: "Enter" });
    }
    expect(client.sendMessage).not.toHaveBeenCalled();
    const guidanceRow = within(screen.getByRole("group", { name: "Queued guidance" }))
      .getByText(guidance).closest<HTMLElement>("[data-queued-prompt-row='true']")!;
    fireEvent.click(within(guidanceRow).getByRole("button", { name: "Steer", exact: true }));

    await waitFor(() => expect(client.sendMessage).toHaveBeenCalledWith(
      chatId,
      guidance,
      undefined,
      expect.objectContaining({ requestIntent: "steer", targetTurnId: turnId }),
    ));
    const steerTurnId = client.sendMessage.mock.calls.at(-1)?.[3]?.turnId;
    expect(typeof steerTurnId).toBe("string");

    expect(guidanceRow).not.toBeInTheDocument();
    expect(screen.getByText(guidance)).toBeInTheDocument();
    if (outcome === "refused") {
      await act(async () => client._emitChat(chatId, {
        event: "error",
        chat_id: chatId,
        turn_id: steerTurnId,
        detail: "not_admitted",
        reason: "steering_target_changed",
      }));
      const restoredQueue = within(screen.getByRole("group", { name: "Queued guidance" }));
      expect(restoredQueue.getByText(guidance)).toBeInTheDocument();
      expect(restoredQueue.getByRole("button", { name: "Edit guidance" })).toBeEnabled();
      expect(restoredQueue.getByRole("button", { name: "Steer", exact: true })).toBeEnabled();
      expect(screen.getAllByText(guidance)).toHaveLength(1);
      return;
    }

    const remainingQueue = within(screen.getByRole("group", { name: "Queued guidance" }));
    expect(remainingQueue.getByText(followUp)).toBeInTheDocument();
    expect(remainingQueue.queryByText("Awaiting confirmation")).not.toBeInTheDocument();
    expect(remainingQueue.getByRole("button", { name: "Edit guidance" })).toBeEnabled();
    await act(async () => client._emitChat(chatId, {
      event: "message_admitted",
      chat_id: chatId,
      turn_id: steerTurnId,
      attempt_id: steerTurnId,
      active_turn_id: turnId,
      starts_turn: false,
    }));

    expect(remainingQueue.queryByText(guidance)).not.toBeInTheDocument();
    expect(screen.getByText(guidance)).toBeInTheDocument();
    expect(screen.getByRole("status", { name: /^Working(?: · |$)/ })).toBeInTheDocument();
    expect(screen.queryByText("Worked for 1s")).not.toBeInTheDocument();
    expect(screen.queryByRole("status", { name: /^Thinking for / })).not.toBeInTheDocument();
  });

  it("refreshes the current thread when the page returns to the foreground", async () => {
    const client = makeClient();
    let historyCalls = 0;
    const turnId = "turn-visible-chat";
    const visibilityDescriptor = Object.getOwnPropertyDescriptor(document, "visibilityState");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Avisible-chat/webui-thread")) {
          historyCalls += 1;
          return httpJson({
            ...transcriptFromSimpleMessages(
              historyCalls === 1
                ? [{ role: "user", content: "question", turnId }]
                : [
                    { role: "user", content: "question", turnId },
                    {
                      role: "assistant",
                      content: "answer completed in background",
                      turnId,
                    },
                  ],
            ),
            has_pending_tool_calls: historyCalls === 1,
            completed_turn_ids: historyCalls === 1 ? [] : [turnId],
          });
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    try {
      render(
        wrap(
          client,
          <ThreadShell
            session={session("visible-chat")}
            title="Visible chat"
            onToggleSidebar={() => {}}
            onNewChat={() => {}}
          />,
        ),
      );
      await waitFor(() => expect(screen.getByText("question")).toBeInTheDocument());
      expect(historyCalls).toBe(1);
      act(() => {
        client._emitChat("visible-chat", {
          event: "goal_status",
          chat_id: "visible-chat",
          status: "running",
          started_at: 6_000,
          turn_id: turnId,
        });
      });

      act(() => {
        setDocumentVisibility("hidden");
      });
      expect(historyCalls).toBe(1);

      await act(async () => {
        setDocumentVisibility("visible");
        await Promise.resolve();
      });

      await waitFor(() => expect(historyCalls).toBe(2));
      await waitFor(() =>
        expect(screen.getByText("answer completed in background")).toBeInTheDocument(),
      );
    } finally {
      restoreDocumentVisibility(visibilityDescriptor);
    }
  });

  it("does not refresh an idle thread for visibility notifications", async () => {
    const client = makeClient();
    let historyCalls = 0;
    const visibilityDescriptor = Object.getOwnPropertyDescriptor(document, "visibilityState");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes("websocket%3Aidle-visible-chat/webui-thread")) {
          historyCalls += 1;
          return httpJson(transcriptFromSimpleMessages([
            { role: "assistant", content: "settled answer" },
          ]));
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    try {
      render(
        wrap(
          client,
          <ThreadShell
            session={session("idle-visible-chat")}
            title="Idle visible chat"
            onToggleSidebar={() => {}}
            onNewChat={() => {}}
          />,
        ),
      );
      await waitFor(() => expect(screen.getByText(replyText("settled answer"))).toBeInTheDocument());

      act(() => document.dispatchEvent(new Event("visibilitychange")));
      act(() => {
        setDocumentVisibility("hidden");
      });
      await act(async () => {
        setDocumentVisibility("visible");
        await Promise.resolve();
      });

      expect(historyCalls).toBe(1);
    } finally {
      restoreDocumentVisibility(visibilityDescriptor);
    }
  });

  it("retries a failed hydration when the page returns to the foreground", async () => {
    const client = makeClient();
    let historyCalls = 0;
    const visibilityDescriptor = Object.getOwnPropertyDescriptor(document, "visibilityState");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes("websocket%3Aretry-visible-chat/webui-thread")) {
          historyCalls += 1;
          if (historyCalls === 1) {
            return {
              ok: false,
              status: 500,
              json: async () => ({}),
            };
          }
          return httpJson(transcriptFromSimpleMessages([
            { role: "assistant", content: "recovered answer" },
          ]));
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    try {
      // Flush the failed response before sending the foreground event.
      await act(async () => {
        render(
          wrap(
            client,
            <ThreadShell
              session={session("retry-visible-chat")}
              title="Retry visible chat"
              onToggleSidebar={() => {}}
              onNewChat={() => {}}
            />,
          ),
        );
      });
      expect(historyCalls).toBe(1);

      act(() => {
        setDocumentVisibility("hidden");
      });
      await act(async () => {
        setDocumentVisibility("visible");
        await Promise.resolve();
      });

      await waitFor(() => expect(historyCalls).toBe(2));
      expect(await screen.findByText("recovered answer")).toBeInTheDocument();
    } finally {
      restoreDocumentVisibility(visibilityDescriptor);
    }
  });

  it("does not refetch thread history on turn_end", async () => {
    const client = makeClient();
    let historyCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Achat-a/webui-thread")) {
          historyCalls += 1;
          return httpJson(
            transcriptFromSimpleMessages(
              historyCalls === 1
                ? [{ role: "user", content: "question" }]
                : [
                    { role: "user", content: "question" },
                    { role: "assistant", content: "canonical markdown answer" },
                  ],
            ),
          );
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-a")}
          title="Chat chat-a"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText("question")).toBeInTheDocument());
    await act(async () => {
      client._emitChat("chat-a", {
        event: "delta",
        chat_id: "chat-a",
        text: "live half-parsed | markdown",
      });
      client._emitChat("chat-a", {
        event: "turn_end",
        chat_id: "chat-a",
      });
    });

    await waitFor(() => expect(screen.getByText("live half-parsed | markdown")).toBeInTheDocument());
    expect(screen.queryByText("canonical markdown answer")).not.toBeInTheDocument();
    expect(historyCalls).toBe(1);
  });

  it.each([true, false])("keeps the stopped turn after reload with output=%s", async (withOutput) => {
    await preloadMarkdownText();
    const client = makeClient();
    const chatId = "stopped-output";
    const turnId = "turn-stopped-output";
    const partial = "The result is inconclusive because";
    const answer = `${partial} the evidence remains`;
    const stamp = { chat_id: chatId, turn_id: turnId };
    const prompt = { role: "user" as const, content: "Assess the evidence", turnId };
    let reloaded = false;
    vi.mocked(fetch).mockImplementation(async (input) => {
      if (!String(input).includes(`websocket%3A${chatId}/webui-thread`)) {
        return new Response(null, { status: 404 });
      }
      const history = transcriptFromSimpleMessages([
        prompt, ...(reloaded && withOutput ? [{ role: "assistant" as const, content: answer, turnId }] : []),
      ]);
      if (reloaded) history.messages.push({
        id: "saved-stop", role: "system", kind: "run_stopped", content: "",
        turnId, turnPhase: "complete", createdAt: 1002,
      });
      return httpJson(history);
    });
    const openThread = (threadClient: ReturnType<typeof makeClient>) => render(wrap(
      threadClient, <ThreadShell session={session(chatId)} title="Stop display" onToggleSidebar={() => {}} />,
    ));
    const view = openThread(client);
    await screen.findByText(prompt.content);
    act(() => {
      client._emitChat(chatId, { ...stamp, event: "goal_status", status: "running", started_at: Date.now() / 1000 });
      if (withOutput) client._emitChat(chatId, { ...stamp, event: "delta", text: partial });
    });
    if (withOutput) await screen.findByText(replyText(partial));
    fireEvent.click(screen.getByRole("button", { name: "Stop response" }));

    act(() => client._emitChat(chatId, {
      event: "message", chat_id: chatId, kind: "stop_status", stop_turn_id: turnId, text: "Stop pending",
    }));
    expect(screen.getByText("Stop pending")).toBeVisible();
    if (withOutput) expect(screen.getByText(replyText(partial))).toBeVisible();

    act(() => {
      if (withOutput) client._emitChat(chatId, { ...stamp, event: "delta", text: " the evidence remains" });
      client._emitChat(chatId, { ...stamp, event: "stream_end" });
      client._emitChat(chatId, { ...stamp, event: "turn_end", outcome: "cancelled" });
    });
    const assertStopped = async () => {
      const stopped = await screen.findByText("Run stopped");
      expect(screen.getAllByText("Run stopped")).toHaveLength(1);
      if (withOutput) {
        const output = screen.getByText(replyText(answer));
        expect(output.compareDocumentPosition(stopped) & Node.DOCUMENT_POSITION_FOLLOWING)
          .toBe(Node.DOCUMENT_POSITION_FOLLOWING);
      } else {
        expect(document.querySelector("[data-assistant-selectable]")).toBeNull();
      }
    };
    await assertStopped();
    expect(screen.queryByText("Stop pending")).toBeNull();

    view.unmount();
    reloaded = true;
    const nextClient = makeClient();
    openThread(nextClient);
    await assertStopped();
    fireEvent.change(screen.getByRole("textbox", { name: "Message input" }), {
      target: { value: "Continue the assessment" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    expectSendMessageWithTurn(nextClient, chatId, "Continue the assessment");
  });

  it("keeps one uncertain user row and its details when canonical history echoes the attempt", async () => {
    const client = makeClient();
    const content = "check uncertain history";
    let historyCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes("websocket%3Auncertain-history/webui-thread")) {
          historyCalls += 1;
          return httpJson(transcriptFromSimpleMessages(
            historyCalls === 1
              ? []
              : [{ role: "user", content, turnId: String(client.sendMessage.mock.calls[0]?.[3]?.turnId ?? "") }],
          ));
        }
        return { ok: false, status: 404, json: async () => ({}) };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("uncertain-history")}
          title="Uncertain history"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(historyCalls).toBe(1));
    fireEvent.change(screen.getByLabelText("Message input"), { target: { value: content } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expectSendMessageWithTurn(client, "uncertain-history", content));
    const sendOptions = client.sendMessage.mock.calls[0]?.[3] as { turnId?: string } | undefined;
    expect(sendOptions?.turnId).toBeTruthy();

    vi.useFakeTimers();
    try {
      act(() => client._emitError({
        kind: "connection_closed",
        chatId: "uncertain-history",
        turnId: sendOptions!.turnId!,
      }));
      expect(screen.queryByRole("button", { name: /Awaiting confirmation/ })).toBeNull();
      act(() => { vi.advanceTimersByTime(15_000); });
    } finally {
      vi.useRealTimers();
    }
    const status = screen.getByRole("button", { name: /Awaiting confirmation/ });
    expect(status).toBeInTheDocument();

    act(() => client._emitSessionUpdate("uncertain-history", "thread"));
    await waitFor(() => expect(historyCalls).toBe(2));
    await waitFor(() => expect(screen.getAllByText(content)).toHaveLength(1));

    const retainedStatus = screen.getByRole("button", {
      name: "Awaiting confirmation",
    });
    fireEvent.focus(retainedStatus);
    expect(await screen.findByRole("tooltip")).toHaveTextContent(
      "The server may already have received this message",
    );
    expect(client.sendMessage).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("keeps rendered media mounted for metadata-only session updates", async () => {
    const client = makeClient();
    let historyCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Achat-a/webui-thread")) {
          historyCalls += 1;
          const thread = transcriptFromSimpleMessages([
            { role: "user", content: "question" },
            { role: "assistant", content: "answer" },
          ]);
          thread.messages[1]!.media = [{
            kind: "image",
            url: "/api/media/stable/image",
            name: "answer.png",
          }];
          return httpJson(thread);
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-a")}
          title="Chat chat-a"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText("answer")).toBeInTheDocument());
    const image = screen.getByRole("img", { name: "answer.png" });
    expect(historyCalls).toBe(1);

    await act(async () => {
      client._emitSessionUpdate("chat-a", "metadata");
    });

    expect(historyCalls).toBe(1);
    expect(screen.getByRole("img", { name: "answer.png" })).toBe(image);
  });

  it.each([
    ["~/projects/alias", "reply-first"],
    ["~/projects/alias", "event-first"],
    ["/projects/symlink-alias", "reply-first"],
    ["/projects/symlink-alias", "event-first"],
  ])("acknowledges Once %s through its canonical receipt (%s)", async (submittedPath, order) => {
    const client = makeClient();
    const fixture = onceRecoveryFixtures("/projects/canonical");
    fixture.onceResult.once_receipt.submitted_path = submittedPath;
    const acknowledged = vi.fn();
    let releaseReply!: () => void;
    const replyGate = new Promise<void>((resolve) => { releaseReply = resolve; });
    let started!: () => void;
    const startedPromise = new Promise<void>((resolve) => { started = resolve; });
    let releaseReads!: () => void;
    const readsGate = new Promise<void>((resolve) => { releaseReads = resolve; });
    let readsStarted!: () => void;
    const readsStartedPromise = new Promise<void>((resolve) => { readsStarted = resolve; });
    let replySent = false;
    let owningReads = 0;
    client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
      if (action === "workspace.access.continue") {
        return {
          workspace_scope: fixture.readyScope,
          workspace_access_request: {
            ...fixture.readyRequest,
            status: "continued",
            revision: fixture.readyRequest.revision + 1,
            can_continue: false,
          },
        } as T;
      }
      if (action !== "workspace.access.allow_once") throw new Error(`Unexpected mutation ${action}`);
      started();
      await replyGate;
      replySent = true;
      return fixture.onceResult as T;
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (!url.includes("websocket%3Achat-title/webui-thread")) return { ok: false, status: 404, json: async () => ({}) };
      if (replySent && url.includes("?view=controls")) {
        owningReads += 1;
        if (owningReads === 2) readsStarted();
        await readsGate;
      }
      return httpJson({
        ...folderAccessThreadFixture,
        workspace_scope: replySent ? fixture.readyScope : fixture.initialScope,
        workspace_access_request: replySent ? fixture.readyRequest : folderAccessRequestFixture,
        workspace_permissions: replySent ? fixture.readyPermissions : fixture.initialPermissions,
      });
    }));
    const workspaces = managedRecoveryWorkspaces();
    workspaces.default_scope = fixture.initialScope;
    workspaces.controls.permission_v2 = true;
    render(wrap(client, <ThreadShell
      session={{ ...session("chat-title"), workspaceScope: fixture.initialScope }}
      title="Chat chat-title" onToggleSidebar={() => {}}
      workspaceScope={fixture.initialScope} workspaces={workspaces}
      onRefreshWorkspaces={async () => {}} onWorkspaceScopeAcknowledged={acknowledged}
    />));
    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), { target: { value: submittedPath } });
    fireEvent.click(screen.getByRole("button", { name: "Allow once and use folder" }));
    await act(async () => { await startedPromise; });
    const emit = () => client._emitSessionUpdate("chat-title", "metadata",
      fixture.readyScope, fixture.readyRequest, fixture.readyPermissions);
    if (order === "event-first") {
      act(() => { emit(); emit(); });
      expect(acknowledged).not.toHaveBeenCalled();
      expect(screen.queryByRole("heading", { name: "Ready to continue" })).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Allow once and use folder" })).toBeDisabled();
    }
    await act(async () => { releaseReply(); });
    await waitFor(() => {
      expect(acknowledged).toHaveBeenCalledTimes(1);
      expect(acknowledged).toHaveBeenCalledWith(fixture.readyScope);
    });
    await act(async () => { await readsStartedPromise; });
    expect(screen.getByRole("button", { name: "Continue task" })).toBeDisabled();
    act(() => { emit(); emit(); });
    expect(owningReads).toBe(2);
    await act(async () => { releaseReads(); });
    await waitFor(() => expect(client.requestMutation).toHaveBeenCalledWith(
      "workspace.access.continue",
      {
        chat_id: "chat-title",
        access_request_id: fixture.readyRequest.access_request_id,
        expected_revision: fixture.readyRequest.revision,
      },
      20_000,
    ));
    await waitFor(() => {
      expect(screen.queryByRole("heading", { name: "Ready to continue" })).not.toBeInTheDocument();
      expect(screen.queryByRole("heading", { name: "Task continued" })).not.toBeInTheDocument();
    });
    expect(client.requestMutation).toHaveBeenCalledTimes(2);
    expect(client.requestMutation).toHaveBeenCalledWith("workspace.access.allow_once",
      expect.objectContaining({ path: submittedPath }), 20_000);
    expect(client.sendMessage).not.toHaveBeenCalled();
  });

  it("keeps the chat Working in workspace unchanged when Once approves a separate folder", async () => {
    const client = makeClient();
    const fixture = onceRecoveryFixtures("/projects/one-time-check");
    const unchangedScope = fixture.initialScope;
    fixture.onceResult.workspace_scope = unchangedScope;
    const acknowledged = vi.fn();
    let replySent = false;
    client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
      if (action === "workspace.access.allow_once") {
        replySent = true;
        return fixture.onceResult as T;
      }
      if (action === "workspace.access.continue") {
        return {
          workspace_scope: unchangedScope,
          workspace_access_request: {
            ...fixture.readyRequest,
            status: "continued",
            revision: fixture.readyRequest.revision + 1,
            can_continue: false,
          },
        } as T;
      }
      throw new Error(`Unexpected mutation ${action}`);
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (!url.includes("websocket%3Achat-title/webui-thread")) {
        return { ok: false, status: 404, json: async () => ({}) };
      }
      return httpJson({
        ...folderAccessThreadFixture,
        workspace_scope: unchangedScope,
        workspace_access_request: replySent ? fixture.readyRequest : folderAccessRequestFixture,
        workspace_permissions: replySent ? fixture.readyPermissions : fixture.initialPermissions,
      });
    }));
    const workspaces = managedRecoveryWorkspaces();
    workspaces.default_scope = unchangedScope;
    workspaces.controls.permission_v2 = true;
    render(wrap(client, <ThreadShell
      session={{ ...session("chat-title"), workspaceScope: unchangedScope }}
      title="Chat chat-title" onToggleSidebar={() => {}}
      workspaceScope={unchangedScope} workspaces={workspaces}
      onRefreshWorkspaces={async () => {}} onWorkspaceScopeAcknowledged={acknowledged}
    />));
    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), {
      target: { value: "/projects/one-time-check" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Allow once and use folder" }));
    await waitFor(() => expect(client.requestMutation).toHaveBeenCalledWith(
      "workspace.access.continue",
      {
        chat_id: "chat-title",
        access_request_id: fixture.readyRequest.access_request_id,
        expected_revision: fixture.readyRequest.revision,
      },
      20_000,
    ));
    expect(acknowledged).toHaveBeenCalledWith(unchangedScope);
    expect(acknowledged).not.toHaveBeenCalledWith(
      expect.objectContaining({ project_path: "/projects/one-time-check" }),
    );
    await waitFor(() => {
      expect(screen.queryByRole("heading", { name: "Ready to continue" })).not.toBeInTheDocument();
      expect(screen.queryByRole("heading", { name: "Task continued" })).not.toBeInTheDocument();
    });
  });

  it.each(["reply-path", "event-path", "unrelated-focus", "runtime", "replacement-task"])(
    "does not revive a staged Once alias after a conflicting %s", async (conflict) => {
      const client = makeClient();
      const fixture = onceRecoveryFixtures("/projects/canonical");
      fixture.onceResult.once_receipt.submitted_path = "~/projects/alias";
      const other = onceRecoveryFixtures("/projects/other-canonical");
      other.onceResult.once_receipt.submitted_path = "~/projects/alias";
      const acknowledged = vi.fn();
      let release!: () => void;
      const gate = new Promise<void>((resolve) => { release = resolve; });
      let started!: () => void;
      const startedPromise = new Promise<void>((resolve) => { started = resolve; });
      client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
        if (action !== "workspace.access.allow_once") throw new Error(`Unexpected mutation ${action}`);
        started();
        await gate;
        return (conflict === "reply-path" ? other.onceResult : fixture.onceResult) as T;
      });
      vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => (
        String(input).includes("websocket%3Achat-title/webui-thread")
          ? httpJson({ ...folderAccessThreadFixture, workspace_permissions: fixture.initialPermissions })
          : { ok: false, status: 404, json: async () => ({}) }
      )));
      const workspaces = managedRecoveryWorkspaces();
      workspaces.default_scope = fixture.initialScope;
      workspaces.controls.permission_v2 = true;
      render(wrap(client, <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: fixture.initialScope }}
        title="Chat chat-title" onToggleSidebar={() => {}}
        workspaceScope={fixture.initialScope} workspaces={workspaces}
        onRefreshWorkspaces={async () => {}} onWorkspaceScopeAcknowledged={acknowledged}
      />));
      await screen.findByRole("heading", { name: "Folder access needed" });
      fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
      fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), { target: { value: "~/projects/alias" } });
      fireEvent.click(screen.getByRole("button", { name: "Allow once and use folder" }));
      await act(async () => { await startedPromise; });
      act(() => client._emitSessionUpdate("chat-title", "metadata",
        fixture.readyScope, fixture.readyRequest, fixture.readyPermissions));
      expect(acknowledged).not.toHaveBeenCalled();
      act(() => {
        if (conflict === "event-path") client._emitSessionUpdate("chat-title", "metadata",
          other.readyScope, other.readyRequest, other.readyPermissions);
        if (conflict === "unrelated-focus") client._emitSessionUpdate("chat-title", "metadata",
          other.readyScope, folderAccessRequestFixture, fixture.initialPermissions);
        if (conflict === "runtime") client._emitSessionUpdate("chat-title", "metadata", undefined, undefined,
          { ...fixture.initialPermissions, runtime_id: "b".repeat(32) });
        if (conflict === "replacement-task") client._emitSessionUpdate("chat-title", "metadata",
          fixture.readyScope, { ...fixture.readyRequest, task: { ...fixture.readyRequest.task, turn_id: "other-task" } },
          fixture.readyPermissions);
      });
      await act(async () => { release(); await gate; });
      expect(acknowledged).not.toHaveBeenCalled();
      expect(screen.queryByRole("heading", { name: "Ready to continue" })).not.toBeInTheDocument();
      expect(client.requestMutation).toHaveBeenCalledTimes(1);
      expect(client.sendMessage).not.toHaveBeenCalled();
    },
  );

  it("waits for the Once HTTP receipt when its projection event arrives first", async () => {
    const client = makeClient();
    const initialScope = folderAccessThreadFixture.workspace_scope!;
    const runtimeId = "a".repeat(32);
    const path = "/projects/freelance";
    const initialPermissions: WorkspacePermissionProjection = {
      version: 1,
      runtime_id: runtimeId,
      revision: 1,
      mode: "restricted",
      state: "active",
      can_enable_full: true,
      full_access_unavailable_reason: null,
      task_access: null,
      retirement: null,
    };
    const selectedAccess = {
      policy: "managed" as const,
      source: "task" as const,
      grant_root: path,
      exists: true,
      read: true,
      write: false,
      boundary: "folder" as const,
      commands: { requested: false, available: false, backend: "none" as const, reason: "not_granted" as const },
    };
    const readyRequest: FolderAccessRequest = {
      ...folderAccessRequestFixture,
      revision: 2,
      status: "ready",
      selected_path: path,
      selected_access: selectedAccess,
      can_continue: true,
      selected_duration: "once",
      task_access_state: "active",
    };
    const readyScope: WorkspaceScopePayload = {
      ...initialScope,
      project_path: path,
      project_name: "freelance",
      access_mode: "restricted",
      effective_access: selectedAccess,
    };
    const readyPermissions: WorkspacePermissionProjection = {
      ...initialPermissions,
      revision: 2,
      task_access: {
        task_turn_id: folderAccessRequestFixture.task.turn_id,
        state: "active",
        folders: [{ path, file_access: "read_only", commands: false }],
      },
    };
    const onceResult = {
      workspace_access_request: readyRequest,
      workspace_scope: readyScope,
      workspace_permissions: readyPermissions,
      once_receipt: {
        version: 1 as const,
        duration: "once" as const,
        runtime_id: runtimeId,
        permission_revision: 2,
        access_request_id: folderAccessRequestFixture.access_request_id,
        request_revision: 2,
        task_turn_id: folderAccessRequestFixture.task.turn_id,
        submitted_path: path,
        canonical_path: path,
        file_access: "read_only" as const,
        commands: false,
      },
    };
    let latestRequest: FolderAccessRequest = folderAccessRequestFixture;
    let releaseOnce: (() => void) | null = null;
    let onceStarted: (() => void) | null = null;
    const onceStartedPromise = new Promise<void>((resolve) => { onceStarted = resolve; });
    const onceResponse = new Promise<void>((resolve) => { releaseOnce = resolve; });
    client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
      if (action !== "workspace.access.allow_once") throw new Error(`Unexpected mutation ${action}`);
      onceStarted?.();
      await onceResponse;
      return onceResult as T;
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Achat-title/webui-thread")) {
        return httpJson({
          ...folderAccessThreadFixture,
          workspace_scope: initialScope,
          workspace_access_request: latestRequest,
          workspace_permissions: initialPermissions,
        });
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));
    const workspaces = managedRecoveryWorkspaces();
    workspaces.default_scope = initialScope;
    workspaces.controls.permission_v2 = true;

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: initialScope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        workspaceScope={initialScope}
        workspaces={workspaces}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), { target: { value: path } });
    fireEvent.click(screen.getByRole("button", { name: "Allow once and use folder" }));
    await act(async () => { await onceStartedPromise; });

    latestRequest = readyRequest;
    act(() => client._emitSessionUpdate("chat-title", "metadata", readyScope, readyRequest, readyPermissions));
    expect(await screen.findByText("Checking the task status…")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Allow once and use folder" })).toBeDisabled();

    await act(async () => {
      releaseOnce?.();
      await onceResponse;
    });
    const readyHeading = await screen.findByRole("heading", { name: "Ready to continue" });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Continue task" })).toBeEnabled();
      expect(readyHeading.closest("section")).toHaveAttribute("aria-busy", "false");
    });
    expect(client.sendMessage).not.toHaveBeenCalled();
  });

  it("keeps an acknowledged Once result ready across duplicate matching events and owning reads", async () => {
    const client = makeClient();
    const { initialScope, initialPermissions, readyRequest, readyScope, readyPermissions, onceResult } = onceRecoveryFixtures();
    let latestRequest: FolderAccessRequest = folderAccessRequestFixture;
    let latestScope = initialScope;
    let latestPermissions = initialPermissions;
    let deferOwningReads = false;
    let owningReadCount = 0;
    let consumedOwningReadCount = 0;
    const releaseOwningReads: Array<() => void> = [];
    let resolveOwningReadsStarted: (() => void) | null = null;
    const owningReadsStarted = new Promise<void>((resolve) => { resolveOwningReadsStarted = resolve; });
    let releaseContinue!: () => void;
    const continueGate = new Promise<void>((resolve) => { releaseContinue = resolve; });
    client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
      if (action === "workspace.access.continue") {
        await continueGate;
        return {
          workspace_scope: readyScope,
          workspace_access_request: {
            ...readyRequest,
            status: "continued",
            revision: readyRequest.revision + 1,
            can_continue: false,
          },
        } as T;
      }
      if (action !== "workspace.access.allow_once") throw new Error(`Unexpected mutation ${action}`);
      latestRequest = readyRequest;
      latestScope = readyScope;
      latestPermissions = readyPermissions;
      deferOwningReads = true;
      return onceResult as T;
    });
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("websocket%3Achat-title/webui-thread")) {
        const body = {
          ...folderAccessThreadFixture,
          workspace_scope: latestScope,
          workspace_access_request: latestRequest,
          workspace_permissions: latestPermissions,
        };
        if (deferOwningReads && url.includes("?view=controls")) {
          const index = owningReadCount++;
          if (owningReadCount >= 2) resolveOwningReadsStarted?.();
          if (index < 2) {
            let release!: (response: ReturnType<typeof httpJson>) => void;
            const read = new Promise<ReturnType<typeof httpJson>>((resolve) => { release = resolve; });
            releaseOwningReads[index] = () => release({
              ok: true,
              status: 200,
              json: async () => {
                consumedOwningReadCount += 1;
                return body;
              },
            });
            return read;
          }
          return httpJson(body);
        }
        return httpJson({
          ...folderAccessThreadFixture,
          workspace_scope: initialScope,
          workspace_access_request: folderAccessRequestFixture,
          workspace_permissions: initialPermissions,
        });
      }
      return { ok: false, status: 404, json: async () => ({}) };
    });
    vi.stubGlobal("fetch", fetchMock);
    const workspaces = managedRecoveryWorkspaces();
    workspaces.default_scope = initialScope;
    workspaces.controls.permission_v2 = true;

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: initialScope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        workspaceScope={initialScope}
        workspaces={workspaces}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    const draft = screen.getByLabelText("Message input");
    fireEvent.change(draft, { target: { value: "Keep this draft while access refreshes" } });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), {
      target: { value: "/projects/freelance" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Allow once and use folder" }));

    await act(async () => { await owningReadsStarted; });
    const pendingHeading = await screen.findByRole("heading", { name: "Task can't continue" });
    const readySection = pendingHeading.closest("section");
    expect(readySection).toHaveAttribute("aria-busy", "true");
    expect(screen.getByRole("button", { name: "Continue task" })).toBeDisabled();
    expect(screen.getByLabelText("Message input")).toHaveValue("Keep this draft while access refreshes");
    await waitFor(() => expect(document.activeElement).toBe(pendingHeading));

    const emitMatchingEvent = () => client._emitSessionUpdate(
      "chat-title",
      "metadata",
      readyScope,
      readyRequest,
      readyPermissions,
    );
    act(() => {
      emitMatchingEvent();
      emitMatchingEvent();
    });
    expect(owningReadCount).toBe(2);
    expect(readySection).toHaveAttribute("aria-busy", "true");
    expect(screen.getByRole("button", { name: "Continue task" })).toBeDisabled();

    await act(async () => { releaseOwningReads[0]?.(); });
    await waitFor(() => expect(consumedOwningReadCount).toBe(1));
    expect(readySection).toHaveAttribute("aria-busy", "true");
    expect(screen.getByRole("button", { name: "Continue task" })).toBeDisabled();

    await act(async () => { releaseOwningReads[1]?.(); });
    await waitFor(() => expect(consumedOwningReadCount).toBe(2));
    await waitFor(() => expect(client.requestMutation).toHaveBeenCalledWith(
      "workspace.access.continue",
      {
        chat_id: "chat-title",
        access_request_id: readyRequest.access_request_id,
        expected_revision: readyRequest.revision,
      },
      20_000,
    ));
    expect(screen.getByLabelText("Message input")).toHaveValue("Keep this draft while access refreshes");

    act(() => {
      emitMatchingEvent();
      emitMatchingEvent();
    });
    expect(owningReadCount).toBe(2);
    await act(async () => { releaseContinue(); });
    await waitFor(() => {
      expect(screen.queryByRole("heading", { name: "Ready to continue" })).not.toBeInTheDocument();
      expect(screen.queryByRole("heading", { name: "Task continued" })).not.toBeInTheDocument();
    });
    expect(client.requestMutation).toHaveBeenCalledTimes(2);
    expect(client.sendMessage).not.toHaveBeenCalled();
  });

  it("does not let a Once receipt unlock a different runtime during owning reads", async () => {
    const client = makeClient();
    const { initialScope, initialPermissions, readyRequest, readyScope, readyPermissions, onceResult } = onceRecoveryFixtures();
    const changedPermissions: WorkspacePermissionProjection = {
      ...readyPermissions,
      runtime_id: "b".repeat(32),
      revision: 3,
      task_access: null,
    };
    let latestRequest: FolderAccessRequest = folderAccessRequestFixture;
    let latestScope = initialScope;
    let latestPermissions = initialPermissions;
    let deferOwningReads = false;
    let owningReadCount = 0;
    let consumedDeferredReads = 0;
    const releaseDeferredReads: Array<() => void> = [];
    let resolveOwningReadsStarted: (() => void) | null = null;
    const owningReadsStarted = new Promise<void>((resolve) => { resolveOwningReadsStarted = resolve; });
    client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
      if (action !== "workspace.access.allow_once") throw new Error(`Unexpected mutation ${action}`);
      latestRequest = readyRequest;
      latestScope = readyScope;
      latestPermissions = readyPermissions;
      deferOwningReads = true;
      return onceResult as T;
    });
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("websocket%3Achat-title/webui-thread")) {
        const body = {
          ...folderAccessThreadFixture,
          workspace_scope: latestScope,
          workspace_access_request: latestRequest,
          workspace_permissions: latestPermissions,
        };
        if (deferOwningReads && url.includes("?view=controls")) {
          const index = owningReadCount++;
          if (owningReadCount >= 2) resolveOwningReadsStarted?.();
          if (index < 2) {
            let release!: (response: ReturnType<typeof httpJson>) => void;
            const read = new Promise<ReturnType<typeof httpJson>>((resolve) => { release = resolve; });
            releaseDeferredReads[index] = () => release({
              ok: true,
              status: 200,
              json: async () => {
                consumedDeferredReads += 1;
                return body;
              },
            });
            return read;
          }
        }
        return httpJson(body);
      }
      return { ok: false, status: 404, json: async () => ({}) };
    });
    vi.stubGlobal("fetch", fetchMock);
    const workspaces = managedRecoveryWorkspaces();
    workspaces.default_scope = initialScope;
    workspaces.controls.permission_v2 = true;

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: initialScope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        workspaceScope={initialScope}
        workspaces={workspaces}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), {
      target: { value: "/projects/freelance" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Allow once and use folder" }));
    await act(async () => { await owningReadsStarted; });

    latestPermissions = changedPermissions;
    act(() => client._emitSessionUpdate(
      "chat-title",
      "metadata",
      readyScope,
      readyRequest,
      changedPermissions,
    ));
    expect(await screen.findByRole("heading", { name: "Task can't continue" })).toBeInTheDocument();
    expect(await screen.findByText(
      "Stored Sandbox rules control writes. Agent map shortcuts help navigation. Full access uses normal OS-account access.",
    )).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Continue task" })).toBeDisabled();

    await act(async () => { releaseDeferredReads[0]?.(); });
    await waitFor(() => expect(consumedDeferredReads).toBe(1));
    await act(async () => { releaseDeferredReads[1]?.(); });
    await waitFor(() => expect(consumedDeferredReads).toBe(2));

    expect(screen.getByText(
      "Stored Sandbox rules control writes. Agent map shortcuts help navigation. Full access uses normal OS-account access.",
    )).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Continue task" })).toBeDisabled();
    expect(client.requestMutation).toHaveBeenCalledTimes(1);
    expect(client.sendMessage).not.toHaveBeenCalled();
  });

  it("accepts the matching atomic folder-resolve scope and request event before its HTTP acknowledgement", async () => {
    const client = makeClient();
    let latestRequest: FolderAccessRequest = folderAccessRequestFixture;
    const readyResult = folderAccessActionResultFixture;
    const initialScope = managedRecoveryWorkspaces().default_scope;
    client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
      if (action === "workspace.grant.upsert") {
        return freelanceGrantAcknowledgement() as T;
      }
      if (action === "workspace.access.resolve") {
        latestRequest = readyResult.workspace_access_request;
        client._emitSessionUpdate(
          "chat-title",
          "metadata",
          readyResult.workspace_scope,
          readyResult.workspace_access_request,
        );
        return readyResult as T;
      }
      throw new Error(`Unexpected mutation ${action}`);
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Achat-title/webui-thread")) {
        return httpJson({
          ...folderAccessThreadFixture,
          workspace_access_request: latestRequest,
        });
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: initialScope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
        workspaceScope={initialScope}
        workspaces={managedRecoveryWorkspaces()}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), {
      target: { value: "/projects/freelance" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save access and use folder" }));

    const readyHeading = await screen.findByRole("heading", { name: "Ready to continue" });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Continue task" })).toBeEnabled();
      expect(readyHeading.closest("section")).toHaveAttribute("aria-busy", "false");
    });
    expect(screen.getAllByText("Read only · Commands off").length).toBeGreaterThan(0);
    expect(client.sendMessage).not.toHaveBeenCalled();
  });

  it.each([
    { kind: "symlink alias", inputPath: "/projects/freelance-alias", eventBeforeResponse: true },
    { kind: "home shortcut", inputPath: "~/projects/freelance", eventBeforeResponse: false },
    { kind: "normalized spelling", inputPath: "/projects//freelance/", eventBeforeResponse: true },
    { kind: "canonical control", inputPath: "/projects/freelance", eventBeforeResponse: false },
  ])("uses the exact grant acknowledgement for a $kind input", async ({ inputPath, eventBeforeResponse }) => {
    const client = makeClient();
    let latestRequest: FolderAccessRequest = folderAccessRequestFixture;
    const readyResult = folderAccessActionResultFixture;
    const initialScope = folderAccessThreadFixture.workspace_scope!;
    const resolvePayloads: unknown[] = [];
    client.requestMutation.mockImplementation(async <T,>(action: string, payload?: unknown): Promise<T> => {
      if (action === "workspace.grant.upsert") {
        return {
          management: {
            grants_revision: 13,
            grants: [{
              path: "/projects/freelance",
              file_access: "read_only",
              commands: false,
              exists: true,
              effective_access: readyResult.workspace_access_request.selected_access,
            }],
            repositories: [],
          },
          grant_receipt: {
            submitted_path: inputPath,
            canonical_path: "/projects/freelance",
            file_access: "read_only",
            commands: false,
            grants_revision: 13,
          },
        } as T;
      }
      if (action === "workspace.access.resolve") {
        resolvePayloads.push(payload);
        if (eventBeforeResponse) {
          latestRequest = readyResult.workspace_access_request;
          client._emitSessionUpdate(
            "chat-title",
            "metadata",
            readyResult.workspace_scope,
            readyResult.workspace_access_request,
          );
        }
        return readyResult as T;
      }
      if (action === "workspace.access.continue") {
        const continuedRequest: FolderAccessRequest = {
          ...readyResult.workspace_access_request,
          status: "continued",
          revision: readyResult.workspace_access_request.revision + 1,
          can_continue: false,
        };
        latestRequest = continuedRequest;
        return {
          workspace_scope: readyResult.workspace_scope,
          workspace_access_request: continuedRequest,
        } as T;
      }
      throw new Error(`Unexpected mutation ${action}`);
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Achat-title/webui-thread")) {
        return httpJson({ ...folderAccessThreadFixture, workspace_access_request: latestRequest });
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: initialScope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
        workspaceScope={initialScope}
        workspaces={managedRecoveryWorkspaces()}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), {
      target: { value: inputPath },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save access and use folder" }));

    await waitFor(() => expect(client.requestMutation).toHaveBeenCalledWith(
      "workspace.access.continue",
      {
        chat_id: "chat-title",
        access_request_id: readyResult.workspace_access_request.access_request_id,
        expected_revision: readyResult.workspace_access_request.revision,
      },
      20_000,
    ));
    if (!eventBeforeResponse) {
      act(() => client._emitSessionUpdate(
        "chat-title",
        "metadata",
        readyResult.workspace_scope,
        readyResult.workspace_access_request,
      ));
    }
    await waitFor(() => {
      expect(screen.queryByRole("heading", { name: "Folder access needed" })).not.toBeInTheDocument();
      expect(screen.queryByRole("heading", { name: "Ready to continue" })).not.toBeInTheDocument();
      expect(screen.queryByRole("heading", { name: "Task continued" })).not.toBeInTheDocument();
    });
    expect(resolvePayloads).toEqual([expect.objectContaining({ path: "/projects/freelance" })]);
    expect(client.sendMessage).not.toHaveBeenCalled();
  });

  it("uses a stable no-op alias receipt with multiple existing grants", async () => {
    const client = makeClient();
    const readyResult = folderAccessActionResultFixture;
    const access = readyResult.workspace_access_request.selected_access!;
    const workspaces = managedRecoveryWorkspaces();
    const existingGrants = ["/projects/freelance", "/projects/beta"].map((path) => ({
      path,
      file_access: "read_only" as const,
      commands: false,
      exists: true,
      effective_access: access,
    }));
    workspaces.management = {
      grants_revision: 1,
      grants: existingGrants,
      repositories: [],
    };
    const resolvePayloads: unknown[] = [];
    client.requestMutation.mockImplementation(async <T,>(action: string, payload?: unknown): Promise<T> => {
      if (action === "workspace.grant.upsert") {
        return {
          management: { grants_revision: 1, grants: existingGrants, repositories: [] },
          grant_receipt: {
            submitted_path: "/projects/freelance-alias",
            canonical_path: "/projects/freelance",
            file_access: "read_only",
            commands: false,
            grants_revision: 1,
          },
        } as T;
      }
      if (action === "workspace.access.resolve") {
        resolvePayloads.push(payload);
        return readyResult as T;
      }
      if (action === "workspace.access.continue") {
        return {
          workspace_scope: readyResult.workspace_scope,
          workspace_access_request: {
            ...readyResult.workspace_access_request,
            status: "continued",
            revision: readyResult.workspace_access_request.revision + 1,
            can_continue: false,
          },
        } as T;
      }
      throw new Error(`Unexpected mutation ${action}`);
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Achat-title/webui-thread")) {
        return httpJson(folderAccessThreadFixture);
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: workspaces.default_scope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
        workspaceScope={workspaces.default_scope}
        workspaces={workspaces}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), {
      target: { value: "/projects/freelance-alias" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save access and use folder" }));

    await waitFor(() => expect(client.requestMutation).toHaveBeenCalledWith(
      "workspace.access.continue",
      {
        chat_id: "chat-title",
        access_request_id: readyResult.workspace_access_request.access_request_id,
        expected_revision: readyResult.workspace_access_request.revision,
      },
      20_000,
    ));
    await waitFor(() => {
      expect(screen.queryByRole("heading", { name: "Ready to continue" })).not.toBeInTheDocument();
      expect(screen.queryByRole("heading", { name: "Task continued" })).not.toBeInTheDocument();
    });
    expect(resolvePayloads).toEqual([expect.objectContaining({
      path: "/projects/freelance",
      expected_grants_revision: 1,
    })]);
  });

  it("keeps an alias grant tied to its no-op receipt when a same-capability grant races", async () => {
    const client = makeClient();
    const access = folderAccessActionResultFixture.workspace_access_request.selected_access!;
    const workspaces = managedRecoveryWorkspaces();
    const initialGrant = {
      path: "/projects/freelance",
      file_access: "read_only" as const,
      commands: false,
      exists: true,
      effective_access: access,
    };
    workspaces.management = { grants_revision: 1, grants: [initialGrant], repositories: [] };
    let resolvePayload: unknown;
    client.requestMutation.mockImplementation(async <T,>(action: string, payload?: unknown): Promise<T> => {
      if (action === "workspace.grant.upsert") {
        return {
          management: {
            grants_revision: 2,
            grants: [initialGrant, { ...initialGrant, path: "/projects/beta" }],
            repositories: [],
          },
          grant_receipt: {
            submitted_path: "/projects/freelance-alias",
            canonical_path: "/projects/freelance",
            file_access: "read_only",
            commands: false,
            grants_revision: 1,
          },
        } as T;
      }
      if (action === "workspace.access.resolve") {
        resolvePayload = payload;
        throw new ApiError(409, "folder access changed");
      }
      throw new Error(`Unexpected mutation ${action}`);
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Achat-title/webui-thread")) {
        return httpJson(folderAccessThreadFixture);
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: workspaces.default_scope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
        workspaceScope={workspaces.default_scope}
        workspaces={workspaces}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), {
      target: { value: "/projects/freelance-alias" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save access and use folder" }));

    expect(await screen.findByText(
      "Folder access was saved, but this task is still waiting for you to use the folder.",
    )).toBeInTheDocument();
    expect(resolvePayload).toMatchObject({ path: "/projects/freelance", expected_grants_revision: 1 });
    expect(screen.queryByRole("button", { name: "Continue task" })).not.toBeInTheDocument();
  });

  it("does not resolve when the grant acknowledgement cannot identify the canonical folder", async () => {
    const client = makeClient();
    const initialScope = folderAccessThreadFixture.workspace_scope!;
    const resolveCalls: string[] = [];
    client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
      if (action === "workspace.grant.upsert") {
        return {
          management: {
            grants_revision: 13,
            grants: [
              {
                path: "/projects/unrelated-a",
                file_access: "read_only",
                commands: false,
                exists: true,
                effective_access: folderAccessActionResultFixture.workspace_access_request.selected_access,
              },
              {
                path: "/projects/unrelated-b",
                file_access: "read_only",
                commands: false,
                exists: true,
                effective_access: folderAccessActionResultFixture.workspace_access_request.selected_access,
              },
            ],
            repositories: [],
          },
        } as T;
      }
      if (action === "workspace.access.resolve") {
        resolveCalls.push(action);
        return folderAccessActionResultFixture as T;
      }
      throw new Error(`Unexpected mutation ${action}`);
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Achat-title/webui-thread")) {
        return httpJson(folderAccessThreadFixture);
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: initialScope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
        workspaceScope={initialScope}
        workspaces={managedRecoveryWorkspaces()}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), {
      target: { value: "/projects/freelance-alias" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save access and use folder" }));

    expect(await screen.findByText(
      "Kohaku could not confirm which folder this task should use. Refresh the task before trying again.",
    )).toBeInTheDocument();
    expect(screen.getByText(
      "Folder access was saved, but this task is still waiting for you to use the folder.",
    )).toBeInTheDocument();
    expect(resolveCalls).toEqual([]);
    expect(screen.queryByRole("button", { name: "Continue task" })).not.toBeInTheDocument();
  });

  it("does not accept an unrelated path in a Ready event after a canonical grant acknowledgement", async () => {
    const client = makeClient();
    let latestRequest: FolderAccessRequest = folderAccessRequestFixture;
    const initialScope = folderAccessThreadFixture.workspace_scope!;
    const readyResult = folderAccessActionResultFixture;
    const unrelatedAccess = {
      ...readyResult.workspace_access_request.selected_access!,
      grant_root: "/projects/unrelated",
    };
    const unrelatedReadyResult = {
      workspace_access_request: {
        ...readyResult.workspace_access_request,
        selected_path: "/projects/unrelated",
        selected_access: unrelatedAccess,
      },
      workspace_scope: {
        ...readyResult.workspace_scope,
        project_path: "/projects/unrelated",
        project_name: "unrelated",
        effective_access: unrelatedAccess,
      },
    };
    client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
      if (action === "workspace.grant.upsert") {
        return {
          management: {
            grants_revision: 13,
            grants: [{
              path: "/projects/freelance",
              file_access: "read_only",
              commands: false,
              exists: true,
              effective_access: readyResult.workspace_access_request.selected_access,
            }],
            repositories: [],
          },
          grant_receipt: {
            submitted_path: "/projects/freelance-alias",
            canonical_path: "/projects/freelance",
            file_access: "read_only",
            commands: false,
            grants_revision: 13,
          },
        } as T;
      }
      if (action === "workspace.access.resolve") {
        latestRequest = unrelatedReadyResult.workspace_access_request;
        client._emitSessionUpdate(
          "chat-title",
          "metadata",
          unrelatedReadyResult.workspace_scope,
          unrelatedReadyResult.workspace_access_request,
        );
        return unrelatedReadyResult as T;
      }
      throw new Error(`Unexpected mutation ${action}`);
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Achat-title/webui-thread")) {
        return httpJson({ ...folderAccessThreadFixture, workspace_access_request: latestRequest });
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: initialScope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
        workspaceScope={initialScope}
        workspaces={managedRecoveryWorkspaces()}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), {
      target: { value: "/projects/freelance-alias" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save access and use folder" }));

    await waitFor(() => expect(screen.getByText("Checking the task status…")).toBeInTheDocument());
    expect(screen.getByRole("button", { name: "Continue task" })).toBeDisabled();
    expect(client.sendMessage).not.toHaveBeenCalled();
  });

  it("keeps a newer user message ahead of an in-flight folder resolve", async () => {
    const client = makeClient();
    let latestRequest: FolderAccessRequest = folderAccessRequestFixture;
    const initialScope = managedRecoveryWorkspaces().default_scope;
    const readyResult = folderAccessActionResultFixture;
    let releaseResolve: ((result: typeof folderAccessActionResultFixture) => void) | null = null;
    let resolveStarted: (() => void) | null = null;
    const resolveWaiting = new Promise<void>((resolve) => { resolveStarted = resolve; });
    const resolveResult = new Promise<typeof folderAccessActionResultFixture>((resolve) => {
      releaseResolve = resolve;
    });
    const workspaces = managedRecoveryWorkspaces();
    workspaces.management = {
      ...workspaces.management!,
      repositories: [{
        name: "freelance",
        path: "/projects/freelance",
        purpose: "Current work",
        kind: "project",
        knowledge_repos: [],
        auto_sync: false,
        sync_paths: [],
        exists: true,
        effective_access: readyResult.workspace_access_request.selected_access!,
      }],
    };
    client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
      if (action === "workspace.access.resolve") {
        resolveStarted?.();
        return await resolveResult as T;
      }
      throw new Error(`Unexpected mutation ${action}`);
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Achat-title/webui-thread")) {
        return httpJson({ ...folderAccessThreadFixture, workspace_access_request: latestRequest });
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: initialScope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
        workspaceScope={initialScope}
        workspaces={workspaces}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.change(screen.getByRole("combobox", { name: "Use an allowed project" }), {
      target: { value: "/projects/freelance" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Use allowed folder" }));
    await act(async () => { await resolveWaiting; });

    const input = await screen.findByLabelText("Message input");
    fireEvent.change(input, { target: { value: "Start a different task" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    expect(client.sendMessage).toHaveBeenCalledOnce();

    latestRequest = readyResult.workspace_access_request;
    act(() => client._emitSessionUpdate(
      "chat-title",
      "metadata",
      readyResult.workspace_scope,
      readyResult.workspace_access_request,
    ));
    await act(async () => {
      releaseResolve?.(readyResult);
      await resolveResult;
    });

    const continueButton = screen.queryByRole("button", { name: "Continue task" });
    if (continueButton) expect(continueButton).toBeDisabled();
    expect(client.sendMessage).toHaveBeenCalledOnce();
  });

  it("preserves a reviewed resolve across first-grant capability activation at the same home", async () => {
    const client = makeClient();
    const legacyWorkspaces = legacyRecoveryWorkspaces();
    const legacyHome = legacyWorkspaces.default_scope;
    const activatedHome: WorkspaceScopePayload = {
      ...legacyHome,
      effective_access: {
        ...legacyHome.effective_access!,
        policy: "managed",
        commands: { requested: false, available: true, backend: "bwrap", reason: null },
      },
    };
    let latestRequest: FolderAccessRequest = folderAccessRequestFixture;
    let releaseResolve: ((result: typeof folderAccessActionResultFixture) => void) | null = null;
    let resolveStarted: (() => void) | null = null;
    const resolveWaiting = new Promise<void>((resolve) => { resolveStarted = resolve; });
    const resolveResult = new Promise<typeof folderAccessActionResultFixture>((resolve) => {
      releaseResolve = resolve;
    });
    let releaseFirstRefresh: ((response: ReturnType<typeof httpJson>) => void) | null = null;
    let firstRefreshStarted: (() => void) | null = null;
    let firstRefreshFinished: (() => void) | null = null;
    const refreshStarted = new Promise<void>((resolve) => { firstRefreshStarted = resolve; });
    const refreshFinished = new Promise<void>((resolve) => { firstRefreshFinished = resolve; });
    const delayedFirstRefresh = new Promise<ReturnType<typeof httpJson>>((resolve) => {
      releaseFirstRefresh = resolve;
    });
    const readyResult = folderAccessActionResultFixture;
    let historyReads = 0;
    client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
      if (action === "workspace.grant.upsert") {
        // The grant has been committed and its follow-up scope event can race
        // ahead of the grant response reaching the card.
        client._emitSessionUpdate("chat-title", "metadata", activatedHome);
        return freelanceGrantAcknowledgement() as T;
      }
      if (action === "workspace.access.resolve") {
        resolveStarted?.();
        return await resolveResult as T;
      }
      throw new Error(`Unexpected mutation ${action}`);
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Achat-title/webui-thread")) {
        historyReads += 1;
        if (historyReads === 2) {
          firstRefreshStarted?.();
          const response = await delayedFirstRefresh;
          firstRefreshFinished?.();
          return response;
        }
        return httpJson({
          ...folderAccessThreadFixture,
          workspace_scope: legacyHome,
          workspace_access_request: latestRequest,
        });
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: legacyHome }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
        workspaceScope={legacyHome}
        workspaces={legacyWorkspaces}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), {
      target: { value: "/projects/freelance" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save access and use folder" }));
    await act(async () => { await Promise.all([resolveWaiting, refreshStarted]); });

    // A second capability-only event lands while resolve and the first repair read are pending.
    act(() => client._emitSessionUpdate("chat-title", "metadata", activatedHome));
    expect(screen.getByRole("dialog", { name: "Review folder access" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Continue task" })).not.toBeInTheDocument();
    await waitFor(() => expect(historyReads).toBe(3));

    latestRequest = readyResult.workspace_access_request;
    act(() => client._emitSessionUpdate(
      "chat-title",
      "metadata",
      readyResult.workspace_scope,
      readyResult.workspace_access_request,
    ));
    await act(async () => {
      releaseResolve?.(readyResult);
      await resolveResult;
    });
    await act(async () => {
      releaseFirstRefresh?.(httpJson({
        ...folderAccessThreadFixture,
        workspace_scope: activatedHome,
        workspace_access_request: folderAccessRequestFixture,
      }));
      await refreshFinished;
    });

    const readyHeading = await screen.findByRole("heading", { name: "Ready to continue" });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Continue task" })).toBeEnabled();
      expect(readyHeading.closest("section")).toHaveAttribute("aria-busy", "false");
    });
    expect(screen.getAllByText("Read only · Commands off").length).toBeGreaterThan(0);
    expect(screen.queryByRole("dialog", { name: "Review folder access" })).not.toBeInTheDocument();
    expect(client.sendMessage).not.toHaveBeenCalled();
  });

  it("keeps an explicit focus invalidation when a delayed ready event arrives during a resolve", async () => {
    const client = makeClient();
    let latestRequest: FolderAccessRequest = folderAccessRequestFixture;
    let releaseResolve: ((result: typeof folderAccessActionResultFixture) => void) | null = null;
    let resolveStarted: (() => void) | null = null;
    const resolveWaiting = new Promise<void>((resolve) => { resolveStarted = resolve; });
    const resolveResult = new Promise<typeof folderAccessActionResultFixture>((resolve) => {
      releaseResolve = resolve;
    });
    const readyResult = folderAccessActionResultFixture;
    const initialScope = managedRecoveryWorkspaces().default_scope;
    client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
      if (action === "workspace.grant.upsert") {
        return freelanceGrantAcknowledgement() as T;
      }
      if (action === "workspace.access.resolve") {
        resolveStarted?.();
        return await resolveResult as T;
      }
      throw new Error(`Unexpected mutation ${action}`);
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Achat-title/webui-thread")) {
        return httpJson({ ...folderAccessThreadFixture, workspace_access_request: latestRequest });
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: initialScope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
        workspaceScope={initialScope}
        workspaces={managedRecoveryWorkspaces()}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), {
      target: { value: "/projects/freelance" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save access and use folder" }));
    await act(async () => { await resolveWaiting; });

    const unrelatedScope = {
      ...initialScope,
      project_path: "/projects/other",
      project_name: "other",
    };
    const sameHomeCapabilityRefresh: WorkspaceScopePayload = {
      ...initialScope,
      effective_access: {
        ...initialScope.effective_access!,
        commands: { requested: false, available: true, backend: "bwrap", reason: null },
      },
    };
    // Another pane's event cannot change this shell's acknowledged focus.
    act(() => client._emitSessionUpdate(
      "other-chat",
      "metadata",
      unrelatedScope,
      readyResult.workspace_access_request,
    ));
    act(() => client._emitSessionUpdate("chat-title", "metadata", unrelatedScope));
    // A stale return to the earlier canonical focus must not clear the marker.
    act(() => client._emitSessionUpdate("chat-title", "metadata", initialScope));
    act(() => client._emitSessionUpdate("chat-title", "metadata", sameHomeCapabilityRefresh));
    const staleTerminalRequest: FolderAccessRequest = {
      ...folderAccessRequestFixture,
      status: "invalidated",
      unavailable_reason: "focus_changed",
    };
    act(() => client._emitSessionUpdate(
      "chat-title",
      "metadata",
      sameHomeCapabilityRefresh,
      staleTerminalRequest,
    ));
    latestRequest = readyResult.workspace_access_request;
    act(() => client._emitSessionUpdate(
      "chat-title",
      "metadata",
      readyResult.workspace_scope,
      readyResult.workspace_access_request,
    ));
    await waitFor(() => expect(screen.getByText("Checking the task status…")).toBeInTheDocument());

    await act(async () => {
      releaseResolve?.(readyResult);
      await resolveResult;
    });

    const readyHeading = await screen.findByRole("heading", { name: "Ready to continue" });
    expect(readyHeading.closest("section")).toHaveAttribute("aria-busy", "true");
    expect(screen.getByRole("button", { name: "Continue task" })).toBeDisabled();
    expect(client.sendMessage).not.toHaveBeenCalled();
  });

  it("keeps a same-path access-mode change from accepting a delayed Ready acknowledgement", async () => {
    const client = makeClient();
    let latestRequest: FolderAccessRequest = folderAccessRequestFixture;
    const initialScope = managedRecoveryWorkspaces().default_scope;
    const readyResult = folderAccessActionResultFixture;
    let releaseResolve: ((result: typeof folderAccessActionResultFixture) => void) | null = null;
    let resolveStarted: (() => void) | null = null;
    const resolveWaiting = new Promise<void>((resolve) => { resolveStarted = resolve; });
    const resolveResult = new Promise<typeof folderAccessActionResultFixture>((resolve) => {
      releaseResolve = resolve;
    });
    client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
      if (action === "workspace.grant.upsert") {
        return freelanceGrantAcknowledgement() as T;
      }
      if (action === "workspace.access.resolve") {
        resolveStarted?.();
        return await resolveResult as T;
      }
      throw new Error(`Unexpected mutation ${action}`);
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Achat-title/webui-thread")) {
        return httpJson({ ...folderAccessThreadFixture, workspace_access_request: latestRequest });
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: initialScope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
        workspaceScope={initialScope}
        workspaces={managedRecoveryWorkspaces()}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), {
      target: { value: "/projects/freelance" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save access and use folder" }));
    await act(async () => { await resolveWaiting; });

    const changedMode = { ...initialScope, access_mode: "full" as const };
    act(() => client._emitSessionUpdate("chat-title", "metadata", changedMode));
    latestRequest = readyResult.workspace_access_request;
    act(() => client._emitSessionUpdate(
      "chat-title",
      "metadata",
      readyResult.workspace_scope,
      readyResult.workspace_access_request,
    ));
    await waitFor(() => expect(screen.getByText("Checking the task status…")).toBeInTheDocument());

    await act(async () => {
      releaseResolve?.(readyResult);
      await resolveResult;
    });

    expect(screen.getByRole("button", { name: "Continue task" })).toBeDisabled();
    const readyHeading = screen.getByRole("heading", { name: "Ready to continue" });
    expect(readyHeading.closest("section")).toHaveAttribute("aria-busy", "true");
    expect(client.sendMessage).not.toHaveBeenCalled();
  });

  it("keeps recovery actions disabled when a same-focus capability refresh cannot be verified", async () => {
    const client = makeClient();
    const initialScope = managedRecoveryWorkspaces().default_scope;
    let historyReads = 0;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Achat-title/webui-thread")) {
        historyReads += 1;
        if (historyReads > 1) {
          return { ok: false, status: 503, json: async () => ({}) };
        }
        return httpJson(folderAccessThreadFixture);
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: initialScope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
        workspaceScope={initialScope}
        workspaces={managedRecoveryWorkspaces()}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    const chooseFolder = screen.getByRole("button", { name: "Choose folder" });
    expect(chooseFolder).toBeEnabled();
    const reducedAccess: WorkspaceScopePayload = {
      ...initialScope,
      effective_access: {
        ...initialScope.effective_access!,
        read: false,
      },
    };
    act(() => client._emitSessionUpdate("chat-title", "metadata", reducedAccess));

    expect(await screen.findByText(
      "Task status could not be refreshed. Actions are disabled until it is checked again.",
    )).toBeInTheDocument();
    expect(chooseFolder).toBeDisabled();
    expect(client.requestMutation).not.toHaveBeenCalled();
  });

  it("does not reuse an in-flight resolve after the server replaces its task request", async () => {
    const client = makeClient();
    let latestRequest: FolderAccessRequest = folderAccessRequestFixture;
    const initialScope = managedRecoveryWorkspaces().default_scope;
    const readyResult = folderAccessActionResultFixture;
    let releaseResolve: ((result: typeof folderAccessActionResultFixture) => void) | null = null;
    let resolveStarted: (() => void) | null = null;
    const resolveWaiting = new Promise<void>((resolve) => { resolveStarted = resolve; });
    const resolveResult = new Promise<typeof folderAccessActionResultFixture>((resolve) => {
      releaseResolve = resolve;
    });
    client.requestMutation.mockImplementation(async <T,>(action: string): Promise<T> => {
      if (action === "workspace.grant.upsert") {
        return freelanceGrantAcknowledgement() as T;
      }
      if (action === "workspace.access.resolve") {
        resolveStarted?.();
        return await resolveResult as T;
      }
      throw new Error(`Unexpected mutation ${action}`);
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes("websocket%3Achat-title/webui-thread")) {
        return httpJson({ ...folderAccessThreadFixture, workspace_access_request: latestRequest });
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));

    render(wrap(
      client,
      <ThreadShell
        session={{ ...session("chat-title"), workspaceScope: initialScope }}
        title="Chat chat-title"
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
        workspaceScope={initialScope}
        workspaces={managedRecoveryWorkspaces()}
        onRefreshWorkspaces={async () => {}}
      />,
    ));

    await screen.findByRole("heading", { name: "Folder access needed" });
    fireEvent.click(screen.getByRole("button", { name: "Choose folder" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Folder path" }), {
      target: { value: "/projects/freelance" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save access and use folder" }));
    await act(async () => { await resolveWaiting; });

    const replacement: FolderAccessRequest = {
      ...folderAccessRequestFixture,
      access_request_id: "fedcba9876543210fedcba9876543210",
      task: { turn_id: "turn-replacement", excerpt: "Review a replacement task." },
    };
    latestRequest = replacement;
    act(() => client._emitSessionUpdate("chat-title", "metadata", undefined, replacement));
    await waitFor(() => expect(
      screen.getByText("Review a replacement task."),
    ).toBeInTheDocument());

    act(() => client._emitSessionUpdate(
      "chat-title",
      "metadata",
      readyResult.workspace_scope,
      readyResult.workspace_access_request,
    ));
    await act(async () => {
      releaseResolve?.(readyResult);
      await resolveResult;
    });

    expect(screen.queryByRole("button", { name: "Continue task" })).not.toBeInTheDocument();
    expect(screen.getByText("Review a replacement task.")).toBeInTheDocument();
    expect(client.sendMessage).not.toHaveBeenCalled();
  });

  it("keeps rendered media mounted when the auth token rotates", async () => {
    const client = makeClient();
    let historyCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes("websocket%3Atoken-media/webui-thread")) {
          historyCalls += 1;
          const thread = transcriptFromSimpleMessages([
            { role: "user", content: "question" },
            { role: "assistant", content: "answer" },
          ]);
          thread.messages[1]!.media = [{
            kind: "image",
            url: "/api/media/stable/token-image",
            name: "token-answer.png",
          }];
          return httpJson(thread);
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );
    const view = (token: string) => wrap(
      client,
      <ThreadShell
        session={session("token-media")}
        title="Token media"
        onToggleSidebar={() => {}}
        onNewChat={() => {}}
      />,
      null,
      token,
    );
    const { rerender } = render(view("tok-old"));

    await waitFor(() => expect(screen.getByText("answer")).toBeInTheDocument());
    const image = screen.getByRole("img", { name: "token-answer.png" });

    rerender(view("tok-new"));
    await act(async () => Promise.resolve());

    expect(historyCalls).toBe(1);
    expect(screen.getByRole("img", { name: "token-answer.png" })).toBe(image);
  });

  it("does not scroll again when canonical history refreshes after a session update", async () => {
    const client = makeClient();
    const jumpTo = vi.spyOn(ThreadCameraController.prototype, "jumpTo");
    let historyCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Achat-a/webui-thread")) {
          historyCalls += 1;
          return httpJson(
            transcriptFromSimpleMessages(
              historyCalls === 1
                ? [{ role: "user", content: "question" }]
                : [
                    { role: "user", content: "question" },
                    { role: "assistant", content: "canonical answer" },
                  ],
            ),
          );
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    try {
      render(
        wrap(
          client,
          <ThreadShell
            session={session("chat-a")}
            title="Chat chat-a"
            onToggleSidebar={() => {}}
            onNewChat={() => {}}
          />,
        ),
      );

      await waitFor(() => expect(screen.getByText("question")).toBeInTheDocument());
      await waitFor(() => expect(jumpTo).toHaveBeenCalled());
      await act(async () => {
        for (let i = 0; i < 8; i += 1) {
          await new Promise<void>((resolve) => window.requestAnimationFrame(() => resolve()));
        }
      });
      jumpTo.mockClear();

      await act(async () => {
        client._emitSessionUpdate("chat-a");
      });

      await waitFor(() => expect(historyCalls).toBe(2));
      await waitFor(() => expect(screen.getByText("canonical answer")).toBeInTheDocument());
      expect(jumpTo).not.toHaveBeenCalled();
    } finally {
      jumpTo.mockRestore();
    }
  });

  it("keeps an active completion follow alive while canonical history refreshes", async () => {
    const resizeObserver = stubThreadResizeObserver();
    const client = makeClient();
    let historyCalls = 0;
    const pendingRefresh = new Promise<ReturnType<typeof httpJson>>(() => {});
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Achat-follow/webui-thread")) {
          historyCalls += 1;
          if (historyCalls > 1) return pendingRefresh;
          return httpJson(
            transcriptFromSimpleMessages([
              { role: "user", content: "old question" },
              { role: "assistant", content: "old answer" },
            ]),
          );
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    const requestFrame = vi.spyOn(window, "requestAnimationFrame");
    const cancelFrame = vi.spyOn(window, "cancelAnimationFrame");
    try {
      const { container } = render(
        wrap(
          client,
          <ThreadShell
            session={session("chat-follow")}
            title="Chat follow"
            onToggleSidebar={() => {}}
            onNewChat={() => {}}
          />,
        ),
      );

      await waitFor(() => expect(screen.getByText(replyText("old answer"))).toBeInTheDocument());
      const scroller = container.querySelector(".thread-viewport-scrollbar") as HTMLElement;
      Object.defineProperties(scroller, {
        scrollHeight: { configurable: true, value: 2_000 },
        clientHeight: { configurable: true, value: 500 },
        scrollTop: { configurable: true, writable: true, value: 1_500 },
        scrollTo: {
          configurable: true,
          value: ({ top }: ScrollToOptions) => {
            if (typeof top === "number") scroller.scrollTop = top;
          },
        },
      });

      fireEvent.change(screen.getByLabelText("Message input"), {
        target: { value: "new question" },
      });
      fireEvent.click(screen.getByRole("button", { name: "Send message" }));
      await waitFor(() => expect(screen.getByText("new question")).toBeInTheDocument());

      await act(async () => {
        client._emitChat("chat-follow", {
          event: "delta",
          chat_id: "chat-follow",
          text: "new answer",
        });
      });
      await waitFor(() => expect(screen.getByText("new answer")).toBeInTheDocument());

      requestFrame.mockImplementation(() => 9_001);
      cancelFrame.mockImplementation(() => undefined);
      cancelFrame.mockClear();
      Object.defineProperty(scroller, "scrollHeight", {
        configurable: true,
        value: 2_120,
      });
      const messageContent = screen.getByTestId("thread-message-region").firstElementChild;
      const contentObserver = resizeObserver.observers.find(
        (observer) => observer.elements.includes(messageContent!),
      );
      expect(contentObserver).toBeDefined();

      act(() => {
        contentObserver!.callback([], contentObserver as unknown as ResizeObserver);
      });
      expect(requestFrame).toHaveBeenCalled();
      cancelFrame.mockClear();

      act(() => {
        client._emitSessionUpdate("chat-follow", "thread");
      });

      expect(cancelFrame).not.toHaveBeenCalledWith(9_001);
      expect(historyCalls).toBe(2);
    } finally {
      requestFrame.mockRestore();
      cancelFrame.mockRestore();
      resizeObserver.restore();
    }
  });

  it("scrolls to the bottom after loading a session from the blank new-chat page", async () => {
    const client = makeClient();
    const scrollTo = vi.fn();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Achat-a/webui-thread")) {
          return httpJson(
            transcriptFromSimpleMessages([
              { role: "user", content: "question" },
              { role: "assistant", content: "loaded answer" },
            ]),
          );
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    const { container, rerender } = render(
      wrap(
        client,
        <ThreadShell
          session={null}
          title="nanobot"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    expect(screen.getByText(HERO_GREETING_PATTERN)).toBeInTheDocument();
    const scroller = container.querySelector(".thread-viewport-scrollbar") as HTMLElement;
    Object.defineProperties(scroller, {
      scrollHeight: { configurable: true, value: 2400 },
      clientHeight: { configurable: true, value: 600 },
      scrollTop: { configurable: true, writable: true, value: 0 },
      scrollTo: { configurable: true, value: scrollTo },
    });
    scrollTo.mockClear();

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("chat-a")}
            title="Chat chat-a"
            onToggleSidebar={() => {}}
            onNewChat={() => {}}
          />,
        ),
      );
    });

    await waitFor(() => expect(screen.getByText(replyText("loaded answer"))).toBeInTheDocument());
    await waitFor(() => expect(scroller.scrollTop).toBe(1800));
  });

  it("opens slash commands on the blank welcome page", async () => {
    const client = makeClient();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/api/commands")) {
          return httpJson({
            commands: [
              {
                command: "/history",
                title: "Show conversation history",
                description: "Print the last N persisted messages.",
                icon: "history",
                arg_hint: "[n]",
                lifecycle: "side_channel",
                accepts_args: true,
              },
            ],
          });
        }
        return {
          ok: false,
          status: 404,
          json: async () => ({}),
        };
      }),
    );

    render(
      wrap(
        client,
        <ThreadShell
          session={null}
          title="nanobot"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await waitFor(() => expect(fetch).toHaveBeenCalledWith(
      "/api/commands",
      expect.objectContaining({
        headers: { Authorization: "Bearer tok" },
      }),
    ));

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "/" },
    });

    expect(screen.getByRole("listbox", { name: "Slash commands" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /\/history/i })).toBeInTheDocument();
  });

  it("does not bring back welcome cards when image mode is enabled", async () => {
    const client = makeClient();
    const settings = modelSettings("deepseek-v4-pro", "deepseek");
    render(
      wrap(
        client,
        <ThreadShell
          session={null}
          title="nanobot"
          onToggleSidebar={() => {}}
          onNewChat={() => {}}
          settingsSnapshot={{
            ...settings,
            image_generation: {
              ...settings.image_generation,
              enabled: true,
              provider_configured: true,
            },
          }}
        />,
      ),
    );
    await act(async () => {});

    expect(screen.queryByText("Design an app icon")).not.toBeInTheDocument();
    expect(screen.queryByText("Write code")).not.toBeInTheDocument();

    expect(screen.queryByText("Design an app icon")).not.toBeInTheDocument();
    expect(screen.queryByText("Write code")).not.toBeInTheDocument();
  });

  it("surfaces a dismissible banner for an uncorrelated message_too_big error", async () => {
    const client = makeClient();
    const onNewChat = vi.fn().mockResolvedValue("chat-a");

    render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-a")}
          title="Chat chat-a"
          onToggleSidebar={() => {}}
          onGoHome={() => {}}
          onNewChat={onNewChat}
        />,
      ),
    );

    // No banner yet: only appears once the client emits a matching error.
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();

    await act(async () => {});
    await act(async () => {
      client._emitError({ kind: "message_too_big" });
    });

    const banner = await screen.findByRole("alert");
    expect(banner).toHaveTextContent("Message too large");

    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }));

    await waitFor(() => {
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    });
  });

  it("keeps a terminal model failure visible until the next user action", async () => {
    const client = makeClient();
    await act(async () => {
      await i18n.changeLanguage("zh-CN");
    });

    render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-model-failure")}
          title="Chat model failure"
          onToggleSidebar={() => {}}
          onGoHome={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await act(async () => {});
    act(() => {
      client._emitChat("chat-model-failure", {
        event: "turn_end",
        chat_id: "chat-model-failure",
        turn_id: "turn-model-failure",
        outcome: "failed",
        failure_kind: "model",
        failure_error_kind: "connection",
        failure_attempts: 4,
        failure_message: "Unlocalized server failure",
      });
    });

    const banner = await screen.findByRole("alert");
    expect(banner).toHaveTextContent("无法连接模型提供商");
    expect(banner).toHaveTextContent(
      "模型提供商请求在第 4 次尝试后仍然失败，已停止重试。请检查提供商配置或服务状态后重试。",
    );
    expect(banner).not.toHaveTextContent("Unlocalized server failure");

    fireEvent.change(screen.getByLabelText("消息输入框"), {
      target: { value: "try again" },
    });
    fireEvent.click(screen.getByRole("button", { name: "发送消息" }));

    await waitFor(() => {
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    });
  });

  it("shows context-budget recovery when a model request is rejected locally", async () => {
    const client = makeClient();
    render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-context-failure")}
          title="Context failure"
          onToggleSidebar={() => {}}
          onGoHome={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    await act(async () => {});
    act(() => {
      client._emitChat("chat-context-failure", {
        event: "turn_end",
        chat_id: "chat-context-failure",
        turn_id: "turn-context-failure",
        outcome: "failed",
        failure_kind: "model",
        failure_error_kind: "context_length",
      });
    });

    const banner = await screen.findByRole("alert");
    expect(banner).toHaveTextContent("Model request exceeds the context budget");
    expect(banner).toHaveTextContent("Start a new chat");
    expect(banner).toHaveTextContent("larger context window");
    expect(banner).not.toHaveTextContent("provider configuration");
  });

  it("retries a rejected text message once while the new send is pending", async () => {
    const client = makeClient();
    const chatId = "retry-text";
    render(wrap(client, <ThreadShell session={session(chatId)} title="Retry text" onToggleSidebar={() => {}} />));
    fireEvent.change(screen.getByLabelText("Message input"), { target: { value: "Try this text" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expect(client.sendMessage).toHaveBeenCalledTimes(1));
    const turnId = client.sendMessage.mock.calls[0][3]?.turnId;
    act(() => client._emitError({ kind: "turn_rejected", chatId, turnId,
      detail: "not_admitted", reason: "busy_new_request" }));
    const retry = await screen.findByRole("button", { name: "Retry" });
    act(() => { retry.click(); retry.click(); });
    await waitFor(() => expect(client.sendMessage).toHaveBeenCalledTimes(2));
    expect(client.sendMessage.mock.calls[1][1]).toBe("Try this text");
    await waitFor(() => expect(screen.getAllByText("Try this text")).toHaveLength(1));
    expect(screen.queryByRole("button", { name: "Retry" })).toBeNull();
  });

  it("moves a correlated delivery error from the banner into the failed message tooltip", async () => {
    const client = makeClient();

    render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-inline-error")}
          title="Chat inline error"
          onToggleSidebar={() => {}}
          onGoHome={() => {}}
          onNewChat={() => {}}
        />,
      ),
    );

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "oversized payload" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expect(client.sendMessage).toHaveBeenCalledTimes(1));
    const turnId = client.sendMessage.mock.calls[0][3]?.turnId;
    expect(turnId).toEqual(expect.any(String));

    await act(async () => {
      client._emitError({
        kind: "message_too_big",
        chatId: "chat-inline-error",
        turnId,
      });
    });

    expect(screen.queryByRole("button", { name: "Dismiss" })).not.toBeInTheDocument();
    const status = screen.getByRole("button", {
      name: "Not sent: Message too large",
    });
    expect(screen.getByRole("alert")).toHaveClass("sr-only");
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument();

    fireEvent.focus(status);

    expect(await screen.findByRole("tooltip")).toHaveTextContent(
      "The server rejected your last message because it exceeded the size limit.",
    );
  });

  it("clears the stream error banner when the user switches to another chat", async () => {
    const client = makeClient();
    const onNewChat = vi.fn().mockResolvedValue("chat-a");

    const { rerender } = render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-a")}
          title="Chat chat-a"
          onToggleSidebar={() => {}}
          onGoHome={() => {}}
          onNewChat={onNewChat}
        />,
      ),
    );

    await act(async () => {});
    await act(async () => {
      client._emitError({ kind: "message_too_big" });
    });
    expect(await screen.findByRole("alert")).toBeInTheDocument();

    // Switch to a different chat. The banner was about the *previous* send
    // in chat-a; it must not leak into chat-b's view.
    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("chat-b")}
            title="Chat chat-b"
            onToggleSidebar={() => {}}
            onGoHome={() => {}}
            onNewChat={onNewChat}
          />,
        ),
      );
    });

    await waitFor(() => {
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    });
  });

  it("clears the previous thread immediately while the next session loads", async () => {
    const client = makeClient();
    const onNewChat = vi.fn().mockResolvedValue("chat-b");
    let resolveChatB:
      | ((value: { ok: boolean; status: number; json: () => Promise<unknown> }) => void)
      | null = null;
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Achat-a/webui-thread")) {
          return Promise.resolve(
            httpJson(
              transcriptFromSimpleMessages([{ role: "assistant", content: "from chat a" }]),
            ),
          );
        }
        if (url.includes("websocket%3Achat-b/webui-thread")) {
          return new Promise((resolve) => {
            resolveChatB = resolve;
          });
        }
        return Promise.resolve({
          ok: false,
          status: 404,
          json: async () => ({}),
        });
      }),
    );

    const { rerender } = render(
      wrap(
        client,
        <ThreadShell
          session={session("chat-a")}
          title="Chat chat-a"
          onToggleSidebar={() => {}}
          onGoHome={() => {}}
          onNewChat={onNewChat}
        />,
      ),
    );

    await waitFor(() => expect(screen.getByText(replyText("from chat a"))).toBeInTheDocument());

    await act(async () => {
      rerender(
        wrap(
          client,
          <ThreadShell
            session={session("chat-b")}
            title="Chat chat-b"
            onToggleSidebar={() => {}}
            onGoHome={() => {}}
            onNewChat={onNewChat}
          />,
        ),
      );
    });

    expect(screen.queryByText(replyText("from chat a"))).not.toBeInTheDocument();
    expect(screen.getByText("Loading conversation…")).toBeInTheDocument();
    const loadingState = screen.getByTestId("conversation-loading-state");
    expect(loadingState).toHaveClass(
      "sm:pl-[var(--thread-column-start,1rem)]",
      "sm:pr-[var(--thread-column-end,1rem)]",
    );
    expect(loadingState.querySelector(".max-w-\\[46rem\\]")).toBeInTheDocument();

    await act(async () => {
      resolveChatB?.(
        httpJson(transcriptFromSimpleMessages([{ role: "assistant", content: "from chat b" }])),
      );
    });

    await waitFor(() => expect(screen.getByText(replyText("from chat b"))).toBeInTheDocument());
    expect(screen.queryByText(replyText("from chat a"))).not.toBeInTheDocument();
  });

  it("shows newly persisted replies when returning to a chat with loaded child rows", async () => {
    const client = makeClient();
    const firstKey = "websocket:with-children";
    let added = false;
    const children = ["a", "b"].map((id) => ({
      history_kind: "summary",
      parent_session_key: firstKey,
      root_key: firstKey,
      child_session_key: `delegated:probe-${id}`,
      child_id: `probe-${id}`,
      profile: "worker",
      state: "completed",
      outcome: "completed",
      task_label: `Finished child ${id}`,
      task_label_truncated: false,
      result_summary: null,
      result_summary_truncated: false,
      runtime_generation: null, parent_run_id: null, child_run_id: null,
      parent_store_identity: null, parent_incarnation: null, parent_generation: null,
      root_store_identity: null, root_incarnation: null, root_generation: null,
      child_store_identity: null, child_incarnation: null, child_generation: null,
      run_sequence: null, state_sequence: null, control_epoch: null, can_stop: false,
    }));
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes(encodeURIComponent(firstKey) + "/delegated-children")) {
        if (added) return { ok: false, status: 503, json: async () => ({}) };
        return httpJson({ schemaVersion: 3, parentSessionKey: firstKey, children });
      }
      if (url.includes(encodeURIComponent(firstKey) + "/webui-thread")) {
        const replies = added ? ["First saved reply", "Later saved reply"] : ["First saved reply"];
        const base = transcriptFromSimpleMessages(
          replies.map((content) => ({ role: "assistant", content })),
        );
        return httpJson({
          ...base,
          // The child row is what triggers the delegated-children request.
          messages: [
            ...base.messages,
            delegatedChildRow(firstKey, "probe-anchor", "Loaded child anchor"),
          ],
        });
      }
      if (url.includes("websocket%3Aaway/webui-thread")) {
        return httpJson(transcriptFromSimpleMessages([{ role: "assistant", content: "Other chat" }]));
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }));
    const open = (id: string) => wrap(client, (
      <ThreadShell session={session(id)} title={id} onToggleSidebar={() => {}} />
    ));
    const { rerender } = render(open("with-children"));
    expect(await screen.findByLabelText("Finished child b")).toBeVisible();

    rerender(open("away"));
    expect(await screen.findByText(replyText("Other chat"))).toBeVisible();

    added = true;
    rerender(open("with-children"));
    expect(await screen.findByText(replyText("Later saved reply"))).toBeVisible();
    expect(screen.getByLabelText("Finished child b")).toBeVisible();
    expect(await screen.findByText(/Delegated activity could not be fully verified/)).toBeVisible();
  });

  it("shows the transcript while delegated activity loads and ignores the old chat's reply", async () => {
    const client = makeClient();
    const childRequests = new Map<string, (response: ReturnType<typeof httpJson>) => void>();
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      for (const chat of ["a", "b"]) {
        const path = `websocket%3Aopening-${chat}/`;
        if (url.includes(path + "webui-thread")) {
          return Promise.resolve(httpJson({
            ...transcriptFromSimpleMessages([
              { role: "assistant", content: `Saved reply in chat ${chat}` },
            ]),
            messages: [
              ...transcriptFromSimpleMessages([
                { role: "assistant", content: `Saved reply in chat ${chat}` },
              ]).messages,
              // A child row is what makes the client request delegated
              // children; the assertion below proves the transcript still
              // renders while that request is outstanding.
              delegatedChildRow(`websocket:opening-${chat}`, `opening-${chat}-child`,
                `Child in chat ${chat}`),
            ],
          }));
        }
        if (url.includes(path + "delegated-children")) {
          return new Promise<ReturnType<typeof httpJson>>((resolve) => {
            childRequests.set(chat, resolve);
          });
        }
      }
      return Promise.resolve({ ok: false, status: 404, json: async () => ({}) });
    }));

    const open = (chat: string) => wrap(client, (
      <ThreadShell session={session(`opening-${chat}`)} title={`Chat ${chat}`} onToggleSidebar={() => {}} />
    ));
    const { rerender } = render(open("a"));
    expect(await screen.findByText(replyText("Saved reply in chat a"))).toBeVisible();
    expect(childRequests.has("a")).toBe(true);
    expect(screen.queryByText("Loading conversation…")).not.toBeInTheDocument();

    rerender(open("b"));
    expect(await screen.findByText(replyText("Saved reply in chat b"))).toBeVisible();
    expect(childRequests.has("b")).toBe(true);
    expect(screen.queryByText(replyText("Saved reply in chat a"))).not.toBeInTheDocument();

    await act(async () => {
      childRequests.get("a")?.(httpJson({
        schemaVersion: 1,
        parentSessionKey: "websocket:opening-a",
        children: [{
          history_kind: "summary",
          parent_session_key: "websocket:opening-a",
          root_key: "websocket:opening-a",
          child_session_key: "delegated:late", child_id: "late",
          profile: "worker", state: "completed", outcome: "completed",
          task_label: "Late activity from chat a", task_label_truncated: false,
          result_summary: null, result_summary_truncated: false,
          runtime_generation: null, parent_run_id: null, child_run_id: null,
          parent_store_identity: null, parent_incarnation: null, parent_generation: null,
          root_store_identity: null, root_incarnation: null, root_generation: null,
          child_store_identity: null, child_incarnation: null, child_generation: null,
          run_sequence: null, state_sequence: null, control_epoch: null, can_stop: false,
        }],
      }));
      childRequests.get("b")?.({ ok: false, status: 503, json: async () => ({}) });
    });

    expect(await screen.findByText(/Delegated activity could not be fully verified/)).toBeVisible();
    expect(screen.getByText(replyText("Saved reply in chat b"))).toBeVisible();
    expect(screen.queryByLabelText("Late activity from chat a")).not.toBeInTheDocument();
  });

  it("updates @ CLI app suggestions when settings broadcasts an install", async () => {
    const client = makeClient();
    render(wrap(
      client,
      <ThreadShell
        session={session("chat-cli-apps")}
        title="Chat chat-cli-apps"
        onToggleSidebar={() => {}}
        onGoHome={() => {}}
        onNewChat={() => {}}
      />,
    ));

    const input = await screen.findByLabelText("Message input");
    expect(screen.queryByRole("listbox", { name: "Mentions" })).not.toBeInTheDocument();

    const payload: CliAppsPayload = {
      apps: [{
        name: "gimp",
        display_name: "GIMP",
        category: "image",
        description: "Image editing",
        requires: "",
        source: "harness",
        entry_point: "cli-anything-gimp",
        install_supported: true,
        installed: true,
        available: true,
        status: "installed",
        logo_url: null,
        brand_color: "#5C5543",
        skill_installed: true,
      }],
      installed_count: 1,
      catalog_updated_at: "2026-04-18",
    };

    await act(async () => {
      window.dispatchEvent(new CustomEvent(CLI_APPS_CHANGED_EVENT, { detail: payload }));
    });
    fireEvent.change(input, { target: { value: "@", selectionStart: 1 } });

    expect(screen.getByRole("listbox", { name: "Mentions" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /@gimp/i })).toBeInTheDocument();
  });

  it("does not let an older catalog request overwrite a newer install event", async () => {
    const client = makeClient();
    let resolveCatalog!: (response: Response) => void;
    const pendingCatalog = new Promise<Response>((resolve) => {
      resolveCatalog = resolve;
    });
    vi.mocked(fetch).mockImplementation((input) => {
      if (String(input).includes("/api/settings/cli-apps?installed_only=1")) {
        return pendingCatalog;
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        json: async () => ({}),
      } as Response);
    });
    render(wrap(
      client,
      <ThreadShell
        session={session("chat-cli-race")}
        title="Chat chat-cli-race"
        onToggleSidebar={() => {}}
        onGoHome={() => {}}
        onNewChat={() => {}}
      />,
    ));

    const input = await screen.findByLabelText("Message input");
    await waitFor(() => expect(fetch).toHaveBeenCalledWith(
      "/api/settings/cli-apps?installed_only=1",
      expect.anything(),
    ));
    const payload: CliAppsPayload = {
      apps: [{
        name: "gimp",
        display_name: "GIMP",
        category: "image",
        description: "Image editing",
        requires: "",
        source: "harness",
        entry_point: "cli-anything-gimp",
        install_supported: true,
        installed: true,
        available: true,
        status: "installed",
        logo_url: null,
        brand_color: "#5C5543",
        skill_installed: true,
      }],
      installed_count: 1,
      catalog_updated_at: "2026-07-30",
    };
    await act(async () => {
      window.dispatchEvent(new CustomEvent(CLI_APPS_CHANGED_EVENT, { detail: payload }));
      resolveCatalog(httpJson({ apps: [], installed_count: 0 }));
      await pendingCatalog;
    });

    fireEvent.change(input, { target: { value: "@", selectionStart: 1 } });
    expect(screen.getByRole("option", { name: /@gimp/i })).toBeInTheDocument();
  });

  it("keeps installed app mentions available during transient catalog refresh failures", async () => {
    const client = makeClient();
    const payload: CliAppsPayload = {
      apps: [{
        name: "obsidian-agent-cli",
        display_name: "Obsidian",
        category: "productivity",
        description: "Obsidian automation",
        requires: "",
        source: "harness",
        entry_point: "cli-anything-obsidian",
        install_supported: true,
        installed: true,
        available: true,
        status: "installed",
        logo_url: null,
        brand_color: "#7C3AED",
        skill_installed: true,
      }],
      installed_count: 1,
      catalog_updated_at: "2026-07-14",
    };
    vi.mocked(fetch).mockImplementation(async (input) => {
      if (String(input).includes("/api/settings/cli-apps?installed_only=1")) {
        throw new Error("temporary catalog failure");
      }
      return {
        ok: false,
        status: 404,
        json: async () => ({}),
      } as Response;
    });

    render(wrap(
      client,
      <ThreadShell
        session={session("chat-cli-refresh")}
        title="Chat chat-cli-refresh"
        onToggleSidebar={() => {}}
        onGoHome={() => {}}
        onNewChat={() => {}}
      />,
    ));

    const input = await screen.findByLabelText("Message input");
    await act(async () => {
      window.dispatchEvent(new CustomEvent(CLI_APPS_CHANGED_EVENT, { detail: payload }));
    });
    const mention = "@obsidian-agent-cli";
    fireEvent.change(input, { target: { value: mention, selectionStart: mention.length } });
    expect(screen.getByRole("option", { name: /@obsidian-agent-cli/i })).toBeInTheDocument();

    await act(async () => {
      window.dispatchEvent(new Event("focus"));
      await Promise.resolve();
    });

    expect(screen.getByRole("option", { name: /@obsidian-agent-cli/i })).toBeInTheDocument();
    expect(screen.getByTestId("composer-cli-mention-obsidian-agent-cli")).toHaveTextContent(
      "@obsidian-agent-cli",
    );
  });

  it("offers sessions across projects in restricted mode", async () => {
    const client = makeClient();
    const currentScope = {
      project_path: "/projects/current",
      access_mode: "restricted" as const,
    };
    const sameProject = {
      ...session("same-project"),
      title: "Same project",
      workspaceScope: currentScope,
      handle: {
        id: "handle_11111111111111111111111111111111",
        name: "same-1111111111",
      },
    };
    const otherProject = {
      ...session("other-project"),
      title: "Other project",
      workspaceScope: {
        project_path: "/projects/other",
        access_mode: "restricted" as const,
      },
      handle: {
        id: "handle_22222222222222222222222222222222",
        name: "other-2222222222",
      },
    };

    render(wrap(
      client,
      <ThreadShell
        session={session("current")}
        sessions={[sameProject, otherProject]}
        title="Current"
        onToggleSidebar={() => {}}
        workspaceScope={currentScope}
      />,
    ));

    const input = await screen.findByLabelText("Message input");
    fireEvent.change(input, { target: { value: "@", selectionStart: 1 } });

    expect(screen.getByRole("option", { name: /Same project/i })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /Other project/i })).toBeInTheDocument();
  });

  it("allows a new turn after a completed recovery state", async () => {
    const client = makeClient();
    render(wrap(
      client,
      <ThreadShell
        session={session("recovered-chat")}
        title="Recovered chat"
        onToggleSidebar={() => {}}
      />,
    ));

    const input = await screen.findByLabelText("Message input");
    act(() => {
      client._emitChat("recovered-chat", {
        event: "recovery_state",
        chat_id: "recovered-chat",
        recovery_id: "recovery-1",
        status: "recovered",
      });
    });

    fireEvent.change(input, { target: { value: "start the next task" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    expect(client.sendMessage).toHaveBeenCalledOnce();
    expect(screen.getByRole("button", { name: "Stop response" })).toBeInTheDocument();
  });

  it("reveals an unloaded multi-prompt Steer target end-to-end and isolates live streaming while away from tail", async () => {
    const client = makeClient();
    const chatId = "long-reveal-chat";
    const key = `websocket:${chatId}`;
    const origin = {
      store_identity: "store-long",
      session_key: key,
      incarnation: "inc-long",
      generation: 0,
    };
    const latestMessages: UIMessage[] = [
      { id: "u-119", promptId: "evt-u-119", role: "user", content: "Prompt 119", createdAt: 119_000, turnOrdinal: 119 },
      { id: "a-119", role: "assistant", content: "Reply 119", createdAt: 119_500 },
    ];
    const aroundSteer15Messages: UIMessage[] = [
      { id: "u-15", promptId: "evt-u-15", role: "user", content: "Prompt 15", createdAt: 15_000, turnOrdinal: 15 },
      { id: "a-15a", role: "assistant", content: "Reply before steer mentioning turn_end", createdAt: 15_200 },
      { id: "u-steer-15", promptId: "evt-steer-15", role: "user", content: "Steer 15 exact target", createdAt: 15_400, turnOrdinal: 15 },
      { id: "a-15b", role: "assistant", content: "Reply after steer 15", createdAt: 15_600 },
    ];

    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = new URL(String(input), "https://example.test");
      if (url.pathname.endsWith("/webui-thread") && url.searchParams.get("view") === "controls") {
        return Promise.resolve(httpJson({
          sessionKey: key,
          stop_target: null,
          workspace_access_request: null,
          workspace_permissions: null,
        }));
      }
      if (url.pathname.endsWith("/webui-thread") && url.searchParams.get("direction") === "around") {
        const around = url.searchParams.get("around");
        if (around === "loc-steer-15") {
          return Promise.resolve(httpJson({
            schemaVersion: 3,
            view: "history",
            sessionKey: key,
            source: origin,
            messages: aroundSteer15Messages,
            page: {
              before_cursor: "b-14",
              after_cursor: "a-16",
              has_more_before: true,
              has_more_after: true,
              total_turn_count: 120,
              total_prompt_count: 121,
              target_prompt_id: "evt-steer-15",
              coverage: "indexed",
            },
          }));
        }
        return Promise.resolve(new Response(JSON.stringify({ error: "stale_history_cursor" }), {
          status: 409,
          headers: { "content-type": "application/json" },
        }));
      }
      if (url.pathname.endsWith("/webui-thread")) {
        return Promise.resolve(httpJson({
          schemaVersion: 3,
          view: "history",
          sessionKey: key,
          source: origin,
          messages: latestMessages,
          page: {
            before_cursor: "b-118",
            after_cursor: null,
            has_more_before: true,
            has_more_after: false,
            total_turn_count: 120,
            total_prompt_count: 121,
            coverage: "indexed",
          },
        }));
      }
      if (url.pathname.endsWith("/turns")) {
        const before = url.searchParams.get("before");
        if (before === "idx-page-1") {
          return Promise.resolve(httpJson({
            schemaVersion: 3,
            sessionKey: key,
            turns: [{ ordinal: 15, label: "Prompt 15", created_at: 15_000, cursor: "c-15" }],
            prompts: [
              {
                prompt_id: "evt-u-15",
                turn_ordinal: 15,
                prompt_ordinal: 15,
                label: "Prompt 15",
                created_at: 15_000,
                locator: "loc-u-15",
              },
              {
                prompt_id: "evt-steer-15",
                turn_ordinal: 15,
                prompt_ordinal: 16,
                label: "Steer 15 exact target",
                created_at: 15_400,
                locator: "loc-steer-15",
              },
            ],
            total_turn_count: 120,
            total_prompt_count: 121,
            page: { before_cursor: null, has_more_before: false, loaded_prompt_count: 2 },
          }));
        }
        return Promise.resolve(httpJson({
          schemaVersion: 3,
          sessionKey: key,
          turns: [{ ordinal: 119, label: "Prompt 119", created_at: 119_000, cursor: "c-119" }],
          prompts: [
            {
              prompt_id: "evt-u-119",
              turn_ordinal: 119,
              prompt_ordinal: 120,
              label: "Prompt 119",
              created_at: 119_000,
              locator: "loc-u-119",
            },
          ],
          total_turn_count: 120,
          total_prompt_count: 121,
          page: { before_cursor: "idx-page-1", has_more_before: true, loaded_prompt_count: 1 },
        }));
      }
      return Promise.resolve(new Response(null, { status: 404 }));
    }));

    const { container } = render(wrap(
      client,
      <ThreadShell
        session={session(chatId)}
        title="Long chat"
        onToggleSidebar={() => {}}
      />,
    ));

    // 1. Latest window paints first.
    expect(await screen.findByText("Prompt 119")).toBeInTheDocument();

    // 2. Open navigator, load older summary range, select Steer 15 (not loaded or mounted).
    fireEvent.click(screen.getByRole("button", { name: "Open prompt navigator" }));
    const loadOlderSummary = await screen.findByTestId("prompt-navigator-load-older");
    fireEvent.click(loadOlderSummary);
    const steerChoice = await screen.findByRole("button", {
      name: "Jump to prompt: Steer 15 exact target",
    });
    fireEvent.click(steerChoice);

    // 3. Real fetch -> mount -> scroll + highlight lands on the exact Steer prompt.
    expect(await screen.findByText("Steer 15 exact target")).toBeInTheDocument();
    await waitFor(() => {
      const targetEl = container.querySelector<HTMLElement>('[data-prompt-key="evt-steer-15"]');
      expect(targetEl).toBeTruthy();
      expect(targetEl?.dataset.promptHighlighted).toBe("true");
    });

    // 4. Live streaming at the tail must not splice into turn 15's window.
    act(() => {
      client._emitChat(chatId, {
        event: "goal_status",
        chat_id: chatId,
        status: "running",
        started_at: 1_700_000_500,
        turn_id: "live-tail-turn",
      });
      client._emitChat(chatId, {
        event: "delta",
        chat_id: chatId,
        turn_id: "live-tail-turn",
        text: "Streaming tail token should not appear in turn 15",
      });
    });
    expect(screen.getByText("Steer 15 exact target")).toBeInTheDocument();
    expect(screen.queryByText(/Streaming tail token/)).not.toBeInTheDocument();

    // 5. Go to latest shows live activity and restores the real tail on click.
    const latestButton = screen.getByRole("button", { name: "Go to latest" });
    expect(latestButton).toHaveAttribute("data-tail-activity", "true");
    fireEvent.click(latestButton);
    expect(await screen.findByText("Prompt 119")).toBeInTheDocument();
  });


  it("retains latest qualified context usage while viewing an older history window", async () => {
    const client = makeClient();
    const chatId = "context-window-independent";
    const key = `websocket:${chatId}`;
    const origin = {
      store_identity: "store-ctx",
      session_key: key,
      incarnation: "inc-ctx",
      generation: 0,
    };
    const latestMessages: UIMessage[] = [
      { id: "u-119", turnId: "t-119", promptId: "evt-u-119", role: "user", content: "Prompt 119", createdAt: 119_000, turnOrdinal: 119 },
      {
        id: "a-119",
        turnId: "t-119",
        role: "assistant",
        content: "Reply 119",
        createdAt: 119_500,
        contextUsage: { contextTokens: 40_000, contextWindowTokens: 100_000, completionTurnSeq: 2 },
      },
    ];
    const olderWindowMessages: UIMessage[] = [
      { id: "u-15", turnId: "t-15", promptId: "evt-u-15", role: "user", content: "Prompt 15", createdAt: 15_000, turnOrdinal: 15 },
      {
        id: "a-15",
        turnId: "t-15",
        role: "assistant",
        content: "Reply 15",
        createdAt: 15_200,
        contextUsage: { contextTokens: 10_000, contextWindowTokens: 100_000, completionTurnSeq: 2 },
      },
    ];

    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = new URL(String(input), "https://example.test");
      if (url.pathname.endsWith("/webui-thread") && url.searchParams.get("view") === "controls") {
        return Promise.resolve(httpJson({
          sessionKey: key,
          stop_target: null,
          workspace_access_request: null,
          workspace_permissions: null,
        }));
      }
      if (url.pathname.endsWith("/webui-thread") && url.searchParams.get("direction") === "around") {
        return Promise.resolve(httpJson({
          schemaVersion: 3,
          view: "history",
          sessionKey: key,
          source: origin,
          messages: olderWindowMessages,
          page: {
            before_cursor: "b-14",
            after_cursor: "a-16",
            has_more_before: true,
            has_more_after: true,
            total_turn_count: 120,
            total_prompt_count: 120,
            target_prompt_id: "evt-u-15",
            coverage: "indexed",
          },
        }));
      }
      if (url.pathname.endsWith("/webui-thread")) {
        return Promise.resolve(httpJson({
          schemaVersion: 3,
          view: "history",
          sessionKey: key,
          source: origin,
          messages: latestMessages,
          page: {
            before_cursor: "b-118",
            after_cursor: null,
            has_more_before: true,
            has_more_after: false,
            total_turn_count: 120,
            total_prompt_count: 120,
            coverage: "indexed",
          },
        }));
      }
      if (url.pathname.endsWith("/turns")) {
        return Promise.resolve(httpJson({
          schemaVersion: 3,
          sessionKey: key,
          turns: [{ ordinal: 15, label: "Prompt 15", created_at: 15_000, cursor: "c-15" }],
          prompts: [{
            prompt_id: "evt-u-15",
            turn_ordinal: 15,
            prompt_ordinal: 15,
            label: "Prompt 15",
            created_at: 15_000,
            locator: "loc-u-15",
          }],
          total_turn_count: 120,
          total_prompt_count: 120,
          page: { before_cursor: null, has_more_before: false, loaded_prompt_count: 1 },
        }));
      }
      return Promise.resolve(new Response(null, { status: 404 }));
    }));

    render(wrap(
      client,
      <ThreadShell
        session={session(chatId)}
        title="Context usage chat"
        onToggleSidebar={() => {}}
        settingsSnapshot={modelSettings("test-model", "deepseek")}
      />,
    ));

    expect(await screen.findByText("Prompt 119")).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "Context 40%. Open context usage" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Open prompt navigator" }));
    fireEvent.click(await screen.findByRole("button", { name: "Jump to prompt: Prompt 15" }));

    expect(await screen.findByText("Prompt 15")).toBeInTheDocument();
    // While viewing turn 15 (hasMoreAfter === true), the meter must keep the tail's 40%
    // rather than reverting to turn 15's 10% or disappearing.
    expect(screen.getByRole("button", { name: "Context 40%. Open context usage" })).toBeInTheDocument();
  });

  it("docks artifacts in the inspector from the side panel toggle and removes the duplicate assets button", async () => {
    const resizeObserver = stubThreadResizeObserver();
    const client = makeClient();
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Aassets-dock/webui-thread")) {
          return Promise.resolve(httpJson(transcriptFromSimpleMessages([
            { role: "user", content: "paint a lighthouse" },
            { role: "assistant", content: "Here are the candidates." },
          ])));
        }
        if (url.includes("/artifacts?")) {
          return Promise.resolve(httpJson({
            schemaVersion: 1,
            sessionKey: "websocket:assets-dock",
            total: 1,
            counts: { plan: 0, document: 0, media: 1 },
            artifacts: [{
              id: "a1",
              kind: "media",
              title: "a1.png",
              path: "media/a1.png",
              previewPath: "/media/a1.png",
              mime: "image/png",
              sizeBytes: 10,
              url: "/api/media/sig/a1",
              turnId: "turn-1",
              createdAt: 1_793_438_338_000,
              updatedAt: 1_793_438_338_000,
              source: "media_tool",
            }],
          }));
        }
        return Promise.resolve(new Response(null, { status: 404 }));
      }),
    );

    try {
      const { container } = render(wrap(
        client,
        <ThreadShell
          session={session("assets-dock")}
          title="Assets dock"
          onToggleSidebar={() => {}}
        />,
      ));

      await screen.findByText(replyText("Here are the candidates."));
      const shell = container.querySelector("section") as HTMLElement;
      Object.defineProperty(shell, "clientWidth", { configurable: true, value: 2_000 });
      const observer = resizeObserver.observers.find((entry) => entry.elements.includes(shell));
      expect(observer).toBeDefined();
      act(() => {
        observer!.callback([], observer as unknown as ResizeObserver);
      });

      expect(screen.queryByRole("button", { name: "Open generated assets" })).not.toBeInTheDocument();
      const panelToggle = screen.getByRole("button", { name: "Toggle side panel" });
      expect(panelToggle).toHaveAttribute("aria-pressed", "false");
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

      fireEvent.click(panelToggle);

      // Docked pane: Artifacts opens as a tab, not a dialog, and the media tile loads.
      expect(await screen.findByRole("tab", { name: "Artifacts" })).toHaveAttribute(
        "aria-selected",
        "true",
      );
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
      const mediaGrid = await screen.findByTestId("artifact-media-grid");
      expect(within(mediaGrid).getByRole("button", { name: "Open a1.png" })).toBeInTheDocument();

      // Side-panel toggle stays on the right side in the inspector header,
      // while Session summary stays in the chat toolbar.
      const inspectorActions = screen.getByTestId("inspector-header-actions");
      const dockedPanelToggle = within(inspectorActions).getByRole("button", { name: "Toggle side panel" });
      expect(dockedPanelToggle).toHaveAttribute("aria-pressed", "true");
      expect(dockedPanelToggle.className).not.toContain("bg-accent/45");
      expect(
        within(screen.getByTestId("thread-header")).getByRole("button", { name: "Session details" }),
      ).toBeInTheDocument();

      fireEvent.click(dockedPanelToggle);

      await waitFor(() => {
        expect(
          within(screen.getByTestId("thread-header")).getByRole("button", { name: "Toggle side panel" }),
        ).toHaveAttribute("aria-pressed", "false");
        expect(screen.getByTestId("artifact-media-grid")).not.toBeVisible();
      });
    } finally {
      resizeObserver.restore();
    }
  });

  describe("browser tab", () => {
    const browserView = {
      view_id: "view-1",
      session_key: "websocket:browser-tab",
      url: "https://example.com/",
      title: "Example",
      loading: false,
      can_go_back: false,
      can_go_forward: false,
      user_control: false,
      crashed: false,
    };

    function installBridge(available: boolean) {
      const api = {
        available: () => Promise.resolve(available),
        place: vi.fn(),
        navigate: vi.fn(),
        takeControl: vi.fn(),
        onEvent: () => () => {},
      };
      (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop = { browser: api };
      return api;
    }

    async function renderWide(client: ReturnType<typeof makeClient>, width = 2_000) {
      const resizeObserver = stubThreadResizeObserver();
      vi.stubGlobal(
        "fetch",
        vi.fn((input: RequestInfo | URL) => Promise.resolve(
          String(input).includes("websocket%3Abrowser-tab/webui-thread")
            ? httpJson(transcriptFromSimpleMessages([{ role: "user", content: "open the docs" }]))
            : new Response(null, { status: 404 }),
        )),
      );
      const { container } = render(wrap(
        client,
        <ThreadShell session={session("browser-tab")} title="Browser tab" onToggleSidebar={() => {}} />,
      ));
      await screen.findByText("open the docs");
      const shell = container.querySelector("section") as HTMLElement;
      const resize = (value: number) => {
        Object.defineProperty(shell, "clientWidth", { configurable: true, value });
        const observer = resizeObserver.observers.find((entry) => entry.elements.includes(shell));
        act(() => {
          observer!.callback([], observer as unknown as ResizeObserver);
        });
      };
      resize(width);
      return Object.assign(resizeObserver, { resize });
    }

    it("opens a user-controlled page from New tab and returns to the same page", async () => {
      const api = installBridge(true);
      const open = vi.fn().mockResolvedValue(browserView.view_id);
      Object.assign(api, { open });
      const client = makeClient();
      const resizeObserver = await renderWide(client);
      try {
        await act(async () => {
          client.emitBrowserViews({ event: "browser_view_state", available: true, views: [] });
        });
        fireEvent.click(await screen.findByRole("button", { name: "New tab" }));
        const field = await screen.findByPlaceholderText("Search session files or enter a URL");
        const url = "https://example.org";
        fireEvent.change(field, { target: { value: url } });
        fireEvent.submit(field.closest("form")!);
        await waitFor(() => expect(open).toHaveBeenCalledWith({
          session_key: browserView.session_key, action: "go", url,
        }));
        const page = { ...browserView, url, user_control: true };
        await act(async () => {
          client.emitBrowserViews({ event: "browser_view_state", available: true, views: [page] });
        });
        expect(await screen.findByDisplayValue(url)).toBeInTheDocument();
        expect(screen.getByRole("button", { name: "Hand back" })).toBeEnabled();
        const destination = url + "/about";
        await act(async () => {
          client.emitBrowserViews({ event: "browser_view_state", available: true, views: [{ ...page, url: destination }] });
        });
        fireEvent.click(screen.getByRole("button", { name: "New tab" }));
        const launcher = await screen.findByRole("tabpanel", { name: "New tab" });
        fireEvent.click(within(launcher).getByRole("button", { name: "Browser" }));
        expect(await screen.findByDisplayValue(destination)).toBeVisible();
        expect(open).toHaveBeenCalledTimes(1);
      } finally {
        resizeObserver.restore();
        delete (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop;
      }
    });

    it("does not pop the panel open for a new page in a narrow window", async () => {
      installBridge(true);
      const client = makeClient();
      const resizeObserver = await renderWide(client, 600);
      try {
        await act(async () => {
          client.emitBrowserViews({ event: "browser_view_state", available: true, views: [] });
        });
        await act(async () => {
          client.emitBrowserViews({ event: "browser_view_state", available: true, views: [browserView] });
        });
        expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
        // Widening later shows the header button, not a tab the user never asked for.
        resizeObserver.resize(2_000);
        expect(screen.queryByRole("tab", { name: "Browser" })).not.toBeInTheDocument();
        expect(await screen.findByRole("button", { name: "Browser" })).toBeInTheDocument();
      } finally {
        resizeObserver.restore();
        delete (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop;
      }
    });

    it("opens the Browser tab when a page appears with the side panel open", async () => {
      installBridge(true);
      const client = makeClient();
      const resizeObserver = await renderWide(client);
      try {
        await act(async () => {
          client.emitBrowserViews({ event: "browser_view_state", available: true, views: [] });
        });
        fireEvent.click(screen.getByRole("button", { name: "Toggle side panel" }));
        expect(screen.queryByRole("tab", { name: "Browser" })).not.toBeInTheDocument();
        await act(async () => {
          client.emitBrowserViews({ event: "browser_view_state", available: true, views: [browserView] });
        });
        expect(await screen.findByRole("tab", { name: "Browser" })).toHaveAttribute("aria-selected", "true");
        expect(screen.getByRole("textbox", { name: "Address" })).toHaveValue("https://example.com/");
        // The page going away takes the tab with it.
        await act(async () => {
          client.emitBrowserViews({ event: "browser_view_state", available: true, views: [] });
        });
        expect(screen.queryByRole("tab", { name: "Browser" })).not.toBeInTheDocument();
      } finally {
        resizeObserver.restore();
        delete (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop;
      }
    });

    it("lets the user open a page that already existed from the header", async () => {
      installBridge(true);
      const client = makeClient();
      const resizeObserver = await renderWide(client);
      try {
        await act(async () => {
          client.emitBrowserViews({ event: "browser_view_state", available: true, views: [browserView] });
        });
        expect(screen.queryByRole("tab", { name: "Browser" })).not.toBeInTheDocument();
        fireEvent.click(await screen.findByRole("button", { name: "Browser" }));
        expect(await screen.findByRole("tab", { name: "Browser" })).toHaveAttribute("aria-selected", "true");
      } finally {
        resizeObserver.restore();
        delete (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop;
      }
    });

    it.each([
      ["the desktop app has no browser bridge", () => {
        (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop = {};
      }],
      ["the desktop app has not published its browser", () => { installBridge(false); }],
    ])("shows no Browser tab when %s", async (_name, setup) => {
      setup();
      const client = makeClient();
      const resizeObserver = await renderWide(client);
      try {
        await act(async () => {
          client.emitBrowserViews({ event: "browser_view_state", available: true, views: [] });
          client.emitBrowserViews({ event: "browser_view_state", available: true, views: [browserView] });
        });
        expect(screen.queryByRole("tab", { name: "Browser" })).not.toBeInTheDocument();
        expect(screen.queryByRole("button", { name: "Browser" })).not.toBeInTheDocument();
      } finally {
        resizeObserver.restore();
        delete (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop;
      }
    });

    it("hides Session A's preview and unsubscribes its frames when switching to Session B", async () => {
      installBridge(true);
      const client = makeClient();
      const resizeObserver = stubThreadResizeObserver();
      vi.stubGlobal(
        "fetch",
        vi.fn((input: RequestInfo | URL) => Promise.resolve(
          String(input).includes("webui-thread")
            ? httpJson(transcriptFromSimpleMessages([{ role: "user", content: "hi" }]))
            : new Response(null, { status: 404 }),
        )),
      );
      try {
        const { container, rerender } = render(wrap(
          client,
          <ThreadShell session={session("browser-tab")} title="Chat A" onToggleSidebar={() => {}} />,
        ));
        await screen.findByText("hi");
        const shell = container.querySelector("section") as HTMLElement;
        Object.defineProperty(shell, "clientWidth", { configurable: true, value: 2_000 });
        const observer = resizeObserver.observers.find((entry) => entry.elements.includes(shell));
        act(() => {
          observer!.callback([], observer as unknown as ResizeObserver);
        });
        await act(async () => {
          client.emitBrowserViews({ event: "browser_view_state", available: true, views: [browserView] });
        });
        expect(await screen.findByTestId("browser-preview-pip")).toBeInTheDocument();
        expect(client.browserFrameSubs).toContainEqual({
          action: "subscribe", session: "websocket:browser-tab",
        });

        rerender(wrap(
          client,
          <ThreadShell session={session("other-chat")} title="Chat B" onToggleSidebar={() => {}} />,
        ));
        await waitFor(() => {
          expect(screen.queryByTestId("browser-preview-pip")).not.toBeInTheDocument();
        });
        expect(client.browserFrameSubs).toContainEqual({
          action: "unsubscribe", session: "websocket:browser-tab",
        });

        rerender(wrap(
          client,
          <ThreadShell session={session("browser-tab")} title="Chat A" onToggleSidebar={() => {}} />,
        ));
        expect(await screen.findByTestId("browser-preview-pip")).toBeInTheDocument();
        expect(
          client.browserFrameSubs.filter(
            (entry) => entry.action === "subscribe" && entry.session === "websocket:browser-tab",
          ),
        ).toHaveLength(2);
      } finally {
        resizeObserver.restore();
        delete (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop;
      }
    });

    it("closes the browser view on tab X and PiP X, while header toggle and PiP minimize only hide UI", async () => {
      installBridge(true);
      const client = makeClient();
      const resizeObserver = await renderWide(client);
      try {
        await act(async () => {
          client.emitBrowserViews({ event: "browser_view_state", available: true, views: [browserView] });
        });
        const pip = await screen.findByTestId("browser-preview-pip");
        // Minimize only hides the floating preview.
        fireEvent.click(within(pip).getByRole("button", { name: "Hide preview" }));
        expect(screen.queryByTestId("browser-preview-pip")).not.toBeInTheDocument();
        expect(client.closeBrowserView).not.toHaveBeenCalled();

        // Header Globe button opens the tab (and un-minimizes), and toggling it again hides only the tab.
        fireEvent.click(await screen.findByRole("button", { name: "Browser" }));
        expect(await screen.findByRole("tab", { name: "Browser" })).toHaveAttribute("aria-selected", "true");
        fireEvent.click(screen.getByRole("button", { name: "Browser" }));
        expect(screen.queryByRole("tab", { name: "Browser" })).not.toBeInTheDocument();
        expect(client.closeBrowserView).not.toHaveBeenCalled();

        // PiP X explicitly closes the browser view.
        const restoredPip = await screen.findByTestId("browser-preview-pip");
        fireEvent.click(within(restoredPip).getByRole("button", { name: "Close browser" }));
        expect(client.closeBrowserView).toHaveBeenCalledWith("websocket:browser-tab");

        // Docked tab X also explicitly closes the browser view.
        client.closeBrowserView.mockClear();
        fireEvent.click(screen.getByRole("button", { name: "Browser" }));
        expect(await screen.findByRole("tab", { name: "Browser" })).toBeInTheDocument();
        fireEvent.click(screen.getByRole("button", { name: "Close browser" }));
        expect(client.closeBrowserView).toHaveBeenCalledWith("websocket:browser-tab");
      } finally {
        resizeObserver.restore();
        delete (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop;
      }
    });

    it("shows stream-only browser preview and status dot outside the desktop shell", async () => {
      delete (window as unknown as { kohakuDesktop?: unknown }).kohakuDesktop;
      const client = makeClient();
      const resizeObserver = await renderWide(client);
      try {
        await act(async () => {
          client.emitBrowserViews({
            event: "browser_view_state",
            available: true,
            views: [{ ...browserView, state: "working" }],
          });
        });
        expect(await screen.findByTestId("browser-preview-pip")).toBeInTheDocument();
        expect(screen.getByTestId("browser-preview-take-over")).toBeInTheDocument();
        expect(screen.getByTestId("browser-header-status-dot")).toHaveClass("bg-emerald-500");
      } finally {
        resizeObserver.restore();
      }
    });
  });

  it("keeps the artifacts and file tabs open side by side in the inspector", async () => {
    await preloadMarkdownText();
    const resizeObserver = stubThreadResizeObserver();
    const client = makeClient();
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Aassets-tabs/webui-thread")) {
          return Promise.resolve(httpJson(transcriptFromSimpleMessages([
            { role: "assistant", content: "Open `files/stream.txt`" },
          ])));
        }
        if (url.includes("/file-preview?") && url.includes("probe=1")) {
          return Promise.resolve(httpJson({ available: true }));
        }
        if (url.includes("/file-preview?")) {
          return Promise.resolve(httpJson({
            path: "/project/files/stream.txt",
            display_path: "files/stream.txt",
            project_path: "/project",
            language: "text",
            content: "stream-marker\n",
            size: 14,
            truncated: false,
          }));
        }
        if (url.includes("/artifacts?")) {
          return Promise.resolve(httpJson({
            schemaVersion: 1,
            sessionKey: "websocket:assets-tabs",
            total: 1,
            counts: { plan: 0, document: 0, media: 1 },
            artifacts: [{
              id: "tab-a1",
              kind: "media",
              title: "tab-a1.png",
              path: "media/tab-a1.png",
              previewPath: "/media/tab-a1.png",
              mime: "image/png",
              sizeBytes: 10,
              url: "/api/media/sig/tab-a1",
              turnId: "turn-1",
              createdAt: 1_793_438_338_000,
              updatedAt: 1_793_438_338_000,
              source: "media_tool",
            }],
          }));
        }
        return Promise.resolve(new Response(null, { status: 404 }));
      }),
    );

    try {
      const { container } = render(wrap(
        client,
        <ThreadShell
          session={session("assets-tabs")}
          title="Assets tabs"
          onToggleSidebar={() => {}}
        />,
      ));

      const fileReference = await screen.findByTestId("inline-file-path");
      await waitFor(() => expect(fileReference).toHaveAttribute("role", "button"));
      const shell = container.querySelector("section") as HTMLElement;
      Object.defineProperty(shell, "clientWidth", { configurable: true, value: 1_200 });
      const observer = resizeObserver.observers.find((entry) => entry.elements.includes(shell));
      act(() => {
        observer!.callback([], observer as unknown as ResizeObserver);
      });

      fireEvent.click(fileReference);
      expect(await screen.findByTestId("file-preview-panel")).toHaveTextContent("stream-marker");

      const summaryCard = await screen.findByTestId("session-summary-card");
      fireEvent.click(within(summaryCard).getByRole("button", { name: "Media 1" }));

      // Both tabs stay mounted; only the selected one is visible.
      const artifactsTab = screen.getByRole("tab", { name: "Artifacts" });
      const fileTab = screen.getByRole("tab", { name: "stream.txt" });
      expect(artifactsTab).toHaveAttribute("aria-selected", "true");
      expect(fileTab).toHaveAttribute("aria-selected", "false");
      expect(await screen.findByTestId("artifact-media-grid")).toBeInTheDocument();

      fireEvent.click(fileTab);

      expect(screen.getByRole("tab", { name: "Artifacts" })).toHaveAttribute(
        "aria-selected",
        "false",
      );
      expect(screen.getByTestId("file-preview-panel")).toHaveTextContent("stream-marker");
      expect(screen.getByTestId("artifact-media-grid")).not.toBeVisible();
    } finally {
      resizeObserver.restore();
    }
  });

  it("opens a folder linked in an assistant reply in the desktop preview panel", async () => {
    await preloadMarkdownText();
    const resizeObserver = stubThreadResizeObserver();
    const client = makeClient();
    const label = "Records/invoices/invoicely-2025";
    const project = "/home/jaden/Documents/Freelance";
    const path = `${project}/${label}`;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), "http://localhost");
      if (url.pathname.endsWith("/webui-thread")) {
        return httpJson(transcriptFromSimpleMessages([
          { role: "assistant", content: `**Stored in** [${label}](${path}/):` },
        ]));
      }
      if (url.pathname.endsWith("/file-preview") && url.searchParams.get("path") === path + "/") {
        if (url.searchParams.has("probe")) return httpJson({ available: true });
        return httpJson({
          kind: "directory", path, display_path: label, project_path: project,
          language: "", content: "", size: 0, truncated: false,
          entries: [{ name: "README.md", path: path + "/README.md", kind: "file", size: 12 }],
        });
      }
      return new Response(null, { status: 404 });
    }));
    try {
      const { container } = render(wrap(client, (
        <ThreadShell session={session("folder-link")} title="Folder" onToggleSidebar={() => {}} />
      )));
      const shell = container.querySelector("section") as HTMLElement;
      Object.defineProperty(shell, "clientWidth", { configurable: true, value: 1_400 });
      const observer = resizeObserver.observers.find((entry) => entry.elements.includes(shell));
      act(() => observer!.callback([], observer as unknown as ResizeObserver));
      const link = await screen.findByText(label);
      await waitFor(() => expect(link).toBeEnabled());
      fireEvent.click(link);
      await waitFor(() => expect(screen.getByTestId("file-preview-panel")).toHaveTextContent("README.md"));
    } finally {
      resizeObserver.restore();
    }
  });

  it("opens every previewed file as its own tab, refocuses a reopened file, and clears the tabs on a session switch", async () => {
    await preloadMarkdownText();
    const resizeObserver = stubThreadResizeObserver();
    const client = makeClient();
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Afile-tabs/webui-thread")) {
          return Promise.resolve(httpJson(transcriptFromSimpleMessages([
            { role: "assistant", content: "Open `files/one.txt` or `files/two.txt`" },
          ])));
        }
        if (url.includes("websocket%3Afile-tabs-other/webui-thread")) {
          return Promise.resolve(httpJson(transcriptFromSimpleMessages([
            { role: "assistant", content: "Other chat" },
          ])));
        }
        if (url.includes("/file-preview?") && url.includes("probe=1")) {
          return Promise.resolve(httpJson({ available: true }));
        }
        if (url.includes("/file-preview?")) {
          const name = url.includes("two.txt") ? "two" : "one";
          return Promise.resolve(httpJson({
            path: "/project/files/" + name + ".txt",
            display_path: "files/" + name + ".txt",
            project_path: "/project",
            language: "text",
            content: name + "-marker\n",
            size: 12,
            truncated: false,
          }));
        }
        return Promise.resolve(new Response(null, { status: 404 }));
      }),
    );

    try {
      const open = (id: string) => wrap(client, (
        <ThreadShell session={session(id)} title={id} onToggleSidebar={() => {}} />
      ));
      const { container, rerender } = render(open("file-tabs"));
      await waitFor(() => expect(screen.getAllByTestId("inline-file-path")).toHaveLength(2));
      const [first, second] = screen.getAllByTestId("inline-file-path");
      await waitFor(() => expect(first).toHaveAttribute("role", "button"));
      const shell = container.querySelector("section") as HTMLElement;
      Object.defineProperty(shell, "clientWidth", { configurable: true, value: 1_400 });
      const observer = resizeObserver.observers.find((entry) => entry.elements.includes(shell));
      act(() => {
        observer!.callback([], observer as unknown as ResizeObserver);
      });

      fireEvent.click(first);
      await waitFor(() => expect(screen.getByTestId("file-preview-panel")).toHaveTextContent("one-marker"));
      fireEvent.click(second);
      await waitFor(() => expect(screen.getByRole("tab", { name: "two.txt" })).toHaveAttribute("aria-selected", "true"));
      expect(screen.getAllByRole("tab").map((tab) => tab.textContent)).toEqual(["one.txt", "two.txt"]);

      // Reopening a file that is already open focuses its tab instead of adding one.
      fireEvent.click(first);
      await waitFor(() => expect(screen.getByRole("tab", { name: "one.txt" })).toHaveAttribute("aria-selected", "true"));
      expect(screen.getAllByRole("tab")).toHaveLength(2);

      // Closing the selected tab hands focus to its neighbour.
      const oneTab = screen.getByRole("tab", { name: "one.txt" });
      fireEvent.click(within(oneTab.parentElement as HTMLElement).getByRole("button", { name: "Close file preview" }));
      await waitFor(() => expect(screen.getAllByRole("tab")).toHaveLength(1));
      expect(screen.getByRole("tab", { name: "two.txt" })).toHaveAttribute("aria-selected", "true");
      expect(screen.getByRole("tab", { name: "two.txt" })).toHaveFocus();

      rerender(open("file-tabs-other"));
      await screen.findByText(replyText("Other chat"));
      expect(screen.queryByRole("tab")).not.toBeInTheDocument();
    } finally {
      resizeObserver.restore();
    }
  });

  it("keeps prompt navigation out of the mobile header and session drawer", async () => {
    const resizeObserver = stubThreadResizeObserver();
    const client = makeClient();
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Anav-width/webui-thread")) {
          return Promise.resolve(httpJson(transcriptFromSimpleMessages([
            { role: "user", content: "first question" },
            { role: "assistant", content: "first answer" },
          ])));
        }
        return Promise.resolve(new Response(null, { status: 404 }));
      }),
    );

    try {
      const { container } = render(wrap(
        client,
        <ThreadShell
          session={session("nav-width")}
          title="Nav width"
          onToggleSidebar={() => {}}
        />,
      ));

      await screen.findByText(replyText("first answer"));
      const shell = container.querySelector("section") as HTMLElement;
      const observer = resizeObserver.observers.find((entry) => entry.elements.includes(shell));
      const resize = (width: number) => {
        Object.defineProperty(shell, "clientWidth", { configurable: true, value: width });
        act(() => {
          observer!.callback([], observer as unknown as ResizeObserver);
        });
      };

      // Wide desktop shows the left rail, so the header duplicate is hidden.
      resize(1_200);
      await waitFor(() => {
        expect(screen.queryByRole("button", { name: "Open prompt navigator" }))
          .not.toBeInTheDocument();
      });
      expect(screen.queryByRole("button", { name: "Open generated assets" })).not.toBeInTheDocument();

      // Narrow desktop windows retain their header navigator.
      resize(700);
      expect(await screen.findByRole("button", { name: "Open prompt navigator" }))
        .toBeInTheDocument();

      resize(390);
      expect(screen.queryByRole("button", { name: "Open prompt navigator" })).toBeNull();
      fireEvent.click(screen.getByRole("button", { name: "Session details" }));
      const drawer = within(await screen.findByTestId("session-summary-menu"));
      expect(drawer.queryByText("Prompts")).toBeNull();
      expect(drawer.queryByText("first question")).toBeNull();
      expect(drawer.queryByRole("button", { name: "Generated assets" })).toBeNull();
    } finally {
      resizeObserver.restore();
    }
  });

  it.each([true, false])("navigates from Session details with the child row loaded: %s", async (inline) => {
    const resizeObserver = stubThreadResizeObserver();
    const client = makeClient();
    const parentKey = `websocket:summary-child-${inline}`;
    const childKey = "delegated:summary-child";
    const rootSource = {
      store_identity: "root-store",
      session_key: parentKey,
      incarnation: "root-incarnation",
      generation: 0,
    };
    const childSource = {
      store_identity: "child-store",
      session_key: childKey,
      incarnation: "child-incarnation",
      generation: 0,
    };
    const task = "Check the release";
    const child: DelegatedChildPayload = {
      history_kind: "canonical",
      harness: "claude_sdk",
      child_id: "summary-child",
      child_session_key: childKey,
      parent_session_key: parentKey,
      root_key: parentKey,
      profile: "worker",
      task_label: task,
      task_label_truncated: false,
      result_summary: null,
      result_summary_truncated: false,
      state: "completed",
      outcome: "partial",
      turn_id: "child-turn",
      parent_run_id: "child-turn",
      child_run_id: "child-run",
      runtime_generation: 0,
      parent_store_identity: rootSource.store_identity,
      parent_incarnation: rootSource.incarnation,
      parent_generation: rootSource.generation,
      root_store_identity: rootSource.store_identity,
      root_incarnation: rootSource.incarnation,
      root_generation: rootSource.generation,
      child_store_identity: childSource.store_identity,
      child_incarnation: childSource.incarnation,
      child_generation: childSource.generation,
      run_sequence: 1,
      state_sequence: 2,
      control_epoch: 0,
      holds_capacity: false,
      can_stop: false,
      owned_work: false,
      pending_approval_id: null,
      blocked_run_id: null,
      result_disposition: "delivered",
    };
    const row: UIMessage = {
      ...delegatedChildRow(parentKey, "summary-child", task),
      delegatedChild: child,
      turnId: "child-turn",
    };
    const turnId = inline ? "child-turn" : "latest-turn";
    const parentPage = transcriptFromSimpleMessages([
      { role: "user", content: "Review the release", turnId },
      { role: "assistant", content: "The parent answer", turnId },
    ]);
    const parentRead = vi.fn(() => httpJson({
      ...parentPage,
      source: rootSource,
      messages: inline
        ? [parentPage.messages[0], row, parentPage.messages[1]]
        : parentPage.messages,
      page: { has_more_before: true, before_cursor: "earlier-page" },
    }));
    const inventoryRead = vi.fn(() => httpJson({
      parentSessionKey: parentKey,
      children: inline ? [
        { ...child, created_at: 100 },
        {
          ...child,
          child_id: "off-window",
          child_session_key: "delegated:off-window",
          task_label: "Check the earlier release",
          turn_id: null,
          parent_run_id: "older-turn",
          created_at: 50,
        },
      ] : [{ ...child, created_at: 100 }],
    }));
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes(`${encodeURIComponent(parentKey)}/webui-thread`)) return parentRead();
      if (url.includes(`${encodeURIComponent(parentKey)}/delegated-children`)) return inventoryRead();
      if (url.includes(`${encodeURIComponent(childKey)}/webui-thread`)) {
        return httpJson({
          ...transcriptFromSimpleMessages([{ role: "assistant", content: "The child findings." }]),
          read_only: true,
          history_kind: "canonical",
          parent_session_key: parentKey,
          root_key: parentKey,
          source: childSource,
          page: { has_more_before: false, before_cursor: null, loaded_message_count: 1 },
        });
      }
      if (url.includes("/automations")) return httpJson({ jobs: [] });
      return new Response(null, { status: 404 });
    }));

    try {
      const { container } = render(wrap(client, <ThreadShell
        session={session(`summary-child-${inline}`)}
        title="Release review"
        onToggleSidebar={() => {}}
      />));
      await screen.findByText(replyText("The parent answer"));
      if (inline) await waitFor(() => expect(inventoryRead).toHaveBeenCalledTimes(1));
      else expect(inventoryRead).not.toHaveBeenCalled();
      const initialParentReads = parentRead.mock.calls.length;
      const shell = container.querySelector("section") as HTMLElement;
      const observer = resizeObserver.observers.find((entry) => entry.elements.includes(shell))!;
      Object.defineProperty(shell, "clientWidth", { configurable: true, value: 1400 });
      act(() => observer.callback([], observer as unknown as ResizeObserver));

      // Wide panes show the summary by default; no click is needed.
      const summaryButton = screen.getByRole("button", { name: "Session details" });
      expect(summaryButton).toHaveAttribute("aria-pressed", "true");
      const summary = await screen.findByTestId("session-summary-card");
      const openButton = await within(summary).findByRole("button", { name: `Open history for ${task}` });
      expect(openButton).toBeEnabled();
      expect(within(summary).queryByText("Jump to")).not.toBeInTheDocument();
      expect(within(summary).queryByText("Open history")).not.toBeInTheDocument();
      const transcript = within(screen.getByTestId("thread-message-region"));
      if (inline) {
        expect(await transcript.findByLabelText(task)).toBeInTheDocument();
        expect(within(summary).getByRole("button", { name: "Open history for Check the earlier release" })).toBeEnabled();
        expect(transcript.queryByLabelText("Check the earlier release")).not.toBeInTheDocument();
      } else {
        expect(transcript.queryByLabelText(task)).not.toBeInTheDocument();
      }
      expect(parentRead).toHaveBeenCalledTimes(initialParentReads);
      expect(inventoryRead).toHaveBeenCalledTimes(1);

      // Toggling details doesn't reload the parent or rescan the inventory.
      fireEvent.click(summaryButton);
      // The card animates out before it unmounts.
      await waitFor(() => {
        expect(screen.queryByTestId("session-summary-card")).not.toBeInTheDocument();
      });
      fireEvent.click(summaryButton);
      const history = await screen.findByRole("button", { name: `Open history for ${task}` });
      history.focus();
      fireEvent.click(history);
      expect(await screen.findByText("The child findings.")).toBeVisible();
      expect(history).toBeVisible();
      fireEvent.click(screen.getByRole("button", { name: "Close subagent activity" }));
      await waitFor(() => expect(history).toHaveFocus());
      expect(parentRead).toHaveBeenCalledTimes(initialParentReads);
      expect(inventoryRead).toHaveBeenCalledTimes(1);

      const card = await screen.findByTestId("session-summary-card");
      fireEvent.click(within(card).getByRole("button", { name: "View all subagents" }));
      const panel = within(screen.getByRole("complementary", { name: "Chat side panel" }));
      expect(panel.getByRole("tab", { name: "Subagents" })).toHaveAttribute("aria-selected", "true");
      if (inline) {
        expect(panel.getByRole("button", { name: "Open history for Check the earlier release" })).toBeVisible();
      }
      fireEvent.click(panel.getByRole("button", { name: `Open history for ${task}` }));
      expect(await panel.findByText("The child findings.")).toBeVisible();
    } finally {
      resizeObserver.restore();
    }
  });

  it("shows session summary by default when it fits, and remembers an explicit choice", async () => {
    const resizeObserver = stubThreadResizeObserver();
    const client = makeClient();
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Asummary-card/webui-thread")) {
          return Promise.resolve(httpJson(transcriptFromSimpleMessages([
            { role: "user", content: "show summary" },
            { role: "assistant", content: "ready" },
          ])));
        }
        if (url.includes("/automations")) {
          return Promise.resolve(httpJson({ jobs: [] }));
        }
        return Promise.resolve(new Response(null, { status: 404 }));
      }),
    );

    try {
      const { container } = render(wrap(
        client,
        <ThreadShell
          session={session("summary-card")}
          title="Summary card"
          onToggleSidebar={() => {}}
        />,
      ));

      await screen.findByText(replyText("ready"));
      const shell = container.querySelector("section") as HTMLElement;
      const observer = resizeObserver.observers.find((entry) => entry.elements.includes(shell));
      const resize = (width: number) => {
        Object.defineProperty(shell, "clientWidth", { configurable: true, value: width });
        act(() => {
          observer!.callback([], observer as unknown as ResizeObserver);
        });
      };

      // Wide viewport: with no saved choice, the card shows by default in the
      // right gutter alongside centered chat.
      resize(1_400);
      const summaryButton = within(screen.getByTestId("thread-header")).getByRole("button", {
        name: "Session details",
      });
      expect(await screen.findByTestId("session-summary-gutter")).toBeInTheDocument();
      expect(screen.getByTestId("session-summary-card")).toBeInTheDocument();
      expect(summaryButton).toHaveAttribute("aria-pressed", "true");
      expect(summaryButton.className).toContain("bg-accent/45");
      // The summary and the computer-use dock share the right rail, the dock below.
      const rail = screen.getByTestId("thread-right-rail");
      expect(within(rail).getByTestId("session-summary-gutter")).toBeInTheDocument();
      expect(rail.lastElementChild).toBe(within(rail).getByTestId("computer-use-dock"));
      // Nothing happened in this chat yet, so the card says so in one line
      // instead of rendering an empty automations block.
      expect(await screen.findByTestId("session-summary-empty")).toBeInTheDocument();
      expect(screen.queryByText("No automations in this session yet.")).not.toBeInTheDocument();

      // Laptop viewport: the centered column leaves no room, so the column moves
      // left (narrowing a little) and the card keeps its place in the rail.
      resize(1_120);
      expect(await screen.findByTestId("session-summary-gutter")).toBeInTheDocument();
      const chatPane = shell.firstElementChild as HTMLElement;
      expect(chatPane.style.getPropertyValue("--thread-column-start")).toBe("72px");
      expect(chatPane.style.getPropertyValue("--thread-column-end")).toBe("326px");
      // On a wide desktop pane the right gutter holds the rail, so the
      // transcript stays centered in the pane instead of shifting left.
      resize(1_600);
      await waitFor(() => {
        expect(chatPane.style.getPropertyValue("--thread-column-start")).toBe("432px");
        expect(chatPane.style.getPropertyValue("--thread-column-end")).toBe("432px");
      });

      // Medium viewport: no room for the rail even beside a narrower column, so the
      // same button opens the summary menu instead (and the card and rail are gone).
      resize(860);
      await waitFor(() => {
        expect(screen.queryByTestId("session-summary-card")).not.toBeInTheDocument();
      });
      const mediumButton = screen.getByRole("button", { name: "Session details" });
      expect(mediumButton).toHaveAttribute("aria-pressed", "false");
      expect(screen.queryByTestId("thread-right-rail")).not.toBeInTheDocument();

      fireEvent.click(mediumButton);
      const menu = await screen.findByTestId("session-summary-menu");
      expect(within(menu).getByTestId("session-summary-empty")).toBeInTheDocument();
      expect(screen.queryByTestId("session-summary-gutter")).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Session details" })).toHaveAttribute("aria-pressed", "true");
      fireEvent.keyDown(menu, { key: "Escape" });
      await waitFor(() => {
        expect(screen.queryByTestId("session-summary-menu")).not.toBeInTheDocument();
      });
      await waitFor(() => expect(screen.getByRole("button", { name: "Session details" })).toHaveFocus());

      // Narrower windows keep the button and use the menu too.
      for (const width of [840, 680, 390]) {
        resize(width);
        const narrowButton = screen.getByRole("button", { name: "Session details" });
        expect(screen.queryByTestId("session-summary-card")).not.toBeInTheDocument();
        expect(screen.queryByTestId("session-summary-gutter")).not.toBeInTheDocument();
        fireEvent.click(narrowButton);
        expect(await screen.findByTestId("session-summary-menu")).toBeInTheDocument();
        fireEvent.click(narrowButton);
        await waitFor(() => {
          expect(screen.queryByTestId("session-summary-menu")).not.toBeInTheDocument();
        });
      }

      // Widening back restores the card automatically.
      resize(1_400);
      expect(await screen.findByTestId("session-summary-gutter")).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Session details" })).toHaveAttribute("aria-pressed", "true");

      // Closing it is remembered, even where it would fit by default.
      fireEvent.click(
        within(screen.getByTestId("session-summary-card")).getByRole("button", { name: "Close" }),
      );
      await waitFor(() => {
        expect(screen.queryByTestId("session-summary-card")).not.toBeInTheDocument();
      });
      expect(localStorage.getItem("nanobot-webui.session-summary")).toBe("hidden");
      resize(1_120);
      resize(1_400);
      expect(screen.queryByTestId("session-summary-card")).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Session details" })).toHaveAttribute("aria-pressed", "false");
      // With the card closed the column re-centers and the preview floats instead
      // of reserving an empty right rail.
      expect(screen.queryByTestId("computer-use-dock")).not.toBeInTheDocument();
      resize(1_600);
      expect(screen.queryByTestId("computer-use-dock")).not.toBeInTheDocument();
    } finally {
      resizeObserver.restore();
    }
  });

  it("keeps Session activity visible through a run and its saved-history refresh", async () => {
    const resizeObserver = stubThreadResizeObserver();
    const client = makeClient();
    const chatId = "activity-refresh";
    const key = `websocket:${chatId}`;
    const turnId = "edit-turn";
    const task = "Check the initial edit";
    const oldEdit: UIFileEdit = {
      call_id: "edit-a", tool: "edit_file", path: "src/a.py", added: 3, deleted: 1, status: "done",
    };
    const newEdit: UIFileEdit = {
      call_id: "edit-b", tool: "edit_file", path: "src/b.py", added: 4, deleted: 2, status: "done",
    };
    const fileTrace = (edit: UIFileEdit, createdAt: number): UIMessage => ({
      id: edit.call_id,
      role: "tool",
      kind: "trace",
      content: "",
      createdAt,
      fileEdits: [edit],
    });
    const anchor = delegatedChildRow(key, "initial-review", task);
    const child = { ...anchor.delegatedChild, history_kind: "summary" };
    let save = 0;
    const inventory = () => httpJson({ parentSessionKey: key, children: [child] });
    let resolveChildren: ((response: ReturnType<typeof inventory>) => void) | undefined;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes(`${encodeURIComponent(key)}/webui-thread`)) {
        const page = transcriptFromSimpleMessages([
          { role: "assistant", content: "Initial answer" },
          { role: "user", content: "Update the second file", turnId },
          ...(save > 0 ? [{ role: "assistant" as const, content: "Saved answer", turnId }] : []),
        ]);
        return httpJson({
          ...page,
          page: { has_more_before: true, before_cursor: "earlier-edits" },
          messages: [
            fileTrace(oldEdit, 900), anchor, ...page.messages.slice(0, 2),
            ...(save === 2 ? [fileTrace(newEdit, 1001)] : []),
            ...page.messages.slice(2),
          ],
        });
      }
      if (url.includes(`${encodeURIComponent(key)}/delegated-children`)) {
        if (save === 1) return new Promise<ReturnType<typeof inventory>>((resolve) => { resolveChildren = resolve; });
        return inventory();
      }
      if (url.includes("websocket%3Aactivity-empty/webui-thread")) {
        return httpJson(transcriptFromSimpleMessages([{ role: "assistant", content: "Other chat" }]));
      }
      if (url.includes("/file-preview?") && url.includes("probe=1")) return httpJson({ available: true });
      if (url.includes("/file-preview?")) return httpJson({
        path: "/repo/src/b.py", display_path: "src/b.py", project_path: "/repo",
        language: "python", content: "second_file = True\n", size: 19, truncated: false,
      });
      if (url.includes("/automations")) return httpJson({ jobs: [] });
      return new Response(null, { status: 404 });
    }));

    try {
      const open = (id: string) => wrap(client, (
        <ThreadShell session={session(id)} title={id} onToggleSidebar={() => {}} />
      ));
      const { container, rerender } = render(open(chatId));
      await screen.findByText(replyText("Initial answer"));
      const shell = container.querySelector("section") as HTMLElement;
      const observer = resizeObserver.observers.find((entry) => entry.elements.includes(shell))!;
      Object.defineProperty(shell, "clientWidth", { configurable: true, value: 1500 });
      act(() => observer.callback([], observer as unknown as ResizeObserver));
      const card = await screen.findByRole("region", { name: "Session" });
      const overview = within(card);
      const initial = overview.getByRole("button", { name: "Files changed (1)" });
      expect(initial).toHaveTextContent("+3");
      expect(initial).toHaveTextContent("-1");
      expect(await overview.findByRole("button", { name: `Open history for ${task}` })).toBeVisible();

      act(() => {
        client._emitChat(chatId, { event: "goal_status", chat_id: chatId, status: "running", started_at: 2, turn_id: turnId });
        client._emitChat(chatId, { event: "file_edit", chat_id: chatId, turn_id: turnId, edits: [newEdit] });
      });
      const expectCurrentOverview = () => {
        expect(screen.getByRole("region", { name: "Session" })).toBe(card);
        const totals = overview.getByRole("button", { name: "Files changed (2)" });
        expect(totals).toHaveTextContent("+7");
        expect(totals).toHaveTextContent("-3");
        expect(overview.getByRole("button", { name: `Open history for ${task}` })).toBeVisible();
      };
      expectCurrentOverview();

      save = 1;
      act(() => {
        client._emitChat(chatId, { event: "turn_end", chat_id: chatId, turn_id: turnId });
        client._emitSessionUpdate(chatId, "thread");
      });
      await screen.findByText(replyText("Saved answer"));
      expectCurrentOverview();
      fireEvent.click(overview.getByRole("button", { name: "Changes" }));

      const panel = within(screen.getByRole("complementary", { name: "Chat side panel" }));
      expect(panel.getByRole("tab", { name: "Changes" })).toHaveAttribute("aria-selected", "true");
      const expectFiles = () => {
        expect(panel.getByText("From loaded history only")).toBeVisible();
        expect(panel.getAllByRole("button", { name: /^Open src\// }).map((row) => row.getAttribute("aria-label")))
          .toEqual(["Open src/b.py", "Open src/a.py"]);
      };
      await waitFor(expectFiles);
      expect(card).toBeVisible();
      fireEvent.click(overview.getByRole("button", { name: "View all subagents" }));
      expect(card).toBeVisible();
      expect(panel.getByRole("tab", { name: "Changes" })).toBeVisible();
      expect(panel.getByRole("tab", { name: "Subagents" })).toHaveAttribute("aria-selected", "true");
      expect(panel.getByRole("button", { name: "Open history for " + task })).toBeVisible();
      fireEvent.click(panel.getByRole("tab", { name: "Changes" }));
      await waitFor(expectFiles);

      fireEvent.click(panel.getByRole("button", { name: "Open src/b.py" }));
      await waitFor(() => expect(panel.getByTestId("file-preview-panel")).toHaveTextContent("second_file = True"));
      fireEvent.click(panel.getByRole("button", { name: "Close file preview" }));
      // Closing the file tab falls back to the previously selected tab (Subagents).
      fireEvent.click(panel.getByRole("tab", { name: "Changes" }));
      await waitFor(expectFiles);
      await act(async () => resolveChildren?.(inventory()));

      save = 2;
      await act(async () => client._emitSessionUpdate(chatId, "thread"));
      expectFiles();
      const totals = within(panel.getByTestId("session-changes-panel")).getByText("Files changed (2)").parentElement!;
      expect(totals).toHaveTextContent("+7");
      expect(totals).toHaveTextContent("-3");

      rerender(open("activity-empty"));
      await screen.findByText(replyText("Other chat"));
      const newOverview = within(await screen.findByRole("region", { name: "Session" }));
      expect(newOverview.getByTestId("session-summary-empty")).toBeVisible();
      expect(newOverview.queryByRole("button", { name: /^Files changed/ })).not.toBeInTheDocument();
      expect(newOverview.queryByRole("button", { name: /^Open history for/ })).not.toBeInTheDocument();
    } finally {
      resizeObserver.restore();
    }
  });

  it("reviews a file diff from the summary card and jumps to the turn that made it", async () => {
    const resizeObserver = stubThreadResizeObserver();
    const client = makeClient();
    const chatId = "changes-review";
    const diff = (name: string) => ({
      format: "unified",
      text: "--- a/" + name + "\n+++ b/" + name + "\n@@ -1 +1 @@\n-before " + name + "\n+after " + name + "\n",
    });
    const edit = (callId: string, path: string): UIFileEdit => ({
      call_id: callId, tool: "edit_file", path, added: 1, deleted: 1, status: "done", diff: diff(path),
    });
    const trace = (id: string, turnId: string, fileEdit: UIFileEdit, createdAt: number): UIMessage => ({
      id, turnId, role: "tool", kind: "trace", content: "", createdAt, fileEdits: [fileEdit],
    });
    // Diff bodies render lazily; happy-dom's observer never reports visibility.
    vi.stubGlobal("IntersectionObserver", class {
      constructor(private readonly callback: IntersectionObserverCallback) {}
      observe(target: Element) {
        this.callback([{ isIntersecting: true, target } as IntersectionObserverEntry], this as unknown as IntersectionObserver);
      }
      unobserve() {}
      disconnect() {}
      takeRecords() { return []; }
    });
    const scrolled: Element[] = [];
    const originalScrollIntoView = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = function scrollIntoViewSpy(this: Element) {
      scrolled.push(this);
    };
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("websocket%3A" + chatId + "/webui-thread")) {
        return httpJson({
          schemaVersion: 3,
          active_turn_id: null,
          has_pending_tool_calls: false,
          page: { has_more_before: false, before_cursor: null },
          messages: [
            // An older turn whose prompt is neither loaded nor indexed: no link.
            trace("old-trace", "t-old", edit("old-call", "src/old.py"), 900),
            { id: "u-new", turnId: "t-new", promptId: "evt-new", role: "user", content: "Rework the new file", createdAt: 1000, turnOrdinal: 2 },
            trace("new-trace", "t-new", edit("new-call", "src/new.py"), 1001),
            { id: "a-new", turnId: "t-new", role: "assistant", content: "Reworked it", createdAt: 1002 },
          ],
        });
      }
      if (url.includes("/automations")) return httpJson({ jobs: [] });
      return new Response(null, { status: 404 });
    }));

    try {
      const { container } = render(wrap(
        client,
        <ThreadShell session={session(chatId)} title={chatId} onToggleSidebar={() => {}} />,
      ));
      await screen.findByText(replyText("Reworked it"));
      const shell = container.querySelector("section") as HTMLElement;
      const observer = resizeObserver.observers.find((entry) => entry.elements.includes(shell))!;
      Object.defineProperty(shell, "clientWidth", { configurable: true, value: 1500 });
      act(() => observer.callback([], observer as unknown as ResizeObserver));

      const summary = within(await screen.findByRole("region", { name: "Session" }));
      fireEvent.click(summary.getByRole("button", { name: "Review changes in src/new.py" }));

      const panel = within(screen.getByRole("complementary", { name: "Chat side panel" }));
      expect(panel.getByRole("tab", { name: "Changes" })).toHaveAttribute("aria-selected", "true");
      const card = await panel.findByRole("region", { name: "src/new.py" });
      await waitFor(() => expect(card).toHaveAttribute("data-highlighted", "true"));
      expect(scrolled).toContain(card);
      expect(within(card).getByTestId("file-edit-diff")).toHaveTextContent("after src/new.py");

      // Only the edit whose turn is reachable offers a way back to the chat.
      const jumps = panel.getAllByTestId("change-edit-jump");
      expect(jumps).toHaveLength(1);
      expect(within(card).getByTestId("change-edit-jump")).toBe(jumps[0]);
      const oldCard = panel.getByRole("region", { name: "src/old.py" });
      expect(within(oldCard).queryByTestId("change-edit-jump")).not.toBeInTheDocument();
      fireEvent.click(jumps[0]);
      expect(screen.getByRole("complementary", { name: "Chat side panel" })).toBeVisible();
    } finally {
      Element.prototype.scrollIntoView = originalScrollIntoView;
      resizeObserver.restore();
    }
  });

  it("prepends older history pages even after a live turn is appended at the tail", async () => {
    const client = makeClient();
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3Apaged-live/webui-thread")) {
          if (url.includes("before=cursor-older")) {
            const olderPayload = transcriptFromSimpleMessages([
              { role: "user", content: "oldest question", turnId: "turn-oldest" },
              { role: "assistant", content: "oldest answer", turnId: "turn-oldest" },
            ]);
            return Promise.resolve(httpJson({
              ...olderPayload,
              messages: olderPayload.messages.map((m, idx) => ({
                ...m,
                id: `older-m-${idx}`,
              })),
              page: {
                before_cursor: null,
                after_cursor: "cursor-older",
                has_more_before: false,
                has_more_after: true,
                user_message_offset: 0,
              },
            }));
          }
          return Promise.resolve(httpJson({
            ...transcriptFromSimpleMessages([
              { role: "user", content: "middle question" },
              { role: "assistant", content: "middle answer" },
            ]),
            page: {
              before_cursor: "cursor-older",
              after_cursor: null,
              has_more_before: true,
              has_more_after: false,
              user_message_offset: 1,
            },
          }));
        }
        return Promise.resolve(new Response(null, { status: 404 }));
      }),
    );

    const { container } = render(wrap(
      client,
      <ThreadShell
        session={session("paged-live")}
        title="Paged live"
        onToggleSidebar={() => {}}
      />,
    ));

    await screen.findByText(replyText("middle answer"));

    // Send a live turn at the tail so in-memory messages have a newer turn than
    // the initial server history page.
    const input = screen.getByRole("textbox");
    fireEvent.change(input, { target: { value: "live tail question" } });
    fireEvent.keyDown(input, { key: "Enter" });
    await screen.findByText("live tail question");
    act(() => {
      client._emitChat("paged-live", {
        event: "delta",
        chat_id: "paged-live",
        text: "live tail answer",
        turn_id: "turn-live-tail",
      });
      client._emitChat("paged-live", {
        event: "turn_end",
        chat_id: "paged-live",
        content: "live tail answer",
        turn_id: "turn-live-tail",
      });
    });
    await screen.findByText(replyText("live tail answer"));

    // Scroll to the top to load the older history page.
    const scroller = container.querySelector<HTMLElement>('[data-testid="thread-message-region"]');
    expect(scroller).not.toBeNull();
    Object.defineProperties(scroller!, {
      scrollHeight: { configurable: true, value: 1800 },
      clientHeight: { configurable: true, value: 600 },
      scrollTop: { configurable: true, writable: true, value: 0 },
    });
    act(() => {
      fireEvent.pointerDown(scroller!, { button: 0 });
      scroller!.dispatchEvent(new Event("scroll"));
    });

    expect(await screen.findByText("oldest question")).toBeInTheDocument();
    expect(screen.getByText(replyText("oldest answer"))).toBeInTheDocument();
    expect(screen.getByText("middle question")).toBeInTheDocument();
    expect(screen.getByText(replyText("live tail answer"))).toBeInTheDocument();
  });
});


describe("ThreadShell side panel full view", () => {
  async function openFileTab(
    chatId: string,
    width = 1_200,
    extraMessages: Parameters<typeof transcriptFromSimpleMessages>[0] = [],
  ) {
    await preloadMarkdownText();
    const resizeObserver = stubThreadResizeObserver();
    const client = makeClient();
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3A" + chatId + "/webui-thread")) {
          return Promise.resolve(httpJson(transcriptFromSimpleMessages([
            { role: "assistant", content: "Open `files/one.txt`" },
            ...extraMessages,
          ])));
        }
        if (url.includes("/file-preview?") && url.includes("probe=1")) {
          return Promise.resolve(httpJson({ available: true }));
        }
        if (url.includes("/file-preview?")) {
          return Promise.resolve(httpJson({
            path: "/project/files/one.txt",
            display_path: "files/one.txt",
            project_path: "/project",
            language: "text",
            content: "one-marker\n",
            size: 11,
            truncated: false,
          }));
        }
        return Promise.resolve(new Response(null, { status: 404 }));
      }),
    );
    const { container } = render(wrap(
      client,
      <ThreadShell session={session(chatId)} title="Full view chat" onToggleSidebar={() => {}} />,
    ));
    const fileReference = await screen.findByTestId("inline-file-path");
    await waitFor(() => expect(fileReference).toHaveAttribute("role", "button"));
    const shell = container.querySelector("section") as HTMLElement;
    const resize = (next: number) => {
      Object.defineProperty(shell, "clientWidth", { configurable: true, value: next });
      const observer = resizeObserver.observers.find((entry) => entry.elements.includes(shell));
      act(() => {
        observer!.callback([], observer as unknown as ResizeObserver);
      });
    };
    resize(width);
    fireEvent.click(fileReference);
    expect(await screen.findByTestId("file-preview-panel")).toHaveTextContent("one-marker");
    return { container, resize, restore: () => resizeObserver.restore() };
  }

  it("collapses the chat pane with its composer, keeps the draft, and exits on the toggle and on Escape", async () => {
    const { container, restore } = await openFileTab("full-view-draft");
    try {
      const input = screen.getByRole("textbox", { name: "Message input" });
      fireEvent.change(input, { target: { value: "half-written draft" } });
      const fileInput = container.querySelector<HTMLInputElement>('input[type="file"]');
      expect(fileInput).toBeTruthy();
      fireEvent.change(fileInput!, {
        target: { files: [new File(["image"], "kept-attachment.png", { type: "image/png" })] },
      });
      await screen.findByText("kept-attachment.png");
      expect(screen.queryByTestId("inspector-full-view-title")).not.toBeInTheDocument();

      fireEvent.click(screen.getByTestId("inspector-full-view-toggle"));

      await waitFor(() => {
        expect(screen.getByTestId("inspector-full-view-toggle")).toHaveAttribute("aria-pressed", "true");
      });
      expect(screen.getByTestId("inspector-full-view-title")).toHaveTextContent("Full view chat");
      const collapsed = container.querySelector<HTMLElement>('[data-full-view="true"]');
      expect(collapsed).not.toBeNull();
      expect(collapsed).toHaveAttribute("inert");
      expect(collapsed!.className).toContain("w-0");
      // No composer floats over the panel: the one composer stays in the collapsed chat pane.
      expect(screen.queryByTestId("full-view-dock")).not.toBeInTheDocument();
      expect(container.querySelectorAll("textarea")).toHaveLength(1);
      expect(collapsed).toContainElement(input);
      expect(input).toHaveValue("half-written draft");

      fireEvent.keyDown(window, { key: "Escape" });

      await waitFor(() => expect(container.querySelector('[data-full-view="true"]')).toBeNull());
      // Escape leaves full view only: the file tab the panel was showing stays open.
      expect(screen.getByTestId("file-preview-panel")).toBeInTheDocument();
      expect(screen.queryByTestId("inspector-full-view-title")).not.toBeInTheDocument();
      expect(screen.getByRole("textbox", { name: "Message input" })).toBe(input);
      expect(container.querySelector('[data-testid="active-pane-composer"]')).toContainElement(input);
      expect(input).toHaveValue("half-written draft");
      expect(screen.getAllByText("kept-attachment.png")).toHaveLength(1);

      fireEvent.click(screen.getByTestId("inspector-full-view-toggle"));
      await waitFor(() => expect(container.querySelector('[data-full-view="true"]')).not.toBeNull());
      fireEvent.click(screen.getByTestId("inspector-full-view-toggle"));
      await waitFor(() => expect(container.querySelector('[data-full-view="true"]')).toBeNull());
      expect(input).toHaveValue("half-written draft");
    } finally {
      restore();
    }
  });

  it("is not offered while an approval waits in the composer", async () => {
    const { container, restore } = await openFileTab("full-view-approval", 1_200, [{
      role: "assistant",
      content: "I'm about to take a risky action and want your approval first. Planned action: "
        + "delete /tmp/build. Approval ID: " + "a".repeat(32)
        + ". Reply with the approval control to continue or deny.",
    }]);
    try {
      expect(screen.getByTestId("file-preview-panel")).toBeInTheDocument();
      expect(screen.queryByTestId("inspector-full-view-toggle")).not.toBeInTheDocument();
      expect(container.querySelector('[data-full-view="true"]')).toBeNull();
    } finally {
      restore();
    }
  });

  it("ignores Escape that a popover already consumed", async () => {
    const { container, restore } = await openFileTab("full-view-escape");
    try {
      fireEvent.click(screen.getByTestId("inspector-full-view-toggle"));
      await waitFor(() => expect(container.querySelector('[data-full-view="true"]')).not.toBeNull());
      const event = new KeyboardEvent("keydown", { key: "Escape", cancelable: true });
      event.preventDefault();
      act(() => {
        window.dispatchEvent(event);
      });
      expect(container.querySelector('[data-full-view="true"]')).not.toBeNull();
    } finally {
      restore();
    }
  });

  it("leaves full view when the last tab closes", async () => {
    const { container, restore } = await openFileTab("full-view-close");
    try {
      fireEvent.click(screen.getByTestId("inspector-full-view-toggle"));
      await waitFor(() => expect(container.querySelector('[data-full-view="true"]')).not.toBeNull());

      fireEvent.click(screen.getByRole("button", { name: "Close file preview" }));

      await waitFor(() => expect(container.querySelector('[data-full-view="true"]')).toBeNull());
      expect(screen.queryByTestId("file-preview-panel")).not.toBeInTheDocument();
      expect(container.querySelector('[data-full-view="true"]')).toBeNull();
      expect(container.querySelector('[data-testid="active-pane-composer"]')).toContainElement(
        screen.getByRole("textbox", { name: "Message input" }),
      );
    } finally {
      restore();
    }
  });

  it("is not offered once the inspector falls back to a modal sheet", async () => {
    const { container, resize, restore } = await openFileTab("full-view-narrow");
    try {
      expect(screen.getByTestId("inspector-full-view-toggle")).toBeInTheDocument();
      fireEvent.click(screen.getByTestId("inspector-full-view-toggle"));
      await waitFor(() => expect(container.querySelector('[data-full-view="true"]')).not.toBeNull());

      resize(500);

      await waitFor(() => expect(container.querySelector('[data-full-view="true"]')).toBeNull());
      expect(screen.queryByTestId("inspector-full-view-toggle")).not.toBeInTheDocument();
    } finally {
      restore();
    }
  });

  it("is not offered on the mobile runtime", async () => {
    const { resize, restore } = await openFileTab("full-view-mobile");
    try {
      expect(screen.getByTestId("inspector-full-view-toggle")).toBeInTheDocument();
      installMobileRuntime({
        transport: {} as MobileRuntime["transport"],
        request: async () => ({ requestId: 1, status: 200, headers: {}, bodyBase64: "" }),
        handshake: async () => ({}),
        read: async () => ({}),
        onEvent: async () => () => undefined,
        createWebSocket: () => ({}) as WebSocket,
      } as MobileRuntime);
      // Any width change re-renders the shell, which re-reads the runtime.
      resize(1_201);
      await waitFor(() => {
        expect(screen.queryByTestId("inspector-full-view-toggle")).not.toBeInTheDocument();
      });
    } finally {
      resetMobileRuntime();
      restore();
    }
  });
});


describe("ThreadShell mobile side panel back stack", () => {
  const fakeMobileRuntime = {
    transport: {} as MobileRuntime["transport"],
    request: async () => ({ requestId: 1, status: 200, headers: {}, bodyBase64: "" }),
    handshake: async () => ({}),
    read: async () => ({}),
    onEvent: async () => () => undefined,
    createWebSocket: () => ({}) as WebSocket,
  } as MobileRuntime;

  async function renderShell(chatId: string) {
    await preloadMarkdownText();
    const resizeObserver = stubThreadResizeObserver();
    const client = makeClient();
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("websocket%3A" + chatId + "/webui-thread")) {
          return Promise.resolve(httpJson(transcriptFromSimpleMessages([
            { role: "assistant", content: "Open `files/one.txt`" },
          ])));
        }
        if (url.includes("/file-preview?") && url.includes("probe=1")) {
          return Promise.resolve(httpJson({ available: true }));
        }
        if (url.includes("/file-preview?")) {
          return Promise.resolve(httpJson({
            path: "/project/files/one.txt",
            display_path: "files/one.txt",
            project_path: "/project",
            language: "text",
            content: "one-marker\n",
            size: 11,
            truncated: false,
          }));
        }
        if (url.includes("/artifacts?")) {
          return Promise.resolve(httpJson({
            schemaVersion: 1,
            sessionKey: "websocket:" + chatId,
            total: 1,
            counts: { plan: 0, document: 0, media: 1 },
            artifacts: [{
              id: "mob-a1",
              kind: "media",
              title: "hero.png",
              path: "media/hero.png",
              previewPath: "/media/hero.png",
              mime: "image/png",
              sizeBytes: 10,
              url: "/api/media/sig/mob-a1",
              turnId: "turn-1",
              createdAt: 1_793_438_338_000,
              updatedAt: 1_793_438_338_000,
              source: "media_tool",
            }],
          }));
        }
        if (url.includes("/automations")) return Promise.resolve(httpJson({ jobs: [] }));
        return Promise.resolve(new Response(null, { status: 404 }));
      }),
    );
    const { container } = render(wrap(
      client,
      <ThreadShell session={session(chatId)} title="Back stack chat" onToggleSidebar={() => {}} />,
    ));
    const fileReference = await screen.findByTestId("inline-file-path");
    await waitFor(() => expect(fileReference).toHaveAttribute("role", "button"));
    const shell = container.querySelector("section") as HTMLElement;
    const resize = (next: number) => {
      Object.defineProperty(shell, "clientWidth", { configurable: true, value: next });
      const observer = resizeObserver.observers.find((entry) => entry.elements.includes(shell));
      act(() => {
        observer!.callback([], observer as unknown as ResizeObserver);
      });
    };
    resize(1_200);
    return { client, fileReference, resize, restore: () => resizeObserver.restore() };
  }

  it("resumes the selected preview and closes tabs independently on a narrow screen", async () => {
    const { resize, restore, fileReference } = await renderShell("workspace-tabs");
    try {
      resize(390);
      fireEvent.click(fileReference);
      const selected = (name: string) => screen.getByRole("tab", { name, selected: true });
      expect(await screen.findByRole("tabpanel", { name: "one.txt" })).toBeVisible();
      fireEvent.click(screen.getByRole("button", { name: "Close" }));
      await waitFor(() => expect(screen.queryByTestId("session-summary-menu")).toBeNull());
      fireEvent.click(screen.getByRole("button", { name: "Session details" }));
      expect(selected("one.txt")).toBeVisible();
      fireEvent.click(screen.getByRole("tab", { name: "Overview" }));
      fireEvent.click(screen.getByRole("button", { name: "Media 1" }));
      expect(selected("Artifacts")).toBeVisible();
      fireEvent.keyDown(selected("Artifacts"), { key: "ArrowLeft" });
      expect(selected("one.txt")).toBeVisible();
      fireEvent.click(screen.getByRole("button", { name: "Close one.txt" }));
      expect(screen.queryByRole("tab", { name: "one.txt" })).toBeNull();
      expect(selected("Artifacts")).toBeVisible();
      fireEvent.click(screen.getByRole("button", { name: "Close Artifacts" }));
      expect(selected("Overview")).toBeVisible();
    } finally {
      restore();
    }
  });

  it("groups mobile previews in Session details and returns from artifacts", async () => {
    const { resize, restore } = await renderShell("drawer-assets");
    try {
      installMobileRuntime(fakeMobileRuntime);
      resize(390);
      const header = within(screen.getByTestId("thread-header"));
      expect(header.queryByRole("button", { name: "Toggle side panel" })).toBeNull();
      expect(header.queryByRole("button", { name: "Open generated assets" })).toBeNull();
      fireEvent.click(header.getByRole("button", { name: "Session details" }));
      const drawer = within(await screen.findByTestId("session-summary-menu"));
      expect(drawer.getByText("Back stack chat")).toBeVisible();
      expect(drawer.queryByRole("button", { name: "Generated assets" })).toBeNull();
      fireEvent.click(drawer.getByRole("button", { name: "Media 1" }));
      expect(await screen.findByTestId("artifact-media-grid")).toBeVisible();
      act(() => { expect(handleAppBack()).toBe(true); });
      expect(screen.getByRole("tab", { name: "Overview", selected: true })).toBeVisible();
      expect(screen.getByRole("tab", { name: "Artifacts" })).toBeVisible();
    } finally {
      resetMobileRuntime();
      restore();
    }
  });

  it("returns to the summary when an item opened from it is dismissed, also after the app resumes", async () => {
    const chatId = "back-stack-summary";
    const { client, resize, restore } = await renderShell(chatId);
    try {
      act(() => {
        client._emitChat(chatId, { event: "goal_status", chat_id: chatId, status: "running", started_at: 2, turn_id: "t1" });
        client._emitChat(chatId, {
          event: "file_edit",
          chat_id: chatId,
          turn_id: "t1",
          edits: [{ call_id: "edit-a", tool: "edit_file", path: "src/a.py", added: 3, deleted: 1, status: "done" }],
        });
      });
      installMobileRuntime(fakeMobileRuntime);
      resize(500);

      fireEvent.click(screen.getByRole("button", { name: "Session details" }));
      const menu = within(await screen.findByTestId("session-summary-menu"));
      fireEvent.click(menu.getByRole("button", { name: "Changes" }));

      expect(screen.getByRole("tab", { name: "Changes", selected: true })).toBeVisible();
      expect(screen.getAllByRole("dialog")).toHaveLength(1);

      // The app goes to the background and comes back: the stack is still there.
      const setVisibility = (state: "hidden" | "visible") => {
        Object.defineProperty(document, "visibilityState", { configurable: true, get: () => state });
        document.dispatchEvent(new Event("visibilitychange"));
      };
      setVisibility("hidden");
      setVisibility("visible");
      delete (document as unknown as { visibilityState?: string }).visibilityState;

      act(() => {
        expect(handleAppBack()).toBe(true);
      });

      expect(await screen.findByTestId("session-summary-menu")).toBeInTheDocument();
      expect(screen.getByRole("tab", { name: "Overview", selected: true })).toBeVisible();
      expect(screen.getByRole("tab", { name: "Changes" })).toBeVisible();

      // Back from the summary itself just closes it; nothing is left to return to.
      act(() => {
        expect(handleAppBack()).toBe(true);
      });
      await waitFor(() => expect(screen.queryByTestId("session-summary-menu")).not.toBeInTheDocument());
    } finally {
      resetMobileRuntime();
      restore();
    }
  });

  it("also returns to the summary when the item's close button is used", async () => {
    const chatId = "back-stack-close";
    const { client, resize, restore } = await renderShell(chatId);
    try {
      act(() => {
        client._emitChat(chatId, { event: "goal_status", chat_id: chatId, status: "running", started_at: 2, turn_id: "t1" });
        client._emitChat(chatId, {
          event: "file_edit",
          chat_id: chatId,
          turn_id: "t1",
          edits: [{ call_id: "edit-a", tool: "edit_file", path: "src/a.py", added: 3, deleted: 1, status: "done" }],
        });
      });
      installMobileRuntime(fakeMobileRuntime);
      resize(500);
      fireEvent.click(screen.getByRole("button", { name: "Session details" }));
      fireEvent.click(within(await screen.findByTestId("session-summary-menu")).getByRole("button", { name: "Changes" }));
      const dialog = await screen.findByRole("dialog", { name: "Session" });
      fireEvent.click(within(dialog).getByRole("button", { name: "Close Changes" }));
      expect(screen.getByRole("tab", { name: "Overview", selected: true })).toBeVisible();
      expect(screen.queryByRole("tab", { name: "Changes" })).toBeNull();
    } finally {
      resetMobileRuntime();
      restore();
    }
  });

  it("does not bring the summary back for an item opened from the chat", async () => {
    const { fileReference, resize, restore } = await renderShell("back-stack-chat");
    try {
      fireEvent.click(fileReference);
      expect(await screen.findByTestId("file-preview-panel")).toHaveTextContent("one-marker");
      installMobileRuntime(fakeMobileRuntime);
      resize(500);

      act(() => {
        expect(handleAppBack()).toBe(true);
      });

      await waitFor(() => expect(screen.queryByTestId("file-preview-panel")).not.toBeInTheDocument());
      expect(screen.queryByTestId("session-summary-menu")).not.toBeInTheDocument();
    } finally {
      resetMobileRuntime();
      restore();
    }
  });
});

