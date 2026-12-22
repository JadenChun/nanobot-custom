import type {
  ApiServicePayload,
  AutomationsPayload,
  AutomationUpdatePayload,
  ChannelConfigurePayload,
  ChannelConnectPayload,
  ChannelValidationPayload,
  ChatSummary,
  EffectiveWorkspaceAccess,
  CliAppsPayload,
  FilePreviewPayload,
  FolderAccessActionResult,
  FolderAccessRequest,
  FolderGrantInput,
  ImageGenerationSettingsUpdate,
  McpPresetsPayload,
  McpOAuthFlowPayload,
  MarketplaceProvider,
  KohakuFeaturesPayload,
  ModelConfigurationCreate,
  ModelConfigurationUpdate,
  NetworkSafetySettingsUpdate,
  PairingPayload,
  PermissionFullUnavailableReason,
  ProviderCreationUpdate,
  ProviderModelsPayload,
  ProviderModelToggle,
  ProviderOAuthCompletionResult,
  ProviderOAuthLoginResult,
  ProviderSettingsUpdate,
  RepositoryDiscoveryPayload,
  RepositoryRecord,
  RecoveryState,
  SessionArtifactKind,
  SessionArtifactsPayload,
  SessionDeleteResult,
  SessionGeneratedAssetsPayload,
  SessionProcess,
  SessionProcessOutput,
  SessionProcessState,
  SessionHandle,
  HarnessBinding,
  SessionAutomationsPayload,
  SessionTurnIndexPayload,
  SettingsPayload,
  SidebarStatePayload,
  SkillDetail,
  SkillActionPayload,
  SkillInstallPayload,
  SkillsPayload,
  SkillsSearchPayload,
  SkillsTrendsPayload,
  SkillsTrendingPayload,
  SlashCommand,
  SlashCommandLifecycle,
  TranscriptionSettingsUpdate,
  LocalTranscriptionRuntime,
  LocalTranscriptionStatusPayload,
  WebSearchSettingsUpdate,
  WorkspacesPayload,
  WorkspaceGrantReceipt,
  WorkspaceGrantUpsertPayload,
  WorkspaceModeActionInput,
  WorkspaceModeActionResult,
  WorkspaceModeConflict,
  WorkspaceOnceActionInput,
  WorkspaceOnceActionResult,
  WorkspaceOnceReceipt,
  WorkspacePermissionProjection,
  WebuiDelegatedChildrenPayload,
  WebuiThreadControlsPayload,
  WebuiThreadPersistedPayload,
  WorkspaceScopePayload,
  UIFileDiff,
} from "./types";
import type {
  AlreadyResolvedDetails,
  AttachAssignmentRequest,
  AttachAssignmentResponse,
  CorrectDecisionRequest,
  CorrectDecisionResponse,
  CreateOutcomeRequest,
  CreateOutcomeResponse,
  CreateProjectRequest,
  CreateProjectResponse,
  DirectInputConflictDetails,
  ArchiveAssignmentRequest,
  ArchiveAssignmentResponse,
  ProjectDetailResponse,
  ConfirmDispatchRequest,
  ConfirmDispatchResponse,
  WithdrawDispatchRequest,
  WithdrawDispatchResponse,
  ProjectMutationAction,
  ProjectMutationErrorCode,
  ProjectMutationErrorEnvelope,
  ProjectsOverviewResponse,
  ReconnectAssignmentRequest,
  ReconnectAssignmentResponse,
  ResolveQuestionRequest,
  ResolveQuestionResponse,
  ReuseDeniedDetails,
  RevokeArtifactRequest,
  RevokeArtifactResponse,
  ShareArtifactRequest,
  ShareArtifactResponse,
  SuperAgentModelRoutingPayload,
  UpdateOutcomeRequest,
  UpdateOutcomeResponse,
  UpdateSuperAgentModelRoutingRequest,
} from "./projects-types";
import { fetchWithTimeout } from "./http";

const API_READ_TIMEOUT_MS = 20_000;
const API_MUTATION_TIMEOUT_MS = 20_000;
const PACKAGE_MUTATION_TIMEOUT_MS = 150_000;
const SLASH_COMMAND_LIFECYCLES = new Set<SlashCommandLifecycle>([
  "side_channel",
  "finalize_active_turn",
  "stop_active_turn",
  "agent_turn",
  "agent_turn_with_args",
]);

function isSlashCommandLifecycle(value: unknown): value is SlashCommandLifecycle {
  return (
    typeof value === "string"
    && SLASH_COMMAND_LIFECYCLES.has(value as SlashCommandLifecycle)
  );
}
export class ApiError extends Error {
  status: number;
  details: unknown;
  constructor(status: number, message: string, details?: unknown) {
    super(message);
    this.status = status;
    this.details = details;
    this.name = "ApiError";
  }
}

export class WorkspaceModeConflictError extends ApiError {
  conflict: WorkspaceModeConflict;

  constructor(message: string, conflict: WorkspaceModeConflict) {
    super(409, message);
    this.conflict = conflict;
    this.name = "WorkspaceModeConflictError";
  }
}

/** Full access could not be turned on while creating a new chat. */
export class FullAccessSetupError extends Error {
  reason: PermissionFullUnavailableReason | null;

  constructor(reason: PermissionFullUnavailableReason | null) {
    super(reason ?? "full_access_setup_failed");
    this.reason = reason;
    this.name = "FullAccessSetupError";
  }
}

export interface WebUIMutationTransport {
  requestMutation<T>(
    action: string,
    payload?: Record<string, unknown>,
    timeoutMs?: number,
  ): Promise<T>;
}

async function request<T>(
  url: string,
  token: string,
  init?: RequestInit,
  timeoutMs: number = 0,
): Promise<T> {
  const res = await fetchWithTimeout(
    url,
    {
      ...(init ?? {}),
      headers: {
        ...(init?.headers ?? {}),
        Authorization: `Bearer ${token}`,
      },
      credentials: "same-origin",
    },
    timeoutMs,
  );
  if (!res.ok) {
    const text = typeof res.text === "function" ? (await res.text()).trim() : "";
    let message = text;
    if (text.startsWith("{")) {
      try {
        const payload: unknown = JSON.parse(text);
        if (payload && typeof payload === "object") {
          const error = (payload as { error?: unknown }).error;
          if (typeof error === "string" && error.trim()) message = error.trim();
          const detail = (payload as { detail?: unknown }).detail;
          if (error === "projects_unavailable" && typeof detail === "string" && detail.trim()) {
            message = detail.trim();
          }
        }
      } catch {
        // Preserve non-JSON error bodies exactly as returned by the gateway.
      }
    }
    throw new ApiError(res.status, message || `HTTP ${res.status}`);
  }
  const contentType = res.headers?.get?.("content-type") ?? "";
  if (contentType && !contentType.toLowerCase().includes("application/json")) {
    const text = typeof res.text === "function" ? await res.text() : "";
    const isHtml = text.trimStart().toLowerCase().startsWith("<!doctype");
    throw new ApiError(
      res.status,
      isHtml
        ? "Gateway returned WebUI HTML instead of JSON. Restart kohaku gateway and try again."
        : "Gateway returned a non-JSON response.",
    );
  }
  return (await res.json()) as T;
}

async function mutation<T>(
  transport: WebUIMutationTransport,
  action: string,
  payload: Record<string, unknown> = {},
  timeoutMs: number = API_MUTATION_TIMEOUT_MS,
): Promise<T> {
  try {
    return await transport.requestMutation<T>(action, payload, timeoutMs);
  } catch (reason) {
    if (reason instanceof ApiError) throw reason;
    const status = (
      typeof reason === "object"
      && reason !== null
      && "status" in reason
      && typeof reason.status === "number"
    ) ? reason.status : 500;
    const message = reason instanceof Error ? reason.message : "WebUI mutation failed";
    const workspaceModeConflict = (
      typeof reason === "object"
      && reason !== null
      && "workspaceModeConflict" in reason
    ) ? (reason as { workspaceModeConflict?: unknown }).workspaceModeConflict : undefined;
    throw new ApiError(status, message, workspaceModeConflict === undefined
      ? undefined
      : { workspaceModeConflict });
  }
}

function isObjectRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isCanonicalAbsolutePath(path: string): boolean {
  return path.startsWith("/")
    || /^[A-Za-z]:[\\/]/.test(path)
    || /^\\\\[^\\]+\\[^\\]+/.test(path);
}

function isValidWorkspaceOnceSubmittedPath(path: unknown, expectedPath: string): path is string {
  if (
    typeof path !== "string"
    || path !== expectedPath
    || !path
    || path.length > 2048
    || path.includes("\0")
  ) return false;
  return path === "~"
    || path.startsWith("~/")
    || path.startsWith("~\\")
    || isCanonicalAbsolutePath(path);
}

function parseWorkspaceGrantReceipt(
  value: unknown,
  grant: FolderGrantInput,
): WorkspaceGrantReceipt | null {
  if (!isObjectRecord(value)) return null;
  const receiptFields = [
    "canonical_path",
    "commands",
    "file_access",
    "grants_revision",
    "submitted_path",
  ];
  const keys = Object.keys(value).sort();
  if (keys.length !== receiptFields.length || keys.some((key, index) => key !== receiptFields[index])) {
    return null;
  }

  const canonicalPath = value.canonical_path;
  const revision = value.grants_revision;
  if (
    value.submitted_path !== grant.path
    || value.file_access !== grant.file_access
    || value.commands !== grant.commands
    || typeof canonicalPath !== "string"
    || !isCanonicalAbsolutePath(canonicalPath)
    || typeof revision !== "number"
    || !Number.isInteger(revision)
    || revision < 0
  ) return null;

  return {
    submitted_path: grant.path,
    canonical_path: canonicalPath,
    file_access: grant.file_access,
    commands: grant.commands,
    grants_revision: revision,
  };
}

const COMMAND_BACKENDS = new Set(["native", "bwrap", "seatbelt", "none"]);
const PERMISSION_FULL_REASONS = new Set([
  "controls_unavailable",
  "session_required",
  "configured_sandbox",
  "supervisor_unavailable",
  "permission_state_unavailable",
  "permission_retiring",
]);
const TASK_ACCESS_STATES = new Set(["active", "retiring", "expired"]);
const RETIREMENT_REASONS = new Set([
  "task_ended",
  "task_cancelled",
  "task_replaced",
  "mode_changed",
  "source_changed",
  "session_reset",
  "session_deleted",
  "restart",
]);
const FOLDER_ACCESS_STATUSES = new Set([
  "pending",
  "ready",
  "continuing",
  "continued",
  "cancelled",
  "invalidated",
]);
const FOLDER_ACCESS_REASONS = new Set([
  "folder_not_granted",
  "write_not_granted",
  "commands_not_granted",
  "folder_selection_required",
]);
const FOLDER_ACCESS_OPERATIONS = new Set([
  "read",
  "write",
  "execute",
  "discover",
  "select",
  "locate",
]);
const FOLDER_ACCESS_UNAVAILABLE_REASONS = new Set([
  "task_changed",
  "focus_changed",
  "source_changed",
  "session_reset",
  "session_deleted",
  "access_changed",
  "path_missing",
  "path_changed",
  "context_unavailable",
  "continuation_unknown",
  "task_access_expired",
  "permission_retiring",
]);

function hasExactKeys(value: Record<string, unknown>, fields: readonly string[]): boolean {
  const keys = Object.keys(value).sort();
  const expected = [...fields].sort();
  return keys.length === expected.length && keys.every((key, index) => key === expected[index]);
}

function isNonnegativeInteger(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= 0;
}

function parseEffectiveWorkspaceAccess(value: unknown): EffectiveWorkspaceAccess | null {
  if (!isObjectRecord(value)) return null;
  const { commands } = value;
  if (!isObjectRecord(commands)) return null;
  const commandReasons = new Set([
    "not_granted",
    "unsupported_platform",
    "sandbox_unavailable",
    "managed_repository_policy",
    "path_missing",
    "access_revoked",
    "permission_retiring",
    "supervisor_unavailable",
  ]);
  if (
    (value.policy !== "legacy" && value.policy !== "managed")
    || !["agent_home", "grant", "configured", "none", "task", "full"].includes(String(value.source))
    || (value.grant_root !== null && typeof value.grant_root !== "string")
    || typeof value.exists !== "boolean"
    || typeof value.read !== "boolean"
    || typeof value.write !== "boolean"
    || (value.boundary !== "folder" && value.boundary !== "unrestricted")
    || typeof commands.requested !== "boolean"
    || typeof commands.available !== "boolean"
    || !COMMAND_BACKENDS.has(String(commands.backend))
    || (commands.reason !== null && (typeof commands.reason !== "string" || !commandReasons.has(commands.reason)))
  ) return null;
  return value as unknown as EffectiveWorkspaceAccess;
}

export function normalizeWorkspacePermissionProjection(value: unknown): WorkspacePermissionProjection | null {
  const requiredKeys = [
    "version",
    "runtime_id",
    "revision",
    "mode",
    "state",
    "can_enable_full",
    "full_access_unavailable_reason",
    "task_access",
    "retirement",
  ];
  if (!isObjectRecord(value)) return null;
  const keys = Object.keys(value);
  if (
    requiredKeys.some((key) => !(key in value))
    || keys.some((key) => key !== "source_token" && !requiredKeys.includes(key))
  ) return null;
  if (
    value.source_token !== undefined
    && (
      typeof value.source_token !== "string"
      || !/^[0-9a-f]{32}$/.test(value.source_token)
    )
  ) return null;
  if (
    value.version !== 1
    || typeof value.runtime_id !== "string"
    || !/^[0-9a-f]{32}$/.test(value.runtime_id)
    || !isNonnegativeInteger(value.revision)
    || (value.mode !== "restricted" && value.mode !== "full")
    || (value.state !== "active" && value.state !== "retiring")
    || typeof value.can_enable_full !== "boolean"
    || (
      value.full_access_unavailable_reason !== null
      && (
        typeof value.full_access_unavailable_reason !== "string"
        || !PERMISSION_FULL_REASONS.has(value.full_access_unavailable_reason)
      )
    )
  ) return null;

  let taskAccess: WorkspacePermissionProjection["task_access"] = null;
  if (value.task_access !== null) {
    if (!isObjectRecord(value.task_access) || !hasExactKeys(value.task_access, ["task_turn_id", "state", "folders"])) return null;
    if (
      typeof value.task_access.task_turn_id !== "string"
      || !value.task_access.task_turn_id
      || typeof value.task_access.state !== "string"
      || !TASK_ACCESS_STATES.has(value.task_access.state)
      || !Array.isArray(value.task_access.folders)
    ) return null;
    const folders: NonNullable<WorkspacePermissionProjection["task_access"]>["folders"] = [];
    for (const candidate of value.task_access.folders) {
      if (
        !isObjectRecord(candidate)
        || !hasExactKeys(candidate, ["path", "file_access", "commands"])
        || typeof candidate.path !== "string"
        || !isCanonicalAbsolutePath(candidate.path)
        || (candidate.file_access !== "read_only" && candidate.file_access !== "read_write")
        || typeof candidate.commands !== "boolean"
      ) return null;
      folders.push({
        path: candidate.path,
        file_access: candidate.file_access,
        commands: candidate.commands,
      });
    }
    taskAccess = {
      task_turn_id: value.task_access.task_turn_id,
      state: value.task_access.state as NonNullable<WorkspacePermissionProjection["task_access"]>["state"],
      folders,
    };
  }

  let retirement: WorkspacePermissionProjection["retirement"] = null;
  if (value.retirement !== null) {
    if (!isObjectRecord(value.retirement) || !hasExactKeys(value.retirement, [
      "reason",
      "active_turn",
      "active_processes",
      "unknown_processes",
    ])) return null;
    if (
      typeof value.retirement.reason !== "string"
      || !RETIREMENT_REASONS.has(value.retirement.reason)
      || typeof value.retirement.active_turn !== "boolean"
      || !isNonnegativeInteger(value.retirement.active_processes)
      || !isNonnegativeInteger(value.retirement.unknown_processes)
    ) return null;
    retirement = {
      reason: value.retirement.reason as NonNullable<WorkspacePermissionProjection["retirement"]>["reason"],
      active_turn: value.retirement.active_turn,
      active_processes: value.retirement.active_processes,
      unknown_processes: value.retirement.unknown_processes,
    };
  }

  return {
    version: 1,
    runtime_id: value.runtime_id,
    revision: value.revision,
    mode: value.mode,
    state: value.state,
    can_enable_full: value.can_enable_full,
    full_access_unavailable_reason: value.full_access_unavailable_reason as WorkspacePermissionProjection["full_access_unavailable_reason"],
    task_access: taskAccess,
    retirement,
    ...(typeof value.source_token === "string"
      ? { source_token: value.source_token }
      : {}),
  };
}

function parseWorkspaceScope(value: unknown): WorkspaceScopePayload | null {
  if (!isObjectRecord(value) || !isCanonicalAbsolutePath(String(value.project_path ?? ""))) return null;
  if (value.access_mode !== "restricted" && value.access_mode !== "full") return null;
  let effectiveAccess: EffectiveWorkspaceAccess | undefined;
  if (value.effective_access !== undefined) {
    const parsedAccess = parseEffectiveWorkspaceAccess(value.effective_access);
    if (!parsedAccess) return null;
    effectiveAccess = parsedAccess;
  }
  if (value.project_name !== undefined && typeof value.project_name !== "string") return null;
  if (value.restrict_to_workspace !== undefined && typeof value.restrict_to_workspace !== "boolean") return null;
  return {
    ...(value as unknown as WorkspaceScopePayload),
    ...(effectiveAccess ? { effective_access: effectiveAccess } : {}),
  };
}

function parseFolderAccessRequest(value: unknown): FolderAccessRequest | null {
  if (!isObjectRecord(value) || value.version !== 1) return null;
  if (
    typeof value.access_request_id !== "string"
    || !value.access_request_id
    || !isNonnegativeInteger(value.revision)
    || typeof value.chat_id !== "string"
    || !value.chat_id
    || !isObjectRecord(value.task)
    || typeof value.task.turn_id !== "string"
    || !value.task.turn_id
    || typeof value.task.excerpt !== "string"
    || typeof value.blocked_turn_id !== "string"
    || (value.tool_call_id !== null && typeof value.tool_call_id !== "string")
    || typeof value.created_at_ms !== "number"
    || !Number.isFinite(value.created_at_ms)
    || typeof value.status !== "string"
    || !FOLDER_ACCESS_STATUSES.has(value.status)
    || typeof value.reason !== "string"
    || !FOLDER_ACCESS_REASONS.has(value.reason)
    || typeof value.operation !== "string"
    || !FOLDER_ACCESS_OPERATIONS.has(value.operation)
    || !isObjectRecord(value.target)
    || (value.target.kind === "unknown" && value.target.path !== null)
    || ((value.target.kind === "directory" || value.target.kind === "file")
      && (typeof value.target.path !== "string" || !isCanonicalAbsolutePath(value.target.path)))
    || (value.target.kind !== "unknown" && value.target.kind !== "directory" && value.target.kind !== "file")
    || typeof value.purpose !== "string"
    || (value.selected_path !== null && (typeof value.selected_path !== "string" || !isCanonicalAbsolutePath(value.selected_path)))
    || (value.selected_access !== null && !parseEffectiveWorkspaceAccess(value.selected_access))
    || typeof value.can_continue !== "boolean"
    || (value.unavailable_reason !== null && (typeof value.unavailable_reason !== "string" || !FOLDER_ACCESS_UNAVAILABLE_REASONS.has(value.unavailable_reason)))
    || (value.continuation_turn_id !== null && typeof value.continuation_turn_id !== "string")
    || (value.selected_duration !== undefined && value.selected_duration !== null && value.selected_duration !== "once" && value.selected_duration !== "always")
    || (value.task_access_state !== undefined && value.task_access_state !== null && (typeof value.task_access_state !== "string" || !TASK_ACCESS_STATES.has(value.task_access_state)))
  ) return null;
  if (value.folder_proposal !== undefined) {
    const proposal = value.folder_proposal;
    if (!isObjectRecord(proposal) || !isObjectRecord(proposal.entry)
      || !["read_only", "read_write"].includes(String(proposal.requested_access))
      || typeof proposal.entry.name !== "string" || typeof proposal.entry.path !== "string"
      || !isCanonicalAbsolutePath(proposal.entry.path) || typeof proposal.entry.purpose !== "string"
      || typeof proposal.entry.agent_map !== "boolean"
      || !["project", "knowledge"].includes(String(proposal.entry.kind))
      || !Array.isArray(proposal.entry.knowledge_repos) || !Array.isArray(proposal.entry.sync_paths)
      || typeof proposal.entry.auto_sync !== "boolean") return null;
  }
  return {
    ...(value as unknown as FolderAccessRequest),
    ...(value.selected_access === null
      ? { selected_access: null }
      : { selected_access: parseEffectiveWorkspaceAccess(value.selected_access)! }),
  };
}

function parseWorkspaceOnceReceipt(
  value: unknown,
  expectedSubmittedPath: string,
): WorkspaceOnceReceipt | null {
  if (!isObjectRecord(value) || !hasExactKeys(value, [
    "version",
    "duration",
    "runtime_id",
    "permission_revision",
    "access_request_id",
    "request_revision",
    "task_turn_id",
    "submitted_path",
    "canonical_path",
    "file_access",
    "commands",
  ])) return null;
  if (
    value.version !== 1
    || value.duration !== "once"
    || typeof value.runtime_id !== "string"
    || !/^[0-9a-f]{32}$/.test(value.runtime_id)
    || !isNonnegativeInteger(value.permission_revision)
    || typeof value.access_request_id !== "string"
    || typeof value.task_turn_id !== "string"
    || !value.task_turn_id
    || !isValidWorkspaceOnceSubmittedPath(value.submitted_path, expectedSubmittedPath)
    || typeof value.canonical_path !== "string"
    || !isCanonicalAbsolutePath(value.canonical_path)
    || (value.file_access !== "read_only" && value.file_access !== "read_write")
    || typeof value.commands !== "boolean"
    || !isNonnegativeInteger(value.request_revision)
  ) return null;
  return value as unknown as WorkspaceOnceReceipt;
}

function parseWorkspaceOnceResult(
  value: unknown,
  input: WorkspaceOnceActionInput,
  expectedTaskTurnId: string,
): WorkspaceOnceActionResult | null {
  if (!isObjectRecord(value)) return null;
  const request = parseFolderAccessRequest(value.workspace_access_request);
  const scope = parseWorkspaceScope(value.workspace_scope);
  const permissions = normalizeWorkspacePermissionProjection(value.workspace_permissions);
  const receipt = parseWorkspaceOnceReceipt(value.once_receipt, input.path);
  if (!request || !scope || !permissions || !receipt) return null;
  const selected = request.selected_access;
  const scopeAccess = scope.effective_access;
  const task = permissions.task_access;
  if (
    receipt.runtime_id !== input.expected_runtime_id
    || receipt.permission_revision <= input.expected_permission_revision
    || receipt.permission_revision !== permissions.revision
    || receipt.access_request_id !== input.access_request_id
    || receipt.request_revision !== request.revision
    || receipt.request_revision <= input.expected_revision
    || receipt.task_turn_id !== expectedTaskTurnId
    || receipt.submitted_path !== input.path
    || receipt.file_access !== input.file_access
    || receipt.commands !== input.commands
    || request.chat_id !== input.chat_id
    || request.access_request_id !== input.access_request_id
    || request.revision !== receipt.request_revision
    || request.task.turn_id !== expectedTaskTurnId
    || request.status !== "ready"
    || request.selected_duration !== "once"
    || request.task_access_state !== "active"
    || request.selected_path !== receipt.canonical_path
    || !selected
    || scope.access_mode !== "restricted"
    || !scopeAccess
    || selected.policy !== "managed"
    || selected.source !== "task"
    || selected.grant_root !== receipt.canonical_path
    || !selected.exists
    || !selected.read
    || selected.write !== (input.file_access === "read_write")
    || selected.boundary !== "folder"
    || (input.commands && !selected.commands.requested)
    || permissions.mode !== "restricted"
    || permissions.state !== "active"
    || !task
    || task.task_turn_id !== expectedTaskTurnId
    || task.state !== "active"
    || !task.folders.some((folder) => (
      folder.path === receipt.canonical_path
      && folder.file_access === input.file_access
      && folder.commands === input.commands
    ))
  ) return null;
  return {
    workspace_access_request: request,
    workspace_scope: scope,
    workspace_permissions: permissions,
    once_receipt: receipt,
  };
}

function parseWorkspaceModeActionResult(
  value: unknown,
  input: WorkspaceModeActionInput,
): WorkspaceModeActionResult | null {
  if (!isObjectRecord(value)) return null;
  const scope = parseWorkspaceScope(value.workspace_scope);
  const permissions = normalizeWorkspacePermissionProjection(value.workspace_permissions);
  if (
    !scope
    || !permissions
    || scope.access_mode !== input.mode
    || permissions.mode !== input.mode
    || permissions.state !== "active"
    || permissions.runtime_id !== input.expected_runtime_id
    || permissions.revision < input.expected_permission_revision
  ) return null;
  return { workspace_scope: scope, workspace_permissions: permissions };
}

function parseWorkspaceModeConflict(value: unknown): WorkspaceModeConflict | null {
  if (!isObjectRecord(value) || !isObjectRecord(value.error)) return null;
  const { error } = value;
  if (
    error.status !== 409
    || (error.message !== "chat_running"
      && error.message !== "native_processes_active"
      && error.message !== "native_processes_unknown")
  ) return null;
  const scope = parseWorkspaceScope(value.workspace_scope);
  const permissions = normalizeWorkspacePermissionProjection(value.workspace_permissions);
  if (
    !scope
    || !permissions
    || scope.access_mode !== "full"
    || permissions.mode !== "full"
    || permissions.state !== "retiring"
    || permissions.retirement === null
  ) return null;
  return {
    error: { status: 409, message: error.message },
    workspace_scope: scope,
    workspace_permissions: permissions,
  };
}

function compactMcpValues(values: Record<string, unknown>): Record<string, unknown> {
  const payload: Record<string, unknown> = {};
  Object.entries(values).forEach(([key, value]) => {
    if (value === null || value === undefined) return;
    if (typeof value === "string") {
      const trimmed = value.trim();
      if (trimmed) payload[key] = trimmed;
      return;
    }
    payload[key] = value;
  });
  return payload;
}

function splitKey(key: string): { channel: string; chatId: string } {
  const idx = key.indexOf(":");
  if (idx === -1) return { channel: "", chatId: key };
  return { channel: key.slice(0, idx), chatId: key.slice(idx + 1) };
}

function normalizeSessionHandle(value: unknown): SessionHandle | null {
  if (!value || typeof value !== "object") return null;
  const handle = value as Partial<SessionHandle>;
  const id = typeof handle.id === "string" ? handle.id.trim() : "";
  const name = typeof handle.name === "string" ? handle.name.trim() : "";
  if (
    !/^handle_[a-f0-9]{32}$/i.test(id)
    || !name
    || !/^[\p{L}\p{N}_-]+$/u.test(name)
  ) return null;
  return { id, name };
}

export async function listSessions(
  token: string,
  base: string = "",
): Promise<ChatSummary[]> {
  type Row = {
    key: string;
    created_at: string | null;
    updated_at: string | null;
    title?: string;
    preview?: string;
    model_preset?: string | null;
    reasoning_effort?: string | null;
    run_started_at?: number | null;
    recovery_state?: RecoveryState | null;
    harness_binding?: HarnessBinding;
    workspace_scope?: WorkspaceScopePayload | null;
    handle?: SessionHandle | null;
  };
  const body = await request<{ sessions: Row[] }>(
    `${base}/api/sessions`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
  return body.sessions.map((s) => {
    const handle = normalizeSessionHandle(s.handle);
    return {
      key: s.key,
      ...splitKey(s.key),
      createdAt: s.created_at,
      updatedAt: s.updated_at,
      title: s.title ?? "",
      preview: s.preview ?? "",
      modelPreset: s.model_preset ?? null,
      ...(typeof s.reasoning_effort === "string" ? { reasoningEffort: s.reasoning_effort } : {}),
      runStartedAt: s.run_started_at ?? null,
      recoveryState: s.recovery_state ?? null,
      ...(s.harness_binding ? { harnessBinding: s.harness_binding } : {}),
      workspaceScope: s.workspace_scope ?? null,
      handle,
    };
  });
}

/** Disk-backed WebUI display thread snapshot (separate from agent session). */
export interface FetchWebuiThreadOptions {
  limit?: number;
  direction?: "latest" | "before" | "after" | "around";
  before?: string | null;
  after?: string | null;
  around?: string | null;
  promptId?: string | null;
  signal?: AbortSignal;
}

export async function fetchWebuiThread(
  token: string,
  key: string,
  optionsOrBase?: FetchWebuiThreadOptions | string,
  base: string = "",
): Promise<WebuiThreadPersistedPayload | null> {
  const options = typeof optionsOrBase === "string" ? undefined : optionsOrBase;
  const resolvedBase = typeof optionsOrBase === "string" ? optionsOrBase : base;
  const params = new URLSearchParams();
  if (options?.limit !== undefined) params.set("limit", String(options.limit));
  if (options?.direction) params.set("direction", options.direction);
  if (options?.before) params.set("before", options.before);
  if (options?.after) params.set("after", options.after);
  if (options?.around) params.set("around", options.around);
  if (options?.promptId) params.set("prompt_id", options.promptId);
  params.set("view", "history");
  const payload = await fetchThreadView(token, key, params.toString(), options?.signal, resolvedBase);
  if (payload?.view === "history" && payload.sessionKey !== key) {
    throw new ApiError(403, "session history identity mismatch");
  }
  return payload as unknown as WebuiThreadPersistedPayload | null;
}

export async function fetchWebuiThreadControls(
  token: string,
  key: string,
  signal?: AbortSignal,
): Promise<WebuiThreadControlsPayload> {
  const payload = await fetchThreadView(token, key, "view=controls", signal, "");
  if (!payload || (payload.sessionKey !== undefined && payload.sessionKey !== key)) {
    throw new ApiError(503, "permission_state_unavailable");
  }
  // A compatible older gateway may return the combined payload. Use only
  // explicitly supplied control fields from it, never infer them from rows.
  return payload as WebuiThreadControlsPayload;
}

async function readApiErrorDetail(res: Response): Promise<string | null> {
  try {
    if (typeof res.json !== "function") return null;
    const body: unknown = await res.json();
    if (isObjectRecord(body) && typeof body.error === "string" && body.error) {
      return body.error;
    }
  } catch {
    // Non-JSON or empty error response body.
  }
  return null;
}

async function fetchThreadView(
  token: string,
  key: string,
  query: string,
  signal: AbortSignal | undefined,
  base: string,
): Promise<Record<string, unknown> | null> {
  const url = `${base}/api/sessions/${encodeURIComponent(key)}/webui-thread?${query}`;
  const res = await fetchWithTimeout(url, {
    headers: { Authorization: `Bearer ${token}` },
    credentials: "same-origin",
    cache: "no-store",
    signal,
  });
  if (res.status === 404) {
    const detail = await readApiErrorDetail(res);
    if (detail === "prompt_not_found") {
      throw new ApiError(404, detail);
    }
    return null;
  }
  if (!res.ok) {
    const detail = res.status === 409 ? await readApiErrorDetail(res) : null;
    throw new ApiError(res.status, detail ?? `HTTP ${res.status}`);
  }
  const payload: unknown = await res.json();
  if (!isObjectRecord(payload)) return null;
  if (payload.workspace_permissions === undefined) return payload;
  return {
    ...payload,
    workspace_permissions: payload.workspace_permissions === null
      ? null
      : normalizeWorkspacePermissionProjection(payload.workspace_permissions),
  };
}

/** Canonical child references for one parent chat, used after reconnect. */
export async function fetchDelegatedChildren(
  token: string,
  key: string,
  options: { signal?: AbortSignal; base?: string; limit?: number; before?: string | null } = {},
): Promise<WebuiDelegatedChildrenPayload | null> {
  const base = options.base ?? "";
  const params = new URLSearchParams();
  if (options.limit !== undefined) params.set("limit", String(options.limit));
  if (options.before) params.set("before", options.before);
  const query = params.toString();
  const suffix = query ? `?${query}` : "";
  const url = `${base}/api/sessions/${encodeURIComponent(key)}/delegated-children${suffix}`;
  const res = await fetchWithTimeout(url, {
    headers: { Authorization: `Bearer ${token}` },
    credentials: "same-origin",
    cache: "no-store",
    signal: options.signal,
  });
  if (res.status === 404) return null;
  if (!res.ok) {
    const detail = res.status === 409 ? await readApiErrorDetail(res) : null;
    throw new ApiError(res.status, detail ?? `HTTP ${res.status}`);
  }
  const payload: unknown = await res.json();
  if (!isObjectRecord(payload)) return null;
  return payload as unknown as WebuiDelegatedChildrenPayload;
}

export async function fetchSessionTurns(
  token: string,
  key: string,
  options: { signal?: AbortSignal; base?: string; limit?: number; before?: string | null } = {},
): Promise<SessionTurnIndexPayload | null> {
  const base = options.base ?? "";
  const params = new URLSearchParams();
  if (options.limit !== undefined) params.set("limit", String(options.limit));
  if (options.before) params.set("before", options.before);
  const query = params.toString();
  const suffix = query ? `?${query}` : "";
  const url = `${base}/api/sessions/${encodeURIComponent(key)}/turns${suffix}`;
  const res = await fetchWithTimeout(url, {
    headers: { Authorization: `Bearer ${token}` },
    credentials: "same-origin",
    cache: "no-store",
    signal: options.signal,
  });
  if (res.status === 404) return null;
  if (!res.ok) {
    const detail = res.status === 409 ? await readApiErrorDetail(res) : null;
    throw new ApiError(res.status, detail ?? `HTTP ${res.status}`);
  }
  const payload: unknown = await res.json();
  if (!isObjectRecord(payload)) return null;
  return payload as unknown as SessionTurnIndexPayload;
}

export async function fetchFilePreview(
  token: string,
  key: string,
  path: string,
  base: string = "",
): Promise<FilePreviewPayload> {
  const query = new URLSearchParams();
  query.set("path", path);
  return request<FilePreviewPayload>(
    `${base}/api/sessions/${encodeURIComponent(key)}/file-preview?${query}`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function fetchFilePreviewAvailability(
  token: string,
  key: string,
  path: string,
  base: string = "",
): Promise<boolean> {
  const query = new URLSearchParams();
  query.set("path", path);
  query.set("probe", "1");
  const payload = await request<{ available?: boolean }>(
    `${base}/api/sessions/${encodeURIComponent(key)}/file-preview?${query}`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
  return payload.available !== false;
}

export type LocalFilePreviewAction = "reveal" | "open" | "open_with";

export async function openLocalFilePreview(
  transport: WebUIMutationTransport,
  params: {
    sessionKey: string;
    path: string;
    action: LocalFilePreviewAction;
    appId?: string;
  },
): Promise<{ ok: boolean; action: LocalFilePreviewAction; path: string }> {
  const payload: Record<string, unknown> = {
    session_key: params.sessionKey,
    path: params.path,
    action: params.action,
  };
  if (params.appId) {
    payload.app_id = params.appId;
  }
  return mutation<{ ok: boolean; action: LocalFilePreviewAction; path: string }>(
    transport,
    "file_preview.open",
    payload,
  );
}

export async function fetchSessionAutomations(
  token: string,
  key: string,
  base: string = "",
): Promise<SessionAutomationsPayload> {
  return request<SessionAutomationsPayload>(
    `${base}/api/sessions/${encodeURIComponent(key)}/automations`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

function isSessionProcessState(state: unknown): state is SessionProcessState {
  return state === "running" || state === "exited" || state === "timed_out"
    || state === "terminated" || state === "unknown";
}

export function isSessionProcess(value: unknown): value is SessionProcess {
  return isObjectRecord(value)
    && typeof value.process_id === "string" && value.process_id.length > 0
    && typeof value.session_key === "string"
    && typeof value.command === "string"
    && (value.summary === null || typeof value.summary === "string")
    && typeof value.cwd === "string"
    && isSessionProcessState(value.state)
    && typeof value.started_at_ms === "number" && Number.isFinite(value.started_at_ms)
    && (value.ended_at_ms === null || (typeof value.ended_at_ms === "number" && Number.isFinite(value.ended_at_ms)))
    && (value.exit_code === null || (typeof value.exit_code === "number" && Number.isInteger(value.exit_code)))
    && typeof value.notify_on_exit === "boolean"
    && (value.continuation_state === null || (
      typeof value.continuation_state === "string" && [
        "waiting", "ready", "dispatching", "done", "cancelled", "unknown",
      ].includes(value.continuation_state)
    ))
    && (value.continuation_reason === null || typeof value.continuation_reason === "string")
    && typeof value.has_output === "boolean";
}

export type WorkspaceChangeScope = "uncommitted" | "branch" | "history";

export interface WorkspaceCommit {
  sha: string;
  author: string;
  date: string;
  subject: string;
}
export type WorkspaceChangeStatus =
  | "added" | "modified" | "deleted" | "renamed" | "untracked" | "conflicted";

export interface WorkspaceChangeFile {
  path: string;
  old_path?: string | null;
  status: WorkspaceChangeStatus;
  added: number;
  deleted: number;
  binary: boolean;
}

export interface WorkspaceChangeList {
  is_git: true;
  scope: WorkspaceChangeScope;
  project_path: string;
  repo_name: string | null;
  branch: string | null;
  head: string | null;
  upstream: string | null;
  commits?: WorkspaceCommit[];
  /** Branch comparison ref or selected commit ID. */
  base_ref: string | null;
  merge_base: string | null;
  base_candidates: string[];
  files: WorkspaceChangeFile[];
  totals: { files: number; added: number; deleted: number };
  truncated: boolean;
}

export type WorkspaceChangesResult = WorkspaceChangeList | { is_git: false; project_path: string };

export interface WorkspaceChangeDiff {
  path: string;
  status: WorkspaceChangeStatus;
  binary: boolean;
  old_path?: string | null;
  diff: UIFileDiff | null;
}

const WORKSPACE_CHANGE_STATUSES: readonly string[] = [
  "added", "modified", "deleted", "renamed", "untracked", "conflicted",
];

function isNullableString(value: unknown): value is string | null {
  return value === null || typeof value === "string";
}

function isWorkspaceChangeFile(value: unknown): value is WorkspaceChangeFile {
  return isObjectRecord(value)
    && typeof value.path === "string"
    && typeof value.status === "string" && WORKSPACE_CHANGE_STATUSES.includes(value.status)
    && typeof value.added === "number"
    && typeof value.deleted === "number"
    && typeof value.binary === "boolean"
    && (value.old_path === undefined || isNullableString(value.old_path));
}

function isWorkspaceChangesResult(value: unknown): value is WorkspaceChangesResult {
  if (!isObjectRecord(value)) return false;
  if (value.is_git === false) return typeof value.project_path === "string";
  return value.is_git === true
    && (value.scope === "uncommitted" || value.scope === "branch"
      || (value.scope === "history" && Array.isArray(value.commits)
        && value.commits.every((commit) => isObjectRecord(commit)
          && typeof commit.sha === "string" && typeof commit.author === "string"
          && typeof commit.date === "string" && typeof commit.subject === "string")))
    && isNullableString(value.repo_name)
    && isNullableString(value.branch)
    && isNullableString(value.base_ref)
    && Array.isArray(value.base_candidates)
    && value.base_candidates.every((item) => typeof item === "string")
    && Array.isArray(value.files) && value.files.every(isWorkspaceChangeFile)
    && isObjectRecord(value.totals)
    && typeof value.totals.files === "number"
    && typeof value.totals.added === "number"
    && typeof value.totals.deleted === "number"
    && typeof value.truncated === "boolean";
}

function workspaceChangesQuery(scope: WorkspaceChangeScope, base?: string | null, path?: string): string {
  const params = new URLSearchParams({ scope });
  if (scope !== "uncommitted" && base) params.set("base", base);
  if (path !== undefined) params.set("path", path);
  return params.toString();
}

/** Read-only git changes of the session's workspace (plan 4.6). */
export async function fetchWorkspaceChanges(
  token: string,
  key: string,
  options: { scope: WorkspaceChangeScope; base?: string | null },
  signal?: AbortSignal,
): Promise<WorkspaceChangesResult> {
  const payload = await request<unknown>(
    `/api/sessions/${encodeURIComponent(key)}/workspace-changes?${workspaceChangesQuery(options.scope, options.base)}`,
    token,
    { cache: "no-store", signal },
    API_READ_TIMEOUT_MS,
  );
  if (!isWorkspaceChangesResult(payload)) throw new Error("Invalid workspace changes");
  return payload;
}

export async function fetchWorkspaceChangeDiff(
  token: string,
  key: string,
  options: { scope: WorkspaceChangeScope; base?: string | null; path: string },
  signal?: AbortSignal,
): Promise<WorkspaceChangeDiff> {
  const payload = await request<unknown>(
    `/api/sessions/${encodeURIComponent(key)}/workspace-changes/diff?${workspaceChangesQuery(options.scope, options.base, options.path)}`,
    token,
    { cache: "no-store", signal },
    API_READ_TIMEOUT_MS,
  );
  if (
    !isObjectRecord(payload)
    || typeof payload.path !== "string"
    || typeof payload.status !== "string" || !WORKSPACE_CHANGE_STATUSES.includes(payload.status)
    || typeof payload.binary !== "boolean"
    || !(payload.diff === null || isObjectRecord(payload.diff))
  ) {
    throw new Error("Invalid workspace change diff");
  }
  return payload as unknown as WorkspaceChangeDiff;
}


export async function fetchSessionProcesses(
  token: string,
  key: string,
  signal?: AbortSignal,
): Promise<{ processes: SessionProcess[] }> {
  const payload = await request<unknown>(
    `/api/sessions/${encodeURIComponent(key)}/processes`,
    token,
    { cache: "no-store", signal },
    API_READ_TIMEOUT_MS,
  );
  if (!isObjectRecord(payload) || !Array.isArray(payload.processes) || !payload.processes.every(isSessionProcess)) {
    throw new Error("Invalid process list");
  }
  return { processes: payload.processes };
}

export async function fetchSessionProcessOutput(
  token: string,
  key: string,
  processId: string,
  signal?: AbortSignal,
  maxChars = 16_000,
): Promise<SessionProcessOutput> {
  const payload = await request<unknown>(
    `/api/sessions/${encodeURIComponent(key)}/processes/${encodeURIComponent(processId)}/output?max_chars=${Math.max(1, Math.floor(maxChars))}`,
    token,
    { cache: "no-store", signal },
    API_READ_TIMEOUT_MS,
  );
  if (!isObjectRecord(payload) || payload.process_id !== processId
    || typeof payload.output !== "string" || typeof payload.truncated !== "boolean"
    || !isSessionProcessState(payload.state)) {
    throw new Error("Invalid process output");
  }
  return { process_id: processId, output: payload.output, truncated: payload.truncated, state: payload.state };
}

export async function terminateSessionProcess(
  transport: WebUIMutationTransport,
  chatId: string,
  processId: string,
): Promise<{ process: SessionProcess }> {
  const payload = await mutation<unknown>(transport, "process.terminate", { chat_id: chatId, process_id: processId });
  if (!isObjectRecord(payload) || !isSessionProcess(payload.process) || payload.process.process_id !== processId) {
    throw new Error("Invalid process response");
  }
  return { process: payload.process };
}

export interface FetchSessionGeneratedAssetsOptions {
  cursor?: string | null;
  limit?: number;
  sessionCursor?: string | null;
}

export async function fetchSessionGeneratedAssets(
  token: string,
  key: string,
  base: string = "",
  options: FetchSessionGeneratedAssetsOptions = {},
): Promise<SessionGeneratedAssetsPayload> {
  const query = new URLSearchParams();
  if (options.limit !== undefined) query.set("limit", String(options.limit));
  if (options.cursor) query.set("cursor", options.cursor);
  query.set("order", "newest");
  const suffix = query.toString() ? `?${query.toString()}` : "";
  return request<SessionGeneratedAssetsPayload>(
    `${base}/api/sessions/${encodeURIComponent(key)}/generated-assets${suffix}`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function fetchAllGeneratedAssets(
  token: string,
  base: string = "",
  options: FetchSessionGeneratedAssetsOptions = {},
): Promise<SessionGeneratedAssetsPayload> {
  const query = new URLSearchParams();
  if (options.limit !== undefined) query.set("limit", String(options.limit));
  if (options.cursor) query.set("cursor", options.cursor);
  if (options.sessionCursor) query.set("sessionCursor", options.sessionCursor);
  query.set("order", "newest");
  const suffix = query.toString() ? `?${query.toString()}` : "";
  return request<SessionGeneratedAssetsPayload>(
    `${base}/api/generated-assets${suffix}`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export interface FetchSessionArtifactsOptions {
  cursor?: string | null;
  limit?: number;
  kind?: SessionArtifactKind | null;
}

export async function fetchSessionArtifacts(
  token: string,
  key: string,
  base: string = "",
  options: FetchSessionArtifactsOptions = {},
): Promise<SessionArtifactsPayload> {
  const query = new URLSearchParams();
  if (options.limit !== undefined) query.set("limit", String(options.limit));
  if (options.cursor) query.set("cursor", options.cursor);
  if (options.kind) query.set("kind", options.kind);
  const suffix = query.toString() ? `?${query.toString()}` : "";
  return request<SessionArtifactsPayload>(
    `${base}/api/sessions/${encodeURIComponent(key)}/artifacts${suffix}`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function fetchAutomations(
  token: string,
  base: string = "",
): Promise<AutomationsPayload> {
  return request<AutomationsPayload>(
    `${base}/api/webui/automations`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function runAutomationAction(
  transport: WebUIMutationTransport,
  action: "enable" | "disable" | "delete" | "run",
  id: string,
): Promise<AutomationsPayload> {
  return mutation<AutomationsPayload>(transport, `automation.${action}`, { id });
}

export async function updateAutomation(
  transport: WebUIMutationTransport,
  id: string,
  values: AutomationUpdatePayload,
): Promise<AutomationsPayload> {
  return mutation<AutomationsPayload>(transport, "automation.update", { id, values });
}

export async function fetchSkills(
  token: string,
  base: string = "",
): Promise<SkillsPayload> {
  return request<SkillsPayload>(
    `${base}/api/webui/skills`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function fetchSkillDetail(
  token: string,
  name: string,
  base: string = "",
): Promise<SkillDetail> {
  return request<SkillDetail>(
    `${base}/api/webui/skills/${encodeURIComponent(name)}`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function updateSkillEnabled(
  transport: WebUIMutationTransport,
  name: string,
  enabled: boolean,
): Promise<SkillActionPayload> {
  return mutation<SkillActionPayload>(transport, "skill.update", { name, enabled });
}

export async function deleteSkill(
  transport: WebUIMutationTransport,
  name: string,
): Promise<SkillActionPayload> {
  return mutation<SkillActionPayload>(transport, "skill.delete", { name });
}

export async function searchMarketplaceSkills(
  token: string,
  query: string,
  provider: MarketplaceProvider = "all",
  base: string = "",
): Promise<SkillsSearchPayload> {
  const params = new URLSearchParams({ q: query, provider });
  return request<SkillsSearchPayload>(
    `${base}/api/webui/skills/search?${params}`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function fetchTrendingMarketplaceSkills(
  token: string,
  provider: MarketplaceProvider = "all",
  base: string = "",
): Promise<SkillsTrendingPayload> {
  const params = new URLSearchParams({ provider });
  return request<SkillsTrendingPayload>(
    `${base}/api/webui/skills/trending?${params}`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function fetchMarketplaceSkillTrends(
  token: string,
  skillIds: string[],
  base: string = "",
): Promise<SkillsTrendsPayload> {
  const params = new URLSearchParams();
  skillIds.forEach((id) => params.append("id", id));
  return request<SkillsTrendsPayload>(
    `${base}/api/webui/skills/trends?${params}`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function installMarketplaceSkill(
  transport: WebUIMutationTransport,
  provider: Exclude<MarketplaceProvider, "all">,
  source: string,
  skill: string,
  version: string = "",
): Promise<SkillInstallPayload> {
  return mutation<SkillInstallPayload>(
    transport,
    "skill.install",
    { provider, source, skill, ...(version ? { version } : {}) },
    PACKAGE_MUTATION_TIMEOUT_MS,
  );
}

export async function deleteSession(
  transport: WebUIMutationTransport,
  key: string,
  optionsOrBase?: { deleteAutomations?: boolean } | string,
): Promise<SessionDeleteResult> {
  const options = typeof optionsOrBase === "string" ? undefined : optionsOrBase;
  return mutation<SessionDeleteResult>(
    transport,
    "session.delete",
    {
      key,
      ...(options?.deleteAutomations ? { delete_automations: true } : {}),
    },
  );
}

export async function fetchSettings(
  token: string,
  base: string = "",
): Promise<SettingsPayload> {
  return request<SettingsPayload>(
    `${base}/api/settings`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function fetchSettingsUsage(
  token: string,
  base: string = "",
  options?: { includeQuotas?: boolean; refresh?: boolean },
): Promise<NonNullable<SettingsPayload["usage"]>> {
  const params = new URLSearchParams();
  if (options?.includeQuotas) params.set("include_quotas", "1");
  if (options?.includeQuotas && options.refresh) params.set("refresh", "1");
  const query = params.toString();
  return request<NonNullable<SettingsPayload["usage"]>>(
    `${base}/api/settings/usage${query ? `?${query}` : ""}`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export interface VersionCheckResult {
  updateAvailable: {
    currentVersion: string;
    latestVersion: string;
    releaseUrl?: string;
  } | null;
}

export async function checkVersion(
  token: string,
  base: string = "",
): Promise<VersionCheckResult> {
  return request<VersionCheckResult>(
    `${base}/api/settings/version-check`,
    token,
    undefined,
    10_000,
  );
}

export async function fetchWorkspaces(
  token: string,
  base: string = "",
): Promise<WorkspacesPayload> {
  return request<WorkspacesPayload>(
    `${base}/api/workspaces`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export interface WorkspaceGrantCommit {
  commit_token: string;
  root: string;
  extent: "read" | "write";
  /** Canonical-relative path bound by the resolve token. */
  relative_path: string;
}

export async function upsertWorkspaceGrant(
  transport: WebUIMutationTransport,
  grant: FolderGrantInput,
  expectedRevision: number,
  commit?: WorkspaceGrantCommit,
): Promise<WorkspaceGrantUpsertPayload> {
  const payload = await mutation<WorkspacesPayload & { grant_receipt?: unknown }>(
    transport,
    "workspace.grant.upsert",
    {
    expected_revision: expectedRevision,
    path: commit?.relative_path ?? grant.path,
    file_access: grant.file_access,
    commands: grant.commands,
    ...(commit
      ? { commit_token: commit.commit_token, root: commit.root, extent: commit.extent }
      : {}),
    },
  );
  return {
    ...payload,
    grant_receipt: parseWorkspaceGrantReceipt(payload.grant_receipt, grant),
  };
}

export async function allowWorkspaceAccessOnce(
  transport: WebUIMutationTransport,
  input: WorkspaceOnceActionInput,
  expectedTaskTurnId: string,
): Promise<WorkspaceOnceActionResult> {
  const response = await mutation<unknown>(transport, "workspace.access.allow_once", {
    chat_id: input.chat_id,
    access_request_id: input.access_request_id,
    expected_revision: input.expected_revision,
    path: input.path,
    file_access: input.file_access,
    commands: input.commands,
    expected_grants_revision: input.expected_grants_revision,
    expected_runtime_id: input.expected_runtime_id,
    expected_permission_revision: input.expected_permission_revision,
  });
  const parsed = parseWorkspaceOnceResult(response, input, expectedTaskTurnId);
  if (!parsed) throw new ApiError(502, "Invalid workspace Once receipt or response");
  return parsed;
}

export async function setWorkspaceAccessMode(
  transport: WebUIMutationTransport,
  input: WorkspaceModeActionInput,
): Promise<WorkspaceModeActionResult> {
  try {
    const response = await mutation<unknown>(transport, "workspace.access.mode.set", {
      chat_id: input.chat_id,
      mode: input.mode,
      expected_runtime_id: input.expected_runtime_id,
      expected_permission_revision: input.expected_permission_revision,
      request_settings_version: 1,
      ...(input.source_token ? { source_token: input.source_token } : {}),
      ...(input.full_confirmation_id
        ? { full_confirmation_id: input.full_confirmation_id }
        : {}),
    });
    const parsed = parseWorkspaceModeActionResult(response, input);
    if (!parsed) throw new ApiError(502, "Invalid workspace permission mode response");
    return parsed;
  } catch (error) {
    if (error instanceof ApiError && error.status === 409 && isObjectRecord(error.details)) {
      const rawConflict = error.details.workspaceModeConflict;
      const conflict = parseWorkspaceModeConflict(rawConflict);
      if (conflict && conflict.error.message === error.message) {
        throw new WorkspaceModeConflictError(error.message, conflict);
      }
    }
    throw error;
  }
}

export async function prepareWorkspaceFullAccess(
  transport: WebUIMutationTransport,
  chatId: string,
  sourceToken?: string,
): Promise<WorkspaceModeActionResult> {
  const response = await mutation<unknown>(transport, "workspace.access.prepare_full", {
    chat_id: chatId,
    request_settings_version: 1,
    ...(sourceToken ? { source_token: sourceToken } : {}),
  });
  if (!isObjectRecord(response)) {
    throw new ApiError(502, "Invalid workspace Full preparation response");
  }
  const scope = parseWorkspaceScope(response.workspace_scope);
  const permissions = normalizeWorkspacePermissionProjection(
    response.workspace_permissions,
  );
  if (!scope || !permissions || permissions.state !== "active") {
    throw new ApiError(502, "Invalid workspace Full preparation response");
  }
  const fullConfirmationId = typeof response.full_confirmation_id === "string"
    ? response.full_confirmation_id
    : undefined;
  const preparedSourceToken = typeof response.source_token === "string"
    ? response.source_token
    : permissions.source_token;
  return {
    workspace_scope: scope,
    workspace_permissions: permissions,
    ...(preparedSourceToken ? { source_token: preparedSourceToken } : {}),
    ...(fullConfirmationId ? { full_confirmation_id: fullConfirmationId } : {}),
  };
}

/**
 * Prepare Full for a chat that was just created from the new-chat composer.
 *
 * Creating a chat with a model or reasoning selection persists it right away,
 * which binds it to a source token that preparation must present. Read that
 * token the same way an existing chat does. A chat that is still only staged
 * has no source and no controls view yet, so it is prepared without a token.
 */
export async function prepareNewChatFullAccess(
  transport: WebUIMutationTransport,
  token: string,
  chatId: string,
): Promise<WorkspaceModeActionResult> {
  const sourceToken = await fetchWebuiThreadControls(token, `websocket:${chatId}`)
    .then((body) => normalizeWorkspacePermissionProjection(body.workspace_permissions)?.source_token)
    .catch(() => undefined);
  return prepareWorkspaceFullAccess(transport, chatId, sourceToken);
}

export async function revokeWorkspaceGrant(
  transport: WebUIMutationTransport,
  path: string,
  expectedRevision: number,
): Promise<WorkspacesPayload> {
  return mutation<WorkspacesPayload>(transport, "workspace.grant.revoke", {
    expected_revision: expectedRevision,
    path,
  });
}

export async function rememberRepository(
  transport: WebUIMutationTransport,
  entry: RepositoryRecord,
): Promise<WorkspacesPayload> {
  return mutation<WorkspacesPayload>(transport, "repository.remember", { entry });
}

export async function forgetRepository(
  transport: WebUIMutationTransport,
  name: string,
): Promise<WorkspacesPayload> {
  return mutation<WorkspacesPayload>(transport, "repository.forget", { name });
}

export async function discoverRepositories(
  transport: WebUIMutationTransport,
  path: string,
): Promise<RepositoryDiscoveryPayload> {
  return mutation<RepositoryDiscoveryPayload>(transport, "repository.discover", { path });
}

export async function resolveWorkspaceAccessRequest(
  transport: WebUIMutationTransport,
  chatId: string,
  accessRequestId: string,
  expectedRevision: number,
  path: string,
  expectedGrantsRevision: number,
): Promise<FolderAccessActionResult> {
  return mutation<FolderAccessActionResult>(transport, "workspace.access.resolve", {
    chat_id: chatId,
    access_request_id: accessRequestId,
    expected_revision: expectedRevision,
    path,
    expected_grants_revision: expectedGrantsRevision,
  });
}

export async function continueWorkspaceAccessRequest(
  transport: WebUIMutationTransport,
  chatId: string,
  accessRequestId: string,
  expectedRevision: number,
): Promise<FolderAccessActionResult> {
  return mutation<FolderAccessActionResult>(transport, "workspace.access.continue", {
    chat_id: chatId,
    access_request_id: accessRequestId,
    expected_revision: expectedRevision,
  });
}

export async function cancelWorkspaceAccessRequest(
  transport: WebUIMutationTransport,
  chatId: string,
  accessRequestId: string,
  expectedRevision: number,
): Promise<FolderAccessActionResult> {
  return mutation<FolderAccessActionResult>(transport, "workspace.access.cancel", {
    chat_id: chatId,
    access_request_id: accessRequestId,
    expected_revision: expectedRevision,
  });
}

export async function fetchCliApps(
  token: string,
  base: string = "",
): Promise<CliAppsPayload> {
  return request<CliAppsPayload>(
    `${base}/api/settings/cli-apps`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function fetchInstalledCliApps(
  token: string,
  base: string = "",
): Promise<CliAppsPayload> {
  return request<CliAppsPayload>(
    `${base}/api/settings/cli-apps?installed_only=1`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function fetchKohakuFeatures(
  token: string,
  base: string = "",
): Promise<KohakuFeaturesPayload> {
  return request<KohakuFeaturesPayload>(
    `${base}/api/settings/nanobot-features`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function fetchApiService(token: string, base: string = ""): Promise<ApiServicePayload> {
  return request<ApiServicePayload>(`${base}/api/settings/api-service`, token);
}

export async function startApiService(
  transport: WebUIMutationTransport,
  values: { host: string; port: number; timeout: number; apiKey?: string },
): Promise<ApiServicePayload> {
  return mutation<ApiServicePayload>(
    transport,
    "settings.api_service.start",
    {
      host: values.host,
      port: values.port,
      timeout: values.timeout,
      ...(values.apiKey !== undefined ? { api_key: values.apiKey } : {}),
    },
    PACKAGE_MUTATION_TIMEOUT_MS,
  );
}

export async function stopApiService(
  transport: WebUIMutationTransport,
): Promise<ApiServicePayload> {
  return mutation<ApiServicePayload>(transport, "settings.api_service.stop");
}

export async function enableKohakuFeature(
  transport: WebUIMutationTransport,
  name: string,
  options: { instanceId?: string } = {},
): Promise<KohakuFeaturesPayload> {
  return mutation<KohakuFeaturesPayload>(
    transport,
    "settings.feature.enable",
    { name, ...(options.instanceId ? { instance_id: options.instanceId } : {}) },
    PACKAGE_MUTATION_TIMEOUT_MS,
  );
}

export async function disableKohakuFeature(
  transport: WebUIMutationTransport,
  name: string,
  options: { instanceId?: string } = {},
): Promise<KohakuFeaturesPayload> {
  return mutation<KohakuFeaturesPayload>(
    transport,
    "settings.feature.disable",
    { name, ...(options.instanceId ? { instance_id: options.instanceId } : {}) },
  );
}

export async function fetchPairingRequests(
  token: string,
  base: string = "",
): Promise<PairingPayload> {
  return request<PairingPayload>(
    `${base}/api/settings/pairing`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function runPairingAction(
  transport: WebUIMutationTransport,
  action: "approve" | "deny",
  code: string,
): Promise<PairingPayload> {
  return mutation<PairingPayload>(transport, `settings.pairing.${action}`, { code });
}

export async function startChannelConnect(
  transport: WebUIMutationTransport,
  channel: string,
  options: {
    domain?: string;
    instanceId?: string;
    mode?: "replace" | "create";
    force?: boolean;
  } = {},
): Promise<ChannelConnectPayload> {
  return mutation<ChannelConnectPayload>(
    transport,
    "settings.channel.connect.start",
    {
      channel,
      ...(options.domain ? { domain: options.domain } : {}),
      ...(options.instanceId ? { instance_id: options.instanceId } : {}),
      ...(options.mode ? { mode: options.mode } : {}),
      ...(options.force ? { force: true } : {}),
    },
    PACKAGE_MUTATION_TIMEOUT_MS,
  );
}

export async function pollChannelConnect(
  transport: WebUIMutationTransport,
  channel: string,
  sessionId: string,
  params: Readonly<Record<string, string>> = {},
): Promise<ChannelConnectPayload> {
  const values = Object.fromEntries(
    Object.entries(params).filter(([key]) => key !== "session_id"),
  );
  return mutation<ChannelConnectPayload>(
    transport,
    "settings.channel.connect.poll",
    { channel, session_id: sessionId, ...values },
    PACKAGE_MUTATION_TIMEOUT_MS,
  );
}

export async function cancelChannelConnect(
  transport: WebUIMutationTransport,
  channel: string,
  sessionId: string,
): Promise<ChannelConnectPayload> {
  return mutation<ChannelConnectPayload>(
    transport,
    "settings.channel.connect.cancel",
    { channel, session_id: sessionId },
  );
}

export async function configureChannel(
  transport: WebUIMutationTransport,
  name: string,
  values: Record<string, string>,
  options: { enable?: boolean; instanceId?: string } = {},
): Promise<ChannelConfigurePayload> {
  return mutation<ChannelConfigurePayload>(
    transport,
    "settings.channel.configure",
    {
      name,
      values,
      ...(options.enable !== undefined ? { enable: options.enable } : {}),
      ...(options.instanceId ? { instance_id: options.instanceId } : {}),
    },
    PACKAGE_MUTATION_TIMEOUT_MS,
  );
}

export async function validateChannel(
  transport: WebUIMutationTransport,
  name: string,
  values: Record<string, string> = {},
  options: { instanceId?: string } = {},
): Promise<ChannelValidationPayload> {
  return mutation<ChannelValidationPayload>(
    transport,
    "settings.channel.validate",
    { name, values, ...(options.instanceId ? { instance_id: options.instanceId } : {}) },
  );
}

export async function runCliAppAction(
  transport: WebUIMutationTransport,
  action: "install" | "update" | "uninstall" | "test",
  name: string,
): Promise<CliAppsPayload> {
  return mutation<CliAppsPayload>(
    transport,
    `settings.cli_app.${action}`,
    { name },
    action === "install" || action === "update"
      ? PACKAGE_MUTATION_TIMEOUT_MS
      : API_MUTATION_TIMEOUT_MS,
  );
}

export async function fetchMcpPresets(
  token: string,
  base: string = "",
): Promise<McpPresetsPayload> {
  return request<McpPresetsPayload>(
    `${base}/api/settings/mcp-presets`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function startMcpOAuth(
  transport: WebUIMutationTransport,
  name: string,
  reset: boolean = false,
): Promise<McpOAuthFlowPayload> {
  return mutation<McpOAuthFlowPayload>(
    transport,
    "settings.mcp.oauth_start",
    { name, ...(reset ? { reset: true } : {}) },
    30_000,
  );
}

export async function fetchMcpOAuthStatus(
  token: string,
  flowId: string,
  base: string = "",
): Promise<McpOAuthFlowPayload> {
  const query = new URLSearchParams({ flow_id: flowId });
  return request<McpOAuthFlowPayload>(
    `${base}/api/settings/mcp-oauth/status?${query}`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function completeMcpOAuth(
  transport: WebUIMutationTransport,
  flowId: string,
  callbackUrl: string,
): Promise<McpOAuthFlowPayload> {
  return mutation<McpOAuthFlowPayload>(
    transport,
    "settings.mcp.oauth_complete",
    { flow_id: flowId, callback_url: callbackUrl },
  );
}

export async function cancelMcpOAuth(
  transport: WebUIMutationTransport,
  flowId: string,
): Promise<McpOAuthFlowPayload> {
  return mutation<McpOAuthFlowPayload>(
    transport,
    "settings.mcp.oauth_cancel",
    { flow_id: flowId },
  );
}

export async function fetchProviderModels(
  token: string,
  provider: string,
  base: string = "",
  signal?: AbortSignal,
): Promise<ProviderModelsPayload> {
  const query = new URLSearchParams();
  query.set("provider", provider);
  return request<ProviderModelsPayload>(
    `${base}/api/settings/provider-models?${query}`,
    token,
    signal ? { signal } : undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function runMcpPresetAction(
  transport: WebUIMutationTransport,
  action: "enable" | "disable" | "remove" | "test" | "reconnect",
  name: string,
  values: Record<string, string> = {},
): Promise<McpPresetsPayload> {
  return mutation<McpPresetsPayload>(
    transport,
    `settings.mcp.${action}`,
    { name, ...compactMcpValues(values) },
  );
}

export async function saveCustomMcpServer(
  transport: WebUIMutationTransport,
  values: Record<string, string>,
): Promise<McpPresetsPayload> {
  return mutation<McpPresetsPayload>(
    transport,
    "settings.mcp.custom",
    compactMcpValues(values),
  );
}

export async function importMcpConfig(
  transport: WebUIMutationTransport,
  config: string,
): Promise<McpPresetsPayload> {
  return mutation<McpPresetsPayload>(transport, "settings.mcp.import", { config });
}

export async function updateMcpServerTools(
  transport: WebUIMutationTransport,
  name: string,
  enabledTools: string[],
): Promise<McpPresetsPayload> {
  return mutation<McpPresetsPayload>(
    transport,
    "settings.mcp.tools",
    { name, enabled_tools: enabledTools },
  );
}

export async function listSlashCommands(
  token: string,
  base: string = "",
): Promise<SlashCommand[]> {
  type Row = {
    command: string;
    title: string;
    description: string;
    icon: string;
    arg_hint?: string;
    lifecycle?: unknown;
    accepts_args?: unknown;
  };
  const body = await request<{ commands: Row[] }>(
    `${base}/api/commands`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
  return body.commands
    .flatMap((command) => {
      if (!isSlashCommandLifecycle(command.lifecycle)) return [];
      return [{
        command: command.command,
        title: command.title,
        description: command.description,
        icon: command.icon,
        argHint: command.arg_hint ?? "",
        lifecycle: command.lifecycle,
        acceptsArgs: command.accepts_args === true,
      }];
    });
}

export async function fetchSidebarState(
  token: string,
  base: string = "",
): Promise<SidebarStatePayload> {
  return request<SidebarStatePayload>(
    `${base}/api/webui/sidebar-state`,
    token,
    undefined,
    API_READ_TIMEOUT_MS,
  );
}

export async function updateSidebarState(
  transport: WebUIMutationTransport,
  state: SidebarStatePayload,
): Promise<SidebarStatePayload> {
  return mutation<SidebarStatePayload>(transport, "sidebar.update", { state });
}

function modelGenerationSettingsPayload(
  configuration: Pick<
    ModelConfigurationCreate,
    "maxTokens" | "contextWindowTokens" | "temperature" | "reasoningEffort"
  >,
): Record<string, unknown> {
  const payload: Record<string, unknown> = {};
  if (configuration.maxTokens !== undefined) {
    payload.max_tokens = configuration.maxTokens ?? "auto";
  }
  if (configuration.contextWindowTokens !== undefined) {
    payload.context_window_tokens = configuration.contextWindowTokens;
  }
  if (configuration.temperature !== undefined) {
    payload.temperature = configuration.temperature;
  }
  if (configuration.reasoningEffort !== undefined) {
    payload.reasoning_effort = configuration.reasoningEffort ?? "";
  }
  return payload;
}

export async function createModelConfiguration(
  transport: WebUIMutationTransport,
  configuration: ModelConfigurationCreate,
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(
    transport,
    "settings.model_configuration.create",
    {
      name: configuration.name,
      provider: configuration.provider,
      model: configuration.model,
      ...modelGenerationSettingsPayload(configuration),
    },
  );
}

export async function updateModelConfiguration(
  transport: WebUIMutationTransport,
  configuration: ModelConfigurationUpdate,
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(
    transport,
    "settings.model_configuration.update",
    {
      name: configuration.name,
      ...(configuration.newName !== undefined ? { new_name: configuration.newName } : {}),
      ...(configuration.provider !== undefined ? { provider: configuration.provider } : {}),
      ...(configuration.model !== undefined ? { model: configuration.model } : {}),
      ...modelGenerationSettingsPayload(configuration),
    },
  );
}

export async function deleteModelConfiguration(
  transport: WebUIMutationTransport,
  name: string,
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(
    transport,
    "settings.model_configuration.delete",
    { name },
  );
}

export async function migrateModelConfigurations(
  transport: WebUIMutationTransport,
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(transport, "settings.model_configuration.migrate");
}

export async function updateModelCallOrder(
  transport: WebUIMutationTransport,
  order: string[],
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(transport, "settings.model_call_order.update", { order });
}

export async function updateAutoFallback(
  transport: WebUIMutationTransport,
  enabled: boolean,
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(transport, "settings.agent.update", {
    auto_fallback: enabled,
  });
}

export async function updateSuperAgentModelRouting(
  transport: WebUIMutationTransport,
  payload: UpdateSuperAgentModelRoutingRequest,
): Promise<SuperAgentModelRoutingPayload> {
  const body: Record<string, unknown> = {
    main_assistant: payload.main_assistant,
    role_defaults: payload.role_defaults,
  };
  if (typeof payload.auto_approve_session_launch === "boolean") {
    body.auto_approve_session_launch = payload.auto_approve_session_launch;
  }
  return mutation<SuperAgentModelRoutingPayload>(
    transport,
    "settings.superagent.model_routing.update",
    body,
  );
}

export async function toggleProviderModel(
  transport: WebUIMutationTransport,
  update: ProviderModelToggle,
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(transport, "settings.provider_model.toggle", { ...update });
}

export async function updateProviderSettings(
  transport: WebUIMutationTransport,
  update: ProviderSettingsUpdate,
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(transport, "settings.provider.update", { ...update });
}

export async function createProviderSettings(
  transport: WebUIMutationTransport,
  update: ProviderCreationUpdate,
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(transport, "settings.provider.create", { ...update });
}

export async function deleteProviderSettings(
  transport: WebUIMutationTransport,
  provider: string,
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(transport, "settings.provider.delete", { provider });
}

export async function loginProviderOAuth(
  transport: WebUIMutationTransport,
  provider: string,
  remoteBrowserAccess: boolean = false,
): Promise<ProviderOAuthLoginResult> {
  return mutation<ProviderOAuthLoginResult>(
    transport,
    "settings.provider.oauth_login",
    { provider, ...(remoteBrowserAccess ? { remote_browser: true } : {}) },
  );
}

export async function completeProviderOAuth(
  transport: WebUIMutationTransport,
  provider: string,
  flowId: string,
  authorizationResponse?: string,
): Promise<ProviderOAuthCompletionResult> {
  return mutation<ProviderOAuthCompletionResult>(
    transport,
    "settings.provider.oauth_complete",
    {
      provider,
      flow_id: flowId,
      ...(authorizationResponse ? { authorization_response: authorizationResponse } : {}),
    },
  );
}

export async function logoutProviderOAuth(
  transport: WebUIMutationTransport,
  provider: string,
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(transport, "settings.provider.oauth_logout", { provider });
}

export async function updateWebSearchSettings(
  transport: WebUIMutationTransport,
  update: WebSearchSettingsUpdate,
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(
    transport,
    "settings.web_search.update",
    {
      provider: update.provider,
      ...(update.apiKey !== undefined ? { api_key: update.apiKey } : {}),
      ...(update.baseUrl !== undefined ? { base_url: update.baseUrl } : {}),
      ...(update.maxResults !== undefined ? { max_results: update.maxResults } : {}),
      ...(update.timeout !== undefined ? { timeout: update.timeout } : {}),
      ...(update.useJinaReader !== undefined
        ? { use_jina_reader: update.useJinaReader }
        : {}),
      ...(update.fetchProvider !== undefined
        ? { fetch_provider: update.fetchProvider }
        : {}),
      ...(update.browserCdpUrl !== undefined
        ? { browser_cdp_url: update.browserCdpUrl }
        : {}),
      ...(update.browserTarget !== undefined
        ? { browser_target: update.browserTarget }
        : {}),
      ...(update.browserPinTab !== undefined
        ? { browser_pin_tab: update.browserPinTab }
        : {}),
      ...(update.browserSession !== undefined
        ? { browser_session: update.browserSession }
        : {}),
      ...(update.browserLaunchCommand !== undefined
        ? { browser_launch_command: update.browserLaunchCommand }
        : {}),
      ...(update.browserLaunchWaitSeconds !== undefined
        ? { browser_launch_wait_seconds: update.browserLaunchWaitSeconds }
        : {}),
    },
  );
}

export async function updateNetworkSafetySettings(
  transport: WebUIMutationTransport,
  update: NetworkSafetySettingsUpdate,
): Promise<SettingsPayload> {
  const payload: Record<string, unknown> = {
    webui_allow_local_service_access: update.webuiAllowLocalServiceAccess,
    webui_default_access_mode: update.webuiDefaultAccessMode,
  };
  if (update.sandboxAutoReview !== undefined) {
    payload.sandbox_auto_review = update.sandboxAutoReview;
  }
  return mutation<SettingsPayload>(
    transport,
    "settings.network_safety.update",
    payload,
  );
}

export async function updateImageGenerationSettings(
  transport: WebUIMutationTransport,
  update: ImageGenerationSettingsUpdate,
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(
    transport,
    "settings.image_generation.update",
    {
      enabled: update.enabled,
      provider: update.provider,
      model: update.model,
      default_aspect_ratio: update.defaultAspectRatio,
      default_image_size: update.defaultImageSize,
      max_images_per_turn: update.maxImagesPerTurn,
    },
  );
}

export async function updateTranscriptionSettings(
  transport: WebUIMutationTransport,
  update: TranscriptionSettingsUpdate,
): Promise<SettingsPayload> {
  return mutation<SettingsPayload>(
    transport,
    "settings.transcription.update",
    {
      enabled: update.enabled,
      provider: update.provider,
      model: update.model,
      language: update.language,
      max_duration_sec: update.maxDurationSec,
      max_upload_mb: update.maxUploadMb,
      correct_text: update.correctText,
      local_device: update.localDevice,
      local_threads: update.localThreads ?? "",
      local_idle_unload_minutes: update.localIdleUnloadMinutes,
    },
  );
}

const LOCAL_TRANSCRIPTION_STATUS_TIMEOUT_MS = 120_000;

/** Local speech engine runtime state plus the hardware it can run on. */
export async function fetchLocalTranscriptionStatus(
  token: string,
  options: { refresh?: boolean; base?: string } = {},
): Promise<LocalTranscriptionStatusPayload> {
  const query = options.refresh ? "?refresh=1" : "";
  return request<LocalTranscriptionStatusPayload>(
    `${options.base ?? ""}/api/settings/transcription/local${query}`,
    token,
    undefined,
    LOCAL_TRANSCRIPTION_STATUS_TIMEOUT_MS,
  );
}

/** Start installing the local speech engine; progress is read via the status call. */
export async function installLocalTranscription(
  transport: WebUIMutationTransport,
): Promise<{ runtime: LocalTranscriptionRuntime }> {
  return mutation<{ runtime: LocalTranscriptionRuntime }>(
    transport,
    "settings.transcription.local_install",
  );
}

export interface FolderLocationEdit {
  operation_id: string;
  expected_grants_revision: number;
  expected_catalog_revision: number;
  path: string;
  entry: RepositoryRecord | null;
  access: "keep" | "inherit" | "read_only" | "read_write";
}

export async function editFolderLocation(transport: WebUIMutationTransport, edit: FolderLocationEdit): Promise<WorkspacesPayload> {
  return mutation<WorkspacesPayload>(transport, "workspace.folder.edit", { ...edit });
}

export async function approveFolderProposal(transport: WebUIMutationTransport, payload: {
  chat_id: string; access_request_id: string; expected_revision: number;
  expected_grants_revision: number; expected_catalog_revision: number;
  file_access: "read_only" | "read_write"; agent_map: boolean;
}): Promise<FolderAccessActionResult> {
  const result = await mutation<unknown>(transport, "workspace.access.add_folder", payload);
  if (!isObjectRecord(result)) throw new ApiError(502, "Invalid folder approval response");
  const request = parseFolderAccessRequest(result.workspace_access_request);
  const scope = parseWorkspaceScope(result.workspace_scope);
  if (!request || !scope || request.chat_id !== payload.chat_id
    || request.access_request_id !== payload.access_request_id || request.revision <= payload.expected_revision
    || request.status !== "ready" || !request.selected_path || scope.project_path !== request.selected_path) {
    throw new ApiError(502, "Invalid folder approval response");
  }
  return { workspace_access_request: request, workspace_scope: scope };
}

export interface FetchProjectsOverviewOptions {
  limit?: number;
  cursor?: string | null;
  includeArchived?: boolean;
  signal?: AbortSignal;
}

export async function fetchProjectsOverview(
  token: string,
  options: FetchProjectsOverviewOptions = {},
): Promise<ProjectsOverviewResponse> {
  const params = new URLSearchParams();
  if (typeof options.limit === "number" && Number.isFinite(options.limit)) {
    params.set("limit", String(Math.max(1, Math.min(100, Math.floor(options.limit)))));
  }
  if (typeof options.cursor === "string" && options.cursor.trim()) {
    params.set("cursor", options.cursor.trim());
  }
  if (options.includeArchived !== undefined) {
    params.set("include_archived", options.includeArchived ? "true" : "false");
  }
  const query = params.toString();
  return request<ProjectsOverviewResponse>(
    query ? `/api/projects/overview?${query}` : "/api/projects/overview",
    token,
    options.signal ? { signal: options.signal } : undefined,
    API_READ_TIMEOUT_MS,
  );
}

export interface FetchProjectDetailOptions {
  includeHistory?: boolean;
  signal?: AbortSignal;
}

export async function fetchProjectDetail(
  token: string,
  projectId: string,
  options: FetchProjectDetailOptions = {},
): Promise<ProjectDetailResponse> {
  const params = new URLSearchParams();
  if (options.includeHistory !== undefined) {
    params.set("include_history", options.includeHistory ? "true" : "false");
  }
  const query = params.toString();
  const basePath = `/api/projects/${encodeURIComponent(projectId)}`;
  return request<ProjectDetailResponse>(
    query ? `${basePath}?${query}` : basePath,
    token,
    options.signal ? { signal: options.signal } : undefined,
    API_READ_TIMEOUT_MS,
  );
}

const PROJECT_MUTATION_ERROR_CODES = new Set<ProjectMutationErrorCode>([
  "duplicate_step_claim",
  "stale_required_input",
  "checkout_overlap_refused",
  "mode_disabled",
  "capacity_exceeded",
  "origin_mismatch",
  "worker_busy",
  "steer_unavailable",
  "project_busy",
  "confirmation_mismatch",
  "model_binding_changed",
  "direct_input_conflict",
  "revision_conflict",
  "launch_held",
  "worktree_dirty",
  "worktree_in_use",
  "worktree_unverified",
  "payload_conflict",
  "reuse_denied",
  "already_resolved",
  "invalid_request",
  "not_found",
  "forbidden",
  "projects_unavailable",
]);

/** Structured error returned by Increment 2 owner project mutations. */
export class ProjectMutationError extends ApiError {
  code: ProjectMutationErrorCode | string;
  detail: string;
  override details: Record<string, unknown>;

  constructor(
    status: number,
    code: ProjectMutationErrorCode | string,
    detail: string,
    details: Record<string, unknown> = {},
  ) {
    super(status, detail || code, details);
    this.code = code;
    this.detail = detail || code;
    this.details = details;
    this.name = "ProjectMutationError";
  }

  get directInputConflict(): DirectInputConflictDetails | null {
    if (this.code !== "direct_input_conflict") return null;
    const d = this.details;
    if (
      typeof d.assignment_id !== "string"
      || typeof d.session_key !== "string"
      || typeof d.question_source_revision !== "number"
      || typeof d.current_source_revision !== "number"
    ) {
      return null;
    }
    return {
      assignment_id: d.assignment_id,
      session_key: d.session_key,
      question_source_revision: d.question_source_revision,
      current_source_revision: d.current_source_revision,
      intervening_event_ids: Array.isArray(d.intervening_event_ids)
        ? d.intervening_event_ids.filter((item): item is string => typeof item === "string")
        : [],
      intervening_previews: Array.isArray(d.intervening_previews)
        ? d.intervening_previews.filter((item): item is string => typeof item === "string")
        : [],
    };
  }

  get alreadyResolved(): AlreadyResolvedDetails | null {
    if (this.code !== "already_resolved") return null;
    const d = this.details;
    if (typeof d.decision_entry_id !== "string") return null;
    return {
      decision_entry_id: d.decision_entry_id,
      decision_revision: typeof d.decision_revision === "number" ? d.decision_revision : 1,
      current_value: typeof d.current_value === "string" ? d.current_value : "",
    };
  }

  get reuseDenied(): ReuseDeniedDetails | null {
    if (this.code !== "reuse_denied") return null;
    const d = this.details;
    return {
      reason_code: typeof d.reason_code === "string" ? d.reason_code : "reuse_denied",
      requires_fresh_session: d.requires_fresh_session !== false,
    };
  }
}

function tryParseJsonRecord(raw: string): Record<string, unknown> | null {
  const trimmed = raw.trim();
  if (!trimmed.startsWith("{")) return null;
  try {
    const parsed: unknown = JSON.parse(trimmed);
    return isObjectRecord(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

function envelopeFromRecord(
  record: Record<string, unknown>,
  fallbackStatus: number,
): ProjectMutationError | null {
  if (typeof record.error === "string" && record.error.trim()) {
    const code = record.error.trim();
    const detail = typeof record.detail === "string" && record.detail.trim()
      ? record.detail.trim()
      : code;
    const details = isObjectRecord(record.details) ? record.details : {};
    return new ProjectMutationError(fallbackStatus, code, detail, details);
  }
  return null;
}

/**
 * Parse a structured Increment 2 error envelope (`direct_input_conflict`,
 * `revision_conflict`, `payload_conflict`, `reuse_denied`, `already_resolved`, etc.)
 * from `ApiError`, `WebUIMutationError`, or raw error objects.
 */
export function parseProjectMutationError(error: unknown): ProjectMutationError | null {
  if (error instanceof ProjectMutationError) return error;

  const status = (
    error instanceof ApiError
      ? error.status
      : isObjectRecord(error) && typeof error.status === "number"
        ? error.status
        : error instanceof Error && "status" in error && typeof (error as { status?: unknown }).status === "number"
          ? ((error as { status: number }).status)
          : 500
  );

  if (error instanceof ApiError && isObjectRecord(error.details)) {
    const fromDetails = envelopeFromRecord(error.details, status);
    if (fromDetails) return fromDetails;
  }

  if (isObjectRecord(error)) {
    const direct = envelopeFromRecord(error as ProjectMutationErrorEnvelope & Record<string, unknown>, status);
    if (direct) return direct;
    if (isObjectRecord(error.details)) {
      const nested = envelopeFromRecord(error.details, status);
      if (nested) return nested;
    }
  }

  const message = error instanceof Error
    ? error.message
    : isObjectRecord(error) && typeof error.message === "string"
      ? error.message
      : "";

  if (message) {
    const parsedJson = tryParseJsonRecord(message);
    if (parsedJson) {
      const fromJson = envelopeFromRecord(parsedJson, status);
      if (fromJson) return fromJson;
    }
    const trimmed = message.trim();
    if (PROJECT_MUTATION_ERROR_CODES.has(trimmed as ProjectMutationErrorCode)) {
      const details = error instanceof ApiError && isObjectRecord(error.details) ? error.details : {};
      return new ProjectMutationError(status, trimmed, trimmed, details);
    }
  }

  if (status === 503) {
    return new ProjectMutationError(
      503,
      "projects_unavailable",
      message || "Work tracking is currently unavailable.",
    );
  }
  if (status === 409 && message) {
    return new ProjectMutationError(409, "revision_conflict", message);
  }
  return null;
}

/** Generate a stable client-side `operation_id` for idempotent owner mutations. */
export function createProjectOperationId(prefix = "op"): string {
  const randomUuid = typeof globalThis.crypto?.randomUUID === "function"
    ? globalThis.crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
  return `${prefix}_${randomUuid}`;
}

async function projectMutation<T>(
  transport: WebUIMutationTransport,
  action: ProjectMutationAction,
  payload: Record<string, unknown>,
  timeoutMs: number = API_MUTATION_TIMEOUT_MS,
): Promise<T> {
  const operationId = typeof payload.operation_id === "string" && payload.operation_id.trim()
    ? payload.operation_id.trim()
    : createProjectOperationId();
  try {
    return await transport.requestMutation<T>(
      action,
      { ...payload, operation_id: operationId },
      timeoutMs,
    );
  } catch (reason) {
    const parsed = parseProjectMutationError(reason);
    if (parsed) throw parsed;
    if (reason instanceof ApiError) throw reason;
    const status = (
      typeof reason === "object"
      && reason !== null
      && "status" in reason
      && typeof reason.status === "number"
    ) ? reason.status : 500;
    const message = reason instanceof Error ? reason.message : "Project mutation failed";
    throw new ApiError(status, message);
  }
}

export async function createProject(
  transport: WebUIMutationTransport,
  input: CreateProjectRequest,
): Promise<CreateProjectResponse> {
  return projectMutation<CreateProjectResponse>(
    transport,
    "projects.project.create",
    {
      name: input.name,
      ...(input.operation_id ? { operation_id: input.operation_id } : {}),
      ...(input.purpose !== undefined ? { purpose: input.purpose } : {}),
      ...(input.workspace_refs !== undefined ? { workspace_refs: input.workspace_refs } : {}),
    },
  );
}

export async function createProjectOutcome(
  transport: WebUIMutationTransport,
  input: CreateOutcomeRequest,
): Promise<CreateOutcomeResponse> {
  return projectMutation<CreateOutcomeResponse>(
    transport,
    "projects.outcome.create",
    {
      project_id: input.project_id,
      objective: input.objective,
      ...(input.operation_id ? { operation_id: input.operation_id } : {}),
      ...(input.criteria !== undefined ? { criteria: input.criteria } : {}),
    },
  );
}

export async function updateProjectOutcome(
  transport: WebUIMutationTransport,
  input: UpdateOutcomeRequest,
): Promise<UpdateOutcomeResponse> {
  return projectMutation<UpdateOutcomeResponse>(
    transport,
    "projects.outcome.update",
    {
      project_id: input.project_id,
      outcome_id: input.outcome_id,
      expected_revision: input.expected_revision,
      ...(input.operation_id ? { operation_id: input.operation_id } : {}),
      ...(input.disposition !== undefined ? { disposition: input.disposition } : {}),
      ...(input.held !== undefined ? { held: input.held } : {}),
      ...(input.next_action !== undefined ? { next_action: input.next_action } : {}),
    },
  );
}

export async function attachProjectAssignment(
  transport: WebUIMutationTransport,
  input: AttachAssignmentRequest,
): Promise<AttachAssignmentResponse> {
  return projectMutation<AttachAssignmentResponse>(
    transport,
    "projects.assignment.attach",
    {
      project_id: input.project_id,
      role: input.role,
      session_key: input.session_key,
      ...(input.operation_id ? { operation_id: input.operation_id } : {}),
      ...(input.outcome_id !== undefined ? { outcome_id: input.outcome_id } : {}),
      ...(input.expected_origin !== undefined ? { expected_origin: input.expected_origin } : {}),
    },
  );
}

export async function archiveProjectAssignment(
  transport: WebUIMutationTransport,
  input: ArchiveAssignmentRequest,
): Promise<ArchiveAssignmentResponse> {
  return projectMutation<ArchiveAssignmentResponse>(
    transport,
    "projects.assignment.archive",
    {
      project_id: input.project_id,
      assignment_id: input.assignment_id,
      archived: input.archived,
      expected_revision: input.expected_revision,
      ...(input.operation_id ? { operation_id: input.operation_id } : {}),
    },
  );
}

export async function reconnectProjectAssignment(
  transport: WebUIMutationTransport,
  input: ReconnectAssignmentRequest,
): Promise<ReconnectAssignmentResponse> {
  return projectMutation<ReconnectAssignmentResponse>(
    transport,
    "projects.assignment.reconnect",
    {
      project_id: input.project_id,
      assignment_id: input.assignment_id,
      expected_revision: input.expected_revision,
      new_origin: input.new_origin,
      ...(input.operation_id ? { operation_id: input.operation_id } : {}),
    },
  );
}

export async function resolveProjectQuestion(
  transport: WebUIMutationTransport,
  input: ResolveQuestionRequest,
): Promise<ResolveQuestionResponse> {
  return projectMutation<ResolveQuestionResponse>(
    transport,
    "projects.question.resolve",
    {
      project_id: input.project_id,
      question_entry_id: input.question_entry_id,
      expected_revision: input.expected_revision,
      answer_value: input.answer_value,
      ...(input.operation_id ? { operation_id: input.operation_id } : {}),
      ...(input.selected_option_id !== undefined
        ? { selected_option_id: input.selected_option_id }
        : {}),
      ...(input.reason !== undefined ? { reason: input.reason } : {}),
      direct_input_resolution: input.direct_input_resolution ?? null,
    },
  );
}

export async function correctProjectDecision(
  transport: WebUIMutationTransport,
  input: CorrectDecisionRequest,
): Promise<CorrectDecisionResponse> {
  return projectMutation<CorrectDecisionResponse>(
    transport,
    "projects.decision.correct",
    {
      project_id: input.project_id,
      decision_entry_id: input.decision_entry_id,
      expected_revision: input.expected_revision,
      new_value: input.new_value,
      ...(input.operation_id ? { operation_id: input.operation_id } : {}),
      ...(input.reason !== undefined ? { reason: input.reason } : {}),
    },
  );
}

export async function shareProjectArtifact(
  transport: WebUIMutationTransport,
  input: ShareArtifactRequest,
): Promise<ShareArtifactResponse> {
  return projectMutation<ShareArtifactResponse>(
    transport,
    "projects.artifact.share",
    {
      project_id: input.project_id,
      target_assignment_id: input.target_assignment_id,
      source_session_key: input.source_session_key,
      source_path: input.source_path,
      ...(input.operation_id ? { operation_id: input.operation_id } : {}),
      ...(input.label !== undefined ? { label: input.label } : {}),
      ...(input.media_type !== undefined ? { media_type: input.media_type } : {}),
      ...(input.ttl_seconds !== undefined ? { ttl_seconds: input.ttl_seconds } : {}),
    },
  );
}

export async function downloadProjectExport(token: string, projectId: string): Promise<void> {
  const response = await fetchWithTimeout(
    `/api/projects/export?project_id=${encodeURIComponent(projectId)}`,
    { headers: { Authorization: `Bearer ${token}` }, credentials: "same-origin", cache: "no-store" },
    API_READ_TIMEOUT_MS,
  );
  if (!response.ok) {
    throw new ApiError(response.status, await readApiErrorDetail(response) ?? `HTTP ${response.status}`);
  }
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = `project-${projectId}.json`;
  document.body.append(link);
  link.click();
  link.remove();
  // Let the browser consume the blob before releasing its URL.
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function purgeProject(
  transport: WebUIMutationTransport,
  input: { operation_id: string; project_id: string; confirm_name: string; expected_revision?: number },
): Promise<{ operation_id: string; project_id: string; purged: boolean; replayed: boolean }> {
  return projectMutation(transport, "projects.project.purge", input);
}

export async function revokeProjectArtifact(
  transport: WebUIMutationTransport,
  input: RevokeArtifactRequest,
): Promise<RevokeArtifactResponse> {
  return projectMutation<RevokeArtifactResponse>(
    transport,
    "projects.artifact.revoke",
    {
      project_id: input.project_id,
      artifact_id: input.artifact_id,
      ...(input.operation_id ? { operation_id: input.operation_id } : {}),
      ...(input.reason !== undefined ? { reason: input.reason } : {}),
    },
  );
}

// Keep the operation ID on the caller's intent across transport retries.
export function decideWorkProposal(
  transport: WebUIMutationTransport, project_id: string, proposal_id: string,
  decision: "accept" | "dismiss" | "retry" | `override:${string}`,
) {
  return projectMutation(transport, "projects.dispatch.confirm", {
    project_id, proposal_id, decision,
    operation_id: decision === "retry" || decision.startsWith("override:")
      ? createProjectOperationId() : decision + "_" + proposal_id,
  });
}

export function confirmProjectDispatch(
  transport: WebUIMutationTransport,
  payload: ConfirmDispatchRequest,
): Promise<ConfirmDispatchResponse> {
  return projectMutation(transport, "projects.dispatch.confirm", { ...payload });
}

export function withdrawProjectDispatch(
  transport: WebUIMutationTransport,
  payload: WithdrawDispatchRequest,
): Promise<WithdrawDispatchResponse> {
  return projectMutation(transport, "projects.dispatch.withdraw", { ...payload });
}

export function projectCreation(
  transport: WebUIMutationTransport,
  step: "preview" | "confirm" | "reconcile" | "abandon" | "discard" | "remove",
  payload: Record<string, unknown>,
) {
  const action = step === "abandon" ? "projects.launch.abandon"
    : step === "remove" ? "projects.worktree.remove"
    : step === "discard" ? "projects.worktree.discard" : `projects.creation.${step}` as const;
  return projectMutation<import("./projects-types").CreationItem>(
    transport, action, payload,
  );
}

export function readBoard<T>(token: string, kind: string, offset = 0, session = "") {
  const params = new URLSearchParams({ kind, offset: String(offset), session });
  return request<{ items: T[]; more: boolean }>(`/api/board?${params}`, token);
}

export interface SessionQuestion {
  request_id: string;
  session_key: string;
  questions: Array<{
    prompt: string;
    options?: Array<{ label: string; description?: string; recommended?: boolean }>;
    multiple?: boolean;
    allow_custom?: boolean;
  }>;
}

export function fetchSessionQuestions(token: string) {
  return request<{ items: SessionQuestion[] }>("/api/questions", token, undefined, API_READ_TIMEOUT_MS);
}
