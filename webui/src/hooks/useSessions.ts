import { useCallback, useEffect, useRef, useState } from "react";

import { useClient } from "@/providers/ClientProvider";
import i18n from "@/i18n";
import {
  ApiError,
  type FetchWebuiThreadOptions,
  deleteSession as apiDeleteSession,
  fetchDelegatedChildren,
  fetchSessionAutomations,
  fetchSessionTurns,
  fetchWebuiThread,
  fetchWebuiThreadControls,
  listSessions,
  normalizeWorkspacePermissionProjection,
} from "@/lib/api";
import { hasPendingAgentActivity } from "@/lib/activity-timeline";
import {
  delegatedChildReferences,
  mergeDelegatedChildRows,
  parseSourceOrigin,
  parseStopExpectation,
} from "@/lib/delegated-child-projection";
import { mergeRunStateSnapshot, parseRunState } from "@/lib/run-state";
import { deriveTitle } from "@/lib/format";
import {
  clearCachedSessionPage,
  readCachedSessionPage,
  writeCachedSessionPage,
} from "@/lib/session-page-cache";
import type {
  ChatSummary,
  ChatHarness,
  DelegatedChildReference,
  FolderAccessRequest,
  PendingPromptReveal,
  SessionAutomationJob,
  SessionDeleteResult,
  SessionPromptSummary,
  SessionTurnIndexPayload,
  SessionTurnSummary,
  SourceOrigin,
  UIMessage,
  StopExpectation,
  RunState,
  WorkspacePermissionProjection,
  WorkspaceScopePayload,
} from "@/lib/types";

const EMPTY_MESSAGES: UIMessage[] = [];
const EMPTY_CHILD_INVENTORY: DelegatedChildReference[] = [];
const EMPTY_TURN_INDEX: SessionTurnSummary[] = [];
const EMPTY_PROMPT_INDEX: SessionPromptSummary[] = [];
const INITIAL_HISTORY_PAGE_LIMIT = 40;
const TURN_INDEX_PAGE_LIMIT = 100;
const OLDER_HISTORY_PAGE_LIMIT = 120;
// Upper bound on extra older pages read to reconnect a refreshed latest page
// to the window already on screen (e.g. after one long, tool-heavy turn).
const MAX_HISTORY_GAP_PAGES = 4;
const DELEGATED_CHILD_PAGE_LIMIT = 120;
const CHAT_CREATE_TIMEOUT_MS = 60_000;

function isAbortError(error: unknown): boolean {
  return (
    typeof error === "object"
    && error !== null
    && "name" in error
    && error.name === "AbortError"
  );
}

function isHistoryReadRefusal(error: unknown): error is ApiError {
  return error instanceof ApiError && [401, 403, 404, 503].includes(error.status);
}

function isStaleHistoryCursorError(error: unknown): error is ApiError {
  return error instanceof ApiError && error.status === 409;
}

function isPromptNotFoundError(error: unknown): error is ApiError {
  return error instanceof ApiError && error.status === 404 && error.message === "prompt_not_found";
}

function sameSourceOrigin(a: SourceOrigin | null, b: SourceOrigin | null): boolean {
  if (!a || !b) return false;
  return (
    a.session_key === b.session_key
    && a.store_identity === b.store_identity
    && a.incarnation === b.incarnation
    && a.generation === b.generation
  );
}

function sourceOriginReplaced(prev: SourceOrigin | null, next: SourceOrigin | null): boolean {
  return prev !== null && next !== null && !sameSourceOrigin(prev, next);
}

function normalizePromptIndexEntries(payload: SessionTurnIndexPayload): SessionPromptSummary[] {
  if (Array.isArray(payload.prompts) && payload.prompts.length > 0) {
    return payload.prompts;
  }
  if (!Array.isArray(payload.turns) || payload.turns.length === 0) return EMPTY_PROMPT_INDEX;
  return payload.turns.map((turn) => ({
    prompt_id: `turn:${turn.ordinal}`,
    turn_ordinal: turn.ordinal,
    prompt_ordinal: turn.ordinal,
    label: turn.label,
    created_at: turn.created_at,
    locator: "",
  }));
}

function mergeUniquePrompts(
  older: SessionPromptSummary[],
  existing: SessionPromptSummary[],
): SessionPromptSummary[] {
  if (older.length === 0) return existing;
  if (existing.length === 0) return older;
  const seen = new Set(existing.map((entry) => entry.prompt_id));
  const prefix = older.filter((entry) => !seen.has(entry.prompt_id));
  return prefix.length > 0 ? [...prefix, ...existing] : existing;
}

function mergeUniqueTurns(
  older: SessionTurnSummary[],
  existing: SessionTurnSummary[],
): SessionTurnSummary[] {
  if (older.length === 0) return existing;
  if (existing.length === 0) return older;
  const seen = new Set(existing.map((entry) => entry.ordinal));
  const prefix = older.filter((entry) => !seen.has(entry.ordinal));
  return prefix.length > 0 ? [...prefix, ...existing] : existing;
}

function dedupePrependMessages(older: UIMessage[], current: UIMessage[]): UIMessage[] {
  if (older.length === 0) return current;
  if (current.length === 0) return older;
  const existingIds = new Set(current.map((message) => message.id));
  const existingPromptIds = new Set(
    current
      .filter((message) => message.role === "user" && typeof message.promptId === "string" && message.promptId)
      .map((message) => message.promptId as string),
  );
  const filtered = older.filter((message) => {
    if (existingIds.has(message.id)) return false;
    if (message.role === "user" && message.promptId && existingPromptIds.has(message.promptId)) {
      return false;
    }
    return true;
  });
  return filtered.length > 0 ? [...filtered, ...current] : current;
}

function dedupeAppendMessages(current: UIMessage[], newer: UIMessage[]): UIMessage[] {
  if (newer.length === 0) return current;
  if (current.length === 0) return newer;
  const existingIds = new Set(current.map((message) => message.id));
  const existingPromptIds = new Set(
    current
      .filter((message) => message.role === "user" && typeof message.promptId === "string" && message.promptId)
      .map((message) => message.promptId as string),
  );
  const filtered = newer.filter((message) => {
    if (existingIds.has(message.id)) return false;
    if (message.role === "user" && message.promptId && existingPromptIds.has(message.promptId)) {
      return false;
    }
    return true;
  });
  return filtered.length > 0 ? [...current, ...filtered] : current;
}

export interface RevealPromptTarget {
  promptId: string;
  locator?: string | null;
  cursor?: string | null;
}

export type SessionHistoryContinuity = "initial" | "overlap" | "reset";

function mergePermissionProjection(
  current: WorkspacePermissionProjection | null,
  incoming: WorkspacePermissionProjection | null,
): WorkspacePermissionProjection | null {
  if (
    current
    && incoming
    && current.runtime_id === incoming.runtime_id
    && incoming.revision < current.revision
  ) return current;
  return incoming;
}

function persistedMessagesToUi(messages: UIMessage[]): UIMessage[] {
  return messages.map((m, idx) => ({
    ...m,
    id: m.id ?? `hist-${idx}`,
    createdAt: typeof m.createdAt === "number" ? m.createdAt : Date.now(),
  }));
}

function hydrateDelegatedChildren(
  messages: UIMessage[],
  children: DelegatedChildReference[],
  parentKey: string,
  rootSource: StopExpectation["source"] | null,
): { children: DelegatedChildReference[]; refreshRequired: boolean } {
  const options = {
    expectedRootKey: parentKey,
    expectedRoot: rootSource,
    mode: "hydration" as const,
  };
  const persisted = mergeDelegatedChildRows([], delegatedChildReferences(messages), options);
  const hydrated = mergeDelegatedChildRows(persisted.messages, children, options);
  return {
    children: delegatedChildReferences(hydrated.messages),
    refreshRequired: persisted.refreshRequired || hydrated.refreshRequired,
  };
}

function sameSemanticMessage(a: UIMessage, b: UIMessage): boolean {
  return (
    a.role === b.role
    && (a.kind ?? "") === (b.kind ?? "")
    && a.content === b.content
    && (!a.turnId || !b.turnId || a.turnId === b.turnId)
  );
}

function longestSemanticOverlap(previous: UIMessage[], latest: UIMessage[]): number {
  const maxOverlap = Math.min(previous.length, latest.length);
  for (let overlap = maxOverlap; overlap > 0; overlap -= 1) {
    const previousStart = previous.length - overlap;
    let matches = true;
    for (let index = 0; index < overlap; index += 1) {
      if (!sameSemanticMessage(previous[previousStart + index], latest[index])) {
        matches = false;
        break;
      }
    }
    if (matches) return overlap;
  }
  return 0;
}

function mergeLatestHistory(
  previous: UIMessage[],
  latest: UIMessage[],
  initial: boolean,
): {
  continuity: SessionHistoryContinuity;
  messages: UIMessage[];
  retainedPrefixLength: number;
} {
  if (initial) {
    return {
      continuity: "initial",
      messages: latest,
      retainedPrefixLength: 0,
    };
  }
  const overlapLength = longestSemanticOverlap(previous, latest);
  if (overlapLength === 0) {
    return {
      continuity: "reset",
      messages: latest,
      retainedPrefixLength: 0,
    };
  }
  const retainedPrefixLength = previous.length - overlapLength;
  return {
    continuity: "overlap",
    messages: [...previous.slice(0, retainedPrefixLength), ...latest],
    retainedPrefixLength,
  };
}

/**
 * Trim a bridged (gap pages + latest page) list so it starts inside the
 * previous window, anchored on the previous window's last row. Returns null
 * when the previous tail cannot be located, so callers fall back to a reset.
 */
function alignBridgedHistory(previous: UIMessage[], bridged: UIMessage[]): UIMessage[] | null {
  if (previous.length === 0 || bridged.length === 0) return null;
  const last = previous[previous.length - 1];
  for (let end = bridged.length - 1; end >= 0; end -= 1) {
    if (!sameSemanticMessage(last, bridged[end])) continue;
    const span = Math.min(previous.length, end + 1);
    let matches = true;
    for (let offset = 1; offset < span; offset += 1) {
      if (!sameSemanticMessage(previous[previous.length - 1 - offset], bridged[end - offset])) {
        matches = false;
        break;
      }
    }
    if (matches) return bridged.slice(end + 1 - span);
  }
  return null;
}

/**
 * Read older pages behind a refreshed latest page until it reconnects to the
 * previously loaded window. Returns the aligned list, or null when the gap is
 * too large, unreadable, or the previous tail is no longer part of history.
 * Abort errors propagate so the caller's cancellation path stays in charge.
 */
async function bridgeHistoryGap(
  getToken: () => string,
  key: string,
  previous: UIMessage[],
  latest: UIMessage[],
  beforeCursor: string,
  signal: AbortSignal,
): Promise<UIMessage[] | null> {
  let bridged = latest;
  let cursor: string | null = beforeCursor;
  const seenCursors = new Set<string>();
  for (let page = 0; page < MAX_HISTORY_GAP_PAGES && cursor && !seenCursors.has(cursor); page += 1) {
    seenCursors.add(cursor);
    let body: Awaited<ReturnType<typeof fetchWebuiThread>>;
    try {
      body = await fetchWebuiThread(getToken(), key, {
        limit: OLDER_HISTORY_PAGE_LIMIT,
        direction: "before",
        before: cursor,
        signal,
      });
    } catch (error) {
      if (signal.aborted || isAbortError(error)) throw error;
      return null;
    }
    if (!body?.messages?.length) return null;
    const older = persistedMessagesToUi(body.messages)
      .filter((message) => message.kind !== "delegated_child");
    bridged = dedupePrependMessages(older, bridged);
    const aligned = alignBridgedHistory(previous, bridged);
    if (aligned) return aligned;
    if (body.page?.has_more_before !== true) return null;
    cursor = body.page.before_cursor ?? null;
  }
  return null;
}

function hasPendingToolCallsFromThread(
  body: Awaited<ReturnType<typeof fetchWebuiThread>>,
  messages: UIMessage[],
): boolean {
  if (typeof body?.has_pending_tool_calls === "boolean") {
    return body.has_pending_tool_calls;
  }
  return hasPendingAgentActivity(messages);
}

function completedTurnIdsFromThread(
  body: Awaited<ReturnType<typeof fetchWebuiThread>>,
): string[] {
  if (!Array.isArray(body?.completed_turn_ids)) return [];
  return Array.from(new Set(
    body.completed_turn_ids.filter(
      (turnId): turnId is string => typeof turnId === "string" && turnId.length > 0,
    ),
  ));
}

async function fetchAllDelegatedChildren(
  getToken: () => string,
  key: string,
  signal: AbortSignal,
): Promise<{
  children: DelegatedChildReference[];
  stopTarget: StopExpectation | null;
  stopTargetSnapshotAvailable: boolean;
  incomplete: boolean;
}> {
  const children: DelegatedChildReference[] = [];
  const seenCursors = new Set<string>();
  let before: string | null = null;
  let stopTarget: StopExpectation | null = null;
  let stopTargetSnapshotAvailable = false;
  let incomplete = false;
  do {
    const page = await fetchDelegatedChildren(getToken(), key, {
      limit: DELEGATED_CHILD_PAGE_LIMIT,
      before,
      signal,
    });
    if (!page) return { children, stopTarget, stopTargetSnapshotAvailable, incomplete };
    if (page.parentSessionKey && page.parentSessionKey !== key) {
      return {
        children: [],
        stopTarget: null,
        stopTargetSnapshotAvailable: "stop_target" in page,
        incomplete: true,
      };
    }
    if (before === null) {
      stopTargetSnapshotAvailable = "stop_target" in page;
      stopTarget = parseStopExpectation(page.stop_target);
    }
    children.push(...(Array.isArray(page.children) ? page.children : []));
    if (page.page?.has_more_before !== true) break;
    const next = page.page.before_cursor;
    if (!next || seenCursors.has(next)) {
      incomplete = true;
      break;
    }
    seenCursors.add(next);
    before = next;
  } while (!signal.aborted);
  return { children, stopTarget, stopTargetSnapshotAvailable, incomplete };
}

/** Sidebar state: fetches the full session list and exposes create / delete actions. */
export function useSessions(): {
  sessions: ChatSummary[];
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
  createChat: (
    workspaceScope?: WorkspaceScopePayload | null,
    modelPreset?: string | null,
    harness?: ChatHarness,
    reasoningEffort?: string | null,
  ) => Promise<string>;
  forkChat: (sourceChatId: string, beforeUserIndex: number, title?: string) => Promise<string>;
  deleteChat: (
    key: string,
    options?: { deleteAutomations?: boolean },
  ) => Promise<SessionDeleteResult>;
  getSessionAutomations: (key: string) => Promise<SessionAutomationJob[]>;
} {
  const { client, token } = useClient();
  const [sessions, setSessions] = useState<ChatSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const tokenRef = useRef(token);
  const optimisticKeysRef = useRef<Set<string>>(new Set());
  const refreshPendingRef = useRef(false);
  const refreshInFlightRef = useRef<Promise<void> | null>(null);
  tokenRef.current = token;

  const refresh = useCallback((): Promise<void> => {
    refreshPendingRef.current = true;
    if (refreshInFlightRef.current) return refreshInFlightRef.current;
    const request = (async () => {
      setLoading(true);
      try {
        while (refreshPendingRef.current) {
          refreshPendingRef.current = false;
          try {
            const rows = await listSessions(tokenRef.current);
            const serverKeys = new Set(rows.map((row) => row.key));
            setSessions((prev) => [
              ...rows,
              ...prev.filter(
                (session) =>
                  optimisticKeysRef.current.has(session.key)
                  && !serverKeys.has(session.key),
              ),
            ]);
            for (const key of Array.from(optimisticKeysRef.current)) {
              if (serverKeys.has(key)) optimisticKeysRef.current.delete(key);
            }
            setError(null);
          } catch (e) {
            const msg =
              e instanceof ApiError ? `HTTP ${e.status}` : (e as Error).message;
            setError(msg);
          }
        }
      } finally {
        refreshInFlightRef.current = null;
        setLoading(false);
      }
    })();
    refreshInFlightRef.current = request;
    return request;
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    let disposed = false;
    let refreshQueued = false;
    const queueRefresh = () => {
      if (refreshQueued) return;
      refreshQueued = true;
      queueMicrotask(() => {
        refreshQueued = false;
        if (!disposed) void refresh();
      });
    };
    const unsubscribeUpdate = client.onSessionUpdate(queueRefresh);
    // Home can dispatch a chat before this client subscribes to its thread.
    const unsubscribeWork = client.onProjectsInvalidated(({ reason }) => {
      if (reason === "work") queueRefresh();
    });
    let sawDisconnect = client.status !== "open";
    const unsubscribeStatus = client.onStatus((status) => {
      if (status !== "open") {
        sawDisconnect = true;
        return;
      }
      if (sawDisconnect) {
        sawDisconnect = false;
        queueRefresh();
      }
    });
    const onResume = () => {
      if (document.visibilityState === "visible") queueRefresh();
    };
    document.addEventListener("visibilitychange", onResume);
    window.addEventListener("nanobot-native-resume", onResume);
    return () => {
      disposed = true;
      unsubscribeUpdate();
      unsubscribeWork();
      unsubscribeStatus();
      document.removeEventListener("visibilitychange", onResume);
      window.removeEventListener("nanobot-native-resume", onResume);
    };
  }, [client, refresh]);

  const createChat = useCallback(async (
    workspaceScope?: WorkspaceScopePayload | null,
    modelPreset?: string | null,
    harness?: ChatHarness,
    reasoningEffort?: string | null,
  ): Promise<string> => {
    const selection = modelPreset || reasoningEffort
      ? {
          ...(modelPreset ? { modelPreset } : {}),
          ...(reasoningEffort ? { reasoningEffort } : {}),
        }
      : undefined;
    const chatId = await (harness === "claude_sdk"
      ? client.newChat(CHAT_CREATE_TIMEOUT_MS, workspaceScope, harness, selection)
      : selection
        ? client.newChat(CHAT_CREATE_TIMEOUT_MS, workspaceScope, undefined, selection)
        : client.newChat(CHAT_CREATE_TIMEOUT_MS, workspaceScope));
    const key = `websocket:${chatId}`;
    optimisticKeysRef.current.add(key);
    // Optimistic insert; a subsequent refresh will replace it with the
    // authoritative row once the server persists the session.
    setSessions((prev) => [
      {
        key,
        channel: "websocket",
        chatId,
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        title: "",
        preview: "",
        modelPreset: modelPreset ?? null,
        ...(harness === "claude_sdk" ? { harnessBinding: client.getHarnessBinding(chatId) } : {}),
        workspaceScope: workspaceScope ?? null,
      },
      ...prev.filter((s) => s.key !== key),
    ]);
    return chatId;
  }, [client]);

  const forkChat = useCallback(async (
    sourceChatId: string,
    beforeUserIndex: number,
    title?: string,
  ): Promise<string> => {
    const chatId = await client.forkChat(
      sourceChatId,
      beforeUserIndex,
      title,
      CHAT_CREATE_TIMEOUT_MS,
    );
    const key = `websocket:${chatId}`;
    optimisticKeysRef.current.add(key);
    setSessions((prev) => [
      {
        key,
        channel: "websocket",
        chatId,
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        title: title ?? "",
        preview: "",
        workspaceScope: null,
      },
      ...prev.filter((s) => s.key !== key),
    ]);
    return chatId;
  }, [client]);

  const deleteChat = useCallback(
    async (key: string, options?: { deleteAutomations?: boolean }) => {
      const optimistic = optimisticKeysRef.current.has(key);
      const result = await apiDeleteSession(client, key, options);
      if (result.blocked_by_automations || (!result.deleted && !optimistic)) return result;
      clearCachedSessionPage(client, key);
      optimisticKeysRef.current.delete(key);
      setSessions((prev) => prev.filter((s) => s.key !== key));
      // The gateway may have restarted and forgotten an unpersisted chat's
      // draft scope, but removing that optimistic session is still a deletion.
      return result.deleted ? result : { ...result, deleted: true };
    },
    [client],
  );

  const getSessionAutomations = useCallback(async (key: string) => {
    const result = await fetchSessionAutomations(tokenRef.current, key);
    return result.jobs;
  }, []);

  return {
    sessions,
    loading,
    error,
    refresh,
    createChat,
    forkChat,
    deleteChat,
    getSessionAutomations,
  };
}

/** Lazy-load a session's on-disk messages the first time the UI displays it. */
export function useSessionHistory(key: string | null, includeDelegatedInventory = false): {
  messages: UIMessage[];
  loading: boolean;
  loadingOlder: boolean;
  loadingNewer: boolean;
  error: string | null;
  historyAccessDenied: boolean;
  /** Incarnation of the session whose history is loaded, when known. */
  sessionIncarnation: string | null;
  refresh: () => void;
  refreshLiveControls: () => void;
  separateControls: boolean;
  loadOlder: () => Promise<void>;
  loadNewer: () => Promise<void>;
  hasMoreBefore: boolean;
  hasMoreAfter: boolean;
  /** True when the rendered window includes the current committed tail. */
  isAtTail: boolean;
  /** True when live or refresh activity arrived while reading an older window. */
  tailActivityPending: boolean;
  /** Index coverage reported by the gateway ("indexed" | "tail_only" | null). */
  coverage: string | null;
  userMessageOffset: number;
  version: number;
  forkBoundaryMessageCount: number | null;
  /** ``true`` when the server reports that the turn is still in flight. */
  hasPendingToolCalls: boolean;
  /** Turn identities backed by explicit persisted completion events. */
  completedTurnIds: string[];
  /** Relationship between the latest canonical page and its predecessor. */
  continuity: SessionHistoryContinuity;
  /** Stable across overlapping latest pages; changes on initial load or reset. */
  lineage: number;
  /** Exact active turn when supplied by a current gateway. */
  activeTurnId: string | null;
  /** The matching root response explicitly supplied both live activity fields. */
  activitySnapshotAvailable: boolean;
  /** Live root-scoped snapshot used only for an explicitly requested Stop. */
  stopTarget: StopExpectation | null;
  /** True when an authenticated control snapshot supplied Stop, even when null. */
  stopTargetSnapshotAvailable: boolean;
  /** Root run identity from the matching thread snapshot; undefined means unsupported. */
  runState: RunState | null | undefined;
  /** Child activity is hydrated separately; it cannot delay root history or permissions. */
  delegatedChildren: DelegatedChildReference[];
  delegatedChildrenLoading: boolean;
  /** True when a bounded child-history page failed or conflicted. */
  delegatedChildrenError: boolean;
  /** Older child references for Session details only; not transcript rows or controls. */
  sessionChildInventory: DelegatedChildReference[];
  workspaceAccessRequest: FolderAccessRequest | null;
  workspaceAccessRequestLoading: boolean;
  workspaceAccessRequestError: boolean;
  markWorkspaceAccessRequestStale: () => void;
  updateWorkspaceAccessRequest: (request: FolderAccessRequest | null) => void;
  refreshWorkspaceAccessRequest: () => Promise<FolderAccessRequest | null>;
  workspacePermissions: WorkspacePermissionProjection | null;
  workspacePermissionsLoading: boolean;
  workspacePermissionsError: boolean;
  /** Authoritative active workspace scope reported by the thread controls snapshot. */
  workspaceScope: WorkspaceScopePayload | null;
  /** Detached next-turn folder while the active turn keeps its own scope. */
  nextWorkspaceScope: WorkspaceScopePayload | null;
  nextModelPreset: string | null;
  nextReasoningEffort: string | null;
  nextTurnRevision: number | null;
  markWorkspacePermissionsStale: () => void;
  updateWorkspacePermissions: (permissions: WorkspacePermissionProjection | null) => void;
  refreshWorkspacePermissions: () => Promise<WorkspacePermissionProjection | null>;
  /** Bounded turn summaries, newest page last; loaded on demand. */
  turnIndex: SessionTurnSummary[];
  /** Bounded visible user prompt summaries, newest page last; loaded on demand. */
  promptIndex: SessionPromptSummary[];
  totalTurnCount: number;
  totalPromptCount: number;
  promptIndexHasMoreBefore: boolean;
  loadingPromptIndex: boolean;
  loadTurnIndex: () => Promise<SessionTurnSummary[]>;
  loadMorePromptIndex: () => Promise<SessionPromptSummary[]>;
  /** Reveal an exact prompt by locator or id without wiping the current window on failure. */
  revealPrompt: (target: RevealPromptTarget) => Promise<boolean>;
  pendingReveal: PendingPromptReveal | null;
  clearPendingReveal: (requestId?: number) => void;
  /** Return cleanly from an older window to the current committed tail. */
  goToLatest: () => Promise<boolean>;
  /** Replace the window with the page ending at this turn cursor (legacy compatibility). */
  loadTurnAt: (cursor: string) => Promise<void>;
} {
  const { client, getToken } = useClient();
  const loadingOlderRef = useRef(false);
  const loadingNewerRef = useRef(false);
  const loadingPromptIndexRef = useRef(false);
  const olderRequestAbortRef = useRef<AbortController | null>(null);
  const newerRequestAbortRef = useRef<AbortController | null>(null);
  const revealRequestAbortRef = useRef<AbortController | null>(null);
  const turnIndexRequestAbortRef = useRef<AbortController | null>(null);
  const revealRequestIdRef = useRef(0);
  const activeKeyRef = useRef<string | null>(key);
  activeKeyRef.current = key;
  const historyVersionRef = useRef(0);
  const accessRequestReadVersionRef = useRef(0);
  const permissionReadVersionRef = useRef(0);
  const controlsReadVersionRef = useRef(0);
  // Tracks a newly opened chat whose initial thread fetch returned 404 before
  // its first message persisted the canonical session, so live controls and
  // permissions hydrate as soon as the session materializes.
  const awaitingMaterializationKeyRef = useRef<string | null>(null);
  const materializedDuringFetchRef = useRef<{ key: string; controlsVersion: number } | null>(null);
  const liveControlsInFlightRef = useRef<{ key: string; version: number } | null>(null);
  const [refreshSeq, setRefreshSeq] = useState(0);
  const [deferredInventory, setDeferredInventory] = useState<{
    client: typeof client;
    key: string;
    lineage: number;
    source: SourceOrigin | null;
    children: DelegatedChildReference[];
  } | null>(null);
  const [turnIndex, setTurnIndex] = useState<SessionTurnSummary[]>([]);
  const [promptIndex, setPromptIndex] = useState<SessionPromptSummary[]>([]);
  const [promptIndexBeforeCursor, setPromptIndexBeforeCursor] = useState<string | null>(null);
  const [promptIndexHasMoreBefore, setPromptIndexHasMoreBefore] = useState(false);
  const [loadingPromptIndex, setLoadingPromptIndex] = useState(false);
  const [totalTurnCount, setTotalTurnCount] = useState(0);
  const [totalPromptCount, setTotalPromptCount] = useState(0);
  const [pendingReveal, setPendingReveal] = useState<PendingPromptReveal | null>(null);
  const refresh = useCallback(() => {
    setRefreshSeq((value) => value + 1);
  }, []);
  const [state, setState] = useState<{
    client: typeof client;
    key: string | null;
    messages: UIMessage[];
    loading: boolean;
    loadingOlder: boolean;
    loadingNewer: boolean;
    error: string | null;
    historyAccessDenied?: boolean;
    separateControls?: boolean;
    hasPendingToolCalls: boolean;
    completedTurnIds: string[];
    forkBoundaryMessageCount: number | null;
    beforeCursor: string | null;
    afterCursor: string | null;
    hasMoreBefore: boolean;
    hasMoreAfter: boolean;
    tailActivityPending: boolean;
    coverage: string | null;
    sourceOrigin: SourceOrigin | null;
    userMessageOffset: number;
    version: number;
    continuity: SessionHistoryContinuity;
    lineage: number;
    activeTurnId: string | null;
    activitySnapshotAvailable: boolean;
    stopTarget: StopExpectation | null;
    stopTargetSnapshotAvailable: boolean;
    runState: RunState | null | undefined;
    delegatedChildren: DelegatedChildReference[];
    delegatedChildrenLoading: boolean;
    delegatedChildrenError: boolean;
    latestPageOmitsChildInventory?: boolean;
    workspaceAccessRequest: FolderAccessRequest | null;
    workspaceAccessRequestLoading: boolean;
    workspaceAccessRequestError: boolean;
    workspacePermissions: WorkspacePermissionProjection | null;
    workspacePermissionsLoading: boolean;
    workspacePermissionsError: boolean;
    workspaceScope?: WorkspaceScopePayload | null;
    nextWorkspaceScope?: WorkspaceScopePayload | null;
    nextModelPreset?: string | null;
    nextReasoningEffort?: string | null;
    nextTurnRevision?: number | null;
  }>({
    client,
    key: null,
    messages: [],
    loading: false,
    loadingOlder: false,
    loadingNewer: false,
    error: null,
    hasPendingToolCalls: false,
    completedTurnIds: [],
    forkBoundaryMessageCount: null,
    beforeCursor: null,
    afterCursor: null,
    hasMoreBefore: false,
    hasMoreAfter: false,
    tailActivityPending: false,
    coverage: null,
    sourceOrigin: null,
    userMessageOffset: 0,
    version: 0,
    continuity: "initial",
    lineage: 0,
    activeTurnId: null,
    activitySnapshotAvailable: false,
    stopTarget: null,
    stopTargetSnapshotAvailable: false,
    runState: undefined,
    delegatedChildren: [],
    delegatedChildrenLoading: false,
    delegatedChildrenError: false,
    workspaceAccessRequest: null,
    workspaceAccessRequestLoading: false,
    workspaceAccessRequestError: false,
    workspacePermissions: null,
    workspacePermissionsLoading: false,
    workspacePermissionsError: false,
  });
  const stateRef = useRef(state);
  stateRef.current = state;

  const inventoryMatchesWindow = deferredInventory?.client === client
    && deferredInventory.key === key
    && deferredInventory.lineage === state.lineage
    && (deferredInventory.source === state.sourceOrigin
      || sameSourceOrigin(deferredInventory.source, state.sourceOrigin));
  const canReadDeferredInventory = includeDelegatedInventory && !inventoryMatchesWindow
    && state.client === client && state.key === key && state.lineage > 0
    && !state.loading && !state.delegatedChildrenLoading && !state.historyAccessDenied && !state.error
    && state.delegatedChildren.length === 0
    && (state.latestPageOmitsChildInventory || state.hasMoreAfter) === true;
  useEffect(() => {
    if (!key || !canReadDeferredInventory) return;
    const controller = new AbortController();
    const { lineage, sourceOrigin: source } = state;
    // A latest page with no child rows normally skips the expensive child scan.
    // Session details can ask for it without reloading history, adding or
    // moving inline rows, or replacing a newer live control snapshot.
    const settle = (children: DelegatedChildReference[]) => {
      const current = stateRef.current;
      if (controller.signal.aborted || current.client !== client || current.key !== key
        || current.lineage !== lineage || current.historyAccessDenied
        || sourceOriginReplaced(source, current.sourceOrigin)) return;
      setDeferredInventory({ client, key, lineage, source, children });
    };
    void fetchAllDelegatedChildren(getToken, key, controller.signal).then((page) => {
      const hydrated = hydrateDelegatedChildren([], page.children, key, source);
      settle(page.incomplete || hydrated.refreshRequired ? EMPTY_CHILD_INVENTORY : hydrated.children);
    }).catch(() => settle(EMPTY_CHILD_INVENTORY));
    return () => controller.abort();
  }, [canReadDeferredInventory, client, getToken, key, state.lineage, state.sourceOrigin]);

  const readLiveControls = useCallback(async (requestedKey: string, signal?: AbortSignal) => {
    const controlsVersion = ++controlsReadVersionRef.current;
    const requestVersion = ++accessRequestReadVersionRef.current;
    const permissionVersion = ++permissionReadVersionRef.current;
    if (awaitingMaterializationKeyRef.current === requestedKey) {
      awaitingMaterializationKeyRef.current = null;
    }
    liveControlsInFlightRef.current = { key: requestedKey, version: controlsVersion };
    const current = () => !signal?.aborted && controlsVersion === controlsReadVersionRef.current;
    try {
      const body = await fetchWebuiThreadControls(getToken(), requestedKey, signal);
      if (!current()) return;
      const permissions = normalizeWorkspacePermissionProjection(body.workspace_permissions);
      const stopTarget = parseStopExpectation(body.stop_target);
      const runState = parseRunState(body.run_state);
      setState((prev) => prev.key === requestedKey && !prev.historyAccessDenied && current()
        ? {
          ...prev,
          ...(body.view === "controls" ? { separateControls: true } : {}),
          stopTarget,
          stopTargetSnapshotAvailable: stopTarget !== null || body.stop_target === null,
          ...(runState !== undefined ? { runState: mergeRunStateSnapshot(prev.runState, runState) } : {}),
          ...(body.workspace_scope !== undefined
            ? { workspaceScope: body.workspace_scope }
            : {}),
          ...(body.next_workspace_scope !== undefined
            ? { nextWorkspaceScope: body.next_workspace_scope }
            : {}),
          ...(body.next_model_preset !== undefined
            ? { nextModelPreset: body.next_model_preset }
            : {}),
          ...(body.next_reasoning_effort !== undefined
            ? { nextReasoningEffort: body.next_reasoning_effort }
            : {}),
          ...(body.next_turn_revision !== undefined
            ? { nextTurnRevision: body.next_turn_revision }
            : {}),
          ...(requestVersion === accessRequestReadVersionRef.current ? {
            workspaceAccessRequest: body.workspace_access_request === undefined
              ? prev.workspaceAccessRequest
              : body.workspace_access_request,
            workspaceAccessRequestLoading: false,
            workspaceAccessRequestError: body.workspace_access_request === undefined,
          } : {}),
          ...(permissionVersion === permissionReadVersionRef.current ? {
            workspacePermissions: permissions
              ? mergePermissionProjection(prev.workspacePermissions, permissions)
              : prev.workspacePermissions,
            workspacePermissionsLoading: false,
            workspacePermissionsError: permissions === null,
          } : {}),
        }
        : prev);
    } catch {
      if (!current()) return;
      setState((prev) => prev.key === requestedKey && !prev.historyAccessDenied && current()
        ? {
          ...prev,
          stopTarget: null,
          stopTargetSnapshotAvailable: false,
          ...(requestVersion === accessRequestReadVersionRef.current ? {
            workspaceAccessRequestLoading: false,
            workspaceAccessRequestError: true,
          } : {}),
          ...(permissionVersion === permissionReadVersionRef.current ? {
            workspacePermissionsLoading: false,
            workspacePermissionsError: true,
          } : {}),
        }
        : prev);
    } finally {
      if (liveControlsInFlightRef.current?.version === controlsVersion) {
        liveControlsInFlightRef.current = null;
      }
    }
  }, [getToken]);

  const refreshLiveControls = useCallback(() => {
    if (key) void readLiveControls(key);
  }, [key, readLiveControls]);

  const denyHistoryRead = useCallback((requestedKey: string, error: string | null) => {
    if (awaitingMaterializationKeyRef.current === requestedKey) {
      awaitingMaterializationKeyRef.current = null;
    }
    if (materializedDuringFetchRef.current?.key === requestedKey) {
      materializedDuringFetchRef.current = null;
    }
    clearCachedSessionPage(client, requestedKey);
    olderRequestAbortRef.current?.abort();
    olderRequestAbortRef.current = null;
    loadingOlderRef.current = false;
    newerRequestAbortRef.current?.abort();
    newerRequestAbortRef.current = null;
    loadingNewerRef.current = false;
    revealRequestAbortRef.current?.abort();
    revealRequestAbortRef.current = null;
    revealRequestIdRef.current += 1;
    turnIndexRequestAbortRef.current?.abort();
    turnIndexRequestAbortRef.current = null;
    loadingPromptIndexRef.current = false;
    const version = ++historyVersionRef.current;
    setTurnIndex(EMPTY_TURN_INDEX);
    setPromptIndex(EMPTY_PROMPT_INDEX);
    setPromptIndexBeforeCursor(null);
    setPromptIndexHasMoreBefore(false);
    setLoadingPromptIndex(false);
    setTotalTurnCount(0);
    setTotalPromptCount(0);
    setPendingReveal(null);
    setState((prev) => prev.client === client && prev.key === requestedKey
      ? {
          ...prev,
          messages: EMPTY_MESSAGES,
          loading: false,
          loadingOlder: false,
          loadingNewer: false,
          error,
          historyAccessDenied: true,
          hasPendingToolCalls: false,
          completedTurnIds: [],
          forkBoundaryMessageCount: null,
          beforeCursor: null,
          afterCursor: null,
          hasMoreBefore: false,
          hasMoreAfter: false,
          tailActivityPending: false,
          coverage: null,
          sourceOrigin: null,
          userMessageOffset: 0,
          version,
          continuity: "reset",
          lineage: version,
          activeTurnId: null,
          activitySnapshotAvailable: false,
          stopTarget: null,
          stopTargetSnapshotAvailable: false,
          runState: undefined,
          delegatedChildren: [],
          delegatedChildrenLoading: false,
          delegatedChildrenError: false,
          workspaceAccessRequest: null,
          workspaceAccessRequestLoading: false,
          workspaceAccessRequestError: true,
          workspacePermissions: null,
          workspacePermissionsLoading: false,
          workspacePermissionsError: true,
          nextWorkspaceScope: null,
          nextModelPreset: null,
          nextReasoningEffort: null,
          nextTurnRevision: null,
        }
      : prev);
  }, [client]);

  useEffect(() => () => {
    olderRequestAbortRef.current?.abort();
    olderRequestAbortRef.current = null;
    loadingOlderRef.current = false;
    newerRequestAbortRef.current?.abort();
    newerRequestAbortRef.current = null;
    loadingNewerRef.current = false;
    revealRequestAbortRef.current?.abort();
    revealRequestAbortRef.current = null;
    turnIndexRequestAbortRef.current?.abort();
    turnIndexRequestAbortRef.current = null;
    loadingPromptIndexRef.current = false;
  }, []);

  const prevEffectKeyRef = useRef<string | null>(null);
  const prevEffectClientRef = useRef<typeof client>(client);

  useEffect(() => {
    const controlsReadVersion = ++controlsReadVersionRef.current;
    const keyChanged = prevEffectKeyRef.current !== key || prevEffectClientRef.current !== client;
    prevEffectKeyRef.current = key;
    prevEffectClientRef.current = client;
    if (keyChanged) {
      awaitingMaterializationKeyRef.current = null;
      materializedDuringFetchRef.current = null;
    }
    if (!key) {
      olderRequestAbortRef.current?.abort();
      olderRequestAbortRef.current = null;
      loadingOlderRef.current = false;
      newerRequestAbortRef.current?.abort();
      newerRequestAbortRef.current = null;
      loadingNewerRef.current = false;
      revealRequestAbortRef.current?.abort();
      revealRequestAbortRef.current = null;
      revealRequestIdRef.current += 1;
      turnIndexRequestAbortRef.current?.abort();
      turnIndexRequestAbortRef.current = null;
      loadingPromptIndexRef.current = false;
      setTurnIndex(EMPTY_TURN_INDEX);
      setPromptIndex(EMPTY_PROMPT_INDEX);
      setPromptIndexBeforeCursor(null);
      setPromptIndexHasMoreBefore(false);
      setLoadingPromptIndex(false);
      setTotalTurnCount(0);
      setTotalPromptCount(0);
      setPendingReveal(null);
      setState({
        client,
        key: null,
        messages: [],
        loading: false,
        loadingOlder: false,
        loadingNewer: false,
        error: null,
        hasPendingToolCalls: false,
        completedTurnIds: [],
        forkBoundaryMessageCount: null,
        beforeCursor: null,
        afterCursor: null,
        hasMoreBefore: false,
        hasMoreAfter: false,
        tailActivityPending: false,
        coverage: null,
        sourceOrigin: null,
        userMessageOffset: 0,
        version: 0,
        continuity: "initial",
        lineage: 0,
        activeTurnId: null,
        activitySnapshotAvailable: false,
        stopTarget: null,
        stopTargetSnapshotAvailable: false,
        runState: undefined,
        delegatedChildren: [],
        delegatedChildrenLoading: false,
        delegatedChildrenError: false,
        workspaceAccessRequest: null,
        workspaceAccessRequestLoading: false,
        workspaceAccessRequestError: false,
        workspacePermissions: null,
        workspacePermissionsLoading: false,
        workspacePermissionsError: false,
        nextWorkspaceScope: null,
        nextModelPreset: null,
        nextReasoningEffort: null,
        nextTurnRevision: null,
      });
      return;
    }
    let cancelled = false;
    const controller = new AbortController();
    const accessRequestReadVersion = ++accessRequestReadVersionRef.current;
    const permissionReadVersion = ++permissionReadVersionRef.current;
    const detachedOlderWindow = (
      !keyChanged
      && stateRef.current.client === client
      && stateRef.current.key === key
      && stateRef.current.hasMoreAfter
    );
    if (keyChanged) {
      olderRequestAbortRef.current?.abort();
      olderRequestAbortRef.current = null;
      loadingOlderRef.current = false;
      newerRequestAbortRef.current?.abort();
      newerRequestAbortRef.current = null;
      loadingNewerRef.current = false;
      revealRequestAbortRef.current?.abort();
      revealRequestAbortRef.current = null;
      revealRequestIdRef.current += 1;
      turnIndexRequestAbortRef.current?.abort();
      turnIndexRequestAbortRef.current = null;
      loadingPromptIndexRef.current = false;
      setTurnIndex((current) => (current.length === 0 ? current : EMPTY_TURN_INDEX));
      setPromptIndex((current) => (current.length === 0 ? current : EMPTY_PROMPT_INDEX));
      setPromptIndexBeforeCursor(null);
      setPromptIndexHasMoreBefore(false);
      setLoadingPromptIndex(false);
      setTotalTurnCount(0);
      setTotalPromptCount(0);
      setPendingReveal(null);
      setState((prev) => ({
        ...prev,
        nextWorkspaceScope: null,
        nextModelPreset: null,
        nextReasoningEffort: null,
        nextTurnRevision: null,
      }));
    } else if (!detachedOlderWindow) {
      olderRequestAbortRef.current?.abort();
      olderRequestAbortRef.current = null;
      loadingOlderRef.current = false;
    }
    // Paint the previously loaded window immediately on a revisit. The network
    // refresh below still runs and replaces it, so this only removes the blank
    // wait; it never decides what the UI believes after the fetch settles.
    const cachedPage = readCachedSessionPage(client, key);
    if (cachedPage && keyChanged) {
      historyVersionRef.current += 1;
      if (typeof cachedPage.totalTurnCount === "number") {
        setTotalTurnCount(cachedPage.totalTurnCount);
      }
      if (typeof cachedPage.totalPromptCount === "number") {
        setTotalPromptCount(cachedPage.totalPromptCount);
      }
      if (cachedPage.turnIndex && cachedPage.turnIndex.length > 0) {
        setTurnIndex(cachedPage.turnIndex);
      }
      if (cachedPage.promptIndex && cachedPage.promptIndex.length > 0) {
        setPromptIndex(cachedPage.promptIndex);
        setPromptIndexBeforeCursor(cachedPage.promptIndexBeforeCursor ?? null);
        setPromptIndexHasMoreBefore(cachedPage.promptIndexHasMoreBefore === true);
      }
      setState((prev) => prev.client === client && prev.key === key
        ? { ...prev, messages: cachedPage.messages, loading: false }
        : {
            client,
            key,
            messages: cachedPage.messages,
            loading: false,
            loadingOlder: false,
            loadingNewer: false,
            error: null,
            hasPendingToolCalls: false,
            completedTurnIds: cachedPage.completedTurnIds,
            forkBoundaryMessageCount: cachedPage.forkBoundaryMessageCount,
            beforeCursor: cachedPage.beforeCursor,
            afterCursor: cachedPage.afterCursor ?? null,
            hasMoreBefore: cachedPage.hasMoreBefore,
            hasMoreAfter: cachedPage.hasMoreAfter === true,
            tailActivityPending: false,
            coverage: null,
            sourceOrigin: null,
            userMessageOffset: cachedPage.userMessageOffset,
            version: cachedPage.version,
            continuity: "initial",
            // Seed lineage at 0 (not the cached version) so the refresh below
            // is still treated as the initial page for this mount. The cached
            // window is a display stand-in only; treating it as an already
            // merged lineage would make the refresh discard the prefix.
            lineage: 0,
            activeTurnId: null,
            activitySnapshotAvailable: false,
            stopTarget: null,
            stopTargetSnapshotAvailable: false,
            runState: undefined,
            delegatedChildren: [],
            delegatedChildrenLoading: false,
            delegatedChildrenError: false,
            workspaceAccessRequest: null,
            workspaceAccessRequestLoading: true,
            workspaceAccessRequestError: false,
            workspacePermissions: null,
            workspacePermissionsLoading: true,
            workspacePermissionsError: false,
            workspaceScope: null,
            nextWorkspaceScope: null,
            nextModelPreset: null,
            nextReasoningEffort: null,
            nextTurnRevision: null,
          });
    }
    // Mark the new key as loading immediately so callers never see stale
    // messages from the previous session during the render right after a switch.
    // When reading an older window on the same key, keep the window mounted
    // while checking live status and lifetime continuity in the background.
    if (!detachedOlderWindow) {
      setState((prev) => prev.client === client && prev.key === key
        ? {
            ...prev,
            loading: true,
            loadingOlder: false,
            loadingNewer: false,
            error: null,
            activitySnapshotAvailable: false,
            delegatedChildrenLoading: true,
            workspaceAccessRequestLoading: true,
            workspaceAccessRequestError: false,
            // A history refresh does not invalidate confirmed controls for
            // this chat. Preserve explicit permission checks and failures.
            workspacePermissionsLoading: prev.workspacePermissionsLoading
              || !prev.workspacePermissions || prev.workspacePermissionsError,
          }
        : {
            client,
            key,
            messages: [],
            loading: true,
            loadingOlder: false,
            loadingNewer: false,
            error: null,
            hasPendingToolCalls: false,
            completedTurnIds: [],
            forkBoundaryMessageCount: null,
            beforeCursor: null,
            afterCursor: null,
            hasMoreBefore: false,
            hasMoreAfter: false,
            tailActivityPending: false,
            coverage: null,
            sourceOrigin: null,
            userMessageOffset: 0,
            version: 0,
            continuity: "initial",
            lineage: 0,
            activeTurnId: null,
            activitySnapshotAvailable: false,
            stopTarget: null,
            stopTargetSnapshotAvailable: false,
            runState: undefined,
            delegatedChildren: [],
            delegatedChildrenLoading: true,
            delegatedChildrenError: false,
            workspaceAccessRequest: null,
            workspaceAccessRequestLoading: true,
            workspaceAccessRequestError: false,
            workspacePermissions: null,
            workspacePermissionsLoading: true,
            workspacePermissionsError: false,
            workspaceScope: null,
            nextWorkspaceScope: null,
            nextModelPreset: null,
            nextReasoningEffort: null,
            nextTurnRevision: null,
          });
    }
    // On a known split-view chat, refresh controls alongside history. Never
    // reuse another chat's permission state or read controls for a new draft.
    const refreshControlsNow = !keyChanged && stateRef.current.separateControls
      && stateRef.current.workspacePermissions !== null && !stateRef.current.historyAccessDenied;
    if (refreshControlsNow) void readLiveControls(key, controller.signal);
    (async () => {
      try {
        const body = await fetchWebuiThread(getToken(), key, {
          limit: INITIAL_HISTORY_PAGE_LIMIT,
          direction: "latest",
          signal: controller.signal,
        });
        if (cancelled) return;
        const separateControls = body?.view === "history";
        if (body === null && cachedPage && cachedPage.messages.length > 0) {
          denyHistoryRead(key, null);
          return;
        }
        const persisted = persistedMessagesToUi(body?.messages ?? []);
        const hasChildRows = persisted.some((message) => message.kind === "delegated_child");
        let ui = persisted.filter((message) => message.kind !== "delegated_child");
        const userMessageOffset = Math.max(0, body?.page?.user_message_offset ?? 0);
        const incomingOrigin = parseSourceOrigin(body?.source);
        const completedTurnIds = completedTurnIdsFromThread(body);
        const permissionProjection = normalizeWorkspacePermissionProjection(body?.workspace_permissions);
        const threadStopTargetSnapshotAvailable = body !== null && "stop_target" in body;
        const threadStopTarget = parseStopExpectation(body?.stop_target);
        const threadRunState = parseRunState(body?.run_state);
        const threadIdentityMatches = body !== null
          && (body.sessionKey === undefined || body.sessionKey === key)
          && (body.source === undefined || body.source === null || body.source.session_key === key)
          && body.history_kind !== "summary"
          && body.parent_session_key === undefined
          && (body.root_key === undefined || body.root_key === key);
        const threadRunStateSnapshotAvailable = body !== null
          && threadIdentityMatches
          && "run_state" in body
          && threadRunState !== undefined;
        const hasPending = hasPendingToolCallsFromThread(body, ui);
        let forkBoundary = typeof body?.fork_boundary_message_count === "number"
          ? Math.max(0, Math.min(body.fork_boundary_message_count, ui.length))
          : null;
        const nextCoverage = typeof body?.page?.coverage === "string" ? body.page.coverage : null;

        // A long turn (many tool rows) can fill the whole latest page, leaving
        // no overlap with the window already shown. Read the gap behind it
        // instead of resetting, which would drop every older loaded row.
        const beforeBridge = stateRef.current;
        const latestBeforeCursor = body?.page?.before_cursor;
        if (
          body !== null
          && beforeBridge.client === client
          && beforeBridge.key === key
          && beforeBridge.lineage !== 0
          && !beforeBridge.hasMoreAfter
          && !beforeBridge.historyAccessDenied
          && beforeBridge.messages.length > 0
          && ui.length > 0
          && !sourceOriginReplaced(beforeBridge.sourceOrigin, incomingOrigin)
          && body.page?.has_more_before === true
          && typeof latestBeforeCursor === "string"
          && latestBeforeCursor.length > 0
          && longestSemanticOverlap(beforeBridge.messages, ui) === 0
        ) {
          const bridged = await bridgeHistoryGap(
            getToken,
            key,
            beforeBridge.messages,
            ui,
            latestBeforeCursor,
            controller.signal,
          );
          if (cancelled) return;
          if (bridged) {
            const gapCount = Math.max(0, bridged.length - ui.length);
            // The page-relative fork boundary shifts by the gap rows placed
            // in front of it; a zero boundary falls back to the retained one.
            forkBoundary = forkBoundary !== null && forkBoundary > 0 ? forkBoundary + gapCount : null;
            ui = bridged;
          }
        }

        if (typeof body?.page?.total_turn_count === "number") {
          setTotalTurnCount(body.page.total_turn_count);
        }
        if (typeof body?.page?.total_prompt_count === "number") {
          setTotalPromptCount(body.page.total_prompt_count);
        } else if (typeof body?.page?.total_turn_count === "number") {
          setTotalPromptCount((prev) => (prev > 0 ? prev : body.page?.total_turn_count ?? 0));
        }

        const currentBeforeCommit = stateRef.current;
        const lifetimeReplaced = (
          currentBeforeCommit.client === client
          && currentBeforeCommit.key === key
          && sourceOriginReplaced(currentBeforeCommit.sourceOrigin, incomingOrigin)
        );
        if (lifetimeReplaced) {
          // A replaced source needs a fresh attach, not the warm revisit path.
          const replacedKey = incomingOrigin?.session_key ?? key;
          const replacedChatId = replacedKey.startsWith("websocket:")
            ? replacedKey.slice("websocket:".length)
            : replacedKey;
          client.invalidateAttachment?.(replacedChatId);
        }
        if (lifetimeReplaced) {
          olderRequestAbortRef.current?.abort();
          olderRequestAbortRef.current = null;
          loadingOlderRef.current = false;
          newerRequestAbortRef.current?.abort();
          newerRequestAbortRef.current = null;
          loadingNewerRef.current = false;
          revealRequestAbortRef.current?.abort();
          revealRequestAbortRef.current = null;
          revealRequestIdRef.current += 1;
          turnIndexRequestAbortRef.current?.abort();
          turnIndexRequestAbortRef.current = null;
          loadingPromptIndexRef.current = false;
          setTurnIndex(EMPTY_TURN_INDEX);
          setPromptIndex(EMPTY_PROMPT_INDEX);
          setPromptIndexBeforeCursor(null);
          setPromptIndexHasMoreBefore(false);
          setLoadingPromptIndex(false);
          setPendingReveal(null);
        }

        const keepDetachedWindow = (
          !lifetimeReplaced
          && currentBeforeCommit.client === client
          && currentBeforeCommit.key === key
          && currentBeforeCommit.hasMoreAfter
        );
        if (!keepDetachedWindow) {
          historyVersionRef.current += 1;
        }
        const responseVersion = historyVersionRef.current;

        const materializedWhileFetching = body === null
          && materializedDuringFetchRef.current?.key === key
          && materializedDuringFetchRef.current.controlsVersion === controlsReadVersion;
        if (body !== null) {
          if (awaitingMaterializationKeyRef.current === key) {
            awaitingMaterializationKeyRef.current = null;
          }
          if (materializedDuringFetchRef.current?.key === key) {
            materializedDuringFetchRef.current = null;
          }
        } else if (materializedWhileFetching) {
          materializedDuringFetchRef.current = null;
          if (awaitingMaterializationKeyRef.current === key) {
            awaitingMaterializationKeyRef.current = null;
          }
        } else {
          awaitingMaterializationKeyRef.current = key;
        }

        setState((prev) => {
          const applyControls = !separateControls && !materializedWhileFetching && controlsReadVersion === controlsReadVersionRef.current;
          const applyRequest = !separateControls && !materializedWhileFetching && accessRequestReadVersion === accessRequestReadVersionRef.current;
          const applyPermissions = !separateControls && !materializedWhileFetching && permissionReadVersion === permissionReadVersionRef.current;
          const activitySnapshotAvailable = body !== null
            && threadIdentityMatches
            && (body.active_turn_id === null || typeof body.active_turn_id === "string")
            && typeof body.has_pending_tool_calls === "boolean";
          const nextActiveTurnId = typeof body?.active_turn_id === "string"
            ? body.active_turn_id
            : null;
          if (
            prev.client === client
            && prev.key === key
            && prev.hasMoreAfter
            && !sourceOriginReplaced(prev.sourceOrigin, incomingOrigin)
          ) {
            return {
              ...prev,
              loading: false,
              separateControls: separateControls || (!applyControls ? prev.separateControls : false),
              hasPendingToolCalls: hasPending,
              completedTurnIds,
              tailActivityPending: true,
              coverage: nextCoverage ?? prev.coverage,
              sourceOrigin: incomingOrigin ?? prev.sourceOrigin,
              activeTurnId: nextActiveTurnId,
              activitySnapshotAvailable,
              ...(threadRunStateSnapshotAvailable ? { runState: threadRunState } : {}),
              stopTarget: applyControls ? threadStopTarget : prev.stopTarget,
              stopTargetSnapshotAvailable: applyControls
                ? threadStopTargetSnapshotAvailable
                : prev.stopTargetSnapshotAvailable,
              workspaceAccessRequest: applyRequest
                ? body?.workspace_access_request ?? null
                : prev.workspaceAccessRequest,
              workspaceAccessRequestLoading: applyRequest
                ? false
                : prev.workspaceAccessRequestLoading,
              workspaceAccessRequestError: applyRequest
                ? false
                : prev.workspaceAccessRequestError,
              workspacePermissions: applyPermissions
                ? mergePermissionProjection(prev.workspacePermissions, permissionProjection)
                : prev.workspacePermissions,
              workspacePermissionsLoading: applyPermissions
                ? false
                : prev.workspacePermissionsLoading,
              workspacePermissionsError: applyPermissions
                ? false
                : prev.workspacePermissionsError,
              ...(body?.workspace_scope !== undefined && applyPermissions
                ? { workspaceScope: body.workspace_scope }
                : {}),
              ...(body?.next_workspace_scope !== undefined
                ? { nextWorkspaceScope: body.next_workspace_scope }
                : {}),
              ...(body?.next_model_preset !== undefined
                ? { nextModelPreset: body.next_model_preset }
                : {}),
              ...(body?.next_reasoning_effort !== undefined
                ? { nextReasoningEffort: body.next_reasoning_effort }
                : {}),
              ...(body?.next_turn_revision !== undefined
                ? { nextTurnRevision: body.next_turn_revision }
                : {}),
            };
          }
          const replaced = prev.key === key && sourceOriginReplaced(prev.sourceOrigin, incomingOrigin);
          const merged = prev.key === key && !replaced
            ? mergeLatestHistory(prev.messages, ui, prev.lineage === 0)
            : {
                continuity: (replaced ? "reset" : "initial") as SessionHistoryContinuity,
                messages: ui,
                retainedPrefixLength: 0,
              };
          const retainedPrefix = merged.retainedPrefixLength > 0;
          const retainedForkBoundary = (
            retainedPrefix
            && prev.forkBoundaryMessageCount !== null
            && prev.forkBoundaryMessageCount <= merged.retainedPrefixLength
          )
            ? prev.forkBoundaryMessageCount
            : null;
          return {
            client,
            key,
            messages: merged.messages,
            loading: false,
            loadingOlder: false,
            loadingNewer: false,
            error: null,
            historyAccessDenied: false,
            separateControls: separateControls || (!applyControls && prev.key === key ? prev.separateControls : false),
            hasPendingToolCalls: hasPending,
            completedTurnIds,
            forkBoundaryMessageCount: forkBoundary === null
              ? retainedForkBoundary
              : forkBoundary + merged.retainedPrefixLength,
            beforeCursor: retainedPrefix
              ? prev.beforeCursor
              : body?.page?.before_cursor ?? null,
            afterCursor: body?.page?.after_cursor ?? null,
            hasMoreBefore: retainedPrefix
              ? prev.hasMoreBefore
              : body?.page?.has_more_before === true,
            hasMoreAfter: body?.page?.has_more_after === true,
            tailActivityPending: false,
            coverage: nextCoverage,
            sourceOrigin: incomingOrigin,
            userMessageOffset: retainedPrefix
              ? prev.userMessageOffset
              : userMessageOffset,
            version: responseVersion,
            continuity: merged.continuity,
            lineage: merged.continuity === "overlap"
              ? prev.lineage
              : responseVersion,
            activeTurnId: nextActiveTurnId,
            activitySnapshotAvailable,
            runState: threadRunStateSnapshotAvailable
              ? mergeRunStateSnapshot(prev.runState, threadRunState)
              : !applyControls && prev.key === key
                ? prev.runState
                : undefined,
            stopTarget: !applyControls && prev.key === key ? prev.stopTarget : threadStopTarget,
            stopTargetSnapshotAvailable: !applyControls && prev.key === key
              ? prev.stopTargetSnapshotAvailable
              : threadStopTargetSnapshotAvailable,
            delegatedChildren: [],
            delegatedChildrenLoading: body !== null,
            delegatedChildrenError: false,
            latestPageOmitsChildInventory: !hasChildRows && body?.page?.has_more_before === true,
            workspaceAccessRequest: applyRequest
              ? body?.workspace_access_request ?? null
              : prev.workspaceAccessRequest,
            workspaceAccessRequestLoading: applyRequest
              ? false
              : prev.workspaceAccessRequestLoading,
            workspaceAccessRequestError: applyRequest
              ? false
              : prev.workspaceAccessRequestError,
            workspacePermissions: replaced && separateControls ? null : applyPermissions
              ? mergePermissionProjection(prev.key === key ? prev.workspacePermissions : null, permissionProjection)
              : prev.workspacePermissions,
            workspacePermissionsLoading: replaced && separateControls ? true : applyPermissions
              ? false
              : prev.workspacePermissionsLoading,
            workspacePermissionsError: applyPermissions
              ? false
              : prev.workspacePermissionsError,
            ...(body?.workspace_scope !== undefined && applyPermissions
              ? { workspaceScope: body.workspace_scope }
              : {}),
            ...(body?.next_workspace_scope !== undefined
              ? { nextWorkspaceScope: body.next_workspace_scope }
              : {}),
            ...(body?.next_model_preset !== undefined
              ? { nextModelPreset: body.next_model_preset }
              : {}),
            ...(body?.next_reasoning_effort !== undefined
              ? { nextReasoningEffort: body.next_reasoning_effort }
              : {}),
            ...(body?.next_turn_revision !== undefined
              ? { nextTurnRevision: body.next_turn_revision }
              : {}),
          };
        });
        if (body === null) {
          if (materializedWhileFetching) {
            void readLiveControls(key, controller.signal);
          }
          return;
        }
        // Do not await controls before making the saved window renderable.
        if (separateControls && (!refreshControlsNow || lifetimeReplaced)) {
          void readLiveControls(key, controller.signal);
        }

        // The route scans the session store. Normal history reads only
        // hydrate children when the latest page shows a child row.
        const childPages = hasChildRows
          ? await fetchAllDelegatedChildren(getToken, key, controller.signal)
            .catch(() => ({
              children: [],
              stopTarget: null,
              stopTargetSnapshotAvailable: false,
              incomplete: true,
            }))
          : {
            children: [],
            stopTarget: null,
            stopTargetSnapshotAvailable: false,
            incomplete: false,
          };
        if (cancelled) return;
        // Explicit null is a modern idle snapshot, not a request to fall back.
        const stopTarget = threadStopTargetSnapshotAvailable ? threadStopTarget : childPages.stopTarget;
        const rootSource = separateControls ? parseSourceOrigin(body.source) : stopTarget?.source ?? null;
        const hydrated = hydrateDelegatedChildren(persisted, childPages.children, key, rootSource);
        setState((prev) => prev.key === key && prev.version === responseVersion
          ? {
              ...prev,
              ...(!separateControls ? {
                stopTarget,
                stopTargetSnapshotAvailable: threadStopTargetSnapshotAvailable
                  || childPages.stopTargetSnapshotAvailable,
              } : {}),
              delegatedChildren: hydrated.children,
              delegatedChildrenLoading: false,
              delegatedChildrenError: childPages.incomplete || hydrated.refreshRequired,
            }
          : prev);
      } catch (e) {
        if (cancelled || isAbortError(e)) return;
        controller.abort();
        if (isHistoryReadRefusal(e)) {
          denyHistoryRead(key, e.status === 404 ? null : e.message);
        } else {
          // Transport failure does not invalidate this client's already
          // settled page. An explicit read refusal takes the path above.
          setState((prev) => prev.client === client && prev.key === key
            ? {
                ...prev,
                loading: false,
                loadingOlder: false,
                error: (e as Error).message,
                activitySnapshotAvailable: false,
                delegatedChildrenLoading: false,
                workspaceAccessRequestLoading: false,
                workspaceAccessRequestError: true,
                workspacePermissionsLoading: false,
                workspacePermissionsError: true,
              }
            : prev);
        }
      }
    })();
    return () => {
      cancelled = true;
      controller.abort();
      turnIndexRequestAbortRef.current?.abort();
    };
  }, [client, denyHistoryRead, getToken, key, readLiveControls, refreshSeq]);

  // A freshly created chat starts in memory until its first message persists
  // the canonical session. If the initial history read raced ahead and saw 404,
  // hydrate live controls and permissions as soon as the session materializes.
  useEffect(() => {
    if (!key || !key.startsWith("websocket:")) return;
    const chatId = key.slice("websocket:".length);
    if (!chatId || typeof client.onChat !== "function") return;
    return client.onChat(chatId, (event) => {
      if (
        event.event !== "message_admitted"
        && event.event !== "run_state"
        && event.event !== "stop_target"
        && event.event !== "user_message"
      ) {
        return;
      }
      const current = stateRef.current;
      if (current.client === client && current.key === key) {
        if (current.historyAccessDenied || current.workspacePermissions !== null) return;
      }
      if (liveControlsInFlightRef.current?.key === key) return;
      if (awaitingMaterializationKeyRef.current === key) {
        awaitingMaterializationKeyRef.current = null;
        setState((prev) => prev.client === client && prev.key === key && prev.workspacePermissions === null
          ? { ...prev, workspacePermissionsLoading: true, workspacePermissionsError: false }
          : prev);
        void readLiveControls(key);
        return;
      }
      if (current.client !== client || current.key !== key || current.loading) {
        materializedDuringFetchRef.current = {
          key,
          controlsVersion: controlsReadVersionRef.current,
        };
      }
    });
  }, [client, key, readLiveControls]);

  // Keep the renderer cache in step with the settled tail window. Writing it
  // here, rather than mid-fetch, means a scroll-back prefix and any merged
  // overlap are part of what a revisit paints. Detached older windows, loading,
  // and error states are skipped so a half-built or non-tail window never
  // becomes the cached revisit view.
  useEffect(() => {
    if (!key || state.client !== client || state.key !== key) return;
    if (
      state.loading
      || state.loadingOlder
      || state.loadingNewer
      || state.hasMoreAfter
      || state.error
      || state.historyAccessDenied
    ) return;
    writeCachedSessionPage(client, key, {
      messages: state.messages,
      beforeCursor: state.beforeCursor,
      hasMoreBefore: state.hasMoreBefore,
      afterCursor: state.afterCursor,
      hasMoreAfter: state.hasMoreAfter,
      userMessageOffset: state.userMessageOffset,
      completedTurnIds: state.completedTurnIds,
      forkBoundaryMessageCount: state.forkBoundaryMessageCount,
      totalTurnCount,
      totalPromptCount,
      turnIndex,
      promptIndex,
      promptIndexBeforeCursor,
      promptIndexHasMoreBefore,
      version: state.version,
    });
  }, [
    client,
    key,
    promptIndex,
    promptIndexBeforeCursor,
    promptIndexHasMoreBefore,
    state,
    totalPromptCount,
    totalTurnCount,
    turnIndex,
  ]);

  const markWorkspaceAccessRequestStale = useCallback(() => {
    accessRequestReadVersionRef.current += 1;
    if (!key) return;
    setState((prev) => prev.key === key
      ? { ...prev, workspaceAccessRequestLoading: true, workspaceAccessRequestError: false }
      : prev);
  }, [key]);

  const updateWorkspaceAccessRequest = useCallback((request: FolderAccessRequest | null) => {
    accessRequestReadVersionRef.current += 1;
    if (!key) return;
    setState((prev) => {
      if (prev.key !== key) return prev;
      if (
        request
        && prev.workspaceAccessRequest?.access_request_id === request.access_request_id
        && request.revision < prev.workspaceAccessRequest.revision
      ) return prev;
      return { ...prev, workspaceAccessRequest: request, workspaceAccessRequestLoading: false, workspaceAccessRequestError: false };
    });
  }, [key]);

  const refreshWorkspaceAccessRequest = useCallback(async (): Promise<FolderAccessRequest | null> => {
    if (!key) return null;
    const readVersion = ++accessRequestReadVersionRef.current;
    setState((prev) => prev.key === key
      ? { ...prev, workspaceAccessRequestLoading: true, workspaceAccessRequestError: false }
      : prev);
    try {
      const body = await fetchWebuiThreadControls(getToken(), key);
      if (body.workspace_access_request === undefined) throw new Error("folder_request_unavailable");
      const request = body.workspace_access_request;
      if (readVersion === accessRequestReadVersionRef.current) {
        setState((prev) => prev.key === key
          ? { ...prev, workspaceAccessRequest: request, workspaceAccessRequestLoading: false, workspaceAccessRequestError: false }
          : prev);
      }
      return request;
    } catch (error) {
      if (readVersion === accessRequestReadVersionRef.current) {
        setState((prev) => prev.key === key
          ? { ...prev, workspaceAccessRequestLoading: false, workspaceAccessRequestError: true }
          : prev);
      }
      throw error;
    }
  }, [getToken, key]);

  const refreshWorkspacePermissions = useCallback(async (): Promise<WorkspacePermissionProjection | null> => {
    if (!key) return null;
    const readVersion = ++permissionReadVersionRef.current;
    const requestedKey = key;
    setState((prev) => prev.key === requestedKey
      ? { ...prev, workspacePermissionsLoading: true, workspacePermissionsError: false }
      : prev);
    try {
      const body = await fetchWebuiThreadControls(getToken(), requestedKey);
      const permissions = normalizeWorkspacePermissionProjection(body.workspace_permissions);
      if (permissions === null) throw new Error("permission_state_unavailable");
      if (awaitingMaterializationKeyRef.current === requestedKey) {
        awaitingMaterializationKeyRef.current = null;
      }
      if (readVersion === permissionReadVersionRef.current) {
        setState((prev) => prev.key === requestedKey
          ? {
              ...prev,
              workspacePermissions: mergePermissionProjection(prev.workspacePermissions, permissions),
              workspacePermissionsLoading: false,
              workspacePermissionsError: false,
            }
          : prev);
      }
      return permissions;
    } catch (error) {
      if (readVersion === permissionReadVersionRef.current) {
        setState((prev) => prev.key === requestedKey
          ? { ...prev, workspacePermissionsLoading: false, workspacePermissionsError: true }
          : prev);
      }
      throw error;
    }
  }, [getToken, key]);

  const markWorkspacePermissionsStale = useCallback(() => {
    permissionReadVersionRef.current += 1;
    if (!key) return;
    setState((prev) => prev.key === key
      ? { ...prev, workspacePermissionsLoading: true, workspacePermissionsError: false }
      : prev);
  }, [key]);

  const updateWorkspacePermissions = useCallback((permissions: WorkspacePermissionProjection | null) => {
    if (!key) return;
    const normalized = normalizeWorkspacePermissionProjection(permissions);
    if (!normalized) {
      void refreshWorkspacePermissions().catch(() => {});
      return;
    }
    const current = state.key === key ? state.workspacePermissions : null;
    if (current && current.runtime_id !== normalized.runtime_id) {
      void refreshWorkspacePermissions().catch(() => {});
      return;
    }
    if (awaitingMaterializationKeyRef.current === key) {
      awaitingMaterializationKeyRef.current = null;
    }
    setState((prev) => prev.key === key
      ? {
          ...prev,
          workspacePermissions: mergePermissionProjection(prev.workspacePermissions, normalized),
          workspacePermissionsLoading: false,
          workspacePermissionsError: false,
        }
      : prev);
  }, [key, refreshWorkspacePermissions, state.key, state.workspacePermissions]);

  const loadOlder = useCallback(async () => {
    if (!key || loadingOlderRef.current) return;
    const requestKey = key;
    const requestLineage = state.key === requestKey ? state.lineage : 0;
    const beforeCursor = state.key === requestKey ? state.beforeCursor : null;
    if (!beforeCursor || !state.hasMoreBefore || requestLineage === 0) return;
    const matchesRequest = (candidate: typeof state) => (
      candidate.key === requestKey
      && candidate.lineage === requestLineage
      && candidate.beforeCursor === beforeCursor
    );
    loadingOlderRef.current = true;
    const controller = new AbortController();
    olderRequestAbortRef.current = controller;
    setState((prev) => matchesRequest(prev)
      ? { ...prev, loadingOlder: true, error: null }
      : prev);
    try {
      const body = await fetchWebuiThread(getToken(), requestKey, {
        limit: OLDER_HISTORY_PAGE_LIMIT,
        direction: "before",
        before: beforeCursor,
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      if (body === null) {
        denyHistoryRead(requestKey, null);
        return;
      }
      setState((prev) => {
        if (!matchesRequest(prev)) return prev;
        if (!body?.messages?.length) {
          return {
            ...prev,
            loadingOlder: false,
            hasMoreBefore: false,
            beforeCursor: null,
          };
        }
        const older = persistedMessagesToUi(body.messages)
          .filter((message) => message.kind !== "delegated_child");
        const nextMessages = dedupePrependMessages(older, prev.messages);
        const addedCount = nextMessages.length - prev.messages.length;
        const olderBoundary = typeof body.fork_boundary_message_count === "number"
          ? Math.max(0, Math.min(body.fork_boundary_message_count, addedCount))
          : null;
        const shiftedBoundary = prev.forkBoundaryMessageCount === null
          ? null
          : prev.forkBoundaryMessageCount + addedCount;
        // An older page cannot change the authoritative latest-turn lifecycle
        // state or masquerade as a completed latest-page refresh.
        return {
          ...prev,
          messages: nextMessages,
          loadingOlder: false,
          error: null,
          forkBoundaryMessageCount: olderBoundary ?? shiftedBoundary,
          beforeCursor: body.page?.before_cursor ?? null,
          hasMoreBefore: body.page?.has_more_before === true,
          userMessageOffset: Math.max(0, body.page?.user_message_offset ?? 0),
        };
      });
    } catch (e) {
      if (controller.signal.aborted || isAbortError(e)) return;
      if (isStaleHistoryCursorError(e)) {
        // Explicit stale cursor: leave the current window intact instead of
        // silently jumping to latest or discarding the user's anchor.
        setState((prev) => matchesRequest(prev)
          ? {
              ...prev,
              loadingOlder: false,
              error: e.message || "stale_history_cursor",
            }
          : prev);
        return;
      }
      if (isHistoryReadRefusal(e)) {
        denyHistoryRead(requestKey, e.message);
        return;
      }
      setState((prev) => matchesRequest(prev)
        ? {
            ...prev,
            loadingOlder: false,
            error: (e as Error).message,
          }
        : prev);
    } finally {
      if (olderRequestAbortRef.current === controller) {
        olderRequestAbortRef.current = null;
        loadingOlderRef.current = false;
      }
    }
  }, [
    denyHistoryRead,
    key,
    state.beforeCursor,
    state.hasMoreBefore,
    state.key,
    state.lineage,
    getToken,
  ]);

  const loadNewer = useCallback(async () => {
    if (!key || loadingNewerRef.current) return;
    const requestKey = key;
    const requestLineage = state.key === requestKey ? state.lineage : 0;
    const afterCursor = state.key === requestKey ? state.afterCursor : null;
    if (!afterCursor || !state.hasMoreAfter || requestLineage === 0) return;
    const matchesRequest = (candidate: typeof state) => (
      candidate.key === requestKey
      && candidate.lineage === requestLineage
      && candidate.afterCursor === afterCursor
    );
    loadingNewerRef.current = true;
    const controller = new AbortController();
    newerRequestAbortRef.current = controller;
    setState((prev) => matchesRequest(prev)
      ? { ...prev, loadingNewer: true, error: null }
      : prev);
    try {
      const body = await fetchWebuiThread(getToken(), requestKey, {
        limit: OLDER_HISTORY_PAGE_LIMIT,
        direction: "after",
        after: afterCursor,
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      if (body === null) {
        denyHistoryRead(requestKey, null);
        return;
      }
      const nextHasMoreAfter = body.page?.has_more_after === true;
      const nextAfterCursor = nextHasMoreAfter ? (body.page?.after_cursor ?? null) : null;
      const nextRunState = parseRunState(body.run_state);
      if (!nextHasMoreAfter) {
        historyVersionRef.current += 1;
      }
      const tailVersion = historyVersionRef.current;
      setState((prev) => {
        if (!matchesRequest(prev)) return prev;
        const newer = persistedMessagesToUi(body.messages ?? [])
          .filter((message) => message.kind !== "delegated_child");
        const nextMessages = dedupeAppendMessages(prev.messages, newer);
        const reachedTail = !nextHasMoreAfter;
        return {
          ...prev,
          messages: nextMessages,
          loadingNewer: false,
          error: null,
          afterCursor: nextAfterCursor,
          hasMoreAfter: nextHasMoreAfter,
          tailActivityPending: reachedTail ? false : prev.tailActivityPending,
          version: reachedTail ? tailVersion : prev.version,
          ...(reachedTail ? {
            hasPendingToolCalls: hasPendingToolCallsFromThread(body, nextMessages),
            completedTurnIds: Array.from(new Set([
              ...prev.completedTurnIds,
              ...completedTurnIdsFromThread(body),
            ])),
            activeTurnId: typeof body.active_turn_id === "string"
              ? body.active_turn_id
              : prev.activeTurnId,
            ...(nextRunState !== undefined ? { runState: mergeRunStateSnapshot(prev.runState, nextRunState) } : {}),
          } : {}),
        };
      });
    } catch (e) {
      if (controller.signal.aborted || isAbortError(e)) return;
      if (isStaleHistoryCursorError(e)) {
        setState((prev) => matchesRequest(prev)
          ? {
              ...prev,
              loadingNewer: false,
              error: e.message || "stale_history_cursor",
            }
          : prev);
        return;
      }
      if (isHistoryReadRefusal(e)) {
        denyHistoryRead(requestKey, e.message);
        return;
      }
      setState((prev) => matchesRequest(prev)
        ? {
            ...prev,
            loadingNewer: false,
            error: (e as Error).message,
          }
        : prev);
    } finally {
      if (newerRequestAbortRef.current === controller) {
        newerRequestAbortRef.current = null;
        loadingNewerRef.current = false;
      }
    }
  }, [
    denyHistoryRead,
    getToken,
    key,
    state.afterCursor,
    state.hasMoreAfter,
    state.key,
    state.lineage,
  ]);

  /**
   * Fetch one bounded page of prompt/turn summaries.
   *
   * Does not eagerly drain the entire session index; older ranges load on
   * demand via ``loadMorePromptIndex``.
   */
  const canBrowseTurnIndex = state.client === client && state.key === key && !state.historyAccessDenied;
  const fetchPromptIndexPage = useCallback(async (before: string | null): Promise<{
    turns: SessionTurnSummary[];
    prompts: SessionPromptSummary[];
  }> => {
    if (!key || !canBrowseTurnIndex) {
      return { turns: EMPTY_TURN_INDEX, prompts: EMPTY_PROMPT_INDEX };
    }
    const requestKey = key;
    if (before === null) {
      turnIndexRequestAbortRef.current?.abort();
    } else if (loadingPromptIndexRef.current) {
      return { turns: EMPTY_TURN_INDEX, prompts: EMPTY_PROMPT_INDEX };
    }
    const controller = new AbortController();
    turnIndexRequestAbortRef.current = controller;
    loadingPromptIndexRef.current = true;
    setLoadingPromptIndex(true);
    try {
      const payload = await fetchSessionTurns(getToken(), requestKey, {
        limit: TURN_INDEX_PAGE_LIMIT,
        before,
        signal: controller.signal,
      });
      // Some transports cannot cancel the underlying read. Its result still
      // cannot restore labels for a closed or superseded history window.
      if (controller.signal.aborted || activeKeyRef.current !== requestKey) {
        return { turns: EMPTY_TURN_INDEX, prompts: EMPTY_PROMPT_INDEX };
      }
      if (!payload) {
        return { turns: EMPTY_TURN_INDEX, prompts: EMPTY_PROMPT_INDEX };
      }
      if (payload.sessionKey !== undefined && payload.sessionKey !== requestKey) {
        return { turns: EMPTY_TURN_INDEX, prompts: EMPTY_PROMPT_INDEX };
      }
      const pageTurns = Array.isArray(payload.turns) ? payload.turns : EMPTY_TURN_INDEX;
      const pagePrompts = normalizePromptIndexEntries(payload);
      const nextBefore = payload.page?.has_more_before === true
        ? (payload.page.before_cursor ?? null)
        : null;
      const nextHasMore = payload.page?.has_more_before === true && nextBefore !== null && nextBefore !== before;
      if (typeof payload.total_turn_count === "number") {
        setTotalTurnCount(payload.total_turn_count);
      }
      if (typeof payload.total_prompt_count === "number") {
        setTotalPromptCount(payload.total_prompt_count);
      } else if (typeof payload.total_turn_count === "number") {
        setTotalPromptCount((prev) => Math.max(prev, payload.total_turn_count));
      }
      setPromptIndexBeforeCursor(nextBefore);
      setPromptIndexHasMoreBefore(nextHasMore);
      if (before === null) {
        setTurnIndex(pageTurns);
        setPromptIndex(pagePrompts);
      } else {
        setTurnIndex((prev) => mergeUniqueTurns(pageTurns, prev));
        setPromptIndex((prev) => mergeUniquePrompts(pagePrompts, prev));
      }
      return { turns: pageTurns, prompts: pagePrompts };
    } catch {
      // Index availability must not change the settled conversation.
      return { turns: EMPTY_TURN_INDEX, prompts: EMPTY_PROMPT_INDEX };
    } finally {
      if (turnIndexRequestAbortRef.current === controller) {
        turnIndexRequestAbortRef.current = null;
        loadingPromptIndexRef.current = false;
        setLoadingPromptIndex(false);
      }
    }
  }, [canBrowseTurnIndex, getToken, key]);

  const loadTurnIndex = useCallback(async (): Promise<SessionTurnSummary[]> => {
    const result = await fetchPromptIndexPage(null);
    return result.turns;
  }, [fetchPromptIndexPage]);

  const loadMorePromptIndex = useCallback(async (): Promise<SessionPromptSummary[]> => {
    if (!promptIndexHasMoreBefore || !promptIndexBeforeCursor) return EMPTY_PROMPT_INDEX;
    const result = await fetchPromptIndexPage(promptIndexBeforeCursor);
    return result.prompts;
  }, [fetchPromptIndexPage, promptIndexBeforeCursor, promptIndexHasMoreBefore]);

  const clearPendingReveal = useCallback((requestId?: number) => {
    setPendingReveal((current) => {
      if (!current) return null;
      if (requestId !== undefined && current.requestId !== requestId) return current;
      return null;
    });
  }, []);

  /**
   * Reveal an exact prompt by locator or id without blanking the current view.
   *
   * Keeps the old window visible while fetching, ignores superseded reveals,
   * and leaves the current view intact with an explicit error on failure.
   */
  const revealPrompt = useCallback(async (target: RevealPromptTarget): Promise<boolean> => {
    if (!key || (!target.locator && !target.promptId && !target.cursor)) return false;
    const requestKey = key;
    olderRequestAbortRef.current?.abort();
    olderRequestAbortRef.current = null;
    loadingOlderRef.current = false;
    newerRequestAbortRef.current?.abort();
    newerRequestAbortRef.current = null;
    loadingNewerRef.current = false;
    revealRequestAbortRef.current?.abort();
    const controller = new AbortController();
    revealRequestAbortRef.current = controller;
    const requestId = ++revealRequestIdRef.current;
    setPendingReveal({
      requestId,
      promptId: target.promptId,
      locator: target.locator ?? null,
      cursor: target.cursor ?? null,
      status: "loading",
      errorCode: null,
      errorMessage: null,
    });
    const isCurrentReveal = () => (
      !controller.signal.aborted
      && revealRequestIdRef.current === requestId
      && activeKeyRef.current === requestKey
    );
    try {
      const requestOptions: FetchWebuiThreadOptions = target.locator
        ? {
            limit: INITIAL_HISTORY_PAGE_LIMIT,
            direction: "around",
            around: target.locator,
            signal: controller.signal,
          }
        : target.cursor
          ? {
              limit: INITIAL_HISTORY_PAGE_LIMIT,
              direction: "latest",
              before: target.cursor,
              signal: controller.signal,
            }
          : {
              limit: INITIAL_HISTORY_PAGE_LIMIT,
              direction: "around",
              promptId: target.promptId,
              signal: controller.signal,
            };
      const body = await fetchWebuiThread(getToken(), requestKey, requestOptions);
      if (!isCurrentReveal()) return false;
      if (body === null) {
        setPendingReveal({
          requestId,
          promptId: target.promptId,
          locator: target.locator ?? null,
          cursor: target.cursor ?? null,
          status: "error",
          errorCode: "prompt_not_found",
          errorMessage: "prompt_not_found",
        });
        return false;
      }
      const ui = persistedMessagesToUi(body.messages ?? [])
        .filter((message) => message.kind !== "delegated_child");
      const fallbackCursorPrompt = !body.page?.target_prompt_id && !target.promptId && target.cursor
        ? [...ui].reverse().find((message) => message.role === "user")
        : undefined;
      const resolvedPromptId =
        body.page?.target_prompt_id
        || target.promptId
        || fallbackCursorPrompt?.promptId
        || fallbackCursorPrompt?.id
        || "";
      if (target.locator || !target.cursor) {
        const foundTarget = ui.some(
          (message) =>
            message.role === "user"
            && (message.promptId === resolvedPromptId || message.id === resolvedPromptId),
        );
        if (!foundTarget) {
          // Never silently land on an adjacent prompt when an exact reveal
          // did not include the requested target.
          setPendingReveal({
            requestId,
            promptId: target.promptId,
            locator: target.locator ?? null,
            cursor: target.cursor ?? null,
            status: "error",
            errorCode: "prompt_not_found",
            errorMessage: "prompt_not_found",
          });
          return false;
        }
      }
      historyVersionRef.current += 1;
      const responseVersion = historyVersionRef.current;
      const incomingOrigin = parseSourceOrigin(body.source);
      const pending = hasPendingToolCallsFromThread(body, ui);
      const runState = parseRunState(body.run_state);
      const nextHasMoreAfter = body.page?.has_more_after === true;
      const nextAfterCursor = nextHasMoreAfter ? (body.page?.after_cursor ?? null) : null;
      if (typeof body.page?.total_turn_count === "number") {
        setTotalTurnCount(body.page.total_turn_count);
      }
      if (typeof body.page?.total_prompt_count === "number") {
        setTotalPromptCount(body.page.total_prompt_count);
      }
      setState((prev) => (prev.client === client && prev.key === requestKey
        ? {
            ...prev,
            messages: ui,
            loading: false,
            loadingOlder: false,
            loadingNewer: false,
            error: null,
            beforeCursor: body.page?.before_cursor ?? null,
            afterCursor: nextAfterCursor,
            hasMoreBefore: body.page?.has_more_before === true,
            hasMoreAfter: nextHasMoreAfter,
            tailActivityPending: false,
            coverage: typeof body.page?.coverage === "string" ? body.page.coverage : prev.coverage,
            sourceOrigin: incomingOrigin ?? prev.sourceOrigin,
            userMessageOffset: Math.max(0, body.page?.user_message_offset ?? 0),
            version: responseVersion,
            continuity: "initial",
            lineage: responseVersion,
            hasPendingToolCalls: pending,
            completedTurnIds: completedTurnIdsFromThread(body),
            forkBoundaryMessageCount: typeof body.fork_boundary_message_count === "number"
              ? Math.max(0, Math.min(body.fork_boundary_message_count, ui.length))
              : null,
            activeTurnId: typeof body.active_turn_id === "string"
              ? body.active_turn_id
              : null,
            ...(runState !== undefined ? { runState: mergeRunStateSnapshot(prev.runState, runState) } : {}),
          }
        : prev));
      setPendingReveal({
        requestId,
        promptId: resolvedPromptId,
        locator: target.locator ?? null,
        cursor: target.cursor ?? null,
        status: "ready",
        errorCode: null,
        errorMessage: null,
      });
      return true;
    } catch (e) {
      if (!isCurrentReveal() || isAbortError(e)) return false;
      if (isStaleHistoryCursorError(e)) {
        setPendingReveal({
          requestId,
          promptId: target.promptId,
          locator: target.locator ?? null,
          cursor: target.cursor ?? null,
          status: "error",
          errorCode: "stale_history_cursor",
          errorMessage: e.message || "stale_history_cursor",
        });
        return false;
      }
      if (isPromptNotFoundError(e)) {
        setPendingReveal({
          requestId,
          promptId: target.promptId,
          locator: target.locator ?? null,
          cursor: target.cursor ?? null,
          status: "error",
          errorCode: "prompt_not_found",
          errorMessage: e.message || "prompt_not_found",
        });
        return false;
      }
      if (isHistoryReadRefusal(e)) {
        denyHistoryRead(requestKey, e.message);
        return false;
      }
      setPendingReveal({
        requestId,
        promptId: target.promptId,
        locator: target.locator ?? null,
        cursor: target.cursor ?? null,
        status: "error",
        errorCode: "network",
        errorMessage: (e as Error).message,
      });
      return false;
    } finally {
      if (revealRequestAbortRef.current === controller) {
        revealRequestAbortRef.current = null;
      }
    }
  }, [client, denyHistoryRead, getToken, key]);

  /**
   * Return cleanly to the current committed tail from an older window.
   */
  const goToLatest = useCallback(async (): Promise<boolean> => {
    if (!key) return false;
    const requestKey = key;
    olderRequestAbortRef.current?.abort();
    olderRequestAbortRef.current = null;
    loadingOlderRef.current = false;
    newerRequestAbortRef.current?.abort();
    newerRequestAbortRef.current = null;
    loadingNewerRef.current = false;
    revealRequestAbortRef.current?.abort();
    const controller = new AbortController();
    revealRequestAbortRef.current = controller;
    const requestId = ++revealRequestIdRef.current;
    setPendingReveal(null);
    try {
      const body = await fetchWebuiThread(getToken(), requestKey, {
        limit: INITIAL_HISTORY_PAGE_LIMIT,
        direction: "latest",
        signal: controller.signal,
      });
      if (
        controller.signal.aborted
        || revealRequestIdRef.current !== requestId
        || activeKeyRef.current !== requestKey
      ) {
        return false;
      }
      if (body === null) {
        denyHistoryRead(requestKey, null);
        return false;
      }
      const ui = persistedMessagesToUi(body.messages ?? [])
        .filter((message) => message.kind !== "delegated_child");
      historyVersionRef.current += 1;
      const responseVersion = historyVersionRef.current;
      const incomingOrigin = parseSourceOrigin(body.source);
      const pending = hasPendingToolCallsFromThread(body, ui);
      const runState = parseRunState(body.run_state);
      if (typeof body.page?.total_turn_count === "number") {
        setTotalTurnCount(body.page.total_turn_count);
      }
      if (typeof body.page?.total_prompt_count === "number") {
        setTotalPromptCount(body.page.total_prompt_count);
      }
      setState((prev) => (prev.client === client && prev.key === requestKey
        ? {
            ...prev,
            messages: ui,
            loading: false,
            loadingOlder: false,
            loadingNewer: false,
            error: null,
            beforeCursor: body.page?.before_cursor ?? null,
            afterCursor: null,
            hasMoreBefore: body.page?.has_more_before === true,
            hasMoreAfter: false,
            tailActivityPending: false,
            coverage: typeof body.page?.coverage === "string" ? body.page.coverage : prev.coverage,
            sourceOrigin: incomingOrigin ?? prev.sourceOrigin,
            userMessageOffset: Math.max(0, body.page?.user_message_offset ?? 0),
            version: responseVersion,
            continuity: "initial",
            lineage: responseVersion,
            hasPendingToolCalls: pending,
            completedTurnIds: completedTurnIdsFromThread(body),
            forkBoundaryMessageCount: typeof body.fork_boundary_message_count === "number"
              ? Math.max(0, Math.min(body.fork_boundary_message_count, ui.length))
              : null,
            activeTurnId: typeof body.active_turn_id === "string"
              ? body.active_turn_id
              : null,
            ...(runState !== undefined ? { runState: mergeRunStateSnapshot(prev.runState, runState) } : {}),
          }
        : prev));
      return true;
    } catch (e) {
      if (controller.signal.aborted || isAbortError(e)) return false;
      if (isHistoryReadRefusal(e)) {
        denyHistoryRead(requestKey, e.message);
        return false;
      }
      setState((prev) => (prev.client === client && prev.key === requestKey
        ? { ...prev, loading: false, error: (e as Error).message }
        : prev));
      return false;
    } finally {
      if (revealRequestAbortRef.current === controller) {
        revealRequestAbortRef.current = null;
      }
    }
  }, [client, denyHistoryRead, getToken, key]);

  /**
   * Replace the rendered window with the page that ends at one turn cursor.
   * Retained for legacy cursor callers; modern prompts use ``revealPrompt``.
   */
  const loadTurnAt = useCallback(async (cursor: string): Promise<void> => {
    if (!key || !cursor) return;
    await revealPrompt({ promptId: "", cursor });
  }, [key, revealPrompt]);

  if (!key) {
    return {
      messages: EMPTY_MESSAGES,
      loading: false,
      loadingOlder: false,
      loadingNewer: false,
      sessionIncarnation: null,
      error: null,
      historyAccessDenied: false,
      refresh,
      refreshLiveControls,
      separateControls: false,
      loadOlder,
      loadNewer,
      hasMoreBefore: false,
      hasMoreAfter: false,
      isAtTail: true,
      tailActivityPending: false,
      coverage: null,
      userMessageOffset: 0,
      version: 0,
      forkBoundaryMessageCount: null,
      hasPendingToolCalls: false,
      completedTurnIds: [],
      continuity: "initial",
      lineage: 0,
      activeTurnId: null,
      activitySnapshotAvailable: false,
      stopTarget: null,
      stopTargetSnapshotAvailable: false,
      runState: undefined,
      delegatedChildren: [],
      delegatedChildrenLoading: false,
      delegatedChildrenError: false,
      sessionChildInventory: EMPTY_CHILD_INVENTORY,
      workspaceAccessRequest: null,
      workspaceAccessRequestLoading: false,
      workspaceAccessRequestError: false,
      markWorkspaceAccessRequestStale,
      updateWorkspaceAccessRequest,
      refreshWorkspaceAccessRequest,
      workspacePermissions: null,
      workspacePermissionsLoading: false,
      workspacePermissionsError: false,
      workspaceScope: null,
      nextWorkspaceScope: null,
      nextModelPreset: null,
      nextReasoningEffort: null,
      nextTurnRevision: null,
      markWorkspacePermissionsStale,
      updateWorkspacePermissions,
      refreshWorkspacePermissions,
      turnIndex: EMPTY_TURN_INDEX,
      promptIndex: EMPTY_PROMPT_INDEX,
      totalTurnCount: 0,
      totalPromptCount: 0,
      promptIndexHasMoreBefore: false,
      loadingPromptIndex: false,
      loadTurnIndex,
      loadMorePromptIndex,
      revealPrompt,
      pendingReveal: null,
      clearPendingReveal,
      goToLatest,
      loadTurnAt,
    };
  }

  // Even before the effect above commits its loading state, never surface the
  // previous session's payload for a brand-new key.
  if (state.client !== client || state.key !== key) {
    return {
      messages: EMPTY_MESSAGES,
      loading: true,
      loadingOlder: false,
      loadingNewer: false,
      sessionIncarnation: null,
      error: null,
      historyAccessDenied: false,
      refresh,
      refreshLiveControls,
      separateControls: false,
      loadOlder,
      loadNewer,
      hasMoreBefore: false,
      hasMoreAfter: false,
      isAtTail: true,
      tailActivityPending: false,
      coverage: null,
      userMessageOffset: 0,
      version: 0,
      forkBoundaryMessageCount: null,
      hasPendingToolCalls: false,
      completedTurnIds: [],
      continuity: "initial",
      lineage: 0,
      activeTurnId: null,
      activitySnapshotAvailable: false,
      stopTarget: null,
      stopTargetSnapshotAvailable: false,
      runState: undefined,
      delegatedChildren: [],
      delegatedChildrenLoading: true,
      delegatedChildrenError: false,
      sessionChildInventory: EMPTY_CHILD_INVENTORY,
      workspaceAccessRequest: null,
      workspaceAccessRequestLoading: true,
      workspaceAccessRequestError: false,
      markWorkspaceAccessRequestStale,
      updateWorkspaceAccessRequest,
      refreshWorkspaceAccessRequest,
      workspacePermissions: null,
      workspacePermissionsLoading: true,
      workspacePermissionsError: false,
      workspaceScope: null,
      nextWorkspaceScope: null,
      nextModelPreset: null,
      nextReasoningEffort: null,
      nextTurnRevision: null,
      markWorkspacePermissionsStale,
      updateWorkspacePermissions,
      refreshWorkspacePermissions,
      turnIndex: EMPTY_TURN_INDEX,
      promptIndex: EMPTY_PROMPT_INDEX,
      totalTurnCount: 0,
      totalPromptCount: 0,
      promptIndexHasMoreBefore: false,
      loadingPromptIndex: false,
      loadTurnIndex,
      loadMorePromptIndex,
      revealPrompt,
      pendingReveal: null,
      clearPendingReveal,
      goToLatest,
      loadTurnAt,
    };
  }

  return {
    messages: state.messages,
    loading: state.loading,
    loadingOlder: state.loadingOlder,
    loadingNewer: state.loadingNewer,
    error: state.error,
    historyAccessDenied: state.historyAccessDenied === true,
    sessionIncarnation:
      state.key === key && state.sourceOrigin
        ? `${state.sourceOrigin.store_identity}:${state.sourceOrigin.session_key}:${state.sourceOrigin.incarnation}:${state.sourceOrigin.generation}`
        : null,
    refresh,
    refreshLiveControls,
    separateControls: state.separateControls === true,
    loadOlder,
    loadNewer,
    hasMoreBefore: state.hasMoreBefore,
    hasMoreAfter: state.hasMoreAfter,
    isAtTail: !state.hasMoreAfter,
    tailActivityPending: state.tailActivityPending,
    coverage: state.coverage,
    userMessageOffset: state.userMessageOffset,
    version: state.version,
    forkBoundaryMessageCount: state.forkBoundaryMessageCount,
    hasPendingToolCalls: state.hasPendingToolCalls,
    completedTurnIds: state.completedTurnIds,
    continuity: state.continuity,
    lineage: state.lineage,
    activeTurnId: state.activeTurnId,
    activitySnapshotAvailable: state.activitySnapshotAvailable,
    stopTarget: state.stopTarget,
    stopTargetSnapshotAvailable: state.stopTargetSnapshotAvailable,
    runState: state.key === key ? state.runState : undefined,
    delegatedChildren: state.delegatedChildren,
    delegatedChildrenLoading: state.delegatedChildrenLoading,
    delegatedChildrenError: state.delegatedChildrenError,
    sessionChildInventory: inventoryMatchesWindow && !state.historyAccessDenied
      && state.delegatedChildren.length === 0 && !state.delegatedChildrenError
      ? deferredInventory.children
      : EMPTY_CHILD_INVENTORY,
    workspaceAccessRequest: state.workspaceAccessRequest,
    workspaceAccessRequestLoading: state.workspaceAccessRequestLoading,
    workspaceAccessRequestError: state.workspaceAccessRequestError,
    markWorkspaceAccessRequestStale,
    updateWorkspaceAccessRequest,
    refreshWorkspaceAccessRequest,
    workspacePermissions: state.workspacePermissions,
    workspacePermissionsLoading: state.workspacePermissionsLoading,
    workspacePermissionsError: state.workspacePermissionsError,
    workspaceScope: state.key === key ? (state.workspaceScope ?? null) : null,
    nextWorkspaceScope: state.nextWorkspaceScope ?? null,
    nextModelPreset: state.nextModelPreset ?? null,
    nextReasoningEffort: state.nextReasoningEffort ?? null,
    nextTurnRevision: state.nextTurnRevision ?? null,
    markWorkspacePermissionsStale,
    updateWorkspacePermissions,
    refreshWorkspacePermissions,
    turnIndex,
    promptIndex,
    totalTurnCount,
    totalPromptCount,
    promptIndexHasMoreBefore,
    loadingPromptIndex,
    loadTurnIndex,
    loadMorePromptIndex,
    revealPrompt,
    pendingReveal,
    clearPendingReveal,
    goToLatest,
    loadTurnAt,
  };
}

/** Produce a compact display title for a session. */
export function sessionTitle(
  session: ChatSummary,
  firstUserMessage?: string,
): string {
  return deriveTitle(
    session.title || firstUserMessage || session.preview,
    i18n.t("chat.newChat"),
  );
}
