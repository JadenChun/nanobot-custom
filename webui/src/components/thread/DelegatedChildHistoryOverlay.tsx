import { ClaudeBadge } from "@/components/thread/ClaudeBadge";
import { ChildModelBadge } from "@/components/thread/ChildModelBadge";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { ArrowDown, ArrowLeft, ChevronRight } from "lucide-react";
import { useTranslation } from "react-i18next";

import { SubagentStatus, subagentTaskLabel } from "@/components/thread/SubagentStatus";
import { ThreadInspectorDialog } from "@/components/thread/ThreadInspector";
import { ThreadMessages } from "@/components/thread/ThreadMessages";
import { Button } from "@/components/ui/button";
import { releaseFocusWithin, useExitPresence } from "@/hooks/useExitPresence";
import { useMobileBack } from "@/hooks/useMobileBack";
import { fetchWebuiThread } from "@/lib/api";
import {
  applyChildStreamFrame,
  closedLiveRowIds,
  reconcileLiveRows,
} from "@/lib/delegated-child-stream";
import {
  parseDelegatedChildPayload,
  parseDelegatedChildSummaryPayload,
  parseSourceOrigin,
  sameSourceOrigin,
} from "@/lib/delegated-child-projection";
import { projectWebuiThreadMessages } from "@/lib/thread-display-compat";
import { parseRiskyApprovalPrompt } from "@/lib/risky-approval";
import { cn } from "@/lib/utils";
import type {
  DelegatedChildPayload,
  DelegatedChildReference,
  DelegatedChildStreamFrame,
  DelegatedChildSummaryPayload,
  SourceOrigin,
  UIMessage,
  WebuiThreadPersistedPayload,
} from "@/lib/types";

const CHILD_HISTORY_PAGE_LIMIT = 120;
const MAX_APPROVAL_HISTORY_PAGES = 100;
const DISPLAY_UNIT_SELECTOR = "[data-thread-display-unit]";
/** Live output closes a step; re-read history shortly after so bursts coalesce. */
const LIVE_REFRESH_DEBOUNCE_MS = 150;
/**
 * Safety net for a running child whose output does not stream (or whose relay
 * was missed): re-read history when no live frame arrived for this long.
 */
const QUIET_CHILD_REFRESH_MS = 10_000;
/** A settled child may report before its last output is written. */
const SETTLE_REFRESH_RETRIES = 3;
const SETTLE_REFRESH_RETRY_MS = 1_000;
/** Within this distance of the bottom, new child activity keeps the view pinned. */
const STICK_TO_BOTTOM_PX = 48;
const LIVE_CHILD_STATES = new Set([
  "reserved",
  "active",
  "joining",
  "waiting_approval",
  "stopping",
]);

export interface DelegatedChildHistoryOverlayProps {
  child: DelegatedChildReference;
  rootKey: string;
  rootRows: DelegatedChildReference[];
  expectedRoot?: SourceOrigin | null;
  provenanceComplete?: boolean;
  currentChild?: DelegatedChildReference | null;
  statusAvailable?: boolean;
  modal?: boolean;
  active?: boolean;
  visible?: boolean;
  token: string;
  onClose: () => void;
  /** Open a file reference in the inspector, like the main transcript does. */
  onOpenFilePreview?: (path: string) => void;
  /** Quote selected child output into the parent composer. */
  onQuoteSelection?: (text: string) => void;
  /** Subscribe to the child's relayed live output while it runs. */
  subscribeLiveOutput?: (
    childSessionKey: string,
    handler: (frame: DelegatedChildStreamFrame) => void,
  ) => () => void;
}

/** Facts about the whole child, repeated by the gateway on every history page. */
interface ChildHistoryOverview {
  assignment: string | null;
  durationMs: number | null;
  model: string | null;
  reasoningEffort: string | null;
}

const EMPTY_OVERVIEW: ChildHistoryOverview = {
  assignment: null,
  durationMs: null,
  model: null,
  reasoningEffort: null,
};

function historyOverview(page: ChildHistoryOverview): ChildHistoryOverview {
  return {
    assignment: page.assignment,
    durationMs: page.durationMs,
    model: page.model,
    reasoningEffort: page.reasoningEffort,
  };
}

function boundedText(value: unknown, limit: number): string | null {
  return typeof value === "string" && value.length > 0 && Array.from(value).length <= limit
    ? value
    : null;
}

interface ChildHistoryPage extends ChildHistoryOverview {
  messages: UIMessage[];
  historyKind: "canonical" | "summary";
  beforeCursor: string | null;
  hasMoreBefore: boolean;
}

interface PendingScrollAnchor {
  key: string | null;
  offsetTop: number | null;
  scrollHeight: number;
  scrollTop: number;
}

export function delegatedChildSource(child: DelegatedChildPayload): SourceOrigin | null {
  return parseSourceOrigin({
    store_identity: child.child_store_identity,
    session_key: child.child_session_key,
    incarnation: child.child_incarnation,
    generation: child.child_generation,
  });
}

export function delegatedChildHasValidAncestry(
  childValue: DelegatedChildPayload,
  rows: DelegatedChildPayload[],
  rootKey: string,
  expectedRoot?: SourceOrigin | null,
): boolean {
  const child = parseDelegatedChildPayload(childValue);
  if (!child || child.root_key !== rootKey) return false;
  const root = parseSourceOrigin({
    store_identity: child.root_store_identity,
    session_key: child.root_key,
    incarnation: child.root_incarnation,
    generation: child.root_generation,
  });
  if (!root || root.session_key !== rootKey) return false;
  if (expectedRoot && !sameSourceOrigin(root, expectedRoot)) return false;

  const known = new Map<string, DelegatedChildPayload>();
  for (const value of rows) {
    const row = parseDelegatedChildPayload(value);
    if (row?.root_key === rootKey) known.set(row.child_session_key, row);
  }
  let current: DelegatedChildPayload = child;
  const visited = new Set<string>();
  while (true) {
    if (visited.has(current.child_session_key)) return false;
    visited.add(current.child_session_key);
    const parentSessionKey = current.parent_session_key;
    const parent = parseSourceOrigin({
      store_identity: current.parent_store_identity,
      session_key: parentSessionKey,
      incarnation: current.parent_incarnation,
      generation: current.parent_generation,
    });
    const currentRoot = parseSourceOrigin({
      store_identity: current.root_store_identity,
      session_key: current.root_key,
      incarnation: current.root_incarnation,
      generation: current.root_generation,
    });
    if (!parentSessionKey || !parent || !currentRoot || !sameSourceOrigin(root, currentRoot)) return false;
    if (parentSessionKey === rootKey) {
      return sameSourceOrigin(parent, root);
    }
    const parentRow = known.get(parentSessionKey);
    const parentRowSource = parentRow ? delegatedChildSource(parentRow) : null;
    if (!parentRow || !parentRowSource || !sameSourceOrigin(parent, parentRowSource)) return false;
    current = parentRow;
  }
}

export function delegatedChildSummaryIsAuthorized(
  childValue: DelegatedChildSummaryPayload,
  rootKey: string,
): boolean {
  const child = parseDelegatedChildSummaryPayload(childValue);
  return child !== null
    && child.history_kind === "summary"
    && child.root_key === rootKey
    && child.child_store_identity === null
    && child.child_incarnation === null
    && child.child_generation === null;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseHistoryMessage(value: unknown): UIMessage | null {
  if (!isRecord(value)) return null;
  if (
    typeof value.id !== "string"
    || value.id.length === 0
    || value.id.length > 1024
    || !(value.role === "user" || value.role === "assistant" || value.role === "tool" || value.role === "system")
    || typeof value.content !== "string"
    || typeof value.createdAt !== "number"
    || !Number.isFinite(value.createdAt)
    || (value.timestampAvailable !== undefined
      && typeof value.timestampAvailable !== "boolean")
  ) return null;
  return value as unknown as UIMessage;
}

function stableValue(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(stableValue).join(",")}]`;
  if (isRecord(value)) {
    const entries = Object.keys(value).sort().map((key) => `${JSON.stringify(key)}:${stableValue(value[key])}`);
    return `{${entries.join(",")}}`;
  }
  return JSON.stringify(value) ?? "undefined";
}

function parseHistoryPage(
  payload: WebuiThreadPersistedPayload | null,
  child: DelegatedChildReference,
  rootKey: string,
): ChildHistoryPage {
  const isSummaryChild = child.history_kind === "summary";
  const childSource = isSummaryChild ? null : delegatedChildSource(child);
  const page = payload?.page;
  const payloadSource = parseSourceOrigin(payload?.source);
  const summarySourceIsExplicitlyUnavailable = payload?.history_kind === "summary"
    && payload.source === null;
  if (
    !payload
    || payload.read_only !== true
    || (payload.history_kind !== "canonical" && payload.history_kind !== "summary")
    || payload.parent_session_key !== child.parent_session_key
    || payload.root_key !== rootKey
    || payload.sessionKey !== undefined && payload.sessionKey !== child.child_session_key
    || (payload.history_kind === "canonical"
      && (!childSource || !payloadSource || !sameSourceOrigin(payloadSource, childSource)))
    || (payload.history_kind === "summary"
      && (!summarySourceIsExplicitlyUnavailable || !isSummaryChild))
    || (isSummaryChild && payload.history_kind !== "summary")
    || !page
    || typeof page.has_more_before !== "boolean"
    || !(page.before_cursor === null || typeof page.before_cursor === "string")
    || typeof page.loaded_message_count !== "number"
    || !Number.isSafeInteger(page.loaded_message_count)
    || page.loaded_message_count < 0
    || !Array.isArray(payload.messages)
  ) {
    throw new Error("This delegated history could not be verified. Return to the parent chat and refresh.");
  }
  const messages = payload.messages.map(parseHistoryMessage);
  if (
    messages.some((message) => message === null)
    || messages.length !== page.loaded_message_count
    || (page.has_more_before && (!page.before_cursor || page.before_cursor.length > 2048))
  ) {
    throw new Error("This delegated history page is incomplete. Return to the parent chat and refresh.");
  }
  const {
    assignment,
    duration_ms: durationMs,
    model,
    reasoning_effort: reasoningEffort,
  } = payload as WebuiThreadPersistedPayload & {
    assignment?: unknown;
    duration_ms?: unknown;
    model?: unknown;
    reasoning_effort?: unknown;
  };
  return {
    assignment: typeof assignment === "string" && assignment.trim() ? assignment : null,
    durationMs: typeof durationMs === "number" && Number.isFinite(durationMs) && durationMs >= 0
      ? durationMs
      : null,
    model: boundedText(model, 200),
    reasoningEffort: boundedText(reasoningEffort, 32),
    messages: messages.filter((message): message is UIMessage => message !== null),
    historyKind: payload.history_kind,
    beforeCursor: page.before_cursor,
    hasMoreBefore: page.has_more_before,
  };
}

export async function findDelegatedChildApprovalPrompt(
  token: string,
  child: DelegatedChildPayload,
  rootKey: string,
  signal: AbortSignal,
): Promise<{ summary: string; approvalId: string; save_exclusion_command?: string } | null> {
  const approvalId = child.pending_approval_id;
  if (
    child.state !== "waiting_approval"
    || !approvalId
    || !child.blocked_run_id
    || child.blocked_run_id !== child.child_run_id
  ) return null;

  const usedCursors = new Set<string>();
  let before: string | null = null;
  for (let pageIndex = 0; pageIndex < MAX_APPROVAL_HISTORY_PAGES; pageIndex += 1) {
    const payload = await fetchWebuiThread(token, child.child_session_key, {
      limit: CHILD_HISTORY_PAGE_LIMIT,
      direction: "latest",
      ...(before ? { before } : {}),
      signal,
    });
    const page = parseHistoryPage(payload, child, rootKey);
    if (page.historyKind !== "canonical") return null;
    for (let index = page.messages.length - 1; index >= 0; index -= 1) {
      const message = page.messages[index]!;
      if (message.role !== "assistant" || message.kind === "trace") continue;
      const prompt = parseRiskyApprovalPrompt(message.content);
      if (prompt?.approvalId === approvalId) return { ...prompt, approvalId };
    }
    if (!page.hasMoreBefore) return null;
    if (!page.beforeCursor || usedCursors.has(page.beforeCursor)) {
      throw new Error("Delegated approval history pagination could not be verified.");
    }
    usedCursors.add(page.beforeCursor);
    before = page.beforeCursor;
  }
  throw new Error("Delegated approval history is too large to verify completely.");
}

function mergeOlderMessages(older: UIMessage[], current: UIMessage[]): UIMessage[] {
  const currentById = new Map(current.map((message) => [message.id, message]));
  for (const message of older) {
    const existing = currentById.get(message.id);
    if (existing && stableValue(existing) !== stableValue(message)) {
      throw new Error("Delegated history pages disagree. Return to the parent chat and refresh.");
    }
  }
  const currentIds = new Set(currentById.keys());
  return [
    ...older.filter((message) => !currentIds.has(message.id)),
    ...current,
  ];
}

/**
 * Splice a freshly read latest page onto what is already loaded. Returns null
 * when the page no longer overlaps the loaded rows (the child produced more
 * than a page since the last read), in which case the caller starts over from
 * the new page.
 */
export function mergeLatestMessages(current: UIMessage[], latest: UIMessage[]): UIMessage[] | null {
  if (latest.length === 0) return current.length === 0 ? current : null;
  const overlap = current.findIndex((message) => message.id === latest[0]!.id);
  if (overlap < 0) return null;
  // Keep unchanged rows by identity so memoized transcript rows do not repaint
  // on every refresh of a running child.
  const currentById = new Map(current.slice(overlap).map((message) => [message.id, message]));
  const refreshed = latest.map((message) => {
    const existing = currentById.get(message.id);
    return existing && stableValue(existing) === stableValue(message) ? existing : message;
  });
  const unchanged = overlap === 0
    && refreshed.length === current.length
    && refreshed.every((message, index) => message === current[index]);
  return unchanged ? current : [...current.slice(0, overlap), ...refreshed];
}

function captureScrollAnchor(scroller: HTMLElement, content: HTMLElement | null): PendingScrollAnchor {
  const bounds = scroller.getBoundingClientRect();
  const units = Array.from(content?.querySelectorAll<HTMLElement>(DISPLAY_UNIT_SELECTOR) ?? []);
  const anchor = units.find((unit) => {
    const rect = unit.getBoundingClientRect();
    return rect.bottom > bounds.top && rect.top < bounds.bottom;
  });
  return {
    key: anchor?.dataset.threadDisplayUnit ?? null,
    offsetTop: anchor ? anchor.getBoundingClientRect().top - bounds.top : null,
    scrollHeight: scroller.scrollHeight,
    scrollTop: scroller.scrollTop,
  };
}

function latestTurnId(messages: UIMessage[]): string | undefined {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const turnId = messages[index]!.turnId;
    if (turnId) return turnId;
  }
  return undefined;
}

/** Whether a live frame closes a step that the child's history records. */
function frameEndsStep(frame: DelegatedChildStreamFrame): boolean {
  if (frame.kind === "stream_end") return true;
  if (frame.kind !== "progress") return false;
  if (frame.file_edit_events?.length) return true;
  return (frame.tool_events ?? []).some((event) => event.phase === "end" || event.phase === "error");
}

/**
 * Adapt loaded history to the main thread renderer. Once the start of the
 * history is loaded, the assignment opens the transcript as a user message, as
 * a prompt does in the main chat; histories that do not record it get it from
 * the page overview. The child's duration belongs to the turn, which the
 * timeline reads from `latencyMs` (set on a trace row, never on an answer).
 */
function childThreadMessages(
  messages: UIMessage[],
  { assignment, durationMs }: ChildHistoryOverview,
  atStart: boolean,
): UIMessage[] {
  const first = messages[0];
  const rows = atStart && assignment && first?.role !== "user"
    ? [{
        id: "delegated-child-assignment",
        role: "user" as const,
        content: assignment,
        createdAt: first?.createdAt ?? 0,
        timestampAvailable: false,
        ...(first?.turnId ? { turnId: first.turnId } : {}),
      }, ...messages]
    : messages;
  if (durationMs === null) return rows;
  const lastTrace = rows.map((message) => message.kind).lastIndexOf("trace");
  return rows.map((message, index) => (
    index === lastTrace ? { ...message, latencyMs: durationMs } : message
  ));
}

function PinnedAssignment({ text }: { text: string }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const firstLine = text.trim().split("\n", 1)[0];
  return (
    <div className="shrink-0 border-b border-border/60 bg-muted/20 px-4 py-2 text-xs sm:px-5">
      <button
        type="button"
        className="flex w-full min-w-0 items-center gap-1.5 text-start text-muted-foreground"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
      >
        <ChevronRight
          className={open ? "size-3.5 shrink-0 rotate-90" : "size-3.5 shrink-0 rtl:rotate-180"}
          aria-hidden
        />
        <span className="shrink-0 font-medium text-foreground">
          {t("thread.delegatedChild.assignment", { defaultValue: "Assignment" })}
        </span>
        {open ? null : <span className="min-w-0 truncate">{firstLine}</span>}
      </button>
      {open ? (
        <div className="mt-1.5 max-h-[40vh] overflow-y-auto whitespace-pre-wrap break-words ps-5 leading-5 text-foreground">
          {text}
        </div>
      ) : null}
    </div>
  );
}

export function DelegatedChildHistoryOverlay({
  child,
  rootKey,
  rootRows,
  expectedRoot = null,
  provenanceComplete = true,
  currentChild = child,
  statusAvailable = true,
  modal = true,
  active = true,
  visible = true,
  token,
  onClose,
  onOpenFilePreview,
  onQuoteSelection,
  subscribeLiveOutput,
}: DelegatedChildHistoryOverlayProps) {
  const { t } = useTranslation();
  const backButtonRef = useRef<HTMLButtonElement>(null);
  const scrollerRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const requestRef = useRef(0);
  const olderRequestRef = useRef(false);
  const olderRequestAbortRef = useRef<AbortController | null>(null);
  const refreshAbortRef = useRef<AbortController | null>(null);
  const stickToBottomRef = useRef(true);
  const smoothScrollUntilRef = useRef(0);
  const usedCursorsRef = useRef(new Set<string>());
  const pendingScrollAnchorRef = useRef<PendingScrollAnchor | null>(null);
  const [messages, setMessageState] = useState<UIMessage[]>([]);
  // Live refreshes and older pages both splice onto the loaded rows; keep the
  // committed rows readable synchronously so neither works from a stale copy.
  const messagesRef = useRef<UIMessage[]>([]);
  const setMessages = useCallback((next: UIMessage[]) => {
    messagesRef.current = next;
    setMessageState(next);
  }, []);
  // Rows streamed from the running child, shown after its loaded history
  // until a history read covers them.
  const [liveRows, setLiveRowState] = useState<UIMessage[]>([]);
  const liveRowsRef = useRef<UIMessage[]>([]);
  const setLiveRows = useCallback((next: UIMessage[]) => {
    if (next === liveRowsRef.current) return;
    liveRowsRef.current = next;
    setLiveRowState(next);
  }, []);
  const [awayFromBottom, setAwayFromBottom] = useState(false);
  const [historyKind, setHistoryKind] = useState<"canonical" | "summary" | null>(null);
  const [overview, setOverview] = useState<ChildHistoryOverview>(EMPTY_OVERVIEW);
  const [beforeCursor, setBeforeCursor] = useState<string | null>(null);
  const [hasMoreBefore, setHasMoreBefore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadingOlder, setLoadingOlder] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const requestPage = useCallback(async (before: string | null, signal: AbortSignal) => {
    const payload = await fetchWebuiThread(token, child.child_session_key, {
      limit: CHILD_HISTORY_PAGE_LIMIT,
      direction: "latest",
      ...(before ? { before } : {}),
      signal,
    });
    return parseHistoryPage(payload, child, rootKey);
  }, [child, rootKey, token]);

  useEffect(() => {
    const controller = new AbortController();
    const requestId = ++requestRef.current;
    setMessages([]);
    setLiveRows([]);
    setAwayFromBottom(false);
    setHistoryKind(null);
    setOverview(EMPTY_OVERVIEW);
    setBeforeCursor(null);
    setHasMoreBefore(false);
    setLoading(true);
    setLoadingOlder(false);
    setError(null);
    usedCursorsRef.current = new Set();
    pendingScrollAnchorRef.current = null;
    stickToBottomRef.current = true;
    const authorized = child.history_kind === "summary"
      ? delegatedChildSummaryIsAuthorized(child, rootKey)
      : delegatedChildHasValidAncestry(
          child,
          rootRows.flatMap((row) => {
            const canonical = parseDelegatedChildPayload(row);
            return canonical ? [canonical] : [];
          }),
          rootKey,
          expectedRoot,
        );
    if (!provenanceComplete || !authorized) {
      setLoading(false);
      setMessages([]);
      setError("This delegated history no longer matches a complete current parent source. Return to the parent chat and refresh.");
      return () => controller.abort();
    }
    void requestPage(null, controller.signal).then((page) => {
      if (controller.signal.aborted || requestRef.current !== requestId) return;
      setMessages(page.messages);
      setHistoryKind(page.historyKind);
      setOverview(historyOverview(page));
      setBeforeCursor(page.beforeCursor);
      setHasMoreBefore(page.hasMoreBefore);
      setLoading(false);
    }).catch((reason: unknown) => {
      if (controller.signal.aborted || requestRef.current !== requestId) return;
      setLoading(false);
      setError(reason instanceof Error ? reason.message : "Delegated history could not be loaded.");
    });
    return () => {
      requestRef.current += 1;
      controller.abort();
      olderRequestAbortRef.current?.abort();
      olderRequestAbortRef.current = null;
      olderRequestRef.current = false;
      refreshAbortRef.current?.abort();
      refreshAbortRef.current = null;
    };
  }, [child, expectedRoot, provenanceComplete, requestPage, rootKey, setLiveRows, setMessages]);

  useLayoutEffect(() => {
    const anchor = pendingScrollAnchorRef.current;
    const scroller = scrollerRef.current;
    if (!scroller) return;
    if (!anchor) {
      // Like the main chat, open on the latest activity and follow it while
      // the reader stays at the bottom.
      if (stickToBottomRef.current) scroller.scrollTop = scroller.scrollHeight;
      return;
    }
    pendingScrollAnchorRef.current = null;
    const target = anchor.key && contentRef.current
      ? Array.from(contentRef.current.querySelectorAll<HTMLElement>(DISPLAY_UNIT_SELECTOR))
          .find((unit) => unit.dataset.threadDisplayUnit === anchor.key)
      : null;
    let nextTop = anchor.scrollTop;
    if (target && anchor.offsetTop !== null) {
      nextTop += target.getBoundingClientRect().top - scroller.getBoundingClientRect().top - anchor.offsetTop;
    } else {
      nextTop += scroller.scrollHeight - anchor.scrollHeight;
    }
    scroller.scrollTop = Math.min(
      Math.max(0, scroller.scrollHeight - scroller.clientHeight),
      Math.max(0, nextTop),
    );
  }, [liveRows, loading, messages]);

  const hasMessages = messages.length > 0;
  useEffect(() => {
    const scroller = scrollerRef.current;
    const content = contentRef.current;
    if (loading || !scroller || !content || typeof ResizeObserver === "undefined") return;
    // Markdown, code blocks, and activity folds settle after the first paint.
    const observer = new ResizeObserver(() => {
      if (stickToBottomRef.current && !pendingScrollAnchorRef.current) {
        scroller.scrollTop = scroller.scrollHeight;
      }
    });
    observer.observe(content);
    return () => observer.disconnect();
  }, [hasMessages, loading]);

  const loadOlder = useCallback(async () => {
    if (loadingOlder || !hasMoreBefore || !beforeCursor || !scrollerRef.current) return;
    if (usedCursorsRef.current.has(beforeCursor)) {
      setError("Delegated history pagination repeated a cursor. Return to the parent chat and refresh.");
      setHasMoreBefore(false);
      return;
    }
    usedCursorsRef.current.add(beforeCursor);
    pendingScrollAnchorRef.current = captureScrollAnchor(scrollerRef.current, contentRef.current);
    const controller = new AbortController();
    const requestId = requestRef.current;
    olderRequestAbortRef.current = controller;
    olderRequestRef.current = true;
    setLoadingOlder(true);
    setError(null);
    try {
      const page = await requestPage(beforeCursor, controller.signal);
      if (requestRef.current !== requestId) return;
      if (page.historyKind !== historyKind) {
        throw new Error("Delegated history changed while paging. Return to the parent chat and refresh.");
      }
      setMessages(mergeOlderMessages(page.messages, messagesRef.current));
      setBeforeCursor(page.beforeCursor);
      setHasMoreBefore(page.hasMoreBefore);
    } catch (reason) {
      if (requestRef.current === requestId) {
        pendingScrollAnchorRef.current = null;
        setError(reason instanceof Error ? reason.message : "Earlier delegated history could not be loaded.");
      }
    } finally {
      olderRequestRef.current = false;
      if (olderRequestAbortRef.current === controller) olderRequestAbortRef.current = null;
      if (requestRef.current === requestId) setLoadingOlder(false);
    }
  }, [beforeCursor, hasMoreBefore, historyKind, loadingOlder, requestPage, setMessages]);

  const displayedChild = currentChild ?? child;
  // The live payload names the current run's model; the history page covers older rows.
  const childModel = displayedChild.model ?? overview.model;
  const childReasoningEffort = displayedChild.model
    ? displayedChild.reasoning_effort ?? null
    : overview.reasoningEffort;
  const childLive = statusAvailable
    && provenanceComplete
    && historyKind === "canonical"
    && LIVE_CHILD_STATES.has(displayedChild.state);
  const childLiveRef = useRef(childLive);
  const visibleRef = useRef(visible);
  useLayoutEffect(() => {
    childLiveRef.current = childLive;
    visibleRef.current = visible;
  }, [childLive, visible]);

  const refreshQueuedRef = useRef(false);
  const refreshTimerRef = useRef<number | null>(null);
  const settleRetriesRef = useRef(0);
  const lastFrameAtRef = useRef(0);
  const refreshLatestRef = useRef<() => Promise<void>>(async () => {});
  /** Coalesce bursts of live output into one history read. */
  const scheduleRefresh = useCallback((delayMs = LIVE_REFRESH_DEBOUNCE_MS) => {
    if (refreshTimerRef.current !== null) return;
    refreshTimerRef.current = window.setTimeout(() => {
      refreshTimerRef.current = null;
      void refreshLatestRef.current();
    }, delayMs);
  }, []);
  useEffect(() => () => {
    if (refreshTimerRef.current !== null) window.clearTimeout(refreshTimerRef.current);
    refreshTimerRef.current = null;
  }, [child]);

  const refreshLatest = useCallback(async () => {
    if (refreshAbortRef.current || olderRequestRef.current) {
      // Re-read once the read in flight lands, so no step is missed.
      refreshQueuedRef.current = true;
      return;
    }
    refreshQueuedRef.current = false;
    const controller = new AbortController();
    const requestId = requestRef.current;
    refreshAbortRef.current = controller;
    // Live rows that were complete before this read are what it can cover.
    const closedBeforeRefresh = closedLiveRowIds(liveRowsRef.current);
    try {
      const page = await requestPage(null, controller.signal);
      if (controller.signal.aborted || requestRef.current !== requestId) return;
      if (page.historyKind !== "canonical") return;
      // An older page in flight anchors to the current rows; retry after it.
      if (olderRequestRef.current) {
        refreshQueuedRef.current = true;
        return;
      }
      setOverview(historyOverview(page));
      const previous = messagesRef.current;
      const merged = mergeLatestMessages(previous, page.messages);
      if (merged && merged.length > page.messages.length) {
        // Older rows stay loaded, so their cursor still marks the next page.
        setMessages(merged);
      } else {
        if (!merged) usedCursorsRef.current = new Set();
        setMessages(merged ?? page.messages);
        setBeforeCursor(page.beforeCursor);
        setHasMoreBefore(page.hasMoreBefore);
      }
      const historyChanged = messagesRef.current !== previous;
      if (childLiveRef.current) {
        setLiveRows(reconcileLiveRows(liveRowsRef.current, messagesRef.current, {
          historyChanged,
          closedBeforeRefresh,
        }));
      } else if (
        historyChanged
        || liveRowsRef.current.length === 0
        || settleRetriesRef.current >= SETTLE_REFRESH_RETRIES
      ) {
        // The child settled and its history now holds what was streamed.
        setLiveRows([]);
      } else {
        // Settled before its last output was written; look again shortly.
        settleRetriesRef.current += 1;
        scheduleRefresh(SETTLE_REFRESH_RETRY_MS);
      }
    } catch {
      // The loaded history and live rows stay; the next step reads again.
    } finally {
      if (refreshAbortRef.current === controller) refreshAbortRef.current = null;
      if (refreshQueuedRef.current && requestRef.current === requestId) scheduleRefresh();
    }
  }, [requestPage, scheduleRefresh, setLiveRows, setMessages]);
  useLayoutEffect(() => {
    refreshLatestRef.current = refreshLatest;
  }, [refreshLatest]);

  // Stream the running child's output as it is produced.
  const canStream = provenanceComplete && historyKind === "canonical" && !!subscribeLiveOutput;
  useEffect(() => {
    if (!canStream || !subscribeLiveOutput) return undefined;
    let sequence = 0;
    return subscribeLiveOutput(child.child_session_key, (frame) => {
      if (frame.child_id !== child.child_id) return;
      const now = Date.now();
      lastFrameAtRef.current = now;
      setLiveRows(applyChildStreamFrame(liveRowsRef.current, frame, {
        turnId: latestTurnId(messagesRef.current),
        now,
        nextId: () => `${now}-${(sequence += 1)}`,
      }));
      // A finished text segment or tool step is when history gains rows.
      if (visibleRef.current && frameEndsStep(frame)) scheduleRefresh();
    });
  }, [canStream, child.child_id, child.child_session_key, scheduleRefresh, setLiveRows, subscribeLiveOutput]);

  // A status step (approval, stop, a new run) re-reads history too.
  const stateSequence = "state_sequence" in displayedChild ? displayedChild.state_sequence : undefined;
  const statusStep = `${displayedChild.state}:${stateSequence ?? ""}:${displayedChild.step_count ?? ""}`;
  const statusStepRef = useRef(statusStep);
  useEffect(() => {
    if (statusStepRef.current === statusStep) return;
    statusStepRef.current = statusStep;
    if (childLive && visible) scheduleRefresh();
  }, [childLive, scheduleRefresh, statusStep, visible]);

  const wasLiveRef = useRef(false);
  useEffect(() => {
    const wasLive = wasLiveRef.current;
    wasLiveRef.current = childLive;
    if (!childLive) {
      // Read the final answer once the child settles.
      if (wasLive) {
        settleRetriesRef.current = 0;
        void refreshLatest();
      }
      return undefined;
    }
    if (!visible) return undefined;
    const timer = window.setInterval(() => {
      if (Date.now() - lastFrameAtRef.current >= QUIET_CHILD_REFRESH_MS) void refreshLatest();
    }, QUIET_CHILD_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [childLive, refreshLatest, visible]);

  // Catch up on steps that finished while the view was hidden.
  const wasVisibleRef = useRef(visible);
  useEffect(() => {
    const wasVisible = wasVisibleRef.current;
    wasVisibleRef.current = visible;
    if (visible && !wasVisible && childLive) scheduleRefresh(0);
  }, [childLive, scheduleRefresh, visible]);

  useEffect(() => {
    if (!loadingOlder && refreshQueuedRef.current) scheduleRefresh();
  }, [loadingOlder, scheduleRefresh]);

  useMobileBack(() => {
    onClose();
    return true;
  }, active);

  const taskLabel = subagentTaskLabel(displayedChild);
  const displayMessages = provenanceComplete
    ? projectWebuiThreadMessages(childThreadMessages(
        liveRows.length > 0 ? [...messages, ...liveRows] : messages,
        overview,
        !hasMoreBefore,
      ))
    : [];
  const scrollButtonPresence = useExitPresence(!loading && awayFromBottom ? true : null, 180);
  const scrollButtonRef = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => {
    if (!scrollButtonPresence.open) releaseFocusWithin(scrollButtonRef.current);
  }, [scrollButtonPresence.open]);
  const scrollToLatest = () => {
    const scroller = scrollerRef.current;
    if (!scroller) return;
    stickToBottomRef.current = true;
    setAwayFromBottom(false);
    if (typeof scroller.scrollTo === "function") {
      // The smooth scroll passes through positions away from the bottom;
      // do not read those as the reader scrolling up.
      smoothScrollUntilRef.current = Date.now() + 1_000;
      scroller.scrollTo({ top: scroller.scrollHeight, behavior: "smooth" });
    } else {
      scroller.scrollTop = scroller.scrollHeight;
    }
  };
  const readOnlyLabel = historyKind === "summary"
    ? t("thread.delegatedChild.summaryHistory", "Summary-only history · read only")
    : t("thread.delegatedChild.readOnly", "Read only");
  const Title = modal ? Dialog.Title : "h2";
  const Description = modal ? Dialog.Description : "span";
  const content = (
    <>
      <header className="flex shrink-0 items-start gap-1.5 border-b border-border/70 px-3 py-2.5 sm:px-4">
        {modal ? (
          <Button
            ref={backButtonRef}
            type="button"
            variant="ghost"
            size="icon"
            className="-ms-1 size-11 shrink-0 text-muted-foreground"
            aria-label={t("thread.delegatedChild.backToParent", "Back to parent chat")}
            onClick={onClose}
          >
            <ArrowLeft className="size-5 rtl:rotate-180" aria-hidden />
          </Button>
        ) : null}
        <div className="min-w-0 flex-1 py-0.5">
          <Title title={taskLabel.full} className="break-words text-sm font-semibold leading-5 sm:text-base">
            {taskLabel.short}
          </Title>
          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1">
            {displayedChild.harness === "claude_sdk" ? <ClaudeBadge /> : null}
            {childModel ? (
              <ChildModelBadge model={childModel} reasoningEffort={childReasoningEffort} />
            ) : null}
            <span aria-live="polite">
              <SubagentStatus
                child={displayedChild}
                available={statusAvailable && provenanceComplete}
                summaryLabel={false}
              />
            </span>
            <Description className="text-xs text-muted-foreground">{readOnlyLabel}</Description>
          </div>
        </div>
      </header>
      {historyKind === "summary" ? (
        <p className="shrink-0 border-b border-border/60 bg-muted/20 px-4 py-2 text-xs text-muted-foreground">
          {t("thread.delegatedChild.summaryOnlyNotice", {
            defaultValue: "This source has a summary record. Full canonical activity is unavailable.",
          })}
        </p>
      ) : null}
      {error ? (
        <p role="alert" className="shrink-0 border-b border-destructive/30 bg-destructive/5 px-4 py-2 text-xs text-destructive">
          {error}
        </p>
      ) : null}
      {/* Until the opening of the history is loaded, the assignment stays in view here. */}
      {provenanceComplete && overview.assignment && hasMoreBefore ? (
        <PinnedAssignment key={child.child_session_key} text={overview.assignment} />
      ) : null}
      <div className="relative flex min-h-0 flex-1 flex-col">
        <div
          ref={scrollerRef}
          className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-4 pb-6 pt-3 sm:px-5"
          onScroll={(event) => {
            const scroller = event.currentTarget;
            const nearBottom = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight
              <= STICK_TO_BOTTOM_PX;
            if (smoothScrollUntilRef.current > Date.now() && !nearBottom) return;
            smoothScrollUntilRef.current = 0;
            stickToBottomRef.current = nearBottom;
            setAwayFromBottom(!nearBottom);
            if (scroller.scrollTop < 80 && hasMoreBefore && !loadingOlder) {
              void loadOlder();
            }
          }}
        >
          {hasMoreBefore ? (
            <div className="mx-auto mb-3 flex w-full max-w-[49.5rem] justify-center">
              <Button type="button" variant="outline" size="sm" disabled={loadingOlder} onClick={() => void loadOlder()}>
                {loadingOlder
                  ? t("thread.delegatedChild.loadingEarlier", { defaultValue: "Loading earlier activity…" })
                  : t("thread.delegatedChild.loadEarlier", { defaultValue: "Load earlier activity" })}
              </Button>
            </div>
          ) : null}
          {loading ? (
            <p role="status" className="py-10 text-center text-sm text-muted-foreground">
              {t("thread.delegatedChild.loadingHistory", { defaultValue: "Loading subagent activity…" })}
            </p>
          ) : displayMessages.length > 0 ? (
            <div ref={contentRef} className="mx-auto w-full max-w-[49.5rem]">
              <ThreadMessages
                messages={displayMessages}
                isStreaming={childLive}
                expandActivity
                onOpenFilePreview={onOpenFilePreview}
                onQuoteSelection={onQuoteSelection}
              />
            </div>
          ) : !error ? (
            <p className="py-10 text-center text-sm text-muted-foreground">
              {t("thread.delegatedChild.emptyHistory", { defaultValue: "No activity yet." })}
            </p>
          ) : null}
        </div>
        {scrollButtonPresence.value ? (
          <div
            className="pointer-events-none absolute inset-x-0 bottom-4 z-20 flex justify-center"
            // Leaving: keep it painted for the fade, but out of reach.
            aria-hidden={scrollButtonPresence.open ? undefined : true}
          >
            <Button
              ref={scrollButtonRef}
              type="button"
              variant="outline"
              size="icon"
              data-state={scrollButtonPresence.open ? "open" : "closed"}
              data-testid="delegated-child-scroll-to-bottom"
              tabIndex={scrollButtonPresence.open ? undefined : -1}
              onClick={scrollToLatest}
              className={cn(
                "pointer-events-auto relative h-8 w-8 rounded-full bg-background/90 shadow-md backdrop-blur",
                "duration-150 ease-out",
                "data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95 data-[state=open]:slide-in-from-bottom-1",
                "data-[state=closed]:pointer-events-none data-[state=closed]:animate-out data-[state=closed]:fade-out-0",
                "data-[state=closed]:zoom-out-95 data-[state=closed]:slide-out-to-bottom-1 data-[state=closed]:fill-mode-forwards",
              )}
              aria-label={t("thread.scrollToBottom")}
            >
              {childLive ? (
                // The child is still working below the fold.
                <span aria-hidden className="absolute -end-0.5 -top-0.5 size-2 rounded-full bg-primary" />
              ) : null}
              <ArrowDown className="size-4" aria-hidden />
            </Button>
          </div>
        ) : null}
      </div>
      <p className="sr-only" aria-live="polite">
        {olderRequestRef.current ? t("thread.delegatedChild.loadingEarlier", { defaultValue: "Loading earlier activity…" }) : ""}
      </p>
    </>
  );

  if (!modal) {
    return (
      <section
        aria-label={taskLabel.short}
        className="flex min-h-0 min-w-0 flex-1 flex-col"
        data-testid="delegated-child-history"
      >
        {content}
      </section>
    );
  }
  return (
    visible ? (
      <ThreadInspectorDialog focusRef={backButtonRef} onClose={onClose} testId="delegated-child-history">
        {content}
      </ThreadInspectorDialog>
    ) : null
  );
}
