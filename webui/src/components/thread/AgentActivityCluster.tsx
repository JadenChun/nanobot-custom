import {
  Fragment,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  Server,
  Terminal,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import { MarkdownText } from "@/components/MarkdownText";
import { DelegatedChildRow } from "@/components/MessageBubble";
import { cliAppInitials, mcpPresetInitials } from "@/components/CliAppMentionText";
import {
  ActivityDetailPanel,
  ActivityDisclosureStep,
  formatDetailFieldsFromArgs,
  formatDetailResult,
  hasActivityDetailContent,
  type ActivityDetailContent,
} from "@/components/thread/activity/ActivityDisclosureStep";
import { coalesceActivityMessages } from "@/components/thread/activity/activity-message-model";
import { summarizeActivityCluster } from "@/components/thread/activity/activity-summary";
import {
  compactActivityPath,
  redactShellCommand,
  safeActivityDetail,
  summarizeShellCommand,
} from "@/components/thread/activity/activity-text";
import { FileEditGroup, type FileEditSummary } from "@/components/thread/activity/FileEditRow";
import { GenericToolRun } from "@/components/thread/activity/GenericToolRun";
import {
  canGroupGenericToolRuns,
  type GenericToolRunItem,
  type GenericToolStatus,
  parseGenericToolTrace,
} from "@/components/thread/activity/generic-tool-model";
import { ReasoningRow } from "@/components/thread/activity/ReasoningRow";
import { describeMcpActivity } from "@/components/thread/activity/mcp-activity-model";
import { ThinkingReasoningShell } from "@/components/thread/activity/ThinkingReasoningShell";
import { WebActivityRow } from "@/components/thread/activity/WebActivityRow";
import {
  describeTraceLine,
  traceLinesForMessage as traceLines,
  type TraceDescription,
} from "@/components/thread/activity/trace-activity-model";
import { WebSearchRun } from "@/components/thread/activity/WebSearchRun";
import { describeWorkingDirection, lastSentence } from "@/components/thread/activity/working-focus";
import { LivePlanCard } from "@/components/thread/LivePlanCard";
import { useLivePlan, useLiveRunState } from "@/components/thread/live-plan-context";
import { webSearchRunsByTraceLine } from "@/components/thread/activity/web-search-model";
import {
  describeRunningWork,
  formatWorkDuration,
  progressPercent,
  titleFromPresetName,
  useWorkingNow,
} from "@/components/thread/working-status";
import {
  isAgentActivityMember,
  isReasoningOnlyAssistant,
} from "@/lib/activity-timeline";
import { useActivityMode } from "@/hooks/useActivityMode";
import { useFileEditDisplayMode } from "@/hooks/useFileEditDisplayMode";
import { useLogoFallback } from "@/hooks/useLogoFallback";
import { usePageVisibility } from "@/hooks/usePageVisibility";
import type { FileEditDisplayMode } from "@/lib/local-preferences";
import { logoFallbackUrls } from "@/lib/provider-brand";
import { canonicalToolTrace, formatToolCallTrace } from "@/lib/tool-traces";
import { cn } from "@/lib/utils";
import type {
  CliAppInfo,
  DelegatedChildReference,
  McpPresetInfo,
  RetryStatus,
  RunState,
  ToolProgressEvent,
  UIFileEdit,
  UIMessage,
} from "@/lib/types";

const ACTIVITY_SCROLL_NEAR_BOTTOM_PX = 24;
const LIVE_CHILD_STATES = new Set([
  "reserved",
  "active",
  "joining",
  "waiting_approval",
  "stopping",
]);

type OpenChildHistory = (child: DelegatedChildReference, trigger: HTMLButtonElement) => void;

export { isAgentActivityMember };

interface ActivityCounts {
  reasoningSteps: number;
  toolCalls: number;
  modelSegments: number;
  cliCount: number;
  mcpCount: number;
  fileCount: number;
}

interface CliRunSummary {
  key: string;
  name: string;
  args: string[];
  json: boolean;
  workingDir?: string;
  status: CliRunStatus;
  error?: string;
}

type CliRunStatus = "running" | "done" | "error";
type McpRunStatus = "running" | "done" | "error";

interface McpRunSummary {
  key: string;
  presetName: string;
  displayName: string;
  toolName: string;
  args: unknown;
  status: McpRunStatus;
  error?: string;
  result?: unknown;
  /** Live phase text reported by the MCP server while the call runs. */
  progressMessage?: string;
  /** Rounded 0–100 progress for the running call. */
  progressPercent?: number;
}

function countActivity(
  messages: UIMessage[],
  fileEdits: FileEditSummary[],
  cliRuns: CliRunSummary[],
  mcpRuns: McpRunSummary[],
): ActivityCounts {
  let reasoningSteps = 0;
  let toolCalls = 0;
  let modelSegments = 0;
  const cliCount = cliRuns.length;
  const mcpCount = mcpRuns.length;
  for (const m of messages) {
    if (m.activityKind === "model") {
      modelSegments += 1;
      continue;
    }
    if (isReasoningOnlyAssistant(m)) {
      reasoningSteps += 1;
      continue;
    }
    if (m.kind === "trace") {
      const lines = traceLines(m);
      for (const line of lines) {
        if (!isCliRunTraceLine(line) && !isMcpRunTraceLine(line)) {
          toolCalls += 1;
        }
      }
    }
  }
  return {
    reasoningSteps,
    toolCalls,
    modelSegments,
    cliCount,
    mcpCount,
    fileCount: fileEdits.length,
  };
}

interface AgentActivityClusterProps {
  messages: UIMessage[];
  /** True while the session turn is still running (drives “Working…” copy + header sheen). */
  isTurnStreaming: boolean;
  stopped?: boolean;
  hasBodyBelow: boolean;
  /** Persisted end-to-end turn latency from the assistant answer, used for history replay. */
  turnLatencyMs?: number;
  showTurnDuration?: boolean;
  /** User turn start timestamp for live activity before the first trace/reasoning row. */
  startedAtMs?: number;
  retryStatus?: RetryStatus | null;
  cliApps?: CliAppInfo[];
  mcpPresets?: McpPresetInfo[];
  onOpenFilePreview?: (path: string) => void;
  onOpenChildHistory?: OpenChildHistory;
  delegatedStatusAvailable?: boolean;
  childJump?: { childId: string } | null;
  /** Start unfolded even after the turn settles (read-only child transcripts). */
  defaultExpanded?: boolean;
  /** Optional alignment class for the Working / Worked header row. */
  headerClassName?: string;
  /** Latest finished assistant note from earlier in the active turn (client-only fallback). */
  fallbackDirectionNote?: string;
  /** Optional server-authoritative run state (overrides LiveRunStateContext when supplied). */
  runState?: RunState | null;
}

/**
 * A fold for contiguous reasoning, model events, tools, and file edits.
 * The last fold shows the total duration of the turn.
 */
export function AgentActivityCluster({
  messages,
  isTurnStreaming,
  stopped = false,
  hasBodyBelow,
  turnLatencyMs,
  showTurnDuration = true,
  startedAtMs,
  retryStatus = null,
  cliApps = [],
  mcpPresets = [],
  onOpenFilePreview,
  onOpenChildHistory,
  delegatedStatusAvailable = true,
  childJump = null,
  defaultExpanded = false,
  headerClassName,
  fallbackDirectionNote,
  runState: runStateProp,
}: AgentActivityClusterProps) {
  const { t } = useTranslation();
  const activityMode = useActivityMode();
  const verboseLiveActivity = activityMode === "expanded";
  const fileEditDisplayMode = useFileEditDisplayMode();
  const pageVisible = usePageVisibility();
  const activityMessages = useMemo(() => coalesceActivityMessages(messages), [messages]);
  const fileEditsByMessage = useMemo(
    () => summarizeFileEditsByMessage(activityMessages, isTurnStreaming),
    [activityMessages, isTurnStreaming],
  );
  const fileEdits = useMemo(
    () => [...fileEditsByMessage.values()].flat(),
    [fileEditsByMessage],
  );
  const cliRuns = useMemo(() => collectCliRuns(activityMessages), [activityMessages]);
  const mcpRuns = useMemo(() => collectMcpRuns(activityMessages), [activityMessages]);
  const cliAppsByName = useMemo(
    () => new Map(cliApps.map((app) => [app.name.toLowerCase(), app])),
    [cliApps],
  );
  const mcpPresetsByName = useMemo(
    () => new Map(mcpPresets.map((preset) => [preset.name.toLowerCase(), preset])),
    [mcpPresets],
  );
  const {
    reasoningSteps,
    toolCalls,
    modelSegments,
    cliCount,
    mcpCount,
    fileCount,
  } = countActivity(activityMessages, fileEdits, cliRuns, mcpRuns);

  const livePlan = useLivePlan();
  const contextRunState = useLiveRunState();
  const effectiveRunState = runStateProp !== undefined ? runStateProp : contextRunState;
  // Only the live fold of the running turn shows the plan; the goal strip keeps it after.
  const plan = isTurnStreaming && showTurnDuration && livePlan && livePlan.length > 0
    ? livePlan
    : null;
  const hasServerWorkingDirection = Boolean(
    effectiveRunState && "working_direction" in effectiveRunState,
  );
  // A SuperAgent gateway sends its sanitized `working_direction` (null when it
  // withholds unsafe text); the header then shows only that, never raw notes.
  // A gateway without SuperAgent sends no such field, and the header keeps the
  // ordinary chat behaviour of summarizing the turn's own notes and plan.
  const liveDirection = useMemo(() => {
    if (!isTurnStreaming || !showTurnDuration) return undefined;
    if (hasServerWorkingDirection) {
      return effectiveRunState?.working_direction ?? undefined;
    }
    return describeWorkingDirection(activityMessages, plan, fallbackDirectionNote);
  }, [
    activityMessages,
    effectiveRunState,
    fallbackDirectionNote,
    hasServerWorkingDirection,
    isTurnStreaming,
    plan,
    showTurnDuration,
  ]);
  const clusterSummary = useMemo(
    () => (showTurnDuration ? null : summarizeActivityCluster({
      messages: activityMessages,
      fileEditsCount: fileCount,
      cliRunsCount: cliCount,
      mcpRuns,
      reasoningSteps,
    })),
    [activityMessages, cliCount, fileCount, mcpRuns, reasoningSteps, showTurnDuration],
  );

  const [userToggledOuter, setUserToggledOuter] = useState(false);
  const [outerOpenLocal, setOuterOpenLocal] = useState(false);
  const now = useWorkingNow(
    isTurnStreaming && (retryStatus?.state === "waiting" || showTurnDuration),
    pageVisible,
  );
  const [activityScrollFade, setActivityScrollFade] = useState({ top: false, bottom: false });
  const activityScrollRef = useRef<HTMLDivElement>(null);
  const activityContentRef = useRef<HTMLDivElement>(null);
  const autoFollowActivityRef = useRef(true);
  const lastActivityScrollTopRef = useRef(0);
  const scrollFrameRef = useRef<number | null>(null);
  const wasTurnStreamingRef = useRef(isTurnStreaming);
  const wasTurnStreaming = wasTurnStreamingRef.current;
  const children = activityMessages.filter((message) => message.kind === "delegated_child");
  const hasLiveChild = delegatedStatusAvailable && children.some(
    (message) => LIVE_CHILD_STATES.has(message.delegatedChild?.state ?? ""),
  );
  const hasOnlyChildren = children.length > 0 && children.length === activityMessages.length;
  /** Respect Activity detail preference while streaming; Auto keeps live tool rows collapsed. */
  const outerExpanded = userToggledOuter
    ? outerOpenLocal
    : defaultExpanded
      || (isTurnStreaming && verboseLiveActivity)
      || hasLiveChild
      || stopped;

  const hasVisibleActivity = reasoningSteps > 0 || toolCalls > 0 || modelSegments > 0 || cliCount > 0 || mcpCount > 0 || fileCount > 0 || children.length > 0;
  const hasOnlyFileActivity = fileCount > 0 && activityMessages.every(messageHasOnlyFileActivity);
  const durationMs = showTurnDuration ? activityDurationMs(
    activityMessages,
    isTurnStreaming,
    now,
    turnLatencyMs,
    startedAtMs,
  ) : 0;
  const activityDuration = formatActivityDuration(durationMs);
  const retryError = retryStatus?.error_kind === "connection"
    ? t("message.retryConnection", { defaultValue: "Connection failed" })
    : retryStatus?.error_kind === "timeout"
      ? t("message.retryTimeout", { defaultValue: "Model timed out" })
      : retryStatus?.error_kind === "rate_limit"
        ? t("message.retryRateLimit", { defaultValue: "Rate limited" })
        : retryStatus?.error_kind === "server"
          ? t("message.retryServer", { defaultValue: "Model unavailable" })
          : t("message.retryUnknown", { defaultValue: "Model request failed" });
  const retryAttempt = retryStatus?.max_attempts
    ? `${retryStatus.attempt}/${retryStatus.max_attempts}`
    : String(retryStatus?.attempt ?? "");
  const retrySeconds = retryStatus?.next_retry_at === undefined
    ? 0
    : Math.max(0, Math.ceil(retryStatus.next_retry_at - now / 1000));
  const liveRunningWork = useMemo(() => {
    if (!isTurnStreaming || !showTurnDuration || hasServerWorkingDirection) return null;
    return describeRunningWork(activityMessages, mcpPresets);
  }, [activityMessages, hasServerWorkingDirection, isTurnStreaming, mcpPresets, showTurnDuration]);
  // Live work names the agent's direction; never swap text when toggling open/closed.
  // When a SuperAgent gateway supplies working_direction (even null), strictly honor it.
  const liveLabel = hasServerWorkingDirection
    ? (liveDirection || t("message.activityWorking", { defaultValue: "Working" }))
    : liveDirection
      ? liveDirection
      : liveRunningWork
        ? (
            /^running\b/i.test(liveRunningWork.label)
              ? liveRunningWork.label
              : t("message.activityRunning", {
                  label: liveRunningWork.label,
                  defaultValue: "Running {{label}}",
                })
          )
        : t("message.activityWorking", { defaultValue: "Working" });
  const repeatedDirection = liveDirection && (
    (plan && lastSentence(liveDirection) === lastSentence(
      plan.find((item) => item.status === "in_progress")?.step ?? "",
    ))
    || (fallbackDirectionNote && lastSentence(liveDirection) === lastSentence(fallbackDirectionNote))
  );
  const elapsedLabel = isTurnStreaming
    ? repeatedDirection ? t("message.activityWorking", { defaultValue: "Working" }) : liveLabel
    : durationMs <= 0
      ? t("message.activityWorked", { defaultValue: "Worked" })
      : t("message.activityWorkedFor", {
          duration: activityDuration,
          defaultValue: "Worked for {{duration}}",
        });
  const activityLabel = !showTurnDuration
    ? (clusterSummary || t("message.activityGroup", { defaultValue: "Activity" }))
    : retryStatus?.state === "exhausted"
      ? t("message.retryExhausted", {
          error: retryError,
          defaultValue: "{{error}} · ending turn",
        })
      : retryStatus?.state === "waiting"
        ? t("message.retryWaiting", {
            error: retryError,
            seconds: retrySeconds,
            attempt: retryAttempt,
            defaultValue: "{{error}} · retrying in {{seconds}}s · attempt {{attempt}}",
          })
        : elapsedLabel;
  const showLiveFocus = showTurnDuration
    && isTurnStreaming
    && retryStatus?.state !== "exhausted"
    && retryStatus?.state !== "waiting";
  const activityMeta = showLiveFocus && durationMs > 0 ? activityDuration : undefined;
  const planCard = plan ? <LivePlanCard plan={plan} active={isTurnStreaming} /> : null;

  const cancelActivityScrollFrame = useCallback(() => {
    if (scrollFrameRef.current !== null) {
      window.cancelAnimationFrame(scrollFrameRef.current);
      scrollFrameRef.current = null;
    }
  }, []);

  const syncActivityScrollFade = useCallback(() => {
    const el = activityScrollRef.current;
    if (!el) return;
    const maxScrollTop = Math.max(0, el.scrollHeight - el.clientHeight);
    const scrollTop = Math.min(maxScrollTop, Math.max(0, el.scrollTop));
    const next = {
      top: scrollTop > 1,
      bottom: maxScrollTop - scrollTop > 1,
    };
    setActivityScrollFade((current) =>
      current.top === next.top && current.bottom === next.bottom ? current : next,
    );
  }, []);

  const scrollActivityToBottom = useCallback(() => {
    const el = activityScrollRef.current;
    if (!el) return;
    el.scrollTop = Math.max(0, el.scrollHeight - el.clientHeight);
    lastActivityScrollTopRef.current = el.scrollTop;
    syncActivityScrollFade();
  }, [syncActivityScrollFade]);

  const scheduleActivityScrollToBottom = useCallback(() => {
    if (scrollFrameRef.current !== null) return;
    scrollFrameRef.current = window.requestAnimationFrame(() => {
      scrollFrameRef.current = null;
      scrollActivityToBottom();
    });
  }, [scrollActivityToBottom]);

  const toggleOuter = () => {
    const nextOpen = userToggledOuter ? !outerOpenLocal : !outerExpanded;
    if (nextOpen) {
      autoFollowActivityRef.current = true;
    }
    setUserToggledOuter(true);
    setOuterOpenLocal(nextOpen);
  };

  useLayoutEffect(() => {
    if (!childJump) return;
    // An explicit jump wins over the cluster's usual follow-the-last-step behavior.
    autoFollowActivityRef.current = false;
    cancelActivityScrollFrame();
    setUserToggledOuter(true);
    setOuterOpenLocal(true);
  }, [cancelActivityScrollFrame, childJump]);

  useLayoutEffect(() => {
    if (childJump || !activityScrollRef.current || !outerExpanded || !autoFollowActivityRef.current) return;
    if (isTurnStreaming) {
      scheduleActivityScrollToBottom();
    } else {
      scrollActivityToBottom();
    }
  }, [childJump, outerExpanded, activityMessages, isTurnStreaming, scrollActivityToBottom, scheduleActivityScrollToBottom]);

  useEffect(() => {
    if (childJump) return;
    if (!outerExpanded) {
      autoFollowActivityRef.current = true;
      lastActivityScrollTopRef.current = 0;
      return;
    }
    const target = activityContentRef.current;
    if (!target || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      if (autoFollowActivityRef.current) {
        scheduleActivityScrollToBottom();
      } else {
        syncActivityScrollFade();
      }
    });
    observer.observe(target);
    return () => observer.disconnect();
  }, [childJump, outerExpanded, scheduleActivityScrollToBottom, syncActivityScrollFade]);

  useEffect(() => cancelActivityScrollFrame, [cancelActivityScrollFrame]);

  useEffect(() => {
    wasTurnStreamingRef.current = isTurnStreaming;
  }, [isTurnStreaming]);

  const onActivityScroll = useCallback(() => {
    const el = activityScrollRef.current;
    if (!el) return;
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    // Only pause auto-follow when the user actually scrolls upward; rapid
    // content growth or delayed scroll events after a programmatic scroll
    // increase scrollHeight without decreasing scrollTop and must not detach.
    const scrolledUp = el.scrollTop < lastActivityScrollTopRef.current - 1;
    if (distance < ACTIVITY_SCROLL_NEAR_BOTTOM_PX) {
      autoFollowActivityRef.current = true;
    } else if (scrolledUp) {
      autoFollowActivityRef.current = false;
    }
    lastActivityScrollTopRef.current = el.scrollTop;
    syncActivityScrollFade();
  }, [syncActivityScrollFade]);

  // Children with no surrounding work have nothing to fold into.
  if (hasOnlyChildren) {
    return (
      <div className={cn("w-full", hasBodyBelow && "mb-2")}>
        {planCard}
        {children.map((message) => message.delegatedChild ? (
          <DelegatedChildRow
            key={message.id}
            child={message.delegatedChild}
            onOpen={onOpenChildHistory}
            statusAvailable={delegatedStatusAvailable}
          />
        ) : null)}
      </div>
    );
  }
  if (!hasVisibleActivity && !isTurnStreaming && durationMs <= 0) return null;
  const showHeader = !hasOnlyFileActivity || (showTurnDuration && (isTurnStreaming || durationMs > 0));

  return (
    <div className={cn("w-full", hasBodyBelow && "mb-2")}>
      {planCard}
      {showHeader ? (
        <ThinkingReasoningShell
          active={isTurnStreaming}
          expanded={outerExpanded}
          label={activityLabel}
          meta={activityMeta}
          viewportRef={activityScrollRef}
          contentRef={activityContentRef}
          fadeTop={activityScrollFade.top}
          fadeBottom={activityScrollFade.bottom}
          hasDetails={hasVisibleActivity && !hasOnlyFileActivity}
          instantReveal={childJump !== null || (modelSegments > 0 && isTurnStreaming && !wasTurnStreaming)}
          headerClassName={headerClassName}
          onToggle={toggleOuter}
          onScroll={onActivityScroll}
        >
          <ActivityMessageTimeline
            messages={activityMessages}
            active={isTurnStreaming}
            stopped={stopped}
            cliAppsByName={cliAppsByName}
            mcpPresetsByName={mcpPresetsByName}
            fileEditsByMessage={fileEditsByMessage}
            fileEditDisplayMode={fileEditDisplayMode}
            onOpenFilePreview={onOpenFilePreview}
            onOpenChildHistory={onOpenChildHistory}
            delegatedStatusAvailable={delegatedStatusAvailable}
          />
        </ThinkingReasoningShell>
      ) : null}
      {hasOnlyFileActivity ? (
        <FileEditGroup
          edits={fileEdits}
          displayMode={fileEditDisplayMode}
          onOpenFilePreview={onOpenFilePreview}
        />
      ) : null}
    </div>
  );
}

function messageHasOnlyFileActivity(message: UIMessage): boolean {
  if (message.kind !== "trace" || !message.fileEdits?.length) return false;
  return traceLines(message).every((line) => !line.trim() || isFileEditTraceLine(line));
}

function activityDurationMs(
  messages: UIMessage[],
  active: boolean,
  now: number,
  completedLatencyMs?: number,
  activeStartedAtMs?: number,
): number {
  if (!active && Number.isFinite(completedLatencyMs) && completedLatencyMs! >= 0) {
    return Math.round(completedLatencyMs!);
  }
  const timestamps = messages
    .filter((message) => (
      message.timestampAvailable !== false && message.kind !== "delegated_child"
    ))
    .map((message) => message.createdAt)
    .filter((value) => Number.isFinite(value));
  if (!timestamps.length) {
    return active
      && typeof activeStartedAtMs === "number"
      && Number.isFinite(activeStartedAtMs)
      ? Math.max(0, now - activeStartedAtMs)
      : 0;
  }
  const first = active && Number.isFinite(activeStartedAtMs)
    ? activeStartedAtMs!
    : Math.min(...timestamps);
  const last = active && first > 1_000_000_000_000
    ? now
    : Math.max(...timestamps);
  return Math.max(0, last - first);
}

function formatActivityDuration(ms: number): string {
  return formatWorkDuration(ms);
}

function hasRunningToolEvent(message: UIMessage): boolean {
  const events = message.toolEvents;
  if (!events?.length) return false;
  const statusByKey = new Map<string, string>();
  for (const event of events) {
    const key = event.call_id || formatToolCallTrace(event);
    if (!key || typeof event.phase !== "string") continue;
    statusByKey.set(key, event.phase);
  }
  for (const phase of statusByKey.values()) {
    if (phase === "start" || phase === "progress") return true;
  }
  return false;
}

function ActivityMessageTimeline({
  messages,
  active,
  stopped,
  cliAppsByName,
  mcpPresetsByName,
  fileEditsByMessage,
  fileEditDisplayMode,
  onOpenFilePreview,
  onOpenChildHistory,
  delegatedStatusAvailable,
}: {
  messages: UIMessage[];
  active: boolean;
  stopped: boolean;
  cliAppsByName: Map<string, CliAppInfo>;
  mcpPresetsByName: Map<string, McpPresetInfo>;
  fileEditsByMessage: Map<string, FileEditSummary[]>;
  fileEditDisplayMode: FileEditDisplayMode;
  onOpenFilePreview?: (path: string) => void;
  onOpenChildHistory?: OpenChildHistory;
  delegatedStatusAvailable: boolean;
}) {
  const items: ReactNode[] = [];
  const sessionSummaryById = useMemo(() => collectExecSessionSummaries(messages), [messages]);
  // A trailing child row does not end the parent's current step.
  const lastStepIndex = messages.reduce(
    (last, message, index) => message.kind === "delegated_child" ? last : index,
    -1,
  );

  messages.forEach((message, index) => {
    if (message.kind === "delegated_child") {
      if (!message.delegatedChild) return;
      items.push(
        <DelegatedChildRow
          key={message.id}
          child={message.delegatedChild}
          onOpen={onOpenChildHistory}
          statusAvailable={delegatedStatusAvailable}
        />,
      );
      return;
    }
    if (message.activityKind === "model") {
      items.push(
        <ActivityModelMessage
          key={message.id}
          message={message}
          active={active}
          onOpenFilePreview={onOpenFilePreview}
        />,
      );
      return;
    }
    if (isReasoningOnlyAssistant(message)) {
      items.push(
        <ReasoningRow
          key={message.id}
          text={message.reasoning ?? ""}
          streaming={active && !!message.reasoningStreaming}
          defaultExpanded={stopped && index === lastStepIndex}
          durationMs={message.latencyMs}
          nestedInScrollViewport
        />,
      );
      return;
    }
    if (message.kind === "trace") {
      const fileEdits = fileEditsByMessage.get(message.id) ?? [];
      items.push(
        <Fragment key={message.id}>
          <ActivityTraceTimeline
            message={message}
            active={active && (index === lastStepIndex || hasRunningToolEvent(message))}
            cliAppsByName={cliAppsByName}
            mcpPresetsByName={mcpPresetsByName}
            sessionSummaryById={sessionSummaryById}
            onOpenFilePreview={onOpenFilePreview}
          />
          <FileEditGroup
            edits={fileEdits}
            displayMode={fileEditDisplayMode}
            onOpenFilePreview={onOpenFilePreview}
          />
        </Fragment>,
      );
    }
  });
  return <>{items}</>;
}

/**
 * Keep an intermediate assistant segment as normal Markdown. The activity
 * surface owns ordering and lifecycle, not a reduced rendering mode: users
 * should see the same prose, links, and code treatment before and after the
 * surrounding turn is folded.
 */
function ActivityModelMessage({
  message,
  active,
  onOpenFilePreview,
}: {
  message: UIMessage;
  active: boolean;
  onOpenFilePreview?: (path: string) => void;
}) {
  if (!message.content.trim()) return null;
  return (
    <div
      data-testid="activity-model-message"
      data-assistant-selectable={active && message.isStreaming ? undefined : "true"}
      className="w-full min-w-0 py-1 text-[15px]"
      style={{ lineHeight: "var(--cjk-line-height)" }}
    >
      <MarkdownText
        streaming={active && !!message.isStreaming}
        preserveStreamingLayout
        className={cn(
          "text-muted-foreground [--tw-prose-body:hsl(var(--muted-foreground))]",
          "[--tw-prose-headings:hsl(var(--muted-foreground))] [--tw-prose-bold:hsl(var(--muted-foreground))]",
        )}
        onOpenFilePreview={onOpenFilePreview}
      >
        {message.content}
      </MarkdownText>
    </div>
  );
}

function ActivityTraceList({
  lines,
  active,
  stateByLine,
  sessionSummaryById,
  onOpenFilePreview,
}: {
  lines: string[];
  active: boolean;
  stateByLine?: Map<string, GenericToolState>;
  sessionSummaryById?: Map<string, string>;
  onOpenFilePreview?: (path: string) => void;
}) {
  const items: ReactNode[] = [];
  let genericItems: GenericToolRunItem[] = [];
  let genericStartIndex = 0;

  const flushGenericItems = () => {
    if (!genericItems.length) return;
    items.push(
      <GenericToolRun
        key={`generic-tool:${genericItems[0].trace.groupKey}:${genericStartIndex}`}
        items={genericItems}
        onOpenFilePreview={onOpenFilePreview}
      />,
    );
    genericItems = [];
  };

  lines.forEach((line, index) => {
    const trace = parseGenericToolTrace(line);
    if (trace) {
      const key = canonicalToolTrace(line);
      const explicitState = stateByLine?.get(key);
      const fallbackStatus: GenericToolStatus = active && index === lines.length - 1 ? "running" : "done";
      const item: GenericToolRunItem = {
        trace,
        status: explicitState?.status === "running" && !active ? "done" : explicitState?.status ?? fallbackStatus,
        error: explicitState?.error,
      };
      const previous = genericItems[genericItems.length - 1];
      if (previous && !canGroupGenericToolRuns(previous, item)) flushGenericItems();
      if (!genericItems.length) genericStartIndex = index;
      genericItems.push(item);
      return;
    }

    flushGenericItems();
    items.push(
      <ActivityTraceRow
        key={`${line}-${index}`}
        line={line}
        active={active && index === lines.length - 1}
        state={stateByLine?.get(canonicalToolTrace(line))}
        sessionSummaryById={sessionSummaryById}
      />,
    );
  });
  flushGenericItems();

  return (
    <>
      {items}
    </>
  );
}

function ActivityTraceTimeline({
  message,
  active,
  cliAppsByName,
  mcpPresetsByName,
  sessionSummaryById,
  onOpenFilePreview,
}: {
  message: UIMessage;
  active: boolean;
  cliAppsByName: Map<string, CliAppInfo>;
  mcpPresetsByName: Map<string, McpPresetInfo>;
  sessionSummaryById?: Map<string, string>;
  onOpenFilePreview?: (path: string) => void;
}) {
  const lines = traceLines(message);
  const cliRunsByLine = cliRunMapByTraceLine(message);
  const mcpRunsByLine = mcpRunMapByTraceLine(message);
  const webSearchRunsByLine = webSearchRunsByTraceLine(message.toolEvents ?? []);
  const genericStateByLine = genericToolStateByTraceLine(message);
  const renderedRunKeys = new Set<string>();
  const items: ReactNode[] = [];
  let normalLines: string[] = [];
  let normalStartIndex = 0;

  const flushNormalLines = () => {
    if (!normalLines.length) return;
    items.push(
      <ActivityTraceList
        key={`${message.id}:trace:${normalStartIndex}`}
        lines={normalLines}
        active={active}
        stateByLine={genericStateByLine}
        sessionSummaryById={sessionSummaryById}
        onOpenFilePreview={onOpenFilePreview}
      />,
    );
    normalLines = [];
  };

  lines.forEach((line, index) => {
    const traceKey = canonicalToolTrace(line);
    const webSearchRun = webSearchRunsByLine.get(traceKey);
    if (webSearchRun) {
      flushNormalLines();
      renderedRunKeys.add(webSearchRun.key);
      items.push(
        <WebSearchRun
          key={`${message.id}:web-search:${webSearchRun.key}:${index}`}
          run={webSearchRun}
          turnActive={active}
        />,
      );
      return;
    }

    const cliRun = cliRunsByLine.get(traceKey) ?? parseCliRunTrace(line);
    if (cliRun) {
      flushNormalLines();
      renderedRunKeys.add(cliRun.key);
      items.push(
        <CliRunGroup
          key={`${message.id}:cli:${cliRun.key}:${index}`}
          runs={[cliRun]}
          active={active}
          cliAppsByName={cliAppsByName}
        />,
      );
      return;
    }

    const mcpRun = mcpRunsByLine.get(traceKey) ?? parseMcpRunTrace(line);
    if (mcpRun) {
      flushNormalLines();
      renderedRunKeys.add(mcpRun.key);
      items.push(
        <McpRunGroup
          key={`${message.id}:mcp:${mcpRun.key}:${index}`}
          runs={[mcpRun]}
          active={active}
          mcpPresetsByName={mcpPresetsByName}
        />,
      );
      return;
    }

    if (!normalLines.length) normalStartIndex = index;
    normalLines.push(line);
  });

  flushNormalLines();

  for (const run of webSearchRunsByLine.values()) {
    if (renderedRunKeys.has(run.key)) continue;
    items.push(
      <WebSearchRun
        key={`${message.id}:web-search:${run.key}:event`}
        run={run}
        turnActive={active}
      />,
    );
  }
  for (const run of cliRunsByLine.values()) {
    if (renderedRunKeys.has(run.key)) continue;
    items.push(
      <CliRunGroup
        key={`${message.id}:cli:${run.key}:event`}
        runs={[run]}
        active={active}
        cliAppsByName={cliAppsByName}
      />,
    );
  }
  for (const run of mcpRunsByLine.values()) {
    if (renderedRunKeys.has(run.key)) continue;
    items.push(
      <McpRunGroup
        key={`${message.id}:mcp:${run.key}:event`}
        runs={[run]}
        active={active}
        mcpPresetsByName={mcpPresetsByName}
      />,
    );
  }

  if (!items.length) return null;
  return (
    <>
      {items}
    </>
  );
}

function ActivityTraceRow({
  line,
  active,
  state,
  sessionSummaryById,
}: {
  line: string;
  active: boolean;
  state?: GenericToolState;
  sessionSummaryById?: Map<string, string>;
}) {
  const status = state?.status ?? (active ? "running" : "done");
  const trace = describeTraceLine(
    line,
    status,
    state?.result,
    state?.args,
    state?.error,
    sessionSummaryById,
  );
  const rowActive = status === "running" && active;
  if (trace.url && trace.host) {
    return (
      <WebActivityRow
        title={trace.label}
        href={trace.url}
        host={trace.host}
        displayUrl={trace.detail}
        active={rowActive}
        tone={status === "error" ? "error" : status === "done" ? "success" : "active"}
      />
    );
  }
  const detail = buildTraceDetail(line, trace, state);
  const hasDetails = hasActivityDetailContent(detail);
  const baseLabel = [trace.label, trace.detail].filter(Boolean).join(" ");
  const label = trace.aside ? `${baseLabel} · ${trace.aside}` : baseLabel;
  const calmExitCode = Boolean(trace.aside?.startsWith("Exited with code"));
  const tone = calmExitCode
    ? "neutral"
    : status === "error"
      ? "error"
      : status === "done"
        ? "success"
        : "active";
  return (
    <ActivityDisclosureStep
      active={rowActive && trace.kind !== "done"}
      tone={tone}
      label={label}
      hasDetails={hasDetails}
    >
      {hasDetails ? <ActivityDetailPanel detail={detail} scrollable={false} /> : null}
    </ActivityDisclosureStep>
  );
}

function buildTraceDetail(
  line: string,
  trace: TraceDescription,
  state?: GenericToolState,
): ActivityDetailContent {
  if (trace.icon === "clock" && !state?.error) return {};
  const trimmed = line.trim();
  const fnMatch = /^([a-zA-Z0-9_.-]+)\((.*)\)$/.exec(trimmed);
  const fnName = (fnMatch?.[1] ?? "").toLowerCase().split(".").pop() || "";
  const rawArgsText = fnMatch?.[2]?.trim() ?? "";

  let parsedArgs: unknown = state?.args;
  if (parsedArgs === undefined && rawArgsText) {
    try {
      parsedArgs = JSON.parse(rawArgsText);
    } catch {
      parsedArgs = rawArgsText;
    }
  }

  let command: string | undefined;
  let fields = formatDetailFieldsFromArgs(parsedArgs);
  if (
    /^(exec|exec_command|execute_command|run_command|run_shell|shell|terminal)$/.test(fnName)
  ) {
    if (parsedArgs && typeof parsedArgs === "object" && !Array.isArray(parsedArgs)) {
      const record = parsedArgs as Record<string, unknown>;
      const rawCommand = record.command ?? record.cmd ?? record.script;
      if (typeof rawCommand === "string" && rawCommand.trim()) {
        command = rawCommand;
        const rest = Object.fromEntries(
          Object.entries(record).filter(
            ([k]) => k !== "command" && k !== "cmd" && k !== "script" && k !== "description" && k !== "summary",
          ),
        );
        fields = formatDetailFieldsFromArgs(rest);
      }
    } else if (typeof parsedArgs === "string" && parsedArgs.trim()) {
      command = parsedArgs.replace(/^["']|["']$/g, "");
      fields = [];
    }
  }

  const resultText = formatDetailResult(state?.result);
  return {
    ...(command ? { command } : {}),
    ...(fields.length > 0 ? { fields } : {}),
    ...(state?.error ? { error: state.error } : {}),
    ...(resultText ? { result: resultText } : {}),
  };
}

interface GenericToolState {
  status: GenericToolStatus;
  args?: unknown;
  error?: string;
  result?: unknown;
}

const GENERIC_TOOL_STATUS_RANK: Record<GenericToolStatus, number> = { running: 1, done: 2, error: 3 };

function genericToolStateByTraceLine(message: UIMessage): Map<string, GenericToolState> {
  const map = new Map<string, GenericToolState>();
  for (const event of message.toolEvents ?? []) {
    const line = formatToolCallTrace(event);
    if (!line) continue;
    const key = canonicalToolTrace(line);
    const status: GenericToolStatus = event.phase === "error"
      ? "error"
      : event.phase === "end"
        ? "done"
        : "running";
    const previous = map.get(key);
    const parsedArgs = event.arguments !== undefined ? parseToolEventArguments(event) : undefined;
    const next: GenericToolState = {
      status,
      args: parsedArgs ?? previous?.args,
      error: status === "error" ? toolProgressError(event.error) : previous?.error,
      result: event.result !== undefined ? event.result : previous?.result,
    };
    if (!previous || GENERIC_TOOL_STATUS_RANK[next.status] >= GENERIC_TOOL_STATUS_RANK[previous.status]) {
      map.set(key, next);
    }
  }
  return map;
}

function toolProgressError(error: unknown): string | undefined {
  if (typeof error === "string") return error;
  if (error && typeof error === "object") {
    try {
      return JSON.stringify(error);
    } catch {
      return "Tool call failed";
    }
  }
  return undefined;
}

function collectExecSessionSummaries(messages: UIMessage[]): Map<string, string> {
  const map = new Map<string, string>();
  for (const message of messages) {
    if (message.kind !== "trace") continue;
    const argsByCallId = new Map<string, Record<string, unknown>>();
    for (const event of message.toolEvents ?? []) {
      const name = toolEventName(event).toLowerCase().split(".").pop() || "";
      if (!/^(exec|exec_command|execute_command|run_command|run_shell|shell|terminal|bash|sh)$/.test(name)) {
        continue;
      }
      if (event.call_id && event.arguments !== undefined) {
        const parsed = parseToolEventArguments(event);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          argsByCallId.set(event.call_id, parsed as Record<string, unknown>);
        }
      }
      if (typeof event.result !== "string") continue;
      const match = /\bsession_id:\s*([a-zA-Z0-9_-]+)/.exec(event.result);
      if (!match) continue;
      const sessionId = match[1]!;
      const directArgs = event.arguments !== undefined ? parseToolEventArguments(event) : undefined;
      const record = (
        directArgs && typeof directArgs === "object" && !Array.isArray(directArgs)
          ? directArgs as Record<string, unknown>
          : event.call_id
            ? argsByCallId.get(event.call_id)
            : undefined
      );
      if (!record) continue;
      const rawSummary =
        (typeof record.description === "string" && record.description.trim())
        || (typeof record.summary === "string" && record.summary.trim())
        || "";
      if (rawSummary) {
        const cleaned = safeActivityDetail(rawSummary, 84).trim().replace(/\.+$/, "");
        if (cleaned) map.set(sessionId, cleaned);
        continue;
      }
      const rawCmd =
        (typeof record.command === "string" && record.command.trim())
        || (typeof record.cmd === "string" && record.cmd.trim())
        || "";
      if (rawCmd) {
        map.set(sessionId, summarizeShellCommand(rawCmd));
      }
    }
  }
  return map;
}

const CLI_RUN_TOOL_NAMES = new Set(["run_cli_app", "cli_anything_run"]);
const CLI_RUN_STATUS_RANK: Record<CliRunStatus, number> = { running: 1, done: 2, error: 3 };
const MCP_RUN_STATUS_RANK: Record<McpRunStatus, number> = { running: 1, done: 2, error: 3 };
const MCP_TOOL_NAME_RE = /^mcp_([a-z0-9_-]+?)_(.+)$/i;

function isCliRunTraceLine(line: string): boolean {
  return /^(run_cli_app|cli_anything_run)\(/.test(line.trim());
}

function isMcpRunTraceLine(line: string): boolean {
  return MCP_TOOL_NAME_RE.test(line.trim().split("(", 1)[0] ?? "");
}

function isFileEditTraceLine(line: string): boolean {
  return /^(write_file|edit_file|apply_patch)\(/.test(line.trim());
}

function parseCliRunTrace(line: string, status: CliRunStatus = "running"): CliRunSummary | null {
  const match = /^(run_cli_app|cli_anything_run)\((.*)\)$/.exec(line.trim());
  if (!match) return null;
  const argsText = match[2].trim();
  let argsObject: unknown = {};
  if (argsText) {
    try {
      argsObject = JSON.parse(argsText);
    } catch {
      return {
        key: line,
        name: "cli",
        args: [argsText],
        json: false,
        status,
      };
    }
  }
  return cliRunFromArguments(argsObject, { key: line, status });
}

function parseToolEventArguments(event: ToolProgressEvent): unknown {
  const fnArgs = (event as { function?: { arguments?: unknown } }).function?.arguments;
  const raw = fnArgs ?? event.arguments;
  if (typeof raw !== "string") return raw ?? {};
  if (!raw.trim()) return {};
  try {
    return JSON.parse(raw);
  } catch {
    return { args: [raw] };
  }
}

function cliRunStatusFromPhase(phase: unknown): CliRunStatus {
  if (phase === "error") return "error";
  if (phase === "end") return "done";
  return "running";
}

function cliRunError(event: ToolProgressEvent): string | undefined {
  const error = event.error;
  if (typeof error === "string") return error;
  if (error && typeof error === "object") return JSON.stringify(error);
  return undefined;
}

function toolEventName(event: ToolProgressEvent): string {
  return typeof (event as { function?: { name?: unknown } }).function?.name === "string"
    ? String((event as { function?: { name?: unknown } }).function?.name)
    : typeof event.name === "string"
      ? event.name
      : "";
}

function cliRunFromArguments(
  argsObject: unknown,
  options: { key: string; status: CliRunStatus; error?: string },
): CliRunSummary {
  if (!argsObject || typeof argsObject !== "object" || Array.isArray(argsObject)) {
    return {
      key: options.key,
      name: "cli",
      args: [],
      json: false,
      status: options.status,
      error: options.error,
    };
  }
  const record = argsObject as Record<string, unknown>;
  const appName = typeof record.name === "string" && record.name.trim()
    ? record.name.trim()
    : "cli";
  const rawArgs = Array.isArray(record.args) ? record.args : [];
  const cliArgs = rawArgs.filter((item): item is string => typeof item === "string");
  return {
    key: options.key,
    name: appName,
    args: cliArgs,
    json: record.json === true || record.json === "true",
    workingDir: typeof record.working_dir === "string" ? record.working_dir : undefined,
    status: options.status,
    error: options.error,
  };
}

function cliRunFromEvent(event: ToolProgressEvent): CliRunSummary | null {
  const name = toolEventName(event);
  if (!CLI_RUN_TOOL_NAMES.has(name)) return null;
  const argsObject = parseToolEventArguments(event);
  const key = event.call_id ? `call:${event.call_id}` : `${name}:${JSON.stringify(argsObject)}`;
  return cliRunFromArguments(argsObject, {
    key,
    status: cliRunStatusFromPhase(event.phase),
    error: cliRunError(event),
  });
}

function cliRunMapByTraceLine(message: UIMessage): Map<string, CliRunSummary> {
  const runsByLine = new Map<string, CliRunSummary>();
  for (const event of message.toolEvents ?? []) {
    const run = cliRunFromEvent(event);
    if (!run) continue;
    const line = formatToolCallTrace(event);
    if (!line) continue;
    const key = canonicalToolTrace(line);
    runsByLine.set(key, mergeCliRun(runsByLine.get(key), run));
  }
  return runsByLine;
}

function mergeCliRun(existing: CliRunSummary | undefined, incoming: CliRunSummary): CliRunSummary {
  if (!existing) return incoming;
  return CLI_RUN_STATUS_RANK[incoming.status] >= CLI_RUN_STATUS_RANK[existing.status]
    ? { ...existing, ...incoming }
    : existing;
}

function collectCliRuns(messages: UIMessage[]): CliRunSummary[] {
  const runsByKey = new Map<string, CliRunSummary>();
  for (const message of messages) {
    if (message.kind !== "trace") continue;
    let hasStructuredCliRun = false;
    for (const event of message.toolEvents ?? []) {
      const run = cliRunFromEvent(event);
      if (!run) continue;
      hasStructuredCliRun = true;
      runsByKey.set(run.key, mergeCliRun(runsByKey.get(run.key), run));
    }
    if (hasStructuredCliRun) continue;
    for (const line of traceLines(message)) {
      const run = parseCliRunTrace(line);
      if (!run || runsByKey.has(run.key)) continue;
      runsByKey.set(run.key, run);
    }
  }
  return [...runsByKey.values()];
}

function mcpRunFromToolName(
  toolName: string,
  argsObject: unknown,
  options: {
    key: string;
    status: McpRunStatus;
    error?: string;
    event?: ToolProgressEvent;
  },
): McpRunSummary | null {
  const match = MCP_TOOL_NAME_RE.exec(toolName);
  if (!match) return null;
  const presetName = match[1].toLowerCase();
  const percent = options.event
    ? progressPercent(options.event.progress, options.event.total)
    : null;
  const message = options.event && typeof options.event.message === "string"
    && options.event.message.trim()
    ? options.event.message.trim()
    : undefined;
  return {
    key: options.key,
    presetName,
    displayName: titleFromPresetName(presetName),
    toolName: match[2],
    args: argsObject,
    status: options.status,
    error: options.error,
    ...(options.event?.result !== undefined ? { result: options.event.result } : {}),
    ...(message ? { progressMessage: message } : {}),
    ...(percent !== null ? { progressPercent: percent } : {}),
  };
}

function parseMcpRunTrace(line: string, status: McpRunStatus = "running"): McpRunSummary | null {
  const match = /^([a-z0-9_-]+)\((.*)\)$/i.exec(line.trim());
  if (!match || !MCP_TOOL_NAME_RE.test(match[1])) return null;
  const argsText = match[2].trim();
  let argsObject: unknown = {};
  if (argsText) {
    try {
      argsObject = JSON.parse(argsText);
    } catch {
      argsObject = argsText;
    }
  }
  return mcpRunFromToolName(match[1], argsObject, { key: line, status });
}

function mcpRunFromEvent(event: ToolProgressEvent): McpRunSummary | null {
  const name = toolEventName(event);
  if (!MCP_TOOL_NAME_RE.test(name)) return null;
  const argsObject = parseToolEventArguments(event);
  const key = event.call_id ? `call:${event.call_id}` : `${name}:${JSON.stringify(argsObject)}`;
  return mcpRunFromToolName(name, argsObject, {
    key,
    status: cliRunStatusFromPhase(event.phase),
    error: cliRunError(event),
    event,
  });
}

function mcpRunMapByTraceLine(message: UIMessage): Map<string, McpRunSummary> {
  const runsByLine = new Map<string, McpRunSummary>();
  for (const event of message.toolEvents ?? []) {
    const run = mcpRunFromEvent(event);
    if (!run) continue;
    const line = formatToolCallTrace(event);
    if (!line) continue;
    const key = canonicalToolTrace(line);
    runsByLine.set(key, mergeMcpRun(runsByLine.get(key), run));
  }
  return runsByLine;
}

function mergeMcpRun(existing: McpRunSummary | undefined, incoming: McpRunSummary): McpRunSummary {
  if (!existing) return incoming;
  return MCP_RUN_STATUS_RANK[incoming.status] >= MCP_RUN_STATUS_RANK[existing.status]
    ? { ...existing, ...incoming }
    : existing;
}

function collectMcpRuns(messages: UIMessage[]): McpRunSummary[] {
  const runsByKey = new Map<string, McpRunSummary>();
  for (const message of messages) {
    if (message.kind !== "trace") continue;
    let hasStructuredMcpRun = false;
    for (const event of message.toolEvents ?? []) {
      const run = mcpRunFromEvent(event);
      if (!run) continue;
      hasStructuredMcpRun = true;
      runsByKey.set(run.key, mergeMcpRun(runsByKey.get(run.key), run));
    }
    if (hasStructuredMcpRun) continue;
    for (const line of traceLines(message)) {
      const run = parseMcpRunTrace(line);
      if (!run || runsByKey.has(run.key)) continue;
      runsByKey.set(run.key, run);
    }
  }
  return [...runsByKey.values()];
}

function displayCliArg(arg: string): string {
  return /\s/.test(arg) ? JSON.stringify(arg) : arg;
}

function formatCliArgs(run: CliRunSummary): string {
  const args = [...(run.json ? ["--json"] : []), ...run.args].map(displayCliArg);
  return args.join(" ");
}

function fileEditCallKey(edit: UIFileEdit): string {
  if (edit.call_id && edit.path) return `${edit.call_id}|${edit.tool}|${edit.path}`;
  if (edit.call_id) return `${edit.call_id}|${edit.tool}`;
  return `${edit.tool}|${edit.path}`;
}

function latestFileEditEvents(edits: UIFileEdit[]): UIFileEdit[] {
  const order: string[] = [];
  const byKey = new Map<string, UIFileEdit>();
  for (const edit of edits) {
    const key = fileEditCallKey(edit);
    if (!byKey.has(key)) order.push(key);
    byKey.set(key, edit);
  }
  return order.map((key) => byKey.get(key)).filter(Boolean) as UIFileEdit[];
}

/** Keep each edit at the point where its call first appeared. Later lifecycle
 * events update that row in place instead of moving completed edits to the end. */
function summarizeFileEditsByMessage(
  messages: UIMessage[],
  active: boolean,
): Map<string, FileEditSummary[]> {
  const messageByEdit = new Map<string, string>();
  const edits: UIFileEdit[] = [];
  for (const message of messages) {
    for (const edit of message.fileEdits ?? []) {
      const key = fileEditCallKey(edit);
      if (!messageByEdit.has(key)) messageByEdit.set(key, message.id);
      edits.push(edit);
    }
  }

  const grouped = new Map<string, FileEditSummary[]>();
  for (const edit of summarizeFileEdits(edits, active)) {
    const messageId = messageByEdit.get(edit.key);
    if (!messageId) continue;
    const group = grouped.get(messageId) ?? [];
    group.push(edit);
    grouped.set(messageId, group);
  }
  return grouped;
}

function summarizeFileEdits(edits: UIFileEdit[], active: boolean): FileEditSummary[] {
  return latestFileEditEvents(edits).flatMap((edit) => {
    const editing = active && edit.status === "editing";
    const failed = edit.status === "error";
    if (!edit.path && edit.pending && !editing) return [];
    if (!edit.path && !editing && !failed) return [];

    const status: UIFileEdit["status"] = editing
      ? "editing"
      : failed
        ? "error"
        : "done";
    const binary = !!edit.binary;
    return [{
      key: fileEditCallKey(edit),
      path: edit.path || "",
      absolute_path: edit.absolute_path,
      added: binary ? 0 : edit.added,
      deleted: binary ? 0 : edit.deleted,
      approximate: active && !!edit.approximate,
      binary,
      status,
      operation: edit.operation,
      pending: !!edit.pending && !edit.path,
      error: edit.error,
      diff: edit.diff,
    }];
  });
}

function CliRunGroup({
  runs,
  active,
  cliAppsByName,
}: {
  runs: CliRunSummary[];
  active: boolean;
  cliAppsByName: Map<string, CliAppInfo>;
}) {
  if (runs.length === 0) return null;
  return (
    <>
      {runs.map((run) => (
        <CliRunRow
          key={run.key}
          run={run}
          active={active}
          app={cliAppsByName.get(run.name.toLowerCase())}
        />
      ))}
    </>
  );
}

function CliRunRow({ run, active, app }: { run: CliRunSummary; active: boolean; app?: CliAppInfo }) {
  const rawArgs = formatCliArgs(run);
  const args = compactActivityPath(redactShellCommand(rawArgs));
  const failed = run.status === "error";
  const rowActive = active && run.status === "running";
  const color = failed ? "#DC2626" : app?.brand_color || "#0891B2";
  const logoUrls = useMemo(() => logoFallbackUrls(app?.logo_url), [app?.logo_url]);
  const { logoUrl, onLogoError, onLogoLoad } = useLogoFallback(logoUrls);
  const displayName = app?.display_name || titleFromPresetName(run.name);
  const action = failed ? "Could not use" : rowActive ? "Using" : "Used";
  const label = `${action} ${displayName}${args ? ` · ${args}` : ""}`;
  const detail: ActivityDetailContent = {
    ...(rawArgs ? { command: `${run.name} ${rawArgs}` } : {}),
    ...(run.workingDir ? { fields: [{ label: "working dir", value: compactActivityPath(run.workingDir), mono: true }] } : {}),
    ...(run.error ? { error: run.error } : {}),
  };
  const hasDetails = hasActivityDetailContent(detail);

  return (
    <ActivityDisclosureStep
      active={rowActive}
      tone={failed ? "error" : rowActive ? "active" : run.status === "done" ? "success" : "neutral"}
      label={label}
      hasDetails={hasDetails}
      marker={(
        <span
          data-testid={`activity-cli-logo-${run.name.toLowerCase()}`}
          className={cn(
            "grid h-4 w-4 shrink-0 place-items-center overflow-hidden rounded-mark border text-[6.5px] font-semibold text-white",
            rowActive && "animate-pulse",
          )}
          style={{
            borderColor: alphaColor(color, 22),
            backgroundColor: logoUrl ? "hsl(var(--background))" : color,
            boxShadow: rowActive ? `0 0 0 3px ${alphaColor(color, 9)}` : undefined,
          }}
          aria-hidden
        >
          {logoUrl ? (
            <img
              src={logoUrl}
              alt=""
              decoding="async"
              loading="lazy"
              className="h-[78%] w-[78%] object-contain"
              onLoad={onLogoLoad}
              onError={onLogoError}
            />
          ) : app ? (
            cliAppInitials(app).slice(0, 2)
          ) : (
            <Terminal className="h-3 w-3" aria-hidden />
          )}
        </span>
      )}
    >
      {hasDetails ? <ActivityDetailPanel detail={detail} scrollable={false} /> : null}
    </ActivityDisclosureStep>
  );
}

function McpRunGroup({
  runs,
  active,
  mcpPresetsByName,
}: {
  runs: McpRunSummary[];
  active: boolean;
  mcpPresetsByName: Map<string, McpPresetInfo>;
}) {
  if (runs.length === 0) return null;
  return (
    <>
      {runs.map((run) => (
        <McpRunRow
          key={run.key}
          run={run}
          active={active}
          preset={mcpPresetsByName.get(run.presetName.toLowerCase())}
        />
      ))}
    </>
  );
}

function McpRunRow({ run, active, preset }: { run: McpRunSummary; active: boolean; preset?: McpPresetInfo }) {
  const failed = run.status === "error";
  const rowActive = active && run.status === "running";
  const color = failed ? "#DC2626" : preset?.brand_color || "#6D5DF6";
  const logoUrls = useMemo(() => logoFallbackUrls(preset?.logo_url), [preset?.logo_url]);
  const { logoUrl, onLogoError, onLogoLoad } = useLogoFallback(logoUrls);
  const displayName = preset?.display_name || run.displayName;
  const activity = describeMcpActivity(
    run.toolName,
    run.args,
    failed ? "error" : rowActive ? "running" : "done",
  );
  const label = `${activity.action}${activity.target ? ` ${activity.target}` : ""} · ${displayName}`;
  const liveLabel = rowActive
    ? [
        label,
        run.progressMessage,
        run.progressPercent !== undefined ? `${run.progressPercent}%` : undefined,
      ].filter(Boolean).join(" · ")
    : label;
  const fields = formatDetailFieldsFromArgs(run.args);
  const resultText = formatDetailResult(run.result);
  const detail: ActivityDetailContent = {
    ...(fields.length > 0 ? { fields } : {}),
    ...(run.error ? { error: run.error } : {}),
    ...(resultText ? { result: resultText } : {}),
  };
  const hasDetails = hasActivityDetailContent(detail);

  return (
    <ActivityDisclosureStep
      active={rowActive}
      tone={failed ? "error" : rowActive ? "active" : run.status === "done" ? "success" : "neutral"}
      label={liveLabel}
      hasDetails={hasDetails}
      description={rowActive && run.progressPercent !== undefined ? (
        <LiveProgressBar percent={run.progressPercent} color={color} />
      ) : undefined}
      marker={(
        <span
          data-testid={`activity-mcp-logo-${run.presetName.toLowerCase()}`}
          className={cn(
            "grid h-4 w-4 shrink-0 place-items-center overflow-hidden rounded-mark border text-[6.5px] font-semibold text-white",
            rowActive && "animate-pulse",
          )}
          style={{
            borderColor: alphaColor(color, 22),
            backgroundColor: logoUrl ? "hsl(var(--background))" : color,
            boxShadow: rowActive ? `0 0 0 3px ${alphaColor(color, 9)}` : undefined,
          }}
          aria-hidden
        >
          {logoUrl ? (
            <img
              src={logoUrl}
              alt=""
              decoding="async"
              loading="lazy"
              className="h-[78%] w-[78%] object-contain"
              onLoad={onLogoLoad}
              onError={onLogoError}
            />
          ) : preset ? (
            mcpPresetInitials(preset).slice(0, 2)
          ) : (
            <Server className="h-3 w-3" aria-hidden />
          )}
        </span>
      )}
    >
      {hasDetails ? <ActivityDetailPanel detail={detail} scrollable={false} /> : null}
    </ActivityDisclosureStep>
  );
}

function LiveProgressBar({ percent, color }: { percent: number; color: string }) {
  const clamped = Math.min(100, Math.max(0, percent));
  return (
    <span
      role="progressbar"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={clamped}
      data-testid="activity-progress-bar"
      className="flex items-center gap-2"
    >
      <span
        aria-hidden
        className="h-1 min-w-0 flex-1 overflow-hidden rounded-full bg-muted-foreground/15"
      >
        <span
          className="block h-full rounded-full transition-[width] duration-300 ease-out motion-reduce:transition-none"
          style={{ width: `${clamped}%`, backgroundColor: color }}
        />
      </span>
      <span className="shrink-0 text-[11px] tabular-nums text-muted-foreground/70">
        {clamped}%
      </span>
    </span>
  );
}

function alphaColor(color: string, percent: number): string {
  if (/^#[0-9a-f]{6}$/i.test(color)) {
    const alpha = Math.round((percent / 100) * 255)
      .toString(16)
      .padStart(2, "0");
    return `${color}${alpha}`;
  }
  return `color-mix(in srgb, ${color} ${percent}%, transparent)`;
}
