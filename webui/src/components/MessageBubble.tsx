import { HarnessBadge } from "@/components/thread/HarnessBadge";
import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ComponentPropsWithoutRef,
  type ReactNode,
} from "react";
import {
  Bot,
  Check,
  ChevronRight,
  CircleAlert,
  TriangleAlert,
  Copy,
  FileText,
  ImageIcon,
  Loader2,
  Quote,
  Square,
  Wrench,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import { AttachmentTile } from "@/components/AttachmentTile";
import { SessionHandleLabel } from "@/components/SessionHandleLabel";
import { ImageLightbox } from "@/components/ImageLightbox";
import { MarkdownText } from "@/components/MarkdownText";
import { SlashCommandText } from "@/components/SlashCommandText";
import { ReasoningRow } from "@/components/thread/activity/ReasoningRow";
import { ContextCompactionNotice } from "@/components/thread/ContextCompactionNotice";
import { SubagentStatus, subagentTaskLabel } from "@/components/thread/SubagentStatus";
import { formatWorkDuration } from "@/components/thread/working-status";
import { UserMessageText } from "@/components/UserMessageText";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { useMediaQuery } from "@/hooks/useMediaQuery";
import { cn } from "@/lib/utils";
import { copyTextToClipboard } from "@/lib/clipboard";
import {
  fmtDateTime,
  formatMessageEndTime,
} from "@/lib/format";
import { toMediaAttachment } from "@/lib/media";
import { matchingSlashCommand } from "@/lib/slash-command";
import { sessionHandleColor } from "@/lib/session-handle";
import { parseQuotedUserMessage } from "@/lib/user-message-quote";
import type {
  CliAppInfo,
  McpPresetInfo,
  SlashCommand,
  UICliAppAttachment,
  UIMcpPresetAttachment,
  UIImage,
  UIMediaAttachment,
  UIMessage,
  DelegatedChildReference,
  MessageDeliveryErrorKind,
  MessageDeliveryStatus,
} from "@/lib/types";

interface MessageBubbleProps {
  message: UIMessage;
  /** The containing agent turn has not received turn_end yet. */
  isTurnStreaming?: boolean;
  /** Avoid reserving an empty footer slot under intermediate assistant updates while streaming. */
  suppressReservedFooter?: boolean;
  /** Completely hide the assistant footer (Copy, Fork, timestamp, and reserved space). */
  hideFooter?: boolean;
  /** Reveal this completed assistant body when its conversation enters history. */
  revealOnHistoryEntry?: boolean;
  /** When false, hide this message's copy button. Default true. */
  showCopyAction?: boolean;
  cliApps?: CliAppInfo[];
  mcpPresets?: McpPresetInfo[];
  slashCommands?: SlashCommand[];
  onOpenFilePreview?: (path: string) => void;
  onRetryMessage?: () => void;
  onForkFromHere?: () => void;
  onOpenChildHistory?: (child: DelegatedChildReference, trigger: HTMLButtonElement) => void;
  delegatedStatusAvailable?: boolean;
}

export function DelegatedChildRow({
  child,
  onOpen,
  statusAvailable,
}: {
  child: DelegatedChildReference;
  onOpen?: (child: DelegatedChildReference, trigger: HTMLButtonElement) => void;
  statusAvailable: boolean;
}) {
  const { t } = useTranslation();
  const taskLabel = subagentTaskLabel(child);
  const id = useId();
  const resultId = `${id}-result`;
  const statusId = `${id}-status`;
  const [expandedRun, setExpandedRun] = useState<string | null>(null);
  const run = JSON.stringify([child.child_id, child.run_sequence, child.child_run_id]);
  const expanded = expandedRun === run;
  const settled = child.history_kind === "summary" || [
    "completed", "failed", "stopped", "refused", "uncertain", "interrupted",
  ].includes(child.state);
  const result = settled ? child.result_summary : null;
  const resultAction = expanded
    ? t("thread.delegatedChild.hideResult", "Hide result")
    : t("thread.delegatedChild.showResult", "Show result");
  return (
    <section
      className="my-1 max-w-[46rem] rounded-control outline-none data-[jump-highlighted=true]:bg-primary/5 data-[jump-highlighted=true]:ring-2 data-[jump-highlighted=true]:ring-primary/40"
      data-delegated-child={child.child_id}
      aria-label={taskLabel.short}
      tabIndex={-1}
    >
      <div className="flex min-w-0 items-center">
        <button
          type="button"
          className="flex min-h-11 min-w-0 flex-1 items-center gap-x-2 rounded-control px-2 py-1 text-start text-[13px] transition-colors enabled:hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default"
          onClick={(event) => onOpen?.(child, event.currentTarget)}
          disabled={!onOpen}
          aria-describedby={statusId}
          aria-label={t("thread.delegatedChild.inspectTask", {
            task: taskLabel.short,
            defaultValue: "Inspect {{task}} activity",
          })}
        >
          <Bot aria-hidden className="size-4 shrink-0 text-muted-foreground" />
          <span className="min-w-0 flex-1 truncate font-medium" title={taskLabel.full}>{taskLabel.short}</span>
          <span id={statusId} className="flex min-w-0 items-center gap-x-1 whitespace-nowrap sm:gap-x-2">
            <HarnessBadge harness={child.harness} />
            <SubagentStatus child={child} available={statusAvailable} compact />
            {settled && child.duration_ms !== undefined ? (
              <span className="shrink-0 text-xs tabular-nums text-muted-foreground">{formatWorkDuration(child.duration_ms)}</span>
            ) : null}
            {settled && child.step_count !== undefined ? (
              <span className="hidden shrink-0 text-xs tabular-nums text-muted-foreground sm:inline">
                {t("thread.delegatedChild.stepCount", { count: child.step_count, defaultValue: "{{count}} steps" })}
              </span>
            ) : null}
          </span>
          {onOpen ? <ChevronRight aria-hidden className="size-4 shrink-0 text-muted-foreground rtl:rotate-180" /> : null}
        </button>
        {result ? (
          <button
            type="button"
            aria-label={resultAction}
            title={resultAction}
            aria-expanded={expanded}
            aria-controls={resultId}
            className="inline-flex size-11 shrink-0 items-center justify-center rounded-control text-muted-foreground hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring aria-expanded:text-foreground"
            onClick={() => setExpandedRun(expanded ? null : run)}
          >
            <FileText aria-hidden className="size-4" />
          </button>
        ) : null}
      </div>
      {result ? (
        <div id={resultId} hidden={!expanded} className="ms-8 border-s border-border/60 py-2 ps-3 pe-2 text-xs">
          {expanded ? <MarkdownText>{result}</MarkdownText> : null}
        </div>
      ) : null}
    </section>
  );
}

function ForkArrowIcon({ className }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden
    >
      <path d="M16 3h5v5" />
      <path d="M8 3H3v5" />
      <path d="m21 3-7.536 7.536A5 5 0 0 0 12 14.07V21" />
      <path d="m3 3 7.536 7.536A5 5 0 0 1 12 14.07V15" />
    </svg>
  );
}

type MessageTimestampProps = Omit<
  ComponentPropsWithoutRef<"time">,
  "dateTime" | "title"
> & {
  timestamp: number;
  tooltipLabel: string;
};

function MessageTimestamp({
  timestamp,
  tooltipLabel,
  className,
  children,
  ...props
}: MessageTimestampProps) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <time
          {...props}
          dateTime={new Date(timestamp).toISOString()}
          tabIndex={0}
          className={cn(
            "cursor-help text-[11px] leading-none text-muted-foreground/70 tabular-nums",
            "focus-visible:rounded-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
            className,
          )}
        >
          {children}
        </time>
      </TooltipTrigger>
      <TooltipContent side="top" align="center">{tooltipLabel}</TooltipContent>
    </Tooltip>
  );
}

function MessageCopyButton({ content }: { content: string }) {
  const { t } = useTranslation();
  const [copied, setCopied] = useState(false);
  const copyResetRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyResetRef.current !== null) {
        window.clearTimeout(copyResetRef.current);
      }
    };
  }, []);

  const onCopy = useCallback(() => {
    void copyTextToClipboard(content).then((ok) => {
      if (!ok) return;
      setCopied(true);
      if (copyResetRef.current !== null) {
        window.clearTimeout(copyResetRef.current);
      }
      copyResetRef.current = window.setTimeout(() => {
        setCopied(false);
        copyResetRef.current = null;
      }, 1_500);
    });
  }, [content]);

  const label = copied ? t("message.copiedReply") : t("message.copyReply");
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          onClick={onCopy}
          aria-label={label}
          className={cn(
            "touch-target inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full",
            "transition-colors hover:bg-muted/55 hover:text-foreground",
            "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
          )}
        >
          {copied ? (
            <Check className="h-4 w-4" aria-hidden />
          ) : (
            <Copy className="h-4 w-4" aria-hidden />
          )}
        </button>
      </TooltipTrigger>
      <TooltipContent side="top" align="center">{label}</TooltipContent>
    </Tooltip>
  );
}

function deliveryErrorCopy(
  kind: MessageDeliveryErrorKind | undefined,
  t: (key: string) => string,
): { title: string; body: string } {
  switch (kind) {
    case "message_too_big":
      return {
        title: t("errors.messageTooBig.title"),
        body: t("errors.messageTooBig.body"),
      };
    case "full_access_unavailable":
      return {
        title: t("errors.fullAccessUnavailable.title"),
        body: t("errors.fullAccessUnavailable.body"),
      };
    case "workspace_scope_rejected":
      return {
        title: t("errors.workspaceScopeRejected.title"),
        body: t("errors.workspaceScopeRejected.body"),
      };
    case "admission_unknown":
      return {
        title: t("message.delivery.awaitingConfirmation"),
        body: t("message.delivery.unconfirmedBody"),
      };
    case "connection_closed":
      return {
        title: t("errors.connectionClosed.title"),
        body: t("errors.connectionClosed.body"),
      };
    case "session_recovery_required":
      return {
        title: t("errors.sessionRecoveryRequired.title"),
        body: t("errors.sessionRecoveryRequired.body"),
      };
    case "turn_rejected":
    case undefined:
      return {
        title: t("errors.turnRejected.title"),
        body: t("errors.turnRejected.body"),
      };
    default: {
      const _exhaustive: never = kind;
      return { title: String(_exhaustive), body: "" };
    }
  }
}

const SENDING_STATUS_DELAY_MS = 1_500;
const CONFIRMATION_WARNING_DELAY_MS = 15_000;

function UserDeliveryStatus({
  status,
  errorKind,
  sentAt,
  onRetry,
}: {
  status: MessageDeliveryStatus | undefined;
  errorKind: MessageDeliveryErrorKind | undefined;
  sentAt: number;
  onRetry?: () => void;
}) {
  const { t } = useTranslation();
  const finePointer = useMediaQuery("(hover: hover) and (pointer: fine)", true);
  const [now, setNow] = useState(Date.now);
  const elapsed = Math.max(0, now - sentAt);
  const waiting = status === "sending" || status === "unknown";
  const delay = status === "sending" && elapsed < SENDING_STATUS_DELAY_MS
    ? SENDING_STATUS_DELAY_MS
    : CONFIRMATION_WARNING_DELAY_MS;

  useEffect(() => {
    if (!waiting || elapsed >= delay) return;
    const timer = window.setTimeout(() => setNow(Date.now()),
      Math.max(0, sentAt + delay - Date.now()));
    return () => window.clearTimeout(timer);
  }, [waiting, elapsed, delay, sentAt]);

  if (!waiting && status !== "failed") return null;
  if (status === "sending" && elapsed < CONFIRMATION_WARNING_DELAY_MS) {
    if (elapsed < SENDING_STATUS_DELAY_MS) return null;
    return (
      <span role="status" className="inline-flex items-center text-muted-foreground">
        <Loader2 className="h-3.5 w-3.5 motion-safe:animate-spin" aria-hidden />
        <span className="sr-only">{t("message.delivery.sending")}</span>
      </span>
    );
  }

  if (errorKind === "session_recovery_required" || errorKind === "full_access_unavailable") {
    const { title, body } = deliveryErrorCopy(errorKind, t);
    return (
      <div role="alert" className="max-w-72 break-words text-right text-[12px] leading-4 text-destructive">
        <p className="font-medium">{title}</p>
        <p>{body}</p>
      </div>
    );
  }

  if (waiting) {
    if (elapsed < CONFIRMATION_WARNING_DELAY_MS) return null;
    const label = t("message.delivery.awaitingConfirmation");
    const { title, body } = deliveryErrorCopy(errorKind ?? "admission_unknown", t);
    const trigger = (
      <button
        type="button"
        aria-label={label}
        className={cn(
          "touch-target inline-flex h-8 w-8 items-center justify-center rounded-full",
          "text-[12px] leading-4 text-amber-700 transition-colors hover:text-amber-800",
          "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
          "dark:text-amber-300 dark:hover:text-amber-200",
        )}
      >
        <TriangleAlert className="h-4 w-4" aria-hidden />
      </button>
    );
    const details = (
      <>
        <p className="font-medium text-popover-foreground">{title}</p>
        <p className="mt-1 leading-relaxed text-muted-foreground">{body}</p>
      </>
    );
    return (
      <>
        {finePointer ? (
          <Tooltip>
            <TooltipTrigger asChild>{trigger}</TooltipTrigger>
            <TooltipContent
              side="top"
              align="end"
              className="max-w-72 px-3 py-2.5 text-left"
            >
              {details}
            </TooltipContent>
          </Tooltip>
        ) : (
          <Popover>
            <PopoverTrigger asChild>{trigger}</PopoverTrigger>
            <PopoverContent
              side="top"
              align="end"
              className="max-w-72 px-3 py-2.5 text-left"
            >
              {details}
            </PopoverContent>
          </Popover>
        )}
        <span role="status" aria-live="polite" className="sr-only">
          {label}. {title}. {body}
        </span>
      </>
    );
  }

  const label = t("message.delivery.failed");
  const { title, body } = deliveryErrorCopy(errorKind, t);
  return (
    <>
      <Tooltip>
        <TooltipTrigger asChild>
          <button
            type="button"
            aria-label={`${label}: ${title}`}
            className={cn(
              "inline-flex items-center gap-1 rounded-sm text-[12px] leading-none",
              "text-destructive/80 transition-colors hover:text-destructive",
              "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
              "dark:text-red-400/80 dark:hover:text-red-400",
            )}
          >
            <CircleAlert className="h-3.5 w-3.5" aria-hidden />
            {label}
          </button>
        </TooltipTrigger>
        <TooltipContent
          side="top"
          align="end"
          className="max-w-72 px-3 py-2.5 text-left"
        >
          <p className="font-medium text-popover-foreground">{title}</p>
          <p className="mt-1 leading-relaxed text-muted-foreground">{body}</p>
        </TooltipContent>
      </Tooltip>
      {onRetry ? (
        <button type="button" onClick={onRetry}
          className="touch-target h-8 rounded-control px-2 text-xs font-medium text-foreground hover:bg-muted">
          {t("common.retry", { defaultValue: "Retry" })}
        </button>
      ) : null}
      <span role="alert" aria-live="assertive" className="sr-only">
        {title}. {body}
      </span>
    </>
  );
}

function IncomingSessionMessage({
  message,
  showCopyAction,
  onOpenFilePreview,
}: {
  message: UIMessage;
  showCopyAction: boolean;
  onOpenFilePreview?: (path: string) => void;
}) {
  const handle = message.sessionMessage!.session;
  const color = sessionHandleColor(handle.id);
  const createdAtLabel = message.timestampAvailable === false
    ? ""
    : formatMessageEndTime(message.createdAt);
  const handleName = `@${handle.name}`;

  return (
    <div
      data-session-message
      className="group w-full text-[14px]"
      style={{ lineHeight: "var(--cjk-line-height)" }}
    >
      <div
        className="min-w-0 rounded-es-[16px] border-s-2 bg-background pb-1 ps-2.5"
        style={{ borderInlineStartColor: color }}
      >
        <div className="mb-1.5 flex items-center text-[12px] text-muted-foreground">
          <SessionHandleLabel id={handle.id}>{handleName}</SessionHandleLabel>
        </div>
        <div data-assistant-selectable="true" className="min-w-0">
          <MarkdownText
            preserveStreamingLayout
            onOpenFilePreview={onOpenFilePreview}
            className="text-[14px] leading-[1.6]"
          >
            {message.content}
          </MarkdownText>
        </div>
      </div>
      {createdAtLabel || showCopyAction ? (
        <TooltipProvider delayDuration={220} skipDelayDuration={80}>
          <div
            className="mt-1 flex min-h-8 items-center gap-1.5 text-muted-foreground"
          >
            {showCopyAction ? <MessageCopyButton content={message.content} /> : null}
            {createdAtLabel ? (
              <MessageTimestamp
                timestamp={message.createdAt}
                tooltipLabel={fmtDateTime(message.createdAt)}
              >
                {createdAtLabel}
              </MessageTimestamp>
            ) : null}
          </div>
        </TooltipProvider>
      ) : null}
    </div>
  );
}

/** Render user turns as compact bubbles and assistant turns as document-like prose. */
export function MessageBubble({
  message,
  isTurnStreaming = false,
  suppressReservedFooter = false,
  hideFooter = false,
  revealOnHistoryEntry = false,
  showCopyAction = true,
  cliApps = [],
  mcpPresets = [],
  slashCommands = [],
  onOpenFilePreview,
  onRetryMessage,
  onForkFromHere,
  onOpenChildHistory,
  delegatedStatusAvailable = true,
}: MessageBubbleProps) {
  const { t } = useTranslation();
  const mentionCliApps = useMemo(
    () => mergeCliMentionApps(cliApps, message.cliApps),
    [cliApps, message.cliApps],
  );
  const mentionMcpPresets = useMemo(
    () => mergeMcpMentionPresets(mcpPresets, message.mcpPresets),
    [mcpPresets, message.mcpPresets],
  );

  if (message.kind === "delegated_child" && message.delegatedChild) {
    return (
      <DelegatedChildRow
        child={message.delegatedChild}
        onOpen={onOpenChildHistory}
        statusAvailable={delegatedStatusAvailable}
      />
    );
  }

  if (message.kind === "compaction" && message.compaction) {
    return <ContextCompactionNotice compaction={message.compaction} />;
  }

  if (message.kind === "run_stopped") {
    return (
      <div role="status" className="flex items-center gap-2 py-1 text-xs font-medium text-muted-foreground">
        <Square className="size-3 fill-current" aria-hidden />
        {t("thread.runStopped", { defaultValue: "Run stopped" })}
      </div>
    );
  }

  if (message.kind === "trace") {
    return <TraceGroup message={message} />;
  }

  if (message.role === "user" && message.sessionMessage) {
    return (
      <IncomingSessionMessage
        message={message}
        showCopyAction={showCopyAction}
        onOpenFilePreview={onOpenFilePreview}
      />
    );
  }

  if (message.role === "user") {
    const images = message.images ?? [];
    const media = message.media ?? [];
    const hasImages = images.length > 0;
    const hasMedia = media.length > 0;
    const parsedMessage = parseQuotedUserMessage(message.content);
    const userContent = parsedMessage.content;
    const hasText = userContent.trim().length > 0;
    const showDeliveryStatus =
      message.deliveryStatus === "sending"
      || message.deliveryStatus === "failed"
      || message.deliveryStatus === "unknown";
    const createdAtLabel = message.timestampAvailable === false
      ? ""
      : formatMessageEndTime(message.createdAt);
    const showCreatedAt = createdAtLabel.length > 0;
    const createdAtTitle = showCreatedAt ? fmtDateTime(message.createdAt) : "";
    const quotedContext = parsedMessage.quotedContext;
    const slashCommand = matchingSlashCommand(userContent, slashCommands);
    const messageText = slashCommand ? (
      <>
        <SlashCommandText command={slashCommand.command} />
        <UserMessageText
          text={userContent.slice(slashCommand.command.length)}
          cliApps={mentionCliApps}
          mcpPresets={mentionMcpPresets}
          sessionMentions={message.sessionMentions}
        />
      </>
    ) : (
      <UserMessageText
        text={userContent}
        cliApps={mentionCliApps}
        mcpPresets={mentionMcpPresets}
        sessionMentions={message.sessionMentions}
      />
    );
    return (
      <div className="group ml-auto flex max-w-[min(85%,36rem)] flex-col items-end gap-1.5">
        {message.source?.kind === "home" && (
          <span className="text-xs text-muted-foreground">{t("message.sentByHome", "Sent by Home")}</span>
        )}
        {hasImages ? <UserImages images={images} align="right" /> : null}
        {!hasImages && hasMedia ? (
          <MessageMedia media={media} align="right" />
        ) : null}
        {quotedContext ? (
          <UserQuotedContext
            text={quotedContext}
            label={t("thread.composer.quotedContext")}
          />
        ) : null}
        {hasText ? (
          <p
            className={cn(
              "ml-auto w-fit max-w-full min-w-0 rounded-floating px-4 py-2",
              "text-left text-[14px]/[1.6] whitespace-pre-wrap [overflow-wrap:anywhere]",
              "bg-secondary/70",
            )}
          >
            {messageText}
          </p>
        ) : null}
        {showDeliveryStatus || showCreatedAt || (hasText && showCopyAction) ? (
          <TooltipProvider delayDuration={220} skipDelayDuration={80}>
            <div className="flex min-h-8 items-center justify-end gap-1.5 text-muted-foreground">
              {showDeliveryStatus ? (
                <UserDeliveryStatus
                  sentAt={message.deliveryStartedAt ?? message.createdAt}
                  onRetry={onRetryMessage}
                  status={message.deliveryStatus}
                  errorKind={message.deliveryErrorKind}
                />
              ) : null}
              {showCreatedAt ? (
                <MessageTimestamp
                  data-message-created-at
                  timestamp={message.createdAt}
                  tooltipLabel={createdAtTitle}
                >
                  {createdAtLabel}
                </MessageTimestamp>
              ) : null}
              {hasText && showCopyAction ? <MessageCopyButton content={message.content} /> : null}
            </div>
          </TooltipProvider>
        ) : null}
      </div>
    );
  }

  const assistantContent = message.compactReply === "empty"
    ? t("thread.compaction.empty")
    : message.compactReply === "failed"
      ? t("thread.compaction.failed")
      : message.content;
  const empty = assistantContent.trim().length === 0;
  const media = message.media ?? [];
  const reasoning = message.role === "assistant" ? message.reasoning ?? "" : "";
  const reasoningStreaming = !!(message.role === "assistant" && message.reasoningStreaming);
  const hasReasoning = reasoning.length > 0 || reasoningStreaming;
  const automationSourceKind = message.source?.kind;
  const automationSourceName = message.source?.label?.trim();
  const automationSourceLabel = (
    automationSourceKind === "cron"
    || automationSourceKind === "local_trigger"
    || automationSourceKind === "trigger"
  )
    ? (automationSourceName || t("message.automationSourceFallback"))
    : "";
  const automationTriggeredLabel = t("message.automationTriggered");

  const showAssistantActions =
    message.role === "assistant" && !message.isStreaming && !isTurnStreaming && !empty;
  const showCopyButton = showCopyAction && showAssistantActions;
  const showForkButton = showAssistantActions && !!onForkFromHere;
  const forkLabel = t("message.forkFromHere");
  const completedAt = message.completedAt;
  const completedAtLabel =
    message.role === "assistant" && !message.isStreaming && message.timestampAvailable !== false
      ? formatMessageEndTime(completedAt)
      : "";
  const assistantTimestamp =
    message.timestampAvailable !== false
    && typeof completedAt === "number" && Number.isFinite(completedAt)
      ? completedAt
      : message.createdAt;
  const assistantTimestampLabel =
    message.role === "assistant"
    && !message.isStreaming
    && !isTurnStreaming
    && message.timestampAvailable !== false
      ? formatMessageEndTime(assistantTimestamp)
      : "";
  const showCompletedAt =
    completedAtLabel.length > 0
    && (!empty || hasReasoning || media.length > 0);
  const showAssistantTimestamp =
    assistantTimestampLabel.length > 0
    && (!empty || hasReasoning || media.length > 0);
  const assistantTimestampTitle = showAssistantTimestamp ? fmtDateTime(assistantTimestamp) : "";
  const showAutomationTrigger = showAssistantTimestamp && automationSourceLabel.length > 0;
  const showAssistantFooterRow =
    showCopyButton || showForkButton || showAssistantTimestamp;
  const showAssistantFooterSlot =
    !hideFooter
    && message.role === "assistant"
    && (!empty || hasReasoning || media.length > 0)
    && (showAssistantFooterRow || !suppressReservedFooter);
  return (
    <div className="w-full text-[14px]" style={{ lineHeight: "var(--cjk-line-height)" }}>
      {hasReasoning ? (
        <ReasoningBubble
          text={reasoning}
          streaming={reasoningStreaming}
          durationMs={message.latencyMs}
          hasBodyBelow={!empty}
        />
      ) : null}
      {empty && message.isStreaming && !hasReasoning ? (
        <ThinkingState />
      ) : empty && message.isStreaming ? null : (
        <>
          <div data-assistant-selectable={message.isStreaming ? undefined : "true"}>
            {/* A mode switch rebuilds Streamdown's subtree and moves the scroll anchor. */}
            <MarkdownText
              streaming={!!message.isStreaming}
              preserveStreamingLayout
              revealOnHistoryEntry={
                revealOnHistoryEntry
                && !isTurnStreaming
                && !message.isStreaming
                && message.compactReply === undefined
              }
              onOpenFilePreview={onOpenFilePreview}
              className="text-[14px] leading-[1.6]"
            >
              {assistantContent}
            </MarkdownText>
          </div>
          {media.length > 0 ? <MessageMedia media={media} align="left" /> : null}
        </>
      )}
      {showAssistantFooterSlot ? (
        <TooltipProvider delayDuration={220} skipDelayDuration={80}>
          <div
            data-assistant-footer
            data-state={showAssistantFooterRow ? "visible" : "reserved"}
            aria-hidden={showAssistantFooterRow ? undefined : true}
            className={cn(
              "mt-2 flex min-h-8 flex-wrap items-center gap-x-2 gap-y-1 text-muted-foreground [@media(pointer:coarse)]:min-h-11",
              "transition-opacity duration-300 ease-out motion-reduce:transition-none",
              showAssistantFooterRow
                ? "opacity-100"
                : "pointer-events-none opacity-0",
            )}
          >
            {showCopyButton ? (
              <MessageCopyButton content={assistantContent} />
            ) : null}
            {showForkButton ? (
              <Tooltip>
                <TooltipTrigger asChild>
                  <button
                    type="button"
                    onClick={onForkFromHere}
                    aria-label={forkLabel}
                    className={cn(
                      "touch-target inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full",
                      "transition-colors hover:bg-muted/55 hover:text-foreground",
                      "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                    )}
                  >
                    <ForkArrowIcon className="h-4 w-4" />
                  </button>
                </TooltipTrigger>
                <TooltipContent side="top" align="center">{forkLabel}</TooltipContent>
              </Tooltip>
            ) : null}
            {showAssistantTimestamp ? (
              <MessageTimestamp
                {...(showCompletedAt ? { "data-assistant-completed-at": true } : {})}
                data-message-timestamp
                timestamp={assistantTimestamp}
                tooltipLabel={assistantTimestampTitle}
              >
                {assistantTimestampLabel}
              </MessageTimestamp>
            ) : null}
            {showAutomationTrigger ? (
              <AutomationTriggerMeta
                label={automationTriggeredLabel}
                sourceLabel={automationSourceLabel}
              />
            ) : null}
          </div>
        </TooltipProvider>
      ) : null}
    </div>
  );
}

function UserQuotedContext({ text, label }: { text: string; label: string }) {
  return (
    <blockquote
      className={cn(
        "ml-auto flex w-fit max-w-full min-w-0 items-start gap-2 rounded-control",
        "border border-border/60 bg-muted/35 px-3 py-2 text-left text-muted-foreground",
      )}
      aria-label={label}
    >
      <Quote className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
      <p className="min-w-0 line-clamp-3 whitespace-pre-wrap text-[13px]/[1.45] [overflow-wrap:anywhere]">
        {text}
      </p>
    </blockquote>
  );
}

function AutomationTriggerMeta({ label, sourceLabel }: { label: string; sourceLabel: string }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span
          data-automation-trigger
          tabIndex={0}
          className={cn(
            "shrink-0 cursor-help text-[11px] leading-none text-muted-foreground/70 tabular-nums",
            "focus-visible:rounded-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
          )}
        >
          {label}
        </span>
      </TooltipTrigger>
      <TooltipContent side="top" align="center">{sourceLabel}</TooltipContent>
    </Tooltip>
  );
}

function mergeMcpMentionPresets(
  presets: McpPresetInfo[],
  attachments: UIMcpPresetAttachment[] | undefined,
): McpPresetInfo[] {
  if (!attachments?.length) return presets;
  const byName = new Map(presets.map((preset) => [preset.name.toLowerCase(), preset]));
  for (const attachment of attachments) {
    const name = attachment.name?.trim();
    if (!name) continue;
    const existing = byName.get(name.toLowerCase());
    byName.set(name.toLowerCase(), {
      name,
      display_name: attachment.display_name || existing?.display_name || name,
      category: attachment.category || existing?.category || "mcp",
      description: existing?.description || "",
      docs_url: existing?.docs_url || "",
      transport: attachment.transport || existing?.transport || "mcp",
      requires: existing?.requires || "",
      note: existing?.note || "",
      install_supported: existing?.install_supported ?? true,
      installed: true,
      configured: attachment.configured ?? existing?.configured ?? true,
      available: existing?.available ?? true,
      status: attachment.status || existing?.status || "configured",
      logo_url: attachment.logo_url ?? existing?.logo_url ?? null,
      brand_color: attachment.brand_color ?? existing?.brand_color ?? null,
      required_fields: existing?.required_fields || [],
      connection_summary: existing?.connection_summary || "",
    });
  }
  return Array.from(byName.values());
}

function mergeCliMentionApps(
  cliApps: CliAppInfo[],
  attachments: UICliAppAttachment[] | undefined,
): CliAppInfo[] {
  if (!attachments?.length) return cliApps;
  const byName = new Map(cliApps.map((app) => [app.name.toLowerCase(), app]));
  for (const attachment of attachments) {
    const name = attachment.name?.trim();
    if (!name) continue;
    const existing = byName.get(name.toLowerCase());
    byName.set(name.toLowerCase(), {
      name,
      display_name: attachment.display_name || existing?.display_name || name,
      category: attachment.category || existing?.category || "cli",
      description: existing?.description || "",
      requires: existing?.requires || "",
      source: existing?.source || "attached",
      entry_point: attachment.entry_point || existing?.entry_point || "",
      install_supported: existing?.install_supported ?? true,
      installed: true,
      available: existing?.available ?? true,
      status: existing?.status || "installed",
      logo_url: attachment.logo_url ?? existing?.logo_url ?? null,
      brand_color: attachment.brand_color ?? existing?.brand_color ?? null,
      skill_installed: existing?.skill_installed ?? true,
    });
  }
  return Array.from(byName.values());
}

function MessageMedia({
  media,
  align,
}: {
  media: UIMediaAttachment[];
  align: "left" | "right";
}) {
  if (media.length === 0) return null;
  const images: UIImage[] = [];
  const nonImages: UIMediaAttachment[] = [];
  for (const item of media) {
    const normalized = toMediaAttachment(item);
    if (normalized.kind === "image") {
      images.push({ url: normalized.url, name: normalized.name });
    } else {
      nonImages.push(normalized);
    }
  }

  return (
    <div
      className={cn(
        "mt-2 flex flex-wrap gap-2",
        align === "right" ? "justify-end" : "justify-start",
      )}
    >
      {images.length > 0 ? (
        <UserImages images={images} align={align} size={align === "left" ? "large" : "compact"} />
      ) : null}
      {nonImages.map((item, i) => (
        <AttachmentTile key={`${item.url ?? item.name ?? item.kind}-${i}`} attachment={item} />
      ))}
    </div>
  );
}

/**
 * Right-aligned preview row for images attached to a user turn.
 *
 * The URL is expected to be a self-contained ``data:`` URL (the Composer
 * hands the normalized base64 payload to the optimistic bubble so that the
 * preview survives React StrictMode double-mount — blob URLs would be
 * revoked by the Composer's cleanup before remount). Historical replays
 * have no URL (the backend strips data URLs before persisting), so we
 * render a labelled placeholder tile instead of a broken ``<img>``.
 */
function UserImages({
  images,
  align = "right",
  size = "compact",
}: {
  images: UIImage[];
  align?: "left" | "right";
  size?: "compact" | "large";
}) {
  const { t } = useTranslation();
  // Only real-URL images can open in the lightbox; historical-replay
  // placeholders (no URL) have nothing to zoom into.
  const viewableImages: UIImage[] = [];
  const originalToViewable = new Map<number, number>();
  for (let i = 0; i < images.length; i += 1) {
    const img = images[i];
    if (typeof img.url !== "string" || img.url.length === 0) continue;
    originalToViewable.set(i, viewableImages.length);
    viewableImages.push(img);
  }

  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null);
  const library = images.length > 1;
  const columns = library ? imageLibraryColumns(images.length) : 1;

  return (
    <>
      <div
        className={cn(
          library
            ? "grid w-full gap-2"
            : "flex flex-wrap items-end gap-2",
          size === "large" && "gap-3",
          library && (size === "large" ? "max-w-[34rem]" : "max-w-[21rem]"),
          align === "right" ? "ml-auto justify-end" : "mr-auto justify-start",
        )}
        style={library
          ? { gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }
          : undefined}
      >
        {images.map((img, i) => (
          <UserImageCell
            key={`${img.url ?? "placeholder"}-${i}`}
            image={img}
            size={size}
            layout={library ? "tile" : "natural"}
            placeholderLabel={t("message.imageAttachment")}
            openLabel={t("lightbox.open")}
            onOpen={
              originalToViewable.has(i)
                ? () => setLightboxIndex(originalToViewable.get(i)!)
                : undefined
            }
          />
        ))}
      </div>
      <ImageLightbox
        images={viewableImages}
        index={lightboxIndex}
        onIndexChange={setLightboxIndex}
        onOpenChange={(open) => {
          if (!open) setLightboxIndex(null);
        }}
      />
    </>
  );
}

/**
 * Keep multi-image turns compact. The media viewer is the place to inspect a
 * photo at full size, so the inline copy only needs a readable thumbnail grid.
 */
function imageLibraryColumns(count: number): number {
  if (count <= 3) return count;
  if (count <= 4) return 2;
  if (count <= 9) return 3;
  return 4;
}

function UserImageCell({
  image,
  size,
  layout = "natural",
  placeholderLabel,
  openLabel,
  onOpen,
}: {
  image: UIImage;
  size: "compact" | "large";
  layout?: "natural" | "tile";
  placeholderLabel: string;
  openLabel: string;
  onOpen?: () => void;
}) {
  const { t } = useTranslation();
  const hasUrl = typeof image.url === "string" && image.url.length > 0;
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [imageState, setImageState] = useState<"loading" | "ready" | "error">("loading");
  useLayoutEffect(() => {
    const node = imgRef.current;
    if (node && node.complete && node.naturalWidth > 0) {
      setImageState("ready");
      return;
    }
    setImageState("loading");
  }, [image.url]);
  const tileClasses = cn(
    "relative overflow-hidden border border-border/60 bg-muted/40",
    layout === "tile"
      ? "aspect-square w-full rounded-control"
      : size === "large"
        ? "w-[min(100%,34rem)] rounded-panel bg-transparent"
        : "h-24 w-24 rounded-control",
    "shadow-[0_6px_18px_-14px_rgba(0,0,0,0.45)]",
  );

  if (hasUrl && imageState !== "error") {
    const content = (
      <div
        className={cn(
          "relative",
          layout === "tile"
            ? "h-full w-full"
            : size === "large"
              ? cn("w-full", imageState === "loading" && "min-h-40")
              : "h-full w-full",
        )}
      >
        <img
          ref={imgRef}
          src={image.url}
          alt={image.name ?? ""}
          decoding="async"
          draggable={false}
          onLoad={() => setImageState("ready")}
          onError={() => setImageState("error")}
          className={cn(
            "block transition-opacity duration-200",
            imageState === "loading" ? "opacity-0" : "opacity-100",
            layout === "tile"
              ? "h-full w-full object-cover"
              : size === "large"
                ? "h-auto max-h-[36rem] w-full rounded-[inherit] object-contain"
                : "h-full w-full object-cover",
          )}
        />
        {imageState === "loading" ? (
          <div
            className="absolute inset-0 grid place-items-center bg-muted/40"
            aria-busy="true"
            aria-label={t("message.mediaLoading", { defaultValue: "Loading media…" })}
          >
            <Loader2
              className="h-5 w-5 animate-spin text-muted-foreground motion-reduce:animate-none"
              aria-hidden
            />
          </div>
        ) : null}
      </div>
    );
    if (onOpen) {
      return (
        <button
          type="button"
          onClick={onOpen}
          aria-label={image.name ? `${openLabel}: ${image.name}` : openLabel}
          className={cn(
            tileClasses,
            "block cursor-zoom-in p-0",
            "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/50",
          )}
        >
          {content}
        </button>
      );
    }
    return (
      <div className={tileClasses} title={image.name ?? undefined}>
        {content}
      </div>
    );
  }

  return (
    <div className={tileClasses} title={image.name ?? undefined}>
      <div
        className="flex h-full w-full flex-col items-center justify-center gap-1 px-2 text-[11px] text-muted-foreground"
        aria-label={placeholderLabel}
      >
        <ImageIcon className="h-4 w-4 flex-none" aria-hidden />
        <span className="line-clamp-2 text-center leading-tight">
          {image.name ?? placeholderLabel}
        </span>
      </div>
    </div>
  );
}

/** Quiet pre-token state that occupies a stable line in the answer column. */
function ThinkingState() {
  const { t } = useTranslation();
  return (
    <span
      aria-label={t("message.assistantTyping")}
      className="inline-flex min-h-7 items-center py-1 text-[13px]"
    >
      <StreamingLabelSheen active>
        {t("message.reasoningStreaming", { defaultValue: "Thinking…" })}
      </StreamingLabelSheen>
    </span>
  );
}

/** L→R sheen on the glyphs themselves; inactive labels stay solid muted text. */
export function StreamingLabelSheen({
  children,
  active,
  className,
}: {
  children: ReactNode;
  active: boolean;
  className?: string;
}) {
  const sheenText =
    typeof children === "string" || typeof children === "number"
      ? String(children)
      : undefined;
  return (
    <span className={cn("block min-w-0 overflow-hidden py-px", className)}>
      <span
        data-sheen-text={active ? sheenText : undefined}
        className={cn(
          "block w-fit max-w-full truncate font-medium leading-normal",
          active ? "streaming-text-sheen" : "text-muted-foreground",
        )}
      >
        {children}
      </span>
    </span>
  );
}

interface ReasoningBubbleProps {
  text: string;
  streaming: boolean;
  durationMs?: number;
  hasBodyBelow: boolean;
}

function ReasoningBubble({
  text,
  streaming,
  durationMs,
  hasBodyBelow,
}: ReasoningBubbleProps) {
  return (
    <ReasoningRow
      text={text}
      streaming={streaming}
      durationMs={durationMs}
      className={cn(
        streaming && "animate-in fade-in-0 slide-in-from-top-1 duration-200",
        hasBodyBelow && "mb-2",
      )}
    />
  );
}

interface TraceGroupProps {
  message: UIMessage;
}

/**
 * Collapsible group of tool-call / progress breadcrumbs. Defaults to
 * collapsed because tool traces are supporting evidence, not the answer.
 * A single click expands the exact calls when the user wants details.
 */
function TraceGroup({ message }: TraceGroupProps) {
  const { t } = useTranslation();
  const lines = message.traces ?? [message.content];
  const count = lines.length;
  const [open, setOpen] = useState(false);
  return (
    <div className="w-full">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className={cn(
          "group flex w-full items-center gap-2 rounded-md px-2 py-1.5",
          "text-xs text-muted-foreground transition-colors hover:bg-muted/45",
        )}
        aria-expanded={open}
      >
        <Wrench className="h-3.5 w-3.5" aria-hidden />
        <span className="font-medium">
          {count === 1
            ? t("message.toolSingle")
            : t("message.toolMany", { count })}
        </span>
        <ChevronRight
          aria-hidden
          className={cn(
            "ml-auto h-3.5 w-3.5 transition-transform duration-200",
            open && "rotate-90",
          )}
        />
      </button>
      {open && (
        <ul
          className={cn(
            "mt-1 space-y-0.5 border-l border-muted-foreground/20 pl-3",
            "animate-in fade-in-0 slide-in-from-top-1 duration-200",
          )}
        >
          {lines.map((line, i) => (
            <li
              key={i}
              className="whitespace-pre-wrap break-words font-mono text-[11.5px] leading-relaxed text-muted-foreground/90"
            >
              {line}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
