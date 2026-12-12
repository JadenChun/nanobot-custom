import { ArrowDown, ArrowLeft, Check, Copy, Loader2, RefreshCcw } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";

import {
  ProcessStatusIcon,
  isProcessActive,
  isProcessFailed,
  processStatusLabel,
  type SessionProcessControls,
} from "@/components/thread/SessionProcessList";
import { formatWorkDuration, useWorkingNow } from "@/components/thread/working-status";
import { Button } from "@/components/ui/button";
import { useProcessOutput } from "@/hooks/useProcessOutput";
import { usePageVisibility } from "@/hooks/usePageVisibility";
import { normalizeTerminalOutput, parseAnsiSegments, stripAnsi, type AnsiSegment } from "@/lib/ansi";
import { copyTextToClipboard } from "@/lib/clipboard";
import type { SessionProcess } from "@/lib/types";
import { cn } from "@/lib/utils";

/** Within this many pixels of the bottom still counts as following the tail. */
const FOLLOW_THRESHOLD_PX = 24;
const COPIED_RESET_MS = 1_600;

/** ANSI colours assume a dark terminal, so the output keeps its own dark surface in both themes. */
function AnsiRun({ segment }: { segment: AnsiSegment }) {
  return segment.style ? <span style={segment.style}>{segment.text}</span> : <>{segment.text}</>;
}

export function ProcessTerminalPanel({
  processId,
  process,
  controls,
  active,
  onBack,
}: {
  processId: string;
  /** Undefined while the process list has not reported this id (or it is gone). */
  process: SessionProcess | undefined;
  controls: SessionProcessControls;
  /** The tab is on screen; polling stops while it is not. */
  active: boolean;
  /** Shown where the tab strip is not (the narrow full-screen panel). */
  onBack?: () => void;
}) {
  const { t } = useTranslation("common");
  const visible = usePageVisibility();
  const running = process?.state === "running";
  const now = useWorkingNow(running, visible);
  const { output, pending, failed, refresh } = useProcessOutput({
    processId,
    state: process?.state ?? "unknown",
    readOutput: controls.readOutput,
    active: active && process !== undefined,
  });

  const rawOutput = output?.output ?? "";
  const segments = useMemo(() => parseAnsiSegments(normalizeTerminalOutput(rawOutput)), [rawOutput]);
  const scrollRef = useRef<HTMLDivElement>(null);
  const [following, setFollowing] = useState(true);
  const [copied, setCopied] = useState(false);
  const copiedTimer = useRef<number | null>(null);

  useEffect(() => () => {
    if (copiedTimer.current !== null) window.clearTimeout(copiedTimer.current);
  }, []);

  const scrollToEnd = useCallback(() => {
    const element = scrollRef.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, []);

  useLayoutEffect(() => {
    if (following) scrollToEnd();
  }, [following, rawOutput, scrollToEnd]);

  const handleScroll = () => {
    const element = scrollRef.current;
    if (!element) return;
    const distance = element.scrollHeight - element.scrollTop - element.clientHeight;
    setFollowing(distance <= FOLLOW_THRESHOLD_PX);
  };

  const jumpToLatest = () => {
    scrollToEnd();
    setFollowing(true);
  };

  const copyOutput = async () => {
    if (!(await copyTextToClipboard(stripAnsi(normalizeTerminalOutput(rawOutput))))) return;
    setCopied(true);
    if (copiedTimer.current !== null) window.clearTimeout(copiedTimer.current);
    copiedTimer.current = window.setTimeout(() => setCopied(false), COPIED_RESET_MS);
  };

  if (!process) {
    return (
      <div data-testid="process-terminal" className="flex min-h-0 w-full min-w-0 flex-1 flex-col">
        {onBack ? <BackBar onBack={onBack} label={t("thread.sessionInfo.process.backToList")} /> : null}
        <p role="status" className="px-4 py-6 text-sm text-muted-foreground">
          {t("thread.sessionInfo.process.notFound")}
        </p>
      </div>
    );
  }

  const stopStatus = controls.stopStatus?.get(process.process_id);
  const activeProcess = isProcessActive(process);
  const failedProcess = isProcessFailed(process);
  const end = running ? now : process.ended_at_ms;
  const elapsed = end !== null ? formatWorkDuration(end - process.started_at_ms) : null;
  const showExitCode = !activeProcess && process.state === "exited" && process.exit_code !== null;
  const title = process.summary?.trim() || process.command;
  const hasOutput = rawOutput.length > 0;

  return (
    <div data-testid="process-terminal" className="flex min-h-0 w-full min-w-0 flex-1 flex-col">
      <header className="shrink-0 space-y-1 border-b border-border/60 px-2 py-1.5 sm:px-3 sm:py-2">
        <div className="flex min-w-0 items-center gap-1">
          {onBack ? (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={onBack}
              className="h-8 shrink-0 gap-1 px-1.5 text-xs text-muted-foreground hover:text-foreground [@media(pointer:coarse)]:h-9"
            >
              <ArrowLeft className="size-4 rtl:rotate-180" aria-hidden />
              <span className="sr-only">{t("thread.sessionInfo.process.backToList")}</span>
            </Button>
          ) : null}
          <ProcessStatusIcon process={process} />
          <h3 className="min-w-0 flex-1 truncate px-0.5 font-mono text-[12.5px] font-medium" title={title} dir="auto">{title}</h3>
          <HeaderAction
            label={t(copied ? "thread.sessionInfo.process.outputCopied" : "thread.sessionInfo.process.copyOutput")}
            disabled={!hasOutput}
            onClick={() => void copyOutput()}
            icon={copied ? <Check className="size-3.5" aria-hidden /> : <Copy className="size-3.5" aria-hidden />}
          />
          <HeaderAction
            label={t("thread.sessionInfo.process.refreshOutput")}
            disabled={pending}
            onClick={refresh}
            icon={<RefreshCcw className={cn("size-3.5", pending && "motion-safe:animate-spin")} aria-hidden />}
          />
          {running ? (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              disabled={!controls.canStop || stopStatus === "pending"}
              onClick={() => void controls.stop(process.process_id)}
              className="h-7 shrink-0 px-2 text-[11.5px] text-destructive hover:text-destructive [@media(pointer:coarse)]:h-9 [@media(pointer:coarse)]:px-3"
            >
              {t(stopStatus === "pending" ? "thread.sessionInfo.process.stopping" : "thread.sessionInfo.process.stop")}
            </Button>
          ) : null}
        </div>
        <div className="flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-0.5 px-1 text-[11.5px] text-muted-foreground">
          <span
            data-testid="process-terminal-status"
            className={cn(
              failedProcess ? "font-medium text-destructive/90" : activeProcess ? "font-medium text-foreground/85" : undefined,
            )}
          >
            {processStatusLabel(process, t)}
          </span>
          {elapsed ? (
            <>
              <span aria-hidden className="text-muted-foreground/45">·</span>
              <span className="tabular-nums" data-testid="process-terminal-duration">{elapsed}</span>
            </>
          ) : null}
          {showExitCode ? (
            <>
              <span aria-hidden className="text-muted-foreground/45">·</span>
              <span className="tabular-nums" data-testid="process-terminal-exit-code">
                {t("thread.sessionInfo.process.exitCode", { code: process.exit_code })}
              </span>
            </>
          ) : null}
          {running && process.notify_on_exit ? (
            <>
              <span aria-hidden className="text-muted-foreground/45">·</span>
              <span>{t("thread.sessionInfo.process.resumesOnExit")}</span>
            </>
          ) : null}
          <span aria-hidden className="hidden text-muted-foreground/45 sm:inline">·</span>
          <span className="hidden min-w-0 max-w-full flex-1 truncate font-mono text-[11px] sm:inline" title={process.cwd} dir="auto">
            {process.cwd}
          </span>
        </div>
        {running && stopStatus === "failed" ? (
          <p role="alert" className="px-1 text-xs text-destructive">{t("thread.sessionInfo.process.stopFailed")}</p>
        ) : null}
      </header>

      <div className="relative flex min-h-0 flex-1 flex-col bg-neutral-950 text-neutral-100">
        {output?.truncated ? (
          <p data-testid="process-terminal-truncated" className="shrink-0 border-b border-white/10 px-3 py-1 text-[11px] text-neutral-400">
            {t("thread.sessionInfo.process.outputTruncated")}
          </p>
        ) : null}
        <div
          ref={scrollRef}
          role="log"
          aria-label={t("thread.sessionInfo.process.output")}
          tabIndex={0}
          dir="ltr"
          data-testid="process-terminal-output"
          onScroll={handleScroll}
          className="min-h-0 flex-1 overflow-auto overscroll-contain px-3 py-2 pb-[max(0.5rem,env(safe-area-inset-bottom))] [-webkit-overflow-scrolling:touch] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/40"
        >
          <div className="mb-1.5 whitespace-pre-wrap break-all font-mono text-[12px] leading-snug text-neutral-400" title={process.command}>
            $ {process.command}
          </div>
          {hasOutput ? (
            <pre className="whitespace-pre-wrap break-all font-mono text-[12px] leading-relaxed text-neutral-100">
              {segments.map((segment, index) => <AnsiRun key={index} segment={segment} />)}
            </pre>
          ) : pending ? (
            <p role="status" className="flex items-center gap-1.5 text-xs text-neutral-400">
              <Loader2 className="size-3 motion-safe:animate-spin" aria-hidden />
              {t("thread.sessionInfo.process.loadingOutput")}
            </p>
          ) : failed ? (
            <p role="status" className="text-xs text-red-400">{t("thread.sessionInfo.process.outputFailed")}</p>
          ) : (
            <p className="text-xs text-neutral-400">{t("thread.sessionInfo.process.outputEmpty")}</p>
          )}
          {failed && hasOutput ? (
            <p role="status" className="mt-2 text-xs text-red-400">{t("thread.sessionInfo.process.outputFailed")}</p>
          ) : null}
        </div>
        {!following && hasOutput ? (
          <Button
            type="button"
            size="sm"
            variant="secondary"
            data-testid="process-terminal-jump"
            onClick={jumpToLatest}
            className="absolute bottom-[max(0.75rem,env(safe-area-inset-bottom))] left-1/2 h-8 -translate-x-1/2 gap-1 rounded-full px-3.5 text-[11.5px] shadow-md [@media(pointer:coarse)]:h-10"
          >
            <ArrowDown className="size-3" aria-hidden />
            {t("thread.sessionInfo.process.jumpToLatest")}
          </Button>
        ) : null}
      </div>
    </div>
  );
}

function BackBar({ onBack, label }: { onBack: () => void; label: string }) {
  return (
    <div className="shrink-0 border-b border-border/60 px-2 py-1">
      <Button
        type="button"
        variant="ghost"
        size="sm"
        onClick={onBack}
        className="h-8 gap-1 px-2 text-xs text-muted-foreground hover:text-foreground"
      >
        <ArrowLeft className="size-3.5 rtl:rotate-180" aria-hidden />
        {label}
      </Button>
    </div>
  );
}


/** Icon-only on narrow screens (the label stays for screen readers), icon + label from sm up. */
function HeaderAction({
  label,
  icon,
  disabled,
  onClick,
}: {
  label: string;
  icon: ReactNode;
  disabled?: boolean;
  onClick: () => void;
}) {
  return (
    <Button
      type="button"
      variant="ghost"
      size="sm"
      title={label}
      disabled={disabled}
      onClick={onClick}
      className="h-7 shrink-0 gap-1 px-1.5 text-[11px] text-muted-foreground hover:text-foreground [@media(pointer:coarse)]:h-9 [@media(pointer:coarse)]:min-w-9 [@media(pointer:coarse)]:justify-center"
    >
      {icon}
      <span className="sr-only sm:not-sr-only [@media(pointer:coarse)]:sr-only">{label}</span>
    </Button>
  );
}
