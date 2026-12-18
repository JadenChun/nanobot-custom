import {
  Check,
  ChevronRight,
  CircleAlert,
  CircleDot,
  Loader2,
  Square,
  Terminal,
} from "lucide-react";
import { useMemo, useState } from "react";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";

import { formatWorkDuration, useWorkingNow } from "@/components/thread/working-status";
import { PreviewHeading } from "@/components/thread/summary/PreviewHeading";
import { Button } from "@/components/ui/button";
import { usePageVisibility } from "@/hooks/usePageVisibility";
import { useProcessOutput } from "@/hooks/useProcessOutput";
import type { useSessionProcesses } from "@/hooks/useSessionProcesses";
import { normalizeTerminalOutput, stripAnsi } from "@/lib/ansi";
import type { SessionProcess } from "@/lib/types";
import { cn } from "@/lib/utils";

const SUMMARY_PREVIEW_LIMIT = 3;
/** Output read for a summary preview: enough for its last few lines, small enough to poll. */
const PREVIEW_OUTPUT_CHARS = 2_000;
const PREVIEW_LINES = 3;

export type SessionProcessControls = Pick<
  ReturnType<typeof useSessionProcesses>,
  "processes" | "loadFailed" | "readOutput" | "stop" | "stopStatus"
> & { canStop: boolean };

export function isProcessResuming(process: SessionProcess): boolean {
  return process.continuation_state === "ready" || process.continuation_state === "dispatching";
}

export function isProcessActive(process: SessionProcess): boolean {
  return process.state === "running" || isProcessResuming(process);
}

export function isProcessFailed(process: SessionProcess): boolean {
  return !isProcessActive(process)
    && ((process.state === "exited" && process.exit_code !== 0) || process.state === "timed_out");
}

function summarizeProcesses(processes: readonly SessionProcess[]) {
  const active: SessionProcess[] = [];
  const inactive: SessionProcess[] = [];
  let running = 0;
  let resuming = 0;
  let failed = 0;
  let completed = 0;

  for (const process of processes) {
    if (process.state === "running") {
      running += 1;
      active.push(process);
    } else if (isProcessResuming(process)) {
      resuming += 1;
      active.push(process);
    } else {
      if (isProcessFailed(process)) failed += 1;
      else completed += 1;
      inactive.push(process);
    }
  }

  active.sort((a, b) => {
    const aRunning = a.state === "running" ? 1 : 0;
    const bRunning = b.state === "running" ? 1 : 0;
    if (aRunning !== bRunning) return bRunning - aRunning;
    return b.started_at_ms - a.started_at_ms;
  });
  inactive.sort((a, b) => b.started_at_ms - a.started_at_ms);

  return {
    running,
    resuming,
    failed,
    completed,
    ordered: [...active, ...inactive],
  };
}

export function processStatusLabel(process: SessionProcess, t: TFunction): string {
  if (isProcessResuming(process)) return t("thread.sessionInfo.process.resuming");
  return {
    running: t("thread.sessionInfo.process.running"),
    exited: process.exit_code === 0
      ? t("thread.sessionInfo.process.exited", { code: process.exit_code })
      : process.exit_code !== null
        ? `${t("thread.sessionInfo.process.failed")} (${process.exit_code})`
        : t("thread.sessionInfo.process.failed"),
    timed_out: t("thread.sessionInfo.process.timedOut"),
    terminated: t("thread.sessionInfo.process.stopped"),
    unknown: t("thread.sessionInfo.process.unknown"),
  }[process.state];
}

export function ProcessStatusIcon({ process }: { process: SessionProcess }) {
  if (isProcessActive(process)) {
    return <Loader2 className="size-3.5 shrink-0 motion-safe:animate-spin text-foreground/75" aria-hidden />;
  }
  if (process.state === "exited" && process.exit_code === 0) {
    return <Check className="size-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" aria-hidden />;
  }
  if (isProcessFailed(process)) {
    return <CircleAlert className="size-3.5 shrink-0 text-destructive/90" aria-hidden />;
  }
  if (process.state === "terminated") {
    return <Square className="size-3 shrink-0 text-muted-foreground/80" aria-hidden />;
  }
  return <CircleDot className="size-3.5 shrink-0 text-muted-foreground/80" aria-hidden />;
}

function processSummaryTally(
  counts: { running: number; resuming: number; failed: number; completed: number },
  t: TFunction,
): string {
  return [
    counts.running > 0 && t("thread.sessionInfo.process.summaryRunning", { count: counts.running }),
    counts.resuming > 0 && t("thread.sessionInfo.process.resuming"),
    counts.failed > 0 && t("thread.sessionInfo.process.summaryFailed", { count: counts.failed }),
    counts.completed > 0 && t("thread.sessionInfo.process.summaryCompleted", { count: counts.completed }),
  ].filter(Boolean).join(" · ");
}

export function SessionProcessPill({
  processes,
  onOpen,
}: {
  processes: SessionProcess[];
  onOpen: () => void;
}) {
  const { t } = useTranslation("common");
  const running = processes.filter((process) => process.state === "running");
  const resuming = processes.some(isProcessResuming);
  const visible = usePageVisibility();
  const now = useWorkingNow(running.length > 0, visible);
  if (!running.length && !resuming) return null;

  const label = running.length
    ? t("thread.sessionInfo.process.runningCount", { count: running.length })
    : t("thread.sessionInfo.process.resuming");
  const elapsed = running.length
    ? formatWorkDuration(now - Math.min(...running.map((process) => process.started_at_ms)))
    : null;

  return (
    <Button
      type="button"
      variant="ghost"
      size="sm"
      aria-label={`${t("thread.sessionInfo.processes")} · ${label}`}
      title={label}
      onClick={onOpen}
      className="host-no-drag h-7 min-w-7 shrink-0 max-w-[min(30vw,10rem)] gap-1.5 rounded-full bg-accent/55 px-2.5 text-[11.5px] [@media(pointer:coarse)]:h-9 [@media(pointer:coarse)]:min-w-9"
    >
      <Terminal className="size-3.5 shrink-0" aria-hidden />
      {running.length ? (
        <span className="min-[360px]:hidden" aria-hidden>{running.length}</span>
      ) : null}
      <span className="hidden min-w-0 truncate min-[360px]:inline">{label}</span>
      {elapsed ? <span className="hidden shrink-0 tabular-nums min-[400px]:inline">{elapsed}</span> : null}
    </Button>
  );
}

const SUCCESS_LINGER_MS = 20_000;
const FAILURE_LINGER_MS = 10 * 60_000;

/**
 * A scrollable row of background shells pinned under the title bar, so a
 * running command is one tap from its terminal (the narrow layout has no room
 * for a per-process control in the header itself). Live shells always show.
 * A shell that just finished stays for a moment, and a failed one stays until
 * it is opened, so a broken build is never silently dropped from view.
 */
export function SessionProcessStrip({
  processes,
  onOpenAll,
  onOpenProcess,
}: {
  processes: readonly SessionProcess[];
  onOpenAll: () => void;
  onOpenProcess: (processId: string) => void;
}) {
  const { t } = useTranslation("common");
  const visible = usePageVisibility();
  const [seen, setSeen] = useState<ReadonlySet<string>>(() => new Set());
  const { running, resuming, ordered } = summarizeProcesses(processes);
  const clock = Date.now();
  const lingering = (process: SessionProcess) => {
    if (isProcessActive(process) || seen.has(process.process_id)) return false;
    const ended = process.ended_at_ms ?? process.started_at_ms;
    return clock - ended < (isProcessFailed(process) ? FAILURE_LINGER_MS : SUCCESS_LINGER_MS);
  };
  const shown = ordered.filter((process) => isProcessActive(process) || lingering(process));
  // A failure is the thing to notice, so it leads the row instead of hiding off-screen.
  const chips = [...shown.filter(isProcessFailed), ...shown.filter((process) => !isProcessFailed(process))];
  const ticking = running > 0 || chips.some((process) => !isProcessActive(process) && !isProcessFailed(process));
  const now = useWorkingNow(ticking, visible);
  if (!chips.length) return null;

  const hidden = processes.length - chips.length;
  const allLabel = running > 0
    ? `${t("thread.sessionInfo.processes")} · ${t("thread.sessionInfo.process.runningCount", { count: running })}`
    : resuming > 0
      ? `${t("thread.sessionInfo.processes")} · ${t("thread.sessionInfo.process.resuming")}`
      : t("thread.sessionInfo.processesCount", { count: processes.length });

  return (
    <section
      data-testid="session-process-strip"
      aria-label={t("thread.sessionInfo.processes")}
      className="flex shrink-0 items-center gap-1 border-b border-border/40 pl-[max(0.5rem,env(safe-area-inset-left))] pr-[max(0.25rem,env(safe-area-inset-right))]"
    >
      <ul className="flex min-w-0 flex-1 snap-x items-center gap-1.5 overflow-x-auto overscroll-x-contain py-1.5 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">
        {chips.map((process) => {
          const isRunning = process.state === "running";
          const active = isProcessActive(process);
          const failed = isProcessFailed(process);
          const summary = process.summary?.trim();
          const title = summary || process.command;
          const end = isRunning ? now : process.ended_at_ms;
          const trailing = failed
            ? processStatusLabel(process, t)
            : !active && end !== null
              ? formatWorkDuration(end - process.started_at_ms)
              : isRunning
                ? formatWorkDuration(now - process.started_at_ms)
                : t("thread.sessionInfo.process.resuming");
          return (
            <li key={`${process.session_key}/${process.process_id}`} className="min-w-0 shrink-0 snap-start">
              <button
                type="button"
                data-testid="session-process-chip"
                data-state={failed ? "failed" : active ? "active" : "done"}
                title={process.command}
                aria-label={t("thread.sessionInfo.process.openOutput", { name: title })}
                onClick={() => {
                  setSeen((current) => new Set(current).add(process.process_id));
                  onOpenProcess(process.process_id);
                }}
                className={cn(
                  "flex h-7 max-w-[min(70vw,16rem)] items-center gap-1.5 rounded-full border px-2.5 text-[11.5px] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40 [@media(pointer:coarse)]:h-9 [@media(pointer:coarse)]:px-3",
                  failed
                    ? "border-destructive/40 bg-destructive/10 text-destructive hover:bg-destructive/15"
                    : "border-border/60 bg-muted/40 text-foreground/90 hover:bg-muted/70",
                )}
              >
                <ProcessStatusIcon process={process} />
                <span className={cn("min-w-0 truncate", !summary && "font-mono")} dir="auto">{title}</span>
                <span className={cn("shrink-0 tabular-nums", failed ? "font-medium" : "text-muted-foreground")}>
                  {trailing}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        aria-label={allLabel}
        title={allLabel}
        onClick={onOpenAll}
        className="h-7 shrink-0 gap-1 px-2 text-[11.5px] text-muted-foreground hover:text-foreground [@media(pointer:coarse)]:h-9 [@media(pointer:coarse)]:px-2.5"
      >
        <Terminal className="size-3.5" aria-hidden />
        {hidden > 0 ? <span className="tabular-nums" aria-hidden>+{hidden}</span> : null}
        <ChevronRight className="size-3 rtl:rotate-180" aria-hidden />
      </Button>
    </section>
  );
}

export function SessionProcessSummary({
  controls,
  active,
  onOpenAll,
  onOpenProcess,
}: {
  controls: SessionProcessControls;
  active: boolean;
  onOpenAll: () => void;
  onOpenProcess?: (processId: string) => void;
}) {
  const { t } = useTranslation("common");
  const { processes } = controls;
  const counts = summarizeProcesses(processes);
  const [expanded, setExpanded] = useState(true);
  const headerBadge = counts.running > 0 ? (
    <span className="inline-flex shrink-0 items-center gap-1.5 text-[11px] font-medium tabular-nums text-foreground/80">
      <span className="size-1.5 rounded-full bg-emerald-500" aria-hidden />
      {t("thread.sessionInfo.process.summaryRunning", { count: counts.running })}
    </span>
  ) : counts.resuming > 0 ? (
    <span className="inline-flex shrink-0 items-center gap-1.5 text-[11px] font-medium text-foreground/80">
      <span className="size-1.5 rounded-full bg-emerald-500" aria-hidden />
      {t("thread.sessionInfo.process.resuming")}
    </span>
  ) : counts.failed > 0 ? (
    <span className="shrink-0 text-[11px] font-medium tabular-nums text-destructive/90">
      {t("thread.sessionInfo.process.summaryFailed", { count: counts.failed })}
    </span>
  ) : null;

  return (
    <div className="min-w-0 space-y-1 border-t border-border/45 pt-2 first:border-t-0 first:pt-0">
      <PreviewHeading
        icon={Terminal}
        label={t("thread.sessionInfo.processes")}
        count={processes.length}
        accessibleLabel={t("thread.sessionInfo.processesCount", { count: processes.length })}
        expanded={expanded}
        onToggle={() => setExpanded(!expanded)}
      >
        {headerBadge}
      </PreviewHeading>
      {active && expanded ? (
        <>
          <SessionProcessList
            controls={controls}
            summary
            onOpenAll={onOpenAll}
            onOpenProcess={onOpenProcess}
          />
          <Button type="button" variant="ghost" size="sm" onClick={onOpenAll}
            className="h-7 w-full justify-between px-1.5 text-[11.5px] text-muted-foreground">
            {t("thread.sessionInfo.viewAllProcesses")}
            <ChevronRight className="size-3 shrink-0 rtl:rotate-180" aria-hidden />
          </Button>
        </>
      ) : null}
    </div>
  );
}

export function SessionProcessList({
  controls,
  summary = false,
  onOpenAll,
  onOpenProcess,
}: {
  controls: SessionProcessControls;
  summary?: boolean;
  onOpenAll?: () => void;
  /** Opens the process's own terminal tab. */
  onOpenProcess?: (processId: string) => void;
}) {
  const { t } = useTranslation("common");
  const visible = usePageVisibility();
  const { processes, loadFailed } = controls;
  const counts = summarizeProcesses(processes);
  const now = useWorkingNow(counts.running > 0, visible);

  if (summary) {
    const previewRows = counts.ordered.slice(0, SUMMARY_PREVIEW_LIMIT);
    if (!loadFailed && !previewRows.length) {
      if (onOpenAll) return null;
      const tally = processSummaryTally(counts, t);
      return (
        <section aria-label={t("thread.sessionInfo.processes")} className="min-w-0">
          <p className="px-1.5 text-[11.5px] text-muted-foreground">
            {tally || t("thread.sessionInfo.process.empty")}
          </p>
        </section>
      );
    }

    return (
      <section aria-label={t("thread.sessionInfo.processes")} className="min-w-0 space-y-1">
        {loadFailed ? (
          <p role="status" className="px-1.5 text-xs text-destructive">{t("thread.sessionInfo.process.loadFailed")}</p>
        ) : null}
        {previewRows.length ? (
          <ul className="min-w-0 space-y-0.5">
            {previewRows.map((process) => (
              <CompactProcessRow
                key={`${process.session_key}/${process.process_id}`}
                process={process}
                controls={controls}
                now={now}
                onOpen={
                  onOpenProcess
                    ? () => onOpenProcess(process.process_id)
                    : onOpenAll
                }
              />
            ))}
          </ul>
        ) : null}
      </section>
    );
  }

  const tally = processSummaryTally(counts, t);

  return (
    <section aria-label={t("thread.sessionInfo.processes")} className="min-w-0 space-y-1.5">
      {loadFailed ? (
        <p role="status" className="text-xs text-destructive">{t("thread.sessionInfo.process.loadFailed")}</p>
      ) : !counts.ordered.length ? (
        <p className="text-xs text-muted-foreground">{t("thread.sessionInfo.process.empty")}</p>
      ) : null}
      {tally ? <p className="text-[11px] text-muted-foreground">{tally}</p> : null}
      {counts.ordered.length ? (
        <ul className="min-w-0 divide-y divide-border/45">
          {counts.ordered.map((process) => (
            <ProcessRow
              key={`${process.session_key}/${process.process_id}`}
              process={process}
              controls={controls}
              now={now}
              onOpen={onOpenProcess ? () => onOpenProcess(process.process_id) : undefined}
            />
          ))}
        </ul>
      ) : null}
    </section>
  );
}

/** The last non-blank lines of terminal output, as plain text. */
export function processOutputPreview(raw: string, lines = PREVIEW_LINES): string[] {
  if (!raw) return [];
  return stripAnsi(normalizeTerminalOutput(raw))
    .split("\n")
    .map((line) => line.trimEnd())
    .filter((line) => line.trim().length > 0)
    .slice(-lines);
}

/**
 * The latest lines a running process printed, so the summary shows what it is doing without
 * opening its terminal. It polls only while the row is on screen and the process runs.
 */
function ProcessOutputPreview({
  process,
  readOutput,
}: {
  process: SessionProcess;
  readOutput: SessionProcessControls["readOutput"];
}) {
  const { output } = useProcessOutput({
    processId: process.process_id,
    state: process.state,
    readOutput,
    active: process.state === "running",
    maxChars: PREVIEW_OUTPUT_CHARS,
  });
  const raw = output?.output ?? "";
  const lines = useMemo(() => processOutputPreview(raw), [raw]);
  if (!lines.length) return null;
  return (
    // A glance only: the row's button opens the full, readable output.
    <div
      aria-hidden
      data-testid="session-process-preview"
      className="ms-5 mt-1 overflow-hidden rounded-md bg-muted/55 px-2 py-1 font-mono text-[10.5px] leading-[1.45] text-muted-foreground dark:bg-white/[0.04]"
    >
      {lines.map((line, index) => (
        <div key={`${index}:${line}`} className="truncate" dir="auto">{line}</div>
      ))}
    </div>
  );
}

function CompactProcessRow({
  process,
  controls,
  now,
  onOpen,
}: {
  process: SessionProcess;
  controls: SessionProcessControls;
  now: number;
  onOpen?: () => void;
}) {
  const { t } = useTranslation("common");
  const running = process.state === "running";
  const end = running ? now : process.ended_at_ms;
  const stopStatus = controls.stopStatus?.get(process.process_id);
  const title = process.summary?.trim() || process.command;
  const status = processStatusLabel(process, t);
  const elapsed = end !== null ? formatWorkDuration(end - process.started_at_ms) : null;

  const content = (
    <>
      <div className="flex min-w-0 items-center gap-1.5">
        <ProcessStatusIcon process={process} />
        <span className="min-w-0 flex-1 truncate text-[12.5px] font-medium leading-snug text-foreground" dir="auto">
          {title}
        </span>
        {!isProcessActive(process) ? (
          <span className={cn("shrink-0 text-[11px]", isProcessFailed(process) ? "text-destructive" : "text-muted-foreground")}>
            {status}
          </span>
        ) : elapsed ? (
          <span className="shrink-0 text-[11px] tabular-nums text-muted-foreground">{elapsed}</span>
        ) : null}
      </div>
      {isProcessActive(process) ? <div className="flex min-w-0 flex-wrap items-center gap-x-1.5 pl-5 text-[11px] text-muted-foreground">
        <span>{status}</span>
        {running && process.notify_on_exit ? (
          <>
            <span aria-hidden className="text-muted-foreground/45">·</span>
            <span>{t("thread.sessionInfo.process.resumesOnExit")}</span>
          </>
        ) : null}
      </div> : null}
      {running ? <ProcessOutputPreview process={process} readOutput={controls.readOutput} /> : null}
    </>
  );

  return (
    <li className="min-w-0">
      <div className="flex min-w-0 items-start gap-1 rounded-lg transition-colors hover:bg-muted/50">
        {onOpen ? (
          <button
            type="button"
            title={process.command}
            onClick={onOpen}
            className="flex min-w-0 flex-1 flex-col items-stretch gap-0.5 rounded-lg px-1.5 py-1.5 text-start focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
          >
            {content}
          </button>
        ) : (
          <div className="flex min-w-0 flex-1 flex-col gap-0.5 px-1.5 py-1.5" title={process.command}>
            {content}
          </div>
        )}
        {running && controls.canStop ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={stopStatus === "pending"}
            onClick={() => void controls.stop(process.process_id)}
            className="mt-0.5 mr-0.5 h-6 shrink-0 px-1.5 text-[11px] text-destructive hover:text-destructive"
          >
            {t(stopStatus === "pending" ? "thread.sessionInfo.process.stopping" : "thread.sessionInfo.process.stop")}
          </Button>
        ) : null}
      </div>
      {running && stopStatus === "failed" ? (
        <p role="alert" className="px-1.5 pb-1 pl-6 text-[11px] text-destructive">
          {t("thread.sessionInfo.process.stopFailed")}
        </p>
      ) : null}
    </li>
  );
}

function ProcessRow({
  process,
  controls,
  now,
  onOpen,
}: {
  process: SessionProcess;
  controls: SessionProcessControls;
  now: number;
  onOpen?: () => void;
}) {
  const { t } = useTranslation("common");
  const running = process.state === "running";
  const active = isProcessActive(process);
  const failed = isProcessFailed(process);
  const end = running ? now : process.ended_at_ms;
  const stopStatus = controls.stopStatus?.get(process.process_id);
  const status = processStatusLabel(process, t);
  const elapsed = end !== null ? formatWorkDuration(end - process.started_at_ms) : null;
  const title = process.summary?.trim() || process.command;

  const content = (
    <>
      <div className="flex min-w-0 items-center gap-1.5">
        <ProcessStatusIcon process={process} />
        <span
          className="min-w-0 flex-1 truncate text-[12.5px] font-medium leading-snug text-foreground"
          title={process.command}
          dir="auto"
        >
          {title}
        </span>
        {onOpen ? <ChevronRight className="size-3 shrink-0 text-muted-foreground rtl:rotate-180" aria-hidden /> : null}
      </div>
      <div className="flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-0.5 pl-5 text-[11.5px] text-muted-foreground">
        <span
          className={cn(
            failed
              ? "font-medium text-destructive/90"
              : active
                ? "font-medium text-foreground/85"
                : undefined,
          )}
        >
          {status}
        </span>
        {elapsed ? (
          <>
            <span aria-hidden className="text-muted-foreground/45">·</span>
            <span className="tabular-nums">{elapsed}</span>
          </>
        ) : null}
        {running && process.notify_on_exit ? (
          <>
            <span aria-hidden className="text-muted-foreground/45">·</span>
            <span>{t("thread.sessionInfo.process.resumesOnExit")}</span>
          </>
        ) : null}
      </div>
    </>
  );

  return (
    <li className="min-w-0 py-0.5">
      <div className="flex min-w-0 items-start gap-1 rounded-lg transition-colors hover:bg-muted/50">
        {onOpen ? (
          <button
            type="button"
            aria-label={t("thread.sessionInfo.process.openOutput", { name: title })}
            onClick={onOpen}
            className="flex min-w-0 flex-1 flex-col gap-1 rounded-lg px-1.5 py-1.5 text-start focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
          >
            {content}
          </button>
        ) : (
          <div className="flex min-w-0 flex-1 flex-col gap-1 px-1.5 py-1.5">{content}</div>
        )}
        {running ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={!controls.canStop || stopStatus === "pending"}
            onClick={() => void controls.stop(process.process_id)}
            className="mr-0.5 mt-0.5 h-6 shrink-0 px-1.5 text-[11.5px] text-destructive hover:text-destructive [@media(pointer:coarse)]:h-8 [@media(pointer:coarse)]:px-2"
          >
            {t(stopStatus === "pending" ? "thread.sessionInfo.process.stopping" : "thread.sessionInfo.process.stop")}
          </Button>
        ) : null}
      </div>
      {running && stopStatus === "failed" ? (
        <p role="alert" className="px-1.5 pb-1 pl-6 text-xs text-destructive">{t("thread.sessionInfo.process.stopFailed")}</p>
      ) : null}
    </li>
  );
}

