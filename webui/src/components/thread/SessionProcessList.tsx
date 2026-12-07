import {
  Check,
  ChevronDown,
  ChevronRight,
  CircleAlert,
  CircleDot,
  Loader2,
  RefreshCcw,
  Square,
  Terminal,
} from "lucide-react";
import { useEffect, useId, useState } from "react";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";

import { formatWorkDuration, useWorkingNow } from "@/components/thread/working-status";
import { Button } from "@/components/ui/button";
import { usePageVisibility } from "@/hooks/usePageVisibility";
import type { useSessionProcesses } from "@/hooks/useSessionProcesses";
import type { SessionProcess, SessionProcessOutput } from "@/lib/types";
import { cn } from "@/lib/utils";

const SUMMARY_ACTIVE_LIMIT = 3;
const LIVE_OUTPUT_POLL_MS = 2_500;

export type SessionProcessControls = Pick<
  ReturnType<typeof useSessionProcesses>,
  "processes" | "loadFailed" | "readOutput" | "stop" | "stopStatus"
> & { canStop: boolean };

export function isProcessResuming(process: SessionProcess): boolean {
  return process.continuation_state === "ready" || process.continuation_state === "dispatching";
}

function isProcessActive(process: SessionProcess): boolean {
  return process.state === "running" || isProcessResuming(process);
}

function isProcessFailed(process: SessionProcess): boolean {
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
    active,
    ordered: [...active, ...inactive],
  };
}

function processStatusLabel(process: SessionProcess, t: TFunction): string {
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

function ProcessStatusIcon({ process }: { process: SessionProcess }) {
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
      <button
        type="button"
        aria-label={t("thread.sessionInfo.processesCount", { count: processes.length })}
        onClick={onOpenAll}
        className="flex w-full min-w-0 items-center gap-2 rounded-lg px-1.5 py-1.5 text-start transition-colors hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
      >
        <Terminal className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
        <span className="min-w-0 flex-1 truncate text-[12.5px] font-medium text-foreground">
          {t("thread.sessionInfo.processesCount", { count: processes.length })}
        </span>
        {headerBadge}
        <ChevronRight className="size-3 shrink-0 text-muted-foreground rtl:rotate-180" aria-hidden />
      </button>
      {active ? (
        <SessionProcessList
          controls={controls}
          summary
          onOpenAll={onOpenAll}
          onOpenProcess={onOpenProcess}
        />
      ) : null}
    </div>
  );
}

export function SessionProcessList({
  controls,
  summary = false,
  onOpenAll,
  onOpenProcess,
  initialExpandedProcessId = null,
  initialExpandedProcessNonce = 0,
}: {
  controls: SessionProcessControls;
  summary?: boolean;
  onOpenAll?: () => void;
  onOpenProcess?: (processId: string) => void;
  initialExpandedProcessId?: string | null;
  initialExpandedProcessNonce?: number;
}) {
  const { t } = useTranslation("common");
  const visible = usePageVisibility();
  const { processes, loadFailed } = controls;
  const counts = summarizeProcesses(processes);
  const now = useWorkingNow(counts.running > 0, visible);

  if (summary) {
    const activeRows = counts.active.slice(0, SUMMARY_ACTIVE_LIMIT);
    if (!loadFailed && !activeRows.length) {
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
        {activeRows.length ? (
          <ul className="min-w-0 space-y-0.5">
            {activeRows.map((process) => (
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
              selectionKey={
                initialExpandedProcessId === process.process_id
                  ? Math.max(1, initialExpandedProcessNonce)
                  : 0
              }
            />
          ))}
        </ul>
      ) : null}
    </section>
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
        {elapsed ? (
          <span className="shrink-0 text-[11px] tabular-nums text-muted-foreground">{elapsed}</span>
        ) : null}
      </div>
      <div className="flex min-w-0 flex-wrap items-center gap-x-1.5 pl-5 text-[11px] text-muted-foreground">
        <span>{status}</span>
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
    <li className="min-w-0">
      <div className="flex min-w-0 items-start gap-1 rounded-lg transition-colors hover:bg-muted/50">
        {onOpen ? (
          <button
            type="button"
            title={process.command}
            onClick={onOpen}
            className="flex min-w-0 flex-1 flex-col gap-0.5 rounded-lg px-1.5 py-1.5 text-start focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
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
  selectionKey = 0,
}: {
  process: SessionProcess;
  controls: SessionProcessControls;
  now: number;
  selectionKey?: number;
}) {
  const { t } = useTranslation("common");
  const outputId = useId();
  const [expanded, setExpanded] = useState(selectionKey > 0);
  const [prevSelectionKey, setPrevSelectionKey] = useState(selectionKey);
  if (selectionKey !== prevSelectionKey) {
    setPrevSelectionKey(selectionKey);
    if (selectionKey > 0) setExpanded(true);
  }
  const running = process.state === "running";
  const active = isProcessActive(process);
  const failed = isProcessFailed(process);
  const end = running ? now : process.ended_at_ms;
  const stopStatus = controls.stopStatus?.get(process.process_id);
  const status = processStatusLabel(process, t);
  const elapsed = end !== null ? formatWorkDuration(end - process.started_at_ms) : null;
  const showOutput = running || process.has_output || expanded;

  return (
    <li className="min-w-0 py-2 first:pt-0.5 last:pb-0.5">
      <div className="flex min-w-0 items-center gap-1.5">
        <ProcessStatusIcon process={process} />
        <div
          className="min-w-0 flex-1 truncate text-[12.5px] font-medium leading-snug text-foreground"
          title={process.command}
          dir="auto"
        >
          {process.summary?.trim() || process.command}
        </div>
      </div>
      <div className="mt-1 flex flex-wrap items-center justify-between gap-x-2 gap-y-1 pl-5">
        <div className="flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[11.5px] text-muted-foreground">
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
        {showOutput || running ? (
          <div className="flex shrink-0 items-center gap-1">
            {showOutput ? (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                aria-expanded={expanded}
                aria-controls={expanded ? outputId : undefined}
                onClick={() => setExpanded(!expanded)}
                className="h-6 gap-1 px-1.5 text-[11.5px] text-muted-foreground hover:text-foreground [@media(pointer:coarse)]:h-8 [@media(pointer:coarse)]:px-2"
              >
                <ChevronDown className={cn("size-3 transition-transform", expanded && "rotate-180")} aria-hidden />
                {t("thread.sessionInfo.process.output")}
              </Button>
            ) : null}
            {running ? (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                disabled={!controls.canStop || stopStatus === "pending"}
                onClick={() => void controls.stop(process.process_id)}
                className="h-6 px-1.5 text-[11.5px] text-destructive hover:text-destructive [@media(pointer:coarse)]:h-8 [@media(pointer:coarse)]:px-2"
              >
                {t(stopStatus === "pending" ? "thread.sessionInfo.process.stopping" : "thread.sessionInfo.process.stop")}
              </Button>
            ) : null}
          </div>
        ) : null}
      </div>
      {running && stopStatus === "failed" ? (
        <p role="alert" className="mt-1 pl-5 text-xs text-destructive">{t("thread.sessionInfo.process.stopFailed")}</p>
      ) : null}
      {expanded ? (
        <ProcessOutputTail
          id={outputId}
          processId={process.process_id}
          command={process.command}
          cwd={process.cwd}
          state={process.state}
          readOutput={controls.readOutput}
        />
      ) : null}
    </li>
  );
}

function ProcessOutputTail({
  id,
  processId,
  command,
  cwd,
  state,
  readOutput,
}: {
  id: string;
  processId: string;
  command: string;
  cwd: string;
  state: SessionProcess["state"];
  readOutput: SessionProcessControls["readOutput"];
}) {
  const { t } = useTranslation("common");
  const visible = usePageVisibility();
  const [revision, setRevision] = useState(0);
  const [result, setResult] = useState<{ revision: number; output: SessionProcessOutput | null }>();
  const pending = result?.revision !== revision;
  const hasLoadedOutput = result?.output !== undefined && result.output !== null;

  useEffect(() => {
    const controller = new AbortController();
    void readOutput(processId, controller.signal).then(
      (output) => {
        if (!controller.signal.aborted) setResult({ revision, output });
      },
      () => {
        if (!controller.signal.aborted) {
          setResult((current) => ({ revision, output: current?.output ?? null }));
        }
      },
    );
    return () => controller.abort();
  }, [processId, readOutput, revision, state]);

  useEffect(() => {
    if (state !== "running" || !visible) return;
    const timer = window.setInterval(() => {
      setRevision((current) => current + 1);
    }, LIVE_OUTPUT_POLL_MS);
    return () => window.clearInterval(timer);
  }, [state, visible]);

  return (
    <div id={id} className="mt-2 min-w-0 space-y-1.5 rounded-lg border border-border/45 bg-muted/40 p-2">
      <div className="flex min-w-0 items-center justify-between gap-2">
        <span className="min-w-0 flex-1 truncate text-[11px] text-muted-foreground" title={cwd} dir="auto">
          {cwd}
        </span>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="h-6 shrink-0 gap-1 px-1.5 text-[11px] text-muted-foreground hover:text-foreground"
          disabled={pending}
          onClick={() => setRevision((current) => current + 1)}
        >
          <RefreshCcw className={cn("size-3", pending && "motion-safe:animate-spin")} aria-hidden />
          {t("thread.sessionInfo.process.refreshOutput")}
        </Button>
      </div>
      <div
        dir="ltr"
        title={command}
        className="truncate rounded bg-background/55 px-1.5 py-1 font-mono text-[11px] text-muted-foreground"
      >
        $ {command}
      </div>
      {pending && !hasLoadedOutput ? (
        <p role="status" className="text-xs text-muted-foreground">{t("thread.sessionInfo.process.loadingOutput")}</p>
      ) : !pending && !hasLoadedOutput ? (
        <p role="status" className="text-xs text-destructive">{t("thread.sessionInfo.process.outputFailed")}</p>
      ) : null}
      {result?.output?.truncated ? (
        <p className="text-[11px] text-muted-foreground">{t("thread.sessionInfo.process.outputTruncated")}</p>
      ) : null}
      {result?.output ? (
        <pre dir="ltr" className="max-h-60 overflow-auto whitespace-pre-wrap break-all font-mono text-[11.5px] leading-relaxed">
          {result.output.output || t("thread.sessionInfo.process.outputEmpty")}
        </pre>
      ) : null}
    </div>
  );
}
