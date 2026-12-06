import { ChevronDown, Terminal } from "lucide-react";
import { useEffect, useId, useState } from "react";
import { useTranslation } from "react-i18next";

import { formatWorkDuration, useWorkingNow } from "@/components/thread/working-status";
import { Button } from "@/components/ui/button";
import { usePageVisibility } from "@/hooks/usePageVisibility";
import type { useSessionProcesses } from "@/hooks/useSessionProcesses";
import type { SessionProcess, SessionProcessOutput } from "@/lib/types";

export type SessionProcessControls = Pick<
  ReturnType<typeof useSessionProcesses>,
  "processes" | "loadFailed" | "readOutput" | "stop" | "stopStatus"
> & { canStop: boolean };

export function isProcessResuming(process: SessionProcess): boolean {
  return process.continuation_state === "ready" || process.continuation_state === "dispatching";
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
      className="host-no-drag h-9 min-w-9 max-w-[min(30vw,10rem)] gap-1.5 rounded-full bg-accent/55 px-2 text-xs"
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

export function SessionProcessList({
  controls,
  summary = false,
}: {
  controls: SessionProcessControls;
  summary?: boolean;
}) {
  const { t } = useTranslation("common");
  const visible = usePageVisibility();
  const { processes, loadFailed } = controls;
  const now = useWorkingNow(processes.some((process) => process.state === "running"), visible);
  const rows = summary ? processes.slice(0, 3) : processes;

  return (
    <section aria-label={t("thread.sessionInfo.processes")} className="min-w-0 space-y-2">
      {loadFailed ? (
        <p role="status" className="text-xs text-destructive">{t("thread.sessionInfo.process.loadFailed")}</p>
      ) : !rows.length ? (
        <p className="text-xs text-muted-foreground">{t("thread.sessionInfo.process.empty")}</p>
      ) : null}
      {rows.length ? (
        <ul className="min-w-0 space-y-2">
          {rows.map((process) => (
            <ProcessRow
              key={`${process.session_key}/${process.process_id}`}
              process={process}
              controls={controls}
              now={now}
            />
          ))}
        </ul>
      ) : null}
    </section>
  );
}

function ProcessRow({
  process,
  controls,
  now,
}: {
  process: SessionProcess;
  controls: SessionProcessControls;
  now: number;
}) {
  const { t } = useTranslation("common");
  const outputId = useId();
  const [expanded, setExpanded] = useState(false);
  const running = process.state === "running";
  const end = running ? now : process.ended_at_ms;
  const stopStatus = controls.stopStatus?.get(process.process_id);
  const status = isProcessResuming(process) ? t("thread.sessionInfo.process.resuming") : {
    running: t("thread.sessionInfo.process.running"),
    exited: process.exit_code === 0
      ? t("thread.sessionInfo.process.exited", { code: process.exit_code })
      : t("thread.sessionInfo.process.failed"),
    timed_out: t("thread.sessionInfo.process.timedOut"),
    terminated: t("thread.sessionInfo.process.stopped"),
    unknown: t("thread.sessionInfo.process.unknown"),
  }[process.state];

  return (
    <li className="min-w-0 rounded-lg border border-border/60 p-2.5">
      <div className="truncate text-sm font-medium" title={process.command} dir="auto">
        {process.summary?.trim() || process.command}
      </div>
      <div className="truncate text-xs text-muted-foreground" title={process.cwd} dir="auto">{process.cwd}</div>
      <div className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
        <span className="rounded-full bg-muted px-2 py-0.5 text-foreground">{status}</span>
        {end !== null ? <span className="tabular-nums">{formatWorkDuration(end - process.started_at_ms)}</span> : null}
        {process.notify_on_exit ? (
          <span className="rounded-full bg-muted px-2 py-0.5">{t("thread.sessionInfo.process.resumesOnExit")}</span>
        ) : null}
      </div>
      <div className="mt-1 flex flex-wrap items-center gap-1">
        {running || process.has_output || expanded ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            aria-expanded={expanded}
            aria-controls={expanded ? outputId : undefined}
            onClick={() => setExpanded(!expanded)}
            className="gap-1.5 px-2 text-xs"
          >
            <ChevronDown className={expanded ? "size-3.5 rotate-180" : "size-3.5"} aria-hidden />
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
            className="px-2 text-xs text-destructive hover:text-destructive"
          >
            {t(stopStatus === "pending" ? "thread.sessionInfo.process.stopping" : "thread.sessionInfo.process.stop")}
          </Button>
        ) : null}
      </div>
      {running && stopStatus === "failed" ? (
        <p role="alert" className="text-xs text-destructive">{t("thread.sessionInfo.process.stopFailed")}</p>
      ) : null}
      {expanded ? (
        <ProcessOutputTail id={outputId} processId={process.process_id} readOutput={controls.readOutput} />
      ) : null}
    </li>
  );
}

function ProcessOutputTail({
  id,
  processId,
  readOutput,
}: {
  id: string;
  processId: string;
  readOutput: SessionProcessControls["readOutput"];
}) {
  const { t } = useTranslation("common");
  const [revision, setRevision] = useState(0);
  const [result, setResult] = useState<{ revision: number; output: SessionProcessOutput | null }>();
  const pending = result?.revision !== revision;

  useEffect(() => {
    const controller = new AbortController();
    void readOutput(processId, controller.signal).then(
      (output) => {
        if (!controller.signal.aborted) setResult({ revision, output });
      },
      () => {
        if (!controller.signal.aborted) setResult({ revision, output: null });
      },
    );
    return () => controller.abort();
  }, [processId, readOutput, revision]);

  return (
    <div id={id} className="min-w-0 space-y-1 rounded-md bg-muted/55 p-2">
      <Button
        type="button"
        variant="ghost"
        size="sm"
        className="px-2 text-xs"
        disabled={pending}
        onClick={() => setRevision(revision + 1)}
      >
        {t("thread.sessionInfo.process.refreshOutput")}
      </Button>
      {pending ? (
        <p role="status" className="text-xs text-muted-foreground">{t("thread.sessionInfo.process.loadingOutput")}</p>
      ) : !result?.output ? (
        <p role="status" className="text-xs text-destructive">{t("thread.sessionInfo.process.outputFailed")}</p>
      ) : null}
      {result?.output?.truncated ? (
        <p className="text-xs text-muted-foreground">{t("thread.sessionInfo.process.outputTruncated")}</p>
      ) : null}
      {result?.output ? (
        <pre dir="ltr" className="max-h-60 overflow-auto whitespace-pre-wrap break-all text-xs">
          {result.output.output || t("thread.sessionInfo.process.outputEmpty")}
        </pre>
      ) : null}
    </div>
  );
}
