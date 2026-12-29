import { useState, type ReactNode } from "react";
import { CalendarClock, ChevronRight, CircleAlert, FilePen, GitBranch } from "lucide-react";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";

import { splitFilePath } from "@/components/FileReferenceChip";
import { DiffPair } from "@/components/thread/activity/DiffPair";
import type { SessionFileChangeSummary } from "@/components/thread/session-file-changes";
import {
  SessionArtifactList,
  type SessionArtifactsListProps,
} from "@/components/thread/SessionArtifactList";
import {
  SessionProcessSummary,
  type SessionProcessControls,
} from "@/components/thread/SessionProcessList";
import { SubagentList, type SessionSubagents } from "@/components/thread/SubagentList";
import { useSessionAutomationJobs } from "@/hooks/useSessionAutomationJobs";
import { useWorkspaceChanges } from "@/hooks/useWorkspaceChanges";
import { PreviewHeading, SummaryCount } from "./PreviewHeading";
import { currentLocale } from "@/i18n";
import { fmtDateTime } from "@/lib/format";
import type { SessionAutomationJob } from "@/lib/types";
import { cn } from "@/lib/utils";

const RELATIVE_THRESHOLDS: [number, Intl.RelativeTimeFormatUnit][] = [
  [60, "second"],
  [60, "minute"],
  [24, "hour"],
  [7, "day"],
  [4.345, "week"],
  [12, "month"],
  [Number.POSITIVE_INFINITY, "year"],
];

export type SessionActivityView = "artifacts" | "changes" | "subagents" | "processes";

/** Recent files listed under the "Files changed" row. */
const SUMMARY_FILE_ROWS = 3;

export interface SessionSummarySectionsProps {
  sessionKey: string;
  token: string;
  /** Automations are only fetched while the surface showing the sections is open. */
  active: boolean;
  touchLayout?: boolean;
  artifacts?: Omit<SessionArtifactsListProps, "onViewAll">;
  subagents?: SessionSubagents;
  processes?: SessionProcessControls;
  /** Files edited in the loaded transcript, most recent first. */
  fileChanges?: SessionFileChangeSummary;
  historyPartial?: boolean;
  onOpenActivity: (view: SessionActivityView) => void;
  onOpenProcess?: (processId: string) => void;
  /** Open the Changes tab scrolled to this file's card. */
  onRevealFileChange?: (path: string) => void;
  /** Changes when a turn ends so the repository row re-reads git. */
  workspaceRefreshKey?: string | number;
  /** Show the structured loading state while the conversation is being opened. */
  loading?: boolean;
}

/**
 * The summary sections shared by the gutter card and the header menu (plan D7), so the
 * two surfaces can never drift apart.
 */
export function SessionSummarySections({
  sessionKey,
  token,
  active,
  touchLayout = false,
  artifacts,
  subagents,
  processes,
  fileChanges,
  historyPartial = false,
  onOpenActivity,
  onOpenProcess,
  onRevealFileChange,
  workspaceRefreshKey,
  loading = false,
}: SessionSummarySectionsProps) {
  const { t } = useTranslation("common");
  const { jobs, loadFailed, now } = useSessionAutomationJobs(active, token, sessionKey);
  // Only gateway chats own a workspace; the read runs when the surface opens and on turn end.
  const checkWorkspace = active && sessionKey.startsWith("websocket:");
  const workspace = useWorkspaceChanges({
    token,
    sessionKey,
    scope: "uncommitted",
    base: null,
    enabled: checkWorkspace,
    refreshKey: workspaceRefreshKey,
  });
  const repository = workspace.data?.is_git ? workspace.data : null;
  const [filesExpanded, setFilesExpanded] = useState(true);
  const hasArtifacts = !!artifacts?.artifacts.length;
  const pending = checkWorkspace && !workspace.data && !workspace.error;
  const files = repository
    ? repository.files.map((file) => ({
        ...file, key: file.path, previewPath: file.path, removed: file.status === "deleted",
      }))
    : pending ? [] : fileChanges?.files ?? [];
  const totals = repository?.totals ?? fileChanges;
  const fileLabel = t("thread.sessionInfo.filesChangedCount", { count: files.length });
  const repoLabel = repository && [repository.repo_name, repository.branch ?? repository.head?.slice(0, 7)]
    .filter(Boolean).join(" · ");
  const canPreview = !!onRevealFileChange && files.length > 0;
  const hasSubagents = !!subagents?.entries.length;
  // Automations only earn space when there is something to show or act on.
  const showAutomations = jobs.length > 0 || loadFailed;
  const hasProcesses = !!processes?.processes.length;
  const hasChanges = files.length > 0 || !!repository;
  const empty = !pending && !hasArtifacts && !hasChanges && !hasSubagents && !hasProcesses && !showAutomations;
  const hasKnownSummary = hasArtifacts || hasChanges || hasSubagents || hasProcesses || showAutomations;

  if (loading || (pending && !hasKnownSummary)) {
    return <SessionSummaryLoading />;
  }

  return (
    <div className="space-y-2" data-testid="session-summary-sections">
      {hasChanges && totals ? (
        <section
          aria-label={t("thread.sessionInfo.changes")}
          data-testid="session-summary-changes"
          className="space-y-0.5 border-t border-border/45 pt-2 first:border-t-0 first:pt-0"
        >
          {canPreview ? (
            <PreviewHeading
              icon={repository ? GitBranch : FilePen}
              label={repoLabel || t("thread.sessionInfo.filesChanged")}
              accessibleLabel={repoLabel || fileLabel}
              count={files.length}
              expanded={filesExpanded}
              onToggle={() => setFilesExpanded(!filesExpanded)}
            >
              <span className="text-[11px]">
                <DiffPair added={totals.added} deleted={totals.deleted} />
              </span>
            </PreviewHeading>
          ) : null}
          {canPreview && filesExpanded && onRevealFileChange ? (
            <ul className="mt-0.5" data-testid="session-summary-files">
              {files.slice(0, SUMMARY_FILE_ROWS).map((file) => (
                <li key={file.key}>
                  <button
                    type="button"
                    title={file.path}
                    aria-label={t("thread.changes.reviewFile", { path: file.path })}
                    onClick={() => onRevealFileChange(file.previewPath)}
                    className="flex w-full min-w-0 items-center gap-2 rounded-lg py-1 ps-7 pe-1.5 text-start text-[12px] transition-colors hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
                  >
                    <FileLabel path={file.path} removed={file.removed} touchLayout={touchLayout} />
                    {file.removed || file.binary ? null : (
                      <span className="shrink-0 text-[11px]">
                        <DiffPair added={file.added} deleted={file.deleted} />
                      </span>
                    )}
                  </button>
                </li>
              ))}
            </ul>
          ) : null}
          {!canPreview || filesExpanded ? (
            <button
              type="button"
              data-testid={repository ? "session-summary-workspace" : undefined}
              aria-label={!repository && !canPreview ? fileLabel : repository ? t("thread.sessionInfo.workspaceChanges", {
                repo: repository.repo_name ?? "", branch: repository.branch ?? "",
              }) : undefined}
              title={!repository && historyPartial ? t("thread.sessionInfo.loadedHistoryOnly") : undefined}
              onClick={() => onOpenActivity("changes")}
              className="flex min-h-7 w-full min-w-0 items-center gap-2 rounded-lg px-1.5 py-1 text-start text-[11.5px] text-muted-foreground hover:bg-muted/50 focus-visible:ring-2 focus-visible:ring-ring/40"
            >
              {!canPreview && (repository ? <GitBranch className="size-3.5" /> : <FilePen className="size-3.5" />)}
              <span className="min-w-0 flex-1 truncate">
                {canPreview ? t("thread.sessionInfo.changes") : repoLabel || t("thread.sessionInfo.filesChanged")}
              </span>
              {!canPreview && (files.length === 0
                ? t("thread.sessionInfo.workspaceClean")
                : <DiffPair added={totals.added} deleted={totals.deleted} />)}
              {!canPreview && files.length > 0 ? <SummaryCount count={files.length} /> : null}
              <ChevronRight className="size-3 shrink-0 rtl:rotate-180" aria-hidden />
            </button>
          ) : null}
        </section>
      ) : null}
      {hasArtifacts && artifacts ? (
        <SessionArtifactList {...artifacts} onViewAll={() => onOpenActivity("artifacts")} />
      ) : null}
      {hasSubagents && subagents ? (
        <SubagentList {...subagents} onViewAll={() => onOpenActivity("subagents")} />
      ) : null}
      {hasProcesses && processes ? (
        <SessionProcessSummary
          controls={processes}
          active={active}
          onOpenAll={() => onOpenActivity("processes")}
          onOpenProcess={onOpenProcess}
        />
      ) : null}
      {showAutomations ? (
        <section
          aria-label={t("thread.sessionInfo.automations")}
          className="space-y-1.5 border-t border-border/45 pt-2.5 first:border-t-0 first:pt-0"
        >
          <div className="px-1.5">
            <SectionHeading icon={CalendarClock} label={t("thread.sessionInfo.automations")}>
              {jobs.length ? (
                <SummaryCount count={jobs.length} />
              ) : null}
            </SectionHeading>
          </div>
          {loadFailed ? (
            <div className="mx-1.5 flex items-center gap-2 rounded-lg bg-destructive/10 px-2.5 py-2 text-[12px] text-destructive">
              <CircleAlert className="h-3.5 w-3.5" />
              {t("thread.sessionInfo.loadFailed")}
            </div>
          ) : (
            <div className="space-y-0.5">
              {jobs.map((job) => (
                <AutomationRow key={job.id} job={job} now={now} compact />
              ))}
            </div>
          )}
        </section>
      ) : null}
      {empty ? (
        <p className={cn("px-1.5 leading-relaxed text-muted-foreground", touchLayout ? "py-4 text-sm" : "py-0.5 text-[12px]")} data-testid="session-summary-empty">
          {t("thread.sessionInfo.nothingYet")}
        </p>
      ) : null}
    </div>
  );
}

function FileLabel({ path, removed, touchLayout }: {
  path: string;
  removed: boolean;
  touchLayout: boolean;
}) {
  const { name, directory } = splitFilePath(path);
  return (
    <span className={cn("min-w-0 flex-1", !touchLayout && "text-muted-foreground")}>
      <span className={cn("block truncate", removed && "line-through opacity-70")}>{name}</span>
      {touchLayout && directory && (
        <span className="block truncate text-xs leading-4 text-muted-foreground">{directory}</span>
      )}
    </span>
  );
}

function SessionSummaryLoading() {
  const { t } = useTranslation("common");
  return (
    <div
      role="status"
      data-testid="session-summary-loading"
      aria-label={t("thread.sessionInfo.loading", { defaultValue: "Loading session details…" })}
      className="space-y-2.5 px-1.5 py-1"
    >
      <span className="sr-only">
        {t("thread.sessionInfo.loading", { defaultValue: "Loading session details…" })}
      </span>
      <div aria-hidden className="animate-pulse space-y-2.5">
        <div className="flex items-center gap-2">
          <div className="h-3.5 w-3.5 rounded-full bg-muted-foreground/20" />
          <div className="h-3 w-28 rounded-full bg-muted-foreground/20" />
        </div>
        <div className="space-y-1.5">
          <div className="h-8 rounded-lg bg-muted/65" />
          <div className="h-8 rounded-lg bg-muted/45" />
        </div>
        <div className="border-t border-border/45 pt-2.5">
          <div className="mb-2 h-3 w-20 rounded-full bg-muted-foreground/20" />
          <div className="grid grid-cols-2 gap-1.5">
            <div className="h-7 rounded-lg bg-muted/55" />
            <div className="h-7 rounded-lg bg-muted/40" />
          </div>
        </div>
      </div>
    </div>
  );
}

function SectionHeading({
  icon: Icon,
  label,
  children,
}: {
  icon: typeof CalendarClock;
  label: string;
  children?: ReactNode;
}) {
  return (
    <div className="flex items-center justify-between gap-2">
      <h3 className="flex min-w-0 items-center gap-1.5 text-[12.5px] font-medium text-foreground">
        <Icon className="h-3.5 w-3.5 shrink-0 text-muted-foreground/80" aria-hidden />
        <span className="truncate">{label}</span>
      </h3>
      {children}
    </div>
  );
}

function AutomationRow({
  job,
  now,
  compact = false,
}: {
  job: SessionAutomationJob;
  now: number;
  compact?: boolean;
}) {
  const { t } = useTranslation("common");
  const schedule = formatSchedule(job, t);
  const nextRun = formatNextRun(job, t, now);
  const statusClass = job.enabled
    ? job.state.last_status === "error"
      ? "bg-destructive"
      : "bg-emerald-500"
    : "bg-muted-foreground/35";

  return (
    <div
      className={cn(
        "transition-colors",
        compact
          ? "rounded-lg px-1.5 py-1.5 hover:bg-muted/50"
          : "rounded-floating px-3 py-2.5 hover:bg-muted/40",
      )}
    >
      <div className="flex items-start gap-2.5">
        <span className={cn("mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full", statusClass)} />
        <div className="min-w-0 flex-1">
          <div className="flex min-w-0 items-center gap-2">
            <span className="truncate text-[13px] font-medium text-foreground">{job.name}</span>
            {!job.enabled ? (
              <span className="shrink-0 rounded-full bg-muted px-1.5 py-0.5 text-[10.5px] text-muted-foreground">
                {t("thread.sessionInfo.disabled")}
              </span>
            ) : null}
          </div>
          <div className="mt-1 line-clamp-2 text-[12px] leading-snug text-muted-foreground">
            {job.payload.message}
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11.5px] text-muted-foreground/80">
            <span>{schedule}</span>
            <span aria-hidden>·</span>
            <span title={nextRun.title}>{nextRun.label}</span>
          </div>
        </div>
      </div>
    </div>
  );
}

function formatSchedule(job: SessionAutomationJob, t: TFunction) {
  const locale = currentLocale();
  if (isLocalTriggerAutomation(job)) {
    return t("thread.sessionInfo.schedule.local");
  }
  if (job.schedule.kind === "at" && job.schedule.at_ms) {
    return t("thread.sessionInfo.schedule.at", { time: fmtDateTime(job.schedule.at_ms, locale) });
  }
  if (job.schedule.kind === "every" && job.schedule.every_ms) {
    return t("thread.sessionInfo.schedule.every", {
      duration: formatDuration(job.schedule.every_ms, locale),
    });
  }
  if (job.schedule.kind === "cron" && job.schedule.expr) {
    return job.schedule.tz
      ? t("thread.sessionInfo.schedule.cronWithTz", {
          expr: job.schedule.expr,
          tz: job.schedule.tz,
        })
      : t("thread.sessionInfo.schedule.cron", { expr: job.schedule.expr });
  }
  return t("thread.sessionInfo.schedule.unknown");
}

function formatNextRun(job: SessionAutomationJob, t: TFunction, now: number) {
  const locale = currentLocale();
  if (!job.enabled) {
    return { label: t("thread.sessionInfo.next.disabled"), title: "" };
  }
  if (job.state.pending) {
    return { label: t("thread.sessionInfo.next.pending"), title: "" };
  }
  if (isLocalTriggerAutomation(job)) {
    return { label: t("thread.sessionInfo.next.local"), title: "" };
  }
  const next = job.state.next_run_at_ms;
  if (!next) {
    return { label: t("thread.sessionInfo.next.none"), title: "" };
  }
  return {
    label: t("thread.sessionInfo.next.label", { time: relativeTimeFrom(next, now, locale) }),
    title: fmtDateTime(next, locale),
  };
}

function isLocalTriggerAutomation(job: SessionAutomationJob): boolean {
  return job.kind === "local_trigger"
    || job.payload.kind === "local_trigger"
    || job.schedule.kind === "local";
}

function relativeTimeFrom(value: number, now: number, locale: string): string {
  let delta = (value - now) / 1000;
  const formatter = new Intl.RelativeTimeFormat(locale, { numeric: "auto" });
  for (const [step, unit] of RELATIVE_THRESHOLDS) {
    if (Math.abs(delta) < step) {
      return formatter.format(Math.round(delta), unit);
    }
    delta /= step;
  }
  return formatter.format(Math.round(delta), "year");
}

function formatDuration(ms: number, locale: string): string {
  const units: Array<[Intl.NumberFormatOptions["unit"], number]> = [
    ["day", 86_400_000],
    ["hour", 3_600_000],
    ["minute", 60_000],
    ["second", 1000],
  ];
  for (const [unit, size] of units) {
    if (ms >= size && ms % size === 0) {
      return new Intl.NumberFormat(locale, {
        style: "unit",
        unit,
        unitDisplay: "long",
        maximumFractionDigits: 0,
      }).format(ms / size);
    }
  }
  return new Intl.NumberFormat(locale, {
    style: "unit",
    unit: "minute",
    unitDisplay: "long",
    maximumFractionDigits: 1,
  }).format(ms / 60_000);
}

