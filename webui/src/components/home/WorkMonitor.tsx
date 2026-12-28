import { useState } from "react";
import { useTranslation } from "react-i18next";
import { CircleHelp, Loader2, ChevronUp, Layers } from "lucide-react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { dispatchStatusLabel } from "@/components/projects/DispatchStatusBadge";
import { ProposalDecision } from "@/components/projects/WorkProposalCard";
import { collectProjectSessions, formatObservedTimestamp } from "@/components/projects/project-format";
import {
  hasOpenRun, pendingDeliveries, sessionState, sessionStateLabel, sessionTitle, settledAt, shortStamp, sortRows, stateStyle,
  type SessionState,
} from "@/components/projects/session-status";
import { isWorkProposalStale } from "@/lib/workProposals";
import { cn } from "@/lib/utils";
import type {
  ProjectsOverviewResponse,
  SessionAssignmentRowPayload,
} from "@/lib/projects-types";
import type { HomeViewProps } from "./HomeView";

const RECENT_RESULTS = 3;

function recentSessions(overview: ProjectsOverviewResponse) {
  const yesterday = new Date();
  yesterday.setHours(0, 0, 0, 0);
  yesterday.setDate(yesterday.getDate() - 1);
  const active: SessionAssignmentRowPayload[] = [];
  const finished: { row: SessionAssignmentRowPayload; time: number }[] = [];
  const projects = overview.projects.filter(project => !project.archived);
  for (const row of [...projects.flatMap(collectProjectSessions), ...(overview.other_chats ?? [])]) {
    const state = sessionState(row);
    if (hasOpenRun(row, state) || row.attention.open_questions.length || row.attention.external_wait
      || pendingDeliveries(row).length || state === "interrupted" || state === "unknown") {
      active.push(row);
    } else {
      const time = Date.parse(settledAt(row) ?? "");
      if (time >= yesterday.getTime()) finished.push({ row, time });
    }
  }
  finished.sort((a, b) => b.time - a.time);
  return [...sortRows(active), ...finished.slice(0, RECENT_RESULTS).map(item => item.row)];
}

function SessionRow({ row, projectName, onOpenChat }: {
  projectName?: string;
  row: SessionAssignmentRowPayload;
  onOpenChat: (sessionKey: string) => void;
}) {
  const { t, i18n } = useTranslation();
  const state = sessionState(row);
  const { live_activity: live, attention, progress } = row;
  const active = hasOpenRun(row, state);
  const stamp = active ? (live.started_at ? new Date(live.started_at * 1000).toISOString() : null) : settledAt(row);
  const time = stamp && shortStamp(stamp, i18n.language);
  const approvals = attention.pending_approvals.map(a => a.summary).join(" · ");
  const questions = attention.open_questions.map(q => q.prompt).join(" · ");
  const report = progress.last_result_summary?.trim();
  // An older run may have written the report, so only a covered result is shown as the outcome.
  const lastReport = report && t("projects.monitor.lastReport", { summary: report, defaultValue: "Last report: {{summary}}" });
  const details: Record<SessionState, string | null | undefined> = {
    running: live.direction,
    stopping: live.direction,
    approval: approvals || live.direction,
    question: questions,
    external: attention.external_wait,
    interrupted: t("projects.monitor.interrupted", "Check the outputs before you continue."),
    covered: report,
    unconfirmed: lastReport,
    failed: lastReport,
    stopped: lastReport,
    unknown: lastReport,
    none: report,
  };
  const detail = details[state];
  // Requests the headline status does not already describe, such as a question on a running session.
  const requests = [
    state !== "approval" && approvals && `${sessionStateLabel("approval", t)}: ${approvals}`,
    state !== "question" && questions && `${sessionStateLabel("question", t)}: ${questions}`,
  ].filter((text): text is string => Boolean(text));
  const deliveries = pendingDeliveries(row);
  const pending = state === "none" && deliveries.length > 0;
  const { Icon, color } = stateStyle(state);

  return (
    <button type="button" onClick={() => onOpenChat(row.session_key)} data-state={state}
      className="-mx-2 flex min-h-11 w-[calc(100%+1rem)] items-start gap-2.5 rounded-lg px-2 py-2 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring [@media(hover:hover)]:hover:bg-muted/50">
      <Icon aria-hidden className={cn("mt-0.5 size-4 shrink-0", color,
        state === "running" && "animate-spin motion-reduce:animate-none")} />
      <span className="min-w-0 flex-1">
        <span className="block text-[13px] font-medium leading-snug text-foreground">
          {sessionTitle(row)}
        </span>
        {projectName && <span className="block truncate text-[11px] leading-4 text-muted-foreground" title={projectName}>{projectName}</span>}
        <span className="mt-0.5 flex flex-wrap items-baseline justify-between gap-x-3 text-xs">
          <span className={cn("font-medium", color)}>{pending ? dispatchStatusLabel(deliveries[0], t) : sessionStateLabel(state, t)}</span>
          {stamp && time && <time dateTime={stamp} title={new Date(stamp).toLocaleString(i18n.language)}
            className="tabular-nums text-muted-foreground">
            {active ? t("projects.monitor.startedAt", { time, defaultValue: "Started {{time}}" }) : time}
          </time>}
        </span>
        {detail && <span className="mt-1 line-clamp-2 text-[12px] leading-snug text-muted-foreground">{detail}</span>}
        {requests.map(text => <span key={text}
          className="mt-1 line-clamp-3 text-[12px] leading-snug text-amber-800 dark:text-amber-300">{text}</span>)}
        {deliveries.slice(pending ? 1 : 0).map(d =>
          <span key={d.action_id} className="mt-1 block text-xs text-muted-foreground">{dispatchStatusLabel(d, t)}</span>)}
      </span>
    </button>
  );
}

export function RecentSessions({ overview, onOpenChat, rows = recentSessions(overview) }: {
  overview: ProjectsOverviewResponse;
  onOpenChat: HomeViewProps["onOpenChat"];
  rows?: SessionAssignmentRowPayload[];
}) {
  const projects = new Map(overview.projects.map(project => [project.id, project.name]));
  return <div className="divide-y divide-border/50 border-t border-border/60 [overflow-wrap:anywhere]">
    {rows.map(row => (
      <div key={row.assignment_id}>
        <SessionRow row={row} projectName={row.project_id ? projects.get(row.project_id) : undefined}
          onOpenChat={onOpenChat} />
      </div>
    ))}
  </div>;
}

type Props = Pick<HomeViewProps, "layout" | "onOpenChat" | "transport" | "onRefresh"> & {
  overview: ProjectsOverviewResponse;
  stale: boolean;
};

export function WorkMonitor({ overview, layout, stale, transport, onOpenChat, onRefresh }: Props) {
  const { t, i18n } = useTranslation();
  const [expanded, setExpanded] = useState(false);
  const projects = overview.projects.filter(project => !project.archived);
  const rows = recentSessions(overview);
  const requests = (overview.work_proposals ?? []).map(proposal => {
    const project = projects.find(p => p.id === proposal.project_id);
    const outdated = isWorkProposalStale(proposal, project, overview.other_chats);
    return { proposal, project, outdated, sending: proposal.sending,
      unconfirmed: proposal.delivery_unconfirmed, blocked: Boolean(proposal.blocked_reason) || outdated };
  });
  const attention = projects.flatMap(project => project.attention_items.filter(item => !item.assignment_id));
  const empty = !rows.length && !requests.length && !attention.length;
  const running = rows.filter(r => sessionState(r) === "running").length;
  const needs = requests.filter(p => !p.sending && !p.unconfirmed && !p.blocked).length + overview.needs_attention_count;
  const sending = requests.some(p => p.sending);
  const blocked = requests.some(p => p.blocked && !p.sending && !p.unconfirmed);
  const uncertain = requests.some(p => p.unconfirmed)
    || rows.some(r => r.active_dispatches?.some(d => d.status === "unconfirmed"));
  const queued = rows.some(r => r.active_dispatches?.some(d => d.status === "queued" && d.receipt));
  const unknown = rows.some(r => sessionState(r) === "unknown");
  const interrupted = rows.filter(r => sessionState(r) === "interrupted").length;
  const heading = t("projects.live.workStatus", "Work status");
  const parts = stale ? [t("projects.stale.badge")] : [
    running && t("projects.counts.running", { count: running }),
    needs && t("projects.counts.needsYou", { count: needs }),
    sending && t("projects.monitor.sending", "Sending"),
    blocked && t("projects.monitor.blocked", "Cannot dispatch"),
    uncertain && t("projects.dispatch.unconfirmed"),
    queued && t("projects.monitor.queued", "Queued"),
    unknown && t("projects.monitor.unknown", "Status unknown"),
    interrupted && t("projects.monitor.interruptedCount", { count: interrupted, defaultValue: "{{count}} interrupted" }),
  ].filter(Boolean);
  const summary = parts.join(" · ");

  const content = <>
    {stale && <p className="border-t border-border/60 py-2 text-xs text-muted-foreground">{t("projects.monitor.last", "Last known status")} · {formatObservedTimestamp(overview.observed_at, i18n.language)}</p>}
    {requests.map(({ proposal, project, outdated }) => (
      <section key={proposal.proposal_id} className="border-t border-border/60 pt-2 [overflow-wrap:anywhere]">
        <h3 className="text-xs font-medium text-muted-foreground">
          {project?.name || proposal.project_name || t("projects.monitor.otherChats", "Other chats")}
        </h3>
        <ProposalDecision proposal={proposal} transport={transport} isStale={stale || outdated}
          onRefresh={onRefresh} allowDismiss />
      </section>
    ))}
    {attention.map(item => <p key={item.id} className="py-1 text-xs text-amber-800 dark:text-amber-300 [overflow-wrap:anywhere]">
      {item.project_name} · {item.prompt || item.title}
    </p>)}
    {empty && !stale && <p className="border-t border-border/60 py-3 text-xs text-muted-foreground">{t("projects.activity.noRuns")}</p>}
    {rows.length > 0 && <RecentSessions overview={overview} rows={rows} onOpenChat={onOpenChat} />}
  </>;

  if (layout === "rail") return <div data-testid="home-work-rail" className="min-w-0 px-2 text-[12px]">
    <header className="pb-2.5 pt-1.5" data-testid="live-work-strip">
      <h2 className="text-[12.5px] font-medium leading-5">{heading}</h2>
      {summary && <p className="mt-0.5 text-[11px] leading-4 tabular-nums text-muted-foreground">{summary}</p>}
    </header>{content}
  </div>;
  if (empty && !stale) return null;
  return <div className="min-w-0 max-w-full" data-testid="home-work-strip">
    <Popover open={expanded} onOpenChange={setExpanded}>
      <PopoverTrigger asChild>
        <button type="button" data-testid="live-work-strip" title={summary || heading}
          aria-label={[heading, summary].filter(Boolean).join(" · ")}
          className="thread-composer-workspace-action relative inline-flex h-7 min-w-0 max-w-full items-center gap-1.5 rounded-compact px-2 text-[11px] font-medium text-muted-foreground hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
          {!stale && running > 0
            ? <Loader2 aria-hidden className="size-3.5 shrink-0 animate-spin text-sky-700 motion-reduce:animate-none dark:text-sky-400" />
            : !stale && needs > 0
              ? <CircleHelp aria-hidden className="size-3.5 shrink-0 text-amber-700 dark:text-amber-400" />
              : <Layers aria-hidden className="size-3.5 shrink-0" />}
          <span className="truncate">{summary || heading}</span>
          <ChevronUp aria-hidden className={cn("size-3 shrink-0 max-[360px]:hidden", expanded && "rotate-180")} />
        </button>
      </PopoverTrigger>
      <PopoverContent side="top" align="start" collisionPadding={10} sideOffset={6}
        aria-label={heading} className="w-[min(24rem,calc(100vw-1.5rem))] border px-4">
        <h2 className="py-2 text-xs font-medium">{heading}</h2>
        {summary && <p className="pb-2 text-xs text-muted-foreground">{summary}</p>}
        {content}
      </PopoverContent>
    </Popover>
  </div>;
}
