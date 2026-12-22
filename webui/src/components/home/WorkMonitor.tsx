import { useState } from "react";
import { useTranslation } from "react-i18next";
import { CircleAlert, CircleCheck, CircleHelp, Clock, Folder, Loader2, MinusCircle, ChevronDown } from "lucide-react";
import { dispatchStatusLabel } from "@/components/projects/DispatchStatusBadge";
import { ProposalDecision } from "@/components/projects/WorkProposalCard";
import { collectProjectSessions, formatObservedTimestamp } from "@/components/projects/project-format";
import { isWorkProposalStale } from "@/lib/workProposals";
import { cn } from "@/lib/utils";
import type {
  ProjectOverviewPayload,
  ProjectsOverviewResponse,
  SessionAssignmentRowPayload,
  WorkProposalPayload,
} from "@/lib/projects-types";
import type { HomeViewProps } from "./HomeView";

/** Finished or idle rows shown per project before the rest fold away. */
const VISIBLE_SETTLED_ROWS = 2;

function sessionState(row: SessionAssignmentRowPayload) {
  const { state } = row.live_activity;
  const settled = row.progress.settlement_status;
  if (row.recovery_required) return "interrupted";
  if (row.attention.pending_approvals.length || state === "waiting_approval") return "approval";
  if (state !== "idle") return state;
  if (row.attention.open_questions.length) return "question";
  if (row.attention.external_wait) return "external";
  // A failed or interrupted run stays the headline; its review request shows below it.
  if (row.attention.needs_review_reason && settled !== "failed" && settled !== "interrupted") return "review";
  return settled;
}

type SessionState = ReturnType<typeof sessionState>;

function pendingDeliveries(row: SessionAssignmentRowPayload) {
  return row.active_dispatches?.filter(d => d.status !== "consumed") ?? [];
}

function asksOwner(row: SessionAssignmentRowPayload) {
  const { pending_approvals, open_questions, needs_review_reason } = row.attention;
  return row.live_activity.state === "waiting_approval" || pending_approvals.length > 0
    || open_questions.length > 0 || Boolean(needs_review_reason);
}

/** Lower sorts first: needs the owner, live, broken, waiting, then settled. */
function rowRank(row: SessionAssignmentRowPayload): number {
  if (asksOwner(row)) return 0;
  const state = sessionState(row);
  if (state === "running" || state === "stopping") return 1;
  if (state === "interrupted" || state === "failed" || state === "unknown") return 2;
  if (state === "external" || pendingDeliveries(row).length) return 3;
  return state === "none" ? 5 : 4;
}

function settledAt(row: SessionAssignmentRowPayload) {
  return row.progress.last_settled_at || row.progress.last_result_at;
}

function sortRows(rows: SessionAssignmentRowPayload[]) {
  return [...rows].sort((a, b) => rowRank(a) - rowRank(b)
    || (Date.parse(settledAt(b) ?? "") || 0) - (Date.parse(settledAt(a) ?? "") || 0));
}

/** Time for today, a short date otherwise. The full timestamp stays in the tooltip. */
function shortStamp(iso: string, locale: string) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return null;
  return date.toDateString() === new Date().toDateString()
    ? formatObservedTimestamp(iso, locale)
    : new Intl.DateTimeFormat(locale, { month: "short", day: "numeric" }).format(date);
}

interface WorkGroup {
  id: string;
  name: string;
  project?: ProjectOverviewPayload;
  rows: SessionAssignmentRowPayload[];
  proposals: WorkProposalPayload[];
}

function groupRank({ project, rows, proposals }: WorkGroup): number {
  if (proposals.length || project?.attention_items.some(item => !item.assignment_id)) return 0;
  return rows.length ? rowRank(rows[0]) : 6;
}

function collectGroups(overview: ProjectsOverviewResponse): WorkGroup[] {
  const requests = overview.work_proposals ?? [];
  const groups: WorkGroup[] = overview.projects.filter(p => !p.archived).map(project => ({
    id: project.id, name: project.name, project,
    rows: sortRows(collectProjectSessions(project)),
    proposals: requests.filter(p => p.project_id === project.id),
  }));
  // A request can belong to a project outside the loaded page. Never count it without showing it.
  const known = new Set(groups.map(g => g.id));
  for (const proposal of requests) {
    if (proposal.project_id && known.has(proposal.project_id)) continue;
    const id = `other:${proposal.project_id ?? ""}`;
    const group = groups.find(g => g.id === id);
    if (group) group.proposals.push(proposal);
    else groups.push({ id, name: proposal.project_name?.trim() || "", rows: [], proposals: [proposal] });
  }
  const live = (g: WorkGroup) => Number(g.rows.some(row => row.live_activity.state === "running"));
  return groups.sort((a, b) => groupRank(a) - groupRank(b) || live(b) - live(a));
}

function stateStyle(state: SessionState) {
  switch (state) {
    case "approval":
    case "question":
    case "review":
      return { Icon: CircleHelp, color: "text-amber-700 dark:text-amber-400" };
    case "external":
      return { Icon: Clock, color: "text-amber-700 dark:text-amber-400" };
    case "failed":
    case "interrupted":
      return { Icon: CircleAlert, color: "text-destructive" };
    case "covered":
      return { Icon: CircleCheck, color: "text-emerald-700 dark:text-emerald-400" };
    case "running":
      return { Icon: Loader2, color: "text-sky-700 dark:text-sky-400" };
    default:
      return { Icon: MinusCircle, color: "text-muted-foreground" };
  }
}

function SessionRow({ row, onOpenChat }: {
  row: SessionAssignmentRowPayload;
  onOpenChat: (sessionKey: string) => void;
}) {
  const { t, i18n } = useTranslation();
  const state = sessionState(row);
  const { live_activity: live, attention, progress } = row;
  const labels: Record<SessionState, string> = {
    running: t("projects.activity.runningShort", "Running"),
    approval: t("projects.monitor.tool", "Needs tool approval"),
    stopping: t("projects.dispatch.stopping"),
    unknown: t("projects.monitor.unknown", "Status unknown"),
    interrupted: t("projects.activity.interruptedShort", "Interrupted"),
    external: t("projects.monitor.external", "Waiting on external work"),
    question: t("projects.monitor.question", "Needs your answer"),
    review: t("projects.monitor.review", "Needs your review"),
    covered: t("projects.result.completed"),
    unconfirmed: t("projects.result.unconfirmed"),
    failed: t("projects.result.failed"),
    stopped: t("projects.result.stopped"),
    none: t("projects.activity.idle"),
  };
  const active = state === "running" || state === "approval" || state === "stopping";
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
    review: attention.needs_review_reason,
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
    state !== "approval" && approvals && `${labels.approval}: ${approvals}`,
    state !== "question" && questions && `${labels.question}: ${questions}`,
    state !== "review" && attention.needs_review_reason && `${labels.review}: ${attention.needs_review_reason}`,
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
          {row.title === row.session_key ? row.role : row.title || row.role}
        </span>
        <span className="mt-0.5 flex flex-wrap items-baseline justify-between gap-x-3 text-xs">
          <span className={cn("font-medium", color)}>{pending ? dispatchStatusLabel(deliveries[0], t) : labels[state]}</span>
          {stamp && time && <time dateTime={stamp} title={new Date(stamp).toLocaleString(i18n.language)}
            className="tabular-nums text-muted-foreground">
            {active ? t("projects.monitor.startedAt", { time, defaultValue: "Started {{time}}" }) : time}
          </time>}
        </span>
        {detail && <span className="mt-1 line-clamp-2 text-[13px] leading-snug text-muted-foreground">{detail}</span>}
        {requests.map(text => <span key={text}
          className="mt-1 line-clamp-3 text-[13px] leading-snug text-amber-800 dark:text-amber-300">{text}</span>)}
        {deliveries.slice(pending ? 1 : 0).map(d =>
          <span key={d.action_id} className="mt-1 block text-xs text-muted-foreground">{dispatchStatusLabel(d, t)}</span>)}
      </span>
    </button>
  );
}

function ProjectGroup({ group, stale, transport, onOpenChat, onRefresh }: {
  group: WorkGroup;
  stale: boolean;
} & Pick<HomeViewProps, "transport" | "onOpenChat" | "onRefresh">) {
  const { t } = useTranslation();
  const [showAll, setShowAll] = useState(false);
  const { project, rows, proposals } = group;
  const settled = rows.filter(row => rowRank(row) >= 4);
  // Folding a single row would cost as much space as showing it.
  const folded = settled.length > VISIBLE_SETTLED_ROWS + 1 ? settled.slice(VISIBLE_SETTLED_ROWS) : [];
  const visible = showAll ? rows : rows.filter(row => !folded.includes(row));
  const requests = project?.attention_items.filter(item => !item.assignment_id) ?? [];
  const summary = project?.summary || project?.purpose || t("projects.activity.idle");

  return (
    <section className="border-t border-border/60 py-3 [overflow-wrap:anywhere]">
      <h3 className="mb-1 flex items-start gap-2 text-xs font-medium text-muted-foreground">
        <Folder aria-hidden className="mt-px size-3.5 shrink-0" />
        <span className="min-w-0">{group.name || t("projects.title")}</span>
      </h3>
      {proposals.map(p => <ProposalDecision key={p.proposal_id} proposal={p} transport={transport}
        isStale={stale || isWorkProposalStale(p, project)} onRefresh={onRefresh} />)}
      {requests.map(item =>
        <p key={item.id} className="py-1 text-[13px] leading-snug text-amber-800 dark:text-amber-300">{item.prompt || item.title}</p>)}
      {!rows.length && !proposals.length && !requests.length
        && <p className="line-clamp-2 text-[13px] leading-snug text-muted-foreground">{summary}</p>}
      {visible.map(row => <SessionRow key={row.assignment_id} row={row} onOpenChat={onOpenChat} />)}
      {folded.length > 0 && <button type="button" aria-expanded={showAll} onClick={() => setShowAll(!showAll)}
        className="-mx-2 flex min-h-8 items-center gap-2.5 rounded-lg px-2 text-xs font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring [@media(pointer:coarse)]:min-h-11">
        <ChevronDown aria-hidden className={cn("size-4 shrink-0", showAll && "rotate-180")} />
        {showAll ? t("projects.monitor.showFewer", "Show fewer")
          : t("projects.monitor.showEarlier", { count: folded.length, defaultValue: "Show {{count}} more" })}
      </button>}
    </section>
  );
}

type Props = Pick<HomeViewProps, "layout" | "onOpenChat" | "transport" | "onRefresh"> & {
  overview: ProjectsOverviewResponse;
  stale: boolean;
};

export function WorkMonitor({ overview, layout, stale, transport, onOpenChat, onRefresh }: Props) {
  const { t, i18n } = useTranslation();
  const [expanded, setExpanded] = useState(false);
  const groups = collectGroups(overview);
  const rows = groups.flatMap(g => g.rows);
  const requests = groups.flatMap(g => g.proposals.map(p => ({
    sending: p.sending,
    unconfirmed: p.delivery_unconfirmed,
    // Matches the card, which withholds Accept for an outdated request.
    blocked: Boolean(p.blocked_reason) || isWorkProposalStale(p, g.project),
  })));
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
    {!groups.length && <p className="border-t border-border/60 py-3 text-[13px] text-muted-foreground">{t("projects.live.noActiveProjects", "No active projects.")}</p>}
    {groups.map(group => <ProjectGroup key={group.id} group={group} stale={stale} transport={transport}
      onOpenChat={onOpenChat} onRefresh={onRefresh} />)}
  </>;

  if (layout === "rail") return <div data-testid="home-work-rail" className="min-w-0 px-2">
    <header className="pb-2.5 pt-1.5" data-testid="live-work-strip">
      <h2 className="text-sm font-semibold">{heading}</h2>
      {summary && <p className="mt-0.5 text-xs tabular-nums text-muted-foreground">{summary}</p>}
    </header>{content}
  </div>;
  if (!groups.length && !stale) return null;
  return <div className="relative z-20 h-0 shrink-0" data-testid="home-work-strip">
    <div className="pointer-events-none absolute inset-x-3 top-1.5 flex flex-col items-center" data-testid="live-work-strip">
      <button type="button" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}
        className="pointer-events-auto flex min-h-11 max-w-full items-center gap-2 rounded-full border bg-background px-4 text-xs font-medium shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
        {!stale && running > 0
          ? <Loader2 aria-hidden className="size-4 shrink-0 animate-spin text-sky-700 motion-reduce:animate-none dark:text-sky-400" />
          : !stale && needs > 0
            ? <CircleHelp aria-hidden className="size-4 shrink-0 text-amber-700 dark:text-amber-400" /> : null}
        <span className="min-w-0 py-1 text-left">{summary || heading}</span>
        <ChevronDown aria-hidden className={cn("size-4 shrink-0 text-muted-foreground", expanded && "rotate-180")} />
      </button>
      {expanded && <div className="pointer-events-auto mt-2 max-h-[65dvh] w-full max-w-md overflow-y-auto overscroll-contain rounded-2xl border bg-background px-4 shadow-lg [&>:first-child]:border-t-0">{content}</div>}
    </div>
  </div>;
}
