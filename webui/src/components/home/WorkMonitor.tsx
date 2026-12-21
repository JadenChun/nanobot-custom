import { useState } from "react";
import { useTranslation } from "react-i18next";
import { CircleAlert, CircleCheck, Clock, Folder, Loader2, MinusCircle, ChevronDown } from "lucide-react";
import { dispatchStatusLabel } from "@/components/projects/DispatchStatusBadge";
import { ProposalDecision } from "@/components/projects/WorkProposalCard";
import { collectProjectSessions, formatObservedTimestamp, formatSettlementResult } from "@/components/projects/project-format";
import { isWorkProposalStale } from "@/lib/workProposals";
import type { ProjectsOverviewResponse, SessionAssignmentRowPayload } from "@/lib/projects-types";
import type { HomeViewProps } from "./HomeView";

function sessionState(row: SessionAssignmentRowPayload) {
  const { state } = row.live_activity;
  if (row.recovery_required) return "interrupted";
  if (row.attention.pending_approvals.length || state === "waiting_approval") return "approval";
  if (state !== "idle") return state;
  if (row.attention.open_questions.length) return "question";
  if (row.attention.external_wait) return "external";
  return row.progress.settlement_status;
}

type Props = Pick<HomeViewProps, "layout" | "onOpenChat" | "transport" | "onRefresh"> & {
  overview: ProjectsOverviewResponse;
  stale: boolean;
};

export function WorkMonitor({ overview, layout, stale, transport, onOpenChat, onRefresh }: Props) {
  const { t, i18n } = useTranslation();
  const [expanded, setExpanded] = useState(false);
  const projects = overview.projects.filter(p => !p.archived);
  const requests = overview.work_proposals ?? [];
  const groups = projects.map(project => ({
    project, rows: collectProjectSessions(project),
    proposals: requests.filter(p => p.project_id === project.id),
  }));
  const rows = groups.flatMap(g => g.rows);
  const running = rows.filter(r => sessionState(r) === "running").length;
  const needs = requests.filter(p => !p.sending && !p.blocked_reason).length + overview.needs_attention_count;
  const sending = requests.some(p => p.sending);
  const blocked = requests.some(p => p.blocked_reason && !p.delivery_unconfirmed);
  const uncertain = requests.some(p => p.delivery_unconfirmed)
    || rows.some(r => r.active_dispatches?.some(d => d.status === "unconfirmed"));
  const queued = rows.some(r => r.active_dispatches?.some(d => d.status === "queued" && d.receipt));
  const unknown = rows.some(r => sessionState(r) === "unknown");
  const interrupted = rows.filter(r => sessionState(r) === "interrupted").length;
  const summary = stale ? t("projects.stale.badge") : [
    running && t("projects.counts.running", { count: running }),
    needs && t("projects.counts.needsYou", { count: needs }),
    sending && t("projects.monitor.sending", "Sending"),
    blocked && t("projects.monitor.blocked", "Cannot dispatch"),
    uncertain && t("projects.dispatch.unconfirmed"),
    queued && t("projects.monitor.queued", "Queued"),
    unknown && t("projects.monitor.unknown", "Status unknown"),
    interrupted && t("projects.monitor.interruptedCount", { count: interrupted, defaultValue: "{{count}} interrupted" }),
  ].filter(Boolean).join(" · ") || t("projects.live.workStatus", "Work status");

  const labels = {
    running: t("projects.activity.runningShort", "Running"),
    approval: t("projects.monitor.tool", "Needs tool approval"),
    stopping: t("projects.dispatch.stopping"),
    unknown: t("projects.monitor.unknown", "Status unknown"),
    interrupted: t("projects.activity.interruptedShort", "Interrupted"),
    external: t("projects.monitor.external", "Waiting on external work"),
    question: t("projects.monitor.question", "Needs your answer"),
    covered: t("projects.result.completed"),
    unconfirmed: t("projects.result.unconfirmed"),
    failed: t("projects.result.failed"),
    stopped: t("projects.result.stopped"),
    none: t("projects.activity.idle"),
  };
  const content = <>
    {stale && <p className="py-2 text-xs text-muted-foreground">{t("projects.monitor.last", "Last known status")} · {formatObservedTimestamp(overview.observed_at, i18n.language)}</p>}
    {!groups.length && <p className="py-3 text-sm text-muted-foreground">{t("projects.live.noActiveProjects", "No active projects.")}</p>}
    {groups.map(({ project, rows, proposals }) => (
      <section key={project.id} className="space-y-3 border-t border-border/60 py-4 [overflow-wrap:anywhere]">
        <h3 className="flex items-center gap-2 text-sm font-semibold"><Folder aria-hidden className="size-4 shrink-0 text-muted-foreground" />{project.name}</h3>
        {proposals.map(p => <ProposalDecision key={p.proposal_id} proposal={p} transport={transport}
          isStale={stale || isWorkProposalStale(p, project)} onRefresh={onRefresh} />)}
        {project.attention_items.filter(item => !item.assignment_id).map(item =>
          <p key={item.id} className="text-sm text-amber-800 dark:text-amber-300">{item.prompt || item.title}</p>)}
        {!rows.length && !proposals.length && <p className="text-sm text-muted-foreground">{project.summary || project.purpose || labels.none}</p>}
        {rows.map(row => {
          const state = sessionState(row);
          const { live_activity: live, attention, progress } = row;
          const active = ["running", "approval", "stopping"].includes(state);
          const stamp = active ? (live.started_at ? new Date(live.started_at * 1000).toISOString() : null)
            : progress.last_settled_at || progress.last_result_at;
          const waiting = ["approval", "question", "external"].includes(state);
          const issue = ["failed", "interrupted"].includes(state);
          const Icon = waiting ? Clock : issue ? CircleAlert : state === "covered" ? CircleCheck
            : state === "running" ? Loader2 : MinusCircle;
          const color = waiting ? "text-amber-700 dark:text-amber-400" : issue ? "text-destructive"
            : state === "covered" ? "text-emerald-700 dark:text-emerald-400"
              : state === "running" ? "text-sky-700 dark:text-sky-400" : "text-muted-foreground";
          const detail = state === "approval" ? attention.pending_approvals.map(a => a.summary).join(" · ")
            : state === "question" ? attention.open_questions.map(q => q.prompt).join(" · ")
            : state === "external" ? attention.external_wait
            : state === "interrupted" ? t("projects.monitor.interrupted", "Check the outputs before you continue.")
            : active ? live.direction : state === "covered" && progress.last_result_summary
              ? formatSettlementResult(progress, t) : attention.needs_review_reason;
          const deliveries = row.active_dispatches?.filter(d => d.status !== "consumed") ?? [];
          const pending = state === "none" && deliveries.length > 0;
          return <button type="button" key={row.assignment_id} onClick={() => onOpenChat(row.session_key)}
            className="block min-h-11 w-full rounded-lg py-1 text-left hover:bg-muted/50 focus-visible:ring-2 focus-visible:ring-ring">
            <span className="flex flex-wrap items-center justify-between gap-x-2 text-xs">
              <span className={"inline-flex items-center gap-2 font-medium " + color}><Icon aria-hidden className="size-4" />{pending ? dispatchStatusLabel(deliveries[0], t) : labels[state]}</span>
              {stamp && <time className="text-muted-foreground" dateTime={stamp}>{active && t("projects.monitor.started", "Started ")}{formatObservedTimestamp(stamp, i18n.language)}</time>}
            </span>
            <span className="mt-1 block pl-6 text-sm font-medium">{row.title === row.session_key ? row.role : row.title || row.role}</span>
            {detail && <span className="mt-0.5 block whitespace-pre-wrap pl-6 text-sm leading-relaxed text-foreground/80">{detail}</span>}
            {deliveries.slice(pending ? 1 : 0).map(d =>
              <span key={d.action_id} className="mt-1 block pl-6 text-xs text-muted-foreground">{dispatchStatusLabel(d, t)}</span>)}
          </button>;
        })}
      </section>
    ))}
  </>;

  if (layout === "rail") return <div data-testid="home-work-rail" className="min-w-0 px-2">
    <header className="flex flex-wrap items-center justify-between gap-1 py-3" data-testid="live-work-strip">
      <h2 className="text-base font-semibold">{t("projects.live.workStatus", "Work status")}</h2>
      {summary !== t("projects.live.workStatus", "Work status") && <span className="text-xs text-muted-foreground">{summary}</span>}
    </header>{content}
  </div>;
  if (!groups.length && !stale) return null;
  return <div className="relative z-20 h-0 shrink-0" data-testid="home-work-strip">
    <div className="absolute inset-x-3 top-1.5 flex flex-col items-center" data-testid="live-work-strip">
      <button type="button" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}
        className="flex min-h-11 max-w-full items-center gap-2 rounded-full border bg-background px-4 text-xs font-medium shadow-sm">
        {summary}<ChevronDown aria-hidden className={"size-4 shrink-0 " + (expanded ? "rotate-180" : "")} />
      </button>
      {expanded && <div className="mt-2 max-h-[65dvh] w-full max-w-md overflow-y-auto overscroll-contain rounded-2xl border bg-background px-4 shadow-lg">{content}</div>}
    </div>
  </div>;
}
