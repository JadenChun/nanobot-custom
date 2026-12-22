import type { TFunction } from "i18next";
import { CircleAlert, CircleCheck, CircleHelp, Clock, Loader2, MinusCircle } from "lucide-react";
import type { SessionAssignmentRowPayload } from "@/lib/projects-types";
import { formatObservedTimestamp } from "./project-format";

/** One headline status per session, shared by Home's Work status and the Board. */
export function sessionState(row: SessionAssignmentRowPayload) {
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

export type SessionState = ReturnType<typeof sessionState>;

export function pendingDeliveries(row: SessionAssignmentRowPayload) {
  return row.active_dispatches?.filter(d => d.status !== "consumed") ?? [];
}

function asksOwner(row: SessionAssignmentRowPayload) {
  const { pending_approvals, open_questions, needs_review_reason } = row.attention;
  return row.live_activity.state === "waiting_approval" || pending_approvals.length > 0
    || open_questions.length > 0 || Boolean(needs_review_reason);
}

/** Lower sorts first: needs the owner, live, broken, waiting, then settled. */
export function rowRank(row: SessionAssignmentRowPayload): number {
  if (asksOwner(row)) return 0;
  const state = sessionState(row);
  if (state === "running" || state === "stopping") return 1;
  if (state === "interrupted" || state === "failed" || state === "unknown") return 2;
  if (state === "external" || pendingDeliveries(row).length) return 3;
  return state === "none" ? 5 : 4;
}

export function settledAt(row: SessionAssignmentRowPayload) {
  return row.progress.last_settled_at || row.progress.last_result_at;
}

export function sortRows(rows: SessionAssignmentRowPayload[]) {
  return [...rows].sort((a, b) => rowRank(a) - rowRank(b)
    || (Date.parse(settledAt(b) ?? "") || 0) - (Date.parse(settledAt(a) ?? "") || 0));
}

/** Time for today, a short date otherwise. The full timestamp stays in the tooltip. */
export function shortStamp(iso: string, locale: string) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return null;
  return date.toDateString() === new Date().toDateString()
    ? formatObservedTimestamp(iso, locale)
    : new Intl.DateTimeFormat(locale, { month: "short", day: "numeric" }).format(date);
}

export function sessionTitle(row: Pick<SessionAssignmentRowPayload, "title" | "role" | "session_key">) {
  return row.title === row.session_key ? row.role : row.title || row.role;
}

export function sessionStateLabel(state: SessionState, t: TFunction): string {
  switch (state) {
    case "running": return t("projects.activity.runningShort", "Running");
    case "approval": return t("projects.monitor.tool", "Needs tool approval");
    case "stopping": return t("projects.dispatch.stopping");
    case "unknown": return t("projects.monitor.unknown", "Status unknown");
    case "interrupted": return t("projects.activity.interruptedShort", "Interrupted");
    case "external": return t("projects.monitor.external", "Waiting on external work");
    case "question": return t("projects.monitor.question", "Needs your answer");
    case "review": return t("projects.monitor.review", "Needs your review");
    case "covered": return t("projects.result.completed");
    case "unconfirmed": return t("projects.result.unconfirmed");
    case "failed": return t("projects.result.failed");
    case "stopped": return t("projects.result.stopped");
    case "none": return t("projects.activity.idle");
  }
}

export function stateStyle(state: SessionState) {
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
