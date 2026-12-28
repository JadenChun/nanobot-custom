import type { TFunction } from "i18next";
import { CircleAlert, CircleCheck, CircleHelp, Circle, Clock, Dot, Loader2, Square } from "lucide-react";
import type { SessionAssignmentRowPayload } from "@/lib/projects-types";
import { formatObservedTimestamp } from "./project-format";

/** One headline status per session, shared by Home's Work status and the Board. */
export function sessionState(row: SessionAssignmentRowPayload) {
  const { state } = row.live_activity;
  if (row.recovery_required) return "interrupted";
  if (row.attention.pending_approvals.length || state === "waiting_approval") return "approval";
  // A run waiting for an answer still reports "running", so the question comes first.
  if (row.attention.open_questions.length && (state === "running" || state === "idle")) return "question";
  if (state !== "idle") return state;
  if (row.attention.external_wait) return "external";
  return row.progress.settlement_status;
}

export type SessionState = ReturnType<typeof sessionState>;

/** A run is still in progress, including one paused for the owner. */
export function hasOpenRun(row: SessionAssignmentRowPayload, state = sessionState(row)) {
  return state === "running" || state === "approval" || state === "stopping"
    || (state === "question" && row.live_activity.state === "running");
}

export function pendingDeliveries(row: SessionAssignmentRowPayload) {
  return row.active_dispatches?.filter(d => d.status !== "consumed") ?? [];
}

function asksOwner(row: SessionAssignmentRowPayload) {
  const { pending_approvals, open_questions } = row.attention;
  return row.live_activity.state === "waiting_approval" || pending_approvals.length > 0
    || open_questions.length > 0;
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
      return { Icon: CircleHelp, color: "text-amber-700 dark:text-amber-400" };
    case "external":
      return { Icon: Clock, color: "text-amber-700 dark:text-amber-400" };
    case "interrupted":
      return { Icon: CircleAlert, color: "text-amber-700 dark:text-amber-400" };
    case "failed":
      return { Icon: CircleAlert, color: "text-destructive" };
    case "covered":
      return { Icon: CircleCheck, color: "text-emerald-700 dark:text-emerald-400" };
    case "running":
      return { Icon: Loader2, color: "text-sky-700 dark:text-sky-400" };
    case "none":
      return { Icon: Dot, color: "text-muted-foreground" };
    case "stopped":
      return { Icon: Square, color: "text-muted-foreground" };
    default:
      return { Icon: Circle, color: "text-muted-foreground" };
  }
}
