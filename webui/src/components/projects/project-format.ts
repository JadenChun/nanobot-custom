import type { TFunction } from "i18next";
import type {
  AttentionItemPayload,
  ModelLocality,
  ProjectOverviewPayload,
  ProjectsOverviewResponse,
  SessionAssignmentRowPayload,
  SessionLiveActivityPayload,
  SessionProgressPayload,
} from "@/lib/projects-types";

export function formatLocalityLabel(locality: ModelLocality, t: TFunction): string {
  return t(`projects.proposal.locality.${locality}`);
}

export function formatModelMetadata(
  modelPreset: string | null,
  locality: ModelLocality,
  t: TFunction,
): string | null {
  const preset = modelPreset?.trim();
  if (preset) return `${preset} · ${formatLocalityLabel(locality, t)}`;
  return locality !== "unknown" ? formatLocalityLabel(locality, t) : null;
}

export function formatActivityDirection(
  activity: SessionLiveActivityPayload,
  t: TFunction,
): { text: string; unavailable: boolean } {
  const direction = activity.direction?.trim() || "";
  switch (activity.state) {
    case "running":
      return direction
        ? { text: direction, unavailable: false }
        : { text: t("projects.activity.directionUnavailable"), unavailable: true };
    case "waiting_approval":
      return { text: direction || t("projects.activity.waitingApproval"), unavailable: false };
    case "stopping":
      return {
        text: direction ? t("projects.activity.stoppingDirection", { direction }) : t("projects.dispatch.stopping"),
        unavailable: false,
      };
    case "unknown":
      return { text: t("projects.activity.unknown"), unavailable: true };
    case "idle":
    default:
      return { text: t("projects.activity.idle"), unavailable: false };
  }
}

export function formatSettlementResult(progress: SessionProgressPayload, t: TFunction): string {
  const summary = progress.last_result_summary?.trim() || "";
  switch (progress.settlement_status) {
    case "covered":
      return summary || t("projects.result.completed");
    case "unconfirmed":
      return summary ? t("projects.result.unconfirmedSummary", { summary }) : t("projects.result.unconfirmed");
    case "failed":
    case "stopped":
    case "interrupted":
    case "unknown":
      return summary
        ? t(`projects.result.${progress.settlement_status}Summary`, { summary })
        : t(`projects.result.${progress.settlement_status}`);
    case "none":
    default:
      return summary || t("projects.result.none");
  }
}

export function formatObservedTimestamp(iso: string | null, locale: string, now = new Date()): string | null {
  if (!iso) return null;
  const ms = Date.parse(iso);
  if (!Number.isFinite(ms)) return null;
  const date = new Date(ms);
  const today = date.getFullYear() === now.getFullYear()
    && date.getMonth() === now.getMonth() && date.getDate() === now.getDate();
  try {
    return new Intl.DateTimeFormat(locale, today
      ? { hour: "2-digit", minute: "2-digit" }
      : { dateStyle: "short", timeStyle: "short" }).format(date);
  } catch {
    return null;
  }
}

// The gateway includes approval waits and stopping turns in its refresh count.
// Retain totals for sessions outside the loaded page.
export function runningCount(active: number, rows: SessionAssignmentRowPayload[]): number {
  const waiting = rows.filter(row => row.live_activity.state === "waiting_approval"
    || row.live_activity.state === "stopping"
    || (row.live_activity.state === "running" && (row.recovery_required || row.attention.pending_approvals.length)));
  return Math.max(0, active - waiting.length);
}

export function formatStripSummary(overview: ProjectsOverviewResponse, t: TFunction): string {
  const parts: string[] = [];
  const rows = overview.projects.flatMap(collectProjectSessions);
  const running = overview.running_run_count ?? runningCount(overview.active_run_count, rows);
  if (running > 0) {
    parts.push(t("projects.counts.running", { count: running }));
  }
  if (overview.needs_attention_count > 0) {
    parts.push(t("projects.counts.needsYou", { count: overview.needs_attention_count }));
  }
  if (!parts.length) {
    if (rows.some(row => row.recovery_required || row.progress.settlement_status === "interrupted")) {
      return t("projects.result.interrupted");
    }
    if (rows.some(row => row.live_activity.state === "unknown")) return t("projects.activity.unknown");
    if (rows.some(row => row.live_activity.state === "stopping")) return t("projects.dispatch.stopping");
    if (rows.some(row => row.live_activity.state === "waiting_approval")) return t("projects.activity.waitingApproval");
  }
  return parts.length ? parts.join(" · ") : t("projects.activity.allIdle");
}

export function formatAttentionKindLabel(kind: AttentionItemPayload["kind"], t: TFunction): string {
  return t(`projects.attention.${kind}`);
}

export interface LiveStripRowEntry {
  projectId: string;
  projectName: string;
  row: SessionAssignmentRowPayload;
}

export function rowHasOwnerAttention(row: SessionAssignmentRowPayload): boolean {
  return (
    row.attention.open_questions.length > 0
    || row.attention.pending_approvals.length > 0
    || Boolean(row.attention.needs_review_reason?.trim())
  );
}

export function rowIsLiveOrAttention(row: SessionAssignmentRowPayload): boolean {
  return (
    row.live_activity.state === "running"
    || row.live_activity.state === "waiting_approval"
    || row.live_activity.state === "stopping"
    || row.live_activity.state === "unknown"
    || rowHasOwnerAttention(row)
    || Boolean(row.attention.external_wait?.trim())
  );
}

export function collectProjectSessions(
  project: ProjectOverviewPayload,
): SessionAssignmentRowPayload[] {
  const seen = new Set<string>();
  const rows: SessionAssignmentRowPayload[] = [];
  for (const outcome of project.outcomes) {
    for (const row of outcome.sessions) {
      if (seen.has(row.assignment_id)) continue;
      seen.add(row.assignment_id);
      rows.push(row);
    }
  }
  for (const row of project.project_sessions) {
    if (seen.has(row.assignment_id)) continue;
    seen.add(row.assignment_id);
    rows.push(row);
  }
  return rows;
}

export function collectLiveStripRows(
  overview: ProjectsOverviewResponse,
): LiveStripRowEntry[] {
  const entries: LiveStripRowEntry[] = [];
  for (const project of overview.projects) {
    for (const row of collectProjectSessions(project)) {
      if (rowIsLiveOrAttention(row)) {
        entries.push({
          projectId: project.id,
          projectName: project.name,
          row,
        });
      }
    }
  }
  return entries;
}
