import type {
  AttentionItemPayload,
  ModelLocality,
  ProjectOverviewPayload,
  ProjectsOverviewResponse,
  SessionAssignmentRowPayload,
  SessionLiveActivityPayload,
  SessionProgressPayload,
} from "@/lib/projects-types";

export function formatLocalityLabel(locality: ModelLocality): "Local" | "Cloud" | "Unknown" {
  switch (locality) {
    case "local":
      return "Local";
    case "cloud":
      return "Cloud";
    default:
      return "Unknown";
  }
}

export function formatModelMetadata(
  modelPreset: string | null,
  locality: ModelLocality,
): string | null {
  const preset = modelPreset?.trim();
  if (preset) {
    return `${preset} · ${formatLocalityLabel(locality)}`;
  }
  if (locality !== "unknown") {
    return formatLocalityLabel(locality);
  }
  return null;
}

export function formatActivityDirection(
  activity: SessionLiveActivityPayload,
): { text: string; unavailable: boolean } {
  const direction = activity.direction?.trim() || "";
  switch (activity.state) {
    case "running":
      return direction
        ? { text: direction, unavailable: false }
        : { text: "Running · direction unavailable", unavailable: true };
    case "waiting_approval":
      return { text: direction || "Waiting for approval", unavailable: false };
    case "stopping":
      return {
        text: direction ? `Stopping · ${direction}` : "Stopping",
        unavailable: false,
      };
    case "unknown":
      return { text: "Activity unknown", unavailable: true };
    case "idle":
    default:
      return { text: "Idle", unavailable: false };
  }
}

export function formatSettlementResult(progress: SessionProgressPayload): string {
  const summary = progress.last_result_summary?.trim() || "";
  switch (progress.settlement_status) {
    case "covered":
      return summary || "Completed";
    case "unconfirmed":
      return summary
        ? `${summary} · Run ended · result unconfirmed`
        : "Run ended · result unconfirmed";
    case "failed":
      return summary ? `Run failed · ${summary}` : "Run failed";
    case "stopped":
      return summary ? `Run stopped · ${summary}` : "Run stopped";
    case "interrupted":
      return summary ? `Run interrupted · ${summary}` : "Run interrupted";
    case "unknown":
      return summary ? `${summary} · Result status unknown` : "Result status unknown";
    case "none":
    default:
      return summary || "No confirmed result yet";
  }
}

export function formatObservedTimestamp(iso: string | null): string | null {
  if (!iso) return null;
  const ms = Date.parse(iso);
  if (!Number.isFinite(ms)) return null;
  try {
    return new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return null;
  }
}

export function formatStripSummary(overview: ProjectsOverviewResponse): string {
  const parts: string[] = [];
  if (overview.active_run_count > 0) {
    parts.push(`${overview.active_run_count} running`);
  }
  if (overview.needs_attention_count > 0) {
    parts.push(`${overview.needs_attention_count} needs you`);
  }
  if (parts.length === 0) {
    return "All idle";
  }
  return parts.join(" · ");
}

export function formatAttentionKindLabel(kind: AttentionItemPayload["kind"]): string {
  switch (kind) {
    case "approval":
      return "Approval";
    case "review":
      return "Review";
    case "question":
    default:
      return "Question";
  }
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
