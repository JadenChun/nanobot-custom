import type { ProjectsOverviewResponse, ProjectOverviewPayload, WorkProposalPayload } from "./projects-types";
import type { UIMessage } from "./types";

const MAX_PROPOSALS = 5;
const DISMISSED_PROPOSALS_STORAGE_KEY = "kohaku:dismissed-work-proposals:v1";
const MAX_DISMISSED_PROPOSALS = 200;

export function loadDismissedWorkProposals(): ReadonlySet<string> {
  try {
    const raw = window.localStorage.getItem(DISMISSED_PROPOSALS_STORAGE_KEY);
    if (!raw) return new Set();
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return new Set();
    return new Set(parsed.filter((item): item is string => typeof item === "string" && item.length > 0));
  } catch {
    return new Set();
  }
}

export function saveDismissedWorkProposals(keys: ReadonlySet<string>): void {
  try {
    const trimmed = [...keys].slice(-MAX_DISMISSED_PROPOSALS);
    window.localStorage.setItem(DISMISSED_PROPOSALS_STORAGE_KEY, JSON.stringify(trimmed));
  } catch {
    // Ignore storage quota or private-mode failures.
  }
}

const modes = new Set([
  "read_only", "reuse_idle", "steer_active", "queue_next_turn", "start_fresh",
  "clarify",
]);
const scopes = new Set(["this_action", "session_default", "role_default"]);
const localities = new Set(["local", "cloud", "unknown"]);

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
function text(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}
function nullableText(value: unknown): value is string | null {
  return value === null || typeof value === "string";
}
function positiveInt(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0;
}
function origin(value: unknown): boolean {
  return record(value) && text(value.store_identity) && text(value.session_key)
    && text(value.incarnation) && typeof value.generation === "number"
    && Number.isSafeInteger(value.generation) && value.generation >= 0;
}

/** Validate the wire boundary before allowing any nested payload into a card. */
function isProposal(value: unknown): value is WorkProposalPayload {
  if (!record(value) || !text(value.proposal_id) || !text(value.mode) || !modes.has(value.mode)
    || typeof value.executable_in_inc3 !== "boolean" || typeof value.fit_rationale !== "string"
    || !["presentation_id", "project_id", "project_name", "destination_assignment_id",
      "destination_session_key", "destination_label", "role", "instruction",
      "clarification_prompt"].every(key => nullableText(value[key]))
    || (value.workspace_conflict != null && (!record(value.workspace_conflict)
      || !nullableText(value.workspace_conflict.scope) || typeof value.workspace_conflict.label !== "string"))
    || !Array.isArray(value.warnings) || !value.warnings.every(w => typeof w === "string")
    || !Array.isArray(value.source_evidence) || !value.source_evidence.every(e => record(e)
      && text(e.kind) && text(e.entry_id) && typeof e.label === "string" && typeof e.verified === "boolean")
    || !record(value.workspace_scope) || !nullableText(value.workspace_scope.folder_path)
    || typeof value.workspace_scope.shared_context_summary !== "string"
    || value.workspace_scope.grants_new_access !== false) return false;
  const model = value.model_choice;
  if (model !== null && (!record(model) || !text(model.preset) || !text(model.provider)
    || !text(model.model) || !text(model.locality) || !localities.has(model.locality)
    || !nullableText(model.reasoning_effort) || !text(model.config_fingerprint)
    || !text(model.scope) || !scopes.has(model.scope) || typeof model.locality_disclosure !== "string"
    || typeof model.matches_requested_locality !== "boolean")) return false;
  return (value.step_id == null || text(value.step_id))
    && (value.step_revision == null || positiveInt(value.step_revision))
    && (value.assignment_revision == null || positiveInt(value.assignment_revision))
    && (value.expected_origin == null || origin(value.expected_origin))
    && ["target_run_id", "target_turn_id", "predecessor_turn_id"].every(key => (
      value[key] == null || text(value[key])
    ));
}

/** Only completed tool results in the designated Home transcript can propose work. */
export function extractWorkProposals(
  messages: readonly UIMessage[],
  sessionKey: string | null,
  homeSessionKey: string | null,
): WorkProposalPayload[] {
  if (!homeSessionKey || sessionKey !== homeSessionKey) return [];
  const latest = new Map<string, WorkProposalPayload>();
  for (const message of messages) {
    if (!record(message) || message.role !== "tool" || message.kind !== "trace"
      || !Array.isArray(message.toolEvents)) continue;
    for (const event of message.toolEvents) {
      if (!record(event) || (event.name !== "propose_work_action" && event.name !== "manage_chats" && event.name !== "manage_projects") || event.phase !== "end" || event.error != null) continue;
      let value: unknown = event.result;
      if (typeof value === "string") {
        try { value = JSON.parse(value); } catch { continue; }
      }
      if (!isProposal(value)) continue;
      if (value.mode !== "clarify") {
        // Only a clarification can be superseded without the owner acting on it.
        for (const [id, prev] of [...latest.entries()]) {
          if (
            prev.mode === "clarify"
            && (prev.project_id === value.project_id || prev.project_id === null)
          ) {
            latest.delete(id);
            continue;
          }
        }
      }
      latest.delete(value.proposal_id);
      latest.set(value.proposal_id, value);
    }
  }
  return [...latest.values()].slice(-MAX_PROPOSALS);
}

/** Missing or changed overview evidence cannot make an old proposal executable. */
export function isWorkProposalStale(
  proposal: WorkProposalPayload,
  project: ProjectOverviewPayload | undefined,
  others: ProjectsOverviewResponse["other_chats"] = [],
): boolean {
  // Hidden and archived chats may be absent from the summary. The gateway checks their identity.
  if (proposal.managed && proposal.chat_action) return false;
  if (proposal.step_id == null && proposal.assignment_revision == null) return false;
  if (proposal.project_id && (!project || project.archived)) return true;
  const assignment = (project?.project_sessions ?? others)
    .find(row => row.assignment_id === proposal.destination_assignment_id);
  const expected = proposal.expected_origin;
  return !assignment || assignment.assignment_revision !== proposal.assignment_revision
    || assignment.origin_status !== "verified" || !expected
    || assignment.origin.session_key !== proposal.destination_session_key
    || assignment.origin.store_identity !== expected.store_identity
    || assignment.origin.incarnation !== expected.incarnation
    || assignment.origin.generation !== expected.generation;
}
