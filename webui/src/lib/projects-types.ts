export type ModelLocality = "local" | "cloud" | "unknown";
export type OriginStatus = "verified" | "mismatch" | "missing" | "unknown";
export type LiveActivityState =
  | "running"
  | "waiting_approval"
  | "stopping"
  | "idle"
  | "unknown";
export type SettlementCoverageStatus =
  | "covered"
  | "unconfirmed"
  | "failed"
  | "stopped"
  | "interrupted"
  | "unknown"
  | "none";
export type EvidenceAvailability = "available" | "unavailable" | "none";

export interface ProjectsFreshnessPolicy {
  active_refresh_ms: number;  // default 5000
  idle_refresh_ms: number;    // default 30000
  active_stale_ms: number;    // default 10000 (2 missed active intervals)
  idle_stale_ms: number;      // default 60000 (2 missed idle intervals)
}

export interface SourceOriginPayload {
  store_identity: string;
  session_key: string;
  incarnation: string;
  generation: number;
}

export interface ApprovalTargetPayload {
  approval_id: string;
  control_session_key: string;
  session_key: string;
  session_incarnation: string | null;
  run_id: string | null;
  turn_id: string | null;
  effect_id: string | null;
  generation: number | null;
  kind: "native" | "external_harness" | "delegated_child";
  tool_name: string | null;
  summary: string;
  command: string | null;
  save_exclusion_command: string | null;
  child_id: string | null;
}

export interface AttentionItemPayload {
  id: string;
  kind: "question" | "review" | "approval";
  project_id: string;
  project_name: string;
  outcome_id: string | null;
  assignment_id: string | null;
  session_key: string | null;
  chat_id: string | null;
  title: string;
  prompt: string;
  created_at: string | null;
  approval_target: ApprovalTargetPayload | null;
}

export interface SessionLiveActivityPayload {
  state: LiveActivityState;
  direction: string | null;
  direction_sequence: number | null;
  run_id: string | null;
  turn_id: string | null;
  started_at: number | null;
  can_stop: boolean;
}

export interface SessionProgressPayload {
  last_result_summary: string | null;
  last_result_at: string | null;
  next_action: string | null;
  settlement_status: SettlementCoverageStatus;
  last_settled_at: string | null;
  last_settled_disposition: "completed" | "failed" | "stopped" | "interrupted" | null;
  evidence_status: EvidenceAvailability;
}

export interface SessionAttentionPayload {
  external_wait: string | null;
  open_questions: AttentionItemPayload[];
  pending_approvals: ApprovalTargetPayload[];
  needs_review_reason: string | null;
}

export interface SessionAssignmentRowPayload {
  assignment_id: string;
  project_id: string;
  outcome_id: string | null;
  role: string;
  session_key: string;
  chat_id: string | null;
  title: string;
  origin: SourceOriginPayload;
  origin_status: OriginStatus;
  model_preset: string | null;
  model_locality: ModelLocality;
  live_activity: SessionLiveActivityPayload;
  progress: SessionProgressPayload;
  attention: SessionAttentionPayload;
}

export interface OutcomeOverviewPayload {
  id: string;
  project_id: string;
  objective: string;
  criteria: string;
  disposition: "open" | "accepted" | "cancelled";
  held: boolean;
  next_action: string | null;
  revision: number;
  sessions: SessionAssignmentRowPayload[];
}

export interface ProjectCountsPayload {
  open_outcomes: number;
  accepted_outcomes: number;
  cancelled_outcomes: number;
  active_runs: number;
  needs_attention: number;
}

export interface ProjectOverviewPayload {
  id: string;
  name: string;
  purpose: string;
  workspace_refs: string[];
  archived: boolean;
  revision: number;
  summary: string;
  counts: ProjectCountsPayload;
  attention_items: AttentionItemPayload[];
  outcomes: OutcomeOverviewPayload[];
  project_sessions: SessionAssignmentRowPayload[];
}

export interface ProjectsOverviewResponse {
  observed_at: string;
  freshness: ProjectsFreshnessPolicy;
  has_active_runs: boolean;
  active_run_count: number;
  needs_attention_count: number;
  top_attention: AttentionItemPayload | null;
  projects: ProjectOverviewPayload[];
  next_cursor: string | null;
  total_projects: number;
}

export interface ProjectDetailResponse {
  observed_at: string;
  freshness: ProjectsFreshnessPolicy;
  project: ProjectOverviewPayload;
  historical_assignments: SessionAssignmentRowPayload[];
}

export type ProjectsInvalidationReason =
  | "run_state"
  | "direction"
  | "plan"
  | "approval"
  | "settlement"
  | "work"
  | "access";

export interface ProjectsInvalidatedEvent {
  event: "projects_invalidated";
  reason: ProjectsInvalidationReason;
  project_ids: string[] | null;
}
