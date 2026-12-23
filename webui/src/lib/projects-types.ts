export type ModelLocality = "local" | "cloud" | "unknown";
export type OriginStatus = "verified" | "mismatch" | "origin_reset" | "missing" | "unknown";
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

export interface QuestionChoicePayload {
  id: string;
  label: string;
  value: string;
}

export interface InterveningDirectInputPayload {
  current_source_revision: number;
  event_ids: string[];
  previews: string[];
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
  question_entry_id?: string | null;
  question_revision?: number | null;
  question_subject?: string | null;
  recipient_label?: string | null;
  amount_or_value?: string | null;
  choices?: QuestionChoicePayload[];
  allow_custom_answer?: boolean;
  intervening_direct_input?: InterveningDirectInputPayload | null;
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
  dispatch_capabilities?: DispatchCapabilitiesPayload;
  active_dispatches?: DispatchStatusPayload[];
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
  assignment_revision?: number;
  can_reconnect?: boolean;
  recovery_required?: boolean;
  current_live_origin?: SourceOriginPayload | null;
  open_question?: AttentionItemPayload | null;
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
  outcome_revision?: number;
  readiness_label?: string | null;
  flagged_review_count?: number;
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
  /** Active sessions currently executing, excluding approval waits and stopping runs. */
  running_run_count?: number;
  needs_attention_count: number;
  top_attention: AttentionItemPayload | null;
  projects: ProjectOverviewPayload[];
  next_cursor: string | null;
  total_projects: number;
  dispatch_capabilities?: DispatchCapabilitiesPayload;
  work_proposals?: WorkProposalPayload[];
  resolved_proposal_ids?: string[];
}

export interface ProjectDecisionPayload {
  entry_id: string;
  subject: string;
  value: string;
  revision: number;
  reason: string | null;
  prior_entry_id: string | null;
  updated_at: string;
}

export interface FlaggedResultPayload {
  entry_id: string;
  assignment_id: string | null;
  summary: string;
  stale_reason: string;
  superseded_subject: string;
  used_revision: number;
  current_revision: number;
}

export interface SharedArtifactPayload {
  id: string;
  target_assignment_id: string;
  label: string;
  byte_size: number;
  media_type: string;
  status: "active" | "revoked" | "expired";
  created_at: string;
}

export interface ProjectDetailResponse {
  creation?: ProjectCreationOptions;
  dispatch_capabilities?: DispatchCapabilitiesPayload;
  active_dispatches?: DispatchStatusPayload[];
  observed_at: string;
  freshness: ProjectsFreshnessPolicy;
  project: ProjectOverviewPayload;
  historical_assignments: SessionAssignmentRowPayload[];
  /** Linked sessions the owner put away. Absent on older gateways. */
  archived_sessions?: SessionAssignmentRowPayload[];
  decisions?: ProjectDecisionPayload[];
  flagged_results?: FlaggedResultPayload[];
  shared_artifacts?: SharedArtifactPayload[];
  mutations_enabled?: boolean;
}

export type ProjectMutationAction =
  | "projects.creation.preview"
  | "projects.creation.confirm"
  | "projects.creation.reconcile"
  | "projects.launch.abandon"
  | "projects.worktree.discard"
  | "projects.worktree.remove"
  | "projects.dispatch.confirm"
  | "projects.dispatch.withdraw"
  | "projects.project.create"
  | "projects.outcome.create"
  | "projects.outcome.update"
  | "projects.assignment.attach"
  | "projects.assignment.archive"
  | "projects.assignment.reconnect"
  | "projects.question.resolve"
  | "projects.decision.correct"
  | "projects.artifact.share"
  | "projects.artifact.revoke"
  | "projects.project.purge";

export type ProjectMutationErrorCode =
  | "confirmation_mismatch"
  | "project_busy"
  | "duplicate_step_claim"
  | "stale_required_input"
  | "checkout_overlap_refused"
  | "mode_disabled"
  | "capacity_exceeded"
  | "origin_mismatch"
  | "worker_busy"
  | "steer_unavailable"
  | "model_binding_changed"
  | "direct_input_conflict"
  | "revision_conflict"
  | "launch_held"
  | "worktree_dirty"
  | "worktree_in_use"
  | "worktree_unverified"
  | "payload_conflict"
  | "reuse_denied"
  | "already_resolved"
  | "invalid_request"
  | "not_found"
  | "forbidden"
  | "projects_unavailable";

export interface DirectInputConflictDetails {
  assignment_id: string;
  session_key: string;
  question_source_revision: number;
  current_source_revision: number;
  intervening_event_ids: string[];
  intervening_previews: string[];
}

export interface AlreadyResolvedDetails {
  decision_entry_id: string;
  decision_revision: number;
  current_value: string;
}

export interface ReuseDeniedDetails {
  reason_code: string;
  requires_fresh_session: boolean;
}

export interface ProjectMutationErrorEnvelope {
  error: ProjectMutationErrorCode | string;
  detail: string;
  details?: Record<string, unknown>;
}

export interface DirectInputResolutionPayload {
  disposition: "confirm_meaning" | "mark_unrelated";
  observed_source_revision: number;
  observed_event_ids: string[];
}

export interface ResolveQuestionRequest {
  operation_id?: string;
  project_id: string;
  question_entry_id: string;
  expected_revision: number;
  answer_value: string;
  selected_option_id?: string | null;
  reason?: string | null;
  direct_input_resolution?: DirectInputResolutionPayload | null;
}

export interface ResolveQuestionResponse {
  operation_id: string;
  replayed: boolean;
  question_entry_id: string;
  decision_entry_id: string;
  decision_subject: string;
  decision_revision: number;
  decision_value: string;
  readiness_label: string;
  dispatched: boolean;
}

export interface CorrectDecisionRequest {
  operation_id?: string;
  project_id: string;
  decision_entry_id: string;
  expected_revision: number;
  new_value: string;
  reason?: string | null;
}

export interface CorrectDecisionResponse {
  operation_id: string;
  replayed: boolean;
  prior_decision_entry_id: string;
  decision_entry_id: string;
  decision_subject: string;
  decision_revision: number;
  previous_value: string;
  decision_value: string;
  reason: string | null;
  flagged_entry_ids: string[];
  readiness_label: string;
  dispatched: boolean;
}

export interface CreateProjectRequest {
  operation_id?: string;
  name: string;
  purpose?: string;
  workspace_refs?: string[];
}

export interface CreateProjectResponse {
  operation_id: string;
  replayed: boolean;
  project: ProjectOverviewPayload;
}

export interface CreateOutcomeRequest {
  operation_id?: string;
  project_id: string;
  objective: string;
  criteria?: string;
}

export interface CreateOutcomeResponse {
  operation_id: string;
  replayed: boolean;
  outcome: OutcomeOverviewPayload;
}

export interface UpdateOutcomeRequest {
  operation_id?: string;
  project_id: string;
  outcome_id: string;
  expected_revision: number;
  disposition?: "open" | "accepted" | "cancelled";
  held?: boolean;
  next_action?: string | null;
}

export interface UpdateOutcomeResponse {
  operation_id: string;
  replayed: boolean;
  outcome: OutcomeOverviewPayload;
}

export interface AttachAssignmentRequest {
  operation_id?: string;
  project_id: string;
  outcome_id?: string | null;
  role: string;
  session_key: string;
  expected_origin?: SourceOriginPayload | null;
}

export interface AttachAssignmentResponse {
  operation_id: string;
  replayed: boolean;
  assignment: SessionAssignmentRowPayload;
}

export interface ArchiveAssignmentRequest {
  operation_id?: string;
  project_id: string;
  assignment_id: string;
  archived: boolean;
  expected_revision: number;
}

export interface ArchiveAssignmentResponse {
  operation_id: string;
  replayed: boolean;
  changed: boolean;
  assignment: { id: string; revision: number; archived_at: string | null };
}

export interface ReconnectAssignmentRequest {
  operation_id?: string;
  project_id: string;
  assignment_id: string;
  expected_revision: number;
  new_origin: SourceOriginPayload;
}

export interface ReconnectAssignmentResponse {
  operation_id: string;
  replayed: boolean;
  retired_assignment_id: string;
  assignment: SessionAssignmentRowPayload;
  revoked_artifact_ids: string[];
}

export interface ShareArtifactRequest {
  operation_id?: string;
  project_id: string;
  target_assignment_id: string;
  source_session_key: string;
  source_path: string;
  label?: string;
  media_type?: string;
  ttl_seconds?: number;
}

export interface ShareArtifactResponse {
  operation_id: string;
  replayed: boolean;
  artifact: SharedArtifactPayload;
}

export interface RevokeArtifactRequest {
  operation_id?: string;
  project_id: string;
  artifact_id: string;
  reason?: string;
}

export interface RevokeArtifactResponse {
  operation_id: string;
  replayed: boolean;
  artifact: SharedArtifactPayload;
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

export interface RoleModelDefaultPayload {
  preset: string;
  reasoning_effort: string | null;
  description?: string | null;
  provider?: string | null;
  model?: string | null;
  locality: ModelLocality;
}

export interface AvailableModelPresetPayload {
  name: string;
  model: string;
  provider: string;
  locality: ModelLocality;
  supported_reasoning_efforts: string[];
}

export interface SuperAgentModelRoutingPayload {
  main_assistant: string;
  main_assistant_locality: ModelLocality;
  role_defaults: Record<string, RoleModelDefaultPayload>;
  available_presets: AvailableModelPresetPayload[];
  auto_approve_session_launch?: boolean;
}

export interface RoleModelDefaultUpdatePayload {
  preset: string;
  reasoning_effort?: string | null;
  description?: string | null;
}

export interface UpdateSuperAgentModelRoutingRequest {
  main_assistant: string;
  role_defaults: Record<string, RoleModelDefaultUpdatePayload>;
  auto_approve_session_launch?: boolean;
}

export type WorkProposalMode =
  | "read_only"
  | "reuse_idle"
  | "steer_active"
  | "queue_next_turn"
  | "start_fresh"
  | "confirm_decision"
  | "clarify";

export type WorkProposalModelScope = "this_action" | "session_default" | "role_default";

export interface WorkProposalEvidencePayload {
  kind: string;
  entry_id: string;
  label: string;
  verified: boolean;
}

export interface WorkProposalModelChoicePayload {
  preset: string;
  provider: string;
  model: string;
  locality: ModelLocality;
  reasoning_effort: string | null;
  config_fingerprint: string;
  scope: WorkProposalModelScope;
  locality_disclosure: string;
  matches_requested_locality: boolean;
}

export interface WorkProposalWorkspaceScopePayload {
  folder_path: string | null;
  shared_context_summary: string;
  grants_new_access: boolean;
}

export type WorkProposalInc2OwnerAction =
  | "projects.question.resolve"
  | "projects.decision.correct"
  | "projects.outcome.update"
  | "projects.assignment.attach";

export interface WorkProposalOwnerActionHint {
  action: WorkProposalInc2OwnerAction | string;
  label?: string | null;
  payload?: Record<string, unknown> | null;
  params?: Record<string, unknown> | null;
  attention_item?: AttentionItemPayload | null;
  [key: string]: unknown;
}

export interface WorkProposalPayload extends Partial<{
  [K in keyof DispatchContext]: DispatchContext[K] | null;
}> {
  proposal_id: string;
  managed?: boolean;
  work_summary?: string | null;
  sending?: boolean;
  delivery_unconfirmed?: boolean;
  replacement?: string | null;
  blocked_reason?: string | null;
  workspace_conflict?: { scope: string | null; label: string } | null;
  presentation_id: string | null;
  mode: WorkProposalMode;
  executable_in_inc3: boolean;
  project_id: string | null;
  project_name: string | null;
  outcome_id: string | null;
  outcome_objective: string | null;
  destination_assignment_id: string | null;
  destination_session_key: string | null;
  destination_label: string | null;
  role: string | null;
  instruction: string | null;
  source_evidence: WorkProposalEvidencePayload[];
  model_choice: WorkProposalModelChoicePayload | null;
  workspace_scope: WorkProposalWorkspaceScopePayload;
  fit_rationale: string;
  warnings: string[];
  clarification_prompt: string | null;
  owner_action_hint: WorkProposalOwnerActionHint | null;
}

export type DispatchMode = "start" | "steer" | "next_turn";
export type DispatchCapabilitiesPayload = Record<DispatchMode, boolean> & {
  auto_approve?: boolean;
};
export type DispatchStatus =
  | "pending_claim" | "claimed" | "queued" | "authorized" | "consumed"
  | "held" | "rejected" | "unconfirmed" | "withdrawn";

export interface DispatchReceiptPayload {
  receipt_id: string;
  admitted_turn_id: string | null;
  followup_id: string | null;
}

interface DispatchContext {
  step_id: string;
  step_revision: number;
  assignment_revision: number;
  required_inputs: Record<string, number>;
  expected_origin: SourceOriginPayload;
  target_run_id: string | null;
  target_turn_id: string | null;
  predecessor_turn_id: string | null;
}

export interface ConfirmDispatchRequest extends DispatchContext {
  operation_id: string;
  project_id: string;
  outcome_id: string | null;
  assignment_id: string;
  mode: DispatchMode;
  instruction: string;
  model_binding: Pick<WorkProposalModelChoicePayload,
    "preset" | "provider" | "model" | "locality" | "reasoning_effort" | "config_fingerprint">;
  allow_manual_overlap_override: boolean;
}

export interface DispatchStatusPayload {
  operation_id: string;
  replayed: boolean;
  action_id: string;
  project_id: string;
  assignment_id: string;
  session_key: string;
  mode: DispatchMode;
  status: DispatchStatus;
  delivery_label: string;
  hold_reason: string | null;
  review_flagged: boolean;
  destination_label: string;
  model_label: string;
  overlap_warning: string | null;
  receipt: DispatchReceiptPayload | null;
}

export type ConfirmDispatchResponse = DispatchStatusPayload;

export interface WithdrawDispatchRequest {
  operation_id: string;
  project_id: string;
  action_id: string;
}

export interface WithdrawDispatchResponse {
  operation_id: string;
  replayed: boolean;
  action_id: string;
  status: "withdrawn" | "authorized" | "consumed" | "unconfirmed" | "held";
  withdrawn_before_claim: boolean;
  reconciliation_requested: boolean;
  delivery_label: string;
}

export interface CreationItem {
  worktree_path?: string;
  worktree_branch?: string;
  worktree_present?: boolean;
  worktree_removable?: boolean;
  worktree_launchable?: boolean;
  preview_id: string;
  digest: string;
  state: "preview" | "pending" | "ready" | "failed" | "discarded";
  failure_reason?: string | null;
  kind: "session" | "worktree";
  workspace: string;
  destination?: string;
  branch?: string;
  base?: string;
  notice?: string;
  title?: string;
  role?: string;
  preset?: string;
  model?: string;
  effort?: string;
  replaces?: string | null;
  outcome_id?: string | null;
  allocation?: "reserved" | "allocated" | "unknown" | "linked" | "abandoned" | null;
  session_key?: string | null;
}

export interface ProjectCreationOptions {
  roots: string[];
  presets: string[];
  items: CreationItem[];
}
