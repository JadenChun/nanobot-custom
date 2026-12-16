import type { TFunction } from "i18next";

// These are wire reasons, not display strings. Unknown values never reach the UI.
const reasonKeys: Record<string, string> = {
  stale_required_input: "projects.reasons.requiredInput",
  checkout_overlap_refused: "projects.dispatch.checkout_overlap_refused",
  "duplicate_step_claim": "projects.dispatch.duplicate_step_claim",
  worker_busy: "projects.dispatch.worker_busy",
  capacity_exceeded: "projects.dispatch.capacity_exceeded",
  mode_disabled: "projects.dispatch.mode_disabled",
  origin_mismatch: "projects.dispatch.origin_mismatch",
  steer_unavailable: "projects.dispatch.steer_unavailable",
  model_binding_changed: "projects.dispatch.model_binding_changed",
  payload_conflict: "projects.dispatch.payload_conflict",
  receipt_mismatch: "projects.dispatch.receipt_mismatch",
  receipt_missing: "projects.dispatch.unconfirmed",
  gate_pending: "projects.dispatch.pending",
  replacement_pending: "projects.reasons.replacementPending",
  stopped: "projects.result.stopped",
  source_metadata_unavailable: "projects.reasons.sourceUnavailable",
  source_origin_unavailable: "projects.reasons.sourceUnavailable",
  run_state_unavailable: "projects.reasons.sourceUnavailable",
  approvals_unavailable: "projects.reasons.sourceUnavailable",
  session_snapshot_unavailable: "projects.reasons.sourceUnavailable",
  work_store_unavailable: "projects.reasons.sourceUnavailable",
  invalid_source_origin: "projects.reasons.historyUnverified",
  origin_session_key_mismatch: "projects.dispatch.origin_mismatch",
  origin_not_reset: "projects.dispatch.origin_mismatch",
  active_turn_in_progress: "projects.dispatch.worker_busy",
  active_execution_lease: "projects.dispatch.worker_busy",
  pending_approvals_present: "projects.reasons.pendingApprovals",
  unverified_crash_lease: "projects.reasons.historyUnverified",
  unverified_turn_boundary: "projects.reasons.historyUnverified",
  pending_uncommitted_effects: "projects.reasons.historyUnverified",
  unknown_prior_history_rejected: "projects.reasons.historyUnverified",
  mixed_history: "projects.reasons.mixedHistory",
  mixed_history_rejected: "projects.reasons.mixedHistory",
  incompatible_retained_history: "projects.reasons.mixedHistory",
  new_outcome_context_incompatible: "projects.reasons.mixedHistory",
  incompatible_role: "projects.reasons.incompatibleRole",
  cross_project_outcome_mismatch: "projects.reasons.differentProject",
  cross_project_relabeling_rejected: "projects.reasons.differentProject",
  home_session_not_reusable: "projects.reasons.homeSession",
  workspace_access_mode_mismatch: "projects.reasons.workspaceMismatch",
  workspace_scope_mismatch: "projects.reasons.workspaceMismatch",
  project_archived: "projects.reasons.projectArchived",
  outcome_not_open: "projects.reasons.outcomeClosed",
  session_reset_requires_reconnect: "projects.reasons.reconnectRequired",
  session_replaced_requires_replacement: "projects.reasons.replacementPending",
  owner_authority_required: "projects.proposal.explicitOwnerConfirmHint",
};

export function formatProjectReason(reason: string | null | undefined, t: TFunction): string {
  const key = reason && Object.hasOwn(reasonKeys, reason) ? reasonKeys[reason] : null;
  return t(key || "projects.reasons.unavailable");
}

const changedSubjects: Record<string, string> = {
  budget: "budget",
  "budget ceiling": "budget",
  model: "model",
  "model binding": "model",
  "active model": "model",
  workspace: "workspace",
  assignment: "assignment",
  "delivery state": "delivery",
};

const heldReasonKeys: Record<string, string> = {
  "Held · outcome unavailable": "projects.reasons.outcomeClosed",
  "Held · checkout overlap": "projects.dispatch.checkout_overlap_refused",
  "Held · Projects unavailable": "projects.unavailable",
  "Held · authorization interrupted": "projects.reasons.authorizationInterrupted",
  "Held · authorization timed out": "projects.reasons.authorizationTimedOut",
  "Held · interrupted before claim": "projects.reasons.interruptedBeforeSend",
  "Origin changed": "projects.dispatch.origin_mismatch",
};

export function formatHeldReason(reason: string | null, t: TFunction): string {
  if (!reason) return t("projects.dispatch.held");
  // The gateway stores DispatchError.detail in hold_reason, including arbitrary
  // decision subjects with underscores replaced by spaces. Only translate known
  // subjects; never guess from the English delivery_label or expose an unknown one.
  const subject = /^Held · (.+) changed$/.exec(reason)?.[1];
  if (subject) {
    const known = Object.hasOwn(changedSubjects, subject) ? changedSubjects[subject] : null;
    return known
      ? t("projects.dispatch.subjectChanged", { subject: t(`projects.subjects.${known}`) })
      : t("projects.dispatch.stale_required_input");
  }
  if (reason === "stale_required_input") return t("projects.dispatch.stale_required_input");
  const key = Object.hasOwn(heldReasonKeys, reason) ? heldReasonKeys[reason] : null;
  return t("projects.dispatch.heldReason", { reason: key ? t(key) : formatProjectReason(reason, t) });
}
