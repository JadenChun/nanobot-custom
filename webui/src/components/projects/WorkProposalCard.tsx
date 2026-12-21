import { formatHeldReason, formatProjectReason } from "./project-reasons";
import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  FolderLock,
  HelpCircle,
  Loader2,
  ShieldCheck,
  X,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import {
  attachProjectAssignment,
  confirmProjectDispatch,
  correctProjectDecision,
  createProjectOperationId,
  parseProjectMutationError,
  projectCreation,
  resolveProjectQuestion,
  updateProjectOutcome,
  type WebUIMutationTransport,
} from "@/lib/api";
import type {
  AttachAssignmentRequest,
  ConfirmDispatchRequest,
  ConfirmDispatchResponse,
  DispatchCapabilitiesPayload,
  DispatchMode,
  CorrectDecisionRequest,
  ModelLocality,
  ResolveQuestionRequest,
  SessionAssignmentRowPayload,
  UpdateOutcomeRequest,
  WorkProposalInc2OwnerAction,
  WorkProposalMode,
  WorkProposalModelScope,
  WorkProposalOwnerActionHint,
  WorkProposalPayload,
} from "@/lib/projects-types";
import { cn } from "@/lib/utils";
import { deriveStartFreshTitle } from "@/lib/workProposals";
import { useOptionalClient } from "@/providers/ClientProvider";

import { DispatchStatusBadge, dispatchButton } from "./DispatchStatusBadge";

const ROUTED_SEND_MODES = new Set<WorkProposalMode>([
  "reuse_idle",
  "steer_active",
  "queue_next_turn",
  "start_fresh",
]);

const ALLOWED_INC2_OWNER_ACTIONS = new Set<WorkProposalInc2OwnerAction>([
  "projects.question.resolve",
  "projects.decision.correct",
  "projects.outcome.update",
  "projects.assignment.attach",
]);

export interface WorkProposalCardProps {
  proposal: WorkProposalPayload;
  replaceAssignment?: SessionAssignmentRowPayload | null;
  dispatchCapabilities?: DispatchCapabilitiesPayload;
  onDispatchConfirmed?: (res: ConfirmDispatchResponse) => void;
  activeDispatches?: ConfirmDispatchResponse[];
  transport?: WebUIMutationTransport | null;
  mutationsEnabled?: boolean;
  isStale?: boolean;
  onOpenChat?: (sessionKey: string) => void;
  onConfirmDecision?: (proposal: WorkProposalPayload) => Promise<unknown> | void;
  onConfirmed?: (proposal: WorkProposalPayload, result?: unknown) => void;
  onDismiss?: (proposalId: string) => void;
  onRefresh?: () => void;
  className?: string;
  testId?: string;
}

function isAllowedInc2Action(action: string): action is WorkProposalInc2OwnerAction {
  return ALLOWED_INC2_OWNER_ACTIONS.has(action as WorkProposalInc2OwnerAction);
}

function extractHintParams(hint: WorkProposalOwnerActionHint): Record<string, unknown> {
  if (hint.payload && typeof hint.payload === "object") {
    return hint.payload;
  }
  if (hint.params && typeof hint.params === "object") {
    return hint.params;
  }
  const rest: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(hint)) {
    if (
      key === "action"
      || key === "label"
      || key === "payload"
      || key === "params"
      || key === "attention_item"
    ) {
      continue;
    }
    rest[key] = value;
  }
  return rest;
}

function formatModeLabel(
  mode: WorkProposalMode,
  t: ReturnType<typeof useTranslation>["t"],
): string {
  switch (mode) {
    case "read_only":
      return t("projects.proposal.modes.read_only", { defaultValue: "Read-only" });
    case "reuse_idle":
      return t("projects.proposal.modes.reuse_idle", { defaultValue: "Reuse idle" });
    case "steer_active":
      return t("projects.proposal.modes.steer_active", { defaultValue: "Steer active" });
    case "queue_next_turn":
      return t("projects.proposal.modes.queue_next_turn", { defaultValue: "Next turn" });
    case "start_fresh":
      return t("projects.proposal.modes.start_fresh", { defaultValue: "New session" });
    case "confirm_decision":
      return t("projects.proposal.modes.confirm_decision", { defaultValue: "Confirm decision" });
    case "clarify":
    default:
      return t("projects.proposal.modes.clarify", { defaultValue: "Needs clarification" });
  }
}

function formatLocalityLabel(
  locality: ModelLocality,
  t: ReturnType<typeof useTranslation>["t"],
): string {
  switch (locality) {
    case "local":
      return t("projects.proposal.locality.local", { defaultValue: "Local" });
    case "cloud":
      return t("projects.proposal.locality.cloud", { defaultValue: "Cloud" });
    default:
      return t("projects.proposal.locality.unknown", { defaultValue: "Unknown" });
  }
}

function formatModelScopeLabel(
  scope: WorkProposalModelScope,
  t: ReturnType<typeof useTranslation>["t"],
): string {
  switch (scope) {
    case "this_action":
      return t("projects.proposal.modelScope.this_action", { defaultValue: "This action" });
    case "session_default":
      return t("projects.proposal.modelScope.session_default", { defaultValue: "Session default" });
    case "role_default":
    default:
      return t("projects.proposal.modelScope.role_default", { defaultValue: "Role default" });
  }
}

function defaultConfirmButtonLabel(
  action: WorkProposalInc2OwnerAction,
  t: ReturnType<typeof useTranslation>["t"],
): string {
  switch (action) {
    case "projects.question.resolve":
      return t("projects.proposal.confirmActions.resolveQuestion", {
        defaultValue: "Confirm & save decision",
      });
    case "projects.decision.correct":
      return t("projects.proposal.confirmActions.correctDecision", {
        defaultValue: "Confirm & correct decision",
      });
    case "projects.outcome.update":
      return t("projects.proposal.confirmActions.updateOutcome", {
        defaultValue: "Confirm & update outcome",
      });
    case "projects.assignment.attach":
      return t("projects.proposal.confirmActions.attachAssignment", {
        defaultValue: "Confirm & link chat",
      });
  }
}

async function executeInc2OwnerHint(
  transport: WebUIMutationTransport,
  hint: WorkProposalOwnerActionHint,
  operationId: string,
  t: ReturnType<typeof useTranslation>["t"],
): Promise<unknown> {
  const params = extractHintParams(hint);
  switch (hint.action) {
    case "projects.question.resolve":
      return resolveProjectQuestion(transport, {
        ...(params as unknown as ResolveQuestionRequest),
        operation_id: operationId,
      });
    case "projects.decision.correct":
      return correctProjectDecision(transport, {
        ...(params as unknown as CorrectDecisionRequest),
        operation_id: operationId,
      });
    case "projects.outcome.update":
      return updateProjectOutcome(transport, {
        ...(params as unknown as UpdateOutcomeRequest),
        operation_id: operationId,
      });
    case "projects.assignment.attach":
      return attachProjectAssignment(transport, {
        ...(params as unknown as AttachAssignmentRequest),
        operation_id: operationId,
      });
    default:
      throw new Error(t("projects.reasons.unavailable"));
  }
}

export function WorkProposalCard({
  proposal,
  replaceAssignment = null,
  dispatchCapabilities,
  onDispatchConfirmed,
  activeDispatches,
  transport: propTransport,
  mutationsEnabled = true,
  isStale = false,
  onOpenChat,
  onConfirmDecision,
  onConfirmed,
  onDismiss,
  onRefresh,
  className,
  testId,
}: WorkProposalCardProps) {
  const { t } = useTranslation();
  const clientCtx = useOptionalClient();
  const transport = propTransport ?? clientCtx?.client ?? null;

  const [submitting, setSubmitting] = useState(false);
  const [showFullPrompt, setShowFullPrompt] = useState(false);
  const [confirmedReceipt, setConfirmedReceipt] = useState<{ label: string } | null>(null);
  const [confirmError, setConfirmError] = useState<{ detail: string; canRetry: boolean } | null>(null);
  const intentRef = useRef<{ signature: string; operationId: string } | null>(null);

  useEffect(() => {
    setSubmitting(false);
    setConfirmedReceipt(null);
    setConfirmError(null);
    intentRef.current = null;
  }, [proposal.proposal_id, proposal.mode]);

  const isClarify = proposal.mode === "clarify";
  const intent = dispatchIntent(proposal);
  const canLaunchStartFresh = Boolean(
    proposal.mode === "start_fresh"
    && mutationsEnabled
    && transport
    && proposal.project_id
    && proposal.workspace_scope.folder_path
    && !proposal.workspace_scope.grants_new_access,
  );
  const isRoutedPreview = ROUTED_SEND_MODES.has(proposal.mode);
  const hint = proposal.owner_action_hint;
  const canShowOwnerConfirm = Boolean(
    !isClarify
    && !isRoutedPreview
    && proposal.mode === "confirm_decision"
    && proposal.executable_in_inc3 === true
    && hint
    && isAllowedInc2Action(hint.action),
  );
  const canExecuteOwnerConfirm = Boolean(
    canShowOwnerConfirm
    && mutationsEnabled
    && !isStale
    && (onConfirmDecision || transport),
  );

  const stableOperationId = (): string => {
    const signature = JSON.stringify({
      proposal_id: proposal.proposal_id,
      action: hint?.action ?? null,
      params: hint ? extractHintParams(hint) : null,
    });
    if (intentRef.current && intentRef.current.signature === signature) {
      return intentRef.current.operationId;
    }
    const operationId = createProjectOperationId("op_prop");
    intentRef.current = { signature, operationId };
    return operationId;
  };

  const handleConfirm = async () => {
    if (!canShowOwnerConfirm || !canExecuteOwnerConfirm || !hint || submitting) return;
    setSubmitting(true);
    setConfirmError(null);
    try {
      const result = onConfirmDecision
        ? await onConfirmDecision(proposal)
        : await executeInc2OwnerHint(transport!, hint, stableOperationId(), t);
      const resultRecord = result && typeof result === "object"
        ? (result as Record<string, unknown>)
        : null;
      const readinessLabel =
        resultRecord && typeof resultRecord.readiness_label === "string" && resultRecord.readiness_label.trim()
          ? resultRecord.readiness_label.trim()
          : t("projects.proposal.confirmedSaved", {
              defaultValue: "Confirmed and saved.",
            });
      setConfirmedReceipt({ label: readinessLabel });
      onConfirmed?.(proposal, result);
    } catch (err) {
      const parsed = parseProjectMutationError(err);
      if (parsed) {
        setConfirmError({
          detail: parsed.detail,
          canRetry: parsed.code === "projects_unavailable" || parsed.status >= 500,
        });
      } else {
        setConfirmError({
          detail:
            err instanceof Error && err.message
              ? err.message
              : t("projects.proposal.confirmFailed", {
                  defaultValue: "Could not confirm decision. Try again.",
                }),
          canRetry: true,
        });
      }
    } finally {
      setSubmitting(false);
    }
  };

  const modeLabel = formatModeLabel(proposal.mode, t);
  const modelChoice = proposal.model_choice;
  const localityText = modelChoice ? formatLocalityLabel(modelChoice.locality, t) : null;
  const localityDisclosureText = modelChoice
    ? (
        modelChoice.locality_disclosure?.trim()
        || t("projects.proposal.localityDisclosureFallback", {
          defaultValue: "Context will be sent to {{locality}} ({{provider}} / {{model}}).",
          locality: localityText,
          provider: modelChoice.provider,
          model: modelChoice.model,
        })
      )
    : null;

  const confirmButtonLabel =
    hint && isAllowedInc2Action(hint.action)
      ? (hint.label?.trim() || defaultConfirmButtonLabel(hint.action, t))
      : "";

  const headerProject = proposal.project_name?.trim() || null;
  const headerDestination = proposal.destination_label?.trim() || null;
  const headerRole = proposal.role?.trim() || null;

  return (
    <section
      aria-label={t("projects.proposal.cardAria", {
        defaultValue: "Work proposal: {{mode}}",
        mode: modeLabel,
      })}
      data-testid={testId ?? `work-proposal-card-${proposal.proposal_id}`}
      data-mode={proposal.mode}
      className={cn(
        "min-w-0 space-y-3 rounded-lg border border-border/80 bg-card px-3.5 py-3 text-foreground",
        className,
      )}
    >
      {/* Header: Project, destination & role, mode badge, dismiss */}
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-medium text-muted-foreground">
            <span
              data-testid="work-proposal-mode-badge"
              data-mode={proposal.mode}
              className="inline-flex items-center rounded-full border border-border/80 bg-muted/55 px-2.5 py-0.5 text-[11px] font-medium text-foreground"
            >
              {modeLabel}
            </span>
            {headerProject ? (
              <span className="truncate font-semibold text-foreground">{headerProject}</span>
            ) : null}
            {headerDestination ? (
              <>
                <span aria-hidden>·</span>
                <span className="truncate text-foreground/90">{headerDestination}</span>
              </>
            ) : null}
            {headerRole ? (
              <span className="rounded border border-border/75 bg-muted/35 px-1.5 py-0.5 text-[10.5px] text-muted-foreground">
                {headerRole}
              </span>
            ) : null}
          </div>
          {proposal.outcome_objective ? (
            <p className="break-words text-[12px] text-muted-foreground [overflow-wrap:anywhere]">
              {proposal.outcome_objective}
            </p>
          ) : null}
        </div>
        {onDismiss ? (
          <button
            type="button"
            aria-label={t("projects.proposal.dismiss", { defaultValue: "Dismiss proposal" })}
            onClick={() => onDismiss(proposal.proposal_id)}
            className="touch-target inline-flex min-h-11 min-w-11 shrink-0 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground"
          >
            <X className="h-4 w-4" aria-hidden />
          </button>
        ) : null}
      </div>

      {/* Clarify mode: prompt & zero commit actions */}
      {isClarify ? (
        <div
          data-testid="work-proposal-clarification"
          className="flex items-start gap-2 rounded-md border border-border/80 bg-muted/35 px-3 py-2.5 text-[12.5px]"
        >
          <HelpCircle className="mt-0.5 h-4 w-4 shrink-0 text-foreground" aria-hidden />
          <div className="min-w-0 flex-1 space-y-0.5">
            <p className="text-[11px] font-medium text-muted-foreground">
              {t("projects.proposal.clarificationTitle", {
                defaultValue: "Clarification needed before taking action",
              })}
            </p>
            <p className="break-words text-foreground [overflow-wrap:anywhere]">
              {proposal.clarification_prompt?.trim()
                || t("projects.proposal.clarificationFallback", {
                  defaultValue: "Please clarify which project, target, or decision you mean.",
                })}
            </p>
          </div>
        </div>
      ) : null}

      {isStale ? (
        <div role="status" data-testid="work-proposal-stale"
          className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border p-3 text-xs">
          <span>{t("projects.proposal.staleNotice")}</span>
          {onRefresh ? <button type="button" className={dispatchButton} onClick={onRefresh}>
            {t("projects.actions.refresh")}
          </button> : null}
        </div>
      ) : null}

      {/* Compact proposed instruction summary with optional full prompt reveal */}
      {proposal.instruction?.trim() ? (() => {
        const text = proposal.instruction.trim();
        const isLong = text.length > 160 || text.includes("\n");
        return (
          <div
            data-testid="work-proposal-instruction"
            className="space-y-1 rounded-md border border-border/60 bg-muted/20 px-3 py-2"
          >
            <p
              className={cn(
                "break-words text-[13px] leading-snug text-foreground [overflow-wrap:anywhere]",
                isLong && !showFullPrompt && "line-clamp-2",
              )}
            >
              {text}
            </p>
            {isLong ? (
              <button
                type="button"
                onClick={() => setShowFullPrompt((open) => !open)}
                className="text-[11px] font-medium text-muted-foreground transition-colors hover:text-foreground"
              >
                {showFullPrompt
                  ? t("projects.proposal.hidePrompt", { defaultValue: "Hide full prompt" })
                  : t("projects.proposal.showPrompt", { defaultValue: "Show full prompt" })}
              </button>
            ) : null}
          </div>
        );
      })() : null}

      {/* Compact Model + Workspace scope strip */}
      <div className="space-y-1.5 rounded-md border border-border/60 bg-background/50 px-3 py-2 text-[11.5px]">
        {modelChoice ? (
          <div data-testid="work-proposal-model-section" className="space-y-1">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex min-w-0 items-center gap-1.5">
                <Cpu className="h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden />
                <span className="truncate font-medium text-foreground">
                  {modelChoice.preset}
                </span>
                {modelChoice.reasoning_effort ? (
                  <span className="rounded border border-border/75 bg-muted/40 px-1.5 py-0.5 text-[10.5px] text-muted-foreground">
                    {modelChoice.reasoning_effort}
                  </span>
                ) : null}
              </div>
              <div className="flex shrink-0 items-center gap-1.5">
                <span className="text-[11px] text-muted-foreground">
                  {formatModelScopeLabel(modelChoice.scope, t)}
                </span>
                <span
                  data-testid="work-proposal-locality-badge"
                  data-locality={modelChoice.locality}
                  className="inline-flex items-center rounded-full border border-border/80 bg-muted/55 px-2 py-0.5 text-[10.5px] font-medium text-foreground"
                >
                  {localityText}
                </span>
              </div>
            </div>
            {localityDisclosureText ? (
              <p
                data-testid="work-proposal-locality-disclosure"
                className="break-words text-[11px] text-muted-foreground [overflow-wrap:anywhere]"
              >
                {localityDisclosureText}
              </p>
            ) : null}
            {!modelChoice.matches_requested_locality ? (
              <p
                data-testid="work-proposal-locality-mismatch"
                className="flex items-center gap-1.5 text-[11px] font-medium text-foreground"
              >
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden />
                <span>
                  {t("projects.proposal.localityMismatch", {
                    defaultValue: "Resolved model locality does not match your requested locality constraint.",
                  })}
                </span>
              </p>
            ) : null}
          </div>
        ) : null}

        <div
          data-testid="work-proposal-workspace-scope"
          className={cn(
            "flex flex-wrap items-center justify-between gap-2",
            modelChoice && "border-t border-border/50 pt-1.5",
          )}
        >
          <div className="flex min-w-0 items-center gap-1.5">
            <FolderLock className="h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden />
            {proposal.workspace_scope.folder_path ? (
              <span className="truncate font-mono text-[11px] text-foreground">
                {proposal.workspace_scope.folder_path}
              </span>
            ) : (
              <span className="text-[11px] text-muted-foreground">
                {t("projects.proposal.noFolderAttached", { defaultValue: "No folder attached" })}
              </span>
            )}
          </div>
          <span
            data-testid="work-proposal-no-new-access"
            className="shrink-0 rounded-full border border-border/75 bg-background px-2 py-0.5 text-[10px] font-medium text-muted-foreground"
          >
            {proposal.workspace_scope.grants_new_access
              ? t("projects.proposal.accessGrantBlocked", {
                  defaultValue: "Folder access change not allowed in preview",
                })
              : t("projects.proposal.noNewFolderAccess", {
                  defaultValue: "No new folder access granted",
                })}
          </span>
        </div>
      </div>

      {/* Verified source evidence list */}
      {proposal.source_evidence.length > 0 ? (
        <div data-testid="work-proposal-evidence" className="space-y-1.5">
          <p className="text-[11px] font-medium text-muted-foreground">
            {t("projects.proposal.evidenceLabel", { defaultValue: "Source evidence" })}
          </p>
          <ul className="space-y-1">
            {proposal.source_evidence.map((evidence) => (
              <li
                key={`${evidence.kind}:${evidence.entry_id}`}
                className="flex flex-wrap items-center justify-between gap-2 rounded border border-border/65 bg-muted/20 px-2.5 py-1.5 text-[12px]"
              >
                <span className="flex min-w-0 flex-1 items-center gap-1.5">
                  <span className="shrink-0 rounded border border-border/70 bg-background px-1.5 py-0.5 text-[10.5px] font-medium text-muted-foreground">
                    {evidence.kind}
                  </span>
                  <span className="break-words text-foreground [overflow-wrap:anywhere]">
                    {evidence.label}
                  </span>
                </span>
                <span
                  className={cn(
                    "inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 text-[10.5px] font-medium",
                    evidence.verified
                      ? "border-border/80 bg-muted/50 text-foreground"
                      : "border-border/70 bg-background text-muted-foreground",
                  )}
                >
                  {evidence.verified ? (
                    <ShieldCheck className="h-3 w-3 shrink-0" aria-hidden />
                  ) : null}
                  <span>
                    {evidence.verified
                      ? t("projects.proposal.verified", { defaultValue: "Verified" })
                      : t("projects.proposal.unverified", { defaultValue: "Unverified" })}
                  </span>
                </span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      {/* Fit rationale (only when no instruction text is shown, e.g. clarify/read-only) */}
      {proposal.fit_rationale?.trim() && !proposal.instruction?.trim() ? (
        <p
          data-testid="work-proposal-fit-rationale"
          className="break-words text-[12px] text-muted-foreground [overflow-wrap:anywhere]"
        >
          {proposal.fit_rationale}
        </p>
      ) : null}

      {/* Warnings */}
      {proposal.warnings.length > 0 ? (
        <ul
          data-testid="work-proposal-warnings"
          className="space-y-1 rounded-md border border-border/80 bg-muted/35 px-3 py-2 text-[12px]"
        >
          {proposal.warnings.map((warning, index) => (
            <li key={`${index}:${warning}`} className="flex items-start gap-2 text-foreground">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-foreground" aria-hidden />
              <span className="break-words [overflow-wrap:anywhere]">{warning}</span>
            </li>
          ))}
        </ul>
      ) : null}

      {/* Confirmed receipt / Error banners for confirm_decision */}
      {confirmedReceipt ? (
        <div
          role="status"
          data-testid="work-proposal-confirm-receipt"
          className="flex items-start gap-2 rounded-md border border-border/70 bg-muted/35 px-3 py-2 text-[12px]"
        >
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-foreground" aria-hidden />
          <div className="min-w-0 flex-1 space-y-0.5">
            <p className="font-medium text-foreground">{confirmedReceipt.label}</p>
            <p className="text-[11px] text-muted-foreground">
              {t("projects.question.saveOnlyNotice", {
                defaultValue: "Saved only · nothing was auto-sent.",
              })}
            </p>
          </div>
        </div>
      ) : null}

      {confirmError ? (
        <div
          role="alert"
          data-testid="work-proposal-confirm-error"
          className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-destructive/35 bg-destructive/5 px-3 py-2 text-[12px] text-destructive"
        >
          <div className="flex min-w-0 flex-1 items-start gap-1.5">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
            <span className="break-words [overflow-wrap:anywhere]">{confirmError.detail}</span>
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            {onRefresh ? (
              <button
                type="button"
                onClick={onRefresh}
                className="touch-target inline-flex min-h-11 items-center rounded-md border border-border bg-background px-3 text-[12px] font-medium text-foreground hover:bg-accent/50"
              >
                {t("projects.actions.refresh", { defaultValue: "Refresh" })}
              </button>
            ) : null}
            {confirmError.canRetry ? (
              <button
                type="button"
                disabled={submitting || !canExecuteOwnerConfirm}
                onClick={() => void handleConfirm()}
                className="touch-target inline-flex min-h-11 items-center rounded-md border border-border bg-background px-3 text-[12px] font-medium text-foreground hover:bg-accent/50 disabled:opacity-50"
              >
                {t("projects.actions.retry", { defaultValue: "Retry" })}
              </button>
            ) : null}
          </div>
        </div>
      ) : null}

      {!isClarify ? (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-2.5">
          {intent ? (
            <DispatchControl
              key={JSON.stringify([proposal.proposal_id, intent])}
              intent={intent}
              enabled={dispatchCapabilities?.[intent.mode] === true && mutationsEnabled && !!transport}
              isStale={isStale}
              destination={proposal.destination_label || intent.expected_origin.session_key}
              transport={mutationsEnabled ? transport : null}
              onRefresh={onRefresh}
              onDispatchConfirmed={onDispatchConfirmed}
              activeDispatches={activeDispatches}
            />
          ) : canLaunchStartFresh && transport ? (
            <StartFreshControl
              proposal={proposal}
              replaceAssignment={replaceAssignment}
              transport={transport}
              isStale={isStale}
              onOpenChat={onOpenChat}
              onDismiss={onDismiss}
              onRefresh={onRefresh}
            />
          ) : isRoutedPreview ? (
            <span
              data-testid="work-proposal-preview-notice"
              className="text-[11.5px] font-medium text-muted-foreground"
            >
              {t("projects.proposal.previewOnlyNotice", {
                defaultValue: "Suggestion preview (sending disabled in Increment 3)",
              })}
            </span>
          ) : canShowOwnerConfirm ? (
            <span className="text-[11.5px] text-muted-foreground">
              {t("projects.proposal.explicitOwnerConfirmHint", {
                defaultValue: "Requires explicit owner confirmation",
              })}
            </span>
          ) : (
            <span className="text-[11.5px] text-muted-foreground">
              {t("projects.proposal.readOnlyNotice", {
                defaultValue: "Read-only summary",
              })}
            </span>
          )}

          <div className="flex flex-wrap items-center gap-2">
            {proposal.destination_session_key && onOpenChat ? (
              <button
                type="button"
                data-testid="work-proposal-open-chat"
                onClick={() => onOpenChat(proposal.destination_session_key!)}
                className="touch-target inline-flex min-h-11 shrink-0 items-center rounded-md border border-border/80 bg-background px-3 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50"
              >
                {t("projects.actions.openChat", { defaultValue: "Open chat" })}
              </button>
            ) : null}

            {canShowOwnerConfirm && !confirmedReceipt ? (
              <button
                type="button"
                data-testid="work-proposal-confirm-button"
                disabled={submitting || !canExecuteOwnerConfirm}
                onClick={() => void handleConfirm()}
                className="touch-target inline-flex min-h-11 shrink-0 items-center gap-1.5 rounded-md bg-primary px-3.5 text-[12px] font-medium text-primary-foreground transition-colors hover:bg-primary/90 disabled:opacity-50"
              >
                {submitting ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden /> : null}
                <span>{confirmButtonLabel}</span>
              </button>
            ) : null}
          </div>
        </div>
      ) : null}
    </section>
  );
}

const modes: Partial<Record<WorkProposalMode, DispatchMode>> = {
  reuse_idle: "start",
  steer_active: "steer",
  queue_next_turn: "next_turn",
};

type Intent = Omit<ConfirmDispatchRequest, "operation_id" | "allow_manual_overlap_override">;

function dispatchIntent(p: WorkProposalPayload): Intent | null {
  const mode = modes[p.mode];
  const model = p.model_choice;
  if (!mode || !model || !p.project_id || !p.destination_assignment_id
    || !p.instruction?.trim() || !p.step_id || p.step_revision == null
    || p.assignment_revision == null || !p.required_inputs || !p.expected_origin
    || p.expected_origin.session_key !== p.destination_session_key
    || p.workspace_scope.grants_new_access
    || (mode === "steer" && (!p.target_run_id || !p.target_turn_id))
    || (mode === "next_turn" && !p.predecessor_turn_id)) return null;
  const { preset, provider, model: name, locality, reasoning_effort, config_fingerprint } = model;
  return {
    project_id: p.project_id,
    outcome_id: p.outcome_id ?? null,
    step_id: p.step_id,
    step_revision: p.step_revision,
    assignment_id: p.destination_assignment_id,
    assignment_revision: p.assignment_revision,
    mode,
    instruction: p.instruction,
    required_inputs: p.required_inputs,
    expected_origin: p.expected_origin,
    target_run_id: p.target_run_id ?? null,
    target_turn_id: p.target_turn_id ?? null,
    predecessor_turn_id: p.predecessor_turn_id ?? null,
    model_binding: { preset, provider, model: name, locality, reasoning_effort, config_fingerprint },
  };
}

function StartFreshControl({
  proposal,
  replaceAssignment = null,
  transport,
  isStale,
  onOpenChat,
  onDismiss,
  onRefresh,
}: {
  proposal: WorkProposalPayload;
  replaceAssignment?: SessionAssignmentRowPayload | null;
  transport: WebUIMutationTransport;
  isStale: boolean;
  onOpenChat?: (sessionKey: string) => void;
  onDismiss?: (proposalId: string) => void;
  onRefresh?: () => void;
}) {
  const { t } = useTranslation();
  const clientCtx = useOptionalClient();
  const [busy, setBusy] = useState(false);
  const [createdSessionKey, setCreatedSessionKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const launch = async () => {
    if (busy || isStale || createdSessionKey || !proposal.project_id || !proposal.workspace_scope.folder_path) return;
    setBusy(true);
    setError(null);
    const title = deriveStartFreshTitle(proposal);
    try {
      const preview = await projectCreation(transport, "preview", {
        project_id: proposal.project_id,
        kind: "session",
        workspace: proposal.workspace_scope.folder_path,
        role: proposal.role || "worker",
        title,
        preset: proposal.model_choice?.preset || "default",
        effort: proposal.model_choice?.reasoning_effort || null,
        outcome_id: proposal.outcome_id || null,
        proposal_id: proposal.proposal_id,
        ...(replaceAssignment
          ? {
              predecessor: {
                assignment_id: replaceAssignment.assignment_id,
                revision: replaceAssignment.assignment_revision,
                origin: replaceAssignment.origin,
              },
            }
          : {}),
      });
      const confirmed = await projectCreation(transport, "confirm", {
        project_id: proposal.project_id,
        preview_id: preview.preview_id,
        digest: preview.digest,
      });
      const sessionKey = confirmed.session_key ?? null;
      setCreatedSessionKey(sessionKey);
      const instruction = proposal.instruction?.trim();
      if (sessionKey && instruction && clientCtx?.client) {
        const chatId = sessionKey.startsWith("websocket:")
          ? sessionKey.slice("websocket:".length)
          : sessionKey;
        const turnId = createProjectOperationId("turn");
        clientCtx.client.attach(chatId);
        clientCtx.client.sendMessage(chatId, instruction, undefined, { turnId });
      }
      if (sessionKey) {
        onDismiss?.(proposal.proposal_id);
      }
      onRefresh?.();
    } catch (reason) {
      const parsed = parseProjectMutationError(reason);
      setError(
        parsed?.detail
        || (reason instanceof Error ? reason.message : t("projects.dispatch.failed")),
      );
    } finally {
      setBusy(false);
    }
  };

  if (createdSessionKey) {
    return (
      <div className="flex min-w-0 flex-wrap items-center gap-2 text-xs">
        <span role="status" className="font-medium text-foreground">
          {t("projects.proposal.sessionStarted", { defaultValue: "Session started." })}
        </span>
        {onOpenChat ? (
          <button
            type="button"
            className={dispatchButton}
            onClick={() => onOpenChat(createdSessionKey)}
          >
            {t("projects.actions.openChat", { defaultValue: "Open chat" })}
          </button>
        ) : null}
      </div>
    );
  }

  return (
    <div className="flex min-w-0 flex-wrap items-center gap-2 text-xs">
      {error ? (
        <span role="alert" className="text-destructive">
          {error}
        </span>
      ) : null}
      <button
        type="button"
        data-testid="work-proposal-launch-session"
        className={dispatchButton}
        disabled={busy || isStale}
        onClick={() => void launch()}
      >
        {busy ? <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden /> : null}
        <span>
          {replaceAssignment
            ? t("projects.proposal.replaceAndLaunch", { defaultValue: "Replace & launch session" })
            : t("projects.proposal.launchSession", { defaultValue: "Launch session" })}
        </span>
      </button>
    </div>
  );
}

function DispatchControl({
  intent, enabled, isStale, destination, transport, onRefresh, onDispatchConfirmed, activeDispatches,
}: Pick<WorkProposalCardProps, "isStale" | "onRefresh" | "onDispatchConfirmed" | "activeDispatches"> & {
  intent: Intent;
  enabled: boolean;
  destination: string;
  transport: WebUIMutationTransport | null;
}) {
  const { t } = useTranslation();
  const [pending, setPending] = useState(false);
  const [response, setResponse] = useState<ConfirmDispatchResponse>();
  const [error, setError] = useState<string>();
  const [heldReason, setHeldReason] = useState<string>();
  const [override, setOverride] = useState(false);
  const operation = useRef<string | null>(null);
  const { preset, locality } = intent.model_binding;

  async function send() {
    if (!transport || !enabled || isStale || pending || response) return;
    setPending(true);
    setError(undefined);
    operation.current ??= createProjectOperationId();
    let result: ConfirmDispatchResponse;
    try {
      result = await confirmProjectDispatch(transport, {
        ...intent, operation_id: operation.current, allow_manual_overlap_override: override,
      });
      setResponse(result);
    } catch (reason) {
      const failure = parseProjectMutationError(reason);
      if (failure?.status === 409) {
        setError(failure.code);
        setHeldReason(/^Held · .+ changed$/.test(failure.detail) ? failure.detail : undefined);
        setOverride(failure.code === "checkout_overlap_refused"
          && !override && failure.details.allow_manual_overlap_override === true);
        operation.current = null;
      } else {
        setError("unconfirmed");
      }
      return;
    } finally {
      setPending(false);
    }
    onDispatchConfirmed?.(result);
    onRefresh?.();
  }

  // Once the projection takes over, never revive the initial receipt on removal.
  const projected = activeDispatches?.some(row => row.action_id === response?.action_id
    || row.operation_id === operation.current);
  const [handedOff, setHandedOff] = useState(false);
  useEffect(() => {
    if (projected) setHandedOff(true);
  }, [projected]);
  if (projected || handedOff) return null;
  if (response) {
    return <DispatchStatusBadge dispatch={response} transport={transport}
      isStale={isStale} onRefresh={onRefresh} />;
  }
  if (!enabled && !pending && !error) {
    return <span data-testid="work-proposal-preview-notice" className="text-xs text-muted-foreground">
      {t("projects.proposal.previewOnlyNotice")}
    </span>;
  }
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-2 text-xs [overflow-wrap:anywhere]">
      <span>{destination} · {preset} ({formatLocalityLabel(locality, t)})</span>
      {error ? (
        <span role="alert">{error === "stale_required_input"
          ? formatHeldReason(heldReason ?? error, t)
          : error === "unconfirmed" ? t("projects.dispatch.unconfirmed") : formatProjectReason(error, t)}</span>
      ) : (
        <span role="status">{pending ? t("projects.dispatch.pending") : t("projects.dispatch.ready")}</span>
      )}
      {enabled && (!error || override || error === "unconfirmed") && (
        <button type="button" className={dispatchButton} disabled={pending || isStale} onClick={send}>
          {override ? t("projects.dispatch.override") : t("projects.dispatch." + intent.mode, { destination })}
        </button>
      )}
      {error && onRefresh && <button type="button" className={dispatchButton} onClick={onRefresh}>
        {t("projects.actions.refresh", { defaultValue: "Refresh" })}
      </button>}
    </div>
  );
}
