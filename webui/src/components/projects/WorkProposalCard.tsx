import { formatHeldReason, formatProjectReason } from "./project-reasons";
import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  FileText,
  Cpu,
  FolderLock,
  HelpCircle,
  Loader2,
  ShieldCheck,
  X,
} from "lucide-react";
import { useTranslation } from "react-i18next";
import { Close as DialogClose, Trigger as DialogTrigger } from "@radix-ui/react-dialog";

import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";

import {
  attachProjectAssignment,
  confirmProjectDispatch,
  correctProjectDecision,
  createProjectOperationId,
  parseProjectMutationError,
  decideWorkProposal,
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
  WorkProposalOwnerActionHint,
  WorkProposalPayload,
} from "@/lib/projects-types";
import { cn } from "@/lib/utils";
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
      return t("projects.proposal.modes.reuse_idle", { defaultValue: "Continue in existing session" });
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

  if (proposal.managed) {
    return <ProposalDecision proposal={proposal} transport={mutationsEnabled ? transport : null}
      isStale={isStale} onRefresh={onRefresh} allowDismiss />;
  }

  const headerProject = proposal.project_name?.trim() || null;
  const headerDestination = proposal.destination_label?.trim() || null;
  const headerRole = proposal.role?.trim() || null;
  const showDestination = Boolean(
    headerDestination && headerDestination.toLowerCase() !== headerProject?.toLowerCase(),
  );
  const showRole = Boolean(
    headerRole
    && headerRole.toLowerCase() !== headerDestination?.toLowerCase()
    && headerRole.toLowerCase() !== headerProject?.toLowerCase(),
  );
  const folderPath = proposal.workspace_scope.folder_path;
  const shortFolderName = folderPath
    ? (folderPath.split(/[\\/]/).filter(Boolean).pop() || folderPath)
    : null;
  const showVisibleLocalityDisclosure = Boolean(
    modelChoice && (modelChoice.locality === "cloud" || !modelChoice.matches_requested_locality),
  );

  return (
    <section
      aria-label={t("projects.proposal.cardAria", {
        defaultValue: "Work proposal: {{mode}}",
        mode: modeLabel,
      })}
      data-testid={testId ?? `work-proposal-card-${proposal.proposal_id}`}
      data-mode={proposal.mode}
      className={cn(
        "min-w-0 space-y-2.5 rounded-[10px] bg-foreground/[0.03] px-3 py-2.5 text-foreground ring-1 ring-inset ring-border/50",
        "dark:bg-white/[0.025] dark:ring-white/[0.07] dark:shadow-[inset_0_1px_0_0_rgba(255,255,255,0.03)]",
        className,
      )}
    >
      {/* Header: project + destination lead, quiet dismiss */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 flex-1 space-y-0.5">
          <div className="flex flex-wrap items-baseline gap-x-1.5 gap-y-0.5 leading-snug">
            {headerProject ? (
              <span className="break-words text-[13px] font-medium tracking-[-0.01em] text-foreground [overflow-wrap:anywhere]">
                {headerProject}
              </span>
            ) : null}
            {showDestination ? (
              <>
                {headerProject ? <span className="text-[12px] text-muted-foreground/60" aria-hidden>·</span> : null}
                <span className="break-words text-[12px] text-muted-foreground [overflow-wrap:anywhere]">
                  {headerDestination}
                </span>
              </>
            ) : null}
            {showRole ? (
              <>
                <span className="text-[12px] text-muted-foreground/60" aria-hidden>·</span>
                <span className="text-[12px] text-muted-foreground">{headerRole}</span>
              </>
            ) : null}
          </div>
          {proposal.outcome_objective && !proposal.instruction?.trim() ? (
            <p className="break-words text-[12px] leading-relaxed text-muted-foreground text-pretty [overflow-wrap:anywhere]">
              {proposal.outcome_objective}
            </p>
          ) : null}
        </div>
        {onDismiss ? (
          <button
            type="button"
            aria-label={t("projects.proposal.dismiss", { defaultValue: "Dismiss proposal" })}
            onClick={() => onDismiss(proposal.proposal_id)}
            className="-mr-1 -mt-0.5 inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-muted-foreground/70 transition-[background-color,color,transform] duration-150 ease-out hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40 active:scale-[0.95] [@media(hover:hover)]:hover:bg-muted/70 [@media(pointer:coarse)]:h-9 [@media(pointer:coarse)]:w-9"
          >
            <X className="h-3.5 w-3.5" aria-hidden />
          </button>
        ) : null}
      </div>

      {/* Clarify mode: prompt & zero commit actions */}
      {isClarify ? (
        <div
          data-testid="work-proposal-clarification"
          className="flex items-start gap-2 text-[12.5px]"
        >
          <HelpCircle className="mt-0.5 h-4 w-4 shrink-0 text-muted-foreground" aria-hidden />
          <p className="min-w-0 flex-1 break-words leading-relaxed text-foreground text-pretty [overflow-wrap:anywhere]">
            {proposal.clarification_prompt?.trim()
              || t("projects.proposal.clarificationFallback", {
                defaultValue: "Please clarify which project, target, or decision you mean.",
              })}
          </p>
        </div>
      ) : null}

      {isStale ? (
        <div role="status" data-testid="work-proposal-stale"
          className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
          <span>{t("projects.proposal.staleNotice")}</span>
          {onRefresh ? <button type="button" className={dispatchButton} onClick={onRefresh}>
            {t("projects.actions.refresh")}
          </button> : null}
        </div>
      ) : null}

      {/* Task summary (primary scannable copy) */}
      {proposal.instruction?.trim() ? (() => {
        const text = proposal.instruction.trim();
        const isLong = text.length > 200 || text.includes("\n");
        return (
          <div data-testid="work-proposal-instruction" className="space-y-1">
            <p
              className={cn(
                "break-words text-[12.5px] leading-[1.5] text-foreground/90 text-pretty [overflow-wrap:anywhere]",
                isLong && !showFullPrompt && "line-clamp-3",
              )}
            >
              {text}
            </p>
            {isLong ? (
              <button
                type="button"
                onClick={() => setShowFullPrompt((open) => !open)}
                className="text-[11px] font-medium text-muted-foreground/85 transition-colors duration-150 hover:text-foreground focus-visible:outline-none focus-visible:underline"
              >
                {showFullPrompt
                  ? t("projects.proposal.hidePrompt", { defaultValue: "Hide full prompt" })
                  : t("projects.proposal.showPrompt", { defaultValue: "Show full prompt" })}
              </button>
            ) : null}
          </div>
        );
      })() : null}

      {/* Single quiet inline metadata line: mode · model · folder */}
      <div className="space-y-1 text-[11px] leading-snug text-muted-foreground/85">
        <div className="flex flex-wrap items-center gap-x-1.5 gap-y-1">
          <span
            data-testid="work-proposal-mode-badge"
            data-mode={proposal.mode}
            className="font-medium text-foreground/75"
          >
            {modeLabel}
          </span>

          {modelChoice ? (
            <>
              <span className="text-muted-foreground/45" aria-hidden>·</span>
              <span
                data-testid="work-proposal-model-section"
                className="inline-flex flex-wrap items-center gap-x-1"
              >
                <Cpu className="h-3 w-3 shrink-0 opacity-65" aria-hidden />
                <span className="text-foreground/80">{modelChoice.preset}</span>
                {modelChoice.reasoning_effort ? (
                  <span>· {modelChoice.reasoning_effort}</span>
                ) : null}
                <span>·</span>
                <span
                  data-testid="work-proposal-locality-badge"
                  data-locality={modelChoice.locality}
                >
                  {localityText}
                </span>
              </span>
            </>
          ) : null}

          <span className="text-muted-foreground/45" aria-hidden>·</span>
          <span
            data-testid="work-proposal-workspace-scope"
            className="inline-flex min-w-0 items-center gap-1"
          >
            <FolderLock className="h-3 w-3 shrink-0 opacity-65" aria-hidden />
            {folderPath ? (
              <span className="truncate" title={folderPath}>
                {shortFolderName}
              </span>
            ) : (
              <span>
                {t("projects.proposal.noFolderAttached", { defaultValue: "No folder attached" })}
              </span>
            )}
            <span
              data-testid="work-proposal-no-new-access"
              className={proposal.workspace_scope.grants_new_access ? "text-destructive" : "sr-only"}
            >
              {proposal.workspace_scope.grants_new_access
                ? t("projects.proposal.accessGrantBlocked", {
                    defaultValue: "Folder access change not allowed in preview",
                  })
                : t("projects.proposal.noNewFolderAccess", {
                    defaultValue: "No new folder access granted",
                  })}
            </span>
          </span>
        </div>

        {modelChoice && localityDisclosureText ? (
          <p
            data-testid="work-proposal-locality-disclosure"
            className={
              showVisibleLocalityDisclosure
                ? "break-words text-[11px] text-muted-foreground [overflow-wrap:anywhere]"
                : "sr-only"
            }
          >
            {localityDisclosureText}
          </p>
        ) : null}

        {modelChoice && !modelChoice.matches_requested_locality ? (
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
        <div className="flex flex-wrap items-center gap-2 pt-0.5">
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

          {canShowOwnerConfirm && !confirmedReceipt ? (
            <button
              type="button"
              data-testid="work-proposal-confirm-button"
              disabled={submitting || !canExecuteOwnerConfirm}
              onClick={() => void handleConfirm()}
              className="inline-flex min-h-8 shrink-0 items-center gap-1.5 rounded-lg bg-primary px-3 text-[12px] font-medium text-primary-foreground transition-[background-color,transform] duration-150 ease-out hover:bg-primary/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40 active:scale-[0.98] disabled:opacity-50 [@media(pointer:coarse)]:min-h-11"
            >
              {submitting ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden /> : null}
              <span>{confirmButtonLabel}</span>
            </button>
          ) : null}

          {proposal.destination_session_key && onOpenChat ? (
            <button
              type="button"
              data-testid="work-proposal-open-chat"
              aria-label={t("projects.actions.openChat", { defaultValue: "Open chat" })}
              title={t("projects.actions.openChat", { defaultValue: "Open chat" })}
              onClick={() => onOpenChat(proposal.destination_session_key!)}
              className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-muted-foreground/80 transition-[background-color,color,transform] duration-150 ease-out hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40 active:scale-[0.95] [@media(hover:hover)]:hover:bg-muted/65 [@media(pointer:coarse)]:min-h-11 [@media(pointer:coarse)]:min-w-11"
            >
              <ArrowUpRight className="h-4 w-4" aria-hidden />
            </button>
          ) : null}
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

export function ProposalDecision({
  proposal: p, transport, isStale, onRefresh, allowDismiss = false,
}: WorkProposalCardProps & { allowDismiss?: boolean }) {
  const { t } = useTranslation();
  const [decision, setDecision] = useState<"accept" | "dismiss" | null>(null);
  const [failed, setFailed] = useState<WorkProposalPayload | null>(null);
  const error = failed === p || p.delivery_unconfirmed;
  const [pending, setPending] = useState(false);
  const conflict = p.workspace_conflict;
  const sending = p.sending || pending || (decision === "accept" && !p.blocked_reason && !conflict);
  const reason = p.blocked_reason || (isStale ? t("projects.stale.badge") : null);
  const destination = p.destination_label?.trim() || p.role;
  const summary = p.work_summary?.trim();
  const path = p.workspace_scope.folder_path;
  const folder = path?.split(/[/\\]/).filter(Boolean).pop() || path;
  const model = p.model_choice;
  const effort = model?.reasoning_effort;
  const mode = formatModeLabel(p.mode, t);
  const fresh = p.mode === "start_fresh";
  async function decide(action: Parameters<typeof decideWorkProposal>[3]) {
    if (!transport || !p.project_id || sending || decision === "dismiss" || (isStale && action !== "dismiss")) return;
    setPending(true);
    setDecision(action === "dismiss" ? "dismiss" : "accept");
    try {
      await decideWorkProposal(transport, p.project_id, p.proposal_id, action);
    } catch {
      setFailed(p);
      setDecision(null);
    } finally {
      setPending(false);
      onRefresh?.();
    }
  }
  return (
    <div className="my-2 space-y-2 rounded-xl bg-amber-500/[.07] p-3 text-sm [overflow-wrap:anywhere]">
      <div role="status" className="text-xs font-medium text-amber-800 dark:text-amber-300">
        {sending ? t("projects.monitor.sending", "Sending") : decision === "dismiss" ? t("projects.proposal.dismiss")
          : error ? t("projects.dispatch.unconfirmed") : reason ? t("projects.monitor.blocked", "Cannot dispatch")
          : t("projects.monitor.approval", "Needs approval")}
      </div>
      <p className="font-medium leading-snug">{summary || destination || p.outcome_objective}</p>
      <p className="text-[13px] text-muted-foreground">
        {(summary || destination !== mode) && <span>{mode}</span>}
        {summary && destination && destination !== summary && destination !== mode && <> · {destination}</>}
      </p>
      <dl className="grid grid-cols-[minmax(0,auto)_minmax(0,1fr)] gap-x-3 gap-y-1 text-[13px]">
        <dt className="text-muted-foreground">{t("settings.overview.workspace")}</dt>
        <dd title={path || undefined}>{(fresh ? path : folder) || t("projects.proposal.noFolderAttached")}</dd>
        {model && <>
          <dt className="text-muted-foreground">{t("settings.rows.model")}</dt>
          <dd>{model.model} · {formatLocalityLabel(model.locality, t)}</dd>
          <dt className="text-muted-foreground">{t("message.reasoningSummary")}</dt>
          <dd>{effort ? t(`thread.composer.reasoningEfforts.${effort}`, {
            defaultValue: effort === "xhigh" ? "Extra high" : effort.charAt(0).toUpperCase() + effort.slice(1),
          }) : t("settings.values.default")}</dd>
        </>}
      </dl>
      {fresh && <p>{t("projects.monitor.scope", "Sandbox · Allow writes in this folder")}</p>}
      {p.replacement && <p>{t("projects.monitor.replaces", "Replaces")} {p.replacement}</p>}
      {model && model.locality !== "local" && <p className="text-[13px]">{model.locality_disclosure}</p>}
      {p.warnings.filter(w => w !== reason).map(w => <p key={w}>{w}</p>)}
      {reason && <p>{reason}</p>}
      {conflict?.scope && !reason && !sending && !error && (
        <p>{conflict.label
          ? t("projects.dispatch.sharedFolder", { name: conflict.label })
          : t("projects.dispatch.checkout_overlap_refused")}</p>
      )}
      <div className="flex flex-wrap items-center gap-2 border-t border-border/60 pt-2">
        <Dialog>
          <DialogTrigger className="touch-target mr-auto inline-flex min-h-11 items-center gap-1.5 rounded-md text-[13px] text-muted-foreground hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
            <FileText aria-hidden className="size-4" />
            {t("projects.proposal.fullPrompt")}
          </DialogTrigger>
          <DialogContent showCloseButton={false}
            className="flex max-h-[min(85dvh,100%)] max-w-2xl flex-col gap-0 overflow-hidden p-0">
            <header className="flex shrink-0 items-start gap-2 border-b border-border px-4 py-3 sm:px-6 sm:py-4">
              <div className="min-w-0 flex-1 space-y-1">
                <DialogTitle className="leading-snug">{t("projects.proposal.fullPrompt")}</DialogTitle>
                <DialogDescription className="line-clamp-2 [overflow-wrap:anywhere]">
                  {[p.project_name, destination].filter(Boolean).join(" · ")}
                </DialogDescription>
              </div>
              <DialogClose aria-label={t("common.close")}
                className="inline-flex size-11 shrink-0 items-center justify-center rounded-lg text-muted-foreground hover:bg-muted hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
                <X aria-hidden className="size-5" />
              </DialogClose>
            </header>
            <div tabIndex={0} role="region" aria-label={t("projects.proposal.instructionLabel")}
              className="min-h-0 overflow-y-auto overscroll-contain px-4 py-4 [overflow-wrap:anywhere] focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring sm:px-6 sm:py-5">
              <p className="select-text whitespace-pre-wrap text-[15px] leading-7">{p.instruction}</p>
              <div className="mt-5 space-y-1 border-t border-border pt-4 text-[13px] leading-relaxed text-muted-foreground">
                {path && <p className="select-text">{path}</p>}
                <p>{p.workspace_scope.shared_context_summary}</p>
                <p>{model?.locality_disclosure}</p>
              </div>
            </div>
          </DialogContent>
        </Dialog>
        {transport && !sending && decision !== "dismiss" && <>
          {allowDismiss && <button type="button" className={dispatchButton}
            onClick={() => void decide("dismiss")}>{t("projects.proposal.dismiss")}</button>}
          {conflict && !isStale && !error && (!reason || !conflict.scope) &&
            <button type="button" className={dispatchButton} onClick={() => void decide("retry")}>
              {t("board.retry")}
            </button>}
          {!reason && !error && (!conflict || conflict.scope) && <button type="button" className="touch-target rounded-lg bg-primary px-4 py-2 text-[13px] font-medium text-primary-foreground [@media(pointer:coarse)]:min-h-11"
            onClick={() => void decide(conflict?.scope ? `override:${conflict.scope}` : "accept")}>
            {conflict ? t("projects.dispatch.startAnyway") : t("projects.monitor.accept", "Accept")}
          </button>}
        </>}
      </div>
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
      {enabled && (!error || override || error === "unconfirmed") && (
        <button
          type="button"
          className="inline-flex min-h-8 shrink-0 items-center justify-center gap-1.5 rounded-lg bg-primary px-3 text-[12px] font-medium text-primary-foreground transition-[background-color,transform] duration-150 ease-out hover:bg-primary/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40 active:scale-[0.98] disabled:opacity-50 [@media(pointer:coarse)]:min-h-11"
          disabled={pending || isStale}
          onClick={send}
        >
          {pending ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden /> : null}
          <span>{override ? t("projects.dispatch.override") : t("projects.dispatch." + intent.mode, { destination })}</span>
        </button>
      )}
      {error ? (
        <span role="alert" className="text-destructive">{error === "stale_required_input"
          ? formatHeldReason(heldReason ?? error, t)
          : error === "unconfirmed" ? t("projects.dispatch.unconfirmed") : formatProjectReason(error, t)}</span>
      ) : (
        <span
          role="status"
          className={pending ? "text-[11px] text-muted-foreground" : "sr-only"}
        >
          {pending ? t("projects.dispatch.pending") : t("projects.dispatch.ready")}
        </span>
      )}
      {error && onRefresh && <button type="button" className={dispatchButton} onClick={onRefresh}>
        {t("projects.actions.refresh", { defaultValue: "Refresh" })}
      </button>}
    </div>
  );
}
