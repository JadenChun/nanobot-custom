import { useEffect, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, CircleHelp, Loader2, MessageSquareWarning } from "lucide-react";
import { useTranslation } from "react-i18next";

import {
  createProjectOperationId,
  parseProjectMutationError,
  resolveProjectQuestion,
  type WebUIMutationTransport,
} from "@/lib/api";
import type {
  AlreadyResolvedDetails,
  AttentionItemPayload,
  DirectInputConflictDetails,
  DirectInputResolutionPayload,
  ResolveQuestionRequest,
  ResolveQuestionResponse,
} from "@/lib/projects-types";
import { cn } from "@/lib/utils";
import { useOptionalClient } from "@/providers/ClientProvider";

export interface WorkQuestionCardProps {
  item: AttentionItemPayload;
  transport?: WebUIMutationTransport | null;
  onSubmitQuestion?: (request: ResolveQuestionRequest) => Promise<ResolveQuestionResponse>;
  variant?: "default" | "compact";
  disabled?: boolean;
  mutationsEnabled?: boolean;
  isStale?: boolean;
  onResolved?: (receipt: ResolveQuestionResponse) => void;
  onJumpToDecision?: (decisionEntryId: string, projectId: string) => void;
  onOpenChat?: (sessionKey: string) => void;
  onRefresh?: () => void;
  className?: string;
  testId?: string;
}

interface PendingSubmission {
  answerValue: string;
  selectedOptionId: string | null;
  reason: string | null;
  directInputResolution: DirectInputResolutionPayload | null;
}

export function WorkQuestionCard({
  item,
  transport: propTransport,
  onSubmitQuestion,
  variant = "default",
  disabled = false,
  mutationsEnabled = true,
  isStale = false,
  onResolved,
  onJumpToDecision,
  onOpenChat,
  onRefresh,
  className,
  testId,
}: WorkQuestionCardProps) {
  const { t } = useTranslation();
  const clientCtx = useOptionalClient();
  const transport = propTransport ?? clientCtx?.client ?? null;

  const choices = item.choices ?? [];
  const allowCustom = item.allow_custom_answer !== false;
  const questionEntryId = item.question_entry_id ?? null;
  const questionRevision = item.question_revision ?? null;
  const canResolve = Boolean(
    mutationsEnabled
    && !disabled
    && !isStale
    && questionEntryId
    && typeof questionRevision === "number"
    && (onSubmitQuestion || transport),
  );

  const [customOpen, setCustomOpen] = useState(() => choices.length === 0 && allowCustom);
  const [customValue, setCustomValue] = useState("");
  const [reasonOpen, setReasonOpen] = useState(false);
  const [reasonValue, setReasonValue] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [receipt, setReceipt] = useState<ResolveQuestionResponse | null>(null);
  const [conflict, setConflict] = useState<DirectInputConflictDetails | null>(null);
  const [alreadyResolved, setAlreadyResolved] = useState<AlreadyResolvedDetails | null>(null);
  const [errorBanner, setErrorBanner] = useState<{ code: string; detail: string; canRetry: boolean } | null>(null);
  const [lastAttempt, setLastAttempt] = useState<PendingSubmission | null>(null);

  const intentRef = useRef<{ signature: string; operationId: string } | null>(null);

  useEffect(() => {
    setCustomOpen(choices.length === 0 && allowCustom);
    setCustomValue("");
    setReasonOpen(false);
    setReasonValue("");
    setSubmitting(false);
    setReceipt(null);
    setConflict(null);
    setAlreadyResolved(null);
    setErrorBanner(null);
    setLastAttempt(null);
    intentRef.current = null;
  }, [item.id, questionEntryId, questionRevision, allowCustom, choices.length]);

  const operationIdForAttempt = (attempt: PendingSubmission): string => {
    const signature = JSON.stringify({
      project_id: item.project_id,
      question_entry_id: questionEntryId,
      expected_revision: questionRevision,
      answer_value: attempt.answerValue,
      selected_option_id: attempt.selectedOptionId,
      reason: attempt.reason,
      direct_input_resolution: attempt.directInputResolution,
    });
    if (intentRef.current && intentRef.current.signature === signature) {
      return intentRef.current.operationId;
    }
    const operationId = createProjectOperationId("op_q");
    intentRef.current = { signature, operationId };
    return operationId;
  };

  const executeAttempt = async (attempt: PendingSubmission) => {
    if (!canResolve || !questionEntryId || typeof questionRevision !== "number") return;
    const operationId = operationIdForAttempt(attempt);
    setLastAttempt(attempt);
    setSubmitting(true);
    setErrorBanner(null);
    setAlreadyResolved(null);
    try {
      const requestPayload: ResolveQuestionRequest = {
        operation_id: operationId,
        project_id: item.project_id,
        question_entry_id: questionEntryId,
        expected_revision: questionRevision,
        answer_value: attempt.answerValue,
        selected_option_id: attempt.selectedOptionId,
        reason: attempt.reason,
        direct_input_resolution: attempt.directInputResolution,
      };
      const result = onSubmitQuestion
        ? await onSubmitQuestion(requestPayload)
        : await resolveProjectQuestion(transport!, requestPayload);
      setConflict(null);
      setReceipt(result);
      onResolved?.(result);
    } catch (err) {
      const parsed = parseProjectMutationError(err);
      if (parsed?.code === "direct_input_conflict") {
        const details = parsed.directInputConflict;
        if (details) {
          setConflict(details);
          return;
        }
      }
      if (parsed?.code === "already_resolved") {
        setConflict(null);
        setAlreadyResolved(
          parsed.alreadyResolved ?? {
            decision_entry_id: "",
            decision_revision: 1,
            current_value: "",
          },
        );
        return;
      }
      if (parsed) {
        const canRetry = parsed.code === "projects_unavailable" || parsed.status >= 500;
        setErrorBanner({
          code: parsed.code,
          detail: parsed.detail,
          canRetry,
        });
        return;
      }
      setErrorBanner({
        code: "request_failed",
        detail: err instanceof Error ? err.message : t("projects.question.saveFailed", {
          defaultValue: "Could not save decision. Try again.",
        }),
        canRetry: true,
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleChoiceClick = (choiceId: string, value: string) => {
    const trimmedReason = reasonValue.trim() || null;
    void executeAttempt({
      answerValue: value,
      selectedOptionId: choiceId,
      reason: trimmedReason,
      directInputResolution: null,
    });
  };

  const handleCustomSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    const trimmedAnswer = customValue.trim();
    if (!trimmedAnswer) return;
    const trimmedReason = reasonValue.trim() || null;
    void executeAttempt({
      answerValue: trimmedAnswer,
      selectedOptionId: null,
      reason: trimmedReason,
      directInputResolution: null,
    });
  };

  const handleConflictDisposition = (disposition: DirectInputResolutionPayload["disposition"]) => {
    if (!conflict || !lastAttempt) return;
    void executeAttempt({
      ...lastAttempt,
      directInputResolution: {
        disposition,
        observed_source_revision: conflict.current_source_revision,
        observed_event_ids: conflict.intervening_event_ids,
      },
    });
  };

  const handleRetry = () => {
    if (!lastAttempt) return;
    void executeAttempt(lastAttempt);
  };

  const compact = variant === "compact";
  const recipientLabel = item.recipient_label?.trim() || null;
  const amountOrValue = item.amount_or_value?.trim() || null;
  const proactiveDirectInput = item.intervening_direct_input;

  return (
    <section
      aria-label={t("projects.question.cardAria", {
        defaultValue: "Work question: {{title}}",
        title: item.title || item.prompt,
      })}
      data-testid={testId ?? `work-question-card-${item.id}`}
      className={cn(
        compact
          ? "min-w-0 rounded-[10px] bg-foreground/[0.03] px-3 py-2.5 text-foreground ring-1 ring-inset ring-border/50 dark:bg-white/[0.025] dark:ring-white/[0.07] dark:shadow-[inset_0_1px_0_0_rgba(255,255,255,0.03)]"
          : "min-w-0 rounded-lg border border-border/80 bg-card px-3.5 py-3 text-foreground",
        className,
      )}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex min-w-0 flex-1 items-start gap-2">
          <CircleHelp className="mt-0.5 h-4 w-4 shrink-0 text-foreground" aria-hidden />
          <div className="min-w-0 flex-1 space-y-1">
            <div className="flex flex-wrap items-center gap-x-1.5 gap-y-1 text-[11px] font-medium text-muted-foreground">
              <span className="text-foreground">{item.project_name}</span>
              {recipientLabel ? (
                <>
                  <span>·</span>
                  <span>
                    {t("projects.question.forRecipient", {
                      defaultValue: "For {{recipient}}",
                      recipient: recipientLabel,
                    })}
                  </span>
                </>
              ) : null}
              {item.title ? (
                <>
                  <span>·</span>
                  <span>{item.title}</span>
                </>
              ) : null}
              {amountOrValue ? (
                <span className="rounded border border-border/80 bg-muted/40 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-foreground">
                  {amountOrValue}
                </span>
              ) : null}
              {isStale ? (
                <span className="rounded border border-border/80 px-1.5 py-0.5 text-[10px] text-muted-foreground">
                  {t("projects.stale.badge", { defaultValue: "Stale" })}
                </span>
              ) : null}
            </div>
            <p className="break-words text-[13px] font-medium leading-snug text-foreground [overflow-wrap:anywhere]">
              {item.prompt}
            </p>
            {!receipt && !alreadyResolved && (
              <p className="text-xs text-muted-foreground">
                {t("sessionQuestion.legacy")}
              </p>
            )}
          </div>
        </div>
        {item.session_key && onOpenChat ? (
          <button
            type="button"
            onClick={() => onOpenChat(item.session_key!)}
            className="touch-target inline-flex min-h-11 shrink-0 items-center rounded-md border border-border/80 bg-background px-3 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50"
          >
            {t("projects.actions.openChat", { defaultValue: "Open chat" })}
          </button>
        ) : null}
      </div>

      {receipt ? (
        <div
          role="status"
          data-testid="work-question-receipt"
          className="mt-2.5 flex flex-wrap items-start gap-2 rounded-md border border-border/70 bg-muted/35 px-3 py-2 text-[12px]"
        >
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-foreground" aria-hidden />
          <div className="min-w-0 flex-1 space-y-0.5">
            <p className="font-medium text-foreground">
              {receipt.readiness_label || t("projects.question.savedFallback", {
                defaultValue: "Decision saved: {{value}}",
                value: receipt.decision_value,
              })}
            </p>
            <p className="text-[11px] text-muted-foreground">
              {receipt.dispatched
                ? t("projects.question.savedDispatched", { defaultValue: "Saved and dispatched." })
                : t("projects.question.saveOnlyNotice", {
                    defaultValue: "Saved only · nothing was auto-sent.",
                  })}
            </p>
          </div>
        </div>
      ) : null}

      {alreadyResolved ? (
        <div
          role="status"
          data-testid="work-question-already-resolved"
          className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-md border border-border/80 bg-muted/35 px-3 py-2 text-[12px]"
        >
          <div className="min-w-0 flex-1 space-y-0.5">
            <p className="font-medium text-foreground">
              {alreadyResolved.current_value
                ? t("projects.question.alreadyResolvedValue", {
                    defaultValue: "Already resolved: {{value}} (rev {{revision}})",
                    value: alreadyResolved.current_value,
                    revision: alreadyResolved.decision_revision,
                  })
                : t("projects.question.alreadyResolved", {
                    defaultValue: "This question was already resolved.",
                  })}
            </p>
            <p className="text-[11px] text-muted-foreground">
              {t("projects.question.alreadyResolvedHint", {
                defaultValue: "Use Correct decision to update the saved value.",
              })}
            </p>
          </div>
          {onJumpToDecision && alreadyResolved.decision_entry_id ? (
            <button
              type="button"
              onClick={() => onJumpToDecision(alreadyResolved.decision_entry_id, item.project_id)}
              className="touch-target inline-flex min-h-11 shrink-0 items-center rounded-md border border-border bg-background px-3 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50"
            >
              {t("projects.decisions.correctAction", { defaultValue: "Correct decision" })}
            </button>
          ) : null}
        </div>
      ) : null}

      {!receipt && !alreadyResolved && conflict ? (
        <div
          role="alert"
          data-testid="work-question-direct-input-conflict"
          className="mt-2.5 space-y-2.5 rounded-md border border-amber-500/45 bg-amber-500/10 px-3 py-2.5 text-[12px]"
        >
          <div className="flex items-start gap-2">
            <MessageSquareWarning className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden />
            <div className="min-w-0 flex-1 space-y-1">
              <p className="font-medium text-foreground">
                {t("projects.question.directInputConflictTitle", {
                  defaultValue: "New direct input appeared in the linked chat after this question was asked",
                })}
              </p>
              <p className="text-[11px] text-muted-foreground">
                {t("projects.question.directInputConflictHint", {
                  defaultValue: "Review the message below before saving. Direct chat input is never auto-forwarded.",
                })}
              </p>
              {conflict.intervening_previews.length > 0 ? (
                <ul className="space-y-1 pt-1">
                  {conflict.intervening_previews.map((preview, index) => (
                    <li
                      key={`${conflict.intervening_event_ids[index] ?? index}`}
                      className="break-words rounded border border-border/60 bg-background/80 px-2.5 py-1.5 text-[12px] text-foreground [overflow-wrap:anywhere]"
                    >
                      {preview}
                    </li>
                  ))}
                </ul>
              ) : null}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={submitting || !canResolve}
              onClick={() => handleConflictDisposition("confirm_meaning")}
              className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-md bg-primary px-3 text-[12px] font-medium text-primary-foreground transition-colors hover:bg-primary/90 disabled:opacity-50"
            >
              {submitting ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden /> : null}
              <span>
                {t("projects.question.confirmMeaningAndSave", {
                  defaultValue: "Confirm meaning & save",
                })}
              </span>
            </button>
            <button
              type="button"
              disabled={submitting || !canResolve}
              onClick={() => handleConflictDisposition("mark_unrelated")}
              className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-md border border-border bg-background px-3 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50 disabled:opacity-50"
            >
              {t("projects.question.markUnrelatedAndSave", {
                defaultValue: "Mark unrelated & save",
              })}
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={() => setConflict(null)}
              className="touch-target inline-flex min-h-11 items-center rounded-md px-2.5 text-[12px] text-muted-foreground transition-colors hover:bg-accent/40 hover:text-foreground"
            >
              {t("common.cancel", { defaultValue: "Cancel" })}
            </button>
          </div>
        </div>
      ) : null}

      {!receipt && !alreadyResolved && !conflict && proactiveDirectInput && proactiveDirectInput.previews.length > 0 ? (
        <div className="mt-2 rounded-md border border-border/70 bg-muted/30 px-2.5 py-2 text-[11px] text-muted-foreground">
          <span className="font-medium text-foreground">
            {t("projects.question.directInputObserved", {
              defaultValue: "Recent direct chat input:",
            })}{" "}
          </span>
          <span className="break-words [overflow-wrap:anywhere]">
            {proactiveDirectInput.previews.join(" · ")}
          </span>
        </div>
      ) : null}

      {errorBanner ? (
        <div
          role="alert"
          data-testid="work-question-error"
          className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-md border border-destructive/35 bg-destructive/5 px-3 py-2 text-[12px] text-destructive"
        >
          <div className="flex min-w-0 flex-1 items-start gap-1.5">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
            <span className="break-words [overflow-wrap:anywhere]">{errorBanner.detail}</span>
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            {errorBanner.code === "revision_conflict" && onRefresh ? (
              <button
                type="button"
                onClick={onRefresh}
                className="touch-target inline-flex min-h-11 items-center rounded-md border border-border bg-background px-3 text-[12px] font-medium text-foreground hover:bg-accent/50"
              >
                {t("projects.actions.refresh", { defaultValue: "Refresh" })}
              </button>
            ) : null}
            {errorBanner.canRetry && lastAttempt ? (
              <button
                type="button"
                disabled={submitting || !canResolve}
                onClick={handleRetry}
                className="touch-target inline-flex min-h-11 items-center rounded-md border border-border bg-background px-3 text-[12px] font-medium text-foreground hover:bg-accent/50 disabled:opacity-50"
              >
                {t("projects.actions.retry", { defaultValue: "Retry" })}
              </button>
            ) : null}
          </div>
        </div>
      ) : null}

      {!receipt && !alreadyResolved && !conflict && canResolve ? (
        <div className="mt-2.5 space-y-2">
          {choices.length > 0 ? (
            <div className="flex flex-wrap items-center gap-2">
              {choices.map((choice) => (
                <button
                  key={choice.id}
                  type="button"
                  disabled={submitting}
                  onClick={() => handleChoiceClick(choice.id, choice.value)}
                  className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-md border border-border/80 bg-background px-3 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/60 disabled:opacity-50"
                >
                  {submitting && lastAttempt?.selectedOptionId === choice.id ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
                  ) : null}
                  <span>{choice.label}</span>
                </button>
              ))}
              {allowCustom ? (
                <button
                  type="button"
                  aria-expanded={customOpen}
                  onClick={() => setCustomOpen((open) => !open)}
                  className="touch-target inline-flex min-h-11 items-center rounded-md px-3 text-[12px] font-medium text-muted-foreground transition-colors hover:bg-accent/40 hover:text-foreground"
                >
                  {t("projects.question.customAnswer", { defaultValue: "Custom answer" })}
                </button>
              ) : null}
              <button
                type="button"
                aria-expanded={reasonOpen}
                onClick={() => setReasonOpen((open) => !open)}
                className="touch-target inline-flex min-h-11 items-center rounded-md px-3 text-[12px] text-muted-foreground transition-colors hover:bg-accent/40 hover:text-foreground"
              >
                {t("projects.question.addReason", { defaultValue: "Add reason" })}
              </button>
            </div>
          ) : null}

          {!customOpen && reasonOpen ? (
            <div className="pt-1">
              <label className="sr-only" htmlFor={`work-question-reason-${item.id}`}>
                {t("projects.question.reasonPlaceholder", { defaultValue: "Reason (optional)" })}
              </label>
              <input
                id={`work-question-reason-${item.id}`}
                type="text"
                value={reasonValue}
                disabled={submitting}
                onChange={(event) => setReasonValue(event.target.value)}
                placeholder={t("projects.question.reasonPlaceholder", {
                  defaultValue: "Reason (optional)",
                })}
                className="min-h-11 w-full rounded-md border border-border bg-background px-3 text-[13px] text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              />
            </div>
          ) : null}

          {customOpen && allowCustom ? (
            <form onSubmit={handleCustomSubmit} className="space-y-2 pt-1">
              <div className="flex flex-col gap-2 sm:flex-row">
                <label className="sr-only" htmlFor={`work-question-custom-${item.id}`}>
                  {t("projects.question.customAnswerLabel", { defaultValue: "Decision answer" })}
                </label>
                <input
                  id={`work-question-custom-${item.id}`}
                  type="text"
                  value={customValue}
                  disabled={submitting}
                  onChange={(event) => setCustomValue(event.target.value)}
                  placeholder={t("projects.question.customAnswerPlaceholder", {
                    defaultValue: "Enter decision value…",
                  })}
                  className="min-h-11 min-w-0 flex-1 rounded-md border border-border bg-background px-3 text-[13px] text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                />
                {reasonOpen ? (
                  <>
                    <label className="sr-only" htmlFor={`work-question-custom-reason-${item.id}`}>
                      {t("projects.question.reasonPlaceholder", { defaultValue: "Reason (optional)" })}
                    </label>
                    <input
                      id={`work-question-custom-reason-${item.id}`}
                      type="text"
                      value={reasonValue}
                      disabled={submitting}
                      onChange={(event) => setReasonValue(event.target.value)}
                      placeholder={t("projects.question.reasonPlaceholder", {
                        defaultValue: "Reason (optional)",
                      })}
                      className="min-h-11 min-w-0 flex-1 rounded-md border border-border bg-background px-3 text-[13px] text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    />
                  </>
                ) : null}
              </div>
              <div className="flex flex-wrap items-center justify-end gap-2">
                {choices.length > 0 ? (
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={() => setCustomOpen(false)}
                    className="touch-target inline-flex min-h-11 items-center rounded-md px-3 text-[12px] text-muted-foreground transition-colors hover:bg-accent/40 hover:text-foreground"
                  >
                    {t("common.cancel", { defaultValue: "Cancel" })}
                  </button>
                ) : !reasonOpen ? (
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={() => setReasonOpen(true)}
                    className="touch-target inline-flex min-h-11 items-center rounded-md px-3 text-[12px] text-muted-foreground transition-colors hover:bg-accent/40 hover:text-foreground"
                  >
                    {t("projects.question.addReason", { defaultValue: "Add reason" })}
                  </button>
                ) : null}
                <button
                  type="submit"
                  disabled={submitting || !customValue.trim()}
                  className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-md bg-primary px-3.5 text-[12px] font-medium text-primary-foreground transition-colors hover:bg-primary/90 disabled:opacity-50"
                >
                  {submitting ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden /> : null}
                  <span>
                    {t("projects.question.saveDecision", { defaultValue: "Save decision" })}
                  </span>
                </button>
              </div>
            </form>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
