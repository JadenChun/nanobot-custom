import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Layers,
  Loader2,
  RefreshCw,
  ShieldAlert,
  X,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import { collectDispatches, DispatchStatusBadge } from "@/components/projects/DispatchStatusBadge";
import { LiveWorkStrip } from "@/components/projects/LiveWorkStrip";
import {
  collectProjectSessions,
  formatActivityDirection,
  formatModelMetadata,
  formatSettlementResult,
  formatStripSummary,
} from "@/components/projects/project-format";
import { WorkProposalCard } from "@/components/projects/WorkProposalCard";
import { WorkQuestionCard } from "@/components/projects/WorkQuestionCard";
import type { ProjectsStaleReason } from "@/hooks/useProjectsOverview";
import { createProjectOperationId, projectCreation, type WebUIMutationTransport } from "@/lib/api";
import type {
  ProjectsOverviewResponse,
  ResolveQuestionResponse,
  SessionAssignmentRowPayload,
  WorkProposalPayload,
} from "@/lib/projects-types";
import { deriveStartFreshTitle, isWorkProposalStale } from "@/lib/workProposals";
import { useOptionalClient } from "@/providers/ClientProvider";

const autoLaunchedProposalIds = new Set<string>();

export interface HomeViewProps {
  overview: ProjectsOverviewResponse | null;
  isStale: boolean;
  staleReason?: ProjectsStaleReason | null;
  unavailable?: boolean;
  accessRevoked?: boolean;
  transport?: WebUIMutationTransport | null;
  mutationsEnabled?: boolean;
  onOpenProjects: () => void;
  onOpenChat: (sessionKey: string) => void;
  onRefresh?: () => void;
  onQuestionResolved?: (receipt: ResolveQuestionResponse) => void;
  onJumpToDecision?: (decisionEntryId: string, projectId: string) => void;
  proposals?: WorkProposalPayload[];
  onConfirmProposal?: (proposal: WorkProposalPayload) => Promise<unknown> | void;
  onDismissProposal?: (proposalId: string) => void;
  /** "rail" renders inside the right-gutter summary card; "pill" renders the floating strip. */
  layout?: "pill" | "rail";
}

interface RailSessionEntry {
  projectId: string;
  projectName: string;
  row: SessionAssignmentRowPayload;
}

function isRunningRow(row: SessionAssignmentRowPayload): boolean {
  return (
    row.live_activity.state === "running"
    || row.live_activity.state === "stopping"
    || row.live_activity.state === "waiting_approval"
  );
}

/**
 * Kohaku Home work monitor: shows live project session progress and unresolved
 * owner confirmations. Renders cleanly in the right-gutter summary slot on wide
 * panes (`layout="rail"`) or as a compact floating pill on narrow/mobile panes.
 */
export function HomeView({
  overview,
  isStale,
  staleReason,
  unavailable = false,
  accessRevoked = false,
  transport,
  mutationsEnabled = true,
  onOpenProjects,
  onOpenChat,
  onRefresh,
  onQuestionResolved,
  onJumpToDecision,
  proposals,
  onConfirmProposal,
  onDismissProposal,
  layout = "pill",
}: HomeViewProps) {
  const { t } = useTranslation();
  const clientCtx = useOptionalClient();
  const [recentReceipt, setRecentReceipt] = useState<{
    questionId: string;
    receipt: ResolveQuestionResponse;
  } | null>(null);
  const [approvedProposalIds, setApprovedProposalIds] = useState<ReadonlySet<string>>(
    () => new Set(),
  );

  const sessions = useMemo(
    () => (accessRevoked ? [] : overview?.projects.flatMap(collectProjectSessions) ?? []),
    [accessRevoked, overview?.projects],
  );
  const resolvedProposalIds = useMemo(
    () => new Set(overview?.resolved_proposal_ids ?? []),
    [overview?.resolved_proposal_ids],
  );
  const markProposalApproved = (proposalId: string) => {
    setApprovedProposalIds((current) => {
      if (current.has(proposalId)) return current;
      const next = new Set(current);
      next.add(proposalId);
      return next;
    });
  };

  const visibleProposals = useMemo(() => {
    if (accessRevoked || !proposals) return [];
    return proposals.filter(
      (proposal) =>
        !resolvedProposalIds.has(proposal.proposal_id)
        && !approvedProposalIds.has(proposal.proposal_id),
    );
  }, [accessRevoked, approvedProposalIds, proposals, resolvedProposalIds]);

  const autoApproveSessionLaunch = Boolean(overview?.dispatch_capabilities?.auto_approve);

  useEffect(() => {
    if (
      !autoApproveSessionLaunch
      || !mutationsEnabled
      || !transport
      || isStale
      || unavailable
      || accessRevoked
      || !visibleProposals.length
    ) {
      return;
    }
    for (const proposal of visibleProposals) {
      if (
        proposal.mode !== "start_fresh"
        || !proposal.project_id
        || !proposal.workspace_scope.folder_path
        || proposal.workspace_scope.grants_new_access
        || autoLaunchedProposalIds.has(proposal.proposal_id)
      ) {
        continue;
      }
      const project = overview?.projects.find((item) => item.id === proposal.project_id);
      if (isWorkProposalStale(proposal, project)) continue;
      autoLaunchedProposalIds.add(proposal.proposal_id);
      const title = deriveStartFreshTitle(proposal);
      const existingSlot = sessions.find(
        (row) =>
          row.project_id === proposal.project_id
          && (row.outcome_id ?? null) === (proposal.outcome_id ?? null)
          && row.role === (proposal.role || "worker"),
      );
      void (async () => {
        try {
          const preview = await projectCreation(transport, "preview", {
            project_id: proposal.project_id!,
            kind: "session",
            workspace: proposal.workspace_scope.folder_path!,
            role: proposal.role || "worker",
            title,
            preset: proposal.model_choice?.preset || "default",
            effort: proposal.model_choice?.reasoning_effort || null,
            outcome_id: proposal.outcome_id || null,
            proposal_id: proposal.proposal_id,
            ...(existingSlot
              ? {
                  predecessor: {
                    assignment_id: existingSlot.assignment_id,
                    revision: existingSlot.assignment_revision,
                    origin: existingSlot.origin,
                  },
                }
              : {}),
          });
          const confirmed = await projectCreation(transport, "confirm", {
            project_id: proposal.project_id!,
            preview_id: preview.preview_id,
            digest: preview.digest,
          });
          const sessionKey = confirmed.session_key ?? null;
          const instruction = proposal.instruction?.trim();
          if (sessionKey && instruction && clientCtx?.client) {
            const chatId = sessionKey.startsWith("websocket:")
              ? sessionKey.slice("websocket:".length)
              : sessionKey;
            const turnId = createProjectOperationId("turn");
            clientCtx.client.attach(chatId);
            clientCtx.client.sendMessage(chatId, instruction, undefined, { turnId });
          }
          markProposalApproved(proposal.proposal_id);
          onDismissProposal?.(proposal.proposal_id);
          onRefresh?.();
        } catch {
          // Leave the proposal card visible so the owner can retry manually.
        }
      })();
    }
  }, [
    accessRevoked,
    autoApproveSessionLaunch,
    clientCtx?.client,
    isStale,
    mutationsEnabled,
    onDismissProposal,
    onRefresh,
    overview?.projects,
    sessions,
    transport,
    unavailable,
    visibleProposals,
  ]);

  const activeDispatches = useMemo(() => collectDispatches(sessions), [sessions]);
  // Consumed dispatches are already running or finished in the destination session;
  // only show genuinely queued / held / unconfirmed dispatches as pending items.
  const pendingDispatches = useMemo(
    () => activeDispatches.filter((item) => item.status !== "consumed"),
    [activeDispatches],
  );
  const topAttention = !accessRevoked ? (overview?.top_attention ?? null) : null;
  const isResolvableQuestion = Boolean(
    topAttention
    && topAttention.kind === "question"
    && topAttention.question_entry_id
    && typeof topAttention.question_revision === "number",
  );

  useEffect(() => {
    if (
      recentReceipt
      && topAttention
      && topAttention.id !== recentReceipt.questionId
    ) {
      setRecentReceipt(null);
    }
  }, [recentReceipt, topAttention]);

  const showReceiptBanner = Boolean(
    recentReceipt
    && (!topAttention || topAttention.id !== recentReceipt.questionId),
  );
  const showApprovalNotice = Boolean(!accessRevoked && topAttention && topAttention.kind === "approval");
  const showProposals = visibleProposals.length > 0;
  const hasOverlayItems = Boolean(
    (isResolvableQuestion && topAttention)
    || showApprovalNotice
    || showReceiptBanner
    || pendingDispatches.length > 0
    || showProposals,
  );

  const overlayItemCount =
    (isResolvableQuestion && topAttention ? 1 : 0)
    + (showApprovalNotice ? 1 : 0)
    + pendingDispatches.length
    + visibleProposals.length;
  const extraBadge = overlayItemCount > 0
    ? t("projects.live.pendingItems", {
      count: overlayItemCount,
      defaultValue: overlayItemCount === 1 ? "1 item to check" : "{{count}} items to check",
    })
    : null;

  const railSessionEntries = useMemo<RailSessionEntry[]>(() => {
    if (accessRevoked || !overview) return [];
    const entries: RailSessionEntry[] = [];
    for (const project of overview.projects) {
      for (const row of collectProjectSessions(project)) {
        entries.push({ projectId: project.id, projectName: project.name, row });
      }
    }
    entries.sort((a, b) => Number(isRunningRow(b.row)) - Number(isRunningRow(a.row)));
    return entries;
  }, [accessRevoked, overview]);

  const pendingItemsContent = hasOverlayItems ? (
    <>
      {isResolvableQuestion && topAttention ? (
        <WorkQuestionCard
          item={topAttention}
          transport={transport}
          variant="compact"
          mutationsEnabled={mutationsEnabled}
          isStale={isStale}
          testId="home-work-question-card"
          onResolved={(receipt) => {
            setRecentReceipt({ questionId: topAttention.id, receipt });
            onQuestionResolved?.(receipt);
          }}
          onJumpToDecision={onJumpToDecision}
          onOpenChat={onOpenChat}
          onRefresh={onRefresh}
        />
      ) : null}

      {showApprovalNotice && topAttention ? (
        <div
          data-testid="home-runtime-approval-notice"
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/80 bg-muted/25 px-3 py-2 text-[12px]"
        >
          <div className="flex min-w-0 flex-1 items-start gap-2">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-foreground" aria-hidden />
            <div className="min-w-0 flex-1">
              <p className="text-[11px] font-medium text-muted-foreground">
                {t("projects.approval.separateLabel", {
                  defaultValue: "Runtime approval · {{project}}",
                  project: topAttention.project_name,
                })}
              </p>
              <p className="break-words text-[12.5px] font-medium text-foreground [overflow-wrap:anywhere]">
                {topAttention.approval_target?.summary || topAttention.prompt || topAttention.title}
              </p>
            </div>
          </div>
          {topAttention.session_key ? (
            <button
              type="button"
              onClick={() => onOpenChat(topAttention.session_key!)}
              className="touch-target inline-flex min-h-11 shrink-0 items-center rounded-md border border-border/80 bg-background px-3 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50 sm:min-h-8"
            >
              {t("projects.actions.openChat", { defaultValue: "Open chat" })}
            </button>
          ) : null}
        </div>
      ) : null}

      {showReceiptBanner && recentReceipt ? (
        <div
          role="status"
          data-testid="home-work-question-receipt"
          className="flex items-start justify-between gap-2 rounded-lg border border-border/70 bg-muted/35 px-3 py-2 text-[12px]"
        >
          <div className="flex min-w-0 flex-1 items-start gap-2">
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-foreground" aria-hidden />
            <div className="min-w-0 flex-1 space-y-0.5">
              <p className="font-medium text-foreground">
                {recentReceipt.receipt.readiness_label}
              </p>
              <p className="text-[11px] text-muted-foreground">
                {t("projects.question.saveOnlyNotice", {
                  defaultValue: "Saved only · nothing was auto-sent.",
                })}
              </p>
            </div>
          </div>
          <button
            type="button"
            aria-label={t("common.close", { defaultValue: "Close" })}
            onClick={() => setRecentReceipt(null)}
            className="touch-target inline-flex min-h-11 min-w-11 items-center justify-center rounded-md text-muted-foreground hover:bg-accent/50 hover:text-foreground sm:min-h-8 sm:min-w-8"
          >
            <X className="h-3.5 w-3.5" aria-hidden />
          </button>
        </div>
      ) : null}

      {pendingDispatches.map((item) => (
        <DispatchStatusBadge
          key={item.action_id}
          dispatch={item}
          transport={mutationsEnabled ? transport : null}
          isStale={isStale || unavailable}
          onRefresh={onRefresh}
        />
      ))}

      {showProposals ? (
        <div data-testid="home-work-proposals" className="space-y-2">
          {visibleProposals.length > 1 && onDismissProposal ? (
            <div className="flex items-center justify-end px-0.5">
              <button
                type="button"
                onClick={() => {
                  for (const item of visibleProposals) {
                    onDismissProposal(item.proposal_id);
                  }
                }}
                className="text-[11px] font-medium text-muted-foreground transition-colors hover:text-foreground"
              >
                {t("projects.proposal.clearAll", { defaultValue: "Clear all" })}
              </button>
            </div>
          ) : null}
          {visibleProposals.map((proposal) => {
            const replaceAssignment = proposal.mode === "start_fresh" && proposal.project_id
              ? sessions.find(
                  (row) =>
                    row.project_id === proposal.project_id
                    && (row.outcome_id ?? null) === (proposal.outcome_id ?? null)
                    && row.role === (proposal.role || "worker"),
                ) ?? null
              : null;
            return (
              <WorkProposalCard
                key={proposal.proposal_id}
                proposal={proposal}
                replaceAssignment={replaceAssignment}
                activeDispatches={activeDispatches}
                dispatchCapabilities={sessions.find((row) => row.project_id === proposal.project_id
                  && row.assignment_id === proposal.destination_assignment_id)?.dispatch_capabilities}
                transport={transport}
                mutationsEnabled={mutationsEnabled}
                isStale={isStale || unavailable || isWorkProposalStale(proposal,
                  overview?.projects.find((project) => project.id === proposal.project_id))}
                onOpenChat={onOpenChat}
                onConfirmDecision={onConfirmProposal}
                onDispatchConfirmed={() => {
                  // Hide the approved request immediately; live status shows the run.
                  markProposalApproved(proposal.proposal_id);
                  onRefresh?.();
                }}
                onConfirmed={() => {
                  markProposalApproved(proposal.proposal_id);
                  onDismissProposal?.(proposal.proposal_id);
                  onRefresh?.();
                }}
                onDismiss={(proposalId) => {
                  markProposalApproved(proposalId);
                  onDismissProposal?.(proposalId);
                }}
                onRefresh={onRefresh}
              />
            );
          })}
        </div>
      ) : null}
    </>
  ) : null;

  if (layout === "rail") {
    const summaryText = overview
      ? formatStripSummary(overview, t)
      : unavailable
        ? t("projects.live.unavailable", { defaultValue: "Unavailable" })
        : t("projects.live.allIdle", { defaultValue: "All idle" });

    return (
      <div
        data-testid="home-work-rail"
        className="flex min-w-0 flex-col gap-4 px-2 py-1.5 text-[12.5px]"
      >
        {/* Header */}
        <div
          data-testid="live-work-strip"
          className="flex items-center justify-between gap-2 border-b border-border/55 pb-2.5"
        >
          <div className="flex min-w-0 items-center gap-2">
            {overview?.has_active_runs ? (
              <Loader2 className="h-4 w-4 shrink-0 animate-spin text-foreground" aria-hidden />
            ) : unavailable || accessRevoked ? (
              <AlertTriangle className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden />
            ) : (
              <Layers className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden />
            )}
            <span className="truncate text-[13.5px] font-semibold text-foreground">
              {t("projects.live.workStatus", { defaultValue: "Work status" })}
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            <span className="rounded-full border border-border/75 bg-muted/45 px-2.5 py-0.5 text-[11px] font-medium text-foreground">
              {summaryText}
            </span>
            {onRefresh ? (
              <button
                type="button"
                aria-label={t("projects.actions.refresh", { defaultValue: "Refresh" })}
                onClick={onRefresh}
                className="inline-flex h-7 w-7 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden />
              </button>
            ) : null}
          </div>
        </div>

        {/* Stale / access notice */}
        {accessRevoked ? (
          <p className="rounded-lg border border-border/60 bg-muted/25 px-3 py-2.5 text-[12px] text-muted-foreground">
            {t("projects.live.accessRevoked")}
          </p>
        ) : unavailable ? (
          <div className="flex items-center justify-between gap-2 rounded-lg border border-border/60 bg-muted/25 px-3 py-2.5 text-[12px] text-muted-foreground">
            <span>{t("projects.live.unavailable")}</span>
            {onRefresh ? (
              <button
                type="button"
                onClick={onRefresh}
                className="font-medium text-foreground hover:underline"
              >
                {t("projects.actions.retry")}
              </button>
            ) : null}
          </div>
        ) : null}

        {/* Pending confirmations & questions */}
        {pendingItemsContent ? (
          <div className="space-y-2.5">
            <div className="flex items-center justify-between px-0.5">
              <span className="text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
                {t("projects.live.needsReview", { defaultValue: "Needs confirmation" })}
              </span>
              {extraBadge ? (
                <span className="rounded-full border border-sky-500/35 bg-sky-500/10 px-2 py-0.5 text-[10.5px] font-medium text-sky-700 dark:text-sky-300">
                  {overlayItemCount}
                </span>
              ) : null}
            </div>
            {pendingItemsContent}
          </div>
        ) : null}

        {/* Active & linked project sessions */}
        {!accessRevoked ? (
          <div className="space-y-2.5">
            <div className="flex items-center justify-between px-0.5">
              <span className="text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
                {t("projects.live.sessionsHeading", { defaultValue: "Project sessions" })}
              </span>
              {railSessionEntries.length > 0 ? (
                <span className="text-[11px] text-muted-foreground">
                  {railSessionEntries.length}
                </span>
              ) : null}
            </div>

            {railSessionEntries.length === 0 ? (
              <p className="rounded-lg border border-dashed border-border/55 px-3 py-2.5 text-[12px] text-muted-foreground">
                {t("projects.live.noActiveSessions", {
                  defaultValue: "No active project sessions.",
                })}
              </p>
            ) : (
              <div className="space-y-2.5">
                {railSessionEntries.map(({ projectId, projectName, row }) => {
                  const running = isRunningRow(row);
                  const waiting = !running && Boolean(row.attention.external_wait?.trim());
                  const activity = formatActivityDirection(row.live_activity, t);
                  const statusText = running
                    ? activity.text
                    : waiting
                      ? row.attention.external_wait!.trim()
                      : formatSettlementResult(row.progress, t);
                  const label = row.title?.trim() || row.role;
                  const modelMeta = formatModelMetadata(row.model_preset, row.model_locality, t);

                  return (
                    <div
                      key={`${projectId}:${row.assignment_id}`}
                      className="flex flex-col gap-2 rounded-xl border border-border/65 bg-background/70 p-3 text-left transition-colors hover:border-border"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0 flex-1 space-y-0.5">
                          <div className="flex items-center gap-1.5">
                            <span
                              className={
                                running
                                  ? "h-2 w-2 shrink-0 rounded-full bg-sky-500 animate-pulse"
                                  : waiting
                                    ? "h-2 w-2 shrink-0 rounded-full bg-amber-500/80"
                                    : "h-2 w-2 shrink-0 rounded-full bg-muted-foreground/45"
                              }
                              aria-hidden
                            />
                            <span className="break-words text-[13px] font-semibold leading-snug text-foreground [overflow-wrap:anywhere]">
                              {label}
                            </span>
                          </div>
                          <p className="break-words text-[11.5px] leading-snug text-muted-foreground [overflow-wrap:anywhere]">
                            {projectName}
                            {modelMeta ? ` · ${modelMeta}` : ""}
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => onOpenChat(row.session_key)}
                          className="shrink-0 rounded-md border border-border/80 bg-background px-2.5 py-1 text-[11.5px] font-medium text-foreground transition-colors hover:bg-accent/60"
                        >
                          {t("projects.actions.openChat", { defaultValue: "Open chat" })}
                        </button>
                      </div>

                      {statusText ? (
                        <div className="rounded-lg bg-muted/35 px-2.5 py-2 text-[12px] leading-relaxed text-foreground/90">
                          {waiting ? (
                            <span className="mb-0.5 flex items-center gap-1 text-[11px] font-medium text-amber-600 dark:text-amber-400">
                              <Clock className="h-3 w-3 shrink-0" aria-hidden />
                              {t("projects.attention.waiting", { defaultValue: "Waiting on you" })}
                            </span>
                          ) : running ? (
                            <span className="mb-0.5 block text-[11px] font-medium text-sky-600 dark:text-sky-400">
                              {t("projects.activity.runningShort", { defaultValue: "Running" })}
                            </span>
                          ) : null}
                          <p className="whitespace-pre-wrap break-words [overflow-wrap:anywhere]">
                            {statusText}
                          </p>
                        </div>
                      ) : null}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        ) : null}

        {isStale ? (
          <p
            data-testid="live-work-strip-stale"
            className="text-[11px] text-muted-foreground"
          >
            {staleReason === "disconnected"
              ? t("projects.live.disconnected")
              : staleReason === "unavailable"
                ? t("projects.live.unavailable")
                : t("projects.stale.expired")}
          </p>
        ) : null}
      </div>
    );
  }

  return (
    <div
      data-testid="home-work-strip"
      className="pointer-events-none relative z-20 h-0 w-full shrink-0 overflow-visible"
    >
      <div className="absolute inset-x-0 top-1.5 z-20">
        <LiveWorkStrip
          overview={overview}
          isStale={isStale}
          staleReason={staleReason}
          unavailable={unavailable}
          accessRevoked={accessRevoked}
          onOpenProjects={onOpenProjects}
          onOpenChat={onOpenChat}
          onRefresh={onRefresh}
          extraBadge={extraBadge}
          overlayContent={pendingItemsContent}
          hasOverlayItems={hasOverlayItems}
        />
      </div>
    </div>
  );
}
