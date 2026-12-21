import { deriveStartFreshTitle, isWorkProposalStale } from "@/lib/workProposals";
import { collectProjectSessions } from "@/components/projects/project-format";
import { collectDispatches, DispatchStatusBadge } from "@/components/projects/DispatchStatusBadge";
import { useEffect, useState } from "react";
import { CheckCircle2, ShieldAlert, X } from "lucide-react";
import { useTranslation } from "react-i18next";

import { LiveWorkStrip } from "@/components/projects/LiveWorkStrip";
import { WorkProposalCard } from "@/components/projects/WorkProposalCard";
import { WorkQuestionCard } from "@/components/projects/WorkQuestionCard";
import type { ProjectsStaleReason } from "@/hooks/useProjectsOverview";
import { createProjectOperationId, projectCreation, type WebUIMutationTransport } from "@/lib/api";
import type {
  ProjectsOverviewResponse,
  ResolveQuestionResponse,
  WorkProposalPayload,
} from "@/lib/projects-types";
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
}

/**
 * Kohaku Home work strip: combines the read-only live work summary with inline
 * structured question resolution (`WorkQuestionCard`) while keeping free-text
 * Home chat and runtime approvals strictly separate.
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
}: HomeViewProps) {
  const { t } = useTranslation();
  const clientCtx = useOptionalClient();
  const [recentReceipt, setRecentReceipt] = useState<{
    questionId: string;
    receipt: ResolveQuestionResponse;
  } | null>(null);

  const sessions = accessRevoked ? [] : overview?.projects.flatMap(collectProjectSessions) ?? [];
  const autoApproveSessionLaunch = Boolean(overview?.dispatch_capabilities?.auto_approve);

  useEffect(() => {
    if (
      !autoApproveSessionLaunch
      || !mutationsEnabled
      || !transport
      || isStale
      || unavailable
      || accessRevoked
      || !proposals?.length
    ) {
      return;
    }
    for (const proposal of proposals) {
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
    proposals,
    transport,
    unavailable,
  ]);

  const active = collectDispatches(sessions);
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
  const visibleProposals = accessRevoked || !proposals ? [] : proposals;
  const showProposals = visibleProposals.length > 0;
  const hasOverlayItems = Boolean(
    (isResolvableQuestion && topAttention)
    || showApprovalNotice
    || showReceiptBanner
    || active.length > 0
    || showProposals,
  );

  const overlayItemCount =
    (isResolvableQuestion && topAttention ? 1 : 0)
    + (showApprovalNotice ? 1 : 0)
    + active.length
    + visibleProposals.length;
  const extraBadge = overlayItemCount > 0
    ? t("projects.live.pendingItems", {
      count: overlayItemCount,
      defaultValue: overlayItemCount === 1 ? "1 item to check" : "{{count}} items to check",
    })
    : null;

  const overlayContent = hasOverlayItems ? (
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

      {active.map(item => (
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
                activeDispatches={active}
                dispatchCapabilities={sessions.find(row => row.project_id === proposal.project_id
                  && row.assignment_id === proposal.destination_assignment_id)?.dispatch_capabilities}
                transport={transport}
                mutationsEnabled={mutationsEnabled}
                isStale={isStale || unavailable || isWorkProposalStale(proposal,
                  overview?.projects.find(project => project.id === proposal.project_id))}
                onOpenChat={onOpenChat}
                onConfirmDecision={onConfirmProposal}
                onConfirmed={() => onRefresh?.()}
                onDismiss={onDismissProposal}
                onRefresh={onRefresh}
              />
            );
          })}
        </div>
      ) : null}
    </>
  ) : null;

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
          overlayContent={overlayContent}
          hasOverlayItems={hasOverlayItems}
        />
      </div>
    </div>
  );
}
