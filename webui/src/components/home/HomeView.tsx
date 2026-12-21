import { isWorkProposalStale } from "@/lib/workProposals";
import { collectProjectSessions } from "@/components/projects/project-format";
import { collectDispatches, DispatchStatusBadge } from "@/components/projects/DispatchStatusBadge";
import { useEffect, useState } from "react";
import { CheckCircle2, ShieldAlert, X } from "lucide-react";
import { useTranslation } from "react-i18next";

import { LiveWorkStrip } from "@/components/projects/LiveWorkStrip";
import { WorkProposalCard } from "@/components/projects/WorkProposalCard";
import { WorkQuestionCard } from "@/components/projects/WorkQuestionCard";
import type { ProjectsStaleReason } from "@/hooks/useProjectsOverview";
import type { WebUIMutationTransport } from "@/lib/api";
import type {
  ProjectsOverviewResponse,
  ResolveQuestionResponse,
  WorkProposalPayload,
} from "@/lib/projects-types";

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
  const [recentReceipt, setRecentReceipt] = useState<{
    questionId: string;
    receipt: ResolveQuestionResponse;
  } | null>(null);

  const sessions = accessRevoked ? [] : overview?.projects.flatMap(collectProjectSessions) ?? [];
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
  const showProposals = Boolean(!accessRevoked && proposals && proposals.length > 0);
  const hasOverlayItems = Boolean(
    (isResolvableQuestion && topAttention)
    || showApprovalNotice
    || showReceiptBanner
    || active.length > 0
    || showProposals,
  );

  return (
    <div data-testid="home-work-strip" className="relative z-20 w-full shrink-0">
      <LiveWorkStrip
        overview={overview}
        isStale={isStale}
        staleReason={staleReason}
        unavailable={unavailable}
        accessRevoked={accessRevoked}
        onOpenProjects={onOpenProjects}
        onOpenChat={onOpenChat}
        onRefresh={onRefresh}
      />

      {hasOverlayItems ? (
        <div
          data-testid="home-work-overlay"
          className="pointer-events-none absolute inset-x-0 top-full z-20 px-3 pt-1.5 sm:px-4"
        >
          <div className="pointer-events-auto mx-auto max-h-[min(60vh,32rem)] w-full max-w-[49.5rem] space-y-2 overflow-y-auto overscroll-contain rounded-xl bg-background/95 p-2 shadow-lg ring-1 ring-border/70 backdrop-blur-md">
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

            {showProposals && proposals ? (
              <div data-testid="home-work-proposals" className="space-y-2">
                {proposals.map((proposal) => (
                  <WorkProposalCard
                    key={proposal.proposal_id}
                    proposal={proposal}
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
                ))}
              </div>
            ) : null}
          </div>
        </div>
      ) : null}
    </div>
  );
}
