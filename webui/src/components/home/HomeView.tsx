import { useMemo, useState } from "react";
import {
  AlertTriangle,
  CircleHelp,
  Loader2,
  ShieldAlert,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import { collectDispatches, DispatchStatusBadge } from "@/components/projects/DispatchStatusBadge";
import { LiveWorkStrip } from "@/components/projects/LiveWorkStrip";
import {
  collectProjectSessions,
  formatStripSummary,
} from "@/components/projects/project-format";
import { WorkProposalCard } from "@/components/projects/WorkProposalCard";
import type { ProjectsStaleReason } from "@/hooks/useProjectsOverview";
import type { WebUIMutationTransport } from "@/lib/api";
import type {
  ProjectsOverviewResponse,
  WorkProposalPayload,
} from "@/lib/projects-types";
import { isWorkProposalStale } from "@/lib/workProposals";
import { RecentSessions, WorkMonitor } from "./WorkMonitor";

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
  proposals?: WorkProposalPayload[];
  onDismissProposal?: (proposalId: string) => void;
  /** "rail" renders inside the right-gutter summary card; "pill" renders the floating strip. */
  layout?: "pill" | "rail";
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
  proposals,
  onDismissProposal,
  layout = "pill",
}: HomeViewProps) {
  const { t } = useTranslation();
  const [approvedProposalIds, setApprovedProposalIds] = useState<ReadonlySet<string>>(
    () => new Set(),
  );

  const sessions = useMemo(
    () => (accessRevoked ? [] : overview ? [...overview.projects.flatMap(collectProjectSessions), ...overview.other_chats ?? []] : []),
    [accessRevoked, overview],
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
        proposal.mode !== "clarify"
        && proposal.mode !== "read_only"
        && !resolvedProposalIds.has(proposal.proposal_id)
        && !approvedProposalIds.has(proposal.proposal_id),
    );
  }, [accessRevoked, approvedProposalIds, proposals, resolvedProposalIds]);

  const activeDispatches = useMemo(() => collectDispatches(sessions), [sessions]);
  // Consumed dispatches are already running or finished in the destination session;
  // only show genuinely queued / held / unconfirmed dispatches as pending items.
  const pendingDispatches = useMemo(
    () => activeDispatches.filter((item) => item.status !== "consumed"),
    [activeDispatches],
  );
  const topAttention = !accessRevoked ? (overview?.top_attention ?? null) : null;
  const showQuestionNotice = Boolean(topAttention && topAttention.kind === "question");
  const showApprovalNotice = Boolean(!accessRevoked && topAttention && topAttention.kind === "approval");
  const showProposals = visibleProposals.length > 0;
  const hasOverlayItems = Boolean(
    showQuestionNotice
    || showApprovalNotice
    || pendingDispatches.length > 0
    || showProposals,
  );

  const overlayItemCount =
    (showQuestionNotice ? 1 : 0)
    + (showApprovalNotice ? 1 : 0)
    + pendingDispatches.length
    + visibleProposals.length;
  const extraBadge = overlayItemCount > 0
    ? t("projects.live.pendingItems", {
      count: overlayItemCount,
      defaultValue: overlayItemCount === 1 ? "1 item to check" : "{{count}} items to check",
    })
    : null;

  // Work status shows questions on their own rows; approvals keep the notice below.
  if (overview?.work_proposals && !accessRevoked && (!showApprovalNotice || overview.other_chats?.length || overview.work_proposals.some(p => !p.project_id))) {
    return <WorkMonitor overview={overview} layout={layout} stale={isStale || unavailable}
      transport={mutationsEnabled ? transport : null} onOpenChat={onOpenChat} onRefresh={onRefresh} />;
  }

  const pendingItemsContent = hasOverlayItems ? (
    <>
      {showQuestionNotice && topAttention ? (
        <div
          data-testid="home-question-notice"
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/80 bg-muted/25 px-3 py-2 text-[12px]"
        >
          <div className="flex min-w-0 flex-1 items-start gap-2">
            <CircleHelp className="mt-0.5 h-4 w-4 shrink-0 text-foreground" aria-hidden />
            <div className="min-w-0 flex-1">
              <p className="text-[11px] font-medium text-muted-foreground">
                {`${t("projects.monitor.question", "Needs your answer")} · ${topAttention.project_name || t("projects.monitor.otherChats")}`}
              </p>
              <p className="break-words text-[12.5px] font-medium text-foreground [overflow-wrap:anywhere]">
                {topAttention.prompt || topAttention.title}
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
                  project: topAttention.project_name || t("projects.monitor.otherChats"),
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
            return (
              <WorkProposalCard
                key={proposal.proposal_id}
                proposal={proposal}
                activeDispatches={activeDispatches}
                dispatchCapabilities={sessions.find((row) => row.project_id === proposal.project_id
                  && row.assignment_id === proposal.destination_assignment_id)?.dispatch_capabilities}
                transport={transport}
                mutationsEnabled={mutationsEnabled}
                isStale={isStale || unavailable || isWorkProposalStale(proposal,
                  overview?.projects.find((project) => project.id === proposal.project_id), overview?.other_chats)}
                onOpenChat={onOpenChat}
                onDispatchConfirmed={() => {
                  // Hide the approved request immediately; live status shows the run.
                  markProposalApproved(proposal.proposal_id);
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
      : unavailable || accessRevoked
        ? ""
        : t("projects.live.loading", { defaultValue: "Loading…" });

    return (
      <div
        data-testid="home-work-rail"
        className="flex min-w-0 flex-col gap-3 px-1.5 py-1 text-[12.5px]"
      >
        {/* Header */}
        <div
          data-testid="live-work-strip"
          className="flex items-center justify-between gap-2 px-0.5 pb-0.5"
        >
          <div className="flex min-w-0 items-center gap-2">
            {overview?.has_active_runs ? (
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-sky-500 motion-reduce:animate-none" aria-hidden />
            ) : unavailable || accessRevoked ? (
              <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-500/85" aria-hidden />
            ) : (
              <span
                className="h-1.5 w-1.5 shrink-0 rounded-full bg-muted-foreground/50"
                aria-hidden
              />
            )}
            <h2 className="truncate text-[13px] font-medium tracking-[-0.01em] text-foreground">
              {t("projects.live.workStatus", { defaultValue: "Work status" })}
            </h2>
          </div>
          <span className="shrink-0 text-[11.5px] tabular-nums text-muted-foreground">
            {summaryText}
          </span>
        </div>

        {/* Stale / access notice */}
        {accessRevoked ? (
          <p className="border-t border-border/45 pt-3 text-[12px] leading-relaxed text-muted-foreground">
            {t("projects.live.accessRevoked")}
          </p>
        ) : unavailable ? (
          <div className="flex items-center justify-between gap-2 border-t border-border/45 pt-3 text-[12px] text-muted-foreground">
            <span>{t("projects.live.unavailable")}</span>
            {onRefresh ? (
              <button
                type="button"
                onClick={onRefresh}
                className="rounded-md px-2 py-1 font-medium text-foreground transition-colors duration-150 [@media(hover:hover)]:hover:bg-muted/60"
              >
                {t("projects.actions.retry")}
              </button>
            ) : null}
          </div>
        ) : null}

        {/* Pending confirmations & questions */}
        {pendingItemsContent ? (
          <section className="space-y-2 border-t border-border/45 pt-3">
            <div className="flex items-center justify-between px-0.5">
              <h3 className="text-[12px] font-medium text-muted-foreground">
                {t("projects.live.needsReview", { defaultValue: "Needs confirmation" })}
              </h3>
              {extraBadge ? (
                <span className="rounded-full bg-muted/65 px-2 py-0.5 text-[10.5px] font-medium tabular-nums text-muted-foreground">
                  {overlayItemCount}
                </span>
              ) : null}
            </div>
            {pendingItemsContent}
          </section>
        ) : null}

        {!accessRevoked && overview && <RecentSessions overview={overview} onOpenChat={onOpenChat} />}

        {isStale ? (
          <p
            data-testid="live-work-strip-stale"
            className="border-t border-border/45 px-0.5 pt-2.5 text-[11px] text-muted-foreground"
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
    <div data-testid="home-work-strip" className="min-w-0 max-w-full">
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
  );
}
