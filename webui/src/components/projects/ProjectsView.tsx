import { useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Clock,
  Eye,
  Loader2,
  Menu,
  RefreshCw,
  ShieldAlert,
} from "lucide-react";

import type { ProjectsStaleReason } from "@/hooks/useProjectsOverview";
import type {
  AttentionItemPayload,
  OutcomeOverviewPayload,
  ProjectDetailResponse,
  ProjectOverviewPayload,
  ProjectsOverviewResponse,
  SessionAssignmentRowPayload,
} from "@/lib/projects-types";
import { cn } from "@/lib/utils";
import {
  formatActivityDirection,
  formatAttentionKindLabel,
  formatModelMetadata,
  formatObservedTimestamp,
  formatSettlementResult,
} from "./project-format";

export interface ProjectsViewProps {
  overview: ProjectsOverviewResponse | null;
  loading: boolean;
  refreshing?: boolean;
  isStale: boolean;
  staleReason?: ProjectsStaleReason | null;
  unavailable?: boolean;
  accessRevoked?: boolean;
  error?: string | null;
  lastUpdatedAt?: number | null;
  detailsByProjectId?: Record<string, ProjectDetailResponse>;
  detailLoadingId?: string | null;
  detailErrorsByProjectId?: Record<string, string>;
  expandedProjectIds?: ReadonlySet<string>;
  onToggleProject?: (projectId: string) => void;
  onExpandProject?: (projectId: string) => void;
  onRefresh: () => void;
  onOpenChat: (sessionKey: string, focusId?: string) => void;
  onBack?: () => void;
  onToggleSidebar?: () => void;
  hideSidebarToggleForHostChrome?: boolean;
  hideSidebarToggle?: boolean;
  hostChromeInset?: boolean;
  initialScrollTop?: number;
  onScrollPositionChange?: (scrollTop: number) => void;
  restoreFocusId?: string | null;
  onFocusRestored?: () => void;
  active?: boolean;
}

function staleReasonLabel(reason: ProjectsStaleReason | null | undefined): string {
  switch (reason) {
    case "disconnected":
      return "Disconnected";
    case "unavailable":
      return "Store unavailable";
    case "expired":
    default:
      return "Freshness expired";
  }
}

export function ProjectsView({
  overview,
  loading,
  refreshing = false,
  isStale,
  staleReason,
  unavailable = false,
  accessRevoked = false,
  error = null,
  detailsByProjectId = {},
  detailLoadingId = null,
  detailErrorsByProjectId = {},
  expandedProjectIds: controlledExpandedIds,
  onToggleProject,
  onExpandProject,
  onRefresh,
  onOpenChat,
  onBack,
  onToggleSidebar,
  hideSidebarToggleForHostChrome = false,
  hideSidebarToggle = false,
  hostChromeInset = false,
  initialScrollTop = 0,
  onScrollPositionChange,
  restoreFocusId = null,
  onFocusRestored,
  active = true,
}: ProjectsViewProps) {
  const [localExpandedIds, setLocalExpandedIds] = useState<Set<string>>(() => new Set());
  const expandedIds = controlledExpandedIds ?? localExpandedIds;
  const scrollContainerRef = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => {
    if (!active) return;
    const el = scrollContainerRef.current;
    if (el && initialScrollTop > 0) {
      el.scrollTop = initialScrollTop;
    }
  }, [active, initialScrollTop]);

  useEffect(() => {
    if (!active || !restoreFocusId) return;
    const container = scrollContainerRef.current;
    if (!container) return;
    const target = Array.from(
      container.querySelectorAll<HTMLElement>("[data-focus-id]"),
    ).find((node) => node.dataset.focusId === restoreFocusId);
    if (target) {
      target.focus({ preventScroll: true });
      onFocusRestored?.();
    }
  }, [active, onFocusRestored, restoreFocusId]);

  const handleToggleProject = (projectId: string) => {
    const willExpand = !expandedIds.has(projectId);
    if (onToggleProject) {
      onToggleProject(projectId);
    } else {
      setLocalExpandedIds((current) => {
        const next = new Set(current);
        if (next.has(projectId)) next.delete(projectId);
        else next.add(projectId);
        return next;
      });
    }
    if (willExpand) {
      onExpandProject?.(projectId);
    }
  };

  const projects = overview?.projects ?? [];
  const totalCount = overview?.total_projects ?? projects.length;
  const activeRunCount = overview?.active_run_count ?? 0;
  const needsAttentionCount = overview?.needs_attention_count ?? 0;

  return (
    <section
      aria-label="Projects"
      data-testid="projects-view"
      className="flex h-full min-h-0 w-full flex-col bg-background text-foreground"
    >
      <header
        className={cn(
          "flex shrink-0 items-center justify-between gap-2 border-b border-border/70 px-3 py-2 sm:px-6",
          hostChromeInset && "pt-8",
        )}
      >
        <div className="flex min-w-0 items-center gap-1.5 sm:gap-2">
          {!hideSidebarToggle && onToggleSidebar ? (
            <button
              type="button"
              aria-label="Toggle sidebar"
              onClick={onToggleSidebar}
              className={cn(
                "touch-target inline-flex min-h-11 min-w-11 shrink-0 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground sm:min-h-8 sm:min-w-8",
                hideSidebarToggleForHostChrome && "min-[900px]:hidden",
              )}
            >
              <Menu className="h-4 w-4" aria-hidden />
            </button>
          ) : null}
          {onBack ? (
            <button
              type="button"
              onClick={onBack}
              className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-full px-2.5 text-[12px] font-medium text-muted-foreground transition-colors hover:bg-muted/70 hover:text-foreground sm:min-h-8"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden />
              <span>Back</span>
            </button>
          ) : null}
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {isStale ? (
            <span
              data-testid="projects-stale-badge"
              className="inline-flex items-center gap-1 rounded-full border border-border bg-muted/60 px-2.5 py-0.5 text-[11px] font-medium text-foreground"
            >
              <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden />
              <span>Stale · {staleReasonLabel(staleReason)}</span>
            </span>
          ) : null}
          <button
            type="button"
            aria-label="Refresh projects"
            onClick={onRefresh}
            className="touch-target inline-flex min-h-11 min-w-11 items-center justify-center gap-1.5 rounded-md border border-border/70 px-2.5 text-[12px] font-medium text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground sm:min-h-8 sm:min-w-8"
          >
            <RefreshCw
              className={cn("h-3.5 w-3.5", refreshing && "animate-spin motion-reduce:animate-none")}
              aria-hidden
            />
            <span className="hidden sm:inline">Refresh</span>
          </button>
        </div>
      </header>

      <div
        ref={scrollContainerRef}
        data-testid="projects-scroll-container"
        onScroll={(event) => {
          onScrollPositionChange?.(event.currentTarget.scrollTop);
        }}
        className="min-h-0 flex-1 overflow-y-auto overscroll-contain"
      >
        <div className="mx-auto w-full max-w-[760px] px-4 py-6 sm:px-6 sm:py-8">
          <div className="mb-6 flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h1 className="text-[20px] font-semibold tracking-tight text-foreground">
                Projects
              </h1>
              {overview ? (
                <p
                  data-testid="projects-totals"
                  className={cn(
                    "mt-1 text-[13px]",
                    isStale ? "text-muted-foreground" : "text-muted-foreground",
                  )}
                >
                  {totalCount} {totalCount === 1 ? "project" : "projects"}
                  {" · "}
                  {activeRunCount} running
                  {" · "}
                  {needsAttentionCount} needs you
                  {isStale ? " · Stale" : ""}
                </p>
              ) : null}
            </div>
          </div>

          {accessRevoked ? (
            <div
              role="status"
              data-testid="projects-revoked"
              className="border-t border-border/70 py-8 text-[13px] text-muted-foreground"
            >
              Access to Projects is unavailable or was revoked. Direct chats remain accessible if authorized.
            </div>
          ) : loading && !overview ? (
            <div
              role="status"
              className="flex items-center gap-2 border-t border-border/70 py-8 text-[13px] text-muted-foreground"
            >
              <Loader2 className="h-4 w-4 animate-spin motion-reduce:animate-none" aria-hidden />
              <span>Loading projects…</span>
            </div>
          ) : !overview && (unavailable || error) ? (
            <div
              role="status"
              data-testid="projects-unavailable"
              className="space-y-3 border-t border-border/70 py-8"
            >
              <p className="text-[14px] font-medium text-foreground">
                {unavailable ? "Projects unavailable" : "Could not load projects"}
              </p>
              <p className="text-[13px] text-muted-foreground">
                Work tracking is currently unavailable. Direct chats and Stop controls remain usable.
              </p>
              <button
                type="button"
                onClick={onRefresh}
                className="touch-target inline-flex min-h-11 items-center rounded-md border border-border/80 px-3 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50 sm:min-h-8"
              >
                Retry
              </button>
            </div>
          ) : projects.length === 0 ? (
            <div
              data-testid="projects-empty"
              className="border-t border-border/70 py-8 text-[13px] text-muted-foreground"
            >
              No projects tracked yet.
            </div>
          ) : (
            <div className="divide-y divide-border/70 border-y border-border/70">
              {projects.map((project) => {
                const detail = detailsByProjectId[project.id];
                const resolvedProject = detail?.project ?? project;
                return (
                  <ProjectRow
                    key={project.id}
                    project={resolvedProject}
                    historicalAssignments={detail?.historical_assignments ?? []}
                    detailLoading={detailLoadingId === project.id}
                    detailError={detailErrorsByProjectId[project.id] ?? null}
                    expanded={expandedIds.has(project.id)}
                    isStale={isStale}
                    onToggle={() => handleToggleProject(project.id)}
                    onOpenChat={onOpenChat}
                  />
                );
              })}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

function ProjectRow({
  project,
  historicalAssignments,
  detailLoading,
  detailError,
  expanded,
  isStale,
  onToggle,
  onOpenChat,
}: {
  project: ProjectOverviewPayload;
  historicalAssignments: SessionAssignmentRowPayload[];
  detailLoading: boolean;
  detailError: string | null;
  expanded: boolean;
  isStale: boolean;
  onToggle: () => void;
  onOpenChat: (sessionKey: string, focusId?: string) => void;
}) {
  const countsLabel = [
    project.counts.active_runs > 0 ? `${project.counts.active_runs} running` : null,
    project.counts.needs_attention > 0 ? `${project.counts.needs_attention} needs you` : null,
    project.counts.open_outcomes > 0
      ? `${project.counts.open_outcomes} open ${project.counts.open_outcomes === 1 ? "outcome" : "outcomes"}`
      : null,
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <article
      data-testid={`project-row-${project.id}`}
      className="py-4"
    >
      <button
        type="button"
        aria-expanded={expanded}
        onClick={onToggle}
        className="touch-target group flex min-h-11 w-full items-start gap-2.5 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <span className="mt-1 shrink-0 text-muted-foreground transition-colors group-hover:text-foreground">
          {expanded ? (
            <ChevronDown className="h-4 w-4" aria-hidden />
          ) : (
            <ChevronRight className="h-4 w-4" aria-hidden />
          )}
        </span>
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
            <div className="flex min-w-0 flex-wrap items-center gap-2">
              <h2 className="break-words text-[15px] font-semibold text-foreground [overflow-wrap:anywhere]">
                {project.name}
              </h2>
              {project.archived ? (
                <span className="rounded border border-border/80 px-1.5 py-0.5 text-[10px] text-muted-foreground">
                  Archived
                </span>
              ) : null}
              {isStale ? (
                <span className="rounded border border-border/80 px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground">
                  Stale
                </span>
              ) : null}
            </div>
            {countsLabel ? (
              <span className="text-[12px] text-muted-foreground">
                {countsLabel}
              </span>
            ) : null}
          </div>
          <p className="break-words text-[13px] leading-relaxed text-muted-foreground [overflow-wrap:anywhere]">
            {project.summary || project.purpose}
          </p>
        </div>
      </button>

      {project.attention_items.length > 0 ? (
        <div className="mt-3 space-y-2 pl-6">
          {project.attention_items.map((item) => (
            <AttentionRow
              key={item.id}
              item={item}
              isStale={isStale}
              onOpenChat={onOpenChat}
            />
          ))}
        </div>
      ) : null}

      {expanded ? (
        <div className="mt-4 space-y-5 pl-6">
          {project.workspace_refs.length > 0 ? (
            <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] font-mono text-muted-foreground">
              {project.workspace_refs.map((ref) => (
                <span key={ref} className="break-all">
                  {ref}
                </span>
              ))}
            </div>
          ) : null}

          {detailLoading ? (
            <div className="flex items-center gap-1.5 text-[12px] text-muted-foreground">
              <Loader2 className="h-3.5 w-3.5 animate-spin motion-reduce:animate-none" aria-hidden />
              <span>Refreshing project details…</span>
            </div>
          ) : null}
          {detailError ? (
            <p className="text-[12px] text-muted-foreground">
              Showing cached summary ({detailError}).
            </p>
          ) : null}

          {project.outcomes.map((outcome) => (
            <OutcomeBlock
              key={outcome.id}
              outcome={outcome}
              isStale={isStale}
              onOpenChat={onOpenChat}
            />
          ))}

          {project.project_sessions.length > 0 ? (
            <div className="space-y-2">
              <h3 className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                Project sessions
              </h3>
              <div className="divide-y divide-border/50 border-t border-border/50">
                {project.project_sessions.map((row) => (
                  <SessionAssignmentRow
                    key={row.assignment_id}
                    row={row}
                    isStale={isStale}
                    onOpenChat={onOpenChat}
                  />
                ))}
              </div>
            </div>
          ) : null}

          {historicalAssignments.length > 0 ? (
            <details className="border-t border-border/50 pt-3">
              <summary className="cursor-pointer text-[12px] font-medium text-muted-foreground hover:text-foreground">
                Past sessions ({historicalAssignments.length})
              </summary>
              <div className="mt-2 divide-y divide-border/50">
                {historicalAssignments.map((row) => (
                  <SessionAssignmentRow
                    key={row.assignment_id}
                    row={row}
                    isStale={isStale}
                    onOpenChat={onOpenChat}
                  />
                ))}
              </div>
            </details>
          ) : null}
        </div>
      ) : null}
    </article>
  );
}

function AttentionRow({
  item,
  isStale,
  onOpenChat,
}: {
  item: AttentionItemPayload;
  isStale: boolean;
  onOpenChat: (sessionKey: string, focusId?: string) => void;
}) {
  const kindLabel = formatAttentionKindLabel(item.kind);
  const focusId = `attention:${item.id}`;
  const Icon =
    item.kind === "approval"
      ? ShieldAlert
      : item.kind === "review"
        ? Eye
        : CircleHelp;

  return (
    <div
      data-testid={`attention-item-${item.id}`}
      className="flex flex-wrap items-start justify-between gap-2 rounded-lg border border-border/80 bg-muted/25 px-3 py-2.5 sm:flex-nowrap"
    >
      <div className="flex min-w-0 flex-1 items-start gap-2">
        <Icon className="mt-0.5 h-4 w-4 shrink-0 text-foreground" aria-hidden />
        <div className="min-w-0 flex-1 space-y-0.5">
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-medium text-foreground">
            <span>Needs you · {kindLabel}</span>
            {item.title ? (
              <span className="text-muted-foreground">· {item.title}</span>
            ) : null}
            {isStale ? (
              <span className="rounded border border-border/80 px-1 text-[10px] text-muted-foreground">
                Stale
              </span>
            ) : null}
          </div>
          <p className="break-words text-[13px] text-foreground [overflow-wrap:anywhere]">
            {item.prompt || item.approval_target?.summary}
          </p>
          {item.approval_target?.command ? (
            <p className="break-all font-mono text-[11px] text-muted-foreground">
              {item.approval_target.command}
            </p>
          ) : null}
        </div>
      </div>
      {item.session_key ? (
        <button
          type="button"
          data-focus-id={focusId}
          onClick={() => onOpenChat(item.session_key!, focusId)}
          className="touch-target inline-flex min-h-11 shrink-0 items-center rounded-md border border-border/80 bg-background px-3 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/60 sm:min-h-8"
        >
          Open chat
        </button>
      ) : null}
    </div>
  );
}

function OutcomeBlock({
  outcome,
  isStale,
  onOpenChat,
}: {
  outcome: OutcomeOverviewPayload;
  isStale: boolean;
  onOpenChat: (sessionKey: string, focusId?: string) => void;
}) {
  return (
    <div className="space-y-2 border-t border-border/50 pt-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div className="min-w-0 flex-1">
          <h3 className="break-words text-[13px] font-medium text-foreground [overflow-wrap:anywhere]">
            {outcome.objective}
          </h3>
          {outcome.next_action ? (
            <p className="mt-0.5 break-words text-[12px] text-muted-foreground [overflow-wrap:anywhere]">
              Next: {outcome.next_action}
            </p>
          ) : null}
        </div>
        <div className="flex shrink-0 items-center gap-1.5 text-[11px] text-muted-foreground">
          <span className="capitalize">{outcome.disposition}</span>
          {outcome.held ? (
            <span className="rounded border border-border/80 px-1.5 py-0.5 text-[10px]">
              Held
            </span>
          ) : null}
        </div>
      </div>

      {outcome.sessions.length > 0 ? (
        <div className="divide-y divide-border/50">
          {outcome.sessions.map((row) => (
            <SessionAssignmentRow
              key={row.assignment_id}
              row={row}
              isStale={isStale}
              onOpenChat={onOpenChat}
            />
          ))}
        </div>
      ) : null}
    </div>
  );
}

function SessionAssignmentRow({
  row,
  isStale,
  onOpenChat,
}: {
  row: SessionAssignmentRowPayload;
  isStale: boolean;
  onOpenChat: (sessionKey: string, focusId?: string) => void;
}) {
  const direction = formatActivityDirection(row.live_activity);
  const resultText = formatSettlementResult(row.progress);
  const resultTime = formatObservedTimestamp(row.progress.last_result_at);
  const modelMeta = formatModelMetadata(row.model_preset, row.model_locality);
  const focusId = `session:${row.assignment_id}`;
  const isRunning =
    row.live_activity.state === "running"
    || row.live_activity.state === "waiting_approval"
    || row.live_activity.state === "stopping";

  return (
    <div
      data-testid={`session-row-${row.assignment_id}`}
      className="flex flex-col gap-2.5 py-3 sm:flex-row sm:items-start sm:justify-between sm:gap-4"
    >
      <div className="min-w-0 flex-1 space-y-1.5">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          {isRunning ? (
            <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-foreground/75 motion-reduce:animate-none" aria-hidden />
          ) : null}
          <span className="break-words text-[13px] font-medium text-foreground [overflow-wrap:anywhere]">
            {row.title || row.role}
          </span>
          {row.role && row.title && row.role.toLowerCase() !== row.title.toLowerCase() ? (
            <span className="text-[11px] text-muted-foreground">
              {row.role}
            </span>
          ) : null}
          {modelMeta ? (
            <span className="text-[11px] text-muted-foreground">
              {modelMeta}
            </span>
          ) : null}
          {row.origin_status !== "verified" ? (
            <span className="rounded border border-border/80 px-1.5 py-0.5 text-[10px] text-muted-foreground">
              Origin {row.origin_status}
            </span>
          ) : null}
          {isStale ? (
            <span className="rounded border border-border/80 px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground">
              Stale
            </span>
          ) : null}
        </div>

        {/* Fact 1: Current direction */}
        <p
          className={cn(
            "break-words text-[12.5px] leading-snug [overflow-wrap:anywhere]",
            direction.unavailable ? "italic text-muted-foreground" : "text-foreground/90",
          )}
        >
          {direction.text}
        </p>

        {/* Fact 2: Last confirmed result + next step */}
        <p className="break-words text-[12px] leading-snug text-muted-foreground [overflow-wrap:anywhere]">
          <span>{resultText}</span>
          {resultTime ? <span> · {resultTime}</span> : null}
          {row.progress.next_action ? (
            <span> · Next: {row.progress.next_action}</span>
          ) : null}
          {row.progress.evidence_status === "unavailable" ? (
            <span> · Evidence unavailable</span>
          ) : null}
        </p>

        {/* Fact 3: Attention / External wait (explicitly separated) */}
        {row.attention.external_wait ? (
          <p
            data-testid={`external-wait-${row.assignment_id}`}
            className="flex items-start gap-1.5 text-[12px] text-muted-foreground"
          >
            <Clock className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
            <span className="break-words [overflow-wrap:anywhere]">
              <span className="font-medium text-foreground/80">External wait:</span>{" "}
              {row.attention.external_wait}
            </span>
          </p>
        ) : null}

        {row.attention.open_questions.map((q) => (
          <p
            key={q.id}
            data-testid={`owner-attention-${row.assignment_id}`}
            className="flex items-start gap-1.5 text-[12px] text-foreground"
          >
            <CircleHelp className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
            <span className="break-words [overflow-wrap:anywhere]">
              <span className="font-medium">Needs you · Question:</span>{" "}
              {q.prompt || q.title}
            </span>
          </p>
        ))}

        {row.attention.pending_approvals.map((approval) => (
          <p
            key={approval.approval_id}
            data-testid={`owner-attention-approval-${row.assignment_id}`}
            className="flex items-start gap-1.5 text-[12px] text-foreground"
          >
            <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
            <span className="break-words [overflow-wrap:anywhere]">
              <span className="font-medium">Needs you · Approval:</span>{" "}
              {approval.summary}
            </span>
          </p>
        ))}

        {row.attention.needs_review_reason ? (
          <p
            data-testid={`owner-attention-review-${row.assignment_id}`}
            className="flex items-start gap-1.5 text-[12px] text-foreground"
          >
            <Eye className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
            <span className="break-words [overflow-wrap:anywhere]">
              <span className="font-medium">Needs you · Review:</span>{" "}
              {row.attention.needs_review_reason}
            </span>
          </p>
        ) : null}
      </div>

      <button
        type="button"
        data-focus-id={focusId}
        onClick={() => onOpenChat(row.session_key, focusId)}
        className="touch-target inline-flex min-h-11 shrink-0 items-center justify-center rounded-md border border-border/80 bg-background px-3 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/60 sm:min-h-8"
      >
        Open chat
      </button>
    </div>
  );
}
