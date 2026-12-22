import { BoardSections } from "@/components/board/Board";
import type { TFunction } from "i18next";
import { formatProjectReason } from "./project-reasons";
import { isWorkProposalStale } from "@/lib/workProposals";
import { ProjectCreationControls } from "./ProjectCreationControls";
import { WorkProposalCard } from "./WorkProposalCard";
import type { WorkProposalPayload } from "@/lib/projects-types";
import { collectDispatches, DispatchStatusBadge } from "@/components/projects/DispatchStatusBadge";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  Bell,
  StickyNote,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Clock,
  Eye,
  FileText,
  Folder,
  Link2,
  Loader2,
  Menu,
  Plus,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Unlink2,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import { ApprovalRequestCard } from "@/components/thread/ApprovalRequestCard";
import { isProjectDetailStale, type ProjectsStaleReason } from "@/hooks/useProjectsOverview";
import {
  attachProjectAssignment,
  correctProjectDecision,
  createProject,
  createProjectOperationId,
  endProjectAssignment,
  downloadProjectExport,
  purgeProject,
  parseProjectMutationError,
  reconnectProjectAssignment,
  revokeProjectArtifact,
  shareProjectArtifact,
  ApiError,
  type WebUIMutationTransport,
} from "@/lib/api";
import type {
  ApprovalTargetPayload,
  AttentionItemPayload,
  FlaggedResultPayload,
  ProjectDecisionPayload,
  ProjectDetailResponse,
  ProjectOverviewPayload,
  ProjectsOverviewResponse,
  ReuseDeniedDetails,
  SessionAssignmentRowPayload,
  SharedArtifactPayload,
} from "@/lib/projects-types";
import type { ApprovalDecisionPayload, ChatSummary } from "@/lib/types";
import { cn } from "@/lib/utils";
import { getMobileRuntime } from "@/lib/mobile-runtime";
import { useOptionalClient } from "@/providers/ClientProvider";
import { WorkQuestionCard } from "./WorkQuestionCard";
import { ProjectActionConfirm } from "./ProjectActionConfirm";
import {
  collectProjectSessions,
  runningCount,
  formatActivityDirection,
  formatAttentionKindLabel,
  formatModelMetadata,
  formatObservedTimestamp,
  formatSettlementResult,
} from "./project-format";

export interface ProjectsViewProps {
  board?: boolean;
  showProjects?: boolean;
  proposals?: WorkProposalPayload[];
  onDismissProposal?: (proposalId: string) => void;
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
  detailFetchedAtByProjectId?: Record<string, number>;
  detailLoadingId?: string | null;
  detailLoadingByProjectId?: Record<string, boolean>;
  detailErrorsByProjectId?: Record<string, string>;
  expandedProjectIds?: ReadonlySet<string>;
  onToggleProject?: (projectId: string) => void;
  onExpandProject?: (projectId: string) => void;
  onRefresh: () => void;
  onRefreshProjectDetail?: (projectId: string) => void;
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
  transport?: WebUIMutationTransport | null;
  mutationsEnabled?: boolean;
  availableSessions?: ChatSummary[];
  onMutated?: (projectId?: string) => void;
  onStartNewChat?: (project: ProjectOverviewPayload) => void;
  onApproveRuntimeApproval?: (
    target: ApprovalTargetPayload,
    decision: ApprovalDecisionPayload["decision"],
  ) => Promise<void> | void;
  focusDecisionJump?: { projectId: string; decisionEntryId: string } | null;
  onClearFocusDecisionJump?: () => void;
}

function staleReasonLabel(reason: ProjectsStaleReason | null | undefined, t: TFunction): string {
  switch (reason) {
    case "disconnected":
      return t("projects.stale.disconnected");
    case "unavailable":
      return t("projects.stale.unavailable");
    case "expired":
    default:
      return t("projects.stale.expired");
  }
}

function formatByteSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatMutationErrorText(error: unknown, fallback: string, t: TFunction): string {
  const parsed = parseProjectMutationError(error);
  if (parsed) return parsed.detail === parsed.code ? formatProjectReason(parsed.code, t) : parsed.detail;
  if (error instanceof Error && error.message) return error.message;
  return fallback;
}

/**
 * Stable per-intent `operation_id` tracker for project forms and row actions.
 * Retrying the same payload reuses the same `operation_id`; changing the payload
 * allocates a fresh `operation_id`.
 */
function useStableOperationId() {
  const intentRef = useRef<{ signature: string; operationId: string } | null>(null);
  return (action: string, payload: unknown): string => {
    const signature = `${action}:${JSON.stringify(payload)}`;
    if (intentRef.current && intentRef.current.signature === signature) {
      return intentRef.current.operationId;
    }
    const operationId = createProjectOperationId("op_proj");
    intentRef.current = { signature, operationId };
    return operationId;
  };
}

export function ProjectsView(props: ProjectsViewProps) {
  const {
    board = false, showProjects = true, active = true,
    isStale, staleReason, onRefresh, refreshing = false,
    onBack,
    onToggleSidebar,
    hideSidebarToggleForHostChrome = false,
    hideSidebarToggle = false,
    hostChromeInset = false,
    initialScrollTop = 0,
    onScrollPositionChange,
    restoreFocusId = null,
    onFocusRestored,
  } = props;
  const { t } = useTranslation();
  const title = board ? t("board.title", { defaultValue: "Board" }) : t("projects.title");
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

  const controls = (
    <div className="flex shrink-0 items-center gap-2">
      {isStale ? (
        <span
          data-testid="projects-stale-badge"
          className="inline-flex items-center gap-1 rounded-full border border-border bg-muted/60 px-2.5 py-0.5 text-[11px] font-medium text-foreground"
        >
          <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden />
          <span>{t("projects.stale.withReason", { reason: staleReasonLabel(staleReason, t) })}</span>
        </span>
      ) : null}
      <button
        type="button"
        aria-label={t("projects.actions.refreshProjects")}
        onClick={onRefresh}
        className="touch-target inline-flex min-h-11 min-w-11 items-center justify-center gap-1.5 rounded-md border border-border/70 px-2.5 text-[12px] font-medium text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground sm:min-h-8 sm:min-w-8"
      >
        <RefreshCw
          className={cn("h-3.5 w-3.5", refreshing && "animate-spin motion-reduce:animate-none")}
          aria-hidden
        />
        <span className="hidden sm:inline">{t("projects.actions.refresh")}</span>
      </button>
    </div>
  );

  return (
    <section
      aria-label={title}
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
              aria-label={t("projects.actions.toggleSidebar")}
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
              <span>{t("projects.actions.back")}</span>
            </button>
          ) : null}
        </div>
        {board ? <h1 className="mr-auto text-[15px] font-semibold">{title}</h1> : controls}
      </header>

      <div
        ref={scrollContainerRef}
        data-testid="projects-scroll-container"
        onScroll={(event) => {
          onScrollPositionChange?.(event.currentTarget.scrollTop);
        }}
        className="min-h-0 flex-1 overflow-y-auto overscroll-contain [container-type:inline-size]"
      >
        {board && showProjects && (
          <nav aria-label={title} className="board-jump sticky top-0 z-10 flex flex-wrap justify-evenly border-b border-border bg-background">
            {[
              { id: "board-projects", label: t("projects.title"), Icon: Folder },
              { id: "board-reminders", label: t("board.reminders"), Icon: Bell },
              { id: "board-notes", label: t("board.notes"), Icon: StickyNote },
            ].map(({ id, label, Icon }) => (
              <button key={id} type="button"
                className="inline-flex min-h-11 items-center gap-1.5 px-2 text-xs font-medium hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring"
                onClick={() => {
                  const heading = document.getElementById(id);
                  heading?.scrollIntoView({ block: "start" });
                  heading?.focus({ preventScroll: true });
                }}>
                <Icon className="size-4" aria-hidden />{label}
              </button>
            ))}
          </nav>
        )}
        <div className={cn("mx-auto w-full px-4 py-5 sm:px-6 sm:py-7",
          board && showProjects ? "board-layout grid max-w-[1280px] items-start gap-6" : "max-w-[960px]",
        )}>
          {showProjects && (
            <div className="min-w-0">
              <ProjectsSection {...props} controls={board ? controls : null} />
            </div>
          )}
          {board && <BoardSections active={active} />}
        </div>
      </div>
    </section>
  );
}

function ProjectsSection({
  controls,
  proposals,
  onDismissProposal,
  overview,
  loading,
  isStale,
  unavailable = false,
  accessRevoked = false,
  error = null,
  lastUpdatedAt = null,
  detailsByProjectId = {},
  detailFetchedAtByProjectId = {},
  detailLoadingId = null,
  detailLoadingByProjectId,
  detailErrorsByProjectId = {},
  expandedProjectIds: controlledExpandedIds,
  onToggleProject,
  onExpandProject,
  onRefresh,
  onRefreshProjectDetail,
  onOpenChat,
  active = true,
  transport: propTransport,
  mutationsEnabled,
  availableSessions = [],
  onMutated,
  onStartNewChat,
  onApproveRuntimeApproval,
  focusDecisionJump = null,
  onClearFocusDecisionJump,
}: ProjectsViewProps & { controls: React.ReactNode }) {
  const { t } = useTranslation();
  const clientCtx = useOptionalClient();
  const transport = propTransport ?? clientCtx?.client ?? null;

  const [localExpandedIds, setLocalExpandedIds] = useState<Set<string>>(() => new Set());
  const expandedIds = controlledExpandedIds ?? localExpandedIds;

  const [createProjectOpen, setCreateProjectOpen] = useState(false);
  const [newProjectName, setNewProjectName] = useState("");
  const [newProjectPurpose, setNewProjectPurpose] = useState("");
  const [newProjectRefs, setNewProjectRefs] = useState("");
  const [creatingProject, setCreatingProject] = useState(false);
  const [createProjectError, setCreateProjectError] = useState<string | null>(null);
  const getOpId = useStableOperationId();

  const effectiveMutationsEnabled = Boolean(
    transport
    && (
      mutationsEnabled
      ?? Object.values(detailsByProjectId).some((detail) => detail.mutations_enabled === true)
    ),
  );

  const ensureProjectExpanded = (projectId: string) => {
    if (expandedIds.has(projectId)) return;
    if (onToggleProject) {
      onToggleProject(projectId);
    } else {
      setLocalExpandedIds((current) => {
        const next = new Set(current);
        next.add(projectId);
        return next;
      });
    }
    onExpandProject?.(projectId);
  };

  useEffect(() => {
    if (!focusDecisionJump) return;
    if (!expandedIds.has(focusDecisionJump.projectId)) {
      if (onToggleProject) {
        onToggleProject(focusDecisionJump.projectId);
      } else {
        setLocalExpandedIds((current) => {
          const next = new Set(current);
          next.add(focusDecisionJump.projectId);
          return next;
        });
      }
      onExpandProject?.(focusDecisionJump.projectId);
    }
  }, [expandedIds, focusDecisionJump, onExpandProject, onToggleProject]);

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

  const handleCreateProject = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!transport || !effectiveMutationsEnabled || isStale) return;
    const name = newProjectName.trim();
    if (!name) return;
    const purpose = newProjectPurpose.trim();
    const workspaceRefs = newProjectRefs
      .split(/[\n,]/)
      .map((item) => item.trim())
      .filter(Boolean);
    const payload = {
      name,
      ...(purpose ? { purpose } : {}),
      ...(workspaceRefs.length > 0 ? { workspace_refs: workspaceRefs } : {}),
    };
    const operationId = getOpId("projects.project.create", payload);
    setCreatingProject(true);
    setCreateProjectError(null);
    try {
      const response = await createProject(transport, {
        operation_id: operationId,
        ...payload,
      });
      setNewProjectName("");
      setNewProjectPurpose("");
      setNewProjectRefs("");
      setCreateProjectOpen(false);
      onMutated?.(response.project.id);
      onExpandProject?.(response.project.id);
      if (!onToggleProject) {
        setLocalExpandedIds((current) => {
          const next = new Set(current);
          next.add(response.project.id);
          return next;
        });
      }
    } catch (err) {
      setCreateProjectError(
        formatMutationErrorText(
          err,
          t("projects.create.failed", { defaultValue: "Could not create project." }),
          t,
        ),
      );
    } finally {
      setCreatingProject(false);
    }
  };

  const Heading = controls ? "h2" : "h1";
  const projects = overview?.projects ?? [];
  const totalCount = overview?.total_projects ?? projects.length;
  const activeRunCount = overview
    ? runningCount(overview.active_run_count, overview.projects.flatMap(collectProjectSessions)) : 0;
  const needsAttentionCount = overview?.needs_attention_count ?? 0;

  return (
    <>
      <div className={cn("mb-6 flex flex-wrap items-center gap-2", !controls && "justify-between")}>
        <div className={controls ? "contents" : undefined}>
          <Heading id="board-projects" tabIndex={-1} className="mr-auto scroll-mt-24 text-xl font-semibold tracking-tight text-foreground">
            {t("projects.title")}
          </Heading>
          {overview ? (
            <p
              data-testid="projects-totals"
              className={cn(
                controls ? "order-last w-full text-[13px]" : "mt-1 text-[13px]",
                isStale ? "text-muted-foreground" : "text-muted-foreground",
              )}
            >
              {t("projects.counts.projects", { count: totalCount })}
              {" · "}
              {t("projects.counts.running", { count: activeRunCount })}
              {" · "}
              {t("projects.counts.needsYou", { count: needsAttentionCount })}
              {isStale ? ` · ${t("projects.stale.badge")}` : ""}
            </p>
          ) : null}
        </div>
        {controls}
        {effectiveMutationsEnabled && !accessRevoked ? (
          <button
            type="button"
            aria-expanded={createProjectOpen}
            onClick={() => {
              setCreateProjectOpen((open) => !open);
              setCreateProjectError(null);
            }}
            disabled={isStale}
            className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-md border border-border/80 bg-background px-3 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50 disabled:opacity-50 sm:min-h-8"
          >
            <Plus className="h-3.5 w-3.5" aria-hidden />
            <span>{t("projects.create.toggle", { defaultValue: "New project" })}</span>
          </button>
        ) : null}
      </div>

      {!accessRevoked && unavailable && error && error !== "projects_unavailable" ? (
        <p
          role="status"
          data-testid="projects-unavailable-detail"
          className="mb-4 break-words text-[13px] text-muted-foreground"
        >
          {error}
        </p>
      ) : null}

      {createProjectOpen && effectiveMutationsEnabled && !accessRevoked ? (
        <form
          onSubmit={handleCreateProject}
          data-testid="create-project-form"
          className="mb-6 space-y-3 rounded-lg border border-border/80 bg-muted/20 p-4"
        >
          <div className="space-y-1">
            <label
              htmlFor="new-project-name"
              className="block text-[12px] font-medium text-foreground"
            >
              {t("projects.create.nameLabel", { defaultValue: "Project name" })}
            </label>
            <input
              id="new-project-name"
              type="text"
              required
              value={newProjectName}
              disabled={creatingProject}
              onChange={(event) => setNewProjectName(event.target.value)}
              placeholder={t("projects.create.namePlaceholder", { defaultValue: "e.g. Acme proposal" })}
              className="min-h-11 w-full rounded-md border border-border bg-background px-3 text-[13px] text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            />
          </div>
          <div className="space-y-1">
            <label
              htmlFor="new-project-purpose"
              className="block text-[12px] font-medium text-foreground"
            >
              {t("projects.create.purposeLabel", { defaultValue: "Purpose (optional)" })}
            </label>
            <input
              id="new-project-purpose"
              type="text"
              value={newProjectPurpose}
              disabled={creatingProject}
              onChange={(event) => setNewProjectPurpose(event.target.value)}
              placeholder={t("projects.create.purposePlaceholder", {
                defaultValue: "Short summary of what this project delivers",
              })}
              className="min-h-11 w-full rounded-md border border-border bg-background px-3 text-[13px] text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            />
          </div>
          <div className="space-y-1">
            <label
              htmlFor="new-project-refs"
              className="block text-[12px] font-medium text-foreground"
            >
              {t("projects.create.workspaceRefsLabel", {
                defaultValue: "Workspace paths (optional, comma-separated)",
              })}
            </label>
            <input
              id="new-project-refs"
              type="text"
              value={newProjectRefs}
              disabled={creatingProject}
              onChange={(event) => setNewProjectRefs(event.target.value)}
              placeholder={t("projects.create.workspacePlaceholder")}
              className="min-h-11 w-full rounded-md border border-border bg-background px-3 font-mono text-[12px] text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            />
          </div>
          {createProjectError ? (
            <p role="alert" className="text-[12px] text-destructive">
              {createProjectError}
            </p>
          ) : null}
          <div className="flex flex-wrap items-center justify-end gap-2">
            <button
              type="button"
              disabled={creatingProject}
              onClick={() => setCreateProjectOpen(false)}
              className="touch-target inline-flex min-h-11 items-center rounded-md px-3 text-[12px] text-muted-foreground hover:bg-accent/40 hover:text-foreground"
            >
              {t("common.cancel", { defaultValue: "Cancel" })}
            </button>
            <button
              type="submit"
              disabled={creatingProject || !newProjectName.trim() || isStale}
              className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-md bg-primary px-3.5 text-[12px] font-medium text-primary-foreground transition-colors hover:bg-primary/90 disabled:opacity-50"
            >
              {creatingProject ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden /> : null}
              <span>{t("projects.create.submit", { defaultValue: "Create project" })}</span>
            </button>
          </div>
        </form>
      ) : null}

      {accessRevoked ? (
        <div
          role="status"
          data-testid="projects-revoked"
          className="border-t border-border/70 py-8 text-[13px] text-muted-foreground"
        >
          {t("projects.revoked")}
        </div>
      ) : loading && !overview ? (
        <div
          role="status"
          className="flex items-center gap-2 border-t border-border/70 py-8 text-[13px] text-muted-foreground"
        >
          <Loader2 className="h-4 w-4 animate-spin motion-reduce:animate-none" aria-hidden />
          <span>{t("projects.loading")}</span>
        </div>
      ) : !overview && (unavailable || error) ? (
        <div
          role="status"
          data-testid="projects-unavailable"
          className="space-y-3 border-t border-border/70 py-8"
        >
          <p className="text-[14px] font-medium text-foreground">
            {t(unavailable ? "projects.unavailable" : "projects.loadFailed")}
          </p>
          <p className="text-[13px] text-muted-foreground">
            {t("projects.unavailableHint")}
          </p>
          <button
            type="button"
            onClick={onRefresh}
            className="touch-target inline-flex min-h-11 items-center rounded-md border border-border/80 px-3 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50 sm:min-h-8"
          >
            {t("projects.actions.retry")}
          </button>
        </div>
      ) : projects.length === 0 ? (
        <div
          data-testid="projects-empty"
          className="border-t border-border/70 py-8 text-[13px] text-muted-foreground"
        >
          {t("projects.empty")}
        </div>
      ) : (
        <div className="space-y-3">
          {projects.map((project) => {
            const detail = detailsByProjectId[project.id];
            const detailFetchedAt = detailFetchedAtByProjectId[project.id];
            const resolvedProject = detail && (detailFetchedAt ?? -Infinity) >= (lastUpdatedAt ?? -Infinity)
              ? detail.project
              : project;
            const detailStale = Boolean(detail && (
              detailErrorsByProjectId[project.id]
              || isProjectDetailStale(detail, detailFetchedAt, project)
            ));
            const projectMutationsEnabled = Boolean(
              transport && (detail?.mutations_enabled ?? mutationsEnabled ?? false),
            );
            return (
              <ProjectRow
                key={project.id}
                project={resolvedProject}
                proposalOverview={project}
                proposals={proposals?.filter(p => p.project_id === project.id)}
                onDismissProposal={onDismissProposal}
                detail={detail}
                historicalAssignments={detail?.historical_assignments ?? []}
                detailLoading={detailLoadingByProjectId?.[project.id] ?? (detailLoadingId === project.id)}
                detailStale={detailStale}
                detailError={detailErrorsByProjectId[project.id] ?? null}
                expanded={expandedIds.has(project.id)}
                isStale={isStale || unavailable || !active}
                transport={transport}
                mutationsEnabled={projectMutationsEnabled}
                availableSessions={availableSessions}
                focusDecisionId={
                  focusDecisionJump?.projectId === project.id
                    ? focusDecisionJump.decisionEntryId
                    : null
                }
                onClearFocusDecision={onClearFocusDecisionJump}
                onEnsureExpanded={() => ensureProjectExpanded(project.id)}
                onToggle={() => handleToggleProject(project.id)}
                onRefresh={onRefresh}
                onRefreshDetail={() => onRefreshProjectDetail ? onRefreshProjectDetail(project.id) : onRefresh()}
                onMutated={() => onMutated ? onMutated(project.id) : onRefresh()}
                onOpenChat={onOpenChat}
                onStartNewChat={onStartNewChat}
                onApproveRuntimeApproval={onApproveRuntimeApproval}
              />
            );
          })}
        </div>
      )}
    </>
  );
}

type ProjectActionTarget =
  | { kind: "project"; id: string; revision: number; name: string }
  | { kind: "assignment"; id: string; revision: number }
  | { kind: "artifact"; id: string; version: string };

interface PendingProjectAction {
  projectId: string;
  target: ProjectActionTarget;
  title: string;
  description: string;
  confirmLabel: string;
  keepLabel: string;
  destructive: boolean;
  requiredName?: string;
  onConfirm: () => void;
}

// Snapshots have no API revision. Compare all exposed record fields instead.
function artifactVersion(artifact: SharedArtifactPayload): string {
  return JSON.stringify([
    artifact.id, artifact.target_assignment_id, artifact.label, artifact.byte_size,
    artifact.media_type, artifact.status, artifact.created_at,
  ]);
}

function ProjectRow({
  proposals,
  proposalOverview,
  onDismissProposal,
  project,
  detail,
  historicalAssignments,
  detailLoading,
  detailStale,
  detailError,
  expanded,
  isStale: overviewIsStale,
  transport,
  mutationsEnabled,
  availableSessions,
  focusDecisionId,
  onClearFocusDecision,
  onEnsureExpanded,
  onToggle,
  onRefresh,
  onRefreshDetail,
  onMutated,
  onOpenChat,
  onStartNewChat,
  onApproveRuntimeApproval,
}: {
  proposals?: WorkProposalPayload[];
  onDismissProposal?: (proposalId: string) => void;
  project: ProjectOverviewPayload;
  proposalOverview: ProjectOverviewPayload;
  detail?: ProjectDetailResponse;
  historicalAssignments: SessionAssignmentRowPayload[];
  detailLoading: boolean;
  detailStale: boolean;
  detailError: string | null;
  expanded: boolean;
  isStale: boolean;
  transport: WebUIMutationTransport | null;
  mutationsEnabled: boolean;
  availableSessions: ChatSummary[];
  focusDecisionId: string | null;
  onClearFocusDecision?: () => void;
  onEnsureExpanded: () => void;
  onToggle: () => void;
  onRefresh: () => void;
  onRefreshDetail: () => void;
  onMutated: () => void;
  onOpenChat: (sessionKey: string, focusId?: string) => void;
  onStartNewChat?: (project: ProjectOverviewPayload) => void;
  onApproveRuntimeApproval?: (
    target: ApprovalTargetPayload,
    decision: ApprovalDecisionPayload["decision"],
  ) => Promise<void> | void;
}) {
  const { t } = useTranslation();
  const clientCtx = useOptionalClient();
  const [exporting, setExporting] = useState(false);
  const [purging, setPurging] = useState(false);
  const purgeInFlight = useRef(false);
  const getOpId = useStableOperationId();
  // Attention items come from the overview; everything in the expanded body uses details.
  const isStale = overviewIsStale || detailStale || !!detailError;

  const [statusNotice, setStatusNotice] = useState<{ text: string; saveOnly?: boolean } | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const [attachOpen, setAttachOpen] = useState(false);
  const [attachRole, setAttachRole] = useState("");
  const [attachSessionKey, setAttachSessionKey] = useState("");
  const [attaching, setAttaching] = useState(false);
  const [reuseDenied, setReuseDenied] = useState<{ detail: string; details: ReuseDeniedDetails } | null>(null);

  const [shareOpen, setShareOpen] = useState(false);
  const [shareTargetAssignmentId, setShareTargetAssignmentId] = useState("");
  const [shareSourceSessionKey, setShareSourceSessionKey] = useState("");
  const [shareSourcePath, setShareSourcePath] = useState("");
  const [shareLabel, setShareLabel] = useState("");
  const [sharingArtifact, setSharingArtifact] = useState(false);
  const [revokingArtifactId, setRevokingArtifactId] = useState<string | null>(null);
  // Owned by the project so removing an outcome, link or snapshot leaves a safe dialog.
  const [confirmation, setConfirmation] = useState<PendingProjectAction | null>(null);

  const [correctingDecisionId, setCorrectingDecisionId] = useState<string | null>(null);

  useEffect(() => {
    if (focusDecisionId) {
      setCorrectingDecisionId(focusDecisionId);
      onClearFocusDecision?.();
    }
  }, [focusDecisionId, onClearFocusDecision]);

  const activeSessions = useMemo(() => collectProjectSessions(project), [project]);
  const running = runningCount(project.counts.active_runs, activeSessions);
  const active = collectDispatches(activeSessions, detail?.active_dispatches);
  const decisions = detail?.decisions ?? [];
  const flaggedResults = detail?.flagged_results ?? [];
  const sharedArtifacts = detail?.shared_artifacts ?? [];
  const confirmationMatches = (() => {
    if (!confirmation || confirmation.projectId !== project.id) return false;
    const target = confirmation.target;
    switch (target.kind) {
      case "project":
        return project.id === target.id && project.revision === target.revision && project.name === target.name;
      case "assignment": {
        const current = activeSessions.find((item) => item.assignment_id === target.id);
        return current?.project_id === confirmation.projectId
          && (current.assignment_revision ?? 1) === target.revision;
      }
      case "artifact": {
        const current = sharedArtifacts.find((item) => item.id === target.id);
        return !!current && current.status === "active" && artifactVersion(current) === target.version;
      }
    }
  })();
  const confirmationChanged = isStale || !expanded || !confirmationMatches;
  const flaggedByAssignmentId = useMemo(() => {
    const map = new Map<string, FlaggedResultPayload[]>();
    for (const item of flaggedResults) {
      if (!item.assignment_id) continue;
      const list = map.get(item.assignment_id) ?? [];
      list.push(item);
      map.set(item.assignment_id, list);
    }
    return map;
  }, [flaggedResults]);

  const countsLabel = activeSessions.length > 0
    ? t("projects.counts.sessions", {
      count: activeSessions.length,
      defaultValue: activeSessions.length === 1 ? "1 session" : "{{count}} sessions",
    })
    : "";

  const handleExport = async () => {
    if (!clientCtx || exporting) return;
    setExporting(true);
    setActionError(null);
    try {
      await downloadProjectExport(clientCtx.getToken(), project.id);
    } catch (error) {
      setActionError(error instanceof ApiError && error.message === "export_too_large"
        ? t("projects.manage.exportTooLarge")
        : t("projects.manage.exportFailed"));
    } finally {
      setExporting(false);
    }
  };

  const handlePurge = async () => {
    if (!transport || !mutationsEnabled || isStale || purgeInFlight.current) return;
    purgeInFlight.current = true;
    setPurging(true);
    setActionError(null);
    const payload = { project_id: project.id, confirm_name: project.name, expected_revision: project.revision };
    try {
      await purgeProject(transport, { ...payload, operation_id: getOpId("projects.project.purge", payload) });
      onMutated();
    } catch (error) {
      const parsed = parseProjectMutationError(error);
      setActionError(parsed?.code === "project_busy"
        ? t("projects.manage.busy", {
          assignments: parsed.details.active_assignments ?? 0,
          claims: parsed.details.active_dispatch_claims ?? 0,
          routed: parsed.details.queued_or_held_rows ?? 0,
          launches: parsed.details.incomplete_launch_reservations ?? 0,
        })
        : formatMutationErrorText(error, t("projects.manage.deleteFailed"), t));
    } finally {
      purgeInFlight.current = false;
      setPurging(false);
    }
  };

  const handleAttachSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!transport || !mutationsEnabled || isStale) return;
    const role = attachRole.trim();
    const sessionKey = attachSessionKey.trim();
    if (!role || !sessionKey) return;
    const payload = {
      project_id: project.id,
      role,
      session_key: sessionKey,
    };
    const operationId = getOpId("projects.assignment.attach", payload);
    setAttaching(true);
    setActionError(null);
    setReuseDenied(null);
    try {
      await attachProjectAssignment(transport, { operation_id: operationId, ...payload });
      setAttachRole("");
      setAttachSessionKey("");
      setAttachOpen(false);
      setStatusNotice({
        text: t("projects.assignments.attached", {
          defaultValue: "Chat linked as {{role}}.",
          role,
        }),
      });
      onMutated();
    } catch (err) {
      const parsed = parseProjectMutationError(err);
      if (parsed?.code === "reuse_denied") {
        setReuseDenied({
          detail: parsed.detail,
          details: parsed.reuseDenied ?? { reason_code: "reuse_denied", requires_fresh_session: true },
        });
      } else {
        setActionError(
          formatMutationErrorText(
            err,
            t("projects.assignments.attachFailed", { defaultValue: "Could not link chat." }),
            t,
          ),
        );
      }
    } finally {
      setAttaching(false);
    }
  };

  const handleShareSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!transport || !mutationsEnabled || isStale) return;
    const targetAssignmentId = shareTargetAssignmentId || activeSessions[0]?.assignment_id || "";
    const sourceSessionKey = shareSourceSessionKey.trim();
    const sourcePath = shareSourcePath.trim();
    if (!targetAssignmentId || !sourceSessionKey || !sourcePath) return;
    const label = shareLabel.trim();
    const payload = {
      project_id: project.id,
      target_assignment_id: targetAssignmentId,
      source_session_key: sourceSessionKey,
      source_path: sourcePath,
      ...(label ? { label } : {}),
    };
    const operationId = getOpId("projects.artifact.share", payload);
    setSharingArtifact(true);
    setActionError(null);
    try {
      const res = await shareProjectArtifact(transport, { operation_id: operationId, ...payload });
      setShareSourcePath("");
      setShareLabel("");
      setShareOpen(false);
      setStatusNotice({
        text: t("projects.artifacts.shared", {
          defaultValue: "Shared snapshot: {{label}}.",
          label: res.artifact.label,
        }),
      });
      onMutated();
    } catch (err) {
      setActionError(
        formatMutationErrorText(
          err,
          t("projects.artifacts.shareFailed", { defaultValue: "Could not share snapshot." }),
          t,
        ),
      );
    } finally {
      setSharingArtifact(false);
    }
  };

  const handleRevokeArtifact = async (artifact: SharedArtifactPayload) => {
    if (!transport || !mutationsEnabled || isStale) return;
    const payload = { project_id: project.id, artifact_id: artifact.id };
    const operationId = getOpId("projects.artifact.revoke", payload);
    setRevokingArtifactId(artifact.id);
    setActionError(null);
    try {
      await revokeProjectArtifact(transport, { operation_id: operationId, ...payload });
      setStatusNotice({
        text: t("projects.artifacts.revoked", {
          defaultValue: "Revoked snapshot {{label}}.",
          label: artifact.label,
        }),
      });
      onMutated();
    } catch (err) {
      setActionError(
        formatMutationErrorText(
          err,
          t("projects.artifacts.revokeFailed", { defaultValue: "Could not revoke snapshot." }),
          t,
        ),
      );
    } finally {
      setRevokingArtifactId(null);
    }
  };

  return (
    <article
      data-testid={`project-row-${project.id}`}
      className="min-w-0 rounded-xl border border-border/75 bg-card/35 transition-colors hover:border-border [overflow-wrap:anywhere]"
    >
      <div className="space-y-1.5 px-4 py-3.5">
        <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <Folder aria-hidden className="size-4 shrink-0 text-muted-foreground" />
            <h2 className="min-w-0 break-words text-base font-semibold text-foreground [overflow-wrap:anywhere]">
              {project.name}
            </h2>
            {running > 0 ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-700 dark:text-emerald-300">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" aria-hidden />
                {t("projects.counts.running", { count: running })}
              </span>
            ) : null}
            {project.counts.needs_attention > 0 ? (
              <span className="inline-flex items-center rounded-full border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-700 dark:text-amber-300">
                {t("projects.counts.needsYou", { count: project.counts.needs_attention })}
              </span>
            ) : null}
            {project.archived ? (
              <span className="rounded-full border border-border/80 bg-muted/40 px-2 py-0.5 text-[10px] text-muted-foreground">
                {t("projects.archived")}
              </span>
            ) : null}
            {overviewIsStale ? (
              <span className="rounded-full border border-border/80 bg-muted/40 px-2 py-0.5 text-[10px] font-medium text-muted-foreground">
                {t("projects.stale.badge")}
              </span>
            ) : null}
          </div>
          <div className="flex shrink-0 items-center gap-2">
            {countsLabel ? (
              <span className="rounded-full border border-border/60 bg-muted/35 px-2.5 py-0.5 text-[11px] font-medium text-muted-foreground">
                {countsLabel}
              </span>
            ) : null}
            <button
              type="button"
              aria-expanded={expanded}
              aria-label={t("projects.manage.toggle", {
                name: project.name,
                defaultValue: "Manage {{name}}",
              })}
              onClick={onToggle}
              className="touch-target inline-flex min-h-11 items-center gap-1 rounded-md px-2 text-[11.5px] font-medium text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring/60 sm:min-h-7"
            >
              <span>{t("projects.manage.title")}</span>
              {expanded ? (
                <ChevronDown className="h-3.5 w-3.5" aria-hidden />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" aria-hidden />
              )}
            </button>
          </div>
        </div>
        {project.summary || project.purpose ? (
          <p className={cn("text-sm leading-relaxed text-muted-foreground [overflow-wrap:anywhere]",
            !expanded && "line-clamp-3")}>
            {project.summary || project.purpose}
          </p>
        ) : null}
      </div>

      {project.attention_items.length > 0 ? (
        <div className="space-y-2 px-4 pb-3.5">
          {project.attention_items.map((item) => {
            const canResolveQuestion = Boolean(
              item.kind === "question"
              && item.question_entry_id
              && typeof item.question_revision === "number"
              && transport
              && (detail?.mutations_enabled ?? true),
            );
            if (canResolveQuestion) {
              return (
                <WorkQuestionCard
                  key={item.id}
                  item={item}
                  transport={transport}
                  isStale={overviewIsStale}
                  mutationsEnabled={detail?.mutations_enabled ?? true}
                  testId={`attention-item-${item.id}`}
                  onResolved={(receipt) => {
                    setStatusNotice({
                      text: receipt.readiness_label,
                      saveOnly: !receipt.dispatched,
                    });
                    onMutated();
                  }}
                  onJumpToDecision={(decisionEntryId) => {
                    onEnsureExpanded();
                    setCorrectingDecisionId(decisionEntryId);
                  }}
                  onOpenChat={(sessionKey) => onOpenChat(sessionKey, `attention:${item.id}`)}
                  onRefresh={onRefresh}
                />
              );
            }
            if (item.kind === "approval" && item.approval_target?.approval_id && onApproveRuntimeApproval) {
              return (
                <RuntimeApprovalAttentionCard
                  key={`${item.id}:${item.approval_target.approval_id}`}
                  item={item}
                  target={item.approval_target}
                  isStale={overviewIsStale}
                  onApprove={onApproveRuntimeApproval}
                  onOpenChat={onOpenChat}
                />
              );
            }
            return (
              <AttentionRow
                key={item.id}
                item={item}
                isStale={overviewIsStale}
                onOpenChat={onOpenChat}
              />
            );
          })}
        </div>
      ) : null}

      {activeSessions.length > 0 ? (
        <div className="border-t border-border/50 px-4">
          <div className="divide-y divide-border/50">
            {activeSessions.map((row) => (
              <SessionAssignmentRow
                key={row.assignment_id}
                row={row}
                isStale={isStale}
                transport={transport}
                mutationsEnabled={mutationsEnabled}
                flaggedResults={flaggedByAssignmentId.get(row.assignment_id) ?? []}
                onStatusNotice={(notice) => setStatusNotice(notice)}
                onError={(message) => setActionError(message)}
                onMutated={onMutated}
                onOpenChat={onOpenChat}
                projectName={project.name}
                onRequestConfirm={expanded ? setConfirmation : undefined}
              />
            ))}
          </div>
        </div>
      ) : null}

      {expanded ? (
        <div className="space-y-4 border-t border-border/60 bg-muted/10 px-4 pb-4 pt-3.5">
          {project.purpose && project.purpose !== project.summary ? (
            <p className="break-words text-[12.5px] leading-relaxed text-muted-foreground [overflow-wrap:anywhere]">
              {project.purpose}
            </p>
          ) : null}
          {project.workspace_refs.length > 0 ? (
            <div className="flex flex-wrap gap-1.5">
              {project.workspace_refs.map((ref) => (
                <span
                  key={ref}
                  className="inline-flex max-w-full items-center gap-1.5 rounded-md border border-border/50 bg-muted/35 px-2 py-0.5 font-mono text-[11px] leading-normal text-muted-foreground break-all"
                >
                  <Folder className="h-3 w-3 shrink-0 opacity-70" aria-hidden />
                  <span>{ref}</span>
                </span>
              ))}
            </div>
          ) : null}
          {active.map(item => (
            <DispatchStatusBadge key={item.action_id} dispatch={item}
              transport={mutationsEnabled ? transport : null} isStale={isStale || detailLoading}
              onRefresh={onMutated} />
          ))}
          {proposals?.map(proposal => (
            <WorkProposalCard key={proposal.proposal_id} proposal={proposal}
              dispatchCapabilities={activeSessions.find(row =>
                row.assignment_id === proposal.destination_assignment_id)?.dispatch_capabilities
                ?? detail?.dispatch_capabilities}
              activeDispatches={active} transport={transport} mutationsEnabled={mutationsEnabled}
              isStale={isStale || detailLoading || isWorkProposalStale(proposal, proposalOverview)
                || isWorkProposalStale(proposal, project)}
              onOpenChat={onOpenChat} onDismiss={onDismissProposal}
              onRefresh={onMutated} />
          ))}

          {detailLoading ? (
            <div className="flex items-center gap-1.5 text-[12px] text-muted-foreground">
              <Loader2 className="h-3.5 w-3.5 animate-spin motion-reduce:animate-none" aria-hidden />
              <span>{t("projects.details.refreshing")}</span>
            </div>
          ) : null}
          {(detailStale || detailError) && (detail || !detailLoading) ? (
            <div
              role="status"
              data-testid={`project-detail-stale-${project.id}`}
              className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px] text-muted-foreground"
            >
              <p className="min-w-0 break-words">
                {t("projects.details.stale", { defaultValue: "These details may be out of date." })}
              </p>
              <button
                type="button"
                onClick={onRefreshDetail}
                disabled={detailLoading}
                className="touch-target inline-flex min-h-11 items-center rounded-md border border-border/80 px-3 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50 disabled:opacity-50"
              >
                {t("projects.actions.refresh", { defaultValue: "Refresh" })}
              </button>
            </div>
          ) : null}

          {statusNotice ? (
            <div
              role="status"
              data-testid={`project-status-${project.id}`}
              className="flex items-start gap-2 rounded-md border border-border/70 bg-muted/35 px-3 py-2 text-[12px]"
            >
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-foreground" aria-hidden />
              <div className="min-w-0 flex-1">
                <p className="font-medium text-foreground">{statusNotice.text}</p>
                {statusNotice.saveOnly ? (
                  <p className="text-[11px] text-muted-foreground">
                    {t("projects.question.saveOnlyNotice", {
                      defaultValue: "Saved only · nothing was auto-sent.",
                    })}
                  </p>
                ) : null}
              </div>
            </div>
          ) : null}

          {actionError ? (
            <div
              role="alert"
              data-testid={`project-action-error-${project.id}`}
              className="flex items-start gap-2 rounded-md border border-destructive/35 bg-destructive/5 px-3 py-2 text-[12px] text-destructive"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
              <span className="break-words [overflow-wrap:anywhere]">{actionError}</span>
            </div>
          ) : null}

          {mutationsEnabled ? (
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  aria-expanded={attachOpen}
                  disabled={isStale}
                  onClick={() => {
                    setAttachOpen((open) => !open);
                    setActionError(null);
                    setReuseDenied(null);
                  }}
                  className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-md border border-border/80 bg-background/70 px-2.5 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50 disabled:opacity-50 sm:min-h-8"
                >
                  <Link2 className="h-3.5 w-3.5" aria-hidden />
                  <span>{t("projects.assignments.linkChat", { defaultValue: "Link chat" })}</span>
                </button>
                {activeSessions.length > 0 ? (
                  <button
                    type="button"
                    aria-expanded={shareOpen}
                    disabled={isStale}
                    onClick={() => {
                      if (!shareTargetAssignmentId && activeSessions[0]) {
                        setShareTargetAssignmentId(activeSessions[0].assignment_id);
                      }
                      setShareOpen((open) => !open);
                      setActionError(null);
                    }}
                    className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-md border border-border/80 bg-background/70 px-2.5 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50 disabled:opacity-50 sm:min-h-8"
                  >
                    <FileText className="h-3.5 w-3.5" aria-hidden />
                    <span>{t("projects.artifacts.shareToggle", { defaultValue: "Share snapshot" })}</span>
                  </button>
                ) : null}
              </div>
              {transport && detail?.creation ? (
                <ProjectCreationControls project={detail.project} options={detail.creation}
                  transport={transport} onRefresh={onMutated} onOpenChat={onOpenChat}
                  stale={isStale || detailLoading} />
              ) : null}
            </div>
          ) : null}

          {attachOpen && mutationsEnabled ? (
            <form
              onSubmit={handleAttachSubmit}
              data-testid={`attach-assignment-form-${project.id}`}
              className="space-y-2.5 rounded-lg border border-border/80 bg-muted/20 p-3.5"
            >
              <div className="space-y-1">
                <label
                  htmlFor={`attach-role-${project.id}`}
                  className="block text-[12px] font-medium text-foreground"
                >
                  {t("projects.assignments.roleLabel", { defaultValue: "Role" })}
                </label>
                <input
                  id={`attach-role-${project.id}`}
                  type="text"
                  required
                  value={attachRole}
                  disabled={attaching}
                  onChange={(event) => setAttachRole(event.target.value)}
                  placeholder={t("projects.assignments.rolePlaceholder")}
                  className="min-h-11 w-full rounded-md border border-border bg-background px-3 text-[13px] text-foreground"
                />
              </div>
              <div className="space-y-1">
                <label
                  htmlFor={`attach-session-${project.id}`}
                  className="block text-[12px] font-medium text-foreground"
                >
                  {t("projects.assignments.sessionKeyLabel", { defaultValue: "Chat session key" })}
                </label>
                {availableSessions.length > 0 ? (
                  <select
                    aria-label={t("projects.assignments.pickExistingChat", {
                      defaultValue: "Choose existing chat",
                    })}
                    value={availableSessions.some((s) => s.key === attachSessionKey) ? attachSessionKey : ""}
                    onChange={(event) => {
                      if (event.target.value) setAttachSessionKey(event.target.value);
                    }}
                    className="mb-1.5 min-h-11 w-full rounded-md border border-border bg-background px-3 text-[13px] text-foreground"
                  >
                    <option value="">
                      {t("projects.assignments.pickChatOption", {
                        defaultValue: "Select an existing chat or type key below…",
                      })}
                    </option>
                    {availableSessions.map((session) => (
                      <option key={session.key} value={session.key}>
                        {session.title || session.preview || session.key}
                      </option>
                    ))}
                  </select>
                ) : null}
                <input
                  id={`attach-session-${project.id}`}
                  type="text"
                  required
                  value={attachSessionKey}
                  disabled={attaching}
                  onChange={(event) => {
                    setAttachSessionKey(event.target.value);
                    setReuseDenied(null);
                  }}
                  placeholder={t("projects.assignments.sessionPlaceholder")}
                  className="min-h-11 w-full rounded-md border border-border bg-background px-3 font-mono text-[12px] text-foreground"
                />
              </div>

              {reuseDenied ? (
                <div
                  role="alert"
                  data-testid={`reuse-denied-${project.id}`}
                  className="space-y-2 rounded-md border border-destructive/35 bg-destructive/5 px-3 py-2.5 text-[12px]"
                >
                  <p className="font-medium text-destructive">
                    {t("projects.assignments.reuseDeniedTitle", {
                      defaultValue: "This chat cannot be linked ({{reason}})",
                      reason: formatProjectReason(reuseDenied.details.reason_code, t),
                    })}
                  </p>
                  <p className="text-foreground">{reuseDenied.detail}</p>
                  {reuseDenied.details.requires_fresh_session ? (
                    <div className="flex flex-wrap items-center gap-2 pt-0.5">
                      <button
                        type="button"
                        onClick={() => onStartNewChat?.(project)}
                        className="touch-target inline-flex min-h-11 items-center rounded-md bg-primary px-3 text-[12px] font-medium text-primary-foreground hover:bg-primary/90"
                      >
                        {t("projects.assignments.startNewChat", { defaultValue: "Start a new chat" })}
                      </button>
                    </div>
                  ) : null}
                </div>
              ) : null}

              <div className="flex flex-wrap justify-end gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setAttachOpen(false);
                    setReuseDenied(null);
                  }}
                  className="touch-target inline-flex min-h-11 items-center rounded-md px-3 text-[12px] text-muted-foreground hover:bg-accent/40 hover:text-foreground"
                >
                  {t("common.cancel", { defaultValue: "Cancel" })}
                </button>
                <button
                  type="submit"
                  disabled={attaching || !attachRole.trim() || !attachSessionKey.trim() || isStale}
                  className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-md bg-primary px-3.5 text-[12px] font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-50"
                >
                  {attaching ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden /> : null}
                  <span>{t("projects.assignments.attachSubmit", { defaultValue: "Link chat" })}</span>
                </button>
              </div>
            </form>
          ) : null}

          {shareOpen && mutationsEnabled && activeSessions.length > 0 ? (
            <form
              onSubmit={handleShareSubmit}
              data-testid={`share-artifact-form-${project.id}`}
              className="space-y-2.5 rounded-lg border border-border/80 bg-muted/20 p-3.5"
            >
              <div className="grid gap-2.5 sm:grid-cols-2">
                <div className="space-y-1">
                  <label
                    htmlFor={`share-target-${project.id}`}
                    className="block text-[12px] font-medium text-foreground"
                  >
                    {t("projects.artifacts.targetLabel", { defaultValue: "Recipient session" })}
                  </label>
                  <select
                    id={`share-target-${project.id}`}
                    value={shareTargetAssignmentId || activeSessions[0]?.assignment_id || ""}
                    onChange={(event) => setShareTargetAssignmentId(event.target.value)}
                    className="min-h-11 w-full rounded-md border border-border bg-background px-3 text-[13px] text-foreground"
                  >
                    {activeSessions.map((session) => (
                      <option key={session.assignment_id} value={session.assignment_id}>
                        {session.title || session.role} ({session.role})
                      </option>
                    ))}
                  </select>
                </div>
                <div className="space-y-1">
                  <label
                    htmlFor={`share-source-session-${project.id}`}
                    className="block text-[12px] font-medium text-foreground"
                  >
                    {t("projects.artifacts.sourceSessionLabel", { defaultValue: "Source session key" })}
                  </label>
                  <input
                    id={`share-source-session-${project.id}`}
                    type="text"
                    required
                    value={shareSourceSessionKey}
                    onChange={(event) => setShareSourceSessionKey(event.target.value)}
                    placeholder={t("projects.artifacts.sessionPlaceholder")}
                    className="min-h-11 w-full rounded-md border border-border bg-background px-3 font-mono text-[12px] text-foreground"
                  />
                </div>
              </div>
              <div className="grid gap-2.5 sm:grid-cols-2">
                <div className="space-y-1">
                  <label
                    htmlFor={`share-path-${project.id}`}
                    className="block text-[12px] font-medium text-foreground"
                  >
                    {t("projects.artifacts.sourcePathLabel", { defaultValue: "Source file path" })}
                  </label>
                  <input
                    id={`share-path-${project.id}`}
                    type="text"
                    required
                    value={shareSourcePath}
                    onChange={(event) => setShareSourcePath(event.target.value)}
                    placeholder={t("projects.artifacts.pathPlaceholder")}
                    className="min-h-11 w-full rounded-md border border-border bg-background px-3 font-mono text-[12px] text-foreground"
                  />
                </div>
                <div className="space-y-1">
                  <label
                    htmlFor={`share-label-${project.id}`}
                    className="block text-[12px] font-medium text-foreground"
                  >
                    {t("projects.artifacts.labelInput", { defaultValue: "Label (optional)" })}
                  </label>
                  <input
                    id={`share-label-${project.id}`}
                    type="text"
                    value={shareLabel}
                    onChange={(event) => setShareLabel(event.target.value)}
                    placeholder={t("projects.artifacts.labelPlaceholder")}
                    className="min-h-11 w-full rounded-md border border-border bg-background px-3 text-[13px] text-foreground"
                  />
                </div>
              </div>
              <div className="flex flex-wrap justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShareOpen(false)}
                  className="touch-target inline-flex min-h-11 items-center rounded-md px-3 text-[12px] text-muted-foreground hover:bg-accent/40 hover:text-foreground"
                >
                  {t("common.cancel", { defaultValue: "Cancel" })}
                </button>
                <button
                  type="submit"
                  disabled={
                    sharingArtifact
                    || !shareSourceSessionKey.trim()
                    || !shareSourcePath.trim()
                    || isStale
                  }
                  className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-md bg-primary px-3.5 text-[12px] font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-50"
                >
                  {sharingArtifact ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden /> : null}
                  <span>{t("projects.artifacts.shareSubmit", { defaultValue: "Share snapshot" })}</span>
                </button>
              </div>
            </form>
          ) : null}

          {flaggedResults.length > 0 ? (
            <div data-testid={`flagged-results-${project.id}`} className="space-y-2 border-t border-border/50 pt-3">
              <h3 className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                {t("projects.flaggedResults.heading", { defaultValue: "Results needing review" })}
              </h3>
              <div className="space-y-2">
                {flaggedResults.map((result) => (
                  <div
                    key={result.entry_id}
                    data-testid={`flagged-result-${result.entry_id}`}
                    className="flex items-start gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[12px]"
                  >
                    <Eye className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden />
                    <div className="min-w-0 flex-1 space-y-0.5">
                      <p className="font-medium text-foreground">
                        {t("projects.flaggedResults.revisions", { summary: result.summary, used: result.used_revision, current: result.current_revision })}
                      </p>
                      <p className="text-[11px] text-muted-foreground">
                        {result.stale_reason} ({result.superseded_subject})
                      </p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : null}

          {decisions.length > 0 ? (
            <div data-testid={`project-decisions-${project.id}`} className="space-y-2 border-t border-border/50 pt-3">
              <h3 className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                {t("projects.decisions.heading", { defaultValue: "Decisions" })}
              </h3>
              <div className="divide-y divide-border/50 rounded-md border border-border/70">
                {decisions.map((decision) => (
                  <DecisionRow
                    key={decision.entry_id}
                    projectId={project.id}
                    decision={decision}
                    transport={transport}
                    mutationsEnabled={mutationsEnabled}
                    isStale={isStale}
                    editing={correctingDecisionId === decision.entry_id}
                    onStartEdit={() => setCorrectingDecisionId(decision.entry_id)}
                    onCancelEdit={() => setCorrectingDecisionId(null)}
                    onCorrected={(response) => {
                      setCorrectingDecisionId(null);
                      setStatusNotice({
                        text: response.readiness_label,
                        saveOnly: !response.dispatched,
                      });
                      onMutated();
                    }}
                  />
                ))}
              </div>
            </div>
          ) : null}

          {sharedArtifacts.length > 0 ? (
            <div data-testid={`shared-artifacts-${project.id}`} className="space-y-2 border-t border-border/50 pt-3">
              <h3 className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                {t("projects.artifacts.heading", { defaultValue: "Shared snapshots" })}
              </h3>
              <div className="divide-y divide-border/50 rounded-md border border-border/70">
                {sharedArtifacts.map((artifact) => (
                  <div
                    key={artifact.id}
                    data-testid={`shared-artifact-${artifact.id}`}
                    className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-[12px]"
                  >
                    <div className="min-w-0 flex-1 space-y-0.5">
                      <p className="font-medium text-foreground">
                        {artifact.label}{" "}
                        <span className="text-[11px] font-normal text-muted-foreground">
                          ({formatByteSize(artifact.byte_size)} · {artifact.media_type} · {t(`projects.artifacts.status.${artifact.status}`)})
                        </span>
                      </p>
                      <p className="text-[11px] text-muted-foreground">
                        {t("projects.artifacts.recipient", {
                          defaultValue: "Recipient: {{assignment}}",
                          assignment: artifact.target_assignment_id,
                        })}
                      </p>
                    </div>
                    {mutationsEnabled && artifact.status === "active" ? (
                      <button
                        type="button"
                        disabled={isStale || revokingArtifactId === artifact.id}
                        onClick={() => setConfirmation({
                          projectId: project.id,
                          target: { kind: "artifact", id: artifact.id, version: artifactVersion(artifact) },
                          title: t("projects.confirm.revokeTitle"),
                          description: t("projects.confirm.revokeDescription", { label: artifact.label }),
                          confirmLabel: t("projects.artifacts.revokeAction"),
                          keepLabel: t("projects.confirm.keepSnapshot"),
                          destructive: true,
                          onConfirm: () => void handleRevokeArtifact(artifact),
                        })}
                        className="touch-target inline-flex min-h-11 items-center rounded-md border border-border/80 bg-background px-3 text-[12px] font-medium text-foreground hover:bg-accent/50 disabled:opacity-50"
                      >
                        {revokingArtifactId === artifact.id ? (
                          <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden />
                        ) : null}
                        {t("projects.artifacts.revokeAction", { defaultValue: "Revoke" })}
                      </button>
                    ) : null}
                  </div>
                ))}
              </div>
            </div>
          ) : null}

          {historicalAssignments.length > 0 ? (
            <details className="border-t border-border/50 pt-3">
              <summary className="cursor-pointer text-[12px] font-medium text-muted-foreground hover:text-foreground">
                {t("projects.counts.pastSessions", { count: historicalAssignments.length })}
              </summary>
              <div className="mt-2 divide-y divide-border/50">
                {historicalAssignments.map((row) => (
                  <SessionAssignmentRow
                    key={row.assignment_id}
                    row={row}
                    isStale={isStale}
                    transport={null}
                    mutationsEnabled={false}
                    flaggedResults={flaggedByAssignmentId.get(row.assignment_id) ?? []}
                    onOpenChat={onOpenChat}
                  />
                ))}
              </div>
            </details>
          ) : null}

          {mutationsEnabled && transport ? (
            <section
              aria-label={t("projects.manage.title")}
              className="flex min-w-0 flex-wrap items-center justify-between gap-2 border-t border-border/50 pt-3"
            >
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                {t("projects.manage.title")}
              </h3>
              <div className="flex flex-wrap items-center gap-2">
                {!getMobileRuntime() && clientCtx ? (
                  <button
                    type="button"
                    disabled={exporting || isStale}
                    onClick={() => void handleExport()}
                    className="touch-target inline-flex min-h-11 items-center rounded-md border border-border/70 bg-background/60 px-2.5 text-[12px] font-medium text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground disabled:opacity-50 sm:min-h-8"
                  >
                    {t("projects.manage.export")}
                  </button>
                ) : null}
                <button
                  type="button"
                  disabled={purging || isStale || detailLoading}
                  className="touch-target inline-flex min-h-11 items-center rounded-md border border-destructive/35 px-2.5 text-[12px] font-medium text-destructive transition-colors hover:bg-destructive/10 disabled:opacity-50 sm:min-h-8"
                  onClick={() => setConfirmation({
                    projectId: project.id,
                    target: { kind: "project", id: project.id, revision: project.revision, name: project.name },
                    title: t("projects.manage.deleteTitle"), description: t("projects.manage.deleteDescription"),
                    confirmLabel: t("projects.manage.deleteConfirm"), keepLabel: t("projects.manage.keep"),
                    destructive: true, requiredName: project.name, onConfirm: () => void handlePurge(),
                  })}
                >
                  {t("projects.manage.delete")}
                </button>
              </div>
            </section>
          ) : null}
        </div>
      ) : null}
      {confirmation ? (
        <ProjectActionConfirm
          open
          title={confirmation.title}
          description={confirmation.description}
          confirmLabel={confirmation.confirmLabel}
          keepLabel={confirmation.keepLabel}
          destructive={confirmation.destructive}
          requiredName={confirmation.requiredName}
          changed={confirmationChanged}
          disabled={!transport || !mutationsEnabled}
          busy={revokingArtifactId !== null || purging}
          onCancel={() => setConfirmation(null)}
          onConfirm={() => {
            if (confirmationChanged || !transport || !mutationsEnabled) return;
            setConfirmation(null);
            confirmation.onConfirm();
          }}
        />
      ) : null}
    </article>
  );
}

function DecisionRow({
  projectId,
  decision,
  transport,
  mutationsEnabled,
  isStale,
  editing,
  onStartEdit,
  onCancelEdit,
  onCorrected,
}: {
  projectId: string;
  decision: ProjectDecisionPayload;
  transport: WebUIMutationTransport | null;
  mutationsEnabled: boolean;
  isStale: boolean;
  editing: boolean;
  onStartEdit: () => void;
  onCancelEdit: () => void;
  onCorrected: (response: { readiness_label: string; dispatched: boolean }) => void;
}) {
  const { t } = useTranslation();
  const getOpId = useStableOperationId();
  const [newValue, setNewValue] = useState(decision.value);
  const [reason, setReason] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (editing) {
      setNewValue(decision.value);
      setReason("");
      setError(null);
    }
  }, [decision.value, editing]);

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!transport || !mutationsEnabled || isStale) return;
    const trimmedValue = newValue.trim();
    if (!trimmedValue) return;
    const trimmedReason = reason.trim();
    const payload = {
      project_id: projectId,
      decision_entry_id: decision.entry_id,
      expected_revision: decision.revision,
      new_value: trimmedValue,
      ...(trimmedReason ? { reason: trimmedReason } : {}),
    };
    const operationId = getOpId("projects.decision.correct", payload);
    setSubmitting(true);
    setError(null);
    try {
      const response = await correctProjectDecision(transport, {
        operation_id: operationId,
        ...payload,
      });
      onCorrected(response);
    } catch (err) {
      setError(
        formatMutationErrorText(
          err,
          t("projects.decisions.correctFailed", { defaultValue: "Could not update decision." }),
          t,
        ),
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div data-testid={`decision-row-${decision.entry_id}`} className="px-3 py-2.5 text-[12px]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0 flex-1 space-y-0.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-medium text-foreground">{decision.subject}</span>
            <span className="rounded border border-border/80 bg-muted/40 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-foreground">
              {decision.value}
            </span>
            <span className="text-[11px] text-muted-foreground">{t("projects.decisions.revision", { revision: decision.revision })}</span>
          </div>
          {decision.reason ? (
            <p className="text-[11px] text-muted-foreground">{decision.reason}</p>
          ) : null}
        </div>
        {mutationsEnabled && !editing ? (
          <button
            type="button"
            disabled={isStale}
            data-testid={`correct-decision-btn-${decision.entry_id}`}
            onClick={onStartEdit}
            className="touch-target inline-flex min-h-11 items-center rounded-md border border-border/80 bg-background px-3 text-[12px] font-medium text-foreground hover:bg-accent/50 disabled:opacity-50"
          >
            {t("projects.decisions.correctAction", { defaultValue: "Correct decision" })}
          </button>
        ) : null}
      </div>

      {editing && mutationsEnabled ? (
        <form
          onSubmit={handleSubmit}
          data-testid={`correct-decision-form-${decision.entry_id}`}
          className="mt-2.5 space-y-2 border-t border-border/50 pt-2.5"
        >
          <div className="flex flex-col gap-2 sm:flex-row">
            <label className="sr-only" htmlFor={`decision-value-${decision.entry_id}`}>
              {t("projects.decisions.newValueLabel", { defaultValue: "New value" })}
            </label>
            <input
              id={`decision-value-${decision.entry_id}`}
              type="text"
              required
              value={newValue}
              disabled={submitting}
              onChange={(event) => setNewValue(event.target.value)}
              placeholder={t("projects.decisions.newValuePlaceholder", { defaultValue: "New decision value" })}
              className="min-h-11 min-w-0 flex-1 rounded-md border border-border bg-background px-3 text-[13px] text-foreground"
            />
            <label className="sr-only" htmlFor={`decision-reason-${decision.entry_id}`}>
              {t("projects.decisions.reasonLabel", { defaultValue: "Reason" })}
            </label>
            <input
              id={`decision-reason-${decision.entry_id}`}
              type="text"
              value={reason}
              disabled={submitting}
              onChange={(event) => setReason(event.target.value)}
              placeholder={t("projects.decisions.reasonPlaceholder", {
                defaultValue: "Reason for correction",
              })}
              className="min-h-11 min-w-0 flex-1 rounded-md border border-border bg-background px-3 text-[13px] text-foreground"
            />
          </div>
          {error ? (
            <p role="alert" className="text-[12px] text-destructive">
              {error}
            </p>
          ) : null}
          <div className="flex flex-wrap justify-end gap-2">
            <button
              type="button"
              disabled={submitting}
              onClick={onCancelEdit}
              className="touch-target inline-flex min-h-11 items-center rounded-md px-3 text-[12px] text-muted-foreground hover:bg-accent/40 hover:text-foreground"
            >
              {t("common.cancel", { defaultValue: "Cancel" })}
            </button>
            <button
              type="submit"
              disabled={submitting || !newValue.trim() || isStale}
              className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-md bg-primary px-3.5 text-[12px] font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-50"
            >
              {submitting ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden /> : null}
              <span>{t("projects.decisions.saveCorrection", { defaultValue: "Save correction" })}</span>
            </button>
          </div>
        </form>
      ) : null}
    </div>
  );
}

function RuntimeApprovalAttentionCard({
  item,
  target,
  isStale,
  onApprove,
  onOpenChat,
}: {
  item: AttentionItemPayload;
  target: ApprovalTargetPayload;
  isStale: boolean;
  onApprove: NonNullable<ProjectsViewProps["onApproveRuntimeApproval"]>;
  onOpenChat: ProjectsViewProps["onOpenChat"];
}) {
  const { t } = useTranslation();
  const [errorKey, setErrorKey] = useState<
    "sendFailed" | "missingControlChat" | "noLongerPending" | null
  >(null);
  const [resetSignal, setResetSignal] = useState(0);
  const mountedRef = useRef(false);
  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  const submit = async (decision: ApprovalDecisionPayload["decision"]) => {
    setErrorKey(null);
    try {
      await onApprove(target, decision);
    } catch (error) {
      // A forced overview refresh may have removed this item during the send.
      if (!mountedRef.current) return;
      const controlChatId = target.control_session_key.replace(/^websocket:/, "");
      const failure = error !== null && typeof error === "object" ? error : null;
      const status = failure && "status" in failure ? failure.status : undefined;
      const message = failure && "message" in failure ? failure.message : undefined;
      const outcome = failure && "outcome" in failure ? failure.outcome : undefined;
      const stale = status === 409 || [message, outcome].some(
        (value) => typeof value === "string"
          && /approval_stale|invalid_approval_decision/.test(value),
      );
      setErrorKey(!controlChatId ? "missingControlChat" : stale ? "noLongerPending" : "sendFailed");
      setResetSignal((current) => current + 1);
    }
  };

  return (
    <div
      data-testid={`attention-item-${item.id}`}
      className="min-w-0 space-y-2 [&_button]:h-auto [&_button]:min-h-11 [&_button]:max-w-full [&_button]:whitespace-normal"
    >
      <ApprovalRequestCard
        summary={target.summary}
        command={target.command}
        approvalId={target.approval_id}
        contextLabel={`${item.project_name} · ${item.title || target.session_key}`}
        busy={isStale}
        resetSignal={resetSignal}
        saveExclusionCommand={target.save_exclusion_command ?? undefined}
        onApprove={() => void submit("approve")}
        onApproveAndSave={target.save_exclusion_command ? () => void submit("approve_and_save") : undefined}
        onCancel={() => void submit("deny")}
      />
      {errorKey ? (
        <p
          role="alert"
          data-testid={`attention-approval-error-${item.id}`}
          className="text-xs text-destructive [overflow-wrap:anywhere]"
        >
          {t(`projects.approval.${errorKey}`)}
        </p>
      ) : null}
      {item.session_key ? (
        <div className="flex justify-end">
          <button
            type="button"
            data-focus-id={`attention:${item.id}`}
            onClick={() => onOpenChat(item.session_key!, `attention:${item.id}`)}
            className="touch-target inline-flex min-h-11 items-center rounded-md border border-border/80 bg-background px-3 text-[12px] font-medium text-foreground hover:bg-accent/50"
          >
            {t("projects.actions.openChat")}
          </button>
        </div>
      ) : null}
    </div>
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
  const { t } = useTranslation();
  const kindLabel = formatAttentionKindLabel(item.kind, t);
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
      className="flex flex-col items-start gap-2 rounded-lg border border-border/80 bg-muted/25 px-3 py-2.5 sm:flex-row sm:justify-between"
    >
      <div className="flex min-w-0 flex-1 items-start gap-2">
        <Icon className="mt-0.5 h-4 w-4 shrink-0 text-foreground" aria-hidden />
        <div className="min-w-0 flex-1 space-y-0.5">
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-medium text-foreground">
            <span>{t("projects.attention.needsKind", { kind: kindLabel })}</span>
            {item.title ? (
              <span className="text-muted-foreground">· {item.title}</span>
            ) : null}
            {isStale ? (
              <span className="rounded border border-border/80 px-1 text-[10px] text-muted-foreground">
                {t("projects.stale.badge")}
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
          {t("projects.actions.openChat")}
        </button>
      ) : null}
    </div>
  );
}

function SessionAssignmentRow({
  row,
  isStale,
  transport = null,
  mutationsEnabled = false,
  flaggedResults = [],
  onStatusNotice,
  onError,
  onMutated,
  onOpenChat,
  projectName,
  onRequestConfirm,
}: {
  projectName?: string;
  onRequestConfirm?: (action: PendingProjectAction) => void;
  row: SessionAssignmentRowPayload;
  isStale: boolean;
  transport?: WebUIMutationTransport | null;
  mutationsEnabled?: boolean;
  flaggedResults?: FlaggedResultPayload[];
  onStatusNotice?: (notice: { text: string; saveOnly?: boolean }) => void;
  onError?: (message: string | null) => void;
  onMutated?: () => void;
  onOpenChat: (sessionKey: string, focusId?: string) => void;
}) {
  const { t, i18n } = useTranslation();
  const getOpId = useStableOperationId();
  const [busyAction, setBusyAction] = useState<"reconnect" | "end" | null>(null);

  const direction = formatActivityDirection(row.live_activity, t);
  const resultText = formatSettlementResult(row.progress, t);
  const longReport = resultText.length > 180 || resultText.split("\n").length > 3;
  const resultTime = formatObservedTimestamp(row.progress.last_result_at, i18n.language);
  const modelMeta = formatModelMetadata(row.model_preset, row.model_locality, t);
  const focusId = `session:${row.assignment_id}`;
  const isRunning =
    row.live_activity.state === "running"
    || row.live_activity.state === "waiting_approval"
    || row.live_activity.state === "stopping";
  const canReconnect = Boolean(
    mutationsEnabled
    && transport
    && row.can_reconnect === true
    && row.current_live_origin,
  );
  const expectedRevision = row.assignment_revision ?? 1;

  const handleReconnect = async () => {
    if (!transport || !canReconnect || !row.current_live_origin || isStale) return;
    const payload = {
      project_id: row.project_id,
      assignment_id: row.assignment_id,
      expected_revision: expectedRevision,
      new_origin: row.current_live_origin,
    };
    const operationId = getOpId("projects.assignment.reconnect", payload);
    setBusyAction("reconnect");
    onError?.(null);
    try {
      await reconnectProjectAssignment(transport, { operation_id: operationId, ...payload });
      onStatusNotice?.({
        text: t("projects.assignments.reconnected", {
          defaultValue: "Reconnected {{role}} to the reset chat.",
          role: row.role,
        }),
      });
      onMutated?.();
    } catch (err) {
      onError?.(
        formatMutationErrorText(
          err,
          t("projects.assignments.reconnectFailed", {
            defaultValue: "Could not reconnect chat.",
          }),
          t,
        ),
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleEndLink = async (revision: number) => {
    if (!transport || !mutationsEnabled || isStale) return;
    const payload = {
      project_id: row.project_id,
      assignment_id: row.assignment_id,
      expected_revision: revision,
    };
    const operationId = getOpId("projects.assignment.end", payload);
    setBusyAction("end");
    onError?.(null);
    try {
      await endProjectAssignment(transport, { operation_id: operationId, ...payload });
      onStatusNotice?.({
        text: t("projects.assignments.ended", {
          defaultValue: "Ended link for {{role}}.",
          role: row.role,
        }),
      });
      onMutated?.();
    } catch (err) {
      onError?.(
        formatMutationErrorText(
          err,
          t("projects.assignments.endFailed", { defaultValue: "Could not end link." }),
          t,
        ),
      );
    } finally {
      setBusyAction(null);
    }
  };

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
              {row.origin_status === "origin_reset" || row.can_reconnect === true
                ? t("projects.assignments.originReset", { defaultValue: "Chat reset (/new)" })
                : t("projects.assignments.startedFrom", { status: t(`projects.assignments.originStatus.${row.origin_status}`) })}
            </span>
          ) : null}
          {flaggedResults.length > 0 ? (
            <span
              data-testid={`session-needs-review-badge-${row.assignment_id}`}
              className="rounded border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 text-[10px] font-medium text-foreground"
            >
              {t("projects.flaggedResults.badge", { defaultValue: "Needs review" })}
            </span>
          ) : null}
          {isStale ? (
            <span className="rounded border border-border/80 px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground">
              {t("projects.stale.badge")}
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

        <div className="space-y-1.5 text-[13px] leading-relaxed text-muted-foreground [overflow-wrap:anywhere]">
          {row.progress.next_action && (
            <p className="border-l-2 border-primary/40 pl-2.5 text-foreground">
              {t("projects.result.next", { action: row.progress.next_action })}
            </p>
          )}
          {longReport ? (
            <details>
              <summary className="cursor-pointer py-1 font-medium hover:text-foreground">
                {row.progress.settlement_status !== "covered" && (
                  <span>{formatSettlementResult({ ...row.progress, last_result_summary: null }, t)} · </span>
                )}
                {t("board.fullReport", "Full report")}{resultTime && ` · ${resultTime}`}
              </summary>
              <p className="whitespace-pre-wrap py-1">{resultText}</p>
            </details>
          ) : (
            <p><span>{resultText}</span>{resultTime && <span className="text-xs"> · {resultTime}</span>}</p>
          )}
          {row.progress.evidence_status === "unavailable" && (
            <p>{t("projects.result.evidenceUnavailable")}</p>
          )}
        </div>

        {/* Fact 3: Attention / External wait (explicitly separated) */}
        {row.attention.external_wait ? (
          <p
            data-testid={`external-wait-${row.assignment_id}`}
            className="flex items-start gap-1.5 text-[12px] text-muted-foreground"
          >
            <Clock className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
            <span className="break-words [overflow-wrap:anywhere]">
              <span className="font-medium text-foreground/80">{t("projects.attention.externalWaitLabel")}</span>{" "}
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
              <span className="font-medium">{t("projects.attention.needsKind", { kind: formatAttentionKindLabel("question", t) })}:</span>{" "}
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
              <span className="font-medium">{t("projects.attention.needsKind", { kind: formatAttentionKindLabel("approval", t) })}:</span>{" "}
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
              <span className="font-medium">{t("projects.attention.needsKind", { kind: formatAttentionKindLabel("review", t) })}:</span>{" "}
              {row.attention.needs_review_reason}
            </span>
          </p>
        ) : null}
      </div>

      <div className="flex shrink-0 flex-wrap items-center gap-1.5">
        {canReconnect ? (
          <button
            type="button"
            disabled={isStale || busyAction !== null}
            onClick={() => void handleReconnect()}
            className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-md bg-primary px-3 text-[12px] font-medium text-primary-foreground transition-colors hover:bg-primary/90 disabled:opacity-50"
          >
            {busyAction === "reconnect" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
            ) : (
              <RotateCcw className="h-3.5 w-3.5" aria-hidden />
            )}
            <span>
              {t("projects.assignments.reconnectAction", { defaultValue: "Reconnect this chat" })}
            </span>
          </button>
        ) : null}
        {mutationsEnabled && transport && onRequestConfirm ? (
          <button
            type="button"
            disabled={isStale || busyAction !== null}
            onClick={() => {
              const revision = expectedRevision;
              onRequestConfirm({
                projectId: row.project_id,
                target: { kind: "assignment", id: row.assignment_id, revision },
                title: t("projects.confirm.endTitle"),
                description: t("projects.confirm.endDescription", {
                  project: projectName,
                  role: row.role,
                }),
                confirmLabel: t("projects.assignments.endLink"),
                keepLabel: t("projects.confirm.keepLink"),
                destructive: true,
                onConfirm: () => void handleEndLink(revision),
              });
            }}
            className="touch-target inline-flex min-h-11 items-center gap-1 rounded-md border border-border/80 bg-background px-3 text-[12px] font-medium text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground disabled:opacity-50"
          >
            {busyAction === "end" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
            ) : (
              <Unlink2 className="h-3.5 w-3.5" aria-hidden />
            )}
            <span>{t("projects.assignments.endLink", { defaultValue: "End link" })}</span>
          </button>
        ) : null}
        <button
          type="button"
          data-focus-id={focusId}
          onClick={() => onOpenChat(row.session_key, focusId)}
          className="touch-target inline-flex min-h-11 shrink-0 items-center justify-center rounded-md border border-border/80 bg-background px-3 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/60 sm:min-h-8"
        >
          {t("projects.actions.openChat")}
        </button>
      </div>
    </div>
  );
}
