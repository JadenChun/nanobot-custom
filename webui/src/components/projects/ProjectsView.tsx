import { BoardTabs, panelProps, useBoardTabs } from "@/components/board/BoardTabs";
import { BoardSections } from "@/components/board/Board";
import type { TFunction } from "i18next";
import { formatProjectReason } from "./project-reasons";
import { isWorkProposalStale } from "@/lib/workProposals";
import { NewSessionButton, ProjectCreationControls } from "./ProjectCreationControls";
import { WorkProposalCard } from "./WorkProposalCard";
import type { WorkProposalPayload } from "@/lib/projects-types";
import { collectDispatches, dispatchStatusLabel, DispatchStatusBadge } from "@/components/projects/DispatchStatusBadge";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Folder,
  Loader2,
  Menu,
  MoreHorizontal,
  Plus,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import {
  DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuRadioGroup,
  DropdownMenuRadioItem, DropdownMenuSeparator, DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { ApprovalRequestCard } from "@/components/thread/ApprovalRequestCard";
import { isProjectDetailStale, type ProjectsStaleReason } from "@/hooks/useProjectsOverview";
import {
  archiveProjectAssignment,
  attachProjectAssignment,
  createProject,
  createProjectOperationId,
  downloadProjectExport,
  purgeProject,
  parseProjectMutationError,
  reconnectProjectAssignment,
  revokeProjectArtifact,
  ApiError,
  type WebUIMutationTransport,
} from "@/lib/api";
import type {
  ApprovalTargetPayload,
  AttentionItemPayload,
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
import { ProjectActionConfirm } from "./ProjectActionConfirm";
import {
  collectProjectSessions,
  runningCount,
  formatAttentionKindLabel,
  formatModelMetadata,
  formatSettlementResult,
} from "./project-format";
import {
  hasOpenRun, pendingDeliveries, sessionState, sessionStateLabel, sessionTitle, settledAt, shortStamp, sortRows, stateStyle,
} from "./session-status";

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
  const { tab, setSelected } = useBoardTabs(scrollContainerRef, board, showProjects);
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

  // The Board refreshes automatically. Keep a manual retry when data is unavailable.
  const controls = board && !isStale && !props.error && !props.unavailable ? null : (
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
          "flex shrink-0 items-center justify-between gap-2 px-3 py-2 sm:px-6",
          tab ? "pb-0" : "border-b border-border/70",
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
          {!board && onBack ? (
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
      {tab && (
        <BoardTabs tab={tab} showProjects={showProjects} onChange={(next) => {
          if (next === tab) return;
          if (scrollContainerRef.current) scrollContainerRef.current.scrollTop = 0;
          setSelected(next);
        }} />
      )}

      <div
        ref={scrollContainerRef}
        data-testid="projects-scroll-container"
        onScroll={(event) => {
          onScrollPositionChange?.(event.currentTarget.scrollTop);
        }}
        className="min-h-0 flex-1 overflow-y-auto overscroll-contain [container-type:inline-size]"
      >
        <div className={cn("mx-auto w-full",
          tab ? "max-w-[760px] px-3 py-3 sm:px-6" : "px-4 py-5 sm:px-6 sm:py-7",
          !tab && (board && showProjects
            ? "grid max-w-[1280px] grid-cols-[minmax(0,1fr)_minmax(20rem,30%)] items-start gap-6"
            : "max-w-[960px]"),
        )}>
          {showProjects && (
            <div className="min-w-0" {...panelProps(tab, "projects")}>
              <ProjectsSection {...props} tabbed={Boolean(tab)} controls={board ? controls : null} />
              {!props.accessRevoked && props.overview && <OtherChats {...props} />}
            </div>
          )}
          {board && <BoardSections active={active} tab={tab} sideColumn={showProjects} />}
        </div>
      </div>
    </section>
  );
}

function OtherChats({ overview, transport, isStale, mutationsEnabled, onOpenChat, onRefresh }: ProjectsViewProps) {
  const { t } = useTranslation();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const getOpId = useStableOperationId();
  const rows = sortRows(overview?.other_chats ?? []);
  const archived = overview?.archived_other_chats ?? [];
  if (!rows.length && !archived.length) return null;
  async function archive(row: SessionAssignmentRowPayload, value: boolean) {
    if (!transport || busy || isStale) return;
    setBusy(true);
    setError("");
    const payload = { project_id: null, assignment_id: row.assignment_id, archived: value,
      expected_revision: row.assignment_revision ?? 1 };
    try {
      await archiveProjectAssignment(transport, {
        ...payload, operation_id: getOpId("projects.assignment.archive", payload),
      });
    } catch (e) {
      setError(formatMutationErrorText(e, t(value ? "projects.assignments.archiveFailed" : "projects.assignments.restoreFailed"), t));
    } finally { setBusy(false); onRefresh(); }
  }
  const entry = (row: SessionAssignmentRowPayload, hidden: boolean) => (
    <SessionAssignmentRow key={row.assignment_id} row={row} detailed isStale={isStale}
      transport={transport} mutationsEnabled={mutationsEnabled} onOpenChat={onOpenChat}
      archiving={busy} onMutated={onRefresh}
      onArchive={hidden ? undefined : () => void archive(row, true)}
      onRestore={hidden ? () => void archive(row, false) : undefined} />
  );
  return <section className="mt-5 min-w-0 rounded-xl border border-border/70 p-4 [overflow-wrap:anywhere]">
    <h2 className="mb-2 text-base font-semibold">{t("projects.monitor.otherChats", "Other chats")}</h2>
    {error && <p role="alert">{error}</p>}
    {rows.map(row => entry(row, false))}
    {archived.length > 0 && <details><summary className="cursor-pointer py-3 text-sm text-muted-foreground">
      {t("projects.counts.archivedSessions", { count: archived.length })}</summary>
      {archived.map(row => entry(row, true))}</details>}
  </section>;
}

function ProjectsSection({
  board,
  tabbed,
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
}: ProjectsViewProps & { controls: React.ReactNode; tabbed: boolean }) {
  const { t } = useTranslation();
  const clientCtx = useOptionalClient();
  const transport = propTransport ?? clientCtx?.client ?? null;

  const [localExpandedIds, setLocalExpandedIds] = useState<Set<string>>(() => new Set());
  const expandedIds = controlledExpandedIds ?? localExpandedIds;

  const [createProjectOpen, setCreateProjectOpen] = useState(false);
  const [newProjectName, setNewProjectName] = useState("");
  // Null until the owner asks to add one.
  const [newProjectFolder, setNewProjectFolder] = useState<string | null>(null);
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
    const folder = newProjectFolder?.trim();
    const payload = {
      name,
      ...(folder ? { workspace_refs: [folder] } : {}),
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
      setNewProjectFolder(null);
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

  const Heading = board ? "h2" : "h1";
  const [sort, setSort] = useState("recent");
  const sortOptions = [
    { value: "recent", label: t("projects.sort.recent", "Recent activity") },
    { value: "name", label: t("projects.sort.name", "Name (A–Z)") },
  ];
  const [heldOrder, setHeldOrder] = useState<string[]>([]);
  const projects = [...(overview?.projects ?? [])];
  if (sort === "name") {
    projects.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  } else if (expandedIds.size && heldOrder.length) {
    const rank = new Map(heldOrder.map((id, index) => [id, index]));
    projects.sort((a, b) => (rank.get(a.id) ?? Infinity) - (rank.get(b.id) ?? Infinity));
  } else {
    projects.sort((a, b) => projectActivity(b) - projectActivity(a));
  }
  // Keep the cards in place while the owner reads details. Still render fresh data.
  useLayoutEffect(() => {
    if (expandedIds.size && !heldOrder.length && projects.length) {
      setHeldOrder(projects.map(project => project.id));
    } else if (!expandedIds.size && heldOrder.length) {
      setHeldOrder([]);
    }
  }, [expandedIds.size, heldOrder.length, projects]);
  const totalCount = overview?.total_projects ?? projects.length;
  const activeRunCount = overview
    ? (overview.running_run_count ?? runningCount(overview.active_run_count, [...overview.projects.flatMap(collectProjectSessions), ...(overview.other_chats ?? [])])) : 0;
  const needsAttentionCount = overview?.needs_attention_count ?? 0;

  return (
    <>
      <div className={cn("flex flex-wrap items-center gap-2", board ? "mb-3 sm:mb-6" : "mb-6 justify-between")}>
        <div className={board ? "contents" : undefined}>
          <Heading id="board-projects" tabIndex={-1} className={cn(
            "mr-auto scroll-mt-24 text-lg font-semibold tracking-tight text-foreground",
            tabbed && projects.length > 1 && "sr-only",
          )}>
            {t("projects.title")}
          </Heading>
          {overview ? (
            <p
              data-testid="projects-totals"
              className={cn(
                board ? "order-last w-full text-[13px]" : "mt-1 text-[13px]",
                isStale ? "text-muted-foreground" : "text-muted-foreground",
              )}
            >
              {[
                t("projects.counts.projects", { count: totalCount }),
                activeRunCount > 0 && t("projects.counts.running", { count: activeRunCount }),
                needsAttentionCount > 0 && t("projects.counts.needsYou", { count: needsAttentionCount }),
                isStale && t("projects.stale.badge"),
              ].filter(Boolean).join(" · ")}
            </p>
          ) : null}
        </div>
        {projects.length > 1 && (
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <button type="button"
                aria-label={t("projects.sort.label", "Sort projects")}
                aria-describedby="project-sort-value"
                className={cn(
                  "touch-target inline-flex min-h-11 min-w-0 items-center gap-1.5 rounded-md px-2 text-[13px] font-medium hover:bg-accent/60 focus-visible:ring-2 focus-visible:ring-ring data-[state=open]:bg-accent/60 sm:min-h-8",
                  tabbed && "-ml-2 mr-auto",
                )}>
                <span id="project-sort-value" className="truncate">
                  {sortOptions.find(option => option.value === sort)?.label}
                </span>
                <ChevronDown className="size-4 shrink-0 text-muted-foreground" aria-hidden />
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="start">
              <DropdownMenuRadioGroup value={sort} onValueChange={(value) => {
                setSort(value);
                setHeldOrder([]);
              }}>
                {sortOptions.map(({ value, label }) => (
                  <DropdownMenuRadioItem key={value} value={value} className="touch-target">
                    {label}
                  </DropdownMenuRadioItem>
                ))}
              </DropdownMenuRadioGroup>
            </DropdownMenuContent>
          </DropdownMenu>
        )}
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
            className="touch-target inline-flex min-h-11 items-center gap-1.5 rounded-md px-2 text-[13px] font-medium text-foreground transition-colors hover:bg-accent/60 aria-expanded:bg-accent/60 disabled:opacity-50 sm:min-h-8"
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
          onKeyDown={(event) => {
            if (event.key === "Escape" && !creatingProject) setCreateProjectOpen(false);
          }}
          className="mb-6 space-y-2 rounded-xl border border-border/80 bg-muted/20 p-3"
        >
          <input
            type="text"
            required
            autoFocus
            aria-label={t("projects.create.nameLabel")}
            value={newProjectName}
            disabled={creatingProject}
            onChange={(event) => setNewProjectName(event.target.value)}
            placeholder={t("projects.create.nameLabel")}
            className="min-h-11 w-full rounded-md border border-border bg-background px-3 text-[13px] text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          />
          {newProjectFolder !== null ? (
            <input
              type="text"
              autoFocus
              aria-label={t("projects.create.folderLabel")}
              value={newProjectFolder}
              disabled={creatingProject}
              onChange={(event) => setNewProjectFolder(event.target.value)}
              placeholder={t("projects.create.workspacePlaceholder")}
              className="min-h-11 w-full rounded-md border border-border bg-background px-3 font-mono text-[12px] text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            />
          ) : null}
          {createProjectError ? (
            <p role="alert" className="text-[12px] text-destructive">
              {createProjectError}
            </p>
          ) : null}
          <div className="flex flex-wrap items-center justify-end gap-2">
            {newProjectFolder === null ? (
              <button
                type="button"
                disabled={creatingProject}
                onClick={() => setNewProjectFolder("")}
                className="touch-target mr-auto inline-flex min-h-11 items-center gap-1.5 rounded-md px-2 text-[12px] text-muted-foreground hover:bg-accent/40 hover:text-foreground"
              >
                <Folder className="size-4" aria-hidden />
                {t("projects.create.addFolder")}
              </button>
            ) : null}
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
        <div className="space-y-2">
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
                onToggle={() => handleToggleProject(project.id)}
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
  | { kind: "artifact"; id: string; version: string };

function sessionActivity(row: SessionAssignmentRowPayload) {
  return Math.max(
    (row.live_activity.started_at ?? 0) * 1000,
    Date.parse(row.progress.last_result_at ?? "") || 0,
    Date.parse(row.progress.last_settled_at ?? "") || 0,
    ...row.attention.open_questions.map(item => Date.parse(item.created_at ?? "") || 0),
  );
}

function projectActivity(project: ProjectOverviewPayload) {
  return Math.max(0, ...project.project_sessions.map(sessionActivity),
    ...project.attention_items.map(item => Date.parse(item.created_at ?? "") || 0));
}

function ProjectActivityHistory({ detail, onOpenChat }: {
  detail: ProjectDetailResponse;
  onOpenChat: ProjectsViewProps["onOpenChat"];
}) {
  const { t, i18n } = useTranslation();
  const [open, setOpen] = useState(false);
  const activity = detail.activity ?? [];
  const sessions = new Map([
    ...detail.project.project_sessions, ...(detail.archived_sessions ?? []), ...detail.historical_assignments,
  ].map(row => [row.assignment_id, row]));
  const date = new Intl.DateTimeFormat(i18n.language, { dateStyle: "medium" });
  const time = new Intl.DateTimeFormat(i18n.language, { timeStyle: "short" });
  const labels = {
    result: t("projects.activity.result"),
    note: t("projects.activity.progress"),
    blocker: t("projects.activity.blocker"),
  };
  return (
    <details className="border-t border-border/50 px-4" onToggle={e => setOpen(e.currentTarget.open)}>
      <summary className="cursor-pointer py-3 text-[13px] font-medium hover:text-foreground">
        {t("projects.activity.history")} <span className="text-muted-foreground">({activity.length})</span>
      </summary>
      {open && <ol aria-label={t("projects.activity.history")} className="max-h-[55vh] overflow-y-auto pb-2 pr-2 text-[13px] leading-5">
        {activity.map((item, index) => {
          const row = sessions.get(item.assignment_id);
          const stamp = new Date(item.created_at);
          const day = date.format(stamp);
          const firstOfDay = !index || day !== date.format(new Date(activity[index - 1].created_at));
          const headline = item.summary.split(/(?<=[.!?])\s+|(?<=[。！？])|\n/, 1)[0];
          const preview = headline.length > 160 ? headline.slice(0, 157) + "…" : headline;
          const more = preview !== item.summary || item.blocker || item.next_action;
          return (
            <li key={item.id} className="[overflow-wrap:anywhere]">
              {firstOfDay && <h4 className="py-2 font-medium">{day}</h4>}
              <div className="relative ml-1 border-l border-border pb-3 pl-4">
                <span aria-hidden className={cn("absolute -left-1 top-1.5 size-2 rounded-full",
                  item.kind === "blocker" ? "bg-amber-500" : item.kind === "result" ? "bg-emerald-500" : "bg-muted-foreground")} />
                <div className="flex flex-wrap items-baseline gap-x-2 text-xs leading-5 text-muted-foreground">
                  <time dateTime={item.created_at}>{time.format(stamp)}</time>
                  <span>{labels[item.kind]}</span>
                  {row?.origin_status === "verified" ? (
                    <button type="button" className="touch-target relative min-w-0 text-left underline-offset-2 hover:underline"
                      onClick={() => onOpenChat(row.session_key, `session:${row.assignment_id}`)}>
                      {sessionTitle(row)}
                    </button>
                  ) : row && <span>{sessionTitle(row)}</span>}
                </div>
                {more ? (
                  <details className="group/report">
                    <summary className="cursor-pointer py-1">
                      <span className="group-open/report:hidden">{preview}</span>
                      <span className="hidden whitespace-pre-wrap group-open/report:inline">{item.summary}</span>
                    </summary>
                    {item.blocker && <p>{labels.blocker} · {item.blocker}</p>}
                    {item.next_action && <p className="text-muted-foreground">{t("projects.result.next", { action: item.next_action })}</p>}
                  </details>
                ) : <p>{item.summary}</p>}
              </div>
            </li>
          );
        })}
      </ol>}
    </details>
  );
}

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
  onToggle,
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
  onToggle: () => void;
  onRefreshDetail: () => void;
  onMutated: () => void;
  onOpenChat: (sessionKey: string, focusId?: string) => void;
  onStartNewChat?: (project: ProjectOverviewPayload) => void;
  onApproveRuntimeApproval?: (
    target: ApprovalTargetPayload,
    decision: ApprovalDecisionPayload["decision"],
  ) => Promise<void> | void;
}) {
  const { t, i18n } = useTranslation();
  const clientCtx = useOptionalClient();
  const [exporting, setExporting] = useState(false);
  const [purging, setPurging] = useState(false);
  const purgeInFlight = useRef(false);
  const getOpId = useStableOperationId();
  // Attention items come from the overview; everything in the expanded body uses details.
  const isStale = overviewIsStale || detailStale || !!detailError;

  const [statusNotice, setStatusNotice] = useState<{ text: string; undo?: () => void } | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const [linkOpen, setLinkOpen] = useState(false);
  const [linkFilter, setLinkFilter] = useState("");
  const [attaching, setAttaching] = useState(false);
  const [archivingId, setArchivingId] = useState<string | null>(null);
  const [reuseDenied, setReuseDenied] = useState<{ detail: string; details: ReuseDeniedDetails } | null>(null);

  const [revokingArtifactId, setRevokingArtifactId] = useState<string | null>(null);
  // Owned by the project so removing a snapshot leaves a safe dialog.
  const [confirmation, setConfirmation] = useState<PendingProjectAction | null>(null);
  const confirmOpener = useRef<HTMLElement | null>(null);
  const requestConfirm = (action: PendingProjectAction) => {
    // The menu that holds the action is still open here, so its trigger is easy to find.
    confirmOpener.current = document.querySelector<HTMLElement>('[aria-haspopup="menu"][aria-expanded="true"]')
      ?? (document.activeElement instanceof HTMLElement ? document.activeElement : null);
    setConfirmation(action);
  };
  const confirming = confirmation !== null;
  useEffect(() => {
    if (!confirming) return;
    return () => {
      // Runs after the dialog's own attempt, which only knows the closed menu's item.
      setTimeout(() => {
        if (confirmOpener.current?.isConnected) confirmOpener.current.focus();
      }, 0);
    };
  }, [confirming]);

  const activeSessions = useMemo(() => collectProjectSessions(project), [project]);
  const running = runningCount(project.counts.active_runs, activeSessions);
  const active = collectDispatches(activeSessions, detail?.active_dispatches);
  const unconfirmed = active.filter(item => item.status === "unconfirmed");
  const renderDispatch = (item: (typeof active)[number]) => (
    <DispatchStatusBadge key={item.action_id} dispatch={item}
      transport={mutationsEnabled ? transport : null} isStale={isStale || detailLoading}
      onRefresh={onMutated} />
  );
  const sharedArtifacts = detail?.shared_artifacts ?? [];
  const archivedSessions = detail?.archived_sessions ?? [];
  const confirmationMatches = (() => {
    if (!confirmation || confirmation.projectId !== project.id) return false;
    const target = confirmation.target;
    switch (target.kind) {
      case "project":
        return project.id === target.id && project.revision === target.revision && project.name === target.name;
      case "artifact": {
        const current = sharedArtifacts.find((item) => item.id === target.id);
        return !!current && current.status === "active" && artifactVersion(current) === target.version;
      }
    }
  })();
  const confirmationChanged = isStale || !expanded || !confirmationMatches;
  const latest = activeSessions.reduce<SessionAssignmentRowPayload | undefined>(
    (best, row) => !best || sessionActivity(row) > sessionActivity(best) ? row : best, undefined,
  );
  const latestTime = latest && sessionActivity(latest);
  const stamp = latestTime ? new Date(latestTime).toISOString() : null;
  const latestState = latest && sessionState(latest);
  const { Icon } = stateStyle(latestState ?? "none");
  const color = latestState === "failed" ? "text-destructive" : "text-muted-foreground";
  const delivery = latest && pendingDeliveries(latest)[0];
  const showAttentionCount = project.counts.needs_attention > project.attention_items.length
    && (expanded || activeSessions.length !== 1 || (latestState !== "question" && latestState !== "approval"));
  const description = project.purpose || (!activeSessions.length ? project.summary : null);
  const purposePreview = (description ?? "").trim().split(/(?<=[.!?])\s+|(?<=[。！？])|\n/, 1)[0];
  const linkedKeys = new Set([...activeSessions, ...archivedSessions].map((row) => row.session_key));
  const linkable = availableSessions.filter((session) => !linkedKeys.has(session.key));
  const chatName = (session: ChatSummary) =>
    (session.title || session.preview || session.key).replace(/\s+/g, " ").trim();
  const linkMatches = linkable.filter((session) =>
    chatName(session).toLowerCase().includes(linkFilter.trim().toLowerCase()));
  const sessionName = (assignmentId: string) => {
    const row = [...activeSessions, ...archivedSessions, ...historicalAssignments].find(item => item.assignment_id === assignmentId);
    return row ? sessionTitle(row) : assignmentId;
  };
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

  const setArchived = async (
    row: Pick<SessionAssignmentRowPayload, "assignment_id" | "assignment_revision" | "title" | "role" | "session_key">,
    archived: boolean,
  ) => {
    if (!transport || !mutationsEnabled || archivingId) return;
    const payload = {
      project_id: project.id,
      assignment_id: row.assignment_id,
      archived,
      expected_revision: row.assignment_revision ?? 1,
    };
    const name = sessionTitle(row);
    setArchivingId(row.assignment_id);
    setActionError(null);
    try {
      const saved = await archiveProjectAssignment(transport, {
        operation_id: getOpId("projects.assignment.archive", payload), ...payload,
      });
      setStatusNotice({
        text: t(archived ? "projects.assignments.archived" : "projects.assignments.restored", { name }),
        undo: archived
          ? () => void latestSetArchived.current({ ...row, assignment_revision: saved.assignment.revision }, false)
          : undefined,
      });
      onMutated();
    } catch (error) {
      const busy = parseProjectMutationError(error)?.code === "worker_busy";
      setActionError(busy ? t("projects.assignments.archiveBusy", { name }) : formatMutationErrorText(error,
        t(archived ? "projects.assignments.archiveFailed" : "projects.assignments.restoreFailed"), t));
    } finally {
      setArchivingId(null);
    }
  };
  // Undo outlives the render that archived the session, so it must not keep that render's state.
  const latestSetArchived = useRef(setArchived);
  latestSetArchived.current = setArchived;

  const handleLink = async (session: ChatSummary) => {
    if (!transport || !mutationsEnabled || isStale || attaching) return;
    // Active roles are unique within a project, so a repeated chat name gets a number.
    const name = chatName(session).slice(0, 80).trim();
    const taken = new Set([...activeSessions, ...archivedSessions].map((row) => row.role));
    let role = name;
    for (let n = 2; taken.has(role); n += 1) role = `${name} ${n}`;
    const payload = { project_id: project.id, role, session_key: session.key };
    const operationId = getOpId("projects.assignment.attach", payload);
    setAttaching(true);
    setActionError(null);
    setReuseDenied(null);
    try {
      await attachProjectAssignment(transport, { operation_id: operationId, ...payload });
      setLinkOpen(false);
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
      className="min-w-0 rounded-xl border border-border/80 bg-card/30 transition-colors hover:border-border [overflow-wrap:anywhere]"
    >
      <div className="relative px-4 pb-2 pt-3.5">
        <div className="flex items-start gap-2">
          <div className="flex min-w-0 flex-1 flex-wrap items-baseline gap-x-2 gap-y-1">
            <h2 className={cn("min-w-0 text-[15px] font-semibold leading-5 text-foreground", expanded && "py-2 sm:py-0.5")}>
              {/* The overlay makes the whole header open the card. */}
              <button
                type="button"
                aria-expanded={expanded}
                onClick={onToggle}
                className="flex min-w-0 items-start gap-2 text-left after:absolute after:inset-0 after:rounded-xl focus-visible:outline-none focus-visible:after:ring-2 focus-visible:after:ring-inset focus-visible:after:ring-ring"
              >
                <span className={cn("min-w-0 [overflow-wrap:anywhere]", !expanded && "line-clamp-2")}>{project.name}</span>
              </button>
            </h2>
            {expanded && project.workspace_refs.length > 0 && (
              <details className="group/folders relative min-w-0 text-xs text-muted-foreground open:w-full">
                <summary
                  title={t("projects.card.folders")}
                  className="flex min-h-10 w-fit cursor-pointer list-none items-center gap-1 rounded px-1 hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring sm:min-h-6 [&::-webkit-details-marker]:hidden"
                >
                  <Folder aria-hidden className="size-3.5" />
                  <span className="sr-only">{t("projects.card.folders")}</span>
                  {project.workspace_refs.length}
                  <ChevronRight aria-hidden className="size-3 transition-transform group-open/folders:rotate-90 motion-reduce:transition-none" />
                </summary>
                <ul className="space-y-1 text-left select-text [overflow-wrap:anywhere]">
                  {project.workspace_refs.map((ref) => <li key={ref}>{ref}</li>)}
                </ul>
              </details>
            )}
            {showAttentionCount ? (
              <span className="text-xs font-medium text-foreground/80">
                {t("projects.counts.needsYou", { count: project.counts.needs_attention })}
              </span>
            ) : null}
            {running > 0 && (expanded || activeSessions.length !== 1 || latestState !== "running") ? (
              <span className="text-xs text-muted-foreground">
                {t("projects.counts.running", { count: running })}
              </span>
            ) : null}
            {project.archived ? (
              <span className="text-xs text-muted-foreground">
                {t("projects.archived")}
              </span>
            ) : null}
            {overviewIsStale ? (
              <span className="text-xs text-muted-foreground">
                {t("projects.stale.badge")}
              </span>
            ) : null}
          </div>
          {!expanded && stamp && (
            <time dateTime={stamp} title={new Date(stamp).toLocaleString()}
              className="mt-0.5 shrink-0 text-xs tabular-nums text-muted-foreground">{shortStamp(stamp, i18n.language)}</time>
          )}
          {expanded && mutationsEnabled && transport && (!detail || detail.creation) ? (
            <NewSessionButton project={project} options={detail?.creation} transport={transport}
              disabled={isStale || project.archived} onRefresh={onMutated} onOpenChat={onOpenChat}
              onError={setActionError} />
          ) : null}
          {expanded && mutationsEnabled && transport ? (
            <CardMenu label={t("projects.card.more", { name: project.name })}>
              <CardMenuItem title={t("projects.assignments.linkChat")} hint={t("projects.card.linkHint")}
                disabled={isStale} onSelect={() => {
                  setLinkOpen(true);
                  setLinkFilter("");
                  setReuseDenied(null);
                  setActionError(null);
                }} />
              {!getMobileRuntime() && clientCtx ? (
                <CardMenuItem title={t("projects.manage.export")} hint={t("projects.card.exportHint")}
                  disabled={exporting || isStale} onSelect={() => void handleExport()} />
              ) : null}
              <DropdownMenuSeparator />
              <CardMenuItem title={t("projects.manage.delete")} destructive
                disabled={purging || isStale || detailLoading}
                onSelect={() => requestConfirm({
                  projectId: project.id,
                  target: { kind: "project", id: project.id, revision: project.revision, name: project.name },
                  title: t("projects.manage.deleteTitle"), description: t("projects.manage.deleteDescription"),
                  confirmLabel: t("projects.manage.deleteConfirm"), keepLabel: t("projects.manage.keep"),
                  destructive: true, requiredName: project.name, onConfirm: () => void handlePurge(),
                })} />
            </CardMenu>
          ) : null}
          <ChevronDown aria-hidden className={cn(
            "pointer-events-none size-4 shrink-0 text-muted-foreground transition-transform motion-reduce:transition-none",
            expanded ? "mt-2.5 rotate-180 sm:mt-1" : "mt-0.5",
          )} />
        </div>
        {!expanded && !latest && (
          <div className="mt-1 flex flex-wrap items-start gap-x-2 gap-y-1 text-[13px] leading-5 text-muted-foreground">
            <Icon aria-hidden className="mt-0.5 size-4 shrink-0" />
            <span className="min-w-0 flex-1 [overflow-wrap:anywhere]">{purposePreview || t("chat.noSessions")}</span>
            {!running && !project.counts.needs_attention && !project.archived && (
              <span className="w-full text-xs font-medium leading-5 sm:ml-1 sm:w-auto">{t("projects.activity.idle")}</span>
            )}
          </div>
        )}
        {!expanded && latest && latestState && (
          <div data-testid={`session-row-${latest.assignment_id}`} data-state={latestState}
            className="mt-1 flex min-w-0 items-center gap-2 text-[13px] leading-5">
            <button type="button" data-focus-id={`session:${latest.assignment_id}`}
              title={sessionTitle(latest)}
              onClick={() => onOpenChat(latest.session_key, `session:${latest.assignment_id}`)}
              className="touch-target relative flex min-h-8 min-w-0 items-center gap-2 rounded text-left font-medium text-foreground focus-visible:ring-2 focus-visible:ring-ring">
              <Icon aria-hidden className={cn("size-3.5 shrink-0", color,
                latestState === "running" && "animate-spin motion-reduce:animate-none")} />
              <span className="min-w-0 truncate hover:underline">{sessionTitle(latest)}</span>
            </button>
            <span className={cn("max-w-[45%] shrink-0 [overflow-wrap:anywhere]", color)}>
              {delivery ? dispatchStatusLabel(delivery, t) : latestState === "unconfirmed"
                ? t("projects.result.noReport", "No report") : sessionStateLabel(latestState, t)}
            </span>
            {activeSessions.length > 1 && (
              <button type="button" onClick={onToggle}
                aria-label={t("projects.monitor.showEarlier", { count: activeSessions.length - 1 })}
                className="touch-target relative ml-auto flex min-h-8 shrink-0 items-center justify-center rounded text-muted-foreground hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
                <span className="font-medium sm:hidden">+{activeSessions.length - 1}</span>
                <span className="hidden sm:inline">{t("projects.monitor.showEarlier", { count: activeSessions.length - 1 })}</span>
              </button>
            )}
          </div>
        )}
        {expanded && description ? (
          <p className="mb-1 mt-1 text-[13px] leading-relaxed text-muted-foreground [overflow-wrap:anywhere]">
            {description}
          </p>
        ) : null}
      </div>

      {project.attention_items.length > 0 ? (
        <div className="space-y-2 px-4 pb-2">
          {project.attention_items.map((item) => {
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

      {statusNotice || actionError ? (
        <div className="space-y-2 px-4 pb-3.5">
          {statusNotice ? (
            <div
              role="status"
              data-testid={`project-status-${project.id}`}
              className="flex items-start gap-2 rounded-md border border-border/70 bg-muted/35 px-3 py-2 text-[12px]"
            >
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-foreground" aria-hidden />
              <div className="min-w-0 flex-1">
                <p className="font-medium text-foreground">{statusNotice.text}</p>
              </div>
              {statusNotice.undo ? (
                <button type="button" onClick={statusNotice.undo} disabled={archivingId !== null}
                  className="touch-target -my-1 inline-flex min-h-11 shrink-0 items-center rounded-md px-2 font-medium text-foreground underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50 sm:min-h-6">
                  {t("projects.assignments.undo")}
                </button>
              ) : null}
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
        </div>
      ) : null}

      {expanded ? (
        <div className="space-y-3 px-4 pb-3.5 empty:hidden">
          {active.filter(item => item.status !== "consumed" && item.status !== "unconfirmed").map(renderDispatch)}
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
          {detailLoading && !detail ? (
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
        </div>
      ) : null}

      {expanded && !!detail?.activity?.length && (
        <ProjectActivityHistory detail={detail} onOpenChat={onOpenChat} />
      )}

      {expanded ? (
        <section aria-label={t("projects.card.sessions")} className="border-t border-border/50 px-4 py-1">
          <h3 className="py-2 text-[13px] font-medium text-foreground">{t("projects.card.sessions")}</h3>

          {expanded && mutationsEnabled ? (
            <div className="space-y-3 pb-2 empty:hidden">
              {transport && detail?.creation ? (
                <ProjectCreationControls project={detail.project} options={detail.creation}
                  transport={transport} onRefresh={onMutated} onOpenChat={onOpenChat}
                  stale={isStale || detailLoading} />
              ) : null}
              {linkOpen ? (
                <div data-testid={`link-chat-${project.id}`}
                  className="space-y-2 rounded-lg border border-border/80 bg-muted/20 p-3">
                  <div className="flex items-center justify-between gap-2">
                    <h4 className="text-[13px] font-medium text-foreground">{t("projects.assignments.pickExistingChat")}</h4>
                    <button type="button" onClick={() => setLinkOpen(false)}
                      className="touch-target inline-flex min-h-11 items-center rounded-md px-3 text-[12px] text-muted-foreground hover:bg-accent/40 hover:text-foreground sm:min-h-8">
                      {t("common.cancel", { defaultValue: "Cancel" })}
                    </button>
                  </div>
                  {linkable.length > 6 ? (
                    <input type="search" value={linkFilter} onChange={(event) => setLinkFilter(event.target.value)}
                      aria-label={t("projects.assignments.searchChats")} placeholder={t("projects.assignments.searchChats")}
                      className="min-h-11 w-full rounded-md border border-border bg-background px-3 text-[13px] text-foreground placeholder:text-muted-foreground" />
                  ) : null}
                  {linkMatches.length > 0 ? (
                    <ul className="max-h-64 overflow-y-auto">
                      {linkMatches.map((session) => (
                        <li key={session.key}>
                          <button type="button" disabled={attaching || isStale} onClick={() => void handleLink(session)}
                            className="flex min-h-11 w-full items-center rounded-md px-2 text-left text-[13px] text-foreground hover:bg-accent/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50 sm:min-h-8">
                            <span className="truncate">{chatName(session)}</span>
                          </button>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="text-[12px] text-muted-foreground">{t("projects.assignments.noChats")}</p>
                  )}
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
                </div>
              ) : null}
            </div>
          ) : null}

          <div className="divide-y divide-border/50">
            {sortRows(activeSessions).map((row) => (
              <SessionAssignmentRow
                key={row.assignment_id}
                row={row}
                detailed={expanded}
                isStale={isStale}
                transport={transport}
                mutationsEnabled={mutationsEnabled}
                onStatusNotice={(notice) => setStatusNotice(notice)}
                onError={(message) => setActionError(message)}
                onMutated={onMutated}
                onOpenChat={onOpenChat}
                archiving={archivingId === row.assignment_id}
                onArchive={expanded && mutationsEnabled && transport
                  ? () => void setArchived(row, true) : undefined}
              />
            ))}
          </div>
        </section>
      ) : null}

      {expanded ? (
        <div className="space-y-3 px-4 pb-4 empty:hidden">
          {unconfirmed.length > 0 ? (
            <details className="border-t border-border/50">
              <summary className="cursor-pointer py-3 text-xs font-medium text-muted-foreground hover:text-foreground">
                {t("projects.dispatch.unconfirmed")} ({unconfirmed.length})
              </summary>
              <div className="space-y-2">{unconfirmed.map(renderDispatch)}</div>
            </details>
          ) : null}
          {sharedArtifacts.length > 0 ? (
            <div data-testid={`shared-artifacts-${project.id}`} className="space-y-2 border-t border-border/50 pt-3">
              <h3 className="text-[13px] font-medium text-foreground">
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
                          assignment: sessionName(artifact.target_assignment_id),
                        })}
                      </p>
                    </div>
                    {mutationsEnabled && artifact.status === "active" ? (
                      <button
                        type="button"
                        disabled={isStale || revokingArtifactId === artifact.id}
                        onClick={() => requestConfirm({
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
          {archivedSessions.length > 0 ? (
            <details data-testid={`archived-sessions-${project.id}`} className="border-t border-border/50 pt-3">
              <summary className="cursor-pointer text-[12px] font-medium text-muted-foreground hover:text-foreground">
                {t("projects.counts.archivedSessions", { count: archivedSessions.length })}
              </summary>
              <div className="mt-2 divide-y divide-border/50">
                {sortRows(archivedSessions).map((row) => (
                  <SessionAssignmentRow
                    key={row.assignment_id}
                    row={row}
                    isStale={isStale}
                    detailed
                    onOpenChat={onOpenChat}
                    archiving={archivingId === row.assignment_id}
                    onRestore={mutationsEnabled && transport ? () => void setArchived(row, false) : undefined}
                  />
                ))}
              </div>
            </details>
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
                    detailed
                    transport={null}
                    mutationsEnabled={false}
                    onOpenChat={onOpenChat}
                  />
                ))}
              </div>
            </details>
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

  const context = `${item.project_name} · ${item.title || target.session_key}`;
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
        contextLabel={item.session_key ? (
          <button type="button" data-focus-id={`attention:${item.id}`}
            onClick={() => onOpenChat(item.session_key!, `attention:${item.id}`)}
            className="inline-flex items-center gap-1 rounded text-left hover:underline focus-visible:ring-2 focus-visible:ring-ring">
            {context}
            <span className="sr-only">{t("projects.actions.openChat")}</span>
            <ChevronRight className="size-4 shrink-0" aria-hidden />
          </button>
        ) : context}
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
  const Icon = item.kind === "approval" ? ShieldAlert : CircleHelp;

  const content = (
    <span className="flex min-w-0 flex-1 items-start gap-2">
      <Icon className="mt-0.5 h-4 w-4 shrink-0 text-muted-foreground" aria-hidden />
      <span className="min-w-0 flex-1 space-y-1">
        <span className="flex flex-wrap items-center gap-x-1 gap-y-0.5 text-xs font-medium text-foreground [overflow-wrap:anywhere]">
          <span>{t("projects.attention.needsKind", { kind: kindLabel })}</span>
          {item.title ? (
            <span className="text-muted-foreground"><span className="max-[360px]:hidden">· </span>{item.title}</span>
          ) : null}
          {isStale ? (
            <span className="rounded border border-border/80 px-1 text-[10px] text-muted-foreground">
              {t("projects.stale.badge")}
            </span>
          ) : null}
        </span>
        <span className="block break-words text-sm leading-5 text-foreground [overflow-wrap:anywhere]">
          {item.prompt || item.approval_target?.summary}
        </span>
        {item.approval_target?.command ? (
          <span className="block break-all font-mono text-[11px] text-muted-foreground">
            {item.approval_target.command}
          </span>
        ) : null}
      </span>
    </span>
  );
  return (
    <div data-testid={`attention-item-${item.id}`} className="border-t border-border/60 pt-1.5">
      {item.session_key ? (
        <button type="button" data-focus-id={focusId}
          onClick={() => onOpenChat(item.session_key!, focusId)}
          className="-mx-2 flex min-h-11 w-[calc(100%+1rem)] items-center gap-2 rounded-md px-2 py-2 text-left transition-colors hover:bg-muted/60 focus-visible:ring-2 focus-visible:ring-ring">
          {content}
          <span className="sr-only">{t("projects.actions.openChat")}</span>
          <ChevronRight className="size-4 shrink-0 text-muted-foreground" aria-hidden />
        </button>
      ) : (
        <div className="py-2">{content}</div>
      )}
    </div>
  );
}

function CardMenu({ label, children, session = false }: { label: string; children: React.ReactNode; session?: boolean }) {
  return (
    <DropdownMenu modal={false}>
      <DropdownMenuTrigger
        aria-label={label}
        className={cn(
          "touch-target relative z-[1] -my-1 inline-flex min-h-11 min-w-11 shrink-0 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
          !session && "sm:min-h-8 sm:min-w-8",
        )}
      >
        <MoreHorizontal className="size-4" aria-hidden />
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        className="w-72 max-w-[calc(100vw-2rem)]"
        // The menu finishes closing after that dialog opens and must not take focus back.
        onCloseAutoFocus={(event) => {
          if (document.querySelector('[role="alertdialog"]')) event.preventDefault();
        }}
      >
        {children}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function CardMenuItem({ title, hint, destructive = false, disabled, onSelect }: {
  title: string;
  hint?: string;
  destructive?: boolean;
  disabled?: boolean;
  onSelect: () => void;
}) {
  return (
    <DropdownMenuItem disabled={disabled} onSelect={onSelect} textValue={title}
      tone={destructive ? "destructive" : "default"} className="min-h-11 sm:min-h-8">
      <span className="min-w-0">
        <span className="block">{title}</span>
        {hint ? <span className="block text-[12px] leading-snug text-muted-foreground">{hint}</span> : null}
      </span>
    </DropdownMenuItem>
  );
}

function SessionAssignmentRow({
  row,
  detailed = false,
  isStale,
  transport = null,
  mutationsEnabled = false,
  onStatusNotice,
  onError,
  onMutated,
  onOpenChat,
  archiving = false,
  onArchive,
  onRestore,
}: {
  archiving?: boolean;
  onArchive?: () => void;
  onRestore?: () => void;
  row: SessionAssignmentRowPayload;
  /** Adds the report, next step, model and link controls. */
  detailed?: boolean;
  isStale: boolean;
  transport?: WebUIMutationTransport | null;
  mutationsEnabled?: boolean;
  onStatusNotice?: (notice: { text: string }) => void;
  onError?: (message: string | null) => void;
  onMutated?: () => void;
  onOpenChat: (sessionKey: string, focusId?: string) => void;
}) {
  const { t, i18n } = useTranslation();
  const getOpId = useStableOperationId();
  const [busyAction, setBusyAction] = useState<"reconnect" | null>(null);

  const [reportOpen, setReportOpen] = useState(false);
  const state = sessionState(row);
  const { Icon } = stateStyle(state);
  const color = state === "failed" ? "text-destructive" : "text-muted-foreground";
  const { progress, attention, live_activity: live } = row;
  const deliveries = pendingDeliveries(row);
  const active = hasOpenRun(row, state);
  const working = active || deliveries.length > 0;
  const stamp = active ? null : settledAt(row);
  const time = stamp && shortStamp(stamp, i18n.language);
  const summary = progress.last_result_summary?.trim();
  const settled = progress.settlement_status;
  // Never let an older report read as the outcome of a run that did not finish cleanly.
  const report = !summary
    ? state !== settled && settled !== "covered" && settled !== "none" ? formatSettlementResult(progress, t) : null
    : state !== settled && settled !== "covered" && settled !== "none" ? formatSettlementResult(progress, t)
      : state === "covered" || state === "none" ? summary
        : t("projects.monitor.lastReport", { summary });
  const longReport = Boolean(report && (report.length > 180 || report.split("\n").length > 2));
  const now = state === "running" || state === "stopping" || state === "approval" ? live.direction?.trim()
    : state === "interrupted" ? t("projects.monitor.interrupted") : null;
  const facts = [
    row.role !== sessionTitle(row) && row.role,
    formatModelMetadata(row.model_preset, row.model_locality, t),
  ].filter(Boolean).join(" · ");
  const focusId = `session:${row.assignment_id}`;
  const canReconnect = Boolean(
    mutationsEnabled
    && transport
    && row.can_reconnect === true
    && row.current_live_origin,
  );
  const expectedRevision = row.assignment_revision ?? 1;

  const handleReconnect = async () => {
    if (!transport || !canReconnect || !row.project_id || !row.current_live_origin || isStale) return;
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

  return (
    <div
      data-testid={`session-row-${row.assignment_id}`}
      data-state={state}
      className="flex items-start gap-2.5 py-2.5"
    >
      <Icon aria-hidden className={cn("mt-1.5 size-4 shrink-0", color,
        state === "running" && "animate-spin motion-reduce:animate-none")} />
      <div className="min-w-0 flex-1 text-[13px] leading-snug">
        <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5 leading-5">
          <button type="button" data-focus-id={focusId}
            onClick={() => onOpenChat(row.session_key, focusId)}
            className="touch-target -my-2 inline-flex min-h-11 min-w-0 items-center gap-1 rounded text-left font-medium text-foreground hover:underline focus-visible:ring-2 focus-visible:ring-ring">
            <span className="[overflow-wrap:anywhere]">{sessionTitle(row)}</span>
            <span className="sr-only">{t("projects.actions.openChat")}</span>
            <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
          </button>
          <span className={color}>{sessionStateLabel(state, t)}</span>
          {stamp && time ? (
            <time dateTime={stamp} title={new Date(stamp).toLocaleString(i18n.language)}
              className="text-xs tabular-nums text-muted-foreground">{time}</time>
          ) : null}
          {row.origin_status !== "verified" ? (
            <span className="text-xs text-muted-foreground">
              {row.origin_status === "origin_reset" || row.can_reconnect === true
                ? t("projects.assignments.originReset", { defaultValue: "Chat reset (/new)" })
                : t(`projects.assignments.originStatus.${row.origin_status}`)}
            </span>
          ) : null}
        </div>

        {/* Questions and approvals have their own card above, so rows only name the status. */}
        {now ? (
          <p className={cn("mt-0.5 text-foreground/90 [overflow-wrap:anywhere]", !detailed && "sm:line-clamp-1")}>{now}</p>
        ) : null}
        {attention.external_wait ? (
          <p data-testid={`external-wait-${row.assignment_id}`}
            className={cn("mt-0.5 text-muted-foreground [overflow-wrap:anywhere]", !detailed && "sm:line-clamp-1")}>
            {state === "external" ? attention.external_wait
              : t("projects.attention.externalWait", { reason: attention.external_wait })}
          </p>
        ) : null}
        {!detailed && !now && !attention.external_wait && summary && state === settled ? (
          <p className="mt-0.5 sm:line-clamp-1 text-muted-foreground [overflow-wrap:anywhere]">{report}</p>
        ) : null}
        {deliveries.length > 0 && !detailed ? (
          <p className="mt-0.5 text-xs text-muted-foreground">{dispatchStatusLabel(deliveries[0], t)}</p>
        ) : null}

        {detailed ? (
          <>
            {progress.next_action ? (
              <p className="mt-1 text-foreground [overflow-wrap:anywhere]">
                {t("projects.result.next", { action: progress.next_action })}
              </p>
            ) : null}
            {report ? (
              <p className={cn("mt-1 whitespace-pre-line leading-relaxed text-muted-foreground [overflow-wrap:anywhere]",
                longReport && !reportOpen && "line-clamp-2")}>{report}</p>
            ) : null}
            {longReport ? (
              <button type="button" aria-expanded={reportOpen} onClick={() => setReportOpen(!reportOpen)}
                className="touch-target inline-flex min-h-11 items-center text-xs font-medium text-foreground underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:min-h-7">
                {t(reportOpen ? "projects.card.lessReport" : "projects.card.fullReport")}
              </button>
            ) : null}
            {progress.evidence_status === "unavailable" ? (
              <p className="mt-1 text-xs text-muted-foreground">{t("projects.result.evidenceUnavailable")}</p>
            ) : null}
            {facts ? <p className="mt-1 text-xs text-muted-foreground">{facts}</p> : null}
          </>
        ) : null}
      </div>

      <div className="-my-1 flex max-w-[42%] shrink-0 flex-wrap items-center justify-end gap-1 empty:hidden">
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
        {onRestore ? (
          <button type="button" disabled={isStale || archiving} onClick={onRestore}
            aria-label={t("projects.assignments.restoreNamed", { name: sessionTitle(row) })}
            className="touch-target inline-flex min-h-11 shrink-0 items-center rounded-md px-2 text-[12px] font-medium text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50 sm:min-h-8">
            {t("projects.assignments.restore")}
          </button>
        ) : null}
        {onArchive ? (
          <CardMenu session label={t("projects.card.more", { name: sessionTitle(row) })}>
            <CardMenuItem title={t("projects.assignments.archive")}
              hint={t(working ? "projects.card.archiveBusyHint" : "projects.card.archiveHint")}
              disabled={isStale || archiving || busyAction !== null || working}
              onSelect={onArchive} />
          </CardMenu>
        ) : null}
      </div>
    </div>
  );
}
