import { ChevronsDownUp, ChevronsUpDown, ListTree, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { splitFilePath } from "@/components/FileReferenceChip";
import { DiffPair } from "@/components/thread/activity/DiffPair";
import { ChangeFileCard, type ResolveJumpToTurn } from "@/components/thread/changes/ChangeFileCard";
import type { SessionFileChange, SessionFileChangeSummary } from "@/components/thread/session-file-changes";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useWorkspaceChanges, useWorkspaceFileDiffs } from "@/hooks/useWorkspaceChanges";
import type { WorkspaceChangeFile } from "@/lib/api";
import { cn } from "@/lib/utils";

/** Above this many files every card starts collapsed so a large session opens quickly. */
export const AUTO_COLLAPSE_FILE_COUNT = 30;
const SPLIT_WIDTH = 600;
const HIGHLIGHT_MS = 1600;

export interface ChangesReveal {
  /** Path of the file to scroll to, as reported by the summary row. */
  file: string;
  /** Changes on every request so asking for the same file again re-highlights it. */
  nonce: number;
}

function normalizePath(path: string): string {
  return path.replace(/\\/g, "/");
}

/** Where the git-backed scopes read from; absent when the panel has no session to read. */
export interface WorkspaceChangesSource {
  token: string;
  sessionKey: string | null;
  /** The tab is on screen; hidden tabs do not touch git. */
  active: boolean;
  /** Changes when a turn ends so the list follows the agent's edits. */
  refreshKey?: string | number;
}

const SCOPE_OPTIONS = ["uncommitted", "history"] as const;

function workspaceFileToChange(
  file: WorkspaceChangeFile,
  diff: SessionFileChange["edits"][number]["diff"],
): SessionFileChange {
  const removed = file.status === "deleted";
  return {
    key: file.path,
    path: file.path,
    previewPath: file.path,
    added: file.added,
    deleted: file.deleted,
    removed,
    binary: file.binary,
    edits: [{
      callId: "workspace:" + file.path,
      messageId: "",
      createdAt: 0,
      added: file.added,
      deleted: file.deleted,
      diff,
      binary: file.binary,
      removed: false,
    }],
  };
}

export function SessionChangesPanel({
  summary,
  partial,
  reveal,
  onOpenFile,
  resolveJumpToTurn,
  workspaceSource,
}: {
  summary: SessionFileChangeSummary;
  partial: boolean;
  reveal?: ChangesReveal | null;
  onOpenFile: (path: string) => void;
  resolveJumpToTurn?: ResolveJumpToTurn;
  workspaceSource?: WorkspaceChangesSource;
}) {
  const { t } = useTranslation("common");
  const sourceKey = workspaceSource?.sessionKey ?? null;
  const [workspaceScope, setWorkspaceScope] = useState<typeof SCOPE_OPTIONS[number]>("uncommitted");
  const [selectedCommit, setSelectedCommit] = useState<string | null>(null);
  const history = workspaceScope === "history";
  const workspaceBase = history ? selectedCommit : null;
  const workspace = useWorkspaceChanges({
    token: workspaceSource?.token ?? "",
    sessionKey: sourceKey,
    scope: workspaceScope,
    base: workspaceBase,
    enabled: !!workspaceSource && !!sourceKey && workspaceSource.active,
    refreshKey: workspaceSource?.refreshKey,
  });
  const gitData = workspace.data?.is_git ? workspace.data : null;
  const diffs = useWorkspaceFileDiffs({
    token: workspaceSource?.token ?? "",
    sessionKey: sourceKey,
    scope: workspaceScope,
    base: history ? gitData?.base_ref ?? selectedCommit : null,
    revision: workspace.revision,
  });
  const isGit = !!gitData || history;
  const fallback = workspace.error && summary.files.length > 0;
  const showWorkspace = isGit || (!!sourceKey && !workspace.data && !fallback);
  const commits = gitData?.commits;
  const selected = commits?.find((item) => item.sha === gitData?.base_ref);

  const sessionFiles = summary.files;
  const workspaceFiles = useMemo(
    () => (gitData?.files ?? []).map((file) => workspaceFileToChange(
      file,
      diffs.entries.get(file.path)?.result?.diff ?? undefined,
    )),
    [diffs.entries, gitData],
  );
  const files = showWorkspace ? workspaceFiles : sessionFiles;
  const totals = showWorkspace
    ? gitData?.totals ?? { added: 0, deleted: 0 }
    : { added: summary.added, deleted: summary.deleted };
  const statusByPath = useMemo(
    () => new Map((gitData?.files ?? []).map((file) => [file.path, file.status] as const)),
    [gitData],
  );
  const panelRef = useRef<HTMLDivElement>(null);
  const [wide, setWide] = useState(false);
  useLayoutEffect(() => {
    const panel = panelRef.current;
    if (!panel || typeof ResizeObserver === "undefined") return;
    const measure = () => {
      if (panel.clientWidth) setWide(panel.clientWidth >= SPLIT_WIDTH);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(panel);
    return () => observer.disconnect();
  }, []);
  const split = wide && isGit;
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const selectedCommitRow = useRef<HTMLButtonElement>(null);
  const selectedRow = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    selectedCommitRow.current?.scrollIntoView?.({ block: "nearest" });
  }, [split, selected?.sha]);
  const [filter, setFilter] = useState("");
  const [indexOpen, setIndexOpen] = useState(false);
  // null follows the file count; the toolbar buttons set an explicit choice.
  const [defaultExpanded, setDefaultExpanded] = useState<boolean | null>(null);
  const [overrides, setOverrides] = useState<ReadonlyMap<string, boolean>>(() => new Map());
  const [highlightKey, setHighlightKey] = useState<string | null>(null);
  const cardRefs = useRef(new Map<string, HTMLElement>());
  const highlightTimer = useRef<number | null>(null);
  const handledReveal = useRef(-1);

  const startExpanded = split || (defaultExpanded ?? files.length <= AUTO_COLLAPSE_FILE_COUNT);
  const isExpanded = (key: string) => overrides.get(key) ?? startExpanded;

  const query = filter.trim().toLowerCase();
  const visibleFiles = useMemo(
    () => (query ? files.filter((file) => file.path.toLowerCase().includes(query)) : files),
    [files, query],
  );

  const currentFile = visibleFiles.find((file) => file.key === selectedPath) ?? visibleFiles[0];
  const displayedFiles = split && currentFile ? [currentFile] : visibleFiles;
  useEffect(() => {
    if (split) selectedRow.current?.scrollIntoView?.({ block: "nearest" });
  }, [split, currentFile?.key]);

  useEffect(() => () => {
    if (highlightTimer.current !== null) window.clearTimeout(highlightTimer.current);
  }, []);

  const focusCard = useCallback((key: string) => {
    setSelectedPath(key);
    setFilter("");
    setOverrides((current) => new Map(current).set(key, true));
    setHighlightKey(key);
    if (highlightTimer.current !== null) window.clearTimeout(highlightTimer.current);
    highlightTimer.current = window.setTimeout(() => {
      setHighlightKey((current) => (current === key ? null : current));
      highlightTimer.current = null;
    }, HIGHLIGHT_MS);
    // Wait for the card to expand and the filter to clear before measuring.
    window.requestAnimationFrame(() => {
      const reduced = typeof window.matchMedia === "function"
        && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      cardRefs.current.get(key)?.scrollIntoView?.({ block: "start", behavior: reduced ? "auto" : "smooth" });
    });
  }, []);

  const revealKey = reveal ? normalizePath(reveal.file) : null;
  const revealTargetExists = revealKey !== null && files.some((file) => file.key === revealKey);
  useEffect(() => {
    if (!reveal || !revealKey || !revealTargetExists || handledReveal.current === reveal.nonce) return;
    handledReveal.current = reveal.nonce;
    focusCard(revealKey);
  }, [focusCard, reveal, revealKey, revealTargetExists]);

  const chooseCommit = (sha: string | null) => {
    setSelectedCommit(sha);
    setSelectedPath(null);
    setFilter("");
    setOverrides(new Map());
    setDefaultExpanded(null);
  };

  const setAll = (expanded: boolean) => {
    setDefaultExpanded(expanded);
    setOverrides(new Map());
  };
  const allExpanded = visibleFiles.length > 0 && visibleFiles.every((file) => isExpanded(file.key));

  const toggleCard = (key: string) => {
    setOverrides((current) => new Map(current).set(key, !isExpanded(key)));
  };

  const registerCard = (key: string) => (element: HTMLElement | null) => {
    if (element) cardRefs.current.set(key, element);
    else cardRefs.current.delete(key);
  };

  return (
    <div
      ref={panelRef}
      className={cn("flex min-h-0 w-full min-w-0 flex-1", !split && "flex-col")}
      data-testid="session-changes-panel"
    >
      <div className={cn(
        "shrink-0 space-y-2 border-border/60 px-3 py-2",
        split ? "flex w-[clamp(218px,32%,320px)] flex-col overflow-y-auto border-e bg-muted/15 [&>*]:shrink-0" : "border-b",
      )}>
        {isGit ? (
          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
            <div
              role="group"
              aria-label={t("thread.changes.scope.label")}
              className="inline-flex max-w-full flex-wrap gap-0.5 rounded-lg bg-muted/55 p-0.5"
            >
              {SCOPE_OPTIONS.map((option) => (
                <button
                  key={option}
                  type="button"
                  data-testid={"changes-scope-" + option}
                  aria-pressed={workspaceScope === option}
                  className={cn(
                    "rounded-md px-2 py-1 text-[11.5px] font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40",
                    workspaceScope === option && "bg-background text-foreground shadow-sm",
                  )}
                  onClick={() => {
                    if (option === workspaceScope) return;
                    setWorkspaceScope(option);
                    chooseCommit(null);
                  }}
                >
                  {t("thread.changes.scope." + option)}
                </button>
              ))}
            </div>
            <span className="min-w-0 flex-1 truncate text-xs text-muted-foreground">
              {gitData?.branch ?? gitData?.head}
            </span>
          </div>
        ) : null}
        {split && selected && commits ? (
          <ul
            aria-label={t("thread.changes.scope.history")}
            className="scrollbar-thin max-h-[min(28vh,15rem)] space-y-0.5 overflow-y-auto border-y border-border/60 py-1"
          >
            {commits.map((commit) => (
              <li key={commit.sha}>
                <button
                  type="button"
                  aria-pressed={commit.sha === selected.sha}
                  title={commit.subject}
                  ref={commit.sha === selected.sha ? selectedCommitRow : undefined}
                  onClick={() => chooseCommit(commit.sha)}
                  className="block w-full rounded-md px-2 py-1.5 text-start text-xs hover:bg-muted aria-pressed:bg-accent"
                >
                  <span className="line-clamp-2 break-words font-medium">{commit.subject || commit.sha.slice(0, 7)}</span>
                  <span className="mt-1 block truncate text-[11px] text-muted-foreground">
                    {commit.sha.slice(0, 7)} · {commit.author} · {new Date(commit.date).toLocaleDateString()}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        ) : selected && commits ? (
          <div className="min-w-0 space-y-1">
            <select
              aria-label={t("thread.changes.scope.history")}
              className="h-9 w-full min-w-0 truncate rounded-md border border-border/60 bg-background px-2 text-xs"
              title={selected.subject}
              value={selected.sha}
              onChange={(event) => chooseCommit(event.target.value)}
            >
              {commits.map((commit) => (
                <option key={commit.sha} value={commit.sha}>
                  {commit.sha.slice(0, 7)} · {commit.subject}
                </option>
              ))}
            </select>
            <div className="truncate text-[11px] text-muted-foreground">
              {selected.author} · {new Date(selected.date).toLocaleString()}
            </div>
          </div>
        ) : null}
        <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1">
          <span className="flex items-center gap-2 text-xs">
            <span className="font-medium">{t("thread.sessionInfo.filesChangedCount", { count: files.length })}</span>
            {totals.added || totals.deleted ? (
              <DiffPair added={totals.added} deleted={totals.deleted} />
            ) : null}
          </span>
          {partial && !showWorkspace ? (
            <span className="rounded-full bg-muted/65 px-2 py-0.5 text-[10.5px] text-muted-foreground">
              {t("thread.sessionInfo.loadedHistoryOnly")}
            </span>
          ) : null}
          <span className="ms-auto flex items-center gap-1">
            {showWorkspace ? (
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="size-7 text-muted-foreground"
                aria-label={t("thread.changes.refresh")}
                title={t("thread.changes.refresh")}
                onClick={workspace.refresh}
              >
                <RefreshCw className={cn("size-4", workspace.loading && "animate-spin")} aria-hidden />
              </Button>
            ) : null}
            {!split ? (
              <>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  className={cn("size-7 text-muted-foreground", indexOpen && "bg-accent text-foreground")}
                  aria-label={t("thread.changes.fileIndex")}
                  title={t("thread.changes.fileIndex")}
                  aria-pressed={indexOpen}
                  onClick={() => setIndexOpen((open) => !open)}
                >
                  <ListTree className="size-4" aria-hidden />
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  className="size-7 text-muted-foreground"
                  aria-label={allExpanded ? t("thread.changes.collapseAll") : t("thread.changes.expandAll")}
                  title={allExpanded ? t("thread.changes.collapseAll") : t("thread.changes.expandAll")}
                  onClick={() => setAll(!allExpanded)}
                >
                  {allExpanded
                    ? <ChevronsDownUp className="size-4" aria-hidden />
                    : <ChevronsUpDown className="size-4" aria-hidden />}
                </Button>
              </>
            ) : null}
          </span>
        </div>
        <Input
          type="search"
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
          placeholder={t("thread.changes.filterPlaceholder")}
          aria-label={t("thread.changes.filterLabel")}
          className="h-8 text-xs"
        />
        {split || indexOpen ? (
          <ul
            aria-label={t("thread.changes.fileIndex")}
            data-testid="change-file-index"
            className={cn(
              "scrollbar-thin overflow-auto",
              split ? "min-h-24 flex-1 space-y-0.5" : "max-h-40 divide-y divide-border/40 rounded-md border border-border/50",
            )}
          >
            {visibleFiles.map((file) => {
              const { directory, name } = splitFilePath(file.path);
              const active = split && file.key === currentFile?.key;
              return (
                <li key={file.key}>
                  <button
                    type="button"
                    ref={active ? selectedRow : undefined}
                    title={file.path}
                    aria-pressed={split ? active : undefined}
                    className={cn(
                      "flex w-full min-w-0 items-center gap-2 px-2 text-start text-xs hover:bg-muted/50 focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/40",
                      split ? "min-h-9 rounded-md py-1.5" : "py-1",
                      active && "bg-accent text-accent-foreground hover:bg-accent",
                    )}
                    onClick={() => {
                      if (!split) return focusCard(file.key);
                      setSelectedPath(file.key);
                      setOverrides((current) => new Map(current).set(file.key, true));
                    }}
                  >
                    <span className="min-w-0 flex-1 truncate">
                      <span className={cn("font-medium", split && "block truncate", file.removed && "line-through opacity-70")}>{name}</span>
                      {directory ? (
                        <span className={cn("text-[11px] text-muted-foreground", split ? "block truncate" : "ms-1.5")}>{directory.replace(/\/$/, "")}</span>
                      ) : null}
                    </span>
                    {file.binary || file.removed ? null : (
                      <span className="shrink-0 text-[11px]"><DiffPair added={file.added} deleted={file.deleted} /></span>
                    )}
                  </button>
                </li>
              );
            })}
          </ul>
        ) : null}
      </div>
      <div
        key={split ? currentFile?.key : undefined}
        className="scrollbar-thin scrollbar-track-transparent min-h-0 min-w-0 flex-1 space-y-2 overflow-auto overscroll-contain px-3 py-3"
        data-testid="session-changes-scroll"
      >
        {showWorkspace && !gitData ? (
          workspace.error ? (
            <div className="flex items-center gap-2" data-testid="changes-workspace-error">
              <span className="text-xs text-muted-foreground">{t("thread.changes.workspace.error")}</span>
              <Button type="button" variant="ghost" size="sm" className="h-7 px-2 text-xs" onClick={workspace.refresh}>
                {t("thread.changes.workspace.retry")}
              </Button>
            </div>
          ) : (
            <p className="text-xs text-muted-foreground" data-testid="changes-workspace-loading">
              {t("thread.changes.workspace.loading")}
            </p>
          )
        ) : files.length === 0 ? (
          <p className="text-xs text-muted-foreground" data-testid="changes-workspace-empty">
            {showWorkspace
              ? history
                ? t(selected ? "thread.changes.workspace.emptyCommit" : "thread.changes.workspace.noCommits")
                : t("thread.changes.workspace.cleanUncommitted")
              : t("thread.sessionInfo.nothingYet")}
          </p>
        ) : visibleFiles.length === 0 ? (
          <p className="text-xs text-muted-foreground">{t("thread.changes.noMatches", { query: filter.trim() })}</p>
        ) : (
          displayedFiles.map((file) => (
            <ChangeFileCard
              key={file.key}
              file={file}
              expanded={isExpanded(file.key)}
              highlighted={highlightKey === file.key}
              cardRef={registerCard(file.key)}
              onToggle={() => toggleCard(file.key)}
              onOpenFile={onOpenFile}
              resolveJumpToTurn={showWorkspace ? undefined : resolveJumpToTurn}
              workspace={showWorkspace ? {
                historical: history,
                statusLabel: t("thread.changes.workspace.status." + (statusByPath.get(file.path) ?? "modified")),
                load: diffs.entries.get(file.path)?.load ?? "idle",
                onVisible: () => diffs.ensure(file.path),
                onRetry: () => diffs.ensure(file.path, true),
              } : undefined}
            />
          ))
        )}
        {showWorkspace && gitData?.truncated ? (
          <p className="text-[11px] text-muted-foreground" data-testid="changes-workspace-truncated">
            {t("thread.changes.workspace.truncated", { count: gitData.files.length })}
          </p>
        ) : null}
      </div>
    </div>
  );
}
