import { ChevronsDownUp, ChevronsUpDown, ListTree, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { splitFilePath } from "@/components/FileReferenceChip";
import { DiffPair } from "@/components/thread/activity/DiffPair";
import { ChangeFileCard, type ResolveJumpToTurn } from "@/components/thread/changes/ChangeFileCard";
import type { SessionFileChange, SessionFileChangeSummary } from "@/components/thread/session-file-changes";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useWorkspaceChanges, useWorkspaceFileDiffs } from "@/hooks/useWorkspaceChanges";
import type { WorkspaceChangeFile } from "@/lib/api";
import {
  useChangesScopePreference,
  writeChangesScopePreference,
  type ChangesScope,
} from "@/lib/changes-scope-preference";
import { cn } from "@/lib/utils";

/** Above this many files every card starts collapsed so a large session opens quickly. */
export const AUTO_COLLAPSE_FILE_COUNT = 30;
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

const SCOPE_OPTIONS: readonly ChangesScope[] = ["session", "uncommitted", "branch"];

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
  const preference = useChangesScopePreference();
  const sourceKey = workspaceSource?.sessionKey ?? null;
  const workspaceScope = preference.scope === "branch" ? "branch" : "uncommitted";
  const workspaceBase = workspaceScope === "branch" ? preference.base : null;
  const workspace = useWorkspaceChanges({
    token: workspaceSource?.token ?? "",
    sessionKey: sourceKey,
    scope: workspaceScope,
    base: workspaceBase,
    enabled: !!workspaceSource && !!sourceKey && workspaceSource.active,
    refreshKey: workspaceSource?.refreshKey,
  });
  const diffs = useWorkspaceFileDiffs({
    token: workspaceSource?.token ?? "",
    sessionKey: sourceKey,
    scope: workspaceScope,
    base: workspaceBase,
    revision: workspace.revision,
  });
  const gitData = workspace.data?.is_git ? workspace.data : null;
  // The scope control must not vanish while a scope switch is loading, so remember
  // what the last answer for this session said.
  const [gitKnown, setGitKnown] = useState<{ key: string | null; git: boolean }>({ key: null, git: false });
  useEffect(() => {
    if (workspace.data) setGitKnown({ key: sourceKey, git: workspace.data.is_git });
  }, [sourceKey, workspace.data]);
  const isGit = gitKnown.key === sourceKey && gitKnown.git;
  const scope: ChangesScope = isGit ? preference.scope : "session";
  const showWorkspace = scope !== "session";

  const sessionFiles = summary.files;
  const workspaceFiles = useMemo(
    () => (gitData?.files ?? []).map((file) => workspaceFileToChange(
      file,
      diffs.entries.get(file.path)?.result?.diff ?? undefined,
    )),
    [diffs.entries, gitData],
  );
  const files = showWorkspace ? workspaceFiles : sessionFiles;
  const totals = showWorkspace && gitData
    ? { added: gitData.totals.added, deleted: gitData.totals.deleted }
    : { added: summary.added, deleted: summary.deleted };
  const statusByPath = useMemo(
    () => new Map((gitData?.files ?? []).map((file) => [file.path, file.status] as const)),
    [gitData],
  );
  const [filter, setFilter] = useState("");
  const [indexOpen, setIndexOpen] = useState(false);
  // null follows the file count; the toolbar buttons set an explicit choice.
  const [defaultExpanded, setDefaultExpanded] = useState<boolean | null>(null);
  const [overrides, setOverrides] = useState<ReadonlyMap<string, boolean>>(() => new Map());
  const [highlightKey, setHighlightKey] = useState<string | null>(null);
  const cardRefs = useRef(new Map<string, HTMLElement>());
  const highlightTimer = useRef<number | null>(null);
  const handledReveal = useRef(-1);

  const startExpanded = defaultExpanded ?? files.length <= AUTO_COLLAPSE_FILE_COUNT;
  const isExpanded = (key: string) => overrides.get(key) ?? startExpanded;

  const query = filter.trim().toLowerCase();
  const visibleFiles = useMemo(
    () => (query ? files.filter((file) => file.path.toLowerCase().includes(query)) : files),
    [files, query],
  );

  useEffect(() => () => {
    if (highlightTimer.current !== null) window.clearTimeout(highlightTimer.current);
  }, []);

  const focusCard = useCallback((key: string) => {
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
    <div className="flex min-h-0 w-full min-w-0 flex-1 flex-col" data-testid="session-changes-panel">
      <div className="shrink-0 space-y-2 border-b border-border/60 px-3 py-2">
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
                  aria-pressed={scope === option}
                  className={cn(
                    "rounded-md px-2 py-1 text-[11.5px] font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40",
                    scope === option && "bg-background text-foreground shadow-sm",
                  )}
                  onClick={() => writeChangesScopePreference({ scope: option })}
                >
                  {t("thread.changes.scope." + option)}
                </button>
              ))}
            </div>
            {scope === "branch" && gitData ? (
              <select
                data-testid="changes-base-select"
                aria-label={t("thread.changes.scope.baseLabel")}
                value={workspaceBase ?? gitData.base_ref ?? ""}
                className="h-7 min-w-0 max-w-[10rem] truncate rounded-md border border-border/60 bg-background px-1.5 text-[11.5px] text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
                onChange={(event) => writeChangesScopePreference({ base: event.target.value || null })}
              >
                {(() => {
                  const current = workspaceBase ?? gitData.base_ref;
                  const names = current && !gitData.base_candidates.includes(current)
                    ? [current, ...gitData.base_candidates]
                    : gitData.base_candidates;
                  return names.length === 0 ? <option value="">{"—"}</option> : names.map((name) => (
                    <option key={name} value={name}>{name}</option>
                  ));
                })()}
              </select>
            ) : null}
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
        {indexOpen ? (
          <ul
            aria-label={t("thread.changes.fileIndex")}
            data-testid="change-file-index"
            className="scrollbar-thin max-h-40 divide-y divide-border/40 overflow-auto rounded-md border border-border/50"
          >
            {visibleFiles.map((file) => {
              const { directory, name } = splitFilePath(file.path);
              return (
                <li key={file.key}>
                  <button
                    type="button"
                    className="flex w-full min-w-0 items-center gap-2 px-2 py-1 text-left text-xs hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/40"
                    onClick={() => focusCard(file.key)}
                  >
                    <span className="min-w-0 flex-1 truncate">
                      <span className={cn("font-medium", file.removed && "line-through opacity-70")}>{name}</span>
                      {directory ? (
                        <span className="ms-1.5 text-[11px] text-muted-foreground/65">{directory.replace(/\/$/, "")}</span>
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
        className="scrollbar-thin scrollbar-track-transparent min-h-0 flex-1 space-y-2 overflow-auto overscroll-contain px-3 py-3"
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
        ) : showWorkspace && gitData && scope === "branch" && !gitData.base_ref ? (
          <p className="text-xs text-muted-foreground" data-testid="changes-workspace-no-base">
            {t("thread.changes.workspace.noBase")}
          </p>
        ) : files.length === 0 ? (
          <p className="text-xs text-muted-foreground" data-testid="changes-workspace-empty">
            {showWorkspace
              ? scope === "branch"
                ? t("thread.changes.workspace.cleanBranch", { base: gitData?.base_ref ?? "" })
                : t("thread.changes.workspace.cleanUncommitted")
              : t("thread.sessionInfo.nothingYet")}
          </p>
        ) : visibleFiles.length === 0 ? (
          <p className="text-xs text-muted-foreground">{t("thread.changes.noMatches", { query: filter.trim() })}</p>
        ) : (
          visibleFiles.map((file) => (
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
