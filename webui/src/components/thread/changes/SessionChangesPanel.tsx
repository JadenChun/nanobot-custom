import { ChevronsDownUp, ChevronsUpDown, ListTree } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { splitFilePath } from "@/components/FileReferenceChip";
import { DiffPair } from "@/components/thread/activity/DiffPair";
import { ChangeFileCard, type ResolveJumpToTurn } from "@/components/thread/changes/ChangeFileCard";
import type { SessionFileChangeSummary } from "@/components/thread/session-file-changes";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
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

export function SessionChangesPanel({
  summary,
  partial,
  reveal,
  onOpenFile,
  resolveJumpToTurn,
}: {
  summary: SessionFileChangeSummary;
  partial: boolean;
  reveal?: ChangesReveal | null;
  onOpenFile: (path: string) => void;
  resolveJumpToTurn?: ResolveJumpToTurn;
}) {
  const { t } = useTranslation("common");
  const { files } = summary;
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
        <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1">
          <span className="flex items-center gap-2 text-xs">
            <span className="font-medium">{t("thread.sessionInfo.filesChangedCount", { count: files.length })}</span>
            {summary.added || summary.deleted ? (
              <DiffPair added={summary.added} deleted={summary.deleted} />
            ) : null}
          </span>
          {partial ? (
            <span className="rounded-full bg-muted/65 px-2 py-0.5 text-[10.5px] text-muted-foreground">
              {t("thread.sessionInfo.loadedHistoryOnly")}
            </span>
          ) : null}
          <span className="ms-auto flex items-center gap-1">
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
        {files.length === 0 ? (
          <p className="text-xs text-muted-foreground">{t("thread.sessionInfo.nothingYet")}</p>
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
              resolveJumpToTurn={resolveJumpToTurn}
            />
          ))
        )}
      </div>
    </div>
  );
}
