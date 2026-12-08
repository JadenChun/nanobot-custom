import { ChevronRight, ExternalLink } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { splitFilePath } from "@/components/FileReferenceChip";
import { DiffPair } from "@/components/thread/activity/DiffPair";
import { FileUnifiedDiff } from "@/components/thread/activity/FileUnifiedDiff";
import type { SessionFileChange, SessionFileEdit } from "@/components/thread/session-file-changes";
import { hasRenderableFileDiff } from "@/lib/file-diff";
import { cn } from "@/lib/utils";

/** Edit bodies this far outside the scroll viewport are not rendered yet. */
const NEAR_VIEWPORT_MARGIN = "600px 0px";
const ESTIMATED_EDIT_HEIGHT_PX = 96;

/**
 * True once the element has come near the viewport, and stays true after.
 * Without IntersectionObserver (tests, very old webviews) it renders at once.
 */
function useNearViewport(enabled: boolean) {
  const ref = useRef<HTMLDivElement>(null);
  const [near, setNear] = useState(() => typeof IntersectionObserver === "undefined");
  useEffect(() => {
    if (!enabled || near) return;
    const element = ref.current;
    if (!element || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) setNear(true);
      },
      { rootMargin: NEAR_VIEWPORT_MARGIN },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [enabled, near]);
  return { ref, near };
}

export type ResolveJumpToTurn = (edit: SessionFileEdit) => (() => void) | null;

function Notice({ children, testId }: { children: string; testId: string }) {
  return (
    <p
      data-testid={testId}
      className="rounded-md border border-border/45 bg-muted/35 px-2 py-1.5 text-[11px] text-muted-foreground"
    >
      {children}
    </p>
  );
}

function EditSection({
  edit,
  index,
  total,
  canOpenFile,
  onOpenFile,
  previewPath,
  jump,
}: {
  edit: SessionFileEdit;
  index: number;
  total: number;
  canOpenFile: boolean;
  onOpenFile: (path: string) => void;
  previewPath: string;
  jump: (() => void) | null;
}) {
  const { t } = useTranslation("common");
  const renderable = hasRenderableFileDiff(edit.diff);
  return (
    <section
      data-testid="change-edit"
      aria-label={t("thread.changes.editOf", { index, total })}
      className="min-w-0"
    >
      <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 px-3 py-1 text-[11px] text-muted-foreground">
        <span className="font-medium">{t("thread.changes.editOf", { index, total })}</span>
        {!edit.binary && (edit.added || edit.deleted) ? (
          <span><DiffPair added={edit.added} deleted={edit.deleted} /></span>
        ) : null}
        {jump ? (
          <button
            type="button"
            data-testid="change-edit-jump"
            className="rounded px-1 py-0.5 font-medium underline-offset-2 hover:bg-muted/65 hover:text-foreground hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
            onClick={jump}
          >
            {t("thread.changes.jumpToTurn")}
          </button>
        ) : null}
      </div>
      <div className="space-y-1.5 px-2 pb-2">
        {edit.removed ? <Notice testId="change-edit-removed">{t("thread.changes.removed")}</Notice> : null}
        {edit.binary ? (
          <Notice testId="change-edit-binary">{t("thread.changes.binary")}</Notice>
        ) : renderable ? (
          <FileUnifiedDiff
            diff={edit.diff!}
            collapsed={false}
            previewPath={previewPath}
            onOpenFilePreview={canOpenFile ? onOpenFile : undefined}
          />
        ) : edit.diff?.truncated ? (
          <Notice testId="change-edit-truncated">{t("thread.changes.diffTruncated")}</Notice>
        ) : (
          <Notice testId="change-edit-no-diff">{t("thread.changes.noDiff")}</Notice>
        )}
      </div>
    </section>
  );
}

export function ChangeFileCard({
  file,
  expanded,
  highlighted,
  cardRef,
  onToggle,
  onOpenFile,
  resolveJumpToTurn,
}: {
  file: SessionFileChange;
  expanded: boolean;
  highlighted: boolean;
  cardRef: (element: HTMLElement | null) => void;
  onToggle: () => void;
  onOpenFile: (path: string) => void;
  resolveJumpToTurn?: ResolveJumpToTurn;
}) {
  const { t } = useTranslation("common");
  const { directory, name } = splitFilePath(file.path);
  const cleanDirectory = directory ? directory.replace(/\/$/, "") : "";
  const { ref: bodyRef, near } = useNearViewport(expanded);
  const canOpenFile = !file.removed;

  return (
    <section
      ref={cardRef}
      data-testid="change-file-card"
      data-file-key={file.key}
      data-highlighted={highlighted ? "true" : undefined}
      aria-label={file.path}
      className={cn(
        "scroll-mt-1 rounded-lg border border-border/60 bg-card/30 transition-shadow duration-300",
        highlighted && "ring-2 ring-primary/45",
      )}
    >
      <header
        className={cn(
          "sticky top-0 z-10 flex min-w-0 items-center gap-1 bg-background/95 px-1 py-1 backdrop-blur supports-[backdrop-filter]:bg-background/85",
          expanded ? "rounded-t-lg border-b border-border/50" : "rounded-lg",
        )}
      >
        <button
          type="button"
          aria-expanded={expanded}
          aria-label={expanded
            ? t("thread.changes.collapseFile", { path: file.path })
            : t("thread.changes.expandFile", { path: file.path })}
          title={file.path}
          className="group flex min-w-0 flex-1 items-center gap-1.5 rounded-md px-1.5 py-1 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40 hover:bg-muted/50"
          onClick={onToggle}
        >
          <ChevronRight
            className={cn("size-3.5 shrink-0 text-muted-foreground transition-transform", expanded && "rotate-90")}
            aria-hidden
          />
          <span className="flex min-w-0 flex-1 flex-col">
            <span className={cn("truncate text-[12.5px] font-medium", file.removed && "line-through opacity-70")}>
              {name}
            </span>
            {cleanDirectory ? (
              <span className="truncate text-[11px] leading-tight text-muted-foreground/65">{cleanDirectory}</span>
            ) : null}
          </span>
        </button>
        <span className="flex shrink-0 items-center gap-2 text-[11px] text-muted-foreground">
          {file.removed ? (
            <span>{t("thread.sessionInfo.fileRemoved")}</span>
          ) : file.binary ? (
            <span>{t("thread.sessionInfo.fileBinary")}</span>
          ) : (
            <DiffPair added={file.added} deleted={file.deleted} />
          )}
          <span className="tabular-nums">{t("thread.changes.editCount", { count: file.edits.length })}</span>
        </span>
        {canOpenFile ? (
          <button
            type="button"
            data-testid="change-file-open"
            aria-label={t("thread.sessionInfo.openFile", { path: file.path })}
            title={t("thread.changes.openFile")}
            className="inline-flex h-7 shrink-0 items-center gap-1 rounded-md px-2 text-[11px] font-medium text-muted-foreground hover:bg-muted/60 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
            onClick={() => onOpenFile(file.previewPath)}
          >
            <ExternalLink className="size-3" aria-hidden />
            <span className="hidden sm:inline">{t("thread.changes.openFile")}</span>
          </button>
        ) : null}
      </header>
      {expanded ? (
        <div ref={bodyRef} data-testid="change-file-body" className="divide-y divide-border/40 py-1">
          {near ? (
            file.edits.map((edit, index) => (
              <EditSection
                key={edit.callId + ":" + index}
                edit={edit}
                index={index + 1}
                total={file.edits.length}
                canOpenFile={canOpenFile}
                onOpenFile={onOpenFile}
                previewPath={file.previewPath}
                jump={resolveJumpToTurn?.(edit) ?? null}
              />
            ))
          ) : (
            <div style={{ minHeight: file.edits.length * ESTIMATED_EDIT_HEIGHT_PX }} aria-hidden />
          )}
        </div>
      ) : null}
    </section>
  );
}
