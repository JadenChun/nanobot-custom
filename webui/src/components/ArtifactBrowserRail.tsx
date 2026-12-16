import { useEffect, useRef } from "react";
import { ChevronDown, ChevronLeft, ChevronRight, ChevronUp, Loader2 } from "lucide-react";
import { useTranslation } from "react-i18next";

import { ArtifactThumbnail } from "@/components/thread/ArtifactThumbnail";
import type { SessionArtifact } from "@/lib/types";
import { cn } from "@/lib/utils";

export type ArtifactBrowserOrientation = "vertical" | "horizontal";

interface ArtifactBrowserRailProps {
  artifacts: readonly SessionArtifact[];
  activeIndex: number;
  /** "vertical" sits beside the preview; "horizontal" is a filmstrip under it on narrow screens. */
  orientation: ArtifactBrowserOrientation;
  hasMore?: boolean;
  loadingMore?: boolean;
  onLoadMore?: () => void;
  onSelect: (artifact: SessionArtifact) => void;
  onPrevious?: () => void;
  onNext?: () => void;
}

const STEP_BUTTON_CLASS = cn(
  "inline-flex size-7 shrink-0 items-center justify-center rounded-md text-muted-foreground",
  "transition-colors hover:bg-muted hover:text-foreground disabled:pointer-events-none disabled:opacity-35",
  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
);

/** The session's artifacts next to a file preview, so each one can be opened large in turn. */
export function ArtifactBrowserRail({
  artifacts,
  activeIndex,
  orientation,
  hasMore = false,
  loadingMore = false,
  onLoadMore,
  onSelect,
  onPrevious,
  onNext,
}: ArtifactBrowserRailProps) {
  const { t } = useTranslation();
  const activeRef = useRef<HTMLButtonElement>(null);
  const vertical = orientation === "vertical";

  useEffect(() => {
    activeRef.current?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  }, [activeIndex, orientation]);

  const total = `${artifacts.length}${hasMore ? "+" : ""}`;
  const position = t("filePreview.artifactPosition", {
    current: activeIndex + 1,
    total,
    defaultValue: "{{current}} of {{total}}",
  });
  const previousLabel = t("filePreview.previousArtifact", { defaultValue: "Previous artifact" });
  const nextLabel = t("filePreview.nextArtifact", { defaultValue: "Next artifact" });
  const PreviousIcon = vertical ? ChevronUp : ChevronLeft;
  const NextIcon = vertical ? ChevronDown : ChevronRight;
  const previousButton = (
    <button
      type="button"
      className={STEP_BUTTON_CLASS}
      onClick={onPrevious}
      disabled={!onPrevious}
      aria-label={previousLabel}
      title={previousLabel}
    >
      <PreviousIcon className="size-4" aria-hidden />
    </button>
  );
  const nextButton = (
    <button
      type="button"
      className={STEP_BUTTON_CLASS}
      onClick={onNext}
      disabled={!onNext}
      aria-label={nextLabel}
      title={nextLabel}
    >
      <NextIcon className="size-4" aria-hidden />
    </button>
  );

  const items = artifacts.map((artifact, index) => {
    const active = index === activeIndex;
    return (
      <li key={artifact.id} className={cn(vertical ? "w-full" : "w-[4.75rem] shrink-0")}>
        <button
          ref={active ? activeRef : undefined}
          type="button"
          aria-current={active ? "true" : undefined}
          aria-label={artifact.title}
          title={artifact.path || artifact.title}
          onClick={() => onSelect(artifact)}
          className="group/rail block w-full rounded-md text-start focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <span
            className={cn(
              "relative block aspect-[4/3] w-full overflow-hidden rounded-md bg-muted/45 transition-shadow",
              active
                ? "ring-2 ring-primary"
                : "ring-1 ring-border/45 group-hover/rail:ring-2 group-hover/rail:ring-ring/40",
            )}
          >
            <ArtifactThumbnail artifact={artifact} compact iconClassName={vertical ? "size-5" : "size-4"} />
          </span>
          <span
            className={cn(
              "mt-1 block truncate leading-tight",
              vertical ? "text-[11px]" : "text-[10px]",
              active ? "font-medium text-foreground" : "text-muted-foreground",
            )}
          >
            {artifact.title}
          </span>
        </button>
      </li>
    );
  });

  const loadMore = hasMore && onLoadMore ? (
    <li className={cn(vertical ? "w-full" : "flex w-[4.75rem] shrink-0 items-center")}>
      <button
        type="button"
        disabled={loadingMore}
        onClick={onLoadMore}
        className="flex h-8 w-full items-center justify-center rounded-md text-[11px] text-muted-foreground hover:bg-muted hover:text-foreground disabled:opacity-60"
      >
        {loadingMore ? (
          <Loader2 className="size-3.5 animate-spin motion-reduce:animate-none" aria-hidden />
        ) : (
          t("thread.sessionInfo.loadMoreArtifacts", { defaultValue: "Load more" })
        )}
      </button>
    </li>
  ) : null;

  const label = t("filePreview.artifactList", { defaultValue: "Artifacts" });
  if (vertical) {
    return (
      <nav
        aria-label={label}
        data-testid="file-preview-artifact-rail"
        className="flex w-44 shrink-0 flex-col border-r border-border/60 bg-muted/10"
      >
        <div className="flex h-10 shrink-0 items-center gap-1 pl-3 pr-1.5">
          <span className="min-w-0 flex-1 truncate text-[11.5px] font-medium text-muted-foreground">
            {label}
            <span className="ml-1.5 tabular-nums text-muted-foreground/70">{position}</span>
          </span>
          {previousButton}
          {nextButton}
        </div>
        <ul className="scrollbar-thin min-h-0 flex-1 space-y-2.5 overflow-y-auto overscroll-contain px-2.5 pb-3 pt-0.5">
          {items}
          {loadMore}
        </ul>
      </nav>
    );
  }
  return (
    <nav
      aria-label={label}
      data-testid="file-preview-artifact-strip"
      className="flex shrink-0 items-center gap-1 border-t border-border/60 bg-muted/10 px-1 py-2"
    >
      {previousButton}
      {/* w-0 keeps the thumbnails' total width from widening the panel; the strip scrolls instead. */}
      <ul className="scrollbar-thin flex w-0 min-w-0 flex-1 gap-2 overflow-x-auto overscroll-contain px-1 pb-0.5 pt-0.5">
        {items}
        {loadMore}
      </ul>
      {nextButton}
      <span className="sr-only">{position}</span>
    </nav>
  );
}
