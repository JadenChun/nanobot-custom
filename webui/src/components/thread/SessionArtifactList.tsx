import { useMemo, useState } from "react";
import {
  ChevronRight,
  CornerDownLeft,
  FileText,
  Film,
  Image as ImageIcon,
  Layers,
  ListChecks,
  Music,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import { splitFilePath } from "@/components/FileReferenceChip";
import { Button } from "@/components/ui/button";
import { useMediaSource } from "@/lib/mobile-media";
import type { SessionArtifact, SessionArtifactKind } from "@/lib/types";
import { cn } from "@/lib/utils";

const ARTIFACT_PREVIEW_LIMIT = 3;

export interface SessionArtifactsListProps {
  artifacts: readonly SessionArtifact[];
  total: number;
  counts?: Partial<Record<SessionArtifactKind, number>>;
  hasMore?: boolean;
  loadingMore?: boolean;
  onLoadMore?: () => void;
  onOpenArtifact: (artifact: SessionArtifact) => void;
  onReferenceArtifact?: (artifact: SessionArtifact) => void;
  /** When provided, renders the compact preview variant for SessionSummaryCard. */
  onViewAll?: () => void;
}

type KindFilter = "all" | SessionArtifactKind;

export function SessionArtifactIcon({
  artifact,
  className = "size-3.5",
}: {
  artifact: Pick<SessionArtifact, "kind" | "mime">;
  className?: string;
}) {
  if (artifact.kind === "plan") {
    return <ListChecks className={cn(className, "shrink-0 text-muted-foreground")} aria-hidden />;
  }
  if (artifact.kind === "media") {
    if (artifact.mime.startsWith("video/")) {
      return <Film className={cn(className, "shrink-0 text-muted-foreground")} aria-hidden />;
    }
    if (artifact.mime.startsWith("audio/")) {
      return <Music className={cn(className, "shrink-0 text-muted-foreground")} aria-hidden />;
    }
    return <ImageIcon className={cn(className, "shrink-0 text-muted-foreground")} aria-hidden />;
  }
  return <FileText className={cn(className, "shrink-0 text-muted-foreground")} aria-hidden />;
}

function ArtifactLeadingVisual({
  artifact,
  compact,
}: {
  artifact: SessionArtifact;
  compact: boolean;
}) {
  const isImageThumb = artifact.kind === "media" && artifact.mime.startsWith("image/") && !!artifact.url;
  const media = useMediaSource(isImageThumb ? artifact.url ?? undefined : undefined);

  if (isImageThumb && media.src) {
    return (
      <img
        src={media.src}
        alt=""
        aria-hidden
        loading="lazy"
        className={cn(
          "shrink-0 rounded object-cover ring-1 ring-border/50",
          compact ? "size-4" : "size-8 rounded-md",
        )}
      />
    );
  }
  if (compact) {
    return <SessionArtifactIcon artifact={artifact} className="size-3.5" />;
  }
  return (
    <span className="grid size-8 shrink-0 place-items-center rounded-md bg-muted/55 ring-1 ring-border/40">
      <SessionArtifactIcon artifact={artifact} className="size-4" />
    </span>
  );
}

export function SessionArtifactList({
  artifacts,
  total,
  counts,
  hasMore = false,
  loadingMore = false,
  onLoadMore,
  onOpenArtifact,
  onReferenceArtifact,
  onViewAll,
}: SessionArtifactsListProps) {
  const { t } = useTranslation("common");
  const compact = Boolean(onViewAll);
  const [filter, setFilter] = useState<KindFilter>("all");

  const effectiveCounts = useMemo<Record<SessionArtifactKind, number>>(() => {
    if (counts) {
      return {
        plan: counts.plan ?? 0,
        document: counts.document ?? 0,
        media: counts.media ?? 0,
      };
    }
    const derived = { plan: 0, document: 0, media: 0 };
    for (const item of artifacts) derived[item.kind] += 1;
    return derived;
  }, [artifacts, counts]);

  const effectiveTotal = total || artifacts.length;
  const activeFilter: KindFilter = !compact && filter !== "all" && effectiveCounts[filter] > 0
    ? filter
    : "all";

  const filtered = useMemo(() => {
    if (compact) return artifacts.slice(0, ARTIFACT_PREVIEW_LIMIT);
    if (activeFilter === "all") return artifacts;
    return artifacts.filter((item) => item.kind === activeFilter);
  }, [activeFilter, artifacts, compact]);

  if (!artifacts.length) return null;

  const presentKinds = (["plan", "document", "media"] as const).filter(
    (kind) => effectiveCounts[kind] > 0,
  );
  const showFilterPills = !compact && presentKinds.length > 1;
  const hasMoreInCard = compact && (effectiveTotal > ARTIFACT_PREVIEW_LIMIT || artifacts.length > ARTIFACT_PREVIEW_LIMIT);

  const kindLabel = (kind: SessionArtifactKind) => {
    if (kind === "plan") return t("thread.sessionInfo.artifactKindPlan", { defaultValue: "Plan" });
    if (kind === "media") return t("thread.sessionInfo.artifactKindMedia", { defaultValue: "Media" });
    return t("thread.sessionInfo.artifactKindDocument", { defaultValue: "Document" });
  };

  return (
    <section
      className="space-y-1.5 border-t border-border/45 pt-2.5 first:border-t-0 first:pt-0"
      aria-label={t("thread.sessionInfo.artifactsCount", {
        count: effectiveTotal,
        defaultValue: "Artifacts ({{count}})",
      })}
    >
      <div className={cn("flex items-center justify-between gap-2", compact && "px-1.5")}>
        <h3 className="flex min-w-0 items-center gap-1.5 text-[12.5px] font-medium text-foreground">
          <Layers className="size-3.5 shrink-0 text-muted-foreground/80" aria-hidden />
          <span className="truncate">
            {t("thread.sessionInfo.artifacts", { defaultValue: "Artifacts" })}
          </span>
        </h3>
        <span className="rounded-full bg-muted/65 px-2 py-0.5 text-[10.5px] tabular-nums text-muted-foreground">
          {t("thread.sessionInfo.count", { count: effectiveTotal })}
        </span>
      </div>

      {showFilterPills ? (
        <div className="flex flex-wrap items-center gap-1 pt-0.5" role="group" aria-label={t("thread.sessionInfo.filterArtifacts", { defaultValue: "Filter artifacts" })}>
          {(["all", ...presentKinds] as const).map((option) => {
            const label = option === "all"
              ? t("thread.sessionInfo.filterAll", { defaultValue: "All" })
              : option === "plan"
                ? t("thread.sessionInfo.filterPlans", { defaultValue: "Plans" })
                : option === "document"
                  ? t("thread.sessionInfo.filterDocs", { defaultValue: "Docs" })
                  : t("thread.sessionInfo.filterMedia", { defaultValue: "Media" });
            const selected = activeFilter === option;
            return (
              <button
                key={option}
                type="button"
                aria-pressed={selected}
                onClick={() => setFilter(option)}
                className={cn(
                  "rounded-full px-2.5 py-0.5 text-[11px] font-medium transition-colors",
                  selected
                    ? "bg-accent text-foreground"
                    : "bg-muted/45 text-muted-foreground hover:bg-muted/75 hover:text-foreground",
                )}
              >
                {label}
              </button>
            );
          })}
        </div>
      ) : null}

      <ul className="space-y-0.5">
        {filtered.map((artifact) => {
          const { directory } = splitFilePath(artifact.path);
          const cleanDirectory = directory ? directory.replace(/\/$/, "") : "";
          const openLabel = t("thread.sessionInfo.openArtifact", {
            title: artifact.title,
            defaultValue: "Open {{title}}",
          });
          const referenceLabel = t("thread.sessionInfo.referenceArtifact", {
            title: artifact.title,
            defaultValue: "Reference {{title}} in chat",
          });
          return (
            <li
              key={artifact.id}
              title={artifact.path}
              className="group/artifact flex min-w-0 items-center gap-1 rounded-lg transition-colors hover:bg-muted/50"
            >
              <button
                type="button"
                aria-label={openLabel}
                onClick={() => onOpenArtifact(artifact)}
                className={cn(
                  "flex min-w-0 flex-1 items-center gap-2 rounded-lg text-start focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40",
                  compact ? "min-h-7 px-1.5 py-1" : "px-2 py-1.5",
                )}
              >
                <ArtifactLeadingVisual artifact={artifact} compact={compact} />
                <div className="min-w-0 flex-1">
                  <div className="truncate text-[12.5px] font-medium leading-snug text-foreground">
                    {artifact.title}
                  </div>
                  {!compact ? (
                    <div className="flex min-w-0 items-center gap-1.5 text-[11px] leading-tight text-muted-foreground/75">
                      <span className="shrink-0">{kindLabel(artifact.kind)}</span>
                      {cleanDirectory ? (
                        <>
                          <span aria-hidden className="text-muted-foreground/45">·</span>
                          <span className="truncate">{cleanDirectory}</span>
                        </>
                      ) : null}
                    </div>
                  ) : null}
                </div>
              </button>
              {onReferenceArtifact ? (
                <button
                  type="button"
                  aria-label={referenceLabel}
                  title={referenceLabel}
                  onClick={() => onReferenceArtifact(artifact)}
                  className={cn(
                    "mr-1 flex size-6 shrink-0 items-center justify-center rounded-md text-muted-foreground/75 transition-opacity",
                    "hover:bg-accent/70 hover:text-foreground focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40",
                    compact
                      ? "opacity-0 group-hover/artifact:opacity-100 group-focus-within/artifact:opacity-100 [@media(hover:none)]:opacity-100"
                      : "opacity-75 group-hover/artifact:opacity-100",
                  )}
                >
                  <CornerDownLeft className="size-3.5" aria-hidden />
                </button>
              ) : null}
            </li>
          );
        })}
      </ul>

      {hasMoreInCard && onViewAll ? (
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="h-7 w-full justify-between px-1.5 text-[11.5px] text-muted-foreground"
          onClick={onViewAll}
        >
          {t("thread.sessionInfo.viewAllArtifacts", { defaultValue: "View all artifacts" })}
          <ChevronRight className="size-3 shrink-0 rtl:rotate-180" aria-hidden />
        </Button>
      ) : null}

      {!compact && hasMore && onLoadMore ? (
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={loadingMore}
          className="h-7 w-full text-[11.5px] text-muted-foreground"
          onClick={onLoadMore}
        >
          {loadingMore
            ? t("common.loading", { defaultValue: "Loading..." })
            : t("thread.sessionInfo.loadMoreArtifacts", { defaultValue: "Load more" })}
        </Button>
      ) : null}
    </section>
  );
}
