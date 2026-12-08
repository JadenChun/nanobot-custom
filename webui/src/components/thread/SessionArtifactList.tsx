import { useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  ChevronRight,
  Copy,
  CornerDownLeft,
  FileText,
  Film,
  Image as ImageIcon,
  Layers,
  ListChecks,
  Music,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { copyTextToClipboard } from "@/lib/clipboard";
import { relativeTime } from "@/lib/format";
import { useMediaSource } from "@/lib/mobile-media";
import type { SessionArtifact, SessionArtifactKind } from "@/lib/types";
import { cn } from "@/lib/utils";

/** Document and plan rows kept in the summary's compact view. */
const ARTIFACT_PREVIEW_LIMIT = 3;
/** Media thumbnails shown in the summary's compact strip before "+N". */
const ARTIFACT_STRIP_LIMIT = 4;
const COPIED_RESET_MS = 1_600;
const PATH_TAIL_CHARS = 16;
const PATH_BASENAME_MAX_CHARS = 36;

export interface SessionArtifactsListProps {
  artifacts: readonly SessionArtifact[];
  total: number;
  counts?: Partial<Record<SessionArtifactKind, number>>;
  hasMore?: boolean;
  loadingMore?: boolean;
  onLoadMore?: () => void;
  onOpenArtifact: (artifact: SessionArtifact) => void;
  onReferenceArtifact?: (artifact: SessionArtifact) => void;
  /** Returns a way to scroll the chat to the turn that made the artifact, or null when it is out of reach. */
  resolveJumpToTurn?: (artifact: SessionArtifact) => (() => void) | null;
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

/** A path that keeps its file name visible: the middle is cut, not the end. */
function MiddleTruncatedPath({ value, className }: { value: string; className?: string }) {
  if (value.length <= PATH_TAIL_CHARS + 8) {
    return <span className={cn("truncate", className)}>{value}</span>;
  }
  // Keep "/file-name.ext" whole when it is reasonably short; otherwise the last few characters.
  const lastSlash = value.lastIndexOf("/");
  const baseName = lastSlash > 0 ? value.slice(lastSlash) : "";
  const tailLength = baseName && baseName.length <= PATH_BASENAME_MAX_CHARS ? baseName.length : PATH_TAIL_CHARS;
  return (
    <span className={cn("flex min-w-0", className)}>
      <span className="truncate">{value.slice(0, -tailLength)}</span>
      <span className="shrink-0">{value.slice(-tailLength)}</span>
    </span>
  );
}

function ArtifactThumbButton({
  artifact,
  onOpen,
}: {
  artifact: SessionArtifact;
  onOpen: (artifact: SessionArtifact) => void;
}) {
  const { t } = useTranslation("common");
  const isImage = artifact.mime.startsWith("image/") && !!artifact.url;
  const media = useMediaSource(isImage ? artifact.url ?? undefined : undefined);
  return (
    <button
      type="button"
      aria-label={t("thread.sessionInfo.openArtifact", { title: artifact.title, defaultValue: "Open {{title}}" })}
      title={artifact.title}
      onClick={() => onOpen(artifact)}
      className="grid size-10 shrink-0 place-items-center overflow-hidden rounded-md bg-muted/55 ring-1 ring-border/45 transition-shadow hover:ring-2 hover:ring-ring/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/60"
    >
      {isImage && media.src ? (
        <img src={media.src} alt="" aria-hidden loading="lazy" className="size-full object-cover" />
      ) : (
        <SessionArtifactIcon artifact={artifact} className="size-4" />
      )}
    </button>
  );
}

function CopyPathButton({ artifact }: { artifact: SessionArtifact }) {
  const { t } = useTranslation("common");
  const [copied, setCopied] = useState(false);
  const timer = useRef<number | null>(null);
  useEffect(() => () => {
    if (timer.current !== null) window.clearTimeout(timer.current);
  }, []);
  const label = t("thread.sessionInfo.copyArtifactPath", {
    title: artifact.title,
    defaultValue: "Copy path of {{title}}",
  });
  return (
    <button
      type="button"
      aria-label={copied ? t("thread.sessionInfo.artifactPathCopied", { defaultValue: "Path copied" }) : label}
      title={copied ? t("thread.sessionInfo.artifactPathCopied", { defaultValue: "Path copied" }) : label}
      onClick={() => {
        void copyTextToClipboard(artifact.path || artifact.previewPath).then((ok) => {
          if (!ok) return;
          setCopied(true);
          if (timer.current !== null) window.clearTimeout(timer.current);
          timer.current = window.setTimeout(() => setCopied(false), COPIED_RESET_MS);
        });
      }}
      className="inline-flex size-5 shrink-0 items-center justify-center rounded text-muted-foreground/75 hover:bg-accent/70 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
    >
      {copied ? <Check className="size-3" aria-hidden /> : <Copy className="size-3" aria-hidden />}
    </button>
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
  resolveJumpToTurn,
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

  const stripItems = useMemo(
    () => (compact ? artifacts.filter((item) => item.kind === "media").slice(0, ARTIFACT_STRIP_LIMIT) : []),
    [artifacts, compact],
  );
  const filtered = useMemo(() => {
    if (compact) return artifacts.filter((item) => item.kind !== "media").slice(0, ARTIFACT_PREVIEW_LIMIT);
    if (activeFilter === "all") return artifacts;
    return artifacts.filter((item) => item.kind === activeFilter);
  }, [activeFilter, artifacts, compact]);

  if (!artifacts.length) return null;

  const presentKinds = (["plan", "document", "media"] as const).filter(
    (kind) => effectiveCounts[kind] > 0,
  );
  const showFilterPills = !compact && presentKinds.length > 1;
  const hiddenMedia = Math.max(0, effectiveCounts.media - stripItems.length);
  const hasMoreInCard = compact && (
    effectiveTotal > stripItems.length + filtered.length || artifacts.length > stripItems.length + filtered.length
  );
  const sourceLabel = (source: SessionArtifact["source"]) => {
    if (source === "explicit") return t("thread.sessionInfo.artifactSourceExplicit", { defaultValue: "Shared by the assistant" });
    if (source === "media_tool") return t("thread.sessionInfo.artifactSourceMediaTool", { defaultValue: "Generated in this chat" });
    return t("thread.sessionInfo.artifactSourceInferred", { defaultValue: "Created in this chat" });
  };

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

      {stripItems.length ? (
        <div data-testid="artifact-thumbnail-strip" className="flex flex-wrap items-center gap-1.5 px-1.5 py-0.5">
          {stripItems.map((artifact) => (
            <ArtifactThumbButton key={artifact.id} artifact={artifact} onOpen={onOpenArtifact} />
          ))}
          {hiddenMedia > 0 && onViewAll ? (
            <button
              type="button"
              aria-label={t("thread.sessionInfo.moreMediaArtifacts", {
                count: hiddenMedia,
                defaultValue: "View {{count}} more media",
              })}
              onClick={onViewAll}
              className="grid size-10 shrink-0 place-items-center rounded-md bg-muted/55 text-[11.5px] font-medium tabular-nums text-muted-foreground ring-1 ring-border/45 hover:bg-muted/80 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/60"
            >
              +{hiddenMedia}
            </button>
          ) : null}
        </div>
      ) : null}

      <ul className="space-y-0.5">
        {filtered.map((artifact) => {
          const jump = !compact ? resolveJumpToTurn?.(artifact) ?? null : null;
          const when = relativeTime(artifact.updatedAt || artifact.createdAt);
          const pathText = artifact.path || artifact.previewPath;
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
              title={compact ? artifact.path : undefined}
              className="group/artifact min-w-0 rounded-lg transition-colors hover:bg-muted/50"
            >
              <div className="flex min-w-0 items-center gap-1">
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
                    {!compact && pathText ? (
                      <MiddleTruncatedPath
                        value={pathText}
                        className="font-mono text-[10.5px] leading-tight text-muted-foreground/80"
                      />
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
              </div>
              {!compact ? (
                <div
                  data-testid="artifact-provenance"
                  className="flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-0.5 pb-1.5 pl-[3.25rem] pr-2 text-[11px] leading-tight text-muted-foreground/80"
                >
                  <span>{kindLabel(artifact.kind)}</span>
                  <span aria-hidden className="text-muted-foreground/45">·</span>
                  <span>{sourceLabel(artifact.source)}</span>
                  {when ? (
                    <>
                      <span aria-hidden className="text-muted-foreground/45">·</span>
                      <span>{when}</span>
                    </>
                  ) : null}
                  {jump ? (
                    <button
                      type="button"
                      data-testid="artifact-jump"
                      className="rounded px-1 py-0.5 font-medium underline-offset-2 hover:bg-muted/65 hover:text-foreground hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
                      onClick={jump}
                    >
                      {t("thread.changes.jumpToTurn")}
                    </button>
                  ) : null}
                  <CopyPathButton artifact={artifact} />
                </div>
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
