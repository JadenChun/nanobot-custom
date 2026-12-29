import { useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  ChevronRight,
  Copy,
  CornerDownLeft,
  Ellipsis,
  Film,
  Layers,
  LocateFixed,
  Music,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import { PreviewHeading } from "@/components/thread/summary/PreviewHeading";
import {
  DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Button } from "@/components/ui/button";
import { copyTextToClipboard } from "@/lib/clipboard";
import { relativeTime } from "@/lib/format";
import {
  ArtifactThumbnail,
  SessionArtifactIcon,
  artifactHasVisualPreview,
  artifactMediaKind,
} from "@/components/thread/ArtifactThumbnail";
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
  filter?: KindFilter;
  onFilterChange?: (filter: KindFilter) => void;
  filterLoading?: boolean;
  onRetryFilter?: () => void;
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

export { SessionArtifactIcon } from "@/components/thread/ArtifactThumbnail";

function ArtifactLeadingVisual({
  artifact,
  compact,
}: {
  artifact: SessionArtifact;
  compact: boolean;
}) {
  if (artifactHasVisualPreview(artifact)) {
    return (
      <span
        className={cn(
          "relative shrink-0 overflow-hidden bg-muted/55 ring-1 ring-border/50",
          compact ? "size-4 rounded" : "size-8 rounded-md",
        )}
      >
        <ArtifactThumbnail artifact={artifact} compact />
      </span>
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
  return (
    <button
      type="button"
      aria-label={t("thread.sessionInfo.openArtifact", { title: artifact.title, defaultValue: "Open {{title}}" })}
      title={artifact.title}
      onClick={() => onOpen(artifact)}
      className="relative size-12 shrink-0 overflow-hidden rounded-md bg-muted/55 ring-1 ring-border/45 transition-shadow hover:ring-2 hover:ring-ring/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/60"
    >
      <ArtifactThumbnail artifact={artifact} compact />
    </button>
  );
}

function useCopyPath(artifact: SessionArtifact) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<number | null>(null);
  useEffect(() => () => {
    if (timer.current !== null) window.clearTimeout(timer.current);
  }, []);
  const copy = async () => {
    if (!await copyTextToClipboard(artifact.path || artifact.previewPath)) return;
    setCopied(true);
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setCopied(false), COPIED_RESET_MS);
  };
  return { copied, copy };
}

function CopyPathButton({ artifact }: { artifact: SessionArtifact }) {
  const { t } = useTranslation("common");
  const { copied, copy } = useCopyPath(artifact);
  const label = t("thread.sessionInfo.copyArtifactPath", {
    title: artifact.title,
    defaultValue: "Copy path of {{title}}",
  });
  return (
    <button
      type="button"
      aria-label={copied ? t("thread.sessionInfo.artifactPathCopied", { defaultValue: "Path copied" }) : label}
      title={copied ? t("thread.sessionInfo.artifactPathCopied", { defaultValue: "Path copied" }) : label}
      onClick={copy}
      className="inline-flex size-5 shrink-0 items-center justify-center rounded text-muted-foreground/75 hover:bg-accent/70 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
    >
      {copied ? <Check className="size-3" aria-hidden /> : <Copy className="size-3" aria-hidden />}
    </button>
  );
}

function MediaKindLabel({ artifact }: { artifact: SessionArtifact }) {
  const { t } = useTranslation("common");
  const media = artifactMediaKind(artifact);
  const label = media === "video"
    ? t("thread.sessionInfo.artifactKindVideo", { defaultValue: "Video" })
    : media === "audio"
      ? t("thread.sessionInfo.artifactKindAudio", { defaultValue: "Audio" })
      : t("thread.sessionInfo.artifactKindImage", { defaultValue: "Image" });
  if (media === "image") {
    return <span className="sr-only">{label}</span>;
  }
  const Icon = media === "video" ? Film : Music;
  return (
    <span className="pointer-events-none absolute bottom-1.5 left-1.5 inline-flex items-center gap-1 rounded-full bg-black/60 px-1.5 py-0.5 text-[10px] font-medium leading-none text-white">
      <Icon className="size-2.5" aria-hidden />
      {label}
    </span>
  );
}

/** One media artifact in the full list: a large preview that opens it, its name, and when it was made. */
function ArtifactMediaTile({
  artifact,
  onOpen,
  onReference,
  jump,
}: {
  artifact: SessionArtifact;
  onOpen: (artifact: SessionArtifact) => void;
  onReference?: (artifact: SessionArtifact) => void;
  jump: (() => void) | null;
}) {
  const { t } = useTranslation("common");
  const when = relativeTime(artifact.updatedAt || artifact.createdAt);
  const openLabel = t("thread.sessionInfo.openArtifact", { title: artifact.title, defaultValue: "Open {{title}}" });
  const { copied, copy } = useCopyPath(artifact);
  const jumpLabel = t("thread.changes.jumpToTurn");
  return (
    <li className="min-w-0" title={artifact.path || artifact.previewPath}>
      <div className="relative">
        <button
          type="button"
          aria-label={openLabel}
          onClick={() => onOpen(artifact)}
          className="relative block aspect-[4/3] w-full overflow-hidden rounded-lg bg-muted/45 ring-1 ring-border/45 transition-shadow hover:ring-2 hover:ring-ring/45 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/60"
        >
          <ArtifactThumbnail artifact={artifact} iconClassName="size-6" />
          <MediaKindLabel artifact={artifact} />
        </button>
      </div>
      <div className="flex min-w-0 items-center gap-1">
        <div className="min-w-0 flex-1 py-1">
          <div className="truncate text-xs font-medium">{artifact.title}</div>
          <div className="truncate text-[11px] text-muted-foreground">
            {copied ? <span role="status">{t("thread.sessionInfo.artifactPathCopied")}</span> : when}
          </div>
        </div>
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <button
              type="button"
              aria-label={t("projects.card.more", { name: artifact.title })}
              className="grid size-8 shrink-0 place-items-center rounded-lg text-muted-foreground hover:bg-muted data-[state=open]:bg-muted [@media(pointer:coarse)]:size-11"
            >
              <Ellipsis className="size-4" aria-hidden />
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="[@media(pointer:coarse)]:[&_[role=menuitem]]:min-h-11">
            {onReference && (
              <DropdownMenuItem onSelect={() => onReference(artifact)}>
                <CornerDownLeft className="size-4" aria-hidden />
                {t("thread.sessionInfo.referenceInChat")}
              </DropdownMenuItem>
            )}
            {jump && (
              <DropdownMenuItem onSelect={jump}>
                <LocateFixed className="size-4" aria-hidden />
                {jumpLabel}
              </DropdownMenuItem>
            )}
            <DropdownMenuItem onSelect={() => void copy()}>
              <Copy className="size-4" aria-hidden />
              {t("thread.generatedAssets.copyPath")}
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
    </li>
  );
}

export function SessionArtifactList({
  artifacts,
  total,
  counts,
  filter: controlledFilter,
  onFilterChange,
  filterLoading,
  onRetryFilter,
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
  const [localFilter, setLocalFilter] = useState<KindFilter>("all");
  const filter = controlledFilter ?? localFilter;
  const setFilter = onFilterChange ?? setLocalFilter;
  const viewMedia = () => {
    setFilter("media");
    onViewAll?.();
  };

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
  // The full list shows media as a gallery of large previews above the file rows.
  const galleryItems = useMemo(
    () => (compact ? [] : filtered.filter((item) => item.kind === "media")),
    [compact, filtered],
  );
  const rowItems = useMemo(
    () => (compact ? filtered : filtered.filter((item) => item.kind !== "media")),
    [compact, filtered],
  );

  const [expanded, setExpanded] = useState(true);
  if (!artifacts.length && !total) return null;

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
      <PreviewHeading
        icon={Layers}
        label={t("thread.sessionInfo.artifacts")}
        expanded={expanded}
        onToggle={compact ? () => setExpanded(!expanded) : undefined}
        count={effectiveTotal}
      />
      {!compact || expanded ? <>
      {showFilterPills ? (
        <div className="scrollbar-none flex items-center gap-1 overflow-x-auto pt-0.5" role="group" aria-label={t("thread.sessionInfo.filterArtifacts", { defaultValue: "Filter artifacts" })}>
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
                  "min-h-8 shrink-0 rounded-lg px-2 text-xs font-medium transition-colors [@media(pointer:coarse)]:min-h-11",
                  selected
                    ? "bg-accent text-foreground"
                    : "text-muted-foreground hover:bg-muted/75 hover:text-foreground",
                )}
              >
                {label}
                <span aria-hidden className="ms-1.5 text-[11px] tabular-nums text-muted-foreground">
                  {option === "all" ? effectiveTotal : effectiveCounts[option]}
                </span>
              </button>
            );
          })}
        </div>
      ) : null}

      {compact && effectiveCounts.media > 0 ? (
        <button
          type="button"
          className="flex min-h-7 w-full items-center gap-1.5 rounded-md px-1.5 text-xs font-medium text-muted-foreground hover:bg-muted/50 hover:text-foreground [@media(pointer:coarse)]:min-h-11"
          onClick={viewMedia}
        >
          {t("thread.sessionInfo.filterMedia", { defaultValue: "Media" })}
          <span className="tabular-nums">{effectiveCounts.media}</span>
          <ChevronRight className="ms-auto size-3.5 rtl:rotate-180" aria-hidden />
        </button>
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
              onClick={viewMedia}
              className="grid size-12 shrink-0 place-items-center rounded-md bg-muted/55 text-[11.5px] font-medium tabular-nums text-muted-foreground ring-1 ring-border/45 hover:bg-muted/80 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/60"
            >
              +{hiddenMedia}
            </button>
          ) : null}
        </div>
      ) : null}

      {filterLoading ? (
        <p role="status" className="py-4 text-center text-xs text-muted-foreground">{t("common.loading")}</p>
      ) : onRetryFilter ? (
        <Button type="button" variant="ghost" onClick={onRetryFilter}>{t("common.retry")}</Button>
      ) : null}

      {!filterLoading && galleryItems.length ? (
        <div className="space-y-1.5 pt-0.5">
          {rowItems.length ? (
            <h4 className="px-0.5 text-[11px] font-medium text-muted-foreground">
              {t("thread.sessionInfo.artifactKindMedia", { defaultValue: "Media" })}
            </h4>
          ) : null}
          <ul
            data-testid="artifact-media-grid"
            className="grid grid-cols-[repeat(auto-fill,minmax(7.25rem,1fr))] gap-2"
          >
            {galleryItems.map((artifact) => (
              <ArtifactMediaTile
                key={artifact.id}
                artifact={artifact}
                onOpen={onOpenArtifact}
                onReference={onReferenceArtifact}
                jump={resolveJumpToTurn?.(artifact) ?? null}
              />
            ))}
          </ul>
          {rowItems.length ? (
            <h4 className="px-0.5 pt-1.5 text-[11px] font-medium text-muted-foreground">
              {t("thread.sessionInfo.artifactsFilesSection", { defaultValue: "Files" })}
            </h4>
          ) : null}
        </div>
      ) : null}

      {!filterLoading ? (
      <ul className="space-y-0.5 empty:hidden">
        {rowItems.map((artifact) => {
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
      ) : null}

      {hasMoreInCard && onViewAll ? (
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="h-7 w-full justify-between px-1.5 text-[11.5px] text-muted-foreground"
          onClick={() => { setFilter("all"); onViewAll(); }}
        >
          {t("thread.sessionInfo.viewAllArtifacts", { defaultValue: "View all artifacts" })}
          <ChevronRight className="size-3 shrink-0 rtl:rotate-180" aria-hidden />
        </Button>
      ) : null}

      {!compact && !filterLoading && hasMore && onLoadMore ? (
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
      </> : null}
    </section>
  );
}
