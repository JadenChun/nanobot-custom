import { useEffect, useMemo, useRef, useState } from "react";
import {
  CircleAlert,
  Ellipsis,
  Film,
  Link2,
  Loader2,
  Menu,
  MessageSquare,
  RefreshCcw,
  FileText,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import { AssetPreview } from "@/components/AssetPreview";
import { ImageLightbox } from "@/components/ImageLightbox";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { useGeneratedAssetLibrary } from "@/hooks/useGeneratedAssetLibrary";
import { copyTextToClipboard } from "@/lib/clipboard";
import { mediaLink } from "@/lib/media-links";
import type { ChatSummary, GeneratedAsset } from "@/lib/types";
import { cn } from "@/lib/utils";

type MediaFilter = "all" | "image" | "video";

const COPIED_RESET_MS = 1_400;

interface LibraryItem {
  key: string;
  asset: GeneratedAsset;
  sessionKey: string;
  timestamp: number;
}

interface MediaDateGroup {
  id: string;
  label: string;
  items: LibraryItem[];
}

export interface MediaLibraryViewProps {
  active: boolean;
  token: string;
  sessions: readonly ChatSummary[];
  titleOverrides?: Record<string, string>;
  onOpenChat: (sessionKey: string) => void;
  onToggleSidebar?: () => void;
  hideSidebarToggle?: boolean;
  hideSidebarToggleForHostChrome?: boolean;
  hostChromeInset?: boolean;
}

function shortSessionLabel(sessionKey: string): string {
  const raw = sessionKey.replace(/^websocket:/, "");
  return raw.length > 12 ? `${raw.slice(0, 8)}…` : raw;
}

function dayStart(timestamp: number): number {
  const date = new Date(timestamp);
  return new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
}

function MediaLibraryTile({
  item,
  sessionLabel,
  onOpen,
  onOpenChat,
}: {
  item: LibraryItem;
  sessionLabel: string;
  onOpen: () => void;
  onOpenChat: (sessionKey: string) => void;
}) {
  const { t } = useTranslation();
  const [copied, setCopied] = useState<"link" | "path" | null>(null);
  const timerRef = useRef<number | null>(null);

  useEffect(() => () => {
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
  }, []);

  const copy = (kind: "link" | "path") => {
    const value = kind === "link" ? mediaLink(item.asset.url) : (item.asset.path ?? "");
    if (!value) return;
    void copyTextToClipboard(value).then((ok) => {
      if (!ok) return;
      setCopied(kind);
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      timerRef.current = window.setTimeout(() => setCopied(null), COPIED_RESET_MS);
    });
  };

  const primaryLabel = sessionLabel || item.asset.name;
  const openLabel = t("mediaLibrary.openAsset", {
    name: item.asset.name,
    defaultValue: "Open {{name}}",
  });
  const isVideo = item.asset.kind === "video";

  return (
    <li data-testid="media-library-tile" className="min-w-0">
      <div className="relative">
        <button
          type="button"
          aria-label={openLabel}
          onClick={onOpen}
          className="group relative block aspect-square w-full overflow-hidden rounded-lg bg-muted/45 ring-1 ring-border/45 transition-shadow hover:ring-2 hover:ring-ring/45 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/60"
        >
          <AssetPreview
            asset={item.asset}
            className="transition-transform duration-200 group-hover:scale-[1.02]"
          />
          {isVideo ? (
            <span className="pointer-events-none absolute bottom-1.5 left-1.5 inline-flex items-center gap-1 rounded-full bg-black/60 px-1.5 py-0.5 text-[10px] font-medium leading-none text-white">
              <Film className="size-2.5" aria-hidden />
              {t("mediaLibrary.filterVideos", { defaultValue: "Videos" })}
            </span>
          ) : null}
        </button>
      </div>
      <div className="flex min-w-0 items-center gap-1">
        <div className="min-w-0 flex-1 py-1">
          <div className="truncate text-xs font-medium text-foreground" title={item.asset.name}>
            {primaryLabel}
          </div>
          {copied ? (
            <div role="status" className="truncate text-[11px] text-muted-foreground">
              {copied === "link"
                ? t("mediaLibrary.linkCopied", { defaultValue: "Link copied" })
                : t("mediaLibrary.pathCopied", { defaultValue: "Path copied" })}
            </div>
          ) : item.sessionKey && item.asset.name ? (
            <div className="truncate text-[11px] text-muted-foreground" title={item.asset.name}>
              {item.asset.name}
            </div>
          ) : null}
        </div>
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <button
              type="button"
              aria-label={t("mediaLibrary.actions", {
                name: item.asset.name,
                defaultValue: "Media actions: {{name}}",
              })}
              className="grid size-8 shrink-0 place-items-center rounded-lg text-muted-foreground hover:bg-muted data-[state=open]:bg-muted [@media(pointer:coarse)]:size-11"
            >
              <Ellipsis className="size-4" aria-hidden />
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent
            align="end"
            className="w-52 [@media(pointer:coarse)]:[&_[role=menuitem]]:min-h-11"
          >
            {item.sessionKey ? (
              <DropdownMenuItem onSelect={() => onOpenChat(item.sessionKey)}>
                <MessageSquare className="mr-2 size-4" aria-hidden />
                {t("mediaLibrary.openChat", { defaultValue: "Open chat" })}
              </DropdownMenuItem>
            ) : null}
            <DropdownMenuItem onSelect={() => copy("link")}>
              <Link2 className="mr-2 size-4" aria-hidden />
              {t("mediaLibrary.copyLink", { defaultValue: "Copy media link" })}
            </DropdownMenuItem>
            {item.asset.path ? (
              <DropdownMenuItem onSelect={() => copy("path")}>
                <FileText className="mr-2 size-4" aria-hidden />
                {t("mediaLibrary.copyPath", { defaultValue: "Copy path" })}
              </DropdownMenuItem>
            ) : null}
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
    </li>
  );
}

export function MediaLibraryView({
  active,
  token,
  sessions,
  titleOverrides,
  onOpenChat,
  onToggleSidebar,
  hideSidebarToggle = false,
  hideSidebarToggleForHostChrome = false,
  hostChromeInset = false,
}: MediaLibraryViewProps) {
  const { i18n, t } = useTranslation();
  const locale = i18n.resolvedLanguage || i18n.language;
  const [filter, setFilter] = useState<MediaFilter>("all");
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null);
  const [previewRefresh, setPreviewRefresh] = useState(0);

  const {
    groups,
    next,
    loading,
    loadingMore,
    loadFailed,
    refresh,
    loadMore,
  } = useGeneratedAssetLibrary(active, token);

  const sessionTitles = useMemo(() => {
    const map = new Map<string, string>();
    for (const session of sessions) {
      const title = titleOverrides?.[session.key]?.trim() || session.title?.trim();
      if (title) map.set(session.key, title);
    }
    if (titleOverrides) {
      for (const [key, title] of Object.entries(titleOverrides)) {
        const trimmed = title?.trim();
        if (trimmed) map.set(key, trimmed);
      }
    }
    return map;
  }, [sessions, titleOverrides]);

  const allItems = useMemo<LibraryItem[]>(() => {
    const seen = new Set<string>();
    const items: LibraryItem[] = [];
    for (const group of groups) {
      const sessionKey = group.sessionKey || "";
      const startedAt = group.startedAt ?? 0;
      for (const asset of group.artifacts) {
        if (asset.kind !== "image" && asset.kind !== "video") continue;
        const key = `${sessionKey}:${asset.id}`;
        if (seen.has(key)) continue;
        seen.add(key);
        items.push({
          key,
          asset,
          sessionKey,
          timestamp: asset.createdAt ?? startedAt,
        });
      }
    }
    return items.sort((a, b) => b.timestamp - a.timestamp);
  }, [groups]);

  const counts = useMemo(() => {
    let image = 0;
    let video = 0;
    for (const item of allItems) {
      if (item.asset.kind === "video") video += 1;
      else image += 1;
    }
    return { all: allItems.length, image, video };
  }, [allItems]);

  const filteredItems = useMemo(
    () => (filter === "all" ? allItems : allItems.filter((item) => item.asset.kind === filter)),
    [allItems, filter],
  );

  const dateGroups = useMemo<MediaDateGroup[]>(() => {
    const now = Date.now();
    const todayStart = dayStart(now);
    const yesterdayStart = dayStart(todayStart - 12 * 60 * 60 * 1000);
    const formatter = new Intl.DateTimeFormat(locale, { dateStyle: "medium" });
    const buckets = new Map<string, MediaDateGroup>();

    for (const item of filteredItems) {
      let id: string;
      let label: string;
      if (!item.timestamp) {
        id = "earlier";
        label = t("mediaLibrary.earlier", { defaultValue: "Earlier" });
      } else {
        const start = dayStart(item.timestamp);
        if (start === todayStart) {
          id = "today";
          label = t("mediaLibrary.today", { defaultValue: "Today" });
        } else if (start === yesterdayStart) {
          id = "yesterday";
          label = t("mediaLibrary.yesterday", { defaultValue: "Yesterday" });
        } else {
          id = `day:${start}`;
          label = formatter.format(new Date(start));
        }
      }
      const bucket = buckets.get(id);
      if (bucket) {
        bucket.items.push(item);
      } else {
        buckets.set(id, { id, label, items: [item] });
      }
    }
    return Array.from(buckets.values());
  }, [filteredItems, locale, t]);

  const itemIndexMap = useMemo(() => {
    const map = new Map<string, number>();
    filteredItems.forEach((item, index) => map.set(item.key, index));
    return map;
  }, [filteredItems]);

  const lightboxImages = useMemo(
    () => filteredItems.map((item) => item.asset),
    [filteredItems],
  );

  const handleRefresh = () => {
    refresh();
    setPreviewRefresh((value) => value + 1);
  };

  const title = t("mediaLibrary.title", { defaultValue: "Media" });
  const filterOptions: Array<{ value: MediaFilter; label: string; count: number }> = [
    { value: "all", label: t("mediaLibrary.filterAll", { defaultValue: "All" }), count: counts.all },
    { value: "image", label: t("mediaLibrary.filterImages", { defaultValue: "Images" }), count: counts.image },
    { value: "video", label: t("mediaLibrary.filterVideos", { defaultValue: "Videos" }), count: counts.video },
  ];

  return (
    <section
      aria-label={title}
      data-testid="media-library-view"
      className="flex h-full min-h-0 w-full flex-col bg-background text-foreground"
    >
      <header
        className={cn(
          "flex shrink-0 items-center justify-between gap-2 border-b border-border/70 px-3 py-2 sm:px-6",
          hostChromeInset && "pt-8",
        )}
      >
        <div className="flex min-w-0 items-center gap-2">
          {!hideSidebarToggle && onToggleSidebar ? (
            <button
              type="button"
              aria-label={t("thread.header.toggleSidebar")}
              onClick={onToggleSidebar}
              className={cn(
                "touch-target inline-flex min-h-11 min-w-11 shrink-0 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground sm:min-h-8 sm:min-w-8",
                hideSidebarToggleForHostChrome && "min-[900px]:hidden",
              )}
            >
              <Menu className="h-4 w-4" aria-hidden />
            </button>
          ) : null}
          <h1 className="truncate text-[15px] font-semibold">{title}</h1>
          {allItems.length > 0 ? (
            <span className="shrink-0 rounded-full bg-muted px-2 py-0.5 text-[11px] tabular-nums text-muted-foreground">
              {next
                ? t("mediaLibrary.loaded", {
                    count: allItems.length,
                    defaultValue: "{{count}} loaded",
                  })
                : t("mediaLibrary.total", {
                    count: allItems.length,
                    defaultValue: "{{count}} items",
                  })}
            </span>
          ) : null}
        </div>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label={t("mediaLibrary.refresh", { defaultValue: "Refresh media" })}
          disabled={loading}
          onClick={handleRefresh}
          className="touch-target h-8 w-8 shrink-0 rounded-full text-muted-foreground hover:bg-accent/40 hover:text-foreground"
        >
          <RefreshCcw className={cn("h-4 w-4", loading && "animate-spin motion-reduce:animate-none")} />
        </Button>
      </header>

      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
        <div className="mx-auto w-full max-w-[1280px] px-4 py-4 sm:px-6 sm:py-6">
          {allItems.length > 0 ? (
            <div
              className="scrollbar-none mb-5 flex items-center gap-1 overflow-x-auto"
              role="group"
              aria-label={t("mediaLibrary.filterLabel", { defaultValue: "Filter media" })}
            >
              {filterOptions.map((option) => {
                const selected = filter === option.value;
                return (
                  <button
                    key={option.value}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => {
                      setFilter(option.value);
                      setLightboxIndex(null);
                    }}
                    className={cn(
                      "min-h-8 shrink-0 rounded-lg px-2.5 text-xs font-medium transition-colors [@media(pointer:coarse)]:min-h-11",
                      selected
                        ? "bg-accent text-foreground"
                        : "text-muted-foreground hover:bg-muted/75 hover:text-foreground",
                    )}
                  >
                    {option.label}
                    <span aria-hidden className="ms-1.5 text-[11px] tabular-nums text-muted-foreground">
                      {option.count}
                    </span>
                  </button>
                );
              })}
            </div>
          ) : null}

          {loading && allItems.length === 0 ? (
            <div className="flex items-center justify-center gap-2 py-20 text-sm text-muted-foreground">
              <Loader2 className="h-4 w-4 animate-spin motion-reduce:animate-none" aria-hidden />
              {t("mediaLibrary.loading", { defaultValue: "Loading media…" })}
            </div>
          ) : loadFailed ? (
            <div className="mx-auto flex max-w-sm flex-col items-center gap-3 py-20 text-center">
              <CircleAlert className="h-5 w-5 text-destructive" aria-hidden />
              <p className="text-sm text-muted-foreground">
                {t("mediaLibrary.loadFailed", { defaultValue: "Could not load media." })}
              </p>
              <Button type="button" variant="outline" size="sm" onClick={handleRefresh}>
                {t("mediaLibrary.retry", { defaultValue: "Retry" })}
              </Button>
            </div>
          ) : allItems.length === 0 ? (
            <div className="mx-auto max-w-sm py-20 text-center text-sm text-muted-foreground">
              {next
                ? t("mediaLibrary.moreSessions", {
                    defaultValue: "No media found yet. Load more to check older chats.",
                  })
                : t("mediaLibrary.empty", {
                    defaultValue: "No generated media across chats yet.",
                  })}
            </div>
          ) : filteredItems.length === 0 ? (
            <div className="mx-auto max-w-sm py-20 text-center text-sm text-muted-foreground">
              {t("mediaLibrary.emptyFiltered", {
                defaultValue: "No matching media loaded yet.",
              })}
            </div>
          ) : (
            <div key={previewRefresh} data-testid="media-library-groups" className="space-y-8">
              {dateGroups.map((group) => (
                <section key={group.id} aria-label={group.label} className="space-y-3">
                  <h2 className="text-xs font-medium text-muted-foreground">{group.label}</h2>
                  <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
                    {group.items.map((item) => {
                      const sessionLabel = item.sessionKey
                        ? (sessionTitles.get(item.sessionKey) ?? shortSessionLabel(item.sessionKey))
                        : "";
                      const index = itemIndexMap.get(item.key) ?? 0;
                      return (
                        <MediaLibraryTile
                          key={item.key}
                          item={item}
                          sessionLabel={sessionLabel}
                          onOpen={() => setLightboxIndex(index)}
                          onOpenChat={onOpenChat}
                        />
                      );
                    })}
                  </ul>
                </section>
              ))}
            </div>
          )}

          {next ? (
            <div className="flex justify-center pt-6">
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={loadingMore}
                onClick={loadMore}
              >
                {loadingMore
                  ? t("mediaLibrary.loadingMore", { defaultValue: "Loading more…" })
                  : t("mediaLibrary.loadMore", { defaultValue: "Load more" })}
              </Button>
            </div>
          ) : null}
        </div>
      </div>

      {lightboxIndex !== null && lightboxImages[lightboxIndex] ? (
        <ImageLightbox
          images={lightboxImages}
          index={lightboxIndex}
          onIndexChange={setLightboxIndex}
          onOpenChange={(open) => {
            if (!open) setLightboxIndex(null);
          }}
        />
      ) : null}
    </section>
  );
}
