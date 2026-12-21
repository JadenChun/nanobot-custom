import { useTranslation } from "react-i18next";
import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  ChevronDown,
  ChevronUp,
  CircleHelp,
  Clock,
  Layers,
  Loader2,
  ShieldAlert,
} from "lucide-react";

import type { ProjectsStaleReason } from "@/hooks/useProjectsOverview";
import type { ProjectsOverviewResponse } from "@/lib/projects-types";
import { cn } from "@/lib/utils";
import {
  collectLiveStripRows,
  formatActivityDirection,
  formatStripSummary,
  rowHasOwnerAttention,
} from "./project-format";

export interface LiveWorkStripProps {
  overview: ProjectsOverviewResponse | null;
  isStale: boolean;
  staleReason?: ProjectsStaleReason | null;
  unavailable?: boolean;
  accessRevoked?: boolean;
  onOpenProjects: () => void;
  onOpenChat: (sessionKey: string) => void;
  onRefresh?: () => void;
  extraBadge?: string | null;
  overlayContent?: ReactNode;
  hasOverlayItems?: boolean;
}

export function LiveWorkStrip({
  overview,
  isStale,
  staleReason,
  unavailable = false,
  accessRevoked = false,
  onOpenProjects,
  onOpenChat,
  onRefresh,
  extraBadge = null,
  overlayContent = null,
  hasOverlayItems = false,
}: LiveWorkStripProps) {
  const { t } = useTranslation();
  const [expanded, setExpanded] = useState(hasOverlayItems);
  const prevHasOverlay = useRef(hasOverlayItems);

  useEffect(() => {
    if (hasOverlayItems && !prevHasOverlay.current) {
      setExpanded(true);
    } else if (!hasOverlayItems && prevHasOverlay.current) {
      setExpanded(false);
    }
    prevHasOverlay.current = hasOverlayItems;
  }, [hasOverlayItems]);

  if (accessRevoked) return null;

  if (!overview) {
    if (!unavailable && !hasOverlayItems) return null;
    return (
      <div
        data-testid="live-work-strip"
        role="region"
        aria-label={t("projects.live.aria")}
        className="pointer-events-none relative mx-auto flex w-full max-w-[49.5rem] justify-center px-3 sm:px-4"
      >
        <div className="pointer-events-auto relative inline-flex max-w-full flex-col rounded-full border border-border/75 bg-background/85 text-[12px] text-muted-foreground shadow-sm backdrop-blur-md">
          <div className="flex min-h-9 items-center justify-between gap-2 px-3 py-1 sm:min-h-8">
            <div className="flex min-w-0 items-center gap-2">
              {unavailable ? (
                <>
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden />
                  <span className="truncate font-medium text-foreground">{t("projects.unavailable")}</span>
                  <span className="shrink-0 rounded border border-border/80 px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground">
                    {t("projects.stale.badge")}
                  </span>
                </>
              ) : (
                <>
                  <Layers className="h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden />
                  <span className="truncate font-medium text-foreground">{extraBadge || t("projects.title")}</span>
                </>
              )}
            </div>
            <div className="flex shrink-0 items-center gap-1">
              {hasOverlayItems ? (
                <button
                  type="button"
                  aria-expanded={expanded}
                  aria-label={t(expanded ? "projects.live.hide" : "projects.live.show")}
                  onClick={() => setExpanded((current) => !current)}
                  className="touch-target inline-flex min-h-11 min-w-11 items-center justify-center rounded-md px-2 text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground sm:min-h-7 sm:min-w-7"
                >
                  {expanded ? (
                    <ChevronUp className="h-3.5 w-3.5" aria-hidden />
                  ) : (
                    <ChevronDown className="h-3.5 w-3.5" aria-hidden />
                  )}
                </button>
              ) : null}
              {onRefresh && unavailable ? (
                <button
                  type="button"
                  onClick={onRefresh}
                  className="touch-target inline-flex min-h-11 items-center rounded-md px-2.5 text-[12px] font-medium text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground sm:min-h-7"
                >
                  {t("projects.actions.retry")}
                </button>
              ) : null}
              <button
                type="button"
                onClick={onOpenProjects}
                className="touch-target inline-flex min-h-11 items-center gap-1 rounded-md px-2.5 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50 sm:min-h-7"
              >
                <span>{t("projects.title")}</span>
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden />
              </button>
            </div>
          </div>
          {expanded && overlayContent ? (
            <div
              data-testid="home-work-overlay"
              className="pointer-events-auto absolute left-1/2 top-full z-30 mt-1.5 max-h-[min(65vh,34rem)] w-[min(calc(100vw-1.5rem),47.5rem)] -translate-x-1/2 space-y-2 overflow-y-auto overscroll-contain rounded-xl border border-border/80 bg-background/95 p-2 shadow-lg backdrop-blur-md"
            >
              {overlayContent}
            </div>
          ) : null}
        </div>
      </div>
    );
  }

  const hasContent =
    overview.projects.length > 0
    || overview.active_run_count > 0
    || overview.needs_attention_count > 0
    || isStale
    || hasOverlayItems;
  if (!hasContent) return null;

  const summary = formatStripSummary(overview, t);
  const topAttention = overview.top_attention;
  const liveRows = collectLiveStripRows(overview);

  return (
    <div
      data-testid="live-work-strip"
      role="region"
      aria-label={t("projects.live.aria")}
      className="pointer-events-none relative mx-auto flex w-full max-w-[49.5rem] justify-center px-3 sm:px-4"
    >
      <div className="pointer-events-auto relative inline-flex max-w-full items-center rounded-full border border-border/75 bg-background/85 text-[12px] shadow-sm backdrop-blur-md">
        <div className="flex min-h-9 items-center gap-2 px-3 py-0.5 sm:min-h-8">
          <div className="flex min-w-0 flex-1 items-center gap-2">
            {overview.active_run_count > 0 ? (
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-foreground/75 motion-reduce:animate-none" aria-hidden />
            ) : (
              <Layers className="h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden />
            )}
            <span className="shrink-0 font-medium text-foreground">
              {summary}
            </span>
            {extraBadge ? (
              <span className="shrink-0 rounded-full border border-sky-500/35 bg-sky-500/10 px-2 py-0.5 text-[10.5px] font-medium text-sky-700 dark:text-sky-300">
                {extraBadge}
              </span>
            ) : null}
            {topAttention ? (
              <span
                className="hidden min-w-0 truncate text-muted-foreground sm:inline"
                title={`${topAttention.project_name}: ${topAttention.title || topAttention.prompt}`}
              >
                · {topAttention.project_name}: {topAttention.title || topAttention.prompt}
              </span>
            ) : null}
            {isStale ? (
              <span
                data-testid="live-work-strip-stale"
                title={
                  staleReason === "disconnected"
                    ? t("projects.live.disconnected")
                    : staleReason === "unavailable"
                      ? t("projects.live.unavailable")
                      : t("projects.stale.expired")
                }
                className="shrink-0 rounded border border-border/80 bg-background/70 px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground"
              >
                {t("projects.stale.badge")}
              </span>
            ) : null}
          </div>

          <div className="flex shrink-0 items-center gap-0.5 sm:gap-1">
            <button
              type="button"
              aria-expanded={expanded}
              aria-label={t(expanded ? "projects.live.hide" : "projects.live.show")}
              onClick={() => setExpanded((current) => !current)}
              className="touch-target inline-flex min-h-11 min-w-11 items-center justify-center rounded-md px-2 text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground sm:min-h-7 sm:min-w-7"
            >
              {expanded ? (
                <ChevronUp className="h-3.5 w-3.5" aria-hidden />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" aria-hidden />
              )}
            </button>
            <button
              type="button"
              onClick={onOpenProjects}
              className="touch-target inline-flex min-h-11 items-center gap-1 rounded-md px-2.5 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50 sm:min-h-7"
            >
              <span>{t("projects.title")}</span>
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden />
            </button>
          </div>
        </div>

        {expanded ? (
          <div
            data-testid="live-work-strip-details"
            className="pointer-events-auto absolute left-1/2 top-full z-30 mt-1.5 max-h-[min(65vh,34rem)] w-[min(calc(100vw-1.5rem),47.5rem)] -translate-x-1/2 overflow-y-auto overscroll-contain rounded-xl border border-border/80 bg-background/95 shadow-lg backdrop-blur-md"
          >
            {(topAttention || liveRows.length > 0 || !hasOverlayItems) ? (
              <div className="divide-y divide-border/60">
                {topAttention ? (
                  <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 sm:flex-nowrap">
                    <div className="flex min-w-0 flex-1 items-start gap-2">
                      {topAttention.kind === "approval" ? (
                        <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-foreground" aria-hidden />
                      ) : (
                        <CircleHelp className="mt-0.5 h-3.5 w-3.5 shrink-0 text-foreground" aria-hidden />
                      )}
                      <div className="min-w-0 flex-1">
                        <div className="text-[11px] font-medium text-muted-foreground">
                          {t("projects.attention.needsKind", { kind: topAttention.project_name })}
                        </div>
                        <div className="break-words text-[12px] text-foreground [overflow-wrap:anywhere]">
                          {topAttention.prompt || topAttention.title}
                        </div>
                      </div>
                    </div>
                    {topAttention.session_key ? (
                      <button
                        type="button"
                        onClick={() => onOpenChat(topAttention.session_key!)}
                        className="touch-target inline-flex min-h-11 shrink-0 items-center gap-1 rounded-md border border-border/70 px-2.5 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50 sm:min-h-7"
                      >
                        {t("projects.actions.openChat")}
                      </button>
                    ) : null}
                  </div>
                ) : null}

                {liveRows.length === 0 && !hasOverlayItems ? (
                  <div className="px-3 py-2 text-[12px] text-muted-foreground">
                    {t("projects.activity.noRuns")}
                  </div>
                ) : (
                  liveRows.map(({ projectName, row }) => {
                const dir = formatActivityDirection(row.live_activity, t);
                const ownerAttention = rowHasOwnerAttention(row);
                return (
                  <div
                    key={row.assignment_id}
                    className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 sm:flex-nowrap"
                  >
                    <div className="min-w-0 flex-1 space-y-0.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-medium text-foreground">{projectName}</span>
                        <span className="text-muted-foreground">·</span>
                        <span className="truncate text-foreground/90">{row.title || row.role}</span>
                      </div>
                      <p
                        className={cn(
                          "break-words text-[12px] [overflow-wrap:anywhere]",
                          dir.unavailable ? "text-muted-foreground italic" : "text-muted-foreground",
                        )}
                      >
                        {dir.text}
                      </p>
                      {row.attention.external_wait ? (
                        <p className="flex items-center gap-1 text-[11px] text-muted-foreground">
                          <Clock className="h-3 w-3 shrink-0" aria-hidden />
                          <span className="break-words [overflow-wrap:anywhere]">
                            {t("projects.attention.externalWait", { reason: row.attention.external_wait })}
                          </span>
                        </p>
                      ) : null}
                      {ownerAttention ? (
                        <p className="text-[11px] font-medium text-foreground">
                          {t("projects.attention.needsYou")}
                        </p>
                      ) : null}
                    </div>
                      <button
                        type="button"
                        onClick={() => onOpenChat(row.session_key)}
                        className="touch-target inline-flex min-h-11 shrink-0 items-center rounded-md border border-border/70 px-2.5 text-[12px] font-medium text-foreground transition-colors hover:bg-accent/50 sm:min-h-7"
                      >
                        {t("projects.actions.openChat")}
                      </button>
                    </div>
                  );
                })
              )}
              </div>
            ) : null}
            {overlayContent ? (
              <div
                data-testid="home-work-overlay"
                className={cn(
                  "space-y-2 p-2",
                  (topAttention || liveRows.length > 0) && "border-t border-border/60",
                )}
              >
                {overlayContent}
              </div>
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  );
}
