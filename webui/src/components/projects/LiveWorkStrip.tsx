import { useTranslation } from "react-i18next";
import { useState } from "react";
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
}: LiveWorkStripProps) {
  const { t } = useTranslation();
  const [expanded, setExpanded] = useState(false);

  if (accessRevoked) return null;

  if (!overview) {
    if (!unavailable) return null;
    return (
      <div
        data-testid="live-work-strip"
        role="region"
        aria-label={t("projects.live.aria")}
        className="mx-auto w-full max-w-[49.5rem] px-3 pt-1.5 sm:px-4"
      >
        <div className="flex min-h-11 items-center justify-between gap-2 rounded-lg border border-border/70 bg-muted/30 px-3 py-1.5 text-[12px] text-muted-foreground sm:min-h-9">
          <div className="flex min-w-0 items-center gap-2">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden />
            <span className="truncate font-medium text-foreground">{t("projects.unavailable")}</span>
            <span className="shrink-0 rounded border border-border/80 px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground">
              {t("projects.stale.badge")}
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-1">
            {onRefresh ? (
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
      </div>
    );
  }

  const hasContent =
    overview.projects.length > 0
    || overview.active_run_count > 0
    || overview.needs_attention_count > 0
    || isStale;
  if (!hasContent) return null;

  const summary = formatStripSummary(overview, t);
  const topAttention = overview.top_attention;
  const liveRows = collectLiveStripRows(overview);

  return (
    <div
      data-testid="live-work-strip"
      role="region"
      aria-label={t("projects.live.aria")}
      className="relative mx-auto w-full max-w-[49.5rem] px-3 pt-1.5 sm:px-4"
    >
      <div className="relative rounded-lg border border-border/70 bg-muted/25 text-[12px]">
        <div className="flex min-h-11 items-center justify-between gap-2 px-2.5 py-1 sm:min-h-9 sm:px-3">
          <div className="flex min-w-0 flex-1 items-center gap-2">
            {overview.active_run_count > 0 ? (
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-foreground/75 motion-reduce:animate-none" aria-hidden />
            ) : (
              <Layers className="h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden />
            )}
            <span className="shrink-0 font-medium text-foreground">
              {summary}
            </span>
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
            className="absolute inset-x-0 top-full z-30 mt-1.5 max-h-[min(50vh,24rem)] divide-y divide-border/60 overflow-y-auto overscroll-contain rounded-lg border border-border/80 bg-background/95 shadow-lg backdrop-blur-md"
          >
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

            {liveRows.length === 0 ? (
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
      </div>
    </div>
  );
}
