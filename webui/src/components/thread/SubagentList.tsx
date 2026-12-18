import { useState } from "react";
import { Bot, ChevronRight } from "lucide-react";
import { useTranslation } from "react-i18next";

import { ClaudeBadge } from "@/components/thread/ClaudeBadge";
import { SubagentStatus, subagentTaskLabel } from "@/components/thread/SubagentStatus";
import { formatWorkDuration } from "@/components/thread/working-status";
import { PreviewHeading } from "@/components/thread/summary/PreviewHeading";
import { Button } from "@/components/ui/button";
import type { DelegatedChildReference } from "@/lib/types";
import { cn } from "@/lib/utils";

const SUBAGENT_PREVIEW_LIMIT = 2;
const ACTIVE_STATES = new Set(["reserved", "active", "running", "joining", "stopping"]);
const ATTENTION_STATES = new Set(["waiting_approval", "failed", "refused", "uncertain", "interrupted"]);

function statusGroup(child: DelegatedChildReference, available: boolean) {
  if (!available && child.history_kind !== "summary") return null;
  if (ATTENTION_STATES.has(child.state)) return "attention";
  if (ACTIVE_STATES.has(child.state)) return "active";
  if (child.state === "completed") return child.outcome === "partial" ? "attention" : "completed";
  return null;
}

export interface SessionSubagents {
  entries: readonly { child: DelegatedChildReference; createdAt: number }[];
  statusAvailable: boolean;
  onOpenHistory: (child: DelegatedChildReference, trigger: HTMLButtonElement) => void;
}

export function SubagentList({
  entries,
  statusAvailable,
  onOpenHistory,
  onViewAll,
}: SessionSubagents & { onViewAll?: () => void }) {
  const { t } = useTranslation("common");
  const [expanded, setExpanded] = useState(true);
  if (!entries.length) return null;
  // Reverse the source order as a tie-breaker for legacy rows with no timestamp.
  const ordered = [...entries].reverse().sort((a, b) => b.createdAt - a.createdAt);
  const counts = { active: 0, attention: 0, completed: 0 };
  const priority = [];
  const remaining = [];
  for (const entry of ordered) {
    const group = statusGroup(entry.child, statusAvailable);
    if (group) counts[group] += 1;
    if (group === "active" || group === "attention") priority.push(entry);
    else remaining.push(entry);
  }
  const visible = onViewAll ? [...priority, ...remaining].slice(0, SUBAGENT_PREVIEW_LIMIT) : ordered;
  const statuses = [
    counts.active > 0 && t("thread.sessionInfo.activeSubagents", { count: counts.active }),
    counts.attention > 0 && t("thread.sessionInfo.attentionSubagents", { count: counts.attention }),
    counts.completed > 0 && t("thread.sessionInfo.completedSubagents", { count: counts.completed }),
  ].filter(Boolean).join(" · ");
  const compact = Boolean(onViewAll);
  return (
    <section
      className="space-y-1.5 border-t border-border/45 pt-2.5 first:border-t-0 first:pt-0"
      aria-label={t("thread.sessionInfo.subagentsCount", {
        count: entries.length, defaultValue: "Subagents ({{count}})",
      })}
    >
      <PreviewHeading
        icon={Bot}
        label={t("thread.sessionInfo.subagents")}
        expanded={expanded}
        onToggle={compact ? () => setExpanded(!expanded) : undefined}
      >
        <span className="rounded-full bg-muted/65 px-2 py-0.5 text-[10.5px] tabular-nums text-muted-foreground">
          {t("thread.sessionInfo.count", { count: entries.length })}
        </span>
      </PreviewHeading>
      {!compact || expanded ? <>
      {!compact && statuses ? <p className="text-[11px] text-muted-foreground">{statuses}</p> : null}
      <ul>
        {visible.map(({ child }) => {
          const title = subagentTaskLabel(child);
          const openLabel = t("thread.sessionInfo.openSubagentHistory", {
            task: title.short, defaultValue: "Open history for {{task}}",
          });
          return (
            <li key={child.child_id} className="min-w-0">
              <button
                type="button"
                title={title.full}
                aria-label={openLabel}
                onClick={(event) => onOpenHistory(child, event.currentTarget)}
                className={cn(
                  "group flex min-h-7 w-full min-w-0 flex-col justify-center gap-0.5 rounded-lg py-1 text-start transition-colors hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40",
                  compact ? "px-1.5" : "px-2",
                )}
              >
                <div className="flex w-full min-w-0 items-center justify-between gap-2">
                  <span className="min-w-0 flex-1 truncate text-[12.5px] font-medium leading-snug text-foreground">
                    {title.short}
                  </span>
                  {onViewAll ? (
                    <span className="max-w-[50%] min-w-0 shrink-0">
                      <SubagentStatus child={child} available={statusAvailable} compact />
                    </span>
                  ) : (
                    <div className="flex shrink-0 items-center gap-1">
                      {child.harness === "claude_sdk" ? <ClaudeBadge /> : (
                        <span className="shrink-0 rounded-md border border-border/70 px-1.5 py-0.5 text-[10px] font-medium leading-none text-muted-foreground">
                          Kohaku
                        </span>
                      )}
                      <ChevronRight
                        className="size-3.5 shrink-0 text-muted-foreground/45 group-hover:text-foreground/75 rtl:rotate-180"
                        aria-hidden
                      />
                    </div>
                  )}
                </div>
                {!onViewAll ? (
                  <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[11.5px] text-muted-foreground">
                    <SubagentStatus child={child} available={statusAvailable} compact />
                    {child.duration_ms !== undefined ? (
                      <>
                        <span aria-hidden className="text-muted-foreground/45">·</span>
                        <span className="tabular-nums">{formatWorkDuration(child.duration_ms)}</span>
                      </>
                    ) : null}
                    {child.step_count !== undefined ? (
                      <>
                        <span aria-hidden className="text-muted-foreground/45">·</span>
                        <span className="tabular-nums">
                          {t("thread.delegatedChild.stepCount", { count: child.step_count, defaultValue: "{{count}} steps" })}
                        </span>
                      </>
                    ) : null}
                  </div>
                ) : null}
              </button>
            </li>
          );
        })}
      </ul>
      {onViewAll ? (
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="h-7 w-full justify-between px-1.5 text-[11.5px] text-muted-foreground"
          onClick={onViewAll}
        >
          {t("thread.sessionInfo.viewAllSubagents")}
          <ChevronRight className="size-3 shrink-0 rtl:rotate-180" aria-hidden />
        </Button>
      ) : null}
      </> : null}
    </section>
  );
}
