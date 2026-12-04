import { Bot, ChevronRight } from "lucide-react";
import { useTranslation } from "react-i18next";

import { ClaudeBadge } from "@/components/thread/ClaudeBadge";
import { SubagentStatus, subagentTaskLabel } from "@/components/thread/SubagentStatus";
import { formatWorkDuration } from "@/components/thread/working-status";
import type { DelegatedChildReference } from "@/lib/types";

export interface SessionSubagents {
  entries: readonly { child: DelegatedChildReference; createdAt: number }[];
  statusAvailable: boolean;
  onOpenHistory: (child: DelegatedChildReference, trigger: HTMLButtonElement) => void;
}

export function SubagentList({ entries, statusAvailable, onOpenHistory }: SessionSubagents) {
  const { t } = useTranslation("common");
  if (!entries.length) return null;
  // Reverse the source order as a tie-breaker for legacy rows with no timestamp.
  const ordered = [...entries].reverse().sort((a, b) => b.createdAt - a.createdAt);
  return (
    <section
      className="space-y-2 border-t border-border/45 pt-3 first:border-t-0 first:pt-0"
      aria-label={t("thread.sessionInfo.subagentsCount", {
        count: entries.length, defaultValue: "Subagents ({{count}})",
      })}
    >
      <div className="flex items-center justify-between gap-2">
        <h3 className="flex min-w-0 items-center gap-1.5 text-[12.5px] font-medium text-foreground">
          <Bot className="size-3.5 shrink-0 text-muted-foreground/80" aria-hidden />
          {t("thread.sessionInfo.subagents", "Subagents")}
        </h3>
        <span className="rounded-full bg-muted/65 px-2 py-0.5 text-[10.5px] tabular-nums text-muted-foreground">
          {t("thread.sessionInfo.count", { count: entries.length })}
        </span>
      </div>
      <ul className="space-y-1.5">
        {ordered.map(({ child }) => {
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
                className="group flex w-full min-w-0 flex-col gap-1.5 rounded-lg border border-border/45 bg-muted/25 px-3 py-2.5 text-left transition-colors hover:border-border/80 hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
              >
                <div className="flex w-full min-w-0 items-start justify-between gap-2">
                  <span className="line-clamp-2 min-w-0 flex-1 text-[12.5px] font-medium leading-snug text-foreground">
                    {title.short}
                  </span>
                  <div className="flex shrink-0 items-center gap-1 pt-0.5">
                    {child.harness === "claude_sdk" ? <ClaudeBadge /> : (
                      <span className="shrink-0 rounded-md border border-border/70 px-1.5 py-0.5 text-[10px] font-medium leading-none text-muted-foreground">
                        Kohaku
                      </span>
                    )}
                    <ChevronRight
                      className="size-3.5 shrink-0 text-muted-foreground/45 transition-transform group-hover:translate-x-0.5 group-hover:text-foreground/75"
                      aria-hidden
                    />
                  </div>
                </div>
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
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
