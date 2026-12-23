import type { ReactNode } from "react";
import { X } from "lucide-react";
import { useTranslation } from "react-i18next";

import {
  SessionSummarySections,
  type SessionSummarySectionsProps,
} from "@/components/thread/summary/SessionSummarySections";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export interface SessionSummaryCardProps extends Partial<SessionSummarySectionsProps> {
  onClose?: () => void;
  className?: string;
  ariaLabel?: string;
  children?: ReactNode;
}

/** The summary shown in the chat's right gutter on wide panes. */
export function SessionSummaryCard({
  onClose,
  className,
  ariaLabel,
  children,
  ...sections
}: SessionSummaryCardProps) {
  const { t } = useTranslation("common");
  return (
    <section
      aria-label={ariaLabel ?? t("thread.sessionInfo.title")}
      data-testid="session-summary-card"
      className={cn(
        "group/summary relative flex max-h-full w-full flex-col rounded-xl border border-border/55 bg-card/90 shadow-sm",
        "dark:border-white/[0.08] dark:bg-card/85 dark:shadow-[inset_0_1px_0_0_rgba(255,255,255,0.05)]",
        className,
      )}
    >
      {onClose ? (
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label={t("common.close", { defaultValue: "Close" })}
          onClick={onClose}
          className={cn(
            "absolute -end-2 -top-2 z-10 h-6 w-6 rounded-full border border-border/65 bg-card/95 text-muted-foreground shadow-sm",
            "opacity-0 transition-opacity duration-150",
            "hover:bg-accent hover:text-foreground",
            "group-hover/summary:opacity-100 focus-visible:opacity-100 [@media(hover:none)]:opacity-100",
            "dark:border-white/[0.12] dark:bg-card",
          )}
        >
          <X className="h-3 w-3" aria-hidden />
        </Button>
      ) : null}
      <div className="scrollbar-thin scrollbar-track-transparent min-h-0 flex-1 overflow-y-auto overscroll-contain rounded-xl px-2 py-1.5">
        {children ?? (
          <SessionSummarySections {...(sections as SessionSummarySectionsProps)} />
        )}
      </div>
    </section>
  );
}
