import { Check, CircleDashed, CircleDot, LoaderCircle } from "lucide-react";
import { useTranslation } from "react-i18next";

import { cn } from "@/lib/utils";
import type { GoalPlanStep, GoalPlanStepStatus } from "@/lib/types";

const STATUS_LABEL_KEY: Record<GoalPlanStepStatus, string> = {
  pending: "thread.composer.goalPlanStatusPending",
  in_progress: "thread.composer.goalPlanStatusInProgress",
  completed: "thread.composer.goalPlanStatusCompleted",
};

function StepMarker({ status, active }: { status: GoalPlanStepStatus; active: boolean }) {
  const box = "mt-px inline-flex h-4 w-4 shrink-0 items-center justify-center";
  if (status === "completed") {
    return (
      <span className={cn(box, "rounded-full bg-emerald-500/15 text-emerald-600 dark:text-emerald-400")}>
        <Check className="h-3 w-3" strokeWidth={3} aria-hidden />
      </span>
    );
  }
  if (status === "in_progress") {
    return (
      <span className={cn(box, "text-foreground/80")}>
        {active ? (
          <LoaderCircle
            className="h-4 w-4 animate-spin motion-reduce:animate-none"
            strokeWidth={2}
            aria-hidden
          />
        ) : (
          <CircleDot className="h-4 w-4" strokeWidth={2} aria-hidden />
        )}
      </span>
    );
  }
  return (
    <span className={cn(box, "text-muted-foreground/50")}>
      <CircleDashed className="h-4 w-4" strokeWidth={1.75} aria-hidden />
    </span>
  );
}

/**
 * The agent's plan above the live working line of the running turn.
 *
 * Rendered from the latest `goal_state` snapshot with no timers of its own, so
 * reconnects, replays and hidden Desktop windows need no extra handling.
 */
export function LivePlanCard({
  plan,
  active,
}: {
  plan: readonly GoalPlanStep[];
  active: boolean;
}) {
  const { t } = useTranslation();
  if (plan.length === 0) return null;
  return (
    <section
      data-testid="live-plan-card"
      className="mb-3 w-full max-w-[45rem] rounded-xl border border-border/60 bg-card/40 px-3.5 py-3 sm:px-4"
    >
      <ol
        aria-label={t("thread.composer.goalPlanListAria")}
        className="m-0 flex min-w-0 list-none flex-col gap-2 p-0"
      >
        {plan.map((item, index) => (
          <li
            key={`${index}-${item.step}`}
            data-status={item.status}
            aria-current={item.status === "in_progress" ? "step" : undefined}
            className="flex min-w-0 items-start gap-2.5 text-[14px] leading-5"
          >
            <StepMarker status={item.status} active={active} />
            <span
              className={cn(
                "min-w-0 flex-1 break-words [overflow-wrap:anywhere]",
                item.status === "completed" && "text-muted-foreground/70",
                item.status === "in_progress" && "font-medium text-foreground",
                item.status === "pending" && "text-muted-foreground",
              )}
            >
              <span className="sr-only">{t(STATUS_LABEL_KEY[item.status])}: </span>
              {item.step}
            </span>
          </li>
        ))}
      </ol>
    </section>
  );
}
