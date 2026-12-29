import { Circle, CircleCheck } from "lucide-react";
import { useTranslation } from "react-i18next";

import { cn } from "@/lib/utils";
import type { GoalPlanStep, GoalPlanStepStatus } from "@/lib/types";

const STATUS_LABEL_KEY: Record<GoalPlanStepStatus, string> = {
  pending: "thread.composer.goalPlanStatusPending",
  in_progress: "thread.composer.goalPlanStatusInProgress",
  completed: "thread.composer.goalPlanStatusCompleted",
};

function StepMarker({ status }: { status: GoalPlanStepStatus }) {
  const box = "mt-[2px] inline-flex h-4 w-4 shrink-0 items-center justify-center";
  if (status === "completed") {
    return (
      <span className={cn(box, "text-muted-foreground/60")}>
        <CircleCheck className="h-4 w-4" strokeWidth={1.75} aria-hidden />
      </span>
    );
  }
  if (status === "in_progress") {
    return (
      <span className={box} aria-hidden>
        <span className="inline-grid h-3 w-3 grid-cols-2 place-items-center gap-[2px]">
          <span className="h-1 w-1 rounded-full bg-foreground/75" />
          <span className="h-1 w-1 rounded-full bg-foreground/45" />
          <span className="h-1 w-1 rounded-full bg-foreground/45" />
          <span className="h-1 w-1 rounded-full bg-foreground/75" />
        </span>
      </span>
    );
  }
  return (
    <span className={cn(box, "text-muted-foreground/45")}>
      <Circle className="h-4 w-4" strokeWidth={1.6} aria-hidden />
    </span>
  );
}

/**
 * Read-only checklist for the active goal's plan. Rendered purely from the latest
 * `goal_state` snapshot (no timers), so reconnect/replay and window focus need no extra work.
 * Long steps wrap; the surrounding goal sheet owns scrolling.
 */
export function GoalPlanChecklist({
  plan,
  className,
}: {
  plan: readonly GoalPlanStep[];
  className?: string;
}) {
  const { t } = useTranslation();
  if (plan.length === 0) return null;
  return (
    <ol
      aria-label={t("thread.composer.goalPlanListAria")}
      data-goal-plan-list=""
      className={cn("m-0 flex min-w-0 list-none flex-col gap-1.5 p-0", className)}
    >
      {plan.map((item, index) => (
        <li
          key={`${index}-${item.step}`}
          data-status={item.status}
          aria-current={item.status === "in_progress" ? "step" : undefined}
          className="flex min-w-0 items-start gap-2 text-[13px] leading-snug"
        >
          <StepMarker status={item.status} />
          <span
            className={cn(
              "min-w-0 flex-1 break-words [overflow-wrap:anywhere]",
              item.status === "completed" && "text-muted-foreground/65",
              item.status === "in_progress" && "font-medium text-foreground",
              item.status === "pending" && "text-foreground/85",
            )}
          >
            <span className="sr-only">{t(STATUS_LABEL_KEY[item.status])}: </span>
            {item.step}
          </span>
        </li>
      ))}
    </ol>
  );
}

