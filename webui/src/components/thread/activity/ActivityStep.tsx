import type { CSSProperties, ReactNode } from "react";
import type { LucideIcon } from "lucide-react";

import { StreamingLabelSheen } from "@/components/MessageBubble";
import { cn } from "@/lib/utils";

export type ActivityStepTone = "neutral" | "active" | "success" | "error";

export interface ActivityStepProps {
  icon?: LucideIcon;
  marker?: ReactNode;
  label: ReactNode;
  /** Optional second line, used for live progress detail under the label. */
  description?: ReactNode;
  ariaLabel?: string;
  active?: boolean;
  tone?: ActivityStepTone;
  className?: string;
  contentClassName?: string;
  labelClassName?: string;
  markerClassName?: string;
  style?: CSSProperties;
}

export function ActivityStep({
  marker,
  label,
  description,
  ariaLabel,
  active = false,
  tone = active ? "active" : "neutral",
  className,
  contentClassName,
  labelClassName,
  style,
}: ActivityStepProps) {
  const hasMarker = marker !== undefined && marker !== null;
  return (
    <div
      data-testid="activity-step"
      aria-label={ariaLabel}
      className={cn(
        "relative min-w-0",
        hasMarker
          ? "grid grid-cols-[1.125rem_minmax(0,1fr)] gap-2 py-0.5 text-[13px] leading-5"
          : "flex flex-col py-1 text-[13.5px] leading-[1.45]",
        className,
      )}
      style={style}
    >
      {hasMarker ? (
        <span
          className={cn(
            "flex h-5 w-[1.125rem] shrink-0 items-start justify-center pt-[3px]",
          )}
          aria-hidden
        >
          {marker}
        </span>
      ) : null}
      <div className={cn("min-w-0", contentClassName)}>
        <div
          data-testid="activity-line"
          title={typeof label === "string" ? label : undefined}
          className="flex min-w-0 items-center gap-1.5 overflow-hidden whitespace-nowrap"
        >
          <StreamingLabelSheen
            active={active}
            className={cn(
              "min-w-0 flex-1 truncate font-medium",
              tone === "error" ? "text-destructive/78" : "text-muted-foreground/85",
              labelClassName,
            )}
          >
            {label}
          </StreamingLabelSheen>
        </div>
        {description ? (
          <div data-testid="activity-description" className="mt-1 min-w-0">
            {description}
          </div>
        ) : null}
      </div>
    </div>
  );
}
