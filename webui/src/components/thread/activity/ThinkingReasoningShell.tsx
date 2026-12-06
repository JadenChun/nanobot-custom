import { ChevronDown } from "lucide-react";
import { useLayoutEffect, useState, type ReactNode, type Ref } from "react";

import { cn } from "@/lib/utils";

interface ThinkingReasoningShellProps {
  active: boolean;
  expanded: boolean;
  label: string;
  children: ReactNode;
  viewportRef: Ref<HTMLDivElement>;
  contentRef: Ref<HTMLDivElement>;
  fadeTop: boolean;
  fadeBottom: boolean;
  hasDetails?: boolean;
  instantReveal?: boolean;
  headerClassName?: string;
  onToggle: () => void;
  onScroll: () => void;
}

const COLLAPSE_SETTLE_FALLBACK_MS = 240;

export function ThinkingReasoningShell({
  active,
  expanded,
  label,
  children,
  viewportRef,
  contentRef,
  fadeTop,
  fadeBottom,
  hasDetails = true,
  instantReveal = false,
  headerClassName,
  onToggle,
  onScroll,
}: ThinkingReasoningShellProps) {
  const detailsOpen = hasDetails && expanded;
  const [settledCollapsed, setSettledCollapsed] = useState(!detailsOpen);
  const hideCollapsedContent = !detailsOpen && settledCollapsed;

  useLayoutEffect(() => {
    if (detailsOpen) {
      setSettledCollapsed(false);
      return undefined;
    }
    if (instantReveal) {
      setSettledCollapsed(true);
      return undefined;
    }
    const timer = window.setTimeout(
      () => setSettledCollapsed(true),
      COLLAPSE_SETTLE_FALLBACK_MS,
    );
    return () => window.clearTimeout(timer);
  }, [detailsOpen, instantReveal]);

  return (
    <div
      className={cn(
        "flex w-full max-w-[45rem] flex-col",
        active && "thread-working-enter",
      )}
      data-state={active ? "thinking" : "done"}
    >
      {hasDetails ? (
        <button
          type="button"
          data-thread-disclosure=""
          className={cn(
            "group inline-flex min-h-5 items-center self-start gap-1.5 bg-transparent p-0",
            headerClassName,
          )}
          onClick={onToggle}
          aria-expanded={expanded}
          aria-label={label}
          aria-live={active ? "polite" : undefined}
        >
          <span
            className={cn(
              "min-w-0 truncate text-[13px] font-medium leading-[18px] tabular-nums text-muted-foreground/70",
              active && "working-label-pulse",
            )}
          >
            {label}
          </span>
          <span
            className={cn(
              "inline-flex shrink-0 transition-transform [transition-duration:220ms] ease-out",
              "motion-reduce:transition-none",
              expanded && "rotate-180",
            )}
          >
            <ChevronDown
              className={cn(
                "h-3 w-3 text-muted-foreground/60 transition-colors duration-200",
                "group-hover:text-muted-foreground motion-reduce:transition-none",
              )}
              strokeWidth={1.8}
              aria-hidden
            />
          </span>
        </button>
      ) : (
        <div
          className={cn(
            "inline-flex min-h-5 items-center self-start",
            headerClassName,
          )}
          role="status"
          aria-label={label}
          aria-live={active ? "polite" : undefined}
        >
          <span
            className={cn(
              "min-w-0 truncate text-[13px] font-medium leading-[18px] tabular-nums text-muted-foreground/70",
              active && "working-label-pulse",
            )}
          >
            {label}
          </span>
        </div>
      )}

      <div
        {...(!detailsOpen ? { inert: "" } : {})}
        aria-hidden={!detailsOpen}
        onTransitionEnd={(event) => {
          if (
            event.target === event.currentTarget
            && event.propertyName === "grid-template-rows"
            && !detailsOpen
          ) {
            setSettledCollapsed(true);
          }
        }}
        className={cn(
          "grid",
          !instantReveal && "transition-[grid-template-rows,opacity] [transition-duration:220ms] [transition-timing-function:cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none",
          detailsOpen
            ? "grid-rows-[1fr] opacity-100"
            : "pointer-events-none grid-rows-[0fr] opacity-0",
        )}
      >
        <div
          className="relative min-h-0 overflow-hidden"
          style={hideCollapsedContent ? { contentVisibility: "hidden" } : undefined}
        >
          {hasDetails ? (
            <>
              <div
                ref={viewportRef}
                data-thread-activity-scroll=""
                data-testid={detailsOpen ? "agent-activity-scroll" : undefined}
                data-fade-top={fadeTop}
                data-fade-bottom={fadeBottom}
                onScroll={onScroll}
                className={cn(
                  "scrollbar-thin scrollbar-track-transparent mt-1.5 overflow-y-auto pr-1",
                  active ? "max-h-[min(42vh,360px)]" : "max-h-[min(60vh,520px)]",
                )}
              >
                <div ref={contentRef} className="flex flex-col gap-1 pl-1.5">
                  {children}
                </div>
              </div>
              {fadeTop ? (
                <span
                  data-testid="activity-scroll-fade-top"
                  className="pointer-events-none absolute inset-x-0 top-1.5 z-10 h-5 bg-gradient-to-b from-background via-background/70 to-transparent"
                  aria-hidden
                />
              ) : null}
              {fadeBottom ? (
                <span
                  data-testid="activity-scroll-fade-bottom"
                  className="pointer-events-none absolute inset-x-0 bottom-0 z-10 h-5 bg-gradient-to-t from-background via-background/70 to-transparent"
                  aria-hidden
                />
              ) : null}
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
}
