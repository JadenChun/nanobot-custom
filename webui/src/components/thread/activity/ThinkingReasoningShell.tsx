import { ChevronRight } from "lucide-react";
import { useLayoutEffect, useState, type ReactNode, type Ref } from "react";

import { cn } from "@/lib/utils";

interface ThinkingReasoningShellProps {
  active: boolean;
  expanded: boolean;
  label: string;
  /** Trailing metadata that never truncates, e.g. the elapsed time. */
  meta?: string;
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
  meta,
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
  const accessibleLabel = [label, meta].filter(Boolean).join(" · ");
  const headerText = <HeaderText active={active} label={label} meta={meta} />;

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
            "group inline-flex min-h-5 max-w-full items-start self-start gap-1.5 bg-transparent p-0 text-left sm:items-center",
            headerClassName,
          )}
          onClick={onToggle}
          aria-expanded={expanded}
          aria-label={accessibleLabel}
          aria-live={active ? "polite" : undefined}
        >
          {headerText}
          <span
            className={cn(
              "mt-[3px] inline-flex shrink-0 transition-transform [transition-duration:220ms] ease-out sm:mt-0",
              "motion-reduce:transition-none",
              expanded && "rotate-90",
            )}
          >
            <ChevronRight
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
            "inline-flex min-h-5 max-w-full items-start self-start text-left sm:items-center",
            headerClassName,
          )}
          role="status"
          aria-label={accessibleLabel}
          aria-live={active ? "polite" : undefined}
        >
          {headerText}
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
                <div ref={contentRef} className="flex flex-col gap-1.5 pl-0">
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

/**
 * Label and trailing meta. Phones show the label in full, wrapped with the time
 * beside its first line; from `sm` up the label truncates and the time never does.
 */
function HeaderText({
  active,
  label,
  meta,
}: {
  active: boolean;
  label: string;
  meta?: string;
}) {
  const textClass = "text-[13px] font-medium leading-[18px] tabular-nums text-muted-foreground/70";
  const wrapOnPhone = "break-words [overflow-wrap:anywhere] sm:truncate";
  if (!meta) {
    return (
      <span className={cn("min-w-0", wrapOnPhone, textClass, active && "working-label-pulse")}>
        {label}
      </span>
    );
  }
  return (
    <span
      aria-hidden
      data-working-header=""
      className={cn("flex min-w-0 items-start gap-1.5 sm:items-baseline", textClass)}
    >
      <span
        data-working-label=""
        className={cn("min-w-0 shrink", wrapOnPhone, active && "working-label-pulse")}
      >
        {label}
      </span>
      <span
        data-working-meta=""
        className="shrink-0 whitespace-nowrap font-normal text-muted-foreground/55"
      >
        {meta}
      </span>
    </span>
  );
}
