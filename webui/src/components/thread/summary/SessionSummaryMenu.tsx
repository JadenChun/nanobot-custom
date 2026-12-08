import { type Ref } from "react";
import { ListTodo, X } from "lucide-react";
import { useTranslation } from "react-i18next";

import {
  SessionSummarySections,
  type SessionSummarySectionsProps,
} from "@/components/thread/summary/SessionSummarySections";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Sheet, SheetContent, SheetDescription, SheetTitle } from "@/components/ui/sheet";
import { useMobileBack } from "@/hooks/useMobileBack";
import { cn } from "@/lib/utils";

export interface SessionSummaryMenuProps {
  triggerRef?: Ref<HTMLButtonElement>;
  /**
   * "menu" opens the popover (sheet on the mobile runtime); "card" means the gutter card
   * can show, so the button keeps toggling it as before (plan D6).
   */
  mode: "menu" | "card";
  cardVisible: boolean;
  onToggleCard: () => void;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** Use a bottom sheet instead of a popover. */
  sheet: boolean;
  /**
   * Called just before a row opens an item in the side panel (not for jumps or inserted
   * references), so the shell can bring the menu back when that item is dismissed.
   */
  onOpenItem?: () => void;
  sections: Omit<SessionSummarySectionsProps, "active">;
}

const TRIGGER_CLASS = cn(
  "host-no-drag h-8 w-8 shrink-0 rounded-full text-muted-foreground/85",
  "hover:bg-accent/40 hover:text-foreground",
);

/** Runs a row action, then closes the menu so the opened tab is what the user sees. */
function closeAfter<A extends unknown[]>(
  action: ((...args: A) => void) | undefined,
  close: () => void,
  beforeAction?: () => void,
): ((...args: A) => void) | undefined {
  if (!action) return undefined;
  return (...args: A) => {
    beforeAction?.();
    action(...args);
    close();
  };
}

export function SessionSummaryMenu({
  triggerRef,
  mode,
  cardVisible,
  onToggleCard,
  open,
  onOpenChange,
  sheet,
  onOpenItem,
  sections,
}: SessionSummaryMenuProps) {
  const { t } = useTranslation("common");
  const menuOpen = mode === "menu" && open;
  const pressed = mode === "card" ? cardVisible : menuOpen;
  const close = () => onOpenChange(false);
  // Android Back dismisses the bottom sheet first; an item opened from it goes back to it.
  useMobileBack(() => {
    close();
    return true;
  }, sheet && menuOpen);

  const wrapped: Omit<SessionSummarySectionsProps, "active"> = {
    ...sections,
    onOpenActivity: closeAfter(sections.onOpenActivity, close, onOpenItem) ?? sections.onOpenActivity,
    onOpenProcess: closeAfter(sections.onOpenProcess, close, onOpenItem),
    onRevealFileChange: closeAfter(sections.onRevealFileChange, close, onOpenItem),
    artifacts: sections.artifacts && {
      ...sections.artifacts,
      onOpenArtifact: closeAfter(sections.artifacts.onOpenArtifact, close, onOpenItem)
        ?? sections.artifacts.onOpenArtifact,
      onReferenceArtifact: closeAfter(sections.artifacts.onReferenceArtifact, close),
      resolveJumpToTurn: sections.artifacts.resolveJumpToTurn
        ? (artifact) => {
            const jump = sections.artifacts?.resolveJumpToTurn?.(artifact);
            return jump ? () => { jump(); close(); } : null;
          }
        : undefined,
    },
    subagents: sections.subagents && {
      ...sections.subagents,
      onOpenHistory: closeAfter(sections.subagents.onOpenHistory, close, onOpenItem)
        ?? sections.subagents.onOpenHistory,
    },
  };

  const header = (
    <div className="flex items-center justify-between gap-2 border-b border-border/50 px-4 py-2.5">
      <div className="flex min-w-0 items-center gap-1.5 text-[12.5px] font-medium text-foreground">
        <ListTodo className="h-3.5 w-3.5 shrink-0 text-muted-foreground/80" aria-hidden />
        <span className="truncate">{t("thread.sessionInfo.title")}</span>
      </div>
      {sheet ? null : (
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label={t("common.close", { defaultValue: "Close" })}
          onClick={close}
          className="-mr-1.5 h-7 w-7 shrink-0 rounded-full text-muted-foreground/80 hover:bg-accent/40 hover:text-foreground"
        >
          <X className="h-3.5 w-3.5" aria-hidden />
        </Button>
      )}
    </div>
  );
  const body = (
    <div
      data-testid="session-summary-menu-body"
      className="scrollbar-thin scrollbar-track-transparent max-h-[min(65vh,28rem)] overflow-y-auto overscroll-contain px-2 py-2"
    >
      <SessionSummarySections {...wrapped} active={menuOpen} />
    </div>
  );
  const triggerIcon = <ListTodo className="h-4 w-4 stroke-[1.75]" aria-hidden />;

  if (sheet) {
    return (
      <>
        <Button
          ref={triggerRef}
          type="button"
          variant="ghost"
          size="icon"
          aria-label={t("thread.header.sessionInfo")}
          aria-haspopup="dialog"
          aria-expanded={menuOpen}
          aria-pressed={menuOpen}
          onClick={() => onOpenChange(!open)}
          className={cn(TRIGGER_CLASS, menuOpen && "bg-accent/45 text-foreground")}
        >
          {triggerIcon}
        </Button>
        <Sheet open={menuOpen} onOpenChange={onOpenChange}>
          <SheetContent
            side="bottom"
            showCloseButton={false}
            data-testid="session-summary-menu"
            className="max-h-[85dvh] gap-0 rounded-t-2xl border-t border-border/60 p-0 pb-[env(safe-area-inset-bottom)]"
          >
            <SheetTitle className="sr-only">{t("thread.sessionInfo.title")}</SheetTitle>
            <SheetDescription className="sr-only">
              {t("thread.header.sessionInfo")}
            </SheetDescription>
            <div className="flex items-center justify-between gap-2 border-b border-border/50 px-4 py-3">
              <div className="flex min-w-0 items-center gap-1.5 text-[13px] font-medium text-foreground">
                <ListTodo className="h-4 w-4 shrink-0 text-muted-foreground/80" aria-hidden />
                <span className="truncate">{t("thread.sessionInfo.title")}</span>
              </div>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                aria-label={t("common.close", { defaultValue: "Close" })}
                onClick={close}
                className="-mr-2 h-9 w-9 shrink-0 rounded-full text-muted-foreground/80"
              >
                <X className="h-4 w-4" aria-hidden />
              </Button>
            </div>
            <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto overscroll-contain px-2 py-2">
              <SessionSummarySections {...wrapped} active={menuOpen} />
            </div>
          </SheetContent>
        </Sheet>
      </>
    );
  }

  return (
    <Popover open={menuOpen} onOpenChange={onOpenChange}>
      <PopoverTrigger asChild>
        <Button
          ref={triggerRef}
          type="button"
          variant="ghost"
          size="icon"
          aria-label={t("thread.header.sessionInfo")}
          aria-pressed={pressed}
          onClick={(event) => {
            // In card mode the button toggles the gutter card, not the popover.
            if (mode !== "card") return;
            event.preventDefault();
            onToggleCard();
          }}
          className={cn(TRIGGER_CLASS, pressed && "bg-accent/45 text-foreground")}
        >
          {triggerIcon}
        </Button>
      </PopoverTrigger>
      <PopoverContent
        align="end"
        sideOffset={8}
        data-testid="session-summary-menu"
        className="w-[min(23rem,calc(100vw-1.5rem))] overflow-hidden rounded-2xl border border-border/75 bg-popover/98 p-0 shadow-[0_12px_36px_rgba(15,23,42,0.16)] dark:border-white/10 dark:shadow-[0_14px_40px_rgba(0,0,0,0.45)]"
      >
        {header}
        {body}
      </PopoverContent>
    </Popover>
  );
}
