import * as Dialog from "@radix-ui/react-dialog";
import { Check, ChevronDown, Maximize2, Minimize2, X, type LucideIcon } from "lucide-react";
import {
  createContext,
  useCallback,
  useContext,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
  type RefObject,
} from "react";
import { useTranslation } from "react-i18next";

import type { InspectorTabKey } from "@/components/thread/inspector-tabs";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { MIN_DOCKED_CHAT_WIDTH, MIN_PANE_WIDTH_WITH_DOCKED_SUMMARY } from "./thread-column-layout";
import { releaseFocusWithin } from "@/hooks/useExitPresence";
import { cn } from "@/lib/utils";

// Laptop-sized windows (about 1000px wide with the sidebar open) should still dock the panel.
const MIN_INSPECTOR_WIDTH = 340;
const MAX_INSPECTOR_WIDTH = 960;
export const MIN_INSPECTOR_DOCK_WIDTH = MIN_DOCKED_CHAT_WIDTH + MIN_INSPECTOR_WIDTH;
/** Upper bound for the docked exit animation (`thread-inspector-dock-out`). */
const INSPECTOR_DOCK_EXIT_FALLBACK_MS = 400;
/** Matches the `duration-200` exit of the full-screen inspector dialog, plus margin. */
const INSPECTOR_MODAL_EXIT_MS = 240;
const INSPECTOR_DIALOG_MOTION_CLASS = cn(
  "duration-200 ease-out",
  "data-[state=open]:animate-in data-[state=open]:fade-in-0",
  "data-[state=open]:slide-in-from-right-6 rtl:data-[state=open]:slide-in-from-left-6",
  "data-[state=closed]:animate-out data-[state=closed]:fade-out-0",
  "data-[state=closed]:slide-out-to-right-6 rtl:data-[state=closed]:slide-out-to-left-6",
);

/**
 * False while a closed inspector is kept mounted for its exit animation, so the
 * full-screen dialog variant can play its close transition with its last content.
 */
const InspectorPresenceContext = createContext(true);

type InspectorPhase = "open" | "exiting" | "closed";

export interface InspectorTab {
  key: InspectorTabKey;
  label: string;
  closeLabel: string;
  icon: LucideIcon;
  content: ReactNode;
}

interface ThreadInspectorProps {
  tabs: InspectorTab[];
  selected: InspectorTabKey | null;
  containerWidth: number;
  reserveSummary?: boolean;
  forceSheet?: boolean;
  visible: boolean;
  headerActions?: ReactNode;
  /** The panel fills the whole shell and the chat pane is collapsed (plan 4.7). */
  fullView?: boolean;
  /** Offered in docked mode only; absent means the panel cannot enter full view. */
  onToggleFullView?: () => void;
  /** Chat title shown at the start of the header in full view, where the chat pane is hidden. */
  fullViewTitle?: string;
  onSelect: (key: InspectorTabKey) => void;
  onClose: (key: InspectorTabKey) => void;
}

export function ThreadInspector({
  tabs,
  selected,
  containerWidth,
  reserveSummary = false,
  forceSheet = false,
  visible,
  headerActions,
  fullView = false,
  onToggleFullView,
  fullViewTitle,
  onSelect,
  onClose,
}: ThreadInspectorProps) {
  const { t } = useTranslation();
  const id = useId();
  const [preferredWidth, setPreferredWidth] = useState<number | null>(null);
  const tabRefs = useRef<Partial<Record<InspectorTabKey, HTMLButtonElement | null>>>({});
  const stripRef = useRef<HTMLDivElement>(null);
  const [stripOverflow, setStripOverflow] = useState({ start: false, end: false });
  const dragRef = useRef<{ pointer: number; startX: number; width: number; direction: number } | null>(null);

  // Keep the panel mounted while it animates closed. The docked panel animates
  // its width (see `.thread-inspector-dock` in globals.css) so the chat column
  // eases into the freed space instead of snapping.
  const open = selected !== null && visible;
  const [phase, setPhase] = useState<InspectorPhase>(open ? "open" : "closed");
  const [prevOpen, setPrevOpen] = useState(open);
  if (prevOpen !== open) {
    setPrevOpen(open);
    setPhase(open ? "open" : "exiting");
  }
  const exiting = phase === "exiting";
  const asideRef = useRef<HTMLElement>(null);
  const lastShownRef = useRef<{ tabs: InspectorTab[]; selected: InspectorTabKey; forceSheet: boolean } | null>(null);
  if (selected !== null) lastShownRef.current = { tabs, selected, forceSheet };
  const sheet = selected === null && exiting ? lastShownRef.current?.forceSheet : forceSheet;
  const docked = !sheet && containerWidth >= MIN_INSPECTOR_DOCK_WIDTH;
  const maxWidth = Math.max(MIN_INSPECTOR_WIDTH, Math.min(MAX_INSPECTOR_WIDTH, containerWidth - MIN_DOCKED_CHAT_WIDTH));
  const clampWidth = (width: number) => Math.min(maxWidth, Math.max(MIN_INSPECTOR_WIDTH, Math.round(width)));
  // Only adjust the default. A manual resize takes precedence over the summary.
  const roomBesideSummary = containerWidth - MIN_PANE_WIDTH_WITH_DOCKED_SUMMARY;
  const defaultWidth = reserveSummary && roomBesideSummary >= MIN_INSPECTOR_WIDTH
    ? Math.min(containerWidth * 0.44, roomBesideSummary)
    : containerWidth * 0.44;
  const dockedWidth = clampWidth(preferredWidth ?? defaultWidth);
  const width = fullView ? containerWidth : dockedWidth;

  useLayoutEffect(() => {
    if (!exiting) return;
    const finish = () => setPhase("closed");
    if (docked) {
      const element = asideRef.current;
      // Runs before the thread shell's layout effects, whose focus return only
      // restores focus that fell back to the document body.
      releaseFocusWithin(element);
      const animationName = element ? getComputedStyle(element).animationName : "";
      // As in Radix Presence: with no exit animation running (reduced motion,
      // styles unavailable), unmount right away instead of waiting.
      if (!animationName || animationName === "none") {
        finish();
        return;
      }
      const timer = window.setTimeout(finish, INSPECTOR_DOCK_EXIT_FALLBACK_MS);
      return () => window.clearTimeout(timer);
    }
    const timer = window.setTimeout(finish, INSPECTOR_MODAL_EXIT_MS);
    return () => window.clearTimeout(timer);
  }, [docked, exiting]);

  const measureStrip = useCallback(() => {
    const strip = stripRef.current;
    if (!strip) return;
    // scrollLeft is negative in RTL, so compare magnitudes.
    const offset = Math.abs(strip.scrollLeft);
    const next = {
      start: offset > 1,
      end: offset + strip.clientWidth < strip.scrollWidth - 1,
    };
    setStripOverflow((previous) => (
      previous.start === next.start && previous.end === next.end ? previous : next
    ));
  }, []);
  const tabCount = (selected !== null ? tabs : lastShownRef.current?.tabs)?.length ?? 0;
  const shownSelected = selected ?? lastShownRef.current?.selected ?? null;
  useLayoutEffect(() => {
    const strip = stripRef.current;
    if (!strip) return;
    const tab = shownSelected ? tabRefs.current[shownSelected]?.parentElement : null;
    if (tab) {
      const stripBox = strip.getBoundingClientRect();
      const tabBox = tab.getBoundingClientRect();
      if (tabBox.left < stripBox.left) strip.scrollLeft -= stripBox.left - tabBox.left;
      else if (tabBox.right > stripBox.right) strip.scrollLeft += tabBox.right - stripBox.right;
    }
    measureStrip();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measureStrip);
    observer.observe(strip);
    return () => observer.disconnect();
  }, [docked, measureStrip, shownSelected, tabCount, width]);

  const view = selected !== null
    ? { tabs, selected }
    : exiting ? lastShownRef.current : null;
  if (!view) return null;
  const shown = visible || exiting;
  const closeTab = (key: InspectorTabKey) => {
    // Mirrors the reducer: the right neighbour takes over, else the left one.
    const index = tabs.findIndex((tab) => tab.key === key);
    const neighbour = tabs[index + 1] ?? tabs[index - 1];
    onClose(key);
    if (neighbour) tabRefs.current[neighbour.key]?.focus({ preventScroll: true });
  };

  const panels = (
    <>
      {view.tabs.map((tab, index) => (
        <div
          key={tab.key}
          id={docked ? `${id}-${index}-panel` : undefined}
          role={docked ? "tabpanel" : undefined}
          aria-labelledby={docked ? `${id}-${index}` : undefined}
          tabIndex={docked && tab.key === view.selected ? 0 : undefined}
          hidden={tab.key !== view.selected}
          // Revealing a hidden panel restarts the fade, so switching tabs cross-fades.
          className={tab.key !== view.selected
            ? "hidden"
            : docked
              ? "flex min-h-0 flex-1 animate-in fade-in-0 duration-150 ease-out"
              : "contents"}
        >
          {tab.content}
        </div>
      ))}
    </>
  );

  return (
    <InspectorPresenceContext.Provider value={!exiting}>
      <aside
        ref={asideRef}
        hidden={!shown}
        aria-label={docked ? t("thread.inspector.label", "Chat side panel") : undefined}
        data-state={exiting ? "closed" : "open"}
        className={!shown ? "hidden" : docked
            ? cn(
                "thread-inspector-dock relative min-h-0 min-w-0 shrink-0 bg-background",
                exiting && "pointer-events-none",
              )
            : "contents"}
        style={docked ? { width } : undefined}
        onAnimationEnd={(event) => {
          if (exiting && event.target === event.currentTarget) setPhase("closed");
        }}
      >
        {docked ? (
          <>
            {fullView ? null : (
            <button
              type="button"
              role="separator"
              aria-orientation="vertical"
              aria-label={t("thread.inspector.resize", "Resize side panel")}
              aria-valuemin={MIN_INSPECTOR_WIDTH}
              aria-valuemax={maxWidth}
              aria-valuenow={width}
              className="absolute inset-y-0 start-0 z-20 w-2 -translate-x-1/2 cursor-col-resize touch-none hover:bg-foreground/10 focus-visible:bg-foreground/15 focus-visible:outline-none rtl:translate-x-1/2"
              onPointerDown={(event) => {
                if (event.button !== 0) return;
                event.preventDefault();
                dragRef.current = {
                  pointer: event.pointerId,
                  startX: event.clientX,
                  width,
                  direction: getComputedStyle(event.currentTarget).direction === "rtl" ? 1 : -1,
                };
                event.currentTarget.setPointerCapture(event.pointerId);
              }}
              onPointerMove={(event) => {
                const drag = dragRef.current;
                if (drag?.pointer !== event.pointerId) return;
                setPreferredWidth(clampWidth(drag.width + (event.clientX - drag.startX) * drag.direction));
              }}
              onLostPointerCapture={() => { dragRef.current = null; }}
              onKeyDown={(event) => {
                const direction = getComputedStyle(event.currentTarget).direction === "rtl" ? 1 : -1;
                switch (event.key) {
                  case "ArrowLeft": setPreferredWidth(clampWidth(width - 24 * direction)); break;
                  case "ArrowRight": setPreferredWidth(clampWidth(width + 24 * direction)); break;
                  case "Home": setPreferredWidth(MIN_INSPECTOR_WIDTH); break;
                  case "End": setPreferredWidth(maxWidth); break;
                  default: return;
                }
                event.preventDefault();
              }}
            />
            )}
            {/* Fixed-width content clipped by the animating aside, so it slides with
                the panel edge instead of reflowing on every frame. */}
            <div className="absolute inset-0 overflow-hidden">
              <div
                className={cn(
                  "absolute inset-y-0 start-0 flex min-h-0 flex-col",
                  !fullView && "border-s border-border/70",
                )}
                style={{ width }}
              >
                <div className="flex h-10 shrink-0 items-center gap-1 border-b border-border/60 px-2">
                  {fullView && fullViewTitle ? (
                    <div
                      data-testid="inspector-full-view-title"
                      title={fullViewTitle}
                      className="max-w-[min(30%,18rem)] shrink-0 truncate border-e border-border/60 pe-3 ps-1.5 text-[12px] font-medium text-muted-foreground"
                    >
                      {fullViewTitle}
                    </div>
                  ) : null}
                  <div className="relative min-w-0 flex-1">
                    <div
                      ref={stripRef}
                      role="tablist"
                      aria-label={t("thread.inspector.tabs", "Open previews")}
                      className="scrollbar-none flex min-w-0 items-center gap-1 overflow-x-auto"
                      onScroll={measureStrip}
                    >
                      {view.tabs.map((tab, index) => (
                        <div key={tab.key} role="presentation" className={cn(
                          "group/tab flex h-8 min-w-28 max-w-60 flex-1 shrink-0 items-center rounded-md border border-transparent text-sm transition-colors duration-150",
                          tab.key === view.selected ? "border-border/70 bg-muted/60 text-foreground" : "text-muted-foreground hover:bg-muted/40 hover:text-foreground",
                        )}>
                          <button
                            ref={(element) => { tabRefs.current[tab.key] = element; }}
                            type="button"
                            role="tab"
                            id={`${id}-${index}`}
                            aria-selected={tab.key === view.selected}
                            aria-controls={`${id}-${index}-panel`}
                            tabIndex={tab.key === view.selected ? 0 : -1}
                            title={tab.label}
                            className="flex h-full min-w-0 flex-1 items-center gap-2 rounded-md px-2.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
                            onClick={() => onSelect(tab.key)}
                            onKeyDown={(event) => {
                              const direction = getComputedStyle(event.currentTarget).direction === "rtl" ? -1 : 1;
                              let nextIndex: number;
                              switch (event.key) {
                                case "ArrowLeft": nextIndex = (index - direction + view.tabs.length) % view.tabs.length; break;
                                case "ArrowRight": nextIndex = (index + direction + view.tabs.length) % view.tabs.length; break;
                                case "Home": nextIndex = 0; break;
                                case "End": nextIndex = view.tabs.length - 1; break;
                                case "Delete": event.preventDefault(); closeTab(tab.key); return;
                                default: return;
                              }
                              event.preventDefault();
                              const next = view.tabs[nextIndex].key;
                              onSelect(next);
                              tabRefs.current[next]?.focus();
                            }}
                          >
                            <tab.icon className="size-4 shrink-0" aria-hidden />
                            <span className="truncate">{tab.label}</span>
                          </button>
                          <Button
                            type="button"
                            variant="ghost"
                            size="icon"
                            className={cn("me-0.5 size-7 shrink-0 text-muted-foreground", tab.key !== view.selected && "invisible group-hover/tab:visible group-focus-within/tab:visible")}
                            aria-label={tab.closeLabel}
                            title={tab.closeLabel}
                            onClick={() => closeTab(tab.key)}
                          >
                            <X className="size-3.5" aria-hidden />
                          </Button>
                        </div>
                      ))}
                    </div>
                    {stripOverflow.start ? (
                      <span
                        aria-hidden
                        data-testid="inspector-tabs-fade-start"
                        className="pointer-events-none absolute inset-y-0 start-0 w-6 bg-gradient-to-r from-background to-transparent rtl:bg-gradient-to-l"
                      />
                    ) : null}
                    {stripOverflow.end ? (
                      <span
                        aria-hidden
                        data-testid="inspector-tabs-fade-end"
                        className="pointer-events-none absolute inset-y-0 end-0 w-6 bg-gradient-to-l from-background to-transparent rtl:bg-gradient-to-r"
                      />
                    ) : null}
                  </div>
                  {stripOverflow.start || stripOverflow.end ? (
                    <DropdownMenu>
                      <DropdownMenuTrigger asChild>
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon"
                          className="size-8 shrink-0 text-muted-foreground"
                          aria-label={t("thread.inspector.moreTabs", "Show all tabs")}
                          title={t("thread.inspector.moreTabs", "Show all tabs")}
                        >
                          <ChevronDown className="size-4" aria-hidden />
                        </Button>
                      </DropdownMenuTrigger>
                      <DropdownMenuContent align="end" className="max-w-80">
                        {view.tabs.map((tab) => (
                          <DropdownMenuItem
                            key={tab.key}
                            className="gap-2"
                            onSelect={() => {
                              onSelect(tab.key);
                              window.requestAnimationFrame(() => tabRefs.current[tab.key]?.focus({ preventScroll: true }));
                            }}
                          >
                            <tab.icon className="size-4 shrink-0" aria-hidden />
                            <span className="min-w-0 flex-1 truncate">{tab.label}</span>
                            {tab.key === view.selected ? <Check className="size-3.5 shrink-0" aria-hidden /> : null}
                          </DropdownMenuItem>
                        ))}
                      </DropdownMenuContent>
                    </DropdownMenu>
                  ) : null}
                  {headerActions ? (
                    <div
                      data-testid="inspector-header-actions"
                      className="flex shrink-0 items-center gap-1"
                    >
                      {headerActions}
                    </div>
                  ) : null}
                  {onToggleFullView ? (
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      data-testid="inspector-full-view-toggle"
                      className="size-8 shrink-0 text-muted-foreground"
                      aria-pressed={fullView}
                      aria-label={fullView
                        ? t("thread.inspector.exitFullView", "Exit full view")
                        : t("thread.inspector.enterFullView", "Enter full view")}
                      title={fullView
                        ? t("thread.inspector.exitFullView", "Exit full view")
                        : t("thread.inspector.enterFullView", "Enter full view")}
                      onClick={onToggleFullView}
                    >
                      {fullView
                        ? <Minimize2 className="size-4" aria-hidden />
                        : <Maximize2 className="size-4" aria-hidden />}
                    </Button>
                  ) : null}
                </div>
                {panels}
              </div>
            </div>
          </>
        ) : panels}
      </aside>
    </InspectorPresenceContext.Provider>
  );
}

export function ThreadInspectorDialog({
  children,
  focusRef,
  onClose,
  testId,
}: {
  children: ReactNode;
  focusRef: RefObject<HTMLButtonElement>;
  onClose: () => void;
  testId?: string;
}) {
  const open = useContext(InspectorPresenceContext);
  const contentRef = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (!open) releaseFocusWithin(contentRef.current);
  }, [open]);
  return (
    <Dialog.Root open={open} onOpenChange={(next) => { if (!next && open) onClose(); }}>
      <Dialog.Portal>
        <Dialog.Content
          ref={contentRef}
          aria-modal="true"
          className={cn(
            "fixed inset-0 z-50 flex min-h-0 flex-col overflow-hidden bg-background pb-[env(safe-area-inset-bottom)] pt-[env(safe-area-inset-top)]",
            INSPECTOR_DIALOG_MOTION_CLASS,
          )}
          data-testid={testId}
          onOpenAutoFocus={(event) => {
            event.preventDefault();
            focusRef.current?.focus({ preventScroll: true });
          }}
          onCloseAutoFocus={(event) => event.preventDefault()}
        >
          {children}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
