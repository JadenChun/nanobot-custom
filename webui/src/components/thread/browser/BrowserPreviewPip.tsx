import {
  Maximize2,
  Minimize2,
  Minus,
  Hand,
  X,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type SyntheticEvent,
} from "react";
import { createPortal } from "react-dom";
import { useTranslation } from "react-i18next";

import {
  clampPipOffset,
  pipDropTarget,
  type PipCorner,
  type PipPlacement,
  type PipSize,
} from "@/components/thread/ComputerUseLiveView";
import { Button } from "@/components/ui/button";
import { browserViewStatus, useBrowserViewFrame } from "@/hooks/useBrowserViews";
import { useMediaQuery } from "@/hooks/useMediaQuery";
import type { BrowserViewLifecycleState, BrowserViewState } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useOptionalClient } from "@/providers/ClientProvider";

const BROWSER_PIP_STORAGE_KEY = "kohaku.browser.pip.v1";
const CORNER_ORDER: readonly PipCorner[] = ["tr", "br", "bl", "tl"];
const DRAG_THRESHOLD_PX = 4;
const PIP_MARGIN_PX = 12;
const PIP_BOTTOM_INSET_PX = 112;
const PIP_COMPACT_WIDTH_REM = 18;
const PIP_LARGE_WIDTH_REM = 34;
const PIP_FRAME_MAX_VIEWPORT = 0.45;
const PIP_SETTLE_MS = 220;
const PIP_SETTLE_EASING = "cubic-bezier(0.2, 0, 0, 1)";
const PIP_CONTROL_SELECTOR = "button, a, input, select, textarea, [role='tab']";

interface BrowserPipPrefs {
  placement: PipPlacement;
  size: PipSize;
}

const DEFAULT_BROWSER_PIP_PREFS: BrowserPipPrefs = { placement: "tr", size: "compact" };

function isPipCorner(value: unknown): value is PipCorner {
  return CORNER_ORDER.includes(value as PipCorner);
}

function readBrowserPipPrefs(): BrowserPipPrefs {
  try {
    const raw = window.localStorage.getItem(BROWSER_PIP_STORAGE_KEY);
    if (!raw) return DEFAULT_BROWSER_PIP_PREFS;
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return DEFAULT_BROWSER_PIP_PREFS;
    const { placement, size } = parsed as Record<string, unknown>;
    return {
      placement: placement === "dock" || isPipCorner(placement)
        ? placement
        : DEFAULT_BROWSER_PIP_PREFS.placement,
      size: size === "large" ? "large" : "compact",
    };
  } catch {
    return DEFAULT_BROWSER_PIP_PREFS;
  }
}

function writeBrowserPipPrefs(prefs: BrowserPipPrefs): void {
  try {
    window.localStorage.setItem(BROWSER_PIP_STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // Device-local preference only.
  }
}

interface PipBox {
  left: number;
  top: number;
  width: number;
  height: number;
}

const ZERO_BOX: PipBox = { left: 0, top: 0, width: 0, height: 0 };

function toBox(rect: PipBox): PipBox {
  return { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
}

function floatingBox(
  corner: PipCorner,
  width: number,
  height: number,
  area: PipBox,
  rightInset: number,
  bottomInset: number,
): PipBox {
  return {
    left: corner.endsWith("l") ? PIP_MARGIN_PX : area.width - rightInset - PIP_MARGIN_PX - width,
    top: corner.startsWith("t") ? PIP_MARGIN_PX : area.height - bottomInset - height,
    width,
    height,
  };
}

function floatingStyle(corner: PipCorner, rightInset: number, bottomInset: number): CSSProperties {
  return {
    ...(corner.startsWith("t") ? { top: PIP_MARGIN_PX } : { bottom: bottomInset }),
    ...(corner.endsWith("l") ? { left: PIP_MARGIN_PX } : { right: rightInset + PIP_MARGIN_PX }),
  };
}

function dockSlotBox(dock: HTMLElement, heightAt: (width: number) => number): PipBox | null {
  const rail = dock.parentElement;
  if (!rail) return null;
  const bounds = rail.getBoundingClientRect();
  const style = window.getComputedStyle(rail);
  const px = (value: string) => Number.parseFloat(value) || 0;
  const width = bounds.width - px(style.paddingLeft) - px(style.paddingRight);
  if (width <= 0) return null;
  const height = heightAt(width);
  const top = bounds.top + px(style.paddingTop);
  const bottom = bounds.bottom - px(style.paddingBottom) - height;
  const previous = dock.previousElementSibling;
  const below = previous ? previous.getBoundingClientRect().bottom + px(style.rowGap) : top;
  return {
    left: bounds.left + px(style.paddingLeft),
    top: Math.max(top, Math.min(below, bottom)),
    width,
    height,
  };
}

const settling = new WeakMap<HTMLElement, Animation>();

function stopSettling(el: HTMLElement): void {
  settling.get(el)?.cancel();
  settling.delete(el);
}

function settleInto(el: HTMLElement, from: PipBox): void {
  stopSettling(el);
  if (typeof el.animate !== "function") return;
  if (window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches) return;
  const to = el.getBoundingClientRect();
  if (to.width <= 0 || to.height <= 0 || from.width <= 0) return;
  const dx = from.left - to.left;
  const dy = from.top - to.top;
  const scale = from.width / to.width;
  if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5 && Math.abs(scale - 1) < 0.005) return;
  const animation = el.animate(
    [
      { transformOrigin: "0 0", transform: `translate(${dx}px, ${dy}px) scale(${scale})` },
      { transformOrigin: "0 0", transform: "none" },
    ],
    { duration: PIP_SETTLE_MS, easing: PIP_SETTLE_EASING },
  );
  settling.set(el, animation);
  animation.onfinish = () => {
    if (settling.get(el) === animation) settling.delete(el);
  };
}

interface PipDragView {
  target: PipPlacement;
  ghost: Partial<Record<PipPlacement, PipBox>>;
}

interface PipDragSession {
  pointerId: number;
  originX: number;
  originY: number;
  active: boolean;
  aborted: boolean;
  element: HTMLElement | null;
  start: PipBox;
  area: PipBox;
  railWidth: number;
  canDock: boolean;
  target: PipPlacement;
  detach: () => void;
}

const STATUS_DOT_CLASS: Record<BrowserViewLifecycleState, string> = {
  working: "bg-emerald-500",
  paused: "bg-amber-500",
  idle: "bg-muted-foreground/60",
  crashed: "bg-destructive",
};

const STATUS_FALLBACK: Record<BrowserViewLifecycleState, string> = {
  working: "Working",
  paused: "Paused",
  idle: "Idle",
  crashed: "Crashed",
};

export interface BrowserPreviewPipProps {
  sessionKey: string;
  view: BrowserViewState;
  nativeAvailable: boolean;
  onOpenPanel: () => void;
  onMinimize: () => void;
  onCloseBrowser: () => void;
  dock?: HTMLElement | null;
  rightInset?: number;
  bottomInset?: number;
}

/**
 * Session-scoped floating preview card for one chat's in-app browser view.
 * Subscribes only to frames for `sessionKey` / `view.view_id`.
 */
export function BrowserPreviewPip({
  sessionKey,
  view,
  nativeAvailable,
  onOpenPanel,
  onMinimize,
  onCloseBrowser,
  dock = null,
  rightInset = 0,
  bottomInset = PIP_BOTTOM_INSET_PX,
}: BrowserPreviewPipProps) {
  const { t } = useTranslation();
  const client = useOptionalClient()?.client ?? null;
  const narrow = useMediaQuery("(max-width: 639px)");
  const status = browserViewStatus(view);
  const frame = useBrowserViewFrame(sessionKey, view.view_id, status !== "crashed");
  const [prefs, setPrefsState] = useState<BrowserPipPrefs>(readBrowserPipPrefs);
  const [dragView, setDragView] = useState<PipDragView | null>(null);
  const [frameAspect, setFrameAspect] = useState<number | null>(null);
  const layerRef = useRef<HTMLDivElement | null>(null);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const sessionRef = useRef<PipDragSession | null>(null);
  const settleFromRef = useRef<PipBox | null>(null);
  const suppressClickRef = useRef(false);

  const setPrefs = useCallback((update: (prev: BrowserPipPrefs) => BrowserPipPrefs) => {
    setPrefsState((prev) => {
      const next = update(prev);
      writeBrowserPipPrefs(next);
      return next;
    });
  }, []);

  const dockAvailable = !narrow && dock !== null;
  const placement: PipPlacement =
    prefs.placement === "dock" && !dockAvailable ? "tr" : prefs.placement;
  const docked = placement === "dock";
  const corner: PipCorner = placement === "dock" ? "tr" : placement;
  const canDrag = !narrow;
  const fixedSize = narrow || docked;

  const snapshot = {
    placement,
    dock,
    dockAvailable,
    rightInset,
    bottomInset,
    size: prefs.size,
    frameAspect,
    setPrefs,
  };
  const latest = useRef(snapshot);
  useLayoutEffect(() => {
    latest.current = snapshot;
  });

  useLayoutEffect(() => {
    const from = settleFromRef.current;
    settleFromRef.current = null;
    const el = cardRef.current;
    if (el && from) settleInto(el, from);
  });

  useEffect(() => () => sessionRef.current?.detach(), []);

  const releaseCard = (session: PipDragSession, drop: boolean) => {
    setDragView(null);
    const card = cardRef.current;
    if (!card || card !== session.element) return;
    const from = toBox(card.getBoundingClientRect());
    card.style.transform = "";
    const { placement: current, setPrefs: updatePrefs } = latest.current;
    const target = drop ? session.target : current;
    if (target === current) {
      settleInto(card, from);
      return;
    }
    settleFromRef.current = from;
    updatePrefs((prev) => ({ ...prev, placement: target }));
  };

  const endSession = (drop: boolean) => {
    const session = sessionRef.current;
    if (!session) return;
    sessionRef.current = null;
    session.detach();
    if (!session.active) return;
    window.setTimeout(() => {
      suppressClickRef.current = false;
    }, 0);
    if (!session.aborted) releaseCard(session, drop);
  };

  const abortSession = () => {
    const session = sessionRef.current;
    if (!session?.active || session.aborted) return;
    session.aborted = true;
    releaseCard(session, false);
  };

  const activate = (session: PipDragSession, card: HTMLElement): boolean => {
    const layer = layerRef.current;
    if (!layer) return false;
    const current = latest.current;
    const area = toBox(layer.getBoundingClientRect());
    if (area.width <= 0 || area.height <= 0) return false;
    stopSettling(card);
    const start = toBox(card.getBoundingClientRect());
    const local = (box: PipBox): PipBox => ({
      ...box,
      left: box.left - area.left,
      top: box.top - area.top,
    });
    const frameEl = card.querySelector<HTMLElement>("[data-pip-frame]");
    const frameHeight = frameEl ? frameEl.getBoundingClientRect().height : 0;
    const chrome = start.height - frameHeight;
    const aspect = frameEl?.querySelector("img") ? current.frameAspect : null;
    const maxFrame = window.innerHeight * PIP_FRAME_MAX_VIEWPORT;
    const heightAt = (width: number) =>
      chrome + (aspect ? Math.min(width / aspect, maxFrame) : frameHeight);
    const rem =
      Number.parseFloat(window.getComputedStyle(document.documentElement).fontSize) || 16;
    const fromDock = current.placement === "dock";
    const floatWidth = fromDock
      ? Math.min(
          (current.size === "large" ? PIP_LARGE_WIDTH_REM : PIP_COMPACT_WIDTH_REM) * rem,
          current.size === "large" ? Math.max(18 * rem, area.width * 0.6) : Infinity,
          area.width - 2 * PIP_MARGIN_PX,
        )
      : start.width;
    const floatHeight = fromDock ? heightAt(floatWidth) : start.height;
    const ghost: Partial<Record<PipPlacement, PipBox>> = {};
    for (const spot of CORNER_ORDER) {
      ghost[spot] = floatingBox(
        spot, floatWidth, floatHeight, area, current.rightInset, current.bottomInset,
      );
    }
    const dockEl = current.dockAvailable ? current.dock : null;
    const slot = dockEl ? dockSlotBox(dockEl, heightAt) : null;
    if (slot) ghost.dock = local(slot);
    ghost[current.placement] = local(start);
    session.active = true;
    session.element = card;
    session.start = start;
    session.area = area;
    session.railWidth = current.rightInset;
    session.canDock = slot !== null || current.placement === "dock";
    session.target = current.placement;
    suppressClickRef.current = true;
    try {
      card.setPointerCapture?.(session.pointerId);
    } catch {
      // Window listeners still receive pointer events.
    }
    setDragView({ target: current.placement, ghost });
    return true;
  };

  const moveSession = (event: PointerEvent) => {
    const session = sessionRef.current;
    if (!session || event.pointerId !== session.pointerId || session.aborted) return;
    const dx = event.clientX - session.originX;
    const dy = event.clientY - session.originY;
    if (!session.active) {
      if (Math.hypot(dx, dy) < DRAG_THRESHOLD_PX) return;
      const candidate = cardRef.current;
      if (!candidate || !activate(session, candidate)) {
        endSession(false);
        return;
      }
    }
    const card = cardRef.current;
    if (!card || card !== session.element) {
      endSession(false);
      return;
    }
    const offset = clampPipOffset(session.start, dx, dy, session.area);
    card.style.transform = `translate3d(${offset.dx}px, ${offset.dy}px, 0)`;
    const moved = {
      ...session.start,
      left: session.start.left + offset.dx,
      top: session.start.top + offset.dy,
    };
    const target = pipDropTarget(moved, session.area, {
      railWidth: session.railWidth,
      dock: session.canDock,
    });
    if (target !== session.target) {
      session.target = target;
      setDragView((prev) => (prev ? { ...prev, target } : prev));
    }
  };

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    const stale = sessionRef.current;
    if (stale) {
      if (stale.pointerId !== event.pointerId) return;
      endSession(false);
    }
    suppressClickRef.current = false;
    const card = event.currentTarget;
    const target = event.target as Element;
    const surface = target.closest("[data-pip-drag-surface]");
    if (!surface || !card.contains(surface)) return;
    const control = target.closest(PIP_CONTROL_SELECTOR);
    if (control && control !== surface && surface.contains(control)) return;
    const pointerId = event.pointerId;
    const onMove = (e: PointerEvent) => moveSession(e);
    const onUp = (e: PointerEvent) => {
      if (e.pointerId === pointerId) endSession(true);
    };
    const onCancel = (e: PointerEvent) => {
      if (e.pointerId === pointerId) endSession(false);
    };
    const onKey = (e: KeyboardEvent) => {
      const current = sessionRef.current;
      if (e.key !== "Escape" || !current?.active || current.aborted) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      abortSession();
    };
    const onBlur = () => endSession(false);
    const session: PipDragSession = {
      pointerId,
      originX: event.clientX,
      originY: event.clientY,
      active: false,
      aborted: false,
      element: null,
      start: ZERO_BOX,
      area: ZERO_BOX,
      railWidth: 0,
      canDock: false,
      target: latest.current.placement,
      detach: () => {
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        window.removeEventListener("pointercancel", onCancel);
        window.removeEventListener("keydown", onKey, true);
        window.removeEventListener("blur", onBlur);
        const captured = session.element;
        try {
          if (captured?.hasPointerCapture?.(pointerId)) captured.releasePointerCapture(pointerId);
        } catch {
          // Pointer is already released.
        }
      },
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onCancel);
    window.addEventListener("keydown", onKey, true);
    window.addEventListener("blur", onBlur);
    sessionRef.current = session;
  };

  const onClickCapture = (event: ReactMouseEvent) => {
    if (!suppressClickRef.current) return;
    suppressClickRef.current = false;
    event.preventDefault();
    event.stopPropagation();
  };

  const onFrameLoad = (event: SyntheticEvent<HTMLImageElement>) => {
    const { naturalWidth, naturalHeight } = event.currentTarget;
    if (naturalWidth <= 0 || naturalHeight <= 0) return;
    const next = naturalWidth / naturalHeight;
    setFrameAspect((prev) => (prev !== null && Math.abs(prev - next) < 0.001 ? prev : next));
  };

  const site = URL.canParse(view.url)
    ? new URL(view.url).hostname.replace(/^www\./, "")
    : "";
  const localPage = site === "localhost" || site === "127.0.0.1" || site === "[::1]";
  const browserTitle = t("thread.browser.title", "Browser");
  const pageLabel = (localPage && view.title ? view.title : site) || view.title || browserTitle;
  const statusLabel = t(`thread.browser.state.${status}`, STATUS_FALLBACK[status]);
  const sizeLabel = t(
    !fixedSize && prefs.size === "large" ? "thread.computerUse.shrink" : "thread.computerUse.grow",
  );
  const floating = narrow || docked ? undefined : floatingStyle(corner, rightInset, bottomInset);
  const placementAttr = narrow ? "top" : placement;
  const controlClass =
    "size-7 shrink-0 text-muted-foreground hover:text-foreground [@media(pointer:coarse)]:size-9";

  const body = (
    <div
      ref={cardRef}
      role="region"
      aria-label={browserTitle}
      data-testid="browser-preview-pip"
      data-browser-overlay=""
      data-placement={placementAttr}
      data-size={fixedSize ? "compact" : prefs.size}
      data-dragging={dragView ? "true" : undefined}
      data-drop-target={dragView?.target}
      style={floating}
      onPointerDown={canDrag ? onPointerDown : undefined}
      onClickCapture={onClickCapture}
      onDragStart={(event) => event.preventDefault()}
      className={cn(
        "pointer-events-auto overflow-hidden rounded-xl border text-card-foreground",
        docked
          ? "relative w-full"
          : "absolute z-30 border-border/70 bg-card/95 shadow-xl backdrop-blur",
        docked && !dragView && "border-border/55 bg-card/90 shadow-sm dark:border-white/[0.08] dark:bg-card/85",
        !docked && (narrow
          ? "inset-x-3 top-3 w-auto"
          : prefs.size === "large"
            ? "w-[min(34rem,calc(100%-1.5rem))] max-w-[max(18rem,60%)]"
            : "w-72 max-w-[calc(100%-1.5rem)]"),
        !docked && !dragView && "transition-[width] duration-150",
        dragView && "cursor-grabbing select-none border-border/70 bg-card/95 shadow-2xl ring-1 ring-primary/30 backdrop-blur will-change-transform [&_*]:cursor-grabbing",
      )}
    >
      <div
        data-testid="browser-preview-pip-handle"
        onClick={(event) => {
          if (!(event.target as Element).closest("button")) onOpenPanel();
        }}
        data-pip-drag-surface={canDrag ? "" : undefined}
        className={cn(
          "flex items-center gap-0.5 py-1.5 pl-3 pr-1.5 text-xs",
          canDrag && "cursor-grab touch-none select-none active:cursor-grabbing",
        )}
      >
        <span
          className={cn("mr-1.5 size-1.5 shrink-0 rounded-full", STATUS_DOT_CLASS[status])}
          title={statusLabel}
          aria-hidden
        />
        <div
          className="min-w-0 flex-1 truncate font-medium"
          title={site ? `${site} · ${view.title || browserTitle}` : pageLabel}
        >
          {pageLabel}
        </div>
        <span data-testid="browser-preview-badge" className="sr-only">
          {statusLabel}
        </span>
        {!nativeAvailable ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="h-7 shrink-0 gap-1.5 rounded-lg bg-foreground/[0.06] px-2 text-xs hover:bg-foreground/10 [@media(pointer:coarse)]:h-9"
            data-testid="browser-preview-take-over"
            disabled={status === "crashed"}
            onClick={() => client?.takeBrowserControl(sessionKey, !view.user_control)}
          >
            <Hand className="size-3.5" aria-hidden />
            {view.user_control
              ? t("thread.browser.handBack", "Hand back")
              : t("thread.browser.takeOver", "Take over")}
          </Button>
        ) : null}
        {!fixedSize ? (
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className={controlClass}
            aria-label={sizeLabel}
            title={sizeLabel}
            onClick={() =>
              setPrefs((prev) => ({ ...prev, size: prev.size === "large" ? "compact" : "large" }))
            }
          >
            {prefs.size === "large" ? (
              <Minimize2 className="size-3.5" aria-hidden />
            ) : (
              <Maximize2 className="size-3.5" aria-hidden />
            )}
          </Button>
        ) : null}
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className={controlClass}
          aria-label={t("thread.computerUse.hide")}
          title={t("thread.computerUse.hide")}
          onClick={onMinimize}
        >
          <Minus className="size-3.5" aria-hidden />
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className={controlClass}
          aria-label={t("thread.browser.close", "Close browser")}
          title={t("thread.browser.close", "Close browser")}
          onClick={onCloseBrowser}
        >
          <X className="size-3.5" aria-hidden />
        </Button>
      </div>

      <button
        type="button"
        data-testid="browser-preview-tile"
        data-pip-frame=""
        data-pip-drag-surface={canDrag ? "" : undefined}
        className={cn("block w-full bg-muted/40", canDrag && "touch-none")}
        aria-label={t("thread.browser.openPanel", "Open in side panel")}
        onClick={onOpenPanel}
      >
        {frame ? (
          <img
            src={frame}
            alt={view.title || browserTitle}
            draggable={false}
            onLoad={onFrameLoad}
            className="max-h-[45vh] w-full select-none object-contain"
          />
        ) : (
          <div className="flex h-28 items-center justify-center px-3 text-center text-xs text-muted-foreground">
            {status === "crashed"
              ? t("thread.browser.crashed", "This page crashed. The agent can open it again.")
              : t("thread.computerUse.noFrame")}
          </div>
        )}
      </button>
    </div>
  );

  const ghostBox = dragView ? dragView.ghost[dragView.target] : undefined;
  return (
    <>
      <div
        ref={layerRef}
        data-testid="browser-preview-pip-layer"
        className="pointer-events-none absolute inset-0"
      >
        {ghostBox ? (
          <div
            aria-hidden
            data-testid="browser-preview-pip-ghost"
            data-browser-overlay=""
            data-target={dragView?.target}
            className="absolute z-[15] rounded-xl border-2 border-dashed border-primary/50 bg-primary/[0.06] transition-[left,top,width,height] duration-150 ease-out motion-reduce:transition-none"
            style={{
              left: ghostBox.left,
              top: ghostBox.top,
              width: ghostBox.width,
              height: ghostBox.height,
            }}
          />
        ) : null}
        {docked ? null : body}
      </div>
      {docked && dock ? createPortal(body, dock) : null}
    </>
  );
}
