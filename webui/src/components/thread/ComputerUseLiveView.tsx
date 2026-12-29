import {
  ArrowRightLeft,
  Hand,
  Maximize2,
  Minimize2,
  Minus,
  Monitor,
  Square,
  X,
} from "lucide-react";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  type SyntheticEvent,
} from "react";
import { createPortal } from "react-dom";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { useMediaQuery } from "@/hooks/useMediaQuery";
import { usePageVisibility } from "@/hooks/usePageVisibility";
import { desktopBrowserApi } from "@/lib/desktop-host";
import type { KohakuClient } from "@/lib/kohaku-client";
import type {
  BrowserViewState,
  ComputerUseFrameEvent,
  ComputerUseStateEvent,
  ComputerUseTileState,
} from "@/lib/types";
import { cn } from "@/lib/utils";
import { useClient } from "@/providers/ClientProvider";

/** How long a stopped tile stays visible before it is removed. */
export const STOPPED_TILE_MS = 4000;

export interface ComputerUseTile {
  windowId: string;
  session: string;
  app: string;
  title: string;
  state: Exclude<ComputerUseTileState, "released">;
  frame: string | null;
  ts: number;
}

export type ComputerUseTiles = Record<string, ComputerUseTile>;

/** Pure reducer for Live View events; `null` (socket reopened) clears everything. */
export function applyComputerUseEvent(
  tiles: ComputerUseTiles,
  event: ComputerUseStateEvent | ComputerUseFrameEvent | null,
): ComputerUseTiles {
  if (event === null) return {};
  const current = tiles[event.window_id];
  if (event.event === "computer_use_state") {
    if (event.state === "released") {
      if (!current) return tiles;
      const next = { ...tiles };
      delete next[event.window_id];
      return next;
    }
    return {
      ...tiles,
      [event.window_id]: {
        windowId: event.window_id,
        session: event.session,
        app: event.app,
        title: event.title,
        state: event.state,
        frame: current && current.session === event.session ? current.frame : null,
        ts: current?.ts ?? 0,
      },
    };
  }
  // Frames for windows we have no state for (or older than the latest) are dropped.
  if (!current || current.state === "stopped" || event.ts < current.ts) return tiles;
  return {
    ...tiles,
    [event.window_id]: { ...current, frame: event.jpeg_b64, ts: event.ts },
  };
}

function useComputerUseTiles(client: KohakuClient): ComputerUseTiles {
  const [tiles, setTiles] = useState<ComputerUseTiles>({});
  useEffect(() => {
    const timers = new Set<ReturnType<typeof setTimeout>>();
    const off = client.onComputerUse((event) => {
      setTiles((prev) => applyComputerUseEvent(prev, event));
      if (event?.event === "computer_use_state" && event.state === "stopped") {
        const timer = setTimeout(() => {
          timers.delete(timer);
          setTiles((prev) => {
            const tile = prev[event.window_id];
            if (!tile || tile.state !== "stopped") return prev;
            const next = { ...prev };
            delete next[event.window_id];
            return next;
          });
        }, STOPPED_TILE_MS);
        timers.add(timer);
      }
    });
    // State-only watch: costs no capture, tells us whether to show the entry point.
    const unwatch = client.subscribeComputerUse(false);
    return () => {
      off();
      unwatch();
      for (const timer of timers) clearTimeout(timer);
    };
  }, [client]);
  return tiles;
}

/* ------------------------------------------------------------------ */
/* Floating preview (picture-in-picture) state                         */
/* ------------------------------------------------------------------ */

export type PipCorner = "tl" | "tr" | "bl" | "br";
/** Where the expanded preview lives: docked under the session summary, or floating in a corner. */
export type PipPlacement = "dock" | PipCorner;
export type PipSize = "compact" | "large";

export interface PipPrefs {
  placement: PipPlacement;
  size: PipSize;
  collapsed: boolean;
}

const PIP_STORAGE_KEY = "kohaku.computerUse.pip.v1";
const DEFAULT_PIP_PREFS: PipPrefs = { placement: "dock", size: "compact", collapsed: false };
const BROWSER_PIP_PREFS: PipPrefs = { ...DEFAULT_PIP_PREFS, placement: "tr" };
const CORNER_ORDER: readonly PipCorner[] = ["tr", "br", "bl", "tl"];
/** Order the move button cycles through; the dock is skipped where there is none. */
const PLACEMENT_ORDER: readonly PipPlacement[] = ["dock", ...CORNER_ORDER];

function isPipCorner(value: unknown): value is PipCorner {
  return CORNER_ORDER.includes(value as PipCorner);
}

/**
 * Parse stored prefs. Older builds stored only `corner`; their untouched default (top right)
 * now means "dock under the session summary", while a corner the user picked is kept.
 */
export function parsePipPrefs(raw: string | null): PipPrefs {
  if (!raw) return DEFAULT_PIP_PREFS;
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return DEFAULT_PIP_PREFS;
    const { placement: stored, corner, size, collapsed } = parsed as Record<string, unknown>;
    let placement: PipPlacement = DEFAULT_PIP_PREFS.placement;
    if (stored === "dock" || isPipCorner(stored)) placement = stored;
    else if (isPipCorner(corner) && corner !== "tr") placement = corner;
    return { placement, size: size === "large" ? "large" : "compact", collapsed: collapsed === true };
  } catch {
    return DEFAULT_PIP_PREFS;
  }
}

/** The placement the move button goes to next. */
export function nextPipPlacement(current: PipPlacement, dockAvailable: boolean): PipPlacement {
  const order: readonly PipPlacement[] = dockAvailable ? PLACEMENT_ORDER : CORNER_ORDER;
  return order[(order.indexOf(current) + 1) % order.length];
}

function readPipPrefs(): PipPrefs {
  try {
    return parsePipPrefs(window.localStorage.getItem(PIP_STORAGE_KEY));
  } catch {
    return DEFAULT_PIP_PREFS;
  }
}

function writePipPrefs(prefs: PipPrefs): void {
  try {
    window.localStorage.setItem(PIP_STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // Device-local preference only; losing it is harmless.
  }
}

/** Which corner of `parent` the centre of `rect` is closest to. */
export function nearestCorner(
  rect: { left: number; top: number; width: number; height: number },
  parent: { left: number; top: number; width: number; height: number },
): PipCorner {
  const cx = rect.left + rect.width / 2 - parent.left;
  const cy = rect.top + rect.height / 2 - parent.top;
  const vertical = cy < parent.height / 2 ? "t" : "b";
  const horizontal = cx < parent.width / 2 ? "l" : "r";
  return (vertical + horizontal) as PipCorner;
}

/**
 * The tile the preview shows: the user's pick, else the window of the chat being
 * viewed, else something actively working, else the first.
 */
export function pickComputerUseTile(
  list: readonly ComputerUseTile[],
  selectedId: string | null,
  sessionKey: string | null,
): ComputerUseTile | undefined {
  return (
    list.find((tile) => tile.windowId === selectedId)
    ?? (sessionKey ? list.find((tile) => tile.session === sessionKey) : undefined)
    ?? list.find((tile) => tile.state === "working" || tile.state === "foreground")
    ?? list[0]
  );
}

interface ComputerUseContextValue {
  client: KohakuClient;
  list: ComputerUseTile[];
  tile: ComputerUseTile | undefined;
  selectTile: (windowId: string) => void;
  /** Preview card is on screen (a window exists and the user has not dismissed it). */
  shown: boolean;
  previewAvailable: boolean;
  prefs: PipPrefs;
  setPrefs: (update: (prev: PipPrefs) => PipPrefs) => void;
  dismiss: () => void;
  /** Header button: hide when fully shown, otherwise bring the card back expanded. */
  toggle: () => void;
}

const ComputerUseContext = createContext<ComputerUseContextValue | null>(null);

/**
 * Owns the Live View state for one chat pane. The header button and the floating
 * preview both read it, so there is a single state watch no matter where the header
 * is rendered (it can be portaled out of the pane).
 */
export function ComputerUseProvider({
  children,
  sessionKey = null,
  displayedBrowserId,
}: {
  children: ReactNode;
  sessionKey?: string | null;
  displayedBrowserId?: string;
}) {
  const { client } = useClient();
  const tiles = useComputerUseTiles(client);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [dismissed, setDismissed] = useState(false);
  const [storedPrefs, setPrefsState] = useState<PipPrefs>(readPipPrefs);
  const list = useMemo(
    () => Object.values(tiles).sort((a, b) => a.windowId.localeCompare(b.windowId)),
    [tiles],
  );
  const tile = pickComputerUseTile(list, selectedId, sessionKey);

  // A window we have not seen before brings the preview back; no windows resets it.
  const knownIds = useRef<Set<string>>(new Set());
  useEffect(() => {
    const ids = new Set(list.map((entry) => entry.windowId));
    if (ids.size === 0 || list.some((entry) => !knownIds.current.has(entry.windowId))) {
      setDismissed(false);
    }
    knownIds.current = ids;
  }, [list]);

  // Apply the floating default before size and collapse updates save the placement.
  const defaults = tile && isBrowserTile(tile) ? BROWSER_PIP_PREFS : DEFAULT_PIP_PREFS;
  const prefs = storedPrefs === DEFAULT_PIP_PREFS ? defaults : storedPrefs;
  const setPrefs = useCallback((update: (prev: PipPrefs) => PipPrefs) => {
    setPrefsState((prev) => {
      const next = update(prev === DEFAULT_PIP_PREFS ? defaults : prev);
      writePipPrefs(next);
      return next;
    });
  }, [defaults]);

  // Keep the frame available to the Browser tab, but avoid a second preview and its toggle.
  const duplicate = displayedBrowserId && list.length === 1 && tile?.windowId === `browser:${displayedBrowserId}`;
  const previewAvailable = list.length > 0 && !duplicate;
  const shown = previewAvailable && !dismissed;
  const value = useMemo<ComputerUseContextValue>(
    () => ({
      client,
      list,
      previewAvailable,
      tile,
      selectTile: setSelectedId,
      shown,
      prefs,
      setPrefs,
      dismiss: () => setDismissed(true),
      toggle: () => {
        if (shown && !prefs.collapsed) {
          setDismissed(true);
          return;
        }
        setDismissed(false);
        setPrefs((prev) => ({ ...prev, collapsed: false }));
      },
    }),
    [client, previewAvailable, list, tile, shown, prefs, setPrefs],
  );
  return <ComputerUseContext.Provider value={value}>{children}</ComputerUseContext.Provider>;
}

function useComputerUse(): ComputerUseContextValue | null {
  return useContext(ComputerUseContext);
}

/* ------------------------------------------------------------------ */
/* Presentation                                                        */
/* ------------------------------------------------------------------ */

/** Share the Live View subscription with the Browser tab. */
export function useBrowserFrame(viewId: string, sessionKey: string, active: boolean) {
  const live = useComputerUse();
  const client = live?.client;
  const visible = usePageVisibility();
  useEffect(() => {
    if (client && active && visible) return client.subscribeComputerUse(true);
  }, [client, active, visible]);
  const tile = live?.list.find((item) =>
    item.windowId === `browser:${viewId}` && item.session === sessionKey);
  return active && tile?.frame ? frameSrc(tile.frame) : null;
}

const BADGE_CLASS: Record<ComputerUseTile["state"], string> = {
  working: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300",
  paused: "bg-amber-500/15 text-amber-700 dark:text-amber-300",
  foreground: "bg-sky-500/15 text-sky-700 dark:text-sky-300",
  stopped: "bg-muted text-muted-foreground",
};

const DOT_CLASS: Record<ComputerUseTile["state"], string> = {
  working: "bg-emerald-500",
  paused: "bg-amber-500",
  foreground: "bg-sky-500",
  stopped: "bg-muted-foreground/60",
};

function frameSrc(frame: string): string {
  return `data:image/jpeg;base64,${frame}`;
}

/** Tiles of the agent's in-app browser (window id `browser:<view_id>`), not of a screen window. */
function isBrowserTile(tile: ComputerUseTile): boolean {
  return tile.windowId.startsWith("browser:");
}

function tileLabel(tile: ComputerUseTile): string {
  return tile.title ? `${tile.app} · ${tile.title}` : tile.app;
}

/** Header entry point: a monitor icon with the window count that toggles the preview. */
export function ComputerUseHeaderButton() {
  const { t } = useTranslation();
  const live = useComputerUse();
  if (!live?.previewAvailable) return null;
  return (
    <Button
      type="button"
      variant="ghost"
      size="icon"
      aria-label={t("thread.computerUse.open")}
      aria-pressed={live.shown && !live.prefs.collapsed}
      data-testid="computer-use-open"
      onClick={live.toggle}
      className="host-no-drag relative h-8 w-8 rounded-full text-muted-foreground hover:bg-accent/45 hover:text-foreground"
    >
      <Monitor className="h-4 w-4" aria-hidden />
      <span className="absolute -right-0.5 -top-0.5 min-w-4 rounded-full bg-primary px-1 text-[10px] leading-4 text-primary-foreground">
        {live.list.length}
      </span>
    </Button>
  );
}

const DRAG_THRESHOLD_PX = 4;
/** Gap between a floating card and the pane edges (the old `left-3`/`right-3`/`top-3`). */
const PIP_MARGIN_PX = 12;
/** Floating bottom corners sit this far up to clear the composer (the old `bottom-28`). */
const PIP_BOTTOM_INSET_PX = 112;
/** How close to the pane edges a card can be dragged. */
const PIP_DRAG_EDGE_PX = 4;
/** Floating card widths in rem: `w-72` and the large `34rem`. */
const PIP_COMPACT_WIDTH_REM = 18;
const PIP_LARGE_WIDTH_REM = 34;
/** The frame's `max-h-[45vh]` as a share of the viewport height. */
const PIP_FRAME_MAX_VIEWPORT = 0.45;
const PIP_SETTLE_MS = 220;
const PIP_SETTLE_EASING = "cubic-bezier(0.2, 0, 0, 1)";
/** Controls inside a drag surface keep their own press; the frame button itself drags. */
const PIP_CONTROL_SELECTOR = "button, a, input, select, textarea, [role='tab']";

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

function clampRange(value: number, min: number, max: number): number {
  return max < min ? min : Math.min(Math.max(value, min), max);
}

/** Limit a drag offset so the card stays inside `bounds`, `margin` away from its edges. */
export function clampPipOffset(
  start: PipBox,
  dx: number,
  dy: number,
  bounds: PipBox,
  margin = PIP_DRAG_EDGE_PX,
): { dx: number; dy: number } {
  return {
    dx: clampRange(
      dx,
      bounds.left + margin - start.left,
      bounds.left + bounds.width - margin - (start.left + start.width),
    ),
    dy: clampRange(
      dy,
      bounds.top + margin - start.top,
      bounds.top + bounds.height - margin - (start.top + start.height),
    ),
  };
}

/**
 * Where a card released at `card` lands: the dock when its centre is over the rail (the
 * right-most `railWidth` of `area`), otherwise the nearest corner of the rest of the pane.
 */
export function pipDropTarget(
  card: PipBox,
  area: PipBox,
  { railWidth = 0, dock = false }: { railWidth?: number; dock?: boolean } = {},
): PipPlacement {
  const rail = Math.max(0, Math.min(railWidth, area.width));
  if (dock && rail > 0 && card.left + card.width / 2 >= area.left + area.width - rail) {
    return "dock";
  }
  return nearestCorner(card, { ...area, width: Math.max(1, area.width - rail) });
}

/** Pane-local box of a card floating in `corner`; matches `floatingStyle`. */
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

/** Position of a floating card; the right corners keep clear of the right rail. */
function floatingStyle(corner: PipCorner, rightInset: number, bottomInset: number): CSSProperties {
  return {
    ...(corner.startsWith("t") ? { top: PIP_MARGIN_PX } : { bottom: bottomInset }),
    ...(corner.endsWith("l") ? { left: PIP_MARGIN_PX } : { right: rightInset + PIP_MARGIN_PX }),
  };
}

/**
 * Client box a card `heightAt(width)` tall would take in the dock: below whatever comes
 * before the dock in the rail (the session summary), kept inside the rail.
 */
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

/** Glide `el` from `from` (where it was before it moved) into its new place. */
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
  /** Where the card lands if released now. */
  target: PipPlacement;
  /** Pane-local outlines of the places it can land, measured when the drag started. */
  ghost: Partial<Record<PipPlacement, PipBox>>;
}

interface PipDragSession {
  pointerId: number;
  originX: number;
  originY: number;
  /** Moved past the threshold: a drag rather than a press. */
  active: boolean;
  /** Cancelled with Escape; the rest of the gesture is ignored. */
  aborted: boolean;
  element: HTMLElement | null;
  start: PipBox;
  area: PipBox;
  railWidth: number;
  canDock: boolean;
  target: PipPlacement;
  detach: () => void;
}

/**
 * Live preview of the window the agent is driving. It docks under the session summary in
 * the chat pane's right rail by default, or floats in a corner of the pane like a
 * picture-in-picture player. Drag it by its header or frame (a dashed outline shows where it
 * will land) or use the move button. Frames are only requested while it is open, expanded
 * and the page is visible. Must be rendered inside a `relative` pane; `dock` is the rail
 * slot (null where there is no rail) and `rightInset` the rail's width, which floating
 * right corners keep clear of.
 */
export function ComputerUsePip({
  browserView,
  onOpenBrowser,
  dock = null,
  rightInset = 0,
  bottomInset = PIP_BOTTOM_INSET_PX,
}: {
  browserView?: BrowserViewState | null;
  onOpenBrowser?: () => void;
  dock?: HTMLElement | null;
  rightInset?: number;
  bottomInset?: number;
} = {}) {
  const { t } = useTranslation();
  const live = useComputerUse();
  const pageVisible = usePageVisibility();
  const narrow = useMediaQuery("(max-width: 639px)");
  const [enlarged, setEnlarged] = useState(false);
  const [dragView, setDragView] = useState<PipDragView | null>(null);
  const [frameAspect, setFrameAspect] = useState<number | null>(null);
  const layerRef = useRef<HTMLDivElement | null>(null);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const sessionRef = useRef<PipDragSession | null>(null);
  const settleFromRef = useRef<PipBox | null>(null);
  const focusKeyRef = useRef<string | null>(null);
  const suppressClickRef = useRef(false);

  const client = live?.client;
  const frames = !!live && live.shown && !live.prefs.collapsed && pageVisible;
  useEffect(() => {
    if (!client || !frames) return undefined;
    return client.subscribeComputerUse(true);
  }, [client, frames]);

  // The tile can lose its frame (window released, socket reopened). Close the enlarged view
  // then, so the next frame doesn't reopen it on its own.
  const canEnlarge = !!(live?.shown && live.tile?.frame);
  useEffect(() => {
    if (!canEnlarge) setEnlarged(false);
  }, [canEnlarge]);

  const prefs = live?.prefs ?? DEFAULT_PIP_PREFS;
  const dockAvailable = !narrow && dock !== null;
  const placement: PipPlacement =
    prefs.placement === "dock" && !dockAvailable ? "tr" : prefs.placement;
  const docked = placement === "dock";
  const corner: PipCorner = placement === "dock" ? "tr" : placement;
  const canDrag = !narrow;

  // Drag handlers run from window listeners, long after the render that attached them.
  const snapshot = {
    browser: !!live?.tile && isBrowserTile(live.tile),
    placement,
    dock,
    dockAvailable,
    rightInset,
    bottomInset,
    size: prefs.size,
    frameAspect,
    setPrefs: live?.setPrefs,
  };
  const latest = useRef(snapshot);
  useLayoutEffect(() => {
    latest.current = snapshot;
  });

  // After a move: glide in from where the card was and give focus back to the control used.
  useLayoutEffect(() => {
    const from = settleFromRef.current;
    const key = focusKeyRef.current;
    settleFromRef.current = null;
    focusKeyRef.current = null;
    const el = cardRef.current;
    if (!el) return;
    if (from) settleInto(el, from);
    if (key) {
      el.querySelector<HTMLElement>(`[data-pip-focus="${key}"]`)?.focus({ preventScroll: true });
    }
  });

  useEffect(() => () => sessionRef.current?.detach(), []);

  const rememberFocus = (key?: string) => {
    const card = cardRef.current;
    const active = document.activeElement;
    if (!card || !(active instanceof HTMLElement) || !card.contains(active)) return;
    focusKeyRef.current =
      key ?? active.closest<HTMLElement>("[data-pip-focus]")?.dataset.pipFocus ?? null;
  };

  const rememberSpot = () => {
    const card = cardRef.current;
    if (card) settleFromRef.current = toBox(card.getBoundingClientRect());
  };

  const releaseCard = (session: PipDragSession, drop: boolean) => {
    setDragView(null);
    const card = cardRef.current;
    if (!card || card !== session.element) return;
    const from = toBox(card.getBoundingClientRect());
    card.style.transform = "";
    const { placement: current, setPrefs } = latest.current;
    const target = drop ? session.target : current;
    if (target === current || !setPrefs) {
      settleInto(card, from);
      return;
    }
    settleFromRef.current = from;
    rememberFocus();
    setPrefs((prev) => ({ ...prev, placement: target }));
  };

  const endSession = (drop: boolean) => {
    const session = sessionRef.current;
    if (!session) return;
    sessionRef.current = null;
    session.detach();
    if (!session.active) return; // A plain press: its click goes through.
    // The click that follows the release belongs to the drag, not to what is under it.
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
    const view = latest.current;
    const area = toBox(layer.getBoundingClientRect());
    if (area.width <= 0 || area.height <= 0) return false;
    stopSettling(card);
    const start = toBox(card.getBoundingClientRect());
    const local = (box: PipBox): PipBox => ({
      ...box,
      left: box.left - area.left,
      top: box.top - area.top,
    });
    // Landing outlines: corners keep the floating size, the dock takes the rail's width, and
    // the frame keeps its aspect ratio at either width.
    const frame = card.querySelector<HTMLElement>("[data-pip-frame]");
    const frameHeight = frame ? frame.getBoundingClientRect().height : 0;
    const chrome = start.height - frameHeight;
    const aspect = frame?.querySelector("img") ? view.frameAspect : null;
    const maxFrame = window.innerHeight * PIP_FRAME_MAX_VIEWPORT;
    const heightAt = (width: number) =>
      chrome + (aspect ? Math.min(width / aspect, maxFrame) : frameHeight);
    const rem =
      Number.parseFloat(window.getComputedStyle(document.documentElement).fontSize) || 16;
    const fromDock = view.placement === "dock";
    const floatWidth = fromDock
      ? Math.min(
          (view.size === "large" ? PIP_LARGE_WIDTH_REM : PIP_COMPACT_WIDTH_REM) * rem,
          view.browser && view.size === "large" ? Math.max(18 * rem, area.width * 0.6) : Infinity,
          area.width - 2 * PIP_MARGIN_PX,
        )
      : start.width;
    const floatHeight = fromDock ? heightAt(floatWidth) : start.height;
    const ghost: Partial<Record<PipPlacement, PipBox>> = {};
    for (const spot of CORNER_ORDER) {
      ghost[spot] = floatingBox(
        spot,
        floatWidth,
        floatHeight,
        area,
        view.rightInset,
        view.bottomInset,
      );
    }
    const dockEl = view.dockAvailable ? view.dock : null;
    const slot = dockEl ? dockSlotBox(dockEl, heightAt) : null;
    if (slot) ghost.dock = local(slot);
    ghost[view.placement] = local(start);
    session.active = true;
    session.element = card;
    session.start = start;
    session.area = area;
    session.railWidth = view.rightInset;
    session.canDock = slot !== null || view.placement === "dock";
    session.target = view.placement;
    suppressClickRef.current = true;
    try {
      card.setPointerCapture?.(session.pointerId);
    } catch {
      // The pointer is already gone; the window listeners still see the gesture.
    }
    setDragView({ target: view.placement, ghost });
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
    // The card went away, or was re-rendered somewhere else, mid-drag.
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
      setDragView((view) => (view ? { ...view, target } : view));
    }
  };

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    const stale = sessionRef.current;
    if (stale) {
      // Another finger while one is dragging: leave that drag alone.
      if (stale.pointerId !== event.pointerId) return;
      // The same pointer again: its release never reached us.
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
      // Escape only cancels the drag; it must not also close whatever else listens for it.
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
          // The pointer is already gone.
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

  if (!live || !live.shown || !live.tile) return null;
  const { tile, list } = live;
  const stateLabel = (state: ComputerUseTile["state"]) => t(`thread.computerUse.state.${state}`);
  const desktop = !!desktopBrowserApi();
  const browser = isBrowserTile(tile);
  const currentPage = browserView && tile.windowId === `browser:${browserView.view_id}`
    && tile.session === browserView.session_key ? browserView : null;
  const openPanel = currentPage ? onOpenBrowser : undefined;
  const site = currentPage && URL.canParse(currentPage.url)
    ? new URL(currentPage.url).hostname.replace(/^www\./, "") : "";
  const localPage = site === "localhost" || site === "127.0.0.1" || site === "[::1]";
  const pageLabel = localPage && currentPage?.title ? currentPage.title : site;
  const toggleSize = () => live.setPrefs((prev) => ({
    ...prev, size: prev.size === "large" ? "compact" : "large",
  }));
  const fixedSize = narrow || docked;
  const sizeLabel = t(!fixedSize && prefs.size === "large" ? "thread.computerUse.shrink" : "thread.computerUse.grow");
  const floating = narrow || docked ? undefined : floatingStyle(corner, rightInset, bottomInset);
  const placementAttr = narrow ? "top" : placement;
  const movePreview = () => {
    rememberFocus("move");
    rememberSpot();
    live.setPrefs((prev) => ({ ...prev, placement: nextPipPlacement(placement, dockAvailable) }));
  };
  const setCollapsed = (collapsed: boolean) => {
    rememberFocus(collapsed ? "restore" : "collapse");
    live.setPrefs((prev) => ({ ...prev, collapsed }));
  };

  const controlClass = browser
    ? "size-7 shrink-0 text-muted-foreground hover:text-foreground [@media(pointer:coarse)]:size-9"
    : "size-6 shrink-0";
  const body = prefs.collapsed ? (
    <div
      key="pill"
      ref={cardRef}
      data-testid="computer-use-pip"
      data-browser-overlay=""
      data-collapsed="true"
      data-placement={placementAttr}
      style={floating}
      className={cn(
        "pointer-events-auto flex items-center gap-2 rounded-full border py-1 pl-3 pr-1 text-xs",
        docked
          ? "ml-auto w-fit max-w-full border-border/55 bg-card/90 shadow-sm dark:border-white/[0.08] dark:bg-card/85"
          : "absolute z-30 max-w-[calc(100%-1.5rem)] border-border/70 bg-card/95 shadow-lg backdrop-blur",
        narrow && "inset-x-3 top-3 w-fit",
      )}
    >
      <span className={cn("h-2 w-2 shrink-0 rounded-full", DOT_CLASS[tile.state])} aria-hidden />
      <span className="min-w-0 truncate font-medium">{pageLabel || tile.app}</span>
      <span data-testid="computer-use-badge" className="shrink-0 text-muted-foreground">
        {stateLabel(tile.state)}
      </span>
      <Button
        type="button"
        variant="ghost"
        size="icon"
        className="h-6 w-6 shrink-0 rounded-full"
        aria-label={t("thread.computerUse.restore")}
        data-pip-focus="restore"
        onClick={() => setCollapsed(false)}
      >
        <Maximize2 className="h-3 w-3" aria-hidden />
      </Button>
    </div>
  ) : (
    <div
      key="card"
      ref={cardRef}
      role="region"
      aria-label={t("thread.computerUse.title")}
      data-testid="computer-use-pip"
      data-browser-overlay=""
      data-placement={placementAttr}
      data-size={narrow || docked ? "compact" : prefs.size}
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
        // Not while dragging: cn keeps these dark: variants next to the drag colours, and they win.
        docked && !dragView && "border-border/55 bg-card/90 shadow-sm dark:border-white/[0.08] dark:bg-card/85",
        !docked && (narrow
          ? "inset-x-3 top-3 w-auto"
          : prefs.size === "large"
            ? "w-[min(34rem,calc(100%-1.5rem))]"
            : "w-72 max-w-[calc(100%-1.5rem)]"),
        browser && !docked && !narrow && prefs.size === "large" && "max-w-[max(18rem,60%)]",
        !docked && !dragView && "transition-[width] duration-150",
        dragView && "cursor-grabbing select-none border-border/70 bg-card/95 shadow-2xl ring-1 ring-primary/30 backdrop-blur will-change-transform [&_*]:cursor-grabbing",
      )}
    >
      <div
        data-testid="computer-use-pip-handle"
        onClick={openPanel ? (event) => {
          if (!(event.target as Element).closest("button")) openPanel();
        } : undefined}
        data-pip-drag-surface={canDrag ? "" : undefined}
        className={cn(
          "flex items-center gap-1 px-2.5 py-1.5 text-xs",
          browser && "gap-0.5 pl-3 pr-1.5",
          canDrag && "cursor-grab touch-none select-none active:cursor-grabbing",
        )}
      >
        <span
          className={cn("size-2 shrink-0 rounded-full", browser && "mr-1.5 size-1.5", DOT_CLASS[tile.state])}
          title={stateLabel(tile.state)}
          aria-hidden
        />
        <div className="min-w-0 flex-1 truncate font-medium" title={site ? `${site} · ${tile.title || tile.app}` : tileLabel(tile)}>
          {pageLabel || tileLabel(tile)}
        </div>
        <span
          data-testid="computer-use-badge"
          className={browser ? "sr-only" : cn("shrink-0 rounded-full px-2 py-0.5 text-[11px]", BADGE_CLASS[tile.state])}
        >
          {stateLabel(tile.state)}
        </span>
        {browser && !desktop ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="h-7 shrink-0 gap-1.5 rounded-lg bg-foreground/[0.06] px-2 text-xs hover:bg-foreground/10 [@media(pointer:coarse)]:h-9"
            data-testid="computer-use-take-over"
            disabled={tile.state === "stopped"}
            onClick={() => live.client.takeBrowserControl(tile.session, tile.state !== "paused")}
          >
            <Hand className="size-3.5" aria-hidden />
            {tile.state === "paused"
              ? t("thread.browser.handBack", "Hand back")
              : t("thread.browser.takeOver", "Take over")}
          </Button>
        ) : null}
        {narrow || browser ? null : (
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="h-6 w-6 shrink-0"
            aria-label={t("thread.computerUse.move")}
            data-pip-focus="move"
            onClick={movePreview}
          >
            <ArrowRightLeft className="h-3 w-3" aria-hidden />
          </Button>
        )}
        {!fixedSize || browser ? (
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className={controlClass}
            aria-label={sizeLabel}
            title={sizeLabel}
            data-pip-focus="size"
            disabled={fixedSize && !tile.frame}
            onClick={fixedSize ? () => setEnlarged(true) : toggleSize}
          >
            {!fixedSize && prefs.size === "large" ? (
              <Minimize2 className="size-3.5" aria-hidden />
            ) : (
              <Maximize2 className="size-3.5" aria-hidden />
            )}
          </Button>
        ) : null}
        {!browser ? (
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="size-6 shrink-0"
            aria-label={t("thread.computerUse.collapse")}
            data-pip-focus="collapse"
            onClick={() => setCollapsed(true)}
          >
            <Minus className="size-3" aria-hidden />
          </Button>
        ) : null}
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className={controlClass}
          aria-label={t("thread.computerUse.hide")}
          title={t("thread.computerUse.hide")}
          onClick={live.dismiss}
        >
          <X className="size-3.5" aria-hidden />
        </Button>
      </div>

      <button
        type="button"
        data-testid="computer-use-tile"
        data-pip-frame=""
        data-pip-focus="frame"
        data-pip-drag-surface={canDrag ? "" : undefined}
        className={cn("block w-full bg-muted/40", canDrag && "touch-none")}
        aria-label={openPanel
          ? t("thread.browser.openPanel", "Open in side panel")
          : t("thread.computerUse.enlarge", { app: tile.app })}
        aria-disabled={openPanel || tile.frame ? undefined : true}
        onClick={openPanel ?? (() => {
          if (tile.frame) setEnlarged(true);
        })}
      >
        {tile.frame ? (
          <img
            src={frameSrc(tile.frame)}
            alt={tile.title || tile.app}
            draggable={false}
            onLoad={onFrameLoad}
            className="max-h-[45vh] w-full select-none object-contain"
          />
        ) : (
          <div className="flex h-28 items-center justify-center text-xs text-muted-foreground">
            {t("thread.computerUse.noFrame")}
          </div>
        )}
      </button>

      {!browser || list.length > 1 ? (
        <div className="flex items-center gap-1 px-2.5 py-1.5 text-xs">
          <div className="flex min-w-0 flex-1 items-center gap-1 overflow-x-auto" role="tablist">
            {list.length > 1 ? (
              list.map((entry) => (
                <button
                  key={entry.windowId}
                  type="button"
                  role="tab"
                  aria-selected={entry.windowId === tile.windowId}
                  aria-label={t("thread.computerUse.switchTo", { app: entry.app })}
                  onClick={() => live.selectTile(entry.windowId)}
                  className={cn(
                    "shrink-0 rounded-full px-2 py-0.5 text-[11px]",
                    entry.windowId === tile.windowId
                      ? "bg-primary text-primary-foreground"
                      : "bg-muted text-muted-foreground hover:text-foreground",
                  )}
                >
                  {entry.app}
                </button>
              ))
            ) : (
              <span className="truncate text-muted-foreground" title={tile.session}>
                {tile.session}
              </span>
            )}
          </div>
          {!browser ? (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-6 shrink-0 px-2"
              disabled={tile.state === "stopped"}
              onClick={() => live.client.stopComputerUse(tile.session)}
            >
              <Square className="mr-1 h-3 w-3" aria-hidden />
              {t("thread.computerUse.stop")}
            </Button>
          ) : null}
          {list.some((entry) => !isBrowserTile(entry)) && list.length > 1 ? (
            <Button
              type="button"
              variant="outline"
              size="sm"
              className="h-6 shrink-0 px-2"
              data-testid="computer-use-stop-all"
              onClick={() => live.client.stopAllComputerUse()}
            >
              {t("thread.computerUse.stopAll")}
            </Button>
          ) : null}
        </div>
      ) : null}
    </div>
  );

  const ghostBox = dragView ? dragView.ghost[dragView.target] : undefined;
  return (
    <>
      <div
        ref={layerRef}
        data-testid="computer-use-pip-layer"
        className="pointer-events-none absolute inset-0"
      >
        {ghostBox ? (
          <div
            aria-hidden
            data-testid="computer-use-pip-ghost"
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
      <Dialog open={enlarged && !!tile.frame} onOpenChange={setEnlarged}>
        <DialogContent
          className="max-w-[90vw] p-3"
          aria-describedby={undefined}
          onCloseAutoFocus={(event) => {
            // There is no DialogTrigger, so Radix would leave focus on <body>.
            const frame = cardRef.current?.querySelector<HTMLElement>('[data-pip-focus="frame"]');
            if (!frame) return;
            event.preventDefault();
            frame.focus({ preventScroll: true });
          }}
        >
          <DialogTitle className="truncate text-sm">
            {`${tileLabel(tile)} — ${stateLabel(tile.state)}`}
          </DialogTitle>
          {tile.frame ? (
            <img src={frameSrc(tile.frame)} alt={tile.title || tile.app} className="max-h-[80vh] w-full object-contain" />
          ) : null}
        </DialogContent>
      </Dialog>
    </>
  );
}
