import {
  ArrowRightLeft,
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
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { useMediaQuery } from "@/hooks/useMediaQuery";
import { usePageVisibility } from "@/hooks/usePageVisibility";
import type { KohakuClient } from "@/lib/kohaku-client";
import type {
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
export type PipSize = "compact" | "large";

export interface PipPrefs {
  corner: PipCorner;
  size: PipSize;
  collapsed: boolean;
}

const PIP_STORAGE_KEY = "kohaku.computerUse.pip.v1";
const DEFAULT_PIP_PREFS: PipPrefs = { corner: "tr", size: "compact", collapsed: false };
const CORNER_ORDER: readonly PipCorner[] = ["tr", "br", "bl", "tl"];

function readPipPrefs(): PipPrefs {
  try {
    const raw = window.localStorage.getItem(PIP_STORAGE_KEY);
    if (!raw) return DEFAULT_PIP_PREFS;
    const parsed = JSON.parse(raw) as Partial<PipPrefs>;
    return {
      corner: CORNER_ORDER.includes(parsed.corner as PipCorner)
        ? (parsed.corner as PipCorner)
        : DEFAULT_PIP_PREFS.corner,
      size: parsed.size === "large" ? "large" : "compact",
      collapsed: parsed.collapsed === true,
    };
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
}: {
  children: ReactNode;
  sessionKey?: string | null;
}) {
  const { client } = useClient();
  const tiles = useComputerUseTiles(client);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [dismissed, setDismissed] = useState(false);
  const [prefs, setPrefsState] = useState<PipPrefs>(readPipPrefs);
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

  const setPrefs = useCallback((update: (prev: PipPrefs) => PipPrefs) => {
    setPrefsState((prev) => {
      const next = update(prev);
      writePipPrefs(next);
      return next;
    });
  }, []);

  const shown = list.length > 0 && !dismissed;
  const value = useMemo<ComputerUseContextValue>(
    () => ({
      client,
      list,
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
    [client, list, tile, shown, prefs, setPrefs],
  );
  return <ComputerUseContext.Provider value={value}>{children}</ComputerUseContext.Provider>;
}

function useComputerUse(): ComputerUseContextValue | null {
  return useContext(ComputerUseContext);
}

/* ------------------------------------------------------------------ */
/* Presentation                                                        */
/* ------------------------------------------------------------------ */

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

const CORNER_CLASS: Record<PipCorner, string> = {
  tl: "left-3 top-3",
  tr: "right-3 top-3",
  // Clears the composer docked at the bottom of the chat pane.
  bl: "bottom-28 left-3",
  br: "bottom-28 right-3",
};

function frameSrc(frame: string): string {
  return `data:image/jpeg;base64,${frame}`;
}

function tileLabel(tile: ComputerUseTile): string {
  return tile.title ? `${tile.app} · ${tile.title}` : tile.app;
}

/** Header entry point: a monitor icon with the window count that toggles the preview. */
export function ComputerUseHeaderButton() {
  const { t } = useTranslation();
  const live = useComputerUse();
  if (!live || live.list.length === 0) return null;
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

/**
 * Floating live preview of the window the agent is driving, pinned over the chat
 * (like a picture-in-picture player) so it stays visible while the conversation
 * scrolls. Frames are only requested while the card is open, expanded and the page
 * is visible. Must be rendered inside a `relative` container.
 */
export function ComputerUsePip({ rightInset = 0 }: { rightInset?: number } = {}) {
  const { t } = useTranslation();
  const live = useComputerUse();
  const pageVisible = usePageVisibility();
  const narrow = useMediaQuery("(max-width: 639px)");
  const [enlarged, setEnlarged] = useState(false);
  const [drag, setDrag] = useState<{ dx: number; dy: number } | null>(null);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const dragStart = useRef<{ x: number; y: number; id: number } | null>(null);

  const client = live?.client;
  const frames = !!live && live.shown && !live.prefs.collapsed && pageVisible;
  useEffect(() => {
    if (!client || !frames) return undefined;
    return client.subscribeComputerUse(true);
  }, [client, frames]);

  const onPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (narrow || event.button !== 0) return;
      if ((event.target as HTMLElement).closest("button")) return;
      dragStart.current = { x: event.clientX, y: event.clientY, id: event.pointerId };
      event.currentTarget.setPointerCapture?.(event.pointerId);
    },
    [narrow],
  );
  const onPointerMove = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const start = dragStart.current;
    if (!start) return;
    const dx = event.clientX - start.x;
    const dy = event.clientY - start.y;
    if (Math.abs(dx) + Math.abs(dy) < DRAG_THRESHOLD_PX) return;
    setDrag({ dx, dy });
  }, []);
  const endDrag = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      const start = dragStart.current;
      dragStart.current = null;
      if (!start) return;
      event.currentTarget.releasePointerCapture?.(start.id);
      const card = cardRef.current;
      const parent = card?.offsetParent;
      if (card && parent && drag) {
        const corner = nearestCorner(card.getBoundingClientRect(), parent.getBoundingClientRect());
        live?.setPrefs((prev) => ({ ...prev, corner }));
      }
      setDrag(null);
    },
    [drag, live],
  );

  if (!live || !live.shown || !live.tile) return null;
  const { tile, prefs, list } = live;
  const stateLabel = (state: ComputerUseTile["state"]) => t(`thread.computerUse.state.${state}`);
  const cycleCorner = () =>
    live.setPrefs((prev) => ({
      ...prev,
      corner: CORNER_ORDER[(CORNER_ORDER.indexOf(prev.corner) + 1) % CORNER_ORDER.length],
    }));

  const position = narrow ? "inset-x-3 top-3" : CORNER_CLASS[prefs.corner];
  // Keep clear of the session summary rail docked on the right of the chat pane.
  const insetStyle =
    !narrow && rightInset > 0 && prefs.corner.endsWith("r")
      ? { right: rightInset + 12 }
      : undefined;

  if (prefs.collapsed) {
    return (
      <div
        data-testid="computer-use-pip"
        data-collapsed="true"
        style={insetStyle}
        className={cn(
          "absolute z-30 flex max-w-[calc(100%-1.5rem)] items-center gap-2 rounded-full border border-border/70 bg-card/95 py-1 pl-3 pr-1 text-xs shadow-lg backdrop-blur",
          narrow ? "w-fit" : "",
          position,
        )}
      >
        <span className={cn("h-2 w-2 shrink-0 rounded-full", DOT_CLASS[tile.state])} aria-hidden />
        <span className="min-w-0 truncate font-medium">{tile.app}</span>
        <span data-testid="computer-use-badge" className="shrink-0 text-muted-foreground">
          {stateLabel(tile.state)}
        </span>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className="h-6 w-6 shrink-0 rounded-full"
          aria-label={t("thread.computerUse.restore")}
          onClick={() => live.setPrefs((prev) => ({ ...prev, collapsed: false }))}
        >
          <Maximize2 className="h-3 w-3" aria-hidden />
        </Button>
      </div>
    );
  }

  return (
    <>
      <div
        ref={cardRef}
        role="region"
        aria-label={t("thread.computerUse.title")}
        data-testid="computer-use-pip"
        data-corner={narrow ? "top" : prefs.corner}
        data-size={narrow ? "compact" : prefs.size}
        style={{ ...insetStyle, ...(drag ? { transform: `translate(${drag.dx}px, ${drag.dy}px)` } : {}) }}
        className={cn(
          "absolute z-30 overflow-hidden rounded-xl border border-border/70 bg-card/95 text-card-foreground shadow-xl backdrop-blur",
          !drag && "transition-[width] duration-150",
          narrow
            ? "w-auto"
            : prefs.size === "large"
              ? "w-[min(34rem,calc(100%-1.5rem))]"
              : "w-72 max-w-[calc(100%-1.5rem)]",
          position,
        )}
      >
        <div
          data-testid="computer-use-pip-handle"
          className={cn(
            "flex items-center gap-1 px-2.5 py-1.5 text-xs",
            !narrow && "cursor-grab touch-none select-none active:cursor-grabbing",
          )}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
        >
          <span className={cn("h-2 w-2 shrink-0 rounded-full", DOT_CLASS[tile.state])} aria-hidden />
          <div className="min-w-0 flex-1 truncate font-medium" title={tileLabel(tile)}>
            {tileLabel(tile)}
          </div>
          <span
            data-testid="computer-use-badge"
            className={cn("shrink-0 rounded-full px-2 py-0.5 text-[11px]", BADGE_CLASS[tile.state])}
          >
            {stateLabel(tile.state)}
          </span>
          {narrow ? null : (
            <>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="h-6 w-6 shrink-0"
                aria-label={t("thread.computerUse.move")}
                onClick={cycleCorner}
              >
                <ArrowRightLeft className="h-3 w-3" aria-hidden />
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="h-6 w-6 shrink-0"
                aria-label={t(prefs.size === "large" ? "thread.computerUse.shrink" : "thread.computerUse.grow")}
                onClick={() =>
                  live.setPrefs((prev) => ({ ...prev, size: prev.size === "large" ? "compact" : "large" }))
                }
              >
                {prefs.size === "large" ? (
                  <Minimize2 className="h-3 w-3" aria-hidden />
                ) : (
                  <Maximize2 className="h-3 w-3" aria-hidden />
                )}
              </Button>
            </>
          )}
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="h-6 w-6 shrink-0"
            aria-label={t("thread.computerUse.collapse")}
            onClick={() => live.setPrefs((prev) => ({ ...prev, collapsed: true }))}
          >
            <Minus className="h-3 w-3" aria-hidden />
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="h-6 w-6 shrink-0"
            aria-label={t("thread.computerUse.hide")}
            onClick={live.dismiss}
          >
            <X className="h-3 w-3" aria-hidden />
          </Button>
        </div>

        <button
          type="button"
          data-testid="computer-use-tile"
          className="block w-full bg-muted/40"
          aria-label={t("thread.computerUse.enlarge", { app: tile.app })}
          disabled={!tile.frame}
          onClick={() => setEnlarged(true)}
        >
          {tile.frame ? (
            <img
              src={frameSrc(tile.frame)}
              alt={tile.title || tile.app}
              className="max-h-[45vh] w-full object-contain"
            />
          ) : (
            <div className="flex h-28 items-center justify-center text-xs text-muted-foreground">
              {t("thread.computerUse.noFrame")}
            </div>
          )}
        </button>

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
          {list.length > 1 ? (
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
      </div>
      <Dialog open={enlarged && !!tile.frame} onOpenChange={setEnlarged}>
        <DialogContent className="max-w-[90vw] p-3" aria-describedby={undefined}>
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
