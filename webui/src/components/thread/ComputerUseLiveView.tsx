import { Monitor, Square } from "lucide-react";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";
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

const BADGE_CLASS: Record<ComputerUseTile["state"], string> = {
  working: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300",
  paused: "bg-amber-500/15 text-amber-700 dark:text-amber-300",
  foreground: "bg-sky-500/15 text-sky-700 dark:text-sky-300",
  stopped: "bg-muted text-muted-foreground",
};

function frameSrc(frame: string): string {
  return `data:image/jpeg;base64,${frame}`;
}

/**
 * Live View of every window the agent holds (DESIGN §7). Renders nothing while there
 * is no computer-use activity; frames are only requested while the panel is open.
 */
export function ComputerUseLiveView() {
  const { client } = useClient();
  const { t } = useTranslation();
  const tiles = useComputerUseTiles(client);
  const [open, setOpen] = useState(false);
  const [enlarged, setEnlarged] = useState<string | null>(null);
  const list = Object.values(tiles).sort((a, b) => a.windowId.localeCompare(b.windowId));
  const visible = open && list.length > 0;

  useEffect(() => {
    if (!visible) return undefined;
    return client.subscribeComputerUse(true);
  }, [client, visible]);

  useEffect(() => {
    if (list.length === 0 && open) setOpen(false);
  }, [list.length, open]);

  if (list.length === 0) return null;
  const big = enlarged ? tiles[enlarged] : undefined;
  const stateLabel = (state: ComputerUseTile["state"]) => t(`thread.computerUse.state.${state}`);

  return (
    <>
      <Button
        type="button"
        variant="ghost"
        size="icon"
        aria-label={t("thread.computerUse.open")}
        data-testid="computer-use-open"
        onClick={() => setOpen(true)}
        className="host-no-drag relative h-8 w-8 rounded-full text-muted-foreground hover:bg-accent/45 hover:text-foreground"
      >
        <Monitor className="h-4 w-4" aria-hidden />
        <span className="absolute -right-0.5 -top-0.5 min-w-4 rounded-full bg-primary px-1 text-[10px] leading-4 text-primary-foreground">
          {list.length}
        </span>
      </Button>
      <Sheet open={visible} onOpenChange={setOpen}>
        <SheetContent side="right" className="w-full gap-3 p-4 sm:max-w-md" aria-describedby={undefined}>
          <div className="flex items-center justify-between gap-2 pr-8">
            <SheetTitle className="text-sm font-medium">{t("thread.computerUse.title")}</SheetTitle>
            <Button
              type="button"
              variant="outline"
              size="sm"
              data-testid="computer-use-stop-all"
              onClick={() => client.stopAllComputerUse()}
            >
              <Square className="mr-1 h-3 w-3" aria-hidden />
              {t("thread.computerUse.stopAll")}
            </Button>
          </div>
          <ul className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto" data-testid="computer-use-tiles">
            {list.map((tile) => (
              <li
                key={tile.windowId}
                data-testid="computer-use-tile"
                className="overflow-hidden rounded-lg border border-border/70 bg-card"
              >
                <button
                  type="button"
                  className="block w-full bg-muted/40"
                  aria-label={t("thread.computerUse.enlarge", { app: tile.app })}
                  disabled={!tile.frame}
                  onClick={() => setEnlarged(tile.windowId)}
                >
                  {tile.frame ? (
                    <img src={frameSrc(tile.frame)} alt={tile.title || tile.app} className="w-full object-contain" />
                  ) : (
                    <div className="flex h-28 items-center justify-center text-xs text-muted-foreground">
                      {t("thread.computerUse.noFrame")}
                    </div>
                  )}
                </button>
                <div className="flex items-center gap-2 px-3 py-2 text-xs">
                  <div className="min-w-0 flex-1">
                    <div className="truncate font-medium">{tile.app}{tile.title ? ` · ${tile.title}` : ""}</div>
                    <div className="truncate text-muted-foreground" title={tile.session}>{tile.session}</div>
                  </div>
                  <span
                    data-testid="computer-use-badge"
                    className={cn("shrink-0 rounded-full px-2 py-0.5 text-[11px]", BADGE_CLASS[tile.state])}
                  >
                    {stateLabel(tile.state)}
                  </span>
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    disabled={tile.state === "stopped"}
                    onClick={() => client.stopComputerUse(tile.session)}
                  >
                    {t("thread.computerUse.stop")}
                  </Button>
                </div>
              </li>
            ))}
          </ul>
        </SheetContent>
      </Sheet>
      <Dialog open={!!big?.frame} onOpenChange={(next) => { if (!next) setEnlarged(null); }}>
        <DialogContent className="max-w-[90vw] p-3" aria-describedby={undefined}>
          <DialogTitle className="truncate text-sm">
            {big ? `${big.app}${big.title ? ` · ${big.title}` : ""} — ${stateLabel(big.state)}` : ""}
          </DialogTitle>
          {big?.frame ? (
            <img src={frameSrc(big.frame)} alt={big.title || big.app} className="max-h-[80vh] w-full object-contain" />
          ) : null}
        </DialogContent>
      </Dialog>
    </>
  );
}
