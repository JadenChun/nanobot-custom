// Window geometry restored on the next launch: what tauri-plugin-window-state keeps with
// WINDOW_STATE_FLAGS (size, maximized, and position on macOS only; Wayland compositors do not
// let clients place their own windows). Only types are imported from Electron.
import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

export const DEFAULT_SIZE = { width: 1120, height: 780 } as const;
export const MIN_SIZE = { width: 520, height: 620 } as const;
/** Height a new window leaves free below itself (macOS). */
const MACOS_DEFAULT_HEIGHT_MARGIN = 120;

export type Area = { x: number; y: number; width: number; height: number };

export type WindowState = {
  width: number;
  height: number;
  x?: number;
  y?: number;
  maximized: boolean;
};

/** Constructor bounds. Without `x` and `y` Electron centers the window. */
export type Placement = WindowState;

export type StatefulWindow = {
  isDestroyed(): boolean;
  isMaximized(): boolean;
  /** The bounds the window returns to when it is neither maximized nor full screen. */
  getNormalBounds(): Area;
};

const isSize = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value) && value > 0;
const isCoordinate = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);

/** Null if there is no usable saved state. */
export function readWindowState(path: string): WindowState | null {
  let value: unknown;
  try {
    value = JSON.parse(readFileSync(path, "utf8"));
  } catch {
    return null;
  }
  if (typeof value !== "object" || value === null) return null;
  const { width, height, x, y, maximized } = value as Record<string, unknown>;
  if (!isSize(width) || !isSize(height)) return null;
  const state: WindowState = { width, height, maximized: maximized === true };
  if (isCoordinate(x) && isCoordinate(y)) {
    state.x = x;
    state.y = y;
  }
  return state;
}

/** Losing the geometry is harmless, so failures are ignored. */
export function writeWindowState(path: string, state: WindowState): void {
  const temporary = `${path}.tmp`;
  try {
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(temporary, JSON.stringify(state), { mode: 0o600 });
    renameSync(temporary, path);
  } catch {
    try {
      rmSync(temporary, { force: true });
    } catch {
      // Nothing more to clean up.
    }
  }
}

export function saveWindowState(
  path: string,
  window: StatefulWindow,
  platform: NodeJS.Platform,
): void {
  if (window.isDestroyed()) return;
  const { x, y, width, height } = window.getNormalBounds();
  writeWindowState(path, {
    width,
    height,
    ...(platform === "darwin" ? { x, y } : {}),
    maximized: window.isMaximized(),
  });
}

// The minimum wins over a display that is smaller than it: Electron enforces it anyway.
const clamp = (value: number, low: number, high: number): number =>
  Math.max(low, Math.min(value, high));

function overlap(a: Area, b: Area): number {
  const width = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x);
  const height = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
  return width > 0 && height > 0 ? width * height : 0;
}

/** `displays` and `primary` are work areas. */
export function placeWindow(
  saved: WindowState | null,
  displays: readonly Area[],
  primary: Area,
  platform: NodeJS.Platform,
): Placement {
  if (saved === null) {
    const margin = platform === "darwin" ? MACOS_DEFAULT_HEIGHT_MARGIN : 0;
    return {
      width: clamp(DEFAULT_SIZE.width, MIN_SIZE.width, primary.width),
      height: clamp(DEFAULT_SIZE.height, MIN_SIZE.height, primary.height - margin),
      maximized: false,
    };
  }
  const fit = (area: { width: number; height: number }) => ({
    width: clamp(saved.width, MIN_SIZE.width, area.width),
    height: clamp(saved.height, MIN_SIZE.height, area.height),
    maximized: saved.maximized,
  });

  if (platform !== "darwin") {
    // The compositor chooses the display, so allow the size of the largest one.
    const areas = displays.length > 0 ? displays : [primary];
    return fit({
      width: Math.max(...areas.map((area) => area.width)),
      height: Math.max(...areas.map((area) => area.height)),
    });
  }

  const { x, y } = saved;
  if (x === undefined || y === undefined) return fit(primary);
  const bounds = { x, y, width: saved.width, height: saved.height };
  let best: Area | null = null;
  for (const display of displays) {
    if (overlap(bounds, display) > (best === null ? 0 : overlap(bounds, best))) best = display;
  }
  // Entirely off-screen, for example after a display was removed: center it.
  if (best === null) return fit(primary);
  const size = fit(best);
  return {
    ...size,
    x: clamp(x, best.x, best.x + best.width - size.width),
    y: clamp(y, best.y, best.y + best.height - size.height),
  };
}
