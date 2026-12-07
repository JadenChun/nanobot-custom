/**
 * Desktop sidebar geometry shared by the shell, the resize handle and tests.
 *
 * The width is a user preference (drag the sidebar edge); the viewport cutoff
 * decides whether the sidebar is docked in flow or a slide-over sheet.
 */

export const SIDEBAR_WIDTH_STORAGE_KEY = "nanobot-webui.sidebar-width";

/** Default docked width; Codex-like proportions leave more room for the chat. */
export const SIDEBAR_DEFAULT_WIDTH = 232;
export const SIDEBAR_MIN_WIDTH = 200;
export const SIDEBAR_MAX_WIDTH = 360;
/** Collapsed icon rail. */
export const SIDEBAR_RAIL_WIDTH = 56;
/** Width of the slide-over sheet used below the docking cutoff. */
export const SIDEBAR_SHEET_WIDTH = 272;
/**
 * Smallest viewport that keeps the sidebar docked. Keep in sync with the
 * `min-[900px]:` Tailwind variants that toggle the docked/sheet sidebars.
 */
export const SIDEBAR_DOCK_MIN_VIEWPORT = 900;
export const SIDEBAR_DOCK_MEDIA_QUERY = `(min-width: ${SIDEBAR_DOCK_MIN_VIEWPORT}px)`;
/** Keyboard resize step (Shift multiplies it). */
export const SIDEBAR_KEYBOARD_STEP = 16;

export function clampSidebarWidth(width: number): number {
  if (!Number.isFinite(width)) return SIDEBAR_DEFAULT_WIDTH;
  return Math.min(SIDEBAR_MAX_WIDTH, Math.max(SIDEBAR_MIN_WIDTH, Math.round(width)));
}

export function readSidebarWidth(): number {
  if (typeof window === "undefined") return SIDEBAR_DEFAULT_WIDTH;
  try {
    const raw = window.localStorage.getItem(SIDEBAR_WIDTH_STORAGE_KEY);
    if (raw === null) return SIDEBAR_DEFAULT_WIDTH;
    const parsed = Number(raw);
    return Number.isFinite(parsed) ? clampSidebarWidth(parsed) : SIDEBAR_DEFAULT_WIDTH;
  } catch {
    return SIDEBAR_DEFAULT_WIDTH;
  }
}

export function writeSidebarWidth(width: number): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(SIDEBAR_WIDTH_STORAGE_KEY, String(clampSidebarWidth(width)));
  } catch {
    // ignore storage errors (private mode, etc.)
  }
}
