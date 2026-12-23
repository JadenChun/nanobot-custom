/**
 * Geometry of the chat pane: the centered message column and the right rail
 * (session summary card and docked computer-use preview).
 *
 * A wide pane centers the column and fits the rail in the empty right gutter.
 * On a laptop-sized pane that gutter is too small, so instead of hiding the
 * rail the column moves left, and narrows only as far as it must, to make room.
 */

/** Widest message column (`max-w-[46rem]`). */
export const THREAD_COLUMN_MAX_WIDTH = 736;
/** Narrowest message column that may sit beside the rail. */
export const THREAD_COLUMN_MIN_WIDTH_BESIDE_RAIL = 600;
export const THREAD_RAIL_MIN_WIDTH = 264;
export const THREAD_RAIL_MAX_WIDTH = 368;
const THREAD_RAIL_WIDTH_RATIO = 0.27;
export const HOME_WORK_RAIL_MIN_WIDTH = 320;
export const HOME_WORK_RAIL_MAX_WIDTH = 420;
const HOME_WORK_RAIL_WIDTH_RATIO = 0.31;
/** The column's own side padding (`sm:px-4`). */
const COLUMN_EDGE_PADDING = 16;
/** Extra breathing room between the transcript and the summary rail. */
const THREAD_RAIL_GAP = 24;
/**
 * Above this pane width the prompt rail shows at the left edge
 * (`.thread-prompt-rail`: hidden in a `thread-viewport` container up to 59rem).
 */
const PROMPT_RAIL_PANE_MIN_WIDTH = 944;
/** Keeps the column clear of the prompt rail (left 1.75rem + w-9 + 0.5rem gap). */
const PROMPT_RAIL_GUTTER = 72;

export interface ThreadColumnLayout {
  /** The rail fits beside a column of at least the minimum width. */
  railFits: boolean;
  /** Width of the rail, its own padding included. */
  railWidth: number;
  /** The centered column already leaves room for the rail, so nothing moves. */
  centered: boolean;
  /** The column keeps its full width beside the rail. */
  fullColumn: boolean;
  /** Space from the pane's left edge to the column when the rail is shown. */
  columnStart: number;
  /** Space from the column to the pane's right edge when the rail is shown. */
  columnEnd: number;
}

export const MIN_DOCKED_CHAT_WIDTH = 380;
export const MIN_PANE_WIDTH_WITH_DOCKED_SUMMARY =
  THREAD_RAIL_MIN_WIDTH + COLUMN_EDGE_PADDING + MIN_DOCKED_CHAT_WIDTH;

export function threadColumnLayout(
  paneWidth: number,
  minColumnWidth = THREAD_COLUMN_MIN_WIDTH_BESIDE_RAIL,
  wideRail = false,
  promptRailVisible = true,
): ThreadColumnLayout {
  const pane = Math.max(0, Math.floor(paneWidth));
  const minRail = wideRail ? HOME_WORK_RAIL_MIN_WIDTH : THREAD_RAIL_MIN_WIDTH;
  const maxRail = wideRail ? HOME_WORK_RAIL_MAX_WIDTH : THREAD_RAIL_MAX_WIDTH;
  const ratio = wideRail ? HOME_WORK_RAIL_WIDTH_RATIO : THREAD_RAIL_WIDTH_RATIO;
  const railWidth = Math.max(
    minRail,
    Math.min(maxRail, Math.round(pane * ratio)),
  );
  const minStart = promptRailVisible && pane > PROMPT_RAIL_PANE_MIN_WIDTH
    ? PROMPT_RAIL_GUTTER
    : COLUMN_EDGE_PADDING;
  const railReservation = railWidth + THREAD_RAIL_GAP;
  const column = Math.min(THREAD_COLUMN_MAX_WIDTH, pane - minStart - railReservation);
  if (column < minColumnWidth) {
    return {
      railFits: false,
      railWidth,
      centered: false,
      fullColumn: false,
      columnStart: COLUMN_EDGE_PADDING,
      columnEnd: COLUMN_EDGE_PADDING,
    };
  }
  const free = pane - column;
  // Stay centered in the pane when the right gutter fits the rail + gap; on
  // narrower panes shift left only as far as needed, never past minStart.
  const columnEnd = Math.ceil(Math.min(Math.max(railReservation, free / 2), free - minStart));
  const columnStart = free - columnEnd;
  return {
    railFits: true,
    railWidth,
    centered: column === THREAD_COLUMN_MAX_WIDTH && free / 2 >= railReservation && free / 2 >= minStart,
    fullColumn: column === THREAD_COLUMN_MAX_WIDTH,
    columnStart,
    columnEnd,
  };
}
