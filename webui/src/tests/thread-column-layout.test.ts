import { describe, expect, it } from "vitest";

import {
  THREAD_COLUMN_MAX_WIDTH,
  THREAD_COLUMN_MIN_WIDTH_BESIDE_RAIL,
  threadColumnLayout,
} from "@/components/thread/thread-column-layout";

describe("threadColumnLayout", () => {
  it("keeps a wide pane centered with the rail in the empty gutter", () => {
    const layout = threadColumnLayout(1_688);
    expect(layout).toMatchObject({ railFits: true, centered: true, railWidth: 368 });
    expect(layout.columnStart).toBe(476);
    expect(layout.columnEnd).toBe(476);
    expect(layout.columnStart + THREAD_COLUMN_MAX_WIDTH + layout.columnEnd).toBe(1_688);
  });

  it("moves the column left on a laptop pane and keeps it clear of both rails", () => {
    // 1440px window minus the 232px sidebar: the column keeps its full width.
    const wide = threadColumnLayout(1_208);
    expect(wide).toMatchObject({ railFits: true, centered: false, fullColumn: true });
    expect(1_208 - wide.columnStart - wide.columnEnd).toBe(THREAD_COLUMN_MAX_WIDTH);
    expect(wide.columnEnd).toBeGreaterThanOrEqual(wide.railWidth + 24);
    expect(wide.columnStart).toBeLessThan(wide.columnEnd);
    // 1280px window: the column narrows, but never into the prompt rail gutter.
    const laptop = threadColumnLayout(1_048);
    expect(laptop).toMatchObject({ railFits: true, fullColumn: false, columnStart: 72, columnEnd: 307 });
    expect(1_048 - laptop.columnStart - laptop.columnEnd).toBe(669);
  });

  it("centers the chat when the wide Home rail fits inside the right gutter", () => {
    const layout = threadColumnLayout(1_400, undefined, true);

    expect(layout).toMatchObject({ railFits: true, centered: false, fullColumn: true });
    expect(layout.railWidth).toBe(420);
    expect(layout.columnStart).toBe(220);
    expect(layout.columnEnd).toBe(444);
    expect(layout.columnEnd - layout.railWidth).toBe(24);

    const wide = threadColumnLayout(1_688, undefined, true);
    expect(wide).toMatchObject({ railFits: true, centered: true, fullColumn: true });
    expect(wide.columnStart).toBe(476);
    expect(wide.columnEnd).toBe(476);
    expect(wide.columnEnd).toBeGreaterThanOrEqual(wide.railWidth + 24);
  });

  it("changes continuously from the moved layout to the centered one", () => {
    let previousStart = 0;
    for (let pane = 900; pane <= 1_800; pane += 1) {
      const layout = threadColumnLayout(pane);
      if (!layout.railFits) continue;
      const column = pane - layout.columnStart - layout.columnEnd;
      expect(column).toBeGreaterThanOrEqual(THREAD_COLUMN_MIN_WIDTH_BESIDE_RAIL);
      expect(column).toBeLessThanOrEqual(THREAD_COLUMN_MAX_WIDTH);
      expect(layout.columnEnd).toBeGreaterThanOrEqual(layout.railWidth);
      if (previousStart && (pane < 945 || pane > 960)) {
        expect(Math.abs(layout.columnStart - previousStart)).toBeLessThanOrEqual(1);
      }
      previousStart = layout.columnStart;
    }
  });

  it("leaves no rail when the column would get too narrow", () => {
    expect(threadColumnLayout(904).railFits).toBe(true);
    expect(threadColumnLayout(880).railFits).toBe(false);
    expect(threadColumnLayout(390).railFits).toBe(false);
    expect(threadColumnLayout(0).railFits).toBe(false);
  });
});
