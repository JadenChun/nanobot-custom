import { afterEach, describe, expect, it } from "vitest";

import { MIN_INSPECTOR_DOCK_WIDTH } from "@/components/thread/ThreadInspector";
import {
  SIDEBAR_DEFAULT_WIDTH,
  SIDEBAR_MAX_WIDTH,
  SIDEBAR_MIN_WIDTH,
  SIDEBAR_WIDTH_STORAGE_KEY,
  clampSidebarWidth,
  readSidebarWidth,
  writeSidebarWidth,
} from "@/lib/sidebar-layout";

describe("sidebar layout", () => {
  afterEach(() => localStorage.removeItem(SIDEBAR_WIDTH_STORAGE_KEY));

  it("clamps widths to the supported range", () => {
    expect(clampSidebarWidth(10)).toBe(SIDEBAR_MIN_WIDTH);
    expect(clampSidebarWidth(5000)).toBe(SIDEBAR_MAX_WIDTH);
    expect(clampSidebarWidth(250.4)).toBe(250);
    expect(clampSidebarWidth(Number.NaN)).toBe(SIDEBAR_DEFAULT_WIDTH);
  });

  it("falls back to the default for missing or invalid stored values", () => {
    expect(readSidebarWidth()).toBe(SIDEBAR_DEFAULT_WIDTH);
    localStorage.setItem(SIDEBAR_WIDTH_STORAGE_KEY, "wide");
    expect(readSidebarWidth()).toBe(SIDEBAR_DEFAULT_WIDTH);
    localStorage.setItem(SIDEBAR_WIDTH_STORAGE_KEY, "9999");
    expect(readSidebarWidth()).toBe(SIDEBAR_MAX_WIDTH);
  });

  it("persists a clamped width", () => {
    writeSidebarWidth(280);
    expect(localStorage.getItem(SIDEBAR_WIDTH_STORAGE_KEY)).toBe("280");
    expect(readSidebarWidth()).toBe(280);
    writeSidebarWidth(1);
    expect(readSidebarWidth()).toBe(SIDEBAR_MIN_WIDTH);
  });
});

describe("inspector docking on laptop windows", () => {
  it("docks in a roughly 1000px window with the default sidebar", () => {
    // 1000px window minus the 232px default sidebar.
    expect(1000 - SIDEBAR_DEFAULT_WIDTH).toBeGreaterThanOrEqual(MIN_INSPECTOR_DOCK_WIDTH);
  });
});
