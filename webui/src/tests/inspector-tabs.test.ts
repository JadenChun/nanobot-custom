import { describe, expect, it } from "vitest";

import {
  MAX_INSPECTOR_TABS,
  inspectorTabsReducer,
  emptyInspectorTabsState,
  isActivityTabKey,
  type InspectorTabKey,
  type InspectorTabsState,
} from "@/components/thread/inspector-tabs";

const OWNER = "websocket:chat-a";

function open(state: InspectorTabsState, key: InspectorTabKey, reveal?: { file?: string }) {
  return inspectorTabsReducer(state, { type: "open", ownerKey: OWNER, key, reveal });
}

function keys(state: InspectorTabsState) {
  return state.tabs.map((tab) => tab.key);
}

describe("inspectorTabsReducer", () => {
  it("opens a tab, selects it and does not duplicate it when reopened", () => {
    let state = emptyInspectorTabsState(OWNER);
    state = open(state, "file:/a.ts");
    state = open(state, "file:/b.ts");
    expect(keys(state)).toEqual(["file:/a.ts", "file:/b.ts"]);
    expect(state.selected).toBe("file:/b.ts");

    state = open(state, "file:/a.ts");
    expect(keys(state)).toEqual(["file:/a.ts", "file:/b.ts"]);
    expect(state.selected).toBe("file:/a.ts");
  });

  it("bumps the open nonce every time a tab is opened", () => {
    let state = open(emptyInspectorTabsState(OWNER), "process:abc");
    const first = state.tabs[0].openNonce;
    state = open(state, "process:abc");
    expect(state.tabs[0].openNonce).toBeGreaterThan(first);
  });

  it("replaces the reveal payload on reopen and keeps it when none is given", () => {
    let state = open(emptyInspectorTabsState(OWNER), "changes", { file: "/a.ts" });
    expect(state.tabs[0].reveal).toEqual({ file: "/a.ts" });
    const firstRevealNonce = state.tabs[0].revealNonce;

    state = open(state, "changes");
    expect(state.tabs[0].reveal).toEqual({ file: "/a.ts" });
    expect(state.tabs[0].revealNonce).toBe(firstRevealNonce);

    state = open(state, "changes", { file: "/b.ts" });
    expect(state.tabs[0].reveal).toEqual({ file: "/b.ts" });
    expect(state.tabs[0].revealNonce).toBeGreaterThan(firstRevealNonce);
  });

  it("evicts the least recently used tab that is not selected when the ninth opens", () => {
    let state = emptyInspectorTabsState(OWNER);
    const names = Array.from({ length: MAX_INSPECTOR_TABS }, (_, index) => "file:/f" + index);
    for (const name of names) state = open(state, name as InspectorTabKey);
    expect(state.tabs).toHaveLength(MAX_INSPECTOR_TABS);

    // Touch the oldest tab so the second-oldest becomes the eviction candidate.
    state = inspectorTabsReducer(state, { type: "select", ownerKey: OWNER, key: "file:/f0" });
    state = open(state, "file:/extra");
    expect(state.tabs).toHaveLength(MAX_INSPECTOR_TABS);
    expect(keys(state)).not.toContain("file:/f1");
    expect(keys(state)).toContain("file:/f0");
    expect(state.selected).toBe("file:/extra");
  });

  it("never evicts the selected tab even when it is the least recently used", () => {
    let state = emptyInspectorTabsState(OWNER);
    for (let index = 0; index < MAX_INSPECTOR_TABS; index += 1) {
      state = open(state, ("file:/f" + index) as InspectorTabKey);
    }
    // Force the selection onto the oldest entry without touching its usage stamp.
    state = { ...state, selected: "file:/f0" };
    state = open(state, "file:/extra");
    expect(keys(state)).toContain("file:/f0");
    expect(keys(state)).not.toContain("file:/f1");
  });

  it("selects the right neighbour after closing, then the left, then nothing", () => {
    let state = emptyInspectorTabsState(OWNER);
    state = open(state, "changes");
    state = open(state, "artifacts");
    state = open(state, "browser");

    state = inspectorTabsReducer(state, { type: "select", ownerKey: OWNER, key: "artifacts" });
    state = inspectorTabsReducer(state, { type: "close", ownerKey: OWNER, key: "artifacts" });
    expect(state.selected).toBe("browser");

    state = inspectorTabsReducer(state, { type: "close", ownerKey: OWNER, key: "browser" });
    expect(state.selected).toBe("changes");

    state = inspectorTabsReducer(state, { type: "close", ownerKey: OWNER, key: "changes" });
    expect(state.selected).toBeNull();
    expect(state.tabs).toEqual([]);
  });

  it("keeps the selection when a different tab closes", () => {
    let state = emptyInspectorTabsState(OWNER);
    state = open(state, "changes");
    state = open(state, "artifacts");
    state = inspectorTabsReducer(state, { type: "close", ownerKey: OWNER, key: "changes" });
    expect(state.selected).toBe("artifacts");
  });

  it("ignores select and close for tabs that are not open", () => {
    const state = open(emptyInspectorTabsState(OWNER), "changes");
    expect(inspectorTabsReducer(state, { type: "select", ownerKey: OWNER, key: "browser" })).toBe(state);
    expect(inspectorTabsReducer(state, { type: "close", ownerKey: OWNER, key: "browser" })).toBe(state);
  });

  it("drops every tab when the owner session changes", () => {
    let state = open(emptyInspectorTabsState(OWNER), "changes");
    state = inspectorTabsReducer(state, { type: "reset", ownerKey: "websocket:chat-b" });
    expect(state.ownerKey).toBe("websocket:chat-b");
    expect(state.tabs).toEqual([]);
    expect(state.selected).toBeNull();

    // An action addressed to a new owner never inherits the old owner's tabs.
    let stale = open(emptyInspectorTabsState(OWNER), "changes");
    stale = inspectorTabsReducer(stale, {
      type: "open",
      ownerKey: "websocket:chat-b",
      key: "browser",
    });
    expect(keys(stale)).toEqual(["browser"]);
  });

  it("returns the same state for a reset that changes nothing", () => {
    const state = emptyInspectorTabsState(OWNER);
    expect(inspectorTabsReducer(state, { type: "reset", ownerKey: OWNER })).toBe(state);
  });
});

describe("isActivityTabKey", () => {
  it("is true only for the session-activity tabs", () => {
    for (const key of ["changes", "processes", "artifacts", "subagents", "process:abc"] as const) {
      expect(isActivityTabKey(key)).toBe(true);
    }
    for (const key of ["browser", "subagent", "file:/a.ts"] as const) {
      expect(isActivityTabKey(key)).toBe(false);
    }
  });

  it("replaces a tab's item in place and selects it", () => {
    let state = emptyInspectorTabsState(OWNER);
    state = open(state, "file:/a.png");
    state = open(state, "changes");
    state = open(state, "file:/b.png");
    state = inspectorTabsReducer(state, { type: "replace", ownerKey: OWNER, from: "file:/a.png", to: "file:/c.mp4" });
    expect(keys(state)).toEqual(["file:/c.mp4", "changes", "file:/b.png"]);
    expect(state.selected).toBe("file:/c.mp4");
  });

  it("drops the source tab when the replacement already has its own tab", () => {
    let state = emptyInspectorTabsState(OWNER);
    state = open(state, "file:/a.png");
    state = open(state, "file:/b.png");
    state = inspectorTabsReducer(state, { type: "replace", ownerKey: OWNER, from: "file:/b.png", to: "file:/a.png" });
    expect(keys(state)).toEqual(["file:/a.png"]);
    expect(state.selected).toBe("file:/a.png");
  });

  it("ignores a replace for a tab that is not open", () => {
    let state = emptyInspectorTabsState(OWNER);
    state = open(state, "file:/a.png");
    expect(inspectorTabsReducer(state, { type: "replace", ownerKey: OWNER, from: "file:/x", to: "file:/y" })).toBe(state);
  });
});
