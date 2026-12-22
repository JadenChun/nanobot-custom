import { useCallback, useLayoutEffect, useMemo, useReducer } from "react";

/**
 * Item-keyed state for the chat side panel.
 *
 * Every opened item is its own tab. Opening an item that is already open
 * focuses it instead of adding a duplicate, and the panel never holds more
 * than {@link MAX_INSPECTOR_TABS} tabs: opening one more closes the least
 * recently used tab that is not currently selected.
 *
 * Tabs belong to one session ("owner"). Switching sessions drops them all.
 */
export type InspectorTabKey =
  | "changes"
  | "processes"
  | "artifacts"
  | "subagents"
  | "subagent"
  | "assets"
  | "browser"
  | `process:${string}`
  | `file:${string}`;

export const MAX_INSPECTOR_TABS = 8;

/** Per-tab intent applied once when a tab is opened, e.g. scroll Changes to a file. */
export interface InspectorReveal {
  file?: string;
}

export interface InspectorTabEntry {
  key: InspectorTabKey;
  /** Increments on every open() so a consumer can re-apply a selection. */
  openNonce: number;
  reveal?: InspectorReveal;
  /** Increments only when a new reveal payload is supplied. */
  revealNonce: number;
  /** Recency stamp used for eviction. */
  usedAt: number;
}

export interface InspectorTabsState {
  ownerKey: string | null;
  tabs: readonly InspectorTabEntry[];
  selected: InspectorTabKey | null;
  clock: number;
}

export type InspectorTabsAction =
  | { type: "open"; ownerKey: string | null; key: InspectorTabKey; reveal?: InspectorReveal }
  | { type: "close"; ownerKey: string | null; key: InspectorTabKey }
  | { type: "select"; ownerKey: string | null; key: InspectorTabKey }
  | { type: "replace"; ownerKey: string | null; from: InspectorTabKey; to: InspectorTabKey }
  | { type: "reset"; ownerKey: string | null };

/** Tabs that render the session-activity viewers (as opposed to a file, assets or subagent). */
export function isActivityTabKey(key: InspectorTabKey): boolean {
  return key === "changes"
    || key === "processes"
    || key === "artifacts"
    || key === "subagents"
    || key.startsWith("process:");
}

export function emptyInspectorTabsState(ownerKey: string | null): InspectorTabsState {
  return { ownerKey, tabs: [], selected: null, clock: 0 };
}

export function inspectorTabsReducer(
  current: InspectorTabsState,
  action: InspectorTabsAction,
): InspectorTabsState {
  // Anything addressed to another session starts from an empty panel.
  const state = current.ownerKey === action.ownerKey
    ? current
    : emptyInspectorTabsState(action.ownerKey);

  switch (action.type) {
    case "reset":
      return state;
    case "select": {
      const index = state.tabs.findIndex((tab) => tab.key === action.key);
      if (index === -1) return state;
      const clock = state.clock + 1;
      return {
        ...state,
        clock,
        selected: action.key,
        tabs: state.tabs.map((tab, position) => (position === index ? { ...tab, usedAt: clock } : tab)),
      };
    }
    case "replace": {
      // Show another item in the same tab, e.g. stepping through artifacts in one preview.
      if (action.from === action.to) return state;
      const index = state.tabs.findIndex((tab) => tab.key === action.from);
      if (index === -1) return state;
      const clock = state.clock + 1;
      if (state.tabs.some((tab) => tab.key === action.to)) {
        // The item already has a tab: keep that one and drop the tab we came from.
        return {
          ...state,
          clock,
          selected: action.to,
          tabs: state.tabs
            .filter((tab) => tab.key !== action.from)
            .map((tab) => (tab.key === action.to ? { ...tab, usedAt: clock } : tab)),
        };
      }
      return {
        ...state,
        clock,
        selected: action.to,
        tabs: state.tabs.map((tab, position) => (position === index
          ? { key: action.to, openNonce: clock, revealNonce: 0, usedAt: clock }
          : tab)),
      };
    }
    case "close": {
      const index = state.tabs.findIndex((tab) => tab.key === action.key);
      if (index === -1) return state;
      const tabs = state.tabs.filter((tab) => tab.key !== action.key);
      if (state.selected !== action.key) return { ...state, tabs };
      const neighbour = state.tabs[index + 1] ?? state.tabs[index - 1] ?? null;
      const clock = state.clock + 1;
      return {
        ...state,
        clock,
        tabs: neighbour
          ? tabs.map((tab) => (tab.key === neighbour.key ? { ...tab, usedAt: clock } : tab))
          : tabs,
        selected: neighbour?.key ?? null,
      };
    }
    case "open": {
      const clock = state.clock + 1;
      const existing = state.tabs.find((tab) => tab.key === action.key);
      if (existing) {
        const revealed = action.reveal !== undefined;
        return {
          ...state,
          clock,
          selected: action.key,
          tabs: state.tabs.map((tab) => (tab.key === action.key
            ? {
                ...tab,
                openNonce: clock,
                usedAt: clock,
                ...(revealed ? { reveal: action.reveal, revealNonce: clock } : {}),
              }
            : tab)),
        };
      }
      let tabs = state.tabs;
      if (tabs.length >= MAX_INSPECTOR_TABS) {
        const victim = tabs
          .filter((tab) => tab.key !== state.selected)
          .reduce<InspectorTabEntry | null>(
            (oldest, tab) => (oldest === null || tab.usedAt < oldest.usedAt ? tab : oldest),
            null,
          );
        if (victim) tabs = tabs.filter((tab) => tab.key !== victim.key);
      }
      const entry: InspectorTabEntry = {
        key: action.key,
        openNonce: clock,
        reveal: action.reveal,
        revealNonce: action.reveal ? clock : 0,
        usedAt: clock,
      };
      return { ...state, clock, tabs: [...tabs, entry], selected: action.key };
    }
  }
}

export interface InspectorTabsApi {
  tabs: readonly InspectorTabEntry[];
  selected: InspectorTabKey | null;
  open: (key: InspectorTabKey, options?: { reveal?: InspectorReveal }) => void;
  close: (key: InspectorTabKey) => void;
  select: (key: InspectorTabKey) => void;
  /** Swap the item shown in tab `from` for `to`, keeping the tab's place. */
  replace: (from: InspectorTabKey, to: InspectorTabKey) => void;
  reset: () => void;
}

/** Side-panel tab state for one session. Changing `ownerKey` drops every open tab. */
export function useInspectorTabs(ownerKey: string | null): InspectorTabsApi {
  const [state, dispatch] = useReducer(inspectorTabsReducer, ownerKey, emptyInspectorTabsState);
  // A session switch must not show the previous session's tabs, not even for one frame.
  useLayoutEffect(() => {
    dispatch({ type: "reset", ownerKey });
  }, [ownerKey]);
  const current = state.ownerKey === ownerKey ? state : null;

  const open = useCallback<InspectorTabsApi["open"]>((key, options) => {
    if (ownerKey === null) return;
    dispatch({ type: "open", ownerKey, key, reveal: options?.reveal });
  }, [ownerKey]);
  const close = useCallback<InspectorTabsApi["close"]>((key) => {
    dispatch({ type: "close", ownerKey, key });
  }, [ownerKey]);
  const select = useCallback<InspectorTabsApi["select"]>((key) => {
    dispatch({ type: "select", ownerKey, key });
  }, [ownerKey]);
  const replace = useCallback<InspectorTabsApi["replace"]>((from, to) => {
    dispatch({ type: "replace", ownerKey, from, to });
  }, [ownerKey]);
  const reset = useCallback(() => {
    dispatch({ type: "reset", ownerKey });
  }, [ownerKey]);

  return useMemo(
    () => ({
      tabs: current?.tabs ?? [],
      selected: current?.selected ?? null,
      open,
      close,
      select,
      replace,
      reset,
    }),
    [close, current, open, replace, reset, select],
  );
}
