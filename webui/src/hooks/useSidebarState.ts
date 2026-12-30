import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { useClient } from "@/providers/ClientProvider";
import { fetchSidebarState } from "@/lib/api";
import type { ChatSummary, SidebarStatePayload } from "@/lib/types";

const DEFAULT_SIDEBAR_STATE: SidebarStatePayload = {
  schema_version: 1,
  pinned_keys: [],
  archived_keys: [],
  session_order: [],
  title_overrides: {},
  project_name_overrides: {},
  tags_by_key: {},
  collapsed_groups: {},
  home_session_key: null,
  view: {
    density: "comfortable",
    show_previews: false,
    show_timestamps: false,
    show_archived: false,
    sort: "updated_desc",
  },
  updated_at: null,
};

function uniqueStrings(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of value) {
    if (typeof item !== "string") continue;
    const cleaned = item.trim();
    if (!cleaned || seen.has(cleaned)) continue;
    seen.add(cleaned);
    out.push(cleaned);
  }
  return out;
}

function stringMap(value: unknown): Record<string, string> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const out: Record<string, string> = {};
  for (const [key, raw] of Object.entries(value)) {
    if (typeof raw !== "string") continue;
    const cleanedKey = key.trim();
    const cleanedValue = raw.trim();
    if (!cleanedKey || !cleanedValue) continue;
    out[cleanedKey] = cleanedValue;
  }
  return out;
}

function tagsMap(value: unknown): Record<string, string[]> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const out: Record<string, string[]> = {};
  for (const [key, raw] of Object.entries(value)) {
    const cleanedKey = key.trim();
    if (!cleanedKey) continue;
    const tags = uniqueStrings(raw).slice(0, 12);
    if (tags.length) out[cleanedKey] = tags;
  }
  return out;
}

function boolMap(value: unknown): Record<string, boolean> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const out: Record<string, boolean> = {};
  for (const [key, raw] of Object.entries(value)) {
    const cleanedKey = key.trim();
    if (cleanedKey) out[cleanedKey] = Boolean(raw);
  }
  return out;
}

function normalizeSidebarState(raw: unknown): SidebarStatePayload {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return { ...DEFAULT_SIDEBAR_STATE, view: { ...DEFAULT_SIDEBAR_STATE.view } };
  }
  const value = raw as Partial<SidebarStatePayload>;
  const view = value.view && typeof value.view === "object"
    ? value.view
    : DEFAULT_SIDEBAR_STATE.view;
  const density = view.density === "compact" ? "compact" : "comfortable";
  const sort = ["updated_desc", "created_desc", "title_asc", "manual"].includes(view.sort)
    ? view.sort
    : "updated_desc";
  return {
    schema_version: 1,
    pinned_keys: uniqueStrings(value.pinned_keys),
    archived_keys: uniqueStrings(value.archived_keys),
    session_order: uniqueStrings(value.session_order),
    title_overrides: stringMap(value.title_overrides),
    project_name_overrides: stringMap(value.project_name_overrides),
    tags_by_key: tagsMap(value.tags_by_key),
    collapsed_groups: boolMap(value.collapsed_groups),
    ...(typeof value.home_revision === "number" ? {
      home_revision: value.home_revision,
      home_model: value.home_model ?? null,
    } : {}),
    home_session_key:
      typeof value.home_session_key === "string" && value.home_session_key.trim()
        ? value.home_session_key.trim()
        : null,
    view: {
      density,
      show_previews: Boolean(view.show_previews),
      show_timestamps: Boolean(view.show_timestamps),
      show_archived: Boolean(view.show_archived),
      sort,
    },
    updated_at: typeof value.updated_at === "string" ? value.updated_at : null,
  };
}

function pruneMissingSessions(
  state: SidebarStatePayload,
  sessions: ChatSummary[],
): SidebarStatePayload {
  const valid = new Set(sessions.map((session) => session.key));
  const filterKeys = (keys: string[]) => keys.filter((key) => valid.has(key));
  const filterMap = <T,>(map: Record<string, T>): Record<string, T> => {
    const out: Record<string, T> = {};
    for (const [key, value] of Object.entries(map)) {
      if (valid.has(key)) out[key] = value;
    }
    return out;
  };
  return {
    ...state,
    pinned_keys: filterKeys(state.pinned_keys),
    archived_keys: filterKeys(state.archived_keys),
    session_order: filterKeys(state.session_order),
    title_overrides: filterMap(state.title_overrides),
    tags_by_key: filterMap(state.tags_by_key),
    home_session_key:
      state.home_session_key && (state.home_revision !== undefined || valid.has(state.home_session_key))
        ? state.home_session_key
        : null,
  };
}

function sameState(a: SidebarStatePayload, b: SidebarStatePayload): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

export function useSidebarState(
  sessions: ChatSummary[],
  sessionsLoaded: boolean,
): {
  state: SidebarStatePayload;
  loading: boolean;
  refreshHome: () => Promise<void>;
  /** Optimistic local save status; a failed save stays visible until retry/readback. */
  saveState: "saved" | "pending" | "failed";
  update: (
    updater: (state: SidebarStatePayload) => SidebarStatePayload,
  ) => Promise<void>;
} {
  const { client, token } = useClient();
  const tokenRef = useRef(token);
  const stateRef = useRef(DEFAULT_SIDEBAR_STATE);
  const connectionOpenRef = useRef(client.status === "open");
  const pendingPersistenceRef = useRef<SidebarStatePayload | null>(null);
  const pendingSaveRequestIdRef = useRef<string | null>(null);
  const pendingSavePayloadRef = useRef<SidebarStatePayload | null>(null);
  const retryTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const persistenceInFlightRef = useRef(false);
  const flushPersistenceRef = useRef<() => void>(() => {});
  const [state, setState] = useState<SidebarStatePayload>(DEFAULT_SIDEBAR_STATE);
  const [loading, setLoading] = useState(true);
  const [saveState, setSaveState] = useState<"saved" | "pending" | "failed">("saved");
  tokenRef.current = token;
  stateRef.current = state;

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    (async () => {
      try {
        const loaded = normalizeSidebarState(await fetchSidebarState(tokenRef.current));
        if (cancelled || (loaded.home_revision ?? -1) < (stateRef.current.home_revision ?? -1)) return;
        stateRef.current = loaded;
        setState(loaded);
      } catch {
        if (cancelled || stateRef.current.home_revision !== undefined) return;
        stateRef.current = DEFAULT_SIDEBAR_STATE;
        setState(DEFAULT_SIDEBAR_STATE);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const mergeHome = useCallback((incoming: SidebarStatePayload) => {
    const current = stateRef.current;
    if (incoming.home_revision === undefined || incoming.home_revision <= (current.home_revision ?? -1)) return;
    const next = { ...current, home_revision: incoming.home_revision,
      home_session_key: incoming.home_session_key, home_model: incoming.home_model };
    stateRef.current = next;
    setState(next);
  }, []);

  const refreshHome = useCallback(async () => {
    if (stateRef.current.home_revision === undefined) return;
    mergeHome(await fetchSidebarState(tokenRef.current));
  }, [mergeHome]);

  useEffect(() => {
    const refresh = () => {
      if (document.visibilityState !== "hidden") void refreshHome().catch(() => {});
    };
    window.addEventListener("focus", refresh);
    window.addEventListener("nanobot-native-resume", refresh);
    document.addEventListener("visibilitychange", refresh);
    const off = client.onStatus(status => { if (status === "open") refresh(); });
    return () => {
      off();
      window.removeEventListener("focus", refresh);
      window.removeEventListener("nanobot-native-resume", refresh);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [client, refreshHome]);

  const flushPersistence = useCallback(() => {
    if (
      persistenceInFlightRef.current
      || !connectionOpenRef.current
      || pendingPersistenceRef.current === null
    ) return;

    const next = pendingPersistenceRef.current;
    pendingPersistenceRef.current = null;
    persistenceInFlightRef.current = true;
    setSaveState("pending");
    // Reuse the failed request ID only for a byte-identical retry. The owner
    // binds an ID to the first payload digest and refuses a different payload
    // with that ID, so a changed edit must use a fresh identity.
    const requestId =
      pendingSaveRequestIdRef.current !== null
      && pendingSavePayloadRef.current !== null
      && sameState(next, pendingSavePayloadRef.current)
        ? pendingSaveRequestIdRef.current
        : crypto.randomUUID();
    pendingSaveRequestIdRef.current = requestId;
    pendingSavePayloadRef.current = next;
    void client.setSidebarState(next, requestId)
      .then((saved) => {
        persistenceInFlightRef.current = false;
        pendingSaveRequestIdRef.current = null;
        pendingSavePayloadRef.current = null;
        if (pendingPersistenceRef.current === null) {
          const canonical = normalizeSidebarState(saved);
          const current = stateRef.current;
          if ((canonical.home_revision ?? -1) < (current.home_revision ?? -1)) {
            canonical.home_session_key = current.home_session_key;
            canonical.home_revision = current.home_revision;
            canonical.home_model = current.home_model;
          }
          stateRef.current = canonical;
          setState(canonical);
        }
        setSaveState(pendingPersistenceRef.current === null ? "saved" : "pending");
        flushPersistenceRef.current();
      })
      .catch(() => {
        persistenceInFlightRef.current = false;
        setSaveState("failed");
        if (pendingPersistenceRef.current === null) {
          // Keep the optimistic state visible and retry the same logical save
          // once. The stable request ID lets the owner replay a committed
          // effect instead of applying it twice.
          pendingPersistenceRef.current = next;
        }
        if (retryTimerRef.current === null) {
          retryTimerRef.current = setTimeout(() => {
            retryTimerRef.current = null;
            flushPersistenceRef.current();
          }, 1_500);
        }
      });
  }, [client]);
  flushPersistenceRef.current = flushPersistence;

  const persist = useCallback((next: SidebarStatePayload) => {
    pendingPersistenceRef.current = next;
    flushPersistence();
  }, [flushPersistence]);

  useEffect(() => client.onStatus((status) => {
    connectionOpenRef.current = status === "open";
    if (status === "open") flushPersistence();
  }), [client, flushPersistence]);

  useEffect(() => () => {
    if (retryTimerRef.current !== null) {
      clearTimeout(retryTimerRef.current);
      retryTimerRef.current = null;
    }
  }, []);

  useEffect(() => client.onSidebarStateUpdate((incoming) => {
    if ((incoming.home_revision ?? -1) < (stateRef.current.home_revision ?? -1)) return;
    mergeHome(incoming);
    if (
      persistenceInFlightRef.current
      || pendingPersistenceRef.current !== null
    ) return;
    const loaded = normalizeSidebarState(incoming);
    stateRef.current = loaded;
    setState(loaded);
  }), [client, mergeHome]);

  const update = useCallback(
    async (updater: (current: SidebarStatePayload) => SidebarStatePayload) => {
      const next = normalizeSidebarState(updater(stateRef.current));
      if (sameState(next, stateRef.current)) return;
      stateRef.current = next;
      setState(next);
      persist(next);
    },
    [persist],
  );

  const pruned = useMemo(() => {
    if (!sessionsLoaded || loading) return state;
    return pruneMissingSessions(state, sessions);
  }, [loading, sessions, sessionsLoaded, state]);

  useEffect(() => {
    if (!sessionsLoaded || loading || sameState(pruned, state)) return;
    void update(() => pruned);
  }, [loading, pruned, sessionsLoaded, state, update]);

  return { state, loading, saveState, update, refreshHome };
}
