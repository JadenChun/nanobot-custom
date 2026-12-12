import { useCallback, useEffect, useRef, useState } from "react";

import { usePageVisibility } from "@/hooks/usePageVisibility";
import {
  fetchWorkspaceChangeDiff,
  fetchWorkspaceChanges,
  type WorkspaceChangeDiff,
  type WorkspaceChangeScope,
  type WorkspaceChangesResult,
} from "@/lib/api";

/** Window focus bursts (alt-tab, devtools) must not hammer git. */
const MIN_FOCUS_REFETCH_MS = 1500;

export interface WorkspaceChangesState {
  data: WorkspaceChangesResult | null;
  loading: boolean;
  error: boolean;
  /** Bumps after every successful list read; cached diffs older than this are stale. */
  revision: number;
  refresh: () => void;
}

/**
 * The git change list of the session's workspace. Refreshes when the scope or base
 * changes, when `refreshKey` changes (a turn ended), on manual refresh and when the
 * window regains focus. The previous result stays visible while a refresh runs.
 */
export function useWorkspaceChanges({
  token,
  sessionKey,
  scope,
  base,
  enabled,
  refreshKey,
}: {
  token: string;
  sessionKey: string | null;
  scope: WorkspaceChangeScope;
  base: string | null;
  enabled: boolean;
  refreshKey?: string | number;
}): WorkspaceChangesState {
  const visible = usePageVisibility();
  const identity = `${sessionKey ?? ""}|${scope}|${scope === "branch" ? base ?? "" : ""}`;
  const [state, setState] = useState<{
    identity: string;
    data: WorkspaceChangesResult | null;
    error: boolean;
    revision: number;
  }>({ identity, data: null, error: false, revision: 0 });
  const [loading, setLoading] = useState(false);
  const inFlight = useRef<AbortController | null>(null);
  const lastFetchAt = useRef(0);
  const latest = useRef({ token, sessionKey, scope, base, identity });
  latest.current = { token, sessionKey, scope, base, identity };

  const load = useCallback(() => {
    const current = latest.current;
    if (!current.sessionKey) return;
    inFlight.current?.abort();
    const controller = new AbortController();
    inFlight.current = controller;
    lastFetchAt.current = Date.now();
    setLoading(true);
    fetchWorkspaceChanges(
      current.token,
      current.sessionKey,
      { scope: current.scope, base: current.base },
      controller.signal,
    ).then((data) => {
      if (inFlight.current !== controller) return;
      setState((previous) => ({
        identity: current.identity,
        data,
        error: false,
        revision: previous.revision + 1,
      }));
      setLoading(false);
    }, () => {
      if (inFlight.current !== controller || controller.signal.aborted) return;
      setState((previous) => ({
        identity: current.identity,
        data: previous.identity === current.identity ? previous.data : null,
        error: true,
        revision: previous.revision,
      }));
      setLoading(false);
    });
  }, []);

  useEffect(() => {
    if (!enabled || !visible || !sessionKey) return;
    load();
    return () => {
      inFlight.current?.abort();
      inFlight.current = null;
      setLoading(false);
    };
  }, [enabled, visible, sessionKey, identity, refreshKey, load]);

  useEffect(() => {
    if (!enabled || !visible || !sessionKey) return;
    const onFocus = () => {
      if (document.visibilityState === "hidden") return;
      if (Date.now() - lastFetchAt.current < MIN_FOCUS_REFETCH_MS) return;
      load();
    };
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [enabled, visible, sessionKey, load]);

  const sameIdentity = state.identity === identity;
  return {
    data: sameIdentity ? state.data : null,
    loading,
    error: sameIdentity && state.error,
    revision: state.revision,
    refresh: load,
  };
}

const EMPTY_DIFF_ENTRIES: ReadonlyMap<string, WorkspaceDiffEntry> = new Map();

export type WorkspaceDiffLoad = "loading" | "ready" | "error";

export interface WorkspaceDiffEntry {
  load: WorkspaceDiffLoad;
  /** Kept while a newer read is in flight so an open card does not flash empty. */
  result: WorkspaceChangeDiff | null;
  revision: number;
}

/**
 * Lazy per-file diffs of the active workspace scope. A card asks for its diff when it
 * comes near the viewport; a list refresh (`revision`) makes every cached diff stale.
 */
export function useWorkspaceFileDiffs({
  token,
  sessionKey,
  scope,
  base,
  revision,
}: {
  token: string;
  sessionKey: string | null;
  scope: WorkspaceChangeScope;
  base: string | null;
  revision: number;
}) {
  const identity = `${sessionKey ?? ""}|${scope}|${base ?? ""}`;
  const [entries, setEntries] = useState<{ identity: string; map: ReadonlyMap<string, WorkspaceDiffEntry> }>(
    () => ({ identity, map: new Map() }),
  );
  const controllers = useRef(new Map<string, AbortController>());
  const latest = useRef({ token, sessionKey, scope, base, identity, revision, entries });
  latest.current = { token, sessionKey, scope, base, identity, revision, entries };

  useEffect(() => {
    const active = controllers.current;
    return () => {
      for (const controller of active.values()) controller.abort();
      active.clear();
    };
  }, [identity]);

  const ensure = useCallback((path: string, force = false) => {
    const current = latest.current;
    if (!current.sessionKey) return;
    const existing = current.entries.identity === current.identity ? current.entries.map.get(path) : undefined;
    // An errored diff retries only on an explicit retry, never from a render loop.
    if (!force && existing && existing.revision === current.revision) return;
    controllers.current.get(path)?.abort();
    const controller = new AbortController();
    controllers.current.set(path, controller);
    const write = (entry: WorkspaceDiffEntry) => {
      setEntries((previous) => {
        const map = new Map(previous.identity === current.identity ? previous.map : []);
        map.set(path, entry);
        return { identity: current.identity, map };
      });
    };
    write({ load: "loading", result: existing?.result ?? null, revision: current.revision });
    fetchWorkspaceChangeDiff(
      current.token,
      current.sessionKey,
      { scope: current.scope, base: current.base, path },
      controller.signal,
    ).then((result) => {
      if (controllers.current.get(path) !== controller) return;
      write({ load: "ready", result, revision: current.revision });
    }, () => {
      if (controllers.current.get(path) !== controller || controller.signal.aborted) return;
      write({ load: "error", result: existing?.result ?? null, revision: current.revision });
    });
  }, []);

  return {
    entries: entries.identity === identity ? entries.map : EMPTY_DIFF_ENTRIES,
    ensure,
  };
}

