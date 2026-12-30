import { useCallback, useEffect, useRef, useState } from "react";

import { usePageVisibility } from "@/hooks/usePageVisibility";
import {
  ApiError,
  fetchProjectDetail as apiFetchProjectDetail,
  fetchProjectsOverview as apiFetchProjectsOverview,
} from "@/lib/api";
import type {
  ProjectDetailResponse,
  ProjectOverviewPayload,
  ProjectsFreshnessPolicy,
  ProjectsInvalidatedEvent,
  ProjectsOverviewResponse,
} from "@/lib/projects-types";
import { useClient } from "@/providers/ClientProvider";

export const DEFAULT_PROJECTS_FRESHNESS: ProjectsFreshnessPolicy = {
  active_refresh_ms: 5_000,
  idle_refresh_ms: 30_000,
  active_stale_ms: 10_000,
  idle_stale_ms: 60_000,
};

export type ProjectsStaleReason = "expired" | "disconnected" | "unavailable";

type ProjectsPolling = "timed" | "invalidation";

export interface UseProjectsOverviewOptions {
  expandedIds?: ReadonlySet<string>;
  enabled?: boolean;
  includeArchived?: boolean;
  limit?: number;
  // A selector can choose the mode from the latest overview without duplicating its state.
  polling?: ProjectsPolling | ((overview: ProjectsOverviewResponse | null) => ProjectsPolling);
}

export interface UseProjectsOverviewResult {
  overview: ProjectsOverviewResponse | null;
  loading: boolean;
  refreshing: boolean;
  isStale: boolean;
  staleReason: ProjectsStaleReason | null;
  unavailable: boolean;
  accessRevoked: boolean;
  error: string | null;
  lastUpdatedAt: number | null;
  refresh: (options?: { force?: boolean }) => Promise<void>;
  detailsByProjectId: Record<string, ProjectDetailResponse>;
  detailFetchedAtByProjectId: Record<string, number>;
  detailLoadingId: string | null;
  detailLoadingByProjectId: Record<string, boolean>;
  detailErrorsByProjectId: Record<string, string>;
  loadProjectDetail: (
    projectId: string,
    options?: { includeHistory?: boolean; force?: boolean },
  ) => Promise<ProjectDetailResponse | null>;
}

function normalizeFreshnessPolicy(
  policy: Partial<ProjectsFreshnessPolicy> | null | undefined,
): ProjectsFreshnessPolicy {
  const positiveMs = (value: unknown, fallback: number): number => (
    typeof value === "number" && Number.isFinite(value) && value > 0
      ? Math.floor(value)
      : fallback
  );
  return {
    active_refresh_ms: positiveMs(policy?.active_refresh_ms, DEFAULT_PROJECTS_FRESHNESS.active_refresh_ms),
    idle_refresh_ms: positiveMs(policy?.idle_refresh_ms, DEFAULT_PROJECTS_FRESHNESS.idle_refresh_ms),
    active_stale_ms: positiveMs(policy?.active_stale_ms, DEFAULT_PROJECTS_FRESHNESS.active_stale_ms),
    idle_stale_ms: positiveMs(policy?.idle_stale_ms, DEFAULT_PROJECTS_FRESHNESS.idle_stale_ms),
  };
}

export function isProjectDetailStale(
  detail: ProjectDetailResponse,
  fetchedAt: number | undefined,
  project: ProjectOverviewPayload,
  now = Date.now(),
): boolean {
  if (fetchedAt === undefined) return false;
  const freshness = normalizeFreshnessPolicy(detail.freshness);
  const staleMs = project.counts.active_runs > 0
    ? freshness.active_stale_ms
    : freshness.idle_stale_ms;
  return now - fetchedAt >= staleMs;
}

function projectSignature(project: ProjectOverviewPayload): string {
  return JSON.stringify(project, (_key, value: unknown) => (
    value !== null && typeof value === "object" && !Array.isArray(value)
      ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)))
      : value
  ));
}

function isAuthRevocationError(error: unknown): boolean {
  if (error instanceof ApiError) {
    return error.status === 401 || error.status === 403;
  }
  if (error instanceof Error) {
    return error.message.startsWith("owner_required:");
  }
  return false;
}

function isUnavailableError(error: unknown): boolean {
  return error instanceof ApiError && error.status === 503;
}

function isRouteAbsentError(error: unknown): boolean {
  return error instanceof ApiError && error.status === 404;
}

function errorMessageOf(error: unknown): string {
  if (error instanceof ApiError) return error.message || `HTTP ${error.status}`;
  if (error instanceof Error) return error.message;
  return String(error);
}

function hasAnyActiveRun(overview: ProjectsOverviewResponse | null): boolean {
  if (!overview) return false;
  return overview.has_active_runs || overview.active_run_count > 0
    || Boolean(overview.work_proposals?.some(p => p.sending));
}

function isDisconnectedStatus(status: string, wsWasOpen: boolean): boolean {
  if (status === "closed" || status === "error") return true;
  return wsWasOpen && status === "reconnecting";
}

export function useProjectsOverview(
  options: UseProjectsOverviewOptions = {},
): UseProjectsOverviewResult {
  const { enabled = true, includeArchived = false, limit, polling = "timed" } = options;
  const { client, getToken, token } = useClient();
  const pageVisible = usePageVisibility();

  const [overview, setOverview] = useState<ProjectsOverviewResponse | null>(null);
  const pollingMode = typeof polling === "function" ? polling(overview) : polling;
  const pollingRef = useRef(pollingMode);
  pollingRef.current = pollingMode;
  const [loading, setLoading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [isStale, setIsStale] = useState(false);
  const [staleReason, setStaleReason] = useState<ProjectsStaleReason | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const [accessRevoked, setAccessRevoked] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastUpdatedAt, setLastUpdatedAt] = useState<number | null>(null);
  const [detailsByProjectId, setDetailsByProjectId] = useState<Record<string, ProjectDetailResponse>>({});
  const [detailFetchedAtByProjectId, setDetailFetchedAtByProjectId] = useState<Record<string, number>>({});
  const [detailLoadingByProjectId, setDetailLoadingByProjectId] = useState<Record<string, boolean>>({});
  const detailLoadingId = Object.keys(detailLoadingByProjectId).at(-1) ?? null;
  const detailsRef = useRef<Record<string, ProjectDetailResponse>>({});
  const detailFetchedAtRef = useRef<Record<string, number>>({});
  const detailInFlightSeqByIdRef = useRef<Record<string, number>>({});
  const detailRouteAbsentIdsRef = useRef(new Set<string>());
  const [detailErrorsByProjectId, setDetailErrorsByProjectId] = useState<Record<string, string>>({});

  const mountedRef = useRef(true);
  const enabledRef = useRef(enabled);
  const visibleRef = useRef(pageVisible);
  const includeArchivedRef = useRef(includeArchived);
  const limitRef = useRef(limit);
  enabledRef.current = enabled;
  visibleRef.current = pageVisible;
  includeArchivedRef.current = includeArchived;
  limitRef.current = limit;

  const overviewRef = useRef<ProjectsOverviewResponse | null>(null);
  overviewRef.current = overview;

  const requestSeqRef = useRef(0);
  const detailSeqByIdRef = useRef<Record<string, number>>({});
  const inFlightSeqRef = useRef<number | null>(null);
  const inFlightPromiseRef = useRef<Promise<void> | null>(null);
  const pendingFollowUpRef = useRef(false);
  const lastSuccessStartedAtRef = useRef<number | null>(null);
  const wsWasOpenRef = useRef(client.status === "open");
  const wsNeedsReconnectRefreshRef = useRef(
    client.status === "closed" || client.status === "error" || client.status === "reconnecting",
  );
  const accessRevokedRef = useRef(false);
  const routeAbsentRef = useRef(false);

  const refreshTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const staleTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const clearTimers = useCallback(() => {
    if (refreshTimerRef.current !== null) {
      clearTimeout(refreshTimerRef.current);
      refreshTimerRef.current = null;
    }
    if (staleTimerRef.current !== null) {
      clearTimeout(staleTimerRef.current);
      staleTimerRef.current = null;
    }
  }, []);

  const evictDetails = useCallback((projectIds?: ReadonlySet<string>) => {
    const keep = (id: string) => projectIds !== undefined && !projectIds.has(id);
    // Invalidate pending reads too, so access changes cannot repopulate evicted data.
    for (const id of Object.keys(detailSeqByIdRef.current)) {
      if (!keep(id)) {
        detailSeqByIdRef.current[id] += 1;
        delete detailInFlightSeqByIdRef.current[id];
        detailRouteAbsentIdsRef.current.delete(id);
      }
    }
    detailsRef.current = Object.fromEntries(Object.entries(detailsRef.current).filter(([id]) => keep(id)));
    detailFetchedAtRef.current = Object.fromEntries(Object.entries(detailFetchedAtRef.current).filter(([id]) => keep(id)));
    setDetailsByProjectId(detailsRef.current);
    setDetailFetchedAtByProjectId(detailFetchedAtRef.current);
    setDetailErrorsByProjectId(current => Object.fromEntries(Object.entries(current).filter(([id]) => keep(id))));
    setDetailLoadingByProjectId(current => Object.fromEntries(Object.entries(current).filter(([id]) => keep(id))));
  }, []);

  const evictAllCached = useCallback((revokedMessage?: string) => {
    clearTimers();
    pendingFollowUpRef.current = false;
    requestSeqRef.current += 1;
    inFlightSeqRef.current = null;
    inFlightPromiseRef.current = null;
    lastSuccessStartedAtRef.current = null;
    overviewRef.current = null;
    accessRevokedRef.current = true;
    setOverview(null);
    evictDetails();
    setLastUpdatedAt(null);
    setIsStale(false);
    setStaleReason(null);
    setUnavailable(false);
    setAccessRevoked(true);
    setLoading(false);
    setRefreshing(false);
    if (revokedMessage) setError(revokedMessage);
  }, [clearTimers, evictDetails]);

  const refreshDetailsAfterOverviewRef = useRef<(
    data: ProjectsOverviewResponse, previous: ProjectsOverviewResponse | null,
  ) => void>(() => {});
  const scheduleDeadlinesRef = useRef<
    (data: ProjectsOverviewResponse | null, options?: { afterFailure?: boolean }) => void
  >(() => {});
  const runOverviewFetchRef = useRef<(opts?: { force?: boolean }) => Promise<void>>(async () => {});

  const scheduleDeadlines = useCallback((
    data: ProjectsOverviewResponse | null,
    scheduleOptions: { afterFailure?: boolean } = {},
  ) => {
    clearTimers();
    if (!mountedRef.current || !enabledRef.current || !visibleRef.current) return;
    if (accessRevokedRef.current || routeAbsentRef.current) return;
    if (pollingRef.current === "invalidation") return;

    const freshness = normalizeFreshnessPolicy(data?.freshness);
    const active = hasAnyActiveRun(data);
    const refreshIntervalMs = active ? freshness.active_refresh_ms : freshness.idle_refresh_ms;
    const staleDeadlineMs = active ? freshness.active_stale_ms : freshness.idle_stale_ms;
    const lastStart = lastSuccessStartedAtRef.current;

    if (lastStart !== null) {
      const elapsed = Math.max(0, Date.now() - lastStart);
      const untilStale = staleDeadlineMs - elapsed;
      if (untilStale <= 0) {
        setIsStale(true);
        setStaleReason((current) => current ?? "expired");
      } else {
        staleTimerRef.current = setTimeout(() => {
          staleTimerRef.current = null;
          if (!mountedRef.current || !enabledRef.current || !visibleRef.current || pollingRef.current !== "timed") return;
          setIsStale(true);
          setStaleReason((current) => current ?? "expired");
        }, untilStale);
      }

      const untilRefresh = scheduleOptions.afterFailure
        ? refreshIntervalMs
        : Math.max(0, refreshIntervalMs - elapsed);
      refreshTimerRef.current = setTimeout(() => {
        refreshTimerRef.current = null;
        if (!mountedRef.current || !enabledRef.current || !visibleRef.current || pollingRef.current !== "timed") return;
        void runOverviewFetchRef.current();
      }, untilRefresh);
      return;
    }

    if (data === null || scheduleOptions.afterFailure) {
      refreshTimerRef.current = setTimeout(() => {
        refreshTimerRef.current = null;
        if (!mountedRef.current || !enabledRef.current || !visibleRef.current || pollingRef.current !== "timed") return;
        void runOverviewFetchRef.current();
      }, refreshIntervalMs);
    }
  }, [clearTimers]);
  scheduleDeadlinesRef.current = scheduleDeadlines;

  const runOverviewFetch = useCallback(async (fetchOptions: { force?: boolean } = {}): Promise<void> => {
    if (!mountedRef.current || !enabledRef.current) return;
    const force = fetchOptions.force === true;

    if (!force && inFlightSeqRef.current !== null && inFlightPromiseRef.current) {
      pendingFollowUpRef.current = true;
      return inFlightPromiseRef.current;
    }

    const seq = ++requestSeqRef.current;
    inFlightSeqRef.current = seq;
    pendingFollowUpRef.current = false;
    const startedAt = Date.now();

    if (overviewRef.current === null) {
      setLoading(true);
    } else {
      setRefreshing(true);
    }

    const promise = (async () => {
      try {
        const readOverview = typeof client.fetchProjectsOverview === "function"
          ? (tok: string, opts: { includeArchived?: boolean; limit?: number }) =>
              client.fetchProjectsOverview(tok, opts)
          : apiFetchProjectsOverview;
        const data = await readOverview(getToken(), {
          includeArchived: includeArchivedRef.current,
          ...(typeof limitRef.current === "number" ? { limit: limitRef.current } : {}),
        });

        if (!mountedRef.current || seq !== requestSeqRef.current) {
          return;
        }

        accessRevokedRef.current = false;
        routeAbsentRef.current = false;
        lastSuccessStartedAtRef.current = startedAt;
        const previousOverview = overviewRef.current;
        overviewRef.current = data;

        const authorizedIds = new Set(data.projects.map((project) => project.id));
        const removedIds = new Set(
          Object.keys(detailSeqByIdRef.current).filter(id => !authorizedIds.has(id)),
        );
        if (removedIds.size > 0) evictDetails(removedIds);

        setOverview(data);
        setLastUpdatedAt(startedAt);
        setAccessRevoked(false);
        setUnavailable(false);
        setError(null);

        const freshness = normalizeFreshnessPolicy(data.freshness);
        const staleMs = hasAnyActiveRun(data)
          ? freshness.active_stale_ms
          : freshness.idle_stale_ms;
        const elapsed = Math.max(0, Date.now() - startedAt);
        if (isDisconnectedStatus(client.status, wsWasOpenRef.current)) {
          setIsStale(true);
          setStaleReason("disconnected");
        } else if (pollingRef.current === "timed" && elapsed >= staleMs) {
          setIsStale(true);
          setStaleReason("expired");
        } else {
          setIsStale(false);
          setStaleReason(null);
        }
        scheduleDeadlinesRef.current(data);
        refreshDetailsAfterOverviewRef.current(data, previousOverview);
      } catch (err) {
        if (!mountedRef.current || seq !== requestSeqRef.current) {
          return;
        }
        if (isAuthRevocationError(err)) {
          evictAllCached(errorMessageOf(err));
          return;
        }
        if (isUnavailableError(err)) {
          setUnavailable(true);
          setIsStale(true);
          setStaleReason("unavailable");
          setError(errorMessageOf(err));
          scheduleDeadlinesRef.current(overviewRef.current, { afterFailure: true });
          return;
        }
        if (isRouteAbsentError(err)) {
          routeAbsentRef.current = true;
          setError(errorMessageOf(err));
          clearTimers();
          return;
        }
        setError(errorMessageOf(err));
        if (pollingRef.current === "timed" && overviewRef.current !== null) {
          const lastStart = lastSuccessStartedAtRef.current;
          const freshness = normalizeFreshnessPolicy(overviewRef.current.freshness);
          const staleMs = hasAnyActiveRun(overviewRef.current)
            ? freshness.active_stale_ms
            : freshness.idle_stale_ms;
          if (lastStart === null || Date.now() - lastStart >= staleMs) {
            setIsStale(true);
            setStaleReason("expired");
          }
        }
        scheduleDeadlinesRef.current(overviewRef.current, { afterFailure: true });
      } finally {
        if (inFlightSeqRef.current === seq) {
          inFlightSeqRef.current = null;
          inFlightPromiseRef.current = null;
        }
        if (mountedRef.current && seq === requestSeqRef.current) {
          setLoading(false);
          setRefreshing(false);
        }
        if (
          mountedRef.current
          && seq === requestSeqRef.current
          && pendingFollowUpRef.current
          && enabledRef.current
          && visibleRef.current
          && !accessRevokedRef.current
        ) {
          pendingFollowUpRef.current = false;
          void runOverviewFetchRef.current();
        }
      }
    })();

    if (inFlightSeqRef.current === seq) {
      inFlightPromiseRef.current = promise;
    }
    return promise;
  }, [clearTimers, client, evictAllCached, evictDetails, getToken]);
  runOverviewFetchRef.current = runOverviewFetch;

  const refresh = useCallback(async (opts?: { force?: boolean }): Promise<void> => {
    routeAbsentRef.current = false;
    if (opts?.force) {
      accessRevokedRef.current = false;
    }
    await runOverviewFetchRef.current(opts);
  }, []);

  const loadProjectDetail = useCallback(async (
    projectId: string,
    detailOptions: { includeHistory?: boolean; force?: boolean } = {},
  ): Promise<ProjectDetailResponse | null> => {
    const seq = (detailSeqByIdRef.current[projectId] ?? 0) + 1;
    detailSeqByIdRef.current[projectId] = seq;
    detailInFlightSeqByIdRef.current[projectId] = seq;
    detailRouteAbsentIdsRef.current.delete(projectId);
    const startedAt = Date.now();
    setDetailLoadingByProjectId(current => ({ ...current, [projectId]: true }));
    try {
      const readDetail = typeof client.fetchProjectDetail === "function"
        ? (tok: string, id: string, opts: { includeHistory?: boolean }) =>
            client.fetchProjectDetail(tok, id, opts)
        : apiFetchProjectDetail;
      const detail = await readDetail(getToken(), projectId, {
        includeHistory: detailOptions.includeHistory ?? true,
      });
      if (!mountedRef.current || seq !== detailSeqByIdRef.current[projectId]) {
        return null;
      }
      detailsRef.current = { ...detailsRef.current, [projectId]: detail };
      detailFetchedAtRef.current = { ...detailFetchedAtRef.current, [projectId]: startedAt };
      setDetailsByProjectId(detailsRef.current);
      setDetailFetchedAtByProjectId(detailFetchedAtRef.current);
      setDetailErrorsByProjectId((current) => {
        if (!(projectId in current)) return current;
        const next = { ...current };
        delete next[projectId];
        return next;
      });
      return detail;
    } catch (err) {
      if (!mountedRef.current || seq !== detailSeqByIdRef.current[projectId]) {
        return null;
      }
      if (isAuthRevocationError(err)) {
        evictAllCached(errorMessageOf(err));
        return null;
      }
      if (isRouteAbsentError(err)) {
        evictDetails(new Set([projectId]));
        detailRouteAbsentIdsRef.current.add(projectId);
        void runOverviewFetchRef.current();
      } else if (isUnavailableError(err)) {
        setUnavailable(true);
        setIsStale(true);
        setStaleReason("unavailable");
      }
      setDetailErrorsByProjectId((current) => ({
        ...current,
        [projectId]: errorMessageOf(err),
      }));
      return null;
    } finally {
      if (detailInFlightSeqByIdRef.current[projectId] === seq) {
        delete detailInFlightSeqByIdRef.current[projectId];
      }
      if (mountedRef.current && seq === detailSeqByIdRef.current[projectId]) {
        setDetailLoadingByProjectId(current => {
          const next = { ...current };
          delete next[projectId];
          return next;
        });
      }
    }
  }, [client, evictAllCached, evictDetails, getToken]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      clearTimers();
    };
  }, [clearTimers]);

  // Re-read receipts after wake, disconnect or another device's mutation.
  // Only fetch expanded projects, never replay a confirmation.
  const refreshExpanded = useRef<() => void>(() => {});
  refreshExpanded.current = () => {
    options.expandedIds?.forEach(id => {
      if (detailInFlightSeqByIdRef.current[id] === undefined) {
        void loadProjectDetail(id, { force: true });
      }
    });
  };
  refreshDetailsAfterOverviewRef.current = (data, previous) => {
    const previousById = new Map(previous?.projects.map(project => [project.id, project]));
    for (const project of data.projects) {
      if (!options.expandedIds?.has(project.id)) continue;
      if (detailInFlightSeqByIdRef.current[project.id] !== undefined) continue;
      // A missing detail route already requests an overview reconciliation; do not loop.
      if (detailRouteAbsentIdsRef.current.has(project.id)) continue;
      const detail = detailsRef.current[project.id];
      const previousProject = previousById.get(project.id);
      const changed = previousProject !== undefined
        && projectSignature(previousProject) !== projectSignature(project);
      if (!detail || changed || isProjectDetailStale(
        detail, detailFetchedAtRef.current[project.id], project,
      )) {
        void loadProjectDetail(project.id, { force: true });
      }
    }
  };

  // Trigger refresh on mount, enabled change, visibility restore, token/access change, or filter change.
  useEffect(() => {
    if (!enabled) {
      clearTimers();
      return;
    }
    if (!pageVisible) {
      clearTimers();
      return;
    }
    accessRevokedRef.current = false;
    routeAbsentRef.current = false;
    if (pollingRef.current === "timed" && lastSuccessStartedAtRef.current !== null && overviewRef.current !== null) {
      const freshness = normalizeFreshnessPolicy(overviewRef.current.freshness);
      const staleMs = hasAnyActiveRun(overviewRef.current)
        ? freshness.active_stale_ms
        : freshness.idle_stale_ms;
      if (Date.now() - lastSuccessStartedAtRef.current >= staleMs) {
        setIsStale(true);
        setStaleReason((current) => current ?? "expired");
      }
    }
    refreshExpanded.current();
    void runOverviewFetchRef.current({ force: true });
  }, [clearTimers, enabled, includeArchived, limit, pageVisible, token]);

  // Switching modes only reschedules reads; it does not trigger another initial fetch.
  useEffect(() => {
    scheduleDeadlinesRef.current(overviewRef.current);
  }, [pollingMode]);

  useEffect(() => {
    if (pollingMode === "invalidation" && staleReason === "expired") {
      setIsStale(false);
      setStaleReason(null);
    }
  }, [pollingMode, staleReason]);

  // Listen for Desktop focus, pageshow, Mobile wake / gateway-ready, and question changes.
  useEffect(() => {
    if (!enabled) return;
    const triggerIfVisible = () => {
      if (!enabledRef.current || !visibleRef.current) return;
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      refreshExpanded.current();
      void runOverviewFetchRef.current();
    };
    window.addEventListener("focus", triggerIfVisible);
    window.addEventListener("pageshow", triggerIfVisible);
    window.addEventListener("online", triggerIfVisible);
    window.addEventListener("nanobot-native-resume", triggerIfVisible);
    window.addEventListener("nanobot:desktop-gateway-ready", triggerIfVisible);
    window.addEventListener("questions-invalidated", triggerIfVisible);
    return () => {
      window.removeEventListener("focus", triggerIfVisible);
      window.removeEventListener("pageshow", triggerIfVisible);
      window.removeEventListener("online", triggerIfVisible);
      window.removeEventListener("nanobot-native-resume", triggerIfVisible);
      window.removeEventListener("nanobot:desktop-gateway-ready", triggerIfVisible);
      window.removeEventListener("questions-invalidated", triggerIfVisible);
    };
  }, [enabled]);

  // Reconcile WebSocket connection status: mark stale on disconnect, refresh on reconnect.
  useEffect(() => {
    if (!enabled) return;
    const handleStatus = (status: string) => {
      if (status === "open") {
        const shouldRefresh = wsNeedsReconnectRefreshRef.current;
        wsWasOpenRef.current = true;
        wsNeedsReconnectRefreshRef.current = false;
        if (shouldRefresh && visibleRef.current && enabledRef.current) {
          refreshExpanded.current();
          void runOverviewFetchRef.current();
        }
        return;
      }
      if (isDisconnectedStatus(status, wsWasOpenRef.current)) {
        wsNeedsReconnectRefreshRef.current = true;
        if (overviewRef.current !== null) {
          setIsStale(true);
          setStaleReason("disconnected");
        }
      } else if (status === "reconnecting") {
        wsNeedsReconnectRefreshRef.current = true;
      }
    };
    handleStatus(client.status);
    return client.onStatus(handleStatus);
  }, [client, enabled]);

  // Listen for content-free `projects_invalidated` WS events.
  useEffect(() => {
    if (!enabled || typeof client.onProjectsInvalidated !== "function") return;
    return client.onProjectsInvalidated((event: ProjectsInvalidatedEvent) => {
      if (event.reason === "access") {
        const targetIds = event.project_ids;
        if (targetIds === null) {
          evictDetails();
        } else if (targetIds.length > 0) {
          evictDetails(new Set(targetIds));
        }
      }
      if (!enabledRef.current || !visibleRef.current) return;
      if (event.reason !== "access") refreshExpanded.current();
      void runOverviewFetchRef.current();
    });
  }, [client, enabled, evictDetails]);

  return {
    overview,
    loading,
    refreshing,
    isStale,
    staleReason,
    unavailable,
    accessRevoked,
    error,
    lastUpdatedAt,
    refresh,
    detailsByProjectId,
    detailFetchedAtByProjectId,
    detailLoadingId,
    detailLoadingByProjectId,
    detailErrorsByProjectId,
    loadProjectDetail,
  };
}
