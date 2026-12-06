import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, fetchSessionArtifacts } from "@/lib/api";
import type { SessionArtifact, SessionArtifactKind } from "@/lib/types";

const PAGE_LIMIT = 50;
const EMPTY_ARTIFACTS: SessionArtifact[] = [];
const EMPTY_COUNTS: Record<SessionArtifactKind, number> = {
  plan: 0,
  document: 0,
  media: 0,
};

export interface SessionArtifactsState {
  artifacts: SessionArtifact[];
  total: number;
  counts: Record<SessionArtifactKind, number>;
  next: string | null;
  loading: boolean;
  loadingMore: boolean;
  loadFailed: boolean;
  refresh: () => void;
  loadMore: () => void;
}

export function useSessionArtifacts(
  active: boolean,
  token: string,
  sessionKey: string | null,
  refreshKey: string | number = 0,
): SessionArtifactsState {
  const [artifacts, setArtifacts] = useState<SessionArtifact[]>([]);
  const [loadedSessionKey, setLoadedSessionKey] = useState<string | null>(null);
  const [total, setTotal] = useState(0);
  const [counts, setCounts] = useState<Record<SessionArtifactKind, number>>(EMPTY_COUNTS);
  const [next, setNext] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [loadFailed, setLoadFailed] = useState(false);
  const generationRef = useRef(0);
  const sessionKeyRef = useRef<string | null>(sessionKey);
  const nextRef = useRef<string | null>(null);
  const loadingMoreRef = useRef(false);

  const loadInitial = useCallback(
    async (key: string, authToken: string) => {
      const gen = ++generationRef.current;
      sessionKeyRef.current = key;
      nextRef.current = null;
      loadingMoreRef.current = false;
      setLoading(true);
      setLoadingMore(false);
      setLoadFailed(false);
      try {
        const payload = await fetchSessionArtifacts(authToken, key, "", { limit: PAGE_LIMIT });
        if (generationRef.current !== gen || sessionKeyRef.current !== key) return;
        const nextCursor = payload.next ?? null;
        nextRef.current = nextCursor;
        setLoadedSessionKey(key);
        setArtifacts(payload.artifacts ?? []);
        setTotal(typeof payload.total === "number" ? payload.total : (payload.artifacts?.length ?? 0));
        setCounts({
          plan: payload.counts?.plan ?? 0,
          document: payload.counts?.document ?? 0,
          media: payload.counts?.media ?? 0,
        });
        setNext(nextCursor);
        setLoadFailed(false);
      } catch (err: unknown) {
        if (generationRef.current !== gen || sessionKeyRef.current !== key) return;
        // Treat 404 (older gateway or unmocked test harness) as an empty artifact list.
        if (err instanceof ApiError && err.status === 404) {
          setArtifacts([]);
          setTotal(0);
          setCounts(EMPTY_COUNTS);
          setNext(null);
          setLoadFailed(false);
        } else {
          setLoadFailed(true);
        }
      } finally {
        if (generationRef.current === gen && sessionKeyRef.current === key) {
          setLoading(false);
        }
      }
    },
    [],
  );

  // Reset immediately when switching sessions so the previous chat's artifacts never flash.
  useEffect(() => {
    generationRef.current += 1;
    sessionKeyRef.current = sessionKey;
    nextRef.current = null;
    loadingMoreRef.current = false;
    setLoadedSessionKey(null);
    setArtifacts([]);
    setTotal(0);
    setCounts(EMPTY_COUNTS);
    setNext(null);
    setLoading(false);
    setLoadingMore(false);
    setLoadFailed(false);
  }, [sessionKey]);

  useEffect(() => {
    if (!active || !sessionKey || !token) return;
    void loadInitial(sessionKey, token);
  }, [active, sessionKey, token, refreshKey, loadInitial]);

  const refresh = useCallback(() => {
    if (!sessionKey || !token) return;
    void loadInitial(sessionKey, token);
  }, [sessionKey, token, loadInitial]);

  const loadMore = useCallback(() => {
    if (!active || !sessionKey || !token) return;
    const cursor = nextRef.current;
    if (!cursor || loadingMoreRef.current) return;
    const gen = generationRef.current;
    const key = sessionKey;
    loadingMoreRef.current = true;
    setLoadingMore(true);
    void fetchSessionArtifacts(token, key, "", { limit: PAGE_LIMIT, cursor })
      .then((payload) => {
        if (generationRef.current !== gen || sessionKeyRef.current !== key) return;
        const nextCursor = payload.next ?? null;
        nextRef.current = nextCursor;
        setArtifacts((prev) => {
          const seen = new Set(prev.map((item) => item.id));
          const extra = (payload.artifacts ?? []).filter((item) => !seen.has(item.id));
          return extra.length ? [...prev, ...extra] : prev;
        });
        setTotal(typeof payload.total === "number" ? payload.total : 0);
        setCounts({
          plan: payload.counts?.plan ?? 0,
          document: payload.counts?.document ?? 0,
          media: payload.counts?.media ?? 0,
        });
        setNext(nextCursor);
      })
      .catch(() => {
        if (generationRef.current !== gen || sessionKeyRef.current !== key) return;
      })
      .finally(() => {
        if (generationRef.current === gen && sessionKeyRef.current === key) {
          loadingMoreRef.current = false;
          setLoadingMore(false);
        }
      });
  }, [active, sessionKey, token]);

  const readyForSession = loadedSessionKey === sessionKey;
  return {
    artifacts: readyForSession ? artifacts : EMPTY_ARTIFACTS,
    total: readyForSession ? total : 0,
    counts: readyForSession ? counts : EMPTY_COUNTS,
    next: readyForSession ? next : null,
    loading,
    loadingMore,
    loadFailed,
    refresh,
    loadMore,
  };
}
