import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { usePageVisibility } from "@/hooks/usePageVisibility";
import { fetchSessionProcesses, fetchSessionProcessOutput, isSessionProcess, terminateSessionProcess } from "@/lib/api";
import type { SessionProcess } from "@/lib/types";
import { useClient } from "@/providers/ClientProvider";

type StopStatus = "pending" | "failed";

export function useSessionProcesses(chatId: string | null, sessionKey: string | null) {
  const { client, getToken } = useClient();
  const visible = usePageVisibility();
  const owner = useMemo(() => ({ pendingStops: new Set<string>() }), [client, chatId, sessionKey]);
  const [snapshot, setSnapshot] = useState<{
    owner: typeof owner;
    processes: SessionProcess[];
    loadFailed: boolean;
  }>();
  const [stops, setStops] = useState<{
    owner: typeof owner;
    statuses: Map<string, StopStatus>;
  }>();
  const activeOwner = useRef<typeof owner | null>(null);
  const inFlight = useRef<{
    controller: AbortController;
    live: Map<string, SessionProcess>;
  }>();

  useEffect(() => {
    activeOwner.current = owner;
    return () => {
      activeOwner.current = null;
      inFlight.current?.controller.abort();
      inFlight.current = undefined;
    };
  }, [owner]);

  const upsert = useCallback((process: SessionProcess) => {
    if (activeOwner.current !== owner || !sessionKey || !isSessionProcess(process) || process.session_key !== sessionKey) return;
    inFlight.current?.live.set(process.process_id, process);
    setSnapshot((current) => {
      const rows = current?.owner === owner ? current.processes : [];
      const processes = rows.filter((row) => row.process_id !== process.process_id);
      processes.push(process);
      processes.sort((a, b) => b.started_at_ms - a.started_at_ms);
      return { owner, processes, loadFailed: current?.owner === owner && current.loadFailed };
    });
  }, [owner, sessionKey]);

  const reconcile = useCallback(async () => {
    if (activeOwner.current !== owner || !sessionKey || !chatId) return;
    inFlight.current?.controller.abort();
    const request = { controller: new AbortController(), live: new Map<string, SessionProcess>() };
    inFlight.current = request;
    try {
      const { processes } = await fetchSessionProcesses(getToken(), sessionKey, request.controller.signal);
      if (inFlight.current !== request) return;
      const rows = new Map(
        processes.filter((process) => process.session_key === sessionKey)
          .map((process) => [process.process_id, process]),
      );
      // A snapshot may have been taken before a live update received during this read.
      for (const [id, process] of request.live) rows.set(id, process);
      setSnapshot({
        owner,
        processes: [...rows.values()].sort((a, b) => b.started_at_ms - a.started_at_ms),
        loadFailed: false,
      });
    } catch {
      if (inFlight.current !== request) return;
      setSnapshot((current) => ({
        owner,
        processes: current?.owner === owner ? current.processes : [],
        loadFailed: true,
      }));
    } finally {
      if (inFlight.current === request) inFlight.current = undefined;
    }
  }, [chatId, getToken, owner, sessionKey]);

  useEffect(() => {
    if (!visible || !sessionKey || !chatId) return;
    void reconcile();
    const onFocus = () => {
      if (document.visibilityState !== "hidden") void reconcile();
    };
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [chatId, reconcile, sessionKey, visible]);

  const readOutput = useCallback((id: string, signal: AbortSignal, maxChars?: number) => {
    if (!sessionKey) return Promise.reject(new Error("Missing process session"));
    return fetchSessionProcessOutput(getToken(), sessionKey, id, signal, maxChars);
  }, [getToken, sessionKey]);

  const stop = useCallback(async (id: string) => {
    if (activeOwner.current !== owner || !chatId || !sessionKey || owner.pendingStops.has(id)) return;
    owner.pendingStops.add(id);
    const updateStatus = (status?: StopStatus) => {
      if (activeOwner.current !== owner) return;
      setStops((current) => {
        const statuses = new Map(current?.owner === owner ? current.statuses : []);
        if (status) statuses.set(id, status);
        else statuses.delete(id);
        return { owner, statuses };
      });
    };
    updateStatus("pending");
    try {
      const { process } = await terminateSessionProcess(client, chatId, id);
      if (process.session_key !== sessionKey) {
        throw new Error("Invalid process response");
      }
      upsert(process);
      updateStatus();
    } catch {
      updateStatus("failed");
    } finally {
      owner.pendingStops.delete(id);
    }
  }, [chatId, client, owner, sessionKey, upsert]);

  return {
    processes: snapshot?.owner === owner ? snapshot.processes : [],
    loadFailed: snapshot?.owner === owner && snapshot.loadFailed,
    reconcile,
    upsert,
    stop,
    stopStatus: stops?.owner === owner ? stops.statuses : undefined,
    readOutput,
  };
}
