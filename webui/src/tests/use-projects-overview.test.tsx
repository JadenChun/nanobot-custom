import { act, renderHook } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useProjectsOverview } from "@/hooks/useProjectsOverview";
import type { KohakuClient } from "@/lib/kohaku-client";
import type {
  ProjectDetailResponse,
  ProjectsInvalidatedEvent,
  ProjectsOverviewResponse,
} from "@/lib/projects-types";
import type { ConnectionStatus } from "@/lib/types";
import { ClientProvider } from "@/providers/ClientProvider";

function makeOverview(
  overrides: Partial<ProjectsOverviewResponse> = {},
): ProjectsOverviewResponse {
  return {
    observed_at: "2026-12-13T10:00:00Z",
    freshness: {
      active_refresh_ms: 5_000,
      idle_refresh_ms: 30_000,
      active_stale_ms: 10_000,
      idle_stale_ms: 60_000,
    },
    has_active_runs: false,
    active_run_count: 0,
    needs_attention_count: 0,
    top_attention: null,
    projects: [
      {
        id: "proj_acme",
        name: "Acme",
        purpose: "Budget planning",
        workspace_refs: ["/workspaces/acme"],
        archived: false,
        revision: 1,
        summary: "Drafting introduction; awaiting budget choice.",
        counts: {
          open_outcomes: 1,
          accepted_outcomes: 0,
          cancelled_outcomes: 0,
          active_runs: 0,
          needs_attention: 0,
        },
        attention_items: [],
        outcomes: [],
        project_sessions: [],
      },
    ],
    next_cursor: null,
    total_projects: 1,
    ...overrides,
  };
}

function makeDetail(projectId = "proj_acme"): ProjectDetailResponse {
  return {
    observed_at: "2026-12-13T10:00:00Z",
    freshness: {
      active_refresh_ms: 5_000,
      idle_refresh_ms: 30_000,
      active_stale_ms: 10_000,
      idle_stale_ms: 60_000,
    },
    project: {
      ...makeOverview().projects[0]!,
      id: projectId,
    },
    historical_assignments: [],
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("useProjectsOverview", () => {
  let statusHandlers: Set<(status: ConnectionStatus) => void>;
  let invalidatedHandlers: Set<(event: ProjectsInvalidatedEvent) => void>;
  let mockStatus: ConnectionStatus;
  let visibilityDescriptor: PropertyDescriptor | undefined;

  const setVisibility = (state: DocumentVisibilityState) => {
    Object.defineProperty(document, "visibilityState", {
      configurable: true,
      value: state,
    });
    document.dispatchEvent(new Event("visibilitychange"));
  };

  function makeWrapper(token = "tok-1") {
    const client = {
      get status() {
        return mockStatus;
      },
      onStatus: (handler: (status: ConnectionStatus) => void) => {
        statusHandlers.add(handler);
        return () => statusHandlers.delete(handler);
      },
      onProjectsInvalidated: (handler: (event: ProjectsInvalidatedEvent) => void) => {
        invalidatedHandlers.add(handler);
        return () => invalidatedHandlers.delete(handler);
      },
    } as unknown as KohakuClient;

    return ({ children }: { children: ReactNode }) => (
      <ClientProvider client={client} token={token}>
        {children}
      </ClientProvider>
    );
  }

  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-12-13T10:00:00Z"));
    statusHandlers = new Set();
    invalidatedHandlers = new Set();
    mockStatus = "open";
    visibilityDescriptor = Object.getOwnPropertyDescriptor(document, "visibilityState");
    Object.defineProperty(document, "visibilityState", {
      configurable: true,
      value: "visible",
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    if (visibilityDescriptor) {
      Object.defineProperty(document, "visibilityState", visibilityDescriptor);
    } else {
      delete (document as Document & { visibilityState?: DocumentVisibilityState }).visibilityState;
    }
  });

  it("revalidates all-idle pages at idle_refresh_ms and marks stale at idle_stale_ms when refresh stops succeeding", async () => {
    let calls = 0;
    const fetchMock = vi.fn(async () => {
      calls += 1;
      if (calls === 1) return jsonResponse(makeOverview({ has_active_runs: false }));
      // Subsequent check hangs so the freshness deadline expires.
      return new Promise<Response>(() => {});
    });
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useProjectsOverview(), { wrapper: makeWrapper() });

    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(result.current.overview?.projects).toHaveLength(1);
    expect(result.current.isStale).toBe(false);

    // At 30s (idle_refresh_ms), the dropped invalidation is caught by periodic revalidation.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_000);
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(result.current.isStale).toBe(false);

    // At 60s (idle_stale_ms from the start of the last successful check), data becomes Stale.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_000);
    });
    expect(result.current.isStale).toBe(true);
    expect(result.current.staleReason).toBe("expired");
  });

  it("discards out-of-order superseded overview responses via monotonic sequence", async () => {
    let resolveFirst!: (res: Response) => void;
    let resolveSecond!: (res: Response) => void;
    let callCount = 0;

    const fetchMock = vi.fn(async () => {
      callCount += 1;
      if (callCount === 1) {
        return new Promise<Response>((resolve) => {
          resolveFirst = resolve;
        });
      }
      return new Promise<Response>((resolve) => {
        resolveSecond = resolve;
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useProjectsOverview(), { wrapper: makeWrapper() });

    // Trigger a forced second request while the first is still pending.
    let secondPromise!: Promise<void>;
    act(() => {
      secondPromise = result.current.refresh({ force: true });
    });

    expect(fetchMock).toHaveBeenCalledTimes(2);

    // Second request resolves first with newer data (revision 2).
    await act(async () => {
      resolveSecond(jsonResponse(makeOverview({
        active_run_count: 2,
        has_active_runs: true,
        projects: [{ ...makeOverview().projects[0]!, revision: 2, summary: "Fresh summary" }],
      })));
      await secondPromise;
    });

    expect(result.current.overview?.projects[0]?.summary).toBe("Fresh summary");
    expect(result.current.overview?.active_run_count).toBe(2);

    // First (older) request resolves late and MUST be discarded.
    await act(async () => {
      resolveFirst(jsonResponse(makeOverview({
        active_run_count: 0,
        has_active_runs: false,
        projects: [{ ...makeOverview().projects[0]!, revision: 1, summary: "Stale summary" }],
      })));
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(result.current.overview?.projects[0]?.summary).toBe("Fresh summary");
    expect(result.current.overview?.active_run_count).toBe(2);
  });

  it("schedules one immediate coalesced follow-up refresh when invalidated in flight", async () => {
    let resolveFirst!: (res: Response) => void;
    let callCount = 0;

    const fetchMock = vi.fn(async () => {
      callCount += 1;
      if (callCount === 1) {
        return new Promise<Response>((resolve) => {
          resolveFirst = resolve;
        });
      }
      return jsonResponse(makeOverview({ active_run_count: 1, has_active_runs: true }));
    });
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useProjectsOverview(), { wrapper: makeWrapper() });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Multiple invalidations arrive while request #1 is in flight -> coalesced into 1 follow-up.
    act(() => {
      for (const handler of invalidatedHandlers) {
        handler({ event: "projects_invalidated", reason: "run_state", project_ids: ["proj_acme"] });
        handler({ event: "projects_invalidated", reason: "direction", project_ids: ["proj_acme"] });
      }
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await act(async () => {
      resolveFirst(jsonResponse(makeOverview({ active_run_count: 0, has_active_runs: false })));
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(result.current.overview?.active_run_count).toBe(1);
  });

  it("pauses periodic polling while tab is hidden and refreshes immediately on visibility restore", async () => {
    const fetchMock = vi.fn(async () => jsonResponse(makeOverview({ has_active_runs: true })));
    vi.stubGlobal("fetch", fetchMock);

    renderHook(() => useProjectsOverview(), { wrapper: makeWrapper() });

    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    act(() => {
      setVisibility("hidden");
    });

    // Advance well past active_refresh_ms (5s) and idle_refresh_ms (30s): zero fetches while hidden.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(45_000);
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Visibility restore triggers immediate refresh.
    await act(async () => {
      setVisibility("visible");
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("immediately evicts cached overview and detail data on 401/403 revocation", async () => {
    let overviewCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.startsWith("/api/projects/overview")) {
        overviewCalls += 1;
        if (overviewCalls === 1) return jsonResponse(makeOverview());
        return jsonResponse({ error: "unauthorized" }, 403);
      }
      if (url.startsWith("/api/projects/proj_acme")) {
        return jsonResponse(makeDetail("proj_acme"));
      }
      return jsonResponse({}, 404);
    });
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useProjectsOverview(), { wrapper: makeWrapper() });

    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(result.current.overview?.projects).toHaveLength(1);

    await act(async () => {
      await result.current.loadProjectDetail("proj_acme");
    });
    expect(result.current.detailsByProjectId.proj_acme).toBeDefined();

    // Next refresh returns 403: overview AND detail must be immediately evicted.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_000);
    });

    expect(result.current.accessRevoked).toBe(true);
    expect(result.current.overview).toBeNull();
    expect(result.current.detailsByProjectId).toEqual({});
  });

  it("evicts cached detail when a subsequent filtered overview omits that project", async () => {
    let overviewCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.startsWith("/api/projects/overview")) {
        overviewCalls += 1;
        if (overviewCalls === 1) return jsonResponse(makeOverview());
        return jsonResponse(makeOverview({ projects: [], total_projects: 0 }));
      }
      if (url.startsWith("/api/projects/proj_acme")) {
        return jsonResponse(makeDetail("proj_acme"));
      }
      return jsonResponse({}, 404);
    });
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useProjectsOverview(), { wrapper: makeWrapper() });
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    await act(async () => {
      await result.current.loadProjectDetail("proj_acme");
    });
    expect(result.current.detailsByProjectId.proj_acme).toBeDefined();

    await act(async () => {
      await result.current.refresh();
    });
    expect(result.current.detailsByProjectId.proj_acme).toBeUndefined();
  });

  it("marks cached overview stale on 503 projects_unavailable and WS disconnect without evicting rows", async () => {
    let overviewCalls = 0;
    const fetchMock = vi.fn(async () => {
      overviewCalls += 1;
      if (overviewCalls === 1) return jsonResponse(makeOverview());
      return jsonResponse({ error: "projects_unavailable", detail: "sqlite locked" }, 503);
    });
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useProjectsOverview(), { wrapper: makeWrapper() });

    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(result.current.isStale).toBe(false);
    expect(result.current.overview?.projects[0]?.name).toBe("Acme");

    // WS disconnect marks stale while retaining rows.
    act(() => {
      mockStatus = "reconnecting";
      statusHandlers.forEach((h) => h("reconnecting"));
    });
    expect(result.current.isStale).toBe(true);
    expect(result.current.staleReason).toBe("disconnected");
    expect(result.current.overview?.projects[0]?.name).toBe("Acme");

    // Reconnect triggers refresh; 503 marks unavailable + stale while retaining cached rows.
    await act(async () => {
      mockStatus = "open";
      statusHandlers.forEach((h) => h("open"));
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(result.current.unavailable).toBe(true);
    expect(result.current.isStale).toBe(true);
    expect(result.current.staleReason).toBe("unavailable");
    expect(result.current.overview?.projects[0]?.name).toBe("Acme");
  });
  it("reads expanded project receipts on wake and reconnect without submitting mutations", async () => {
    const fetchMock = vi.fn(async (url: string) =>
      jsonResponse(String(url).includes("proj_acme") ? makeDetail() : makeOverview()));
    vi.stubGlobal("fetch", fetchMock);
    const { unmount } = renderHook(() => useProjectsOverview({ expandedIds: new Set(["proj_acme"]) }),
      { wrapper: makeWrapper() });
    const reads = () => fetchMock.mock.calls.filter(([url]) => String(url).includes("proj_acme")).length;
    await act(async () => {});
    expect(reads()).toBe(1);
    await act(async () => { window.dispatchEvent(new Event("nanobot-native-resume")); });
    expect(reads()).toBe(2);
    await act(async () => {
      statusHandlers.forEach(h => h("reconnecting"));
      statusHandlers.forEach(h => h("open"));
    });
    expect(reads()).toBe(3);
    unmount();
  });
});
