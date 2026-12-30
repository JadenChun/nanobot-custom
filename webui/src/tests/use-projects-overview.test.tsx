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
          active_runs: 0,
          needs_attention: 0,
        },
        attention_items: [],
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

  it.each([false, true])("does not poll or expire an invalidation-only overview (active: %s)", async active => {
    const fetchMock = vi.fn(async () => jsonResponse(makeOverview({ has_active_runs: active })));
    vi.stubGlobal("fetch", fetchMock);
    const { result } = renderHook(() => useProjectsOverview({ polling: "invalidation" }), {
      wrapper: makeWrapper(),
    });
    await act(async () => {});
    expect(fetchMock).toHaveBeenCalledTimes(1);
    await act(async () => { await vi.advanceTimersByTimeAsync(180_000); });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(result.current.isStale).toBe(false);
    expect(result.current.staleReason).toBeNull();

    await act(async () => {
      invalidatedHandlers.forEach(handler => handler({
        event: "projects_invalidated", reason: "assignment", project_ids: ["proj_acme"],
      }));
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    await act(async () => { await vi.advanceTimersByTimeAsync(180_000); });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(result.current.isStale).toBe(false);
  });

  it.each(["focus", "pageshow", "online", "nanobot-native-resume", "nanobot:desktop-gateway-ready"])(
    "reconciles invalidation-only data on %s and visibility restore", async event => {
      const fetchMock = vi.fn(async () => jsonResponse(makeOverview()));
      vi.stubGlobal("fetch", fetchMock);
      renderHook(() => useProjectsOverview({ polling: "invalidation" }), { wrapper: makeWrapper() });
      await act(async () => {});
      await act(async () => { window.dispatchEvent(new Event(event)); });
      expect(fetchMock).toHaveBeenCalledTimes(2);
      act(() => { setVisibility("hidden"); });
      await act(async () => {
        window.dispatchEvent(new Event(event));
        invalidatedHandlers.forEach(handler => handler({
          event: "projects_invalidated", reason: "run_state", project_ids: null,
        }));
        await vi.advanceTimersByTimeAsync(120_000);
      });
      expect(fetchMock).toHaveBeenCalledTimes(2);
      await act(async () => { setVisibility("visible"); });
      expect(fetchMock).toHaveBeenCalledTimes(3);
    },
  );

  it("refreshes a visible overview when the open questions change", async () => {
    const fetchMock = vi.fn(async () => jsonResponse(makeOverview()));
    vi.stubGlobal("fetch", fetchMock);
    renderHook(() => useProjectsOverview({ polling: "invalidation" }), { wrapper: makeWrapper() });
    await act(async () => {});
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await act(async () => { window.dispatchEvent(new Event("questions-invalidated")); });
    expect(fetchMock).toHaveBeenCalledTimes(2);

    await act(async () => { setVisibility("hidden"); });
    await act(async () => { window.dispatchEvent(new Event("questions-invalidated")); });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("keeps disconnect and unavailable signals in invalidation mode without timer retries", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(jsonResponse(makeOverview()))
      .mockResolvedValueOnce(jsonResponse({ error: "projects_unavailable" }, 503))
      .mockResolvedValue(jsonResponse(makeOverview()));
    vi.stubGlobal("fetch", fetchMock);
    const { result } = renderHook(() => useProjectsOverview({ polling: "invalidation" }), {
      wrapper: makeWrapper(),
    });
    await act(async () => {});
    act(() => {
      mockStatus = "reconnecting";
      statusHandlers.forEach(handler => handler("reconnecting"));
    });
    expect(result.current.staleReason).toBe("disconnected");
    await act(async () => {
      mockStatus = "open";
      statusHandlers.forEach(handler => handler("open"));
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(result.current.staleReason).toBe("unavailable");
    await act(async () => { await vi.advanceTimersByTimeAsync(180_000); });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    await act(async () => { window.dispatchEvent(new Event("focus")); });
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(result.current.isStale).toBe(false);
  });

  it("starts and stops timed polling when the latest overview changes the selected mode", async () => {
    let linked = false;
    const fetchMock = vi.fn(async () => jsonResponse(makeOverview({
      has_active_runs: true, total_projects: linked ? 1 : 0,
    })));
    vi.stubGlobal("fetch", fetchMock);
    const { result } = renderHook(() => useProjectsOverview({
      polling: overview => overview?.total_projects === 1 ? "timed" : "invalidation",
    }), { wrapper: makeWrapper() });
    await act(async () => {});
    await act(async () => { await vi.advanceTimersByTimeAsync(90_000); });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    linked = true;
    await act(async () => { await result.current.refresh(); });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    await act(async () => { await vi.advanceTimersByTimeAsync(5_000); });
    expect(fetchMock).toHaveBeenCalledTimes(3);
    linked = false;
    await act(async () => { await result.current.refresh(); });
    expect(fetchMock).toHaveBeenCalledTimes(4);
    await act(async () => { await vi.advanceTimersByTimeAsync(90_000); });
    expect(fetchMock).toHaveBeenCalledTimes(4);
    expect(result.current.isStale).toBe(false);
  });

  it("clears only expiry staleness when switching away from timed polling", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(jsonResponse(makeOverview({ has_active_runs: true })))
      .mockImplementation(() => new Promise<Response>(() => {}));
    vi.stubGlobal("fetch", fetchMock);
    const { result, rerender } = renderHook(({ polling }: { polling: "timed" | "invalidation" }) => (
      useProjectsOverview({ polling })
    ), { initialProps: { polling: "timed" }, wrapper: makeWrapper() });
    await act(async () => {});
    await act(async () => { await vi.advanceTimersByTimeAsync(10_000); });
    expect(result.current.staleReason).toBe("expired");
    rerender({ polling: "invalidation" });
    expect(result.current.isStale).toBe(false);
    expect(result.current.staleReason).toBeNull();
    await act(async () => { await vi.advanceTimersByTimeAsync(90_000); });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(result.current.isStale).toBe(false);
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
    expect(result.current.detailFetchedAtByProjectId).toEqual({});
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
    expect(result.current.detailFetchedAtByProjectId.proj_acme).toBeUndefined();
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

  it("reloads expanded details on timed project changes, but skips unchanged fresh payloads", async () => {
    let overview = makeOverview({ has_active_runs: true });
    const detailRead = vi.fn(() => jsonResponse({
      ...makeDetail(), project: { ...overview.projects[0], summary: "Detail-only enrichment" },
    }));
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
      String(input).startsWith("/api/projects/overview") ? jsonResponse(overview) : detailRead()));
    const { result } = renderHook(() => useProjectsOverview({ expandedIds: new Set(["proj_acme"]) }),
      { wrapper: makeWrapper() });
    await act(async () => {});
    const firstFetchedAt = result.current.detailFetchedAtByProjectId.proj_acme;
    expect(firstFetchedAt).toBe(Date.now());
    expect(detailRead).toHaveBeenCalledTimes(1);

    // Envelope observation time and object key order do not change the project payload.
    const project = overview.projects[0]!;
    overview = { ...overview, observed_at: "2026-12-13T10:00:05Z", projects: [{
      ...Object.fromEntries(Object.entries(project).reverse()),
      counts: Object.fromEntries(Object.entries(project.counts).reverse()),
    } as typeof project] };
    await act(async () => { await vi.advanceTimersByTimeAsync(5_000); });
    expect(detailRead).toHaveBeenCalledTimes(1);
    expect(result.current.detailFetchedAtByProjectId.proj_acme).toBe(firstFetchedAt);

    // No project revision change is required: any overview payload change is enough.
    overview = { ...overview, projects: [{ ...project, summary: "New overview summary" }] };
    await act(async () => { await vi.advanceTimersByTimeAsync(5_000); });
    expect(detailRead).toHaveBeenCalledTimes(2);
    expect(result.current.detailFetchedAtByProjectId.proj_acme).toBe(Date.now());
  });

  it.each([
    { activeRuns: 1, deadline: 15_000 },
    { activeRuns: 0, deadline: 45_000 },
  ])("reloads unchanged details only at their own stale deadline ($activeRuns active runs)", async ({ activeRuns, deadline }) => {
    const overview = makeOverview({ has_active_runs: true });
    overview.projects[0]!.counts.active_runs = activeRuns;
    const detail = makeDetail();
    // Detail policy is independent of the overview policy (which keeps polling at 5s).
    detail.freshness = { ...detail.freshness, active_stale_ms: 15_000, idle_stale_ms: 45_000 };
    const detailRead = vi.fn(() => jsonResponse(detail));
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
      String(input).startsWith("/api/projects/overview") ? jsonResponse(overview) : detailRead()));
    const { result } = renderHook(() => useProjectsOverview({ expandedIds: new Set(["proj_acme"]) }),
      { wrapper: makeWrapper() });
    await act(async () => {});
    await act(async () => { await vi.advanceTimersByTimeAsync(deadline - 5_000); });
    expect(detailRead).toHaveBeenCalledTimes(1);
    await act(async () => { await vi.advanceTimersByTimeAsync(5_000); });
    expect(detailRead).toHaveBeenCalledTimes(2);
    expect(result.current.detailFetchedAtByProjectId.proj_acme).toBe(Date.now());
  });

  it("does not reload collapsed cached details even after the overview changes and their deadline expires", async () => {
    let overview = makeOverview();
    const detailRead = vi.fn(() => jsonResponse(makeDetail()));
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
      String(input).startsWith("/api/projects/overview") ? jsonResponse(overview) : detailRead()));
    const { result, rerender } = renderHook(({ expandedIds }) => useProjectsOverview({ expandedIds }), {
      initialProps: { expandedIds: new Set(["proj_acme"]) }, wrapper: makeWrapper(),
    });
    await act(async () => {});
    const fetchedAt = result.current.detailFetchedAtByProjectId.proj_acme;
    rerender({ expandedIds: new Set<string>() });
    overview = { ...overview, projects: [{ ...overview.projects[0]!, name: "Updated name", revision: 2 }] };
    await act(async () => { await vi.advanceTimersByTimeAsync(60_000); });
    expect(detailRead).toHaveBeenCalledTimes(1);
    expect(result.current.overview?.projects[0]?.name).toBe("Updated name");
    expect(result.current.detailsByProjectId.proj_acme?.project.name).toBe("Acme");
    expect(result.current.detailFetchedAtByProjectId.proj_acme).toBe(fetchedAt);
  });

  it("loads expanded projects without cached details after an overview succeeds", async () => {
    const detailRead = vi.fn(() => jsonResponse(makeDetail()));
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
      String(input).startsWith("/api/projects/overview") ? jsonResponse(makeOverview()) : detailRead()));
    const { result, rerender } = renderHook(({ expandedIds }) => useProjectsOverview({ expandedIds }), {
      initialProps: { expandedIds: new Set<string>() }, wrapper: makeWrapper(),
    });
    await act(async () => {});
    expect(detailRead).not.toHaveBeenCalled();
    rerender({ expandedIds: new Set(["proj_acme"]) });
    await act(async () => { await vi.advanceTimersByTimeAsync(30_000); });
    expect(detailRead).toHaveBeenCalledTimes(1);
    expect(result.current.detailsByProjectId.proj_acme).toBeDefined();
  });

  it("keeps cached detail and its request-start timestamp after a failed reload", async () => {
    const detailRead = vi.fn()
      .mockImplementationOnce(() => jsonResponse(makeDetail()))
      .mockImplementationOnce(() => jsonResponse({ error: "internal_read_failure" }, 500));
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
      String(input).startsWith("/api/projects/overview") ? jsonResponse(makeOverview()) : detailRead()));
    const { result } = renderHook(() => useProjectsOverview(), { wrapper: makeWrapper() });
    await act(async () => {});
    await act(async () => { await result.current.loadProjectDetail("proj_acme"); });
    const fetchedAt = result.current.detailFetchedAtByProjectId.proj_acme;
    vi.setSystemTime(Date.now() + 1_000);
    await act(async () => { await result.current.loadProjectDetail("proj_acme", { force: true }); });
    expect(result.current.detailsByProjectId.proj_acme?.project.name).toBe("Acme");
    expect(result.current.detailFetchedAtByProjectId.proj_acme).toBe(fetchedAt);
    expect(result.current.detailErrorsByProjectId.proj_acme).toBeTruthy();
    expect(result.current.detailLoadingByProjectId).toEqual({});
  });

  it("drops late superseded detail responses and records the accepted request's start time", async () => {
    const resolvers: Array<(response: Response) => void> = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).startsWith("/api/projects/overview")) return jsonResponse(makeOverview());
      return new Promise<Response>(resolve => { resolvers.push(resolve); });
    }));
    const { result } = renderHook(() => useProjectsOverview(), { wrapper: makeWrapper() });
    await act(async () => {});
    let first!: Promise<ProjectDetailResponse | null>;
    let second!: Promise<ProjectDetailResponse | null>;
    act(() => { first = result.current.loadProjectDetail("proj_acme", { force: true }); });
    vi.setSystemTime(Date.now() + 1_000);
    const secondStartedAt = Date.now();
    act(() => { second = result.current.loadProjectDetail("proj_acme", { force: true }); });
    expect(result.current.detailLoadingByProjectId.proj_acme).toBe(true);
    vi.setSystemTime(Date.now() + 1_000);
    const newer = makeDetail();
    newer.project.summary = "Newest detail";
    await act(async () => { resolvers[1]!(jsonResponse(newer)); await second; });
    expect(result.current.detailFetchedAtByProjectId.proj_acme).toBe(secondStartedAt);
    expect(result.current.detailLoadingByProjectId.proj_acme).toBeUndefined();
    await act(async () => { resolvers[0]!(jsonResponse(makeDetail())); await first; });
    expect(result.current.detailsByProjectId.proj_acme?.project.summary).toBe("Newest detail");
    expect(result.current.detailFetchedAtByProjectId.proj_acme).toBe(secondStartedAt);
  });

  it("dedupes an overview-triggered reload while the same detail read is in flight", async () => {
    let resolveDetail!: (response: Response) => void;
    const detailRead = vi.fn(() => new Promise<Response>(resolve => { resolveDetail = resolve; }));
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
      String(input).startsWith("/api/projects/overview") ? jsonResponse(makeOverview()) : detailRead()));
    const { result } = renderHook(() => useProjectsOverview({ expandedIds: new Set(["proj_acme"]) }),
      { wrapper: makeWrapper() });
    await act(async () => {});
    expect(detailRead).toHaveBeenCalledTimes(1);
    await act(async () => { window.dispatchEvent(new Event("nanobot-native-resume")); });
    expect(detailRead).toHaveBeenCalledTimes(1);
    await act(async () => { resolveDetail(jsonResponse(makeDetail())); });
    expect(result.current.detailLoadingByProjectId).toEqual({});
    expect(result.current.detailsByProjectId.proj_acme).toBeDefined();
  });

  it.each([null, ["proj_acme"]])("evicts detail timestamps and rejects pending reads on access invalidation (%j)", async projectIds => {
    let resolveReload!: (response: Response) => void;
    const detailRead = vi.fn()
      .mockImplementationOnce(() => jsonResponse(makeDetail()))
      .mockImplementationOnce(() => new Promise<Response>(resolve => { resolveReload = resolve; }));
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
      String(input).startsWith("/api/projects/overview") ? jsonResponse(makeOverview()) : detailRead()));
    const { result } = renderHook(() => useProjectsOverview(), { wrapper: makeWrapper() });
    await act(async () => {});
    await act(async () => { await result.current.loadProjectDetail("proj_acme"); });
    expect(result.current.detailFetchedAtByProjectId.proj_acme).toBeDefined();
    let reload!: Promise<ProjectDetailResponse | null>;
    act(() => { reload = result.current.loadProjectDetail("proj_acme", { force: true }); });
    await act(async () => {
      invalidatedHandlers.forEach(handler => handler({ event: "projects_invalidated", reason: "access", project_ids: projectIds }));
    });
    expect(result.current.detailsByProjectId).toEqual({});
    expect(result.current.detailFetchedAtByProjectId).toEqual({});
    await act(async () => { resolveReload(jsonResponse(makeDetail())); await reload; });
    expect(result.current.detailsByProjectId).toEqual({});
    expect(result.current.detailFetchedAtByProjectId).toEqual({});
  });

  it("evicts missing detail timestamps without looping on the follow-up overview", async () => {
    const detailRead = vi.fn()
      .mockImplementationOnce(() => jsonResponse(makeDetail()))
      .mockImplementation(() => jsonResponse({ error: "not_found" }, 404));
    const overviewRead = vi.fn(() => jsonResponse(makeOverview()));
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
      String(input).startsWith("/api/projects/overview") ? overviewRead() : detailRead()));
    const { result } = renderHook(() => useProjectsOverview({ expandedIds: new Set(["proj_acme"]) }),
      { wrapper: makeWrapper() });
    await act(async () => {});
    await act(async () => { await result.current.loadProjectDetail("proj_acme", { force: true }); });
    expect(result.current.detailsByProjectId.proj_acme).toBeUndefined();
    expect(result.current.detailFetchedAtByProjectId.proj_acme).toBeUndefined();
    expect(detailRead).toHaveBeenCalledTimes(2);
    expect(overviewRead).toHaveBeenCalledTimes(2);
    expect(result.current.detailLoadingByProjectId).toEqual({});
  });

  it("tracks loading independently for concurrent expanded detail reads", async () => {
    const overview = makeOverview();
    overview.projects.push({ ...overview.projects[0]!, id: "proj_other" });
    const resolvers: Record<string, (response: Response) => void> = {};
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.startsWith("/api/projects/overview")) return jsonResponse(overview);
      const id = new URL(url, "http://localhost").pathname.split("/").at(-1)!;
      return new Promise<Response>(resolve => { resolvers[id] = resolve; });
    }));
    const { result } = renderHook(() => useProjectsOverview({ expandedIds: new Set(["proj_acme", "proj_other"]) }),
      { wrapper: makeWrapper() });
    await act(async () => {});
    expect(result.current.detailLoadingByProjectId).toEqual({ proj_acme: true, proj_other: true });
    await act(async () => { resolvers.proj_other!(jsonResponse(makeDetail("proj_other"))); });
    expect(result.current.detailLoadingByProjectId).toEqual({ proj_acme: true });
    await act(async () => { resolvers.proj_acme!(jsonResponse(makeDetail())); });
    expect(result.current.detailLoadingByProjectId).toEqual({});
    expect(Object.keys(result.current.detailFetchedAtByProjectId).sort()).toEqual(["proj_acme", "proj_other"]);
  });
});
