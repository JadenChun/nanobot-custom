import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  SidebarQuotaWidget,
  resetSidebarQuotaCacheForTests,
} from "@/components/SidebarQuotaWidget";
import type { ConnectionStatus, ProviderQuota } from "@/lib/types";
import { ClientProvider } from "@/providers/ClientProvider";

const SAMPLE_QUOTA: ProviderQuota = {
  provider: "antigravity",
  label: "Google Antigravity",
  account: "owner@example.com",
  fetched_at: Date.now() / 1000,
  groups: [
    {
      name: "Gemini Models",
      buckets: [
        {
          id: "gemini-5h",
          window: "5h",
          label: "5h",
          name: "Five Hour Limit Remaining",
          remaining_fraction: 0.24,
          remaining_percent: 24,
          reset_time: new Date(Date.now() + 2 * 3600_000 + 36 * 60_000).toISOString(),
          disabled: false,
        },
        {
          id: "gemini-weekly",
          window: "weekly",
          label: "Weekly",
          name: "Weekly Limit Remaining",
          remaining_fraction: 0.81,
          remaining_percent: 81,
          reset_time: new Date(Date.now() + 6 * 86400_000).toISOString(),
          disabled: false,
        },
      ],
    },
    {
      name: "Claude and GPT models",
      buckets: [
        {
          id: "3p-5h",
          window: "5h",
          label: "5h",
          name: "Five Hour Limit Remaining",
          remaining_fraction: 1,
          remaining_percent: 100,
          reset_time: null,
          disabled: true,
        },
        {
          id: "3p-weekly",
          window: "weekly",
          label: "Weekly",
          name: "Weekly Limit Remaining",
          remaining_fraction: 0,
          remaining_percent: 0,
          reset_time: new Date(Date.now() + 5 * 86400_000).toISOString(),
          disabled: false,
        },
      ],
    },
  ],
};

function renderWidget(options: { collapsed?: boolean; enabled?: boolean } = {}) {
  const fakeClient = {
    status: "open" as ConnectionStatus,
    onStatus: () => () => {},
  };
  return render(
    <ClientProvider client={fakeClient as never} token="tok-1">
      <SidebarQuotaWidget collapsed={options.collapsed} enabled={options.enabled} />
    </ClientProvider>,
  );
}

describe("SidebarQuotaWidget", () => {
  beforeEach(() => {
    resetSidebarQuotaCacheForTests();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    resetSidebarQuotaCacheForTests();
  });

  it("renders active quota summaries, opens popover details, and refreshes on demand", async () => {
    let refreshed = false;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("refresh=1")) {
        refreshed = true;
      }
      const nextQuota: ProviderQuota = refreshed
        ? {
            ...SAMPLE_QUOTA,
            groups: [
              {
                ...SAMPLE_QUOTA.groups[0],
                buckets: [
                  { ...SAMPLE_QUOTA.groups[0].buckets[0], remaining_percent: 55, remaining_fraction: 0.55 },
                  SAMPLE_QUOTA.groups[0].buckets[1],
                ],
              },
              SAMPLE_QUOTA.groups[1],
            ],
          }
        : SAMPLE_QUOTA;
      return new Response(
        JSON.stringify({ days: [], provider_quotas: [nextQuota] }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWidget();

    const trigger = await screen.findByTestId("sidebar-quota-widget");
    expect(within(trigger).getByText("Antigravity")).toBeInTheDocument();
    expect(within(trigger).getByText("Gemini")).toBeInTheDocument();
    expect(within(trigger).getByText("5h 24% · wk 81%")).toBeInTheDocument();
    expect(within(trigger).getByText("Claude & GPT")).toBeInTheDocument();
    expect(within(trigger).getByText("wk 0%")).toBeInTheDocument();
    expect(within(trigger).queryByText(/100%/)).toBeNull();

    fireEvent.click(trigger);
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("owner@example.com")).toBeInTheDocument();
    expect(within(dialog).getByText("Paused")).toBeInTheDocument();
    expect(within(dialog).getByText(/Resets in 2h 3\dm/)).toBeInTheDocument();

    fireEvent.click(within(dialog).getByRole("button", { name: "Refresh quota" }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/settings/usage?include_quotas=1&refresh=1",
        expect.anything(),
      );
    });
    await waitFor(() => {
      expect(within(trigger).getByText("5h 55% · wk 81%")).toBeInTheDocument();
    });
  });

  it("renders a compact trigger when collapsed and opens details popover", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ days: [], provider_quotas: [SAMPLE_QUOTA] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );

    renderWidget({ collapsed: true });
    const trigger = await screen.findByTestId("sidebar-quota-widget");
    expect(trigger).toHaveAttribute("aria-label", "Antigravity quota: 0% lowest remaining");

    fireEvent.click(trigger);
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Google Antigravity")).toBeInTheDocument();
  });

  it("hides itself when disabled or when no provider quotas are returned", async () => {
    const fetchMock = vi.fn(async () =>
      new Response(JSON.stringify({ days: [], provider_quotas: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const { rerender } = renderWidget({ enabled: false });
    expect(screen.queryByTestId("sidebar-quota-widget")).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();

    const fakeClient = { status: "open" as ConnectionStatus, onStatus: () => () => {} };
    rerender(
      <ClientProvider client={fakeClient as never} token="tok-1">
        <SidebarQuotaWidget enabled />
      </ClientProvider>,
    );
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledTimes(1);
    });
    expect(screen.queryByTestId("sidebar-quota-widget")).toBeNull();
  });
});
