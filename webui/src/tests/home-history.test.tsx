import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { HomeHistory } from "@/components/thread/HomeHistory";
import type { ConnectionStatus } from "@/lib/types";
import { ClientProvider } from "@/providers/ClientProvider";

const fetchHomeHistoryMock = vi.fn();
const fetchWebuiThreadMock = vi.fn();

vi.mock("@/lib/api", async () => {
  const actual = await vi.importActual<typeof import("@/lib/api")>("@/lib/api");
  return {
    ...actual,
    fetchHomeHistory: (...args: unknown[]) => fetchHomeHistoryMock(...args),
    fetchWebuiThread: (...args: unknown[]) => fetchWebuiThreadMock(...args),
  };
});

describe("HomeHistory", () => {
  afterEach(() => {
    cleanup();
    fetchHomeHistoryMock.mockReset();
    fetchWebuiThreadMock.mockReset();
  });

  function renderHomeHistory(overrides?: Partial<React.ComponentProps<typeof HomeHistory>>) {
    const requestMutation = vi.fn().mockResolvedValue({ ok: true });
    const fakeClient = {
      status: "open" as ConnectionStatus,
      onStatus: () => () => {},
      requestMutation,
    };
    const draft = { current: { blocked: false, consume: vi.fn() } };
    const view = render(
      <ClientProvider client={fakeClient as never} token="tok-1">
        <HomeHistory
          sessionKey="webui:home"
          revision={2}
          model="default"
          busy={false}
          empty={false}
          draft={draft}
          request={null}
          onRequestHandled={vi.fn()}
          {...overrides}
        />
      </ClientProvider>,
    );
    return { ...view, requestMutation };
  }

  it("exposes Chat history and Clear chat directly without a 3-dot dropdown menu", () => {
    renderHomeHistory({ empty: true });

    const historyBtn = screen.getByTestId("home-history-button");
    const clearBtn = screen.getByTestId("home-clear-button");

    expect(historyBtn).toBeInTheDocument();
    expect(clearBtn).toBeInTheDocument();
    expect(clearBtn).toBeDisabled();
    expect(screen.queryByRole("button", { name: /menu|more/i })).not.toBeInTheDocument();
  });

  it("renders archived Home history conversations with formatted Markdown via ThreadMessages", async () => {
    fetchHomeHistoryMock.mockResolvedValueOnce({
      home_session_key: "webui:home",
      home_revision: 2,
      source: "src-1",
      before: null,
      items: [
        {
          session_key: "webui:home:archive-1",
          title: "Release checklist",
          cleared_at: "2027-01-02T10:00:00Z",
        },
      ],
    });
    fetchWebuiThreadMock.mockResolvedValueOnce({
      view: "history",
      schemaVersion: 3,
      sessionKey: "webui:home:archive-1",
      page: { has_more_before: false, before_cursor: null },
      messages: [
        {
          id: "u1",
          role: "user",
          kind: "message",
          content: "Summarize the release steps",
          timestamp: "2027-01-02T09:58:00Z",
        },
        {
          id: "a1",
          role: "assistant",
          kind: "message",
          content: "## Steps\n\n- Run **tests** with `bun run test`",
          timestamp: "2027-01-02T09:59:00Z",
        },
      ],
    });

    renderHomeHistory();

    fireEvent.click(screen.getByTestId("home-history-button"));
    const itemBtn = await screen.findByRole("button", { name: /Release checklist/i });
    fireEvent.click(itemBtn);

    await waitFor(() => expect(fetchWebuiThreadMock).toHaveBeenCalledTimes(1));
    expect(await screen.findByText("Summarize the release steps")).toBeInTheDocument();

    // Markdown should be rendered as structured HTML (heading, strong, inline code), not raw syntax.
    expect(await screen.findByRole("heading", { name: "Steps" })).toBeInTheDocument();
    expect(screen.getByText("tests").tagName).toBe("STRONG");
    expect(screen.getByText("bun run test").tagName).toBe("CODE");
    expect(screen.queryByText(/## Steps/)).not.toBeInTheDocument();
  });

  it("opens Clear chat confirmation directly and submits home.clear", async () => {
    fetchHomeHistoryMock.mockResolvedValueOnce({
      home_session_key: "webui:home",
      home_revision: 2,
      source: "src-hash",
      before: null,
      items: [],
    });

    const { requestMutation } = renderHomeHistory();

    fireEvent.click(screen.getByTestId("home-clear-button"));
    const confirmButtons = await screen.findAllByRole("button", { name: /Clear/i });
    const confirmBtn = confirmButtons.find((btn) => btn.getAttribute("data-testid") !== "home-clear-button")!;
    await waitFor(() => expect(confirmBtn).toBeEnabled());
    fireEvent.click(confirmBtn);

    await waitFor(() =>
      expect(requestMutation).toHaveBeenCalledWith(
        "home.clear",
        expect.objectContaining({
          session_key: "webui:home",
          revision: 2,
          source: "src-hash",
        }),
        20_000,
        expect.any(String),
      ),
    );
  });
});
