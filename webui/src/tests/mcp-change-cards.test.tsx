import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { McpChangeCards, McpChangeCardView } from "@/components/thread/McpChangeCards";
import type { McpChangeCard } from "@/lib/api";

const card: McpChangeCard = {
  request_id: "request-1", session_key: "websocket:home", name: "docs",
  action: "add", catalog: false, replaces: true,
  command: ["example", "--project", "two words"], url: "", oauth: false, kept_keys: [],
  fields: [{ id: "env:TOKEN", label: "TOKEN", secret: true, required: true }],
};

function response(items: McpChangeCard[]) {
  return new Response(JSON.stringify({ items }), { headers: { "Content-Type": "application/json" } });
}

afterEach(() => vi.unstubAllGlobals());

it("submits card fields only on approval and clears the card after a reply", async () => {
  const user = userEvent.setup();
  vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(response([card])).mockResolvedValueOnce(response([])));
  const transport = { requestMutation: vi.fn().mockResolvedValue({ answered: true }) };
  render(<McpChangeCards transport={transport} getToken={() => "mock"} connected />);
  const submit = await screen.findByRole("button", { name: "Add server" });
  expect(submit).toBeDisabled();
  expect(screen.getByText(/replaces the server/)).toBeInTheDocument();
  expect(screen.getAllByRole("listitem").map(item => item.textContent)).toEqual(card.command);
  const input = screen.getByLabelText("TOKEN");
  expect(input).toHaveAttribute("type", "password");
  await user.type(input, "test-value");
  expect(transport.requestMutation).not.toHaveBeenCalled();
  await user.click(submit);
  expect(transport.requestMutation).toHaveBeenCalledTimes(1);
  expect(transport.requestMutation).toHaveBeenCalledWith("mcp.change.reply", {
    request_id: card.request_id, session_key: card.session_key,
    approve: true, values: { "env:TOKEN": "test-value" },
  });
  await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
});

it("omits typed keys when declining and never renders raw transport errors", async () => {
  const user = userEvent.setup();
  const onReply = vi.fn().mockRejectedValue(new Error("private error details"));
  render(<McpChangeCardView card={card} disabled={false} onReply={onReply} />);
  await user.type(screen.getByLabelText("TOKEN"), "test-value");
  await user.click(screen.getByRole("button", { name: "Decline" }));
  expect(onReply).toHaveBeenCalledTimes(1);
  expect(onReply).toHaveBeenCalledWith(false, {});
  expect(await screen.findByRole("alert")).toHaveTextContent("Could not send your answer");
  expect(screen.queryByText(/private error details/)).toBeNull();
});

it("refreshes after reconnect and drops a card answered on another device", async () => {
  const getToken = () => "mock";
  const transport = { requestMutation: vi.fn() };
  const removal: McpChangeCard = { ...card, action: "remove", command: [], fields: [], replaces: false };
  const read = vi.fn().mockResolvedValueOnce(response([removal])).mockResolvedValueOnce(response([]));
  vi.stubGlobal("fetch", read);
  const { rerender } = render(<McpChangeCards transport={transport} getToken={getToken} connected={false} />);
  expect(read).not.toHaveBeenCalled();
  rerender(<McpChangeCards transport={transport} getToken={getToken} connected />);
  expect(await screen.findByRole("button", { name: "Remove server" })).toBeEnabled();
  fireEvent(window, new Event("questions-invalidated"));
  await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
  expect(transport.requestMutation).not.toHaveBeenCalled();
});

async function renderHomeSignIn() {
  const item: McpChangeCard = {
    ...card, action: "sign_in", oauth: true, command: [], fields: [], url: "example.org",
  };
  let status = "authorization_required";
  let answered = false;
  const flow = () => ({ flow_id: "flow", name: item.name, status, expires_in: 300 });
  vi.stubGlobal("open", () => null);
  vi.stubGlobal("fetch", async (url: string) => url.includes("mcp-oauth/status")
    ? Response.json(flow()) : response(answered ? [] : [item]));
  const transport = { requestMutation: vi.fn(async (action: string) => {
    if (action === "mcp.change.reply") answered = true;
    if (action === "settings.mcp.oauth_cancel") status = "cancelled";
    if (action === "settings.mcp.oauth_start") status = "authorization_required";
    return flow();
  }) };
  await act(async () => {
    render(<McpChangeCards transport={transport} getToken={() => "mock"} connected />);
  });
  return {
    grantConsent: () => { status = "connecting"; },
    activateTools: () => { status = "connected"; },
  };
}

it('allows cancellation and retry, then connects after delayed consent and tool activation', async () => {
  vi.useFakeTimers()
  try {
    const { grantConsent, activateTools } = await renderHomeSignIn()
    const advance = async (ms: number) => {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(ms)
      })
    }
    const click = async (name: string) => {
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name }))
      })
    }

    await click('Sign in')
    await click('Cancel')
    expect(screen.queryByText('Connected.')).toBeNull()
    await click('Sign in')
    await advance(15_000)
    expect(screen.queryByText('Connected.')).toBeNull()

    await act(async () => { grantConsent() })
    await advance(2_000)
    expect(screen.queryByText('Connected.')).toBeNull()

    await act(async () => { activateTools() })
    for (let elapsed = 0; elapsed < 2_000 && !screen.queryByText('Connected.'); elapsed += 100) {
      await advance(100)
    }
    expect(screen.getByText('Connected.')).toBeTruthy()
  } finally {
    vi.useRealTimers()
  }
})
