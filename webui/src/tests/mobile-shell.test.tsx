import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { MobileConnectionNotice } from "@/components/MobileConnectionNotice";
import {
  installMobileRuntime,
  resetMobileRuntime,
  type MobileRuntime,
} from "@/lib/mobile-runtime";

function runtime(): MobileRuntime {
  return {
    transport: {} as MobileRuntime["transport"],
    request: async () => ({ requestId: 1, status: 200, headers: {}, bodyBase64: "" }),
    handshake: async () => ({}),
    read: async () => ({}),
    onEvent: async () => () => undefined,
    createWebSocket: () => ({}) as WebSocket,
  };
}

afterEach(() => resetMobileRuntime());

describe("mobile shell", () => {
  it("hides connection notices in the browser runtime", () => {
    render(<MobileConnectionNotice status="error" />);
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("only offers Retry while disconnected or after failure", () => {
    installMobileRuntime(runtime());
    const retry = vi.fn();
    const { rerender } = render(<MobileConnectionNotice status="connecting" onRetry={retry} />);
    expect(screen.getByRole("status")).toHaveTextContent("Connecting");
    expect(screen.queryByRole("button")).toBeNull();
    rerender(<MobileConnectionNotice status="closed" onRetry={retry} />);
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(retry).toHaveBeenCalledOnce();
    rerender(<MobileConnectionNotice status="reconnecting" onRetry={retry} />);
    expect(screen.getByRole("status")).toHaveTextContent("Reconnecting");
    expect(screen.queryByRole("button")).toBeNull();
    rerender(<MobileConnectionNotice status="open" onRetry={retry} />);
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("offers an actionable retry after a failed mobile connection", () => {
    installMobileRuntime(runtime());
    const retry = vi.fn();
    render(<MobileConnectionNotice status="error" onRetry={retry} />);
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(retry).toHaveBeenCalledOnce();
  });

  it("hides the notice when the socket is open", () => {
    installMobileRuntime(runtime());
    render(<MobileConnectionNotice status="open" />);
    expect(screen.queryByRole("status")).toBeNull();
  });
});
