import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DispatchStatusBadge } from "@/components/projects/DispatchStatusBadge";
import type { DispatchStatusPayload } from "@/lib/projects-types";

const queued: DispatchStatusPayload = {
  operation_id: "op_1", replayed: false, action_id: "act_1", project_id: "p",
  assignment_id: "a", session_key: "websocket:drafting", mode: "next_turn",
  status: "queued", delivery_label: "Queued after turn 4", hold_reason: null,
  review_flagged: false, destination_label: "Drafting", model_label: "strata (Local)",
  overlap_warning: null, receipt: { receipt_id: "r", admitted_turn_id: null, followup_id: "f" },
};

describe("DispatchStatusBadge", () => {
  afterEach(cleanup);

  it.each<[Partial<DispatchStatusPayload>, string]>([
    [{}, "Queued after turn 4"],
    [{ receipt: null }, "Delivery unconfirmed"],
    [{ status: "pending_claim" }, "Send pending"],
    [{ status: "claimed", mode: "steer", delivery_label: "Guidance applied" }, "Send pending"],
    [{ status: "authorized", mode: "start" }, "Start authorized · awaiting worker"],
    [{ status: "consumed", mode: "steer" }, "Guidance applied"],
    [{ status: "unconfirmed" }, "Delivery unconfirmed"],
    [{ status: "held", hold_reason: "stale_required_input" }, "Held · budget changed"],
    [{ status: "held", hold_reason: "Origin changed" }, "Origin changed"],
    [{ status: "withdrawn" }, "Withdrawn"],
  ])("renders verified state %j", (changes, label) => {
    render(<DispatchStatusBadge dispatch={{ ...queued, ...changes }} />);
    expect(screen.getByText(label)).toBeVisible();
    expect(screen.getByText("Drafting · strata (Local)")).toBeVisible();
    if (label !== "Guidance applied") expect(screen.queryByText("Guidance applied")).toBeNull();
    if (label !== queued.delivery_label) expect(screen.queryByText(queued.delivery_label)).toBeNull();
  });

  it("does not offer Stop or allow stale withdrawal", () => {
    const transport = { requestMutation: vi.fn() };
    const view = render(<DispatchStatusBadge dispatch={queued} transport={transport} isStale />);
    expect(screen.getByRole("button")).toBeDisabled();
    view.rerender(<DispatchStatusBadge dispatch={{ ...queued, delivery_label: "Stopping" }}
      transport={transport} />);
    expect(screen.getByText("Stopping")).toBeVisible();
    expect(screen.queryByRole("button")).toBeNull();
  });

  it.each(["pending_claim", "queued", "claimed", "unconfirmed"] as const)(
    "retries withdrawal for %s with one operation ID", async status => {
      const before = status === "pending_claim" || status === "queued";
      const requestMutation = vi.fn().mockRejectedValueOnce(new Error("timeout"))
        .mockResolvedValueOnce({
          action_id: "act_1", withdrawn_before_claim: before, reconciliation_requested: !before,
          status: before ? "withdrawn" : "unconfirmed",
          delivery_label: before ? "Withdrawn" : "Delivery unconfirmed",
        });
      render(<DispatchStatusBadge dispatch={{ ...queued, status }} transport={{ requestMutation }} />);
      const button = screen.getByRole("button", { name: status === "unconfirmed" ? "Reconcile" : "Withdraw" });
      fireEvent.click(button);
      await screen.findByRole("alert");
      fireEvent.click(button);
      await screen.findByText(before ? "Withdrawn before claim" : "Reconciliation requested");
      expect(requestMutation).toHaveBeenCalledWith("projects.dispatch.withdraw", {
        action_id: "act_1", project_id: "p", operation_id: expect.stringMatching(/^op_/),
      }, expect.any(Number));
      expect(requestMutation.mock.calls[0]).toEqual(requestMutation.mock.calls[1]);
      expect(screen.queryByRole("button")).toBeNull();
      if (!before) expect(screen.queryByText("Withdrawn")).toBeNull();
    },
  );
});
