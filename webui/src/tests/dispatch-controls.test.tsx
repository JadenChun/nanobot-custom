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
    [{ status: "unconfirmed", hold_reason: "receipt_mismatch" }, "Delivery could not be verified"],
    [{ status: "held", hold_reason: "stale_required_input" }, "Held · Required information changed"],
    [{ status: "held", hold_reason: "Origin changed" }, "Held · Destination changed"],
    [{ status: "held", hold_reason: "Held · budget changed", delivery_label: "Localized label" }, "Held · budget changed"],
    [{ status: "held", hold_reason: "Held · model changed" }, "Held · model changed"],
    [{ status: "held", hold_reason: "Held · model binding changed" }, "Held · model changed"],
    [{ status: "held", hold_reason: "Held · workspace changed" }, "Held · workspace changed"],
    [{ status: "held", hold_reason: "Held · private subject changed" }, "Held · Required information changed"],
    [{ status: "held", hold_reason: "future_reason", delivery_label: "Held · budget changed" }, "Held · Unavailable"],
    [{ status: "held", hold_reason: "replacement_pending" }, "Held · Session replacement pending"],
    [{ status: "held", hold_reason: null }, "Held"],
    [{ status: "withdrawn" }, "Withdrawn"],
  ])("renders verified state %j", (changes, label) => {
    render(<DispatchStatusBadge dispatch={{ ...queued, ...changes }} />);
    expect(screen.getByText(label)).toBeVisible();
    expect(screen.getByText("Drafting · strata (Local)")).toBeVisible();
    if (label !== "Guidance applied") expect(screen.queryByText("Guidance applied")).toBeNull();
    if (label !== queued.delivery_label) expect(screen.queryByText(queued.delivery_label)).toBeNull();
  });

  it("never renders an unknown reason code or guesses a subject from delivery text", () => {
    render(<DispatchStatusBadge dispatch={{ ...queued, status: "held", hold_reason: "future_reason",
      delivery_label: "Held · budget changed" }} />);
    expect(screen.getByRole("status")).toHaveTextContent("Held · Unavailable");
    expect(screen.queryByText(/future_reason|budget changed/)).toBeNull();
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

  it.each(["pending_claim", "queued", "claimed", "held"] as const)(
    "retries withdrawal for %s with one operation ID", async status => {
      const before = status === "pending_claim" || status === "queued";
      const after = status === "claimed" ? "unconfirmed" : "withdrawn";
      const requestMutation = vi.fn().mockRejectedValueOnce(new Error("timeout"))
        .mockResolvedValueOnce({
          action_id: "act_1", withdrawn_before_claim: before, reconciliation_requested: !before,
          status: after, delivery_label: after === "withdrawn" ? "Withdrawn" : "Delivery unconfirmed",
        });
      render(<DispatchStatusBadge dispatch={{ ...queued, status, hold_reason: status === "held" ? "stopped" : null }}
        transport={{ requestMutation }} />);
      const button = screen.getByRole("button", { name: "Withdraw" });
      expect(screen.queryByText(/will not be resent/)).toBeNull();
      fireEvent.click(button);
      await screen.findByRole("alert");
      fireEvent.click(button);
      if (before) await screen.findByText("Withdrawn before claim");
      else if (after === "unconfirmed") await screen.findByText("Checking delivery status");
      else await screen.findByText("Withdrawn");
      expect(requestMutation).toHaveBeenCalledWith("projects.dispatch.withdraw", {
        action_id: "act_1", project_id: "p", operation_id: expect.stringMatching(/^op_/),
      }, expect.any(Number));
      expect(requestMutation.mock.calls[0]).toEqual(requestMutation.mock.calls[1]);
      expect(screen.queryByRole("button")).toBeNull();
      if (after === "unconfirmed") expect(screen.queryByText("Withdrawn")).toBeNull();
    },
  );

  it.each([null, "receipt_mismatch"])("closes uncertainty (%s) only as an explicit owner choice", async hold_reason => {
    const requestMutation = vi.fn().mockRejectedValueOnce(new Error("timeout"))
      .mockResolvedValueOnce({
        action_id: "act_1", withdrawn_before_claim: false, reconciliation_requested: true,
        status: "withdrawn", delivery_label: "Marked not sent",
      });
    render(<DispatchStatusBadge dispatch={{ ...queued, status: "unconfirmed", hold_reason }}
      transport={{ requestMutation }} />);
    expect(screen.queryByRole("button", { name: "Reconcile" })).toBeNull();
    expect(screen.getByText(/It will not be resent\./)).toBeVisible();
    const button = screen.getByRole("button", { name: "Mark as not sent" });
    fireEvent.click(button);
    await screen.findByRole("alert");
    fireEvent.click(button);
    await screen.findByText("Marked not sent");
    expect(requestMutation).toHaveBeenCalledWith("projects.dispatch.withdraw", {
      action_id: "act_1", project_id: "p", operation_id: expect.stringMatching(/^op_/),
      acknowledge_uncertain: true,
    }, expect.any(Number));
    expect(requestMutation.mock.calls[0]).toEqual(requestMutation.mock.calls[1]);
    expect(screen.queryByRole("button")).toBeNull();
    expect(screen.queryByText("Checking delivery status")).toBeNull();
  });
});
