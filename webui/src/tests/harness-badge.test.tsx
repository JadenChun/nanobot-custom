import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { HarnessBadge } from "@/components/thread/HarnessBadge";
import { parseDelegatedChildPayload } from "@/lib/delegated-child-projection";

describe("HarnessBadge", () => {
  it("renders Claude and Antigravity badges and nothing for native", () => {
    const { container, rerender } = render(<HarnessBadge harness="claude_sdk" />);
    expect(screen.getByText("Claude")).toBeInTheDocument();

    rerender(<HarnessBadge harness="antigravity_acp" />);
    expect(screen.getByText("Antigravity")).toBeInTheDocument();

    rerender(<HarnessBadge harness="native" />);
    expect(container.firstChild).toBeNull();
  });

  it("preserves antigravity_acp harness on delegated child payloads", () => {
    const base = {
      parent_session_key: "websocket:p1",
      child_session_key: "delegated:c1",
      child_id: "c1",
      profile: "worker",
      state: "completed",
      task_label: "Inspect repo",
      task_label_truncated: false,
      result_summary: "done",
      result_summary_truncated: false,
      outcome: "completed",
      runtime_generation: 1,
      turn_id: null,
      parent_run_id: "r1",
      child_run_id: "cr1",
      parent_store_identity: "s1",
      parent_incarnation: "i1",
      parent_generation: 1,
      root_key: "websocket:p1",
      root_store_identity: "s1",
      root_incarnation: "i1",
      root_generation: 1,
      child_store_identity: "s1",
      child_incarnation: "i2",
      child_generation: 1,
      run_sequence: 1,
      state_sequence: 1,
      control_epoch: 1,
      holds_capacity: false,
      can_stop: false,
      owned_work: false,
      pending_approval_id: null,
      blocked_run_id: null,
      result_disposition: "completed",
      harness: "antigravity_acp",
    };
    const parsed = parseDelegatedChildPayload(base);
    expect(parsed?.harness).toBe("antigravity_acp");
  });
});
