import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { WorkQuestionCard } from "@/components/projects/WorkQuestionCard";
import { ApiError, parseProjectMutationError, type WebUIMutationTransport } from "@/lib/api";
import type { AttentionItemPayload, ResolveQuestionResponse } from "@/lib/projects-types";

function makeQuestionItem(overrides: Partial<AttentionItemPayload> = {}): AttentionItemPayload {
  return {
    id: "att_budget",
    kind: "question",
    project_id: "proj_acme",
    project_name: "Acme",
    outcome_id: "out_cost",
    assignment_id: "asg_drafting",
    session_key: "websocket:acme-drafting",
    chat_id: "acme-drafting",
    title: "Budget ceiling",
    prompt: "Choose a budget ceiling for the cost section",
    created_at: "2026-12-13T11:00:00Z",
    approval_target: null,
    question_entry_id: "ent_q1",
    question_revision: 1,
    question_subject: "budget_ceiling",
    recipient_label: "Drafting",
    amount_or_value: "RM 25,000",
    choices: [
      { id: "opt_25k", label: "RM 25,000", value: "RM 25,000" },
      { id: "opt_20k", label: "RM 20,000", value: "RM 20,000" },
    ],
    allow_custom_answer: true,
    intervening_direct_input: null,
    ...overrides,
  };
}

function makeResolveReceipt(overrides: Partial<ResolveQuestionResponse> = {}): ResolveQuestionResponse {
  return {
    operation_id: "op_q_1",
    replayed: false,
    question_entry_id: "ent_q1",
    decision_entry_id: "ent_d1",
    decision_subject: "budget_ceiling",
    decision_revision: 1,
    decision_value: "RM 25,000",
    readiness_label: "Budget saved · waiting for comparison",
    dispatched: false,
    ...overrides,
  };
}

describe("WorkQuestionCard", () => {
  afterEach(cleanup);

  it("displays exact question, amount/value, project, recipient, resolves via projects.question.resolve, and shows save-only receipt", async () => {
    const onResolved = vi.fn();
    const transport: WebUIMutationTransport = {
      requestMutation: vi.fn(async (_action, payload) =>
        makeResolveReceipt({ operation_id: String(payload?.operation_id ?? "op") }),
      ),
    };

    render(
      <WorkQuestionCard
        item={makeQuestionItem()}
        transport={transport}
        onResolved={onResolved}
      />,
    );

    const card = screen.getByTestId("work-question-card-att_budget");
    expect(card).toHaveTextContent("Acme");
    expect(card).toHaveTextContent("For Drafting");
    expect(card).toHaveTextContent("RM 25,000");
    expect(card).toHaveTextContent("Choose a budget ceiling for the cost section");

    const choiceBtn = within(card).getByRole("button", { name: "RM 25,000" });
    expect(choiceBtn.className).toContain("min-h-11");
    fireEvent.click(choiceBtn);

    await waitFor(() => expect(transport.requestMutation).toHaveBeenCalledTimes(1));
    expect(transport.requestMutation).toHaveBeenCalledWith(
      "projects.question.resolve",
      expect.objectContaining({
        operation_id: expect.stringMatching(/^op_q_/),
        project_id: "proj_acme",
        question_entry_id: "ent_q1",
        expected_revision: 1,
        answer_value: "RM 25,000",
        selected_option_id: "opt_25k",
        direct_input_resolution: null,
      }),
      expect.any(Number),
    );

    const receipt = await screen.findByTestId("work-question-receipt");
    expect(receipt).toHaveTextContent("Budget saved · waiting for comparison");
    expect(receipt).toHaveTextContent("Saved only · nothing was auto-sent.");
    expect(onResolved).toHaveBeenCalledTimes(1);
  });

  it("reuses the exact same operation_id when retrying the same submission after transient failure", async () => {
    let attempts = 0;
    const transport: WebUIMutationTransport = {
      requestMutation: vi.fn(async (_action, payload) => {
        attempts += 1;
        if (attempts === 1) {
          throw new ApiError(503, JSON.stringify({ error: "projects_unavailable", detail: "Store temporarily busy" }));
        }
        return makeResolveReceipt({
          operation_id: String(payload?.operation_id ?? ""),
          replayed: true,
        });
      }),
    };

    render(<WorkQuestionCard item={makeQuestionItem()} transport={transport} />);

    fireEvent.click(screen.getByRole("button", { name: "RM 25,000" }));
    const errBanner = await screen.findByTestId("work-question-error");
    expect(errBanner).toHaveTextContent("Store temporarily busy");

    fireEvent.click(within(errBanner).getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(transport.requestMutation).toHaveBeenCalledTimes(2));

    const firstPayload = vi.mocked(transport.requestMutation).mock.calls[0]?.[1];
    const secondPayload = vi.mocked(transport.requestMutation).mock.calls[1]?.[1];
    expect(firstPayload?.operation_id).toBeTruthy();
    expect(secondPayload?.operation_id).toBe(firstPayload?.operation_id);
    expect(await screen.findByTestId("work-question-receipt")).toBeInTheDocument();
  });

  it("supports custom answer with optional reason", async () => {
    const transport: WebUIMutationTransport = {
      requestMutation: vi.fn(async () =>
        makeResolveReceipt({
          decision_value: "RM 22,500",
          readiness_label: "Ready to draft costs",
        }),
      ),
    };

    render(<WorkQuestionCard item={makeQuestionItem()} transport={transport} />);

    fireEvent.click(screen.getByRole("button", { name: "Custom answer" }));
    fireEvent.change(screen.getByLabelText("Decision answer"), {
      target: { value: "RM 22,500" },
    });
    // One field until the owner asks for the second.
    expect(screen.queryByLabelText("Reason (optional)")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Add reason" }));
    fireEvent.change(screen.getByLabelText("Reason (optional)"), {
      target: { value: "Hold buffer for support" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save decision" }));

    await waitFor(() => expect(transport.requestMutation).toHaveBeenCalledTimes(1));
    expect(transport.requestMutation).toHaveBeenCalledWith(
      "projects.question.resolve",
      expect.objectContaining({
        answer_value: "RM 22,500",
        selected_option_id: null,
        reason: "Hold buffer for support",
        direct_input_resolution: null,
      }),
      expect.any(Number),
    );
    expect(await screen.findByTestId("work-question-receipt")).toHaveTextContent("Ready to draft costs");
  });

  it.each(["confirm_meaning", "mark_unrelated"] as const)(
    "handles 409 direct_input_conflict with %s and sends observed_source_revision + observed_event_ids",
    async (disposition) => {
      const transport: WebUIMutationTransport = {
        requestMutation: vi
          .fn()
          .mockRejectedValueOnce(
            new ApiError(
              409,
              JSON.stringify({
                error: "direct_input_conflict",
                detail: "New direct input was sent in the linked chat after this question was asked.",
                details: {
                  assignment_id: "asg_drafting",
                  session_key: "websocket:acme-drafting",
                  question_source_revision: 9,
                  current_source_revision: 12,
                  intervening_event_ids: ["evt_10", "evt_12"],
                  intervening_previews: ["Actually hold off until Friday"],
                },
              }),
            ),
          )
          .mockResolvedValueOnce(makeResolveReceipt()),
      };

      render(<WorkQuestionCard item={makeQuestionItem()} transport={transport} />);

      fireEvent.click(screen.getByRole("button", { name: "RM 25,000" }));

      const conflictBanner = await screen.findByTestId("work-question-direct-input-conflict");
      expect(conflictBanner).toHaveTextContent("Actually hold off until Friday");
      expect(conflictBanner).toHaveTextContent("Direct chat input is never auto-forwarded");

      const buttonLabel =
        disposition === "confirm_meaning" ? "Confirm meaning & save" : "Mark unrelated & save";
      fireEvent.click(within(conflictBanner).getByRole("button", { name: buttonLabel }));

      await waitFor(() => expect(transport.requestMutation).toHaveBeenCalledTimes(2));

      const firstOpId = vi.mocked(transport.requestMutation).mock.calls[0]?.[1]?.operation_id;
      const secondPayload = vi.mocked(transport.requestMutation).mock.calls[1]?.[1];
      // New confirmed resolution payload must use a distinct operation_id to avoid payload_conflict.
      expect(secondPayload?.operation_id).not.toBe(firstOpId);
      expect(secondPayload).toMatchObject({
        project_id: "proj_acme",
        question_entry_id: "ent_q1",
        expected_revision: 1,
        answer_value: "RM 25,000",
        selected_option_id: "opt_25k",
        direct_input_resolution: {
          disposition,
          observed_source_revision: 12,
          observed_event_ids: ["evt_10", "evt_12"],
        },
      });
      expect(await screen.findByTestId("work-question-receipt")).toBeInTheDocument();
    },
  );

  it("handles 409 already_resolved by displaying saved decision and jump to Correct decision", async () => {
    const onJumpToDecision = vi.fn();
    const transport: WebUIMutationTransport = {
      requestMutation: vi.fn().mockRejectedValueOnce(
        new ApiError(
          409,
          JSON.stringify({
            error: "already_resolved",
            detail: "Question already resolved",
            details: {
              decision_entry_id: "ent_d1",
              decision_revision: 2,
              current_value: "RM 22,000",
            },
          }),
        ),
      ),
    };

    render(
      <WorkQuestionCard
        item={makeQuestionItem()}
        transport={transport}
        onJumpToDecision={onJumpToDecision}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "RM 25,000" }));
    const resolvedNotice = await screen.findByTestId("work-question-already-resolved");
    expect(resolvedNotice).toHaveTextContent("Already resolved: RM 22,000 (rev 2)");

    fireEvent.click(within(resolvedNotice).getByRole("button", { name: "Correct decision" }));
    expect(onJumpToDecision).toHaveBeenCalledWith("ent_d1", "proj_acme");
  });

  it("parses all structured 409 error codes cleanly via parseProjectMutationError", () => {
    for (const code of [
      "direct_input_conflict",
      "revision_conflict",
      "payload_conflict",
      "reuse_denied",
      "already_resolved",
    ] as const) {
      const parsed = parseProjectMutationError(
        new ApiError(
          409,
          JSON.stringify({
            error: code,
            detail: `Detail for ${code}`,
            details: code === "reuse_denied"
              ? { reason_code: "mixed_history", requires_fresh_session: true }
              : {},
          }),
        ),
      );
      expect(parsed?.code).toBe(code);
      expect(parsed?.detail).toBe(`Detail for ${code}`);
    }
  });
});
