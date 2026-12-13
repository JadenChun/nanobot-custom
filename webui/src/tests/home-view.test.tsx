import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { HomeView } from "@/components/home/HomeView";
import { ThreadComposer } from "@/components/thread/ThreadComposer";
import { ApiError, type WebUIMutationTransport } from "@/lib/api";
import type { ProjectsOverviewResponse, ResolveQuestionResponse } from "@/lib/projects-types";

function makeHomeOverview(
  topAttentionOverrides: Partial<NonNullable<ProjectsOverviewResponse["top_attention"]>> = {},
): ProjectsOverviewResponse {
  return {
    observed_at: "2026-12-13T11:42:00Z",
    freshness: {
      active_refresh_ms: 5_000,
      idle_refresh_ms: 30_000,
      active_stale_ms: 10_000,
      idle_stale_ms: 60_000,
    },
    has_active_runs: true,
    active_run_count: 1,
    needs_attention_count: 1,
    top_attention: {
      id: "att_budget",
      kind: "question",
      project_id: "proj_acme",
      project_name: "Acme",
      outcome_id: "out_cost",
      assignment_id: "asg_drafting",
      session_key: "websocket:acme-drafting",
      chat_id: "acme-drafting",
      title: "Budget choice",
      prompt: "Choose a budget for the cost section",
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
      ...topAttentionOverrides,
    },
    projects: [
      {
        id: "proj_acme",
        name: "Acme",
        purpose: "Enterprise proposal",
        workspace_refs: ["/workspaces/acme"],
        archived: false,
        revision: 4,
        summary: "Drafting waiting on budget choice.",
        counts: {
          open_outcomes: 1,
          accepted_outcomes: 0,
          cancelled_outcomes: 0,
          active_runs: 1,
          needs_attention: 1,
        },
        attention_items: [],
        outcomes: [],
        project_sessions: [],
      },
    ],
    next_cursor: null,
    total_projects: 1,
  };
}

describe("HomeView", () => {
  afterEach(cleanup);

  it("resolves the highest-priority open work question inline via structured controls with stable operation_id on retry", async () => {
    let callCount = 0;
    const onQuestionResolved = vi.fn();
    const transport: WebUIMutationTransport = {
      requestMutation: vi.fn(async (_action, payload) => {
        callCount += 1;
        if (callCount === 1) {
          throw new ApiError(503, JSON.stringify({ error: "projects_unavailable", detail: "Busy" }));
        }
        return {
          operation_id: String(payload?.operation_id ?? ""),
          replayed: false,
          question_entry_id: "ent_q1",
          decision_entry_id: "ent_d1",
          decision_subject: "budget_ceiling",
          decision_revision: 1,
          decision_value: "RM 25,000",
          readiness_label: "Budget saved · waiting for comparison",
          dispatched: false,
        } satisfies ResolveQuestionResponse;
      }),
    };

    render(
      <HomeView
        overview={makeHomeOverview()}
        isStale={false}
        transport={transport}
        onOpenProjects={vi.fn()}
        onOpenChat={vi.fn()}
        onQuestionResolved={onQuestionResolved}
      />,
    );

    const card = screen.getByTestId("home-work-question-card");
    expect(card).toHaveTextContent("Acme");
    expect(card).toHaveTextContent("For Drafting");
    expect(card).toHaveTextContent("Choose a budget for the cost section");

    fireEvent.click(within(card).getByRole("button", { name: "RM 25,000" }));
    const err = await within(card).findByTestId("work-question-error");
    fireEvent.click(within(err).getByRole("button", { name: "Retry" }));

    await waitFor(() => expect(transport.requestMutation).toHaveBeenCalledTimes(2));
    const firstOpId = vi.mocked(transport.requestMutation).mock.calls[0]?.[1]?.operation_id;
    const secondOpId = vi.mocked(transport.requestMutation).mock.calls[1]?.[1]?.operation_id;
    expect(firstOpId).toBeTruthy();
    expect(secondOpId).toBe(firstOpId);
    expect(vi.mocked(transport.requestMutation).mock.calls[1]?.[0]).toBe("projects.question.resolve");
    expect(onQuestionResolved).toHaveBeenCalledTimes(1);

    const receipt = await screen.findByTestId("work-question-receipt");
    expect(receipt).toHaveTextContent("Budget saved · waiting for comparison");
    expect(receipt).toHaveTextContent("Saved only · nothing was auto-sent.");
  });

  it("never commits a work question from free-text Home chat composer", async () => {
    const onSendChat = vi.fn();
    const transport: WebUIMutationTransport = {
      requestMutation: vi.fn(),
    };

    render(
      <>
        <HomeView
          overview={makeHomeOverview()}
          isStale={false}
          transport={transport}
          onOpenProjects={vi.fn()}
          onOpenChat={vi.fn()}
        />
        <ThreadComposer onSend={onSendChat} />
      </>,
    );

    fireEvent.change(screen.getByLabelText("Message input"), {
      target: { value: "Use RM 25,000 for budget" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    expect(onSendChat).toHaveBeenCalledTimes(1);
    expect(transport.requestMutation).not.toHaveBeenCalled();
  });

  it("keeps runtime approvals strictly separate from WorkQuestionCard in HomeView", () => {
    const onOpenChat = vi.fn();
    const transport: WebUIMutationTransport = {
      requestMutation: vi.fn(),
    };

    render(
      <HomeView
        overview={makeHomeOverview({
          id: "att_exec",
          kind: "approval",
          title: "Run pytest",
          prompt: "Approve running shell command",
          question_entry_id: null,
          question_revision: null,
          choices: undefined,
          approval_target: {
            approval_id: "apr_1",
            control_session_key: "websocket:acme-drafting",
            session_key: "websocket:acme-drafting",
            session_incarnation: "inc-1",
            run_id: "run-1",
            turn_id: "turn-1",
            effect_id: "eff-1",
            generation: 1,
            kind: "native",
            tool_name: "exec",
            summary: "Run pytest tests/projects",
            command: "pytest tests/projects",
            save_exclusion_command: null,
            child_id: null,
          },
        })}
        isStale={false}
        transport={transport}
        onOpenProjects={vi.fn()}
        onOpenChat={onOpenChat}
      />,
    );

    expect(screen.queryByTestId("home-work-question-card")).not.toBeInTheDocument();
    const notice = screen.getByTestId("home-runtime-approval-notice");
    expect(notice).toHaveTextContent("Runtime approval · Acme");
    expect(notice).toHaveTextContent("Run pytest tests/projects");

    fireEvent.click(within(notice).getByRole("button", { name: "Open chat" }));
    expect(onOpenChat).toHaveBeenCalledWith("websocket:acme-drafting");
    expect(transport.requestMutation).not.toHaveBeenCalled();
  });

  it("handles 409 direct_input_conflict inline inside HomeView without forwarding direct input", async () => {
    const transport: WebUIMutationTransport = {
      requestMutation: vi
        .fn()
        .mockRejectedValueOnce(
          new ApiError(
            409,
            JSON.stringify({
              error: "direct_input_conflict",
              detail: "New direct input appeared",
              details: {
                assignment_id: "asg_drafting",
                session_key: "websocket:acme-drafting",
                question_source_revision: 4,
                current_source_revision: 6,
                intervening_event_ids: ["evt_5", "evt_6"],
                intervening_previews: ["Wait until Tuesday"],
              },
            }),
          ),
        )
        .mockResolvedValueOnce({
          operation_id: "op_res",
          replayed: false,
          question_entry_id: "ent_q1",
          decision_entry_id: "ent_d1",
          decision_subject: "budget_ceiling",
          decision_revision: 1,
          decision_value: "RM 25,000",
          readiness_label: "Ready to draft costs",
          dispatched: false,
        } satisfies ResolveQuestionResponse),
    };

    render(
      <HomeView
        overview={makeHomeOverview()}
        isStale={false}
        transport={transport}
        onOpenProjects={vi.fn()}
        onOpenChat={vi.fn()}
      />,
    );

    const card = screen.getByTestId("home-work-question-card");
    fireEvent.click(within(card).getByRole("button", { name: "RM 25,000" }));
    const conflict = await within(card).findByTestId("work-question-direct-input-conflict");
    expect(conflict).toHaveTextContent("Wait until Tuesday");
    fireEvent.click(within(conflict).getByRole("button", { name: "Mark unrelated & save" }));

    await waitFor(() => expect(transport.requestMutation).toHaveBeenCalledTimes(2));
    expect(vi.mocked(transport.requestMutation).mock.calls[1]?.[1]).toMatchObject({
      direct_input_resolution: {
        disposition: "mark_unrelated",
        observed_source_revision: 6,
        observed_event_ids: ["evt_5", "evt_6"],
      },
    });
    expect(await within(card).findByTestId("work-question-receipt")).toHaveTextContent(
      "Ready to draft costs",
    );
  });
});
