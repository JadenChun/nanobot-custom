import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { HomeView } from "@/components/home/HomeView";
import { WorkProposalCard } from "@/components/projects/WorkProposalCard";
import { ApiError, type WebUIMutationTransport } from "@/lib/api";
import type {
  ProjectsOverviewResponse,
  ResolveQuestionResponse,
  WorkProposalPayload,
} from "@/lib/projects-types";

function makeProposal(overrides: Partial<WorkProposalPayload> = {}): WorkProposalPayload {
  return {
    proposal_id: "prop_1",
    presentation_id: "pres_1",
    mode: "reuse_idle",
    executable_in_inc3: false,
    project_id: "proj_acme",
    project_name: "Acme Proposal",
    outcome_id: "out_1",
    outcome_objective: "Deliver Q4 proposal",
    destination_assignment_id: "asgn_drafting",
    destination_session_key: "websocket:acme-drafting",
    destination_label: "Drafting",
    role: "writing",
    instruction: "Continue drafting the cost breakdown using the RM 22,000 ceiling.",
    source_evidence: [
      {
        kind: "decision",
        entry_id: "ent_d2",
        label: "Budget ceiling RM 22,000 (rev 2)",
        verified: true,
      },
    ],
    model_choice: {
      preset: "strata",
      provider: "lmstudio",
      model: "qwen2.5-32b",
      locality: "local",
      reasoning_effort: null,
      config_fingerprint: "sha256:abc",
      scope: "role_default",
      locality_disclosure: "Context will be sent to Local (lmstudio / qwen2.5-32b).",
      matches_requested_locality: true,
    },
    workspace_scope: {
      folder_path: "/work/acme",
      shared_context_summary: "Outcome objective + Budget decision rev 2 (no unrelated projects)",
      grants_new_access: false,
    },
    fit_rationale: "Drafting is idle on Acme Proposal / Deliver Q4 proposal with compatible scope.",
    warnings: [],
    clarification_prompt: null,
    owner_action_hint: null,
    ...overrides,
  };
}

function makeOverview(): ProjectsOverviewResponse {
  return {
    observed_at: "2026-12-13T11:42:00Z",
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
    projects: [],
    next_cursor: null,
    total_projects: 0,
  };
}

describe("WorkProposalCard", () => {
  afterEach(cleanup);

  it("renders read_only proposal with verified evidence, scope notice, locality disclosure, and zero commit buttons", () => {
    render(
      <WorkProposalCard
        proposal={makeProposal({
          proposal_id: "prop_ro",
          mode: "read_only",
          executable_in_inc3: false,
          instruction: "Summarize current Acme Proposal progress without changing state.",
          model_choice: {
            preset: "default",
            provider: "openai",
            model: "openai/gpt-4o",
            locality: "cloud",
            reasoning_effort: "medium",
            config_fingerprint: "sha256:cloud",
            scope: "this_action",
            locality_disclosure: "Context will be sent to Cloud (openai / openai/gpt-4o).",
            matches_requested_locality: true,
          },
          warnings: ["Draft v3 needs review against rev 2 ceiling."],
        })}
        onOpenChat={vi.fn()}
      />,
    );

    const card = screen.getByTestId("work-proposal-card-prop_ro");
    expect(within(card).getByTestId("work-proposal-mode-badge")).toHaveTextContent("Read-only");
    expect(card).toHaveTextContent("Acme Proposal");
    expect(card).toHaveTextContent("Drafting");
    expect(card).toHaveTextContent("writing");
    expect(card).toHaveTextContent("Budget ceiling RM 22,000 (rev 2)");
    expect(card).toHaveTextContent("Verified");
    expect(within(card).getByTestId("work-proposal-no-new-access")).toHaveTextContent(
      "No new folder access granted",
    );
    expect(within(card).getByTestId("work-proposal-locality-badge")).toHaveTextContent("Cloud");
    expect(within(card).getByTestId("work-proposal-locality-disclosure")).toHaveTextContent(
      "Context will be sent to Cloud (openai / openai/gpt-4o).",
    );
    expect(within(card).getByTestId("work-proposal-warnings")).toHaveTextContent(
      "Draft v3 needs review against rev 2 ceiling.",
    );
    expect(within(card).queryByTestId("work-proposal-confirm-button")).not.toBeInTheDocument();
  });

  it.each([
    ["reuse_idle", "Reuse idle"],
    ["steer_active", "Steer active"],
    ["queue_next_turn", "Next turn"],
    ["start_fresh", "New session"],
  ] as const)(
    "renders %s as suggest-only preview with Open chat and NO send/dispatch button",
    (mode, badgeText) => {
      const onOpenChat = vi.fn();
      render(
        <WorkProposalCard
          proposal={makeProposal({
            proposal_id: `prop_${mode}`,
            mode,
            // Even if malformed true, routed send modes must never expose commit/send in Inc 3.
            executable_in_inc3: true,
            owner_action_hint: { action: "projects.question.resolve" },
          })}
          onOpenChat={onOpenChat}
        />,
      );

      const card = screen.getByTestId(`work-proposal-card-prop_${mode}`);
      expect(within(card).getByTestId("work-proposal-mode-badge")).toHaveTextContent(badgeText);
      expect(within(card).getByTestId("work-proposal-preview-notice")).toHaveTextContent(
        "Suggestion preview (sending disabled in Increment 3)",
      );
      expect(within(card).queryByTestId("work-proposal-confirm-button")).not.toBeInTheDocument();
      expect(within(card).queryByRole("button", { name: /send|dispatch/i })).not.toBeInTheDocument();

      const openChatBtn = within(card).getByTestId("work-proposal-open-chat");
      expect(openChatBtn.className).toContain("min-h-11");
      fireEvent.click(openChatBtn);
      expect(onOpenChat).toHaveBeenCalledWith("websocket:acme-drafting");
    },
  );

  it("renders clarify mode for negative instructions or ambiguity with zero commit actions", () => {
    render(
      <WorkProposalCard
        proposal={makeProposal({
          proposal_id: "prop_clarify",
          mode: "clarify",
          executable_in_inc3: true,
          instruction: null,
          destination_session_key: null,
          destination_label: null,
          clarification_prompt: "You asked not to use RM 25,000. What budget ceiling should be saved instead?",
          owner_action_hint: {
            action: "projects.decision.correct",
            label: "Should never render",
          },
          model_choice: {
            preset: "custom",
            provider: "custom",
            model: "custom-model",
            locality: "unknown",
            reasoning_effort: null,
            config_fingerprint: "sha256:unk",
            scope: "session_default",
            locality_disclosure: "Context will be sent to Unknown (custom / custom-model).",
            matches_requested_locality: false,
          },
        })}
        onOpenChat={vi.fn()}
      />,
    );

    const card = screen.getByTestId("work-proposal-card-prop_clarify");
    expect(within(card).getByTestId("work-proposal-mode-badge")).toHaveTextContent(
      "Needs clarification",
    );
    expect(within(card).getByTestId("work-proposal-clarification")).toHaveTextContent(
      "You asked not to use RM 25,000. What budget ceiling should be saved instead?",
    );
    expect(within(card).getByTestId("work-proposal-locality-badge")).toHaveTextContent("Unknown");
    expect(within(card).getByTestId("work-proposal-locality-mismatch")).toHaveTextContent(
      "Resolved model locality does not match your requested locality constraint.",
    );
    expect(within(card).queryByTestId("work-proposal-confirm-button")).not.toBeInTheDocument();
    expect(within(card).queryByRole("button")).not.toBeInTheDocument();
  });

  it("wires confirm_decision with executable_in_inc3=true to Increment 2 owner handler only on explicit click", async () => {
    let attempts = 0;
    const requestMutation = vi.fn(async (_action, payload) => {
      attempts += 1;
      if (attempts === 1) {
        throw new ApiError(
          503,
          JSON.stringify({ error: "projects_unavailable", detail: "Store busy" }),
        );
      }
      return {
        operation_id: String(payload?.operation_id ?? ""),
        replayed: false,
        question_entry_id: "ent_q1",
        decision_entry_id: "ent_d2",
        decision_subject: "budget_ceiling",
        decision_revision: 2,
        decision_value: "RM 22,000",
        readiness_label: "Budget saved · ready to draft costs",
        dispatched: false,
      } satisfies ResolveQuestionResponse;
    });
    const transport: WebUIMutationTransport = { requestMutation };

    render(
      <WorkProposalCard
        proposal={makeProposal({
          proposal_id: "prop_confirm",
          mode: "confirm_decision",
          executable_in_inc3: true,
          owner_action_hint: {
            action: "projects.question.resolve",
            label: "Confirm & save RM 22,000",
            payload: {
              project_id: "proj_acme",
              question_entry_id: "ent_q1",
              expected_revision: 1,
              answer_value: "RM 22,000",
            },
          },
        })}
        transport={transport}
      />,
    );

    // Never auto-confirms on render.
    expect(requestMutation).not.toHaveBeenCalled();

    const confirmBtn = screen.getByTestId("work-proposal-confirm-button");
    expect(confirmBtn).toHaveTextContent("Confirm & save RM 22,000");
    expect(confirmBtn.className).toContain("min-h-11");

    fireEvent.click(confirmBtn);
    const errorBanner = await screen.findByTestId("work-proposal-confirm-error");
    expect(errorBanner).toHaveTextContent("Store busy");

    fireEvent.click(within(errorBanner).getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(requestMutation).toHaveBeenCalledTimes(2));

    const firstOpId = requestMutation.mock.calls[0]?.[1]?.operation_id;
    const secondOpId = requestMutation.mock.calls[1]?.[1]?.operation_id;
    expect(firstOpId).toBeTruthy();
    expect(secondOpId).toBe(firstOpId);
    expect(requestMutation.mock.calls[1]?.[0]).toBe("projects.question.resolve");
    expect(requestMutation.mock.calls[1]?.[1]).toMatchObject({
      project_id: "proj_acme",
      question_entry_id: "ent_q1",
      expected_revision: 1,
      answer_value: "RM 22,000",
    });

    const receipt = await screen.findByTestId("work-proposal-confirm-receipt");
    expect(receipt).toHaveTextContent("Budget saved · ready to draft costs");
    expect(receipt).toHaveTextContent("Saved only · nothing was auto-sent.");
  });

  it("renders proposals cleanly inside HomeView and hides them when accessRevoked is true", () => {
    const onDismissProposal = vi.fn();
    const proposals = [makeProposal({ proposal_id: "prop_home_1" })];

    const { rerender } = render(
      <HomeView
        overview={makeOverview()}
        isStale={false}
        proposals={proposals}
        onOpenProjects={vi.fn()}
        onOpenChat={vi.fn()}
        onDismissProposal={onDismissProposal}
      />,
    );

    const container = screen.getByTestId("home-work-proposals");
    expect(within(container).getByTestId("work-proposal-card-prop_home_1")).toBeInTheDocument();
    fireEvent.click(within(container).getByRole("button", { name: "Dismiss proposal" }));
    expect(onDismissProposal).toHaveBeenCalledWith("prop_home_1");

    rerender(
      <HomeView
        overview={makeOverview()}
        isStale={false}
        accessRevoked
        proposals={proposals}
        onOpenProjects={vi.fn()}
        onOpenChat={vi.fn()}
      />,
    );
    expect(screen.queryByTestId("home-work-proposals")).not.toBeInTheDocument();
  });
});
