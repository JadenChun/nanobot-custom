import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { WorkMonitor } from "@/components/home/WorkMonitor";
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

  it("keeps an assigned owner question visible when the overview contains work proposals", () => {
    const question = {
      id: "att_budget",
      kind: "question" as const,
      project_id: "proj_acme",
      project_name: "Acme",
      outcome_id: "out_1",
      assignment_id: "asgn_drafting",
      session_key: "websocket:acme-drafting",
      chat_id: "acme-drafting",
      title: "Budget choice",
      prompt: "Choose a budget",
      created_at: "2026-12-13T11:00:00Z",
      approval_target: null,
      question_entry_id: "entry_budget",
      question_revision: 1,
      choices: [{ id: "opt_1", label: "RM 25,000", value: "RM 25,000" }],
      allow_custom_answer: true,
    };
    render(
      <HomeView
        overview={{ ...makeOverview(), needs_attention_count: 1, top_attention: question, work_proposals: [] }}
        isStale={false}
        transport={{ requestMutation: vi.fn() }}
        onOpenChat={vi.fn()}
      />,
    );

    expect(screen.getByTestId("home-work-question-card")).toBeVisible();
    expect(screen.getByRole("button", { name: "RM 25,000" })).toBeEnabled();
  });

  it.each(["Start anyway", "Retry"])("offers %s for shared work without a dispatch error", async name => {
    const requestMutation = vi.fn().mockResolvedValue({});
    const proposal = makeProposal({
      managed: true, mode: "start_fresh", workspace_conflict: { label: "Editing", scope: "scope" },
    });
    render(<WorkMonitor layout="rail" transport={{ requestMutation }} stale={false}
      overview={{ ...makeOverview(), work_proposals: [proposal] }} onOpenChat={vi.fn()} />);
    expect(screen.getByText(/Editing may also write/)).toBeVisible();
    expect(screen.queryByText(/Cannot dispatch/)).toBeNull();
    expect(screen.getByRole("button", { name: "Start anyway" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Retry" })).toBeEnabled();
    expect(requestMutation).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name }));
    await waitFor(() => expect(requestMutation).toHaveBeenCalledTimes(1));
    expect(requestMutation.mock.calls[0][1].decision).toBe(name === "Retry" ? "retry" : "override:scope");
  });

  it("allows dismissing pending and stale proposals directly from WorkMonitor", async () => {
    const requestMutation = vi.fn().mockResolvedValue({});
    const onRefresh = vi.fn();
    const proposal = makeProposal({
      proposal_id: "prop_old",
      managed: true,
      mode: "start_fresh",
      step_id: "step_old",
      assignment_revision: 999,
    });
    const overview = makeOverview();
    const staleOverview = {
      ...overview,
      work_proposals: [proposal],
    };
    render(<WorkMonitor layout="rail" transport={{ requestMutation }} stale={false}
      overview={staleOverview} onOpenChat={vi.fn()} onRefresh={onRefresh} />);
    const dismissButton = screen.getByRole("button", { name: "Dismiss proposal" });
    expect(dismissButton).toBeEnabled();
    expect(screen.queryByRole("button", { name: "Accept" })).toBeNull();
    fireEvent.click(dismissButton);
    await waitFor(() => expect(requestMutation).toHaveBeenCalledTimes(1));
    expect(requestMutation).toHaveBeenCalledWith(
      "projects.dispatch.confirm",
      {
        project_id: proposal.project_id,
        proposal_id: "prop_old",
        decision: "dismiss",
        operation_id: "dismiss_prop_old",
      },
      expect.any(Number),
    );
    expect(onRefresh).toHaveBeenCalled();
  });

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

  it.each(["Inspect retry behavior.", undefined])(
    "keeps the full prompt optional with work summary %s",
    async (work_summary) => {
      const instruction = "Review the retry policy.\nReport the failure cases.";
      const base = makeProposal();
      const proposal = makeProposal({
        managed: true, work_summary, instruction,
        destination_label: "Continue in existing session",
        workspace_scope: { ...base.workspace_scope, folder_path: "Studio" },
        model_choice: { ...base.model_choice!, model: "o4-mini", reasoning_effort: "medium" },
      });
      render(<WorkProposalCard proposal={proposal} transport={{ requestMutation: vi.fn() }} />);
      if (work_summary) expect(screen.getByText(work_summary)).toBeVisible();
      expect(screen.getAllByText("Continue in existing session")[0]).toBeVisible();
      expect(screen.getByText("Studio")).toBeVisible();
      expect(screen.getByText(/o4-mini/)).toBeVisible();
      expect(screen.getByText(/medium/i)).toBeVisible();
      expect(screen.getByRole("button", { name: "Accept" })).toBeEnabled();
      expect(screen.queryByText(/Review the retry policy/)).toBeNull();
      const trigger = screen.getByRole("button", { name: "Full prompt" });
      fireEvent.click(trigger);
      const dialog = screen.getByRole("dialog", { name: "Full prompt" });
      const prompt = within(dialog).getByText(/Review the retry policy/);
      expect(prompt).toBeVisible();
      expect(prompt.textContent).toBe(instruction);
      expect(within(dialog).queryByRole("button", { name: "Accept" })).toBeNull();
      if (work_summary) fireEvent.click(within(dialog).getByRole("button", { name: "Close" }));
      else fireEvent.keyDown(dialog, { key: "Escape" });
      await waitFor(() => expect(trigger).toHaveFocus());
      expect(screen.queryByRole("dialog")).toBeNull();
      expect(screen.queryByText(/Review the retry policy/)).toBeNull();
      expect(screen.getByRole("button", { name: "Accept" })).toBeEnabled();
    },
  );

  it.each([
    ["reuse_idle", "Continue in existing session"],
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

describe("confirmed dispatch", () => {
  afterEach(cleanup);
  const capabilities = { start: true, steer: false, next_turn: false };
  const proposal = makeProposal({
    step_id: "cost", step_revision: 1, assignment_revision: 2,
    required_inputs: { budget_ceiling: 2 },
    expected_origin: {
      session_key: "websocket:acme-drafting", generation: 1, store_identity: "store", incarnation: "inc",
    },
  });

  it.each([
    ["reuse_idle", "start", "Send to Drafting"],
    ["steer_active", "steer", "Send guidance"],
    ["queue_next_turn", "next_turn", "Queue next turn"],
  ] as const)("gates %s independently", (mode, wire, name) => {
    const requestMutation = vi.fn(() => new Promise<never>(() => {}));
    const props = {
      proposal: { ...proposal, mode, target_run_id: "r", target_turn_id: "t", predecessor_turn_id: "p" },
      transport: { requestMutation },
    };
    const view = render(<WorkProposalCard {...props}
      dispatchCapabilities={{ start: true, steer: true, next_turn: true, [wire]: false }} />);
    expect(screen.getByTestId("work-proposal-preview-notice")).toBeVisible();
    expect(screen.queryByRole("button", { name })).toBeNull();
    view.rerender(<WorkProposalCard {...props}
      dispatchCapabilities={{ start: false, steer: false, next_turn: false, [wire]: true }} />);
    expect(screen.getByText("Ready")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name }));
    expect(screen.getByText("Send pending")).toBeVisible();
    expect(requestMutation).toHaveBeenCalledWith("projects.dispatch.confirm", expect.objectContaining({
      mode: wire, expected_origin: proposal.expected_origin, required_inputs: proposal.required_inputs,
      model_binding: {
        preset: "strata", provider: "lmstudio", model: "qwen2.5-32b", locality: "local",
        reasoning_effort: null, config_fingerprint: "sha256:abc",
      },
      allow_manual_overlap_override: false,
    }), expect.any(Number));
  });

  it("keeps incomplete proposals in preview", () => {
    render(<WorkProposalCard proposal={makeProposal()} transport={{ requestMutation: vi.fn() }}
      dispatchCapabilities={capabilities} />);
    expect(screen.getByTestId("work-proposal-preview-notice")).toBeVisible();
  });

  it("retries an uncertain send with the original ID and shows the receipt", async () => {
    const response = {
      action_id: "act", mode: "start", status: "authorized", destination_label: "Drafting",
      model_label: "strata (Local)", delivery_label: "Start authorized · awaiting worker",
    };
    const requestMutation = vi.fn().mockRejectedValueOnce(new Error("timeout")).mockResolvedValue(response);
    const callback = vi.fn();
    render(<WorkProposalCard proposal={proposal} dispatchCapabilities={capabilities}
      transport={{ requestMutation }} onDispatchConfirmed={callback} />);
    fireEvent.click(screen.getByText("Send to Drafting"));
    await screen.findByText("Delivery unconfirmed");
    fireEvent.click(screen.getByText("Send to Drafting"));
    await screen.findByText(response.delivery_label);
    expect(callback).toHaveBeenCalledWith(response);
    expect(requestMutation.mock.calls[0][1].operation_id).toMatch(/^op_/);
    expect(requestMutation.mock.calls[0]).toEqual(requestMutation.mock.calls[1]);
  });

  it.each([
    ["stale_required_input", "Held · Required information changed"],
    ["duplicate_step_claim", "Another device already claimed this step."],
    ["worker_busy", "Worker busy"],
    ["capacity_exceeded", "Delivery capacity reached"],
    ["checkout_overlap_refused", "Writable checkouts may overlap"],
  ])("reports %s inline without overriding", async (error, message) => {
    const requestMutation = vi.fn().mockRejectedValue({ status: 409, error });
    render(<WorkProposalCard proposal={proposal} dispatchCapabilities={capabilities}
      transport={{ requestMutation }} />);
    fireEvent.click(screen.getByText("Send to Drafting"));
    expect(await screen.findByRole("alert")).toHaveTextContent(message);
    expect(screen.queryByText("Confirm send despite overlap")).toBeNull();
  });

  it.each([
    ["Held · model changed", "Held · model changed"],
    ["Held · workspace changed", "Held · workspace changed"],
    ["Held · secret_subject changed", "Held · Required information changed"],
  ])("shows a safe changed-subject label from a dispatch error (%s)", async (detail, label) => {
    const requestMutation = vi.fn().mockRejectedValue({ status: 409, error: "stale_required_input", detail });
    render(<WorkProposalCard proposal={proposal} dispatchCapabilities={capabilities}
      transport={{ requestMutation }} />);
    fireEvent.click(screen.getByText("Send to Drafting"));
    expect(await screen.findByRole("alert")).toHaveTextContent(label);
    expect(screen.queryByText(/stale_required_input|secret_subject/)).toBeNull();
  });

  it("keeps the operation through disconnect and yields to refreshed status", async () => {
    const requestMutation = vi.fn().mockRejectedValue(new Error("timeout"));
    const props = { proposal, dispatchCapabilities: capabilities, transport: { requestMutation } };
    const view = render(<WorkProposalCard {...props} />);
    fireEvent.click(screen.getByText("Send to Drafting"));
    await screen.findByText("Delivery unconfirmed");
    view.rerender(<WorkProposalCard {...props} transport={null} isStale />);
    expect(screen.queryByText("Send to Drafting")).toBeNull();
    view.rerender(<WorkProposalCard {...props} />);
    fireEvent.click(screen.getByText("Send to Drafting"));
    await screen.findByText("Delivery unconfirmed");
    expect(requestMutation.mock.calls[0]).toEqual(requestMutation.mock.calls[1]);
    view.rerender(<WorkProposalCard {...props} activeDispatches={[{
      operation_id: requestMutation.mock.calls[0][1].operation_id,
      action_id: "act", project_id: "proj_acme", assignment_id: "asgn_drafting",
      session_key: "websocket:acme-drafting", mode: "start", status: "claimed",
      delivery_label: "Send pending", hold_reason: null, review_flagged: false,
      destination_label: "Drafting", model_label: "strata (Local)", receipt: null,
      overlap_warning: null, replayed: false,
    }]} />);
    view.rerender(<WorkProposalCard {...props} activeDispatches={[]} />);
    expect(screen.queryByText("Send to Drafting")).toBeNull();
    expect(screen.queryByText("Delivery unconfirmed")).toBeNull();
  });

  it("requires explicit permission and a new intent to override overlap", async () => {
    const requestMutation = vi.fn().mockRejectedValue({
      status: 409, error: "checkout_overlap_refused", details: { allow_manual_overlap_override: true },
    });
    render(<WorkProposalCard proposal={proposal} dispatchCapabilities={capabilities}
      transport={{ requestMutation }} />);
    fireEvent.click(screen.getByText("Send to Drafting"));
    fireEvent.click(await screen.findByText("Confirm send despite overlap"));
    await screen.findByRole("alert");
    const [first, second] = requestMutation.mock.calls;
    expect(second[1].operation_id).not.toBe(first[1].operation_id);
    expect(second[1].allow_manual_overlap_override).toBe(true);
  });
});
