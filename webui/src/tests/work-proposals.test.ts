import { describe, expect, it } from "vitest";
import { extractWorkProposals } from "@/lib/workProposals";
import type { UIMessage } from "@/lib/types";
import type { WorkProposalPayload } from "@/lib/projects-types";

function proposal(id = "prop_1"): WorkProposalPayload {
  return {
    proposal_id: id, presentation_id: null, mode: "reuse_idle", executable_in_inc3: false,
    project_id: "p", project_name: "Project",
    destination_assignment_id: "a", destination_session_key: "websocket:draft", destination_label: "Drafting",
    role: "writing", instruction: "Draft it", source_evidence: [], model_choice: null,
    workspace_scope: { folder_path: null, shared_context_summary: "Project context", grants_new_access: false },
    fit_rationale: "An idle worker", warnings: [], clarification_prompt: null,
  };
}

function message(result: unknown, name = "propose_work_action", phase = "end"): UIMessage {
  return {
    id: "m", role: "tool", kind: "trace", createdAt: 0, content: "Tool activity",
    toolEvents: [{ name, phase, result }],
  };
}
const extract = (messages: UIMessage[]) => extractWorkProposals(messages, "websocket:home", "websocket:home");

describe("extractWorkProposals", () => {
  it.each(["broken{", "[]", "null", "12", '"text"', "{}", JSON.stringify({ proposal_id: "p", mode: "reuse_idle" })])(
    "drops malformed or incomplete JSON %s", result => expect(extract([message(result)])).toEqual([]),
  );
  it.each([
    { workspace_scope: [] }, { model_choice: { preset: "x" } }, { source_evidence: [{}] },
    { warnings: "warning" }, { step_revision: 0 }, { assignment_revision: true },
    { required_inputs: { budget: -1 } }, { expected_origin: { session_key: "websocket:draft" } },
    { workspace_scope: { folder_path: null, shared_context_summary: "", grants_new_access: true } },
  ])("rejects malformed nested fields %j", fields => {
    expect(extract([message(JSON.stringify({ ...proposal(), ...fields }))])).toEqual([]);
  });
  it("accepts old payloads and optional null dispatch fields", () => {
    const old = proposal();
    expect(extract([message(JSON.stringify(old))])).toEqual([old]);
    const nullable = { ...old, step_id: null, step_revision: null, required_inputs: null, expected_origin: null };
    expect(extract([message(nullable)])).toEqual([nullable]);
  });
  it("skips an old confirm_decision card in saved history and keeps the others", () => {
    const retired = {
      ...proposal("retired"), mode: "confirm_decision", outcome_id: "o",
      owner_action_hint: { action: "projects.question.resolve", payload: {} },
    };
    const older = { ...proposal("older"), outcome_id: "o", outcome_objective: "Draft" };
    expect(extract([message(JSON.stringify(retired)), message(older)])).toEqual([older]);
  });
  it("only reads completed proposal tool results in the designated Home chat", () => {
    const p = proposal();
    expect(extract([message(p, "lookup_project_work"), message(p, "propose_work_action", "start"),
      message(p, "propose_work_action", "error"), { ...message(p), role: "assistant", content: JSON.stringify(p) },
      { ...message(p), toolEvents: [{ name: "propose_work_action", phase: "end", result: p, error: "failed" }] },
    ])).toEqual([]);
    expect(extractWorkProposals([message(p)], "websocket:worker", "websocket:home")).toEqual([]);
    expect(extractWorkProposals([message(p)], null, null)).toEqual([]);
  });
  it("uses the latest occurrence per ID and keeps the five most recent distinct proposals", () => {
    const items = Array.from({ length: 7 }, (_, i) => proposal(`p${i}`));
    const updated = { ...items[0], instruction: "Newest instruction" };
    expect(extract([...items.map(p => message(JSON.stringify(p))), message(updated)])).toEqual([
      ...items.slice(3), updated,
    ]);
  });
});
