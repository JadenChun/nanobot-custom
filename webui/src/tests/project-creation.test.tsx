import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { ProjectCreationControls } from "@/components/projects/ProjectCreationControls";
import type { CreationItem, ProjectOverviewPayload } from "@/lib/projects-types";

const project: ProjectOverviewPayload = {
  id: "p", name: "Acme", purpose: "", summary: "", archived: false, revision: 1,
  workspace_refs: ["/repo"], project_sessions: [], outcomes: [], attention_items: [],
  counts: { active_runs: 0, needs_attention: 0, open_outcomes: 0, accepted_outcomes: 0, cancelled_outcomes: 0 },
};
const view: CreationItem = {
  kind: "worktree", workspace: "/repo", preview_id: "tree", state: "preview", digest: "abc",
  destination: "/repo-review", branch: "review", base: "abc123", notice: "Shared refs",
};
const options = { roots: ["/repo"], presets: ["default"], items: [] };
afterEach(cleanup);

it("only confirms the displayed Git preview and never starts a session", async () => {
  const requestMutation = vi.fn().mockResolvedValueOnce(view).mockResolvedValueOnce({ ...view, state: "ready" });
  const refresh = vi.fn();
  render(<ProjectCreationControls project={project} options={options} transport={{ requestMutation }}
    onOpenChat={vi.fn()} onRefresh={refresh} stale={false} />);
  fireEvent.click(screen.getByText("Create Git worktree"));
  fireEvent.change(screen.getByLabelText("New branch"), { target: { value: "review" } });
  fireEvent.click(screen.getByText("Review"));
  await screen.findByText("Shared refs");
  expect(requestMutation).toHaveBeenCalledTimes(1);
  expect(requestMutation.mock.calls[0][0]).toBe("projects.creation.preview");
  fireEvent.click(screen.getByText("Confirm creation"));
  await waitFor(() => expect(refresh).toHaveBeenCalledOnce());
  expect(requestMutation.mock.calls[1]).toEqual(["projects.creation.confirm",
    { operation_id: expect.any(String), project_id: "p", preview_id: "tree", digest: "abc" }, expect.any(Number)]);
  expect(requestMutation).toHaveBeenCalledTimes(2);
});

it("keeps a recovered request inert until an explicit reconciliation", async () => {
  const requestMutation = vi.fn().mockResolvedValue({ ...view, state: "ready" });
  const props = { project, transport: { requestMutation }, onRefresh: vi.fn(), onOpenChat: vi.fn(),
    options: { ...options, items: [{ ...view, state: "pending" as const }] } };
  const page = render(<ProjectCreationControls {...props} stale />);
  expect(screen.getByText("Reconcile")).toBeDisabled();
  page.rerender(<ProjectCreationControls {...props} stale={false} />);
  expect(requestMutation).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText("Reconcile"));
  await waitFor(() => expect(props.onRefresh).toHaveBeenCalledOnce());
  expect(requestMutation.mock.calls[0][0]).toBe("projects.creation.reconcile");
});

it("requires separate folder authorization after creating a checkout", async () => {
  const requestMutation = vi.fn().mockResolvedValue({
    kind: "session", title: "Draft", role: "Writer", workspace: view.destination,
  });
  render(<ProjectCreationControls project={project}
    options={{ ...options, items: [{ ...view, state: "ready" }] }}
    transport={{ requestMutation }} onOpenChat={vi.fn()} onRefresh={vi.fn()} stale={false} />);
  fireEvent.click(screen.getByText("New session"));
  fireEvent.change(screen.getByLabelText("Working folder"), { target: { value: view.destination } });
  fireEvent.change(screen.getByLabelText("Session title"), { target: { value: "Draft" } });
  fireEvent.change(screen.getByLabelText("Role"), { target: { value: "Writer" } });
  fireEvent.click(screen.getByText("Review"));
  await screen.findByText("Sandbox · /repo-review");
  expect(requestMutation.mock.calls[0][1]).toMatchObject({
    checkout_id: "tree", workspace: view.destination, role: "Writer", title: "Draft", kind: "session",
  });
  expect(requestMutation).toHaveBeenCalledTimes(1);
});
