import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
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
  expect(screen.getByText("Check creation status")).toBeDisabled();
  page.rerender(<ProjectCreationControls {...props} stale={false} />);
  expect(requestMutation).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText("Check creation status"));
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

it.each(["reserved", "unknown"] as const)("confirms abandonment of a %s launch even on a stale archived project", async allocation => {
  const item: CreationItem = { ...view, kind: "session", state: "pending", allocation, title: "Draft" };
  const requestMutation = vi.fn().mockResolvedValue({ ...item, allocation: "abandoned" });
  const refresh = vi.fn();
  const props = { project: { ...project, archived: true }, options: { ...options, items: [item] },
    transport: { requestMutation }, onOpenChat: vi.fn(), onRefresh: refresh, stale: true };
  const page = render(<ProjectCreationControls {...props} />);
  const abandon = screen.getByRole("button", { name: "Abandon launch" });
  expect(abandon).toBeEnabled();
  expect(abandon).toHaveClass("min-h-11", "min-w-11");
  fireEvent.click(abandon);
  expect(requestMutation).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
  expect(requestMutation).not.toHaveBeenCalled();
  fireEvent.click(abandon);
  fireEvent.click(screen.getByRole("button", { name: "Confirm abandon" }));
  await waitFor(() => expect(refresh).toHaveBeenCalledOnce());
  expect(requestMutation).toHaveBeenCalledOnce();
  expect(requestMutation).toHaveBeenCalledWith("projects.launch.abandon", {
    project_id: "p", preview_id: "tree", digest: "abc", operation_id: expect.any(String),
  }, expect.any(Number));
  page.rerender(<ProjectCreationControls {...props} options={{ ...options, items: [{ ...item, allocation: "abandoned" }] }} />);
  expect(screen.getByText("Abandoned")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Abandon launch" })).not.toBeInTheDocument();
  expect(requestMutation).toHaveBeenCalledOnce();
});

it.each(["pending", "failed"] as const)("confirms discard of a %s preview, then refreshes", async state => {
  const item = { ...view, state };
  const requestMutation = vi.fn().mockResolvedValue({ ...item, state: "discarded" });
  const refresh = vi.fn();
  render(<ProjectCreationControls project={{ ...project, archived: true }} options={{ ...options, items: [item] }}
    transport={{ requestMutation }} onOpenChat={vi.fn()} onRefresh={refresh} stale />);
  if (state === "failed") expect(screen.getByText("Failed")).toBeInTheDocument();
  const discard = screen.getByRole("button", { name: "Discard" });
  expect(discard).toBeEnabled();
  expect(discard).toHaveClass("min-h-11", "min-w-11");
  fireEvent.click(discard);
  expect(requestMutation).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Confirm discard" }));
  await waitFor(() => expect(refresh).toHaveBeenCalledOnce());
  expect(requestMutation).toHaveBeenCalledOnce();
  expect(requestMutation).toHaveBeenCalledWith("projects.worktree.discard", {
    project_id: "p", preview_id: "tree", digest: "abc", operation_id: expect.any(String),
  }, expect.any(Number));
});

it("shows creation-status guidance for launch_held and never retries automatically", async () => {
  const { ProjectMutationError } = await import("@/lib/api");
  const requestMutation = vi.fn().mockRejectedValue(new ProjectMutationError(409, "launch_held", "internal hold reason"));
  const refresh = vi.fn();
  const item: CreationItem = { ...view, kind: "session", state: "pending", allocation: "unknown" };
  const props = { project, options: { ...options, items: [item] }, transport: { requestMutation },
    onOpenChat: vi.fn(), onRefresh: refresh, stale: false };
  const page = render(<ProjectCreationControls {...props} />);
  fireEvent.click(screen.getByRole("button", { name: "Check creation status" }));
  await screen.findByText("Check creation status");
  expect(refresh).toHaveBeenCalledOnce();
  page.rerender(<ProjectCreationControls {...props} />);
  fireEvent(window, new Event("focus"));
  expect(requestMutation).toHaveBeenCalledOnce();
});

it("translates every recovery string in all ten locales", async () => {
  const { resources } = await import("@/i18n");
  const keys = ["abandon", "discard", "abandoned", "failed", "checkStatus", "confirmExit", "abandonHint",
    "discardHint", "confirmAbandon", "confirmDiscard", "exitDone", "remove", "removed", "removeHint",
    "dirtyHint", "dirtyMore", "inUse", "unverified"] as const;
  expect(Object.keys(resources)).toHaveLength(10);
  for (const [locale, resource] of Object.entries(resources)) {
    for (const key of keys) {
      const value = resource.common.projects.creation[key];
      expect(value.trim(), `${locale}.${key}`).not.toBe("");
      if (locale !== "en") expect(value, `${locale}.${key}`).not.toBe(resources.en.common.projects.creation[key]);
    }
  }
});


it.each([false, true])("shows removal only for removable worktrees (%s)", removable => {
  const item: CreationItem = { ...view, state: "ready", worktree_present: true,
    worktree_removable: removable, worktree_path: "/repo-review", worktree_branch: "review" };
  render(<ProjectCreationControls project={project} options={{ ...options, items: [item] }}
    transport={{ requestMutation: vi.fn() }} onOpenChat={vi.fn()} onRefresh={vi.fn()} stale={false} />);
  expect(screen.queryByRole("button", { name: "Remove worktree" }) !== null).toBe(removable);
});

it("keeps an older-revision worktree removable but out of the launch folder list", () => {
  const item: CreationItem = { ...view, state: "ready", worktree_present: true, worktree_removable: true,
    worktree_launchable: false, worktree_path: "/repo-review", worktree_branch: "review" };
  render(<ProjectCreationControls project={project} options={{ ...options, items: [item] }}
    transport={{ requestMutation: vi.fn() }} onOpenChat={vi.fn()} onRefresh={vi.fn()} stale={false} />);
  expect(screen.getByRole("button", { name: "Remove worktree" })).toBeEnabled();
  fireEvent.click(screen.getByText("New session"));
  const folders = Array.from((screen.getByLabelText("Working folder") as HTMLSelectElement).options)
    .map(option => option.value);
  expect(folders).not.toContain("/repo-review");
});

it("confirms worktree removal once with branch and ignored-file disclosures", async () => {
  let resolve: (result: unknown) => void = () => {};
  const requestMutation = vi.fn().mockImplementation(() => new Promise(done => { resolve = done; }));
  const refresh = vi.fn();
  const item: CreationItem = { ...view, state: "ready", worktree_present: true,
    worktree_removable: true, worktree_path: "/repo-review", worktree_branch: "review" };
  render(<ProjectCreationControls project={project} options={{ ...options, items: [item] }}
    transport={{ requestMutation }} onOpenChat={vi.fn()} onRefresh={refresh} stale={false} />);
  const remove = screen.getByRole("button", { name: "Remove worktree" });
  expect(remove).toHaveClass("min-h-11", "min-w-11");
  fireEvent.click(remove);
  const dialog = screen.getByRole("alertdialog");
  expect(within(dialog).getByText("/repo-review — The branch review is kept. Files git ignores, such as build output, are deleted with it.")).toHaveClass("[overflow-wrap:anywhere]");
  expect(requestMutation).not.toHaveBeenCalled();
  const confirm = within(dialog).getByRole("button", { name: "Remove worktree" });
  fireEvent.click(confirm);
  fireEvent.click(confirm);
  expect(confirm).toBeDisabled();
  expect(requestMutation).toHaveBeenCalledOnce();
  expect(requestMutation).toHaveBeenCalledWith("projects.worktree.remove", {
    project_id: "p", preview_id: "tree", digest: "abc", operation_id: expect.stringMatching(/^worktree_remove_/),
  }, expect.any(Number));
  resolve({ ...item, worktree: "removed" });
  await screen.findByText("Worktree removed.");
  expect(refresh).toHaveBeenCalledOnce();
});

it("renders a dirty refusal with its path, files and remaining count", async () => {
  const { ProjectMutationError } = await import("@/lib/api");
  const requestMutation = vi.fn().mockRejectedValue(new ProjectMutationError(409, "worktree_dirty", "dirty", {
    path: "/long/worktree/path", files: ["modified.txt", "untracked.txt"], total: 53,
  }));
  const item: CreationItem = { ...view, state: "ready", worktree_present: true,
    worktree_removable: true, worktree_path: "/long/worktree/path", worktree_branch: "review" };
  render(<ProjectCreationControls project={project} options={{ ...options, items: [item] }}
    transport={{ requestMutation }} onOpenChat={vi.fn()} onRefresh={vi.fn()} stale={false} />);
  fireEvent.click(screen.getByRole("button", { name: "Remove worktree" }));
  fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Remove worktree" }));
  const alert = await screen.findByRole("alert");
  expect(alert).toHaveClass("[overflow-wrap:anywhere]");
  expect(within(alert).getByText("Uncommitted files in /long/worktree/path. Commit, move or delete them and try again.")).toBeInTheDocument();
  expect(within(alert).getByText("modified.txt")).toBeInTheDocument();
  expect(within(alert).getByText("untracked.txt")).toBeInTheDocument();
  expect(within(alert).getByText("and 51 more")).toBeInTheDocument();
  expect(requestMutation).toHaveBeenCalledOnce();
});

it("invalidates a removal confirmation when fresh detail shows an active assignment", () => {
  const requestMutation = vi.fn();
  const item: CreationItem = { ...view, state: "ready", worktree_present: true,
    worktree_removable: true, worktree_path: "/repo-review", worktree_branch: "review" };
  const props = { project, transport: { requestMutation }, onOpenChat: vi.fn(), onRefresh: vi.fn(), stale: false };
  const page = render(<ProjectCreationControls {...props} options={{ ...options, items: [item] }} />);
  fireEvent.click(screen.getByRole("button", { name: "Remove worktree" }));
  page.rerender(<ProjectCreationControls {...props} options={{ ...options, items: [{ ...item, worktree_removable: false }] }} />);
  expect(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Remove worktree" })).toBeDisabled();
  expect(requestMutation).not.toHaveBeenCalled();
});


it("keeps the same removal operation ID after a lost reply", async () => {
  const requestMutation = vi.fn().mockRejectedValueOnce(new Error("Reply lost"))
    .mockResolvedValueOnce({ worktree: "removed" });
  const item: CreationItem = { ...view, state: "ready", worktree_present: true,
    worktree_removable: true, worktree_path: "/repo-review", worktree_branch: "review" };
  render(<ProjectCreationControls project={project} options={{ ...options, items: [item] }}
    transport={{ requestMutation }} onOpenChat={vi.fn()} onRefresh={vi.fn()} stale={false} />);
  fireEvent.click(screen.getByRole("button", { name: "Remove worktree" }));
  fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Remove worktree" }));
  await screen.findByText("Reply lost");
  fireEvent.click(screen.getByRole("button", { name: "Remove worktree" }));
  fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Remove worktree" }));
  await screen.findByText("Worktree removed.");
  expect(requestMutation).toHaveBeenCalledTimes(2);
  expect(requestMutation.mock.calls[0][1].operation_id).toBe(requestMutation.mock.calls[1][1].operation_id);
});
