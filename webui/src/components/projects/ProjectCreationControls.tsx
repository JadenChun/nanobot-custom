import { Folder, Loader2, Plus } from "lucide-react";
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { createProjectOperationId, parseProjectMutationError, projectCreation, type WebUIMutationTransport } from "@/lib/api";
import type { CreationItem, ProjectCreationOptions, ProjectOverviewPayload } from "@/lib/projects-types";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { dispatchButton } from "./DispatchStatusBadge";
import { ProjectActionConfirm } from "./ProjectActionConfirm";

const newSession = "touch-target relative z-[1] -my-1 inline-flex min-h-11 min-w-11 shrink-0 items-center justify-center gap-1.5 rounded-md px-2 text-[12px] font-medium text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50 sm:min-h-8 sm:min-w-8";

/** Starts a session in this project and opens it. Only a choice of folders needs a second click. */
export function NewSessionButton({ project, options, transport, disabled, onRefresh, onOpenChat, onError }: {
  project: ProjectOverviewPayload;
  /** Present once the card's details have loaded. Adds the project's worktrees. */
  options?: ProjectCreationOptions | null;
  transport: WebUIMutationTransport;
  disabled: boolean;
  onRefresh: () => void;
  onOpenChat: (key: string) => void;
  onError: (message: string | null) => void;
}) {
  const { t } = useTranslation();
  const [busy, setBusy] = useState(false);
  const inFlight = useRef(false);
  const trees = (options?.items ?? []).filter(item => item.kind === "worktree" && item.state === "ready"
    && item.worktree_present !== false && item.worktree_launchable !== false && item.destination);
  // The gateway picks its default folder for a project that has none.
  const folders: { path: string; checkout?: string }[] = [
    ...(project.workspace_refs.length ? project.workspace_refs : [""]).map(path => ({ path })),
    ...trees.map(item => ({ path: item.destination!, checkout: item.preview_id })),
  ];

  async function start(folder: (typeof folders)[number]) {
    if (inFlight.current || disabled) return;
    inFlight.current = true;
    setBusy(true);
    onError(null);
    try {
      const draft = await projectCreation(transport, "preview", {
        project_id: project.id, kind: "session", workspace: folder.path,
        ...(folder.checkout ? { checkout_id: folder.checkout } : {}),
      });
      const created = await projectCreation(transport, "confirm", {
        project_id: project.id, preview_id: draft.preview_id, digest: draft.digest,
      });
      if (created.session_key) onOpenChat(created.session_key);
    } catch {
      onError(t("projects.creation.startFailed"));
    } finally {
      inFlight.current = false;
      setBusy(false);
      onRefresh();
    }
  }

  const label = t("projects.creation.sessionIn", { name: project.name });
  const face = <>
    {busy ? <Loader2 className="size-4 animate-spin motion-reduce:animate-none" aria-hidden /> : <Plus className="size-4" aria-hidden />}
    <span className="hidden sm:inline">{t("projects.creation.session")}</span>
  </>;
  if (folders.length === 1) {
    return <button type="button" aria-label={label} aria-busy={busy} disabled={disabled || busy}
      className={newSession} onClick={() => void start(folders[0])}>{face}</button>;
  }
  return <DropdownMenu modal={false}>
    <DropdownMenuTrigger aria-label={label} aria-busy={busy} disabled={disabled || busy} className={newSession}>{face}</DropdownMenuTrigger>
    <DropdownMenuContent align="end" className="w-72 max-w-[calc(100vw-2rem)]">
      {folders.map(folder => <DropdownMenuItem key={folder.path} textValue={folder.path}
        className="min-h-11 sm:min-h-8" onSelect={() => void start(folder)}>
        <Folder className="mr-2 size-4 shrink-0 text-muted-foreground" aria-hidden />
        <span className="min-w-0">
          <span className="block">{folder.path.split(/[\\/]/).filter(Boolean).pop() ?? folder.path}</span>
          <span className="block break-all text-[12px] leading-snug text-muted-foreground">{folder.path}</span>
        </span>
      </DropdownMenuItem>)}
    </DropdownMenuContent>
  </DropdownMenu>;
}

/** Unfinished launches and existing worktrees. Renders nothing for most projects. */
export function ProjectCreationControls({ project, options, transport, onRefresh, onOpenChat, stale }: {
  project: ProjectOverviewPayload;
  options: ProjectCreationOptions;
  transport: WebUIMutationTransport;
  onRefresh: () => void;
  onOpenChat: (key: string) => void;
  stale: boolean;
}) {
  const { t } = useTranslation();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [done, setDone] = useState("");
  const [removal, setRemoval] = useState<{ item: CreationItem; operationId: string } | null>(null);
  const removalIds = useRef(new Map<string, string>());
  const [dirty, setDirty] = useState<{ path: string; files: string[]; total: number } | null>(null);
  const [exit, setExit] = useState<{ item: CreationItem; step: "abandon" | "discard" } | null>(null);
  const trees = options.items.filter(item => item.kind === "worktree" && item.state === "ready"
    && item.worktree_present !== false);
  const disabled = stale || busy || project.archived;

  function reset() {
    setExit(null);
    setRemoval(null);
    setDirty(null);
    setError("");
    setDone("");
  }

  async function send(step: "reconcile" | "abandon" | "discard" | "remove", data: Record<string, unknown>) {
    const ownerExit = step === "abandon" || step === "discard" || step === "remove";
    if (ownerExit ? busy : disabled) return;
    setBusy(true);
    setDirty(null);
    setError("");
    setDone("");
    try {
      await projectCreation(transport, step, { project_id: project.id, ...data });
      reset();
      setDone(t(step === "remove" ? "projects.creation.removed"
        : ownerExit ? "projects.creation.exitDone" : "projects.creation.done"));
    } catch (reason) {
      const parsed = parseProjectMutationError(reason);
      const details = parsed?.details;
      if (parsed?.code === "worktree_dirty" && details && typeof details.path === "string"
        && Array.isArray(details.files) && typeof details.total === "number") {
        setDirty({ path: details.path, total: details.total,
          files: details.files.filter((file): file is string => typeof file === "string") });
      } else {
        setError(parsed?.code === "launch_held" ? t("projects.creation.checkStatus")
          : parsed?.code === "worktree_in_use" ? t("projects.creation.inUse")
          : parsed?.code === "worktree_unverified" ? t("projects.creation.unverified")
          : reason instanceof Error ? reason.message : t("projects.dispatch.failed"));
      }
      setExit(null);
      setRemoval(null);
    } finally {
      setBusy(false);
      onRefresh();
    }
  }

  function receipt(item: CreationItem) {
    const pending = item.state === "pending";
    const abandoned = item.allocation === "abandoned";
    const failed = item.state === "failed";
    const canAbandon = item.kind === "session"
      && (item.allocation === "reserved" || item.allocation === "unknown");
    const canDiscard = item.kind === "worktree" && (pending || failed);
    return <div key={item.preview_id} className="space-y-2 break-words rounded-md border border-border p-3">
      {(abandoned || failed) && <p role="status" className="font-medium">
        {t(abandoned ? "projects.creation.abandoned" : "projects.creation.failed")}
      </p>}
      {pending && !abandoned && <p role="status" className="font-medium">
        {item.allocation === "allocated" ? t("projects.creation.allocated") : t("projects.creation.pending")}
      </p>}
      {item.kind === "worktree" ? <>
        <strong>{item.branch}</strong>
        <p className="break-all">{item.workspace} · {item.base} → {item.destination}</p>
        <p>{t("projects.creation.notice")}</p>
        <details><summary className="cursor-pointer">{t("projects.creation.review")}</summary>
          <p>{item.notice}</p>
        </details>
      </> : <>
        <strong>{[item.title, item.role].filter(Boolean).join(" · ")}</strong>
        <p>{project.outcomes.find(o => o.id === item.outcome_id)?.objective
          ?? item.outcome_id ?? t("projects.assignments.projectLevel")}</p>
        <p className="break-all">{t("projects.creation.sandbox", { workspace: item.workspace })}</p>
        <p>{[item.preset, item.model, item.effort].filter(Boolean).join(" · ")}</p>
        {item.replaces && <p className="break-all">{t("projects.creation.replace")} · {item.replaces}</p>}
      </>}
      <div className="flex flex-wrap gap-2">
        {pending && !abandoned && <button type="button" className={dispatchButton} disabled={disabled}
          onClick={() => void send("reconcile", { preview_id: item.preview_id, digest: item.digest })}>
          {t("projects.creation.checkStatus")}
        </button>}
        {(canAbandon || canDiscard) && <button type="button" className={dispatchButton} disabled={busy}
          onClick={() => setExit({ item, step: canAbandon ? "abandon" : "discard" })}>
          {t(canAbandon ? "projects.creation.abandon" : "projects.creation.discard")}
        </button>}
        {item.session_key && <button type="button" className={dispatchButton}
          onClick={() => onOpenChat(item.session_key!)}>{t("projects.actions.openChat")}</button>}
      </div>
    </div>;
  }

  return <div className="min-w-0 space-y-2 text-xs empty:hidden">
    {options.items.filter(item => item.state === "pending" || item.state === "failed").map(receipt)}
    {trees.filter(item => item.worktree_removable).map(item => <div key={item.preview_id}
      className="min-w-0 space-y-2 rounded-md border border-border p-3 [overflow-wrap:anywhere]">
      <p>{item.worktree_path}</p>
      <button type="button" className={dispatchButton} disabled={stale || busy}
        onClick={() => {
          setError("");
          setDirty(null);
          const key = JSON.stringify([project.id, item.preview_id, item.digest]);
          const operationId = removalIds.current.get(key) ?? createProjectOperationId("worktree_remove");
          removalIds.current.set(key, operationId);
          setRemoval({ item, operationId });
        }}>{t("projects.creation.remove")}</button>
    </div>)}
    <ProjectActionConfirm open={removal !== null} destructive busy={busy}
      title={t("projects.creation.remove")}
      description={t("projects.creation.removeHint", {
        path: removal?.item.worktree_path, branch: removal?.item.worktree_branch,
      })}
      confirmLabel={t("projects.creation.remove")} keepLabel={t("projects.outcomes.cancel")}
      changed={stale || (removal !== null && !options.items.some(item =>
        item.preview_id === removal.item.preview_id && item.digest === removal.item.digest
        && item.worktree_removable))}
      onCancel={() => { if (!busy) setRemoval(null); }}
      onConfirm={() => { if (removal) void send("remove", {
        preview_id: removal.item.preview_id, digest: removal.item.digest, operation_id: removal.operationId,
      }); }} />
    {exit && <div role="group" aria-label={t("projects.creation.confirmExit")} className="space-y-2 rounded-md border border-border p-3">
      <p>{t(exit.step === "abandon" ? "projects.creation.abandonHint" : "projects.creation.discardHint")}</p>
      <div className="flex flex-wrap gap-2">
        <button type="button" className={dispatchButton} disabled={busy} onClick={() => void send(exit.step, {
          preview_id: exit.item.preview_id, digest: exit.item.digest,
        })}>{t(exit.step === "abandon" ? "projects.creation.confirmAbandon" : "projects.creation.confirmDiscard")}</button>
        <button type="button" className={dispatchButton} disabled={busy} onClick={() => setExit(null)}>
          {t("projects.outcomes.cancel")}
        </button>
      </div>
    </div>}
    {dirty && <div role="alert" className="min-w-0 space-y-1 text-destructive [overflow-wrap:anywhere]">
      <p>{t("projects.creation.dirtyHint", { path: dirty.path })}</p>
      <ul className="list-inside list-disc">{dirty.files.map(file => <li key={file}>{file}</li>)}</ul>
      {dirty.total > dirty.files.length && <p>{t("projects.creation.dirtyMore", { count: dirty.total - dirty.files.length })}</p>}
    </div>}
    {error && <p role="alert" className="break-words text-destructive">{error}</p>}
    {done && <p role="status">{done}</p>}
  </div>;
}
