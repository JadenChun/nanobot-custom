import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { createProjectOperationId, parseProjectMutationError, projectCreation, type WebUIMutationTransport } from "@/lib/api";
import type { CreationItem, ProjectCreationOptions, ProjectOverviewPayload } from "@/lib/projects-types";
import { dispatchButton } from "./DispatchStatusBadge";
import { ProjectActionConfirm } from "./ProjectActionConfirm";

const field = "mt-1 block min-h-11 w-full min-w-0 rounded-md border border-border bg-background px-3 text-sm text-foreground";

export function ProjectCreationControls({ project, options, transport, onRefresh, onOpenChat, stale }: {
  project: ProjectOverviewPayload;
  options: ProjectCreationOptions;
  transport: WebUIMutationTransport;
  onRefresh: () => void;
  onOpenChat: (key: string) => void;
  stale: boolean;
}) {
  const { t } = useTranslation();
  const [mode, setMode] = useState<CreationItem["kind"] | null>(null);
  const [preview, setPreview] = useState<CreationItem | null>(null);
  const [replaceId, setReplaceId] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [done, setDone] = useState("");
  const [removal, setRemoval] = useState<{ item: CreationItem; operationId: string } | null>(null);
  const removalIds = useRef(new Map<string, string>());
  const [dirty, setDirty] = useState<{ path: string; files: string[]; total: number } | null>(null);
  const [exit, setExit] = useState<{ item: CreationItem; step: "abandon" | "discard" } | null>(null);
  const sessions = [...project.project_sessions, ...project.outcomes.flatMap(o => o.sessions)];
  const old = sessions.find(s => s.assignment_id === replaceId);
  const trees = options.items.filter(item => item.kind === "worktree" && item.state === "ready"
    && item.worktree_present !== false);
  // Older-revision checkouts stay listed for removal but cannot start a launch.
  const launchTrees = trees.filter(item => item.worktree_launchable !== false);
  const disabled = stale || busy || project.archived;

  function reset(next: typeof mode = null) {
    setMode(next);
    setPreview(null);
    setExit(null);
    setRemoval(null);
    setDirty(null);
    setReplaceId("");
    setError("");
    setDone("");
  }

  async function send(step: "preview" | "confirm" | "reconcile" | "abandon" | "discard" | "remove", data: Record<string, unknown>) {
    const ownerExit = step === "abandon" || step === "discard" || step === "remove";
    if (ownerExit ? busy : disabled) return;
    setBusy(true);
    setDirty(null);
    setError("");
    setDone("");
    try {
      const result = await projectCreation(transport, step, { project_id: project.id, ...data });
      if (step === "preview") setPreview(result);
      else {
        reset();
        setDone(t(step === "remove" ? "projects.creation.removed"
          : ownerExit ? "projects.creation.exitDone" : "projects.creation.done"));
      }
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
      setPreview(null);
      setExit(null);
      setRemoval(null);
    } finally {
      setBusy(false);
      if (step !== "preview") onRefresh();
    }
  }

  function review(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const value = (key: string) => String(data.get(key) ?? "").trim();
    const workspace = value("workspace");
    if (mode === "worktree") {
      void send("preview", { kind: mode, workspace, branch: value("branch") });
    } else if (mode === "session" && (!replaceId || old?.assignment_revision)) {
      void send("preview", {
        kind: mode, workspace, checkout_id: launchTrees.find(item => item.destination === workspace)?.preview_id,
        role: old?.role ?? value("role"), title: value("title"), preset: value("preset"),
        effort: value("effort") || null, outcome_id: old ? old.outcome_id : value("outcome") || null,
        predecessor: old ? {
          assignment_id: old.assignment_id, revision: old.assignment_revision, origin: old.origin,
        } : null,
      });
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
        <strong>{item.title} · {item.role}</strong>
        <p>{project.outcomes.find(o => o.id === item.outcome_id)?.objective
          ?? item.outcome_id ?? t("projects.assignments.projectLevel")}</p>
        <p className="break-all">{t("projects.creation.sandbox", { workspace: item.workspace })}</p>
        <p>{[item.preset, item.model, item.effort].filter(Boolean).join(" · ")}</p>
        {item.replaces && <p className="break-all">{t("projects.creation.replace")} · {item.replaces}</p>}
        {item.state === "preview" && <p>{t("projects.creation.idle")}</p>}
      </>}
      <div className="flex flex-wrap gap-2">
        {!abandoned && !failed && <button type="button" className={dispatchButton} disabled={disabled}
          onClick={() => void send(pending ? "reconcile" : "confirm", {
            preview_id: item.preview_id, digest: item.digest,
          })}>
          {pending ? t("projects.creation.checkStatus") : t("projects.creation.confirm")}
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

  return <div className="min-w-0 space-y-2 text-xs">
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
    {!mode ? <div className="flex flex-wrap gap-2">
      {(["session", "worktree"] as const).map(kind =>
        <button key={kind} type="button" className={dispatchButton} disabled={disabled}
          onClick={() => reset(kind)}>{t(`projects.creation.${kind}`)}</button>)}
    </div> : <>
      {preview ? receipt(preview) : <form onSubmit={review}>
        <fieldset disabled={disabled} className="grid min-w-0 gap-3 sm:grid-cols-2">
          <label className="min-w-0 sm:col-span-2">{t("projects.creation.folder")}
            <select className={field} name="workspace" required>
              {options.roots.map(path => <option key={path}>{path}</option>)}
              {mode === "session" && launchTrees.map(item =>
                <option key={item.preview_id}>{item.destination}</option>)}
            </select>
          </label>
          {mode === "worktree" ? <label>{t("projects.creation.branch")}
            <input name="branch" className={field} required maxLength={64} pattern="[a-zA-Z0-9][a-zA-Z0-9._\-]*" />
          </label> : <>
            <label>{t("projects.creation.replace")}
              <select className={field} value={replaceId} onChange={e => setReplaceId(e.target.value)}>
                <option value="">{t("projects.creation.session")}</option>
                {sessions.filter(s => s.assignment_revision).map(s =>
                  <option key={s.assignment_id} value={s.assignment_id}>{s.title} · {s.role}</option>)}
              </select>
            </label>
            <label>{t("projects.creation.title")}<input className={field} name="title" required /></label>
            {!old && <>
              <label>{t("projects.assignments.roleLabel")}<input className={field} name="role" required /></label>
              <label>{t("projects.assignments.outcomeLabel")}
                <select className={field} name="outcome">
                  <option value="">{t("projects.assignments.projectLevel")}</option>
                  {project.outcomes.filter(o => !o.held && o.disposition === "open").map(o =>
                    <option key={o.id} value={o.id}>{o.objective}</option>)}
                </select>
              </label>
            </>}
            <label>{t("projects.creation.preset")}
              <select className={field} name="preset" defaultValue="default">
                {options.presets.map(p => <option key={p}>{p}</option>)}
              </select>
            </label>
            <label>{t("projects.creation.effort")}<input className={field} name="effort" /></label>
          </>}
          <button className={dispatchButton} disabled={!!replaceId && !old?.assignment_revision}>{t("projects.creation.review")}</button>
        </fieldset>
      </form>}
      <button type="button" className={dispatchButton} disabled={busy} onClick={() => reset()}>
        {t("projects.outcomes.cancel")}
      </button>
    </>}
    {dirty && <div role="alert" className="min-w-0 space-y-1 text-destructive [overflow-wrap:anywhere]">
      <p>{t("projects.creation.dirtyHint", { path: dirty.path })}</p>
      <ul className="list-inside list-disc">{dirty.files.map(file => <li key={file}>{file}</li>)}</ul>
      {dirty.total > dirty.files.length && <p>{t("projects.creation.dirtyMore", { count: dirty.total - dirty.files.length })}</p>}
    </div>}
    {error && <p role="alert" className="break-words text-destructive">{error}</p>}
    {done && <p role="status">{done}</p>}
  </div>;
}
