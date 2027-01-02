# Project files across model and harness changes

Status: implemented (Slices 1–3 complete; original ~/.kohaku/workspace/sena-umbrella-tilt retained for rollback)

Area: projects, sessions, agent, harness, permissions, desktop, mobile

Updated: 2027-01-02

## Outcome

A user can start work in one folder, change models, and continue editing the same files without repeating the folder or the task. A new chat for that project can locate the approved instructions and current work. Full Access changes what the agent can reach. It does not change where project work belongs.

## Evidence and scope

The Umbrella Tilt v16 Home session used Full Access with `~/.kohaku/workspace` as its working folder. Project lookup returned that folder and `~/Documents/Local Gen`. The agent read the latest render records in Local Gen and missed the original plan in the other folder. It treated a later action as the opening. This incident demonstrates a routing and document selection failure. It does not establish that a model switch reset the folder.

Kohaku already has these mechanisms, alongside specific gaps verified in the codebase.

- [Workspace resolution](../../kohaku/security/workspace_access.py) checks message scope before session scope. [File tools](../../kohaku/agent/tools/filesystem.py) and [shell commands](../../kohaku/agent/tools/shell.py) use the active project path. WebUI ingress ([inbound_commands.py](../../kohaku/webui/inbound_commands.py), [workspaces.py](../../kohaku/webui/workspaces.py)) already rejects client-supplied message-level `workspace_scope` overrides and resolves server-owned scope, **but** non-managed persisted scope loading (`workspace_scope_from_metadata`, `_scope_from_metadata_value`) and dynamic external harness turns ([loop.py](../../kohaku/agent/loop.py)) silently fall back to `~/.kohaku/workspace` when a saved folder is missing on disk.
- [Project records](../../kohaku/projects/models.py) and [work store](../../kohaku/projects/store.py) currently store only a flat `workspace_refs` list with no explicit `primary_workspace`. [Project chat creation](../../kohaku/projects/assistant_tools.py) and [creation preview](../../kohaku/projects/creation.py) silently pick `workspace_refs[0]` or the default workspace. [Home routing](../../kohaku/projects/context_provider.py) gives the model instructions for ongoing work.
- [Project instructions](../../kohaku/context/project_docs.py) use Git ancestry or a fallback root. A nested non-Git folder omits the parent project's instructions, and [external harnesses](../../kohaku/harness/direct.py) do not yet receive Kohaku's shared file guidance or non-Git parent instructions.
- [External harness admission](../../kohaku/harness/direct.py) locks the working folder, checks authorization, and already receives `runtime_context` via [external harness standardization](external-harness-standardization.md) (implemented).

Use the [Codex separation of local state](https://learn.chatgpt.com/docs/config-file/config-advanced) and [project instruction discovery](https://learn.chatgpt.com/docs/agent-configuration/agents-md) as references. Adapt the inventory and duplicate review practices from [File Organizer](https://github.com/ComposioHQ/awesome-claude-skills/blob/master/file-organizer/SKILL.md). Do not install a cleanup service or impose a folder template.

## Architectural decisions for implementation

1. **Explicit `primary_workspace` on Projects (WorkStore schema v14):** Add nullable `primary_workspace TEXT NULL` to `projects`. Creating a project with a single `workspace_ref` auto-sets `primary_workspace` to that folder. Legacy or multi-folder projects without an explicit `primary_workspace` keep `primary_workspace = NULL` and require explicit folder selection before starting a project chat (never infer from list order). Keep `workspace_refs` populated for backward compatibility with existing policy checks, WebUI, and `kohaku/remote/`.
2. **Fail-closed missing folders across native and dynamic external turns:** Remove the silent `~/.kohaku/workspace` fallback on dynamic external harness turns (`loop.py`), refuse message execution in `workspaces.py` when a non-managed chat's saved folder is missing on disk instead of resetting it to `~/.kohaku/workspace`, and never let stale default `message_metadata` overwrite a saved non-default session folder.
3. **Distinct `project_root` vs. active `project_path`:** Support optional `project_root` on `WorkspaceScope` (omitted from serialized metadata when absent or equal to `project_path` for wire compatibility) and resolve linked project roots from `WorkStore` at turn admission. Pass `project_root` into `discover_project_instructions` as the non-Git ancestor boundary (preserving Git boundaries and path validation) and include `project_root` in `SessionPromptSnapshot`'s cache key while preserving WP-3 intra-epoch prompt cache stability.
4. **One shared workspace/file guidance path across all backends:** Emit a bounded `turn_only` `workspace_continuity` `RuntimeContextBlock` from `_resolve_runtime_context_for_request` so Native (`AgentRunner`), Claude Code SDK (`claude_sdk`), and Antigravity ACP (`antigravity_acp`) all receive the exact same active folder, project root, and file-continuity rules. For external harnesses in nested non-Git folders, also include ancestor `AGENTS.md` instructions above the active subfolder.

## 1. Resolve the project before work starts

- Keep configuration, history, credentials, memory and runtime caches in the agent home. Keep the default workspace for unassigned work.
- Give a project one primary folder. Keep additional references separate. A reference alone grants no access. Reuse the existing folder selection where it identifies the primary folder unambiguously.
- Keep the project root and the active subfolder distinct. For a new project chat, use the explicit authorized selection or the project's primary folder. For a resumed chat, retain its saved selection. Only a deliberate folder change can replace it. Reject stale client metadata that would reset it.
- For older projects, retain a valid saved chat folder. If several roots compete and no primary folder is known, show the choices before the first ambiguous write. Do not infer authority from list order or modification time.
- For an ongoing project request in Home, resolve the relevant assignment and folder before execution. Reuse a matching chat or start a scoped project chat through existing routing. Keep status checks and unrelated one-off work in Home. Never silently redirect an active chat.
- If the folder is missing, moved or inaccessible, show the saved path and offer reconnection or explicit selection. Do not create a replacement under the default workspace.

**First delivery** — reproduce the split-folder incident with a temporary project. Show the selected project, working folder and permission mode before and after routing. Verify that the first relative write lands in the intended folder.

## 2. Keep the same folder across execution paths

Resolve the authorized folder once at turn admission. Pass it to instruction discovery, file tools, shell, artifact export and each supported harness. Keep relative paths consistent. An explicit command directory applies only to that command.

On model changes, compaction, restart and reconnect, restore the saved selection independently of model history. Recheck live permissions before access. Never restore a Full Access grant from a path or transcript. Keep sandbox limits, protected paths and revocation checks intact.

For a supported harness change, compare the requested folder with the external binding before dispatch. If the binding conflicts, use the existing recovery path or start a compatible session. Never repoint a live external process. Keep running jobs bound to their original folder. Revalidate queued work before launch. Children inherit the task folder within their own authorized scope.

Use existing Desktop and Mobile controls for the active folder and access mode. Refresh them from server state after focus, sleep and reconnect. If a payload changes, update the remote contract and edge allowlists together.

## 3. Give every model the same file guidance

Use the existing context builder and harness adapters. Supply the active folder, project root, relevant instructions and known document paths on resume. Verify what each backend actually receives. For non-Git projects, use the selected project root as the instruction boundary for its descendants. Preserve existing Git boundaries, path validation and instruction budgets.

Proposed shared harness instructions follow.

> Inspect the active folder and its instructions before creating project files. Follow existing names and subfolders. Locate the current requirements and the files for this task. Check the latest user corrections against the approved source. Treat prior outputs and agent summaries as history.
>
> Reuse an existing file when the task calls for an update. Preserve unrelated changes and approved versions. If the expected source is missing, check authorized project references before creating another copy. If sources conflict, identify the disputed decision before proceeding.
>
> Keep temporary files separate from deliverables. Verify the saved result at its intended path. Report the project-relative path and any unresolved conflict. Never move or delete unrelated files during routine work.

Keep domain filenames and workflow checks in project instructions or skills. For example, the video skill should locate the approved shot plan before generation. If it cannot recover the opening action, it should report the missing decision. Do not infer the action from the latest render.

Use existing project notes or handoff records for concise links to requirements, active outputs and unresolved decisions. Reopen the files after a switch. Avoid a second document database unless this approach fails validation.

## 4. Reconcile existing split projects separately

Inventory only the affected project folders. List relative paths, roles, references, sizes and hashes for suspected duplicates. Distinguish identical copies from different revisions. A matching name does not establish identical content.

For Sena, propose `~/Documents/Local Gen` as the primary root and `sena-umbrella-tilt/` as the task folder. Compare the original plan and v1–v14 history with v15–v16 records. Preserve user decisions and flag inconsistent hand ownership or timing. Confirm the destination before migration.

Preview the mapping and conflicts. Copy missing files without overwriting existing files. Verify hashes and links before changing project pointers. Retain the previous mapping and originals for rollback. Obtain separate authorization for destructive cleanup. Do not migrate user files as part of the software rollout.

## Acceptance and rollout

Use temporary fixtures with different contents at identical relative paths. Check the actual files and displayed folder after each operation. A model's statement alone cannot establish success.

| Scenario | Required observation |
| --- | --- |
| Home resumes a split project | The agent finds the approved source and writes the requested output once in the selected project. |
| Local model A → B → A, then a supported external harness | Each turn reads the last edit. Shell and file tools agree on the location. No duplicate appears in Home. |
| New chat, compaction, restart, Desktop focus or Mobile reconnect | The intended folder and current instructions survive. A changed source on disk supersedes stale summaries. |
| Nested non-Git project and Git repository | Applicable parent and child rules load in order. Unrelated parent instructions stay out. |
| Full Access → restricted, or access revoked | The folder stays selected. Unauthorized operations fail without a fallback write. |
| Folder removed, conflicting binding or stale queued request | The agent reports the conflict before writing. A running job never follows a later folder change. |
| Ordinary unassigned chat and explicit alternate destination | Existing Home behavior and authorized user-selected destinations still work. |

Start with existing focused checks. Use the repository's requirements-only session for any new behavioral cases. Run applicable migration gates for implementation changes. Record unsupported backend transitions separately from passes.

Ship routing and folder persistence first. Then verify shared guidance on a non-Git creative project and a software repository. Defer file migration until both pass. If routing regresses, revert the routing change and retain saved selections and user files.
