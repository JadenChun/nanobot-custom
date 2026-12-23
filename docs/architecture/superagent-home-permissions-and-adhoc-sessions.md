# SuperAgent Home: Standard Permissions, MCP Access & Ad-hoc Session Dispatch

Status: **design notes (not implemented)** · 2026-12-24  
Related: [SuperAgent architecture](superagent.md) · [Permission model review](permission-model-review.md) · [Orca Bots and T3 Code comparison](../superagent-orca-t3code.md) · [Security boundaries](../../.agent/security.md)

## Purpose

Capture the context, concerns, and locked product direction for making **Kohaku Home** work as a true single-window assistant (closer to Orca's bot model), along with the exact code gaps found during review. A detailed architecture and implementation plan will be drafted separately before changing backend/permission code.

## Context, Concerns & Discussion Summary

### Goal: Single-Window SuperAgent Experience
The initial goal for SuperAgent is a **single main window** where the user can simply tell Kohaku what they need and let Kohaku handle the rest — checking available capabilities/services, running quick work directly, dispatching longer work to separate sessions while staying responsive, and asking the user inline when input or approval is genuinely needed.

### Concerns Raised
1. **Home felt overly restricted and unlike a normal session.**
   - Home only showed a static `Sandbox` mode with no permission toggle, making it noticeably more blocked than a standard chat — including when working with MCP.
   - This blocked the single-window goal because the user had to leave Home or fight permission walls to do routine assistant work.
2. **MCP checks stalled halfway.**
   - In a real case study (*"check what MCP we can use for this and handle it"*), Home got stuck halfway: config files are masked in Sandbox, `auto_review` blocks commands touching `.kohaku` / `.nanobot`, `tool_search` only shows already-connected tools (no health/discovery view), local HTTP MCPs hit SSRF blocks, and adding/enabling an MCP server cannot be self-applied.
   - From the user's perspective, MCP is a **shared service provided to the agent**, not something limited to a specific session.
3. **Unclear boundary for "what counts as doing work" and keeping Home responsive.**
   - Dispatching work into a separate session is currently tied to Projects (`Project` → `Outcome` → `Assignment`).
   - It was unclear whether creating/dispatching a session should only happen inside Projects, and how to balance doing work vs. keeping Home responsive (since an inline turn blocks Home, while hardcoded classification rules are brittle).
4. **Consistency of inline prompts in the single window.**
   - Earlier in this same session, `ask_user` (`SessionQuestions`) was found displaying as a full-width top bar instead of in the **composer dock** (where `ApprovalRequestCard`, `FolderAccessRequestCard`, and `RecoveryNotice` live). That placement was fixed separately so questions and approvals share one consistent interaction surface, with `Projects` view using a compact floating bottom overlay.

### Discussion Takeaways
- **Lean toward Orca's bot model first:** Give Home the same selectable permission modes (`WorkspacePermissionV2Control`) and shared MCP capability as a standard session, while keeping passive background checks read-only.
- **Let the model decide inline vs. dispatch, without forcing Projects:** Quick checks and Q&A run inline; longer/multi-step work dispatches to a standalone session (ad-hoc, no Project required) and Home acknowledges immediately so it stays responsive. Projects remain optional for grouping related sessions over time.
- **Preserve safety without creating dead ends:** Keep `~/.kohaku/config.json` self-trust protected behind explicit one-click owner confirmation rather than silent edits, and add read-only MCP introspection so discovery works reliably even in Sandbox.
- **Next step:** Keep these notes as context only (no backend/permission code changes yet) and draft the full design and implementation plan with a stronger model.

## Locked Product Decisions

1. **Home supports standard selectable permission modes (Orca-style).**
   - Home should not be hardcoded to Sandbox (`restricted`).
   - Like standard sessions (and Orca bots), the owner should be able to choose the permission mode (`Sandbox` / `Full access`) on Home via `WorkspacePermissionV2Control` (keeping Sandbox as a safe default if desired, rather than removing the toggle).
2. **MCP is treated as a shared service available to the agent, not locked to specific sessions.**
   - Home should have standard access to configured MCP servers and be able to inspect/diagnose MCP availability and failure states cleanly without hitting Sandbox dead ends.
   - Mutating `~/.kohaku/config.json` to add/trust a new MCP server or local SSRF endpoint must still require explicit owner confirmation (e.g., via a one-click composer-dock card), never silent self-trust.
3. **Ad-hoc (non-project) session dispatch must be supported.**
   - Home should be able to spin off a standalone task session **without** requiring the user to create a Project first.
   - Projects remain an optional container for grouping multiple related sessions, outcomes, and decisions over time — not a mandatory gate for starting work.
4. **Keep Home responsive by design.**
   - Quick/conversational/diagnostic work runs inline in Home (Q&A, status checks, MCP checks, routing decisions).
   - Long-running, stateful, or multi-step work dispatches to a task session; Home acknowledges dispatch with a link/status card and ends its turn promptly instead of stalling.
   - Let the model decide between inline, continuing an existing session, or starting a new session, while always honoring explicit user overrides (*"do it here"* vs. *"open a separate chat"*).

## Current Codebase Gaps

### 1. Home Is Hardcoded to Sandbox
- [`webui/src/App.tsx`](../../webui/src/App.tsx#L1926-L1944): `onCreateHomeChat` forces `scopeWithAccessMode(..., "restricted")` when allocating Home.
- [`webui/src/components/thread/ThreadShell.tsx`](../../webui/src/components/thread/ThreadShell.tsx#L4243): hardcodes `draftAccessMode={homeMode ? "restricted" : draftAccessMode}`.
- [`webui/src/components/thread/ThreadComposer.tsx`](../../webui/src/components/thread/ThreadComposer.tsx#L3167-L3179): renders a static `home-sandbox-indicator` (`"Sandbox"`) instead of `WorkspacePermissionV2Control`.

### 2. Case Study: Asking Home to "Check What MCP We Can Use" Gets Blocked Halfway
1. **Config masking & auto-review hard-stop:** `~/.kohaku` and `config.json` are masked in Sandbox, and Stage 1 of [`kohaku/agent/auto_review.py`](../../kohaku/agent/auto_review.py#L202-L206) hard-stops commands touching `.kohaku` / `.nanobot`.
2. **No structured MCP introspection tool:** `tool_search` only surfaces *already-connected* MCP tools. When a server fails to connect, is disabled, or has a stale preset, there is no read-only tool returning sanitized server names, transport, connection state, tool names, and redacted error reasons.
3. **SSRF boundary on local/private HTTP MCP endpoints:** Blocked unless explicitly listed in `tools.ssrf_whitelist` (see [`.agent/security.md`](../../.agent/security.md#L21-L26)).
4. **Overlapping WebUI `restrict_to_workspace` coupling:** [`webui/src/App.tsx`](../../webui/src/App.tsx#L522) and [`webui/src/lib/workspace.ts`](../../webui/src/lib/workspace.ts#L20) still set `restrict_to_workspace: accessMode === "restricted"` (tracked as Phase 2 cleanup in [permission-model-review.md](permission-model-review.md#L72-L73)).
5. **Host-process approval stops & read-only child MCP:** Tools with `launches_host_process = True` trigger `_sandbox_crossing_reason` prompts in Sandbox ([`kohaku/agent/policy.py`](../../kohaku/agent/policy.py#L746-L760)), and delegated subagents only receive `is_read_only_mcp_tool` tools ([`kohaku/agent/delegation.py`](../../kohaku/agent/delegation.py#L1266-L1276)).

Note: The old static `MANAGED_WEBUI_TOOL_NAMES` allowlist has already been removed ([`kohaku/agent/tools/registry.py`](../../kohaku/agent/tools/registry.py#L45-L53)); configured MCP servers are trusted on configuration (`launches_host_process = False` by default).

### 3. Session Dispatch Is Currently Project-Scoped
- `HOME_ASSISTANT_TOOL_NAMES` (`lookup_project_work`, `propose_work_action`, `manage_projects` in [`kohaku/projects/assistant_tools.py`](../../kohaku/projects/assistant_tools.py#L56-L61)) require the `Project` → `Outcome` → `Assignment` hierarchy.
- Outside a Project, Home has no formal "dispatch standalone session and return immediately" action — it must either run inline (blocking Home's turn) or spawn an in-session subagent.

## Comparison With Orca Bots

| Aspect | Orca Bots (`stablyai/orca`) | Kohaku Home (today) | Target direction |
| --- | --- | --- | --- |
| Permission mode | Same selectable modes as normal chats (*Ask*, *Accept edits*, *Approve for me*, *Full access*) | Hardcoded `Sandbox` with static badge | Selectable `Sandbox` / `Full access` via `WorkspacePermissionV2Control` (Sandbox default) |
| Background scanning | Separate read-only mode (*Look around*) | N/A | Keep passive/background checks read-only; interactive turns obey chosen mode |
| MCP access | Shared centralized MCP config injected into bots/agents | Registry already shared, but no introspection tool and Sandbox blocks config inspection | Keep MCP shared; add read-only status/discovery tool + one-click confirmation for adding/enabling servers |
| Session creation | Bot can spin up independent worker chats/worktrees directly | Project-scoped via `propose_work_action` | Support ad-hoc standalone sessions without mandatory Project; Projects optional for grouping |

## Additional Gaps Reviewed & Scope Decisions

Captured from follow-up discussion so the full design and research can reason across the whole Kohaku architecture without over-building v1:

| # | Area | Decision / Direction |
| --- | --- | --- |
| 1 | **Cross-session approvals in Home** | **Not a priority for now.** Tool approvals are usually work-specific and worth inspecting in context, so opening the specific worker session is acceptable. Work status and the Board already surface when a session needs attention. |
| 2 | **Proactive completion/failure feedback to Home** | **Nice-to-have enhancement (not required yet).** Later, Home could surface a summary when a worker finishes so the user can reply directly from Home. |
| 3 | **Workspace / folder scope for ad-hoc sessions** | **Reuse standard session scope.** An ad-hoc session is just a normal session, so it should use the standard workspace/folder scoping rather than inventing a separate scope mechanism. |
| 4 | **Broader capability discovery (skills, plugins, CLI apps, browser/device)** | **Expected.** Home should be treated like a standard session with visibility into enabled capabilities; reference how Orca bots handle capability exposure and discovery. |
| 5 | **Ad-hoc session lifecycle & Stop isolation** | **Stop isolation is required** (stopping Home must not stop dispatched worker sessions). **No separate ad-hoc session subsystem:** creating an ad-hoc session should reuse normal session creation, naming, and lifecycle as much as possible. |
| 6 | **Memory boundary (Home vs. working sessions)** | **Research topic.** Reference Orca bot memory handling and broader agent memory research. Target intuition: Home knows broadly *what is going on* across work without carrying every execution detail of worker sessions (broad/summary awareness vs. deep session-local detail — exact shape left open to research). |
| 7 | **Concurrent inference / slot limits** | **Not a concern for now.** Allow concurrent work like a normal harness; let the provider handle requests without adding harness-level hard limits. |
| 8 | **Desktop & Mobile parity** | **Keep in sync using existing mechanisms.** Any new Home permission/MCP/dispatch surfaces follow the existing Desktop/Mobile lifecycle and `kohaku/remote/` contract sync. |

### Unifying Principle
> Both **Kohaku Home** and **dispatched non-project sessions** should be **standard sessions** under the hood (standard permission modes, standard MCP/capability access, standard workspace scope, standard creation/naming/lifecycle), with only the coordinator-specific behaviors layered cleanly on top (routing, Stop isolation from workers, and broad cross-session awareness/memory).

## Open Questions for the Full Design & Plan

1. **Permission transition semantics on Home:** What happens when switching Home between `Sandbox` and `Full access` while dispatched worker sessions exist (ensure Home mode stays isolated from worker session modes unless explicitly propagated)?
2. **Read-only MCP introspection tool contract:** Exact schema and redaction guarantees (server name, transport, status, tool names/count, redacted error code/message; zero secrets/headers/env values).
3. **One-click config/trust mutation flow:** Whether adding/enabling an MCP server or SSRF whitelist entry uses a dedicated composer-dock confirmation card (alongside `ApprovalRequestCard` and `SessionQuestions`) routed through the gateway rather than shell editing `config.json`.
4. **Ad-hoc session model:** Whether `propose_work_action` gains a project-less mode (creating a normal session with origin tracking and dispatch receipt) vs. a lightweight sibling tool, and how such sessions later graduate into a Project if the user wants to track them together.
5. **Phase 2 `restrict_to_workspace` decoupling:** Confirm sequencing with [`permission-model-review.md`](permission-model-review.md#L100-L106) so WebUI Sandbox drops redundant workspace restriction safely without affecting non-WebUI channels.
6. **External/remote parity:** Ensure any new Home permission/MCP/ad-hoc controls account for Desktop window lifecycle, Mobile touch layout, and `kohaku/remote/` contract allowlists (`operations-v1.json`, `edge.py`, `operations.py`).
