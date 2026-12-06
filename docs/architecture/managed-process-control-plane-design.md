# Managed Process Control Plane Design

**Status** — Proposed standardized architecture for `feat/managed-process-control-plane` (branched from `staging` at `d81a26d0e`).
**Date** — 2026-12-06

- [Implementation work plan](./managed-process-control-plane-work-plan.md)
- [Core design constraints](../../.agent/design.md) and [security boundaries](../../.agent/security.md)
- [Architecture overview](../architecture.md) and [Automations](../automations.md)
- [Session storage duplication note](../../.agent/session-storage-duplication.md)

## 1. Problem & Motivation

Kohaku already has a strong Codex-inspired shell session core (`ExecSessionManager` in `kohaku/agent/tools/exec_session.py`) and durable SQLite exit continuations (`ProcessCompletionRuntime` in `kohaku/process_completion.py`), but four architectural seams currently break long-running background workflows:

1. **Foreground wait and background process lifetime are conflated.**
   - `ExecTool` caps `timeout` at `600s` (`kohaku/agent/tools/shell.py`), and `_ExecSession._expire_at_deadline()` kills the process tree at that deadline.
   - Independently, `ExecSessionManager._cleanup_locked()` (`exec_session.py`) reaps **any** session not polled for `idle_timeout` (1800s / 30 min) — including active `notify_on_exit=True` processes that are deliberately *not* being polled while waiting for exit.
   - As a result, agents escape into detached `nohup` or `systemd-run --user` commands for multi-hour builds/benchmarks, severing Kohaku ownership, exit continuations, and permission accounting.
2. **Zero runtime-to-UI process observability or control.**
   - Unlike Subagents (`DelegatedChildEvent` + `child_control`), Run State (`RunStateEvent` + `run.stop`), and Goals (`GoalStateChanged` → `GoalStateSyncEvent`), `ExecSessionManager` and `ProcessCompletionRuntime` emit no `AgentEvent`s on `MessageBus`, expose no HTTP snapshot/tail API, and have no WebSocket mutation action (`process.terminate`).
   - Even when the agent uses a properly managed background shell, the WebUI thread appears completely idle after the turn yields.
3. **Zombie Heartbeat prompt contradiction.**
   - Periodic Heartbeat is uninstalled in the normal gateway (`effective_enabled: False` in `kohaku/webui/settings_system.py`), and `docs/automations.md` documents that editing `HEARTBEAT.md` schedules nothing.
   - Yet `kohaku/agent/context.py` (`PromptSection("scheduling_guidance")`), `kohaku/templates/AGENTS.md`, `kohaku/templates/HEARTBEAT.md`, and `kohaku/skills/cron/SKILL.md` still instruct the model to avoid `cron` for quiet background monitoring and write to `HEARTBEAT.md` instead.
   - Agents follow those instructions and promise live "Heartbeat watches" that never fire.
4. **Private ownership inside `AgentLoop`.**
   - `AgentLoop.__init__` constructs `self._exec_session_manager = ExecSessionManager()` privately instead of accepting it from the composition root (`kohaku/cli/gateway_runtime.py`), making clean edge wiring to `MessageBus`, `ProcessCompletionRuntime`, and `GatewayServices` awkward without bloating `loop.py`.

## 2. Standardized Target Model (No Legacy Overlap)

After this refactor, Kohaku has **three orthogonal, non-overlapping primitives** for asynchronous work, with Zombie Heartbeat retired from all active prompts/skills/templates:

| Primitive | Owns | Wake-up / Delivery | Visibility & Control |
| --- | --- | --- | --- |
| **Managed Process Plane** (`ExecSessionManager` + `ProcessCompletionRuntime`) | Every long-running shell started by the agent. Foreground wait (`yield_time_ms`) is decoupled from background lifetime. | Automatic exit continuation (`notify_on_exit=True`) into the owning session via `submit_local_trigger_turn`. | Typed `ProcessStateChanged` on `MessageBus` → WS `process_state` frames + HTTP snapshot/peek + WS `process.terminate`. |
| **Unified Scheduler** (`Cron`) | Time-based reminders and recurring tasks. | Scheduled turns on supported delivery transports (explicitly reported to the model; no phantom Heartbeat fallback). | Existing Automations view + `SessionInfoPopover`. |
| **External Trigger Ingress** (`LocalTrigger`) | External scripts, webhooks, systemd units, CI callbacks outside Kohaku. | `kohaku trigger <id>` → `submit_local_trigger_turn`. | Existing Automations view. |

Compatibility note: `HeartbeatConfig` (`gateway.heartbeat.enabled`, default `False`) remains as an inert schema field because `kohaku/_migration_preflight.py` checks `heartbeat.get("enabled") is False` for `background_dormancy` and existing user `config.json` files may contain the key. All active model-facing prompt, skill, and template instructions that direct agents to `HEARTBEAT.md` are retired.

## 3. Inter-Module Architecture

`webui/` is the shared UI layer rendered inside **Kohaku Desktop** (local gateway) and **Kohaku Mobile** (over private Tailscale through `kohaku/remote/`), not primarily a standalone browser tab. Every read route, WebSocket mutation, layout choice, and reconnect behavior is therefore designed for both **Desktop App** (window minimized/hidden during long runs) and **Mobile App** (narrow viewport, app backgrounding/sleep, Tailscale reconnect, and `kohaku/remote/` scope enforcement).

### 3.1 Step-by-Step Chat & Shell Flow

```mermaid
sequenceDiagram
    actor User as You (Desktop / Mobile App)
    participant Chat as AgentLoop (Current Chat)
    participant Shell as ExecSessionManager
    participant Journal as ProcessCompletionRuntime (SQLite)
    participant Bus as MessageBus + WS / Remote Edge

    Note over User,Bus: 1. Start a long-running background shell
    User->>Chat: "Run the Qwen4 benchmark and let me know when it finishes"
    Chat->>Shell: exec(command, yield_time_ms=5000, notify_on_exit=true)
    Shell->>Journal: Save durable record ("waiting")
    Shell-->>Bus: ProcessStateChanged ("running")
    Bus-->>User: Live pill appears: "1 shell running · resumes on exit"
    Shell-->>Chat: Returns session_id after 5s (keeps process alive)
    Chat-->>User: Assistant replies: "Started, I'll wake up when it finishes"

    Note over User,Bus: 2. Chat is idle while shell keeps running (or app wakes from sleep)
    User->>Shell: Opens Processes panel -> HTTP GET peek_tail (via local or mobile edge)
    Shell-->>User: Shows recent stdout/stderr WITHOUT stealing output from agent

    Note over User,Bus: 3A. Process finishes naturally
    Shell->>Journal: Process exited (exit_code + final output)
    Journal-->>Bus: ProcessStateChanged ("resuming assistant...")
    Bus-->>User: Pill updates: "Resuming after shell exit..."
    Journal->>Chat: Wakes this chat automatically (submit_local_trigger_turn)
    Chat-->>User: Assistant inspects result & reports back

    Note over User,Bus: 3B. Or user taps Stop on that shell
    User->>Bus: Authenticated WS webui_request: process.terminate
    Bus->>Shell: Kill only that process (does not abort chat)
    Shell->>Journal: Mark continuation "cancelled"
    Shell-->>Bus: ProcessStateChanged ("terminated")
    Bus-->>User: Pill clears, status shows "Stopped"
```

### 3.2 Module Layer Map (Strict DAG, No Circular Imports)

Dependency direction is strictly layered, with zero changes inside `AgentRunner`:

```mermaid
flowchart LR
    subgraph L1["1. Desktop & Mobile App UI (webui/)"]
        Pill["Live Pill + Processes Panel<br/>(Desktop dock / Mobile sheet)"]
    end

    subgraph L2["2. Gateway & Mobile Remote Edge"]
        WS["WS Push (process_state)<br/>+ WS Stop (process.terminate)"]
        HTTP["HTTP GET List & peek_tail<br/>+ kohaku/remote/ allowlist"]
    end

    subgraph L3["3. Event Bus (MessageBus)"]
        Evt["ProcessStateChanged -> ProcessStateEvent<br/>(Status transitions ONLY, no log spam)"]
    end

    subgraph L4["4. Shell & Agent Core (No bus/ or webui/ imports)"]
        Exec["ExecSessionManager<br/>(Owns shell + ring buffer)"]
        Wake["ProcessCompletionRuntime<br/>(SQLite + wakes chat on exit)"]
        Agent["AgentLoop<br/>(AgentRunner UNCHANGED)"]
    end

    Exec -->|"status changed"| Evt
    Wake -->|"waking / done"| Evt
    Evt --> WS --> Pill

    Pill -->|"open logs / app resume"| HTTP
    HTTP -->|"peek_tail (read-only)"| Exec
    HTTP -->|"past / restarted runs"| Wake

    Pill -->|"tap Stop"| WS
    WS -->|"terminate one shell"| Exec

    Exec -->|"process exited"| Wake
    Wake -->|"auto-resume chat"| Agent
    Agent -->|"calls exec tool"| Exec
```

Composition wiring (`kohaku/cli/gateway_runtime.py`) constructs `ExecSessionManager`, attaches `ProcessCompletionRuntime`, bridges `ProcessObserver` → `MessageBus`, injects `ExecSessionManager` into `AgentLoop`, and passes narrow read/terminate callbacks into `GatewayServices`.

## 4. Module Boundaries & Invariants

### 4.1 Shell & Process Plane (`kohaku/agent/tools/shell.py`, `exec_session.py`, `process_completion.py`)

1. **Foreground wait, auto-promotion, and background lifetime:**
   - Default foreground `exec` (no `timeout`, no `yield_time_ms`, `notify_on_exit=False`, no `input_files`, in an owned session with capacity): when `ExecToolConfig.auto_background_on_timeout=True` (default), if the command finishes within the foreground wait bound (`ExecToolConfig.timeout`, default `60s`), it returns inline with zero background UI record. If it exceeds that bound, it is promoted in-place to a live managed background session (`notify_on_exit=False`, `stdin=DEVNULL`) and returns its `session_id` + partial output instead of killing it.
   - Explicit `timeout` on a foreground `exec` keeps strict bounded hard-kill semantics.
   - Managed background `exec` (`yield_time_ms` set or `notify_on_exit=True`):
     - `yield_time_ms` bounds only how long the initial tool call waits before returning `session_id` (0–30,000 ms).
     - Background process lifetime uses a separate `background_timeout` policy (no forced 600s kill when `timeout` is omitted on a yielded/notified process; optional explicit `max_lifetime_s` cap with a generous default such as 4 hours / configurable in `ExecToolConfig`, or explicit `timeout` when the caller asks for one).
     - `ExecSessionManager._cleanup_locked()` tracks `last_activity_at` (updated on stdout/stderr bytes *and* polls) and **never** reaps monitored `notify_on_exit=True` sessions for idle polling timeout. Unmonitored interactive sessions still obey `idle_timeout` based on `last_activity_at`.
   - **Deferred background UI visibility & single-consumer completion:**
     - `ExecSessionManager` notifies `ProcessObserver` only after a command actually yields to the background (`mark_backgrounded`). Commands that finish inline during the initial foreground wait (`reason="returned_to_foreground"`) emit no background UI events and are excluded from `SessionProcesses.list()`.
     - When a foreground `exec_session(..., until_exit=True)` (or post-exit `exec_session` read) consumes a `notify_on_exit=True` process's exit, the completion is marked `consumed_by_foreground` and its automatic wakeup turn is suppressed/cancelled so the model never receives a duplicate phantom continuation.
2. **Non-destructive inspection (`peek_tail`) vs. agent consumption (`drain`):**
   - `_BoundedOutputBuffer` keeps `drain()` exclusively for agent tool reads (`exec` initial poll, `exec_session` poll, and `ProcessCompletionRuntime` final capture).
   - Add a separate ring-buffered `peek_tail(max_chars: int) -> tuple[str, int]` that returns the most recent stdout/stderr bytes **without** mutating unread drain state. Viewing logs in the WebUI can never swallow output the agent has not yet read.
3. **Typed `ProcessSnapshot` & `ProcessObserver` Protocol (no `bus/` or `webui/` coupling):**
   - Define frozen `ProcessSnapshot` in `exec_session.py` (or a small shared `kohaku/process_types.py` if needed to keep `process_completion.py` and `exec_session.py` clean):
     - `process_id: str`
     - `session_key: str`
     - `channel: str`
     - `chat_id: str`
     - `command: str`
     - `summary: str | None`
     - `cwd: str`
     - `state: Literal["running", "exited", "timed_out", "terminated", "unknown"]`
     - `started_at_ms: int`
     - `ended_at_ms: int | None`
     - `exit_code: int | None`
     - `notify_on_exit: bool`
     - `continuation_state: Literal["waiting", "ready", "dispatching", "done", "cancelled", "unknown"] | None`
     - `continuation_reason: str | None`
     - `has_output: bool`
   - `ExecSessionManager` and `ProcessCompletionRuntime` accept an optional `ProcessObserver` protocol (`def notify(self, snapshot: ProcessSnapshot) -> None`). Observer exceptions are logged and isolated so UI notification never breaks process execution or journaling.
4. **Scoped Read/Control Methods on `ExecSessionManager`:**
   - `list_snapshots(owner_session_key: str) -> list[ProcessSnapshot]`
   - `peek_output(owner_session_key: str, session_id: str, *, max_chars: int = 16_000) -> ProcessOutputSnapshot | None`
   - `terminate_owned(owner_session_key: str, session_id: str, *, reason: str = "user_terminated") -> ProcessSnapshot | None`
   - All methods enforce strict `owner_session_key` isolation (cross-session IDs return `None` / 404).
5. **Reconciliation with `ProcessCompletionRuntime`:**
   - Add `list_for_session(session_key: str, *, limit: int = 50) -> list[ProcessRecord]` (executed off the event loop via `_read` / `asyncio.to_thread`, matching `aresult` in `process_completion.py`).
   - When building a session's process list, live `ExecSessionManager` snapshots overlay persisted `ProcessCompletionRuntime` records by `process_id`, surfacing:
     - Currently running processes (with or without `notify_on_exit`),
     - Processes whose exit continuation is `ready` / `dispatching` ("Resuming assistant…"),
     - Recently finished / cancelled / `unknown` (post-restart) continuations for reconnect reconciliation.
   - `ProcessRecord` adds an optional `summary: str | None = None` field (backward-compatible default for existing SQLite rows) so human-readable labels survive restart.

### 4.2 Agent Loop & Stop/Permission Invariants (`kohaku/agent/loop.py`, `run_control.py`, `desktop_permissions.py`)

1. **`AgentRunner` (`kohaku/agent/runner.py`) is untouched.**
2. **Dependency injection into `AgentLoop`:**
   - `AgentLoop.__init__` accepts an optional `exec_session_manager: ExecSessionManager | None = None` (defaulting to `ExecSessionManager()` for direct SDK/test callers).
   - `gateway_runtime.py` constructs `ExecSessionManager`, installs `ProcessCompletionRuntime`, bridges `ProcessObserver` → `MessageBus`, passes `exec_session_manager` to `AgentLoop`, and injects narrow callbacks into `GatewayServices`.
3. **Preserved Stop, Busy-Session Injection, and Teardown Semantics:**
   - **Idle vs. busy completion delivery:** When a `notify_on_exit=True` process exits while the owning session is idle, `ProcessCompletionRuntime` starts a stoppable/steerable continuation turn (`WEBUI_TURN_METADATA_KEY` attached for WebUI sessions). When the owning session is already running an active native turn with the same origin and workspace scope, `AgentLoop` injects the completion directly into that turn's `pending_queue` as a hidden `process_completion` message (re-queued if the turn finishes before draining, or cancelled cleanly if the user stops the turn) instead of spawning a stale post-turn wakeup. If the active turn is on a different workspace scope or harness, the completion defers until the turn ends so it runs with its retained `workspace_scope`.
   - **Per-process Stop (`process.terminate`)**: Terminates only that single background shell (`terminate_owned(session_key, process_id, reason="user_terminated")`), marks any pending continuation `cancelled`, emits `ProcessStateChanged`, and leaves the active LLM turn and other background shells untouched.
   - **Chat-level Stop (`cancel_session` in `loop.py:3765`)**: Preserves the existing safety invariant — stops active turn, cancels any queued/deferred process continuations (`reason="owner_cancelled"`), stops delegated children, and runs `terminate_by_owner(key)` (emitting `ProcessStateChanged` for each terminated process so the WebUI clears live badges immediately).
   - **Session delete / discard / gateway shutdown**: Continues calling `terminate_by_owner(key)` / `close_all()` with observer notifications.
4. **Security & Permission Boundaries (`.agent/security.md`):**
   - Background shells remain bound to `NativeProcessReservation`, `DesktopPermissionOwner`, and `FolderGrantSnapshot`.
   - `DesktopPermissionOwner` retirement continues accounting for active native processes (`session_native_process_counts`); revoking Full Access or changing folder grants still blocks further stdin writes (`validate_input_access()`).
   - Temporary chats (`persistent_session=False`) can still run and inspect live `ExecSessionManager` processes while open (and stop them via `process.terminate`), while `ProcessCompletionRuntime` continues rejecting durable exit continuations for temporary chats.
   - Delegated children / retired subagents keep their own isolated process ownership and are not mixed into the parent session's process list unless explicitly scoped to that key.
   - External harness sessions (Claude Code SDK) run inside the SDK runtime and are explicitly out of scope for `ExecSessionManager`.

### 4.3 Typed Event Bus & Wire Boundary (`bus/runtime_events.py`, `bus/outbound_events.py`, `session/webui_turns.py`, `webui/outbound_*.py`)

1. **Internal event (`kohaku/bus/runtime_events.py`):**
   - `ProcessStateChanged(AgentEvent)` carrying `context: RuntimeEventContext` + `process: ProcessSnapshot`.
   - Published only on **state transitions** (started, exited, timed_out, terminated, continuation state change) — **never** per stdout chunk, preventing bus backpressure and WS flooding.
2. **Outbound event (`kohaku/bus/outbound_events.py`):**
   - `ProcessPayload(TypedDict)` + `ProcessStateEvent(AgentEvent)` carrying `process: ProcessPayload`.
3. **Coordinator (`kohaku/session/webui_turns.py`):**
   - `WebuiTurnCoordinator` subscribes to `ProcessStateChanged` and publishes `ProcessStateEvent` to `websocket` (same pattern as `_handle_goal_state_changed`).
4. **Wire encoding (`kohaku/webui/outbound_projection.py`, `outbound_wire.py`):**
   - `ProcessStateWirePayload(TypedDict)` with `event: Literal["process_state"]`, `chat_id: str`, `process: ProcessPayload`.
   - **Storage invariant:** Ephemeral `process_state` frames are pushed to subscribed WebSocket clients only and are **never** written into the legacy WebUI JSONL transcript (`session-storage-duplication.md`).

### 4.4 Desktop & Mobile App Edge: HTTP Reads, WS Mutations, and Remote Contracts (`kohaku/webui/`, `kohaku/remote/`)

Follows Kohaku's strict read/mutation security split and ensures **both** Desktop (local gateway) and Mobile (Tailscale remote edge) work identically:

1. **Authenticated HTTP Reads (`kohaku/webui/session_processes.py`, `ws_http.py`, `gateway_services.py`):**
   - `GET /api/sessions/{key}/processes` — validates API token and WebSocket session key; returns reconciled `{ "processes": ProcessPayload[] }` (live + persisted continuations).
   - `GET /api/sessions/{key}/processes/{process_id}/output` — validates API token, session key, and `process_id` format; returns non-destructive `{ "process_id": ..., "output": ..., "truncated": bool, "state": ... }` (live `peek_tail()` if running, or persisted `ProcessRecord.output` if settled).
2. **Mobile Remote Edge Parity (`kohaku/remote/contracts/operations-v1.json`, `kohaku/remote/edge.py`, `kohaku/remote/operations.py`):**
   - Register `GET /api/sessions/{key}/processes` and `GET /api/sessions/{key}/processes/{process_id}/output` in `operations-v1.json` (`scope: "chat.read"`) and `_MOBILE_API_ROUTES` in `kohaku/remote/edge.py` so the Mobile App over Tailscale is never blocked by 403/404.
   - Authorize WS mutation `process.terminate` in `kohaku/remote/operations.py` (`mobile_mutation_allowed`: requires `"owner" in scopes and "chat.write" in scopes`, matching `run.stop` / `run.steer` / `run.approve`) and declare it in `operations-v1.json`.
3. **Authenticated WebSocket Mutation (`kohaku/webui/inbound_commands.py`, `state_sync.py`):**
   - Action `process.terminate` with `{ "chat_id": str, "process_id": str }`.
   - Enforces: chat attachment (`chat_id in webui_connection_chats`), mobile connection revalidation (`revalidate_mobile_connection`), per-connection `request_locks`, and cross-client broadcast via `ProcessStateChanged` → `process_state`.
   - Never exposed as an unguarded raw HTTP POST.

### 4.5 Shared App UI (`webui/src/` — Desktop App & Mobile App)

1. **State & Reconcile (`webui/src/hooks/useKohakuStream.ts`, `webui/src/hooks/useSessionProcesses.ts`, `webui/src/lib/api.ts`):**
   - `useKohakuStream.ts` handles `ev.event === "process_state"` to upsert live per-session process state in real time.
   - On session attach, WebSocket reconnect (e.g., Mobile waking from sleep or Tailscale reconnecting), or Desktop window focus/visibility restore (`usePageVisibility`), reconciles against `GET /api/sessions/{key}/processes` so processes that finished while inactive update immediately.
   - Pull-on-demand log tail keeps mobile battery and Tailscale bandwidth low (no continuous stdout streaming over WS).
2. **Live Presence Indicator (`ThreadHeader.tsx` / `ThreadShell.tsx`):**
   - When a session has `running` or `continuation_state in ("ready", "dispatching")` processes, show a compact, narrow-viewport-safe clickable pill (e.g., `1 shell running · 14m` on mobile, `1 shell running · 14m · resumes on exit` on desktop) that opens the **Processes** section in the session inspector dock (desktop) or full-screen inspector sheet (mobile).
3. **Inspector & Summary (`SessionInfoPopover.tsx`, `ThreadInspector.tsx`, new `SessionProcessList.tsx`):**
   - Adds a **Processes** section/view alongside **Artifacts**, **Files**, **Subagents**, and **Automations**:
     - Command summary (or truncated command) + working directory
     - Status badge (`Running`, `Resuming…`, `Exited 0`, `Failed`, `Stopped`, `Unknown after restart`)
     - Elapsed timer (ticking live while running) + `Resumes on exit` badge when `notify_on_exit` is true
     - Expandable touch-friendly output tail viewer (pulls `/api/sessions/{key}/processes/{id}/output` on expand + refresh button / light poll only while expanded and running)
     - **Stop** button (sends WS `process.terminate` with optimistic/disabled pending state)

### 4.6 Prompt, Skill & Runtime Capability Truthfulness (`context.py`, `templates/`, `skills/cron/`)

1. Update `PromptSection("scheduling_guidance")` in `kohaku/agent/context.py` so it no longer instructs agents to edit `HEARTBEAT.md`.
2. Update `kohaku/templates/AGENTS.md`, `kohaku/templates/HEARTBEAT.md`, and `kohaku/skills/cron/SKILL.md` to reflect actual installed runtime behavior:
   - Use managed `exec` (`yield_time_ms` + `notify_on_exit=True`) for long-running background shell jobs that should wake the session on completion.
   - Use `cron` only on supported scheduled-delivery channels (and do not promise Heartbeat monitoring).
3. Update `ExecTool.description` (`kohaku/agent/tools/shell.py`) concisely so the model understands how to run long-lived managed background commands instead of escaping to `nohup` / `systemd-run`.
4. Leave `HeartbeatConfig` in `kohaku/config/schema.py` as an inert deprecated compatibility field (`enabled: False`) so `_migration_preflight.py` and existing user configs remain intact.
5. Enable `gateway.process_continuations` cleanly in gateway docs/recommendations (and verify whether default-on in `GatewayConfig` is safe with all existing tests/preflight checks before changing the schema default).

---

## Appendix A. Frozen Shared Wire Contract (Backend ↔ Desktop/Mobile UI)

This contract is frozen so backend (`kohaku/`) and shared UI (`webui/src/`) can be implemented in parallel without field drift.

### A.1 `ProcessPayload` JSON Shape

```json
{
  "process_id": "a1b2c3d4e5f6",
  "session_key": "websocket:5a2b17d2-...",
  "command": "bash run-bench.sh",
  "summary": "Run Qwen4 coding benchmark",
  "cwd": "/home/jaden/Documents/Utilities/work-bench-feature-suite-v1",
  "state": "running",
  "started_at_ms": 1796548000000,
  "ended_at_ms": null,
  "exit_code": null,
  "notify_on_exit": true,
  "continuation_state": "waiting",
  "continuation_reason": null,
  "has_output": true
}
```

- `state`: `"running" | "exited" | "timed_out" | "terminated" | "unknown"`
- `continuation_state`: `"waiting" | "ready" | "dispatching" | "done" | "cancelled" | "unknown" | null`
- `summary`, `ended_at_ms`, `exit_code`, `continuation_reason`: nullable (`null` when absent).

### A.2 Authenticated HTTP Read Routes (Desktop Local + Mobile `kohaku/remote/`)

1. **`GET /api/sessions/{key}/processes`** (Mobile scope: `chat.read`)
   - Response `200`:
     ```json
     { "processes": [ /* ProcessPayload[], newest started_at_ms first */ ] }
     ```
2. **`GET /api/sessions/{key}/processes/{process_id}/output?max_chars=16000`** (Mobile scope: `chat.read`)
   - Response `200`:
     ```json
     {
       "process_id": "a1b2c3d4e5f6",
       "output": "...",
       "truncated": false,
       "state": "running"
     }
     ```
   - `404` when `process_id` does not belong to `{key}` or does not exist.

### A.3 WebSocket Server → Client Event

```json
{
  "event": "process_state",
  "chat_id": "5a2b17d2-...",
  "process": { /* ProcessPayload */ }
}
```

### A.4 WebSocket Client → Server Mutation (`webui_request`)

- Request envelope:
  ```json
  {
    "type": "webui_request",
    "request_id": "...",
    "action": "process.terminate",
    "payload": {
      "chat_id": "5a2b17d2-...",
      "process_id": "a1b2c3d4e5f6"
    }
  }
  ```
- Mobile scopes required: `owner` + `chat.write`.
- Success response payload includes `{ "process": ProcessPayload }` (and broadcasts `process_state` to all attached subscribers of `chat_id`).
