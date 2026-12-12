# Managed Process Control Plane — Staged Implementation Plan

**Branch** — `feat/managed-process-control-plane` (single PR with controlled stage commits)
**Design doc** — [`managed-process-control-plane-design.md`](./managed-process-control-plane-design.md)
**Date** — 2026-12-06

Each stage below corresponds to **one focused, self-contained commit** on the PR branch. Every stage must pass its targeted tests, `ruff check`, and strict `basedpyright` checks (following `docs/migration/p6-error-attribution.md` while strict-type debt remains) before advancing to the next stage.

---

## Stage 0 — Architecture Design & Staged Plan (Docs Commit)

**Commit message:** `docs(architecture): design managed process control plane and staged plan`

- Add `docs/architecture/managed-process-control-plane-design.md`
- Add `docs/architecture/managed-process-control-plane-work-plan.md`

**Gate:**
- `git diff --check`
- Review cross-module boundaries against `.agent/design.md` and `.agent/security.md`.

---

## Stage 1 — Shell & Process Plane Foundation

**Commit message:** `feat(exec): decouple background lifetime, add non-destructive peek and process observer`

**Scope:**
- `kohaku/agent/tools/exec_session.py`:
  - Add frozen `ProcessSnapshot`, `ProcessOutputSnapshot`, and `ProcessObserver` protocol (zero `bus/` or `webui/` imports).
  - Add non-destructive `_BoundedOutputBuffer.peek_tail(max_chars)` backed by a bounded ring tail independent of `drain()`.
  - Track `last_activity_at` (updated on stdout/stderr reads and polls) and exempt monitored `notify_on_exit=True` sessions from `_cleanup_locked()` idle polling eviction.
  - Decouple background process max lifetime (`background_timeout`, default 4h / configurable) from foreground `ExecTool` 600s timeout cap while preserving explicit caller timeouts, `terminate_by_owner`, and `close_all`.
  - Add session-scoped read/control methods: `list_snapshots(owner_session_key)`, `peek_output(owner_session_key, session_id, max_chars=...)`, `terminate_owned(owner_session_key, session_id, reason=...)`.
  - Capture optional `summary` on `_ExecSession` and emit `ProcessSnapshot` notifications on start, exit, timeout, and termination.
- `kohaku/agent/tools/shell.py`:
  - Pass `summary` and background lifetime semantics into `ExecSessionManager.start(...)`.
  - Tighten `ExecTool.description` and parameter descriptions (`timeout`, `yield_time_ms`, `notify_on_exit`) so the model knows background commands stay managed without `nohup`/`systemd-run`.
- `kohaku/process_completion.py`:
  - Add optional `summary: str | None = None` to `ProcessRecord` (backward-compatible with existing SQLite rows).
  - Add `list_for_session(session_key, *, limit=50)` and async `alist_for_session(...)` off the event loop.
  - Accept optional `ProcessObserver` and emit state updates on `waiting` → `ready` → `dispatching` → `done` / `cancelled` / `unknown`.

**Tests & Gates:**
- Unit tests in `tests/test_exec_session.py` and `tests/test_process_completion.py`:
  - `peek_tail()` does not consume unread `drain()` output.
  - Monitored `notify_on_exit=True` sessions survive past `idle_timeout` and past 600s foreground cap.
  - `terminate_owned()` enforces `owner_session_key` isolation and cancels pending continuations.
  - `ProcessObserver` receives exact ordered lifecycle transitions (including `terminate_by_owner` and `close_all`).
  - Existing SQLite rows without `summary` still deserialize cleanly.
- `pytest tests/test_exec_session.py tests/test_process_completion.py tests/test_shell_tool.py -v`
- `ruff check kohaku/agent/tools/exec_session.py kohaku/agent/tools/shell.py kohaku/process_completion.py`

---

## Stage 2 — Event Bus, AgentLoop Injection & Composition Wiring

**Commit message:** `feat(bus,agent): wire managed process lifecycle events through MessageBus`

**Scope:**
- `kohaku/bus/runtime_events.py`:
  - Add `ProcessStateChanged(AgentEvent)` with `context: RuntimeEventContext` and `process: ProcessSnapshot`.
- `kohaku/bus/outbound_events.py`:
  - Add `ProcessPayload(TypedDict)` and `ProcessStateEvent(AgentEvent)`.
- `kohaku/agent/loop.py`:
  - Allow optional `exec_session_manager: ExecSessionManager | None = None` injection in `AgentLoop.__init__` (keeps default construction for SDK/test callers).
  - Keep `kohaku/agent/runner.py` completely unchanged.
- `kohaku/session/webui_turns.py`:
  - Subscribe `WebuiTurnCoordinator` to `ProcessStateChanged` and publish `ProcessStateEvent` to `websocket` (matching `_handle_goal_state_changed`).
- `kohaku/cli/gateway_runtime.py`:
  - Construct `ExecSessionManager` at the composition root, bridge `ProcessObserver` → `MessageBus` (`ProcessStateChanged`), attach `ProcessCompletionRuntime`, pass into `AgentLoop`, and pass narrow process read/terminate callbacks into WebSocket `GatewayServices`.

**Tests & Gates:**
- Unit tests covering `ProcessStateChanged` → `WebuiTurnCoordinator` → `ProcessStateEvent` fan-out (including non-websocket sessions being ignored by WebUI projection, and `cancel_session` / `terminate_by_owner` emitting terminal events).
- `pytest tests/test_webui_turns.py tests/test_runtime_events.py -v` (and affected gateway tests)
- `ruff check kohaku/bus/ kohaku/agent/loop.py kohaku/session/webui_turns.py kohaku/cli/gateway_runtime.py`

---

## Stage 3 — Gateway & Mobile Remote Edge Control Plane (HTTP Reads, WS Mutation, Wire Projection)

**Commit message:** `feat(webui,remote): expose session process snapshots, peek output, and WS terminate control`

**Scope:**
- `kohaku/webui/session_processes.py` (new):
  - Reconcile live `ExecSessionManager` snapshots with persisted `ProcessCompletionRuntime` records for a session into typed `ProcessPayload` entries.
  - Build bounded output-tail responses (live `peek_tail()` or settled persisted output).
- `kohaku/webui/outbound_wire.py` & `kohaku/webui/outbound_projection.py`:
  - Add `ProcessStateWirePayload` (`event: "process_state"`) and encoder.
  - Project `ProcessStateEvent` directly to subscribed WS clients (both Desktop and Mobile) without touching legacy WebUI transcript JSONL.
- `kohaku/webui/gateway_services.py`:
  - Add typed optional callbacks: `list_session_processes`, `read_session_process_output`, `terminate_session_process`.
- `kohaku/webui/ws_http.py`:
  - Add authenticated `GET /api/sessions/{key}/processes` and `GET /api/sessions/{key}/processes/{process_id}/output`.
- `kohaku/webui/inbound_commands.py`:
  - Add authenticated WS mutation `process.terminate` (`chat_id`, `process_id`) enforcing chat attachment, mobile scope revalidation, and connection request locking.
- `kohaku/remote/contracts/operations-v1.json`, `kohaku/remote/edge.py`, `kohaku/remote/operations.py`:
  - Register `/api/sessions/{key}/processes` and `/api/sessions/{key}/processes/{process_id}/output` in `operations-v1.json` (`scope: "chat.read"`) and `_MOBILE_API_ROUTES`.
  - Allow WS mutation `process.terminate` in `mobile_mutation_allowed` (`"owner" in scopes and "chat.write" in scopes`) and `operations-v1.json` so Mobile App parity is enforced by contract tests.

**Tests & Gates:**
- Route, WS, and remote-edge security tests in `kohaku/channels/websocket/tests/test_websocket_http_routes.py`, `test_websocket_channel.py`, and `tests/test_remote_*.py`:
  - Unauthorized/cross-session reads return 401/404.
  - Mobile remote edge forwards `GET /api/sessions/{key}/processes` and `output` with `chat.read` scope and rejects unauthorized scopes.
  - `process.terminate` requires attached chat and valid mobile `owner` + `chat.write` scopes; stops only the targeted process.
  - Reconnect HTTP snapshot reconciles live + persisted `done`/`cancelled`/`unknown` records.
  - `process_state` WS frames are delivered live and never appended to WebUI transcript JSONL.
- `pytest kohaku/channels/websocket/tests/ tests/test_remote_edge.py tests/test_remote_operations.py -v`
- `ruff check kohaku/webui/ kohaku/channels/websocket/ kohaku/remote/`

---

## Stage 4 — Shared Desktop & Mobile App UI (`webui/src/`) Live Status & Processes Panel

**Commit message:** `feat(webui): display live background shells, output tail, and stop controls`

**Scope:**
- `webui/src/lib/types.ts` & `webui/src/lib/api.ts`:
  - Add `SessionProcess` / `SessionProcessOutput` types and `fetchSessionProcesses`, `fetchSessionProcessOutput`, and WS `terminateSessionProcess` (`process.terminate`) client helpers.
- `webui/src/hooks/useKohakuStream.ts` & `webui/src/hooks/useSessionProcesses.ts` (new):
  - Handle live `process_state` WS events and reconcile via HTTP on session attach, WS reconnect (Mobile wake/Tailscale reconnect), and visibility/window focus restore (Desktop hidden-window resume).
- `webui/src/components/thread/SessionProcessList.tsx` (new):
  - Render running/resuming/recent background shells with command summary, status badge, ticking elapsed time, `Resumes on exit` badge, touch-friendly expandable live output tail (pulled on demand), and Stop button.
- `webui/src/components/thread/SessionInfoPopover.tsx`, `ThreadInspector.tsx`, `ThreadHeader.tsx`, `ThreadShell.tsx`:
  - Add compact, narrow-viewport-safe live pill when any process is `running` or `continuation_state` is `ready`/`dispatching` (opens desktop inspector dock or mobile full-screen sheet).
  - Add **Processes** section/view to the session summary card and inspector.
- i18n keys in `webui/src/locales/` (matching existing `thread.sessionInfo.*` conventions).

**Tests & Gates:**
- Frontend unit/component tests (`useSessionProcesses`, `SessionProcessList`, `SessionInfoPopover`, `useKohakuStream` `process_state` handling, narrow mobile viewport rendering).
- `cd webui && bun run test`
- `cd webui && bun run build` (updates bundled dist if applicable per PR convention; verify cleanly).

---

## Stage 5 — Retire Zombie Heartbeat Prompts & Align Runtime Guidance

**Commit message:** `refactor(prompts,skills): retire inactive HEARTBEAT.md watch guidance and align docs`

**Scope:**
- `kohaku/agent/context.py`:
  - Replace hardcoded `HEARTBEAT.md` advice in `PromptSection("scheduling_guidance")` with truthful guidance covering `cron` and managed background `exec` (`notify_on_exit`).
- `kohaku/templates/AGENTS.md`, `kohaku/templates/HEARTBEAT.md`, `kohaku/skills/cron/SKILL.md`:
  - Remove instructions telling agents to use `HEARTBEAT.md` for active background watches.
  - Clearly document managed `exec` background processes (`yield_time_ms` + `notify_on_exit=True`) vs. `cron` vs. `kohaku trigger`.
- `docs/architecture.md`, `docs/webui.md`, `docs/websocket.md`:
  - Document the Managed Process Control Plane, WS `process_state` event, `process.terminate` action, and HTTP endpoints.
- Keep `HeartbeatConfig` in `kohaku/config/schema.py` intact as an inert deprecated field so `kohaku/_migration_preflight.py` and existing user configs remain backward-compatible.

**Tests & Gates:**
- Update prompt/template/skill contract tests (`tests/test_context*.py`, `tests/test_skills*.py`, `tests/test_migration_preflight.py`).
- Verify `_migration_preflight.py` still passes unchanged.

---

## Final PR Verification Checklist

Before opening / marking the PR ready for review:
1. Run affected + full Python test suite (`pytest`) and lint (`ruff check kohaku/`).
2. Run strict type checking (`uv run --no-sync basedpyright`) and verify zero new diagnostic signatures via `scripts/check_type_regressions.py` if any pre-existing debt remains.
3. Run WebUI tests and production build (`cd webui && bun run test && bun run build`).
4. Verify git history has clean, atomic stage commits matching Stages 0–5 with no unrelated formatting churn.
5. Manual end-to-end verification in a live gateway + WebUI:
   - Run a managed background shell (`exec` with `yield_time_ms` and `notify_on_exit=True`).
   - Confirm live pill appears immediately after the turn yields.
   - Open Processes panel, inspect live output tail without breaking agent `exec_session` polling, reload browser to verify reconnect reconciliation, test per-process **Stop**, and test natural exit wake-up continuation.
