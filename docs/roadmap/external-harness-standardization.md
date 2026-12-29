Status: implemented
Area: harness | agent | board | projects | webui
Updated: 2026-12-29

# External Harness Standardization (Antigravity ACP & Claude Code SDK)

## Context & Verified Baseline

- **Baseline commit:** `staging` at `2e0cff94c` (initial audit captured at `222f3d54f`; re-reviewed against current `staging` on 2026-12-29).
- **Test baseline:** `pytest tests/harness/ -q` — **73 isolated unit tests** per adapter/bridge. They do not yet exercise end-to-end Kohaku feature contracts such as Board mutations, Projects reporting, runtime context injection, artifacts/media, dynamic crash recovery, Stop/Steer upgrades, or two-way delegation with Antigravity and Claude Code.
- **Installed SDK verified in `.venv`:** **`claude-agent-sdk 0.2.188`** *(previously misnoted as `0.2.193`)*. Verified directly via introspection on `0.2.188`:
  - `ClaudeSDKClient.query(self, prompt: str | AsyncIterable[dict[str, Any]], session_id: str = 'default') -> None` supports multimodal `AsyncIterable` prompts.
  - `ResultMessage` exposes both `usage` and `model_usage`, plus `duration_ms`, `duration_api_ms`, `total_cost_usd`, `errors`, `api_error_status`, and `terminal_reason` for native-auth usage accounting.
- **Related canonical docs:** [Architecture](../architecture.md) · [Claude Code Harness Design](../architecture/coding-harness-session-design.md)

Recent refactors enabled both Google Antigravity (`antigravity_acp`, via `agy acp --stdio`) and Claude Code (`claude_sdk`, via Claude Agent SDK) as separate execution harnesses behind `ExternalHarnessRunner`. However, several Kohaku features (notably **Board notes/reminders**, **Projects reporting**, **Artifacts & Media**, **runtime context**, **delegated children**, and **dynamic recovery/run control**) are misaligned because host contracts are not enforced through one Kohaku-facing seam.

In addition, Claude Code SDK differs from Antigravity in how it obtains models: Antigravity is provider-coupled (`agy` OAuth subscription), whereas Claude Code SDK will support both **Kohaku-bridged custom/local/API models** and **future native Claude subscription auth**, with separate underlying external session stores that appear seamlessly inside normal Kohaku chats.

---

## Agreed Architectural Decisions

1. **D1 — Seamless per-turn model switching in every chat (including Gemini inside Claude Code chats)**
   - Do **not** block or hide `antigravity/*` (Gemini) or future Claude subscription models inside chats created with **Harness = Claude**.
   - Routing is resolved per turn from `(session harness_binding, selected runtime.provider)` with per-slot external session resume and delta/full cross-backend handoff. Switching e.g. `Claude Code (custom) → Gemini → Claude Code (custom)` preserves the chat's `harness_binding`, `locked_workspace`, and context on both sides.

2. **D2 — New-chat Harness dropdown stays `Kohaku` vs `Claude` only**
   - Do **not** expose Antigravity in the new-chat **Harness** dropdown (`HarnessControl.tsx`), because Antigravity does not accept custom models and there is no plan to add that.
   - Both **Antigravity Gemini** and **future Claude subscription** models are picked in the standard **Model Picker** and route automatically underneath while appearing as normal Kohaku sessions in the UI.

3. **D3 — Separate external sessions & isolated auth dir for future Claude subscription**
   - Keep `claude_sdk:kohaku_bridge` (custom/local/API models, state in `effective_root / ".claude-sdk"`) and `claude_sdk:harness_native_auth` (future Claude subscription, dedicated Kohaku-managed `CLAUDE_CONFIG_DIR`, e.g. `effective_root / ".claude-native-auth"`) completely separate underneath — separate state directory and separate `external_resume` slot.
   - This avoids session-store collisions and Anthropic thinking-block signature mismatches across custom-model vs Anthropic OAuth turns while displaying all turns seamlessly inside the normal Kohaku chat UI.
   - In `harness_native_auth` mode, selectively preserve Linux keyring/XDG env keys (`XDG_*`, `DBUS_SESSION_BUS_ADDRESS`, `GNOME_KEYRING_CONTROL`) needed for OAuth credentials.
   - **Defer Claude OAuth login UI** until the Claude subscription is ready.

4. **D4 — Full two-way Kohaku delegation (Option A)**
   - Support **both** directions:
     - **(a) Kohaku → External harness:** Kohaku delegates children onto `claude_sdk` or `antigravity_acp`.
     - **(b) External harness → Kohaku subagents:** Both Gemini (Antigravity) and Claude Code can call Kohaku's bridged `explore`, `plan_task`, `delegate_task`, `review_work`, and `followup_child` tools with full canonical A3 invariants (`CapturedToolBindings`, `ArtifactReader`, and real writer-committed `SourceToolIntentBinding`).

5. **D5 — Single Kohaku-facing External Harness Interface (all 5 phases)**
   - Build a clean hexagonal (ports-and-adapters) boundary so Kohaku core (`AgentLoop`, `delegation.py`, `recovery.py`, `run_control.py`, WebUI/wire) never special-cases `"claude_sdk"` or `"antigravity_acp"`.
   - All Kohaku host features live once in the shared harness host layer; each external harness is a thin transport adapter validated by one shared conformance test suite.

---

## Feature Parity Audit & Codebase Review Findings

| Kohaku Feature | Native (`AgentRunner`) | Antigravity ACP (`antigravity_acp`) | Claude Code SDK (`claude_sdk`) | Primary Root Cause |
| --- | :---: | :---: | :---: | --- |
| **Board reads** (`notes`/`reminders` list/get/search) | Yes | Yes | Partial (dropped in Home/read-only) | `claude_sdk` drops bridged tools when `write_scope is not None` ([direct.py](../../kohaku/harness/direct.py#L263-L267), [claude_sdk.py](../../kohaku/harness/claude_sdk.py#L300-L304)) |
| **Board writes** (create/update/pin/delete/remind/snooze) | Yes | Broken | Broken | `_execute_bridged_tool` runs with `tool_execution=None` ([direct.py](../../kohaku/harness/direct.py#L277-L283)); `BoardTool.execute` requires `ctx.tool_execution_id` ([tools.py](../../kohaku/board/tools.py#L156-L158)) |
| **Project worker reporting** (`report_work_update`) | Yes | Broken | Broken | Same missing `ToolExecutionIdentity` ([reporting_tool.py](../../kohaku/projects/reporting_tool.py#L592-L596)) |
| **Runtime context** (date/time/tz, Projects/Home, worker assignment, `/goal`, `update_plan`, `/skill`) | Yes | Missing | Missing | External turns bypass `_resolve_runtime_context_for_request` ([loop.py](../../kohaku/agent/loop.py#L3507-L3533), [loop.py](../../kohaku/agent/loop.py#L5304-L5530)) |
| **Artifacts & generated media** (`publish_artifact`, `generate_image`, media MCP) | Yes | Dropped | Dropped | `_to_mcp_tool_result` discards `ToolOutcome.media_artifacts` & `session_artifacts` ([direct.py](../../kohaku/harness/direct.py#L89-L125)); downstream writer & hook already support them |
| **Delegation tools called *from* harness** (`explore`, `plan_task`, `delegate_task`, `review_work`, `followup_child`) | Yes | Broken | Broken | Missing `CapturedToolBindings`, `ArtifactReader`, and committed `SourceToolIntentBinding` ([delegation.py](../../kohaku/agent/delegation.py#L1718), [delegation.py](../../kohaku/agent/delegation.py#L1743-L1764), [delegation.py](../../kohaku/agent/delegation.py#L1859-L1865)) |
| **Delegated child running *on* harness** | Yes | Broken | Yes | `execute_child_turn` checks `admission.harness == "claude_sdk"` ([loop.py](../../kohaku/agent/loop.py#L1888), [loop.py](../../kohaku/agent/loop.py#L2008)); `_claude_policy`, child launch, follow-up, and auth hardcode `CLAUDE_TOOL_NAMES` |
| **Stop & Steer (`SessionRunController`)** | Yes | Broken on dynamic turns | Yes | `persist_admitted_run` runs before runtime resolution, leaving dynamic turns on `TaskRunControlAdapter` / `harness_kind="native"` ([loop.py](../../kohaku/agent/loop.py#L7682-L7835)) |
| **Gateway restart crash recovery** | Yes | Skipped on dynamic turns | Yes | `recovery.py` gates `_recover_external_run` on `if binding is not None:` ([recovery.py](../../kohaku/session/recovery.py#L492-L501)) |
| **Private roots & `write_scope` path guard** | Yes | Incomplete | Yes | `antigravity_acp._handle_inbound` checks `write_scope == ()`, not `private_roots` or bounded non-empty `write_scope` ([antigravity_acp.py](../../kohaku/harness/antigravity_acp.py#L285-L311)); see permission-interception caveat below |
| **Image attachments & extra folder grants** | Yes | Yes | Missing | `claude_sdk` ignores `request.image_paths` ([claude_sdk.py](../../kohaku/harness/claude_sdk.py#L646)); `loop.py` only passes `sandbox_command_dirs` to `antigravity_acp` ([loop.py](../../kohaku/agent/loop.py#L5378-L5381)) |
| **Claude model transport flexibility** | N/A | N/A (`agy` coupled) | Bridge-only | `ClaudeSDKBackend.start()` unconditionally launches `LoopbackAnthropicBridge` ([claude_sdk.py](../../kohaku/harness/claude_sdk.py#L172)) |
| **WebUI / wire badges & capabilities** | Yes | Hardcoded to Claude | Yes | `harness_capabilities()`, `outbound_wire.py`, `ws_http.py`, `transcript.py`, `session_projection.py`, and `webui/src/` special-case `"claude_sdk"` |

### Detailed Verified Root Causes

1. **Missing `ToolExecutionIdentity` & `ExternalToolBatchReady` ordering**
   - Native runs bind a writer-minted `ToolExecutionIdentity` onto `RequestContext` in [runner.py](../../kohaku/agent/runner.py#L355-L420) using `SourceTurnWriter.bind_tool_executions(...)` ([turn_writer.py](../../kohaku/session/turn_writer.py#L668-L680)).
   - External bridged calls execute through `_execute_bridged_tool` ([direct.py](../../kohaku/harness/direct.py#L277-L283)) with `tool_execution=None`. Every mutating **Board** call fails at [tools.py](../../kohaku/board/tools.py#L156-L158) (`"Missing tool execution identity."`), and **`report_work_update`** fails at [reporting_tool.py](../../kohaku/projects/reporting_tool.py#L592-L596).
   - **Codebase review finding:** In [claude_sdk.py](../../kohaku/harness/claude_sdk.py#L659-L700), `ExternalToolBatchReady()` currently fires on `StreamEvent(type="message_stop")` *before* `AssistantMessage` yields `ToolUseBlock`s, so `write_batch()` does not commit before MCP tool execution runs. Emitting `ExternalToolBatchReady()` right after `AssistantMessage` tool blocks (and having `BridgedToolHost` flush queued intents on ACP `tools/call`, with a writer-minted fallback `SourceTurnWriter.mint_bridged_execution_identity(...)` only for non-intent tools if a batch is already open) lets bridged calls bind real canonical `SourceToolExecutionIdentity` and `SourceToolIntentBinding` from `SourceTurnWriter.begin_tool_batch(...)` without weakening `validate_tool_intent_binding` ([turn_writer.py](../../kohaku/session/turn_writer.py#L705-L760)).

2. **Bypassed runtime context providers**
   - Native turns call `_resolve_runtime_context_for_request` ([loop.py](../../kohaku/agent/loop.py#L3507-L3533)), which injects local date/time & timezone (critical for scheduling Board reminders), Projects/Home overview & linked worker assignment context, active `/goal` & `update_plan` state, CLI apps, and explicit `/skill` blocks.
   - External harness turns ([loop.py](../../kohaku/agent/loop.py#L5304-L5530)) skip this pipeline and only append static guidance (`HOME_DISPATCH_GUIDANCE` or the short `external_prompt` worker reminder).

3. **Dropped bridged artifacts (downstream wiring already exists)**
   - `_to_mcp_tool_result` ([direct.py](../../kohaku/harness/direct.py#L89-L125)) discards `ToolOutcome.media_artifacts` and `ToolOutcome.session_artifacts`, so `publish_artifact`, `generate_image`, and media MCP tools never populate canonical session records or the Artifacts/Media panels.
   - **Codebase review finding:** Both downstream sinks already accept these fields — `SourceTurnWriter.record_tool_result` ([turn_writer.py](../../kohaku/session/turn_writer.py#L553-L570)) persists `media_artifacts` and `session_artifacts`, and `ProgressHook.on_provider_tool_event` ([progress_hook.py](../../kohaku/agent/progress_hook.py#L150-L158)) forwards both to live clients. Only `BridgedToolHost` side-channel capture plus forwarding in `ExternalHarnessRunner._Turn.flush_tools()` ([runner.py](../../kohaku/harness/runner.py#L631-L640)) are missing.

4. **Bridged delegation *from* external harnesses fails**
   - `delegation.py` requires `turn_context.active_tool_bindings` (`CapturedToolBindings`) at [delegation.py](../../kohaku/agent/delegation.py#L1718).
   - `delegation.py` uses `turn_context.artifact_reader` at [delegation.py](../../kohaku/agent/delegation.py#L1743-L1764); currently `artifact_reader` is instantiated only inside `AgentRunner` via `_artifact_reader_factory` ([loop.py](../../kohaku/agent/loop.py#L1118)).
   - `delegate_task(background=True)` and `followup_child` validate a durable `SourceToolIntentBinding` against committed canonical events ([delegation.py](../../kohaku/agent/delegation.py#L1859-L1865), [delegation.py](../../kohaku/agent/delegation.py#L3081-L3090), [delegation.py](../../kohaku/agent/delegation.py#L3371-L3374), [turn_writer.py](../../kohaku/session/turn_writer.py#L705-L760)).

5. **Delegated child policy & authorization hardcoded to Claude tool names**
   - [loop.py](../../kohaku/agent/loop.py#L1888) and [loop.py](../../kohaku/agent/loop.py#L2008) check `admission.harness == "claude_sdk"` instead of `is_external_harness(admission.harness)`.
   - [loop.py](../../kohaku/agent/loop.py#L2072) checks `"Bash" in (child.external_policy.allowed_tools or ())`.
   - `_authorize_claude_child_tool` ([loop.py](../../kohaku/agent/loop.py#L2088-L2121)) only maps `CLAUDE_TOOL_NAMES` and Claude argument keys (`file_path`, `notebook_path`, `command`), rejecting Antigravity tool names (`view_file`, `write_to_file`, `replace_file_content`, `multi_replace_file_content`, `run_command`, `find_by_name`, `grep_search`) and keys (`TargetFile`, `Path`, `AbsolutePath`, `CommandLine`).
   - **Codebase review finding:** `delegation.py` hardcodes `CLAUDE_TOOL_NAMES` in **all three** places: `_claude_policy` ([delegation.py](../../kohaku/agent/delegation.py#L1602-L1627)), initial child launch ([delegation.py](../../kohaku/agent/delegation.py#L2041)), and the **child follow-up path** ([delegation.py](../../kohaku/agent/delegation.py#L3533-L3551)).
   - **Fix:** `ExternalToolPolicy.allowed_tools` speaks **canonical Kohaku tool names** (`read_file`, `write_file`, `edit_file`, `exec`, `find_files`, `grep`, etc.), with adapter-specific translation owned by `HarnessSpec`.

6. **Dynamic Stop/Steer, approval kind misclassification, and Stop race**
   - `persist_admitted_run` ([loop.py](../../kohaku/agent/loop.py#L7682-L7835)) executes *before* `_process_message` resolves `LLMRuntime`, so dynamic external turns stay registered with `TaskRunControlAdapter` and `harness_kind="native"`.
   - **Codebase review finding:** Because `harness_kind` stays `"native"`, `pending_approvals_for_key` ([loop.py](../../kohaku/agent/loop.py#L2762)) misclassifies dynamic Antigravity live approvals as `kind="native"` instead of `"external_harness"`.
   - **Codebase review finding:** `ExternalTaskRunControlAdapter.request_stop()` ([run_control.py](../../kohaku/agent/run_control.py#L119-L126)) only invokes `runner.stop(session_key)`, which can miss cancellation if Stop arrives before `ExternalHarnessRunner.run()` registers the session. Adding a fallback `active_task` closes that race.
   - **Fix:** Upgrade `ActiveRunHandle.harness_kind` and `ActiveRunHandle.adapter` right before entering `ExternalHarnessRunner` (preserving `admit_steer` and `fallback_task`).

7. **Gateway restart crash recovery skipped on dynamic turns**
   - [recovery.py](../../kohaku/session/recovery.py#L492-L501) gates `_recover_external_run` behind `if binding is not None:`, ignoring `EXTERNAL_ACTIVE_RUN_KEY` written by dynamic turns ([direct.py](../../kohaku/harness/direct.py#L210-L212)).
   - **Codebase review finding:** `_recover_external_run` ([recovery.py](../../kohaku/session/recovery.py#L529-L585)) does not depend on `binding` at all and already operates directly on `EXTERNAL_ACTIVE_RUN_KEY` — simply check `EXTERNAL_ACTIVE_RUN_KEY` independently of `external_binding(metadata)`.

8. **Antigravity ACP path enforcement & permission-interception caveat**
   - `_handle_inbound` ([antigravity_acp.py](../../kohaku/harness/antigravity_acp.py#L285-L311)) enforces `write_scope == ()`, but does not check `private_roots` (`.kohaku`, `.ssh`, `.aws`) or bounded non-empty `write_scope` paths.
   - **Important caveat:** `_handle_inbound` only executes when `agy` sends `session/request_permission`. In `full_access` (`mode="auto"`, [antigravity_acp.py](../../kohaku/harness/antigravity_acp.py#L352)) or for built-in reads `agy` auto-approves, `_handle_inbound` may not be invoked. `ExternalPathPolicy` enforcement in `_handle_inbound` must be paired with `agy --sandbox` and real `agy acp` verification of which tools request permission.
   - `_unwrap_tool_call` ([antigravity_acp.py](../../kohaku/harness/antigravity_acp.py#L88-L95)) currently unwraps only `call_mcp_tool` with `ServerName == "kohaku"`; broaden it to handle direct/prefixed Kohaku MCP tool names if `agy` changes its invocation shape.

9. **Claude Code SDK parity & dual-transport caveats**
   - Bridged Kohaku tools are suppressed whenever `write_scope is not None` ([direct.py](../../kohaku/harness/direct.py#L263-L267), [claude_sdk.py](../../kohaku/harness/claude_sdk.py#L300-L304)), breaking Board/Home tools in read-only sessions (only `direct.py` has an ad-hoc `binding.harness == "antigravity_acp"` exception).
   - `request.image_paths` is ignored ([claude_sdk.py](../../kohaku/harness/claude_sdk.py#L646)) even though installed `claude-agent-sdk 0.2.188` accepts `AsyncIterable[dict[str, Any]]` in `ClaudeSDKClient.query`.
   - `sandbox_command_dirs` is only forwarded when `binding.harness == "antigravity_acp"` ([loop.py](../../kohaku/agent/loop.py#L5378-L5381)).
   - `ClaudeSDKBackend.start()` ([claude_sdk.py](../../kohaku/harness/claude_sdk.py#L172)) unconditionally spawns `LoopbackAnthropicBridge`.
   - `_SAFE_ENV` ([claude_sdk.py](../../kohaku/harness/claude_sdk.py#L60-L64)) strips `XDG_*`, `DBUS_SESSION_BUS_ADDRESS`, and `GNOME_KEYRING_CONTROL` (unlike [acp_client.py](../../kohaku/harness/acp_client.py#L16-L22)); `harness_native_auth` mode must selectively include these for Linux OAuth/keyring access.
   - Note for the future Claude subscription provider: internal tool-free calls (title generation, auto-review, compaction) will need a single-shot tool-free fallback or helper-model routing, mirroring `AntigravityACPProvider.chat()` ([antigravity_provider.py](../../kohaku/providers/antigravity_provider.py#L176-L188)).

10. **Hardcoded `"claude_sdk"` checks across core, wire, and WebUI**
    - **Backend:** `claude_sdk.harness_capabilities()` ([claude_sdk.py](../../kohaku/harness/claude_sdk.py#L113-L118)), error strings in [runner.py](../../kohaku/harness/runner.py#L551), [runner.py](../../kohaku/harness/runner.py#L565), and [direct.py](../../kohaku/harness/direct.py#L223), `SessionManager.create_external_chat` ([manager.py](../../kohaku/session/manager.py#L4156-L4168)), [inbound_commands.py](../../kohaku/webui/inbound_commands.py#L857-L892), [outbound_wire.py](../../kohaku/webui/outbound_wire.py#L343), [transcript.py](../../kohaku/webui/transcript.py#L4140), [ws_http.py](../../kohaku/webui/ws_http.py#L493), [ws_http.py](../../kohaku/webui/ws_http.py#L6166), [ws_http.py](../../kohaku/webui/ws_http.py#L6416), [ws_http.py](../../kohaku/webui/ws_http.py#L6471), and [session_projection.py](../../kohaku/webui/session_projection.py#L11), [session_projection.py](../../kohaku/webui/session_projection.py#L71-L73).
    - **Mobile/Remote (`kohaku/remote/`):** Verified that `kohaku/remote/` proxies `/mobile/v1/sessions/{key}/delegated-children` through gateway `mobile_delegated_children_payload` without hardcoding `"claude_sdk"`. Still verify `kohaku/remote/contracts/operations-v1.json`, `edge.py`, and `operations.py` if any `harness_capabilities` or `harness_binding` payload shape changes.
    - **WebUI (`webui/src/`):** [types.ts](../../webui/src/lib/types.ts#L719-L727), [delegated-child-projection.ts](../../webui/src/lib/delegated-child-projection.ts#L236), [delegated-child-projection.ts](../../webui/src/lib/delegated-child-projection.ts#L363), [SubagentList.tsx](../../webui/src/components/thread/SubagentList.tsx#L102), [DelegatedChildHistoryOverlay.tsx](../../webui/src/components/thread/DelegatedChildHistoryOverlay.tsx#L883), [MessageBubble.tsx](../../webui/src/components/MessageBubble.tsx#L143), and [ChatList.tsx](../../webui/src/components/ChatList.tsx#L615), [ChatList.tsx](../../webui/src/components/ChatList.tsx#L630). Brand asset `webui/public/brand/antigravity.svg` already exists for a generalized `<HarnessBadge />`. (`HarnessControl.tsx` stays `Kohaku` vs `Claude` per D2; note `webui/src/components/thread/ThreadShell.tsx` currently carries unrelated uncommitted browser-panel changes to preserve.)

> **Note on Board specifically:** On Antigravity/Gemini, every mutating Board call (`notes` create/update/pin/delete, `reminders` create/complete/snooze/reschedule/cancel) hits `"Missing tool execution identity."`, reminder scheduling lacks injected local date/time/timezone, and interrupted dynamic turns lack external crash recovery and `ExternalTaskRunControlAdapter` Stop/Steer binding.

---

## Target Architecture — Kohaku-Facing External Harness Interface

```text
                        ┌──────────────────────────────────────────────┐
                        │            KOHAKU CORE (AgentLoop)           │
                        │ Board · Projects · Delegation · Artifacts ·  │
                        │ Recovery · RunControl · Desktop/Mobile UI    │
                        └──────────────────────┬───────────────────────┘
                                               │
                               One Kohaku-facing Harness Seam
                      (no hardcoded "claude_sdk" / "antigravity" checks)
                                               │
┌──────────────────────────────────────────────▼──────────────────────────────────────────────┐
│                               KOHAKU HARNESS PLATFORM LAYER                                 │
│                                                                                             │
│ 1. HarnessRegistry & Turn Router (kohaku/harness/registry.py)                               │
│    • Registered harnesses, availability, capabilities, tool/arg normalization maps,         │
│      and ModelTransportMode (kohaku_bridge | harness_native_auth | provider_coupled)        │
│    • resolve_turn_execution(binding, runtime) -> TurnExecutionPlan                          │
│                                                                                             │
│ 2. KohakuHarnessHost (direct.py/host.py + runner.py + policy.py)                            │
│    • Unified per-slot resume & delta/full cross-backend handoff                             │
│    • BridgedToolHost: ToolExecutionIdentity, CapturedToolBindings, ArtifactReader,          │
│      SourceToolIntentBinding (Option A), media/session artifact side-channel                │
│    • External runtime context assembly (tz/time, Projects/Home, assignment, /goal, /skill)  │
│    • Shared ExternalPathPolicy (private_roots, write_scope, sandbox_command_dirs,           │
│      decoupled from allow_bridged_tools)                                                    │
│    • Unified Stop/Steer (run-control upgrade + fallback_task), recovery, child auth, UI     │
└──────────────────────┬───────────────────────────────────────────────┬──────────────────────┘
                       │      Thin ExternalHarnessAdapter Protocol     │
           ┌───────────▼────────────┐                     ┌────────────▼────────────┐
           │ AntigravityACPBackend  │                     │    ClaudeSDKBackend     │
           │  (antigravity_acp.py)  │                     │     (claude_sdk.py)     │
           ├────────────────────────┤                     ├─────────────────────────┤
           │ • agy acp --stdio      │                     │ • claude-agent-sdk      │
           │ • LoopbackMCPBridge    │                     │ • SdkMcpTool bridge     │
           │ • ACP session/model/   │                     │ • Dual transport seam:  │
           │   thought_level config │                     │   - kohaku_bridge       │
           │ • ACP stream -> events │                     │     (.claude-sdk +      │
           │ • Broadened MCP unwrap │                     │      LoopbackBridge)    │
           │                        │                     │   - harness_native_auth │
           │                        │                     │     (separate auth dir, │
           │                        │                     │      keyring env,       │
           │                        │                     │      ResultMessage      │
           │                        │                     │      usage accounting)  │
           │                        │                     │ • Multimodal images &   │
           │                        │                     │   sandbox_command_dirs  │
           └────────────────────────┘                     └─────────────────────────┘
                       │                                               │
                       └───────────────────────┬───────────────────────┘
                                               ▼
                             Shared Conformance Test Suite
                        (tests/harness/test_harness_conformance.py)
```

### Unified Per-Turn Routing Matrix

`resolve_turn_execution(binding, runtime)` resolves every turn from `(chat base harness, selected model)` into either native execution or a `TurnExecutionPlan(harness, transport_mode, resume_slot, persist_session_binding)`:

| Chat Base Harness | Selected Model | Runs On | `ModelTransportMode` | External `resume_slot` |
| --- | --- | --- | --- | --- |
| **Kohaku** | Custom / Local / API model | Kohaku Native | *(native)* | *(canonical history)* |
| **Kohaku** | `antigravity/*` (Gemini) | `antigravity_acp` | `provider_coupled` | `antigravity_acp` |
| **Kohaku** | Future Claude subscription | `claude_sdk` | `harness_native_auth` | `claude_sdk:harness_native_auth` |
| **Claude** | Custom / Local / API model | `claude_sdk` | `kohaku_bridge` | `claude_sdk:kohaku_bridge` |
| **Claude** | `antigravity/*` (Gemini) | `antigravity_acp` | `provider_coupled` | `antigravity_acp` |
| **Claude** | Future Claude subscription | `claude_sdk` | `harness_native_auth` | `claude_sdk:harness_native_auth` |

Dynamic routing inside a `claude_sdk`-bound chat runs with `persist_session_binding=False` so `HARNESS_BINDING_KEY` and `locked_workspace` remain immutable (`validate_harness_update` stays satisfied).

### Per-Slot Resume & Delta Handoff Contract

Each external slot stores `{session_id, last_event_id, workspace}` under `external_resume[slot]`:

- **Same slot, consecutive turn** (`last_event_id == pre_last_event_id` and same workspace) → direct resume; send only `current_message`.
- **Returning to an existing slot after another backend ran in between** (e.g., `Claude Code → Gemini → Claude Code`) → resume existing `session_id` and prepend a compact **delta handoff** containing only canonical turns committed since `last_event_id` (falling back seamlessly to a fresh session + full handoff if resume fails or workspace changed).
- **Fresh slot or changed workspace** → start a fresh session with `_build_cross_backend_handoff(...)`.

### Four Architectural Layers

1. **`HarnessRegistry`, Turn Router & `ModelTransportMode` (`kohaku/harness/registry.py`)**
   - Types: `ModelTransportMode = Literal["kohaku_bridge", "harness_native_auth", "provider_coupled"]`, `HarnessAvailability`, `HarnessSpec`, `HarnessRegistry`, `TurnExecutionPlan`, `resolve_turn_execution(...)`.
   - `HarnessSpec` is the single source of truth for:
     - `id`, `display_name`, `is_available()`, `capabilities` (`supports_direct_session`, `supports_dynamic_routing`, `supports_delegation`, `supports_images`, `supports_streaming_steer`, `model_transports`)
     - Tool normalization metadata: `canonical_to_native`, `native_to_canonical`, `arg_key_map`, `native_overlap_tools`, `read_only_tools`, `edit_tools`, `path_arg_keys`
     - Replaces scattered `claude_sdk_available()` / `antigravity_acp_available()` / `harness_capabilities()` / `CLAUDE_TOOL_NAMES` / `ANTIGRAVITY_TOOL_NAMES`.

2. **Shared `ExternalPathPolicy` (`kohaku/harness/policy.py`)**
   - Extracts workspace, `private_roots`, `write_scope`, `exact_write_paths`, `sandbox_command_dirs`, and canonical tool-capability checks out of `claude_sdk._Policy`.
   - Used identically by both `ClaudeSDKBackend` and `AntigravityACPBackend`.
   - Cleanly decouples **filesystem write scope** (`write_scope=()`) from **Kohaku bridged tool admission** (`allow_bridged_tools=True`).

3. **Shared Kohaku Host Layer (`kohaku/harness/direct.py` / `host.py` + `runner.py`)**
   - **`BridgedToolHost`**:
     - Binds real writer-owned `SourceToolExecutionIdentity` and `SourceToolIntentBinding` (after `ExternalToolBatchReady` commits the canonical tool batch, with `SourceTurnWriter.mint_bridged_execution_identity(...)` fallback for non-intent tools when a batch is already open) so **Board writes**, **`report_work_update`**, **`delegate_task(background=True)`**, and **`followup_child`** preserve idempotency and A3 provenance.
     - Attaches `CapturedToolBindings` and `ArtifactReader` (built from `_artifact_reader_factory`) onto `TurnContext` so **Option A delegation** works inside external harnesses.
     - Captures `ToolOutcome.media_artifacts` and `ToolOutcome.session_artifacts` via a per-call side-channel and forwards them into `ExternalHarnessRunner._Turn.flush_tools()`, where `SourceTurnWriter.record_tool_result` and `ProgressHook.on_provider_tool_event` already handle them.
   - **External runtime context assembly**:
     - Runs `_resolve_runtime_context_for_request(...)` before external dispatch and passes structured `runtime_context: tuple[RuntimeContextBlock, ...]` on `ExternalTurnRequest`.
     - Stable tool guidance goes into the harness system prompt on new sessions; dynamic turn context (local time/tz, Projects/Home overview, worker assignment, `/goal`, `update_plan`, `/skill`) attaches per turn so resumed sessions stay fresh.
   - **Unified external turn dispatch & lifecycle**:
     - Replaces the two duplicated external dispatch blocks in [loop.py](../../kohaku/agent/loop.py#L5338-L5530) with one path driven by `resolve_turn_execution(...)`.
     - Upgrades `ActiveRunHandle.harness_kind` and `ActiveRunHandle.adapter` before entering `ExternalHarnessRunner` (with `fallback_task` on `ExternalTaskRunControlAdapter`).
     - Reconciles `EXTERNAL_ACTIVE_RUN_KEY` in `recovery.py` regardless of whether `harness_binding` is set.
     - Routes child turns and child tool authorization via `is_external_harness(...)` and `HarnessSpec` canonical tool mappings.

4. **Thin Adapters & Shared Conformance Suite**
   - **`AntigravityACPBackend`** ([antigravity_acp.py](../../kohaku/harness/antigravity_acp.py)): `agy acp --stdio` transport, `LoopbackMCPBridge`, ACP session/config options, broadened MCP unwrapping, delegates path/tool policy to `ExternalPathPolicy` and `HarnessSpec`.
   - **`ClaudeSDKBackend`** ([claude_sdk.py](../../kohaku/harness/claude_sdk.py)): `claude-agent-sdk` lifecycle, `SdkMcpTool` bridge, fixed `ExternalToolBatchReady()` timing after `AssistantMessage` tool blocks, multimodal `AsyncIterable` `query()` for `image_paths`, `sandbox_command_dirs`, and dual `ModelTransportMode`:
     - `kohaku_bridge`: `.claude-sdk` state dir + `LoopbackAnthropicBridge`.
     - `harness_native_auth`: separate Kohaku-managed auth/state dir (e.g. `.claude-native-auth`), skips `LoopbackAnthropicBridge`, selectively passes Linux keyring/XDG env keys, and records usage from `ResultMessage.usage` / `model_usage` via `record_llm_call`.
   - **`tests/harness/test_harness_conformance.py`**: Parametrized contract tests run against every registered harness.

---

## Phased Implementation Plan & Verification Checklist

1. **Phase 1 — Registry, Turn Router & Shared Policy**
   - Add `kohaku/harness/registry.py` (`ModelTransportMode`, `HarnessAvailability`, `HarnessSpec`, `HarnessRegistry`, `TurnExecutionPlan`, `resolve_turn_execution`).
   - Add `kohaku/harness/policy.py` (`ExternalPathPolicy`, canonical tool-capability checks decoupled from `allow_bridged_tools`).
   - Update `kohaku/harness/backend.py` (`model_transport`, `allow_bridged_tools`, `runtime_context`, canonical `ExternalToolPolicy.allowed_tools`), `kohaku/providers/base.py` (optional `external_harness` / `model_transport` class attributes), and `kohaku/session/harness_binding.py` (registry-driven `EXTERNAL_HARNESSES` validation, per-slot resume keys).

2. **Phase 2 — Kohaku Host Bridge Parity**
   - Implement `BridgedToolHost` in `kohaku/harness/direct.py` (or `kohaku/harness/host.py`) with real writer `SourceToolExecutionIdentity` & `SourceToolIntentBinding`, `CapturedToolBindings`, `ArtifactReader`, and `media_artifacts` / `session_artifacts` side-channel capture.
   - Add `SourceTurnWriter.mint_bridged_execution_identity(...)` fallback in `kohaku/session/turn_writer.py` for out-of-band bridged calls when a batch is already open.
   - Update `kohaku/harness/runner.py` to flush queued tool intents safely on bridged calls, forward captured `media_artifacts` / `session_artifacts` in `_Turn.flush_tools()`, and use `spec.display_name` in error messages.
   - Consolidate `kohaku/agent/loop.py` external dispatch (`5338-5530`) onto one unified path calling `_resolve_runtime_context_for_request(...)` and per-slot resume + delta handoff.

3. **Phase 3 — Antigravity ACP & Core Lifecycle Alignment**
   - Update `kohaku/harness/antigravity_acp.py` to use `ExternalPathPolicy` (`private_roots` + bounded `write_scope` in `_handle_inbound`, verified against real `agy --sandbox` behavior) and broaden `_unwrap_tool_call`.
   - Update `kohaku/agent/delegation.py` (`_claude_policy`, initial child launch, follow-up path) and `kohaku/agent/loop.py` (`execute_child_turn`, external child authorization) to use `is_external_harness(...)`, canonical tool names, and `HarnessSpec`.
   - Add `fallback_task` to `ExternalTaskRunControlAdapter` (`kohaku/agent/run_control.py`) and upgrade `ActiveRunHandle` right before dynamic external dispatch in `loop.py` (fixing Stop, Steer, and `pending_approvals_for_key` classification).
   - Decouple `EXTERNAL_ACTIVE_RUN_KEY` recovery from `external_binding` in `kohaku/session/recovery.py`.
   - Generalize hardcoded `"claude_sdk"` projections and badges across `kohaku/session/manager.py`, `kohaku/webui/{inbound_commands,outbound_wire,transcript,ws_http,session_projection}.py`, and `webui/src/` (adding `<HarnessBadge />` using existing `webui/public/brand/antigravity.svg`; keeping `HarnessControl.tsx` as `Kohaku` vs `Claude` per D2; preserving unrelated uncommitted edits in `ThreadShell.tsx`).

4. **Phase 4 — Claude Code SDK Parity & Dual-Transport Seam**
   - Update `kohaku/harness/claude_sdk.py`:
     - Allow bridged Kohaku tools in read-only/Home sessions (`allow_bridged_tools=True`).
     - Move `ExternalToolBatchReady()` emission to immediately after `AssistantMessage` tool blocks.
     - Support `request.image_paths` via `AsyncIterable` multimodal `ClaudeSDKClient.query()`.
     - Forward `sandbox_command_dirs` for `claude_sdk` as well as `antigravity_acp`.
     - Implement `ModelTransportMode` seam: `kohaku_bridge` (`.claude-sdk` + `LoopbackAnthropicBridge`) vs `harness_native_auth` (isolated Kohaku-managed auth dir, selective Linux keyring/XDG env, skip bridge, `record_llm_call` from `ResultMessage.usage` / `model_usage`), without login UI.
     - Enable per-slot resume + delta handoff across `antigravity_acp`, `claude_sdk:kohaku_bridge`, and `claude_sdk:harness_native_auth` (including switching Claude Code → Gemini → Claude Code in the same chat).

5. **Phase 5 — Shared Conformance Suite & Verification**
   - Add `tests/harness/test_harness_conformance.py` parametrized across every registered harness covering:
     - Board `notes` & `reminders` reads + writes (`ToolExecutionIdentity`, SQLite mutation, invalidation)
     - `report_work_update` receipt commit
     - `publish_artifact` & `media_artifacts` persistence to `SourceTurnWriter` and `ProgressHook`
     - Runtime context delivery (timezone, Projects/Home overview, worker assignment, `/goal`, `update_plan`, `/skill`) on fresh and resumed turns
     - Read-only / Home mode (filesystem writes denied, bridged Kohaku tools allowed)
     - `private_roots` (`.kohaku`, `.ssh`, `.aws`) and bounded `write_scope` denial
     - Image attachment delivery
     - Two-way delegation (delegated child execution/auth/follow-up + external harness calling `explore`/`plan_task`/`delegate_task`/`review_work`/`followup_child`)
     - Stop, Steer, approval kind classification, and crash recovery (both `session_locked` and `model_dynamic`)
     - Cross-backend switching (`Claude Code → Gemini → Claude Code`) with delta handoff and separate `kohaku_bridge` / `harness_native_auth` slots
   - Verification commands:
     - `.venv/bin/pytest tests/harness/ -q`
     - Affected Board, Projects, delegation, recovery, run-control, and WebUI backend test suites
     - `ruff check kohaku/`
     - `basedpyright` check (follow `docs/migration/p6-error-attribution.md` via `scripts/check_type_regressions.py` if strict-type debt remains)
     - `cd webui && bun run test && bun run build`
     - Check `kohaku/remote/contracts/operations-v1.json`, `kohaku/remote/edge.py`, and `kohaku/remote/operations.py` if any gateway/WS payload shape changed.
