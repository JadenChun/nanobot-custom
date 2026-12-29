Status: design-notes
Area: harness | agent | board | projects | webui
Updated: 2026-12-29

# External Harness Standardization (Antigravity ACP & Claude Code SDK)

## Context & Baseline

- **Baseline commit:** `staging` at `222f3d54f`
- **Test baseline:** `pytest tests/harness/ -q` — **73 passed** in 28.65 s (isolated unit tests per adapter/bridge; they do not yet exercise end-to-end Kohaku feature contracts such as Board mutations, Projects reporting, runtime context injection, artifacts, dynamic crash recovery, or delegated Antigravity children).
- **Installed SDK observed:** `claude-agent-sdk 0.2.193` (`ClaudeSDKClient.query` accepts `str | AsyncIterable[dict[str, Any]]`).
- **Related canonical docs:** [Architecture](../architecture.md) · [Claude Code Harness Design](../architecture/coding-harness-session-design.md)

Recent refactors enabled both Google Antigravity (`antigravity_acp`, via `agy acp --stdio`) and Claude Code (`claude_sdk`, via Claude Agent SDK) as separate execution harnesses behind `ExternalHarnessRunner`. However, several Kohaku features (notably **Board notes/reminders**, **Projects reporting**, **Artifacts**, **runtime context**, **delegated children**, and **dynamic recovery/run control**) are misaligned because host contracts are not enforced through one standardized seam.

In addition, Claude Code SDK has a different model-transport model than Antigravity: Antigravity is provider-coupled (`agy` OAuth subscription), whereas Claude Code SDK will need to support both **Kohaku-bridged local/API models** and **native Claude subscription auth**, including mixing local models and Claude subscription models in the same session.

### Agreed Scope Direction

- **Build the standardized harness interface + `ModelTransportMode` seam (`kohaku_bridge` vs `harness_native_auth`) and dynamic routing foundation** in this work.
- **Defer Claude OAuth login UI** until the Claude subscription is ready.

---

## Feature Parity Audit (Current Gaps)

| Kohaku Feature | Native (`AgentRunner`) | Antigravity ACP (`antigravity_acp`) | Claude Code SDK (`claude_sdk`) | Primary Root Cause |
| --- | :---: | :---: | :---: | --- |
| **Board reads** (`notes`/`reminders` list/get/search) | Yes | Yes | Partial (dropped in Home/read-only) | `claude_sdk` drops bridged tools when `write_scope == ()` ([direct.py](../../kohaku/harness/direct.py#L263-L267), [claude_sdk.py](../../kohaku/harness/claude_sdk.py#L300-L303)) |
| **Board writes** (create/update/pin/delete/remind/snooze) | Yes | Broken | Broken | `_execute_bridged_tool` runs with `ctx.tool_execution = None` ([direct.py](../../kohaku/harness/direct.py#L275-L282)); `BoardTool.execute` requires `ctx.tool_execution_id` ([tools.py](../../kohaku/board/tools.py#L156-L158)) |
| **Project worker reporting** (`report_work_update`) | Yes | Broken | Broken | Same missing `ToolExecutionIdentity` ([reporting_tool.py](../../kohaku/projects/reporting_tool.py#L592-L596)) |
| **Runtime context** (date/time/tz, Projects/Home, worker assignment, `/goal`, `update_plan`, `/skill`) | Yes | Missing | Missing | External turns bypass `_resolve_runtime_context_for_request` ([loop.py](../../kohaku/agent/loop.py#L3507-L3533), [loop.py](../../kohaku/agent/loop.py#L5314-L5530)) |
| **Artifacts & generated media** (`publish_artifact`, `generate_image`, media MCP) | Yes | Dropped | Dropped | `_to_mcp_tool_result` discards `ToolOutcome.media_artifacts` & `session_artifacts` ([direct.py](../../kohaku/harness/direct.py#L88-L126)) |
| **Delegation tools called *from* harness** (`explore`, `plan_task`, `delegate_task`, `review_work`) | Yes | Broken | Broken | `turn_context.active_tool_bindings` is `None` and no writer-owned `SourceToolIntentBinding` exists ([delegation.py](../../kohaku/agent/delegation.py#L1718)) |
| **Delegated child running *on* harness** | Yes | Broken | Yes | `execute_child_turn` checks `admission.harness == "claude_sdk"` ([loop.py](../../kohaku/agent/loop.py#L1888), [loop.py](../../kohaku/agent/loop.py#L2008)); `_authorize_claude_child_tool` only maps `CLAUDE_TOOL_NAMES` ([loop.py](../../kohaku/agent/loop.py#L2088-L2120)) |
| **Stop & Steer (`SessionRunController`)** | Yes | Broken on dynamic turns | Yes | `persist_admitted_run` checks persisted `external_binding()` only, leaving dynamic turns on `TaskRunControlAdapter` ([loop.py](../../kohaku/agent/loop.py#L7749-L7825)) |
| **Gateway restart crash recovery** | Yes | Skipped on dynamic turns | Yes | `recovery.py` only calls `_recover_external_run` when `external_binding(metadata)` is set ([recovery.py](../../kohaku/session/recovery.py#L492-L501)) |
| **Private roots & `write_scope` path guard** | Yes | Incomplete | Yes | `antigravity_acp._handle_inbound` checks `write_scope == ()`, not `private_roots` or bounded non-empty `write_scope` ([antigravity_acp.py](../../kohaku/harness/antigravity_acp.py#L283-L310)) |
| **Image attachments & extra folder grants** | Yes | Yes | Missing | `claude_sdk` ignores `request.image_paths` ([claude_sdk.py](../../kohaku/harness/claude_sdk.py#L655-L665)); `loop.py` only passes `sandbox_command_dirs` to `antigravity_acp` ([loop.py](../../kohaku/agent/loop.py#L5380)) |
| **Claude model transport flexibility** | N/A | N/A (`agy` coupled) | Bridge-only | `ClaudeSDKBackend` unconditionally launches `LoopbackAnthropicBridge` ([claude_sdk.py](../../kohaku/harness/claude_sdk.py#L172)) |
| **WebUI / wire badges & capabilities** | Yes | Hardcoded to Claude | Yes | `harness_capabilities()`, `outbound_wire.py`, `ws_http.py`, `transcript.py`, and `webui/src/` special-case `"claude_sdk"` |

### Detailed Root Causes

1. **Missing `ToolExecutionIdentity` on bridged tools (Board writes & `report_work_update`)**
   - Native runs bind a writer-minted `ToolExecutionIdentity` onto `RequestContext` in [runner.py](../../kohaku/agent/runner.py#L354-L410) using `SourceTurnWriter.bind_tool_executions(...)` ([turn_writer.py](../../kohaku/session/turn_writer.py#L668-L680)).
   - External bridged calls execute through `_execute_bridged_tool` in [direct.py](../../kohaku/harness/direct.py#L275-L282) with `tool_execution=None`.
   - Every mutating **Board** call fails immediately at [tools.py](../../kohaku/board/tools.py#L156-L158) with `"Missing tool execution identity."`, and **`report_work_update`** fails at [reporting_tool.py](../../kohaku/projects/reporting_tool.py#L592-L596).

2. **Bypassed runtime context providers**
   - Native turns call `_resolve_runtime_context_for_request` ([loop.py](../../kohaku/agent/loop.py#L3507-L3533)), which injects local date/time & timezone (critical for scheduling Board reminders), Projects/Home overview & linked worker assignment context ([context_provider.py](../../kohaku/projects/context_provider.py#L428-L470)), active `/goal` & `update_plan` state ([long_task.py](../../kohaku/agent/tools/long_task.py), [plan.py](../../kohaku/agent/tools/plan.py)), CLI apps, and explicit `/skill` blocks.
   - External harness turns in [loop.py](../../kohaku/agent/loop.py#L5314-L5530) skip this pipeline and only append a short static string (`HOME_DISPATCH_GUIDANCE` or tool names).

3. **Dropped bridged tool artifacts**
   - `_to_mcp_tool_result` in [direct.py](../../kohaku/harness/direct.py#L88-L126) converts `ToolOutcome` to MCP content blocks and discards `media_artifacts` and `session_artifacts`.
   - Consequently, `publish_artifact`, `generate_image`, and media-producing MCP tools never populate canonical session records or the WebUI/Desktop/Mobile Artifacts and Media panels.

4. **Bridged delegation tools fail inside external harnesses**
   - `_bridged_tools_guidance` advertises Kohaku tools including delegation, but `delegation.py` requires `turn_context.active_tool_bindings` (`CapturedToolBindings`) at [delegation.py](../../kohaku/agent/delegation.py#L1718) and writer-owned `SourceToolIntentBinding` at [delegation.py](../../kohaku/agent/delegation.py#L1865) for `delegate_task` / `followup_child`.
   - Both are absent during external harness turns.

5. **Delegated Antigravity children crash / fail authorization**
   - [loop.py](../../kohaku/agent/loop.py#L1888) and [loop.py](../../kohaku/agent/loop.py#L2008) check `admission.harness == "claude_sdk"` instead of `is_external_harness(admission.harness)`. Antigravity children are routed into the native runner, where `AntigravityACPProvider.chat()` returns `"Error: Antigravity tool turns must run through the Antigravity ACP harness."`.
   - `_authorize_claude_child_tool` ([loop.py](../../kohaku/agent/loop.py#L2088-L2120)) only maps `CLAUDE_TOOL_NAMES` and Claude argument keys (`file_path`, `notebook_path`, `command`), rejecting Antigravity tool names (`view_file`, `write_to_file`, `replace_file_content`, `multi_replace_file_content`, `run_command`, `find_by_name`, `grep_search`) and argument keys (`TargetFile`, `Path`, `AbsolutePath`, `CommandLine`).

6. **Dynamic Antigravity turns bypass Stop/Steer run control and crash recovery**
   - `persist_admitted_run` ([loop.py](../../kohaku/agent/loop.py#L7749-L7825)) checks only persisted `external_binding(source_metadata)`. Dynamically routed Antigravity turns therefore register `TaskRunControlAdapter` with `harness_kind="native"` instead of `ExternalTaskRunControlAdapter`.
   - [recovery.py](../../kohaku/session/recovery.py#L492-L501) only invokes `_recover_external_run` when `external_binding(metadata)` is not `None`, even though dynamic turns write `EXTERNAL_ACTIVE_RUN_KEY` without setting `HARNESS_BINDING_KEY` ([direct.py](../../kohaku/harness/direct.py#L209-L212)). Interrupted dynamic turns are therefore not reconciled on restart.

7. **Antigravity ACP path/scope enforcement & MCP unwrapping**
   - `_handle_inbound` ([antigravity_acp.py](../../kohaku/harness/antigravity_acp.py#L283-L310)) enforces read-only (`write_scope == ()`), but does not check `private_roots` (`.kohaku`, `.ssh`, `.aws`) or bounded non-empty `write_scope` paths the way `claude_sdk._Policy` does.
   - `_unwrap_tool_call` ([antigravity_acp.py](../../kohaku/harness/antigravity_acp.py#L86-L93)) only unwraps `call_mcp_tool` with `ServerName == "kohaku"`; it should handle direct/prefixed names if `agy` changes MCP invocation shape.

8. **Claude Code SDK parity gaps**
   - Bridged Kohaku tools are suppressed whenever `write_scope is not None` ([direct.py](../../kohaku/harness/direct.py#L263-L267), [claude_sdk.py](../../kohaku/harness/claude_sdk.py#L300-L303)), breaking Board and Home tools in read-only sessions (an ad-hoc `binding.harness == "antigravity_acp"` exception exists only in `direct.py`).
   - `request.image_paths` is ignored in [claude_sdk.py](../../kohaku/harness/claude_sdk.py#L655-L665) (installed `claude-agent-sdk 0.2.193` supports `AsyncIterable` multimodal prompts in `ClaudeSDKClient.query`).
   - `sandbox_command_dirs` is only forwarded when `binding.harness == "antigravity_acp"` ([loop.py](../../kohaku/agent/loop.py#L5380)).

9. **Claude Code SDK model transport coupling**
   - `ClaudeSDKBackend.start()` ([claude_sdk.py](../../kohaku/harness/claude_sdk.py#L172)) unconditionally starts `LoopbackAnthropicBridge` ([anthropic_bridge.py](../../kohaku/harness/anthropic_bridge.py)).
   - There is no `ModelTransportMode` seam yet to run Claude Code SDK with native Claude subscription auth or to route turns dynamically between local models and Claude subscription models in one chat.

10. **Hardcoded `"claude_sdk"` checks across core & UI**
    - `harness_capabilities()` in [claude_sdk.py](../../kohaku/harness/claude_sdk.py#L113-L118) reports only `claude_sdk`.
    - Error messages in [runner.py](../../kohaku/harness/runner.py#L535-L547) say `"Claude Code"`.
    - `SessionManager.create_external_chat` ([manager.py](../../kohaku/session/manager.py#L4158-L4167)) hardcodes `"claude_sdk"`.
    - [inbound_commands.py](../../kohaku/webui/inbound_commands.py#L858-L882), [outbound_wire.py](../../kohaku/webui/outbound_wire.py#L343), [transcript.py](../../kohaku/webui/transcript.py#L4140), [ws_http.py](../../kohaku/webui/ws_http.py#L6166), [session_projection.py](../../kohaku/webui/session_projection.py#L11), and WebUI components ([HarnessControl.tsx](../../webui/src/components/thread/HarnessControl.tsx), [ThreadShell.tsx](../../webui/src/components/thread/ThreadShell.tsx#L1247), [types.ts](../../webui/src/lib/types.ts#L719-L722)) special-case `"claude_sdk"`.

> **Note on Board specifically:** On Antigravity/Gemini, every mutating Board call (`notes` create/update/pin/delete, `reminders` create/complete/snooze/reschedule/cancel) hits `"Missing tool execution identity."`, reminder scheduling lacks injected local date/time/timezone, and interrupted dynamic turns lack external crash recovery and `ExternalTaskRunControlAdapter` Stop/Steer binding.

---

## Target Architecture — Standardized Kohaku External Harness Interface

### Two Orthogonal Axes

Separate **how a harness gets its model** from **how a chat binds to a harness**:

```text
Axis A — ModelTransportMode
├── provider_coupled       (Antigravity ACP: harness owns runtime + OAuth model transport)
└── model_pluggable        (Claude Code SDK)
    ├── kohaku_bridge      → Local / API / OpenRouter / Bedrock via LoopbackAnthropicBridge
    └── harness_native_auth → Future Claude Pro/Max subscription directly via SDK auth

Axis B — SessionRoutingMode
├── session_locked         (`harness_binding`, locked workspace after turn 1)
└── model_dynamic          (`external_resume` + cross-backend handoff per turn)
```

Supported combinations:

| Workflow | `SessionRoutingMode` | `ModelTransportMode` |
| --- | --- | --- |
| Claude Code session + local/API model | `session_locked(claude_sdk)` | `kohaku_bridge` |
| Claude Code session + Claude subscription | `session_locked(claude_sdk)` | `harness_native_auth` |
| Normal Kohaku chat mixing local model ↔ Claude subscription | `model_dynamic` | Native runner ↔ `claude_sdk` (`harness_native_auth`) |
| Normal Kohaku chat mixing local model ↔ Antigravity Gemini | `model_dynamic` | Native runner ↔ `antigravity_acp` (`provider_coupled`) |

### Four Architectural Layers

#### 1. `HarnessRegistry` & `HarnessSpec` (`kohaku/harness/registry.py`)
Single source of truth per external harness:
- `id` (`"claude_sdk"`, `"antigravity_acp"`, future harnesses), `display_name`
- `is_available() -> HarnessAvailability` (replaces scattered `claude_sdk_available()` / `antigravity_acp_available()` / `harness_capabilities()`)
- Capabilities: `supports_direct_session`, `supports_dynamic_routing`, `supports_delegation`, `supports_images`, `supports_streaming_steer`, `model_transports: frozenset[ModelTransportMode]`
- Tool normalization metadata: `tool_name_map`, `arg_key_map`, `native_overlap_tools` (eliminates hardcoded `CLAUDE_TOOL_NAMES` / `ANTIGRAVITY_TOOL_NAMES` branching in `runner.py` and `loop.py`)

#### 2. Standardized Kohaku Host Bridge (`direct.py`, `runner.py`, `policy.py`)
Owned once by Kohaku and shared identically by every external harness:
- **Bridged tool execution (`BridgedToolExecutor`)**:
  - Mints a writer-owned `ToolExecutionIdentity` per bridged call (bound to active `(run_id, stream_id)`) so **Board writes** and **`report_work_update`** work with full idempotency.
  - Captures `ToolOutcome.media_artifacts` and `ToolOutcome.session_artifacts` via a side-channel keyed by bridged call so `ExternalHarnessRunner` persists them to `SourceTurnWriter` and emits them on `on_provider_tool_event`.
  - Wires `TurnContext.active_tool_bindings` if delegation tools are bridged (see Open Decision Q2).
- **External runtime context assembly**:
  - Runs `_resolve_runtime_context_for_request(...)` before external dispatch and passes structured `runtime_context: tuple[RuntimeContextBlock, ...]` on `ExternalTurnRequest`.
  - Stable tool guidance goes into the harness system prompt on new sessions; dynamic turn context (local time/tz, Projects/Home overview, worker assignment, `/goal`, `update_plan`, `/skill`) attaches per turn so resumed sessions never go stale.
- **Shared `ExternalPathPolicy` (`kohaku/harness/policy.py`)**:
  - Extracts workspace / `private_roots` / `write_scope` / `sandbox_command_dirs` enforcement from `claude_sdk._Policy` into one shared validator used by both `ClaudeSDKBackend` and `AntigravityACPBackend`.
  - Cleanly decouples **filesystem write scope** (`write_scope=()`) from **Kohaku bridged tool admission** (`allow_bridged_tools=True`).
- **Unified lifecycle wiring**:
  - `loop.py` (`persist_admitted_run`) uses the effective turn harness (persisted `harness_binding` **or** dynamic `runtime.provider.external_harness`) for `ExternalTaskRunControlAdapter` and `harness_kind`.
  - `recovery.py` reconciles `EXTERNAL_ACTIVE_RUN_KEY` whenever present, even without a persisted `harness_binding`.
  - `loop.py` (`execute_child_turn` and child tool authorization) uses `is_external_harness(...)` and `HarnessRegistry` tool normalization.
  - WebUI/wire projections propagate any external harness ID cleanly (mindful of Desktop + Mobile/remote contracts).

#### 3. Thin Harness Adapters
- **`AntigravityACPBackend`** ([antigravity_acp.py](../../kohaku/harness/antigravity_acp.py)): Owns `agy acp --stdio` transport, `LoopbackMCPBridge` ([mcp_bridge.py](../../kohaku/harness/mcp_bridge.py)), ACP session/config options, and delegates path checks + tool normalization to `ExternalPathPolicy` and `HarnessSpec`. Broaden `_unwrap_tool_call` beyond `call_mcp_tool` if needed.
- **`ClaudeSDKBackend`** ([claude_sdk.py](../../kohaku/harness/claude_sdk.py)): Owns `claude-agent-sdk` lifecycle, `SdkMcpTool` bridge, multimodal `AsyncIterable` `query()` for `image_paths`, `sandbox_command_dirs`, and `ModelTransportMode`:
  - `kohaku_bridge`: starts `LoopbackAnthropicBridge` with `ANTHROPIC_BASE_URL` and bridge token.
  - `harness_native_auth`: skips `LoopbackAnthropicBridge`, uses native Claude auth, and records usage from `ResultMessage.usage` via `record_llm_call`.

#### 4. Shared Harness Conformance Test Suite (`tests/harness/test_harness_conformance.py`)
Parametrized contract tests run against **every** registered harness (`antigravity_acp`, `claude_sdk`, and future harnesses):
- Board `notes` & `reminders` **read + write** (verifying `ToolExecutionIdentity`, SQLite mutation, and invalidation)
- `report_work_update` receipt commit
- `publish_artifact` & `media_artifacts` persistence to `SourceTurnWriter` and progress events
- Runtime context delivery (timezone, Projects/Home context, active goal/plan) on fresh and resumed turns
- Read-only / Home mode (filesystem writes denied, Kohaku bridged tools allowed)
- `private_roots` (`.kohaku`, `.ssh`, `.aws`) and bounded `write_scope` denial
- Image attachment delivery
- Delegated child execution + tool authorization + badge projection
- Stop, Steer, and crash recovery (both `session_locked` and `model_dynamic`)

---

## Open Decisions to Confirm Before Implementation

1. **Antigravity UI selection & cross-harness model compatibility**
   - Keep Antigravity purely **model-driven dynamic routing** (pick an `antigravity/*` model in any Kohaku chat without locking the session), or also expose it in the new-chat **Harness** dropdown?
   - Disallow/filter `provider_coupled` models (e.g., `antigravity/*`) inside a session-locked `claude_sdk` chat (recommended, since `AntigravityACPProvider` cannot run through `LoopbackAnthropicBridge` with tools).

2. **Bridging Kohaku delegation tools (`explore`, `plan_task`, `delegate_task`, `review_work`) into external harnesses**
   - Either wire `turn_context.active_tool_bindings` + bridged `SourceToolIntentBinding` so external harnesses can delegate subtasks to other Kohaku presets (recommended), or explicitly exclude delegation tools from bridged MCP tools.

3. **Future Claude `harness_native_auth` credential isolation**
   - **(A)** Dedicated Kohaku-managed `CLAUDE_CONFIG_DIR` with its own sign-in flow (mirrors `agy login`), or
   - **(B)** Reuse the user's existing `~/.claude` CLI login credentials while keeping `setting_sources=[]` + `strict_mcp_config=True` to avoid leaking user hooks/plugins.

4. **`SourceTurnWriter.mint_bridged_execution_identity(...)` ordering & reconciliation**
   - External MCP `tools/call` arrives out-of-band before the harness emits the final tool batch boundary and without the harness's internal `toolCallId`.
   - Proposed approach: add an explicit `SourceTurnWriter.mint_bridged_execution_identity(tool_name, tool_call_id=...)` that mints a trusted monotonic identity tied to `(run_id, stream_id)` and reconciles it when the tool result commits, preserving Board idempotency (`operation_id = "tool-" + execution_id`) and `report_work_update` receipt scoping.

---

## Suggested Phased Implementation Plan

1. **Phase 1 — Registry & Shared Policy:** Add `kohaku/harness/registry.py` (`HarnessSpec`, `HarnessRegistry`, `ModelTransportMode`) and `kohaku/harness/policy.py` (`ExternalPathPolicy`). Replace scattered availability/name/arg maps.
2. **Phase 2 — Host Bridge Parity:** Implement writer-minted bridged `ToolExecutionIdentity`, artifact side-channel capture (`media_artifacts` / `session_artifacts`), external runtime context assembly, and decouple read-only `write_scope` from bridged Kohaku tool admission.
3. **Phase 3 — Antigravity ACP Alignment:** Fix `execute_child_turn` and external child tool authorization, bind `ExternalTaskRunControlAdapter` on dynamic turns, reconcile `EXTERNAL_ACTIVE_RUN_KEY` on restart for dynamic turns, apply `ExternalPathPolicy` (`private_roots` + bounded `write_scope`), generalize MCP unwrapping, and remove `"claude_sdk"` hardcoding from wire/UI projections.
4. **Phase 4 — Claude Code SDK Alignment:** Enable bridged tools in read-only/Home mode, add multimodal `image_paths` via `AsyncIterable` `query()`, forward `sandbox_command_dirs`, and introduce the `ModelTransportMode` seam (`kohaku_bridge` vs `harness_native_auth`) + dynamic routing foundation (without login UI).
5. **Phase 5 — Conformance Suite & Verification:** Add `tests/harness/test_harness_conformance.py` covering all registered harnesses, and verify:
   - `pytest tests/harness/ -q`
   - `ruff check kohaku/`
   - Affected Board / Projects / recovery / delegation / WebUI tests
   - `cd webui && bun run test && bun run build` (when wire/UI projections change)
   - Check `kohaku/remote/` allowlists (`contracts/operations-v1.json`, `edge.py`, `operations.py`) if gateway/WS payloads change.
