# Architecture

This guide maps the current staging runtime to the code that owns it. See the
[feature map](./feature-map.md) for supported surfaces and setup requirements.
See [Concepts](./concepts.md) for the product overview.

The [A3 architecture record](./architecture/a3/README.md) preserves the design decisions and audit evidence.
The code now includes the A3 runtime, context pipeline redesign, shared run controls, and resilience fixes.

The [Board v1 design](./architecture/board.md) and [implementation plan](./architecture/board-implementation-plan.md) describe planned changes to Projects, Notes and Reminders.

## Core Flow

```mermaid
flowchart LR
    Channels["WebUI and chat channels"] --> Bus["MessageBus"]
    Bus --> Loop["AgentLoop"]
    Direct["CLI, SDK, API"] --> Loop
    Loop --> Runner["Native AgentRunner"]
    Loop --> External["ExternalHarnessRunner"]
    Runner <--> Provider["Model providers"]
    Runner <--> Tools["Tools and MCP"]
    External <--> Bridge["Claude Agent SDK and model bridge"]
    Runner --> Writer["SourceTurnWriter"]
    External --> Writer
    Writer --> Source["Canonical session records"]
    Loop --> Controls["SessionRunController"]
    Loop --> Delivery["Turn delivery and client projections"]
```

Main files:

| Area | Files |
|---|---|
| Message events and queue | `kohaku/bus/events.py`, `kohaku/bus/queue.py` |
| Turn orchestration | `kohaku/agent/loop.py` |
| Provider/tool conversation loop | `kohaku/agent/runner.py` |
| Runtime setup and shutdown | [`runtime_composition.py`](../kohaku/runtime_composition.py), [`cli/gateway_runtime.py`](../kohaku/cli/gateway_runtime.py) |
| Prompt and context construction | [`agent/context.py`](../kohaku/agent/context.py), [`context/compiler.py`](../kohaku/context/compiler.py) |
| Request budgets and compaction | [`agent/context_governance.py`](../kohaku/agent/context_governance.py), [`context/compaction.py`](../kohaku/context/compaction.py) |
| Run controls and approvals | [`agent/run_control.py`](../kohaku/agent/run_control.py), [`agent/approvals.py`](../kohaku/agent/approvals.py) |
| Canonical session storage | [`session/source_store.py`](../kohaku/session/source_store.py), [`session/turn_writer.py`](../kohaku/session/turn_writer.py) |
| External harness | [`harness/runner.py`](../kohaku/harness/runner.py), [`harness/anthropic_bridge.py`](../kohaku/harness/anthropic_bridge.py) |

## Agent Loop vs Agent Runner

`AgentLoop` owns the channel-facing turn:

- receives inbound messages;
- determines the effective session and workspace scope;
- builds context;
- wires hooks, progress, and channel metadata;
- publishes outbound messages.

`AgentRunner` owns the model-facing loop:

- sends messages to the selected provider;
- handles streaming deltas and reasoning blocks;
- executes tool calls;
- feeds tool results back into the model;
- stops when a final answer is produced or runtime limits are hit.

MCP connections are application-owned infrastructure. Composition roots create
an `MCPProvider`, share its `ToolRegistry` with `AgentLoop`, await `connect()`
before use, and guarantee `aclose()` during shutdown; the loop does not manage
that lifecycle. `AgentLoop.from_config()` therefore requires a caller-owned
`ToolRegistry`; callers using MCP share it with their application-owned
`MCPProvider`.

Keep this split in mind when debugging. If a problem is about channel routing, session keys, workspace selection, or outbound delivery, start in `agent/loop.py`. If it is about provider calls, tool calls, streaming, or iteration limits, start in `agent/runner.py`.

`AgentLoop` dispatches a Claude Code session or child to `ExternalHarnessRunner`.
The external runner uses the Claude Agent SDK and the configured model bridge.
The [Claude Code design](./architecture/coding-harness-session-design.md) records the binding and ownership contracts.

`SessionRunController` routes Stop, Steer, and approval decisions to the active run.
An approval can pause the turn while the client displays a decision card.
The WebUI composer queues follow-up input by default and offers Steer as an explicit action.

## Model capabilities

The loop is model-agnostic. Model facts travel through an immutable
`ModelCapabilities` snapshot captured by `LLMRuntime` for the turn:

- context and output limits;
- input/output modalities;
- image-request pricing for the exact provider/model route;
- capability provenance.

`ProviderSpec.model_metadata()` provides curated catalog facts. Provider
adapters may resolve more exact capabilities and image pricing in
`providers/capabilities.py` and `providers/image_pricing.py`. Request
measurement consumes the snapshot; it does not branch on model names. An
unknown model uses a bounded generic fallback, while an explicitly text-only
model is sanitized before dispatch. Image transport preparation is separate
from token accounting.

Provider runtime behavior is a separate immutable `ProviderPolicy` snapshot,
also captured for the turn. It declares request accounting, the optional
payload-byte ceiling, usage-anchor and source-summary support, overflow
detection, and the image-pricing mode. `local_manager` remains a registry
preset that declares `estimated_compat`; it is not a runtime branch. Any
OpenAI-compatible provider can declare the same policy or opt in through
`requestAccounting` / `maxRequestBytes` config. Generic budget, compaction, and
pricing code consumes policy values rather than provider names.

The [provider error classifier](../kohaku/providers/error_classification.py) identifies failures such as context overflow, rate limits, and authentication errors.
Provider wrappers use that classification to decide when to retry, rotate keys, or use a fallback.

## Providers

Provider metadata is centralized in `kohaku/providers/registry.py`. Configuration fields live in `kohaku/config/schema.py`.

Provider selection uses:

- explicit `agents.defaults.provider` or preset provider;
- provider registry keywords;
- API key prefixes and API base URL hints;
- local provider fallback when `apiBase` is configured;
- gateway fallback for providers that can route many model families.

Provider implementations live in `kohaku/providers/`. Most hosted providers use the OpenAI-compatible implementation, while Anthropic, Azure OpenAI, AWS Bedrock, OpenAI Codex, and GitHub Copilot have specialized paths.

Useful docs:

- [`providers.md`](./providers.md) for practical setup;
- [`configuration.md#providers`](./configuration.md#providers) for exact provider reference.

## Channels

Channels translate external platforms into `InboundMessage` events and send `OutboundMessage` events back to the platform.

Main files:

| Area | Files |
|---|---|
| Base channel contract | `kohaku/channels/base.py` |
| Channel packages | `kohaku/channels/<channel>/` |
| Discovery and lifecycle | `kohaku/channels/manager.py` |
| WebSocket/WebUI channel | `kohaku/channels/websocket/` |

Channels are discovered by scanning self-contained packages under `kohaku/channels/`. Add a channel by contributing one package that follows [`channel-package-guide.md`](./channel-package-guide.md).

## WebUI and Gateway

`kohaku gateway` starts:

- enabled chat channels;
- the WebSocket channel when configured;
- scheduled execution and local triggers when enabled;
- the health endpoint on `gateway.port`.

The normal gateway exposes manual `/dream` and leaves periodic Dream and Heartbeat inactive.
See [Automations](./automations.md) for the scheduler and delivery limits.

The packaged WebUI is served by the WebSocket channel, not the health endpoint:

| Surface | Default |
|---|---|
| Health endpoint | `http://127.0.0.1:18790/health` |
| WebUI/WebSocket | `http://127.0.0.1:8765` |

WebUI source lives in `webui/`. The production build is written to `kohaku/web/dist/` and bundled into the wheel.

The native desktop shell selects an installed Python runtime and opens its WebUI.
The Android app uses shared WebUI assets and connects to its paired gateway.

Useful docs:

- [`webui.md`](./webui.md) for the WebUI user guide;
- [`../webui/README.md`](../webui/README.md) for frontend source development;
- [`websocket.md`](./websocket.md) for protocol details.

### Agent browser

Desktop currently hosts a Chromium page for each root chat in Electron.
The agent uses `agent-browser` to interact with the page. The gateway delivers previews to authorized viewers.
The [browser design](architecture/browser.md) describes the proposed move to Google Chrome with device-local profile selection.
The [migration plan](roadmap/chrome-browser.md) defines validation and rollback.

## Managed Process Control Plane

The Managed Process Control Plane owns shell processes that the agent starts with `exec`.
The `yield_time_ms` argument limits the initial wait. A command that is still running keeps
its session ownership and runs in the background until it exits, times out, or is stopped.

`ExecSessionManager` owns live shell state and the output tail. If the caller sets
`notify_on_exit` to `true`, the enabled `ProcessCompletionRuntime` records completion
and submits a continuation to the owning session. Set `gateway.processContinuations`
to `true` in `config.json` to enable exit continuations. This setting defaults to `false`.

The gateway publishes process changes through `MessageBus`. Desktop and Mobile clients
receive `process_state` over WebSocket. They read session snapshots through
`GET /api/sessions/{key}/processes` and request output tails through
`GET /api/sessions/{key}/processes/{process_id}/output`. The WebSocket action
`process.terminate` stops a process in the attached chat. See the [process protocol](./websocket.md#session-process-http-api).

Use `cron` for time-based work on supported scheduled-delivery channels. Use
`kohaku trigger <id>` to submit an external event to a chat when local triggers
are enabled. The gateway retains `gateway.heartbeat.enabled` for config compatibility.
Migration preflight requires an explicit `false` value to pass the background dormancy
check. See [Automations](./automations.md).

## Tools

Built-in tools are composed by the explicit foreground factories in
`kohaku/agent/tools/fork_factories.py`. Installed tool packages may add a
runtime tool through the `kohaku.tools` Python entry-point group. The loader
validates and stages the complete manifest before changing the registry.

The [tool surface](../kohaku/context/tool_surface.py) assembles the definitions for each model request.
`tool_search` activates deferred tools when the model needs them. MCP tools use this mechanism by default.

Important files:

| Tool area | Files |
|---|---|
| Tool base and schema | `kohaku/agent/tools/base.py`, `kohaku/agent/tools/schema.py` |
| Discovery and entry-point construction | `kohaku/agent/tools/loader.py`, `kohaku/agent/tools/plugin_context.py` |
| Shell execution | `kohaku/agent/tools/shell.py` |
| Filesystem tools | `kohaku/agent/tools/filesystem.py` |
| Web search/fetch | `kohaku/agent/tools/web.py` |
| MCP tools | `kohaku/agent/tools/mcp.py` |
| Cron | `kohaku/agent/tools/cron.py`, `kohaku/cron/` |
| Image generation | `kohaku/agent/tools/image_generation.py` |
| Runtime self-inspection | `kohaku/agent/tools/self.py` |

Entry-point callbacks receive a fresh, frozen, slotted
`ExternalToolContext` containing a validated `ToolsConfig`, workspace and
timezone strings, and an optional data-only workspace sandbox status. The
loader creates that context from a JSON snapshot for each eligible plugin, so
plugins can read configured values (including credential strings and MCP
headers/environment) without receiving the foreground manager, bus, session,
runtime-control, lock or crawler services. A plugin that needs those services
is incompatible with the entry-point construction contract. Runtime execution
still uses the existing request and turn contexts.

The exact entry-point and produced tool names `spawn` and `spawn_pipeline` are
reserved for host-owned capabilities. External setup failures are reported at
bounded stages and are staged atomically with respect to registry mutation.
This is construction-context isolation for ordinary installed Python code; it
is not a malicious-code sandbox, and importing or constructing a plugin can
still have its own process-level side effects.

Tool behavior is part of the model contract. Keep user-visible tool names, schemas, and error messages stable unless a change is intentional.

## Config and Paths

The config schema lives in `kohaku/config/schema.py`. Loading and saving live in `kohaku/config/loader.py`. Runtime path helpers live in `kohaku/config/paths.py`.

Defaults:

| Path | Default |
|---|---|
| Config | `~/.kohaku/config.json` |
| Workspace | `~/.kohaku/workspace/` |
| Sessions | `<config-dir>/sessions/<workspace-id>/*.jsonl` (default: `~/.kohaku/sessions/...`) |
| Memory | `<workspace>/memory/` |
| Cron store | `<workspace>/cron/jobs.json` |
| WebUI/media/log runtime data | config directory subdirectories such as `webui/`, `media/`, and `logs/` |

The schema accepts both camelCase and snake_case keys, but saves config with camelCase aliases.

### Agent-Owned State vs Effective Project Context

Runtime code distinguishes the configured agent workspace from the effective
project workspace carried by a session scope. They are often the same path, but
a WebUI chat may select a separate project:

| Concern | Path owner |
|---|---|
| Session namespace, `SOUL.md`, `USER.md`, memory, and custom skills | Configured agent workspace |
| Project `AGENTS.md`, relative tool paths, and shell working directory | Effective project workspace |
| Workspace access mode and project metadata | Session workspace scope |

`ContextBuilder` uses `PromptCompiler` to combine project instructions with the agent profile and memory.
Filesystem and search tools use the project as their ordinary boundary
and receive only capability-specific read access to built-in/agent skills and
the exact agent history file. Keep those cross-root capabilities read-only and
explicit; do not treat the entire agent workspace as an allowed root.

## Request Budgets and Compaction

The runner measures the finalized provider request, including tool definitions and media.
When the provider reports input usage, the [token meter](../kohaku/context/budget.py) can use it to anchor later estimates for that route.
An uncertain token estimate can trigger compaction before it blocks a request.
The provider's context overflow response can also trigger compaction and retry within the turn's limits.

The compaction engine first tries to reuse the original message prefix for the summary request.
If necessary, it reduces the evidence in stages before it requests a summary.
The engine retains the canonical source events and checks [checkpoint dependencies](../kohaku/session/checkpoint_dependencies.py) against their boundaries.
If a proactive summary fails, the runner can continue when the finalized request still fits.

## Memory and Sessions

The canonical session store records admitted turns and tool results.
The WebUI uses a display projection while the runner builds requests from the session source.
`SourceTurnWriter` settles interrupted calls that the runner can prove were never dispatched or are safe to settle.
Uncertain tool effects leave the session marked for recovery.

The [attachment store](../kohaku/attachments/store.py) owns stored media.
Typed references on session events let publication and cleanup check which assets those events retain.

| Store | File area |
|---|---|
| Session JSONL files | `<config-dir>/sessions/<workspace-id>/` |
| Long-term memory | `<workspace>/memory/MEMORY.md` |
| Consolidation source history | `<workspace>/memory/history.jsonl` |
| Bootstrap identity files | `<workspace>/SOUL.md`, `<workspace>/USER.md`, templates under `kohaku/templates/` |

The [memory pipeline](../kohaku/context/memory_pipeline.py) maintains workspace memory separately from session replay.
See [Memory](./memory.md) for consolidation and the manual Dream command.

## Security Boundaries

Security-sensitive code paths include:

| Boundary | Files |
|---|---|
| Workspace scope | `kohaku/security/workspace_access.py`, `kohaku/security/workspace_policy.py` |
| Shell sandboxing | `kohaku/agent/tools/shell.py` |
| SSRF/network checks | `kohaku/security/network.py`, `kohaku/agent/tools/web.py` |
| PTH guard and CLI startup security | `kohaku/security/` and CLI entrypoints |
| Channel access control | channel config in `kohaku/channels/*.py` |

When changing tools, channels, file access, WebUI workspace behavior, or network fetching, treat security as part of the functional behavior and update docs if the user-facing boundary changes.

## Extension Points

| Extension | How |
|---|---|
| Provider | Add `ProviderSpec` in `providers/registry.py`, add schema field in `config/schema.py`, implement provider only if the generic backend is not enough |
| Channel | Export a `ChannelPlugin` descriptor, keep its runtime and optional setup surfaces in one package, and follow [`channel-package-guide.md`](./channel-package-guide.md) |
| Tool | Implement a tool under `agent/tools/` or expose a plugin entry point |
| Agent Plugin | Add a v1 package under `<workspace>/plugins/` and enable it from Apps |
| MCP | Add `tools.mcpServers` config or bundle the server in an Agent Plugin |
| Skill | Add workspace skills under `<workspace>/skills/`, bundle them in an Agent Plugin, or add built-in skills under `kohaku/skills/` |
| CLI App | Add it to the CLI Apps catalog; the installer owns its executable lifecycle and writes a skills-only Agent Plugin |

Prefer existing registry/discovery patterns over ad hoc wiring.

## Testing and Verification

Common checks:

```bash
pytest tests/test_openai_api.py::test_chat_completion_response_includes_usage -v
ruff check kohaku/
cd webui && bun run test
cd webui && bun run build
```

Choose tests based on the changed surface:

| Change | Minimum useful verification |
|---|---|
| Provider behavior | Provider unit tests or a mocked API path; `kohaku agent -m "Hello!"` with safe config when possible |
| Channel behavior | Channel tests plus `kohaku gateway` startup path |
| WebUI behavior | WebUI tests/build and, for routing/settings/chat changes, browser-level verification through the gateway |
| Tool behavior | Tool unit tests and an agent-run path when schema or model-facing behavior changes |
| Docs | Link checks, command accuracy against CLI/schema, and `git diff --check` |

For user-facing flows, prefer at least one verification path through the public surface the user actually touches: CLI command, HTTP endpoint, WebSocket/WebUI, chat channel, or packaged import.
