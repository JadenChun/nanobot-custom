# Kohaku Feature Map

This map follows the staging source reviewed on 2026-12-05. Features that need
a service, provider, or platform depend on that setup. See the [architecture guide](./architecture.md) for runtime ownership.

## Clients and integrations

| Feature | Where to use it | Source and setup |
|---|---|---|
| Browser workbench | WebUI for chat, sessions, workspace access, Apps, settings, and automations | [WebUI guide](./webui.md), [client source](../webui/), [WebSocket channel](../kohaku/channels/websocket/) |
| Agent browser | Desktop New tab launcher, Electron browser panel, floating preview, and manual takeover | [Current architecture and proposed Chrome design](architecture/browser.md), [migration plan](roadmap/chrome-browser.md) |
| Native desktop | Electron shell with a local gateway and the shared WebUI | [Desktop setup](../desktop/README.md), [Python desktop adapter](../kohaku/desktop/) |
| Android remote client | Paired device with chat, attachments, and access that the owner grants | [Android setup and scope](../mobile/README.md), [gateway remote API](../kohaku/remote/) |
| Session summary and side panel | Header menu with the chat's artifacts, processes, subagents and changed files. Each item opens as a tab in the side panel: Changes with diffs (this chat, uncommitted or branch scope), a process terminal, and a sources-style Artifacts tab. Full view widens the panel. On Android, Back returns from an item to the summary. | [WebUI guide](./webui.md#session-summary-and-side-panel), [summary](../webui/src/components/thread/summary/), [side panel](../webui/src/components/thread/ThreadInspector.tsx), [workspace changes API](../kohaku/webui/workspace_changes.py) |
| Terminal | CLI for one-off messages, setup, and gateway management. TUI for interactive sessions | [CLI reference](./cli-reference.md), [TUI setup](../tui/README.md) |
| Chat apps | Configured channels such as Telegram, Discord, Slack, Feishu, and WhatsApp | [Channel setup](./chat-apps.md), [channel packages](../kohaku/channels/) |
| Programmatic access | Python SDK and optional OpenAI-compatible HTTP API | [Python SDK](./python-sdk.md), [HTTP API](./openai-api.md) |

## Agent runtime

| Feature | Behavior in staging | Source and setup |
|---|---|---|
| Providers and models | Choose a hosted or local model. Configure key pools and fallback routes where supported. | [Providers](./providers.md), [fallback setup](./guides/configure-model-fallback.md), [provider registry](../kohaku/providers/registry.py) |
| Prompt and context | Compile project instructions, agent profile, skills, and memory. Track the active model's context budget. | [Prompt compiler](../kohaku/context/compiler.py), [context governance](../kohaku/agent/context_governance.py) |
| Context recovery | Use provider usage to estimate later requests. Compact under pressure and retry eligible provider failures within the turn's limits. | [Token meter](../kohaku/context/budget.py), [compaction engine](../kohaku/context/compaction.py), [provider errors](../kohaku/providers/error_classification.py) |
| Session history | Store canonical turns and tool results. Project history into the client and recover safely from interrupted tools. | [Session store](../kohaku/session/source_store.py), [turn writer](../kohaku/session/turn_writer.py), [WebUI projection](../kohaku/webui/session_projection.py) |
| Sustained goals and plan | Record a goal with `/goal` and continue it across turns. While a goal is active, the agent can keep a step checklist with `update_plan`; the WebUI shows its progress. | [Goal tools](../kohaku/agent/tools/long_task.py), [plan tool](../kohaku/agent/tools/plan.py), [goal state](../kohaku/session/goal_state.py), [plan setting](./configuration.md#plan-checklist) |
| Live controls | Stop active work, steer a compatible active run, or answer an approval during a turn. The WebUI can also queue a follow-up. | [Run controller](../kohaku/agent/run_control.py), [approval state](../kohaku/agent/approvals.py), [WebUI](./webui.md) |
| Coding harness and delegation | Use native Kohaku for ordinary chats. Select Claude Code where the SDK and session scope permit it. Follow delegated work in its parent chat. | [Claude Code design](./architecture/coding-harness-session-design.md), [harness runner](../kohaku/harness/runner.py), [delegation](../kohaku/agent/delegation.py) |
| Workspace protection | Grant access to folders, control tool permissions, and use the command sandbox where available. | [Workspace access](./webui.md#folders-projects-and-access), [security policy](../kohaku/security/workspace_policy.py) |

## Tools, media, and background work

| Feature | Behavior in staging | Source and setup |
|---|---|---|
| Built-in tools and skills | Use file, shell, web, and other tools within the turn's permissions. Add instructions with workspace skills. | [Core tool factories](../kohaku/agent/tools/fork_factories.py), [skills guide](./webui.md#skills) |
| MCP and Apps | Connect an external server by stdio or HTTP/SSE. Use `tool_search` to activate deferred tools. See the MCP guide for the schema limit and ComfyUI example. | [MCP setup](./guides/configure-mcp-tools.md), [MCP wrapper](../kohaku/agent/tools/mcp.py), [tool surface](../kohaku/context/tool_surface.py) |
| Media | Attach files and view supported previews. Generate images with a configured provider or an MCP integration such as ComfyUI. | [Image generation](./image-generation.md), [attachment store](../kohaku/attachments/store.py), [WebUI media](../kohaku/webui/media_api.py) |
| Long-term memory | Consolidate older context. Use `/dream` to update durable workspace memory. | [Memory guide](./memory.md), [memory pipeline](../kohaku/context/memory_pipeline.py) |
| Automations | Enable scheduled turns with Telegram delivery or local triggers for linked sessions. The standard gateway keeps periodic Dream and Heartbeat inactive. | [Automations guide](./automations.md), [gateway startup](../kohaku/cli/gateway_runtime.py), [scheduler](../kohaku/cron/gateway.py) |

The [customization inventory](./customization-feature-inventory.md) compares earlier Nanobot revisions.
The [A3 record](./architecture/a3/README.md) preserves design and review evidence.
