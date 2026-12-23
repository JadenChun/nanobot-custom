This file provides guidance to AI coding agents working with this repository.

## Project Overview

kohaku is a lightweight, open-source AI agent framework written in Python with a React/TypeScript WebUI. It centers around a small agent loop that receives messages from chat channels, invokes an LLM provider, executes tools, and manages session memory.

## Development Commands

```bash
# Python: run single test / lint
pytest tests/test_openai_api.py::test_chat_completion_response_includes_usage -v
ruff check kohaku/

# Strict type checking (matches CI)
uv sync --all-extras --dev
uv run --no-sync python -m scripts.install_channel_dependencies --all-channels
uv run --no-sync basedpyright

# WebUI: dev server (proxies API/WS to gateway :8765), build, test
# Build outputs to ../kohaku/web/dist (bundled into the Python wheel)
cd webui && bun run dev      # or KOHAKU_API_URL=... bun run dev
cd webui && bun run build
cd webui && bun run test

# Gateway
kohaku gateway
```

## High-Level Architecture

### Core Data Flow

Messages flow through an async `MessageBus` (`kohaku/bus/queue.py`) that decouples chat channels from the agent core:

1. **Channels** (`kohaku/channels/`) receive messages from external platforms and publish `InboundMessage` events to the bus.
2. **`AgentLoop`** (`kohaku/agent/loop.py`) consumes inbound messages, builds context, and coordinates the turn.
3. **`AgentRunner`** (`kohaku/agent/runner.py`) handles the actual LLM conversation loop: send messages to the provider, receive tool calls, execute tools, and stream responses.
4. Responses are published as `OutboundMessage` events back to the appropriate channel.

### Key Subsystems

- **Agent Loop** (`kohaku/agent/loop.py`, `runner.py`): The core processing engine. `AgentLoop` manages session keys, hooks, and context building. `AgentRunner` executes the multi-turn LLM conversation with tool execution.
- **LLM Providers** (`kohaku/providers/`): Provider implementations (Anthropic, OpenAI-compatible, OpenAI Responses API, Azure, Bedrock, GitHub Copilot, OpenAI Codex, etc.) built on a common base (`base.py`). Includes image generation (`image_generation.py`) and audio transcription (`transcription.py`). `factory.py` and `registry.py` handle instantiation and model discovery.
- **Channels** (`kohaku/channels/`): Platform integrations (Telegram, Discord, Slack, Feishu, Matrix, WhatsApp, QQ, WeChat, WeCom, DingTalk, Email, MoChat, MS Teams, WebSocket, Mattermost). `manager.py` discovers and coordinates them. Channels are self-contained packages auto-discovered via `pkgutil` scanning.
- **Tools** (`kohaku/agent/tools/`): Foreground factories and entry-point plugins populate the tool registry. `kohaku/context/tool_surface.py` controls which definitions reach the model. `tool_search` activates deferred tools.
- **Context and memory** (`kohaku/context/`): Prompt compilation, token budgeting, context compaction, and workspace memory. Run Dream manually with `/dream`.
- **Session management** (`kohaku/session/`): Canonical history, turn writes, recovery, and sustained goal state. `kohaku/agent/run_control.py` routes Stop, Steer, and approvals to the active run.
- **Config** (`kohaku/config/schema.py`, `loader.py`): Pydantic-based configuration loaded from `~/.kohaku/config.json`. Supports camelCase aliases for JSON compatibility.
- **WebUI** (`webui/`): Vite-based React SPA that serves as the **shared UI code for the Desktop App and Mobile App** (not primarily a standalone browser client). It talks to the gateway over a WebSocket multiplex protocol and HTTP API (with the Mobile App connecting through `kohaku/remote/` over private Tailscale). When changing `webui/` or gateway API/WS surfaces, always account for Desktop window hide/focus lifecycle, narrow Mobile touch layouts and sleep/reconnect reconciliation, and `kohaku/remote/` contract/edge allowlists (`contracts/operations-v1.json`, `edge.py`, `operations.py`). The dev server proxies `/api`, `/webui`, `/auth`, and WebSocket traffic to the gateway.
  - **Updating Kohaku Desktop — where code lives & what to rebuild:**
    - Chat / Settings / Composer / Projects UI → edit `webui/src/` → run `cd webui && bun run build` (writes `kohaku/web/dist/` served by the gateway) → restart/reload the gateway or Desktop window.
    - Native shell (window, menu, tray, zoom, embedded browser host, gateway launcher) → edit `desktop/electron/` → rebuild/reinstall (`bun run install:mac` or `bun run dist:linux`).
    - Pre-gateway setup / loading screen only → edit `desktop/ui/` → rebuild the Desktop app.
- **API Server** (`kohaku/api/server.py`): OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/models`) for programmatic access.
- **Command Router** (`kohaku/command/`): Slash command routing and built-in command handlers.
- **Heartbeat** (`kohaku/templates/HEARTBEAT.md`): Retained task list. The standard gateway keeps periodic Heartbeat inactive.
- **Pairing** (`kohaku/pairing/`): DM sender approval store with persistent pairing codes per channel.
- **Skills** (`kohaku/skills/`): Built-in skill definitions (cron, github, image-generation, etc.) loaded into agent context.
- **Security** (`kohaku/security/`): PTH file guard and other security measures activated at CLI entry.

### Entry Points

- **CLI**: `kohaku/cli/commands.py`
- **Python SDK**: `kohaku/kohaku.py`

## Project-Specific Notes

- Current architecture and feature map: [Architecture](docs/architecture.md) and [Feature Map](docs/feature-map.md)
- Pending plans, design notes, and planned improvements: [`docs/roadmap/README.md`](docs/roadmap/README.md) (check here first when the user references work "we noted to do"; `docs/plans/` is gitignored for local scratch plans)
- Canonical designs and contracts live in `docs/architecture/`; research/comparisons are indexed in [`docs/roadmap/README.md`](docs/roadmap/README.md)
- Architecture constraints: [`.agent/design.md`](.agent/design.md)
- Security boundaries: [`.agent/security.md`](.agent/security.md)
- Common gotchas: [`.agent/gotchas.md`](.agent/gotchas.md)

## Contribution Flow

See [`CONTRIBUTING.md`](./CONTRIBUTING.md) for contribution flow and PR guidelines.

## Migration repair validation

While strict-type debt remains, follow `docs/migration/p6-error-attribution.md`.
Each bounded repair needs a frozen before/after full-source checker report under
the same dependency environment, passing affected tests, and zero newly introduced
diagnostic signatures across **all** files (not only outside the edited scope).
Use `scripts/check_type_regressions.py`; lower total counts alone do not pass.
Retain source hashes and command/environment evidence; the comparator does not
attest those inputs. Never silently refresh the baseline to absorb new errors.
A repair-batch PASS is not stage completion: full unchanged strict checking must
exit zero and the required local full test suite must pass before closing P6.

## Code Style

- Python 3.11+, asyncio throughout.
- Line length: 100.
- Linting: `ruff` with rules E, F, I, N, W (E501 ignored).
- pytest with `asyncio_mode = "auto"`.

## Common File Locations

- Config schema: `kohaku/config/schema.py`
- Provider base / new provider template: `kohaku/providers/base.py`
- Channel base / new channel template: `kohaku/channels/base.py`
- Tool registry: `kohaku/agent/tools/registry.py`
- WebUI dev proxy config: `webui/vite.config.ts`
- Tests mirror the `kohaku/` package structure.
