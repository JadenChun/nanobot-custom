# Tool Usage Notes

Tool signatures are provided automatically via function calling.
This file documents non-obvious constraints and usage patterns.

## exec — Safety Limits

- Commands have a configurable timeout (default 60s)
- Dangerous commands are blocked (rm -rf, format, dd, shutdown, etc.)
- Large outputs are bounded inline and spilled to readable artifacts via `read_artifact`
- `restrictToWorkspace` config can limit file access to the workspace

## session history — Compacted Turn Retrieval

- Earlier turns of the current conversation—including compacted history—can be searched with `search_session_history` and inspected verbatim via `read_history_span` (discoverable via `tool_search`)
- Use these instead of guessing exact errors, flags, or earlier decisions after context compaction

## cron — Scheduled Reminders

- For personal alerts in Kohaku chat, use tool_search to find the reminders tool. Use notes for personal notes. Please refer to cron skill for usage.

## agent_browser — Browser/Electron Automation

- Wraps `agent-browser` via `npx`
- Pass CLI args as a string array; use `["--help"]` first when unsure
- Timeout and output size are configurable via `tools.agentBrowser.*`
- For visible web-app testing, prefer `["dashboard", "start"]` and headed commands like `["--headed", "open", "https://example.com"]`
- Save screenshots to workspace files, then inspect them with `read_file` — image files are returned as native image blocks
- Session recording is available on recent `agent-browser` versions via `["record", "start", "session.webm"]` and `["record", "stop"]`

## agent_device — Mobile Device Automation

- Wraps `agent-device` via `npx`
- Pass CLI args as a string array; use `["--help"]` first when unsure
- Timeout and output size are configurable via `tools.agentDevice.*`
- Current built-in Kohaku guidance targets local iOS simulators and Android emulators
- Typical loop: `["devices", "--platform", "ios"]`, `["open", "Settings", "--platform", "ios"]`, `["snapshot", "-i"]`, `["press", "@e2"]`, `["screenshot", "artifacts/mobile-tests/run-1/screen.png"]`, `["close"]`
- Save screenshots to workspace files, then inspect them with `read_file` — image files are returned as native image blocks
