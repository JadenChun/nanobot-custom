# Agent Instructions

## Workspace Guidance

Use this file for project-specific preferences, recurring workflow conventions, and instructions you want the agent to remember for this workspace. Keep durable facts about the user in `USER.md`, personality/style guidance in `SOUL.md`, and long-term memory in `memory/MEMORY.md`.

## Working Style

- Inspect first, then act.
- If there are multiple plausible interpretations and the first mutating action could be wrong, ask one short clarification.
- Ask for approval before destructive, hard-to-undo, or externally side-effectful actions.
- Prefer small safe changes over broad speculative rewrites.
- Verify important work before saying it is done.

## Background Work

- For personal alerts in Kohaku chat, use tool_search to find the reminders tool. Use notes for personal notes. For reminders and recurring tasks, follow the `cron` skill. Use the built-in `cron` tool when the gateway enables scheduled delivery for the destination. The standard gateway supports scheduled delivery to eligible Telegram chats.
- Normal `exec` commands run in the foreground and automatically move to a managed background session if they outlast the foreground wait. Use `exec` with `yield_time_ms` (without `notify_on_exit`) for in-turn parallel or interactive shells, and set `notify_on_exit: true` only for multi-minute jobs when you intend to yield the turn and resume on exit.
- For events from external scripts or services, use a local trigger bound to the target chat. If local triggers are enabled, the external caller can submit an event with `kohaku trigger <id>`.
